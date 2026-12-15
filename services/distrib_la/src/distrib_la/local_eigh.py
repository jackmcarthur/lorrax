"""The local (one-device) Hermitian eigensolver: ``jnp.linalg.eigh`` with a per-leg route.

Every LORRAX site that diagonalizes a matrix on one device calls :func:`eigh_local`
(and the native ``eigh`` plan forwards to it), so how the solver is driven is
decided here, once, per platform leg.  It is a plain function (no ``jit``
boundary): inside a caller's trace it is the same single ``eigh`` primitive as
``jnp.linalg.eigh`` (plus, on a leg with a route, O(n^2) elementwise work
around it), so it fuses as the inline call did.

The row is a backend preference of this service, so it lives here and not in
``lxkit.LEGS`` ("lxkit carries policy, never tables").  A leg without a row
calls ``jnp.linalg.eigh`` itself -- CUDA and cpu are unchanged bit for bit.

ROCM, complex dtypes: ``"reflector"``.  rocSOLVER's ``zheevd``/``cheevd``
behind jaxlib's default and QR routes (ROCm 7.14.1 pip wheels, MI250X, jax
0.9.1) report failure (info != 0, which jaxlib turns into NaN) for complex
Hermitian matrices of n >= 96 whose imaginary part is exactly zero in a row or
block: real-valued matrices stored complex (every time-reversal q = 0 / TRIM
Coulomb matrix and Gram), diagonal or block-diagonal matrices, decoupled rows,
and the sentinels of :func:`distrib_la._result_check.deflate_zero_rows`
(n <= 65 and generic complex matrices pass).  The route solves the unitarily
similar ``B = H A H`` with one fixed dense complex Householder reflector
``H = I - 2 u u^H``: ``B`` has no exact structure left, its spectrum is
``A``'s, and the vectors come back as ``H V_B``.  A scalar matrix (``alpha I``,
the zero matrix of an empty padded slot) is invariant under every unitary, so
it is answered exactly (``alpha``, ``I``).  Cost O(n^2) (two rank-1
updates and one back-transform; measured <= 0.6 % at n = 512..4096) beside the O(n^3) solve; rounding is that of
the solve (``H`` is unitary to eps).  Jacobi (``syevj``) is also exact on these
inputs but 5-28x slower than ``zheevd`` for single matrices of n = 128..4096,
so it is not the route.  Evidence: lead probes 2026-10-15 (pool logs
lead_eigh_probe, lead_eigh_probe2, lead_eigh_time, lead_eigh_probe3); the
failure made hsuite sp_export refuse with GATE tangential_gram_valid (NaN out
of ``response_bank._coulomb_roots``).

BATCHED STACKS: :data:`BATCHED_EIGH_ROUTE`.  jaxlib's ROCm eigh (``hipsolver_syevd_ffi``)
loops rocSOLVER ``zheevd``/``dsyevd`` over the batch, one matrix per call (Fe line_select:
c128[16, 312, 312] at 11.2 ms per matrix, 26.4k kernels per stack).  The leg's row names a
native target that solves a whole stack in ONE rocSOLVER strided-batched call
(``src/ffi/cpp/rocsolver/batched_eigh_ffi.cc``), the driver per dtype and the stacks it wins on
(measured; the row's comment).  It replaces the solve and nothing else: a complex stack is
still reflected first, and a failed matrix is NaN.  rocSOLVER 3.35 ``zheevd`` -- jaxlib's
per-matrix loop (this leg's route without the row) and the batched call alike -- fails
SILENTLY on some inputs: NaN eigenvectors, finite eigenvalues, info = 0.  Measured (pool log
eigh_probe4, n = 312): 3 of 128 reflected degenerate matrices (multiplicity >= 16) in both
routes, every unreflected real-valued one, and 8 of the 64 unreflected Fe ISDF C_q matrices
(eigh_probe5; the reflector clears all 64); ``zheevdj`` had 0 of 1536, float64 0 of 768.
jaxlib passes such a matrix on as finite eigenvalues with NaN vectors.  This route marks every non-finite or info != 0 matrix
NaN in both outputs, on the device (no host read), and the caller's result check refuses it by
name: the q-batched plans' batch_reshard route checks every stack (GATE
distrib_la_result_check after its retries).  hsuite na_sc's exact ISDF C_q stack
c128[4, 96, 96] (a 40-fold eigenvalue) is one such input (gate case, below the c128 window).
A re-solve of the failed matrices would need the failure count on the host (one sync per
call), so the handler has none.  WORKSPACE: the handler runs a stack in chunks whose rocSOLVER
workspace fits the fixed tile (``BatchedEighRow.tile_bytes``). The shared native query
sizes an explicit u8 result containing that workspace and tridiagonal E; XLA prices it.
A routed stack whose
target is not loadable refuses by GATE ``batched_eigh_target`` (no fallback to the loop).
Gate: ``tests/test_rocsolver_eigh_gate.py`` (residual, orthogonality, eigenvalues and
eigenspaces against ``jnp.linalg.eigh`` on the same GCD).

SINGLE COMPLEX MATRICES: the same ROCm row takes batch 1 in its measured
n=128..3120 window, with an explicit leading batch axis at the native call.
On the actual 3072-state tutorial Gram, the fused reflector/jaxlib expression
was non-finite. Both drivers passed when fed the SAME separately materialized
reflected B, and native vectors passed the back-transform residual on A.
This is evidence of a composition-sensitive failure, not a universal jaxlib
driver defect; the compiler/layout cause is unresolved. This route changes
only the solve boundary to the existing provider. The HAH construction, UPLO contract and
failure gates are unchanged. CPU, CUDA, real single matrices and the existing
small/large-n exclusions retain their previous routes.

A finite single complex128 ROCm matrix that still produces non-finite pairs is
retried on the SAME reflected matrix by the existing Jacobi eigensolver. On
CUDA (where ``cusolverDnZheevd`` has been observed returning NaN on 100%-finite
Hermitian Gram matrices such as 160x160 SVQB panels), any finite 2D or batched
Hermitian matrix whose primary ``jnp.linalg.eigh`` returns non-finite eigenpairs
is likewise retried per failed matrix via :func:`eigh_local_jacobi` with a
one-shot structured warning. The device conditional adds no host synchronization
on the fast path. A missing required target still refuses; invalid (non-finite)
inputs never enter this retry, and failure of both solvers remains non-finite.
The compiled conditional prices its overlapping XLA buffers. Callers add
provider scratch separately through the shared workspace owner: JAX allocates
Jacobi scratch inside its FFI handler. ROCm batched callers retain their
existing result-check and retry policy.

VALID, NOT IDENTICAL.  The batched driver and jaxlib's loop are both backward stable, not
bitwise equal: on exactly degenerate eigenvalues they return different orthonormal bases of
the same eigenspaces, and elsewhere they differ at rounding level.  No caller may depend on
either.  hsuite na_sc does (wave-6 integration, pool logs eighb_*): its outcome follows the
eigensolver's rounding at ``isdf.cplus.factor``'s c128[4, 96, 96] charge C_q stack (40
decoupled rows on one constant diagonal, a 40-fold eigenvalue inside the spectrum).  C+ differs
between the routes by <= 1.9e-8 relative, as each route does from host LAPACK, and the stage
gives: jaxlib's loop, a 0.110 eV tolerance miss; the batched driver, GATE
tangential_zero_ritz (its ``infinite_weight_ok``, a 1e-6 bound on near-null Ritz weight);
jaxlib's loop on a second unitary reflection of the same matrix, PASS.  The stacks are gate
cases (``tests/data/rocsolver_eigh_na_sc_stacks.npz``).
"""

from __future__ import annotations

from typing import NamedTuple

import functools
import logging
import math

import jax
import jax.numpy as jnp
import numpy as np

_LOG = logging.getLogger("lorrax.distrib_la")
_JACOBI_FALLBACK_WARNED: set[tuple[str, str]] = set()

__all__ = ["eigh_local", "eigh_local_jacobi", "EighResult", "COMPLEX_EIGH_ROUTE", "eigh_route",
           "BATCHED_EIGH_ROUTE", "BatchedEighRow", "EighWindow", "batched_eigh_row",
           "batched_workspace_bytes"]


class EighResult(NamedTuple):
    """The fields of ``jnp.linalg.eigh``'s result (whose class is private to jax)."""
    eigenvalues: jax.Array
    eigenvectors: jax.Array


#: How the complex Hermitian eigh is driven, by ``lxkit`` leg key.  Absent = ``jnp.linalg.eigh``.
COMPLEX_EIGH_ROUTE = {"ROCM": "reflector"}


class EighWindow(NamedTuple):
    """One dtype's driver and the stacks it is used for."""
    driver: str          #: rocSOLVER strided-batched driver ("heevd"/"syevd": divide and
                         #: conquer; "heevdj"/"syevdj": Jacobi subproblems, also built)
    min_batch: int       #: smallest stack (product of the leading axes) it takes
    min_n: int           #: smallest matrix side it takes
    max_n: int           #: largest matrix side it takes
    workspace_tiles: int  #: legacy JAX/Jacobi external-scratch model, n x n elements
                          #: (pool log eighc_wsq: c128 2.26-3.80, f64 3.26-4.84); the
                          #: native target uses its exact query and explicit arena instead


class BatchedEighRow(NamedTuple):
    """A leg's native batched solver: its target and, per dtype name, the window it serves."""
    target: str          #: XLA FFI target (distrib_la.loader's table for the leg)
    windows: dict        #: dtype name -> EighWindow
    tile_bytes: int = 1 << 30  #: the fixed tile, ``runtime.tiles.TILE_BYTES`` (a service cannot
                               #: import ``src``; tests/test_rocsolver_eigh_gate.py pins it): the
                               #: handler runs a stack in chunks whose workspace fits it


#: Leg key -> its batched native eigh.  Absent (or a stack outside the row) = the solve is
#: ``jnp.linalg.eigh``.  ROCM windows, one MI250X GCD (pool logs eigh_bench1, eigh_bench2;
#: speedup = jnp.linalg.eigh / target): heevd | syevd, b = 2: 1.9x at n = 40..312, 1.36x at
#: 1960, 1.18x at 3120; b = 16: 10.7x | 12.0x at n = 40, 9.3x | 9.6x at n = 312; b = 64,
#: n = 128: 29.7x | 30.0x. Complex batch 1 addresses the composition-sensitive
#: fused-reflector failure above, not a speed claim. Outside: n = 16 jaxlib's
#: small-n path wins (0.6-0.8x); n = 32 is mixed (c128 1.1-1.27x at b <= 16 but 0.78x at
#: b = 64; f64 0.84-1.08x), so min_n = 40, the smallest n measured to win at every batch
#: (1.86x at b = 2); n > 3120 not measured.  heevdj (eigh_bench3) only
#: wins at n <= 312 and is 2.8x slower than heevd at 16 x 312, so no window takes it.
BATCHED_EIGH_ROUTE = {"ROCM": BatchedEighRow("lorrax_rocsolver_batched_eigh", {
    # min_n = 128, not 40: a STOPGAP for hsuite na_sc's isdf.cplus.factor c128[4, 96, 96] stack.
    # That stage's outcome follows the eigensolver's rounding (VALID, NOT IDENTICAL above): with
    # the batched driver it refuses by GATE tangential_zero_ritz (or, on the exact input, gets
    # rocSOLVER's silent NaN), with jaxlib's loop it misses tolerance by 0.110 eV, with the loop
    # on a second reflection it passes.  Lift this when that stage no longer depends on the
    # solver's rounding.
    "complex128": EighWindow("heevd", min_batch=1, min_n=128, max_n=3120, workspace_tiles=4),
    "float64":    EighWindow("syevd", min_batch=2, min_n=40, max_n=3120, workspace_tiles=5)})}


def _operand_leg_key(a=None):
    """Derive the ``lxkit`` leg key from concrete operand ``a``'s sharding/device, else None."""
    if a is None:
        return None
    from lxkit import LEGS, device_vendor, leg_for_vendor
    from distrib_la.resolve import mesh_platform
    sharding = getattr(a, "sharding", None)
    if sharding is not None:
        mesh = getattr(sharding, "mesh", None)
        if mesh is not None and getattr(getattr(mesh, "devices", None), "size", 0) > 0:
            plat = mesh_platform(mesh)
            return plat if plat in LEGS else None
        dev_set = getattr(sharding, "device_set", None)
        if dev_set:
            leg = leg_for_vendor(device_vendor(next(iter(dev_set))))
            return None if leg is None else leg.key
    if not isinstance(a, jax.core.Tracer):
        devs_fn = getattr(a, "devices", None)
        if callable(devs_fn):
            devs = devs_fn()
            if devs:
                leg = leg_for_vendor(device_vendor(next(iter(devs))))
                return None if leg is None else leg.key
    return None


def _process_leg_key():
    from lxkit import device_vendor, leg_for_vendor
    leg = leg_for_vendor(device_vendor(jax.devices()[0]))
    return None if leg is None else leg.key


_DEFAULT_PROCESS_LEG_KEY = _process_leg_key


def _resolve_leg_key(a=None, leg_key=None):
    if leg_key is not None:
        return leg_key
    if _process_leg_key is not _DEFAULT_PROCESS_LEG_KEY:
        return _process_leg_key()
    op_leg = _operand_leg_key(a)
    return op_leg if op_leg is not None else _process_leg_key()


def eigh_route(dtype, leg_key=None):
    """The route this leg uses for ``dtype`` (None = ``jnp.linalg.eigh`` unchanged)."""
    if not jnp.issubdtype(dtype, jnp.complexfloating):
        return None
    return COMPLEX_EIGH_ROUTE.get(_resolve_leg_key(leg_key=leg_key))


def batched_eigh_row(shape, dtype, leg_key=None):
    """The :data:`BATCHED_EIGH_ROUTE` row that solves a ``shape``/``dtype`` stack, or None."""
    row = BATCHED_EIGH_ROUTE.get(_resolve_leg_key(leg_key=leg_key))
    win = None if row is None else row.windows.get(np.dtype(dtype).name)
    if win is None or len(shape) < 2:
        return None
    if math.prod(shape[:-2]) < win.min_batch or not win.min_n <= shape[-1] <= win.max_n:
        return None
    return row


def _workspace_bytes(shape, dtype, driver, tile_bytes, *, lower=1):
    """Exact explicit native arena, from the execution owner's cached chunk plan.

    Shape-only: the native query may create a handle but allocates no matrix
    or queried arena. Only the native qualified driver is queried here.
    """
    import ctypes
    from distrib_la.loader import get_lib
    query_name = "lrx_rocsolver_eigh_workspace_bytes"
    lib = get_lib("ROCM")
    if not hasattr(lib, query_name):
        raise RuntimeError(f"GATE local_eigh_workspace: native provider must export {query_name}; rebuild the whole native pair")
    query = getattr(lib, query_name)
    query.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64),
                      ctypes.c_void_p, ctypes.c_size_t]
    query.restype = ctypes.c_int
    n, batch = int(shape[-1]), math.prod(shape[:-2])
    kind = {"float64": 1, "complex128": 3}[np.dtype(dtype).name]
    out, error = ctypes.c_uint64(), ctypes.create_string_buffer(512)
    status = query(kind, n, batch, int(lower), int(driver.endswith("j")), int(tile_bytes),
                   ctypes.byref(out), error, ctypes.sizeof(error))
    if status:
        raise RuntimeError(f"GATE local_eigh_workspace: shape={shape}, dtype={dtype}, driver={driver}: "
                           + error.value.decode("utf-8", errors="replace"))
    return int(out.value)


def batched_workspace_bytes(shape, dtype, leg_key=None):
    """The routed native target's explicit arena bytes, not external scratch.

    Zero means this shape does not use the target. A missing or failed query
    refuses; it is never replaced by a zero or a measured workspace guess.
    """
    row = batched_eigh_row(shape, dtype, leg_key)
    if row is None:
        return 0
    return _workspace_bytes(shape, dtype, row.windows[np.dtype(dtype).name].driver, row.tile_bytes)


def _require_target(target, leg=None):
    from distrib_la.loader import probe_target
    leg = _resolve_leg_key(leg_key=leg)
    usable, reason = probe_target(target, leg)        # loads the leg and registers its targets
    if not usable:
        raise RuntimeError(f"GATE batched_eigh_target: got: {target} unusable on {leg}: {reason}; "
                           f"want: the leg built with src/ffi/cpp/rocsolver (BATCHED_EIGH_ROUTE row)")


def _batched_call(target, a, driver, tile_bytes):
    """One strided-batched rocSOLVER call on a stack of FULL Hermitian matrices.

    The handler reads the row-major buffer as column-major, i.e. solves A^T = conj(A), whose
    eigenvectors are conj(V); its in-place result read row-major is conj(V)^T, so V = R^H."""
    real = jnp.finfo(a.dtype).dtype
    arena = _workspace_bytes(a.shape, a.dtype, driver, tile_bytes)
    r, w, info, _arena = jax.ffi.ffi_call(
        target,
        (jax.ShapeDtypeStruct(a.shape, a.dtype), jax.ShapeDtypeStruct(a.shape[:-1], real),
         jax.ShapeDtypeStruct(a.shape[:-2], jnp.int32),
         jax.ShapeDtypeStruct((arena,), jnp.uint8)),
        vmap_method="sequential")(a, lower=np.int64(1), jacobi=np.int64(driver.endswith("j")),
                                     tile_bytes=np.int64(tile_bytes))
    from lxkit import mark_varying, varying_axes
    axes = tuple(sorted(varying_axes(a)))
    r, w, info = (mark_varying(value, axes) for value in (r, w, info))
    return w, jnp.conj(jnp.swapaxes(r, -1, -2)), info


def _failed(w, v, info):
    """Per matrix: rocSOLVER reported failure, or (its silent mode) left a non-finite pair."""
    return (info != 0) | ~jnp.all(jnp.isfinite(v), axis=(-2, -1)) | ~jnp.all(jnp.isfinite(w), axis=-1)


def _native_batched_eigh(row, a, *, leg=None):
    """eigh of a stack of full Hermitian matrices by ``row`` (one FFI call; no device control
    flow, no host read).  A matrix rocSOLVER reports failed, or leaves non-finite with info = 0
    (its silent mode, module docstring), is NaN in both w and v, on the device: jaxlib's failure
    contract, made explicit, for the caller's result check to refuse by name."""
    if leg is None:
        _require_target(row.target)
    else:
        _require_target(row.target, leg)
    win = row.windows[np.dtype(a.dtype).name]
    w, v, info = _batched_call(row.target, a, win.driver, row.tile_bytes)
    bad = _failed(w, v, info)
    w = jnp.where(bad[..., None], jnp.nan, w)
    v = jnp.where(bad[..., None, None], jnp.nan, v)
    return w, v


def _warn_jacobi_fallback_once(leg: str, shape: tuple[int, ...], dtype) -> None:
    """Emit one structured warning per ``(leg, dtype)`` when Jacobi fallback fires."""
    dtype_name = np.dtype(dtype).name
    key = (str(leg), dtype_name)
    if key in _JACOBI_FALLBACK_WARNED:
        return
    _JACOBI_FALLBACK_WARNED.add(key)
    shape_t = tuple(int(s) for s in shape)
    _LOG.warning(
        f"local_eigh[{leg}]: primary eigensolver returned non-finite eigenpairs on a "
        f"finite Hermitian matrix (shape={shape_t}, dtype={dtype_name}); "
        f"retried via eigh_local_jacobi",
        extra={"lorrax": {
            "id": "local_eigh_jacobi_fallback",
            "found": ("eigh_local", f"non-finite output on finite {dtype_name} {shape_t} ({leg})"),
            "needs": "finite Hermitian eigenpairs (retried automatically via eigh_local_jacobi)",
        }},
    )


def _jacobi_repair_batch(b, w, v, need_retry, *, jacobi_fn=None):
    """Repair ONLY the failed matrices in a batched stack via :func:`eigh_local_jacobi`."""
    fn = eigh_local_jacobi if jacobi_fn is None else jacobi_fn
    n = int(b.shape[-1])
    batch_shape = b.shape[:-2]
    b_flat = b.reshape((-1, n, n))
    w_flat = w.reshape((-1, n))
    v_flat = v.reshape((-1, n, n))
    r_flat = need_retry.reshape((-1,))

    def _row(args):
        mat, val, vec, do_retry = args
        return jax.lax.cond(
            do_retry,
            lambda _: tuple(fn(mat)),
            lambda _: (val, vec),
            operand=None,
        )

    w_rep, v_rep = jax.lax.map(_row, (b_flat, w_flat, v_flat, r_flat))
    return w_rep.reshape(batch_shape + (n,)), v_rep.reshape(batch_shape + (n, n))


def _retry_nonfinite_with_jacobi_body(b, w, v, *, leg: str, jacobi_fn):
    a_fin = jnp.all(jnp.isfinite(b), axis=(-2, -1))
    out_fin = (jnp.all(jnp.isfinite(w), axis=-1)
               & jnp.all(jnp.isfinite(v), axis=(-2, -1)))
    need_retry = a_fin & ~out_fin
    any_retry = jnp.any(need_retry)
    shape_t = tuple(int(s) for s in b.shape)
    dtype_b = b.dtype

    def _retry(_):
        if leg == "CUDA":
            jax.debug.callback(
                lambda flag, _leg=leg, _sh=shape_t, _dt=dtype_b: (
                    _warn_jacobi_fallback_once(_leg, _sh, _dt)
                    if bool(np.asarray(flag).any()) else None
                ),
                any_retry,
            )
        if b.ndim == 2:
            return tuple(jacobi_fn(b))
        return _jacobi_repair_batch(b, w, v, need_retry, jacobi_fn=jacobi_fn)

    return jax.lax.cond(any_retry, _retry, lambda _: (w, v), operand=None)


@functools.lru_cache(maxsize=64)
def _eager_jacobi_retry_program(leg: str, ndim: int, jacobi_fn):
    """Cached symmetric ``lax.cond`` JIT wrapper for eager GPU Jacobi retries.

    Every rank compiles and runs the exact same ``lax.cond`` program
    regardless of whether its local matrix triggered ``any_retry``,
    preventing single-rank ``_compile_sequence`` drift on eager calls.
    """
    @jax.jit
    def _run(b, w, v):
        return _retry_nonfinite_with_jacobi_body(
            b, w, v, leg=leg, jacobi_fn=jacobi_fn,
        )

    return _run


def _retry_nonfinite_with_jacobi(b, w, v, *, leg: str | None):
    """Retry finite Hermitian matrices whose GPU eigensolve returned non-finite pairs.

    Both CUDA and ROCm retry any 2D or batched inexact Hermitian stack
    (re-solving only the failed slice(s) in a batch; ROCm leaves complex64
    untouched per its measured route). CUDA logs a one-shot structured warning
    inside traced graphs; ROCm omits the host callback inside traced graphs
    (preserving JAX 0.9.1 persistent compile cache). Eager calls route
    symmetrically through :func:`_eager_jacobi_retry_program` so every rank
    advances compile order identically even when only one rank fails.
    Non-finite inputs never trigger a retry and remain non-finite.
    """
    if leg not in ("ROCM", "CUDA"):
        return w, v
    if leg == "ROCM" and b.dtype == jnp.complex64:
        return w, v
    if b.ndim < 2 or b.shape[-1] == 0 or not jnp.issubdtype(b.dtype, jnp.inexact):
        return w, v
    if b.ndim > 2 and math.prod(b.shape[:-2]) == 0:
        return w, v

    is_traced = (
        isinstance(b, jax.core.Tracer)
        or isinstance(w, jax.core.Tracer)
        or isinstance(v, jax.core.Tracer)
    )
    if not is_traced:
        if (
            eigh_local_jacobi is _DEFAULT_EIGH_LOCAL_JACOBI
            and (_operand_leg_key(b) or "").lower() == "cpu"
        ):
            # jaxlib's EighImplementation.JACOBI is GPU-only (NotImplementedError
            # on CPU); this static device check is identical on all ranks and only
            # fires when a CPU test fakes _process_leg_key without mocking Jacobi.
            return w, v
        return _eager_jacobi_retry_program(leg, b.ndim, eigh_local_jacobi)(b, w, v)
    return _retry_nonfinite_with_jacobi_body(
        b, w, v, leg=leg, jacobi_fn=eigh_local_jacobi,
    )


def _solve(b, *, leg=None):
    """The solve of a full Hermitian stack: the leg's batched target where its row covers the
    stack, else ``jnp.linalg.eigh``. A finite Hermitian matrix whose preferred GPU
    solver returns non-finite pairs is retried by the existing Jacobi owner on
    this SAME matrix (CUDA and ROCm: 2D or batched, real or complex). Both
    failures remain non-finite."""
    eff_leg = _resolve_leg_key(b, leg)
    row = batched_eigh_row(b.shape, b.dtype, eff_leg)
    if row is None:
        result = jnp.linalg.eigh(b)
    elif b.ndim == 2:
        w, v = (_native_batched_eigh(row, b[None]) if leg is None
                else _native_batched_eigh(row, b[None], leg=leg))
        result = w[0], v[0]
    else:
        result = (_native_batched_eigh(row, b) if leg is None
                  else _native_batched_eigh(row, b, leg=leg))
    w, v = result
    return _retry_nonfinite_with_jacobi(b, w, v, leg=eff_leg)


def _full(a, UPLO, symmetrize_input):
    """The full Hermitian matrix ``jnp.linalg.eigh(a, UPLO, symmetrize_input)`` solves."""
    if symmetrize_input:
        return (a + jnp.conj(jnp.swapaxes(a, -1, -2))) / 2
    if UPLO == "U":
        return jnp.triu(a) + jnp.conj(jnp.swapaxes(jnp.triu(a, 1), -1, -2))
    return jnp.tril(a) + jnp.conj(jnp.swapaxes(jnp.tril(a, -1), -1, -2))


def _reflector(n, dtype):
    """A fixed, dense, unit complex vector u (no zero, no real-only entry): deterministic in n."""
    j = jnp.arange(n, dtype=jnp.finfo(dtype).dtype)
    u = (1.5 + jnp.cos(1.3 * j)) * jnp.exp(1j * (0.7548776662466927 * j * j + 0.5698402909980532 * j))
    u = u.astype(dtype)
    return u / jnp.linalg.norm(u)


def _reflected_eigh(a, UPLO, symmetrize_input, solve=None, *, leg=None):
    """eigh of A via B = H A H, H = I - 2 u u^H (Hermitian, unitary): same spectrum, V = H V_B.
    ``solve`` (default :func:`_solve`, the leg's) solves the full Hermitian B."""
    a = _full(a, UPLO, symmetrize_input)
    # A scalar matrix (alpha I, including the zero matrix of an empty padded slot)
    # commutes with every unitary, so H A H = A keeps its degenerate structure and
    # rocSOLVER zheevd fails on it; substitute a well-separated diagonal BEFORE
    # reflecting so _solve never wastes a 4-30x Jacobi fallback on scalar slots,
    # then restore the exact (real(alpha), I) eigenpairs.
    n = a.shape[-1]
    eye = jnp.eye(n, dtype=a.dtype)
    alpha = a[..., :1, :1]
    scalar = jnp.all(a == alpha * eye, axis=(-2, -1))
    safe_diag = jnp.diag(
        1.0 + jnp.arange(n, dtype=a.real.dtype) / float(max(n, 1))
    ).astype(a.dtype)
    a_solve = jnp.where(scalar[..., None, None], safe_diag, a)
    u = _reflector(n, a.dtype)
    au = a_solve @ u                               # A_solve u     (..., n)
    uau = jnp.real(jnp.einsum("i,...i->...", jnp.conj(u), au))[..., None, None]
    # H A H = A - 2 u (A u)^H - 2 (A u) u^H + 4 (u^H A u) u u^H
    b = (a_solve - 2 * u[:, None] * jnp.conj(au)[..., None, :]
         - 2 * au[..., :, None] * jnp.conj(u)[None, :]
         + 4 * uau * (u[:, None] * jnp.conj(u)[None, :]))
    w, vb = _solve(b, leg=leg) if solve is None else solve(b)
    v = vb - 2 * u[:, None] * jnp.einsum("i,...ij->...j", jnp.conj(u), vb)[..., None, :]
    w = jnp.where(scalar[..., None], jnp.broadcast_to(jnp.real(alpha[..., 0]), w.shape), w)
    v = jnp.where(scalar[..., None, None], jnp.broadcast_to(eye, v.shape), v)
    return w, v


def eigh_local_jacobi(a):
    """``(w, v)`` of a full Hermitian stack by jaxlib's Jacobi eigensolver (rocSOLVER/cuSOLVER
    syevj/heevj), ascending.  The re-solve route of a caller whose round reported non-finite
    eigenpairs from :func:`eigh_local` (the rocSOLVER zheevd silent mode, module docstring); never
    the first solve (4-30x slower; measured XLA temp equal to the default solver's at n 234-3120)."""
    try:
        from jax.lax.linalg import EighImplementation
    except ImportError:                               # jax 0.9.1 keeps the enum private
        from jax._src.lax.linalg import EighImplementation
    v, w = jax.lax.linalg.eigh(jnp.asarray(a), symmetrize_input=True, sort_eigenvalues=True,
                               implementation=EighImplementation.JACOBI)
    return EighResult(w, v)


_DEFAULT_EIGH_LOCAL_JACOBI = eigh_local_jacobi


def eigh_local(a, UPLO=None, symmetrize_input=True):
    """``jnp.linalg.eigh(a, UPLO, symmetrize_input)``: ascending eigenvalues and the
    eigenvector columns, batched over leading axes, driven by the leg's route."""
    a = jnp.asarray(a)
    op_leg = _operand_leg_key(a) if _process_leg_key is _DEFAULT_PROCESS_LEG_KEY else None
    leg = op_leg if op_leg is not None else _process_leg_key()
    route = eigh_route(a.dtype, leg)
    row = None if route is not None else batched_eigh_row(a.shape, a.dtype, leg)
    if route is None and row is None:
        if leg not in ("CUDA", "ROCM"):
            return jnp.linalg.eigh(a, UPLO=UPLO, symmetrize_input=symmetrize_input)
        if UPLO not in (None, "L", "U"):
            raise ValueError(f"UPLO must be 'L' or 'U', got {UPLO!r}")
        w, v = jnp.linalg.eigh(a, UPLO=UPLO, symmetrize_input=symmetrize_input)
        full_a = a if symmetrize_input else _full(a, UPLO, False)
        w, v = _retry_nonfinite_with_jacobi(full_a, w, v, leg=leg)
        return EighResult(w, v)
    if UPLO not in (None, "L", "U"):
        raise ValueError(f"UPLO must be 'L' or 'U', got {UPLO!r}")
    if route is None:                               # a real stack the batched row covers
        return EighResult(*_solve(_full(a, UPLO, symmetrize_input), leg=op_leg))
    if route == "reflector":
        return EighResult(*_reflected_eigh(a, UPLO, symmetrize_input, leg=op_leg))
    raise ValueError(f"unknown complex eigh route {route!r}")
