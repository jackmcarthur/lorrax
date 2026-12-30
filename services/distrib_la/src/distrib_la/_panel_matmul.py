"""Native 2-D face GEMM: batched SUMMA over bounded band panels on the square mesh."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from jax import shard_map
from lxkit import to_transpose_partner
from .resolve import mesh_platform
from ._active_local import active_local_route


def cuda_lhs_compiler_options(mesh) -> dict[str, bool | int] | None:
    """CUDA-only latency-hiding scheduler options for multi-GPU SUMMA kernels.

    Enabled ONLY on multi-GPU CUDA meshes (``px > 1`` and ``py > 1``) so
    XLA overlaps ``panel_matmul``'s prefetched panel all-gathers behind the
    local GEMMs.  A panel starts two (A over ``y``, B over ``x``) and the
    scheduler keeps one collective in flight unless told otherwise.
    Returns ``None`` on ROCm (avoids RCCL async-collective
    cross-communicator deadlocks), CPU, and 1x1 meshes.
    """
    from lxkit import leg_for_platform
    if not leg_for_platform(mesh_platform(mesh)).supports_async_collectives:
        return None
    px = int(mesh.shape.get("x", 1))
    py = int(mesh.shape.get("y", 1))
    if px <= 1 or py <= 1:
        return None
    return {"xla_gpu_enable_latency_hiding_scheduler": True,
            "xla_gpu_experimental_parallel_collective_overlap_limit": 2}


def _has_tracer(obj) -> bool:
    for leaf in jax.tree.leaves(obj):
        if isinstance(leaf, jax.core.Tracer):
            return True
    return False


class _CudaLhsJit:
    """Trace-safe ``jax.jit`` wrapper applying CUDA LHS only at top level.

    JAX rejects ``compiler_options`` on nested ``jax.jit`` calls (including
    ``jax.eval_shape`` and outer ``jax.jit``/``lax.scan``).  Concrete
    top-level calls and ``.lower(...)`` run the CUDA LHS-scheduled executable;
    traced (nested) calls fall back to the identical plain ``jax.jit``
    without ``compiler_options`` or buffer donation.
    """

    def __init__(self, fn, compiler_options: dict[str, bool | int], jit_kwargs: dict):
        self._fn = fn
        self.compiler_options = dict(compiler_options)
        top_kwargs = dict(jit_kwargs)
        top_kwargs.pop("compiler_options", None)
        self._top = jax.jit(fn, compiler_options=(self.compiler_options or None), **top_kwargs)
        nested_kwargs = {
            k: v for k, v in top_kwargs.items()
            if k not in ("donate_argnums", "donate_argnames")
        }
        self._nested = jax.jit(fn, **nested_kwargs)

    def __call__(self, *args, **kwargs):
        if _has_tracer(args) or (kwargs and _has_tracer(kwargs)):
            return self._nested(*args, **kwargs)
        return self._top(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self._top.lower(*args, **kwargs)

    def trace(self, *args, **kwargs):
        return self._top.trace(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._top, name)


def cuda_lhs_jit(mesh, fn=None, **jit_kwargs):
    """Wrap ``fn`` in ``jax.jit`` with top-level-only CUDA LHS and trace-safe donation."""
    def _wrap(target):
        opts = cuda_lhs_compiler_options(mesh)
        has_donate = (
            jit_kwargs.get("donate_argnums") not in (None, (), [])
            or jit_kwargs.get("donate_argnames") not in (None, (), [], "")
        )
        if opts is None and not has_donate:
            return jax.jit(target, **jit_kwargs)
        return _CudaLhsJit(target, opts or {}, jit_kwargs)

    return _wrap if fn is None else _wrap(fn)


# Kernel lessons: the batched 2-D SUMMA Green build (numbers: sandbox claim ids).
# Over plain JAX: none; it is XLA collectives plus the local active-range GEMM, 1.03-1.43x slower
#   than the retired band-complete XLA gather, kept by the layout rule, not for speed (2949).
#   Against cuBLASMp (one SUMMA per k, fenced into the XLA stream): 1.6-2.7x faster, except Fe 8^3
#   at P16 (7.37 vs 5.11 ms) (2949).
# Did not pay: cuBLASMp for G, faster only in CrI3 conduction windows (1.16 vs 1.66 ms), 31.5 vs
#   6.8 ms on Fe 8^3 (2949); two K/2 panels, 1.85 ms at P16 but every band live on a rank, refused
#   (2951); panels held across a Sigma call, 1/p_x of psi per rank, withdrawn (2944); holding only
#   the first panel, Sigma tau -1 to -3% for 30 MB (2953, branch); conjugating the finished partner
#   tile, Fe 4^3 W peak 1.50 -> 1.59 GB (2951).
# Overlap: under XLA's default scheduler the prefetched gather runs on the compute stream, 0.01-0.02
#   ms per tau node overlapped (2953).  The latency-hiding scheduler hides it (Sigma tau -4 to -6% at
#   P16; 2953, 2958) but stays off: +0.5 GB/rank unpriced (2953), and before 676eeb9a2 remat
#   reordered a loop-counter read under it (2961).  Switched on it hid B's gather only: A's was turned
#   row-major on arrival and one collective was in flight, so A's waited for no GEMM and every GEMM for
#   A's.  Both gathers behind the GEMM: 12800^2 times 12800x1600 on 4 A100s 47.3 -> 35.8 ms, bitwise;
#   either change alone 0 % (2026-12-30).
# Decides it: at P16 the band-panel exchange is most of a build (all-gathers 1.2 of 1.85 ms; 2949).
def panel_matmul(a, b, *, mesh, panel_bytes, bounds=None, weights=None, partner=False,
                 transa="N", transb="N", compiler_options=None, c=None,
                 alpha=1.0, beta=1.0, conj_b=False):
    """Multiply face matrices by a batched 2-D SUMMA over bounded contraction panels.

    Parameters
    ----------
    a : jax.Array
        Complex/real [q,m,k], sharded P(None,'x','y').
    b : jax.Array
        [q,k,n] with the same face layout.
    mesh : jax.sharding.Mesh
        Named x/y processor axes, a square mesh (decisions.md, square meshes).
        Matrix extents are already mesh-padded.
    panel_bytes : int
        Caller-admitted bytes per rank for the two live operand panels.
        Output and input faces are accounted for separately by the caller.
    bounds : jax.Array, optional
        Integer (q,2), replicated: per batch row, the half-open contraction
        interval [lo, hi) outside which the caller has already zeroed a (or
        b).  Each panel's local product runs only over the interval's columns
        in that panel (the local active-range GEMM), so the dropped columns
        cost no flops; the result is the same product.
    weights : jax.Array, optional
        (q,k) replicated contraction weights, ``a·diag(w)·b``.  Each panel's
        slice of ``a`` is scaled on its way into the all-gather, so no
        weighted copy of ``a`` is made.
    partner : bool
        Also return the conjugate-face
        product ``conj(a)·diag(w)·conj(b)`` from the SAME panel exchange,
        each gathered panel conjugated before its own local GEMM (no
        conjugated copy of a tile).  Returns the pair.

    transa, transb : str
        ``'N'``, ``'T'`` or ``'C'``: ``a`` is then
        given as ``op(a)``'s transpose ``[q, k, m]`` (``b`` as ``[q, n, k]``)
        on the face, and its tile is moved to the transposed grid position
        by one ``ppermute`` and transposed locally, which on a square mesh is
        exactly the N-layout tile, so the panel loop runs unchanged. No
        distributed transpose, no second tile copy.
    compiler_options : dict, optional
        Passed to the kernel's ``jax.jit`` (the latency-hiding scheduler,
        which overlaps the prefetched panel gathers with the local GEMM).
    c : jax.Array, optional
        ``[q, m, n]`` on the output face: ``beta * c + alpha * op(a) @ op(b)``
        is accumulated into it from the first panel on (``beta`` applied on
        panel 0, ``1.0`` on panels ``>= 1``).  Top-level calls donate ``c``
        (inside an outer ``jit`` nested donation is stripped so the caller's
        own donation applies), so no output-sized product is formed beside it.
        Not with ``partner``.
    alpha, beta : float or complex, optional
        GEMM scalars (default ``1.0``).  ``beta`` applies only when ``c`` is
        given; ``beta == 0`` ignores ``c`` (BLAS semantics).

    Returns
    -------
    jax.Array
        ``a @ b`` ``[q, m, n]`` on the x/y output face. Units
        multiply without any normalization. The output always stays x/y
        tiled; no rank ever holds a band-complete panel (on a p x p mesh a
        panel spans at most K/p contraction columns), and exchanged panels
        never exceed ``panel_bytes`` per rank, or one contraction column.  Every batch row rides in each
        panel exchange and each local GEMM: one collective per panel, not per q.

    Notes
    -----
    Measured against the alternatives (A100-40GB, per complex Green-sized
    product, CrI3 8x8 q=10 m=n=2904 k=144 / Fe 8³ q=59 m=n=2560 k=120):
    at P4 (2x2) the full-k gather (retired: band-complete) takes 2.68 / 6.59
    ms, this route (two K/2 panels) 3.22 / 6.79, cuBLASMp (one SUMMA per q)
    6.68 / 10.95; at P16 (4x4) the gather 1.86 / 5.14, this route (four /
    five K/p-bounded panels) 2.57 / 7.37, two K/2 panels 1.85 / 5.95 (every
    band column live on a rank: refused), cuBLASMp 6.88 / 5.11.
    """
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    if a.ndim not in (3, 4) or b.ndim not in (3, 4) or a.dtype != b.dtype:
        raise ValueError('panel_matmul requires rank-3/4 A and rank-3/4 B of one dtype')
    if a.ndim == 4 and transa != 'N':
        raise ValueError('panel_matmul: rank-4 spin-centroid A requires transa="N"')
    if b.ndim == 4 and transb != 'N':
        raise ValueError('panel_matmul: rank-4 spin-centroid B requires transb="N"')
    if px != py:
        raise ValueError('panel_matmul requires a square mesh')
    if transa not in ('N', 'T', 'C') or transb not in ('N', 'T', 'C'):
        raise ValueError('panel_matmul: transa/transb must be N, T or C')
    if (transa != 'N' or transb != 'N') and (partner or weights is not None or conj_b):
        raise ValueError('panel_matmul: transposed operands take no weights, partner, or conj_b')
    if c is not None and partner:
        raise ValueError('panel_matmul: an accumulator c is not taken with partner')
    alpha_c = complex(alpha)
    beta_c = complex(beta) if c is not None else 0j
    if a.dtype.kind != 'c' and (alpha_c.imag or beta_c.imag):
        raise ValueError('panel_matmul: alpha/beta must be real for a real operand dtype')
    if c is not None and beta_c == 0:
        c = None
    if a.ndim == 4:
        q, k, a_spin, a_mu = int(a.shape[0]), int(a.shape[1]), int(a.shape[2]), int(a.shape[3])
        if a_mu % px:
            raise ValueError('panel_matmul: rank-4 A trailing centroid extent must tile px')
        m = a_spin * a_mu
    else:
        a_spin = 0
        q, m, k = (a.shape[0], a.shape[2], a.shape[1]) if transa != 'N' else a.shape
    if b.ndim == 4:
        kb, b_spin, b_nu = int(b.shape[1]), int(b.shape[2]), int(b.shape[3])
        if b_nu % py:
            raise ValueError('panel_matmul: rank-4 B trailing centroid extent must tile py')
        n = b_spin * b_nu
    else:
        b_spin = 0
        kb, n = (b.shape[-1], b.shape[-2]) if transb != 'N' else (b.shape[-2], b.shape[-1])
    if b.shape[0] != q or kb != k:
        raise ValueError('panel_matmul batch/contraction extents disagree')
    if m % px or k % px or n % px:
        raise ValueError('panel_matmul requires producer-padded face extents')
    if c is not None and c.dtype != a.dtype:
        raise ValueError(f'panel_matmul: c has dtype {c.dtype}, operand dtype {a.dtype}')
    if c is not None and tuple(c.shape) != (q, m, n):
        raise ValueError(f'panel_matmul: c has shape {tuple(c.shape)}, the product {(q, m, n)}')
    if q == 0 or m == 0 or n == 0 or k == 0:
        if bounds is not None:
            jnp.asarray(bounds, jnp.int32).reshape(q, 2)
        if weights is not None:
            jnp.asarray(weights, a.dtype).reshape(q, k)
        if k == 0 and c is not None:
            if beta_c == 1.0:
                return c
            b_sc = jnp.asarray(beta_c.real if c.dtype.kind != 'c' else beta_c, c.dtype)
            return b_sc * c
        return _empty_face_kernel(mesh, q, m, n, a.dtype, bool(partner))()
    per_column = a.dtype.itemsize * q * (m // px + n // py)
    limit = max(1, k) if per_column <= 0 else max(1, int(panel_bytes) // per_column)   # at least one column per panel
    width = _interleaved_width(k, px, limit)
    in_trace = (
        isinstance(a, jax.core.Tracer)
        or isinstance(b, jax.core.Tracer)
        or isinstance(c, jax.core.Tracer)
        or isinstance(bounds, jax.core.Tracer)
        or isinstance(weights, jax.core.Tracer)
    )
    if in_trace:
        # Nested jax.jit rejects compiler_options; outer stage JITs supply
        # cuda_lhs_compiler_options(mesh) at top level instead.
        eff_opts = False
    elif compiler_options is None:
        eff_opts = None
    elif compiler_options is False:
        eff_opts = False
    else:
        eff_opts = tuple(sorted(compiler_options.items()))
    donate = (c is not None) and (not in_trace)
    fp64 = a.dtype in (jnp.float64, jnp.complex128)
    kernel = _interleaved_kernel(
        mesh, q, m, k, n, width, bounds is not None, weights is not None,
        bool(partner), transa, transb, eff_opts, c is not None,
        (alpha_c.real, alpha_c.imag), (beta_c.real, beta_c.imag), donate, fp64,
        bool(conj_b), b_spin, a_spin)
    args = (a, b) + (() if c is None else (c,))
    if bounds is not None:
        args += (jnp.asarray(bounds, jnp.int32).reshape(q, 2),)
    if weights is not None:
        args += (jnp.asarray(weights, a.dtype).reshape(q, k),)
    return kernel(*args)


@lru_cache(maxsize=32)
def _empty_face_kernel(mesh, q: int, m: int, n: int, dtype, partner: bool):
    """Cached zero-communication empty face output for zero-extent ``panel_matmul``."""
    p = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    out_spec = (P(None, 'x', 'y'), P(None, 'x', 'y')) if partner else P(None, 'x', 'y')

    def _local():
        z = jnp.zeros((q, m // p, n // p), dtype)
        return (z, z) if partner else z

    sm = shard_map(_local, mesh=mesh, in_specs=(), out_specs=out_spec, check_vma=False)
    return jax.jit(sm, out_shardings=(face, face) if partner else face)


def _interleaved_width(k, p, limit):
    """Local columns ``w`` per panel: ``p·w <= K/p`` and two live panels within ``limit`` columns.

    The width is balanced over the ``ceil(kl/cap)`` panels the cap forces (``kl = K/p``), so
    the last panel's zero-padded columns number ``ceil(kl/w)·w - kl < min(w, n_panel)``.
    """
    kl = k // p
    if kl <= 0:
        return 0
    cap = max(1, min(limit // (2 * p), kl // p if p > 1 else kl))
    n_panel = -(-kl // cap)
    return -(-kl // n_panel)


_PREPARED_TARGET = "lorrax_cublas_local_prepared_active_range_gemm"
_PREPARED_WORKSPACE_BYTES = 4 * 1024 * 1024


def _prepared_native(a, b, c, *, active_bounds, alpha, beta):
    """Full-panel cuBLAS/rocBLAS in-place beta=1 accumulation (compile-time bounds attr)."""
    output = jax.ShapeDtypeStruct((a.shape[0], a.shape[1], b.shape[2]), a.dtype)
    workspace = jax.ShapeDtypeStruct((_PREPARED_WORKSPACE_BYTES,), jnp.uint8)
    call = jax.ffi.ffi_call(
        _PREPARED_TARGET, (output, workspace),
        input_layouts=[(0, 1, 2), (0, 1, 2), (0, 1, 2)],
        output_layouts=[(0, 1, 2), (0,)],
        input_output_aliases={2: 0}, vmap_method="sequential",
    )
    result, _ = call(
        a, b, c,
        nq=a.shape[0], m=a.shape[1], k=a.shape[2], n=b.shape[2],
        alpha_re=float(alpha.real), alpha_im=float(alpha.imag),
        beta_re=float(beta.real), beta_im=float(beta.imag),
        active_bounds=active_bounds,
    )
    return result


def _panel_contraction(mesh, active=True, *, fp64=True):
    """``(left, right, bounds, c, weights=None, conj_b=False, alpha=1, beta=None)``:
    ``beta * c + alpha * left[:, :, lo:hi] @ diag(weights) @ op(right[:, lo:hi])`` per row
    (``c=None``: fresh product; ``conj_b=True``: ``conj(right)`` on load),
    accumulating in place (``c`` aliased to the result).
    ``active=False`` on GPU uses the prepared cuBLAS/rocBLAS target for full-K
    in-place accumulation (no host bounds read, no stream sync).  Both native
    device handlers are FP64/C128-only, so ``fp64=False`` always uses the pure
    JAX active/matmul route."""
    platform = mesh_platform(mesh)
    route = active_local_route(platform) if fp64 else "xla"
    if not active and route == "device":
        from .loader import probe_target
        usable, reason = probe_target(_PREPARED_TARGET, platform)
        if not usable:
            raise RuntimeError("local prepared active cuBLAS GEMM is unavailable: " + reason)

        def contract(left, right, bounds, c, *, weights=None, conj_b=False, alpha=1.0, beta=None):
            if weights is not None:
                left = left * weights[:, None, :].astype(left.dtype)
            if conj_b and right.dtype.kind == "c":
                right = jnp.conj(right)
            every = np.array([0, left.shape[2]], np.int64)
            a_val = np.complex128(alpha)
            b_val = np.complex128(1.0 if beta is None else beta)
            return _prepared_native(left, right, c, active_bounds=every, alpha=a_val, beta=b_val)
    elif route == "device":
        from ._active_local_device import device_call, require_active_local_device
        require_active_local_device(platform)

        def contract(left, right, bounds, c, *, weights=None, conj_b=False, alpha=1.0, beta=None):
            w = None if weights is None else weights.astype(left.dtype)
            if bounds is None:
                bounds = jnp.asarray(np.broadcast_to(
                    np.array([0, left.shape[2]], np.int32), (left.shape[0], 2)))
            a_val = np.complex128(alpha)
            b_val = np.complex128(0.0 if c is None else (1.0 if beta is None else beta))
            return device_call(left, right, bounds, w, c,
                               alpha=a_val, beta=b_val, conj_b=conj_b)
    else:
        from ._active_local import active_local_matmul

        def contract(left, right, bounds, c, *, weights=None, conj_b=False, alpha=1.0, beta=None):
            a_val = complex(alpha)
            b_val = complex(0.0 if c is None else (1.0 if beta is None else beta))
            if conj_b and right.dtype.kind == "c":
                right = jnp.conj(right)
            if bounds is None:
                if weights is not None:
                    left = left * weights[:, None, :].astype(left.dtype)
                prod = left @ right
                if a_val != 1.0:
                    a_sc = jnp.asarray(a_val.real if left.dtype.kind != "c" else a_val, left.dtype)
                    prod = a_sc * prod
                if c is None or b_val == 0.0:
                    return prod
                if b_val != 1.0:
                    b_sc = jnp.asarray(b_val.real if c.dtype.kind != "c" else b_val, c.dtype)
                    c = b_sc * c
                return c + prod
            w = (jnp.ones(left.shape[::2], left.dtype) if weights is None
                 else weights.astype(left.dtype))
            return active_local_matmul(left, right, bounds, w, c, alpha=a_val, beta=b_val)
    return contract



@lru_cache(maxsize=64)
def _batch_gram_kernel(
    mesh,
    nbatch: int,
    m: int,
    n: int,
    s_mu: int,
    s_nu: int,
    has_right: bool,
    partner: bool,
    fp64: bool,
    factors_complex: bool,
    w_is_complex: bool,
):
    """Cached ``shard_map`` kernel for whole-parent and slab-sliced ``batch_gram``."""
    from ._batch_reshard import _batch_spec, _batch_to_face, _real_rows

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    nb = int(nbatch)
    pad = (-nb) % ndev
    l_r = m // px
    l_c = n // py
    slice_row = (s_mu < l_r)
    slice_col = (s_nu < l_c)
    contract = _panel_contraction(mesh, fp64=fp64)
    face = P(None, "x", "y")

    def _slice_axis1(arr, start, s_len, p_side, l_side):
        b_l, _, k_l = arr.shape
        return jax.lax.dynamic_slice_in_dim(
            arr.reshape(b_l, p_side, l_side, k_l), start, s_len, axis=2
        ).reshape(b_l, p_side * s_len, k_l)

    def _work(*args):
        b_loc, w_loc, lim_loc = args[0], args[1], args[2]
        idx = 3
        c_loc = b_loc
        if has_right:
            c_loc = args[idx]
            idx += 1
        rs_val = args[idx] if slice_row else None
        if slice_row:
            idx += 1
        cs_val = args[idx] if slice_col else None

        def _gram(b_in, c_in, w_in, limits):
            b_i = _slice_axis1(b_in, rs_val, s_mu, px, l_r) if slice_row else b_in
            c_j = _slice_axis1(c_in, cs_val, s_nu, py, l_c) if slice_col else c_in
            if not factors_complex and w_is_complex:
                b_i = b_i.astype(w_in.dtype)
                c_j = c_j.astype(w_in.dtype)
            ct = jnp.swapaxes(c_j, -1, -2)
            value = contract(b_i, ct, limits, None, weights=w_in, conj_b=True)
            if not partner:
                return value
            if not factors_complex:
                part = value
            elif not w_is_complex:
                part = jnp.conj(value)
            else:
                # conj(b_I diag(conj(d)) c_J^H) = conj(b_I) diag(d) c_J^T — zero copy of b_I.
                part = jnp.conj(contract(b_i, ct, limits, None, weights=jnp.conj(w_in), conj_b=True))
            return value, part

        if has_right:
            local_ops = (b_loc, c_loc, w_loc, lim_loc)
            result = _gram(*local_ops) if pad == 0 else _real_rows(_gram, local_ops, nbatch=nb, py=py)
        else:
            local_ops = (b_loc, w_loc, lim_loc)
            _self_gram = lambda b_in, w_in, limits: _gram(b_in, b_in, w_in, limits)
            result = _self_gram(*local_ops) if pad == 0 else _real_rows(_self_gram, local_ops, nbatch=nb, py=py)
        return jax.tree.map(lambda a: _batch_to_face(a, px=px, py=py)[:nb], result)

    in_specs = (
        (_batch_spec(3), _batch_spec(2), _batch_spec(2))
        + ((_batch_spec(3),) if has_right else ())
        + ((P(),) if slice_row else ())
        + ((P(),) if slice_col else ())
    )
    out_specs = (face, face) if partner else face
    return jax.jit(shard_map(
        _work, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    ))


def batch_gram(
    b, weights, bounds, *, mesh, nbatch, right=None, partner=False,
    row_slice=None, col_slice=None,
):
    """``W[q] = b[q][I, lo:hi]·diag(w[q])·c[q][J, lo:hi]†`` with whole parents per rank, out on the face.

    ``b`` ``(Bp,m,K)``, ``weights`` ``(Bp,K)`` and int32 ``bounds`` ``(Bp,2)`` are
    in the batch layout (:func:`distrib_la.batch_layout`; ``nbatch`` real rows of
    ``Bp``); ``right`` ``c`` ``(Bp,n,K)`` likewise, ``b`` itself when ``None``.
    Optional ``row_slice=(rs, S_mu)`` and ``col_slice=(cs, S_nu)`` slice each X-rank's
    local row range ``[rs : rs + S_mu]`` and each Y-rank's local col range
    ``[cs : cs + S_nu]`` inside the resident whole-parent factor before the local
    active-range GEMM, returning ONLY the ``(nbatch, px*S_mu, py*S_nu)`` slab on
    ``P(None,'x','y')`` via ONE ``all_to_all`` (ZERO SUMMA!).  ``partner=True``
    computes ``conj(b_I) diag(w) c_J^T = conj(b_I diag(conj(w)) c_J^H)`` directly
    from ``(b_I, c_J, w)`` with zero copy of ``b_I`` and zero ``transpose_xy``.
    """
    from ._batch_reshard import is_batch_layout

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    nb = int(nbatch)
    pad = (-nb) % ndev
    if b.ndim != 3 or int(b.shape[0]) != nb + pad:
        raise ValueError(
            f"batch_gram: expected b of shape ({nb + pad}, m, K), got {tuple(b.shape)}"
        )
    m = int(b.shape[1])
    c_arr = b if right is None else right
    n = int(c_arr.shape[1])
    if m % px or n % py:
        raise ValueError(
            f"batch_gram: matrix extents ({m}, {n}) must tile the {px}x{py} mesh"
        )
    check_ops = (b, weights, bounds) + (() if right is None else (right,))
    for idx, op in enumerate(check_ops):
        if not isinstance(op, jax.core.Tracer) and not is_batch_layout(op, mesh):
            raise ValueError(
                f"batch_gram: operand {idx} is not in batch layout P(('x','y'), None, ...) "
                "on this mesh; place it once with distrib_la.batch_layout"
            )
    def _place_slice_start(val):
        if isinstance(val, jax.core.Tracer):
            return jnp.asarray(val, dtype=jnp.int32)
        if isinstance(val, jax.Array):
            sh = getattr(val, "sharding", None)
            if isinstance(sh, NamedSharding) and sh.mesh == mesh and tuple(sh.spec) == ():
                return val.astype(jnp.int32)
            val = int(np.asarray(val))
        from ._collectives import device_put_process_local_cached
        return device_put_process_local_cached(np.int32(val), NamedSharding(mesh, P()))

    l_r, l_c = m // px, n // py
    if row_slice is None:
        rs_arg, s_mu = None, l_r
    else:
        s_mu = int(row_slice[1])
        if not 1 <= s_mu <= l_r:
            raise ValueError(f"batch_gram: row_slice width {s_mu} outside [1, {l_r}]")
        rs_arg = _place_slice_start(row_slice[0]) if s_mu < l_r else None
    if col_slice is None:
        cs_arg, s_nu = None, l_c
    else:
        s_nu = int(col_slice[1])
        if not 1 <= s_nu <= l_c:
            raise ValueError(f"batch_gram: col_slice width {s_nu} outside [1, {l_c}]")
        cs_arg = _place_slice_start(col_slice[0]) if s_nu < l_c else None
    bounds = bounds.astype(jnp.int32)
    kernel = _batch_gram_kernel(
        mesh, nb, m, n, s_mu, s_nu, right is not None, bool(partner),
        b.dtype in (jnp.float64, jnp.complex128),
        (b.dtype.kind == "c") or (c_arr.dtype.kind == "c"), weights.dtype.kind == "c",
    )
    args = (
        (b, weights, bounds)
        + (() if right is None else (right,))
        + ((rs_arg,) if s_mu < l_r else ())
        + ((cs_arg,) if s_nu < l_c else ())
    )
    return kernel(*args)

@lru_cache(maxsize=256)
def _interleaved_kernel(mesh, q, m, k, n, width, active=False, weighted=False, partner=False,
                        transa="N", transb="N", compiler_options=None, accumulate=False,
                        alpha=(1.0, 0.0), beta=(1.0, 0.0), donate=None, fp64=True,
                        conj_b=False, b_spin=0, a_spin=0):
    """Batched SUMMA on a square mesh: K streamed in equal interleaved panels, one prefetched.

    Rank ``(x, y)`` holds the K block ``[y·K/p, (y+1)·K/p)`` of A and
    ``[x·K/p, (x+1)·K/p)`` of B.  Panel ``j`` takes local columns
    ``[j·w, (j+1)·w)`` of every block: the all-gather of A over ``y`` and of
    B over ``x`` then both hold the SAME global K set ``{i·K/p + j·w + t}``,
    in the same order, so the local product of the two gathered panels is
    that panel's exact contribution to the rank's own output tile.  No
    reduction follows.  Every panel has the one width ``w``: the block is
    read as ``n_panel·w`` columns, the ones past ``K/p`` zero.  Panel ``j+1``
    is gathered before panel ``j`` is multiplied; XLA's default scheduler
    still runs the gather on the compute stream, so it does not overlap the
    GEMM (see the lessons above ``panel_matmul``).  ``active``: each row's
    interval ``[lo, hi)`` meets a panel in ONE run of panel positions (a
    suffix of the first live owner's segment, whole segments, a prefix of the
    last), so the local active-range GEMM contracts only that run; panels
    with no active intersection skip both ``all_gather`` and GEMM via
    ``lax.cond`` on the replicated ``bounds``.
    ``weighted``: a replicated ``(q, K)`` weight row scales each panel's
    local slice of A before its all-gather.  ``partner``: the
    raw panels are gathered and each product gets its own weighted (and, for
    the partner, conjugated) panel copy; two accumulators, no tile copy.
    """
    p = int(mesh.shape['x'])
    kl = k // p
    n_panel = -(-kl // width)
    alpha_c = complex(*alpha)
    beta0_c = complex(*beta) if accumulate else 0j
    do_donate = bool(accumulate) if donate is None else bool(donate)
    # In-place GEMM accumulation whenever active, accumulating into caller C
    # (including 2x2 meshes where n_panel <= 2), or >= 3 panels (FP64/C128 for native device FFI).
    # Keep n_panel <= 2 out-of-place when not accumulating (matching origin/main):
    # 2-panel non-accumulating SUMMA stays out-of-place so XLA can alias buffers directly.
    in_place = active or (fp64 and (accumulate or n_panel >= 3))
    contract = _panel_contraction(mesh, active, fp64=fp64) if in_place else None
    owner = np.arange(p, dtype=np.int32)[None, :]
    position = np.arange(width, dtype=np.int32)

    # A transposed operand arrives as op's transpose on the face: rank (x, y)
    # holds S[k-block x, m-block y]. The N-layout tile A[m-block x, k-block y]
    # is conj(S[k-block y, m-block x])^T, the tile of rank (y, x): one
    # off-diagonal ppermute across the grid's diagonal (via lxkit.to_transpose_partner),
    # then a local (conjugate) transpose.
    def transposed(t, mode):
        t = to_transpose_partner(t, p)
        t = jnp.swapaxes(t, -1, -2)
        return jnp.conj(t) if mode == 'C' else t

    def first(j):
        """Panel ``j``'s first local column in the tile: ``j·w``, held at ``kl - w`` for a last
        panel that would run past the block (the window ``dynamic_slice`` takes anyway)."""
        return jnp.minimum(j * width, kl - width)

    def body(a, b, bounds, weights, c0=None):
        if transa != 'N':
            a = transposed(a, transa)
        if transb != 'N':
            b = transposed(b, transb)
        from jax.experimental.layout import Layout, with_layout_constraint
        _lay3 = Layout(major_to_minor=(0, 1, 2))
        if a_spin > 0 or b_spin > 0:
            # Pin 4-D spin-centroid A/B row-major so XLA slices each width-wide
            # panel directly instead of hoisting a full-band transpose out of
            # the panel scan (+F/P per rank on face-layout Sigma).
            _lay4 = Layout(major_to_minor=(0, 1, 2, 3))
            if a_spin > 0:
                a = with_layout_constraint(a, _lay4)
            if b_spin > 0:
                b = with_layout_constraint(b, _lay4)

        def gather(j):
            off = first(j)
            if a_spin > 0:
                # Rank-4 psi_nmu A: (q, kl_x, a_spin, mu_y) on rank (x, y).
                # Slice width bands and form contraction-major (width, q, mu_y*a_spin) in one
                # transpose (avoiding a double transpose before the axis-0 all-gather), then
                # ppermute across diagonal so rank (x, y) holds (kl_y[off:off+width], q, mu_x*a_spin).
                sl_a = lax.dynamic_slice_in_dim(a, off, width, axis=1)
                left = (jnp.transpose(sl_a, (1, 0, 3, 2)).reshape(width, q, -1)
                        if a_spin > 1 else jnp.swapaxes(sl_a[:, :, 0, :], 0, 1))
                if p > 1:
                    left = to_transpose_partner(left, p)
                if kl % width:
                    fresh = lax.broadcasted_iota(jnp.int32, left.shape, 0) >= j * width - off
                    left = jnp.where(fresh, left, jnp.zeros((), left.dtype))
                if weighted and not partner:
                    start = lax.axis_index('y') * kl + off
                    left = left * lax.dynamic_slice_in_dim(weights, start, width, axis=1).T[:, :, None]
                left = with_layout_constraint(left, _lay3)
            else:
                left = lax.dynamic_slice_in_dim(a, off, width, axis=2)
                # K is padded to n_panel·w columns per block by inert zeros, with no padded copy of
                # the tile: the last panel's window ends at kl, and its columns before j·w (panel
                # j-1's) are zeroed in A, so they add exact zeros.  Every panel then has one
                # shape, and the loop below is one scan whatever kl mod w is.
                if kl % width:
                    fresh = lax.broadcasted_iota(jnp.int32, left.shape, 2) >= j * width - off
                    left = jnp.where(fresh, left, jnp.zeros((), left.dtype))
                if weighted and not partner:
                    start = lax.axis_index('y') * kl + off
                    left = left * lax.dynamic_slice_in_dim(weights, start, width, axis=1)[:, None, :]
                # Pin the width-wide panel slice row-major right before transposing for all_gather
                # so XLA converts only the O(m*width) panel instead of hoisting a full-matrix
                # {2,0,1} copy out of the scan.
                left = with_layout_constraint(left, _lay3)
                # Both panels travel and wait contraction-major, ``(K, q, .)``, as an all-gather writes
                # them, and are turned where they are multiplied (``product``). Turned on arrival they
                # hold their transfers before the GEMM that is meant to hide them.
                left = with_layout_constraint(jnp.transpose(left, (2, 0, 1)), _lay3)
            right = lax.dynamic_slice_in_dim(b, off, width, axis=1)
            if b_spin > 0:
                # Merge (ns, nu_loc) -> (nu_loc * ns) centroid-major and move contraction to axis 0
                # in one small-panel transpose (keeping B pinned row-major at _lay4).
                right = (jnp.transpose(right, (1, 0, 3, 2)).reshape(width, q, -1)
                         if b_spin > 1 else jnp.swapaxes(right.reshape(q, width, -1), 0, 1))
                right = with_layout_constraint(right, _lay3)
            else:
                right = with_layout_constraint(right, _lay3)
                right = with_layout_constraint(jnp.swapaxes(right, 0, 1), _lay3)
            return tuple(with_layout_constraint(lax.all_gather(t, axis, axis=0, tiled=True), _lay3)
                         for t, axis in ((left, 'y'), (right, 'x')))

        def interval(j):
            off = first(j)
            fresh_off = j * width - off
            base = owner * kl + off
            start = owner * width + jnp.clip(bounds[:, :1] - base, fresh_off, width)
            stop = owner * width + jnp.clip(bounds[:, 1:] - base, fresh_off, width)
            live = stop > start
            hi = jnp.max(jnp.where(live, stop, 0), axis=1)
            lo = jnp.minimum(jnp.min(jnp.where(live, start, p * width), axis=1), hi)
            return jnp.stack([lo, hi], axis=1).astype(jnp.int32)

        def product(cs, panel, j, *, bnd=None, first_panel=False):
            left, right = (with_layout_constraint(t, _lay3) for t in panel)
            left, right = jnp.transpose(left, (1, 2, 0)), jnp.swapaxes(right, 0, 1)
            if active and bnd is None:
                bnd = interval(j)
            panel_beta = beta0_c if first_panel else 1.0
            wc = None
            if partner and weighted:
                cols = (owner.T * kl + first(j) + position[None, :]).reshape(-1)
                wc = jnp.take(weights, cols, axis=1)
            cb = bool(conj_b) and (right.dtype.kind == "c")
            specs = (((left, cb), (jnp.conj(left) if left.dtype.kind == "c" else left, not cb))
                     if partner else ((left, cb),))
            outs = []
            for i, (lhs, cj) in enumerate(specs):
                c = None if cs is None else cs[i]
                if active:
                    outs.append(contract(
                        lhs, right, bnd, c, weights=wc, conj_b=cj,
                        alpha=alpha_c, beta=0.0 if c is None else panel_beta))
                else:
                    a_op = lhs if wc is None else lhs * wc[:, None, :]
                    b_op = jnp.conj(right) if (cj and right.dtype.kind == "c") else right
                    if c is None:
                        prod = a_op @ b_op
                        if alpha_c != 1.0:
                            a_sc = jnp.asarray(
                                alpha_c.real if prod.dtype.kind != 'c' else alpha_c, prod.dtype)
                            prod = a_sc * prod
                        outs.append(prod)
                    elif contract is not None:
                        outs.append(contract(
                            a_op, b_op, None, c, alpha=alpha_c, beta=panel_beta))
                    else:
                        prod = a_op @ b_op
                        if alpha_c != 1.0:
                            a_sc = jnp.asarray(
                                alpha_c.real if prod.dtype.kind != 'c' else alpha_c, prod.dtype)
                            prod = a_sc * prod
                        if panel_beta != 1.0:
                            b_sc = jnp.asarray(
                                panel_beta.real if c.dtype.kind != 'c' else panel_beta, c.dtype)
                            c = b_sc * c
                        outs.append(c + prod)
            return tuple(outs)

        if active:
            # Skip panels whose intersection with replicated ``bounds`` is empty
            # (zero all_gather and zero GEMM; bounds is P() so all ranks agree),
            # while double-buffering live panels in an unconditional while_loop
            # so XLA's LatencyHidingScheduler overlaps gather(j_next) with product(j).
            zero_tile = lambda: jnp.zeros((q, m // p, n // p), a.dtype)
            empty_acc = lambda: (zero_tile(), zero_tile()) if partner else (zero_tile(),)

            bnds = jax.vmap(interval)(jnp.arange(n_panel, dtype=jnp.int32))
            live_mask = jnp.any(bnds[:, :, 1] > bnds[:, :, 0], axis=1)
            live_idx = jnp.nonzero(live_mask, size=n_panel, fill_value=0)[0].astype(jnp.int32)
            n_live = jnp.sum(live_mask).astype(jnp.int32)

            def _run_active(acc_in):
                def run_live(acc):
                    j0 = live_idx[0]
                    p0 = gather(j0)
                    if n_panel == 1:
                        return product(acc, p0, j0, bnd=bnds[j0], first_panel=False)

                    def step(state):
                        k, acc, panel, jk = state
                        jn, jk_cur, bnd_k = lax.optimization_barrier((live_idx[k + 1], jk, bnds[jk]))
                        ahead = gather(jn)
                        acc = product(acc, panel, jk_cur, bnd=bnd_k, first_panel=False)
                        return k + 1, acc, ahead, jn

                    _, acc, last_p, last_j = lax.while_loop(
                        lambda st: st[0] < n_live - 1, step,
                        (jnp.int32(0), acc, p0, j0))
                    return product(acc, last_p, last_j, bnd=bnds[last_j], first_panel=False)

                if acc_in is not None:
                    return lax.cond(n_live > 0, run_live, lambda a0: a0, acc_in)
                return lax.cond(
                    n_live > 0,
                    lambda _: run_live(empty_acc()),
                    lambda _: empty_acc(),
                    operand=None,
                )

            if c0 is not None:
                if beta0_c != 1.0:
                    b_sc = jnp.asarray(
                        beta0_c.real if c0.dtype.kind != 'c' else beta0_c, c0.dtype)
                    cs = _run_active((b_sc * c0,))
                else:
                    cs = _run_active((c0,))
            else:
                cs = _run_active(None)
            return cs if partner else cs[0]

        # One scan over the middle panels, every step the same program: gather panel j+1,
        # multiply panel j.  The first panel writes a fresh output (no zero fill) and the last
        # has nothing left to prefetch, so both sit outside the scan.  The program is then
        # the same for every n_panel >= 4 (n_panel >= p, so every mesh from 4x4 up), and the
        # mesh enters only as the trip count, the shapes and the replica groups.
        # ``accumulate``: the caller's C is the running sum from the first panel on.
        panel, cs = gather(0), (None if c0 is None else (c0,))
        if n_panel > 1:
            ahead = gather(1)
            cs = product(cs, panel, 0, first_panel=True)

            panel_idx_tbl = lax.optimization_barrier(
                jnp.arange(1, n_panel - 1, dtype=jnp.int32))

            def step(carry, j):
                cs, panel = carry
                j_cur, j_next = lax.optimization_barrier((j, j + 1))
                ahead = gather(j_next)
                return (product(cs, panel, j_cur, first_panel=False), ahead), None

            (cs, panel), _ = lax.scan(step, (cs, ahead), panel_idx_tbl, unroll=1)
            cs = product(cs, panel, n_panel - 1, first_panel=False)
        else:
            cs = product(cs, panel, 0, first_panel=True)
        return cs if partner else cs[0]

    face = NamedSharding(mesh, P(None, 'x', 'y'))
    a_p = P(None, 'x', None, 'y') if a_spin > 0 else P(None, 'x', 'y')
    a_sh = NamedSharding(mesh, a_p)
    b_p = P(None, 'x', None, 'y') if b_spin > 0 else P(None, 'x', 'y')
    b_sh = NamedSharding(mesh, b_p)
    rep = NamedSharding(mesh, P())
    extra = (('bounds',) if active else ()) + (('weights',) if weighted else ())

    def _panel_matmul_local(a, b, *rest_args):
        c0 = None
        if accumulate:
            c0, rest_args = rest_args[0], rest_args[1:]
        named = dict(zip(extra, rest_args))
        return body(a, b, named.get('bounds'), named.get('weights'), c0)

    n_out = 2 if partner else 1
    out = (P(None, 'x', 'y'),) * 2 if partner else P(None, 'x', 'y')
    face_in_p = (a_p, b_p) + ((P(None, 'x', 'y'),) if accumulate else ())
    face_in_sh = (a_sh, b_sh) + ((face,) if accumulate else ())
    kernel = shard_map(_panel_matmul_local, mesh=mesh, in_specs=face_in_p + (P(),) * len(extra),
                       out_specs=out, check_vma=False)
    if compiler_options is None and n_panel > 1:
        # Overlap the prefetched panel all-gathers with the local GEMMs on CUDA
        # (top-level calls only; nested callers pass compiler_options=False to
        # avoid JAX's top-level-only compiler_options restriction; ROCm/CPU/1x1
        # return None to preserve RCCL safety).
        options = cuda_lhs_compiler_options(mesh)
    elif compiler_options is False or compiler_options is None:
        options = None
    else:
        options = dict(compiler_options)
    return jax.jit(kernel, in_shardings=face_in_sh + (rep,) * len(extra),
                   donate_argnums=(2,) if do_donate else (),
                   out_shardings=(face,) * n_out if partner else face, compiler_options=options)
