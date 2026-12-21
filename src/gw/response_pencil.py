"""Shift pencils of the response rules on the process's device.

``minimax.ResponseGroupTree`` scans six proposal geometries per group; each
geometry's pencil (a stacked Hankel SVD and projected shift) is ~1.3 s of host
LAPACK at n = 1460 on 7 Frontier threads, 60-70 % of a failing group's attempt
(Fe V2, pool log rcgpu_probe1). The pencil depends on its geometry only, never
on a decision, so it runs here on the GPU/GCD the rank owns: :data:`DEVICE_PENCILS`
is a source with the contract of ``minimax.host_pencils``. Every decision (node
count, sampled error, coefficient mass, stagnation, group split) stays in
minimax on the host.

Arithmetic. We only ever consume the top ``rank <= 192`` singular triplets of
an exponentially decaying complex Hankel stack ``H`` (``s[79]/s[0] ~ 1e-14``).
Rather than forming a ``(2*size) x (2*size)`` Hermitian dilation (which has
thousands of degenerate near-zero eigenvalues that trip rocSOLVER ``zheevd``
into slow ``zheevj`` Jacobi fallback and exceed ``max_n = 3120``) or calling
``batched_chol_qr2`` (which fails Cholesky Pass 1 on 100 % of ``kappa > 1e16``
Hankel stacks), :func:`_rsvd_pencil` runs deterministic rank-``k`` subspace
iteration (``k = min(min(m, n), rank + 32)``, ``q = 2`` power iterations with
QR orthogonalization via ``jnp.linalg.qr``) followed by a tiny ``k x k``
(<= 224 x 224) QR-SVD via :func:`distrib_la.svd_local`. On Fe-like ill-conditioned
Hankel stacks this achieves ~``4.5e-16``..``1e-15`` singular-value accuracy
while eliminating the ROCm Jacobi cliff, Cholesky failures, and exact-shape
compile storm.

Power-of-2 bucketing is enabled on BOTH CUDA and ROCm: zero-padded rows and
columns are projected out by ``H @ Omega`` before any QR/SVD, so every ragged
pencil shares 1-2 compiled executables across all ranks (INVARIANTS 21: every
rank calls :meth:`DevicePencils.prepare` in lockstep before each round). Small
pencils (``size <= 256`` on both CUDA and ROCm) run directly on host SciPy
LAPACK with zero XLA compiles and report ``sigma_error_for_size(size) == 0.0``
so minimax never recomputes them a second time.

Syncs. The next geometry's pencil is dispatched before the current one is
read, so the device builds it while the host scans; each consumed geometry
costs ONE device-to-host read of ``(s, shift)`` (<= 192 + 192^2 complex).
An abandoned prefetch is dropped unread. Device bytes are transient, nothing
stays resident.

A non-finite pencil refuses by GATE ``response_pencil_finite``: a scan on it
would read every node count as rejected and change the rule silently.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

#: Oversampling width above ``rank`` for Hankel subspace-iteration rSVD
#: (at ``rank = 192``, sketch width ``k = 224``).
_RSVD_OVERSAMPLE = 32
#: Number of subspace power iterations with QR re-orthogonalization.
_RSVD_POWER_ITERS = 2
#: Fixed deterministic Threefry PRNG seed ("RSVD") for cross-rank/leg parity.
_RSVD_SEED = 0x52535644


def _checked_eigh_2d(dilation):
    """Zero-row-deflated, GPU-Jacobi-retried Hermitian eigensolve for a 2D dilation."""
    from distrib_la import checked_local_eigh
    d_h = 0.5 * (dilation + jnp.conj(dilation.T))
    w, v = checked_local_eigh(d_h[None])
    return w[0], v[0]


def _adj(x):
    """Conjugate transpose over the last two matrix axes (supports batched inputs)."""
    return jnp.conj(jnp.swapaxes(x, -1, -2))


def _rsvd_pencil(
    h,
    shifted,
    *,
    rank: int,
    oversample: int = _RSVD_OVERSAMPLE,
    n_iter: int = _RSVD_POWER_ITERS,
):
    """Deterministic complex subspace-iteration rSVD for 2D or batched Hankel pencils.

    Computes the top ``rk = min(rank, m, n)`` singular values ``s`` of ``h``
    (shape ``(..., m, n)``) and the projected shift ``U_r^H @ shifted @ V_r``
    without Cholesky-QR failures or ``(2*size)^2`` Hermitian dilations.
    Handles ``rank == 0``, ``min(m, n) <= k``, rectangular ``m != n``,
    zero/nearly-zero pencils, and zero-padded bucketed rows/columns cleanly.
    """
    from distrib_la import svd_local

    batch_shape = h.shape[:-2]
    m_dim, n_dim = int(h.shape[-2]), int(h.shape[-1])
    min_dim = min(m_dim, n_dim)
    rk = min(max(0, int(rank)), min_dim)
    if rk == 0:
        return (
            jnp.zeros(batch_shape + (0,), dtype=jnp.float64),
            jnp.zeros(batch_shape + (0, 0), dtype=h.dtype),
        )

    # Rescale by Frobenius norm so near-zero/tiny pencils never underflow,
    # and guard exact-zero slices against 0/0 NaNs.
    h_norm = jnp.sqrt(jnp.sum(jnp.real(h * jnp.conj(h)), axis=(-2, -1)))
    is_nonzero = h_norm > 0.0
    safe_scale = jnp.where(is_nonzero, h_norm, 1.0)
    hs = h / safe_scale[..., None, None]

    k = min(min_dim, rk + max(0, int(oversample)))
    iters = max(0, int(n_iter))

    if m_dim <= n_dim:
        if k >= m_dim:
            q_b, r_b = jnp.linalg.qr(_adj(hs), mode="reduced")
            u_m, s_m, vh_m = svd_local(_adj(r_b), full_matrices=False)
            u_r = u_m[..., :, :rk]
            v_r = q_b @ _adj(vh_m[..., :rk, :])
        else:
            key = jax.random.PRNGKey(_RSVD_SEED)
            om_re = jax.random.normal(key, (n_dim, k), dtype=jnp.float64)
            om_im = jax.random.normal(jax.random.fold_in(key, 1), (n_dim, k), dtype=jnp.float64)
            omega = ((om_re + 1j * om_im) * (1.0 / math.sqrt(2.0))).astype(hs.dtype)
            q, _ = jnp.linalg.qr(hs @ omega, mode="reduced")
            for _ in range(iters):
                q_z, _ = jnp.linalg.qr(_adj(hs) @ q, mode="reduced")
                q, _ = jnp.linalg.qr(hs @ q_z, mode="reduced")
            b = _adj(q) @ hs                                                  # (..., k, n_dim)
            q_b, r_b = jnp.linalg.qr(_adj(b), mode="reduced")                 # (..., n_dim, k), (..., k, k)
            u_m, s_m, vh_m = svd_local(_adj(r_b), full_matrices=False)
            u_r = q @ u_m[..., :, :rk]
            v_r = q_b @ _adj(vh_m[..., :rk, :])
    else:
        if k >= n_dim:
            q_a, r_a = jnp.linalg.qr(hs, mode="reduced")
            u_m, s_m, vh_m = svd_local(r_a, full_matrices=False)
            u_r = q_a @ u_m[..., :, :rk]
            v_r = _adj(vh_m[..., :rk, :])
        else:
            key = jax.random.PRNGKey(_RSVD_SEED)
            om_re = jax.random.normal(key, (m_dim, k), dtype=jnp.float64)
            om_im = jax.random.normal(jax.random.fold_in(key, 1), (m_dim, k), dtype=jnp.float64)
            omega = ((om_re + 1j * om_im) * (1.0 / math.sqrt(2.0))).astype(hs.dtype)
            q_z, _ = jnp.linalg.qr(_adj(hs) @ omega, mode="reduced")
            for _ in range(iters):
                q, _ = jnp.linalg.qr(hs @ q_z, mode="reduced")
                q_z, _ = jnp.linalg.qr(_adj(hs) @ q, mode="reduced")
            b = hs @ q_z                                                      # (..., m_dim, k)
            q_b, r_b = jnp.linalg.qr(b, mode="reduced")                       # (..., m_dim, k), (..., k, k)
            u_m, s_m, vh_m = svd_local(r_b, full_matrices=False)
            u_r = q_b @ u_m[..., :, :rk]
            v_r = q_z @ _adj(vh_m[..., :rk, :])

    s_out = jnp.where(is_nonzero[..., None], s_m[..., :rk] * safe_scale[..., None], 0.0)
    shift = (_adj(u_r) @ shifted) @ v_r
    shift = jnp.where(is_nonzero[..., None, None], shift, jnp.zeros_like(shift))
    return s_out, shift


def _pencil(zps, columns, padding, step, *, size, rank):
    """``(s[:rank], shift[rank, rank])`` of ``minimax.host_pencils`` for one geometry."""
    rows = jnp.arange(size, dtype=jnp.float64)[:, None]
    base = -padding + (rows + columns[None, :].astype(jnp.float64)) * step    # (size, C)
    block = 1.0 / (base[None] - zps[:, None, None])                           # (P, size, C)
    scale = 1.0 / jnp.sqrt(jnp.sum(jnp.real(block * jnp.conj(block)), axis=(1, 2)))
    h = jnp.swapaxes(scale[:, None, None] * block, 0, 1).reshape(size, -1)
    shifted = jnp.swapaxes(
        scale[:, None, None] / (base[None] + step - zps[:, None, None]), 0, 1
    ).reshape(size, -1)
    return _rsvd_pencil(h, shifted, rank=rank)


def _bucket_extent(n: int) -> int:
    """Power-of-2 bucket >= n so ragged pencils share at most 1-2 XLA executables."""
    n = max(1, int(n))
    if n <= 256:
        return 256
    return 1 << (n - 1).bit_length()


def _m_bucket_extent(m: int, size_buck: int) -> int:
    """Coarse column-stack bucket >= m paired with ``size_buck`` (at most 1-2 buckets)."""
    m = max(1, int(m))
    base = max(512, int(size_buck))
    if m <= base:
        return base
    if m <= 2 * base:
        return 2 * base
    return 1 << (m - 1).bit_length()


def _use_bucketed_pencil() -> bool:
    """Power-of-2 bucketing on all legs (CUDA, ROCm, CPU) via rank-k rSVD."""
    return True


def _pencil_bucketed(zp_flat, col_flat, pole_id, live_col, size_val, padding, step,
                     *, size_buck, m_buck, max_rank):
    """Bucketed ``(s[:max_rank], shift[max_rank, max_rank])`` via rank-k rSVD."""
    rows = jnp.arange(size_buck, dtype=jnp.float64)[:, None]
    row_live = jnp.arange(size_buck, dtype=jnp.int32)[:, None] < size_val
    valid = row_live & live_col[None, :]
    base = -padding + (rows + col_flat[None, :]) * step
    denom = jnp.where(valid, base - zp_flat[None, :], 1.0)
    block = jnp.where(valid, 1.0 / denom, 0.0)
    col_norm2 = jnp.sum(jnp.real(block * jnp.conj(block)), axis=0)
    pole_norm2 = jnp.zeros((m_buck,), jnp.float64).at[pole_id].add(col_norm2)
    scale = jnp.where(live_col, 1.0 / jnp.sqrt(jnp.where(live_col, pole_norm2[pole_id], 1.0)), 0.0)
    h = jnp.where(valid, scale[None, :] * block, 0.0)
    denom_s = jnp.where(valid, base + step - zp_flat[None, :], 1.0)
    shifted = jnp.where(valid, scale[None, :] / denom_s, 0.0)
    return _rsvd_pencil(h, shifted, rank=max_rank)


_PROGRAMS: dict = {}


def _compile_key(shape):
    """Deduplication key for ``(size, poles, columns)``: power-of-2 buckets on all legs."""
    size, poles, columns = (int(v) for v in shape)
    if not _use_bucketed_pencil():
        return ("exact", size, poles, columns)
    sb = _bucket_extent(size)
    return ("bucket", sb, _m_bucket_extent(poles * columns, sb))


def _program(key):
    """The jitted program of ``key`` and its abstract arguments."""
    if key not in _PROGRAMS:
        from minimax import RESPONSE_RULE_CAPACITY
        S = jax.ShapeDtypeStruct
        if key[0] == "exact":
            _, size, poles, columns = key
            rank = min(RESPONSE_RULE_CAPACITY, poles*columns, size)
            _PROGRAMS[key] = (jax.jit(partial(_pencil, size=size, rank=rank)),
                              (S((poles,), jnp.complex128), S((columns,), jnp.int64),
                               S((), jnp.float64), S((), jnp.float64)))
        else:
            _, size_buck, m_buck = key
            max_rank = min(RESPONSE_RULE_CAPACITY, m_buck, size_buck)
            _PROGRAMS[key] = (
                jax.jit(partial(_pencil_bucketed, size_buck=size_buck,
                                m_buck=m_buck, max_rank=max_rank)),
                (S((m_buck,), jnp.complex128), S((m_buck,), jnp.float64),
                 S((m_buck,), jnp.int32), S((m_buck,), jnp.bool_),
                 S((), jnp.int32), S((), jnp.float64), S((), jnp.float64)))
    return _PROGRAMS[key]


#: Shift pencils at or below this row extent run directly on host SciPy
#: (zero XLA compiles; ~3-15 ms up to 256). Larger pencils (> 256 on both CUDA
#: and ROCm) run on the accelerator via bucketed rank-k rSVD in power-of-2
#: buckets [512, 1024, 2048, 4096, ...].
_HOST_PENCIL_MAX_SIZE = 256
_ROCM_HOST_PENCIL_MAX_SIZE = 256


def _host_pencil_max_size() -> int:
    import lxkit
    if lxkit.device_vendor(jax.devices()[0]) == "rocm":
        return int(_ROCM_HOST_PENCIL_MAX_SIZE)
    return int(_HOST_PENCIL_MAX_SIZE)


def _physical_blas_threads(*, cap: int = 16, sys_cpu_root: str = "/sys/devices/system/cpu") -> int:
    """Physical cores available to this rank for host BLAS, capped at ``cap``."""
    from minimax import physical_blas_threads

    return physical_blas_threads(cap=cap, sys_cpu_root=sys_cpu_root)


_BLAS_CONTROLS = None
_BLAS_CONTROLS_SCIPY = False


def _blas_thread_controls():
    """``(get, set)`` ctypes handles for mapped OpenBLAS/MKL libraries (no external deps)."""
    global _BLAS_CONTROLS, _BLAS_CONTROLS_SCIPY
    import sys
    scipy_loaded = "scipy.linalg" in sys.modules
    if _BLAS_CONTROLS is None or (scipy_loaded and not _BLAS_CONTROLS_SCIPY):
        import ctypes
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
                paths_set: set[str] = set()
                for line in maps:
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    path = parts[5].strip()
                    if path.endswith("(deleted)"):
                        continue
                    base = path.rsplit("/", 1)[-1].lower()
                    if "openblas" in base or "libmkl_rt" in base or "libmkl_core" in base:
                        paths_set.add(path)
                paths = sorted(paths_set)
        except OSError:
            paths = []
        controls = []
        for path in paths:
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            base = path.rsplit("/", 1)[-1].lower()
            found = False
            if "openblas" in base:
                for suffix in ("64_", ""):
                    get = getattr(lib, f"scipy_openblas_get_num_threads{suffix}", None)
                    put = getattr(lib, f"scipy_openblas_set_num_threads{suffix}", None)
                    if get is None or put is None:
                        get = getattr(lib, f"openblas_get_num_threads{suffix}", None)
                        put = getattr(lib, f"openblas_set_num_threads{suffix}", None)
                    if get is not None and put is not None:
                        get.restype, put.argtypes, put.restype = ctypes.c_int, [ctypes.c_int], None
                        controls.append((get, put))
                        found = True
                        break
            if not found and "mkl" in base:
                for get_name, put_name in (
                    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
                    ("mkl_get_max_threads", "mkl_set_num_threads"),
                ):
                    get = getattr(lib, get_name, None)
                    put = getattr(lib, put_name, None)
                    if get is not None and put is not None:
                        get.restype, put.argtypes, put.restype = ctypes.c_int, [ctypes.c_int], None
                        controls.append((get, put))
                        break
        _BLAS_CONTROLS = tuple(controls)
        _BLAS_CONTROLS_SCIPY = scipy_loaded
    return _BLAS_CONTROLS


@contextmanager
def _host_blas_threads(threads: int | None = None):
    """Temporarily set OpenBLAS/MKL threads via ctypes, then restore."""
    controls = _blas_thread_controls()
    target = _physical_blas_threads() if threads is None else max(1, int(threads))
    saved = [get() for get, _put in controls]
    changed = []
    for (_get, put), count in zip(controls, saved):
        if count != target:
            put(target)
            changed.append((put, count))
    try:
        yield
    finally:
        for put, count in changed:
            put(count)


class DevicePencils:
    """Host SciPy LAPACK for small pencils (<= 256), bucketed device rSVD for large ones."""

    #: Absolute singular-value error floor of the device rSVD in units of sigma_max;
    #: minimax finalizes GPU-accepted geometries once on deterministic ``host_pencils``,
    #: while host-executed pencils (``size <= _host_pencil_max_size()``) report 0.0
    #: via :meth:`sigma_error_for_size` so they are never computed twice.
    sigma_error = 8*float(np.finfo(np.float64).eps)

    def __init__(self):
        self._ready = {}                                   # key -> Future[Compiled]

    def sigma_error_for_size(self, size: int) -> float:
        """Zero when ``size`` runs on exact host SciPy LAPACK, else :attr:`sigma_error`."""
        return 0.0 if int(size) <= _host_pencil_max_size() else self.sigma_error

    def prepare(self, shapes):
        """Compile the large ``(size, poles, columns)`` shapes not yet compiled, in order.

        Shapes with ``size <= _host_pencil_max_size()`` run on host SciPy with
        zero XLA compiles. Shapes are deduplicated into power-of-2
        ``(size, poles * columns)`` buckets on all legs so ragged geometries
        share 1-2 compiled executables. Every rank must call this with the same
        shapes at the same point of its program (INVARIANTS 21). Returns the
        number of compiles requested."""
        from common.jax_compile_cache import compile_ahead
        host_max = _host_pencil_max_size()
        keys = [_compile_key(s) for s in (tuple(map(int, x)) for x in shapes)
                if s[0] > host_max]
        todo = [k for k in dict.fromkeys(keys) if k not in self._ready]
        for key in todo:
            fn, avals = _program(key)
            self._ready[key] = compile_ahead(fn, *avals)
        return len(todo)

    def executable_bytes(self):
        """Per-shape device bytes (arguments + outputs + temp) of the compiled executables."""
        out = {}
        for shape, future in self._ready.items():
            m = future.result().memory_analysis()
            out[shape] = None if m is None else int(m.argument_size_in_bytes + m.output_size_in_bytes
                                                     + m.temp_size_in_bytes)
        return out

    def __call__(self, zps, size, columns, steps):
        if not jax.config.jax_enable_x64:
            raise ValueError("GATE response_pencil_x64: jax_enable_x64 is off, so the device pencil "
                             "would run in complex64 and every rule decision would move; refusing.")
        size = int(size)
        if size <= _host_pencil_max_size():
            from scipy import linalg as la
            from minimax import RESPONSE_RULE_CAPACITY
            zps_arr = np.asarray(zps, dtype=np.complex128)
            cols = np.asarray(columns, dtype=np.float64)
            rows = np.arange(size, dtype=np.float64)[:, None]
            rank = min(RESPONSE_RULE_CAPACITY, len(zps_arr) * len(cols), size)
            # Pin small host pencils to 1 BLAS thread (zero futex thrashing) and
            # always restore BLAS threads BEFORE yielding to the caller's scan.
            blas_threads = 1 if size < 512 else None
            for j, (padding, step) in enumerate(steps):
                with _host_blas_threads(blas_threads):
                    base = -float(padding) + (rows + cols[None, :]) * float(step)
                    blocks, shifted = [], []
                    for zp in zps_arr:
                        block = 1.0 / (base - zp)
                        scale = 1.0 / la.norm(block)
                        blocks.append(scale * block)
                        shifted.append(scale / (base + float(step) - zp))
                    q, r = la.qr(np.hstack(blocks).conj().T, mode="economic", check_finite=False)
                    u, s, wh = la.svd(r.conj().T, check_finite=False)
                    rk = min(rank, len(s))
                    s_out = s[:rk]
                    shift = u[:, :rk].conj().T @ (np.hstack(shifted) @ q) @ wh[:rk].conj().T
                    if not (np.isfinite(s_out).all() and np.isfinite(shift).all()):
                        raise ValueError(
                            f"GATE response_pencil_finite: the host shift pencil of geometry {j} "
                            f"(size {size}, {len(zps_arr)} poles) is not finite; refusing.")
                yield s_out, shift
            return
        shape = (size, len(zps), len(columns))
        key = _compile_key(shape)
        if key not in self._ready:
            if jax.process_count() > 1:
                raise ValueError(
                    f"GATE response_pencil_prepared: pencil shape {shape} (size, poles, columns) "
                    f"was not prepared on every rank; compiling it here alone would break the "
                    f"cross-rank compile agreement (INVARIANTS 21). Prepare every node's "
                    f"pencil_shapes first.")
            self.prepare([shape])
        run = self._ready[key].result()
        # Attempts belong to individual processes after collective prepare.
        # Eager jnp.asarray would compile a conversion only on that owner,
        # while idle peers already wait in the rule-result gather.
        device = jax.local_devices()[0]
        from minimax import RESPONSE_RULE_CAPACITY
        rank = min(RESPONSE_RULE_CAPACITY, len(zps) * len(columns), size)
        if key[0] == "exact":
            zd = jax.device_put(np.asarray(zps, np.complex128), device)
            cd = jax.device_put(np.asarray(columns, np.int64), device)

            def launch(padding, step):
                return run(zd, cd, jax.device_put(np.float64(padding), device),
                           jax.device_put(np.float64(step), device))
        else:
            _, _, m_buck = key
            zps_arr = np.asarray(zps, np.complex128)
            cols_arr = np.asarray(columns, np.float64)
            n_p, n_c = len(zps_arr), len(cols_arr)
            m = n_p * n_c
            zp_flat = np.full(m_buck, 1.0j, dtype=np.complex128)
            zp_flat[:m] = np.repeat(zps_arr, n_c)
            col_flat = np.zeros(m_buck, dtype=np.float64)
            col_flat[:m] = np.tile(cols_arr, n_p)
            pole_id = np.zeros(m_buck, dtype=np.int32)
            pole_id[:m] = np.repeat(np.arange(n_p, dtype=np.int32), n_c)
            live_col = np.zeros(m_buck, dtype=bool)
            live_col[:m] = True
            zp_d = jax.device_put(zp_flat, device)
            col_d = jax.device_put(col_flat, device)
            pid_d = jax.device_put(pole_id, device)
            live_d = jax.device_put(live_col, device)
            size_d = jax.device_put(np.int32(size), device)

            def launch(padding, step):
                return run(zp_d, col_d, pid_d, live_d, size_d,
                           jax.device_put(np.float64(padding), device),
                           jax.device_put(np.float64(step), device))
        ahead = launch(*steps[0])
        for j in range(len(steps)):
            now, ahead = ahead, (launch(*steps[j + 1]) if j + 1 < len(steps) else None)
            s, shift = jax.device_get(now)                  # the one read of this geometry
            s, shift = s[:rank], shift[:rank, :rank]
            if not (np.isfinite(s).all() and np.isfinite(shift).all()):
                raise ValueError(
                    f"GATE response_pencil_finite: the device shift pencil of geometry {j} "
                    f"(size {size}, {len(zps)} poles) is not finite (subspace-iteration rSVD); "
                    f"refusing rather than scanning it as rejected.")
            yield s, shift


#: The process's device pencil source (its compiled shapes live for the process).
DEVICE_PENCILS = DevicePencils()


def response_pencil_source():
    """:data:`DEVICE_PENCILS` on an accelerator leg, else ``None`` (minimax's host LAPACK
    reference). Read from ``lxkit.LEGS``."""
    import lxkit
    leg = lxkit.leg_for_jax_platform(jax.devices()[0].platform)
    return DEVICE_PENCILS if leg is not None and leg.accelerator else None
