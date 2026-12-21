"""Shift pencils of the response rules on the process's device.

``minimax.ResponseGroupTree`` scans six proposal geometries per group; each
geometry's pencil (a stacked Hankel QR, the SVD of its R factor and the
projected shift) is ~1.3 s of host LAPACK at n = 1460 on 7 Frontier threads,
60-70 % of a failing group's attempt (Fe V2, pool log rcgpu_probe1). The pencil
depends on its geometry only, never on a decision, so it runs here on the GCD
the rank owns: :data:`DEVICE_PENCILS` is a source with the contract of
``minimax.host_pencils``. Every decision (node count, sampled error,
coefficient mass, stagnation, group split) stays in minimax on the host.

Arithmetic. QR uses :func:`distrib_la.batched_chol_qr2` (2-pass Cholesky-QR
with automatic exact ``jnp.linalg.qr`` fallback for ill-conditioned or padded
pencils); the SVD of ``R^H`` is the Hermitian dilation ``[[0, R^H], [R, 0]]`` solved by
:func:`distrib_la.eigh_local` (eigenvalues +-sigma; the positive half's
eigenvectors are ``[u; w] / sqrt 2``), as ``distrib_la``'s polar factor does.
rocSOLVER's ``zgesvd`` behind ``jnp.linalg.svd`` takes 5.3 s on the n = 1460
pencil and its Jacobi driver returns wrong singular values (s rel err 0.96),
so neither is the route (rcgpu_probe1: QR + dilation 0.34 s for the pencil).
The dilation resolves a small singular value only to ~eps*sigma_max, where
host LAPACK's bidiagonalization keeps it to ~1e-4 relative; a pencil read near
its rounding floor (Fe V2 group [0:22]: sigma_80/sigma_1 ~ 1e-14 at the
accepted count) then moves its nodes at 1e-3. :attr:`DevicePencils.sigma_error`
declares that floor, and minimax decides an accepting geometry whose count it
does not resolve again on ``host_pencils``: such a rule is the host's bytes
(Fe: group [0:22] only; pool log rcgpu_ab8).

Shapes are exact. Zero-padded buckets (zero rows and trailing zero columns of
the stack, mathematically neutral) come back non-finite from the ROCm leg on
954 of the 1020 pencils the Fe V2 tree can build, with or without distinct
dummy singular values in the padded corner; exact shapes: 0 of 1020 (pool
log rcgpu_probe2). The cross-rank compile agreement (INVARIANTS 21) needs
every rank to request the same compiles in the same order while a rank's
attempts are its own, so every rank compiles each round's shapes before the
round (:meth:`DevicePencils.prepare`, through ``compile_ahead``; the caller
``gw.response_bank._gather_group_rules``); the attempts then only execute.
Fe V2: 31 shapes over the whole tree.

Syncs. The next geometry's pencil is dispatched before the current one is
read, so the device builds it while the host scans; each consumed geometry
costs ONE device-to-host read of ``(s, shift)`` (<= 192 + 192^2 complex).
An abandoned prefetch is dropped unread. Device bytes are transient (the
stack, its Q factor and the dilation; the executable's temp), nothing stays
resident.

A non-finite pencil (rocSOLVER ``zheevd`` can fail silently with NaN
vectors) refuses by GATE ``response_pencil_finite``: a scan on it would read
every node count as rejected and change the rule silently.
"""
from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _checked_eigh_2d(dilation):
    """Zero-row-deflated, GPU-Jacobi-retried Hermitian eigensolve for a 2D dilation."""
    from distrib_la import checked_local_eigh
    d_h = 0.5 * (dilation + jnp.conj(dilation.T))
    w, v = checked_local_eigh(d_h[None])
    return w[0], v[0]


def _pencil(zps, columns, padding, step, *, size, rank):
    """``(s[:rank], shift[rank, rank])`` of ``minimax.host_pencils`` for one geometry."""
    from distrib_la import batched_chol_qr2
    rows = jnp.arange(size, dtype=jnp.float64)[:, None]
    base = -padding + (rows + columns[None, :].astype(jnp.float64))*step     # base[:, columns]
    block = 1/(base[None] - zps[:, None, None])                              # (P, size, C)
    scale = 1/jnp.sqrt(jnp.sum(jnp.real(block*jnp.conj(block)), axis=(1, 2)))
    shifted = jnp.swapaxes(scale[:, None, None]/(base[None] + step - zps[:, None, None]), 0, 1)
    hh = jnp.conj(jnp.swapaxes(scale[:, None, None]*block, 1, 2)).reshape(-1, size)   # H^H
    q, r = batched_chol_qr2(hh)
    a = jnp.conj(r.T)                                                         # R^H: size x k
    k = a.shape[1]
    dilation = jnp.zeros((size + k, size + k), a.dtype)
    dilation = dilation.at[:size, size:].set(a).at[size:, :size].set(jnp.conj(a.T))
    w, v = _checked_eigh_2d(dilation)
    top = math.sqrt(2.)*v[:, ::-1][:, :rank]                                  # descending sigma
    return w[::-1][:rank], jnp.conj(top[:size].T)@(shifted.reshape(size, -1)@q)@top[size:]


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
    """Power-of-2 bucketing on non-ROCm legs (rocSOLVER zheevd fails on padded dilations)."""
    import lxkit
    return lxkit.device_vendor(jax.devices()[0]) != "rocm"


def _pencil_bucketed(zp_flat, col_flat, pole_id, live_col, size_val, padding, step,
                     *, size_buck, m_buck, max_rank):
    """Bucketed ``(s[:max_rank], shift[max_rank, max_rank])`` with distinct negative sentinels."""
    from distrib_la import batched_chol_qr2
    rows = jnp.arange(size_buck, dtype=jnp.float64)[:, None]
    row_live = jnp.arange(size_buck, dtype=jnp.int32)[:, None] < size_val
    valid = row_live & live_col[None, :]
    base = -padding + (rows + col_flat[None, :]) * step
    block = jnp.where(valid, 1.0 / (base - zp_flat[None, :]), 0.0)
    col_norm2 = jnp.sum(jnp.real(block * jnp.conj(block)), axis=0)
    pole_norm2 = jnp.zeros((m_buck,), jnp.float64).at[pole_id].add(col_norm2)
    scale = jnp.where(live_col, 1.0 / jnp.sqrt(jnp.where(live_col, pole_norm2[pole_id], 1.0)), 0.0)
    shifted = jnp.where(valid, scale[None, :] / (base + step - zp_flat[None, :]), 0.0)
    hh = jnp.conj(scale[None, :] * block).T                                   # (m_buck, size_buck)
    q, r = batched_chol_qr2(hh)
    k = r.shape[0]
    col_live_k = jnp.arange(k, dtype=jnp.int32)[None, :] < size_val
    a = jnp.where(row_live & col_live_k, jnp.conj(r.T), 0.0)                  # R^H: size_buck x k
    dim = size_buck + k
    dilation = jnp.zeros((dim, dim), a.dtype)
    dilation = dilation.at[:size_buck, size_buck:].set(a).at[size_buck:, :size_buck].set(jnp.conj(a.T))
    # Decouple padded rows/cols of the dilation with strictly negative distinct
    # diagonal sentinels so unused rows never pollute the top singular subspace.
    frob = jnp.sqrt(jnp.sum(jnp.real(a * jnp.conj(a)))) + 1.0
    idx = jnp.arange(dim, dtype=jnp.float64)
    sentinel = -frob * (1.0 + (idx + 1.0) / float(dim))
    live_dim = jnp.concatenate([row_live[:, 0], col_live_k[0]])
    dilation = dilation.at[jnp.arange(dim), jnp.arange(dim)].set(
        jnp.where(live_dim, 0.0, sentinel).astype(a.dtype))
    w, v = _checked_eigh_2d(dilation)
    top = math.sqrt(2.) * v[:, ::-1][:, :max_rank]
    return w[::-1][:max_rank], jnp.conj(top[:size_buck].T) @ (shifted @ q) @ top[size_buck:]


_PROGRAMS: dict = {}


def _compile_key(shape):
    """Deduplication key for ``(size, poles, columns)``: coarse bucket on CUDA, exact on ROCm."""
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
#: (``minimax.host_pencils``, zero XLA compiles; ~3-15 ms up to 256). Larger
#: pencils (> 256 on CUDA) run on the accelerator in power-of-2 buckets
#: [512, 1024, 2048, 4096, ...]. On ROCm, keep host SciPy bidiagonal SVD up to
#: 1024 (~15-30 ms, zero compiles) because rocSOLVER zheevd fails silently on
#: highly degenerate zero-block dilations.
_HOST_PENCIL_MAX_SIZE = 256
_ROCM_HOST_PENCIL_MAX_SIZE = 1024


def _host_pencil_max_size() -> int:
    return _HOST_PENCIL_MAX_SIZE if _use_bucketed_pencil() else max(_HOST_PENCIL_MAX_SIZE, _ROCM_HOST_PENCIL_MAX_SIZE)


from contextlib import contextmanager


def _physical_blas_threads(*, cap: int = 16, sys_cpu_root: str = "/sys/devices/system/cpu") -> int:
    """Physical cores available to this rank for host BLAS, capped at ``cap``."""
    from minimax import physical_blas_threads

    return physical_blas_threads(cap=cap, sys_cpu_root=sys_cpu_root)


@contextmanager
def _host_blas_threads():
    """Temporarily raise BLAS threads for host SciPy QR/SVD on moderate sizes."""
    try:
        import threadpoolctl
    except ImportError:
        yield
        return
    with threadpoolctl.threadpool_limits(limits=_physical_blas_threads(), user_api="blas"):
        yield


class DevicePencils:
    """``minimax.host_pencils`` on host SciPy for small pencils, device dilation for large ones."""

    #: Absolute singular-value error of the dilation, in units of sigma_max
    #: (Fe V2 [0:22], geometry 3: sigma_80 = 8.9e-15 sigma_1 off by 17 %, ~7 eps);
    #: minimax re-decides an acceptance whose count this does not resolve.
    sigma_error = 8*float(np.finfo(np.float64).eps)

    def __init__(self):
        self._ready = {}                                   # (size, poles, columns) -> Future[Compiled]

    def prepare(self, shapes):
        """Compile the large ``(size, poles, columns)`` shapes not yet compiled, in order.

        Shapes with ``size <= _HOST_PENCIL_MAX_SIZE`` run on host SciPy with
        zero XLA compiles. On non-ROCm legs, shapes are deduplicated into
        power-of-2 ``(size, poles * columns)`` buckets so ragged geometries
        share one compiled executable. Every rank must call this with the same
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
            from minimax import RESPONSE_RULE_CAPACITY
            zps_arr = np.asarray(zps, dtype=np.complex128)
            cols = np.asarray(columns, dtype=np.int64)
            rows = np.arange(size, dtype=np.float64)[:, None]
            rank = min(RESPONSE_RULE_CAPACITY, len(zps_arr) * len(cols), size)
            with _host_blas_threads():
                for j, (padding, step) in enumerate(steps):
                    base = -float(padding) + (rows + cols[None, :].astype(np.float64)) * float(step)
                    blocks, shifted = [], []
                    for zp in zps_arr:
                        block = 1.0 / (base - zp)
                        scale = 1.0 / np.linalg.norm(block)
                        blocks.append(scale * block)
                        shifted.append(scale / (base + float(step) - zp))
                    q, r = np.linalg.qr(np.hstack(blocks).conj().T, mode="reduced")
                    u, s, wh = np.linalg.svd(r.conj().T, full_matrices=False)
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
                    f"(size {size}, {len(zps)} poles) is not finite (eigh_local of its "
                    f"dilation); refusing rather than scanning it as rejected.")
            yield s, shift


#: The process's device pencil source (its compiled shapes live for the process).
DEVICE_PENCILS = DevicePencils()


def response_pencil_source():
    """:data:`DEVICE_PENCILS` on an accelerator leg, else ``None`` (minimax's host LAPACK
    reference). Read from ``lxkit.LEGS``."""
    import lxkit
    leg = lxkit.leg_for_jax_platform(jax.devices()[0].platform)
    return DEVICE_PENCILS if leg is not None and leg.accelerator else None
