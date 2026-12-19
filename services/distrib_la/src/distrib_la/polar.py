"""Distributed polar factor via certified n x n Gram fast path + 2n x 2n Hermitian-dilation SVD.

Well-conditioned inputs (kappa <= 100, e.g. Bloch overlaps) take a certified
n x n ``eigh(A^H A)`` fast path with Rayleigh refit and partial-isometry probe
(8x fewer flops, 4x less HBM, < 1e-13 parity); ill-conditioned, borderline, or
non-finite inputs fall back automatically to the exact 2n x 2n Hermitian
dilation ``[[0, A], [A.H, 0]]``.  Relative-cut direction selection
(``right_singular_vectors``) uses the m x m normal matrix directly.  Only the
length-n singular-value vector is replicated; single-matrix work stays
two-dimensionally sharded at P('x','y'). Independent batches may use the
service's capacity-bounded batch ownership on all ranks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import operator
import numpy as np
from typing import Callable

import jax
from lxkit import ordered_norm
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la.plan import Plan, plan, ROUTE_BATCH_RESHARD
from distrib_la.resolve import mesh_key
from distrib_la._collectives import device_put_process_local_cached

__all__ = ["PolarPlan", "plan_polar_factor", "polar_factor",
           "right_singular_vectors", "leading_eigenvectors",
           "retain_leading_eigenvectors"]


_SUPPORTED_DTYPES = (jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128))

# One fused executable per resolved plan/signature.  The value retains its
# plan and mesh.  Fusing the dilation, planned eigh and final distributed
# GEMM avoids a Python/JIT boundary per streamed k-point.
_KERNEL_CACHE: dict[tuple, Callable] = {}

# The one-shot entry point also caches plans so a streaming loop cannot accidentally
# repeat backend probing/dlopen.  Explicit planning remains the preferred
# spelling when the operation is called from another traced function.
_PLAN_CACHE: dict[tuple, "PolarPlan"] = {}


_GRAM_LAM_REL_MIN = 1e-4
_GRAM_SV_REL_MIN = 1e-2
_GRAM_MIN_SCALE = 1e-290
_GRAM_MAX_SCALE = 1e290
_GRAM_CUT_GUARD = 1e-10
_GRAM_ORTH_TOL_FLOOR = 1e-11


def _hermitian_dilation(A):
    """Form [[0,A],[A.H,0]] without changing the input matrix extent."""
    n = A.shape[-1]
    upper = jnp.pad(A, ((0, 0),) * (A.ndim - 2) + ((0, n), (n, 0)))
    return upper + jnp.conj(jnp.swapaxes(upper, -1, -2))


def _dilation_vectors(Q, n):
    """Extract U,V from the positive half of the dilation eigenvectors."""
    positive = Q[..., n:]
    root2 = jnp.asarray(math.sqrt(2.0), dtype=Q.dtype)
    return root2 * positive[..., :n, :], root2 * positive[..., n:, :]


def _dilation_svd(A, eigh):
    """Extract ascending singular triplets from [[0,A],[A.H,0]] (the polar factor)."""
    evals, Q = eigh(_hermitian_dilation(A))
    u, v = _dilation_vectors(Q, A.shape[-1])
    return jnp.maximum(evals[..., A.shape[-1]:], 0), u, v


def _polar_from_dilation(A, eigh, rcond):
    """Exact 2n x 2n Hermitian-dilation polar factor (always accurate, any conditioning)."""
    s, u, v = _dilation_svd(A, eigh)
    cutoff = jnp.asarray(rcond, dtype=s.dtype) * jnp.max(s, axis=-1, keepdims=True)
    # Zero dilation modes mix independent left/right null spaces. Dropping
    # them gives the unique partial isometry, without inventing an extension.
    keep = (s > cutoff).astype(A.dtype)
    link = (u * keep[..., None, :]) @ jnp.conj(jnp.swapaxes(v, -1, -2))
    return link, s[..., ::-1]


def _gram_probe_matrix(n: int, dtype):
    """Deterministic (n, 2) probe matrix (zero RNG/cache) for O(n^2) partial-isometry checks."""
    real_dtype = jnp.empty((), dtype=dtype).real.dtype
    j = jnp.arange(n, dtype=real_dtype)
    c0 = 1.0 + 0.5 * jnp.cos(1.1 * j + 0.3)
    c1 = 1.0 + 0.5 * jnp.sin(1.7 * j + 0.7)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        p0 = c0 * jnp.exp(1j * (0.7548776662466927 * j + 0.2))
        p1 = c1 * jnp.exp(1j * (0.5698402909980532 * j * j + 0.5))
        return jnp.stack((p0, p1), axis=-1).astype(dtype)
    return jnp.stack((c0, c1), axis=-1).astype(dtype)


def _polar_gram_attempt(A, eigh, rcond):
    """Fast n x n Gram polar factor ``A (A^H A)^(-1/2)`` with conditioning & isometry certification.

    Solves ``eigh(G)`` on the ``n x n`` scaled Hermitian Gram ``G = A_s^H A_s``
    (8x fewer flops and 4x less HBM than the ``2n x 2n`` dilation) and certifies:
    1. All entries are finite and scale-safe (zero matrices return exact zero).
    2. Every singular value is either well-conditioned (``lambda_i >= 1e-4 * lambda_max``
       and ``sigma_i >= 1e-2 * sigma_max``, guaranteeing ``< 1e-13`` polar error and
       ``< 1e-14`` relative singular-value error via Rayleigh refit ``||A_s V||_2``)
       or strictly deflated below ``rcond`` (never hiding a small active mode under
       Gram squaring roundoff).
    3. Eigenvector unit norms, Rayleigh residuals ``|sigma_i^2 - lambda_i|``, and an
       ``O(n^2)`` deterministic probe check of ``L^H L = P_active`` all pass within
       tight roundoff tolerance.

    Returns ``(L_gram, s_gram, ok)`` where ``ok`` has shape ``A.shape[:-2]``.
    """
    n = int(A.shape[-1])
    real_dtype = jnp.empty((), dtype=A.dtype).real.dtype
    a_fin = jnp.all(jnp.isfinite(A), axis=(-2, -1))
    scale = jnp.max(jnp.abs(A), axis=(-2, -1))
    is_zero = a_fin & jnp.all(A == 0, axis=(-2, -1))
    scale_ok = a_fin & (
        is_zero
        | ((scale >= jnp.asarray(_GRAM_MIN_SCALE, dtype=real_dtype))
           & (scale <= jnp.asarray(_GRAM_MAX_SCALE, dtype=real_dtype)))
    )
    nonzero_ok = scale_ok & (~is_zero)
    safe_scale = jnp.where(nonzero_ok, scale, jnp.ones_like(scale))
    A_s = jnp.where(
        nonzero_ok[..., None, None],
        A / safe_scale[..., None, None],
        jnp.zeros_like(A),
    )

    g_raw = jnp.matmul(jnp.conj(jnp.swapaxes(A_s, -1, -2)), A_s)
    g = 0.5 * (g_raw + jnp.conj(jnp.swapaxes(g_raw, -1, -2)))
    lam, v = eigh(g)

    av = jnp.matmul(A_s, v)
    # Overflow/underflow-safe per-column 2-norm so active modes < sqrt(tiny) (~1.5e-154)
    # cannot underflow to 0 and pass mode_zero silently.
    av_abs = (
        jnp.maximum(jnp.abs(av.real), jnp.abs(av.imag))
        if jnp.issubdtype(A.dtype, jnp.complexfloating)
        else jnp.abs(av)
    )
    av_max = jnp.max(av_abs, axis=-2, keepdims=True)
    av_safe = jnp.where(av_max > 0.0, av_max, jnp.ones_like(av_max))
    av_scaled = av / av_safe
    s_col = jnp.squeeze(av_max, axis=-2) * jnp.sqrt(
        jnp.maximum(jnp.sum(jnp.real(av_scaled * jnp.conj(av_scaled)), axis=-2), 0.0)
    )
    ev_fin = (
        jnp.all(jnp.isfinite(lam), axis=-1)
        & jnp.all(jnp.isfinite(v), axis=(-2, -1))
        & jnp.all(jnp.isfinite(s_col), axis=-1)
    )
    lam_max = jnp.max(lam, axis=-1, keepdims=True)
    s_max = jnp.max(s_col, axis=-1, keepdims=True)
    rcond_f = jnp.asarray(rcond, dtype=real_dtype)
    cutoff_s = rcond_f * s_max
    eps = float(jnp.finfo(real_dtype).eps)

    away_from_cut = (rcond_f <= 0.0) | (
        jnp.abs(s_col - cutoff_s) > jnp.asarray(_GRAM_CUT_GUARD, dtype=real_dtype) * s_max
    )
    mode_well = (
        (lam >= jnp.asarray(_GRAM_LAM_REL_MIN, dtype=real_dtype) * lam_max)
        & (s_col >= jnp.asarray(_GRAM_SV_REL_MIN, dtype=real_dtype) * s_max)
        & away_from_cut
    )
    # Only genuinely zero/null modes (~O(n*eps)*s_max) stay on the Gram fast path;
    # nonzero deflated modes near sqrt(eps) fall back to 2n x 2n dilation so s stays <1e-12 accurate.
    null_tol = jnp.asarray(max(1e-13, 64.0 * float(n) * eps), dtype=real_dtype)
    mode_zero = jnp.where(
        rcond_f > 0.0,
        (s_col < 0.01 * cutoff_s)
        & (s_col <= null_tol * s_max)
        & (s_col < jnp.asarray(_GRAM_SV_REL_MIN, dtype=real_dtype) * s_max)
        & (lam < jnp.asarray(_GRAM_LAM_REL_MIN, dtype=real_dtype) * lam_max),
        (s_col == 0.0) & (lam <= 0.0),
    )
    modes_ok = jnp.all(mode_well | mode_zero, axis=-1)

    keep_b = (~is_zero[..., None]) & (s_col > cutoff_s) & mode_well
    safe_s = jnp.where(keep_b, s_col, jnp.ones_like(s_col))
    inv_s = jnp.where(keep_b, jnp.ones_like(s_col) / safe_s, jnp.zeros_like(s_col)).astype(A.dtype)
    u_keep = av * inv_s[..., None, :]
    link = jnp.matmul(u_keep, jnp.conj(jnp.swapaxes(v, -1, -2)))
    link = jnp.where(is_zero[..., None, None], jnp.zeros_like(link), link)

    check_tol = jnp.asarray(max(_GRAM_ORTH_TOL_FLOOR, 256.0 * float(n) * eps), dtype=real_dtype)
    v_norm2 = jnp.sum(jnp.real(v * jnp.conj(v)), axis=-2)
    v_ok = jnp.max(jnp.abs(v_norm2 - 1.0), axis=-1) <= check_tol
    rayleigh_ok = (
        jnp.max(jnp.abs(s_col * s_col - jnp.maximum(lam, 0.0)), axis=-1)
        <= check_tol * jnp.maximum(lam_max[..., 0], 1.0)
    )
    probe = _gram_probe_matrix(n, A.dtype)
    probe_norm = jnp.linalg.norm(probe)
    lx = jnp.matmul(link, probe)
    lh_lx = jnp.matmul(jnp.conj(jnp.swapaxes(link, -1, -2)), lx)
    vx = jnp.matmul(jnp.conj(jnp.swapaxes(v, -1, -2)), probe)
    proj_x = jnp.matmul(v, vx * keep_b.astype(A.dtype)[..., None])
    iso_err = jnp.linalg.norm(lh_lx - proj_x, axis=(-2, -1)) / jnp.maximum(probe_norm, 1.0)
    iso_ok = jnp.isfinite(iso_err) & (iso_err <= check_tol)
    l_fin = jnp.all(jnp.isfinite(link), axis=(-2, -1))

    nonzero_certified = (
        ev_fin
        & l_fin
        & (lam_max[..., 0] > 0.0)
        & (s_max[..., 0] > 0.0)
        & modes_ok
        & v_ok
        & rayleigh_ok
        & iso_ok
    )
    ok = scale_ok & (is_zero | nonzero_certified)
    s_clean = jnp.where(is_zero[..., None], jnp.zeros_like(s_col), s_col * safe_scale[..., None])
    s_desc = jnp.sort(s_clean, axis=-1)[..., ::-1]
    return link, s_desc, ok


def _is_checked_eigh_plan(eigh) -> bool:
    """True when ``eigh`` is a checked distributed :class:`Plan` (cannot trace inside ``lax.cond``)."""
    plan_obj = eigh if callable(getattr(eigh, "_is_checked", None)) else getattr(eigh, "__self__", None)
    check_fn = getattr(plan_obj, "_is_checked", None)
    return callable(check_fn) and bool(check_fn())


def _polar_from_matrix(A, eigh, rcond, *, mesh=None):
    """One polar equation for local batches and distributed single tiles.

    Uses the certified ``n x n`` Gram path first when ``eigh`` is trace-safe inside
    ``lax.cond`` (all local / ``batch_reshard`` / native plans) and falls back
    seamlessly to the exact ``2n x 2n`` Hermitian dilation on ill-conditioned,
    rank-borderline, or non-finite inputs.  When ``mesh`` is supplied, agrees
    the branch predicate across all mesh ranks via ``_all_ranks`` before
    ``lax.cond`` so ranks never split into dilation collectives.
    """
    if _is_checked_eigh_plan(eigh):
        return _polar_from_dilation(A, eigh, rcond)
    link_g, s_g, ok = _polar_gram_attempt(A, eigh, rcond)
    all_ok = jnp.all(ok)
    if mesh is not None and int(mesh.size) > 1:
        from distrib_la._result_check import _all_ranks
        all_ok = _all_ranks(all_ok, mesh)
    return jax.lax.cond(
        all_ok,
        lambda _: (link_g, s_g),
        lambda _: _polar_from_dilation(A, eigh, rcond),
        operand=None,
    )


def _close_spectral_cut(values, count, tolerance):
    """Keep the entire adjacent relative-gap multiplet at a descending cut."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("multiplet_tol must be finite and nonnegative")
    while 0 < count < len(values):
        a, b = values[count - 1:count + 1]
        if abs(a - b) > tolerance * max(abs(a), abs(b)):
            break
        count += 1
    return count


def _layout_spec(layout, ndim):
    """Face ``P(None,...,'x','y')`` or batch layout ``P(('x','y'),None,...)`` for rank ``ndim``."""
    if layout == 'batch':
        return P(('x', 'y'), *((None,) * (ndim - 1)))
    return P(*((None,) * (ndim - 2)), 'x', 'y')


def _direction_input(W, eig, real_rows=None):
    """Validate a direction operand; return its layout, ``'face'`` or ``'batch'``."""
    if isinstance(W, jax.core.Tracer):
        raise ValueError("spectral direction selection is an eager construction stage")
    if W.ndim < 2 or W.shape[-2] != W.shape[-1]:
        raise ValueError("spectral directions require a square rank-2 matrix or a batch of them")
    _validate_dtype(W.dtype)
    if eig.op != 'eigh' or eig.n not in (None, W.shape[-1]):
        raise ValueError("eigh_plan must match the matrix extent")
    face = W.sharding.is_equivalent_to(
        NamedSharding(eig.mesh, _layout_spec('face', W.ndim)), W.ndim)
    batch = W.ndim >= 3 and W.sharding.is_equivalent_to(
        NamedSharding(eig.mesh, _layout_spec('batch', W.ndim)), W.ndim)
    if face and batch:
        # One device (P1) holds both layouts, so placement equivalence cannot
        # tell them apart; inspect an explicit NamedSharding.spec first so a
        # face-sharded P(..., 'x', 'y') stack stays 'face' and rejects
        # ``real_rows`` identically on P = 1 and P > 1.
        spec = getattr(W.sharding, 'spec', None)
        if isinstance(W.sharding, NamedSharding) and spec is not None:
            padded = tuple(spec) + (None,) * max(0, W.ndim - len(spec))
            if len(padded) >= 2 and padded[-2:] == ('x', 'y') and padded[0] != ('x', 'y'):
                return 'face'
            if len(padded) >= 3 and padded[0] == ('x', 'y'):
                return 'batch'
        return 'batch' if real_rows is not None else 'face'
    if face:
        return 'face'
    if batch:
        return 'batch'
    raise ValueError("spectral directions require W face-tiled over x/y or in batch layout "
                     "P(('x','y'),None,...)")


def _direction_output_layout(Q, mesh):
    """Layout of an already selected rank-2 or rank-3 direction carrier."""
    if isinstance(Q, jax.core.Tracer) or Q.ndim not in (2, 3):
        raise ValueError("retained eigenvectors require an eager rank-2 or rank-3 carrier")
    _validate_dtype(Q.dtype)
    if Q.sharding.is_equivalent_to(
            NamedSharding(mesh, _layout_spec('face', Q.ndim)), Q.ndim):
        return 'face'
    if Q.ndim == 3 and Q.sharding.is_equivalent_to(
            NamedSharding(mesh, _layout_spec('batch', Q.ndim)), Q.ndim):
        return 'batch'
    raise ValueError("retained eigenvectors require Q in a spectral direction layout")


@lru_cache(maxsize=32)
def _leading_axes_kernel(mesh, leading, layout='face'):
    """Reshape the leading batch axes of a stack; each rank keeps its own tile or rows.

    ``leading=None`` flattens [b0,...,bk,m,m] to one batch; a tuple restores
    that leading shape. On the face the leading axes are unsharded and
    adjacent; in batch layout the first axis carries ('x','y') and the rest
    are unsharded, so every rank keeps whole contiguous rows. A bitcast.
    """
    rank = 1 if leading is None else len(leading)
    tile = NamedSharding(mesh, _layout_spec(layout, rank + 2))
    if leading is None:
        @jax.jit(out_shardings=tile)
        def _flatten_leading(w):
            return w.reshape((-1,) + w.shape[-2:])
        return _flatten_leading
    target_leading = tuple(leading)

    @jax.jit(out_shardings=tile)
    def _unflatten_leading(w):
        return w.reshape(target_leading + w.shape[-2:])
    return _unflatten_leading


def _nest(values, leading):
    """Nest a flat per-row tuple as tuples following the leading batch shape."""
    if len(leading) == 1:
        return tuple(values)
    step = int(np.prod(leading[1:]))
    return tuple(_nest(values[i * step:(i + 1) * step], leading[1:])
                 for i in range(leading[0]))


def _over_leading_axes(select, W, mesh, layout, real_rows):
    """Run a rank-3 spectral selection on a rank >= 4 stack and restore its axes.

    Only the eager spectrum cut sees the flattened rows; Q returns with the
    original leading axes and the per-row spectra as nested tuples.
    ``real_rows`` counts entries of the FIRST axis and becomes flat rows here.
    """
    leading = tuple(int(v) for v in W.shape[:-2])
    flat = None if real_rows is None else int(real_rows) * int(np.prod(leading[1:]))
    q, values = select(_leading_axes_kernel(mesh, None, layout)(W), flat)
    return _leading_axes_kernel(mesh, leading, layout)(q), _nest(values, leading)


def _real_row_counts(values, cut, real_rows):
    """Per-row retained counts; synthetic rows (index >= real_rows) keep none."""
    return tuple(cut(row) if real_rows is None or i < real_rows else 0
                 for i, row in enumerate(values))


@lru_cache(maxsize=128)
def _retained_column_kernel(
    mesh, batched, extent, layout='face', descending=False,
):
    """Select padded columns; current per-row counts are runtime mask inputs."""
    tile = NamedSharding(mesh, _layout_spec(layout, 3) if batched else P('x', 'y'))
    @jax.jit(out_shardings=tile)
    def select(q, count):
        width = min(extent, q.shape[-1])
        selected = q[..., :width] if descending else q[..., ::-1][..., :width]
        selected = jnp.pad(selected, ((0, 0),) * (q.ndim - 1)
                           + ((0, extent - width),))
        active = jnp.arange(extent) < count[..., None]
        return jnp.where(active[..., None, :], selected, 0)
    return select


def _normal_matrix(A):
    """A.H @ A of a local (whole-matrix) stack, Hermitian by construction."""
    g = jnp.matmul(jnp.conj(jnp.swapaxes(A, -1, -2)), A)
    return (g + jnp.conj(jnp.swapaxes(g, -1, -2))) / 2


def _singular_values(evals):
    """sigma = sqrt(max(lambda, 0)) of a normal-matrix spectrum; round-off negatives read 0."""
    return jnp.sqrt(jnp.maximum(evals, 0))


def _normal_svd(A, eigh):
    """Ascending singular values and right singular vectors from eigh(A.H @ A)."""
    evals, v = eigh(_normal_matrix(A))
    s = _singular_values(evals)
    vec_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
    return jnp.where(vec_fin[..., None], s, jnp.nan), v


@lru_cache(maxsize=8)
def _retry_batch_normal(mesh):
    """Re-solve failed q-local normal spectra on scaled matrices, preserving successful pairs.

    The existing agreed finite flag triggers this separate executable. A single bad
    CUDA batch member can return all NaNs for a finite W whose isolated Gram solves
    accurately. Only failed real matrices enter a solver. No matrix changes owner.
    """
    from distrib_la._batch_reshard import _replicate_batch_vector
    from distrib_la._result_check import native_eigh, native_eigh_jacobi
    from distrib_la.resolve import mesh_is_cpu
    solver = native_eigh if mesh_is_cpu(mesh) else native_eigh_jacobi
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    batch = P(("x", "y"), None, None)

    def local(w, spectrum, vectors):
        count = w.shape[0]
        first = (jax.lax.axis_index("x") * py + jax.lax.axis_index("y")) * count
        local_s = jax.lax.dynamic_slice_in_dim(spectrum, first, count)

        def row(operands):
            a, s, v = operands

            def recover():
                scale = jnp.max(jnp.abs(a))

                def solve():
                    values, basis = _normal_svd(a / scale, solver)
                    return jnp.where(jnp.all(jnp.isfinite(basis)), values * scale, jnp.nan), basis

                # The zero matrix has exact pairs. Nonfinite input remains a refusal.
                return jax.lax.cond(jnp.isfinite(scale) & (scale > 0), solve,
                    lambda: (jnp.full_like(s, jnp.where(scale == 0, 0., jnp.nan)),
                             jnp.eye(a.shape[-1], dtype=a.dtype)))

            return jax.lax.cond(
                jnp.all(jnp.isfinite(s)) & jnp.all(jnp.isfinite(v)),
                lambda: (s, v),
                recover,
            )

        new_s, new_v = jax.lax.map(row, (w, local_s, vectors))
        return _replicate_batch_vector(new_s, px=px, py=py), new_v

    kernel = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(batch, P(), batch),
                                   out_specs=(P(), batch), check_vma=False), donate_argnums=(2,))

    def run(w, s, v, *, room_bytes: int | None = None):
        from lxkit import memory
        from distrib_la.plan import _analysis_bytes, _executable
        from distrib_la.workspace import local_eigh_workspace
        executable = _executable(kernel, (w, s, v))
        if "budget" in memory.run():
            name = "distrib_la q-local singular directions retry"
            price = memory.priced((_analysis_bytes(executable) or 0) +
                                  local_eigh_workspace(mesh, 1, w.shape[-1], w.dtype),
                                  f"{name} (compiled + scalar solver)", increment=True)
            admit_room = (
                max(0, int(room_bytes)) if room_bytes is not None
                else memory.room(bucketed=False)
            )
            memory.admit(name, price, admit_room, device=False)
            memory.book(price)
        return executable(w, s, v)
    return run


@dataclass(frozen=True)
class _ShiftedCut:
    """Check what you use on I + G/||G||_F: the columns mu - 1 > c (max mu - 1), i.e.
    lambda_G > c lambda_max. The direction cut keeps lambda > tau^2 lambda_max and its
    boundary multiplet (relative gap <= multiplet_tol << 1/2), so c = tau^2 / 2 checks every
    column it reads. The rejected columns are G's null cluster at mu = 1, where cuSOLVERMp
    0.9.1 returns non-orthonormal vectors (n 30000, run30k); a kept column it corrupts still
    refuses by name. A value, so the programs keyed on it are shared."""
    c: float

    def __call__(self, mu):
        return (mu - 1) > self.c * (jnp.max(mu, axis=-1, keepdims=True) - 1)


def _shifted_normal(g, mesh=None):
    """``(I + G/||G||_F, ||G||_F)`` of the PSD normal matrix G: its eigenvectors are G's and
    lambda_G = (mu - 1) ||G||_F.

    cuSOLVERMp STEDC failed (info 4, in58730813.3/.4) on the zero cluster of a
    padded dilation at P16; the shifted positive matrix completed (.5). G has
    the same, denser cluster, so the whole-mesh cuSOLVERMp route solves the
    shifted matrix. The eigenvalue error becomes
    ~2 eps ||G||_F <= 2 eps sqrt(r) lambda_max, so sigma at the cut
    tau * sigma_max moves by ~eps sqrt(r) / tau**2 relative: 3e-8 at
    r = 2e4, tau = 1e-3, against the 1e-6 multiplet tolerance.
    """
    scale = (jnp.linalg.norm(g, axis=(-2, -1)) if mesh is None else
             ordered_norm(g, axis=(-2, -1), mesh=mesh, spec=P(*((None,) * (g.ndim - 2)), "x", "y")))
    scale = jnp.where(scale > 0, scale, 1)
    return g / scale[..., None, None] + jnp.eye(g.shape[-1], dtype=g.dtype), scale


@lru_cache(maxsize=32)
def _agree_kernel(mesh):
    """Every device's copy of a replicated spectrum replaced by mesh device 0's bits, on device.

    The bits travel as unsigned integers and every other device contributes
    zero to one psum, so the sum is device 0's bit pattern exactly (no float
    rounding, signed zeros and NaN payloads kept).
    """
    from jax import shard_map
    axes = tuple(mesh.axis_names)

    def body(s):
        bits = jax.lax.bitcast_convert_type(s, _UINT_OF[jnp.dtype(s.dtype).itemsize])
        root = jnp.asarray(True)
        for a in axes:
            root = root & (jax.lax.axis_index(a) == 0)
        bits = jax.lax.psum(jnp.where(root, bits, jnp.zeros_like(bits)), axes)  # exact-reduce: root's bits, zeros elsewhere
        return jax.lax.bitcast_convert_type(bits, s.dtype)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False))


_UINT_OF = {4: jnp.uint32, 8: jnp.uint64}


def _agreed(s):
    """The mesh-uniform device spectrum (``_agree_kernel``), or ``None`` for a non-mesh input."""
    sharding = getattr(s, "sharding", None)
    if isinstance(sharding, NamedSharding) and jnp.dtype(s.dtype).itemsize in _UINT_OF:
        return _agree_kernel(sharding.mesh)(s)
    return None


def _close_cut_xp(xp, rows, count, tolerance):
    """:func:`_close_spectral_cut` for every row at once (``xp`` numpy or jax.numpy, same decisions).

    ``rows`` [..., n] descending, ``count`` [...] the uncut widths. The cut moves
    to the first adjacent pair past it whose relative gap exceeds ``tolerance``
    (the same comparison, element for element, as the host loop), or to n.
    """
    n = rows.shape[-1]
    a, b = rows[..., :-1], rows[..., 1:]
    gap = xp.abs(a - b) > tolerance * xp.maximum(xp.abs(a), xp.abs(b))
    index = xp.arange(1, n)
    first = xp.min(xp.where(gap & (index >= count[..., None]), index, n), axis=-1, initial=n)
    return xp.where((count > 0) & (count < n), first, count)


def _cut_counts(kind, cut, max_rank, tolerance, real_rows, rcond):
    """The per-row retained counts of an agreed (ascending) device spectrum: the host cut, on the device.

    ``kind`` 'singular' (``right_singular_vectors``: relative cutoff ``cut``,
    optional ``max_rank``) or 'leading' (``leading_eigenvectors``: width ``cut``,
    a scalar or one per row, and optional ``rcond``); rows at index >= ``real_rows``
    keep none.  Element for element the comparisons of the host cut
    (``_close_spectral_cut``, ``_leading_counts``, ``_real_row_counts``).
    """
    def counts(agreed):
        rows = agreed[..., ::-1]
        if kind == "singular":
            width = jnp.sum(rows > cut * rows[..., :1], axis=-1)
            if max_rank is not None:
                width = jnp.minimum(width, max_rank)
        else:
            if isinstance(cut, tuple):
                width = jnp.asarray(np.asarray(cut, np.int64).reshape(rows.shape[:-1]))
            else:
                width = jnp.full(rows.shape[:-1], cut, jnp.int64)
            if rcond is not None:
                width = jnp.minimum(width, jnp.sum(rows > rcond * jnp.max(jnp.abs(rows), axis=-1, keepdims=True), axis=-1))
        width = _close_cut_xp(jnp, rows, width.astype(jnp.int64), tolerance)
        if real_rows is not None and rows.ndim > 1:
            width = jnp.where(jnp.arange(rows.shape[0]) < real_rows, width, 0)
        return width.astype(jnp.int64)
    return counts


@lru_cache(maxsize=64)
def _device_cut_program(mesh, kind, shape, cut, max_rank, tolerance, real_rows, rcond):
    """:func:`_cut_counts` as a replicated program (the select's count operand)."""
    return jax.jit(_cut_counts(kind, cut, max_rank, tolerance, real_rows, rcond),
                   out_shardings=NamedSharding(mesh, P()))


def _nonfinite_rows(agreed):
    """How many rows of a spectrum hold a non-finite value (a 1-D spectrum is one row)."""
    return jnp.sum(~jnp.all(jnp.isfinite(agreed), axis=-1)).astype(jnp.int64).reshape(1)


@lru_cache(maxsize=64)
def _device_cut_word(mesh, kind, shape, cut, max_rank, tolerance, real_rows, rcond):
    """``(counts, word)``: the select's count operand and ``[counts..., nonfinite rows]``.

    The word is everything the host decides from the spectrum (the carrier
    extent, the per-row widths and the finite refusal): one small int64 read
    per eigh family instead of the spectrum itself.
    """
    counts = _cut_counts(kind, cut, max_rank, tolerance, real_rows, rcond)

    def word(agreed):
        c = counts(agreed)
        return c, jnp.concatenate([c.reshape(-1), _nonfinite_rows(agreed)])
    replicated = NamedSharding(mesh, P())
    return jax.jit(word, out_shardings=(replicated, replicated))


class _SpectrumRead:
    """One eigh family's agreed device spectrum, read to the host on first use, once."""

    __slots__ = ("_device", "_host")

    def __init__(self, agreed):
        self._device, self._host = agreed, None

    def host(self):
        """The descending spectrum rows as NumPy (one read for the whole family)."""
        if self._host is None:
            self._host = np.asarray(self._device)[..., ::-1].copy()
            self._device = None
        return self._host


class RetainedSpectrum:
    """A retained descending spectrum: its length on the host, its values read on first use.

    The selection decides from the device counts alone, so the values never
    cross unless a caller asks for them: ``size``, ``shape`` and ``len`` need
    no transfer; ``np.asarray`` (or indexing, iteration) reads the whole eigh
    family once (:class:`_SpectrumRead`) and returns float64 values, as before.
    """

    __slots__ = ("_read", "_row", "size")
    ndim = 1
    dtype = np.dtype(np.float64)

    def __init__(self, read, row, size):
        self._read, self._row, self.size = read, row, int(size)

    @property
    def shape(self):
        return (self.size,)

    def __len__(self):
        return self.size

    def __array__(self, dtype=None, copy=None):
        host = self._read.host()
        row = host if self._row is None else host[self._row]
        out = np.array(row[:self.size], dtype=np.float64, copy=True)
        return out if dtype is None else out.astype(dtype, copy=False)

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __iter__(self):
        return iter(np.asarray(self))

    def __repr__(self):
        return f"RetainedSpectrum(size={self.size})"


def _check_tolerance(tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("multiplet_tol must be finite and nonnegative")


def _word_counts(word, ndim):
    """The host counts of a cut word: an int for one spectrum, else a per-row tuple."""
    return int(word[0]) if ndim == 1 else tuple(int(v) for v in word[:-1])


def _host_spectrum(s):
    """One O(n) spectrum for all eager rank cuts, including roundoff tails.

    Every process must cut the same bits.  A mesh-replicated spectrum is made
    uniform on the device (``_agree_kernel``: device 0's bits) and read once;
    the previous host broadcast (one host-to-device put and one collective
    per eigh, ``multihost_utils.broadcast_one_to_all``) serves only an input
    that is not a mesh array.
    """
    agreed = _agreed(s)
    if agreed is not None:
        return np.asarray(agreed)[..., ::-1].copy()
    from jax.experimental.multihost_utils import broadcast_one_to_all
    values = np.asarray(s)
    bits = broadcast_one_to_all(values.view(np.uint64))
    return bits.view(values.dtype)[..., ::-1].copy()


@lru_cache(maxsize=16)
def _row_health_kernel(mesh):
    """Per-row [finite, max|W - W^H|, max|W|] of a square stack, replicated."""
    @jax.jit(out_shardings=NamedSharding(mesh, P()))
    def health(w):
        defect = jnp.max(jnp.abs(w - jnp.conj(jnp.swapaxes(w, -1, -2))), axis=(-2, -1))
        scale = jnp.max(jnp.abs(w), axis=(-2, -1))
        finite = jnp.all(jnp.isfinite(w), axis=(-2, -1)).astype(defect.dtype)
        return jnp.stack([finite, defect, scale], axis=-1)
    return health


def _refuse_nonfinite_spectrum(W, values, *, mesh, what):
    """Name each row without a finite spectrum and why; a no-op when all are finite.

    ``values`` are replicated, so every rank takes this branch together and
    runs the one collective diagnostic. A synthetic row is zero and finite.
    """
    rows = np.asarray(values)
    rows = rows.reshape(-1, rows.shape[-1])
    bad = np.flatnonzero(~np.all(np.isfinite(rows), axis=-1))
    if not bad.size:
        return
    from distrib_la.tolerance import roundoff_tol
    health = np.asarray(_row_health_kernel(mesh)(W)).reshape(-1, 3)
    tol = roundoff_tol(W.shape[-1], dtype=W.dtype)
    causes = []
    for i in bad[:8]:
        finite, defect, scale = health[i]
        ratio = defect / scale if scale > 0 else 0.0
        if not finite:
            cause = "input not finite"
        elif ratio > tol:
            cause = f"input not Hermitian, max|W-W^H|/max|W| = {ratio:.3e} > {tol:.1e}"
        else:
            cause = (f"input finite and Hermitian (max|W-W^H|/max|W| = {ratio:.3e}, "
                     f"max|W| = {scale:.3e}); the eigensolver returned no spectrum")
        causes.append(f"row {int(i)}: {cause}")
    raise ValueError(f"{what} must be finite rank-1 rows; {bad.size} of {rows.shape[0]} "
                     f"rows are not: " + "; ".join(causes))


def _retained_columns(
    Q, values, count, *, mesh, column_extent, layout='face', descending=False,
    device_counts=None,
):
    """Select per-row physical columns; return their unpadded spectra."""
    largest = max(count) if isinstance(count, tuple) else count
    extent = operator.index(column_extent(largest))
    if extent < largest or extent < 1 or extent % int(mesh.shape['y']):
        raise ValueError("column_extent must cover the rank and tile mesh y")
    if descending and int(Q.shape[-1]) < largest:
        raise ValueError("leading direction carrier does not cover the retained rank")
    select = _retained_column_kernel(
        mesh, isinstance(count, tuple), extent, layout, descending)
    replicated = NamedSharding(mesh, P())
    # The counts are the select's runtime mask operand, placed once per
    # distinct count vector.  The spectra are host values already (the
    # broadcast _host_spectrum, identical on every process) and every caller
    # reads them on the host (sizes, cuts, receipts): they are returned as
    # host arrays, never re-placed on the device (one transfer per row before).
    counts = (device_put_process_local_cached(np.asarray(count, dtype=np.int64), replicated)
              if device_counts is None else device_counts)
    if isinstance(values, _SpectrumRead):
        # A device family: the counts came from the device word; the values stay
        # there until a caller reads them (RetainedSpectrum).
        spectra = (tuple(RetainedSpectrum(values, i, n) for i, n in enumerate(count))
                   if isinstance(count, tuple) else RetainedSpectrum(values, None, count))
        return select(Q, counts), spectra
    retained = (tuple(row[:n] for row, n in zip(values, count))
                if isinstance(count, tuple) else values[:count])
    spectra = jax.tree.map(lambda row: np.array(row, dtype=np.float64, copy=True), retained)
    return select(Q, counts), spectra


def _leading_counts(values, r, *, multiplet_tol, real_rows, batched, rcond=None):
    """Close requested leading widths with the sole multiplet-cut policy."""
    rows = (tuple(np.asarray(row) for row in values) if batched
            else (np.asarray(values),))
    if any(row.ndim != 1 or not np.all(np.isfinite(row)) for row in rows):
        raise ValueError("leading eigenvalue spectra must be finite rank-1 rows")
    def close(row, width):
        if rcond is not None:
            width = min(width, int(np.count_nonzero(row > rcond * np.max(np.abs(row)))))
        return _close_spectral_cut(row, width, multiplet_tol)
    if not batched:
        return close(rows[0], r)
    if isinstance(r, tuple):
        return tuple(close(row, width)
                     if width and (real_rows is None or i < real_rows) else 0
                     for i, (row, width) in enumerate(zip(rows, r)))
    return _real_row_counts(rows, lambda row: close(row, r), real_rows)


def retain_leading_eigenvectors(
    Q, values, r, *, mesh, column_extent, multiplet_tol=1e-6,
    real_rows=None,
):
    """Retain a narrower cut from a descending leading eigensystem.

    ``Q, values`` are the output of :func:`leading_eigenvectors`. This eager
    selection performs no eigensolve. It applies the same multiplet closure,
    synthetic-row rule, caller padding and exact zero-tail mask as the
    original selection.
    """
    layout = _direction_output_layout(Q, mesh)
    if real_rows is not None and layout != 'batch':
        raise ValueError("real_rows applies to a batch-layout stack only")
    batched = Q.ndim == 3
    rows = (tuple(np.asarray(row) for row in values) if batched
            else (np.asarray(values),))
    expected_rows = int(Q.shape[0]) if batched else 1
    if len(rows) != expected_rows or any(
            len(row) > int(Q.shape[-1]) for row in rows):
        raise ValueError(
            "leading spectra must match the carrier rows and column extent")
    if isinstance(r, (tuple, list, np.ndarray)):
        r = tuple(operator.index(v) for v in np.asarray(r).reshape(-1))
        if (not batched or len(r) != len(rows)
                or not all(0 <= width <= len(row)
                           for width, row in zip(r, rows)) or max(r) < 1):
            raise ValueError("per-row r must fit every spectrum")
    else:
        r = operator.index(r)
        if not 1 <= r <= min((len(row) for row in rows), default=0):
            raise ValueError("r must lie within every eigenvalue spectrum")
    values = rows if batched else rows[0]
    count = _leading_counts(
        values, r, multiplet_tol=multiplet_tol,
        real_rows=real_rows, batched=batched)
    return _retained_columns(
        Q, values, count, mesh=mesh, column_extent=column_extent,
        layout=layout, descending=True)


@lru_cache(maxsize=16)
def _direction_svd_kernel(eigh_plan, ndim, tau=None):
    """Right singular vectors of the current face-tiled responses from the m x m normal matrix.

    A batch-reshard plan moves whole matrices and forms W.H W and its eigh
    rank-locally; a whole-mesh plan forms W.H W with the service GEMM on the
    plan's provider (on cuSOLVERMp as I + G/||G||_F, ``_shifted_normal``) and
    solves it eagerly on the plan's route, as :func:`_leading_eigh` does: an
    eager eigh runs its first attempt alone and compiles the retries only on a
    set flag (``Plan._program``). Traced inside one program it held every
    attempt, a room-admitted gathered retry's whole matrices with them
    (run30k line selection: 30.6 of 41.06 GB/rank). The provider eigh reads
    one triangle, so the face G takes no Hermitian projection (no transpose of
    a face-tiled matrix). Only the length-m spectrum replicates.
    """
    from distrib_la.matmul import matmul
    mesh = eigh_plan.mesh
    rep, tile = NamedSharding(mesh, P()), NamedSharding(mesh, P(*((None,) * (ndim - 2)), 'x', 'y'))
    gemm_backend = "distributed" if eigh_plan.requested in ("auto", "off") else eigh_plan.requested
    shifted = eigh_plan.backend == "cusolvermp"
    cut = {"cut": _ShiftedCut(0.5 * tau ** 2)} if shifted and tau is not None else {}
    stack = lambda w: w if w.ndim == 3 else w[None]
    unstack = lambda s, v: (s, v) if ndim == 3 else (s[0], v[0])

    @jax.jit(out_shardings=(rep, tile))
    def reshard(w):
        return unstack(*eigh_plan.reshard_stack("normal_eigh", stack(w)))

    @jax.jit(out_shardings=(NamedSharding(mesh, P(None, 'x', 'y')), rep))
    def normal(w):
        g = matmul(stack(w), stack(w), mesh=mesh, transa="C", backend=gemm_backend, batched_route="auto")
        return _shifted_normal(g, mesh) if shifted else (g, jnp.ones(g.shape[0], g.real.dtype))

    @jax.jit(out_shardings=(rep, tile))
    def spectrum(mu, v, scale):
        s = _singular_values((mu - 1) * scale[..., None] if shifted else mu)
        vec_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
        return unstack(jnp.where(vec_fin[..., None], s, jnp.nan), v)

    def extract(w):
        if eigh_plan.stack_route(stack(w).shape, w.dtype, "normal_eigh").route == ROUTE_BATCH_RESHARD:
            return reshard(w)
        a, scale = normal(w)
        mu, v = eigh_plan.batched(a, **cut)
        del a
        return spectrum(mu, v, scale)

    return extract


def right_singular_vectors(W, tau, *, eigh_plan, column_extent,
                           multiplet_tol=1e-6, real_rows=None, max_rank=None):
    """Return right singular directions with sigma/sigma_max > tau.

    Parameters
    ----------
    W
        Square [m,m] or independent [b,m,m] float64/complex128 faces at
        P('x','y') or P(None,'x','y'); or a stack in batch layout
        P(('x','y'),None,None) (b a multiple of Px*Py, whole matrices per
        rank), which is always served by the rank-local kernel with no
        movement whatever the plan's route, and returns Q in batch layout.
        Singular values carry W's units; vectors are dimensionless.
    tau
        Finite positive relative cutoff; whole adjacent multiplets at
        relative gap <= multiplet_tol survive a boundary crossing. The cut is
        tau**2 on the normal spectrum; tau**2 < 1e4 * m * eps refuses. The
        realistic sigma error at the cut is ~eps / (2 tau**2) (1e-10 at
        tau = 1e-3), four orders below multiplet_tol = 1e-6; the refusal
        bound is the worst case m * eps / (2 tau**2) <= 5e-5.
    eigh_plan
        Resolved service eigh Plan for m. Its batched route owns the
        local/distributed policy. The directions are the eigenvectors of
        the m x m normal matrix W.H W, sigma = sqrt(max(lambda, 0)); the
        relative cut tau is tau**2 on lambda, so tau**2 must stay far above
        round-off: tau**2 >= 1e4 * m * eps is required.
    column_extent
        Eager callable from physical retained rank to caller-planned padded
        width, which must tile y. Padding policy belongs to the caller.
    multiplet_tol
        Relative adjacent spectral-gap tolerance, default 1e-6.
    real_rows
        Batch layout only: entries of the first axis at index >= real_rows
        are synthetic round slots. They are never solved and retain no
        column (count 0, empty spectrum, zero Q).
    max_rank
        Optional cap on each row's retained count: the largest singular
        values above tau, at most max_rank of them, then closed over the
        multiplet at the boundary (a degenerate multiplet is never split).

    Returns
    -------
    Q, sigma
        Q[m,r_padded] at P('x','y'), active columns first and zero tails;
        sigma[r] a host float64 array (the same on every process) in
        descending order. r = sigma.size. Only the O(m) spectrum crosses the
        host, never a matrix, and it is not placed back. Selection is eager.
        Batched input returns Q[b,m,max(r_padded)] at P(None,'x','y') and
        a tuple of b unpadded sigma[r_q] arrays. Thus every cut/multiplet
        remains independent; the matrix tail of each row is exactly zero.
        A stack [b0,...,bk,m,m] at P(None,...,'x','y') is one batch of
        b0*...*bk rows: Q[b0,...,bk,m,max(r_padded)] keeps the leading axes
        and the spectra nest as tuples in the same order.
    """
    layout = _direction_input(W, eigh_plan, real_rows)
    tau = _as_rcond(tau)
    if tau is None:
        raise ValueError("tau must be an explicit relative cutoff")
    if tau ** 2 < 1e4 * W.shape[-1] * np.finfo(np.float64).eps:
        raise ValueError(f"right_singular_vectors: tau={tau} at m={W.shape[-1]} is too close to round-off "
                         "for the normal-matrix spectrum; want tau**2 >= 1e4*m*eps")
    if real_rows is not None and layout != 'batch':
        raise ValueError("real_rows applies to a batch-layout stack only")
    if W.ndim > 3:
        return _over_leading_axes(lambda w, rows: right_singular_vectors(
            w, tau, eigh_plan=eigh_plan, column_extent=column_extent,
            multiplet_tol=multiplet_tol, real_rows=rows, max_rank=max_rank),
            W, eigh_plan.mesh, layout, real_rows)
    if layout == 'batch':
        from distrib_la._batch_reshard import batch_layout_eigh_call
        s, v = batch_layout_eigh_call("normal_eigh", eigh_plan.mesh, W, real_rows=real_rows)
    else:
        s, v = _direction_svd_kernel(eigh_plan, W.ndim, float(tau))(W)
    def cut(row):
        count = int(np.count_nonzero(row > tau * row[0]))
        if max_rank is not None:
            count = min(count, operator.index(max_rank))
        return _close_spectral_cut(row, count, multiplet_tol)

    def host_cut(values):
        return cut(values) if values.ndim == 1 else _real_row_counts(values, cut, real_rows)
    agreed = _agreed(s)
    if agreed is None:
        values = _host_spectrum(s)
        if not np.all(np.isfinite(values)):
            raise ValueError("nonfinite singular spectrum")
        if max_rank is not None and operator.index(max_rank) < 1:
            raise ValueError("max_rank must be a positive integer")
        return _retained_columns(v, values, host_cut(values), mesh=eigh_plan.mesh,
                                 column_extent=column_extent, layout=layout)
    if max_rank is not None and operator.index(max_rank) < 1:
        raise ValueError("max_rank must be a positive integer")
    _check_tolerance(multiplet_tol)
    # The host decides the widths and the refusal from one int64 word; the
    # spectrum stays on the device (RetainedSpectrum reads it only on request).
    cut_word = _device_cut_word(
        eigh_plan.mesh, "singular", tuple(agreed.shape), float(tau),
        None if max_rank is None else operator.index(max_rank), float(multiplet_tol),
        None if real_rows is None else int(real_rows), None)
    device_counts, word = cut_word(agreed)
    word = np.asarray(word)
    if word[-1] and layout == 'batch':
        _retry_room = (
            int(eigh_plan.budget_bytes)
            if isinstance(getattr(eigh_plan, "budget_bytes", None), (int, np.integer))
            else None
        )
        agreed, v = _retry_batch_normal(eigh_plan.mesh)(W, agreed, v, room_bytes=_retry_room)
        device_counts, word = cut_word(agreed)
        word = np.asarray(word)
    if word[-1]:
        raise ValueError("nonfinite singular spectrum")
    read = _SpectrumRead(agreed)
    count = _word_counts(word, agreed.ndim)
    return _retained_columns(v, read, count, mesh=eigh_plan.mesh,
                             column_extent=column_extent, layout=layout,
                             device_counts=device_counts)


def leading_eigenvectors(W, r, *, eigh_plan, column_extent,
                         multiplet_tol=1e-6, real_rows=None, rcond=None):
    """Return leading Hermitian eigenvectors, including the cut multiplet.

    W[m,m], W[b,m,m] or W[b0,...,bk,m,m] is Hermitian on its x/y faces or in
    batch layout; r is the requested physical width for each row. The leading
    batch is independent. eigh_plan is resolved for m, and column_extent,
    multiplet_tol, real_rows and the (Q,values) output follow
    right_singular_vectors. Values retain W's units. No Hermitian projection
    is applied to repair an invalid input. With explicit ``rcond``, the width
    is also bounded by the positive spectrum above ``rcond * max(abs(values))``
    before multiplet closure; eigenvalues themselves are never changed.
    """
    layout = _direction_input(W, eigh_plan, real_rows)
    rcond = _as_rcond(rcond)
    if isinstance(r, (tuple, list, np.ndarray)):
        # One width per row of the flattened batch; 0 retains nothing for that row.
        r = tuple(operator.index(v) for v in np.asarray(r).reshape(-1))
        if W.ndim < 3 or len(r) != int(np.prod(W.shape[:-2])) or not all(0 <= v <= W.shape[-1] for v in r) or max(r) < 1:
            raise ValueError("per-row r needs one width in [0,m] per row of the batch, at least one positive")
    else:
        r = operator.index(r)
        if not 1 <= r <= W.shape[-1]:
            raise ValueError("r must lie in [1,m]")
    if real_rows is not None and layout != 'batch':
        raise ValueError("real_rows applies to a batch-layout stack only")
    if W.ndim > 3:
        return _over_leading_axes(lambda w, rows: leading_eigenvectors(
            w, r, eigh_plan=eigh_plan, column_extent=column_extent,
            multiplet_tol=multiplet_tol, real_rows=rows, rcond=rcond), W, eigh_plan.mesh, layout, real_rows)
    # Check what you use: when rcond > 0 bounds the retained spectrum to
    # lambda > rcond * max(|lambda|) (closed over a boundary multiplet with
    # multiplet_tol << 0.5), probe orthogonality only on the retained physical
    # subspace above 0.5 * rcond * max(lambda) rather than discarded null clusters.
    check_cut = (
        PARTNER_CHECK_CUT * float(rcond)
        if (rcond is not None and rcond > 0.0 and multiplet_tol < 0.5)
        else None
    )
    s, q = _leading_eigh(W, eigh_plan, layout, real_rows, cut=check_cut)
    return _leading_selection(W, s, q, r, eigh_plan=eigh_plan, column_extent=column_extent,
                              layout=layout, multiplet_tol=multiplet_tol, real_rows=real_rows,
                              rcond=rcond)


#: The partner cut's eigh check reads the columns above this fraction of ``cutoff**2``
#: times each operand's own largest eigenvalue (check what you use; see
#: :func:`leading_eigenvectors_above`). One half leaves the cut's boundary multiplet
#: (relative gap ``multiplet_tol`` << 1/2) inside the check.
PARTNER_CHECK_CUT = 0.5
#: Rounding allowance on ``max eig(perp) <= max eig(top)``, the premise of that check.
PARTNER_COVER_SLACK = 1e-6


def leading_eigenvectors_above(perp, top, cutoff, *, real, eigh_plan, column_extent,
                               multiplet_tol=1e-6, real_rows=None):
    """Leading eigenvectors of each row of ``perp`` above ``cutoff**2`` times ``top``'s largest eigenvalue.

    The partner cut of the tangential rounds in one call: both Hermitian
    stacks [b, m, m] (face or batch layout, ``real_rows`` as for
    :func:`leading_eigenvectors`) are solved on their route, and row ``i < real``
    keeps the eigenvalues of ``perp`` strictly above ``cutoff**2 * max eig(top_i)``,
    closed over the boundary multiplet; rows ``>= real`` keep none. The counts,
    the threshold and the closure are decided on the device; the host reads
    one int64 word (the counts and both families' finite verdicts). Returns
    ``(Q, counts)``: ``Q`` the retained directions on ``perp``'s carrier, as
    ``retain_leading_eigenvectors(*leading_eigenvectors(perp, m), counts)``
    returns them, or ``None`` when every count is zero; ``counts`` a per-row tuple.
    Identical decisions to the host sequence.
    """
    layout = _direction_input(perp, eigh_plan, real_rows)
    if perp.ndim != 3 or top.ndim != 3 or perp.shape[0] != top.shape[0]:
        raise ValueError("leading_eigenvectors_above needs two [b,m,m] stacks of equal b")
    if _direction_input(top, eigh_plan, real_rows) != layout:
        raise ValueError("leading_eigenvectors_above needs perp and top in one layout")
    if real_rows is not None and layout != 'batch':
        raise ValueError("real_rows applies to a batch-layout stack only")
    cutoff = _as_rcond(cutoff)
    if cutoff is None:
        raise ValueError("cutoff must be an explicit relative cutoff")
    _check_tolerance(multiplet_tol)
    # Check what you use. The cut reads top's largest eigenvalue and perp's columns above
    # cutoff**2 * max eig(top), closed over a boundary multiplet (relative gap
    # multiplet_tol << 1/2). The tangential partner operands have perp = R R^H with R the
    # part of O outside span(Q), so max eig(perp) <= max eig(top); then probing each
    # operand's columns above PARTNER_CHECK_CUT * cutoff**2 of its own largest eigenvalue
    # covers every column read (the device word refuses a perp above top). It leaves out
    # the exact null cluster both stacks carry, which an over-complete ISDF basis (N_mu
    # above the pair rank: Fe V2 1872 > 1482) makes the bulk of the spectrum; a defect on
    # a column the cut reads still refuses by name (GATE distrib_la_result_check).
    check_cut = PARTNER_CHECK_CUT * float(cutoff) ** 2
    s_top, _ = _leading_eigh(top, eigh_plan, layout, real_rows, cut=check_cut)
    s, q = _leading_eigh(perp, eigh_plan, layout, real_rows, cut=check_cut)
    top_agreed, agreed = _agreed(s_top), _agreed(s)
    if top_agreed is None or agreed is None:
        raise ValueError("GATE spectral_cut_agreement: leading_eigenvectors_above needs "
                         "mesh-replicated spectra (an eigh on the plan's mesh)")
    closed_dev, word = _partner_cut_program(
        eigh_plan.mesh, tuple(agreed.shape), float(cutoff) ** 2, float(multiplet_tol),
        int(real), None if real_rows is None else int(real_rows))(top_agreed, agreed)
    word = np.asarray(word)        # [counts..., nonfinite top, nonfinite perp, perp above top]
    top_read, read = _SpectrumRead(top_agreed), _SpectrumRead(agreed)
    if word[-1]:
        raise ValueError(
            "GATE partner_cut_check_cover: leading_eigenvectors_above checks each operand's "
            f"columns above {PARTNER_CHECK_CUT} * cutoff**2 of its own largest eigenvalue, which "
            "covers the columns it reads only when max eig(perp) <= max eig(top); a real row "
            "has perp above top (perp must be the part of top's operand outside span(Q))")
    if word[-3]:
        _refuse_nonfinite_spectrum(top, top_read.host(), mesh=eigh_plan.mesh,
                                   what="leading eigenvalue spectra")
    if word[-2]:
        _refuse_nonfinite_spectrum(perp, read.host(), mesh=eigh_plan.mesh,
                                   what="leading eigenvalue spectra")
    counts = tuple(int(v) for v in word[:-3])
    if max(counts) == 0:
        return None, counts
    kept, _ = _retained_columns(q, read, counts, mesh=eigh_plan.mesh,
                                column_extent=column_extent, layout=layout,
                                device_counts=closed_dev)
    return kept, counts


@lru_cache(maxsize=16)
def _partner_cut_program(mesh, shape, threshold, tolerance, real, real_rows):
    """``(closed, word)`` of :func:`leading_eigenvectors_above` from the two agreed spectra.

    ``closed`` the retained counts, ``word`` = ``[closed..., nonfinite top rows,
    nonfinite perp rows, real rows whose perp lies above top]`` (the premise of
    the check cut). ``threshold`` is ``cutoff**2``.
    """
    b = shape[0]

    def program(top, agreed):
        rows = agreed[..., ::-1]
        largest = top[..., -1]                   # the descending spectrum's first value
        index = jnp.arange(b)
        width = jnp.sum(rows > threshold * largest[:, None], axis=-1).astype(jnp.int64)
        width = jnp.where(index < real, width, 0)
        closed = _close_cut_xp(jnp, rows, width, tolerance)
        if real_rows is not None:
            closed = jnp.where(index < real_rows, closed, 0)
        closed = closed.astype(jnp.int64)
        above = (index < real) & (agreed[..., -1] > top[..., -1] * (1.0 + PARTNER_COVER_SLACK))
        word = jnp.concatenate([closed, _nonfinite_rows(top), _nonfinite_rows(agreed),
                                jnp.any(above)[None].astype(jnp.int64)])
        return closed, word
    replicated = NamedSharding(mesh, P())
    return jax.jit(program, out_shardings=(replicated, replicated))


@lru_cache(maxsize=16)
def _hermitian_check_kernel(mesh, ndim):
    """One fused device check: every matrix in W is finite and Hermitian within tol."""
    face = NamedSharding(mesh, _layout_spec("face", ndim))

    @jax.jit(out_shardings=NamedSharding(mesh, P()))
    def check(w, tol):
        adj = jax.lax.with_sharding_constraint(jnp.conj(jnp.swapaxes(w, -1, -2)), face)
        defect = jnp.max(jnp.abs(w - adj), axis=(-2, -1))
        scale = jnp.max(jnp.abs(w), axis=(-2, -1))
        return jnp.all(jnp.isfinite(scale) & (defect <= tol * scale))

    return check


def _leading_eigh(W, eigh_plan, layout, real_rows, cut=None):
    """``(s, q)`` of a Hermitian direction operand on its route (ascending, as the solvers return).

    ``cut`` (face routes): the checked eigh probes only the columns ``w > cut * max(w)``
    (check what you use, :func:`distrib_la._result_check.used_probes`); ``None`` checks all.
    The batch-layout route checks Hermiticity only, so ``cut`` does not apply there."""
    if layout == 'batch':
        from distrib_la._batch_reshard import batch_layout_eigh_call
        return batch_layout_eigh_call("checked_eigh", eigh_plan.mesh, W, real_rows=real_rows)
    # Checked once on the faces in one fused jitted kernel + 1-byte D2H sync:
    # a non-Hermitian W is the caller's, refused by name, never a solver failure to retry.
    from distrib_la.tolerance import roundoff_tol
    tol = float(roundoff_tol(W.shape[-1], dtype=W.dtype))
    if not bool(_hermitian_check_kernel(eigh_plan.mesh, W.ndim)(W, tol)):
        raise ValueError("leading_eigenvectors requires finite Hermitian W")
    # One decision: Plan.batched runs the stack on the route it decides.
    checked = {} if cut is None else {"cut": cut}
    if W.ndim == 2:
        s, q = eigh_plan.batched(W[None], **checked)
        return s[0], q[0]
    return eigh_plan.batched(W, **checked)


def _leading_selection(W, s, q, r, *, eigh_plan, column_extent, layout, multiplet_tol,
                       real_rows, rcond):
    """The leading cut of one eigh family: widths and refusal from one int64 word."""
    agreed = _agreed(s)
    if agreed is None:
        values = _host_spectrum(s)
        _refuse_nonfinite_spectrum(W, values, mesh=eigh_plan.mesh,
                                   what="leading eigenvalue spectra")
        count = _leading_counts(
            values, r, multiplet_tol=multiplet_tol, real_rows=real_rows,
            batched=values.ndim > 1, rcond=rcond)
        return _retained_columns(q, values, count, mesh=eigh_plan.mesh,
                                 column_extent=column_extent, layout=layout)
    _check_tolerance(multiplet_tol)
    device_counts, word = _device_cut_word(
        eigh_plan.mesh, "leading", tuple(agreed.shape), r, None, float(multiplet_tol),
        None if real_rows is None else int(real_rows),
        None if rcond is None else float(rcond))(agreed)
    word = np.asarray(word)
    read = _SpectrumRead(agreed)
    if word[-1]:
        _refuse_nonfinite_spectrum(W, read.host(), mesh=eigh_plan.mesh,
                                   what="leading eigenvalue spectra")
    count = _word_counts(word, agreed.ndim)
    return _retained_columns(q, read, count, mesh=eigh_plan.mesh,
                             column_extent=column_extent, layout=layout,
                             device_counts=device_counts)


def _as_extent(n) -> int:
    """Return a positive integer matrix extent, refusing lossy coercions."""
    if isinstance(n, bool):
        raise ValueError(f"polar_factor: n must be a positive integer, got {n!r}")
    try:
        out = operator.index(n)
    except TypeError as exc:
        raise ValueError(
            f"polar_factor: n must be a positive integer, got {n!r}") from exc
    if out <= 0:
        raise ValueError(f"polar_factor: n must be positive, got {out}")
    return int(out)


def _as_rcond(rcond) -> float | None:
    """Validate the relative numerical-rank cutoff at eager plan time."""
    if rcond is None:
        return None
    if isinstance(rcond, bool):
        raise ValueError(
            f"polar_factor: rcond must be a finite non-negative real, "
            f"got {rcond!r}")
    try:
        out = float(rcond)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"polar_factor: rcond must be a finite non-negative real, "
            f"got {rcond!r}") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(
            f"polar_factor: rcond must be a finite non-negative real, "
            f"got {rcond!r}")
    return out


def _mesh_contract(mesh: Mesh, n: int) -> tuple[int, int]:
    """Validate the public P('x','y') shape contract."""
    axes = tuple(getattr(mesh, "axis_names", ()))
    if "x" not in axes or "y" not in axes:
        raise ValueError(
            "polar_factor: mesh must contain axes ('x','y'); "
            f"got {axes}")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if n % px or n % py:
        divisor = math.lcm(px, py)
        n_pad = ((n + divisor - 1) // divisor) * divisor
        raise ValueError(
            f"polar_factor: n={n} cannot have layout P('x','y') on a "
            f"{px}x{py} mesh; n must be divisible by both mesh axes.  "
            f"Zero-pad A to at least n={n_pad}, factor the padded matrix, "
            f"then slice the logical leading block.")
    return px, py


def _same_layout(have, want: NamedSharding) -> bool:
    return (getattr(have, "spec", None) == want.spec
            and getattr(have, "mesh", None) == want.mesh)


def _validate_dtype(dtype) -> None:
    """Refuse precisions the distributed eigh backends do not share."""
    dtype = jnp.dtype(dtype)
    if dtype not in _SUPPORTED_DTYPES:
        allowed = "|".join(str(x) for x in _SUPPORTED_DTYPES)
        raise TypeError(
            f"polar_factor: A.dtype must be {allowed}; got {dtype}.  "
            "The distributed eigh backends share this precision contract.")


def _validate_operand(A, polar_plan: "PolarPlan") -> None:
    """Call-time rank, shape, dtype and concrete-layout refusal ladder."""
    shape = getattr(A, "shape", None)
    if shape is None:
        raise TypeError(
            "polar_factor: A must be a jax.Array with shape (n,n) and "
            "layout P('x','y')")
    if len(shape) != 2:
        raise ValueError(
            f"polar_factor: A must have rank 2 and shape (n,n); got {shape}")
    if shape[0] != shape[1]:
        raise ValueError(f"polar_factor: A must be square; got shape {shape}")
    if int(shape[0]) != polar_plan.n:
        raise ValueError(
            f"polar_factor: planned n={polar_plan.n}, got A.shape={shape}")

    _validate_dtype(A.dtype)

    # A tracer's layout is fixed by the outer jit boundary and reinforced by
    # this plan's inner in_shardings.  Concrete input must already obey the
    # contract: silently device_put'ing n^2 data is a hidden full-matrix move.
    if not isinstance(A, jax.core.Tracer):
        have = getattr(A, "sharding", None)
        if not _same_layout(have, polar_plan.in_sharding):
            raise ValueError(
                "polar_factor: A must already be sharded at P('x','y') "
                "on the supplied mesh; refusing an implicit n^2 reshard.  "
                f"Got {have!r}.")


@dataclass(frozen=True)
class PolarPlan:
    """A planned, trace-safe distributed polar-factor operation.

    The object owns the invariant joining the physical extent, numerical
    rank cutoff, layout, and one eagerly resolved Hermitian-eigh plan.
    Rank-deficient inputs return the canonical polar partial isometry:
    directions satisfying s <= rcond * max(s) contribute zero.  A unitary
    extension over null spaces is non-unique and is therefore not invented.
    """

    mesh: Mesh
    n: int
    requested: str
    rcond: float | None
    eigh_plan: Plan
    in_sharding: NamedSharding
    singular_value_sharding: NamedSharding

    @property
    def backend(self) -> str:
        """Concrete backend selected for the Hermitian dilation."""
        return self.eigh_plan.backend

    @property
    def is_native(self) -> bool:
        """Whether the planned Hermitian eigensolve is pure JAX."""
        return self.eigh_plan.is_native

    def describe(self) -> str:
        """One-line resolved operation description for startup banners."""
        cutoff = "dtype default" if self.rcond is None else repr(self.rcond)
        return (f"polar_factor: {self.requested!r} -> {self.backend} "
                f"(Hermitian dilation n={2 * self.n}, "
                f"A/L at P('x','y'), s replicated, rcond={cutoff})")

    def __call__(self, A):
        """Return (L, s) for one planned square matrix A.

        A and L have shape (n,n) at P('x','y').  The replicated s has shape
        (n,), is non-negative, and is sorted in NumPy SVD order (descending).
        """
        _validate_operand(A, self)
        dtype = jnp.dtype(A.dtype)
        from distrib_la._batch_reshard import _inside_trace
        if not _inside_trace(A):
            link_g, s_g, ok_i32 = _gram_kernel_for(self, dtype)(A)
            if bool(np.all(jax.device_get(ok_i32))):
                return link_g, s_g
            for _buf in (link_g, s_g, ok_i32):
                if isinstance(_buf, jax.Array) and not _buf.is_deleted():
                    _buf.delete()
            return _dilation_kernel_for(self, dtype)(A)
        return _kernel_for(self, dtype)(A)

    @property
    def batched_route(self):
        """The route :meth:`batched` takes: the plan's requested route."""
        return self.eigh_plan.batched_route

    def batched(self, A):
        """Return (L[B,n,n], s[B,n]) from A at P(None,'x','y').

        Route batch_reshard exchanges independent matrices across all ranks,
        runs the SAME dilation/cutoff locally, then returns face-sharded L.
        Only the O(B*n) singular values are replicated. Ragged batches skip
        synthetic rows. The distributed route solves the stack's dilations
        through the eigh plan's own stack surface, single-tile solves for a
        library without a stacked entry, and holds the stack at O(B*n^2/P).
        Local work is O(B*n^3/P), with O(ceil(B/P)*n^2) matrices per rank
        and one solver workspace.
        """
        if A.ndim != 3 or A.shape[-2:] != (self.n, self.n) or A.shape[0] < 1:
            raise ValueError("polar batched requires a nonempty (B,n,n) stack")
        _validate_dtype(A.dtype)
        face = NamedSharding(self.mesh, P(None, 'x', 'y'))
        if not isinstance(A, jax.core.Tracer) and not _same_layout(getattr(A,'sharding',None), face):
            raise ValueError("polar batched requires A already at P(None,'x','y')")
        rcond = self.rcond
        if rcond is None:
            rcond = self.n * float(jnp.finfo(A.real.dtype).eps)
        if self.batched_route == ROUTE_BATCH_RESHARD:
            from distrib_la._batch_reshard import batch_reshard_call
            s, link = batch_reshard_call('polar', self.mesh, (A,), rcond=rcond)
            return link, s

        def stack(a):
            return _polar_from_matrix(a, self.eigh_plan.batched, rcond, mesh=self.mesh)
        from distrib_la._batch_reshard import _inside_trace
        if _inside_trace(A):
            return stack(A)
        rep = NamedSharding(self.mesh, P())
        sr_g = (self.eigh_plan.stack_route((int(A.shape[0]), self.n, self.n), A.dtype)
                if self.eigh_plan.budget_bytes is not None else None)
        sr_g_key = None if sr_g is None else (sr_g.route, sr_g.rounds)
        g_key = ('polar_batch_gram', mesh_key(self.mesh), self.n, self.backend,
                 self.batched_route, self.rcond, sr_g_key, tuple(A.shape), str(A.dtype))
        g_fn = _KERNEL_CACHE.get(g_key)
        if g_fn is None:
            from distrib_la._result_check import _all_ranks, checked_program

            def _gram_stack(a):
                link_g, s_g, ok = _polar_gram_attempt(a, self.eigh_plan.batched, rcond)
                all_ok = _all_ranks(jnp.all(ok), self.mesh) if int(self.mesh.size) > 1 else jnp.all(ok)
                return link_g, s_g, all_ok.astype(jnp.int32)

            g_fn = _KERNEL_CACHE[g_key] = checked_program(
                _gram_stack, self.mesh, (face, rep, rep), in_shardings=face)
        link_g, s_g, ok_i32 = g_fn(A)
        if bool(np.all(jax.device_get(ok_i32))):
            return link_g, s_g
        for _buf in (link_g, s_g, ok_i32):
            if isinstance(_buf, jax.Array) and not _buf.is_deleted():
                _buf.delete()
        sr = (self.eigh_plan.stack_route((int(A.shape[0]), 2 * self.n, 2 * self.n), A.dtype)
              if self.eigh_plan.budget_bytes is not None else None)
        sr_key = None if sr is None else (sr.route, sr.rounds)
        key = ('polar_batch_dilation', mesh_key(self.mesh), self.n, self.backend,
               self.batched_route, self.rcond, sr_key, tuple(A.shape), str(A.dtype))
        fn = _KERNEL_CACHE.get(key)
        if fn is None:
            from distrib_la._result_check import checked_program
            # The stack surface returns the checked eigh's status to this
            # program: no host callback, so the persistent cache stores it.
            fn = _KERNEL_CACHE[key] = checked_program(
                lambda a: _polar_from_dilation(a, self.eigh_plan.batched, rcond),
                self.mesh, (face, rep), in_shardings=face)
        return fn(A)


def _gram_kernel_for(polar_plan: PolarPlan, dtype) -> Callable:
    """Build/cache the eager n x n Gram polar attempt for single tiles."""
    dtype = jnp.dtype(dtype)
    gathered_fn = getattr(polar_plan.eigh_plan, "_gathered", None)
    gathered_g = (
        bool(gathered_fn((jax.ShapeDtypeStruct((polar_plan.n, polar_plan.n), dtype),)))
        if callable(gathered_fn) else None
    )
    key = ('polar_gram', mesh_key(polar_plan.mesh), polar_plan.n, polar_plan.backend,
           polar_plan.rcond, str(dtype), gathered_g)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    n = polar_plan.n
    tile = polar_plan.in_sharding
    replicated = polar_plan.singular_value_sharding
    eigh = polar_plan.eigh_plan
    if polar_plan.rcond is None:
        real_dtype = jnp.empty((), dtype=dtype).real.dtype
        rcond = float(n) * float(jnp.finfo(real_dtype).eps)
    else:
        rcond = polar_plan.rcond

    from distrib_la._result_check import _all_ranks, checked_program

    def _polar_gram(A):
        A = jax.lax.with_sharding_constraint(A, tile)
        L, s, ok = _polar_gram_attempt(A, eigh, rcond)
        L = jax.lax.with_sharding_constraint(L, tile)
        s = jax.lax.with_sharding_constraint(s, replicated)
        all_ok = _all_ranks(jnp.all(ok), polar_plan.mesh) if int(polar_plan.mesh.size) > 1 else jnp.all(ok)
        ok_i32 = jax.lax.with_sharding_constraint(all_ok.astype(jnp.int32), replicated)
        return L, s, ok_i32

    fn = checked_program(_polar_gram, polar_plan.mesh, (tile, replicated, replicated),
                         in_shardings=tile)
    _KERNEL_CACHE[key] = fn
    return fn


def _dilation_kernel_for(polar_plan: PolarPlan, dtype) -> Callable:
    """Build/cache the lazy 2n x 2n Hermitian-dilation polar executable for single tiles."""
    dtype = jnp.dtype(dtype)
    gathered_fn = getattr(polar_plan.eigh_plan, "_gathered", None)
    gathered_d = (
        bool(gathered_fn((jax.ShapeDtypeStruct((2 * polar_plan.n, 2 * polar_plan.n), dtype),)))
        if callable(gathered_fn) else None
    )
    key = ('polar_dilation', mesh_key(polar_plan.mesh), polar_plan.n, polar_plan.backend,
           polar_plan.rcond, str(dtype), gathered_d)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    n = polar_plan.n
    tile = polar_plan.in_sharding
    replicated = polar_plan.singular_value_sharding
    eigh = polar_plan.eigh_plan
    if polar_plan.rcond is None:
        real_dtype = jnp.empty((), dtype=dtype).real.dtype
        rcond = float(n) * float(jnp.finfo(real_dtype).eps)
    else:
        rcond = polar_plan.rcond

    def _polar_dilation(A):
        A = jax.lax.with_sharding_constraint(A, tile)
        L, s = _polar_from_dilation(A, eigh, rcond)
        L = jax.lax.with_sharding_constraint(L, tile)
        s = jax.lax.with_sharding_constraint(s, replicated)
        return L, s

    from distrib_la._result_check import checked_program
    fn = checked_program(_polar_dilation, polar_plan.mesh, (tile, replicated),
                         in_shardings=tile)
    _KERNEL_CACHE[key] = fn
    return fn


def _kernel_for(polar_plan: PolarPlan, dtype) -> Callable:
    """Build/cache the fused dilation-eigh-polar executable."""
    dtype = jnp.dtype(dtype)
    gathered_fn = getattr(polar_plan.eigh_plan, "_gathered", None)
    gathered_d = (
        bool(gathered_fn((jax.ShapeDtypeStruct((2 * polar_plan.n, 2 * polar_plan.n), dtype),)))
        if callable(gathered_fn) else None
    )
    key = (mesh_key(polar_plan.mesh), polar_plan.n, polar_plan.backend,
           polar_plan.rcond, str(dtype), gathered_d)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    n = polar_plan.n
    tile = polar_plan.in_sharding
    replicated = polar_plan.singular_value_sharding
    eigh = polar_plan.eigh_plan
    if polar_plan.rcond is None:
        real_dtype = jnp.empty((), dtype=dtype).real.dtype
        rcond = float(n) * float(jnp.finfo(real_dtype).eps)
    else:
        rcond = polar_plan.rcond

    def _polar(A):
        A = jax.lax.with_sharding_constraint(A, tile)
        L, s = _polar_from_matrix(A, eigh, rcond, mesh=polar_plan.mesh)
        L = jax.lax.with_sharding_constraint(L, tile)
        # Reverse only the replicated O(n) vector.  Reversing the distributed
        # eigenvector columns would add a whole-matrix cross-device permutation
        # even though the order cancels from U @ V.H.
        s = jax.lax.with_sharding_constraint(s, replicated)
        return L, s

    fn = jax.jit(_polar, in_shardings=tile,
                 out_shardings=(tile, replicated))
    _KERNEL_CACHE[key] = fn
    return fn


def plan_polar_factor(
    mesh: Mesh,
    *,
    n: int,
    backend: str = "distributed",
    rcond: float | None = None,
    batched_route: str = 'auto',
    budget_bytes: int | None = None,
) -> PolarPlan:
    """Eagerly resolve one reusable distributed polar-factor plan.

    Hoist this call out of streamed k-point loops.  n is the physical matrix
    extent and must be divisible by both mesh axes.  For a non-divisible
    logical band count, zero-pad rows and columns to the next common multiple,
    factor that matrix, then slice the leading logical block and singular
    values.  Thresholded null directions make this zero padding safe.

    Parameters
    ----------
    mesh
        JAX mesh containing axes ('x','y').
    n
        Positive physical square-matrix extent.
    backend
        Eigh backend request; 'distributed' by default.
    rcond
        Relative rank cutoff.  None uses n * eps(dtype).
    batched_route
        ``'auto'`` keeps :meth:`PolarPlan.batched` on the distributed/capacity solve;
        ``'batch_reshard'`` runs it rank-local, ``ceil(B/P)`` whole matrices
        per rank. A single call is always distributed.
    budget_bytes
        Optional per-rank room in bytes forwarded to the underlying ``eigh``
        plan so ``backend='auto'`` uses capacity routing instead of falling
        into replicated native eigh.
    """
    n = _as_extent(n)
    _mesh_contract(mesh, n)
    rcond = _as_rcond(rcond)
    requested = str(backend)
    # Single calls stay on the face route. Independent stacks have a separate
    # method on this same plan, using the existing batch movement owner.
    eig = plan("eigh", mesh, backend=backend, n=2 * n,
               batched_route=batched_route, budget_bytes=budget_bytes)
    return PolarPlan(
        mesh=mesh,
        n=n,
        requested=requested,
        rcond=rcond,
        eigh_plan=eig,
        in_sharding=NamedSharding(mesh, P("x", "y")),
        singular_value_sharding=NamedSharding(mesh, P()),
    )


def polar_factor(
    A,
    mesh: Mesh,
    *,
    backend: str = "distributed",
    rcond: float | None = None,
):
    """Return the distributed polar factor and singular values of A.

    This top-level convenience caches eager plans by mesh/shape/backend/cutoff.
    For an outer jit, eagerly call plan_polar_factor and invoke the returned
    trace-safe PolarPlan inside the traced function.

    Parameters
    ----------
    A
        Rank-2 square float64 or complex128 JAX array at P('x','y').
    mesh
        Mesh that shards A.
    backend
        Planned eigh backend; 'distributed' by default.
    rcond
        Relative numerical-rank cutoff.

    Returns
    -------
    L
        Polar factor with A's shape, dtype and P('x','y') sharding.
    s
        Replicated real singular values in descending order.
    """
    if isinstance(A, jax.core.Tracer):
        raise RuntimeError(
            "polar_factor performs eager backend planning and cannot be "
            "entered for the first time from a JAX trace.  Call "
            "plan_polar_factor(mesh, n=..., ...) eagerly, then invoke the "
            "returned trace-safe PolarPlan inside jit.")
    shape = getattr(A, "shape", None)
    if shape is None or len(shape) != 2:
        got = None if shape is None else shape
        raise ValueError(
            f"polar_factor: A must have rank 2 and shape (n,n); got {got}")
    if shape[0] != shape[1]:
        raise ValueError(f"polar_factor: A must be square; got shape {shape}")
    _validate_dtype(A.dtype)
    n = _as_extent(shape[0])
    rcond_value = _as_rcond(rcond)
    key = (mesh_key(mesh), n, str(backend), rcond_value)
    polar_plan = _PLAN_CACHE.get(key)
    if polar_plan is None:
        polar_plan = plan_polar_factor(
            mesh, n=n, backend=backend, rcond=rcond_value)
        _PLAN_CACHE[key] = polar_plan
    return polar_plan(A)
