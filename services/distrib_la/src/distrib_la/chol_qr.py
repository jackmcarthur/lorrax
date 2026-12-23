"""Backend-neutral batched and distributed 2-pass Cholesky-QR (CholQR2).

Pure JAX routines generalizing across CUDA, ROCm, and CPU with zero hardcoded
tile sizes or matrix shapes:

* :func:`batched_chol_qr2` — 2-pass Cholesky-QR on tall-skinny or square
  batches ``(..., m, n)`` using batched GEMMs, tiny ``(n, n)`` Cholesky
  factorizations, and right-side triangular solves, with automatic per-matrix
  exact ``jnp.linalg.qr`` fallback whenever Cholesky fails, loses
  orthogonality, or exceeds the conditioning threshold.
* :func:`batched_gram_right_svd` — Gram Rayleigh-Ritz right singular triplets
  ``(s, V_r)`` of tall-skinny stacks ``(..., m, k)`` via ``Y^H Y`` and
  :func:`distrib_la.local_eigh.eigh_local` (avoiding serial ``vmap(svd)``).
* :func:`batched_hermitian_subspace_eigh` — deterministic block subspace
  iteration built on :func:`batched_chol_qr2` and :func:`eigh_local` for the
  leading ``width`` eigenpairs of Hermitian stacks when ``width << n``, with
  self-certified residual/multiplet checks and exact ``eigh_local`` fallback.
* :func:`distributed_chol_qr2` — distributed 2-pass Cholesky-QR on row-vector
  blocks ``(width, *local_vec_shape)`` sharded over mesh ``axes``, reducing
  only the ``(width, width)`` Gram matrix via :func:`lxkit.ordered_psum` so
  every rank takes the exact same branch into TSQR fallback when ill-conditioned.
"""

from __future__ import annotations
import lxkit

import math

import jax
import jax.numpy as jnp
from lxkit import ordered_psum

from distrib_la._result_check import native_eigh
from distrib_la.local_lu import tri_solve_local

__all__ = [
    "chol_qr2",
    "batched_chol_qr2",
    "batched_gram_right_svd",
    "batched_hermitian_subspace_eigh",
    "distributed_chol_qr2",
    "face_chol_qr2",
]


def _herm(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _sym(a):
    return 0.5 * (a + _herm(a))


def _pack_tril_rfp(m):
    """Pack the lower triangle of ``m (..., ell, ell)`` into exact ``ell*(ell+1)//2`` RFP layout.

    Uses zero constant index tables (pure rectangular slice/transpose/where ops
    that XLA fuses into coalesced GPU transfers), cutting collective bytes for
    Hermitian Grams ``G`` and lower-triangular Cholesky factors ``L`` by ~2x.
    """
    ell = int(m.shape[-1])
    if ell <= 1:
        return m
    h = ell // 2
    if ell % 2 == 0:
        l11 = m[..., :h, :h]
        l21 = m[..., h:, :h]
        l22 = m[..., h:, h:]
        idx = jnp.arange(h, dtype=jnp.int32)
        j_prev = jnp.maximum(idx - 1, 0)
        l22_t_shift = jnp.swapaxes(l22, -1, -2)[..., :, j_prev]
        t_blk = jnp.where(idx[:, None] >= idx[None, :], l11, l22_t_shift)
        last_row = l22[..., h - 1 : h, :]
        return jnp.concatenate((t_blk, last_row, l21), axis=-2)
    m_sz = h + 1
    l11 = m[..., :h, :h]
    l21 = m[..., h:, :h]
    l22 = m[..., h:, h:]
    idx_m = jnp.arange(m_sz, dtype=jnp.int32)
    i_c = jnp.minimum(idx_m, h - 1)
    j_p = jnp.maximum(idx_m - 1, 0)
    l11_t = jnp.swapaxes(l11, -1, -2)
    l11_t_shift = l11_t[..., i_c[:, None], j_p[None, :]]
    t_blk = jnp.where(idx_m[:, None] >= idx_m[None, :], l22, l11_t_shift)
    return jnp.concatenate((t_blk, l21), axis=-1)


def _unpack_tril_rfp(packed, ell: int, *, hermitian: bool = False):
    """Inverse of :func:`_pack_tril_rfp` reconstructing lower-triangular or Hermitian ``(..., ell, ell)``."""
    ell = int(ell)
    if ell <= 1:
        if hermitian and jnp.iscomplexobj(packed):
            return jnp.real(packed).astype(packed.dtype)
        return packed
    h = ell // 2
    is_cpx = bool(jnp.iscomplexobj(packed))
    if ell % 2 == 0:
        t_blk = packed[..., :h, :]
        last_row = packed[..., h : h + 1, :]
        l21 = packed[..., h + 1 :, :]
        idx = jnp.arange(h, dtype=jnp.int32)
        tril_h = idx[:, None] >= idx[None, :]
        l11_lo = jnp.where(tril_h, t_blk, jnp.zeros((), dtype=packed.dtype))
        l22_raw = jnp.concatenate((jnp.swapaxes(t_blk[..., :, 1:], -1, -2), last_row), axis=-2)
        l22_lo = jnp.where(tril_h, l22_raw, jnp.zeros((), dtype=packed.dtype))
        if not hermitian:
            top = jnp.concatenate((l11_lo, jnp.zeros_like(l11_lo)), axis=-1)
            bot = jnp.concatenate((l21, l22_lo), axis=-1)
            return jnp.concatenate((top, bot), axis=-2)
        strict_h = idx[:, None] > idx[None, :]
        diag_h = idx[:, None] == idx[None, :]
        if is_cpx:
            l11_lo = jnp.where(diag_h, jnp.real(l11_lo).astype(packed.dtype), l11_lo)
            l22_lo = jnp.where(diag_h, jnp.real(l22_lo).astype(packed.dtype), l22_lo)
        g11 = l11_lo + _herm(jnp.where(strict_h, l11_lo, jnp.zeros((), dtype=packed.dtype)))
        g22 = l22_lo + _herm(jnp.where(strict_h, l22_lo, jnp.zeros((), dtype=packed.dtype)))
        top = jnp.concatenate((g11, _herm(l21)), axis=-1)
        bot = jnp.concatenate((l21, g22), axis=-1)
        return jnp.concatenate((top, bot), axis=-2)
    m_sz = h + 1
    t_blk = packed[..., :, :m_sz]
    l21 = packed[..., :, m_sz:]
    idx_m = jnp.arange(m_sz, dtype=jnp.int32)
    idx_h = jnp.arange(h, dtype=jnp.int32)
    tril_m = idx_m[:, None] >= idx_m[None, :]
    tril_h = idx_h[:, None] >= idx_h[None, :]
    l22_lo = jnp.where(tril_m, t_blk, jnp.zeros((), dtype=packed.dtype))
    l11_raw = jnp.swapaxes(t_blk[..., :h, 1:], -1, -2)
    l11_lo = jnp.where(tril_h, l11_raw, jnp.zeros((), dtype=packed.dtype))
    if not hermitian:
        top = jnp.concatenate((l11_lo, jnp.zeros(l11_lo.shape[:-1] + (m_sz,), dtype=packed.dtype)), axis=-1)
        bot = jnp.concatenate((l21, l22_lo), axis=-1)
        return jnp.concatenate((top, bot), axis=-2)
    strict_h = idx_h[:, None] > idx_h[None, :]
    strict_m = idx_m[:, None] > idx_m[None, :]
    if is_cpx:
        l11_lo = jnp.where(idx_h[:, None] == idx_h[None, :], jnp.real(l11_lo).astype(packed.dtype), l11_lo)
        l22_lo = jnp.where(idx_m[:, None] == idx_m[None, :], jnp.real(l22_lo).astype(packed.dtype), l22_lo)
    g11 = l11_lo + _herm(jnp.where(strict_h, l11_lo, jnp.zeros((), dtype=packed.dtype)))
    g22 = l22_lo + _herm(jnp.where(strict_m, l22_lo, jnp.zeros((), dtype=packed.dtype)))
    top = jnp.concatenate((g11, _herm(l21)), axis=-1)
    bot = jnp.concatenate((l21, g22), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def _packed_herm_psum(g_loc, axes):
    """Reduce Hermitian ``g_loc (..., ell, ell)`` across ``axes`` using ~2x smaller RFP packing."""
    ell = int(g_loc.shape[-1])
    packed = _pack_tril_rfp(_sym(g_loc))
    red = ordered_psum(packed, axes)
    return _unpack_tril_rfp(red, ell, hermitian=True)


def _default_chol_rcond(n: int, real_dtype) -> float:
    """Safe lower bound on ``min(diag(L1)) / max(diag(L1))`` for 2-pass CholQR."""
    eps = float(jnp.finfo(real_dtype).eps)
    return max(1e-6, 10.0 * math.sqrt(max(int(n), 1) * eps))


def batched_chol_qr2(
    A,
    *,
    rcond: float | None = None,
    return_r: bool = True,
    return_ok: bool = False,
    fallback_qr: bool = True,
    reduce_axis: str | tuple[str, ...] | None = None,
    agree_axes: str | tuple[str, ...] | None = None,
    proj_fn=None,
):
    """2-pass Cholesky-QR on ``A (..., m, n)`` with automatic exact QR fallback.

    On well-conditioned matrices (``kappa(A) <= ~1/rcond``), performs two
    passes of ``G = A^H A -> L = chol(G) -> Q = A L^{-H}`` (pure batched GEMMs
    and triangular solves, zero ``geqr2`` launches) to reach full FP64
    ``~1e-15`` orthogonality ``||Q^H Q - I||`` and reconstruction
    ``||A - Q R|| / ||A||``.  Exact zero matrices return ``(I_{m,n}, 0)``
    directly without falling back (when ``fallback_qr=True``).  Any individual
    matrix whose Cholesky factor is non-finite, ill-conditioned, or fails
    Pass-1 orthogonality verification triggers exact ``jnp.linalg.qr`` inside
    a ``lax.cond`` branch (zero overhead on the fast path).  Callers supplying
    their own null-safe fallback (e.g. SVQB in ``fh_interp`` / ``bse_gmres``)
    may pass ``fallback_qr=False, return_ok=True`` so zero ``geqrf`` is traced
    in HLO, and optionally ``reduce_axis`` / ``agree_axes`` / ``proj_fn`` for
    row-sharded panel CholQR2 inside ``shard_map``.
    """
    A = jnp.asarray(A)
    if A.ndim < 2:
        raise ValueError(f"batched_chol_qr2: expected rank >= 2, got shape {A.shape}")
    m, n = int(A.shape[-2]), int(A.shape[-1])
    batch_shape = A.shape[:-2]
    if n == 0:
        q0 = jnp.zeros(A.shape, dtype=A.dtype)
        ok0 = jnp.ones(batch_shape, dtype=jnp.bool_)
        if return_r and return_ok:
            return q0, jnp.zeros(batch_shape + (0, 0), dtype=A.dtype), ok0
        if return_r:
            return q0, jnp.zeros(batch_shape + (0, 0), dtype=A.dtype)
        return (q0, ok0) if return_ok else q0
    if m < n and reduce_axis is None:
        if not fallback_qr:
            q0 = jnp.zeros(A.shape, dtype=A.dtype)
            ok0 = jnp.zeros(batch_shape, dtype=jnp.bool_)
            if return_r and return_ok:
                return q0, jnp.zeros(batch_shape + (n, n), dtype=A.dtype), ok0
            if return_r:
                return q0, jnp.zeros(batch_shape + (n, n), dtype=A.dtype)
            return (q0, ok0) if return_ok else q0
        q, r = jnp.linalg.qr(A, mode="reduced")
        ok_qr = jnp.ones(batch_shape, dtype=jnp.bool_)
        if return_r and return_ok:
            return q, r, ok_qr
        if return_r:
            return q, r
        return (q, ok_qr) if return_ok else q

    tol1 = _default_chol_rcond(n, A.real.dtype) if rcond is None else float(rcond)
    eye_n = jnp.eye(n, dtype=A.dtype)
    eye_mn = jnp.eye(m, n, dtype=A.dtype)
    _agree = reduce_axis if agree_axes is None else agree_axes

    is_zero = jnp.all(A == 0, axis=(-2, -1))
    if reduce_axis is not None:
        is_zero = jax.lax.pmin(is_zero.astype(jnp.int32), reduce_axis) != 0

    def _gram(x):
        g_loc = jnp.matmul(_herm(x), x)
        if reduce_axis is not None:
            return _packed_herm_psum(g_loc, reduce_axis)
        return _sym(g_loc)

    # Pass 1: G1 = A^H A = L1 L1^H, Q1 = A L1^{-H}
    g1 = _gram(A)
    l1 = jnp.linalg.cholesky(g1)
    d1 = jnp.real(jnp.diagonal(l1, axis1=-2, axis2=-1))
    d1_max = jnp.max(d1, axis=-1)
    d1_min = jnp.min(d1, axis=-1)
    ok1 = (
        jnp.all(jnp.isfinite(l1), axis=(-2, -1))
        & (d1_max > 0.0)
        & (d1_min > tol1 * d1_max)
    )
    if _agree is not None:
        ok1 = jax.lax.pmin(ok1.astype(jnp.int32), _agree) != 0
    l1_safe = jnp.where(ok1[..., None, None], l1, eye_n)
    q1 = jax.lax.linalg.triangular_solve(
        l1_safe, A, left_side=False, lower=True, transpose_a=True, conjugate_a=True,
    )
    if proj_fn is not None:
        q1 = proj_fn(q1)

    # Pass 2: G2 = Q1^H Q1 = L2 L2^H, Q2 = Q1 L2^{-H}.
    # Yamamoto et al. (2015): ||G2 - I||_F < 1e-2 strictly implies ||G2 - I||_2 < 1e-2
    # and guarantees ||Q2^H Q2 - I|| = O(eps).
    g2 = _gram(q1)
    l2 = jnp.linalg.cholesky(g2)
    d2 = jnp.real(jnp.diagonal(l2, axis1=-2, axis2=-1))
    d2_min = jnp.min(d2, axis=-1)
    ortho_defect = jnp.linalg.norm(g2 - eye_n, axis=(-2, -1))
    ok2 = (
        ok1
        & jnp.all(jnp.isfinite(l2), axis=(-2, -1))
        & (d2_min > 0.5)
        & (ortho_defect < 1e-2)
    )
    if _agree is not None:
        ok2 = jax.lax.pmin(ok2.astype(jnp.int32), _agree) != 0
    l2_safe = jnp.where(ok2[..., None, None], l2, eye_n)
    q2 = jax.lax.linalg.triangular_solve(
        l2_safe, q1, left_side=False, lower=True, transpose_a=True, conjugate_a=True,
    )

    if not fallback_qr:
        if return_r:
            r2 = jnp.matmul(_herm(l2_safe), _herm(l1_safe))
            return (q2, r2, ok2) if return_ok else (q2, r2)
        return (q2, ok2) if return_ok else q2

    q_fast = jnp.where(is_zero[..., None, None], eye_mn, q2)
    handled = ok2 | is_zero
    if return_r:
        r2 = jnp.matmul(_herm(l2_safe), _herm(l1_safe))
        r_fast = jnp.where(is_zero[..., None, None], jnp.zeros_like(r2), r2)

    if not batch_shape:
        if return_r:
            q_out, r_out = jax.lax.cond(
                handled,
                lambda _: (q_fast, r_fast),
                lambda _: tuple(jnp.linalg.qr(A, mode="reduced")),
                None,
            )
            return (q_out, r_out, handled) if return_ok else (q_out, r_out)
        q_out = jax.lax.cond(
            handled,
            lambda _: q_fast,
            lambda _: jnp.linalg.qr(A, mode="reduced")[0],
            None,
        )
        return (q_out, handled) if return_ok else q_out

    n_batch = math.prod(batch_shape)
    a_flat = A.reshape(n_batch, m, n)
    h_flat = handled.reshape(n_batch)
    q_flat = q_fast.reshape(n_batch, m, n)

    if return_r:
        r_flat = r_fast.reshape(n_batch, n, n)

        def _fallback_qr_both(_):
            a_safe = jnp.where(h_flat[:, None, None], eye_mn[None, :, :], a_flat)
            qf_qr, rf_qr = jax.vmap(lambda ai: jnp.linalg.qr(ai, mode="reduced"))(a_safe)
            qf = jnp.where(h_flat[:, None, None], q_flat, qf_qr)
            rf = jnp.where(h_flat[:, None, None], r_flat, rf_qr)
            return qf.reshape(A.shape), rf.reshape(batch_shape + (n, n))

        q_out, r_out = jax.lax.cond(
            jnp.all(handled),
            lambda _: (q_fast, r_fast),
            _fallback_qr_both,
            None,
        )
        return (q_out, r_out, handled) if return_ok else (q_out, r_out)

    def _fallback_qr_only(_):
        a_safe = jnp.where(h_flat[:, None, None], eye_mn[None, :, :], a_flat)
        qf_qr = jax.vmap(lambda ai: jnp.linalg.qr(ai, mode="reduced")[0])(a_safe)
        qf = jnp.where(h_flat[:, None, None], q_flat, qf_qr)
        return qf.reshape(A.shape)

    q_out = jax.lax.cond(
        jnp.all(handled),
        lambda _: q_fast,
        _fallback_qr_only,
        None,
    )
    return (q_out, handled) if return_ok else q_out


#: Alias for :func:`batched_chol_qr2` (accepts single 2D ``(m, n)`` or batched ``(..., m, n)``).
chol_qr2 = batched_chol_qr2


def batched_gram_right_svd(Y):
    """Descending singular values and right singular vectors of ``Y (..., m, k)``.

    Forms the tiny Hermitian Gram matrix ``G = Y^H Y`` via one batched GEMM and
    diagonalizes it through :func:`distrib_la.local_eigh.eigh_local`, avoiding
    serial ``vmap(svd)`` (``gesvdbj``) launches across CUDA, ROCm, and CPU.

    Returns
    -------
    s : jax.Array, shape ``(..., k)``
        Descending non-negative singular values ``sqrt(max(eig(Y^H Y), 0))``.
    v_right : jax.Array, shape ``(..., k, k)``
        Corresponding unitary right singular vector columns.
    """
    Y = jnp.asarray(Y)
    if Y.ndim < 2:
        raise ValueError(f"batched_gram_right_svd: expected rank >= 2, got shape {Y.shape}")
    gram = _sym(jnp.matmul(_herm(Y), Y))
    lam, u = native_eigh(gram)
    lam_desc = lam[..., ::-1]
    u_desc = u[..., ::-1]
    s = jnp.sqrt(jnp.maximum(lam_desc, 0.0))
    return s, u_desc


def batched_hermitian_subspace_eigh(
    A,
    width: int,
    *,
    oversample: int | None = None,
    n_power: int = 2,
    tol: float = 1e-12,
    max_iter: int = 48,
    rcond: float | None = None,
    multiplet_tol: float = 1e-6,
    seed: int = 20261204,
    active_mask=None,
    fallback_to_eigh: bool = True,
    return_subspace: bool = False,
    return_converged: bool = False,
):
    """Deterministic block subspace iteration for leading Hermitian eigenpairs.

    Built on :func:`batched_chol_qr2` and :func:`distrib_la.local_eigh.eigh_local`
    to replace full ``O(n^3)`` dense ``eigh`` when ``width << n``.  Self-certifies
    the Ritz residuals of the top ``width`` pairs plus any boundary multiplet
    and one guard eigenvalue below the multiplet, as well as PSD spectral
    ordering; falls back cleanly to exact ``eigh_local`` on any matrix that
    fails certification when ``fallback_to_eigh=True``.

    Parameters
    ----------
    A : jax.Array, shape ``(..., n, n)``
        Hermitian matrix or batch of Hermitian matrices.
    width : int
        Number of leading (algebraically largest) eigenpairs requested.
    oversample : int or None, optional
        Extra subspace columns beyond ``width`` (default ``max(32, width // 2)``).
    n_power : int, default 2
        Initial power iterations before entering the Rayleigh-Ritz loop.
    tol : float, default 1e-12
        Relative residual tolerance on certified pairs.
    max_iter : int, default 48
        Maximum Rayleigh-Ritz subspace iterations.
    rcond : float or None, optional
        Optional relative support threshold; eigenvalues strictly below
        ``0.25 * rcond * ||A||_2`` do not stall convergence.
    multiplet_tol : float, default 1e-6
        Relative gap tolerance used to extend residual certification across any
        degenerate multiplet straddling ``width``.
    seed : int, default 20261204
        Deterministic PRNG seed for the starting probe.
    active_mask : jax.Array or None, optional
        Boolean mask over leading batch dims; inactive rows are ignored in
        convergence checks.
    fallback_to_eigh : bool, default True
        If True, automatically runs exact ``eigh_local`` on any uncertified row
        inside a ``lax.cond`` branch (zero overhead when all rows converge).
    return_subspace : bool, default False
        If True, return the full oversampled ``ell`` descending pairs so callers
        can apply host multiplet closure past ``width``; otherwise slice to ``width``.
    return_converged : bool, default False
        If True, return ``(values, vectors, converged)``; otherwise ``(values, vectors)``.
    """
    A = jnp.asarray(A)
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise ValueError(
            f"batched_hermitian_subspace_eigh: expected square (..., n, n), got {A.shape}"
        )
    n = int(A.shape[-1])
    width = int(width)
    if not 1 <= width <= n:
        raise ValueError(f"batched_hermitian_subspace_eigh: width={width} not in [1, {n}]")
    batch_shape = A.shape[:-2]
    over = max(32, width // 2) if oversample is None else max(0, int(oversample))
    ell = min(n, width + over)
    k_out = ell if return_subspace else width

    def _pack(vals, vecs, ok):
        vals = vals[..., :k_out].reshape(batch_shape + (k_out,))
        vecs = vecs[..., :k_out].reshape(batch_shape + (n, k_out))
        if return_converged:
            return vals, vecs, ok.reshape(batch_shape)
        return vals, vecs

    if ell >= n:
        w, v = native_eigh(_sym(A))
        ok_all = jnp.all(jnp.isfinite(w), axis=-1) & jnp.all(jnp.isfinite(v), axis=(-2, -1))
        return _pack(w[..., ::-1], v[..., ::-1], ok_all)

    n_batch = math.prod(batch_shape) if batch_shape else 1
    a_flat = A.reshape(n_batch, n, n)
    mask_flat = (
        None if active_mask is None
        else jnp.asarray(active_mask, dtype=bool).reshape(n_batch)
    )
    is_zero_a = jnp.all(a_flat == 0, axis=(-2, -1))

    real_dtype = A.real.dtype
    key = jax.random.PRNGKey(int(seed))
    # Real starting probe cast to A.dtype: still spans arbitrary complex
    # eigenvectors while preserving exact realness span(Q) = span(conj(Q))
    # on real-symmetric TRIM matrices stored in complex128.
    omega = jax.random.normal(key, (n, ell), dtype=real_dtype).astype(A.dtype)

    x0 = batched_chol_qr2(omega, return_r=False)
    x = jnp.broadcast_to(x0[None], (n_batch, n, ell))
    for _ in range(max(0, int(n_power))):
        x = batched_chol_qr2(jnp.matmul(a_flat, x), return_r=False)

    idx = jnp.arange(ell)[None, :]
    margin = max(1e-3, 100.0 * float(multiplet_tol))
    tol_val = float(tol)
    eps = float(jnp.finfo(real_dtype).eps)
    rcond_gate = None if rcond is None else 0.25 * float(rcond)
    denom_floor = (
        max(100.0 * eps, float(rcond))
        if rcond is not None
        else max(1e-12, 100.0 * eps)
    )
    tiny = float(jnp.finfo(real_dtype).tiny)

    def _ritz(x_cur, step_idx):
        y_cur = jnp.matmul(a_flat, x_cur)
        h_cur = _sym(jnp.matmul(_herm(x_cur), y_cur))
        mu, u = native_eigh(h_cur)
        mu = mu[..., ::-1]
        u = u[..., ::-1]
        v_cur = jnp.matmul(x_cur, u)
        r_all = jnp.matmul(y_cur, u) - v_cur * mu[:, None, :]
        v_norm = jnp.max(jnp.abs(mu), axis=-1, keepdims=True)
        denom = jnp.maximum(jnp.maximum(jnp.abs(mu), denom_floor * v_norm), tiny)
        res_col = jnp.linalg.norm(r_all, axis=-2) / denom

        ref_lam = mu[:, width - 1:width]
        near_cut = (
            (idx >= width - 1)
            & (jnp.abs(mu - ref_lam) <= margin * jnp.maximum(jnp.abs(ref_lam), jnp.abs(mu)))
        )
        last_mult = jnp.max(jnp.where(near_cut, idx, width - 1), axis=-1, keepdims=True)
        guard_end = jnp.minimum(ell - 1, last_mult + 1)
        req = idx <= guard_end
        if rcond_gate is not None:
            req = req & ((mu > rcond_gate * v_norm) | (idx == 0))

        row_res = jnp.max(jnp.where(req, res_col, 0.0), axis=-1)
        # Unshifted subspace iteration certifies algebraic top-width when no
        # significant negative mode enters the dominant subspace.
        psd_ok = mu[:, -1] >= -1e-8 * v_norm[:, 0]
        nonzero_ok = (v_norm[:, 0] > 0.0) | is_zero_a
        finite_ok = (
            jnp.all(jnp.isfinite(mu), axis=-1)
            & jnp.all(jnp.isfinite(u), axis=(-2, -1))
            & jnp.isfinite(row_res)
        )
        row_ok = (row_res <= tol_val) & psd_ok & nonzero_ok & finite_ok
        can_iter = psd_ok & finite_ok
        if mask_flat is not None:
            row_ok = jnp.where(mask_flat, row_ok, True)
            can_iter = jnp.where(mask_flat, can_iter, True)
        return x_cur, y_cur, mu, u, jnp.int32(step_idx), row_ok, can_iter

    def _more(carry):
        return (~jnp.all(carry[5])) & jnp.all(carry[6]) & (carry[4] < int(max_iter))

    def _step(carry):
        x_next = batched_chol_qr2(carry[1], return_r=False)
        return _ritz(x_next, carry[4] + 1)

    x_fin, _, mu_fin, u_fin, _, ok_fin, _ = jax.lax.while_loop(
        _more, _step, _ritz(x, 0),
    )
    v_fin = jnp.matmul(x_fin, u_fin)

    if fallback_to_eigh:
        eye_n = jnp.eye(n, dtype=a_flat.dtype)

        def _fallback_eigh(_):
            a_safe = jnp.where(ok_fin[:, None, None], eye_n[None, :, :], _sym(a_flat))
            w_all, q_all = native_eigh(a_safe)
            fb_ok = (
                jnp.all(jnp.isfinite(w_all), axis=-1)
                & jnp.all(jnp.isfinite(q_all), axis=(-2, -1))
            )
            m_fb = jnp.where(ok_fin[:, None], mu_fin, w_all[:, ::-1][:, :ell])
            v_fb = jnp.where(ok_fin[:, None, None], v_fin, q_all[:, :, ::-1][:, :, :ell])
            return m_fb, v_fb, ok_fin | fb_ok

        mu_fin, v_fin, ok_fin = jax.lax.cond(
            jnp.all(ok_fin),
            lambda _: (mu_fin, v_fin, ok_fin),
            _fallback_eigh,
            None,
        )

    return _pack(mu_fin, v_fin, ok_fin)


def distributed_chol_qr2(rows, axes, *, fallback_qr=None, rcond: float | None = None):
    """Distributed 2-pass Cholesky-QR for row-vector blocks inside ``shard_map``.

    ``rows`` has shape ``(width, *local_vec_shape)`` with the leading block axis
    unsharded and trailing vector axes partitioned over ``axes``.  Computes
    ``A = rows.reshape(width, -1).T = Q_col R`` (returned as
    ``(Q_col.T.reshape(rows.shape), R)`` to match :meth:`DistributedSubspacePlan.qr`):

    1. Reduces only the tiny ``(width, width)`` Gram matrix via
       :func:`lxkit.ordered_psum` (bitwise identical on every rank).
    2. Factors ``G`` via replicated ``(width, width)`` Cholesky and applies
       local triangular solves (two passes for FP64 ``~1e-15`` orthogonality).
    3. Because ``G1``, ``G2``, and the conditioning checks are bitwise identical
       on every rank, every rank enters ``fallback_qr`` (default: exact TSQR)
       synchronously whenever the block is ill-conditioned or rank-deficient.
    """
    rows = jnp.asarray(rows)
    width = int(rows.shape[0])
    flat = rows.reshape(width, -1)
    eye_b = jnp.eye(width, dtype=rows.dtype)
    tol1 = _default_chol_rcond(width, rows.real.dtype) if rcond is None else float(rcond)

    # Pass 1: G1 = A^H A = P^* P^T (packed Hermitian lower triangle -> ~2x fewer bytes).
    g1 = _packed_herm_psum(jnp.matmul(jnp.conj(flat), flat.T), axes)
    l1 = jnp.linalg.cholesky(g1)
    d1 = jnp.real(jnp.diag(l1))
    d1_max = jnp.max(d1)
    d1_min = jnp.min(d1)
    ok1 = jnp.all(jnp.isfinite(l1)) & (d1_max > 0.0) & (d1_min > tol1 * d1_max)
    l1_safe = jnp.where(ok1, l1, eye_b)
    # R1 = L1^H => R1^T = conj(L1); solving conj(L1) @ Q1 = flat gives Q1^T = A @ R1^{-1}.
    q1 = tri_solve_local(jnp.conj(l1_safe), flat, transpose=False, conjugate=False)

    # Pass 2: re-orthogonalize Q1 for full FP64 ~1e-15 orthogonality.
    g2 = _packed_herm_psum(jnp.matmul(jnp.conj(q1), q1.T), axes)
    l2 = jnp.linalg.cholesky(g2)
    d2 = jnp.real(jnp.diag(l2))
    d2_min = jnp.min(d2)
    ok2 = (
        ok1
        & jnp.all(jnp.isfinite(l2))
        & (d2_min > 0.5)
        & (jnp.linalg.norm(g2 - eye_b, axis=(-2, -1)) < 1e-2)
    )
    l2_safe = jnp.where(ok2, l2, eye_b)
    q2 = tri_solve_local(jnp.conj(l2_safe), q1, transpose=False, conjugate=False)
    r_mat = jnp.matmul(jnp.conj(l2_safe.T), jnp.conj(l1_safe.T))

    def _default_tsqr(rows_in):
        flat_in = rows_in.reshape(width, -1)
        q_local, r_local = jnp.linalg.qr(flat_in.T, mode="reduced")
        r_stack = jax.lax.all_gather(r_local, axes, axis=0, tiled=True)
        if int(r_stack.shape[0]) < width:
            raise ValueError(
                f"distributed_chol_qr2: global vector length {int(r_stack.shape[0])} < width {width}"
            )
        q_small, r_out = jnp.linalg.qr(r_stack, mode="reduced")
        height = r_local.shape[0]
        start = jax.lax.axis_index(axes) * height
        factor = jax.lax.dynamic_slice_in_dim(q_small, start, height, axis=0)
        return (q_local @ factor).T.reshape(rows_in.shape), r_out

    fb = _default_tsqr if fallback_qr is None else fallback_qr
    return jax.lax.cond(
        ok2,
        lambda _: (q2.reshape(rows.shape), r_mat),
        lambda _: fb(rows),
        None,
    )


#: Default per-rank row-panel byte cap bounds for :func:`face_chol_qr2`
#: (strictly O(1) across all processor counts P=1..576+; bounded by 5% of device
#: room within ``[32 MiB, 256 MiB]`` so two live panels ``y_p`` and ``q_p`` stay
#: single-pass for b=1 subspace/rSVD panels up to N~30k while panel-scanning
#: smoothly on huge N=60k+ supercells or tight budgets).
_FACE_CHOL_QR_PANEL_MIN_BYTES = 32 << 20
_FACE_CHOL_QR_PANEL_MAX_BYTES = 256 << 20
_FACE_CHOL_QR_GRAM_MIN_BYTES = 64 << 20
_FACE_CHOL_QR_GRAM_MAX_BYTES = 4 << 30


def face_chol_qr2(
    y,
    mesh,
    *,
    fallback_eigh: bool = True,
    return_ok: bool = False,
    shifted: bool = True,
    rcond: float | None = None,
    row_gather_cap_bytes: int | None = None,
    panel_bytes: int | None = None,
    room_bytes: int | None = None,
):
    """2D-face Cholesky-QR with Shifted-CholQR3 upgrade and rank-revealing fallback.

    Orthonormalizes a tall-skinny 2D-face panel stack ``y`` of shape ``(b, n, ell)``
    sharded as ``P(None, 'x', 'y')`` on a square ``p x p`` mesh (``n % p == 0``,
    ``ell % p == 0``), called inside ``jit`` / ``cuda_lhs_jit``:

    0. **Row-slab fast path (strictly ``O(1/P)`` compute & HBM, ``32–256 MiB`` panel cap):**
       Repartitions each ``"x"``-row stripe ``m_loc = n // p`` across ``"y"`` via
       ``lax.all_to_all("y")`` into disjoint ``ceil(h_row / p)``-row slabs of full width
       ``ell`` (true ``O(1/P)`` HBM and compute scaling, with exact zero-row padding/masking
       when ``h_row % p != 0``). When ``n_panel == 1``, converts once via ``all_to_all("y")``
       with zero scan overhead; when ``n_panel > 1``, streams disjoint ``(b, h_slab, ell)``
       slabs through ``lax.scan(..., unroll=1)`` with clamped last-panel windowing and
       overlap masking (zero ``(b, m_loc, ell)`` buffer ever materialized in HLO). Cholesky
       factors are distributed across ``min(b, P)`` ranks using single-matrix 2D ``cholesky``
       per slice, gathered in one collective, and validated locally (zero second ``psum``).
    1. **SUMMA fallback path (``row_gather_cap_bytes == 0`` or oversized Gram):**
       2-pass CholQR2 / sCholQR3 via SUMMA Gram ``G = y^H y`` gathered along leading
       ``axis=0`` (Rule 5.2B), rank-``(0,0)`` ``lax.cond``-guarded ``cholesky`` +
       ``tri_solve_local`` broadcast.
    2. **Shifted CholQR3 upgrade (``1e6 < kappa(y) <= ~1e11``, ``shifted=True``):**
       Reuses ``G1`` with Fukaya–Nakatsukasa–Yanagisawa–Yamamoto (2020) Frobenius shift
       ``s = 11 * (n + ell) * eps * trace(G1)`` followed by two unshifted
       Cholesky passes to achieve ``||Q^H Q - I|| = O(eps)`` with zero ``eigh``.
    3. **Rank-deficient / zero fallback (``fallback_eigh=True``):** 2-pass
       rank-revealing Gram ``checked_local_eigh`` broadcast from rank ``(0,0)``
       on the original unshifted ``y`` (zero null-mode noise amplification).
       When ``fallback_eigh=False``, returns ``(q, chol_ok)`` without tracing
       any local ``ell x ell`` ``eigh`` so callers can dispatch to distributed
       ``eigh_plan.batched`` only on genuine rank deficiency.
    """
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import memory as _lx_memory
    import distrib_la as _dla
    from distrib_la.matmul import matmul as _face_matmul

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        raise ValueError(f"face_chol_qr2 requires a square mesh; got {px}x{py}")
    if y.ndim != 3:
        raise ValueError(f"face_chol_qr2 expects 3D (b, n, ell) face stack; got {y.shape}")
    b, n, ell = int(y.shape[0]), int(y.shape[1]), int(y.shape[2])
    if b < 1 or n < 1 or ell < 1:
        raise ValueError(f"face_chol_qr2 requires positive (b, n, ell); got {(b, n, ell)}")
    if (n % px) or (ell % px):
        raise ValueError(f"face_chol_qr2 requires n={n} and ell={ell} divisible by p={px}")
    m_loc = n // px
    rl, cl = ell // px, ell // py
    eps = float(jnp.finfo(y.real.dtype).eps)
    tol1 = _default_chol_rcond(ell, y.real.dtype) if rcond is None else float(rcond)
    itemsize = int(jnp.dtype(y.dtype).itemsize)

    # Resolve static process-agreed budget without calling live collectives inside traced bodies.
    # Match matmul._panel_budget_bytes: unset/NaN budget defaults to ceil rather than collapsing
    # to the 32/64 MiB floor (tight/exhausted room <= 0 still falls back to floor).
    if room_bytes is not None:
        eff_room = room_bytes
    else:
        _run_bud = _lx_memory.run().get("budget")
        eff_room = _run_bud if _run_bud is not None else float("nan")

    force_summa = (row_gather_cap_bytes is not None and int(row_gather_cap_bytes) <= 0)
    if panel_bytes is not None:
        eff_panel_bytes = max(1, int(panel_bytes))
    elif row_gather_cap_bytes is not None and int(row_gather_cap_bytes) > 0:
        eff_panel_bytes = min(int(row_gather_cap_bytes), _FACE_CHOL_QR_PANEL_MAX_BYTES)
    else:
        eff_panel_bytes = _lx_memory.room_cap_bytes(
            0.05,
            floor=_FACE_CHOL_QR_PANEL_MIN_BYTES,
            ceil=_FACE_CHOL_QR_PANEL_MAX_BYTES,
            room_bytes=eff_room,
            default=_FACE_CHOL_QR_PANEL_MAX_BYTES,
        )

    gram_mult = 10 if fallback_eigh else 5
    gram_cap = _lx_memory.room_cap_bytes(
        0.15,
        floor=_FACE_CHOL_QR_GRAM_MIN_BYTES,
        ceil=_FACE_CHOL_QR_GRAM_MAX_BYTES,
        room_bytes=eff_room,
        default=_FACE_CHOL_QR_GRAM_MAX_BYTES,
    )
    gram_fits = (gram_mult * itemsize * b * ell * ell) <= gram_cap

    if (not force_summa) and gram_fits:
        is_cpx = bool(jnp.iscomplexobj(y))
        p_tot = px * py
        # Each rank holds only ceil(h_row / py) disjoint rows of width ell via all_to_all("y"),
        # delivering O(1/P) HBM and O(1/P) compute scaling instead of O(1/sqrt(P)).
        per_slab_row = itemsize * b * ell
        cap_slab_rows = max(
            1, max(2 * per_slab_row, int(eff_panel_bytes)) // (2 * per_slab_row)
        )
        cap_rows = min(m_loc, cap_slab_rows * py)
        n_panel = -(-m_loc // cap_rows)
        h_row = -(-m_loc // n_panel)
        has_overlap = (m_loc % h_row) != 0

        def _local_row_qr(y_loc):
            # Row-wise prescaling prevents y^H y overflow/underflow at extreme scales (1e+-200)
            # while leaving col(y), exact-zero rows, and non-finite rows untouched.
            s_b = jnp.max(jnp.abs(y_loc), axis=(-2, -1))
            if p_tot > 1:
                s_b = jax.lax.pmax(s_b, ("x", "y"))
            safe_s = jnp.where(jnp.isfinite(s_b) & (s_b > 0.0), s_b, 1.0)
            y_scaled = y_loc / safe_s[:, None, None].astype(y_loc.real.dtype)

            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            rank_id = ix * py + iy
            is_r0 = rank_id == 0

            def _chol_dist(g, mode: str):
                eye_ell = jnp.eye(ell, dtype=g.dtype)
                eye_b = jnp.broadcast_to(eye_ell[None], g.shape)
                if mode == "shifted":
                    diag_g = jnp.real(jnp.diagonal(g, axis1=-2, axis2=-1))
                    tr_g = jnp.sum(jnp.maximum(diag_g, 0.0), axis=-1)
                    shift = 11.0 * (float(n) + float(ell)) * eps * tr_g
                else:
                    diag_g = None
                    tr_g = None
                    shift = None

                def _factor_batch(g_batch, s_batch):
                    if mode == "shifted":
                        g_batch = g_batch + s_batch[:, None, None].astype(g_batch.dtype) * eye_ell[None]
                    return jnp.linalg.cholesky(g_batch)

                def _factor_2d(g_mat, s_val):
                    if mode == "shifted":
                        g_mat = g_mat + s_val.astype(g_mat.dtype) * eye_ell
                    return jnp.linalg.cholesky(g_mat)

                if p_tot == 1:
                    l_raw = _factor_batch(g, shift)
                elif b < p_tot:
                    # Distribute across active ranks only, pack lower triangles (~2x fewer
                    # bytes), and use 2D factored psum('y') + psum('x') instead of a flat
                    # full-mesh psum over all P=4096 ranks.
                    if ell <= 1:
                        tri_shape = (ell, ell)
                    elif ell % 2 == 0:
                        tri_shape = (ell + 1, ell // 2)
                    else:
                        tri_shape = (ell // 2 + 1, ell)
                    active_rank = (ix == 0) & (iy < b) if b <= py else (rank_id < b)
                    my_slot = iy if b <= py else rank_id

                    def _do_one(g_in):
                        if b == 1:
                            s0 = shift[0] if mode == "shifted" else None
                            return _pack_tril_rfp(_factor_2d(g_in[0], s0))[None]
                        idx = jnp.minimum(my_slot, b - 1)
                        g_r = jax.lax.dynamic_index_in_dim(g_in, idx, axis=0, keepdims=False)
                        s_r = (
                            jax.lax.dynamic_index_in_dim(shift, idx, axis=0, keepdims=False)
                            if mode == "shifted" else None
                        )
                        l_r_pack = _pack_tril_rfp(_factor_2d(g_r, s_r))
                        return jnp.zeros((b,) + tri_shape, dtype=g_in.dtype).at[idx].set(l_r_pack)

                    def _zeros_b(g_in):
                        return jnp.zeros((b,) + tri_shape, dtype=g_in.dtype)

                    l_pack_part = jax.lax.cond(active_rank, _do_one, _zeros_b, g)
                    l_pack = jax.lax.psum(l_pack_part, "y")  # exact-reduce: active y-slot cholesky
                    l_pack = jax.lax.psum(l_pack, "x")  # exact-reduce: active x-row cholesky broadcast
                    l_raw = _unpack_tril_rfp(l_pack, ell, hermitian=False)
                else:
                    b_loc = -(-b // p_tot)
                    b_pad = b_loc * p_tot
                    pad_b = b_pad - b
                    if pad_b > 0:
                        g_pad = jnp.concatenate(
                            [g, jnp.broadcast_to(eye_ell[None], (pad_b, ell, ell))], axis=0
                        )
                        s_pad = jnp.pad(shift, (0, pad_b)) if mode == "shifted" else None
                    else:
                        g_pad = g
                        s_pad = shift
                    g_loc = jax.lax.dynamic_slice_in_dim(g_pad, rank_id * b_loc, b_loc, axis=0)
                    s_loc = (
                        jax.lax.dynamic_slice_in_dim(s_pad, rank_id * b_loc, b_loc, axis=0)
                        if mode == "shifted" else None
                    )
                    l_loc_pack = _pack_tril_rfp(_factor_batch(g_loc, s_loc))
                    l_all_pack = jax.lax.all_gather(l_loc_pack, ("x", "y"), axis=0, tiled=True)
                    l_pack = jax.lax.dynamic_slice_in_dim(l_all_pack, 0, b, axis=0) if pad_b > 0 else l_all_pack
                    l_raw = _unpack_tril_rfp(l_pack, ell, hermitian=False)

                # Compute ok locally from the identical gathered (g, l_raw); avoids a second global psum.
                d = jnp.real(jnp.diagonal(l_raw, axis1=-2, axis2=-1))
                if mode == "shifted":
                    ok = (
                        jnp.all(jnp.isfinite(l_raw), axis=(-2, -1))
                        & (tr_g > 0.0)
                        & (jnp.min(diag_g, axis=-1) > 0.0)
                        & (jnp.min(d, axis=-1) > 0.0)
                    )
                elif mode == "pass2":
                    defect = jnp.linalg.norm(g - eye_b, axis=(-2, -1))
                    ok = (
                        jnp.all(jnp.isfinite(l_raw), axis=(-2, -1))
                        & (jnp.min(d, axis=-1) > 0.5)
                        & (defect < 1e-2)
                    )
                else:
                    d_max = jnp.max(d, axis=-1)
                    d_min = jnp.min(d, axis=-1)
                    ok = (
                        jnp.all(jnp.isfinite(l_raw), axis=(-2, -1))
                        & (d_max > 0.0)
                        & (d_min > tol1 * d_max)
                    )
                l_safe = jnp.where(ok[:, None, None], l_raw, eye_b)
                return l_safe, ok

            def _eigh_r0(g):
                """Distribute Gram eigensolve fallback across min(b, P) ranks (never stalls rank 0)."""
                if p_tot == 1:
                    return _dla.checked_local_eigh(g)
                if b == 1:
                    def _do_1(g_in):
                        return _dla.checked_local_eigh(g_in)

                    def _zeros_1(g_in):
                        return (
                            jnp.zeros((1, ell), dtype=g_in.real.dtype),
                            jnp.zeros(g_in.shape, dtype=g_in.dtype),
                        )

                    w_part, v_part = jax.lax.cond(is_r0, _do_1, _zeros_1, g)
                    w_b = jax.lax.psum(jax.lax.psum(w_part, "y"), "x")  # exact-reduce: rank-(0,0) eigh broadcast
                    v_b = jax.lax.psum(jax.lax.psum(v_part, "y"), "x")  # exact-reduce: rank-(0,0) eigh broadcast
                    return w_b, v_b
                if b < p_tot:
                    active_rank = (ix == 0) & (iy < b) if b <= py else (rank_id < b)
                    my_slot = iy if b <= py else rank_id

                    def _do_one(g_in):
                        idx = jnp.minimum(my_slot, b - 1)
                        g_sl = jax.lax.dynamic_slice_in_dim(g_in, idx, 1, axis=0)
                        w_sl, v_sl = _dla.checked_local_eigh(g_sl)
                        return (
                            jnp.zeros((b, ell), dtype=g_in.real.dtype).at[idx].set(w_sl[0]),
                            jnp.zeros(g_in.shape, dtype=g_in.dtype).at[idx].set(v_sl[0]),
                        )

                    def _zeros_b(g_in):
                        return (
                            jnp.zeros((b, ell), dtype=g_in.real.dtype),
                            jnp.zeros(g_in.shape, dtype=g_in.dtype),
                        )

                    w_part, v_part = jax.lax.cond(active_rank, _do_one, _zeros_b, g)
                    w_b = jax.lax.psum(jax.lax.psum(w_part, "y"), "x")  # exact-reduce: active-rank eigh
                    v_b = jax.lax.psum(jax.lax.psum(v_part, "y"), "x")  # exact-reduce: active-rank eigh
                    return w_b, v_b

                eye_ell = jnp.eye(ell, dtype=g.dtype)
                b_loc = -(-b // p_tot)
                b_pad = b_loc * p_tot
                pad_b = b_pad - b
                g_pad = (
                    jnp.concatenate([g, jnp.broadcast_to(eye_ell[None], (pad_b, ell, ell))], axis=0)
                    if pad_b > 0 else g
                )
                g_loc = jax.lax.dynamic_slice_in_dim(g_pad, rank_id * b_loc, b_loc, axis=0)
                w_loc, v_loc = _dla.checked_local_eigh(g_loc)
                w_all = jax.lax.all_gather(w_loc, ("x", "y"), axis=0, tiled=True)
                v_all = jax.lax.all_gather(v_loc, ("x", "y"), axis=0, tiled=True)
                if pad_b > 0:
                    w_all = jax.lax.dynamic_slice_in_dim(w_all, 0, b, axis=0)
                    v_all = jax.lax.dynamic_slice_in_dim(v_all, 0, b, axis=0)
                return w_all, v_all

            if n_panel == 1:
                # Single-panel disjoint row-slab fast path: one all_to_all("y") into (b, ceil(m_loc/py), ell),
                # O(1/P) local Gram + TRSM across all P ranks, and one inverse all_to_all("y") back to face.
                m_slab = -(-m_loc // py)
                m_pad = m_slab * py
                pad_rows = m_pad - m_loc
                pad_mask = (
                    (iy * m_slab + jnp.arange(m_slab, dtype=jnp.int32) < m_loc)[None, :, None]
                    if pad_rows > 0 else None
                )

                def _face_to_slab(cur_face):
                    if py == 1:
                        return cur_face
                    padded = (
                        jnp.pad(cur_face, ((0, 0), (0, pad_rows), (0, 0)))
                        if pad_rows > 0 else cur_face
                    )
                    return lxkit.all_to_all(padded, "y", split_axis=1, concat_axis=2, tiled=True)

                def _slab_to_face(cur_slab):
                    if py == 1:
                        return cur_slab
                    unslab = lxkit.all_to_all(cur_slab, "y", split_axis=2, concat_axis=1, tiled=True)
                    return jax.lax.dynamic_slice_in_dim(unslab, 0, m_loc, axis=1) if pad_rows > 0 else unslab

                def _gram_slab(cur_slab):
                    if pad_mask is not None:
                        cur_slab = jnp.where(pad_mask, cur_slab, jnp.zeros((), cur_slab.dtype))
                    g_loc = jnp.matmul(_herm(cur_slab), cur_slab)
                    return _sym(g_loc) if p_tot == 1 else _packed_herm_psum(g_loc, ("x", "y"))

                def _apply_chol_inv(cur_slab, l_safe):
                    # Right-side Q L^H = Y -> Q = Y L^{-H} locally on disjoint n/P rows (0 collectives).
                    return jax.lax.linalg.triangular_solve(
                        l_safe, cur_slab, left_side=False, lower=True,
                        transpose_a=True, conjugate_a=is_cpx,
                    )

                y_slab = _face_to_slab(y_scaled)
                g1 = _gram_slab(y_slab)
                l1, ok1 = _chol_dist(g1, "pass1")

                def _unshifted_pass2(_):
                    q1 = _apply_chol_inv(y_slab, l1)
                    g2 = _gram_slab(q1)
                    l2, ok2 = _chol_dist(g2, "pass2")
                    ok2_all = jnp.all(ok2)
                    q2 = jax.lax.cond(ok2_all, lambda _: _apply_chol_inv(q1, l2), lambda _: q1, None)
                    return q2, ok2_all

                def _shifted_cholqr3(_):
                    ls, oks = _chol_dist(g1, "shifted")

                    def _after_shift(_):
                        qs = _apply_chol_inv(y_slab, ls)
                        g2s = _gram_slab(qs)
                        l2s, ok2s = _chol_dist(g2s, "pass1")

                        def _pass3(_):
                            q2s = _apply_chol_inv(qs, l2s)
                            g3s = _gram_slab(q2s)
                            l3s, ok3s = _chol_dist(g3s, "pass2")
                            ok3_all = jnp.all(ok3s)
                            q3s = jax.lax.cond(
                                ok3_all, lambda _: _apply_chol_inv(q2s, l3s), lambda _: q2s, None
                            )
                            return q3s, ok3_all

                        return jax.lax.cond(
                            jnp.all(ok2s), _pass3, lambda _: (qs, jnp.bool_(False)), None
                        )

                    return jax.lax.cond(
                        jnp.all(oks), _after_shift, lambda _: (y_slab, jnp.bool_(False)), None
                    )

                q_cand_slab, fast_ok = jax.lax.cond(
                    jnp.all(ok1),
                    _unshifted_pass2,
                    _shifted_cholqr3 if shifted else (lambda _: (y_slab, jnp.bool_(False))),
                    None,
                )

                if fallback_eigh:
                    def _apply_eigh_ortho(cur_slab, gram):
                        lam, u = _eigh_r0(gram)
                        lam_fin = jnp.all(jnp.isfinite(lam), axis=-1)
                        scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
                        keep = lam > (ell * eps) * scale
                        inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
                        t_rep = u * inv_rt[:, None, :]
                        out_slab = jnp.matmul(cur_slab, t_rep)
                        return jnp.where(lam_fin[:, None, None], out_slab, jnp.nan)

                    def _ortho_eigh_fallback(_):
                        # Pass 0 reuses g1; pass 1 polishes orthogonality to O(eps).
                        # Fold into a 2-step fori_loop so HLO traces checked_local_eigh ONCE.
                        def _pass(it, cur_slab):
                            gram = jax.lax.cond(
                                it == jnp.int32(0),
                                lambda _: g1,
                                lambda _: _gram_slab(cur_slab),
                                None,
                            )
                            return _apply_eigh_ortho(cur_slab, gram)

                        return jax.lax.fori_loop(jnp.int32(0), jnp.int32(2), _pass, y_slab)

                    q_slab = jax.lax.cond(fast_ok, lambda _: q_cand_slab, _ortho_eigh_fallback, None)
                else:
                    q_slab = q_cand_slab
                return _slab_to_face(q_slab), fast_ok

            # Multi-panel strictly O(1/P) scan (n_panel > 1): at most two (b, h_slab, ell)
            # slabs (<= panel_bytes) live at once; zero (b, m_loc, ell) buffer in HLO.
            panel_idx = jnp.arange(n_panel, dtype=jnp.int32)
            h_slab = -(-h_row // py)
            h_pad = h_slab * py
            pad_panel_rows = h_pad - h_row
            slab_row_idx = (
                iy * h_slab + jnp.arange(h_slab, dtype=jnp.int32)
                if (has_overlap or pad_panel_rows > 0) else None
            )

            def _panel_to_slab(cur_face, off):
                y_tile = jax.lax.dynamic_slice_in_dim(cur_face, off, h_row, axis=1)
                if py == 1:
                    return y_tile
                padded = (
                    jnp.pad(y_tile, ((0, 0), (0, pad_panel_rows), (0, 0)))
                    if pad_panel_rows > 0 else y_tile
                )
                return lxkit.all_to_all(padded, "y", split_axis=1, concat_axis=2, tiled=True)

            def _slab_to_panel(cur_slab):
                if py == 1:
                    return cur_slab
                unslab = lxkit.all_to_all(cur_slab, "y", split_axis=2, concat_axis=1, tiled=True)
                return jax.lax.dynamic_slice_in_dim(unslab, 0, h_row, axis=1) if pad_panel_rows > 0 else unslab

            def _mask_panel_slab(slab, j, off):
                if slab_row_idx is None:
                    return slab
                valid = jnp.ones((h_slab,), dtype=jnp.bool_)
                if has_overlap:
                    valid = valid & (slab_row_idx >= (j * h_row - off))
                if pad_panel_rows > 0:
                    valid = valid & (slab_row_idx < h_row)
                return jnp.where(valid[None, :, None], slab, jnp.zeros((), slab.dtype))

            def _gram_face(cur_face):
                g0 = jnp.zeros((b, ell, ell), dtype=cur_face.dtype)

                def _step(g_acc, j):
                    off = jnp.minimum(j * h_row, m_loc - h_row)
                    y_p = _mask_panel_slab(_panel_to_slab(cur_face, off), j, off)
                    return g_acc + jnp.matmul(_herm(y_p), y_p), None

                g_loc, _ = jax.lax.scan(_step, g0, panel_idx, unroll=1)
                return _sym(g_loc) if p_tot == 1 else _packed_herm_psum(g_loc, ("x", "y"))

            def _apply_and_gram_face(cur_face, l_safe):
                q0 = jnp.zeros_like(cur_face)
                g0 = jnp.zeros((b, ell, ell), dtype=cur_face.dtype)

                def _step(carry, j):
                    q_acc, g_acc = carry
                    off = jnp.minimum(j * h_row, m_loc - h_row)
                    y_p = _panel_to_slab(cur_face, off)
                    q_p = jax.lax.linalg.triangular_solve(
                        l_safe, y_p, left_side=False, lower=True,
                        transpose_a=True, conjugate_a=is_cpx,
                    )
                    q_valid = _mask_panel_slab(q_p, j, off)
                    g_acc = g_acc + jnp.matmul(_herm(q_valid), q_valid)
                    q_acc = jax.lax.dynamic_update_slice_in_dim(
                        q_acc, _slab_to_panel(q_p), off, axis=1,
                    )
                    return (q_acc, g_acc), None

                (q_face, g_loc), _ = jax.lax.scan(_step, (q0, g0), panel_idx, unroll=1)
                return q_face, (_sym(g_loc) if p_tot == 1 else _packed_herm_psum(g_loc, ("x", "y")))

            def _apply_only_face(cur_face, l_safe):
                q0 = jnp.zeros_like(cur_face)

                def _step(q_acc, j):
                    off = jnp.minimum(j * h_row, m_loc - h_row)
                    y_p = _panel_to_slab(cur_face, off)
                    q_p = jax.lax.linalg.triangular_solve(
                        l_safe, y_p, left_side=False, lower=True,
                        transpose_a=True, conjugate_a=is_cpx,
                    )
                    return jax.lax.dynamic_update_slice_in_dim(
                        q_acc, _slab_to_panel(q_p), off, axis=1,
                    ), None

                q_face, _ = jax.lax.scan(_step, q0, panel_idx, unroll=1)
                return q_face

            g1 = _gram_face(y_scaled)
            l1, ok1 = _chol_dist(g1, "pass1")

            def _unshifted_pass2_p(_):
                q1, g2 = _apply_and_gram_face(y_scaled, l1)
                l2, ok2 = _chol_dist(g2, "pass2")
                ok2_all = jnp.all(ok2)
                q2 = jax.lax.cond(ok2_all, lambda _: _apply_only_face(q1, l2), lambda _: q1, None)
                return q2, ok2_all

            def _shifted_cholqr3_p(_):
                ls, oks = _chol_dist(g1, "shifted")

                def _after_shift(_):
                    qs, g2s = _apply_and_gram_face(y_scaled, ls)
                    l2s, ok2s = _chol_dist(g2s, "pass1")

                    def _pass3(_):
                        q2s, g3s = _apply_and_gram_face(qs, l2s)
                        l3s, ok3s = _chol_dist(g3s, "pass2")
                        ok3_all = jnp.all(ok3s)
                        q3s = jax.lax.cond(
                            ok3_all, lambda _: _apply_only_face(q2s, l3s), lambda _: q2s, None
                        )
                        return q3s, ok3_all

                    return jax.lax.cond(jnp.all(ok2s), _pass3, lambda _: (qs, jnp.bool_(False)), None)

                return jax.lax.cond(jnp.all(oks), _after_shift, lambda _: (y_scaled, jnp.bool_(False)), None)

            q_cand, fast_ok = jax.lax.cond(
                jnp.all(ok1),
                _unshifted_pass2_p,
                _shifted_cholqr3_p if shifted else (lambda _: (y_scaled, jnp.bool_(False))),
                None,
            )

            if fallback_eigh:
                def _apply_eigh_ortho_face(cur_face, gram):
                    lam, u = _eigh_r0(gram)
                    lam_fin = jnp.all(jnp.isfinite(lam), axis=-1)
                    scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
                    keep = lam > (ell * eps) * scale
                    inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
                    t_rep = u * inv_rt[:, None, :]
                    q0 = jnp.zeros_like(cur_face)
                    g0 = jnp.zeros((b, ell, ell), dtype=cur_face.dtype)

                    def _step_g(carry, j):
                        q_acc, g_acc = carry
                        off = jnp.minimum(j * h_row, m_loc - h_row)
                        y_p = _panel_to_slab(cur_face, off)
                        out_p = jnp.where(lam_fin[:, None, None], jnp.matmul(y_p, t_rep), jnp.nan)
                        out_valid = _mask_panel_slab(out_p, j, off)
                        g_acc = g_acc + jnp.matmul(_herm(out_valid), out_valid)
                        q_acc = jax.lax.dynamic_update_slice_in_dim(
                            q_acc, _slab_to_panel(out_p), off, axis=1,
                        )
                        return (q_acc, g_acc), None

                    (q_face, g_loc), _ = jax.lax.scan(_step_g, (q0, g0), panel_idx, unroll=1)
                    return q_face, (_sym(g_loc) if p_tot == 1 else _packed_herm_psum(g_loc, ("x", "y")))

                def _ortho_eigh_fallback_p(_):
                    # Pass 0 reuses g1; pass 1 polishes orthogonality to O(eps).
                    # Fold into a 2-step fori_loop so HLO traces checked_local_eigh ONCE.
                    def _pass(_it, carry):
                        return _apply_eigh_ortho_face(carry[0], carry[1])

                    q_out, _ = jax.lax.fori_loop(
                        jnp.int32(0), jnp.int32(2), _pass, (y_scaled, g1),
                    )
                    return q_out

                q_loc = jax.lax.cond(fast_ok, lambda _: q_cand, _ortho_eigh_fallback_p, None)
            else:
                q_loc = q_cand
            return q_loc, fast_ok

        _row_qr_fn = shard_map(
            _local_row_qr, mesh=mesh, in_specs=(P(None, "x", "y"),),
            out_specs=(P(None, "x", "y"), P()), check_vma=False,
        )
        q_out, fast_ok = _row_qr_fn(y)
        if return_ok:
            return q_out, fast_ok
        return q_out

    mm = lambda a, bm, **kw: _face_matmul(
        a, bm, mesh=mesh, backend="distributed", batched_route="auto", **kw
    )

    def _gather_small(mat_face):
        # Leading axis=0 all_gather avoids XLA layout-conversion temporaries (Rule 5.2B).
        gx = jax.lax.all_gather(mat_face, "x", axis=0)
        gxy = jax.lax.all_gather(gx, "y", axis=0)
        return jnp.transpose(gxy, (2, 1, 3, 0, 4)).reshape((b, ell, ell))

    def _tile_small(mat_rep):
        ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        return jax.lax.dynamic_slice(
            mat_rep, (jnp.int32(0), ix * rl, iy * cl), (b, rl, cl)
        )

    def _make_chol_inv_r0(mode: str):
        def _local_chol(g):
            def _do_chol(g_in):
                # Build eye inside trace (iota/compare, zero pinned arrays / zero HLO hex bloat).
                eye_ell = jnp.eye(ell, dtype=g_in.dtype)[None]
                if mode == "shifted":
                    diag_g = jnp.real(jnp.diagonal(g_in, axis1=-2, axis2=-1))
                    tr_g = jnp.sum(jnp.maximum(diag_g, 0.0), axis=-1)
                    # Fukaya et al. (2020) Frobenius shift: tr_g = ||Y||_F^2 already bounds
                    # ||E_gemm + E_chol||_2 <= (n + ell) * eps * tr_g, giving 11x margin up to kappa ~ 1e10-1e11.
                    shift = 11.0 * (float(n) + float(ell)) * eps * tr_g
                    g_use = g_in + shift[:, None, None].astype(g_in.dtype) * eye_ell
                    l = jnp.linalg.cholesky(g_use)
                    d = jnp.real(jnp.diagonal(l, axis1=-2, axis2=-1))
                    # Reject exact zero-padded columns before running sCholQR3 (rank < ell guarantees Pass-2 failure).
                    ok = (
                        jnp.all(jnp.isfinite(l), axis=(-2, -1))
                        & (tr_g > 0.0)
                        & (jnp.min(diag_g, axis=-1) > 0.0)
                        & (jnp.min(d, axis=-1) > 0.0)
                    )
                else:
                    l = jnp.linalg.cholesky(g_in)
                    d = jnp.real(jnp.diagonal(l, axis1=-2, axis2=-1))
                    if mode == "pass2":
                        defect = jnp.linalg.norm(g_in - eye_ell, axis=(-2, -1))
                        ok = jnp.all(jnp.isfinite(l), axis=(-2, -1)) & (jnp.min(d, axis=-1) > 0.5) & (defect < 1e-2)
                    else:
                        d_max = jnp.max(d, axis=-1)
                        d_min = jnp.min(d, axis=-1)
                        ok = jnp.all(jnp.isfinite(l), axis=(-2, -1)) & (d_max > 0.0) & (d_min > tol1 * d_max)
                eye_b = jnp.broadcast_to(eye_ell, g_in.shape)
                l_safe = jnp.where(ok[:, None, None], l, eye_b)
                # L^H @ X = I -> X = L^{-H}, so (Y @ X)^H (Y @ X) = L^{-1} L L^H L^{-H} = I.
                # Route through tri_solve_local for ROCm >2^31-byte trsm span safety.
                x = _dla.tri_solve_local(
                    l_safe, eye_b, transpose=True, conjugate=bool(jnp.iscomplexobj(g_in)),
                )
                ok = ok & jnp.all(jnp.isfinite(x), axis=(-2, -1))
                x = jnp.where(ok[:, None, None], x, eye_b)
                return x, ok.astype(jnp.int32)

            if px * py == 1:
                x, ok_i32 = _do_chol(g)
                return x, ok_i32.astype(jnp.bool_)

            def _zeros_chol(g_in):
                return (
                    jnp.zeros(g_in.shape, dtype=g_in.dtype),
                    jnp.zeros((b,), dtype=jnp.int32),
                )

            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            x_part, ok_part = jax.lax.cond(is_r0, _do_chol, _zeros_chol, g)
            x_b = jax.lax.psum(x_part, ("x", "y"))  # exact-reduce: rank-(0,0) chol broadcast
            ok_b = jax.lax.psum(ok_part, ("x", "y")).astype(jnp.bool_)  # exact-reduce: rank-(0,0) chol ok broadcast
            return x_b, ok_b

        return shard_map(_local_chol, mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False)

    _gather_small_fn = shard_map(
        _gather_small, mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False
    )
    _tile_small_fn = shard_map(
        _tile_small, mesh=mesh, in_specs=(P(),), out_specs=P(None, "x", "y"), check_vma=False
    )
    _chol_p1 = _make_chol_inv_r0("pass1")
    _chol_p2 = _make_chol_inv_r0("pass2")
    _chol_sh = _make_chol_inv_r0("shifted") if shifted else None

    def _prescale_local(y_loc):
        s_b = jnp.max(jnp.abs(y_loc), axis=(-2, -1))
        if px * py > 1:
            s_b = jax.lax.pmax(s_b, ("x", "y"))
        safe_s = jnp.where(jnp.isfinite(s_b) & (s_b > 0.0), s_b, 1.0)
        return y_loc / safe_s[:, None, None].astype(y_loc.real.dtype)

    _prescale_fn = shard_map(
        _prescale_local, mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(None, "x", "y"), check_vma=False,
    )
    # Row-wise prescaling prevents y^H y overflow/underflow at extreme scales (e.g. 1e+-200)
    # while leaving col(y), exact-zero rows, and non-finite rows untouched.
    y_work = _prescale_fn(y)

    def _gram_rep(cur):
        return _sym(_gather_small_fn(mm(cur, cur, transa="C")))

    g1 = _gram_rep(y_work)
    x1, ok1 = _chol_p1(g1)

    def _unshifted_pass2(_):
        q1 = mm(y_work, _tile_small_fn(x1))
        g2 = _gram_rep(q1)
        x2, ok2 = _chol_p2(g2)
        ok2_all = jnp.all(ok2)
        q2 = jax.lax.cond(ok2_all, lambda _: mm(q1, _tile_small_fn(x2)), lambda _: q1, None)
        return q2, ok2_all

    def _shifted_cholqr3(_):
        xs, oks = _chol_sh(g1)

        def _after_shift(_):
            qs = mm(y_work, _tile_small_fn(xs))
            g2s = _gram_rep(qs)
            x2s, ok2s = _chol_p1(g2s)

            def _pass3(_):
                q2s = mm(qs, _tile_small_fn(x2s))
                g3s = _gram_rep(q2s)
                x3s, ok3s = _chol_p2(g3s)
                ok3_all = jnp.all(ok3s)
                q3s = jax.lax.cond(ok3_all, lambda _: mm(q2s, _tile_small_fn(x3s)), lambda _: q2s, None)
                return q3s, ok3_all

            return jax.lax.cond(jnp.all(ok2s), _pass3, lambda _: (qs, jnp.bool_(False)), None)

        return jax.lax.cond(jnp.all(oks), _after_shift, lambda _: (y_work, jnp.bool_(False)), None)

    q_cand, fast_ok = jax.lax.cond(
        jnp.all(ok1),
        _unshifted_pass2,
        _shifted_cholqr3 if shifted else (lambda _: (y_work, jnp.bool_(False))),
        None,
    )

    if fallback_eigh:
        def _solve_eigh_r0(g):
            p_tot_s = px * py
            if p_tot_s == 1:
                return _dla.checked_local_eigh(g)
            ix_s = jax.lax.axis_index("x")
            iy_s = jax.lax.axis_index("y")
            rank_s = ix_s * py + iy_s
            if b == 1:
                is_r0 = (ix_s == 0) & (iy_s == 0)
                w_part, v_part = jax.lax.cond(
                    is_r0,
                    lambda g_in: _dla.checked_local_eigh(g_in),
                    lambda g_in: (
                        jnp.zeros((1, ell), dtype=g_in.real.dtype),
                        jnp.zeros(g_in.shape, dtype=g_in.dtype),
                    ),
                    g,
                )
                return (
                    jax.lax.psum(jax.lax.psum(w_part, "y"), "x"),  # exact-reduce: rank-(0,0) eigh broadcast
                    jax.lax.psum(jax.lax.psum(v_part, "y"), "x"),  # exact-reduce: rank-(0,0) eigh broadcast
                )
            if b < p_tot_s:
                active_r = (ix_s == 0) & (iy_s < b) if b <= py else (rank_s < b)
                my_slot = iy_s if b <= py else rank_s

                def _do_one(g_in):
                    idx = jnp.minimum(my_slot, b - 1)
                    g_sl = jax.lax.dynamic_slice_in_dim(g_in, idx, 1, axis=0)
                    w_sl, v_sl = _dla.checked_local_eigh(g_sl)
                    return (
                        jnp.zeros((b, ell), dtype=g_in.real.dtype).at[idx].set(w_sl[0]),
                        jnp.zeros(g_in.shape, dtype=g_in.dtype).at[idx].set(v_sl[0]),
                    )

                w_part, v_part = jax.lax.cond(
                    active_r,
                    _do_one,
                    lambda g_in: (
                        jnp.zeros((b, ell), dtype=g_in.real.dtype),
                        jnp.zeros(g_in.shape, dtype=g_in.dtype),
                    ),
                    g,
                )
                return (
                    jax.lax.psum(jax.lax.psum(w_part, "y"), "x"),  # exact-reduce: active-rank eigh
                    jax.lax.psum(jax.lax.psum(v_part, "y"), "x"),  # exact-reduce: active-rank eigh
                )
            eye_ell = jnp.eye(ell, dtype=g.dtype)
            b_loc = -(-b // p_tot_s)
            b_pad = b_loc * p_tot_s
            pad_b = b_pad - b
            g_pad = (
                jnp.concatenate([g, jnp.broadcast_to(eye_ell[None], (pad_b, ell, ell))], axis=0)
                if pad_b > 0 else g
            )
            g_loc = jax.lax.dynamic_slice_in_dim(g_pad, rank_s * b_loc, b_loc, axis=0)
            w_loc, v_loc = _dla.checked_local_eigh(g_loc)
            w_all = jax.lax.all_gather(w_loc, ("x", "y"), axis=0, tiled=True)
            v_all = jax.lax.all_gather(v_loc, ("x", "y"), axis=0, tiled=True)
            if pad_b > 0:
                w_all = jax.lax.dynamic_slice_in_dim(w_all, 0, b, axis=0)
                v_all = jax.lax.dynamic_slice_in_dim(v_all, 0, b, axis=0)
            return w_all, v_all

        _eigh_r0_bcast = shard_map(
            _solve_eigh_r0, mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False
        )

        def _apply_eigh_ortho(cur, gram):
            lam, u = _eigh_r0_bcast(gram)
            lam_fin = jnp.all(jnp.isfinite(lam), axis=-1)
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            keep = lam > (ell * eps) * scale
            inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
            t_rep = jnp.where(lam_fin[:, None, None], u * inv_rt[:, None, :], jnp.nan)
            return mm(cur, _tile_small_fn(t_rep))

        def _ortho_eigh_fallback(cur_y):
            # Pass 0 reuses g1 (saves 1 SUMMA GEMM); pass 1 polishes orthogonality to O(eps).
            # Fold into a 2-step fori_loop so HLO traces checked_local_eigh ONCE.
            def _pass(it, cur):
                gram = jax.lax.cond(
                    it == jnp.int32(0),
                    lambda _: g1,
                    lambda _: _gram_rep(cur),
                    None,
                )
                return _apply_eigh_ortho(cur, gram)

            return jax.lax.fori_loop(jnp.int32(0), jnp.int32(2), _pass, cur_y)

        # Fall back on original prescaled unshifted y_work so null-mode noise is never amplified.
        q_out = jax.lax.cond(fast_ok, lambda _: q_cand, lambda _: _ortho_eigh_fallback(y_work), None)
    else:
        q_out = q_cand

    if return_ok:
        return q_out, fast_ok
    return q_out
