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

import math

import jax
import jax.numpy as jnp
from lxkit import ordered_psum

from distrib_la._result_check import native_eigh

__all__ = [
    "chol_qr2",
    "batched_chol_qr2",
    "batched_gram_right_svd",
    "batched_hermitian_subspace_eigh",
    "distributed_chol_qr2",
]


def _herm(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _sym(a):
    return 0.5 * (a + _herm(a))


def _default_chol_rcond(n: int, real_dtype) -> float:
    """Safe lower bound on ``min(diag(L1)) / max(diag(L1))`` for 2-pass CholQR."""
    eps = float(jnp.finfo(real_dtype).eps)
    return max(1e-6, 10.0 * math.sqrt(max(int(n), 1) * eps))


def batched_chol_qr2(A, *, rcond: float | None = None, return_r: bool = True):
    """2-pass Cholesky-QR on ``A (..., m, n)`` with automatic exact QR fallback.

    On well-conditioned matrices (``kappa(A) <= ~1/rcond``), performs two
    passes of ``G = A^H A -> L = chol(G) -> Q = A L^{-H}`` (pure batched GEMMs
    and triangular solves, zero ``geqr2`` launches) to reach full FP64
    ``~1e-15`` orthogonality ``||Q^H Q - I||`` and reconstruction
    ``||A - Q R|| / ||A||``.  Exact zero matrices return ``(I_{m,n}, 0)``
    directly without falling back.  Any individual matrix whose Cholesky factor
    is non-finite, ill-conditioned, or fails Pass-1 orthogonality verification
    triggers exact ``jnp.linalg.qr`` inside a ``lax.cond`` branch (zero
    overhead on the fast path).

    Parameters
    ----------
    A : jax.Array, shape ``(..., m, n)``
        Real or complex floating matrix or batch of matrices.
    rcond : float or None, optional
        Minimum allowed ratio ``min(diag(L1)) / max(diag(L1))`` on Pass 1.
        Defaults to ``max(1e-6, 10 * sqrt(n * eps))``.
    return_r : bool, default True
        When True return ``(Q, R)``; when False return ``Q`` only.
    """
    A = jnp.asarray(A)
    if A.ndim < 2:
        raise ValueError(f"batched_chol_qr2: expected rank >= 2, got shape {A.shape}")
    m, n = int(A.shape[-2]), int(A.shape[-1])
    if n == 0:
        q0 = jnp.zeros(A.shape, dtype=A.dtype)
        if not return_r:
            return q0
        return q0, jnp.zeros(A.shape[:-2] + (0, 0), dtype=A.dtype)
    if m < n:
        q, r = jnp.linalg.qr(A, mode="reduced")
        return (q, r) if return_r else q

    batch_shape = A.shape[:-2]
    tol1 = _default_chol_rcond(n, A.real.dtype) if rcond is None else float(rcond)
    eye_n = jnp.eye(n, dtype=A.dtype)
    eye_mn = jnp.eye(m, n, dtype=A.dtype)

    is_zero = jnp.all(A == 0, axis=(-2, -1))

    # Pass 1: G1 = A^H A = L1 L1^H, Q1 = A L1^{-H}
    g1 = _sym(jnp.matmul(_herm(A), A))
    l1 = jnp.linalg.cholesky(g1)
    d1 = jnp.real(jnp.diagonal(l1, axis1=-2, axis2=-1))
    d1_max = jnp.max(d1, axis=-1)
    d1_min = jnp.min(d1, axis=-1)
    ok1 = (
        jnp.all(jnp.isfinite(l1), axis=(-2, -1))
        & (d1_max > 0.0)
        & (d1_min > tol1 * d1_max)
    )
    l1_safe = jnp.where(ok1[..., None, None], l1, eye_n)
    q1 = jax.lax.linalg.triangular_solve(
        l1_safe, A, left_side=False, lower=True, transpose_a=True, conjugate_a=True,
    )

    # Pass 2: G2 = Q1^H Q1 = L2 L2^H, Q2 = Q1 L2^{-H}.
    # Yamamoto et al. (2015): ||G2 - I|| < 1e-2 guarantees ||Q2^H Q2 - I|| = O(eps).
    g2 = _sym(jnp.matmul(_herm(q1), q1))
    l2 = jnp.linalg.cholesky(g2)
    d2 = jnp.real(jnp.diagonal(l2, axis1=-2, axis2=-1))
    d2_min = jnp.min(d2, axis=-1)
    ortho_defect = jnp.max(jnp.abs(g2 - eye_n), axis=(-2, -1))
    ok2 = (
        ok1
        & jnp.all(jnp.isfinite(l2), axis=(-2, -1))
        & (d2_min > 0.5)
        & (ortho_defect < 1e-2)
    )
    l2_safe = jnp.where(ok2[..., None, None], l2, eye_n)
    q2 = jax.lax.linalg.triangular_solve(
        l2_safe, q1, left_side=False, lower=True, transpose_a=True, conjugate_a=True,
    )

    q_fast = jnp.where(is_zero[..., None, None], eye_mn, q2)
    handled = ok2 | is_zero
    if return_r:
        r2 = jnp.matmul(_herm(l2_safe), _herm(l1_safe))
        r_fast = jnp.where(is_zero[..., None, None], jnp.zeros_like(r2), r2)

    if not batch_shape:
        if return_r:
            return jax.lax.cond(
                handled,
                lambda _: (q_fast, r_fast),
                lambda _: tuple(jnp.linalg.qr(A, mode="reduced")),
                None,
            )
        return jax.lax.cond(
            handled,
            lambda _: q_fast,
            lambda _: jnp.linalg.qr(A, mode="reduced")[0],
            None,
        )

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

        return jax.lax.cond(
            jnp.all(handled),
            lambda _: (q_fast, r_fast),
            _fallback_qr_both,
            None,
        )

    def _fallback_qr_only(_):
        a_safe = jnp.where(h_flat[:, None, None], eye_mn[None, :, :], a_flat)
        qf_qr = jax.vmap(lambda ai: jnp.linalg.qr(ai, mode="reduced")[0])(a_safe)
        qf = jnp.where(h_flat[:, None, None], q_flat, qf_qr)
        return qf.reshape(A.shape)

    return jax.lax.cond(
        jnp.all(handled),
        lambda _: q_fast,
        _fallback_qr_only,
        None,
    )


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

    # Pass 1: G1 = A^H A = P^* P^T (reduced in rank order across axes).
    g1 = ordered_psum(jnp.matmul(jnp.conj(flat), flat.T), axes)
    g1 = 0.5 * (g1 + jnp.conj(g1.T))
    l1 = jnp.linalg.cholesky(g1)
    d1 = jnp.real(jnp.diag(l1))
    d1_max = jnp.max(d1)
    d1_min = jnp.min(d1)
    ok1 = jnp.all(jnp.isfinite(l1)) & (d1_max > 0.0) & (d1_min > tol1 * d1_max)
    l1_safe = jnp.where(ok1, l1, eye_b)
    # R1 = L1^H => R1^T = conj(L1); solving conj(L1) @ Q1 = flat gives Q1^T = A @ R1^{-1}.
    q1 = jax.lax.linalg.triangular_solve(
        jnp.conj(l1_safe), flat, left_side=True, lower=True,
        transpose_a=False, conjugate_a=False,
    )

    # Pass 2: re-orthogonalize Q1 for full FP64 ~1e-15 orthogonality.
    g2 = ordered_psum(jnp.matmul(jnp.conj(q1), q1.T), axes)
    g2 = 0.5 * (g2 + jnp.conj(g2.T))
    l2 = jnp.linalg.cholesky(g2)
    d2 = jnp.real(jnp.diag(l2))
    d2_min = jnp.min(d2)
    ok2 = (
        ok1
        & jnp.all(jnp.isfinite(l2))
        & (d2_min > 0.5)
        & (jnp.max(jnp.abs(g2 - eye_b)) < 1e-2)
    )
    l2_safe = jnp.where(ok2, l2, eye_b)
    q2 = jax.lax.linalg.triangular_solve(
        jnp.conj(l2_safe), q1, left_side=True, lower=True,
        transpose_a=False, conjugate_a=False,
    )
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
