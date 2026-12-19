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
    q1 = tri_solve_local(jnp.conj(l1_safe), flat, transpose=False, conjugate=False)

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


#: Maximum per-rank byte footprint for the single-row ``"y"``-gather local-row
#: fast path in :func:`face_chol_qr2` (static shape threshold, 100% deterministic
#: across ranks; covers up to ``N=60k, ell=4136, P=64`` at ~473 MiB/rank).
_FACE_CHOL_QR_ROW_GATHER_BYTES = 512 << 20


def face_chol_qr2(
    y,
    mesh,
    *,
    fallback_eigh: bool = True,
    return_ok: bool = False,
    shifted: bool = True,
    rcond: float | None = None,
    row_gather_cap_bytes: int | None = None,
):
    """2D-face Cholesky-QR with Shifted-CholQR3 upgrade and rank-revealing fallback.

    Orthonormalizes a tall-skinny 2D-face panel stack ``y`` of shape ``(b, n, ell)``
    sharded as ``P(None, 'x', 'y')`` on a square ``p x p`` mesh (``n % p == 0``,
    ``ell % p == 0``), called inside ``jit`` / ``cuda_lhs_jit``:

    0. **Local-row fast path (``p > 1`` and ``itemsize * b * max(n // p, ell) * ell <= row_gather_cap_bytes``):**
       Gathers each ``"x"``-row stripe once along ``"y"`` (leading ``axis=0`` gather,
       Rule 5.2B), forms ``G = Y^H Y`` via one local GEMM + ``ordered_psum("x")``,
       and applies right-side ``triangular_solve`` locally with zero SUMMA collectives,
       slicing back to ``P(None, 'x', 'y')`` at the end.
    1. **SUMMA fast path (``kappa(y) <= ~1e6``):** 2-pass CholQR2 via SUMMA Gram
       ``G = y^H y`` gathered along leading ``axis=0`` (Rule 5.2B), rank-``(0,0)``
       ``cholesky`` + ``triangular_solve`` broadcast (0 pinned device constants,
       bitwise-identical branch consensus across all ranks).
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
    m_loc, k_loc = n // px, ell // py
    rl, cl = ell // px, ell // py
    eps = float(jnp.finfo(y.real.dtype).eps)
    tol1 = _default_chol_rcond(ell, y.real.dtype) if rcond is None else float(rcond)
    itemsize = int(jnp.dtype(y.dtype).itemsize)
    if row_gather_cap_bytes is None:
        try:
            from common.gpu_utils import device_budget_bytes as _dev_bud
            _bud = float(_dev_bud())
        except (ImportError, RuntimeError, ValueError):
            _bud = 0.0
        # Account for ~3x live panel copies (y_row, q1, q2) inside _local_row_qr:
        # ~162 MiB cap on 6.5 GB (<= 550 MiB peak), full 512 MiB on 40/64 GB.
        cap_bytes = (
            min(_FACE_CHOL_QR_ROW_GATHER_BYTES, max(64 << 20, int(0.025 * _bud)))
            if _bud > 0.0
            else _FACE_CHOL_QR_ROW_GATHER_BYTES
        )
    else:
        cap_bytes = int(row_gather_cap_bytes)
    if px > 1 and itemsize * b * max(m_loc, ell) * ell <= cap_bytes:
        is_cpx = bool(jnp.iscomplexobj(y))

        def _local_row_qr(y_loc):
            # Row-wise prescaling prevents y^H y overflow/underflow at extreme scales (1e+-200)
            # while leaving col(y), exact-zero rows, and non-finite rows untouched.
            s_b = jax.lax.pmax(jnp.max(jnp.abs(y_loc), axis=(-2, -1)), ("x", "y"))
            safe_s = jnp.where(jnp.isfinite(s_b) & (s_b > 0.0), s_b, 1.0)
            y_scaled = y_loc / safe_s[:, None, None].astype(y_loc.real.dtype)

            # Single leading axis=0 gather along "y" (Rule 5.2B & Frontier Rule A safe):
            # every rank in row stripe ix holds the full (b, m_loc, ell) panel.
            gy = jax.lax.all_gather(y_scaled, "y", axis=0)
            y_row = jnp.transpose(gy, (1, 2, 0, 3)).reshape((b, m_loc, ell))
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)

            def _gram_row(cur_row):
                g_loc = jnp.matmul(_herm(cur_row), cur_row)
                return _sym(ordered_psum(g_loc, "x"))

            def _chol_r0(g, mode: str):
                eye_ell = jnp.eye(ell, dtype=g.dtype)[None]
                eye_b = jnp.broadcast_to(eye_ell, g.shape)
                if mode == "shifted":
                    diag_g = jnp.real(jnp.diagonal(g, axis1=-2, axis2=-1))
                    tr_g = jnp.sum(jnp.maximum(diag_g, 0.0), axis=-1)
                    shift = 11.0 * (float(n) + float(ell)) * eps * tr_g
                    g_use = g + shift[:, None, None].astype(g.dtype) * eye_b
                    l = jnp.linalg.cholesky(g_use)
                    d = jnp.real(jnp.diagonal(l, axis1=-2, axis2=-1))
                    ok = (
                        jnp.all(jnp.isfinite(l), axis=(-2, -1))
                        & (tr_g > 0.0)
                        & (jnp.min(diag_g, axis=-1) > 0.0)
                        & (jnp.min(d, axis=-1) > 0.0)
                    )
                else:
                    l = jnp.linalg.cholesky(g)
                    d = jnp.real(jnp.diagonal(l, axis1=-2, axis2=-1))
                    if mode == "pass2":
                        defect = jnp.max(jnp.abs(g - eye_b), axis=(-2, -1))
                        ok = (
                            jnp.all(jnp.isfinite(l), axis=(-2, -1))
                            & (jnp.min(d, axis=-1) > 0.5)
                            & (defect < 1e-2)
                        )
                    else:
                        d_max = jnp.max(d, axis=-1)
                        d_min = jnp.min(d, axis=-1)
                        ok = (
                            jnp.all(jnp.isfinite(l), axis=(-2, -1))
                            & (d_max > 0.0)
                            & (d_min > tol1 * d_max)
                        )
                l_safe = jnp.where(ok[:, None, None], l, eye_b)
                l_b = jax.lax.psum(
                    jnp.where(is_r0, l_safe, jnp.zeros_like(l_safe)), ("x", "y")
                )  # exact-reduce: rank-(0,0) chol factor broadcast
                ok_b = jax.lax.psum(
                    jnp.where(is_r0, ok.astype(jnp.int32), jnp.zeros(ok.shape, dtype=jnp.int32)),
                    ("x", "y"),
                ).astype(jnp.bool_)  # exact-reduce: rank-(0,0) chol ok broadcast
                return l_b, ok_b

            def _apply_chol_inv(cur_row, l_safe):
                # Right-side Q L^H = Y -> Q = Y L^{-H} locally (0 collectives).
                return jax.lax.linalg.triangular_solve(
                    l_safe, cur_row, left_side=False, lower=True,
                    transpose_a=True, conjugate_a=is_cpx,
                )

            g1 = _gram_row(y_row)
            l1, ok1 = _chol_r0(g1, "pass1")

            def _unshifted_pass2(_):
                q1 = _apply_chol_inv(y_row, l1)
                g2 = _gram_row(q1)
                l2, ok2 = _chol_r0(g2, "pass2")
                ok2_all = jnp.all(ok2)
                q2 = jax.lax.cond(ok2_all, lambda _: _apply_chol_inv(q1, l2), lambda _: q1, None)
                return q2, ok2_all

            def _shifted_cholqr3(_):
                ls, oks = _chol_r0(g1, "shifted")

                def _after_shift(_):
                    qs = _apply_chol_inv(y_row, ls)
                    g2s = _gram_row(qs)
                    l2s, ok2s = _chol_r0(g2s, "pass1")

                    def _pass3(_):
                        q2s = _apply_chol_inv(qs, l2s)
                        g3s = _gram_row(q2s)
                        l3s, ok3s = _chol_r0(g3s, "pass2")
                        ok3_all = jnp.all(ok3s)
                        q3s = jax.lax.cond(
                            ok3_all, lambda _: _apply_chol_inv(q2s, l3s), lambda _: q2s, None
                        )
                        return q3s, ok3_all

                    return jax.lax.cond(jnp.all(ok2s), _pass3, lambda _: (qs, jnp.bool_(False)), None)

                return jax.lax.cond(jnp.all(oks), _after_shift, lambda _: (y_row, jnp.bool_(False)), None)

            q_cand, fast_ok = jax.lax.cond(
                jnp.all(ok1),
                _unshifted_pass2,
                _shifted_cholqr3 if shifted else (lambda _: (y_row, jnp.bool_(False))),
                None,
            )

            if fallback_eigh:
                def _eigh_r0(g):
                    w, v = _dla.checked_local_eigh(g)
                    w_b = jax.lax.psum(
                        jnp.where(is_r0, w, jnp.zeros_like(w)), ("x", "y")
                    )  # exact-reduce: rank-(0,0) eigh broadcast
                    v_b = jax.lax.psum(
                        jnp.where(is_r0, v, jnp.zeros_like(v)), ("x", "y")
                    )  # exact-reduce: rank-(0,0) eigh broadcast
                    return w_b, v_b

                def _apply_eigh_ortho(cur_row, gram):
                    lam, u = _eigh_r0(gram)
                    lam_fin = jnp.all(jnp.isfinite(lam), axis=-1)
                    scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
                    keep = lam > (ell * eps) * scale
                    inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
                    t_rep = u * inv_rt[:, None, :]
                    out_row = jnp.matmul(cur_row, t_rep)
                    return jnp.where(lam_fin[:, None, None], out_row, jnp.nan)

                def _ortho_eigh_fallback(_):
                    # Pass 0 reuses g1; pass 1 polishes orthogonality to O(eps).
                    cur1 = _apply_eigh_ortho(y_row, g1)
                    return _apply_eigh_ortho(cur1, _gram_row(cur1))

                q_row = jax.lax.cond(fast_ok, lambda _: q_cand, _ortho_eigh_fallback, None)
            else:
                q_row = q_cand

            iy = jax.lax.axis_index("y")
            q_loc = jax.lax.dynamic_slice_in_dim(q_row, iy * k_loc, k_loc, axis=2)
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
            # Build eye inside trace (iota/compare, zero pinned arrays / zero HLO hex bloat).
            eye_ell = jnp.eye(ell, dtype=g.dtype)[None]
            if mode == "shifted":
                diag_g = jnp.real(jnp.diagonal(g, axis1=-2, axis2=-1))
                tr_g = jnp.sum(jnp.maximum(diag_g, 0.0), axis=-1)
                # Fukaya et al. (2020) Frobenius shift: tr_g = ||Y||_F^2 already bounds
                # ||E_gemm + E_chol||_2 <= (n + ell) * eps * tr_g, giving 11x margin up to kappa ~ 1e10-1e11.
                shift = 11.0 * (float(n) + float(ell)) * eps * tr_g
                g_use = g + shift[:, None, None].astype(g.dtype) * eye_ell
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
                l = jnp.linalg.cholesky(g)
                d = jnp.real(jnp.diagonal(l, axis1=-2, axis2=-1))
                if mode == "pass2":
                    defect = jnp.max(jnp.abs(g - eye_ell), axis=(-2, -1))
                    ok = jnp.all(jnp.isfinite(l), axis=(-2, -1)) & (jnp.min(d, axis=-1) > 0.5) & (defect < 1e-2)
                else:
                    d_max = jnp.max(d, axis=-1)
                    d_min = jnp.min(d, axis=-1)
                    ok = jnp.all(jnp.isfinite(l), axis=(-2, -1)) & (d_max > 0.0) & (d_min > tol1 * d_max)
            eye_b = jnp.broadcast_to(eye_ell, g.shape)
            l_safe = jnp.where(ok[:, None, None], l, eye_b)
            # L^H @ X = I -> X = L^{-H}, so (Y @ X)^H (Y @ X) = L^{-1} L L^H L^{-H} = I.
            # Route through tri_solve_local for ROCm >2^31-byte trsm span safety.
            x = _dla.tri_solve_local(
                l_safe, eye_b, transpose=True, conjugate=bool(jnp.iscomplexobj(g)),
            )
            ok = ok & jnp.all(jnp.isfinite(x), axis=(-2, -1))
            x = jnp.where(ok[:, None, None], x, eye_b)
            if px * py == 1:
                return x, ok
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            x_b = jax.lax.psum(jnp.where(is_r0, x, jnp.zeros_like(x)), ("x", "y"))  # exact-reduce: rank-(0,0) chol broadcast
            ok_b = jax.lax.psum(
                jnp.where(is_r0, ok.astype(jnp.int32), jnp.zeros(ok.shape, dtype=jnp.int32)),
                ("x", "y"),
            ).astype(jnp.bool_)  # exact-reduce: rank-(0,0) chol ok broadcast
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
        s_b = jax.lax.pmax(jnp.max(jnp.abs(y_loc), axis=(-2, -1)), ("x", "y"))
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
            w, v = _dla.checked_local_eigh(g)
            if px * py == 1:
                return w, v
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            w_b = jax.lax.psum(jnp.where(is_r0, w, jnp.zeros_like(w)), ("x", "y"))  # exact-reduce: rank-(0,0) eigh broadcast
            v_b = jax.lax.psum(jnp.where(is_r0, v, jnp.zeros_like(v)), ("x", "y"))  # exact-reduce: rank-(0,0) eigh broadcast
            return w_b, v_b

        _eigh_r0_bcast = shard_map(
            _solve_eigh_r0, mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False
        )

        def _apply_eigh_ortho(cur, gram):
            lam, u = _eigh_r0_bcast(gram)
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            keep = lam > (ell * eps) * scale
            inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
            t_rep = u * inv_rt[:, None, :]
            return mm(cur, _tile_small_fn(t_rep))

        def _ortho_eigh_fallback(cur_y):
            # Pass 0 reuses g1 (saves 1 SUMMA GEMM); pass 1 polishes orthogonality to O(eps).
            cur1 = _apply_eigh_ortho(cur_y, g1)
            return _apply_eigh_ortho(cur1, _gram_rep(cur1))

        # Fall back on original prescaled unshifted y_work so null-mode noise is never amplified.
        q_out = jax.lax.cond(fast_ok, lambda _: q_cand, lambda _: _ortho_eigh_fallback(y_work), None)
    else:
        q_out = q_cand

    if return_ok:
        return q_out, fast_ok
    return q_out
