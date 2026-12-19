"""Measured gates and diagnostics of a constructed tangential model.

Moment identities, the zero-Ritz policy, passivity and reciprocity. The receipt
rows these feed are listed in docs/architecture/tangential_model.md section 9.
"""

from __future__ import annotations

from functools import lru_cache
import jax.numpy as jnp
import numpy as np
from distrib_la import hermitian_part


def ordered_moment_identity(signed, infinity, *, matmul):
    """Projected z-moments of the signed model against the bank's M0..M3.

    m_n(model) = sum_j c_j c_j^H mu_j^-(n+1) on the ORIGINAL Q_inf, relative
    Frobenius defect of each order against its own |Q^H 2M_n Q|. With k0, k1
    in the full Galerkin span it matches n = 0..3 exactly; after the keep and
    retention cuts only to projection accuracy (diagnostic, like the TRS
    full_m1/full_m3 rows). ``infinity`` is the five-panel tuple; returns {m0..m3: [b]}.
    """
    c, mu, retained = signed
    qi, *moments = infinity
    a = matmul(qi, c, transa="C")
    inverse = jnp.where(retained, 1 / jnp.where(retained, mu, 1), 0)
    rows = {}
    for n, m in enumerate(moments):
        exact = 2 * matmul(qi, m, transa="C")
        value = matmul(a * (inverse ** (n + 1))[:, None, :], a, transb="C")
        scale = jnp.linalg.norm(exact, axis=(-2, -1))
        rows[f"m{n}"] = jnp.linalg.norm(value - exact, axis=(-2, -1)) / jnp.where(scale > 0, scale, 1)
    return rows


#: Number of reorthogonalized Lanczos iterations for matrix-free spectral-norm
#: passivity certification of ``V^{-1/2} (-W^c(i*eta)) V^{-1/2} = A A^H``.
#: 24 steps with full DGKS reorthogonalization resolves the largest eigenvalue
#: to machine precision on isolated modes in <10 ms and <2 MB/rank with zero
#: ``n x n`` materialization or eigensolve.
PASSIVITY_LANCZOS_STEPS = 24


def _lanczos_start_vector(n_loc: int, row_offset, b: int):
    """Deterministic irrep-free complex unit-amplitude seed on global row indices.

    Identical across processor meshes ``Px x Py`` and between face and local
    layouts, with non-zero projection onto every symmetry sector (avoiding
    constant-vector orthogonality to odd-parity irreps at TRIM q).
    """
    idx = row_offset + jnp.arange(n_loc, dtype=jnp.float64)
    p1 = (idx + 1.0) * 1.6180339887498949
    p2 = (idx + 1.0) * 2.4142135623730951
    vec = jnp.cos(p1 * p1 + p2) + 1j * jnp.sin(p2 * p2 - p1)
    return jnp.broadcast_to(vec[None, :], (b, n_loc))


def _lanczos_tridiag_max_eig(
    apply_op, inner, inner_mat, v0, *, n_total: int, steps: int, row_ok=None,
):
    """Matrix-free PSD spectral norm via ``k``-step DGKS-reorthogonalized Lanczos.

    Works identically for rank-local arrays and 2D face-sharded arrays inside
    ``shard_map``. Invariant-subspace breakdown (``beta <= 1e-14 * scale``,
    including zero or rank-deficient operators) pads trailing tridiagonal rows
    with zeros, which leaves ``max(eigvalsh(T))`` exact for any PSD operator.
    Each batch row evolves independently; ``row_ok`` masks invalid/non-finite
    rows on the tiny ``(b, k, k)`` tridiagonal right before ``eigvalsh`` so
    callers never clone full operator matrices to sanitize NaNs.
    """
    import jax

    b, n_loc = int(v0.shape[0]), int(v0.shape[1])
    k = min(int(steps), max(1, int(n_total)))
    v0_norm = jnp.sqrt(jnp.maximum(jnp.real(inner(v0, v0)), 0.0))
    v_init = v0 / jnp.where(v0_norm > 0.0, v0_norm, 1.0)[:, None]
    zeros_v = jnp.zeros_like(v_init)
    q_buf = jnp.zeros((b, n_loc, k), dtype=v_init.dtype)
    alpha = jnp.zeros((b, k), dtype=jnp.float64)
    beta = jnp.zeros((b, k), dtype=jnp.float64)

    def body(j, state):
        v_prev, v, b_prev, q_arr, a_arr, b_arr = state
        q_arr = q_arr.at[:, :, j].set(v)
        w = apply_op(v)
        a_j = jnp.real(inner(v, w))
        w = w - a_j[:, None] * v - b_prev[:, None] * v_prev
        # Two-pass DGKS reorthogonalization against columns 0..j (j+1.. are 0).
        for _ in range(2):
            proj = inner_mat(q_arr, w)
            w = w - jnp.einsum("bik,bk->bi", q_arr, proj)
        b_j = jnp.sqrt(jnp.maximum(jnp.real(inner(w, w)), 0.0))
        scale = jnp.maximum(1.0, jnp.abs(a_j))
        alive = b_j > (1.0e-14 * scale)
        safe_b = jnp.where(alive, b_j, 1.0)
        v_next = jnp.where(alive[:, None], w / safe_b[:, None], 0.0)
        b_out = jnp.where(alive, b_j, 0.0)
        a_arr = a_arr.at[:, j].set(a_j)
        b_arr = b_arr.at[:, j].set(b_out)
        return (v, v_next, b_out, q_arr, a_arr, b_arr)

    _, _, _, _, alpha, beta = jax.lax.fori_loop(
        0, k, body, (zeros_v, v_init, jnp.zeros((b,), dtype=jnp.float64), q_buf, alpha, beta),
    )
    ab_finite = jnp.all(jnp.isfinite(alpha), axis=-1) & jnp.all(jnp.isfinite(beta), axis=-1)
    safe_row = ab_finite if row_ok is None else (row_ok & ab_finite)
    alpha = jnp.where(safe_row[:, None], alpha, 0.0)
    beta = jnp.where(safe_row[:, None], beta, 0.0)
    idx_d = jnp.arange(k)
    tridiag = jnp.zeros((b, k, k), dtype=jnp.float64)
    tridiag = tridiag.at[:, idx_d, idx_d].set(alpha)
    if k > 1:
        idx_o = jnp.arange(k - 1)
        tridiag = tridiag.at[:, idx_o, idx_o + 1].set(beta[:, :-1])
        tridiag = tridiag.at[:, idx_o + 1, idx_o].set(beta[:, :-1])
    lam_max = jnp.max(jnp.linalg.eigvalsh(tridiag), axis=-1)
    return jnp.where(safe_row, lam_max, jnp.nan)


@lru_cache(maxsize=None)
def _face_lanczos_passivity_kernel(xy_mesh, steps: int):
    """Cached JIT-wrapped 2D ``shard_map`` for matrix-free Lanczos passivity."""
    import jax
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    from common.collectives import to_transpose_partner

    p = int(xy_mesh.shape["x"])
    if int(xy_mesh.shape["y"]) != p:
        raise ValueError(
            f"tangential passivity: mesh {dict(xy_mesh.shape)} is not square")
    in_specs = (P(None, "x", "y"), P(None, "x", "y"), P(), P())
    out_specs = (P(), P())
    rep = NamedSharding(xy_mesh, P())

    def _local(h_loc, f_loc, w_full, pos_ok):
        b = int(h_loc.shape[0])
        n_x = int(h_loc.shape[-2])
        n_total = n_x * p
        k_y = int(f_loc.shape[-1])
        iy = jax.lax.axis_index("y")
        w_loc = jax.lax.dynamic_slice_in_dim(w_full, iy * k_y, k_y, axis=-1)
        row_fin_local = (
            jnp.all(jnp.isfinite(h_loc), axis=(-2, -1))
            & jnp.all(jnp.isfinite(f_loc), axis=(-2, -1))
            & jnp.all(jnp.isfinite(w_loc), axis=-1)
        ).astype(jnp.int32)
        inputs_ok = jax.lax.pmin(row_fin_local, ("x", "y")).astype(jnp.bool_) & pos_ok
        w_safe = jnp.where(jnp.isfinite(w_loc) & (w_loc >= 0.0), w_loc, 0.0)

        # Run directly on h_loc/f_loc (zero full-matrix clones on HBM); batch axis b
        # is never coupled across rows and inputs_ok masks (alpha, beta) before eigvalsh.
        def apply_op(v_x):
            y1_y = ordered_psum(jnp.einsum("bij,bi->bj", jnp.conj(h_loc), v_x), "x")
            y1_x = to_transpose_partner(y1_y, p)
            u_y = ordered_psum(jnp.einsum("bik,bi->bk", jnp.conj(f_loc), y1_x), "x") * w_safe
            y2_x = ordered_psum(jnp.einsum("bik,bk->bi", f_loc, u_y), "y")
            y2_y = to_transpose_partner(y2_x, p)
            return ordered_psum(jnp.einsum("bij,bj->bi", h_loc, y2_y), "y")

        def inner(a_x, b_x):
            return ordered_psum(jnp.sum(jnp.conj(a_x) * b_x, axis=-1), "x")

        def inner_mat(q_x, w_x):
            return ordered_psum(jnp.einsum("bik,bi->bk", jnp.conj(q_x), w_x), "x")

        ix = jax.lax.axis_index("x")
        v0 = _lanczos_start_vector(n_x, ix.astype(jnp.float64) * float(n_x), b)
        lam_max = _lanczos_tridiag_max_eig(
            apply_op, inner, inner_mat, v0, n_total=n_total, steps=steps, row_ok=inputs_ok,
        )
        return lam_max, inputs_ok

    mapped = shard_map(
        _local, mesh=xy_mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    )
    return jax.jit(mapped, out_shardings=(rep, rep))


def _matrix_free_psd_passivity(factor, weight, all_positive, inverse_coulomb_sqrt, *,
                               gates, mesh=None, steps: int = PASSIVITY_LANCZOS_STEPS):
    """Certify ``0 <= H F diag(weight) F^H H^H <= I`` without forming any ``n x n`` matrix.

    When ``all_positive`` holds (``weight >= 0`` on every active column) and all
    inputs are finite, ``R = (H F diag(sqrt(w)))(H F diag(sqrt(w)))^H`` is exact
    Hermitian PSD (``lambda_min >= 0``, anti-Hermitian part 0) and its spectral
    norm ``lambda_max = ||R||_2`` is evaluated via ``steps`` matrix-free Lanczos
    iterations on ``v -> H (F (w * (F^H (H^H v))))``.
    """
    from common.collectives import xy_tile_mesh

    xy_mesh = mesh if mesh is not None else xy_tile_mesh(inverse_coulomb_sqrt)
    b = int(inverse_coulomb_sqrt.shape[0])
    n_total = int(inverse_coulomb_sqrt.shape[-2])
    if xy_mesh is not None:
        maximum, inputs_ok = _face_lanczos_passivity_kernel(xy_mesh, int(steps))(
            inverse_coulomb_sqrt, factor, weight, all_positive,
        )
    else:
        inputs_ok = (
            jnp.all(jnp.isfinite(inverse_coulomb_sqrt), axis=(-2, -1))
            & jnp.all(jnp.isfinite(factor), axis=(-2, -1))
            & jnp.all(jnp.isfinite(weight), axis=-1)
            & all_positive
        )
        w_safe = jnp.where(jnp.isfinite(weight) & (weight >= 0.0), weight, 0.0)

        def apply_op(v):
            y1 = jnp.einsum("bij,bi->bj", jnp.conj(inverse_coulomb_sqrt), v)
            u = jnp.einsum("bik,bi->bk", jnp.conj(factor), y1) * w_safe
            y2 = jnp.einsum("bik,bk->bi", factor, u)
            return jnp.einsum("bij,bj->bi", inverse_coulomb_sqrt, y2)

        def inner(a_v, b_v):
            return jnp.sum(jnp.conj(a_v) * b_v, axis=-1)

        def inner_mat(q_v, w_v):
            return jnp.einsum("bik,bi->bk", jnp.conj(q_v), w_v)

        v0 = _lanczos_start_vector(n_total, 0.0, b)
        maximum = _lanczos_tridiag_max_eig(
            apply_op, inner, inner_mat, v0, n_total=n_total, steps=steps, row_ok=inputs_ok,
        )

    minimum = jnp.where(inputs_ok, 0.0, jnp.nan)
    maximum = jnp.where(inputs_ok, maximum, jnp.nan)
    anti = jnp.where(inputs_ok, 0.0, jnp.nan)
    thresh = gates["passivity"]["threshold"]
    limit = thresh.get("antihermitian_relative_max")
    passed = (
        inputs_ok
        & (minimum >= thresh["eigenvalue_min"])
        & (maximum <= thresh["eigenvalue_max"])
        & (True if limit is None else anti <= limit)
        & jnp.isfinite(maximum)
    )
    return {
        "passivity": passed,
        "passivity_min": minimum,
        "passivity_max": maximum,
        "passivity_antihermitian_relative": anti,
    }


def signed_tangential_passivity(signed, inverse_coulomb_sqrt, *, eta_ry, matmul=None, eigh=None,
                                gates, mesh=None, lanczos_steps: int = PASSIVITY_LANCZOS_STEPS):
    """Hermitian-part passivity of the signed particle-hole model at z = i eta.

    -Wc_r(i eta) = sum_j c_j c_j^H/(1 - i eta mu_j); its Hermitian part is
    ``H c diag(1 / (1 + eta^2 mu_j^2)) c^H H^H >= 0`` after V whitening, so
    passivity is certified matrix-free via Lanczos spectral norm on the PSD
    Hermitian part (zero ``n x n`` materialization or eigensolve). Falls back
    to dense ``_passivity_response_checks`` only if a caller explicitly gates
    ``antihermitian_relative_max``.
    """
    c, mu, retained = signed
    if gates["passivity"]["threshold"].get("antihermitian_relative_max") is not None:
        whitened = matmul(inverse_coulomb_sqrt, c)
        weight = jnp.where(retained, 1 / (1 - 1j * eta_ry * mu), 0)
        response = matmul(whitened * weight[:, None, :], whitened, transb="C")
        return _passivity_response_checks(response, eigh=eigh, gates=gates)
    denom = 1.0 + (eta_ry * mu) ** 2
    weight = jnp.where(retained, 1.0 / jnp.where(retained, denom, 1.0), 0.0)
    all_pos = jnp.all(jnp.where(retained, jnp.isfinite(mu) & (denom > 0.0), True), axis=-1) & jnp.isfinite(eta_ry)
    return _matrix_free_psd_passivity(
        c, weight, all_pos, inverse_coulomb_sqrt,
        gates=gates, mesh=mesh, steps=lanczos_steps,
    )


def retained_moment_identity(pencil, coefficients, model, infinity_selector, *, matmul):
    """Check the two moment blocks on projected latent infinity states.

    Let E select infinity columns of X, G=X.H X, H=X.H T X, and Y be
    the active Ritz coefficient map after both Gram and zero-policy cuts.
    A=Y.H G E and B=Y A represent P_ret X_inf = X B. The independent
    original-pencil targets are B.H G B / 2 and B.H H B / 2; the model
    values are A.H A / 2 and A.H Lambda A / 2. These compare the same
    retained latent states, not the discarded original infinity components.

    ``pencil=(G,H,O)`` has face tiles [b,R,R]/[b,n,R]; coefficients is
    [b,R,Kp], model=(b,Lambda,active), and ``infinity_selector`` is either an
    integer trailing-column count ``r_inf`` (selecting ``G[..., -r_inf:]``
    directly without a selector GEMM) or an explicit matrix E [b,R,r_inf].
    All arrays are complex128 face tiles except replicated real Lambda and
    boolean active. Returns relative Frobenius defects, one per q and moment.
    """
    g, h, _ = pencil
    _, poles, active = model
    y = coefficients * active[:, None, :]
    g_inf = (g[..., -int(infinity_selector):]
             if isinstance(infinity_selector, (int, np.integer))
             else matmul(g, infinity_selector))
    a = matmul(y, g_inf, transa="C")
    projected = matmul(y, a)
    rows = {}
    for name, operator, weight in (("M1", g, jnp.ones_like(poles)), ("M3", h, poles)):
        exact = matmul(projected, matmul(operator, projected), transa="C") / 2
        reconstructed = matmul(a, a * weight[:, :, None], transa="C") / 2
        norm = jnp.linalg.norm(exact, axis=(-2, -1))
        defect = jnp.linalg.norm(reconstructed - exact, axis=(-2, -1))
        rows[name] = jnp.where(norm > 0, defect / jnp.where(norm > 0, norm, 1),
                               jnp.where(defect == 0, 0, jnp.inf))
    return rows


def apply_tangential_zero_policy(model, *, gates):
    """Drop low Ritz values only within the resolved factor-weight budget.

    ``model=(b,poles2,active)`` has shapes [b,n,Kp], [b,Kp], [b,Kp].
    The weight is sum_j ||b_j||**2 (Ry**3), excluding carrier sentinels.
    A failed predicate must refuse before export; no pole is clipped.
    """
    b, poles, active = model
    drop = active & (poles <= gates["zero_ritz_policy"]["threshold"]["lambda_cutoff_ry2"])
    keep = active & ~drop
    weights = jnp.sum(jnp.abs(b) ** 2, axis=-2)
    total = jnp.sum(jnp.where(active, weights, 0), axis=-1)
    lost = jnp.sum(jnp.where(drop, weights, 0), axis=-1)
    fraction = lost / jnp.where(total > 0, total, 1)
    count = jnp.sum(keep, axis=-1, dtype=jnp.int64)
    finite = jnp.all(jnp.isfinite(b), axis=(-2, -1)) & jnp.all(jnp.isfinite(poles), axis=-1)
    admitted = (finite & (total > 0) & (count > 0)
                & (fraction <= gates["zero_ritz_policy"]["threshold"]["max_dropped_weight_fraction"]))
    return (jnp.where(keep[:, None, :], b, 0), jnp.where(keep, poles, 1), keep), {
        "zero_policy": admitted,
        "dropped_factor_weight_fraction": fraction,
        "dropped_count": jnp.sum(drop, axis=-1, dtype=jnp.int64),
        "factor_weight": total,
        "retained_rank": count,
    }


def sort_tangential_columns(model, *, matrix_sharding=None):
    """Sort joint active b/Lambda columns, retaining ties and safe padding.

    Returns the same three model arrays and the [b,Kp] permutation. Active
    entries form a prefix, inactive b is exactly zero, inactive Lambda is
    1 Ry**2. Stable sorting preserves equal-pole order. The factor is taken
    along its column axis where it lives: the round program sorts each
    parent on its own rank.
    """
    b, poles, active = model
    order = jnp.argsort(jnp.where(active, poles, jnp.inf), axis=-1, stable=True)
    from gw.tangential_pencil import _matrix_take_columns
    b = _matrix_take_columns(b, order, matrix_sharding)
    poles = jnp.take_along_axis(poles, order, axis=-1)
    active = jnp.take_along_axis(active, order, axis=-1)
    return (jnp.where(active[:, None, :], b, 0), jnp.where(active, poles, 1), active), order


def tangential_treatment_mask(poles, active, *, ceiling_ry):
    """Return the complete-column mask for a numerical frequency ceiling.

    The input model already has an ascending active prefix. The ceiling is a
    treatment policy, not a spectral bound; diagnostics therefore report only
    counts and extrema and assign no accuracy to the dropped contribution.
    Cross-sector callers must call this once for their common pole census and
    apply the returned mask to both endpoint factors.
    """
    ceiling_ry = float(ceiling_ry)
    if not np.isfinite(ceiling_ry) or ceiling_ry <= 0.0:
        raise ValueError("tangential treatment ceiling must be positive")
    keep = active & (poles <= ceiling_ry ** 2)
    omega = jnp.sqrt(jnp.where(active, poles, 0))
    retained_omega = jnp.sqrt(jnp.where(keep, poles, 0))
    return keep, {
        "active_prefix": ~jnp.any((~keep[:, :-1]) & keep[:, 1:], axis=-1),
        "retained_nonempty": jnp.any(keep, axis=-1),
        "dropped_count": jnp.sum(active & ~keep, axis=-1, dtype=jnp.int64),
        "original_count": jnp.sum(active, axis=-1, dtype=jnp.int64),
        "original_omega_max_ry": jnp.max(omega, axis=-1),
        "retained_omega_max_ry": jnp.max(retained_omega, axis=-1),
    }


def tangential_passivity(model, inverse_coulomb_sqrt, *, eta_ry, matmul=None, eigh=None,
                         gates, mesh=None, lanczos_steps: int = PASSIVITY_LANCZOS_STEPS):
    """Test raw latent-model passivity on the authenticated Coulomb support.

    The authenticated inverse square root [b,n,n] and b [b,n,Kp] are
    face-tiled or local complex128; Lambda/active [b,Kp] are replicated.
    Since ``R = H b diag(1/(Lambda + eta^2)) b^H H^H = A A^H >= 0`` is exact
    Hermitian PSD whenever active ``Lambda + eta^2 > 0``, passivity is
    certified matrix-free via Lanczos spectral norm (zero ``n x n``
    materialization or eigensolve).
    """
    b, poles, active = model
    denom = poles + eta_ry ** 2
    all_pos = jnp.all(jnp.where(active, jnp.isfinite(poles) & (denom > 0.0), True), axis=-1) & jnp.isfinite(eta_ry)
    weight = jnp.where(active, 1.0 / jnp.where(active & (denom > 0.0), denom, 1.0), 0.0)
    return _matrix_free_psd_passivity(
        b, weight, all_pos, inverse_coulomb_sqrt,
        gates=gates, mesh=mesh, steps=lanczos_steps,
    )


#: The passivity eigh's check cut (check what you use, distrib_la._result_check.used_probes):
#: the verdict reads eigenvalues only (min and max), and those are backward-stable even where
#: a clustered set of vectors loses orthogonality, as cuSOLVERMp's do in the near-zero
#: cluster of a rank-deficient whitened response. Its columns above the cut are checked (the
#: solve is not garbage); the cluster's vectors, never read, cannot refuse the gate, and
#: its eigenvalues still decide lambda_min.
PASSIVITY_CHECK_CUT = 1e-8


def _passivity_response_checks(response, *, eigh, gates):
    """Common 0 <= whitened response <= I and Hermiticity gate."""
    herm = hermitian_part(response)
    norm = jnp.linalg.norm(herm, axis=(-2, -1))
    # ||A - A^H|| / (2 ||Herm A||) read as ||A - Herm A|| / ||Herm A||: elementwise on the
    # face. ``response - _adjoint(response)`` lowered to two whole-matrix all-gathers per
    # rank under GSPMD (2.4 n^2 c128 per rank whatever P, measured at the passivity check).
    anti = jnp.linalg.norm(response - herm, axis=(-2, -1))
    anti = anti / jnp.where(norm > 0, norm, 1)
    values, _ = eigh(herm, cut=PASSIVITY_CHECK_CUT)
    minimum, maximum = values[:, 0], values[:, -1]
    limit = gates["passivity"]["threshold"].get("antihermitian_relative_max")
    passed = ((minimum >= gates["passivity"]["threshold"]["eigenvalue_min"])
              & (maximum <= gates["passivity"]["threshold"]["eigenvalue_max"])
              & (True if limit is None else anti <= limit)
              & jnp.all(jnp.isfinite(values), axis=-1) & jnp.isfinite(anti))
    return {"passivity": passed, "passivity_min": minimum,
            "passivity_max": maximum, "passivity_antihermitian_relative": anti}


def passivity_refusal(passive, slot, q, *, gates, eta_ev, ordered, gate_hash):
    """The ``GATE tangential_passivity`` refusal text for one failed q, with its numbers.

    ``passive`` is :func:`_passivity_response_checks`' dict of ``[b]`` arrays
    (any array type the host can read); ``slot`` indexes the failed parent.
    The text names the measured minimum and maximum eigenvalue of the
    Hermitian part of the V-whitened ``-Wc(i eta)``, its relative
    anti-Hermitian norm, which bound failed, and the receipt (gate row and
    its thresholds, the recipe's gate-table hash, eta, the route), so a
    refusal settles from the log whether the lower or the upper bound broke.
    The tolerance itself is unchanged.
    """
    row = gates["passivity"]
    threshold = dict(row["threshold"])
    lo = float(np.asarray(passive["passivity_min"])[slot])
    hi = float(np.asarray(passive["passivity_max"])[slot])
    anti = float(np.asarray(passive["passivity_antihermitian_relative"])[slot])
    broken = []
    if not np.isfinite(lo) or lo < threshold["eigenvalue_min"]:
        broken.append(f"lambda_min {lo:.6e} < {threshold['eigenvalue_min']:.1e}")
    if not np.isfinite(hi) or hi > threshold["eigenvalue_max"]:
        broken.append(f"lambda_max - 1 = {hi - 1.0:.6e} > "
                      f"{threshold['eigenvalue_max'] - 1.0:.1e}")
    limit = threshold.get("antihermitian_relative_max")
    if not np.isfinite(anti) or (limit is not None and anti > limit):
        broken.append(f"anti-Hermitian {anti:.6e} > {limit}")
    return (
        "GATE tangential_passivity: the fitted pole model of the charge W is "
        f"not passive at q={q}.\n"
        f"  got:  lambda_min = {lo:.10e}, lambda_max = {hi:.10e} "
        f"(lambda_max - 1 = {hi - 1.0:.3e}), anti-Hermitian relative = "
        f"{anti:.3e}; broken: {'; '.join(broken) or 'non-finite spectrum'}\n"
        "  want: 0 <= V-whitened -W(i eta) <= I: lambda_min >= "
        f"{threshold['eigenvalue_min']:g}, lambda_max <= "
        f"{threshold['eigenvalue_max']!r}"
        + ("" if limit is None else f", anti-Hermitian <= {limit:g}") + "\n"
        f"  receipt: gate {row.get('name', 'passivity')} version "
        f"{row.get('version', '?')}, gate_hash {gate_hash}, eta = {eta_ev:g} eV, "
        f"{'ordered (signed particle-hole)' if ordered else 'raw latent'} model\n"
        "  why:  passive screening")


def transpose_defect(value, *, mesh=None):
    """Relative Frobenius norm of the transpose defect of each response face.

    When ``value`` is 2D-sharded across ``('x', 'y')`` (``mesh`` passed or
    read from ``value``), the transpose runs via ``to_transpose_partner``
    inside ``shard_map`` so GSPMD never replicates the full matrix.
    """
    from common.collectives import xy_tile_mesh
    xy_mesh = mesh if mesh is not None else xy_tile_mesh(value)
    if xy_mesh is not None:
        from jax import shard_map
        from jax.sharding import PartitionSpec as P
        from lxkit import ordered_psum
        from common.collectives import to_transpose_partner
        p = int(xy_mesh.shape["x"])
        if int(xy_mesh.shape["y"]) != p:
            raise ValueError(
                f"transpose_defect: mesh {dict(xy_mesh.shape)} is not square")
        spec = P(*((None,) * (value.ndim - 2)), "x", "y")
        out_spec = P(*((None,) * (value.ndim - 2)))

        def _local(t):
            diff = t - to_transpose_partner(jnp.swapaxes(t, -1, -2), p)
            sums = jnp.stack((
                jnp.sum(jnp.real(diff * jnp.conj(diff)), axis=(-2, -1)),
                jnp.sum(jnp.real(t * jnp.conj(t)), axis=(-2, -1)),
            ))
            num2, den2 = ordered_psum(sums, ("x", "y"))
            return jnp.sqrt(num2) / jnp.maximum(
                jnp.sqrt(den2), jnp.finfo(jnp.float64).tiny)
        return shard_map(_local, mesh=xy_mesh, in_specs=spec,
                         out_specs=out_spec, check_vma=False)(value)
    return jnp.linalg.norm(value - jnp.swapaxes(value, -1, -2), axis=(-2, -1)) / jnp.maximum(
        jnp.linalg.norm(value, axis=(-2, -1)), jnp.finfo(jnp.float64).tiny)


def tangential_reciprocity(value, reference, *, gates, mesh=None):
    """Check W(s).T=W(s) where held input data have this extra symmetry.

    ``value`` and ``reference`` are matching [...,n,n] complex128 response
    faces (W in Ry or dW/ds in inverse Ry). Leading axes label parents and
    samples. Returns scalar arrays on those axes; no matrix is retained.
    For a real-residue Stieltjes response, transpose symmetry off the real
    s axis is equivalent to entrywise realness on the negative s axis.
    Scalar TRS alone does not impose this symmetry at a generic fixed q.
    This is a sampled model gate, not a certificate at every frequency.
    When ``value`` is 2D-sharded across ``('x', 'y')`` (``mesh`` passed or
    read from ``value``), the transpose runs via ``to_transpose_partner``
    inside ``shard_map`` so GSPMD never replicates the full matrix.
    """
    return reciprocity_from_defects(
        transpose_defect(value, mesh=mesh),
        transpose_defect(reference, mesh=mesh),
        gates=gates)


def reciprocity_from_defects(measured, exact, *, gates, xp=jnp):
    """Apply the same held-reference eligibility and model tolerance to measured defects."""
    threshold = gates["model_reciprocity"]["threshold"]
    applicable = exact <= threshold["reference_relative_max"]
    passed = (xp.isfinite(exact) & xp.isfinite(measured)
              & (~applicable | (measured <= threshold["model_relative_max"])))
    return {"passed": passed, "applicable": applicable,
            "reference_relative": exact, "model_relative": measured}
