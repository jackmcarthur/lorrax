"""Measured gates and diagnostics of a constructed tangential model.

Moment identities, the zero-Ritz policy, passivity and reciprocity. The receipt
rows these feed are listed in docs/architecture/tangential_model.md section 9.
"""

from __future__ import annotations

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


def signed_tangential_passivity(signed, inverse_coulomb_sqrt, *, eta_ry, matmul, eigh, gates):
    """Hermitian-part passivity of the signed particle-hole model at z = i eta.

    -Wc_r(i eta) = sum_j c_j c_j^H/(1 - i eta mu_j); its Hermitian part sums
    both signs of real frequency and lies in [0, I] after V whitening for a
    stable response. The anti-Hermitian part is the odd channel: reported.
    """
    c, mu, retained = signed
    whitened = matmul(inverse_coulomb_sqrt, c)
    weight = jnp.where(retained, 1 / (1 - 1j * eta_ry * mu), 0)
    response = matmul(whitened * weight[:, None, :], whitened, transb="C")
    return _passivity_response_checks(response, eigh=eigh, gates=gates)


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


def tangential_passivity(model, inverse_coulomb_sqrt, *, eta_ry, matmul, eigh, gates):
    """Test raw latent-model passivity on the authenticated Coulomb support.

    The authenticated inverse square root [b,n,n] and b [b,n,Kp] are
    face-tiled complex128. Lambda/active [b,Kp] are replicated. Returns
    device scalars; all ranks must evaluate them before the host refusal.
    """
    b, poles, active = model
    whitened = matmul(inverse_coulomb_sqrt, b)
    weight = jnp.where(active, 1 / (poles + eta_ry**2), 0)
    response = matmul(whitened * weight[:, None, :], whitened, transb="C")
    return _passivity_response_checks(response, eigh=eigh, gates=gates)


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
