"""gw/sigma_high_band.py — the GN-PPM Σ_c tail over the excluded (high) empty bands.

The retained-band Σ_c (``ppm_sigma.compute_sigma_c_ppm_omega_grid``) sums the
intermediate bands it holds; this module adds the bands it does not hold,
without forming them.  Campaign theory: ``THEORY_ADDENDUM.md`` §2
(sternheimer_gw_20261211); executor convention pinned by
``tests/unit/test_unit_sigma_high_band.py::test_remove_k_bands_parity``.

Equations (Ry; one QP state a at k, diagonal; q over the full BZ; the
intermediate state h runs over the excluded set H at k − q, all empty)::

    (X1)  Σ^H_a(E) = (1/N_k) Σ_q Σ_{h∈H} Σ_{βγ} c*_{ah,β} [ R⁺_{q,βγ} / (E − ε_h − Ω_{q,βγ} + iη)
                                                          + ½ W^inv_{q,βγ} ] c_{ah,γ}

    (X2)  c_{ah} = M⁻¹ ⟨g | ρ_ah⟩,   ρ_ah(r) = ψ_ak(r) ψ*_{h,k−q}(r)
          T1 (``zeta``):      g = v ζ_q,  M = V_q = Z†vZ:   c = V⁻¹ Z† v ρ̃      (Coulomb-metric fit)
          T2 (``planewave``): g = δ_G,    M = 1:            c = ρ̃(G)

    (X3)  c_{ah,β} = ⟨u_h | s_{aβ}⟩,   s_{aβ} = Q_{k−q} [ e^{iG₀·r} u_ak(r) conj(ẑ_β(r)) ]
          ẑ = v Z V⁻¹ (T1 dual basis; T2: ẑ_G = e^{iG·r}); k − q = k' + G₀, k' on the grid

    (X4)  1/(E + iη − ε − Ω) = −Σ_j α_j e^{−τ_j(ε − E₀)} e^{−τ_j(Ω + E₀ − E − iη)}
          (minimax Laplace rule for 1/x on x = ε + Ω − E ∈ [x_min, x_max], x_min > 0)

    (X5)  Γ^j_a = S_a† Q e^{−τ_j(H − E₀)} Q S_a,     A_{a,j} = Σ_q Σ_{βγ} R⁺_{βγ} e^{−τ_j Ω_{βγ}} Γ^j_{a,βγ}
          C_a   = ½ Σ_q Σ_{βγ} W^inv_{βγ} (S_a† Q S_a)_{βγ}

    (X6)  Σ^H_a(E) = (1/N_k) [ −Σ_j α_j e^{τ_j(E + iη − E₀)} A_{a,j}  +  C_a ]

(X1) is the executor's empty branch restricted to h ∈ H with the pair's
centroid samples ψ_a(r_μ)ψ*_h(r_μ) replaced by the fitted coefficients (X2);
for a pair in span(Z) the two agree (THEORY_ADDENDUM §2.2).  W^inv is the
``ppm_invalid_mode = static_limit`` term's masked W^c(0) (B §E7): its
Coulomb-hole half has a band tail too, and (X5) closes it with Q, no H.
The E dependence of (X6) is one scalar per node, so every evaluation energy
and the derivative dΣ/dE are free.

Scope (proof of concept, THEORY_ADDENDUM §0): one device, TRS decks (R⁺ = B),
diagonal Σ only, evaluation energies below the excluded spectrum.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common.log import get_logger

from .complement_green import (flat_box_index, gather_from_box, herm_pinv_power,
                               k_minus_q_tables, kgrid_convolution, node_coefficients,
                               scatter_to_box, tail_laplace_rule, umklapp_phase)

log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  (X1) explicit band sum — the reference every band-free number is gated on
# ═══════════════════════════════════════════════════════════════════════

def explicit_sigma_high(c_qhb, e_qh, model_q, E, *, eta, nk):
    """(X1) Σ^H_a(E) summed explicitly over the listed bands.

    Parameters
    ----------
    c_qhb : complex ``(n_q, n_h, N_b)`` — the pair coefficients c_{ah,β} of ONE
        state a, per q and listed band h at k − q (zero rows for padding).
    e_qh : float ``(n_q, n_h)`` Ry — ε_{h,k−q}, absolute.
    model_q : tuple ``(Omega, R, W_inv)`` each ``(n_q, N_b, N_b)`` — the GN pole
        frequency (Ry), the conduction residue R⁺ (= B on TRS decks; zero on
        dead/invalid modes) and the invalid-mode static W^c(0) (zero on valid
        modes), all in the coefficient basis.
    E : float or complex ``(n_E,)`` Ry — absolute evaluation energies.
    eta : float Ry — retarded broadening (``sigma_regularization_ev``).
    nk : int — N_k of the 1/N_k.

    Returns
    -------
    complex ``(n_E,)`` Ry.
    """
    Om, R, Wi = (np.asarray(x) for x in model_q)
    c = np.asarray(c_qhb)
    e = np.asarray(e_qh, dtype=np.float64)
    E = np.atleast_1d(np.asarray(E))
    out = np.zeros(E.shape, dtype=np.complex128)
    for q in range(c.shape[0]):
        cc = np.einsum("hb,hc->hbc", np.conj(c[q]), c[q])            # (n_h, N_b, N_b)
        out += 0.5 * np.einsum("bc,hbc->", Wi[q], cc)
        for iE, Ev in enumerate(E):
            den = Ev + 1j * eta - e[q][:, None, None] - Om[q][None]
            out[iE] += np.einsum("bc,hbc,hbc->", R[q], 1.0 / den, cc)
    return out / float(nk)


# ═══════════════════════════════════════════════════════════════════════
#  (X2)/(X3) coefficient basis, dual functions and pair sources on the FFT box
#
#  Box conventions and the box maps: ``gw.complement_green`` (shared with the
#  cubic screening backend).
# ═══════════════════════════════════════════════════════════════════════

def dual_basis(Z, v, *, metric="l2", rcond=1e-12):
    """(X2)/(X3) T1 dual coefficients ``Ẑ (D, N_b)``: the fit is ``c = Ẑ† ρ̃``.

    ``metric`` (THEORY_ADDENDUM §5 E2, E4):

    * ``"l2"`` (default) — ``Ẑ = Z (Z†Z)⁺``:  c = (Z†Z)⁻¹ Z† ρ̃.
    * ``"coulomb"`` — ``Ẑ = v Z V⁺``, V = Z†vZ:  c = V⁻¹ Z† v ρ̃.
    * ``"coulomb_orthonormal"`` — ``Ẑ = v Z V^{-1/2}``:  c̃ = V^{-1/2} Z† v ρ̃,
      the coefficients in the v-orthonormal basis Z V^{-1/2}; pair it with a
      model fitted in that basis (:func:`orthonormal_basis_model`).

    ``Z (D, N_b)`` ζ̃_q on the density sphere at q, ``v (D,)`` v(q+G) (Ry,
    1/Ω inside).  Inverses are eigen-pseudo-inverses with relative cutoff
    ``rcond`` (pad modes and a singular head direction drop out).
    Returns ``(Ẑ (D, N_b), V (N_b, N_b))`` — V = Z†vZ is returned for every
    metric (the orthonormal model needs it).
    """
    Z = jnp.asarray(Z)
    vZ = jnp.asarray(v)[:, None] * Z
    V = jnp.conj(Z).T @ vZ
    V = 0.5 * (V + jnp.conj(V).T)
    if metric == "l2":
        return Z @ herm_pinv_power(jnp.conj(Z).T @ Z, -1.0, rcond), V
    if metric == "coulomb":
        return vZ @ herm_pinv_power(V, -1.0, rcond), V
    if metric == "coulomb_orthonormal":
        return vZ @ herm_pinv_power(V, -0.5, rcond), V
    raise ValueError(f"dual_basis: metric must be l2 | coulomb | coulomb_orthonormal, got {metric!r}")


def orthonormal_basis_model(V, Wc0, Wcp, probe_omega, *, fallback_omega=2.0,
                            invalid_mode="static_limit", rcond=1e-12):
    """THEORY_ADDENDUM §5 E4: the GN fit redone in the v-orthonormal basis Z V^{-1/2}.

    W̃(z) = V^{-1/2} W^c_μν(z) V^{-1/2} at z = 0 and the probe, then the
    production elementwise fit (``minimax_screening.fit_gn_ppm_from_wc_pair``,
    real-part Ω² > 0 rule).  ``V, Wc0, Wcp (N, N)`` on the LOGICAL μ slots
    (no pad).  In a LORRAX run W^c(iω_p) is not retained after the μ fit; the
    caller then passes the μ model's own probe value (valid: W^c(0)Ω²/(Ω²+ω_p²),
    invalid static_limit: W^c(0)), i.e. the rotation of the μ model.
    Returns the model ``(Omega, R, W_inv)`` in the rotated basis, each ``(N, N)``.
    """
    from .minimax_screening import fit_gn_ppm_from_wc_pair
    Vm = herm_pinv_power(jnp.asarray(V), -0.5, rcond)
    rot = lambda W: (Vm @ jnp.asarray(W) @ Vm)[None]
    n = int(Vm.shape[0])
    fit = fit_gn_ppm_from_wc_pair(rot(Wc0), rot(Wcp), complex(probe_omega),
                                  fallback_omega=float(fallback_omega), n_mu_logical=n,
                                  print_fn=None)
    return gn_model_arrays(np.asarray(fit.omega_qmunu[0]), np.asarray(fit.B_qmunu[0]),
                           np.asarray(fit.valid_qmunu[0]), invalid_mode)


def pair_sources(phi_a, dual_box, phase, flat_idx, grid, mask=None):
    """(X3) ``s_{aβ}(G') = f̃[φ_a e^{iG₀·r} conj(ẑ_β)](G')`` on the target sphere.

    Parameters
    ----------
    phi_a : ``(n_a, ns, *grid)`` — QP orbitals at k on the box (cell parts).
    dual_box : ``(N_b, *grid)`` — the dual basis functions ẑ_β(r) at q.
    phase : ``(*grid)`` — ``e^{iG₀·r}`` for k − q = k' + G₀.
    flat_idx, mask : the orbital sphere at k' (``(nG,)``).

    Returns ``(n_a, N_b, ns, nG)``; ⟨u_h|s_{aβ}⟩ = c_{ah,β} for every u_h on
    that sphere (Parseval on the box), before any projection.
    """
    prod = (phi_a * phase)[:, None] * jnp.conj(dual_box)[None, :, None]
    return gather_from_box(prod, flat_idx, grid, mask)


def pair_density(phi_a, phi_h, phase, flat_idx, grid):
    """ρ̃_ah(G) = f̃[Σ_s φ_{a,s} φ*_{h,s} e^{iG₀·r}](G) on a density sphere.

    ``phi_a (n_a, ns, *grid)``, ``phi_h (n_h, ns, *grid)`` -> ``(n_a, n_h, nD)``.
    The reference route for (X2): it never forms a dual function.
    """
    prod = jnp.einsum("as...,hs...->ah...", phi_a, jnp.conj(phi_h)) * phase
    return gather_from_box(prod, flat_idx, grid)


# ═══════════════════════════════════════════════════════════════════════
#  (X4) the Laplace rule on the non-crossing tail interval
# ═══════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════
#  (X5) band-free node amplitudes for one (k, q)
# ═══════════════════════════════════════════════════════════════════════

def node_factors(model, tau, e0, e_ref):
    """E5 elementwise node factors ``F^j = R ∘ e^{−τ_j (Ω + e0 − e_ref)}``, ``(n_tau, N_b, N_b)``.

    ``e0`` is the Chebyshev coefficients' energy reference, ``e_ref`` the one
    :func:`evaluate_on_shell` is then called with (``e0=e_ref``); take
    ``e_ref = max E`` and ``e0 ≤ a`` so no factor exceeds 1.
    """
    Om, R, _ = model
    t = jnp.asarray(tau)[:, None, None]
    return jnp.asarray(R)[None] * jnp.exp(-t * (jnp.asarray(Om)[None] + (e0 - e_ref)))


def chebyshev_node_amplitudes(S, apply_H, a, b, coef, F, W_inv):
    """(X5) by streamed Chebyshev moments with doubling (THEORY_ADDENDUM §5 E5).

    μ_ℓ = S† T_ℓ(Ĥ) S,  Ĥ = (H − (a+b)/2)/((b−a)/2), on the Q-projected sources;
    μ_2ℓ = 2 V_ℓ†V_ℓ − μ_0,  μ_2ℓ+1 = 2 V_ℓ+1†V_ℓ − μ_1  (V_ℓ = T_ℓ(Ĥ) S), each
    contracted at once with the node factors:

        A_{a,j} = Σ_ℓ coef_{jℓ} Σ_{βγ} F^j_{βγ} μ_ℓ,aβγ,     C_a = ½ Σ_{βγ} W^inv_{βγ} μ_0,aβγ

    so Γ^j = Σ_ℓ coef_jℓ μ_ℓ = S† e^{−τ_j(H−e0)} S is never stored, and the cost is
    ⌊(p+1)/2⌋ applications of H per source (p the coefficient degree).  The
    moment stream is ``solvers.high_band_resolvent.chebyshev_moments`` (Gram).
    Memory: three source blocks plus ``n_tau N_b²`` per (k, a).

    Parameters
    ----------
    S : complex ``(nk, n_a, N_b, *vec)`` — sources, already Q-projected, one
        leading batch axis (independent targets k − q; ``nk = 1`` for one).
    apply_H : callable ``(nk, m, *vec) -> same`` — the (lifted) H per target, Ry.
    a, b : float ``(nk,)`` Ry — the excluded-spectrum enclosure per target.
    coef : float ``(n_tau, nk, p+1)`` — ``exp(−τ_j(λ − e0))`` Chebyshev rows on
        each target's ``[a, b]`` (``solvers.high_band_resolvent.
        exponential_chebyshev_coefficients``), zero-padded to a common p.
    F : ``(n_tau, N_b, N_b)`` — :func:`node_factors`.
    W_inv : ``(N_b, N_b)`` — invalid-mode static W^c(0) (E6; zero if none).

    Returns
    -------
    A : complex ``(nk, n_a, n_tau)``;  C : complex ``(nk, n_a)`` (½ included).
    """
    from solvers.high_band_resolvent import chebyshev_moments
    coef = jnp.asarray(coef, jnp.complex128)
    nk, n_a, n_b = S.shape[:3]
    vec = S.shape[3:]

    def apply_flat(X):
        return apply_H(X.reshape((nk, n_a * n_b) + vec)).reshape(X.shape)

    def contract(A, ell, mu):                    # μ_ℓ (nk, n_a, N_b, N_b) -> A (nk, n_a, n_tau)
        cl = lax.dynamic_index_in_dim(coef, ell, axis=2, keepdims=False)     # (n_tau, nk)
        return A + jnp.einsum("jk,jbc,kabc->kaj", cl, F, mu)

    def first(carry, ell, mu):
        A, C = carry
        if isinstance(ell, int) and ell == 0:
            C = 0.5 * jnp.einsum("bc,kabc->ka", jnp.asarray(W_inv), mu)
        return contract(A, ell, mu), C

    init = (jnp.zeros((nk, n_a, coef.shape[0]), jnp.complex128),
            jnp.zeros((nk, n_a), jnp.complex128))
    return chebyshev_moments(apply_flat, S, a, b, int(coef.shape[-1]), gram=True,
                             vec_ndim=len(vec), consume=first, init=init)


def laplace_x_range(a, b, model_rows, E):
    """(X4) interval ``[x_min, x_max]`` of x = ε + Ω − E from VALID poles only (E6).

    ``a, b`` the excluded-spectrum enclosures (any shape), ``model_rows`` an
    iterable of ``(Omega, R, W_inv)``; a pole is live where R ≠ 0.
    """
    om = np.concatenate([np.asarray(Om)[np.abs(np.asarray(R)) > 0].ravel()
                         for Om, R, _ in model_rows])
    if om.size == 0:
        raise ValueError("GATE sigma_high_band_noncrossing: the model has no live pole")
    E = np.asarray(E, np.float64)
    return (float(np.min(a) + om.min() - E.max()), float(np.max(b) + om.max() - E.min()))


def evaluate_on_shell(A, C, tau, alpha, E, *, e0, eta, nk):
    """(X6) ``(Σ^H(E), dΣ^H/dE)`` at absolute energies ``E`` (Ry).

    ``A (..., n_tau)``, ``C (...)`` summed over q (X5); ``E`` broadcastable to
    ``A.shape[:-1]``.  Returns two complex arrays of that broadcast shape.
    """
    A = np.asarray(A)
    E = np.asarray(E, dtype=np.float64)
    z = (E[..., None] + 1j * eta - e0) * np.asarray(tau)        # (..., n_tau)
    w = np.asarray(alpha) * np.exp(z)
    value = (-np.sum(w * A, axis=-1) + np.asarray(C)) / float(nk)
    deriv = -np.sum(w * np.asarray(tau) * A, axis=-1) / float(nk)
    return value, deriv


# ═══════════════════════════════════════════════════════════════════════
#  Mode-resolved ("pencil") GN model — THEORY_ADDENDUM §6, second consumer
#
#  W^c(z) = Σ_j u_j u_j† Ω_j²/(z² − Ω_j²): every residue is rank one, so the
#  N_b² Gram of (X5) collapses to one source per mode and DIAGONAL moments:
#
#  (X1m) Σ^H_a(E) = (1/N_k) Σ_q Σ_{h∈H} Σ_j [ (Ω_j/2) |u_j† c_ah|² / (E − ε_h − Ω_j + iη)
#                                             + ½ w_j |u_j† c_ah|² ]
#  (X5m) s_aj = Σ_β conj(u_βj) s_aβ,   m_{aj,ℓ} = ⟨s_aj| T_ℓ(Ĥ) |s_aj⟩  (Q-projected s)
#  (X6m) Σ^H_a(E) = (1/N_k) Σ_q Σ_j [ −(Ω_j/2) Σ_ℓ c_ℓ(E + iη − Ω_j) m_{aj,ℓ} + ½ w_j m_{aj,0} ]
#
#  c_ℓ(s) the Chebyshev coefficients of 1/(λ − s) on [a, b]; w_j the static
#  weight of a mode served statically (W^c = −w... P's ruling: λ → 1), zero
#  otherwise.  The moments are E-free; every E costs n_modes·p scalars.
# ═══════════════════════════════════════════════════════════════════════

def explicit_sigma_high_modes(c_qhb, e_qh, modes_q, E, *, eta, nk):
    """(X1m) explicit band sum for the mode model.

    ``c_qhb (n_q, n_h, N_b)``, ``e_qh (n_q, n_h)`` as in :func:`explicit_sigma_high`;
    ``modes_q`` = ``(Omega (n_q, n_m), U (n_q, N_b, n_m), w_static (n_q, n_m))``.
    Returns complex ``(n_E,)`` Ry.
    """
    Om, U, ws = (np.asarray(x) for x in modes_q)
    c = np.asarray(c_qhb)
    e = np.asarray(e_qh, dtype=np.float64)
    E = np.atleast_1d(np.asarray(E))
    out = np.zeros(E.shape, dtype=np.complex128)
    for q in range(c.shape[0]):
        p = np.abs(np.einsum("bj,hb->hj", np.conj(U[q]), c[q])) ** 2        # |u_j† c_h|²
        den = E[:, None, None] - e[q][None, :, None] - Om[q][None, None, :] + 1j * eta
        out += np.sum(0.5 * Om[q] * p / den, axis=(1, 2)) + 0.5 * np.sum(ws[q] * p)
    return out / float(nk)


def mode_sources(S, U):
    """(X5m) ``s_aj = Σ_β conj(U_βj) s_aβ``: ``S (nk, n_a, N_b, *vec)``, ``U (N_b, n_m)``
    -> ``(nk, n_a, n_m, *vec)``."""
    return jnp.einsum("kab...,bj->kaj...", S, jnp.conj(jnp.asarray(U)))


def modes_degree(a, b, E_max, Omega_min, *, eta, rtol=1e-12):
    """Chebyshev degree that serves every shift E + iη − Ω_j ≤ E_max + iη − Ω_min on ``[a, b]``."""
    from solvers.high_band_resolvent import resolvent_chebyshev_coefficients
    coef, _ = resolvent_chebyshev_coefficients(float(a), float(b),
                                               complex(E_max - Omega_min, eta), rtol=rtol)
    return int(coef.shape[-1]) - 1


def chebyshev_diagonal_moments(S, apply_H, a, b, degree):
    """(X5m) ``m_ℓ = ⟨s|T_ℓ(Ĥ)|s⟩``, ℓ = 0..degree, by doubling (E5, diagonal form).

    m_2ℓ = 2‖V_ℓ‖² − m_0,  m_2ℓ+1 = 2⟨V_ℓ+1|V_ℓ⟩ − m_1, V_ℓ = T_ℓ(Ĥ) s:
    ⌊(degree+1)/2⌋ applications of H per source
    (``solvers.high_band_resolvent.chebyshev_moments``, diagonal).

    Parameters
    ----------
    S : complex ``(nk, n_s, *vec)`` Q-projected sources, leading target axis.
    apply_H : callable ``(nk, n_s, *vec) -> same`` (lifted H, Ry).
    a, b : float ``(nk,)`` Ry — enclosure of the excluded spectrum per target.
    degree : int.

    Returns complex ``(nk, n_s, degree+1)`` (real up to rounding for Hermitian H).
    """
    from solvers.high_band_resolvent import chebyshev_moments
    mu = chebyshev_moments(apply_H, S, a, b, int(degree) + 1, gram=False,
                           vec_ndim=S.ndim - 2)
    return jnp.moveaxis(mu, 0, -1)


def evaluate_modes_on_shell(moments, Omega, w_static, a, b, E, *, eta, nk, rtol=1e-12,
                            out_index=None, weight=None, n_out=None):
    """(X6m) ``(Σ^H(E), dΣ^H/dE)`` from diagonal moments, one entry per (row, target).

    ``moments (n_e, n_a, n_m, p+1)``, each entry with its own ``a[e], b[e]``,
    ``Omega, w_static (n_e, n_m)``; entry ``e`` adds ``weight[e]`` times its
    value to output row ``out_index[e]`` (defaults: all to row 0, weight 1).
    ``E (n_out, n_a, n_E)`` absolute Ry.  Coefficients
    ``solvers.high_band_resolvent.resolvent_chebyshev_coefficients`` at shift
    E + iη − Ω_j, refused unless every shift lies below its ``a``
    (GATE sigma_high_band_noncrossing); the derivative by a central difference
    of the analytic coefficients.  Returns two complex ``(n_out, n_a, n_E)``.
    """
    from solvers.high_band_resolvent import resolvent_chebyshev_coefficients
    mom = np.asarray(moments)
    n_e = mom.shape[0]
    out_index = np.zeros(n_e, int) if out_index is None else np.asarray(out_index)
    weight = np.ones(n_e) if weight is None else np.asarray(weight, np.float64)
    n_out = int(out_index.max()) + 1 if n_out is None else int(n_out)
    E = np.asarray(E, np.float64)
    Om = np.asarray(Omega, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if np.any(E[out_index].reshape(n_e, -1).max(axis=1) >= a + Om.min(axis=-1)):
        raise ValueError("GATE sigma_high_band_noncrossing: an evaluation energy reaches "
                         "a + Ω_min; raise the retained band count")
    p1 = mom.shape[-1]

    def sigma_at(Ev):
        out = np.zeros(Ev.shape, np.complex128)
        for e in range(n_e):
            o = int(out_index[e])
            shift = Ev[o][:, :, None] + 1j * eta - Om[e][None, None, :]        # (n_a, n_E, n_m)
            coef, _ = resolvent_chebyshev_coefficients(a[e], b[e], shift, rtol=rtol)
            if coef.shape[-1] > p1:
                raise ValueError(f"sigma_high_band: moments of degree {p1 - 1} cannot serve "
                                 f"degree {coef.shape[-1] - 1}; plan with modes_degree")
            p = coef.shape[-1]
            val = -np.einsum("aejl,ajl->ae", coef * (0.5 * Om[e])[None, None, :, None],
                             mom[e, :, :, :p])
            val = val + 0.5 * np.einsum("j,aj->a", w_static[e], mom[e, :, :, 0])[:, None]
            out[o] += weight[e] * val
        return out / float(nk)

    h = 1e-6
    return sigma_at(E), (sigma_at(E + h) - sigma_at(E - h)) / (2 * h)


# ═══════════════════════════════════════════════════════════════════════
#  Run level (PoC: one device, TRS, the GN fit's q wedge)
#
#  Symmetry by rotating k, not q: with q = g q_r (g in the group, TRS
#  included), f(k, g q_r) = f(g⁻¹k, q_r), so
#
#  (X7)  Σ^H_a(k) = (1/N_k) Σ_r m_r ⟨ F̄_a(k_s, q_r) ⟩_{k_s ∈ star(k)}
#
#  m_r the star size of wedge row r, F̄ the (X1) summand averaged over the
#  degenerate multiplet of a at k_s (the diagonal of one multiplet member
#  is not invariant; the multiplet trace is).  Every object at q_r is the
#  wedge's own row — no ζ, V or pole field is unfolded.
# ═══════════════════════════════════════════════════════════════════════

def gn_model_arrays(Omega, B, valid, invalid_mode):
    """(X1) model ``(Omega, R, W_inv)`` from GN fit fields, the executor's policy.

    ``ppm_sigma._sigma_physics_state``: a mode is live where Ω > 0 (pads are
    born dead); R = B on live modes that are valid, or on every live mode
    under ``2ry``; ``static_limit``/``infinity`` serve live invalid modes by
    W^c(0) = −2B/Ω (the fit stores the fallback pole there).  Any shape.
    """
    Om = np.asarray(Omega).real.astype(np.float64)
    B = np.asarray(B)
    valid = np.ones(Om.shape, bool) if valid is None else np.asarray(valid, bool)
    mode = str(invalid_mode).strip().lower()
    if mode not in ("zero", "skip", "2ry", "static_limit", "infinity"):
        raise ValueError(f"GATE sigma_high_band_invalid_mode: unsupported {mode!r}")
    live = Om > 1e-14
    R = np.where(live & (valid | (mode == "2ry")), B, 0.0)
    stat = live & ~valid & (mode in ("static_limit", "infinity"))
    Wi = np.where(stat, -2.0 * B / np.where(live, Om, 1.0), 0.0)
    return Om, R, Wi


def wedge_model(ppm, invalid_mode):
    """:func:`gn_model_arrays` on a ``PPMBuildResult`` (wedge rows, packed μ), host.

    Refuses what the PoC tail does not cover: an odd residue (broken TRS) and
    host-staged fields.  Shapes ``(n_wedge, μ_p, μ_p)``.
    """
    if getattr(ppm, "B_odd_q", None) is not None:
        raise ValueError("GATE sigma_high_band_trs: the fit carries an odd residue "
                         "(broken time reversal); the tail is TRS-only in this PoC")
    if bool(getattr(ppm, "host_staged", False)):
        raise ValueError("GATE sigma_high_band_resident: host-staged PPM fields; the PoC "
                         "tail reads resident fields (set the deck so screening stays resident)")
    return gn_model_arrays(np.asarray(ppm.Omega_q), np.asarray(ppm.B_q),
                           None if ppm.valid_mask_q is None else np.asarray(ppm.valid_mask_q),
                           invalid_mode)


def star_entries(kvecs, star_of, qp_k, q):
    """(X7) bookkeeping for one wedge row: every (QP k, star member k_s) pair.

    ``star_of (nk,)`` the star label of each full-BZ k (the loader's
    ``irr_idx_k``).  Returns int arrays ``out (n_e,)`` (row of ``qp_k``),
    ``ks (n_e,)``, ``kt (n_e,)`` (target k' with k_s − q = k' + G0),
    ``G0 (n_e, 3)`` and float ``w (n_e,)`` = 1/|star(k)|.
    """
    star_of = np.asarray(star_of)
    kp, G0 = k_minus_q_tables(kvecs, q)
    out, ks, w = [], [], []
    for i, k in enumerate(np.asarray(qp_k)):
        members = np.flatnonzero(star_of == star_of[int(k)])
        out += [i] * len(members)
        ks += members.tolist()
        w += [1.0 / len(members)] * len(members)
    ks = np.asarray(ks, np.int64)
    return np.asarray(out), ks, kp[ks], G0[ks], np.asarray(w)


def multiplet_mean(F, e, *, tol=1e-5):
    """Average ``F (n_e, n_a, …)`` over each state's degenerate multiplet (``e (n_e, n_a)`` Ry).

    The diagonal of one multiplet member is not invariant under the star
    rotation of (X7); the multiplet mean is.  The QP band window must hold
    whole multiplets (the caller's gate).
    """
    F = np.asarray(F)
    e = np.asarray(e, np.float64)
    same = (np.abs(e[:, :, None] - e[:, None, :]) < tol).astype(np.float64)   # (n_e, a, a')
    same /= same.sum(axis=2, keepdims=True)
    return np.einsum("eab,eb...->ea...", same, F)


def sigma_high_band_tail(rows, qp_k, *, kvecs, star_of, e_qp, orbital_box, sphere,
                         apply_H, project, interval, E_range, eta, nk,
                         rel_tol=1e-10, degenerate_tol=1e-5, print_fn=None):
    """(X3)–(X7): the E-free Σ^H data of the QP states at ``qp_k``, every wedge row.

    Parameters
    ----------
    rows : list of dict per wedge row — ``q (3,)`` crystal, ``m`` star size,
        ``dual_box (N_b, *grid)`` (:func:`dual_basis` scattered to the box), and
        ``model`` = ``("elementwise", (Omega, R, W_inv))`` or
        ``("modes", (Omega (n_m,), U (N_b, n_m), w_static (n_m,)))``.
        Every row must carry the same kind.
    qp_k : int ``(n_out,)`` full-BZ k of the QP states (one per star).
    kvecs : ``(nk, 3)`` crystal; ``star_of (nk,)`` star label per k.
    e_qp : ``(nk, n_a)`` Ry — the QP bands' energies (multiplets; E range).
    orbital_box : ``k -> (n_a, ns, *grid)`` QP orbitals at k on the box.
    sphere : ``kidx (n,) -> (flat (n, nG), mask (n, nG))`` target spheres.
    apply_H, project : ``(kidx, X (n, m, ns, nG)) -> same`` — lifted H and Q per target.
    interval : ``kidx -> (a (n,), b (n,))`` Ry — excluded-spectrum enclosures.
    E_range : ``(E_min, E_max)`` Ry absolute — the evaluation window (rule planning
        and the non-crossing refusal).
    eta : float Ry;  nk : int — N_k of the 1/N_k.

    Returns
    -------
    dict with ``kind`` and the data :func:`evaluate_tail` needs; ``n_apply``
    (H applications per source summed over rows) for the cost report.
    """
    kinds = {r["model"][0] for r in rows}
    if len(kinds) != 1:
        raise ValueError(f"sigma_high_band_tail: mixed model kinds {kinds}")
    kind = kinds.pop()
    ents = [star_entries(kvecs, star_of, qp_k, r["q"]) for r in rows]
    ab = [interval(e[2]) for e in ents]
    a_all = np.concatenate([x[0] for x in ab])
    b_all = np.concatenate([x[1] for x in ab])
    E_min, E_max = float(E_range[0]), float(E_range[1])
    n_out, n_a = len(qp_k), int(np.asarray(e_qp).shape[1])
    n_apply = 0
    if kind == "elementwise":
        x_min, x_max = laplace_x_range(a_all, b_all, [r["model"][1] for r in rows],
                                       np.array([E_min, E_max]))
        tau, alpha, _ = tail_laplace_rule(x_min, x_max, rel_tol=rel_tol)
        e_ref = E_max
        om_min = min(float(np.min(np.asarray(r["model"][1][0])[np.abs(np.asarray(r["model"][1][1])) > 0]))
                     for r in rows)
        A = np.zeros((n_out, n_a, len(tau)), np.complex128)
        C = np.zeros((n_out, n_a), np.complex128)
    else:
        om_min = min(float(np.min(r["model"][1][0])) for r in rows)
        p = max(modes_degree(a, b, E_max, om_min, eta=eta, rtol=rel_tol)
                for a, b in zip(a_all, b_all))
        mom, Om_e, ws_e, a_e, b_e, out_e, w_e = [], [], [], [], [], [], []
    for r, (out, ks, kt, G0, w), (a_t, b_t) in zip(rows, ents, ab):
        flat, mask = sphere(kt)
        grid = r["dual_box"].shape[1:]
        S = jnp.stack([pair_sources(jnp.asarray(orbital_box(int(k))), r["dual_box"],
                                    umklapp_phase(g0, grid), flat[j], grid, mask[j])
                       for j, (k, g0) in enumerate(zip(ks, G0))])       # (n_e, n_a, N_b, ns, nG)
        n_e, _, n_b = S.shape[:3]
        S = project(kt, S.reshape((n_e, n_a * n_b) + S.shape[3:])).reshape(S.shape)
        aH = lambda X, kt=kt: apply_H(kt, X)
        if kind == "elementwise":
            model = tuple(jnp.asarray(x) for x in r["model"][1])
            rows_c = [node_coefficients(a_t[j], b_t[j], tau, alpha, e_ref, om_min, x_min,
                                        rel_tol=rel_tol) for j in range(n_e)]
            p1 = max(c.shape[-1] for c in rows_c)
            coef = np.stack([np.pad(c, ((0, 0), (0, p1 - c.shape[-1]))) for c in rows_c], 1)
            F = node_factors(model, tau, e_ref, e_ref)
            Ae, Ce = chebyshev_node_amplitudes(S, aH, a_t, b_t, coef, F, model[2])
            Ae = multiplet_mean(np.asarray(Ae), np.asarray(e_qp)[ks], tol=degenerate_tol)
            Ce = multiplet_mean(np.asarray(Ce), np.asarray(e_qp)[ks], tol=degenerate_tol)
            np.add.at(A, out, float(r["m"]) * w[:, None, None] * Ae)
            np.add.at(C, out, float(r["m"]) * w[:, None] * Ce)
            n_apply += (p1 // 2) * n_e * n_a * n_b
        else:
            Om, U, ws = (np.asarray(x) for x in r["model"][1])
            Sm = mode_sources(S, U)                                        # (n_e, n_a, n_m, …)
            n_m = Sm.shape[2]
            m = chebyshev_diagonal_moments(Sm.reshape((n_e, n_a * n_m) + Sm.shape[3:]), aH,
                                           a_t, b_t, p)
            m = multiplet_mean(np.asarray(m).reshape(n_e, n_a, n_m, p + 1),
                               np.asarray(e_qp)[ks], tol=degenerate_tol)
            mom.append(m); out_e.append(out); w_e.append(float(r["m"]) * w)
            Om_e.append(np.broadcast_to(Om, (n_e, n_m))); ws_e.append(np.broadcast_to(ws, (n_e, n_m)))
            a_e.append(a_t); b_e.append(b_t)
            n_apply += ((p + 1) // 2) * n_e * n_a * n_m
        if print_fn is not None:
            print_fn(f"    sigma_high_band: row q={np.round(np.asarray(r['q'], float), 4).tolist()} "
                     f"m={r['m']}: {n_e} targets x {S.shape[1] * S.shape[2]} sources")
    if kind == "elementwise":
        return dict(kind=kind, A=A, C=C, tau=tau, alpha=alpha, e_ref=e_ref, eta=eta, nk=nk,
                    n_apply=n_apply)
    return dict(kind=kind, moments=np.concatenate(mom), Omega=np.concatenate(Om_e),
                w_static=np.concatenate(ws_e), a=np.concatenate(a_e), b=np.concatenate(b_e),
                out_index=np.concatenate(out_e), weight=np.concatenate(w_e), n_out=n_out,
                eta=eta, nk=nk, n_apply=n_apply)


def evaluate_tail(tail, E):
    """``(Σ^H(E), dΣ^H/dE)`` from :func:`sigma_high_band_tail` at ``E (n_out, n_a, n_E)`` Ry."""
    if tail["kind"] == "elementwise":
        return evaluate_on_shell(tail["A"][:, :, None, :], tail["C"][:, :, None],
                                 tail["tau"], tail["alpha"], E, e0=tail["e_ref"],
                                 eta=tail["eta"], nk=tail["nk"])
    return evaluate_modes_on_shell(tail["moments"], tail["Omega"], tail["w_static"],
                                   tail["a"], tail["b"], E, eta=tail["eta"], nk=tail["nk"],
                                   out_index=tail["out_index"], weight=tail["weight"],
                                   n_out=tail["n_out"])


# ═══════════════════════════════════════════════════════════════════════
#  LORRAX run adapter — the mode-model REFERENCE arm (THEORY_ADDENDUM §6, §7)
#
#  Exact per-(state, mode) sources: O(N^4), small systems only (owner ruling
#  §7).  Reads the run's own objects: the mode fit (``gw.ppm_modes.
#  GNModeFit``), V and ζ on the wedge (``screening_sternheimer.
#  high_band_fields``, gated Z†vZ == V), and K's high-band context (lifted H,
#  Q, [a_k, b_k]) with the retained set = the executor's Σ band sum.
#  Coefficients: the Coulomb fit (E2 option) — the fields carry v^{1/2} ζ̃,
#  which is exactly what Ẑ = v Z V⁺ needs.
# ═══════════════════════════════════════════════════════════════════════

def _group_gate(kvecs, star_of, tables, kgrid):
    """``GATE sigma_high_band_group``: k stars and q stars come from one group.

    (X7) averages each wedge row over the k-star of the QP state; that is
    exact when the k stars are the orbits of the group that reduced q.  The
    two orbit partitions are compared point by point on the common grid.
    """
    kg = np.asarray(kgrid, np.int64)
    kint = np.mod(np.rint(np.asarray(kvecs) * kg), kg).astype(np.int64)
    k_flat = np.ravel_multi_index(tuple(kint.T), tuple(kg))
    k_size = np.bincount(np.asarray(star_of))[np.asarray(star_of)]
    from symmetry_maps import bgw_integer_q_to_fractional  # noqa: F401  (service on path)
    q_irr = np.asarray(tables["irr_idx"])
    q_size = np.bincount(q_irr)[q_irr]
    if q_size.shape[0] != k_size.shape[0]:
        raise ValueError("GATE sigma_high_band_group: q grid and k grid sizes differ")
    # q rows are the full grid in symmetry-maps order; compare star SIZES by grid point
    by_point_k = np.zeros(int(np.prod(kg)), np.int64)
    by_point_k[k_flat] = k_size
    if not np.array_equal(np.sort(by_point_k), np.sort(q_size)):
        raise ValueError(
            "GATE sigma_high_band_group: the WFN k stars and the q wedge stars differ "
            f"(sizes {np.bincount(by_point_k).tolist()} vs {np.bincount(q_size).tolist()}); "
            "why: (X7) averages each wedge row over the k-star of the group that reduced q; "
            "fix: an orbit-closed centroid set (full q reduction) or sigma_high_band = off")


def static_modes(Wc0_wedge, full_rows, *, rcond=1e-10):
    """COHSEX complement model: W^c(0) = −Σ_j u_j u_j† per wedge row (static modes).

    ``Wc0_wedge (nq, μ_p, μ_p)`` = W(0) − V on the wedge rows (Hermitian,
    negative semidefinite on the logical modes; pads zero).  Returns a
    ``GNModeFit``-shaped namespace (``omega`` unused, ``u``, ``K``, ``full_rows``)
    with every mode static: :func:`sigma_high_band_modes_reference` with
    ``static_only=True`` then gives COH_H = ½ Σ_q Σ_{h∉L} ⟨ah|W^c(0)|ha⟩
    = −½ Σ_q Σ_j ⟨s_j|Q|s_j⟩ (no H application).
    """
    from types import SimpleNamespace
    from distrib_la import eigh_local
    W = np.asarray(Wc0_wedge)
    nq, n = W.shape[0], W.shape[1]
    u = np.zeros((nq, n, n), np.complex128)
    K = np.zeros(nq, np.int64)
    for iq in range(nq):
        A = -0.5 * (W[iq] + W[iq].conj().T)
        w, U = (np.asarray(x) for x in eigh_local(jnp.asarray(A)))
        keep = w > rcond * max(float(w.max()), 1e-300)
        K[iq] = int(keep.sum())
        u[iq, :, :K[iq]] = U[:, keep] * np.sqrt(w[keep])[None, :]
    return SimpleNamespace(omega=np.ones((nq, n)), u=u, K=K, full_rows=np.asarray(full_rows))


def _tail_setup(*, fit, V_wedge, config, meta, wfn, sym, band_slices, mesh_xy, print_fn,
                e_margin_ry, rcond, static_only, band_range, vector_batch, label,
                distributed=False):
    """The run objects every in-run tail route reads (reference arm and T3); see
    :func:`sigma_high_band_modes_reference` for the gates.  ``distributed`` (T3 on more
    than one device, layout L1): the high-band context is built distributed over
    ``mesh_xy`` (each process its own k rows) and ``psi`` stays k-row-sharded."""
    import time
    from . import high_band_response as hbr
    from .v_q_g_flat import q_wedge
    from .screening_sternheimer import high_band_fields, _resolve_path
    t0 = time.perf_counter()
    lo, hi = (int(x) for x in (band_range or band_slices.sigma_range))
    n_sig = int(meta.b_id_4_sigma_user)
    if hi > n_sig:
        raise ValueError(f"GATE sigma_high_band_window: Σ window [{lo}, {hi}) exceeds the "
                         f"Σ band sum {n_sig}; the QP states must be retained")
    wedge = q_wedge(sym=sym, centroid_indices=meta.mu_basis.canonical_indices, meta=meta,
                    context="sigma_high_band ζ rows")
    if wedge is None:
        raise ValueError("GATE sigma_high_band_wedge: no q wedge (full-zone W); the "
                         "reference arm reads ζ on the wedge rows")
    tables, _ = wedge
    if not np.array_equal(np.asarray(tables["full_rows"]), np.asarray(fit.full_rows)):
        raise ValueError("GATE sigma_high_band_wedge: the mode fit's rows are not the ζ wedge rows")
    from common.collectives import gather_to_host
    V_host = gather_to_host(V_wedge)              # global (mesh) or host / one device
    fields = high_band_fields(V_host if distributed else jnp.asarray(V_host), config=config,
                              meta=meta, sym=sym,
                              wedge=wedge, mesh_xy=mesh_xy)
    scr = config.screening
    ctx = hbr.build_high_band_context(
        wfn, meta, config, n_retained=n_sig,
        save_dir=_resolve_path(config, scr.high_band_qe_save),
        pseudo_dir=_resolve_path(config, scr.high_band_pseudo_dir) or None,
        vector_batch=int(vector_batch), mesh=mesh_xy if distributed else None)
    arr = ctx["arr"]
    host = lambda key: np.asarray(hbr._host(ctx, key))[:int(ctx["nk"])]
    if int(arr["psi_L"].shape[1]) != n_sig:
        raise ValueError(f"GATE sigma_high_band_retained: the context retains "
                         f"{int(arr['psi_L'].shape[1])} bands, the executor sums {n_sig}; "
                         "move number_bands_sigma to a multiplet edge")
    kvecs = np.asarray(ctx["kvecs"])
    nk = kvecs.shape[0]
    star_of = np.asarray(wfn.symmetry().irr_idx_k)
    _group_gate(kvecs, star_of, tables, meta.kgrid)
    from common.wfn_transforms import get_enk_bandrange
    enk = np.asarray(get_enk_bandrange(wfn, sym, (lo, hi), (lo, hi),
                                       nspinor=meta.nspinor)[0], np.float64)
    e_qp = host("e_L")[:, lo:hi]
    if enk.shape != e_qp.shape or np.max(np.abs(enk - e_qp)) > 1e-5:
        raise ValueError("GATE sigma_high_band_korder: the context's energies are not the "
                         f"run's on the Σ window (max diff {np.max(np.abs(enk - e_qp)):.2e} Ry)")
    grid = tuple(int(n) for n in ctx["grid"])
    G = np.stack([host("Gx"), host("Gy"), host("Gz")], -1)
    flat = jnp.asarray(flat_box_index(G, grid))
    mask = jnp.asarray(host("mask")).astype(jnp.float64)
    # (nk, n_a, ns, ngk); distributed: k-row-sharded like the context
    psi = jnp.asarray(arr["psi_L"])[:, lo:hi] * (arr["mask"] if distributed else mask)[:, None, None, :]
    n_a, ns = int(psi.shape[1]), int(psi.shape[2])
    a_k, b_k = host("a"), host("b")

    # rows: mode dual functions g_j = Ẑ u_j on the box, star sizes
    m_r = np.bincount(np.asarray(tables["irr_idx"]), minlength=len(fields))
    rows = []
    for iq, f in enumerate(fields):
        K = int(fit.K[iq])
        sv = np.asarray(f["sqrt_v"])
        vZ = sv[:, None] * gather_to_host(f["F"])                          # v ζ̃ (D, μ_p)
        Vp = np.asarray(herm_pinv_power(jnp.asarray(V_host[iq]), -1.0, rcond))
        g = vZ @ (Vp @ np.asarray(fit.u[iq, :, :K]))                       # (D, K)
        rows.append(dict(q=np.asarray(f["q_frac"]), m=int(m_r[iq]), K=K,
                         omega=np.asarray(fit.omega[iq, :K], np.float64),
                         g=jnp.asarray(g.T), flat=flat_box_index(np.asarray(f["gvecs"]), grid)))
    om_min = min(float(r["omega"].min()) for r in rows if r["K"])
    E_max = float(e_qp.max()) + float(e_margin_ry)
    w_mode = -1.0 if static_only else 0.0          # static modes: W^c = −u u†, weight −1
    # entries: (row, QP k) -> target k' ; every k is a QP k (the tables cover the zone)
    entries = []
    for ir, r in enumerate(rows):
        kp, G0 = k_minus_q_tables(kvecs, r["q"])
        for k in range(nk):
            entries.append((ir, k, int(kp[k]), G0[k]))
    p = 0 if static_only else max(modes_degree(a_k[t], b_k[t], E_max, om_min, eta=1e-3,
                                               rtol=1e-10) for t in range(nk))
    print_fn(f"  sigma_high_band ({label}): {len(rows)} wedge rows, "
             f"{sum(r['K'] for r in rows)} modes, {n_a} window bands x {nk} k, "
             f"{len(entries)} (row, k) entries, Chebyshev degree {p}, "
             f"a_k in [{a_k.min():.4f}, {a_k.max():.4f}] Ry, E_max {E_max:.4f} Ry")
    return dict(t0=t0, hbr=hbr, lo=lo, hi=hi, ctx=ctx, kvecs=kvecs, nk=nk, star_of=star_of,
                e_qp=e_qp, grid=grid, flat=flat, mask=mask, psi=psi, n_a=n_a, ns=ns, a_k=a_k,
                b_k=b_k, rows=rows, om_min=om_min, E_max=E_max, w_mode=w_mode, entries=entries,
                p=p, tables=tables)


def sigma_high_band_modes_reference(*, fit, V_wedge, config, meta, wfn, sym, band_slices,
                                    mesh_xy, print_fn=print, source_chunk=1024,
                                    mode_chunk=64, e_margin_ry=0.05, rcond=1e-12,
                                    static_only=False, band_range=None, vector_batch=16):
    """(X5m)–(X7) Σ^H for every Σ-window state at every k of the run, mode model.

    Parameters
    ----------
    fit : ``gw.ppm_modes.GNModeFit`` on the wedge rows (``omega (nq, Kmax)`` Ry,
        ``u (nq, μ_pad, Kmax)`` packed μ, ``K``, ``full_rows``), or
        :func:`static_modes` with ``static_only=True`` (COHSEX Coulomb-hole
        complement: only μ_0 = ⟨s|Q|s⟩, no H application, w_j = −1).
    band_range : ``(lo, hi)`` QP bands (default ``band_slices.sigma_range``).
    vector_batch : vectors per vmapped H application (K's FFT working-set knob).
    V_wedge : ``(nq, μ_pad, μ_pad)`` the run's V on the same rows (host or device).
    config, meta, wfn, sym, band_slices, mesh_xy : run scaffolding;
        ``config.screening.high_band_qe_save`` names the .save of H.
    source_chunk : sources per k per moment pass (memory: 3 blocks of
        ``nk × source_chunk × ns × ngkmax`` complex).
    mode_chunk : modes per pair-source box pass (memory ``n_a × mode_chunk × ns × N_r``).

    Returns
    -------
    dict ``tail`` with the moment data and ``on_shell(omega_kn_ry, efermi_ry)``
    -> ``(value, dvalue)`` host ``(nk, nb_window)`` Ry, plus cost figures.
    """
    st = _tail_setup(fit=fit, V_wedge=V_wedge, config=config, meta=meta, wfn=wfn, sym=sym,
                     band_slices=band_slices, mesh_xy=mesh_xy, print_fn=print_fn,
                     e_margin_ry=e_margin_ry, rcond=rcond, static_only=static_only,
                     band_range=band_range, vector_batch=vector_batch, label="modes reference")
    (t0, hbr, lo, hi, ctx, kvecs, nk, star_of, e_qp, grid, flat, mask, psi, n_a, ns, a_k, b_k,
     rows, om_min, E_max, w_mode, entries, p) = (st[x] for x in (
        "t0", "hbr", "lo", "hi", "ctx", "kvecs", "nk", "star_of", "e_qp", "grid", "flat",
        "mask", "psi", "n_a", "ns", "a_k", "b_k", "rows", "om_min", "E_max", "w_mode",
        "entries", "p"))
    import time
    # sources packed by target k: queue of (entry, mode range)
    queues = [[] for _ in range(nk)]
    for ie, (ir, k, kt, g0) in enumerate(entries):
        K = rows[ir]["K"]
        for j0 in range(0, K, mode_chunk):
            queues[kt].append((ie, j0, min(K, j0 + mode_chunk)))
    mom = [np.zeros((n_a, rows[ir]["K"], p + 1)) for ir, *_ in entries]
    n_apply = 0
    ngk = int(psi.shape[-1])
    while any(queues):
        blocks, placed = [], [[] for _ in range(nk)]
        for kt in range(nk):
            fill, parts = 0, []
            while queues[kt]:
                ie, j0, j1 = queues[kt][0]
                n_src = n_a * (j1 - j0)
                if fill + n_src > source_chunk:
                    if fill == 0:
                        raise ValueError("sigma_high_band: source_chunk < n_a x mode_chunk")
                    break
                queues[kt].pop(0)
                ir, k, _, g0 = entries[ie]
                r = rows[ir]
                phi = scatter_to_box(psi[k], flat[k], grid)                 # (n_a, ns, *grid)
                dual = scatter_to_box(r["g"][j0:j1], jnp.asarray(r["flat"]), grid)
                s = pair_sources(phi, dual, umklapp_phase(g0, grid), flat[kt], grid, mask[kt])
                parts.append(s.reshape((n_src, ns, ngk)))
                placed[kt].append((ie, j0, j1, fill))
                fill += n_src
            parts.append(jnp.zeros((source_chunk - fill, ns, ngk), jnp.complex128))
            blocks.append(jnp.concatenate(parts, axis=0))
        S = jnp.stack(blocks)
        del blocks
        mu = np.asarray(hbr.chebyshev_moments_high(ctx, S, n_moments=p + 1).real)  # (p+1, nk, src)
        n_apply += (p + 1) // 2 * nk * source_chunk
        for kt in range(nk):
            for ie, j0, j1, fill in placed[kt]:
                blk = mu[:, kt, fill:fill + n_a * (j1 - j0)].reshape(p + 1, n_a, j1 - j0)
                mom[ie][:, j0:j1] = np.moveaxis(blk, 0, -1)
    # (X7) assembly: multiplet mean at each k, star mean, star size; out row = star label
    n_star = int(star_of.max()) + 1
    tail = dict(rows=rows, entries=entries, a=a_k, b=b_k, degree=p, nk=nk, star_of=star_of,
                lo=lo, hi=hi, n_apply=n_apply, wall_s=time.perf_counter() - t0, kvecs=kvecs)
    star_size = np.bincount(star_of)
    moments, Om_e, ws_e, a_e, b_e, out_e, w_e = [], [], [], [], [], [], []
    for ie, (ir, k, kt, _) in enumerate(entries):
        r = rows[ir]
        m = multiplet_mean(mom[ie][None], e_qp[k][None])[0]               # (n_a, K, p+1)
        moments.append(m); Om_e.append(r["omega"]); ws_e.append(np.full(r["K"], w_mode))
        a_e.append(a_k[kt]); b_e.append(b_k[kt]); out_e.append(int(star_of[k]))
        w_e.append(float(r["m"]) / float(star_size[star_of[k]]))
    Kmax = max(r["K"] for r in rows)
    # pad every entry to Kmax modes: zero moments, a far pole (contributes 0)
    tail.update(moments=np.stack([np.pad(m, ((0, 0), (0, Kmax - m.shape[1]), (0, 0)))
                                  for m in moments]),
                Omega=np.stack([np.pad(o, (0, Kmax - len(o)), constant_values=1e6) for o in Om_e]),
                w_static=np.stack([np.pad(w, (0, Kmax - len(w))) for w in ws_e]),
                a_e=np.asarray(a_e), b_e=np.asarray(b_e), out_index=np.asarray(out_e),
                weight=np.asarray(w_e), n_out=n_star, wall_s=time.perf_counter() - t0,
                static_only=bool(static_only))
    print_fn(f"  sigma_high_band (modes reference): {n_apply} H-applications, "
             f"{tail['wall_s']:.1f} s")
    return tail


def static_tail_values(tail):
    """½ Σ_e weight_e Σ_j w_j μ_0 / N_k per star: ``(n_out, n_a)`` Ry (the static complement)."""
    out = np.zeros((tail["n_out"], tail["moments"].shape[1]), np.complex128)
    for e in range(tail["moments"].shape[0]):
        out[tail["out_index"][e]] += tail["weight"][e] * 0.5 * np.einsum(
            "j,aj->a", tail["w_static"][e], tail["moments"][e, :, :, 0])
    return out / float(tail["nk"])


def high_band_on_shell(tail, efermi_ry, *, eta):
    """The duck-typed head object for ``OnShellSigma.with_head``: ``on_shell(omega_kn_ry)``.

    ``omega_kn_ry`` ``(nk, nb_window)`` are the request's frequencies measured
    from ``efermi_ry`` (``HeadSigmaDiag.on_shell``'s frame); each k reads its
    star's Σ^H at its own energies (stars share energies; checked).
    """
    from types import SimpleNamespace
    star_of = tail["star_of"]

    if tail.get("static_only", False):
        val = static_tail_values(tail)[star_of]                    # (nk, n_a), E-independent

        def on_shell_static(omega_kn_ry):
            return val, np.zeros_like(val)
        return SimpleNamespace(on_shell=on_shell_static)

    def on_shell(omega_kn_ry):
        omega = np.asarray(omega_kn_ry, np.float64)
        E_abs = omega + float(efermi_ry)
        rep = np.array([np.flatnonzero(star_of == s)[0] for s in range(tail["n_out"])])
        E = E_abs[rep][:, :, None]                                            # (n_out, n_a, 1)
        spread = max(float(np.ptp(E_abs[star_of == s], axis=0).max()) for s in range(tail["n_out"]))
        if spread > 1e-6:
            raise ValueError(f"sigma_high_band: star members carry different energies ({spread:.2e} Ry)")
        val, der = evaluate_modes_on_shell(
            tail["moments"], tail["Omega"], tail["w_static"], tail["a_e"], tail["b_e"], E,
            eta=eta, nk=tail["nk"], out_index=tail["out_index"], weight=tail["weight"],
            n_out=tail["n_out"], rtol=1e-10)
        return val[star_of][:, :, 0], der[star_of][:, :, 0]

    return SimpleNamespace(on_shell=on_shell)


def add_sigma_high_band(sigma_c_body, *, fit, V_wedge, config, meta, wfn, sym, band_slices,
                        mesh_xy, efermi_ry, print_fn=print):
    """The ``ppm_pipeline`` call site: Σ_c body + Σ^H (``sigma_high_band != off``).

    Adds the band-diagonal tail to every on-shell table (``OnShellSigma.with_head``),
    and writes ``sigma_high_band.dat`` (the separate ``sigC_high`` column: Σ^H at
    E_DFT per k and window band, eV) next to the deck.  Refuses what the
    reference arm does not serve: the elementwise fit (in-run tail needs
    ``ppm_fit = modes``), the plane-wave basis (test-only), the ω-grid debug
    cube.
    """
    from common.units import RYD_TO_EV
    from .ppm_sigma import is_on_shell
    basis = getattr(getattr(config, "sigma", None), "high_band", "off")
    if basis != "zeta":
        raise ValueError(f"GATE sigma_high_band_basis: got sigma_high_band = {basis}; the "
                         "run serves zeta (planewave is the test-only reference, T2)")
    if fit is None or not hasattr(fit, "u"):
        raise ValueError("GATE sigma_high_band_model: the in-run tail is the mode model's "
                         "reference arm; set ppm_fit = modes (the elementwise tail is test-only)")
    if V_wedge is None:
        raise ValueError("GATE sigma_high_band_model: no wedge V was kept at the fit")
    if not is_on_shell(sigma_c_body):
        raise ValueError("GATE sigma_high_band_grid: sigma_omega_grid_debug cubes are not "
                         "served; the tail is evaluated on the on-shell tables")
    eta = float(config.sigma.regularization_ev) / RYD_TO_EV
    ratio = float(getattr(config.sigma, "high_band_xi_ratio", 3.0))
    if ratio > 0.0:                       # T3, the production (cubic) route
        tail = sigma_high_band_t3(
            fit=fit, V_wedge=V_wedge, config=config, meta=meta, wfn=wfn, sym=sym,
            band_slices=band_slices, mesh_xy=mesh_xy, xi_ratio=ratio, print_fn=print_fn)
        head = t3_on_shell(tail, efermi_ry, eta=eta)
    else:                                 # the exact per-(state, mode) reference arm
        tail = sigma_high_band_modes_reference(
            fit=fit, V_wedge=V_wedge, config=config, meta=meta, wfn=wfn, sym=sym,
            band_slices=band_slices, mesh_xy=mesh_xy, print_fn=print_fn)
        head = high_band_on_shell(tail, efermi_ry, eta=eta)
    req = sigma_c_body.request
    if "dft0" in tuple(req.names) or "dft0" in getattr(req, "aliases", {}):   # dft0 may alias pair
        val, der = head.on_shell(req.tables_ry[req.slot("dft0")])
        import os
        if jax.process_index() == 0:
            path = os.path.join(getattr(config, "input_dir", "") or ".", "sigma_high_band.dat")
            e_dft = (np.asarray(req.tables_ry[req.slot("dft0")]) + float(efermi_ry)) * RYD_TO_EV
            with open(path, "w") as fh:
                fh.write(f"# sigma_high_band ({'T3, N_xi/N_mu = %g' % ratio if ratio > 0 else 'reference arm'}): Sigma_H at E_DFT\n"
                         "# k  band  E_DFT(eV)  Re sigC_high(eV)  Im sigC_high(eV)  dRe/dE\n")
                for k in range(val.shape[0]):
                    for n in range(val.shape[1]):
                        fh.write(f"{k:4d} {tail['lo'] + n + 1:5d} {e_dft[k, n]:12.6f} "
                                 f"{val[k, n].real * RYD_TO_EV:12.6f} "
                                 f"{val[k, n].imag * RYD_TO_EV:12.6f} {der[k, n].real:10.6f}\n")
            print_fn(f"  sigma_high_band: wrote {path}; Re Sigma_H at E_DFT in "
                     f"[{val.real.min() * RYD_TO_EV:.4f}, {val.real.max() * RYD_TO_EV:.4f}] eV")
    return sigma_c_body.with_head(head)


# ═══════════════════════════════════════════════════════════════════════
#  T3 — product-ISDF of the Σ^H sources (THEORY_ADDENDUM §7; oracle §10)
#
#  ŝ_{jaσ}(r) = e^{iG₀·r} ĝ*_{jq}(r) û_{akσ}(r)  (periodic part of the source at k' = k − q)
#  (T3-1)  ŝ(r) ≈ Σ_ν ξ̂_{ν,k'}(r) ŝ(r_ν)          points r_ν shared by every k'
#  (T3-2)  G^l_{k'}(νσ, ν'σ') = ⟨ξ̂_ν e_σ| Q e^{−τ_l(H−E₀)} Q |ξ̂_ν' e_σ'⟩,  G̃ = e^{ik'·(r_ν−r_ν')} G
#  (T3-3)  W̃^l_q(ν, ν') = Σ_j (Ω_jq/2) e^{−τ_l Ω_jq} g̃_jq(r_ν) g̃*_jq(r_ν'),   g̃ = e^{iq·r} ĝ
#  (T3-4)  A_l(k, a) = Σ_{νσν'σ'} conj(ψ̃_{akσ}(r_ν)) ψ̃_{akσ'}(r_ν') [Σ_q G̃^l_{k−q} ∘ W̃^l_q](νσ, ν'σ')
#          Σ^H_a(k, E) = (1/N_k)[ −Σ_l α_l e^{τ_l(E + iη − E₀)} A_l(k, a) + C(k, a) ]     (X6 form)
#  ψ̃ = e^{ik·r} û.  The q sum is a cyclic convolution on the k grid (FFT), so no
#  (k, q) pair is ever formed: N_ξ sources per k', cubic.  C is the same with
#  G⁰ = ⟨ξ|Q|ξ⟩ and W̃ from the static modes (w_j).
# ═══════════════════════════════════════════════════════════════════════

def t3_w_tilde(g_pts, omega, tau, w_static=None):
    """(T3-3) ``W̃^l (n_tau, n_xi, n_xi)`` and the static ``W̃^st`` from one q's modes.

    ``g_pts (K, n_xi)`` g̃_jq(r_ν) (phase included), ``omega (K,)`` Ry.
    """
    g = jnp.asarray(g_pts)
    f = 0.5 * jnp.asarray(omega)[None, :] * jnp.exp(-jnp.asarray(tau)[:, None] * jnp.asarray(omega)[None, :])
    Wl = jnp.einsum("lj,jn,jm->lnm", f, g, jnp.conj(g))
    ws = (jnp.zeros(g.shape[0]) if w_static is None else jnp.asarray(w_static))
    Wst = 0.5 * jnp.einsum("j,jn,jm->nm", ws, g, jnp.conj(g))
    return Wl, Wst


def t3_amplitudes(G_l, G_0, W_l, W_st, psi_pts, kgrid):
    """(T3-4) ``A (nk, n_a, n_tau)``, ``C (nk, n_a)`` by a cyclic k-grid convolution.

    ``G_l (n_tau, nk, X, X)`` and ``G_0 (nk, X, X)`` the phased Greens G̃ per k'
    (X = n_xi·ns, index (ν, σ)); ``W_l (n_tau, nq, n_xi, n_xi)``, ``W_st (nq, n_xi, n_xi)``
    per q on the same grid order (C-order over ``kgrid``); ``psi_pts (nk, n_a, X)`` ψ̃_akσ(r_ν).
    Σ_q G̃_{k−q} ∘ W̃_q is formed as IFFT(FFT G̃ · FFT W̃) over the grid axes.
    """
    kg = tuple(int(n) for n in kgrid)
    X = int(G_0.shape[-1])
    ns = X // int(W_st.shape[-1])

    def spin(W):                              # (…, n_xi, n_xi) -> (…, X, X): same W for every σ, σ'
        return jnp.repeat(jnp.repeat(W, ns, axis=-2), ns, axis=-1)

    def conv(G, W):                           # Σ_q G̃_{k−q} ∘ W̃_q
        return kgrid_convolution(G, spin(W), kg)

    psi = jnp.asarray(psi_pts)
    A = jnp.stack([jnp.einsum("kan,knm,kam->ka", jnp.conj(psi), conv(G_l[l], W_l[l]), psi)
                   for l in range(int(G_l.shape[0]))], axis=-1)
    C = jnp.einsum("kan,knm,kam->ka", jnp.conj(psi), conv(G_0, W_st), psi)
    return A, C


def add_coh_high_band(sig_coh, *, W_static, V_q, config, meta, wfn, sym, band_slices,
                      mesh_xy, print_fn=print):
    """COHSEX: Σ_COH over [0, N_σ) + COH_H = ½ Σ_q Σ_{h∉L} ⟨ah|W^c(0)|ha⟩ (diagonal).

    The ``sigma_dispatch`` call site (``compute_mode = cohsex``, ``sigma_high_band
    != off``).  LORRAX's COH is a band sum over ``number_bands_sigma``
    (``cohsex_sigma.warmed_coh``), not a closure; the excluded bands enter here
    through the static modes of W^c(0) = W(0) − V on the wedge
    (:func:`static_modes`) and the Q-projected Gram μ_0 — no H application.
    Diagonal only (Si: the window blocks are diagonal by symmetry after the
    multiplet mean).  ``sig_coh (nk, nb, nb)`` over bands ``[b_id_0, b_id_3)``,
    Ry; returns it with the complement on the diagonal and writes
    ``sigma_high_band.dat`` (COH_H per k and band, eV).
    """
    import os
    from common.units import RYD_TO_EV
    from .cohsex_sigma import interaction_operator
    W0_op = interaction_operator(W_static)
    V_op = interaction_operator(V_q)
    if W0_op.is_whole_zone():
        raise ValueError("GATE sigma_high_band_wedge: COH complement reads W on the q wedge")
    from common.collectives import gather_to_host
    W0 = np.asarray(gather_to_host(W0_op.values))                # spans processes on P > 1
    Vw = np.asarray(gather_to_host(V_op.restrict(W0_op).values))
    model = static_modes(W0 - Vw, W0_op.full_rows)
    lo, hi = int(meta.b_id_0), int(meta.b_id_3)
    tail = sigma_high_band_modes_reference(
        fit=model, V_wedge=Vw, config=config, meta=meta, wfn=wfn, sym=sym,
        band_slices=band_slices, mesh_xy=mesh_xy, print_fn=print_fn, static_only=True,
        band_range=(lo, hi))
    coh_h = static_tail_values(tail)[tail["star_of"]]                 # (nk, nb)
    nb = hi - lo
    if tuple(sig_coh.shape[-2:]) != (nb, nb) or int(sig_coh.shape[0]) != coh_h.shape[0]:
        raise ValueError(f"GATE sigma_high_band_coh_shape: Σ_COH {tuple(sig_coh.shape)}, "
                         f"complement {coh_h.shape}")
    idx = jnp.arange(nb)
    out = sig_coh.at[:, idx, idx].add(jnp.asarray(coh_h, sig_coh.dtype))
    if jax.process_index() == 0:
        path = os.path.join(getattr(config, "input_dir", "") or ".", "sigma_high_band.dat")
        with open(path, "w") as fh:
            fh.write("# sigma_high_band COHSEX Coulomb-hole complement COH_H (static modes of "
                     "W_c(0), excluded bands)\n# k  band  Re COH_H(eV)  Im COH_H(eV)\n")
            for k in range(coh_h.shape[0]):
                for n in range(nb):
                    fh.write(f"{k:4d} {lo + n + 1:5d} {coh_h[k, n].real * RYD_TO_EV:12.6f} "
                             f"{coh_h[k, n].imag * RYD_TO_EV:12.6f}\n")
        print_fn(f"  sigma_high_band: COH_H on bands {lo + 1}-{hi}: Re in "
                 f"[{coh_h.real.min() * RYD_TO_EV:.4f}, {coh_h.real.max() * RYD_TO_EV:.4f}] eV; "
                 f"wrote {path}")
    return out


# ═══════════════════════════════════════════════════════════════════════
#  T3 in a run (THEORY_ADDENDUM §7, the production route): (X7) entries, the
#  points and ξ of ``gw.complement_green``, G between ξ streamed as Chebyshev
#  moments and contracted at once (no G^l is stored):
#
#  A_l(e, a) = Σ_ℓ coef_{l,k'_e,ℓ} χ_{e,a}† (μ_ℓ(k'_e) ∘ W̃^l_{r_e}) χ_{e,a},
#  χ_{e,a}(νσ) = e^{i(k − k')·r_ν} û_{akσ}(r_ν),   μ_ℓ(k') = (QS_{k'})† T_ℓ(Ĥ_{k'}) (QS_{k'}),
#  S_{k'} = {ξ_{ν,k'} e_σ}.  Cost: ⌊(p+1)/2⌋ N_ξ·ns H-applications per k'.
# ═══════════════════════════════════════════════════════════════════════

def _t3_consume(carry, ell, mu):
    """``chebyshev_moments`` consumer: fold μ_ℓ (nk, X, X) into A (n_tau, n_e, n_a)."""
    A, chi, Wall, coef, e_kt, e_r, ns = carry
    cl = lax.dynamic_index_in_dim(coef, ell, axis=2, keepdims=False)      # (n_tau, nk)
    nsp = ns.shape[0]
    nx = Wall.shape[-1]

    def body(e, A):
        # q_la = Σ_{νσ,ν'σ'} conj(χ_aνσ) μ_{νσ,ν'σ'} W̃^l_{νν'} χ_aν'σ' = Σ_{νν'} W̃^l_{νν'} B_{νν'a},
        # B_{νν'a} = Σ_{σσ'} conj(χ_aνσ) μ_{νσ,ν'σ'} χ_aν'σ' (spin sum first: B is n_a n_ξ², not
        # the n_τ (n_ξ ns)² Hadamard product, and no ns-repeated W̃), then a GEMM batched over ν
        # (one skinny K = n_ξ² GEMM ran ~1.3x slower).  PA 2026-12-11: 2.5 vs 4.7 ms per entry.
        mu4 = mu[e_kt[e]].reshape(nx, nsp, nx, nsp)                         # (ν, σ, ν', σ')
        c = jnp.transpose(chi[e].reshape(-1, nx, nsp), (1, 2, 0))           # (ν, σ, a)
        cc = jnp.conj(c)
        B = sum(cc[:, s, None, :] * mu4[:, s, :, t, None] * c[None, :, t, :]
                for s in range(nsp) for t in range(nsp))                     # (ν, ν', a)
        q = jnp.einsum("lvw,vwa->vla", Wall[e_r[e]], B).sum(axis=0)          # (n_tau, n_a)
        return A.at[:, e, :].add(cl[:, e_kt[e]][:, None] * q)

    A = lax.fori_loop(0, A.shape[1], body, A)
    return A, chi, Wall, coef, e_kt, e_r, ns


@jax.jit
def _t3_contract_stored(G, chi, Wall, e_kt, e_r):
    """``A (n_tau, n_e, n_a)`` from stored G^l (``(n_tau, nk, X, X)``, the mesh route):
    A_l(e, a) = χ_{e,a}† (G^l_{k'_e} ∘ W̃^l_{r_e}) χ_{e,a}."""
    nsp = G.shape[-1] // Wall.shape[-1]

    def one(e):
        W = jnp.repeat(jnp.repeat(Wall[e_r[e]], nsp, axis=-2), nsp, axis=-1)
        return jnp.einsum("ax,lxy,ay->la", jnp.conj(chi[e]), G[:, e_kt[e]] * W, chi[e])

    return jnp.moveaxis(lax.map(one, jnp.arange(chi.shape[0])), 0, 1)


_PER_K_ARRAYS = ("T", "Gx", "Gy", "Gz", "Z", "mask", "psi_L", "e_L", "lam_star", "a", "b")


def k_subset_context(ctx, kidx):
    """K's high-band context restricted to the k rows ``kidx`` (absolute, kept in ``k_rows``).

    Per-k operands (H, sphere, retained block, interval) are sliced; ``V_scf``, the
    nonlocal coupling and the union sphere transform are shared.  Lets the T3
    Green be built and contracted k' chunk by chunk (bounded memory, every k'
    applied once)."""
    kidx = np.asarray(kidx)
    sub = {k: v for k, v in ctx.items() if not str(k).startswith("_mom")}
    if "arr" in ctx:
        arr = dict(ctx["arr"])
        for name in _PER_K_ARRAYS:
            if name in arr:
                arr[name] = arr[name][kidx]
        sub["arr"] = arr
    sub["nk"] = int(kidx.size)
    sub["k_rows"] = np.asarray(ctx.get("k_rows", np.arange(int(ctx.get("nk", kidx.max() + 1)))))[kidx]
    return sub


# ── layout L1 bodies of the T3 route: per-k arrays on their k row's device ──
# (``gw.screening_compressed._rows_fn``: a shard_map over every mesh device with
# the k rows block-distributed, or the plain body on one device)

def _t3_gbox_body(g, flat, *, grid, axes):
    """ĝ_jq(r) of every wedge row on the box: ``g[ir] (K, D)`` -> ``(K, N_r)`` (replicated)."""
    n = int(np.prod(grid))
    return [scatter_to_box(gi, fi, grid).reshape(gi.shape[0], n) for gi, fi in zip(g, flat)]


def _t3_ubox_body(psi, flat, *, grid, axes):
    """û_{a k σ}(r) of the local k rows: ``psi (nloc, n_a, ns, ngk)`` -> ``(nloc, n_a ns, N_r)``."""
    n = int(np.prod(grid))
    return jax.vmap(lambda p, f: scatter_to_box(p, f, grid).reshape(-1, n))(psi, flat)


def _t3_sketch_body(ubox, gbox, phase, gam, r1, r2, *, axes):
    """(C1) sketch rows of the local source-k entries, per (row, k) and draw s:
    gam_s [sum_j g_j(r1_s) e^{iG0.r} ĝ*_j(r)] [sum_a conj(û_ak(r2_s)) û_ak(r)] —
    both factors are kernels at random points, invariant under rotations of the modes
    and of the window bands (degenerate multiplets: their gauge differs between a
    resident and a distributed context).  ``(nrows, nloc, n_draw, N_r)``; with ``axes``
    the box columns are traded for the k rows (all-to-all) -> ``(nrows nk n_draw, N_r/P)``
    in entry order."""
    out = []
    for ir, g in enumerate(gbox):
        def one(x, g=g):
            ph, gm, a1, a2, u = x
            w1 = gm[:, None] * jnp.swapaxes(g[:, a1], 0, 1)                   # (n_draw, K)
            w2 = jnp.conj(jnp.swapaxes(u[:, a2], 0, 1))                       # (n_draw, n_a ns)
            return (w1 @ (ph[None, :] * jnp.conj(g))) * (w2 @ u)
        out.append(lax.map(one, (phase[:, ir], gam[:, ir], r1[:, ir], r2[:, ir], ubox)))
    sk = jnp.stack(out)
    if axes:
        sk = lax.all_to_all(sk, axes, 3, 1, tiled=True)
    return sk.reshape(-1, sk.shape[-1])


def _t3_permute_rows(x, src, mesh):
    """Row k' of the result = row ``src[k']`` of the k-row array ``x`` (a ring
    permutation between devices on a mesh, K4's ``_permute_rows_fn``)."""
    if mesh is None:
        return x[jnp.asarray(src)]
    from . import high_band_response as hbr
    from jax.sharding import PartitionSpec as P
    return hbr._permute_rows_fn(mesh)(x, hbr._mesh_put(np.asarray(src, np.int32), mesh, P()))


def _t3_fit_body(gbox, phase_t, ubox_t, pts, flat, mask, *, grid, ns, rcond, axes):
    """(C2) ξ per local k' and its sources ξ_ν e_σ on the k' sphere: the products of the
    entries (row ir, k) targeting k' are ``e^{iG0.r} ĝ*_ir`` x ``û_k`` (``phase_t (nloc, nrows,
    N_r)``, ``ubox_t (nrows, nloc, n_a ns, N_r)``).  Returns ``(nloc, N_xi ns, ns, ngk)``."""
    from .complement_green import fit_interpolating_vectors
    n_xi = int(pts.shape[0])

    def one(x):
        ph, u, fl, m = x
        Xi = fit_interpolating_vectors([(ph[ir][None, :] * jnp.conj(g)).T for ir, g in enumerate(gbox)],
                                       [u[ir].T for ir in range(len(gbox))], pts, rcond=rcond)
        src = gather_from_box(Xi.T.reshape((n_xi,) + tuple(grid)), fl, grid, m)
        Sk = jnp.zeros((n_xi, ns, ns, src.shape[-1]), jnp.complex128)
        for sgm in range(ns):
            Sk = Sk.at[:, sgm, sgm, :].set(src)
        return Sk.reshape(n_xi * ns, ns, -1)
    return lax.map(one, (phase_t, jnp.moveaxis(ubox_t, 0, 1), flat, mask))


def _t3_wall_body(gbox, pts, qph, omega, tau, *, axes):
    """(T3-3) ``W̃^l (nrows, n_tau, N_xi, N_xi)`` of every wedge row (replicated)."""
    return jnp.stack([t3_w_tilde(g[:, pts] * ph[None], om, tau)[0]
                      for g, ph, om in zip(gbox, qph, omega)])


def _t3_chi_body(ubox_t, pts, ph_e, *, ns, axes):
    """χ_{e,a}(νσ) = e^{i(k − k')·r_ν} û_{akσ}(r_ν) of the local k' entries:
    ``ubox_t (nrows, nloc, n_a ns, N_r)``, ``ph_e (nloc, nrows, N_xi)`` ->
    ``(nrows, nloc, n_a, N_xi ns)`` ((ν, σ) columns)."""
    nrows, nloc = ubox_t.shape[:2]
    u = ubox_t[:, :, :, pts].reshape(nrows, nloc, -1, ns, pts.shape[0])
    u = u * jnp.moveaxis(ph_e, 0, 1)[:, :, None, None, :]
    return jnp.swapaxes(u, 3, 4).reshape(nrows, nloc, u.shape[2], -1)


def _slice_rows_body(x, *, j0, j1, axis, axes):
    return lax.slice_in_dim(x, j0, j1, axis=axis)


def _t3_row_chunk(x, mesh, j0, j1, code):
    """Local k' rows ``j0:j1`` of every device of a k'-sharded array (axis 0 ``K`` or 1 ``C1``):
    a sub-array whose row ``d (j1 - j0) + i`` is global row ``d nloc + j0 + i`` (no transfer)."""
    from . import screening_compressed as scm
    return scm._rows_fn(_slice_rows_body, mesh, (code,), code, j0=int(j0), j1=int(j1),
                        axis=0 if code == "K" else 1)(x)


def _t3_row_chunk_context(ctx, mesh, j0, j1):
    """K's high-band context restricted to the local k' rows ``j0:j1`` of every device (the
    distributed-context form :func:`_t3_row_chunk` indexes); executables shared with ``ctx``."""
    from . import high_band_response as hbr
    nkp, rows, rep = hbr._mesh_operands(ctx, mesh)
    nd = int(mesh.devices.size)
    arr = {k: _t3_row_chunk(v, mesh, j0, j1, "K") for k, v in rows.items()}
    arr.update(V_scf=rep["V_scf"], vnl_E=rep["vnl_E"])
    # every scalar / static key of the parent (n_L, n_occ, route keys, transforms, ...);
    # per-row data, host tables and caches are the chunk's own
    sub = {k: v for k, v in ctx.items() if not str(k).startswith("_")
           and k not in ("arr", "host", "diagnostics", "dense_diag")}
    sub.update(arr=arr, nk=nd * (j1 - j0), nk_pad=nd * (j1 - j0), sharded=True, mesh=mesh)
    nloc = int(nkp) // nd                                 # host tables of the chunk's rows
    kt = (np.arange(nd)[:, None] * nloc + np.arange(j0, j1)[None, :]).ravel()
    kt = np.minimum(kt, int(ctx["nk"]) - 1)
    sub["host"] = {key: np.asarray(hbr._host(ctx, key))[kt]
                   for key in ("a", "b", "e_L", "e_occ", "mask", "Gx", "Gy", "Gz")}
    sub["kvecs"] = np.asarray(ctx["kvecs"])[kt]
    sub["_mom_exec"] = ctx.setdefault("_mom_exec", {})
    sub["_mom_plans"] = ctx.setdefault("_mom_plans", {})
    return sub


def _t3_contract_body(G, chi, Wall, *, axes):
    """``A (n_tau, nrows, nloc, n_a)`` of the local k' entries from stored G^l
    (``(n_tau, nloc, X, X)``): A_l(e, a) = χ_{e,a}† (G^l_{k'_e} ∘ W̃^l_{r_e}) χ_{e,a}."""
    nsp = G.shape[-1] // Wall.shape[-1]
    nrows, nloc = chi.shape[:2]

    def one(i):
        ir, kt = i // nloc, i % nloc
        W = jnp.repeat(jnp.repeat(Wall[ir], nsp, axis=-2), nsp, axis=-1)
        c = chi[ir, kt]
        return jnp.einsum("ax,lxy,ay->la", jnp.conj(c), G[:, kt] * W, c)
    A = lax.map(one, jnp.arange(nrows * nloc))                          # (nrows nloc, n_tau, n_a)
    return jnp.moveaxis(A.reshape((nrows, nloc) + A.shape[1:]), 2, 0)


def sigma_high_band_t3(*, fit, V_wedge, config, meta, wfn, sym, band_slices, mesh_xy,
                       xi_ratio=3.0, print_fn=print, e_margin_ry=0.05, rcond=1e-12,
                       vector_batch=16, seed=0, rel_tol=1e-10, green="auto",
                       green_bytes=24e9):
    """T3 Σ^H (§7) for every Σ-window state at every k: returns the elementwise-kind tail.

    Points: QRCP of a sketch of the products e^{iG₀·r} ĝ*_j(r) û_{aσ}(r) over every
    (row, k) entry, ``N_ξ = round(xi_ratio · N_μ)``; ξ per k' by
    ``complement_green.fit_interpolating_vectors``; the Laplace rule and per-node
    Chebyshev rows of the reference elementwise route; the mode model gives
    W̃^l_r = Σ_j (Ω_j/2) e^{−τ_l Ω_j} g̃_j g̃_j†.  Returns a dict with ``A (n_out,
    n_a, n_tau)``, ``tau``, ``alpha``, ``e_ref``, the star map and cost figures.
    """
    import time
    from .complement_green import point_phase, product_points
    st = _tail_setup(fit=fit, V_wedge=V_wedge, config=config, meta=meta, wfn=wfn, sym=sym,
                     band_slices=band_slices, mesh_xy=mesh_xy, print_fn=print_fn,
                     e_margin_ry=e_margin_ry, rcond=rcond, static_only=False,
                     band_range=None, vector_batch=vector_batch, label="T3",
                     distributed=mesh_xy is not None and int(mesh_xy.devices.size) > 1)
    hbr, ctx, nk, rows, entries = st["hbr"], st["ctx"], st["nk"], st["rows"], st["entries"]
    grid, flat, mask, psi = st["grid"], st["flat"], st["mask"], st["psi"]
    n_a, ns, a_k, b_k, e_qp = st["n_a"], st["ns"], st["a_k"], st["b_k"], st["e_qp"]
    kvecs, star_of, E_max, om_min = st["kvecs"], st["star_of"], st["E_max"], st["om_min"]
    prof = {"setup (fields, H context, gates)": time.perf_counter() - st["t0"]}
    t0 = time.perf_counter()

    def lap(name, *arrays):
        nonlocal t0
        for a in arrays:
            jax.block_until_ready(a)
        prof[name] = prof.get(name, 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()

    n_r = int(np.prod(grid))
    n_xi = int(round(float(xi_ratio) * int(meta.n_rmu)))
    if not 0 < n_xi <= n_r:
        raise ValueError(f"GATE sigma_high_band_xi: N_xi = {n_xi} outside (0, {n_r}]")
    # Laplace rule (valid Ω only: every mode is a pole) and per-node Chebyshev rows per k'
    E_min = float(e_qp.min()) - float(e_margin_ry)
    om_max = max(float(r["omega"].max()) for r in rows if r["K"])
    x_min = float(a_k.min()) + om_min - E_max
    x_max = float(b_k.max()) + om_max - E_min
    tau, alpha, _ = tail_laplace_rule(x_min, x_max, rel_tol=rel_tol)
    e_ref = E_max
    rows_c = [node_coefficients(a_k[t], b_k[t], tau, alpha, e_ref, om_min, x_min,
                                rel_tol=rel_tol) for t in range(nk)]
    p1 = max(c.shape[-1] for c in rows_c)
    coef = jnp.asarray(np.stack([np.pad(c, ((0, 0), (0, p1 - c.shape[-1]))) for c in rows_c], 1))
    lap("Laplace rule + Chebyshev rows (host)", coef)
    # box functions; layout L1 on a mesh: every per-k array on its k row's device
    # (k rows block-distributed over all devices), modes / points replicated
    from . import screening_compressed as scm
    multi = mesh_xy is not None and int(getattr(mesh_xy, "devices", np.zeros(1)).size) > 1
    mesh = mesh_xy if multi else None
    put = lambda x, code="R": scm._put(x, mesh, code)
    nrows = len(rows)
    src_k = np.full((nrows, nk), -1, np.int64)        # src_k[ir, k'] = k of the entry (ir, k) -> k'
    ph_src = np.zeros((nk, nrows, n_r), np.complex128)  # e^{iG0.r} of the entry (ir, k), by k
    for ir, k, kt, g0 in entries:
        src_k[ir, kt] = k
        ph_src[k, ir] = np.asarray(umklapp_phase(g0, grid)).reshape(n_r)
    if (src_k < 0).any() or len(entries) != nrows * nk:
        raise ValueError("sigma_high_band_t3: the (row, k) entries are not one per row and k")
    gbox = scm._rows_fn(_t3_gbox_body, mesh, ("R", "R"), "R", grid=tuple(grid))(
        [put(np.asarray(r["g"])) for r in rows], [put(np.asarray(r["flat"])) for r in rows])
    ubox = scm._rows_fn(_t3_ubox_body, mesh, ("K", "K"), "K", grid=tuple(grid))(
        psi, put(np.asarray(flat), "K"))                                     # (nk, n_a ns, N_r)
    lap("box functions (g, u, umklapp phases)", gbox, ubox)
    # (C1) points from a sketch of every entry's products (entry order, the pre-L1 draws)
    key = np.random.default_rng(seed)
    n_draw = max(2, -(-2 * n_xi // len(entries)))
    gam = np.empty((nk, nrows, n_draw), np.complex128)
    r12 = np.empty((2, nk, nrows, n_draw), np.int64)
    for ir, k, kt, g0 in entries:
        gam[k, ir] = key.normal(size=n_draw) + 1j * key.normal(size=n_draw)
        r12[:, k, ir] = key.integers(0, n_r, (2, n_draw))
    skT = scm._rows_fn(_t3_sketch_body, mesh, ("K", "R", "K", "K", "K", "K"), "C1")(
        ubox, gbox, put(ph_src, "K"), put(gam, "K"), put(r12[0], "K"), put(r12[1], "K"))
    lap("sketch")
    from .complement_green import box_point_orbits
    orbit = None if sym is None else box_point_orbits(sym, grid)      # orbit-closed points
    pts = product_points(skT, n_xi, mesh=mesh, orbit=orbit)
    n_xi = len(pts)
    del skT
    lap("points (pivoted QR)")
    # (C2) ξ per k' and the sources ξ_ν e_σ on each k' sphere: row k' of ubox_t[ir] holds û_k
    # of the entry (ir, k) targeting k' (a ring permutation of the k rows on a mesh)
    X = n_xi * ns
    ubox_t = jnp.stack([_t3_permute_rows(ubox, src_k[ir], mesh) for ir in range(nrows)])
    del ubox
    S = scm._rows_fn(_t3_fit_body, mesh, ("R", "K", "C1", "R", "K", "K"), "K", grid=tuple(grid),
                     ns=ns, rcond=float(rcond))(
        gbox, put(ph_src[src_k.T, np.arange(nrows)[None, :]], "K"), ubox_t, put(pts),
        put(np.asarray(flat), "K"), put(np.asarray(mask), "K"))              # (nk, X, ns, ngk)
    lap("xi fit + sources per k'", S)
    # W̃^l per row at the points, χ per entry ((row, k') order, k' on its device)
    Wall = scm._rows_fn(_t3_wall_body, mesh, ("R", "R", "R", "R", "R"), "R")(
        gbox, put(pts), [put(point_phase(r["q"], pts, grid)) for r in rows],
        [put(r["omega"]) for r in rows], put(tau))
    del gbox
    ph_k = point_phase(kvecs, pts, grid)                                     # (nk, n_xi)
    if mesh is None:
        ph_k = jnp.asarray(ph_k)
        ph_e = jnp.stack([ph_k[src_k[ir]] * jnp.conj(ph_k) for ir in range(nrows)], 1)
    else:
        ph_e = put(np.stack([ph_k[src_k[ir]] * np.conj(ph_k) for ir in range(nrows)], 1), "K")
    chi_t = scm._rows_fn(_t3_chi_body, mesh, ("C1", "R", "K"), "C1", ns=ns)(
        ubox_t, put(pts), ph_e)                                              # (nrows, nk, n_a, X)
    del ubox_t
    lap("W~ (modes at the points) + chi", Wall, chi_t)
    e_kt = jnp.asarray([ent[2] for ent in entries], jnp.int32)
    e_r = jnp.asarray([ent[0] for ent in entries], jnp.int32)
    route = ("stored" if multi else "chunked") if green == "auto" else str(green)
    if multi and route != "stored":
        raise ValueError(f"sigma_high_band_t3: layout L1 (more than one device) serves the "
                         f"stored route (k' rows of G^l on their devices), got {route!r}")
    chi = None if multi else chi_t[e_r, e_kt]                               # entry order
    if route == "chunked":
        n_chunk = max(1, min(nk, int(float(green_bytes) // (16.0 * len(tau) * X * X))))
        A_e = np.zeros((len(tau), len(entries), n_a), np.complex128)
        ekt = np.asarray(e_kt)
        for c0 in range(0, nk, n_chunk):
            kidx = np.arange(c0, min(nk, c0 + n_chunk))
            sel = np.flatnonzero((ekt >= kidx[0]) & (ekt <= kidx[-1]))
            if sel.size == 0:
                continue
            G = hbr.chebyshev_moments_high(k_subset_context(ctx, kidx), S[kidx],
                                           coef=coef[:, kidx], gram=True)
            A_e[:, sel, :] = np.asarray(_t3_contract_stored(
                jnp.asarray(G), chi[sel], Wall, jnp.asarray(ekt[sel] - kidx[0], jnp.int32),
                e_r[sel]))
            del G
    elif route == "stored" and multi:
        # L1: G^l (n_tau, k', X, X) with its k' rows on their devices; each device contracts
        # the entries targeting its own k' (no G^l element leaves its device).  The local
        # rows go in chunks of c per device (every device its j-th..(j+c)-th row at once):
        # G^l per device n_tau c X^2 <= green_bytes / P (the one-device chunk budget, split).
        nd = int(mesh.devices.size)
        nloc = nk // nd
        # the one-device G budget split over the devices: per-rank memory falls with P
        c = max(1, min(nloc, int(float(green_bytes) / nd // (16.0 * len(tau) * X * X))))
        contract = scm._rows_fn(_t3_contract_body, mesh, ("C1", "C1", "R"), "C2")
        A_t = np.zeros((len(tau), nrows, nk, n_a), np.complex128)
        for j0 in range(0, nloc, c):
            j1 = min(nloc, j0 + c)
            sub = ctx if c == nloc else _t3_row_chunk_context(ctx, mesh, j0, j1)
            one = c == nloc
            kt = (np.arange(nd)[:, None] * nloc + np.arange(j0, j1)[None, :]).ravel()
            G = hbr.chebyshev_moments_high(                   # coef: host rows (K's contract)
                sub, S if one else _t3_row_chunk(S, mesh, j0, j1, "K"),
                coef=np.asarray(coef)[:, kt], gram=True, mesh=mesh, source_axes=())
            A_c = scm._host(contract(G, chi_t if one else _t3_row_chunk(chi_t, mesh, j0, j1, "C1"),
                                     Wall))
            del G
            A_t[:, :, kt, :] = A_c                           # sub row d c + i = k' d nloc + j0 + i
        A_e = np.zeros((len(tau), len(entries), n_a), np.complex128)
        for e, (ir, k, kt, g0) in enumerate(entries):
            A_e[:, e, :] = A_t[:, ir, kt, :]
    elif route == "stored":
        G = hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True)        # (n_tau, nk, X, X)
        A_e = np.asarray(_t3_contract_stored(jnp.asarray(G), chi, Wall, e_kt, e_r))
        del G
    elif route == "stream":
        A0 = jnp.zeros((len(tau), len(entries), n_a), jnp.complex128)
        carry = hbr.chebyshev_moments_high(
            ctx, S, n_moments=p1, gram=True, consume=_t3_consume,
            init=(A0, chi, Wall, coef, e_kt, e_r, jnp.zeros(ns)))
        A_e = np.asarray(carry[0])                                           # (n_tau, n_e, n_a)
    else:
        raise ValueError(f"sigma_high_band_t3: green must be auto | chunked | stream | stored, "
                         f"got {green!r}")
    lap(f"G between xi ({route}: moments + contraction)")
    n_apply = (p1 // 2) * nk * X
    # (X7) assembly
    n_out = int(star_of.max()) + 1
    star_size = np.bincount(star_of)
    A = np.zeros((n_out, n_a, len(tau)), np.complex128)
    for e, (ir, k, kt, g0) in enumerate(entries):
        Ae = multiplet_mean(np.moveaxis(A_e[:, e, :], 0, -1)[None], e_qp[k][None])[0]
        A[int(star_of[k])] += float(rows[ir]["m"]) / float(star_size[star_of[k]]) * Ae
    lap("(X7) assembly (host)")
    wall = time.perf_counter() - st["t0"]
    from .screening_compressed import _digest
    msg = (f"sigma_high_band (T3, {route} G): N_xi {n_xi} ({xi_ratio:g} N_mu), X {X}, "
           f"points {_digest(pts)}, "
           f"{len(tau)} Laplace nodes, degree {p1 - 1}, {len(entries)} entries, "
           f"{n_apply} H-applications, total {wall:.1f} s; "
           + "; ".join(f"{k} {v:.1f} s" for k, v in prof.items()))
    log.info(msg)
    print_fn("  " + msg)
    return dict(kind="t3", A=A, tau=tau, alpha=alpha, e_ref=e_ref, nk=nk, star_of=star_of,
                lo=st["lo"], hi=st["hi"], n_apply=n_apply, wall_s=wall, n_xi=n_xi, n_out=n_out,
                profile=prof)


def t3_on_shell(tail, efermi_ry, *, eta):
    """The duck-typed head object of a T3 tail (``OnShellSigma.with_head``), as
    :func:`high_band_on_shell`: each k reads its star's Σ^H at its own energies."""
    from types import SimpleNamespace
    star_of = tail["star_of"]

    def on_shell(omega_kn_ry):
        E_abs = np.asarray(omega_kn_ry, np.float64) + float(efermi_ry)
        rep = np.array([np.flatnonzero(star_of == s)[0] for s in range(tail["n_out"])])
        val, der = evaluate_on_shell(tail["A"][:, :, None, :], np.zeros(tail["A"].shape[:2] + (1,)),
                                     tail["tau"], tail["alpha"], E_abs[rep][:, :, None],
                                     e0=tail["e_ref"], eta=eta, nk=tail["nk"])
        return val[star_of][:, :, 0], der[star_of][:, :, 0]

    return SimpleNamespace(on_shell=on_shell)
