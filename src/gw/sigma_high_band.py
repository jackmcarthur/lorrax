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
#  Box conventions (one owner for both routes, so they are the same sum):
#    φ(r)  = Σ_G u(G) e^{iG·r}            (inverse transform, norm='forward')
#    f̃(G) = (1/N) Σ_r f(r) e^{−iG·r}     (forward transform, norm='forward')
#  so ρ̃_ah(G) = f̃[φ_a φ*_h e^{iG₀·r}](G) is the dimensionless pair
#  convolution of unit-normalised coefficient vectors that V = Z†vZ with
#  v = 8π/(Ω|q+G|²) expects (BerkeleyGW's M_nm(G)).
# ═══════════════════════════════════════════════════════════════════════

def _plan(grid, sign):
    from common.fourier_plan import LocalFourierPlan
    return LocalFourierPlan(tuple(int(n) for n in grid), (-3, -2, -1), sign=sign,
                            norm="forward")


def scatter_to_box(coef, flat_idx, grid):
    """``(…, nG)`` sphere coefficients -> ``(…, *grid)`` box function φ(r).

    ``flat_idx (nG,)`` int: each sphere G's flat box index (G mod N, C order);
    pad slots must carry zero coefficients (``.add`` keeps them harmless).
    """
    n = int(np.prod(grid))
    lead = coef.shape[:-1]
    box = jnp.zeros(lead + (n,), dtype=jnp.complex128).at[..., flat_idx].add(coef)
    return _plan(grid, +1)(box.reshape(lead + tuple(grid)))


def gather_from_box(f_box, flat_idx, grid, mask=None):
    """``(…, *grid)`` f(r) -> ``(…, nG)`` f̃(G) at the sphere's flat indices."""
    lead = f_box.shape[:-3]
    ft = _plan(grid, -1)(f_box.astype(jnp.complex128)).reshape(lead + (-1,))
    out = ft[..., flat_idx]
    return out if mask is None else out * mask


def umklapp_phase(G0, grid):
    """``e^{iG₀·r}`` on the box, ``G0 (3,)`` int Miller (crystal) components."""
    axes = [np.arange(int(n)) / float(n) for n in grid]
    rr = np.meshgrid(*axes, indexing="ij")
    arg = 2.0 * np.pi * sum(float(G0[i]) * rr[i] for i in range(3))
    return jnp.asarray(np.exp(1j * arg))


def coulomb_dual_basis(Z, v, *, rcond=1e-12):
    """(X3) T1 dual coefficients ``Ẑ = diag(v) Z V⁺`` with ``V = Z† diag(v) Z``.

    ``Z (D, N_b)`` ζ̃_q on the density sphere at q, ``v (D,)`` v(q+G) (Ry, 1/Ω
    inside, 0 at q+G = 0).  ``c = Ẑ† ρ̃`` is then the Coulomb-metric fit
    ``V⁻¹ Z† v ρ̃`` (X2).  V⁺ is the eigen-pseudo-inverse with relative cutoff
    ``rcond`` (V_q=0 has no head, so it can be singular along a constant).
    Returns ``(Ẑ (D, N_b), V (N_b, N_b))``.
    """
    from distrib_la import eigh_local
    Z = jnp.asarray(Z)
    vZ = jnp.asarray(v)[:, None] * Z
    V = jnp.conj(Z).T @ vZ
    V = 0.5 * (V + jnp.conj(V).T)
    w, U = eigh_local(V)
    keep = w > rcond * jnp.max(w)
    winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    Vp = (U * winv[None, :]) @ jnp.conj(U).T
    return vZ @ Vp, V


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

def tail_laplace_rule(x_min, x_max, *, rel_tol=1e-9, max_nodes=64):
    """(X4) ``1/x ≈ Σ_j α_j e^{−τ_j x}`` on ``[x_min, x_max]`` Ry, x_min > 0.

    Owner: ``minimax_screening.solve_laplace_minimax_interval`` (the χ0 rule's
    planner).  Its target is absolute on 1/x; ``rel_tol`` is relative to
    1/x_min, the largest value of the kernel on the interval.

    Returns ``(tau, alpha, max_abs_err)``, float64 ``(n_tau,)``.
    """
    if not (x_max > x_min > 0.0):
        raise ValueError(
            f"GATE sigma_high_band_noncrossing: got x in [{x_min:.6g}, {x_max:.6g}] Ry; "
            "want 0 < x_min < x_max (every excluded band above every evaluation "
            "energy); fix: raise the retained band count or lower the evaluation window")
    from .minimax_screening import solve_laplace_minimax_interval
    rule = solve_laplace_minimax_interval(
        float(x_min), float(x_max), target_error=float(rel_tol) / float(x_min),
        max_nodes=int(max_nodes))
    return (np.asarray(rule.tau, np.float64), np.asarray(rule.alpha, np.float64),
            float(rule.max_error))


# ═══════════════════════════════════════════════════════════════════════
#  (X5) band-free node amplitudes for one (k, q)
# ═══════════════════════════════════════════════════════════════════════

def node_amplitudes(S, apply_exp: Callable, model, tau):
    """(X5) the node amplitudes ``A_{a,j}`` and closure ``C_a`` of one (k, q).

    Parameters
    ----------
    S : complex ``(n_a, N_b, *vec)`` — the Q-projected sources s_{aβ} (X3) on
        the orbital sphere at k − q.
    apply_exp : callable ``X (m, *vec) -> (n_tau, m, *vec)`` —
        ``Q e^{−τ_j (H − E₀)} Q X`` for every node j (Chebyshev on the lifted
        H in production, a dense stub in tests).
    model : tuple ``(Omega, R, W_inv)`` each ``(N_b, N_b)`` at this q.
    tau : float ``(n_tau,)``.

    Returns
    -------
    A : complex ``(n_a, n_tau)``;  C : complex ``(n_a,)`` (the ½ is included).
    """
    Om, R, Wi = model
    n_a, n_b = S.shape[:2]
    vec_axes = tuple(range(2, S.ndim))
    Y = apply_exp(S.reshape((n_a * n_b,) + S.shape[2:]))
    Y = Y.reshape((Y.shape[0], n_a, n_b) + S.shape[2:])
    Sc = jnp.conj(S)
    ax = "".join("xyzw"[i] for i in range(len(vec_axes)))
    gam = jnp.einsum(f"ab{ax},jac{ax}->jabc", Sc, Y)                    # (n_tau, n_a, N_b, N_b)
    g0 = jnp.einsum(f"ab{ax},ac{ax}->abc", Sc, S)                       # (n_a, N_b, N_b)
    phase = R[None] * jnp.exp(-jnp.asarray(tau)[:, None, None] * Om[None])
    A = jnp.einsum("jbc,jabc->aj", phase, gam)
    C = 0.5 * jnp.einsum("bc,abc->a", Wi, g0)
    return A, C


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
