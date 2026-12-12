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


def _herm_pinv_power(M, power, rcond):
    """``M^power`` on the eigen-range of Hermitian PSD ``M`` (relative cutoff ``rcond``)."""
    from distrib_la import eigh_local
    M = 0.5 * (M + jnp.conj(M).T)
    w, U = eigh_local(M)
    keep = w > rcond * jnp.max(w)
    wp = jnp.where(keep, jnp.where(keep, w, 1.0) ** power, 0.0)
    return (U * wp[None, :]) @ jnp.conj(U).T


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
        return Z @ _herm_pinv_power(jnp.conj(Z).T @ Z, -1.0, rcond), V
    if metric == "coulomb":
        return vZ @ _herm_pinv_power(V, -1.0, rcond), V
    if metric == "coulomb_orthonormal":
        return vZ @ _herm_pinv_power(V, -0.5, rcond), V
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
    Vm = _herm_pinv_power(jnp.asarray(V), -0.5, rcond)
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
    ⌈(p+1)/2⌉ applications of H per source (p the coefficient degree).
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
    coef = jnp.asarray(coef, jnp.complex128)
    nk, n_a, n_b = S.shape[:3]
    vec = S.shape[3:]
    ax = "".join("uvwxyz"[i] for i in range(len(vec)))
    nd = S.ndim
    p1 = int(coef.shape[-1])
    n_half = max(1, -(-p1 // 2))               # V_0..V_n_half give μ_0..μ_{2 n_half − 1} ⊇ μ_0..μ_p
    coef = jnp.pad(coef, ((0, 0), (0, 0), (0, 2 * n_half - p1)))
    a = jnp.asarray(a, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    shp = (nk,) + (1,) * (nd - 1)
    center = (0.5 * (a + b)).reshape(shp)
    half = 0.5 * (b - a)
    inv_half = jnp.where(half > 0, 1.0 / jnp.where(half > 0, half, 1.0), 0.0).reshape(shp)

    def scaled(X):
        Y = apply_H(X.reshape((nk, n_a * n_b) + vec)).reshape(X.shape)
        return (Y - center * X) * inv_half

    def gram(X, Y):
        return jnp.einsum(f"kab{ax},kac{ax}->kabc", jnp.conj(X), Y)

    def contract(mu, ell):
        cl = lax.dynamic_index_in_dim(coef, ell, axis=2, keepdims=False)     # (n_tau, nk)
        return jnp.einsum("jk,jbc,kabc->kaj", cl, F, mu)

    mu0 = gram(S, S)
    V1 = scaled(S)
    mu1 = gram(S, V1)
    A = contract(mu0, 0) + contract(mu1, 1)

    def body(ell, carry):
        Vm, Vl, A = carry                       # V_{ℓ-1}, V_ℓ
        Vp = 2.0 * scaled(Vl) - Vm
        A = A + contract(2.0 * gram(Vl, Vl) - mu0, 2 * ell)
        A = A + contract(2.0 * gram(Vp, Vl) - mu1, 2 * ell + 1)
        return Vl, Vp, A

    if n_half >= 2:
        _, _, A = lax.fori_loop(1, n_half, body, (S, V1, A))
    C = 0.5 * jnp.einsum("bc,kabc->ka", jnp.asarray(W_inv), mu0)
    return A, C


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
    ⌈(degree+1)/2⌉ applications of H per source.

    Parameters
    ----------
    S : complex ``(nk, n_s, *vec)`` Q-projected sources, leading target axis.
    apply_H : callable ``(nk, n_s, *vec) -> same`` (lifted H, Ry).
    a, b : float ``(nk,)`` Ry — enclosure of the excluded spectrum per target.
    degree : int.

    Returns complex ``(nk, n_s, degree+1)`` (real up to rounding for Hermitian H).
    """
    nk, n_s = S.shape[:2]
    vax = tuple(range(2, S.ndim))
    n_half = max(1, -(-(degree + 1) // 2))
    a = jnp.asarray(a, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    shp = (nk,) + (1,) * (S.ndim - 1)
    center = (0.5 * (a + b)).reshape(shp)
    half = 0.5 * (b - a)
    inv_half = jnp.where(half > 0, 1.0 / jnp.where(half > 0, half, 1.0), 0.0).reshape(shp)

    def scaled(X):
        return (apply_H(X) - center * X) * inv_half

    def dot(X, Y):
        return jnp.sum(jnp.conj(X) * Y, axis=vax)

    m0 = dot(S, S)
    V1 = scaled(S)
    m1 = dot(S, V1)
    out = jnp.zeros((nk, n_s, 2 * n_half), jnp.complex128).at[..., 0].set(m0).at[..., 1].set(m1)

    def body(ell, carry):
        Vm, Vl, out = carry
        Vp = 2.0 * scaled(Vl) - Vm
        out = lax.dynamic_update_index_in_dim(out, 2.0 * dot(Vl, Vl) - m0, 2 * ell, axis=2)
        out = lax.dynamic_update_index_in_dim(out, 2.0 * dot(Vp, Vl) - m1, 2 * ell + 1, axis=2)
        return Vl, Vp, out

    if n_half >= 2:
        _, _, out = lax.fori_loop(1, n_half, body, (S, V1, out))
    return out[..., :degree + 1]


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

def k_minus_q_tables(kvecs, q, *, tol=1e-8):
    """``kvecs[k] − q = kvecs[kp[k]] + G0[k]``: ``kp (nk,)`` int, ``G0 (nk, 3)`` int.

    ``kvecs (nk, 3)`` crystal (the loader's representatives), ``q (3,)`` crystal.
    Refuses a k − q that is not on the list (``GATE sigma_high_band_kq``).
    """
    kv = np.asarray(kvecs, np.float64)
    d = kv - np.asarray(q, np.float64)[None]
    diff = d[:, None, :] - kv[None, :, :]
    hit = np.all(np.abs(diff - np.rint(diff)) < tol, axis=-1)
    if not np.all(hit.sum(axis=1) == 1):
        raise ValueError("GATE sigma_high_band_kq: k − q is not a unique grid point "
                         f"for q = {np.asarray(q).tolist()}")
    kp = np.argmax(hit, axis=1)
    return kp, np.rint(d - kv[kp]).astype(np.int64)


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


def flat_box_index(miller, grid):
    """``(…, 3)`` signed Miller rows -> flat C-order index of ``G mod N`` on ``grid``."""
    m = np.mod(np.asarray(miller, np.int64), np.asarray(grid, np.int64))
    return np.ravel_multi_index(tuple(np.moveaxis(m, -1, 0)), tuple(int(n) for n in grid))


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
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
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
            rows_c = [exponential_chebyshev_coefficients(a_t[j], b_t[j], tau, e_ref,
                                                         rtol=rel_tol)[0] for j in range(n_e)]
            p1 = max(c.shape[-1] for c in rows_c)
            coef = np.stack([np.pad(c, ((0, 0), (0, p1 - c.shape[-1]))) for c in rows_c], 1)
            F = node_factors(model, tau, e_ref, e_ref)
            Ae, Ce = chebyshev_node_amplitudes(S, aH, a_t, b_t, coef, F, model[2])
            Ae = multiplet_mean(np.asarray(Ae), np.asarray(e_qp)[ks], tol=degenerate_tol)
            Ce = multiplet_mean(np.asarray(Ce), np.asarray(e_qp)[ks], tol=degenerate_tol)
            np.add.at(A, out, float(r["m"]) * w[:, None, None] * Ae)
            np.add.at(C, out, float(r["m"]) * w[:, None] * Ce)
            n_apply += -(-p1 // 2) * n_e * n_a * n_b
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
            n_apply += max(1, -(-(p + 1) // 2)) * n_e * n_a * n_m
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
