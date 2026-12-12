"""The mode-resolved GN-PPM fit (``gw.ppm_modes``): samples, basis invariance, reductions.

Every test names the construction that would make it FAIL.  The Sigma used here is a
literal pole sum over a toy set of intermediate states (no LORRAX executor): it is linear
in W and contracts the model with pair-density coefficients ``c`` exactly as the ISDF
Sigma does (``c^dag W c``), so a basis change ``Z -> Z T`` acts as ``W -> T^dag W T``,
``c -> T^-1 c``.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gw.ppm_modes import (MODE_STATIC_DELTA, fit_gn_modes, mode_poles,  # noqa: E402
                          pencil_modes)

OMEGA_P = 2.0          # Ry, the GN probe i*omega_p
ETA = 0.02             # Ry


def _rpa_like(n, n_trans, rng, e_lo=0.3, e_hi=6.0):
    """A Stieltjes W_c(z) = -sum_t p_t p_t^dag 2E_t/(E_t^2 - z^2) on an n-dim basis."""
    p = (rng.normal(size=(n_trans, n)) + 1j * rng.normal(size=(n_trans, n))) / np.sqrt(n)
    e = np.sort(rng.uniform(e_lo, e_hi, n_trans))

    def wc(z):
        f = 2.0 * e / (e ** 2 - z ** 2)
        return -np.einsum("t,ti,tj->ij", f, p, p.conj())
    return wc


def _states(n, rng, n_occ=3, n_emp=7):
    """Intermediate states: energies (Ry), occupations, pair coefficients c_m (n,)."""
    eps = np.r_[rng.uniform(-1.5, -0.2, n_occ), rng.uniform(0.3, 3.0, n_emp)]
    occ = np.r_[np.ones(n_occ), np.zeros(n_emp)]
    c = rng.normal(size=(n_occ + n_emp, n)) + 1j * rng.normal(size=(n_occ + n_emp, n))
    return eps, occ, c


def _pole_term(E, eps, f, omega, weight):
    """One pole of residue (Omega/2)|.|^2: empty states E-eps-Omega+i eta, occupied E-eps+Omega-i eta."""
    return np.where(f > 0.5, weight / (E - eps + omega - 1j * ETA),
                    weight / (E - eps - omega + 1j * ETA))


def sigma_modes(fit, iq, E, eps, occ, c):
    """sum_m sum_j (Omega_j/2)|u_j^dag c_m|^2 / d_m(Omega_j)."""
    K = int(fit.K[iq])
    om, u = fit.omega[iq, :K], fit.u[iq, :, :K]
    proj = np.abs(c.conj() @ u) ** 2                       # (m, j) = |c_m^dag u_j|^2
    tot = 0.0
    for m in range(len(eps)):
        tot += np.sum(_pole_term(E, eps[m], occ[m], om, 0.5 * om * proj[m]))
    return tot


def _elementwise(Wc0, Wcp):
    """E6 (B_gnppm_pipeline_map): Omega^2 = w_p^2 Wc(iw_p)/(Wc(0)-Wc(iw_p)), B = -Wc(0) Omega/2."""
    from gw.minimax_screening import fit_gn_ppm_from_wc_pair
    n = Wc0.shape[0]
    fit = fit_gn_ppm_from_wc_pair(jnp.asarray(Wc0[None]), jnp.asarray(Wcp[None]), 1j * OMEGA_P,
                                  fallback_omega=2.0, n_mu_logical=n, print_fn=lambda *a, **k: None)
    return (np.asarray(fit.omega_qmunu)[0], np.asarray(fit.B_qmunu)[0],
            np.asarray(fit.valid_qmunu)[0])


def sigma_elementwise(Wc0, Wcp, E, eps, occ, c):
    """The elementwise GN Sigma with ppm_invalid_mode = static_limit: valid elements as poles,
    invalid ones as the static limit (+-1/2 c^dag Wc0_inv c)."""
    om, B, valid = _elementwise(Wc0, Wcp)
    W_inv = np.where(valid, 0.0, Wc0)
    tot = 0.0
    for m in range(len(eps)):
        cc = np.outer(c[m].conj(), c[m])                    # c_mu^* c_nu
        sgn = -1.0 if occ[m] > 0.5 else 1.0
        tot += np.sum(np.where(valid, _pole_term(E, eps[m], occ[m], om, B * cc), 0.0))
        tot += sgn * 0.5 * np.sum(W_inv * cc)
    return tot


def _fit(Wc0, Wcp, **kw):
    return fit_gn_modes(np.asarray(Wc0)[None], np.asarray(Wcp)[None], OMEGA_P, **kw)


def _model(fit, iq, z):
    K = int(fit.K[iq])
    om, u = fit.omega[iq, :K], fit.u[iq, :, :K]
    return (u * (om ** 2 / (z ** 2 - om ** 2))) @ u.conj().T


def test_both_samples_reproduced():
    """W_model(0) = W_c(0) and W_model(i w_p) = W_c(i w_p) to rounding on a full-rank chain.

    Fails if: u_j were x_j instead of A x_j, Omega^2 lacked the 1/(1-lambda), or the cut
    dropped weight -- the 1 % pole perturbation below shows the check resolves 1e-3.
    """
    rng = np.random.default_rng(7)
    wc = _rpa_like(12, 60, rng)
    Wc0, Wcp = wc(0.0), wc(1j * OMEGA_P)
    fit = _fit(Wc0, Wcp)
    assert int(fit.K[0]) == 12 and fit.census["counts"]["cut"] == 0
    for z, ref in ((0.0, Wc0), (1j * OMEGA_P, Wcp)):
        err = np.linalg.norm(_model(fit, 0, z) - ref) / np.linalg.norm(ref)
        assert err < 1e-12, (z, err)
    bad = fit.__class__(**{**fit.__dict__, "omega": fit.omega * 1.01})
    err = np.linalg.norm(_model(bad, 0, 1j * OMEGA_P) - Wcp) / np.linalg.norm(Wcp)
    assert err > 1e-3
    # Exact-RPA chain: every lambda in (0, 1), no violation, no clamp.
    c = fit.census["counts"]
    assert c["neg"] == c["over"] == c["static"] == c["soft"] == 0
    assert 0.0 < fit.census["lam_min"] and fit.census["lam_max"] < 1.0


def test_sigma_invariant_under_basis_change_elementwise_is_not():
    """Z -> Z T: the mode model's Sigma moves < 1e-10 (relative), the elementwise one moves.

    Fails if: the fit were not covariant (e.g. eigenvectors of A alone without the
    pencil, or an elementwise step anywhere), or the cut removed resolved weight.  The
    elementwise arm through the SAME harness is the negative control: it must move.
    """
    rng = np.random.default_rng(11)
    n = 10
    wc = _rpa_like(n, 50, rng)
    Wc0, Wcp = wc(0.0), wc(1j * OMEGA_P)
    eps, occ, c = _states(n, rng)
    T = np.eye(n) + 0.4 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    assert np.linalg.cond(T) < 20
    Ti = np.linalg.inv(T)
    Wc0t, Wcpt = T.conj().T @ Wc0 @ T, T.conj().T @ Wcp @ T
    ct = c @ Ti.T                                             # rows c_m -> T^-1 c_m
    moved_modes, moved_elem = [], []
    for E in (-0.9, -0.3, 0.6, 1.4):
        s0 = sigma_modes(_fit(Wc0, Wcp), 0, E, eps, occ, c)
        s1 = sigma_modes(_fit(Wc0t, Wcpt), 0, E, eps, occ, ct)
        moved_modes.append(abs(s1 - s0) / abs(s0))
        e0 = sigma_elementwise(Wc0, Wcp, E, eps, occ, c)
        e1 = sigma_elementwise(Wc0t, Wcpt, E, eps, occ, ct)
        moved_elem.append(abs(e1 - e0) / abs(e0))
    assert max(moved_modes) < 1e-10, moved_modes
    assert min(moved_elem) > 1e-4, moved_elem


def test_diagonal_and_one_by_one_reduce_to_elementwise():
    """A diagonal pair (and a 1x1 pair) gives the elementwise fit exactly: same poles,
    residues (Omega/2) u u^dag = the elementwise B on the diagonal, and the same Sigma.

    Fails if: equilibration or whitening mixed directions, or (M2) disagreed with E6's
    Omega^2 = w_p^2 Wc(iw_p)/(Wc(0) - Wc(iw_p)) -- the Omega sets would differ.
    """
    rng = np.random.default_rng(3)
    for n in (1, 6):
        a = rng.uniform(0.5, 2.0, n)
        lam = rng.uniform(0.05, 0.9, n)
        Wc0, Wcp = np.diag(-a).astype(complex), np.diag(-lam * a).astype(complex)
        fit = _fit(Wc0, Wcp)
        om_e, B_e, valid = _elementwise(Wc0, Wcp)
        assert np.all(np.diag(valid))
        order = np.argsort(np.diag(om_e))
        K = int(fit.K[0])
        np.testing.assert_allclose(fit.omega[0, :K], np.diag(om_e)[order], rtol=1e-12)
        res = sum(0.5 * fit.omega[0, j] * np.outer(fit.u[0, :, j], fit.u[0, :, j].conj())
                  for j in range(K))
        np.testing.assert_allclose(res, np.diag(np.diag(B_e)), rtol=1e-12, atol=1e-14)
        eps, occ, c = _states(n, rng)
        for E in (-0.5, 0.8):
            np.testing.assert_allclose(sigma_modes(fit, 0, E, eps, occ, c),
                                       sigma_elementwise(Wc0, Wcp, E, eps, occ, c), rtol=1e-12)


def test_loewner_violations_are_counted_and_handled():
    """lambda > 1 is capped at Omega_cap (static value kept), lambda < 0 is dropped;
    the census counts each, and the cut takes the exact null direction.

    Fails if: a violation passed silently (census zero), a capped mode lost its
    static weight, or a null direction of A were kept with an amplified lambda.
    """
    rng = np.random.default_rng(5)
    n = 6
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    a = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])              # last direction: exact null of A
    lam = np.array([0.3, 1.2, -0.1, 0.5, 0.7, 0.0])           # 1.2 over, -0.1 negative
    A = (Q * a) @ Q.conj().T
    B = (Q * (a * lam)) @ Q.conj().T
    fit = _fit(-A, -B)
    c = fit.census["counts"]
    assert (c["over"], c["neg"], c["cut"]) == (1, 1, 1), c
    assert c["static"] == 1 and c["ok"] == 3
    om_cap = OMEGA_P * np.sqrt((1 - MODE_STATIC_DELTA) / MODE_STATIC_DELTA)
    assert np.isclose(fit.omega[0, int(fit.K[0]) - 1], om_cap)
    kept = np.array([0, 1, 3, 4])                             # a-weights of kept modes
    A_kept = (Q[:, kept] * a[kept]) @ Q[:, kept].conj().T
    np.testing.assert_allclose(-_model(fit, 0, 0.0), A_kept, atol=1e-12)
    # The pencil eigenvalues themselves (before the cap) are the constructed ones.
    lam_r, _, retained, _, n_cut = pencil_modes(A, B)
    np.testing.assert_allclose(np.sort(lam_r[retained]), np.sort(lam[:5]), atol=1e-12)
    omega, keep, cls = mode_poles(np.array([-0.1, 1e-9, 0.5, 1.0 - 1e-6, 1.2]), OMEGA_P)
    assert keep.tolist() == [False, False, True, True, True]
    assert cls["over"].tolist() == [False, False, False, False, True]


def test_padded_carrier_and_rows():
    """Pad slots stay zero and the fit equals the unpadded one on the logical slots.

    Fails if: pads entered the pencil (they are zero rows: they would be cut, but a
    wrong mask would scatter u onto pad rows or shift the logical rows).
    """
    rng = np.random.default_rng(9)
    n, pad = 7, 3
    wc = _rpa_like(n, 30, rng)
    Wc0, Wcp = wc(0.0), wc(1j * OMEGA_P)
    mask = np.zeros(n + pad, bool)
    mask[[0, 1, 3, 4, 6, 7, 9]] = True                        # interleaved pads
    big0 = np.zeros((n + pad, n + pad), complex)
    bigp = np.zeros_like(big0)
    big0[np.ix_(mask, mask)], bigp[np.ix_(mask, mask)] = Wc0, Wcp
    fp = fit_gn_modes(big0[None], bigp[None], OMEGA_P, active_mask=mask)
    f0 = _fit(Wc0, Wcp)
    assert int(fp.K[0]) == int(f0.K[0]) == n
    np.testing.assert_allclose(fp.omega, f0.omega, rtol=1e-12)
    assert not np.any(fp.u[0, ~mask])
    np.testing.assert_allclose(_model(fp, 0, 0.3j)[np.ix_(mask, mask)], _model(f0, 0, 0.3j),
                               atol=1e-12)


def _coulomb(n, rng):
    """A well-conditioned Hermitian positive-definite 'bare V' on the toy basis."""
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return X @ X.conj().T / n + np.eye(n)


def test_metric_range_cut_is_covariant_and_matches_when_nothing_is_cut():
    """The default range cut (A w = sigma V w, sigma > 1e-12 on the range of V) is covariant:
    with three directions at sigma = 1e-14 (cut) and a rank-deficient V (structural null
    direction), Sigma moves < 1e-10 under Z -> Z T and the cut count is the same in both
    bases; with nothing to cut the metric and equilibrated fits coincide.

    Fails if: V's null space leaked into the pencil (the structural-null case would keep
    n modes or lose the static value), sigma were not V-relative (the 1e-14 directions
    would survive or the count would differ between bases), or u were built from the
    wrong side (u = V w instead of A x: the static value and Sigma would move).  Scope:
    on this toy the equilibrated (non-covariant) cut is ALSO invariant to <= 2e-12 (it
    drops <= 1e-11 of the weight); the oracle's PW-sphere case (SIGMA_HIGH_RESULTS §9.1:
    1e-5 vs 3e-9) is where the two cuts differ, and it is not reproduced here.
    """
    rng = np.random.default_rng(17)
    n = 9
    V = _coulomb(n, rng)
    # A = V^1/2 S V^1/2 with sigma spectrum: 3 tiny (cut) + 6 physical; B = A^1/2-ish chain.
    w, P = np.linalg.eigh(V)
    Vh = (P * np.sqrt(w)) @ P.conj().T
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    sig = np.r_[1e-14, 1e-14, 1e-14, rng.uniform(0.05, 0.9, n - 3)]
    lam = np.r_[0.5, 0.5, 0.5, rng.uniform(0.1, 0.9, n - 3)]
    A = Vh @ (Q * sig) @ Q.conj().T @ Vh
    B = Vh @ (Q * (sig * lam)) @ Q.conj().T @ Vh
    eps, occ, c = _states(n, rng)
    T = np.eye(n) + 0.4 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    Ti = np.linalg.inv(T)
    cong = lambda M: T.conj().T @ M @ T
    f0 = fit_gn_modes((-A)[None], (-B)[None], OMEGA_P, metric_q=V[None])
    f1 = fit_gn_modes((-cong(A))[None], (-cong(B))[None], OMEGA_P, metric_q=cong(V)[None])
    assert f0.census["range_cut"] == "metric"
    assert f0.census["counts"]["cut"] == f1.census["counts"]["cut"] == 3
    for E in (-0.6, 0.9):
        s0 = sigma_modes(f0, 0, E, eps, occ, c)
        s1 = sigma_modes(f1, 0, E, eps, occ, c @ Ti.T)
        assert abs(s1 - s0) / abs(s0) < 1e-10, (E, s0, s1)
    # Nothing to cut: metric and equilibrated fits are the same model.
    wc = _rpa_like(n, 40, rng)
    Wc0, Wcp = wc(0.0), wc(1j * OMEGA_P)
    fm = fit_gn_modes(Wc0[None], Wcp[None], OMEGA_P, metric_q=V[None])
    fe = _fit(Wc0, Wcp)
    assert fm.census["counts"]["cut"] == fe.census["counts"]["cut"] == 0
    for z in (0.0, 0.7j, 1j * OMEGA_P):
        np.testing.assert_allclose(_model(fm, 0, z), _model(fe, 0, z), rtol=0, atol=1e-11)
    # A structural null direction of V (and of A, B): cut by the V range, not by sigma.
    Pn = np.eye(n)[:, :-1]
    Vs = Pn @ (Pn.conj().T @ V @ Pn) @ Pn.conj().T
    As, Bs = Pn @ (Pn.conj().T @ (-Wc0) @ Pn) @ Pn.conj().T, Pn @ (Pn.conj().T @ (-Wcp) @ Pn) @ Pn.conj().T
    fs = fit_gn_modes((-As)[None], (-Bs)[None], OMEGA_P, metric_q=Vs[None])
    assert fs.census["counts"]["cut"] == 1 and int(fs.K[0]) == n - 1
    np.testing.assert_allclose(-_model(fs, 0, 0.0), As, atol=1e-11)



def test_projected_samples_give_an_invariant_model_second_order_close():
    """Fitting the consumer-projected samples (``project``) gives a model the projection leaves
    unchanged, and it differs from the projection of the unprojected fit only at second order
    in the samples' asymmetry (the Sigma the consumer evaluated before the fix).

    Projector: the Reynolds average over {1, g} with g a permutation-with-phases congruence
    (the shape of the little-group action on centroids).  Fails if: the fit were not
    covariant under g (then P f(PA,PB) != f(PA,PB)), the asymmetry census were not the
    measured |P F - F|/|F|, or the difference scaled linearly (ratio ~10 per decade of
    asymmetry instead of ~100).
    """
    rng = np.random.default_rng(23)
    n = 8
    G = np.zeros((n, n), complex)                            # involutive unitary monomial:
    for i in range(0, n, 2):                                 # swap (i, i+1) with phases
        ph = np.exp(2j * np.pi * rng.uniform())
        G[i, i + 1], G[i + 1, i] = ph, np.conj(ph)
    assert np.allclose(G @ G, np.eye(n))
    group = [np.eye(n), G]

    def P_np(F):
        return sum(g.conj().T @ F @ g for g in group) / len(group)

    def project(iq, f):                                      # row separable, like the realizer
        return P_np(np.asarray(f))

    wc = _rpa_like(n, 40, rng)
    A0, B0 = P_np(-wc(0.0)), P_np(-wc(1j * OMEGA_P))         # exactly invariant samples
    V = P_np(_coulomb(n, rng))
    D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    D = D + D.conj().T
    gaps = []
    import gw.ppm_modes as M
    nf, M.MODE_NOISE_FACTOR = M.MODE_NOISE_FACTOR, 0.0     # this test isolates the projection
    for delta in (1e-3, 1e-4):
        A, B = A0 + delta * D * np.linalg.norm(A0), B0 + 0.5 * delta * D * np.linalg.norm(B0)
        fixed = fit_gn_modes(jnp.asarray(-A)[None], jnp.asarray(-B)[None], OMEGA_P,
                             metric_q=jnp.asarray(V)[None], project=project)
        a = fixed.census["input_asymmetry"]
        assert np.isclose(a["wc0"], np.linalg.norm(P_np(A) - A) / np.linalg.norm(A), rtol=1e-8)
        assert a["v"] < 1e-14
        old = fit_gn_modes((-A)[None], (-B)[None], OMEGA_P, metric_q=V[None])
        for z in (0.0, 0.5j, 1.3):
            Wf = _model(fixed, 0, z)
            np.testing.assert_allclose(P_np(Wf), Wf, rtol=0, atol=1e-12 * np.abs(Wf).max())
        z = 1j * OMEGA_P
        Wold = P_np(_model(old, 0, z))
        gaps.append(np.linalg.norm(_model(fixed, 0, 0.7) - P_np(_model(old, 0, 0.7)))
                    / np.linalg.norm(_model(fixed, 0, 0.7)))
        np.testing.assert_allclose(_model(fixed, 0, z), Wold, rtol=0,
                                   atol=1e-12 * np.abs(Wold).max())   # both samples kept exactly
    M.MODE_NOISE_FACTOR = nf
    assert 30.0 < gaps[0] / gaps[1] < 300.0, gaps                    # second order in delta


def test_noise_floor_cut_makes_weak_noisy_directions_stable():
    """Weakly screened directions (sigma ~ 1e-9) with sample noise 1e-8 violate the Loewner chain
    (lambda far outside [0,1]); the noise-floor cut (100 x the measured violation) removes them,
    and Sigma then moves < 1e-7 (relative) under a 1e-10 perturbation of the samples.

    Fails if: the noise floor were not measured (violation eigenvalues of S_A - S_B, S_B in
    the Coulomb frame), the cut not raised with it, or the weak directions kept.  Scope: in
    this 12-dim toy the bare 1e-12 cut is ALSO stable (1.3e-10): the coupling-driven
    sensitivity seen on Si8 (1.2 meV in the +-5 eV window from a 2.7e-8 input change) and in
    the oracle's PW sphere (§9.4) is not reproduced here; the GPU legs measure it.
    """
    from gw.ppm_modes import pencil_modes
    rng = np.random.default_rng(31)
    n = 12
    V = _coulomb(n, rng)
    w, P = np.linalg.eigh(V)
    Vh = (P * np.sqrt(w)) @ P.conj().T
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    sig = np.r_[np.full(4, 1e-9), rng.uniform(0.05, 0.9, n - 4)]
    lam = rng.uniform(0.2, 0.9, n)
    A = Vh @ (Q * sig) @ Q.conj().T @ Vh
    B = Vh @ (Q * (sig * lam)) @ Q.conj().T @ Vh
    N = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    N = Vh @ (N + N.conj().T) @ Vh / np.linalg.norm(N + N.conj().T, 2)
    Bn = B + 1e-8 * N                                        # noisy probe sample
    info = {}
    lam_r, _, ret, _, n_cut = pencil_modes(A, Bn, V=V, sigma_phys=0.0, extra=info)
    assert 1e-9 < info["loewner"] < 1e-7 and n_cut == 4, (info, n_cut)
    lam_raw, _, ret0, _, _ = pencil_modes(A, Bn, V=V, noise_factor=0.0, sigma_phys=0.0)
    assert np.abs(lam_raw[ret0]).max() > 1.5                 # the bare cut keeps noise modes
    eps, occ, c = _states(n, rng)
    D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    D = Vh @ (D + D.conj().T) @ Vh / np.linalg.norm(D + D.conj().T, 2)
    moved = {}
    for nf in (100.0, 0.0):
        import gw.ppm_modes as M
        old = M.MODE_NOISE_FACTOR
        try:
            M.MODE_NOISE_FACTOR = nf
            f0 = fit_gn_modes((-A)[None], (-Bn)[None], OMEGA_P, metric_q=V[None], sigma_phys=0.0)
            f1 = fit_gn_modes((-A)[None], (-(Bn + 1e-10 * D))[None], OMEGA_P, metric_q=V[None],
                              sigma_phys=0.0)
        finally:
            M.MODE_NOISE_FACTOR = old
        moved[nf] = max(abs(sigma_modes(f1, 0, E, eps, occ, c) - sigma_modes(f0, 0, E, eps, occ, c))
                        / abs(sigma_modes(f0, 0, E, eps, occ, c)) for E in (-0.6, 0.9))
    assert moved[100.0] < 1e-7, moved


def test_static_remainder_reproduces_wc0_and_measured_error_sets_the_cut():
    """Eq. (M4): poles at z = 0 plus the static remainder give W_c(0) EXACTLY on the whole block,
    whatever is cut; the cut rises with the samples' measured non-invariant part ((I - P) S in
    the Coulomb frame, x100), and with a negligible error nothing physical is cut.

    Fails if: the remainder dropped the cut subspace (or the dropped soft / lambda<0 modes),
    had the wrong sign (W_c^cut(0) = -(A - sum u u^dag)), or the cut ignored the measured
    asymmetry (cut count unchanged when the samples carry a 1e-4 non-invariant part).
    """
    rng = np.random.default_rng(41)
    n = 8
    G = np.zeros((n, n), complex)
    for i in range(0, n, 2):
        ph = np.exp(2j * np.pi * rng.uniform())
        G[i, i + 1], G[i + 1, i] = ph, np.conj(ph)
    P_np = lambda F: 0.5 * (F + G.conj().T @ F @ G)
    project = lambda iq, f: P_np(np.asarray(f))
    V = P_np(_coulomb(n, rng))
    w, Pv = np.linalg.eigh(V)
    Vh = (Pv * np.sqrt(w)) @ Pv.conj().T
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    Q = np.linalg.qr(P_np(Q @ np.diag(rng.uniform(1, 2, n)) @ Q.conj().T))[0]
    sig = np.r_[1e-7, 3e-6, rng.uniform(0.05, 0.9, n - 2)]
    lam = rng.uniform(0.1, 0.9, n)
    A0 = P_np(Vh @ (Q * sig) @ Q.conj().T @ Vh)
    B0 = P_np(Vh @ (Q * (sig * lam)) @ Q.conj().T @ Vh)
    D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    D = D + D.conj().T
    D = D - P_np(D)                                          # purely non-invariant
    counts = []
    for eps in (1e-14, 1e-4):
        A = A0 + eps * np.linalg.norm(A0, 2) * D / np.linalg.norm(D, 2)
        B = B0 + eps * np.linalg.norm(B0, 2) * D / np.linalg.norm(D, 2)
        fit = fit_gn_modes(jnp.asarray(-A)[None], jnp.asarray(-B)[None], OMEGA_P,
                           metric_q=jnp.asarray(V)[None], project=project, sigma_phys=0.0)
        counts.append(fit.census["counts"]["cut"])
        Wc0_fit = _model(fit, 0, 0.0) + fit.wc0_cut[0]
        np.testing.assert_allclose(Wc0_fit, -P_np(A), rtol=0, atol=1e-12 * np.abs(A).max())
        assert fit.census["per_q"][0]["asym"] < 2 * eps * np.linalg.norm(A0, 2) + 1e-15
    assert counts[0] == 0 and counts[1] >= 1, counts


def test_physical_floor_and_weak_pole_option():
    """sigma_phys cuts weakly screened directions (sigma < sigma_phys * sigma_max); with
    weak = "pole" they get one pole per q at the V^-1-weighted mean Omega of the fitted modes,
    with weak = "static" they go to the static remainder; W_c(0) is exact either way.

    Fails if: the physical floor were not relative to max(sigma), the pole's Omega were not a
    weighted mean of the fitted ones (outside their range), or either option lost W_c(0).
    """
    rng = np.random.default_rng(43)
    n = 10
    V = _coulomb(n, rng)
    w, Pv = np.linalg.eigh(V)
    Vh = (Pv * np.sqrt(w)) @ Pv.conj().T
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    sig = np.r_[1e-6, 5e-6, 2e-5, rng.uniform(0.05, 0.9, n - 3)]
    lam = rng.uniform(0.1, 0.9, n)
    A = Vh @ (Q * sig) @ Q.conj().T @ Vh
    B = Vh @ (Q * (sig * lam)) @ Q.conj().T @ Vh
    fits = {}
    for weak in ("static", "pole"):
        f = fit_gn_modes((-A)[None], (-B)[None], OMEGA_P, metric_q=V[None], sigma_phys=1e-4,
                         weak=weak)
        fits[weak] = f
        assert f.census["counts"]["cut"] == 3
        np.testing.assert_allclose(_model(f, 0, 0.0) + f.wc0_cut[0], -A, rtol=0,
                                   atol=1e-12 * np.abs(A).max())
    st, po = fits["static"], fits["pole"]
    assert int(st.K[0]) == n - 3 and int(po.K[0]) == n
    om_w = po.census["per_q"][0]["omega_weak"]
    assert st.omega[0, :n - 3].min() < om_w < st.omega[0, :n - 3].max()
    assert np.abs(po.wc0_cut).max() < 1e-12 * np.abs(A).max() < np.abs(st.wc0_cut).max()



def test_accumulator_with_p2_options_is_row_order_independent():
    """GNModeFitAccumulator with the row projector, the physical floor, weak = pole and the
    static remainder, rows in shuffled order == fit_gn_modes on the stack, bit for bit.

    Fails if: a P2 per-row step (projection, cut, weak pole, remainder) leaked state across
    rows or into finish's arrival order."""
    from gw.ppm_modes import GNModeFitAccumulator
    rng = np.random.default_rng(47)
    nq, n = 3, 8
    G = np.zeros((n, n), complex)
    for i in range(0, n, 2):
        ph = np.exp(2j * np.pi * rng.uniform())
        G[i, i + 1], G[i + 1, i] = ph, np.conj(ph)
    P_np = lambda F: 0.5 * (F + G.conj().T @ F @ G)
    project = lambda iq, f: P_np(np.asarray(f))
    W0, Wp, V = (np.zeros((nq, n, n), complex) for _ in range(3))
    for q in range(nq):
        wc = _rpa_like(n, 30, rng)
        Vq = _coulomb(n, rng)
        V[q], W0[q], Wp[q] = Vq, Vq + wc(0.0), Vq + wc(1j * OMEGA_P)
    kw = dict(project=project, sigma_phys=1e-2, weak="pole", full_rows=np.array([0, 2, 5]),
              q_star=np.array([1, 3, 4]))
    ref = fit_gn_modes(W0, Wp, OMEGA_P, V_q=V, **kw)
    acc = GNModeFitAccumulator(nq, n, OMEGA_P, **kw)
    for q in (2, 0, 1):
        acc.add_row(q, W0[q], Wp[q], V_row=V[q])
    got = acc.finish()
    for name in ("omega", "u", "K", "lam", "full_rows", "wc0_cut"):
        assert np.array_equal(getattr(got, name), getattr(ref, name), equal_nan=True), name
    assert got.census["counts"] == ref.census["counts"]
    assert got.census["input_asymmetry"] == ref.census["input_asymmetry"]
