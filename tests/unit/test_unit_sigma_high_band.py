"""Σ_c high-band tail (``gw.sigma_high_band``): convention parity and exactness.

1. ``test_remove_k_bands_parity`` pins the sign, conjugation, k − q, 1/N_k,
   η and Fermi frame of (X1) against the PPM-level executor itself:
   executor(N bands) − executor(N − K bands) == (X1) over the K removed bands
   with the centroid coefficients.  It fails if any one of those conventions
   is flipped (each flip is constructed and asserted to fail below).
"""
import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


# ───────────────────────────── synthetic GN-PPM run on the executor's carriers

def _executor_case(nb_logical=11, nocc=3, nqp=5, ns=1, seed=7):
    from common.centroid_basis import PackedCentroidBasis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from symmetry_maps import SymMaps
    import warnings
    helpers = runpy.run_path(str(Path(__file__).resolve().parents[1]
                                 / "gates/gate_tdagw_dynsig_sigma.py"))
    _WfnStub, KGRID = helpers["_WfnStub"], helpers["KGRID"]
    side = 2
    mesh = Mesh(np.asarray(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))
    nk, n_mu = int(np.prod(KGRID)), 27
    kfrac = np.stack(np.unravel_index(np.arange(nk), KGRID), 1) / np.asarray(KGRID)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(_WfnStub(kfrac))
    fft_grid = (3, 3, 3)
    cidx = np.stack(np.unravel_index(np.arange(n_mu), fft_grid), 1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh, nspinor=ns,
                                        parent_k_frac=kfrac, layout=basis.layout)
    rng = np.random.default_rng(seed)
    psi = (rng.normal(size=(nk, nb_logical, ns, n_mu))
           + 1j * rng.normal(size=(nk, nb_logical, ns, n_mu))) / np.sqrt(n_mu * nb_logical)
    energy = np.empty((nk, nb_logical))
    for k in range(nk):
        energy[k, :nocc] = np.sort(rng.uniform(-0.8, -0.45, nocc))
        energy[k, nocc:] = np.sort(rng.uniform(0.3, 1.6, nb_logical - nocc))
    occupation = np.zeros_like(energy)
    occupation[:, :nocc] = 1.0

    # Model: W = V + Wc with an exact GN pole per element (Omega recovered by
    # the fit) and a block of elements whose probe makes Omega^2 < 0 (invalid,
    # served by the static term).
    n_p = basis.n_packed
    act = np.asarray(basis.active_mask)
    block = act[:, None] & act[None, :]
    canon = basis.layout.axis.canonical_to_packed
    u = rng.normal(size=(nk, n_mu)) + 1j * rng.normal(size=(nk, n_mu))
    r = np.arange(n_mu)
    wc = -(0.05 * np.einsum("qi,qj->qij", u, u.conj()) / n_mu
           + 0.02 / (1 + (r[:, None] - r[None, :]) ** 2)[None])
    om = 0.6 + (r[:, None] + r[None, :]) / 30 + 0.05 * np.arange(nk)[:, None, None]
    wi = wc * om ** 2 / (om ** 2 + 4.0)
    bad = np.zeros((n_mu, n_mu), bool)
    bad[:4, :4] = True
    wi = np.where(bad[None], 2.0 * wc, wi)
    v = 0.2 * np.eye(n_mu)[None] + 0.01 * np.einsum("qi,qj->qij", u, u.conj()) / n_mu

    def packed(x):
        out = np.zeros((nk, n_p, n_p), complex)
        out[:, canon[:, None], canon[None, :]] = x
        return out
    sh = NamedSharding(mesh, P(None, "x", "y"))

    def fit():                                   # a fresh model per executor call
        from gw.ppm_sigma import fit_ppm
        V, W0, Wp = (jax.device_put(packed(x), sh) for x in (v, v + wc, v + wi))
        return fit_ppm(W0, Wp, V, 2j, mesh, n_mu_logical=n_mu,
                       mu_active_mask=basis.active_mask,
                       ordered_orientations=False, coarsen_extreme_tails=False)
    ppm = fit()
    model = {k: np.asarray(getattr(ppm, k)) for k in ("Omega_q", "B_q", "valid_mask_q", "Wc0_q")}
    return NS(mesh=mesh, basis=basis, plan=plan, psi=psi, energy=energy, occ=occupation,
              fit=fit, model=model, block=block, nk=nk, kgrid=KGRID, nqp=nqp, nocc=nocc,
              n_mu=n_mu, ns=ns, nb_logical=nb_logical, canon=canon,
              kmq=helpers["_kmq"]())


def _wfns(case, nb_sigma):
    """The executor's Wavefunctions with the Σ band sum [0, nb_sigma)."""
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    mesh, basis = case.mesh, case.basis
    side = int(mesh.shape["x"])
    nbl = case.nb_logical
    nb = ((nbl + side - 1) // side) * side
    packed = basis.pack_host(case.psi, axis=3)
    padded = np.pad(packed, ((0, 0), (0, nb - nbl), (0, 0), (0, 0)))
    e = np.pad(case.energy, ((0, 0), (0, nb - nbl)), constant_values=3.0)
    f = np.pad(case.occ, ((0, 0), (0, nb - nbl)))
    put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))
    nmu = put(padded, P(None, "x", None, "y"))
    mun = put(padded.transpose(0, 2, 3, 1), P(None, None, "x", "y"))
    enk, occ = put(e, P()), put(f, P())
    parent = ParentGreenCarrier(nmu, mun, enk, occ, case.plan)
    slices = BandSlices.from_band_edges(0, 0, case.nocc, case.nqp, nb, b4_logical=nbl,
                                        b4_chi=nb, b4_sigma=(nb if nb_sigma == nbl else nb_sigma))
    return Wavefunctions(enk, occ, slices, green_parent=parent), nb


def _run_executor(case, nb_sigma, omega_ry, eta_ev):
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.band_extrapolation import trivial_plan
    wfns, nb = _wfns(case, nb_sigma)
    meta = NS(nk_tot=case.nk, n_rmu=case.n_mu, mu_basis=case.basis, nkx=case.kgrid[0],
              nky=case.kgrid[1], nkz=case.kgrid[2], b_id_4_sigma_user=nb_sigma,
              nb_sigma=case.nqp, nelec=case.nocc, nspin=1, nspinor=case.ns,
              kgrid=tuple(case.kgrid))
    n_sum = int(wfns.slices.nb_sigma_sum)
    from ffi import fft as F
    with F.xla_reference():
        out = compute_sigma_c_ppm_omega_grid(
        wfns, case.fit(), meta, case.mesh,
        ppm_cfg=NS(invalid_mode="static_limit", fallback_omega=2.0),
        sigma_cfg=NS(regularization_ev=eta_ev, window_edge_factor=1.0,
                     quadrature_eps=1e-9, omega_step_ev=0.02),
        mpa_cfg=NS(pole_batch_size=1), ansatz="gn_ppm", screening_diagrams="w_rpa",
        omega_grid_ry=np.asarray(omega_ry),
        plan=trivial_plan(n_sum, case.nocc, nb_sigma), print_fn=lambda *a, **k: None)
        cube = out.sigma_c_kij
        sig = cube.point(0) if hasattr(cube, "point") else cube
        sig = np.asarray(sig)                              # (n_omega, nk, nb_sig, nb_sig)
    return np.einsum("wkii->wki", sig)[..., :case.nqp], float(out.efermi_ry)


def _explicit_removed(case, lo, hi, E_abs, eta_ry, *, flip=None):
    """(X1) over bands [lo, hi) at every k and QP state, centroid coefficients."""
    from gw.sigma_high_band import explicit_sigma_high
    m = case.model
    canon = case.canon
    Om = m["Omega_q"][:, canon][:, :, canon]
    valid = m["valid_mask_q"][:, canon][:, :, canon]
    R = np.where(valid, m["B_q"][:, canon][:, :, canon], 0.0)
    Wi = np.where(valid, 0.0, m["Wc0_q"][:, canon][:, :, canon])
    if flip == "sign":
        R, Wi = -R, -Wi
    if flip == "static":                     # the invalid-mode COH tail left out
        Wi = np.zeros_like(Wi)
    nk = case.nk

    def partner(q, k):                       # k - q (kmq), or k + q for the flip
        return int(np.argmax(case.kmq[q] == k)) if flip == "k_plus_q" else int(case.kmq[q, k])
    out = np.zeros((len(E_abs), nk, case.nqp), complex)
    for k in range(nk):
        for i in range(case.nqp):
            pa = case.psi[k, i, 0]
            c = np.stack([pa[None] * np.conj(case.psi[partner(q, k), lo:hi, 0])
                          if flip != "conj" else
                          np.conj(pa)[None] * case.psi[partner(q, k), lo:hi, 0]
                          for q in range(nk)])
            e_qh = np.stack([case.energy[partner(q, k), lo:hi] for q in range(nk)])
            out[:, k, i] = explicit_sigma_high(
                c, e_qh, (Om, R, Wi), E_abs,
                eta=(-eta_ry if flip == "eta" else eta_ry),
                nk=(nk if flip != "nk" else 1))
    return out


def test_remove_k_bands_parity():
    """executor(N) − executor(N − K) == (X1) over the K removed bands.

    What would make it fail: a flipped overall sign, the pair conjugated the
    other way (ψ*_a ψ_h), k + q in place of k − q, a missing 1/N_k, the
    advanced η, the invalid-mode static COH tail dropped, or E read in the
    wrong frame — each is constructed below and
    asserted to miss by orders of magnitude more than the tolerance.
    """
    if jax.device_count() < 4:
        pytest.skip("requires four virtual CPU devices")
    from common.units import RYD_TO_EV
    case = _executor_case()
    K = 4
    nb = case.nb_logical
    eta_ev = 0.25
    eta_ry = eta_ev / RYD_TO_EV
    omega = np.array([-0.35, -0.1, 0.05, 0.3])        # Ry, from the executor's midgap
    full, ef1 = _run_executor(case, nb, omega, eta_ev)
    trunc, ef2 = _run_executor(case, nb - K, omega, eta_ev)
    assert ef1 == ef2
    delta = full - trunc
    E_abs = omega + ef1
    ref = _explicit_removed(case, nb - K, nb, E_abs, eta_ry)
    scale = np.max(np.abs(ref))
    err = np.max(np.abs(delta - ref)) / scale
    assert scale > 1e-5, scale
    assert err < 1e-5, err
    # Falsification: every convention flip misses by far more than the tolerance.
    for flip in ("sign", "conj", "k_plus_q", "nk", "eta", "static"):
        bad = _explicit_removed(case, nb - K, nb, E_abs, eta_ry, flip=flip)
        assert np.max(np.abs(delta - bad)) / scale > 1e-2, flip
    shifted = _explicit_removed(case, nb - K, nb, omega, eta_ry)       # E in the omega frame
    assert np.max(np.abs(delta - shifted)) / scale > 1e-2


# ───────────────────────────── V3: band-free (X4–X6) == explicit (X1), EPM silicon

def _synthetic_model(rng, nq, nb, n_bad=3):
    """Per-q GN model in a basis of size nb: Ω > 0 symmetric, R and W^inv Hermitian."""
    r = np.arange(nb)
    Om = (0.5 + 0.3 * rng.random((nq, nb, nb)))
    Om = 0.5 * (Om + np.swapaxes(Om, 1, 2)) + (r[:, None] + r[None, :])[None] / (4.0 * nb)
    u = rng.normal(size=(nq, nb, 4)) + 1j * rng.normal(size=(nq, nb, 4))
    R = -0.05 * np.einsum("qbi,qci->qbc", u, u.conj()) / nb
    bad = np.zeros((nb, nb), bool)
    bad[:n_bad, :n_bad] = True
    Wi = np.where(bad[None], -2.0 * R / 2.0, 0.0)           # served statically
    R = np.where(bad[None], 0.0, R)
    return Om, R, Wi


def _ref_coefficients(rho, Z, v, basis):
    """Reference fits of ``rho (…, D)`` -> ``(…, N_b)`` by NumPy least squares (no dual).

    l2: argmin ‖Z c − ρ̃‖;  coulomb: V c = Z† v ρ̃;  coulomb_orthonormal: V^{1/2}
    times the Coulomb fit;  planewave: ρ̃ itself.
    """
    if basis == "planewave":
        return rho
    flat = rho.reshape(-1, rho.shape[-1]).T                              # (D, m)
    if basis == "l2":
        c = np.linalg.lstsq(Z, flat, rcond=1e-12)[0]
    else:
        V = Z.conj().T @ (v[:, None] * Z)
        c = np.linalg.lstsq(V, Z.conj().T @ (v[:, None] * flat), rcond=1e-12)[0]
        if basis == "coulomb_orthonormal":
            w, U = np.linalg.eigh(0.5 * (V + V.conj().T))
            c = (U * np.sqrt(np.clip(w, 0, None))) @ U.conj().T @ c
    return c.T.reshape(rho.shape[:-1] + (Z.shape[1],))


def _explicit_epm(run, k, bands_a, model, basis, E, eta, *, lo=None, hi=None,
                  coef="fit"):
    """(X1) over the excluded bands ``[lo, hi)`` (default: all) at every q.

    ρ̃_ah(G) on the density sphere by a NumPy FFT of the pair product, then
    :func:`_ref_coefficients` — no dual function, no source, no projector.
    ``coef="interp"`` uses the centroid samples ψ_a(r_μ)ψ*_h(r_μ)e^{iG₀·r_μ}
    instead (design (i), the negative control).
    """
    import _epm_si as epm
    from gw.sigma_high_band import explicit_sigma_high
    lo = run.n_retained if lo is None else lo
    phi_a = epm.box(run, k, run.U[k][:, bands_a].T)                      # (n_a, n_r)
    out = np.zeros((len(bands_a), E.shape[-1]), complex)
    for q in range(run.nk):                          # ragged spheres: one q at a time
        kp = run.kmq[q, k]
        phi_h = epm.box(run, kp, run.U[kp][:, lo:hi].T)
        prod = phi_a[:, None] * np.conj(phi_h)[None] * epm.phase(run, run.G0[q, k])
        if coef == "interp":
            c = prod[..., run.centroids]
        else:
            ft = np.fft.fftn(prod.reshape(prod.shape[:2] + run.grid), axes=(-3, -2, -1),
                             norm="forward").reshape(prod.shape)
            c = _ref_coefficients(ft[..., run.dsph[q].flat], run.Z[q], run.v[q], basis)
        for ia in range(len(bands_a)):
            out[ia] += explicit_sigma_high(c[ia][None], run.E[kp][lo:hi][None],
                                           tuple(m[None] for m in model[q]), E[ia],
                                           eta=eta, nk=run.nk)
    return out


def _band_free_epm(run, k, bands_a, model, basis, E, eta, *, flip=None):
    """(X3)-(X6) through ``gw.sigma_high_band``'s production functions.

    The H is the dense EPM H_k' LIFTED (retained eigenvalues moved to a), the
    exponential is K's Chebyshev planner, (X5) the streamed-moment contraction.
    """
    import _epm_si as epm
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    L = run.n_retained
    grid = run.grid
    phi_a = jnp.asarray(epm.box(run, k, run.U[k][:, bands_a].T).reshape((-1, 1) + grid))
    a_q = np.array([run.E[run.kmq[q, k]][L] for q in range(run.nk)])
    b_q = np.array([run.E[run.kmq[q, k]][-1] for q in range(run.nk)]) + 1e-3
    x_min, x_max = X.laplace_x_range(a_q, b_q, model, E)
    if flip == "interval":                        # a rule that misses the pole support
        x_max = x_min + 0.05
    tau, alpha, _ = X.tail_laplace_rule(x_min, x_max, rel_tol=1e-11)
    e_ref = float(np.max(E))
    A = np.zeros((len(bands_a), len(tau)), complex)
    C = np.zeros(len(bands_a), complex)
    n_apply = 0
    for q in range(run.nk):
        kp = run.kmq[q, k]
        G0 = run.G0[q, k] if flip != "umklapp" else -run.G0[q, k]
        if basis == "planewave":
            Zhat = jnp.eye(len(run.v[q]), dtype=complex)
        elif flip == "dual":
            Zhat = jnp.asarray(run.Z[q])
        else:
            Zhat = X.dual_basis(run.Z[q], run.v[q], metric=basis)[0]
        dual = X.scatter_to_box(jnp.asarray(Zhat).T, run.dsph[q].flat, grid)
        S = X.pair_sources(phi_a, dual, X.umklapp_phase(G0, grid), run.sph[kp].flat, grid)
        UL = jnp.asarray(run.U[kp][:, :L])
        if flip != "no_Q":
            S = S - jnp.einsum("gl,absl->absg", UL, jnp.einsum("gl,absg->absl", UL.conj(), S))
        Hl = jnp.asarray(run.H[kp] + (run.U[kp][:, :L] * (a_q[q] - run.E[kp][:L]))
                         @ run.U[kp][:, :L].conj().T)
        apply_H = lambda Xv, Hl=Hl: jnp.einsum("gh,kmsh->kmsg", Hl, Xv)
        om_min = min(np.min(Om[np.abs(R) > 0]) for Om, R, _ in model)
        coef = X.node_coefficients(a_q[q], b_q[q], tau, alpha, e_ref, om_min, x_min,
                                   rel_tol=1e-11)
        F = X.node_factors(tuple(jnp.asarray(m) for m in model[q]), tau, e_ref, e_ref)
        Aq, Cq = X.chebyshev_node_amplitudes(S[None], apply_H, a_q[q:q + 1], b_q[q:q + 1],
                                             coef[:, None, :], F, jnp.asarray(model[q][2]))
        n_apply += (coef.shape[-1] // 2) * S.shape[0] * S.shape[1]
        A += np.asarray(Aq[0])
        C += np.asarray(Cq[0])
    value, deriv = X.evaluate_on_shell(A[:, None, :], C[:, None], tau, alpha, E,
                                       e0=e_ref, eta=eta, nk=run.nk)
    return value, deriv, n_apply


@pytest.mark.parametrize("basis", ["l2", "coulomb", "coulomb_orthonormal", "planewave"])
def test_band_free_equals_explicit_epm_si(basis):
    """V3: (X6) == (X1) summed over every excluded band, rel. err < 1e-6.

    EPM silicon (2x2x2, 5 Ry, all ~50 bands per k by dense eigh), 8 retained
    bands, QP states VBM-1..CBM+1 at Γ and an X-like k; T1 under each fit
    metric (E2, E4) and T2.  The band-free side runs the production chain:
    dual basis, sources, Q, K's exponential Chebyshev on the LIFTED H, the
    streamed-moment contraction with doubling (E5), the static_limit
    complement (E6) and the valid-Ω Laplace range.  What would make it fail:
    a wrong umklapp phase or k − q sphere, the dual not matching the metric,
    Q missing (retained bands leak in and the Chebyshev interval no longer
    encloses the spectrum), a Laplace interval that misses the pole support,
    or a wrong node scalar — flips asserted below.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _epm_si as epm
    from common.units import RYD_TO_EV
    run = epm.build()
    rng = np.random.default_rng(11)
    eta = 0.25 / RYD_TO_EV
    bands_a = [2, 3, 4, 5]
    for k in (0, 5):
        model = [tuple(m[0] for m in _synthetic_model(
            rng, 1, len(run.v[q]) if basis == "planewave" else run.Z[q].shape[1]))
            for q in range(run.nk)]
        E = np.stack([run.E[k][b] + np.array([-0.05, 0.0, 0.04]) for b in bands_a])
        ref = _explicit_epm(run, k, bands_a, model, basis, E, eta)
        got, der, n_apply = _band_free_epm(run, k, bands_a, model, basis, E, eta)
        err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        print(f"V3 {basis} k={k}: max|Sigma_H| {np.max(np.abs(ref)) * RYD_TO_EV * 1e3:.3f} meV, "
              f"rel err {err:.2e}, H-applications {n_apply}")
        assert err < 1e-6, err
        flips = ("umklapp", "no_Q", "interval") + (("dual",) if basis != "planewave" else ())
        for flip in flips:
            if flip == "umklapp" and not np.any(run.G0[:, k]):
                continue
            bad = _band_free_epm(run, k, bands_a, model, basis, E, eta, flip=flip)[0]
            # no_Q diverges (retained levels outside [a, b]): a nan fails too
            assert not np.max(np.abs(bad - ref)) / np.max(np.abs(ref)) <= 1e-3, flip
        h = 1e-5
        fd = (_explicit_epm(run, k, bands_a, model, basis, E + h, eta)
              - _explicit_epm(run, k, bands_a, model, basis, E - h, eta)) / (2 * h)
        assert np.max(np.abs(der - fd)) / np.max(np.abs(fd)) < 1e-5


def test_interpolation_negative_control_cutoff_ladder():
    """E1: naive centroid interpolation of excluded pairs diverges; the T1 fit converges.

    Cutoff ladder at FIXED N_mu = 36 and fixed ζ: EPM Si at 8 Ry (complete,
    108 bands), one synthetic μ-basis model, the excluded sum cut at band 32,
    64 and 108 (55, 82, 109 eV — equal-width rungs).  The fitted tail's
    increment shrinks (measured ratio 0.43, asserted < 0.6) while the
    interpolated one does not (0.93, asserted > 0.8): its excess grows like
    √E_cut.  A single cutoff with generous N_mu can hide the divergence
    (oracle §7 C1), hence the ladder.  What would make it fail: T1
    coefficients taken as centroid samples (the fit ratio is then 0.93).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _epm_si as epm
    run = epm.build(ecut_wfc=8.0, ecut_rho=32.0, grid=(18,) * 3, n_mu=36)
    nb = min(len(e) for e in run.E)
    model = [tuple(m[0] for m in _synthetic_model(np.random.default_rng(5), 1, 36))
             for _ in range(run.nk)]
    E = np.array([[run.E[0][b]] for b in (1, 2, 3)])
    tail = {c: [_explicit_epm(run, 0, [1, 2, 3], model, "l2", E, 0.018, hi=hi,
                              coef=c).mean().real for hi in (32, 64, nb)]
            for c in ("fit", "interp")}
    ratio = {c: (t[2] - t[1]) / (t[1] - t[0]) for c, t in tail.items()}
    print(f"E1 ladder (Ry): {tail}; increment ratios {ratio}")
    assert ratio["fit"] < 0.6
    assert ratio["interp"] > 0.8


def test_orthonormal_basis_model_round_trip():
    """E4 option: the GN fit in the v-orthonormal basis Z V^{-1/2} reproduces its data.

    Rotating the model back, V^{1/2} W̃^model(0) V^{1/2} must equal the μ-basis
    W^c(0) on every element; on live elements Ω² is the real-part rule of the
    rotated pair, and on the (real) diagonal the probe W̃(iω_p) is matched.  What would make it fail: rotating with
    V^{+1/2} or V^{-1}, rotating only one side, or the model mis-assembled
    (R/W_inv swapped) — the z = 0 identity then misses by O(1).
    """
    from gw.sigma_high_band import orthonormal_basis_model
    rng = np.random.default_rng(2)
    n, wp = 12, 1.3
    Zr = rng.normal(size=(40, n)) + 1j * rng.normal(size=(40, n))
    V = Zr.conj().T @ (np.linspace(0.2, 3.0, 40)[:, None] * Zr)
    u = rng.normal(size=(n, 30)) + 1j * rng.normal(size=(n, 30))
    om = np.linspace(0.4, 3.0, 30)
    Wc = lambda z: (u / (z * z - om ** 2)) @ u.conj().T * 0.05
    Om, R, Wi = orthonormal_basis_model(V, Wc(0.0), Wc(1j * wp), 1j * wp)
    w, U = np.linalg.eigh(V)
    Vh, Vmh = (U * np.sqrt(w)) @ U.conj().T, (U / np.sqrt(w)) @ U.conj().T
    live = np.abs(R) > 0
    back0 = Vh @ (np.where(live, -2.0 * R / np.where(live, Om, 1.0), 0.0) + Wi) @ Vh
    assert np.max(np.abs(back0 - Wc(0.0))) / np.max(np.abs(Wc(0.0))) < 1e-10
    Wt0, Wtp = Vmh @ Wc(0.0) @ Vmh, Vmh @ Wc(1j * wp) @ Vmh
    assert live.mean() > 0.3
    om2 = np.real(wp ** 2 * Wtp / (Wt0 - Wtp))                          # the fit's real-part rule
    assert np.max(np.abs((Om ** 2 - om2)[live])) / np.max(om2[live]) < 1e-10
    d = np.diag(live)                                # real ratio: the probe is matched exactly
    model_p = np.diag(2.0 * R * Om / ((1j * wp) ** 2 - Om ** 2))
    assert d.any() and np.max(np.abs((model_p - np.diag(Wtp))[d])) / np.max(np.abs(Wtp)) < 1e-10


def _synthetic_modes(rng, nb, n_m=7):
    """Mode model (THEORY_ADDENDUM §6): Ω_j > 0, complex u_j, one static mode."""
    Om = np.sort(0.4 + 1.5 * rng.random(n_m))
    U = (rng.normal(size=(nb, n_m)) + 1j * rng.normal(size=(nb, n_m))) * 0.3 / np.sqrt(nb)
    ws = np.zeros(n_m)
    ws[-1] = -0.7
    return Om, U, ws


def _modes_epm(run, k, bands_a, modes, basis, E, eta, *, flip=None):
    """(X1m) explicit and (X5m)-(X6m) band-free, for one k: returns (ref, got, der)."""
    import _epm_si as epm
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    L = run.n_retained
    grid = run.grid
    phi = epm.box(run, k, run.U[k][:, bands_a].T)
    phi_a = jnp.asarray(phi.reshape((-1, 1) + grid))
    a_q = np.array([run.E[run.kmq[q, k]][L] for q in range(run.nk)])
    b_q = np.array([run.E[run.kmq[q, k]][-1] for q in range(run.nk)]) + 1e-3
    p = max(X.modes_degree(a_q[q], b_q[q], E.max(), modes[q][0].min(), eta=eta, rtol=1e-13)
            for q in range(run.nk))
    ref = np.zeros((len(bands_a), E.shape[-1]), complex)
    mom = []
    for q in range(run.nk):
        kp = run.kmq[q, k]
        prod = phi[:, None] * np.conj(epm.box(run, kp, run.U[kp][:, L:].T))[None] \
            * epm.phase(run, run.G0[q, k])
        ft = np.fft.fftn(prod.reshape(prod.shape[:2] + grid), axes=(-3, -2, -1),
                         norm="forward").reshape(prod.shape)
        c = _ref_coefficients(ft[..., run.dsph[q].flat], run.Z[q], run.v[q], basis)
        for ia in range(len(bands_a)):
            ref[ia] += X.explicit_sigma_high_modes(c[ia][None], run.E[kp][L:][None],
                                                   tuple(m[None] for m in modes[q]), E[ia],
                                                   eta=eta, nk=run.nk)
        G0 = run.G0[q, k] if flip != "umklapp" else -run.G0[q, k]
        Zhat = (jnp.eye(len(run.v[q]), dtype=complex) if basis == "planewave"
                else X.dual_basis(run.Z[q], run.v[q], metric=basis)[0])
        dual = X.scatter_to_box(jnp.asarray(Zhat).T, run.dsph[q].flat, grid)
        S = X.pair_sources(phi_a, dual, X.umklapp_phase(G0, grid), run.sph[kp].flat, grid)
        UL = jnp.asarray(run.U[kp][:, :L])
        if flip != "no_Q":
            S = S - jnp.einsum("gl,absl->absg", UL, jnp.einsum("gl,absg->absl", UL.conj(), S))
        U = modes[q][1] if flip != "mode_conj" else np.conj(modes[q][1])
        Sm = X.mode_sources(S[None], U)[0]
        Hl = jnp.asarray(run.H[kp] + (run.U[kp][:, :L] * (a_q[q] - run.E[kp][:L]))
                         @ run.U[kp][:, :L].conj().T)
        apply_H = lambda Xv, Hl=Hl: jnp.einsum("gh,kmsh->kmsg", Hl, Xv)
        m = X.chebyshev_diagonal_moments(Sm.reshape((1, -1) + Sm.shape[2:]), apply_H,
                                         a_q[q:q + 1], b_q[q:q + 1], p)
        mom.append(np.asarray(m[0]).reshape(Sm.shape[0], Sm.shape[1], p + 1))
    got, der = X.evaluate_modes_on_shell(
        np.stack(mom), np.stack([m[0] for m in modes]), np.stack([m[2] for m in modes]),
        a_q, b_q, E[None], eta=eta, nk=run.nk, rtol=1e-13)
    return ref, got[0], der[0], p


@pytest.mark.parametrize("basis", ["l2", "planewave"])
def test_band_free_modes_equals_explicit_epm_si(basis):
    """V3 for the mode-resolved GN model (THEORY_ADDENDUM §6): (X6m) == (X1m), < 1e-6.

    Same EPM silicon as the elementwise V3; synthetic modes (7 per q, one
    static).  Diagonal Chebyshev moments with doubling on the lifted H, then
    per-mode resolvent coefficients at E + iη − Ω_j.  What would make it fail:
    the mode source built with u instead of conj(u) (the overlap becomes
    u^T c), a wrong umklapp, or Q missing — flips asserted below.  The
    derivative is checked against a finite difference of the explicit sum.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _epm_si as epm
    from common.units import RYD_TO_EV
    run = epm.build()
    rng = np.random.default_rng(4)
    eta = 0.25 / RYD_TO_EV
    bands_a = [2, 3, 4, 5]
    for k in (0, 5):
        modes = [_synthetic_modes(rng, len(run.v[q]) if basis == "planewave" else run.Z[q].shape[1])
                 for q in range(run.nk)]
        E = np.stack([run.E[k][b] + np.array([-0.05, 0.0, 0.04]) for b in bands_a])
        ref, got, der, p = _modes_epm(run, k, bands_a, modes, basis, E, eta)
        err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        print(f"V3m {basis} k={k}: max|Sigma_H| {np.max(np.abs(ref)) * RYD_TO_EV * 1e3:.3f} meV, "
              f"rel err {err:.2e}, degree {p}")
        assert err < 1e-6, err
        for flip in ("mode_conj", "umklapp", "no_Q"):
            if flip == "umklapp" and not np.any(run.G0[:, k]):
                continue
            # EPM H_k is real symmetric in G (V real and even), so T2 sources are
            # real and u vs conj(u) cannot be told apart there: the flip is blind.
            if flip == "mode_conj" and basis == "planewave":
                continue
            bad = _modes_epm(run, k, bands_a, modes, basis, E, eta, flip=flip)[1]
            assert not np.max(np.abs(bad - ref)) / np.max(np.abs(ref)) <= 1e-3, flip
        h = 1e-5
        fd = (_modes_epm(run, k, bands_a, modes, basis, E + h, eta)[0]
              - _modes_epm(run, k, bands_a, modes, basis, E - h, eta)[0]) / (2 * h)
        assert np.max(np.abs(der - fd)) / np.max(np.abs(fd)) < 1e-5


def _x7_case(basis, model_kind, rng):
    """EPM Si on a 3x3x3 grid with the group {E, I·Θ}: stars {k, −k}, wedge rows ±q.

    The basis and model at −q are the inversion images of the wedge row's
    (G -> −G on the density sphere), so the full-zone sum is symmetric.
    """
    import _epm_si as epm
    run = epm.build(kgrid=(3, 3, 3))
    nk = run.nk
    neg = np.array([run.kmq[q, 0] for q in range(nk)])               # index of −q
    wedge = [q for q in range(nk) if q <= neg[q]]
    basis_q, model_q = {}, {}
    for q in wedge:
        nb = len(run.v[q]) if basis == "planewave" else run.Z[q].shape[1]
        model = (tuple(m[0] for m in _synthetic_model(rng, 1, nb)) if model_kind == "elementwise"
                 else _synthetic_modes(rng, nb))
        Z = run.Z[q]
        gw = np.rint(run.kfrac[q] + run.kfrac[neg[q]]).astype(int)   # q_neg + G = −(q + G'')
        if q == neg[q]:                       # a TRIM row is its own image: make it invariant
            src0 = {tuple(m): i for i, m in enumerate(run.dsph[q].miller)}
            P = np.eye(len(run.v[q]))[[src0[tuple(-m - gw)] for m in run.dsph[q].miller]]
            Z = Z + P @ Z                                             # inversion-even columns
            if basis == "planewave":
                model = (tuple(0.5 * (m + P @ m @ P.T) for m in model) if model_kind == "elementwise"
                         else (np.concatenate([model[0]] * 2),
                               np.concatenate([model[1], P @ model[1]], 1) / np.sqrt(2.0),
                               np.concatenate([model[2]] * 2)))
        for qq, sign in ((q, 1), (neg[q], -1)):
            mill = run.dsph[qq].miller
            src = {tuple(m): i for i, m in enumerate(run.dsph[q].miller)}
            perm = np.array([src[tuple(m if sign > 0 else -m - gw)] for m in mill])
            if basis == "planewave":
                P = np.eye(len(mill))[perm]                               # G -> ±G permutation
                mq = (tuple(P @ m @ P.T for m in model) if model_kind == "elementwise"
                      else (model[0], P @ model[1], model[2]))
                basis_q[qq] = None
            else:
                mq = model
                basis_q[qq] = Z[perm]
            model_q[qq] = mq
    return run, neg, wedge, basis_q, model_q


@pytest.mark.parametrize("basis,kind", [("l2", "elementwise"), ("planewave", "elementwise"),
                                        ("l2", "modes")])
def test_star_wedge_assembly_x7(basis, kind):
    """(X7): the wedge sum with star sizes and the k-star/multiplet mean == the full-zone sum.

    EPM Si 3x3x3, group {E, I·Θ} (stars {k, −k}); the reference sums every q
    of the zone explicitly, the driver ``sigma_high_band_tail`` sums only the
    wedge rows (m = 2 off the TRIM points) through the production band-free
    chain (lifted H, Q, Chebyshev).  What would make it fail: dropping the
    star size m, or evaluating only k itself instead of the k-star mean
    (f(k, −q) = f(−k, q) ≠ f(k, q)) — both flips asserted.  A QP window that
    cuts a degenerate multiplet also breaks it (measured 1e-3 with bands 1–6
    at this k, where 6 and 7 are a pair): the adapter must gate on that.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _epm_si as epm
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    from common.units import RYD_TO_EV
    rng = np.random.default_rng(9)
    run, neg, wedge, basis_q, model_q = _x7_case(basis, kind, rng)
    L, grid, nk = run.n_retained, run.grid, run.nk
    eta = 0.25 / RYD_TO_EV
    bands = [1, 2, 3, 4, 5]                    # whole multiplets at k0 (6 and 7 are a pair)
    k0 = 4                                                     # a generic k, −k distinct
    E = np.stack([run.E[k0][b] + np.array([-0.03, 0.0]) for b in bands])
    # reference: every q of the zone, multiplet mean at k0
    ref = np.zeros(E.shape, complex)
    phi = epm.box(run, k0, run.U[k0][:, bands].T)
    for q in range(nk):
        kp = run.kmq[q, k0]
        prod = phi[:, None] * np.conj(epm.box(run, kp, run.U[kp][:, L:].T))[None] \
            * epm.phase(run, run.G0[q, k0])
        ft = np.fft.fftn(prod.reshape(prod.shape[:2] + grid), axes=(-3, -2, -1),
                         norm="forward").reshape(prod.shape)[..., run.dsph[q].flat]
        c = ft if basis == "planewave" else _ref_coefficients(ft, basis_q[q], run.v[q], basis)
        for ia in range(len(bands)):
            f = X.explicit_sigma_high if kind == "elementwise" else X.explicit_sigma_high_modes
            ref[ia] += f(c[ia][None], run.E[kp][L:][None], tuple(m[None] for m in model_q[q]),
                         E[ia], eta=eta, nk=nk)
    ref = X.multiplet_mean(ref[None], run.E[k0][bands][None])[0]
    # the driver on the wedge
    ng = max(len(s.flat) for s in run.sph)
    flat = np.zeros((nk, ng), np.int64)
    mask = np.zeros((nk, ng))
    Hp = np.zeros((nk, ng, ng), complex)
    UL = np.zeros((nk, ng, L), complex)
    a_k = np.array([run.E[k][L] for k in range(nk)])
    b_k = np.array([run.E[k][-1] for k in range(nk)]) + 1e-3
    for k in range(nk):
        n = len(run.sph[k].flat)
        flat[k, :n], mask[k, :n] = run.sph[k].flat, 1.0
        Hp[k, :n, :n] = run.H[k] + (run.U[k][:, :L] * (a_k[k] - run.E[k][:L])) @ run.U[k][:, :L].conj().T
        UL[k, :n] = run.U[k][:, :L]
    Hp, ULj = jnp.asarray(Hp), jnp.asarray(UL)
    apply_H = lambda kt, Xv: jnp.einsum("tgh,tmsh->tmsg", Hp[kt], Xv)
    project = lambda kt, Xv: Xv - jnp.einsum("tgl,tmsl->tmsg", ULj[kt],
                                             jnp.einsum("tgl,tmsg->tmsl", ULj[kt].conj(), Xv))

    def tail(flip=None):
        rows = []
        for q in (wedge if flip != "full" else range(nk)):
            Zhat = (jnp.eye(len(run.v[q]), dtype=complex) if basis == "planewave"
                    else X.dual_basis(basis_q[q], run.v[q], metric=basis)[0])
            m = 1 if (q == neg[q] or flip in ("no_m", "full")) else 2
            rows.append(dict(q=run.kfrac[q], m=m, model=(kind, model_q[q]),
                             dual_box=X.scatter_to_box(jnp.asarray(Zhat).T, run.dsph[q].flat, grid)))
        star_of = (np.minimum(np.arange(nk), neg) if flip not in ("no_star", "full")
                   else np.arange(nk))
        e_qp = np.stack([run.E[k][bands] for k in range(nk)])
        t = X.sigma_high_band_tail(
            rows, np.array([k0]), kvecs=run.kfrac, star_of=star_of, e_qp=e_qp,
            orbital_box=lambda k: epm.box(run, k, run.U[k][:, bands].T).reshape((-1, 1) + grid),
            sphere=lambda kt: (flat[kt], mask[kt]), apply_H=apply_H, project=project,
            interval=lambda kt: (a_k[kt], b_k[kt]), E_range=(E.min(), E.max()),
            eta=eta, nk=nk, rel_tol=1e-12)
        return X.evaluate_tail(t, E[None])[0][0], t["n_apply"]
    got, n_apply = tail()
    err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    print(f"X7 {basis}/{kind}: {len(wedge)} wedge rows of {nk}, rel err {err:.2e}, "
          f"H-applications {n_apply}")
    assert err < 1e-6, err
    for flip in ("no_m", "no_star"):
        bad = tail(flip)[0]
        assert np.max(np.abs(bad - ref)) / np.max(np.abs(ref)) > 1e-3, flip


def _t3_epm(run, bands, modes, E, eta, n_xi, *, flip=None, seed=0):
    """T3 (THEORY_ADDENDUM §7) on EPM Si over the full zone, E ``(nk, n_a, n_E)``: Σ of that shape."""
    import _epm_si as epm
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    from isdf import xi_fit as XF
    from ffi.fft import xla_reference
    from solvers.high_band_resolvent import chebyshev_moment_sum
    L, grid, nk = run.n_retained, run.grid, run.nk
    n_r = int(np.prod(grid))
    u = np.stack([epm.box(run, k, run.U[k][:, bands].T) for k in range(nk)])   # (nk, n_a, n_r)
    g = []
    for q in range(nk):
        Zhat = np.asarray(X.dual_basis(run.Z[q], run.v[q], metric="l2")[0])
        dual = np.asarray(X.scatter_to_box(jnp.asarray(Zhat).T, run.dsph[q].flat, grid)).reshape(-1, n_r)
        g.append(modes[q][1].T @ dual)                                         # ĝ_jq (K, n_r)
    pairs = [[(k, q) for k in range(nk) for q in range(nk) if run.kmq[q, k] == kp] for kp in range(nk)]
    ph = lambda G0: epm.phase(run, G0)
    rng = np.random.default_rng(seed)
    sk = []
    n_draw = max(2, -(-2 * n_xi // (nk * nk)))                      # sketch rows >= 2 N_xi
    for kp in range(nk):
        for k, q in pairs[kp]:
            A = ph(run.G0[q, k])[:, None] * np.conj(g[q]).T
            for _ in range(n_draw):
                sk.append((A @ rng.normal(size=A.shape[1])) * (u[k].T @ rng.normal(size=u.shape[1])))
    pts = XF.select_points(np.stack(sk), n_xi)
    ng = max(len(sp.flat) for sp in run.sph)
    flat = np.zeros((nk, ng), np.int64)
    mask = np.zeros((nk, ng), bool)
    for kp in range(nk):
        flat[kp, :len(run.sph[kp].flat)], mask[kp, :len(run.sph[kp].flat)] = run.sph[kp].flat, True
    with xla_reference():
        fit = XF.fit_xi(np.moveaxis(u, 1, 2), [(-run.kfrac[q], np.conj(g[q])) for q in range(nk)],
                        pts, kvecs=run.kfrac, grid=grid,
                        sphere_G=np.stack(np.unravel_index(flat, grid), -1), sphere_mask=mask)
    kf = run.kfrac
    a_k = np.array([run.E[k][L] for k in range(nk)])
    b_k = np.array([run.E[k][-1] for k in range(nk)]) + 1e-3
    om = np.concatenate([m[0] for m in modes])
    x_min, x_max = a_k.min() + om.min() - E.max(), b_k.max() + om.max() - E.min()
    tau, alpha, _ = X.tail_laplace_rule(x_min, x_max, rel_tol=1e-11)
    e_ref = float(E.max())
    Gl, G0 = [], []
    for kp in range(nk):
        S = np.asarray(fit["xi"][kp][:, :len(run.sph[kp].flat)]) / np.sqrt(n_r)   # (n_xi, nG)
        UL = run.U[kp][:, :L]
        S = S - (S @ UL.conj()) @ UL.T
        Hl = run.H[kp] + (UL * (a_k[kp] - run.E[kp][:L])) @ UL.conj().T
        coef = X.node_coefficients(a_k[kp], b_k[kp], tau, alpha, e_ref, om.min(), x_min,
                                   rel_tol=1e-11)
        gl = chebyshev_moment_sum(lambda V, Hl=jnp.asarray(Hl): jnp.einsum("gh,...h->...g", Hl, V),
                                  jnp.asarray(S)[None], a_k[kp], b_k[kp], jnp.asarray(coef)[:, None],
                                  gram=True, vec_ndim=1)[:, 0]                  # (n_tau, n_xi, n_xi)
        phk = XF.point_phase(kf[kp], pts, grid)
        if flip == "no_kphase":
            phk = np.ones_like(phk)
        pp = phk[:, None] * np.conj(phk)[None, :]
        Gl.append(np.asarray(gl) * pp[None])
        G0.append((np.conj(S) @ S.T) * pp)
    Gl = np.moveaxis(np.stack(Gl), 0, 1)
    G0 = np.stack(G0)
    Wl, Wst = [], []
    for q in range(nk):
        gq = g[q][:, pts] * XF.point_phase(kf[q], pts, grid)[None]
        if flip == "conj_g":
            gq = np.conj(gq)
        wl, wst = X.t3_w_tilde(gq, modes[q][0], tau, modes[q][2])
        Wl.append(np.asarray(wl)); Wst.append(np.asarray(wst))
    Wl = np.moveaxis(np.stack(Wl), 0, 1)
    psi = u[:, :, pts] * XF.point_phase(kf, pts, grid)[:, None, :]
    A, C = X.t3_amplitudes(jnp.asarray(Gl), jnp.asarray(G0), jnp.asarray(Wl), jnp.asarray(np.stack(Wst)),
                           jnp.asarray(psi), run.kgrid)
    return X.evaluate_on_shell(np.asarray(A)[:, :, None, :], np.asarray(C)[:, :, None], tau, alpha,
                               E, e0=e_ref, eta=eta, nk=nk)[0]


def test_t3_converges_to_mode_tail_epm_si():
    """T3 (§7): product-ISDF Σ^H on a k-grid convolution == the exact mode tail as N_ξ grows.

    EPM Si 2x2x2, synthetic modes (7 per q, one static) in the L2 ζ dual basis,
    QP bands 1-5 at every k.  The reference is the explicit band sum of the
    mode model with L2-fitted coefficients (``explicit_sigma_high_modes``).  With
    N_ξ at the products' rank the interpolation is exact, so T3 must agree to
    ~1e-8; the ladder must decrease.  What would make it fail: dropping the
    Bloch phase e^{ik'·(r_ν−r_ν')} on G (the k-convolution then mixes
    gauges), or g instead of conj(g) in W̃ — flips asserted.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _epm_si as epm
    from gw import sigma_high_band as X
    from common.units import RYD_TO_EV
    run = epm.build()
    rng = np.random.default_rng(4)
    eta = 0.25 / RYD_TO_EV
    bands = [1, 2, 3, 4, 5]
    modes = [_synthetic_modes(rng, run.Z[q].shape[1]) for q in range(run.nk)]
    L = run.n_retained
    Ek = np.stack([np.stack([run.E[k][b] + np.array([0.0]) for b in bands]) for k in range(run.nk)])
    ref = np.zeros((run.nk, len(bands), 1), complex)
    for k in range(run.nk):
        phi = epm.box(run, k, run.U[k][:, bands].T)
        for q in range(run.nk):
            kp = run.kmq[q, k]
            prod = phi[:, None] * np.conj(epm.box(run, kp, run.U[kp][:, L:].T))[None] \
                * epm.phase(run, run.G0[q, k])
            ft = np.fft.fftn(prod.reshape(prod.shape[:2] + run.grid), axes=(-3, -2, -1),
                             norm="forward").reshape(prod.shape)[..., run.dsph[q].flat]
            c = _ref_coefficients(ft, run.Z[q], run.v[q], "l2")
            for ia in range(len(bands)):
                ref[k, ia] += X.explicit_sigma_high_modes(
                    c[ia][None], run.E[kp][L:][None], tuple(m[None] for m in modes[q]),
                    Ek[k, ia], eta=eta, nk=run.nk)
    errs = {}
    for n_xi in (24, 48, 96, 300):
        got = _t3_epm(run, bands, modes, Ek, eta, n_xi)
        errs[n_xi] = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    print("T3 rel err by N_xi:", errs)
    assert errs[300] < 1e-6
    assert errs[24] > errs[96]
    for flip in ("no_kphase", "conj_g"):
        bad = _t3_epm(run, bands, modes, Ek, eta, 300, flip=flip)
        assert np.max(np.abs(bad - ref)) / np.max(np.abs(ref)) > 1e-3, flip



def test_t3_executor_static_complement_epm_si(monkeypatch):
    """The static remainder W_c^cut(0) = −Σ_j r r† (P2c, ``fit.wc0_cut``, ``ppm_mode_weak =
    static``) in the T3 tail on the executor: ½ W_cut ∘ ⟨s|Q|s⟩ over the excluded bands (the E6
    term) as one more kernel call with the static Gram G⁰ = (QS)†(QS) at the parents.

    EPM Si 3x3x3 {E, I} + TRS, the executor test's model plus one static field per wedge row
    (symmetrized: 2 per row, 4 at Γ).  Reference: the explicit excluded-band sum with the static
    term −½ Σ_j |⟨h| ĝ^st*_j u_a⟩|².  N_ξ (720) above the product rank: exact, < 1e-8.  What would
    make it fail: the static term dropped (asserted: the reference without it is > 1e-3 away,
    and so is the tail run without the static fields), a sign or the ½ wrong, G⁰ not the
    zeroth moment alone.
    """
    if len(jax.devices("cpu")) < 4:
        pytest.skip("needs four virtual CPU devices")
    from types import SimpleNamespace as NS
    from gw import sigma_high_band as X
    from common.units import RYD_TO_EV
    from ffi import fft as F
    case = _t3_symmetric_case(n_static=1)
    eta = 0.25 / RYD_TO_EV
    ref = _t3_symmetric_reference(case, eta)
    ref_dyn = _t3_symmetric_reference(case, eta, static=False)
    parents = np.asarray(case.sym.kirr_fullids)
    scale = float(np.max(np.abs(ref)))

    def run(st):
        monkeypatch.setattr(X, "_tail_setup", lambda **kw: st)
        with F.xla_reference():
            tail = X.sigma_high_band_t3(fit=None, V_wedge=None, config=None, meta=NS(n_rmu=240),
                                        wfn=None, sym=None, band_slices=None, mesh_xy=None,
                                        xi_ratio=3.0, print_fn=lambda *a: None, rel_tol=1e-11)
        return X.t3_on_shell(tail, 0.0, eta=eta).on_shell(case.e_qp)[0][parents], tail
    got, tail = run(case.st)
    err = float(np.max(np.abs(got - ref))) / scale
    gap = float(np.max(np.abs(ref - ref_dyn))) / scale
    print(f"T3 executor + static remainder vs explicit {err:.2e} (static term {gap:.2e} of "
          f"max |Sigma_H|; N_xi {tail['n_xi']}, {tail['n_static']} static fields)")
    assert tail["n_static"] > 0 and gap > 1e-3
    assert err < 1e-8
    bare = dict(case.st, rows=[dict(r, K_st=0, g_st=r["g_st"][:0]) for r in case.st["rows"]])
    without, _ = run(bare)
    assert np.max(np.abs(without - ref)) / scale > 1e-3


def test_select_points_matches_lapack_qrcp():
    """``isdf.xi_fit.select_points`` (the production orbit-blocked QRCP,
    ``centroid.sketch_select``) in its sequential order == LAPACK geqp3 pivots, and
    whole orbits (blocked default order) when orbit labels are given.

    A random complex (n_s x n_r) sketch with a decaying column scale (distinct
    pivots): singleton groups must give the first n_xi geqp3 pivots as a set.  Box
    points of a 6^3 grid under inversion r -> -r (orbits of size 1 or 2): the chosen
    set must be a union of orbits within the budget.  What would make it fail: not
    deflating the residual (the same column wins twice or the order follows the raw
    norms), or taking a pivot without its orbit partner.
    """
    import scipy.linalg as sla
    from isdf.xi_fit import select_points
    rng = np.random.default_rng(0)
    n_s, n_r, n_xi = 60, 400, 40
    Y = (rng.normal(size=(n_s, n_r)) + 1j * rng.normal(size=(n_s, n_r))) * np.exp(-np.linspace(0, 3, n_r))[None]
    Y = Y[:, rng.permutation(n_r)]
    _, _, piv = sla.qr(Y, mode="economic", pivoting=True)
    got = select_points(Y, n_xi, block_orbits=1, gamma=1.0)
    assert set(got.tolist()) == set(piv[:n_xi].tolist())
    assert len(set(got.tolist())) == n_xi
    n = 6
    idx = np.arange(n ** 3)
    ijk = np.stack(np.unravel_index(idx, (n,) * 3), -1)
    inv = np.ravel_multi_index(tuple(((-ijk) % n).T), (n,) * 3)
    orbit = np.minimum(idx, inv)
    Y = rng.normal(size=(80, n ** 3)) + 1j * rng.normal(size=(80, n ** 3))
    got = select_points(Y, 31, orbit=orbit)
    s_ = set(got.tolist())
    assert 30 <= len(s_) <= 31 and all(int(inv[i]) in s_ for i in s_)


def _epm_inversion_sym(run):
    """A SymMaps on the EPM Si grid with the group {E, I} (inversion about the origin) + TRS."""
    import warnings
    from types import SimpleNamespace as NS
    from symmetry_maps import SymMaps
    kg = np.asarray(run.kgrid)
    coords = np.indices(tuple(kg)).reshape(3, -1).T
    reps = np.asarray(sorted({min(tuple(k), tuple((-k) % kg)) for k in coords}))
    a = 10.26
    avec = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    system = NS(kgrid=kg, shift=np.zeros(3), kpoints=reps / kg, nkpts=len(reps), ntran=2,
                sym_matrices=np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
                translations=np.zeros((2, 3)), trs_holds=True, avec=avec,
                bvec=2 * np.pi * np.linalg.inv(avec).T, nspinor=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return SymMaps(system), system


def test_nu_basis_green_unfold_epm_si():
    """Executor step 1: an orbit-closed ν point set is a centroid basis whose k-unfold
    transports the excluded-band Green from k parents to the full zone.

    EPM Si 3x3x3, group {E, I} + TRS (stars {k, −k}).  ν: whole orbits of the box
    points (``box_point_orbits``, the centroid convention) chosen by pivoting.
    G_k(ν, ν') = Σ_{h∉L} w_h u_hk(r_ν) conj(u_hk(r_ν')) (periodic parts) is built at
    the parents only, packed, unfolded by ``build_centroid_k_unfold_plan(...)
    .unfold_operator`` and compared with the direct G at every k.  What would make it
    fail: a ν set that is not closed (no plan), or the Green in the wrong phase
    convention for the centroid unfold (Bloch vs periodic) — the failing variant is
    asserted to miss.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import _epm_si as epm
    from common.centroid_basis import PackedCentroidBasis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw import complement_green as CG
    from isdf.xi_fit import select_points
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    run = epm.build(kgrid=(3, 3, 3))
    sym, system = _epm_inversion_sym(run)
    grid, nk, L = run.grid, run.nk, run.n_retained
    orbit = CG.box_point_orbits(sym, grid)
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(64, int(np.prod(grid)))) + 1j * rng.normal(size=(64, int(np.prod(grid))))
    pts = select_points(Y, 30, orbit=orbit)
    idx = np.stack(np.unravel_index(pts, grid), -1).astype(np.int32)
    packed = PackedCentroidBasis.build(idx, sym, grid, mesh)
    plan = build_centroid_k_unfold_plan(sym, idx, grid, mesh, nspinor=1,
                                        parent_k_frac=system.kpoints, layout=packed.layout)
    kint = np.rint(run.kfrac * np.asarray(run.kgrid)).astype(int)
    full_int = np.asarray(sym.kvecs_asints) % np.asarray(run.kgrid)
    order = [int(np.flatnonzero(np.all(full_int == k, axis=1))[0]) for k in kint]   # epm k -> sym row

    def green(k, bloch):
        u = epm.box(run, k, run.U[k][:, L:].T)[:, pts]                       # (n_h, n_ν)
        if bloch:
            r = idx / np.asarray(grid, float)
            u = u * np.exp(2j * np.pi * (r @ run.kfrac[k]))[None]
        w = np.exp(-0.3 * run.E[k][L:])
        return np.einsum("h,hm,hn->mn", w, u, np.conj(u))

    parents = np.asarray(plan.parent_full_rows)
    epm_of_sym = {s: e for e, s in enumerate(order)}
    errs = {}
    for bloch in (False, True):
        face = np.stack([green(epm_of_sym[int(s)], bloch) for s in parents])[:, :, None, :, None]
        face = packed.pack_host(packed.pack_host(face, axis=1), axis=3)
        dev = jax.device_put(jnp.asarray(face), NamedSharding(mesh, P(None, "x", None, "y", None)))
        full = np.asarray(plan.unfold_operator(dev))
        full = packed.unpack_host(packed.unpack_host(full, axis=1), axis=3)[:, :, 0, :, 0]
        ref = np.stack([green(e, bloch) for e in range(nk)])
        errs[bloch] = max(float(np.max(np.abs(full[order[e]] - ref[e]))) for e in range(nk)) \
            / float(np.max(np.abs(ref)))
    print(f"nu-basis Green unfold rel err: periodic {errs[False]:.2e}, Bloch {errs[True]:.2e}; "
          f"{len(pts)} points, {len(parents)} parents of {nk}")
    assert min(errs.values()) < 1e-12
    assert max(errs.values()) > 1e-3


def _t3_symmetric_case(n_modes=2, bands=(0, 1, 2, 3), seed=5, n_static=0):
    """EPM Si 3x3x3 under {E, I} + TRS on the executor's carriers: the run objects of
    ``sigma_high_band._tail_setup`` in the symmetry tables' full-zone order, synthetic
    modes on the q WEDGE only, made invariant under each wedge row's little group
    (Reynolds: the modes' images under every operation that fixes q, same poles).
    ``n_static``: static remainder fields per row (``g_st``, weight −1), symmetrized alike."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jax.numpy as jnp
    import _epm_si as epm
    from types import SimpleNamespace as NS
    from symmetry_maps import unfold_reciprocal_carriers
    from gw import complement_green as CG
    from gw.v_q_g_flat import q_wedge
    from common.centroid_basis import PackedCentroidBasis
    cpu = jax.devices("cpu")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    run = epm.build(kgrid=(3, 3, 3))
    sym, system = _epm_inversion_sym(run)
    grid, nk, L = run.grid, run.nk, run.n_retained
    kg = np.asarray(run.kgrid)
    kint = np.rint(run.kfrac * kg).astype(int) % kg
    full = np.asarray(sym.kvecs_asints) % kg
    epm_of = np.array([int(np.flatnonzero(np.all(kint == r, axis=1))[0]) for r in full])
    # μ-free q wedge tables (any centroid set gives the same rows; the tail reads q, irr, sym)
    probe = np.zeros((1, 3), np.int32)
    tables = q_wedge(sym=sym, centroid_indices=probe,
                     meta=NS(kgrid=tuple(run.kgrid),
                             mu_basis=PackedCentroidBasis.build(probe, sym, grid, mesh)),
                     context="test")[0]
    rng = np.random.default_rng(seed)
    S_all = np.asarray(sym.sym_mats_k)
    rows = []
    m_r = np.bincount(np.asarray(tables["irr_idx"]), minlength=len(tables["q_irr_frac"]))
    for ir, q in enumerate(np.asarray(tables["q_irr_frac"])):
        miller, flat, _ = epm._sphere(q, run.bvec, grid, run.ecut_rho)
        D = len(flat)
        little = [r for r in range(S_all.shape[0])
                  if np.allclose(np.mod(S_all[r] @ q - q + 0.5, 1.0) - 0.5, 0.0, atol=1e-9)]
        slot = {tuple(m): i for i, m in enumerate(miller)}

        def reynolds(g0):                  # the fields' images under the little group of q
            gs = []
            for r in little:
                umk = np.rint(q - S_all[r] @ q).astype(int)
                img = np.asarray(sym.unfold_wavefunction(g0[:, None, :], row=r, g_parent=miller))[:, 0]
                Gp = np.asarray(unfold_reciprocal_carriers(S_all[r], miller, umk))
                out = np.zeros_like(img)
                out[:, [slot[tuple(m)] for m in Gp]] = img
                gs.append(out / np.sqrt(len(little)))
            return np.concatenate(gs)
        g0 = (rng.normal(size=(n_modes, D)) + 1j * rng.normal(size=(n_modes, D))) / np.sqrt(D)
        om0 = np.sort(0.5 + 1.2 * rng.random(n_modes))
        g = reynolds(g0)
        gst = (reynolds((rng.normal(size=(n_static, D)) + 1j * rng.normal(size=(n_static, D)))
                        / np.sqrt(D)) if n_static else np.zeros((0, D), complex))
        rows.append(dict(q=q, m=int(m_r[ir]), K=g.shape[0], omega=np.tile(om0, len(little)),
                         g=jnp.asarray(g), K_st=gst.shape[0], g_st=jnp.asarray(gst),
                         flat=flat, miller=miller))
    # orbitals, lifted H and the retained block in the tables' k order
    bands = list(bands)
    ng = max(len(run.sph[e].flat) for e in epm_of)
    flat = np.zeros((nk, ng), np.int64)
    msk = np.zeros((nk, ng))
    psi = np.zeros((nk, len(bands), 1, ng), complex)
    Hp = np.zeros((nk, ng, ng), complex)
    ULp = np.zeros((nk, ng, L), complex)
    a_k = np.array([run.E[e][L] for e in epm_of])
    b_k = np.array([run.E[e][-1] for e in epm_of]) + 1e-3
    for s, e in enumerate(epm_of):
        n = len(run.sph[e].flat)
        flat[s, :n], msk[s, :n] = run.sph[e].flat, 1.0
        psi[s, :, 0, :n] = run.U[e][:, bands].T
        Hp[s, :n, :n] = run.H[e] + (run.U[e][:, :L] * (a_k[s] - run.E[e][:L])) @ run.U[e][:, :L].conj().T
        ULp[s, :n] = run.U[e][:, :L]
    kvecs = run.kfrac[epm_of]
    e_qp = np.stack([run.E[e][bands] for e in epm_of])
    entries = []
    for ir, r in enumerate(rows):
        kp, G0 = CG.k_minus_q_tables(kvecs, r["q"])
        entries += [(ir, k, int(kp[k]), G0[k]) for k in range(nk)]
    Hj, ULj = jnp.asarray(Hp), jnp.asarray(ULp)

    def moments_high(ctx, S, *, n_moments=None, gram, consume=None, init=None, coef=None,
                     mesh=None):
        from solvers.high_band_resolvent import chebyshev_moments, chebyshev_moment_sum
        sel = np.asarray(ctx["k_rows"])
        S = jnp.asarray(S)
        U, H = ULj[sel], Hj[sel]
        S = S - jnp.einsum("kgl,kxsl->kxsg", U, jnp.einsum("kgl,kxsg->kxsl", U.conj(), S))
        apply_H = lambda V: jnp.einsum("kgh,kxsh->kxsg", H, V)
        if coef is not None:
            return chebyshev_moment_sum(apply_H, S, a_k[sel], b_k[sel], jnp.asarray(coef),
                                        gram=gram, vec_ndim=2)
        return chebyshev_moments(apply_H, S, a_k[sel], b_k[sel], n_moments, gram=gram,
                                 vec_ndim=2, consume=consume, init=init)

    import time
    n_occ = 4                                            # Si: 4 valence bands, a gap above
    u_occ = np.stack([epm.box(run, e, run.U[e][:, :n_occ].T) for e in epm_of])
    u_occ = u_occ.reshape((nk, n_occ, 1) + tuple(grid))
    st = dict(t0=time.perf_counter(), hbr=NS(chebyshev_moments_high=moments_high), lo=bands[0],
              hi=bands[-1] + 1, ctx={"k_rows": np.arange(nk), "nk": nk,
                                     "arr": {"u_occ_r": jnp.asarray(u_occ)}},
              kvecs=kvecs, nk=nk, kin=np.zeros((nk, ng)),
              psi_L=jnp.asarray(np.moveaxis(ULp, 2, 1)[:, :, None, :]),
              star_of=np.asarray(sym.irr_idx_k), e_qp=e_qp, grid=grid, flat=jnp.asarray(flat),
              mask=jnp.asarray(msk), psi=jnp.asarray(psi), n_a=len(bands), ns=1, a_k=a_k,
              b_k=b_k, rows=rows, om_min=min(float(r["omega"].min()) for r in rows),
              E_max=float(e_qp.max()) + 0.05, w_mode=0.0, entries=entries, p=0,
              tables=dict(full_rows=np.asarray(sym.q_irr_full_idx)), sym=sym,
              kgrid=tuple(run.kgrid), mesh_xy=mesh)
    return NS(run=run, sym=sym, mesh=mesh, st=st, tables=tables, epm_of=epm_of, kvecs=kvecs,
              rows=rows, bands=bands, e_qp=e_qp)


def _unfold_mode_fields(rows, sym, tables, kgrid):
    """The mode fields g_jq on EVERY q of the zone from the wedge rows: the references' unfold
    (sphere coefficients through ``SymMaps.unfold_wavefunction``), independent of the
    executor's pull-back gathers on the box (``complement_green.field_star``).

    ``rows`` per wedge row: ``q`` (3,) crystal (the wedge representative,
    ``tables['q_irr_frac']``), ``g`` ``(K, D)`` sphere coefficients and ``miller``
    ``(D, 3)`` their G labels.  g̃_jq(r) = e^{iq·r} ĝ_jq(r) is a scalar field of
    momentum q in the kernel W_c(r, r'; q) = Σ_j (…) g̃_j(r) g̃*_j(r'), and
    W_c(Sr + τ, Sr' + τ; Sq) = W_c(r, r'; q), W_c(r, r'; −q) = conj W_c(r, r'; q):
    it transforms as an ns = 1 wavefunction.  So the field at full q is the
    service's own action ``SymMaps.unfold_wavefunction`` on its wedge parent with
    the q table's operation row (``tables['irr_idx']``, ``tables['sym_idx']``), on
    the carriers ``unfold_reciprocal_carriers(S, G, q − S q_parent)`` (the WFN
    loader's convention).  The modes at q are those of W at q up to a unitary
    mixing of degenerate poles, which no consumer sees.

    Returns ``[(q (3,), coef (K, D) complex, miller (D, 3) int)]`` in full-zone
    order (``sym.kvecs_asints``); q is the BGW-wrapped representative.
    """
    from symmetry_maps import bgw_integer_q_to_fractional, unfold_reciprocal_carriers
    kg = np.asarray(kgrid, np.int64).reshape(3)
    q_full = bgw_integer_q_to_fractional(np.asarray(sym.kvecs_asints, np.int64), kg)
    irr = np.asarray(tables["irr_idx"], np.int64)
    ops = np.asarray(tables["sym_idx"], np.int64)
    S_all = np.asarray(sym.sym_mats_k, np.int64)
    if irr.shape != (q_full.shape[0],) or ops.shape != irr.shape:
        raise ValueError("_unfold_mode_fields: the q tables do not cover the zone")
    out = []
    for iq in range(q_full.shape[0]):
        r = rows[int(irr[iq])]
        S = S_all[int(ops[iq])]
        shift = q_full[iq] - S @ np.asarray(r["q"], np.float64)
        umklapp = np.rint(shift).astype(np.int64)
        if not np.allclose(shift, umklapp, atol=1e-8):
            raise ValueError(f"_unfold_mode_fields: operation {int(ops[iq])} does not map the "
                             f"wedge row of q {iq} onto it (q - S q_par = {shift.tolist()})")
        g = np.asarray(r["g"])[:, None, :]
        coef = np.asarray(sym.unfold_wavefunction(g, row=int(ops[iq]),
                                                  g_parent=np.asarray(r["miller"])))[:, 0, :]
        miller = np.asarray(unfold_reciprocal_carriers(S, np.asarray(r["miller"]), umklapp),
                            np.int64)
        out.append((q_full[iq], coef, miller))
    return out


def _t3_symmetric_reference(case, eta, static=True):
    """Σ^H at E = ε_a, every k parent: the explicit excluded-band sum of the mode model over
    EVERY q of the zone (fields at non-wedge q from :func:`_unfold_mode_fields`), multiplet-averaged;
    with ``static``, the static remainder −½ Σ_j |⟨h| ĝ^st*_j u_a⟩|² of each row's ``g_st``."""
    import _epm_si as epm
    from gw import sigma_high_band as X
    from gw import complement_green as CG
    run, sym, st = case.run, case.sym, case.st
    grid, L, nk = run.grid, run.n_retained, run.nk
    n_r = int(np.prod(grid))
    kg = np.asarray(run.kgrid)
    kint = np.rint(case.kvecs * kg).astype(int) % kg
    fields = _unfold_mode_fields(case.rows, sym, case.tables, run.kgrid)
    st_rows = [dict(r, g=r["g_st"]) for r in case.rows]
    fields_st = (_unfold_mode_fields(st_rows, sym, case.tables, run.kgrid)
                 if static and any(r["K_st"] for r in case.rows) else [None] * len(fields))
    parents = np.asarray(sym.kirr_fullids)
    ref = np.zeros((len(parents), len(case.bands)), complex)

    def box_of(coef, miller):
        gb = np.zeros((coef.shape[0], n_r), complex)
        gb[:, CG.flat_box_index(miller, grid)] = coef
        return np.fft.ifftn(gb.reshape((-1,) + grid), axes=(-3, -2, -1),
                            norm="forward").reshape(-1, n_r)
    for p, kp in enumerate(parents):
        ua = epm.box(run, case.epm_of[kp], run.U[case.epm_of[kp]][:, case.bands].T)
        for (q, coef, miller), fst, qom in zip(fields, fields_st, [
                case.rows[i]["omega"] for i in np.asarray(case.tables["irr_idx"])]):
            k2 = int(np.flatnonzero(np.all(kint == np.rint((case.kvecs[kp] - q) * kg).astype(int) % kg,
                                           axis=1))[0])
            G0 = np.rint(case.kvecs[kp] - q - case.kvecs[k2]).astype(int)
            gb = box_of(coef, miller)
            uh = epm.box(run, case.epm_of[k2], run.U[case.epm_of[k2]][:, L:].T)
            o = np.einsum("hr,jr,ar->ajh", np.conj(uh), np.conj(gb) * epm.phase(run, G0)[None],
                          ua) / n_r
            eh = run.E[case.epm_of[k2]][L:]
            for ia in range(len(case.bands)):
                den = case.e_qp[kp, ia] - eh[None, :] - qom[:, None] + 1j * eta
                ref[p, ia] += np.sum(0.5 * qom[:, None] * np.abs(o[ia]) ** 2 / den) / nk
            if fst is not None:
                ost = np.einsum("hr,jr,ar->ajh", np.conj(uh),
                                np.conj(box_of(fst[1], fst[2])) * epm.phase(run, G0)[None], ua) / n_r
                ref[p] += -0.5 * np.sum(np.abs(ost) ** 2, axis=(1, 2)) / nk
    return X.multiplet_mean(ref[:, :, None], case.e_qp[parents])[:, :, 0]


def _t3_plain_zone(case, pts, tau, alpha, e_ref, eta):
    """The plain-array T3 (``t3_amplitudes``: no symmetry, every k' and q of the zone) on the
    executor's own points: ξ fitted at EVERY k' on every q's products, G at every k', W at
    every q from the unfolded fields, one FFT convolution.  Σ^H at E = ε_a on the parents."""
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    from gw import complement_green as CG
    from isdf import xi_fit as XF
    run, sym, st = case.run, case.sym, case.st
    grid, nk, kg = run.grid, run.nk, np.asarray(run.kgrid)
    n_r = int(np.prod(grid))
    kint = np.rint(case.kvecs * kg).astype(int) % kg
    cord = np.ravel_multi_index(tuple(kint.T), tuple(kg))            # sym row -> C-order index
    fields = _unfold_mode_fields(case.rows, sym, case.tables, run.kgrid)
    om = [case.rows[i]["omega"] for i in np.asarray(case.tables["irr_idx"])]
    gbox = [np.asarray(CG.scatter_to_box(jnp.asarray(c), jnp.asarray(CG.flat_box_index(m, grid)), grid)
                       ).reshape(-1, n_r) for _, c, m in fields]
    ubox = [np.asarray(CG.scatter_to_box(st["psi"][k], st["flat"][k], grid)).reshape(-1, n_r)
            for k in range(nk)]
    n_xi = len(pts)
    G_l = np.zeros((len(tau), nk, n_xi, n_xi), complex)
    from ffi.fft import xla_reference
    with xla_reference():
        fit = XF.fit_xi(np.stack([u.T for u in ubox]), [(-q, np.conj(gb)) for (q, _, _), gb in
                                                        zip(fields, gbox)],
                        pts, kvecs=case.kvecs, grid=grid,
                        sphere_G=np.stack(np.unravel_index(np.asarray(st["flat"]), grid), -1),
                        sphere_mask=np.asarray(st["mask"]) > 0)
    for kp in range(nk):
        S = np.asarray(fit["xi"][kp]) / np.sqrt(n_r)                     # gather_from_box's norm
        coef = X.node_coefficients(st["a_k"][kp], st["b_k"][kp], tau, alpha, e_ref, st["om_min"],
                                   st["a_k"].min() + st["om_min"] - st["E_max"], rel_tol=1e-11)
        g = np.asarray(st["hbr"].chebyshev_moments_high(
            {"k_rows": np.array([kp])}, jnp.asarray(S)[None, :, None, :], coef=coef[:, None],
            gram=True))[:, 0]
        ph = XF.point_phase(case.kvecs[kp], pts, grid)
        G_l[:, cord[kp]] = g * (ph[:, None] * np.conj(ph)[None, :])[None]
    W_l = np.zeros((len(tau), nk, n_xi, n_xi), complex)
    for iq, ((q, _, _), gb, o) in enumerate(zip(fields, gbox, om)):
        iqc = int(np.ravel_multi_index(tuple(np.rint(q * kg).astype(int) % kg), tuple(kg)))
        W_l[:, iqc] = np.asarray(X.t3_w_tilde(gb[:, pts] * XF.point_phase(q, pts, grid)[None], o, tau)[0])
    psi = np.zeros((nk, case.st["n_a"], n_xi), complex)
    for k in range(nk):
        psi[cord[k]] = ubox[k][:, pts] * XF.point_phase(case.kvecs[k], pts, grid)[None]
    A, _ = X.t3_amplitudes(jnp.asarray(G_l), jnp.asarray(G_l[0] * 0), jnp.asarray(W_l),
                           jnp.zeros((nk, n_xi, n_xi), complex), jnp.asarray(psi), run.kgrid)
    parents = np.asarray(sym.kirr_fullids)
    A = np.asarray(A)[cord[parents]]
    A = X.multiplet_mean(A, case.e_qp[parents])
    return X.evaluate_on_shell(A, np.zeros(A.shape[:2]), tau, alpha, case.e_qp[parents],
                               e0=e_ref, eta=eta, nk=nk)[0]


def test_t3_executor_matches_explicit_and_plain_zone_epm_si(monkeypatch):
    """T3 on the Laplace-window executor (``sigma_high_band_t3`` -> ``t3_executor_tail``) ==
    the explicit mode tail, and == the plain-array zone T3, on EPM Si 3x3x3 with symmetry
    {E, I} + TRS.

    The executor holds G at the 14 k PARENTS only and W on the 14 q-wedge rows; the
    kernel unfolds both on its convolution's load (antiunitary rows included).  Its ξ is
    the second fit (``isdf.xi_fit``) on the whole zone's Σ family, the off-wedge fields as
    pull-back gathers of the wedge cells (``complement_green.field_star``).  The model
    lives on the wedge only; the reference sums every q of the zone with the fields at the
    other q from :func:`_unfold_mode_fields` (sphere-coefficient unfold, an independent
    route).  N_ξ (<= 600, orbit-closed) is above the zone product rank (27 q x 4 modes x 4
    bands), so T3 is exact and must agree with the reference to 1e-8.  Below the rank
    (N_ξ ~ 150) it must still equal, to 1e-8, the plain-array T3 (``t3_amplitudes``, no
    symmetry: ξ fitted at all 27 k' on the explicitly unfolded fields, G at all 27 k') on
    the same points — the covariance of the parent fit, exactly (that run holds the
    parent Greens in host RAM, chunked; the first on the device).  (The retired
    own-contraction route on this fixture: reports/X2_progress.md.)  What would make
    it fail: the G operand's and faces' Bloch phase dropped (``point_phase`` -> 1 at the
    parents), or the fit trained on the wedge rows only (no star images: the ξ at a parent
    no longer interpolates its star's products; below the rank) — asserted below.
    """
    if len(jax.devices("cpu")) < 4:
        pytest.skip("needs four virtual CPU devices")
    from types import SimpleNamespace as NS
    from gw import sigma_high_band as X
    from gw import complement_green as CG
    from isdf import xi_fit as XF
    from common.units import RYD_TO_EV
    from ffi import fft as F
    from gw.sigma_box_plan import plan_excluded_laplace_window
    # the planner's excluded-spectrum window: 1/x within its stated error; a crossing refused
    win = plan_excluded_laplace_window(0.2, 9.0, e_ref_a=0.3, rel_tol=1e-9)
    x = np.linspace(0.2, 9.0, 2001)
    tau_w = np.real(1j * np.asarray(win.nodes.t))
    approx = np.exp(-np.outer(x, tau_w)) @ np.real(np.asarray(win.nodes.alpha))
    assert np.max(np.abs(approx - 1 / x)) <= 1.5 * win.max_error < 1e-8 / 0.2
    with pytest.raises(ValueError, match="sigma_high_band_noncrossing"):
        plan_excluded_laplace_window(-0.05, 9.0, e_ref_a=0.3)
    case = _t3_symmetric_case()
    eta = 0.25 / RYD_TO_EV
    ref = _t3_symmetric_reference(case, eta)
    monkeypatch.setattr(X, "_tail_setup", lambda **kw: case.st)
    meta = NS(n_rmu=200)
    parents = np.asarray(case.sym.kirr_fullids)

    def run(n_xi_ratio=3.0, green_bytes=None):
        with F.xla_reference():
            tail = X.sigma_high_band_t3(fit=None, V_wedge=None, config=None, meta=meta, wfn=None,
                                        sym=None, band_slices=None, mesh_xy=None,
                                        xi_ratio=n_xi_ratio, print_fn=lambda *a: None,
                                        rel_tol=1e-11, green_bytes=green_bytes)
        val, _ = X.t3_on_shell(tail, 0.0, eta=eta).on_shell(case.e_qp)
        return val[parents], tail
    scale = float(np.max(np.abs(ref)))
    got, tail = run()
    err = float(np.max(np.abs(got - ref))) / scale
    print(f"T3 executor vs explicit {err:.2e} (N_xi {tail['n_xi']}, {tail['n_out']} parents, "
          f"max |Sigma_H| {scale * RYD_TO_EV:.3f} eV)")
    assert scale > 1e-4
    assert err < 1e-8
    # below the product rank: the executor (G at 14 parents, unfolded) == the plain-array T3
    # on its own points at every k' of the zone (no symmetry) — the covariance of ξ, exactly
    # (the parent Greens in chunks of ~3 parents through host RAM: green_bytes sizes them)
    got_lo, tail_lo = run(n_xi_ratio=0.75, green_bytes=2.5e7)
    assert "host" in " ".join(tail_lo["profile"])
    plain = _t3_plain_zone(case, tail_lo["pts"], tail_lo["tau"], tail_lo["alpha"],
                           tail_lo["e_ref"], eta)
    err_lo = float(np.max(np.abs(got_lo - plain))) / scale
    err_lo_ref = float(np.max(np.abs(got_lo - ref))) / scale
    print(f"T3 executor at N_xi {tail_lo['n_xi']} (below rank): vs plain-array zone T3 "
          f"{err_lo:.2e}; vs explicit {err_lo_ref:.2e}")
    assert err_lo < 1e-8 and err_lo_ref > 1e-6
    # falsification
    with monkeypatch.context() as mp:
        # the Bloch phase of the parent Greens and faces only (the (n_parent, 3) momenta; the
        # fit's own phases are called with the 27 k' / 27 star momenta and stay exact)
        true_phase = XF.point_phase
        mp.setattr(XF, "point_phase", lambda kfrac, pts, grid: (
            np.ones(np.asarray(kfrac).shape[:-1] + (len(pts),), complex)
            if np.ndim(kfrac) == 2 and len(kfrac) == len(parents)
            else true_phase(kfrac, pts, grid)))
        bad, _ = run()
        assert np.max(np.abs(bad - ref)) / scale > 1e-3
    with monkeypatch.context() as mp:
        # the fit on the wedge rows' products only (the star reduced to the identity images):
        # exact at full rank, so it is falsified where the fit matters, below the rank, against
        # the zone T3
        def wedge_only(sym, tables, grid):
            qp = np.asarray(tables["q_irr_frac"], np.float64)
            n_w, n_r = qp.shape[0], int(np.prod(grid))
            return dict(parent=np.arange(n_w), m=qp.copy(), q_parent=qp,
                        perm=np.tile(np.arange(n_r, dtype=np.int32), (n_w, 1)),
                        conj=np.zeros(n_w, bool))
        mp.setattr(CG, "field_star", wedge_only)
        bad, tail_bad = run(n_xi_ratio=0.75)
        assert np.array_equal(tail_bad["pts"], tail_lo["pts"])
        assert np.max(np.abs(bad - plain)) / scale > 1e-4
