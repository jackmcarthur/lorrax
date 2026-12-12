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


def _explicit_epm(run, k, bands_a, model, basis, E, eta):
    """(X1) over EVERY excluded band at every q, coefficients by the reference route.

    ρ̃_ah(G) on the density sphere by a NumPy FFT of the pair product, then the
    Coulomb-metric fit by a least-squares solve (T1) or ρ̃ itself (T2): no dual
    function, no source, no projector.
    """
    import _epm_si as epm
    from gw.sigma_high_band import explicit_sigma_high
    L = run.n_retained
    phi_a = epm.box(run, k, run.U[k][:, bands_a].T)                      # (n_a, n_r)
    c_all, e_all = [], []
    for q in range(run.nk):
        kp = run.kmq[q, k]
        phi_h = epm.box(run, kp, run.U[kp][:, L:].T)
        prod = phi_a[:, None] * np.conj(phi_h)[None] * epm.phase(run, run.G0[q, k])
        ft = np.fft.fftn(prod.reshape(prod.shape[:2] + run.grid), axes=(-3, -2, -1),
                         norm="forward").reshape(prod.shape)
        rho = ft[..., run.dsph[q].flat]                                  # (n_a, n_h, D)
        if basis == "zeta":
            Z, v = run.Z[q], run.v[q]
            V = Z.conj().T @ (v[:, None] * Z)
            rhs = np.einsum("gb,g,ahg->bah", Z.conj(), v, rho)
            c = np.linalg.lstsq(V, rhs.reshape(V.shape[0], -1), rcond=1e-12)[0]
            c = c.reshape(rhs.shape).transpose(1, 2, 0)                  # (n_a, n_h, N_b)
        else:
            c = rho
        c_all.append(c)
        e_all.append(run.E[kp][L:])
    out = np.zeros((len(bands_a), E.shape[-1]), complex)
    for ia in range(len(bands_a)):
        for q in range(run.nk):                      # ragged spheres: one q at a time
            out[ia] += explicit_sigma_high(c_all[q][ia][None], e_all[q][None],
                                           tuple(m[None] for m in model[q]), E[ia],
                                           eta=eta, nk=run.nk)
    return out


def _dense_exp(UH, eH, tau, e0):
    """Test-only stub of ``Q e^{-tau_j (H - E0)} Q`` from the complete eigenbasis."""
    import jax.numpy as jnp
    UH = jnp.asarray(UH)
    d = jnp.asarray(np.exp(-np.outer(tau, eH - e0)))                     # (n_tau, n_h)

    def apply_exp(Xv):
        proj = jnp.einsum("gh,msg->msh", UH.conj(), Xv)
        return jnp.einsum("gh,jh,msh->jmsg", UH, d, proj)
    return apply_exp


def _band_free_epm(run, k, bands_a, model, basis, E, eta, *, flip=None):
    """(X3)-(X6) through ``gw.sigma_high_band``'s production functions."""
    import _epm_si as epm
    import jax.numpy as jnp
    from gw import sigma_high_band as X
    L = run.n_retained
    grid = run.grid
    phi_a = jnp.asarray(epm.box(run, k, run.U[k][:, bands_a].T).reshape((-1, 1) + grid))
    a_min = min(run.E[run.kmq[q, k]][L] for q in range(run.nk))
    b_max = max(run.E[run.kmq[q, k]][-1] for q in range(run.nk))
    om_live = np.concatenate([Om[np.abs(R) > 0] for Om, R, _ in model])
    x_min = a_min + om_live.min() - np.max(E)
    x_max = b_max + om_live.max() - np.min(E)
    if flip == "interval":                        # a rule that misses the pole support
        x_max = a_min + om_live.min() - np.min(E) + 0.05
    tau, alpha, _ = X.tail_laplace_rule(x_min, x_max, rel_tol=1e-11)
    e0 = a_min
    A = np.zeros((len(bands_a), len(tau)), complex)
    C = np.zeros(len(bands_a), complex)
    for q in range(run.nk):
        kp = run.kmq[q, k]
        G0 = run.G0[q, k] if flip != "umklapp" else -run.G0[q, k]
        if basis == "zeta":
            Zhat = (X.coulomb_dual_basis(run.Z[q], run.v[q])[0] if flip != "dual"
                    else jnp.asarray(run.Z[q]))
        else:
            Zhat = jnp.eye(len(run.v[q]), dtype=complex)
        dual = X.scatter_to_box(jnp.asarray(Zhat).T, run.dsph[q].flat, grid)
        S = X.pair_sources(phi_a, dual, X.umklapp_phase(G0, grid), run.sph[kp].flat, grid)
        UL = jnp.asarray(run.U[kp][:, :L])
        if flip != "no_Q":
            S = S - jnp.einsum("gl,absl->absg", UL, jnp.einsum("gl,absg->absl", UL.conj(), S))
        n_q = len(run.E[kp]) - (L if flip != "no_Q" else 0)
        apply_exp = _dense_exp(run.U[kp][:, -n_q:], run.E[kp][-n_q:], tau, e0)
        Aq, Cq = X.node_amplitudes(S, apply_exp, tuple(jnp.asarray(m) for m in model[q]),
                                   jnp.asarray(tau))
        A += np.asarray(Aq)
        C += np.asarray(Cq)
    return X.evaluate_on_shell(A[:, None, :], C[:, None], tau, alpha, E,
                               e0=e0, eta=eta, nk=run.nk)


@pytest.mark.parametrize("basis", ["zeta", "planewave"])
def test_band_free_equals_explicit_epm_si(basis):
    """V3: (X6) == (X1) summed over every excluded band, rel. err < 1e-6.

    EPM silicon (2x2x2, 5 Ry, all ~50 bands per k by dense eigh), 8 retained
    bands, QP states VBM-1..CBM+1 at Γ and an X-like k.  What would make it
    fail: a wrong umklapp phase or k − q sphere (the two routes build ρ̃ and
    the sources on different spheres), the dual basis not the Coulomb fit,
    Q missing (retained bands leak in), a Laplace interval that misses the
    pole support, or a wrong node scalar — flips asserted below.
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
            rng, 1, run.Z[q].shape[1] if basis == "zeta" else len(run.v[q])))
            for q in range(run.nk)]
        E = np.stack([run.E[k][b] + np.array([-0.05, 0.0, 0.04]) for b in bands_a])
        ref = _explicit_epm(run, k, bands_a, model, basis, E, eta)
        got, der = _band_free_epm(run, k, bands_a, model, basis, E, eta)
        err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        print(f"V3 {basis} k={k}: max|Sigma_H| {np.max(np.abs(ref)) * RYD_TO_EV * 1e3:.3f} meV, "
              f"rel err {err:.2e}")
        assert err < 1e-6, err
        for flip in (("umklapp", "no_Q", "interval") + (("dual",) if basis == "zeta" else ())):
            if flip == "umklapp" and not np.any(run.G0[:, k]):
                continue
            bad, _ = _band_free_epm(run, k, bands_a, model, basis, E, eta, flip=flip)
            # no_Q blows up (occupied levels below E0 under e^{-tau(H-E0)}): a nan fails too
            assert not np.max(np.abs(bad - ref)) / np.max(np.abs(ref)) <= 1e-3, flip
        h = 1e-5
        fd = (_explicit_epm(run, k, bands_a, model, basis, E + h, eta)
              - _explicit_epm(run, k, bands_a, model, basis, E - h, eta)) / (2 * h)
        assert np.max(np.abs(der - fd)) / np.max(np.abs(fd)) < 1e-5
