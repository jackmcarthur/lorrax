"""High-band q→0 head/wing complement (``gw.high_band_head``) against the all-band sum.

The identity under test, on one DFT Hamiltonian diagonalised in its complete
plane-wave basis (the test-only dense backend; CHARTER: stubs live in tests):

    S_all(z) = S_R(z) + S^H(z),      Y_all = Y_R + Y^H,      Z_all = Z_R + Z^H

at z = 0 and z = i·ω_p (ω_p = 2 Ry), where ``S_all``/``S_R`` and the wings are
the production window kernels (``qsgw_head.head_s_tensor_sharded`` /
``head_wings_sharded``) over every band / over the retained window ``R`` =
occupied + protected, and ``S^H``/``Y^H``/``Z^H`` are this module's
band-free complement (k·p tangent, resolvents on ``Q = 1 − P_R``, crystal →
Cartesian conversion of ``psp.run_sternheimer``).

What would make each check fail:
* Q = 1 − P_occ instead of 1 − P_R double counts the protected bands: the
  test runs that variant and asserts it MISSES by more than 1e-3.
* a wrong k·p source (dropping ∂V_NL/∂k, a sign, the crystal/Cartesian
  frame): the source is compared with a central finite difference of the
  k-built dense H (and, on the Si deck, with the ``dipole.h5`` velocity
  ``i[H, r]``, gauge-invariantly).  The parity alone could not see it,
  because both sides share the source.
* a wrong prefactor or ½·B⁻¹(·)B⁻ᵀ conversion, a wrong z ↔ z̄ or ordering in
  the wings: the window kernels are independent code with their own
  prefactors (4/(Ω N_k n_s n_σ), Lehmann weights), so the parity fails.

Decks: the in-tree bcc Na fixture (its 4 semicore bands as the "occupied"
set — the identity holds for any partition of one H), and, when present, the
Si 4³ 25 Ry deck named by ``LORRAX_SI_HEAD_DECK`` (WFN.h5, Si.upf,
dipole.h5; the WSL copy is ``~/scratch_bgwout/si_st/lorrax``) and the Si SOC
4³ 25 Ry deck named by ``LORRAX_SOC_HEAD_DECK`` (``WFN_dense_soc.h5`` and the
fully-relativistic ``Si.upf``; nspinor = 2, the j-resolved V_NL tangent).
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

jax.config.update("jax_enable_x64", True)

_NA = Path(__file__).resolve().parents[1] / "hsuite" / "fixture_na"
_SI = Path(os.environ.get("LORRAX_SI_HEAD_DECK",
                          os.path.expanduser("~/scratch_bgwout/si_st/lorrax")))
_SOC = Path(os.environ.get("LORRAX_SOC_HEAD_DECK", "/nonexistent"))
OMEGA_P = 2.0
NODES = np.array([0.0, 1j * OMEGA_P])


def _decks():
    out = [pytest.param(dict(path=_NA, n_occ=4, n_R=8, n_mu=12), id="Na_semicore")]
    si = pytest.param(dict(path=_SI, n_occ=4, n_R=8, n_mu=16), id="Si_4x4x4",
                      marks=pytest.mark.skipif(not (_SI / "WFN.h5").exists(),
                                               reason="LORRAX_SI_HEAD_DECK absent"))
    out.append(si)
    soc = pytest.param(dict(path=_SOC, wfn="WFN_dense_soc.h5", n_occ=8, n_R=16, n_mu=16),
                       id="Si_soc_4x4x4",
                       marks=pytest.mark.skipif(not (_SOC / "WFN_dense_soc.h5").exists(),
                                                reason="LORRAX_SOC_HEAD_DECK absent"))
    out.append(soc)
    return out


def _operators(deck, nband):
    """Test stub: LORRAX's DFT H per full-BZ k, V_scf from the WFN's own density.

    (Production builds the context from a QE .save, ``gw.high_band_response.
    build_high_band_context``; these decks carry a WFN and UPFs only, and the
    identity under test holds for any one H.)
    """
    from wfn_loader import WfnLoader
    from common import Meta
    from psp.dft_operators import compute_ngkmax, setup_H_k_from_kvec
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials, build_rho_val_from_wfn

    wfn = WfnLoader(str(deck["path"] / deck.get("wfn", "WFN.h5")))
    sym = wfn.symmetry()
    n_occ = deck["n_occ"]
    meta = Meta.from_system(wfn, sym, nval=n_occ, ncond=nband - n_occ, nband=nband,
                            n_rmu=0, bispinor=False)
    rho = build_rho_val_from_wfn(wfn, sym, meta, n_occ, verbose=False)
    V, V_loc, vnl = build_dft_potentials(wfn, load_pseudopotentials(str(deck["path"])),
                                         rho, truncation_2d=False, verbose=False)
    kv = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    ngk = int(compute_ngkmax(kv, np.asarray(wfn.bdot), float(wfn.ecutwfc),
                             tuple(wfn.fft_grid)))
    H = [setup_H_k_from_kvec(k, V, vnl, wfn, meta, V_loc_r=V_loc, ngkmax=ngk) for k in kv]
    return wfn, sym, meta, kv, H, vnl


def _dense_system(deck):
    """Complete eigenbasis of every H_k, and agent K's context on its lowest n_R."""
    from gw import high_band_response as hbr
    from psp.dft_operators import dense_matrix_k

    wfn, _, _, kv, H_list, vnl = _operators(deck, deck["n_R"])
    ns = int(wfn.nspinor)
    lam, W = [], []
    for Hk in H_list:
        H, _ = dense_matrix_k(Hk.T_diag, Hk.V_scf, Hk.Gx, Hk.Gy, Hk.Gz, Hk.vnl_Z,
                              Hk.vnl_E, Hk.mask, nspinor=ns)
        H = np.asarray(H)
        assert np.abs(H - H.conj().T).max() < 1e-10 * np.abs(H).max()
        e, v = np.linalg.eigh(0.5 * (H + H.conj().T))
        lam.append(e)
        W.append(v.T.reshape(-1, ns, int(Hk.mask.shape[0])))   # (N, ns, nG), spinor-major
    lam, W = np.stack(lam), np.stack(W)
    n_R = deck["n_R"]
    ctx = hbr.assemble_high_band_context(
        H_list, kv, W[:, :n_R], lam[:, :n_R], n_occ=deck["n_occ"], crystal=wfn,
        qvecs=np.zeros((1, 3)), e_next=lam[:, n_R], vnl_setup=vnl)
    return wfn, ctx, vnl, lam, W


def _dense_solver(lam, W, n_R):
    """Test-only backend: ``(Δ + σ)^{-1} Q X`` from the complete eigenbasis."""
    def solve(ik, X, eps_cols, shifts, *, kbar2_cols=None):
        Wc = W[ik, n_R:]                                       # (Nc, ns, nG)
        coef = np.einsum("csg,...sg->...c", Wc.conj(), np.asarray(X))
        out = []
        for s in shifts:
            den = lam[ik, n_R:][None, None, :] - np.asarray(eps_cols)[..., None] + s
            out.append(np.einsum("...c,csg->...sg", coef / den, Wc))
        return jnp.asarray(np.stack(out))
    return solve


def _velocity_rect(ctx, vnl, wfn, W):
    """Cartesian ``v[a, k, x, y] = ⟨x|∂_a H|y⟩`` for x occupied, y every band."""
    from gw.high_band_head import kp_source
    arr = ctx["arr"]
    n_occ = int(ctx["n_occ"])
    Binv = np.linalg.inv(float(wfn.blat) * np.asarray(wfn.bvec))
    out = []
    for k in range(W.shape[0]):
        G = jnp.stack([arr["Gx"][k], arr["Gy"][k], arr["Gz"][k]], axis=-1)
        dHu = np.asarray(kp_source(ctx["kvecs"][k], G, arr["mask"][k], W[k, :n_occ],
                                   bdot=np.asarray(wfn.bdot), vnl_setup=vnl,
                                   vnl_E=arr["vnl_E"]))           # (3, nocc, ns, nG)
        A = np.einsum("ysg,ixsg->iyx", W[k].conj(), dHu)        # <y|d_i H|x>
        v_crys = np.conj(np.swapaxes(A, 1, 2))                  # <x|d_i H|y>
        out.append(np.einsum("ai,ixy->axy", Binv, v_crys))
    return np.stack(out, axis=1)                                # (3, nk, nocc, N)


def _centroids(wfn, n_mu, seed=3):
    rng = np.random.default_rng(seed)
    grid = np.asarray(wfn.fft_grid)
    idx = np.stack([rng.integers(0, n, n_mu) for n in grid], axis=1).astype(np.int32)
    active = np.ones(n_mu, bool)
    active[-2:] = False                                         # two pad slots
    return idx, active


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("deck", _decks())
def test_high_band_head_and_wings_complete_the_window(deck):
    """S_all = S_R + S^H and Y/Z likewise, at z = 0 and i·ω_p (rel < 1e-6)."""
    from gw import qsgw_head as QH
    from gw.high_band_head import (centroid_phase, high_band_head_complement,
                                   kp_source)
    from psp.dft_operators import dense_matrix_k
    from psp.vnl_ops import build_vnl_kdata_traced

    wfn, ctx, vnl, lam, W = _dense_system(deck)
    arr = ctx["arr"]
    nk, N = lam.shape
    n_occ, n_R = deck["n_occ"], deck["n_R"]
    ns = int(W.shape[2])
    assert lam[:, n_occ - 1].max() < lam[:, n_occ].min(), "the partition needs a gap"

    # ── (H1) source vs a central finite difference of the k-built dense H ──
    k0, h = 1, 1e-5
    G = jnp.stack([arr["Gx"][k0], arr["Gy"][k0], arr["Gz"][k0]], axis=-1)
    bdot = np.asarray(wfn.bdot)
    src = np.asarray(kp_source(ctx["kvecs"][k0], G, arr["mask"][k0], W[k0, :n_occ],
                               bdot=bdot, vnl_setup=vnl, vnl_E=arr["vnl_E"]))
    for i in range(3):
        Hpm = []
        for sgn in (+1, -1):
            kv = ctx["kvecs"][k0] + sgn * h * np.eye(3)[i]
            kG = np.asarray(G, float) + kv[None, :]
            T = np.where(np.asarray(arr["mask"][k0]),
                         np.einsum("gi,ij,gj->g", kG, bdot, kG), 1e10)
            Z = np.asarray(build_vnl_kdata_traced(jnp.asarray(kv), G, vnl).Z)
            Z = np.where(np.asarray(arr["mask"][k0])[None, :], Z, 0)
            Hpm.append(np.asarray(dense_matrix_k(
                jnp.asarray(T), arr["V_scf"], arr["Gx"][k0], arr["Gy"][k0],
                arr["Gz"][k0], jnp.asarray(Z), arr["vnl_E"], arr["mask"][k0],
                nspinor=ns)[0]))
        dH = (Hpm[0] - Hpm[1]) / (2 * h)
        fd = (dH @ W[k0, :n_occ].reshape(n_occ, -1).T).T.reshape(src[i].shape)
        m = np.asarray(arr["mask"][k0])
        assert _rel(src[i][..., m], fd[..., m]) < 1e-6, (i, _rel(src[i][..., m], fd[..., m]))

    # ── window kernels over every band and over R (1x1 mesh) ──
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    v = _velocity_rect(ctx, vnl, wfn, W)
    f = np.zeros((nk, N))
    f[:, :n_occ] = 1.0
    vol = float(wfn.cell_volume)
    kw = dict(mesh=mesh, cell_volume=vol, nk_tot=nk, nspin=1, nspinor=ns,
              nb_rows_logical=n_occ)
    S_all = np.asarray(QH.head_s_tensor_sharded(v, lam, f, NODES, nb_logical=N, **kw))
    S_R = np.asarray(QH.head_s_tensor_sharded(v[..., :n_R], lam[:, :n_R], f[:, :n_R],
                                              NODES, nb_logical=n_R, **kw))
    c_idx, c_act = _centroids(wfn, deck["n_mu"])
    psi = []
    for k in range(nk):
        G = jnp.stack([arr["Gx"][k], arr["Gy"][k], arr["Gz"][k]], axis=-1)
        E = np.asarray(centroid_phase(G, arr["mask"][k], c_idx, c_act, ctx["grid"]))
        psi.append(np.einsum("mg,nsg->smn", E, W[k]))           # (ns, mu, N)
    psi = np.stack(psi)

    def wings(nb):
        bundle = SimpleNamespace(
            layout="face", psi_mun=jnp.asarray(psi[..., :nb]),
            psi_nmu=jnp.asarray(np.transpose(psi[..., :nb], (0, 3, 1, 2))),
            enk=jnp.asarray(lam[:, :nb]), occ=jnp.asarray(f[:, :nb]), slices=None,
            green_parent=None)
        Y, Z = QH.head_wings_sharded(v[..., :nb], bundle, lam[:, :nb], f[:, :nb], NODES,
                                     mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1,
                                     nspinor=ns, nb_rows_logical=n_occ)
        return np.asarray(Y), np.asarray(Z)

    Y_all, Z_all = wings(N)
    Y_R, Z_R = wings(n_R)

    # ── the band-free complement (dense backend) ──
    out = high_band_head_complement(
        ctx, NODES, vnl_setup=vnl, crystal=wfn, nspin=1, nspinor=ns,
        solver=_dense_solver(lam, W, n_R), centroids=(c_idx, c_act))
    err_S = _rel(out["S"], S_all - S_R)
    err_Y = _rel(out["Y"], Y_all - Y_R)
    err_Z = _rel(out["Z"], Z_all - Z_R)
    frac = [float(np.trace(out["S"][j]).real / np.trace(S_all[j]).real)
            for j in range(len(NODES))]
    wing_frac = float(np.linalg.norm(Y_all - Y_R) / np.linalg.norm(Y_all))
    print(f"\n{deck['path'].name}: err S {err_S:.2e}  Y {err_Y:.2e}  Z {err_Z:.2e}; "
          f"tr S_H/tr S_all = {frac}; |Y_H|/|Y_all| = {wing_frac:.3e}")
    assert err_S < 1e-6 and err_Y < 1e-6 and err_Z < 1e-6
    assert np.max(np.abs(np.asarray(out["S"]).imag)) < 1e-10 * np.max(np.abs(out["S"]))

    # ── falsifier: Q = 1 − P_occ double counts the protected bands ──
    ctx_occ = dict(ctx, arr=dict(arr, psi_L=arr["psi_L"][:, :n_occ],
                                 e_L=arr["e_L"][:, :n_occ]))
    wrong = high_band_head_complement(
        ctx_occ, NODES, vnl_setup=vnl, crystal=wfn, nspin=1, nspinor=ns,
        solver=_dense_solver(lam, W, n_occ))
    assert _rel(wrong["S"], S_all - S_R) > 1e-3
    assert _rel(wrong["S"], S_all - np.asarray(
        QH.head_s_tensor_sharded(v[..., :n_occ], lam[:, :n_occ], f[:, :n_occ], NODES,
                                 nb_logical=n_occ, **kw))) < 1e-6

    # ── Krylov backend (agent K's PCG + multi-shift CG) on three k rows ──
    from gw.high_band_head import krylov_resolvent
    rows = [0, 1, nk - 1]
    dense3 = high_band_head_complement(
        ctx, NODES, vnl_setup=vnl, crystal=wfn, nspin=1, nspinor=ns,
        solver=_dense_solver(lam, W, n_R), k_rows=rows, centroids=(c_idx, c_act))
    kry = krylov_resolvent(ctx, tol=1e-10, maxiter=3000)
    kry3 = high_band_head_complement(
        ctx, NODES, vnl_setup=vnl, crystal=wfn, nspin=1, nspinor=ns, solver=kry,
        k_rows=rows, centroids=(c_idx, c_act))
    print(f"  Krylov vs dense (3 k): S {_rel(kry3['S'], dense3['S']):.2e} "
          f"Y {_rel(kry3['Y'], dense3['Y']):.2e}; iterations {kry.iterations}")
    for key in ("S", "Y", "Z"):
        assert _rel(kry3[key], dense3[key]) < 1e-6, key


def test_si_kp_source_is_the_dipole_velocity():
    """B⁻¹·(∂H/∂k_crys) equals dipole.h5's i[H, r] on the Si deck (gauge-invariant).

    Uses the WFN's own states (not this test's eigenbasis), so it also checks
    that the WFN is an eigenbasis of the operator the head differentiates.
    Fails if the source dropped ∂V_NL/∂k, or the crystal→Cartesian frame were
    B^T instead of B⁻¹: both change Σ_{v,c} conj(v_a) v_b at the 1e-2 level.
    """
    if not (_SI / "dipole.h5").exists():
        pytest.skip("LORRAX_SI_HEAD_DECK absent")
    import h5py
    from common.wfn_transforms import load_kpoint_fftbox
    from gw.high_band_head import kp_source
    from psp.dft_operators import apply_H_k_from_G

    with h5py.File(_SI / "dipole.h5", "r") as fh:
        dip = fh["dipole_cart"][()]
    nb = int(dip.shape[-1])
    n_occ = 4
    wfn, sym, meta, kv, H_list, vnl = _operators(dict(path=_SI, n_occ=n_occ), nb)
    nx, ny, nz = (int(v) for v in wfn.fft_grid)
    Binv = np.linalg.inv(float(wfn.blat) * np.asarray(wfn.bvec))
    for k in [0, 1, 7, 20]:
        Hk = H_list[k]
        box = np.asarray(load_kpoint_fftbox(wfn, sym, meta, k, nb))
        psi = box[..., np.asarray(Hk.Gx) % nx, np.asarray(Hk.Gy) % ny,
                  np.asarray(Hk.Gz) % nz] * np.asarray(Hk.mask)
        e = np.asarray(wfn.energies[0])[np.asarray(sym.irr_idx_k)[k], :nb]
        r = np.asarray(apply_H_k_from_G(jnp.asarray(psi), Hk.T_diag, Hk.V_scf, Hk.Gx,
                                        Hk.Gy, Hk.Gz, Hk.vnl_Z, Hk.vnl_E, Hk.mask))
        assert np.max(np.linalg.norm((r - e[:, None, None] * psi).reshape(nb, -1),
                                     axis=1)) < 1e-5
        G = jnp.stack([Hk.Gx, Hk.Gy, Hk.Gz], axis=-1)
        dHu = np.asarray(kp_source(kv[k], G, Hk.mask, psi[:n_occ],
                                   bdot=np.asarray(wfn.bdot), vnl_setup=vnl,
                                   vnl_E=Hk.vnl_E))
        v = np.einsum("ai,csg,ivsg->acv", Binv, psi.conj(), dHu)[:, n_occ:nb]
        ref = dip[:, k, n_occ:nb, :n_occ]
        P = lambda x: np.einsum("acv,bcv->ab", np.conj(x), x)
        assert _rel(P(v), P(ref)) < 1e-6, (k, _rel(P(v), P(ref)))


def test_centroid_phase_reads_the_table_lattice():
    """Centroid rows live on ``mu_basis.lattice``, not the FFT grid.

    k-means / Coulomb-refined tables sit on a finer invariant lattice M; the
    run's face loader samples ψ at ``rows / M``.  Fails if ``centroid_phase``
    divides by the FFT grid (the defect that made GATE high_band_head_centroids
    refuse every refined centroid set at 0.885 / 0.979): the even rows of a 2N
    lattice would then sit at twice their position.
    """
    from gw.high_band_head import centroid_phase
    rng = np.random.default_rng(7)
    grid = np.array([24, 24, 24])
    lat = 2 * grid
    G = rng.integers(-5, 6, size=(40, 3)).astype(np.int32)
    mask = np.ones(40, bool)
    mask[-3:] = False
    rows = np.stack([rng.integers(0, m, 30) for m in lat], axis=1).astype(np.int32)
    active = np.ones(30, bool)
    active[-1] = False
    E = np.asarray(centroid_phase(G, mask, rows, active, grid, lat))
    ref = np.exp(2j * np.pi * (rows / lat) @ G.T) / np.sqrt(np.prod(grid))
    ref = ref * mask[None, :] * active[:, None]
    assert np.max(np.abs(E - ref)) < 1e-12
    even = 2 * (rows // 2)
    E_fine = np.asarray(centroid_phase(G, mask, even, active, grid, lat))
    E_box = np.asarray(centroid_phase(G, mask, even // 2, active, grid))
    assert np.max(np.abs(E_fine - E_box)) < 1e-12
    E_wrong = np.asarray(centroid_phase(G, mask, rows, active, grid))   # old reading
    assert np.max(np.abs(E_wrong - ref)) > 1e-2
