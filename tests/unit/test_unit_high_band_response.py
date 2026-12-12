"""V1 of the Sternheimer GN-PPM campaign: the empty-band-free χ_H action
(``gw.high_band_response``) against an explicit sum over EVERY excluded band.

Fixture: bulk Si (``tests/fixtures/si_save_30ry``), LORRAX's own DFT H
(``psp.scf_potential.build_dft_potentials`` + ``setup_H_k_from_kvec``) at a
12 Ry orbital cutoff on a Γ-centred 3×3×3 grid (27 k, 181–194 PW).  The
complete basis comes from ``psp.dft_operators.dense_matrix_k`` + ``eigh`` at
every k; its lowest ``n_L`` states are the retained set, the rest the excluded
complement.

The oracle is independent of everything under test: plane-wave matrix
elements by exact G-space index arithmetic (no FFT, no grid, no aliasing),
and the UNPAIRED ordered Adler–Wiser sum (k+q term with +z, k−q term with −z),
so the time-reversal pairing, the umklapp bookkeeping, the sphere ordering and
the normalisation are all checked rather than shared:

    χ(G',G) = (n_deg/N_k) Σ_{k v h∉L} [ M M^*/(ε_v−ε_h+z) + N N^*/(ε_v−ε_h−z) ],
    M_vh(G') = Σ_G c*_vk(G) c_h,k+q(G+G'+G0),  N_vh(G') = Σ_G c_vk(G) c*_h,k−q(G+G1−G').

CPU, minutes.  Needs ``jax_xc`` (PBE) for the potential.
"""
import dataclasses
import os

import runtime  # noqa: F401  (before numpy: the repo's bootstrap)
import numpy as np
import pytest

pytest.importorskip("jax_xc")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

SAVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "fixtures", "si_save_30ry")
ECUT_H = 12.0          # Ry: the H basis of this test (the .save is a 30 Ry SCF)
NKG = 3                # Γ-centred NKG³ grid: k and −k distinct, so the TRS pairing is real
N_OCC = 4
WP = 2.0               # Ry: the GN probe ω_p default
QVECS = np.array([[1.0 / NKG, 0.0, 0.0],             # simple
                  [1.0 / NKG, 1.0 / NKG, -1.0 / NKG]])  # wraps (G0 ≠ 0) for most k
Z_LIST = (0.0, 1j * WP)


# ═══════════════════════════════════════════════════════════════════════
#  Fixture: H, complete basis, context, oracle χ matrices
# ═══════════════════════════════════════════════════════════════════════

def _rho_sphere(crystal, q, cutoff):
    """{G : |q+G|² ≤ cutoff}, ascending flat FFT-box index (the ζ/χ order)."""
    fx = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in crystal.fft_grid]
    G = np.stack(np.meshgrid(*fx, indexing="ij"), -1).reshape(-1, 3)
    qG = G + q
    return G[np.einsum("gi,ij,gj->g", qG, crystal.bdot, qG) <= cutoff]


@pytest.fixture(scope="module")
def si():
    from file_io import CrystalData
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials
    from psp.dft_operators import setup_H_k_from_kvec, dense_matrix_k, compute_ngkmax
    import gw.high_band_response as hbr

    cr = dataclasses.replace(CrystalData.from_qe_save(SAVE), ecutwfc=ECUT_H)
    ps = load_pseudopotentials(SAVE)
    V, Vloc, vnl = build_dft_potentials(cr, ps, jnp.asarray(cr.load_charge_density()[0]),
                                        truncation_2d=False, verbose=False)
    g = np.arange(NKG) / NKG
    kv = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    ngk = compute_ngkmax(kv, cr.bdot, cr.ecutwfc, cr.fft_grid)
    H_list = [setup_H_k_from_kvec(k, V, vnl, cr, None, V_loc_r=Vloc, ngkmax=ngk) for k in kv]
    ns = int(cr.nspinor)
    E_all, C_all = [], []
    for H in H_list:
        Hd, _ = dense_matrix_k(H.T_diag, H.V_scf, H.Gx, H.Gy, H.Gz, H.vnl_Z, H.vnl_E,
                               H.mask, nspinor=ns)
        idx = np.concatenate([s * ngk + np.arange(H.nG) for s in range(ns)])
        Hp = np.asarray(Hd)[np.ix_(idx, idx)]
        w, U = np.linalg.eigh(0.5 * (Hp + Hp.conj().T))
        C = np.zeros((len(w), ns, ngk), complex)
        C[:, :, :H.nG] = U.T.reshape(len(w), ns, H.nG)
        E_all.append(w)
        C_all.append(C)
    nL = 2 * N_OCC
    while min(E[nL] - E[nL - 1] for E in E_all) < 1e-5:      # complete multiplets
        nL += 1
    ctx = hbr.assemble_high_band_context(
        H_list, kv, np.stack([C[:nL] for C in C_all]), np.stack([E[:nL] for E in E_all]),
        n_occ=N_OCC, crystal=cr, qvecs=QVECS, e_next=np.array([E[nL] for E in E_all]),
        vnl_setup=vnl, spectral="chebyshev")        # the polynomial route; dense tests opt in
    return dict(cr=cr, kv=kv, H_list=H_list, E=E_all, C=C_all, nL=nL, ctx=ctx, hbr=hbr,
                vnl=vnl, chi={})


def _oracle_chi(si, iq, z):
    """Explicit ordered sum over all excluded bands (cached per (iq, z))."""
    key = (iq, complex(z))
    if key in si["chi"]:
        return si["chi"][key]
    cr, kv, H_list, E, C, nL = (si[k] for k in ("cr", "kv", "H_list", "E", "C", "nL"))
    q = QVECS[iq]
    Gq = _rho_sphere(cr, q, si["ctx"]["rho_cutoff_ry"])
    nk = len(kv)
    M = 40
    tabs, Gk = [], []
    for H in H_list:
        G = np.stack([np.asarray(H.Gx), np.asarray(H.Gy), np.asarray(H.Gz)], -1)[:H.nG]
        t = -np.ones((2 * M + 1,) * 3, int)
        t[G[:, 0] + M, G[:, 1] + M, G[:, 2] + M] = np.arange(H.nG)
        tabs.append(t)
        Gk.append(G)

    def kindex(kq):
        d = kv - kq[None]
        hit = np.nonzero(np.all(np.abs(d - np.round(d)) < 1e-8, -1))[0]
        assert len(hit) == 1
        return int(hit[0]), np.round(kq - kv[hit[0]]).astype(int)

    chi = np.zeros((len(Gq), len(Gq)), complex)
    for k in range(nk):
        nG = H_list[k].nG
        Cv = C[k][:N_OCC, :, :nG]
        for sign in (+1, -1):
            j, G0 = kindex(kv[k] + sign * q)
            nGj = H_list[j].nG
            tgt = Gk[k][None] + sign * Gq[:, None] + G0[None, None]
            idx = tabs[j][tgt[..., 0] + M, tgt[..., 1] + M, tgt[..., 2] + M]
            Ch = C[j][nL:, :, :nGj]
            Ch = np.concatenate([Ch, np.zeros(Ch.shape[:2] + (1,), complex)], -1)
            Chg = Ch[:, :, np.where(idx < 0, nGj, idx)]                # (h, s, D, nG)
            ev, eh = E[k][:N_OCC], E[j][nL:]
            if sign > 0:
                Mx = np.einsum("vsg,hsdg->vhd", Cv.conj(), Chg)
                den = ev[:, None] - eh[None, :] + z
            else:
                Mx = np.einsum("vsg,hsdg->vhd", Cv, Chg.conj())
                den = ev[:, None] - eh[None, :] - z
            chi += np.einsum("vhd,vhe->de", Mx / den[:, :, None], Mx.conj())
    chi *= si["ctx"]["n_deg"] / nk
    si["chi"][key] = (chi, Gq)
    return chi, Gq


def _fields(si, iq, r=3, seed=0):
    rng = np.random.default_rng(seed + 17 * iq)
    ctx = si["ctx"]
    nq = int(ctx["ngk_q"][iq])
    phi = np.zeros((ctx["D"], r), complex)
    phi[:nq] = rng.normal(size=(nq, r)) + 1j * rng.normal(size=(nq, r))
    return phi, nq


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ═══════════════════════════════════════════════════════════════════════
#  Tests
# ═══════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("iq", [0, 1])
@pytest.mark.parametrize("z", Z_LIST)
def test_chebyshev_chi_matches_explicit_complement_sum(si, iq, z):
    """Certified Chebyshev χ_H(q, z)φ vs the explicit all-excluded-band sum, rel < 1e-8.

    Fails if: the umklapp phase is dropped (iq=1 wraps; see the umklapp test),
    the TRS pair uses the wrong sign of z or a Re() of the vector (z = 2i),
    the density map is antilinear (conj on the wrong side), the ζ/χ sphere
    order or the n_deg/N_k normalisation differs from the docstring, the
    retained bands leak into the action (Q or the lift wrong), or the
    spectral interval does not enclose the lifted spectrum (the recurrence
    diverges)."""
    ctx, hbr = si["ctx"], si["hbr"]
    chi, Gq = _oracle_chi(si, iq, z)
    comps = np.asarray(ctx["arr"]["rho_G"][iq]).T[: ctx["ngk_q"][iq]]
    assert np.array_equal(comps, Gq), "density sphere is not the ascending-flat-index |q+G|² sphere"
    phi, nq = _fields(si, iq)
    rho, info = hbr.apply_chi_high(ctx, iq, z, phi, backend="chebyshev", tol=1e-11,
                                   return_info=True)
    rho = np.asarray(rho)
    err = _rel(rho[:nq], chi @ phi[:nq])
    print(f"V1 chebyshev iq={iq} z={z}: rel err {err:.2e}, degree {info['degree']}, "
          f"tail {info['tail_max']:.1e}")
    assert err < 1e-8
    assert np.all(rho[nq:] == 0)


@pytest.mark.parametrize("backend", ["cg", "bicgstab"])
@pytest.mark.parametrize("z", Z_LIST)
def test_iterative_backends_track_their_tolerance(si, backend, z):
    """TPA-PCG (static), multi-shift CG / TPA-BiCGStab (±iu) at tol 1e-8: rel err < 1e-6.

    Fails if: a solver reports convergence it did not reach (the TRUE residual
    is recomputed in the report), the preconditioner is not HPD, the shift
    sign is flipped (x(Δ−iu) and x(Δ+iu) swapped is harmless for the sum but a
    missing one is not), or the lifted operator is not positive (λ* below ε_v)."""
    ctx, hbr = si["ctx"], si["hbr"]
    iq = 1
    chi, _ = _oracle_chi(si, iq, z)
    phi, nq = _fields(si, iq)
    rho, info = hbr.apply_chi_high(ctx, iq, z, phi, backend=backend, tol=1e-8,
                                   return_info=True)
    s = info["solver"][0]
    err = _rel(np.asarray(rho)[:nq], chi @ phi[:nq])
    print(f"V1 {backend} z={z}: rel err {err:.2e}, iterations max "
          f"{int(np.max(s['iterations']))}, max true rel residual "
          f"{float(np.max(s['relative_residual'])):.1e}")
    assert bool(np.all(s["converged"]))
    assert err < 1e-6


@pytest.mark.parametrize("z", Z_LIST)
def test_complex_linearity_and_hermiticity(si, z):
    """χ(iφ) = iχ(φ) to 1e-12, and ⟨φ1, χφ2⟩ = conj⟨φ2, χφ1⟩ (TRS: χ(0), χ(iu) Hermitian).

    Fails if: the density contracts u·conj(x) instead of conj(u)·x (the
    antilinear ``accumulate_chi_density`` convention: χ(iφ) = −iχ(φ)), or the
    Chebyshev coefficients of the pair are not real for z = iu."""
    ctx, hbr = si["ctx"], si["hbr"]
    iq = 1
    phi, nq = _fields(si, iq, r=2, seed=5)
    rho = np.asarray(hbr.apply_chi_high(ctx, iq, z, phi))
    rho_i = np.asarray(hbr.apply_chi_high(ctx, iq, z, 1j * phi))
    lin = _rel(rho_i, 1j * rho)
    a12 = np.vdot(phi[:, 0], rho[:, 1])
    a21 = np.vdot(phi[:, 1], rho[:, 0])
    herm = abs(a12 - np.conj(a21)) / (np.linalg.norm(phi) * np.linalg.norm(rho))
    print(f"V1 linearity z={z}: {lin:.1e}; hermiticity {herm:.1e}")
    assert lin < 1e-12
    assert herm < 1e-12


def test_source_density_maps_are_adjoint(si):
    """⟨D φ, x⟩ = ⟨φ, D^† x⟩ to 1e-12 for random φ (density sphere) and x (orbital spheres).

    Fails if: a sphere scatter/gather pair is not mutually adjoint (pad slots
    counted, sentinel rows not masked), the two umklapp phases are not
    conjugate, or the √N factors of the φ-cell and density legs disagree."""
    ctx, hbr = si["ctx"], si["hbr"]
    iq = 1
    phi, nq = _fields(si, iq, r=2, seed=9)
    rng = np.random.default_rng(3)
    S = np.asarray(hbr.source_map(ctx, iq, phi))
    x = rng.normal(size=S.shape) + 1j * rng.normal(size=S.shape)
    x = x * np.asarray(ctx["arr"]["mask"])[:, None, None, None, :]
    lhs = np.vdot(S, x)
    rhs = np.vdot(phi, np.asarray(hbr.density_map(ctx, iq, x)))
    err = abs(lhs - rhs) / abs(lhs)
    print(f"V1 adjointness: {err:.1e}")
    assert err < 1e-12


def test_retained_space_and_spectral_enclosure(si):
    """Q Ψ_L, ‖Ψ^†Ψ − I‖, ‖HΨ − ΨE‖ at roundoff; [a_k, b_k] encloses the excluded spectrum.

    Fails if: the retained vectors are not re-gathered into H's G order (the
    eigen residual jumps to O(1)), the nonlocal or local term of the certified
    upper bound b_k is wrong in sign or scale (b_k < λ_max of the dense H), or
    a_k sits above the first excluded eigenvalue."""
    ctx = si["ctx"]
    d = ctx["diagnostics"]
    print("V1 diagnostics:", {k: d[k] for k in ("orthonormality_max", "eigen_residual_max",
                                               "Q_psi_frobenius_max")})
    assert d["Q_psi_frobenius_max"] < 1e-12
    assert d["orthonormality_max"] < 1e-12
    assert d["eigen_residual_max"] < 1e-10
    lam_max = np.array([E[-1] for E in si["E"]])
    first_excl = np.array([E[si["nL"]] for E in si["E"]])
    assert np.all(d["b"] >= lam_max)
    assert np.all(d["a"] <= first_excl)
    print(f"V1 b_k looseness: max (b − λ_max) = {np.max(d['b'] - lam_max):.2f} Ry "
          f"(λ_max {lam_max.min():.2f}–{lam_max.max():.2f} Ry)")


def test_dropping_the_umklapp_phase_fails_the_wrapping_q(si):
    """The failure construction for the wrapping q: with G0 forced to 0 the action is wrong.

    This is the case the docstring of the Chebyshev test names; it must FAIL
    (rel err ≫ 1e-8) or that test is not sensitive to the umklapp bookkeeping."""
    ctx, hbr = si["ctx"], si["hbr"]
    iq = 1
    assert np.any(np.asarray(ctx["arr"]["G0t"][iq]) != 0), "q does not wrap any k"
    chi, _ = _oracle_chi(si, iq, 0.0)
    phi, nq = _fields(si, iq)
    bad = dict(ctx, arr=dict(ctx["arr"], G0t=jnp.zeros_like(ctx["arr"]["G0t"])))
    rho = np.asarray(hbr.apply_chi_high(bad, iq, 0.0, phi, tol=1e-11))
    err = _rel(rho[:nq], chi @ phi[:nq])
    print(f"V1 without umklapp phase: rel err {err:.2e}")
    assert err > 1e-3


def test_refuses_out_of_scope_decks(si):
    """One-line refusals: a k list not closed under k → −k, and no occupied/retained gap."""
    hbr, H_list = si["hbr"], si["H_list"]
    nL = si["nL"]
    psi = np.stack([C[:nL] for C in si["C"]])
    e = np.stack([E[:nL] for E in si["E"]])
    with pytest.raises(ValueError, match="k -> -k"):
        hbr.assemble_high_band_context(H_list, si["kv"] + np.array([0.1, 0.0, 0.0]), psi, e,
                                       n_occ=N_OCC, crystal=si["cr"], vnl_setup=si["vnl"])
    e_metal = e.copy()
    e_metal[0, N_OCC - 1] = e[:, N_OCC].min() + 0.01
    with pytest.raises(ValueError, match="metals"):
        hbr.assemble_high_band_context(H_list, si["kv"], psi, e_metal, n_occ=N_OCC,
                                       crystal=si["cr"], vnl_setup=si["vnl"])


def test_chebyshev_moments_high_match_excluded_band_sum(si):
    """Q-projected Gram moments of the lifted H, contracted with exponential and paired-resolvent
    coefficients, = Σ_{h∉L} S^†|h⟩ f(ε_h) ⟨h|S| per k (complete basis), rel < 1e-10.

    The Σ_H primitive in the LORRAX H (THEORY_ADDENDUM §5 E5).  Fails if: Q is not
    applied to the sources (retained states leak in at λ* = a_k), the per-k interval
    is not broadcast over the k stack, the lifted H moves an excluded state, or the
    doubling identity is fed a non-Hermitian apply."""
    from solvers.high_band_resolvent import (exponential_chebyshev_coefficients,
                                             paired_resolvent_chebyshev_coefficients)
    ctx, hbr = si["ctx"], si["hbr"]
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(11)
    S = (rng.normal(size=(nk, 3, 1, ngk)) + 1j * rng.normal(size=(nk, 3, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    e0 = np.asarray(ctx["arr"]["e_occ"])[:, -1]
    rows, fns = [], []
    for tau in (0.4, 2.0):
        cs = [exponential_chebyshev_coefficients(a[k], b[k], tau, a[k], rtol=1e-13)[0]
              for k in range(nk)]
        rows.append(cs)
        fns.append(lambda lam, k, tau=tau: np.exp(-tau * (lam - a[k])))
    cz, _ = paired_resolvent_chebyshev_coefficients(a, b, e0, 2.0j, rtol=1e-12)
    rows.append(list(cz))
    fns.append(lambda lam, k: 1 / (lam - e0[k] - 2j) + 1 / (lam - e0[k] + 2j))
    p1 = max(len(c) for r in rows for c in r)
    coef = np.stack([np.stack([np.pad(c, (0, p1 - len(c))) for c in r]) for r in rows])
    G = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True))
    worst = 0.0
    for k in range(nk):
        Ch = si["C"][k][si["nL"]:].reshape(-1, ngk)            # excluded, (h, ngk), ns = 1
        lam = si["E"][k][si["nL"]:]
        W = Ch.conj() @ S[k].reshape(3, ngk).T                  # ⟨h|s⟩ (h, src)
        for j, f in enumerate(fns):
            ref = W.conj().T @ (f(lam, k)[:, None] * W)
            worst = max(worst, np.max(np.abs(G[j, k] - ref)) / np.max(np.abs(ref)))
    print(f"V1 moments (lifted H, Q S): rel err {worst:.1e}, degree {p1 - 1}, "
          f"H-applications {p1 // 2}")
    assert worst < 1e-10


def test_field_blocks_are_exact_and_memory_bounded(si):
    """Fixed-shape field blocks (zero-padded tail) give the unblocked action; a memory budget
    picks the block from XLA's compiled footprint and one compile serves every q.

    Fails if: the padded tail columns leak into the result or the info, block
    boundaries reorder columns, the plan ignores the budget (footprint > budget), or
    a second q recompiles the kernel."""
    ctx, hbr = si["ctx"], si["hbr"]
    phi, nq = _fields(si, 1, r=5, seed=21)
    ref = np.asarray(hbr.apply_chi_high(ctx, 1, 2j, phi, backend="cg", tol=1e-10))
    blk, info = hbr.apply_chi_high(ctx, 1, 2j, phi, backend="cg", tol=1e-10, field_block=2,
                                   return_info=True)
    assert info["field_block"] == 2 and len(info["solver"]) == 3
    assert info["solver"][-1]["iterations"].shape[-1] == 1
    err = _rel(np.asarray(blk), ref)
    one = hbr.apply_chi_high(ctx, 1, 2j, phi[:, :1], backend="cg", tol=1e-10, field_block=4,
                             return_info=True)[1]
    need4 = one["kernel_bytes"]
    budget = 0.6 * need4                       # forces a block below 4
    rb, ib = hbr.apply_chi_high(ctx, 1, 2j, phi, backend="cg", tol=1e-10,
                                memory_budget=budget, return_info=True)
    n_exec = len(ctx["_chi_exec"])
    rq0 = hbr.apply_chi_high(ctx, 0, 2j, phi, backend="cg", tol=1e-10,
                             memory_budget=budget, return_info=True)[1]
    print(f"V1 field blocks: exact {err:.1e}; budget {budget / 2**20:.0f} MiB -> block "
          f"{ib['field_block']} ({ib['kernel_bytes'] / 2**20:.0f} MiB); executables after "
          f"a second q {n_exec} -> {len(ctx['_chi_exec'])}")
    assert err < 1e-13
    assert ib["kernel_bytes"] <= budget and ib["field_block"] < 4
    assert _rel(np.asarray(rb), ref) < 1e-13
    assert rq0["field_block"] == ib["field_block"]
    assert len(ctx["_chi_exec"]) == n_exec            # q = 0 reuses q = 1's kernel


def test_mesh_paths_match_single_device(si):
    """k'-row sharding over a 2x2 mesh (27 k padded to 28) = the single-device kernels.

    Fails if: a row's H operands do not travel with it (wrong H on a shard), padded
    rows contribute (non-zero sources or operands), the χ_H density is not summed over
    devices or summed twice, the coefficient rows are mis-sharded, or the moments
    output axis is assembled out of k order."""
    from jax.sharding import Mesh
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 devices (tests/conftest.py emulates 4 CPU devices)")
    ctx, hbr = si["ctx"], si["hbr"]
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(5)
    S = (rng.normal(size=(nk, 3, 1, ngk)) + 1j * rng.normal(size=(nk, 3, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    cs = [exponential_chebyshev_coefficients(a[k], b[k], 0.7, a[k], rtol=1e-12)[0]
          for k in range(nk)]
    p1 = max(len(c) for c in cs)
    coef = np.stack([np.pad(c, (0, p1 - len(c))) for c in cs])[None]   # (1, nk, p1)
    G1 = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True))
    G4 = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True, mesh=mesh))
    em = _rel(G4, G1)
    phi, nq = _fields(si, 1, r=3, seed=8)
    errs = []
    for z, backend in ((0.0, "cg"), (2j, "cg"), (2j, "chebyshev")):
        r1, i1 = hbr.apply_chi_high(ctx, 1, z, phi, backend=backend, tol=1e-10,
                                    return_info=True)
        r4, i4 = hbr.apply_chi_high(ctx, 1, z, phi, backend=backend, tol=1e-10,
                                    return_info=True, mesh=mesh)
        errs.append(_rel(np.asarray(r4), np.asarray(r1)))
        if backend == "cg":
            assert int(i4["solver"][0]["iterations"]) == int(
                np.max(i1["solver"][0]["iterations"]))
            assert int(i4["solver"][0]["converged"]) == 1
    print(f"V1 mesh 2x2 vs 1 device: moments {em:.1e}; chi_H {', '.join(f'{e:.1e}' for e in errs)}")
    assert em < 1e-12
    assert max(errs) < 1e-12


def test_sharded_context_matches_whole_context(si):
    """A context BUILT distributed (each device's k rows only, 27 k → 28 rows on 2x2) gives the
    whole context's spectral data, moments and χ_H (wrapping q: the k−q source rows cross
    devices through the ring permutation).

    Fails if: a row is built from the wrong k, the padded row contributes, the k−q
    permutation of u_occ_r picks the wrong source row or device, the host tables
    (e_src, kbar2, G0t) are mis-indexed, or the union sphere differs from the whole one."""
    from jax.sharding import Mesh
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 devices (tests/conftest.py emulates 4 CPU devices)")
    ctx, hbr = si["ctx"], si["hbr"]
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    nL = si["nL"]
    seen = []

    def row_inputs(ks):
        seen.append(list(ks))
        return ([si["H_list"][k] for k in ks], np.stack([si["C"][k][:nL] for k in ks]),
                np.stack([si["E"][k][:nL] for k in ks]))
    cs = hbr.assemble_high_band_context_sharded(
        row_inputs, si["kv"], n_occ=N_OCC, crystal=si["cr"], mesh=mesh, qvecs=QVECS,
        e_next=np.array([E[nL] for E in si["E"]]), vnl_setup=si["vnl"], spectral="chebyshev")
    d0, d1 = ctx["diagnostics"], cs["diagnostics"]
    assert np.allclose(d1["a"], d0["a"], rtol=0, atol=1e-12)
    assert np.allclose(d1["b"], d0["b"], rtol=0, atol=1e-9)
    assert cs["sphere_tx"].bbox_shape == ctx["sphere_tx"].bbox_shape
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(13)
    S = (rng.normal(size=(nk, 2, 1, ngk)) + 1j * rng.normal(size=(nk, 2, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    G1 = np.asarray(hbr.chebyshev_moments_high(ctx, S, n_moments=9, gram=True))
    G4 = np.asarray(hbr.chebyshev_moments_high(cs, S, n_moments=9, gram=True, mesh=mesh))
    em = _rel(G4, G1)
    phi, nq = _fields(si, 1, r=3, seed=4)
    errs = []
    for z in (0.0, 2j):
        r1 = np.asarray(hbr.apply_chi_high(ctx, 1, z, phi, backend="cg", tol=1e-10))
        r4 = np.asarray(hbr.apply_chi_high(cs, 1, z, phi, backend="cg", tol=1e-10, mesh=mesh))
        errs.append(_rel(r4, r1))
    with pytest.raises(ValueError, match="sharded"):
        hbr.apply_chi_high(cs, 1, 0.0, phi)
    print(f"V1 sharded context: rows/device {d1['rows_per_device']}, a {np.max(np.abs(d1['a'] - d0['a'])):.1e}, "
          f"moments {em:.1e}, chi_H {errs[0]:.1e} / {errs[1]:.1e}")
    assert em < 1e-12 and max(errs) < 1e-12


def test_moments_memory_blocking_and_source_sharding(si):
    """k'-row chunks (explicit and budget-planned) and source-axis sharding (ket all-gather)
    reproduce the one-shot moments; an output larger than the budget refuses.

    Fails if: a chunk's coefficient rows or operands are misaligned with its source
    rows, padded chunk rows leak, the ket gather assembles the Gram panel out of
    source order, the panel rows are mis-sharded, or the plan exceeds its budget."""
    from jax.sharding import Mesh
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    ctx, hbr = si["ctx"], si["hbr"]
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(17)
    S = (rng.normal(size=(nk, 6, 1, ngk)) + 1j * rng.normal(size=(nk, 6, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    rows = [[exponential_chebyshev_coefficients(a[k], b[k], t, a[k], rtol=1e-12)[0]
             for k in range(nk)] for t in (0.3, 1.2)]
    p1 = max(len(c) for r in rows for c in r)
    coef = np.stack([np.stack([np.pad(c, (0, p1 - len(c))) for c in r]) for r in rows])
    ref = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True))
    refd = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=False))
    e_kb = _rel(np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True,
                                                      k_block=5)), ref)
    out_bytes = 16.0 * 2 * nk * 6 * 6
    plan = hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True,
                                      memory_budget=out_bytes + 2e6)
    e_plan = _rel(np.asarray(plan), ref)
    with pytest.raises(ValueError, match="high_band_memory"):
        hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True, memory_budget=out_bytes / 2)
    errs = {}
    if len(jax.devices()) >= 4:
        mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
        for src in (("y",), ("x", "y")):
            g = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True, mesh=mesh,
                                                      source_axes=src))
            d = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=False, mesh=mesh,
                                                      source_axes=src))
            errs[src] = (_rel(g, ref), _rel(d, refd))
    print(f"V1 moments blocking: k_block 5 {e_kb:.1e}, planned {e_plan:.1e}; source-sharded "
          + "; ".join(f"{k}: gram {v[0]:.1e} diag {v[1]:.1e}" for k, v in errs.items()))
    assert e_kb < 1e-13 and e_plan < 1e-13
    assert all(max(v) < 1e-13 for v in errs.values())


# ═══════════════════════════════════════════════════════════════════════
#  K6: the dense spectral backend (exact eigenpairs of the dense H_lift)
# ═══════════════════════════════════════════════════════════════════════

def _dense_ctx(si, **kw):
    """The fixture context on the dense route (fresh caches)."""
    ctx = {k: v for k, v in si["ctx"].items() if not str(k).startswith("_")}
    ctx.update(spectral_backend="dense", **kw)
    return ctx


def _exp(tau, e0, lam):
    return jnp.exp(-tau * (lam - e0))[None]


def test_dense_moments_match_chebyshev_and_complete_basis(si):
    """Dense moments (cached and per-k' eigenvectors; gram, diagonal, stacked, streamed)
    = the Chebyshev route with the same coefficients (rounding) and the complete-basis
    sum; the exact kernel (no polynomial) = the complete-basis sum; the retained-set
    check reports Ψ_L as the lifted eigenbasis.

    Fails if: the dense H is not the operator of the recurrence (V_NL, spinor order,
    pad slots), the lift or Q is missing (retained states leak at λ* = a_k), the
    series is evaluated on the wrong interval, P^†diag(f)P is transposed/conjugated,
    a row's eigenvectors pair with another row's sources or coefficients, or the
    streamed / stacked contracts drift from the Chebyshev ones."""
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    ctx, hbr = si["ctx"], si["hbr"]
    nk, ngk, nL = ctx["nk"], ctx["ngkmax"], si["nL"]
    rng = np.random.default_rng(23)
    S = (rng.normal(size=(nk, 4, 1, ngk)) + 1j * rng.normal(size=(nk, 4, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    e0 = float(a.min())
    taus = (0.4, 2.0)
    rows = [[exponential_chebyshev_coefficients(a[k], b[k], t, e0, rtol=1e-13)[0]
             for k in range(nk)] for t in taus]
    p1 = max(len(c) for r in rows for c in r)
    coef = np.stack([np.stack([np.pad(c, (0, p1 - len(c))) for c in r]) for r in rows])
    cheb = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True))
    chebd = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=False))
    stk = np.asarray(hbr.chebyshev_moments_high(ctx, S, n_moments=7, gram=False))
    errs = {}
    for label, kw in (("cached", {}), ("per-k'", dict(dense_cache_bytes=1.0))):
        dc = _dense_ctx(si, **kw)
        assert hbr.spectral_backend(dc) == "dense"
        G = np.asarray(hbr.chebyshev_moments_high(dc, S, coef=coef, gram=True))
        Gd = np.asarray(hbr.chebyshev_moments_high(dc, S, coef=coef, gram=False))
        st = np.asarray(hbr.chebyshev_moments_high(dc, S, n_moments=7, gram=False))
        sm = np.asarray(hbr.chebyshev_moments_high(dc, S, coef=coef[..., None, :] * np.ones(
            (1, 1, 4, 1)), gram=False))                      # per-source table: streamed form
        errs[label] = (_rel(G, cheb), _rel(Gd, chebd), _rel(st, stk), _rel(sm, chebd))
        assert (dc.get("_mom_dense", {}).get(None) is not None) == (label == "cached")
        rep = dc["dense_diag"]
        assert rep["n_window"][0] >= nL and rep["n_physical"][0] > nL
        assert rep["retained_leak_max"] < 1e-10 and rep["retained_dlam_max"] < 1e-9
        assert rep["retained_resid_max"] < 1e-9
        assert -1.0 - 1e-9 <= rep["x_min"] and rep["x_max"] <= 1.0 + 1e-9
    dc = _dense_ctx(si)
    ex = np.asarray(hbr.spectral_sum_high(
        dc, S, __import__("functools").partial(_exp, taus[1], e0), gram=True))[0]
    worst_ex = worst_cb = 0.0
    for k in range(nk):
        Ch = si["C"][k][nL:].reshape(-1, ngk)
        lam = si["E"][k][nL:]
        W = Ch.conj() @ S[k].reshape(4, ngk).T
        ref = W.conj().T @ (np.exp(-taus[1] * (lam - e0))[:, None] * W)
        worst_ex = max(worst_ex, np.max(np.abs(ex[k] - ref)) / np.max(np.abs(ref)))
        worst_cb = max(worst_cb, np.max(np.abs(cheb[1, k] - ref)) / np.max(np.abs(ref)))
    print("V1 dense vs Chebyshev (gram, diag, stacked, per-source streamed): "
          + "; ".join(f"{k} " + ", ".join(f"{e:.1e}" for e in v) for k, v in errs.items())
          + f"; exact kernel vs complete basis {worst_ex:.1e} (Chebyshev {worst_cb:.1e}); "
          f"retained check {dc['dense_diag']}")
    assert max(max(v) for v in errs.values()) < 1e-11
    assert worst_ex < 1e-11


def test_dense_chi_matches_complete_basis(si):
    """χ_H(q, z) from the dense eigenbasis = the explicit ordered sum over every excluded
    band (wrapping q included) and = the Chebyshev route; ``chebyshev`` on a dense
    context is served by the eigenbasis.

    Fails if: the TRS pair 1/(λ−ε−z) + 1/(λ−ε+z) is mis-signed, the row's occupied
    energies pair with the wrong target row, the eigenvectors of k' act on a source
    of another k', or the density adjoint is skipped."""
    hbr = si["hbr"]
    dc = _dense_ctx(si)
    worst = []
    for iq in (0, 1):
        for z in Z_LIST:
            chi, Gq = _oracle_chi(si, iq, z)
            phi, nq = _fields(si, iq, r=3, seed=3)
            rho, info = hbr.apply_chi_high(dc, iq, z, phi, backend="chebyshev",
                                           return_info=True)
            assert info["backend"] == "dense" and "solver" not in info
            ref = chi @ phi[:nq]
            worst.append(_rel(np.asarray(rho)[:nq], ref))
    ctx = si["ctx"]
    phi, nq = _fields(si, 1, r=3, seed=9)
    rc = np.asarray(hbr.apply_chi_high(ctx, 1, 2j, phi, backend="chebyshev", tol=1e-12))
    rd = np.asarray(hbr.apply_chi_high(dc, 1, 2j, phi, backend="dense"))
    print(f"V1 dense chi_H vs complete basis: {', '.join(f'{e:.1e}' for e in worst)}; "
          f"vs Chebyshev {_rel(rd, rc):.1e}")
    assert max(worst) < 1e-10 and _rel(rd, rc) < 1e-10


def test_dense_mesh_and_auto_choice(si):
    """Dense on a 2x2 mesh (27 rows padded to 28; cached and per-k') = one device;
    ``auto`` resolves by ns·ngkmax; an exact kernel on a Chebyshev context refuses.

    Fails if: a padded row contributes, the cached eigenvectors are mis-sharded against
    the sources, or the auto threshold is read the wrong way round."""
    from jax.sharding import Mesh
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    hbr = si["hbr"]
    ctx = si["ctx"]
    n = ctx["ns"] * ctx["ngkmax"]
    assert hbr.spectral_backend(dict(ctx, spectral_backend="auto", dense_max_dim=n)) == "dense"
    assert hbr.spectral_backend(dict(ctx, spectral_backend="auto",
                                     dense_max_dim=n - 1)) == "chebyshev"
    with pytest.raises(ValueError, match="high_band_spectral_kernel"):
        hbr.spectral_sum_high(ctx, np.zeros((ctx["nk"], 1, 1, ctx["ngkmax"])),
                              __import__("functools").partial(_exp, 1.0, 0.0))
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 devices (tests/conftest.py emulates 4 CPU devices)")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(29)
    S = (rng.normal(size=(nk, 3, 1, ngk)) + 1j * rng.normal(size=(nk, 3, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    cs = [exponential_chebyshev_coefficients(a[k], b[k], 0.7, a[k], rtol=1e-12)[0]
          for k in range(nk)]
    p1 = max(len(c) for c in cs)
    coef = np.stack([np.pad(c, (0, p1 - len(c))) for c in cs])[None]
    phi, nq = _fields(si, 1, r=3, seed=8)
    out = {}
    for label, kw in (("cached", {}), ("per-k'", dict(dense_cache_bytes=1.0))):
        dc = _dense_ctx(si, **kw)
        G1 = np.asarray(hbr.chebyshev_moments_high(dc, S, coef=coef, gram=True))
        G4 = np.asarray(hbr.chebyshev_moments_high(dc, S, coef=coef, gram=True, mesh=mesh))
        out[label] = [_rel(G4, G1)]
        if label == "cached":
            r1 = np.asarray(hbr.apply_chi_high(dc, 1, 2j, phi))
            r4 = np.asarray(hbr.apply_chi_high(dc, 1, 2j, phi, mesh=mesh))
            out[label].append(_rel(r4, r1))
    print("V1 dense mesh 2x2 vs 1 device: "
          + "; ".join(f"{k} " + ", ".join(f"{e:.1e}" for e in v) for k, v in out.items()))
    assert max(max(v) for v in out.values()) < 1e-12


def test_dense_checks_fail_when_they_should(si):
    """The two dense checks are falsifiable: a shrunken upper bound b_k trips the
    enclosure gate for polynomial forms; a retained set rotated into the excluded
    space is reported (leak ≈ the rotation weight)."""
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    hbr = si["hbr"]
    ctx = si["ctx"]
    nk, ngk, nL = ctx["nk"], ctx["ngkmax"], si["nL"]
    bad = _dense_ctx(si)
    bad["arr"] = dict(ctx["arr"], b=ctx["arr"]["b"] * 0.5)
    S = np.ones((nk, 1, 1, ngk)) * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    with pytest.raises(ValueError, match="high_band_dense_enclosure"):
        hbr.chebyshev_moments_high(bad, S, n_moments=4, gram=True)
    rot = _dense_ctx(si)
    psi = np.array(ctx["arr"]["psi_L"])
    th = 0.3
    exc = si["C"][0][nL][None]
    psi[0, nL - 1] = np.cos(th) * psi[0, nL - 1] + np.sin(th) * exc[0]
    rot["arr"] = dict(ctx["arr"], psi_L=jnp.asarray(psi))
    hbr.dense_spectrum(rot)
    rd = rot["dense_diag"]
    print(f"V1 dense checks: enclosure gate fired; rotated psi_L: outside the lam* "
          f"eigenspace {rd['retained_leak_max']:.3f}, residual {rd['retained_resid_max']:.2e} Ry, "
          f"lowest n_L - lam* {rd['retained_dlam_max']:.2e} Ry (sin^2 = {np.sin(th) ** 2:.3f})")
    assert rd["retained_leak_max"] > 1e-3 and rd["retained_resid_max"] > 1e-3


def test_fp32_h_apply_in_the_recurrence(si):
    """``h_precision = fp32``: the Chebyshev moments with H applied in single precision stay
    within single-precision accuracy of FP64 and differ from it (the FP32 path really ran).

    Fails if: the cast is skipped (difference 0), the recurrence or the inner products drop
    to FP32 (error ~1e-4 after ~60 steps), or the operands are cast inconsistently."""
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    ctx, hbr = si["ctx"], si["hbr"]
    nk, ngk = ctx["nk"], ctx["ngkmax"]
    rng = np.random.default_rng(31)
    S = (rng.normal(size=(nk, 3, 1, ngk)) + 1j * rng.normal(size=(nk, 3, 1, ngk)))
    S = S * np.asarray(ctx["arr"]["mask"])[:, None, None, :]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    cs = [exponential_chebyshev_coefficients(a[k], b[k], 1.0, a[k], rtol=1e-12)[0]
          for k in range(nk)]
    p1 = max(len(c) for c in cs)
    coef = np.stack([np.pad(c, (0, p1 - len(c))) for c in cs])[None]
    G64 = np.asarray(hbr.chebyshev_moments_high(ctx, S, coef=coef, gram=True))
    c32 = {k: v for k, v in ctx.items() if not str(k).startswith("_")}
    c32["h_precision"] = "fp32"
    G32 = np.asarray(hbr.chebyshev_moments_high(c32, S, coef=coef, gram=True))
    err = _rel(G32, G64)
    print(f"V1 fp32 H-apply in the recurrence: rel diff vs fp64 {err:.1e} (degree {p1 - 1})")
    assert 1e-10 < err < 1e-5
