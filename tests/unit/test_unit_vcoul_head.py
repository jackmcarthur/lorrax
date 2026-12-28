"""Unit tests for 3D/2D vcoul q->0 head integration and HL-PPM head guards."""

from __future__ import annotations

import numpy as np
import pytest


def _si_fcc_geometry(a_bohr: float = 10.26):
    from vcoul import CoulombGeometry

    avec = 0.5 * a_bohr * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    celvol = float(abs(np.linalg.det(avec)))
    return CoulombGeometry(bvec=bvec, cell_volume=celvol)


def _slab_geometry(a_bohr: float = 6.0, c_bohr: float = 20.0):
    from vcoul import CoulombGeometry

    avec = np.diag([a_bohr, a_bohr, c_bohr]).astype(np.float64)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    celvol = float(abs(np.linalg.det(avec)))
    return CoulombGeometry(bvec=bvec, cell_volume=celvol)


def test_bulk3d_analytic_sphere_isotropic_exact_and_anisotropic_convergence():
    """Bulk3D._screened_means with analytic_sphere=True must satisfy the exact isotropic
    identity wcoul0(S = s I) == vc0 / (1 - 8 pi s) to machine precision, agree with
    an independent 3D reference on anisotropic S, and average all batches in epshead."""
    from vcoul import Bulk3D

    geom = _si_fcc_geometry()
    kgrid = (4, 4, 4)
    vc = Bulk3D()

    # 1. Exact isotropic identity: S = s * I_3 => wcoul0 = vc0 / (1 - 8 pi s).
    for s in (-0.45 + 0.0j, -0.35 + 0.08j, -0.05 + 0.12j):
        S_iso = s * np.eye(3, dtype=np.complex128)
        vc0, wc0 = vc.q0_average(
            geom, kgrid, S_cart=S_iso, nsamples=8192, qmc_reps=2, analytic_sphere=True)
        expected = vc0 / (1.0 - 8.0 * np.pi * s)
        np.testing.assert_allclose(wc0, expected, rtol=1.0e-13, atol=1.0e-14)
        # q0_average_screened must match q0_average to machine precision.
        vc_scr, wc_scr = vc.q0_average_screened(
            geom, kgrid, S_carts=S_iso[None], nsamples=8192, qmc_reps=2, analytic_sphere=True)
        np.testing.assert_allclose(vc_scr, vc0, rtol=1.0e-14, atol=1.0e-14)
        np.testing.assert_allclose(wc_scr[0], wc0, rtol=1.0e-14, atol=1.0e-14)

    # 2. Anisotropic dielectric tensor: analytic_sphere=True converges rapidly across sample
    #    counts (exact correlated cancellation of the 1/q^2 singularity) and agrees closely
    #    with pure Sobol in the screening ratio wc0 / vc0.
    S_aniso = np.diag([-0.30 + 0.04j, -0.45 + 0.06j, -0.60 + 0.09j])
    vc0_sph_lo, wc0_sph_lo = vc.q0_average(
        geom, kgrid, S_cart=S_aniso, nsamples=8192, qmc_reps=2, analytic_sphere=True)
    vc0_sph_hi, wc0_sph_hi = vc.q0_average(
        geom, kgrid, S_cart=S_aniso, nsamples=65536, qmc_reps=4, analytic_sphere=True)
    vc0_ref, wc0_ref = vc.q0_average(
        geom, kgrid, S_cart=S_aniso, nsamples=32768, qmc_reps=4, analytic_sphere=False)
    wc_corr_lo = wc0_sph_lo - vc0_sph_lo
    wc_corr_hi = wc0_sph_hi - vc0_sph_hi
    assert abs(wc_corr_lo - wc_corr_hi) / abs(wc_corr_hi) < 5.0e-4
    # Screening ratio W(0)/v(0) agrees between analytic_sphere=True and pure Sobol.
    assert abs(wc0_sph_hi / vc0_sph_hi - wc0_ref / vc0_ref) / abs(wc0_sph_hi / vc0_sph_hi) < 5.0e-3

    # 3. Static metallic Thomas-Fermi head (static_kappa2 > 0) with analytic_sphere=True.
    kappa2 = 0.25
    _, wc0_m = vc.q0_average(
        geom, kgrid, static_kappa2=kappa2, nsamples=16384, qmc_reps=4, analytic_sphere=True)
    _, wc0_m_ref = vc.q0_average(
        geom, kgrid, static_kappa2=kappa2, nsamples=65536, qmc_reps=4, analytic_sphere=False)
    assert abs(wc0_m - wc0_m_ref) / abs(wc0_m_ref) < 2.0e-3

    # 4. Metallic extra_chi with analytic_sphere=True matches static_kappa2 limit
    #    8 pi / (q^2 + kappa2) when S = 0 and extra_chi(q) = -kappa2 / (8 pi).
    chi_fn = lambda qcart: np.full(qcart.shape[0], -kappa2 / (8.0 * np.pi), dtype=np.complex128)
    _, wc0_chi = vc.q0_average(
        geom, kgrid, S_cart=np.zeros((3, 3), dtype=np.complex128), extra_chi=chi_fn,
        nsamples=16384, qmc_reps=4, analytic_sphere=True)
    np.testing.assert_allclose(wc0_chi, wc0_m, rtol=1.0e-12, atol=1.0e-12)

    # 5. epshead (= eps^-1_00) path averages ALL qmc_reps batches (not only batches[-1])
    #    and satisfies wc0 == vc0 * epshead exactly for both analytic_sphere=True and False.
    eps_inv = 0.088
    vc0_e, wc0_e = vc.q0_average(
        geom, kgrid, epshead=eps_inv, nsamples=4096, qmc_reps=4, analytic_sphere=True)
    np.testing.assert_allclose(wc0_e, vc0_e * eps_inv, rtol=1.0e-13, atol=1.0e-14)
    # Also verify pure-Sobol multi-batch epshead matches vc0 * epshead (averages all batches).
    vc0_mb, wc0_mb = vc.q0_average(
        geom, kgrid, epshead=eps_inv, nsamples=4096, qmc_reps=4, analytic_sphere=False)
    np.testing.assert_allclose(wc0_mb, vc0_mb * eps_inv, rtol=1.0e-13, atol=1.0e-14)


def test_minibz_skewed_triclinic_voronoi_nmax():
    """Skewed triclinic mini-BZ folding must use nmax >= 3 so folded points stay minimal."""
    from vcoul import CoulombGeometry
    from vcoul.minibz import _sample_q0_minibz_qpoints, minibz_inscribed_sphere_r2

    bvec = np.array(
        [[1.0, 0.0, 0.0], [1.7, 0.45, 0.0], [1.5, 0.35, 0.5]], dtype=np.float64
    )
    celvol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
    geom = CoulombGeometry(bvec=bvec, cell_volume=celvol)
    kgrid = (2, 2, 2)
    batches = _sample_q0_minibz_qpoints(
        geom, kgrid, nsamples=512, method="sobol", qmc_reps=1,
        analytic_sphere=False, is_2d=False)
    qpts = np.asarray(batches[0])
    # Every sampled point must be in the true Voronoi cell: |q| <= |q + G_mini| for all
    # integer shifts in [-3, 3]^3.
    b_mini = bvec / np.asarray(kgrid, dtype=np.float64)[:, None]
    shifts = np.mgrid[-3:4, -3:4, -3:4].reshape(3, -1).T
    g_vecs = shifts @ b_mini
    q2 = np.sum(qpts**2, axis=1)
    q_shifted_min2 = np.min(np.sum((qpts[:, None, :] + g_vecs[None, :, :])**2, axis=2), axis=1)
    assert float(np.max(q2 - q_shifted_min2)) < 1.0e-12
    r2 = minibz_inscribed_sphere_r2(bvec, kgrid)
    assert r2 > 0.0
    g_nonzero = g_vecs[np.any(shifts != 0, axis=1)]
    assert r2 <= 0.25 * float(np.min(np.sum(g_nonzero**2, axis=1))) + 1.0e-12


def test_slab2d_metallic_gate_and_hl_head_3d_guard():
    """Slab2D metallic head paths must raise a clear GATE ValueError, and HL-PPM head
    fits must refuse non-3D slabs and unphysical/antiscreened inputs cleanly."""
    from vcoul import Slab2D
    from gw.head_correction import HeadSample, fit_head_hl_analytic, fit_head_hl_analytic_from_sample

    geom = _slab_geometry()
    slab = Slab2D()
    with pytest.raises(ValueError, match="GATE slab_q0_metallic_unsupported"):
        slab.q0_average(geom, (4, 4, 1), static_kappa2=0.1)
    with pytest.raises(ValueError, match="GATE slab_q0_metallic_unsupported"):
        slab.q0_average_screened(
            geom, (4, 4, 1),
            S_carts=np.zeros((1, 3, 3), dtype=np.complex128),
            extra_chi_rows=[lambda q: np.zeros(q.shape[0])],
        )

    # HL-PPM head guards: bare 2D call without geometry asks for slab geometry; 0D refused cleanly.
    with pytest.raises(ValueError, match="GATE hl_head_2d_needs_geometry"):
        fit_head_hl_analytic(vc0=10.0, wcoul0_static=2.0, omega_p_sq_ry=1.0, sys_dim=2)
    sample_2d = HeadSample(vc0=10.0, wcoul0=2.0, source="test", omega=0.0j, sys_dim=2)
    with pytest.raises(ValueError, match="GATE hl_head_2d_needs_geometry"):
        fit_head_hl_analytic_from_sample(sample_2d, omega_p_sq_ry=1.0)
    # 2D slab HL-PPM head with geometry and kgrid succeeds cleanly!
    hl_2d = fit_head_hl_analytic_from_sample(
        sample_2d, omega_p_sq_ry=1.0, geometry=geom, kgrid=(4, 4, 1),
    )
    assert hl_2d.omega_h > 0.0 and hl_2d.R_h > 0.0 and hl_2d.wc_head_0 < 0.0
    # 0D box has no macroscopic head -> refused.
    with pytest.raises(ValueError, match="GATE hl_head_dim_unsupported"):
        fit_head_hl_analytic(vc0=10.0, wcoul0_static=2.0, omega_p_sq_ry=1.0, sys_dim=0)
    with pytest.raises(ValueError, match="GATE hl_head_omega_p_invalid"):
        fit_head_hl_analytic(vc0=10.0, wcoul0_static=2.0, omega_p_sq_ry=0.0, sys_dim=3)
    with pytest.raises(ValueError, match="GATE hl_head_antiscreened"):
        fit_head_hl_analytic(vc0=10.0, wcoul0_static=12.0, omega_p_sq_ry=1.0, sys_dim=3)
    # Valid 3D HL-PPM still succeeds cleanly.
    hl = fit_head_hl_analytic(vc0=10.0, wcoul0_static=2.0, omega_p_sq_ry=1.5, sys_dim=3)
    assert hl.omega_h > 0.0 and hl.R_h > 0.0 and hl.wc_head_0 < 0.0


def test_minibz_body_head_holohedry_point_group_invariance():
    """build_v_head_miniBZ_fn_3d must be invariant to machine precision under all
    lattice point-group (holohedry) operations (cubic 48 ops, hexagonal 24 ops)
    as well as inversion K -> -K, so IBZ and nosym runs get identical V(q)."""
    from vcoul.minibz import _minibz_holohedry_half_ops, build_v_head_miniBZ_fn_3d

    # 1. BCC primitive cell (FCC reciprocal lattice, 48 cubic ops -> 24 half-ops).
    a = 8.0
    avec_bcc = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    bvec_fcc = 2.0 * np.pi * np.linalg.inv(avec_bcc).T
    vol_bcc = abs(float(np.linalg.det(avec_bcc)))
    half_bcc = _minibz_holohedry_half_ops(bvec_fcc, (3, 3, 3))
    assert half_bcc.shape == (24, 3, 3)

    fn_bcc = build_v_head_miniBZ_fn_3d((3, 3, 3), bvec_fcc, vol_bcc, nmc=4096)
    k0 = (np.array([0.0, 0.0, 1.0 / 3.0]) @ bvec_fcc)
    orbit = np.concatenate([half_bcc @ k0, -(half_bcc @ k0)], axis=0)
    vals = fn_bcc(orbit)
    np.testing.assert_allclose(vals, vals[0], rtol=1.0e-13, atol=1.0e-14)
    # Exact inversion K -> -K
    np.testing.assert_allclose(fn_bcc(np.vstack([k0, -k0]))[0],
                               fn_bcc(np.vstack([k0, -k0]))[1], rtol=1.0e-15, atol=0.0)

    # 2. Hexagonal cell (24 holohedry ops -> 12 half-ops).
    avec_hex = np.array([[6.0, 0.0, 0.0], [-3.0, 3.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 15.0]])
    bvec_hex = 2.0 * np.pi * np.linalg.inv(avec_hex).T
    vol_hex = abs(float(np.linalg.det(avec_hex)))
    half_hex = _minibz_holohedry_half_ops(bvec_hex, (4, 4, 1))
    assert half_hex.shape == (12, 3, 3)
    fn_hex = build_v_head_miniBZ_fn_3d((4, 4, 1), bvec_hex, vol_hex, nmc=4096)
    kh = (np.array([0.25, 0.0, 0.0]) @ bvec_hex)
    orbit_h = np.concatenate([half_hex @ kh, -(half_hex @ kh)], axis=0)
    vals_h = fn_hex(orbit_h)
    np.testing.assert_allclose(vals_h, vals_h[0], rtol=1.0e-13, atol=1.0e-14)


def test_minibz_cell_nodes_bulk_and_slab_exactness():
    """Pair test for ``vcoul.minibz_cell_nodes`` in 3D bulk and 2D slab cells."""
    from vcoul import Bulk3D, CoulombGeometry, Slab2D, minibz_cell_nodes

    # 3D simple cubic: exact cube integral of 1/q^2 over [-L/2, L/2]^3 is
    # (1/L^2) * 12 * (pi/4 - (1/2) ln(1+sqrt(2)) ...); check normalization, dyad trace, and Bulk3D agreement.
    a = 7.0
    avec = np.eye(3) * a
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    vol = float(abs(np.linalg.det(avec)))
    kgrid = (2, 2, 2)
    w, vw, vqq = minibz_cell_nodes(bvec, kgrid, slab=False, volume=vol)
    assert np.isclose(w.sum(), 1.0, atol=1e-13)
    assert np.isclose(np.einsum("j,jaa->", w, vqq), 8.0 * np.pi, rtol=1e-13)
    geom_3d = CoulombGeometry(bvec=bvec, cell_volume=vol)
    vc0_ref, _ = Bulk3D().q0_average(geom_3d, kgrid, epshead=1.0, analytic_sphere=True)
    # vc0_ref is <8*pi/q^2>_cell (bare units); vw.sum() is <8*pi/q^2>_cell / volume.
    np.testing.assert_allclose(vw.sum() * vol, float(np.real(vc0_ref)), rtol=2e-3)

    # 2D hexagonal slab: matches exact Wigner-Seitz polygon Slab2D.q0_average.
    avec_2d = np.array([[6.0, 0.0, 0.0], [-3.0, 3.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 24.0]])
    bvec_2d = 2.0 * np.pi * np.linalg.inv(avec_2d).T
    vol_2d = float(abs(np.linalg.det(avec_2d)))
    kgrid_2d = (3, 3, 1)
    w2, vw2, vqq2 = minibz_cell_nodes(bvec_2d, kgrid_2d, slab=True, volume=vol_2d)
    assert np.isclose(w2.sum(), 1.0, atol=1e-13)
    assert np.allclose(vqq2[:, 2, :], 0.0) and np.allclose(vqq2[:, :, 2], 0.0)
    geom_2d = CoulombGeometry(bvec=bvec_2d, cell_volume=vol_2d)
    vc0_slab, _ = Slab2D().q0_average(geom_2d, kgrid_2d, epshead=1.0)
    np.testing.assert_allclose(vw2.sum() * vol_2d, float(np.real(vc0_slab)), rtol=1e-3)
