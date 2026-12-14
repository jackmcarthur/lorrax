"""Comprehensive CPU unit tests for Wave 29H H3:
  1. services/minimax: levelled.py high-N / extreme-s hardening, zero-SciPy isolation, solver.py Lawson L_inf polish.
  2. services/vcoul: Box0D.q0_average bare units, box_fft 5-smooth rounding, 3D LLL mini-BZ Voronoi & holohedry,
     bulk_3d_lr analytic sphere (erf + small-u0 Taylor) & slab analytic_sphere refusal.
  3. services/symmetry_maps: exact_translations & filter_lattice_invariant_group, orbit_syms % _CANON_INV boundary
     chatter, exact 3-pass _min_image_residual, maps.py exact minimum-image wrap, density_symmetry_check spatial
     bucketing bit-exact parity.
  4. src/centroid: vacuum-slab material_support_weight & phase_space_floor, zero-vacuum placement across kpp/random/
     ensure_unique_centroids/_restore_orbit_pool, distributed Gumbel-top-k random init, charge_density anisotropic
     filtering, refine_descent _ops_in_descent_group IBZ guard, sketch_select conditioned CholQR2 + 2-stage TSQR+SVD
     fallback & GATE sketch_select_nonfinite + candidates NaN refusal, es_nufft even-box Nyquist & padded-DC scatter,
     D3 orbital_route streamed NUFFT & refine_face QDiskSpill duck-typing.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest


# ===========================================================================
# 1. services/minimax: levelled.py & solver.py
# ===========================================================================


def test_minimax_zero_scipy_import_isolation():
    """'scipy' must remain absent from sys.modules after minimax core calls."""
    code = (
        "import sys, minimax; "
        "t, w, n, err = minimax.noncrossing_levelled(100.0, 1e-6); "
        "assert n >= 1 and err <= 1e-6; "
        "rule = minimax.response_laplace_rule(0.1, 10.0, [0.05j], rel_tol=1e-6); "
        "assert rule is not None; "
        "assert 'scipy' not in sys.modules, 'scipy was imported!'; "
        "print('OK')"
    )
    env = dict(os.environ)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "OK" in res.stdout


@pytest.mark.parametrize(
    "R,N_max",
    [
        (2.0, 12), (2.0, 16), (2.0, 20), (2.0, 24), (2.0, 30), (2.0, 36), (2.0, 40),
        (10.0, 24), (10.0, 30), (10.0, 36), (10.0, 40),
    ],
)
def test_minimax_levelled_high_n_previously_crashing_cases(R: float, N_max: int):
    """All 11 previously crashing (R, N_max) high-N cases succeed with 0 warnings and finite outputs."""
    from minimax.levelled import noncrossing_levelled

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tau, weights, n_out, err = noncrossing_levelled(R, 1e-15, N_max=N_max)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert 1 <= n_out <= N_max
    assert np.all(np.isfinite(tau)) and np.all(tau > 0.0)
    assert np.all(np.isfinite(weights))
    assert math.isfinite(err) and err < 1e-11


def test_minimax_levelled_extreme_s_and_upper_triangular_guard():
    """Direct _level probe at extreme s_hi and _solve_upper_triangular overflow guard."""
    from minimax.levelled import _level, _solve_upper_triangular

    for x_min in (1.0, 5.0):
        xr = np.geomspace(x_min, 100.0 * x_min, 9)
        signs = (-1.0) ** np.arange(9)
        s0 = np.linspace(-1.0, math.log(1e6), 4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_out, w_out, _ = _level(xr, signs, s0, 100.0 * x_min, rtol=1e-6)
        assert len(caught) == 0, [str(w.message) for w in caught]
        assert np.all(np.isfinite(s_out)) and np.all(np.isfinite(w_out))

    # Overflow guard in _solve_upper_triangular
    r_tiny = np.array([[1e-320]], dtype=np.float64)
    rhs_big = np.array([1e300], dtype=np.float64)
    with pytest.raises(np.linalg.LinAlgError):
        _solve_upper_triangular(r_tiny, rhs_big)


def test_minimax_solver_imag_lawson_linf_never_worsens():
    """Lawson L_inf polish in solve_noncrossing_imag improves (never worsens) sup error vs lawson_iter=0."""
    from minimax.solver import solve_noncrossing_imag

    for R in (10.0, 100.0):
        _, _, err0 = solve_noncrossing_imag(6, R, 1.0, lawson_iter=0)
        _, _, err4 = solve_noncrossing_imag(6, R, 1.0, lawson_iter=4)
        assert math.isfinite(err4) and err4 <= err0 * (1.0 + 1e-12), (R, err0, err4)


# ===========================================================================
# 2. services/vcoul: box_0d, box_fft, minibz, bulk_3d
# ===========================================================================


def test_vcoul_box0d_q0_average_bare_units():
    """Box0D.q0_average returns bare vc0_raw (Ry*bohr^3), matching v_qG * V_cell and analytic WS integral."""
    from vcoul.box_0d import Box0D
    from vcoul.geometry import CoulombGeometry

    L = 20.0
    vol = L ** 3
    b = 2.0 * np.pi / L
    bvec = np.eye(3) * b
    bdot = bvec @ bvec.T
    geom = CoulombGeometry(bvec=bvec, cell_volume=vol, bdot=bdot, fft_grid=(24, 24, 24))
    kernel = Box0D()

    vc0, wc0 = kernel.q0_average(geom)
    vq0 = kernel.v_qG(geom, np.zeros(3), np.zeros((1, 3), dtype=int))
    vc0_f = float(np.real(vc0))
    wc0_f = float(np.real(wc0))
    vq0_f = float(np.real(vq0[0]))

    # Exact analytic bare integral int_{[-L/2,L/2]^3} (2/r) d^3r
    exact_bare = 2.0 * L * L * (3.0 * math.log((math.sqrt(3.0) + 1.0) / (math.sqrt(3.0) - 1.0)) - 0.5 * math.pi)
    assert abs(vc0_f - exact_bare) / exact_bare < 1e-3, (vc0_f, exact_bare)
    assert vc0_f == pytest.approx(wc0_f, rel=1e-15)
    assert vc0_f == pytest.approx(vq0_f * vol, rel=1e-13)


def test_vcoul_box_fft_round_up_fft_size_5smooth():
    """_round_up_fft_size returns strictly 5-smooth integers for n in 1..100, handles n<=1, refuses bad max_prime."""
    from vcoul.box_fft import _round_up_fft_size

    def _is_smooth(m: int, max_p: int) -> bool:
        for p in (2, 3, 5, 7, 11, 13):
            if p <= max_p:
                while m % p == 0:
                    m //= p
        return m == 1

    assert _round_up_fft_size(0) == 1
    assert _round_up_fft_size(-5) == 1
    assert _round_up_fft_size(1) == 1
    for n in range(1, 101):
        r = _round_up_fft_size(n, max_prime=5)
        assert r >= n and _is_smooth(r, 5), (n, r)
    assert _round_up_fft_size(7, max_prime=5) == 8
    assert _round_up_fft_size(11, max_prime=5) == 12
    assert _round_up_fft_size(13, max_prime=5) == 15
    with pytest.raises(ValueError):
        _round_up_fft_size(10, max_prime=1)


def _voronoi_violation_fraction(dq: np.ndarray, b_mini: np.ndarray, nmax: int = 6) -> float:
    """Fraction of Cartesian points ``dq`` strictly closer to a nonzero lattice vector of ``b_mini`` than to 0."""
    from vcoul.minibz import _lll_reduce_3d

    b_red = _lll_reduce_3d(b_mini)
    rng = np.arange(-nmax, nmax + 1)
    g_int = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3)
    g_int = g_int[np.any(g_int != 0, axis=1)]
    G = g_int.astype(np.float64) @ b_red
    half_g2 = 0.5 * np.sum(G * G, axis=1)
    # Violation iff max_G (dq . G - 0.5 |G|^2) > tol
    viol = 0
    for s in range(0, len(dq), 4096):
        blk = dq[s:s + 4096]
        margin = np.max(blk @ G.T - half_g2[None, :], axis=1)
        viol += int(np.count_nonzero(margin > 1e-10))
    return float(viol) / max(1, len(dq))


def test_vcoul_anisotropic_3d_lll_minibz_and_holohedry():
    """LLL-reduced true mini-BZ eliminates Voronoi violations, sphere protrusion, and anisotropic q0_average bias."""
    from vcoul.bulk_3d import Bulk3D
    from vcoul.geometry import CoulombGeometry
    from vcoul.minibz import (
        build_miniBZ_dq_cart,
        minibz_coulomb_moment,
        minibz_inscribed_sphere_r2,
        minibz_voronoi_batches,
    )

    # 1. 60-degree hexagonal cell (a=6, c=12 bohr) on anisotropic kgrid=(1, 4, 1)
    a_hex = np.array([[6.0, 0.0, 0.0], [3.0, 3.0 * math.sqrt(3.0), 0.0], [0.0, 0.0, 12.0]])
    b_hex = 2.0 * np.pi * np.linalg.inv(a_hex).T
    vol_hex = abs(float(np.linalg.det(a_hex)))

    # 2. 60-degree rhombohedral (fcc-like) cell on skewed high-aspect kgrid=(1, 1, 12) and (6, 6, 2)
    b_rhomb = np.array([
        [1.0, 0.0, 0.0],
        [0.5, math.sqrt(3.0) / 2.0, 0.0],
        [0.5, 1.0 / (2.0 * math.sqrt(3.0)), math.sqrt(2.0 / 3.0)],
    ])
    vol_rhomb = (2.0 * np.pi) ** 3 / abs(float(np.linalg.det(b_rhomb)))

    for bvec, vol, kgrid in [
        (b_hex, vol_hex, (1, 4, 1)),
        (b_rhomb, vol_rhomb, (6, 6, 2)),
        (b_rhomb, vol_rhomb, (1, 1, 12)),
    ]:
        b_mini = bvec / np.asarray(kgrid, dtype=np.float64)[:, None]
        batches = minibz_voronoi_batches(bvec, kgrid, nsamples=16384, method="sobol", qmc_reps=1, nmax=3)
        assert _voronoi_violation_fraction(batches[0], b_mini, nmax=6) == 0.0

        dq_body = build_miniBZ_dq_cart(kgrid, bvec, nmc=8192, seed=42)
        assert _voronoi_violation_fraction(dq_body, b_mini, nmax=6) == 0.0

        # Inscribed sphere matches minimum distance across reduced replicas and agrees with Bulk3D an=True vs an=False
        r2_ins = minibz_inscribed_sphere_r2(bvec, kgrid, is_2d=False)
        assert r2_ins > 0.0
        geom = CoulombGeometry(bvec=bvec, cell_volume=vol)
        vc_an, _ = Bulk3D().q0_average(geom, kgrid, epshead=1.0, nsamples=16384, qmc_reps=4, analytic_sphere=True)
        vc_mc, _ = Bulk3D().q0_average(geom, kgrid, epshead=1.0, nsamples=16384, qmc_reps=4, analytic_sphere=False)
        rel_diff = abs(float(np.real(vc_an)) - float(np.real(vc_mc))) / float(np.real(vc_an))
        assert rel_diff < 0.015, (kgrid, float(np.real(vc_an)), float(np.real(vc_mc)), rel_diff)

    # Skewed rhombohedral (1, 1, 12) Coulomb moment stays finite, symmetric, SPD
    Q = minibz_coulomb_moment(b_rhomb, (1, 1, 12), is_2d=False, ndirections=2048)
    np.testing.assert_allclose(Q, Q.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(Q))) > 0.0


def test_vcoul_bulk_3d_lr_analytic_sphere_and_slab_refusal():
    """bulk_3d_lr analytic sphere uses exact erf + small-u0 Taylor; slab/slab_lr refuses analytic_sphere=True."""
    from vcoul.minibz import (
        minibz_average,
        minibz_inscribed_sphere_r2,
        minibz_moment_tensor,
        minibz_transverse_head_avg,
        minibz_voronoi_batches,
    )

    a = 10.0
    bvec = np.eye(3) * (2.0 * np.pi / a)
    vol = a ** 3
    kgrid = (2, 2, 2)
    n_kpts = 8
    q0sph2 = minibz_inscribed_sphere_r2(bvec, kgrid, is_2d=False)
    batches = minibz_voronoi_batches(bvec, kgrid, nsamples=32768, method="sobol", qmc_reps=4, nmax=3)

    for alpha in (0.05, 0.10, 0.20, 1.0e4):
        v_an = minibz_average(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=True,
        )
        v_mc = minibz_average(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=False,
        )
        assert abs(v_an - v_mc) / max(abs(v_mc), 1e-12) < 0.02, (alpha, v_an, v_mc)

        m_an = minibz_moment_tensor(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=True,
        )
        m_mc = minibz_moment_tensor(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=False,
        )
        np.testing.assert_allclose(
            m_an, m_mc, rtol=0.02, atol=2e-3 * max(1.0, float(np.max(np.abs(m_an)))),
        )

        t_an = minibz_transverse_head_avg(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=True,
        )
        t_mc = minibz_transverse_head_avg(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=alpha, analytic_sphere=False,
        )
        # Exact identity: tr((I - qhat qhat^T) v(q)) == 2 * v(q)
        assert abs(float(np.trace(t_an)) - 2.0 * v_an) <= 1e-12 * max(1.0, abs(v_an))
        # Analytic sphere removes 1/q^2 angular variance -> matches MC trace to < 1% and cubic isotropy
        assert abs(float(np.trace(t_an)) - float(np.trace(t_mc))) / max(abs(float(np.trace(t_an))), 1e-12) < 0.01
        np.testing.assert_allclose(
            t_an, (2.0 / 3.0) * v_an * np.eye(3), rtol=1e-3, atol=1e-2 * max(1.0, abs(v_an)),
        )

    # Large-alpha limit matches bare bulk_3d to < 1e-8
    v_bare = minibz_average(
        np.zeros(3), batches, kind="bulk_3d", celvol=vol, n_kpts=n_kpts,
        q0sph2=q0sph2, analytic_sphere=True,
    )
    v_lr_inf = minibz_average(
        np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
        q0sph2=q0sph2, alpha=1.0e5, analytic_sphere=True,
    )
    assert abs(v_lr_inf - v_bare) / abs(v_bare) < 1e-8

    # Slab kernels must refuse analytic_sphere=True
    for bad_kind in ("slab", "slab_lr"):
        with pytest.raises(ValueError):
            minibz_average(
                np.zeros(3), batches, kind=bad_kind, celvol=vol, n_kpts=n_kpts,
                q0sph2=q0sph2, zc=5.0, alpha=0.1, analytic_sphere=True,
            )
    with pytest.raises(ValueError):
        minibz_average(
            np.zeros(3), batches, kind="bulk_3d_lr", celvol=vol, n_kpts=n_kpts,
            q0sph2=q0sph2, alpha=0.0, analytic_sphere=True,
        )


# ===========================================================================
# 3. services/symmetry_maps: orbit_syms, maps, density_symmetry_check
# ===========================================================================


def test_symmetry_maps_exact_translations_and_anisotropic_filter():
    """Perturbed nonsymmorphic crystal recovers exact rational tau and filters cleanly onto anisotropic FFT box."""
    import symmetry_maps as sm
    from centroid.charge_density import symmetrize_on_grid

    # Diamond Si conventional cubic cell with 4e-7 relaxation noise on atoms
    avec = np.eye(3) * 10.26
    atoms = np.array([
        [0.0, 0.0, 0.0],
        [0.25 + 4e-7, 0.25 - 3e-7, 0.25 + 2e-7],
        [0.0, 0.5, 0.5],
        [0.25 + 4e-7, 0.75 - 3e-7, 0.75 + 2e-7],
        [0.5, 0.0, 0.5],
        [0.75 + 4e-7, 0.25 - 3e-7, 0.75 + 2e-7],
        [0.5, 0.5, 0.0],
        [0.75 + 4e-7, 0.75 - 3e-7, 0.25 + 2e-7],
    ])
    types = np.full(8, 14, dtype=np.int32)
    R, Rinv, tau = sm.recover_atomic_space_group(avec, atoms, types, tol=1e-5)
    # Every recovered translation component must be an exact quarter-integer (0, 0.25, 0.5, 0.75)
    assert float(np.max(np.abs(tau * 4.0 - np.rint(tau * 4.0)))) < 1e-14

    # Anisotropic FFT grid (12, 12, 16) breaks x<->z / y<->z rotations: filter keeps exact closed subgroup
    R_k, Rinv_k, tau_k, kept = sm.filter_lattice_invariant_group((12, 12, 16), R, Rinv, tau)
    assert 1 < len(R_k) < len(R)
    assert int(np.count_nonzero(kept)) == len(R_k)

    # symmetrize_on_grid succeeds on anisotropic grid even when given full unfiltered R, tau
    rng = np.random.default_rng(7)
    field = rng.random((12, 12, 16))
    sym_f = symmetrize_on_grid(field, R, tau)
    assert sym_f.shape == field.shape and np.all(np.isfinite(sym_f))
    # Symmorphic anisotropic filter: swaps (0<->2) on (6, 6, 8) filtered out cleanly
    swap_xz = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.int64)
    sym_f2 = symmetrize_on_grid(rng.random((6, 6, 8)), np.stack([np.eye(3, dtype=np.int64), swap_xz]))
    assert sym_f2.shape == (6, 6, 8)


def test_symmetry_maps_orbit_lex_boundary_chatter_and_min_image_residual():
    """canonicalize_orbit has zero x=0/1 chatter; _min_image_residual is exact for colliding & boundary pairs."""
    import jax.numpy as jnp
    import symmetry_maps as sm
    from symmetry_maps.orbit_syms import _min_image_residual

    # Inversion group: r -> -r (mod 1)
    Rinv = jnp.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
    tau = jnp.zeros((2, 3), dtype=jnp.float64)
    pts = jnp.asarray([
        [1.0 - 1.0e-15, 0.3, 0.2],
        [1.0e-15, 0.3, 0.2],
        [0.0, 0.3, 0.2],
    ], dtype=jnp.float64)
    canon = np.asarray(sm.canonicalize_orbit(pts, Rinv, tau))
    # All three points lie within 1e-15 of (0, 0.3, 0.2) and must select the same orbit image (not flip to 0.7)
    np.testing.assert_allclose(canon[:, 1], 0.3, atol=1e-12)
    np.testing.assert_allclose(canon[:, 2], 0.2, atol=1e-12)

    # _min_image_residual: colliding points in the same 10^6 bucket (spacing 1/2097151 = 4.77e-7)
    # AND points straddling half-bucket boundary (k/10^6 + 0.5e-6)
    step = 1.0 / 2_097_151.0
    cent = np.array([
        [0.1000000, 0.2000000, 0.3000000],
        [0.1000000 + step, 0.2000000, 0.3000000],
        [0.50000049, 0.25, 0.75],
        [0.9999999, 0.0, 0.0],
    ], dtype=np.float64)
    images = np.array([
        [0.1000000 + step + 1e-14, 0.2000000, 0.3000000],   # collides in bucket with cent[0], matches cent[1]!
        [0.50000051, 0.25, 0.75],                           # across 0.5e-6 bucket boundary from cent[2]
        [0.00000005, 0.0, 0.0],                             # across periodic wrap 0/1 from cent[3]
        [0.8, 0.8, 0.8],                                    # far miss -> pass 3
    ], dtype=np.float64)
    got = _min_image_residual(images, cent)
    # Brute-force exact reference
    d = images[:, None, :] - cent[None, :, :]
    d -= np.rint(d)
    ref = np.sqrt((d * d).sum(axis=-1)).min(axis=1)
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-15)


def test_symmetry_maps_maps_wrap_and_density_symmetry_bucketing():
    """map_full_kpoints_to_irreducible handles all 3 wrap edge cases; _periodic_first_match_linf is bit-exact."""
    from symmetry_maps import map_full_kpoints_to_irreducible
    from symmetry_maps.density_symmetry_check import _periodic_first_match_linf

    eye = np.eye(3, dtype=np.int64)[None]
    # Case A: false positive (true periodic dist 5e-6 > tol=1e-6)
    _, _, m_a = map_full_kpoints_to_irreducible([[0.0, 0.0, 0.0]], eye, [[0.999995, 0.0, 0.0]], tol=1e-6)
    assert bool(m_a[0]) is False
    # Case B: cliff straddle (true dist 6e-7 < tol=1e-6)
    _, _, m_b = map_full_kpoints_to_irreducible([[0.9999905, 0.0, 0.0]], eye, [[0.9999899, 0.0, 0.0]], tol=1e-6)
    assert bool(m_b[0]) is True
    # Case C: larger tol=1e-4 across 0/1 boundary (true dist 5e-5 < 1e-4)
    _, _, m_c = map_full_kpoints_to_irreducible([[0.0, 0.0, 0.0]], eye, [[0.99995, 0.0, 0.0]], tol=1e-4)
    assert bool(m_c[0]) is True

    # _periodic_first_match_linf bit-exact parity vs brute force on adversarial wrap + duplicates + ties
    rng = np.random.default_rng(909)
    ref = np.vstack([
        rng.random((80, 3)),
        np.array([[0.0, 0.0, 0.0], [1.0 - 1e-8, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5 + 5e-8, 0.5, 0.5]]),
    ])
    queries = np.vstack([
        ref[:40] + rng.uniform(-2e-7, 2e-7, size=(40, 3)),
        np.array([
            [1.0 - 5e-8, 0.0, 0.0],
            [-5e-8, 0.0, 0.0],
            [0.5 + 2e-8, 0.5, 0.5],
            [0.333, 0.444, 0.555],
        ]),
    ])

    def _brute(r, q, tol):
        d = r[None, :, :] - q[:, None, :]
        d -= np.rint(d)
        hits = np.max(np.abs(d), axis=2) < tol
        out = np.full(len(q), -1, dtype=np.int64)
        any_h = np.any(hits, axis=1)
        out[any_h] = np.argmax(hits[any_h], axis=1)
        return out

    for tol in (0.0, 1e-7, 1e-6, 1e-4, 0.5, 0.6):
        got = _periodic_first_match_linf(ref, queries, tol)
        want = _brute(ref, queries, tol)
        np.testing.assert_array_equal(got, want)


# ===========================================================================
# 4. src/centroid: vacuum support, distributed random init, descent guard,
#    sketch_select TSQR+SVD, es_nufft Nyquist, D3 & QDiskSpill
# ===========================================================================


def test_centroid_vacuum_slab_support_zero_vacuum_centroids():
    """Zero centroids land in deep vacuum across support mask, kpp, distributed random, snap, and orbit restore."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from centroid.count_rule import (
        material_support_weight,
        phase_space_floor,
    )
    from centroid.kmeans_isdf import (
        _restore_orbit_pool,
        ensure_unique_centroids,
        kmeans_pp_init,
        prepare_kmeans_grid,
        weighted_kmeans_jax,
    )

    # 2D slab: 6x6x16 grid (slab in z in [6..9] = 25% of cell, 75% vacuum)
    nx, ny, nz = 6, 6, 16
    avec = np.diag([6.0, 6.0, 24.0])
    vol = float(np.linalg.det(avec))
    zz = np.arange(nz, dtype=np.float64)
    dist_z = np.minimum(np.abs(zz - 7.5), nz - np.abs(zz - 7.5))
    # Exponential decay into vacuum: core > 1e-2, deep vacuum < 1e-8 (>= 60% vacuum)
    rho_z = np.exp(-4.0 * np.maximum(0.0, dist_z - 1.0))
    rho_val = np.broadcast_to(rho_z[None, None, :], (nx, ny, nz)).copy()
    support, vac_frac = material_support_weight(rho_val, vol, n_val_electrons=8.0)
    assert vac_frac > 0.50
    assert np.all(support[:, :, dist_z >= 3.5] == 0.0)
    assert np.all(support[:, :, dist_z <= 1.0] == 1.0)

    # phase_space_floor with rho_occ is immune to uniform vacuum conduction bands in rho_left
    rho_left_flood = rho_val + 0.05  # uniform vacuum flood in L
    ps_occ = phase_space_floor(
        rho_left_flood, rho_left_flood, vol, left_bands=16.0, right_bands=64.0,
        n_atoms=2, residuals=[1e-4], rho_occ=rho_val, n_occ_spinor=8.0,
    )
    ps_raw = phase_space_floor(
        rho_left_flood, rho_left_flood, vol, left_bands=16.0, right_bands=64.0,
        n_atoms=2, residuals=[1e-4],
    )
    assert ps_occ.material_fraction < 0.5 < ps_raw.material_fraction

    # Masked pair weight has exact 0.0 in deep vacuum
    weight = np.sqrt(np.maximum(rho_left_flood * support, 0.0))
    vac_mask = support == 0.0

    # 1. kmeans_pp_init never selects a zero-weight vacuum point
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    pos = np.stack([ix.ravel() / nx, iy.ravel() / ny, iz.ravel() / nz], axis=1)
    cents_kpp = np.asarray(kmeans_pp_init(
        jnp.asarray(pos), jnp.asarray(weight.ravel()), jnp.asarray(avec @ avec.T),
        12, jax.random.PRNGKey(0),
    ))
    idx_kpp = np.round(cents_kpp * np.array([nx, ny, nz])).astype(int) % np.array([nx, ny, nz])
    assert not np.any(vac_mask[idx_kpp[:, 0], idx_kpp[:, 1], idx_kpp[:, 2]])

    # 2. ensure_unique_centroids(..., positive_only=True) replaces duplicates ONLY into active slab
    dup_cents = np.tile(np.array([[0.0, 0.0, 7.0 / nz]]), (10, 1))
    uniq = ensure_unique_centroids(dup_cents, (nx, ny, nz), rho=weight, positive_only=True)
    idx_u = np.round(uniq * np.array([nx, ny, nz])).astype(int) % np.array([nx, ny, nz])
    assert not np.any(vac_mask[idx_u[:, 0], idx_u[:, 1], idx_u[:, 2]])

    # 3. _restore_orbit_pool(..., positive_only=True) skips zero-weight vacuum special positions
    #    even when remainder < n_sym (z -> -z mirror has fixed planes z=0 in deep vacuum and z=8 in slab)
    R_z = np.array([np.eye(3, dtype=np.int32), np.diag([1, 1, -1]).astype(np.int32)])
    tau_z = np.zeros((2, 3), dtype=np.float64)
    # Make z=8 in vacuum for this test so z=0 and z=8 fixed planes are BOTH zero-weight vacuum,
    # while generic orbits z in {3, 13} have positive weight.
    w_sym = np.zeros((4, 4, 16), dtype=np.float64)
    w_sym[:, :, 3] = 1.0
    w_sym[:, :, 13] = 1.0
    seed_pts = np.array([[0, 0, 3], [0, 0, 13]], dtype=np.int64)
    # Remainder target - 2 = 1 < n_sym=2: previously picked zero-weight vacuum special plane z=0!
    restored = _restore_orbit_pool(seed_pts, (4, 4, 16), w_sym, R_z, tau_z, target=3, positive_only=True)
    assert np.all(w_sym[restored[:, 0], restored[:, 1], restored[:, 2]] > 0.0)

    # 4. Distributed orbit-aware init_method='random' on 2x2 mesh: zero full-grid allocation,
    #    100% unique canonicalized active reps, zero vacuum reps!
    devs = jax.devices()
    mesh_shape = (2, 2) if len(devs) >= 4 else (1, 1)
    mesh = Mesh(np.array(devs[: int(np.prod(mesh_shape))]).reshape(mesh_shape), ("x", "y"))
    # Mirror-symmetric slab weight (z -> -z mod 16 around z=0 so z in {0,1,15} is slab, z in {4..12} vacuum)
    w_slab_sym = np.zeros((nx, ny, nz), dtype=np.float64)
    for z_idx in (0, 1, 2, nz - 2, nz - 1):
        w_slab_sym[:, :, z_idx] = 1.0 + 0.1 * (z_idx == 0)
    prep = prepare_kmeans_grid(
        avec, w_slab_sym, mesh=mesh, mesh_axis=("x", "y"),
        init_method="random", R=R_z, Rinv=R_z, tau=tau_z, return_labels=False,
    )
    try:
        assert prep.positions is None and prep.rho_flat is None  # ZERO full-grid allocation!
        _, cent_r, _, _ = weighted_kmeans_jax(
            avec, w_slab_sym, N_c=8, max_steps=10, seed=3,
            mesh=mesh, mesh_axis=("x", "y"), init_method="random",
            R=R_z, Rinv=R_z, tau=tau_z, return_labels=False, prepared=prep,
        )
        c_np = np.asarray(cent_r)
        assert c_np.shape == (8, 3) and np.all(np.isfinite(c_np))
        c_idx = np.round(c_np * np.array([nx, ny, nz])).astype(int) % np.array([nx, ny, nz])
        assert np.all(w_slab_sym[c_idx[:, 0], c_idx[:, 1], c_idx[:, 2]] > 0.0)
    finally:
        prep.release()


def test_centroid_refine_descent_ops_in_descent_group_guard():
    """_ops_in_descent_group rejects spatial ops outside descent group while allowing pure identity / TRS."""
    from centroid.refine_descent import _ops_in_descent_group

    eye = np.eye(3, dtype=np.int64)[None]
    inv = -np.eye(3, dtype=np.int64)[None]
    g_triv = eye
    g_inv = np.concatenate([eye, inv], axis=0)
    z1 = np.zeros((1, 3), dtype=np.float64)
    z2 = np.zeros((2, 3), dtype=np.float64)

    assert _ops_in_descent_group(eye, z1, g_triv, z1) is True
    assert _ops_in_descent_group(g_inv, z2, g_triv, z1) is False
    assert _ops_in_descent_group(g_inv, z2, g_inv, z2) is True
    # Mismatched translation rejected
    t_bad = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    assert _ops_in_descent_group(g_inv, t_bad, g_inv, z2) is False


def test_centroid_sketch_select_tsqr_svd_fallback_and_nonfinite_gates():
    """Ill-conditioned sketch triggers 2-stage TSQR+SVD fallback with (1,1) vs (2,2) parity; NaN refuses loudly."""
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from centroid.candidates import refuse_unless_select_certified, unpicked_over_floor
    from centroid.sketch_select import sketch_block_select

    rng = np.random.default_rng(2901)
    n_rows = 32
    m_cand = 16
    # Construct severely ill-conditioned rank-deficient sketch (cond ~ 1e11) to trigger chol_ok == False -> TSQR+SVD
    u, _ = np.linalg.qr(rng.standard_normal((n_rows, 8)) + 1j * rng.standard_normal((n_rows, 8)))
    sv = np.array([1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-11, 0.0])
    v_mix = rng.standard_normal((8, m_cand)) + 1j * rng.standard_normal((8, m_cand))
    y_host = (u * sv[None, :]) @ v_mix
    gid = np.arange(m_cand, dtype=np.int32) // 2  # 8 groups of size 2

    devs = jax.devices()
    results = []
    for shape in ([(1, 1), (2, 2)] if len(devs) >= 4 else [(1, 1)]):
        mesh = Mesh(np.array(devs[: int(np.prod(shape))]).reshape(shape), ("x", "y"))
        sh = NamedSharding(mesh, P(None, None, ("y", "x")))
        Y_d = jax.device_put(y_host[None], sh)
        piv, rank, d_fin, d_tk, tr, psd, _, d0max = sketch_block_select(
            Y_d, mesh, group_id=gid, n_groups=8, point_budget=10,
            n_slots=4, gamma=0.5, tol_rel=1e-14,
        )
        assert np.all(np.isfinite(d_fin)) and np.all(np.isfinite(d_tk)) and np.all(np.isfinite(tr))
        assert rank >= 1 and len(piv) == 10
        results.append((piv, rank, d_fin, d_tk))

    if len(results) == 2:
        np.testing.assert_array_equal(results[0][0], results[1][0])
        assert results[0][1] == results[1][1]
        np.testing.assert_allclose(results[0][2], results[1][2], rtol=1e-10, atol=1e-12)

    # NaN in Y must trigger GATE sketch_select_nonfinite
    mesh1 = Mesh(np.array(devs[:1]).reshape((1, 1)), ("x", "y"))
    y_nan = y_host.copy()
    y_nan[0, 0] = np.nan
    Y_nan_d = jax.device_put(y_nan[None], NamedSharding(mesh1, P(None, None, ("y", "x"))))
    with pytest.raises(RuntimeError, match="GATE sketch_select_nonfinite"):
        sketch_block_select(Y_nan_d, mesh1, group_id=gid, n_groups=8, point_budget=6, n_slots=2, gamma=0.5)

    # candidates.py NaN certification refusal
    with pytest.raises(RuntimeError, match="non-finite"):
        refuse_unless_select_certified(
            np.arange(4, dtype=np.int32), rank=4, n_keep=4, M=8,
            psd_info=(float("nan"), 0, 0), d0max=1.0,
        )
    with pytest.raises(RuntimeError, match="non-finite"):
        unpicked_over_floor(np.array([0.0, np.nan]), d0max=1.0, tol_rel=1e-6)


def test_centroid_es_nufft_nyquist_and_padded_dc_scatter():
    """es_nufft.prepare_box splits even-box Nyquist mode cleanly; prepare_sparse never overwrites live G=(0,0,0)."""
    import jax.numpy as jnp
    from centroid import es_nufft as en

    # 1. Even-box (8, 8, 8) with nonzero Nyquist mode f_box[:, 4, :, :]
    rng = np.random.default_rng(2902)
    box = (8, 8, 8)
    real_field = rng.standard_normal((2,) + box)
    f_box = np.fft.fftn(real_field, axes=(1, 2, 3)) / float(np.prod(box))
    # Verify Nyquist slice is genuinely nonzero
    assert float(np.max(np.abs(f_box[:, 4, :, :]))) > 1e-3

    # Exact grid evaluation points u = (i/8, j/8, k/8)
    g0, g1, g2 = np.meshgrid(np.arange(8) / 8.0, np.arange(8) / 8.0, np.arange(8) / 8.0, indexing="ij")
    grid_pts = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)
    off_pts = rng.random((20, 3))

    for mb in (None, (4, 4, 4)):
        u_grid = en.prepare_box(f_box, box, w=8, sigma=2.0, mode_bounds=mb)
        vals_grid = np.asarray(en.eval_nufft(u_grid, jnp.asarray(grid_pts), w=8, sigma=2.0)).reshape(2, *box)
        np.testing.assert_allclose(vals_grid, real_field, rtol=1e-12, atol=1e-12)
        # Real input stays real off-grid (symmetric Nyquist split -> cos(pi * B * u))
        vals_off = np.asarray(en.eval_nufft(u_grid, jnp.asarray(off_pts), w=8, sigma=2.0))
        assert float(np.max(np.abs(vals_off.imag))) < 1e-12

    # 2. prepare_sparse with padded (0, 0, 0) tail rows + nonzero live G=(0, 0, 0) DC component
    bounds = (2, 2, 2)
    g_live = np.array([[0, 0, 0], [1, 0, 0], [-1, 1, 0], [0, -1, 2]], dtype=np.int32)
    g_pad = np.vstack([g_live, np.zeros((5, 3), dtype=np.int32)])  # 5 padded (0,0,0) rows!
    c_live = rng.standard_normal((3, len(g_live))) + 1j * rng.standard_normal((3, len(g_live)))
    c_pad = np.pad(c_live, ((0, 0), (0, 5)))
    u_sp = en.prepare_sparse(c_pad, g_pad, bounds, w=8, sigma=2.0)
    got_sp = np.asarray(en.eval_nufft(u_sp, jnp.asarray(off_pts), w=8, sigma=2.0))
    ref_sp = c_live @ np.exp((2j * np.pi) * (g_live @ off_pts.T))
    np.testing.assert_allclose(got_sp, ref_sp, rtol=1e-12, atol=1e-12)


def test_centroid_d3_orbital_route_and_refine_face_disk_spill_duck_typing():
    """D3 orbital_route routes large n_pw to streamed NUFFT; refine_face spill helpers accept QDiskSpill-like spills."""
    from centroid import refine_face as rf, refine_stage as rs

    nk = 4
    miller = np.zeros((nk, rs.FACE_GRID_MIN_PW, 3), dtype=np.int32)
    miller[:, 0], miller[:, 1] = (20, -20, 62), (-20, 20, -62)
    live_big = np.ones((nk, rs.FACE_GRID_MIN_PW), dtype=bool)
    # Even on tiny 10 GB card where full u_grid doesn't fit, large n_pw uses streamed NUFFT (never direct!)
    orb, text = rs.orbital_route(live_big, miller, 272, 2, 4, 10e9)
    assert orb == rs.FACE_NUFFT and "streamed NUFFT grids" in text

    # Tiny sphere (< FACE_GRID_MIN_PW) still permits direct
    live_tiny = np.zeros_like(live_big)
    live_tiny[:, :128] = True
    orb_t, _ = rs.orbital_route(live_tiny, miller, 16, 1, 4, 80e9)
    assert orb_t == "direct"

    # QDiskSpill-compatible duck-typed spill cleanly released via _release_L_host_entry and _safe_delete_arr
    class _FakeDiskSpill:
        is_disk_spill = True
        shape = (1, 4, 4)
        dtype = np.dtype(np.complex128)
        nbytes_host = 256

        def __init__(self):
            self.closed = False

        def close(self, suppress_error=True, agree=False):
            self.closed = True

    sp1 = _FakeDiskSpill()
    rf._release_L_host_entry((sp1, True))
    assert sp1.closed is True

    sp2 = _FakeDiskSpill()
    rf._safe_delete_arr(sp2)
    assert sp2.closed is True

    sp3 = _FakeDiskSpill()
    assert rf._u_grid_spill_process_bytes({"u_grid_spill": sp3}) == 256.0
