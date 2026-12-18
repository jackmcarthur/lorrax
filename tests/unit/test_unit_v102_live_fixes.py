"""Unit regressions for v1.0.2 bugs caught during live Perlmutter verification:

1. `gw_config._apply_input_envelope`: `restart = "do_preprocessing"` on QSGW
   (including `screening = "bse_ladder"`) must auto-promote unnamed
   `sc_head_update` to `parallel_transport` (previously read non-existent
   `resolved.restart.do_preprocessing` and tripped `GATE w_bse_sc_head_requires_velocity`).
2. `sc_iteration.load_head_velocity_source` (`sc_head_update = interband_commutator`):
   when `parallel_transport` is absent, load square V_NL velocity from
   `onebody.h5:/dipole` / `dipole.h5` on 3D grids, or fail with a clear `GATE`
   instead of raw HDF5 `H5Fopen failed`.
3. `production_report.band_window_lines`: render `semicore` band slice from
   `meta.coarse_class.coarse_floor_ev` rather than using `(k, state)` pair
   count `n_coarse` as a band index (`[1:1582]` / `[1:36]`).
4. `ppm_pipeline`: do not emit `band_extrapolation_sc_tolerance` warnings on
   one-shot `G0W0` (`qp_solver = one_shot_dft`).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from common.units import RYD_TO_EV


def test_qsgw_bse_ladder_do_preprocessing_autoselects_parallel_transport(tmp_path):
    """Cold QSGW + bse_ladder + restart='do_preprocessing' must not trip w_bse_sc_head_requires_velocity."""
    from gw.gw_config import LorraxConfig

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'coulomb_truncation = "none"\n'
        "kgrid = [4, 4, 4]\n"
        "[gw]\n"
        'calculation = "qsgw"\n'
        'frequency_dependence = "tangential"\n'
        'screening = "bse_ladder"\n'
        'restart = "do_preprocessing"\n'
        "number_bands = 64\n"
        "nval = 8\n"
        "ncond = 12\n",
        encoding="utf-8",
    )
    notes: list[str] = []
    cfg = LorraxConfig.from_input_file(str(deck), print_fn=notes.append)
    assert cfg.do_preprocessing is True
    assert cfg.sc.head_update == "parallel_transport"
    assert any("do_preprocessing" in n for n in notes)


def test_qsgw_do_preprocessing_prefers_parallel_transport_over_existing_g0w0_dipole(tmp_path):
    """Even when a prior G0W0 dipole.h5 exists, do_preprocessing on QSGW selects parallel_transport."""
    from gw.gw_config import LorraxConfig

    (tmp_path / "dipole.h5").write_bytes(b"placeholder")
    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'coulomb_truncation = "none"\n'
        "kgrid = [4, 4, 4]\n"
        "[gw]\n"
        'calculation = "qsgw"\n'
        'frequency_dependence = "tangential"\n'
        'restart = "do_preprocessing"\n'
        "number_bands = 64\n"
        "nval = 8\n"
        "ncond = 12\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(deck), print_fn=lambda _s: None)
    assert cfg.sc.head_update == "parallel_transport"


def test_band_window_lines_semicore_uses_band_indices_not_k_state_pair_count():
    """BAND WINDOWS must show the semicore band range (e.g. [1:6]), never [1:nk*n_semi]."""
    from gw.band_partition import CoarseClass
    from gw.production_report import band_window_lines

    nk, nb = 163, 100
    # 10 deep bands below -30 eV, plus 1 k-point with band 11 below floor -> n_coarse = 1631 >> nb!
    e_ev = np.linspace(-5.0, 25.0, nb)[None, :].repeat(nk, axis=0)
    e_ev[:, :10] = np.linspace(-60.0, -35.0, 10)[None, :]
    e_ev[0, 10] = -31.0
    floor_ev = -30.0
    n_coarse = int(np.count_nonzero(e_ev < floor_ev))
    assert n_coarse == 1631

    wfn = SimpleNamespace(energies=(e_ev / RYD_TO_EV)[None, :, :])
    band_slices = SimpleNamespace(b0=0, b1=10, b2=18, b3=28, b4=100, b4_logical=100, b4_chi=100, b4_sigma=100)
    meta = SimpleNamespace(coarse_class=CoarseClass(floor_ev, n_coarse))
    cfg = SimpleNamespace(qp_solver=SimpleNamespace(value="one_shot_dft"), sc=SimpleNamespace(semicore="dft"))

    lines = band_window_lines(
        band_slices, ((0, 28), (0, 100)), wfn=wfn, meta=meta, material_class="metal", config=cfg,
        verbose=True,
    )
    semi_lines = [ln for ln in lines if ln.strip().startswith("semicore")]
    assert len(semi_lines) == 1
    assert "[1:11]" in semi_lines[0]
    assert "1631" in semi_lines[0]
    assert "[1:1631]" not in semi_lines[0]
    assert "-60" in semi_lines[0] and "-31" in semi_lines[0]
    # Non-verbose BAND WINDOWS omits semicore clutter.
    quiet_lines = band_window_lines(
        band_slices, ((0, 28), (0, 100)), wfn=wfn, meta=meta, material_class="metal", config=cfg,
        verbose=False,
    )
    assert not any(ln.strip().startswith("semicore") for ln in quiet_lines)

    # Insulator with 6 k-points and 6 semicore bands -> n_coarse = 36, must display [1:6] (not [1:36]).
    nk2, nb2 = 6, 86
    e2_ev = np.linspace(-5.0, 20.0, nb2)[None, :].repeat(nk2, axis=0)
    e2_ev[:, :6] = np.linspace(-55.0, -32.0, 6)[None, :]
    wfn2 = SimpleNamespace(energies=(e2_ev / RYD_TO_EV)[None, :, :])
    bs2 = SimpleNamespace(b0=0, b1=6, b2=20, b3=34, b4=86, b4_logical=86, b4_chi=86, b4_sigma=86)
    meta2 = SimpleNamespace(coarse_class=CoarseClass(-25.0, 36))
    lines2 = band_window_lines(
        bs2, ((0, 34), (0, 86)), wfn=wfn2, meta=meta2, material_class="insulator", config=cfg,
        verbose=True,
    )
    semi2 = [ln for ln in lines2 if ln.strip().startswith("semicore")][0]
    assert "[1:6]" in semi2
    assert "[1:36]" not in semi2
    assert "(36 k,b)" not in semi2  # exact rectangular band block across all k


def test_interband_commutator_missing_pt_raises_actionable_gate_not_hdf5_crash(tmp_path):
    """When parallel_transport.h5 is absent, interband_commutator gives a clean GATE (or uses square dipole)."""
    from gw.qsgw_head import load_interband_commutator_dipole_head

    wfn_2d = SimpleNamespace(kgrid=np.array([3, 3, 1]), bvec=np.eye(3), blat=1.0)
    meta = SimpleNamespace(b_id_0=0, b_id_4_user=20, b_id_4_chi_user=20)
    cfg = SimpleNamespace(paths=SimpleNamespace(onebody_file="", dipole_file="dipole.h5"))

    with pytest.raises(ValueError, match="GATE pt_collapsed_axis_artifact"):
        load_interband_commutator_dipole_head(str(tmp_path), mesh=None, wfn=wfn_2d, meta=meta, config=cfg)

    wfn_3d = SimpleNamespace(kgrid=np.array([4, 4, 4]), bvec=np.eye(3), blat=1.0)
    with pytest.raises(ValueError, match="GATE interband_commutator_artifact_missing"):
        load_interband_commutator_dipole_head(str(tmp_path), mesh=None, wfn=wfn_3d, meta=meta, config=cfg)


def test_band_extrapolation_sc_tolerance_warning_suppressed_for_one_shot_g0w0(caplog):
    """One-shot G0W0 must not emit band_extrapolation_sc_tolerance warnings."""
    import logging
    from gw.ppm_pipeline import _report_band_extrapolation

    nk, nb = 2, 4
    n_counts = (20, 40, 60)
    e_ev = np.array([[-1.0, 0.0, 1.5, 2.5], [-0.8, 0.1, 1.6, 2.6]], dtype=np.float64)

    class _FakeDiag:
        def __init__(self, arr):
            self._arr = arr
        def with_head(self, _h):
            return self
        def diagonal(self, *_a):
            return self._arr

    class _FakeCube:
        request = object()
        shape = (len(n_counts),)
        def diagonal(self, i):
            return _FakeDiag(np.full((nk, nb), (-1.0 + 0.5 / n_counts[i]) / RYD_TO_EV, dtype=np.complex128))

    sigma_omega = SimpleNamespace(
        sigma_c_kij=_FakeCube(),
        band_counts=n_counts,
        band_axis=1,
        static_coh_at_counts=None,
    )
    band_slices = SimpleNamespace(b0=0, b1=0, b2=2, b3=4, b4=60, b4_logical=60, b4_sigma=60)
    plan = SimpleNamespace(counts=n_counts, bracket_scheme="geometric")

    class _FakeFit:
        n_failed = 0
        sigma_extrap_ev = np.zeros((nk, nb), dtype=np.complex128)
        tail_ev = np.full((nk, nb), -0.05, dtype=np.complex128)
        beta = 2.5
        omega_ev = 15.0
        def weights(self):
            return np.ones((nk, nb), dtype=np.float64)

    for solver_val, expected_calls in (("one_shot_dft", 0), ("self_consistent", 1)):
        caplog.clear()
        cfg = SimpleNamespace(
            qp_solver=SimpleNamespace(value=solver_val),
            sc=SimpleNamespace(tol_ev=1e-4),
            sigma=SimpleNamespace(band_extrapolation_estimator="spectral_shell"),
        )
        with patch("gw.ppm_pipeline._extrapolation_reads", return_value=(e_ev, e_ev)), \
             patch("gw.ppm_pipeline._extrapolation_ladder", return_value=object()), \
             patch("gw.ppm_pipeline.fit_band_extrapolation_spectral", return_value=_FakeFit()), \
             patch("gw.ppm_pipeline.format_spectral_report", return_value="ok"), \
             patch("gw.ppm_pipeline.spectral_h5_payload", return_value={}), \
             patch("gw.ppm_pipeline.sc_tolerance_ruling", return_value=(True, "FAIL sc tol")) as mock_sc_tol, \
             caplog.at_level(logging.WARNING, logger="gw.ppm_pipeline"):
            _report_band_extrapolation(
                sigma_omega, None, e_state_ev=e_ev, plan=plan, config=cfg,
                band_slices=band_slices, wfn=None, mesh_xy=None, print_fn=lambda _s: None,
            )
            assert mock_sc_tol.call_count == expected_calls
            has_warn = any("SC convergence tolerance" in r.getMessage() for r in caplog.records)
            assert has_warn is (expected_calls == 1)


def test_eqp_on_full_bz_honors_bgw_band_offset_above_one(tmp_path):
    """BGW eqp1.dat starting at band_index_min=13 (band_offset=12) must align to WFN bands 13.."""
    from file_io.restart_bundle import _eqp_on_full_bz

    nk, nb_wfn = 2, 20
    band_offset = 12  # bands 13..18 (6 bands)
    nb_file = 6
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    e_dft_wfn = np.linspace(-60.0, 10.0, nb_wfn)[None, :].repeat(nk, axis=0)
    e_dft_wfn[1] += 0.25

    lines = []
    for ik in range(nk):
        lines.append(f"{kpts[ik, 0]:13.9f}{kpts[ik, 1]:13.9f}{kpts[ik, 2]:13.9f}{nb_file:8d}")
        for b in range(nb_file):
            b1 = band_offset + b + 1
            ed = e_dft_wfn[ik, band_offset + b]
            eq = ed + (0.4 if b >= 3 else -0.3)
            lines.append(f"{1:8d}{b1:8d}{ed:15.9f}{eq:15.9f}")
    eqp_path = tmp_path / "eqp1_bgw.dat"
    eqp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sym = SimpleNamespace(
        unfolded_kpts=kpts,
        nk_red=nk,
        irr_idx_k=np.array([0, 1], dtype=np.int64),
    )
    e_qp, out_offset = _eqp_on_full_bz(
        sym, str(eqp_path), e_dft_wfn, band_base=0, return_band_offset=True,
    )
    assert out_offset == band_offset
    assert e_qp.shape == (nk, nb_file)
    # Matching WFN bands [12..18) shifts cleanly without tripping GATE eqp_dft_energy_match
    expected_shifts = np.broadcast_to(np.array([-0.3, -0.3, -0.3, 0.4, 0.4, 0.4])[None, :], (nk, nb_file))
    np.testing.assert_allclose(e_qp - e_dft_wfn[:, band_offset : band_offset + nb_file],
                               expected_shifts, atol=1e-6)


def test_project_block_scale_left_maps_q0_to_exact_gamma_bare_coulomb():
    """project_block(..., scale_left=v_gamma/v_q0) zeroes v_gamma==0 modes and preserves Hermiticity."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.epsmat_export import project_block

    devs = jax.devices()
    mesh = Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    n_valid = 6
    n_mu = 4
    rng = np.random.default_rng(7)
    # Construct Hermitian passive chi on G=1..5 (mode 0 = head, mode 2 = 2D even G_z with v_gamma=0)
    A = rng.standard_normal((n_valid, n_valid)) + 1j * rng.standard_normal((n_valid, n_valid))
    chi = -0.1 * (A @ A.conj().T)
    v_q0 = np.array([300.0, 1.15, 2.5e-3, 0.5, 0.25, 0.12], dtype=np.float64)
    v_gamma = np.array([0.0, 1.17, 0.0, 0.5, 0.25, 0.12], dtype=np.float64)
    epsinv = np.eye(n_valid, dtype=np.complex128) + v_q0[:, None] * chi
    T = epsinv.T  # BGW file orientation T[a, b] = epsinv(b, a)
    blk = np.zeros((1, 1, 1, n_valid, n_valid, 2), dtype=np.float64)
    blk[0, 0, 0, :, :, 0] = T.real
    blk[0, 0, 0, :, :, 1] = T.imag
    Z = (rng.standard_normal((1, n_mu, n_valid)) + 1j * rng.standard_normal((1, n_mu, n_valid)))

    pos = (v_gamma > 0.0) & (v_q0 > 0.0)
    v_eps = np.where(pos, v_gamma, 0.0)
    scale_left = np.zeros_like(v_gamma)
    scale_left[pos] = v_gamma[pos] / v_q0[pos]

    bsh = NamedSharding(mesh, P(None, None, None, "x", "y", None))
    fsh = NamedSharding(mesh, P(None, "x", "y"))
    Wc = np.asarray(jax.device_get(project_block(
        jax.device_put(blk, bsh), jax.device_put(Z, fsh), v_eps,
        mesh=mesh, n_valid=n_valid, drop_head=True, scale_left=scale_left,
    )))[0]
    # Exact analytical target: Z^H (diag(v_gamma) chi diag(v_gamma)) Z
    expected = Z[0].conj() @ (v_gamma[:, None] * chi * v_gamma[None, :]) @ Z[0].T
    np.testing.assert_allclose(Wc, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(Wc, Wc.conj().T, atol=1e-12)


def test_persist_w0_hl_ppm_is_static_head_only():
    """G-space HL-PPM must only request omega=0 head in persist_w0_and_head (never 200+0j)."""
    import inspect
    from gw.gw_output import _persist_w0_and_head_body

    src = inspect.getsource(_persist_w0_and_head_body)
    assert 'if static_head_only or ppm_model == "hl":' in src
    assert "config.ppm.omega_p), 0.0" not in src


def test_eps0mat_gamma_real_symmetrization_guard_present_and_passive():
    """Verify epsmat_export averages ±q0 at Gamma for real-symmetric V(0) to keep H_BSE Hermitian."""
    import inspect
    from gw.epsmat_export import _run_epsmat_projection

    src = inspect.getsource(_run_epsmat_projection)
    assert "if v_im_rel < 1.0e-6:" in src
    assert "Wc = jnp.real(hermitian(Wc)).astype(Wc.dtype)" in src
    assert "ev[0] < -1.0 - lower_tol" in src
    # Mathematical passivity check: averaging W_c(+q0) and W_c(+q0)^* keeps -V <= W_c <= 0
    rng = np.random.default_rng(11)
    n = 8
    R = rng.standard_normal((n, n))
    V = R @ R.T + 0.5 * np.eye(n)
    ev_v, U_v = np.linalg.eigh(V)
    B = U_v @ np.diag(ev_v ** -0.5) @ U_v.T
    # Complex Hermitian passive K in [-0.9, -0.05] (mimicking non-centrosymmetric +q0)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    K_q0 = Q @ np.diag(np.linspace(-0.9, -0.05, n)) @ Q.conj().T
    Wc_q0 = (U_v @ np.diag(ev_v ** 0.5) @ U_v.T) @ K_q0 @ (U_v @ np.diag(ev_v ** 0.5) @ U_v.T)
    assert np.max(np.abs(Wc_q0.imag)) > 1e-2
    Wc_sym = np.real(0.5 * (Wc_q0 + Wc_q0.conj().T))
    K_sym = B @ Wc_sym @ B
    ev_sym = np.linalg.eigvalsh(K_sym)
    assert ev_sym[0] >= -0.9 - 1e-12 and ev_sym[-1] <= -0.05 + 1e-12
    np.testing.assert_allclose(Wc_sym, Wc_sym.T, atol=1e-14)
