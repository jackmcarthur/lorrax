"""Unit tests for ``gw.head_fit``, elementwise body-MPA removal, and ``ComputeMode.CD``."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest


def _eval_poles(z: np.ndarray, omega: np.ndarray, residues: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.complex128)
    omega = np.asarray(omega, dtype=np.complex128)
    residues = np.asarray(residues, dtype=np.complex128)
    return np.sum(2.0 * omega * residues / (z[..., None] ** 2 - omega ** 2), axis=-1)


# ---------------------------------------------------------------------------
# 1. gw.head_fit: startup hygiene, grids, pure-NumPy host fit, static+M_-1 pin
# ---------------------------------------------------------------------------


def test_head_fit_imports_zero_jax_in_fresh_subprocess():
    """Importing gw.head_fit must remain pure NumPy/stdlib (0 JAX imports)."""
    code = (
        "import sys, gw.head_fit as hf; "
        "assert 'jax' not in sys.modules, 'jax was imported by gw.head_fit'; "
        "z = hf.double_parallel_grid(4, 2.0, energy_unit='Ry'); "
        "assert z.shape == (8,) and z.dtype == hf.np.complex128"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_double_parallel_grid_insulator_metal_and_gates():
    from gw.head_fit import double_parallel_grid, metal_origin_shift

    z_ins = double_parallel_grid(8, 4.0, material_class="insulator", alpha=1, energy_unit="Ry")
    assert z_ins.shape == (16,) and z_ins.dtype == np.complex128
    assert z_ins[0] == 0.0 + 0.0j
    assert np.allclose(z_ins[1:8].imag, 0.2)
    assert np.allclose(z_ins[8:].imag, 2.0)

    shift = metal_origin_shift(None, "Ry")
    assert shift == pytest.approx(2.0e-5)
    z_met = double_parallel_grid(8, 4.0, material_class="metal", alpha=2, energy_unit="Ry")
    assert z_met[0] == pytest.approx(1j * shift)
    assert np.allclose(z_met[1:8].imag, 0.2)
    assert np.allclose(z_met[8:].imag, 2.0)

    z_leon = double_parallel_grid(10, 4.0, schedule="leon", energy_unit="Ry")
    assert z_leon.shape == (20,) and z_leon[0] == 0.0j

    with pytest.raises(ValueError, match="GATE n_p_positive"):
        double_parallel_grid(0, 4.0, energy_unit="Ry")
    with pytest.raises(ValueError, match="GATE material_class_known"):
        double_parallel_grid(4, 4.0, material_class="plasma", energy_unit="Ry")
    with pytest.raises(ValueError, match="GATE energy_unit_known"):
        double_parallel_grid(4, 4.0, energy_unit="eV")
    with pytest.raises(ValueError, match="GATE varpi_ordering"):
        double_parallel_grid(4, 4.0, varpi_near=2.0, varpi_far=1.0, energy_unit="Ry")
    with pytest.raises(ValueError, match="GATE origin_shift_metal_only"):
        double_parallel_grid(4, 4.0, material_class="insulator", origin_shift=1e-4, energy_unit="Ry")
    with pytest.raises(ValueError, match="GATE origin_shift_ordering"):
        double_parallel_grid(4, 4.0, material_class="metal", origin_shift=0.5, varpi_near=0.2, energy_unit="Ry")


@pytest.mark.parametrize("solve", ["loewner", "companion", "thiele"])
@pytest.mark.parametrize("n_poles", [1, 2, 4])
def test_fit_scalar_samples_host_exact_recovery_and_speed(solve, n_poles):
    from gw.head_fit import double_parallel_grid, fit_scalar_samples

    z = double_parallel_grid(n_poles, 4.0, energy_unit="Ry")
    poles = np.linspace(0.35, 3.1, n_poles) - 1j * np.linspace(0.02, 0.12, n_poles)
    residues = np.linspace(0.08, 0.45, n_poles) + 0.0j
    wc = _eval_poles(z, poles, residues)

    t0 = time.perf_counter()
    fitted = fit_scalar_samples(wc, z, n_poles, solve=solve)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    assert elapsed_ms < 200.0
    assert fitted["eig"] == "lapack"
    assert fitted["n_valid"] == n_poles
    assert fitted["max_abs_residual"] < 1e-11
    held = np.r_[0j, 1j * np.geomspace(0.01, 12.0, 16), np.linspace(0.1, 3.5, 24) + 0.1j]
    pred = _eval_poles(held, fitted["Omega_p"], fitted["B_p"])
    exact = _eval_poles(held, poles, residues)
    np.testing.assert_allclose(pred, exact, rtol=1e-10, atol=1e-11)


def test_fit_head_samples_pins_static_and_m1_quadrature_insulator_and_metal():
    from gw.head_correction import HeadSample, compute_complex_pole_head_sigma_diag
    from gw.head_fit import double_parallel_grid, fit_head_samples, head_moment_report
    from gw.qsgw_head import head_moment_m1, head_quadrature_rule

    # Insulator: 24-pt GL quadrature M_-1 + exact static W^c(0) + on-shell Sigma & dSigma/dw parity.
    poles = np.array([0.6, 1.5, 3.2])
    residues = np.array([0.07, 0.19, 0.31])
    z_fit = double_parallel_grid(4, 4.0, material_class="insulator", alpha=1, energy_unit="Ry")
    xi, _ = head_quadrature_rule()
    z_all = np.r_[z_fit, 1j * xi]
    samples = tuple(
        HeadSample(vc0=5.0, wcoul0=5.0 + _eval_poles(pt, poles, residues), source="unit", omega=pt)
        for pt in z_all
    )
    m1_quad = head_moment_m1(samples, z_all, metal=False)
    m1_exact = float(np.sum(residues / poles ** 2))
    np.testing.assert_allclose(m1_quad, m1_exact, rtol=1e-9)

    head = fit_head_samples(
        samples[:len(z_fit)], z_fit, 4,
        model="qsgw_schur_loewner", solve="loewner", moment_m1=m1_quad,
    )
    # Exact static W^c(0) pin & exact M_-1 pin.
    wc0_exact = _eval_poles(0.0j, poles, residues)
    wc0_fit = _eval_poles(0.0j, head["Omega_p"], head["B_p"])
    np.testing.assert_allclose(wc0_fit, wc0_exact, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.sum(head["B_p"] / head["Omega_p"] ** 2), m1_quad, rtol=1e-12)
    assert "scalar head M_1" in head_moment_report(head) and "quadrature" in head_moment_report(head)

    # Verify actual on-shell Sigma_head(E_nk) and slope dSigma/domega = -M_-1 / (Omega * N_k).
    vol, nk = 250.0, 8
    enk = np.array([[-0.15, 0.25]])
    occ = np.array([[1.0, 0.0]])
    step = 1e-5
    grid = np.array([
        enk[0, 0] - step, enk[0, 0], enk[0, 0] + step,
        enk[0, 1] - step, enk[0, 1], enk[0, 1] + step,
    ])
    sig = compute_complex_pole_head_sigma_diag(
        omega_grid_ry=grid, enk_ry=enk, efermi_ry=0.0, occupations=occ,
        poles_ry=head["Omega_p"], residues_ry=head["B_p"],
        cell_volume=vol, nk_tot=nk,
    )
    # On-shell Sigma_c(E_nk) = (0.5 - f_nk) * W^c(0) / (vol * nk) (note: minus sign convention in Sigma_head)
    slope_v = (sig[2, 0, 0] - sig[0, 0, 0]) / (2.0 * step)
    slope_c = (sig[5, 0, 1] - sig[3, 0, 1]) / (2.0 * step)
    np.testing.assert_allclose(abs(slope_v), m1_exact / (vol * nk), rtol=1e-6)
    np.testing.assert_allclose(abs(slope_c), m1_exact / (vol * nk), rtol=1e-6)

    # Metal: nonzero origin shift + low-energy Drude-like pole + held-out off-shell accuracy.
    poles_m = np.array([0.08 - 0.01j, 0.75 - 0.04j, 2.4 - 0.08j])
    res_m = np.array([0.04, 0.16, 0.28])
    z_met = double_parallel_grid(4, 4.0, material_class="metal", alpha=2, energy_unit="Ry")
    s_met = tuple(
        HeadSample(vc0=3.0, wcoul0=3.0 + _eval_poles(pt, poles_m, res_m), source="metal", omega=pt)
        for pt in z_met
    )
    head_m = fit_head_samples(
        s_met, z_met, 4, model="qsgw_schur_loewner", solve="loewner", moment_m1=None,
    )
    assert "not pinned" in head_moment_report(head_m)
    held_off = np.array([0.02 + 0.05j, 0.35 + 0.15j, 1.2 + 0.2j, 1.5j])
    np.testing.assert_allclose(
        _eval_poles(held_off, head_m["Omega_p"], head_m["B_p"]),
        _eval_poles(held_off, poles_m, res_m),
        rtol=1e-8, atol=1e-9,
    )


# ---------------------------------------------------------------------------
# 2. ComputeMode.CD first-class promotion, MPA refusal & deleted-module audit
# ---------------------------------------------------------------------------


def test_compute_mode_cd_enum_channels_and_screening_dispatch():
    from gw.gw_config import ComputeMode, MODE_SIGMA_CHANNELS, SigmaChannel, coerce_compute_mode
    from gw.screening import (
        compute_screening_model,
        driver_persists_w0,
        screening_requests_for,
    )

    assert not hasattr(ComputeMode, "MPA")
    assert ComputeMode.CD.value == "cd"
    assert ComputeMode.CD.needs_screening is True
    assert ComputeMode.CD.is_dynamic is True
    assert ComputeMode.CD.is_pole_route is False
    assert ComputeMode.TANGENTIAL.is_pole_route is True
    assert coerce_compute_mode("cd") is ComputeMode.CD
    assert coerce_compute_mode("CD") is ComputeMode.CD

    assert MODE_SIGMA_CHANNELS[ComputeMode.CD] == frozenset({SigmaChannel.X, SigmaChannel.C_OMEGA})
    dummy_cd_cfg = NS(
        screening=NS(source="compute", diagrams="w_rpa"),
        sigma=NS(
            cd_imaginary_nodes=96,
            cd_knot_step_ev=0.0625,
            cd_residue_reach_ev="auto",
            cd_knot_chunk=0,
            cd_band_tile=0,
            cd_chi0_rule_tolerance=1e-8,
            cd_chi0_rule_capacity=1088,
            cd_chi0_rules_file="",
            cd_chi0_band_windows="off",
            cd_chi0_remote_margin_ev=4.0,
            cd_own_energy_band_min=1,
            cd_checkpoint="off",
        ),
    )
    assert screening_requests_for(ComputeMode.CD, config=dummy_cd_cfg) == []
    assert driver_persists_w0(ComputeMode.CD, config=dummy_cd_cfg) is False
    cd_model = compute_screening_model(
        ComputeMode.CD, V_q=None, wfns=None, quad=None,
        e_ref=0.0, sym=None, centroid_indices=None,
        config=dummy_cd_cfg, meta=NS(), mesh_xy=None,
        run_dir="", label="test", material_class="insulator",
    )
    assert "cd_stream" in cd_model and cd_model["cd_stream"]["imaginary_nodes"] == 96
    assert compute_screening_model(
        ComputeMode.CD, V_q=None, wfns=None, quad=None,
        e_ref=0.0, sym=None, centroid_indices=None,
        config=dummy_cd_cfg, meta=NS(), mesh_xy=None,
        run_dir="", label="test", material_class="insulator",
        static_only=True,
    ) == {}

    with pytest.raises(ValueError, match="GATE compute_mode_mpa_removed") as exc:
        coerce_compute_mode("mpa")
    assert "tangential" in str(exc.value) and "cd" in str(exc.value)


def test_cd_ini_toml_config_and_mpa_retired_key_refusals(tmp_path):
    from common.memory_plan import build_gw_memory_plan
    from gw.gw_config import ComputeMode, LorraxConfig, read_lorrax_input
    from gw.production_report import method_rows, parameter_rows

    # INI compute_mode = cd parses cleanly into LorraxConfig.
    ini = tmp_path / "cd.in"
    ini.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = cd\n"
        "head_correction = off\n"
        "use_band_extrapolation = false\n"
        "nval = 2\n"
        "ncond = 2\n"
        "number_bands = 8\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.compute_mode is ComputeMode.CD
    assert cfg.sigma.frequency_integration == "contour_deformation"

    m_rows = dict(method_rows(cfg))
    assert m_rows["calculation"] == "G0W0 (contour-deformation)"
    assert "contour deformation" in m_rows["screening"]
    p_rows = {r.name: r.value for r in parameter_rows(cfg)}
    assert "contour deformation" in p_rows
    assert "Sigma quad eps" not in p_rows

    plan = build_gw_memory_plan(
        nk=8, nq_irr=4, nb_sigma=8, nb_chi=16, n_mu=64, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=32e9, compute_mode="cd",
    )
    assert plan.driver == "gw" and any("Sigma" in s.name for s in plan.stages)

    # TOML accepts both frequency_dependence = "cd" and "contour_deformation".
    for freq_spelling in ("cd", "contour_deformation"):
        toml_p = tmp_path / f"ok_{freq_spelling}.toml"
        toml_p.write_text(
            '[system]\ncoulomb_truncation = "none"\nkgrid = [2, 2, 2]\n'
            f'[gw]\ncalculation = "g0w0"\nfrequency_dependence = "{freq_spelling}"\n'
            'head_correction = "off"\nband_extrapolation = false\n'
            'number_bands = 8\nnval = 2\nncond = 2\n',
            encoding="utf-8",
        )
        t_cfg = LorraxConfig.from_input_file(str(toml_p), resolve_hardware=False, print_fn=lambda *_: None)
        assert t_cfg.compute_mode is ComputeMode.CD
        assert t_cfg.sigma.frequency_integration == "contour_deformation"

    # INI compute_mode = mpa refuses cleanly with tangential / cd guidance.
    ini_mpa = tmp_path / "bad_mpa.in"
    ini_mpa.write_text("[cohsex]\nsys_dim = 3\ncompute_mode = mpa\n", encoding="utf-8")
    with pytest.raises(ValueError, match="elementwise body MPA was removed"):
        read_lorrax_input(str(ini_mpa))

    # TOML frequency_dependence = "mpa" refuses with GATE mpa_removed.
    toml_mpa = tmp_path / "bad_mpa.toml"
    toml_mpa.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "mpa"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE mpa_removed"):
        read_lorrax_input(str(toml_mpa))

    # Retired body-MPA / bgw_q0shift / sigma_frequency_integration keys refuse cleanly.
    for key, val in (
        ("mpa_fit_reuse_file", "old.h5"),
        ("mpa_overwrite_completed_artifacts", "true"),
        ("mpa_pole_batch_size", "4"),
        ("bgw_metal_q0_treatment", "bgw_q0shift"),
        ("bgw_metal_q0_vector", "0 0 0.125"),
        ("sigma_frequency_integration", "contour_deformation"),
        ("linalg", "local"),
    ):
        bad = tmp_path / f"retired_{key}.in"
        bad.write_text(
            f"[cohsex]\nsys_dim = 3\ncompute_mode = tangential\n{key} = {val}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=key):
            read_lorrax_input(str(bad))


def test_deleted_body_mpa_modules_absent_and_shared_dynamic_sigma_kept():
    deleted = (
        "file_io.mpa_store",
        "gw.mpa.sampling",
        "gw.mpa.sample_plan",
        "gw.mpa.fit_driver",
        "gw.mpa.model",
        "gw.mpa.pade_fit",
        "gw.mpa.small_eig",
        "gw.mpa.tiling",
    )
    for mod in deleted:
        assert importlib.util.find_spec(mod) is None, f"deleted body-MPA module still exists: {mod}"

    kept = (
        "gw.head_fit",
        "gw.mpa.sigma",
        "gw.mpa.sigma_tangential",
        "gw.mpa.poles",
        "gw.mpa.sigma_pole_source",
        "gw.mpa.sigma_synthesis_tau",
        "gw.mpa.sector_sigma",
        "gw.mpa.sigma_windows",
    )
    for mod in kept:
        assert importlib.util.find_spec(mod) is not None, f"required module missing: {mod}"


def test_linalg_removal_force_env_lazy_context_and_cd_auto_route(monkeypatch, tmp_path):
    """Commit 8: linalg key refusal (INI/TOML/downfold), LORRAX_FORCE_DISTRIBUTED_LA=1,
    lazy distributed_context deduction, and CD routing without GATE cd_linalg_local."""
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la.plan import decide_route
    from gw.downfold_config import read_downfold_input
    from gw.gw_config import ComputeMode, LorraxConfig, read_lorrax_input
    from lxkit import legs, memory

    # 1. Retired linalg refusal across INI, TOML ([expert]/[gw]), and [downfold].
    ini_la = tmp_path / "ini_la.in"
    ini_la.write_text("[cohsex]\nsys_dim = 3\nlinalg = distributed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="linalg"):
        read_lorrax_input(str(ini_la))

    toml_la = tmp_path / "toml_la.toml"
    toml_la.write_text('[system]\ncoulomb_truncation = "none"\n[expert]\nlinalg = "auto"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="linalg"):
        read_lorrax_input(str(toml_la))

    df_la = tmp_path / "df_la.in"
    df_la.write_text("[downfold]\nbse_val_bands = 2\nbse_cond_bands = 2\nlinalg = local\n", encoding="utf-8")
    with pytest.raises(ValueError, match="linalg"):
        read_downfold_input(str(df_la))

    # 2. LORRAX_FORCE_DISTRIBUTED_LA=1 forces distributed route on tiny matrices.
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    d_default = decide_route(
        "eigh", nb=1, n=32, ranks=4, room=60 << 30,
        whole_mesh_available=True, platform="CUDA",
    )
    assert d_default.local_batch is True

    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    assert memory.force_distributed_la() is True
    d_forced = decide_route(
        "eigh", nb=1, n=32, ranks=4, room=60 << 30,
        whole_mesh_available=True, platform="CUDA",
    )
    assert d_forced.route == "distributed-face"
    assert d_forced.local_batch is False
    assert "LORRAX_FORCE_DISTRIBUTED_LA" in d_forced.reason

    # admit() also prefers distributed candidate over local candidate when forced (multi-device).
    import jax
    monkeypatch.setattr(jax, "device_count", lambda: 4)
    memory.set_budget(60e9, limit_bytes=75e9)
    chosen = memory.admit(
        "test_force_dist",
        [("local", memory.priced(1e6, "test local")),
         ("distributed", memory.priced(2e6, "test distributed"))],
        60e9,
    )
    assert chosen == "distributed"
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    assert memory.force_distributed_la() is False

    # 3. Lazy distributed_context deduction via note_distributed_context_open():
    #    deducts once without double-counting, stops contexts() charging it again,
    #    and is a no-op when first_withheld=True (enforced BFC arena).
    cuda_leg = legs.leg_for_platform("CUDA")
    monkeypatch.setattr(memory, "_leg", lambda: cuda_leg)
    monkeypatch.setattr(memory, "_in_use", lambda per_device=True: 0.0)
    monkeypatch.setattr(memory, "_bfc_contiguous_cap", lambda: None)

    memory.set_budget(66.0e9, limit_bytes=78.0e9, first_withheld=False)
    ctx_size = float(cuda_leg.distributed_context[0])
    assert ctx_size > 0.0
    assert memory.contexts().fixed == pytest.approx(ctx_size)
    room_before = memory.room(bucketed=False)
    deducted_1 = memory.note_distributed_context_open()
    deducted_2 = memory.note_distributed_context_open()
    assert deducted_1 == pytest.approx(ctx_size)
    assert deducted_2 == 0.0
    assert memory.contexts().fixed == 0.0
    assert room_before - memory.room(bucketed=False) == pytest.approx(ctx_size, abs=2.0)

    memory.set_budget(66.0e9, limit_bytes=78.0e9, first_withheld=True)
    assert memory.contexts().fixed == 0.0
    room_bfc = memory.room(bucketed=False)
    assert memory.note_distributed_context_open() == 0.0
    assert memory.room(bucketed=False) == room_bfc

    # 4. CD mode parses without GATE cd_linalg_local and does not require any linalg key.
    cd_deck = tmp_path / "cd_auto.in"
    cd_deck.write_text(
        "[cohsex]\nsys_dim = 3\ncompute_mode = cd\nhead_correction = off\n"
        "use_band_extrapolation = false\nnval = 2\nncond = 2\nnumber_bands = 8\n",
        encoding="utf-8",
    )
    cd_cfg = LorraxConfig.from_input_file(str(cd_deck), resolve_hardware=False, print_fn=lambda *_: None)
    assert cd_cfg.compute_mode is ComputeMode.CD
    assert not hasattr(cd_cfg, "linalg")
