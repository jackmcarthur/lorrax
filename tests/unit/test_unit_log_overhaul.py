"""Wave 16 log-format & driver audit tests (CPU, fast).

Covers:
1. Hyphenated & dotted ``GATE <id>`` parsing in ``report_blocks``,
   ``production_report._legacy_message``, and ``psp.get_dipole_mtxels``
   (including the live Frontier 6092108 ``GATE rocsolver-eigh-workspace:`` case).
2. Zero ``[stage ...]`` / ``[EXC]`` plumbing leaks into ``.out`` files on
   exception in default mode (while live rank stdout retains ``[EXC]`` for
   teardown/harness diagnostics).
3. Default vs verbose ``GWProductionReport.timings``: crisp physics stages
   without internal ``spole bank_setup`` / ``spole other`` / ``bank other`` /
   ``Sigma census`` clutter, exact wall accounting, exact peak attribution on
   depth-0 leaf stages, and ``<= 92``-column formatting.
4. Uniform ``<= 92``-column log formatting and smoke/import checks across all
   four drivers: ``gw``, ``bse``, ``htransform``, and ``dipole``.
"""

from __future__ import annotations

import types
from unittest.mock import patch

import numpy as np
import pytest

from common import report_blocks as blocks
from common import timing
from common.production_report import ProductionReport, _legacy_message


class JaxRuntimeError(RuntimeError):
    """Stand-in matching JAX's exception class name for Frontier 6092108."""


def test_hyphenated_and_dotted_gate_ids():
    # Live Frontier 6092108 regression: hyphenated GATE id must not truncate at '-'.
    err = JaxRuntimeError(
        "INVALID_ARGUMENT: GATE rocsolver-eigh-workspace: "
        "explicit result has 88946432 B, want 88944640"
    )
    msg = blocks.message_from_exception(err)
    assert msg.kind == "ERROR"
    assert msg.id == "rocsolver-eigh-workspace"
    assert msg.text == "explicit result has 88946432 B, want 88944640"
    rendered = blocks.message_lines(msg)
    assert rendered[0] == (
        "ERROR    explicit result has 88946432 B, want 88944640            "
        "[rocsolver-eigh-workspace]"
    )
    assert all(len(ln) <= blocks.WIDTH for ln in rendered)

    # Dotted, uppercase-hyphenated, and trailing-period forms.
    for raw, want_id, want_text in (
        ("GATE EM-VERTEX-VNL-SETUP: missing projector", "EM-VERTEX-VNL-SETUP", "missing projector"),
        ("GATE foo.bar-v2_1: bad shape; got: 4; want: 8; fix: resize", "foo.bar-v2_1", "bad shape"),
        ("Refused by GATE rocsolver-mapped.", "rocsolver-mapped", ""),
    ):
        m = blocks.message_from_exception(ValueError(raw))
        assert m.id == want_id
        if want_text:
            assert m.text == want_text

    # _legacy_message (warnings.warn / legacy_print path).
    wmsg, quiet = _legacy_message(
        "RuntimeWarning: GATE rocsolver-eigh-workspace: explicit result has 88946432 B"
    )
    assert not quiet and wmsg.id == "rocsolver-eigh-workspace"
    assert wmsg.text == "explicit result has 88946432 B"


def test_exception_in_stage_keeps_out_file_pure_and_streams_exc_to_stdout(tmp_path, capsys):
    from runtime.run_session import RunSession

    runtime = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / "gwjax.out"
    with pytest.raises(JaxRuntimeError):
        with RunSession(runtime, "gw", ProductionReport, str(out), stages=(),
                        driver="gw", purpose="GW quasiparticles"):
            with timing.manual_stage(2, 4, "Screening", name="gw_jax.screening"):
                raise JaxRuntimeError(
                    "INVALID_ARGUMENT: GATE rocsolver-eigh-workspace: "
                    "explicit result has 88946432 B, want 88944640"
                )
    out_lines = out.read_text().splitlines()
    # Permanent .out stays pure QE/BGW/VASP style: zero internal [stage ...] [EXC] lines.
    assert not any("[stage " in ln or "[EXC]" in ln for ln in out_lines)
    assert any(
        ln == "ERROR    explicit result has 88946432 B, want 88944640            [rocsolver-eigh-workspace]"
        for ln in out_lines
    )
    assert out_lines[-1].startswith("LORRAX gw ERROR ")
    assert all(len(ln) <= blocks.WIDTH for ln in out_lines if str(tmp_path) not in ln)
    # Live rank stdout still receives the [EXC] line for harness/teardown diagnostics.
    stdout_txt = capsys.readouterr().out
    assert "[stage " in stdout_txt and "[EXC] JaxRuntimeError:" in stdout_txt


def test_gw_timing_table_default_clean_physics_vs_verbose_breakdown(tmp_path):
    from gw.production_report import GWProductionReport, chi_rule_detail_row, chi_rules_header

    def rec(name, path, inclusive, peak_self=None):
        p_ranks = None if peak_self is None else [peak_self, peak_self * 0.9]
        return {
            "name": name, "path": path, "depth": len(path) - 1, "count": 1,
            "inclusive": float(inclusive), "exclusive": float(inclusive),
            "peak": peak_self, "peak_self": peak_self, "peak_ranks": p_ranks,
            "peak_self_ranks": p_ranks, "host": 4e9, "host_rise": 0,
            "host_ranks": [4e9, 3.5e9], "host_rise_ranks": None,
        }

    records = [
        rec("gw_jax.runtime_stack.mesh", ("gw_jax.runtime_stack.mesh",), 1.5, 1e9),
        rec("gw_jax.imports", ("gw_jax.imports",), 1.0, 1e9),
        rec("gw_jax.startup", ("gw_jax.startup",), 0.5, 1e9),
        rec("gw_jax.isdf", ("gw_jax.isdf",), 20.0, 2e9),
        rec("gw_jax.zeta_fit_chunked", ("gw_jax.isdf", "gw_jax.zeta_fit_chunked"), 14.0, 18e9),
        rec("gw_jax.V_q_compute", ("gw_jax.isdf", "gw_jax.V_q_compute"), 5.0, 10e9),
        rec("gw_jax.screening", ("gw_jax.screening",), 40.0, 3e9),
        rec("spole.bank_setup", ("gw_jax.screening", "spole.bank_setup"), 1.0, 4e9),
        rec("spole.bank", ("gw_jax.screening", "spole.bank"), 22.0, 6e9),
        rec("bank.dispatch.sample_dyson", ("gw_jax.screening", "spole.bank", "bank.dispatch.sample_dyson"), 19.0, 25e9),
        rec("spole.moments", ("gw_jax.screening", "spole.moments"), 4.0, 12e9),
        rec("spole.constructor", ("gw_jax.screening", "spole.constructor"), 8.0, 20e9),
        rec("spole.screening_finalize", ("gw_jax.screening", "spole.screening_finalize"), 3.0, 5e9),
        rec("gw_jax.static_head", ("gw_jax.screening", "gw_jax.static_head"), 1.0, 4e9),
        rec("gw_jax.sigma", ("gw_jax.sigma",), 30.0, 4e9),
        rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 2.0, 6e9),
        rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 1.0, 5e9),
        rec("sigma.rule_plan", ("gw_jax.sigma", "sigma.rule_plan"), 2.0, 4e9),
        rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 24.0, 35e9),
        rec("tau.synthesis_setup", ("gw_jax.sigma", "sigma.tau_sweep", "tau.synthesis_setup"), 3.0, 12e9),
        rec("sigma.census", ("gw_jax.sigma", "sigma.census"), 1.0, 4e9),
        rec("gw_jax.kin_ion_load", ("gw_jax.kin_ion_load",), 1.0, 2e9),
        rec("gw_jax.qp_eigh", ("gw_jax.qp_eigh",), 5.0, 6e9),
        rec("gw_jax.output", ("gw_jax.output",), 1.0, 2e9),
    ]
    runtime = types.SimpleNamespace(process_index=0, facts={})

    def render_timings(debug: bool, *, config=None, recs=records, wall=100.0) -> str:
        out = tmp_path / f"t_{int(debug)}_{id(config)}.out"
        rep = GWProductionReport(str(out), runtime=runtime, debug=debug, stdout=lambda *a: None)
        with patch("lxkit.memory.run", return_value={"budget": 60e9}):
            rep.timings(recs, wall=wall, config=config)
        rep.close()
        return out.read_text()

    default_txt, verbose_txt = render_timings(False), render_timings(True)

    # Default TIMING: crisp, physics-informed stages (wavefunction I/O before zeta,
    # separate Hartree & exchange, broken-out mode-distinct correlation, head-wing corrections).
    for expected in (
        "  setup ", "    runtime bring-up ", "    pre-main & imports ",
        "    input & deck setup ", "  ISDF basis and bare Coulomb ",
        "    wavefunction I/O ", "    fit ISDF basis zeta_q,mu(G) ",
        "    Coulomb matrix <zeta|V_q|zeta> ",
        "  Screening ", "    polarizability chi0(z) ",
        "    pole fit of W(q, omega) ", "    head-wing corrections ",
        "  Self-energy ", "    bare exchange Sigma_x ", "    Hartree potential V_H ",
        "    Sigma_c quadrature rules ", "    W(tau) pole synthesis setup ",
        "    Sigma_c full-freq integration ",
        "  QP eigensolve + output ", "  total run ",
        "35.00 GB in Sigma_c full-freq integration",
    ):
        assert expected in default_txt, f"missing {expected!r} in:\n{default_txt}"
    assert default_txt.index("wavefunction I/O") < default_txt.index("fit ISDF basis zeta_q,mu(G)")
    assert "Dyson / W" not in default_txt and "Hartree + exchange" not in default_txt
    # Uniform 92-col heading rule, host GB column, and blank-line group separation.
    default_lines = default_txt.splitlines()
    assert "-" * blocks.WIDTH in default_lines
    assert "host GB" in default_txt
    setup_idx = next(i for i, ln in enumerate(default_lines) if ln.startswith("  setup "))
    total_idx = next(i for i, ln in enumerate(default_lines) if ln.startswith("  total run "))
    assert "" in default_lines[setup_idx:total_idx]
    for plumbing in (
        "spole bank_setup", "spole other", "bank other", "spole constructor",
        "Sigma census", "Sigma rule plan", "other driver work",
    ):
        assert plumbing not in default_txt
    assert all(len(ln) <= blocks.WIDTH for ln in default_lines)

    # Mode-distinct timing labels: GN-PPM and COHSEX must differ clearly from full-frequency.
    ppm_cfg = types.SimpleNamespace(compute_mode=types.SimpleNamespace(value="gn_ppm"))
    ppm_recs = [
        rec("gw_jax.screening", ("gw_jax.screening",), 10.0, 8e9),
        rec("chi.exec", ("gw_jax.screening", "chi.exec"), 4.0, 7e9),
        rec("W.exec", ("gw_jax.screening", "W.exec"), 6.0, 8e9),
        rec("gw_jax.sigma", ("gw_jax.sigma",), 15.0, 9e9),
        rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 2.0, 4e9),
        rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 1.0, 3e9),
        rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 12.0, 9e9),
    ]
    ppm_txt = render_timings(False, config=ppm_cfg, recs=ppm_recs, wall=25.0)
    assert "polarizability chi0 (GN-PPM)" in ppm_txt
    assert "screened W (GN-PPM)" in ppm_txt
    assert "Sigma_c GN-PPM freq integration" in ppm_txt

    cohsex_cfg = types.SimpleNamespace(compute_mode=types.SimpleNamespace(value="cohsex"))
    cohsex_recs = [
        rec("gw_jax.screening", ("gw_jax.screening",), 10.0, 8e9),
        rec("chi.exec", ("gw_jax.screening", "chi.exec"), 4.0, 7e9),
        rec("W.exec", ("gw_jax.screening", "W.exec"), 6.0, 8e9),
        rec("gw_jax.sigma", ("gw_jax.sigma",), 8.0, 6e9),
        rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 2.0, 4e9),
        rec("sigma.cohsex", ("gw_jax.sigma", "sigma.cohsex"), 6.0, 6e9),
    ]
    cohsex_txt = render_timings(False, config=cohsex_cfg, recs=cohsex_recs, wall=18.0)
    assert "static polarizability chi0(0)" in cohsex_txt
    assert "static screened W(q, 0)" in cohsex_txt
    assert "static SX + COH (COHSEX)" in cohsex_txt

    # Lazy static W(0) solve nested under gw_jax.persist_w0 must not double-count Screening wall.
    p_recs = [
        rec("gw_jax.screening", ("gw_jax.screening",), 20.0, 10e9),
        rec("spole.bank", ("gw_jax.screening", "spole.bank"), 10.0, 10e9),
        rec("spole.constructor", ("gw_jax.screening", "spole.constructor"), 5.0, 8e9),
        rec("gw_jax.persist_w0", ("gw_jax.screening", "gw_jax.persist_w0"), 5.0, 6e9),
        rec("chi.exec", ("gw_jax.screening", "gw_jax.persist_w0", "chi.exec"), 2.0, 6e9),
        rec("W.exec", ("gw_jax.screening", "gw_jax.persist_w0", "W.exec"), 2.0, 6e9),
    ]
    p_txt = render_timings(False, recs=p_recs, wall=20.0)
    assert "  Screening                                 20.00    100.00%" in p_txt
    assert "static W(0) persist (BSE)" in p_txt

    # Verbose TIMING: retains full developer sub-timers.
    for detailed in ("spole bank_setup", "bank dispatch.sample_dyson", "bank other",
                     "spole constructor", "Sigma census", "runtime bring-up"):
        assert detailed in verbose_txt

    # chi0 rules table fits <= 92 cols even with Gauss-Legendre under stage indent (6 + 15).
    line_row = chi_rule_detail_row(
        {"kind": "line", "varpi_ry": 0.05, "freq_max_ry": 1.5, "points": 12,
         "nodes": 8, "sweeps": 1, "target": 1e-6}
    )
    assert 6 + 15 + len(chi_rules_header()) <= blocks.WIDTH
    assert 6 + 15 + len(line_row) <= blocks.WIDTH


def test_bse_htransform_dipole_smoke_and_width(tmp_path):
    """Smoke/import + <= 92-column format checks for bse, htransform, and dipole."""
    import importlib
    import runtime as rt_mod
    from bandstructure.production_report import HTransformProductionReport
    from bse.report_lines import bse_results_lines
    from common.preprocessing_output import PreprocessingProductionReport, dipole_result_rows

    rt_stub = types.SimpleNamespace(
        process_index=0, mesh=None,
        facts={"process_count": 1, "n_devices": 1, "n_local_devices": 1, "backend": "cpu"},
    )
    # Import lazily-initialized drivers directly (patching initialize_communicator_stack
    # around import would bind a mock into each module's global namespace permanently).
    htransform = importlib.import_module("bandstructure.htransform")
    bse_jax = importlib.import_module("bse.bse_jax")
    dipole_mod = importlib.import_module("psp.get_dipole_mtxels")

    # 1. BSE: settings_rows + results table stay <= 92 cols; schema defaults preserved.
    p = bse_jax._settings_parser()
    assert p.get_default("solver") == "davidson"
    assert p.get_default("davidson_precond") == "exact"
    assert p.get_default("tda") is True and p.get_default("bse") is True
    args = p.parse_args([])
    args.kernel_name, args.kernel_label = "singlet", "D + 2 V - W"
    bse_lines = (
        blocks.settings_lines(bse_jax.settings_rows(args, source=lambda *_: "default"))
        + bse_results_lines(
            np.linspace(1.5, 4.0, 25),
            gap=(2.2, 1, "QP"),
            dipoles=np.ones((25, 3), dtype=np.complex128),
            n_k=8,
            eigenvectors="eigenvectors.h5, 10 states with <0|r|S>",
            roots_file="eigenvalues_b1.dat .. _b3.dat",
            trim=True,
        )
    )
    assert all(len(ln) <= blocks.WIDTH for ln in bse_lines)

    # 2. htransform: report output stays <= 92 cols.
    ht_out = tmp_path / "ht.out"
    ht_rep = HTransformProductionReport(str(ht_out), runtime=rt_stub, debug=False, stdout=lambda *a: None)
    ht_rep.begin(input_file=str(tmp_path / "in"), output_file=str(tmp_path / "b.dat"),
                 energy_source="the WFN's eigenvalues")
    ht_rep.devices(mesh_role="basis axes X x Y")
    ht_rep.results(
        result={"band_start": 0, "nb_keep": 4, "nb_fit": 6,
                "energies_sorted": np.linspace(-0.2, 0.3, 12).reshape(3, 4)},
        enk_sigma_ry=np.linspace(-0.2, 0.4, 18).reshape(6, 3),
        n_val=2, energy_source="the WFN's eigenvalues", written="bandstructure.dat",
    )
    ht_rep.timings([], wall=2.0)
    ht_rep.finish(wall=2.0)
    assert all(len(ln) <= blocks.WIDTH for ln in ht_out.read_text().splitlines()
               if str(tmp_path) not in ln)
    assert callable(htransform.write_bands_to_file)

    # 3. dipole: hyphenated GATE id in _note_parallel_transport_dropped + <= 92-col report.
    d_args = types.SimpleNamespace(parallel_transport_gamma_only=False)
    dipole_mod._note_parallel_transport_dropped(
        d_args, "GATE pt-collapsed-axis-cut: density too large. Fix: shift origin."
    )
    assert d_args.parallel_transport_dropped == "pt-collapsed-axis-cut"
    dip_out = tmp_path / "dipole.out"
    dip_rep = PreprocessingProductionReport(str(dip_out), runtime=rt_stub, debug=False,
                                            stdout=lambda *a: None, driver="dipole",
                                            purpose="dipole and velocity preprocessing")
    dip_rep.begin(input_file=str(tmp_path / "in"))
    dip_rep.devices(mesh_role="band-matrix axes X x Y")
    dip_rep.settings((
        blocks.Setting("velocity", "p + i[V_NL, r]", "default",
                       "q = 0 Cartesian velocity i[H, r] stored in dipole.h5"),
        blocks.Setting("--vnl-mode", "analytic", "default", "analytic derivative of V_NL"),
    ))
    dip_rep.results(dipole_result_rows(
        out_name="dipole.h5", bands="1-20", nk=8,
        velocity="p + i[V_NL, r] = i[H, r]; analytic V_NL derivative",
        vnl="j-resolved, from QE <spinorbit>",
    ))
    dip_rep.timings([("q=0 velocity", 1.5, 4e9)], wall=2.0)
    dip_rep.finish(wall=2.0)
    assert all(len(ln) <= blocks.WIDTH for ln in dip_out.read_text().splitlines()
               if str(tmp_path) not in ln)


def test_universal_memory_plan_decimal_gb_and_oom_warnings():
    """All 8 driver MEMORY PLAN builders use decimal GB, honor 3 GiB threshold, and warn on OOM."""
    from common import memory_plan as mp

    rt = types.SimpleNamespace(facts={
        "backend": "gpu", "mesh_shape": (2, 2),
        "device_memory": {"budget": 31.47e9, "reservation": 35.0e9, "total": 42.4e9},
    })
    b, lim, tot, bk, mesh = mp.device_memory_limits(rt)
    assert (b, lim, tot, bk, mesh) == (31.47e9, 35.0e9, 42.4e9, "CUDA", (2, 2))
    assert mp._single_dist_bytes() >= (3 << 29) - 1

    plans = [
        mp.build_gw_memory_plan(
            nk=16, nq_irr=6, nb_sigma=40, nb_chi=200, n_mu=400, nspinor=2,
            mesh_shape=(2, 2), budget_bytes=31.47e9, limit_bytes=35.0e9,
            total_bytes=42.4e9, backend="GPU",
        ),
        mp.build_htransform_memory_plan(
            nk_coarse=16, nb_fit=24, nspinor=2, n_nodes=256, nk_target=49,
            fft_points=32 * 32 * 96, mesh_shape=(2, 2), budget_bytes=31.47e9,
            limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_bse_memory_plan(
            nk_bse=16, n_val=8, n_cond=8, n_mu=400, nspinor=2,
            mesh_shape=(2, 2), budget_bytes=31.47e9, limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_exciton_bands_memory_plan(
            nk_bse=16, nk_coarse=16, n_val=8, n_cond=8, n_mu=400, nspinor=2,
            n_q_path=49, vq_mode="interp", mesh_shape=(2, 2),
            budget_bytes=31.47e9, limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_kmeans_memory_plan(
            nk_tot=16, nb_window=100, nspinor=2, ngkmax=2000, fft_points=32 * 32 * 96,
            n_centroids=400, oversample=3.0, refine=True, mesh_shape=(2, 2),
            budget_bytes=31.47e9, limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_kin_ion_memory_plan(
            nk_irr=6, nb=40, nspinor=2, ngkmax=2000, fft_points=32 * 32 * 96,
            mesh_shape=(2, 2), budget_bytes=31.47e9, limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_dipole_memory_plan(
            nk_full=16, nk_irr=6, nb_head=100, nspinor=2, ngkmax=2000,
            with_finite_q=True, with_parallel_transport=True, mesh_shape=(2, 2),
            budget_bytes=31.47e9, limit_bytes=35.0e9, backend="GPU",
        ),
        mp.build_downfold_memory_plan(
            mu_large=4000, mu_small=600, nk_parent=6, nk_tot=16, nq_disk=6,
            nb_window=16, nb_parent=200, nspinor=2, mode="overlap",
            report_residual=False, mesh_shape=(2, 2),
            budget_bytes=31.47e9, limit_bytes=35.0e9, total_bytes=42.4e9, backend="GPU",
        ),
    ]
    for plan in plans:
        for verbose in (False, True):
            lines = mp.memory_plan_lines(plan, verbose=verbose)
            assert lines and all(len(ln) <= blocks.WIDTH for ln in lines), plan.driver
            assert all("GiB" not in ln for ln in lines), plan.driver

    # Trigger > limit OOM warning with min square P recommendation.
    huge_plan = mp.build_bse_memory_plan(
        nk_bse=64, n_val=16, n_cond=16, n_mu=12000, nspinor=2,
        mesh_shape=(1, 1), budget_bytes=30e9, limit_bytes=36e9, backend="GPU",
    )
    warn = mp.memory_plan_warning(huge_plan)
    assert warn is not None and warn.id == "estimated_memory_over_limit"
    assert huge_plan.min_square_p is not None and huge_plan.min_square_p >= 4
    assert f"P = {huge_plan.min_square_p}" in (warn.fix or "")


def test_bse_exb_kmeans_invariants_and_zero_banned_jargon():
    """Verify BSE, exciton_bands, kmeans helpers: <= 92 cols, zero banned jargon."""
    from bse import report_lines as bse_rl
    from centroid import production_output as km_po

    bse_args = types.SimpleNamespace(
        tda=False, rpa=False, bse=True, full_bse_solver="dense",
        full_bse_instability="refuse", kernel_name="spinor", kernel_label="D + V - W",
        davidson_precond="exact", davidson_tol_mev=0.01, davidson_margin=8,
        max_lanczos_iter=None, n_val=8, n_cond=8, n_eig=10,
        band_degeneracy="strict", degeneracy_tol_ry=7.35e-5,
        write_eigs=-1, haydock_iter=0, haydock_eta_ev=0.1,
        dipole=None, qp_rotations=None, eqp="eqp1.dat",
    )
    bse_lines = blocks.kv_lines(bse_rl.bse_method_rows(bse_args))
    bse_text = "\n".join(bse_lines)
    assert "Davidson" not in bse_text
    assert all(len(ln) <= blocks.WIDTH for ln in bse_lines)

    q_summary = bse_rl.qpath_label_string(["G", "M", "K", "G"], 49)
    assert q_summary == "G-M-K-G (49 Q-points)"
    exb_args = types.SimpleNamespace(
        full_bse=False, full_solver="davidson", full_instability="refuse",
        vq_mode="interp", refit_window="zeta", cert_grade="reference",
        davidson_precond="bare", davidson_tol_mev=0.01, solver="davidson",
        max_iter=None, w_coarse_grid=None, eqp="eqp1.dat",
        n_val=6, n_cond=6, n_eig=8, q_per_segment=16,
        band_degeneracy="strict", degeneracy_tol_ry=7.35e-5,
    )
    exb_lines = (
        blocks.kv_lines(bse_rl.exb_method_rows(exb_args, qpath_summary=q_summary))
        + blocks.parameters_lines(bse_rl.exb_parameter_rows(exb_args, source=lambda *_: "default"))
        + bse_rl.path_node_lines(np.zeros((49, 3)), [0, 16, 32, 48], ["G", "M", "K", "G"])
        + bse_rl.exciton_band_table(np.ones((49, 4)), np.zeros((49, 3)), [0, 16, 32, 48], ["G", "M", "K", "G"])
    )
    exb_text = "\n".join(exb_lines)
    assert "bare diagonal" in exb_text
    assert "--cert-grade" not in exb_text
    assert "nodes" not in exb_text.lower()
    assert "provenance" not in exb_text.lower()
    assert all(len(ln) <= blocks.WIDTH for ln in exb_lines)

    # kmeans compact parameters + count rule
    km_args = types.SimpleNamespace(
        n_centroids="auto", n_centroids_default=True, oversample=3.0,
        density_mode="scalar", seed=0, fit_window=None, input="gw.in",
        no_symmetries=False, weight_power=5.0 / 6.0, sketch_rows=0,
        sketch_block=0, sketch_gamma=0.7, tolerance=5, refine="coulomb", start="density",
        starts=0,
    )
    km_lines = blocks.parameters_lines(km_po.kmeans_parameter_rows(
        km_args, source=lambda *_: "default", n_centroids_resolved=269,
        windows=((0, 16), (0, 52)), refine_resolved="coulomb", start_resolved="density",
    ))
    km_txt = "\n".join(km_lines)
    assert "269 (auto)" in km_txt and "sketch_rows" not in km_txt
    assert all(len(ln) <= blocks.WIDTH for ln in km_lines)


def test_gw_modes_quadrature_and_sanity_warning_classification(tmp_path):
    """Verify GW ladder/SC/metal/bispinor reports, chi0 rule tracking, and sanity warnings."""
    from common.production_report import _legacy_message
    from gw import quadrature_log
    from gw.production_report import GWProductionReport, metal_results_lines

    # 1. Per-key chi0 rule tracking (GN-PPM probe rule after static rule).
    quadrature_log.reset()
    q_static = types.SimpleNamespace(x_min=0.05, x_max=50.0, node_count=8, max_error=1e-7,
                                     provenance="minimax CERTIFIED")
    quadrature_log.record_minimax("static", q_static, target=1e-6)
    assert len(quadrature_log.unshown_chi_rules()) == 1
    quadrature_log.mark_chi_shown([k for k, _ in quadrature_log.unshown_chi_rules()])
    assert quadrature_log.unshown_chi_rules() == []
    q_probe = types.SimpleNamespace(x_min=0.05, x_max=50.0, node_count=10, max_error=1e-7,
                                    provenance="minimax CERTIFIED")
    quadrature_log.record_minimax("imag", q_probe, target=1e-6, omega_ry=1.0)
    unshown = quadrature_log.unshown_chi_rules()
    assert len(unshown) == 1 and unshown[0][1]["kind"] == "imag"
    quadrature_log.reset()

    # 2. Metal RESULTS table renders cleanly within 92 cols without bogus gap.
    m_lines = metal_results_lines(
        [
            ("DFT (WFN.h5)", np.array([[-1.0, 0.05, 1.2], [-0.8, -0.05, 1.4]]), 0, None),
            ("G0W0", np.array([[-1.2, 0.02, 1.6], [-0.9, -0.08, 1.8]]), 0, None),
        ],
        ef_ev=5.42,
    )
    m_txt = "\n".join(m_lines)
    assert "metal" in m_txt and "E_F = 5.42000 eV" in m_txt
    assert all(len(ln) <= blocks.WIDTH for ln in m_lines)

    # 3. common.sanity failures map to structured IDs (never WARNING [unclassified]).
    for raw, expected_id in (
        ("*** LORRAX SANITY FAILURE: V_q contains 2 non-finite entries of 100 ***", "nonfinite_tensor"),
        ("*** LORRAX SANITY FAILURE: W_q is NOT Hermitian: max|W-W^H|=1.2e-2 ***", "hermiticity_violation"),
        ("*** LORRAX SANITY FAILURE: W_q violates q<->-q conjugate reciprocity: err=3e-2 ***", "q_reciprocity_violation"),
    ):
        msg, _ = _legacy_message(raw)
        assert msg.id == expected_id and msg.id != "unclassified"

    # 4. GW ladder & SC timings split cleanly without double-counting persist_w0.
    def rec(name, path, inc, peak):
        return {"name": name, "path": path, "inclusive": inc, "self": inc, "peak_self": peak}

    lad_cfg = types.SimpleNamespace(
        compute_mode=types.SimpleNamespace(value="tangential"),
        screening_diagrams=types.SimpleNamespace(value="w_bse"),
    )
    lad_recs = [
        rec("gw_jax.screening", ("gw_jax.screening",), 30.0, 12e9),
        rec("gw_jax.w_ladder", ("gw_jax.screening", "gw_jax.w_ladder"), 18.0, 12e9),
        rec("gw_jax.ladder_head_fit", ("gw_jax.screening", "gw_jax.ladder_head_fit"), 2.0, 4e9),
        rec("gw_jax.persist_ladder_w0", ("gw_jax.screening", "gw_jax.persist_ladder_w0"), 1.0, 3e9),
    ]
    out = tmp_path / "lad.out"
    rep = GWProductionReport(str(out), runtime=types.SimpleNamespace(process_index=0, facts={}),
                             debug=False, stdout=lambda *a: None)
    with patch("lxkit.memory.run", return_value={"budget": 60e9}):
        rep.timings(lad_recs, wall=30.0, config=lad_cfg)
    rep.close()
    lad_txt = out.read_text()
    assert "BSE ladder W(q, z) GMRES" in lad_txt
    assert "ladder head fit" in lad_txt
    assert "ladder W0_ladder persist" in lad_txt
    assert all(len(ln) <= blocks.WIDTH for ln in lad_txt.splitlines())


def test_pass2_manual_accoutrements_memory_and_subspace_contracts():
    """Verify Pass 2 upgrades: 3-15 line default MEMORY PLAN, accurate MPA/CD/head METHOD,
    BAND WINDOWS logical clipping + requested val, BSE bright-dark onset, and clean vocab."""
    from common import memory_plan as mp
    from common.preprocessing_output import kin_ion_result_rows
    from bse import report_lines as bse_rl
    from gw.production_report import band_window_lines, method_rows
    from gw import sc_report

    # 1. Every driver default MEMORY PLAN has 3..15 lines with per-stage peak table & <= 92 cols.
    plans = [
        mp.build_gw_memory_plan(nk=64, nq_irr=10, nb_sigma=32, nb_chi=200, n_mu=800,
                                nspinor=2, mesh_shape=(2, 2), budget_bytes=31.47e9,
                                limit_bytes=35.0e9, total_bytes=42.4e9),
        mp.build_htransform_memory_plan(nk_coarse=64, nb_fit=24, nspinor=2, n_nodes=200,
                                        nk_target=49, fft_points=64**3, mesh_shape=(2, 2),
                                        budget_bytes=31.47e9),
        mp.build_bse_memory_plan(nk_bse=64, n_val=8, n_cond=8, n_mu=800, nspinor=2,
                                 mesh_shape=(2, 2), budget_bytes=31.47e9),
        mp.build_exciton_bands_memory_plan(nk_bse=64, nk_coarse=64, n_val=6, n_cond=6, n_mu=800,
                                           nspinor=2, n_q_path=49, mesh_shape=(2, 2),
                                           budget_bytes=31.47e9),
        mp.build_kmeans_memory_plan(nk_tot=64, nb_window=200, nspinor=2, ngkmax=10000,
                                    fft_points=64**3, n_centroids=800, refine=True,
                                    mesh_shape=(2, 2), budget_bytes=31.47e9),
        mp.build_kin_ion_memory_plan(nk_irr=10, nb=100, nspinor=2, ngkmax=10000,
                                     fft_points=64**3, mesh_shape=(2, 2), budget_bytes=31.47e9),
        mp.build_dipole_memory_plan(nk_full=64, nk_irr=10, nb_head=200, nspinor=2, ngkmax=10000,
                                    with_parallel_transport=True, nb_pt=100,
                                    mesh_shape=(2, 2), budget_bytes=31.47e9),
        mp.build_downfold_memory_plan(mu_large=8000, mu_small=1200, nk_parent=10, nk_tot=64,
                                      nq_disk=10, nb_window=20, nb_parent=200, nspinor=2,
                                      mode="overlap", report_residual=True,
                                      mesh_shape=(2, 2), budget_bytes=31.47e9),
    ]
    for plan in plans:
        lines = mp.memory_plan_lines(plan, verbose=False)
        assert 3 <= len(lines) <= 15, f"{plan.driver}: {len(lines)} lines"
        txt = "\n".join(lines)
        assert "Est Peak" in txt and "% Budget" in txt and "Main Allocation" in txt
        assert "O(1)" not in txt and "O(sqrt(P))" not in txt
        assert all(len(ln) <= blocks.WIDTH for ln in lines)

    # Streamed scratch disk line appears when tangential bank streams to disk.
    gw_disk = mp.build_gw_memory_plan(
        nk=64, nq_irr=10, nb_sigma=32, nb_chi=200, n_mu=4000, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=31.47e9, streamed_bank_samples=24,
    )
    gw_disk_txt = "\n".join(mp.memory_plan_lines(gw_disk, verbose=False))
    assert "scratch disk" in gw_disk_txt and "streamed chi0/W bank" in gw_disk_txt

    # 2. METHOD is terse QE-style, accurately distinguishes CD/tangential, and drops CC/TT jargon.
    def _mk_cfg(mode_v, sys_dim=3, diagrams="w_rpa"):
        return types.SimpleNamespace(
            compute_mode=types.SimpleNamespace(
                value=mode_v,
                needs_screening=(mode_v != "x_only"),
                is_pole_route=(mode_v == "tangential"),
            ),
            qp_solver=types.SimpleNamespace(value="one_shot_dft"),
            screening=types.SimpleNamespace(diagrams=types.SimpleNamespace(value=diagrams), source="compute"),
            head=types.SimpleNamespace(
                correction=types.SimpleNamespace(value="full" if mode_v != "cd" else "off"),
                wcoul0_source="s_tensor", dense_file="", head_minibz_average=False,
                mc_average_vcoul_body=True, mc_average_placement="off",
                vhead=None, whead_0freq=None, whead_imfreq=None,
            ),
            sigma=types.SimpleNamespace(frequency_integration=("contour_deformation" if mode_v == "cd" else "pole_model")),
            ppm=types.SimpleNamespace(omega_p=1.0),
            sys_dim=sys_dim, bispinor=False, paths=types.SimpleNamespace(hubbard_input=None),
            write_restart_tensors=False,
        )

    tan_m = dict(method_rows(_mk_cfg("tangential")))
    assert tan_m["calculation"] == "G0W0 (tangential)"
    assert tan_m["QP Hamiltonian"] == "Hermitianized full-matrix H(QP)"
    assert "tangential" in tan_m["screening"]
    assert tan_m["system dim"] == "3D bulk (mini-BZ MC avg)"
    assert "q!=0 Coulomb" not in tan_m
    cd_m = dict(method_rows(_mk_cfg("cd")))
    assert cd_m["calculation"] == "G0W0 (contour-deformation)" and "tangential" not in cd_m["screening"]
    lad_m = dict(method_rows(_mk_cfg("tangential", sys_dim=2, diagrams="w_bse")))
    assert "BSE ladder dipole resolvent" in lad_m["q->0 head"]
    assert "DFT velocity mtx. els. (dipole.h5)" in lad_m["q->0 head"]
    assert lad_m["system dim"] == "2D slab (Coulomb truncated)"
    assert blocks.galerkin_overlap_text(0.0024) == "99.76% fidelity"
    assert blocks.galerkin_overlap_text(1e-5) == ">99.99% fidelity"

    # Four-current table uses plain physics labels, never CC/CT+TC/TT.
    from gw.production_report import lorentz_sector_lines
    lor_txt = "\n".join(lorentz_sector_lines(sigma_lorentz_diag_skn_ry=np.ones((3, 2, 4)) * 0.01))
    assert "charge" in lor_txt and "charge-current" in lor_txt and "transverse" in lor_txt
    assert "(CC)" not in lor_txt and "(TT)" not in lor_txt

    # 3. BAND WINDOWS clips padded zeta_ranges to b4_logical; trims occupied/requested val unless verbose.
    bs = types.SimpleNamespace(b0=0, b1=10, b2=20, b3=30, b4=104, b4_logical=100, b4_chi=104, b4_sigma=104)
    bw_txt = "\n".join(band_window_lines(bs, ((0, 30), (0, 104))))
    assert "[1:30] x [1:100]" in bw_txt and "[1:104]" not in bw_txt
    assert "occupied" not in bw_txt and "requested val" not in bw_txt and "incl. deep" not in bw_txt
    bw_verb = "\n".join(band_window_lines(bs, ((0, 30), (0, 104)), verbose=True))
    assert "requested val" in bw_verb and "[11:20]" in bw_verb and "incl. deep [1:10]" in bw_verb

    # 4. BSE bright-dark optical onset & exciton_bands bandwidth / nonanalytic Q->0.
    dip = np.ones((4, 3), dtype=np.complex128)
    dip[0] = 0.0
    bse_res = "\n".join(bse_rl.bse_results_lines(np.array([1.50, 1.55, 1.60, 1.70]), dipoles=dip, n_k=8))
    assert "optical onset" in bse_res and "bright-dark split +50.00 meV" in bse_res
    exb_res = "\n".join(bse_rl.exciton_band_results_lines(
        np.array([[1.5, 1.6], [1.8, 1.9]]), np.array([[0, 0, 0], [0.5, 0, 0]]),
        [0, 1], ["G", "M"], hermiticity="ok", certificate="not applicable", files="exb.dat",
        band_window="6v x 8c (widened from 6v x 6c for multiplet closure)",
    ))
    assert "S1 bandwidth" in exb_res and "refit check" not in exb_res and "widened from 6v x 6c" in exb_res

    # 5. SC convergence uses 'protected (QP) bands' + ||f|| meV + map velocity/scissor/gain; kin_ion uses 'IBZ k'.
    run = sc_report.SCRun()
    mf = run.map(1)
    mf.input = "DFT states"; mf.max_abs_ev = 0.01; mf.rms_ev = 0.004; mf.cutoff_ev = 0.005
    mf.n_bands = 16; mf.gap_ev = 2.5; mf.wall_s = 10.0; mf.matrix_residual_mev = 12.5
    mf.head_velocity_shares = "p 81.4%, V_NL 14.2%, Sigma 4.4%; link bound 1.18e-03"
    mf.tail_scissor_summary = "beta = +0.620 eV (alpha = 1.000, 16 bands, RMSE 18.4 meV)"
    mf.map_gain = 0.214
    mrows = dict(sc_report.map_result_rows(mf))
    assert "p 81.4%" in mrows["head velocity"] and "beta = +0.620 eV" in mrows["tail scissor"]
    assert "contracting" in mrows["map gain"]
    sc_txt = "\n".join(v for _, v in sc_report.convergence_lines(run))
    assert "protected (QP) bands" in sc_txt and "non-scissored" not in sc_txt and "||f|| meV" in sc_txt
    ki_txt = "\n".join(f"{k} {v}" for k, v in kin_ion_result_rows(
        out_name="kin_ion.h5", bands="1-20", nk_stored=10, nk_full=64, soc="j-resolved",
        degeneracy=None, hermiticity=1e-15, diag_span_ev=(-20.0, 5.0),
    ))
    assert "IBZ k" in ki_txt and "star-wedge" not in ki_txt and "Hermiticity" in ki_txt


def test_upfront_input_preflight_fail_fast_and_table(tmp_path):
    """Verify upfront INPUT FILES preflight catches missing/band-deficient inputs cleanly."""
    import h5py
    import pytest
    from common.input_preflight import (
        InputFileSpec,
        input_files_table_lines,
        validate_input_files,
    )

    # 1. Missing dipole.h5 fails fast with actionable GATE naming onebody/dipole generator.
    with pytest.raises(ValueError, match=r"GATE input_file_missing.*(?:lorrax onebody|psp\.get_dipole_mtxels)"):
        validate_input_files(
            [InputFileSpec("dipole matrix elements", str(tmp_path / "dipole.h5"), kind="dipole")],
            strict=True, collective=False,
        )

    # 2. Missing eqp1.dat fails fast naming GW generator.
    with pytest.raises(ValueError, match=r"GATE input_file_missing.*(?:lorrax gw|GWJAX)"):
        validate_input_files(
            [InputFileSpec("QP corrections", str(tmp_path / "eqp1.dat"), kind="eqp")],
            strict=True, collective=False,
        )

    # 3. Band-deficient dipole.h5, kin_ion.h5, and eqp1.dat refuse with GATE input_bands_insufficient.
    dip = tmp_path / "dipole.h5"
    with h5py.File(dip, "w") as fh:
        fh.attrs["format_version"] = 2
        fh.attrs["prov_nspinor"] = 2
        fh.create_dataset("band_energies", data=np.zeros((8, 12)))
        ds = fh.create_dataset("dipole_cart", shape=(3, 4, 12, 12), dtype=np.uint8)
        ds.attrs["k_storage"] = "ibz"
    with pytest.raises(ValueError, match=r"GATE input_bands_insufficient.*12 bands.*20"):
        validate_input_files(
            [InputFileSpec("dipole matrix elements", str(dip), kind="dipole",
                           min_bands=20, expected_nk=8, expected_nspinor=2)],
            strict=True, collective=False,
        )

    # 3b. Legacy v1 dipole.h5 (unstamped or format_version=1) refuses fast at preflight.
    dip_v1 = tmp_path / "dipole_v1.h5"
    with h5py.File(dip_v1, "w") as fh:
        fh.attrs["prov_nspinor"] = 2
        fh.create_dataset("band_energies", data=np.zeros((8, 12)))
        ds = fh.create_dataset("dipole_cart", shape=(3, 4, 12, 12), dtype=np.uint8)
        ds.attrs["k_storage"] = "ibz"
    with pytest.raises(ValueError, match=r"GATE dipole_format_version.*version 1.*want 2"):
        validate_input_files(
            [InputFileSpec("dipole matrix elements", str(dip_v1), kind="dipole",
                           min_bands=12, expected_nk=8, expected_nspinor=2)],
            strict=True, collective=False,
        )

    ki = tmp_path / "kin_ion.h5"
    with h5py.File(ki, "w") as fh:
        ds = fh.create_dataset("kin_ion", shape=(4, 10, 10), dtype=np.uint8)
        ds.attrs["nk"] = 8
        ds.attrs["nrk"] = 4
        ds.attrs["nb"] = 10
        ds.attrs["nspinor"] = 2
    with pytest.raises(ValueError, match=r"GATE input_bands_insufficient.*10 bands.*16"):
        validate_input_files(
            [InputFileSpec("mean-field H0", str(ki), kind="kin_ion",
                           min_bands=16, expected_nk=8, expected_nspinor=2)],
            strict=True, collective=False,
        )

    eqp = tmp_path / "eqp1.dat"
    eqp.write_text("  0.0 0.0 0.0 4\n  1 5 -1.0 -1.2\n  1 6 -0.5 -0.6\n  1 7 0.5 0.9\n  1 8 1.0 1.4\n")
    with pytest.raises(ValueError, match=r"GATE input_bands_insufficient.*band 8.*12"):
        validate_input_files(
            [InputFileSpec("QP corrections", str(eqp), kind="eqp", min_bands=12)],
            strict=True, collective=False,
        )

    # 4. Valid inputs return structured rows rendering <= 92 cols with zero truncation.
    deck = tmp_path / "bse.in"
    deck.write_text("[cohsex]\n")
    cent = tmp_path / "centroids.txt"
    cent.write_text("0.1 0.2 0.3\n" * 24)
    rows = validate_input_files([
        InputFileSpec("input deck", str(deck), kind="deck"),
        InputFileSpec("ISDF centroids", str(cent), kind="centroids"),
        InputFileSpec("dipole matrix elements", str(dip), kind="dipole",
                      min_bands=12, expected_nk=8, expected_nspinor=2),
        InputFileSpec("mean-field H0", str(ki), kind="kin_ion",
                      min_bands=10, expected_nk=8, expected_nspinor=2),
        InputFileSpec("QP corrections", str(eqp), kind="eqp", min_bands=8, expected_nk=8),
    ], strict=True, collective=False)
    assert len(rows) == 5
    tbl = input_files_table_lines(rows)
    assert tbl and all(len(ln) <= blocks.WIDTH for ln in tbl)
    assert any("24 sites" in ln for ln in tbl)
    assert any("bands [5:8]" in ln for ln in tbl)


def test_davidson_progress_bar_real_cpu_solve():
    """Real CPU Davidson solve emits framed progress bar <= 92 cols & preserves plan reuse."""
    import logging
    import jax.numpy as jnp
    from solvers.davidson import CONVERGED, LAST_RUN, davidson

    n = 48
    diag = jnp.linspace(0.5, 4.0, n, dtype=jnp.float64)
    rng = np.random.default_rng(7)
    off = 0.05 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    H = jnp.asarray(np.diag(np.asarray(diag)) + 0.5 * (off + off.conj().T), dtype=jnp.complex128)

    def apply_H(data, V):
        return V @ data["H"].T

    def precond(data, r, evals):
        denom = data["diag"][None, :] - evals[:, None]
        denom = jnp.where(jnp.abs(denom) < 1e-2, 1e-2, denom)
        return r / denom

    X0 = jnp.eye(3, n, dtype=jnp.complex128)
    payload = {"H": H, "diag": diag}

    records: list[str] = []

    class _Cap(logging.Handler):
        def emit(self, rec):
            records.append(rec.getMessage())

    plog = logging.getLogger("lorrax.progress")
    cap = _Cap()
    old_level = plog.level
    plog.setLevel(logging.INFO)
    plog.addHandler(cap)
    try:
        ev1, _ = davidson(
            apply_H, n_eig=3, precond_fn=precond, X0=X0, data=payload,
            max_iter=30, tol=1e-6, plan_key=("test_progress_cpu", n, 3),
            progress_title="Davidson iterative diagonalization",
            residual_scale=13605.693, residual_unit="meV",
        )
        conv1 = (LAST_RUN.get("status") == CONVERGED)
        # Second call reuses the cached DavidsonPlan with a swapped progress callback.
        ev2, _ = davidson(
            apply_H, n_eig=3, precond_fn=precond, X0=X0, data=payload,
            max_iter=30, tol=1e-6, plan_key=("test_progress_cpu", n, 3),
            progress_title="Davidson second pass",
            residual_scale=13605.693, residual_unit="meV",
        )
        conv2 = (LAST_RUN.get("status") == CONVERGED)
        # No-progress call stays identical numerically.
        ev3, _ = davidson(
            apply_H, n_eig=3, precond_fn=precond, X0=X0, data=payload,
            max_iter=30, tol=1e-6,
        )
    finally:
        plog.removeHandler(cap)
        plog.setLevel(old_level)

    assert conv1 and conv2
    assert np.allclose(np.asarray(ev1), np.asarray(ev3), atol=1e-10)
    assert np.allclose(np.asarray(ev2), np.asarray(ev3), atol=1e-10)
    assert any("Starting Davidson iterative diagonalization" in ln for ln in records)
    assert any("Completed Davidson iterative diagonalization" in ln for ln in records)
    assert any("Starting Davidson second pass" in ln for ln in records)
    assert any("eigenstates converged" in ln and "|" in ln and "%" in ln for ln in records)
    assert not any("res " in ln for ln in records)
    assert all(len(ln) <= blocks.WIDTH for ln in records), [ln for ln in records if len(ln) > blocks.WIDTH]


def test_bse_overhaul_method_six_states_and_shared_htransform_card(capsys):
    """Verify BSE METHOD, 6-state RESULTS trim, and shared BSE/exb H-transform card."""
    from bse import report_lines as bse_rl

    args = types.SimpleNamespace(
        tda=True, rpa=False, bse=True, full_bse_solver="davidson",
        full_bse_instability="refuse", kernel_name="spinor", kernel_label="D + V - W",
        davidson_precond="exact", davidson_tol_mev=0.01, davidson_margin=8,
        max_lanczos_iter=None, n_val=8, n_cond=8, n_eig=12,
        band_degeneracy="strict", degeneracy_tol_ry=7.35e-5, write_eigs=12,
        haydock_iter=0, haydock_eta_ev=0.1, lorentzian_broadening=False,
        dipole="dipole.h5", qp_rotations=None, eqp="eqp1.dat",
    )
    m = dict(bse_rl.bse_method_rows(args, kgrid_coarse=(8, 8, 1), kgrid_fine="16 16 1"))
    assert m["calculation"] == "BSE in the Tamm-Dancoff approximation"
    assert "kernel spinor" not in m["calculation"].lower()
    assert m["interpolation"] == "8x8x1 -> 16x16x1 via H-transform (Wu et al., 2025)"
    assert m["solver"] == "Davidson iterative diagonalization"
    assert m["band window"] == "8v x 8c"
    assert m["fine k-grid"] == "16x16x1 unshifted, shift (0.00, 0.00, 0.00)"
    assert m["eigenvalues"] == "12 (write 12 eigenvectors)"

    # RESULTS trim shows only first 6 states.
    res_lines = bse_rl.bse_results_lines(
        np.linspace(1.5, 2.5, 12), gap=(2.6, 1, "QP"),
        dipoles=np.ones((12, 3), dtype=np.complex128), n_k=64,
        roots_file="eigenvalues_b1.dat", trim=True,
    )
    res_txt = "\n".join(res_lines)
    assert "S006" in res_txt and "S007" not in res_txt
    assert "first 6 of 12 eigenstates" in res_txt
    assert all(len(ln) <= blocks.WIDTH for ln in res_lines)

    # Shared abbreviated H-transform card matches between BSE and exciton_bands.
    capsys.readouterr()
    bse_rl.emit_bse_htransform_card(
        coarse_grid=(8, 8, 1),
        coarse_shift=(0.0, 0.0, 0.0),
        fine_grid=(16, 16, 1),
        fine_shift=(0.0, 0.0, 0.0),
        rank_records=({"method": "kmeans_nodes", "nodes": 792, "centroids": 4512,
                       "retained_rank": 1584, "orbits": 66, "stacked_states": 2304,
                       "metric_eps": 2.4e-3, "zero_weight_nodes": 0},),
        quality_records=({"outer_shell_l2_fraction": 0.008, "outer_shell_max_over_r0": 0.002,
                          "row_isometry_max": 1.1e-14},),
        elapsed_s=6.4,
    )
    card_txt = capsys.readouterr().out
    emitted = [ln for ln in card_txt.splitlines() if ln]
    assert "Interpolated wavefunctions via H-transform (Wu et al., 2025)" in card_txt
    assert "coarse grid" in card_txt and "fine grid" in card_txt and "shift (0.00, 0.00, 0.00)" in card_txt
    assert "point selection" not in card_txt
    assert "NNLS + Loewdin -> rank 1584" in card_txt
    assert "99.76% fidelity" in card_txt and "WS decay (8x8x1)" in card_txt
    assert all(len(ln) <= blocks.WIDTH for ln in emitted), [ln for ln in emitted if len(ln) > blocks.WIDTH]


def test_kin_ion_dipole_upf_and_berry_curvature_formatting(capsys):
    """Verify compact kin_ion/dipole results, UPF SOC=True/False note, Berry curvature text,
    and emit_result=False suppression in manual_stage."""
    from common import timing
    from common.preprocessing_output import (
        dipole_result_rows, kin_ion_result_rows, parallel_transport_text,
    )
    from psp.pseudos import upf_input_note

    # UPF note: Z_val, SOC = True/False, NLCC = yes/no.
    fr_p = types.SimpleNamespace(
        pp_header=types.SimpleNamespace(z_valence=14.0),
        pp_nonlocal=types.SimpleNamespace(pp_beta=[types.SimpleNamespace(lll=1, jjj=1.5)]),
        pp_nlcc=[0.1],
    )
    sr_p = types.SimpleNamespace(
        pp_header=types.SimpleNamespace(z_valence=17.0),
        pp_nonlocal=types.SimpleNamespace(pp_beta=[types.SimpleNamespace(lll=1, jjj=None)]),
        pp_nlcc=None,
    )
    assert upf_input_note(fr_p) == "Z_val = 14, SOC = True, NLCC = yes"
    assert upf_input_note(sr_p) == "Z_val = 17, SOC = False, NLCC = no"

    # kin_ion_result_rows: no V_H row, clean IBZ k summary.
    ki = dict(kin_ion_result_rows(
        out_name="kin_ion.h5", bands="[1:194]", nk_stored=10, nk_full=64,
        soc="128 projectors (SOC enabled)", degeneracy=None, hermiticity=2.8e-15,
    ))
    assert "V_H" not in ki and "10 IBZ k" in ki["kin_ion.h5"]
    assert "j-resolved" not in ki["V_NL"] and "SOC enabled" in ki["V_NL"]

    # dipole_result_rows + parallel_transport_text: Berry curvature & [A_k, Sigma_k].
    pt_ok = parallel_transport_text(
        requested=True, written=True,
        lines=("Covariant DFT velocity: PASS; Fermi-surface diagonal)=3.1e-05; min_s=0.941",),
    )
    assert pt_ok == "parallel_transport.h5 (PASS, eps_link = 3.1e-05, min s = 0.941)"
    pt_plain = parallel_transport_text(requested=True, written=True)
    assert "[A_k, Sigma_k]" in pt_plain and "parallel gauge" not in pt_plain.lower()
    dip = dict(dipole_result_rows(
        out_name="dipole.h5", bands="[1:1260]", nk=64,
        velocity="p + i[V_NL, r]", vnl="128 projectors (SOC enabled)",
        parallel_transport=pt_ok,
    ))
    assert "Berry curvature" in dip and "parallel gauge" not in str(dip).lower()

    # manual_stage(..., emit_result=False) omits the redundant => line while recording timing.
    capsys.readouterr()
    with timing.manual_stage(1, 2, "Ionic potentials", name="t.pot", emit_result=False):
        pass
    out = capsys.readouterr().out
    assert "[1/2] Ionic potentials" in out
    assert "=>" not in out


def test_compact_preambles_bse_exb_htransform_and_qp_source(tmp_path):
    """Verify #1 compact preambles for bse, exciton_bands, and htransform + transparent QP source."""
    import inspect
    from bandstructure.production_report import (
        HTransformProductionReport,
        htransform_parameter_rows,
    )
    from bse import bse_jax, exciton_bands as exb, report_lines as bse_rl

    # 1. Transparent QP energy source in BSE & exciton_bands METHOD blocks.
    def _bse_args(**kw):
        base = dict(
            tda=True, rpa=False, bse=True, full_bse_solver="davidson",
            kernel_name="spinor", n_val=4, n_cond=4, n_eig=6,
            write_eigs=None, haydock_iter=0, haydock_eta_ev=0.1,
            dipole=None, qp_rotations=None, eqp=None, eqp_auto=False,
        )
        base.update(kw)
        return types.SimpleNamespace(**base)

    assert dict(bse_rl.bse_method_rows(_bse_args()))["QP energies"] == "DFT (unshifted)"
    assert dict(bse_rl.bse_method_rows(_bse_args(eqp_auto=True)))["QP energies"] == "DFT (unshifted)"
    assert dict(bse_rl.bse_method_rows(_bse_args(eqp="/run/eqp1.dat", eqp_auto=True)))["QP energies"] == (
        "eqp1.dat (auto)"
    )
    assert dict(bse_rl.bse_method_rows(_bse_args(eqp="/run/eqp1.dat", eqp_auto=False)))["QP energies"] == (
        "eqp1.dat"
    )
    assert dict(bse_rl.bse_method_rows(_bse_args(qp_rotations="/run/sigma_mnk.h5")))["QP energies"] == (
        "sigma_mnk.h5 /qp_rotations"
    )
    assert dict(bse_rl.bse_method_rows(
        _bse_args(qp_rotations="/run/sigma_mnk.h5", eqp_auto=True),
    ))["QP energies"] == "sigma_mnk.h5 /qp_rotations (auto)"
    assert dict(bse_rl.bse_method_rows(
        _bse_args(qp_rotations="/run/qp_wfn_rotations.h5"),
    ))["QP energies"] == "qp_wfn_rotations.h5 (QP-rotated)"

    # _detect_eqp_auto handles TOML (auto/true/omitted vs explicit/none) and INI bare/true flags.
    toml_auto = tmp_path / "auto.in"
    toml_auto.write_text('[system]\ncoulomb_truncation = "slab"\n[bse]\neqp_corrections = "auto"\n')
    toml_omitted = tmp_path / "omitted.in"
    toml_omitted.write_text('[system]\ncoulomb_truncation = "slab"\n[bse]\nnval = 2\nncond = 2\n')
    toml_exp = tmp_path / "exp.in"
    toml_exp.write_text('[system]\ncoulomb_truncation = "slab"\n[bse]\neqp_corrections = "eqp1.dat"\n')
    toml_none = tmp_path / "none.in"
    toml_none.write_text('[system]\ncoulomb_truncation = "slab"\n[bse]\neqp_corrections = "none"\n')
    assert bse_jax._detect_eqp_auto(str(toml_auto), {"_toml_source": True}, set()) is True
    assert bse_jax._detect_eqp_auto(str(toml_omitted), {"_toml_source": True}, set()) is True
    assert bse_jax._detect_eqp_auto(str(toml_exp), {"_toml_source": True}, set()) is False
    assert bse_jax._detect_eqp_auto(str(toml_none), {"_toml_source": True}, set()) is False
    assert exb._detect_eqp_auto(str(toml_auto), {"_toml_source": True}, set()) is True
    assert exb._detect_eqp_auto(str(toml_omitted), {"_toml_source": True}, set()) is True
    assert exb._detect_eqp_auto(str(toml_exp), {"_toml_source": True}, set()) is False
    assert bse_jax._detect_eqp_auto("ini.in", {"eqp_corrections": "true"}, {"eqp_corrections"}) is True
    assert bse_jax._detect_eqp_auto("ini.in", {"eqp_corrections": "eqp1.dat"}, {"eqp_corrections"}) is False

    # bse_jax.main gates INPUT FLAGS behind report._verbose().
    main_src = inspect.getsource(bse_jax.main)
    assert "_verbose" in main_src and "report.flags(" in main_src

    # 2. exciton_bands: compact=True hides untouched internal defaults, keeps physics & overrides.
    exb_args = types.SimpleNamespace(
        full_bse=False, full_solver="davidson", full_instability="refuse",
        vq_mode="interp", refit_window="zeta", cert_grade="reference",
        davidson_precond="exact", davidson_tol_mev=0.01, solver="davidson",
        max_iter=None, davidson_m_max=None, w_coarse_grid=None,
        eqp="eqp1.dat", eqp_auto=True, no_plot=False,
        n_val=6, n_cond=6, n_eig=8, q_per_segment=16,
        band_degeneracy="strict", degeneracy_tol_ry=7.35e-5,
    )
    exb_method = dict(bse_rl.exb_method_rows(exb_args, qpath_summary="G-M-K-G (49 Q-points)"))
    assert exb_method["QP energies"] == "eqp1.dat (auto)"

    compact_rows = bse_rl.exb_parameter_rows(
        exb_args, source=lambda *_: "default", compact=True,
        qpath_summary="G-M-K-G (49 Q-points)", kgrid_fine="16 16 1",
    )
    compact_names = [r.name for r in compact_rows]
    assert compact_names == ["band_window", "Q-path", "kgrid_fine", "number_eigenvalues", "eqp_corrections"]
    for hidden in ("--vq-mode", "full_bse", "solver", "davidson_tol_mev",
                   "davidson_precond", "--q-per-segment", "band_degeneracy", "--no-plot"):
        assert hidden not in compact_names
    compact_lines = blocks.parameters_lines(compact_rows)
    assert all(len(ln) <= blocks.WIDTH for ln in compact_lines)

    # User overrides appear even in compact=True; compact=False returns full set.
    override_src = lambda *ks: "deck" if "davidson_tol_mev" in ks else ("cli" if "--vq-mode" in ks else "default")
    ov_names = [r.name for r in bse_rl.exb_parameter_rows(exb_args, source=override_src, compact=True)]
    assert "davidson_tol_mev" in ov_names and "--vq-mode" in ov_names
    assert "davidson_precond" not in ov_names and "--no-plot" not in ov_names
    full_names = [r.name for r in bse_rl.exb_parameter_rows(exb_args, source=lambda *_: "default")]
    assert "davidson_tol_mev" in full_names and "davidson_precond" in full_names and "--no-plot" in full_names

    # 3. htransform: compact=True hides untouched internal defaults; intro gates INPUT FLAGS on _verbose().
    kpath = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    kpath_data = (kpath, np.array([0.0, 1.0]), [0, 1], ["G", "M"], [0])
    ht_args = types.SimpleNamespace(
        wfn_file=None, qp_rotations=None, eqp_file=None, guard_bands=4,
        a_band=None, color=[], velocity=None, moments_grid=None,
        output_file="bandstructure.dat",
    )
    ht_params = {
        "sys_dim": 2, "nval": 4, "ncond": 4, "htransform_qr_eps": 1e-3,
        "_deck_named_keys": frozenset({"sys_dim", "nval", "ncond"}),
    }
    ht_compact = htransform_parameter_rows(
        params=ht_params, args=ht_args, compact=True,
        kpath_data=kpath_data, fine_enabled=False, energy_source="DFT", n_return_bands=8,
    )
    ht_c_names = [r.name for r in ht_compact]
    assert ht_c_names == ["kpath", "bands", "eqp_corrections"]
    for hidden in ("guard_bands", "f-transform", "subspace eigh", "Newton inv tol", "Galerkin rcond"):
        assert hidden not in ht_c_names

    # Overridden guard_bands / qr_eps / eqp_file surface even when compact=True.
    ht_args_ov = types.SimpleNamespace(**{**vars(ht_args), "guard_bands": 6, "eqp_file": "eqp1.dat"})
    ht_params_ov = {
        **ht_params, "htransform_qr_eps": 1e-2, "kgrid_fine": "12 12 1",
        "_deck_named_keys": frozenset({"sys_dim", "nval", "ncond", "htransform_qr_eps", "kgrid_fine"}),
    }
    ht_ov_names = [r.name for r in htransform_parameter_rows(
        params=ht_params_ov, args=ht_args_ov, compact=True,
        kpath_data=kpath_data, fine_enabled=True, energy_source="QP (eqp1.dat, diagonal)", n_return_bands=8,
    )]
    assert {"kpath", "kgrid_fine", "bands", "eqp_corrections", "guard_bands", "Galerkin rcond"} <= set(ht_ov_names)
    assert "subspace eigh" not in ht_ov_names and "Newton inv tol" not in ht_ov_names

    ht_full_names = [r.name for r in htransform_parameter_rows(params=ht_params, args=ht_args)]
    assert {"guard_bands", "f-transform", "subspace eigh", "Newton inv tol", "Galerkin rcond"} <= set(ht_full_names)

    # End-to-end HTransformProductionReport.intro default vs verbose.
    deck = tmp_path / "ht.in"
    deck.write_text("[cohsex]\nsys_dim = 2\nwfn_file = WFN.h5\ncentroids_file = c.txt\nnval = 4\nncond = 4\n")
    (tmp_path / "c.txt").write_text("0.0 0.0 0.0\n")
    rt = types.SimpleNamespace(process_index=0, process_count=1, facts={
        "process_count": 1, "n_devices": 1, "n_local_devices": 1, "backend": "cpu",
        "device_memory": {"total": 16e9, "reservation": 12e9, "budget": 10e9},
    })
    sym = types.SimpleNamespace(
        Rinv_grid=np.eye(3, dtype=np.int32)[None], translations=np.zeros((1, 3)),
        active_symmetry_rows=np.array([0], dtype=np.int32), trs_allowed=True, nk_tot=4, nk_red=4,
    )
    e_wfn = np.tile(np.linspace(-0.5, 0.5, 16), (4, 1))
    wfn = types.SimpleNamespace(
        kgrid=(2, 2, 1), kgrid_shift=(0.0, 0.0, 0.0), kpoints=np.zeros((4, 3)),
        kweights=np.full(4, 0.25), energies=e_wfn, nspinor=1, nspin=1,
        fft_grid=(8, 8, 8), num_electrons=4.0, nelec=4, ngkmax=64,
        trs_reference=None, density_symmetry=None,
    )
    for debug_flag in (False, True):
        out_f = tmp_path / f"ht_{int(debug_flag)}.out"
        rep = HTransformProductionReport(str(out_f), runtime=rt, debug=debug_flag, stdout=lambda *_: None)
        rep.begin(input_file=str(deck), output_file=str(tmp_path / "b.dat"), energy_source="DFT")
        rep.intro(
            input_file=str(deck), args=ht_args, params=ht_params, wfn=wfn, sym=sym,
            wfn_path=str(tmp_path / "WFN.h5"), energy_source="DFT",
            n_return_bands=8, guard_bands=4, kpath_data=kpath_data,
            fine_enabled=False, centroid_path=str(tmp_path / "c.txt"),
            material_class="insulator",
        )
        rep.close()
        txt = out_f.read_text()
        assert all(len(ln) <= blocks.WIDTH for ln in txt.splitlines() if str(tmp_path) not in ln)
        if not debug_flag:
            assert "INPUT FLAGS" not in txt
            assert "subspace eigh" not in txt and "Newton inv tol" not in txt
            assert "kpath" in txt and "eqp_corrections" in txt
        else:
            assert "INPUT FLAGS" in txt
            assert "subspace eigh" in txt and "Newton inv tol" in txt and "guard_bands" in txt


def test_dat_provenance_headers_exb_and_interp_points(tmp_path, monkeypatch):
    """Verify #10 uniform '# LORRAX 1.0 (<rev8>) | ...' headers on native .dat outputs."""
    import re
    from bse import exciton_bands as exb, report_lines as bse_rl
    from centroid.production_output import format_centroid_header
    from file_io.centroids import read_centroid_header, read_centroid_table, write_centroid_file

    # 1. Helper format with and without git rev.
    hdr = bse_rl.lorrax_dat_header("exciton-bands", "TDA | 4v x 4c")
    assert re.match(r"^# LORRAX 1\.0 \([0-9a-f]{8}\) \| exciton-bands \| TDA \| 4v x 4c$", hdr), hdr
    with patch.object(bse_rl, "_lorrax_rev8", return_value=None):
        assert bse_rl.lorrax_dat_header("exciton-bands", "TDA") == "# LORRAX 1.0 | exciton-bands | TDA"

    # 2. exciton_bands.dat + exciton_bands_continuum.dat written via _write_exb_outputs_tx.
    exb._load_deps()
    import common.collectives as col
    monkeypatch.setattr(col, "rank0_transaction", lambda _path, *, stage, write: write())
    prefix = str(tmp_path / "exciton_bands")
    exb_args = types.SimpleNamespace(
        out_prefix=prefix, input=str(tmp_path / "lorrax.in"),
        n_eig=2, vq_mode="interp", full_bse=False, full_solver="davidson",
        full_instability="refuse", refit_window="zeta", cert_grade="reference",
        no_plot=True,
    )
    Qpath = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    x_path = np.array([0.0, 0.5, 1.0])
    evs_path = np.array([[0.10, 0.12], [0.11, 0.13], [0.12, 0.14]])
    cont_ev = np.array([2.0, 2.1, 2.2])
    exb._write_exb_outputs_tx(
        args=exb_args, solver=None, nQ=3, nQ_path=3, n_val=2, n_cond=2,
        nkx=4, nky=4, nkz=1, pure_refit=False, rst=None, zx_fit=None,
        cert_rows=(), cert_worst=None, node_idx=[0, 2], node_labels=["G", "M"],
        evs_path=evs_path, x_path=x_path, Qpath=Qpath, route="interp", _continuum_ev=cont_ev,
    )
    exb_lines = (tmp_path / "exciton_bands.dat").read_text().splitlines()
    assert re.match(
        r"^# LORRAX 1\.0 (?:\([0-9a-f]{8}\) )?\| exciton-bands \| TDA \| 2v x 2c \| 4x4x1 \| vq=interp$",
        exb_lines[0],
    ), exb_lines[0]
    data_rows = [ln for ln in exb_lines if ln.strip() and not ln.lstrip().startswith("#")]
    assert len(data_rows) == 3

    cont_lines = (tmp_path / "exciton_bands_continuum.dat").read_text().splitlines()
    assert re.match(
        r"^# LORRAX 1\.0 (?:\([0-9a-f]{8}\) )?\| exciton-bands \| continuum \| 2v x 2c \| 4x4x1$",
        cont_lines[0],
    ), cont_lines[0]
    cont_arr = np.loadtxt(tmp_path / "exciton_bands_continuum.dat", ndmin=2)
    assert cont_arr.shape == (3, 6)
    np.testing.assert_allclose(cont_arr[:, -1], cont_ev, atol=1e-6)

    # 3. interp_points.dat header starts cleanly with '# LORRAX 1.0 (...) | interp-points | ...'
    #    and preserves EVERY centroid metadata & lattice contract parsed by file_io.centroids!
    box = (12, 10, 18)
    fine = (24, 20, 36)
    rows = np.array([[i, i % 10, (2 * i) % 18] for i in range(8)], dtype=np.int64)
    for label, lat, dmode, r_in in (
        ("charge", box, "scalar", rows),
        ("current", fine, "current", rows * 2),
    ):
        hdr_txt = format_centroid_header(
            feature_fit="test", source_wfn=str(tmp_path / "WFN.h5"), weight_label="diag",
            num_electrons=8.0, occupied_boundary=4, fft_grid=box, kgrid=(4, 4, 1),
            shift=(0.0, 0.0, 0.0), seed=0, requested=8, candidates=24, written=8,
            pruning="sketched QRCP", prune_rank=8, prune_left=(0, 6), prune_right=(0, 20),
            prune_label="deck", orbit_aware=True, n_sym=4, density_mode=dmode,
            pool=24, unpicked=0.5, lattice=lat,
        )
        cpath = str(tmp_path / f"interp_points_{label}.dat")
        write_centroid_file(cpath, r_in, lat, box, header=hdr_txt)
        first_line = open(cpath, encoding="utf-8").readline().strip()
        assert re.match(
            rf"^# LORRAX 1\.0 (?:\([0-9a-f]{{8}}\) )?\| interp-points \| {label} \| 8 points$",
            first_line,
        ), first_line
        wins, got_lat = read_centroid_header(cpath)
        assert wins == ((0, 6), (0, 20))
        assert got_lat == (None if lat == box else fine)
        _, got_rows, res_lat, n_rmu = read_centroid_table(cpath, box)
        assert n_rmu == 8 and res_lat == lat and np.array_equal(got_rows, r_in)


def test_v105_gw_log_overhaul_sidecar_descriptions_and_fixes(tmp_path, monkeypatch, capsys):
    """v1.0.5 GW log overhaul regressions:
    1. Sidecar LORRAX_RUNTIME_LOG silently captures startup/native plumbing (echoes only in debug).
    2. RankStreamHandler suppresses kind='NOTE' on non-zero ranks (no interleaved semicore_extrap).
    3. LoopProgress(min_bar_elapsed_s=1.5) suppresses sub-second ETA-0 bar spam.
    4. MEMORY PLAN & quadrature tables never truncate Main Allocation or @eta5g0-1 window names.
    5. RESULTS headlines eqp1 on one-shot dynamic G0W0 and H(QP) on static/QSGW.
    6. GWProductionReport.files emits <= 92-col BerkeleyGW-style OUTPUT FILE DESCRIPTIONS.
    7. METHOD resolves onebody.h5 instead of stale dipole.h5 when onebody_file is present.
    """
    import io
    import logging
    import sys
    import types
    import numpy as np
    from common import log, memory_plan as mp, report_blocks as blocks
    from common.progress import LoopProgress
    from gw.production_report import (
        GWProductionReport,
        method_rows,
        results_lines,
        sigma_rule_detail_lines,
    )
    from lxkit import native_provider as npv
    import runtime

    # 1. Sidecar LORRAX_RUNTIME_LOG routing
    rlog = tmp_path / "tmp" / "lorrax_runtime.log"
    monkeypatch.setenv("LORRAX_RUNTIME_LOG", str(rlog))
    monkeypatch.delenv("LORRAX_DEBUG_PRINT", raising=False)
    monkeypatch.setenv("SLURM_PROCID", "0")
    runtime.runtime_diag_emit("[lorrax source closure] test-entry")
    npv._emit_native_diag("[lorrax native] closure CUDA libraries: test", rank0_only=True)
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""
    rlog_txt = rlog.read_text(encoding="utf-8")
    assert "[lorrax source closure] test-entry" in rlog_txt
    assert "[lorrax native] closure CUDA libraries: test" in rlog_txt

    # Non-zero rank skips rank0_only native diagnostics
    monkeypatch.setenv("SLURM_PROCID", "2")
    npv._emit_native_diag("[lorrax native] rank2-should-skip", rank0_only=True)
    assert "rank2-should-skip" not in rlog.read_text(encoding="utf-8")

    # 2. RankStreamHandler suppresses kind='NOTE' on rank != 0
    buf_r1 = io.StringIO()
    err_r1 = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err_r1)
    uninstall = log.install_session(
        rank=1, debug=False, stream=buf_r1,
        on_message=lambda *_a: None,
    )
    try:
        log.get_logger("test.note").warning(
            "2 coarse semicore windows extrapolate W",
            extra=log.message("semicore_extrap", kind="NOTE"),
        )
        log.get_logger("test.warn").warning(
            "real warning survives on rank 1",
            extra=log.message("real_warn"),
        )
    finally:
        uninstall()
    assert "semicore" not in err_r1.getvalue()
    assert "real warning survives on rank 1" in err_r1.getvalue()

    # 3. LoopProgress(min_bar_elapsed_s=1.5) stays silent at INFO on sub-second loops,
    #    demoting fast completion to DEBUG, and emits INFO when elapsed >= 1.5 s.
    seen_info: list[str] = []
    seen_debug: list[str] = []

    class _CapProg(logging.Handler):
        def emit(self, rec):
            if rec.levelno >= logging.INFO:
                seen_info.append(rec.getMessage())
            else:
                seen_debug.append(rec.getMessage())

    plog = logging.getLogger("lorrax.progress")
    hp = _CapProg()
    prev_lvl = plog.level
    plog.setLevel(logging.DEBUG)
    plog.addHandler(hp)
    try:
        with LoopProgress(7, title="fast lr channels", item_name="q-point",
                          enabled=True, min_bar_elapsed_s=1.5) as bar:
            for _ in range(7):
                bar.step()
        assert seen_info == []
        assert any("Completed fast lr channels" in m for m in seen_debug)

        with LoopProgress(7, title="slow lr channels", item_name="q-point",
                          enabled=True, min_bar_elapsed_s=1.5) as bar:
            bar.start()
            bar._start -= 2.0
            for _ in range(7):
                bar.step()
    finally:
        plog.removeHandler(hp)
        plog.setLevel(prev_lvl)
    assert any("Completed slow lr channels" in m for m in seen_info)

    # 4. Zero truncation in MEMORY PLAN & quadrature window names
    plan = mp.build_gw_memory_plan(
        nk=36, nq_irr=7, nb_sigma=48, nb_chi=600, n_mu=1148, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=31.6e9, compute_mode="tangential",
        host_budget_bytes=60e9,
    )
    mp_lines = mp.memory_plan_lines(plan, verbose=False)
    mp_txt = "\n".join(mp_lines)
    assert "local Gram/Ritz [1/rank,R,R]" in mp_txt
    assert "Sigma axis banks + tau sweep" in mp_txt
    assert all(len(ln) <= blocks.WIDTH for ln in mp_lines)

    geom = {
        "eta_ry": 0.25 / 13.605693,
        "eps": 1e-4,
        "n_windows": 2,
        "distinct_tau_count": 43,
        "branches": [{
            "windows": [
                {"name": "\u03c9<E_F val:resonant@eta5g0-1", "kind": "crossing",
                 "box_ry": [-12.6 * 5.0 / 13.605693, 17.86 * 5.0 / 13.605693],
                 "eta_ry": 5.0 / 13.605693, "node_count": 38,
                 "sup_error": 2e-3, "eps": 3e-3, "kappa_max": 5.0, "rule_source": "built"},
                {"name": "\u03c9<E_F val:pole_tail@eta5g0-1", "kind": "sign_definite_positive",
                 "box_ry": [2.55 * 5.0 / 13.605693, 123.9 * 5.0 / 13.605693],
                 "eta_ry": 5.0 / 13.605693, "node_count": 5,
                 "sup_error": 1e-3, "eps": 3e-3, "kappa_max": 2.0, "rule_source": "built"},
            ]
        }],
    }
    _, q_rows = sigma_rule_detail_lines(geom, energies_ev=(-61.75, 11.29), verbose=False)
    assert any("val:resonant@eta5g0-1" in r for r in q_rows)
    assert any("val:pole_tail@eta5g0-1" in r for r in q_rows)
    assert all(blocks.CARD_DETAIL_COL + len(r) <= blocks.WIDTH for r in q_rows)

    # 5. RESULTS headlines eqp1 on one-shot dynamic G0W0
    e_dft = np.array([[0.0, 1.70], [-0.2, 2.0]])
    e_eqp0 = np.array([[-0.72, 2.29], [-0.90, 2.40]])
    e_eqp1 = np.array([[-0.52, 2.15], [-0.70, 2.25]])
    e_hqp = np.array([[-0.72, 2.30], [-0.90, 2.41]])
    rows_res = [
        ("DFT", e_dft, 1, np.array([1, 2])),
        ("eqp0 (Sigma at E_DFT)", e_eqp0, 1, np.array([1, 2])),
        ("eqp1 (Z-linearized)", e_eqp1, 1, np.array([1, 2])),
        ("full-matrix H(QP)", e_hqp, 1, np.array([1, 2])),
    ]
    res_dyn = "\n".join(results_lines(rows_res, valence_band=1, headline_prefix="eqp1"))
    assert "+0.970 eV (eqp1 vs DFT)" in res_dyn
    res_stat = "\n".join(results_lines(rows_res, valence_band=1))
    assert "+1.320 eV (full-matrix H(QP) vs DFT)" in res_stat

    # 6. BerkeleyGW-style OUTPUT FILE DESCRIPTIONS in GWProductionReport.files
    for name in ("eqp0.dat", "eqp1.dat", "eqp_g0w0.dat", "sigma_diag.dat", "sigma_mnk.h5"):
        (tmp_path / name).write_bytes(b"ok")
    (tmp_path / "tmp").mkdir(exist_ok=True)
    (tmp_path / "tmp" / "interactions.h5").write_bytes(b"ok")
    rep = GWProductionReport(
        str(tmp_path / "gw.out"),
        runtime=types.SimpleNamespace(process_index=0, facts={}),
        debug=False, stdout=lambda *_a: None,
    )
    rep.directory = str(tmp_path)
    rep.files([
        ("QP energies, linearized (eqp1)", "written", str(tmp_path / "eqp1.dat")),
        ("QP energies, zeroth order (eqp0)", "written", str(tmp_path / "eqp0.dat")),
        ("G0W0 complex energies", "written", str(tmp_path / "eqp_g0w0.dat")),
        ("self-energy table", "written", str(tmp_path / "sigma_diag.dat")),
        ("off-diagonal Sigma & QP rotations", "written", str(tmp_path / "sigma_mnk.h5")),
        ("ISDF interactions (V, W0)", "written", str(tmp_path / "tmp" / "interactions.h5")),
    ])
    rep.close()
    gw_txt = (tmp_path / "gw.out").read_text(encoding="utf-8")
    gw_flat = " ".join(gw_txt.split())
    assert "OUTPUT FILE DESCRIPTIONS" in gw_txt
    assert "BerkeleyGW format: diagonal QP energies with linear Z-factor" in gw_flat
    assert "Recommended for band structures" in gw_flat
    assert "Full off-diagonal self-energy matrices Sigma_mnk" in gw_flat
    assert all(len(ln) <= blocks.WIDTH for ln in gw_txt.splitlines())

    # 7. METHOD resolves onebody.h5 instead of hardcoded dipole.h5
    cfg_ob = types.SimpleNamespace(
        compute_mode=types.SimpleNamespace(value="hl_ppm", needs_screening=True, is_pole_route=False),
        qp_solver=types.SimpleNamespace(value="one_shot_dft"),
        screening=types.SimpleNamespace(diagrams=types.SimpleNamespace(value="w_rpa"), source="compute"),
        head=types.SimpleNamespace(
            correction=types.SimpleNamespace(value="full"), wcoul0_source="s_tensor",
            dense_file="", head_minibz_average=False, mc_average_vcoul_body=True,
            mc_average_placement="off", vhead=None, whead_0freq=None, whead_imfreq=None,
        ),
        sigma=types.SimpleNamespace(frequency_integration="pole_model"),
        ppm=types.SimpleNamespace(omega_p=1.0),
        sys_dim=2, bispinor=False,
        paths=types.SimpleNamespace(hubbard_input=None, onebody_file=str(tmp_path / "onebody.h5")),
        write_restart_tensors=False,
    )
    ob_m = dict(method_rows(cfg_ob))
    assert ob_m["screening"] == "RPA (HL-PPM)"
    assert ob_m["system dim"] == "2D slab (Coulomb truncated)"
    assert ob_m["q->0 head"] == (
        "\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) + \u03c7\u2070_wing(\u03c9) W_body(\u0393,\u03c9) \u03c7\u2070_wing(\u03c9)\n"
        "\u03c7\u2070 head & wings from DFT velocity mtx. els. (onebody.h5)\n"
        "W_body(\u0393,\u03c9) from RPA HL-PPM"
    )


def test_v107_gw_log_refinements_and_2d_alpha(tmp_path):
    """v1.0.7 GW log refinements: METHOD, PARAMETERS, INPUT FILES merge & spacing,
    WAVEFUNCTIONS occ/smearing, Stage 1 Gram merge, 3x3 eps & 2D alpha_2D,
    quadrature bracket spans, GPU stage-end label, and <= 92-col closure."""
    import logging
    import h5py
    from common import memory_plan as mp, report_blocks as blocks, timing
    from common.progress import LoopProgress
    from common.units import BOHR_TO_ANG
    from gw.production_report import (
        GWProductionReport,
        emit_head_dft_summary,
        format_dielectric_tensor_details,
        method_rows,
        parameter_rows,
        sigma_rule_detail_lines,
        slab_lz_bohr,
        wavefunction_lines,
    )
    from isdf import core as isdf_core

    # 1. METHOD fresh vs restart ISDF basis, direct head, and overrides.
    def _cfg(*, restart=False, mode="hl_ppm", head_corr="full", vhead=None,
             sigma_debug=False, raw_keys=(), extrap=True, est="spectral_shell"):
        return types.SimpleNamespace(
            restart=restart,
            raw_input_keys=frozenset(raw_keys),
            compute_mode=types.SimpleNamespace(
                value=mode, needs_screening=(mode != "x_only"),
                is_dynamic=(mode in ("hl_ppm", "gn_ppm", "tangential", "cd")),
                is_pole_route=(mode == "tangential"),
            ),
            qp_solver=types.SimpleNamespace(value="one_shot_dft"),
            screening=types.SimpleNamespace(
                diagrams=types.SimpleNamespace(value="w_rpa"), source="compute",
            ),
            head=types.SimpleNamespace(
                correction=types.SimpleNamespace(value=head_corr),
                wcoul0_source="s_tensor", dense_file="", head_minibz_average=False,
                mc_average_vcoul_body=False, mc_average_placement="off",
                vhead=vhead, whead_0freq=None, whead_imfreq=None,
                zeta_cutoff=None, bare_coulomb_cutoff=None,
            ),
            sigma=types.SimpleNamespace(
                regularization_ev=0.1, omega_min_ev=-5.0, omega_max_ev=5.0,
                omega_step_ev=None, band_extrapolation=extrap,
                band_extrapolation_estimator=est, w_accuracy="production",
                quadrature_eps=1e-4,
            ),
            ppm=types.SimpleNamespace(omega_p=1.0, invalid_mode="static_limit"),
            debug=types.SimpleNamespace(sigma_omega_grid_debug=sigma_debug),
            sys_dim=2, bispinor=False,
            paths=types.SimpleNamespace(
                hubbard_input=None, onebody_file=str(tmp_path / "onebody.h5"),
                dipole_file="", kin_ion_file="",
            ),
            write_restart_tensors=True,
        )

    out_fresh = tmp_path / "fresh.out"
    rep_f = GWProductionReport(str(out_fresh), runtime=types.SimpleNamespace(process_index=0, facts={}),
                               debug=False, stdout=lambda *_: None)
    rep_f.settings_block(config=_cfg(restart=False), n_mu=100, n_q_irr=4, processes=4,
                         tensors_file=str(tmp_path / "tmp" / "interactions.h5"))
    rep_f.close()
    txt_f = out_fresh.read_text(encoding="utf-8")
    assert "ISDF basis" not in txt_f
    assert "RPA (HL-PPM)" in txt_f
    assert "2D slab (Coulomb truncated)" in txt_f
    assert "\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) + \u03c7\u2070_wing(\u03c9) W_body(\u0393,\u03c9) \u03c7\u2070_wing(\u03c9)" in txt_f
    assert "W_body(\u0393,\u03c9) from RPA HL-PPM" in txt_f
    assert "Sigma omega grid" not in txt_f
    assert "G-space f-sum rule, invalid_freq = static_limit" in txt_f
    assert "(24 shared poles" not in txt_f
    assert "spectral_shell" not in txt_f
    assert all(len(ln) <= blocks.WIDTH for ln in txt_f.splitlines())

    out_rst = tmp_path / "rst.out"
    rep_r = GWProductionReport(str(out_rst), runtime=types.SimpleNamespace(process_index=0, facts={}),
                               debug=False, stdout=lambda *_: None)
    rep_r.settings_block(
        config=_cfg(restart=True, mode="gn_ppm", head_corr="direct", vhead=12.5,
                    raw_keys=("sigma_omega_range",)),
        n_mu=100, n_q_irr=4, processes=4,
        tensors_file=str(tmp_path / "tmp" / "interactions.h5"),
    )
    rep_r.close()
    txt_r = out_rst.read_text(encoding="utf-8")
    assert "ISDF basis       reused from tmp/interactions.h5" in txt_r
    assert "[override: vhead=12.5]" in txt_r
    assert "\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) from DFT velocity mtx. els. (onebody.h5)" in txt_r
    assert "Sigma omega grid" in txt_r
    assert "invalid_freq = static_limit" in txt_r
    assert all(len(ln) <= blocks.WIDTH for ln in txt_r.splitlines())

    # 2. PARAMETERS shows Sigma omega grid when debug flag is True.
    p_dbg = {r.name: r.value for r in parameter_rows(_cfg(sigma_debug=True), compact=True)}
    assert "Sigma omega grid" in p_dbg

    # 3. INPUT FILES: 2-space column gaps + combined onebody.h5 row (IBZ & full-BZ) + legacy separate roles.
    ob = tmp_path / "onebody.h5"
    with h5py.File(ob, "w") as f:
        g_ki = f.create_group("kin_ion")
        d_ki = g_ki.create_dataset("kin_ion", shape=(7, 48, 48), dtype=np.uint8)
        d_ki.attrs["nk"] = 36
        d_ki.attrs["nrk"] = 7
        d_ki.attrs["nb"] = 48
        d_ki.attrs["nspinor"] = 2
        g_dp = f.create_group("dipole")
        g_dp.attrs["format_version"] = 2
        g_dp.attrs["prov_nspinor"] = 2
        d_dp = g_dp.create_dataset("dipole_cart", shape=(3, 7, 48, 600), dtype=np.uint8)
        d_dp.attrs["k_storage"] = "ibz"
    cent = tmp_path / "interp_points.dat"
    cent.write_text("0 0 0\n" * 16)
    wfn_f = tmp_path / "WFN.h5"
    wfn_f.write_bytes(b"wfn")
    deck_f = tmp_path / "lorrax.in"
    deck_f.write_text("[gw]\n")
    sym_s = types.SimpleNamespace(nk_tot=36, nk_red=7, trs_allowed=True)
    wfn_s = types.SimpleNamespace(kgrid=(6, 6, 1), energies=np.zeros((7, 600)), nspinor=2)
    bs_s = types.SimpleNamespace(b0=0, b1=0, b2=24, b3=48, b4=600, b4_logical=600, b4_chi=600, b4_sigma=600)
    cfg_ob = types.SimpleNamespace(
        input_file=str(deck_f), input_dir=str(tmp_path), raw_input_keys=frozenset(),
        compute_mode=types.SimpleNamespace(needs_screening=True),
        qp_solver=types.SimpleNamespace(value="one_shot_dft"),
        head=types.SimpleNamespace(correction=types.SimpleNamespace(value="full"),
                                   wcoul0_source="s_tensor", vhead=None, whead_0freq=None),
        screening=types.SimpleNamespace(source="compute"),
        sc=types.SimpleNamespace(head_update="off", initial_qp_rotations_file=None),
        restart=False, bispinor=False,
        paths=types.SimpleNamespace(
            wfn_file=str(wfn_f), centroids_file=str(cent), centroids_file_current=None,
            onebody_file=str(ob), kin_ion_file=str(ob), dipole_file=str(ob),
            parallel_transport_file="", restart_file="", static_gauge_hall_file="",
            hubbard_input="", hubbard_occupations="",
        ),
    )
    out_in = tmp_path / "infiles.out"
    rep_in = GWProductionReport(str(out_in), runtime=types.SimpleNamespace(process_index=0, facts={}),
                                debug=False, stdout=lambda *_: None)
    rep_in.auxiliary_files(config=cfg_ob, wfn=wfn_s, sym=sym_s, band_slices=bs_s, strict=False)
    rep_in.close()
    txt_in = out_in.read_text(encoding="utf-8")
    assert txt_in.count("onebody.h5") == 1
    assert "H0=K+V_ion, dipoles" in txt_in
    assert "H0 [1:48], dipoles [1:600] (7 IBZ k)" in txt_in
    assert "  role" in txt_in and "  file" in txt_in
    assert all(len(ln) <= blocks.WIDTH for ln in txt_in.splitlines())

    # 4. WAVEFUNCTIONS: integer occupations vs fractional + QE smearing XML.
    xml_p = tmp_path / "data-file-schema.xml"
    xml_p.write_text(
        "<qes><output><band_structure>"
        '<smearing degauss="0.010">marzari-vanderbilt</smearing>'
        "</band_structure></output></qes>",
        encoding="utf-8",
    )
    e_ins = np.tile(np.array([-0.5, 0.0, 0.125, 0.5]), (2, 1))
    wfn_ins = types.SimpleNamespace(
        kgrid=(2, 2, 1), shift=(0, 0, 0), energies=e_ins, nspinor=1, nspin=1,
        fft_grid=(8, 8, 8), num_electrons=2.0, occupations_are_exact_integer=True,
    )
    wfn_met = types.SimpleNamespace(
        kgrid=(2, 2, 1), shift=(0, 0, 0), energies=e_ins, nspinor=1, nspin=1,
        fft_grid=(8, 8, 8), num_electrons=2.0, occupations_are_exact_integer=False,
        efermi=0.5,
        resolve_qe_symmetry=lambda: types.SimpleNamespace(schema_path=str(xml_p)),
    )
    bs_small = types.SimpleNamespace(b0=0, b1=0, b2=2, b3=4, b4=4, b4_logical=4, b4_chi=4, b4_sigma=4)
    ins_txt = "\n".join(wavefunction_lines(wfn=wfn_ins, sym=sym_s, n_bands=4,
                                           band_slices=bs_small, material_class="insulator"))
    met_txt = "\n".join(wavefunction_lines(wfn=wfn_met, sym=sym_s, n_bands=4,
                                           band_slices=bs_small, material_class="metal"))
    assert "insulator, DFT gap 1.701 eV (integer occupations)" in ins_txt
    assert "fractional occ; QE mv 0.020 Ry" in met_txt

    # 5. MEMORY PLAN renames 'route G' -> 'auto-sized'.
    plan_small = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=24, nb_chi=80, n_mu=400, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=32e9, compute_mode="tangential",
        fft_grid=(16, 16, 32), kgrid=(3, 3, 1), ngkmax=2000, ng_zeta=2000,
    )
    mp_txt = "\n".join(mp.memory_plan_lines(plan_small, verbose=False))
    assert "route G" not in mp_txt
    assert "auto-sized" in mp_txt

    # 6. Stage 1 Gram merge into Completed ISDF basis fit card + debug demotion on PASS.
    cap_prog: list[str] = []
    cap_core: list[tuple[int, str]] = []

    class _HProg(logging.Handler):
        def emit(self, rec):
            if rec.levelno >= logging.INFO:
                cap_prog.append(rec.getMessage())

    class _HCore(logging.Handler):
        def emit(self, rec):
            cap_core.append((rec.levelno, rec.getMessage()))

    l_prog = logging.getLogger("lorrax.progress")
    l_core = logging.getLogger("lorrax.isdf.core")
    hp2, hc2 = _HProg(), _HCore()
    prev_lp, prev_lc = l_prog.level, l_core.level
    l_prog.setLevel(logging.INFO)
    l_core.setLevel(logging.DEBUG)
    l_prog.addHandler(hp2)
    l_core.addHandler(hc2)
    try:
        isdf_core._report_the_cut(
            {"certify": (np.array([9.93e7, 5.1e7]), np.array([30, 36]),
                         np.array([7.79e-9, 4.0e-9]), np.array([False, False]))},
            where="zeta rank_truncate", kappa_certified=1e9, rcond=1e-8,
        )
        gsum = isdf_core.last_gram_summary()
        assert gsum is not None and gsum["status"] == "PASS"
        assert all(lvl == logging.DEBUG for lvl, _ in cap_core)
        bar = LoopProgress(1, title="ISDF basis fit zeta_q,mu(G)", item_name="mu-batch", enabled=True).start()
        bar.step()
        bar.finish(details=(("effective rank", "1109-1115 of 1145 kept per q (rcond 1e-08)"),))
    finally:
        l_prog.removeHandler(hp2)
        l_core.removeHandler(hc2)
        l_prog.setLevel(prev_lp)
        l_core.setLevel(prev_lc)
    joined_prog = "\n".join(cap_prog)
    assert "effective rank" in joined_prog and "Gram matrix" in joined_prog
    assert "max cond = 9.93e+07, discarded weight = 7.79e-09 [PASS]" in joined_prog
    assert all(len(ln) <= blocks.WIDTH for ln in cap_prog)

    # 7. Full 3x3 dielectric tensor + exact 2D vacuum-independent alpha_2D = -2*L_z*S = (L_z/4pi)*(eps - I).
    lz_bohr = 30.0
    wfn_2d = types.SimpleNamespace(
        bvec=np.diag([1.0, 1.0, 2.0 * np.pi / lz_bohr]), blat=1.0,
    )
    assert slab_lz_bohr(wfn=wfn_2d) == pytest.approx(lz_bohr, rel=1e-12)
    s_cart = np.diag([-0.2208, -0.2208, -0.0159])
    eps_exact = np.eye(3) - 8.0 * np.pi * s_cart
    alpha_expected = (lz_bohr / (4.0 * np.pi)) * (eps_exact - np.eye(3))
    np.testing.assert_allclose(alpha_expected, -2.0 * lz_bohr * s_cart, rtol=1e-14)
    det_2d = dict(format_dielectric_tensor_details(
        s_cart, label="eps_0 (IP, supercell)", sys_dim=2, wfn=wfn_2d,
    ))
    assert "eps_0 (IP, supercell)" in det_2d
    assert len(det_2d["eps_0 (IP, supercell)"].splitlines()) == 3
    ax_b = float(alpha_expected[0, 0])
    assert f"xx = {ax_b:.2f}, yy = {ax_b:.2f} bohr ({ax_b * BOHR_TO_ANG:.2f}, {ax_b * BOHR_TO_ANG:.2f} A)" == det_2d["alpha_2D (-2 L_z S)"]
    # Verify rendered milestone card is <= 92 cols
    card_2d = blocks.milestone_card("Built DFT q->0 head (onebody.h5, 2D, nw=2)", elapsed_s=0.8, details=list(det_2d.items()))
    assert all(len(ln) <= blocks.WIDTH for ln in card_2d), card_2d

    # 8. file_write_card keeps long Updated interactions.h5 note <= 92 cols.
    fw_int = blocks.file_write_card(
        "interactions.h5", str(tmp_path / "tmp" / "interactions.h5"),
        verb="Updated", note="appended static W(q, 0) + long-range BSE channels",
        size_bytes=55_300_000, elapsed_s=0.6, clock="14:22:01",
    )
    assert all(len(ln) <= blocks.WIDTH for ln in fw_int if str(tmp_path) not in ln), fw_int
    assert any("appended static W(q, 0) + long-range BSE channels" in ln for ln in fw_int)

    # 9. Quadrature table: crossing keeps signs in brackets; sign-definite uses sorted magnitudes.
    eta_ry = 0.25 / 13.605693
    geom_v107 = {
        "eta_ry": eta_ry, "eps": 1e-4, "n_windows": 3, "distinct_tau_count": 60,
        "branches": [{"windows": [
            {"name": "\u03c9\u2265E_F cond:resonant", "kind": "crossing",
             "box_ry": [-88.72 * eta_ry, 40.91 * eta_ry], "eta_ry": eta_ry,
             "node_count": 40, "sup_error": 5e-5, "eps": 1e-4, "kappa_max": 10.0, "rule_source": "built"},
            {"name": "\u03c9\u2265E_F cond:state_tail", "kind": "sign_definite_negative",
             "box_ry": [-448.12 * eta_ry, -3.38 * eta_ry], "eta_ry": eta_ry,
             "node_count": 10, "sup_error": 5e-5, "eps": 1e-4, "kappa_max": 3.0, "rule_source": "built"},
            {"name": "\u03c9\u2265E_F cond:pole_tail", "kind": "sign_definite_positive",
             "box_ry": [7.08 * eta_ry, 2669.4 * eta_ry], "eta_ry": eta_ry,
             "node_count": 10, "sup_error": 5e-5, "eps": 1e-4, "kappa_max": 3.0, "rule_source": "built"},
        ]}],
    }
    _, q_rows_v107 = sigma_rule_detail_lines(geom_v107, energies_ev=(-5.0, 5.0), verbose=False)
    q_joined = "\n".join(q_rows_v107)
    assert "[-88.7, +40.9]" in q_joined
    assert "[3.38, 448.1]" in q_joined
    assert "[7.08, 2669]" in q_joined
    assert all(blocks.CARD_DETAIL_COL + len(r) <= blocks.WIDTH for r in q_rows_v107)

    # 10. Stage-end GPU label.
    sr = timing.stage_result("QP eigensolve done", wall_s=0.4, device_gb=0.01)
    assert len(sr) == blocks.WIDTH
    assert sr.endswith("GPU 0.01 GB \u00b7 0.4 s")
