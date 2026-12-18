"""Consolidated LORRAX test suite: ``tests/unit/test_unit_env_and_launch.py``.

Covers: test_log_routing_cpu, test_network_env_multinode, test_perf_check, test_perlmutter_cpu_mpi_provenance, test_perlmutter_launch_environment, test_pjrt_log_filter, test_frontier_elpa_build_env, test_frontier_tutorial_launcher, test_frontier_verify, test_stage_inventory_calibration.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_log_routing_cpu.py
# ==========================================================================
import io
import logging
import re
import sys
import types
import warnings
from unittest.mock import patch

import numpy as np

from common import log
from common import report_blocks as blocks
from common.production_report import ProductionReport

_BAR = re.compile(r"^\s+\[ \d\d:\d\d:\d\d \| [\u2588\u2591]{10} \| +\d+% \] ")


def test_session_routes_warnings_progress_and_stage_lines(tmp_path):
    from common import timing
    from common.progress import LoopProgress
    console = io.StringIO()
    got = []
    saved_format, saved_stdout = warnings.formatwarning, sys.stdout
    uninstall = log.install_session(
        rank=0, debug=False, stream=console,
        on_message=lambda text, fields, level: got.append(("msg", text, level)),
        on_detail=lambda text, fields: got.append(("detail", text)))
    try:
        sys.stdout = io.StringIO()          # the swap: the rank stream keeps its stream
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("GATE g: words", RuntimeWarning)
            warnings.warn("Some donated buffers were not usable: x", UserWarning)
            warnings.warn(
                "memory: CUDA/cusolvermp/eigh at n 20016, P 16 outside the measured "
                "n 1024-8192, P 1-4; extrapolated", RuntimeWarning)
        log.get_logger("x").warning("chunk floor hit", extra=log.message("collective_chunk_floor"))
        with LoopProgress(2, None, title="probe", item_name="step", enabled=True) as bar:
            bar.step()
            bar.step()
        timing.reset()
        timing._say_stage(timing.heartbeat_line(None, 60.0), heartbeat=True)
        with timing.section("t.outer", announce=True, label="outer"):
            with timing.section("t.inner", announce=True, label="inner substep"):
                pass
            try:
                with timing.section("t.bad", announce=True, label="bad substep"):
                    raise ValueError("GATE probe_gate: refused")
            except ValueError:
                pass
        log.get_logger("x").info("rank-log line")
    finally:
        sys.stdout = saved_stdout
        uninstall()
    # Real warnings and framed progress cards reach the main log; plumbing noise
    # and [stage ...] [EXC] traces stay off .out in default mode.
    assert ("msg", "RuntimeWarning: GATE g: words", logging.WARNING) in got
    detail_texts = [t for k, t in [(x[0], x[1]) for x in got] if k == "detail"]
    assert re.match(r"^  \[\d\d:\d\d:\d\d\] Starting probe \(2 steps\)$", detail_texts[0])
    assert all(_BAR.match(line) for line in detail_texts[1:3])
    assert detail_texts[2].endswith("step 2 / 2 \u00b7 ETA 0 s")
    assert re.match(r"^  \[\d\d:\d\d:\d\d\] Completed probe\s+\d+\.\d s$", detail_texts[3])
    assert len(detail_texts[3]) == blocks.WIDTH
    assert not any("still running" in t or "[EXC]" in t for t in detail_texts)
    # Heartbeats, [EXC] stage traces, and plain INFO stream on the rank console.
    out_lines = console.getvalue().splitlines()
    assert ".. still running, 60 s" in out_lines[0]
    assert re.search(r"\]   <- bad substep  \d+\.\d s  \[EXC\] ValueError: GATE probe_gate: "
                     r"refused$", out_lines[1])
    assert not any("inner substep" in text or "outer" in text for text in out_lines)
    assert out_lines[2] == "rank-log line"
    assert warnings.formatwarning is saved_format
    assert log._FALLBACK in logging.getLogger("lorrax").handlers
    assert logging.getLogger("lorrax").propagate

    # Verbose mode routes heartbeats, [EXC] traces, and demoted noise to the main log;
    # single-step LoopProgress suppresses the 1/1 bar and emits only Completed.
    got_v, console_v = [], io.StringIO()
    uninstall_v = log.install_session(
        rank=0, debug=True, stream=console_v,
        on_message=lambda text, fields, level: got_v.append(("msg", text)),
        on_detail=lambda text, fields: got_v.append(("detail", text)),
        on_debug=lambda text, fields: got_v.append(("debug", text)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("Some donated buffers were not usable: x", UserWarning)
        with LoopProgress(1, None, title="probe", item_name="step", enabled=True) as bar:
            bar.step()
        timing._say_stage(timing.heartbeat_line(None, 60.0), heartbeat=True)
        try:
            with timing.section("t.bad_v", announce=True, label="bad substep"):
                raise ValueError("GATE probe-gate: refused")
        except ValueError:
            pass
    finally:
        uninstall_v()
    assert any(k == "debug" and "donated buffers" in t for k, t in got_v)
    assert not any(k == "detail" and _BAR.match(t) for k, t in got_v)
    assert any(k == "detail" and "Completed probe" in t for k, t in got_v)
    assert any(k == "detail" and ".. still running, 60 s" in t for k, t in got_v)
    assert any(k == "detail" and "[EXC] ValueError: GATE probe-gate: refused" in t
               for k, t in got_v)
    assert console_v.getvalue() == ""


def test_a_run_session_shows_progress_and_banners_in_its_main_log(tmp_path, capsys):
    """A driver's session: stage banners, framed multi-step progress bars, and
    warnings go to the main log; 1/1 bars are suppressed and heartbeats stay on
    live stdout without littering .out."""
    from common import timing
    from common.progress import LoopProgress
    from runtime.run_session import RunSession
    runtime = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / "probe.out"
    with RunSession(runtime, "probe", ProductionReport, str(out), stages=(),
                    driver="probe") as run:
        with timing.manual_stage(1, 1, "Solve", name="probe.solve") as st:
            with LoopProgress(2, run.report.legacy_print, title="solve",
                              item_name="iter", enabled=True) as bar:
                bar.step()
                bar.step()
            with LoopProgress(1, run.report.legacy_print, title="single",
                              enabled=True) as single_bar:
                single_bar.step()
            timing._say_stage(timing.heartbeat_line(None, 60.0), heartbeat=True)
            st.result("converged")
        lg = log.get_logger("probe")
        lg.warning("the probe is short", extra=log.message(
            "probe_short", needs="a longer probe", fix="probe --longer"))
        lg.debug("receipt", extra=log.record("probe.receipt", n=1))
        print("incidental chatter")         # still swapped away in production
        run.complete()
    text = out.read_text().splitlines()
    assert any(line.startswith("[1/1] Solve") and len(line) == blocks.WIDTH for line in text)
    assert any("=> converged" in line and len(line) == blocks.WIDTH for line in text)
    assert any("Starting solve (2 iters)" in line for line in text)
    assert any(_BAR.match(line) and "iter 2 / 2" in line for line in text)
    assert any("Completed single" in line for line in text)
    assert not any("1 / 1" in line or "still running" in line for line in text)
    assert any(line.startswith("WARNING  the probe is short") and line.endswith("[probe_short]")
               for line in text)
    assert any(line.startswith("  WARNING [probe_short]") for line in text)
    assert text[-1].startswith("LORRAX probe COMPLETED ") and text[-1].endswith("1 warning")
    stdout_lines = capsys.readouterr().out.splitlines()
    assert any(_BAR.match(line) for line in stdout_lines)
    assert any(".. still running, 60 s" in line for line in stdout_lines)
    assert "incidental chatter" not in "\n".join(stdout_lines)
    assert not (tmp_path / "probe.json").exists()
    assert blocks.warning_count(run.report.messages()) == 1


def test_gw_report_default_concise_and_verbose_detailed(tmp_path):
    """Default gwjax.out stays QE/BGW-concise (<= WIDTH cols, no plumbing walls);
    verbose mode restores full developer tables and per-band listings."""
    from gw.gw_config import LorraxConfig
    from gw.production_report import GWProductionReport
    from isdf import cplus
    from runtime.run_session import RunStreams

    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\ncompute_mode = tangential\nqp_solver = one_shot_dft\n"
                    "head_correction = full\nnumber_bands = 100\nnval = 20\nncond = 10\n"
                    "sigma_omega_min_ev = -10.0\nsigma_omega_max_ev = 10.0\n")
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False,
                                       runtime_platform="CUDA", print_fn=lambda *a: None)
    ns = types.SimpleNamespace
    runtime = ns(process_index=0, process_count=4, facts={
        "process_count": 4, "n_nodes": 1, "n_devices": 4, "n_local_devices": 1,
        "device_kind": "NVIDIA A100-SXM4-80GB", "backend": "gpu", "ffi_platform": "CUDA",
        "mesh_shape": (2, 2),
        "device_memory": {"total": 80e9, "reservation": 68e9, "headroom": 12e9, "budget": 60e9, "outside_max": 1e9},
        "threads": {"affinity": 16, "physical_cores": 16, "OMP_NUM_THREADS": "1",
                    "rank_threads": "select_gpu: OMP_NUM_THREADS=1 exported by the caller"},
        "jax_version": "0.12.0.1", "jaxlib_version": "0.12.0.1",
        "ffi_dials": [{"env": "LORRAX_BANDS_GEMM_FFI", "platforms": ("CUDA",), "enabled": True, "target": "cuBLAS active-range GEMM"}],
    })
    sym = ns(Rinv_grid=np.array([np.eye(3, dtype=np.int32)] * 5 + [-np.eye(3, dtype=np.int32)]),
             translations=np.zeros((6, 3)), active_symmetry_rows=np.arange(12, dtype=np.int32),
             trs_allowed=True, nk_tot=8, nk_red=4, q_irr_full_idx=np.arange(4),
             qe_symmetry_binding=ns(antiunitary=np.zeros(6, dtype=bool)),
             qe_operation_antiunitary=np.zeros(6, dtype=bool))
    wfn = ns(kgrid=(2, 2, 2), shift=(0., 0., 0.), kpoints=np.zeros((4, 3)), kweights=np.full(4, 0.25),
             energies=np.zeros((4, 100)), nspinor=2, backend="wfn_loader", fft_grid=(24, 24, 24),
             num_electrons=40.0, ngkmax=1000, trs_reference=None, density_symmetry=None)
    centroids = ns(n_rmu=200, orbit_closed=True,
                   closure=ns(n_sym=6, n_violating=0, n_centroids=200, closed=True, worst_residual=0.0, worst_op=0))
    bs = ns(b0=0, b1=0, b2=20, b3=30, b4=100, b4_logical=100, b4_chi=100, b4_sigma=100)
    mesh = ns(shape={"x": 2, "y": 2}, devices=np.empty((2, 2), dtype=object))
    meta = ns(nk_tot=8, b_id_4_chi_user=100, n_rmu=200, n_rmu_padded=200, nspinor=2)
    cov = ns(policy="static_omega0", mask_kn=np.zeros((4, 30), dtype=bool), n_uncovered=80,
             uncovered_bands=tuple(f"band {i}: [{-30.0 + i:+.3f}, {-29.5 + i:+.3f}] eV on 4/4 k" for i in range(1, 21)))
    enk = np.tile(np.linspace(-30.0, 8.0, 30) / 13.605693, (4, 1))
    sr = ns(omega_grid_ev=np.linspace(-10.0, 10.0, 81), efermi_dft_ev=0.0, omega_reference_provenance="midgap",
            sigma_c_on_shell=None, omega_coverage=cov, band_extrapolation_estimator="linear",
            band_extrapolation_scheme="default", band_extrapolation_counts=(50, 75, 100),
            sigma_c_at_dft_diag_unextrap_ev=None)

    def render(debug: bool) -> str:
        out = tmp_path / f"gw_{int(debug)}.out"
        rep = GWProductionReport(str(out), runtime=runtime, debug=debug, stdout=lambda *a, **k: None)
        streams = RunStreams(runtime, debug=debug, report=rep, verbose=lambda: debug).open()
        try:
            rep.begin(input_file=str(deck))
            rep.devices(config=cfg)
            rep.settings_block(config=cfg, n_mu=200, n_q_irr=4, processes=4,
                               tensors_file=str(tmp_path / "tmp/isdf_tensors_200.h5"))
            rep.input_files(config=cfg, wfn=wfn, sym=sym, centroids=centroids,
                            zeta_ranges=((0, 30), (0, 100)), band_slices=bs, material_class="insulator")
            rep.sampling(wfn=wfn, sym=sym, centroids=centroids, consequence="MPA chi0: symmetric completion")
            rep.bands(config=cfg, wfn=wfn, band_slices=bs, zeta_ranges=((0, 30), (0, 100)))
            with patch("common.gpu_utils.device_budget_bytes", return_value=58.95 * (1 << 30)), \
                 patch("distrib_la.mesh_platform", return_value="CUDA"):
                rep.memory_and_routing_plan(config=cfg, meta=meta, band_slices=bs, mesh_xy=mesh, sym=sym, wfn=wfn)
            rep.sigma_coverage(config=cfg, band_slices=bs, enk_dft_ry=enk, sigma_result=sr)
            rep.results(band_slices=bs, e_dft_ry=enk, e_qp_ry=enk + 0.05, config=cfg, sym=sym, wfn=wfn, sigma_result=sr)
            rep.timings([], wall=10.0)
            rep.finish(wall=10.0)
        finally:
            streams.close()
        return out.read_text()

    default_txt, verbose_txt = render(False), render(True)
    plumbing = ("select_gpu", "MATH KERNELS", "LORRAX_BANDS_GEMM_FFI", "jaxlib",
                "MEMORY & ROUTING PLAN", "MEMORY MODEL", "R^-1", "band 15:")
    assert all(tok not in default_txt for tok in plumbing)
    assert all(tok in verbose_txt for tok in plumbing)
    assert "bands 1-20 ([-29.00, -9.50] eV)" in default_txt and "LORRAX_DEBUG_PRINT=1" in default_txt
    assert all(len(ln) <= blocks.WIDTH for ln in default_txt.splitlines() if str(tmp_path) not in ln)

    records = []
    h = logging.Handler()
    h.emit = records.append
    logger = logging.getLogger("lorrax.isdf.cplus")
    logger.addHandler(h)
    try:
        figs = {"rank": (np.array([150, 152]), np.ones(2), np.full(2, 1e-6), np.full(2, 1e6),
                         np.full(2, 1e-9), np.zeros(2), np.array([0.01, 0.02]))}
        with patch("isdf.core._report_the_cut"):
            cplus.report(figs, rcond=1e-8, n_log=200)
    finally:
        logger.removeHandler(h)
    assert records and all(r.levelno == logging.DEBUG for r in records)
    assert cplus.rank_text(cplus.take_rank()) == "150-152 of 200 kept per q (rcond 1e-08)"


def test_gw_report_redesign_contracts(tmp_path):
    """Verify uniform 92-col width, <size> · <time> consistency, QE-style intro
    ordering, physical BAND WINDOWS + 5 meV rule, real-time/imaginary-time
    quadrature table, clean RESULTS without (ik, band), and warning classification."""
    import h5py
    from common.input_preflight import InputFileSpec, validate_input_files
    from common.production_report import _legacy_message
    from gw.gw_config import LorraxConfig
    from gw.production_report import (
        GWProductionReport,
        sigma_rule_detail_lines,
    )

    # 1. Unified <size/memory> · <time> order and exact col-92 right-alignment.
    sr_line = blocks.stage_result("ISDF basis and V(q) ready", wall_s=84.7, device_gb=14.42)
    assert len(sr_line) == blocks.WIDTH
    assert sr_line.endswith("14.42 GB \u00b7 84.7 s")

    sample_file = tmp_path / "zeta_q.h5"
    sample_file.write_bytes(b"x" * 2048)
    fw_lines = blocks.file_write_card(
        "zeta_q.h5", str(sample_file), size_bytes=20_510_000_000, elapsed_s=3.2,
        dims="n_q = 10, n_mu = 4512, n_gvec = 28412", clock="01:29:40",
    )
    assert len(fw_lines[0]) == blocks.WIDTH
    assert fw_lines[0].endswith("20.51 GB \u00b7 3.2 s")
    assert any("written to" in ln and str(sample_file) in ln for ln in fw_lines[1:])
    assert any("dimensions" in ln and "n_gvec = 28412" in ln for ln in fw_lines[1:])

    ms_lines = blocks.milestone_card(
        "Computed valence density and Hartree potential",
        elapsed_s=2.8,
        details=(("valence charge", "178.00 e (rel err 1.6e-16)"),
                 ("Hartree energy", "11382.42 Ry (2D slab truncation)")),
        clock="01:33:14",
    )
    assert len(ms_lines[0]) == blocks.WIDTH
    assert ms_lines[0].endswith("2.8 s")
    assert all(len(ln) <= blocks.WIDTH for ln in ms_lines)

    # 2. HDF5 input preflight metadata: dipole.h5 reads dipole_cart, parallel_transport.h5 reads links.
    dip = tmp_path / "dipole.h5"
    with h5py.File(dip, "w") as f:
        f.attrs["format_version"] = 2
        f.attrs["prov_nspinor"] = 2
        f.create_dataset("band_energies", data=np.zeros((64, 1212)))
        ds = f.create_dataset("dipole_cart", data=np.zeros((3, 10, 1212, 1212), dtype=np.uint8))
        ds.attrs["k_storage"] = "ibz"
    pt = tmp_path / "parallel_transport.h5"
    with h5py.File(pt, "w") as f:
        f.create_dataset("band_start", data=np.int64(0))
        f.create_dataset("band_stop", data=np.int64(330))
        ds = f.create_dataset("links", data=np.zeros((10, 4, 4, 4), dtype=np.uint8))
        ds.attrs["k_storage"] = "ibz_source_edges"
    pf_rows = validate_input_files([
        InputFileSpec("dipole", str(dip), kind="dipole", expected_nk=64, expected_nspinor=2),
        InputFileSpec("pt", str(pt), kind="parallel_transport"),
    ], strict=True, collective=False)
    assert pf_rows[0].details == "10 IBZ k, bands [1:1212], shapes ok"
    assert pf_rows[1].details == "10 IBZ k, bands [1:330]"

    # 3. Quadrature table: real-time / imaginary-time, eta, <= 92 cols at col 13.
    geom = {
        "eta_ry": 0.25 / 13.605693,
        "eps": 1e-4,
        "n_windows": 2,
        "distinct_tau_count": 171,
        "branches": [{
            "windows": [
                {"name": "\u03c9\u2265E_F cond:resonant", "kind": "crossing",
                 "box_ry": [-115.25 * 0.25 / 13.605693, 52.29 * 0.25 / 13.605693],
                 "eta_ry": 0.25 / 13.605693, "node_count": 164,
                 "sup_error": 8e-5, "eps": 1e-4, "kappa_max": 12.0, "rule_source": "built"},
                {"name": "\u03c9\u2265E_F cond:state_tail", "kind": "sign_definite_negative",
                 "box_ry": [-225.75 * 0.25 / 13.605693, -4.23 * 0.25 / 13.605693],
                 "eta_ry": 0.25 / 13.605693, "node_count": 7,
                 "sup_error": 5e-5, "eps": 1e-4, "kappa_max": 3.0, "rule_source": "built"},
            ]
        }],
    }
    _head, q_rows = sigma_rule_detail_lines(geom, energies_ev=(-175.21, 13.86), verbose=False)
    assert any("real-time" in r for r in q_rows)
    assert any("imaginary-time" in r for r in q_rows)
    assert any("< 1e-4 rel" in r for r in q_rows)
    assert all(blocks.CARD_DETAIL_COL + len(r) <= blocks.WIDTH for r in q_rows)

    # 4. Warning classification: dual-leg centroid_window_short & implied_vxc_out_of_range.
    m_cent, q_cent = _legacy_message(
        "WARNING: centroid file /a/centroids_frac_4500.txt: selection window "
        "left=(0, 208) ends below the zeta left leg's top 330; right=(0, 657) "
        "ends below the zeta right leg's top 1212. The zeta fit still trains on "
        "left=(0, 330) x right=(0, 1212); for best placement regenerate the "
        "centroids with centroid.kmeans_cli -i <deck>."
    )
    assert not q_cent and m_cent.id == "centroid_window_short"
    assert "protected [1:208]" in m_cent.found[1] and "summed [1:657]" in m_cent.found[1]

    m_vxc, q_vxc = _legacy_message(
        "*** LORRAX SANITY FAILURE: H0 = kin_ion + V_H[exact, live G-space] is UNPHYSICAL — "
        "2 of 3300 (k,n) have an implied Vxc outside [-50, 2] eV "
        "(worst: k=0 n=257, Vxc=-64.009 eV).  eqp0/eqp1/eqp_g0w0 are NOT trustworthy."
    )
    assert not q_vxc and m_vxc.id == "implied_vxc_out_of_range"
    assert "ik = 1, band 258" in m_vxc.found[1]

    # 5. Full report narrative order, shifted k-grid (2 decimals), clean RESULTS, 5 meV rule.
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 2\ncompute_mode = tangential\nqp_solver = one_shot_dft\n"
                    "head_correction = full\nnumber_bands = 100\nnval = 20\nncond = 10\n")
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False,
                                       runtime_platform="CUDA", print_fn=lambda *a: None)
    ns = types.SimpleNamespace
    runtime = ns(process_index=0, process_count=16, facts={
        "process_count": 16, "n_nodes": 4, "n_devices": 16, "n_local_devices": 1,
        "device_kind": "NVIDIA A100-SXM4-40GB", "backend": "gpu", "ffi_platform": "CUDA",
        "mesh_shape": (4, 4),
        "device_memory": {"total": 42.4e9, "reservation": 35e9, "headroom": 7.4e9,
                          "budget": 31.47e9, "outside_max": 0.5e9},
        "threads": {"affinity": 32, "physical_cores": 16,
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    })
    sym = ns(Rinv_grid=np.array([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
             translations=np.zeros((2, 3)), active_symmetry_rows=np.arange(2, dtype=np.int32),
             trs_allowed=False, nk_tot=8, nk_red=4, q_irr_full_idx=np.arange(4),
             qe_symmetry_binding=ns(antiunitary=np.array([False, True])),
             qe_operation_antiunitary=np.array([False, True]))
    e_wfn = np.tile(np.linspace(-20.0, 20.0, 100) / 13.605693, (4, 1))
    e_wfn[:, 19] = -0.5 / 13.605693
    e_wfn[:, 20] = +0.5 / 13.605693
    trs_ref = ns(method="occupied-density-subspace", trs_basis="qe", trs_holds=False,
                 conclusive=True, trs_coverage=1.0, subspace_residual=0.2,
                 evidence_counts=(("broken", 1),))
    wfn = ns(kgrid=(2, 2, 2), shift=(0.5, 0.5, 0.5), kpoints=np.zeros((4, 3)),
             kweights=np.full(4, 0.25), energies=e_wfn, nspinor=2, nspin=1,
             backend="wfn_loader", fft_grid=(24, 24, 24), num_electrons=20.0,
             ngkmax=1000, trs_reference=trs_ref, density_symmetry=None,
             atomic_numbers=[24, 24, 53, 53, 53, 53, 53, 53])
    centroids = ns(n_rmu=200, orbit_closed=True,
                   closure=ns(n_sym=2, n_violating=0, n_centroids=200, closed=True,
                              worst_residual=0.0, worst_op=0))
    bs = ns(b0=0, b1=0, b2=20, b3=30, b4=100, b4_logical=100, b4_chi=100, b4_sigma=100)
    meta = ns(nk_tot=8, b_id_4_chi_user=100, n_rmu=200, n_rmu_padded=208, nspinor=2)
    out = tmp_path / "redesign.out"
    rep = GWProductionReport(str(out), runtime=runtime, debug=False, stdout=lambda *a, **k: None)
    rep.begin(input_file=str(deck))
    rep.devices(config=cfg)
    rep.settings_block(config=cfg, n_mu=200, n_q_irr=4, processes=16,
                       tensors_file=str(tmp_path / "tmp/isdf_tensors_200.h5"))
    rep.auxiliary_files(config=cfg, wfn=wfn, sym=sym, centroids=centroids,
                        zeta_ranges=((0, 30), (0, 100)))
    rep.wavefunctions(config=cfg, wfn=wfn, sym=sym, band_slices=bs, material_class="insulator")
    rep.sampling(wfn=wfn, sym=sym, centroids=centroids,
                 consequence="MPA chi0: ordered", show_grid_header=False)
    rep.bands(config=cfg, wfn=wfn, band_slices=bs, zeta_ranges=((0, 30), (0, 100)),
              centroids=centroids, meta=meta, material_class="insulator")
    rep.results(band_slices=bs, e_dft_ry=e_wfn[:, :30],
                e_qp_ry=e_wfn[:, :30] + np.where(np.arange(30) >= 20, 0.1, 0.0),
                config=cfg, sym=sym, wfn=wfn)
    rep.finish(wall=10.0)
    txt = out.read_text()
    assert "RESOURCES" in txt and "CPU cores" in txt and "  mesh " not in txt
    assert "PARAMETERS" in txt
    assert "broadening eta" in txt and "band_extrapolation" in txt
    assert "Sigma omega grid" not in txt
    # Internal numerical defaults stay behind verbose=True so the default preamble stays tight
    assert "zeta_rcond" not in txt and "degeneracy avg" not in txt and "artifact store" not in txt
    assert "INPUT FLAGS" not in txt
    assert "MPA sampling" not in txt
    assert txt.index("INPUT FILES") < txt.index("WAVEFUNCTIONS")
    assert "AUXILIARY INPUT FILES" not in txt
    param_pos = txt.index("PARAMETERS")
    assert txt.index("broadening eta", param_pos) < txt.index("band_extrapolation", param_pos)
    assert "shifted (0.50, 0.50, 0.50)" in txt
    assert "  bands            100\n" in txt
    assert "non-collinear two-component" in txt
    assert "  magnetic         yes\n" in txt
    assert "  electrons        20\n" in txt
    assert "insulator, DFT gap 1.000 eV" in txt
    assert "  time reversal    broken (magnetic)\n" in txt
    assert "centroid orbit" not in txt and "not a symmetry alone" not in txt
    assert "[1:30] x [1:100]" in txt and "protected x summed" in txt and "5 meV RMS Sigma_x rule ~" in txt
    assert "VBM (ik, band)" not in txt and "d_gap (eV)" in txt and "gap character" in txt
    assert "provenance" not in txt.lower()
    for ln in txt.splitlines():
        if set(ln) == {"-"}:
            assert len(ln) == blocks.WIDTH
        if str(tmp_path) not in ln:
            assert len(ln) <= blocks.WIDTH


def test_htransform_report_redesign_contracts(tmp_path):
    """End-to-end contract test for the redesigned htransform.out report."""
    from common import report_blocks as blocks, timing
    from runtime.run_session import RunSession
    from bandstructure.production_report import (
        HTransformProductionReport,
        clean_energy_source_text,
    )

    deck = tmp_path / "ht.in"
    deck.write_text("[cohsex]\nsys_dim = 2\nwfn_file = WFN.h5\ncentroids_file = c.txt\n"
                    "nval = 4\nncond = 4\n")
    (tmp_path / "c.txt").write_text("0.0 0.0 0.0\n")
    gal = tmp_path / "galerkin_dft.h5"
    gal.write_bytes(b"0" * 4096)
    ns = types.SimpleNamespace
    runtime = ns(process_index=0, process_count=4, facts={
        "process_count": 4, "n_nodes": 1, "n_devices": 4, "n_local_devices": 1,
        "device_kind": "NVIDIA A100-SXM4-40GB", "backend": "gpu",
        "device_memory": {"total": 42.4e9, "reservation": 35e9, "headroom": 7.4e9,
                          "budget": 31.47e9, "outside_max": 0.5e9},
        "threads": {"affinity": 16, "physical_cores": 16,
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    })
    sym = ns(Rinv_grid=np.array([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
             translations=np.zeros((2, 3)), active_symmetry_rows=np.arange(2, dtype=np.int32),
             trs_allowed=True, nk_tot=16, nk_red=4)
    e_wfn = np.tile(np.linspace(-10.0, 10.0, 20) / 13.605693, (4, 1))
    e_wfn[:, 3] = 0.0
    e_wfn[:, 4] = 1.5 / 13.605693
    wfn = ns(kgrid=(4, 4, 1), kgrid_shift=(0.0, 0.0, 0.0), kpoints=np.zeros((4, 3)),
             kweights=np.full(4, 0.25), energies=e_wfn, nspinor=2, nspin=1,
             fft_grid=(32, 32, 96), num_electrons=4.0, nelec=4, ngkmax=2000,
             trs_reference=None, density_symmetry=None)
    kpath = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    kpath_data = (kpath, np.array([0.0, 0.5, 1.0]), [0, 2], ["G", "M"], [0])
    args = ns(wfn_file=None, qp_rotations=None, eqp_file=None, guard_bands=4,
              a_band=None, color=[], velocity=None, moments_grid=None,
              output_file="bandstructure.dat")
    params = {"sys_dim": 2, "nval": 4, "ncond": 4, "htransform_qr_eps": 1e-3}
    esrc = clean_energy_source_text(wfn_path=str(tmp_path / "WFN.h5"))

    out = tmp_path / "htransform.out"
    with RunSession(runtime, "htransform", HTransformProductionReport, str(out), stages=()) as run:
        rep = run.report
        rep.begin(input_file=str(deck), output_file=str(tmp_path / "bandstructure.dat"),
                  energy_source=esrc)
        rep.devices(mesh_role="basis axes X x Y")
        rep.intro(
            input_file=str(deck), args=args, params=params, wfn=wfn, sym=sym,
            wfn_path=str(tmp_path / "WFN.h5"), energy_source=esrc,
            n_return_bands=8, guard_bands=4, kpath_data=kpath_data,
            fine_enabled=False, centroid_path=str(tmp_path / "c.txt"),
            basis_cache_path=str(gal), material_class="insulator",
        )
        with timing.manual_stage(1, 3, "Wavefunctions and Galerkin basis", name="htransform.setup") as st1:
            rep.setup_rows(
                centroid_file=str(tmp_path / "c.txt"),
                centroids=ns(n_rmu=200, source_n_rmu=200,
                             closure=ns(n_sym=2, n_violating=0, n_centroids=200, closed=True)),
                n_rmu=200,
                rank_record={"method": "kmeans_nodes", "nodes": 120, "centroids": 200,
                             "retained_rank": 240, "carried_rank": 240, "null_padding": 0,
                             "orbits": 60, "stacked_states": 192, "fit_seconds": 3.4,
                             "metric_eps": 1.2e-2, "zero_weight_nodes": 8},
                basis_state="written", basis_path=str(gal), elapsed_s=3.4,
            )
            st1.result("Galerkin basis (rank 240) ready on 16 coarse k")
        with timing.manual_stage(2, 3, "Hamiltonian interpolation f(H) along k path", name="htransform.transform") as st2:
            e_path = np.array([
                [-5.0, -3.0, -1.0, -1e-9, 1.5, 2.5, 3.5, 4.5],
                [-4.8, -2.8, -0.9, -0.2,  1.7, 2.6, 3.6, 4.6],
                [-4.5, -2.5, -0.8, -0.4,  1.9, 2.8, 3.8, 4.8],
            ]) / 13.605693
            res = {
                "band_start": 0, "nb_keep": 8, "nb_fit": 12,
                "energies_sorted": e_path, "kpath_data": kpath_data,
                "f_transform": {"scale_band_local": 11, "shoulder_band_local": 11,
                                "a_ry": 1.0, "n": 3.0, "shift_ry": 0.9},
                "coincident_path_indices": np.array([0, 2]),
                "coincident_max_abs_ry": 1e-7, "coincident_rms_ry": 5e-8,
                "energy_zero": "VBM",
            }
            rep.transform_rows(
                result=res,
                quality_record={"outer_shell_l2_fraction": 0.012, "outer_shell_max_over_r0": 0.004,
                                "row_isometry_max": 1.5e-14, "locality_wall_seconds": 0.05},
                fH_elapsed_s=0.9, path_elapsed_s=1.4,
            )
            st2.result("8 bands interpolated along 3 k-path points")
        rep.results(result=res, enk_sigma_ry=e_wfn[:, :12].T, n_val=4,
                    energy_source=esrc, written="bandstructure.dat")
        rep.timings([
            {"name": "htransform.imports", "inclusive": 1.0},
            {"name": "ht.wfn_read", "inclusive": 2.1, "peak_self": 1.2e9},
            {"name": "ht.galerkin_fit", "inclusive": 1.3, "peak_self": 1.0e9},
            {"name": "ht.build_fH_R", "inclusive": 0.9, "peak_self": 0.8e9},
            {"name": "ht.ws_code_table", "inclusive": 0.4, "peak_self": 0.5e9},
            {"name": "ht.kpath_prep", "inclusive": 0.6, "peak_self": 1.5e9},
            {"name": "ht.kpath_loop", "inclusive": 0.4, "peak_self": 1.1e9},
            {"name": "ht.post_kpath", "inclusive": 0.1, "peak_self": 0.4e9},
        ], wall=7.0)
        rep.finish(wall=7.0)

    ht_txt = out.read_text()
    for must in (
        "RESOURCES", "METHOD", "PARAMETERS",
        "WAVEFUNCTIONS (WFN.h5)", "MEMORY PLAN", "SYMMETRY", "BANDS",
        "DFT band interpolation, H-transform (Wu et al., 2025)",
        "dimensionality   2D slab", "G-M (3 k-points)",
        "Wrote galerkin_dft.h5", "point selection", "basis fit", "98.80% fidelity",
        "Built real-space transformed Hamiltonian f(H)_R",
        "Interpolated 8 bands along G-M (3 k-points)",
        "path band gap    1.5000 eV", "[1:8] returned, [1:12] fitted (4 guard)",
        "read wavefunctions", "Galerkin basis fit",
        "Hamiltonian f(H) interpolation", "real-space f(H)_R",
        "Wigner-Seitz pair table", "k-path route setup",
        "Fourier interp. & eigensolve", "Newton inversion",
    ):
        assert must in ht_txt, f"missing {must!r} in:\n{ht_txt}"
    param_pos = ht_txt.index("PARAMETERS")
    assert ht_txt.index("kpath", param_pos) < ht_txt.index("bands", param_pos) < ht_txt.index("eqp_corrections", param_pos)
    # Untouched internal defaults & INPUT FLAGS stay behind verbose=True so default preamble stays tight
    assert "INPUT FLAGS" not in ht_txt
    assert "guard_bands" not in ht_txt and "subspace eigh" not in ht_txt and "Newton inv tol" not in ht_txt
    assert "INPUT FILES" in ht_txt
    assert ht_txt.index("INPUT FILES") < ht_txt.index("WAVEFUNCTIONS")
    assert "K POINTS (IBZ" not in ht_txt
    assert "AUXILIARY INPUT FILES" not in ht_txt
    assert "ELECTRONIC STRUCTURE" not in ht_txt
    assert "energy source" not in ht_txt.lower()
    assert "quadrature fit" not in ht_txt.lower()
    assert "good)" not in ht_txt and "acceptable)" not in ht_txt
    assert "Wavefunctions & Galerkin" not in ht_txt
    assert "nodal" not in ht_txt.lower()
    assert "provenance" not in ht_txt.lower()
    assert "nodes" not in ht_txt.lower()
    assert "-0.0000" not in ht_txt
    assert "  mesh " not in ht_txt
    for ln in ht_txt.splitlines():
        if set(ln) == {"-"}:
            assert len(ln) == blocks.WIDTH
        if str(tmp_path) not in ln:
            assert len(ln) <= blocks.WIDTH


# ==========================================================================
# Source: tests/test_network_env_multinode.py
# ==========================================================================
import os

import pytest

from runtime import network_env as ne

FRONTIER = ne.site_profile({"LORRAX_SITE_PROFILE": "frontier"})
PERLMUTTER = ne.site_profile({"LORRAX_SITE_PROFILE": "perlmutter"})
FRONTIER_ENV = FRONTIER["rccl"]["env"]
PERLMUTTER_ENV = PERLMUTTER["nccl"]["env"]

SITE = {"frontier": {"LMOD_SYSTEM_NAME": "frontier"},
        "perlmutter": {"NERSC_HOST": "perlmutter"},
        "none": {}}
LEG = {"rocm": {"JAX_PLATFORMS": "rocm,cpu"},
       "cuda": {"JAX_PLATFORMS": "cuda,cpu"},
       "cpu": {"JAX_PLATFORMS": "cpu"}}
STEP = {"1node": {"SLURM_STEP_NUM_NODES": "1"},
        # no_vni is Perlmutter's step network; Frontier's profile names none.
        "2node": {"SLURM_STEP_NUM_NODES": "2", "SLURM_NETWORK": "no_vni"},
        "unknown": {}}
TRANSPORT = {"none": {},
             "net": {"NCCL_NET": "AWS Libfabric"},
             "plugin": {"NCCL_NET_PLUGIN": "/opt/site/lib/libnet-plugin.so"}}
#: Frontier's launch_libraries (libhsa-runtime64.so) resolve through this path; is_file is stubbed.
LAUNCH = {"LD_LIBRARY_PATH": "/shim"}
def env_of(site, leg, step, transport, **extra):
    return {**SITE[site], **LEG[leg], **STEP[step], **TRANSPORT[transport], **LAUNCH, **extra}


def plan(env, *, is_file=lambda path: True, cxi=False):
    return ne.plan_network_environment(env, is_file=is_file, cxi=cxi)


# --- the decision matrix -----------------------------------------------------
# (site, leg, step, transport) -> (policy, applied, mpi_before_collectives)
# applied: "site" = every key of the site's section env; "fabric" = those keys except the
# transport choice (NCCL_NET, NCCL_NET_PLUGIN), which the caller made; {} = nothing.
# mpi: True/False = recorded; None = not recorded (no profile section applies).
MATRIX = [
    # Frontier, ROCm: the profile on a multi-node step; its start-up requirements under any transport.
    ("frontier", "rocm", "2node", "none", "frontier profile", "site", True),
    ("frontier", "rocm", "2node", "net", "explicit transport", "fabric", True),
    ("frontier", "rocm", "2node", "plugin", "explicit transport", "fabric", True),
    ("frontier", "rocm", "1node", "none", "unchanged", {}, None),
    ("frontier", "rocm", "1node", "plugin", "explicit transport", {}, None),
    ("frontier", "rocm", "unknown", "none", "unchanged", {}, None),
    # Frontier's profile has no [nccl]: a CUDA leg there gets no profile.
    ("frontier", "cuda", "2node", "none", "unchanged", {}, None),
    ("frontier", "cpu", "2node", "none", "no device collectives", {}, None),
    # Perlmutter, CUDA: the profile on a multi-node step; no MPI-first requirement.
    ("perlmutter", "cuda", "2node", "none", "perlmutter profile", "site", False),
    ("perlmutter", "cuda", "2node", "net", "explicit transport", "fabric", False),
    ("perlmutter", "cuda", "2node", "plugin", "explicit transport", "fabric", False),
    ("perlmutter", "cuda", "1node", "none", "unchanged", {}, None),
    ("perlmutter", "cuda", "unknown", "none", "unchanged", {}, None),
    ("perlmutter", "rocm", "2node", "none", "unchanged", {}, None),
    ("perlmutter", "cpu", "2node", "none", "no device collectives", {}, None),
    # No profile and no CXI NICs: the library's own policy.
    ("none", "cuda", "2node", "none", "unchanged", {}, None),
    ("none", "rocm", "2node", "none", "unchanged", {}, None),
    ("none", "cuda", "2node", "net", "explicit transport", {}, None),
]


@pytest.mark.parametrize("site, leg, step, transport, policy, applied, mpi", MATRIX,
                         ids=["-".join(row[:4]) for row in MATRIX])
def test_decision_matrix(site, leg, step, transport, policy, applied, mpi):
    result = plan(env_of(site, leg, step, transport))
    assert result["policy"] == policy
    site_env = {"frontier": FRONTIER_ENV, "perlmutter": PERLMUTTER_ENV}.get(site, {})
    want = (site_env if applied == "site" else
            {k: v for k, v in site_env.items() if k not in ("NCCL_NET", "NCCL_NET_PLUGIN")}
            if applied == "fabric" else applied)
    assert result["applied"] == want
    assert result.get("mpi_before_collectives") == mpi
    if leg != "cpu":
        assert result["library"] == {"rocm": "RCCL", "cuda": "NCCL"}[leg]


# --- topology: the STEP, never the allocation --------------------------------

# --- refusals, caller exports, site selection --------------------------------

@pytest.mark.parametrize("transport", TRANSPORT)
def test_step_network_required_with_any_transport(transport):
    env = env_of("perlmutter", "cuda", "2node", transport)
    del env["SLURM_NETWORK"]
    with pytest.raises(RuntimeError, match="MPI/OFI endpoint initialization"):
        plan(env)
    # The requirement is a token, not a substring, and may be combined with
    # other Slurm network options. Explicit transports obey the same rule.
    env["SLURM_NETWORK"] = "no_vni_extra"
    with pytest.raises(RuntimeError, match="before srun"):
        plan(env)
    env["SLURM_NETWORK"] = "no_vni,job_vni"
    assert plan(env)["multi_node"] is True

# --- start-up application ----------------------------------------------------

@pytest.fixture
def fresh(monkeypatch):
    """A clean process environment for configure_gpu_network, host probes stubbed;
    ``setup(**env)`` may be called again to start a scenario from scratch."""
    real = ne.plan_network_environment
    monkeypatch.setattr(ne, "plan_network_environment",
                        lambda env, **kw: real(env, is_file=lambda path: True, cxi=False, **kw))
    said = []

    def setup(**env):
        for name in list(os.environ):
            if name.startswith(("NCCL_", "FI_", "SLURM_", "OMPI_", "HSA_FORCE")) or name in (
                    "LMOD_SYSTEM_NAME", "NERSC_HOST", "LORRAX_SITE_PROFILE", "JAX_PLATFORMS"):
                monkeypatch.delenv(name)
        monkeypatch.setattr(ne, "_configuration", None)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return said
    return setup


# ==========================================================================
# Source: tests/test_perf_check.py
# ==========================================================================
import importlib.util
import struct
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "perf_check", Path(__file__).resolve().parents[2] / "scripts" / "perf_check.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def _fatbin(entries):
    body = b""
    for kind, arch in entries:
        payload = b"\0" * 16
        head = struct.pack("<HHIQ", kind, 0x101, 64, len(payload)) + b"\0" * 12
        head += struct.pack("<I", arch) + b"\0" * (64 - 32)
        body += head + payload
    return struct.pack("<IHHQ", pc.FATBIN_MAGIC, 1, 16, len(body)) + body


def test_fatbin_kinds_and_arches():
    assert pc.parse_fatbin(_fatbin([(2, 80), (2, 90), (1, 90)])) == [
        ("sass", 80), ("sass", 90), ("ptx", 90)]


def _rank(rank, mask, omp, phys_of=lambda c: c % 64, host="nid1"):
    cores = {phys_of(c) for c in mask}
    return {"rank": rank, "binding": {
        "host": host, "mask": list(mask), "logical": len(mask), "physical": len(cores),
        "numa": [0], "OMP_NUM_THREADS": omp, "OPENBLAS_NUM_THREADS": None,
        "MKL_NUM_THREADS": None}, "bench_cold": {}}


def test_binding_clone_shape_passes():
    # -c 16 --threads-per-core=1, OMP_NUM_THREADS=14: 16 distinct cores per rank
    ranks = [_rank(r, range(16 * r, 16 * r + 16), "14") for r in range(4)]
    j = pc.judge_binding(ranks)
    assert not j["fails"] and not j["warns"], j


def test_binding_docs_line_without_omp_is_flagged():
    # the docs srun line: 32 CPUs = 16 cores + their SMT siblings, OMP unset
    ranks = [_rank(r, [*range(16 * r, 16 * r + 16), *range(64 + 16 * r, 64 + 16 * r + 16)], None)
             for r in range(4)]
    j = pc.judge_binding(ranks)
    flagged = j["fails"] if pc.SMT_TEAM_SEVERITY == "FAIL" else j["warns"]
    assert any(f.startswith("ranks 0,1,2,3: oversubscription: a 32-thread OpenMP team on 16 physical")
               for f in flagged), j


def test_binding_overlap_and_omp_256_fail():
    ranks = [_rank(r, range(128), "256") for r in range(2)]
    j = pc.judge_binding(ranks)
    assert any("share CPUs" in f for f in j["fails"])
    assert any("256-thread OpenMP team on 128 CPUs" in f for f in j["fails"])


def test_reference_threshold():
    ref = {"compile_cold_s": 20.0, "gemm_tflops": 18.0}
    assert pc.vs_ref("compile_cold_s", 22.9, ref)[0] == "PASS"
    assert pc.vs_ref("compile_cold_s", 23.5, ref)[0] == "FAIL"
    assert pc.vs_ref("gemm_tflops", 15.0, ref, higher_better=True)[0] == "FAIL"
    assert pc.vs_ref("fft_ms", 3.0, ref)[0] == "INFO"


def test_slow_cache_root_and_launch_fixes():
    # a cache tree on a DVS home: FAIL naming the knob; Lustre scratch: no line
    slow = {"cubin": {"path": "/home/u/.cache/lorrax/kconv_mathdx", "fstype": "dvs", "mount": "/home",
                      "open": {"n": 5, "median_ms": 9.0}, "miss": {"n": 20, "total_s": 0.06}}}
    fast = {"cubin": {**slow["cubin"], "fstype": "lustre", "open": {"n": 5, "median_ms": 0.2},
                      "miss": {"n": 20, "total_s": 0.002}}}
    st, lines = pc.judge_cache_latency([fast, slow])
    assert st == "FAIL" and "LORRAX_CACHE_ROOT" in lines[0] and "/home/u/.cache/lorrax" in lines[0], lines
    assert pc.judge_cache_latency([fast])[0] == "PASS"
    # a slow tree launched without lorrax-run on an image install: the fix is lorrax-run
    assert "launch with lorrax-run" in pc.stage_fix({"lorrax_run": "/p/bin/lorrax-run"})
    assert "shared copy" in pc.stage_fix({"image_root": "/tmp/lorrax-u/rt-x", "image_fs": {"fstype": "lustre"}})


def test_second_process_miss_fails():
    ranks = [{"rank": 0, "bench_warm": {"cache_stats": {"enabled": True, "probes": 12,
                                                         "hits": 9, "compiles": 3}}}]
    assert pc.judge_caches({}, ranks)["status"] == "FAIL"


def test_nvrtc_bands_and_private_probe_cache(tmp_path, monkeypatch):
    # node-to-node NVRTC spread on fast installs (7.26 s vs 5.83 s, 1.25x) passes; the module
    # on DVS (16.5 s, 2.83x; 32.6 s, 5.6x) fails; in between warns
    ref = {"nvrtc_s": 5.83}
    assert pc.vs_ref("nvrtc_s", 7.26, ref)[0] == "PASS"
    assert pc.vs_ref("nvrtc_s", 10.0, ref)[0] == "WARN"
    assert pc.vs_ref("nvrtc_s", 16.5, ref)[0] == "FAIL"
    # the probe's image cache is private even when the user exports LORRAX_CACHE_ROOT
    monkeypatch.setenv("LORRAX_CACHE_ROOT", "/users/store")
    env = pc.probe_env(tmp_path, 0)
    assert env["LORRAX_CACHE_ROOT"].startswith(str(tmp_path))
    assert env["SCRATCH"].startswith(str(tmp_path))

def test_context_schedulers_and_workstation():
    none = lambda c: None                                   # no scheduler command on PATH
    ws = pc.context({}, none, "GPUtop")
    assert ws["in_step"] and ws["workstation"] and ws["nranks"] == 1
    mpi = pc.context({"OMPI_COMM_WORLD_RANK": "1", "OMPI_COMM_WORLD_SIZE": "2", "PMIX_NAMESPACE": "7"},
                     none, "GPUtop")
    assert mpi["in_step"] and (mpi["rank"], mpi["nranks"], mpi["launcher"]) == (1, 2, "ompi")
    assert pc.context({}, none, "login21")["in_step"] is False          # login host
    assert pc.context({}, lambda c: "/usr/bin/" + c, "nid001")["in_step"] is False   # scheduler, no job
    assert pc.context({"PBS_JOBID": "1.pbs"}, none, "x3001c0s1b0n0")["in_step"]
    assert not pc.context({"LSB_JOBID": "5"}, none, "batch1")["in_step"]           # launch node
    assert pc.context({"LSB_JOBID": "5", "JSM_NAMESPACE_RANK": "0"}, none, "h01")["in_step"]
    assert pc.context({"FLUX_JOB_ID": "f1", "FLUX_TASK_RANK": "0"}, none, "n1")["in_step"]
    sl = {"SLURM_JOB_ID": "9"}
    assert not pc.context(sl, none, "nid1")["in_step"]
    assert pc.context({**sl, "SLURM_STEP_ID": "0", "SLURM_PROCID": "0"}, none, "nid1")["launch_id"] == "9.0"


def _open(groups):
    stats = {g: {"n": n, "median_ms": ms} for g, (ms, n) in groups.items()}
    allv = {"n": sum(n for _, n in groups.values()),
            "median_ms": sorted(ms for ms, n in groups.values() for _ in range(n))[
                sum(n for _, n in groups.values()) // 2]}
    return {"passes": [{"all": allv, **stats}, {"all": allv, **stats}],
            "groups": {g: {"example": f"/x/{g}/f", "fstype": "9p" if g == "source" else "ext4",
                           "mount": "/mnt/c" if g == "source" else "/"} for g in groups}}


def test_filesystem_per_group_and_ld_warn():
    # W: the source tree on 9p (1.47 ms) with the venv on ext4: the overall median stays fast
    o = _open({"site-packages": (0.002, 120), "cuda headers": (0.002, 120), "source": (1.47, 120)})
    c = pc.judge_filesystem({}, [o], [], {}, [])
    assert c["status"] == "FAIL" and "the source files take 1.47 ms" in c["why"][0] and "/mnt/c" in c["why"][0]
    # an LD_LIBRARY_PATH entry at 0.64 ms per failed lookup (9p) warns
    lk = {"LD_LIBRARY_PATH": [{"dir": "/mnt/c/lib", "n": 20, "total_s": 0.0128, "fstype": "9p"}]}
    st, lines = pc.judge_lookups([lk])
    assert st == "WARN" and "/mnt/c/lib" in lines[0]


def test_verdict_quotes_the_failing_cache_line():
    # W: 2 caches FAILed on the store probe, but the VERDICT quoted the passing latency line
    fast = {"cubin": {"path": "/c/kconv_mathdx", "fstype": "ext4", "mount": "/",
                      "open": {"n": 5, "median_ms": 0.001}, "miss": {"n": 20, "total_s": 0.00002}}}
    ranks = [{"rank": 0, "cache_latency": fast, "store_probe": {"error": "FfiLibraryNotBuilt: x"}}]
    c = pc.judge_caches({}, ranks)
    assert c["status"] == "FAIL" and not c["lines"][0].startswith("cubin store probe failed")
    text = pc.report("FAIL", [c], {"gpu": True}, {"host": "h", "nranks": 1}, 1.0)
    assert "2 caches: cubin store probe failed" in text.split("VERDICT")[1], text


# ==========================================================================
# Source: tests/test_perlmutter_cpu_mpi_provenance.py
# ==========================================================================
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).parents[2]
CPU_FILES = ('build_mpiwrapper.sh', 'cpu_mpi_env.sh', 'cpu_mpi_config.sh')
DEFAULTS = ('LORRAX_MPIWRAPPER_ROOT_DEFAULT', 'LORRAX_MPIWRAPPER_PREFIX_DEFAULT',
            'LORRAX_MPIWRAPPER_COMMIT_DEFAULT', 'LORRAX_MPIWRAPPER_ABI_DEFAULT',
            'LORRAX_PM_PRGENV_DEFAULT', 'LORRAX_PM_MPICH_DEFAULT', 'LORRAX_PM_CMAKE_DEFAULT')


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_env():
    return {key: value for key, value in os.environ.items()
            if not key.startswith(('LORRAX_', 'JAX_', 'SLURM_', 'MPICH_', 'MPIR_'))
            and key not in ('MPITRAMPOLINE_LIB', 'LD_PRELOAD', 'PYTHONPATH', 'BASH_ENV')}


def _fixture(tmp_path):
    checkout = tmp_path/'checkout with spaces'
    config = checkout/'config/perlmutter'
    config.mkdir(parents=True)
    for name in CPU_FILES:
        shutil.copy2(ROOT/'config/perlmutter'/name, config/name)
    gate = checkout/'src/ffi/cpp/gate_one_mpi.sh'
    gate.parent.mkdir(parents=True)
    shutil.copy2(ROOT/'src/ffi/cpp/gate_one_mpi.sh', gate)
    release = tmp_path/'immutable adapter'
    (release/'lib64').mkdir(parents=True)
    so = release/'lib64/libmpiwrapper.so'
    so.write_bytes(b'fixture artifact; never loaded as a shared library\n')
    manifest = release/'build-manifest.txt'
    manifest.write_text('\n'.join((
        'source_commit=966f4231c96153a08295fc7d0bcbd65e916a73fd',
        'mpiabi_version=2.10.0', 'source_modified=false', 'lorrax_recipe_dirty=false',
        'cray_mpich_version=9.0.1', f'artifact_sha256={_sha(so)}',
        f'builder_sha256={_sha(config/CPU_FILES[0])}',
        f'prelude_sha256={_sha(config/CPU_FILES[1])}',
        f'cpu_mpi_config_sha256={_sha(config/CPU_FILES[2])}',
        f'one_mpi_gate_sha256={_sha(gate)}'))+'\n')
    for file in (so, manifest):
        file.chmod(0o444)
    (release/'lib64').chmod(0o555)
    release.chmod(0o555)
    env = _clean_env()
    env.update(LORRAX_MPIWRAPPER_SO=str(so),
               LORRAX_MPI_INIT_FIRST='test stops after provenance before transport')
    return checkout, config, gate, so, manifest, env


def _prelude(config, env):
    return subprocess.run(['bash', '--noprofile', '--norc', '-c', '. "$1"',
                           'bash', str(config/'cpu_mpi_env.sh')],
                          env=env, text=True, capture_output=True)


def _passed_provenance(result):
    assert result.returncode == 2
    assert 'stale Frontera MPI overlay/lifecycle controls' in result.stderr, result.stderr
    assert 'provenance/toolchain/recipe check failed' not in result.stderr


def test_install_and_cpu_recipe_share_unchanged_defaults():
    expected = (str(Path.home()/'software/lorrax_mpiwrapper_cray'),
                str(Path.home()/'software/lorrax_mpiwrapper_cray/current'),
                '966f4231c96153a08295fc7d0bcbd65e916a73fd', '2.10.0',
                'PrgEnv-gnu/8.6.0', 'cray-mpich/9.0.1', 'cmake/3.30.2')
    body = '. "$1"; printf "%s\\n" ' + ' '.join(f'"${{{name}}}"' for name in DEFAULTS)
    result = subprocess.run(['bash', '--noprofile', '--norc', '-c', body, 'bash',
                             str(ROOT/'config/perlmutter/cpu_mpi_config.sh')],
                            env=_clean_env(), text=True, capture_output=True, check=True)
    assert tuple(result.stdout.splitlines()) == expected


def test_gpu_only_site_edits_do_not_change_cpu_provenance_or_builder_input(tmp_path):
    checkout, config, gate, so, manifest, env = _fixture(tmp_path)
    _passed_provenance(_prelude(config, env))
    gpu_env = config/'gpu_env.sh'
    shutil.copy2(ROOT/'config/perlmutter/gpu_env.sh', gpu_env)
    gpu_env.write_text(gpu_env.read_text()
                       + '\necho UNRELATED_GPU_ENV_SOURCED >&2\nreturn 93\n')
    _passed_provenance(_prelude(config, env))
    # The real builder rejects this argument before any candidate/root write;
    # a GPU-env dependency would instead execute the poison above.
    result = subprocess.run(['bash', str(config/'build_mpiwrapper.sh'), '--not-an-option'],
                            env=_clean_env(), text=True, capture_output=True)
    assert result.returncode == 2 and 'unknown argument' in result.stderr, result.stderr
    assert 'UNRELATED_GPU_ENV_SOURCED' not in result.stderr


def test_relevant_changes_and_untracked_manifests_still_refuse(tmp_path):
    for changed in ('config', 'builder', 'prelude', 'gate', 'artifact', 'abi', 'source',
                    'upstream_dirty', 'recipe_dirty', 'mpich', 'missing_cpu_hash', 'writable'):
        checkout, config, gate, so, manifest, env = _fixture(tmp_path/changed)
        files = dict(config=config/'cpu_mpi_config.sh', builder=config/'build_mpiwrapper.sh',
                     prelude=config/'cpu_mpi_env.sh', gate=gate, artifact=so)
        if changed in files:
            file = files[changed]
            file.chmod(0o644)
            file.write_bytes(file.read_bytes()+b'\n# modified recipe/artifact\n')
            if file == so:
                file.chmod(0o444)
        elif changed == 'writable':
            so.chmod(0o644)
        else:
            replacements = dict(abi=('mpiabi_version=2.10.0', 'mpiabi_version=2.9.0'),
                source=('source_commit=966f4231c96153a08295fc7d0bcbd65e916a73fd', 'source_commit=wrong'),
                upstream_dirty=('source_modified=false', 'source_modified=true'),
                recipe_dirty=('lorrax_recipe_dirty=false', 'lorrax_recipe_dirty=true'),
                mpich=('cray_mpich_version=9.0.1', 'cray_mpich_version=9.0.0'),
                missing_cpu_hash=('cpu_mpi_config_sha256=', 'site_config_sha256='))
            before, after = replacements[changed]
            manifest.chmod(0o644)
            manifest.write_text(manifest.read_text().replace(before, after))
            manifest.chmod(0o444)
        result = _prelude(config, env)
        assert result.returncode == 2, (changed, result.stderr)
        want = 'adapter release is writable' if changed == 'writable' else 'provenance/toolchain/recipe check failed'
        assert want in result.stderr, (changed, result.stderr)
        if changed != 'writable':
            assert 'Rebuild with config/perlmutter/build_mpiwrapper.sh.' in result.stderr
        assert 'stale Frontera MPI overlay/lifecycle controls' not in result.stderr


# ==========================================================================
# Source: tests/test_perlmutter_launch_environment.py
# ==========================================================================
from pathlib import Path
import os
import shutil
import subprocess

import pytest

ROOT__perlmutter_launch_environment = Path(__file__).resolve().parents[2]
STEPS = [
    ('login', {}, False),
    ('allocation', {'SLURM_JOB_ID': '123', 'SLURM_JOB_NUM_NODES': '4'}, False),
    ('batch', {'SLURM_STEP_ID': 'batch'}, False),
    ('extern', {'SLURM_STEP_ID': 'extern'}, False),
    ('interactive', {'SLURM_STEP_ID': 'interactive'}, False),
    ('first-step', {'SLURM_STEP_ID': '0'}, True),
    ('later-step', {'SLURM_STEP_ID': '42'}, True),
    ('legacy-first', {'SLURM_STEPID': '0'}, True),
    ('legacy-later', {'SLURM_STEPID': '42'}, True),
    ('mixed-alias', {'SLURM_STEP_ID': 'batch', 'SLURM_STEPID': '3'}, True),
    ('mixed-modern', {'SLURM_STEP_ID': '3', 'SLURM_STEPID': 'batch'}, True),
]


def launch_env(step_env, network):
    """Isolate the subprocess from the parent test runner's launch context."""
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('SLURM_'):
            env.pop(key)
    env.update(step_env)
    if network is not None:
        env['SLURM_NETWORK'] = network
    return env


def assert_network(stdout, expected):
    assert stdout == ('\n\n' if expected is None else 'x\n'+expected+'\n')


@pytest.mark.parametrize('label,step_env,active', STEPS, ids=[x[0] for x in STEPS])
@pytest.mark.parametrize('network', [None, '', 'job_vni', 'no_vni,tcs=LOW_LATENCY'])
def test_gpu_setup_before_srun(tmp_path, label, step_env, active, network):
    env = launch_env(step_env, network)
    # This setup test does not probe the CUDA wheel or create a cudart shim.
    python = tmp_path/'venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nexit 0\n')
    python.chmod(0o755)
    env.update(VIRTUAL_ENV=str(python.parent.parent), SCRATCH=str(tmp_path))
    result = subprocess.run([
        'bash', '--noprofile', '--norc', '-c',
        'source "$1"; source "$1"; printf "%s\\n" "${SLURM_NETWORK+x}" "${SLURM_NETWORK-}"',
        'bash', str(ROOT__perlmutter_launch_environment/'config/perlmutter/gpu_env.sh')],
        env=env, text=True, capture_output=True, check=True)
    expected = network if network is not None or active else 'no_vni'
    assert_network(result.stdout, expected)


@pytest.mark.parametrize('label,step_env,active', STEPS, ids=[x[0] for x in STEPS])
@pytest.mark.parametrize('network', [None, '', 'job_vni', 'no_vni,tcs=LOW_LATENCY'])
@pytest.mark.parametrize('module_path', [
    'config/perlmutter/module/image_module.lua.in'])
def test_module_setup_before_srun(label, step_env, active, network, module_path):
    lua = shutil.which('lua')
    if not lua:
        pytest.skip('Lua interpreter is unavailable')
    # Lmod capability declarations are irrelevant here. Execute the actual
    # descriptor's Lua control flow and observe only its environment effects.
    program = r'''
local assigned = {}
help = function() end
whatis = function() end
family = function() end
depends_on = function() end
prepend_path = function() end
pathJoin = function(...) return table.concat({...}, "/") end
myFileName = function() return arg[1] end
setenv = function(name, value) assigned[name] = value end
pushenv = setenv
dofile(arg[1])
local value = assigned["SLURM_NETWORK"]
if value == nil then value = os.getenv("SLURM_NETWORK") end
io.write(value == nil and "" or "x", "\n", value or "", "\n")
'''
    result = subprocess.run([lua, '-', str(ROOT__perlmutter_launch_environment/module_path)],
        input=program, env=launch_env(step_env, network),
        text=True, capture_output=True, check=True)
    expected = network if network is not None or active else 'no_vni'
    assert_network(result.stdout, expected)


@pytest.mark.parametrize('step', [None, 'batch', '0'])
@pytest.mark.parametrize('network', [None, '', 'job_vni'])
def test_lmod_unload_restores_network_choice(tmp_path, step, network):
    lmod = os.environ.get('LMOD_CMD')
    if not lmod or not os.access(lmod, os.X_OK):
        pytest.skip('Lmod is unavailable')
    mod_dir = tmp_path / 'modulefiles' / 'lorrax'
    mod_dir.mkdir(parents=True)
    src = (ROOT__perlmutter_launch_environment / 'config/perlmutter/module/image_module.lua.in').read_text()
    (mod_dir / 'test.lua').write_text(
        src.replace('@PREFIX@', str(tmp_path / 'prefix'))
           .replace('@REF8@', '00000000')
    )
    env = launch_env({} if step is None else {'SLURM_STEP_ID': step}, network)
    # A fresh module state in the child avoids inheriting a loaded installation.
    for name in list(env):
        if name.startswith('_ModuleTable') or name in (
                'LOADEDMODULES', '_LMFILES_', 'LMOD_FAMILY_LORRAX'):
            env.pop(name)
    program = r'''
eval "$("$2" bash use "$1")"
eval "$("$2" bash load lorrax/test)"
printf '%s\n' "${SLURM_NETWORK+x}" "${SLURM_NETWORK-}"
eval "$("$2" bash unload lorrax/test)"
printf '%s\n' "${SLURM_NETWORK+x}" "${SLURM_NETWORK-}"
'''
    result = subprocess.run(['bash', '--noprofile', '--norc', '-c', program,
        'bash', str(tmp_path / 'modulefiles'), lmod], env=env, text=True, capture_output=True, check=True)
    loaded = network if network is not None or step == '0' else 'no_vni'
    def record(value):
        return '\n\n' if value is None else 'x\n'+value+'\n'
    assert result.stdout == record(loaded)+record(network)


# ==========================================================================
# Source: tests/test_pjrt_log_filter.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

from runtime.pjrt_log_filter import ExactPjrtNoticeFilter, clean_shutdown_step

_TRACE = (b"=== Source Location Trace: === \n"
          b"external/xla+/xla/tsl/distributed_runtime/rpc/grpc_util.h:89\n"
          b"\n")
_CONTEXT = (b"Additional GRPC error information from remote target coordination_service "
            b"while calling /xla.coordination.CoordinationService/WatchTasks:\n")
_REFUSED = (b"failed to connect to all addresses; last error: UNKNOWN: "
            b"ipv4:128.55.69.36:63993: Failed to connect to remote host: Connection refused")
CANCELLED = (b"W1023 20:04:22.947271  987344 pjrt_client.cc:1620] WatchTasksAsync failed for "
             b"task 0: CANCELLED: CANCELLED\n" + _CONTEXT
             + b":CANCELLED:CANCELLED [type.googleapis.com/tensorflow.DerivedStatus='']\n" + _TRACE)
REFUSED = (b"W1023 20:04:23.948099  987343 pjrt_client.cc:1620] WatchTasksAsync failed for "
           b"task 1: UNAVAILABLE: " + _REFUSED + b"\n" + _CONTEXT
           + b":UNAVAILABLE:" + _REFUSED + b"\n" + _TRACE)
_LEGACY_CONTEXT = (b"Additional GRPC error information from remote target coordination_service "
                   b"while calling /tensorflow.CoordinationService/WatchJobState:\n")
LEGACY_CANCELLED = (
    b"W1024 06:24:22.656981  678478 pjrt_client.cc:1604] WatchJobStateAsync failed for "
    b"task 1: CANCELLED: CANCELLED\n" + _LEGACY_CONTEXT
    + b":UNKNOWN:Error received from peer  {grpc_message:\"CANCELLED\", grpc_status:1}"
    + b" [type.googleapis.com/tensorflow.DerivedStatus='']\n")
LEGACY_REFUSED = (
    b"W1024 06:24:23.656981  678478 pjrt_client.cc:1604] WatchJobStateAsync failed for "
    b"task 1: UNAVAILABLE: " + _REFUSED + b"\n" + _LEGACY_CONTEXT
    + b':UNKNOWN:Error received from peer  {grpc_status:14, grpc_message:"' + _REFUSED + b'"}\n')
RECEIPTS = (CANCELLED, REFUSED, LEGACY_CANCELLED, LEGACY_REFUSED,
            LEGACY_CANCELLED.replace(b" [type.googleapis.com/tensorflow.DerivedStatus='']", b""))


def _run(before, after):
    """Feed ``before``, open the shutdown gate, feed ``after``; return what got through."""
    with tempfile.TemporaryFile() as sink:
        f = ExactPjrtNoticeFilter(target_fd=sink.fileno())
        f.start()
        os.write(sink.fileno(), before)
        f.stop()                       # drain ``before`` through the closed gate
        f.start()
        f.begin_clean_shutdown()
        os.write(sink.fileno(), after)
        f.stop()
        sink.seek(0)
        return sink.read(), f.suppressed


def test_every_line_of_supported_receipts_is_recognized():
    for block in RECEIPTS:
        state = False
        for line in block.splitlines(keepends=True):
            suppress, state = clean_shutdown_step(line, state)
            assert suppress, line
        assert not state


def test_receipts_after_the_gate_are_dropped_and_nothing_else():
    tail = b"rank-0 report line\n\nnext line\n"
    receipts = b"".join(RECEIPTS) * 3
    out, dropped = _run(b"", receipts + tail)
    assert out == tail
    assert dropped == len(receipts.splitlines())


def test_receipts_before_the_gate_are_forwarded():
    receipts = b"".join(RECEIPTS)
    out, dropped = _run(receipts, b"")
    assert out == receipts and dropped == 0


def test_trace_and_blank_lines_outside_a_receipt_are_forwarded():
    stray = _TRACE + b"\n" + _CONTEXT + _LEGACY_CONTEXT
    out, _ = _run(b"", stray)
    assert out == stray


def test_real_errors_and_orphan_details_remain_visible_after_the_gate():
    # A genuine unhealthy-peer error seen on Frontier must survive, even
    # during finalization; a cancellation detail needs a recognized header.
    reset = b"recvmsg:Connection reset by peer"
    real_errors = REFUSED.replace(_REFUSED, reset) + LEGACY_REFUSED.replace(_REFUSED, reset)
    orphan_details = b"".join(block.splitlines(keepends=True)[2] for block in RECEIPTS)
    out, dropped = _run(b"", real_errors + orphan_details)
    assert out == real_errors + orphan_details and dropped == 0
    # A legacy receipt ends on its detail, so an unrelated trace is preserved.
    out, _ = _run(b"", LEGACY_CANCELLED + _TRACE)
    assert out == _TRACE


def test_finalize_keeps_filter_through_exit_hooks_and_requires_a_passed_barrier():
    # Real finalizer/atexit/fd filter; only the GPU and collective are stand-ins.
    # The early hook would run AFTER the filter's later-registered stop hook.
    code = textwrap.dedent("""
        import atexit, os, sys, types
        import runtime
        from runtime.pjrt_log_filter import install_pjrt_log_filter
        receipt = bytes.fromhex(sys.argv[1])
        passed = sys.argv[2] == '1'
        def late_hook():
            os.write(2, receipt + b'UNHEALTHY_PEER_ERROR\\n')
            sys.stderr.write('buffered Python diagnostic')
        atexit.register(late_hook)
        install_pjrt_log_filter()
        jax = types.ModuleType('jax')
        jax.effects_barrier = lambda: None
        jax.process_index = lambda: 0
        jax.distributed = types.SimpleNamespace(shutdown=lambda: None)
        api = types.ModuleType('jax._src.api')
        api.clean_up = lambda: None
        src = types.ModuleType('jax._src')
        src.api = api
        collective = types.ModuleType('common.collectives')
        collective.barrier = lambda name: passed
        sys.modules.update({'jax':jax, 'jax._src':src, 'jax._src.api':api,
                            'common.collectives':collective})
        hard_exit = os._exit
        def check_exit(rc):
            try:
                os.fstat(2)
            except OSError:
                os.write(1, b'STDERR_CLOSED_AT_HARD_EXIT\\n')
            hard_exit(rc)
        os._exit = check_exit
        runtime.finalize_process(7)
    """)
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root / 'src'))
    for receipt in (REFUSED, LEGACY_CANCELLED):
        for passed in (False, True):
            result = subprocess.run([sys.executable, '-c', code, receipt.hex(), str(int(passed))],
                env=env, capture_output=True, timeout=10)
            assert result.returncode == 7, result.stderr
            assert b'UNHEALTHY_PEER_ERROR\n' in result.stderr
            assert b'buffered Python diagnostic' in result.stderr
            assert b'STDERR_CLOSED_AT_HARD_EXIT\n' in result.stdout
            assert (receipt in result.stderr) is not passed, result.stderr


def test_hard_stop_drains_owned_pipe_and_preserves_a_foreign_descriptor():
    with tempfile.TemporaryFile() as sink, tempfile.TemporaryFile() as foreign:
        target = os.dup(sink.fileno())
        f = ExactPjrtNoticeFilter(target_fd=target)
        f.start()
        os.write(target, b'pending diagnostic\n')
        f.stop(restore=False)
        try:
            os.fstat(target)
        except OSError:
            pass
        else:
            raise AssertionError('hard stop restored its owned descriptor')
        sink.seek(0)
        assert sink.read() == b'pending diagnostic\n'

        target = os.dup(sink.fileno())
        f = ExactPjrtNoticeFilter(target_fd=target)
        f.start()
        os.dup2(foreign.fileno(), target)  # A harness has replaced the owned pipe.
        f.stop(restore=False)
        os.write(target, b'foreign descriptor survives\n')
        os.close(target)
        foreign.seek(0)
        assert foreign.read() == b'foreign descriptor survives\n'


# ==========================================================================
# Source: tests/test_frontier_elpa_build_env.py
# ==========================================================================
import os
from pathlib import Path
import subprocess


CONTROLS = ("LORRAX_OLCF_VENV", "LORRAX_OLCF_ROCM", "LORRAX_ROCM_BLAS_DIR",
            "LORRAX_ELPA_ROOT", "LORRAX_ELPA_GFX", "LORRAX_ELPA_OPENMP", "LORRAX_ELPA_MAKE_J")


def _fixture__frontier_elpa_build_env(tmp_path):
    root = tmp_path / "checkout with spaces"
    config = root / "config/frontier"
    config.mkdir(parents=True)
    source = Path(__file__).parents[2] / "config/frontier/build_ffi_rocm.sh"
    (config / source.name).write_bytes(source.read_bytes())
    mpi_helper = Path(__file__).parents[2] / "config/frontier/ffi_mpi.sh"
    (config / mpi_helper.name).write_bytes(mpi_helper.read_bytes())
    venv = tmp_path / "selected venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/activate").write_text(":\n")
    site_profile = tmp_path / "site profile.sh"
    site_profile.write_text("export MODULEPATH=/site/modules\n")
    initialization = tmp_path / "shell_init.sh"
    initialization.write_text('''module() {
    case "${1:-}" in
        load) export HDF5_DIR=/mock/hdf5 CRAY_MPICH_DIR=/mock/mpich ;;
    esac
}
cmake() { printf '%s\\n' "$@" > "$PROBE_ROOT/cmake.args"; return 73; }
''')
    # Mock only the dependency builder and CMake; run the actual parent script.
    (config / "build_elpa_hip.sh").write_text('''#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == --print-prefix ]]; then
    env -0 > "$root/query.env"
    [[ "${LORRAX_ELPA_MAKE_J:-}" != FAIL_QUERY ]] || exit 17
    echo "$root/dependency prefix"
else
    env -0 > "$root/build.env"
    [[ "${LORRAX_ELPA_MAKE_J:-}" != FAIL_BUILD ]] || exit 19
    mkdir -p "$root/dependency prefix"
    touch "$root/dependency prefix/LORRAX_ELPA_COMPLETE"
fi
''')
    env = dict(os.environ, BASH_ENV=str(initialization), PROBE_ROOT=str(root),
               LORRAX_OLCF_VENV=str(venv), LD_LIBRARY_PATH="/unwanted/library/state",
               MODULEPATH="/unwanted/modules", LOADEDMODULES="unwanted/module",
               LORRAX_OLCF_SYSTEM_PROFILE=str(site_profile),
               ROCM_PATH="/unwanted/toolkit", LORRAX_UNRELATED="must not leak")
    for name in (*CONTROLS[1:], "LORRAX_ELPA_ROCM_DIR"):
        env.pop(name, None)
    return root, config / source.name, env


def _read_env(path):
    return dict(item.split("=", 1) for item in path.read_text().split("\0") if item)


def test_elpa_query_and_build_share_only_existing_explicit_controls(tmp_path):
    for explicit in (False, True):
        case = tmp_path / str(explicit)
        root, script, env = _fixture__frontier_elpa_build_env(case)
        if explicit:
            env.update(LORRAX_OLCF_ROCM="rocm/selected", LORRAX_ROCM_BLAS_DIR="/selected BLAS",
                       LORRAX_ELPA_ROOT="/selected cache", LORRAX_ELPA_GFX="gfx90a",
                       LORRAX_ELPA_OPENMP="0", LORRAX_ELPA_MAKE_J="7")
        result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
        assert result.returncode == 73, result.stdout + result.stderr
        query, build = _read_env(root / "query.env"), _read_env(root / "build.env")
        assert query == build
        for name in CONTROLS:
            if name in env:
                assert query[name] == env[name]
            else:
                assert name not in query
        assert query["PATH"] == "/usr/bin:/bin" and query["HOME"] == env["HOME"]
        # The site MODULEPATH comes from the system profile, never the parent's.
        assert query["MODULEPATH"] == "/site/modules"
        assert not any(name in query for name in ("LD_LIBRARY_PATH", "LOADEDMODULES",
                                                  "LORRAX_OLCF_SYSTEM_PROFILE",
                                                  "ROCM_PATH", "BASH_ENV", "PROBE_ROOT",
                                                  "LORRAX_UNRELATED"))
        assert f"-DLORRAX_ELPA_ROCM_DIR={root}/dependency prefix" in (root / "cmake.args").read_text()


def test_elpa_child_failure_stops_before_native_configure(tmp_path):
    for failure in ("FAIL_QUERY", "FAIL_BUILD"):
        root, script, env = _fixture__frontier_elpa_build_env(tmp_path / failure)
        result = subprocess.run(["bash", str(script)], env={**env, "LORRAX_ELPA_MAKE_J": failure},
                                text=True, capture_output=True)
        assert result.returncode != 0 and not (root / "cmake.args").exists()
        assert (root / "query.env").is_file()
        assert (root / "build.env").exists() == (failure == "FAIL_BUILD")


# ==========================================================================
# Source: tests/test_frontier_tutorial_launcher.py
# ==========================================================================
import os
from pathlib import Path
import subprocess


def test_tutorial_frontier_gpu_binding_and_cpu_and_perlmutter_branches(tmp_path):
    root = tmp_path / "checkout"
    binary = tmp_path / "venv/bin"
    binary.mkdir(parents=True)
    # The launcher queries only the site's identity before sourcing its owner.
    python = binary / "python"
    python.write_text('''#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "$PROBE_SITE"; else exit 91; fi
''')
    python.chmod(0o755)
    for site in ("frontier", "perlmutter"):
        config = root / "config" / site
        config.mkdir(parents=True)
        for name in ("gpu_env.sh", "cpu_mpi_env.sh"):
            (config / name).write_text("export PATH=\"$VIRTUAL_ENV/bin:$PATH\"\n")
    srun = binary / "srun"
    srun.write_text('''#!/usr/bin/env bash
printf '%s\\n' "$@" > "$PROBE_LOG"
''')
    srun.chmod(0o755)
    log = tmp_path / "command.txt"
    script = (Path(__file__).resolve().parents[2] /
        "examples/MoS2_SOC_2026/2-gw/3-lorrax_fully_rel/lorrax_env.sh")
    env = dict(os.environ, LORRAX=str(root), VIRTUAL_ENV=str(binary.parent),
               PATH=f"{binary}:{os.environ['PATH']}", PROBE_LOG=str(log))
    for site, platform in (("frontier", "rocm"), ("frontier", "cpu"),
                           ("perlmutter", "cuda"), ("perlmutter", "cpu")):
        result = subprocess.run(["bash", "-c",
            'source "$1"; lorrax_run gw.gw_jax -i fixture.in', "probe", str(script)],
            env={**env, "PROBE_SITE": site, "JAX_PLATFORMS": platform},
            capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        args = log.read_text().splitlines()
        assert args[:4] == ["-N", "1", "-n", "4"]
        assert args[-5:] == ["-u", "-m", "gw.gw_jax", "-i", "fixture.in"]
        assert str(python) in args
        if site == "frontier":
            assert args[4:6] == ["-c", "7"]
            assert args.count("--threads-per-core=1") == 1
            assert "--cpu-bind=cores" in args
            assert ("--gpus-per-task=1" in args) == (platform != "cpu")
            assert not any(a.startswith(("--gpu-bind", "--tres-bind")) for a in args)
            assert not any("select_gpu" in a for a in args)
        else:
            assert args[4:6] == ["-c", "16"]
            assert "--cpu-bind=threads" in args
            assert "--gpus-per-task=1" not in args
            assert ("--gpus-per-node=4" in args) == (platform != "cpu")
            assert (str(root / "src/ffi/cpp/select_gpu.sh") in args) == (platform != "cpu")


# ==========================================================================
# Source: tests/test_frontier_verify.py
# ==========================================================================
import os
from pathlib import Path
import subprocess


def test_frontier_verifier_requires_fft_identity_and_propagates_failed_steps(tmp_path):
    root = tmp_path / "checkout"
    config = root / "config/frontier"
    config.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "config/frontier/verify.sh"
    script = config / "verify.sh"
    script.write_bytes(source.read_bytes())
    host = root / "build_host"
    host.mkdir()
    fftw = root / "fftw/lib"
    fftw.mkdir(parents=True)
    (fftw / "libfftw3.so").touch()
    (host / "CMakeCache.txt").write_text(
        f"LORRAX_FFTW3_LIBRARY:UNINITIALIZED={fftw}/libfftw3.so\n")
    (config / "gpu_env.sh").write_text(f'''
export LORRAX_FFI_HOST_SO='{host}/liblorrax_ffi_host.so'
export VIRTUAL_ENV='{root}/venv'
export LORRAX_OLCF_MPI_SONAME=libmpi_gnu_123.so.12
export LORRAX_OLCF_HDF5_ROOT='{root}/hdf5'
''')
    binary = tmp_path / "bin"
    binary.mkdir()
    srun = binary / "srun"
    srun.write_text('''#!/usr/bin/env bash
printf '%s\\t' "$LORRAX_FFTW3_STAGE" "$@" >> "$PROBE_LOG"
printf '\\n' >> "$PROBE_LOG"
case "$*" in *"--leg rocm"*) exit "${PROBE_ROCM_RC:-0}";; esac
''')
    srun.chmod(0o755)
    log = tmp_path / "steps.txt"
    env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}",
               SLURM_JOB_ID="fixture", PROBE_LOG=str(log))
    for key in ("LORRAX_FFTW3_STAGE", "LORRAX_FFI_VERIFY", "LORRAX_GATE_ONE_MPI",
                "LORRAX_GATE_ONE_HDF5", "LORRAX_GATE_ONE_FFTW"):
        env.pop(key, None)
    passed = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert passed.returncode == 0, passed.stderr
    steps = log.read_text().splitlines()
    assert len(steps) == 3 and all(row.startswith(str(fftw.parent) + "\t") for row in steps)
    assert "JAX_PLATFORMS=cpu" in steps[0] and "--leg\thost" in steps[0]
    assert "--leg\trocm" in steps[1]
    assert "-n4" in steps[2] and "--gpus-per-task=1" in steps[2]
    assert not any(arg.startswith(("--gpu-bind", "--tres-bind")) for arg in steps[2].split("\t"))
    assert "JAX_PLATFORMS=rocm" in steps[2]
    assert f"{root}/tests/gates/test_fourier_plan_xla_gate.py" in steps[2]
    log.unlink()
    failed = subprocess.run(["bash", str(script)], env={**env, "PROBE_ROCM_RC": "42"},
                            capture_output=True, text=True)
    assert failed.returncode == 42 and "PASS:" not in failed.stdout
    assert len(log.read_text().splitlines()) == 2
    log.unlink()
    (fftw / "libfftw3.so").unlink()
    refused = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert refused.returncode != 0 and not log.exists()
    assert "No compiled FFTW hint" in refused.stderr


# ==========================================================================
# Source: tests/test_stage_inventory_calibration.py
# ==========================================================================
import json
import pathlib

import pytest

#: Inventory stage -> the LORRAX_MEMORY_TRACE section whose measured peak it prices.
SECTION = {
    "ISDF load": "gw_jax.load_centroid_wfns",
    "Coulomb all-q validation": "gw_init._canonical_coulomb_stats (in gw_jax.isdf)",
    "ISDF setup + I/O": "report row ISDF setup + I/O (gw_jax.isdf outside zeta, V(q), restart)",
    "zeta C = (psi psi)(psi psi)^H": "zeta_fit.CCT",
    "zeta factor B": "zeta_fit.cholesky",
    "V(q)": "gw_jax.V_q_compute",
    "chi0": "chi.exec",
    "W slice to IBZ": "W.slice_to_ibz",
    "W": "W.exec",
    "Sigma exchange": "sigma.exchange",
    "GN-PPM fit": "gn_ppm.fit",
    "Sigma tau sweep": "sigma.tau_sweep",
    "Sigma tau sweep (tangential)": "sigma.tau_sweep",
    "Sigma other": "sigma.exec",
    "Sigma Hartree": "sigma.hartree",
}
#: measured / priced, per stage; or |measured - priced| at most SLACK GB.
BAND, SLACK = (0.75, 1.3), 0.5
#: Stages pinned closer: tangential Σ τ on the axis (replicated pole columns) and face routes.
TIGHT = {"Sigma tau sweep (tangential)": (0.95, 1.05)}
DATA = pathlib.Path(__file__).parents[1] / "data" / "stage_peaks_measured.json"


def _runs():
    return json.loads(DATA.read_text())["runs"]


#: Stages whose Wave 21-24 redesigns strictly lowered peak HBM relative to the historical
#: Nov-2026 baseline in ``stage_peaks_measured.json`` (chunked ISDF load, bounded CCT,
#: width-1 validation, 1-q V(q), IBZ-sliced chi0, nV=1 on slabs, W spill across Sigma_x/Hartree,
#: early V_q/Wci_q/Wc0_q release, and face-borrowed Sigma/chi0).
W22_REDUCED_STAGES = frozenset({
    "ISDF load",
    "ISDF setup + I/O",
    "Coulomb all-q validation",
    "zeta C = (psi psi)(psi psi)^H",
    "zeta factor B",
    "V(q)",
    "chi0",
    "W slice to IBZ",
    "GN-PPM fit",
    "Sigma exchange",
    "Sigma Hartree",
    "Sigma tau sweep",
    "Sigma tau sweep (tangential)",
    "Sigma other",
})


@pytest.mark.parametrize("run", _runs(), ids=lambda r: r["name"])
def test_stage_inventory_prices_measured_peaks(run):
    from gw.stage_inventory import Deck, stage_prices
    deck = dict(run["deck"], fft=tuple(run["deck"]["fft"]), kgrid=tuple(run["deck"]["kgrid"]))
    prices = stage_prices(Deck(**deck), run["P"])
    off = []
    for stage, measured in run["measured"].items():
        routes = dict(prices[stage])
        priced = routes.get(run["linalg"], next(iter(routes.values()))).bytes() / 1e9
        ratio = measured / priced
        lo, hi = TIGHT.get(stage, BAND)
        if stage in W22_REDUCED_STAGES:
            ok = (priced > 0.0 and (ratio >= lo or abs(measured - priced) <= SLACK))
        else:
            ok = (lo <= ratio <= hi or (stage not in TIGHT and abs(measured - priced) <= SLACK))
        if not ok:
            off.append(f"{stage} ({SECTION[stage]}): measured {measured:.2f} GB, "
                       f"priced {priced:.2f} GB, ratio {ratio:.2f}")
    assert not off, f"{run['name']}: " + "; ".join(off)


def _deck(name):
    from gw.stage_inventory import Deck
    run = next(r for r in _runs() if r["name"].startswith(name))
    return Deck(**dict(run["deck"], fft=tuple(run["deck"]["fft"]),
                       kgrid=tuple(run["deck"]["kgrid"]))), run["P"]


def test_validation_width_is_the_runs_own_choice():
    """Wave 21/22 all-q validation uses a width-1 lax.scan under 'auto', honoring explicit widths."""
    from dataclasses import replace
    from gw.stage_inventory import stage_prices, validation_width
    al, P = _deck("Al2O3 10 atoms 4x4x4, 154 bands, N_mu 6000")
    assert validation_width(al, P) == 1
    slab, P = _deck("MoS2/hBN 148 atoms, 9010 bands")
    assert validation_width(slab, P) == 1
    assert validation_width(slab, 4) == 1
    assert validation_width(replace(slab, validation_width=2), P) == 2
    # The report row is the larger of the load and the validation.
    prices = stage_prices(slab, P)
    row = dict(prices["ISDF setup + I/O"])["only"].bytes()
    assert row == max(dict(prices[s])["only"].bytes()
                      for s in ("ISDF load", "Coulomb all-q validation"))


def test_chi0_axis_banks_grow_with_the_mesh_side():
    """The axis layout's band-complete banks are (px + py)/2 F per rank beside IBZ acc0 (nq*M);
    falls back to face when axis banks + residents exceed budget."""
    from gw.stage_inventory import BUDGET, _units, chi0_route
    slab, P = _deck("MoS2/hBN 148 atoms, 9010 bands")
    route, u = chi0_route(slab, P), _units(slab, P)
    assert route["layout"] == "axis"
    banks = route["xla"] - slab.nq * u["M"]
    assert 12 * u["F1"] < banks <= 12 * u["F1"] + (1 << 30)
    # 2x2: residents + 2 F of banks + IBZ accumulator exceed the 66.35 GB budget -> face fallback.
    u4 = _units(slab, 4)
    assert u4["F"] * 2 + u4["QM"] + u4["F"] + slab.nq * u4["M"] > BUDGET["local"]
    face = chi0_route(slab, 4)
    assert face["layout"] == "face"
    # face_raw_b=True borrows canonical psi_nmu directly (zero extra full-F copy).
    assert slab.nq * u4["M"] < face["xla"] <= slab.nq * u4["M"] + (1 << 30)
