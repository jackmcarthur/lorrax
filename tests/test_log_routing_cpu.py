"""Golden tests of LORRAX's output routing on ``logging`` (``common.log``) and
default-vs-verbose production report cleanliness."""

from __future__ import annotations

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
                    "sigma_omega_min_ev = -10.0\nsigma_omega_max_ev = 10.0\n"
                    "mpa_sampling_alpha = 2\nlinalg = distributed\n")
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
    assert pf_rows[0].details == "10 IBZ k, bands [1:1212], WFN ok"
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
                    "head_correction = full\nnumber_bands = 100\nnval = 20\nncond = 10\n"
                    "linalg = auto\n")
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
    assert "PARAMETERS" in txt and "linalg" in txt
    assert "zeta_rcond" in txt and "broadening eta" in txt and "Sigma omega grid" in txt
    assert "degeneracy avg" in txt and "artifact store" in txt
    assert "MPA sampling" not in txt
    assert txt.index("INPUT FILES") < txt.index("WAVEFUNCTIONS")
    assert "AUXILIARY INPUT FILES" not in txt
    param_pos = txt.index("PARAMETERS")
    assert txt.index("broadening eta", param_pos) < txt.index("linalg", param_pos)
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
                    "nval = 4\nncond = 4\nlinalg = auto\n")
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
            eigh_backend="auto", batched_route="auto", linalg_layout="auto",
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
        "RESOURCES", "INPUT FLAGS", "METHOD", "PARAMETERS",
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
    assert ht_txt.index("guard_bands", param_pos) < ht_txt.index("  linalg ", param_pos)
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
