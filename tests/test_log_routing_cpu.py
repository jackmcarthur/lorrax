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

_BAR = re.compile(r"^\[ \d\d:\d\d:\d\d \| [\u2588\u2591]{10} \| +\d+% \] ")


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
    # Real warnings reach the main log; plumbing noise and [stage ...] [EXC] traces do not.
    assert got == [("msg", "RuntimeWarning: GATE g: words", logging.WARNING)]
    # Live progress bars, heartbeats, [EXC] stage traces, and plain INFO stream on the rank console.
    out_lines = console.getvalue().splitlines()
    assert re.match(r"^Started probe at \d\d:\d\d:\d\d\.$", out_lines[0])
    assert all(_BAR.match(line) for line in out_lines[1:3])
    assert out_lines[2].endswith("step 2 / 2 \u00b7 ETA 0 s")
    assert re.match(r"^Finished probe at \d\d:\d\d:\d\d\.  Elapsed: \d+ s\.$", out_lines[3])
    assert ".. still running, 60 s" in out_lines[4]
    assert re.search(r"\]   <- bad substep  \d+\.\d s  \[EXC\] ValueError: GATE probe_gate: "
                     r"refused$", out_lines[5])
    assert not any("inner substep" in text or "outer" in text for text in out_lines)
    assert out_lines[6] == "rank-log line"
    assert warnings.formatwarning is saved_format
    assert log._FALLBACK in logging.getLogger("lorrax").handlers
    assert logging.getLogger("lorrax").propagate

    # Verbose mode routes progress bars, heartbeats, [EXC] traces, and demoted noise to the main log.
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
    assert any(k == "detail" and _BAR.match(t) for k, t in got_v)
    assert any(k == "detail" and ".. still running, 60 s" in t for k, t in got_v)
    assert any(k == "detail" and "[EXC] ValueError: GATE probe-gate: refused" in t
               for k, t in got_v)
    assert console_v.getvalue() == ""


def test_a_run_session_shows_progress_and_banners_in_its_main_log(tmp_path, capsys):
    """A driver's session: stage banners and warnings go to the main log;
    progress bars and heartbeats stay on live stdout without littering .out."""
    from common import timing
    from common.progress import LoopProgress
    from runtime.run_session import RunSession
    runtime = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / "probe.out"
    with RunSession(runtime, "probe", ProductionReport, str(out), stages=(),
                    driver="probe") as run:
        with timing.manual_stage(1, 1, "Solve", name="probe.solve") as st:
            with LoopProgress(1, run.report.legacy_print, title="solve",
                              enabled=True) as bar:
                bar.step()
            timing._say_stage(timing.heartbeat_line(None, 60.0), heartbeat=True)
            st.result("converged")
        lg = log.get_logger("probe")
        lg.warning("the probe is short", extra=log.message(
            "probe_short", needs="a longer probe", fix="probe --longer"))
        lg.debug("receipt", extra=log.record("probe.receipt", n=1))
        print("incidental chatter")         # still swapped away in production
        run.complete()
    text = out.read_text().splitlines()
    assert any(line.startswith("[1/1] Solve") for line in text)
    assert any("=> converged" in line for line in text)
    assert not any(_BAR.match(line) or "still running" in line for line in text)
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
