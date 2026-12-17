"""Wave 24K Part 2 unit tests: Stage 2/3 LoopProgress, child timers, and TIMING invariants.

Covers:
1. ``GWProductionReport.timings()`` with ALL new Wave 24K child sections across
   default and verbose modes, oneshot host-staged, restart host-staged, and
   tangential screening: exact ``sum(top_level) == wall_s`` (within 0.05 s),
   zero double-counting, zero internal plumbing labels in default ``TIMING``,
   and ``<= 92``-column formatting.
2. Verbose ``timing.sigma_tau`` DEBUG receipt surfaces ``Sigma tau pole_slab_h2d``
   and ``Sigma tau pole_slab_spill`` with exact seconds and non-overlapping partition.
3. ``LoopProgress`` distinct titles inside a ``ManualStage`` (``first_loop`` never
   suppresses intermediate bars across sequential Stage 2/3 loops), non-nesting,
   ASCII + ``·`` only, and ``quiet_single=True`` for ``nq=1`` vs ``nq=5``.
4. Real CPU execution of Wave 24K instrumented routines:
   - ``solve_w(..., progress_title=...)`` (local & distributed host-staged)
     emitting ``dyson.1q_h2d`` / ``dyson.1q_solve`` / ``dyson.1q_d2h`` + progress bar.
   - ``_stream_write_w0_slab`` emitting ``persist_w0.write_slab_q`` + progress bar.
   - ``finalize_host_staged_gn_ppm_fit`` emitting ``gn_ppm.fit.tail_mask``,
     ``gn_ppm.fit.tail_cpu_apply``, and ``gn_ppm.fit.b_odd_cpu``.
   - ``choose_sigma_pole_slabs`` clamping ``target_k`` to ``local_rows = max(1, n_rmu // px)``
     and returning ``None`` when ``local_rows < 2``.
"""
from __future__ import annotations

import logging
import re
import types
from unittest.mock import patch

import runtime  # noqa: F401
import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives, report_blocks as blocks, timing
from common.progress import LoopProgress

jax.config.update("jax_enable_x64", True)


def _rec(name: str, path: tuple[str, ...], inclusive: float, peak_self: float | None = None):
    p_ranks = None if peak_self is None else [peak_self, peak_self * 0.9]
    return {
        "name": name,
        "path": path,
        "depth": len(path) - 1,
        "count": 1,
        "inclusive": float(inclusive),
        "exclusive": float(inclusive),
        "peak": peak_self,
        "peak_self": peak_self,
        "peak_ranks": p_ranks,
        "peak_self_ranks": p_ranks,
        "host": 8e9,
        "host_rise": 0,
        "host_ranks": [8e9, 7.5e9],
        "host_rise_ranks": None,
    }


def _parse_top_level_timing_rows(text: str) -> tuple[list[tuple[str, float]], float]:
    """Extract top-level (depth-0) stage rows and the total-run seconds from TIMING text."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("stage") and "wall (s)" in ln:
            start = i + 2
            break
    assert start is not None, f"TIMING header not found in:\n{text}"
    top_rows: list[tuple[str, float]] = []
    total_run = None
    row_re = re.compile(r"^  (\S.*?\S)\s+([0-9]+\.[0-9]{2})\s+([0-9]+\.[0-9]{2})%")
    for ln in lines[start:]:
        if ln.startswith("  ---"):
            continue
        if ln.startswith("  total run"):
            m = row_re.match(ln)
            assert m is not None, f"Could not parse total run line: {ln!r}"
            total_run = float(m.group(2))
            break
        if ln.startswith("  ") and not ln.startswith("    "):
            m = row_re.match(ln)
            if m:
                top_rows.append((m.group(1), float(m.group(2))))
    assert total_run is not None, f"total run row missing in:\n{text}"
    return top_rows, total_run


def _wave24k_host_staged_records(*, restart: bool = False) -> tuple[list[dict], float]:
    """Synthetic timing tree exercising EVERY Wave 24K Stage 2 & Stage 3 child timer."""
    recs = [
        _rec("gw_jax.runtime_stack.mesh", ("gw_jax.runtime_stack.mesh",), 1.2, 0.5e9),
        _rec("gw_jax.imports", ("gw_jax.imports",), 0.8, 0.5e9),
        _rec("gw_jax.startup", ("gw_jax.startup",), 1.0, 0.5e9),
    ]
    if restart:
        recs.extend([
            _rec("gw_jax.isdf", ("gw_jax.isdf",), 6.0, 2e9),
            _rec("gw_jax.restart_load", ("gw_jax.isdf", "gw_jax.restart_load"), 5.5, 4e9),
        ])
        isdf_s = 6.0
    else:
        recs.extend([
            _rec("gw_jax.isdf", ("gw_jax.isdf",), 16.0, 2e9),
            _rec("gw_jax.zeta_fit_chunked", ("gw_jax.isdf", "gw_jax.zeta_fit_chunked"), 10.0, 14e9),
            _rec("gw_jax.V_q_compute", ("gw_jax.isdf", "gw_jax.V_q_compute"), 5.0, 9e9),
        ])
        isdf_s = 16.0

    # Stage 2: Screening (50.0 s inclusive) with ALL Wave 24K child timers
    recs.extend([
        _rec("gw_jax.screening", ("gw_jax.screening",), 50.0, 3e9),
        _rec("gw_jax.chi0_W", ("gw_jax.screening", "gw_jax.chi0_W"), 20.0, 3e9),
        _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W", "chi.exec"), 5.0, 12e9),
        _rec("chi.spill_to_host", ("gw_jax.screening", "gw_jax.chi0_W", "chi.spill_to_host"), 1.0, 8e9),
        _rec("W.lr_channels", ("gw_jax.screening", "gw_jax.chi0_W", "W.lr_channels"), 2.0, 6e9),
        _rec("lr_channels.1q_h2d", ("gw_jax.screening", "gw_jax.chi0_W", "W.lr_channels", "lr_channels.1q_h2d"), 0.5, 6e9),
        _rec("lr_channels.1q_contract", ("gw_jax.screening", "gw_jax.chi0_W", "W.lr_channels", "lr_channels.1q_contract"), 1.5, 7e9),
        _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W", "W.exec"), 11.0, 18e9),
        _rec("dyson.1q_h2d", ("gw_jax.screening", "gw_jax.chi0_W", "W.exec", "dyson.1q_h2d"), 1.0, 12e9),
        _rec("dyson.1q_solve", ("gw_jax.screening", "gw_jax.chi0_W", "W.exec", "dyson.1q_solve"), 9.0, 22e9),
        _rec("dyson.1q_d2h", ("gw_jax.screening", "gw_jax.chi0_W", "W.exec", "dyson.1q_d2h"), 1.0, 10e9),
        _rec("W.gate", ("gw_jax.screening", "gw_jax.chi0_W", "W.gate"), 1.0, 5e9),
        # Early disk-backed W0 flush under gw_jax.screening
        _rec("gw_jax.persist_w0", ("gw_jax.screening", "gw_jax.persist_w0"), 4.0, 5e9),
        _rec("persist_w0.write_slab_q", ("gw_jax.screening", "gw_jax.persist_w0", "persist_w0.write_slab_q"), 3.5, 5e9),
        # Fused 1-q probe Dyson + GN-PPM fit
        _rec("gw_jax.chi0_W_probe", ("gw_jax.screening", "gw_jax.chi0_W_probe"), 20.0, 3e9),
        _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "chi.exec"), 5.0, 12e9),
        _rec("chi.spill_to_host", ("gw_jax.screening", "gw_jax.chi0_W_probe", "chi.spill_to_host"), 1.0, 8e9),
        _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec"), 14.0, 20e9),
        _rec("dyson.1q_h2d", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "dyson.1q_h2d"), 1.0, 12e9),
        _rec("dyson.1q_solve", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "dyson.1q_solve"), 8.0, 21e9),
        _rec("dyson.1q_d2h", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "dyson.1q_d2h"), 1.0, 10e9),
        _rec("gn_ppm.fit", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "gn_ppm.fit"), 4.0, 15e9),
        _rec("gn_ppm.fit.1q_kernel", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "gn_ppm.fit", "gn_ppm.fit.1q_kernel"), 3.0, 15e9),
        _rec("gn_ppm.fit.1q_d2h", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "gn_ppm.fit", "gn_ppm.fit.1q_d2h"), 1.0, 10e9),
        # Finalize host-staged GN-PPM fit (tail coarsening + CPU b_odd)
        _rec("gn_ppm.fit", ("gw_jax.screening", "gn_ppm.fit"), 3.0, 9e9),
        _rec("gn_ppm.fit.tail_mask", ("gw_jax.screening", "gn_ppm.fit", "gn_ppm.fit.tail_mask"), 1.5, 9e9),
        _rec("gn_ppm.fit.tail_cpu_apply", ("gw_jax.screening", "gn_ppm.fit", "gn_ppm.fit.tail_cpu_apply"), 0.8, 4e9),
        _rec("gn_ppm.fit.b_odd_cpu", ("gw_jax.screening", "gn_ppm.fit", "gn_ppm.fit.b_odd_cpu"), 0.7, 4e9),
        # Static head
        _rec("gw_jax.static_head", ("gw_jax.screening", "gw_jax.static_head"), 2.0, 4e9),
    ])

    # Stage 3: Sigma (30.0 s inclusive) with ALL Wave 24K Stage 3 child timers
    recs.extend([
        _rec("gw_jax.sigma", ("gw_jax.sigma",), 30.0, 4e9),
        _rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 3.0, 7e9),
        _rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 1.0, 5e9),
        _rec("sigma.invalid_static", ("gw_jax.sigma", "sigma.invalid_static"), 2.0, 11e9),
        _rec("sigma.mask_live_poles", ("gw_jax.sigma", "sigma.mask_live_poles"), 1.5, 5e9),
        _rec("sigma.census", ("gw_jax.sigma", "sigma.census"), 1.5, 4e9),
        _rec("sigma.rule_plan", ("gw_jax.sigma", "sigma.rule_plan"), 2.0, 4e9),
        _rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 18.0, 28e9),
        _rec("tau.setup", ("gw_jax.sigma", "sigma.tau_sweep", "tau.setup"), 1.0, 8e9),
        _rec("tau.pole_slab_spill", ("gw_jax.sigma", "sigma.tau_sweep", "tau.pole_slab_spill"), 1.5, 16e9),
        _rec("tau.pole_slab_h2d", ("gw_jax.sigma", "sigma.tau_sweep", "tau.pole_slab_h2d"), 2.5, 19e9),
        _rec("tau.window_arguments", ("gw_jax.sigma", "sigma.tau_sweep", "tau.window_arguments"), 0.5, 10e9),
        _rec("tau.window_setup", ("gw_jax.sigma", "sigma.tau_sweep", "tau.window_setup"), 0.5, 10e9),
        _rec("tau.finalize", ("gw_jax.sigma", "sigma.tau_sweep", "tau.finalize"), 0.5, 8e9),
        _rec("gw_jax.dynamic_sigma_finalize", ("gw_jax.sigma", "gw_jax.dynamic_sigma_finalize"), 1.0, 4e9),
    ])

    # Stage 4: QP solve + output (7.0 s) + 1.0 s unattributed driver overhead
    recs.extend([
        _rec("gw_jax.kin_ion_load", ("gw_jax.kin_ion_load",), 1.0, 2e9),
        _rec("gw_jax.qp_eigh", ("gw_jax.qp_eigh",), 5.0, 6e9),
        _rec("gw_jax.output", ("gw_jax.output",), 1.0, 2e9),
    ])
    wall = 3.0 + isdf_s + 50.0 + 30.0 + 7.0 + 1.0
    return recs, wall


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
def test_w24k_timings_wall_accounting_no_double_count_and_width(tmp_path, restart, verbose):
    """ALL Wave 24K child timers preserve exact wall sum, zero double-counting, and <= 92 cols."""
    from gw.production_report import GWProductionReport

    recs, wall = _wave24k_host_staged_records(restart=restart)
    cfg = types.SimpleNamespace(compute_mode=types.SimpleNamespace(value="gn_ppm"))
    runtime_stub = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / f"timings_r{int(restart)}_v{int(verbose)}.out"

    # Capture DEBUG timing records for verbose mode verification.
    captured_records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            captured_records.append(record)

    logger = logging.getLogger("lorrax.gw.production_report")
    prev_level = logger.level
    logger.setLevel(logging.DEBUG)
    handler = _Capture()
    logger.addHandler(handler)
    try:
        rep = GWProductionReport(str(out), runtime=runtime_stub, debug=verbose, stdout=lambda *a: None)
        with patch("lxkit.memory.run", return_value={"budget": 40e9}):
            rep.timings(recs, wall=wall, config=cfg)
        rep.close()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prev_level)

    txt = out.read_text()
    lines = txt.splitlines()

    # 1. Uniform <= 92-column formatting
    assert all(len(ln) <= blocks.WIDTH for ln in lines), (
        "Lines exceed 92 cols:\n" + "\n".join(f"({len(ln)}) {ln}" for ln in lines if len(ln) > blocks.WIDTH)
    )

    # 2. Exact sum(top_level) == wall_s within 0.05 s
    top_rows, total_run = _parse_top_level_timing_rows(txt)
    assert abs(total_run - wall) <= 0.05, f"total_run={total_run} vs wall={wall}\n{txt}"
    top_sum = sum(sec for _, sec in top_rows)
    assert abs(top_sum - wall) <= 0.05, (
        f"sum(top_level)={top_sum:.2f} != wall={wall:.2f}; rows={top_rows}\n{txt}"
    )

    # 3. Verify zero double-counting on Screening and Self-energy group totals
    top_map = dict(top_rows)
    # Screening owns 50.0 s total minus 7.0 s gn_ppm.fit (grouped under Self-energy) = 43.0 s!
    assert abs(top_map["Screening"] - 43.0) <= 0.05, f"Screening={top_map['Screening']} != 43.0\n{txt}"
    # Self-energy owns 30.0 s (gw_jax.sigma) + 7.0 s (gn_ppm.fit) = 37.0 s!
    assert abs(top_map["Self-energy"] - 37.0) <= 0.05, f"Self-energy={top_map['Self-energy']} != 37.0\n{txt}"
    expected_isdf = 6.0 if restart else 16.0
    assert abs(top_map["ISDF basis and bare Coulomb"] - expected_isdf) <= 0.05

    if not verbose:
        # 4. Zero plumbing labels leak into default TIMING
        plumbing_labels = (
            "dyson.1q_h2d", "dyson.1q_solve", "dyson.1q_d2h",
            "lr_channels.1q_h2d", "lr_channels.1q_contract",
            "persist_w0.write_slab_q",
            "gn_ppm.fit.1q_kernel", "gn_ppm.fit.1q_d2h",
            "gn_ppm.fit.tail_mask", "gn_ppm.fit.tail_cpu_apply", "gn_ppm.fit.b_odd_cpu",
            "chi.spill_to_host",
            "sigma.invalid_static", "sigma.mask_live_poles",
            "tau.pole_slab_h2d", "tau.pole_slab_spill",
            "Sigma census", "other driver work",
        )
        for bad in plumbing_labels:
            assert bad not in txt, f"Plumbing label {bad!r} leaked into default TIMING:\n{txt}"
        # Key physics rows are present with exact values
        assert "polarizability chi0 (GN-PPM)" in txt
        assert "screened W (GN-PPM)" in txt
        assert "GN-PPM pole fit" in txt
        assert "static W(0) persist (BSE)" in txt
        assert "Sigma_c GN-PPM freq integration" in txt
        # Peak attribution through child timer dyson.1q_solve (22 GB) and tau_sweep (28 GB)
        assert "28.00 GB in Sigma_c GN-PPM freq integration" in txt
    else:
        # 5. Verbose mode emits timing.sigma_tau split with pole_slab_h2d & pole_slab_spill!
        sigma_tau_payload = None
        for r in captured_records:
            extra = getattr(r, "lorrax", {}) or {}
            if extra.get("record_key") == "timing.sigma_tau":
                sigma_tau_payload = extra.get("record")
                break
        assert sigma_tau_payload is not None, "timing.sigma_tau DEBUG record not emitted in verbose mode"
        split_map = {row["label"]: row["seconds"] for row in sigma_tau_payload["rows"]}
        assert "Sigma tau pole_slab_h2d" in split_map, f"Missing pole_slab_h2d in {split_map}"
        assert "Sigma tau pole_slab_spill" in split_map, f"Missing pole_slab_spill in {split_map}"
        assert abs(split_map["Sigma tau pole_slab_h2d"] - 2.5) <= 1e-6
        assert abs(split_map["Sigma tau pole_slab_spill"] - 1.5) <= 1e-6
        # Partition of sigma.tau_sweep (18.0 s) sums exactly to 18.0 s!
        assert abs(sum(split_map.values()) - 18.0) <= 1e-6


def test_loop_progress_distinct_titles_non_nesting_and_quiet_single():
    """Distinct Wave 24K titles never suppress bars in a ManualStage, and quiet_single works."""
    captured: list[tuple[str, dict]] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            captured.append((record.getMessage(), dict(getattr(record, "lorrax", {}) or {})))

    plog = logging.getLogger("lorrax.progress")
    prev_level = plog.level
    plog.setLevel(logging.INFO)
    h = _Cap()
    plog.addHandler(h)
    try:
        # Stage 2 distinct titles inside one ManualStage
        stage2_titles = [
            ("long-range W0 channels (F*chi0)", "q-point"),
            ("static Dyson W(0) (1-q host-staged)", "q-point"),
            ("long-range W0 channels (F*chi0*W)", "q-point"),
            ("writing W0_qmunu (1-q host stream)", "q-slab"),
            ("probe Dyson + GN-PPM fit (1-q host-staged)", "q-point"),
            ("response moments M1/M3", "q-batch"),
        ]
        assert len({t for t, _ in stage2_titles}) == len(stage2_titles)

        # 1. quiet_single=True emits ZERO lines when nq == 1 (in its own ManualStage)
        with timing.manual_stage(2, 4, "Screening (single-q)", name="gw_jax.screening"):
            captured.clear()
            for title, item in stage2_titles:
                prog = LoopProgress(1, title=title, item_name=item, max_updates=1,
                                    enabled=True, quiet_single=True)
                prog.start()
                prog.step()
                prog.finish()
            assert captured == [], f"quiet_single=True emitted lines for nq=1: {captured}"

        # 2. Multi-step (nq=5): every distinct title emits Starting, 5 bars (never suppressed!), Completed
        with timing.manual_stage(2, 4, "Screening", name="gw_jax.screening"):
            for title, item in stage2_titles:
                captured.clear()
                prog = LoopProgress(5, title=title, item_name=item, max_updates=min(5, 10),
                                    enabled=True, quiet_single=True)
                prog.start()
                for _ in range(5):
                    prog.step()
                prog.finish()
                phases = [extra.get("phase") for _, extra in captured]
                assert phases[0] == "start" and phases[-1] == "finish", (title, phases)
                assert phases.count("bar") == 5, (
                    f"Intermediate bars suppressed for distinct title {title!r}: {phases}"
                )
                # All lines strictly <= 92 cols and ASCII + block/dot glyphs only
                for msg, _ in captured:
                    assert len(msg) <= blocks.WIDTH, f"Line > 92 cols ({len(msg)}): {msg!r}"
                    for ch in msg:
                        assert ord(ch) < 128 or ch in ("·", "█", "░"), f"Non-ASCII char {ch!r} in {msg!r}"

        # Stage 3 distinct titles + K-slab note format
        captured.clear()
        with timing.manual_stage(3, 4, "Self-energy", name="gw_jax.sigma"):
            p_inv = LoopProgress(
                5, title="PPM invalid-mode static W (1-q)", item_name="q-point",
                max_updates=5, enabled=True, quiet_single=True,
            )
            p_inv.start()
            for _ in range(5):
                p_inv.step()
            p_inv.finish()

            total_tau = 8
            n_slabs = 2
            p_tau = LoopProgress(
                total_tau, title=f"Sigma_c PPM ({n_slabs}-slab) [val:resonant]",
                item_name="quadrature node", max_updates=10, enabled=True,
            )
            p_tau.start()
            for slab_idx in range(n_slabs):
                for _ in range(2):
                    n_nodes = 2
                    note = f"slab {slab_idx + 1}/{n_slabs}, node {min(total_tau, p_tau._current + n_nodes)}/{total_tau}"
                    p_tau.step(count=n_nodes, note=note)
            p_tau.finish()

        bar_msgs = [msg for msg, extra in captured if extra.get("phase") == "bar"]
        assert any("slab 1/2, node 2/8" in m for m in bar_msgs), bar_msgs
        assert any("slab 2/2, node 8/8" in m for m in bar_msgs), bar_msgs
        for msg, extra in captured:
            if extra.get("phase") in ("start", "bar", "finish"):
                assert len(msg) <= blocks.WIDTH, f"Line > 92 cols ({len(msg)}): {msg!r}"
        # Verify non-nesting: every "start" is followed by "finish" before the next "start"
        open_count = 0
        for _, extra in captured:
            ph = extra.get("phase")
            if ph == "start":
                assert open_count == 0, "Nested LoopProgress detected!"
                open_count += 1
            elif ph == "finish":
                open_count -= 1
                assert open_count == 0
        assert open_count == 0
    finally:
        plog.removeHandler(h)
        plog.setLevel(prev_level)


def test_solve_w_host_staged_emits_1q_timers_and_progress(monkeypatch):
    """Host-staged solve_w emits dyson.1q_h2d / dyson.1q_solve / dyson.1q_d2h and LoopProgress."""
    import importlib
    from gw import w_isdf
    from gw.w_isdf import solve_w
    from runtime.padding import padded_mu_axis

    devs = np.asarray(jax.devices())
    mesh = Mesh(devs[:4].reshape(2, 2), ("x", "y")) if devs.size >= 4 else Mesh(devs[:1].reshape(1, 1), ("x", "y"))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 3, 4
    rng = np.random.default_rng(2401)
    V_np = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
    chi_np = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
    for q in range(n_q):
        a = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
        V_np[q] = 0.05 * (a @ a.conj().T) + np.eye(n_mu)
        b = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
        chi_np[q] = -0.02 * (b @ b.conj().T)

    V_dev = collectives.device_put_process_local(V_np, nat)
    axis = padded_mu_axis(n_mu, mesh)
    W_ref = np.asarray(jax.device_get(
        solve_w(V_dev, collectives.device_put_process_local(chi_np, nat), None, mesh,
                dyson_solver="local", pref=1.0, axis=axis)
    ))

    _dla_plan = importlib.import_module("distrib_la.plan")
    _orig_resolve = _dla_plan.resolve_backend

    def _resolve_native2d(op, requested, mesh_xy, **kw):
        if op == "solve_lu" and str(requested).strip().lower() in ("distributed", "scalapack"):
            return _orig_resolve(op, "native2d", mesh_xy, **kw)
        return _orig_resolve(op, requested, mesh_xy, **kw)

    monkeypatch.setattr(_dla_plan, "resolve_backend", _resolve_native2d)
    w_isdf._w_solve_cache.clear()

    captured: list[tuple[str, dict]] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            captured.append((record.getMessage(), dict(getattr(record, "lorrax", {}) or {})))

    plog = logging.getLogger("lorrax.progress")
    prev_level = plog.level
    plog.setLevel(logging.INFO)
    h = _Cap()
    plog.addHandler(h)
    try:
        for solver in ("local", "distributed"):
            captured.clear()
            timing.reset()
            V_spill = collectives.spill_to_q_host(V_dev, delete=False)
            chi_spill = collectives.spill_to_q_host(
                collectives.device_put_process_local(chi_np, nat), delete=True,
            )
            title = f"static Dyson W(0) ({solver} 1-q)"
            with timing.section("W.exec"):
                W_out = solve_w(
                    V_spill, chi_spill, None, mesh,
                    dyson_solver=solver, pref=1.0, axis=axis,
                    release_chi=True, write_output=True, host_staged_tier=2,
                    progress_title=title,
                )
            W_rec = np.asarray(jax.device_get(collectives.restore_q_host_spill(W_out, consume=True)))
            assert np.allclose(W_rec, W_ref, atol=1e-12, rtol=1e-12)

            names = {r["name"] for r in timing.records()}
            assert {"W.exec", "dyson.1q_h2d", "dyson.1q_solve", "dyson.1q_d2h"}.issubset(names), (
                f"Missing 1-q timers for solver={solver}: {names}"
            )
            phases = [extra.get("phase") for _, extra in captured]
            assert phases[0] == "start" and phases[-1] == "finish"
            assert phases.count("bar") == n_q
    finally:
        plog.removeHandler(h)
        plog.setLevel(prev_level)
        w_isdf._w_solve_cache.clear()
        timing.reset()


def test_stream_write_w0_slab_emits_timer_and_progress(tmp_path):
    """_stream_write_w0_slab emits persist_w0.write_slab_q and LoopProgress for QHostSpill."""
    from gw.gw_output import _stream_write_w0_slab

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (emulated SlabIO serial backend)")
    mesh = Mesh(devs[:4].reshape(2, 2), ("x", "y"))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 3, 4
    w_np = (np.arange(n_q * n_mu * n_mu, dtype=np.float64).reshape(n_q, n_mu, n_mu)
            + 0.25j * np.ones((n_q, n_mu, n_mu)))
    w_dev = collectives.device_put_process_local(w_np, nat)
    w_spill = collectives.spill_to_q_host(w_dev, delete=True)

    h5_path = tmp_path / "w0_stream_test.h5"
    with h5py.File(h5_path, "w"):
        pass

    captured: list[tuple[str, dict]] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            captured.append((record.getMessage(), dict(getattr(record, "lorrax", {}) or {})))

    plog = logging.getLogger("lorrax.progress")
    prev_level = plog.level
    plog.setLevel(logging.INFO)
    h = _Cap()
    plog.addHandler(h)
    try:
        timing.reset()
        with timing.section("gw_jax.persist_w0"):
            _stream_write_w0_slab(
                str(h5_path), w_spill, n_rmu_logical=n_mu,
                mesh=mesh, mu_basis=None, qirr=None, name="W0_qmunu",
            )
        recs = timing.records()
        slab_rec = next((r for r in recs if r["name"] == "persist_w0.write_slab_q"), None)
        assert slab_rec is not None and slab_rec["count"] == n_q
        assert any("writing W0_qmunu (1-q host stream)" in msg for msg, _ in captured)
        phases = [extra.get("phase") for _, extra in captured]
        assert phases[0] == "start" and phases[-1] == "finish" and phases.count("bar") == n_q

        with h5py.File(h5_path, "r") as f:
            got = np.asarray(f["W0_qmunu"][:])
        assert np.allclose(got, w_np, atol=1e-14)
    finally:
        plog.removeHandler(h)
        plog.setLevel(prev_level)
        timing.reset()


def test_finalize_host_staged_gn_ppm_fit_emits_child_timers():
    """finalize_host_staged_gn_ppm_fit records tail_mask, tail_cpu_apply, and b_odd_cpu."""
    from gw.minimax_screening import finalize_host_staged_gn_ppm_fit

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 2, 16
    rng = np.random.default_rng(2402)
    om = rng.uniform(0.3, 1.5, size=(n_q, n_mu, n_mu))
    # Inject extreme low/high outliers so tail coarsening triggers (> 500 valid modes -> budget >= 1)
    om[0, 0, 0] = 1e-4
    om[0, 0, 1] = 1e4
    b = rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu))
    val = np.ones((n_q, n_mu, n_mu), dtype=bool)
    a_odd = 0.05 * (rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu)))

    om_h = collectives.spill_to_q_host(collectives.device_put_process_local(om, nat), delete=True)
    b_h = collectives.spill_to_q_host(collectives.device_put_process_local(b, nat), delete=True)
    val_h = collectives.spill_to_q_host(collectives.device_put_process_local(val, nat), delete=True)
    a_odd_h = collectives.spill_to_q_host(collectives.device_put_process_local(a_odd, nat), delete=True)

    timing.reset()
    try:
        with timing.section("gn_ppm.fit"):
            _, _, b_odd_out, stats = finalize_host_staged_gn_ppm_fit(
                om_h, b_h, val_h,
                a_odd_host=a_odd_h,
                z_probe=1.0j,
                fallback_omega=1.0,
                n_valid=int(val.size),
                omega_min_raw=float(om.min()),
                omega_max_raw=float(om.max()),
                coarsen_extreme_tails=True,
                ordered=True,
                q_neg_index=np.array([0, 1], dtype=np.int32),
                xy_mesh=mesh,
            )
        assert b_odd_out is not None
        assert stats["n_tail_low"] > 0 or stats["n_tail_high"] > 0
        names = {r["name"] for r in timing.records()}
        assert {
            "gn_ppm.fit",
            "gn_ppm.fit.tail_mask",
            "gn_ppm.fit.tail_cpu_apply",
            "gn_ppm.fit.b_odd_cpu",
        }.issubset(names), f"Missing gn_ppm.fit child timers: {names}"
    finally:
        timing.reset()


def test_choose_sigma_pole_slabs_clamps_target_k_to_local_rows():
    """choose_sigma_pole_slabs clamps target_k <= local_rows and returns None if local_rows < 2."""
    from gw.mpa.sigma import choose_sigma_pole_slabs

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    # local_rows = 1 -> must immediately return None even when forced or over-budget!
    res_tiny = choose_sigma_pole_slabs(
        mesh_xy=mesh,
        kgrid=(1, 1, 1),
        k_unfold_plan=types.SimpleNamespace(n_parent=1),
        q_wedge=None,
        face_shape=(1, 2, 1, 1),
        face_band_extent=2,
        n_q_pole=1,
        n_p_batch=1,
        has_odd=False,
        omega_is_complex=False,
        F_bytes=0.0,
        _force_pole_slabs=4,
    )
    assert res_tiny is None

    # Mock a GPU platform with huge pole_bytes / tiny budget so un-clamped ceil(pole_bytes/1.0) >> local_rows.
    captured_target: list[int] = []
    stub_tables = types.SimpleNamespace(lsrc=np.zeros((1, 1), dtype=np.int32), n_parent=1)
    stub_kunf = types.SimpleNamespace(
        n_parent=1,
        unfold_load_tables=lambda: stub_tables,
        has_antiunitary=False,
        sym=types.SimpleNamespace(trs_allowed=True),
    )

    class _StubWedge:
        def load_tables(self, _m):
            return stub_tables

    with (
        patch("distrib_la.mesh_platform", return_value="CUDA"),
        patch("dataclasses.replace", return_value=_StubWedge()),
        patch("gw.greens_function_kernel.has_antiunitary_rows", return_value=False),
        patch("common.fft_helpers.kconv_backend", return_value="xla"),
        patch("ffi.fft.rocm_kbox_target", return_value=None),
        patch("gw.ppm_tau_kernel.sigma_row_plan", return_value=(4, [(0, 0, 4)])),
        patch("gw.ppm_tau_kernel.sigma_pass_bytes", return_value={"new": 1e9}),
        patch("gw.ppm_tau_kernel.plan_sigma_pole_slabs", side_effect=lambda **kw: captured_target.append(kw["target_slabs"]) or None),
    ):
        choose_sigma_pole_slabs(
            mesh_xy=mesh,
            kgrid=(2, 2, 1),
            k_unfold_plan=stub_kunf,
            q_wedge=_StubWedge(),
            face_shape=(1, 4, 8, 1),  # n_rmu=8, px=1 -> local_rows=8
            face_band_extent=4,
            n_q_pole=4,
            n_p_batch=1,
            has_odd=False,
            omega_is_complex=False,
            F_bytes=1e9,
            budget_bytes=1.0,  # forces avail=1.0 -> raw ceil would be > 1000
        )
    assert captured_target == [8], f"Expected target_k clamped to local_rows=8, got {captured_target}"


def test_loop_progress_time_interval_emits_between_mask_milestones(caplog):
    """Slow loops emit framed progress bars at max_interval_s between step-mask milestones."""
    import logging
    from common.progress import LoopProgress

    fake_clock = [1000.0]

    def _fake_time():
        return fake_clock[0]

    with (
        patch("common.progress.time.time", side_effect=_fake_time),
        caplog.at_level(logging.INFO, logger="lorrax.progress"),
    ):
        prog = LoopProgress(
            100, title="slow sweep", item_name="q-point",
            max_updates=5, enabled=True, max_interval_s=20.0,
        ).start()
        for step in range(1, 26):
            fake_clock[0] += 10.0  # 10 s/step -> fires every 2 steps between mask hits
            prog.step()
        prog.finish()

    bars = [
        r.getMessage() for r in caplog.records
        if (getattr(r, "lorrax", None) or {}).get("block") == "progress"
        and (getattr(r, "lorrax", None) or {}).get("phase") == "bar"
    ]
    # Mask alone for 100 steps / max_updates=5 only hits step 1 and 26 in [1..25];
    # time-interval fallback must add intermediate updates every ~20 s.
    assert len(bars) >= 10, f"expected >= 10 bars with 20s interval over 250s, got {len(bars)}"
    assert all(len(b) <= 92 for b in bars)


def test_qe2wfn_progress_reporter_time_fallback_and_worker_label(tmp_path, capsys):
    """qe2wfn _ProgressReporter prints 'workers' for mp pool and respects max_interval_s."""
    from file_io import qe2wfn
    from file_io.qe2wfn import _ProgressReporter

    qe2wfn._load_deps()

    meta = types.SimpleNamespace(
        save_dir=tmp_path,
        nrk=100,
        mnband=10,
        nspin=1,
        nspinor=1,
        flavor=2,
        gamma_only=False,
        kgrid=np.array([4, 4, 1], dtype=np.int32),
        sym_time_rev=np.zeros(1, dtype=np.int32),
        ntran=1,
        functional="PBE",
        xc_extensions=(),
        hybrid=None,
    )
    fake_mono = [100.0]
    with patch("file_io.qe2wfn.time.monotonic", side_effect=lambda: fake_mono[0]):
        with _ProgressReporter(
            enabled=True, total_items=100, item_label="kpts",
            total_bytes=1_000_000_000, max_interval_s=20.0,
        ) as rep:
            rep._is_tty = False
            rep.header(
                meta=meta, save_format="hdf5", out_path=tmp_path / "WFN.h5",
                ng=100, ngktot=1000, coeffs_bytes=1_000_000_000,
                backend="posix-direct", mpi_size=4, unit_label="worker",
            )
            fake_mono[0] = 125.0
            rep.update(3)  # 3% < 10% bucket, but 25s >= 20s -> must emit
            fake_mono[0] = 150.0
            rep.update(100)
    out = capsys.readouterr().out
    assert "(4 workers)" in out
    assert "(3/100 kpts" in out
    assert "(100/100 kpts" in out
