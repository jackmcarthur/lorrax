"""Unit tests for Wave 21 Workstream E: honest preflight memory inventory,
``lxkit.memory`` admission/room hardening, ``aot_memory.compiled_peak_summary``,
``tools/hbm_ledger.py``, and ``tools/rocm_telemetry_analyze.py``.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

_REPO = Path(__file__).resolve().parents[2]


def _load_tool(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Preflight MEMORY banner honesty & stage_inventory post-W21 updates
# ---------------------------------------------------------------------------


def test_preflight_memory_banner_uses_n_parent_and_exposes_all_stages():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH
    from gw import production_report as pr
    from gw import stage_inventory as inv

    # Large Frontier-scale 8x8 ROCm deck: n_parent << nk, big N_mu & nb_chi.
    lines_par, routes = pr.memory_budget_table_lines(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=400, nb_chi=3200, n_mu=45000, nspinor=2,
        mesh_shape=(8, 8), budget_bytes=48.99e9, platform="ROCM",
        ngkmax=180000, sys_dim=2, compute_mode="gn_ppm", fft_grid=(128, 128, 192),
        kgrid=(3, 3, 1), persist_w0=True,
    )
    assert all(len(ln) <= WIDTH for ln in lines_par), [ln for ln in lines_par if len(ln) > WIDTH]
    joined = "\n".join(lines_par)
    for token in ("Resident psi & V(q)", "ISDF zeta & V(q)", "Screening chi0 & W",
                  "Self-energy Sigma", "QP Hamiltonian", "minimum GPUs"):
        assert token in joined, f"Missing stage/header token {token!r} in:\n{joined}"
    assert "npar=5" in joined
    assert len(routes) == 3

    # Verify n_parent < nk lowers resident carriers honestly relative to n_parent == nk.
    lines_full, _ = pr.memory_budget_table_lines(
        nk=9, n_parent=9, nq_irr=5, nb_sigma=400, nb_chi=3200, n_mu=45000, nspinor=2,
        mesh_shape=(8, 8), budget_bytes=48.99e9, platform="ROCM",
        ngkmax=180000, sys_dim=2, compute_mode="gn_ppm", fft_grid=(128, 128, 192),
        kgrid=(3, 3, 1), persist_w0=True,
    )
    assert "npar=9" in "\n".join(lines_full)

    # Verify calibrated MoS2 8x8 A100-80GB & CrI3 T2r MI250X predictions and min_square_p.
    mos2_p16 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.23e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert mos2_p16.min_square_p == 9
    assert 30e9 <= mos2_p16.peak_bytes <= 50e9
    mos2_p4 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=66.23e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert mos2_p4.min_square_p == 9
    warn_p4 = mp.memory_plan_warning(mos2_p4)
    assert warn_p4 is not None and "P = 9" in (warn_p4.fix or "")
    cri3_t2r = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=9, nb_sigma=144, nb_chi=3009, n_mu=11424, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=49.01e9, limit_bytes=60.18e9, total_bytes=68.70e9,
        backend="ROCM", ngkmax=45000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(48, 48, 144), kgrid=(3, 3, 1), trs_allowed=False,
    )
    assert cri3_t2r.min_square_p in (1, 4)
    assert 20e9 <= cri3_t2r.peak_bytes <= 42e9

    # Verify stage_inventory exposes W persist and honors custom budget/platform without mutating live memory.
    from lxkit import memory
    saved_sink = memory._HOOK.get("sink")
    sentinel = lambda *_a, **_k: None
    memory.set_sink(sentinel)
    try:
        deck = inv.Deck(
            nk=4, n_parent=2, nq=2, ns=2, nb=3264, nb_qp=832, ng=229376,
            fft=(128, 128, 250), nmu=16320, kgrid=(2, 2, 1), sys_dim=2,
        )
        prices_rocm = inv.stage_prices(deck, 4, budget=48.99e9, platform="ROCM")
        assert "W persist" in prices_rocm
        # Wave 25B: ROCm BFC pool_reservation already withholds distributed_context outside bytes_limit.
        assert dict(prices_rocm["W"])["distributed"].outside.fixed == pytest.approx(0.0)
        prices_cuda = inv.stage_prices(deck, 4, budget=63.4e9, platform="CUDA")
        assert dict(prices_cuda["W"])["distributed"].outside.fixed == pytest.approx(3.6e9)
        assert memory._HOOK.get("sink") is sentinel
    finally:
        memory.set_sink(saved_sink)


def test_preflight_memory_banner_never_clamps_overbudget_peak():
    """An over-budget deck must show >100% peak and negative headroom instead of clamping to budget."""
    from gw import production_report as pr

    lines, _ = pr.memory_budget_table_lines(
        nk=64, n_parent=64, nq_irr=16, nb_sigma=512, nb_chi=10000, n_mu=12000, nspinor=2,
        mesh_shape=(4, 4), budget_bytes=31.58 * (1 << 30),
        platform="ROCM", ngkmax=20000,
    )
    assert "-" in lines[1] and "free)" in lines[1], f"Expected negative headroom in {lines[1]!r}"


# ---------------------------------------------------------------------------
# 2. lxkit.memory.admit ModuleDoesNotFit fallback & memory.room hardening
# ---------------------------------------------------------------------------


def test_memory_admit_catches_module_does_not_fit_and_falls_back():
    from lxkit import memory
    from runtime.aot_memory import ModuleDoesNotFit

    saved_run = dict(memory._RUN)
    try:
        memory.reset()
        memory.set_budget(40e9, limit_bytes=50e9)
        tried: list[int] = []

        def price_width(w: int):
            tried.append(w)
            if w >= 4:
                raise ModuleDoesNotFit(f"width={w} exceeds 64 GB card")
            return memory.priced(w * 2e9, f"width={w}")

        chosen = memory.admit(
            "canonical Coulomb all-q validation",
            [(w, lambda w=w: price_width(w)) for w in (9, 4, 2, 1)],
            room_bytes=10e9,
        )
        assert chosen == 2
        assert tried == [9, 4, 2]
        route_rows = [r for r in memory.routes() if r["site"] == "canonical Coulomb all-q validation"]
        assert route_rows and "ModuleDoesNotFit" in route_rows[-1]["reason"]

        # Re-raise if ALL routes fail with ModuleDoesNotFit.
        with pytest.raises(ModuleDoesNotFit, match="width=1"):
            memory.admit(
                "all-refused stage",
                [(w, lambda w=w: (_ for _ in ()).throw(ModuleDoesNotFit(f"width={w} too big")))
                 for w in (4, 1)],
                room_bytes=10e9,
            )

        # Non-ModuleDoesNotFit errors propagate immediately (never swallowed).
        with pytest.raises(ValueError, match="bad shape"):
            memory.admit(
                "bad-route stage",
                [("a", lambda: (_ for _ in ()).throw(ValueError("bad shape"))),
                 ("b", lambda: memory.priced(1e9, "fallback"))],
                room_bytes=10e9,
            )
    finally:
        memory.reset(run=True)
        memory._RUN.update(saved_run)


def test_memory_room_accounts_for_second_context_and_bfc_fragmentation(monkeypatch):
    from lxkit import memory

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    try:
        # 1. CUDA distributed resolve records second_context (1.98 GB) and room() withholds it.
        fake_cuda_leg = SimpleNamespace(
            accelerator=True,
            outside_allowance=3.6e9,
            distributed_context=(3.6e9, "ctx1"),
            second_context=(1.98e9, "ctx2"),
            memory_reserve=0.0,
            node_devices=4,
        )
        fake_cuda_dev = SimpleNamespace(
            platform="gpu",
            device_kind="NVIDIA A100-SXM4-80GB",
            memory_stats=lambda: {"bytes_in_use": 10_000_000_000},
        )
        monkeypatch.setattr(memory, "_leg", lambda: fake_cuda_leg)
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_cuda_dev])
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        budget = memory.resolve(total=80e9, agree=lambda x: x)
        assert memory.run()["second_context"] == pytest.approx(1.98e9)
        room_val = memory.room(bucketed=False)
        assert abs(room_val - (budget - 1.98e9 - 10e9)) <= 2

        # When leg.second_context is 0, second_context is 0 and room() deducts only bytes_in_use.
        fake_cuda_leg_zero = SimpleNamespace(**{**vars(fake_cuda_leg), "second_context": (0.0, "")})
        monkeypatch.setattr(memory, "_leg", lambda: fake_cuda_leg_zero)
        budget_loc = memory.resolve(total=80e9, agree=lambda x: x)
        assert memory.run()["second_context"] == 0.0
        assert abs(memory.room(bucketed=False) - (budget_loc - 10e9)) <= 2

        # 2. BFC fragmentation cap: when largest_free_block_bytes < budget - bytes_in_use
        #    and the arena is fully mapped (pool_bytes == bytes_limit), room() drops to lfb.
        fake_rocm_leg = SimpleNamespace(
            accelerator=True,
            outside_allowance=4.92e9,
            distributed_context=(3.6e9, "rccl"),
            second_context=(0.0, ""),
            memory_reserve=0.18567,
            node_devices=8,
        )
        bfc_stats = {
            "bytes_limit": 60_000_000_000,
            "pool_bytes": 60_000_000_000,
            "bytes_in_use": 20_000_000_000,
            "largest_free_block_bytes": 12_000_000_000,
        }
        fake_rocm_dev = SimpleNamespace(
            platform="gpu",
            device_kind="AMD Instinct MI250X",
            memory_stats=lambda: dict(bfc_stats),
        )
        monkeypatch.setattr(memory, "_leg", lambda: fake_rocm_leg)
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_rocm_dev])
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "bfc")
        memory.resolve(total=68.7e9, agree=lambda x: x)
        assert memory.room(bucketed=False) == 12_000_000_000

        # When unfragmented (lfb = 40 GB > budget - in_use), room() stays budget - in_use.
        bfc_stats["largest_free_block_bytes"] = 40_000_000_000
        expected_unfrag = int(round(memory.run()["budget"] - 20_000_000_000))
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2

        # ROCm JAX 0.9.1 PJRT BFC reports largest_free_block_bytes=0 even when
        # pool_bytes >> bytes_in_use; room() must NOT collapse to 0.
        bfc_stats["largest_free_block_bytes"] = 0
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2

        # Missing pool_bytes must also skip the BFC cap (never fabricate unmapped=0).
        bfc_stats["pool_bytes"] = 0
        bfc_stats["largest_free_block_bytes"] = 1024
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)


# ---------------------------------------------------------------------------
# 3. runtime.aot_memory.compiled_peak_summary
# ---------------------------------------------------------------------------


def test_compiled_peak_summary_structure_and_exact_arithmetic():
    from runtime.aot_memory import compiled_new_bytes, compiled_peak_summary

    @jax.jit
    def f(x, y):
        return jnp.dot(x, y) + x

    sds = jax.ShapeDtypeStruct((32, 32), jnp.complex128)
    compiled = f.lower(sds, sds).compile()
    extra = 4096
    s = compiled_peak_summary(compiled, name="dot_plus_x", extra=extra)
    required = {
        "name", "temp_bytes", "argument_bytes", "output_bytes",
        "alias_bytes", "new_bytes", "total_bytes", "fft_scratch_bytes", "extra_bytes",
    }
    assert set(s) == required
    assert s["name"] == "dot_plus_x"
    assert s["extra_bytes"] == extra
    assert s["new_bytes"] == compiled_new_bytes(compiled, extra=extra)
    assert s["total_bytes"] == (
        s["temp_bytes"] + s["argument_bytes"] + s["output_bytes"]
        - s["alias_bytes"] + s["fft_scratch_bytes"] + extra
    )


# ---------------------------------------------------------------------------
# 4. tools/hbm_ledger.py & tools/rocm_telemetry_analyze.py unit tests
# ---------------------------------------------------------------------------


def test_hbm_ledger_parses_all_sources_and_matches_regression_gate(tmp_path):
    hl = _load_tool("tools/hbm_ledger.py", "hbm_ledger_test_mod")
    rg = _load_tool("tools/regression_gate.py", "regression_gate_test_mod")

    mem_path = tmp_path / "memtrace.jsonl"
    mem_path.write_text(
        "\n".join(
            [
                json.dumps({
                    "name": "gw_jax.screening",
                    "depth": 0,
                    "peak": {"live": 2_000_000_000, "in_use": 2_500_000_000, "peak": 3_000_000_000},
                    "close": {"live": 1_000_000_000, "in_use": 1_000_000_000, "peak": 3_000_000_000},
                    "runs": [{"program": "jit_dyson", "temp": 900_000_000, "argument": 500_000_000,
                              "output": 500_000_000, "alias": 500_000_000}],
                    "measured": 2_800_000_000,
                    "t_open": 10.0,
                    "t_close": 14.5,
                }),
                json.dumps({
                    "name": "W.exec",
                    "depth": 1,
                    "peak": {"live": 1_800_000_000, "in_use": 2_400_000_000, "peak": 2_900_000_000},
                    "close": {"live": 1_000_000_000, "in_use": 1_000_000_000, "peak": 2_900_000_000},
                    "runs": [{"program": "jit_dyson", "temp": 900_000_000, "argument": 500_000_000,
                              "output": 500_000_000, "alias": 500_000_000}],
                    "measured": 2_750_000_000,
                    "t_open": 11.0,
                    "t_close": 14.0,
                }),
            ]
        ) + "\n",
        encoding="utf-8",
    )

    xla_dir = tmp_path / "xla_dump"
    xla_dir.mkdir()
    # Both CUDA and ROCm buffer-assignment formats
    (xla_dir / "module_0001.jit_dyson.gpu_after_optimizations-buffer-assignment.txt").write_text(
        "BufferAssignment:\n"
        "Total bytes used: 1400000000 (1.30GiB)\n"
        "Peak memory: 1380000000 (1.29GiB)\n"
        "allocation 0: size 500000000, parameter 0, shape |c128[4,2048,2048]| at ShapeIndex {}:\n"
        " value: <0 V_flat @0> (size=500000000,offset=0): c128[4,2048,2048]{2,1,0}\n"
        "allocation 1: size 900000000, preallocated-temp:\n"
        " value: <7 custom-call.lu @0> (size=600000000,offset=0): c128[4,2048,2048]{2,1,0}\n"
        " value: <8 fusion.sub @0> (size=300000000,offset=600000000): f64[2048,2048]{1,0}\n",
        encoding="utf-8",
    )
    (xla_dir / "module_0002.jit_sigma.rocm_after_optimizations-buffer-assignment.txt").write_text(
        "BufferAssignment:\n"
        "Total bytes used: 2100000000 (1.96GiB)\n"
        "Maximum heap size: 2050000000 bytes\n"
        "allocation 0: size 1500000000, color 0, preallocated temp:\n"
        " value: <3 %all-gather.9 (size=1500000000,offset=0): c128[8,4096,2048]{2,1,0}>\n"
        "allocation 1: size 600000000, output shape is |c128[8,1024,1024]|, maybe-live-out:\n"
        " value: <9 %dot.4 @0> (size=600000000,offset=0): c128[8,1024,1024]{2,1,0}\n",
        encoding="utf-8",
    )

    census_path = tmp_path / "rank0.json"
    census_path.write_text(
        json.dumps({
            "wall": 20.0,
            "rows": [
                {"kind": "warn:UserWarning", "stage": "W.exec", "site": [], "n": 3, "bytes": 0,
                 "extra": ["Some donated buffers were not usable: ..."]},
                {"kind": "sync:jax.block_until_ready", "stage": "W.exec", "site": [], "n": 7, "bytes": 0},
                {"kind": "h2d_device_put", "stage": "W.exec", "site": [], "n": 2, "bytes": 8_000_000},
                {"kind": "d2h", "stage": "W.exec", "site": [], "n": 4, "bytes": 2_000_000},
            ],
        }),
        encoding="utf-8",
    )
    clog_path = tmp_path / "compile.log"
    clog_path.write_text(
        "Finished tracing dyson for jit in 0.25 sec\n"
        "Compiling jit(dyson) with global shapes and types (ShapedArray(complex128[4,2048,2048]),).\n"
        "Finished XLA compilation of jit(dyson) in 2.40 sec\n"
        "Compiling jit(dyson) with global shapes and types (ShapedArray(complex128[4,2048,2048]),).\n"
        "Finished XLA compilation of jit(dyson) in 2.10 sec\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "ledger"
    assert hl.main([
        "--out", str(out_dir),
        "--memtrace", str(mem_path),
        "--xla-dump", str(xla_dir),
        "--census", str(census_path),
        "--compile-log", str(clog_path),
        "--label", "unit_test",
    ]) == 0

    rows = [json.loads(ln) for ln in (out_dir / "hbm_ledger.jsonl").read_text().splitlines() if ln.strip()]
    assert len(rows) == 2
    assert rows[0]["program"] == "sigma" and rows[0]["xla_peak_bytes"] == 2_050_000_000
    assert rows[1]["program"] == "jit_dyson" and rows[1]["stage"] == "W.exec" and rows[1]["calls"] == 1
    assert rows[1]["top_allocations"][0]["op"] == "custom-call.lu"

    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["census"]["donated_warnings"] == 3
    assert metrics["census"]["host_syncs"] == 7
    assert metrics["compile"]["exact_duplicate_recompiles"] == 1
    # Compatible directly with tools/regression_gate.py
    verdict = rg.evaluate_gate(metrics, metrics)
    assert verdict.passed and verdict.n_checked >= 8


def test_rocm_telemetry_analyze_per_gcd_stage_alignment_and_idle_bubbles(tmp_path):
    rt = _load_tool("tools/rocm_telemetry_analyze.py", "rocm_telemetry_test_mod")

    tel_path = tmp_path / "telemetry.jsonl"
    mem_path = tmp_path / "memtrace.jsonl"
    out_path = tmp_path / "summary.json"

    # Includes a 30ms brief dip (filtered out by >50ms threshold) and a 500ms bubble (kept).
    raw_samples = [
        (500.00, 95, 30_000_000_000, "380.0", 92, 31_000_000_000, "N/A"),
        (500.02, 1,  30_000_000_000, "150.0", 90, 31_000_000_000, "N/A"),  # 20ms dip on card0 -> ignored!
        (500.04, 93, 35_000_000_000, "395.0", 91, 36_000_000_000, "N/A"),
        (500.29, 3,  45_000_000_000, "130.0", 2,  47_000_000_000, "N/A"),  # 500ms bubble starts
        (500.54, 0,  45_000_000_000, "125.0", 0,  47_000_000_000, "N/A"),
        (500.79, 89, 61_500_000_000, "450.0", 87, 62_300_000_000, "N/A"),
    ]
    tel_path.write_text(
        "\n".join(
            json.dumps({
                "ts": ts,
                "host": "frontier0042",
                "cards": {
                    "card0": {
                        "GPU use (%)": str(u0),
                        "VRAM Total Memory (B)": "68702699520",
                        "VRAM Total Used Memory (B)": str(v0),
                        "Current Socket Graphics Package Power (W)": p0,
                        "Temperature (Sensor junction) (C)": "67.0",
                    },
                    "card1": {
                        "GPU use (%)": str(u1),
                        "VRAM Total Memory (B)": "68702699520",
                        "VRAM Total Used Memory (B)": str(v1),
                        "Current Socket Graphics Package Power (W)": p1,
                        "Temperature (Sensor junction) (C)": "69.0",
                    },
                },
            })
            for ts, u0, v0, p0, u1, v1, p1 in raw_samples
        ) + "\n",
        encoding="utf-8",
    )
    mem_path.write_text(
        "\n".join([
            json.dumps({"name": "gw_jax.isdf", "depth": 0, "t_open": 499.95, "t_close": 500.60}),
            json.dumps({"name": "sigma.tau_sweep", "depth": 0, "t_open": 500.61, "t_close": 500.90}),
        ]) + "\n",
        encoding="utf-8",
    )

    assert rt.main([
        "analyze", "--telemetry", str(tel_path), "--memtrace", str(mem_path), "--out", str(out_path)
    ]) == 0

    summary = json.loads(out_path.read_text())
    assert summary["per_gcd"]["card0"]["max_vram_gb"] == pytest.approx(61.5)
    assert summary["per_gcd"]["card1"]["max_vram_gb"] == pytest.approx(62.3)
    assert summary["per_gcd"]["card0"]["max_power_w"] == pytest.approx(450.0)
    assert summary["per_gcd"]["card1"]["mean_power_w"] is None
    assert summary["per_stage"]["sigma.tau_sweep"]["max_vram_gb"] == pytest.approx(62.3)
    assert summary["per_stage"]["gw_jax.isdf"]["max_vram_gb"] == pytest.approx(47.0)

    with (tmp_path / "idle_intervals.csv").open("r", encoding="utf-8") as fh:
        idle = list(csv.DictReader(fh))
    # Only the 500ms bubble on card0 & card1 (> 50ms); the 20ms dip on card0 was filtered out!
    assert len(idle) == 2, idle
    assert all(float(r["duration_ms"]) > 50.0 and r["stage"] == "gw_jax.isdf" for r in idle)


def test_rocm_telemetry_handles_frontier_t_smi_system_multinode_and_parent_idle(tmp_path):
    rt = _load_tool("tools/rocm_telemetry_analyze.py", "rocm_telemetry_test_mod2")

    tel_path = tmp_path / "frontier_multi.jsonl"
    mem_path = tmp_path / "memtrace_nested.jsonl"
    out_path = tmp_path / "summary.json"

    rows = [
        {"t": 100.0, "host": "frontier01", "smi": {
            "system": {"Driver version": "6.10"},
            "card0": {"GPU use (%)": "90", "VRAM Total Used Memory (B)": "20000000000"},
        }},
        {"t": 100.5, "host": "frontier01", "smi": {
            "system": {"Driver version": "6.10"},
            "card0": {"GPU use (%)": "0", "VRAM Total Used Memory (B)": "20000000000"},
        }},
        {"t": 101.0, "host": "frontier01", "smi": {
            "system": {"Driver version": "6.10"},
            "card0": {"GPU use (%)": "95", "VRAM Total Used Memory (B)": "30000000000"},
        }},
        {"t": 100.0, "host": "frontier02", "smi": {
            "card0": {"GPU use (%)": "80", "VRAM Total Used Memory (B)": "25000000000"},
        }},
        {"t": 101.0, "host": "frontier02", "smi": {
            "card0": {"GPU use (%)": "85", "VRAM Total Used Memory (B)": "28000000000"},
        }},
    ]
    tel_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    mem_path.write_text(
        "\n".join([
            json.dumps({"name": "gw_jax.sigma", "depth": 0, "t_open": 99.9, "t_close": 101.2}),
            json.dumps({"name": "sigma.tau_sweep", "depth": 1, "t_open": 100.2, "t_close": 100.8}),
        ]) + "\n",
        encoding="utf-8",
    )
    assert rt.main([
        "analyze", "--telemetry", str(tel_path), "--memtrace", str(mem_path), "--out", str(out_path)
    ]) == 0
    summary = json.loads(out_path.read_text())
    assert "system" not in summary["per_gcd"]
    assert set(summary["per_gcd"]) == {"frontier01:card0", "frontier02:card0"}
    # Parent stage gw_jax.sigma must inherit the clipped idle bubble from child sigma.tau_sweep.
    assert summary["per_stage"]["sigma.tau_sweep"]["idle_total_s"] > 0.4
    assert summary["per_stage"]["gw_jax.sigma"]["idle_total_s"] >= (
        summary["per_stage"]["sigma.tau_sweep"]["idle_total_s"]
    )

