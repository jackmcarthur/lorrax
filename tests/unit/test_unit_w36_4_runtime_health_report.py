"""Wave 36.4 unit tests: compact ``RUNTIME HEALTH`` receipt in ``gwjax.out``."""
from __future__ import annotations

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401

import re
import sys
import types
from types import SimpleNamespace

from common import report_blocks as blocks
from gw.production_report import GWProductionReport, runtime_health_lines


def _rec(
    name: str,
    path: tuple[str, ...],
    inclusive: float,
    *,
    peak_self: float | None = None,
    host: float | None = None,
) -> dict:
    p_ranks = None if peak_self is None else [peak_self, peak_self * 0.9]
    h_ranks = None if host is None else [host, host * 0.95]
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
        "host": host,
        "host_rise": 0.0 if host is not None else None,
        "host_ranks": h_ranks,
        "host_rise_ranks": None,
    }


def _patch_clean_telemetry(
    monkeypatch,
    *,
    cache_stats: dict | None = None,
    budget_bytes: float = 40e9,
    decisions: list | None = None,
    mem_routes: list | None = None,
    mathdx_down: list | None = None,
    kdft_down: list | None = None,
) -> None:
    """Isolate live in-process telemetry lookups via monkeypatch (zero global leakage)."""
    from common import jax_compile_cache
    from distrib_la import Plan
    from lxkit import memory

    stats = (
        {
            "enabled": True,
            "hits": 12,
            "compiles": 2,
            "compile_secs": 12.0,
            "keys": [f"k{i}" for i in range(14)],
            "demotions": {},
        }
        if cache_stats is None
        else dict(cache_stats)
    )
    monkeypatch.setattr(jax_compile_cache, "compile_cache_stats", lambda: dict(stats))
    monkeypatch.setattr(memory, "run", lambda: {"budget": float(budget_bytes)})
    monkeypatch.setattr(memory, "routes", lambda: list(mem_routes or ()))
    monkeypatch.setattr(
        Plan,
        "routing_decisions",
        staticmethod(lambda: list(decisions or ())),
    )
    _md = list(mathdx_down or ())
    _kd = list(kdft_down or ())

    def _stub_kconv_demotions():
        out = {}
        if _md:
            out["kconv"] = f"nvidia-mathdx -> XLA: {_md[0]}"
        if _kd:
            key = "kconv(kdft)" if "kconv" in out else "kconv"
            out[key] = f"kdft -> XLA: {_kd[0]}"
        return out

    fft_stub = types.SimpleNamespace(
        _MATHDX_DOWN=_md,
        _KDFT_DOWN=_kd,
        kconv_demotions=_stub_kconv_demotions,
    )
    monkeypatch.setitem(sys.modules, "ffi.fft", fft_stub)


def test_runtime_health_clean_ok_receipt_in_gw_production_report(tmp_path, monkeypatch):
    """Healthy run prints compact 7-line RUNTIME HEALTH block with HEALTH OK right after TIMING."""
    _patch_clean_telemetry(
        monkeypatch,
        decisions=[SimpleNamespace(route="local-batch", platform="CUDA")],
    )
    records = [
        _rec("gw_jax.isdf", ("gw_jax.isdf",), 60.0, peak_self=12e9, host=4.0e9),
        _rec("gw_jax.zeta_fit_chunked", ("gw_jax.isdf", "gw_jax.zeta_fit_chunked"), 45.0, peak_self=18e9, host=5.2e9),
        _rec(
            "zeta_fit.mubatch.zstore_write",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "zeta_fit.mubatch.zstore_write"),
            9.0,
        ),
        _rec(
            "psi_G_store.gslot.read",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "psi_G_store.gslot.read"),
            4.0,
        ),
        _rec(
            "zeta_fit.mubatch.host_stage0",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "zeta_fit.mubatch.host_stage0"),
            3.0,
        ),
        _rec(
            "zeta_fit.mubatch.compile",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "zeta_fit.mubatch.compile"),
            5.0,
        ),
        _rec("gw_jax.V_q_compute", ("gw_jax.isdf", "gw_jax.V_q_compute"), 15.0, peak_self=10e9, host=5.0e9),
        _rec("gw_jax.screening", ("gw_jax.screening",), 80.0, peak_self=14e9, host=6.0e9),
        _rec("chi.compile", ("gw_jax.screening", "chi.compile"), 4.0, peak_self=14e9, host=6.0e9),
        _rec("chi.exec", ("gw_jax.screening", "chi.exec"), 36.0, peak_self=20e9, host=6.0e9),
        _rec("W.compile", ("gw_jax.screening", "W.compile"), 3.0, peak_self=16e9, host=6.0e9),
        _rec("W.exec", ("gw_jax.screening", "W.exec"), 37.0, peak_self=22e9, host=6.0e9),
        _rec("gw_jax.sigma", ("gw_jax.sigma",), 60.0, peak_self=24e9, host=6.4e9),
        _rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 60.0, peak_self=24e9, host=6.4e9),
    ]
    rt = SimpleNamespace(
        process_index=0,
        facts={
            "ffi_platform": "CUDA",
            "backend": "gpu",
            "device_kind": "NVIDIA A100-SXM4-40GB",
            "device_memory": {"budget": 40e9},
        },
    )
    out = tmp_path / "gwjax.out"
    rep = GWProductionReport(str(out), runtime=rt, debug=False, stdout=lambda *_a: None)
    rep.timings(records, wall=200.0)
    rep.close()

    txt = out.read_text(encoding="utf-8")
    lines = txt.splitlines()

    assert "TIMING" in txt and "RUNTIME HEALTH" in txt
    assert txt.index("TIMING") < txt.index("RUNTIME HEALTH")
    assert all(len(ln) <= blocks.WIDTH for ln in lines), (
        "Lines exceed WIDTH:\n" + "\n".join(f"({len(ln)}) {ln}" for ln in lines if len(ln) > blocks.WIDTH)
    )

    rh_idx = lines.index("RUNTIME HEALTH")
    rh_block = lines[rh_idx:]
    assert 6 <= len(rh_block) <= 8, f"Expected 6-8 lines in RUNTIME HEALTH, got {len(rh_block)}:\n{rh_block}"
    assert rh_block[1] == "-" * blocks.WIDTH
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in rh_block

    rh_text = "\n".join(rh_block)
    assert "kconv=mathdx, active_gemm=device; demotions: 0" in rh_text
    assert "dense_la=" not in rh_text
    assert "zstore_write 4.5% (15.0% Stg1)" in rh_text
    assert "gslot.read 2.0%" in rh_text
    assert "host_stage0 1.5%" in rh_text
    assert "12.0s (6.0% wall)" in rh_text
    assert "cache: 12 hits, 2 misses, 14 entries" in rh_text
    assert "HBM 24.00/40.00 GB (60%)" in rh_text
    assert "host RSS peak 6.40 GB" in rh_text

    # Non-trivial distributed/host-staged dense_la routes still surface in FFI & routes.
    dist_lines = runtime_health_lines(
        records,
        wall=200.0,
        runtime_facts=rt.facts,
        routing_decisions=[SimpleNamespace(route="distributed-face", platform="CUDA")],
    )
    assert any("dense_la=distributed-face" in ln for ln in dist_lines)
    assert all(len(ln) <= blocks.WIDTH for ln in dist_lines)

    # Existing TIMING stage-sum regex must remain completely unaffected by RUNTIME HEALTH.
    top_secs = []
    for ln in lines:
        m = re.match(r"^\s{2}([A-Za-z][^\n]*?)\s+(\d+\.\d{2})\s+\d+\.\d{2}%", ln)
        if m and not ln.startswith("    ") and m.group(1).strip().lower() != "total run":
            top_secs.append(float(m.group(2)))
    assert abs(sum(top_secs) - 200.0) < 0.05


def test_runtime_health_warns_on_ffi_demotions(tmp_path, monkeypatch):
    """FFI demotions > 0 trigger HEALTH WARN (both cache demotions and ffi.fft down slots, deduped)."""
    rt = SimpleNamespace(process_index=0, facts={"ffi_platform": "CUDA", "backend": "gpu"})

    # (a1) Recorded via common.jax_compile_cache.compile_cache_stats()["demotions"]
    _patch_clean_telemetry(
        monkeypatch,
        cache_stats={
            "enabled": True,
            "hits": 4,
            "compiles": 1,
            "keys": ["k1"],
            "demotions": {"kconv": "nvidia-mathdx -> XLA: nvrtc failed"},
        },
    )
    out1 = tmp_path / "dem1.out"
    rep1 = GWProductionReport(str(out1), runtime=rt, debug=False, stdout=lambda *_a: None)
    rep1.timings([], wall=50.0)
    rep1.close()
    txt1 = out1.read_text(encoding="utf-8")
    assert "kconv=XLA(demoted)" in txt1
    assert "demotions: 1 (kconv)" in txt1
    assert any(
        ln.startswith("  HEALTH           WARN (") and "1 FFI demotion: kconv" in ln
        for ln in txt1.splitlines()
    ), txt1

    # (a2) Direct ffi.fft._MATHDX_DOWN slot without cache demotion dict
    _patch_clean_telemetry(
        monkeypatch,
        cache_stats={"enabled": True, "hits": 0, "compiles": 0, "keys": [], "demotions": {}},
        mathdx_down=["probe failed"],
    )
    lines2 = runtime_health_lines([], wall=50.0, runtime_facts=rt.facts)
    joined2 = "\n".join(lines2)
    assert "demotions: 1 (kconv)" in joined2
    assert any(ln.startswith("  HEALTH           WARN (") and "1 FFI demotion" in ln for ln in lines2)

    # (a3) Both compile_cache_stats()["demotions"]["kconv"] and ffi.fft._MATHDX_DOWN -> deduped to 1
    _patch_clean_telemetry(
        monkeypatch,
        cache_stats={
            "enabled": True,
            "hits": 0,
            "compiles": 0,
            "keys": [],
            "demotions": {"kconv": "nvidia-mathdx -> XLA: probe failed"},
        },
        mathdx_down=["probe failed"],
    )
    lines3 = runtime_health_lines([], wall=50.0, runtime_facts=rt.facts)
    joined3 = "\n".join(lines3)
    assert "demotions: 1 (kconv)" in joined3
    assert "demotions: 2" not in joined3
    assert all(len(ln) <= blocks.WIDTH for ln in lines3)


def test_runtime_health_warns_on_excessive_compile_fraction(monkeypatch):
    """Compile warning fires iff total *.compile > 60 s AND > 25% of total wall (no double-count)."""
    _patch_clean_telemetry(monkeypatch)

    # Trigger: 45 + 25 + 10 = 80 s (> 60 s) out of 200 s = 40% (> 25%)
    warn_recs = [
        _rec("gw_jax.screening", ("gw_jax.screening",), 120.0),
        _rec("chi.compile", ("gw_jax.screening", "chi.compile"), 45.0),
        _rec("W.compile", ("gw_jax.screening", "W.compile"), 25.0),
        _rec("bank.compile.real_time", ("gw_jax.screening", "bank.compile.real_time"), 10.0),
        # Nested inside bank.compile.real_time: must NOT double-count!
        _rec(
            "nested.compile",
            ("gw_jax.screening", "bank.compile.real_time", "nested.compile"),
            9.0,
        ),
        _rec("gw_jax.sigma", ("gw_jax.sigma",), 80.0),
    ]
    lines_warn = runtime_health_lines(warn_recs, wall=200.0)
    joined_warn = "\n".join(lines_warn)
    assert "80.0s (40.0% wall)" in joined_warn
    assert any(
        ln.startswith("  HEALTH           WARN (") and "compile 80.0s/40% wall" in ln
        for ln in lines_warn
    ), joined_warn
    assert all(len(ln) <= blocks.WIDTH for ln in lines_warn)

    # Short run: 50 s / 100 s = 50% (> 25%) but <= 60 s -> OK
    short_recs = [_rec("chi.compile", ("gw_jax.screening", "chi.compile"), 50.0)]
    lines_short = runtime_health_lines(short_recs, wall=100.0)
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines_short

    # Long run: 70 s / 400 s = 17.5% (> 60 s) but <= 25% -> OK
    long_recs = [_rec("chi.compile", ("gw_jax.screening", "chi.compile"), 70.0)]
    lines_long = runtime_health_lines(long_recs, wall=400.0)
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines_long


def test_runtime_health_warns_on_excessive_zstore_write_stage1_wait(monkeypatch):
    """zstore_write > 30% of Stage 1 triggers HEALTH WARN; exact 30.0% stays OK; multi-flag <= 92 cols."""
    _patch_clean_telemetry(monkeypatch)

    # 35 s / 100 s Stage 1 = 35% (> 30%) even though only 11.7% of total wall (300 s)
    recs_warn = [
        _rec("gw_jax.isdf", ("gw_jax.isdf",), 100.0),
        _rec(
            "zeta_fit.mubatch.zstore_write",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "zeta_fit.mubatch.zstore_write"),
            35.0,
        ),
        _rec("gw_jax.screening", ("gw_jax.screening",), 200.0),
    ]
    lines_warn = runtime_health_lines(recs_warn, wall=300.0)
    joined_warn = "\n".join(lines_warn)
    assert "zstore_write 11.7% (35.0% Stg1)" in joined_warn
    assert any(
        ln.startswith("  HEALTH           WARN (") and "zstore_write 35% Stg1" in ln
        for ln in lines_warn
    ), joined_warn

    # Exact 30.0% boundary -> OK
    recs_ok = [
        _rec("gw_jax.isdf", ("gw_jax.isdf",), 100.0),
        _rec(
            "zeta_fit.mubatch.zstore_write",
            ("gw_jax.isdf", "gw_jax.zeta_fit_chunked", "zeta_fit.mubatch.zstore_write"),
            30.0,
        ),
    ]
    lines_ok = runtime_health_lines(recs_ok, wall=300.0)
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines_ok

    # All 4 warnings at once still fit on one line <= blocks.WIDTH (92 chars)
    all_warn_recs = [
        _rec("gw_jax.isdf", ("gw_jax.isdf",), 100.0, peak_self=45e9, host=12e9),
        _rec(
            "zeta_fit.mubatch.zstore_write",
            ("gw_jax.isdf", "zeta_fit.mubatch.zstore_write"),
            45.0,
        ),
        _rec("chi.compile", ("gw_jax.screening", "chi.compile"), 85.0),
    ]
    lines_all = runtime_health_lines(
        all_warn_recs,
        wall=200.0,
        demotions={"kconv": "mathdx -> XLA", "active_gemm": "fallback"},
        budget_gb=40.0,
        platform="CUDA",
    )
    assert len(lines_all) == 5
    assert all(len(ln) <= blocks.WIDTH for ln in lines_all), lines_all
    health_ln = lines_all[-1]
    assert health_ln.startswith("  HEALTH           WARN (") and health_ln.endswith(")")
    assert "FFI demotion" in health_ln and "compile" in health_ln and "zstore_write" in health_ln


def test_runtime_health_zero_crash_on_empty_minimal_and_mock_inputs(tmp_path, monkeypatch):
    """Empty, None, dict-shaped, malformed, and failing telemetry lookups never raise."""
    from common import jax_compile_cache
    from distrib_la import Plan
    from lxkit import memory

    def _boom(*_a, **_kw):
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr(jax_compile_cache, "compile_cache_stats", _boom)
    monkeypatch.setattr(memory, "run", _boom)
    monkeypatch.setattr(memory, "routes", _boom)
    monkeypatch.setattr(Plan, "routing_decisions", staticmethod(_boom))
    monkeypatch.setitem(sys.modules, "ffi.fft", None)

    inputs = [
        (None, None),
        ([], 0.0),
        ({}, 10.0),
        ({"gw_jax.isdf": 100.0, "zeta_fit.mubatch.zstore_write": 35.0}, 100.0),
        (
            [
                {"name": ""},
                {"missing_name": 1.0},
                "not-a-dict",
                {"name": "chi.compile", "inclusive": "not-a-number"},
                {"name": "W.compile", "seconds": None},
                {"name": "psi_G_store.gslot.read", "seconds": float("nan")},
            ],
            -5.0,
        ),
    ]
    for recs, wall_val in inputs:
        lines = runtime_health_lines(recs, wall=wall_val)
        assert len(lines) == 5
        assert all(len(ln) <= blocks.WIDTH for ln in lines), lines
        assert any(ln.startswith("  HEALTH           ") for ln in lines)

    # Dict-shaped input with 35% zstore_write still flags WARN even without list records
    dict_lines = runtime_health_lines(
        {"gw_jax.isdf": 100.0, "zeta_fit.mubatch.zstore_write": 35.0},
        wall=100.0,
    )
    assert any(ln.startswith("  HEALTH           WARN (") and "zstore_write" in ln for ln in dict_lines)

    # GWProductionReport.timings() with empty records and minimal runtime stub lacking .facts
    out = tmp_path / "minimal.out"
    rep = GWProductionReport(str(out), runtime=SimpleNamespace(process_index=0), debug=False, stdout=lambda *_a: None)
    rep.timings([], wall=0.0)
    rep.close()
    txt = out.read_text(encoding="utf-8")
    assert "RUNTIME HEALTH" in txt
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in txt
    assert all(len(ln) <= blocks.WIDTH for ln in txt.splitlines())
