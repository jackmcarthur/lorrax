"""Wave 38 unit tests: unified RUNTIME HEALTH, process-wide I/O telemetry, and startup storage preflight.

Strictly pure-Python / lightweight tests (zero JAX compilation, zero GPU calls).
"""
from __future__ import annotations

import runtime  # noqa: F401

import errno
import os
import stat
import subprocess
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

from common import report_blocks as blocks
from common.production_report import ProductionReport
from common.runtime_health import runtime_health_lines
from file_io import _rank_local_scratch as rls
from runtime.run_session import RunSession


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _patch_clean_telemetry(
    monkeypatch,
    *,
    cache_stats: dict | None = None,
    budget_bytes: float = 40e9,
    decisions: list | None = None,
    mem_routes: list | None = None,
) -> None:
    """Isolate live telemetry lookups cleanly with zero global state leakage."""
    from common import jax_compile_cache

    stats = (
        {
            "enabled": True,
            "hits": 8,
            "compiles": 1,
            "compile_secs": 2.5,
            "keys": ["k0", "k1"],
            "demotions": {},
            "publish_errors": [],
            "hit_divergence_events": [],
        }
        if cache_stats is None
        else dict(cache_stats)
    )
    monkeypatch.setattr(jax_compile_cache, "compile_cache_stats", lambda: dict(stats))
    try:
        from distrib_la import Plan
        from lxkit import memory

        monkeypatch.setattr(memory, "run", lambda: {"budget": float(budget_bytes)})
        monkeypatch.setattr(memory, "routes", lambda: list(mem_routes or ()))
        monkeypatch.setattr(
            Plan,
            "routing_decisions",
            staticmethod(lambda: list(decisions or ())),
        )
    except Exception:  # noqa: BLE001 — fallback when optional service deps are absent
        fake_lx_mem = types.SimpleNamespace(
            run=lambda: {"budget": float(budget_bytes)},
            routes=lambda: list(mem_routes or ()),
        )
        monkeypatch.setitem(sys.modules, "lxkit", types.SimpleNamespace(memory=fake_lx_mem))
        fake_plan = types.SimpleNamespace(
            routing_decisions=staticmethod(lambda: list(decisions or ())),
            reset_routing_decisions=staticmethod(lambda: None),
        )
        monkeypatch.setitem(sys.modules, "distrib_la", types.SimpleNamespace(Plan=fake_plan))
    monkeypatch.setitem(
        sys.modules,
        "ffi.fft",
        types.SimpleNamespace(_MATHDX_DOWN=[], _KDFT_DOWN=[]),
    )


# ---------------------------------------------------------------------------
# 1. Process-wide I/O health counters & canonical choke points
# ---------------------------------------------------------------------------


def test_io_health_thread_safety_and_reset():
    """record_io_health / io_health_stats / reset_io_health_stats are thread-safe and return copies."""
    rls.reset_io_health_stats()
    snap0 = rls.io_health_stats()
    assert snap0 == {
        "o_direct_open_fallbacks": 0,
        "o_direct_einval_fallbacks": 0,
        "sync_file_range_fallbacks": 0,
        "contig_read_fallbacks": 0,
        "bytes_written": 0,
        "bytes_read": 0,
    }
    # Shallow copy isolation: mutating snapshot must not affect global state.
    snap0["bytes_written"] = 999999
    assert rls.io_health_stats()["bytes_written"] == 0

    n_threads = 8
    n_iters = 250
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(n_iters):
                rls.record_io_health("bytes_written", 16)
                rls.record_io_health("o_direct_open_fallbacks")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap1 = rls.io_health_stats()
    assert snap1["bytes_written"] == n_threads * n_iters * 16
    assert snap1["o_direct_open_fallbacks"] == n_threads * n_iters

    rls.reset_io_health_stats()
    assert all(v == 0 for v in rls.io_health_stats().values())


def test_io_health_choke_points_pread_pwrite_odirect_and_sync_file_range(tmp_path, monkeypatch):
    """Canonical choke points increment bytes_written, bytes_read, O_DIRECT, and sync_file_range counters."""
    rls.reset_io_health_stats()

    # 1. pwrite_exact & pread_exact increment exact byte totals.
    f_io = tmp_path / "exact.bin"
    fd = os.open(str(f_io), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        src = np.arange(1024, dtype=np.uint8)
        dst = np.zeros_like(src)
        rls.pwrite_exact(fd, src, 0, src.nbytes)
        rls.pread_exact(fd, dst, 0, dst.nbytes)
        np.testing.assert_array_equal(dst, src)
    finally:
        os.close(fd)
    st = rls.io_health_stats()
    assert st["bytes_written"] == 1024
    assert st["bytes_read"] == 1024

    # 2. sync_file_range_flush fallback to fdatasync/fsync increments sync_file_range_fallbacks.
    rls.reset_io_health_stats()
    f_sfr = tmp_path / "sfr.bin"
    fd2 = os.open(str(f_sfr), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.pwrite(fd2, b"abcd", 0)
        with monkeypatch.context() as mp:
            mp.setattr(rls, "_LIBC_INIT", True)
            mp.setattr(rls, "_LIBC_SYNC_FILE_RANGE", None)
            rls.sync_file_range_flush(fd2, 0, 4)
    finally:
        os.close(fd2)
    assert rls.io_health_stats()["sync_file_range_fallbacks"] == 1

    # 3. O_DIRECT open fallback increments o_direct_open_fallbacks.
    rls.reset_io_health_stats()
    real_open = os.open
    o_direct = getattr(os, "O_DIRECT", 0)
    if o_direct:
        def _fail_direct_open(path, flags, mode=0o777, *args, **kwargs):
            if flags & o_direct:
                raise OSError(errno.EINVAL, "O_DIRECT unsupported")
            return real_open(path, flags, mode, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(os, "open", _fail_direct_open)
            sc = rls.RankLocalScratchFile(
                scratch_dir=str(tmp_path),
                tag="od_open",
                total_bytes=4096,
                direct=True,
                collective_close=False,
                agree=False,
                mounts=((os.path.realpath(str(tmp_path)), "ext4"),),
            )
            try:
                sc.ensure_open()
                assert not sc.direct
            finally:
                sc.close(agree=False)
        assert rls.io_health_stats()["o_direct_open_fallbacks"] == 1

    # 4. _switch_to_buffered (O_DIRECT EINVAL runtime fallback) increments o_direct_einval_fallbacks once.
    rls.reset_io_health_stats()
    sc2 = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path),
        tag="od_einval",
        total_bytes=4096,
        direct=False,
        collective_close=False,
        agree=False,
        mounts=((os.path.realpath(str(tmp_path)), "ext4"),),
    )
    try:
        fd3 = sc2.ensure_open()
        assert fd3 is not None
        sc2.direct = True
        sc2._switch_to_buffered(fd3)
        # Second call is a no-op (already buffered) -> must not double count.
        sc2._switch_to_buffered(fd3)
        assert not sc2.direct
    finally:
        sc2.close(agree=False)
    assert rls.io_health_stats()["o_direct_einval_fallbacks"] == 1


def test_gather_io_health_stats_cross_rank_reduction(monkeypatch):
    """gather_io_health_stats takes max over fallback counters and sum over R/W bytes."""
    rls.reset_io_health_stats()
    rls.record_io_health("bytes_written", 100)
    rls.record_io_health("bytes_read", 200)
    rls.record_io_health("o_direct_open_fallbacks", 1)

    # Single-rank / unloaded jax path returns local snapshot directly.
    fake_jax_1 = types.SimpleNamespace(process_count=lambda: 1)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "jax", fake_jax_1)
        assert rls.gather_io_health_stats()["bytes_written"] == 100

    # Multi-rank path reduces via common.collectives.all_gather_processes (max fallbacks, sum bytes).
    fake_jax_4 = types.SimpleNamespace(process_count=lambda: 4)
    fake_table = np.array([
        [1, 0, 0, 2, 100, 200],
        [0, 3, 0, 0, 150, 250],
        [0, 1, 4, 1, 250, 300],
        [0, 0, 0, 0, 500, 250],
    ], dtype=np.int64)
    fake_coll = types.SimpleNamespace(all_gather_processes=lambda _v: fake_table)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "jax", fake_jax_4)
        mp.setitem(sys.modules, "common.collectives", fake_coll)
        agg = rls.gather_io_health_stats()
    assert agg == {
        "o_direct_open_fallbacks": 1,
        "o_direct_einval_fallbacks": 3,
        "sync_file_range_fallbacks": 4,
        "contig_read_fallbacks": 2,
        "bytes_written": 1000,
        "bytes_read": 1000,
    }


# ---------------------------------------------------------------------------
# 2. Unified runtime_health_lines self-audit & ProductionReport inheritance
# ---------------------------------------------------------------------------


def test_runtime_health_lines_hbm_tolerance_io_fallbacks_and_cache_errors(monkeypatch):
    """HBM passes at 1.01*budget, flags > 1.02*budget; flags I/O fallbacks & cache errors; clean => OK."""
    _patch_clean_telemetry(monkeypatch, budget_bytes=6.0e9)
    rls.reset_io_health_stats()

    # 1. Clean run at 1.01 * budget (6.06 / 6.00 GB) -> HEALTH OK (within 2% allocator noise tolerance).
    lines_tol = runtime_health_lines([], wall=100.0, device_peak_gb=6.06, budget_gb=6.00, io_stats={})
    assert all(len(ln) <= blocks.WIDTH for ln in lines_tol)
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines_tol

    # 2. Genuine breach at 6.94 / 6.00 GB (> 1.02 * budget) -> HEALTH WARN with exact format.
    lines_breach = runtime_health_lines([], wall=100.0, device_peak_gb=6.94, budget_gb=6.00, io_stats={})
    assert all(len(ln) <= blocks.WIDTH for ln in lines_breach)
    health_breach = lines_breach[-1]
    assert health_breach.startswith("  HEALTH           WARN (")
    assert "HBM 6.94>6.00GB (116% budget)" in health_breach

    # 3. O_DIRECT fallback (open + einval summed) triggers WARN and prints scratch R/W line.
    lines_od = runtime_health_lines(
        [],
        wall=100.0,
        device_peak_gb=3.0,
        budget_gb=6.0,
        io_stats={
            "o_direct_open_fallbacks": 1,
            "o_direct_einval_fallbacks": 2,
            "bytes_read": int(1.2e9),
            "bytes_written": int(3.4e9),
        },
    )
    joined_od = "\n".join(lines_od)
    assert all(len(ln) <= blocks.WIDTH for ln in lines_od)
    assert "scratch R/W 1.2/3.4 GB, 3 fallbacks" in joined_od
    assert "3 O_DIRECT fallback(s)" in lines_od[-1]

    # 4. sync_file_range fallback triggers WARN.
    lines_sfr = runtime_health_lines(
        [], wall=50.0, device_peak_gb=2.0, budget_gb=6.0,
        io_stats={"sync_file_range_fallbacks": 2},
    )
    assert "2 sync_file_range fallback(s)" in lines_sfr[-1]

    # 5. contig_read fallback triggers WARN.
    lines_cf = runtime_health_lines(
        [], wall=50.0, device_peak_gb=2.0, budget_gb=6.0,
        io_stats={"contig_read_fallbacks": 1},
    )
    assert "1 contig-read fallback(s)" in lines_cf[-1]

    # 6. Clean scratch R/W with 0 fallbacks stays HEALTH OK while reporting volume.
    lines_rw_ok = runtime_health_lines(
        [], wall=50.0, device_peak_gb=2.0, budget_gb=6.0,
        io_stats={"bytes_read": int(1.2e9), "bytes_written": int(3.4e9)},
    )
    assert "scratch R/W 1.2/3.4 GB, 0 fallbacks" in "\n".join(lines_rw_ok)
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines_rw_ok

    # 7. Compile cache publish_errors & hit_divergence_events (both list and int forms) trigger WARN.
    lines_cache = runtime_health_lines(
        [],
        wall=50.0,
        device_peak_gb=2.0,
        budget_gb=6.0,
        io_stats={},
        cache_stats={
            "enabled": True,
            "hits": 2,
            "compiles": 1,
            "keys": ["a"],
            "demotions": {},
            "publish_errors": [{"err": "ENOSPC"}],
            "hit_divergence_events": [{"label": "k1"}, {"label": "k2"}],
        },
    )
    assert all(len(ln) <= blocks.WIDTH for ln in lines_cache)
    assert "1 cache publish error(s)" in lines_cache[-1]
    assert "2 cache hit divergence(s)" in lines_cache[-1]


def test_production_report_timings_emits_runtime_health_for_non_gw_subclasses(tmp_path, monkeypatch):
    """Every non-GW ProductionReport subclass emits RUNTIME HEALTH right after TIMING."""
    _patch_clean_telemetry(monkeypatch, budget_bytes=40e9)
    rls.reset_io_health_stats()

    class _DummyBseReport(ProductionReport):
        driver = "bse"
        purpose = "optical BSE"

    rt = SimpleNamespace(
        process_index=0,
        process_count=1,
        facts={
            "ffi_platform": "CUDA",
            "backend": "gpu",
            "device_kind": "NVIDIA A100-SXM4-40GB",
            "device_memory": {"budget": 40e9},
        },
    )
    out = tmp_path / "bse.out"
    rep = _DummyBseReport(str(out), runtime=rt, debug=False, stdout=lambda *_a: None)
    rep.timings([("Davidson solver", 12.0, 16e9)], wall=15.0)
    rep.close()

    txt = out.read_text(encoding="utf-8")
    lines = txt.splitlines()
    assert "TIMING" in txt and "RUNTIME HEALTH" in txt
    assert txt.index("TIMING") < txt.index("RUNTIME HEALTH")
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in lines
    assert all(len(ln) <= blocks.WIDTH for ln in lines)

    # emit_health=False suppresses the RUNTIME HEALTH block when requested.
    out2 = tmp_path / "bse_no_health.out"
    rep2 = _DummyBseReport(str(out2), runtime=rt, debug=False, stdout=lambda *_a: None)
    rep2.timings([("Davidson solver", 12.0, 16e9)], wall=15.0, emit_health=False)
    rep2.close()
    assert "RUNTIME HEALTH" not in out2.read_text(encoding="utf-8")


def test_gw_production_report_reexports_runtime_health_lines():
    """gw.production_report re-exports the exact canonical runtime_health_lines function."""
    from gw.production_report import runtime_health_lines as gw_rhl

    assert gw_rhl is runtime_health_lines


# ---------------------------------------------------------------------------
# 3. Startup storage / quota / filesystem preflight (preflight_storage_dir)
# ---------------------------------------------------------------------------


def test_cached_lfs_quota_info_parses_soft_overage_and_preserves_room_wrapper(tmp_path, monkeypatch):
    """_cached_lfs_quota_info parses Lustre '*' over-soft output and _cached_lfs_quota_room wraps it."""
    rls._LFS_QUOTA_CACHE.clear()
    # 20.8 TiB used (with '*' over soft!), 20 TiB soft, 30 TiB hard (all in KiB).
    used_kib = int(20.8 * (1 << 30))
    soft_kib = int(20.0 * (1 << 30))
    hard_kib = int(30.0 * (1 << 30))
    fake_out = f"/pscratch\n  {used_kib}*  {soft_kib}  {hard_kib}  6d23h  1000  0  0  -\n"

    def _fake_run(cmd, **_kw):
        assert cmd[:3] == ["lfs", "quota", "-q"]
        return SimpleNamespace(stdout=fake_out, returncode=0)

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", _fake_run)
        room, used, soft, hard = rls._cached_lfs_quota_info(str(tmp_path), 12345, timeout_s=2.0)
        assert used == used_kib * 1024
        assert soft == soft_kib * 1024
        assert hard == hard_kib * 1024
        assert room == (hard_kib - used_kib) * 1024
        # Cache hit on wrapper returns identical room without re-running subprocess.
        assert rls._cached_lfs_quota_room(str(tmp_path), 12345) == room
    rls._LFS_QUOTA_CACHE.clear()


def test_preflight_storage_dir_writable_and_skips(tmp_path):
    """Writable directory passes cleanly (<5 ms); devnull / empty / sentinel paths skip silently."""
    res = rls.preflight_storage_dir(tmp_path / "nonexistent_subdir", estimated_bytes=1024)
    assert res["path"] == os.path.abspath(str(tmp_path))
    assert res["free_bytes"] is None or res["free_bytes"] >= 1024
    assert res["warnings"] == []
    # Probe must NOT create unintended subdirectories during a dry check.
    assert not (tmp_path / "nonexistent_subdir").exists()

    for skip_val in (None, "", "  ", os.devnull, "-", "<stdout>"):
        out = rls.preflight_storage_dir(skip_val, estimated_bytes=10**18)
        assert out["path"] == ""
        assert out["warnings"] == []


def test_preflight_storage_dir_perlmutter_soft_quota_warns_not_refuses(tmp_path, monkeypatch):
    """Perlmutter $PSCRATCH regime (104% soft, 69% hard, ~9.2 TiB free) MUST warn and NEVER refuse."""
    real_tmp = os.path.realpath(str(tmp_path))
    tib = 1 << 40
    used = int(20.8 * tib)   # 104% of 20 TiB soft, 69.3% of 30 TiB hard
    soft = int(20.0 * tib)
    hard = int(30.0 * tib)
    room = hard - used       # 9.2 TiB remaining below hard quota

    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 500 * tib)
        mp.setattr(rls.shutil, "which", lambda cmd: "/usr/bin/lfs" if cmd == "lfs" else None)
        mp.setattr(rls, "_cached_lfs_quota_info", lambda _d, _fsid, *, timeout_s=60.0: (room, used, soft, hard))
        res = rls.preflight_storage_dir(
            str(tmp_path),
            estimated_bytes=100 * (1 << 30),  # 100 GiB << 9.2 TiB room
            mounts=((real_tmp, "lustre"),),
        )
    assert res["quota_used"] == used
    assert res["quota_soft"] == soft
    assert res["quota_hard"] == hard
    assert res["free_bytes"] == room
    assert len(res["warnings"]) == 1
    assert "soft quota" in res["warnings"][0]
    assert "104.0%" in res["warnings"][0]


def test_preflight_storage_dir_hard_refusals(tmp_path, monkeypatch):
    """Hard-refuses on >=98% hard quota, insufficient space, 0 free bytes, and read-only dir."""
    real_tmp = os.path.realpath(str(tmp_path))
    tib = 1 << 40
    lustre_mounts = ((real_tmp, "lustre"),)

    # 1. Hard quota >= 98% -> GATE storage_quota_full
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 500 * tib)
        mp.setattr(rls.shutil, "which", lambda cmd: "/usr/bin/lfs" if cmd == "lfs" else None)
        mp.setattr(
            rls,
            "_cached_lfs_quota_info",
            lambda _d, _fsid, *, timeout_s=60.0: (int(0.5 * tib), int(29.5 * tib), int(20.0 * tib), int(30.0 * tib)),
        )
        with pytest.raises(RuntimeError, match="GATE storage_quota_full"):
            rls.preflight_storage_dir(str(tmp_path), mounts=lustre_mounts)

    # 2. Soft-only quota (hard == 0) exhausted (used >= 98% soft, room == 0) -> GATE storage_quota_full
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 500 * tib)
        mp.setattr(rls.shutil, "which", lambda cmd: "/usr/bin/lfs" if cmd == "lfs" else None)
        mp.setattr(
            rls,
            "_cached_lfs_quota_info",
            lambda _d, _fsid, *, timeout_s=60.0: (0, int(20.0 * tib), int(20.0 * tib), 0),
        )
        with pytest.raises(RuntimeError, match="GATE storage_quota_full"):
            rls.preflight_storage_dir(str(tmp_path), mounts=lustre_mounts)

    # 3. statvfs free_bytes == 0 -> GATE storage_quota_full
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 0)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        with pytest.raises(RuntimeError, match="GATE storage_quota_full"):
            rls.preflight_storage_dir(str(tmp_path))

    # 4. estimated_bytes > free_bytes -> GATE storage_insufficient_space
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 10 << 20)  # 10 MiB free
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        with pytest.raises(RuntimeError, match="GATE storage_insufficient_space"):
            rls.preflight_storage_dir(str(tmp_path), estimated_bytes=50 << 20)

    # 5. Read-only directory -> GATE storage_unwritable
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        ro_dir = tmp_path / "readonly_dir"
        ro_dir.mkdir()
        os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
        try:
            with pytest.raises(RuntimeError, match="GATE storage_unwritable"):
                rls.preflight_storage_dir(str(ro_dir))
        finally:
            os.chmod(ro_dir, stat.S_IRWXU)

    # 6. check_scratch=True catches tmpfs trap for large spill (> 256 MiB)
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 100 << 30)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
            rls.preflight_storage_dir(
                str(tmp_path),
                estimated_bytes=rls._TMPFS_REFUSE_BYTES + 4096,
                check_scratch=True,
                mounts=((real_tmp, "tmpfs"),),
            )


def test_run_session_resets_io_health_preflights_and_emits_health(tmp_path, monkeypatch):
    """RunSession resets I/O counters, emits quota warnings cleanly, and emits RUNTIME HEALTH."""
    _patch_clean_telemetry(monkeypatch, budget_bytes=40e9)
    rls.record_io_health("o_direct_open_fallbacks", 5)

    rt = SimpleNamespace(
        process_index=0,
        process_count=1,
        facts={
            "ffi_platform": "CUDA",
            "backend": "gpu",
            "device_memory": {"budget": 40e9},
        },
    )
    out = tmp_path / "driver.out"
    with monkeypatch.context() as mp:
        mp.setattr(
            rls,
            "preflight_storage_dir",
            lambda p, **_kw: {
                "path": str(p),
                "free_bytes": 1 << 40,
                "quota_used": None,
                "quota_soft": None,
                "quota_hard": None,
                "warnings": ["storage soft quota at 104.0% (20.80 TiB/20.00 TiB)"],
            },
        )
        with RunSession(rt, "bse", ProductionReport, str(out), stages=(), driver="bse", purpose="BSE") as run:
            # __enter__ must have reset stale counters from earlier runs!
            assert rls.io_health_stats()["o_direct_open_fallbacks"] == 0
            rls.record_io_health("bytes_written", int(2.0e9))
            run.complete()

    txt = out.read_text(encoding="utf-8")
    assert "storage_quota_warning" in txt
    assert "storage soft quota at 104.0%" in txt
    assert "RUNTIME HEALTH" in txt
    assert "scratch R/W 0.0/2.0 GB, 0 fallbacks" in txt
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in txt


# ---------------------------------------------------------------------------
# 4. R3-A regressions: per-rank vs total preflight, non-dir ancestor, non-collective timings
# ---------------------------------------------------------------------------


def test_preflight_storage_dir_per_rank_vs_total_and_fs_locality(tmp_path, monkeypatch):
    """validate_scratch_dir receives per_rank_bytes (not P-rank total); shared vs node-local FS checks scale properly."""
    real_tmp = os.path.realpath(str(tmp_path))
    mib = 1 << 20
    seen_validate_bytes: list[int] = []
    orig_validate = rls.validate_scratch_dir

    def _spy_validate(sdir, expected_bytes, **kw):
        seen_validate_bytes.append(int(expected_bytes))
        return orig_validate(sdir, expected_bytes, **kw)

    # 1. Multi-node (world=16, 4 local ranks/node), 100 MiB/rank => 1600 MiB total, 400 MiB node-local.
    #    - On node-local ext4 with 800 MiB free (> 400 MiB node-local, < 1600 MiB total): MUST PASS,
    #      and validate_scratch_dir receives 100 MiB (per-rank), NOT 1600 MiB!
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 800 * mib)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        mp.setattr(rls, "_local_ranks_per_node", lambda: 4)
        mp.setattr(rls, "validate_scratch_dir", _spy_validate)
        res_local = rls.preflight_storage_dir(
            str(tmp_path),
            estimated_bytes=1600 * mib,
            per_rank_bytes=100 * mib,
            world_size=16,
            check_scratch=True,
            mounts=((real_tmp, "ext4"),),
        )
    assert res_local["free_bytes"] == 800 * mib
    assert seen_validate_bytes == [100 * mib]

    # 2. On node-local ext4 with 300 MiB free (< 4 * 100 = 400 MiB node-local): MUST REFUSE.
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 300 * mib)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        mp.setattr(rls, "_local_ranks_per_node", lambda: 4)
        with pytest.raises(RuntimeError, match="GATE storage_insufficient_space"):
            rls.preflight_storage_dir(
                str(tmp_path),
                estimated_bytes=1600 * mib,
                per_rank_bytes=100 * mib,
                world_size=16,
                check_scratch=True,
                mounts=((real_tmp, "ext4"),),
            )

    # 3. On shared Lustre with 800 MiB free (< 1600 MiB aggregate total): MUST REFUSE.
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 800 * mib)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        mp.setattr(rls, "_local_ranks_per_node", lambda: 4)
        with pytest.raises(RuntimeError, match="GATE storage_insufficient_space"):
            rls.preflight_storage_dir(
                str(tmp_path),
                estimated_bytes=1600 * mib,
                per_rank_bytes=100 * mib,
                world_size=16,
                check_scratch=True,
                mounts=((real_tmp, "lustre"),),
            )

    # 4. On tmpfs with world=4, 150 MiB/rank (600 MiB total > 256 MiB per-rank cap,
    #    but per-rank 150 MiB < 256 MiB and 4 * 150 MiB = 600 MiB << 50% of 16 GiB RAM):
    #    MUST PASS (no P * ranks_local double-multiplication).
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 16 << 30)
        mp.setattr(rls.shutil, "which", lambda _cmd: None)
        mp.setattr(rls, "_local_ranks_per_node", lambda: 4)
        mp.setattr(rls, "_read_mem_available_bytes", lambda: 16 << 30)
        res_tmpfs = rls.preflight_storage_dir(
            str(tmp_path),
            estimated_bytes=600 * mib,
            per_rank_bytes=150 * mib,
            world_size=4,
            check_scratch=True,
            mounts=((real_tmp, "tmpfs"),),
        )
    assert res_tmpfs["path"] == os.path.abspath(str(tmp_path))


def test_preflight_storage_dir_refuses_regular_file_and_file_ancestor(tmp_path):
    """Existing regular file at target or ancestor fails immediately with GATE storage_unwritable."""
    blocker = tmp_path / "tmp"
    blocker.write_text("regular file blocking directory creation", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"GATE storage_unwritable.*not a directory"):
        rls.preflight_storage_dir(str(blocker))

    with pytest.raises(RuntimeError, match=r"GATE storage_unwritable.*not a directory"):
        rls.preflight_storage_dir(str(blocker / "nested" / "scratch"))


def test_gw_production_report_timings_is_strictly_non_collective(tmp_path, monkeypatch):
    """GWProductionReport.timings() must NEVER call gather_io_health_stats() (collective deadlock risk)."""
    from gw.production_report import GWProductionReport

    _patch_clean_telemetry(monkeypatch, budget_bytes=40e9)
    rls.reset_io_health_stats()

    def _forbid_gather():
        raise AssertionError("GWProductionReport.timings() must not invoke collective gather_io_health_stats()")

    monkeypatch.setattr(rls, "gather_io_health_stats", _forbid_gather)

    rt = SimpleNamespace(
        process_index=0,
        process_count=4,
        facts={
            "ffi_platform": "CUDA",
            "backend": "gpu",
            "device_kind": "NVIDIA A100-SXM4-40GB",
            "device_memory": {"budget": 40e9},
        },
    )
    out = tmp_path / "gw.out"
    rep = GWProductionReport(str(out), runtime=rt, debug=False, stdout=lambda *_a: None)
    rep.set_io_health_stats({
        "o_direct_open_fallbacks": 0,
        "o_direct_einval_fallbacks": 0,
        "sync_file_range_fallbacks": 0,
        "contig_read_fallbacks": 0,
        "bytes_written": int(2.5e9),
        "bytes_read": int(1.5e9),
    })
    # Rows with peak_ranks populated (as after _close_timing's timing.gather_peaks()) must NOT trigger gather.
    rows = [{
        "name": "gw_jax.screening",
        "path": ("gw_jax.screening",),
        "inclusive": 5.0,
        "peak_ranks": np.array([10e9, 10e9, 10e9, 10e9]),
        "peak_self_ranks": np.array([10e9, 10e9, 10e9, 10e9]),
    }]
    rep.timings(rows, wall=6.0)
    rep.close()

    txt = out.read_text(encoding="utf-8")
    assert "RUNTIME HEALTH" in txt
    assert "scratch R/W 1.5/2.5 GB, 0 fallbacks" in txt
    assert "  HEALTH           OK (0 FFI demotions, 0 async/compile warnings)" in txt
