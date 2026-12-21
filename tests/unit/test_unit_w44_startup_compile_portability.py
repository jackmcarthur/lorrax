"""Wave 44 Builder W44-A unit tests: startup warmup, compile cache throughput, and cluster portability.

Pure-CPU / stdlib / lightweight-mock unit tests (zero heavy XLA compiles) covering:
1. ROCm lazy BLAS warmup (``LORRAX_ROCM_BLAS_PRELOAD=lazy|eager|off``, missing-symbol refusal)
   and single-invocation ``native_provider._ScopedRealpathMemo`` NFS ``realpath()`` dedup.
2. Compile-cache fixes: Slurm-bound affinity double-division fix, sole-writer cap
   ``min(4, max(1, cores - 1))``, round-robin Node-0 ``compile_ahead`` writer sharding
   with zero false divergence warnings, bounded ``600 s`` agreement timeout + env override,
   and honest ``fg / total`` compile time reporting in production reports.
3. Permanent cluster portability guardrails:
   - ``runtime.launch_env`` CPU-only steps leave ``OPENBLAS_NUM_THREADS`` free so
     ``runtime.default_blas_threads()`` runs, plus ``runtime.blas_env.blas_thread_pool``.
   - ``config/frontier/rocm_env.sh`` node-local ``rocr-hmem`` (``/mnt/bb`` / ``/tmp``) +
     ``LORRAX_ROCR_SHIM`` + optional NVMe ``ROCBLAS_TENSILE_LIBPATH`` staging, and
     ``config/frontier/gpu_env.sh`` parity exports.
   - ``runtime.set_default_gpu_pool()`` BFC ``XLA_PYTHON_CLIENT_MEM_FRACTION`` clamping &
     deprecation guard (zero conflict with ``XLA_PYTHON_CLIENT_PREALLOCATE=false``).
   - ``symmetry_maps.SymMaps`` fail-closed ``GATE qe_schema_required_magnetic_2c`` for
     magnetic 2-component ``ntran > 1`` WFNs without ``data-file-schema.xml`` (with zero
     regression on non-magnetic, nosym, scalar, authenticated, or pure math-stub inputs).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import runtime  # noqa: F401

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. ROCm lazy BLAS warmup & native_provider realpath scan deduplication
# ---------------------------------------------------------------------------


def test_w44_vendor_kernels_preload_mode_resolution_and_missing_symbol(monkeypatch):
    import jax
    from ffi.common import ffi_loader
    from runtime import vendor_kernels as vk

    monkeypatch.delenv("LORRAX_ROCM_BLAS_PRELOAD", raising=False)
    assert vk._resolve_rocm_blas_preload_mode() == "lazy"
    for raw, want in (("LAZY", "lazy"), (" eager ", "eager"), ("Off", "off"), ("   ", "lazy")):
        monkeypatch.setenv("LORRAX_ROCM_BLAS_PRELOAD", raw)
        assert vk._resolve_rocm_blas_preload_mode() == want
    monkeypatch.setenv("LORRAX_ROCM_BLAS_PRELOAD", "unknown")
    with pytest.raises(ValueError, match="LORRAX_ROCM_BLAS_PRELOAD"):
        vk._resolve_rocm_blas_preload_mode()

    # Missing symbol on lazy path refuses cleanly naming the symbol.
    monkeypatch.delenv("LORRAX_ROCM_BLAS_PRELOAD", raising=False)
    monkeypatch.setattr(vk, "_WARMUP", {})
    monkeypatch.setattr(vk, "_process_leg", lambda: SimpleNamespace(key="ROCM", blas_host_warmup=True))
    monkeypatch.setattr(
        jax, "local_devices",
        lambda: [SimpleNamespace(local_hardware_id=0, platform="gpu", device_kind="AMD Instinct MI250X")],
    )
    fake_lib = SimpleNamespace(
        hipGetDevice=lambda p: (p._obj.__setattr__("value", 0), 0)[1],
        hipSetDevice=lambda _d: 0,
    )
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _leg: fake_lib)
    with pytest.raises(RuntimeError, match="hipMalloc.*missing"):
        vk.start_blas_host_warmup(say=lambda _s: None)


def test_w44_native_provider_deduplicates_realpath_scans_within_open_and_attest(tmp_path, monkeypatch):
    """_ScopedRealpathMemo deduplicates os.path.realpath() across pre-preload and post-dlopen
    scans in one _open_and_attest_locked call while leaving later scans uncached."""
    from lxkit import native_provider as npv

    lib_a = (tmp_path / "libalpha.so.1").resolve()
    lib_b = (tmp_path / "libbeta.so.1").resolve()
    lib_a.write_bytes(b"\x7fELFalpha")
    lib_b.write_bytes(b"\x7fELFbeta")

    realpath_calls: list[str] = []
    orig_realpath = os.path.realpath

    def _spy_realpath(p):
        realpath_calls.append(os.fspath(p))
        return orig_realpath(p)

    monkeypatch.setattr(npv.os.path, "realpath", _spy_realpath)
    with npv._ScopedRealpathMemo():
        r1 = npv._resolve_realpath_path(lib_a)
        r2 = npv._resolve_realpath_path(lib_a)
        r3 = npv._resolve_realpath_path(r1)
        r4 = npv._resolve_realpath_path(lib_b)
        assert r1 == r2 == r3 == lib_a
        assert r4 == lib_b
    # Exactly 1 realpath call per distinct path inside the scoped memo.
    assert realpath_calls == [os.fspath(lib_a), os.fspath(lib_b)]

    # Outside the scope (e.g. Step 7 reverify_closures), realpath runs fresh every time.
    realpath_calls.clear()
    _ = npv._resolve_realpath_path(lib_a)
    _ = npv._resolve_realpath_path(lib_a)
    assert len(realpath_calls) == 2


# ---------------------------------------------------------------------------
# 2. Compile cache workers, round-robin sharding, timeout, and fg/total report
# ---------------------------------------------------------------------------


def test_w44_compile_pool_workers_no_double_division_and_sole_writer_cap(monkeypatch):
    import runtime as rt
    from common import jax_compile_cache as jcc

    assert jcc.COMPILE_THREADS_MAX == 4
    assert jcc.COMPILE_THREADS_SOLE_WRITER_MAX == 4

    for env_key in jcc._LOCAL_RANK_ENV_VARS:
        monkeypatch.delenv(env_key, raising=False)

    s = jcc._STATE
    saved = (
        s.enabled, s.n_proc, s.is_cache_writer, s.node_local,
        s.compile_agreement_enabled, s._compile_client,
    )
    try:
        # 1. Frontier -c 7 bound Slurm allocation on 64-core / 128-HT node (8 ranks/node),
        #    node_local=True (/mnt/bb/$USER): MUST NOT double-divide 7 // 8 -> 1!
        s.enabled = True
        s.n_proc = 16
        s.is_cache_writer = True
        s.node_local = True
        s.compile_agreement_enabled = True
        s._compile_client = object()
        monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8(x2)")
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 7)
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(7)))
        monkeypatch.setattr(os, "cpu_count", lambda: 128)
        assert jcc._affinity_is_unbound_for_local_ranks(8) is False
        assert jcc._compile_pool_workers() == 4

        # 2. Unbound node mask (all 128 CPUs visible to every rank) STILL divides by local_ranks.
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)))
        assert jcc._affinity_is_unbound_for_local_ranks(8) is True
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 7)
        assert jcc._compile_pool_workers() == 1
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 64)
        assert jcc._compile_pool_workers() == 4

        # 3. Shared-FS sole writer caps at min(4, max(1, cores - 1)) to avoid 7+1 LLVM thrash.
        s.node_local = False
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 7)
        assert jcc._compile_pool_workers() == 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 4)
        assert jcc._compile_pool_workers() == 3
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 2)
        assert jcc._compile_pool_workers() == 1
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 1)
        assert jcc._compile_pool_workers() == 1
    finally:
        (
            s.enabled, s.n_proc, s.is_cache_writer, s.node_local,
            s.compile_agreement_enabled, s._compile_client,
        ) = saved


def test_w44_compile_agreement_timeout_default_and_env_override(monkeypatch):
    from common import jax_compile_cache as jcc

    assert jcc._COMPILE_AGREEMENT_TIMEOUT_DEFAULT_S == pytest.approx(600.0)
    monkeypatch.delenv("LORRAX_COMPILE_AGREEMENT_TIMEOUT_S", raising=False)
    assert jcc._resolve_compile_agreement_timeout_s() == pytest.approx(600.0)

    monkeypatch.setenv("LORRAX_COMPILE_AGREEMENT_TIMEOUT_S", "0")
    assert jcc._resolve_compile_agreement_timeout_s() == 0.0

    monkeypatch.setenv("LORRAX_COMPILE_AGREEMENT_TIMEOUT_S", "125.5")
    assert jcc._resolve_compile_agreement_timeout_s() == pytest.approx(125.5)

    for bad in ("-5", "nan", "inf", "not_a_number"):
        monkeypatch.setenv("LORRAX_COMPILE_AGREEMENT_TIMEOUT_S", bad)
        with pytest.raises(ValueError, match="LORRAX_COMPILE_AGREEMENT_TIMEOUT_S"):
            jcc._resolve_compile_agreement_timeout_s()


def test_w44_sharded_ahead_writer_election_and_clean_divergence_check():
    import json
    from common import jax_compile_cache as jcc
    from ffi.common.broadcast import publish_rank_record

    st = SimpleNamespace(sharded_ahead_writers=True, node0_ranks=(0, 1, 2, 3))
    # Synchronous requests (is_ahead=False) always route to rank 0.
    for occ in range(6):
        req_sync = jcc._CompileRequest(object(), "m", occ, is_ahead=False)
        assert jcc._shared_kv_writer_rank(req_sync, st) == 0
    # compile_ahead requests shard round-robin across Node-0 local ranks (capped at SHARDED_AHEAD_WRITERS_MAX=4).
    owners = [
        jcc._shared_kv_writer_rank(jcc._CompileRequest(object(), "m", occ, is_ahead=True), st)
        for occ in range(8)
    ]
    assert owners == [0, 1, 2, 3, 0, 1, 2, 3]

    # Frontier 8-GCD Node 0 caps active sharded writers to SHARDED_AHEAD_WRITERS_MAX (4).
    st_8 = SimpleNamespace(sharded_ahead_writers=True, node0_ranks=(0, 1, 2, 3, 4, 5, 6, 7))
    owners_8 = [
        jcc._shared_kv_writer_rank(jcc._CompileRequest(object(), "m", occ, is_ahead=True), st_8)
        for occ in range(8)
    ]
    assert owners_8 == [0, 1, 2, 3, 0, 1, 2, 3]

    # When sharded_ahead_writers is False, everything stays on rank 0.
    st_off = SimpleNamespace(sharded_ahead_writers=False, node0_ranks=(0, 1, 2, 3))
    assert jcc._shared_kv_writer_rank(jcc._CompileRequest(object(), "m", 3, is_ahead=True), st_off) == 0

    # Sharded ahead writes on rank 1 must NOT trigger false follower_underhit divergence warnings.
    class _MiniKV:
        def __init__(self):
            self.data = {}
            self.counts = {}

        def key_value_set_bytes(self, k, v):
            self.data[k] = bytes(v)

        def key_value_increment(self, k, delta):
            self.counts[k] = self.counts.get(k, 0) + int(delta)
            return self.counts[k]

        def key_value_dir_get_bytes(self, pfx):
            p = pfx.rstrip("/") + "/"
            return [(k, v) for k, v in self.data.items() if k.startswith(p)]

    kv = _MiniKV()
    s = jcc._STATE
    saved = (
        s.n_proc, s.proc_idx, s.enabled, s._compile_client,
        s.is_cache_writer, s._receipt_seq, list(s.hit_divergence_events),
    )
    warns: list[str] = []
    try:
        s.n_proc = 2
        s.enabled = True
        s._compile_client = kv
        s._receipt_seq = 0
        s.hit_divergence_events.clear()
        # Rank 1 compiled 1 sharded ahead module (hits=0, compiles=1, sharded_writes=1);
        # Rank 0 hit it (hits=1, compiles=0, sharded_writes=0).
        publish_rank_record(
            kv, "lorrax/compile_receipt/v1/1", 1, 2,
            json.dumps({"rank": 1, "compiles": 1, "hits": 0, "writer": 0, "sharded_writes": 1}).encode("utf-8"),
        )
        s.proc_idx = 0
        s.is_cache_writer = True
        ev = jcc._check_cross_rank_hit_divergence("w44", delta_compiles=0, delta_hits=1, emit=warns.append)
        assert ev is None and warns == []
    finally:
        (
            s.n_proc, s.proc_idx, s.enabled, s._compile_client,
            s.is_cache_writer, s._receipt_seq, old_ev,
        ) = saved
        s.hit_divergence_events[:] = old_ev


def test_w44_select_gpu_materializes_rocr_shim_before_exec(tmp_path):
    """P0 regression gate: select_gpu.sh materializes LORRAX_ROCR_SHIM on remote nodes
    BEFORE execve(python3) so glibc ld.so never caches LD_LIBRARY_PATH[0] as nonexisting."""
    select_gpu = _REPO / "src" / "ffi" / "cpp" / "select_gpu.sh"
    fake_hsa = tmp_path / "wheel" / "libhsa-runtime64.so.1"
    fake_hsa.parent.mkdir(parents=True)
    fake_hsa.write_bytes(b"ELF-fake-hsa")
    shim_link = tmp_path / "missing_node_local" / "rocr-hmem" / "abc123" / "libhsa-runtime64.so"
    assert not shim_link.parent.exists()

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OMP_NUM_THREADS": "1",
        "SLURM_LOCALID": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "LORRAX_ROCR_SHIM": f"{shim_link}={fake_hsa}",
    }
    out = subprocess.check_output(
        [
            "bash",
            str(select_gpu),
            "bash",
            "-c",
            f'test -L "{shim_link}" && readlink "{shim_link}"',
        ],
        env=env,
        text=True,
    ).strip()
    assert Path(out) == fake_hsa


def test_w44_select_gpu_preserves_slurm_gpu_bind_closest_single_device():
    """P0 regression gate: when Slurm (--gpus-per-task=1 --gpu-bind=closest on Frontier)
    pre-binds ROCR_VISIBLE_DEVICES to a single GCD (e.g. rank 0 -> 4, rank 4 -> 2),
    select_gpu.sh MUST preserve it and NEVER fall through to SLURM_JOB_GPUS."""
    select_gpu = _REPO / "src" / "ffi" / "cpp" / "select_gpu.sh"
    # Simulate Frontier Trento+MI250X --gpu-bind=closest mapping where rank 0 gets GCD 4
    # and rank 4 gets GCD 2 while SLURM_JOB_GPUS=0,1,2,3,4,5,6,7.
    closest_map = {0: "4", 1: "5", 2: "2", 3: "3", 4: "6", 5: "7", 6: "0", 7: "1"}
    seen: list[str] = []
    for local_id, expected_gcd in closest_map.items():
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "OMP_NUM_THREADS": "1",
            "SLURM_LOCALID": str(local_id),
            "ROCR_VISIBLE_DEVICES": expected_gcd,
            "SLURM_JOB_GPUS": "0,1,2,3,4,5,6,7",
            "SLURM_STEP_GPUS": "0,1,2,3,4,5,6,7",
        }
        got = subprocess.check_output(
            ["bash", str(select_gpu), "bash", "-c", 'printf "%s" "${ROCR_VISIBLE_DEVICES:-}"'],
            env=env,
            text=True,
        ).strip()
        assert got == expected_gcd, f"rank {local_id}: expected GCD {expected_gcd}, got {got}"
        seen.append(got)
    assert len(set(seen)) == 8, f"duplicate GPU assignments across ranks: {seen}"


def test_w44_production_report_formats_fg_and_total_compile_time():
    from common import report_blocks as blocks
    from common.production_report import format_compile_summary

    # Background compile_ahead time present -> reports both fg and total within line width.
    s_both = format_compile_summary({
        "compiles": 205, "hits": 1, "fg_compile_secs": 88.10, "compile_secs": 143.42,
    })
    assert s_both == "88.10 s fg / 143.42 s total (205 compiled, 1 cached)"
    kv_both = blocks.kv_lines([("JAX compile", s_both)])
    assert all(len(ln) <= blocks.WIDTH for ln in kv_both)

    # Pure foreground (no background overlap) -> compact fg summary.
    s_fg = format_compile_summary({
        "compiles": 10, "hits": 5, "fg_compile_secs": 4.20, "compile_secs": 4.21,
    })
    assert s_fg == "4.20 s fg (10 compiled, 5 cached)"

    # Legacy mock dict lacking fg_compile_secs -> backward-compatible format.
    s_legacy = format_compile_summary({"compiles": 2, "hits": 12, "compile_secs": 12.0})
    assert s_legacy == "12.00 s (2 compiled, 12 cached)"

    assert format_compile_summary({"compiles": 0, "hits": 0, "compile_secs": 0.0}) is None


# ---------------------------------------------------------------------------
# 3. CPU-only OPENBLAS_NUM_THREADS, default_blas_threads, and blas_thread_pool
# ---------------------------------------------------------------------------


def test_w44_cpu_step_unpins_openblas_and_enables_default_blas_threads(monkeypatch, tmp_path):
    from runtime import blas_env, launch_env

    # CPU-only Slurm step: launch_env must NOT pin OPENBLAS_NUM_THREADS=1.
    fake_env = {
        "SLURM_STEP_ID": "1",
        "SLURM_LOCALID": "0",
        "SCRATCH": str(tmp_path),
    }
    monkeypatch.setattr(launch_env.os, "environ", fake_env)
    monkeypatch.setattr(launch_env, "configure_line_buffering", lambda: None)
    monkeypatch.setattr(launch_env.os, "sched_getaffinity", lambda _pid: set(range(7)))
    monkeypatch.setattr(launch_env, "_read_sysfs_thread_siblings", lambda cpu: str(cpu))

    launch_env.prepare_launch_environment(platform="cpu", has_kfd=False, has_nvidiactl=False)
    assert fake_env["OMP_NUM_THREADS"] == "5"
    assert "OPENBLAS_NUM_THREADS" not in fake_env
    assert fake_env["MKL_NUM_THREADS"] == "5"
    assert "OpenBLAS auto" in fake_env["LORRAX_RANK_THREADS"]

    # Now runtime.default_blas_threads() actually fires despite launch_env's OMP_NUM_THREADS!
    monkeypatch.setattr(runtime.os, "environ", fake_env)
    monkeypatch.setattr(runtime, "_BLAS_AUTO", [])
    monkeypatch.setattr(runtime, "_physical_cores_in_affinity", lambda: 7)
    monkeypatch.setattr(blas_env, "set_openblas_threads", lambda n: [f"fake_openblas({n})"])
    desc = runtime.default_blas_threads()
    assert desc is not None and desc.startswith("7 (auto:")
    assert fake_env["OPENBLAS_NUM_THREADS"] == "7"

    # Caller-exported OMP_NUM_THREADS is still respected (default_blas_threads stays no-op).
    caller_env = {
        "OMP_NUM_THREADS": "3",
        "LORRAX_RANK_THREADS": "runtime: OMP_NUM_THREADS=3 exported by the caller; mask and threads unchanged",
    }
    monkeypatch.setattr(runtime.os, "environ", caller_env)
    monkeypatch.setattr(runtime, "_BLAS_AUTO", [])
    assert runtime.default_blas_threads() is None
    assert "OPENBLAS_NUM_THREADS" not in caller_env

    # blas_env.blas_thread_pool temporarily raises and restores OpenBLAS thread counts.
    state = [1]

    def _get():
        return state[0]

    def _set(val):
        state[0] = int(val.value)

    monkeypatch.setattr(blas_env, "_openblas_thread_controls", lambda: [("libfake_openblas.so", _get, _set)])
    with blas_env.blas_thread_pool(6) as active:
        assert active == 6
        assert state[0] == 6
    assert state[0] == 1


# ---------------------------------------------------------------------------
# 4. Frontier rocm_env.sh (node-local shim + Tensile staging) & gpu_env.sh parity
# ---------------------------------------------------------------------------


def test_w44_rocm_env_node_local_shim_and_optional_nvme_tensile(tmp_path):
    rocm_env = _REPO / "config" / "frontier" / "rocm_env.sh"
    subprocess.run(["bash", "-n", str(rocm_env)], check=True)
    subprocess.run(["bash", "-n", str(_REPO / "config" / "frontier" / "gpu_env.sh")], check=True)

    # Fake site-packages tree with _rocm_sdk_core + _rocm_sdk_libraries/lib/rocblas/library
    sp = tmp_path / "site-packages"
    fake_hsa = sp / "_rocm_sdk_core" / "lib" / "libhsa-runtime64.so.1"
    fake_hsa.parent.mkdir(parents=True)
    fake_hsa.write_bytes(b"ELF-fake-hsa")
    tensile_src = sp / "_rocm_sdk_libraries" / "lib" / "rocblas" / "library"
    tensile_src.mkdir(parents=True)
    (tensile_src / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"DAT")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    py_stub = fake_bin / "python3"
    py_stub.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' '{fake_hsa}'\n", encoding="utf-8")
    py_stub.chmod(0o755)

    test_user = f"lorrax_w44_{os.getpid()}"
    home_rw = tmp_path / "home_nfs"
    home_rw.mkdir()
    base_env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "USER": test_user,
        "HOME": str(home_rw),
    }

    try:
        # (a) Without NVMe (/mnt/bb or BBPATH): uses node-local /tmp, NEVER $HOME/.cache,
        #     exports LORRAX_ROCR_SHIM, and leaves ROCBLAS_TENSILE_LIBPATH unset.
        out = subprocess.check_output(
            [
                "bash", "-euo", "pipefail", "-c",
                f'source "{rocm_env}" && source "{rocm_env}" && '
                'printf "LD=%s\\nSHIM=%s\\nTENSILE=%s\\n" "$LD_LIBRARY_PATH" "$LORRAX_ROCR_SHIM" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
            ],
            env=dict(base_env),
            text=True,
        ).splitlines()
        kv = dict(line.split("=", 1) for line in out)
        ld0 = kv["LD"].split(":")[0]
        assert ld0.startswith(f"/tmp/lorrax-{test_user}/rocr-hmem/"), f"expected /tmp node-local shim, got {ld0}"
        assert str(home_rw) not in kv["LD"], f"NFS HOME leaked onto LD_LIBRARY_PATH: {kv['LD']}"
        assert kv["LD"].split(":").count(ld0) == 1
        assert kv["SHIM"] == f"{ld0}/libhsa-runtime64.so={fake_hsa}"
        assert Path(os.readlink(Path(ld0) / "libhsa-runtime64.so")) == fake_hsa
        assert kv["TENSILE"] == "UNSET"

        # (b) With writable BBPATH (simulating /mnt/bb/$USER): stages BOTH rocr-hmem & Tensile
        #     and exports LORRAX_TENSILE_STAGE=<dst>=<src> for remote nodes!
        bb_dir = tmp_path / "nvme_bb"
        bb_dir.mkdir()
        out_bb = subprocess.check_output(
            [
                "bash", "-euo", "pipefail", "-c",
                f'source "{rocm_env}" && '
                'printf "LD=%s\\nSHIM=%s\\nTENSILE=%s\\nSTAGE=%s\\n" '
                '"$LD_LIBRARY_PATH" "$LORRAX_ROCR_SHIM" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}" "${LORRAX_TENSILE_STAGE:-UNSET}"',
            ],
            env={**base_env, "BBPATH": str(bb_dir)},
            text=True,
        ).splitlines()
        kv_bb = dict(line.split("=", 1) for line in out_bb)
        ld0_bb = kv_bb["LD"].split(":")[0]
        assert ld0_bb.startswith(str(bb_dir / "lorrax" / "rocr-hmem") + os.sep)
        assert kv_bb["SHIM"] == f"{ld0_bb}/libhsa-runtime64.so={fake_hsa}"
        assert kv_bb["TENSILE"].startswith(str(bb_dir / "lorrax" / "tensile") + os.sep)
        assert kv_bb["STAGE"] == f"{kv_bb['TENSILE']}={tensile_src}"
        assert (Path(kv_bb["TENSILE"]) / ".ready").is_file()
        assert (Path(kv_bb["TENSILE"]) / "TensileLibrary_lazy_gfx90a.dat").read_bytes() == b"DAT"

        # (c) LORRAX_DISABLE_NVME=1 skips NVMe completely (uses /tmp for rocr-hmem and skips Tensile staging).
        out_no_nvme = subprocess.check_output(
            [
                "bash", "-euo", "pipefail", "-c",
                f'source "{rocm_env}" && '
                'printf "LD=%s\\nTENSILE=%s\\nSTAGE=%s\\n" '
                '"$LD_LIBRARY_PATH" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}" "${LORRAX_TENSILE_STAGE:-UNSET}"',
            ],
            env={**base_env, "BBPATH": str(bb_dir), "LORRAX_DISABLE_NVME": "1"},
            text=True,
        ).splitlines()
        kv_no_nvme = dict(line.split("=", 1) for line in out_no_nvme)
        assert kv_no_nvme["LD"].split(":")[0].startswith(f"/tmp/lorrax-{test_user}/rocr-hmem/")
        assert kv_no_nvme["TENSILE"] == "UNSET"
        assert kv_no_nvme["STAGE"] == "UNSET"
    finally:
        shutil.rmtree(f"/tmp/lorrax-{test_user}", ignore_errors=True)


def test_w44_launch_env_materializes_rocr_shim_and_guards_missing_tensile(tmp_path, monkeypatch):
    from runtime import launch_env

    target = tmp_path / "libhsa-runtime64.so.1"
    target.write_bytes(b"ELF")
    link = tmp_path / "remote_node" / "rocr-hmem" / "abcd" / "libhsa-runtime64.so"
    fake_env = {
        "LORRAX_ROCR_SHIM": f"{link}={target}",
        "ROCBLAS_TENSILE_LIBPATH": str(tmp_path / "missing_nvme_tensile"),
        "LMOD_SYSTEM_NAME": "frontier",
    }
    monkeypatch.setattr(launch_env.os, "environ", fake_env)
    monkeypatch.setattr(launch_env, "configure_line_buffering", lambda: None)

    res = launch_env.prepare_launch_environment(bind_gpu=False, tune_threads=False, has_kfd=True, has_nvidiactl=False)
    assert res["rocr_shim_applied"] is True
    assert link.is_symlink() and os.readlink(link) == str(target)
    assert "ROCBLAS_TENSILE_LIBPATH" not in fake_env
    assert fake_env["MPICH_GPU_SUPPORT_ENABLED"] == "0"

    # LORRAX_TENSILE_STAGE materializes remote-node Tensile dir + .ready under flock,
    # and respects LORRAX_DISABLE_NVME=1.
    src_dir = tmp_path / "tensile_src"
    src_dir.mkdir()
    (src_dir / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"GFX90A")
    dst_dir = tmp_path / "remote_nvme" / "lorrax" / "tensile" / "deadbeef"
    stage_env = {
        "LORRAX_TENSILE_STAGE": f"{dst_dir}={src_dir}",
        "LMOD_SYSTEM_NAME": "frontier",
    }
    monkeypatch.setattr(launch_env.os, "environ", stage_env)
    res_stage = launch_env.prepare_launch_environment(bind_gpu=False, tune_threads=False, has_kfd=True, has_nvidiactl=False)
    assert res_stage["tensile_stage_applied"] is True
    assert (dst_dir / ".ready").is_file()
    assert (dst_dir / "TensileLibrary_lazy_gfx90a.dat").read_bytes() == b"GFX90A"
    assert stage_env["ROCBLAS_TENSILE_LIBPATH"] == str(dst_dir)

    # With LORRAX_DISABLE_NVME=1, staging is refused and managed /lorrax/tensile/ path is unset.
    dst_disabled = tmp_path / "disabled_nvme" / "lorrax" / "tensile" / "cafebabe"
    dis_env = {
        "LORRAX_DISABLE_NVME": "1",
        "LORRAX_TENSILE_STAGE": f"{dst_disabled}={src_dir}",
        "ROCBLAS_TENSILE_LIBPATH": str(dst_dir),
        "LMOD_SYSTEM_NAME": "frontier",
    }
    monkeypatch.setattr(launch_env.os, "environ", dis_env)
    res_dis = launch_env.prepare_launch_environment(bind_gpu=False, tune_threads=False, has_kfd=True, has_nvidiactl=False)
    assert res_dis["tensile_stage_applied"] is False
    assert not dst_disabled.exists()
    assert "ROCBLAS_TENSILE_LIBPATH" not in dis_env


def test_w45_select_gpu_per_node_tensile_stage_and_disable_nvme(tmp_path):
    """select_gpu.sh materializes LORRAX_TENSILE_STAGE under flock before exec and unsets on failure/disable."""
    select_gpu = _REPO / "src" / "ffi" / "cpp" / "select_gpu.sh"
    src_dir = tmp_path / "tensile_src"
    src_dir.mkdir()
    (src_dir / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"STAGE_OK")
    dst_dir = tmp_path / "node2_nvme" / "lorrax" / "tensile" / "11223344"

    env_base = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OMP_NUM_THREADS": "1",
        "SLURM_LOCALID": "0",
        "ROCR_VISIBLE_DEVICES": "0",
    }
    out = subprocess.check_output(
        [
            "bash", str(select_gpu), "bash", "-c",
            'printf "%s" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
        ],
        env={**env_base, "LORRAX_TENSILE_STAGE": f"{dst_dir}={src_dir}"},
        text=True,
    ).strip()
    assert out == str(dst_dir)
    assert (dst_dir / ".ready").is_file()
    assert (dst_dir / "TensileLibrary_lazy_gfx90a.dat").read_bytes() == b"STAGE_OK"

    # Missing source -> staging fails cleanly and unsets ROCBLAS_TENSILE_LIBPATH.
    dst_missing = tmp_path / "node3_nvme" / "lorrax" / "tensile" / "99999999"
    out_fail = subprocess.check_output(
        [
            "bash", str(select_gpu), "bash", "-c",
            'printf "%s" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
        ],
        env={
            **env_base,
            "LORRAX_TENSILE_STAGE": f"{dst_missing}={tmp_path / 'does_not_exist'}",
            "ROCBLAS_TENSILE_LIBPATH": str(dst_missing),
        },
        text=True,
    ).strip()
    assert out_fail == "UNSET"

    # LORRAX_DISABLE_NVME=1 skips staging and unsets managed /lorrax/tensile/ path.
    dst_off = tmp_path / "node4_nvme" / "lorrax" / "tensile" / "aaaaaaaa"
    out_off = subprocess.check_output(
        [
            "bash", str(select_gpu), "bash", "-c",
            'printf "%s" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
        ],
        env={
            **env_base,
            "LORRAX_DISABLE_NVME": "1",
            "LORRAX_TENSILE_STAGE": f"{dst_off}={src_dir}",
            "ROCBLAS_TENSILE_LIBPATH": str(dst_dir),
        },
        text=True,
    ).strip()
    assert out_off == "UNSET"
    assert not dst_off.exists()


# ---------------------------------------------------------------------------
# 5. BFC XLA_PYTHON_CLIENT_MEM_FRACTION clamping guard in runtime.__init__
# ---------------------------------------------------------------------------


def test_w44_bfc_mem_fraction_clamping_guard_and_preallocate_false_safety(monkeypatch):
    from lxkit import LEGS

    mi250x_bytes = 68_700_000_000
    monkeypatch.setattr(runtime, "_gpu_is_present", lambda: True)
    monkeypatch.setattr(runtime, "_gpu_leg", lambda: LEGS["ROCM"])
    monkeypatch.setattr(runtime, "_cached_device_total_bytes", lambda _ord=0: mi250x_bytes)
    monkeypatch.setenv("JAX_PLATFORMS", "rocm,cpu")
    policy_str = runtime.pool_fraction(mi250x_bytes)
    assert float(policy_str) == pytest.approx(0.9284, abs=0.05)

    def _clear_pool_vars():
        for k in (
            "XLA_PYTHON_CLIENT_ALLOCATOR",
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
        ):
            monkeypatch.delenv(k, raising=False)

    # (a) Oversized deprecated XLA_PYTHON_CLIENT_MEM_FRACTION=0.98 on ROCm BFC -> clamped down + warns!
    _clear_pool_vars()
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.98")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runtime.set_default_gpu_pool()
    msgs = [str(w.message) for w in caught]
    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == policy_str
    assert any("deprecated" in m for m in msgs)
    assert any("clamped" in m for m in msgs)

    # (b) Undersized legacy XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 -> warns without crashing.
    _clear_pool_vars()
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
    with warnings.catch_warnings(record=True) as caught_low:
        warnings.simplefilter("always")
        runtime.set_default_gpu_pool()
    msgs_low = [str(w.message) for w in caught_low]
    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.75"
    assert any("below ROCM's pool_fraction" in m for m in msgs_low)

    # (c) XLA_PYTHON_CLIENT_PREALLOCATE=false MUST NOT conflict, mutate, or raise!
    _clear_pool_vars()
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.98")
    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        runtime.set_default_gpu_pool()
    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.98"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert caught_off == []


# ---------------------------------------------------------------------------
# 6. Fail-closed GATE qe_schema_required_magnetic_2c in symmetry_maps.maps
# ---------------------------------------------------------------------------


def test_w44_symmaps_magnetic_2c_requires_qe_schema_fail_closed():
    from symmetry_maps import SymMaps

    eye = np.eye(3, dtype=np.int32)
    inv = -np.eye(3, dtype=np.int32)
    sym2 = np.stack([eye, inv], axis=0)
    kfull = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    def _wfn(**overrides):
        base = dict(
            ntran=2,
            sym_matrices=sym2,
            translations=np.zeros((2, 3), dtype=np.float64),
            kpoints=kfull,
            kgrid=np.array([2, 1, 1], dtype=np.int32),
            shift=np.zeros(3, dtype=np.float64),
            nkpts=2,
            nspinor=2,
            bvec=np.eye(3, dtype=np.float64),
            avec=np.eye(3, dtype=np.float64),
            atom_types=np.array([26], dtype=np.int32),
            atom_crys=np.zeros((1, 3), dtype=np.float64),
            trs_holds=False,
            qe_symmetry_binding=None,
            qe_symmetry_diagnostic="no nearby data-file-schema.xml found",
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Positive control: magnetic 2c ntran > 1 with WfnLoader schema check returning None -> REFUSES!
    with pytest.raises(ValueError, match="GATE qe_schema_required_magnetic_2c") as exc_info:
        SymMaps(_wfn())
    msg = str(exc_info.value)
    assert "data-file-schema.xml" in msg and "lorrax qe2wfn" in msg

    # Negative controls: each relaxed condition passes without firing the gate.
    # (1) Authenticated QE binding present.
    binding = SimpleNamespace(
        antiunitary=np.array([False, False], dtype=bool),
        qe_permitted_pure_time_reversal=False,
        schema_path="/tmp/data-file-schema.xml",
        schema_sha256="0" * 64,
    )
    assert SymMaps(_wfn(qe_symmetry_binding=binding)).operation_typing_source == "qe-schema"

    # (2) Nonmagnetic (trs_holds=True).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert SymMaps(_wfn(trs_holds=True)).trs_allowed is True

    # (3) Scalar (nspinor=1).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert SymMaps(_wfn(nspinor=1)).trs_allowed is False

    # (4) Nosym (ntran=1).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert SymMaps(_wfn(ntran=1, sym_matrices=eye[None], translations=np.zeros((1, 3)))).trs_allowed is False

    # (5) Pure in-memory math stub omitting qe_symmetry_binding/diagnostic (existing unit test compatibility).
    stub_dict = _wfn().__dict__.copy()
    stub_dict.pop("qe_symmetry_binding")
    stub_dict.pop("qe_symmetry_diagnostic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert SymMaps(SimpleNamespace(**stub_dict)).trs_allowed is False
