"""Wave 40 Frontier ROCm portability & JAX 0.9.1 resilience unit tests (Builder F1).

Lightweight pure-Python / mock tests (zero heavy XLA compiles) covering:
1. Multi-node Frontier ``libhsa-runtime64.so`` shim (``config/frontier/rocm_env.sh``
   shared ``$HOME/.cache/lorrax/rocr-hmem`` default + ``/tmp`` fallback; per-node
   materialization in ``runtime.network_env``).
2. Explicit ``PlatformLeg`` capabilities (``distributed_context == 0.0`` on ROCM,
   ``has_distributed_cholesky``, ``eigh_workspace_external``, ``build_script``) and
   ``distrib_la._mesh_ctx`` lazy ``memory.note_distributed_context_open()`` accounting.
3. Frontier NVMe (``$BBPATH``, ``/mnt/bb/$USER``, ``$SLURM_TMPDIR``) &
   ``SLURM_TASKS_PER_NODE`` parsing across ``common.gpu_utils``, ``common.host_spill``,
   ``file_io._rank_local_scratch``, and ``lxkit.native_provider``.
4. JAX 0.9.1 private-API probes (``probe_lru_cache_internals``,
   ``probe_cache_write_signature``) and CPU/version-aware ``jit_debug_callback``
   across ``runtime.jax_support``, ``common.jax_compile_cache``, and callback call sites.
"""
from __future__ import annotations

import ast
import os
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Multi-node Frontier libhsa-runtime64.so shim
# ---------------------------------------------------------------------------


def test_w40_rocm_env_shared_home_default_and_tmp_fallback(tmp_path):
    """rocm_env.sh places libhsa-runtime64.so on node-local storage (/tmp/lorrax-$USER/rocr-hmem
    or $BBPATH/lorrax/rocr-hmem — never NFS $HOME/.cache), exports LORRAX_ROCR_SHIM for
    multi-node materialization, and honors explicit LORRAX_ROCR_SHIM_DIR."""
    rocm_env = _REPO / "config" / "frontier" / "rocm_env.sh"
    fake_hsa = tmp_path / "wheel" / "lib" / "libhsa-runtime64.so.1"
    fake_hsa.parent.mkdir(parents=True)
    fake_hsa.write_bytes(b"ELF-fake-hsa")

    # Stub python3 on PATH so rocm_env.sh resolves fake_hsa without a ROCm wheel.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    py_stub = fake_bin / "python3"
    py_stub.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' '{fake_hsa}'\n", encoding="utf-8")
    py_stub.chmod(0o755)

    base_env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "USER": f"lorrax_test_{os.getpid()}",
    }

    def _source_rocm_env(extra_env: dict[str, str]) -> tuple[str, str]:
        env = {**base_env, **extra_env}
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{rocm_env}" && printf "%s\\n%s\\n" "$LD_LIBRARY_PATH" "${{LORRAX_ROCR_SHIM:-}}"',
            ],
            env=env,
            text=True,
        ).splitlines()
        return out[0].split(":")[0], (out[1] if len(out) > 1 else "")

    try:
        # (a) Writable HOME (no BBPATH) -> node-local /tmp/lorrax-$USER/rocr-hmem/<id> (never $HOME/.cache).
        fake_home = tmp_path / "home_rw"
        fake_home.mkdir()
        shim_local_str, rocr_shim_val = _source_rocm_env({"HOME": str(fake_home)})
        shim_local = Path(shim_local_str)
        assert str(shim_local).startswith(f"/tmp/lorrax-{base_env['USER']}/rocr-hmem/")
        assert not str(shim_local).startswith(str(fake_home))
        link_local = shim_local / "libhsa-runtime64.so"
        assert link_local.is_symlink() and Path(os.readlink(link_local)) == fake_hsa
        assert rocr_shim_val == f"{link_local}={fake_hsa}"

        # Idempotent re-source keeps the exact same directory without duplicating LD_LIBRARY_PATH.
        ld_twice = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{rocm_env}" && source "{rocm_env}" && printf "%s\\n" "$LD_LIBRARY_PATH"',
            ],
            env={**base_env, "HOME": str(fake_home)},
            text=True,
        ).strip()
        assert ld_twice.split(":").count(str(shim_local)) == 1

        # (b) Explicit LORRAX_ROCR_SHIM_DIR override wins.
        custom_root = tmp_path / "custom_override"
        shim_custom_str, _ = _source_rocm_env(
            {"HOME": str(fake_home), "LORRAX_ROCR_SHIM_DIR": str(custom_root)}
        )
        shim_custom = Path(shim_custom_str)
        assert str(shim_custom).startswith(str(custom_root) + os.sep)
        assert (shim_custom / "libhsa-runtime64.so").is_symlink()

        # (c) Writable BBPATH (node-local NVMe) -> $BBPATH/lorrax/rocr-hmem/<id>.
        bb_dir = tmp_path / "nvme_bb"
        bb_dir.mkdir()
        shim_bb_str, _ = _source_rocm_env({"HOME": str(fake_home), "BBPATH": str(bb_dir)})
        shim_bb = Path(shim_bb_str)
        assert str(shim_bb).startswith(str(bb_dir / "lorrax" / "rocr-hmem") + os.sep)
        assert (shim_bb / "libhsa-runtime64.so").is_symlink()
        assert Path(os.readlink(shim_bb / "libhsa-runtime64.so")) == fake_hsa
    finally:
        tmp_base = Path(f"/tmp/lorrax-{base_env['USER']}")
        if tmp_base.exists():
            shutil.rmtree(tmp_base, ignore_errors=True)


def test_w40_network_env_materializes_missing_rocr_hmem_shim(tmp_path, monkeypatch):
    """runtime.network_env materializes libhsa-runtime64.so locally in any rocr-hmem/
    LD_LIBRARY_PATH entry before _require_launch_libraries checks it on ROCm."""
    from runtime import network_env as ne

    fake_hsa = tmp_path / "site_packages" / "_rocm_sdk_core" / "lib" / "libhsa-runtime64.so.1"
    fake_hsa.parent.mkdir(parents=True)
    fake_hsa.write_bytes(b"ELF-hsa-1")

    fake_plugin = tmp_path / "librccl-net.so"
    fake_plugin.write_bytes(b"ELF-rccl-net")

    missing_shim_dir = tmp_path / "node_local" / "rocr-hmem" / "abcdef012345"
    assert not missing_shim_dir.exists()

    monkeypatch.setattr(ne, "_find_wheel_hsa_runtime", lambda: str(fake_hsa))
    orig_site_profile = ne.site_profile

    def _patched_profile(env=os.environ):
        prof = orig_site_profile(env)
        if prof and prof.get("site") == "frontier":
            prof = dict(prof)
            rccl = dict(prof["rccl"])
            rccl_env = dict(rccl["env"])
            rccl_env["NCCL_NET_PLUGIN"] = str(fake_plugin)
            rccl["env"] = rccl_env
            prof["rccl"] = rccl
        return prof

    monkeypatch.setattr(ne, "site_profile", _patched_profile)

    env = {
        "LMOD_SYSTEM_NAME": "frontier",
        "JAX_PLATFORMS": "rocm,cpu",
        "SLURM_STEP_NUM_NODES": "2",
        "LD_LIBRARY_PATH": str(missing_shim_dir),
    }
    decision = ne.plan_network_environment(env, cxi=False)
    assert decision["policy"] == "frontier profile"
    link = missing_shim_dir / "libhsa-runtime64.so"
    assert link.is_symlink()
    assert Path(os.readlink(link)) == fake_hsa

    # Without any rocr-hmem/ entry or libhsa-runtime64.so, still refuses cleanly.
    bad_env = {**env, "LD_LIBRARY_PATH": str(tmp_path / "empty_dir")}
    with pytest.raises(RuntimeError, match="GATE launch_libraries"):
        ne.plan_network_environment(bad_env, cxi=False)


# ---------------------------------------------------------------------------
# 2. PlatformLeg capabilities & ROCm ELPA context accounting
# ---------------------------------------------------------------------------


def test_w40_platform_leg_capabilities_and_mesh_ctx_accounting(monkeypatch):
    """LEGS exposes explicit CUDA/ROCM/cpu capabilities, ROCM distributed_context is 0.0,
    and _mesh_ctx notifies lxkit.memory only when a real context is opened (not pricing_only)."""
    from distrib_la import _cusolvermp, _mesh_ctx
    from lxkit import LEGS, memory

    cuda = LEGS["CUDA"]
    rocm = LEGS["ROCM"]
    cpu = LEGS["cpu"]

    assert rocm.distributed_context[0] == 0.0
    assert "ELPA" in rocm.distributed_context[1]
    assert cuda.distributed_context[0] == pytest.approx(3.6e9)

    assert cuda.has_distributed_cholesky is True
    assert rocm.has_distributed_cholesky is False
    assert cpu.has_distributed_cholesky is False

    assert cuda.eigh_workspace_external is True
    assert rocm.eigh_workspace_external is False
    assert cpu.eigh_workspace_external is False

    assert cuda.build_script == "config/perlmutter/build_ffi_cuda.sh"
    assert rocm.build_script == "config/frontier/build_ffi_rocm.sh"
    assert cpu.build_script == "config/frontier/build_ffi_host.sh"

    # _mesh_ctx accounting: pricing_only must NOT open or note context; get_or_init_context MUST.
    opened_calls: list[int] = []
    monkeypatch.setattr(memory, "note_distributed_context_open", lambda *a, **k: opened_calls.append(1) or 0.0)
    monkeypatch.setattr(_mesh_ctx, "_CACHE", {})
    monkeypatch.setattr(_mesh_ctx, "_KEYS", {})
    monkeypatch.setattr(_mesh_ctx, "validate_mesh", lambda _m, require_square=False: (2, 2))
    monkeypatch.setattr(_mesh_ctx, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(_mesh_ctx, "ensure_registered", lambda _m, target=None: None)
    monkeypatch.setattr(_mesh_ctx.loader, "create_mesh_context", lambda **_kw: 4242)
    monkeypatch.setattr(_mesh_ctx.loader, "bind_context", lambda _p, _cfg, _h: 9001)
    monkeypatch.setattr(_mesh_ctx.jax, "process_index", lambda: 0)
    monkeypatch.setattr(_mesh_ctx.jax, "process_count", lambda: 4)

    fake_mesh = SimpleNamespace(axis_names=("x", "y"), shape={"x": 2, "y": 2})

    with _cusolvermp.pricing_only():
        _ = _mesh_ctx.context_key(fake_mesh)
    assert opened_calls == [], "pricing_only must not open or record a distributed context"

    h = _mesh_ctx.get_or_init_context(fake_mesh)
    assert h == 4242
    assert len(opened_calls) == 1

    # Second call hits cache without repeating note_distributed_context_open.
    assert _mesh_ctx.get_or_init_context(fake_mesh) == 4242
    assert len(opened_calls) == 1


# ---------------------------------------------------------------------------
# 3. Frontier NVMe (/mnt/bb/$USER) & SLURM_TASKS_PER_NODE parsing
# ---------------------------------------------------------------------------


def test_w40_slurm_tasks_per_node_and_node_local_nvme(tmp_path, monkeypatch):
    """parse_slurm_tasks_per_node, local_ranks_per_node, node_local_nvme_dir, host_spill,
    _rank_local_scratch, and lxkit.native_provider handle Frontier NVMe & Slurm formats."""
    from common import gpu_utils, host_spill
    from file_io import _rank_local_scratch as rls
    from lxkit import LEGS, native_provider as npv

    # (a) SLURM_TASKS_PER_NODE grammar
    assert gpu_utils.parse_slurm_tasks_per_node("8") == 8
    assert gpu_utils.parse_slurm_tasks_per_node("8(x2)") == 8
    assert gpu_utils.parse_slurm_tasks_per_node("4,4") == 4
    assert gpu_utils.parse_slurm_tasks_per_node("8(x4),4") == 8
    assert gpu_utils.parse_slurm_tasks_per_node("8(x4),4", node_id=0) == 8
    assert gpu_utils.parse_slurm_tasks_per_node("8(x4),4", node_id=4) == 4
    assert gpu_utils.parse_slurm_tasks_per_node("4,8(x2)") == 8
    assert gpu_utils.parse_slurm_tasks_per_node("4,8(x2)", node_id=0) == 4
    assert gpu_utils.parse_slurm_tasks_per_node("") is None
    assert gpu_utils.parse_slurm_tasks_per_node(None) is None
    assert gpu_utils.parse_slurm_tasks_per_node("0") is None
    assert gpu_utils.parse_slurm_tasks_per_node("not_a_count") is None

    # (b) local_ranks_per_node() reads SLURM_TASKS_PER_NODE before fallback
    for var in (
        "SLURM_NTASKS_PER_NODE", "SLURM_TASKS_PER_NODE", "SLURM_NODEID",
        "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE", "MPI_LOCALNRANKS", "PALS_LOCAL_SIZE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8(x2)")
    assert gpu_utils.local_ranks_per_node() == 8
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8(x4),4")
    monkeypatch.setenv("SLURM_NODEID", "4")
    assert gpu_utils.local_ranks_per_node() == 4

    # (c) node_local_nvme_dir(): BBPATH -> /mnt/bb/$USER -> SLURM_TMPDIR (rejecting tmpfs/lustre)
    bb_dir = tmp_path / "bbpath"
    bb_dir.mkdir()
    mnt_bb_root = tmp_path / "mnt_bb"
    mnt_bb_user = mnt_bb_root / "alice"
    mnt_bb_user.mkdir(parents=True)
    slurm_tmp = tmp_path / "slurm_tmp"
    slurm_tmp.mkdir()

    assert gpu_utils.node_local_nvme_dir(
        environ={"BBPATH": str(bb_dir), "USER": "alice", "SLURM_TMPDIR": str(slurm_tmp)},
        bb_root=str(mnt_bb_root),
        fstype_fn=lambda _p: "xfs",
    ) == os.path.abspath(str(bb_dir))

    assert gpu_utils.node_local_nvme_dir(
        environ={"USER": "alice", "SLURM_TMPDIR": str(slurm_tmp)},
        bb_root=str(mnt_bb_root),
        fstype_fn=lambda _p: "xfs",
    ) == os.path.abspath(str(mnt_bb_user))

    assert gpu_utils.node_local_nvme_dir(
        environ={"USER": "nobody_here", "SLURM_TMPDIR": str(slurm_tmp)},
        bb_root=str(mnt_bb_root),
        fstype_fn=lambda _p: "tmpfs",
    ) is None

    assert gpu_utils.node_local_nvme_dir(
        environ={"USER": "nobody_here", "SLURM_TMPDIR": str(slurm_tmp)},
        bb_root=str(mnt_bb_root),
        fstype_fn=lambda _p: "lustre",
    ) is None

    assert gpu_utils.node_local_nvme_dir(
        environ={"USER": "nobody_here", "SLURM_TMPDIR": str(slurm_tmp)},
        bb_root=str(mnt_bb_root),
        fstype_fn=lambda _p: "ext4",
    ) == os.path.abspath(str(slurm_tmp))

    # (d) host_spill promotes MEMBERWORK/SCRATCH to verified NVMe
    mw_root = tmp_path / "memberwork"
    mw_proj = mw_root / "chm123"
    mw_proj.mkdir(parents=True)
    monkeypatch.setenv("MEMBERWORK", str(mw_root))
    monkeypatch.setattr(gpu_utils, "node_local_nvme_dir", lambda **_kw: str(mnt_bb_user))
    assert host_spill._prefer_verified_local_nvme(str(mw_proj)) == str(mnt_bb_user)

    # (e) native_provider._is_node_local_path recognizes /mnt/bb, BBPATH, non-shared SLURM_TMPDIR
    monkeypatch.setenv("BBPATH", str(bb_dir))
    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_tmp))
    monkeypatch.setattr(npv, "_linux_mount_fstype", lambda p: "lustre" if "lustre" in p else "xfs")
    assert npv._is_node_local_path(Path("/mnt/bb/alice/venv/libfoo.so")) is True
    assert npv._is_node_local_path(bb_dir / "libfoo.so") is True
    assert npv._is_node_local_path(slurm_tmp / "libfoo.so") is True
    assert npv._is_node_local_path(Path("/lustre/orion/proj/libfoo.so")) is False

    # Shared SLURM_TMPDIR on Lustre must NOT be treated as node-local.
    lustre_tmp = Path("/lustre/orion/proj/fake_slurm_tmp")
    monkeypatch.setenv("SLURM_TMPDIR", str(lustre_tmp))
    assert npv._is_node_local_path(lustre_tmp / "libfoo.so") is False

    # (f) _rank_local_scratch uses dynamic ROCM device count (8, not hardcoded 4) & MEMBERWORK
    monkeypatch.setattr(rls, "_world_size", lambda: 16)
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: None)
    monkeypatch.delenv("SLURM_TASKS_PER_NODE", raising=False)
    monkeypatch.delenv("MV2_COMM_WORLD_LOCAL_SIZE", raising=False)
    monkeypatch.setattr("lxkit.startup_gpu_leg", lambda **_kw: LEGS["ROCM"])
    for gvar in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        monkeypatch.delenv(gvar, raising=False)
    assert rls._local_ranks_per_node() == 8

    monkeypatch.setattr(gpu_utils, "node_local_nvme_dir", lambda **_kw: None)
    monkeypatch.delenv("PSCRATCH", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)
    monkeypatch.setenv("MEMBERWORK", str(mw_root))
    monkeypatch.setenv("SLURM_JOB_ACCOUNT", "chm123")
    assert rls._default_scratch_dir() == os.path.abspath(str(mw_proj))


# ---------------------------------------------------------------------------
# 4. JAX 0.9.1 private-API probes & version/CPU-aware jit_debug_callback
# ---------------------------------------------------------------------------


def test_w40_jax_support_private_api_probes_and_graceful_degradation(monkeypatch):
    """probe_lru_cache_internals & probe_cache_write_signature accept valid 0.9.1/0.12
    surfaces, reject incompatible private shapes, and cache patchers degrade without crashing."""
    from common import jax_compile_cache as jcc
    from runtime import jax_support as js

    # (a) probe_lru_cache_internals
    class GoodLRU:
        def __init__(self, path):
            self.path = path
            self.eviction_enabled = False

        def put(self, key, value):
            pass

        def _evict_if_needed(self, *, additional_size=0):
            pass

    ok, reason = js.probe_lru_cache_internals(lru_mod=SimpleNamespace(LRUCache=GoodLRU))
    assert ok is True and reason == "ok"

    class BadLRUMissingEvict:
        def __init__(self, path):
            self.path = path
            self.eviction_enabled = False

        def put(self, key, value):
            pass

    ok_bad, reason_bad = js.probe_lru_cache_internals(
        lru_mod=SimpleNamespace(LRUCache=BadLRUMissingEvict)
    )
    assert ok_bad is False and "_evict_if_needed" in reason_bad

    class BadLRUArity:
        def put(self, key, value, extra):
            pass

        def _evict_if_needed(self, *, additional_size=0):
            pass

    ok_arity, reason_arity = js.probe_lru_cache_internals(
        lru_mod=SimpleNamespace(LRUCache=BadLRUArity)
    )
    assert ok_arity is False and "unexpected parameters" in reason_arity

    # (b) probe_cache_write_signature: both 5-arg (0.12) and 6-arg (0.9.1 host_callbacks) pass
    def _cw_012(cache_key, compile_time_secs, module_name, backend, executable):
        return ("012", cache_key)

    def _cw_091(cache_key, compile_time_secs, module_name, backend, executable, host_callbacks):
        return ("091", cache_key, host_callbacks)

    def _cw_bad(cache_key, module_name):
        return None

    def _put_ok(cache_key, module_name, executable, backend, compile_time):
        return None

    cfg_ok = SimpleNamespace(persistent_cache_min_compile_time_secs=SimpleNamespace(value=0.0))
    cc_ok = SimpleNamespace(put_executable_and_time=_put_ok)

    assert js.probe_cache_write_signature(
        compiler_mod=SimpleNamespace(_cache_write=_cw_012), cc_mod=cc_ok, config_mod=cfg_ok
    )[0] is True
    assert js.probe_cache_write_signature(
        compiler_mod=SimpleNamespace(_cache_write=_cw_091), cc_mod=cc_ok, config_mod=cfg_ok
    )[0] is True
    bad_cw_ok, bad_cw_reason = js.probe_cache_write_signature(
        compiler_mod=SimpleNamespace(_cache_write=_cw_bad), cc_mod=cc_ok, config_mod=cfg_ok
    )
    assert bad_cw_ok is False and "unsupported parameters" in bad_cw_reason

    # (c) Patch installers degrade gracefully (no crash) when probes fail.
    monkeypatch.setattr(js, "probe_lru_cache_internals", lambda **_kw: (False, "simulated drift"))
    monkeypatch.setattr(js, "probe_cache_write_signature", lambda **_kw: (False, "simulated drift"))
    jcc._install_atomic_lru_cache_put_patch()
    jcc._install_node_local_cache_writer_patch()

    # (d) Patched node-local _cache_write handles 6-arg JAX 0.9.1 calls (empty vs non-empty callbacks).
    puts: list[tuple] = []
    fake_compiler = types.ModuleType("jax._src.compiler")
    fake_compiler._cache_write = _cw_091
    fake_cc = types.ModuleType("jax._src.compilation_cache")
    fake_cc.put_executable_and_time = lambda *a: puts.append(a)
    fake_cfg = types.ModuleType("jax._src.config")
    fake_cfg.persistent_cache_min_compile_time_secs = SimpleNamespace(value=0.0)

    import jax._src as _jax_src

    monkeypatch.setitem(sys.modules, "jax._src.compiler", fake_compiler)
    monkeypatch.setitem(sys.modules, "jax._src.compilation_cache", fake_cc)
    monkeypatch.setitem(sys.modules, "jax._src.config", fake_cfg)
    monkeypatch.setattr(_jax_src, "compiler", fake_compiler, raising=False)
    monkeypatch.setattr(_jax_src, "compilation_cache", fake_cc, raising=False)
    monkeypatch.setattr(_jax_src, "config", fake_cfg, raising=False)
    monkeypatch.setattr(
        js,
        "probe_cache_write_signature",
        lambda **_kw: (True, "ok"),
    )
    saved_idx, saved_writer = jcc._STATE.proc_idx, jcc._STATE.is_cache_writer
    try:
        jcc._STATE.proc_idx = 8
        jcc._STATE.is_cache_writer = True
        jcc._install_node_local_cache_writer_patch()
        assert getattr(fake_compiler, "_lorrax_node_local_writer_installed", False) is True
        # Non-empty host_callbacks on 0.9.1 -> skipped without error
        fake_compiler._cache_write("k1", 1.5, "mod_cb", "be", "exe", ["cb"])
        assert puts == []
        # Empty host_callbacks on 0.9.1 -> persisted cleanly
        fake_compiler._cache_write("k2", 1.5, "mod_clean", "be", "exe", [])
        assert len(puts) == 1 and puts[0][0] == "k2"
    finally:
        jcc._STATE.proc_idx = saved_idx
        jcc._STATE.is_cache_writer = saved_writer


def test_w40_jit_debug_callback_safety_and_call_sites(monkeypatch):
    """jit_debug_callback safely no-ops without a local CPU device or on ROCm JAX 0.9.1,
    stays active on CPU and CUDA/ROCm JAX 0.12, and all 6 call sites are guarded."""
    from runtime import jax_support as js

    invoked: list[tuple] = []
    fake_jax = SimpleNamespace(
        local_devices=lambda backend=None: (_ for _ in ()).throw(RuntimeError("no cpu"))
        if backend == "cpu"
        else [SimpleNamespace(platform="rocm", device_kind="AMD Instinct MI250X")],
        default_backend=lambda: "rocm",
        debug=SimpleNamespace(callback=lambda fn, *a, **kw: invoked.append((fn, a, kw))),
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    # 1. Missing local CPU device -> safe False + no-op (never crashes!)
    assert js.has_local_cpu_device() is False
    assert js.jit_debug_callback_safe() is False
    assert js.jit_debug_callback(lambda x: x, 1) is False
    assert invoked == []

    # 2. Local CPU device present, ROCm + JAX 0.9.1 -> False (cache-safe no-op)
    fake_jax.local_devices = (
        lambda backend=None: [SimpleNamespace(platform="cpu", device_kind="cpu")]
        if backend == "cpu"
        else [SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")]
    )
    fake_jax.default_backend = lambda: "gpu"
    monkeypatch.setattr(js, "describe", lambda: {"version_info": (0, 9, 1)})
    assert js.has_local_cpu_device() is True
    assert js.jit_debug_callback_safe() is False
    assert js.jit_debug_callback_safe(allow_non_cacheable=True) is True
    assert js.jit_debug_callback(lambda x: x, 1) is False
    assert invoked == []

    # 3. ROCm + JAX 0.12 + CPU device -> True (invokes callback)
    monkeypatch.setattr(js, "describe", lambda: {"version_info": (0, 12, 0, 1)})
    assert js.jit_debug_callback_safe() is True
    assert js.jit_debug_callback(lambda x: x, 7, ordered=False) is True
    assert len(invoked) == 1

    # 4. Pure CPU backend even on JAX 0.9.1 -> True (CPU unit tests keep callbacks active)
    fake_jax.default_backend = lambda: "cpu"
    monkeypatch.setattr(js, "describe", lambda: {"version_info": (0, 9, 1)})
    assert js.jit_debug_callback_safe() is True

    # 5. CUDA + CPU device -> True
    fake_jax.default_backend = lambda: "gpu"
    fake_jax.local_devices = (
        lambda backend=None: [SimpleNamespace(platform="cpu", device_kind="cpu")]
        if backend == "cpu"
        else [SimpleNamespace(platform="gpu", device_kind="NVIDIA A100-SXM4-80GB")]
    )
    assert js.jit_debug_callback_safe() is True

    # 6. AST audit of the 6 guarded call sites (zero raw unguarded jax.debug.callback in src/ sites)
    for rel in (
        "src/bse/absorption_haydock.py",
        "src/solvers/davidson_fixed.py",
        "src/solvers/lanczos.py",
    ):
        src = (_REPO / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        raw_debug_cb = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "callback"
            and isinstance(n.func.value, ast.Attribute)
            and n.func.value.attr == "debug"
        ]
        assert raw_debug_cb == [], f"unguarded jax.debug.callback in {rel}: {raw_debug_cb}"
        assert "jit_debug_callback" in src

    rc_src = (_REPO / "services/distrib_la/src/distrib_la/_result_check.py").read_text(encoding="utf-8")
    assert "_traced_notice_callback_safe" in rc_src

    rp_src = (_REPO / "src/centroid/refine_probes.py").read_text(encoding="utf-8")
    assert "jit_debug_callback_safe" in rp_src and "has_local_cpu_device" in rp_src

    psi_src = (_REPO / "src/common/psi_G_store.py").read_text(encoding="utf-8")
    assert "_rchunk_kernel_direct" in psi_src and "_bandchunk_fullr_kernel_direct" in psi_src
