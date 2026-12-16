"""Pure-CPU unit tests for self-sufficient ``runtime.launch_env`` startup,
shared ``LORRAX_PREFIX`` verification stamps and cubin seeding, CLI wiring,
and non-Shifter diagnostic strings.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types

import pytest

from runtime import launch_env


# ---------------------------------------------------------------------------
# GPU binding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("local_id,expected", [(0, "0"), (1, "1"), (2, "2"), (3, "3")])
def test_cuda_4gpu_slurm_localid_binding(tmp_path, local_id, expected):
    env = {
        "SLURM_LOCALID": str(local_id),
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "SCRATCH": str(tmp_path),
    }
    res = launch_env.prepare_launch_environment(env=env, has_kfd=False, has_nvidiactl=True)
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    assert res["gpu_device"] == expected
    assert "ROCR_VISIBLE_DEVICES" not in env
    assert "HIP_VISIBLE_DEVICES" not in env


def test_cuda_non_zero_based_list_and_ompi_pmi_local_rank(tmp_path):
    env_slurm = {
        "SLURM_LOCALID": "1",
        "CUDA_VISIBLE_DEVICES": "2,3",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_slurm, has_kfd=False, has_nvidiactl=True)
    assert env_slurm["CUDA_VISIBLE_DEVICES"] == "3"

    env_ompi = {
        "OMPI_COMM_WORLD_LOCAL_RANK": "2",
        "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_ompi, has_kfd=False, has_nvidiactl=True)
    assert env_ompi["CUDA_VISIBLE_DEVICES"] == "6"

    env_pmi = {
        "PMI_LOCAL_RANK": "0",
        "CUDA_VISIBLE_DEVICES": "1,3",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_pmi, has_kfd=False, has_nvidiactl=True)
    assert env_pmi["CUDA_VISIBLE_DEVICES"] == "1"


def test_frontier_1gpu_rocr_passthrough_and_mpich_untouched():
    env = {
        "LMOD_SYSTEM_NAME": "frontier",
        "SLURM_LOCALID": "2",
        "ROCR_VISIBLE_DEVICES": "2",
        "MPICH_GPU_SUPPORT_ENABLED": "1",
    }
    res = launch_env.prepare_launch_environment(env=env, has_kfd=True, has_nvidiactl=False)
    assert env["ROCR_VISIBLE_DEVICES"] == "2"
    assert "HIP_VISIBLE_DEVICES" not in env
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "CUDA_CACHE_PATH" not in env
    assert env["MPICH_GPU_SUPPORT_ENABLED"] == "1"
    assert "untouched" in str(res["gpu_action"])


def test_cuda_1gpu_cgroup_passthrough(tmp_path):
    env = {
        "SLURM_LOCALID": "3",
        "CUDA_VISIBLE_DEVICES": "0",
        "SCRATCH": str(tmp_path),
    }
    res = launch_env.prepare_launch_environment(env=env, has_kfd=False, has_nvidiactl=True)
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert "untouched" in str(res["gpu_action"])


def test_lorrax_gpu_device_override_and_refusal(tmp_path):
    env = {
        "SLURM_LOCALID": "1",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "LORRAX_GPU_DEVICE": "3,1",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env, has_kfd=False, has_nvidiactl=True)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"

    bad_env = {
        "SLURM_LOCALID": "2",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "LORRAX_GPU_DEVICE": "0,1",
        "SCRATCH": str(tmp_path),
    }
    with pytest.raises(RuntimeError, match="LORRAX_GPU_DEVICE.*local rank 2"):
        launch_env.prepare_launch_environment(env=bad_env, has_kfd=False, has_nvidiactl=True)


def test_rocm_never_sets_both_rocr_and_hip():
    # Both set -> selects from ROCR and pops HIP to avoid double-filtering.
    env_both = {
        "SLURM_LOCALID": "2",
        "ROCR_VISIBLE_DEVICES": "0,1,2,3",
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
    }
    launch_env.prepare_launch_environment(env=env_both, has_kfd=True, has_nvidiactl=False)
    assert env_both["ROCR_VISIBLE_DEVICES"] == "2"
    assert "HIP_VISIBLE_DEVICES" not in env_both

    # Only HIP set -> updates HIP and leaves ROCR unset.
    env_hip = {
        "SLURM_LOCALID": "3",
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
    }
    launch_env.prepare_launch_environment(env=env_hip, has_kfd=True, has_nvidiactl=False)
    assert env_hip["HIP_VISIBLE_DEVICES"] == "3"
    assert "ROCR_VISIBLE_DEVICES" not in env_hip

    # LORRAX_GPU_DEVICE with ROCm vendor + HIP set -> sets ROCR and pops HIP.
    env_override = {
        "SLURM_LOCALID": "1",
        "LORRAX_GPU_DEVICE": "4,5",
        "LORRAX_GPU_VENDOR": "rocm",
        "HIP_VISIBLE_DEVICES": "0,1",
    }
    launch_env.prepare_launch_environment(env=env_override, has_kfd=False, has_nvidiactl=False)
    assert env_override["ROCR_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in env_override

    # /dev/kfd only (no visible vars) -> sets ROCR_VISIBLE_DEVICES=local_id.
    env_kfd = {"SLURM_LOCALID": "3"}
    launch_env.prepare_launch_environment(env=env_kfd, has_kfd=True, has_nvidiactl=False)
    assert env_kfd["ROCR_VISIBLE_DEVICES"] == "3"
    assert "HIP_VISIBLE_DEVICES" not in env_kfd


def test_slurm_gpu_fallbacks_single_process_and_empty_mask(tmp_path):
    # SLURM_STEP_GPUS fallback
    env_step = {"SLURM_LOCALID": "2", "SLURM_STEP_GPUS": "4,5,6,7", "SCRATCH": str(tmp_path)}
    launch_env.prepare_launch_environment(env=env_step, has_kfd=False, has_nvidiactl=True)
    assert env_step["CUDA_VISIBLE_DEVICES"] == "6"

    # SLURM_JOB_GPUS single-entry fallback
    env_job = {"SLURM_LOCALID": "0", "SLURM_JOB_GPUS": "3", "SCRATCH": str(tmp_path)}
    launch_env.prepare_launch_environment(env=env_job, has_kfd=False, has_nvidiactl=True)
    assert env_job["CUDA_VISIBLE_DEVICES"] == "3"

    # Injected has_gpu=True fallback with no GPU env vars
    env_dev = {"SLURM_LOCALID": "2", "SCRATCH": str(tmp_path)}
    launch_env.prepare_launch_environment(env=env_dev, has_gpu=True, has_kfd=False, has_nvidiactl=False)
    assert env_dev["CUDA_VISIBLE_DEVICES"] == "2"

    # Single-process invocation (no SLURM_LOCALID / MPI rank / LORRAX_GPU_DEVICE) -> untouched
    env_single = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "SCRATCH": str(tmp_path)}
    launch_env.prepare_launch_environment(env=env_single, has_kfd=False, has_nvidiactl=True)
    assert env_single["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"

    # Explicit empty CUDA_VISIBLE_DEVICES="" is preserved (device masking)
    env_masked = {"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "", "SCRATCH": str(tmp_path)}
    launch_env.prepare_launch_environment(env=env_masked, has_gpu=True, has_kfd=False, has_nvidiactl=True)
    assert env_masked["CUDA_VISIBLE_DEVICES"] == ""


# ---------------------------------------------------------------------------
# MPICH_GPU_SUPPORT_ENABLED and CUDA_CACHE_PATH
# ---------------------------------------------------------------------------

def test_mpich_gpu_support_and_cuda_cache_path(tmp_path):
    # Perlmutter CUDA: overwrites craype-accel-nvidia80's MPICH_GPU_SUPPORT_ENABLED=1
    env_pm = {
        "NERSC_HOST": "perlmutter",
        "MPICH_GPU_SUPPORT_ENABLED": "1",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_pm, has_kfd=False, has_nvidiactl=True)
    assert env_pm["MPICH_GPU_SUPPORT_ENABLED"] == "0"
    assert env_pm["CUDA_CACHE_PATH"] == str(tmp_path / ".cache" / "lorrax" / "cuda_jit")

    # LORRAX_CACHE_ROOT wins over SCRATCH
    env_root = {
        "LORRAX_CACHE_ROOT": str(tmp_path / "custom_cache"),
        "SCRATCH": str(tmp_path),
        "CUDA_CACHE_PATH": "   ",  # blank counts as unset
    }
    launch_env.prepare_launch_environment(env=env_root, has_kfd=False, has_nvidiactl=True)
    assert env_root["CUDA_CACHE_PATH"] == str(tmp_path / "custom_cache" / "cuda_jit")

    # XDG_CACHE_HOME fallback when SCRATCH missing/nonexistent
    env_xdg = {
        "SCRATCH": str(tmp_path / "does_not_exist"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
    }
    launch_env.prepare_launch_environment(env=env_xdg, has_kfd=False, has_nvidiactl=True)
    assert env_xdg["CUDA_CACHE_PATH"] == str(tmp_path / "xdg" / "lorrax" / "cuda_jit")

    # Explicit non-blank CUDA_CACHE_PATH is preserved
    env_keep = {
        "SCRATCH": str(tmp_path),
        "CUDA_CACHE_PATH": "/fast/nv_cache",
    }
    launch_env.prepare_launch_environment(env=env_keep, has_kfd=False, has_nvidiactl=True)
    assert env_keep["CUDA_CACHE_PATH"] == "/fast/nv_cache"

    # CPU platform sets MPICH_GPU_SUPPORT_ENABLED=0, skips CUDA_CACHE_PATH and GPU binding
    env_cpu = {
        "SLURM_LOCALID": "1",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "MPICH_GPU_SUPPORT_ENABLED": "1",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(
        platform="cpu", env=env_cpu, has_kfd=False, has_nvidiactl=True
    )
    assert env_cpu["MPICH_GPU_SUPPORT_ENABLED"] == "0"
    assert "CUDA_CACHE_PATH" not in env_cpu
    assert env_cpu["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"

    # JAX_PLATFORMS=cpu behaves identically to platform="cpu"
    env_jax_cpu = {
        "SLURM_LOCALID": "1",
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_jax_cpu, has_kfd=False, has_nvidiactl=True)
    assert env_jax_cpu["MPICH_GPU_SUPPORT_ENABLED"] == "0"
    assert "CUDA_CACHE_PATH" not in env_jax_cpu
    assert env_jax_cpu["CUDA_VISIBLE_DEVICES"] == "0,1"


# ---------------------------------------------------------------------------
# cudart shim and line buffering
# ---------------------------------------------------------------------------

def test_ensure_cudart_shim_idempotent_and_replaces_stale(tmp_path):
    target1 = tmp_path / "libcudart.so.13"
    target2 = tmp_path / "libcudart.so.13.1"
    target1.write_text("v1", encoding="utf-8")
    target2.write_text("v2", encoding="utf-8")
    link = tmp_path / "nested" / "cudart-hmem" / "libcudart.so"

    assert launch_env.ensure_cudart_shim(f"{link}={target1}") is True
    assert link.is_symlink() and os.readlink(link) == str(target1)

    # Idempotent re-run
    assert launch_env.ensure_cudart_shim(f"{link}={target1}") is True
    assert os.readlink(link) == str(target1)

    # Replaces stale target
    assert launch_env.ensure_cudart_shim(f"{link}={target2}") is True
    assert os.readlink(link) == str(target2)

    # Malformed specs return False without raising
    assert launch_env.ensure_cudart_shim("") is False
    assert launch_env.ensure_cudart_shim("no_equals_sign") is False
    assert launch_env.ensure_cudart_shim("=missing_link") is False


def test_configure_line_buffering_handles_streams(monkeypatch):
    calls: list[dict[str, object]] = []

    class _GoodStream:
        def reconfigure(self, **kw):
            calls.append(kw)

    class _BadStream:
        def reconfigure(self, **kw):
            raise OSError("not supported")

    monkeypatch.setattr(sys, "stdout", _GoodStream())
    monkeypatch.setattr(sys, "stderr", _BadStream())
    launch_env.configure_line_buffering()
    assert calls == [{"line_buffering": True}]

    # Stream with no reconfigure attribute
    monkeypatch.setattr(sys, "stdout", object())
    monkeypatch.setattr(sys, "stderr", object())
    launch_env.configure_line_buffering()


# ---------------------------------------------------------------------------
# SMT sibling deduplication and thread hygiene
# ---------------------------------------------------------------------------

def test_parse_cpu_list_and_smt_deduplication():
    assert launch_env.parse_cpu_list("0-3,8,10-11") == {0, 1, 2, 3, 8, 10, 11}
    assert launch_env.parse_cpu_list("0,64") == {0, 64}

    # Perlmutter-style 16 physical cores x 2 SMT threads (0..15 paired with 64..79)
    affinity = set(range(0, 16)) | set(range(64, 80))
    sibs = {}
    for c in range(16):
        sibs[c] = (c, c + 64)
        sibs[c + 64] = (c, c + 64)
    keep, topo_ok = launch_env.deduplicate_smt_siblings(affinity, siblings_by_cpu=sibs)
    assert topo_ok is True
    assert keep == set(range(0, 16))

    # Already one hardware thread per physical core
    keep_phys, topo_ok_phys = launch_env.deduplicate_smt_siblings(
        set(range(0, 16)), siblings_by_cpu=sibs
    )
    assert topo_ok_phys is True
    assert keep_phys == set(range(0, 16))

    # Missing sysfs topology for any CPU leaves the full mask untouched
    keep_bad, topo_ok_bad = launch_env.deduplicate_smt_siblings(
        {0, 1, 64, 65},
        read_siblings=lambda cpu: "0,64" if cpu in (0, 64) else None,
    )
    assert topo_ok_bad is False
    assert keep_bad == {0, 1, 64, 65}


def test_thread_hygiene_caller_omp_and_live_affinity(monkeypatch, tmp_path):
    # Caller-supplied OMP_NUM_THREADS is preserved verbatim
    env_caller = {
        "SLURM_STEP_ID": "0",
        "OMP_NUM_THREADS": "6",
        "SCRATCH": str(tmp_path),
    }
    launch_env.prepare_launch_environment(env=env_caller, has_kfd=False, has_nvidiactl=False)
    assert env_caller["OMP_NUM_THREADS"] == "6"
    assert env_caller["LORRAX_RANK_THREADS"] == (
        "runtime: OMP_NUM_THREADS=6 exported by the caller; mask and threads unchanged"
    )

    # Live path with mocked affinity + sysfs (32 HTs -> 16 physical cores -> OMP=14)
    fake_env = {
        "SLURM_STEP_ID": "1",
        "SLURM_LOCALID": "2",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "SCRATCH": str(tmp_path),
    }
    set_affinity_calls: list[set[int]] = []
    monkeypatch.setattr(launch_env.os, "environ", fake_env)
    monkeypatch.setattr(launch_env, "configure_line_buffering", lambda: None)
    monkeypatch.setattr(
        launch_env.os,
        "sched_getaffinity",
        lambda _pid: set(range(0, 16)) | set(range(64, 80)),
    )
    monkeypatch.setattr(
        launch_env.os,
        "sched_setaffinity",
        lambda _pid, cpus: set_affinity_calls.append(set(cpus)),
    )
    monkeypatch.setattr(
        launch_env,
        "_read_sysfs_thread_siblings",
        lambda cpu: f"{cpu % 64},{(cpu % 64) + 64}",
    )

    launch_env.prepare_launch_environment(has_kfd=False, has_nvidiactl=True)
    assert set_affinity_calls == [set(range(0, 16))]
    assert fake_env["CUDA_VISIBLE_DEVICES"] == "2"
    assert fake_env["OMP_NUM_THREADS"] == "14"
    assert fake_env["OPENBLAS_NUM_THREADS"] == "1"
    assert fake_env["MKL_NUM_THREADS"] == "1"
    assert "cut from 32 CPUs to 16" in fake_env["LORRAX_RANK_THREADS"]

    # Second call on the same live env is idempotent (no second sched_setaffinity)
    snap = dict(fake_env)
    launch_env.prepare_launch_environment(has_kfd=False, has_nvidiactl=True)
    assert fake_env == snap
    assert len(set_affinity_calls) == 1


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

def test_prepare_launch_environment_idempotency(tmp_path):
    cases = [
        (
            {
                "SLURM_LOCALID": "2",
                "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                "MPICH_GPU_SUPPORT_ENABLED": "1",
                "OMP_NUM_THREADS": "8",
                "SCRATCH": str(tmp_path),
            },
            dict(has_kfd=False, has_nvidiactl=True),
        ),
        (
            {
                "SLURM_LOCALID": "3",
                "ROCR_VISIBLE_DEVICES": "0,1,2,3",
                "HIP_VISIBLE_DEVICES": "0,1,2,3",
                "OMP_NUM_THREADS": "7",
            },
            dict(has_kfd=True, has_nvidiactl=False),
        ),
        (
            {
                "SLURM_LOCALID": "1",
                "LORRAX_GPU_DEVICE": "2,3",
                "SCRATCH": str(tmp_path),
            },
            dict(has_kfd=False, has_nvidiactl=True),
        ),
    ]
    for env, kw in cases:
        launch_env.prepare_launch_environment(env=env, **kw)
        after_first = dict(env)
        launch_env.prepare_launch_environment(env=env, **kw)
        assert env == after_first


# ---------------------------------------------------------------------------
# Shared LORRAX_PREFIX verification stamp and cubin seeding
# ---------------------------------------------------------------------------

def test_shared_prefix_verification_stamp(tmp_path, monkeypatch):
    import runtime

    user_cache = tmp_path / "user_cache"
    prefix = tmp_path / "shared_prefix"
    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(user_cache))
    monkeypatch.setenv("LORRAX_PREFIX", str(prefix))

    device_kind = "NVIDIA A100-SXM4-40GB"
    user_stamp = runtime.install_verification_stamp(device_kind)
    shared_stamp = runtime.shared_install_verification_stamp(device_kind)
    assert user_stamp.parent == user_cache / "perfcheck"
    assert shared_stamp == prefix / "share" / "lorrax" / "perfcheck" / user_stamp.name

    # Neither stamp exists yet -> unverified
    facts0 = runtime._install_verification_facts("gpu", device_kind)
    assert facts0 == {"applicable": True, "verified": False, "stamp": str(user_stamp)}

    # Shared group install stamp verifies the run cleanly
    shared_stamp.parent.mkdir(parents=True, exist_ok=True)
    shared_stamp.write_text('{"ok": true}\n', encoding="utf-8")
    facts_shared = runtime._install_verification_facts("cuda", device_kind)
    assert facts_shared == {"applicable": True, "verified": True, "stamp": str(shared_stamp)}
    assert runtime._install_verification_lines({"install_verification": facts_shared}, "WARN ") == []

    # Per-user stamp takes precedence when present
    user_stamp.parent.mkdir(parents=True, exist_ok=True)
    user_stamp.write_text('{"ok": true}\n', encoding="utf-8")
    facts_user = runtime._install_verification_facts("gpu", device_kind)
    assert facts_user == {"applicable": True, "verified": True, "stamp": str(user_stamp)}

    # CPU backend is not applicable
    assert runtime._install_verification_facts("cpu", "cpu") == {"applicable": False}

    # Unsetting LORRAX_PREFIX returns None for shared stamp
    monkeypatch.delenv("LORRAX_PREFIX")
    assert runtime.shared_install_verification_stamp(device_kind) is None


def test_shared_prefix_cubin_seeding(tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    import ffi.fft as ffi_fft

    user_cache = tmp_path / "user_cache"
    prefix = tmp_path / "shared_prefix"
    shared_store = prefix / "share" / "lorrax" / "cubin_store"
    shared_store.mkdir(parents=True, exist_ok=True)
    shared_cubin = shared_store / "test_shared_kernel.cubin"
    shared_cubin.write_bytes(b"FAKECUBIN")

    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(user_cache))
    monkeypatch.setenv("LORRAX_PREFIX", str(prefix))
    monkeypatch.setattr(ffi_fft, "CUBIN_STORE", tmp_path / "empty_checkout_store")
    ffi_fft.seed_cubin_cache.cache_clear()
    try:
        cache_dir = Path(ffi_fft.cubin_cache_dir())
        linked = cache_dir / "test_shared_kernel.cubin"
        assert linked.is_symlink()
        assert os.readlink(linked) == str(shared_cubin)
    finally:
        ffi_fft.seed_cubin_cache.cache_clear()


# ---------------------------------------------------------------------------
# CLI dispatch integration and non-Shifter diagnostics
# ---------------------------------------------------------------------------

def test_cli_calls_launch_env_for_drivers_only(monkeypatch):
    import cli

    events: list[str] = []
    monkeypatch.setattr(
        launch_env,
        "configure_line_buffering",
        lambda: events.append("line_buffering"),
    )
    monkeypatch.setattr(
        launch_env,
        "prepare_launch_environment",
        lambda **kw: events.append("prepare_launch_environment") or {},
    )

    fake_gw = types.ModuleType("gw.gw_jax")
    fake_gw.cli_main = lambda argv: (events.append(f"gw:{argv}"), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gw.gw_jax", fake_gw)

    fake_qe = types.ModuleType("file_io.qe2wfn")
    fake_qe.cli_main = lambda argv: (events.append(f"qe2wfn:{argv}"), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "file_io.qe2wfn", fake_qe)

    fake_doc = types.ModuleType("lxkit.cli")
    fake_doc.main = lambda argv: (events.append(f"doctor:{argv}"), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lxkit.cli", fake_doc)

    orig_argv = list(sys.argv)
    assert cli.main(["gw", "-i", "deck.toml"]) == 0
    assert events == ["line_buffering", "prepare_launch_environment", "gw:['-i', 'deck.toml']"]
    assert sys.argv == orig_argv

    events.clear()
    assert cli.main(["qe2wfn", "save_dir"]) == 0
    assert events == ["line_buffering", "qe2wfn:['save_dir']"]

    events.clear()
    assert cli.main(["doctor"]) == 0
    assert events == ["line_buffering", "doctor:['doctor']"]


def test_non_shifter_diagnostic_strings():
    from lxkit import LEGS
    from runtime import network_env
    from distrib_la import loader as dla_loader
    import file_io._slab_io_ffi as slab_ffi

    refusal = network_env._sockets_refusal("perlmutter", 2, "NCCL_NET=Socket is set", "no_vni", LEGS["CUDA"])
    assert "lx run" not in refusal
    assert "lorrax-env.sh" in refusal

    assert "run_shifter.sh" not in dla_loader._BUILD_HINTS["CUDA"]
    assert "config/perlmutter/build_ffi_cuda.sh" in dla_loader._BUILD_HINTS["CUDA"]

    for text in slab_ffi._SLAB_IO_FIX.values():
        assert "run_shifter.sh" not in text
        assert "Shifter" not in text and "shifter" not in text
    assert "config/perlmutter/build_ffi_cuda.sh" in slab_ffi._SLAB_IO_FIX["probe"]
    assert "config/perlmutter/install_deps.sh" in slab_ffi._SLAB_IO_FIX["loader"]
