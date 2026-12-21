"""Unit tests for Wave 41 ROCm HIP-graph XLA flag default & rocm_env.sh strict-shell safety.

Covers:
1. ``LEGS["ROCM"].xla_flag_defaults`` declares ``("--xla_gpu_enable_command_buffer", "")``
   (mitigating ROCm 7.14.1 / JAX 0.9.1 P=1 HIP-graph ``HIP_ERROR_Unknown`` crashes)
   while ``LEGS["CUDA"]`` does not disable command buffers.
2. ``runtime.set_default_xla_gpu_autotune`` serializes ``("--xla_gpu_enable_command_buffer", "")``
   as ``--xla_gpu_enable_command_buffer=`` (never dropping the flag or omitting ``=``),
   is idempotent on repeated calls, preserves caller overrides, and leaves CPU startup untouched.
3. ``config/frontier/rocm_env.sh`` passes ``bash -n`` and ``bash -euo pipefail`` cleanly both
   with and without a ROCm wheel, including when ``HOME`` is unset or unwritable.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import runtime

from lxkit import LEGS

_REPO = Path(__file__).resolve().parents[2]


def test_w41_rocm_xla_flag_defaults_disable_command_buffer():
    """LEGS['ROCM'] declares ('--xla_gpu_enable_command_buffer', ''); CUDA does not."""
    rocm_flags = dict(LEGS["ROCM"].xla_flag_defaults)
    assert rocm_flags["--xla_gpu_autotune_level"] == "0"
    assert rocm_flags["--xla_gpu_disable_async_collectives"] == "ALLCOLLECTIVES"
    assert rocm_flags["--xla_gpu_enable_nccl_comm_splitting"] == "false"
    assert "--xla_gpu_enable_command_buffer" in rocm_flags
    assert rocm_flags["--xla_gpu_enable_command_buffer"] == ""

    cuda_flags = dict(LEGS["CUDA"].xla_flag_defaults)
    assert "--xla_gpu_enable_command_buffer" not in cuda_flags


def test_w41_runtime_xla_flags_builder_serializes_rocm_command_buffer_and_respects_overrides(
    monkeypatch,
):
    """runtime.set_default_xla_gpu_autotune emits `--xla_gpu_enable_command_buffer=` for ROCM,
    stays idempotent, preserves caller overrides, and leaves forced CPU runs untouched."""
    saved_record = dict(runtime._XLA_GPU_AUTOTUNE)
    monkeypatch.setattr(runtime, "_gpu_leg", lambda: LEGS["ROCM"])
    try:
        # 1. Empty XLA_FLAGS -> appends `--xla_gpu_enable_command_buffer=` (with `=`, never bare).
        monkeypatch.delenv("XLA_FLAGS", raising=False)
        rec = runtime.set_default_xla_gpu_autotune(platform="gpu")
        tokens = os.environ["XLA_FLAGS"].split()
        assert "--xla_gpu_enable_command_buffer=" in tokens
        assert "--xla_gpu_enable_command_buffer" not in tokens
        assert "--xla_gpu_autotune_level=0" in tokens
        assert "--xla_gpu_disable_async_collectives=ALLCOLLECTIVES" in tokens
        assert "--xla_gpu_enable_nccl_comm_splitting=false" in tokens
        assert rec["leg"] == "ROCM"
        assert rec["flags"]["--xla_gpu_enable_command_buffer"] == {
            "value": "",
            "provenance": "LORRAX default for the ROCM leg (lxkit.LEGS)",
        }

        # 2. Idempotent second call must not duplicate `--xla_gpu_enable_command_buffer=`.
        before = os.environ["XLA_FLAGS"]
        rec2 = runtime.set_default_xla_gpu_autotune(platform="gpu")
        assert os.environ["XLA_FLAGS"] == before
        assert os.environ["XLA_FLAGS"].split().count("--xla_gpu_enable_command_buffer=") == 1
        assert rec2["flags"]["--xla_gpu_enable_command_buffer"]["value"] == ""

        # 3. Caller override (`=FUSION,CUBLAS`) wins intact while remaining defaults still merge.
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_command_buffer=FUSION,CUBLAS")
        rec_ovr = runtime.set_default_xla_gpu_autotune(platform="gpu")
        ovr_tokens = os.environ["XLA_FLAGS"].split()
        assert "--xla_gpu_enable_command_buffer=FUSION,CUBLAS" in ovr_tokens
        assert "--xla_gpu_enable_command_buffer=" not in ovr_tokens
        assert "--xla_gpu_autotune_level=0" in ovr_tokens
        assert "--xla_gpu_disable_async_collectives=ALLCOLLECTIVES" in ovr_tokens
        assert "--xla_gpu_enable_nccl_comm_splitting=false" in ovr_tokens
        assert rec_ovr["flags"]["--xla_gpu_enable_command_buffer"] == {
            "value": "FUSION,CUBLAS",
            "provenance": "caller-supplied XLA_FLAGS",
        }

        # 4. Caller space-separated override (`--flag VALUE`) also wins intact.
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_command_buffer FUSION")
        rec_sp = runtime.set_default_xla_gpu_autotune(platform="gpu")
        assert "--xla_gpu_enable_command_buffer=" not in os.environ["XLA_FLAGS"].split()
        assert rec_sp["flags"]["--xla_gpu_enable_command_buffer"] == {
            "value": "FUSION",
            "provenance": "caller-supplied XLA_FLAGS",
        }

        # 5. Caller explicit empty override (`--xla_gpu_enable_command_buffer=`) is respected.
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
        rec_empty = runtime.set_default_xla_gpu_autotune(platform="gpu")
        assert os.environ["XLA_FLAGS"].split().count("--xla_gpu_enable_command_buffer=") == 1
        assert rec_empty["flags"]["--xla_gpu_enable_command_buffer"] == {
            "value": "",
            "provenance": "caller-supplied XLA_FLAGS",
        }

        # 6. Forced CPU startup does not inject GPU defaults.
        monkeypatch.delenv("XLA_FLAGS", raising=False)
        rec_cpu = runtime.set_default_xla_gpu_autotune(platform="cpu")
        assert "XLA_FLAGS" not in os.environ
        assert rec_cpu["applicable"] is False
    finally:
        runtime._XLA_GPU_AUTOTUNE.clear()
        runtime._XLA_GPU_AUTOTUNE.update(saved_record)


def test_w41_rocm_env_strict_shell_safety(tmp_path):
    """config/frontier/rocm_env.sh passes bash -n and bash -euo pipefail across all wheel/HOME states."""
    rocm_env = _REPO / "config" / "frontier" / "rocm_env.sh"

    # (a) Syntax check.
    subprocess.run(["bash", "-n", str(rocm_env)], check=True)

    # (b) No ROCm wheel (python3 exits non-zero on `import _rocm_sdk_core`) under `set -euo pipefail`.
    fail_bin = tmp_path / "fail_bin"
    fail_bin.mkdir()
    fail_py = fail_bin / "python3"
    fail_py.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fail_py.chmod(0o755)
    res_no_wheel = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'source "{rocm_env}"'],
        env={"PATH": f"{fail_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "no ROCm wheel" in res_no_wheel.stderr

    # (c) Stubbed ROCm wheel under `set -euo pipefail`: writable HOME, unset HOME, unwritable HOME.
    fake_hsa = tmp_path / "wheel" / "lib" / "libhsa-runtime64.so.1"
    fake_hsa.parent.mkdir(parents=True)
    fake_hsa.write_bytes(b"ELF-fake-hsa")
    ok_bin = tmp_path / "ok_bin"
    ok_bin.mkdir()
    ok_py = ok_bin / "python3"
    ok_py.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' '{fake_hsa}'\n", encoding="utf-8")
    ok_py.chmod(0o755)

    test_user = f"lorrax_w41_{os.getpid()}"
    base_env = {"PATH": f"{ok_bin}:/usr/bin:/bin", "USER": test_user}
    try:
        # Writable HOME + idempotent double source under set -euo pipefail -> node-local /tmp (never NFS $HOME).
        home_rw = tmp_path / "home_rw"
        home_rw.mkdir()
        out_rw = subprocess.check_output(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{rocm_env}" && source "{rocm_env}" && printf "%s\\n" "$LD_LIBRARY_PATH"',
            ],
            env={**base_env, "HOME": str(home_rw)},
            text=True,
        ).strip()
        shim_rw = Path(out_rw.split(":")[0])
        assert str(shim_rw).startswith(f"/tmp/lorrax-{test_user}/rocr-hmem/")
        assert not str(shim_rw).startswith(str(home_rw))
        assert out_rw.split(":").count(str(shim_rw)) == 1
        assert Path(os.readlink(shim_rw / "libhsa-runtime64.so")) == fake_hsa

        # Unset HOME under set -euo pipefail -> cleanly falls back to /tmp/lorrax-$USER without unbound var error.
        out_no_home = subprocess.check_output(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{rocm_env}" && printf "%s\\n" "$LD_LIBRARY_PATH"',
            ],
            env=dict(base_env),
            text=True,
        ).strip()
        shim_tmp = Path(out_no_home.split(":")[0])
        assert str(shim_tmp).startswith(f"/tmp/lorrax-{test_user}/rocr-hmem/")
        assert Path(os.readlink(shim_tmp / "libhsa-runtime64.so")) == fake_hsa

        # Unwritable HOME/.cache under set -euo pipefail -> falls back cleanly.
        home_ro = tmp_path / "home_ro"
        (home_ro / ".cache").mkdir(parents=True)
        (home_ro / ".cache").chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            out_ro = subprocess.check_output(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f'source "{rocm_env}" && printf "%s\\n" "$LD_LIBRARY_PATH"',
                ],
                env={**base_env, "HOME": str(home_ro)},
                text=True,
            ).strip()
            assert (Path(out_ro.split(":")[0]) / "libhsa-runtime64.so").is_symlink()
        finally:
            (home_ro / ".cache").chmod(stat.S_IRWXU)
    finally:
        tmp_base = Path(f"/tmp/lorrax-{test_user}")
        if tmp_base.exists():
            shutil.rmtree(tmp_base, ignore_errors=True)
