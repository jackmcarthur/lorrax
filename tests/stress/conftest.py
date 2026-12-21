"""Shared pytest configuration and session fixtures for ``tests/stress/``.

Imports ``runtime`` before ``numpy``/``jax``/``h5py`` to satisfy
``tools/lint/test_runtime_first.py`` and OpenBLAS spin policy.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import runtime  # noqa: F401

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tests.stress._telemetry import BaselineLedger, is_rank0  # noqa: E402

_STRESS_ROOT = Path(__file__).resolve().parent
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in _TRUTHY


def _is_accel_device(dev) -> bool:
    return str(getattr(dev, "platform", "")).lower() in ("gpu", "cuda", "rocm")


def _has_gpu_hardware_hint() -> bool:
    """Fast pre-init hint for GPU nodes so CPU-only hosts never bootstrap GPU communicators."""
    plat = (os.environ.get("JAX_PLATFORMS") or "").strip().lower()
    if plat == "cpu":
        return False
    if any(tok in plat for tok in ("cuda", "rocm", "gpu")):
        return True
    if os.path.exists("/dev/nvidia0") or os.path.exists("/dev/kfd"):
        return True
    for var in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = (os.environ.get(var) or "").strip()
        if val and val not in ("-1", "NoDevFiles", "none", "None"):
            return True
    return False


def pytest_collection_modifyitems(config, items) -> None:
    """Auto-mark every test discovered under ``tests/stress/`` with ``pytest.mark.stress``."""
    del config
    stress_root_str = str(_STRESS_ROOT)
    for item in items:
        item_path = str(getattr(item, "path", "") or getattr(item, "fspath", ""))
        if item_path.startswith(stress_root_str):
            item.add_marker(pytest.mark.stress)


def _existing_runtime_mesh():
    """Return the active runtime mesh if ``runtime`` has already initialized one."""
    get_mesh = getattr(runtime, "get_mesh", None)
    if callable(get_mesh):
        try:
            mesh = get_mesh()
            if mesh is not None:
                return mesh
        except Exception:  # noqa: BLE001
            pass
    stack = getattr(runtime, "_STACK", None)
    if stack is not None and getattr(stack, "mesh", None) is not None:
        return stack.mesh
    return None


def _launcher_world_size() -> int:
    """Return MPI/Slurm world size from launcher env (defaults to 1)."""
    for var in ("SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        raw = (os.environ.get(var) or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    return 1


def _non_square_skip_msg(world: int, n_dev: int) -> str:
    return (
        f"stress_gpu requires a square device mesh matching world size "
        f"(got world={world}, devices={n_dev}). "
        "Frontier 8-GCD node requires square launch: "
        "srun -N1 -n4 --gpus-per-task=1 or -N2 -n16 --gpus-per-task=1"
    )


def _ensure_square_mesh(mesh):
    """Ensure ``mesh`` has square 2D ``('x', 'y')`` axes of side ``sqrt(P)`` matching ``world``."""
    import jax
    from jax.sharding import Mesh

    devs = list(mesh.devices.flat) if mesh is not None else list(jax.devices())
    n_dev = len(devs)
    try:
        world = int(jax.process_count())
    except Exception:  # noqa: BLE001
        world = n_dev
    if world > 1:
        side = int(math.isqrt(world))
        if side < 1 or side * side != world or n_dev != world:
            pytest.skip(_non_square_skip_msg(world, n_dev))
    else:
        side = int(math.isqrt(n_dev))
        if side < 1 or side * side != n_dev:
            pytest.skip(_non_square_skip_msg(world, n_dev))
    if (
        mesh is not None
        and tuple(getattr(mesh, "axis_names", ())) == ("x", "y")
        and tuple(int(mesh.shape[a]) for a in ("x", "y")) == (side, side)
    ):
        return mesh
    return Mesh(np.asarray(devs).reshape(side, side), ("x", "y"))


@pytest.fixture(scope="session")
def stress_gpu_mesh():
    """Session-scoped real GPU ``sqrt(P) x sqrt(P)`` mesh for ``stress_gpu`` tests.

    On CPU-only hosts, skips unless ``LORRAX_STRESS_REQUIRE_GPU=1`` (which fails closed).
    On real GPU nodes, initializes the runtime communicator stack ONCE and reuses the
    single runtime mesh across all GPU micro-stress tests.
    """
    require_gpu = _env_truthy("LORRAX_STRESS_REQUIRE_GPU")
    plat_env = (os.environ.get("JAX_PLATFORMS") or "").strip().lower()
    if plat_env == "cpu":
        msg = "stress_gpu requires real GPU devices (JAX_PLATFORMS=cpu)"
        if require_gpu:
            pytest.fail(msg)
        pytest.skip(msg)

    mesh = _existing_runtime_mesh()
    if mesh is not None:
        if any(_is_accel_device(d) for d in mesh.devices.flat):
            return _ensure_square_mesh(mesh)
        msg = "stress_gpu requires real CUDA/ROCm GPU devices (active runtime mesh is CPU)"
        if require_gpu:
            pytest.fail(msg)
        pytest.skip(msg)

    if not _has_gpu_hardware_hint():
        msg = "stress_gpu requires real CUDA/ROCm GPU devices (none detected on host)"
        if require_gpu:
            pytest.fail(msg)
        pytest.skip(msg)

    world_env = _launcher_world_size()
    if world_env > 1:
        side_env = int(math.isqrt(world_env))
        if side_env * side_env != world_env:
            pytest.skip(_non_square_skip_msg(world_env, world_env))

    stack = runtime.initialize_communicator_stack(platform="gpu")
    mesh = stack.mesh
    if not any(_is_accel_device(d) for d in mesh.devices.flat):
        msg = (
            f"stress_gpu requires real CUDA/ROCm GPU devices; "
            f"runtime initialized platform={stack.platform!r}"
        )
        if require_gpu:
            pytest.fail(msg)
        pytest.skip(msg)
    return _ensure_square_mesh(mesh)


@pytest.fixture(scope="session")
def stress_shared_dir(tmp_path_factory):
    """Shared scratch directory agreed across all ranks (safe for multi-rank PHDF5 tests)."""
    from common.collectives import all_gather_processes, barrier, process_count

    ntasks_env = _launcher_world_size()
    if ntasks_env > 1 and int(process_count()) <= 1:
        # Ensure multi-rank runtime is initialized before querying process_count().
        import runtime

        runtime.initialize_communicator_stack(platform="gpu" if _has_gpu_hardware_hint() else "cpu")

    env_scratch = (os.environ.get("LORRAX_STRESS_SCRATCH") or "").strip()
    if env_scratch:
        base = Path(env_scratch)
    elif int(process_count()) > 1:
        scratch_root = (os.environ.get("SCRATCH") or "").strip()
        base = Path(scratch_root) / "lorrax_stress_tmp" if scratch_root else Path(tempfile.gettempdir())
    else:
        base = tmp_path_factory.mktemp("lorrax_stress")

    if int(process_count()) <= 1:
        run_dir = base / f"run_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield run_dir
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        return

    # Multi-process: rank 0 creates one shared path and broadcasts it via host collectives.
    buf = np.zeros(512, dtype=np.uint8)
    created: Path | None = None
    if is_rank0():
        base.mkdir(parents=True, exist_ok=True)
        job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        created = base / f"lorrax_stress_{job_tag}_{uuid.uuid4().hex[:8]}"
        created.mkdir(parents=True, exist_ok=True)
        raw = str(created).encode("utf-8")
        if len(raw) >= buf.size:
            raise RuntimeError(f"Shared stress scratch path too long ({len(raw)} B): {created}")
        buf[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)

    gathered = np.asarray(all_gather_processes(buf), dtype=np.uint8)
    raw0 = bytes(gathered[0]).split(b"\x00", 1)[0]
    shared = Path(raw0.decode("utf-8"))
    barrier("stress_shared_dir_ready")
    try:
        yield shared
    finally:
        barrier("stress_shared_dir_pre_cleanup")
        if is_rank0():
            shutil.rmtree(shared, ignore_errors=True)
        barrier("stress_shared_dir_post_cleanup")


@pytest.fixture(scope="session")
def stress_ledger():
    """Session-scoped telemetry ledger; prints rank-0 scorecard and optional reports at teardown."""
    ledger = BaselineLedger()
    yield ledger
    ledger.finalize()
