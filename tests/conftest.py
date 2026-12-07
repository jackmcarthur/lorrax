"""Seal the first-party source closure before any test imports a service.

A test body that imports ``gw.*`` first would resolve ``distrib_la`` (and its
peers) from whatever the interpreter installs, the sealed release under
``lx test``; a later ``file_io`` import in the same pytest worker then refuses
the mix (``SourceClosureError``).  The drivers seal at start-up; this does the
same once per test process (``runtime.source_closure``, idempotent).

Also sets CPU host-device emulation (``--xla_force_host_platform_device_count=4``)
and ``JAX_ENABLE_X64=1`` once at collection start before any test imports JAX,
and provides shared session-scoped 2x2 and 1x1 mesh fixtures so unit and
subsystem modules do not duplicate ``_make_mesh`` boilerplate.
"""
from runtime.source_closure import ensure_source_closure

ensure_source_closure()

import os  # noqa: E402

import pytest  # noqa: E402

os.environ.setdefault("JAX_ENABLE_X64", "1")
if os.environ.get("JAX_PLATFORMS", "").lower() in ("", "cpu"):
    _xf = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count" not in _xf:
        os.environ["XLA_FLAGS"] = (_xf + " --xla_force_host_platform_device_count=4").strip()

_SESSION_MESH_CACHE: dict[tuple, object] = {}


def get_session_mesh(px: int = 2, py: int = 2, *, cpu_only: bool = False):
    """Return a cached 2D ``('x', 'y')`` Mesh backed by session-scoped devices."""
    key = ("cpu" if cpu_only else "default", int(px), int(py))
    if key in _SESSION_MESH_CACHE:
        return _SESSION_MESH_CACHE[key]
    jax = pytest.importorskip("jax")
    import numpy as np
    from jax.sharding import Mesh

    jax.config.update("jax_enable_x64", True)
    devs = jax.devices("cpu") if cpu_only else jax.devices()
    need = int(px) * int(py)
    if len(devs) < need:
        pytest.skip(
            f"Need {need} {'host CPU ' if cpu_only else ''}JAX devices for {px}x{py} mesh "
            f"(found {len(devs)}; set XLA_FLAGS=--xla_force_host_platform_device_count={need})"
        )
    mesh = Mesh(np.array(devs[:need]).reshape(int(px), int(py)), ("x", "y"))
    _SESSION_MESH_CACHE[key] = mesh
    return mesh


@pytest.fixture(scope="session")
def mesh_2x2():
    """Shared session-scoped 2x2 ``('x', 'y')`` JAX Mesh."""
    return get_session_mesh(2, 2, cpu_only=False)


@pytest.fixture(scope="session")
def cpu_mesh_2x2():
    """Shared session-scoped 2x2 ``('x', 'y')`` emulated CPU Mesh."""
    return get_session_mesh(2, 2, cpu_only=True)


@pytest.fixture(scope="session")
def mesh_1x1():
    """Shared session-scoped 1x1 ``('x', 'y')`` JAX Mesh."""
    return get_session_mesh(1, 1, cpu_only=False)


@pytest.fixture(scope="session")
def cpu_mesh_1x1():
    """Shared session-scoped 1x1 ``('x', 'y')`` CPU Mesh."""
    return get_session_mesh(1, 1, cpu_only=True)


@pytest.fixture(autouse=True)
def _thaw_env_freeze_after_each_test():
    """Each test starts with an unfrozen environment and leaves os.environ as it found it.

    ``runtime.env_guard`` freezes the process environment once the runtime starts its
    native helper threads (production arming is unchanged); in one pytest process that
    freeze would otherwise carry into every later test (GATE env-frozen on a later
    ``set_default_env``).
    """
    saved = dict(os.environ)
    yield
    from runtime import env_guard
    env_guard.thaw_for_tests()
    for key in [k for k in os.environ if k not in saved]:
        del os.environ[key]
    for key, value in saved.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def _isolated_memory_model():
    """lxkit.memory's run figures and records are process state: no test leaks them."""
    from lxkit import memory
    yield
    memory.reset(run=True)


def host_ffi_available() -> bool:
    """True when ``liblorrax_ffi_host.so`` is discoverable on this machine."""
    try:
        from ffi.common import ffi_loader
        ffi_loader._locate_so("cpu")
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _cpu_disable_missing_host_gemm_ffi(monkeypatch):
    """Disable MKL batched-GEMM host FFI on CPU hosts lacking ``liblorrax_ffi_host.so``."""
    if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu" and not host_ffi_available():
        if "LORRAX_BANDS_GEMM_FFI" not in os.environ:
            monkeypatch.setenv("LORRAX_BANDS_GEMM_FFI", "0")
