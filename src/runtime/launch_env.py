"""Self-sufficient per-rank launch environment setup (pure Python stdlib).

Replaces the external wrapper boilerplate previously required before invoking
LORRAX under ``srun`` (``select_gpu.sh``, ``python -u``,
``MPICH_GPU_SUPPORT_ENABLED=0``, ``CUDA_CACHE_PATH``, and ``LORRAX_CUDART_SHIM``
symlink materialization).

All operations are idempotent and pure stdlib so they can run both from the
``lorrax <subcommand>`` CLI dispatcher and at the top of ``runtime.bootstrap()``
before any JAX, NumPy, MPI, CUDA, or ROCm library initializes.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping
import os
import sys

__all__ = [
    "configure_line_buffering",
    "ensure_cudart_shim",
    "ensure_rocr_shim",
    "ensure_tensile_stage",
    "parse_cpu_list",
    "deduplicate_smt_siblings",
    "prepare_launch_environment",
]

_LOCAL_RANK_ENVS = (
    "SLURM_LOCALID",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "PMI_LOCAL_RANK",
)
_STEP_ENVS = (
    "SLURM_STEP_ID",
    "SLURM_LOCALID",
    "OMPI_COMM_WORLD_RANK",
    "PMI_LOCAL_RANK",
)
_VISIBLE_DEVICE_ENVS = (
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
)
_SLURM_GPU_ENVS = (
    "SLURM_STEP_GPUS",
    "SLURM_JOB_GPUS",
)
_ROCM_VENDOR_TOKENS = frozenset({"rocm", "amd", "hip"})
_CUDA_VENDOR_TOKENS = frozenset({"cuda", "nvidia"})


def configure_line_buffering() -> None:
    """Enable line buffering on ``sys.stdout`` and ``sys.stderr`` when supported.

    Equivalent to ``python -u`` for line-oriented rank logs so Slurm file
    redirection flushes every line without external flags.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(line_buffering=True)
            except (OSError, ValueError, AttributeError):
                pass


def _parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _first_jax_platform(env: Mapping[str, str]) -> str:
    raw = env.get("JAX_PLATFORMS", "")
    if not raw:
        return ""
    return raw.split(",", 1)[0].strip().lower()


def _parse_local_rank(env: Mapping[str, str]) -> tuple[int, str | None]:
    """Return ``(local_rank, source_var)`` from Slurm/MPI local-rank env vars."""
    for var in _LOCAL_RANK_ENVS:
        raw = env.get(var, "").strip()
        if not raw:
            continue
        try:
            rank = int(raw)
        except ValueError:
            continue
        if rank >= 0:
            return rank, var
    return 0, None


def _is_rocm(
    env: Mapping[str, str],
    *,
    source_var: str = "",
    has_kfd: bool | None = None,
    has_nvidiactl: bool | None = None,
) -> bool:
    """Detect ROCm vs CUDA identically to ``src/ffi/cpp/select_gpu.sh``."""
    if source_var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        return True
    if env.get("ROCR_VISIBLE_DEVICES", "").strip() or env.get("HIP_VISIBLE_DEVICES", "").strip():
        return True
    vendor = env.get("LORRAX_GPU_VENDOR", "").strip().lower()
    if vendor in _ROCM_VENDOR_TOKENS:
        return True
    if "rocm" in env.get("JAX_PLATFORMS", "").lower():
        return True
    kfd = os.path.exists("/dev/kfd") if has_kfd is None else bool(has_kfd)
    nvidiactl = os.path.exists("/dev/nvidiactl") if has_nvidiactl is None else bool(has_nvidiactl)
    return kfd and not nvidiactl


def _resolve_cache_root(env: Mapping[str, str]) -> str:
    """Resolve LORRAX's per-user cache root identically to ``lxkit.user_cache_root``."""
    explicit = env.get("LORRAX_CACHE_ROOT", "").strip()
    if explicit:
        return explicit
    scratch = env.get("SCRATCH", "").strip()
    if scratch and os.path.isdir(scratch) and os.access(scratch, os.W_OK | os.X_OK):
        return os.path.join(scratch, ".cache", "lorrax")
    xdg = env.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lorrax")


def _ensure_hmem_shim(spec: str) -> bool:
    """Idempotently create a node-local ``<link>=<target>`` HMEM symlink.

    Uses a per-PID temporary symlink + ``os.replace`` so concurrent ranks on
    the same node never race.
    """
    spec = (spec or "").strip()
    if "=" not in spec:
        return False
    link, target = spec.split("=", 1)
    link, target = link.strip(), target.strip()
    if not link or not target:
        return False
    try:
        try:
            if os.readlink(link) == target:
                return True
        except OSError:
            pass
        parent = os.path.dirname(link)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{link}.tmp.{os.getpid()}"
        try:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            os.symlink(target, tmp)
            os.replace(tmp, link)
        except OSError:
            try:
                if os.path.lexists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            try:
                return os.readlink(link) == target
            except OSError:
                return False
        return True
    except OSError:
        return False


def ensure_cudart_shim(spec: str) -> bool:
    """Idempotently create the ``<link>=<target>`` symlink for libfabric CUDA HMEM.

    Matches ``src/ffi/cpp/select_gpu.sh`` semantics and uses a per-PID temporary
    symlink + ``os.replace`` so concurrent ranks on the same node never race.
    """
    return _ensure_hmem_shim(spec)


def ensure_rocr_shim(spec: str) -> bool:
    """Idempotently create the ``<link>=<target>`` symlink for libfabric ROCr HMEM.

    Mirrors :func:`ensure_cudart_shim` for multi-node ROCm launches whose
    ``config/frontier/rocm_env.sh`` puts node-local ``rocr-hmem`` on
    ``LD_LIBRARY_PATH`` and exports ``LORRAX_ROCR_SHIM``. Also materializes the
    sibling unversioned ``libhsa-amd-aqlprofile64.so`` symlink when the ROCm
    wheel ships ``libhsa-amd-aqlprofile64.so.1`` alongside ``libhsa-runtime64.so.1``
    so ``rocprofv3 --pmc`` hardware counters resolve ``kAqlProfileLib``.
    """
    ok = _ensure_hmem_shim(spec)
    if ok and "=" in spec:
        link, target = spec.split("=", 1)
        link, target = link.strip(), target.strip()
        aql_target = os.path.join(os.path.dirname(target), "libhsa-amd-aqlprofile64.so.1")
        if os.path.isfile(aql_target):
            aql_link = os.path.join(os.path.dirname(link), "libhsa-amd-aqlprofile64.so")
            _ensure_hmem_shim(f"{aql_link}={aql_target}")
    return ok


def _nvme_disabled(env: Mapping[str, str]) -> bool:
    return str(env.get("LORRAX_DISABLE_NVME", "") or "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _active_tensile_arch(env: Mapping[str, str]) -> str:
    """Return active ROCm GPU arch for Tensile filtering, or '' when unknown (full copy)."""
    explicit = (env.get("LORRAX_ELPA_GFX", "") or "").strip()
    if explicit:
        return explicit
    site = (env.get("LORRAX_SITE_PROFILE") or env.get("LMOD_SYSTEM_NAME") or "").strip().lower()
    if site == "frontier":
        return "gfx90a"
    return ""


def _writable_nvme_dir(env: Mapping[str, str]) -> str | None:
    """Return writable node-local NVMe root (``BBPATH`` or ``/mnt/bb/$USER``), else ``None``."""
    if _nvme_disabled(env):
        return None
    bbpath = (env.get("BBPATH", "") or "").strip()
    if bbpath and os.path.isdir(bbpath) and os.access(bbpath, os.W_OK | os.X_OK):
        return bbpath
    user = (env.get("USER", "") or "").strip()
    if not user:
        try:
            import pwd
            user = pwd.getpwuid(os.getuid()).pw_name
        except Exception:                                     # noqa: BLE001
            user = ""
    if user:
        mnt = os.path.join("/mnt/bb", user)
        if os.path.isdir(mnt) and os.access(mnt, os.W_OK | os.X_OK):
            return mnt
    return None


def _discover_tensile_src(env: Mapping[str, str]) -> str | None:
    """Locate the wheel's ``rocblas/library`` directory without recursive traversal."""
    explicit = (env.get("LORRAX_TENSILE_SRC", "") or "").strip()
    if explicit and os.path.isdir(explicit):
        return explicit
    import glob
    prefixes: list[str] = []
    venv = (env.get("VIRTUAL_ENV", "") or "").strip()
    if venv:
        prefixes.append(venv)
    if sys.prefix and sys.prefix not in prefixes:
        prefixes.append(sys.prefix)
    for prefix in prefixes:
        for pat in (
            os.path.join(prefix, "lib", "python*", "site-packages", "_rocm_sdk_libraries", "lib", "rocblas", "library"),
            os.path.join(prefix, "lib", "python*", "site-packages", "_rocm_sdk_libraries_*", "lib", "rocblas", "library"),
        ):
            for hit in sorted(glob.glob(pat)):
                if os.path.isdir(hit):
                    return hit
    cur = (env.get("ROCBLAS_TENSILE_LIBPATH", "") or "").strip()
    if cur and os.path.isdir(cur) and "/lorrax/tensile/" not in cur:
        return cur
    return None


def _copy_tensile_filtered(src: str, dst: str, *, arch: str = "gfx90a") -> None:
    """Stage only active-arch (``*<arch>*``) + non-``gfx*`` metadata entries from ``src`` into ``dst``.

    Falls back to copying the full ``src`` directory when zero entries match ``arch``
    so non-standard or minimal Tensile layouts are never broken.
    """
    import re
    import shutil

    gfx_re = re.compile(r"gfx[0-9][0-9a-f]{2,}", re.IGNORECASE)
    arch_low = arch.lower()
    matched_arch = False
    keep: list[os.DirEntry] = []
    with os.scandir(src) as it:
        for entry in it:
            name = entry.name
            if arch_low and arch_low in name.lower():
                keep.append(entry)
                matched_arch = True
            elif not gfx_re.search(name):
                keep.append(entry)
    if not matched_arch or not keep:
        shutil.copytree(src, dst, symlinks=True)
        return
    os.makedirs(dst, exist_ok=True)
    for entry in keep:
        target = os.path.join(dst, entry.name)
        if entry.is_symlink():
            os.symlink(os.readlink(entry.path), target)
        elif entry.is_dir(follow_symlinks=False):
            shutil.copytree(entry.path, target, symlinks=True)
        else:
            shutil.copy2(entry.path, target)


def ensure_tensile_stage(
    spec: str,
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
) -> bool:
    """Idempotently stage rocBLAS Tensile files per node from ``<dst>=<src>``.

    Uses non-blocking ``fcntl.flock(LOCK_EX | LOCK_NB)`` with bounded retry up to
    ``timeout_s`` (default 120 s), an atomic temp dir, arch-filtered staging
    (active ``*gfx90a*`` + non-arch metadata, falling back to full copy if zero
    arch files match), and a ``.ready`` marker so concurrent ranks on remote
    compute nodes stage Tensile once per node without NFS storms. Honors
    ``LORRAX_DISABLE_NVME=1`` (returns ``False``).
    """
    target_env = os.environ if env is None else env
    if _nvme_disabled(target_env):
        return False
    spec = (spec or "").strip()
    if "=" not in spec:
        return False
    dst, src = spec.split("=", 1)
    dst, src = dst.strip(), src.strip()
    if not dst or not src:
        return False
    ready_marker = os.path.join(dst, ".ready")
    if os.path.isfile(ready_marker):
        return True
    if not os.path.isdir(src):
        return False
    try:
        import fcntl
        import shutil
        import time
    except ImportError:
        return False
    parent = os.path.dirname(dst)
    tid = os.path.basename(dst)
    try:
        if parent:
            os.makedirs(parent, exist_ok=True)
        lock_path = os.path.join(parent or ".", f".{tid}.lock")
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        fh = open(lock_path, "a", encoding="utf-8")
    except OSError:
        return False
    locked = False
    try:
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if os.path.isfile(ready_marker):
                    return True
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.05)
        if os.path.isfile(ready_marker):
            return True
        tmp_dir = f"{dst}.tmp.{os.getpid()}"
        try:
            if os.path.lexists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)
            _copy_tensile_filtered(src, tmp_dir, arch=_active_tensile_arch(target_env))
            with open(os.path.join(tmp_dir, ".ready"), "wb"):
                pass
            if os.path.lexists(dst):
                shutil.rmtree(dst, ignore_errors=True)
            os.replace(tmp_dir, dst)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return os.path.isfile(ready_marker)
    except OSError:
        return False
    finally:
        if locked:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            fh.close()
        except OSError:
            pass


def parse_cpu_list(text: str) -> set[int]:
    """Parse Linux sysfs cpulist syntax (e.g. ``'0-3,8,10-11'``) into CPU indices."""
    out: set[int] = set()
    for part in str(text).strip().split(","):
        part = part.strip()
        if not part:
            continue
        lo_s, sep, hi_s = part.partition("-")
        lo = int(lo_s)
        hi = int(hi_s) if sep else lo
        if hi < lo:
            lo, hi = hi, lo
        out.update(range(lo, hi + 1))
    return out


def _read_sysfs_thread_siblings(cpu: int) -> str | None:
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def deduplicate_smt_siblings(
    affinity: Iterable[int],
    siblings_by_cpu: Mapping[int, Iterable[int]] | None = None,
    *,
    read_siblings: Callable[[int], str | None] | None = None,
) -> tuple[set[int], bool]:
    """Keep the lowest hardware thread in ``affinity`` per physical core.

    Returns ``(selected_cpus, topology_complete)``. When sysfs topology is
    incomplete for any CPU in ``affinity``, returns ``(set(affinity), False)``
    so callers leave the affinity mask untouched.
    """
    mask = {int(c) for c in affinity}
    if not mask:
        return set(), False

    reader = _read_sysfs_thread_siblings if read_siblings is None else read_siblings
    keep: set[int] = set()
    topo_ok = True

    for cpu in sorted(mask):
        if siblings_by_cpu is not None:
            raw_sibs = siblings_by_cpu.get(cpu)
            if raw_sibs is None:
                topo_ok = False
                sibs = {cpu}
            else:
                sibs = {int(s) for s in raw_sibs}
        else:
            raw_text = reader(cpu)
            if not raw_text:
                topo_ok = False
                sibs = {cpu}
            else:
                try:
                    sibs = parse_cpu_list(raw_text)
                except ValueError:
                    topo_ok = False
                    sibs = {cpu}
        has_lower_sibling = any(c < cpu and c in mask for c in sibs)
        if not has_lower_sibling:
            keep.add(cpu)

    if not topo_ok:
        return set(mask), False
    return keep, True


def _compute_omp_threads(n_cores: int) -> int:
    return max(1, n_cores - 2) if n_cores > 3 else 1


def _bind_rank_gpu(
    env: MutableMapping[str, str],
    *,
    has_gpu: bool | None,
    has_kfd: bool,
    has_nvidiactl: bool,
) -> tuple[str | None, str]:
    """Bind this rank to one GPU device when inside a multi-rank/Slurm/MPI step."""
    if env.get("LORRAX_ALL_GPUS", "").strip().lower() in ("1", "true", "yes", "on"):
        return None, "skipped (LORRAX_ALL_GPUS=1)"
    local_id, local_rank_var = _parse_local_rank(env)
    explicit_raw = env.get("LORRAX_GPU_DEVICE", "").strip()
    if local_rank_var is None and not explicit_raw:
        return None, "skipped (single-process)"

    selected: str | None = None
    source_var = ""

    if explicit_raw:
        entries = _parse_csv_list(explicit_raw)
        if local_id < 0 or local_id >= len(entries):
            raise RuntimeError(
                f"LORRAX_GPU_DEVICE={explicit_raw!r} has no entry for local rank "
                f"{local_id}; it must list one device per rank on this node."
            )
        selected = entries[local_id]
        source_var = "LORRAX_GPU_DEVICE"
    else:
        found_visible = False
        for var in _VISIBLE_DEVICE_ENVS:
            entries = _parse_csv_list(env.get(var))
            if not entries:
                continue
            found_visible = True
            if len(entries) == 1:
                return entries[0], f"untouched ({var}={entries[0]})"
            if 0 <= local_id < len(entries):
                selected = entries[local_id]
                source_var = var
            else:
                return None, f"unchanged ({var} has {len(entries)} entries < local_id {local_id})"
            break

        if not found_visible:
            # Respect an explicit empty mask (e.g. CUDA_VISIBLE_DEVICES="").
            if any(var in env for var in _VISIBLE_DEVICE_ENVS):
                return None, "untouched (explicit empty device mask)"
            for var in _SLURM_GPU_ENVS:
                entries = _parse_csv_list(env.get(var))
                if not entries:
                    continue
                if len(entries) == 1:
                    selected = entries[0]
                    source_var = var
                elif 0 <= local_id < len(entries):
                    selected = entries[local_id]
                    source_var = var
                break
            if selected is None:
                gpu_present = bool(has_gpu) if has_gpu is not None else (has_nvidiactl or has_kfd)
                if gpu_present:
                    selected = str(local_id)
                    source_var = local_rank_var or "local_id"

    if selected is None:
        return None, "unchanged (no GPU assignment found)"

    rocm = _is_rocm(env, source_var=source_var, has_kfd=has_kfd, has_nvidiactl=has_nvidiactl)
    if rocm:
        if source_var == "HIP_VISIBLE_DEVICES" and not env.get("ROCR_VISIBLE_DEVICES", "").strip():
            if env.get("HIP_VISIBLE_DEVICES") != selected:
                env["HIP_VISIBLE_DEVICES"] = selected
            exported = f"HIP_VISIBLE_DEVICES={selected}"
        else:
            if env.get("ROCR_VISIBLE_DEVICES") != selected:
                env["ROCR_VISIBLE_DEVICES"] = selected
            env.pop("HIP_VISIBLE_DEVICES", None)
            exported = f"ROCR_VISIBLE_DEVICES={selected}"
    else:
        if env.get("CUDA_VISIBLE_DEVICES") != selected:
            env["CUDA_VISIBLE_DEVICES"] = selected
        exported = f"CUDA_VISIBLE_DEVICES={selected}"
    return selected, f"{exported} (from {source_var})"


def _tune_rank_threads(
    env: MutableMapping[str, str], *, live: bool, is_cpu: bool = False
) -> str:
    """Apply physical-core affinity and OpenMP/BLAS thread hygiene in Slurm/MPI steps."""
    if not any(env.get(v, "").strip() for v in _STEP_ENVS):
        return "skipped (outside Slurm/MPI step)"
    existing = env.get("LORRAX_RANK_THREADS", "").strip()
    if existing:
        return f"unchanged ({existing})"
    caller_omp = env.get("OMP_NUM_THREADS", "").strip()
    if caller_omp:
        msg = (
            f"runtime: OMP_NUM_THREADS={caller_omp} exported by the caller; "
            "mask and threads unchanged"
        )
        env["LORRAX_RANK_THREADS"] = msg
        return msg
    if not live:
        return "skipped (non-live env mapping)"

    try:
        mask = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        msg = "runtime: no affinity mask readable; threads unchanged"
        env["LORRAX_RANK_THREADS"] = msg
        return msg
    if not mask:
        msg = "runtime: empty affinity mask; threads unchanged"
        env["LORRAX_RANK_THREADS"] = msg
        return msg

    total = len(mask)
    keep, topo_ok = deduplicate_smt_siblings(mask)
    if not topo_ok:
        n_cores = total
        how = f"mask of {total} CPUs left alone (no sysfs core topology)"
    elif len(keep) == total:
        n_cores = total
        how = f"{total} CPUs, one per core already"
    else:
        try:
            os.sched_setaffinity(0, keep)
            n_cores = len(keep)
            how = f"mask cut from {total} CPUs to {n_cores}, one per physical core"
        except (AttributeError, OSError):
            n_cores = total
            how = f"mask of {total} CPUs left alone (sched_setaffinity refused)"

    omp = _compute_omp_threads(n_cores)
    env["OMP_NUM_THREADS"] = str(omp)
    if is_cpu:
        # On CPU-only steps, do NOT pin OPENBLAS_NUM_THREADS=1: leave it unset
        # when the caller made no choice so runtime.default_blas_threads() sets
        # it to the rank's physical cores (both env and already-loaded OpenBLAS).
        if not env.get("MKL_NUM_THREADS", "").strip():
            env["MKL_NUM_THREADS"] = str(omp)
        ob_desc = env.get("OPENBLAS_NUM_THREADS", "").strip() or "auto"
        msg = (
            f"runtime: {how}; OMP {env['OMP_NUM_THREADS']}, "
            f"OpenBLAS {ob_desc}, MKL {env['MKL_NUM_THREADS']}"
        )
    else:
        if not env.get("OPENBLAS_NUM_THREADS", "").strip():
            env["OPENBLAS_NUM_THREADS"] = "1"
        if not env.get("MKL_NUM_THREADS", "").strip():
            env["MKL_NUM_THREADS"] = "1"
        msg = (
            f"runtime: {how}; OMP {env['OMP_NUM_THREADS']}, "
            f"OpenBLAS {env['OPENBLAS_NUM_THREADS']}, MKL {env['MKL_NUM_THREADS']}"
        )
    env["LORRAX_RANK_THREADS"] = msg
    return msg


def _slurm_kill_bad_exit_advisory(env: Mapping[str, str]) -> str | None:
    """Return a concise advisory when a multi-rank Slurm step lacks ``--kill-on-bad-exit=1``."""
    has_step = bool(env.get("SLURM_STEP_ID", "").strip() or env.get("SLURM_STEPID", "").strip())
    if not has_step:
        return None
    raw_ntasks = (env.get("SLURM_NTASKS") or env.get("SLURM_STEP_NUM_TASKS") or "").strip()
    try:
        ntasks = int(raw_ntasks) if raw_ntasks else 1
    except ValueError:
        ntasks = 1
    if ntasks <= 1:
        return None
    kill_flag = env.get("SLURM_KILL_BAD_EXIT", "").strip().lower()
    if kill_flag in ("1", "true", "yes", "on"):
        return None
    return (
        f"multi-rank Slurm step ({ntasks} ranks) launched without --kill-on-bad-exit=1 "
        f"(SLURM_KILL_BAD_EXIT={env.get('SLURM_KILL_BAD_EXIT', '<unset>')!r}); "
        "LORRAX KV-store abort propagation (lorrax/abort/v1) and NCCL_ASYNC_ERROR_HANDLING=1 "
        "are active, and passing --kill-on-bad-exit=1 to srun is recommended for immediate "
        "step teardown on native crashes."
    )


def prepare_launch_environment(
    *,
    bind_gpu: bool = True,
    tune_threads: bool = True,
    platform: str = "gpu",
    env: MutableMapping[str, str] | None = None,
    has_gpu: bool | None = None,
    has_kfd: bool | None = None,
    has_nvidiactl: bool | None = None,
) -> dict[str, object]:
    """Configure per-rank launch environment in-process before JAX/MPI/GPU init.

    Idempotent: safe to invoke from both ``cli.main()`` and ``runtime.bootstrap()``.
    When ``env`` is provided, only that mapping is mutated (no stdout/stderr
    reconfiguration, no filesystem symlink creation, and no OS affinity calls).
    """
    live = env is None
    target_env: MutableMapping[str, str] = os.environ if env is None else env

    if live:
        configure_line_buffering()

    plat = str(platform or "gpu").strip().lower()
    first_jax = _first_jax_platform(target_env)
    is_cpu = (plat == "cpu") or (first_jax == "cpu")

    kfd_exists = os.path.exists("/dev/kfd") if has_kfd is None else bool(has_kfd)
    nvidia_exists = os.path.exists("/dev/nvidiactl") if has_nvidiactl is None else bool(has_nvidiactl)
    is_rocm_env = _is_rocm(
        target_env,
        source_var="",
        has_kfd=kfd_exists,
        has_nvidiactl=nvidia_exists,
    )
    is_frontier = target_env.get("LMOD_SYSTEM_NAME", "").strip().lower() == "frontier"
    is_explicit_cuda = (
        "cuda" in target_env.get("JAX_PLATFORMS", "").lower()
        or target_env.get("LORRAX_GPU_VENDOR", "").strip().lower() in _CUDA_VENDOR_TOKENS
        or bool(target_env.get("CUDA_VISIBLE_DEVICES", "").strip())
    )
    skip_cuda_defaults = is_rocm_env or (is_frontier and not is_explicit_cuda)

    # 1. MPICH GPU support: on NVIDIA/CUDA/CPU systems (e.g. Perlmutter where
    # craype-accel-nvidia80 exports 1), force 0 because neither FFI leg links
    # Cray GTL. On ROCm/Frontier GPU, default to 0 when unset while preserving
    # an explicit caller value (gpu_env.sh exports 0 for Frontier steps).
    mpich_action = "unchanged"
    if is_cpu or not skip_cuda_defaults:
        if target_env.get("MPICH_GPU_SUPPORT_ENABLED") != "0":
            target_env["MPICH_GPU_SUPPORT_ENABLED"] = "0"
            mpich_action = "set MPICH_GPU_SUPPORT_ENABLED=0"
        else:
            mpich_action = "already 0"
    elif not target_env.get("MPICH_GPU_SUPPORT_ENABLED", "").strip():
        target_env["MPICH_GPU_SUPPORT_ENABLED"] = "0"
        mpich_action = "set MPICH_GPU_SUPPORT_ENABLED=0"

    # 2. CUDA JIT cache path: keep ~/.nv/ComputeCache off small home quotas.
    cuda_cache_path = target_env.get("CUDA_CACHE_PATH", "").strip() or None
    if not is_cpu and not skip_cuda_defaults and not cuda_cache_path:
        cuda_cache_path = os.path.join(_resolve_cache_root(target_env), "cuda_jit")
        target_env["CUDA_CACHE_PATH"] = cuda_cache_path

    # 3. Node-local HMEM shims (libcudart.so on CUDA, libhsa-runtime64.so on
    # ROCm) for multi-node libfabric, plus per-node Tensile staging & guard.
    cudart_shim_applied = False
    rocr_shim_applied = False
    tensile_stage_applied = False
    if live:
        shim_spec = target_env.get("LORRAX_CUDART_SHIM", "").strip()
        if shim_spec:
            cudart_shim_applied = ensure_cudart_shim(shim_spec)
        rocr_spec = target_env.get("LORRAX_ROCR_SHIM", "").strip()
        if rocr_spec:
            rocr_shim_applied = ensure_rocr_shim(rocr_spec)
        tensile_spec = target_env.get("LORRAX_TENSILE_STAGE", "").strip()
        auto_tensile = False
        if not tensile_spec and is_rocm_env and not is_cpu and not _nvme_disabled(target_env):
            nvme_root = _writable_nvme_dir(target_env)
            if nvme_root:
                tensile_src = _discover_tensile_src(target_env)
                if tensile_src:
                    import hashlib
                    arch_tag = _active_tensile_arch(target_env)
                    tid = hashlib.md5(f"{tensile_src}\0{arch_tag}".encode("utf-8")).hexdigest()[:12]
                    dst_auto = os.path.join(nvme_root, "lorrax", "tensile", tid)
                    tensile_spec = f"{dst_auto}={tensile_src}"
                    target_env["LORRAX_TENSILE_STAGE"] = tensile_spec
                    auto_tensile = True
        if tensile_spec:
            tensile_stage_applied = ensure_tensile_stage(tensile_spec, env=target_env)
            if tensile_stage_applied and (
                auto_tensile or not target_env.get("ROCBLAS_TENSILE_LIBPATH", "").strip()
            ):
                dst_staged = tensile_spec.split("=", 1)[0].strip()
                if dst_staged and os.path.isfile(os.path.join(dst_staged, ".ready")):
                    target_env["ROCBLAS_TENSILE_LIBPATH"] = dst_staged
        tensile_path = target_env.get("ROCBLAS_TENSILE_LIBPATH", "").strip()
        if tensile_path:
            if _nvme_disabled(target_env) and "/lorrax/tensile/" in tensile_path:
                target_env.pop("ROCBLAS_TENSILE_LIBPATH", None)
            else:
                _tensile_ok = os.path.isdir(tensile_path)
                if _tensile_ok:
                    try:
                        _tensile_ok = any(os.scandir(tensile_path))
                    except OSError:
                        _tensile_ok = False
                    if _tensile_ok and "/lorrax/tensile/" in tensile_path:
                        _tensile_ok = os.path.isfile(os.path.join(tensile_path, ".ready"))
                if not _tensile_ok:
                    target_env.pop("ROCBLAS_TENSILE_LIBPATH", None)

    # 4. Per-rank 1-GPU binding inside multi-rank/Slurm/MPI steps.
    gpu_device: str | None = None
    if bind_gpu and not is_cpu:
        gpu_device, gpu_action = _bind_rank_gpu(
            target_env,
            has_gpu=has_gpu,
            has_kfd=kfd_exists,
            has_nvidiactl=nvidia_exists,
        )
    else:
        gpu_action = "skipped (cpu or bind_gpu=False)"

    # 5. Per-rank physical-core affinity + OpenMP/BLAS thread hygiene.
    if tune_threads:
        thread_action = _tune_rank_threads(target_env, live=live, is_cpu=is_cpu)
    else:
        thread_action = "skipped (tune_threads=False)"

    # 6. Async NCCL/RCCL error handling so peer death aborts device collectives
    # instead of spinning until walltime; caller override always wins.
    if is_cpu:
        nccl_async_action = "skipped (cpu)"
    elif not target_env.get("NCCL_ASYNC_ERROR_HANDLING", "").strip():
        target_env["NCCL_ASYNC_ERROR_HANDLING"] = "1"
        nccl_async_action = "set NCCL_ASYNC_ERROR_HANDLING=1"
    else:
        nccl_async_action = f"already {target_env['NCCL_ASYNC_ERROR_HANDLING'].strip()}"

    slurm_kill_warning = _slurm_kill_bad_exit_advisory(target_env)

    return {
        "platform": "cpu" if is_cpu else ("rocm" if is_rocm_env else "cuda"),
        "mpich_gpu_support": target_env.get("MPICH_GPU_SUPPORT_ENABLED"),
        "mpich_action": mpich_action,
        "cuda_cache_path": cuda_cache_path,
        "cudart_shim_applied": cudart_shim_applied,
        "rocr_shim_applied": rocr_shim_applied,
        "tensile_stage_applied": tensile_stage_applied,
        "gpu_device": gpu_device,
        "gpu_action": gpu_action,
        "rank_threads": target_env.get("LORRAX_RANK_THREADS"),
        "thread_action": thread_action,
        "nccl_async_error_handling": target_env.get("NCCL_ASYNC_ERROR_HANDLING"),
        "nccl_async_action": nccl_async_action,
        "slurm_kill_bad_exit": target_env.get("SLURM_KILL_BAD_EXIT"),
        "slurm_kill_bad_exit_warning": slurm_kill_warning,
    }
