"""The source tree's face of ``lxkit.memory``: the run budget from this card's readers.

``lxkit.memory`` is the one memory model (price, room, admission, receipts); it
cannot import ``runtime``, so the card total and the bytes outside the allocator
are read here (``runtime.xla_memory``) and handed to :func:`lxkit.memory.resolve`.
Every memory-driven route goes through :func:`lxkit.memory.admit`.  The host
helpers (``MemAvailable`` shares, host holds) stay here.
"""

import os
import re


def minimum_process_budget_gb(local_gb: float) -> float:
    """Agree the smallest device budget before choosing collective shapes.

    An allocation may contain different GPU memory capacities; even a fixed
    allocator limit is then rank-local. Every process must enter this call.
    """
    import numpy as np
    from common.collectives import all_gather_processes

    budgets = np.asarray(all_gather_processes(np.asarray(local_gb, dtype=np.float64)))
    if budgets.size == 0 or not np.all(np.isfinite(budgets) & (budgets >= 0)):
        raise ValueError("process memory budgets must be finite and nonnegative")
    return float(np.min(budgets))


# ============================================================================
# The run's device budget (lxkit.memory.resolve on this card's readers)
# ============================================================================

def resolve_device_budget_gb(deck_gb: float = 0.0, linalg: str = "auto") -> float:
    """THE run budget in decimal GB per device, recorded once in ``lxkit.memory``
    (:func:`lxkit.memory.resolve`): the card total and the bytes outside the allocator now
    from this process's leg readers; CPU: ``MemTotal`` over the processes on the node.
    CPU room also follows live cgroup-aware available RAM beside non-JAX
    consumers. Every process must enter."""
    import jax
    from lxkit import memory
    available = None
    outside_reader = None
    if jax.default_backend() == "cpu":
        processes = _processes_on_this_node()
        total, outside = (_meminfo_gb("MemTotal") or 0.0) * 1e9 / processes, 0
        devices = max(1, jax.local_device_count())
        available = lambda: (_meminfo_gb("MemAvailable") or 0.0) * 1e9 / (processes * devices)
    else:
        from runtime.xla_memory import device_total_bytes, outside_pool_bytes
        ordinal = int(getattr(jax.local_devices()[0], "local_hardware_id", 0) or 0)
        total, outside = device_total_bytes(ordinal), outside_pool_bytes(ordinal)
        outside_reader = lambda o=ordinal: outside_pool_bytes(o)
    return memory.resolve(float(deck_gb or 0.0) * 1e9, str(linalg), total=total,
                          outside=outside, available=available,
                          outside_reader=outside_reader,
                          agree=minimum_process_budget_gb) / 1e9


def device_budget_bytes() -> float:
    """THE per-device budget in bytes every planner prices against; a driver without a
    ``memory_per_device_gb`` key resolves it on its first call, which every process enters."""
    from lxkit import memory
    if "budget" not in memory.run():
        resolve_device_budget_gb()
    return memory.run()["budget"]


def shared_device_room(stage: str):
    """A planner's room beside what is allocated now (:func:`lxkit.memory.room`), or
    ``distrib_la.RoomExhausted`` naming ``stage`` when the allocator already fills the budget
    (its eigh stacks then take the whole mesh with a warning).  Every process must enter."""
    from distrib_la import room_or_exhausted
    from lxkit import memory
    budget, room = int(device_budget_bytes()), memory.room()
    return room_or_exhausted(room, stage=stage, priced_bytes=budget - room, available_bytes=budget)


_HOST_HOLDS: dict[str, float] = {}


def record_host_hold(name: str, nbytes: float) -> None:
    """Name host memory a stage keeps across stages, bytes per process.

    The stage-memory table lists every hold beside the host run peak, so a
    resident host copy is not read as a stage's own rise.
    """
    _HOST_HOLDS[str(name)] = float(nbytes)


def host_holds() -> dict[str, float]:
    """Every host hold recorded this run (:func:`record_host_hold`)."""
    return dict(_HOST_HOLDS)


def _parse_slurm_mem_bytes(raw: str | None) -> int | None:
    """Parse a SLURM memory env value (default MiB, optional K/M/G/T suffix) to bytes."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    mult = 1024 * 1024  # SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU default unit is MiB
    suffix = s[-1].upper()
    if suffix in ("K", "M", "G", "T"):
        mult = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[suffix]
        s = s[:-1].strip()
    try:
        val = int(s)
    except ValueError:
        return None
    return (val * mult) if val > 0 else None


def _parse_slurm_int(raw: str | None) -> int | None:
    """Parse leading positive integer from SLURM count strings like ``'4'`` or ``'4(x2)'``."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    head = s.split("(", 1)[0].split(",", 1)[0].strip()
    try:
        val = int(head)
    except ValueError:
        return None
    return val if val > 0 else None


_SLURM_TPN_ITEM_RE = re.compile(r"^\s*(\d+)(?:\s*\(\s*x\s*(\d+)\s*\))?\s*$")


def _parse_slurm_nonneg_int(raw: str | None) -> int | None:
    """Parse a non-negative integer (e.g. ``SLURM_NODEID``)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = int(s)
    except ValueError:
        return None
    return val if val >= 0 else None


def parse_slurm_tasks_per_node(
    raw: str | None, *, node_id: int | None = None,
) -> int | None:
    """Parse Slurm ``SLURM_TASKS_PER_NODE`` specs (e.g. ``'8'``, ``'8(x2)'``, ``'4,4'``, ``'8(x4),4'``).

    When ``node_id`` is provided and within range, returns that node's task count;
    otherwise returns the maximum per-node task count across the allocation.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    runs: list[tuple[int, int]] = []
    for part in text.split(","):
        m = _SLURM_TPN_ITEM_RE.match(part)
        if not m:
            return None
        count = int(m.group(1))
        mult = int(m.group(2)) if m.group(2) is not None else 1
        if count <= 0 or mult <= 0:
            return None
        runs.append((count, mult))
    if not runs:
        return None
    if node_id is not None and int(node_id) >= 0:
        idx = int(node_id)
        cursor = 0
        for count, mult in runs:
            if cursor <= idx < cursor + mult:
                return count
            cursor += mult
    return max(count for count, _ in runs)


def slurm_mem_limit_bytes() -> int | None:
    """Per-node memory limit from SLURM env (``SLURM_MEM_PER_NODE`` / ``SLURM_MEM_PER_CPU``)."""
    per_node = _parse_slurm_mem_bytes(os.environ.get("SLURM_MEM_PER_NODE"))
    if per_node is not None:
        return per_node
    per_cpu = _parse_slurm_mem_bytes(os.environ.get("SLURM_MEM_PER_CPU"))
    if per_cpu is not None:
        cpus = _parse_slurm_int(os.environ.get("SLURM_CPUS_ON_NODE"))
        if cpus is None:
            cpt = _parse_slurm_int(os.environ.get("SLURM_CPUS_PER_TASK"))
            tpn = _parse_slurm_int(os.environ.get("SLURM_NTASKS_PER_NODE"))
            if tpn is None:
                tpn = parse_slurm_tasks_per_node(
                    os.environ.get("SLURM_TASKS_PER_NODE"),
                    node_id=_parse_slurm_nonneg_int(os.environ.get("SLURM_NODEID")),
                )
            if cpt is not None and tpn is not None:
                cpus = cpt * tpn
        if cpus is not None and cpus > 0:
            return per_cpu * cpus
    return None


def _meminfo_gb(field: str, *, proc: str = '/proc',
                cgroup_root: str = '/sys/fs/cgroup') -> float | None:
    """``MemTotal`` or ``MemAvailable`` in GB (1e9 B), capped by this process's
    memory cgroups and SLURM memory limits, or None if ``/proc/meminfo`` is unreadable.

    A batch job's cgroup or SLURM allocation can hold far less than the node, and its
    OOM killer acts on that limit.  ``MemTotal`` is capped by every enclosing cgroup's
    limit and ``SLURM_MEM_PER_NODE`` / ``SLURM_MEM_PER_CPU``; ``MemAvailable`` by its
    limit minus usage, page cache it can reclaim (``inactive_file``) not counted as
    usage: cgroup v2 ``memory.max``/``memory.current``, v1
    ``memory.limit_in_bytes``/``memory.usage_in_bytes``.
    """
    value = None
    try:
        with open(os.path.join(proc, 'meminfo')) as f:
            for line in f:
                if line.startswith(field + ':'):
                    value = int(line.split()[1]) * 1024
                    break
        with open(os.path.join(proc, 'self', 'cgroup')) as f:
            groups = [line.rstrip('\n').split(':', 2) for line in f]
    except (OSError, ValueError, IndexError):
        groups = []
    if value is None:
        return None
    cap = float(value)
    slurm_cap = slurm_mem_limit_bytes()
    if slurm_cap is not None and slurm_cap > 0:
        cap = min(cap, float(slurm_cap))
    for row in groups:
        if len(row) != 3:
            continue
        if row[1] == '':
            base, names, stat = cgroup_root, ('memory.max', 'memory.current'), 'inactive_file'
        elif 'memory' in row[1].split(','):
            base, stat = os.path.join(cgroup_root, 'memory'), 'total_inactive_file'
            names = ('memory.limit_in_bytes', 'memory.usage_in_bytes')
        else:
            continue
        parts = [p for p in row[2].split('/') if p]
        for depth in range(len(parts) + 1):
            here = os.path.join(base, *parts[:depth])
            try:
                with open(os.path.join(here, names[0])) as f:
                    limit = f.read().strip()
                with open(os.path.join(here, names[1])) as f:
                    used = int(f.read())
            except (OSError, ValueError):
                continue
            if limit == 'max':
                continue
            if field == 'MemTotal':
                cap = min(cap, int(limit))
                continue
            try:
                with open(os.path.join(here, 'memory.stat')) as f:
                    used -= next((int(line.split()[1]) for line in f
                                  if line.split()[0] == stat), 0)
            except (OSError, ValueError, IndexError):
                pass
            cap = min(cap, max(0, int(limit) - used))
    return cap / 1e9


def get_host_memory_total_gb() -> float | None:
    """This node's effective ``MemTotal`` in GB (1e9 B), capped by cgroup and SLURM limits."""
    return _meminfo_gb('MemTotal')


def get_host_memory_available_gb() -> float | None:
    """This node's ``MemAvailable`` in GB (1e9 B), or None if unreadable.

    Whole-node, not per process: a caller whose processes share the node
    divides it among them.
    """
    return _meminfo_gb('MemAvailable')


def get_host_memory_available_bytes() -> int | None:
    """This node's rank-local ``MemAvailable`` in bytes (zero collectives; node-local tmpfs guards)."""
    avail_gb = get_host_memory_available_gb()
    if avail_gb is None:
        return None
    avail_bytes = int(float(avail_gb) * 1e9)
    return avail_bytes if avail_bytes > 0 else None


def statvfs_free_bytes(directory) -> int | None:
    """Available non-root bytes (``f_bavail * f_frsize``) on ``directory``'s filesystem."""
    probe = os.path.abspath(os.fspath(directory))
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        st = os.statvfs(probe)
        return int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return None


def node_local_nvme_dir(
    *,
    environ=None,
    bb_root: str = "/mnt/bb",
    fstype_fn=None,
) -> str | None:
    """Return a verified writable node-local NVMe scratch directory, or ``None``.

    Checks ``$BBPATH``, ``/mnt/bb/$USER`` (Frontier node-local NVMe), and
    ``$SLURM_TMPDIR`` in priority order, rejecting RAM-backed ``tmpfs``/``ramfs``
    and shared network filesystems (Lustre/GPFS/NFS/DVS). Returns ``None`` when
    ``LORRAX_DISABLE_NVME`` is truthy.
    """
    env = os.environ if environ is None else environ
    if str(env.get("LORRAX_DISABLE_NVME", "") or "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path

    fs_probe = fstype_of_path if fstype_fn is None else fstype_fn
    candidates: list[str] = []
    bbpath = str(env.get("BBPATH", "") or "").strip()
    if bbpath:
        candidates.append(bbpath)
    user = str(env.get("USER") or env.get("LOGNAME") or "").strip()
    if not user and environ is None:
        try:
            import pwd
            user = pwd.getpwuid(os.getuid()).pw_name
        except (ImportError, KeyError, OSError, AttributeError):
            user = ""
    if user and bb_root:
        mnt_bb = os.path.join(bb_root, user)
        if mnt_bb not in candidates:
            candidates.append(mnt_bb)
    slurm_tmp = str(env.get("SLURM_TMPDIR", "") or "").strip()
    if slurm_tmp and slurm_tmp not in candidates:
        candidates.append(slurm_tmp)

    for raw in candidates:
        if raw and os.path.isdir(raw) and os.access(raw, os.W_OK | os.X_OK):
            fs = str(fs_probe(raw) or "").strip().lower()
            if fs and fs not in ("tmpfs", "ramfs") and fs not in _SHARED_FS_TYPES:
                return os.path.abspath(raw)
    return None


def local_ranks_per_node() -> int | None:
    """Best-effort local rank count sharing this node (purely local, zero collectives)."""
    val = _parse_slurm_int(os.environ.get("SLURM_NTASKS_PER_NODE"))
    if val is not None:
        return val
    val = parse_slurm_tasks_per_node(
        os.environ.get("SLURM_TASKS_PER_NODE"),
        node_id=_parse_slurm_nonneg_int(os.environ.get("SLURM_NODEID")),
    )
    if val is not None:
        return val
    for key in (
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MV2_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
        "MPI_LOCALNRANKS",
        "PALS_LOCAL_SIZE",
    ):
        val = _parse_slurm_int(os.environ.get(key))
        if val is not None:
            return val
    try:
        import jax
        if int(jax.process_count()) == 1:
            n_loc = int(jax.local_device_count())
            return n_loc if n_loc > 0 else 1
    except Exception:  # noqa: BLE001
        pass
    return None


def rank_local_host_avail_bytes(*, fallback_ranks: int = 1) -> float | None:
    """Per-rank share of this node's ``MemAvailable`` in bytes (strictly local, zero collectives).

    Intended ONLY for rank-local non-collective POSIX read-ahead / prefetch buffer
    sizing (e.g. ``ZDiskSpill`` coalescing) where each rank sizes its own private
    host I/O buffer independently and never alters collective shapes or control flow.
    """
    node_avail = get_host_memory_available_bytes()
    if node_avail is None or node_avail <= 0:
        return None
    rpn = local_ranks_per_node()
    ranks = max(1, int(rpn) if (rpn is not None and int(rpn) > 0) else int(fallback_ranks))
    return float(node_avail) / float(ranks)


def detect_host_ram_budget(
    ranks_per_node: int | None = None,
    *,
    fraction: float = 0.8,
) -> tuple[float | None, float | None, int | None]:
    """Detect ``(per_rank_budget_bytes, node_total_bytes, ranks_per_node)`` locally.

    Respects ``SLURM_MEM_PER_NODE`` / ``SLURM_MEM_PER_CPU``, cgroup v1/v2 limits,
    and ``/proc/meminfo``.  Purely local (zero collectives, safe before Stage 1).
    """
    total_gb = get_host_memory_total_gb()
    if total_gb is None or total_gb <= 0.0:
        return None, None, ranks_per_node
    node_bytes = float(total_gb) * 1e9
    rpn = int(ranks_per_node) if (ranks_per_node is not None and int(ranks_per_node) > 0) else local_ranks_per_node()
    if rpn is None or rpn <= 0:
        return None, node_bytes, None
    return float(fraction) * node_bytes / float(rpn), node_bytes, int(rpn)


_NODE_PROCESS_COUNT_CACHE: dict[tuple[int, int, str], int] = {}


def _processes_on_this_node() -> int:
    """How many processes of the run share this node (one small gather on first
    call per ``(process_index, process_count, hostname)``; every process must enter)."""
    import hashlib
    import socket
    import jax
    import numpy as np
    from common.collectives import all_gather_processes

    hostname = socket.gethostname()
    key = (int(jax.process_index()), int(jax.process_count()), hostname)
    cached = _NODE_PROCESS_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    host = int.from_bytes(
        hashlib.blake2b(hostname.encode("utf-8"), digest_size=8).digest(),
        "little",
        signed=True,
    )
    hosts = np.asarray(all_gather_processes(np.asarray(host, dtype=np.int64)))
    count = max(1, int(np.sum(hosts == host)))
    _NODE_PROCESS_COUNT_CACHE[key] = count
    return count


def host_bytes_per_process(fraction: float = 0.9) -> float:
    """``fraction`` of the node's live ``MemAvailable`` over the processes
    sharing the node, in bytes, agreed (minimum) across processes. Every
    process must enter this call.  For residence choices (host or file), not
    for sizes.
    """
    avail_gb = get_host_memory_available_gb()
    per_node = _processes_on_this_node()
    local_gb = float('inf') if avail_gb is None else float(fraction) * avail_gb / per_node
    return minimum_process_budget_gb(min(local_gb, 1e12)) * 1e9


def format_host_mem_line(label: str) -> str:
    """Format a diagnostic rank-local host memory line (process VmRSS + node MemAvailable, decimal GB)."""
    rss_gb = -1.0
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_gb = float(line.split()[1]) * 1024.0 / 1e9
                    break
    except OSError:
        rss_gb = -1.0
    avail = get_host_memory_available_gb()
    return (
        f"  [host mem] {label}: RSS {rss_gb:.1f} GB, node MemAvailable "
        f"{'?' if avail is None else f'{avail:.1f}'} GB"
    )


__all__ = ["detect_host_ram_budget", "device_budget_bytes",
           "format_host_mem_line",
           "get_host_memory_available_gb", "get_host_memory_total_gb",
           "host_bytes_per_process", "local_ranks_per_node",
           "minimum_process_budget_gb", "node_local_nvme_dir",
           "parse_slurm_tasks_per_node", "rank_local_host_avail_bytes",
           "resolve_device_budget_gb",
           "shared_device_room", "slurm_mem_limit_bytes"]
