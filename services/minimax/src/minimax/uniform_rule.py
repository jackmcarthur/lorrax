"""The Sigma box rule's record, its boundary certificate and its noise measure.

A rule for ``1/d`` on a denominator box ``[re_lo, re_hi] x [im_lo, im_hi]``
(``im_lo = eta > 0``) is a :class:`UniformRule`: times and weights in the
executor convention ``1/d ~= sum_k w_k exp(i t_k d)``, the box and ``eps``
it answers, and the certificate it passed.  The builder is
:func:`minimax.analytic_box.analytic_box_rule`; this module holds what the
builder and the planner share:

- :class:`_BoundaryCloud`, the acceptance certificate: the error and the
  executor's noise mass are analytic/subharmonic on the closed box, so their
  maxima lie on its boundary, sampled at the rule's own horizon and refined
  by a bracketed golden-section search;
- :func:`rule_sup_error` and :func:`rule_roundoff_amplification`, the same
  two numbers on a caller's cloud (the planner's noise gate);
- the 16-thread BLAS pin every build runs under, and the row-block pool
  (:func:`_map_rows`) the sampled term matrices are evaluated on.

Nothing here is stored across processes: every rule is built cold, in about
1 s for the widest crossing window of the gate decks (1148 nodes; owner,
2026-09-28; RULEFAST).

Currencies: the RELATIVE error ``|d| |Q - 1/d|`` on a sign-definite box, the
peak-relative ``eta |Q - 1/d|`` on a crossing box
(``docs/theory/sigma-quadrature-problem.md`` section 6).  Boxes with
``Im d < 0`` are the caller's: it conjugates (``times -> -conj(times)``,
``weights -> conj(weights)``).
"""
from __future__ import annotations

import atexit
import concurrent.futures
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import threading

import numpy as np

__all__ = [
    "UniformRule", "boundary_samples", "physical_blas_threads",
    "rule_roundoff_amplification", "rule_sup_error",
]


# ----------------------------------------------------------------- BLAS threads
#: The thread count every rule build runs its BLAS at, whatever the launch
#: environment: 16, or the logical CPUs of the affinity mask when it has fewer
#: (:func:`_blas_threads`). OpenBLAS sums in a thread-count dependent order, so
#: the weight solve's round-off, and with it a marginal certificate, would
#: otherwise follow the environment. The pin covers numpy's and scipy's
#: OpenBLAS (scipy.linalg is imported before the one scan), so a rule's bytes
#: are a function of (box, eps) on one machine class (OpenBLAS build and CPU)
#: for every mask of 16 or more CPUs; a smaller mask builds at its own count
#: (16 threads on 5 CPUs took over 600 s against 13 s; NOCACHE review).
#: 16 is the physical core count of a Perlmutter GPU rank
#: (``runtime.default_blas_threads``), whose mask has 32. Ranks agree because
#: a rule reaches other ranks only through the planners' all-gathers, so a
#: smaller mask changes a rule's round-off, never agreement between ranks;
#: any new caller of ``analytic_box_rule`` or ``response_group_rules`` must
#: gather too.
_BLAS_THREADS = 16
_BLAS_CONTROLS = None
_BLAS_CONTROLS_SCIPY = False
#: Complex entries per row block of a sampled term matrix (1 MiB): a worker's
#: temporaries stay in its core's cache.
_ROW_BLOCK_ENTRIES = 1 << 16
_ROW_POOL = None


def _parse_tasks_per_node(raw: str | None, node_id: int | None = None) -> int | None:
    """Parse Slurm ``SLURM_TASKS_PER_NODE`` (e.g. ``'8(x2)'``, ``'4,4'``, ``'8'``)."""
    if not raw:
        return None
    counts: list[int] = []
    for part in str(raw).split(","):
        tok = part.strip()
        if not tok:
            continue
        rep = 1
        if "(" in tok:
            head, _, tail = tok.partition("(")
            tok = head.strip()
            tail = tail.rstrip(")").strip()
            if tail.startswith(("x", "X")) and tail[1:].isdigit():
                rep = max(1, int(tail[1:]))
        if tok.isdigit() and int(tok) > 0:
            counts.extend([int(tok)] * min(rep, 4096))
    if not counts:
        return None
    if node_id is not None and 0 <= node_id < len(counts):
        return counts[node_id]
    return counts[0]


def _local_ranks_on_node() -> int:
    """Best-effort local rank count sharing this node (pure stdlib, zero collectives)."""
    import os
    raw_nid = (os.environ.get("SLURM_NODEID") or "").strip()
    node_id = int(raw_nid) if raw_nid.isdigit() else None
    val = _parse_tasks_per_node(os.environ.get("SLURM_TASKS_PER_NODE"), node_id=node_id)
    if val is not None and val > 0:
        return val
    for key in (
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MV2_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
        "MPI_LOCALNRANKS",
        "PALS_LOCAL_SIZE",
        "SLURM_GPUS_ON_NODE",
    ):
        raw = (os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    return 1


def _parse_cpulist(raw: str) -> set[int]:
    """Parse a Linux kernel cpulist (e.g. ``'0,64'`` or ``'0-3,8-11'``) into CPU indices."""
    cpus: set[int] = set()
    for part in str(raw).strip().split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, _, hi_s = tok.partition("-")
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                if lo <= hi:
                    cpus.update(range(lo, hi + 1))
        elif tok.isdigit():
            cpus.add(int(tok))
    return cpus


def _physical_cores_in_affinity(sys_cpu_root: str = "/sys/devices/system/cpu") -> tuple[int, int]:
    """Return ``(physical_cores, logical_cpus)`` visible in ``os.sched_getaffinity(0)``.

    Prefers Linux sysfs ``thread_siblings_list`` / ``core_cpus_list`` (globally unique per
    physical core across sockets, multi-die CCDs, and VMs, matching ``runtime/__init__.py``),
    falling back to ``(physical_package_id, die_id, core_id)`` while rejecting ``-1`` VM
    sentinels, and finally to logical CPU count when sysfs is unavailable.
    """
    import os
    try:
        aff = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpu = max(1, int(os.cpu_count() or 1))
        return n_cpu, n_cpu
    n_log = max(1, len(aff))
    aff_set = set(aff)

    # Primary: thread_siblings_list (or core_cpus_list) — globally unique per physical core.
    sib_cores: set[int] = set()
    sib_ok = True
    for cpu in aff:
        topo = os.path.join(sys_cpu_root, f"cpu{cpu}", "topology")
        raw_sibs = None
        for fname in ("thread_siblings_list", "core_cpus_list"):
            try:
                with open(os.path.join(topo, fname), encoding="ascii") as fh:
                    raw_sibs = fh.read().strip()
                break
            except OSError:
                continue
        if not raw_sibs:
            sib_ok = False
            break
        sibs = _parse_cpulist(raw_sibs)
        if not sibs:
            sib_ok = False
            break
        in_aff = sibs & aff_set
        sib_cores.add(min(in_aff) if in_aff else min(sibs))
    if sib_ok and sib_cores:
        return max(1, len(sib_cores)), n_log

    # Fallback: (physical_package_id, die_id, core_id) with -1 VM sentinel guard.
    cores: set[tuple[str, str, str]] = set()
    for cpu in aff:
        topo = os.path.join(sys_cpu_root, f"cpu{cpu}", "topology")
        try:
            with open(os.path.join(topo, "physical_package_id"), encoding="ascii") as fh:
                pkg = fh.read().strip()
            with open(os.path.join(topo, "core_id"), encoding="ascii") as fh:
                cid = fh.read().strip()
        except OSError:
            return n_log, n_log
        if not pkg or not cid or pkg == "-1" or cid == "-1":
            return n_log, n_log
        try:
            with open(os.path.join(topo, "die_id"), encoding="ascii") as fh:
                die = fh.read().strip()
        except OSError:
            die = ""
        cores.add((pkg, die, cid))
    return max(1, len(cores)), n_log


def physical_blas_threads(*, cap: int = _BLAS_THREADS,
                          sys_cpu_root: str = "/sys/devices/system/cpu") -> int:
    """``min(cap, physical cores available to this rank)``: never oversubscribe
    physical cores with SMT siblings or unbound node masks."""
    import os
    phys, log_aff = _physical_cores_in_affinity(sys_cpu_root=sys_cpu_root)
    local_ranks = _local_ranks_on_node()
    if local_ranks > 1:
        node_log = max(log_aff, int(os.cpu_count() or 1))
        if log_aff * local_ranks > node_log:
            phys = max(1, phys // local_ranks)
    return max(1, min(int(cap), phys))


def _blas_threads(*, sys_cpu_root: str = "/sys/devices/system/cpu") -> int:
    """``min(_BLAS_THREADS, physical cores available to this rank)``."""
    return physical_blas_threads(cap=_BLAS_THREADS, sys_cpu_root=sys_cpu_root)


def _openblas_controls():
    """``(get, set)`` for each OpenBLAS/MKL library mapped in this process; empty if none.

    numpy's and scipy's wheels each bundle one (``scipy_openblas64_`` and
    ``scipy_openblas``), and conda/system builds may link Intel MKL.  They are
    found by path in ``/proc/self/maps`` without cold-importing ``scipy.linalg``;
    if ``scipy.linalg`` is later imported by a SciPy consumer, a single rescan
    picks up its copy too.
    """
    global _BLAS_CONTROLS, _BLAS_CONTROLS_SCIPY
    import sys
    scipy_loaded = "scipy.linalg" in sys.modules
    if _BLAS_CONTROLS is None or (scipy_loaded and not _BLAS_CONTROLS_SCIPY):
        import ctypes
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
                paths_set: set[str] = set()
                for line in maps:
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    path = parts[5].strip()
                    if path.endswith("(deleted)"):
                        continue
                    base = path.rsplit("/", 1)[-1].lower()
                    if "openblas" in base or "libmkl_rt" in base or "libmkl_core" in base:
                        paths_set.add(path)
                paths = sorted(paths_set)
        except OSError:
            paths = []
        controls = []
        for path in paths:
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            base = path.rsplit("/", 1)[-1].lower()
            found = False
            if "openblas" in base:
                for suffix in ("64_", ""):
                    get = getattr(lib, f"scipy_openblas_get_num_threads{suffix}", None)
                    put = getattr(lib, f"scipy_openblas_set_num_threads{suffix}", None)
                    if get is None or put is None:
                        get = getattr(lib, f"openblas_get_num_threads{suffix}", None)
                        put = getattr(lib, f"openblas_set_num_threads{suffix}", None)
                    if get is not None and put is not None:
                        get.restype, put.argtypes, put.restype = ctypes.c_int, [ctypes.c_int], None
                        controls.append((get, put))
                        found = True
                        break
            if not found and "mkl" in base:
                for get_name, put_name in (
                    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
                    ("mkl_get_max_threads", "mkl_set_num_threads"),
                ):
                    get = getattr(lib, get_name, None)
                    put = getattr(lib, put_name, None)
                    if get is not None and put is not None:
                        get.restype, put.argtypes, put.restype = ctypes.c_int, [ctypes.c_int], None
                        controls.append((get, put))
                        break
        _BLAS_CONTROLS = tuple(controls)
        _BLAS_CONTROLS_SCIPY = scipy_loaded
    return _BLAS_CONTROLS


@contextmanager
def _pinned_blas_threads(threads: int | None = None):
    """Run the enclosed block at ``threads`` (default :func:`_blas_threads`), then restore."""
    controls = _openblas_controls()
    target = _blas_threads() if threads is None else max(1, int(threads))
    saved = [get() for get, _put in controls]
    changed = []
    for (_get, put), count in zip(controls, saved):
        if count != target:
            put(target)
            changed.append((put, count))
    try:
        yield
    finally:
        for put, count in changed:
            put(count)


# ----------------------------------------------------------------- row blocks
_ROW_POOL_LOCK = threading.Lock()


def _shutdown_row_pool() -> None:
    """Shut down the process-wide minimax row-block thread pool on interpreter exit."""
    global _ROW_POOL
    with _ROW_POOL_LOCK:
        pool = _ROW_POOL
        _ROW_POOL = None
    if pool is not None:
        pool.shutdown(wait=True)


atexit.register(_shutdown_row_pool)


def _row_pool():
    """One thread pool per process, as wide as the BLAS pin (or the cores)."""
    global _ROW_POOL
    with _ROW_POOL_LOCK:
        if _ROW_POOL is None:
            _ROW_POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=_blas_threads(),
                thread_name_prefix="minimax-rows",
            )
        return _ROW_POOL


def _map_rows(block, rows, cols):
    """``[block(lo, hi) ...]`` over row blocks of a ``rows x cols`` term matrix,
    in block order, evaluated concurrently.

    A sampled term matrix ``exp(i d_j t_k)`` of the widest crossing window is
    5e4 x 1.1e3 complex entries, and numpy's elementwise work on it runs on
    one core: 3/4 of a cold build before this (Na 8^3 [-15, 19] eV, 1148
    nodes, 5.4 s). ``block`` does only row-wise work (elementwise maps and
    reductions along a row), which numpy computes per row whatever the block
    height, so the result does not depend on the block size or the thread
    count, bit for bit (``test_analytic_box.py``). No BLAS inside a block:
    the pinned BLAS pool is not shared across threads.
    """
    step = max(1, _ROW_BLOCK_ENTRIES // max(1, int(cols)))
    bounds = [(lo, min(int(rows), lo + step)) for lo in range(0, int(rows), step)]
    if len(bounds) <= 1:
        return [block(0, int(rows))]
    pool = _row_pool()
    futs = [pool.submit(block, lo, hi) for lo, hi in bounds]
    try:
        return [f.result() for f in futs]
    except BaseException:
        concurrent.futures.wait(futs)
        raise


# ----------------------------------------------------------------- boundary cloud
def _live_spacing(d, theta, S, eps, p, p_target):
    """Spacing that resolves every live family member at ``d``.

    ``exp(i t d)`` with ``t = s exp(-i theta)``, ``s <= S``, has modulus
    ``exp(-s lam(d))``, ``lam = cos(theta) Im d - sin(theta) Re d``, and is
    alive (above ``eps/10``) for ``s <= min(S, ln(10/eps)/lam)``.  Its local
    frequency along any direction is at most that horizon, so ``p`` points per
    half wave need ``pi / (p horizon)``; ``1/d`` varies on ``|d|``, hence the
    cap ``|d| / p_target``.  On real time the horizon is ``S`` along the whole
    bottom edge, so the spacing is uniform in ``Re d``; on a rotated ray it
    grows with ``|Re d|`` and the edge is sampled geometrically."""
    lam = np.cos(theta) * d.imag - np.sin(theta) * d.real
    horizon = np.minimum(S, np.log(10.0 / eps) / np.maximum(lam, 1e-300))
    return np.minimum(np.pi / (p * horizon), np.abs(d) / p_target)


@lru_cache(maxsize=64)
def _aux_edge_grid(lo: float, hi: float) -> np.ndarray:
    """Cached auxiliary integration grid on ``[lo, hi]`` shared across rungs."""
    offs = np.geomspace(1e-7 * (hi - lo), hi - lo, 1200)
    aux = [np.linspace(lo, hi, 4001), lo + offs, hi - offs]
    if lo > 0.0:
        aux.append(np.geomspace(lo, hi, 4001))
    if lo < 0.0 < hi:
        aux += [offs[offs < hi], -offs[offs < -lo]]
    u = np.unique(np.clip(np.concatenate(aux), lo, hi))
    u.setflags(write=False)
    return u


def _edge_points(lo, hi, point, theta, S, eps, p, p_target):
    """Edge parameters in ``[lo, hi]``, ends included, spaced by
    ``_live_spacing``: the cumulative sample density is integrated on an
    auxiliary grid refined toward both ends and ``Re d = 0`` and inverted."""
    if not hi > lo:
        return np.array([lo])
    u = _aux_edge_grid(float(lo), float(hi))
    density = 1.0 / _live_spacing(point(u), theta, S, eps, p, p_target)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(u))])
    pts = np.interp(np.linspace(0.0, cum[-1], max(int(np.ceil(cum[-1])), 2) + 1), cum, u)
    pts[0], pts[-1] = lo, hi
    return pts


class _BoundaryCloud:
    """Samples on the four edges of a box, kept in order per edge.

    Why the boundary is enough: the accepted quantity is
    ``sup rho |Q(d) - 1/d|`` with ``rho = im_lo`` or ``rho = |d|``; both
    ``im_lo (Q - 1/d)`` and ``d Q(d) - 1`` are analytic on the closed box
    (``d = 0`` lies below it), so by the maximum modulus principle the sup is
    attained on the boundary.  The executor-noise mass
    ``rho sum_k |w_k exp(i t_k d)|`` has a subharmonic logarithm and peaks
    there too (checked on 300 cached rules).  ``sup`` refines the sampled
    local maxima by a bracketed golden-section search.

    Tempting, and why not: a cloud of interior levels, or a geometric far
    field.  On a thin box (``Im d`` in ``[eta, 1.01 eta]``, every real-pole
    window) the levels are copies of one line, and on real time the rule's
    error oscillates at the node horizon at every ``Re d``: a dense boundary
    audit found 100 of 2,603 level-certified rules above eps, up to 247x on
    wide boxes (runs/DEV/326_minimax_fit_review_2026-09-11)."""

    def __init__(self, box, theta, S, eps, *, p, p_target, top=True):
        re_lo, re_hi, im_lo, im_hi = box
        kw = dict(theta=theta, S=S, eps=eps, p=p, p_target=p_target)
        x = _edge_points(re_lo, re_hi, lambda v: v + 1j * im_lo, **kw)
        edges = [(x, x + 1j * im_lo)]
        if im_hi > im_lo:
            yl = _edge_points(im_lo, im_hi, lambda v: re_lo + 1j * v, **kw)
            yr = _edge_points(im_lo, im_hi, lambda v: re_hi + 1j * v, **kw)
            thin = yl.size <= 2 and yr.size <= 2
            if top or not thin:     # a box thinner than one spacing fits on its bottom edge
                xt = _edge_points(re_lo, re_hi, lambda v: v + 1j * im_hi, **kw)
                edges.append((xt, xt + 1j * im_hi))
            if not thin:
                edges += [(yl, re_lo + 1j * yl), (yr, re_hi + 1j * yr)]
        self.edges = edges
        self.d = np.concatenate([e[1] for e in edges])
        self.im_lo = im_lo

    def arc_weights(self, relative):
        """``sqrt`` of each sample's local arc length in ``|dd|`` (``|dd|/|d|``
        on a relative box), mean 1: the least squares approximates a boundary
        integral rather than the sampling density."""
        lengths = np.concatenate([np.abs(np.gradient(u)) for u, _ in self.edges])
        if relative:
            lengths = lengths / np.abs(self.d)
        return np.sqrt(lengths / lengths.mean())

    def _g(self, d, times, weights, relative):
        Q = _cexp(1j * d[:, None] * np.asarray(times)[None, :]) @ np.asarray(weights)
        return np.abs(d * Q - 1.0) if relative else self.im_lo * np.abs(Q - 1.0 / d)

    def sup(self, times, weights, relative, iters=20):
        """``(sup rho |Q - 1/d|, max kappa, max rho sum_k |w_k exp(i t_k d)|)``:
        every sampled local maximum of the error within 10% of the largest
        (edge ends included) is refined by a golden-section search on its
        bracket.  The third number is the executor's noise amplification in
        the certificate's currency.

        Tempting, and why not: the vertex of the parabola through the three
        samples (no extra evaluations).  Near the corner of a relative box the
        error falls 4x within two samples, and the vertex misread the sup by
        -1.3% and +0.5% where the bracketed search reads the dense value
        (runs/DEV/326_minimax_fit_review_2026-09-11/tools/diag_refinement.py)."""
        times, weights = np.asarray(times), np.asarray(weights)

        def rows(lo, hi):
            T = _cexp(1j * self.d[lo:hi, None] * times[None, :]) * weights[None, :]
            return T.sum(1), np.abs(T).sum(1)

        parts = _map_rows(rows, self.d.size, times.size)
        Q = np.concatenate([part[0] for part in parts])
        term_mass = np.concatenate([part[1] for part in parts])
        g = np.abs(self.d * Q - 1.0) if relative else self.im_lo * np.abs(Q - 1.0 / self.d)
        kappa = float((term_mass / np.maximum(np.abs(Q), 1e-300)).max())
        mass = float(((np.abs(self.d) if relative else self.im_lo) * term_mass).max())
        best, start = float(g.max()), 0
        base, step, lo, hi = [], [], [], []
        for u, pts in self.edges:
            y = g[start:start + pts.size]
            start += pts.size
            if pts.size < 2:
                continue
            peak = (np.concatenate([[True], y[1:] >= y[:-1]])
                    & np.concatenate([y[:-1] >= y[1:], [True]]) & (y >= 0.9 * best))
            i = np.nonzero(peak)[0]
            horizontal = pts[0].imag == pts[-1].imag
            base.append(pts[i] - (u[i] if horizontal else 1j * u[i]))
            step.append(np.full(i.size, 1.0 if horizontal else 1.0j))
            lo.append(u[np.maximum(i - 1, 0)])
            hi.append(u[np.minimum(i + 1, pts.size - 1)])
        if sum(v.size for v in base):
            base, step, a, b = map(np.concatenate, (base, step, lo, hi))
            r = 0.5 * (np.sqrt(5.0) - 1.0)
            c, e = b - r * (b - a), a + r * (b - a)
            fc = self._g(base + step * c, times, weights, relative)
            fe = self._g(base + step * e, times, weights, relative)
            for _ in range(iters):
                left = fc > fe                   # the maximum lies in [a, e]
                a, b = np.where(left, a, c), np.where(left, e, b)
                x = np.where(left, b - r * (b - a), a + r * (b - a))
                fx = self._g(base + step * x, times, weights, relative)
                c, e, fc, fe = (np.where(left, x, e), np.where(left, c, x),
                                np.where(left, fx, fe), np.where(left, fc, fx))
            best = max(best, float(fc.max()), float(fe.max()))
        return best, kappa, mass


def boundary_samples(box, theta_deg, horizon, eps, p=6.0):
    """Boundary samples of ``box`` resolving a rule on the ray ``theta_deg``
    whose largest ``|t|`` is ``horizon``: the cloud on which the executor's
    noise mass (and the rule's error) attains its box maximum."""
    return _BoundaryCloud(tuple(map(float, box)), np.deg2rad(float(theta_deg)),
                          float(horizon), float(eps), p=p, p_target=8.0).d


def _cexp(z):
    """``exp(z)`` for complex ``z`` as ``exp(Re z) (cos Im z + i sin Im z)``.
    numpy's complex ``exp`` is scalar code (44 ns per element measured); the
    three real ufuncs are SIMD and about 3x faster.  Same values."""
    return np.exp(z.real) * (np.cos(z.imag) + 1j * np.sin(z.imag))


def rule_sup_error(times, weights, d, rho=None):
    """``(max rho |Q(d) - 1/d|, max kappa)`` on the cloud ``d``, where ``rho``
    is ``min Im d`` (error relative to the ``1/eta`` peak, the default) or
    ``|d|`` (relative error), and ``kappa = sum_k |w_k exp(i t_k d)| / |Q(d)|``
    is the term-cancellation ratio: the factor by which the executor's
    per-term noise is amplified in the sum.  Both are what the planner's
    gates read."""
    A = _cexp(1j * d[:, None] * times[None, :])
    Q = A @ weights
    err = np.abs(Q - 1.0 / d) * (d.imag.min() if rho is None else rho)
    kappa = np.abs(A * weights[None, :]).sum(1) / np.maximum(np.abs(Q), 1e-300)
    return float(err.max()), float(kappa.max())


def rule_roundoff_amplification(times, weights, d, rho):
    """Worst absolute term mass in the approximation-error currency.

    If each exponential term carries a relative runtime perturbation
    ``eps_runtime``, the error is bounded by

    ``eps_runtime * max_d rho(d) * sum_k |w_k exp(i t_k d)|``.

    ``rho=|d|`` is the sign-definite rule's relative-error currency, while
    ``rho=min(Im d)`` is the crossing rule's peak-relative currency.  The
    cancellation ratio returned by :func:`rule_sup_error` divides by
    ``|Q(d)|`` and is therefore not in the crossing rule's currency: at a
    far edge it grows like ``|d|/eta`` while ``eta*|Q(d)|`` shrinks by the
    reciprocal factor.
    """
    d = np.asarray(d, dtype=np.complex128)
    scale = np.asarray(rho, dtype=np.float64)
    if d.ndim != 1 or scale.ndim > 1 or (
            scale.ndim == 1 and scale.shape != d.shape):
        raise ValueError(
            "roundoff amplification needs d as a vector and rho as a "
            f"scalar or matching vector; got {d.shape} and {scale.shape}")
    times, weights = np.asarray(times), np.asarray(weights)

    def rows(lo, hi):
        A = _cexp(1j * d[lo:hi, None] * times[None, :])
        return np.sum(np.abs(A * weights[None, :]), axis=1)

    mass = np.concatenate(_map_rows(rows, d.size, times.size))
    return float(np.max(scale * mass))


@dataclass(frozen=True)
class UniformRule:
    """A finished rule: ``times``/``weights`` in the executor's convention
    (``1/d ~= sum weights * exp(i times * d)``), the box and ``eps`` it was
    built for, the family's ray angle, its degree (the count
    law's answer), and the sup error and cancellation ratio measured on the
    certificate cloud."""
    times: np.ndarray
    weights: np.ndarray
    box: tuple
    eps: float
    relative: bool
    theta_deg: float
    rank: int
    sup_error: float
    kappa_max: float
    seconds: float
    roundoff_amplification: float | None = None

    @property
    def node_count(self) -> int:
        return int(self.times.size)

    def one_line(self) -> str:
        return (f"box rule: {self.node_count} nodes, ray {self.theta_deg:.0f} deg, "
                f"degree {self.rank}, sup {self.sup_error:.2e} (eps {self.eps:g}, "
                f"{'relative' if self.relative else 'peak-relative'}), "
                f"kappa {self.kappa_max:.3g}, {self.seconds:.1f} s")
