"""Telemetry snapshots, leak accounting, and baseline ledger for ``tests/stress``."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_BASELINES_DIR = Path(__file__).resolve().parent / "baselines"
DEFAULT_BASELINE_PATH = _BASELINES_DIR / "perlmutter_1n40g.json"
FRONTIER_BASELINE_PATH = _BASELINES_DIR / "frontier_4gcd.json"
_MASKED_VISIBILITY = frozenset({"", "-1", "nodevfiles", "none"})
_ROCM_DEVICE_TOKENS = ("rocm", "mi250", "mi300", "mi210", "amd", "instinct", "radeon", "gfx")
_CUDA_DEVICE_TOKENS = ("cuda", "nvidia", "a100", "h100", "b200")

DEFAULT_TOLERANCES: dict[str, float | int] = {
    "hbm_peak_ratio_max": 1.15,
    "wall_ms_ratio_max": 1.25,
    "hbm_leak_mib_max": 16.0,
    "rss_leak_mib_max": 64.0,
    "extra_compiles_max": 0,
}

DEFAULT_WARN_TOLERANCES: dict[str, float] = {
    "hbm_peak_ratio_warn": 1.08,
    "wall_ms_ratio_warn": 1.15,
    "hbm_leak_mib_warn": 4.0,
    "rss_leak_mib_warn": 32.0,
}

_MIB = float(1 << 20)


def is_rank0() -> bool:
    """Return True on rank 0 without forcing premature JAX backend initialization."""
    try:
        if getattr(sys.modules.get("jax._src.xla_bridge"), "_backends", None):
            import jax

            return int(jax.process_index()) == 0
    except Exception:  # noqa: BLE001
        pass
    for var in ("SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "RANK"):
        raw = (os.environ.get(var) or "").strip()
        if raw.isdigit():
            return int(raw) == 0
    return True


def _vendor_from_devices(devs) -> str:
    """Return ``'rocm'``, ``'cuda'``, or ``''`` from a sequence of JAX devices."""
    if not devs:
        return ""
    try:
        from lxkit import device_vendor
    except Exception:  # noqa: BLE001
        device_vendor = None
    for dev in devs:
        if device_vendor is not None:
            try:
                vendor = str(device_vendor(dev) or "").lower()
                if vendor in ("rocm", "cuda"):
                    return vendor
            except Exception:  # noqa: BLE001
                pass
        client = getattr(dev, "client", None)
        text = " ".join(
            str(s or "")
            for s in (
                getattr(dev, "device_kind", ""),
                getattr(client, "platform", ""),
                getattr(client, "platform_version", ""),
                getattr(dev, "platform", ""),
            )
        ).lower()
        if any(tok in text for tok in _ROCM_DEVICE_TOKENS):
            return "rocm"
        if any(tok in text for tok in _CUDA_DEVICE_TOKENS):
            return "cuda"
    return ""


def _detect_live_vendor(mesh=None) -> str:
    """Detect ``'rocm'`` vs ``'cuda'`` without forcing premature JAX backend initialization."""
    if mesh is not None:
        devs = (
            list(mesh.local_devices)
            if hasattr(mesh, "local_devices")
            else list(getattr(mesh, "devices", np.empty(0)).flat)
        )
        vendor = _vendor_from_devices(devs)
        if vendor:
            return vendor

    if getattr(sys.modules.get("jax._src.xla_bridge"), "_backends", None):
        try:
            import jax

            vendor = _vendor_from_devices(list(jax.local_devices()))
            if vendor:
                return vendor
        except Exception:  # noqa: BLE001
            pass

    first_plat = (os.environ.get("JAX_PLATFORMS") or "").split(",")[0].strip().lower()
    if first_plat == "cpu":
        return "cpu"

    try:
        from lxkit import installed_plugin_leg, leg_for_jax_platform, process_accelerator_leg

        leg = process_accelerator_leg()
        if leg is not None:
            return str(leg.vendor).lower()
        if first_plat:
            leg = leg_for_jax_platform(first_plat)
            if leg is not None:
                return str(leg.vendor).lower()
    except Exception:  # noqa: BLE001
        installed_plugin_leg = None

    for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = (os.environ.get(var) or "").strip().lower()
        if val not in _MASKED_VISIBILITY:
            return "rocm"
    cuda_vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip().lower()
    if cuda_vis not in _MASKED_VISIBILITY:
        return "cuda"

    if installed_plugin_leg is not None:
        try:
            leg = installed_plugin_leg()
            if leg is not None:
                return str(leg.vendor).lower()
        except Exception:  # noqa: BLE001
            pass
    return ""


def resolve_baseline_path(
    baseline_path: str | Path | None = None,
    *,
    mesh=None,
) -> Path:
    """Resolve the stress baseline JSON from explicit arg, ``LORRAX_STRESS_BASELINE``, or live platform."""
    if baseline_path is not None:
        return Path(baseline_path)
    env_override = (os.environ.get("LORRAX_STRESS_BASELINE") or "").strip()
    if env_override:
        cand = Path(env_override)
        if cand.is_file() or cand.is_absolute() or os.sep in env_override:
            return cand
        named = _BASELINES_DIR / (
            env_override if env_override.endswith(".json") else f"{env_override}.json"
        )
        if named.is_file():
            return named
        return cand
    if _detect_live_vendor(mesh=mesh) == "rocm":
        return FRONTIER_BASELINE_PATH
    return DEFAULT_BASELINE_PATH


def _local_gpu_devices(mesh=None) -> list:
    """Return local accelerator devices on ``mesh`` (or the process), empty on CPU."""
    try:
        import jax

        devs = (
            list(mesh.local_devices)
            if (mesh is not None and hasattr(mesh, "local_devices"))
            else list(jax.local_devices())
        )
    except Exception:  # noqa: BLE001
        return []
    return [d for d in devs if str(getattr(d, "platform", "")).lower() in ("gpu", "cuda", "rocm")]


def _cross_rank_max(values: np.ndarray) -> np.ndarray:
    """Elementwise max of a tiny float64 vector across all processes via host collectives."""
    arr = np.asarray(values, dtype=np.float64)
    try:
        from common.collectives import all_gather_processes, process_count

        if int(process_count()) <= 1:
            return arr
        gathered = np.asarray(all_gather_processes(arr), dtype=np.float64)
        return np.max(gathered, axis=0)
    except Exception:  # noqa: BLE001
        return arr


def gpu_hbm_stats(mesh=None) -> tuple[float, float]:
    """Return ``(live_mib, peak_mib)`` max across devices and ranks (``(0.0, 0.0)`` on CPU)."""
    devs = _local_gpu_devices(mesh)
    if not devs:
        return 0.0, 0.0
    live_bytes = 0
    peak_bytes = 0
    for dev in devs:
        try:
            st = dev.memory_stats() or {}
        except Exception:  # noqa: BLE001
            st = {}
        cur = int(st.get("bytes_in_use", 0) or 0)
        pk = int(st.get("peak_bytes_in_use", 0) or 0)
        live_bytes = max(live_bytes, cur)
        peak_bytes = max(peak_bytes, pk, cur)
    reduced = _cross_rank_max(np.array([live_bytes / _MIB, peak_bytes / _MIB], dtype=np.float64))
    return float(reduced[0]), float(reduced[1])


def reset_gpu_peak_marker(mesh=None) -> float:
    """Reset the CUDA mempool interval high-water mark when supported and return current live MiB."""
    live_mib, _ = gpu_hbm_stats(mesh)
    if not _local_gpu_devices(mesh):
        return 0.0
    try:
        from lxkit import memory

        memory.boundary()
    except Exception:  # noqa: BLE001
        pass
    return live_mib


def sample_gpu_interval_peak_mib(mesh=None) -> tuple[float, float]:
    """Return ``(live_mib, interval_peak_mib)`` max across ranks since :func:`reset_gpu_peak_marker`."""
    live_mib, stats_peak_mib = gpu_hbm_stats(mesh)
    if not _local_gpu_devices(mesh):
        return 0.0, 0.0
    interval_mib = 0.0
    try:
        from lxkit import memory

        high = memory.boundary()
        if high is not None and int(high) > 0:
            interval_mib = float(int(high)) / _MIB
    except Exception:  # noqa: BLE001
        interval_mib = 0.0
    # Unconditional cross-rank max so ranks never diverge if memory.boundary()
    # returns >0 on one rank and 0/None on another.
    peak_interval = float(_cross_rank_max(np.array([interval_mib], dtype=np.float64))[0])
    peak_mib = peak_interval if peak_interval > 0.0 else max(live_mib, stats_peak_mib)
    return live_mib, max(live_mib, peak_mib)


def trim_host_heap() -> None:
    """Return freed glibc arena chunks to the OS (best-effort on Linux) before measuring live RSS.

    ``common.host_spill._maybe_trim_host_heap`` intentionally defers ``malloc_trim(0)``
    until ``fordblks >= 128 MiB`` to avoid per-slice syscall overhead. Calling this after
    ``gc.collect()`` ensures stationarity RSS checks measure true live leaks rather than
    already-freed glibc thread-arena free lists.
    """
    try:
        import ctypes

        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
            libc.malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def host_rss_mib() -> tuple[float, float]:
    """Return ``(rss_mib, hwm_mib)`` parsed from ``/proc/self/status`` (``(0.0, 0.0)`` fallback)."""
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kb = float(parts[1])
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        hwm_kb = float(parts[1])
    except OSError:
        return 0.0, 0.0
    return rss_kb / 1024.0, hwm_kb / 1024.0


def open_fd_count() -> int:
    """Return the number of currently open file descriptors in this process."""
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0


def open_fd_snapshot() -> dict[int, str]:
    """Return ``{fd: target}`` for currently open file descriptors (best-effort)."""
    out: dict[int, str] = {}
    try:
        entries = os.listdir("/proc/self/fd")
    except OSError:
        return out
    for name in entries:
        if not name.isdigit():
            continue
        fd = int(name)
        try:
            out[fd] = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue
    return out


def compile_counts() -> dict[str, int]:
    """Snapshot compile counters combining ``common.jax_compile_cache`` and ``runtime.aot_memory``."""
    xla_compiles = 0
    cache_probes = 0
    cache_hits = 0
    try:
        from common.jax_compile_cache import compile_cache_stats

        st = compile_cache_stats()
        xla_compiles = int(st.get("compiles", 0) or 0)
        cache_probes = int(st.get("probes", 0) or 0)
        cache_hits = int(st.get("hits", 0) or 0)
    except Exception:  # noqa: BLE001
        pass

    aot_hits = 0
    aot_misses = 0
    aot_executables = 0
    aot_jit_wrappers = 0
    try:
        from runtime.aot_memory import compiled_cache_stats

        astats = compiled_cache_stats()
        aot_hits = int(astats.get("hits", 0) or 0)
        aot_misses = int(astats.get("misses", 0) or 0)
        aot_executables = int(astats.get("executables", 0) or 0)
        aot_jit_wrappers = int(astats.get("jit_wrappers", 0) or 0)
    except Exception:  # noqa: BLE001
        pass

    return {
        "xla_compiles": xla_compiles,
        "cache_probes": cache_probes,
        "cache_hits": cache_hits,
        "aot_hits": aot_hits,
        "aot_misses": aot_misses,
        "aot_executables": aot_executables,
        "aot_jit_wrappers": aot_jit_wrappers,
        "total_compiles": xla_compiles + aot_misses,
    }


def compile_delta(before: dict[str, int], after: dict[str, int]) -> int:
    """Return net new compiles (XLA compiles + AOT cache misses) between two snapshots."""
    dx = max(0, int(after.get("xla_compiles", 0)) - int(before.get("xla_compiles", 0)))
    da = max(0, int(after.get("aot_misses", 0)) - int(before.get("aot_misses", 0)))
    # When XLA compile counting is active, an AOT miss also increments xla_compiles;
    # take max(dx, da) so a single compile is never double-counted while still catching
    # AOT misses on CPU processes where the persistent compile cache hook is inactive.
    return max(dx, da)


@dataclass
class MetricRecord:
    """Measured telemetry for a single stress benchmark."""

    name: str
    hbm_peak_mib: float = 0.0
    warm_ms: float = 0.0
    compiles: int = 0
    hbm_leak_mib: float = 0.0
    rss_leak_mib: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hbm_peak_mib": round(float(self.hbm_peak_mib), 3),
            "warm_ms": round(float(self.warm_ms), 3),
            "compiles": int(self.compiles),
            "hbm_leak_mib": round(float(self.hbm_leak_mib), 3),
            "rss_leak_mib": round(float(self.rss_leak_mib), 3),
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


class BaselineLedger:
    """Loads baseline metrics, enforces regression tolerances, and emits a scorecard."""

    def __init__(
        self,
        baseline_path: str | Path | None = None,
        *,
        mesh=None,
        hbm_peak_ratio_max: float | None = None,
        wall_ms_ratio_max: float | None = None,
        hbm_leak_mib_max: float | None = None,
        rss_leak_mib_max: float | None = None,
        extra_compiles_max: int | None = None,
    ) -> None:
        self.baseline_path = resolve_baseline_path(baseline_path, mesh=mesh)
        self.suite_start_s = time.perf_counter()
        self.records: dict[str, MetricRecord] = {}
        self._baseline: dict[str, Any] = self._load_baseline()
        raw_tol = dict(DEFAULT_TOLERANCES)
        raw_tol.update(self._baseline.get("tolerances") or {})
        self.tolerances: dict[str, float | int] = {
            "hbm_peak_ratio_max": float(
                raw_tol["hbm_peak_ratio_max"] if hbm_peak_ratio_max is None else hbm_peak_ratio_max
            ),
            "wall_ms_ratio_max": float(
                raw_tol["wall_ms_ratio_max"] if wall_ms_ratio_max is None else wall_ms_ratio_max
            ),
            "hbm_leak_mib_max": float(
                raw_tol["hbm_leak_mib_max"] if hbm_leak_mib_max is None else hbm_leak_mib_max
            ),
            "rss_leak_mib_max": float(
                raw_tol["rss_leak_mib_max"] if rss_leak_mib_max is None else rss_leak_mib_max
            ),
            "extra_compiles_max": int(
                raw_tol["extra_compiles_max"] if extra_compiles_max is None else extra_compiles_max
            ),
        }
        raw_warn = dict(DEFAULT_WARN_TOLERANCES)
        raw_warn.update(self._baseline.get("warn_tolerances") or {})
        self.warn_tolerances: dict[str, float] = {
            "hbm_peak_ratio_warn": float(raw_warn["hbm_peak_ratio_warn"]),
            "wall_ms_ratio_warn": float(raw_warn["wall_ms_ratio_warn"]),
            "hbm_leak_mib_warn": float(raw_warn["hbm_leak_mib_warn"]),
            "rss_leak_mib_warn": float(raw_warn["rss_leak_mib_warn"]),
        }

    def _load_baseline(self) -> dict[str, Any]:
        if not self.baseline_path.is_file():
            return {
                "schema_version": 1,
                "platform": self.baseline_path.stem,
                "calibrated": False,
                "tolerances": dict(DEFAULT_TOLERANCES),
                "benchmarks": {},
            }
        with self.baseline_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid baseline JSON in {self.baseline_path}")
        return data

    @property
    def platform(self) -> str:
        return str(self._baseline.get("platform") or self.baseline_path.stem)

    @property
    def calibrated(self) -> bool:
        return bool(self._baseline.get("calibrated", False))

    @property
    def elapsed_s(self) -> float:
        return float(time.perf_counter() - self.suite_start_s)

    def record(
        self,
        name: str,
        *,
        hbm_peak_mib: float = 0.0,
        warm_ms: float = 0.0,
        compiles: int = 0,
        hbm_leak_mib: float = 0.0,
        rss_leak_mib: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> MetricRecord:
        """Record telemetry for benchmark ``name``."""
        rec = MetricRecord(
            name=str(name),
            hbm_peak_mib=float(hbm_peak_mib),
            warm_ms=float(warm_ms),
            compiles=int(compiles),
            hbm_leak_mib=float(hbm_leak_mib),
            rss_leak_mib=float(rss_leak_mib),
            extra=dict(extra or {}),
        )
        self.records[rec.name] = rec
        return rec

    def compare(self, name: str | None = None) -> list[str]:
        """Compare recorded metric(s) against leak ceilings and (when calibrated) baseline."""
        names = [str(name)] if name is not None else list(self.records.keys())
        benchmarks = self._baseline.get("benchmarks") or {}
        violations: list[str] = []
        hbm_ratio_max = float(self.tolerances["hbm_peak_ratio_max"])
        wall_ratio_max = float(self.tolerances["wall_ms_ratio_max"])
        hbm_leak_max = float(self.tolerances["hbm_leak_mib_max"])
        rss_leak_max = float(self.tolerances["rss_leak_mib_max"])
        extra_comp_max = int(self.tolerances["extra_compiles_max"])

        for bname in names:
            rec = self.records.get(bname)
            if rec is None:
                continue
            if rec.hbm_leak_mib > hbm_leak_max:
                violations.append(
                    f"{bname}: hbm_leak_mib={rec.hbm_leak_mib:.2f} > {hbm_leak_max:.2f}"
                )
            if rec.rss_leak_mib > rss_leak_max:
                violations.append(
                    f"{bname}: rss_leak_mib={rec.rss_leak_mib:.2f} > {rss_leak_max:.2f}"
                )
            if not self.calibrated:
                continue
            base = benchmarks.get(bname)
            if not isinstance(base, dict):
                continue
            base_hbm = float(base.get("hbm_peak_mib", 0.0) or 0.0)
            if base_hbm > 0.0 and rec.hbm_peak_mib > base_hbm * hbm_ratio_max:
                violations.append(
                    f"{bname}: hbm_peak_mib={rec.hbm_peak_mib:.2f} > "
                    f"{hbm_ratio_max:.2f}x baseline ({base_hbm:.2f})"
                )
            base_ms = float(base.get("warm_ms", 0.0) or 0.0)
            # Allow a tiny 2.0 ms dispatch jitter floor for sub-10 ms micro-kernels while
            # enforcing the strict relative ratio on all heavier benchmarks.
            if base_ms > 0.0 and rec.warm_ms > max(base_ms * wall_ratio_max, base_ms + 2.0):
                violations.append(
                    f"{bname}: warm_ms={rec.warm_ms:.2f} > "
                    f"max({wall_ratio_max:.2f}x, +2.0ms) baseline ({base_ms:.2f})"
                )
            if "compiles" in base and base["compiles"] is not None:
                base_comp = int(base["compiles"])
                if base_comp >= 0 and rec.compiles > base_comp + extra_comp_max:
                    violations.append(
                        f"{bname}: compiles={rec.compiles} > "
                        f"baseline ({base_comp}) + {extra_comp_max}"
                    )
        return violations

    def warnings(self, name: str | None = None) -> list[str]:
        """Return non-fatal creep warnings between soft ``WARN`` and hard ``FAIL`` ceilings."""
        names = [str(name)] if name is not None else list(self.records.keys())
        benchmarks = self._baseline.get("benchmarks") or {}
        warns: list[str] = []
        hbm_ratio_warn = float(self.warn_tolerances["hbm_peak_ratio_warn"])
        hbm_ratio_max = float(self.tolerances["hbm_peak_ratio_max"])
        wall_ratio_warn = float(self.warn_tolerances["wall_ms_ratio_warn"])
        wall_ratio_max = float(self.tolerances["wall_ms_ratio_max"])
        hbm_leak_warn = float(self.warn_tolerances["hbm_leak_mib_warn"])
        hbm_leak_max = float(self.tolerances["hbm_leak_mib_max"])
        rss_leak_warn = float(self.warn_tolerances["rss_leak_mib_warn"])
        rss_leak_max = float(self.tolerances["rss_leak_mib_max"])

        for bname in names:
            rec = self.records.get(bname)
            if rec is None:
                continue
            if hbm_leak_warn < rec.hbm_leak_mib <= hbm_leak_max:
                warns.append(
                    f"{bname}: hbm_leak_mib={rec.hbm_leak_mib:.2f} > warn {hbm_leak_warn:.2f} (fail {hbm_leak_max:.2f})"
                )
            if rss_leak_warn < rec.rss_leak_mib <= rss_leak_max:
                warns.append(
                    f"{bname}: rss_leak_mib={rec.rss_leak_mib:.2f} > warn {rss_leak_warn:.2f} (fail {rss_leak_max:.2f})"
                )
            if not self.calibrated:
                continue
            base = benchmarks.get(bname)
            if not isinstance(base, dict):
                continue
            base_hbm = float(base.get("hbm_peak_mib", 0.0) or 0.0)
            if base_hbm > 0.0 and base_hbm * hbm_ratio_warn < rec.hbm_peak_mib <= base_hbm * hbm_ratio_max:
                warns.append(
                    f"{bname}: hbm_peak_mib={rec.hbm_peak_mib:.2f} > "
                    f"{hbm_ratio_warn:.2f}x baseline ({base_hbm:.2f}; fail {hbm_ratio_max:.2f}x)"
                )
            base_ms = float(base.get("warm_ms", 0.0) or 0.0)
            warn_ms = max(base_ms * wall_ratio_warn, base_ms + 2.0)
            fail_ms = max(base_ms * wall_ratio_max, base_ms + 2.0)
            if base_ms > 0.0 and warn_ms < rec.warm_ms <= fail_ms:
                warns.append(
                    f"{bname}: warm_ms={rec.warm_ms:.2f} > "
                    f"max({wall_ratio_warn:.2f}x, +2.0ms) baseline ({base_ms:.2f}; fail {wall_ratio_max:.2f}x)"
                )
        return warns

    def assert_within_baseline(self, name: str | None = None) -> None:
        """Raise ``AssertionError`` if any recorded metric exceeds configured tolerances."""
        violations = self.compare(name)
        if violations:
            raise AssertionError(
                "LORRAX stress telemetry regression(s):\n  - " + "\n  - ".join(violations)
            )

    def format_scorecard(self) -> str:
        """Render a compact ASCII scorecard summarizing all recorded benchmarks."""
        if not self.records:
            return "[stress-scorecard] (no benchmarks recorded)"
        name_w = max(14, max(len(k) for k in self.records))
        hdr = (
            f"{'Benchmark':<{name_w}} | {'HBM Peak':>10} | {'Warm ms':>9} | "
            f"{'Comp':>4} | {'HBM Leak':>9} | {'RSS Leak':>9} | Status"
        )
        sep = "-" * len(hdr)
        lines = [
            "",
            f"=== LORRAX Stress Scorecard (platform={self.platform}, calibrated={self.calibrated}, elapsed={self.elapsed_s:.2f}s) ===",
            hdr,
            sep,
        ]
        for bname, rec in self.records.items():
            v = self.compare(bname)
            w = self.warnings(bname)
            status = "FAIL" if v else ("WARN" if w else "PASS")
            lines.append(
                f"{bname:<{name_w}} | {rec.hbm_peak_mib:>8.1f} M | {rec.warm_ms:>9.2f} | "
                f"{rec.compiles:>4d} | {rec.hbm_leak_mib:>7.2f} M | {rec.rss_leak_mib:>7.2f} M | {status}"
            )
        lines.append(sep)
        all_w = self.warnings()
        if all_w:
            lines.append("Warnings (non-fatal creep watch):")
            for item in all_w:
                lines.append(f"  ! {item}")
        all_v = self.compare()
        if all_v:
            lines.append("Violations:")
            for item in all_v:
                lines.append(f"  * {item}")
        return "\n".join(lines)

    def _git_sha(self) -> str:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).resolve().parents[2]),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:  # noqa: BLE001
            return "unknown"

    def write_baseline_update(self) -> Path:
        """Merge recorded benchmarks into ``self.baseline_path`` (rank 0 only)."""
        merged = dict(self._baseline)
        merged["schema_version"] = int(merged.get("schema_version", 1))
        merged["platform"] = str(merged.get("platform") or self.baseline_path.stem)
        merged["tolerances"] = dict(self.tolerances)
        merged["warn_tolerances"] = dict(self.warn_tolerances)
        merged["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        merged["git_sha"] = self._git_sha()
        benches = dict(merged.get("benchmarks") or {})
        saw_gpu = False
        for bname, rec in self.records.items():
            prev = dict(benches.get(bname) or {})
            prev.update(
                {
                    "hbm_peak_mib": round(float(rec.hbm_peak_mib), 3),
                    "warm_ms": round(float(rec.warm_ms), 3),
                    "compiles": int(rec.compiles),
                }
            )
            benches[bname] = prev
            if rec.hbm_peak_mib > 0.0:
                saw_gpu = True
        if saw_gpu:
            merged["calibrated"] = True
            if "status" in merged:
                merged["status"] = "calibrated"
        merged["benchmarks"] = benches
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.baseline_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.baseline_path)
        self._baseline = merged
        return self.baseline_path

    def write_report(self, report_dir: str | Path) -> Path:
        """Write a structured JSON run report to ``<report_dir>/stress_report.json``."""
        out_dir = Path(report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "stress_report.json"
        payload = {
            "schema_version": 1,
            "platform": self.platform,
            "baseline_path": str(self.baseline_path),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": self._git_sha(),
            "calibrated": self.calibrated,
            "elapsed_s": round(self.elapsed_s, 3),
            "tolerances": dict(self.tolerances),
            "warn_tolerances": dict(self.warn_tolerances),
            "benchmarks": {k: v.to_dict() for k, v in self.records.items()},
            "warnings": self.warnings(),
            "violations": self.compare(),
        }
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path

    def finalize(self, *, print_fn=print) -> None:
        """Emit scorecard and optional baseline/report files on rank 0."""
        if not is_rank0():
            return
        if self.records:
            print_fn(self.format_scorecard())
        if os.environ.get("LORRAX_STRESS_UPDATE_BASELINE", "").strip() in ("1", "true", "yes", "on"):
            if self.records:
                path = self.write_baseline_update()
                print_fn(f"[stress-scorecard] updated baseline: {path}")
        report_dir = (os.environ.get("LORRAX_STRESS_REPORT_DIR") or "").strip()
        if report_dir:
            rpath = self.write_report(report_dir)
            print_fn(f"[stress-scorecard] wrote report: {rpath}")
