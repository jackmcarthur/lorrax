#!/usr/bin/env python3
"""Zero-source-edit external ROCTX stage-hook driver for ``P=1`` ``rocprofv3`` profiling.

Mirrors ``nvtx_driver.py`` for AMD ROCm / Frontier:
- Loads ``librocprofiler-sdk-roctx.so`` / ``libroctx64.so`` via ``ctypes`` (no
  third-party Python bindings required; degrades cleanly to no-op if absent).
- Wraps ``common.timing.TimingSection.__enter__`` and ``__exit__`` with non-LIFO
  ``roctxRangeStartA`` / ``roctxRangeStop`` range IDs tracked per-thread without
  mutating ``TimingSection.__slots__``.
- NEVER wraps ``@jax.jit`` functions directly (skips/refuses JITted callables).
- NEVER injects host synchronizations (``jax.block_until_ready`` / ``hipDeviceSynchronize``)
  inside stage boundaries, preserving true async GPU execution overlap.
- Enforces ``P=1`` (refuses multi-rank launches where ``rocprofv3`` deadlocks RCCL).
- Invokes the target LORRAX driver via ``runtime.run_main_and_finalize`` so
  ``rocprofv3`` cleanly flushes SQLite/CSV/pftrace traces on exit.

Usage on Frontier (P=1 only, after ``source config/frontier/gpu_env.sh``):
    srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest --mpi=cray_shasta \\
      rocprofv3 --kernel-trace --marker-trace --memory-copy-trace \\
      --output-format rocpd -d ./rocprof_gw -- \\
      python3 -u tools/roctx_driver.py gw.gw_jax -- -i gw.toml

Note: on Frontier ROCm 7.14.1, omit ``--stats`` when capturing ``--output-format rocpd``
on full ``gw_jax`` runs to avoid a rocprofiler-sdk teardown hang in
``queue_interposition.cpp:374`` (``tools/rocprof_analyze.py`` computes complete kernel,
register/scratch, and ROCTX summaries directly from ``*_results.db``).
"""
from __future__ import annotations

import argparse
import ctypes
import functools
import importlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]

_ROCTX_CANDIDATES = (
    "librocprofiler-sdk-roctx.so.1",
    "librocprofiler-sdk-roctx.so",
    "librocprofiler-sdk-roctx.so.0",
    "libroctx64.so.4",
    "libroctx64.so",
)

_WORLD_SIZE_ENVS = (
    "SLURM_NTASKS",
    "SLURM_STEP_NUM_TASKS",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
)


def _ensure_repo_pythonpath() -> None:
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    services_root = REPO_ROOT / "services"
    if services_root.is_dir():
        for entry in sorted(services_root.iterdir()):
            svc_src = entry / "src"
            if svc_src.is_dir():
                s = str(svc_src)
                if s not in sys.path:
                    sys.path.insert(0, s)


def _detect_world_size(environ: dict[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    for var in _WORLD_SIZE_ENVS:
        raw = str(env.get(var, "") or "").strip()
        if raw.isdigit():
            val = int(raw)
            if val > 0:
                return val
    return 1


class RoctxTracer:
    """Thin ``ctypes`` wrapper over ``roctxRangeStartA`` / ``roctxRangeStop`` / ``roctxMarkA``."""

    def __init__(self, *, lib: Any | None = None, prefix: str = "lorrax:") -> None:
        self.prefix = prefix
        self.lib_name: str = "injected" if lib is not None else ""
        self._lib = lib if lib is not None else self._load_roctx()
        self._start_fn = None
        self._stop_fn = None
        self._mark_fn = None
        if self._lib is not None:
            start_fn = getattr(self._lib, "roctxRangeStartA", None)
            stop_fn = getattr(self._lib, "roctxRangeStop", None)
            mark_fn = getattr(self._lib, "roctxMarkA", None)
            if start_fn is not None and stop_fn is not None:
                if isinstance(self._lib, ctypes.CDLL):
                    start_fn.argtypes = [ctypes.c_char_p]
                    start_fn.restype = ctypes.c_uint64
                    stop_fn.argtypes = [ctypes.c_uint64]
                    stop_fn.restype = ctypes.c_int
                self._start_fn = start_fn
                self._stop_fn = stop_fn
            if mark_fn is not None:
                if isinstance(self._lib, ctypes.CDLL):
                    mark_fn.argtypes = [ctypes.c_char_p]
                    mark_fn.restype = None
                self._mark_fn = mark_fn

    def _candidate_search_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        try:
            import _rocm_sdk_core  # type: ignore[import-not-found]

            sdk_lib = Path(_rocm_sdk_core.__file__).resolve().parent / "lib"
            if sdk_lib.is_dir():
                dirs.append(sdk_lib)
        except Exception:  # noqa: BLE001
            pass
        rocm_path = str(os.environ.get("ROCM_PATH", "") or "").strip()
        if rocm_path:
            p = Path(rocm_path) / "lib"
            if p.is_dir() and p not in dirs:
                dirs.append(p)
        opt_rocm = Path("/opt/rocm/lib")
        if opt_rocm.is_dir() and opt_rocm not in dirs:
            dirs.append(opt_rocm)
        return dirs

    def _load_roctx(self) -> ctypes.CDLL | None:
        # 1. Standard dynamic loader search (LD_LIBRARY_PATH / RPATH / system).
        for cand in _ROCTX_CANDIDATES:
            try:
                lib = ctypes.CDLL(cand, mode=ctypes.RTLD_LOCAL)
                self.lib_name = cand
                return lib
            except OSError:
                continue
        # 2. Wheel-bundled _rocm_sdk_core/lib and $ROCM_PATH/lib (explicit
        #    single-path joins; no filesystem walk).
        for base in self._candidate_search_dirs():
            for cand in _ROCTX_CANDIDATES:
                full = base / cand
                if not full.is_file():
                    continue
                try:
                    lib = ctypes.CDLL(str(full), mode=ctypes.RTLD_LOCAL)
                    self.lib_name = str(full)
                    return lib
                except OSError:
                    continue
        return None

    @property
    def active(self) -> bool:
        return self._start_fn is not None and self._stop_fn is not None

    def range_start(self, label: str) -> int | None:
        if self._start_fn is None:
            return None
        name = f"{self.prefix}{label}" if self.prefix else str(label)
        return int(self._start_fn(name.encode("utf-8", errors="replace")))

    def range_stop(self, range_id: int | None) -> None:
        if self._stop_fn is None or range_id is None:
            return
        self._stop_fn(int(range_id))

    def mark(self, label: str) -> None:
        if self._mark_fn is None:
            return
        name = f"{self.prefix}{label}" if self.prefix else str(label)
        self._mark_fn(name.encode("utf-8", errors="replace"))


def _is_jax_jitted(obj: Any) -> bool:
    """True when ``obj`` is a JAX JITted callable (which must NEVER be wrapped directly)."""
    cls_mod = getattr(type(obj), "__module__", "") or ""
    cls_name = getattr(type(obj), "__name__", "") or ""
    if "jax" in cls_mod and ("Pjit" in cls_name or "Jit" in cls_name or "Compiled" in cls_name):
        return True
    return callable(getattr(obj, "lower", None)) and hasattr(obj, "_fun")


def install_timing_hooks(tracer: RoctxTracer, *, timing_mod: Any | None = None) -> Callable[[], None]:
    """Wrap ``common.timing.TimingSection.__enter__`` / ``__exit__`` with non-LIFO ROCTX ranges.

    Tracks open range IDs per thread keyed by ``id(section)`` so ``TimingSection.__slots__``
    is untouched and zero host synchronization is ever injected. Returns a restore callback.
    """
    if timing_mod is None:
        timing_mod = importlib.import_module("common.timing")
    cls = timing_mod.TimingSection
    orig_enter = cls.__enter__
    orig_exit = cls.__exit__
    local_ids = threading.local()

    def _slot_map() -> dict[int, int]:
        m = getattr(local_ids, "ranges", None)
        if m is None:
            m = {}
            local_ids.ranges = m
        return m

    @functools.wraps(orig_enter)
    def _wrapped_enter(self, *args, **kwargs):
        label = self._display_name() if hasattr(self, "_display_name") else getattr(self.node, "name", "stage")
        rid = tracer.range_start(str(label))
        if rid is not None:
            _slot_map()[id(self)] = rid
        try:
            return orig_enter(self, *args, **kwargs)
        except BaseException:
            rid_err = _slot_map().pop(id(self), None)
            tracer.range_stop(rid_err)
            raise

    @functools.wraps(orig_exit)
    def _wrapped_exit(self, *args, **kwargs):
        try:
            return orig_exit(self, *args, **kwargs)
        finally:
            rid = _slot_map().pop(id(self), None)
            tracer.range_stop(rid)

    cls.__enter__ = _wrapped_enter
    cls.__exit__ = _wrapped_exit

    def _restore() -> None:
        cls.__enter__ = orig_enter
        cls.__exit__ = orig_exit

    return _restore


def install_custom_hooks(tracer: RoctxTracer, specs: list[dict[str, str]]) -> list[str]:
    """Attach optional host-side Python function hooks from ``--hooks <json>``, skipping ``@jax.jit``."""
    installed: list[str] = []
    for item in specs:
        mod_name = str(item.get("module") or "").strip()
        attr = str(item.get("attr") or "").strip()
        label = str(item.get("label") or f"{mod_name}.{attr}").strip()
        if not mod_name or not attr:
            continue
        mod = importlib.import_module(mod_name)
        target = getattr(mod, attr, None)
        if not callable(target) or _is_jax_jitted(target):
            print(
                f"[roctx_driver] skipping {mod_name}.{attr} (not a plain Python host callable or @jax.jit).",
                file=sys.stderr, flush=True,
            )
            continue

        @functools.wraps(target)
        def _wrapped(*a, _fn=target, _lbl=label, **kw):
            rid = tracer.range_start(_lbl)
            try:
                return _fn(*a, **kw)
            finally:
                tracer.range_stop(rid)

        setattr(mod, attr, _wrapped)
        installed.append(f"{mod_name}.{attr}")
    return installed


def _resolve_target(target: str) -> tuple[str, str]:
    aliases = {
        "gw_jax": ("gw.gw_jax", "main"),
        "bse_jax": ("bse.bse_jax", "main"),
        "htransform": ("bandstructure.htransform", "main"),
    }
    if target in aliases:
        return aliases[target]
    if ":" in target:
        mod, fn = target.split(":", 1)
        return mod.strip(), fn.strip()
    return target.strip(), "main"


def _parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        driver_raw, target_argv = raw[:sep], raw[sep + 1 :]
    else:
        driver_raw, target_argv = raw, []
    ap = argparse.ArgumentParser(
        description="External ROCTX stage-hook wrapper for P=1 rocprofv3 profiling of LORRAX drivers."
    )
    ap.add_argument(
        "target",
        help="Target driver alias (gw_jax, bse_jax, htransform) or module[:func] (e.g. gw.gw_jax:main).",
    )
    ap.add_argument(
        "--hooks", default="",
        help="Optional JSON file listing extra host Python hooks: [{\"module\": ..., \"attr\": ..., \"label\": ...}].",
    )
    ap.add_argument("--prefix", default="lorrax:", help="ROCTX range label prefix (default: 'lorrax:').")
    args, unknown = ap.parse_known_args(driver_raw)
    if unknown:
        target_argv = unknown + target_argv
    return args, target_argv


def main(argv: list[str] | None = None) -> int:
    args, target_argv = _parse_args(argv)
    world = _detect_world_size()
    if world > 1:
        print(
            f"GATE roctx-p1: refusing P={world} launch under tools/roctx_driver.py; "
            "rocprofv3 deadlocks RCCL collectives at P > 1. Profile a P=1 (-n 1) run.",
            file=sys.stderr, flush=True,
        )
        return 2

    _ensure_repo_pythonpath()
    # Import runtime BEFORE target/JAX so runtime env & profiler flush apply cleanly.
    import runtime

    tracer = RoctxTracer(prefix=args.prefix)
    if tracer.active:
        print(f"[roctx_driver] ROCTX active via {tracer.lib_name}", file=sys.stderr, flush=True)
    else:
        print(
            "[roctx_driver] WARNING: no ROCTX shared library found (probed LD_LIBRARY_PATH, "
            "_rocm_sdk_core/lib, $ROCM_PATH/lib); ROCTX ranges will be no-op.",
            file=sys.stderr, flush=True,
        )
    install_timing_hooks(tracer)
    if args.hooks:
        specs = json.loads(Path(args.hooks).read_text(encoding="utf-8"))
        if isinstance(specs, list):
            install_custom_hooks(tracer, specs)

    mod_name, fn_name = _resolve_target(args.target)
    mod = importlib.import_module(mod_name)
    entry = getattr(mod, fn_name)

    sys.argv = [mod_name, *target_argv]
    runtime.run_main_and_finalize(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
