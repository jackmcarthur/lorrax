"""Startup refusal for a JAX/JAXLIB stack outside its platform's window.

This is the in-process backstop for the package constraints and the tracked
``tools/require_jax.py`` launch preflight.  All three must agree (the
preflight reads its windows from this file).  It checks
both JAX and JAXLIB after backend initialization but before the first physics
``jit``, then checks the private-API shapes used by the persistent compile
cache.  There is no unsupported-version escape hatch: production and developer
driver invocations run the same contract: final public releases in
:data:`SUPPORTED_WINDOWS`, the 0.12 series on every leg and exactly 0.9.1
also on ROCm. Development, alpha, beta and release-candidate builds refuse.

The stricter policy was restored on 2026-08-25 after a staged CUDA-12/JAX-0.7
launcher survived an earlier environment consolidation.  The window moved
from 0.9 to 0.12 on 2026-10-23 (the 0.12 column below); ROCm kept 0.9.1
by owner decision on 2026-10-24.  Historical
measurements of 0.5/0.7/0.9 remain useful below only as negative controls for
the API-shape gate.

Why a version-number check ALONE would be the wrong instrument
--------------------------------------------------------------
Two measured facts make the version string untrustworthy as the sole evidence:

1. **The string need not describe the API.**  NVIDIA date-stamps its
   source-built containers.  ``0.5.3.dev20260806`` was stamped the same day
   0.9.1 shipped, so a naive ``>=`` on the stamp is meaningless; the honest
   reading is ``jax.version.__version_info__ == (0, 5, 3)`` with
   ``_release_version is None``, i.e. a dev build off the 0.5.3 line.
2. **What actually breaks is arity, not the number.**
   ``common/jax_compile_cache.py`` wraps four ``jax._src`` entry points (the
   cache lookup, the compile request, the backend compile and
   ``ExecuteReplicated.__init__``) and, at P > 1, rebinds
   ``ArrayImpl._multi_slice`` and replaces two cache-key hashes
   (``cache_key._hash_serialized_compile_options`` and
   ``cache_key._hash_accelerator_config``).
   Two of them changed shape between the two generations, so the patched
   function is called with the wrong number of arguments and the run dies on
   its FIRST ``jit`` compile (measured; see :data:`REQUIRED_PRIVATE_PARAMS`).

So the gate asserts BOTH: the declared support window, *and* the specific
private-API shapes the tree is written against.  A future container that
reports a blessed version but carries a different ``jax._src`` still refuses.

Where this sits in the startup order
------------------------------------
:func:`enforce` is called from ``runtime.initialize_communicator_stack`` as
step 5b — after ``bootstrap()``, whose last act is the first ``jax.devices()``
(so the backend exists and ``jax._src`` is fully populated), and before
``prepare_mesh``, which performs the first ``jit``.  Same position and same
reason as ``ffi.gate.Gate.enforce`` one step later: refuse before anything
compiles, never in the middle of a run.  It costs one ``inspect.signature``
per hook.

Why the private-surface checks remain
-------------------------------------
The first version gate was wired in 2026-08-06 after four compatibility shims
were removed from ``common/jax_compile_cache.py``.  The old 0.5 and 0.7
measurements below are retained as negative controls: they prove that a
version-stamped but API-incompatible build is rejected before compilation.
They no longer define a supported production lane; only
:data:`SUPPORTED_WINDOWS` does.

WHY IT LIVES IN ``runtime/`` — moved from ``common/`` 2026-08-06
----------------------------------------------------------------
This module is a **startup fact collector**, and its only caller in ``src/``
is ``runtime.initialize_communicator_stack`` (step 5b, above).  It landed in
``common/`` on ``agent/jax-070-land``, where the layer map's default put it at
**L1 — physics** — the most permissive level in the tree — and ``runtime``
(L3) then had to reach *up* into it.  That import was written
function-locally, which made the direction invisible in the file header
without making it legal: ``tools/lint/test_layering.py`` reports lazy edges too.

The fix is the one this tree already made for the same shape, and recorded as
numbered request **R9** (``docs/architecture/layers.md`` §7, and the LAYERING
NOTE at ``runtime/__init__.py``'s allocator corroboration): the startup facts
``runtime`` needs become a **sibling module inside** ``runtime/``, so the
direction is right by construction rather than by exception.  ``runtime.
xla_memory`` moved out of ``gw/gw_config.py`` for exactly this reason.

The move also removes the *reason* the import had to be lazy, which is worth
stating because it is a property of the packages, not a style preference:
``src/common/__init__.py`` re-exports from ``.meta`` and ``.wfn_transforms``
at package scope, and both import ``jax``.  So ``from common.jax_support
import enforce`` — at ANY point in a file — pulls jax in through
``common/__init__.py``, and ``runtime`` is the one module in the tree that
must be importable *before* jax reads its environment.

(The third package-scope importer used to be ``.cholesky_2d``; the
distrib_la replumb deleted it and its re-export block, and the conclusion
above is unchanged because it never rested on that one module — ``import
common`` still imports jax, and ``tools/lint/test_layering.py`` is what keeps
that from being a claim nobody re-checks.)  This module itself
imports only the standard library at module scope (jax is imported inside
:func:`describe` and ``importlib`` inside the two private probes), so as
``runtime.jax_support`` it can be — and now is — imported at ``runtime``'s
module scope with no jax anywhere in the chain.
"""
from __future__ import annotations

import re
import sys
import time
from typing import Any

__all__ = [
    "JaxSupportError",
    "describe",
    "enforce",
    "check_version",
    "check_gpu_packages",
    "window_leg",
    "in_window",
    "release_version_info",
    "check_private_params",
    "check_private_symbols",
    "has_local_cpu_device",
    "jit_debug_callback_safe",
    "jit_debug_callback",
    "probe_lru_cache_internals",
    "probe_cache_write_signature",
]

# --------------------------------------------------------------------------
# The declared support windows.  ONE table, keyed by platform leg (the
# lxkit.LEGS keys), and it is what pyproject.toml's specifiers are the union
# of.  Widening a row is a decision that should show up in a diff.
#
# Owner decision 2026-10-24: "Allow a per-platform JAX window (0.12 on CUDA,
# 0.9.1 still accepted on ROCm)".  0.12.0.1 is the locked release on every
# leg; the 0.12 series leaves patch upgrades possible while refusing 0.11 and
# 0.13.  ROCm also accepts exactly 0.9.1, the validated Frontier stack
# (jax_rocm7_plugin 0.9.1+rocm7.14.1, config/frontier/constraints.txt).
#
# The leg is the one the startup configures (lxkit.startup_gpu_leg, the same
# reader as runtime._gpu_leg's XLA flags and allocator): JAX_PLATFORMS's first
# entry when it names a device leg, else the installed jaxlib GPU plugin's leg,
# else "cpu".  A forced-CPU process in the Frontier venv is therefore keyed
# ROCM: the window describes the installed stack, not the backend one test
# picked.  tools/require_jax.py reads this table.
# --------------------------------------------------------------------------
_SERIES_012 = ((0, 12, 0), (0, 13, 0))
_ROCM_091 = ((0, 9, 1), (0, 9, 2))
SUPPORTED_WINDOWS: dict[str, tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]] = {
    "cpu": (_SERIES_012,),
    "CUDA": (_SERIES_012,),
    "ROCM": (_SERIES_012, _ROCM_091),
}

# --------------------------------------------------------------------------
# The private-API shapes this tree is WRITTEN AGAINST.
#
# Measured 2026-08-06 on both legs (JID 56389339 / Frontera job 7890771), and
# re-measured the same day by importing jax._src inside FOUR container tags on
# a Perlmutter A100 (JID 56405158) — which corrected two rows:
#
#   hook                              0.5.3   0.7.0   0.7.2   0.9.0   0.9.1   0.12.0.1
#   --------------------------------  ------  ------  ------  ------  -----   --------
#   _hash_accelerator_config          3       2       2       2       2       2
#   _hash_serialized_compile_options  3       3       3       3       3       3
#   get_executable_and_time           3       4       4       4       4       5‡
#   is_executable_in_cache            2       2       2       2       2       2
#   backend_compile_and_load          ABSENT  pres.   pres.   pres.   pres.   pres.
#   compilation_cache_check_contents  ABSENT  ABSENT  ABSENT  ABSENT  pres.†  pres.
#   VerificationCache                 ABSENT  ABSENT  ABSENT  ABSENT  pres.†  pres.
#
#   † the 0.9.1 column is the Frontera venv, measured earlier and NOT
#     re-measured here.  Every container column IS re-measured, and the
#     containers are what the GPU leg runs.
#   ‡ 0.12.0.1 is the PyPI wheel, measured on the WSL CPU box 2026-10-23
#     (the 0.9.1 PyPI wheel, measured beside it, matches the 0.9.1 column).
#     ``get_executable_and_time`` gained a fifth parameter, ``host_callbacks``,
#     which ``compiler._cache_read`` passes positionally.  In the same release
#     ``compiler._cache_write`` stopped refusing modules with host callbacks,
#     so such programs now persist (measured: an ``io_callback`` jit hits from
#     a fresh process and its callback runs).  Every other name in
#     REQUIRED_PRIVATE_PARAMS below is unchanged from 0.9.1.
#
# The ``backend_compile_and_load`` ABSENT is why the try/except around
# ``_install_compile_counter`` degrades SILENTLY on the 0.5.3 GPU leg: the
# counter never installs, so the compile-storm telemetry the docs promise is
# simply not collected, with no announcement.
#
# The last two rows are the correction, and they are why this gate could not
# be wired: see :data:`REQUIRED_PRIVATE_SYMBOLS`.
#
# READ THE 0.7.0 AND 0.9.1 COLUMNS TOGETHER: they are identical on every row
# except the two verification symbols.  That is what made it possible to
# delete four of ``jax_compile_cache``'s five compatibility shims — and it is
# what makes this table load-bearing rather than documentary.  Each entry
# below is now the ONLY thing checking a condition that used to have an
# in-line shim:
#
#   _hash_accelerator_config    2  <- was shim 1 (0.5.3 passed a 3rd arg)
#   get_executable_and_time     4  <- was shims 2 AND 5.  The 4th parameter is
#                                     ``executable_devices``; without it a
#                                     peer CANNOT bind a cached executable to
#                                     its own devices, so a shared cache dir
#                                     at P>1 makes rank 1 name rank 0's entry,
#                                     fetch it and die loading it (measured,
#                                     2 GPUs, rc 70).  That whole degradation
#                                     branch is gone; this row is its
#                                     replacement, and it refuses at startup
#                                     instead of degrading mid-run.
#   backend_compile_and_load       <- was shim 4, in REQUIRED_PRIVATE_SYMBOLS
#
# So do not "simplify" this dict by dropping rows whose arity happens to match
# on the two stacks you can reach today.  Matching is the point; the row is
# what turns a future mismatch into a named refusal rather than a TypeError on
# the first jit.
# --------------------------------------------------------------------------
#
# The table holds parameter NAMES, not counts: the counter reads the module
# and the host callbacks by position and by keyword, so a rename or a swap of
# equal arity is as fatal as a new parameter.  A trailing "..." matches a
# prefix.  The second field is what the patch arms.  ``cache`` rows refuse at
# every P.  ``agreement`` (the compile counter that runs the cross-rank
# compile agreement) and ``fit-gate`` (the device-fit gate) refuse at P > 1,
# where they are the protection against a rank-divergent compile hanging the
# mesh, and warn at P = 1, where they only count.
REQUIRED_PRIVATE_PARAMS: dict[tuple[str, str], tuple[tuple[str, ...], str]] = {
    ("jax._src.cache_key", "_hash_accelerator_config"):
        (("hash_obj", "accelerators"), "cache"),
    ("jax._src.cache_key", "_hash_serialized_compile_options"):
        (("hash_obj", "compile_options_obj", "strip_device_assignment"), "cache"),
    ("jax._src.compilation_cache", "get_executable_and_time"):
        (("cache_key", "compile_options", "backend", "executable_devices",
          "host_callbacks"), "cache"),
    ("jax._src.compilation_cache", "is_executable_in_cache"):
        (("backend", "cache_key"), "cache"),
    ("jax._src.compiler", "compile_or_get_cached"):
        (("backend", "computation", "devices", "compile_options", "host_callbacks",
          "executable_devices", "pgle_profiler"), "agreement"),
    ("jax._src.compiler", "backend_compile_and_load"):
        (("backend", "module", "executable_devices", "options", "host_callbacks"),
         "agreement"),
    ("jax._src.interpreters.pxla", "ExecuteReplicated.__init__"):
        (("self", "xla_executable", "name", "backend", "..."), "fit-gate"),
}

#: Rows of :data:`REQUIRED_PRIVATE_PARAMS` that differ on an older series a
#: :data:`SUPPORTED_WINDOWS` row still accepts, by ``(major, minor)``.  0.9.1
#: (ROCm): ``get_executable_and_time`` has no ``host_callbacks`` (the column
#: above); the observation patch forwards ``*args``, so both shapes work.
PRIVATE_PARAMS_BY_SERIES: dict[tuple[int, int], dict] = {
    (0, 9): {
        ("jax._src.compilation_cache", "get_executable_and_time"):
            (("cache_key", "compile_options", "backend", "executable_devices"), "cache"),
    },
}


def required_private_params(version_info: tuple[int, ...]) -> dict:
    """:data:`REQUIRED_PRIVATE_PARAMS` with the running series' rows applied."""
    return {**REQUIRED_PRIVATE_PARAMS,
            **PRIVATE_PARAMS_BY_SERIES.get(tuple(version_info[:2]), {})}

#: Private symbols that must merely EXIST for the compile-cache patches to
#: resolve at call time.  Absence here is the silent class, so it refuses too.
#:
#: This list used to also demand ``compilation_cache.VerificationCache`` and
#: ``config.compilation_cache_check_contents``.  Both are REMOVED, because
#: neither exists on any NVIDIA JAX container at any tag — MEASURED
#: 2026-08-06 on 0.5.3, 0.7.0, 0.7.2 and 0.9.0, absent on all four, including
#: the 0.9 container that the table above was previously read as promising.
#: A gate is only teeth if something can pass it: demanding a symbol no
#: reachable image provides would have made :func:`enforce` refuse EVERY run
#: the moment it was wired, on a stack that is otherwise fine.  That is worse
#: than the silence it was written to replace, because it would have been read
#: as "this JAX is unsupported" rather than "this check is unsatisfiable".
#:
#: ``common/jax_compile_cache.py`` reads both symbols with ``getattr(...,
#: None)`` and skips content verification when they are absent, which is
#: byte-for-byte what JAX's own ``get_file_cache`` does — so their absence is
#: not a defect to refuse over.  If a future JAX does ship them, add them back
#: as a measured capability, not as an inference from a version number.
REQUIRED_PRIVATE_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("jax._src.compiler", "backend_compile_and_load"),
    ("jax._src.api", "clean_up"),
    ("jax._src.distributed", "global_state"),
)

RULE_UNSUPPORTED_VERSION = "jax-support.version"
RULE_PRIVATE_ARITY = "jax-support.private-arity"
RULE_PRIVATE_MISSING = "jax-support.private-missing"

_DOC = "docs/installation/index.md"


class JaxSupportError(RuntimeError):
    """Raised at startup when the running JAX is not the one we are written for."""


def _refuse(rule: str, got: str, want: str, fix: str) -> None:
    """The standard LORRAX refusal — every field mandatory, same as ffi.gate."""
    raise JaxSupportError(
        "\n"
        f"+{'-' * 78}+\n"
        f"| REFUSED: {rule}\n"
        f"+{'-' * 78}+\n"
        f"| got   {got}\n"
        f"| want  {want}\n"
        f"| fix   {fix}\n"
        f"| doc   {_DOC}\n"
        f"+{'-' * 78}+"
    )


def _fmt(v: tuple[int, ...]) -> str:
    return ".".join(str(x) for x in v)


def _public_release(version: str) -> str | None:
    """Final public version, retaining post releases and ignoring vendor tags."""
    parts = str(version).split("+")
    if (len(parts) > 2 or not re.fullmatch(r"\d+(?:\.\d+)+(?:\.post\d+)?", parts[0])
            or (len(parts) == 2 and not re.fullmatch(
                r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", parts[1]))):
        return None
    return parts[0]


def release_version_info(version: str) -> tuple[int, ...]:
    """Final release tuple, or empty for a development/prerelease/invalid version."""
    public = _public_release(version)
    if public is None:
        return ()
    return tuple(int(v) for v in public.split(".post", 1)[0].split("."))


def describe() -> dict[str, Any]:
    """Everything needed to identify this JAX/JAXLIB pair."""
    import jax
    import jaxlib
    import jax.version as jv

    return {
        "version": jax.__version__,
        "version_info": tuple(getattr(jv, "__version_info__", ())),
        "release_version": getattr(jv, "_release_version", None),
        "is_dev_build": getattr(jv, "_release_version", None) is None,
        "file": jax.__file__,
        "jaxlib_version": jaxlib.__version__,
        "jaxlib_version_info": release_version_info(jaxlib.__version__),
        "jaxlib_file": jaxlib.__file__,
        "shard_map_top_level": hasattr(jax, "shard_map"),
    }


def window_leg(*, plugin_names=None) -> str:
    """The :data:`SUPPORTED_WINDOWS` key of this process: the leg the startup
    configures (:func:`lxkit.startup_gpu_leg`), else ``"cpu"``."""
    from lxkit import startup_gpu_leg
    leg = startup_gpu_leg(plugin_names=plugin_names)
    return leg.key if leg is not None else "cpu"


def in_window(version_info: tuple[int, ...], leg: str) -> bool:
    """Whether a release tuple lies in one of ``leg``'s windows."""
    vi = tuple(version_info)[:3]
    return any(lo <= vi < hi for lo, hi in SUPPORTED_WINDOWS[leg])


def describe_window(leg: str) -> str:
    """``leg``'s windows as text, e.g. ``">= 0.12.0, < 0.13.0 or == 0.9.1"``."""
    def one(lo, hi):
        if len(lo) == 3 and hi == lo[:2] + (lo[2] + 1,):
            return f"== {_fmt(lo)}"
        return f">= {_fmt(lo)}, < {_fmt(hi)}"
    return " or ".join(one(lo, hi) for lo, hi in SUPPORTED_WINDOWS[leg])


_DIST_INFO_INDEX: dict[tuple[str, ...], dict[str, str]] = {}
_PKG_VERSION_CACHE: dict[tuple[str, tuple[str, ...]], str | None] = {}
_KV_GPU_PKGS_CACHE: dict[tuple[str, tuple[str, ...]], dict[str, str | None]] = {}


def _canonical_dist_name(name: str) -> str:
    return "-".join(p for p in name.lower().replace("_", "-").replace(".", "-").split("-") if p)


def _scan_dist_info_paths(paths: tuple[str, ...]) -> dict[str, str]:
    """Single-pass ``os.scandir`` index ``canonical_name -> dist-info dir`` over ``sys.path``."""
    cached = _DIST_INFO_INDEX.get(paths)
    if cached is not None:
        return cached
    import os
    index: dict[str, str] = {}
    for base in paths:
        if not base:
            continue
        try:
            with os.scandir(base) as it:
                for entry in it:
                    ename = entry.name
                    if not ename.endswith(".dist-info"):
                        continue
                    dist_part, sep, _ = ename[:-10].rpartition("-")
                    if not sep or not dist_part:
                        continue
                    key = _canonical_dist_name(dist_part)
                    if key not in index:
                        index[key] = entry.path
        except OSError:
            continue
    if len(_DIST_INFO_INDEX) >= 4:
        _DIST_INFO_INDEX.clear()
    _DIST_INFO_INDEX[paths] = index
    return index


def _read_dist_info_version(dist_info_dir: str) -> str | None:
    import os
    meta_path = os.path.join(dist_info_dir, "METADATA")
    try:
        with open(meta_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("Version:"):
                    return line.partition(":")[2].strip() or None
                if not line.strip():
                    break
    except OSError:
        pass
    base = os.path.basename(dist_info_dir)
    if base.endswith(".dist-info"):
        _, sep, ver = base[:-10].rpartition("-")
        if sep and ver:
            return ver
    return None


def _monkeypatched_metadata_version():
    """Return monkeypatched ``importlib.metadata.version`` callable if tests patched it, else None."""
    md = sys.modules.get("importlib.metadata")
    if md is None:
        return None
    ver_fn = getattr(md, "version", None)
    if ver_fn is None:
        return None
    if (
        getattr(ver_fn, "__module__", "") != "importlib.metadata"
        or getattr(ver_fn, "__qualname__", "") != "version"
    ):
        return ver_fn
    return None


def _pkg_version_cached(name: str) -> str | None:
    """Memoized wheel version lookup without CFS ``importlib.metadata`` walks."""
    paths = tuple(sys.path)
    key = (name, paths)
    if key in _PKG_VERSION_CACHE:
        return _PKG_VERSION_CACHE[key]
    index = _scan_dist_info_paths(paths)
    dist_dir = index.get(_canonical_dist_name(name))
    ver = _read_dist_info_version(dist_dir) if dist_dir is not None else None
    if len(_PKG_VERSION_CACHE) >= 32:
        _PKG_VERSION_CACHE.clear()
    _PKG_VERSION_CACHE[key] = ver
    return ver


_KV_WAIT_HEARTBEAT_MS = 60_000


def _is_kv_wait_timeout(exc: BaseException) -> bool:
    text = str(exc).upper()
    return (isinstance(exc, TimeoutError) or "DEADLINE" in text
            or "TIMED OUT" in text or "TIMEOUT" in text)


def _kv_wait_bytes(
    client,
    key: str,
    timeout_ms: int = 0,
    *,
    what: str,
    rank: int | str = "?",
    heartbeat_ms: int = _KV_WAIT_HEARTBEAT_MS,
) -> bytes:
    """Wait for a KV bytes key in heartbeat chunks (``timeout_ms <= 0`` = unbounded)."""
    started = time.monotonic()
    chunk_cap = max(1, int(heartbeat_ms))
    while True:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        chunk_ms = chunk_cap
        if timeout_ms > 0:
            chunk_ms = min(chunk_ms, int(timeout_ms) - elapsed_ms)
            if chunk_ms <= 0:
                raise TimeoutError(
                    f"{what}: not within {timeout_ms / 1000:g} seconds")
        try:
            return client.blocking_key_value_get_bytes(key, max(1, chunk_ms))
        except Exception as exc:                              # noqa: BLE001
            elapsed_ms = int((time.monotonic() - started) * 1000)
            if not _is_kv_wait_timeout(exc):
                raise
            if timeout_ms > 0 and elapsed_ms >= timeout_ms:
                raise TimeoutError(
                    f"{what}: not within {timeout_ms / 1000:g} seconds") from exc
            print(
                f"  [host control] [rank={rank} key={key}] still waiting for {what} "
                f"({elapsed_ms / 1000:.0f} s elapsed)",
                file=sys.stderr, flush=True,
            )


def _resolve_gpu_package_versions(
    names: tuple[str, ...],
    *,
    timeout_ms: int = 0,
) -> dict[str, str | None]:
    """Resolve versions for ``names`` via rank-0 KV broadcast (when distributed) or cached dist-info."""
    patched = _monkeypatched_metadata_version()
    if patched is not None:
        out: dict[str, str | None] = {}
        for name in names:
            try:
                out[name] = patched(name)
            except Exception:                                 # noqa: BLE001
                out[name] = None
        return out

    # When JAX distributed is live, scan .dist-info ONCE on rank 0 and broadcast
    # over the coordination KV store so peers do ZERO CFS site-packages walks.
    jax_mod = sys.modules.get("jax")
    dist_mod = sys.modules.get("jax._src.distributed")
    if jax_mod is not None and dist_mod is not None:
        try:
            n_proc = int(jax_mod.process_count())
            client = getattr(getattr(dist_mod, "global_state", None), "client", None)
            if n_proc > 1 and client is not None:
                import hashlib
                import json
                proc_idx = int(jax_mod.process_index())
                ckey = (sys.prefix, names)
                hit = _KV_GPU_PKGS_CACHE.get(ckey)
                if hit is not None:
                    return dict(hit)
                digest = hashlib.sha256("|".join(names).encode("utf-8")).hexdigest()[:16]
                kv_key = f"lorrax/jax_support/gpu_pkgs/v1/{digest}"
                if proc_idx == 0:
                    try:
                        vers = {name: _pkg_version_cached(name) for name in names}
                        payload = json.dumps(
                            {"prefix": sys.prefix, "versions": vers},
                            separators=(",", ":"),
                        ).encode("utf-8")
                        client.key_value_set_bytes(kv_key, payload)
                        _KV_GPU_PKGS_CACHE[ckey] = vers
                        return dict(vers)
                    except Exception:                         # noqa: BLE001
                        try:
                            client.key_value_set_bytes(kv_key, b"ERR")
                        except Exception:                     # noqa: BLE001
                            pass
                else:
                    raw = _kv_wait_bytes(
                        client, kv_key, int(timeout_ms),
                        what="gpu package versions broadcast",
                        rank=proc_idx,
                    )
                    if raw and raw != b"ERR":
                        doc = json.loads(raw.decode("utf-8"))
                        if (
                            isinstance(doc, dict)
                            and doc.get("prefix") == sys.prefix
                            and isinstance(doc.get("versions"), dict)
                        ):
                            vers = {
                                name: (doc["versions"].get(name)
                                       if isinstance(doc["versions"].get(name), str) else None)
                                for name in names
                            }
                            _KV_GPU_PKGS_CACHE[ckey] = vers
                            return dict(vers)
        except Exception:                                     # noqa: BLE001
            pass

    return {name: _pkg_version_cached(name) for name in names}


def _in_memory_pkg_version(name: str) -> str | None:
    """Return ``__version__`` from an already-imported module without disk/metadata I/O."""
    mod = sys.modules.get(name.replace("-", "_"))
    if mod is None:
        return None
    ver = getattr(mod, "__version__", None)
    if isinstance(ver, str) and ver.strip():
        return ver.strip()
    return None


def check_gpu_packages(jaxlib_version: str, plugin_prefix: str, plugin_names) -> list[str]:
    """Check the selected leg's plugin/PJRT wheel releases without importing them.

    ``plugin_prefix`` is the existing leg's ``jax_plugin_prefix`` (empty for
    CPU). All installed majors of that leg must be complete pairs matching
    JAXLIB's public version, including its patch components; only a ``+local``
    vendor suffix is ignored. A forced-CPU process in a GPU environment still
    checks that environment's selected leg.
    """
    if not plugin_prefix:
        return []

    families = sorted({"jax-" + name.removeprefix("xla_") for name in plugin_names
                       if re.fullmatch(re.escape(plugin_prefix) + r"\d+", name)})
    expected = _public_release(jaxlib_version)
    problems = []
    if expected is None:
        problems.append(f"jaxlib {jaxlib_version!r} is not a final public release")
    if not families:
        return problems + [f"{plugin_prefix} plugin/PJRT namespace is not installed"]
    pkg_names = tuple(
        f"{family}-{component}"
        for family in families
        for component in ("plugin", "pjrt")
    )
    versions: dict[str, str | None] = {}
    if _monkeypatched_metadata_version() is None:
        missing: list[str] = []
        for name in pkg_names:
            ver = _in_memory_pkg_version(name)
            if ver is not None:
                versions[name] = ver
            else:
                missing.append(name)
        if missing:
            versions.update(_resolve_gpu_package_versions(tuple(missing)))
    else:
        versions = _resolve_gpu_package_versions(pkg_names)
    for name in pkg_names:
        version = versions.get(name)
        if version is None:
            problems.append(f"{name} is not installed")
            continue
        if expected is None or _public_release(version) != expected:
            problems.append(f"{name} version {version!r}; want jaxlib public version {jaxlib_version!r}")
    return problems


def check_version(leg: str | None = None, *, plugin_names=None) -> list[str]:
    """Return a list of refusal-reason strings (empty when supported) for the
    window of ``leg`` (default :func:`window_leg`)."""
    from lxkit import LEGS, installed_plugin_names
    plugin_names = installed_plugin_names() if plugin_names is None else plugin_names
    leg = window_leg(plugin_names=plugin_names) if leg is None else leg
    info = describe()
    problems: list[str] = []
    for package, vi, version, path in (
        ("jax", tuple(info.get("version_info", ()))[:3],
         info.get("version"), info.get("file")),
        ("jaxlib", tuple(info.get("jaxlib_version_info", ()))[:3],
         info.get("jaxlib_version"), info.get("jaxlib_file")),
    ):
        if not release_version_info(version):
            problems.append(f"{package} {version!r} is not a final public release")
        elif not vi:
            problems.append(
                f"{package} has no parseable version tuple "
                f"(version string {version!r})")
        elif not in_window(vi, leg):
            problems.append(
                f"{package} {version} (version_info={vi}) from {path}")
    if info.get("is_dev_build", False):
        problems.append(f"jax {info['version']!r} declares a development build")
    if not problems and info["version_info"][:2] != info["jaxlib_version_info"][:2]:
        problems.append(f"jax {info['version']} and jaxlib {info['jaxlib_version']} "
                        f"are different series")
    problems.extend(check_gpu_packages(info["jaxlib_version"], LEGS[leg].jax_plugin_prefix, plugin_names))
    return problems


def check_private_params() -> list[tuple[str, str]]:
    """Verify the ``jax._src`` signatures this tree monkeypatches.

    Returns ``(what the patch arms, problem)`` pairs, empty when every
    signature is the one in :data:`REQUIRED_PRIVATE_PARAMS` (with the running
    series' :data:`PRIVATE_PARAMS_BY_SERIES` rows).
    """
    import importlib
    import inspect

    problems: list[tuple[str, str]] = []
    rows = required_private_params(tuple(describe().get("version_info", ())))
    for (modname, attr), (want, arms) in rows.items():
        try:
            fn = importlib.import_module(modname)
            for part in attr.split("."):
                fn = getattr(fn, part)
        except Exception as exc:  # noqa: BLE001
            problems.append((arms, f"{modname}.{attr} is ABSENT ({type(exc).__name__})"))
            continue
        try:
            got = tuple(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            continue  # not introspectable; not evidence of a mismatch
        prefix = want[-1] == "..."
        if (got[:len(want) - 1] if prefix else got) != (want[:-1] if prefix else want):
            problems.append((arms, f"{modname}.{attr} has parameters {got}, this "
                                   f"tree patches it as {want}"))
    return problems


def check_private_symbols() -> list[str]:
    """Verify privates that must merely exist. Returns problems."""
    import importlib

    problems: list[str] = []
    for modname, attr in REQUIRED_PRIVATE_SYMBOLS:
        try:
            mod = importlib.import_module(modname)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{modname} is not importable ({type(exc).__name__})")
            continue
        if not hasattr(mod, attr):
            problems.append(f"{modname}.{attr} is ABSENT")
    return problems


def enforce(*, announce=None) -> None:
    """Refuse at startup if the running JAX is not the one this tree targets.

    Call once, from ``runtime.initialize_communicator_stack``, right beside
    ``ffi.gate`` enforcement.  ``announce`` is an optional rank-0 print hook.

    ``announce`` is retained for call-signature stability; unsupported
    versions are never downgraded or silenced.
    """
    import jax

    from lxkit import installed_plugin_names
    plugin_names = installed_plugin_names()
    leg = window_leg(plugin_names=plugin_names)
    version_problems = check_version(leg, plugin_names=plugin_names)
    param_problems = check_private_params()
    symbol_problems = check_private_symbols()
    # The one caller runs this after ``jax.distributed.initialize``
    # (``runtime.bootstrap``), so the count is the job's world.
    try:
        n_proc = int(jax.process_count())
    except Exception:  # noqa: BLE001
        n_proc = 1
    # At P = 1 the compile agreement and the device-fit gate guard nothing
    # a refusal would protect; they warn and the run continues.
    soft = [(arms, why) for arms, why in param_problems
            if n_proc == 1 and arms != "cache"]
    for arms, why in soft:
        print(f"WARNING [{RULE_PRIVATE_ARITY}] the {arms} patch will not install: "
              f"{why}", file=sys.stderr, flush=True)
    arity_problems = [f"{why} (arms the {arms})" for arms, why in param_problems
                      if (arms, why) not in soft]
    all_problems = version_problems + arity_problems + symbol_problems

    if not all_problems:
        return

    if version_problems:
        _refuse(
            RULE_UNSUPPORTED_VERSION,
            got="; ".join(version_problems),
            want=f"jax and jaxlib of one series, {describe_window(leg)}, on the "
                 f"{leg} leg, with GPU plugin/PJRT public versions matching jaxlib "
                 f"(tools/require_jax.py checks the same contract)",
            fix="install matching jax and jaxlib 0.12.x packages (uv sync from "
                "this checkout's lock); on Perlmutter, a base module built from "
                "that lock; on Frontier, the venv of config/frontier/constraints.txt",
        )
    if symbol_problems:
        _refuse(
            RULE_PRIVATE_MISSING,
            got="; ".join(symbol_problems),
            want="the jax._src symbols common/jax_compile_cache.py resolves at "
                 "call time",
            fix="use the certified JAX/JAXLIB 0.12 environment whose private "
                "surface matches this tree",
        )
    _refuse(
        RULE_PRIVATE_ARITY,
        got="; ".join(arity_problems),
        want="the jax._src signatures common/jax_compile_cache.py patches "
             "against (see REQUIRED_PRIVATE_PARAMS); at P > 1 the compile "
             "agreement and the device-fit gate keep a rank-divergent "
             "compile from hanging the mesh",
        fix="use the certified JAX/JAXLIB 0.12 environment; the compile-cache "
            "patches cannot safely run against this private surface",
    )


# --------------------------------------------------------------------------
# Version/CPU-aware host callbacks & optional compile-cache private probes
# --------------------------------------------------------------------------

_CACHE_WRITE_BASE_PARAMS: tuple[str, ...] = (
    "cache_key",
    "compile_time_secs",
    "module_name",
    "backend",
    "executable",
)
_CACHE_WRITE_SUPPORTED_SIGNATURES: tuple[tuple[str, ...], ...] = (
    _CACHE_WRITE_BASE_PARAMS,
    _CACHE_WRITE_BASE_PARAMS + ("host_callbacks",),
)
_PUT_EXEC_BASE_PARAMS: tuple[str, ...] = (
    "cache_key",
    "module_name",
    "executable",
    "backend",
    "compile_time",
)


def has_local_cpu_device() -> bool:
    """True iff JAX exposes at least one local CPU device for host callbacks."""
    try:
        import jax
        return bool(jax.local_devices(backend="cpu"))
    except Exception:                                      # noqa: BLE001
        return False


def jit_debug_callback_safe(*, allow_non_cacheable: bool = False) -> bool:
    """True iff host callbacks inside ``jax.jit`` are safe and persistent-cache-compatible.

    Host callbacks (``jax.debug.callback``, ``io_callback``) require a local CPU
    device to stage inputs on; without one (e.g. ``JAX_PLATFORMS=rocm`` without
    ``cpu``), JAX raises ``RuntimeError: ... failed to find a local CPU device``.
    On non-CPU, non-CUDA accelerators (ROCm) running JAX ``< 0.10`` (such as
    Frontier's JAX 0.9.1), host callbacks also prevent ``compiler._cache_write``
    from persisting executables, so diagnostic/progress callbacks are skipped
    unless ``allow_non_cacheable=True``.
    """
    if not has_local_cpu_device():
        return False
    if allow_non_cacheable:
        return True
    try:
        import jax
        from lxkit import device_vendor

        if str(jax.default_backend()).lower() == "cpu":
            return True
        local = jax.local_devices()
        vendor = device_vendor(local[0]) if local else "cpu"
        if vendor in ("cpu", "cuda"):
            return True
        vi = tuple(describe().get("version_info", ()))
        return vi >= (0, 10)
    except Exception:                                      # noqa: BLE001
        return False


def jit_debug_callback(fn, *args, ordered: bool = False, **kwargs) -> bool:
    """Stage ``jax.debug.callback`` when :func:`jit_debug_callback_safe`, else no-op cleanly."""
    if not jit_debug_callback_safe():
        return False
    import jax
    jax.debug.callback(fn, *args, ordered=ordered, **kwargs)
    return True


def probe_lru_cache_internals(*, lru_mod=None) -> tuple[bool, str]:
    """Probe ``jax._src.lru_cache.LRUCache`` private internals before atomic-put patching.

    Returns ``(True, "ok")`` when ``LRUCache`` exposes the expected ``put(self, key, value)``
    and ``_evict_if_needed(..., additional_size=...)`` surface, else ``(False, reason)``
    so callers degrade cleanly to stock ``LRUCache.put``.
    """
    import importlib
    import inspect

    if lru_mod is None:
        try:
            lru_mod = importlib.import_module("jax._src.lru_cache")
        except Exception as exc:                           # noqa: BLE001
            return False, f"jax._src.lru_cache unavailable ({type(exc).__name__}: {exc})"
    cls = getattr(lru_mod, "LRUCache", None)
    if not isinstance(cls, type):
        return False, "jax._src.lru_cache.LRUCache is missing"
    orig_put = getattr(cls, "_lorrax_atomic_put_orig", None) or getattr(cls, "put", None)
    if not callable(orig_put):
        return False, "LRUCache.put is missing"
    try:
        put_params = tuple(inspect.signature(orig_put).parameters)
    except (TypeError, ValueError) as exc:
        return False, f"LRUCache.put signature unreadable ({exc})"
    if put_params not in (("self", "key", "value"), ("self", "key", "val")):
        return False, f"LRUCache.put has unexpected parameters {put_params!r}"
    evict_fn = getattr(cls, "_evict_if_needed", None)
    if not callable(evict_fn):
        return False, "LRUCache._evict_if_needed is missing"
    try:
        evict_sig = inspect.signature(evict_fn)
    except (TypeError, ValueError) as exc:
        return False, f"LRUCache._evict_if_needed signature unreadable ({exc})"
    has_add_sz = (
        "additional_size" in evict_sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in evict_sig.parameters.values())
    )
    if not has_add_sz:
        return False, (
            f"LRUCache._evict_if_needed lacks additional_size parameter "
            f"({tuple(evict_sig.parameters)!r})"
        )
    init_fn = getattr(cls, "__init__", None)
    if callable(init_fn):
        try:
            src = inspect.getsource(init_fn)
        except (OSError, TypeError):
            src = None
        if src is not None:
            for attr in ("self.path", "self.eviction_enabled"):
                if attr not in src:
                    return False, f"LRUCache.__init__ does not initialize {attr}"
    return True, "ok"


def probe_cache_write_signature(
    *, compiler_mod=None, cc_mod=None, config_mod=None,
) -> tuple[bool, str]:
    """Probe ``jax._src.compiler._cache_write`` and ``put_executable_and_time`` signatures.

    Supports both JAX 0.12 (5-arg ``_cache_write``) and JAX 0.9.1 (6-arg with
    ``host_callbacks``). Returns ``(False, reason)`` on any incompatible private surface
    so node-local writer patching degrades gracefully to process-0-only writes.
    """
    import importlib
    import inspect

    if compiler_mod is None:
        try:
            compiler_mod = importlib.import_module("jax._src.compiler")
        except Exception as exc:                           # noqa: BLE001
            return False, f"jax._src.compiler unavailable ({type(exc).__name__}: {exc})"
    if cc_mod is None:
        try:
            cc_mod = importlib.import_module("jax._src.compilation_cache")
        except Exception as exc:                           # noqa: BLE001
            return False, f"jax._src.compilation_cache unavailable ({type(exc).__name__}: {exc})"
    if config_mod is None:
        try:
            config_mod = importlib.import_module("jax._src.config")
        except Exception as exc:                           # noqa: BLE001
            return False, f"jax._src.config unavailable ({type(exc).__name__}: {exc})"

    orig_write = getattr(compiler_mod, "_lorrax_node_local_writer_orig", None) or getattr(
        compiler_mod, "_cache_write", None
    )
    if not callable(orig_write):
        return False, "jax._src.compiler._cache_write is missing"
    try:
        write_params = tuple(inspect.signature(orig_write).parameters)
    except (TypeError, ValueError) as exc:
        return False, f"_cache_write signature unreadable ({exc})"
    if write_params not in _CACHE_WRITE_SUPPORTED_SIGNATURES:
        return False, f"_cache_write has unsupported parameters {write_params!r}"

    put_fn = getattr(cc_mod, "put_executable_and_time", None)
    if not callable(put_fn):
        return False, "jax._src.compilation_cache.put_executable_and_time is missing"
    try:
        put_params = tuple(inspect.signature(put_fn).parameters)
    except (TypeError, ValueError) as exc:
        return False, f"put_executable_and_time signature unreadable ({exc})"
    if put_params[:5] != _PUT_EXEC_BASE_PARAMS:
        return False, f"put_executable_and_time has unexpected parameters {put_params!r}"

    min_time_cfg = getattr(config_mod, "persistent_cache_min_compile_time_secs", None)
    if min_time_cfg is None or not hasattr(min_time_cfg, "value"):
        return False, "jax._src.config.persistent_cache_min_compile_time_secs.value is missing"
    return True, "ok"
