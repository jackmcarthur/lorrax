"""Shared self-auditing ``RUNTIME HEALTH`` receipt for all LORRAX drivers.

Pure-stdlib top-level imports (zero ``jax``, ``numpy``, ``scipy``, or ``h5py``
at import time) with guarded lazy telemetry queries so every driver report
(``ProductionReport`` and all subclasses including ``GWProductionReport``)
can emit the compact 5-row ``RUNTIME HEALTH`` block safely on complete,
refused, minimal, or mocked runs.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Mapping

from common.report_blocks import LABEL, WIDTH, kv_lines

_UNSET = object()

#: Tolerance multiplier on HBM budget self-audit (2% allocator noise tolerance).
_HBM_BUDGET_WARN_FACTOR = 1.02


def _clip_col(text: str, width: int) -> str:
    """Clip ``text`` to ``width`` characters with an ASCII ellipsis when needed."""
    s = str(text)
    return s if len(s) <= width else s[: max(1, width - 3)] + "..."


def _safe_nonneg_float(value) -> float:
    """Finite non-negative float coercion (returns 0.0 for None/invalid/non-positive)."""
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return v if (math.isfinite(v) and v > 0.0) else 0.0


def _count_events(value) -> int:
    """Coerce an event counter (int/float or sequence of event dicts) to a non-negative int."""
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        fv = float(value)
        return int(fv) if (math.isfinite(fv) and fv > 0.0) else 0
    try:
        return max(0, len(value))
    except TypeError:
        return 0


def _process_host_rss_peak_gb() -> float | None:
    """Read-only process host RSS high-water mark in decimal GB (VmHWM -> getrusage)."""
    rss_gb: float | None = None
    try:
        with open("/proc/self/status", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        val = float(parts[1]) * 1024.0 / 1e9
                        if math.isfinite(val) and val >= 0.0:
                            rss_gb = val
                    break
    except (OSError, ValueError):
        rss_gb = None
    if rss_gb is not None:
        return rss_gb
    try:
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        unit = 1.0 if sys.platform == "darwin" else 1024.0
        val = raw * unit / 1e9
        if math.isfinite(val) and val >= 0.0:
            return val
    except Exception:  # noqa: BLE001
        return None
    return None


def _normalize_health_timing_rows(records) -> list[dict]:
    """Normalize ``timing.records()`` lists or mock section-to-seconds dicts cleanly."""
    if records is None:
        return []
    raw_items = []
    if isinstance(records, Mapping):
        for k, v in records.items():
            name = str(k).strip()
            if not name:
                continue
            if isinstance(v, Mapping):
                entry = dict(v)
                entry.setdefault("name", name)
                raw_items.append(entry)
            else:
                raw_items.append({"name": name, "path": (name,), "inclusive": v})
    else:
        try:
            raw_items = list(records)
        except TypeError:
            return []
    rows: list[dict] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "") or "").strip()
        if not name:
            continue
        raw_path = item.get("path")
        if isinstance(raw_path, (list, tuple)) and raw_path:
            path = tuple(str(p) for p in raw_path)
        else:
            path = (name,)
        inc_raw = item.get("inclusive")
        if inc_raw is None:
            inc_raw = item.get("seconds", item.get("wall", 0.0))
        norm = {"name": name, "path": path, "inclusive": _safe_nonneg_float(inc_raw)}
        for mkey in (
            "peak_self",
            "peak_self_ranks",
            "peak",
            "peak_ranks",
            "host",
            "host_ranks",
            "host_peak",
            "host_peak_ranks",
        ):
            if mkey in item and item[mkey] is not None:
                norm[mkey] = item[mkey]
        rows.append(norm)
    return rows


def _outer_section_seconds(rows: list[dict], predicate) -> float:
    """Sum inclusive seconds of rows matching ``predicate``, excluding nested matches."""
    total_s = 0.0
    for r in rows:
        if not predicate(r["name"]):
            continue
        if any(predicate(str(parent)) for parent in r["path"][:-1]):
            continue
        total_s += r["inclusive"]
    return total_s


def _is_compile_timing_section(name: str) -> bool:
    """True for ``*.compile`` / ``*.compile.*`` timing sections (never ``compile_cache``)."""
    return name == "compile" or name.endswith(".compile") or ".compile." in name


def _max_bytes_from_rows(rows: list[dict], keys: tuple[str, ...]) -> float | None:
    """Largest finite non-negative byte value across ``rows`` for ``keys``."""
    best: float | None = None
    for r in rows:
        for k in keys:
            raw = r.get(k)
            if raw is None:
                continue
            if isinstance(raw, (list, tuple)):
                vals = raw
            elif hasattr(raw, "flat"):
                vals = raw.flat
            elif hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes, bytearray, Mapping)):
                vals = raw
            else:
                vals = (raw,)
            for v in vals:
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv >= 0.0:
                    best = fv if best is None else max(best, fv)
    return best


def _collect_ffi_demotions(cache_stats: Mapping | None) -> dict[str, str]:
    """Read-only snapshot of active FFI demotions from compile cache and ``ffi.fft``."""
    demoted: dict[str, str] = {}
    if isinstance(cache_stats, Mapping):
        raw_dem = cache_stats.get("demotions")
        if isinstance(raw_dem, Mapping):
            for k, v in raw_dem.items():
                key = str(k).strip()
                if key:
                    demoted[key] = str(v)
        elif isinstance(raw_dem, (list, tuple, set)):
            for item in raw_dem:
                key = str(item).strip()
                if key:
                    demoted[key] = key
    fft_mod = sys.modules.get("ffi.fft")
    if fft_mod is not None:
        try:
            mathdx_down = getattr(fft_mod, "_MATHDX_DOWN", ())
            if mathdx_down:
                if not any(k.lower() in ("kconv", "mathdx", "kconv(mathdx)") for k in demoted):
                    demoted["kconv"] = f"nvidia-mathdx -> XLA: {mathdx_down[0]}"
            kdft_down = getattr(fft_mod, "_KDFT_DOWN", ())
            if kdft_down:
                if not any(k.lower() in ("kconv", "kdft", "kconv(kdft)") for k in demoted):
                    kname = "kconv(kdft)" if "kconv" in demoted else "kconv"
                    demoted[kname] = f"kdft -> XLA: {kdft_down[0]}"
        except Exception:  # noqa: BLE001
            demoted = dict(demoted)
    return demoted


def _normalize_platform_tag(
    platform: str | None, runtime_facts: Mapping | None, decisions,
) -> str | None:
    """Resolve ``'CUDA'``, ``'ROCM'``, or ``'cpu'`` strictly from in-process facts."""
    raw = str(platform or "").strip()
    if not raw and isinstance(runtime_facts, Mapping):
        raw = str(runtime_facts.get("ffi_platform") or "").strip()
        if not raw:
            backend = str(runtime_facts.get("backend") or "").strip().lower()
            kind = str(runtime_facts.get("device_kind") or "").upper()
            if backend == "cpu":
                raw = "cpu"
            elif backend in ("cuda", "rocm"):
                raw = backend.upper()
            elif backend == "gpu":
                if "NVIDIA" in kind or "CUDA" in kind:
                    raw = "CUDA"
                elif "AMD" in kind or "ROCM" in kind or "MI2" in kind or "MI3" in kind:
                    raw = "ROCM"
    if not raw and decisions:
        for d in decisions:
            p = str(getattr(d, "platform", "") or "").strip()
            if p:
                raw = p
                break
    low = raw.lower()
    if low == "cuda":
        return "CUDA"
    if low == "rocm":
        return "ROCM"
    if low == "cpu":
        return "cpu"
    return None


def _short_route_token(tok: str) -> str:
    s = str(tok).strip()
    return (
        s.replace("distributed-face", "dist-face")
        .replace("local-batch", "local")
        .replace("host-staged-", "host-")
    )


def _format_ffi_routes_value(
    *,
    platform: str | None,
    demoted: Mapping[str, str],
    decisions,
    mem_routes,
    max_len: int,
) -> str:
    """Build a compact <= ``max_len`` summary of native FFI routes and demotion count."""
    n_dem = len(demoted)
    dem_keys = sorted(str(k) for k in demoted)
    dem_tail_full = (
        f"demotions: {n_dem} ({', '.join(dem_keys)})" if n_dem > 0 else "demotions: 0"
    )
    dem_tail_short = f"demotions: {n_dem}"

    low_keys = {k.lower() for k in dem_keys}
    kconv_dem = any(tok in k for k in low_keys for tok in ("kconv", "mathdx", "kdft"))
    ag_dem = any("active_gemm" in k for k in low_keys)

    kconv_val = (
        "XLA(demoted)"
        if kconv_dem
        else {"CUDA": "mathdx", "ROCM": "kdft", "cpu": "fftw"}.get(platform)
    )
    ag_val = (
        "XLA(demoted)"
        if ag_dem
        else {"CUDA": "device", "ROCM": "device", "cpu": "interval"}.get(platform)
    )

    trivial_dense = frozenset({
        "local", "local-batch", "replicated", "batch_reshard",
        "first", "scan", "backend_batched",
    })

    def _is_nontrivial_dense_la_route(tok: str) -> bool:
        rl = str(tok or "").strip().lower()
        if not rl or rl in trivial_dense:
            return False
        return (
            rl == "distributed-face"
            or rl == "distributed"
            or rl.startswith("distributed-")
            or rl.startswith("host-staged")
            or rl in {"cusolvermp", "scalapack", "elpa", "rocsolver"}
        )

    dense_seen: list[str] = []
    for d in decisions or ():
        r = str(getattr(d, "route", "") or "").strip()
        if r and r.lower() not in trivial_dense and r not in dense_seen:
            dense_seen.append(r)
    for row in mem_routes or ():
        if not isinstance(row, Mapping):
            continue
        site = str(row.get("site", "") or "").lower()
        r = str(row.get("route", "") or "").strip()
        if (
            "distrib_la" in site
            and _is_nontrivial_dense_la_route(r)
            and r not in dense_seen
        ):
            dense_seen.append(r)

    def _join_dense(items: list[str], *, compact: bool) -> str | None:
        if not items:
            return None
        mapped = [_short_route_token(x) if compact else x for x in items]
        mapped = list(dict.fromkeys(mapped))
        if len(mapped) <= 2:
            return "/".join(mapped)
        return "/".join(mapped[:2]) + f"+{len(mapped) - 2}"

    def _assemble(compact: bool, drop_ag: bool, tail: str) -> str:
        parts: list[str] = []
        if kconv_val:
            parts.append(f"kconv={kconv_val}")
        if ag_val and not drop_ag:
            parts.append(f"active_gemm={ag_val}")
        dla = _join_dense(dense_seen, compact=compact)
        if dla:
            parts.append(f"dense_la={dla}")
        if not parts:
            return f"routes: none recorded; {tail}"
        return ", ".join(parts) + "; " + tail

    for compact, drop_ag, tail in (
        (False, False, dem_tail_full),
        (True, False, dem_tail_full),
        (True, True, dem_tail_full),
        (True, True, dem_tail_short),
    ):
        cand = _assemble(compact, drop_ag, tail)
        if len(cand) <= max_len:
            return cand
    if len(dem_tail_short) <= max_len:
        avail = max_len - len(dem_tail_short) - 2
        if avail >= 8:
            prefix = _assemble(True, True, "").rstrip("; ").strip()
            return f"{_clip_col(prefix, avail)}; {dem_tail_short}"
        return dem_tail_short
    return _clip_col(dem_tail_short, max_len)


def _read_io_health_stats(io_stats: Mapping[str, int] | None) -> dict[str, int]:
    """Resolve ``io_stats`` from explicit dict or lazily from ``_rank_local_scratch``."""
    if io_stats is not None:
        if not isinstance(io_stats, Mapping):
            return {}
        out: dict[str, int] = {}
        for k, v in io_stats.items():
            out[str(k)] = int(_safe_nonneg_float(v))
        return out
    try:
        rls_mod = sys.modules.get("file_io._rank_local_scratch")
        if rls_mod is not None and hasattr(rls_mod, "io_health_stats"):
            raw = rls_mod.io_health_stats()
        else:
            from file_io._rank_local_scratch import io_health_stats

            raw = io_health_stats()
        if isinstance(raw, Mapping):
            return {str(k): int(_safe_nonneg_float(v)) for k, v in raw.items()}
    except Exception:  # noqa: BLE001
        return {}
    return {}


def runtime_health_lines(
    records=None,
    *,
    wall: float | None = None,
    device_peak_gb=_UNSET,
    budget_gb=_UNSET,
    host_peak_gb=_UNSET,
    runtime_facts: Mapping | None = None,
    cache_stats=_UNSET,
    demotions=_UNSET,
    routing_decisions=_UNSET,
    memory_routes=_UNSET,
    platform: str | None = None,
    io_stats: Mapping[str, int] | None = None,
) -> list[str]:
    """Build the compact 5-row ``RUNTIME HEALTH`` receipt strictly from in-process telemetry.

    Every line is formatted via :func:`common.report_blocks.kv_lines` and
    guaranteed ``<= WIDTH`` (92 columns).  All optional telemetry lookups are
    guarded so empty, minimal, or mock inputs never raise.
    """
    max_val = WIDTH - (LABEL + 2)
    rows = _normalize_health_timing_rows(records)
    wall_s = _safe_nonneg_float(wall)
    if wall_s <= 0.0 and rows:
        top_sum = sum(r["inclusive"] for r in rows if len(r["path"]) == 1)
        wall_s = top_sum if top_sum > 0.0 else max(r["inclusive"] for r in rows)

    # 1. Compile cache & FFI demotions + routes (all guarded, zero side effects)
    if cache_stats is _UNSET:
        try:
            from common.jax_compile_cache import compile_cache_stats

            cs = compile_cache_stats()
        except Exception:  # noqa: BLE001
            cs = None
    else:
        cs = cache_stats if isinstance(cache_stats, Mapping) else None

    if demotions is _UNSET:
        demoted = _collect_ffi_demotions(cs)
    elif isinstance(demotions, Mapping):
        demoted = {str(k).strip(): str(v) for k, v in demotions.items() if str(k).strip()}
    elif isinstance(demotions, (list, tuple, set)):
        demoted = {str(item).strip(): str(item).strip() for item in demotions if str(item).strip()}
    else:
        demoted = {}

    if routing_decisions is _UNSET:
        try:
            from distrib_la import Plan

            decisions = tuple(Plan.routing_decisions() or ())
        except Exception:  # noqa: BLE001
            decisions = ()
    else:
        decisions = tuple(routing_decisions or ())

    if memory_routes is _UNSET:
        try:
            from lxkit import memory as _lx_mem

            mem_routes = tuple(_lx_mem.routes() or ())
        except Exception:  # noqa: BLE001
            mem_routes = ()
    else:
        mem_routes = tuple(memory_routes or ())

    plat = _normalize_platform_tag(platform, runtime_facts, decisions)
    ffi_val = _format_ffi_routes_value(
        platform=plat,
        demoted=demoted,
        decisions=decisions,
        mem_routes=mem_routes,
        max_len=max_val,
    )

    # 2. IO / Async / H2D wait share, process-wide scratch R/W & fallbacks, and compile seconds
    #    (reconciled with XLA compile_secs)
    zstore_write_s = _outer_section_seconds(rows, lambda n: n == "zeta_fit.mubatch.zstore_write")
    gslot_read_s = _outer_section_seconds(rows, lambda n: n == "psi_G_store.gslot.read")
    host_stage0_s = _outer_section_seconds(rows, lambda n: n == "zeta_fit.mubatch.host_stage0")
    section_compile_s = _outer_section_seconds(rows, _is_compile_timing_section)
    if isinstance(cs, Mapping) and cs.get("compile_secs") is not None:
        cs_compile_s = _safe_nonneg_float(cs.get("compile_secs"))
        cs_compiles = int(_safe_nonneg_float(cs.get("compiles", cs.get("misses", 0))))
        if cs_compiles == 0 and cs_compile_s == 0.0 and section_compile_s < 5.0:
            compile_s = 0.0
        else:
            compile_s = max(cs_compile_s, section_compile_s)
    else:
        compile_s = section_compile_s

    stage1_s = _outer_section_seconds(rows, lambda n: n == "gw_jax.isdf")
    if stage1_s <= 0.0:
        stage1_s = _outer_section_seconds(
            rows,
            lambda n: (
                n in (
                    "gw_jax.zeta_fit_chunked",
                    "gw_jax.restart_zeta_backfill",
                    "gw_jax.restart_load",
                    "gw_jax.isdf_precompile",
                )
                or n.startswith(("gw_jax.zeta_fit_transverse", "gw_jax.V_q_compute"))
            ),
        )
    if stage1_s <= 0.0 and zstore_write_s > 0.0 and wall_s > 0.0:
        stage1_s = wall_s

    pct_wall = lambda sec: (100.0 * sec / wall_s) if wall_s > 0.0 else 0.0
    zw_wall_pct = pct_wall(zstore_write_s)
    gs_wall_pct = pct_wall(gslot_read_s)
    hs_wall_pct = pct_wall(host_stage0_s)
    comp_wall_pct = pct_wall(compile_s)
    zw_stg1_pct = (100.0 * zstore_write_s / stage1_s) if stage1_s > 0.0 else None

    io_d = _read_io_health_stats(io_stats)
    od_open_fb = int(io_d.get("o_direct_open_fallbacks", 0))
    od_einval_fb = int(io_d.get("o_direct_einval_fallbacks", 0))
    o_direct_fb = od_open_fb + od_einval_fb
    sfr_fb = int(io_d.get("sync_file_range_fallbacks", 0))
    contig_fb = int(io_d.get("contig_read_fallbacks", 0))
    total_io_fb = o_direct_fb + sfr_fb + contig_fb
    bytes_written = int(io_d.get("bytes_written", 0))
    bytes_read = int(io_d.get("bytes_read", 0))
    has_scratch_io = (bytes_written > 0) or (bytes_read > 0) or (total_io_fb > 0)
    has_gw_io_timers = (
        zstore_write_s > 0.0 or gslot_read_s > 0.0 or host_stage0_s > 0.0 or stage1_s > 0.0
    )

    zw_txt = (
        f"zstore_write {zw_wall_pct:.1f}% ({zw_stg1_pct:.1f}% Stg1)"
        if zw_stg1_pct is not None
        else f"zstore_write {zw_wall_pct:.1f}%"
    )
    gw_io_full = f"{zw_txt}, gslot.read {gs_wall_pct:.1f}%, host_stage0 {hs_wall_pct:.1f}%"
    if has_scratch_io:
        fb_word = "fallback" if total_io_fb == 1 else "fallbacks"
        scratch_txt = (
            f"scratch R/W {bytes_read / 1e9:.1f}/{bytes_written / 1e9:.1f} GB, "
            f"{total_io_fb} {fb_word}"
        )
        scratch_compact = (
            f"R/W {bytes_read / 1e9:.1f}/{bytes_written / 1e9:.1f}GB, {total_io_fb} fb"
        )
        if not has_gw_io_timers:
            io_val = scratch_txt
        else:
            zw_short = (
                f"zstore {zw_wall_pct:.1f}% ({zw_stg1_pct:.0f}% S1)"
                if zw_stg1_pct is not None
                else f"zstore {zw_wall_pct:.1f}%"
            )
            candidates = (
                f"{gw_io_full}; {scratch_txt}",
                f"{zw_short}, gslot {gs_wall_pct:.1f}%; {scratch_txt}",
                f"{zw_short}; {scratch_txt}",
                f"{zw_short}; {scratch_compact}",
            )
            io_val = next((c for c in candidates if len(c) <= max_val), candidates[-1])
    else:
        io_val = gw_io_full
        if len(io_val) > max_val and zw_stg1_pct is not None:
            io_val = (
                f"zstore_write {zw_wall_pct:.1f}% ({zw_stg1_pct:.1f}% S1), "
                f"gslot.read {gs_wall_pct:.1f}%, host_stage0 {hs_wall_pct:.1f}%"
            )
    if len(io_val) > max_val:
        io_val = _clip_col(io_val, max_val)

    # 3. Compile hygiene (timing *.compile + common.jax_compile_cache stats)
    n_pub_err = 0
    n_hit_div = 0
    if isinstance(cs, Mapping):
        c_hits = int(_safe_nonneg_float(cs.get("hits", 0)))
        c_misses = int(_safe_nonneg_float(cs.get("compiles", cs.get("misses", 0))))
        n_pub_err = _count_events(cs.get("publish_errors"))
        n_hit_div = _count_events(cs.get("hit_divergence_events"))
        raw_entries = cs.get("entries")
        if raw_entries is None and cs.get("keys") is not None:
            try:
                raw_entries = len(cs["keys"])
            except TypeError:
                raw_entries = None
        c_entries = int(_safe_nonneg_float(raw_entries)) if raw_entries is not None else None
        if cs.get("enabled") is False and c_hits == 0 and c_misses == 0 and not c_entries:
            cache_txt = "cache: disabled"
        else:
            c_parts = [f"{c_hits} hits", f"{c_misses} misses"]
            if c_entries is not None:
                c_parts.append(f"{c_entries} entries")
            cache_txt = "cache: " + ", ".join(c_parts)
    else:
        cache_txt = "cache: n/a"

    compile_val = f"{compile_s:.1f}s ({comp_wall_pct:.1f}% wall); {cache_txt}"
    if len(compile_val) > max_val:
        compile_val = f"{compile_s:.1f}s ({comp_wall_pct:.1f}%); {cache_txt}"
    if len(compile_val) > max_val:
        compile_val = _clip_col(compile_val, max_val)

    # 4. Memory integrity (peak device HBM vs budget + host RSS peak)
    if device_peak_gb is _UNSET:
        dev_b = _max_bytes_from_rows(rows, ("peak_self_ranks", "peak_self", "peak_ranks", "peak"))
        dev_gb = (dev_b / 1e9) if dev_b is not None else None
    elif device_peak_gb is None:
        dev_gb = None
    else:
        try:
            _dg = float(device_peak_gb)
            dev_gb = _dg if (math.isfinite(_dg) and _dg >= 0.0) else None
        except (TypeError, ValueError):
            dev_gb = None

    if budget_gb is _UNSET:
        bud_gb: float | None = None
        try:
            from lxkit import memory as _lx_mem

            b_val = _safe_nonneg_float(_lx_mem.run().get("budget", 0.0))
            if b_val > 0.0:
                bud_gb = b_val / 1e9
        except Exception:  # noqa: BLE001
            bud_gb = None
        if bud_gb is None and isinstance(runtime_facts, Mapping):
            dev_mem = runtime_facts.get("device_memory")
            if isinstance(dev_mem, Mapping):
                b_val = _safe_nonneg_float(dev_mem.get("budget", 0.0))
                if b_val > 0.0:
                    bud_gb = b_val / 1e9
    elif budget_gb is None:
        bud_gb = None
    else:
        _bg = _safe_nonneg_float(budget_gb)
        bud_gb = _bg if _bg > 0.0 else None

    if host_peak_gb is _UNSET:
        host_b = _max_bytes_from_rows(rows, ("host_ranks", "host_peak_ranks", "host", "host_peak"))
        host_gb = (host_b / 1e9) if host_b is not None else _process_host_rss_peak_gb()
    elif host_peak_gb is None:
        host_gb = None
    else:
        try:
            _hg = float(host_peak_gb)
            host_gb = _hg if (math.isfinite(_hg) and _hg >= 0.0) else None
        except (TypeError, ValueError):
            host_gb = None

    if dev_gb is not None and bud_gb is not None:
        hbm_pct = 100.0 * dev_gb / bud_gb
        dev_txt = f"HBM {dev_gb:.2f}/{bud_gb:.2f} GB ({hbm_pct:.0f}%)"
    elif dev_gb is not None:
        dev_txt = f"HBM {dev_gb:.2f} GB"
    elif bud_gb is not None:
        dev_txt = f"HBM n/a (budget {bud_gb:.2f} GB)"
    else:
        dev_txt = "HBM n/a"
    host_txt = f"host RSS peak {host_gb:.2f} GB" if host_gb is not None else "host RSS peak n/a"
    mem_val = f"{dev_txt}, {host_txt}"
    if len(mem_val) > max_val:
        mem_val = _clip_col(mem_val, max_val)

    # 5. One-line HEALTH verdict
    flags_full: list[str] = []
    flags_compact: list[str] = []
    n_dem = len(demoted)
    if n_dem > 0:
        plural = "s" if n_dem != 1 else ""
        names = ", ".join(sorted(demoted))
        flags_full.append(f"{n_dem} FFI demotion{plural}: {names}")
        flags_compact.append(f"{n_dem} FFI demotion{plural}")
    if compile_s > 60.0 and wall_s > 0.0 and (compile_s / wall_s) > 0.25:
        flags_full.append(f"compile {compile_s:.1f}s/{comp_wall_pct:.0f}% wall")
        flags_compact.append(f"compile {compile_s:.0f}s/{comp_wall_pct:.0f}%")
    if zw_stg1_pct is not None and zw_stg1_pct > 30.0:
        flags_full.append(f"zstore_write {zw_stg1_pct:.0f}% Stg1")
        flags_compact.append(f"zstore_write {zw_stg1_pct:.0f}% S1")
    if dev_gb is not None and bud_gb is not None and dev_gb > _HBM_BUDGET_WARN_FACTOR * bud_gb:
        flags_full.append(
            f"HBM {dev_gb:.2f}>{bud_gb:.2f}GB ({100.0 * dev_gb / bud_gb:.0f}% budget)"
        )
        flags_compact.append("HBM>budget")
    if o_direct_fb > 0:
        flags_full.append(f"{o_direct_fb} O_DIRECT fallback(s)")
        flags_compact.append(f"{o_direct_fb} O_DIRECT fb")
    if sfr_fb > 0:
        flags_full.append(f"{sfr_fb} sync_file_range fallback(s)")
        flags_compact.append(f"{sfr_fb} sfr fb")
    if contig_fb > 0:
        flags_full.append(f"{contig_fb} contig-read fallback(s)")
        flags_compact.append(f"{contig_fb} contig fb")
    if n_pub_err > 0:
        flags_full.append(f"{n_pub_err} cache publish error(s)")
        flags_compact.append(f"{n_pub_err} cache pub err")
    if n_hit_div > 0:
        flags_full.append(f"{n_hit_div} cache hit divergence(s)")
        flags_compact.append(f"{n_hit_div} cache div")

    if not flags_full:
        verdict = "OK (0 FFI demotions, 0 async/compile warnings)"
    else:
        verdict = f"WARN ({', '.join(flags_full)})"
        if len(verdict) > max_val:
            verdict = f"WARN ({', '.join(flags_compact)})"
        if len(verdict) > max_val:
            verdict = _clip_col(verdict[:-1], max_val - 1) + ")"

    return kv_lines([
        ("FFI & routes", ffi_val),
        ("IO / H2D wait", io_val),
        ("compile", compile_val),
        ("memory", mem_val),
        ("HEALTH", verdict),
    ])


__all__ = [
    "_UNSET",
    "_clip_col",
    "_collect_ffi_demotions",
    "_format_ffi_routes_value",
    "_is_compile_timing_section",
    "_max_bytes_from_rows",
    "_normalize_health_timing_rows",
    "_normalize_platform_tag",
    "_outer_section_seconds",
    "_process_host_rss_peak_gb",
    "_safe_nonneg_float",
    "_short_route_token",
    "runtime_health_lines",
]
