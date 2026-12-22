#!/usr/bin/env python3
"""True hardware-PMU roofline & timeline analyzer for ``rocprofv3`` on Frontier MI250X (``gfx90a``).

Pure Python stdlib + ``sqlite3`` only (zero JAX / NumPy / pandas dependencies; safe
on login nodes and constrained VMs).

Parses ``rocprofv3`` SQLite databases (``*_results.db`` / ``rocpd_*`` tables) and/or
CSV counter outputs collected with the 3-pass ``gfx90a`` PMU set:

- **Pass 1 (Compute):**
    ``SQ_INSTS_VALU_MFMA_MOPS_F64``  -> ``512 * val`` FLOPs (MFMA FP64 TF/s vs ``47.9 TF/s`` 1-GCD peak)
    ``SQ_INSTS_VALU_ADD_F64``, ``SQ_INSTS_VALU_MUL_F64``, ``SQ_INSTS_VALU_FMA_F64``
                                     -> ``64 * (ADD + MUL + 2 * FMA)`` FLOPs (VALU FP64 TF/s vs ``23.9 TF/s`` peak)
- **Pass 2 (Memory):**
    ``FETCH_SIZE`` (``* 1024 B``), ``WRITE_SIZE`` (``* 1024 B``)
                                     -> HBM2e read / write / total GB/s & ``% of 1,638.4 GB/s``
- **Pass 3 (Cache & Occupancy):**
    ``TCC_HIT``, ``TCC_MISS``        -> L2 hit rate ``%``
    ``GRBM_GUI_ACTIVE``, ``SQ_WAVES``, ``MeanOccupancyPerCU`` (and kernel VGPR/AGPR/LDS metadata)

Also parses kernel dispatches, memory copies, and ROCTX regions to compute exact
**interval-union** GPU-busy %, DMA %, and per-ROCTX-stage breakdowns in JSON + Markdown.

Examples:
    # Emit the clean 3-pass gfx90a counter file for rocprofv3 -i:
    python3 tools/rocprof_analyze.py --emit-pmc-input gfx90a_roofline_pmc.txt

    # Analyze rocprofv3 SQLite database + CSV counter files:
    python3 tools/rocprof_analyze.py \\
        --db ./rocprof_out/out_results.db \\
        --csv ./rocprof_out/out_counter_collection.csv \\
        --out-json roofline.json --out-md roofline.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

#: AMD MI250X 1-GCD (gfx90a, 110 CUs @ 1.70 GHz) hardware peaks.
MI250X_1GCD_MFMA_FP64_TFLOPS = 47.9
MI250X_1GCD_VALU_FP64_TFLOPS = 23.9
MI250X_1GCD_HBM_GB_S = 1638.4

#: Clean 3-pass gfx90a hardware PMU input template for ``rocprofv3 -i <pmc.txt>``.
GFX90A_PMC_INPUT_TEXT = """\
# 3-pass AMD MI250X (gfx90a) hardware PMU roofline counters for `rocprofv3 -i <file>`
# Pass 1: FP64 Compute (MFMA matrix core = 512 FLOPs/MOP; VALU = 64 FLOPs/inst, FMA=128)
pmc: SQ_INSTS_VALU_MFMA_MOPS_F64 SQ_INSTS_VALU_ADD_F64 SQ_INSTS_VALU_MUL_F64 SQ_INSTS_VALU_FMA_F64
# Pass 2: HBM2e Memory Traffic (FETCH_SIZE & WRITE_SIZE in 1024-byte units)
pmc: FETCH_SIZE WRITE_SIZE
# Pass 3: L2 Cache & Occupancy
pmc: TCC_HIT TCC_MISS GRBM_GUI_ACTIVE SQ_WAVES
"""

#: Non-deprecated 3-pass YAML input for ROCm 7.x ``rocprofv3 -i <pmc.yaml>``.
GFX90A_PMC_YAML_TEXT = """\
# 3-pass AMD MI250X (gfx90a) hardware PMU roofline counters for `rocprofv3 -i <file.yaml>`
jobs:
  - pmc:
      - SQ_INSTS_VALU_MFMA_MOPS_F64
      - SQ_INSTS_VALU_ADD_F64
      - SQ_INSTS_VALU_MUL_F64
      - SQ_INSTS_VALU_FMA_F64
  - pmc:
      - FETCH_SIZE
      - WRITE_SIZE
  - pmc:
      - TCC_HIT
      - TCC_MISS
      - GRBM_GUI_ACTIVE
      - SQ_WAVES
"""

#: Non-deprecated 3-pass JSON structure for ROCm 7.x ``rocprofv3 -i <pmc.json>``.
GFX90A_PMC_JSON_JOBS: dict[str, Any] = {
    "jobs": [
        {"pmc": ["SQ_INSTS_VALU_MFMA_MOPS_F64", "SQ_INSTS_VALU_ADD_F64", "SQ_INSTS_VALU_MUL_F64", "SQ_INSTS_VALU_FMA_F64"]},
        {"pmc": ["FETCH_SIZE", "WRITE_SIZE"]},
        {"pmc": ["TCC_HIT", "TCC_MISS", "GRBM_GUI_ACTIVE", "SQ_WAVES"]},
    ]
}

_COUNTER_ALIASES: dict[str, str] = {
    "SQ_INSTS_VALU_MFMA_MOPS_F64": "SQ_INSTS_VALU_MFMA_MOPS_F64",
    "SQ_INSTS_VALU_ADD_F64": "SQ_INSTS_VALU_ADD_F64",
    "SQ_INSTS_VALU_MUL_F64": "SQ_INSTS_VALU_MUL_F64",
    "SQ_INSTS_VALU_FMA_F64": "SQ_INSTS_VALU_FMA_F64",
    "FETCH_SIZE": "FETCH_SIZE",
    "WRITE_SIZE": "WRITE_SIZE",
    "TCC_HIT": "TCC_HIT",
    "TCC_HIT_sum": "TCC_HIT",
    "TCC_MISS": "TCC_MISS",
    "TCC_MISS_sum": "TCC_MISS",
    "GRBM_GUI_ACTIVE": "GRBM_GUI_ACTIVE",
    "SQ_WAVES": "SQ_WAVES",
    "MeanOccupancyPerCU": "MeanOccupancyPerCU",
    "MEAN_OCCUPANCY_PER_CU": "MeanOccupancyPerCU",
}


def emit_pmc_input(path: str | Path) -> Path:
    """Write the 3-pass ``gfx90a`` ``rocprofv3 -i`` counter file to ``path``.

    Emits non-deprecated YAML for ``.yaml``/``.yml``, JSON for ``.json``, and
    the legacy ``pmc:`` text format for ``.txt`` or other suffixes.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suf = out.suffix.lower()
    if suf in (".yaml", ".yml"):
        out.write_text(GFX90A_PMC_YAML_TEXT, encoding="utf-8")
    elif suf == ".json":
        out.write_text(json.dumps(GFX90A_PMC_JSON_JOBS, indent=2) + "\n", encoding="utf-8")
    else:
        out.write_text(GFX90A_PMC_INPUT_TEXT, encoding="utf-8")
    return out


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> int:
    """Exact union duration of half-open ``[start, end)`` intervals (never double-counts overlaps)."""
    clean = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not clean:
        return 0
    total = 0
    cur_s, cur_e = clean[0]
    for s, e in clean[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def merge_intervals_by_source(
    intervals_by_src: dict[Any, Iterable[tuple[int, int]]],
) -> int:
    """Exact union duration summed independently per trace source ``src_idx``.

    Prevents cross-pass / cross-file interval overlap when multi-pass traces use
    per-pass relative timestamps or separate clock epochs.
    """
    return sum(merge_intervals(ivs) for ivs in intervals_by_src.values())


def _canon_kernel_name(name: str) -> str:
    """Canonicalize a ROCm/HSA kernel name across SQLite (``foo.kd`` / ``foo [clone .kd]``) and CSV."""
    s = str(name or "").strip()
    if s.endswith(" [clone .kd]"):
        s = s[: -len(" [clone .kd]")]
    elif s.endswith(".kd"):
        s = s[:-3]
    return s


def _clip_intervals(
    intervals: Sequence[tuple[int, int]], lo: int, hi: int
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        if e <= lo or s >= hi:
            continue
        cs = lo if s < lo else s
        ce = hi if e > hi else e
        if ce > cs:
            out.append((cs, ce))
    return out


def _canon_counter_name(name: str) -> str:
    raw = str(name or "").strip()
    if raw in _COUNTER_ALIASES:
        return _COUNTER_ALIASES[raw]
    upper = raw.upper()
    if upper in _COUNTER_ALIASES:
        return _COUNTER_ALIASES[upper]
    return raw


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _find_table(tables: Sequence[str], prefixes: Sequence[str]) -> str | None:
    by_lower = {t.lower(): t for t in tables}
    for pref in prefixes:
        p = pref.lower()
        if p in by_lower:
            return by_lower[p]
    for pref in prefixes:
        p = pref.lower()
        for low, orig in sorted(by_lower.items()):
            if low.startswith(p + "_") or low.startswith(p):
                return orig
    return None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    cur = conn.execute(f'PRAGMA table_info("{table}")')
    return {str(row[1]) for row in cur.fetchall()}


def _pick_col(cols: set[str], candidates: Sequence[str]) -> str | None:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in cols:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _load_string_map(conn: sqlite3.Connection, tables: Sequence[str]) -> dict[int, str]:
    tbl = _find_table(tables, ("rocpd_string", "strings"))
    if not tbl:
        return {}
    cols = _table_columns(conn, tbl)
    id_col = _pick_col(cols, ("id", "string_id"))
    val_col = _pick_col(cols, ("string", "value", "text", "name"))
    if not id_col or not val_col:
        return {}
    out: dict[int, str] = {}
    for sid, txt in conn.execute(f'SELECT "{id_col}", "{val_col}" FROM "{tbl}"'):
        if sid is not None and txt is not None:
            out[int(sid)] = str(txt)
    return out


def _resolve_str(val: Any, string_map: dict[int, str], default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, str):
        if val.isdigit() and int(val) in string_map:
            return string_map[int(val)]
        return val
    if isinstance(val, int) and val in string_map:
        return string_map[val]
    return str(val)


def compute_kernel_metrics(
    *,
    name: str,
    calls: int,
    total_dur_ns: int,
    counters: dict[str, float],
    counter_dur_ns: dict[str, int] | None = None,
    resources: dict[str, Any] | None = None,
    peak_mfma_tflops: float = MI250X_1GCD_MFMA_FP64_TFLOPS,
    peak_vec_tflops: float = MI250X_1GCD_VALU_FP64_TFLOPS,
    peak_hbm_gb_s: float = MI250X_1GCD_HBM_GB_S,
) -> dict[str, Any]:
    """Compute true hardware PMU roofline metrics from summed ``gfx90a`` counters.

    When multi-pass PMC collections are ingested, ``counter_dur_ns`` maps each
    counter name to the exact sum of durations of the dispatches that measured
    that counter, preventing multi-pass duration inflation (e.g. 3x underreport
    when dividing 1-pass counters by 3-pass summed dispatch durations).
    """
    base_dur_s = float(total_dur_ns) * 1e-9
    c = {k: float(v) for k, v in counters.items()}
    cdur = counter_dur_ns or {}

    def _dur_s_for(*names: str) -> float:
        durs = [int(cdur[n]) for n in names if n in cdur and int(cdur[n]) > 0]
        if durs:
            # All counters in one pass share the same measured dispatches; use max to be safe.
            return float(max(durs)) * 1e-9
        return base_dur_s

    mops_f64 = c.get("SQ_INSTS_VALU_MFMA_MOPS_F64")
    add_f64 = c.get("SQ_INSTS_VALU_ADD_F64")
    mul_f64 = c.get("SQ_INSTS_VALU_MUL_F64")
    fma_f64 = c.get("SQ_INSTS_VALU_FMA_F64")

    mfma_flops = (512.0 * mops_f64) if mops_f64 is not None else None
    has_valu = any(v is not None for v in (add_f64, mul_f64, fma_f64))
    valu_flops = (
        64.0 * ((add_f64 or 0.0) + (mul_f64 or 0.0) + 2.0 * (fma_f64 or 0.0))
        if has_valu else None
    )
    total_flops = (
        (mfma_flops or 0.0) + (valu_flops or 0.0)
        if (mfma_flops is not None or valu_flops is not None)
        else None
    )

    mfma_dur_s = _dur_s_for("SQ_INSTS_VALU_MFMA_MOPS_F64")
    valu_dur_s = _dur_s_for("SQ_INSTS_VALU_ADD_F64", "SQ_INSTS_VALU_MUL_F64", "SQ_INSTS_VALU_FMA_F64")
    compute_dur_s = _dur_s_for(
        "SQ_INSTS_VALU_MFMA_MOPS_F64",
        "SQ_INSTS_VALU_ADD_F64",
        "SQ_INSTS_VALU_MUL_F64",
        "SQ_INSTS_VALU_FMA_F64",
    )
    mfma_tflops = (mfma_flops / 1e12) / mfma_dur_s if (mfma_flops is not None and mfma_dur_s > 0) else None
    valu_tflops = (valu_flops / 1e12) / valu_dur_s if (valu_flops is not None and valu_dur_s > 0) else None
    total_tflops = (total_flops / 1e12) / compute_dur_s if (total_flops is not None and compute_dur_s > 0) else None

    fetch_kb = c.get("FETCH_SIZE")
    write_kb = c.get("WRITE_SIZE")
    hbm_read_bytes = (fetch_kb * 1024.0) if fetch_kb is not None else None
    hbm_write_bytes = (write_kb * 1024.0) if write_kb is not None else None
    has_hbm = (hbm_read_bytes is not None or hbm_write_bytes is not None)
    hbm_total_bytes = (
        (hbm_read_bytes or 0.0) + (hbm_write_bytes or 0.0) if has_hbm else None
    )
    read_dur_s = _dur_s_for("FETCH_SIZE")
    write_dur_s = _dur_s_for("WRITE_SIZE")
    hbm_dur_s = _dur_s_for("FETCH_SIZE", "WRITE_SIZE")
    hbm_read_gb_s = (hbm_read_bytes / 1e9) / read_dur_s if (hbm_read_bytes is not None and read_dur_s > 0) else None
    hbm_write_gb_s = (hbm_write_bytes / 1e9) / write_dur_s if (hbm_write_bytes is not None and write_dur_s > 0) else None
    hbm_total_gb_s = (hbm_total_bytes / 1e9) / hbm_dur_s if (hbm_total_bytes is not None and hbm_dur_s > 0) else None

    tcc_hit = c.get("TCC_HIT")
    tcc_miss = c.get("TCC_MISS")
    l2_hit_pct = None
    if tcc_hit is not None or tcc_miss is not None:
        denom = (tcc_hit or 0.0) + (tcc_miss or 0.0)
        if denom > 0:
            l2_hit_pct = 100.0 * (tcc_hit or 0.0) / denom

    arith_intensity = (
        total_flops / hbm_total_bytes
        if (total_flops is not None and hbm_total_bytes is not None and hbm_total_bytes > 0)
        else None
    )

    rec: dict[str, Any] = {
        "name": name,
        "calls": int(calls),
        "total_dur_ns": int(total_dur_ns),
        "total_dur_ms": total_dur_ns * 1e-6,
        "mean_dur_us": (total_dur_ns / calls) * 1e-3 if calls > 0 else 0.0,
        "mfma_fp64_flops": mfma_flops,
        "valu_fp64_flops": valu_flops,
        "total_fp64_flops": total_flops,
        "mfma_fp64_tflops": mfma_tflops,
        "mfma_peak_pct": (100.0 * mfma_tflops / peak_mfma_tflops) if (mfma_tflops is not None and peak_mfma_tflops > 0) else None,
        "valu_fp64_tflops": valu_tflops,
        "valu_peak_pct": (100.0 * valu_tflops / peak_vec_tflops) if (valu_tflops is not None and peak_vec_tflops > 0) else None,
        "total_fp64_tflops": total_tflops,
        "hbm_read_bytes": hbm_read_bytes,
        "hbm_write_bytes": hbm_write_bytes,
        "hbm_total_bytes": hbm_total_bytes,
        "hbm_read_gb_s": hbm_read_gb_s,
        "hbm_write_gb_s": hbm_write_gb_s,
        "hbm_total_gb_s": hbm_total_gb_s,
        "hbm_peak_pct": (100.0 * hbm_total_gb_s / peak_hbm_gb_s) if (hbm_total_gb_s is not None and peak_hbm_gb_s > 0) else None,
        "arith_intensity_flop_per_byte": arith_intensity,
        "l2_hit_pct": l2_hit_pct,
        "grbm_gui_active": c.get("GRBM_GUI_ACTIVE"),
        "sq_waves": c.get("SQ_WAVES"),
        "mean_occupancy_per_cu": c.get("MeanOccupancyPerCU"),
        "raw_counters": c,
    }
    if resources:
        rec["resources"] = dict(resources)
    return rec


def _new_state() -> dict[str, Any]:
    return {
        "dispatches": [],             # list[dict(id, name, start, end, src_idx)]
        "dma_intervals": [],          # list[tuple[int, int, int]] (start, end, src_idx)
        "regions": [],                # list[tuple[str, int, int, int]] (name, start, end, src_idx)
        "kernel_counters": {},        # name -> {counter_name -> float}
        "kernel_counter_dur_ns": {},  # name -> {counter_name -> int}
        "sqlite_counter_keys": set(), # set[(kernel_name, counter_name)] from SQLite
        "has_sqlite_dispatches": False,
        "source_spans": [],           # list[tuple[int, int]] per ingested source
        "kernel_resources": {},       # name -> dict(vgpr, agpr, sgpr, lds_bytes, workgroup_size)
        "sources": [],
    }


def _ingest_sqlite(path: Path, state: dict[str, Any]) -> None:
    src_idx = len(state["sources"])
    src_pts: list[int] = []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        ]
        string_map = _load_string_map(conn, tables)

        # Kernel metadata table (rocpd_info_kernel, rocpd_info_kernel_symbol, etc.)
        kernel_info_by_id: dict[int, tuple[str, dict[str, Any]]] = {}
        kinfo_tbl = _find_table(
            tables, ("rocpd_info_kernel", "rocpd_info_kernel_symbol", "rocpd_kernel_info")
        )
        if kinfo_tbl:
            cols = _table_columns(conn, kinfo_tbl)
            id_c = _pick_col(cols, ("id", "kernel_id", "symbol_id", "kernel_symbol_id"))
            name_c = _pick_col(
                cols,
                ("name", "kernel_name", "KernelName", "display_name", "symbol_name", "name_id"),
            )
            vgpr_c = _pick_col(cols, ("vgpr_count", "arch_vgpr_count", "vgpr"))
            agpr_c = _pick_col(cols, ("accum_vgpr_count", "agpr_count", "agpr"))
            sgpr_c = _pick_col(cols, ("sgpr_count", "sgpr"))
            lds_c = _pick_col(cols, ("group_segment_size", "lds_size", "static_lds_size"))
            scratch_c = _pick_col(cols, ("private_segment_size", "scratch_size", "scratch_bytes"))
            wg_c = _pick_col(cols, ("workgroup_size", "workgroup_size_x"))
            if id_c and name_c:
                sel = [id_c, name_c] + [c for c in (vgpr_c, agpr_c, sgpr_c, lds_c, scratch_c, wg_c) if c]
                q = "SELECT " + ", ".join(f'"{c}"' for c in sel) + f' FROM "{kinfo_tbl}"'
                for row in conn.execute(q):
                    kid = _safe_int(row[0])
                    if kid is None:
                        continue
                    kname = _canon_kernel_name(
                        _resolve_str(row[1], string_map, default=f"kernel_{kid}")
                    ) or f"kernel_{kid}"
                    res: dict[str, Any] = {}
                    idx = 2
                    for label, col in (
                        ("vgpr", vgpr_c),
                        ("agpr", agpr_c),
                        ("sgpr", sgpr_c),
                        ("lds_bytes", lds_c),
                        ("scratch_bytes", scratch_c),
                        ("workgroup_size", wg_c),
                    ):
                        if col:
                            val = _safe_int(row[idx])
                            if val is not None:
                                res[label] = val
                            idx += 1
                    kernel_info_by_id[kid] = (kname, res)
                    if res:
                        state["kernel_resources"].setdefault(kname, {}).update(res)

        # Kernel dispatches — index by BOTH event_id (rocprofiler-sdk FK) and id/dispatch_id!
        dispatch_by_event_id: dict[int, tuple[str, int]] = {}
        dispatch_by_id: dict[int, tuple[str, int]] = {}
        kd_tbl = _find_table(tables, ("rocpd_kernel_dispatch", "kernel_dispatch"))
        if kd_tbl:
            cols = _table_columns(conn, kd_tbl)
            id_c = _pick_col(cols, ("id", "dispatch_id"))
            ev_c = _pick_col(cols, ("event_id",))
            kid_c = _pick_col(cols, ("kernel_id", "kernel_symbol_id", "symbol_id"))
            name_c = _pick_col(cols, ("kernel_name", "KernelName", "name", "display_name", "name_id"))
            s_c = _pick_col(cols, ("start", "start_timestamp", "begin_timestamp", "dispatch_start"))
            e_c = _pick_col(cols, ("end", "end_timestamp", "complete_timestamp", "dispatch_end"))
            lds_c = _pick_col(cols, ("lds_size", "group_segment_size"))
            wgx_c = _pick_col(cols, ("workgroup_size_x",))
            wgy_c = _pick_col(cols, ("workgroup_size_y",))
            wgz_c = _pick_col(cols, ("workgroup_size_z",))
            if s_c and e_c:
                sel: list[str] = []
                for c in (id_c, ev_c, kid_c, name_c, s_c, e_c, lds_c, wgx_c, wgy_c, wgz_c):
                    if c and c not in sel:
                        sel.append(c)
                col_pos = {c: i for i, c in enumerate(sel)}
                q = "SELECT " + ", ".join(f'"{c}"' for c in sel) + f' FROM "{kd_tbl}"'
                for row in conn.execute(q):
                    st = _safe_int(row[col_pos[s_c]])
                    en = _safe_int(row[col_pos[e_c]])
                    if st is None or en is None or en <= st:
                        continue
                    dur_ns = en - st
                    src_pts.extend((st, en))
                    did = _safe_int(row[col_pos[id_c]]) if id_c else None
                    eid = _safe_int(row[col_pos[ev_c]]) if ev_c else None
                    kname = ""
                    if name_c:
                        kname = _canon_kernel_name(_resolve_str(row[col_pos[name_c]], string_map))
                    if not kname and kid_c:
                        kid = _safe_int(row[col_pos[kid_c]])
                        if kid is not None and kid in kernel_info_by_id:
                            kname = kernel_info_by_id[kid][0]
                        elif kid is not None:
                            kname = f"kernel_{kid}"
                    kname = _canon_kernel_name(kname) or "unknown_kernel"
                    if eid is not None:
                        dispatch_by_event_id[eid] = (kname, dur_ns)
                    if did is not None:
                        dispatch_by_id[did] = (kname, dur_ns)
                    state["dispatches"].append({
                        "id": eid if eid is not None else did,
                        "name": kname,
                        "start": st,
                        "end": en,
                        "src_idx": src_idx,
                    })
                    state["has_sqlite_dispatches"] = True
                    if wgx_c:
                        wx = _safe_int(row[col_pos[wgx_c]]) or 1
                        wy = _safe_int(row[col_pos[wgy_c]]) if wgy_c else 1
                        wz = _safe_int(row[col_pos[wgz_c]]) if wgz_c else 1
                        state["kernel_resources"].setdefault(kname, {})["workgroup_size"] = wx * (wy or 1) * (wz or 1)
                    if lds_c:
                        lv = _safe_int(row[col_pos[lds_c]])
                        if lv is not None:
                            state["kernel_resources"].setdefault(kname, {}).setdefault("lds_bytes", lv)

        # Memory copies / DMA
        mc_tbl = _find_table(tables, ("rocpd_memory_copy", "memory_copy"))
        if mc_tbl:
            cols = _table_columns(conn, mc_tbl)
            s_c = _pick_col(cols, ("start", "start_timestamp", "begin_timestamp"))
            e_c = _pick_col(cols, ("end", "end_timestamp", "complete_timestamp"))
            if s_c and e_c:
                for st_raw, en_raw in conn.execute(f'SELECT "{s_c}", "{e_c}" FROM "{mc_tbl}"'):
                    st = _safe_int(st_raw)
                    en = _safe_int(en_raw)
                    if st is not None and en is not None and en > st:
                        src_pts.extend((st, en))
                        state["dma_intervals"].append((st, en, src_idx))

        # ROCTX regions (prefer resolved `regions` view when present in ROCm 7.x;
        # ROCm 7.14.1 stores `roctxRangeStartA` user strings in JSONB `extdata.message`
        # while `name` is the generic API symbol `roctxProcessRangeA`).
        reg_tbl = _find_table(tables, ("regions", "rocpd_region", "rocpd_roctx"))
        if reg_tbl:
            cols = _table_columns(conn, reg_tbl)
            name_c = _pick_col(cols, ("name", "message", "region_name", "name_id", "message_id"))
            s_c = _pick_col(cols, ("start", "start_timestamp", "begin_timestamp"))
            e_c = _pick_col(cols, ("end", "end_timestamp", "complete_timestamp"))
            ext_c = _pick_col(cols, ("extdata",))
            if name_c and s_c and e_c:
                rows_iter = None
                if ext_c:
                    try:
                        rows_iter = conn.execute(
                            f'SELECT "{name_c}", "{s_c}", "{e_c}", json("{ext_c}") FROM "{reg_tbl}"'
                        )
                    except sqlite3.OperationalError:
                        rows_iter = conn.execute(
                            f'SELECT "{name_c}", "{s_c}", "{e_c}", "{ext_c}" FROM "{reg_tbl}"'
                        )
                else:
                    rows_iter = conn.execute(
                        f'SELECT "{name_c}", "{s_c}", "{e_c}", NULL FROM "{reg_tbl}"'
                    )
                for n_raw, st_raw, en_raw, ext_raw in rows_iter:
                    st = _safe_int(st_raw)
                    en = _safe_int(en_raw)
                    if st is not None and en is not None and en > st:
                        src_pts.extend((st, en))
                        rname = ""
                        if ext_raw:
                            try:
                                ext_txt = ext_raw.decode("utf-8", errors="replace") if isinstance(ext_raw, (bytes, bytearray)) else str(ext_raw)
                                ext_obj = json.loads(ext_txt)
                                if isinstance(ext_obj, dict):
                                    msg = str(ext_obj.get("message") or "").strip()
                                    if msg:
                                        rname = msg
                            except (ValueError, TypeError):
                                pass
                        if not rname:
                            rname = _resolve_str(n_raw, string_map, default="roctx_region")
                        state["regions"].append((rname, st, en, src_idx))

        # PMC counter definitions (rocpd_info_pmc)
        pmc_name_by_id: dict[int, str] = {}
        pmc_info_tbl = _find_table(tables, ("rocpd_info_pmc", "rocpd_pmc_info"))
        if pmc_info_tbl:
            cols = _table_columns(conn, pmc_info_tbl)
            id_c = _pick_col(cols, ("id", "pmc_id", "counter_id"))
            name_c = _pick_col(cols, ("name", "symbol", "counter_name", "name_id"))
            if id_c and name_c:
                for pid, pname in conn.execute(f'SELECT "{id_c}", "{name_c}" FROM "{pmc_info_tbl}"'):
                    pid_i = _safe_int(pid)
                    if pid_i is not None:
                        pmc_name_by_id[pid_i] = _canon_counter_name(_resolve_str(pname, string_map))

        # PMC counter events (rocpd_pmc_event or rocpd_pmc)
        pmc_evt_tbl = _find_table(tables, ("rocpd_pmc_event", "rocpd_pmc", "pmc_events"))
        if pmc_evt_tbl:
            cols = _table_columns(conn, pmc_evt_tbl)
            ev_c = _pick_col(cols, ("event_id",))
            did_c = _pick_col(cols, ("dispatch_id", "kernel_dispatch_id"))
            kname_c = _pick_col(cols, ("kernel_name", "KernelName", "name"))
            pid_c = _pick_col(cols, ("pmc_id", "counter_id"))
            pname_c = _pick_col(cols, ("counter_name", "pmc_name"))
            val_c = _pick_col(cols, ("value", "counter_value"))
            if val_c and (pid_c or pname_c):
                sel = []
                for c in (ev_c, did_c, kname_c, pid_c, pname_c, val_c):
                    if c and c not in sel:
                        sel.append(c)
                col_pos = {c: i for i, c in enumerate(sel)}
                seen_counter_dispatch: set[tuple[str, str, int]] = set()
                q = "SELECT " + ", ".join(f'"{c}"' for c in sel) + f' FROM "{pmc_evt_tbl}"'
                for row in conn.execute(q):
                    val = _safe_float(row[col_pos[val_c]])
                    if val is None:
                        continue
                    cname = ""
                    if pname_c:
                        cname = _canon_counter_name(_resolve_str(row[col_pos[pname_c]], string_map))
                    elif pid_c:
                        pid_i = _safe_int(row[col_pos[pid_c]])
                        if pid_i is not None:
                            cname = pmc_name_by_id.get(pid_i, f"pmc_{pid_i}")
                    if not cname:
                        continue
                    kname = ""
                    matched_dur = 0
                    matched_did: int | None = None
                    if kname_c:
                        kname = _canon_kernel_name(_resolve_str(row[col_pos[kname_c]], string_map))
                    if ev_c:
                        ev_i = _safe_int(row[col_pos[ev_c]])
                        if ev_i is not None:
                            hit = dispatch_by_event_id.get(ev_i) or dispatch_by_id.get(ev_i)
                            if hit is not None:
                                kname = kname or hit[0]
                                matched_dur = hit[1]
                                matched_did = ev_i
                            elif not kname:
                                kname = f"dispatch_{ev_i}"
                    if matched_did is None and did_c:
                        did_i = _safe_int(row[col_pos[did_c]])
                        if did_i is not None:
                            hit = dispatch_by_id.get(did_i) or dispatch_by_event_id.get(did_i)
                            if hit is not None:
                                kname = kname or hit[0]
                                matched_dur = hit[1]
                                matched_did = did_i
                            elif not kname:
                                kname = f"dispatch_{did_i}"
                    kname = _canon_kernel_name(kname) or "unknown_kernel"
                    bucket = state["kernel_counters"].setdefault(kname, {})
                    state["sqlite_counter_keys"].add((kname, cname))
                    if cname == "MeanOccupancyPerCU":
                        bucket["_occ_sum"] = bucket.get("_occ_sum", 0.0) + val
                        bucket["_occ_n"] = bucket.get("_occ_n", 0.0) + 1.0
                        bucket[cname] = bucket["_occ_sum"] / bucket["_occ_n"]
                    else:
                        bucket[cname] = bucket.get(cname, 0.0) + val
                    if matched_dur > 0 and matched_did is not None:
                        ckey = (kname, cname, matched_did)
                        if ckey not in seen_counter_dispatch:
                            seen_counter_dispatch.add(ckey)
                            db = state["kernel_counter_dur_ns"].setdefault(kname, {})
                            db[cname] = db.get(cname, 0) + matched_dur

        if len(src_pts) >= 2:
            state["source_spans"].append((min(src_pts), max(src_pts)))
        state["sources"].append(str(path))
    finally:
        conn.close()


def _ingest_csv(path: Path, state: dict[str, Any]) -> None:
    """Ingest rocprofv3 ``--pmc`` / ``--kernel-trace`` CSV (long or wide counter format)."""
    src_idx = len(state["sources"])
    src_pts: list[int] = []
    seen_dispatch_ids: set[tuple[str, int, int, int]] = set()
    seen_counter_dispatch: set[tuple[str, str, int, int, int]] = set()
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return
        fields = [f.strip() for f in reader.fieldnames if f]
        field_lower = {f.lower(): f for f in fields}

        k_col = next(
            (field_lower[c] for c in ("kernel_name", "name", "kernelname", "symbol_name") if c in field_lower),
            None,
        )
        did_col = next(
            (field_lower[c] for c in ("dispatch_id", "dispatchid", "id", "correlation_id") if c in field_lower),
            None,
        )
        s_col = next(
            (field_lower[c] for c in ("start_timestamp", "start", "begin_timestamp", "beginns") if c in field_lower),
            None,
        )
        e_col = next(
            (field_lower[c] for c in ("end_timestamp", "end", "complete_timestamp", "endns") if c in field_lower),
            None,
        )
        cname_col = next(
            (field_lower[c] for c in ("counter_name", "countername", "pmc_name") if c in field_lower),
            None,
        )
        cval_col = next(
            (field_lower[c] for c in ("counter_value", "countervalue", "value") if c in field_lower),
            None,
        )

        # Wide counter columns (any recognized hardware counter directly as CSV header).
        wide_counter_cols = [
            (f, _canon_counter_name(f))
            for f in fields
            if _canon_counter_name(f) in _COUNTER_ALIASES.values()
        ]
        # Avoid duplicating kernel dispatches/wall-spans when SQLite already supplied them,
        # while still ingesting all passes for multi-pass CSV-only analysis.
        add_dispatches = not bool(state["has_sqlite_dispatches"])
        sqlite_keys: set[tuple[str, str]] = state["sqlite_counter_keys"]

        for row in reader:
            kname = _canon_kernel_name(row.get(k_col) or "") if k_col else "unknown_kernel"
            if not kname:
                kname = "unknown_kernel"
            st = _safe_int(row.get(s_col)) if s_col else None
            en = _safe_int(row.get(e_col)) if e_col else None
            did = _safe_int(row.get(did_col)) if did_col else None
            dur_ns = (en - st) if (st is not None and en is not None and en > st) else 0
            if add_dispatches and dur_ns > 0:
                src_pts.extend((st, en))
                dkey = (kname, did if did is not None else -1, st, en)
                if dkey not in seen_dispatch_ids:
                    seen_dispatch_ids.add(dkey)
                    state["dispatches"].append({
                        "id": did, "name": kname, "start": st, "end": en, "src_idx": src_idx,
                    })

            def _record_csv_counter(cname: str, cval: float) -> None:
                # Never double-count counters already ingested from SQLite (--db + --csv).
                if (kname, cname) in sqlite_keys:
                    return
                bucket = state["kernel_counters"].setdefault(kname, {})
                if cname == "MeanOccupancyPerCU":
                    bucket["_occ_sum"] = bucket.get("_occ_sum", 0.0) + cval
                    bucket["_occ_n"] = bucket.get("_occ_n", 0.0) + 1.0
                    bucket[cname] = bucket["_occ_sum"] / bucket["_occ_n"]
                else:
                    bucket[cname] = bucket.get(cname, 0.0) + cval
                if dur_ns > 0:
                    ckey = (kname, cname, did if did is not None else -1, st or 0, en or 0)
                    if ckey not in seen_counter_dispatch:
                        seen_counter_dispatch.add(ckey)
                        db = state["kernel_counter_dur_ns"].setdefault(kname, {})
                        db[cname] = db.get(cname, 0) + dur_ns

            if cname_col and cval_col:
                cname = _canon_counter_name(row.get(cname_col) or "")
                cval = _safe_float(row.get(cval_col))
                if cname and cval is not None:
                    _record_csv_counter(cname, cval)
            for orig_col, canon in wide_counter_cols:
                cval = _safe_float(row.get(orig_col))
                if cval is not None:
                    _record_csv_counter(canon, cval)

    if add_dispatches and len(src_pts) >= 2:
        state["source_spans"].append((min(src_pts), max(src_pts)))
    state["sources"].append(str(path))


def _unpack_iv(item: tuple) -> tuple[int, int, int]:
    if len(item) >= 3:
        return int(item[0]), int(item[1]), int(item[2])
    return int(item[0]), int(item[1]), 0


def _unpack_reg(item: tuple) -> tuple[str, int, int, int]:
    if len(item) >= 4:
        return str(item[0]), int(item[1]), int(item[2]), int(item[3])
    return str(item[0]), int(item[1]), int(item[2]), 0


def _finalize_analysis(
    state: dict[str, Any],
    *,
    peak_mfma_tflops: float = MI250X_1GCD_MFMA_FP64_TFLOPS,
    peak_vec_tflops: float = MI250X_1GCD_VALU_FP64_TFLOPS,
    peak_hbm_gb_s: float = MI250X_1GCD_HBM_GB_S,
) -> dict[str, Any]:
    dispatches = state["dispatches"]
    dma_intervals = state["dma_intervals"]
    regions = state["regions"]

    kernel_by_src: dict[int, list[tuple[int, int]]] = {}
    dispatches_by_src: dict[int, list[dict[str, Any]]] = {}
    for d in dispatches:
        sidx = int(d.get("src_idx", 0))
        kernel_by_src.setdefault(sidx, []).append((int(d["start"]), int(d["end"])))
        dispatches_by_src.setdefault(sidx, []).append(d)

    dma_by_src: dict[int, list[tuple[int, int]]] = {}
    for item in dma_intervals:
        st, en, sidx = _unpack_iv(item)
        dma_by_src.setdefault(sidx, []).append((st, en))

    spans: list[tuple[int, int]] = state.get("source_spans") or []
    pts_by_src: dict[int, list[int]] = {}
    if len(spans) > 1:
        # Multi-pass DB/CSV ingestion: sum each pass's active wall span instead of spanning inter-pass dead time.
        wall_ns = sum(max(0, e - s) for s, e in spans)
        source_count = len(spans)
    else:
        for sidx, ivs in kernel_by_src.items():
            pts = pts_by_src.setdefault(sidx, [])
            for s, e in ivs:
                pts.extend((s, e))
        for sidx, ivs in dma_by_src.items():
            pts = pts_by_src.setdefault(sidx, [])
            for s, e in ivs:
                pts.extend((s, e))
        for item in regions:
            _n, s, e, sidx = _unpack_reg(item)
            pts_by_src.setdefault(sidx, []).extend((s, e))
        wall_ns = sum(
            (max(pts) - min(pts)) for pts in pts_by_src.values() if len(pts) >= 2
        )
        source_count = max(len(spans), len(pts_by_src), 1)

    kernel_union_ns = merge_intervals_by_source(kernel_by_src)
    dma_union_ns = merge_intervals_by_source(dma_by_src)
    all_srcs = set(kernel_by_src) | set(dma_by_src)
    active_union_ns = sum(
        merge_intervals(kernel_by_src.get(s, []) + dma_by_src.get(s, []))
        for s in all_srcs
    )

    # Per-kernel dispatch aggregation
    by_kernel_dur: dict[str, int] = {}
    by_kernel_calls: dict[str, int] = {}
    for d in dispatches:
        k = d["name"]
        by_kernel_dur[k] = by_kernel_dur.get(k, 0) + (d["end"] - d["start"])
        by_kernel_calls[k] = by_kernel_calls.get(k, 0) + 1

    all_kernel_names = set(by_kernel_dur) | set(state["kernel_counters"])
    kernels: list[dict[str, Any]] = []
    for kname in all_kernel_names:
        raw_c = {
            ck: cv for ck, cv in state["kernel_counters"].get(kname, {}).items()
            if not ck.startswith("_")
        }
        kernels.append(compute_kernel_metrics(
            name=kname,
            calls=by_kernel_calls.get(kname, 0),
            total_dur_ns=by_kernel_dur.get(kname, 0),
            counters=raw_c,
            counter_dur_ns=state["kernel_counter_dur_ns"].get(kname),
            resources=state["kernel_resources"].get(kname),
            peak_mfma_tflops=peak_mfma_tflops,
            peak_vec_tflops=peak_vec_tflops,
            peak_hbm_gb_s=peak_hbm_gb_s,
        ))
    kernels.sort(key=lambda r: (-r["total_dur_ns"], r["name"]))

    # Per-ROCTX-stage breakdown using exact clipped interval unions grouped by src_idx
    stage_groups: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for item in regions:
        rname, rs, re_, sidx = _unpack_reg(item)
        stage_groups.setdefault(rname, {}).setdefault(sidx, []).append((rs, re_))
    stages: list[dict[str, Any]] = []
    for rname, r_by_src in stage_groups.items():
        r_count = sum(len(ivs) for ivs in r_by_src.values())
        r_wall_ns = merge_intervals_by_source(r_by_src)
        sk_union_ns = 0
        sd_union_ns = 0
        stage_kernel_dur: dict[str, int] = {}
        for sidx, s_r_ivs in r_by_src.items():
            s_k_ivs = kernel_by_src.get(sidx, [])
            s_d_ivs = dma_by_src.get(sidx, [])
            s_disps = dispatches_by_src.get(sidx, [])
            clipped_k: list[tuple[int, int]] = []
            clipped_d: list[tuple[int, int]] = []
            for rs, re_ in s_r_ivs:
                clipped_k.extend(_clip_intervals(s_k_ivs, rs, re_))
                clipped_d.extend(_clip_intervals(s_d_ivs, rs, re_))
                for d in s_disps:
                    if d["end"] <= rs or d["start"] >= re_:
                        continue
                    ov = min(d["end"], re_) - max(d["start"], rs)
                    if ov > 0:
                        stage_kernel_dur[d["name"]] = stage_kernel_dur.get(d["name"], 0) + ov
            sk_union_ns += merge_intervals(clipped_k)
            sd_union_ns += merge_intervals(clipped_d)
        top_k = sorted(stage_kernel_dur.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        stages.append({
            "stage": rname,
            "count": r_count,
            "wall_ms": r_wall_ns * 1e-6,
            "gpu_busy_ms": sk_union_ns * 1e-6,
            "dma_ms": sd_union_ns * 1e-6,
            "gpu_busy_pct": (100.0 * sk_union_ns / r_wall_ns) if r_wall_ns > 0 else 0.0,
            "dma_pct": (100.0 * sd_union_ns / r_wall_ns) if r_wall_ns > 0 else 0.0,
            "top_kernels": [{"name": kn, "dur_ms": kd * 1e-6} for kn, kd in top_k],
        })
    stages.sort(key=lambda s: (-s["wall_ms"], s["stage"]))

    return {
        "sources": state["sources"],
        "hardware_peaks": {
            "fp64_mfma_tflops": peak_mfma_tflops,
            "fp64_vec_tflops": peak_vec_tflops,
            "hbm_gb_s": peak_hbm_gb_s,
        },
        "timeline": {
            "source_count": source_count,
            "wall_ns": wall_ns,
            "wall_ms": wall_ns * 1e-6,
            "kernel_dispatch_count": len(dispatches),
            "dma_count": len(dma_intervals),
            "roctx_region_count": len(regions),
            "gpu_busy_ns": kernel_union_ns,
            "gpu_busy_ms": kernel_union_ns * 1e-6,
            "gpu_busy_pct": (100.0 * kernel_union_ns / wall_ns) if wall_ns > 0 else 0.0,
            "dma_ns": dma_union_ns,
            "dma_ms": dma_union_ns * 1e-6,
            "dma_pct": (100.0 * dma_union_ns / wall_ns) if wall_ns > 0 else 0.0,
            "gpu_or_dma_busy_pct": (100.0 * active_union_ns / wall_ns) if wall_ns > 0 else 0.0,
        },
        "kernels": kernels,
        "roctx_stages": stages,
    }


def _discover_bounded(root: Path, suffix: str) -> list[Path]:
    """Strictly bounded depth<=2 discovery for flat, ``<hostname>/``, ``pass_*/``, and ``pass_*/<hostname>/``.

    Never uses recursive ``rglob`` or ``os.walk`` (safe on shared Lustre/CFS).
    """
    pat = f"*.{suffix}"
    found: set[Path] = set()
    for glob_pat in (pat, f"*/{pat}", f"pass_*/*/{pat}"):
        for p in root.glob(glob_pat):
            if p.is_file():
                found.add(p)
    return sorted(found)


def analyze_inputs(
    *,
    db_paths: Sequence[str | Path] = (),
    csv_paths: Sequence[str | Path] = (),
    peak_mfma_tflops: float = MI250X_1GCD_MFMA_FP64_TFLOPS,
    peak_vec_tflops: float = MI250X_1GCD_VALU_FP64_TFLOPS,
    peak_hbm_gb_s: float = MI250X_1GCD_HBM_GB_S,
) -> dict[str, Any]:
    """Analyze one or more ``rocprofv3`` SQLite DBs and/or CSV counter files."""
    state = _new_state()
    for p in db_paths:
        path = Path(p)
        if path.is_dir():
            for child in _discover_bounded(path, "db"):
                _ingest_sqlite(child, state)
        elif path.is_file():
            _ingest_sqlite(path, state)
        else:
            raise FileNotFoundError(f"SQLite input not found: {path}")
    for p in csv_paths:
        path = Path(p)
        if path.is_dir():
            for child in _discover_bounded(path, "csv"):
                _ingest_csv(child, state)
        elif path.is_file():
            _ingest_csv(path, state)
        else:
            raise FileNotFoundError(f"CSV input not found: {path}")
    return _finalize_analysis(
        state,
        peak_mfma_tflops=peak_mfma_tflops,
        peak_vec_tflops=peak_vec_tflops,
        peak_hbm_gb_s=peak_hbm_gb_s,
    )


def analyze_sqlite(
    db_path: str | Path,
    *,
    peak_mfma_tflops: float = MI250X_1GCD_MFMA_FP64_TFLOPS,
    peak_vec_tflops: float = MI250X_1GCD_VALU_FP64_TFLOPS,
    peak_hbm_gb_s: float = MI250X_1GCD_HBM_GB_S,
) -> dict[str, Any]:
    return analyze_inputs(
        db_paths=(db_path,),
        peak_mfma_tflops=peak_mfma_tflops,
        peak_vec_tflops=peak_vec_tflops,
        peak_hbm_gb_s=peak_hbm_gb_s,
    )


def analyze_csv(
    csv_path: str | Path,
    *,
    peak_mfma_tflops: float = MI250X_1GCD_MFMA_FP64_TFLOPS,
    peak_vec_tflops: float = MI250X_1GCD_VALU_FP64_TFLOPS,
    peak_hbm_gb_s: float = MI250X_1GCD_HBM_GB_S,
) -> dict[str, Any]:
    return analyze_inputs(
        csv_paths=(csv_path,),
        peak_mfma_tflops=peak_mfma_tflops,
        peak_vec_tflops=peak_vec_tflops,
        peak_hbm_gb_s=peak_hbm_gb_s,
    )


def _fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{spec}}{suffix}"


def render_markdown(report: dict[str, Any], *, top: int = 25) -> str:
    """Format JSON analysis report as a concise Markdown hardware-PMU roofline summary."""
    tl = report["timeline"]
    peaks = report["hardware_peaks"]
    lines: list[str] = [
        "# Frontier MI250X (`gfx90a`) Hardware-PMU Roofline & Timeline Report",
        "",
        f"- **Hardware Peaks (1 GCD):** MFMA FP64 `{peaks['fp64_mfma_tflops']:.1f} TF/s` | "
        f"VALU FP64 `{peaks['fp64_vec_tflops']:.1f} TF/s` | HBM2e `{peaks['hbm_gb_s']:.1f} GB/s`",
        f"- **Timeline (exact interval-union):** Wall `{tl['wall_ms']:.3f} ms` | "
        f"GPU Busy `{tl['gpu_busy_ms']:.3f} ms` (`{tl['gpu_busy_pct']:.1f}%`) | "
        f"DMA `{tl['dma_ms']:.3f} ms` (`{tl['dma_pct']:.1f}%`) | "
        f"Dispatches `{tl['kernel_dispatch_count']}` | ROCTX Regions `{tl['roctx_region_count']}`",
        "",
        "## Top Kernels (Hardware PMU Roofline)",
        "",
        "| Kernel | Calls | Total ms | MFMA TF/s (% 47.9) | VALU TF/s (% 23.9) | HBM GB/s (% 1638) | AI (FLOP/B) | L2 Hit % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in report["kernels"][: max(1, int(top))]:
        mfma_cell = (
            f"{k['mfma_fp64_tflops']:.2f} ({k['mfma_peak_pct']:.1f}%)"
            if k["mfma_fp64_tflops"] is not None else "-"
        )
        valu_cell = (
            f"{k['valu_fp64_tflops']:.2f} ({k['valu_peak_pct']:.1f}%)"
            if k["valu_fp64_tflops"] is not None else "-"
        )
        hbm_cell = (
            f"{k['hbm_total_gb_s']:.1f} ({k['hbm_peak_pct']:.1f}%)"
            if k["hbm_total_gb_s"] is not None else "-"
        )
        lines.append(
            f"| `{k['name']}` | {k['calls']} | {k['total_dur_ms']:.3f} "
            f"| {mfma_cell} | {valu_cell} | {hbm_cell} "
            f"| {_fmt(k['arith_intensity_flop_per_byte'], '.2f')} "
            f"| {_fmt(k['l2_hit_pct'], '.1f', '%')} |"
        )
    if report["roctx_stages"]:
        lines.extend([
            "",
            "## ROCTX Stage Breakdown (Interval-Union)",
            "",
            "| ROCTX Stage | Calls | Wall ms | GPU Busy ms | GPU Busy % | DMA ms | DMA % |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for st in report["roctx_stages"]:
            lines.append(
                f"| `{st['stage']}` | {st['count']} | {st['wall_ms']:.3f} "
                f"| {st['gpu_busy_ms']:.3f} | {st['gpu_busy_pct']:.1f}% "
                f"| {st['dma_ms']:.3f} | {st['dma_pct']:.1f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Analyze rocprofv3 SQLite (rocpd_*) & CSV hardware PMU counters on Frontier MI250X."
    )
    ap.add_argument(
        "--db", action="append", default=[],
        help="Path to rocprofv3 SQLite DB (*_results.db) or directory containing *.db (repeatable).",
    )
    ap.add_argument(
        "--csv", action="append", default=[],
        help="Path to rocprofv3 --pmc CSV file or directory containing *.csv (repeatable).",
    )
    ap.add_argument(
        "--emit-pmc-input", default="",
        help="Write the clean 3-pass gfx90a `rocprofv3 -i <pmc.txt>` input file and exit.",
    )
    ap.add_argument("--out-json", default="", help="Optional path to write JSON analysis report.")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown report.")
    ap.add_argument("--top", type=int, default=25, help="Maximum kernels to show in Markdown table.")
    ap.add_argument("--peak-mfma", type=float, default=MI250X_1GCD_MFMA_FP64_TFLOPS, help="FP64 MFMA peak TF/s.")
    ap.add_argument("--peak-vec", type=float, default=MI250X_1GCD_VALU_FP64_TFLOPS, help="FP64 VALU peak TF/s.")
    ap.add_argument("--peak-hbm", type=float, default=MI250X_1GCD_HBM_GB_S, help="HBM peak GB/s.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.emit_pmc_input:
        out = emit_pmc_input(args.emit_pmc_input)
        print(f"[rocprof_analyze] wrote 3-pass gfx90a PMC input -> {out}", flush=True)
        if not args.db and not args.csv:
            return 0
    if not args.db and not args.csv:
        print("ERROR: supply at least one --db or --csv input (or --emit-pmc-input <path>).", file=sys.stderr)
        return 2
    report = analyze_inputs(
        db_paths=args.db,
        csv_paths=args.csv,
        peak_mfma_tflops=args.peak_mfma,
        peak_vec_tflops=args.peak_vec,
        peak_hbm_gb_s=args.peak_hbm,
    )
    md = render_markdown(report, top=args.top)
    print(md, flush=True)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
