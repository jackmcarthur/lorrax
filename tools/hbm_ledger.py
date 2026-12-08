#!/usr/bin/env python3
"""Backend-invariant per-executable HBM ledger for LORRAX (CUDA, ROCm, CPU).

Correlates up to four runtime/compiler artifacts into a single per-executable
HBM ledger, Markdown report, and ``tools/regression_gate.py``-compatible
``metrics.json``:

- ``--memtrace``    ``LORRAX_MEMORY_TRACE`` JSONL (``lxkit.memory``)
- ``--xla-dump``    directory containing cold ``*after_optimizations-buffer-assignment.txt``
- ``--census``      ``tools/transfer_census.py`` JSON (``rank0.json``)
- ``--compile-log`` stderr/stdout log captured under ``JAX_LOG_COMPILES=1``

Pure Python stdlib (no JAX/NumPy dependency); runs identically on Perlmutter,
Frontier, login nodes, and CI.

Usage
-----
    python3 tools/hbm_ledger.py --out ledger_out \\
        [--memtrace memtrace.jsonl] \\
        [--xla-dump xla_dump_dir] \\
        [--census census/rank0.json] \\
        [--compile-log stderr.log]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

_GIB = float(1 << 30)
_MIB = float(1 << 20)
_GB = 1e9

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fmt_bytes(nbytes: int | float) -> str:
    val = float(nbytes)
    if abs(val) >= _GIB:
        return f"{val / _GIB:.2f} GiB"
    if abs(val) >= _MIB:
        return f"{val / _MIB:.1f} MiB"
    if abs(val) >= 1024.0:
        return f"{val / 1024.0:.1f} KiB"
    return f"{int(round(val))} B"


def _normalize_prog_name(name: str) -> str:
    """Canonical key for matching XLA dump filenames to ``memtrace`` program names."""
    s = str(name or "").strip()
    s = re.sub(r"^module_\d+\.", "", s)
    s = re.sub(r"\.(?:[a-z0-9_]+_)?(gpu|cuda|rocm|cpu)_after_optimizations.*$", "", s)
    s = re.sub(r"^jit\((.+)\)$", r"\1", s)
    s = re.sub(r"^jit_", "", s)
    return s.strip()


def _sanitize_metric_key(name: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip()).strip("_")
    return key or "unknown"


# ---------------------------------------------------------------------------
# 1. LORRAX_MEMORY_TRACE parser
# ---------------------------------------------------------------------------


def parse_memtrace(path: Path) -> dict[str, Any]:
    """Parse ``LORRAX_MEMORY_TRACE`` JSONL into per-program and per-stage HBM stats.

    Handles both ``lxkit.memory`` section records (nested ``runs`` lists with
    ``open``/``peak``/``close`` snapshots and ``depth``) and flat program-level
    JSONL rows.  When nested timing sections record the same executable, each
    program is attributed to its deepest (innermost) stage.
    """
    sections: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    run_info: dict[str, Any] = {}

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if "receipts" in rec and "name" not in rec:
                if isinstance(rec.get("receipts"), list):
                    receipts = rec["receipts"]
                if isinstance(rec.get("run"), dict):
                    run_info.update(rec["run"])
                continue
            if "program" in rec and "runs" not in rec:
                flat_rows.append(rec)
                continue
            if "name" in rec:
                sections.append(rec)
                if isinstance(rec.get("run"), dict) and rec["run"]:
                    run_info.update(rec["run"])

    # Aggregate stage-level peaks.
    stages: dict[str, dict[str, Any]] = {}
    for sec in sections:
        st = str(sec["name"])
        peak_snap = sec.get("peak") or {}
        close_snap = sec.get("close") or {}
        measured = float(sec.get("measured", -1) or -1)
        in_use = int(max(int(peak_snap.get("in_use", 0) or 0), int(close_snap.get("in_use", 0) or 0)))
        peak_alloc = int(max(int(peak_snap.get("peak", 0) or 0), int(close_snap.get("peak", 0) or 0)))
        live_peak = int(peak_snap.get("live", 0) or 0)
        priced_dict = sec.get("priced") if isinstance(sec.get("priced"), dict) else None
        priced_b = float(sum(float(v) for v in priced_dict.values())) if priced_dict else 0.0
        t_open = sec.get("t_open")
        t_close = sec.get("t_close")
        dur = (float(t_close) - float(t_open)) if (t_open is not None and t_close is not None) else 0.0

        row = stages.setdefault(
            st,
            dict(
                stage=st,
                depth=int(sec.get("depth", 0) or 0),
                calls=0,
                measured_bytes=0,
                in_use_bytes=0,
                peak_bytes=0,
                live_bytes=0,
                priced_bytes=0,
                wall_s=0.0,
            ),
        )
        row["calls"] += 1
        row["depth"] = max(row["depth"], int(sec.get("depth", 0) or 0))
        if measured > 0:
            row["measured_bytes"] = max(row["measured_bytes"], int(round(measured)))
        row["in_use_bytes"] = max(row["in_use_bytes"], in_use)
        row["peak_bytes"] = max(row["peak_bytes"], peak_alloc)
        row["live_bytes"] = max(row["live_bytes"], live_peak)
        row["priced_bytes"] = max(row["priced_bytes"], int(round(priced_b)))
        row["wall_s"] += max(0.0, dur)

    # Attribute each executable in section `runs` to its deepest stage where it ran.
    # Outer enclosing sections re-list every executable executed inside child sections,
    # so sorting deepest-first avoids double-counting calls across nested wrappers.
    programs: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
    deepest_depth: dict[tuple[str, int, int, int, int], int] = {}

    for sec in sections:
        depth = int(sec.get("depth", 0) or 0)
        for run in sec.get("runs") or ():
            if not isinstance(run, dict):
                continue
            sig = (
                str(run.get("program", "")),
                int(run.get("temp", 0) or 0),
                int(run.get("argument", 0) or 0),
                int(run.get("output", 0) or 0),
                int(run.get("alias", 0) or 0),
            )
            if depth > deepest_depth.get(sig, -1):
                deepest_depth[sig] = depth

    for sec in sections:
        st = str(sec["name"])
        depth = int(sec.get("depth", 0) or 0)
        peak_snap = sec.get("peak") or {}
        in_use = int(peak_snap.get("in_use", 0) or 0)
        peak_alloc = int(peak_snap.get("peak", 0) or 0)
        measured = int(round(float(sec.get("measured", 0) or 0)))
        eff_peak = max(peak_alloc, measured)
        for run in sec.get("runs") or ():
            if not isinstance(run, dict):
                continue
            prog = str(run.get("program", ""))
            temp_b = int(run.get("temp", 0) or 0)
            arg_b = int(run.get("argument", 0) or 0)
            out_b = int(run.get("output", 0) or 0)
            alias_b = int(run.get("alias", 0) or 0)
            sig = (prog, temp_b, arg_b, out_b, alias_b)
            if depth != deepest_depth.get(sig, depth):
                continue
            new_b = max(0, temp_b + out_b - alias_b)
            total_b = max(0, temp_b + arg_b + out_b - alias_b)
            entry = programs.get(sig)
            if entry is None:
                programs[sig] = dict(
                    stage=st,
                    program=prog,
                    temp_bytes=temp_b,
                    argument_bytes=arg_b,
                    output_bytes=out_b,
                    alias_bytes=alias_b,
                    new_bytes=new_b,
                    total_bytes=total_b,
                    in_use_bytes=in_use,
                    peak_bytes=eff_peak,
                    calls=int(run.get("calls", 1) or 1),
                )
            else:
                entry["calls"] += int(run.get("calls", 1) or 1)
                entry["in_use_bytes"] = max(entry["in_use_bytes"], in_use)
                entry["peak_bytes"] = max(entry["peak_bytes"], eff_peak)

    for rec in flat_rows:
        prog = str(rec.get("program", ""))
        st = str(rec.get("stage", "-"))
        temp_b = int(rec.get("temp", rec.get("temp_bytes", 0)) or 0)
        arg_b = int(rec.get("argument", rec.get("argument_bytes", 0)) or 0)
        out_b = int(rec.get("output", rec.get("output_bytes", 0)) or 0)
        alias_b = int(rec.get("alias", rec.get("alias_bytes", 0)) or 0)
        in_use = int(rec.get("in_use", rec.get("in_use_bytes", 0)) or 0)
        peak_b = int(rec.get("peak", rec.get("peak_bytes", 0)) or 0)
        calls = int(rec.get("calls", 1) or 1)
        sig = (prog, temp_b, arg_b, out_b, alias_b)
        new_b = max(0, temp_b + out_b - alias_b)
        total_b = max(0, temp_b + arg_b + out_b - alias_b)
        entry = programs.get(sig)
        if entry is None:
            programs[sig] = dict(
                stage=st,
                program=prog,
                temp_bytes=temp_b,
                argument_bytes=arg_b,
                output_bytes=out_b,
                alias_bytes=alias_b,
                new_bytes=new_b,
                total_bytes=total_b,
                in_use_bytes=in_use,
                peak_bytes=peak_b,
                calls=calls,
            )
        else:
            entry["calls"] += calls
            entry["in_use_bytes"] = max(entry["in_use_bytes"], in_use)
            entry["peak_bytes"] = max(entry["peak_bytes"], peak_b)

    return dict(
        programs=list(programs.values()),
        stages=stages,
        receipts=receipts,
        run=run_info,
    )


# ---------------------------------------------------------------------------
# 2. XLA buffer-assignment.txt parser (CUDA, ROCm, CPU)
# ---------------------------------------------------------------------------

_TOTAL_BYTES_RE = re.compile(r"Total\s+bytes(?:\s+used)?\s*:\s*(\d+)", re.IGNORECASE)
_PEAK_BYTES_RE = re.compile(
    r"(?:Peak\s+memory|Peak\s+bytes|Maximum\s+heap\s+size)\s*:\s*(\d+)", re.IGNORECASE
)
_ALLOC_HEADER_RE = re.compile(
    r"^\s*allocation\s+(?P<id>\d+)\s*:\s*size\s+(?P<size>\d+)\b(?P<rest>.*)$"
)
# Matches modern JAX 0.12 CPU/GPU and classic CUDA/ROCm value lines:
#   value: <6 dot_general.4 @0> (size=32768,offset=0): c64[64,64]{1,0}
#   value: <14 %custom-call.3 {0} @0> (size=1048576, offset=0): c128[256,256]{1,0}
#   value: <5 %fusion.1 (size=1073741824,offset=0): c128[8,4096,2048]{2,1,0}>
_VALUE_LINE_RE = re.compile(
    r"^\s*value\s*:\s*<\s*\d+\s+%?(?P<op>[^\s>@({]+)"
    r"[^(\n]*\(\s*size\s*=\s*(?P<size>\d+)\s*,\s*offset\s*=\s*(?P<offset>\d+)\s*\)"
    r"\s*:\s*(?P<dtype>[a-z]+\d+)\[(?P<dims>[\d,\s]*)\]"
)
_ALLOC_SHAPE_RE = re.compile(r"\|(?P<dtype>[a-z]+\d+)\[(?P<dims>[\d,\s]*)\]\|")


def _classify_alloc_role(rest: str) -> str:
    low = rest.lower()
    if "preallocated-temp" in low or "preallocated temp" in low:
        return "preallocated temp"
    if "parameter" in low:
        return "parameter"
    if "output" in low or "maybe-live-out" in low:
        return "output"
    if "constant" in low:
        return "constant"
    if "thread-local" in low:
        return "thread-local"
    return "temp"


def parse_buffer_assignment_text(text: str, *, module_name: str = "") -> dict[str, Any]:
    """Parse one XLA ``*after_optimizations-buffer-assignment.txt`` payload.

    Works identically across CUDA, ROCm, and CPU XLA dumps.  Extracts total
    bytes, peak memory, per-role totals, and the **top-10 allocations by size**
    with HLO op name, shape, dtype, and role (``parameter``, ``output``,
    ``preallocated temp``).
    """
    total_m = _TOTAL_BYTES_RE.search(text)
    peak_m = _PEAK_BYTES_RE.search(text)

    alloc_sum = 0
    role_totals = collections.Counter()
    alloc_items: list[dict[str, Any]] = []

    cur_alloc: dict[str, Any] | None = None
    cur_values: list[dict[str, Any]] = []

    def _flush_alloc() -> None:
        if cur_alloc is None:
            return
        if cur_values:
            # Deduplicate identical (op, shape, size, offset) entries within an allocation.
            seen = set()
            for v in cur_values:
                key = (v["op"], v["dtype"], v["shape"], v["size_bytes"], v["offset_bytes"])
                if key not in seen:
                    seen.add(key)
                    alloc_items.append(v)
        else:
            alloc_items.append(
                dict(
                    allocation_id=cur_alloc["id"],
                    size_bytes=cur_alloc["size_bytes"],
                    offset_bytes=0,
                    role=cur_alloc["role"],
                    op=cur_alloc["fallback_op"],
                    dtype=cur_alloc["fallback_dtype"],
                    shape=cur_alloc["fallback_shape"],
                )
            )

    for line in text.splitlines():
        hm = _ALLOC_HEADER_RE.match(line)
        if hm:
            _flush_alloc()
            alloc_id = int(hm.group("id"))
            size_b = int(hm.group("size"))
            rest = hm.group("rest")
            role = _classify_alloc_role(rest)
            alloc_sum += size_b
            role_totals[role] += size_b
            sm = _ALLOC_SHAPE_RE.search(rest)
            fb_dtype = sm.group("dtype") if sm else ""
            fb_shape = f"{fb_dtype}[{sm.group('dims').replace(' ', '')}]" if sm else ""
            cur_alloc = dict(
                id=alloc_id,
                size_bytes=size_b,
                role=role,
                fallback_op=f"allocation.{alloc_id}",
                fallback_dtype=fb_dtype,
                fallback_shape=fb_shape,
            )
            cur_values = []
            continue
        if cur_alloc is None:
            continue
        vm = _VALUE_LINE_RE.match(line)
        if vm:
            dtype = vm.group("dtype")
            dims = vm.group("dims").replace(" ", "")
            cur_values.append(
                dict(
                    allocation_id=cur_alloc["id"],
                    size_bytes=int(vm.group("size")),
                    offset_bytes=int(vm.group("offset")),
                    role=cur_alloc["role"],
                    op=vm.group("op"),
                    dtype=dtype,
                    shape=f"{dtype}[{dims}]",
                )
            )

    _flush_alloc()

    total_bytes = int(total_m.group(1)) if total_m else int(alloc_sum)
    peak_bytes = int(peak_m.group(1)) if peak_m else int(total_bytes)

    top_allocs = sorted(
        alloc_items,
        key=lambda a: (-int(a["size_bytes"]), a["role"], a["op"]),
    )[:10]

    return dict(
        module=str(module_name),
        program=_normalize_prog_name(module_name),
        total_bytes=total_bytes,
        peak_bytes=peak_bytes,
        temp_bytes=int(role_totals.get("preallocated temp", 0) + role_totals.get("temp", 0)),
        argument_bytes=int(role_totals.get("parameter", 0)),
        output_bytes=int(role_totals.get("output", 0)),
        constant_bytes=int(role_totals.get("constant", 0)),
        top_allocations=top_allocs,
    )


def parse_xla_dump_dir(dump_dir: Path) -> list[dict[str, Any]]:
    """Parse every ``*after_optimizations-buffer-assignment.txt`` directly inside ``dump_dir``."""
    if not dump_dir.is_dir():
        raise FileNotFoundError(f"XLA dump directory not found: {dump_dir}")
    files = sorted(dump_dir.glob("*after_optimizations-buffer-assignment.txt"))
    out: list[dict[str, Any]] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        mod = path.name.replace("-buffer-assignment.txt", "")
        parsed = parse_buffer_assignment_text(text, module_name=mod)
        # Supplement total_bytes from sibling memory-usage-report.txt when absent in CPU dumps.
        report_path = path.with_name(
            path.name.replace("-buffer-assignment.txt", "-memory-usage-report.txt")
        )
        if report_path.is_file() and not _TOTAL_BYTES_RE.search(text):
            rtxt = report_path.read_text(encoding="utf-8", errors="replace")
            rm = _TOTAL_BYTES_RE.search(rtxt)
            if rm:
                parsed["total_bytes"] = max(parsed["total_bytes"], int(rm.group(1)))
                parsed["peak_bytes"] = max(parsed["peak_bytes"], parsed["total_bytes"])
        parsed["file"] = path.name
        out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# 3. tools/transfer_census.py JSON parser
# ---------------------------------------------------------------------------


def parse_census(path: Path) -> dict[str, Any]:
    """Parse ``tools/transfer_census.py`` ``rank0.json``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    donated_warnings = 0
    donated_samples: list[str] = []
    total_warnings = 0
    host_sync_count = 0
    h2d_count = 0
    h2d_bytes = 0
    d2h_count = 0
    d2h_bytes = 0
    compile_misses = 0

    for row in rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind", ""))
        n = int(row.get("n", 0) or 0)
        b = int(row.get("bytes", 0) or 0)
        if kind.startswith("warn"):
            total_warnings += n
            extras = [str(e) for e in (row.get("extra") or ())]
            donated_hits = [e for e in extras if "donated" in e.lower()]
            if donated_hits:
                # If all recorded extra messages for this bucket are donated warnings, attribute `n`.
                if len(donated_hits) == len(extras):
                    donated_warnings += n
                else:
                    donated_warnings += len(donated_hits)
                for msg in donated_hits:
                    if len(donated_samples) < 10 and msg not in donated_samples:
                        donated_samples.append(msg)
        elif kind.startswith("sync"):
            host_sync_count += n
        elif kind.startswith("h2d"):
            h2d_count += n
            h2d_bytes += b
        elif kind.startswith("d2h"):
            d2h_count += n
            d2h_bytes += b
        elif kind == "compile:miss":
            compile_misses += n

    return dict(
        wall_s=float(data.get("wall", 0.0) or 0.0),
        donated_warnings=donated_warnings,
        donated_samples=donated_samples,
        total_warnings=total_warnings,
        host_sync_count=host_sync_count,
        h2d_count=h2d_count,
        h2d_bytes=h2d_bytes,
        d2h_count=d2h_count,
        d2h_bytes=d2h_bytes,
        compile_misses=compile_misses,
    )


# ---------------------------------------------------------------------------
# 4. JAX_LOG_COMPILES=1 log parser
# ---------------------------------------------------------------------------

_XLA_COMPILE_RE = re.compile(
    r"Finished XLA compilation of\s+(?P<name>\S+.*?)\s+in\s+(?P<sec>[0-9]+(?:\.[0-9]+)?)\s+sec"
)
_TRACE_RE = re.compile(
    r"Finished tracing(?:\s+\+\s+transforming)?\s+(?P<name>\S+.*?)\s+for\s+\S+\s+in\s+"
    r"(?P<sec>[0-9]+(?:\.[0-9]+)?)\s+sec"
)
_COMPILING_RE = re.compile(
    r"Compiling\s+(?P<name>\S+)\s+with global shapes and types\s+(?P<sig>.+?)\.\s*(?:Argument|$)"
)
_PERSISTENT_HIT_RE = re.compile(r"Persistent compilation cache hit", re.IGNORECASE)


def parse_compile_log(path: Path) -> dict[str, Any]:
    """Parse ``JAX_LOG_COMPILES=1`` stderr/stdout log for compile times & duplicate recompiles."""
    xla_compiles: list[dict[str, Any]] = []
    trace_total_s = 0.0
    xla_total_s = 0.0
    persistent_hits = 0
    sig_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    name_counts: collections.Counter[str] = collections.Counter()

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if _PERSISTENT_HIT_RE.search(line):
                persistent_hits += 1
            cm = _COMPILING_RE.search(line)
            if cm:
                fn = cm.group("name").strip()
                sig = cm.group("sig").strip()
                sig_counts[(fn, sig)] += 1
                name_counts[fn] += 1
            xm = _XLA_COMPILE_RE.search(line)
            if xm:
                sec = float(xm.group("sec"))
                xla_total_s += sec
                xla_compiles.append(dict(name=xm.group("name").strip(), seconds=sec))
            tm = _TRACE_RE.search(line)
            if tm:
                trace_total_s += float(tm.group("sec"))

    exact_duplicates = [
        dict(name=fn, signature=sig, count=cnt)
        for (fn, sig), cnt in sorted(sig_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt > 1
    ]
    multi_shape_recompiles = [
        dict(name=fn, count=cnt)
        for fn, cnt in sorted(name_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt > 1
    ]

    return dict(
        compile_count=len(xla_compiles),
        total_xla_s=xla_total_s,
        total_trace_s=trace_total_s,
        persistent_hits=persistent_hits,
        exact_duplicate_count=sum(d["count"] - 1 for d in exact_duplicates),
        multi_shape_count=sum(d["count"] - 1 for d in multi_shape_recompiles),
        exact_duplicates=exact_duplicates,
        multi_shape_recompiles=multi_shape_recompiles,
        compiles=sorted(xla_compiles, key=lambda r: -r["seconds"]),
    )


# ---------------------------------------------------------------------------
# Ledger assembly & emission
# ---------------------------------------------------------------------------


def build_ledger(
    *,
    memtrace: dict[str, Any] | None = None,
    xla_dumps: list[dict[str, Any]] | None = None,
    census: dict[str, Any] | None = None,
    compile_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge memtrace, XLA buffer assignments, census, and compile log into one ledger."""
    xla_by_norm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for mod in (xla_dumps or ()):
        xla_by_norm[mod["program"]].append(mod)

    used_xla: set[int] = set()
    entries: list[dict[str, Any]] = []

    for prog in (memtrace or {}).get("programs", ()):
        norm = _normalize_prog_name(prog["program"])
        matched = None
        for cand in xla_by_norm.get(norm, ()):
            if id(cand) not in used_xla:
                matched = cand
                used_xla.add(id(cand))
                break
        if matched is None and xla_by_norm.get(norm):
            matched = xla_by_norm[norm][0]
        rec = dict(prog)
        rec["source"] = "memtrace+xla" if matched else "memtrace"
        rec["xla_module"] = matched["module"] if matched else ""
        rec["xla_total_bytes"] = int(matched["total_bytes"]) if matched else 0
        rec["xla_peak_bytes"] = int(matched["peak_bytes"]) if matched else 0
        rec["top_allocations"] = list(matched["top_allocations"]) if matched else []
        rec["sort_bytes"] = max(
            int(rec["total_bytes"]), int(rec["xla_peak_bytes"]), int(rec["xla_total_bytes"])
        )
        entries.append(rec)

    for mod in (xla_dumps or ()):
        if id(mod) in used_xla:
            continue
        temp_b = int(mod["temp_bytes"])
        arg_b = int(mod["argument_bytes"])
        out_b = int(mod["output_bytes"])
        total_b = int(mod["total_bytes"])
        peak_b = int(mod["peak_bytes"])
        entries.append(
            dict(
                stage="-",
                program=mod["program"] or mod["module"],
                temp_bytes=temp_b,
                argument_bytes=arg_b,
                output_bytes=out_b,
                alias_bytes=0,
                new_bytes=temp_b + out_b,
                total_bytes=total_b,
                in_use_bytes=0,
                peak_bytes=peak_b,
                calls=0,
                source="xla_dump",
                xla_module=mod["module"],
                xla_total_bytes=total_b,
                xla_peak_bytes=peak_b,
                top_allocations=list(mod["top_allocations"]),
                sort_bytes=max(total_b, peak_b),
            )
        )

    entries.sort(key=lambda r: (-int(r["sort_bytes"]), -int(r["temp_bytes"]), r["program"]))
    return dict(
        executables=entries,
        stages=(memtrace or {}).get("stages", {}),
        census=census,
        compile_log=compile_log,
    )


def render_markdown(ledger: dict[str, Any], *, label: str = "hbm_ledger") -> str:
    """Render a sorted Markdown HBM summary + top-10 HLO allocations for top-5 executables."""
    exes = ledger["executables"]
    stages = ledger.get("stages") or {}
    census = ledger.get("census")
    clog = ledger.get("compile_log")

    max_total = max((int(e["sort_bytes"]) for e in exes), default=0)
    max_temp = max((int(e["temp_bytes"]) for e in exes), default=0)

    lines: list[str] = [
        f"# LORRAX HBM Ledger (`{label}`)",
        "",
        f"- **Executables indexed:** {len(exes)}",
        f"- **Heaviest executable peak/total:** {_fmt_bytes(max_total)} (max temp: {_fmt_bytes(max_temp)})",
    ]
    if census is not None:
        lines.append(
            f"- **Census:** donated-buffer warnings={census['donated_warnings']}, "
            f"host syncs={census['host_sync_count']}, "
            f"H2D={census['h2d_count']} ({_fmt_bytes(census['h2d_bytes'])}), "
            f"D2H={census['d2h_count']} ({_fmt_bytes(census['d2h_bytes'])})"
        )
    if clog is not None:
        lines.append(
            f"- **Compiles:** {clog['compile_count']} XLA compiles "
            f"({clog['total_xla_s']:.2f} s XLA, {clog['total_trace_s']:.2f} s trace, "
            f"{clog['persistent_hits']} cache hits), "
            f"duplicate recompiles={clog['exact_duplicate_count']} exact / "
            f"{clog['multi_shape_count']} multi-shape"
        )

    lines.extend([
        "",
        "## Per-Executable HBM Summary (sorted heaviest first)",
        "",
        "| Rank | Stage | Program | Total | Temp | Arg | Out | Alias | New | Peak/XLA | Calls |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, e in enumerate(exes, 1):
        peak_col = max(int(e["peak_bytes"]), int(e["xla_peak_bytes"]))
        lines.append(
            f"| {idx} | `{e['stage']}` | `{e['program']}` | "
            f"{_fmt_bytes(e['total_bytes'])} | {_fmt_bytes(e['temp_bytes'])} | "
            f"{_fmt_bytes(e['argument_bytes'])} | {_fmt_bytes(e['output_bytes'])} | "
            f"{_fmt_bytes(e['alias_bytes'])} | {_fmt_bytes(e['new_bytes'])} | "
            f"{_fmt_bytes(peak_col)} | {e['calls']} |"
        )

    # Top-10 HLO allocations for the top-5 heaviest executables that carry XLA dumps.
    heavy_with_allocs = [e for e in exes if e.get("top_allocations")][:5]
    if heavy_with_allocs:
        lines.extend(["", "## Top-10 HLO Allocations (Top-5 Heaviest Executables)"])
        for rank, e in enumerate(heavy_with_allocs, 1):
            mod_label = e["xla_module"] or e["program"]
            lines.extend([
                "",
                f"### #{rank} `{mod_label}` "
                f"(total {_fmt_bytes(e['xla_total_bytes'] or e['total_bytes'])}, "
                f"peak {_fmt_bytes(e['xla_peak_bytes'] or e['peak_bytes'])})",
                "",
                "| # | Size | Role | HLO Op | Dtype | Shape |",
                "|---:|---:|---|---|---|---|",
            ])
            for j, a in enumerate(e["top_allocations"][:10], 1):
                lines.append(
                    f"| {j} | {_fmt_bytes(a['size_bytes'])} | {a['role']} | "
                    f"`{a['op']}` | `{a['dtype']}` | `{a['shape']}` |"
                )

    if stages:
        lines.extend([
            "",
            "## Stage High-Water Summary",
            "",
            "| Stage | Measured | Live Peak | In-Use Peak | Priced | Calls | Wall (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for st, s in sorted(stages.items(), key=lambda kv: -max(kv[1]["measured_bytes"], kv[1]["peak_bytes"])):
            lines.append(
                f"| `{st}` | {_fmt_bytes(s['measured_bytes'])} | {_fmt_bytes(s['live_bytes'])} | "
                f"{_fmt_bytes(s['in_use_bytes'])} | {_fmt_bytes(s['priced_bytes'])} | "
                f"{s['calls']} | {s['wall_s']:.2f} |"
            )

    if clog is not None and (clog["exact_duplicates"] or clog["multi_shape_recompiles"]):
        lines.extend(["", "## Duplicate Recompile Warnings", ""])
        for dup in clog["exact_duplicates"][:10]:
            lines.append(
                f"- **EXACT DUPLICATE** (`{dup['count']}x`): `{dup['name']}` — `{dup['signature'][:120]}`"
            )
        for ms in clog["multi_shape_recompiles"][:10]:
            lines.append(f"- Multi-shape compile (`{ms['count']}x`): `{ms['name']}`")

    return "\n".join(lines) + "\n"


def build_metrics_json(ledger: dict[str, Any], *, label: str = "hbm_ledger") -> dict[str, Any]:
    """Build a ``tools/regression_gate.py``-compatible ``metrics.json`` document.

    Every non-metadata leaf is a finite non-negative float/int (lower is better).
    """
    exes = ledger["executables"]
    stages = ledger.get("stages") or {}
    census = ledger.get("census")
    clog = ledger.get("compile_log")

    def _gb(val: float | int) -> float:
        out = float(val) / _GB
        return round(out, 6) if math.isfinite(out) and out >= 0.0 else 0.0

    doc: dict[str, Any] = {
        "label": str(label),
        "units": "GB / seconds / counts",
        "hbm_gb": {
            "max_executable_total": _gb(max((e["total_bytes"] for e in exes), default=0)),
            "max_executable_temp": _gb(max((e["temp_bytes"] for e in exes), default=0)),
            "max_executable_new": _gb(max((e["new_bytes"] for e in exes), default=0)),
            "max_xla_peak": _gb(max((e["xla_peak_bytes"] for e in exes), default=0)),
            "max_stage_measured": _gb(
                max((max(s["measured_bytes"], s["peak_bytes"]) for s in stages.values()), default=0)
            ),
        },
    }
    if stages:
        doc["stages"] = {
            _sanitize_metric_key(st): _gb(max(s["measured_bytes"], s["peak_bytes"]))
            for st, s in sorted(stages.items())
        }
    if census is not None:
        doc["census"] = {
            "donated_warnings": int(census["donated_warnings"]),
            "host_syncs": int(census["host_sync_count"]),
            "h2d_count": int(census["h2d_count"]),
            "d2h_count": int(census["d2h_count"]),
            "h2d_mb": round(float(census["h2d_bytes"]) / 1e6, 6),
            "d2h_mb": round(float(census["d2h_bytes"]) / 1e6, 6),
        }
    if clog is not None:
        doc["compile"] = {
            "total_xla_s": round(float(clog["total_xla_s"]), 6),
            "total_trace_s": round(float(clog["total_trace_s"]), 6),
            "compile_count": int(clog["compile_count"]),
            "exact_duplicate_recompiles": int(clog["exact_duplicate_count"]),
        }
    return doc


def write_ledger_outputs(
    ledger: dict[str, Any],
    out_dir: Path,
    *,
    label: str = "hbm_ledger",
) -> dict[str, Path]:
    """Write ``hbm_ledger.jsonl``, ``hbm_ledger.md``, and ``metrics.json`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "hbm_ledger.jsonl"
    md_path = out_dir / "hbm_ledger.md"
    metrics_path = out_dir / "metrics.json"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for entry in ledger["executables"]:
            clean = {k: v for k, v in entry.items() if k != "sort_bytes"}
            fh.write(json.dumps(clean) + "\n")

    md_path.write_text(render_markdown(ledger, label=label), encoding="utf-8")
    metrics_path.write_text(
        json.dumps(build_metrics_json(ledger, label=label), indent=2) + "\n",
        encoding="utf-8",
    )
    return dict(jsonl=jsonl_path, markdown=md_path, metrics=metrics_path)


# ---------------------------------------------------------------------------
# Built-in self-test
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    """Exercise all parsers, output formats, and ``regression_gate.py`` compatibility."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Synthetic LORRAX_MEMORY_TRACE (nested sections + runs)
        mem_path = root / "memtrace.jsonl"
        mem_recs = [
            {
                "name": "gw_jax.isdf",
                "depth": 0,
                "open": {"live": 1000, "in_use": 1000, "peak": 1000},
                "peak": {"live": 500_000_000, "in_use": 600_000_000, "peak": 900_000_000},
                "close": {"live": 200_000_000, "in_use": 200_000_000, "peak": 900_000_000},
                "runs": [
                    {
                        "program": "jit_face_step",
                        "temp": 400_000_000,
                        "argument": 300_000_000,
                        "output": 200_000_000,
                        "alias": 200_000_000,
                    },
                ],
                "measured": 850_000_000,
                "t_open": 100.0,
                "t_close": 105.0,
            },
            {
                "name": "isdf.mubatch_v",
                "depth": 1,
                "open": {"live": 100_000_000, "in_use": 100_000_000, "peak": 100_000_000},
                "peak": {"live": 450_000_000, "in_use": 550_000_000, "peak": 850_000_000},
                "close": {"live": 200_000_000, "in_use": 200_000_000, "peak": 850_000_000},
                "runs": [
                    {
                        "program": "jit_face_step",
                        "temp": 400_000_000,
                        "argument": 300_000_000,
                        "output": 200_000_000,
                        "alias": 200_000_000,
                    },
                ],
                "measured": 820_000_000,
                "t_open": 101.0,
                "t_close": 104.0,
            },
            {"run": {"budget": 63.4e9}, "receipts": []},
        ]
        mem_path.write_text("\n".join(json.dumps(r) for r in mem_recs) + "\n", encoding="utf-8")

        # 2. Synthetic CUDA + ROCm XLA buffer-assignment dumps
        dump_dir = root / "xla_dump"
        dump_dir.mkdir()
        cuda_ba = """BufferAssignment:
Total bytes used: 900000000 (858.3MiB)
Peak memory: 880000000 (839.2MiB)
allocation 0: size 300000000, parameter 0, shape |c128[4,1024,1024]| at ShapeIndex {}:
 value: <0 param.0 @0> (size=300000000,offset=0): c128[4,1024,1024]{2,1,0}
allocation 1: size 200000000, output shape is |c128[4,1024,1024]|, maybe-live-out:
 value: <9 custom-call.9 @0> (size=200000000,offset=0): c128[4,1024,1024]{2,1,0}
allocation 2: size 400000000, preallocated-temp:
 value: <5 %all-gather.5 @0> (size=250000000,offset=0): c128[4,2048,1024]{2,1,0}
 value: <7 %fusion.7 @0> (size=150000000,offset=250000000): f64[2048,2048]{1,0}
"""
        (dump_dir / "module_0001.jit_face_step.gpu_after_optimizations-buffer-assignment.txt").write_text(
            cuda_ba, encoding="utf-8"
        )
        rocm_ba = """BufferAssignment:
Total bytes used: 1200000000 (1.12GiB)
Maximum heap size: 1150000000 bytes
allocation 0: size 800000000, color 0, preallocated temp:
 value: <12 %transpose.12 (size=800000000,offset=0): c128[8192,8192]{1,0}>
allocation 1: size 400000000, parameter 0, shape |c128[4096,4096]| at ShapeIndex {}:
 value: <0 args_0 @0> (size=400000000,offset=0): c128[4096,4096]{1,0}
"""
        (dump_dir / "module_0002.jit_stats.rocm_after_optimizations-buffer-assignment.txt").write_text(
            rocm_ba, encoding="utf-8"
        )

        # 3. Synthetic census JSON
        census_path = root / "rank0.json"
        census_path.write_text(
            json.dumps(
                {
                    "wall": 12.5,
                    "rows": [
                        {
                            "kind": "warn:UserWarning",
                            "stage": "gw_jax.isdf",
                            "site": ["src/isdf/zeta_mubatch.py:1877:step"],
                            "n": 2,
                            "bytes": 0,
                            "extra": ["Some donated buffers were not usable: ShapedArray(complex128[4,64,64])"],
                        },
                        {"kind": "sync:block_until_ready", "stage": "gw_jax.isdf", "site": [], "n": 4, "bytes": 0},
                        {"kind": "h2d_jit_arg", "stage": "gw_jax.isdf", "site": [], "n": 3, "bytes": 12_000_000},
                        {"kind": "d2h", "stage": "gw_jax.isdf", "site": [], "n": 5, "bytes": 4_000_000},
                    ],
                }
            ),
            encoding="utf-8",
        )

        # 4. Synthetic JAX_LOG_COMPILES=1 log
        clog_path = root / "stderr.log"
        clog_path.write_text(
            "Finished tracing face_step for jit in 0.120 sec\n"
            "Compiling jit(face_step) with global shapes and types (ShapedArray(complex128[4,64,64]),).\n"
            "Finished XLA compilation of jit(face_step) in 1.250 sec\n"
            "Compiling jit(face_step) with global shapes and types (ShapedArray(complex128[4,64,64]),).\n"
            "Finished XLA compilation of jit(face_step) in 1.100 sec\n"
            "Persistent compilation cache hit for jit(stats)\n",
            encoding="utf-8",
        )

        out_dir = root / "out"
        rc = main([
            "--out", str(out_dir),
            "--memtrace", str(mem_path),
            "--xla-dump", str(dump_dir),
            "--census", str(census_path),
            "--compile-log", str(clog_path),
            "--label", "self_test",
        ])
        assert rc == 0, rc
        assert (out_dir / "hbm_ledger.jsonl").is_file()
        assert (out_dir / "hbm_ledger.md").is_file()
        assert (out_dir / "metrics.json").is_file()

        jsonl_rows = [json.loads(l) for l in (out_dir / "hbm_ledger.jsonl").read_text().splitlines() if l.strip()]
        assert len(jsonl_rows) == 2, jsonl_rows
        assert jsonl_rows[0]["program"] == "stats" and jsonl_rows[0]["xla_total_bytes"] == 1_200_000_000
        assert jsonl_rows[1]["stage"] == "isdf.mubatch_v" and jsonl_rows[1]["calls"] == 1
        assert jsonl_rows[1]["top_allocations"][0]["op"] == "param.0"
        assert any(a["role"] == "preallocated temp" and a["op"] == "all-gather.5"
                   for a in jsonl_rows[1]["top_allocations"])

        md = (out_dir / "hbm_ledger.md").read_text()
        assert "Top-10 HLO Allocations" in md and "all-gather.5" in md and "transpose.12" in md
        assert "donated-buffer warnings=2" in md and "EXACT DUPLICATE" in md

        # Verify regression_gate.py compatibility directly!
        metrics = json.loads((out_dir / "metrics.json").read_text())
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import regression_gate as rg
        flat = rg.flatten_metrics(metrics, source="metrics.json")
        assert flat["hbm_gb.max_xla_peak"] > 0 and flat["census.donated_warnings"] == 2
        res = rg.evaluate_gate(metrics, metrics)
        assert res.passed and res.n_checked == len(flat), res

    print("ok   tools/hbm_ledger.py self-test (all parsers + outputs + regression_gate passed)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a backend-invariant per-executable HBM ledger for LORRAX runs."
    )
    parser.add_argument("--out", type=Path, help="Output directory for hbm_ledger.{jsonl,md} and metrics.json")
    parser.add_argument("--memtrace", type=Path, default=None, help="Path to LORRAX_MEMORY_TRACE JSONL")
    parser.add_argument("--xla-dump", type=Path, default=None, help="Directory with XLA buffer-assignment dumps")
    parser.add_argument("--census", type=Path, default=None, help="Path to tools/transfer_census.py rank0.json")
    parser.add_argument("--compile-log", type=Path, default=None, help="Path to JAX_LOG_COMPILES=1 log")
    parser.add_argument("--label", type=str, default="hbm_ledger", help="Label for report and metrics.json")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if args.out is None:
        parser.error("--out is required (unless --self-test is passed)")
    if not any((args.memtrace, args.xla_dump, args.census, args.compile_log)):
        parser.error("supply at least one of --memtrace, --xla-dump, --census, or --compile-log")

    memtrace = parse_memtrace(args.memtrace) if args.memtrace is not None else None
    xla_dumps = parse_xla_dump_dir(args.xla_dump) if args.xla_dump is not None else None
    census = parse_census(args.census) if args.census is not None else None
    clog = parse_compile_log(args.compile_log) if args.compile_log is not None else None

    ledger = build_ledger(memtrace=memtrace, xla_dumps=xla_dumps, census=census, compile_log=clog)
    written = write_ledger_outputs(ledger, args.out, label=args.label)
    print(f"hbm_ledger: wrote {written['jsonl']}, {written['markdown']}, {written['metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
