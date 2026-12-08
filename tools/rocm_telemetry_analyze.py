#!/usr/bin/env python3
"""4 Hz ``rocm-smi --json`` sidecar sampler and stage-aligned analyzer for Frontier.

Subcommands
-----------
- ``sample --out telemetry.jsonl [--interval 0.25]``
  Lightweight polling loop (clean ``SIGTERM``/``SIGINT`` handler) invoking
  ``rocm-smi --showuse --showmemuse --showmeminfo vram --showpower --showtemp --json``
  and stamping ``ts`` (epoch seconds) + ``host`` into JSON Lines.

- ``analyze --telemetry telemetry.jsonl [--memtrace memtrace.jsonl] --out summary.json``
  Computes per-GCD and per-stage ``mean_gpu_util_pct``, ``max_vram_gb`` (true
  physical VRAM including outside-arena ELPA/RCCL/HIP allocations),
  ``mean_power_w``, ``max_power_w``, and writes ``idle_intervals.csv``
  (contiguous bubbles ``> 50 ms`` with ``gpu_util < 5%``).

Pure Python stdlib; no JAX/NumPy required.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_GB = 1e9

_ROCM_SMI_ARGS = (
    "--showuse",
    "--showmemuse",
    "--showmeminfo",
    "vram",
    "--showpower",
    "--showtemp",
    "--json",
)


# ---------------------------------------------------------------------------
# rocm-smi JSON normalization
# ---------------------------------------------------------------------------


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if not text or text.upper() in ("N/A", "NA", "NONE", "UNKNOWN", "-"):
        return None
    # Strip trailing units such as "%", "W", "C" if present.
    text = text.rstrip("%WwCc ").strip()
    try:
        fval = float(text)
    except ValueError:
        return None
    return fval if math.isfinite(fval) else None


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract the outer JSON object from ``rocm-smi --json`` output (skipping warning preambles)."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _extract_card_metrics(card: dict[str, Any]) -> dict[str, float | None]:
    """Normalize one ``rocm-smi --json`` card dict across ROCm 5/6/7 key variants."""
    util = None
    mem_util = None
    vram_used_b = None
    vram_total_b = None
    power_w = None
    temp_c = None

    # Exact-key fast paths first, then case-insensitive fallback.
    for key, raw in card.items():
        lk = str(key).lower()
        val = _parse_float(raw)
        if val is None:
            continue
        if lk == "gpu use (%)" or ("gpu use" in lk and "%" in lk and "mem" not in lk):
            util = val
        elif "vram%" in lk or "gpu memory use" in lk or "gpu memory allocated" in lk:
            mem_util = val
        elif "vram total used memory" in lk:
            vram_used_b = val * (1e6 if "(mb)" in lk else (float(1 << 20) if "(mib)" in lk else 1.0))
        elif "vram total memory" in lk:
            vram_total_b = val * (1e6 if "(mb)" in lk else (float(1 << 20) if "(mib)" in lk else 1.0))
        elif "power" in lk and "(w)" in lk:
            # Prefer current socket/package power over average if both appear; keep first valid.
            if power_w is None or "current" in lk:
                power_w = val
        elif "temperature" in lk and "(c)" in lk:
            if temp_c is None or "junction" in lk:
                temp_c = val

    return dict(
        gpu_util_pct=util,
        mem_util_pct=mem_util,
        vram_used_gb=(vram_used_b / _GB) if vram_used_b is not None else None,
        vram_total_gb=(vram_total_b / _GB) if vram_total_b is not None else None,
        power_w=power_w,
        temp_c=temp_c,
    )


def parse_telemetry_line(record: dict[str, Any]) -> tuple[float, str, dict[str, dict[str, float | None]]] | None:
    """Parse one telemetry JSONL record into ``(ts, host, {gcd_id: metrics})``.

    Accepts nested ``{"ts": ..., "host": ..., "cards": {"card0": {...}}}``,
    Frontier sidecar ``{"t": ..., "smi": {"card0": {...}}}``, and flat
    ``{"ts": ..., "host": ..., "card0": {...}}`` layouts.  Skips ``"system"``
    metadata blocks and any entry with no recognized GPU telemetry fields.
    """
    ts = _parse_float(record.get("ts") if "ts" in record else record.get("t"))
    if ts is None:
        return None
    host = str(record.get("host", ""))
    if isinstance(record.get("cards"), dict):
        cards_raw = record["cards"]
    elif isinstance(record.get("smi"), dict):
        cards_raw = record["smi"]
    else:
        cards_raw = record
    parsed: dict[str, dict[str, float | None]] = {}
    for k, v in cards_raw.items():
        ks = str(k)
        if ks in ("ts", "t", "host", "cards", "smi", "error", "system") or not isinstance(v, dict):
            continue
        metrics = _extract_card_metrics(v)
        if all(val is None for val in metrics.values()):
            continue
        parsed[ks] = metrics
    return ts, host, parsed


# ---------------------------------------------------------------------------
# Subcommand 1: sample
# ---------------------------------------------------------------------------


def _poll_rocm_smi(rocm_smi_bin: str = "rocm-smi", timeout_s: float = 5.0) -> dict[str, Any] | None:
    proc = subprocess.run(
        [rocm_smi_bin, *_ROCM_SMI_ARGS],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        return None
    return _extract_json_object(proc.stdout)


def run_sample(
    out_path: Path,
    *,
    interval: float = 0.25,
    max_samples: int | None = None,
    duration_s: float | None = None,
    rocm_smi_bin: str = "rocm-smi",
    poll_fn=None,
) -> int:
    """Poll ``rocm-smi --json`` at ``1/interval`` Hz until SIGTERM/SIGINT or limits."""
    interval = max(0.01, float(interval))
    poller = poll_fn if poll_fn is not None else (lambda: _poll_rocm_smi(rocm_smi_bin))
    stop = threading.Event()

    def _handle_signal(_signum, _frame):
        stop.set()

    prev_term = prev_int = None
    in_main = threading.current_thread() is threading.main_thread()
    if in_main:
        prev_term = signal.signal(signal.SIGTERM, _handle_signal)
        prev_int = signal.signal(signal.SIGINT, _handle_signal)

    host = socket.gethostname()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    count = 0

    try:
        with out_path.open("a", encoding="utf-8") as fh:
            while not stop.is_set():
                if max_samples is not None and count >= int(max_samples):
                    break
                if duration_s is not None and (time.monotonic() - t_start) >= float(duration_s):
                    break
                t0 = time.monotonic()
                ts = time.time()
                try:
                    cards = poller()
                except Exception as exc:  # noqa: BLE001
                    cards = None
                    fh.write(json.dumps({"ts": ts, "host": host, "cards": {}, "error": str(exc)}) + "\n")
                    fh.flush()
                else:
                    if cards is not None:
                        fh.write(json.dumps({"ts": ts, "host": host, "cards": cards}) + "\n")
                        fh.flush()
                        count += 1
                if max_samples is not None and count >= int(max_samples):
                    break
                remaining = interval - (time.monotonic() - t0)
                if remaining > 0.0:
                    stop.wait(remaining)
    finally:
        if in_main:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: analyze
# ---------------------------------------------------------------------------


def _load_stage_windows(memtrace_path: Path) -> list[dict[str, Any]]:
    """Read ``(name, depth, t_open, t_close)`` windows from ``LORRAX_MEMORY_TRACE`` JSONL."""
    windows: list[dict[str, Any]] = []
    with memtrace_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or "name" not in rec:
                continue
            t0 = _parse_float(rec.get("t_open"))
            t1 = _parse_float(rec.get("t_close"))
            if t0 is None or t1 is None or t1 < t0:
                continue
            windows.append(
                dict(
                    stage=str(rec["name"]),
                    depth=int(rec.get("depth", 0) or 0),
                    t_open=t0,
                    t_close=t1,
                )
            )
    return windows


def _stage_at_time(ts: float, windows: list[dict[str, Any]]) -> str:
    """Return the deepest stage containing ``ts``, or ``""``."""
    best_depth = -1
    best_stage = ""
    for w in windows:
        if w["t_open"] <= ts <= w["t_close"] and w["depth"] >= best_depth:
            best_depth = w["depth"]
            best_stage = w["stage"]
    return best_stage


def _summarize_series(rows: list[dict[str, Any]]) -> dict[str, Any]:
    utils = [r["gpu_util_pct"] for r in rows if r["gpu_util_pct"] is not None]
    vrams = [r["vram_used_gb"] for r in rows if r["vram_used_gb"] is not None]
    totals = [r["vram_total_gb"] for r in rows if r["vram_total_gb"] is not None]
    powers = [r["power_w"] for r in rows if r["power_w"] is not None]
    temps = [r["temp_c"] for r in rows if r["temp_c"] is not None]
    return dict(
        samples=len(rows),
        mean_gpu_util_pct=round(sum(utils) / len(utils), 3) if utils else None,
        max_gpu_util_pct=round(max(utils), 3) if utils else None,
        max_vram_gb=round(max(vrams), 4) if vrams else None,
        mean_vram_gb=round(sum(vrams) / len(vrams), 4) if vrams else None,
        vram_total_gb=round(max(totals), 4) if totals else None,
        mean_power_w=round(sum(powers) / len(powers), 3) if powers else None,
        max_power_w=round(max(powers), 3) if powers else None,
        max_temp_c=round(max(temps), 2) if temps else None,
    )


def _find_idle_intervals(
    gcd: str,
    series: list[dict[str, Any]],
    *,
    idle_util_pct: float = 5.0,
    idle_min_ms: float = 50.0,
    stage_windows: list[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Detect contiguous idle bubbles (``gpu_util < idle_util_pct`` for ``> idle_min_ms``)."""
    n = len(series)
    if n == 0:
        return []
    ts_list = [r["ts"] for r in series]
    # Midpoint cell boundaries for unbiased discrete interval duration.
    dts = [ts_list[i + 1] - ts_list[i] for i in range(n - 1) if ts_list[i + 1] > ts_list[i]]
    med_dt = statistics.median(dts) if dts else 0.0

    def _cell_bounds(idx: int) -> tuple[float, float]:
        left = ts_list[0] if idx == 0 else 0.5 * (ts_list[idx - 1] + ts_list[idx])
        right = ts_list[-1] if idx == n - 1 else 0.5 * (ts_list[idx] + ts_list[idx + 1])
        if n == 1:
            return ts_list[0], ts_list[0]
        if idx == 0 and right <= left:
            right = left + med_dt
        return left, right

    intervals: list[dict[str, Any]] = []
    i = 0
    while i < n:
        util = series[i]["gpu_util_pct"]
        if util is None or util >= idle_util_pct:
            i += 1
            continue
        j = i
        while j + 1 < n:
            u_next = series[j + 1]["gpu_util_pct"]
            if u_next is not None and u_next < idle_util_pct:
                j += 1
            else:
                break
        t_start = _cell_bounds(i)[0]
        t_end = _cell_bounds(j)[1]
        dur_ms = (t_end - t_start) * 1000.0
        if dur_ms > idle_min_ms:
            chunk = series[i : j + 1]
            u_vals = [r["gpu_util_pct"] for r in chunk if r["gpu_util_pct"] is not None]
            v_vals = [r["vram_used_gb"] for r in chunk if r["vram_used_gb"] is not None]
            t_mid = 0.5 * (t_start + t_end)
            intervals.append(
                dict(
                    gcd=gcd,
                    stage=_stage_at_time(t_mid, stage_windows) if stage_windows else "",
                    t_start=round(t_start, 6),
                    t_end=round(t_end, 6),
                    duration_ms=round(dur_ms, 3),
                    mean_gpu_util_pct=round(sum(u_vals) / len(u_vals), 3) if u_vals else 0.0,
                    max_vram_gb=round(max(v_vals), 4) if v_vals else None,
                    samples=len(chunk),
                )
            )
        i = j + 1
    return intervals


def analyze_telemetry(
    telemetry_path: Path,
    *,
    memtrace_path: Path | None = None,
    idle_util_pct: float = 5.0,
    idle_min_ms: float = 50.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyze a ``rocm-smi --json`` JSONL trace, optionally aligned to ``memtrace.jsonl``."""
    by_host_gcd: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    hosts: set[str] = set()
    ts_min = math.inf
    ts_max = -math.inf

    with telemetry_path.open("r", encoding="utf-8", errors="replace") as fh:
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
            parsed = parse_telemetry_line(rec)
            if parsed is None:
                continue
            ts, host, cards = parsed
            if host:
                hosts.add(host)
            ts_min = min(ts_min, ts)
            ts_max = max(ts_max, ts)
            for gcd, metrics in cards.items():
                by_host_gcd[(host, gcd)].append(dict(ts=ts, **metrics))

    multi_host = len(hosts) > 1
    by_gcd: dict[str, list[dict[str, Any]]] = {}
    for (host, gcd), rows in by_host_gcd.items():
        key = f"{host}:{gcd}" if (multi_host and host) else gcd
        by_gcd.setdefault(key, []).extend(rows)

    for rows in by_gcd.values():
        rows.sort(key=lambda r: r["ts"])

    stage_windows = _load_stage_windows(memtrace_path) if memtrace_path is not None else []

    per_gcd: dict[str, dict[str, Any]] = {}
    all_idle: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for gcd in sorted(by_gcd):
        rows = by_gcd[gcd]
        all_rows.extend(rows)
        idle = _find_idle_intervals(
            gcd, rows, idle_util_pct=idle_util_pct, idle_min_ms=idle_min_ms,
            stage_windows=stage_windows,
        )
        all_idle.extend(idle)
        stats = _summarize_series(rows)
        idle_s = sum(iv["duration_ms"] for iv in idle) / 1000.0
        span_s = max(0.0, rows[-1]["ts"] - rows[0]["ts"]) if len(rows) >= 2 else 0.0
        stats["idle_count"] = len(idle)
        stats["idle_total_s"] = round(idle_s, 4)
        stats["busy_fraction"] = (
            round(max(0.0, min(1.0, 1.0 - idle_s / span_s)), 4) if span_s > 0.0 else None
        )
        per_gcd[gcd] = stats

    per_stage: dict[str, dict[str, Any]] = {}
    if stage_windows:
        by_stage_wins: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for w in stage_windows:
            by_stage_wins[w["stage"]].append(w)

        for st, wins in sorted(by_stage_wins.items()):
            st_rows: list[dict[str, Any]] = []
            st_per_gcd: dict[str, dict[str, Any]] = {}
            for gcd, rows in sorted(by_gcd.items()):
                matched = [r for r in rows if any(w["t_open"] <= r["ts"] <= w["t_close"] for w in wins)]
                if matched:
                    st_rows.extend(matched)
                    st_per_gcd[gcd] = _summarize_series(matched)
            st_summary = _summarize_series(st_rows)
            st_summary["wall_s"] = round(sum(w["t_close"] - w["t_open"] for w in wins), 4)
            st_summary["calls"] = len(wins)
            # Clip every idle bubble against this stage's windows so both leaf and
            # parent stages report exact idle-bubble overlap (no double-counting if
            # multiple windows overlap, by taking per-interval merged window overlap).
            stage_idle_s = 0.0
            merged_wins: list[tuple[float, float]] = []
            for w in sorted(wins, key=lambda x: (x["t_open"], x["t_close"])):
                if merged_wins and w["t_open"] <= merged_wins[-1][1]:
                    merged_wins[-1] = (merged_wins[-1][0], max(merged_wins[-1][1], w["t_close"]))
                else:
                    merged_wins.append((w["t_open"], w["t_close"]))
            for iv in all_idle:
                a0, a1 = iv["t_start"], iv["t_end"]
                for w0, w1 in merged_wins:
                    lo = max(a0, w0)
                    hi = min(a1, w1)
                    if hi > lo:
                        stage_idle_s += (hi - lo)
            st_summary["idle_total_s"] = round(stage_idle_s, 4)
            st_summary["per_gcd"] = st_per_gcd
            per_stage[st] = st_summary

    all_idle.sort(key=lambda iv: (iv["t_start"], iv["gcd"]))
    span_total = (ts_max - ts_min) if math.isfinite(ts_min) and math.isfinite(ts_max) else 0.0
    overall = _summarize_series(all_rows)
    overall["n_gcds"] = len(per_gcd)
    overall["duration_s"] = round(max(0.0, span_total), 4)
    overall["idle_count"] = len(all_idle)
    overall["idle_total_s"] = round(sum(iv["duration_ms"] for iv in all_idle) / 1000.0, 4)

    summary = dict(
        hosts=sorted(hosts),
        idle_threshold_pct=float(idle_util_pct),
        idle_min_ms=float(idle_min_ms),
        overall=overall,
        per_gcd=per_gcd,
        per_stage=per_stage,
    )
    return summary, all_idle


def write_idle_csv(intervals: list[dict[str, Any]], csv_path: Path) -> Path:
    """Write ``idle_intervals.csv``."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "gcd", "stage", "t_start", "t_end", "duration_ms",
        "mean_gpu_util_pct", "max_vram_gb", "samples",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in intervals:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
    return csv_path


# ---------------------------------------------------------------------------
# Built-in self-test
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    """Unit-test ``sample``, ``analyze``, stage alignment, and ``idle_intervals.csv``."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tel_path = root / "telemetry.jsonl"
        mem_path = root / "memtrace.jsonl"
        out_path = root / "summary.json"

        # Realistic Frontier MI250X dual-GCD payload (card1 reports "N/A" package power).
        samples = [
            (1000.00, 92, 40_000_000_000, "410.0", 90, 42_000_000_000, "N/A"),
            (1000.25, 96, 48_500_000_000, "435.0", 94, 51_200_000_000, "N/A"),
            (1000.50, 2,  48_500_000_000, "140.0", 1,  51_200_000_000, "N/A"),
            (1000.75, 0,  48_500_000_000, "135.0", 0,  51_200_000_000, "N/A"),
            (1001.00, 88, 55_000_000_000, "420.0", 85, 56_800_000_000, "N/A"),
            (1001.25, 91, 58_200_000_000, "445.0", 89, 59_100_000_000, "N/A"),
        ]
        lines = []
        for ts, u0, v0, p0, u1, v1, p1 in samples:
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "host": "frontier0123",
                        "cards": {
                            "card0": {
                                "GPU use (%)": str(u0),
                                "GPU Memory Allocated (VRAM%)": "70",
                                "VRAM Total Memory (B)": "68702699520",
                                "VRAM Total Used Memory (B)": str(v0),
                                "Average Graphics Package Power (W)": p0,
                                "Temperature (Sensor junction) (C)": "66.0",
                            },
                            "card1": {
                                "GPU use (%)": str(u1),
                                "GPU Memory Allocated (VRAM%)": "74",
                                "VRAM Total Memory (B)": "68702699520",
                                "VRAM Total Used Memory (B)": str(v1),
                                "Average Graphics Package Power (W)": p1,
                                "Temperature (Sensor junction) (C)": "68.0",
                            },
                        },
                    }
                )
            )
        tel_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        mem_path.write_text(
            "\n".join(
                [
                    json.dumps({"name": "gw_jax.isdf", "depth": 0, "t_open": 999.9, "t_close": 1000.85}),
                    json.dumps({"name": "W.exec", "depth": 0, "t_open": 1000.86, "t_close": 1001.40}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        rc = main([
            "analyze",
            "--telemetry", str(tel_path),
            "--memtrace", str(mem_path),
            "--out", str(out_path),
        ])
        assert rc == 0, rc
        summary = json.loads(out_path.read_text())
        assert summary["hosts"] == ["frontier0123"]
        assert summary["per_gcd"]["card0"]["max_vram_gb"] == 58.2
        assert summary["per_gcd"]["card1"]["max_vram_gb"] == 59.1
        assert summary["per_gcd"]["card0"]["max_power_w"] == 445.0
        assert summary["per_gcd"]["card1"]["mean_power_w"] is None
        assert summary["per_stage"]["W.exec"]["max_vram_gb"] == 59.1
        assert summary["per_stage"]["gw_jax.isdf"]["max_vram_gb"] == 51.2

        idle_csv = out_path.parent / "idle_intervals.csv"
        assert idle_csv.is_file()
        with idle_csv.open("r", encoding="utf-8") as fh:
            idle_rows = list(csv.DictReader(fh))
        assert len(idle_rows) == 2, idle_rows  # one 500ms bubble per GCD
        assert all(abs(float(r["duration_ms"]) - 500.0) < 1e-3 for r in idle_rows), idle_rows
        assert all(r["stage"] == "gw_jax.isdf" for r in idle_rows), idle_rows

        # Verify bounded sampler loop with mock poller
        sample_out = root / "sampled.jsonl"
        calls = [0]

        def _mock_poll():
            calls[0] += 1
            return {"card0": {"GPU use (%)": "50", "VRAM Total Used Memory (B)": "1000000000"}}

        assert run_sample(sample_out, interval=0.01, max_samples=2, poll_fn=_mock_poll) == 0
        assert calls[0] == 2
        sampled = [json.loads(l) for l in sample_out.read_text().splitlines() if l.strip()]
        assert len(sampled) == 2 and "ts" in sampled[0] and "host" in sampled[0]

    print("ok   tools/rocm_telemetry_analyze.py self-test (sample + analyze + idle_intervals.csv passed)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="4 Hz rocm-smi --json sidecar sampler and memtrace-aligned analyzer."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests and exit")
    sub = parser.add_subparsers(dest="cmd")

    p_s = sub.add_parser("sample", help="Poll rocm-smi --json into a JSONL telemetry file")
    p_s.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    p_s.add_argument("--interval", type=float, default=0.25, help="Polling interval in seconds (default: 0.25)")
    p_s.add_argument("--max-samples", type=int, default=None, help="Optional maximum sample count")
    p_s.add_argument("--duration", type=float, default=None, help="Optional maximum wall duration (seconds)")
    p_s.add_argument("--rocm-smi-bin", type=str, default="rocm-smi", help="Path to rocm-smi executable")

    p_a = sub.add_parser("analyze", help="Analyze telemetry JSONL and align with memtrace stages")
    p_a.add_argument("--telemetry", type=Path, required=True, help="Input telemetry JSONL from `sample`")
    p_a.add_argument("--memtrace", type=Path, default=None, help="Optional LORRAX_MEMORY_TRACE JSONL")
    p_a.add_argument("--out", type=Path, required=True, help="Output summary JSON path")
    p_a.add_argument("--idle-csv", type=Path, default=None, help="Output idle_intervals.csv path (default: beside --out)")
    p_a.add_argument("--idle-util-pct", type=float, default=5.0, help="GPU util threshold (%) for idle bubbles (default: 5.0)")
    p_a.add_argument("--idle-min-ms", type=float, default=50.0, help="Minimum contiguous idle duration in ms (default: 50.0)")

    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.cmd == "sample":
        return run_sample(
            args.out,
            interval=args.interval,
            max_samples=args.max_samples,
            duration_s=args.duration,
            rocm_smi_bin=args.rocm_smi_bin,
        )
    if args.cmd == "analyze":
        summary, intervals = analyze_telemetry(
            args.telemetry,
            memtrace_path=args.memtrace,
            idle_util_pct=args.idle_util_pct,
            idle_min_ms=args.idle_min_ms,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_path = args.idle_csv if args.idle_csv is not None else (args.out.parent / "idle_intervals.csv")
        write_idle_csv(intervals, csv_path)
        print(
            f"rocm_telemetry_analyze: wrote {args.out} and {csv_path} "
            f"({summary['overall']['n_gcds']} GCDs, {len(intervals)} idle bubbles)"
        )
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
