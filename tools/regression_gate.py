#!/usr/bin/env python3
"""Standalone JSON-driven performance regression gate for LORRAX waves.

Compares a candidate timing JSON against BOTH:
  1. ``--baseline`` (``origin/main`` reference): **HARD FAIL** if any ``e2e_s``
     or ``physics`` stage/kernel metric is slower than baseline (never waived
     by allowlist).
  2. ``--prev`` (previous wave reference, optional): **FAIL** if any metric is
     slower than the previous wave by more than ``--tol-pct`` (default 5.0%),
     unless explicitly allowlisted with a non-empty justification reason.

All speedup (``×``) and percent-change (``%``) columns in the printed Markdown
table are **STRICTLY baseline-relative** (``baseline / candidate`` and
``(candidate - baseline) / baseline * 100``).

Usage
-----
    python3 tools/regression_gate.py \\
        --baseline base.json --prev prev.json --cand cand.json [--tol-pct 5.0]

Exit codes
----------
    0 : All checked metrics passed (including allowlisted prev-only regressions
        that still beat or match baseline).
    1 : At least one metric regressed or went missing in candidate.
    2 : Invalid CLI arguments, malformed JSON, non-finite/negative timing,
        empty allowlist reason, or zero comparable metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Non-timing metadata keys skipped when flattening timing JSON documents.
_METADATA_KEYS = frozenset({
    "allowlist",
    "branch",
    "commit",
    "config",
    "date",
    "description",
    "git_sha",
    "host",
    "label",
    "meta",
    "metadata",
    "name",
    "nodes",
    "notes",
    "ranks",
    "sha",
    "timestamp",
    "unit",
    "units",
    "wave",
})


class GateInputError(ValueError):
    """Raised on malformed input JSON, invalid timings, or bad allowlist entries."""


@dataclass(frozen=True)
class MetricRow:
    metric: str
    baseline: float | None
    prev: float | None
    cand: float | None
    speedup_vs_base: float | None
    pct_vs_base: float | None
    pct_vs_prev: float | None
    status: str
    passed: bool
    allow_reason: str | None = None
    failure_detail: str | None = None


@dataclass(frozen=True)
class GateResult:
    rows: list[MetricRow]
    passed: bool
    n_checked: int
    n_failed: int
    n_allowlisted: int
    n_new: int
    unused_allowlist: list[str]
    base_label: str
    prev_label: str | None
    cand_label: str
    tol_pct: float
    baseline_tol_pct: float


def _validate_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateInputError(f"metric '{path}' must be a finite non-negative number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise GateInputError(f"metric '{path}' must be finite and >= 0, got {fval!r}")
    return fval


def flatten_metrics(doc: dict[str, Any], *, source: str = "<json>") -> dict[str, float]:
    """Flatten a single-driver or multi-driver timing JSON into ``metric -> seconds/ms``."""
    if not isinstance(doc, dict):
        raise GateInputError(f"{source}: top-level JSON must be an object")

    metrics: dict[str, float] = {}

    def _walk(obj: dict[str, Any], prefix: str) -> None:
        for key, val in obj.items():
            if not isinstance(key, str):
                raise GateInputError(f"{source}: non-string key {key!r}")
            if not prefix and key in _METADATA_KEYS:
                continue
            if prefix and key in ("allowlist", "meta", "metadata", "label", "name", "notes", "unit", "units"):
                continue
            # Unwrap top-level "drivers" container cleanly so driver names read concisely
            if not prefix and key == "drivers" and isinstance(val, dict):
                _walk(val, "")
                continue
            full = f"{prefix}.{key}" if prefix else key
            if isinstance(val, dict):
                _walk(val, full)
            else:
                metrics[full] = _validate_number(val, f"{source}:{full}")

    _walk(doc, "")
    return metrics


def _extract_doc_label(doc: dict[str, Any], fallback: str) -> str:
    for k in ("label", "wave", "name", "commit", "sha"):
        v = doc.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return fallback


def _extract_allowlist(raw: Any, *, source: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise GateInputError(f"{source}: allowlist must be a JSON object mapping metric -> reason")
    out: dict[str, str] = {}
    for metric, reason in raw.items():
        if not isinstance(metric, str) or not metric.strip():
            raise GateInputError(f"{source}: allowlist metric key must be a non-empty string, got {metric!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise GateInputError(
                f"{source}: allowlist entry for '{metric}' must include a non-empty reason string"
            )
        out[metric.strip()] = reason.strip()
    return out


def _metric_sort_key(name: str) -> tuple[int, str]:
    parts = name.split(".")
    tail = parts[-1]
    if tail == "e2e_s":
        return (0, name)
    if "physics" in parts or "stages" in parts:
        return (1, name)
    return (2, name)


def _ratio_and_pct(ref: float, cand: float) -> tuple[float, float]:
    """Return ``(ref / cand, (cand - ref) / ref * 100.0)`` handling zero cleanly."""
    if ref == 0.0:
        if cand == 0.0:
            return 1.0, 0.0
        return 0.0, math.inf
    if cand == 0.0:
        return math.inf, -100.0
    return ref / cand, ((cand - ref) / ref) * 100.0


def evaluate_gate(
    baseline_doc: dict[str, Any],
    cand_doc: dict[str, Any],
    *,
    prev_doc: dict[str, Any] | None = None,
    tol_pct: float = 5.0,
    baseline_tol_pct: float = 0.0,
    extra_allowlist: dict[str, str] | None = None,
    base_label: str = "baseline",
    prev_label: str | None = "prev",
    cand_label: str = "candidate",
) -> GateResult:
    """Evaluate candidate metrics against baseline (hard fail) and prev wave (tol_pct)."""
    if not math.isfinite(tol_pct) or tol_pct < 0.0:
        raise GateInputError(f"--tol-pct must be finite and >= 0, got {tol_pct!r}")
    if not math.isfinite(baseline_tol_pct) or baseline_tol_pct < 0.0:
        raise GateInputError(f"--baseline-tol-pct must be finite and >= 0, got {baseline_tol_pct!r}")

    base_m = flatten_metrics(baseline_doc, source="baseline")
    cand_m = flatten_metrics(cand_doc, source="candidate")
    prev_m = flatten_metrics(prev_doc, source="prev") if prev_doc is not None else {}

    if not base_m:
        raise GateInputError("baseline JSON contains zero timing metrics")
    if not cand_m:
        raise GateInputError("candidate JSON contains zero timing metrics")

    allowlist = _extract_allowlist(cand_doc.get("allowlist"), source="candidate.allowlist")
    if extra_allowlist:
        for k, v in _extract_allowlist(extra_allowlist, source="cli/file allowlist").items():
            allowlist[k] = v

    all_metrics = sorted(set(base_m) | set(prev_m) | set(cand_m), key=_metric_sort_key)
    comparable = set(base_m) & set(cand_m)
    if not comparable:
        raise GateInputError(
            "candidate JSON shares zero comparable metrics with baseline JSON "
            f"(baseline keys: {sorted(base_m)[:5]}, candidate keys: {sorted(cand_m)[:5]})"
        )

    rows: list[MetricRow] = []
    used_allowlist: set[str] = set()
    n_checked = 0
    n_failed = 0
    n_allowlisted = 0
    n_new = 0

    base_limit_mult = 1.0 + (baseline_tol_pct / 100.0)
    prev_limit_mult = 1.0 + (tol_pct / 100.0)

    for metric in all_metrics:
        b = base_m.get(metric)
        p = prev_m.get(metric) if prev_doc is not None else None
        c = cand_m.get(metric)

        if c is None:
            n_checked += 1
            n_failed += 1
            rows.append(
                MetricRow(
                    metric=metric,
                    baseline=b,
                    prev=p,
                    cand=None,
                    speedup_vs_base=None,
                    pct_vs_base=None,
                    pct_vs_prev=None,
                    status="FAIL (missing in candidate)",
                    passed=False,
                    failure_detail=f"{metric}: present in baseline/prev but missing in candidate",
                )
            )
            continue

        if b is None and p is None:
            n_new += 1
            rows.append(
                MetricRow(
                    metric=metric,
                    baseline=None,
                    prev=None,
                    cand=c,
                    speedup_vs_base=None,
                    pct_vs_base=None,
                    pct_vs_prev=None,
                    status="INFO (new)",
                    passed=True,
                )
            )
            continue

        n_checked += 1
        speedup_b: float | None = None
        pct_b: float | None = None
        pct_p: float | None = None
        base_regressed = False
        prev_regressed = False

        if b is not None:
            speedup_b, pct_b = _ratio_and_pct(b, c)
            if c > b * base_limit_mult:
                base_regressed = True

        if p is not None:
            _, pct_p = _ratio_and_pct(p, c)
            if c > p * prev_limit_mult:
                prev_regressed = True

        if base_regressed:
            n_failed += 1
            if prev_regressed:
                status = f"FAIL (slower than base & prev>{tol_pct:.1f}%)"
                detail = (
                    f"{metric}: cand={c:.4g} slower than baseline={b:.4g} "
                    f"({pct_b:+.2f}%) AND prev={p:.4g} ({pct_p:+.2f}% > +{tol_pct:.1f}%)"
                )
            else:
                status = "FAIL (slower than baseline)"
                detail = (
                    f"{metric}: cand={c:.4g} slower than baseline={b:.4g} "
                    f"({pct_b:+.2f}%, speedup {speedup_b:.2f}×) — baseline regressions are hard-fail"
                )
            rows.append(
                MetricRow(
                    metric=metric,
                    baseline=b,
                    prev=p,
                    cand=c,
                    speedup_vs_base=speedup_b,
                    pct_vs_base=pct_b,
                    pct_vs_prev=pct_p,
                    status=status,
                    passed=False,
                    failure_detail=detail,
                )
            )
        elif prev_regressed:
            reason = allowlist.get(metric)
            if reason is not None:
                used_allowlist.add(metric)
                n_allowlisted += 1
                rows.append(
                    MetricRow(
                        metric=metric,
                        baseline=b,
                        prev=p,
                        cand=c,
                        speedup_vs_base=speedup_b,
                        pct_vs_base=pct_b,
                        pct_vs_prev=pct_p,
                        status=f"ALLOW (prev {pct_p:+.1f}%)",
                        passed=True,
                        allow_reason=reason,
                    )
                )
            else:
                n_failed += 1
                detail = (
                    f"{metric}: cand={c:.4g} slower than prev={p:.4g} by "
                    f"{pct_p:+.2f}% (exceeds --tol-pct {tol_pct:.1f}%; not allowlisted)"
                )
                rows.append(
                    MetricRow(
                        metric=metric,
                        baseline=b,
                        prev=p,
                        cand=c,
                        speedup_vs_base=speedup_b,
                        pct_vs_base=pct_b,
                        pct_vs_prev=pct_p,
                        status=f"FAIL (prev {pct_p:+.1f}% > +{tol_pct:.1f}%)",
                        passed=False,
                        failure_detail=detail,
                    )
                )
        else:
            rows.append(
                MetricRow(
                    metric=metric,
                    baseline=b,
                    prev=p,
                    cand=c,
                    speedup_vs_base=speedup_b,
                    pct_vs_base=pct_b,
                    pct_vs_prev=pct_p,
                    status="PASS",
                    passed=True,
                )
            )

    unused = sorted(set(allowlist) - used_allowlist)
    return GateResult(
        rows=rows,
        passed=(n_failed == 0),
        n_checked=n_checked,
        n_failed=n_failed,
        n_allowlisted=n_allowlisted,
        n_new=n_new,
        unused_allowlist=unused,
        base_label=_extract_doc_label(baseline_doc, base_label),
        prev_label=_extract_doc_label(prev_doc, prev_label or "prev") if prev_doc is not None else None,
        cand_label=_extract_doc_label(cand_doc, cand_label),
        tol_pct=tol_pct,
        baseline_tol_pct=baseline_tol_pct,
    )


def _fmt_time(val: float | None) -> str:
    if val is None:
        return "—"
    if val == 0.0:
        return "0.000"
    if val >= 100.0:
        return f"{val:.2f}"
    if val >= 1.0:
        return f"{val:.3f}"
    return f"{val:.4f}"


def _fmt_speedup(val: float | None) -> str:
    if val is None:
        return "—"
    if math.isinf(val):
        return "∞×"
    return f"{val:.2f}×"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    if math.isinf(val):
        return "+∞%" if val > 0 else "-∞%"
    return f"{val:+.1f}%"


def render_markdown(result: GateResult) -> str:
    """Format a crisp Markdown table with strictly baseline-relative speedup and % change."""
    has_prev = result.prev_label is not None
    lines: list[str] = []
    hdr = f"### LORRAX Regression Gate: `{result.cand_label}` vs `{result.base_label}` (origin/main)"
    if has_prev:
        hdr += f" & `{result.prev_label}` (prev, tol +{result.tol_pct:.1f}%)"
    lines.append(hdr)
    lines.append("")

    if has_prev:
        headers = [
            "Metric",
            f"Baseline ({result.base_label})",
            f"Prev ({result.prev_label})",
            f"Cand ({result.cand_label})",
            "Speedup vs Base",
            "Δ vs Base (%)",
            "Status",
        ]
        aligns = ["---", "---:", "---:", "---:", "---:", "---:", "---"]
    else:
        headers = [
            "Metric",
            f"Baseline ({result.base_label})",
            f"Cand ({result.cand_label})",
            "Speedup vs Base",
            "Δ vs Base (%)",
            "Status",
        ]
        aligns = ["---", "---:", "---:", "---:", "---:", "---"]

    table_rows: list[list[str]] = []
    for row in result.rows:
        if has_prev:
            table_rows.append([
                f"`{row.metric}`",
                _fmt_time(row.baseline),
                _fmt_time(row.prev),
                _fmt_time(row.cand),
                _fmt_speedup(row.speedup_vs_base),
                _fmt_pct(row.pct_vs_base),
                row.status,
            ])
        else:
            table_rows.append([
                f"`{row.metric}`",
                _fmt_time(row.baseline),
                _fmt_time(row.cand),
                _fmt_speedup(row.speedup_vs_base),
                _fmt_pct(row.pct_vs_base),
                row.status,
            ])

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in table_rows)) if table_rows else len(headers[i])
        for i in range(len(headers))
    ]

    def _fmt_row(cells: list[str]) -> str:
        padded = []
        for i, cell in enumerate(cells):
            if aligns[i].endswith(":"):
                padded.append(cell.rjust(widths[i]))
            else:
                padded.append(cell.ljust(widths[i]))
        return "| " + " | ".join(padded) + " |"

    lines.append(_fmt_row(headers))
    sep = [
        ("-" * max(3, widths[i] - 1) + ":") if aligns[i].endswith(":") else ("-" * max(3, widths[i]))
        for i in range(len(headers))
    ]
    lines.append("| " + " | ".join(sep) + " |")
    for r in table_rows:
        lines.append(_fmt_row(r))

    allow_rows = [r for r in result.rows if r.allow_reason is not None]
    if allow_rows:
        lines.append("")
        lines.append("**Allowlisted prev-wave regressions (still ≤ baseline):**")
        for r in allow_rows:
            lines.append(f"- `{r.metric}` (prev {_fmt_pct(r.pct_vs_prev)}, base {_fmt_speedup(r.speedup_vs_base)}): {r.allow_reason}")

    if result.unused_allowlist:
        lines.append("")
        lines.append(f"**Note:** unused allowlist entries: {', '.join(f'`{m}`' for m in result.unused_allowlist)}")

    fail_rows = [r for r in result.rows if not r.passed]
    if fail_rows:
        lines.append("")
        lines.append("**Failures:**")
        for r in fail_rows:
            lines.append(f"- {r.failure_detail}")

    lines.append("")
    verdict = "PASS" if result.passed else "FAIL"
    lines.append(
        f"**Gate verdict: {verdict}** "
        f"({result.n_checked} checked, {result.n_failed} failed, "
        f"{result.n_allowlisted} allowlisted, {result.n_new} new)"
    )
    return "\n".join(lines)


def _load_json(path: Path, role: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateInputError(f"{role} file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise GateInputError(f"{role} JSON parse error in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GateInputError(f"{role} JSON in {path} must be an object")
    return data


def _parse_allow_flags(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise GateInputError(f"--allow must have format METRIC=REASON, got {item!r}")
        metric, reason = item.split("=", 1)
        metric, reason = metric.strip(), reason.strip()
        if not metric or not reason:
            raise GateInputError(f"--allow requires non-empty METRIC and REASON, got {item!r}")
        out[metric] = reason
    return out


def _result_to_json(result: GateResult) -> dict[str, Any]:
    return {
        "passed": result.passed,
        "base_label": result.base_label,
        "prev_label": result.prev_label,
        "cand_label": result.cand_label,
        "tol_pct": result.tol_pct,
        "baseline_tol_pct": result.baseline_tol_pct,
        "n_checked": result.n_checked,
        "n_failed": result.n_failed,
        "n_allowlisted": result.n_allowlisted,
        "n_new": result.n_new,
        "unused_allowlist": result.unused_allowlist,
        "rows": [
            {
                "metric": r.metric,
                "baseline": r.baseline,
                "prev": r.prev,
                "cand": r.cand,
                "speedup_vs_base": r.speedup_vs_base,
                "pct_vs_base": r.pct_vs_base,
                "pct_vs_prev": r.pct_vs_prev,
                "status": r.status,
                "passed": r.passed,
                "allow_reason": r.allow_reason,
                "failure_detail": r.failure_detail,
            }
            for r in result.rows
        ],
    }


def _run_self_test() -> int:
    """Built-in unit self-test verifying all pass, hard-fail, prev-fail, allowlist, and CLI paths."""
    base = {
        "label": "origin/main",
        "e2e_s": 100.0,
        "physics": {"zeta_fit": 20.0, "chi0_w": 40.0, "sigma": 30.0},
    }
    prev = {
        "label": "wave9",
        "e2e_s": 50.0,
        "physics": {"zeta_fit": 10.0, "chi0_w": 20.0, "sigma": 15.0},
    }

    # 1. Clean improvement passes and computes strictly baseline-relative speedup & % change
    cand_ok = {
        "label": "wave10",
        "e2e_s": 40.0,
        "physics": {"zeta_fit": 10.4, "chi0_w": 16.0, "sigma": 12.0},
    }
    r1 = evaluate_gate(base, cand_ok, prev_doc=prev, tol_pct=5.0)
    assert r1.passed and r1.n_failed == 0 and r1.n_checked == 4, r1
    row_e2e = next(r for r in r1.rows if r.metric == "e2e_s")
    assert abs(row_e2e.speedup_vs_base - 2.5) < 1e-12
    assert abs(row_e2e.pct_vs_base - (-60.0)) < 1e-12
    md1 = render_markdown(r1)
    assert "2.50×" in md1 and "-60.0%" in md1 and "Gate verdict: PASS" in md1, md1

    # 2. Slower than prev by > tol_pct fails when NOT allowlisted (even though 1.67× faster than baseline!)
    cand_prev_reg = {
        "label": "wave10-reg",
        "e2e_s": 45.0,
        "physics": {"zeta_fit": 12.0, "chi0_w": 16.0, "sigma": 12.0},
    }
    r2 = evaluate_gate(base, cand_prev_reg, prev_doc=prev, tol_pct=5.0)
    assert not r2.passed and r2.n_failed == 1, r2
    assert any(r.metric == "physics.zeta_fit" and not r.passed for r in r2.rows)

    # 3. Same prev regression PASSES when explicitly allowlisted with a reason (still beats baseline)
    r3 = evaluate_gate(
        base,
        cand_prev_reg,
        prev_doc=prev,
        tol_pct=5.0,
        extra_allowlist={"physics.zeta_fit": "shifted work out of chi0_w; net E2E -5s"},
    )
    assert r3.passed and r3.n_allowlisted == 1 and r3.n_failed == 0, r3
    md3 = render_markdown(r3)
    assert "ALLOW" in md3 and "shifted work out of chi0_w" in md3, md3

    # 4. Slower than baseline is ALWAYS a HARD FAIL — even if allowlisted!
    cand_base_reg = {
        "label": "wave10-base-reg",
        "e2e_s": 45.0,
        "physics": {"zeta_fit": 20.5, "chi0_w": 16.0, "sigma": 12.0},
    }
    r4 = evaluate_gate(
        base,
        cand_base_reg,
        prev_doc=prev,
        tol_pct=5.0,
        extra_allowlist={"physics.zeta_fit": "trying to waive baseline regression"},
    )
    assert not r4.passed and r4.n_failed == 1, r4

    # 5. Missing metric in candidate fails
    cand_missing = {
        "label": "wave10-missing",
        "e2e_s": 40.0,
        "physics": {"zeta_fit": 9.0, "chi0_w": 16.0},
    }
    r5 = evaluate_gate(base, cand_missing, prev_doc=prev, tol_pct=5.0)
    assert not r5.passed and r5.n_failed == 1
    assert any(r.metric == "physics.sigma" and "missing" in r.status for r in r5.rows)

    # 6. Empty allowlist reason is rejected with GateInputError
    try:
        evaluate_gate(base, cand_prev_reg, prev_doc=prev, extra_allowlist={"physics.zeta_fit": "   "})
    except GateInputError:
        pass
    else:
        raise AssertionError("Empty allowlist reason should have raised GateInputError")

    # 7. Multi-driver nested JSON via full CLI end-to-end
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        mb = {"drivers": {"gw_jax": base, "bse_jax": {"e2e_s": 30.0, "physics": {"solve": 20.0}}}}
        mp = {"drivers": {"gw_jax": prev, "bse_jax": {"e2e_s": 15.0, "physics": {"solve": 10.0}}}}
        mc = {"drivers": {"gw_jax": cand_ok, "bse_jax": {"e2e_s": 12.0, "physics": {"solve": 8.0}}}}
        (p / "b.json").write_text(json.dumps(mb), encoding="utf-8")
        (p / "p.json").write_text(json.dumps(mp), encoding="utf-8")
        (p / "c.json").write_text(json.dumps(mc), encoding="utf-8")
        rc_ok = main(["--baseline", str(p / "b.json"), "--prev", str(p / "p.json"), "--cand", str(p / "c.json")])
        assert rc_ok == 0, rc_ok

    print("ok   tools/regression_gate.py self-test (7/7 scenarios passed)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare candidate LORRAX timings against origin/main baseline and previous wave.",
    )
    parser.add_argument("--baseline", type=Path, help="Path to origin/main baseline timing JSON")
    parser.add_argument("--prev", type=Path, default=None, help="Path to previous wave timing JSON")
    parser.add_argument("--cand", type=Path, help="Path to candidate timing JSON")
    parser.add_argument(
        "--tol-pct",
        type=float,
        default=5.0,
        help="Allowed noise tolerance (%) above --prev before failing (default: 5.0)",
    )
    parser.add_argument(
        "--baseline-tol-pct",
        type=float,
        default=0.0,
        help="Allowed tolerance (%) above --baseline (default: 0.0 = strict hard fail)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help="Optional JSON file mapping metric name -> non-empty reason (prev-wave waivers only)",
    )
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="METRIC=REASON",
        help="Inline allowlist entry (repeatable; prev-wave waivers only; reason required)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable gate verdict JSON",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests and exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.baseline is None or args.cand is None:
        parser.error("--baseline and --cand are required (unless --self-test is passed)")

    try:
        base_doc = _load_json(args.baseline, "baseline")
        cand_doc = _load_json(args.cand, "candidate")
        prev_doc = _load_json(args.prev, "prev") if args.prev is not None else None

        extra_allow: dict[str, str] = {}
        if args.allowlist is not None:
            extra_allow.update(_extract_allowlist(_load_json(args.allowlist, "allowlist"), source=str(args.allowlist)))
        if args.allow:
            extra_allow.update(_parse_allow_flags(args.allow))

        result = evaluate_gate(
            base_doc,
            cand_doc,
            prev_doc=prev_doc,
            tol_pct=args.tol_pct,
            baseline_tol_pct=args.baseline_tol_pct,
            extra_allowlist=extra_allow or None,
            base_label=args.baseline.stem,
            prev_label=args.prev.stem if args.prev is not None else None,
            cand_label=args.cand.stem,
        )
    except GateInputError as exc:
        print(f"regression_gate: ERROR: {exc}", file=sys.stderr)
        return 2

    print(render_markdown(result))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(_result_to_json(result), indent=2) + "\n", encoding="utf-8")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
