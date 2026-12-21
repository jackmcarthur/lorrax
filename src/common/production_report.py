"""The rank-zero main log every LORRAX driver report shares.

:class:`ProductionReport` owns the stream (process 0 writes the report file and
the live stdout), the retained warnings, and the blocks every driver prints the
same way: header, Devices, symmetry and sampling, the stage table, warnings,
the files table and the closing line.  A driver's report subclasses it only for
its own blocks (``gw.production_report``, ``bandstructure.production_report``,
``common.preprocessing_output``).  The text of each block is a pure function in
:mod:`common.report_blocks`.

Lines reach the log through ``logging`` (``common.log``): messages, block rows,
and, when verbose (``--verbose``, the deck's ``verbose = true`` or
``LORRAX_DEBUG_PRINT=1``), DEBUG records as rows under the current stage
(:meth:`ProductionReport.log_debug`).  Component text still handed to
:meth:`ProductionReport.legacy_print` is a DEBUG record; only a line naming a
warning becomes a message.  No JSON sidecar is written: a receipt is a DEBUG
record and prints, with its fields, when verbose.  ``memory`` block rows are
held and printed once, as the MEMORY MODEL block after TIMING.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from common import report_blocks as blocks
from common.log import (
    PLUMBING_WARNING_IDS,
    WARNING_NOISE,
    get_logger,
    record,
    record_text,
)
from common.report_blocks import Message
from common.runtime_health import _UNSET as _HEALTH_UNSET
from common.scientific_output import (
    abs_path,
    htransform_quality_lines,
    spectral_compression_lines,
)


#: Component text handed to :meth:`ProductionReport.legacy_print`: DEBUG.
_LEGACY = get_logger("legacy")
#: The report's own DEBUG lines and records (the density check, repeated messages).
_LOG = get_logger("report")


def format_compile_summary(cs: Mapping[str, object] | None) -> str | None:
    """Format compile timing reporting both foreground wall and total thread-s."""
    if not cs:
        return None
    n_comp = int(cs.get("compiles", 0) or 0)
    n_hits = int(cs.get("hits", 0) or 0)
    if n_comp <= 0 and n_hits <= 0:
        return None
    t_tot = float(cs.get("compile_secs", 0.0) or 0.0)
    fg_raw = cs.get("fg_compile_secs", None)
    if fg_raw is None:
        return f"{t_tot:.2f} s ({n_comp} compiled, {n_hits} cached)"
    t_fg = float(fg_raw or 0.0)
    if (t_tot - t_fg) >= 0.05:
        return f"{t_fg:.2f} s fg / {t_tot:.2f} s total ({n_comp} compiled, {n_hits} cached)"
    return f"{t_fg:.2f} s fg ({n_comp} compiled, {n_hits} cached)"


def _job() -> str | None:
    """``Slurm job <id>[, step <s>]`` from the launcher, or ``None``."""
    job = os.environ.get("SLURM_JOB_ID", "").strip()
    if not job:
        return None
    step = os.environ.get("SLURM_STEP_ID", "").strip()
    return f"Slurm job {job}" + (f", step {step}" if step not in ("", "0") else "")


def _node_count() -> int | None:
    """The launcher's node count, or ``None`` when no launcher states it."""
    for name in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
        value = os.environ.get(name, "").strip()
        if value.isdigit():
            return int(value)
    return None


#: The log is ASCII plus ``·`` and ``†``: the spellings legacy texts use instead.
_ASCII = {"ζ": "zeta", "ψ": "psi", "μ": "mu", "Σ": "Sigma", "χ": "chi", "ω": "omega",
          "τ": "tau", "—": "-", "–": "-", "≥": ">=", "≤": "<=", "→": "->", "×": "x"}


def _ascii(text: str) -> str:
    return "".join(_ASCII.get(ch, ch) for ch in text)


def _bands(text: str) -> str:
    """Code windows ``left=(0, 3)`` as 1-based physical ranges ``protected [1:3]``."""
    label = {"left": "protected", "right": "summed"}
    return re.sub(
        r"(\w+)=\((\d+),\s*(\d+)\)",
        lambda m: f"{label.get(m.group(1), m.group(1))} [{int(m.group(2)) + 1}:{m.group(3)}]",
        text,
    )


def _legacy_message(text: str) -> tuple[Message, bool]:
    """A component's warning text (a ``warnings.warn`` or a printed line) as a
    message, and whether it is quiet: a fact another block prints in full.

    Known texts get their id and a plain first line; any other text is
    ``WARNING [unclassified]`` with the text itself.  ``GATE <id>`` in a text
    gives the id and is dropped from it.
    """
    body = _ascii(" ".join(str(text).split()))
    body = re.sub(r"^\w*Warning:\s*", "", body)
    body = re.sub(r"^(?:\[WARN\]|WARNING)[:\s]+", "", body, flags=re.IGNORECASE)
    if ("GLOBAL TIME-REVERSAL SYMMETRY IS BROKEN" in body
            or "two-component TRS check FAILED" in body):
        return Message("NOTE", "time_reversal_broken",
                       "time reversal is broken in the DFT reference",
                       lines=(body,)), True
    match = re.match(r"minimax: SOLVED .*?target (\S+) .*?-> (\d+) nodes, max_err (\S+?),", body)
    if match:
        return Message(
            "NOTE", "minimax_runtime_solve",
            f"{match.group(2)}-node chi0 time rule solved in this run",
            lines=(f"max error {match.group(3)}, target {match.group(1)}; node positions "
                   "can differ in the last digits between hosts (this machine's LAPACK)",)), False
    match = re.match(r"minimax: served .*?-> (\d+) nodes, max_err (\S+?),", body)
    if match and "UNCERTIFIED" in body:
        return Message(
            "NOTE", "minimax_catalog_uncertified",
            f"{match.group(1)}-node chi0 time rule served from the catalog, not certified",
            lines=(f"max error {match.group(2)}",)), False
    match = re.match(
        r"centroid file (\S+?): selection window (.*?)\. The zeta fit still trains on "
        r"(.*?); for best placement regenerate the centroids with (.*?)\.?$",
        body,
    )
    if match:
        fname = os.path.basename(match.group(1))
        gaps_raw = match.group(2)
        train_raw = match.group(3)
        sel_pairs = re.findall(r"(left|right)=\((\d+),\s*(\d+)\)", gaps_raw)
        sel_desc = (
            " x ".join(
                f"{'protected' if k == 'left' else 'summed'} [{int(lo) + 1}:{hi}]"
                for k, lo, hi in sel_pairs
            )
            if sel_pairs else _bands(gaps_raw)
        )
        tr_pairs = re.findall(r"(left|right)=\((\d+),\s*(\d+)\)", train_raw)
        train_desc = (
            " x ".join(
                f"{'protected' if k == 'left' else 'summed'} [{int(lo) + 1}:{hi}]"
                for k, lo, hi in tr_pairs
            )
            if tr_pairs else _bands(train_raw)
        )
        fix_cmd = match.group(4).strip()
        if not fix_cmd.startswith("python"):
            fix_cmd = f"python -m {fix_cmd}"
        return Message(
            "WARNING",
            "centroid_window_short",
            "centroid window is smaller than this run's zeta fit",
            found=(fname, f"trained on {sel_desc}"),
            needs=train_desc,
            lines=(
                f"the zeta fit still trains on {train_desc}, "
                "but centroid placement was not optimized for the upper bands",
            ),
            fix=fix_cmd,
        ), False
    match = re.search(
        r"H0 = kin_ion \+ V_H.*? is UNPHYSICAL\s*-\s*(\d+) of (\d+) \(k,n\) have an "
        r"implied Vxc outside (\[[^\]]+\] eV) \(worst: k=(\d+) n=(\d+), Vxc=([^\)]+eV)\)",
        body,
    )
    if match:
        n_bad, n_tot, span, k_idx, b_idx, worst_v = match.groups()
        span_fmt = re.sub(r",\s*(\d)", r", +\1", span)
        return Message(
            "WARNING",
            "implied_vxc_out_of_range",
            "implied V_xc = E_DFT - (kin_ion + V_H) out of range",
            found=(f"{n_bad}/{n_tot} states outside {span_fmt}",
                   f"worst ik = {int(k_idx) + 1}, band {int(b_idx) + 1} (V_xc = {worst_v})"),
            lines=(
                "eqp0 / eqp1 / H(QP) may not be trustworthy (mean-field H0 mismatch; "
                "Sigma itself is unaffected)",
                "check that kin_ion.h5 matches WFN.h5, sys_dim, and occupied band count",
            ),
            fix="verify kin_ion.h5 against WFN.h5 or pw2bgw kih.dat",
        ), False
    match = re.match(r"Response rule rebuilt at a held map; failed reuse test: (.*)$", body)
    if match:
        return Message("NOTE", "response_rule_rebuilt",
                       "screening time rule rebuilt at a held map",
                       lines=(f"reuse test failed: {match.group(1)}",)), False
    match = re.match(r"Sigma reads past the W line support: (.*)$", body)
    if match:
        # ``<where> samples [a, b] eV, <rest>``: the window and its samples are
        # the found line, the one a repeat prints (``again (n)``).
        where = re.match(r"(near grid|coarse window \d+) samples (\[[^\]]*\] eV),\s*(.*)$",
                         match.group(1))
        if where:
            return Message("WARNING", "sigma_reads_past_w_support",
                           "Sigma reads W past its line support",
                           found=(where.group(1), f"samples {where.group(2)}"),
                           lines=(where.group(3),)), False
        return Message("WARNING", "sigma_reads_past_w_support",
                       "Sigma reads W past its line support",
                       lines=(match.group(1),)), False
    match = re.match(r"only (\d+) conduction guard band\(s\) above the BSE "
                     r"selection\s*-?\s*(.*)$", body)
    if match:
        return Message("WARNING", "bse_guard_bands_few",
                       f"only {match.group(1)} conduction guard band(s) above the BSE "
                       "selection", lines=(match.group(2),)), False
    match = re.match(r"non-orbit-closed centroid set\(s\): (.*)$", body)
    if match:
        return Message("WARNING", "centroids_not_orbit_closed",
                       "the centroid set is not closed under the symmetry operations",
                       lines=(match.group(1),)), False
    match = re.match(r"W Γ head: the injected head and the S tensor "
                     r"disagree by (\S+) on (\(.*?\)) \(whead=(\S+), integrand=(\S+) ", body)
    if match:
        return Message(
            "WARNING", "bse_head_densify_mismatch",
            "the injected W head and the S tensor disagree",
            found=(f"head on {match.group(2)}",
                   f"off by {match.group(1)} (whead {match.group(3)}, "
                   f"integrand {match.group(4)})"),
            needs="agreement within 5%; the head keeps the injected scale",
            fix="check vhead/whead_0freq overrides, head_minibz_average and "
                "wcoul0_source against the GW run"), False
    # Structured mapping for common.sanity failures (prevents WARNING [unclassified]).
    sanity_m = re.search(r"\*\*\*\s*LORRAX SANITY FAILURE:\s*(.*?)\s*\*\*\*$", body)
    if sanity_m:
        sbody = sanity_m.group(1).strip()
        m = re.match(r"^(\S+) contains (\d+) non-finite entries of (\d+)", sbody)
        if m:
            return Message("WARNING", "nonfinite_tensor",
                           f"{m.group(1)} contains non-finite entries",
                           found=(m.group(1), f"{m.group(2)}/{m.group(3)} non-finite"),
                           lines=(sbody,)), False
        m = re.match(r"^(\S+) is NOT Hermitian:\s*(.+)$", sbody)
        if m:
            return Message("WARNING", "hermiticity_violation",
                           f"{m.group(1)} failed Hermiticity check",
                           found=(m.group(1), m.group(2)[:120]),
                           lines=(sbody,)), False
        m = re.match(r"^(\S+) violates q<->-q conjugate reciprocity:\s*(.+)$", sbody)
        if m:
            return Message("WARNING", "q_reciprocity_violation",
                           f"{m.group(1)} failed q <-> -q conjugate reciprocity",
                           lines=(sbody,)), False
        m = re.match(r"^(\S+) parent tiles are NOT point-group covariant:\s*(.+)$", sbody)
        if m:
            return Message("WARNING", "parent_covariance_violation",
                           f"{m.group(1)} parent tiles failed point-group covariance",
                           lines=(sbody,)), False
        m = re.match(r"^(.+?) = (\S+) is not positive", sbody)
        if m:
            return Message("WARNING", "positive_invariant_failed",
                           f"{m.group(1)} is not positive",
                           found=(m.group(1), m.group(2)),
                           needs="strictly positive value"), False
        m = re.match(r"^(.+?):\s*(\d+) of (\d+) entries are not (negative|positive)", sbody)
        if m:
            return Message("WARNING", "sign_invariant_failed",
                           f"{m.group(1)} failed sign check (expected {m.group(4)})",
                           found=(m.group(1), f"{m.group(2)}/{m.group(3)} wrong sign"),
                           lines=(sbody,)), False
        m = re.match(r"^(.+?):\s*(\d+) of (\d+) entries outside the physical window", sbody)
        if m:
            return Message("WARNING", "physical_range_violation",
                           f"{m.group(1)} outside expected physical range",
                           lines=(sbody,)), False
        m = re.match(r"^(\S+) max\|.\| = (\S+) exceeds the sanity ceiling", sbody)
        if m:
            return Message("WARNING", "tensor_magnitude_ceiling",
                           f"{m.group(1)} exceeds magnitude sanity ceiling",
                           lines=(sbody,)), False
        if "dipole" in sbody.lower() and ("band" in sbody.lower() or "nk" in sbody.lower()):
            ident = "dipole_nk_mismatch" if "nk" in sbody.lower() else "dipole_band_undercoverage"
            return Message("WARNING", ident, "dipole.h5 compatibility check failed",
                           lines=(sbody,)), False
        if "multiplet" in sbody.lower() or "degenerate" in sbody.lower():
            return Message("WARNING", "band_window_splits_multiplet",
                           "band window splits a degenerate multiplet",
                           lines=(sbody,)), False
        if "eqp" in sbody.lower() and ("got " in sbody.lower() or "expected " in sbody.lower()):
            return Message("WARNING", "eqp_file_format_mismatch",
                           "written eqp file count verification failed",
                           lines=(sbody,)), False
        if "trs" in sbody.lower() or "v(-k)" in sbody.lower():
            return Message("WARNING", "qsgw_velocity_trs_parity",
                           "QSGW velocity TRS parity residual above tolerance",
                           lines=(sbody,)), False
        return Message("WARNING", "sanity_check_failed", sbody), False
    if "rocsolver" in body.lower() and "jacobi" in body.lower():
        return Message("WARNING", "rocsolver_jacobi_fallback",
                       "rocSOLVER eigensolve fell back to Jacobi",
                       lines=(body,)), False
    match = re.match(r"memory over budget at ([^:]+):\s*(.+)$", body)
    if match:
        return Message("WARNING", "memory_over_budget",
                       f"memory over planning budget at {match.group(1)}",
                       lines=(match.group(2),)), False
    match = re.match(
        r"memory:\s*(.+?)\s+priced over the limit\s*\(([^)]+)\)(?:;\s*(.*))?$",
        body,
    )
    if match:
        extra_lines = (match.group(3),) if match.group(3) else ()
        return Message("WARNING", "memory_over_allocator_limit",
                       f"{match.group(1)} priced over the allocator limit",
                       found=(match.group(1), match.group(2)),
                       lines=extra_lines), False
    match = re.match(
        r"memory_per_device_gb\s*=\s*(\S+)\s+exceeds the memory model's\s+(.+?);\s*running at\s+(.+)$",
        body,
    )
    if match:
        return Message("WARNING", "memory_budget_clamped",
                       f"memory_per_device_gb = {match.group(1)} clamped to {match.group(3)}",
                       found=("memory_per_device_gb", f"{match.group(1)} GB (exceeds {match.group(2)})"),
                       lines=(body,)), False
    if "SYMMETRY PROVENANCE WARNING:" in body or "no authenticated QE data-file-schema.xml" in body:
        return Message("WARNING", "symmetry_schema_missing",
                       "no authenticated QE data-file-schema.xml available for symmetry typing",
                       lines=(body,),
                       fix="co-stage data-file-schema.xml from the WFN-generating QE *.save directory beside WFN.h5"), False
    if ("global time reversal is OFF" in body
            or "Global time reversal is disabled" in body
            or "two-component TRS reference check failed to run" in body):
        return Message("WARNING", "time_reversal_off",
                       "global time reversal is disabled for this WFN",
                       lines=(body,)), False
    match = re.match(
        r"Input key '([^']+)' is (?:no longer supported|deprecated)[;:.]?\s*(.*)$",
        body,
    )
    if match:
        return Message("WARNING", "deprecated_deck_key",
                       f"deprecated deck key '{match.group(1)}'",
                       lines=(match.group(2),) if match.group(2) else ()), False
    if "local eigh returned non-finite eigenpairs" in body and "Jacobi" in body:
        return Message("WARNING", "tangential_eigh_jacobi_fallback",
                       "tangential local eigh fell back to Jacobi",
                       lines=(body,)), False
    match = re.match(
        r"the density moved by (\S+) \(relative\) under the space-group average",
        body,
    )
    if match:
        return Message("WARNING", "rho_symmetrization_drift",
                       f"charge density shifted by {match.group(1)} under space-group symmetrization",
                       found=("max|drho|/max|rho|", match.group(1)),
                       lines=(body,)), False
    if "rho symmetrisation is UNAVAILABLE" in body:
        return Message("WARNING", "rho_symmetrization_drift",
                       "charge density space-group symmetrization is unavailable",
                       lines=(body,)), False
    if "the filesystem refuses (capacity) are held in host memory" in body:
        return Message("WARNING", "tangential_store_host_spill",
                       "tangential store spilled fields to host memory due to filesystem capacity",
                       lines=(body,)), False
    if body.startswith("lorrax_ffi: pre-opening "):
        return Message("WARNING", "ffi_accelerator_preopen_failed",
                       "accelerator FFI library pre-open failed; continuing with host leg",
                       lines=(body,)), False
    gate = blocks.GATE_RE.search(body)
    if gate:
        rest = (body[:gate.start()] + body[gate.end():]).strip(" ;:()")
        return Message("WARNING", gate.group(1), rest or gate.group(1)), False
    return Message("WARNING", "unclassified", body), False


class ProductionReport:
    """One driver's main log, written only by process zero."""

    #: Short driver name of the title and the closing line ("gw", "bse", ...).
    driver = "lorrax"
    #: What the driver computes, for the title ("GW quasiparticles").
    purpose = ""
    #: Words that make a :meth:`legacy_print` line a retained warning.
    _WARNING_WORDS = (
        "WARNING", "[WARN]", "FATAL", "FAILURE", "FAILED", "UNPHYSICAL",
        "NOT TRUSTWORTHY", "DEPRECATED",
    )

    def __init__(self, path: str, *, runtime, debug: bool, stdout,
                 driver: str | None = None, purpose: str | None = None) -> None:
        self.path = abs_path(path)
        self.runtime = runtime
        self.debug = bool(debug)
        self.stdout = stdout
        if driver is not None:
            self.driver = str(driver)
        if purpose is not None:
            self.purpose = str(purpose)
        self.directory = os.getcwd()
        self.rank = int(getattr(runtime, "process_index", 0))
        # Every message, once per occurrence, and whether it was quiet (its fact
        # printed in full by another block).
        self._messages: list[tuple[Message, bool]] = []
        # Per summary key of a message printed in full: [times printed, the
        # detail line printed last] (a repeat prints ``again (n)``).
        self._printed: dict[tuple, list] = {}
        self._stage = "setup"
        self._in_stage = False
        self._stage_has_body = False
        self._warnings_emitted = False
        # ``memory`` block rows, in order, for the MEMORY MODEL block.
        self._memory_rows: list[tuple[str | None, str]] = []
        self._memory_emitted = False
        self._io_health_stats: dict[str, int] | None = None
        self._compile_origin = self._compile_snapshot()
        self._stream = None
        if self.rank == 0:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._stream = open(self.path, "w", encoding="utf-8", buffering=1)

    # ── stream ───────────────────────────────────────────────────────────
    @staticmethod
    def _compile_snapshot() -> tuple[float, int, int] | None:
        """Snapshot ``(fg_wall_s, compiles, hits)`` from the persistent compile cache."""
        try:
            from common.jax_compile_cache import compile_cache_stats
            st = compile_cache_stats()
            fg = float(st.get("fg_compile_secs", 0.0)) + float(st.get("fg_read_secs", 0.0))
            return fg, int(st.get("compiles", 0)), int(st.get("hits", 0))
        except Exception:          # noqa: BLE001 — observability never kills a run
            return None

    def _compile_summary(self) -> tuple[float, int, int] | None:
        """Delta ``(fg_wall_s, misses, hits)`` since this report opened."""
        origin = getattr(self, "_compile_origin", None)
        now = self._compile_snapshot()
        if origin is None or now is None:
            return None
        return (max(now[0] - origin[0], 0.0),
                max(now[1] - origin[1], 0),
                max(now[2] - origin[2], 0))

    def _verbose(self) -> bool:
        """True when verbose/debug output is enabled (flag, deck, or env)."""
        if getattr(self, "debug", False):
            return True
        try:
            from runtime import debug_print_enabled
            return bool(debug_print_enabled())
        except Exception:          # noqa: BLE001
            return False

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def emit(self, line: str = "") -> None:
        """Write one rank-zero line to both the report and live stdout."""
        if self.rank != 0:
            return
        text = str(line)
        self.stdout(text)
        if self._stream is not None:
            self._stream.write(text + "\n")

    def emit_lines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.emit(line)

    #: A stage entry: a plain trace ``[stage HH:MM:SS] -> name`` or a manual
    #: stage banner ``[i/N] title`` with its clock at column 92.
    _STAGE_ENTER = re.compile(
        r"^(?:\[stage \d\d:\d\d:\d\d\] -> |\[\d+/\d+\] )(.+?)(?: {2,}\d\d:\d\d:\d\d)?$")

    def progress(self, line: str) -> None:
        """Write one deliberately selected rank-zero progress line."""
        entered = self._STAGE_ENTER.match(str(line))
        if entered:
            self._stage = self._stage_name(entered.group(1))
        self.emit(line)

    @staticmethod
    def _stage_name(label: str) -> str:
        """The summary's stage column: short, word-boundary stage title."""
        text = str(label).split(" (")[0].split(" + ")[0].split(" = ")[0]
        text = text.split(" and ")[0].strip()
        if text.startswith("Self-energy"):
            return "Self-energy"
        if text.startswith("Quasiparticle Hamiltonian"):
            return "QP Hamiltonian"
        if text.startswith("Screened interaction"):
            return "Screening"
        if len(text) <= 20:
            return text
        cut = text[:20].rsplit(" ", 1)[0]
        return (cut or text[:20]).rstrip()

    def _current_stage(self) -> str:
        """Where a message happening now belongs: this thread's open stage
        (``timing.current_stage_label``), else the last stage banner printed."""
        try:
            from common.timing import current_stage_label
            label = current_stage_label()
        except Exception:          # noqa: BLE001 - output never fails a run
            label = None
        return self._stage_name(label) if label else self._stage

    def legacy_print(self, *args, sep: str = " ", **kwargs) -> None:
        """A ``print_fn`` for component code that has not moved to logging.

        A line with a warning word (:attr:`_WARNING_WORDS`) becomes a message
        (:func:`_legacy_message`), printed here and counted in the WARNINGS
        summary.  Every other line is a DEBUG record (logger
        ``lorrax.legacy``): in the rank log and, under the current stage, in
        the main log when verbose, and nowhere otherwise.  ``kwargs`` of
        ``print`` (``end``, ``flush``) are accepted and unused.
        """
        text = sep.join(str(value) for value in args)
        if any(word in text.upper() for word in self._WARNING_WORDS):
            if any(fragment in text for fragment in WARNING_NOISE):
                _LEGACY.debug(text)
                return
            message, quiet = _legacy_message(text)
            self.warn(message, quiet=quiet)
            return
        _LEGACY.debug(text)

    @staticmethod
    def message_of(text: str, fields, levelno: int) -> tuple[Message, bool]:
        """A logging record's message (``common.log``) and whether it is quiet.

        A record with an ``id`` extra is that message; any other (a captured
        ``warnings.warn``, ``<Category>: <text>``) goes through the id table
        (:func:`_legacy_message`).  ERROR and above is an ERROR.
        """
        error = levelno >= 40                         # logging.ERROR
        if fields.get("id"):
            found = fields.get("found")
            return Message(
                str(fields.get("kind") or ("ERROR" if error else "WARNING")),
                str(fields["id"]), str(text),
                found=(str(found[0]), str(found[1])) if found else None,
                needs=fields.get("needs"), lines=tuple(fields.get("lines", ())),
                fix=fields.get("fix")), bool(fields.get("quiet"))
        message, quiet = _legacy_message(text)
        if error:
            message = dataclasses.replace(message, kind="ERROR")
        return message, quiet

    def log_message(self, text: str, fields, levelno: int) -> None:
        """The main-log handler's entry: print and count one logged message."""
        message, quiet = self.message_of(text, fields, levelno)
        self.warn(message, quiet=quiet)

    def log_detail(self, text: str, fields) -> None:
        """The main-log handler's entry for a block-tagged INFO line.

        ``stage``, ``progress``, and ``card`` print verbatim at column 0 with
        automatic single-blank-line separation between cards and before ``=>``;
        ``memory`` rows are held for the MEMORY MODEL block; any other block is
        a detail row under the current stage (``report_blocks.stage_detail``).
        """
        blk = fields.get("block")
        if blk == "stage":
            if fields.get("stage_index") is not None and not fields.get("stage_result"):
                self._in_stage = True
                self._stage_has_body = False
                self.progress(text)
            elif fields.get("stage_result"):
                if self._stage_has_body:
                    self.emit("")
                self.progress(text)
                self._in_stage = False
                self._stage_has_body = False
            else:
                self.progress(text)
        elif blk == "progress":
            phase = fields.get("phase")
            if self._in_stage and phase in ("start", "single") and self._stage_has_body:
                self.emit("")
            self.progress(text)
            if self._in_stage:
                self._stage_has_body = True
        elif blk == "card":
            if (self._in_stage and self._stage_has_body) or not self._in_stage:
                self.emit("")
            for line in str(text).splitlines():
                self.emit(line)
            if self._in_stage:
                self._stage_has_body = True
        elif blk == "memory":
            self._memory_rows.append((fields.get("label"), str(text)))
        else:
            self.emit_lines(blocks.stage_detail(fields.get("label"), text))
            if self._in_stage:
                self._stage_has_body = True

    def log_debug(self, text: str, fields) -> None:
        """The main-log handler's entry for a DEBUG record, when verbose.

        A row at indent 6 under the current stage, one per line of the
        message, then a receipt's fields as one ``<key>: {...}`` row.  The
        stage the summary names does not change.
        """
        if str(text).strip():
            self.emit_lines(blocks.stage_detail(None, text))
        extra = record_text(fields)
        if extra:
            self.emit_lines(blocks.stage_detail(None, extra))

    def memory_model(self) -> None:
        """MEMORY MODEL (verbose only): internal ``memory`` planner rows."""
        if self._memory_emitted or not self._memory_rows or not self._verbose():
            return
        self._memory_emitted = True
        self.heading("Memory model")
        for label, value in self._memory_rows:
            if label is None:
                self.emit_lines("  " + line for line in str(value).splitlines())
                continue
            wrapped = blocks.wrap_value(value, first_col=blocks.LABEL + 2)
            self.emit_lines(blocks.kv_lines([(label, wrapped[0])]) + wrapped[1:])

    def memory_budget_check(self, peak_gb: float | None, where: str) -> None:
        """WARNING at 90 % of the per-device memory budget (TIMING's device
        peak against ``runtime.facts`` ``device_memory.budget``)."""
        facts = getattr(self.runtime, "facts", None) or {}
        budget = float((facts.get("device_memory") or {}).get("budget") or 0.0) / 1e9
        if peak_gb is None or not budget:
            return
        warning = blocks.memory_budget_message(float(peak_gb), budget, where=where)
        if warning is not None:
            self.warn(warning, indent=2)

    def render_message(self, text: str, fields, levelno: int) -> list[str]:
        """The lines :meth:`log_message` prints, for another rank's own log."""
        return blocks.message_lines(self.message_of(text, fields, levelno)[0])

    def warn(self, message: Message, *, indent: int = 0, quiet: bool = False) -> None:
        """Print a message where it happens and count it for the WARNINGS summary.

        The only way a message reaches the summary.  ``quiet`` counts it without
        printing: its fact is printed in full by another block (the Devices
        memory row, the symmetry block's time-reversal NOTE).  A message without
        its own stage takes the stage the run is in.

        A WARNING or NOTE whose id was printed in full before prints one line,
        ``<text> again (<n>)  [id]``, and its first detail line when that
        differs from the one printed last for the id; the full block is a DEBUG
        line and a ``messages.repeats`` record.  An ERROR always prints in full.
        """
        if (message.kind == "WARNING" and message.id in PLUMBING_WARNING_IDS
                and not self._verbose()):
            _LOG.debug(f"[{message.id}] {message.text}")
            return
        message = self.count(message, quiet=quiet)
        if quiet:
            return
        full = blocks.message_lines(message, indent=indent)
        key = blocks._summary_key(message)
        detail = blocks.message_detail(message)
        seen = self._printed.get(key) if message.kind != "ERROR" else None
        if seen is None:
            if message.kind != "ERROR":
                self._printed[key] = [1, detail]
            if self._in_stage and self._stage_has_body:
                self.emit("")
            self.emit_lines(full)
            if self._in_stage:
                self._stage_has_body = True
            return
        seen[0] += 1
        shown = detail if detail != seen[1] else None
        if shown is not None:
            seen[1] = detail
        self.emit_lines(blocks.message_repeat_lines(message, seen[0], indent=indent,
                                                    detail=shown))
        if self._in_stage:
            self._stage_has_body = True
        try:
            _LOG.debug("\n".join(line.strip() for line in full), extra=record(
                "messages.repeats", kind=message.kind, id=message.id, text=message.text,
                occurrence=seen[0], stage=message.stage, lines=list(full)))
        except Exception:          # noqa: BLE001 - output never fails a run
            pass

    def count(self, message: Message, *, quiet: bool = False) -> Message:
        """Count a message a block has printed itself (Devices, SYMMETRY)."""
        if message.stage == "setup":
            stage = self._current_stage()
            if stage != "setup":
                message = dataclasses.replace(message, stage=stage)
        self._messages.append((message, bool(quiet)))
        return message

    def messages(self) -> list[Message]:
        """One entry per occurrence; a quiet one only when nothing printed its id."""
        printed = {(m.kind, m.id) for m, quiet in self._messages if not quiet}
        seen_quiet = set()
        kept = []
        for message, quiet in self._messages:
            key = (message.kind, message.id)
            if quiet:
                if key in printed or key in seen_quiet:
                    continue
                seen_quiet.add(key)
            kept.append(message)
        return kept

    def heading(self, title: str, suffix: str = "") -> None:
        self.emit_lines(blocks.heading(title, suffix))

    # ── shared blocks ────────────────────────────────────────────────────
    def begin(self, *, input_file: str | None = None) -> None:
        """The title, ``Started`` and the run's facts (``input_file`` is
        accepted and unused: the files table names the input).

        ``Version`` is the checkout's commit, when startup read it
        (``runtime.source_closure.checkout_version``); ``Logs`` names the
        main log; ``Verbose`` says what turned verbose on, when it is on.
        """
        from runtime import verbose_source
        from runtime.source_closure import checkout_version
        logs = [blocks.display_path(self.path, self.directory)]
        self.emit_lines(blocks.header_lines(blocks.RunFacts(
            driver=self.driver, purpose=self.purpose,
            started=datetime.now().astimezone(),
            job=_job(), logs=tuple(logs), version=checkout_version())))
        source = verbose_source()
        if source is not None:
            self.emit_lines(blocks.kv_lines(
                [("Verbose", f"on ({source}); DEBUG lines print under each stage")],
                indent=0))

    def devices(self, *, mesh_role: str | None = None,
                extras: Iterable[tuple[str, str]] = (),
                kernels: Iterable[tuple[str, str]] = ()) -> None:
        """RESOURCES from runtime facts; MATH KERNELS only in verbose mode."""
        verbose = self._verbose()
        facts = dict(self.runtime.facts)
        facts.setdefault("n_nodes", _node_count())
        self.heading("Resources")
        self.emit_lines(blocks.devices_lines(facts, mesh_role=mesh_role,
                                             extras=tuple(extras), verbose=verbose))
        memory = facts.get("device_memory") or {}
        warning = blocks.device_memory_message(memory) if memory.get("total") else None
        if warning is not None:                     # printed by devices_lines
            self.count(warning)
        kernels = list(kernels)
        if kernels and verbose:
            self.heading("Math kernels")
            self.emit_lines(blocks.math_kernel_lines(kernels))

    def settings(self, rows: Iterable[blocks.Setting]) -> None:
        """SETTINGS: key, value, source and a one-line effect per row."""
        self.heading("Settings")
        self.emit_lines(blocks.settings_lines(list(rows)))

    def parameters(self, rows: Iterable[blocks.ParameterRow | tuple[str, str, str]], *,
                   title: str = "Parameters") -> None:
        """PARAMETERS: crisp 3-column table (``parameter | value | source``)."""
        items = list(rows)
        if not items:
            return
        self.heading(title)
        self.emit_lines(blocks.parameters_lines(items))

    def electronic_structure(
        self,
        *,
        wfn,
        sym=None,
        source_name: str | None = None,
        sys_dim: int | str | None = None,
        nelec: float | int | None = None,
        gap_info: str | None = None,
        bispinor: bool = False,
        consequence: str | None = None,
        extra_rows: Iterable[tuple[str, str]] = (),
        include_time_reversal: bool = True,
    ) -> None:
        """Single-source ELECTRONIC STRUCTURE block shared across all LORRAX drivers."""
        verbose = self._verbose()
        tr_lines: list[str] = []
        note = None
        if include_time_reversal and sym is not None:
            receipt = getattr(wfn, "trs_reference", None)
            if receipt is None:
                receipt = getattr(wfn, "density_symmetry", None)
            tr_lines, note = blocks.time_reversal_lines(
                receipt, sym, consequence=consequence, verbose=verbose)
            if note is not None:
                tr_lines = tr_lines + blocks.message_lines(note, indent=2)
            check = blocks.time_reversal_check(receipt)
            if check is not None:
                _LOG.debug(check[0], extra=record("symmetry.trs_check", text=check[0],
                                                  **check[1]))
        suffix = f"({source_name})" if source_name else ""
        self.heading("Wavefunctions", suffix)
        self.emit_lines(blocks.electronic_structure_lines(
            wfn, sym, sys_dim=sys_dim, nelec=nelec, gap_info=gap_info,
            bispinor=bispinor, tr_lines=tr_lines,
            extra_rows=tuple(extra_rows), verbose=verbose,
        ))
        if note is not None:
            self.count(note)

    def memory_plan(self, plan) -> None:
        """Top-of-log decimal-GB MEMORY PLAN (+ upfront device & host RAM warnings when >= 85%)."""
        from common.memory_plan import (
            memory_plan_host_warning,
            memory_plan_lines,
            memory_plan_warning,
        )
        verbose = self._verbose()
        title = "Memory & routing plan" if (verbose and plan.routes) else "Memory plan"
        self.heading(title)
        self.emit_lines(memory_plan_lines(plan, verbose=verbose))
        _LOG.debug("memory plan", extra=record("memory.plan", **plan.to_record()))
        warning = memory_plan_warning(plan)
        if warning is not None:
            self.emit("")
            self.warn(warning, indent=2)
        host_warning = memory_plan_host_warning(plan)
        if host_warning is not None:
            self.emit("")
            self.warn(host_warning, indent=2)

    def input_files_card(self, rows) -> None:
        """Upfront ``INPUT FILES`` preflight table (verified before Stage 1 compute)."""
        from common.input_preflight import input_files_table_lines
        items = list(rows)
        if not items:
            return
        self.heading("Input files")
        self.emit_lines(input_files_table_lines(items))

    def flags(self, rows: Iterable[tuple[str, str]]) -> None:
        """INPUT FLAGS: a plain ``key value`` echo of what the input set."""
        rows = list(rows)
        if rows:
            self.heading("Input flags")
            self.emit_lines(blocks.flag_lines(rows))

    @staticmethod
    def flag_source(*flags: str, argv=None) -> str:
        """``cli`` when the command line names one of ``flags``, else ``default``."""
        args = list(sys.argv[1:] if argv is None else argv)
        named = any(arg == flag or arg.startswith(flag + "=")
                    for arg in args for flag in flags)
        return "cli" if named else "default"

    def sampling(self, *, wfn, sym, centroids=None, consequence: str | None = None,
                 show_grid_header: bool = True, show_kpoints: bool = True,
                 show_symmetry: bool = True) -> None:
        """SYMMETRY (concise summary; full op table in verbose) and optional K POINTS."""
        verbose = self._verbose()
        if show_symmetry:
            receipt = getattr(wfn, "trs_reference", None)
            if receipt is None:
                receipt = getattr(wfn, "density_symmetry", None)
            tr_lines, note = blocks.time_reversal_lines(
                receipt, sym, consequence=consequence, verbose=verbose)
            if note is not None:
                tr_lines = tr_lines + blocks.message_lines(note, indent=2)
            self.heading("Symmetry")
            self.emit_lines(blocks.symmetry_lines(
                sym, centroids=centroids, tr_lines=tr_lines, verbose=verbose))
            if note is not None:                        # printed in the block above
                self.count(note)
            check = blocks.time_reversal_check(receipt)
            if check is not None:                       # density-check figures: DEBUG + record
                _LOG.debug(check[0], extra=record("symmetry.trs_check", text=check[0],
                                                  **check[1]))
        if show_kpoints or verbose:
            n_full, n_red = int(sym.nk_tot), int(sym.nk_red)
            k_suffix = ("(IBZ, crystal coordinates)" if n_red < n_full
                        else "(full BZ, crystal coordinates)")
            self.heading("K points", k_suffix)
            self.emit_lines(blocks.kpoint_lines(
                wfn, sym, verbose=verbose, show_grid_header=show_grid_header))

    def spectral_compression(self, receipt, *,
                             title: str = "Htransform spectral compression") -> None:
        """Print the one shared Galerkin truncation/compression receipt."""
        self.heading(title)
        self.emit_lines(spectral_compression_lines(receipt))

    def htransform_quality(self, receipt, *,
                           title: str = "Htransform interpolation quality") -> None:
        """Print the shared representation/locality receipt."""
        self.heading(title)
        self.emit_lines(htransform_quality_lines(receipt))

    def set_io_health_stats(self, io_stats: dict[str, int] | None) -> None:
        """Attach pre-gathered cross-rank I/O health counters for ``RUNTIME HEALTH``."""
        self._io_health_stats = None if io_stats is None else dict(io_stats)

    def runtime_health(
        self,
        records=None,
        *,
        wall: float | None = None,
        device_peak_gb=_HEALTH_UNSET,
        budget_gb=_HEALTH_UNSET,
        host_peak_gb=_HEALTH_UNSET,
        cache_stats=_HEALTH_UNSET,
        io_stats: dict[str, int] | None = None,
    ) -> None:
        """Compact ``RUNTIME HEALTH`` receipt printed right after ``TIMING``."""
        if self.rank != 0:
            return
        from collections.abc import Mapping
        from common.runtime_health import runtime_health_lines

        facts = getattr(getattr(self, "runtime", None), "facts", None)
        eff_io = io_stats if io_stats is not None else getattr(self, "_io_health_stats", None)
        lines = runtime_health_lines(
            records,
            wall=wall,
            device_peak_gb=device_peak_gb,
            budget_gb=budget_gb,
            host_peak_gb=host_peak_gb,
            runtime_facts=facts if isinstance(facts, Mapping) else None,
            cache_stats=cache_stats,
            io_stats=eff_io,
        )
        self.heading("Runtime health")
        self.emit_lines(lines)

    def timings(self, stages: Iterable, *, wall: float,
                hide_zero: bool = True, append_other: bool = True,
                compile_summary: tuple[float, int, int] | None = None,
                emit_health: bool = True,
                io_stats: dict[str, int] | None = None) -> None:
        """The timing table and the memory summary.

        ``stages`` are :class:`blocks.TimingRow` instances or tuples
        ``(label, seconds[, device_bytes[, depth]])`` (``RunSession.stage_rows``).
        When ``timing.gather_peaks()`` has populated cross-rank ``*_ranks``
        arrays (on normal completion), device/host peaks report the max over
        ranks (labeling ``max over P ranks``); on refusal or single-rank runs
        it falls back safely to rank 0 without entering a collective.
        """
        from common import timing
        rows = [blocks._coerce_timing_row(stage) for stage in stages]
        recs = timing.records()
        rank_lens = [
            len(r[k]) for r in recs for k in ("peak_ranks", "host_ranks")
            if r.get(k) is not None
        ]
        n_ranks = max(rank_lens) if rank_lens else 1
        host_peak = None
        if n_ranks > 1:
            per_rank = [float("-inf")] * n_ranks
            for r in recs:
                hr = r.get("host_ranks")
                if hr is None or len(hr) != n_ranks:
                    continue
                for idx, val in enumerate(hr):
                    if val is not None and math.isfinite(float(val)):
                        per_rank[idx] = max(per_rank[idx], float(val))
            finite = [v for v in per_rank if math.isfinite(v)]
            if finite:
                host_peak = (max(finite) / 1e9, min(finite) / 1e9)
        if host_peak is None:
            hosts = [float(r["host"]) for r in recs
                     if r.get("host") is not None and math.isfinite(float(r["host"]))]
            if hosts:
                host_peak = (max(hosts) / 1e9, max(hosts) / 1e9)
        # Pick device_peak from leaf rows so group parents do not shadow the
        # specific stage that set the high-water mark.
        leaves = [
            row for i, row in enumerate(rows)
            if row.device_gb is not None
            and not (row.depth == 0 and i + 1 < len(rows) and rows[i + 1].depth > 0)
        ]
        if not leaves:
            leaves = [row for row in rows if row.device_gb is not None]
        top = max(leaves, key=lambda row: row.device_gb, default=None)
        facts = getattr(self.runtime, "facts", None) or {}
        budget = float((facts.get("device_memory") or {}).get("budget") or 0.0) / 1e9
        eff_hide_zero = bool(hide_zero) and not self._verbose()
        compile_str = None
        cs = _HEALTH_UNSET
        if compile_summary is None:
            try:
                from common.jax_compile_cache import compile_cache_stats
                cs = compile_cache_stats()
                compile_str = format_compile_summary(cs)
            except Exception:  # noqa: BLE001
                compile_str = None
                cs = _HEALTH_UNSET
        self.heading("Timing")
        self.emit_lines(blocks.timing_lines(
            rows, wall=float(wall), compile=compile_str,
            compile_summary=compile_summary,
            hide_zero=eff_hide_zero, append_other=append_other,
            budget_gb=budget or None,
            device_peak=(top.device_gb, top.label) if top is not None else None,
            host_peak=host_peak,
            n_ranks=n_ranks if n_ranks > 1 else None))
        if top is not None:
            self.memory_budget_check(top.device_gb, top.label)
        self.memory_model()
        if emit_health:
            self.runtime_health(
                recs,
                wall=float(wall),
                device_peak_gb=(top.device_gb if top is not None else None),
                budget_gb=(budget if budget else _HEALTH_UNSET),
                host_peak_gb=(host_peak[0] if host_peak is not None else _HEALTH_UNSET),
                cache_stats=cs,
                io_stats=io_stats,
            )

    def warnings(self) -> None:
        """The WARNINGS summary, once: one line per id."""
        if self._warnings_emitted:
            return
        self._warnings_emitted = True
        self.emit_lines(blocks.warnings_summary_lines(self.messages()))

    def files(self, rows: Iterable[tuple[str, str, str]]) -> None:
        """Inputs read and outputs written, relative to the run directory
        (the table's first line names it)."""
        own = abs_path(self.path)
        rows = [row for row in rows if abs_path(row[2]) != own]
        self.heading("Output files and inputs")
        self.emit_lines(blocks.output_file_lines(rows, directory=self.directory))

    def finish(self, *, status: str = "COMPLETED", wall: float | None = None,
               error: BaseException | None = None) -> None:
        """Warnings, then the closing line; ``error`` names what stopped the run.

        The ERROR block above the closing line gives the exception's id and its
        found / needs / fix clauses; the exception keeps its full text (with
        ``GATE <id>``) on stderr, and the log never says GATE.
        """
        self.warnings()
        if wall is None:
            from common.timing import process_elapsed_s
            wall = process_elapsed_s() or 0.0
        if error is not None:
            self.emit()
            self.emit_lines(blocks.message_lines(blocks.message_from_exception(error)))
        self.emit()
        self.emit_lines(blocks.closing_lines(
            self.driver, status, ended=datetime.now().astimezone(), wall_s=wall,
            n_warnings=blocks.warning_count(self.messages())))
        self.close()


def emit_milestone(
    title: str,
    *,
    elapsed_s: float | None = None,
    details: Iterable[str | tuple[str, str]] = (),
    raw_lines: Iterable[str] = (),
    clock: str | None = None,
) -> None:
    """Emit a rank-zero timestamped compute milestone card into the main log."""
    from common.log import block
    from common.timing import _rank0
    if not _rank0():
        return
    lines = blocks.milestone_card(
        title, elapsed_s=elapsed_s, details=tuple(details),
        raw_lines=tuple(raw_lines), clock=clock,
    )
    get_logger("card").info("\n".join(lines), extra=block("card", phase="single"))


def emit_file_written(
    filename: str,
    path: str | None = None,
    *,
    size_bytes: int | float | None = None,
    elapsed_s: float | None = None,
    dims: str | None = None,
    verb: str = "Wrote",
    note: str | None = None,
    details: Iterable[str | tuple[str, str]] = (),
    clock: str | None = None,
) -> None:
    """Emit a rank-zero timestamped file-write card into the main log."""
    from common.log import block
    from common.timing import _rank0
    if not _rank0():
        return
    lines = blocks.file_write_card(
        filename, path, size_bytes=size_bytes, elapsed_s=elapsed_s,
        dims=dims, verb=verb, note=note, details=tuple(details), clock=clock,
    )
    get_logger("card").info("\n".join(lines), extra=block("card", phase="single"))


__all__ = ["ProductionReport", "emit_file_written", "emit_milestone"]
