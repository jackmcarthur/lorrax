"""The text blocks of a LORRAX driver's main log: pure functions, facts in, lines out.

Every driver's log is built from the same blocks so that the same fact reads the
same way in every log.  A function here takes facts that are already resolved
(runtime facts, paths, clocks) and returns lines; it opens no file, reads no
environment and decides no physics.  The rank-zero stream that prints them is
:class:`common.production_report.ProductionReport`.

Layout grid (all blocks):

* titles, block headings and the closing line start at column 0;
* one blank line above each block heading, a ``-`` rule below each
  ``[i/N]`` stage banner (``common.timing``);
* a block row is ``label value`` at indent 2, the label padded to 17;
* a table's header row is underlined, one dash run per column
  (:func:`underline`);
* a number in a table column has one fixed format, right-aligned
  (:func:`fixed`: a sign column, two digits, two decimals);
* a right-aligned item (an ``[id]``, a wall) ends at column 92;
* a line holds at most 92 columns; only a command or a path may run over.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

import numpy as np

#: Line width of the main log.
WIDTH = 92
#: Width of a block row's label column, separator included.
LABEL = 17
#: The rule above and below the title and above the closing line.
RULE = "=" * WIDTH

#: Width of the outputs table's role column: at least this, at most :data:`ROLE_MAX`.
ROLE_MIN = 24
ROLE_MAX = 44
#: ``state`` values of the outputs table that name an input; inputs print first.
INPUT_STATES = ("read", "reused", "checked")

#: Thread variables the Devices block names, in print order, with their short names.
_THREAD_NAMES = (
    ("OPENBLAS_NUM_THREADS", "OpenBLAS"),
    ("OMP_NUM_THREADS", "OMP"),
    ("MKL_NUM_THREADS", "MKL"),
    ("LORRAX_MKLBLAS_THREADS", "LORRAX MKL BLAS"),
)


#: Indent and detail column of timestamped stage cards (matching LoopProgress).
CARD_INDENT = 2
CARD_DETAIL_COL = 13

# ── primitives ───────────────────────────────────────────────────────────────
def heading(title: str, suffix: str = "") -> list[str]:
    """A block heading: one blank line, the title in upper case, and a uniform
    full-width dash rule (``WIDTH`` columns)."""
    text = str(title).upper() + (f" {suffix}" if suffix else "")
    return ["", text, "-" * WIDTH]


def fmt_bytes(nbytes: float | int) -> str:
    """Human-readable decimal byte size (``512 B``, ``14.2 KB``, ``82.4 MB``, ``20.51 GB``)."""
    n = max(float(nbytes), 0.0)
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    if n >= 1e3:
        return f"{n / 1e3:.1f} KB"
    return f"{int(round(n))} B"


def fmt_count(value: float, *, max_decimals: int = 2) -> str:
    """Format a count without trailing zero decimals (``178.000`` -> ``178``)."""
    val = float(value)
    if not np.isfinite(val):
        return str(val)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    text = f"{val:.{int(max_decimals)}f}".rstrip("0").rstrip(".")
    return text


def _card_detail_lines(details: Sequence[str | tuple[str, str]], *,
                       col: int = CARD_DETAIL_COL) -> list[str]:
    """Render breathable multi-line card details aligned at ``col``."""
    pairs = [d for d in details if isinstance(d, tuple) and len(d) == 2]
    key_w = max((len(str(k)) for k, _ in pairs), default=0)
    pad = " " * col
    out: list[str] = []
    for item in details:
        if isinstance(item, tuple) and len(item) == 2:
            key, val = str(item[0]), str(item[1])
            val_col = col + key_w + 3
            # Preserve pre-formatted multi-line values (e.g. 3x3 tensors) verbatim.
            if "\n" in val:
                vlines = val.splitlines() or [""]
                out.append(f"{pad}{key:<{key_w + 2}} {vlines[0]}".rstrip())
                for extra_ln in vlines[1:]:
                    out.append((" " * val_col + extra_ln).rstrip())
            # Keep paths (single long tokens containing '/') unwrapped on one line.
            elif "/" in val and " " not in val.strip():
                out.append(f"{pad}{key:<{key_w + 2}} {val}".rstrip())
            else:
                wrapped = wrap_value(val, first_col=val_col)
                out.append(f"{pad}{key:<{key_w + 2}} {wrapped[0]}".rstrip())
                out.extend(wrapped[1:])
        else:
            for ln in str(item).splitlines():
                wrapped = wrap_value(ln, first_col=col)
                out.append(f"{pad}{wrapped[0]}".rstrip())
                out.extend(wrapped[1:])
    return out


def milestone_card(
    title: str,
    *,
    elapsed_s: float | None = None,
    details: Sequence[str | tuple[str, str]] = (),
    raw_lines: Sequence[str] = (),
    clock: str | None = None,
) -> list[str]:
    """A timestamped compute milestone card, elapsed time right-aligned at col 92."""
    ts = str(clock) if clock else time.strftime("%H:%M:%S")
    left = f"{' ' * CARD_INDENT}[{ts}] {title}"
    right = fmt_wall(elapsed_s) if elapsed_s is not None else ""
    lines = [right_align(left, right)]
    lines.extend(_card_detail_lines(details))
    if raw_lines:
        if details:
            lines.append("")
        pad = " " * CARD_DETAIL_COL
        for ln in raw_lines:
            lines.append((pad + str(ln)).rstrip() if str(ln).strip() else "")
    return lines


def file_write_card(
    filename: str,
    path: str | None = None,
    *,
    size_bytes: int | float | None = None,
    elapsed_s: float | None = None,
    dims: str | None = None,
    verb: str = "Wrote",
    note: str | None = None,
    details: Sequence[str | tuple[str, str]] = (),
    clock: str | None = None,
) -> list[str]:
    """A timestamped file-write card with ``<size> · <elapsed>`` right-aligned at col 92."""
    ts = str(clock) if clock else time.strftime("%H:%M:%S")
    measured = size_bytes
    if measured is None and path and os.path.isfile(path):
        try:
            measured = os.path.getsize(path)
        except OSError:
            measured = None
    right_parts: list[str] = []
    if measured is not None:
        right_parts.append(fmt_bytes(measured))
    if elapsed_s is not None:
        right_parts.append(fmt_wall(elapsed_s))
    right_str = " · ".join(right_parts)
    base_left = f"{' ' * CARD_INDENT}[{ts}] {verb} {filename}"
    note_in_detail: str | None = None
    if note:
        cand_left = f"{base_left} ({note})"
        if right_str and len(cand_left) + 2 + len(right_str) > WIDTH:
            left = base_left
            note_in_detail = str(note)
        else:
            left = cand_left
    else:
        left = base_left
    lines = [right_align(left, right_str)]
    rows: list[str | tuple[str, str]] = []
    if path:
        loc_label = "updated at" if str(verb).lower().startswith("update") else "written to"
        rows.append((loc_label, str(path)))
    if note_in_detail:
        rows.append(("contents", note_in_detail))
    if dims:
        rows.append(("dimensions", str(dims)))
    rows.extend(details)
    lines.extend(_card_detail_lines(rows))
    return lines


def underline(header: str) -> str:
    """The rule under a table's header row: a dash run under each column title
    (a title of words one space apart is one column), blanks between."""
    return re.sub(r"\S+(?: \S+)*", lambda m: "-" * len(m.group()), str(header)).rstrip()


def fixed(value: float, *, digits: int = 2, decimals: int = 2) -> str:
    """One fixed-width number for a table column: a sign column, ``digits``
    places before the point (a blank for a leading zero), ``decimals`` after:
    ``+14.80``, ``- 7.40``, ``+ 0.25``.  A value too large runs wider."""
    value = float(value)
    sign = "-" if value < 0 else "+"
    return sign + f"{abs(value):{digits + 1 + decimals}.{decimals}f}"


def kv_lines(rows: Sequence[tuple[str, str]], *, indent: int = 2,
             width: int = LABEL) -> list[str]:
    """``label value`` rows, the label padded to ``width`` after ``indent`` spaces."""
    pad = " " * indent
    return [f"{pad}{str(label):<{width - 1}} {value}".rstrip()
            for label, value in rows]


def table_lines(header: Sequence[str], rows: Sequence[Sequence[str]], *,
                widths: Sequence[int], align: str, indent: int = 2,
                gap: int = 1,
                legend: Sequence[tuple[str, str]] = ()) -> list[str]:
    """A fixed-column table: ``gap`` space(s) between columns, the last column unpadded,
    the header row underlined (one dash run per column width).

    ``align`` holds one ``l`` or ``r`` per column.  A ``legend`` prints below the
    table as ``label value`` rows at indent ``indent + 2``.
    """
    if not (len(header) == len(widths) == len(align)):
        raise ValueError("table_lines: header, widths and align differ in length")
    last = len(widths) - 1
    sep = " " * max(1, int(gap))

    def line(cells) -> str:
        parts = []
        for i, (cell, width, side) in enumerate(zip(cells, widths, align)):
            cell = str(cell)
            if i == last and side == "l":
                parts.append(cell)
            else:
                parts.append(f"{cell:>{width}}" if side == "r" else f"{cell:<{width}}")
        return (" " * indent + sep.join(parts)).rstrip()

    cells = [str(cell) for cell in header]
    rule_widths = [max(width, len(cell)) if i < last else len(cell)
                   for i, (cell, width) in enumerate(zip(cells, widths))]
    rule = (" " * indent + sep.join("-" * w for w in rule_widths)).rstrip()
    return ([line(header), rule] + [line(row) for row in rows]
            + kv_lines(legend, indent=indent + 2))


def right_align(left: str, right: str, width: int = WIDTH) -> str:
    """``left`` with ``right`` ending at column ``width`` (two spaces at least)."""
    if not right:
        return left
    gap = width - len(left) - len(right)
    return left + " " * max(gap, 2) + right


# A wall time (``78.5 s``, ``18 min 39 s``, ``1 h 02 min``) and a manual stage's
# banner and ``=>`` line are formatted in ``common.timing``, which prints them and
# sits below this module (tests/test_layering.py); they are the same functions.
from common.timing import fmt_wall, stage_banner, stage_result  # noqa: E402


def fmt_clock(moment: datetime) -> str:
    """A date and time with its zone: ``2026-10-19 19:16:11 PDT``."""
    return moment.strftime("%Y-%m-%d %H:%M:%S %Z").rstrip()


def wrap_value(text: str, *, first_col: int, width: int = WIDTH) -> list[str]:
    """Wrap ``text`` between words for a value that starts at ``first_col``.

    The first line is returned bare (the caller puts its label before it); each
    continuation line is indented to ``first_col``.  A single word longer than
    the room runs over.
    """
    room = max(width - first_col, 1)
    lines: list[str] = []
    current = ""
    for word in str(text).split():
        if current and len(current) + 1 + len(word) > room:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    lines.append(current)
    return [lines[0]] + [" " * first_col + line for line in lines[1:]]


def display_path(path, directory: str) -> str:
    """``path`` relative to ``directory`` when it lies under it, else absolute."""
    if not path or str(path) == "-":
        return "-"
    full = os.path.abspath(os.fspath(path))
    root = os.path.abspath(os.fspath(directory))
    if full == root or full.startswith(root.rstrip(os.sep) + os.sep):
        return os.path.relpath(full, root)
    return full


# ── header ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RunFacts:
    """What the header states about one driver invocation."""

    driver: str                       # "gw", "bse", ...: the title and the closing line
    purpose: str                      # "GW quasiparticles"
    started: datetime                 # tz-aware
    job: str | None = None            # "Slurm job 60021274" or "Slurm job 59988848, step 6"
    logs: tuple[str, ...] = ()        # the main log, relative to the run directory
    version: str | None = None        # printed only when given


def title_lines(driver: str, purpose: str) -> list[str]:
    """The title between two rules: ``LORRAX <driver> · <purpose>``."""
    title = f"LORRAX {driver}" + (f" · {purpose}" if purpose else "")
    return [RULE, title, RULE]


def header_lines(run: RunFacts) -> list[str]:
    """The title, then ``Started`` right under it (as BerkeleyGW does), the
    version, the job and the logs, one per line, labels flush left.  No
    command, directory or host row: the directory is stated once, at the
    files table."""
    rows = [("Started", fmt_clock(run.started))]
    if run.version:
        rows.append(("Version", run.version))
    if run.job:
        rows.append(("Job", run.job))
    if run.logs:
        rows.append(("Output", " · ".join(run.logs)))
    return title_lines(run.driver, run.purpose) + kv_lines(rows, indent=0)


# ── devices / resources ──────────────────────────────────────────────────────
def devices_lines(facts: Mapping, *, mesh_role: str | None,
                  extras: Sequence[tuple[str, str]] = (),
                  verbose: bool = False) -> list[str]:
    """The Resources block's rows from ``runtime.facts``; mesh layout and full
    thread/JAX provenance appear only when ``verbose=True``."""
    p = int(facts.get("process_count", 1))
    nodes = facts.get("n_nodes")
    if nodes:
        n_nodes = int(nodes)
        ranks = f"{p} on {n_nodes} node{'' if n_nodes == 1 else 's'}"
        if n_nodes > 1 and p % n_nodes == 0:
            ranks += f" ({p // n_nodes} ranks/node)"
    else:
        ranks = str(p)
    from lxkit import leg_for_platform, normalize_platform
    ndev = int(facts.get("n_devices", 0))
    nlocal = int(facts.get("n_local_devices", 0))
    kind = str(facts.get("device_kind", "unknown"))
    plat = normalize_platform(facts=facts)
    leg = leg_for_platform(plat) if plat is not None else None
    backend = str(facts.get("backend", "unknown")).lower()
    gpu = bool(leg.accelerator) if leg is not None else (backend == "gpu")
    per_rank = f", {nlocal} per rank" if nlocal else ""
    memory = facts.get("device_memory") or {}
    card = f" ({memory['total'] / 1e9:.2f} GB)" if memory.get("total") else ""
    if gpu:
        devices = ("GPUs", f"{ndev} x {kind}{card}{per_rank}")
    else:
        devices = ("devices", f"{ndev} {backend.upper()} device{'' if ndev == 1 else 's'}{per_rank}")
    threads = facts.get("threads") or {}
    affinity = threads.get("affinity")
    physical = threads.get("physical_cores")
    rows: list[tuple[str, str]] = [("MPI ranks", ranks)]
    if verbose:
        named = []
        for key, short in _THREAD_NAMES:
            value = threads.get(key)
            if value in (None, ""):
                continue
            count = re.match(r"\s*(\d+)", str(value))
            plain = re.sub(r";\s*applied to [^)]*", "", str(value))
            named.append(f"{short} {count.group(1)} threads" if count else f"{short} {plain}")
        if affinity is None:
            cpu = "unknown CPUs per rank"
        elif physical is None:
            cpu = f"{affinity} logical CPUs per rank (physical cores unknown)"
        else:
            cpu = f"{physical} physical / {affinity} logical per rank"
        how = threads.get("rank_threads") or "threads not set by select_gpu.sh"
        rows.append(("CPU cores", cpu + (", " + ", ".join(named) if named else "") + f"; {how}"))
    elif physical is not None or affinity is not None:
        raw_caps: dict[str, str] = {}
        for key, short in (("OMP_NUM_THREADS", "OMP"),
                           ("OPENBLAS_NUM_THREADS", "OpenBLAS"),
                           ("MKL_NUM_THREADS", "MKL")):
            val = threads.get(key)
            if val not in (None, ""):
                m = re.match(r"\s*(\d+)", str(val))
                if m:
                    raw_caps[short] = m.group(1)
        cpu = (f"{physical}/rank" if physical is not None
               else f"{affinity} CPUs/rank")
        if raw_caps:
            omp_v = raw_caps.get("OMP")
            blas_vals = [raw_caps[k] for k in ("OpenBLAS", "MKL") if k in raw_caps]
            uniq = set(raw_caps.values())
            if len(uniq) == 1 and omp_v is not None and blas_vals:
                n_t = int(omp_v)
                cpu += f" (OMP/BLAS = {n_t} thread{'' if n_t == 1 else 's'})"
            elif omp_v is not None and blas_vals and len(set(blas_vals)) == 1:
                cpu += f" (OMP {omp_v}, BLAS {blas_vals[0]})"
            else:
                cpu += " (" + ", ".join(f"{k} {v}" for k, v in raw_caps.items()) + ")"
        rows.append(("CPU cores", cpu))
    rows.append(devices)
    if verbose and mesh_role is not None:
        mesh = tuple(int(v) for v in facts.get("mesh_shape", (1, 1)))
        unused = ndev - mesh[0] * mesh[1]
        noun = "GPU" if gpu else "device"
        rows.append(("mesh", f"{mesh[0]} x {mesh[1]} ({mesh_role})" + (
            f"; {unused} {noun}{'' if unused == 1 else 's'} unused" if unused > 0 else "")))
    lines = kv_lines(rows)
    if memory.get("total"):
        lines += kv_lines((("memory budget", f"{memory['budget'] / 1e9:.2f} GB per device"),))
        warning = device_memory_message(memory)
        if warning is not None:
            lines += message_lines(warning, indent=2)
    tail: list[tuple[str, str]] = []
    if verbose:
        if leg is not None and leg.accelerator and leg.collective_library:
            collectives = leg.collective_library.upper()
        else:
            collectives = str(
                (facts.get("collectives") or {}).get("impl", "gpu" if gpu else "local")
            ).upper()
        on = (f" on {ndev} GPU{'' if ndev == 1 else 's'}" if gpu else
              f" on {ndev} {backend.upper()} device{'' if ndev == 1 else 's'}")
        tail.append(("JAX", f"{facts.get('jax_version', 'unknown')} / jaxlib "
                            f"{facts.get('jaxlib_version', 'unknown')}{on}, "
                            f"{collectives} collectives"))
    tail.extend(extras)
    if tail:
        lines += kv_lines(tail)
    return lines


def math_kernel_lines(rows: Sequence[tuple[str, str]]) -> list[str]:
    """The MATH KERNELS block's rows: which engine runs each kind of kernel
    (dense linear algebra, k-convolutions, GEMMs), as ``(label, value)``."""
    return kv_lines(rows)


def memory_budget_message(peak_gb: float, budget_gb: float, *, where: str
                          ) -> "Message | None":
    """``WARNING [device_memory_near_budget]`` when a device peak reaches 90 %
    of the per-device memory budget, else ``None``."""
    if not budget_gb or peak_gb < 0.9 * float(budget_gb):
        return None
    return Message(
        "WARNING", "device_memory_near_budget",
        f"device memory reached {100.0 * peak_gb / budget_gb:.0f} % of the budget",
        found=("device peak", f"{peak_gb:.2f} GB in {where}"),
        needs=f"below 90 % of {budget_gb:.2f} GB per device",
        fix="raise memory_per_device_gb toward the card, or run on more GPUs")


def device_memory_message(memory: Mapping) -> "Message | None":
    """``WARNING [device_memory_outside_pool]`` when the runtime's rule fires."""
    # The 0.75-of-headroom rule and its text are the runtime's own.
    from runtime import device_memory_summary
    warning = device_memory_summary(memory)[1]
    if not warning:
        return None
    return Message("WARNING", "device_memory_outside_pool",
                   "memory outside the XLA pool is high", lines=(warning,), stage="setup")


# ── messages: ERROR, WARNING, NOTE ───────────────────────────────────────────
#: The three message kinds, in the order the summary lists them.
KINDS = ("ERROR", "WARNING", "NOTE")
#: Column of a message's text, relative to its indent: ``WARNING`` plus two spaces.
TEXT_COL = 9


@dataclass(frozen=True)
class Message:
    """One ERROR, WARNING or NOTE: plain words, an id for scripts, then a fix.

    ``found`` is ``(what, value)`` (``("dipole.h5", "bands 1-24")``); ``needs``
    is what this run needs; ``lines`` are free lines; ``fix`` prints last.
    ``stage`` names where it happened, for the WARNINGS summary.
    """

    kind: str
    id: str
    text: str
    found: tuple[str, str] | None = None
    needs: str | None = None
    lines: tuple[str, ...] = ()
    fix: str | None = None
    stage: str = "setup"


def _indented(column: int, text: str) -> list[str]:
    """``text`` wrapped between words, every line starting at ``column``."""
    wrapped = wrap_value(text, first_col=column)
    return [" " * column + wrapped[0]] + wrapped[1:]


def message_lines(msg: Message, *, indent: int = 0) -> list[str]:
    """A message block: kind and text, ``[id]`` ending at column 92, then the
    ``found / needs`` line, the free lines and ``fix:``, all at the text column."""
    if msg.kind not in KINDS:
        raise ValueError(f"message_lines: kind {msg.kind!r} is not one of {KINDS}")
    tag = f"[{msg.id}]"
    column = indent + TEXT_COL
    head = wrap_value(msg.text, first_col=column, width=WIDTH - len(tag) - 2)
    lines = [right_align(" " * indent + f"{msg.kind:<{TEXT_COL}}" + head[0], tag)]
    lines += head[1:]
    parts = ([f"{msg.found[0]}: {msg.found[1]}"] if msg.found else []) + (
        [f"this run needs: {msg.needs}"] if msg.needs else [])
    if parts:
        joined = " " * column + "    ".join(parts)
        if len(joined) <= WIDTH:
            lines.append(joined)
        else:
            for part in parts:
                lines += _indented(column, part)
    for line in msg.lines:
        lines += _indented(column, line)
    if msg.fix:
        lines += _indented(column, f"fix: {msg.fix}")
    return lines


def message_detail(msg: Message) -> str | None:
    """A message's first detail line, as :func:`message_lines` prints it first
    under the head (unwrapped): the ``found / needs`` line, else its first free
    line, else ``fix:``; ``None`` for a message of one line."""
    parts = ([f"{msg.found[0]}: {msg.found[1]}"] if msg.found else []) + (
        [f"this run needs: {msg.needs}"] if msg.needs else [])
    if parts:
        joined = "    ".join(parts)
        return joined if TEXT_COL + len(joined) <= WIDTH else parts[0]
    if msg.lines:
        return str(msg.lines[0])
    return f"fix: {msg.fix}" if msg.fix else None


def message_repeat_lines(msg: Message, count: int, *, indent: int = 0,
                         detail: str | None = None) -> list[str]:
    """A message whose id was printed in full before: ``<text> again (<count>)``
    with the ``[id]`` ending at column 92, then ``detail`` (wrapped, never cut)
    when given."""
    tag = f"[{msg.id}]"
    column = indent + TEXT_COL
    head = wrap_value(f"{msg.text} again ({int(count)})", first_col=column,
                      width=WIDTH - len(tag) - 2)
    lines = [right_align(" " * indent + f"{msg.kind:<{TEXT_COL}}" + head[0], tag)]
    lines += head[1:]
    if detail:
        lines += _indented(column, detail)
    return lines


def _summary_key(msg: Message) -> tuple:
    """One summary line per kind and id; an unclassified message keeps its text."""
    return (msg.kind, msg.id, msg.text if msg.id == "unclassified" else "")


def warning_count(messages: Sequence[Message]) -> int:
    """The closing line's count: distinct WARNING lines of the summary."""
    return len({_summary_key(m) for m in messages if m.kind == "WARNING"})


def warnings_summary_lines(messages: Sequence[Message]) -> list[str]:
    """The WARNINGS block: one line per id, with its stage and count.

    ``messages`` holds one entry per occurrence; each was printed in full where
    it happened.  A text is never cut: it wraps, each continuation starting
    under the text column.  With nothing to report the block is the line
    ``WARNINGS  none``.
    """
    if not messages:
        return ["", "WARNINGS  none"]
    groups: dict[tuple, list] = {}
    for msg in messages:
        entry = groups.setdefault(_summary_key(msg), [msg, 0])
        entry[1] += 1
    ordered = sorted(groups.values(), key=lambda entry: KINDS.index(entry[0].kind))
    counts = []
    for kind, noun in (("ERROR", "error"), ("WARNING", "warning"), ("NOTE", "note")):
        n = sum(1 for msg, _ in ordered if msg.kind == kind)
        if n:
            counts.append(f"{n} {noun}{'' if n == 1 else 's'}")
    id_width = max(24, *(len(msg.id) + 3 for msg, _ in ordered))
    stage_width = min(max(5, *(len(msg.stage) for msg, _ in ordered)), 24)
    lines = heading("Warnings") + [
        "  " + ", ".join(counts) + "; each was printed in full where it happened"]
    for msg, count in ordered:
        left = (f"  {msg.kind:<7} {'[' + msg.id + ']':<{id_width}} "
                f"{msg.stage[:stage_width]:<{stage_width}}   x{count:<3}")
        wrapped = wrap_value(" ".join(str(msg.text).split()), first_col=len(left))
        lines.append((left + wrapped[0]).rstrip())
        lines += wrapped[1:]
    return lines


#: Matches ``GATE <id>[: ]`` including hyphenated and dotted IDs (never a trailing sentence dot).
GATE_RE = re.compile(r"\bGATE\s+([A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*):?\s*")

#: Clauses of a refusal's text, in LORRAX's ``GATE <id>: lead; got: ...; want:
#: ...; fix: ...; why: ...`` grammar.
_CLAUSE = re.compile(r"(?:^|;\s+)(got|want|fix|why|doc):\s*", re.IGNORECASE)


def message_from_exception(error: BaseException) -> Message:
    """The ERROR block for an exception that stopped the run.

    The id is the exception's ``GATE <id>`` name (``unclassified`` without one);
    the text never says GATE.  ``got`` and ``want`` clauses become the found and
    needs line, ``fix`` the fix line, ``why`` a free line.  The full message
    stays on stderr.
    """
    raw = " ".join(str(error).split())
    gate = GATE_RE.search(raw)
    ident = gate.group(1) if gate else "unclassified"
    body = raw[gate.end():] if gate else raw
    pieces = _CLAUSE.split(body)
    lead = pieces[0].strip().rstrip(";").strip()
    clauses = {key.lower(): value.strip().rstrip(".;").strip()
               for key, value in zip(pieces[1::2], pieces[2::2])}
    kind_name = type(error).__name__
    if len(lead) > 300:
        lead = lead[:297].rstrip() + "..."
    lines = ([f"why: {clauses['why']}"] if clauses.get("why") else []) + [
        f"{kind_name}; the full message is on stderr"]
    return Message(
        "ERROR", ident, lead or f"the run stopped with {kind_name}",
        found=("found", clauses["got"]) if clauses.get("got") else None,
        needs=clauses.get("want") or None, lines=tuple(lines),
        fix=clauses.get("fix") or None, stage="")


# ── symmetry, time reversal, k points ───────────────────────────────────────
#: Decimals of a fractional translation and of a k coordinate or weight.
TAU_DIGITS = 3
K_DIGITS = 5


def _clean(values, digits: int):
    """Display values with round-to-zero results made positive zero."""
    array = np.asarray(values, dtype=np.float64).copy()
    array[np.abs(array) < 0.5 * 10.0 ** (-digits)] = 0.0
    return array


def _matrix_text(matrix) -> str:
    rows = np.asarray(matrix, dtype=np.int64).reshape(3, 3)
    return "[" + "; ".join(" ".join(f"{int(v):2d}" for v in row) for row in rows) + "]"


def _used_as(active: set, row: int, n_sym: int) -> str:
    """How the run uses operation ``row``: alone, composed with time reversal, both."""
    alone, with_tr = row in active, row + n_sym in active
    return ("both" if alone and with_tr else "unitary" if alone
            else "with TR" if with_tr else "unused")


def _qe_antiunitary(sym, n_sym: int):
    """QE's ``t_rev`` bit per operation, or ``None`` without a QE schema."""
    binding = getattr(sym, "qe_symmetry_binding", None)
    if binding is None:
        return None
    flags = np.asarray(getattr(sym, "qe_operation_antiunitary", binding.antiunitary),
                       dtype=bool).reshape(-1)
    if flags.shape != (n_sym,):
        raise ValueError(f"symmetry_lines: QE operation typing has shape {flags.shape}, "
                         f"expected ({n_sym},)")
    return flags


def time_reversal_lines(receipt, sym, *, consequence: str | None = None,
                        verbose: bool = False) -> tuple[list[str], "Message | None"]:
    """The ``time reversal`` row (concise in default mode; detailed in verbose)."""
    n_sym = int(np.asarray(sym.Rinv_grid).shape[0])
    qe_tr = _qe_antiunitary(sym, n_sym)
    n_anti = 0 if qe_tr is None else int(np.count_nonzero(qe_tr))
    allowed = bool(sym.trs_allowed)
    note = None
    method = getattr(receipt, "method", "real-space-density") if receipt is not None else None
    if receipt is None:
        if not allowed and n_anti > 0:
            value = "broken (magnetic)"
        else:
            value = ("used" if allowed else "not used") + (
                " (no density check retained)" if verbose else "")
    elif method == "occupied-density-subspace" and receipt.trs_basis == "not-2c":
        value = ("used" if allowed else "not used") + (
            f" (nspin {int(receipt.nspin)}, nspinor {int(receipt.nspinor)}: no 2-component check)"
            if verbose else "")
    else:
        holds = bool(receipt.trs_holds)
        conclusive = (bool(receipt.conclusive) if method == "occupied-density-subspace"
                      else True)
        if holds:
            value = ("used" if allowed else "not used") + (
                "" if conclusive else " (density check inconclusive)")
        else:
            value = "broken (magnetic)"
            if verbose:
                qe = str(getattr(receipt, "trs_basis", "")).startswith("qe")
                note = Message(
                    "NOTE", "time_reversal_broken",
                    (f"QE marks {n_anti} of the {n_sym} operations t_rev = 1 (magnetic)"
                     if n_anti else "the DFT reference breaks time reversal "
                     + ("(magnetic QE run)" if qe else "(magnetic)")))
    lines = kv_lines([("time reversal", value)])
    if verbose and consequence:
        if note is None and LABEL + 2 + len(value) + 2 + len(consequence) <= WIDTH:
            return kv_lines([("time reversal", f"{value}; {consequence}")]), note
        lines += _indented(LABEL + 2, consequence)
    return lines, note


def time_reversal_check(receipt) -> tuple[str, dict] | None:
    """The density check behind the ``time reversal`` row, as one line and its
    fields (the report's DEBUG line and ``symmetry.trs_check`` record), or
    ``None`` when no 2-component check was retained."""
    if receipt is None:
        return None
    method = getattr(receipt, "method", "real-space-density")
    if method == "occupied-density-subspace" and receipt.trs_basis == "not-2c":
        return None
    coverage = 100.0 * float(receipt.trs_coverage)
    fields = {"method": method, "basis": str(receipt.trs_basis),
              "holds": bool(receipt.trs_holds), "coverage_percent": coverage}
    if method == "occupied-density-subspace":
        residual = ("n/a" if receipt.subspace_residual is None
                    else f"{float(receipt.subspace_residual):.1e}")
        evidence = ", ".join(f"{kind} {int(count)}"
                             for kind, count in receipt.evidence_counts)
        fields.update(conclusive=bool(receipt.conclusive), residual=(
            None if receipt.subspace_residual is None else float(receipt.subspace_residual)),
            evidence={str(kind): int(count) for kind, count in receipt.evidence_counts})
        text = (f"2-component density check: basis {receipt.trs_basis}, residual "
                f"{residual}, coverage {coverage:.2f}%, "
                + (evidence or "no independent evidence"))
    else:
        m_rel = "n/a" if receipt.m_rel is None else f"{float(receipt.m_rel):.1e}"
        fields.update(m_rel=None if receipt.m_rel is None else float(receipt.m_rel))
        text = (f"density check: basis {receipt.trs_basis}, |m|/|rho| {m_rel}, "
                f"coverage {coverage:.2f}%")
    return text, fields


def symmetry_lines(sym, *, centroids=None, tr_lines: Sequence[str] = (),
                   verbose: bool = False) -> list[str]:
    """The SYMMETRY block: concise summary by default; full rotation/translation
    matrix table only when ``verbose=True``."""
    rotations = np.asarray(sym.Rinv_grid)
    n_sym = int(rotations.shape[0])
    tau = np.asarray(sym.translations, dtype=np.float64)[:n_sym] / (2.0 * np.pi)
    fractional = int(np.count_nonzero(
        np.any(np.abs(tau - np.rint(tau)) > 1e-7, axis=1)))
    inversion = [f"S{int(r) + 1:02d}" for r in np.flatnonzero(
        np.all(rotations == -np.eye(3, dtype=rotations.dtype), axis=(1, 2)))]
    active = {int(r) for r in np.asarray(sym.active_symmetry_rows,
                                         dtype=np.int32).reshape(-1)}
    used = [_used_as(active, i, n_sym) for i in range(n_sym)]
    n_used = sum(u != "unused" for u in used)
    qe_tr = _qe_antiunitary(sym, n_sym)
    details = []
    if qe_tr is not None and int(np.count_nonzero(qe_tr)):
        n_anti = int(np.count_nonzero(qe_tr))
        details.append(f"{n_sym - n_anti} unitary, {n_anti} magnetic antiunitary")
    if fractional:
        details.append(f"{fractional} fractional")
    details.append(f"inversion {', '.join(inversion)}" if inversion else "no inversion")
    if n_used != n_sym:
        details.append(f"{n_used}/{n_sym} active")
    rows = [("operations", f"{n_sym} ({'; '.join(details)})")]
    if verbose:
        usage = f"all {n_sym} used" if n_used == n_sym else f"{n_used} of {n_sym} used"
        if qe_tr is None:
            diagnostic = str(getattr(sym, "qe_symmetry_diagnostic",
                                     "no authenticated QE data-file-schema.xml"))
            rows.append(("QE types", f"unknown ({diagnostic}); {usage}"))
        else:
            n_anti = int(np.count_nonzero(qe_tr))
            rows.append(("QE types", f"{n_sym - n_anti} unitary, {n_anti} composed with time "
                                     f"reversal; {usage}"))
    lines = kv_lines(rows) + list(tr_lines)
    if centroids is not None:
        verdict = centroids.closure
        if not bool(verdict.closed) or verbose:
            n_ops, n_bad = int(verdict.n_sym), int(verdict.n_violating)
            sites = int(verdict.n_centroids)
            lines += kv_lines([("centroid orbit",
                                f"closed ({n_ops - n_bad}/{n_ops} operations on {sites} sites)"
                                if bool(verdict.closed) else
                                f"NOT closed ({n_bad}/{n_ops} violate on {sites} sites; "
                                f"max residual {float(verdict.worst_residual):.1e} at "
                                f"S{int(verdict.worst_op) + 1:02d})")])
    if not verbose:
        return lines
    header = (f"  {'op':<5} {'QE-TR':<6} {'used as':<9} {'R^-1':<32} "
              f"{'tau':<8} (r' = R^-1 r + tau)")
    lines += ["", header, underline(header)]
    shown = _clean(tau, TAU_DIGITS)
    for i, (rotation, shift) in enumerate(zip(rotations, shown)):
        if used[i] == "unused":
            continue
        flag = "-" if qe_tr is None else ("yes" if bool(qe_tr[i]) else "no")
        lines.append(f"  S{i + 1:02d}   {flag:<6} {used[i]:<9} {_matrix_text(rotation):<32} "
                     f"({shift[0]: .{TAU_DIGITS}f} {shift[1]: .{TAU_DIGITS}f} "
                     f"{shift[2]: .{TAU_DIGITS}f})")
    return lines


def dimensionality_text(sys_dim: int | str | None) -> str | None:
    """Canonical short dimensionality string shared across every LORRAX driver."""
    if sys_dim is None:
        return None
    if isinstance(sys_dim, str):
        s = sys_dim.strip().lower()
        if s in ("3", "3d", "3d bulk", "bulk"):
            return "3D bulk"
        if s in ("2", "2d", "2d slab", "slab"):
            return "2D slab"
        if s in ("1", "1d", "1d wire", "wire"):
            return "1D wire"
        if s in ("0", "0d", "0d isolated", "isolated", "molecule"):
            return "0D isolated"
        return sys_dim.strip()
    return {
        3: "3D bulk",
        2: "2D slab",
        1: "1D wire",
        0: "0D isolated",
    }.get(int(sys_dim), f"{int(sys_dim)}D")


def spin_description(nspin: int, nspinor: int, *, bispinor: bool = False) -> str:
    """Canonical spin row for ELECTRONIC STRUCTURE (concise, physics-standard)."""
    ns, nsp = int(nspin), int(nspinor)
    if nsp == 2:
        base = "non-collinear two-component"
    elif ns == 2:
        base = "collinear spin-polarized (2 channels)"
    else:
        base = "spin-unpolarized (scalar)"
    return base + (", bispinor" if bispinor else "")


def symmetry_inline_text(sym) -> str:
    """Concise single-line symmetry summary for embedding in WAVEFUNCTIONS."""
    rotations = np.asarray(sym.Rinv_grid)
    n_sym = int(rotations.shape[0])
    qe_tr = _qe_antiunitary(sym, n_sym)
    parts: list[str] = []
    if qe_tr is not None and int(np.count_nonzero(qe_tr)):
        n_anti = int(np.count_nonzero(qe_tr))
        parts.append(f"{n_sym - n_anti} unitary, {n_anti} magnetic")
    trs = "time reversal preserved" if bool(getattr(sym, "trs_allowed", True)) else "time reversal broken"
    core = f"{n_sym} ops ({', '.join(parts)})" if parts else f"{n_sym} ops"
    return f"{core}; {trs}"


def grid_shift_text(grid, shift=(0.0, 0.0, 0.0), *, n_k: int | None = None) -> str:
    """Format a k-grid always stating shifted/unshifted and explicit 2-decimal shift."""
    g = tuple(int(v) for v in np.asarray(grid).reshape(-1)[:3])
    s = _clean(np.asarray(shift, dtype=np.float64).reshape(-1)[:3], 2)
    kind = "shifted" if np.any(s) else "unshifted"
    s_txt = f"({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})"
    nk_s = f" ({int(n_k)} k-points)" if n_k is not None else ""
    return f"{g[0]}x{g[1]}x{g[2]} {kind}, shift {s_txt}{nk_s}"


def kgrid_text(wfn, sym=None) -> str:
    """Canonical k-grid line with 2-decimal fractional shift when shifted."""
    grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift_raw = getattr(wfn, "shift", (0.0, 0.0, 0.0))
    shift = _clean(np.asarray(shift_raw, dtype=np.float64).reshape(-1)[:3], 2)
    shift_str = (
        "unshifted"
        if not np.any(shift)
        else "shifted (" + ", ".join(f"{v:.2f}" for v in shift) + ")"
    )
    if sym is not None:
        n_full, n_red = int(sym.nk_tot), int(sym.nk_red)
    else:
        n_full = int(np.prod(grid))
        n_red = int(len(getattr(wfn, "kpoints", ())) or n_full)
    bz = (f"{n_full} full BZ, all stored"
          if n_red == n_full else f"{n_full} full BZ, {n_red} IBZ")
    return f"{grid[0]}x{grid[1]}x{grid[2]} {shift_str} ({bz})"


def galerkin_overlap_text(metric_eps: float) -> str:
    """Interpretable basis-fit fidelity from ``eps = max_k ||G_k - I||_2``."""
    eps = max(0.0, float(metric_eps))
    if eps < 1e-4:
        return ">99.99% fidelity"
    fidelity = max(0.0, 100.0 * (1.0 - eps))
    return f"{fidelity:.2f}% fidelity"


def electronic_structure_lines(
    wfn,
    sym=None,
    *,
    sys_dim: int | str | None = None,
    nelec: float | int | None = None,
    gap_info: str | None = None,
    bispinor: bool = False,
    tr_lines: Sequence[str] = (),
    extra_rows: Sequence[tuple[str, str]] = (),
    verbose: bool = False,
) -> list[str]:
    """Single-source ELECTRONIC STRUCTURE block shared across all LORRAX drivers."""
    rows: list[tuple[str, str]] = []
    dim_str = dimensionality_text(sys_dim)
    if dim_str:
        rows.append(("dimensionality", dim_str))
    nband = getattr(wfn, "nband", None)
    if nband is not None:
        rows.append(("bands", str(int(nband))))
    nspin = int(getattr(wfn, "nspin", 1))
    nspinor = int(getattr(wfn, "nspinor", 1))
    rows.append(("spin", spin_description(nspin, nspinor, bispinor=bispinor)))
    if getattr(wfn, "kgrid", None) is not None:
        rows.append(("k-grid", kgrid_text(wfn, sym)))
    fft = getattr(wfn, "fft_grid", None)
    if fft is not None:
        g = tuple(int(v) for v in np.asarray(fft).reshape(-1)[:3])
        npts = g[0] * g[1] * g[2]
        ecut = getattr(wfn, "ecutwfc", None)
        ecut_str = f"; E_cut = {float(ecut):.1f} Ry" if ecut else ""
        rows.append(("FFT grid", f"{g[0]} x {g[1]} x {g[2]} ({npts:,} points{ecut_str})"))
    if gap_info:
        rows.append(("electronic", str(gap_info)))
    elif nelec is not None:
        rows.append(("electrons", fmt_count(float(nelec))))
    for k, v in extra_rows:
        rows.append((str(k), str(v)))
    lines: list[str] = []
    col = 2 + LABEL
    for k, v in rows:
        wrapped = wrap_value(v, first_col=col)
        lines += kv_lines([(k, wrapped[0])]) + wrapped[1:]
    if tr_lines:
        lines.extend(tr_lines)
    if verbose and getattr(wfn, "cell_volume", None):
        lines += kv_lines([("cell volume", f"{float(wfn.cell_volume):.2f} Bohr^3")])
    return lines


@dataclass(frozen=True)
class ParameterRow:
    """One row of a compact 3-column PARAMETERS table (``parameter | value | source``)."""

    name: str
    value: str
    source: str = "default"


def _norm_param_source(source: str) -> str:
    s = str(source).strip()
    if s.lower() == "cli":
        return "CLI"
    return s


def parameters_lines(
    rows: Sequence[ParameterRow | tuple[str, str, str]],
) -> list[str]:
    """Compact 3-column PARAMETERS table (``parameter | value | source``), <= 92 cols."""
    norm: list[tuple[str, str, str]] = []
    for row in rows:
        if isinstance(row, ParameterRow):
            norm.append((str(row.name), str(row.value), _norm_param_source(row.source)))
        else:
            norm.append((str(row[0]), str(row[1]), _norm_param_source(row[2])))
    if not norm:
        return []
    name_w = min(max(20, *(len(n) for n, _, _ in norm)), 30)
    src_w = min(max(7, *(len(s) for _, _, s in norm)), 10)
    # 2 (indent) + name_w + 2 + val_w + 2 + src_w <= WIDTH
    val_room = max(16, WIDTH - 2 - name_w - 2 - 2 - src_w)
    val_w = min(max(12, *(len(v) for _, v, _ in norm)), val_room)
    header = f"  {'parameter':<{name_w}}  {'value':<{val_w}}  {'source':<{src_w}}".rstrip()
    rule = f"  {'-' * name_w}  {'-' * val_w}  {'-' * src_w}".rstrip()
    lines = [header, rule]
    val_col = 2 + name_w + 2
    for name, value, src in norm:
        if len(value) <= val_w:
            lines.append(f"  {name:<{name_w}}  {value:<{val_w}}  {src:<{src_w}}".rstrip())
        else:
            wrapped = wrap_value(value, first_col=val_col, width=val_col + val_w)
            lines.append(
                f"  {name:<{name_w}}  {wrapped[0]:<{val_w}}  {src:<{src_w}}".rstrip()
            )
            lines.extend(wrapped[1:])
    return lines


def kpoint_lines(wfn, sym, *, extra: Mapping[str, Sequence] = {},
                 verbose: bool = False, show_grid_header: bool = True) -> list[str]:
    """The K POINTS block: optional grid summary and stored k points in crystal
    coordinates (capped at 20 rows unless ``verbose=True``)."""
    lines: list[str] = []
    if show_grid_header:
        grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        shift = _clean(np.asarray(wfn.shift, dtype=np.float64).reshape(-1)[:3], 2)
        shift_text = ("unshifted" if not np.any(shift) else
                      "shift (" + ", ".join(f"{v:.2f}" for v in shift) + ")")
        n_full, n_red = int(sym.nk_tot), int(sym.nk_red)
        head = f"{grid[0]} x {grid[1]} x {grid[2]}, {shift_text} ("
        lines = kv_lines([("k-point grid", head + (
            f"{n_full} full BZ, all stored)" if n_red == n_full
            else f"{n_full} full BZ, {n_red} IBZ)"))]) + [""]
    weights = np.asarray(wfn.kweights, dtype=np.float64)
    if float(np.sum(weights)) != 0.0:
        weights = weights / float(np.sum(weights))
    points = _clean(wfn.kpoints, K_DIGITS)
    weights = _clean(weights, K_DIGITS)
    columns = {name: [str(v) for v in values] for name, values in extra.items()}
    widths = {name: max([len(name)] + [len(v) for v in values]) + 3
              for name, values in columns.items()}
    header = (f"{'ik':>7}{'kx':>11}{'ky':>11}{'kz':>11}{'weight':>11}"
              + "".join(f"{name:>{widths[name]}}" for name in columns))
    lines += [header, underline(header)]
    n_pts = len(points)
    indices = (list(range(n_pts)) if (verbose or n_pts <= 20)
               else list(range(8)) + [None] + list(range(n_pts - 2, n_pts)))
    for i in indices:
        if i is None:
            lines.append(f"  ... ({n_pts - 10} more k points; set LORRAX_DEBUG_PRINT=1 for full list)")
            continue
        p = points[i]
        lines.append(f"{i + 1:>7}{p[0]:>11.{K_DIGITS}f}{p[1]:>11.{K_DIGITS}f}"
                     f"{p[2]:>11.{K_DIGITS}f}{weights[i]:>11.{K_DIGITS}f}"
                     + "".join(f"{columns[name][i]:>{widths[name]}}" for name in columns))
    return lines


# ── stages ───────────────────────────────────────────────────────────────────
#: Indent of a stage's detail rows, and the width of their label column.
DETAIL_INDENT = 6
DETAIL_LABEL = 15


def stage_detail(label: str | None, value: str) -> list[str]:
    """A detail row under the current stage: indent 6, ``label`` padded to 15,
    the value at column 21 and wrapped at 92.  Without a label the value
    starts at the indent; each of its own lines is one row.  With a label and a
    value of several lines (a small table under its key) the first line follows
    the label and every further line is kept verbatim at column 21."""
    pad = " " * DETAIL_INDENT
    if label is None:
        return [(pad + line).rstrip() for line in str(value).splitlines() or [""]]
    column = DETAIL_INDENT + DETAIL_LABEL
    if "\n" in str(value):
        first, *rest = str(value).splitlines() or [""]
        return ([f"{pad}{str(label):<{DETAIL_LABEL - 1}} {first}".rstrip()]
                + [(" " * column + line).rstrip() for line in rest])
    wrapped = wrap_value(value, first_col=column)
    return [f"{pad}{str(label):<{DETAIL_LABEL - 1}} {wrapped[0]}".rstrip()] + wrapped[1:]


# ── timing and memory ───────────────────────────────────────────────────────
#: Minimum displayed wall time in TIMING tables (the two-decimal print floor).
TIMING_DISPLAY_FLOOR_S = 0.005


@dataclass(frozen=True)
class TimingRow:
    """One row of the timing table: a stage (depth 0) or one of its parts (depth >= 1)."""

    label: str
    seconds: float
    depth: int = 0
    device_gb: float | None = None
    host_gb: float | None = None

    def __iter__(self):
        """Allow ``dict(rows)`` / ``label, seconds = row`` unpacking."""
        yield self.label
        yield self.seconds


def _coerce_timing_row(item) -> TimingRow:
    """Accept a :class:`TimingRow` or tuple ``(label, seconds[, device_bytes[, depth[, host_bytes]]])``."""
    if isinstance(item, TimingRow):
        return item
    label = str(item[0])
    seconds = float(item[1])
    peak = item[2] if len(item) > 2 else None
    depth = int(item[3]) if len(item) > 3 else 0
    host_b = item[4] if len(item) > 4 else None
    gb = None if peak is None else float(peak) / 1e9
    hgb = None if host_b is None else float(host_b) / 1e9
    return TimingRow(label, seconds, depth, gb, hgb)


def _debug_timing_env() -> bool:
    raw = os.environ.get("LORRAX_DEBUG_PRINT", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _filter_zero_rows(rows: Sequence[TimingRow]) -> list[TimingRow]:
    """Drop rows below :data:`TIMING_DISPLAY_FLOOR_S` and any children of dropped parents."""
    kept: list[TimingRow] = []
    dropped_depth: int | None = None
    for row in rows:
        if dropped_depth is not None:
            if row.depth > dropped_depth:
                continue
            dropped_depth = None
        if float(row.seconds) < TIMING_DISPLAY_FLOOR_S:
            dropped_depth = row.depth
            continue
        kept.append(row)
    return kept


def timing_lines(rows: Sequence[TimingRow | tuple], *, wall: float,
                 compile: str | None = None,
                 compile_summary: tuple[float, int, int] | None = None,
                 hide_zero: bool = True,
                 append_other: bool = True,
                 notes: Sequence[str] = (), budget_gb: float | None = None,
                 device_peak: tuple[float, str] | None = None,
                 host_peak: tuple[float, float] | None = None,
                 host_peak_stage: str | None = None,
                 ranks_per_node: int | None = None,
                 n_ranks: int | None = None) -> list[str]:
    """The timing table with its device-peak and optional host-RSS columns, then the memory summary.

    ``rows`` accepts :class:`TimingRow` instances or tuples
    ``(label, seconds[, device_bytes[, depth[, host_bytes]]])`` (``depth=0`` parent rows and
    2-space-indented ``depth>=1`` child rows).  When ``hide_zero=True`` (the
    default unless ``LORRAX_DEBUG_PRINT=1``), rows under ``0.005 s`` are
    omitted.  When ``append_other=True``, a closing ``other`` row is appended
    for ``max(wall - sum(depth0_seconds), 0.0)`` whenever ``>= 0.005 s`` so
    top-level rows close to ``100.00%``.  ``device_gb`` is the row's pool
    high-water and ``host_gb`` is the row's measured host RSS peak, each the
    largest over ranks when gathered (``n_ranks``).
    Below the table: the optional ``compile`` summary, driver ``notes``, then
    ``budget``, ``device peak`` (GB and the row that set it) and ``host peak``
    (largest and smallest GB per rank, optional GB/node and peak stage), each
    only when given.
    """
    coerced = [_coerce_timing_row(r) for r in rows]
    if hide_zero and not _debug_timing_env():
        coerced = _filter_zero_rows(coerced)
    if append_other:
        has_other = any(
            r.depth == 0 and r.label in ("other", "other driver work", "(untimed)")
            for r in coerced)
        if not has_other:
            depth0_s = sum(float(r.seconds) for r in coerced if r.depth == 0)
            other_s = max(float(wall) - depth0_s, 0.0)
            if other_s >= TIMING_DISPLAY_FLOOR_S:
                coerced.append(TimingRow("other", other_s, 0, None))
    width = max([36] + [len(row.label) + 2 * row.depth for row in coerced])
    peaks = [row.device_gb for row in coerced if row.device_gb is not None]
    host_gbs = [row.host_gb for row in coerced if row.host_gb is not None]

    def line(label: str, depth: int, seconds: float, gb: float | None,
             hgb: float | None) -> str:
        fraction = 100.0 * float(seconds) / wall if wall else 0.0
        text = (f"  {' ' * (2 * depth)}{label:<{width - 2 * depth}}"
                f"{float(seconds):>11.2f}{fraction:>10.2f}%")
        if peaks:
            text += f"{gb:>12.2f}" if gb is not None else f"{'':>12}"
        if host_gbs:
            text += f"{hgb:>10.2f}" if hgb is not None else f"{'':>10}"
        return text.rstrip()

    header = (f"  {'stage':<{width}}{'wall (s)':>11}{'fraction':>11}"
              + (f"{'device GB':>12}" if peaks else "")
              + (f"{'host GB':>10}" if host_gbs else ""))
    lines = [header, underline(header)]
    for i, row in enumerate(coerced):
        prev_depth = coerced[i - 1].depth if i > 0 else 0
        next_depth = coerced[i + 1].depth if i + 1 < len(coerced) else 0
        # Visually separate major stage groups so columns scan cleanly left-to-right.
        if i > 0 and row.depth == 0 and (prev_depth > 0 or next_depth > 0):
            lines.append("")
        lines.append(line(row.label, row.depth, row.seconds, row.device_gb, row.host_gb))
    table_w = len(header) - 2
    lines.append("  " + "-" * table_w)
    total_host = max(host_gbs) if host_gbs else None
    if total_host is not None and host_peak is not None:
        total_host = max(total_host, float(host_peak[0]))
    lines.append(
        (f"  {'total run':<{width}}{float(wall):>11.2f}{100.0:>10.2f}%"
         + (f"{max(peaks):>12.2f}" if peaks else "")
         + (f"{total_host:>10.2f}" if total_host is not None else "")).rstrip()
    )
    summary_started = False
    def _ensure_gap():
        nonlocal summary_started
        if not summary_started:
            lines.append("")
            summary_started = True

    if compile:
        _ensure_gap()
        lines += kv_lines([("JAX compile", compile)])
    for note in notes:
        _ensure_gap()
        wrapped = wrap_value(note, first_col=4)
        lines += ["  " + wrapped[0]] + wrapped[1:]
    if compile is None and compile_summary is not None:
        fg_wall, misses, hits = compile_summary
        if float(fg_wall) >= 0.05 or (int(misses) + int(hits)) > 0:
            _ensure_gap()
            lines += kv_lines([(
                "JAX compile",
                f"{float(fg_wall):.2f} s ({int(misses)} compiled, {int(hits)} cached)",
            )])
    over = f"max over {n_ranks} ranks" if n_ranks and n_ranks > 1 else ""
    if budget_gb:
        _ensure_gap()
        lines += kv_lines([("memory budget", f"{budget_gb:.2f} GB per device")])
    if device_peak is not None:
        _ensure_gap()
        parts = []
        if over:
            parts.append(over)
        if budget_gb:
            pct = 100.0 * device_peak[0] / budget_gb
            parts.append(f"{pct:.0f}% of budget" if device_peak[0] <= budget_gb
                         else f"{pct:.0f}% - OVER budget")
        detail = f" ({'; '.join(parts)})" if parts else ""
        peak_val = wrap_value(
            f"{device_peak[0]:.2f} GB in {device_peak[1]}{detail}",
            first_col=LABEL + 2)
        lines += kv_lines([("device peak", peak_val[0])]) + peak_val[1:]
    if host_peak is not None:
        _ensure_gap()
        high, low = host_peak
        node_str = (f" ({high * int(ranks_per_node):.2f} GB/node)"
                    if (ranks_per_node is not None and int(ranks_per_node) > 1) else "")
        where_str = f" in {host_peak_stage}" if host_peak_stage else ""
        host_detail = f" (min {low:.2f} GB, max {high:.2f} GB)" if over else ""
        host_val = wrap_value(
            f"{high:.2f} GB/rank{node_str}{where_str}{host_detail}",
            first_col=LABEL + 2)
        lines += kv_lines([("host peak", host_val[0])]) + host_val[1:]
    return lines


# ── settings ────────────────────────────────────────────────────────────────
#: Where a setting's value came from.
SOURCES = ("deck", "cli", "default", "derived", "WFN", "QE", "bundle", "env")
#: Column of a setting's effect (``key`` 24, ``value`` 15, ``source`` 8, gaps).
EFFECT_COL = 52


@dataclass(frozen=True)
class Setting:
    """One row of SETTINGS: the key, its value, where it came from, what it does."""

    key: str
    value: str
    source: str
    effect: str


def settings_lines(rows: Sequence[Setting]) -> list[str]:
    """The SETTINGS table, ``key / value / source / effect``, BerkeleyGW style.

    The caller passes only what the user set, what was derived, and defaults
    that change the result.  An effect wraps to at most two lines at its
    column (52, or further right when a value is longer than 15, up to 20); a
    value longer than 20 pushes its own source and effect right.
    """
    for row in rows:
        if row.source not in SOURCES:
            raise ValueError(f"settings_lines: source {row.source!r} of {row.key} is not "
                             f"one of {SOURCES}")
    # The value column widens to the longest value up to 20, moving the effect
    # column with it, so every effect starts in one column.
    value_width = min(max([15] + [len(row.value) for row in rows]), 20)
    effect_col = EFFECT_COL + value_width - 15
    header = f"  {'key':<24} {'value':<{value_width}} {'source':<8} effect"
    lines = [header, underline(header)]
    for row in rows:
        left = f"  {row.key:<24} {row.value:<{value_width}} {row.source:<8} "
        column = max(len(left), effect_col)
        effect = wrap_value(row.effect, first_col=column)
        if len(effect) > 2:
            tail = " ".join(part.strip() for part in effect[1:])
            room = WIDTH - column
            effect = [effect[0], " " * column + (
                tail if len(tail) <= room else tail[:room - 3].rstrip() + "...")]
        lines.append((left.ljust(column) + effect[0]).rstrip())
        lines += effect[1:]
    return lines


def flag_lines(rows: Sequence[tuple[str, str]]) -> list[str]:
    """The INPUT FLAGS block: a plain ``key value`` echo of what the input
    set, in its order; no source, no effect (the METHOD block says what the
    run does)."""
    width = max([24] + [len(str(key)) + 1 for key, _ in rows])
    return kv_lines([(str(key), str(value)) for key, value in rows], width=width + 1)


# ── outputs ──────────────────────────────────────────────────────────────────
def _file_size_cell(path: str) -> str:
    if not path or str(path) == "-":
        return "-"
    try:
        if os.path.isfile(path):
            return fmt_bytes(os.path.getsize(path))
    except OSError:
        pass
    return "-"


def output_file_lines(rows: Sequence[tuple[str, str, str]], *, directory: str,
                      next_step: str | None = None) -> list[str]:
    """The files table: ``role / state / size / path``, inputs first, paths
    relative to ``directory`` (the one place the log states the run directory).

    ``rows`` are ``(role, state, path)``.  A row whose state is in
    :data:`INPUT_STATES` is an input and prints before the outputs; the order is
    otherwise the caller's.  The caller leaves out the log itself.
    """
    ordered = sorted(rows, key=lambda row: row[1] not in INPUT_STATES)
    width = min(max([ROLE_MIN] + [len(str(role)) for role, _, _ in ordered]), ROLE_MAX)
    state_width = max([9] + [len(str(state)) for _, state, _ in ordered])
    sizes = [_file_size_cell(path) for _, _, path in ordered]
    size_width = max([8] + [len(s) for s in sizes])
    lines = [
        f"  run directory: {os.path.abspath(os.fspath(directory))}",
        "",
        f"  {'role':<{width}}  {'state':<{state_width}}  {'size':>{size_width}}  path",
        f"  {'-' * width}  {'-' * state_width}  {'-' * size_width}  ----",
    ]
    for (role, state, path), size in zip(ordered, sizes):
        lines.append(
            f"  {str(role):<{width}}  {str(state):<{state_width}}  "
            f"{size:>{size_width}}  {display_path(path, directory)}".rstrip()
        )
    if next_step:
        lines.append(f"  {'next':<{LABEL - 1}} {next_step}")
    return lines


# ── closing ──────────────────────────────────────────────────────────────────
def closing_lines(driver: str, status: str, *, ended: datetime, wall_s: float,
                  n_warnings: int) -> list[str]:
    """The rule and the one closing line; the warning count only when nonzero."""
    if status not in ("COMPLETED", "ERROR"):
        raise ValueError(f"closing_lines: status {status!r} is not COMPLETED or ERROR")
    line = f"LORRAX {driver} {status} {fmt_clock(ended)} · {fmt_wall(wall_s)}"
    if n_warnings:
        line += f" · {int(n_warnings)} warning{'' if n_warnings == 1 else 's'}"
    return [RULE, line]


__all__ = [
    "CARD_DETAIL_COL",
    "CARD_INDENT",
    "GATE_RE",
    "INPUT_STATES",
    "KINDS",
    "LABEL",
    "Message",
    "ParameterRow",
    "RULE",
    "RunFacts",
    "SOURCES",
    "Setting",
    "TEXT_COL",
    "TimingRow",
    "WIDTH",
    "closing_lines",
    "device_memory_message",
    "devices_lines",
    "dimensionality_text",
    "display_path",
    "electronic_structure_lines",
    "file_write_card",
    "fixed",
    "flag_lines",
    "fmt_bytes",
    "fmt_clock",
    "fmt_count",
    "fmt_wall",
    "galerkin_overlap_text",
    "header_lines",
    "heading",
    "kgrid_text",
    "kpoint_lines",
    "kv_lines",
    "math_kernel_lines",
    "memory_budget_message",
    "message_detail",
    "message_from_exception",
    "message_lines",
    "message_repeat_lines",
    "milestone_card",
    "output_file_lines",
    "parameters_lines",
    "right_align",
    "settings_lines",
    "spin_description",
    "stage_banner",
    "stage_detail",
    "stage_result",
    "symmetry_lines",
    "table_lines",
    "time_reversal_check",
    "time_reversal_lines",
    "timing_lines",
    "title_lines",
    "underline",
    "warning_count",
    "warnings_summary_lines",
    "wrap_value",
]
