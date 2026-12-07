"""Lightweight progress reporting for long-running loops.

  LoopProgress   — context manager for Python for-loops (no JAX overhead)

For multi-step loops (``num_steps > 1``), it emits a framed timestamped card::

    [01:28:59] Starting ISDF zeta fit (8 mu-batches)
               [ 01:29:08 | █░░░░░░░░░ |  12% ] mu-batch 1 / 8 · ETA 68 s
               [ 01:29:37 | ██████████ | 100% ] mu-batch 8 / 8 · ETA 0 s
    [01:29:37] Completed ISDF zeta fit                                          38.4 s

Single-step loops (``num_steps <= 1``) suppress the ``Starting`` / ``1 / 1``
progress bar and emit only the closing ``Completed`` milestone (unless
``quiet_single=True``).

Each line is an INFO record of the ``lorrax.progress`` logger carrying the
``progress`` block, so a driver session shows it in the main log
(``common.log``).  Within one manual stage (``common.timing``), a later loop
with the title of an earlier one is a repeat: the main log shows only its
``Starting``, its final bar and its ``Completed`` line; its other milestones
are untagged INFO, which only the rank stream prints.  Milestone steps are
precomputed as a static boolean mask, and ``enabled=False`` (non-rank-0
processes) logs nothing.
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import jax
import numpy as np

from common.log import block, get_logger
from common.timing import _right_align, fmt_wall


PrintFn = Callable[[str], None]

#: The progress logger; its lines carry the ``progress`` block.
_LOG = get_logger("progress")
_CARD_INDENT = 2
_DETAIL_INDENT = 13   # aligns under text after "  [HH:MM:SS] "

_ASCII_ITEM = {"μ": "mu", "τ": "tau", "ω": "omega", "χ": "chi", "Σ": "Sigma", "ζ": "zeta"}


def _clean_item(text: str) -> str:
    return "".join(_ASCII_ITEM.get(ch, ch) for ch in str(text))


def _pluralize(item_name: str, count: int) -> str:
    clean = _clean_item(item_name).strip()
    if count == 1 or not clean:
        return clean
    if clean.endswith(("ch", "sh", "s", "x", "z")):
        return clean + "es"
    if clean.endswith("y") and len(clean) >= 2 and clean[-2].lower() not in "aeiou":
        return clean[:-1] + "ies"
    return clean + "s"


def _say(text: str, *, phase: str) -> None:
    _LOG.info(text, extra=block("progress", phase=phase))


def _fmt_time(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    if sec < 100:
        return f"{sec} s"
    return fmt_wall(sec)


def _milestone_mask(num_steps: int, max_updates: int) -> np.ndarray:
    """Boolean mask of length num_steps+1 (1-indexed); True at milestone steps."""
    n = max(1, int(num_steps))
    n_emit = min(n, max(1, int(max_updates)))
    milestones = np.rint(np.linspace(1, n, n_emit)).astype(np.int32)
    mask = np.zeros(n + 1, dtype=np.bool_)
    mask[milestones] = True
    return mask


def _repeated_loop(title: str) -> bool:
    """Whether the open manual stage already ran a loop titled ``title``
    (``timing.ManualStage.first_loop``); never outside a manual stage."""
    try:
        from common.timing import current_manual_stage
        stage = current_manual_stage()
        return stage is not None and not stage.first_loop(title)
    except Exception:          # noqa: BLE001 - output never fails a run
        return False


def _format_progress(
    step: int, num_steps: int, elapsed: float,
    title: str, item_name: str, bar_width: int,
    *, note: str | None = None,
) -> str:
    pct = int(round(100.0 * step / max(num_steps, 1)))
    filled = min(max(int(round(bar_width * step / max(num_steps, 1))), 0), bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)
    if step >= num_steps:
        eta = 0.0
    else:
        eta = max(0.0, elapsed / max(step, 1) * (num_steps - step))
    tail = f"ETA {_fmt_eta(eta)}"
    if note:
        body = f"{_clean_item(note)} · {tail}"
    else:
        digits = len(str(num_steps))
        item = _clean_item(item_name)
        body = f"{item} {step:{digits}d} / {num_steps} · {tail}"
    return (
        " " * _DETAIL_INDENT
        + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] {body}"
    )


def _format_detail_lines(details: Sequence[str | tuple[str, str]]) -> list[str]:
    """Format optional summary lines aligned to column 13 under Completed."""
    pairs = [d for d in details if isinstance(d, tuple) and len(d) == 2]
    key_w = max((len(str(k)) for k, _ in pairs), default=0)
    out: list[str] = []
    pad = " " * _DETAIL_INDENT
    for item in details:
        if isinstance(item, tuple) and len(item) == 2:
            k, v = item
            out.append(f"{pad}{str(k):<{key_w + 2}} {v}".rstrip())
        else:
            for ln in str(item).splitlines():
                out.append(f"{pad}{ln}".rstrip())
    return out


# ---------------------------------------------------------------------------
#  Python for-loop progress (no JAX overhead)
# ---------------------------------------------------------------------------

class LoopProgress:
    """Progress tracker for Python for-loops.

    Usage::

        total_nodes = sum(w.n_tau for w in windows)
        progress = LoopProgress(total_nodes, title="correlation Sigma_c tau sweep",
                                item_name="tau node")
        for win in windows:
            for t_node in win.nodes.t:
                do_work(t_node)
                progress.step()
        progress.finish()

    ``max_updates`` bounds the number of milestones in the main log. A
    batched ``step(count=n)`` reports the current count once when it crosses
    one or more milestones. Single-step loops (``num_steps <= 1``) suppress
    the progress bar and emit only a closing ``Completed`` milestone unless
    ``quiet_single=True``. ``print_fn`` is accepted and unused: the lines
    go to ``lorrax.progress``.
    """

    def __init__(
        self, num_steps: int, print_fn: PrintFn | None = None, *,
        title: str = "loop", item_name: str = "step",
        item_plural: str | None = None,
        max_updates: int = 10, bar_width: int = 10,
        enabled: bool | None = None,
        quiet_single: bool = False,
    ):
        self.num_steps = int(num_steps)
        self.title = _clean_item(title)
        self.item_name = _clean_item(item_name)
        self.item_plural = (
            _clean_item(item_plural) if item_plural is not None
            else _pluralize(self.item_name, self.num_steps)
        )
        self.bar_width = bar_width
        self.enabled = (jax.process_index() == 0) if enabled is None else bool(enabled)
        self.quiet_single = bool(quiet_single)
        self._mask = _milestone_mask(self.num_steps, max_updates)
        self._current = 0
        self._start: float | None = None
        self._repeat = False
        self._bar_shown = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()

    def start(self):
        """Begin timing (and print the opening card header for multi-step loops)."""
        if self._start is None:
            self._start = time.time()
            self._repeat = _repeated_loop(self.title)
            if self.enabled and self.num_steps > 1:
                self._bar_shown = True
                _say(
                    f"{' ' * _CARD_INDENT}[{_fmt_time(self._start)}] "
                    f"Starting {self.title} ({self.num_steps} {self.item_plural})",
                    phase="start",
                )
        return self

    def step(self, wait=None, *, count: int = 1, note: str | None = None):
        """Advance ``count`` logical iterations after their work is dispatched.

        ``wait`` is an optional JAX value; under ``LORRAX_STAGE_SYNC=1``
        (``common.timing.stage_sync``) it is blocked on at a milestone step
        before the line is timed.  Every process enters the wait (INVARIANTS
        row 21).  ``note`` optionally replaces the default ``<item> k / N``
        text for phase-labeled loops.
        """
        if count < 0:
            raise ValueError("progress count must be nonnegative")
        if count == 0:
            return
        if self._start is None:
            self.start()
        previous = self._current
        self._current += count
        milestone = (
            self._current <= self.num_steps
            and (self._mask[self._current] if count == 1 else
                 np.any(self._mask[previous + 1:self._current + 1])))
        if milestone and wait is not None:
            from common.timing import stage_wait
            stage_wait(wait)
        if self.enabled and milestone and self.num_steps > 1:
            elapsed = time.time() - self._start
            line = _format_progress(
                self._current, self.num_steps, elapsed,
                self.title, self.item_name, self.bar_width, note=note)
            if not self._repeat or self._current == self.num_steps:
                _say(line, phase="bar")
            else:
                _LOG.info(line)          # untagged: the rank stream only

    def finish(self, *, details: Sequence[str | tuple[str, str]] = ()):
        """Print the closing ``Completed`` milestone line and optional details."""
        if self._start is not None and self.enabled:
            if self.num_steps > 1 or not self.quiet_single:
                now = time.time()
                elapsed = max(0.0, now - self._start)
                left = f"{' ' * _CARD_INDENT}[{_fmt_time(now)}] Completed {self.title}"
                phase = "finish" if self._bar_shown else "single"
                _say(_right_align(left, fmt_wall(elapsed)), phase=phase)
                for line in _format_detail_lines(details):
                    _say(line, phase="detail")
        self._start = None
        self._bar_shown = False
