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
    prefix = " " * _DETAIL_INDENT + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] "
    line = prefix + body
    if len(line) > 104 and note:
        avail = 104 - len(prefix) - len(f" · {tail}")
        if avail >= 8:
            clean_note = _clean_item(note)[:avail - 3].rstrip() + "..."
            line = prefix + f"{clean_note} · {tail}"
    return line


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


#: Pending card detail rows keyed by ``(title_prefix, key) -> value``, consumed on
#: the next matching :meth:`LoopProgress.finish`.
_PENDING_CARD_DETAILS: dict[tuple[str, str], str] = {}


def set_card_detail(title_prefix: str, key: str, value: str) -> None:
    """Attach a ``(key, value)`` detail row to the next ``LoopProgress.finish``
    whose title starts with ``title_prefix``."""
    _PENDING_CARD_DETAILS[(str(title_prefix), str(key))] = str(value)


def _consume_card_details(title: str) -> list[tuple[str, str]]:
    """Pop and return any pending card details matching ``title``."""
    matched = [k for k in _PENDING_CARD_DETAILS if str(title).startswith(k[0])]
    return [(key, _PENDING_CARD_DETAILS.pop((pref, key))) for pref, key in matched]


def _merge_card_details(
    details: Sequence[str | tuple[str, str]],
    extra: Sequence[tuple[str, str]],
) -> list[str | tuple[str, str]]:
    """Merge ``extra`` into ``details`` right after ``effective rank`` when present."""
    merged = list(details)
    if not extra:
        return merged
    existing_keys = {
        str(item[0]) for item in merged if isinstance(item, tuple) and len(item) == 2
    }
    to_add = [(k, v) for k, v in extra if k not in existing_keys]
    if not to_add:
        return merged
    insert_at = next(
        (i + 1 for i, item in enumerate(merged)
         if isinstance(item, tuple) and len(item) == 2 and str(item[0]) == "effective rank"),
        len(merged),
    )
    merged[insert_at:insert_at] = to_add
    return merged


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
        max_interval_s: float | None = 20.0,
        min_bar_elapsed_s: float = 0.0,
    ):
        self.num_steps = int(num_steps)
        self.title = _clean_item(title)
        self.item_name = _clean_item(item_name)
        self.item_plural = (
            _clean_item(item_plural) if item_plural is not None
            else _pluralize(self.item_name, self.num_steps)
        )
        self.bar_width = bar_width
        self._max_updates = int(max_updates)
        self.enabled = (jax.process_index() == 0) if enabled is None else bool(enabled)
        self.quiet_single = bool(quiet_single)
        self._max_interval_s = (
            float(max_interval_s)
            if (max_interval_s is not None and float(max_interval_s) > 0.0)
            else None
        )
        self._min_bar_elapsed_s = max(0.0, float(min_bar_elapsed_s))
        self._mask = _milestone_mask(self.num_steps, self._max_updates)
        self._current = 0
        self._start: float | None = None
        self._last_emit: float | None = None
        self._repeat = False
        self._bar_shown = False

    def retarget(self, num_steps: int) -> None:
        """Update total step count and milestone mask (e.g. after runtime chunk planning)."""
        n = max(1, int(num_steps))
        self.num_steps = n
        self._mask = _milestone_mask(n, self._max_updates)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()

    def _emit_start_card(self) -> None:
        if not self._bar_shown and self.enabled and self.num_steps > 1 and self._start is not None:
            self._bar_shown = True
            _say(
                f"{' ' * _CARD_INDENT}[{_fmt_time(self._start)}] "
                f"Starting {self.title} ({self.num_steps} {self.item_plural})",
                phase="start",
            )

    def start(self):
        """Begin timing (and print the opening card header for multi-step loops)."""
        if self._start is None:
            self._start = time.time()
            self._last_emit = self._start
            self._repeat = _repeated_loop(self.title)
            if self._min_bar_elapsed_s <= 0.0:
                self._emit_start_card()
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
        # Deterministic step-mask milestone drives collective stage_wait across all ranks.
        mask_milestone = (
            self._current <= self.num_steps
            and (self._mask[self._current] if count == 1 else
                 np.any(self._mask[previous + 1:self._current + 1])))
        if mask_milestone and wait is not None:
            from common.timing import stage_wait
            stage_wait(wait)
        if self.enabled and self.num_steps > 1 and self._current <= self.num_steps:
            now = time.time()
            time_due = (
                not mask_milestone
                and self._max_interval_s is not None
                and self._last_emit is not None
                and self._current < self.num_steps
                and (now - self._last_emit) >= self._max_interval_s
            )
            if mask_milestone or time_due:
                elapsed = now - self._start
                if self._min_bar_elapsed_s > 0.0 and not self._bar_shown:
                    if elapsed < self._min_bar_elapsed_s:
                        return
                    self._emit_start_card()
                self._last_emit = now
                line = _format_progress(
                    self._current, self.num_steps, elapsed,
                    self.title, self.item_name, self.bar_width, note=note)
                if not self._repeat or self._current == self.num_steps:
                    _say(line, phase="bar")
                else:
                    _LOG.info(line)          # untagged: the rank stream only

    def finish(self, *, details: Sequence[str | tuple[str, str]] = ()):
        """Print the closing ``Completed`` milestone line and optional details."""
        extra_details = _consume_card_details(self.title)
        if self._start is not None and self.enabled:
            if self.num_steps > 1 or not self.quiet_single:
                now = time.time()
                elapsed = max(0.0, now - self._start)
                left = f"{' ' * _CARD_INDENT}[{_fmt_time(now)}] Completed {self.title}"
                merged = _merge_card_details(details, extra_details)
                if (
                    self._min_bar_elapsed_s > 0.0
                    and not self._bar_shown
                    and elapsed < self._min_bar_elapsed_s
                ):
                    _LOG.debug(_right_align(left, fmt_wall(elapsed)))
                    for line in _format_detail_lines(merged):
                        _LOG.debug(line)
                else:
                    phase = "finish" if self._bar_shown else "single"
                    _say(_right_align(left, fmt_wall(elapsed)), phase=phase)
                    for line in _format_detail_lines(merged):
                        _say(line, phase="detail")
        self._start = None
        self._bar_shown = False


class DavidsonProgress:
    """Framed progress bar for iterative Davidson eigensolvers (BSE & NSCF).

    Emits the same ``Starting`` / ``[ HH:MM:SS | ████░░░░░░ |  XX% ]`` /
    ``Completed`` card style as :class:`LoopProgress`, driven safely from a
    Python loop (``solvers.bse_sp_davidson``) or an unordered
    ``jax.debug.callback`` inside ``lax.while_loop`` (``solvers.davidson_fixed``).

    Progress combines converged eigenstate fraction ``n_conv / n_eig`` with
    log-residual decay before the first eigenstate crosses ``tol``, rate-limited
    so the permanent ``.out`` log receives at most ~10-12 concise lines.
    """

    def __init__(
        self,
        *,
        n_eig: int,
        max_iter: int,
        tol: float,
        title: str = "Davidson iterative diagonalization",
        residual_scale: float = 1.0,
        residual_unit: str = "Ry",
        show_residual: bool = False,
        max_updates: int = 10,
        bar_width: int = 10,
        enabled: bool | None = None,
        max_interval_s: float | None = 20.0,
    ):
        self.n_eig = max(1, int(n_eig))
        self.max_iter = max(1, int(max_iter))
        self.tol = max(float(tol), 1e-30)
        self.title = _clean_item(title)
        self.residual_scale = float(residual_scale)
        self.residual_unit = str(residual_unit)
        self.show_residual = bool(show_residual)
        self.max_updates = max(2, int(max_updates))
        self.bar_width = int(bar_width)
        self.enabled = (jax.process_index() == 0) if enabled is None else bool(enabled)
        self._max_interval_s = (
            float(max_interval_s)
            if (max_interval_s is not None and float(max_interval_s) > 0.0)
            else None
        )
        self._start: float | None = None
        self._last_emit: float | None = None
        self._initial_res: float | None = None
        self._last_iter: int = 0
        self._last_conv: int = -1
        self._emitted: int = 0
        self._stride = max(2, self.max_iter // self.max_updates)
        self._bar_shown = False

    def start(self):
        """Emit the opening ``Starting`` line."""
        if self._start is None:
            self._start = time.time()
            self._last_emit = self._start
            if self.enabled:
                self._bar_shown = True
                noun = "eigenstate" if self.n_eig == 1 else "eigenstates"
                _say(
                    f"{' ' * _CARD_INDENT}[{_fmt_time(self._start)}] "
                    f"Starting {self.title} ({self.n_eig} {noun}, cap {self.max_iter} iters)",
                    phase="start",
                )
        return self

    def _fraction(self, n_conv: int, max_res: float, done: bool) -> float:
        if done or n_conv >= self.n_eig:
            return 1.0
        conv_f = min(1.0, max(0.0, float(n_conv) / float(self.n_eig)))
        if not np.isfinite(max_res) or max_res <= 0.0:
            return conv_f
        if self._initial_res is None:
            self._initial_res = max(max_res, self.tol * 10.0)
        log_f = 0.0
        if self._initial_res > self.tol:
            import math
            denom = math.log(self._initial_res / self.tol)
            if denom > 0.0:
                log_f = max(0.0, min(0.95, math.log(self._initial_res / max(max_res, self.tol)) / denom))
        return min(0.95, max(conv_f, 0.90 * log_f))

    def update(self, iteration, n_conv, max_res, matvecs=None, status=None) -> None:
        """Record one Davidson iteration (safe to invoke from ``jax.debug.callback``)."""
        if not self.enabled:
            return
        if self._start is None:
            self.start()
        it = int(np.asarray(iteration))
        conv = int(np.asarray(n_conv))
        res = float(np.asarray(max_res))
        st = None if status is None else int(np.asarray(status))
        if it <= self._last_iter:
            return
        done = (conv >= self.n_eig) or (it >= self.max_iter) or (st is not None and st != 0)
        now = time.time()
        time_due = (
            self._max_interval_s is not None
            and self._last_emit is not None
            and (now - self._last_emit) >= self._max_interval_s
        )
        # Emit on iter 1, completion, milestone convergence jumps, stride, or elapsed timeout.
        should_emit = (
            it == 1
            or done
            or time_due
            or (conv > self._last_conv and self._emitted < self.max_updates)
            or (it - self._last_iter >= self._stride and self._emitted < self.max_updates + 2)
        )
        if not should_emit:
            return
        self._last_emit = now
        frac = self._fraction(conv, res, done)
        pct = int(round(100.0 * frac))
        filled = min(max(int(round(self.bar_width * frac)), 0), self.bar_width)
        bar = "█" * filled + "░" * (self.bar_width - filled)
        it_w = len(str(self.max_iter))
        ev_w = len(str(self.n_eig))
        if self.show_residual:
            res_scaled = res * self.residual_scale
            res_txt = f"{res_scaled:.2e} {self.residual_unit}" if np.isfinite(res_scaled) else "inf"
            body = (
                f"iter {it:{it_w}d}/{self.max_iter} · "
                f"{conv:{ev_w}d}/{self.n_eig} conv · res {res_txt}"
            )
            line = " " * _DETAIL_INDENT + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] {body}"
            if len(line) > 92:
                body = f"it {it:{it_w}d}/{self.max_iter} · {conv:{ev_w}d}/{self.n_eig} · res {res_txt}"
                line = " " * _DETAIL_INDENT + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] {body}"
        else:
            noun = "eigenstate" if self.n_eig == 1 else "eigenstates"
            body = f"iter {it:{it_w}d}/{self.max_iter} · {conv:{ev_w}d}/{self.n_eig} {noun} converged"
            line = " " * _DETAIL_INDENT + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] {body}"
            if len(line) > 92:
                body = f"iter {it:{it_w}d}/{self.max_iter} · {conv:{ev_w}d}/{self.n_eig} converged"
                line = " " * _DETAIL_INDENT + f"[ {_fmt_time(time.time())} | {bar} | {pct:3d}% ] {body}"
        _say(line, phase="bar")
        self._last_iter = it
        self._last_conv = conv
        self._emitted += 1

    def finish(self, *, details: Sequence[str | tuple[str, str]] = ()):
        """Emit the closing ``Completed`` milestone and optional aligned details."""
        if self._start is not None and self.enabled:
            now = time.time()
            elapsed = max(0.0, now - self._start)
            left = f"{' ' * _CARD_INDENT}[{_fmt_time(now)}] Completed {self.title}"
            phase = "finish" if self._bar_shown else "single"
            _say(_right_align(left, fmt_wall(elapsed)), phase=phase)
            for line in _format_detail_lines(details):
                _say(line, phase="detail")
        self._start = None
        self._bar_shown = False
