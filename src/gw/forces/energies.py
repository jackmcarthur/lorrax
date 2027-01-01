"""The two energies and their slopes, each from one forward and one backward pass.

* RPA correlation, ``E_c = (1/N_q) sum_q int dnu/2pi {ln det[1 + K] - Tr K}``, and exact exchange minus the xc
  energy of the DFT run.
* Carriers: bands ``n`` with weights ``p_n``, electrons positive and holes negative,

      J = sum_kn p_kn E^GW_kn,      E^GW_n = e_n + <n|Sigma_x + Sigma_c(e_n) - V_xc|n> ,

  the quasiparticle part of the energy of an exciton, or of the many excitons that light makes.  One-shot
  GW keeps the states of the DFT run and reads each at its own energy, so only the weights enter, not the
  coherences between bands.  States and energies move with the atoms.  With the slopes the BSE wrote
  (:mod:`gw.forces.kernel`) it is the whole energy of the excitons, exchange and attraction included.

Both are sums over outer states (the occupied ones, the carriers) with stored bands and with omitted ones
inside, so :func:`_outer_slope` serves both.  Theory: docs/theory/rpa-forces.md, docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
import inspect

import jax
import jax.numpy as jnp
import numpy as np

from common import collectives, timing
from common.log import get_logger
from common.units import RYD_TO_EV

from .. import band_tail_algebra as algebra
from . import matrices, quadrature
from .active import follow, rotated
from .bands import (
    Backward, Outer, StoredBands, _eff_target, _raw_rows, _raw_split, _rows_shape, _temp_rows_ctx, _temp_split_ctx,
    carrier_terms, exchange_term, power_terms, response_terms)
from .closure import Closure
from .head import Cell
from .kernel import Kernel
from .meanfield import MeanField, Slope, conjugate_gradients, dots, head_wanted
from .planewaves import (
    ROWS, _embed_rows_local_program, _energy_diff_program, _slice_rows_local_program, combine, everywhere, overlaps,
    project_out_rows, row_products, zeros)
from .preparation import Joined, Preparation, Stack
from .quadrature import N_POWERS

log = get_logger(__name__)
#: Largest differences between the run that wrote the slopes of the kernel and this one: of <n|slope_n>, relative to
#: the largest, and of the attraction, relative or in eV.  Without q + G = 0 the attraction may be close to zero.
_SAME_ORBITALS, _SAME_SCREENING = 1.0e-4, (0.05, 0.02)
#: Empty bands closer (Ry) than this to the first omitted one do not mix with the omitted ones.
_BELOW_BORDER = 1.0
#: Minimum dropped rank-local complex entries ``n_k * (l_tot - k_act) * n_g`` to justify active-band CG slicing.
_ACTIVE_CG_MIN_SAVED_ELEMS = 5_000_000


def _weights(prep: Preparation) -> tuple:
    """``N_k p`` of the stored bands, as chi0 counts the occupied ones, and how deep (Ry) electrons and holes lie."""
    p, n = np.zeros(prep.energy.shape), min(prep.energy.shape[1], prep.carriers.shape[1])
    p[:, :n] = prep.carriers[:, :n]
    states = getattr(prep, "states", None)
    if states is not None:                                          # the bands only stand for the omitted ones
        return p, states.depth(prep.gap)
    return p, tuple(float(max(np.max(np.where(p != 0.0, d, 0.0)), 0.0)) for d in (prep.energy - prep.gap, -prep.energy))


#: Largest negative weight of an empty band that may join the occupied states in the trial vectors.
_SMALL_HOLE = 1.0e-2
#: Moments of the omitted bands below this part of the regular ones that make them definite are rounding.
_ROUNDING = 1.0e-12


def _carriers_in_trial(prep: Preparation) -> float:
    """How much of the carriers' moments joins those of the occupied states where trial vectors are made.

    An electron in an empty cage lies where no occupied state tells how the omitted bands answer.  The states that are
    occupied with the carriers there tell it, and need no other moments: all of the carriers as long as no weight gets
    negative, nothing where an empty state has a negative one.  A small one is what a hole of quasiparticles has of empty bands.
    """
    p, _ = _weights(prep)
    share = 0.0 if (p[:, prep.n_occ:] < -_SMALL_HOLE).any() else 1.0 / max(1.0, -float(p[:, :prep.n_occ].min(initial=0.0)))
    prep.receipt["carriers_in_trial"] = share
    return share


def _accepts_kwarg(fn, name: str) -> bool:
    """True when ``fn`` accepts keyword argument ``name`` (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_cg(apply, rhs, precondition, mesh, *, what: str, stats: dict | None = None):
    """Call :func:`conjugate_gradients`, forwarding ``stats`` when supported."""
    if stats is not None and _accepts_kwarg(conjugate_gradients, "stats"):
        return conjugate_gradients(apply, rhs, precondition, mesh, what=what, stats=stats)
    return conjugate_gradients(apply, rhs, precondition, mesh, what=what)


def _aside(obj):
    """Return ``obj.aside()`` when supported, else a no-op context manager (for lightweight unit stubs)."""
    return obj.aside() if hasattr(obj, "aside") else nullcontext()


def _fields_aside(prep):
    """Return ``prep.fields_aside()`` when supported, else a no-op context manager."""
    return prep.fields_aside() if hasattr(prep, "fields_aside") else nullcontext()


@dataclass
class Workspace:
    """What the slopes of one ground state share."""

    prep: Preparation
    rule: quadrature.ResponseRule
    stored: StoredBands
    field: MeanField
    closure: Closure
    chi: Stack                          # stored sums of chi0: the times of the rule, then the powers

    @classmethod
    def of(cls, prep: Preparation, n_nu: int = 0, *, kernel: Kernel | None = None,
           max_depth_override: float | None = None,
           closest_override: float | None = None) -> "Workspace":
        max_depth = (
            float(max_depth_override)
            if max_depth_override is not None
            else (max(_weights(prep)[1]) if prep.carriers is not None else 0.0)
        )
        has_car = (prep.carriers is not None) or (max_depth_override is not None and float(max_depth_override) > 0.0)
        deep = has_car and max_depth > quadrature.REACH * prep.gap
        closest = (
            None if not has_car
            else (float(closest_override) if closest_override is not None else prep.gap - (0.0 if deep else max_depth))
        )
        rule = quadrature.shared(lambda: quadrature.response_rule(
            prep.gap, float(np.ptp(prep.energy)), n_nu, deep=deep, closest=closest))
        if rule.frequency_error > 1.0e-2:
            log.warning(
                f"forces: {len(rule.nu)} frequencies integrate a pair of transitions at the gap of "
                f"{prep.gap * RYD_TO_EV:.3f} eV with an error of {rule.frequency_error:.0e}; raise "
                "force_frequencies.")
        if not rule.error <= 1.0e-2:
            log.warning(f"forces: {len(rule.tau)} imaginary times give the slope of the response with an error of {rule.error:.0e}.")
        prep.receipt.update(frequency_error=rule.frequency_error, time_error=rule.error)
        with timing.section("forces.stored", announce=True, label="Forces: orbitals and stored bands"):
            stored = (
                StoredBands(prep, kernel=kernel)
                if (kernel is not None and _accepts_kwarg(StoredBands.__init__, "kernel"))
                else StoredBands(prep)
            )
            field = MeanField(prep, stored)
            closure = Closure(prep, field.setup, stored.spheres)
            prep.lap("orbitals and mean field")
            chi_tau = prep.band_sums(list(response_terms(prep.energy, prep.n_occ, 1.0j * rule.tau)),
                                     len(rule.tau))
            try:
                chi = Joined(chi_tau, prep.stored, N_POWERS)
                prep.lap("sums of chi0")
            except BaseException:
                chi_tau.release()
                raise
        return cls(prep, rule, stored, field, closure, chi)

    def release(self) -> None:
        """Release the chi0 stack, VNL pack, closure cover, and transient stored-band caches."""
        if getattr(self, "field", None) is not None and hasattr(self.field, "release"):
            self.field.release()
        if getattr(self, "closure", None) is not None and hasattr(self.closure, "release"):
            self.closure.release()
        if getattr(self, "stored", None) is not None and hasattr(self.stored, "release"):
            self.stored.release()
        chi, self.chi = self.chi, None
        if chi is None:
            return
        if isinstance(chi, Joined):
            own = chi.parts[0]
            if own is not None and own is not getattr(self.prep, "stored", None):
                own.release()
        elif hasattr(chi, "release"):
            chi.release()


# ---------------------------------------------------------------------------
# All frequencies of all q
# ---------------------------------------------------------------------------

def _release(*stacks) -> None:
    """Release any live ``Stack`` objects (safe with ``None``)."""
    for stack in stacks:
        if stack is not None:
            stack.release()


def _release_forward_stacks(work: Workspace) -> None:
    """Release forward-only ``work.chi`` (chi_tau) and ``prep.stored`` at last use (Sub-lever 4a).

    Preserves ``prep.stored`` whenever ``prep._keep_handoff`` is set so band-tail handoff stays intact.
    """
    prep = work.prep
    chi, work.chi = work.chi, None
    if chi is not None:
        if isinstance(chi, Joined):
            own = chi.parts[0]
            if own is not None and own is not getattr(prep, "stored", None):
                own.release()
        elif hasattr(chi, "release"):
            chi.release()
    if not bool(getattr(prep, "_keep_handoff", False)):
        stored = getattr(prep, "stored", None)
        if stored is not None and hasattr(stored, "release"):
            prep.stored = None
            stored.release()


def _screen(work: Workspace, chi: Stack, c, line: Stack | None = None, c_line=None, rule=None,
            pairs: Stack | None = None, cell: Cell | None = None, *,
            release_on_last: tuple = (), release_forward: bool = False) -> tuple:
    """The screening for RPA, or with ``line`` for the carriers: ``(energy, z, z_line, pulls)``."""
    from common.host_spill import safe_delete
    from lxkit import memory

    prep, chi_rule = work.prep, work.rule
    n_nu, points = len(chi_rule.nu), () if rule is None else rule.points
    n_z, carriers = len(points), line is not None
    sets = 2 if carriers else 1
    edge = prep.levels.edge_ry
    units = dict(edge=edge, factor=2.0 * prep.g_s / edge)
    z = pulls = z_line = None
    sums, energy = {}, np.zeros(3)
    held = 2 if carriers else 1
    ops_face = algebra.face_ops(prep.mesh)
    share = _carriers_in_trial(prep) if carriers else 0.0
    kept_all = np.zeros(prep.n_q, dtype=np.float64)
    is_whole_any = algebra.group_width(prep.n_q, prep.n_mu, prep.mesh) > 1
    fs_has_sym = _accepts_kwarg(matrices.frequency_stage, "symmetrize_pull")
    fs_has_herm = _accepts_kwarg(matrices.frequency_stage, "hermitian_moments")
    fs_has_pack = _accepts_kwarg(matrices.frequency_stage, "pack_mm")
    fs_has_pull_sink = _accepts_kwarg(matrices.frequency_stage, "pull_sink")
    fs_has_val_sink = _accepts_kwarg(matrices.frequency_stage, "value_sink")
    c_reg = tuple(sum(w_r * x_r**k for x_r, w_r in algebra._REGULAR) for k in range(4))
    n_tau = len(chi_rule.tau)
    n_line = 0 if c_line is None else int(c_line.shape[1])
    one_hot_z = np.zeros((1, int(c.shape[1])), dtype=np.float64)
    one_hot_z[0, n_tau] = 1.0

    def samples(on, rows):
        return chi.mixed(c[on], rows), line.mixed(c_line[on], rows) if carriers else None

    def back(on, rows, k_bar, s):
        z.add(2.0 * prep.g_s * c[on], rows, k_bar)
        k_bar.clear()                                               # before the samples of the next block come
        if carriers:
            z_line.add(c_line[on], rows, s)
            s.clear()

    def _acc_inplace(keys, parts) -> None:
        for r, x in zip(keys, parts):
            if r in sums:
                prev = sums[r]
                sums[r] = ops_face.lin((1.0, prev), (1.0, x), donate_first=True)
                safe_delete(x)
            else:
                sums[r] = x

    def add(i, parts):
        _acc_inplace((*range(4 * i, 4 * i + 4), 4 * sets + i), parts)

    def wings(which_cell, i, rows, active):
        return which_cell.operands(i, rows) if active and which_cell.row in rows else ([], (), {})

    def one_group(rows, is_last: bool):                             # its matrices go before the next one starts
        q_weight = prep.q_weight[rows.start:rows.stop]
        whole = len(rows) > 1 and algebra.group_width(len(rows), prep.n_mu, prep.mesh) > 1
        stream_sinks = (not whole) and (not is_whole_any)
        h = prep.frame.get(0, rows)
        h_args = [h] if whole else [h, ops_face.adj(h)]
        h_kw = {"with_h_dag": not whole}

        def moments(i, carried=0.0):
            """Those of set ``i``, with ``carried`` times those of the carriers."""
            def one(stack, k):
                x = stack.get(4 * i + k, rows)
                return x if carried == 0.0 else ops_face.lin((1.0, x), (carried, stack.get(4 + k, rows)))
            return [one(stack, k) for stack in (prep.closure, prep.stored) for k in range(4)]

        tail = prep.run(matrices.tail_stage, [*moments(0, share), *h_args], **units, **h_kw)
        trial, t0, occupied = tail["trial"], tail["t"], tail["occupied"]
        choice = tail.get("choice")
        del tail
        mine = prep.run(matrices.carrier_stage, [*moments(1), *h_args, *t0], edge=edge, **h_kw) if carriers else ()
        if choice is not None:
            kept_c = np.asarray(choice[0], dtype=np.float64)
            weight_c = np.asarray(choice[1], dtype=np.float64)
            iso_c = np.asarray(choice[2], dtype=np.float64)
            kept = kept_c
        else:
            # Fallback only when a stub tail_stage omits "choice".
            size = [np.abs(algebra.diagonal(x[1], prep.mesh)).max(axis=1) for x in (occupied, trial)]
            kept = (size[0] > _ROUNDING * size[1]) * 1.0
            kept_c = kept.copy()
            weight_c = np.full(len(rows), algebra._REGULAR_CHOICES[0][1], dtype=np.float64)
            iso_c = np.full(len(rows), algebra._REGULAR_CHOICES[0][2], dtype=np.float64)
        kept_all[rows.start:rows.stop] = kept
        if share != 0.0:                                            # the same t, so their static value is linear too
            occupied = [ops_face.lin((1.0, x), (-share * kept, y)) for x, y in zip(occupied, mine)]
        if not whole:
            room_grp = memory.room_or_none(bucketed=True)
            if room_grp is not None:
                eff_grp = _eff_target(prep)
                live_used_grp = max(0.0, float(prep.device_budget) - float(room_grp))
                pack_mm_grp = min(float(room_grp), max(0.0, eff_grp - live_used_grp)) if eff_grp > 0.0 else float(room_grp)
            else:
                pack_mm_grp = False
        else:
            pack_mm_grp = None

        # Zero extra persistent Stack rows: hold only two transient per-group accumulators freed before next q-group.
        trial_acc = {"static": None, "reg": None}

        def _add_trial_pull(tp) -> None:
            tp0, tp1, tp2, tp3, tp_m1 = tp
            reg_step = ops_face.lin(
                (c_reg[0], tp0), (c_reg[1], tp1), (c_reg[2], tp2), (c_reg[3], tp3),
            )
            if trial_acc["reg"] is None:
                trial_acc["reg"] = reg_step
            else:
                trial_acc["reg"] = ops_face.lin((1.0, trial_acc["reg"]), (1.0, reg_step), donate_first=True)
                safe_delete(reg_step)
            if carriers and share != 0.0:
                sw = share * kept_c
                for k_i, tp_k in enumerate((tp0, tp1, tp2, tp3)):
                    r_c = 4 + k_i
                    if r_c in sums:
                        sums[r_c] = ops_face.lin((1.0, sums[r_c]), (sw, tp_k), donate_first=True)
                    else:
                        sums[r_c] = ops_face.lin((sw, tp_k))
            _acc_inplace((0, 1, 2, 3), (tp0, tp1, tp2, tp3))
            if trial_acc["static"] is None:
                trial_acc["static"] = tp_m1
            else:
                trial_acc["static"] = ops_face.lin((1.0, trial_acc["static"]), (1.0, tp_m1), donate_first=True)
                safe_delete(tp_m1)

        def blocks(n, r_grp, n_held):
            for on in prep.blocks(n, r_grp, n_held):
                n_extra = int(trial_acc["static"] is not None) + int(trial_acc["reg"] is not None)
                while sums and prep.short(r_grp, max(0, len(sums) - n_extra)):  # they wait on the host
                    r, x = sums.popitem()
                    prev = pulls.get(r, r_grp)
                    merged = ops_face.lin((1.0, prev), (1.0, x), donate_first=True)
                    safe_delete(x)
                    sym_m = ops_face.herm(merged)
                    if sym_m is not merged:
                        safe_delete(merged)
                    pulls.put(r, r_grp, sym_m)
                yield on

        def _pull_sink(tag: str, parts) -> None:
            if tag in ("pull", "pull_car", "head"):
                add(0, parts)
            elif tag == "carrier_pull":
                add(1, parts)
            elif tag == "trial_pull":
                _add_trial_pull(parts)
            else:
                raise KeyError(f"unexpected pull_sink tag: {tag!r}")

        def _value_sink(val) -> None:
            by_q = (algebra.column_sums if carriers else algebra.diagonal)(val, prep.mesh)
            energy[0] += float(q_weight @ by_q.sum(axis=1))

        def _pairs_value_sink(val) -> None:
            energy[1] += float(q_weight @ algebra.column_sums(val, prep.mesh).sum(axis=1))

        base_fs_kw = {}
        if fs_has_sym:
            base_fs_kw["symmetrize_pull"] = False
        if fs_has_herm:
            base_fs_kw["hermitian_moments"] = True
        if not whole and fs_has_pack:
            base_fs_kw["pack_mm"] = pack_mm_grp
        if stream_sinks and fs_has_pull_sink:
            base_fs_kw["pull_sink"] = _pull_sink

        freq_fs_kw = dict(base_fs_kw)
        if stream_sinks and fs_has_val_sink:
            freq_fs_kw["value_sink"] = _value_sink

        try:
            for on in blocks(n_nu, rows, held):
                x, lines = samples(on, rows)
                k_bar, s = [], []
                for i in on:
                    extra, tables, options = wings(cell, i, rows, cell is not None and cell.logarithm)
                    out = prep.run(matrices.frequency_stage, [
                        x.pop(0), *h_args, *trial, *occupied, *((lines.pop(0), *mine) if carriers else ()), *extra],
                        *tables, nu=float(chi_rule.nu[i]), weight=float(chi_rule.weight[i]), g_s=prep.g_s,
                        **units, **options, **h_kw, **freq_fs_kw)
                    energy[2] += cell.take(i, rows, out) if extra else 0.0
                    if "value" in out:
                        by_q = (algebra.column_sums if carriers else algebra.diagonal)(out["value"], prep.mesh)
                        energy[0] += float(q_weight @ by_q.sum(axis=1))
                    k_bar.append(out["k_bar"])
                    if "pull" in out:
                        add(0, out["pull"])
                    if "trial_pull" in out:
                        _add_trial_pull(out["trial_pull"])
                    if carriers:
                        s.append(out["s"])
                        if "carrier_pull" in out:
                            add(1, out["carrier_pull"])
                    del out
                back(on, rows, k_bar, s)
            for on in blocks(n_z, rows, 4 if carriers else 2):
                both_idx = np.concatenate([n_nu + on, n_nu + n_z + on]) # real parts, then imaginary ones
                x, lines = samples(both_idx, rows)
                k_bar, s = [None] * len(both_idx), [None] * len(both_idx)
                for i, j in enumerate(on):
                    at = [i, len(on) + i]
                    operands = [*(x[r] for r in at), *h_args, occupied[4], *(lines[r] for r in at)]
                    for r in at:
                        x[r], lines[r] = None, None
                    out = prep.run(matrices.near_axis_stage, operands, angle=float(rule.angles[j]),
                                   factor=units["factor"], g_s=prep.g_s, **h_kw)
                    energy[0] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
                    for r, a, b in zip(at, out["k_bar"], out["s"]):
                        k_bar[r], s[r] = a, b
                    _acc_inplace((4 * sets,), (out["static_pull"],))
                    del out
                back(both_idx, rows, k_bar, s)
            extra, tables, options = wings(cell, 0, rows, cell is not None and not cell.logarithm)
            if pairs is not None or extra:
                static = np.pad(chi_rule.static, (0, c.shape[1] - len(chi_rule.static)))[None]
                static_fs_kw = dict(base_fs_kw)
                if stream_sinks and fs_has_val_sink and pairs is not None:
                    static_fs_kw["value_sink"] = _pairs_value_sink
                out = prep.run(matrices.frequency_stage, [
                    *chi.mixed(static, rows), *h_args, *trial, *occupied,
                    *([] if pairs is None else [pairs.get(0, rows)]),
                    *extra], *tables, nu=0.0, weight=0.0, g_s=prep.g_s, **units, **options, **h_kw, **static_fs_kw)
                if pairs is not None and "value" in out:
                    energy[1] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
                energy[2] += cell.take(0, rows, out) if extra else 0.0
                if "pull" in out:
                    add(0, out["pull"])
                if "trial_pull" in out:
                    _add_trial_pull(out["trial_pull"])
                z.add(2.0 * prep.g_s * static, rows, [out["k_bar"]])
                del out

            # Sub-lever 4a: release per-call forward stacks right after frequency loops on the last q-group.
            if is_last and release_on_last:
                _release(*release_on_last)

            need_r0 = bool(np.any(iso_c > 0.0))
            r0 = None
            if need_r0:
                s0 = prep.stored.get(0, rows)
                if share != 0.0:
                    s0_car = prep.stored.get(4, rows)
                    s0 = ops_face.lin((1.0, s0), (share, s0_car), donate_first=True)
                    safe_delete(s0_car)
                h_dag_r0 = h_args[1] if len(h_args) > 1 else None
                r0 = matrices._framed(ops_face, h, s0, h_dag=h_dag_r0)
                safe_delete(s0)
            if len(h_args) > 1:
                safe_delete(h_args[1])
            h_args.clear()
            del h

            if is_last and release_forward:
                _release_forward_stacks(work)

            def _take_pull(r_idx: int):
                acc = sums.pop(r_idx, None)
                if (r_idx, rows.start) in pulls.written:
                    prev = pulls.get(r_idx, rows)
                    if acc is None:
                        return prev
                    merged = ops_face.lin((1.0, prev), (1.0, acc), donate_first=True)
                    safe_delete(acc)
                    return merged
                return acc if acc is not None else pulls.get(r_idx, rows)

            p_occ_in = [_take_pull(r_idx) for r_idx in (0, 1, 2, 3, 4 * sets)]
            p_m1_trial = trial_acc["static"]
            trial_acc["static"] = None
            if p_m1_trial is None:
                p_m1_trial = ops_face.lin((0.0, trial[0]))
            reg_bar = trial_acc["reg"]
            trial_acc["reg"] = None
            if reg_bar is None:
                reg_bar = ops_face.lin((0.0, trial[0]))
            close_ops = [*p_occ_in, p_m1_trial, reg_bar, *trial[:4], *occupied[:4], *t0]
            if carriers:
                p_car_in = [_take_pull(r_idx) for r_idx in (4, 5, 6, 7, 4 * sets + 1)]
                close_ops.extend([*p_car_in, *mine[:4]])
            if need_r0:
                close_ops.append(r0)
            choice_mat = np.stack([kept_c, weight_c, iso_c], axis=1)
            choice_dev = everywhere(choice_mat, prep.mesh)
            closed_out = prep.run(
                matrices.closing_stage, close_ops, choice_dev,
                carriers=carriers, share=float(share), with_r0=need_r0,
            )
            safe_delete(choice_dev, p_m1_trial, reg_bar, *p_occ_in)
            if carriers:
                safe_delete(*p_car_in)
            if r0 is not None:
                safe_delete(r0)
            safe_delete(*trial, *occupied, *t0)
            if carriers:
                safe_delete(*mine)

            w_occ = np.zeros(prep.n_q)
            w_occ[rows.start:rows.stop] = q_weight * kept
            for kappa, m in enumerate(closed_out["occupied"]):
                pulls.put(kappa, rows, m, w_occ * edge**-kappa)
            if carriers:
                w_car = np.zeros(prep.n_q)
                w_car[rows.start:rows.stop] = q_weight
                for kappa, m in enumerate(closed_out["carriers"]):
                    pulls.put(4 + kappa, rows, m, w_car * edge**-kappa)
            r0_bar = closed_out["r0_bar"]
            z.add(one_hot_z, rows, [r0_bar])
            if carriers and share != 0.0:
                w_r0_car = np.zeros(prep.n_q)
                w_r0_car[rows.start:rows.stop] = q_weight * share
                z_line.put(n_line + 1, rows, r0_bar, w_r0_car)
            safe_delete(r0_bar)
        finally:
            if trial_acc["static"] is not None:
                safe_delete(trial_acc["static"])
                trial_acc["static"] = None
            if trial_acc["reg"] is not None:
                safe_delete(trial_acc["reg"])
                trial_acc["reg"] = None

    try:
        z, pulls = Stack(prep, c.shape[1]), Stack(prep, 5 * sets)    # the static values in the last rows
        z_line = Stack(prep, c_line.shape[1] + 1 + N_POWERS) if carriers else None
        groups = list(prep.groups)
        for g_idx, rows in enumerate(groups):
            one_group(rows, is_last=(g_idx == len(groups) - 1))
            for stack in (z, z_line):                               # the devices have room for all frequencies at once now
                if stack is not None:
                    stack.settle()
        if not groups:
            if release_on_last:
                _release(*release_on_last)
            if release_forward:
                _release_forward_stacks(work)
        if not np.isfinite(energy).all():
            raise ValueError(
                "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
                "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
                "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
                "interpolation points, or raise number_bands.")
    except BaseException:
        _release(z, z_line, pulls)
        raise
    prep.receipt["tail_kept_mask"] = kept_all.copy()
    return energy, z, z_line, pulls


# ---------------------------------------------------------------------------
# Backwards through one set of outer states
# ---------------------------------------------------------------------------


def _outer_slope(work: Workspace, terms, z: Stack, pulls: Stack, row: int, outer: Outer, weight,
                 back: Backward, *, capture_y: dict | None = None, release_z: bool = True) -> Slope:
    """The slope from one set of outer states: stored bands inside (``terms``, ``z``) and omitted ones.

    ``weight`` ``(n_k, rows)``: that of every outer state in the closure.  ``outer`` collects what the outer
    states themselves have to follow, ``back`` the internal bands.  Releases ``z`` immediately after
    :meth:`Backward.add` (before :class:`Closure`) when ``release_z=True``.
    """
    from common.host_spill import safe_delete
    from distrib_la import adjoint_face
    from .. import band_tail_moments as btm
    prep, mesh, orbitals = work.prep, work.prep.mesh, outer.orbitals
    work.field.rest()
    with _aside(work.closure):
        back.add(terms, z, outer, capture_y=capture_y)
    if release_z and z is not None:
        z.release()
    work.prep.lap("stored bands", outer.open, back.mixing)
    clos = work.closure
    clos_crystal = getattr(clos, "crystal", None)
    atoms_s1 = getattr(prep, "_atoms_set1", None) if row >= 4 else None
    loc_s1 = getattr(prep, "_local_functions_set1", None) if row >= 4 else None
    loc_s0 = getattr(prep, "_local_functions_set0", None)
    swap_atoms = bool(atoms_s1 is not None and clos_crystal is not None and atoms_s1 is not clos_crystal.atoms)
    swap_local = bool(
        row >= 4
        and loc_s1 is not None
        and not (isinstance(loc_s1, jax.Array) and loc_s1.is_deleted())
        and loc_s1 is not loc_s0
        and loc_s1 is not getattr(prep, "local_functions", None)
        and clos_crystal is not None
        and hasattr(clos, "_by_atom")
    )
    old_crystal, old_local, tmp_local = clos_crystal, getattr(clos, "local", None), None
    with _aside(back):
        try:
            if swap_atoms:
                clos.crystal = replace(clos_crystal, atoms=atoms_s1)
            if swap_local:
                reuse = getattr(prep, "_carrier_reuse", None)
                own_obj = reuse.get("own") if isinstance(reuse, dict) else None
                b_own = getattr(own_obj, "b", None)
                if b_own is None and getattr(clos, "b", None) is not None:
                    b_own = (
                        clos.b.addressable_shards[0].data
                        if len(mesh.local_devices) == 1
                        else jnp.asarray(np.asarray(clos.b)[:int(loc_s1.shape[0])])
                    )
                b_real = b_own.real if jnp.iscomplexobj(b_own) else b_own
                env = btm._envelope_weights(b_real)[:, None, :]
                tmp_local = clos._by_atom(loc_s1 * env)
                clos.local = tmp_local
            opened, slope, local, projector = clos(pulls, row, orbitals, weight)
        finally:
            if swap_atoms:
                clos.crystal = old_crystal
            if swap_local:
                clos.local = old_local
                safe_delete(tmp_local)
    # <m|A(e_n)|n> is linear in e_n, with the same weight its slope mixes two states, else its difference.
    with _temp_rows_ctx(orbitals) as orb_rows:
        r = overlaps(orb_rows, opened, mesh)
        slope_ov = overlaps(orb_rows, slope, mesh)
    outer.mixing = outer.mixing + _energy_diff_program(mesh, "mixing")(
        r, adjoint_face(r, mesh=mesh), slope_ov,
        everywhere(orbitals.energy, mesh), everywhere(weight, mesh))
    outer.open = outer.open + opened
    work.prep.lap("omitted bands", outer.open)
    return Slope(local=local, projector=projector)


def _response_slope(work: Workspace, z: Stack, pulls: Stack, back: Backward, times=()) -> Slope:
    """``dE = sum_l Tr[z_l dchi_l]`` through chi0: the outer states are the occupied ones.  Releases ``z``."""
    prep, stored, n = work.prep, work.stored, len(work.rule.tau)
    try:
        _subtract(z, n, pulls, 0)
        filled = (np.arange(prep.energy.shape[1]) < prep.n_occ) * np.ones(prep.energy.shape)
        terms = [*response_terms(prep.energy, prep.n_occ, 1.0j * work.rule.tau),
                 *power_terms(prep.energy - prep.shift, filled, n),
                 *response_terms(prep.energy, prep.n_occ, times, n + N_POWERS)]
        outer = Outer(stored.occupied, prep.mesh)
        out = _outer_slope(work, terms, z, pulls, 0, outer, stored.occupied.pad(filled) / len(filled), back)
    finally:
        z.release()
    out.pairs.append((stored.occupied, back.rotation(stored.occupied, outer.mixing)))
    out.rhs = outer.open
    return out


def _subtract(z: Stack, first: int, pulls: Stack, row: int) -> None:
    """The stored bands are taken out of the closure moments: minus their matrices, in the powers' channels."""
    for rows in z.prep.groups:
        for kappa in range(N_POWERS):
            z.put(first + kappa, rows, z.get(first + kappa, rows) - pulls.get(row + kappa, rows))


def _internal_bands(work: Workspace, back: Backward, slope: Slope) -> None:
    """The stored bands as internal states: mixing among themselves, and with all bands above."""
    from common.host_spill import safe_delete
    from lxkit import memory
    from .bands import _maybe_mirror_rows
    mesh = work.prep.mesh
    bands, energy = work.stored.bands, work.stored.bands.energy
    slope.pairs.append((bands, back.rotation(bands, back.mixing)))
    # The empty bands mix with the omitted ones too.  Those close to the border count little and make the solve slow.
    place = bands.band_indices
    live = bands.live
    e_border = (float(energy[:, live].max(axis=1).min()) if np.any(live) else float(energy.max(axis=1).min())) - _BELOW_BORDER
    low = live & (place >= work.prep.n_occ) & (energy < e_border)
    if not np.any(low):
        slope.rhs = slope.rhs + back.outside(back.final)
        slope.pairs.append((bands, zeros(_rows_shape(bands), ROWS, mesh)))
        work.prep.receipt.setdefault("steps_border", []).append(0)
        work.prep.receipt.setdefault("border_residuals", []).append(0.0)
        return
    eff = _eff_target(work.prep)
    room = memory.room_or_none(bucketed=True)
    room = eff if room is None else (min(float(room), eff) if eff > 0.0 else float(room))
    field, real = work.field, bool(bands.real_gamma and work.stored.occupied.real_gamma and work.field._real_gamma)
    as_rows = field.real if real else (lambda x: x)
    basis_ctx = _temp_split_ctx(bands) if real else _temp_rows_ctx(bands)
    cg_stats: dict = {}
    with basis_ctx as basis:
        mir_bands = _maybe_mirror_rows(basis, mesh, room)
        outside = partial(project_out_rows, basis=basis, mesh=mesh, mirrored_basis=mir_bands)
        try:
            slope.rhs = slope.rhs + field.as_complex(outside(as_rows(back.final)))
            ranks = int(mesh.size)
            b_sh = _rows_shape(bands)
            n_k, nb_pad, n_g = len(energy), int(b_sh[1]), int(b_sh[2])
            l_tot = nb_pad // ranks
            active_j = np.any(low.reshape(n_k, ranks, l_tot), axis=(0, 1))
            nz = np.flatnonzero(active_j)
            j_lo, j_hi = int(nz[0]), int(nz[-1]) + 1
            k_act = j_hi - j_lo
            rows, own, on = as_rows(back.open), bands, low
            sliced = 0 < k_act <= 0.80 * l_tot and n_k * (l_tot - k_act) * n_g >= _ACTIVE_CG_MIN_SAVED_ELEMS
            if sliced:                                                  # the bands of every rank that have something to do
                j_lo_dev = everywhere(np.int32(j_lo), mesh)
                rows = _slice_rows_local_program(mesh, k_act)(rows, j_lo_dev)
                on, e_act = (a.reshape(n_k, ranks, l_tot)[:, :, j_lo:j_hi].reshape(n_k, ranks * k_act) for a in (low, energy))
                own = (
                    bands.replace(rows=rows, points=None, energy=e_act, split=None, order=None)
                    if hasattr(bands, "replace")
                    else replace(bands, rows=rows, points=None, energy=e_act, split=None, order=None)
                )
            chi, steps = _call_cg(
                lambda x: outside(field.shifted(x, own)), -1.0 * outside(rows * everywhere((on * 1.0)[..., None], mesh)),
                lambda r: outside(r * field.short_waves), mesh, what="mixing of the empty bands with the omitted ones",
                stats=cg_stats)
            if sliced:
                chi = _embed_rows_local_program(mesh, l_tot)(chi, j_lo_dev)
            chi = field.as_complex(chi)
        finally:
            if mir_bands is not None:
                safe_delete(mir_bands)
    slope.pairs.append((bands, chi))
    work.prep.receipt.setdefault("steps_border", []).append(steps)
    work.prep.receipt.setdefault("border_residuals", []).append(float(cg_stats.get("final_rel_residual", 0.0)))


# ---------------------------------------------------------------------------
# RPA
# ---------------------------------------------------------------------------

def _finish_rpa(work: Workspace, energy, z: Stack, pulls: Stack, cell: Cell | None) -> tuple:
    """Backward pass for RPA correlation from screening outputs; releases ``z`` and ``pulls``."""
    e_c, _, around = energy
    try:
        work.prep.lap("determinants")
        back = Backward(work.stored)
        slope = _response_slope(work, z, pulls, back)
        z = None
        if cell is not None:
            cell.follow(back, slope)
            work.prep.receipt.update(cell_energy_ev=around * RYD_TO_EV, cell_tensor=cell.tensor)
            work.prep.lap("cell around Gamma", back.mixing)
        _internal_bands(work, back, slope)
        back.open = None
        work.prep.lap("border mixing", slope.rhs, slope.pairs[-1][1])
    finally:
        _release(z, pulls)
    return e_c + around, slope


def rpa_correlation(work: Workspace, *, release_forward: bool = False) -> tuple:
    """``E_c`` (Ry per cell) and its slope.

    With ``head_correction = full`` it has the cell around Gamma, and with it the finite part of ``E_x`` there.
    When ``release_forward=True``, releases ``work.chi`` (chi_tau) and ``prep.stored`` immediately after
    screening (before ``Closure``), preserving ``prep.stored`` when handoff is active.
    """
    z = pulls = None
    with timing.section("forces.rpa", announce=True, label="Forces: RPA correlation"):
        try:
            cell = Cell(work, work.rule.nu, work.rule.weight) if head_wanted(work.prep.config) else None
            with _fields_aside(work.prep), _aside(work.closure), _aside(work.stored):
                energy, z, _, pulls = _screen(
                    work, work.chi, work.rule.c, cell=cell, release_forward=release_forward)
            out = _finish_rpa(work, energy, z, pulls, cell)
            z = pulls = None
            return out
        finally:
            _release(z, pulls)


def exchange_minus_xc(work: Workspace) -> tuple:
    """``E_x`` (Ry per cell, without the constant of ``q + G = 0``) and the slope of ``E_x - E_xc``.

    Both legs of ``E_x`` are the same orbitals, so one of them counts twice.
    """
    from common.host_spill import safe_delete
    from lxkit import memory
    from .bands import _maybe_mirror_rows
    prep, field, stored = work.prep, work.field, work.stored
    occupied = stored.occupied
    outer = Outer(occupied, prep.mesh)
    term = exchange_term(prep.energy, prep.n_occ, np.ones(prep.energy.shape), 0)
    half = stored.frame * everywhere(-np.asarray(prep.q_weight, dtype=float)[:, None, None], prep.mesh)
    own_cache = False
    mir_occ = None
    res_ctx = stored.resident_fields_scope() if hasattr(stored, "resident_fields_scope") else nullcontext()
    with res_ctx:
        try:
            if hasattr(stored, "acquire_mirrored_fields") and getattr(stored, "_mirrored_fields", None) is None:
                own_cache = True
                stored.acquire_mirrored_fields()
            if (
                not jnp.iscomplexobj(half)
                and getattr(stored, "opposite", None) is not None
            ):
                eff = _eff_target(prep)
                room = memory.room_or_none(bucketed=True)
                room = eff if room is None else (min(float(room), eff) if eff > 0.0 else float(room))
                with _temp_split_ctx(occupied) as occ_sp:
                    if occ_sp is not None:
                        mir_occ = _maybe_mirror_rows(occ_sp, prep.mesh, room)
            mir_b = mir_occ if occupied is stored.bands else None
            y = stored.act(
                [half], outer, [term.f], [term.g], ((0, 0, 0, 1.0),),
                trs_spinor_ok=True,
                mirrored_bands=mir_b,
                mirrored_outer=mir_occ,
                need_t=False,
            )[1][0]
        finally:
            if mir_occ is not None:
                safe_delete(mir_occ)
            if own_cache and hasattr(stored, "release_mirrored_fields"):
                stored.release_mirrored_fields()
    v_xc, per_k = field.v_xc(), prep.g_s / len(prep.energy)
    density = field.ground[0].reshape(-1) * field.volume_element
    live_np = (occupied.live * 1.0)[None, :, None]
    live = everywhere(live_np, prep.mesh)
    per_k_live = everywhere(per_k * live_np, prep.mesh)
    with _temp_rows_ctx(occupied) as occ_rows:
        energy = 0.5 * per_k * float(dots(prep.mesh, (occ_rows, y * live))[0])
    prep.lap("exact exchange")
    prep.receipt["start_ev"] = float(np.sum(density * field.missing)) * RYD_TO_EV
    return energy, Slope(rhs=per_k_live * (y - field.on(field.replaced(), occupied)),
                         core=0.0 if getattr(field, "nlcc", False) else -v_xc * field.volume_element, start=density)


# ---------------------------------------------------------------------------
# Carriers
# ---------------------------------------------------------------------------

def _following(work: Workspace, outer: Outer, back: Backward) -> jax.Array:
    """``chi_n`` with ``sum_n 2 Re <dn|open_n> = sum_n 2 Re <n|dH|chi_n>`` for all states but the carriers' own.

    ``|dn> = sum_m |m><m|dH|n> / (e_n - e_m)``: the stored bands one by one, those above from one linear solve.
    """
    from common.host_spill import safe_delete
    from lxkit import memory
    from .bands import _maybe_mirror_rows
    stored, mesh, own = work.stored, work.prep.mesh, outer.orbitals
    bands, live = stored.bands, own.live * 1.0
    place = bands.band_indices
    others = bands.live & ~((place >= own.first) & (place < own.first + own.count))
    eff = _eff_target(work.prep)
    room = memory.room_or_none(bucketed=True)
    room = eff if room is None else (min(float(room), eff) if eff > 0.0 else float(room))
    cg_stats: dict = {}
    mir_bands = None
    try:
        with ExitStack() as stack:
            b_rows = stack.enter_context(_temp_rows_ctx(bands))
            a = overlaps(b_rows, outer.open, mesh)
            a = _energy_diff_program(mesh, "denominator")(a, *(everywhere(x, mesh) for x in (bands.energy, own.energy, others)))
            chi = combine(collectives.transpose_xy(a, mesh), b_rows, mesh)
            mir_bands = _maybe_mirror_rows(b_rows, mesh, room)
            if mir_bands is not None:
                stack.close()
                b_rows = None
            outside = partial(
                project_out_rows,
                basis=None if mir_bands is not None else b_rows,
                mesh=mesh,
                mirrored_basis=mir_bands,
            )
            above, steps = _call_cg(
                lambda x: outside(work.field.shifted(x, own)),
                -1.0 * outside(outer.open),
                lambda r: outside(r * work.field.short_waves), mesh,
                what="mixing of the carriers with bands above the stored ones", stats=cg_stats)
    finally:
        if mir_bands is not None:
            safe_delete(mir_bands)
    work.prep.receipt.setdefault("steps_above", []).append(steps)
    work.prep.receipt.setdefault("above_residual", []).append(float(cg_stats.get("final_rel_residual", 0.0)))
    return (chi + above) * everywhere(np.asarray(live)[None, :, None], mesh)


def _follow_kernel(work: Workspace, kernel: Kernel, outer: Outer, own) -> None:
    """What exchange and attraction leave on the orbitals of electron and hole.

    ``Q_n``, their slope in band ``n``, mixes ``m`` into ``n`` with ``(<m|Q_n> - <n|Q_m>^*) / (e_n - e_m)``.  Among the
    electrons, or the holes, that is ``P[m, n]`` times the ratio of their distances in GW and DFT, as ``X`` solves
    the BSE; for equal energies the ratio counts as one.
    """
    from distrib_la import adjoint_face
    mesh, orbitals, basis = work.prep.mesh, outer.orbitals, work.prep.meta.mu_basis
    opened = kernel.opened(orbitals, work.stored.spheres, basis, mesh)
    expected = kernel.on_rows(orbitals, kernel.virial, 1)
    with _temp_rows_ctx(orbitals) as orb_rows:
        r = overlaps(orb_rows, opened, mesh)
        got_virial = (
            kernel.virial_from_overlaps(orbitals, r, mesh)
            if getattr(kernel, "gauge_m", None) is not None
            else row_products(orb_rows, opened, mesh)
        )
    error = np.abs(got_virial - expected).max() / max(float(np.abs(expected).max()), 1.0e-30)
    if not error < _SAME_ORBITALS:
        raise ValueError(
            f"GATE exciton_gradient_orbitals: got: slopes in {kernel.path} that fit the orbitals of this run to "
            f"{error:.0e}; want: {_SAME_ORBITALS:.0e}; why: they belong to single orbitals, phases included; fix: a "
            "BSE run on the restart file of this GW run, with the same WFN and centroids.")
    every_pair = np.tile(np.arange(1.0, r.shape[2] + 1.0), (len(own), 1))
    outer.mixing = outer.mixing + _energy_diff_program(mesh, "mixing")(
        r, adjoint_face(r, mesh=mesh), kernel.rest(orbitals, own, mesh),
        everywhere(orbitals.energy, mesh), everywhere(every_pair, mesh))
    outer.open = outer.open + opened


def _prepare_carriers(work: Workspace, broadening: float, kernel: Kernel | None):
    """Build carrier rule, forward band-sum stacks, and optional kernel/cell operands."""
    prep, chi_rule = work.prep, work.rule
    n_k, energy, n_occ, gap = len(prep.energy), prep.energy, prep.n_occ, prep.gap
    (p, depth), held = _weights(prep), prep.carriers != 0.0
    rule = quadrature.shared(lambda: quadrature.carrier_rule(
        chi_rule, depth=depth, lowest=gap, eta=broadening,
        edge=prep.levels.edge_ry - gap - depth[0], far=(float(energy.max()) - gap, float(-energy.min()))))
    waves, n_chi, n_line = rule.response_times, work.chi.n, rule.c.shape[1]
    c = np.block([[chi_rule.c, np.zeros((len(chi_rule.nu), rule.response_c.shape[1]))],
                  [np.zeros((len(rule.response_c), n_chi)), rule.response_c]])
    chi, near, line, pairs = work.chi, None, None, None
    try:
        if len(waves):
            near = prep.band_sums(list(response_terms(energy, n_occ, waves)), c.shape[1] - n_chi)
            chi = Joined(work.chi, near)
        states = getattr(prep, "states", None)
        p_line, e_line = (p, None) if states is None else (n_k * states.weight, (states.energy, states.read_at(gap)))
        terms = list(carrier_terms(energy, n_occ, p_line, gap, rule, e_line))
        line = prep.band_sums(terms, n_line) if states is None else prep.band_sums(terms, n_line, states)
        prep.lap("sums of the carriers")
        pairs = None if kernel is None else kernel.line(prep)
        cell = None
        if kernel is None and head_wanted(prep.config):            # an exciton is neutral: nothing is left
            n_e = float(p[:, n_occ:].sum()) / n_k
            n_h = -float(p[:, :n_occ].sum()) / n_k
            if abs(n_e) > 1.0e-14 or abs(n_h) > 1.0e-14:
                cell = Cell(work, [0.0], [1.0], charge=(n_e, n_h))
    except BaseException:
        _release(near, line, pairs)
        raise
    return rule, waves, c, chi, near, terms, line, pairs, cell, p, depth, held


def _check_kernel_screening(direct: float, kernel: Kernel | None) -> None:
    if kernel is not None and not abs(direct - kernel.direct) < max(
            _SAME_SCREENING[0] * abs(kernel.direct), _SAME_SCREENING[1] / RYD_TO_EV):
        raise ValueError(
            f"GATE exciton_gradient_screening: got: an attraction of {direct * RYD_TO_EV:.5f} eV with the W(0) of "
            f"this run and {kernel.direct * RYD_TO_EV:.5f} eV in {kernel.path}; want: the same within "
            f"{_SAME_SCREENING[0]:.0%} or {_SAME_SCREENING[1]} eV; why: the force is that of one W; fix: a BSE run "
            "on the restart file of this GW run, or more interpolation points.")


def _finish_carriers(work: Workspace, energy_parts, z_chi: Stack, z: Stack, pulls: Stack, *,
                     rule, waves, terms, p, depth, held, kernel: Kernel | None, cell: Cell | None) -> tuple:
    """Backward pass for carriers/excitons from screening outputs; releases ``z_chi``, ``z``, ``pulls``."""
    from common.host_spill import safe_delete
    from . import bands as _bands_mod
    prep, stored, field, states = work.prep, work.stored, work.field, getattr(work.prep, "states", None)
    shift = getattr(prep, "shift", 0.0)
    n_k, energy, n_occ, n_line = len(prep.energy), prep.energy, prep.n_occ, rule.c.shape[1]
    p_line = p if states is None else n_k * states.weight
    correlation, direct, around = energy_parts
    win = win_ret = None
    try:
        _check_kernel_screening(direct, kernel)
        # Backwards: W follows chi0 ...
        back = Backward(stored)
        slope = _response_slope(work, z_chi, pulls, back, waves)
        z_chi = None
        # ... and the Green's function its own bands, with the carriers outside.
        ops = algebra.face_ops(prep.mesh)
        for rows in prep.groups:
            z.put(n_line, rows, ops.lin((0.0, prep.frame.get(0, rows)), one=-1.0), prep.q_weight)
        _subtract(z, n_line + 1, pulls, 4)
        on = np.flatnonzero(held.any(axis=0))
        first, stop = int(on[0]), int(on[-1]) + 1
        if kernel is not None:
            first, stop = min(first, kernel.first), max(stop, kernel.stop)
        if states is None:
            gauge = getattr(stored, "gauge", None)
            compat_fn = getattr(_bands_mod, "_real_gamma_gauge_compatible", None)
            if gauge is not None and compat_fn is not None and not compat_fn(
                energy, int(energy.shape[1]), n_occ, carriers=prep.carriers, kernel=kernel,
            ):
                gauge = None
            if gauge is not None:
                first, stop = gauge.expand_window(first, stop)
                if kernel is not None and getattr(kernel, "gauge_m", None) is None:
                    kernel = kernel.rotated(gauge)
            if (
                gauge is None
                and getattr(stored, "gauge", None) is not None
                and _accepts_kwarg(stored.load, "use_gauge")
            ):
                orbitals = stored.load(first, stop, use_gauge=False)
            else:
                orbitals = stored.load(first, stop)
        else:
            win, states, phase = states.window(stored)
            orbitals = rotated(stored, win, states.mix, states.energy)
        outer, own = Outer(orbitals, prep.mesh), orbitals.pad(p_line) / n_k
        v_xc = field.v_xc()
        outer.add(-1.0 * field.on(field.replaced(), orbitals), own, 0.0 * own)
        captured_y = {n_line: None}
        terms = [*terms, exchange_term(energy, n_occ, p_line, n_line)]
        if states is None:
            mine = _outer_slope(work, [*terms, *power_terms(prep.energy - shift, p, n_line + 1)], z, pulls, 4, outer, own, back,
                                capture_y=captured_y)
        else:
            mine, chi_states, of_window = follow(
                work, kernel, states, win, phase, outer, terms, z, pulls, 4, n_line + 1, back,
                _SAME_ORBITALS, captured_y)
            # Free window points (and duplicate split only when complex rows are resident); keep backing for MeanField.force().
            if getattr(win, "has_resident_rows", True):
                safe_delete(getattr(win, "points", None), _raw_split(win))
                win_ret = (
                    win.replace(points=None, split=None)
                    if hasattr(win, "replace")
                    else (replace(win, points=None, split=None) if is_dataclass(win) else win)
                )
            else:
                safe_delete(getattr(win, "points", None))
                win_ret = (
                    win.replace(points=None)
                    if hasattr(win, "replace")
                    else (replace(win, points=None) if is_dataclass(win) else win)
                )
            of_window = (win_ret, of_window[1])
            win = None
        exchange = float((own * captured_y[n_line]).sum())
        _release(z, pulls)
        z = pulls = None
        if kernel is not None and states is None:
            _follow_kernel(work, kernel, outer, own)
        if cell is not None:
            cell.follow(back, slope)
            prep.receipt["cell_tensor"] = cell.tensor
        _internal_bands(work, back, slope)
        back.open = None                                            # as large as all stored bands, and done
        work.prep.lap("border mixing", slope.rhs, slope.pairs[-1][1])
        with _temp_rows_ctx(orbitals) as orb_rows:
            half = orb_rows * everywhere(np.asarray(0.5 * own)[..., None], prep.mesh)
        density = field.density(orbitals, half)
        # e_n itself follows H; so do the states, among themselves and with all others.
        chi_n = half + (back.rotation(orbitals, outer.mixing) + _following(work, outer, back)
                        if states is None else chi_states)
        slope.pairs += [(orbitals, chi_n)] + ([] if states is None else [of_window])
        slope.local, slope.projector = slope.local + mine.local, slope.projector + mine.projector
        slope.xc, slope.start = slope.xc - density, density
        prep.lap("carriers follow", chi_n)
    except BaseException:
        if win is not None:
            safe_delete(_raw_rows(win), getattr(win, "points", None), _raw_split(win))
        if win_ret is not None:
            safe_delete(_raw_rows(win_ret), _raw_split(win_ret))
        raise
    finally:
        _release(z_chi, z, pulls)
    prep.receipt.update(
        carrier_depth_ev=[round(d * RYD_TO_EV, 3) for d in depth], carrier_rule_error=rule.error,
        n_line=n_line, n_near=len(rule.points))
    parts = {"e_DFT": float((own * orbitals.energy).sum()), "-V_xc": -float(density @ v_xc),
             "Sigma_x": exchange, "Sigma_c": correlation}
    if field.other is not None:
        parts["ions - start"] = float(density @ field.missing)
    if np.any(shift):
        parts["levels - start"] = -float((p * shift).sum()) / n_k
    # The slope is that of <H> with the potential of this program.  Where there is little charge the levels of the WFN can be
    # others: QE cuts the core charge at its density cutoff, and the ripples lower a level in an empty cage by 0.27 eV.
    if hasattr(field, "hamiltonian") and getattr(prep, "levels", None) is not None:
        with _temp_rows_ctx(orbitals) as orb_rows:
            own_h = row_products(orb_rows, field.hamiltonian(orb_rows), prep.mesh) - prep.levels.top_ry
        parts["H - levels"] = float((own * own_h).sum()) - parts["e_DFT"] - parts.get("levels - start", 0.0)
    if kernel is not None:
        parts |= {"exchange": kernel.exchange, "attraction": direct}
    if cell is not None:
        parts["head"] = around
    return parts, slope


def carrier_energy(work: Workspace, *, broadening: float, kernel: Kernel | None = None,
                   release_forward: bool = False) -> tuple:
    """``(parts of J in Ry, slope)`` for the weights the preparation was made with.

    ``broadening`` (Ry), that of the full-frequency Sigma_c, enters if a carrier can emit an excitation.  With
    ``kernel`` the weights are those of excitons, and their exchange and attraction are part of ``J``.  When
    ``release_forward=True``, releases ``work.chi`` (chi_tau) and ``prep.stored`` immediately after screening.
    """
    prep = work.prep
    z_chi = z = pulls = None
    with timing.section("forces.carriers", announce=True, label="Forces: carriers"):
        rule, waves, c, chi, near, terms, line, pairs, cell, p, depth, held = _prepare_carriers(
            work, broadening, kernel)
        try:
            try:
                with _fields_aside(prep), _aside(work.closure), _aside(work.stored):
                    energy_parts, z_chi, z, pulls = _screen(
                        work, chi, c, line, rule.c, rule, pairs, cell,
                        release_on_last=(near, line, pairs), release_forward=release_forward)
                prep.lap("screening of the carriers")
            finally:
                _release(near, line, pairs)
            out = _finish_carriers(
                work, energy_parts, z_chi, z, pulls,
                rule=rule, waves=waves, terms=terms, p=p, depth=depth, held=held, kernel=kernel, cell=cell)
            z_chi = z = pulls = None
            return out
        finally:
            _release(z_chi, z, pulls)


def _eval_field_force(field, slope: Slope, *, symmetrize: bool, return_parts: bool):
    """Evaluate ``field.force`` supporting optional ``return_parts=True`` and stub fields."""
    if return_parts:
        try:
            res = field.force(slope, symmetrize=symmetrize, return_parts=True)
        except TypeError:
            return field.force(slope, symmetrize=symmetrize), {}
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
            return res
        return res, {}
    return field.force(slope, symmetrize=symmetrize)


def rpa_forces(work: Workspace, *, symmetrize: bool = True, return_parts: bool = False,
               release_forward: bool = False) -> tuple:
    """Evaluate RPA ground-state gradients ``(e_c, e_x, grad_total, grad_corr, grad_ex[, parts])``."""
    e_c, rpa_slope = rpa_correlation(work, release_forward=release_forward)
    with _fields_aside(work.prep), _aside(work.closure):
        corr_res = _eval_field_force(work.field, rpa_slope, symmetrize=symmetrize, return_parts=return_parts)
    del rpa_slope
    e_x, ex_slope = exchange_minus_xc(work)
    with _fields_aside(work.prep), _aside(work.closure):
        ex_res = _eval_field_force(work.field, ex_slope, symmetrize=symmetrize, return_parts=return_parts)
    del ex_slope
    if return_parts:
        g_corr, p_corr = corr_res
        g_ex, p_ex = ex_res
        parts = {k: p_corr[k] + p_ex[k] for k in p_corr if k in p_ex}
        return e_c, e_x, g_corr + g_ex, g_corr, g_ex, parts
    return e_c, e_x, corr_res + ex_res, corr_res, ex_res


def carrier_forces(work: Workspace, *, broadening: float, kernel: Kernel | None = None,
                   symmetrize: bool = False, return_parts: bool = False,
                   release_forward: bool = False) -> tuple:
    """Evaluate carrier/exciton energy parts and gradient ``(energy_parts, grad[, force_parts])``."""
    en_parts, car_slope = carrier_energy(
        work, broadening=broadening, kernel=kernel, release_forward=release_forward)
    with _fields_aside(work.prep), _aside(work.closure):
        res = _eval_field_force(work.field, car_slope, symmetrize=symmetrize, return_parts=return_parts)
    if return_parts:
        return en_parts, res[0], res[1]
    return en_parts, res
