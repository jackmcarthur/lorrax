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

from dataclasses import dataclass, replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from common import collectives, timing
from common.log import get_logger
from common.units import RYD_TO_EV

from .. import band_tail_algebra as algebra
from . import matrices, quadrature
from .bands import (
    Backward, Outer, StoredBands, carrier_terms, exchange_term, power_terms, response_terms)
from .closure import Closure
from .head import Cell
from .kernel import Kernel
from .meanfield import MeanField, Slope, conjugate_gradients, dots, head_wanted
from .planewaves import FACE, REP, _compiled, combine, everywhere, overlaps, row_products
from .preparation import Joined, Preparation, Stack
from .quadrature import N_POWERS

log = get_logger(__name__)
#: Largest differences between the run that wrote the slopes of the kernel and this one: of <n|slope_n>, relative to
#: the largest, and of the attraction, relative or in eV.  Without q + G = 0 the attraction may be close to zero.
_SAME_ORBITALS, _SAME_SCREENING = 1.0e-4, (0.05, 0.02)
#: Empty bands closer (Ry) than this to the first omitted one do not mix with the omitted ones.
_BELOW_BORDER = 1.0


def _weights(prep: Preparation) -> tuple:
    """``N_k p`` of the stored bands, as chi0 counts the occupied ones, and how deep (Ry) electrons and holes lie."""
    p, n = np.zeros(prep.energy.shape), min(prep.energy.shape[1], prep.carriers.shape[1])
    p[:, :n] = prep.carriers[:, :n]
    return p, tuple(float(max(np.max(np.where(p != 0.0, d, 0.0)), 0.0)) for d in (prep.energy - prep.gap, -prep.energy))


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
    def of(cls, prep: Preparation, n_nu: int = 0) -> "Workspace":
        max_depth = max(_weights(prep)[1]) if prep.carriers is not None else 0.0
        deep = prep.carriers is not None and max_depth > quadrature.REACH * prep.gap
        freq_tol = (
            quadrature.frequency_tolerance(
                prep.gap, has_carriers=prep.carriers is not None, max_depth=max_depth,
            )
            if n_nu <= 0
            else None
        )
        rule = quadrature.shared(lambda: quadrature.response_rule(
            prep.gap, float(np.ptp(prep.energy)), n_nu, deep=deep, freq_tol=freq_tol))
        if rule.frequency_error > 1.0e-2:
            log.warning(
                f"forces: {len(rule.nu)} frequencies integrate a pair of transitions at the gap of "
                f"{prep.gap * RYD_TO_EV:.3f} eV with an error of {rule.frequency_error:.0e}; raise "
                "force_frequencies.")
        with timing.section("forces.stored", announce=True, label="Forces: orbitals and stored bands"):
            stored = StoredBands(prep)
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
        """Release the chi0 stack and transient stored-band caches owned by this workspace."""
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

def _screen(work: Workspace, chi: Stack, c, line: Stack | None = None, c_line=None, rule=None,
            pairs: Stack | None = None, cell: Cell | None = None) -> tuple:
    """``(energy, z, z_line, pulls)`` of the RPA energy, or with ``line`` of the carriers.

    ``chi`` and ``line``: sums over the stored bands, by channel.  A sample ``s`` is ``X_s = sum_l c[s, l] chi_l`` in
    ``K = 2 g_s X + tail``, and ``L_s`` from ``c_line`` alike.  Backwards ``dE = sum_l Tr[z_l dchi_l]``, ``z_line`` for
    ``line``, and ``sum_kappa Tr[pulls dM_kappa]`` for the closure moments of the occupied states and, in rows
    4 .. 7, of the carriers.  All with the weights of q.  A few samples at a time are on the devices.  ``pairs``: the
    distribution of electron and hole, which attract through ``W(0)``; ``cell``: the cell around Gamma.  ``energy`` has
    three parts, theirs the second and the third.
    """
    prep, chi_rule = work.prep, work.rule
    n_nu, points = len(chi_rule.nu), () if rule is None else rule.points
    n_z, carriers = len(points), line is not None
    sets = 2 if carriers else 1
    edge = prep.levels.edge_ry
    units = dict(edge=edge, factor=2.0 * prep.g_s / edge)
    z = pulls = z_line = None
    sums, energy, held = {}, np.zeros(3), 2 if carriers else 1       # k_bar and s take the place of X and L

    def samples(on, rows):
        return chi.mixed(c[on], rows), line.mixed(c_line[on], rows) if carriers else None

    def back(on, rows, k_bar, s):
        z.add(2.0 * prep.g_s * c[on], rows, k_bar)
        k_bar.clear()                                               # before the samples of the next block come
        if carriers:
            z_line.add(c_line[on], rows, s)
            s.clear()

    def add(i, parts):
        for r, x in zip((*range(4 * i, 4 * i + 4), 4 * sets + i), parts):
            sums[r] = sums[r] + x if r in sums else x

    def blocks(n, rows, held):
        for on in prep.blocks(n, rows, held):
            while sums and len(on) == 1:                            # the room is short: they wait on the host
                r, x = sums.popitem()
                pulls.put(r, rows, pulls.get(r, rows) + x)
                del x
            yield on

    def wings(i, rows, here):
        return cell.operands(i, rows) if here and cell.row in rows else ([], (), {})

    def one_group(rows):                                            # its matrices go before the next one starts
        q_weight = prep.q_weight[rows.start:rows.stop]
        whole = algebra.group_width(prep.n_q, prep.n_mu, prep.mesh) > 1
        h = prep.frame.get(0, rows)
        h_args = [h] if whole else [h, algebra.face_ops(prep.mesh).adj(h)]
        h_kw = {"with_h_dag": not whole}

        def moments(i):
            return [stack.get(4 * i + k, rows) for stack in (prep.closure, prep.stored) for k in range(4)]
        tail = prep.run(matrices.tail_stage, [*moments(0), *h_args], **units, **h_kw)
        trial, t0, occupied = tail["trial"], tail["t"], tail["occupied"]
        mine = prep.run(matrices.carrier_stage, [*moments(1), *h_args, *t0], edge=edge, **h_kw) if carriers else ()
        # LorraX leaves the tail out where it is lost in the error of the subtraction.
        kept = (np.abs(algebra.diagonal(occupied[1], prep.mesh)).max(axis=1) > 0.0) * 1.0
        for on in blocks(n_nu, rows, held):
            x, lines = samples(on, rows)
            k_bar, s = [], []
            for i in on:
                extra, tables, options = wings(i, rows, cell is not None and cell.logarithm)
                out = prep.run(matrices.frequency_stage, [
                    x.pop(0), *h_args, *trial, *occupied, *((lines.pop(0), *mine) if carriers else ()), *extra],
                    *tables, nu=float(chi_rule.nu[i]), weight=float(chi_rule.weight[i]), g_s=prep.g_s,
                    **units, **options, **h_kw)
                energy[2] += cell.take(i, rows, out) if extra else 0.0
                by_q = (algebra.column_sums if carriers else algebra.diagonal)(out["value"], prep.mesh)
                energy[0] += float(q_weight @ by_q.sum(axis=1))
                k_bar.append(out["k_bar"])
                add(0, out["pull"])
                if carriers:
                    s.append(out["s"])
                    add(1, out["carrier_pull"])
                del out
            back(on, rows, k_bar, s)
        for on in blocks(n_z, rows, 2 * held):
            both = np.concatenate([n_nu + on, n_nu + n_z + on])     # real parts, then imaginary ones
            x, lines = samples(both, rows)
            k_bar, s = [None] * len(both), [None] * len(both)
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
                sums[4 * sets] = sums.get(4 * sets, 0.0) + out["static_pull"]
                del out
            back(both, rows, k_bar, s)
        extra, tables, options = wings(0, rows, cell is not None and not cell.logarithm)
        if pairs is not None or extra:
            static = np.pad(chi_rule.static, (0, c.shape[1] - len(chi_rule.static)))[None]
            out = prep.run(matrices.frequency_stage, [
                *chi.mixed(static, rows), *h_args, *trial, *occupied, *([] if pairs is None else [pairs.get(0, rows)]),
                *extra], *tables, nu=0.0, weight=0.0, g_s=prep.g_s, **units, **options, **h_kw)
            if pairs is not None:
                energy[1] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
            energy[2] += cell.take(0, rows, out) if extra else 0.0
            add(0, out["pull"])
            z.add(2.0 * prep.g_s * static, rows, [out["k_bar"]])
            del out
        h_args.clear()
        del h
        for i, use in enumerate((kept, 1.0)[:sets]):
            weight = np.zeros(prep.n_q)
            weight[rows.start:rows.stop] = q_weight * use
            part = [pulls.get(r, rows) + sums.pop(r, 0.0) for r in (*range(4 * i, 4 * i + 4), 4 * sets + i)]
            closed = prep.run(matrices.closing_stage, [*part, *t0])
            for kappa, m in enumerate(closed):
                pulls.put(4 * i + kappa, rows, m, weight * edge**-kappa)
    try:
        z, pulls = Stack(prep, c.shape[1]), Stack(prep, 5 * sets)    # the static values in the last rows
        z_line = Stack(prep, c_line.shape[1] + 1 + N_POWERS) if carriers else None
        for rows in prep.groups:
            one_group(rows)
        if not np.isfinite(energy).all():
            raise ValueError(
                "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
                "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
                "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
                "interpolation points, or raise number_bands.")
    except BaseException:
        _release(z, z_line, pulls)
        raise
    return energy, z, z_line, pulls


def _release(*stacks) -> None:
    """Release any live ``Stack`` objects (safe with ``None``)."""
    for stack in stacks:
        if stack is not None:
            stack.release()


def _screen_both(work: Workspace, chi: Stack, c, line: Stack, c_line, rule,
                 pairs: Stack | None = None, cell_rpa: Cell | None = None,
                 cell_car: Cell | None = None) -> tuple:
    """Shared screening for RPA correlation and carriers together: computes tail, K, low, and S once.

    Returns ``((energy_rpa, z_rpa, pulls_rpa), (energy_car, z_chi_car, z_line, pulls_car))``, keeping
    RPA and carrier stacks completely separate while reusing ``carrier_pull`` (scaled by ``g_s``) for
    RPA's occupied-state tail pull and adding Gamma-cell head cotangents strictly to RPA.
    """
    prep, chi_rule = work.prep, work.rule
    n_nu, points = len(chi_rule.nu), () if rule is None else rule.points
    n_z, edge = len(points), prep.levels.edge_ry
    units = dict(edge=edge, factor=2.0 * prep.g_s / edge)
    z_rpa = pulls_rpa = z_chi_car = z_line = pulls_car = None
    sums_car, sums_head = {}, {}
    energy_rpa, energy_car = np.zeros(3), np.zeros(3)
    ops_face = algebra.face_ops(prep.mesh)
    stats_prog = algebra.trial_stats_program(prep.mesh)

    def samples(on, rows):
        return chi.mixed(c[on], rows), line.mixed(c_line[on], rows)

    def add_car(i, parts):
        for r, x in zip((*range(4 * i, 4 * i + 4), 8 + i), parts):
            sums_car[r] = sums_car[r] + x if r in sums_car else x

    def add_head(parts):
        for r, x in enumerate(parts):
            sums_head[r] = sums_head[r] + x if r in sums_head else x

    def blocks(n, rows, held):
        for on in prep.blocks(n, rows, held):
            while len(on) == 1 and (sums_car or sums_head):
                if sums_car:
                    r, x = sums_car.popitem()
                    pulls_car.put(r, rows, pulls_car.get(r, rows) + x)
                    del x
                else:
                    r, x = sums_head.popitem()
                    pulls_rpa.put(r, rows, pulls_rpa.get(r, rows) + x)
                    del x
            yield on

    def wings(cell, i, rows, active):
        return cell.operands(i, rows) if active and cell.row in rows else ([], (), {})

    def one_group(rows):
        q_weight = prep.q_weight[rows.start:rows.stop]
        whole = algebra.group_width(prep.n_q, prep.n_mu, prep.mesh) > 1
        h = prep.frame.get(0, rows)
        h_args = [h] if whole else [h, ops_face.adj(h)]
        h_kw = {"with_h_dag": not whole}

        def moments(i):
            return [stack.get(4 * i + k, rows) for stack in (prep.closure, prep.stored) for k in range(4)]

        tail = prep.run(matrices.tail_stage, [*moments(0), *h_args], **units, **h_kw)
        trial, t0, occupied = tail["trial"], tail["t"], tail["occupied"]
        mine = prep.run(matrices.carrier_stage, [*moments(1), *h_args, *t0], edge=edge, **h_kw)
        kept = (np.abs(algebra.diagonal(occupied[1], prep.mesh)).max(axis=1) > 0.0) * 1.0
        has_rpa_cell = cell_rpa is not None and cell_rpa.logarithm and cell_rpa.row in rows
        for on in blocks(n_nu, rows, 3):
            x, lines = samples(on, rows)
            k_bar_rpa, k_bar_car, s = [], [], []
            for i in on:
                extra, tables, options = wings(cell_rpa, i, rows, has_rpa_cell)
                out = prep.run(
                    matrices.frequency_stage_both,
                    [x.pop(0), *h_args, *trial, *occupied, lines.pop(0), *mine, *extra],
                    *tables, nu=float(chi_rule.nu[i]), weight=float(chi_rule.weight[i]),
                    g_s=prep.g_s, **units, **options, **h_kw)
                if extra:
                    energy_rpa[2] += cell_rpa.take(i, rows, out)
                    add_head(out["head_pull"])
                by_q_car, by_q_rpa = (np.asarray(v) for v in stats_prog(out["car_value"], out["rpa_value"]))
                energy_rpa[0] += float(q_weight @ by_q_rpa.sum(axis=1))
                energy_car[0] += float(q_weight @ by_q_car.sum(axis=1))
                k_bar_rpa.append(out["k_bar_rpa"])
                k_bar_car.append(out["k_bar_car"])
                s.append(out["s"])
                add_car(0, out["pull_car"])
                add_car(1, out["carrier_pull"])
                del out
            z_rpa.add(2.0 * prep.g_s * chi_rule.c[on], rows, k_bar_rpa)
            k_bar_rpa.clear()
            z_chi_car.add(2.0 * prep.g_s * c[on], rows, k_bar_car)
            k_bar_car.clear()
            z_line.add(c_line[on], rows, s)
            s.clear()
        for on in blocks(n_z, rows, 4):
            both = np.concatenate([n_nu + on, n_nu + n_z + on])
            x, lines = samples(both, rows)
            k_bar_car, s = [None] * len(both), [None] * len(both)
            for i, j in enumerate(on):
                at = [i, len(on) + i]
                operands = [*(x[r] for r in at), *h_args, occupied[4], *(lines[r] for r in at)]
                for r in at:
                    x[r], lines[r] = None, None
                out = prep.run(matrices.near_axis_stage, operands, angle=float(rule.angles[j]),
                               factor=units["factor"], g_s=prep.g_s, **h_kw)
                energy_car[0] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
                for r, a, b in zip(at, out["k_bar"], out["s"]):
                    k_bar_car[r], s[r] = a, b
                sums_car[8] = sums_car.get(8, 0.0) + out["static_pull"]
                del out
            z_chi_car.add(2.0 * prep.g_s * c[both], rows, k_bar_car)
            k_bar_car.clear()
            z_line.add(c_line[both], rows, s)
            s.clear()
        extra_car, tables_car, options_car = wings(cell_car, 0, rows, cell_car is not None and not cell_car.logarithm)
        if pairs is not None or extra_car:
            static = np.pad(chi_rule.static, (0, c.shape[1] - len(chi_rule.static)))[None]
            out = prep.run(matrices.frequency_stage, [
                *chi.mixed(static, rows), *h_args, *trial, *occupied,
                *([] if pairs is None else [pairs.get(0, rows)]), *extra_car],
                *tables_car, nu=0.0, weight=0.0, g_s=prep.g_s, **units, **options_car, **h_kw)
            if pairs is not None:
                energy_car[1] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
            energy_car[2] += cell_car.take(0, rows, out) if extra_car else 0.0
            add_car(0, out["pull"])
            z_chi_car.add(2.0 * prep.g_s * static, rows, [out["k_bar"]])
            del out
        h_args.clear()
        del h
        w_occ, w_all = np.zeros(prep.n_q), np.zeros(prep.n_q)
        w_occ[rows.start:rows.stop] = q_weight * kept
        w_all[rows.start:rows.stop] = q_weight
        part_occ = [pulls_car.get(r, rows) + sums_car.pop(r, 0.0) for r in (0, 1, 2, 3, 8)]
        for kappa, m in enumerate(prep.run(matrices.closing_stage, [*part_occ, *t0])):
            pulls_car.put(kappa, rows, m, w_occ * edge**-kappa)
        del part_occ
        part_own = [pulls_car.get(r, rows) + sums_car.pop(r, 0.0) for r in (4, 5, 6, 7, 9)]
        closed_own = prep.run(matrices.closing_stage, [*part_own, *t0])
        del part_own
        for kappa, m in enumerate(closed_own):
            pulls_car.put(4 + kappa, rows, m, w_all * edge**-kappa)
        if has_rpa_cell:
            part_head = [pulls_rpa.get(r, rows) + sums_head.pop(r, 0.0) for r in range(5)]
            closed_head = prep.run(matrices.closing_stage, [*part_head, *t0])
            del part_head
            for kappa, (m_own, m_hd) in enumerate(zip(closed_own, closed_head)):
                pulls_rpa.put(kappa, rows, ops_face.lin((prep.g_s, m_own), (1.0, m_hd)), w_occ * edge**-kappa)
            del closed_head
        else:
            for kappa, m_own in enumerate(closed_own):
                pulls_rpa.put(kappa, rows, m_own, w_occ * (prep.g_s * edge**-kappa))
        del closed_own

    try:
        z_rpa, pulls_rpa = Stack(prep, chi_rule.c.shape[1]), Stack(prep, 5)
        z_chi_car, pulls_car = Stack(prep, c.shape[1]), Stack(prep, 10)
        z_line = Stack(prep, c_line.shape[1] + 1 + N_POWERS)
        for rows in prep.groups:
            one_group(rows)
        if not (np.isfinite(energy_rpa).all() and np.isfinite(energy_car).all()):
            raise ValueError(
                "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
                "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
                "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
                "interpolation points, or raise number_bands.")
    except BaseException:
        _release(z_rpa, pulls_rpa, z_chi_car, z_line, pulls_car)
        raise
    return (energy_rpa, z_rpa, pulls_rpa), (energy_car, z_chi_car, z_line, pulls_car)


# ---------------------------------------------------------------------------
# Backwards through one set of outer states
# ---------------------------------------------------------------------------

def _divide_energy_diff(num, e_left, e_right, *, tol: float, strict: bool, mask=None, fallback=0.0):
    """``num / (e_right - e_left)`` on a ``FACE`` tile, using ``fallback`` where masked or ``|d|`` is tiny."""
    rows, cols = (lax.axis_index(ax) * n + jnp.arange(n) for ax, n in zip(("x", "y"), num.shape[1:]))
    d = e_right[:, cols][:, None, :] - e_left[:, rows][:, :, None]
    small = (jnp.abs(d) <= tol) if strict else (jnp.abs(d) < tol)
    skip = small if mask is None else (small | ~mask(rows, cols))
    return jnp.where(skip, fallback, num / jnp.where(skip, 1.0, d))


@lru_cache(maxsize=4)
def _energy_diff_program(mesh, mode: str):
    """Unified energy-difference quotient on ``FACE`` (``'mixing'`` tol ``1e-4``, ``'denominator'`` tol ``1e-6``)."""
    if mode == "mixing":
        def local(r, r_adjoint, s, energy, weight):
            w_tol = 1.0e-6 * jnp.max(jnp.abs(weight))
            return _divide_energy_diff(
                r - r_adjoint, energy, energy, tol=1.0e-4, strict=False,
                mask=lambda rows, cols: jnp.abs(weight[:, rows][:, :, None] - weight[:, cols][:, None, :]) > w_tol,
                fallback=s,
            )
        return _compiled(mesh, local, (FACE, FACE, FACE, REP, REP), FACE)
    if mode == "denominator":
        def local(a, e_left, e_right, outside):
            return _divide_energy_diff(
                a, e_left, e_right, tol=1.0e-6, strict=True,
                mask=lambda rows, _: outside[rows][None, :, None],
                fallback=0.0,
            )
        return _compiled(mesh, local, (FACE, REP, REP, REP), FACE)
    raise ValueError(f"_energy_diff_program: unknown mode {mode!r}")


def _outer_slope(work: Workspace, terms, z: Stack, pulls: Stack, row: int, outer: Outer, weight,
                 back: Backward) -> Slope:
    """The slope from one set of outer states: stored bands inside (``terms``, ``z``) and omitted ones.

    ``weight`` ``(n_k, rows)``: that of every outer state in the closure.  ``outer`` collects what the outer
    states themselves have to follow, ``back`` the internal bands.
    """
    from distrib_la import adjoint_face
    mesh, orbitals = work.prep.mesh, outer.orbitals
    work.field.rest()
    back.add(terms, z, outer)
    work.prep.lap("stored bands", outer.open, back.mixing)
    opened, slope, local, projector = work.closure(pulls, row, orbitals, weight)
    # <m|A(e_n)|n> is linear in e_n, with the same weight its slope mixes two states, else its difference.
    r = overlaps(orbitals.rows, opened, mesh)
    outer.mixing = outer.mixing + _energy_diff_program(mesh, "mixing")(
        r, adjoint_face(r, mesh=mesh), overlaps(orbitals.rows, slope, mesh),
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
                 *power_terms(prep.energy, filled, n),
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
    bands, energy = work.stored.bands, work.stored.bands.energy
    slope.pairs.append((bands, back.rotation(bands, back.mixing)))
    slope.rhs = slope.rhs + back.outside(back.final)
    # The empty bands mix with the omitted ones too.  Those close to the border count little and make the solve slow.
    place = np.arange(energy.shape[1])
    low = (place >= work.prep.n_occ) & (place < bands.count) & (energy < energy.max(axis=1).min() - _BELOW_BORDER)
    chi, steps = conjugate_gradients(
        lambda x: back.outside(work.field.shifted(x, bands)),
        -1.0 * back.outside(back.open * jnp.asarray(low * 1.0)[..., None]),
        lambda r: back.outside(r * work.field.short_waves), work.prep.mesh,
        what="mixing of the empty bands with the omitted ones")
    slope.pairs.append((bands, chi))
    work.prep.receipt.setdefault("steps_border", []).append(steps)


# ---------------------------------------------------------------------------
# RPA
# ---------------------------------------------------------------------------

def _finish_rpa(work: Workspace, energy, z: Stack, pulls: Stack, cell: Cell | None, *,
                lap_screen: bool = True) -> tuple:
    """Backward pass for RPA correlation from screening outputs; releases ``z`` and ``pulls``."""
    e_c, _, around = energy
    try:
        if lap_screen:
            work.prep.lap("determinants")
        back = Backward(work.stored)
        slope = _response_slope(work, z, pulls, back)
        z = None
        if cell is not None:
            cell.follow(back, slope)
            work.prep.receipt.update(cell_energy_ev=around * RYD_TO_EV, cell_tensor=cell.tensor)
            work.prep.lap("cell around Gamma", back.mixing)
        _internal_bands(work, back, slope)
    finally:
        _release(z, pulls)
    return e_c + around, slope


class _CellStoredProxy:
    """Lazy complex128 view of real-gauge ``points`` for :class:`gw.forces.head.Cell` (0 persistent HBM)."""

    def __init__(self, stored: StoredBands):
        self._stored = stored

    @property
    def bands(self):
        b = self._stored.bands
        return b if jnp.iscomplexobj(b.points) else replace(b, points=b.points.astype(jnp.complex128))

    @property
    def occupied(self):
        o = self._stored.occupied
        return o if jnp.iscomplexobj(o.points) else replace(o, points=o.points.astype(jnp.complex128))

    def __getattr__(self, name: str):
        return getattr(self._stored, name)


def _cell_work(work: Workspace):
    """Wrap ``work`` for :class:`Cell` when ``points`` is real ``float64`` so ``distrib_la.matmul`` matches dtypes."""
    stored = work.stored
    if not hasattr(stored, "bands") or jnp.iscomplexobj(stored.bands.points):
        return work
    return replace(work, stored=_CellStoredProxy(stored))


def rpa_correlation(work: Workspace) -> tuple:
    """``E_c`` (Ry per cell) and its slope.

    With ``head_correction = full`` it has the cell around Gamma, and with it the finite part of ``E_x`` there.
    """
    z = pulls = None
    with timing.section("forces.rpa", announce=True, label="Forces: RPA correlation"):
        try:
            cell = Cell(_cell_work(work), work.rule.nu, work.rule.weight) if head_wanted(work.prep.config) else None
            with work.prep.fields_aside():
                energy, z, _, pulls = _screen(work, work.chi, work.rule.c, cell=cell)
            out = _finish_rpa(work, energy, z, pulls, cell)
            z = pulls = None
            return out
        finally:
            _release(z, pulls)


def exchange_minus_xc(work: Workspace) -> tuple:
    """``E_x`` (Ry per cell, without the constant of ``q + G = 0``) and the slope of ``E_x - E_xc``.

    Both legs of ``E_x`` are the same orbitals, so one of them counts twice.
    """
    prep, field, occupied = work.prep, work.field, work.stored.occupied
    outer = Outer(occupied, prep.mesh)
    term = exchange_term(prep.energy, prep.n_occ, np.ones(prep.energy.shape), 0)
    half = work.stored.frame * jnp.asarray(-prep.q_weight)[:, None, None]
    y = work.stored.act([half], outer, [term.f], [term.g], ((0, 0, 0, 1.0),), trs_spinor_ok=True)[1][0]
    v_xc, per_k = field.v_xc(), prep.g_s / len(prep.energy)
    live = jnp.asarray(occupied.live * 1.0)[None, :, None]
    energy = 0.5 * per_k * float(dots(prep.mesh, (occupied.rows, y * live))[0])
    prep.lap("exact exchange")
    return energy, Slope(rhs=per_k * live * (y - field.on(v_xc, occupied)),
                         core=-v_xc * field.volume_element)


# ---------------------------------------------------------------------------
# Carriers
# ---------------------------------------------------------------------------

def _following(work: Workspace, outer: Outer, back: Backward) -> jax.Array:
    """``chi_n`` with ``sum_n 2 Re <dn|open_n> = sum_n 2 Re <n|dH|chi_n>`` for all states but the carriers' own.

    ``|dn> = sum_m |m><m|dH|n> / (e_n - e_m)``: the stored bands one by one, those above from one linear solve.
    """
    stored, mesh, own = work.stored, work.prep.mesh, outer.orbitals
    bands, live = stored.bands, own.live * 1.0
    a = overlaps(bands.rows, outer.open, mesh)
    place = np.arange(bands.rows.shape[1])
    others = (place < bands.count) & ~((place >= own.first) & (place < own.first + own.count))
    a = _energy_diff_program(mesh, "denominator")(a, *(everywhere(x, mesh) for x in (bands.energy, own.energy, others)))
    chi = combine(collectives.transpose_xy(a, mesh), bands.rows, mesh)
    above, steps = conjugate_gradients(
        lambda x: back.outside(work.field.shifted(x, own)), -1.0 * back.outside(outer.open),
        lambda r: back.outside(r * work.field.short_waves), mesh,
        what="mixing of the carriers with bands above the stored ones")
    work.prep.receipt["steps_above"] = steps
    return (chi + above) * jnp.asarray(live)[None, :, None]


def _follow_kernel(work: Workspace, kernel: Kernel, outer: Outer, own) -> None:
    """What exchange and attraction leave on the orbitals of electron and hole.

    ``Q_n``, their slope in band ``n``, mixes ``m`` into ``n`` with ``(<m|Q_n> - <n|Q_m>^*) / (e_n - e_m)``.  Among the
    electrons, or the holes, that is ``P[m, n]`` times the ratio of their distances in GW and DFT, as ``X`` solves
    the BSE; for equal energies the ratio counts as one.
    """
    from distrib_la import adjoint_face
    mesh, orbitals, basis = work.prep.mesh, outer.orbitals, work.prep.meta.mu_basis
    opened = kernel.opened(orbitals, work.stored.spheres, basis, mesh)
    r = overlaps(orbitals.rows, opened, mesh)
    expected = kernel.on_rows(orbitals, kernel.virial, 1)
    got_virial = (
        kernel.virial_from_overlaps(orbitals, r, mesh)
        if getattr(kernel, "gauge_m", None) is not None
        else row_products(orbitals.rows, opened, mesh)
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
        terms = list(carrier_terms(energy, n_occ, p, gap, rule))
        line = prep.band_sums(terms, n_line)
        prep.lap("sums of the carriers")
        pairs = None if kernel is None else kernel.line(prep)
        cell = None
        if kernel is None and head_wanted(prep.config):            # an exciton is neutral: nothing is left
            cell = Cell(_cell_work(work), [0.0], [1.0],
                        charge=(np.maximum(p, 0.0).sum() / n_k, np.maximum(-p, 0.0).sum() / n_k))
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
    prep, stored, field = work.prep, work.stored, work.field
    n_k, energy, n_occ, n_line = len(prep.energy), prep.energy, prep.n_occ, rule.c.shape[1]
    correlation, direct, around = energy_parts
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
        gauge = getattr(stored, "gauge", None)
        if gauge is not None:
            first, stop = gauge.expand_window(first, stop)
            if kernel is not None and getattr(kernel, "gauge_m", None) is None:
                kernel = kernel.rotated(gauge)
        orbitals = stored.load(first, stop)
        outer, own = Outer(orbitals, prep.mesh), orbitals.pad(p) / n_k
        bare = exchange_term(energy, n_occ, np.ones(energy.shape), 0)
        exchange = stored.act([stored.frame * jnp.asarray(-prep.q_weight)[:, None, None]], outer,
                              [bare.f], [bare.g], ((0, 0, 0, 1.0),), trs_spinor_ok=True)[1][0]
        exchange = float((own * row_products(orbitals.rows, exchange, prep.mesh)).sum())
        v_xc = field.v_xc()
        outer.add(-1.0 * field.on(v_xc, orbitals), own, 0.0 * own)
        mine = _outer_slope(work, [*terms, exchange_term(energy, n_occ, p, n_line),
                                   *power_terms(energy, p, n_line + 1)], z, pulls, 4, outer, own, back)
        _release(z, pulls)
        z = pulls = None
        if kernel is not None:
            _follow_kernel(work, kernel, outer, own)
        if cell is not None:
            cell.follow(back, slope)
            prep.receipt["cell_tensor"] = cell.tensor
        _internal_bands(work, back, slope)
        half = orbitals.rows * jnp.asarray(0.5 * own)[..., None]
        density = field.density(orbitals, half)
        # e_n itself follows H; so do the states, among themselves and with all others.
        chi_n = half + back.rotation(orbitals, outer.mixing) + _following(work, outer, back)
        slope.pairs.append((orbitals, chi_n))
        slope.local, slope.projector = slope.local + mine.local, slope.projector + mine.projector
        slope.xc = slope.xc - density
        prep.lap("carriers follow", chi_n)
    finally:
        _release(z_chi, z, pulls)
    prep.receipt.update(
        carrier_depth_ev=[round(d * RYD_TO_EV, 3) for d in depth], carrier_rule_error=rule.error,
        n_line=n_line, n_near=len(rule.points))
    parts = {"e_DFT": float((own * orbitals.energy).sum()), "-V_xc": -float(density @ v_xc),
             "Sigma_x": exchange, "Sigma_c": correlation}
    if kernel is not None:
        parts |= {"exchange": kernel.exchange, "attraction": direct}
    if cell is not None:
        parts["head"] = around
    return parts, slope


def carrier_energy(work: Workspace, *, broadening: float, kernel: Kernel | None = None) -> tuple:
    """``(parts of J in Ry, slope)`` for the weights the preparation was made with.

    ``broadening`` (Ry), that of the full-frequency Sigma_c, enters if a carrier can emit an excitation.  With
    ``kernel`` the weights are those of excitons, and their exchange and attraction are part of ``J``.
    """
    prep = work.prep
    z_chi = z = pulls = None
    with timing.section("forces.carriers", announce=True, label="Forces: carriers"):
        rule, waves, c, chi, near, terms, line, pairs, cell, p, depth, held = _prepare_carriers(
            work, broadening, kernel)
        try:
            try:
                with prep.fields_aside():
                    energy_parts, z_chi, z, pulls = _screen(work, chi, c, line, rule.c, rule, pairs, cell)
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


def rpa_and_carrier_energies(work: Workspace, *, broadening: float, kernel: Kernel | None = None) -> tuple:
    """``((e_c, slope_rpa), (parts_car, slope_car))`` sharing K, S, and band tail once per frequency."""
    prep = work.prep
    with timing.section("forces.both", announce=True, label="Forces: RPA correlation and carriers"):
        rule, waves, c, chi, near, terms, line, pairs, cell_car, p, depth, held = _prepare_carriers(
            work, broadening, kernel)
        z_rpa = pulls_rpa = z_chi = z_line = pulls_car = None
        try:
            try:
                cell_rpa = Cell(_cell_work(work), work.rule.nu, work.rule.weight) if head_wanted(prep.config) else None
                with prep.fields_aside():
                    (energy_rpa, z_rpa, pulls_rpa), (energy_car, z_chi, z_line, pulls_car) = _screen_both(
                        work, chi, c, line, rule.c, rule, pairs, cell_rpa, cell_car)
                prep.lap("determinants and screening of the carriers")
            finally:
                _release(near, line, pairs)
            _check_kernel_screening(energy_car[1], kernel)
            rpa_out = _finish_rpa(work, energy_rpa, z_rpa, pulls_rpa, cell_rpa, lap_screen=False)
            z_rpa = pulls_rpa = None
            car_out = _finish_carriers(
                work, energy_car, z_chi, z_line, pulls_car,
                rule=rule, waves=waves, terms=terms, p=p, depth=depth, held=held, kernel=kernel, cell=cell_car)
            z_chi = z_line = pulls_car = None
        finally:
            _release(z_rpa, pulls_rpa, z_chi, z_line, pulls_car)
    return rpa_out, car_out

