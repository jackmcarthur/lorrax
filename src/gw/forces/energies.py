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

from dataclasses import dataclass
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
from .active import follow, rotated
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
    if prep.states is not None:                                     # the bands only stand for the omitted ones
        return p, prep.states.depth(prep.gap)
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
        deep = prep.carriers is not None and max(_weights(prep)[1]) > quadrature.REACH * prep.gap
        rule = quadrature.shared(lambda: quadrature.response_rule(
            prep.gap, float(np.ptp(prep.energy)), n_nu, deep=deep))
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
            chi = Joined(prep.band_sums(list(response_terms(prep.energy, prep.n_occ, 1.0j * rule.tau)),
                                        len(rule.tau)), prep.stored, N_POWERS)
            prep.lap("sums of chi0")
        return cls(prep, rule, stored, field, closure, chi)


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
    z, pulls, sums = Stack(prep, c.shape[1]), Stack(prep, 5 * sets), {}      # the static values in the last rows
    z_line = Stack(prep, c_line.shape[1] + 1 + N_POWERS) if carriers else None
    energy, held = np.zeros(3), 2 if carriers else 1                 # k_bar and s take the place of X and L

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
        h = prep.frame.get(0, rows)

        def moments(i):
            return [stack.get(4 * i + k, rows) for stack in (prep.closure, prep.stored) for k in range(4)]
        tail = prep.run(matrices.tail_stage, [*moments(0), h], **units)
        trial, t0, occupied = tail["trial"], tail["t"], tail["occupied"]
        mine = prep.run(matrices.carrier_stage, [*moments(1), h, *t0], edge=edge) if carriers else ()
        # LorraX leaves the tail out where it is lost in the error of the subtraction.
        kept = (np.abs(algebra.diagonal(occupied[1], prep.mesh)).max(axis=1) > 0.0) * 1.0
        for on in blocks(n_nu, rows, held):
            x, lines = samples(on, rows)
            k_bar, s = [], []
            for i in on:
                extra, tables, options = wings(i, rows, cell is not None and cell.logarithm)
                out = prep.run(matrices.frequency_stage, [
                    x.pop(0), h, *trial, *occupied, *((lines.pop(0), *mine) if carriers else ()), *extra], *tables,
                    nu=float(chi_rule.nu[i]), weight=float(chi_rule.weight[i]), g_s=prep.g_s, **units, **options)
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
                operands = [*(x[r] for r in at), h, occupied[4], *(lines[r] for r in at)]
                for r in at:
                    x[r], lines[r] = None, None
                out = prep.run(matrices.near_axis_stage, operands, angle=float(rule.angles[j]),
                               factor=units["factor"], g_s=prep.g_s)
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
                *chi.mixed(static, rows), h, *trial, *occupied, *([] if pairs is None else [pairs.get(0, rows)]),
                *extra], *tables, nu=0.0, weight=0.0, g_s=prep.g_s, **units, **options)
            if pairs is not None:
                energy[1] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
            energy[2] += cell.take(0, rows, out) if extra else 0.0
            add(0, out["pull"])
            z.add(2.0 * prep.g_s * static, rows, [out["k_bar"]])
            del out
        for i, use in enumerate((kept, 1.0)[:sets]):
            weight = np.zeros(prep.n_q)
            weight[rows.start:rows.stop] = q_weight * use
            part = [pulls.get(r, rows) + sums.pop(r, 0.0) for r in (*range(4 * i, 4 * i + 4), 4 * sets + i)]
            closed = prep.run(matrices.closing_stage, [*part, *t0])
            for kappa, m in enumerate(closed):
                pulls.put(4 * i + kappa, rows, m, weight * edge**-kappa)
    for rows in prep.groups:
        one_group(rows)
    if not np.isfinite(energy).all():
        raise ValueError(
            "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
            "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
            "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
            "interpolation points, or raise number_bands.")
    return energy, z, z_line, pulls


# ---------------------------------------------------------------------------
# Backwards through one set of outer states
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _row_mixing_program(mesh):
    def local(r, r_adjoint, s, energy, weight):
        rows, cols = (lax.axis_index(a) * n + jnp.arange(n) for a, n in zip(("x", "y"), r.shape[1:]))
        d = energy[:, cols][:, None, :] - energy[:, rows][:, :, None]
        same = jnp.abs(weight[:, rows][:, :, None] - weight[:, cols][:, None, :]) <= 1.0e-6 * jnp.max(
            jnp.abs(weight))
        same = same | (jnp.abs(d) < 1.0e-4)
        return jnp.where(same, s, (r - r_adjoint) / jnp.where(same, 1.0, d))
    return _compiled(mesh, local, (FACE, FACE, FACE, REP, REP), FACE)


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
    outer.mixing = outer.mixing + _row_mixing_program(mesh)(
        r, adjoint_face(r, mesh=mesh), overlaps(orbitals.rows, slope, mesh),
        everywhere(orbitals.energy, mesh), everywhere(weight, mesh))
    outer.open = outer.open + opened
    work.prep.lap("omitted bands", outer.open)
    return Slope(local=local, projector=projector)


def _response_slope(work: Workspace, z: Stack, pulls: Stack, back: Backward, times=()) -> Slope:
    """``dE = sum_l Tr[z_l dchi_l]`` through chi0: the outer states are the occupied ones.  Releases ``z``."""
    prep, stored, n = work.prep, work.stored, len(work.rule.tau)
    _subtract(z, n, pulls, 0)
    filled = (np.arange(prep.energy.shape[1]) < prep.n_occ) * np.ones(prep.energy.shape)
    terms = [*response_terms(prep.energy, prep.n_occ, 1.0j * work.rule.tau),
             *power_terms(prep.energy, filled, n),
             *response_terms(prep.energy, prep.n_occ, times, n + N_POWERS)]
    outer = Outer(stored.occupied, prep.mesh)
    out = _outer_slope(work, terms, z, pulls, 0, outer, stored.occupied.pad(filled) / len(filled), back)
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

def rpa_correlation(work: Workspace) -> tuple:
    """``E_c`` (Ry per cell) and its slope.

    With ``head_correction = full`` it has the cell around Gamma, and with it the finite part of ``E_x`` there.
    """
    with timing.section("forces.rpa", announce=True, label="Forces: RPA correlation"):
        cell = Cell(work, work.rule.nu, work.rule.weight) if head_wanted(work.prep.config) else None
        with work.prep.fields_aside():
            (energy, _, around), z, _, pulls = _screen(work, work.chi, work.rule.c, cell=cell)
        work.prep.lap("determinants")
        back = Backward(work.stored)
        slope = _response_slope(work, z, pulls, back)
        if cell is not None:
            cell.follow(back, slope)
            work.prep.receipt.update(cell_energy_ev=around * RYD_TO_EV, cell_tensor=cell.tensor)
            work.prep.lap("cell around Gamma", back.mixing)
        _internal_bands(work, back, slope)
        pulls.release()
    return energy + around, slope


def exchange_minus_xc(work: Workspace) -> tuple:
    """``E_x`` (Ry per cell, without the constant of ``q + G = 0``) and the slope of ``E_x - E_xc``.

    Both legs of ``E_x`` are the same orbitals, so one of them counts twice.
    """
    prep, field, occupied = work.prep, work.field, work.stored.occupied
    outer = Outer(occupied, prep.mesh)
    term = exchange_term(prep.energy, prep.n_occ, np.ones(prep.energy.shape), 0)
    half = work.stored.frame * jnp.asarray(-prep.q_weight)[:, None, None]
    y = work.stored.act([half], outer, [term.f], [term.g], ((0, 0, 0, 1.0),))[1][0]
    v_xc, per_k = field.v_xc(), prep.g_s / len(prep.energy)
    density = field.ground[0].reshape(-1) * field.volume_element
    live = jnp.asarray(occupied.live * 1.0)[None, :, None]
    energy = 0.5 * per_k * float(dots(prep.mesh, (occupied.rows, y * live))[0])
    prep.lap("exact exchange")
    prep.receipt["start_ev"] = float(np.sum(density * field.missing)) * RYD_TO_EV
    return energy, Slope(rhs=per_k * live * (y - field.on(field.replaced(), occupied)),
                         core=-v_xc * field.volume_element, start=density)


# ---------------------------------------------------------------------------
# Carriers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _denominator_program(mesh):
    def local(a, e_left, e_right, outside):
        rows, cols = (lax.axis_index(s) * n + jnp.arange(n) for s, n in zip(("x", "y"), a.shape[1:]))
        d = e_right[:, cols][:, None, :] - e_left[:, rows][:, :, None]
        use = outside[rows][None, :, None] & (jnp.abs(d) > 1.0e-6)
        return jnp.where(use, a / jnp.where(use, d, 1.0), 0.0)
    return _compiled(mesh, local, (FACE, REP, REP, REP), FACE)


def _following(work: Workspace, outer: Outer, back: Backward) -> jax.Array:
    """``chi_n`` with ``sum_n 2 Re <dn|open_n> = sum_n 2 Re <n|dH|chi_n>`` for all states but the carriers' own.

    ``|dn> = sum_m |m><m|dH|n> / (e_n - e_m)``: the stored bands one by one, those above from one linear solve.
    """
    stored, mesh, own = work.stored, work.prep.mesh, outer.orbitals
    bands, live = stored.bands, own.live * 1.0
    a = overlaps(bands.rows, outer.open, mesh)
    place = np.arange(bands.rows.shape[1])
    others = (place < bands.count) & ~((place >= own.first) & (place < own.first + own.count))
    a = _denominator_program(mesh)(a, *(everywhere(x, mesh) for x in (bands.energy, own.energy, others)))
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
    expected = kernel.on_rows(orbitals, kernel.virial, 1)
    error = np.abs(row_products(orbitals.rows, opened, mesh) - expected).max() / np.abs(expected).max()
    if not error < _SAME_ORBITALS:
        raise ValueError(
            f"GATE exciton_gradient_orbitals: got: slopes in {kernel.path} that fit the orbitals of this run to "
            f"{error:.0e}; want: {_SAME_ORBITALS:.0e}; why: they belong to single orbitals, phases included; fix: a "
            "BSE run on the restart file of this GW run, with the same WFN and centroids.")
    r = overlaps(orbitals.rows, opened, mesh)
    every_pair = np.tile(np.arange(1.0, r.shape[2] + 1.0), (len(own), 1))
    outer.mixing = outer.mixing + _row_mixing_program(mesh)(
        r, adjoint_face(r, mesh=mesh), kernel.rest(orbitals, own, mesh),
        everywhere(orbitals.energy, mesh), everywhere(every_pair, mesh))
    outer.open = outer.open + opened


def carrier_energy(work: Workspace, *, broadening: float, kernel: Kernel | None = None) -> tuple:
    """``(parts of J in Ry, slope)`` for the weights the preparation was made with.

    ``broadening`` (Ry), that of the full-frequency Sigma_c, enters if a carrier can emit an excitation.  With
    ``kernel`` the weights are those of excitons, and their exchange and attraction are part of ``J``.
    """
    prep, stored, field, chi_rule = work.prep, work.stored, work.field, work.rule
    n_k, energy, n_occ, gap = len(prep.energy), prep.energy, prep.n_occ, prep.gap
    (p, depth), held = _weights(prep), prep.carriers != 0.0
    rule = quadrature.shared(lambda: quadrature.carrier_rule(
        chi_rule, depth=depth, lowest=gap, eta=broadening,
        edge=prep.levels.edge_ry - gap - depth[0], far=(float(energy.max()) - gap, float(-energy.min()))))
    with timing.section("forces.carriers", announce=True, label="Forces: carriers"):
        # Forwards: chi0 at the samples of W, and the Green's function contracted with the weights.
        waves, n_chi, n_line = rule.response_times, work.chi.n, rule.c.shape[1]
        c = np.block([[chi_rule.c, np.zeros((len(chi_rule.nu), rule.response_c.shape[1]))],
                      [np.zeros((len(rule.response_c), n_chi)), rule.response_c]])
        chi, near = work.chi, None
        if len(waves):
            near = prep.band_sums(list(response_terms(energy, n_occ, waves)), c.shape[1] - n_chi)
            chi = Joined(work.chi, near)
        states = prep.states
        p_line, e_line = (p, None) if states is None else (n_k * states.weight, (states.energy, states.read_at(gap)))
        terms = list(carrier_terms(energy, n_occ, p_line, gap, rule, e_line))
        line = prep.band_sums(terms, n_line, states)
        prep.lap("sums of the carriers")
        pairs, cell = None if kernel is None else kernel.line(prep), None
        if kernel is None and head_wanted(prep.config):            # an exciton is neutral: nothing is left
            cell = Cell(work, [0.0], [1.0], charge=(np.maximum(p, 0.0).sum() / n_k, np.maximum(-p, 0.0).sum() / n_k))
        with prep.fields_aside():
            (correlation, direct, around), z_chi, z, pulls = _screen(work, chi, c, line, rule.c, rule, pairs, cell)
        prep.lap("screening of the carriers")
        for stack in (near, line, pairs):
            if stack is not None:
                stack.release()
        if kernel is not None and not abs(direct - kernel.direct) < max(
                _SAME_SCREENING[0] * abs(kernel.direct), _SAME_SCREENING[1] / RYD_TO_EV):
            raise ValueError(
                f"GATE exciton_gradient_screening: got: an attraction of {direct * RYD_TO_EV:.5f} eV with the W(0) of "
                f"this run and {kernel.direct * RYD_TO_EV:.5f} eV in {kernel.path}; want: the same within "
                f"{_SAME_SCREENING[0]:.0%} or {_SAME_SCREENING[1]} eV; why: the force is that of one W; fix: a BSE run "
                "on the restart file of this GW run, or more interpolation points.")
        # Backwards: W follows chi0 ...
        back = Backward(stored)
        slope = _response_slope(work, z_chi, pulls, back, waves)
        # ... and the Green's function its own bands, with the carriers outside.
        ops = algebra.face_ops(prep.mesh)
        for rows in prep.groups:
            z.put(n_line, rows, ops.lin((0.0, prep.frame.get(0, rows)), one=-1.0), prep.q_weight)
        _subtract(z, n_line + 1, pulls, 4)
        on = np.flatnonzero(held.any(axis=0))
        first, stop = int(on[0]), int(on[-1]) + 1
        if kernel is not None:
            first, stop = min(first, kernel.first), max(stop, kernel.stop)
        orbitals = stored.load(first, stop) if states is None else rotated(
            stored, stored.load(states.first, states.first + states.mix.shape[1]), states.mix, states.energy)
        outer, own = Outer(orbitals, prep.mesh), orbitals.pad(p_line) / n_k
        bare = exchange_term(energy, n_occ, np.ones(energy.shape), 0)
        exchange = stored.act([stored.frame * jnp.asarray(-prep.q_weight)[:, None, None]], outer,
                              [bare.f], [bare.g], ((0, 0, 0, 1.0),))[1][0]
        exchange = float((own * row_products(orbitals.rows, exchange, prep.mesh)).sum())
        v_xc = field.v_xc()
        outer.add(-1.0 * field.on(field.replaced(), orbitals), own, 0.0 * own)
        terms.append(exchange_term(energy, n_occ, p_line, n_line))
        if states is None:
            mine = _outer_slope(work, [*terms, *power_terms(energy, p, n_line + 1)], z, pulls, 4, outer, own, back)
        else:
            mine, chi_states, of_window = follow(
                work, kernel, states, outer, terms, z, pulls, 4, n_line + 1, back, _SAME_ORBITALS)
        for stack in (z, pulls):
            stack.release()
        if kernel is not None and states is None:
            _follow_kernel(work, kernel, outer, own)
        if cell is not None:
            cell.follow(back, slope)
            prep.receipt["cell_tensor"] = cell.tensor
        _internal_bands(work, back, slope)
        half = orbitals.rows * jnp.asarray(0.5 * own)[..., None]
        density = field.density(orbitals, half)
        # e_n itself follows H; so do the states, among themselves and with all others.
        chi_n = half + (back.rotation(orbitals, outer.mixing) + _following(work, outer, back)
                        if states is None else chi_states)
        slope.pairs += [(orbitals, chi_n)] + ([] if states is None else [of_window])
        slope.local, slope.projector = slope.local + mine.local, slope.projector + mine.projector
        slope.xc, slope.start = slope.xc - density, density
        prep.lap("carriers follow", chi_n)
    prep.receipt.update(
        carrier_depth_ev=[round(d * RYD_TO_EV, 3) for d in depth], carrier_rule_error=rule.error,
        n_line=n_line, n_near=len(rule.points))
    parts = {"e_DFT": float((own * orbitals.energy).sum()), "-V_xc": -float(density @ v_xc),
             "Sigma_x": exchange, "Sigma_c": correlation}
    if field.other is not None:
        parts["ions - start"] = float(density @ field.missing)
    if kernel is not None:
        parts |= {"exchange": kernel.exchange, "attraction": direct}
    if cell is not None:
        parts["head"] = around
    return parts, slope

