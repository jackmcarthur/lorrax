"""The two energies and their slopes, each from one forward and one backward pass.

* RPA correlation, ``E_c = (1/N_q) sum_q int dnu/2pi {ln det[1 + K] - Tr K}``, and exact exchange minus the xc
  energy of the DFT run.
* Carriers: bands ``n`` with weights ``p_n``, electrons positive and holes negative,

      J = sum_kn p_kn E^GW_kn,      E^GW_n = e_n + <n|Sigma_x + Sigma_c(e_n) - V_xc|n> ,

  the quasiparticle part of the energy of an exciton, or of the many excitons that light makes.  One-shot
  GW keeps the states of the DFT run and reads each at its own energy, so only the weights enter, not the
  coherences between bands.  States and energies move with the atoms.

Both are sums over outer states (the occupied ones, the carriers) with stored bands and with omitted ones
inside, so :func:`_outer_slope` serves both.  Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import operator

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
from .meanfield import MeanField, Slope, conjugate_gradients
from .planewaves import FACE, REP, _compiled, combine, everywhere, overlaps
from .preparation import Preparation, Stack
from .quadrature import N_POWERS

log = get_logger(__name__)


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
        rule = quadrature.response_rule(prep.gap, float(np.ptp(prep.energy)), n_nu)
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
            n = len(rule.tau)
            chi = prep.band_sums(list(response_terms(prep.energy, prep.n_occ, 1.0j * rule.tau)),
                                 n + N_POWERS)
            for rows in prep.groups:
                for kappa in range(N_POWERS):
                    chi.put(n + kappa, rows, prep.stored_moment(kappa, rows))
            prep.lap("sums of chi0")
        return cls(prep, rule, stored, field, closure, chi)


# ---------------------------------------------------------------------------
# All frequencies of all q
# ---------------------------------------------------------------------------

def _screen(work: Workspace, x: Stack, line: Stack | None = None, rule=None) -> tuple:
    """``(energy, k_bar, s, pulls)`` of the RPA energy, or with ``line`` of the carriers.

    ``x`` and ``line``: stored sums per sample, ``K = 2 g_s X + tail``.  ``k_bar``: ``dE = sum Tr[k_bar dK]``; ``s``:
    ``S`` per sample; ``pulls``: ``dE = sum_kappa Tr[pulls dM_kappa]`` for the closure moments of the occupied
    states and, in rows 4 .. 7, of the carriers.  All with the weights of q.
    """
    prep, chi_rule = work.prep, work.rule
    n_nu, points = len(chi_rule.nu), () if rule is None else rule.points
    n_z, carriers = len(points), line is not None
    edge = prep.levels.edge_ry
    units = dict(edge=edge, factor=2.0 * prep.g_s / edge)
    k_bar, pulls = Stack(prep, n_nu + 2 * n_z), Stack(prep, 4 * prep.n_sets if carriers else 4)
    s = Stack(prep, n_nu + 2 * n_z) if carriers else None
    energy = 0.0
    for rows in prep.groups:
        q_weight = prep.q_weight[rows.start:rows.stop]
        h = prep.frame.get(0, rows)
        moments = [m for i in range(2 if carriers else 1) for m in (
            *(prep.closure.get(4 * i + k, rows) for k in range(4)),
            *(prep.stored_moment(4 * i + k, rows) for k in range(4)))]
        tail = prep.run(matrices.tail_stage, [*moments, h], **units)
        del moments
        trial, t0, (occupied, *mine) = tail["trial"], tail["t"], tail["sets"]
        # LorraX leaves the tail out where it is lost in the error of the subtraction.
        kept = (np.abs(algebra.diagonal(occupied[1], prep.mesh)).max(axis=1) > 0.0) * 1.0
        total, more = None, None

        def add(a, b):
            return b if a is None else jax.tree.map(operator.add, a, b)
        for i, (nu, w) in enumerate(zip(chi_rule.nu, chi_rule.weight)):
            out = prep.run(matrices.frequency_stage, [
                x.get(i, rows), h, *trial, *occupied, *((line.get(i, rows), *mine[0]) if carriers else ())],
                nu=float(nu), weight=float(w), g_s=prep.g_s, carriers=carriers, **units)
            by_q = (algebra.column_sums if carriers else algebra.diagonal)(out["value"], prep.mesh)
            energy += float(q_weight @ by_q.sum(axis=1))
            k_bar.put(i, rows, out["k_bar"], prep.q_weight)
            total = add(total, out["pull"])
            if carriers:
                s.put(i, rows, out["s"], prep.q_weight)
                more = add(more, out["carrier_pull"])
        for j in range(n_z):
            real, imaginary = n_nu + j, n_nu + n_z + j
            out = prep.run(matrices.near_axis_stage, [
                x.get(real, rows), x.get(imaginary, rows), h, occupied[4], line.get(real, rows),
                line.get(imaginary, rows)], angle=float(rule.angles[j]), factor=units["factor"], g_s=prep.g_s)
            energy += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
            for row, a, b in zip((real, imaginary), out["k_bar"], out["s"]):
                k_bar.put(row, rows, a, prep.q_weight)
                s.put(row, rows, b, prep.q_weight)
            total[4] = total[4] + out["static_pull"]
        weight = np.zeros(prep.n_q)
        weight[rows.start:rows.stop] = q_weight * kept
        for i, part in enumerate(p for p in (total, more) if p is not None):
            closed = prep.run(matrices.closing_stage, [*part, *t0])
            for kappa, m in enumerate(closed):
                pulls.put(4 * i + kappa, rows, m, weight * edge**-kappa)
    if not np.isfinite(energy):
        raise ValueError(
            "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
            "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
            "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
            "interpolation points, or raise number_bands.")
    return energy, k_bar, s, pulls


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


def _response_slope(work: Workspace, k_bar: Stack, pulls: Stack, back: Backward, c, times=()) -> Slope:
    """``dE = sum_samples Tr[k_bar dK]`` through chi0: the outer states are the occupied ones."""
    prep, stored, n = work.prep, work.stored, len(work.rule.tau)
    z = k_bar.mixed(2.0 * prep.g_s * np.asarray(c).T)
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
    """The stored bands as internal states: their mixing, and the occupied ones with all above."""
    slope.pairs.append((work.stored.bands, back.rotation(work.stored.bands, back.mixing)))
    slope.rhs = slope.rhs + back.outside(back.final)


# ---------------------------------------------------------------------------
# RPA
# ---------------------------------------------------------------------------

def rpa_correlation(work: Workspace) -> tuple:
    """``E_c`` (Ry per cell) and its slope."""
    with timing.section("forces.rpa", announce=True, label="Forces: RPA correlation"):
        x = work.chi.mixed(work.rule.c)
        energy, k_bar, _, pulls = _screen(work, x)
        work.prep.lap("determinants")
        back = Backward(work.stored)
        slope = _response_slope(work, k_bar, pulls, back, work.rule.c)
        _internal_bands(work, back, slope)
        for stack in (x, k_bar, pulls):
            stack.release()
    return energy, slope


def exchange_minus_xc(work: Workspace) -> tuple:
    """``E_x`` (Ry per cell, without the constant of ``q + G = 0``) and the slope of ``E_x - E_xc``.

    Both legs of ``E_x`` are the same orbitals, so one of them counts twice.
    """
    prep, field, occupied = work.prep, work.field, work.stored.occupied
    outer = Outer(occupied, prep.mesh)
    term = exchange_term(prep.energy, prep.n_occ, np.ones(prep.energy.shape), 0)
    half = work.stored.frame * jnp.asarray(-prep.q_weight)[:, None, None]
    y = work.stored.act(half, outer, term.f, term.g)[2]
    v_xc, per_k = field.v_xc(), prep.g_s / len(prep.energy)
    live = jnp.asarray(occupied.live * 1.0)[None, :, None]
    energy = 0.5 * per_k * float(jnp.real(jnp.vdot(occupied.rows, y * live)))
    prep.lap("exact exchange")
    return energy, Slope(rhs=per_k * live * (y - field.on(v_xc, occupied)),
                         core=-v_xc * field.volume_element)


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
        lambda r: back.outside(r * _kinetic_inverse(work.field, own)), mesh,
        what="mixing of the carriers with bands above the stored ones")
    work.prep.receipt["steps_above"] = steps
    return (chi + above) * jnp.asarray(live)[None, :, None]


def _kinetic_inverse(field: MeanField, orbitals):
    """Close to ``(H - e)^-1`` for short waves, and never large."""
    return jnp.where(field.live, 1.0 / (field.kinetic + 1.0), 0.0)[:, None]


def carrier_energy(work: Workspace, *, broadening: float) -> tuple:
    """``(parts of J in Ry, slope)`` for the weights the preparation was made with.

    ``broadening`` (Ry), that of the full-frequency Sigma_c, enters if a carrier can emit an excitation.
    """
    prep, stored, field, chi_rule = work.prep, work.stored, work.field, work.rule
    n_k, energy, n_occ, gap = len(prep.energy), prep.energy, prep.n_occ, prep.gap
    p = np.zeros(energy.shape)                                      # N_k p, as chi0 counts the occupied states
    n = min(p.shape[1], prep.carriers.shape[1])
    p[:, :n] = prep.carriers[:, :n]
    held = p != 0.0
    depth = tuple(float(max(np.max(np.where(held, d, 0.0)), 0.0)) for d in (energy - gap, -energy))
    rule = quadrature.shared(lambda: quadrature.carrier_rule(
        chi_rule, depth=depth, lowest=gap, eta=broadening,
        edge=prep.levels.edge_ry - gap - depth[0], far=(float(energy.max()) - gap, float(-energy.min()))))
    with timing.section("forces.carriers", announce=True, label="Forces: carriers"):
        # Forwards: chi0 at the samples of W, and the Green's function contracted with the weights.
        waves, n_chi, n_line = rule.response_times, work.chi.n, rule.c.shape[1]
        c = np.block([[chi_rule.c, np.zeros((len(chi_rule.nu), rule.response_c.shape[1]))],
                      [np.zeros((len(rule.response_c), n_chi)), rule.response_c]])
        chi = work.chi
        if len(waves):
            near = prep.band_sums(list(response_terms(energy, n_occ, waves)), c.shape[1] - n_chi)
            chi = _joined(work.chi, near)
            near.release()
        terms = list(carrier_terms(energy, n_occ, p, gap, rule))
        sums = prep.band_sums(terms, n_line)
        prep.lap("sums of the carriers")
        x, line = chi.mixed(c), sums.mixed(rule.c)
        for stack in (sums, *(() if chi is work.chi else (chi,))):
            stack.release()
        correlation, k_bar, s, pulls = _screen(work, x, line, rule)
        prep.lap("screening of the carriers")
        for stack in (x, line):
            stack.release()
        # Backwards: W follows chi0 ...
        back = Backward(stored)
        slope = _response_slope(work, k_bar, pulls, back, c, waves)
        k_bar.release()
        # ... and the Green's function its own bands, with the carriers outside.
        z = s.mixed(np.concatenate([rule.c.T, np.zeros((1 + N_POWERS, rule.c.shape[0]))]))
        s.release()
        ops = algebra.face_ops(prep.mesh)
        for rows in prep.groups:
            z.put(n_line, rows, ops.lin((0.0, prep.frame.get(0, rows)), one=-1.0), prep.q_weight)
        _subtract(z, n_line + 1, pulls, 4)
        on = np.flatnonzero(held.any(axis=0))
        orbitals = stored.load(int(on[0]), int(on[-1]) + 1)
        outer, own = Outer(orbitals, prep.mesh), orbitals.pad(p) / n_k
        v_xc = field.v_xc()
        outer.add(-1.0 * field.on(v_xc, orbitals), own, 0.0 * own)
        mine = _outer_slope(work, [*terms, exchange_term(energy, n_occ, p, n_line),
                                   *power_terms(energy, p, n_line + 1)], z, pulls, 4, outer, own, back)
        for stack in (z, pulls):
            stack.release()
        _internal_bands(work, back, slope)
        half = orbitals.rows * jnp.asarray(0.5 * own)[..., None]
        density = field.density(orbitals, half)
        # e_n itself follows H; so do the states, among themselves and with all others.
        chi_n = half + back.rotation(orbitals, outer.mixing) + _following(work, outer, back)
        slope.pairs.append((orbitals, chi_n))
        slope.local, slope.projector = slope.local + mine.local, slope.projector + mine.projector
        slope.xc = slope.xc - density
        prep.lap("carriers follow", chi_n)
    prep.receipt.update(
        carrier_depth_ev=[round(d * RYD_TO_EV, 3) for d in depth], carrier_rule_error=rule.error,
        n_line=n_line, n_near=len(rule.points))
    parts = dict(kohn_sham=float((own * orbitals.energy).sum()), xc=-float(density @ v_xc),
                 correlation=correlation)
    return parts, slope


def _joined(a: Stack, b: Stack) -> Stack:
    out = Stack(a.prep, a.n + b.n)
    for rows in a.prep.groups:
        for i in range(out.n):
            out.put(i, rows, a.get(i, rows) if i < a.n else b.get(i - a.n, rows))
    return out
