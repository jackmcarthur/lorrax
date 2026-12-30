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

from dataclasses import dataclass, is_dataclass, replace
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import collectives, timing
from common.log import get_logger
from common.units import RYD_TO_EV

from .. import band_tail_algebra as algebra
from ..degen_average import TOL_DEGENERACY_RY
from . import matrices, quadrature
from .active import follow, rotated
from .bands import (
    Backward, Outer, StoredBands, _real_gamma_gauge_compatible, carrier_terms, exchange_term,
    power_terms, response_terms)
from .closure import Closure
from .head import Cell
from .kernel import Kernel
from .meanfield import MeanField, Slope, conjugate_gradients, dots, head_wanted
from .planewaves import (
    _embed_rows_local_program, _energy_diff_program, _slice_rows_local_program, combine, everywhere, overlaps,
    row_products)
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
           freq_tol_override: float | None = None) -> "Workspace":
        max_depth = (
            float(max_depth_override)
            if max_depth_override is not None
            else (max(_weights(prep)[1]) if prep.carriers is not None else 0.0)
        )
        has_car = (prep.carriers is not None) or (max_depth_override is not None and float(max_depth_override) > 0.0)
        deep = has_car and max_depth > quadrature.REACH * prep.gap
        if n_nu <= 0:
            freq_tol = (
                float(freq_tol_override)
                if freq_tol_override is not None
                else quadrature.frequency_tolerance(prep.gap, has_carriers=has_car, max_depth=max_depth)
            )
        else:
            freq_tol = None
        rule = quadrature.shared(lambda: quadrature.response_rule(
            prep.gap, float(np.ptp(prep.energy)), n_nu, deep=deep, freq_tol=freq_tol))
        if rule.frequency_error > 1.0e-2:
            log.warning(
                f"forces: {len(rule.nu)} frequencies integrate a pair of transitions at the gap of "
                f"{prep.gap * RYD_TO_EV:.3f} eV with an error of {rule.frequency_error:.0e}; raise "
                "force_frequencies.")
        with timing.section("forces.stored", announce=True, label="Forces: orbitals and stored bands"):
            stored = StoredBands(prep) if kernel is None else StoredBands(prep, kernel=kernel)
            field = MeanField(prep, stored)
            closure = Closure(prep, field.setup, stored.spheres, field=field)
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


def _screen(work: Workspace, chi: Stack, c, line: Stack | None = None, c_line=None, rule=None,
            pairs: Stack | None = None, cell: Cell | None = None, *,
            both: bool = False, cell_rpa: Cell | None = None,
            dual_info: dict | None = None) -> tuple:
    """Screening pass for RPA, carriers, or both together (``both=True``).

    Returns ``(energy, z, z_line, pulls)`` when ``both=False``, or
    ``((energy_rpa, z_rpa, pulls_rpa), (energy_car, z_chi_car, z_line, pulls_car))`` when ``both=True``,
    reusing ``carrier_pull`` (scaled by ``g_s``) for RPA's occupied-state tail pull and adding Gamma-cell
    head cotangents strictly to RPA.
    """
    from common.host_spill import safe_delete
    prep, chi_rule = work.prep, work.rule
    n_nu, points = len(chi_rule.nu), () if rule is None else rule.points
    n_z, carriers = len(points), line is not None
    sets = 2 if carriers else 1
    edge = prep.levels.edge_ry
    units = dict(edge=edge, factor=2.0 * prep.g_s / edge)
    z = pulls = z_line = z_rpa = pulls_rpa = None
    sums, sums_head = {}, {}
    energy, energy_rpa = np.zeros(3), np.zeros(3)
    held = 3 if both else (2 if carriers else 1)
    ops_face = algebra.face_ops(prep.mesh)
    stats_prog = algebra.trial_stats_program(prep.mesh) if both else None
    kept_all = np.zeros(prep.n_q, dtype=np.float64)

    def samples(on, rows):
        return chi.mixed(c[on], rows), line.mixed(c_line[on], rows) if carriers else None

    def back(on, rows, k_bar, s):
        z.add(2.0 * prep.g_s * c[on], rows, k_bar)
        k_bar.clear()                                               # before the samples of the next block come
        if carriers:
            z_line.add(c_line[on], rows, s)
            s.clear()

    def _acc_inplace(target: dict, keys, parts) -> None:
        for r, x in zip(keys, parts):
            if r in target:
                prev = target[r]
                target[r] = ops_face.lin((1.0, prev), (1.0, x), donate_first=True)
                safe_delete(x)
            else:
                target[r] = x

    def add(i, parts):
        _acc_inplace(sums, (*range(4 * i, 4 * i + 4), 4 * sets + i), parts)

    def add_head(parts):
        _acc_inplace(sums_head, range(len(parts)), parts)

    def blocks(n, rows, n_held, *, dual: bool = False):
        if dual:
            try:
                chunks = prep.blocks(n, rows, n_held, both=True)
            except TypeError:
                chunks = prep.blocks(n, rows, n_held)
        else:
            chunks = prep.blocks(n, rows, n_held)
        for on in chunks:
            while len(on) == 1 and (sums or sums_head):             # the room is short: they wait on the host
                if sums:
                    r, x = sums.popitem()
                    prev = pulls.get(r, rows)
                    pulls.put(r, rows, ops_face.lin((1.0, prev), (1.0, x), donate_first=True))
                    safe_delete(x)
                else:
                    r, x = sums_head.popitem()
                    prev = pulls_rpa.get(r, rows)
                    pulls_rpa.put(r, rows, ops_face.lin((1.0, prev), (1.0, x), donate_first=True))
                    safe_delete(x)
            yield on

    def wings(which_cell, i, rows, active):
        return which_cell.operands(i, rows) if active and which_cell.row in rows else ([], (), {})

    def one_group(rows):                                            # its matrices go before the next one starts
        q_weight = prep.q_weight[rows.start:rows.stop]
        h = prep.frame.get(0, rows)
        h_args = [h, ops_face.adj(h)]
        h_kw = {"with_h_dag": True}

        def moments(i):
            return [stack.get(4 * i + k, rows) for stack in (prep.closure, prep.stored) for k in range(4)]

        tail = prep.run(matrices.tail_stage, [*moments(0), *h_args], **units, **h_kw)
        trial, t0, occupied = tail["trial"], tail["t"], tail["occupied"]
        # Exact kept mask from omitted_moments (immune to GPU FMA residual on dropped tails).
        kept = np.asarray(jax.device_get(tail["kept"]), dtype=np.float64).reshape(-1)
        kept_all[rows.start:rows.stop] = kept
        mine = prep.run(matrices.carrier_stage, [*moments(1), *h_args, *t0], edge=edge, **h_kw) if carriers else ()
        if carriers and not np.all(kept > 0.0):
            mine_ids = [id(a) for a in mine]
            mine = [ops_face.lin((kept, a), donate_first=(mine_ids.count(id(a)) == 1)) for a in mine]
        freq_cell = cell_rpa if both else cell
        has_freq_cell = freq_cell is not None and freq_cell.logarithm and freq_cell.row in rows
        is_whole_grp = len(rows) > 1 and algebra.group_width(len(rows), prep.n_mu, prep.mesh) > 1
        stream_both = bool(both and not is_whole_grp)
        skip_k_bar_rpa = bool(stream_both and not has_freq_cell)

        def _pull_sink(kind: str, parts) -> None:
            if kind == "head":
                add_head(parts)
            elif kind == "pull_car":
                add(0, parts)
            elif kind == "carrier_pull":
                add(1, parts)

        def _value_sink(car_val, rpa_val) -> None:
            by_q_car, by_q_rpa = (np.asarray(v) for v in stats_prog(car_val, rpa_val))
            energy_rpa[0] += float(q_weight @ by_q_rpa.sum(axis=1))
            energy[0] += float(q_weight @ by_q_car.sum(axis=1))

        for on in blocks(n_nu, rows, held, dual=both):
            x, lines = samples(on, rows)
            k_bar, s, k_bar_rpa = [], [], []
            for i in on:
                extra, tables, options = wings(freq_cell, i, rows, has_freq_cell)
                stage = matrices.frequency_stage_both if both else matrices.frequency_stage
                stage_kw = {}
                if stream_both:
                    stage_kw["pull_sink"] = _pull_sink
                    stage_kw["value_sink"] = _value_sink
                    stage_kw["skip_k_bar_rpa"] = skip_k_bar_rpa
                out = prep.run(stage, [
                    x.pop(0), *h_args, *trial, *occupied, *((lines.pop(0), *mine) if carriers else ()), *extra],
                    *tables, nu=float(chi_rule.nu[i]), weight=float(chi_rule.weight[i]), g_s=prep.g_s,
                    symmetrize_pull=False, hermitian_moments=True, **units, **options, **h_kw, **stage_kw)
                if both:
                    if extra:
                        energy_rpa[2] += freq_cell.take(i, rows, out)
                        if "head_pull" in out:
                            add_head(out["head_pull"])
                    if "rpa_value" in out:
                        by_q_car, by_q_rpa = (np.asarray(v) for v in stats_prog(out["car_value"], out["rpa_value"]))
                        energy_rpa[0] += float(q_weight @ by_q_rpa.sum(axis=1))
                        energy[0] += float(q_weight @ by_q_car.sum(axis=1))
                    if "k_bar_rpa" in out:
                        k_bar_rpa.append(out["k_bar_rpa"])
                    k_bar.append(out["k_bar_car"])
                    s.append(out["s"])
                    if "pull_car" in out:
                        add(0, out["pull_car"])
                    if "carrier_pull" in out:
                        add(1, out["carrier_pull"])
                else:
                    energy[2] += freq_cell.take(i, rows, out) if extra else 0.0
                    by_q = (algebra.column_sums if carriers else algebra.diagonal)(out["value"], prep.mesh)
                    energy[0] += float(q_weight @ by_q.sum(axis=1))
                    k_bar.append(out["k_bar"])
                    add(0, out["pull"])
                    if carriers:
                        s.append(out["s"])
                        add(1, out["carrier_pull"])
                del out
            if both:
                if skip_k_bar_rpa:
                    z_rpa.add(-2.0 * prep.g_s * chi_rule.weight[on, None] * chi_rule.c[on], rows, s)
                else:
                    z_rpa.add(2.0 * prep.g_s * chi_rule.c[on], rows, k_bar_rpa)
                    k_bar_rpa.clear()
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
                _acc_inplace(sums, (4 * sets,), (out["static_pull"],))
                del out
            back(both_idx, rows, k_bar, s)
        extra, tables, options = wings(cell, 0, rows, cell is not None and not cell.logarithm)
        if pairs is not None or extra:
            static = np.pad(chi_rule.static, (0, c.shape[1] - len(chi_rule.static)))[None]
            out = prep.run(matrices.frequency_stage, [
                *chi.mixed(static, rows), *h_args, *trial, *occupied, *([] if pairs is None else [pairs.get(0, rows)]),
                *extra], *tables, nu=0.0, weight=0.0, g_s=prep.g_s, symmetrize_pull=False,
                hermitian_moments=True, **units, **options, **h_kw)
            if pairs is not None:
                energy[1] += float(q_weight @ algebra.column_sums(out["value"], prep.mesh).sum(axis=1))
            energy[2] += cell.take(0, rows, out) if extra else 0.0
            add(0, out["pull"])
            z.add(2.0 * prep.g_s * static, rows, [out["k_bar"]])
            del out
        h_args.clear()
        del h
        w_occ = np.zeros(prep.n_q)
        w_occ[rows.start:rows.stop] = q_weight * kept
        closed_own = None
        # Mask BOTH RPA (i == 0) AND carrier tail (i == 1) by kept so dropped q-points never leak regularizer pulls.
        for i in range(sets):
            part = [pulls.get(r, rows) + sums.pop(r, 0.0) for r in (*range(4 * i, 4 * i + 4), 4 * sets + i)]
            closed = prep.run(matrices.closing_stage, [*part, *t0])
            del part
            for kappa, m in enumerate(closed):
                pulls.put(4 * i + kappa, rows, m, w_occ * edge**-kappa)
            if both and i == 1:
                closed_own = closed
        if both:
            if has_freq_cell:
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
        if both:
            z_rpa, pulls_rpa = Stack(prep, chi_rule.c.shape[1]), Stack(prep, 5)
        z, pulls = Stack(prep, c.shape[1]), Stack(prep, 5 * sets)    # the static values in the last rows
        z_line = Stack(prep, c_line.shape[1] + 1 + N_POWERS) if carriers else None
        for rows in prep.groups:
            one_group(rows)
        if not (np.isfinite(energy).all() and (not both or np.isfinite(energy_rpa).all())):
            raise ValueError(
                "GATE forces_finite: got: an energy that is not finite; want: 1 + K positive definite and "
                "moments of the omitted bands that belong to a positive measure; why: the stored bands are "
                "subtracted from a closure, and an error of the interpolation exceeds what is left; fix: more "
                "interpolation points, or raise number_bands.")
    except BaseException:
        _release(z, z_line, pulls, z_rpa, pulls_rpa)
        raise
    prep.receipt["tail_kept_mask"] = kept_all.copy()
    if dual_info is not None:
        dual_info["kept"] = kept_all
        dual_info["cell_row"] = (
            int(cell_rpa.row) if (both and cell_rpa is not None and cell_rpa.logarithm) else None
        )
    if both:
        return (energy_rpa, z_rpa, pulls_rpa), (energy, z, z_line, pulls)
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
    from distrib_la import adjoint_face
    mesh, orbitals = work.prep.mesh, outer.orbitals
    work.field.rest()
    back.add(terms, z, outer, capture_y=capture_y)
    if release_z and z is not None:
        z.release()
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
                 *power_terms(prep.energy - getattr(prep, "shift", 0.0), filled, n),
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


def _real_gamma_cg_partner(work: Workspace, *probe_rows):
    """Return on-device ``partner`` if CG projection can run exactly in float64 ``bands.split``."""
    from common.host_spill import safe_delete
    from .bands import is_real_gamma_rows
    stored, field, mesh = work.stored, work.field, work.prep.mesh
    bands = stored.bands
    if not (
        getattr(stored, "real_gamma", False)
        and getattr(bands, "split", None) is not None
        and not jnp.iscomplexobj(bands.split)
        and getattr(field, "_real_gamma", False)
        and not jnp.iscomplexobj(getattr(field, "v_ks", 0.0))
        and getattr(getattr(stored, "spheres", None), "partner", None) is not None
    ):
        return None
    owned = getattr(stored, "opposite", None) is None
    partner = stored.opposite[0] if not owned else everywhere(stored.spheres.partner, mesh)
    try:
        if all(is_real_gamma_rows(r, partner, mesh) for r in probe_rows):
            return partner
    except BaseException:
        if owned:
            safe_delete(partner)
        raise
    if owned:
        safe_delete(partner)
    return None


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
    # Snap degenerate empty multiplets so partners within TOL_DEGENERACY_RY never split across e_border.
    cand = np.flatnonzero(live & (place >= work.prep.n_occ))
    if cand.size > 1:
        for ik in range(len(energy)):
            order_k = cand[np.argsort(energy[ik, cand], kind="mergesort")]
            e_k = energy[ik, order_k]
            lo = 0
            while lo < len(order_k):
                hi = lo + 1
                while hi < len(order_k) and abs(float(e_k[hi]) - float(e_k[hi - 1])) <= TOL_DEGENERACY_RY:
                    hi += 1
                if hi - lo > 1:
                    grp = order_k[lo:hi]
                    if np.any(low[ik, grp]) and not np.all(low[ik, grp]):
                        low[ik, grp] = False
                lo = hi
    if not np.any(low):
        slope.rhs = slope.rhs + back.outside(back.final)
        slope.pairs.append((bands, jnp.zeros_like(bands.rows)))
        work.prep.receipt.setdefault("steps_border", []).append(0)
        work.prep.receipt.setdefault("border_residuals", []).append(0.0)
        return
    room = memory.room_or_none(bucketed=True)
    if room is None:
        room = getattr(work.prep, "device_budget", None)
    rg_partner = _real_gamma_cg_partner(work, back.final, back.open)
    rg_partner_owned = (
        rg_partner is not None
        and (getattr(work.stored, "opposite", None) is None or rg_partner is not work.stored.opposite[0])
    )
    mir_bands = None
    cg_stats: dict = {}
    try:
        mir_bands = _maybe_mirror_rows(bands.split if rg_partner is not None else bands.rows, mesh, room)
        out_kw = {"mirrored_basis": mir_bands, "real_gamma_partner": rg_partner}
        slope.rhs = slope.rhs + back.outside(back.final, **out_kw)
        ranks = int(mesh.size)
        n_k, nb_pad, n_g = len(energy), int(bands.rows.shape[1]), int(bands.rows.shape[2])
        l_tot = nb_pad // ranks
        active_j = np.any(low.reshape(n_k, ranks, l_tot), axis=(0, 1))
        nz = np.flatnonzero(active_j)
        j_lo, j_hi = int(nz[0]), int(nz[-1]) + 1
        k_act = j_hi - j_lo
        use_active_slice = (
            0 < k_act <= 0.80 * l_tot
            and n_k * (l_tot - k_act) * n_g >= _ACTIVE_CG_MIN_SAVED_ELEMS
        )
        if use_active_slice:
            j_lo_dev = everywhere(np.int32(j_lo), mesh)
            open_act = _slice_rows_local_program(mesh, k_act)(back.open, j_lo_dev)
            low_act = low.reshape(n_k, ranks, l_tot)[:, :, j_lo:j_hi].reshape(n_k, ranks * k_act)
            e_act = energy.reshape(n_k, ranks, l_tot)[:, :, j_lo:j_hi].reshape(n_k, ranks * k_act)
            bands_act = replace(bands, rows=open_act, points=None, energy=e_act, split=None, order=None)
            try:
                chi_act, steps = conjugate_gradients(
                    lambda x: back.outside(work.field.shifted(x, bands_act), **out_kw),
                    -1.0 * back.outside(
                        open_act * everywhere((low_act * 1.0)[..., None], mesh), **out_kw,
                    ),
                    lambda r: back.outside(r * work.field.short_waves, **out_kw), mesh,
                    what="mixing of the empty bands with the omitted ones", stats=cg_stats)
                try:
                    chi = _embed_rows_local_program(mesh, l_tot)(chi_act, j_lo_dev)
                finally:
                    safe_delete(chi_act)
            finally:
                safe_delete(open_act)
        else:
            chi, steps = conjugate_gradients(
                lambda x: back.outside(work.field.shifted(x, bands), **out_kw),
                -1.0 * back.outside(back.open * everywhere((low * 1.0)[..., None], mesh), **out_kw),
                lambda r: back.outside(r * work.field.short_waves, **out_kw), mesh,
                what="mixing of the empty bands with the omitted ones", stats=cg_stats)
    finally:
        if mir_bands is not None:
            safe_delete(mir_bands)
        if rg_partner_owned:
            safe_delete(rg_partner)
    slope.pairs.append((bands, chi))
    work.prep.receipt.setdefault("steps_border", []).append(steps)
    work.prep.receipt.setdefault("border_residuals", []).append(float(cg_stats.get("final_rel_residual", 0.0)))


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
        work.prep.lap("border mixing", slope.rhs, slope.pairs[-1][1])
    finally:
        _release(z, pulls)
    return e_c + around, slope


def rpa_correlation(work: Workspace) -> tuple:
    """``E_c`` (Ry per cell) and its slope.

    With ``head_correction = full`` it has the cell around Gamma, and with it the finite part of ``E_x`` there.
    """
    z = pulls = None
    with timing.section("forces.rpa", announce=True, label="Forces: RPA correlation"):
        try:
            cell = Cell(work, work.rule.nu, work.rule.weight) if head_wanted(work.prep.config) else None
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
    try:
        if hasattr(stored, "acquire_mirrored_fields") and getattr(stored, "_mirrored_fields", None) is None:
            own_cache = True
            stored.acquire_mirrored_fields()
        if (
            not jnp.iscomplexobj(half)
            and getattr(stored, "opposite", None) is not None
            and getattr(occupied, "split", None) is not None
        ):
            room = memory.room_or_none(bucketed=True)
            if room is None:
                room = getattr(prep, "device_budget", None)
            mir_occ = _maybe_mirror_rows(occupied.split, prep.mesh, room)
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
    energy = 0.5 * per_k * float(dots(prep.mesh, (occupied.rows, y * live))[0])
    prep.lap("exact exchange")
    prep.receipt["start_ev"] = float(np.sum(density * field.missing)) * RYD_TO_EV
    return energy, Slope(rhs=per_k_live * (y - field.on(field.replaced(), occupied)),
                         core=0.0 if field.nlcc else -v_xc * field.volume_element, start=density)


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
    a = overlaps(bands.rows, outer.open, mesh)
    place = bands.band_indices
    others = bands.live & ~((place >= own.first) & (place < own.first + own.count))
    a = _energy_diff_program(mesh, "denominator")(a, *(everywhere(x, mesh) for x in (bands.energy, own.energy, others)))
    chi = combine(collectives.transpose_xy(a, mesh), bands.rows, mesh)
    room = memory.room_or_none(bucketed=True)
    if room is None:
        room = getattr(work.prep, "device_budget", None)
    rg_partner = _real_gamma_cg_partner(work, outer.open)
    rg_partner_owned = (
        rg_partner is not None
        and (getattr(stored, "opposite", None) is None or rg_partner is not stored.opposite[0])
    )
    mir_bands = None
    cg_stats: dict = {}
    try:
        mir_bands = _maybe_mirror_rows(bands.split if rg_partner is not None else bands.rows, mesh, room)
        out_kw = {"mirrored_basis": mir_bands, "real_gamma_partner": rg_partner}
        above, steps = conjugate_gradients(
            lambda x: back.outside(work.field.shifted(x, own), **out_kw),
            -1.0 * back.outside(outer.open, **out_kw),
            lambda r: back.outside(r * work.field.short_waves, **out_kw), mesh,
            what="mixing of the carriers with bands above the stored ones", stats=cg_stats)
    finally:
        if mir_bands is not None:
            safe_delete(mir_bands)
        if rg_partner_owned:
            safe_delete(rg_partner)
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
            if gauge is not None and not _real_gamma_gauge_compatible(
                energy, int(energy.shape[1]), n_occ, carriers=prep.carriers, kernel=kernel,
            ):
                gauge = None
            if gauge is not None:
                first, stop = gauge.expand_window(first, stop)
                if kernel is not None and getattr(kernel, "gauge_m", None) is None:
                    kernel = kernel.rotated(gauge)
            orbitals = (
                stored.load(first, stop, use_gauge=False)
                if (gauge is None and getattr(stored, "gauge", None) is not None)
                else stored.load(first, stop)
            )
        else:
            win = states.window(stored)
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
                work, kernel, states, outer, terms, z, pulls, 4, n_line + 1, back,
                _SAME_ORBITALS, captured_y, window=win)
            # Free window points/split once follow consumes them; keep rows alive for slope.pairs -> MeanField.force().
            safe_delete(getattr(win, "points", None), getattr(win, "split", None))
            win_ret = replace(win, points=None, split=None) if is_dataclass(win) else win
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
        work.prep.lap("border mixing", slope.rhs, slope.pairs[-1][1])
        half = orbitals.rows * everywhere(np.asarray(0.5 * own)[..., None], prep.mesh)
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
            safe_delete(getattr(win, "rows", None), getattr(win, "points", None), getattr(win, "split", None))
        if win_ret is not None:
            safe_delete(getattr(win_ret, "rows", None))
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


def _receipt_diag_snapshot(receipt: dict) -> tuple[int, int, int, int]:
    above = receipt.get("steps_above")
    n_above = len(above) if isinstance(above, (list, tuple)) else (1 if "steps_above" in receipt else 0)
    return (
        len(receipt.get("response_steps", ())),
        len(receipt.get("steps_border", ())),
        len(receipt.get("closure_error", ())),
        n_above,
    )


def rpa_and_carrier_energies(work: Workspace, *, broadening: float, kernel: Kernel | None = None,
                             diag_slices: dict | None = None) -> tuple:
    """``((e_c, slope_rpa), (parts_car, slope_car))`` sharing K, S, and band tail once per frequency."""
    prep = work.prep
    with timing.section("forces.both", announce=True, label="Forces: RPA correlation and carriers"):
        t_shared0 = time.monotonic()
        rule, waves, c, chi, near, terms, line, pairs, cell_car, p, depth, held = _prepare_carriers(
            work, broadening, kernel)
        z_rpa = pulls_rpa = z_chi = z_line = pulls_car = None
        try:
            dual_info: dict = {}
            try:
                cell_rpa = Cell(work, work.rule.nu, work.rule.weight) if head_wanted(prep.config) else None
                with prep.fields_aside():
                    (energy_rpa, z_rpa, pulls_rpa), (energy_car, z_chi, z_line, pulls_car) = _screen(
                        work, chi, c, line, rule.c, rule, pairs, cell_car,
                        both=True, cell_rpa=cell_rpa, dual_info=dual_info)
                prep.lap("determinants and screening of the carriers")
            finally:
                _release(near, line, pairs)
            _check_kernel_screening(energy_car[1], kernel)
            t_shared_s = time.monotonic() - t_shared0
            if (
                hasattr(work.closure, "register_dual_reuse")
                and getattr(prep, "_atoms_set0", None) is getattr(prep, "_atoms_set1", None)
            ):
                kept = dual_info.get("kept")
                cell_row = dual_info.get("cell_row")
                if kept is not None:
                    if not np.any(kept > 0.0):
                        work.closure.register_dual_reuse(
                            pulls_car, 4, pulls_rpa, 0, scale=0.0, delta_qs=())
                    else:
                        # Both pulls_car[4..7] and pulls_rpa[0..3] are identically 0 where kept == 0;
                        # only Gamma (cell_row) carries an additional head-pull delta.
                        delta_qs = (cell_row,) if (cell_row is not None and kept[cell_row] > 0.0) else ()
                        if len(delta_qs) < prep.n_q:
                            work.closure.register_dual_reuse(
                                pulls_car, 4, pulls_rpa, 0,
                                scale=float(prep.g_s), delta_qs=delta_qs,
                            )
            rpa_before = _receipt_diag_snapshot(prep.receipt)
            t_rpa0 = time.monotonic()
            rpa_out = _finish_rpa(work, energy_rpa, z_rpa, pulls_rpa, cell_rpa, lap_screen=False)
            z_rpa = pulls_rpa = None
            t_rpa_s = time.monotonic() - t_rpa0
            rpa_after = _receipt_diag_snapshot(prep.receipt)
            car_before = rpa_after
            t_car0 = time.monotonic()
            car_out = _finish_carriers(
                work, energy_car, z_chi, z_line, pulls_car,
                rule=rule, waves=waves, terms=terms, p=p, depth=depth, held=held, kernel=kernel, cell=cell_car)
            z_chi = z_line = pulls_car = None
            t_car_s = time.monotonic() - t_car0
            car_after = _receipt_diag_snapshot(prep.receipt)
            if diag_slices is not None:
                diag_slices["shared_wall_s"] = t_shared_s
                diag_slices["rpa"] = (rpa_before, rpa_after, t_rpa_s)
                diag_slices["car"] = (car_before, car_after, t_car_s)
        finally:
            if hasattr(work.closure, "clear_dual_reuse"):
                work.closure.clear_dual_reuse()
            _release(z_rpa, pulls_rpa, z_chi, z_line, pulls_car)
    return rpa_out, car_out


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


def rpa_forces(work: Workspace, *, symmetrize: bool = True, return_parts: bool = False) -> tuple:
    """Evaluate RPA ground-state gradients ``(e_c, e_x, grad_total, grad_corr, grad_ex[, parts])``."""
    e_c, rpa_slope = rpa_correlation(work)
    corr_res = _eval_field_force(work.field, rpa_slope, symmetrize=symmetrize, return_parts=return_parts)
    del rpa_slope
    e_x, ex_slope = exchange_minus_xc(work)
    ex_res = _eval_field_force(work.field, ex_slope, symmetrize=symmetrize, return_parts=return_parts)
    del ex_slope
    if return_parts:
        g_corr, p_corr = corr_res
        g_ex, p_ex = ex_res
        parts = {k: p_corr[k] + p_ex[k] for k in p_corr if k in p_ex}
        return e_c, e_x, g_corr + g_ex, g_corr, g_ex, parts
    return e_c, e_x, corr_res + ex_res, corr_res, ex_res


def carrier_forces(work: Workspace, *, broadening: float, kernel: Kernel | None = None,
                   symmetrize: bool = False, return_parts: bool = False) -> tuple:
    """Evaluate carrier/exciton energy parts and gradient ``(energy_parts, grad[, force_parts])``."""
    en_parts, car_slope = carrier_energy(work, broadening=broadening, kernel=kernel)
    res = _eval_field_force(work.field, car_slope, symmetrize=symmetrize, return_parts=return_parts)
    if return_parts:
        return en_parts, res[0], res[1]
    return en_parts, res


def rpa_and_carrier_forces(work: Workspace, *, broadening: float, kernel: Kernel | None = None,
                           symmetrize_rpa: bool = True, symmetrize_carriers: bool = False,
                           return_parts: bool = False) -> tuple:
    """Dual RPA + carrier gradients sharing K, S, and band tail once per frequency."""
    (e_c, rpa_slope), (en_parts, car_slope) = rpa_and_carrier_energies(
        work, broadening=broadening, kernel=kernel)
    corr_res = _eval_field_force(work.field, rpa_slope, symmetrize=symmetrize_rpa, return_parts=return_parts)
    del rpa_slope
    e_x, ex_slope = exchange_minus_xc(work)
    ex_res = _eval_field_force(work.field, ex_slope, symmetrize=symmetrize_rpa, return_parts=return_parts)
    del ex_slope
    car_res = _eval_field_force(work.field, car_slope, symmetrize=symmetrize_carriers, return_parts=return_parts)
    del car_slope
    if return_parts:
        g_corr, p_corr = corr_res
        g_ex, p_ex = ex_res
        rpa_parts = {k: p_corr[k] + p_ex[k] for k in p_corr if k in p_ex}
        return (e_c, e_x, g_corr + g_ex, g_corr, g_ex, rpa_parts), (en_parts, car_res[0], car_res[1])
    return (e_c, e_x, corr_res + ex_res, corr_res, ex_res), (en_parts, car_res)

