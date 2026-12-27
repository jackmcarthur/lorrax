"""RPA correlation energy from the stored bands and the closed tail; keeps what the forces need."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import collectives, timing
from common.log import get_logger
from common.units import RYD_TO_EV

from . import band_tail as bt, band_tail_algebra as algebra
from .band_tail_crystal import build_crystal, read_levels
from .rpa_algebra import N_POWERS, energy_stage, make_rule

log = get_logger(__name__)

#: Complex matrices one q occupies at most in :func:`gw.rpa_algebra.energy_stage`.
_MATRICES_PER_Q = 160


@dataclass
class RpaEnergy:
    """The energy and, for its derivative, the weights of :func:`gw.rpa_algebra.energy_stage`."""

    energy_ry: float                    # per cell
    by_q: np.ndarray                    # (n_q,), without the weight of q
    q_weight: np.ndarray                # size of the star over N_q
    q_full: np.ndarray                  # number of each q in the full zone
    rule: object
    levels: object
    crystal: object = None
    potentials: object = None
    fields: list = field(default_factory=list)      # (rows of F on the host, paired) per q
    pull: list = field(default_factory=list)        # per q: the four matrices of the closure
    #: ``families[name][channel]``: a store ``(n_q, mu, nu)`` of ``h X^+`` per exponential and power,
    #: or None (:mod:`gw.rpa_algebra`).
    families: dict = field(default_factory=dict)
    receipt: dict = field(default_factory=dict)


def _stored(wfns, meta, config, levels, rule, qids, mesh_xy) -> tuple:
    """Stores of the powers (row ``p n_q + iq``) and of the exponentials (``j n_q + iq``)."""
    from ._bank_moments import stored_band_products
    from ._bank_quadrature import response_weights
    from .response_bank import _bank_execution
    powers = bt._stored_moments(wfns, meta, config, levels, qids, mesh_xy)
    energy, f, u, _, _ = response_weights(wfns, meta)
    x, n_q, n_tau = energy - levels.top_ry, len(qids), len(rule.tau)
    store = bt.matrix_store(n_tau * n_q, int(meta.mu_basis.n_packed), mesh_xy, waits=True)
    receipt = dict(seconds={}, memory=[], compiled=[])
    execute = _bank_execution(meta, mesh_xy, receipt, config)
    for j0 in range(0, n_tau, 4):
        tau = rule.tau[j0:j0 + 4, None, None]
        out = stored_band_products(
            wfns, meta, np.where(f > 0, f * np.exp(np.minimum(x, 0.0) * tau), 0.0),
            np.where(u > 0, u * np.exp(-np.maximum(x, 0.0) * tau), 0.0),
            mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids), execute=execute)
        for i in range(len(tau)):
            store.put_device((j0 + i) * n_q, out[i])
        out.delete()
    return powers, store


def rpa_energy(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy, n_nu: int = 16,
               tail: bool = True, derivative: bool = False) -> RpaEnergy:
    """``E_c`` per cell.  With ``derivative`` the result carries all weights of ``dE_c``."""
    from common.q_store import slice_q_span
    from symmetry_maps import QirrOperator
    from .v_source import VSource
    started = time.monotonic()
    op, qids = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
    n_q, n = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
    levels = read_levels(wfns, wfn, meta, n_external=0)
    band = levels.band_energy[:, :levels.n_stored]
    n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
    rule = make_rule(float(band[:, n_occ:].min()) - levels.top_ry,
                     float(band.max() - band.min()), n_nu=n_nu)
    receipt = dict(seconds={}, n_tau=len(rule.tau), rule_error=rule.error,
                   edge_ev=levels.edge_ry * RYD_TO_EV)
    lap = bt.Laps(receipt["seconds"])
    out = RpaEnergy(0.0, np.zeros(n_q), np.asarray(op.star_sizes(), float) / int(sym.nk_tot),
                    qids, rule, levels, receipt=receipt)
    with timing.section("rpa.orbitals", announce=True, label="RPA: orbital tables"):
        crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt)
        lap("orbital tables")
    meta.tangential_capacity.live_stages = ()
    with timing.section("rpa.stored", announce=True, label="RPA: stored bands"):
        powers, exponentials = _stored(wfns, meta, config, levels, rule, qids, mesh_xy)
        lap("stored bands")
    fields = bt.Potentials(crystal, op, wfn, meta, config, zeta_source=zeta_source,
                           mesh_xy=mesh_xy)
    coulomb, fit = VSource.of(V_q, mesh_xy=mesh_xy).store, partial(algebra.in_field, mesh=mesh_xy)
    from common.stage_plan import choose_q_batch_width
    from lxkit import memory
    width = choose_q_batch_width(n_q, n, mesh_xy, 0.8 * memory.run().get("budget", 32 << 30),
                                 matrices_per_q=_MATRICES_PER_Q)
    whole = width > 1
    if derivative:
        n_c = len(rule.tau) + N_POWERS
        out.pull = [None] * n_q
        out.families = {name: [None] * n_c for name in ("main", "first", "second")}
    with timing.section("rpa.energy", announce=True, label="RPA: closure and determinants"):
        for q0 in range(0, n_q, width):
            rows = range(q0, min(q0 + width, n_q))
            v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh_xy)
            fixed = [fields.fixed(iq) and bool(r)
                     for iq, r in zip(rows, algebra.real_matrices(v, mesh_xy, bt._REAL_TOL))]
            real = all(fixed)
            frame = algebra.run_stage(algebra.frame_stage, mesh_xy, [fit(v, real=real)],
                                      whole=whole)
            h, h_inv, parts = frame["h"], frame["h_inv"], []
            lap("Coulomb frame", h, h_inv)
            for i, iq in enumerate(rows):
                f, waves, paired, _ = fields.make(iq, slice_q_span(h_inv, i, 1, mesh_xy),
                                                  real=fixed[i])
                if tail:
                    parts.append(fields.closure(f, waves, paired))
                real = real and paired
                if derivative:
                    out.fields.append((collectives.spill_to_host(f), paired))
                else:
                    f.delete()
            lap("closure moments", *parts)
            get = partial(_rows, rows=rows, n_q=n_q, fit=partial(fit, real=real))
            operands = [*(algebra.by_moment(parts, mesh_xy, real=real) if tail else []),
                        *get(powers, N_POWERS), *get(exponentials, len(rule.tau)),
                        fit(h, real=real)]
            del parts, v, frame, h_inv
            res = algebra.run_stage(
                energy_stage, mesh_xy, operands, whole=whole, edge=levels.edge_ry, rule=rule.key,
                g_s=2.0 / max(1, int(meta.nspinor_wfnfile)), tail=tail, n_tau=len(rule.tau),
                coupled=derivative)
            del operands, h
            by_q = algebra.diagonal(res["energy"], mesh_xy).sum(axis=1)
            if not np.isfinite(by_q).all():
                raise ValueError(
                    "GATE rpa_energy_finite: got: a response that is not positive; want: 1 + K "
                    "positive definite; why: ln det needs it; fix: raise number_bands or the "
                    "centroid count.")
            out.by_q[rows.start:rows.stop] = by_q
            lap("determinants")
            if derivative:
                _keep(out, res, rows, mesh_xy)
                lap("to the host")
            del res
    fields.close()
    powers.release()
    exponentials.release()
    out.energy_ry = float(out.q_weight @ out.by_q)
    if derivative:
        out.crystal, out.potentials = crystal, fields
    receipt["seconds"]["total energy"] = time.monotonic() - started
    log.info(f"  RPA correlation energy {out.energy_ry * RYD_TO_EV:.6f} eV per cell; "
             f"{levels.n_stored} bands, edge {receipt['edge_ev']:.1f} eV, {len(rule.nu)} "
             f"frequencies, {len(rule.tau)} times (error {rule.error:.1e})")
    return out


def _rows(store, count: int, *, rows, n_q: int, fit) -> list:
    return [fit(store.get_device(k * n_q + rows.start, k * n_q + rows.stop)) for k in range(count)]


def _keep(out: RpaEnergy, res: dict, rows, mesh_xy) -> None:
    """Weights of this group into host stores, with the weight of each q."""
    n_q, weight = len(out.by_q), out.q_weight[rows.start:rows.stop]
    scale = jnp.asarray(weight)[:, None, None]
    for name, family in out.families.items():
        for c, x in enumerate(res[name]):
            if x is None:
                continue
            if family[c] is None:
                family[c] = bt.matrix_store(n_q, int(x.shape[-1]), mesh_xy, waits=True)
            family[c].put_device(rows.start, algebra.in_field(x, mesh_xy, real=False) * scale)
    pull = [x * scale for x in res["pull"]]
    for i, iq in enumerate(rows):
        out.pull[iq] = (i, pull)
