"""RPA correlation energy from the stored bands and the closed tail; keeps what the forces need.

:class:`Preparation` holds everything that is built once per ground state: fields and closure
moments of every q, the stored bands' sums, frequencies and times.  :func:`rpa_energy` runs one
algebra stage over it.  The density-weighted self-energy (:mod:`gw.sigma_density`) runs another.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import time

import jax.numpy as jnp
import numpy as np

from common import collectives, timing
from common.log import get_logger
from common.units import RYD_TO_EV

from . import band_tail as bt, band_tail_algebra as algebra
from .band_tail_crystal import build_crystal, read_levels
from .rpa_algebra import N_POWERS, Later, energy_stage, make_rule

log = get_logger(__name__)

#: Above this error of the frequency integral a run says so.
_FREQUENCY_ERROR = 1.0e-2
#: Complex matrices one q occupies at most in an algebra stage.
_MATRICES_PER_Q = 160


class Preparation:
    """Fields, moments and stored-band sums of one ground state, between the stages on the host.

    ``keep_fields`` holds the rows of ``F``: derivatives need them again.
    """

    def __init__(self, wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy, n_nu: int = 16,
                 tail: bool = True, keep_fields: bool = False):
        from symmetry_maps import QirrOperator
        self.wfn, self.meta, self.mesh, self.tail = wfn, meta, mesh_xy, tail
        self.op, self.q_full = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
        self.n_q, self.n_mu = int(self.op.values.shape[0]), int(meta.mu_basis.n_packed)
        self.q_weight = np.asarray(self.op.star_sizes(), float) / int(sym.nk_tot)
        self.g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        self.levels = levels = read_levels(wfns, wfn, meta, n_external=0)
        band = levels.band_energy[:, :levels.n_stored]
        self.n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
        self.gap_ry = float(band[:, self.n_occ:].min()) - levels.top_ry
        if np.abs(levels.occupation[:, :self.n_occ] - 1.0).max() > 1e-6 or not self.gap_ry > 0.0:
            raise ValueError(
                f"GATE rpa_insulator: got: partly filled bands or a gap of "
                f"{self.gap_ry * RYD_TO_EV:.3f} eV; want: every band full or empty; why: the times "
                "resolve transitions from the gap up, and a Fermi surface moves with the atoms; "
                "fix: a system with a gap.")
        self.rule = make_rule(self.gap_ry, float(band.max() - band.min()), n_nu=n_nu)
        if self.rule.frequency_error > _FREQUENCY_ERROR:
            log.warning(
                f"RPA: {n_nu} frequencies integrate a pair of transitions at the gap of "
                f"{self.gap_ry * RYD_TO_EV:.3f} eV with an error of "
                f"{self.rule.frequency_error:.0e}; raise force_frequencies.")
        self.receipt = dict(seconds={}, n_tau=len(self.rule.tau), rule_error=self.rule.error,
                            frequency_error=self.rule.frequency_error,
                            edge_ev=levels.edge_ry * RYD_TO_EV)
        self.lap = bt.Laps(self.receipt["seconds"])
        with timing.section("rpa.orbitals", announce=True, label="RPA: orbital tables"):
            self.crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy,
                                         receipt=self.receipt)
            self.lap("orbital tables")
        meta.tangential_capacity.live_stages = ()
        with timing.section("rpa.stored", announce=True, label="RPA: stored bands"):
            self.powers, self.exponentials = _stored(wfns, meta, config, levels, self.rule,
                                                     self.q_full, mesh_xy)
            self.lap("stored bands")
        self.potentials = bt.Potentials(self.crystal, self.op, wfn, meta, config,
                                        zeta_source=zeta_source, mesh_xy=mesh_xy)
        self.fields, self.real = [], np.zeros(self.n_q, bool)
        self.h = self.store(self.n_q)
        self.closure = self.store(4 * self.n_q) if tail else None
        with timing.section("rpa.closure", announce=True, label="RPA: fields and closure moments"):
            self._fields(V_q, keep_fields)
        self.potentials.close()

    def store(self, n_rows: int):
        return bt.matrix_store(n_rows, self.n_mu, self.mesh, waits=True)

    def width_with(self, more: int) -> int:
        """How many q a stage takes that holds ``more`` matrices per q than the usual ones."""
        from common.stage_plan import choose_q_batch_width
        from lxkit import memory
        return choose_q_batch_width(
            self.n_q, self.n_mu, self.mesh, 0.8 * memory.run().get("budget", 32 << 30),
            matrices_per_q=_MATRICES_PER_Q + more)

    @property
    def width(self) -> int:
        """How many q one stage takes: whole matrices on every device, or one q on faces."""
        return self.width_with(0)

    def groups(self, more: int = 0) -> list:
        width = self.width_with(more)
        return [range(q0, min(q0 + width, self.n_q)) for q0 in range(0, self.n_q, width)]

    def _fields(self, V_q, keep: bool) -> None:
        from common.q_store import slice_q_span
        from .v_source import VSource
        mesh, fields = self.mesh, self.potentials
        coulomb = VSource.of(V_q, mesh_xy=mesh).store
        fit = partial(algebra.in_field, mesh=mesh)
        for rows in self.groups():
            v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh)
            fixed = [fields.fixed(iq) and bool(r)
                     for iq, r in zip(rows, algebra.real_matrices(v, mesh, bt._REAL_TOL))]
            real = all(fixed)
            frame = algebra.run_stage(algebra.frame_stage, mesh, [fit(v, real=real)],
                                      whole=self.width > 1)
            if not algebra.all_finite([frame["h"], frame["h_inv"]], mesh):
                raise ValueError(
                    "GATE rpa_coulomb: got: a Coulomb matrix between interpolation vectors that is "
                    "not positive; want: V_q = zeta^+ v zeta; why: the fields are normalized with "
                    "it; fix: rebuild zeta and V.")
            for i, iq in enumerate(rows):
                f, waves, paired, _ = fields.make(iq, slice_q_span(frame["h_inv"], i, 1, mesh),
                                                  real=fixed[i])
                if self.tail:
                    self.put_moments(self.closure, iq, fields.closure(f, waves, paired))
                self.real[iq] = real and paired
                if keep:
                    self.fields.append((collectives.spill_to_host(f), paired))
                else:
                    f.delete()
            self.h.put_device(rows.start, fit(frame["h"], real=False))
        self.lap("fields and closure moments")

    def put_moments(self, store, iq: int, moments) -> None:
        """``(count, mu, mu)`` of one q into rows ``kappa n_q + iq``."""
        for kappa, m in enumerate(algebra.by_moment([moments], self.mesh, real=False)):
            store.put_device(kappa * self.n_q + iq, m)

    def each(self, store, count: int, rows, *, first: int = 0, turned: bool = False) -> Later:
        """``count`` stacks of these q one by one, real where all of them are.

        ``turned``: of sums ``C + i S`` at complex times both ``C`` and ``S``, one after the other.
        """
        real, parts = bool(self.real[rows.start:rows.stop].all()), 2 if turned else 1

        def load(i):
            k = first + i // parts
            x = store.get_device(k * self.n_q + rows.start, k * self.n_q + rows.stop)
            return algebra.in_field(-1.0j * x if i % parts else x, self.mesh, real=real)
        return Later(count * parts, load)

    def rows(self, store, count: int, rows, *, first: int = 0) -> list:
        """All of :meth:`each` at once."""
        return list(self.each(store, count, rows, first=first))

    def operands(self, rows) -> list:
        """What :class:`gw.rpa_algebra.Response` consumes, without ``h``."""
        return [*(self.rows(self.closure, 4, rows) if self.tail else []),
                *self.rows(self.powers, N_POWERS, rows),
                *self.rows(self.exponentials, len(self.rule.tau), rows)]

    def keep(self, families: dict, result: dict, rows, *, weighted: bool = True) -> None:
        """Matrices of these q into host stores, with the weight of each q."""
        scale = jnp.asarray(self.q_weight[rows.start:rows.stop] if weighted else
                            np.ones(len(rows)))[:, None, None]
        for name, family in result.items():
            kept = families.setdefault(name, [None] * len(family))
            for c, x in enumerate(family):
                if x is None:
                    continue
                if kept[c] is None:
                    kept[c] = self.store(self.n_q)
                kept[c].put_device(rows.start, algebra.in_field(x, self.mesh, real=False) * scale)

    def run(self, stage, operands, *, more: int = 0, **static) -> dict:
        """``stage`` on one of the :meth:`groups` with the same ``more``."""
        return algebra.run_stage(stage, self.mesh, operands, whole=self.width_with(more) > 1,
                                 **static)

    def response_options(self) -> dict:
        return dict(g_s=self.g_s, edge=self.levels.edge_ry, rule=self.rule.key,
                    n_tau=len(self.rule.tau), tail=self.tail)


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


@dataclass
class RpaEnergy:
    """The energy and, for its derivative, the matrices of :func:`gw.rpa_algebra.energy_stage`."""

    energy_ry: float                    # per cell
    by_q: np.ndarray                    # (n_q,), without the weight of q
    preparation: Preparation
    #: ``families[name][channel]``: a store ``(n_q, mu, nu)``, or None: ``main``, ``first`` and
    #: ``second`` hold ``h X^+`` per exponential and power, ``pull`` the four closure matrices.
    families: dict = field(default_factory=dict)

    @property
    def receipt(self) -> dict:
        return self.preparation.receipt


def rpa_energy(preparation: Preparation, *, derivative: bool = False) -> RpaEnergy:
    """``E_c`` per cell.  With ``derivative`` (and ``keep_fields``) the result carries ``dE_c``."""
    prep, started = preparation, time.monotonic()
    out = RpaEnergy(0.0, np.zeros(prep.n_q), prep)
    with timing.section("rpa.energy", announce=True, label="RPA: determinants"):
        for rows in prep.groups():
            res = prep.run(energy_stage, prep.operands(rows) + prep.rows(prep.h, 1, rows),
                           coupled=derivative, **prep.response_options())
            by_q = algebra.diagonal(res.pop("energy"), prep.mesh).sum(axis=1)
            if not np.isfinite(by_q).all():
                raise ValueError(
                    "GATE rpa_energy_finite: got: a response that is not positive; want: 1 + K "
                    "positive definite; why: ln det needs it; fix: raise number_bands or the "
                    "centroid count.")
            out.by_q[rows.start:rows.stop] = by_q
            if derivative:
                prep.keep(out.families, res, rows)
    prep.lap("determinants")
    out.energy_ry = float(prep.q_weight @ out.by_q)
    r, rule = prep.receipt, prep.rule
    r["seconds"]["total energy"] = time.monotonic() - started
    log.info(f"  RPA correlation energy {out.energy_ry * RYD_TO_EV:.6f} eV per cell; "
             f"{prep.levels.n_stored} bands, edge {r['edge_ev']:.1f} eV, {len(rule.nu)} "
             f"frequencies, {len(rule.tau)} times (error {rule.error:.1e})")
    return out
