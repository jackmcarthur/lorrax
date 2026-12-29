"""What every force needs of one ground state, built once from the parts of the band tail.

Two sets of states can stand on the outside of the band sums: the occupied ones, and the carriers, bands
with weights ``p``.  :func:`gw.band_tail_crystal.build_crystal` makes tables for two sets anyway
(``Levels.sets``), so their closure moments and stored-band moments are LorraX's own functions with ``p`` in
the place of its external window.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from weakref import WeakSet

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding

from common import timing
from common.gpu_utils import device_budget_bytes
from common.log import get_logger
from common.units import RYD_TO_EV

from .. import band_tail as bt, band_tail_algebra as algebra, band_tail_fields as btf, band_tail_moments as btm
from ..band_tail_crystal import build_crystal, everywhere, read_levels
from .planewaves import FACE, complex_rows

log = get_logger(__name__)
#: Steps longer than this (s) are reported.
_LONG = 20.0
#: Share of the device budget the matrices of a few samples may take, and the matrices that a stage works on
#: beside them, the sums over the samples included: :meth:`Preparation.blocks`.
_BLOCK, _WORK = 0.2, 30
#: What stays free where a stack is kept on the devices: this share of the budget, and room for so many matrices.
_FREE, _RESERVE = 0.5, 80
#: Weight the atomic bases may drop.  One leg of a varied moment is off by its square root.
_KERNEL_TOL = 1.0e-5


@lru_cache(maxsize=1)
def _real_rows_program():
    return jax.jit(btf.real_rows)


@lru_cache(maxsize=8)
def _spread_program(mesh, count: int):
    """``total[r] + w[r] x`` for ``count`` blocks ``(q, n, n)``."""
    return jax.jit(lambda total, w, x: [t + w[r] * x for r, t in enumerate(total)],
                   donate_argnums=(0,), out_shardings=[NamedSharding(mesh, FACE)] * count)


@lru_cache(maxsize=8)
def _collect_program(mesh, count: int):
    """``x + sum_r w[r, q] parts[r]``."""
    return jax.jit(lambda x, w, parts: sum((w[r][:, None, None] * p for r, p in enumerate(parts)), x),
                   donate_argnums=(0,), out_shardings=NamedSharding(mesh, FACE))


@lru_cache(maxsize=2)
def _behind_program(mesh, by_band, by_point, both: bool):
    """The orbitals at the points, by band and (``both``) by point, with ``sum_i mix[i, a] psi_i`` behind them."""
    def make(rows, columns, mix):
        rows = jnp.concatenate([rows, jnp.einsum("kia,kism->kasm", mix, rows)], axis=1)
        return rows, jnp.concatenate([columns, jnp.einsum("kia,ksmi->ksma", mix, columns)], axis=3) if both else None
    return jax.jit(make, out_shardings=(NamedSharding(mesh, by_band), NamedSharding(mesh, by_point) if both else None))


class _Laps(bt.Laps):
    """Tells about every step that took long, for runs of many minutes."""

    def __call__(self, name: str, *arrays, sync: bool = False) -> None:
        before = self.last
        super().__call__(name, *arrays, sync=sync)
        if self.last - before > _LONG:
            log.info(f"    {name}: {self.last - before:.0f} s")


def whole_atoms(crystal):
    """The crystal without what only the closure moments need, all atoms and projectors on every host.

    LorraX splits them over the ranks; its functions of one orbital, which are differentiated, take them whole.
    """
    from common.collectives import gather_to_host
    crystal, atoms = replace(crystal, atoms=None, sets=[], atom_states=None), crystal.atoms
    if atoms is None:
        return crystal
    split = crystal.hamiltonian.projectors
    index, position, beta, coupling, counts, basis = (np.asarray(gather_to_host(x))[:split.n_atoms] for x in (
        split.index, split.position, split.beta, split.coupling, split.counts, atoms.basis))
    cover = btm.cover_table(index, counts, int(np.prod(crystal.grid)))
    return replace(
        crystal, atoms=btf.Atoms(index, position, basis, cover), hamiltonian=crystal.hamiltonian._replace(
            projectors=btm.Projectors(index, position, beta, coupling, cover, split.couplings_is_real)))


def uneven_in_time(wfn, weights) -> float:
    """Largest difference between the weights ``(n_k, n)`` at k and -k, relative to the largest weight."""
    k = np.asarray(wfn.kvecs(k="full_bz"), float)
    d = k[:, None] + k[None]
    opposite = np.abs(d - np.rint(d)).max(axis=2).argmin(axis=1)
    return float(np.abs(weights[opposite] - weights).max() / max(np.abs(weights).max(), 1.0e-300))


def _empty(prep: "Preparation", rows):
    """Zero matrices for these q, real where all of them equal their opposites."""
    return jnp.zeros((len(rows), prep.n_mu, prep.n_mu),
                     np.float64 if prep.real[rows.start:rows.stop].all() else np.complex128,
                     device=NamedSharding(prep.mesh, FACE))


class Stack:
    """``n`` matrices per q, distributed, that wait between the stages; zero until written.

    On the devices where that leaves every stage its room, else on the host, and on disk where that is full too.
    LorraX judges the host by the memory that is available now, so it is told of what other stacks were promised
    and have not written yet.
    """

    def __init__(self, prep: "Preparation", n: int):
        from common.q_sweep import allocate_q_spill_output
        self.prep, self.n, self.written = prep, int(n), set()
        self.real = bool(prep.real.all())
        shape, kind = (self.n * prep.n_q, prep.n_mu, prep.n_mu), np.float64 if self.real else np.complex128
        size = float(np.prod(shape, dtype=float)) * np.dtype(kind).itemsize / prep.mesh.size
        self.store = allocate_q_spill_output(
            shape, kind, NamedSharding(prep.mesh, FACE), tag="forces", as_q_store=True,
            live_host_bytes=sum(s.promised for s in prep.stacks), tier="device" if prep.roomy(size) else None)
        self.host_bytes = 0.0 if self.store.tier == "device" else size
        prep.stacks.add(self)
        prep.receipt["host_gb_per_rank"] = round(max(
            prep.receipt.get("host_gb_per_rank", 0.0), sum(s.host_bytes for s in prep.stacks) / 1e9), 3)

    @property
    def promised(self) -> float:
        """Bytes per device of host memory that are not written yet."""
        return self.host_bytes * (1.0 - len(self.written) / (self.n * self.prep.n_q)) * (self.store.tier == "host")

    def put(self, row: int, rows, x, weight=None) -> None:
        """``x`` ``(q, n, n)`` for the q in ``rows``; times ``weight[iq]``."""
        x = algebra.in_field(x, self.prep.mesh, real=self.real)
        if weight is not None:
            x = x * jnp.asarray(np.asarray(weight)[rows.start:rows.stop])[:, None, None]
        self.store.put_device(row * self.prep.n_q + rows.start, x)
        self.written.update((row, iq) for iq in rows)

    def get(self, row: int, rows):
        """The same, real where all these q equal their opposites."""
        prep, first = self.prep, row * self.prep.n_q
        if (row, rows.start) not in self.written:
            return _empty(prep, rows)
        return algebra.in_field(
            self.store.get_device(first + rows.start, first + rows.stop, copy_if_resident=True), prep.mesh,
            real=bool(prep.real[rows.start:rows.stop].all()))

    def all_q(self, row: int):
        """Matrix ``row`` of every q, real if every q equals its opposite."""
        return self.get(row, range(self.prep.n_q))

    def mixed(self, weights, rows) -> list:
        """``sum_l weights[r, l] x_l`` for every ``r``; one ``x_l`` at a time comes from the host."""
        total = [_empty(self.prep, rows) for _ in weights]
        for l in np.flatnonzero(np.any(weights, axis=0)):
            total = _spread_program(self.prep.mesh, len(total))(
                total, jnp.asarray(weights[:, l]), self.get(l, rows))
        return total

    def add(self, weights, rows, parts) -> None:
        """``x_l += (weight of q) sum_r weights[r, l] parts[r]``."""
        q = self.prep.q_weight[rows.start:rows.stop]
        for l in np.flatnonzero(np.any(weights, axis=0)):
            self.put(l, rows, _collect_program(self.prep.mesh, len(parts))(
                self.get(l, rows), jnp.asarray(weights[:, l, None] * q), parts))

    def release(self) -> None:
        self.store.release()
        self.prep.stacks.discard(self)


class Joined(Stack):
    """The rows of ``b``, all or the first ``n_b``, after those of ``a``, to read only."""

    def __init__(self, a: Stack, b: Stack, n_b: int | None = None):
        self.prep, self.n, self.parts = a.prep, a.n + (b.n if n_b is None else n_b), (a, b)

    def get(self, row: int, rows):
        a, b = self.parts
        return a.get(row, rows) if row < a.n else b.get(row - a.n, rows)


class Preparation:
    """Fields, moments and energies of one ground state; ``carriers`` ``(n_k, bands)`` weights or None.

    ``states``: the eigenstates of the density matrix whose diagonal ``carriers`` is, if it is not diagonal.
    """

    def __init__(self, wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy, carriers=None, states=None):
        from symmetry_maps import QirrOperator
        self.wfns, self.wfn, self.meta, self.config, self.mesh = wfns, wfn, meta, config, mesh_xy
        self.sym, self.device_budget, self.states = sym, float(device_budget_bytes()), states
        op, self.qids = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
        self.n_q, self.n_mu = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
        self.q_weight = np.asarray(op.star_sizes(), float) / int(sym.nk_tot)
        self.g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        self.receipt, self.stacks = dict(seconds={}), WeakSet()
        self.lap = _Laps(self.receipt["seconds"])
        n_ext = 0 if carriers is None else carriers.shape[1]
        levels = read_levels(wfns, wfn, meta, n_external=n_ext)
        if carriers is not None:
            # Signed weights in the place of the external window; LorraX divides sets by N_k.
            p = np.zeros(levels.occupation.shape)
            p[:, :n_ext] = carriers * len(carriers)
            levels = replace(levels, window=p, n_internal=levels.n_stored)
        self.levels, self.carriers = levels, levels.window
        self.energy = levels.band_energy[:, :levels.n_stored] - levels.top_ry
        self.n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
        self.gap = float(self.energy[:, self.n_occ:].min())
        if np.abs(levels.occupation[:, :self.n_occ] - 1.0).max() > 1e-6 or not self.gap > 0.0:
            raise ValueError(
                f"GATE forces_insulator: got: partly filled bands or a gap of {self.gap * RYD_TO_EV:.3f} "
                "eV; want: every band full or empty; why: the times resolve transitions from the gap up, "
                "and a Fermi surface moves with the atoms; fix: a system with a gap.")
        with timing.section("forces.orbitals", announce=True, label="Forces: orbital tables"):
            self.crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=self.receipt,
                                         kernel_tol=_KERNEL_TOL)
            self.lap("orbital tables")
        meta.tangential_capacity.live_stages = ()
        with timing.section("forces.moments", announce=True, label="Forces: moments"):
            stored = bt._stored_moments(wfns, meta, config, levels, self.qids, mesh_xy)
            self.lap("stored moments")
            self.potentials = bt.Potentials(self.crystal, op, wfn, meta, config,
                                            zeta_source=zeta_source, mesh_xy=mesh_xy)
            self.real = np.zeros(self.n_q, bool)                    # q = -q, and so are its matrices
            self._fields(V_q)
            self.potentials.close()
            #: Moments of the stored bands and (``closure``) of all: row ``4 set + kappa``.
            self.stored = Stack(self, 4 * self.n_sets)
            for rows in self.groups:
                for row in range(self.stored.n):
                    self.stored.put(row, rows, stored.get_device(
                        row * self.n_q + rows.start, row * self.n_q + rows.stop))
            stored.release()
        self.crystal = self.potentials.crystal = whole_atoms(self.crystal)
        #: Whether q and -q are both in the sum, or the same: then time reversal maps every term to another one.
        self.even = (bool(self.real.all()) or self.n_q == int(sym.nk_tot)) and (
            carriers is None or uneven_in_time(wfn, carriers) < 1.0e-6)

    @property
    def n_sets(self) -> int:
        return len(self.levels.sets)

    @property
    def groups(self) -> list:
        """The q in the groups a stage takes: whole matrices on every device, or one q on faces."""
        width = algebra.group_width(self.n_q, self.n_mu, self.mesh)
        return [range(q0, min(q0 + width, self.n_q)) for q0 in range(0, self.n_q, width)]

    def matrix(self, rows) -> float:
        """Bytes per device of one matrix for each of these q."""
        return (8.0 if self.real[rows.start:rows.stop].all() else 16.0) * len(rows) * self.n_mu**2 / self.mesh.size

    def roomy(self, size: float = 0.0) -> bool:
        """Whether ``size`` more bytes per device leave every stage its room."""
        from lxkit import memory
        return memory.room(bucketed=False) - size > max(
            _FREE * self.device_budget, _RESERVE * self.matrix(self.groups[0]))

    def blocks(self, n: int, rows, held: int) -> list:
        """``n`` samples in blocks; ``held`` matrices of these q per sample may be on the devices at once."""
        from lxkit import memory
        matrix = self.matrix(rows)
        room = min(_BLOCK * self.device_budget, memory.room(bucketed=False) - _WORK * matrix)
        size = max(1, int(room / (held * matrix)))
        return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]

    @contextmanager
    def fields_aside(self):
        """The fields, the largest array on the devices, wait on the host if the matrices need the room."""
        from common.collectives import put_local_device_shards
        if self.roomy():
            yield
            return
        x, self.fields = self.fields, None
        shape, sharding, held = x.shape, x.sharding, [(s.device, np.asarray(s.data)) for s in x.addressable_shards]
        x.delete()
        del x
        try:
            yield
        finally:
            self.fields = put_local_device_shards(shape, sharding, held)

    def run(self, stage, operands, *tables, **static):
        return algebra.run_stage(stage, self.mesh, operands, *tables, **static,
                                 whole=algebra.group_width(self.n_q, self.n_mu, self.mesh) > 1)

    def _fields(self, V_q) -> None:
        """``F`` of every q as rows ``(n_q, nu, n_G)``, their frame ``h`` and closure moments."""
        from common.q_store import slice_q_span, update_q_span
        from ..v_source import VSource
        mesh, potentials, self.fields = self.mesh, self.potentials, None
        coulomb = VSource.of(V_q, mesh_xy=mesh).store
        for rows in self.groups:
            v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh)
            fixed = [potentials.fixed(iq) and bool(r)
                     for iq, r in zip(rows, algebra.real_matrices(v, mesh, bt._REAL_TOL))]
            if rows.start == 0:                                     # known by now if this group is all there is
                self.real[rows.start:rows.stop] = [f and potentials.waves(iq)[1] for iq, f in zip(rows, fixed)]
                self.frame, self.closure = Stack(self, 1), Stack(self, 4 * self.n_sets)
            frame = self.run(algebra.frame_stage, [algebra.in_field(v, mesh, real=all(fixed))])
            if not algebra.all_finite([frame["h_sub"], frame["h_inv"]], mesh):
                raise ValueError(
                    "GATE forces_coulomb: got: a Coulomb matrix between interpolation vectors that is not "
                    "positive; want: V_q = zeta^+ v zeta; why: the fields are normalized with it; fix: "
                    "rebuild zeta and V.")
            for i, iq in enumerate(rows):
                f, waves, paired, _ = potentials.make(iq, slice_q_span(frame["h_inv"], i, 1, mesh),
                                                      real=fixed[i])
                moments = potentials.closure(f, waves, paired)
                for row in range(4 * self.n_sets):
                    self.closure.put(row, range(iq, iq + 1), moments[row:row + 1])
                self.real[iq] = paired
                f = f if jnp.iscomplexobj(f) else complex_rows(f, waves.partner, mesh)
                if self.fields is None:                             # filled in place: a second copy may not fit
                    self.fields = jnp.zeros((self.n_q, *f.shape[1:]), f.dtype, device=f.sharding)
                self.fields = update_q_span(self.fields, f, iq, mesh)
            self.frame.put(0, rows, frame["h_sub"])
        if self.real.all() and int(self.wfn.nspinor) == 1:          # half the room, real products; spinors stay complex
            self.fields = _real_rows_program()(self.fields)
        self.lap("fields and closure moments", self.fields)

    # -----------------------------------------------------------------------
    # Sums over stored bands
    # -----------------------------------------------------------------------

    def _with_states(self, states) -> tuple:
        """LorraX's tables at the interpolation points with ``states`` behind the bands, and the place of the first."""
        from ..wavefunction_bundle import psi_specs
        parent, n = self.wfns.green_parent, int(self.wfns.slices.nb_full)
        if parent is None or int(parent.psi_nmu.shape[0]) != len(self.energy):
            raise ValueError(
                "GATE forces_states: got: orbitals at the k points of the wedge; want: at every k; why: the states of "
                "an exciton have no symmetry; fix: a WFN made with nosym and noinv.")
        more = -(-states.weight.shape[1] // self.mesh.size) * self.mesh.size
        mix = np.zeros((len(self.energy), n, more), np.complex128)
        mix[:, states.first:states.first + states.mix.shape[1], :states.mix.shape[2]] = states.mix
        behind = _behind_program(self.mesh, *psi_specs(parent.layout), parent.psi_mun is not None)
        rows, columns = behind(parent.psi_nmu, parent.psi_mun, everywhere(mix, self.mesh))
        table = {k: jnp.pad(getattr(self.wfns, k), ((0, 0), (0, more))) for k in ("enk", "occ")}
        slices = replace(self.wfns.slices, b4=int(self.wfns.slices.b4) + more, full=slice(0, n + more))
        parent = replace(parent, psi_nmu=rows, psi_mun=columns, enk=table["enk"], occ=table["occ"])
        return replace(self.wfns, slices=slices, green_parent=parent, **table), n

    def band_sums(self, terms, n: int, states=None) -> Stack:
        """``(1/N_k) sum_ia Re, Im [f_i g_a] rho_ia rho_ia^+`` of :class:`gw.forces.bands.Term`, by channel.

        LorraX's kernel of the stored moments takes four real weights on either side at once: four decaying
        terms, or cosine and sine of two complex ones.  ``states``: the outer states ``i``, if they are not bands
        (:class:`gw.forces.active.States`); they stand behind the bands in the tables of this sum.
        """
        wfns, behind = (self.wfns, 0) if states is None else self._with_states(states)
        from .._bank_moments import stored_band_products
        from ..response_bank import _bank_execution
        execute = _bank_execution(self.meta, self.mesh, dict(seconds={}, memory=[], compiled=[]),
                                  self.config)
        out, waiting, batch = Stack(self, n), {}, []
        last = {c: i for i, t in enumerate(terms) for c in (t.cos, t.sin) if c is not None}
        # As many q at a time as LorraX takes for the stored moments; the last batch is shifted back.
        width = min(self.n_q, max(1, int(0.25 * self.device_budget * self.mesh.size // (80.0 * self.n_mu**2))))
        starts = [min(q, self.n_q - width) for q in range(0, self.n_q, width)]

        def add(batch, i_last):
            size = 1 if batch[0].sin is None else 2
            width_of_table = max(behind + batch[0].f.shape[1], batch[0].g.shape[1])
            left, right = (np.zeros((4, len(batch[0].g), width_of_table)) for _ in range(2))
            for j, t in enumerate(batch):
                for side, w, first in ((left, t.share * t.f, behind), (right, t.g, 0)):
                    side[size * j, :, first:first + w.shape[1]] = w.real
                    if size == 2:
                        side[2 * j + 1, :, first:first + w.shape[1]] = w.imag
            for q0 in starts:
                got = stored_band_products(wfns, self.meta, left, right, waves=size == 2, mesh_xy=self.mesh,
                                           q_ids=tuple(int(q) for q in self.qids[q0:q0 + width]), execute=execute)
                for j, t in enumerate(batch):
                    for c, k in ((t.cos, size * j), (t.sin, size * j + 1)):
                        if c is not None:
                            waiting[c, q0] = got[k] if (c, q0) not in waiting else waiting[c, q0] + got[k]
                for c in [c for c, q in waiting if q == q0 and last[c] <= i_last]:
                    out.put(c, range(q0, q0 + width), waiting.pop((c, q0)))
        for i, t in enumerate(terms):
            if batch and (t.sin is None) != (batch[0].sin is None):
                add(batch, i - 1)
                batch = []
            batch.append(t)
            if len(batch) == (4 if t.sin is None else 2):
                add(batch, i)
                batch = []
        if batch:
            add(batch, len(terms) - 1)
        return out
