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

from .. import band_tail as bt, band_tail_algebra as algebra, band_tail_moments as btm
from ..band_tail_crystal import build_crystal, everywhere, read_levels
from ..wave_rows import compiled as _compiled, real_rows_sharded_program
from .planewaves import FACE, REP, ROWS, complex_rows

log = get_logger(__name__)
#: Steps longer than this (s) are reported.
_LONG = 20.0
#: Share of the device budget the matrices of a few samples may take, and the matrices that a stage works on
#: beside them, the sums over the samples included: :meth:`Preparation.blocks`.
_BLOCK, _WORK = 0.2, 30
#: Tighter block share and workspace reserve during dual RPA + carrier screening (``both=True``).
_BLOCK_BOTH, _WORK_BOTH = 0.12, 45
#: What stays free where a stack is kept on the devices: this share of the budget, and room for so many matrices.
_FREE, _RESERVE = 0.4, 60
#: What the atomic bases may drop of the kernels, and of the weight of the orbitals.  One leg of a varied moment is off by
#: the square root of the latter.
_KERNEL_TOL, _ORBITAL_TOL = 1.0e-5, 1.0e-5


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


def uneven_in_time(wfn, weights) -> float:
    """Largest difference between the weights ``(n_k, n)`` at k and -k, relative to the largest weight."""
    from common.kpoint_utils import match_kpoints_periodic
    k = np.asarray(wfn.kvecs(k="full_bz"), float)
    opposite, _ = match_kpoints_periodic(k, k, sign=+1, tol=1.0e-6, require_bijection=True)
    return float(np.abs(weights[opposite] - weights).max() / max(np.abs(weights).max(), 1.0e-300))


@contextmanager
def _bind_live_stages(meta):
    """Safely bind ``meta.tangential_capacity.live_stages`` for stored-band helpers and restore on exit."""
    ledger = getattr(meta, "tangential_capacity", None)
    if ledger is None:
        yield
        return
    prev_live = (
        ledger._live_stages if hasattr(ledger, "_live_stages")
        else getattr(ledger, "live_stages", None)
    )
    if prev_live is None:
        ledger.live_stages = ()
    try:
        yield
    finally:
        if prev_live is not None:
            ledger.live_stages = prev_live
        elif hasattr(ledger, "_live_stages"):
            ledger._live_stages = None


@lru_cache(maxsize=16)
def _spread_program(mesh, count: int, donate: bool = True):
    """Fused ``shard_map``: ``(total[r] + w[r] * x for r in range(count))`` reading ``x`` once from HBM."""
    def local(total, w, x):
        return tuple(t + w[r] * x for r, t in enumerate(total))
    kw = {"donate_argnums": (0,)} if donate else {}
    return _compiled(mesh, local, ((FACE,) * count, REP, FACE), (FACE,) * count, **kw)


@lru_cache(maxsize=16)
def _collect_program(mesh, count: int, donate: bool = True):
    """Fused ``shard_map``: ``x + sum_r w[r, q] * parts[r]`` with fixed arity ``count = len(parts)``."""
    def local(x, w, parts):
        acc = x
        for r, p in enumerate(parts):
            acc = acc + w[r][:, None, None] * p
        return acc
    kw = {"donate_argnums": (0,)} if donate else {}
    return _compiled(mesh, local, (FACE, REP, (FACE,) * count), FACE, **kw)


def _is_paired_q(potentials, iq: int) -> bool:
    """Pure-CPU check whether ``q[iq] = -q[iq]`` and its G-sphere is inversion-closed (skips duplicate ``make_waves``)."""
    if not all(hasattr(potentials, a) for a in ("q", "g", "live", "plan")):
        return bool(potentials.waves(iq)[1])
    q = np.asarray(potentials.q[iq], float)
    twice = np.rint(2.0 * q).astype(np.int64)
    if not bool(np.abs(2.0 * q - twice).max() < 1.0e-9):
        return False
    live = np.asarray(potentials.live[iq], bool)
    real_idx = np.flatnonzero(live)
    if len(real_idx) == 0:
        return False
    from common.gvec_fft_box import gvec_inversion_partner
    g = np.where(live[:, None], np.asarray(potentials.g[iq].T), 0).astype(np.int64)
    grid = tuple(int(x) for x in potentials.plan.fft_grid)
    return bool(np.all(gvec_inversion_partner(g[real_idx], grid, require_complete=False, shift=twice) >= 0))


def _empty(prep: "Preparation", rows, dtype=None):
    """Zero matrices for these q, real where all of them equal their opposites."""
    dt = (np.float64 if prep.real[rows.start:rows.stop].all() else np.complex128) if dtype is None else dtype
    return jnp.zeros((len(rows), prep.n_mu, prep.n_mu), dt, device=NamedSharding(prep.mesh, FACE))


class Stack:
    """``n`` matrices per q, distributed, that wait between the stages; zero until written.

    On the devices where that leaves every stage its room, else on the host, and on disk where that is full too.
    LorraX judges the host by the memory that is available now, so it is told of what other stacks were promised
    and have not written yet.
    """

    def __init__(self, prep: "Preparation", n: int, *, readonly_ok: bool = False):
        from common.q_sweep import allocate_q_spill_output
        self.prep, self.n, self.written = prep, int(n), set()
        self.real = bool(prep.real.all())
        shape, kind = (self.n * prep.n_q, prep.n_mu, prep.n_mu), np.float64 if self.real else np.complex128
        size = float(np.prod(shape, dtype=float)) * np.dtype(kind).itemsize / prep.mesh.size
        self.store = allocate_q_spill_output(
            shape, kind, NamedSharding(prep.mesh, FACE), tag="forces", as_q_store=True,
            live_host_bytes=sum(s.promised for s in prep.stacks), tier="device" if prep.roomy(size) else None)
        if readonly_ok and self.store.tier == "host" and hasattr(self.store, "readonly_ok"):
            self.store.readonly_ok = True
        self.host_bytes = size if self.store.tier == "host" else 0.0
        prep.stacks.add(self)
        prep.receipt["host_gb_per_rank"] = round(max(
            prep.receipt.get("host_gb_per_rank", 0.0), sum(s.host_bytes for s in prep.stacks) / 1e9), 3)

    @property
    def promised(self) -> float:
        """Bytes per device of host memory that are not written yet."""
        if self.prep is None or self.store.tier != "host":
            return 0.0
        total = max(1, self.n * self.prep.n_q)
        return self.host_bytes * (1.0 - len(self.written) / total)

    def _host_slot_ref(self, row: int, iq: int):
        """Return ``(store, slot_idx)`` if ``(row, iq)`` is host-RAM-backed, ``None`` if unwritten, else ``False``."""
        if self.store.tier != "host":
            return False
        if (row, iq) not in self.written:
            return None
        return self.store, row * self.prep.n_q + iq

    def put(self, row: int, rows, x, weight=None) -> None:
        """``x`` ``(q, n, n)`` for the q in ``rows``; times ``weight[iq]``."""
        x = algebra.in_field(x, self.prep.mesh, real=self.real)
        if weight is not None:
            w = everywhere(np.asarray(weight)[rows.start:rows.stop, None, None], self.prep.mesh)
            x = x * w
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
        """``sum_l weights[r, l] x_l`` for every ``r``; combines host-tier rows in host RAM before one H2D."""
        from common.q_store import HostQStore
        w_np = np.asarray(weights)
        active = list(np.flatnonzero(np.any(w_np, axis=0)))
        if not active:
            return [_empty(self.prep, rows) for _ in range(len(w_np))]
        host_l, other_l = [], []
        for l_idx in active:
            if all(self._host_slot_ref(int(l_idx), iq) is not False for iq in rows):
                host_l.append(int(l_idx))
            else:
                other_l.append(int(l_idx))
        out_real = bool(self.prep.real[rows.start:rows.stop].all())
        out_dtype = np.result_type(np.float64 if out_real else np.complex128, w_np.dtype)
        # Combine host-RAM rows in host threads whenever it saves H2D transfers (len(host_l) > len(w_np)
        # or multiple host rows mixed into <= as many outputs).
        if len(host_l) > 1 and len(host_l) >= len(w_np):
            slot_maps_by_q = []
            any_written = False
            for iq in rows:
                row_slots = []
                for l_idx in host_l:
                    ref = self._host_slot_ref(l_idx, iq)
                    if ref is None:
                        row_slots.append(None)
                    else:
                        store_l, slot_idx = ref
                        row_slots.append(store_l.get_host(slot_idx, agree=False))
                        any_written = True
                slot_maps_by_q.append(row_slots)
            if any_written:
                total = HostQStore.combine_slots_to_device(
                    slot_maps_by_q,
                    w_np[:, host_l],
                    global_shape=(len(rows), self.prep.n_mu, self.prep.n_mu),
                    out_dtype=out_dtype,
                    sharding=NamedSharding(self.prep.mesh, FACE),
                )
            else:
                total = [_empty(self.prep, rows, dtype=out_dtype) for _ in range(len(w_np))]
            rem = other_l
        else:
            total = [_empty(self.prep, rows, dtype=out_dtype) for _ in range(len(w_np))]
            rem = active
        if rem:
            total_t = tuple(total)
            n_out = len(total_t)
            for l_idx in rem:
                x = self.get(l_idx, rows)
                w_col = np.ascontiguousarray(w_np[:, l_idx])
                res_dt = jnp.result_type(total_t[0].dtype, w_col.dtype, x.dtype)
                can_donate = (
                    len({id(t) for t in total_t}) == n_out
                    and all(
                        t.dtype == res_dt
                        and t is not x
                        and getattr(getattr(t, "sharding", None), "spec", None) == FACE
                        for t in total_t
                    )
                )
                total_t = _spread_program(self.prep.mesh, n_out, donate=can_donate)(
                    total_t, everywhere(w_col, self.prep.mesh), x,
                )
            total = list(total_t)
        return total

    def add(self, weights, rows, parts) -> None:
        """``x_l += (weight of q) sum_r weights[r, l] parts[r]``."""
        w_np = np.asarray(weights)
        active = list(np.flatnonzero(np.any(w_np, axis=0)))
        if not active or not parts:
            return
        q = self.prep.q_weight[rows.start:rows.stop]
        # On Tier-2 host stacks, D2H the source ``parts`` ONCE and accumulate all ``N_tau`` rows
        # directly in host RAM across threads (cuts 2*N_tau PCIe transfers down to len(parts) D2H).
        if self.store.tier == "host" and len(parts) <= 2 * len(active):
            from common.host_spill import release_host_spill, safe_delete_owned, spill_to_q_host
            spills = []
            try:
                for p in parts:
                    cast_p = algebra.in_field(p, self.prep.mesh, real=self.real)
                    try:
                        spills.append(spill_to_q_host(cast_p, delete=(cast_p is not p), readonly_ok=True))
                    except BaseException:
                        safe_delete_owned(cast_p, p)
                        raise
                for i_q, iq in enumerate(rows):
                    src_slots = [sp.get_slot_host(i_q, agree=False) for sp in spills]
                    q_w = float(q[i_q])
                    for l_idx in active:
                        l_i = int(l_idx)
                        eff_w = w_np[:, l_i] * q_w
                        if not np.any(eff_w):
                            continue
                        existed = (l_i, iq) in self.written
                        self.store.axpy_slot(l_i * self.prep.n_q + iq, src_slots, eff_w, add=existed)
                        self.written.add((l_i, iq))
            finally:
                for sp in spills:
                    release_host_spill(sp)
            return
        parts_t = tuple(parts)
        n_parts = len(parts_t)
        for l_idx in active:
            l_i = int(l_idx)
            x = self.get(l_i, rows)
            w_mat = np.ascontiguousarray(w_np[:, l_i, None] * q[None, :])
            res_dt = jnp.result_type(x.dtype, w_mat.dtype, *(p.dtype for p in parts_t))
            can_donate = (
                x.dtype == res_dt
                and not any(p is x for p in parts_t)
                and getattr(getattr(x, "sharding", None), "spec", None) == FACE
            )
            self.put(
                l_i,
                rows,
                _collect_program(self.prep.mesh, n_parts, donate=can_donate)(
                    x, everywhere(w_mat, self.prep.mesh), parts_t,
                ),
            )

    def release(self) -> None:
        if self.store is not None:
            self.store.release()
        prep = getattr(self, "prep", None)
        if prep is not None:
            prep.stacks.discard(self)
            self.prep = None


class Joined(Stack):
    """The rows of ``b``, all or the first ``n_b``, after those of ``a``, to read only."""

    def __init__(self, a: Stack, b: Stack, n_b: int | None = None):
        self.prep, self.n, self.parts = a.prep, a.n + (b.n if n_b is None else n_b), (a, b)

    def _host_slot_ref(self, row: int, iq: int):
        a, b = self.parts
        return a._host_slot_ref(row, iq) if row < a.n else b._host_slot_ref(row - a.n, iq)

    def get(self, row: int, rows):
        a, b = self.parts
        return a.get(row, rows) if row < a.n else b.get(row - a.n, rows)


class Preparation:
    """Fields, moments and energies of one ground state; ``carriers`` ``(n_k, bands)`` weights or None.


    ``states``: the eigenstates of the density matrix whose diagonal ``carriers`` is, if it is not diagonal.
    ``shift`` (Ry) is in ``energy`` but not in the DFT Hamiltonian (:mod:`gw.start_levels`): the sums over the omitted
    bands need ``energy - shift``.
    """

    #: ``(own atom, l, s)``: the functions that span the orbitals on a sphere, :class:`gw.band_tail_moments.AtomStates`.
    states, shift, local_functions = None, 0.0, None

    def __init__(self, wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy, carriers=None, states=None,
                 keep_handoff: bool = False, handoff_defer_frame: bool = False):
        from symmetry_maps import QirrOperator, q_negation_index
        self.wfns, self.wfn, self.meta, self.config, self.mesh = wfns, wfn, meta, config, mesh_xy
        self.sym, self.device_budget, self.states = sym, float(device_budget_bytes()), states
        op, self.qids = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
        self.q_neg = np.asarray(q_negation_index((int(meta.nkx), int(meta.nky), int(meta.nkz))), np.int64)
        trs_attr = getattr(wfn, "trs_holds", None)
        self.trs_holds = bool(getattr(sym, "trs_allowed", True)) if trs_attr is None else bool(trs_attr)
        nspin = int(getattr(wfn, "nspin", getattr(meta, "nspin_wfnfile", 1)))
        if nspin != 1:
            raise ValueError(
                f"GATE forces_spin: got: nspin = {nspin} (collinear spin-polarized WFN); "
                "want: nspin == 1 (spin-unpolarized or non-magnetic spinor); "
                "why: forces assume a single spin channel with factor g_s = 2 / nspinor; "
                "fix: use a spin-unpolarized WFN (nspin = 1) or disable forces.")
        nspinor = int(getattr(wfn, "nspinor", getattr(meta, "nspinor_wfnfile", 1)))
        if nspinor == 2 and not self.trs_holds:
            raise ValueError(
                f"GATE forces_magnetic_soc: got: nspinor = {nspinor} with trs_holds = {self.trs_holds} "
                "(magnetic SOC breaking time-reversal symmetry); "
                "want: nspinor == 1 or time-reversal-symmetric SOC (trs_holds = True); "
                "why: magnetic SOC forces require spin-current / magnetization xc kernels not yet implemented; "
                "fix: use a non-magnetic SOC WFN with time-reversal symmetry or disable forces.")
        self.n_q, self.n_mu = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
        self.q_weight = np.asarray(op.star_sizes(), float) / int(sym.nk_tot)
        self.g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        self.receipt, self.stacks = dict(seconds={}), WeakSet()
        self.lap = _Laps(self.receipt["seconds"])
        self._keep_handoff = bool(keep_handoff)
        self._handoff_defer_frame = bool(handoff_defer_frame)
        self._handoff_atom_states = None
        self._frame_h_inv = None
        self._has_bt_window = False
        self._bt_n_external = 0
        self._bt_n_internal = 0
        self._odd_part = 0.0
        self._fixed_q = np.zeros(self.n_q, bool)
        self._frame_real = np.zeros(self.n_q, bool)
        self.crystal = self.potentials = self.fields = self.frame = self.closure = self.stored = None
        want_bt_sigma = bool(self._keep_handoff and bt.internal_electrons_enabled(config))
        if carriers is not None:
            n_ext = carriers.shape[1]
            levels = read_levels(wfns, wfn, meta, n_external=n_ext)
            # Signed weights in the place of the external window; LorraX divides sets by N_k.
            p = np.zeros(levels.occupation.shape)
            p[:, :n_ext] = carriers * len(carriers)
            levels = replace(levels, window=p, n_internal=levels.n_stored)
            self.levels, self.carriers = levels, levels.window
        elif want_bt_sigma:
            n_ext = int(wfns.slices.nb_sigma)
            levels = read_levels(wfns, wfn, meta, n_external=n_ext)
            self.levels, self.carriers = levels, None
            self._has_bt_window = True
            self._bt_n_external = n_ext
            self._bt_n_internal = int(levels.n_internal)
        else:
            levels = read_levels(wfns, wfn, meta, n_external=0)
            self.levels, self.carriers = levels, None
        self.n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
        energy, shift = levels.band_energy[:, :levels.n_stored], getattr(wfn, "level_shift", None)
        if shift is not None:                                       # filled levels that G and W see elsewhere
            self.shift = np.zeros(energy.shape) + shift[:levels.n_stored]
            energy = energy + self.shift
            self.levels = levels = replace(levels, top_ry=float(energy[:, :self.n_occ].max()))
        self.energy = energy - levels.top_ry
        self.gap = float(self.energy[:, self.n_occ:].min())
        if np.abs(levels.occupation[:, :self.n_occ] - 1.0).max() > 1e-6 or not self.gap > 0.0:
            raise ValueError(
                f"GATE forces_insulator: got: partly filled bands or a gap of {self.gap * RYD_TO_EV:.3f} "
                "eV; want: every band full or empty; why: the times resolve transitions from the gap up, "
                "and a Fermi surface moves with the atoms; fix: a system with a gap.")
        stored = reader = None
        try:
            reader = bt._zeta_reader(zeta_source, meta, mesh_xy)
            with timing.section("forces.orbitals", announce=True, label="Forces: orbital tables"):
                self.crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=self.receipt,
                                             kernel_tol=_KERNEL_TOL, orbital_tol=_ORBITAL_TOL,
                                             orbitals_are_read=reader[0].start)
                self.lap("orbital tables")
            with _bind_live_stages(meta):
                with timing.section("forces.moments", announce=True, label="Forces: moments"):
                    stored = bt._stored_moments(wfns, meta, config, levels, self.qids, mesh_xy)
                    self.lap("stored moments", *([stored.raw] if getattr(stored, "is_resident", False) else []))
                    self.potentials = bt.Potentials(self.crystal, op, wfn, meta, config,
                                                    zeta_source=zeta_source, mesh_xy=mesh_xy, reader=reader)
                    reader = None
                    self.real = np.zeros(self.n_q, bool)                    # q = -q, and so are its matrices (under TRS)
                    self._fields(V_q)
                    self.potentials.close()
                    #: Moments of the stored bands and (``closure``) of all: row ``4 set + kappa``.
                    self.stored = Stack(self, 4 * self.n_sets, readonly_ok=True)
                    for rows in self.groups:
                        for row in range(self.stored.n):
                            self.stored.put(row, rows, stored.get_device(
                                row * self.n_q + rows.start, row * self.n_q + rows.stop))
                    stored.release()
                    stored = None
            # Keep ShardedProjectors and ShardedAtoms distributed (Closure differentiates
            # orbital_functions_sharded directly); spill AtomStates to host if handing off
            # sigma_band_tail, and drop closure-moment OrbitalSetG intermediates (keeping g_tables!).
            from common.collectives import is_host_spill
            from common.host_spill import safe_delete, spill_tree_to_host
            if self.crystal.atom_states is not None:
                self.local_functions = self.crystal.atom_states.local
            if self._has_bt_window and self.crystal.atom_states is not None:
                ast = self.crystal.atom_states
                ast_sp = spill_tree_to_host((ast.g, ast.fold, ast.c), is_leaf=is_host_spill)
                self._handoff_atom_states = btm.AtomStates(ast.own, *ast_sp, ast.shift, ast.n_r)
            elif self.crystal.atom_states is not None:
                ast = self.crystal.atom_states
                safe_delete(ast.g, ast.fold, ast.c)
            old_sets = self.crystal.sets
            self.crystal = self.potentials.crystal = replace(self.crystal, sets=[], atom_states=None)
            if old_sets:
                safe_delete(*(a for s in old_sets for a in (s.theta, s.constant, s.kernel)))
            #: Whether time reversal holds AND q and -q are both in the sum (or all q are TRIM):
            #: then time reversal maps every term at (k, q) to its conjugate at (-k, -q).
            all_trim = all(int(row) == int(self.q_neg[int(row)]) for row in self.qids)
            self.even = bool(self.trs_holds) and ((bool(self.real.all()) and all_trim) or self.n_q == int(sym.nk_tot)) and (
                carriers is None or uneven_in_time(wfn, carriers) < 1.0e-6)
        except BaseException as exc:
            if stored is not None:
                stored.release()
            if reader is not None:
                reader[-1](type(exc), exc, exc.__traceback__)
            self.release()
            raise

    def _detach_stack_store(self, attr: str, *, keep_rows: int | None = None):
        """Detach and return the ``QStore`` of ``getattr(self, attr)``, freeing any trailing rows."""
        from common.q_store import DeviceQStore, slice_q_span
        stack = getattr(self, attr, None)
        if stack is None:
            return None
        setattr(self, attr, None)
        self.stacks.discard(stack)
        stack.prep = None
        store = stack.store
        stack.store = None
        if store is None or keep_rows is None or int(keep_rows) >= int(store.n_q):
            return store
        n_keep = int(keep_rows)
        if store.tier == "device":
            sub = slice_q_span(store.raw, 0, n_keep, self.mesh)
            store.release()
            return DeviceQStore(sub, mesh_xy=self.mesh)
        if hasattr(store, "release_slot"):
            store.release_slot(n_keep, int(store.n_q))
        return store

    def extract_handoff(self, *, need_electrons: bool | None = None) -> bt.BandTailHandoff:
        """Transfer reusable ground-state crystal, frame, fields, and moments to :class:`gw.band_tail.BandTailHandoff`.

        Every transferred object is detached from ``self`` so :meth:`release` frees only forces-only
        state without touching handed-off arrays or stores.
        """
        want_el = bt.internal_electrons_enabled(self.config) if need_electrons is None else bool(need_electrons)
        has_bt_win = bool(want_el and getattr(self, "_has_bt_window", False))
        keep_rows = 4 * (2 if has_bt_win else 1) * self.n_q
        frame_h_sub = self._detach_stack_store("frame", keep_rows=self.n_q)
        frame_h_inv = self._detach_stack_store("_frame_h_inv", keep_rows=self.n_q)
        stored = self._detach_stack_store("stored", keep_rows=keep_rows)
        closure = self._detach_stack_store("closure", keep_rows=keep_rows)
        n_g = (
            int(self.potentials.g.shape[-1])
            if (self.potentials is not None and hasattr(self.potentials, "g")) else 0
        )
        all_fixed_trim = bool(
            self.n_q > 0 and self.potentials is not None and hasattr(self.potentials, "fixed")
            and all(self.potentials.fixed(iq) for iq in range(self.n_q))
        )
        crystal = potentials = fields = None
        if want_el:
            crystal, self.crystal = self.crystal, None
            ast, self._handoff_atom_states = getattr(self, "_handoff_atom_states", None), None
            if crystal is not None and ast is not None:
                crystal = replace(crystal, atom_states=ast)
            potentials, self.potentials = self.potentials, None
            if potentials is not None and crystal is not None:
                potentials.crystal = crystal
            fields, self.fields = self.fields, None
        crystal_receipt = {
            k: v for k, v in self.receipt.items()
            if k not in ("seconds", "host_gb_per_rank", "closure_error", "cell_energy_ev")
        }
        return bt.BandTailHandoff(
            crystal=crystal,
            potentials=potentials,
            frame_h_sub=frame_h_sub,
            frame_h_inv=frame_h_inv,
            fields=fields,
            stored=stored,
            closure=closure,
            real=self.real.copy(),
            fixed_q=np.asarray(getattr(self, "_fixed_q", self.real), dtype=bool).copy(),
            frame_real=np.asarray(getattr(self, "_frame_real", self.real), dtype=bool).copy(),
            odd_part=float(getattr(self, "_odd_part", 0.0)),
            receipt=crystal_receipt,
            has_bt_window=has_bt_win,
            bt_window=(None if (not has_bt_win or self.levels.window is None)
                       else np.asarray(self.levels.window, dtype=np.float64).copy()),
            bt_n_external=int(getattr(self, "_bt_n_external", 0) if has_bt_win else 0),
            bt_n_internal=int(getattr(self, "_bt_n_internal", 0) if has_bt_win else 0),
            kernel_tol=float(_KERNEL_TOL),
            n_q=int(self.n_q),
            n_g=n_g,
            all_fixed_trim=all_fixed_trim,
        )

    def release(self) -> None:
        """Release all live Stacks, device fields, potentials, and crystal, breaking ``Preparation <-> Stack`` cycles."""
        from common.collectives import is_host_spill
        from common.host_spill import release_spill_tree, safe_delete
        for stack in list(self.stacks):
            stack.release()
        self.stacks.clear()
        for attr in ("frame", "_frame_h_inv", "closure", "stored"):
            stack = getattr(self, attr, None)
            if stack is not None:
                stack.release()
                setattr(self, attr, None)
        fields, self.fields = getattr(self, "fields", None), None
        safe_delete(fields)
        ast, self._handoff_atom_states = getattr(self, "_handoff_atom_states", None), None
        if ast is not None:
            release_spill_tree((ast.g, ast.fold, ast.c), is_leaf=is_host_spill)
        potentials, self.potentials = getattr(self, "potentials", None), None
        if potentials is not None and callable(getattr(potentials, "close", None)):
            potentials.close()
        crystal, self.crystal = getattr(self, "crystal", None), None
        if crystal is not None and callable(getattr(crystal, "release", None)):
            crystal.release()
        safe_delete(self.local_functions)
        self.local_functions = None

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

    def blocks(self, n: int, rows, held: int, *, both: bool = False) -> list:
        """``n`` samples in blocks; ``held`` matrices of these q per sample may be on the devices at once."""
        from lxkit import memory
        matrix = self.matrix(rows)
        share = _BLOCK_BOTH if both else _BLOCK
        work = _WORK_BOTH if both else _WORK
        room = min(share * self.device_budget, memory.room(bucketed=False) - work * matrix)
        size = max(1, int(room / (held * matrix)))
        return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]

    @contextmanager
    def fields_aside(self):
        """The fields, the largest array on the devices, wait on the host if the matrices need the room."""
        from common.host_spill import restore_from_host, spill_to_host
        if self.roomy() or self.fields is None:
            yield
            return
        x, self.fields = self.fields, None
        held = spill_to_host(x, delete=True)
        del x
        try:
            yield
        finally:
            self.fields = restore_from_host(held, consume=True)

    def run(self, stage, operands, *tables, **static):
        return algebra.run_stage(stage, self.mesh, operands, *tables, **static,
                                 whole=algebra.group_width(self.n_q, self.n_mu, self.mesh) > 1)

    def _fields(self, V_q) -> None:
        """``F`` of every q as rows ``(n_q, nu, n_G)``, their frame ``h`` and closure moments."""
        from common.host_spill import safe_delete_owned
        from common.q_store import slice_q_span, update_q_span
        from ..v_source import VSource
        mesh, potentials, self.fields = self.mesh, self.potentials, None
        coulomb = VSource.of(V_q, mesh_xy=mesh).store
        groups = self.groups
        trs = bool(getattr(self, "trs_holds", True))
        # Determine self.real across ALL q before constructing frame/closure Stacks (P2-4)
        # so multi-q TRIM grids allocate float64 (2x smaller). Gate on TRS so magnetic SOC
        # systems without TRS never assume real matrices at q = -q.
        all_trim = trs and all(potentials.fixed(iq) for iq in range(self.n_q))
        first_v = None
        fixed_by_group: list[list[bool]] = []
        if all_trim:
            for g_idx, rows in enumerate(groups):
                v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh)
                fixed = [potentials.fixed(iq) and bool(r)
                         for iq, r in zip(rows, algebra.real_matrices(v, mesh, bt._REAL_TOL))]
                self.real[rows.start:rows.stop] = [f and _is_paired_q(potentials, iq) for iq, f in zip(rows, fixed)]
                fixed_by_group.append(fixed)
                if g_idx == 0:
                    first_v = v
                else:
                    safe_delete_owned(v, coulomb.raw)
        keep_real_fields = bool(all_trim and self.real.all() and int(self.wfn.nspinor) == 1)
        self.frame = Stack(self, 1, readonly_ok=True)
        if getattr(self, "_keep_handoff", False) and not getattr(self, "_handoff_defer_frame", False):
            self._frame_h_inv = Stack(self, 1, readonly_ok=True)
        self.closure = Stack(self, 4 * self.n_sets, readonly_ok=True)
        for g_idx, rows in enumerate(groups):
            if g_idx == 0 and first_v is not None:
                v, fixed = first_v, fixed_by_group[0]
                first_v = None
            else:
                v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh)
                if g_idx < len(fixed_by_group):
                    fixed = fixed_by_group[g_idx]
                else:
                    fixed = [trs and potentials.fixed(iq) and bool(r)
                             for iq, r in zip(rows, algebra.real_matrices(v, mesh, bt._REAL_TOL))]
            frame_is_real = bool(all(fixed))
            if hasattr(self, "_fixed_q"):
                self._fixed_q[rows.start:rows.stop] = fixed
            if hasattr(self, "_frame_real"):
                self._frame_real[rows.start:rows.stop] = frame_is_real
            frame = self.run(algebra.frame_stage, [algebra.in_field(v, mesh, real=frame_is_real)])
            if not algebra.all_finite([frame["h_sub"], frame["h_inv"]], mesh):
                raise ValueError(
                    "GATE forces_coulomb: got: a Coulomb matrix between interpolation vectors that is not "
                    "positive; want: V_q = zeta^+ v zeta; why: the fields are normalized with it; fix: "
                    "rebuild zeta and V.")
            for i, iq in enumerate(rows):
                f, waves, paired, odd = potentials.make(iq, slice_q_span(frame["h_inv"], i, 1, mesh),
                                                        real=fixed[i])
                self._odd_part = max(float(getattr(self, "_odd_part", 0.0)), float(odd))
                moments = potentials.closure(f, waves, paired)
                for row in range(4 * self.n_sets):
                    self.closure.put(row, range(iq, iq + 1), moments[row:row + 1])
                self.real[iq] = paired
                if not (keep_real_fields and not jnp.iscomplexobj(f)):
                    f = f if jnp.iscomplexobj(f) else complex_rows(f, waves.partner, mesh)
                if self.n_q == 1:
                    self.fields = f
                else:
                    if self.fields is None:                             # filled in place: a second copy may not fit
                        self.fields = jnp.zeros((self.n_q, *f.shape[1:]), f.dtype, device=f.sharding)
                    self.fields = update_q_span(self.fields, f, iq, mesh)
            self.frame.put(0, rows, frame["h_sub"])
            if getattr(self, "_frame_h_inv", None) is not None:
                self._frame_h_inv.put(0, rows, frame["h_inv"])
        if self.real.all() and int(self.wfn.nspinor) == 1 and jnp.iscomplexobj(self.fields):
            spec = getattr(getattr(self.fields, "sharding", None), "spec", ROWS)
            self.fields = real_rows_sharded_program(mesh, spec)(self.fields)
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
        out, waiting, batch = Stack(self, n, readonly_ok=True), {}, []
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
            with _bind_live_stages(self.meta):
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
