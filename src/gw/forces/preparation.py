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
from itertools import groupby
import math
import weakref
from weakref import WeakSet

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from common import timing
from common.gpu_utils import device_budget_bytes
from common.hermitian_pack import (
    hermitian_pack_shape,
    unpack_hermitian_face_program,
)
from common.log import get_logger
from common.q_store import QStoreBase
from common.units import RYD_TO_EV

from .. import band_tail as bt, band_tail_algebra as algebra, band_tail_moments as btm
from ..band_tail_crystal import _KERNEL_TOL, build_crystal, everywhere, read_levels
from ..stage_inventory import FORCES_FREE, FORCES_RESERVE
from ..wave_rows import compiled as _compiled, real_rows_sharded_program
from .planewaves import (
    FACE,
    REP,
    ROWS,
    _scatter_rows_local_program,
    _slice_rows_padded_program,
    complex_rows,
)

log = get_logger(__name__)
#: Steps longer than this (s) are reported.
_LONG = 20.0
#: Share of the device budget the matrices of a few samples may take, and the matrices that a stage works on
#: beside them, the sums over the samples included: :meth:`Preparation.blocks`.
_BLOCK, _WORK = 0.2, 30
#: Maximum share of effective HBM target ``prep.fields`` may occupy before QStore backing.
_FIELDS_QSTORE_SHARE = 0.12
#: Per-q fields threshold (fraction of Dyson target) that triggers row-chunked QStore backing (for all n_q >= 1).
_FIELDS_CHUNK_TRIGGER_FRAC = 0.25
#: Upper bound on one row-chunk slot of ``ChunkedFieldsQStore`` (bytes per rank).
_FIELDS_CHUNK_MAX_BYTES = float(2 * 1024**3)
#: Floor on per-device GW Dyson ceiling (bytes) so small unit tests and tiny cells keep fast residency.
_DYSON_FLOOR_BYTES = float(2 * 1024**3)
#: Maximum simultaneous waiting disk-backed ``Stack`` blocks before auto-settling to bound open FDs.
_MAX_WAITING_DISK_BLOCKS = 4


def __getattr__(name: str):
    """Legacy identity shim: ``QStoreBase.__getitem__`` natively supports ``fields[q0:q1]``."""
    if name == "_wrap_fields_qstore":
        return lambda store, *, mesh_xy=None: store
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _prep_scratch_dir(prep) -> str | None:
    """Resolve scratch directory from ``prep.config`` / ``prep.meta`` for disk-backed QStores."""
    cfg = getattr(prep, "config", None)
    for attr in ("tmp_dir", "scratch_dir", "run_dir"):
        val = getattr(cfg, attr, None)
        if val:
            return str(val)
    meta = getattr(prep, "meta", None)
    for attr in ("tmp_dir", "scratch_dir"):
        val = getattr(meta, attr, None)
        if val:
            return str(val)
    return None


def dyson_ceiling_bytes(n_mu: int, n_q: int, mesh_size: int, device_budget: float) -> float:
    """Per-device GW Dyson HBM ceiling ``min(budget, max(23 M_c128, 12 n_q M_c128, 2 GiB))``."""
    budget = max(0.0, float(device_budget))
    if budget <= 0.0:
        return 0.0
    m_c128 = 16.0 * float(int(n_mu) ** 2) / float(max(1, int(mesh_size)))
    target = max(23.0 * m_c128, 12.0 * float(max(1, int(n_q))) * m_c128, _DYSON_FLOOR_BYTES)
    return min(budget, target)


def spill_aside_arrays(arrays, *, prep, live_host_bytes: float, tag: str):
    """Backward-compat wrapper delegating to :class:`common.q_sweep.ParkedArraySet`."""
    from common.q_sweep import ParkedArraySet
    parked = ParkedArraySet.park(
        arrays, mesh=getattr(prep, "mesh", None), live_host_bytes=float(live_host_bytes),
        tag=tag, scratch_dir=_prep_scratch_dir(prep), delete=True,
    )
    return parked._entries, parked.tier, parked.host_bytes


def restore_aside_arrays(entries, *, mesh) -> list:
    """Backward-compat wrapper restoring entries produced by :func:`spill_aside_arrays`."""
    from common.q_sweep import ParkedArraySet
    return ParkedArraySet(entries=entries, mesh=mesh, tier="host", host_bytes=0.0).restore(consume=True)


class ChunkedFieldsQStore(QStoreBase):
    """Row-chunked ``QStore`` storing each ``q``-point's fields ``(1, n_mu, n_G)`` in ``K`` uniform ``mu``-row chunks.

    Backing slots are indexed ``slot = iq * K + c`` with shape ``(n_q * K, P * chunk_loc, n_G)`` on
    ``P(None, ('x', 'y'), None)`` so streaming consumers read ``<= 2 GiB`` per chunk with one compiled
    XLA kernel while ``get_device`` / ``__getitem__`` transparently reassemble full ``q``-points.
    """

    writable: bool = True

    def __init__(self, inner: QStoreBase, *, n_q: int, n_mu: int, n_chunks: int, mesh_xy) -> None:
        self._inner = inner
        self._n_q_logical = int(n_q)
        self._n_mu = int(n_mu)
        self._n_chunks = int(n_chunks)
        p_sz = max(1, int(mesh_xy.size))
        self._n_loc = self._n_mu // p_sz
        self._chunk_loc = int(inner.shape[1]) // p_sz
        self.tier = inner.tier
        self.writable = bool(inner.writable)
        self._init_meta(
            (self._n_q_logical, self._n_mu, int(inner.shape[2])),
            inner.dtype,
            NamedSharding(mesh_xy, ROWS),
            mesh_xy=mesh_xy,
        )

    @property
    def n_chunks(self) -> int:
        return self._n_chunks

    @property
    def chunk_loc(self) -> int:
        return self._chunk_loc

    @property
    def raw(self):
        return self._inner.raw

    @property
    def scratch_dir(self):
        return self._inner.scratch_dir

    @property
    def readonly_ok(self) -> bool:
        return bool(getattr(self._inner, "readonly_ok", False))

    @readonly_ok.setter
    def readonly_ok(self, value: bool) -> None:
        if hasattr(self._inner, "readonly_ok"):
            self._inner.readonly_ok = bool(value)

    def is_deleted(self) -> bool:
        return bool(self._inner.is_deleted())

    def release(self) -> None:
        self._inner.release()

    def release_slot(self, q0: int, q1: int | None = None) -> None:
        q1_i = int(q0) + 1 if q1 is None else int(q1)
        self._inner.release_slot(int(q0) * self._n_chunks, q1_i * self._n_chunks)

    def flush(self, *, agree: bool = False) -> None:
        self._inner.flush(agree=agree)

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        self._inner.check_errors(agree=agree, stage=stage)

    def prefetch(self, q) -> None:
        if isinstance(q, (int, np.integer)):
            iq = int(q)
            if 0 <= iq < self._n_q_logical:
                self._inner.prefetch(list(range(iq * self._n_chunks, (iq + 1) * self._n_chunks)))
        else:
            slots = [
                int(iq) * self._n_chunks + c
                for iq in q if 0 <= int(iq) < self._n_q_logical
                for c in range(self._n_chunks)
            ]
            if slots:
                self._inner.prefetch(slots)

    def host_resident_bytes(self) -> int:
        return int(self._inner.host_resident_bytes())

    def put_q_device(self, iq: int, f_1q: jax.Array, *, delete: bool = True, writer=None) -> None:
        """Split ``f_1q`` ``(1, n_mu, n_G)`` into ``K`` uniform row chunks and store under ``iq``."""
        from common.host_spill import safe_delete
        mesh = self._mesh_xy
        slicer = _slice_rows_padded_program(mesh, self._chunk_loc)
        base = int(iq) * self._n_chunks
        try:
            for c in range(self._n_chunks):
                ch = slicer(f_1q, everywhere(np.int32(c * self._chunk_loc), mesh))
                if writer is not None:
                    self._inner.put_device(base + c, ch, delete=True, writer=writer)
                else:
                    self._inner.put_device(base + c, ch, delete=True)
        finally:
            if delete:
                safe_delete(f_1q)

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        del overlap
        from common.host_spill import safe_delete
        from common.q_store import slice_q_span
        n_in = int(arr.shape[0])
        if n_in == 1:
            self.put_q_device(int(q0), arr, delete=delete, writer=writer)
            return
        try:
            for i in range(n_in):
                one = slice_q_span(arr, i, 1, self._mesh_xy)
                self.put_q_device(int(q0) + i, one, delete=True, writer=writer)
        finally:
            if delete:
                safe_delete(arr)

    def get_chunk_device(self, iq: int, c: int, *, agree: bool | None = None) -> jax.Array:
        """Read chunk ``c`` of ``q``-point ``iq`` with shape ``(1, P * chunk_loc, n_G)``."""
        slot = int(iq) * self._n_chunks + int(c)
        eff_agree = (self.tier == "disk") if agree is None else bool(agree)
        return self._inner.get_device(slot, slot + 1, mesh_xy=self._mesh_xy, copy_if_resident=True, agree=eff_agree)

    def iter_chunks(self, iq: int):
        """Yield ``(c_lo, valid_loc, chunk_loc, chunk_arr)`` across ``c = 0..K-1`` with lookahead prefetch."""
        base = int(iq) * self._n_chunks
        for c in range(self._n_chunks):
            if c + 1 < self._n_chunks and self.tier != "device":
                self._inner.prefetch(base + c + 1)
            c_lo = c * self._chunk_loc
            valid_loc = max(0, min(self._chunk_loc, self._n_loc - c_lo))
            ch = self.get_chunk_device(iq, c)
            yield c_lo, valid_loc, self._chunk_loc, ch

    def _reassemble_1q(self, iq: int, *, mesh, agree: bool) -> jax.Array:
        from common.host_spill import safe_delete
        out = jnp.zeros((1, self._n_mu, int(self.shape[2])), self.dtype, device=NamedSharding(mesh, ROWS))
        scatter = _scatter_rows_local_program(mesh, self._chunk_loc)
        base = int(iq) * self._n_chunks
        try:
            for c in range(self._n_chunks):
                if c + 1 < self._n_chunks and self.tier != "device":
                    self._inner.prefetch(base + c + 1)
                ch = self._inner.get_device(base + c, base + c + 1, mesh_xy=mesh, copy_if_resident=True, agree=agree)
                try:
                    out = scatter(out, ch, everywhere(np.int32(c * self._chunk_loc), mesh))
                finally:
                    safe_delete(ch)
        except BaseException:
            safe_delete(out)
            raise
        return out

    def get_device(
        self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False,
        copy_if_resident: bool = False, agree: bool | None = None,
    ) -> jax.Array:
        del copy_if_resident
        from common.host_spill import safe_delete
        from common.q_store import update_q_span
        q0_i = int(q0)
        q1_i = q0_i + 1 if q1 is None else int(q1)
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        eff_agree = (self.tier == "disk") if agree is None else bool(agree)
        if q1_i - q0_i == 1:
            out = self._reassemble_1q(q0_i, mesh=mesh, agree=eff_agree)
        else:
            out = jnp.zeros((q1_i - q0_i, self._n_mu, int(self.shape[2])), self.dtype, device=NamedSharding(mesh, ROWS))
            try:
                for idx, iq in enumerate(range(q0_i, q1_i)):
                    one = self._reassemble_1q(iq, mesh=mesh, agree=eff_agree)
                    try:
                        out = update_q_span(out, one, idx, mesh)
                    finally:
                        safe_delete(one)
            except BaseException:
                safe_delete(out)
                raise
        if consume:
            self.release_slot(q0_i, q1_i)
        return out

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        if self._n_q_logical == 0:
            if consume:
                self._inner.release()
            return jnp.zeros(self.shape, self.dtype, device=self.sharding)
        out = self.get_device(0, self._n_q_logical, consume=consume)
        if consume and self.tier == "device":
            self._inner.release()
        return out

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows=None, consume: bool = False):
        from common.host_spill import safe_delete
        from common.q_store import slice_subtile
        full = self.materialize_device(consume=consume)
        try:
            return slice_subtile(full, r0, s_mu, c0, s_nu, sharding_out, q_rows=q_rows)
        finally:
            safe_delete(full)


@lru_cache(maxsize=16)
def _mix_window_program(mesh, spec: P, band_dim: int, first: int, n_win: int):
    """Contract ``sum_{i=first}^{first+n_win-1} mix[k, i-first, a] * arr[..., i, ...]`` into sharding ``spec``."""
    from lxkit import ordered_psum

    band_axis = spec[band_dim] if band_dim < len(spec) else None
    if band_axis is not None and not isinstance(band_axis, str):
        raise ValueError(f"_mix_window_program: unsupported band sharding {band_axis!r} on axis {band_dim}")
    p_band = int(mesh.shape[band_axis]) if isinstance(band_axis, str) else 1

    def _forces_mix_window(arr_loc, mix_win):
        nb_loc = int(arr_loc.shape[band_dim])
        more = int(mix_win.shape[2])
        if band_axis is None or p_band <= 1:
            sub = lax.slice_in_dim(arr_loc, first, first + n_win, axis=band_dim)
            return (
                jnp.einsum("kia,kism->kasm", mix_win, sub)
                if band_dim == 1
                else jnp.einsum("kia,ksmi->ksma", mix_win, sub)
            )
        r = lax.axis_index(band_axis)
        g_lo = r * nb_loc
        w_loc = min(nb_loc, n_win)
        ov_lo = jnp.maximum(g_lo, jnp.int32(first))
        r_start = jnp.clip(ov_lo - g_lo, jnp.int32(0), jnp.int32(nb_loc - w_loc))
        sub = lax.dynamic_slice_in_dim(arr_loc, r_start, w_loc, axis=band_dim)
        g_sub = g_lo + r_start + jnp.arange(w_loc, dtype=jnp.int32)
        rel = g_sub - jnp.int32(first)
        in_win = (rel >= 0) & (rel < n_win)
        mix_sub = jnp.take(mix_win, jnp.where(in_win, rel, jnp.int32(n_win)), axis=1, mode="fill", fill_value=0.0)
        part = (
            jnp.einsum("kia,kism->kasm", mix_sub, sub)
            if band_dim == 1
            else jnp.einsum("kia,ksmi->ksma", mix_sub, sub)
        )
        new_all = ordered_psum(part, band_axis)
        more_loc = more // p_band
        return lax.dynamic_slice_in_dim(new_all, r * more_loc, more_loc, axis=band_dim)

    return _compiled(mesh, _forces_mix_window, (spec, REP), spec)


@lru_cache(maxsize=8)
def _behind_program(mesh, by_band, by_point, both: bool, first: int, n_win: int):
    """The orbitals at the points, by band and (``both``) by point, with ``sum_i mix[i, a] psi_i`` behind them."""
    from common.staged_reshard import concatenate_sharded_axis

    mix_rows = _mix_window_program(mesh, by_band, 1, first, n_win)
    mix_cols = _mix_window_program(mesh, by_point, 3, first, n_win) if both else None
    sh_band = NamedSharding(mesh, by_band)
    if both:
        sh_point = NamedSharding(mesh, by_point)

        def forces_append_states_both(rows, columns, mix):
            r_new = mix_rows(rows, mix)
            c_new = mix_cols(columns, mix)
            return (
                concatenate_sharded_axis((rows, r_new), 1, mesh, by_band),
                concatenate_sharded_axis((columns, c_new), 3, mesh, by_point),
            )
        return jax.jit(forces_append_states_both, out_shardings=(sh_band, sh_point))

    def forces_append_states_rows(rows, mix):
        r_new = mix_rows(rows, mix)
        return concatenate_sharded_axis((rows, r_new), 1, mesh, by_band)
    fn = jax.jit(forces_append_states_rows, out_shardings=sh_band)
    return lambda rows, _columns, mix: (fn(rows, mix), None)


class _Laps(bt.Laps):
    """Tells about every step that took long, for runs of many minutes."""

    def __call__(self, name: str, *arrays, sync: bool = False) -> None:
        before = self.last
        super().__call__(name, *arrays, sync=sync)
        if self.last - before > _LONG:
            log.info(f"    {name}: {self.last - before:.0f} s")


def uneven_in_time(wfn, weights, energy=None) -> float:
    """Largest TRS violation of ``weights`` ``(n_k, n)``: ``k <-> -k`` asymmetry plus multiplet spread."""
    from common.kpoint_utils import match_kpoints_periodic
    from ..degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets

    w = np.asarray(weights, dtype=np.float64)
    k = np.asarray(wfn.kvecs(k="full_bz"), float)
    opposite, _ = match_kpoints_periodic(k, k, sign=+1, tol=1.0e-6, require_bijection=True)
    scale = max(float(np.abs(w).max()), 1.0e-300)
    diff = float(np.abs(w[opposite] - w).max() / scale)

    e_arr = energy if energy is not None else getattr(wfn, "energy", None)
    if e_arr is not None:
        e_np = np.asarray(e_arr, dtype=np.float64)
        n_w = int(w.shape[1])
        if e_np.ndim == 2 and e_np.shape[0] == w.shape[0] and e_np.shape[1] >= n_w:
            w_avg = average_within_degenerate_sets(w, e_np[:, :n_w], TOL_DEGENERACY_RY)
            diff = max(diff, float(np.abs(w - w_avg).max() / scale))
            if e_np.shape[1] > n_w and n_w > 0:
                # Detect a multiplet split at the truncation boundary: any active band in :n_w
                # degenerate with an omitted band >= n_w (implicit weight 0) breaks constancy.
                tail_e = e_np[:, n_w:]
                for ik in range(w.shape[0]):
                    nz = np.flatnonzero(np.abs(w[ik]) > 1.0e-12 * scale)
                    if nz.size == 0:
                        continue
                    t_min = float(np.min(tail_e[ik]))
                    cand = nz[e_np[ik, nz] >= t_min - TOL_DEGENERACY_RY]
                    if cand.size == 0:
                        continue
                    hit = np.any(np.abs(e_np[ik, cand, None] - tail_e[ik, None, :]) <= TOL_DEGENERACY_RY, axis=1)
                    if np.any(hit):
                        diff = max(diff, float(np.max(np.abs(w[ik, cand[hit]])) / scale))
    elif int(getattr(wfn, "nspinor", 1)) == 2:
        # Without energies on nspinor=2, Kramers doublets at TRIM k = -k cannot be checked; fail closed
        # unless weights are constant across bands at every TRIM k-point.
        trim_rows = np.flatnonzero(opposite == np.arange(len(k)))
        for ik in trim_rows:
            row_w = w[int(ik)]
            if row_w.size > 1 and float(np.max(np.abs(row_w - row_w[0]))) > 1.0e-12 * scale:
                return 1.0
    return diff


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
    def _stack_spread(total, w, x):
        return tuple(t + w[r] * x for r, t in enumerate(total))
    kw = {"donate_argnums": (0,)} if donate else {}
    return _compiled(mesh, _stack_spread, ((FACE,) * count, REP, FACE), (FACE,) * count, **kw)


@lru_cache(maxsize=16)
def _collect_program(mesh, count: int, donate: bool = True):
    """Fused ``shard_map``: ``x + sum_r w[r, q] * parts[r]`` with fixed arity ``count = len(parts)``."""
    def _stack_collect(x, w, parts):
        acc = x
        for r, p in enumerate(parts):
            acc = acc + w[r][:, None, None] * p
        return acc
    kw = {"donate_argnums": (0,)} if donate else {}
    return _compiled(mesh, _stack_collect, (FACE, REP, (FACE,) * count), FACE, **kw)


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

    Defaults to off-device ``waits=True`` mirror-half :class:`common.q_store.PackedHermitianQStore`
    (host RAM or scratch disk when host RAM is tight), freeing 15–22 GB/GPU on production supercells.
    Compactly sizes the backing store to ``n * len(rows)`` when ``rows`` is given, bounds simultaneous
    waiting disk-spill file descriptors in :meth:`add`, and handles partial-written multi-q spans safely.
    """

    waiting = ()                                                    # (weights, q, stack of parts) that are not mixed yet

    def __init__(
        self, prep: "Preparation", n: int, *,
        readonly_ok: bool = False, waits: bool = True, rows=None, hermitian: bool = True,
    ):
        from common.q_sweep import allocate_q_spill_output
        self.prep, self.n, self.written, self.waiting = prep, int(n), set(), []
        self.real = bool(prep.real.all())
        self.hermitian = bool(hermitian)
        kind = np.float64 if self.real else np.complex128
        self._row_offset = 0 if rows is None else int(rows.start)
        self._row_stride = int(prep.n_q) if rows is None else len(rows)
        self.slots = self.n * self._row_stride
        itemsize = np.dtype(kind).itemsize
        full_size = float(self.slots) * prep.n_mu**2 * itemsize / prep.mesh.size
        dev_tier = (not waits) and prep.roomy(full_size)
        want_pack = bool(self.hermitian and not dev_tier)
        pack_shape = hermitian_pack_shape(prep.n_mu, prep.mesh) if want_pack else None
        if pack_shape is not None:
            size = float(self.slots) * float(pack_shape[0]) * float(pack_shape[1]) * itemsize / prep.mesh.size
        else:
            size = full_size
        shape = (self.slots, prep.n_mu, prep.n_mu)
        live_host = (
            0.0
            if dev_tier
            else (
                prep._live_host_bytes()
                if hasattr(prep, "_live_host_bytes")
                else sum(s.promised for s in prep.stacks)
            )
        )
        self.store = allocate_q_spill_output(
            shape, kind, NamedSharding(prep.mesh, FACE), tag="forces", as_q_store=True, qm_bytes=size,
            live_host_bytes=live_host, scratch_dir=_prep_scratch_dir(prep),
            tier="device" if dev_tier else None, hermitian_pack=want_pack,
        )
        if readonly_ok and self.store.tier == "host" and hasattr(self.store, "readonly_ok"):
            self.store.readonly_ok = True
        self.host_bytes = size if self.store.tier == "host" else 0.0
        prep.stacks.add(self)
        aside_h = prep._aside_host_bytes() if hasattr(prep, "_aside_host_bytes") else (
            prep._fields_host_bytes() if hasattr(prep, "_fields_host_bytes") else 0.0
        )
        prep.receipt["host_gb_per_rank"] = round(max(
            prep.receipt.get("host_gb_per_rank", 0.0),
            (sum(s.host_bytes for s in prep.stacks) + aside_h) / 1e9,
        ), 3)

    @property
    def _packed(self) -> bool:
        return bool(self.store is not None and getattr(self.store, "is_packed", False))

    @property
    def _pack_shape(self) -> tuple[int, int] | None:
        return self.store.pack_shape if self._packed else None

    @property
    def promised(self) -> float:
        """Bytes per device of host memory that are not written yet."""
        if self.prep is None or self.store.tier != "host":
            return 0.0
        return self.host_bytes * (1.0 - len(self.written) / max(1, self.slots))

    def _slot(self, row: int, iq: int) -> int:
        rel = int(iq) - self._row_offset
        if rel < 0 or rel >= self._row_stride:
            raise IndexError(
                f"Stack q-index {iq} outside allocated window "
                f"[{self._row_offset}, {self._row_offset + self._row_stride})"
            )
        return int(row) * self._row_stride + rel

    def _row_pack_shape(self, row: int) -> tuple[int, int] | None:
        del row
        return self._pack_shape

    def _slot_matrix_bytes(self, rows) -> float:
        """Bytes per device of one stored slot (packed or unpacked) for ``rows``."""
        elem = 8.0 if self.real else 16.0
        ps = self._pack_shape
        if ps is not None:
            return elem * len(rows) * float(ps[0]) * float(ps[1]) / self.prep.mesh.size
        return self.prep.matrix(rows)

    def _host_slot_ref(self, row: int, iq: int):
        """Return ``(store, slot_idx)`` if ``(row, iq)`` is host-RAM-backed, ``None`` if unwritten, else ``False``."""
        if self.store.tier != "host":
            return False
        if (row, iq) not in self.written:
            return None
        return self.store, self._slot(row, iq)

    def _prefetch_row(self, row: int, rows) -> None:
        """Lookahead prefetch of all written slots of ``row`` in ``rows`` on non-device stores."""
        if self.store is None or self.store.tier == "device":
            return
        slots = [self._slot(row, iq) for iq in rows if (row, iq) in self.written]
        if slots:
            self.store.prefetch(slots if len(slots) > 1 else slots[0])

    def _read_rows(self, row: int, rows, *, packed: bool):
        """Read ``rows`` of ``row`` handling all-unwritten, all-written, and partially-written spans safely."""
        from common.host_spill import safe_delete_owned
        from common.q_store import update_q_span
        prep = self.prep
        use_packed = bool(packed and self._packed)
        tail = self._pack_shape if use_packed else (prep.n_mu, prep.n_mu)
        dt = np.float64 if self.real else np.complex128
        flags = [(row, iq) in self.written for iq in rows]
        if not any(flags):
            return jnp.zeros((len(rows), *tail), dt, device=NamedSharding(prep.mesh, FACE))
        agree = bool(self.store.tier == "disk")
        reader = self.store.get_packed_device if use_packed else self.store.get_device
        if all(flags):
            s0 = self._slot(row, rows.start)
            return reader(s0, s0 + len(rows), copy_if_resident=True, agree=agree)
        out = jnp.zeros((len(rows), *tail), dt, device=NamedSharding(prep.mesh, FACE))
        n_r, i = len(flags), 0
        while i < n_r:
            if not flags[i]:
                i += 1
                continue
            j = i + 1
            while j < n_r and flags[j]:
                j += 1
            s0 = self._slot(row, rows.start + i)
            part = reader(s0, s0 + (j - i), copy_if_resident=True, agree=agree)
            try:
                out = update_q_span(out, part, i, prep.mesh)
            finally:
                safe_delete_owned(part, self.store.raw)
            i = j
        return out

    def _get_raw(self, row: int, rows):
        """Read raw stored ``(len(rows), p_h, p_w)`` (packed) or ``(len(rows), n_mu, n_mu)`` on ``store.dtype``."""
        return self._read_rows(row, rows, packed=True)

    def _put_raw(self, row: int, rows, x, *, writer=None) -> None:
        """Write raw packed (or unpacked) device tensor ``x`` directly into ``self.store``."""
        slot0 = self._slot(row, rows.start)
        put_fn = self.store.put_packed_device if self._packed else self.store.put_device
        if writer is not None:
            put_fn(slot0, x, delete=True, writer=writer)
        else:
            put_fn(slot0, x, delete=True)
            if self.store.tier == "disk":
                self.store.flush(agree=True)
        self.written.update((row, iq) for iq in rows)

    def put(self, row: int, rows, x, weight=None, *, keep: bool = False, writer=None) -> None:
        """``x`` ``(q, n, n)`` for the q in ``rows``; times ``weight[iq]``.  It is gone then, unless the caller ``keep``s it."""
        self.settle()
        given, x = x, algebra.in_field(x, self.prep.mesh, real=self.real)
        if weight is not None:
            w = everywhere(np.asarray(weight)[rows.start:rows.stop, None, None], self.prep.mesh)
            x = x * w
        delete = not (keep and x is given)
        slot0 = self._slot(row, rows.start)
        if writer is not None:
            self.store.put_device(slot0, x, delete=delete, writer=writer)
        else:
            self.store.put_device(slot0, x, delete=delete)
            if self.store.tier == "disk":
                self.store.flush(agree=True)
        self.written.update((row, iq) for iq in rows)

    def get(self, row: int, rows):
        """The same, real where all these q equal their opposites."""
        from common.host_spill import safe_delete
        self.settle()
        prep = self.prep
        if not any((row, iq) in self.written for iq in rows):
            return _empty(prep, rows)
        raw = self._read_rows(row, rows, packed=False)
        out = algebra.in_field(raw, prep.mesh, real=bool(prep.real[rows.start:rows.stop].all()))
        if out is not raw:
            safe_delete(raw)
        return out

    def all_q(self, row: int):
        """Matrix ``row`` of every q, real if every q equals its opposite."""
        return self.get(row, range(self.prep.n_q))

    def mixed(self, weights, rows) -> list:
        """``sum_l weights[r, l] x_l`` for every ``r``.  A single one is made in host RAM of what lies there."""
        from common.host_spill import safe_delete_owned
        from common.q_store import HostQStore
        self.settle()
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
        pack_shapes = {self._row_pack_shape(l_idx) for l_idx in host_l} if host_l else set()
        can_combine_host = (
            len(host_l) > 1
            and len(w_np) == 1
            and len(pack_shapes) == 1
            and (next(iter(pack_shapes)) is None or not np.iscomplexobj(w_np))
        )
        # One mixture costs the host as much time as the way of its rows to the devices, several cost it as many times that.
        if can_combine_host:
            ps = next(iter(pack_shapes))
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
                        slot_map = (
                            store_l.get_packed_host(slot_idx, agree=False)
                            if getattr(store_l, "is_packed", False)
                            else store_l.get_host(slot_idx, agree=False)
                        )
                        row_slots.append(slot_map)
                        any_written = True
                slot_maps_by_q.append(row_slots)
            if any_written:
                comb_shape = (
                    (len(rows), ps[0], ps[1])
                    if ps is not None
                    else (len(rows), self.prep.n_mu, self.prep.n_mu)
                )
                total = HostQStore.combine_slots_to_device(
                    slot_maps_by_q,
                    w_np[:, host_l],
                    global_shape=comb_shape,
                    out_dtype=out_dtype,
                    sharding=NamedSharding(self.prep.mesh, FACE),
                )
                if ps is not None:
                    unpack = unpack_hermitian_face_program(self.prep.mesh)
                    unpacked = []
                    for p_arr in total:
                        u_arr = unpack(p_arr)
                        safe_delete_owned(p_arr, u_arr)
                        unpacked.append(u_arr)
                    total = unpacked
            else:
                total = [_empty(self.prep, rows, dtype=out_dtype) for _ in range(len(w_np))]
            rem = other_l
        else:
            total = [_empty(self.prep, rows, dtype=out_dtype) for _ in range(len(w_np))]
            rem = active
        if rem:
            total_t = tuple(total)
            n_out = len(total_t)
            store_raw = getattr(getattr(self, "store", None), "raw", None)
            for idx, l_idx in enumerate(rem):
                if idx + 1 < len(rem):
                    self._prefetch_row(rem[idx + 1], rows)
                x = self.get(l_idx, rows)
                try:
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
                finally:
                    safe_delete_owned(x, store_raw)
            total = list(total_t)
        return total

    def add(self, weights, rows, parts) -> None:
        """``x_l += (weight of q) sum_r weights[r, l] parts[r]``.

        On the host the parts wait for :meth:`settle`: the times and powers of a stack would each go through memory for every
        frequency, 27 matrices of 0.8 GB on each of four devices with 368 atoms, while the devices are idle.
        On disk tier, auto-settles once ``_MAX_WAITING_DISK_BLOCKS`` waiting blocks accumulate to bound open FDs.
        """
        from common.q_store import AsyncQStoreWriter
        w_np = np.asarray(weights)
        if not (w_np.any() and parts):
            return
        if self.store.tier == "device":
            self._add_now(w_np, rows, parts)
            return
        held = Stack(self.prep, len(parts), readonly_ok=True, waits=True, rows=rows, hermitian=self.hermitian)
        try:
            with AsyncQStoreWriter(held.store) as writer:
                for r, x in enumerate(parts):
                    held.put(r, rows, x, keep=True, writer=writer)
        except BaseException:
            held.release()
            raise
        self.waiting.append((w_np, rows, held))
        disk_waiting = sum(
            1 for *_, h in self.waiting if getattr(getattr(h, "store", None), "tier", None) == "disk"
        )
        if disk_waiting >= _MAX_WAITING_DISK_BLOCKS:
            self.settle()

    def _add_now(self, w_np, rows, parts) -> None:
        from common.q_store import AsyncQStoreWriter
        q, parts_t = self.prep.q_weight[rows.start:rows.stop], tuple(parts)
        n_parts = len(parts_t)
        packed_io = bool(
            self._packed
            and parts_t
            and tuple(int(d) for d in parts_t[0].shape[1:]) == self._pack_shape
            and not np.iscomplexobj(w_np)
        )
        l_active = [int(l_idx) for l_idx in np.flatnonzero(np.any(w_np, axis=0))]
        if not l_active:
            return
        with AsyncQStoreWriter(self.store) as writer:
            for idx, l_i in enumerate(l_active):
                if idx + 1 < len(l_active):
                    self._prefetch_row(l_active[idx + 1], rows)
                x = self._get_raw(l_i, rows) if packed_io else self.get(l_i, rows)
                w_mat = np.ascontiguousarray(w_np[:, l_i, None] * q[None, :])
                res_dt = jnp.result_type(x.dtype, w_mat.dtype, *(p.dtype for p in parts_t))
                can_donate = (
                    x.dtype == res_dt
                    and not any(p is x for p in parts_t)
                    and getattr(getattr(x, "sharding", None), "spec", None) == FACE
                )
                out = _collect_program(self.prep.mesh, n_parts, donate=can_donate)(
                    x, everywhere(w_mat, self.prep.mesh), parts_t,
                )
                if packed_io:
                    self._put_raw(l_i, rows, out, writer=writer)
                else:
                    self.put(l_i, rows, out, writer=writer)

    def settle(self) -> None:
        """Mixes the parts that wait on the devices, as many at a time as there is room for, and adds them."""
        from common.host_spill import safe_delete
        from lxkit import memory
        if not self.waiting:
            return
        room = memory.room_or_none(bucketed=True)
        waiting, self.waiting = self.waiting, []
        released: set[int] = set()
        try:
            for rows, same in groupby(waiting, key=lambda entry: entry[1]):
                parts = [(w[r], held, r) for w, _, held in same for r in range(held.n)]
                all_packed = (
                    self._packed
                    and all(held._packed and held._pack_shape == self._pack_shape for _, held, _ in parts)
                    and not any(np.iscomplexobj(w) for w, _, _ in parts)
                )
                mat_bytes = self._slot_matrix_bytes(rows) if all_packed else self.prep.matrix(rows)
                most = len(parts) if room is None else max(1, int(0.8 * room / mat_bytes) - 2)
                rem_uses: dict[int, int] = {}
                for _, held, _ in parts:
                    rem_uses[id(held)] = rem_uses.get(id(held), 0) + 1
                for i in range(0, len(parts), most):
                    some = parts[i:i + most]
                    nxt = parts[i + most:i + 2 * most]
                    for _, held_n, r_n in nxt:
                        held_n._prefetch_row(r_n, rows)
                    p_batch = [
                        held._get_raw(r, rows) if all_packed else held.get(r, rows)
                        for _, held, r in some
                    ]
                    try:
                        self._add_now(np.stack([w for w, *_ in some]), rows, p_batch)
                    finally:
                        safe_delete(*p_batch)
                    for _, held, _ in some:
                        hid = id(held)
                        rem_uses[hid] -= 1
                        if rem_uses[hid] == 0 and hid not in released:
                            held.release()
                            released.add(hid)
            if self.store is not None and self.store.tier == "disk":
                self.store.flush(agree=True)
        finally:
            for *_, held in waiting:
                if id(held) not in released:
                    held.release()
                    released.add(id(held))

    def release(self) -> None:
        for *_, held in self.waiting:
            held.release()
        self.waiting = []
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

    def settle(self) -> None:
        for part in self.parts:
            part.settle()

    def _row_pack_shape(self, row: int) -> tuple[int, int] | None:
        a, b = self.parts
        return a._row_pack_shape(row) if row < a.n else b._row_pack_shape(row - a.n)

    def _host_slot_ref(self, row: int, iq: int):
        a, b = self.parts
        return a._host_slot_ref(row, iq) if row < a.n else b._host_slot_ref(row - a.n, iq)

    def _prefetch_row(self, row: int, rows) -> None:
        a, b = self.parts
        if row < a.n:
            a._prefetch_row(row, rows)
        else:
            b._prefetch_row(row - a.n, rows)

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
                 keep_handoff: bool = False, handoff_defer_frame: bool = False,
                 keep_carrier_reuse: bool = False):
        from symmetry_maps import QirrOperator, q_negation_index
        self.wfns, self.wfn, self.meta, self.config, self.mesh = wfns, wfn, meta, config, mesh_xy
        self.sym, self.device_budget, self.states = sym, float(device_budget_bytes()), states
        op, self.qids = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
        self.q_neg = np.asarray(q_negation_index((int(meta.nkx), int(meta.nky), int(meta.nkz))), np.int64)
        trs_wfn = getattr(wfn, "trs_holds", False)
        trs_sym = getattr(sym, "trs_allowed", False)
        self.trs_holds = bool(trs_wfn) and bool(trs_sym)
        nspin = int(getattr(wfn, "nspin", getattr(meta, "nspin_wfnfile", 1)))
        if nspin != 1:
            raise ValueError(
                f"GATE forces_spin: got: nspin = {nspin} (collinear spin-polarized WFN); "
                "want: nspin == 1 (spin-unpolarized or non-magnetic spinor); "
                "why: forces assume a single spin channel with factor g_s = 2 / nspinor; "
                "fix: use a spin-unpolarized WFN (nspin = 1) or disable forces.")
        nspinor = int(getattr(wfn, "nspinor", getattr(meta, "nspinor_wfnfile", 1)))
        nspinor_meta = int(getattr(meta, "nspinor_wfnfile", nspinor))
        if nspinor != nspinor_meta:
            raise ValueError(
                f"GATE forces_spin: got: wfn.nspinor = {nspinor} != meta.nspinor_wfnfile = {nspinor_meta}; "
                "want: identical spinor counts on WFN and Meta; "
                "why: spin degeneracy g_s = 2 / nspinor and spinor operators must agree across metadata; "
                "fix: rebuild Meta from the same WFN.h5.")
        if not self.trs_holds:
            gate = "forces_magnetic_soc" if nspinor == 2 else "forces_trs"
            raise ValueError(
                f"GATE {gate}: got: nspinor = {nspinor} with trs_holds = {self.trs_holds} "
                "(time-reversal symmetry absent or unverified); "
                "want: time-reversal-symmetric WFN and SymMaps (wfn.trs_holds = True and sym.trs_allowed = True); "
                "why: forces require time-reversal symmetry (and non-magnetic xc kernels); "
                "fix: use a non-magnetic WFN with time-reversal symmetry or disable forces.")
        if hasattr(wfn, "kvecs") and callable(wfn.kvecs):
            from common.kpoint_utils import match_kpoints_periodic
            k_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
            try:
                match_kpoints_periodic(k_full, k_full, sign=+1, tol=1.0e-6, require_bijection=True)
            except ValueError as exc:
                raise ValueError(
                    f"GATE forces_kgrid: got: k-grid is not inversion-closed under k -> -k ({exc}); "
                    "want: an inversion-closed k-grid (for every k, -k mod G is present); "
                    "why: forces pair (k, q) with (-k, -q) under time-reversal symmetry; "
                    "fix: use an unshifted or inversion-symmetric k-grid.") from exc
        self.n_q, self.n_mu = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
        self.q_weight = np.asarray(op.star_sizes(), float) / int(sym.nk_tot)
        self.g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        self.receipt, self.stacks = dict(seconds={}), WeakSet()
        self.lap = _Laps(self.receipt["seconds"])
        self._keep_handoff = bool(keep_handoff)
        self._handoff_defer_frame = bool(handoff_defer_frame)
        self._handoff_atom_states = None
        self._frame_h_inv = None
        self._keep_carrier_reuse = bool(keep_carrier_reuse)
        self._carrier_reuse: dict | None = None
        self._atoms_set0 = None
        self._atoms_set1 = None
        self._local_functions_set0 = None
        self._local_functions_set1 = None
        self._dyson_target_bytes = None
        self._fields_aside_host_bytes = 0.0
        self._closure_aside_host_bytes = 0.0
        self._other_aside_host_bytes = 0.0
        self._closure_ref = None
        self._has_bt_window = False
        self._bt_n_external = 0
        self._bt_n_internal = 0
        self._odd_part = 0.0
        self.real = np.zeros(self.n_q, bool)
        self._fixed_q = np.zeros(self.n_q, bool)
        self._frame_real = np.zeros(self.n_q, bool)
        self.crystal = self.potentials = self.fields = self.frame = self.closure = self.stored = None
        want_bt_sigma = bool(self._keep_handoff and bt.internal_electrons_enabled(config))
        if carriers is not None:
            n_ext = int(carriers.shape[1])
            levels = read_levels(wfns, wfn, meta, n_external=0)
            if n_ext > int(levels.n_stored):
                raise ValueError(
                    f"GATE forces_carriers: got: carriers spans {n_ext} bands > {levels.n_stored} stored bands; "
                    f"want: carriers.shape[1] <= {levels.n_stored}; why: carrier weights must live in the stored "
                    "bands; fix: raise number_bands or narrow the carrier band window.")
            n_use = max(int(levels.occupation.shape[1]), n_ext)
            if n_use > int(levels.occupation.shape[1]):
                pad = n_use - int(levels.occupation.shape[1])
                levels = replace(
                    levels,
                    energy=np.asarray(levels.band_energy[:, :n_use], float),
                    occupation=np.pad(levels.occupation, ((0, 0), (0, pad))),
                    scf_occupation=np.pad(levels.scf_occupation, ((0, 0), (0, pad))),
                )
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
        from ..degen_average import TOL_DEGENERACY_RY
        n_avail = int(levels.band_energy.shape[1])
        if 0 < int(levels.n_stored) < n_avail:
            e_all = np.asarray(levels.band_energy, dtype=np.float64)
            edge_gap = np.abs(e_all[:, int(levels.n_stored)] - e_all[:, int(levels.n_stored) - 1])
            if float(np.ptp(e_all)) > 0.0 and bool(np.any(edge_gap < TOL_DEGENERACY_RY)):
                min_gap_ev = float(edge_gap.min()) * RYD_TO_EV
                raise ValueError(
                    f"GATE forces_multiplet_split: got: n_stored = {levels.n_stored} splits a degenerate "
                    f"multiplet (gap {min_gap_ev:.2e} eV < {TOL_DEGENERACY_RY * RYD_TO_EV:.2e} eV); "
                    "want: a clean gap between band n_stored - 1 and n_stored at every k; "
                    "why: splitting a degenerate subspace between stored bands and closure breaks gauge "
                    "invariance; fix: adjust number_bands to include the complete multiplet.")
        self.n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
        energy, shift = levels.band_energy[:, :levels.n_stored], getattr(wfn, "level_shift", None)
        if shift is not None:                                       # filled levels that G and W see elsewhere
            s_arr = np.asarray(shift, dtype=np.float64)
            n_s = min(len(s_arr), int(levels.n_stored))
            self.shift = np.zeros(energy.shape, dtype=np.float64)
            self.shift[:, :n_s] = s_arr[:n_s]
            energy = energy + self.shift
            self.levels = levels = replace(levels, top_ry=float(energy[:, :self.n_occ].max()))
        self.energy = energy - levels.top_ry
        self.gap = float(self.energy[:, self.n_occ:].min())
        if np.abs(levels.occupation[:, :self.n_occ] - 1.0).max() > 1e-6 or not self.gap > 0.0:
            raise ValueError(
                f"GATE forces_insulator: got: partly filled bands or a gap of {self.gap * RYD_TO_EV:.3f} "
                "eV; want: every band full or empty; why: the times resolve transitions from the gap up, "
                "and a Fermi surface moves with the atoms; fix: a system with a gap.")
        from common.collectives import is_host_spill
        from common.host_spill import safe_delete, spill_tree_to_host
        stored = reader = None
        local_parked = None
        local_host_b = 0.0
        try:
            reader = bt._zeta_reader(zeta_source, meta, mesh_xy)
            with timing.section("forces.orbitals", announce=True, label="Forces: orbital tables"):
                self.crystal = build_crystal(
                    wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=self.receipt,
                    kernel_tol=_KERNEL_TOL,
                )
                self._atoms_set0 = getattr(self.crystal, "atoms", None)
                self._atoms_set1 = self._atoms_set0
                # What single states need later goes before the fields come: its local functions stay for the closure,
                # the rest waits on the host for LorraX's own Sigma.
                singles = getattr(self.crystal, "atom_states", None)
                if singles is not None:
                    self.crystal = replace(self.crystal, atom_states=None)
                    self.local_functions = singles.local
                    self._local_functions_set0 = self.local_functions
                    self._local_functions_set1 = self.local_functions
                    parts = (singles.g, singles.fold, singles.c)
                    if self._has_bt_window:
                        self._handoff_atom_states = btm.AtomStates(
                            singles.own, *spill_tree_to_host(parts, is_leaf=is_host_spill), singles.shift, singles.n_r)
                    else:
                        safe_delete(*parts)
                if self._keep_carrier_reuse:
                    from .. import band_tail_fields as btf
                    self._carrier_reuse = {
                        "alias_free": bool(btf.is_alias_free_wfn_grid(self.crystal.blocks.index, self.crystal.grid)),
                    }
                self.lap("orbital tables")
            # L3-f: park local_functions before _stored_moments & _fields (untouched until Closure.__init__).
            if isinstance(self.local_functions, jax.Array) and not self.local_functions.is_deleted():
                loc_arr = self.local_functions
                self.local_functions = None
                self._local_functions_set0 = None
                self._local_functions_set1 = None
                local_parked, local_host_b = self._park_arrays(
                    (loc_arr,), tag="forces_local_functions", kind="other",
                )
                del loc_arr
            with _bind_live_stages(meta):
                with timing.section("forces.moments", announce=True, label="Forces: moments"):
                    from common.q_store import AsyncQStoreWriter
                    self.potentials = bt.Potentials(
                        self.crystal, op, wfn, meta, config,
                        zeta_source=zeta_source, mesh_xy=mesh_xy, reader=reader,
                    )
                    reader = None
                    if self.n_q > 0 and hasattr(self.potentials, "prefetch"):
                        self.potentials.prefetch(0)
                    stored = bt._stored_moments(
                        wfns, meta, config, levels, self.qids, mesh_xy, available_device_bytes=0.0,
                    )
                    self.lap("stored moments", *([stored.raw] if getattr(stored, "is_resident", False) else []))
                    self.real = np.zeros(self.n_q, bool)                    # q = -q, and so are its matrices (under TRS)
                    self._fields(V_q)
                    self.potentials.close()
                    #: Moments of the stored bands and (``closure``) of all: row ``4 set + kappa``.
                    n_moment_sets = 2 if (self.n_sets >= 2 or self._keep_carrier_reuse) else 1
                    self.stored = Stack(self, 4 * n_moment_sets, readonly_ok=True, waits=True)
                    with AsyncQStoreWriter(self.stored.store) as writer:
                        for rows in self.groups:
                            for row in range(4 * self.n_sets):
                                self.stored.put(row, rows, stored.get_device(
                                    row * self.n_q + rows.start, row * self.n_q + rows.stop), writer=writer)
                    stored.release()
                    stored = None
            # Drop closure-moment OrbitalSetG intermediates (keeping g_tables!).
            old_sets = self.crystal.sets
            self.crystal = self.potentials.crystal = replace(self.crystal, sets=[])
            if old_sets:
                safe_delete(*(a for s in old_sets for a in (s.theta, s.constant, s.kernel)))
            if local_parked is not None:
                parked_tmp, local_parked = local_parked, None
                restored_loc = self._restore_arrays(parked_tmp, local_host_b, kind="other")[0]
                local_host_b = 0.0
                self.local_functions = restored_loc
                self._local_functions_set0 = restored_loc
                self._local_functions_set1 = restored_loc
            #: Whether time reversal holds AND q and -q are both in the sum (or all q are TRIM):
            #: then time reversal maps every term at (k, q) to its conjugate at (-k, -q).
            all_trim = all(int(row) == int(self.q_neg[int(row)]) for row in self.qids)
            self.even = bool(self.trs_holds) and ((bool(self.real.all()) and all_trim) or self.n_q == int(sym.nk_tot)) and (
                carriers is None or uneven_in_time(wfn, carriers, energy=self.energy) < 1.0e-6)
        except BaseException as exc:
            if local_parked is not None:
                self._discard_parked(local_parked, local_host_b, kind="other")
                local_parked = None
                local_host_b = 0.0
            if stored is not None:
                stored.release()
            if reader is not None:
                reader[-1](type(exc), exc, exc.__traceback__)
            potentials, self.potentials = getattr(self, "potentials", None), None
            if potentials is not None and callable(getattr(potentials, "close", None)):
                potentials.close(type(exc), exc, exc.__traceback__)
            self.release()
            raise

    def _detach_stack_store(self, attr: str, *, keep_rows: int | None = None):
        """Detach and return the ``QStore`` of ``getattr(self, attr)``, freeing any trailing rows."""
        from common.q_store import DeviceQStore, slice_q_span
        stack = getattr(self, attr, None)
        if stack is None:
            return None
        stack.settle()
        setattr(self, attr, None)
        self.stacks.discard(stack)
        stack.prep = None
        store = stack.store
        stack.store = None
        if store is None:
            return None
        if keep_rows is not None and int(keep_rows) < int(store.n_q):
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

    @property
    def dyson_target_bytes(self) -> float:
        """Per-device GW Dyson HBM ceiling (bytes) governing parking, chunking, and tile caps."""
        override = getattr(self, "_dyson_target_bytes", None)
        if override is not None:
            return float(override)
        budget = float(getattr(self, "device_budget", 0.0) or 0.0)
        mesh = getattr(self, "mesh", None)
        p_sz = max(1, int(mesh.size)) if mesh is not None else 1
        return dyson_ceiling_bytes(
            int(getattr(self, "n_mu", 0) or 0),
            int(getattr(self, "n_q", 1) or 1),
            p_sz,
            budget,
        )

    @dyson_target_bytes.setter
    def dyson_target_bytes(self, value: float | None) -> None:
        self._dyson_target_bytes = None if value is None else float(value)

    def aside_needed(self) -> bool:
        """Whether ``aside()`` parking must engage (never short-circuited by ``roomy()`` under large budgets)."""
        budget = float(getattr(self, "device_budget", 0.0) or 0.0)
        target = float(self.dyson_target_bytes)
        if budget > 0.0 and target < budget - 1.0:
            return True
        roomy_fn = getattr(self, "roomy", None)
        return not (callable(roomy_fn) and roomy_fn())

    def _aside_counter_attr(self, kind: str) -> str:
        if kind == "fields":
            return "_fields_aside_host_bytes"
        if kind == "closure":
            return "_closure_aside_host_bytes"
        return "_other_aside_host_bytes"

    def _record_host_peak(self) -> None:
        receipt = getattr(self, "receipt", None)
        if isinstance(receipt, dict):
            stacks_h = sum(s.host_bytes for s in getattr(self, "stacks", ()))
            receipt["host_gb_per_rank"] = round(max(
                receipt.get("host_gb_per_rank", 0.0),
                (stacks_h + self._aside_host_bytes()) / 1e9,
            ), 3)

    def _park_arrays(
        self, arrays, *, tag: str, kind: str = "other", live_host_bytes: float | None = None,
    ):
        """Park ``arrays`` via :class:`common.q_sweep.ParkedArraySet` with unified host-RAM accounting."""
        from common.q_sweep import ParkedArraySet
        live_host = (
            float(live_host_bytes)
            if live_host_bytes is not None
            else self._live_host_bytes(
                exclude_fields=(kind == "fields"),
                exclude_closure=(kind == "closure"),
            )
        )
        parked = ParkedArraySet.park(
            arrays,
            mesh=getattr(self, "mesh", None),
            live_host_bytes=live_host,
            tag=tag,
            scratch_dir=_prep_scratch_dir(self),
            delete=True,
        )
        host_b = float(parked.host_bytes)
        if host_b > 0.0:
            attr = self._aside_counter_attr(kind)
            setattr(self, attr, float(getattr(self, attr, 0.0)) + host_b)
            self._record_host_peak()
        return parked, host_b

    def _restore_arrays(self, parked, host_bytes: float, *, kind: str = "other") -> list:
        """Restore a :class:`ParkedArraySet` created by :meth:`_park_arrays` and release its host-RAM credit."""
        if host_bytes > 0.0:
            attr = self._aside_counter_attr(kind)
            setattr(self, attr, max(0.0, float(getattr(self, attr, 0.0)) - float(host_bytes)))
        return parked.restore(consume=True)

    def _discard_parked(self, parked, host_bytes: float, *, kind: str = "other") -> None:
        """Release a :class:`ParkedArraySet` without restoring (error cleanup path)."""
        if host_bytes > 0.0:
            attr = self._aside_counter_attr(kind)
            setattr(self, attr, max(0.0, float(getattr(self, attr, 0.0)) - float(host_bytes)))
        parked.release()

    @contextmanager
    def park_aside(self, arrays, *, tag: str, kind: str = "other", live_host_bytes: float | None = None):
        """Park ``arrays`` off GPU for the body and restore them into a mutable ``restored`` list on exit."""
        arrs = list(arrays)
        if not arrs:
            yield []
            return
        parked, host_b = self._park_arrays(arrs, tag=tag, kind=kind, live_host_bytes=live_host_bytes)
        restored: list = []
        try:
            yield restored
        finally:
            restored.extend(self._restore_arrays(parked, host_b, kind=kind))

    def _register_closure(self, closure) -> None:
        """Track the active :class:`Closure` weakly for unparked ``aside`` host-RAM reserve accounting."""
        self._closure_ref = weakref.ref(closure)

    @staticmethod
    def _resident_array_bytes(arr, p_sz: int) -> float:
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            return float(arr.nbytes) / float(max(1, p_sz))
        return 0.0

    def _fields_host_bytes(self) -> float:
        """Per-device host RAM bytes currently held by QStore-backed or ``fields_aside``-parked ``fields``."""
        from common.q_store import is_q_store
        fields_h = 0.0
        f = getattr(self, "fields", None)
        if is_q_store(f) and f.tier == "host":
            p_sz = max(1, int(self.mesh.size)) if getattr(self, "mesh", None) is not None else 1
            fields_h = float(f.nbytes_total()) / float(p_sz)
        return fields_h + float(getattr(self, "_fields_aside_host_bytes", 0.0))

    def _aside_host_bytes(self) -> float:
        """Per-device host RAM bytes currently held by ``fields``, ``Closure.aside``, and other parked pools."""
        return (
            self._fields_host_bytes()
            + float(getattr(self, "_closure_aside_host_bytes", 0.0))
            + float(getattr(self, "_other_aside_host_bytes", 0.0))
        )

    def _unparked_aside_reserve_bytes(
        self, *, exclude_fields: bool = False, exclude_closure: bool = False,
    ) -> float:
        """Per-device bytes of currently GPU-resident ``fields`` + ``closure`` atoms that will park to host.

        Returns ``0.0`` when ``not self.aside_needed()`` and excludes any buffer already parked or spilled
        off GPU so already-committed host pages are never double-subtracted from ``MemAvailable``.
        """
        from common.q_store import is_q_store
        if not self.aside_needed():
            return 0.0
        p_sz = max(1, int(self.mesh.size)) if getattr(self, "mesh", None) is not None else 1
        reserve = 0.0
        if not exclude_fields:
            f = getattr(self, "fields", None)
            if is_q_store(f):
                if f.is_resident and not f.is_deleted():
                    reserve += float(f.nbytes_total()) / float(p_sz)
            else:
                reserve += self._resident_array_bytes(f, p_sz)
        if not exclude_closure:
            clos_ref = getattr(self, "_closure_ref", None)
            clos = clos_ref() if callable(clos_ref) else None
            if clos is not None:
                if not bool(getattr(clos, "_aside_parked", False)):
                    c_atoms = getattr(getattr(clos, "crystal", None), "atoms", None)
                    reserve += self._resident_array_bytes(getattr(c_atoms, "basis", None), p_sz)
                    reserve += self._resident_array_bytes(getattr(clos, "local", None), p_sz)
                    reserve += self._resident_array_bytes(getattr(clos, "b", None), p_sz)
            else:
                c_atoms = getattr(getattr(self, "crystal", None), "atoms", None)
                reserve += self._resident_array_bytes(getattr(c_atoms, "basis", None), p_sz)
                reserve += self._resident_array_bytes(getattr(self, "local_functions", None), p_sz)
        return reserve

    def _live_host_bytes(
        self, *, exclude_fields: bool = False, exclude_closure: bool = False,
    ) -> float:
        """Uncommitted per-device host bytes not yet reflected in ``MemAvailable`` for QDiskSpill accounting."""
        from common.q_store import is_q_store
        promised_stacks = sum(s.promised for s in self.stacks)
        promised_fields = 0.0
        f = getattr(self, "fields", None)
        if not exclude_fields and is_q_store(f) and f.tier == "host" and not f.is_deleted():
            p_sz = max(1, int(self.mesh.size)) if getattr(self, "mesh", None) is not None else 1
            n_loc = max(1, len(self.mesh.local_devices)) if getattr(self, "mesh", None) is not None else 1
            total_per_dev = float(f.nbytes_total()) / float(p_sz)
            committed_per_dev = float(f.host_resident_bytes()) / float(n_loc)
            promised_fields = max(0.0, total_per_dev - committed_per_dev)
        return (
            promised_stacks
            + promised_fields
            + self._unparked_aside_reserve_bytes(
                exclude_fields=exclude_fields, exclude_closure=exclude_closure,
            )
        )

    def fields_is_chunked(self) -> bool:
        """True iff ``self.fields`` is stored as a row-chunked :class:`ChunkedFieldsQStore`."""
        return isinstance(getattr(self, "fields", None), ChunkedFieldsQStore)

    def fields_1q_shape(self) -> tuple[int, int, int]:
        """Logical ``(1, n_mu, n_G)`` shape of one ``q``-point of ``self.fields`` without device H2D."""
        f = getattr(self, "fields", None)
        if f is None:
            return (1, int(self.n_mu), 0)
        return (1, int(f.shape[1]), int(f.shape[2]))

    def get_fields_1q(self, iq: int, *, copy_if_resident: bool = False) -> tuple:
        """Return ``(f_1q, owned)`` for ``q``-point ``iq`` (array, QStore, or ChunkedFieldsQStore)."""
        from common.q_store import is_q_store, slice_q_span
        f = getattr(self, "fields", None)
        if f is None:
            return None, False
        if is_q_store(f):
            arr = f.get_device(
                int(iq), int(iq) + 1, mesh_xy=self.mesh,
                copy_if_resident=copy_if_resident, agree=(f.tier == "disk"),
            )
            owned = bool(copy_if_resident or (not f.is_resident) or (arr is not getattr(f, "raw", None)))
            return arr, owned
        if (not copy_if_resident) and int(f.shape[0]) == 1 and int(iq) == 0:
            return f, False
        arr = slice_q_span(f, int(iq), 1, self.mesh)
        return arr, (arr is not f)

    def fields_chunks(self, iq: int):
        """Yield ``(c_lo, valid_loc, chunk_loc, chunk_arr, owned)`` across ``mu``-row chunks of ``q=iq``."""
        f = getattr(self, "fields", None)
        if f is None:
            return
        if isinstance(f, ChunkedFieldsQStore):
            for c_lo, valid_loc, chunk_loc, ch in f.iter_chunks(int(iq)):
                yield c_lo, valid_loc, chunk_loc, ch, True
            return
        arr, owned = self.get_fields_1q(int(iq), copy_if_resident=False)
        n_loc = int(arr.shape[1]) // max(1, int(self.mesh.size))
        yield 0, n_loc, n_loc, arr, owned

    def fields_for(self, rows):
        """Return device slice ``(len(rows), nu, n_G)`` for ``q`` in ``rows`` (array or QStore)."""
        from common.q_store import is_q_store
        f = getattr(self, "fields", None)
        if f is None:
            return None
        if is_q_store(f):
            return f.get_device(
                rows.start, rows.stop, copy_if_resident=True, agree=(f.tier == "disk"),
            )
        return f[rows.start:rows.stop]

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
        release_spill_tree(fields)
        self._fields_aside_host_bytes = 0.0
        self._closure_aside_host_bytes = 0.0
        self._other_aside_host_bytes = 0.0
        self._closure_ref = None
        atoms_s1, self._atoms_set1 = getattr(self, "_atoms_set1", None), None
        atoms_s0, self._atoms_set0 = getattr(self, "_atoms_set0", None), None
        cur_atoms = getattr(getattr(self, "crystal", None), "atoms", None)
        if atoms_s1 is not None and atoms_s1 is not cur_atoms and atoms_s1 is not atoms_s0:
            release_spill_tree(atoms_s1, is_leaf=is_host_spill)
        reuse, self._carrier_reuse = getattr(self, "_carrier_reuse", None), None
        if isinstance(reuse, dict) and reuse.get("own") is not None:
            release_spill_tree(reuse["own"], is_leaf=is_host_spill)
        ast, self._handoff_atom_states = getattr(self, "_handoff_atom_states", None), None
        if ast is not None:
            release_spill_tree((ast.g, ast.fold, ast.c), is_leaf=is_host_spill)
        potentials, self.potentials = getattr(self, "potentials", None), None
        if potentials is not None and callable(getattr(potentials, "close", None)):
            potentials.close()
        crystal, self.crystal = getattr(self, "crystal", None), None
        if crystal is not None and callable(getattr(crystal, "release", None)):
            crystal.release()
        loc_s1, self._local_functions_set1 = getattr(self, "_local_functions_set1", None), None
        loc_s0, self._local_functions_set0 = getattr(self, "_local_functions_set0", None), None
        if loc_s1 is not None and loc_s1 is not self.local_functions and loc_s1 is not loc_s0:
            safe_delete(loc_s1)
        if loc_s0 is not None and loc_s0 is not self.local_functions:
            safe_delete(loc_s0)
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
            FORCES_FREE * self.device_budget, FORCES_RESERVE * self.matrix(self.groups[0]))

    def short(self, rows, held: int) -> bool:
        """Whether there is no room for the work of a stage, of which ``held`` matrices of these q are there already."""
        from lxkit import memory
        room = memory.room_or_none(bucketed=True)
        return room is not None and room < (_WORK - held) * self.matrix(rows)

    def blocks(self, n: int, rows, held: int) -> list:
        """``n`` samples in blocks; ``held`` matrices of these q per sample may be on the devices at once."""
        from lxkit import memory
        matrix = self.matrix(rows)
        room = min(_BLOCK * self.device_budget, memory.room(bucketed=False) - _WORK * matrix)
        size = max(1, int(room / (held * matrix)))
        return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]

    @contextmanager
    def fields_aside(self, least: float = 0.0):
        """The fields, the largest array on the devices, wait on host RAM (or scratch disk if tight) if another stage needs room.

        ``least``: the part of the effective HBM ceiling that they must take, for short stages where the way costs more than it saves.
        """
        from common.q_store import DeviceQStore, is_q_store
        if self.fields is None or (is_q_store(self.fields) and not self.fields.is_resident) or not self.aside_needed():
            yield
            return
        x = self.fields
        was_dev_store = is_q_store(x)
        chunk_meta = (
            (x._n_q_logical, x._n_mu, x._n_chunks, x.readonly_ok)
            if isinstance(x, ChunkedFieldsQStore)
            else None
        )
        p_sz = max(1, int(self.mesh.size)) if getattr(self, "mesh", None) is not None else 1
        parked_bytes = (
            float(x.nbytes_total()) / float(p_sz) if was_dev_store else float(x.nbytes) / float(p_sz)
        )
        eff_target = min(
            float(getattr(self, "device_budget", 0.0) or 0.0),
            float(self.dyson_target_bytes),
        )
        if parked_bytes < float(least) * eff_target:
            yield
            return
        self.fields = None
        mesh_restore = getattr(x, "mesh_xy", None) or getattr(self, "mesh", None)
        arr_raw = x.raw if was_dev_store else x
        try:
            parked, host_parked = self._park_arrays((arr_raw,), tag="forces_fields_aside", kind="fields")
        except BaseException:
            if not (isinstance(arr_raw, jax.Array) and arr_raw.is_deleted()):
                self.fields = x
            raise
        del x, arr_raw
        try:
            yield
        finally:
            restored = self._restore_arrays(parked, host_parked, kind="fields")[0]
            if chunk_meta is not None:
                n_q_l, n_mu_l, n_ch_l, ro_ok = chunk_meta
                inner = DeviceQStore(restored, mesh_xy=mesh_restore)
                wrapped = ChunkedFieldsQStore(
                    inner, n_q=n_q_l, n_mu=n_mu_l, n_chunks=n_ch_l, mesh_xy=mesh_restore,
                )
                wrapped.readonly_ok = ro_ok
                self.fields = wrapped
            elif was_dev_store:
                self.fields = DeviceQStore(restored, mesh_xy=mesh_restore)
            else:
                self.fields = restored

    def run(self, stage, operands, *tables, **static):
        n_grp = int(operands[0].shape[0]) if (operands and getattr(operands[0], "ndim", 0) >= 1) else int(self.n_q)
        whole = n_grp > 1 and algebra.group_width(n_grp, self.n_mu, self.mesh) > 1
        return algebra.run_stage(stage, self.mesh, operands, *tables, **static, whole=whole)

    def _build_carrier_reuse_atoms(self) -> dict:
        """Lazily build and cache per-rank nonlocal projector powers for ``update_carriers``."""
        from common.collectives import gather_to_host
        from common.host_spill import safe_delete, safe_delete_owned
        from psp.pseudos import load_pseudopotentials_agreed
        from psp.species import extract_species
        from psp.vnl_ops import build_vnl_setup
        from .. import band_tail_crystal as btc, band_tail_fields as btf

        crystal = self.crystal
        ham = crystal.hamiltonian
        proj = ham.projectors
        grid = tuple(int(v) for v in crystal.grid)
        ns = int(self.wfn.nspinor)
        cart = (
            np.asarray(crystal._cart_host, dtype=np.float64)
            if getattr(crystal, "_cart_host", None) is not None
            else np.asarray(btc.here(ham.cart), dtype=np.float64)
        )
        g_cart_dev = (
            ham.g_cart if ham.g_cart is not None else btm.box_momenta_device(grid, cart)
        )
        t_dev = None
        try:
            base_dir = getattr(self.config, "input_dir", None) or "."
            pseudos, _ = load_pseudopotentials_agreed(
                getattr(self.config, "_pseudo_dir", None) or base_dir, base_dir, mesh=self.mesh,
            )
            species_list = extract_species(pseudos)
            setup = build_vnl_setup(
                self.wfn, pseudos=pseudos, nspinor=ns, derivatives=False, build_compact=False,
                species_list=species_list, q_max=1.02 * np.sqrt(4.0 * float(self.wfn.ecutwfc)),
            )
            share = btc._Share.of(
                int(setup.atom_tau.shape[0]), self.mesh,
                order=getattr(crystal, "atom_order", None),
            )
            n_at = int(proj.n_atoms)
            index_host = np.asarray(gather_to_host(proj.index), dtype=np.int32)[:n_at]
            pos_cand = crystal.atom_positions_for_waves()
            pos_host = (
                np.asarray(gather_to_host(proj.position), dtype=np.float64)[:n_at]
                if pos_cand is None else np.asarray(pos_cand, dtype=np.float64)[:n_at]
            )
            counts_all = np.asarray(gather_to_host(proj.counts), dtype=np.int32)[:n_at]
            slot_arr = np.array([s if s < share.n_atoms else -1 for s in share.places], dtype=np.int32)
            valid, safe = slot_arr >= 0, np.maximum(slot_arr, 0)
            indices_own_arr = np.where(valid[:, None], index_host[safe], np.int32(0))
            pos_own_arr = np.where(valid[:, None, None], pos_host[safe], 0.0)
            counts_own_arr = np.where(valid, counts_all[safe], 0).astype(np.int32)
            rows_p = btc._ProjectorRows.of(setup, grid, cart, 4.0 * float(self.wfn.ecutwfc))
            cells = np.ravel_multi_index(tuple((rows_p.g % np.asarray(grid)).T), grid)
            t_dev = jnp.sum(g_cart_dev * g_cart_dev, axis=0).reshape(grid)
            b_own_dev, c_own_dev = btc.own_projector_powers(
                rows_p, share.own, ham.v_scf - self.levels.top_ry, cart=cart, cells=cells, t=t_dev,
                indices=indices_own_arr, counts=counts_own_arr, mesh=self.mesh,
            )
        finally:
            safe_delete(t_dev)
            safe_delete_owned(g_cart_dev, ham.g_cart)
        own = btm.OwnAtoms(
            tuple(share.own), indices_own_arr, pos_own_arr, b_own_dev, c_own_dev,
            btc._kinds(share, getattr(setup, "atom_z", None)),
        )
        alias_free = bool(btf.is_alias_free_wfn_grid(crystal.blocks.index, grid))
        reuse = {
            "own": own,
            "share": share,
            "index_host": index_host,
            "pos_host": pos_host,
            "counts_all": counts_all,
            "alias_free": alias_free,
        }
        self._carrier_reuse = reuse
        return reuse

    def update_carriers(self, carriers, *, states=None) -> None:
        """Swap carrier/exciton weights reusing crystal, frame, fields, and set-0 moments.

        Recomputes ONLY set-1 closure moments (rows 4..7 via ``btf.moment_program(..., 1)`` plus
        ``btf.atom_projection_program`` / ``btf.atom_moments_program`` when nonlocal atoms are present)
        and set-1 stored moments (rows 4..7 via ``bt._stored_moments(..., only_set1=True)``).
        """
        from common.collectives import is_host_spill
        from common.host_spill import release_spill_tree, safe_delete, safe_delete_owned
        from common.q_store import AsyncQStoreWriter, is_q_store
        from .. import band_tail_crystal as btc, band_tail_fields as btf
        from ..band_tail_crystal import (
            _FUNCTIONS_PER_ORBITAL,
            load_orbital_blocks,
            process_world,
            shard_atoms_and_sphere_kernels,
        )

        n_ext = int(carriers.shape[1])
        if n_ext > int(self.levels.n_stored):
            raise ValueError(
                f"GATE forces_carriers: got: carriers spans {n_ext} bands > {self.levels.n_stored} stored bands; "
                f"want: carriers.shape[1] <= {self.levels.n_stored}; why: carrier weights must live in the stored "
                "bands; fix: raise number_bands or narrow the carrier band window."
            )
        reuse = getattr(self, "_carrier_reuse", None) or {}
        own = reuse.get("own")
        share = reuse.get("share")
        if getattr(self.crystal, "atoms", None) is not None and (share is None or own is None):
            if not bool(getattr(self, "_keep_carrier_reuse", False)):
                raise ValueError(
                    "GATE forces_carrier_reuse: got: update_carriers() called on a Preparation with nonlocal "
                    "atoms without cached carrier-reuse projector state; want: Preparation(..., keep_carrier_reuse=True) "
                    "or ForceSession(..., allow_dynamic_states=True); why: recomputing set-1 sphere kernels requires "
                    "retained own/share projector data; fix: enable keep_carrier_reuse=True or allow_dynamic_states=True."
                )
            reuse = self._build_carrier_reuse_atoms()
            own = reuse.get("own")
            share = reuse.get("share")

        # Overwriting rows 4..7 with carrier moments invalidates any sigma_band_tail handoff window.
        self._has_bt_window = False
        self._bt_n_external = 0
        self._bt_n_internal = 0
        ast_h, self._handoff_atom_states = getattr(self, "_handoff_atom_states", None), None
        if ast_h is not None:
            if hasattr(ast_h, "g") and hasattr(ast_h, "fold") and hasattr(ast_h, "c"):
                release_spill_tree((ast_h.g, ast_h.fold, ast_h.c), is_leaf=is_host_spill)
            else:
                release_spill_tree(ast_h, is_leaf=is_host_spill)

        levels = self.levels
        n_use = max(int(levels.occupation.shape[1]), n_ext)
        if n_use > int(levels.occupation.shape[1]):
            pad = n_use - int(levels.occupation.shape[1])
            levels = replace(
                levels,
                energy=np.asarray(levels.band_energy[:, :n_use], float),
                occupation=np.pad(levels.occupation, ((0, 0), (0, pad))),
                scf_occupation=np.pad(levels.scf_occupation, ((0, 0), (0, pad))),
            )
        p = np.zeros(levels.occupation.shape, dtype=np.float64)
        p[:, :n_ext] = np.asarray(carriers, dtype=np.float64) * len(carriers)
        self.levels = replace(levels, window=p, n_internal=levels.n_stored)
        self.carriers = self.levels.window
        self.states = states

        all_trim = all(int(row) == int(self.q_neg[int(row)]) for row in self.qids)
        self.even = bool(self.trs_holds) and ((bool(self.real.all()) and all_trim) or self.n_q == int(self.sym.nk_tot)) and (
            uneven_in_time(self.wfn, carriers, energy=self.energy) < 1.0e-6
        )

        # Ensure closure & stored stacks have 8 rows (preserving rows 0..3 when upgrading from 4).
        for attr in ("closure", "stored"):
            st = getattr(self, attr, None)
            if st is not None and int(st.n) < 8:
                upgraded = Stack(self, 8, readonly_ok=True, waits=True)
                try:
                    with AsyncQStoreWriter(upgraded.store) as writer:
                        for rows in self.groups:
                            for row_idx in range(4):
                                upgraded.put(row_idx, rows, st.get(row_idx, rows), writer=writer)
                except BaseException:
                    upgraded.release()
                    raise
                st.release()
                setattr(self, attr, upgraded)

        crystal = self.crystal
        grid = tuple(int(v) for v in crystal.grid)
        n_r = int(np.prod(grid))
        n_k = int(self.levels.energy.shape[0])
        ns = int(self.wfn.nspinor)
        ranks = process_world(self.mesh)
        index_host = reuse.get("index_host")
        pos_host = reuse.get("pos_host")
        counts_all = reuse.get("counts_all")
        alias_free = bool(reuse.get("alias_free", False))

        blocks = crystal.blocks
        if int(blocks.n_bands) < n_use or int(blocks.k_crys.shape[0]) != n_k:
            if hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()
            proj = crystal.hamiltonian.projectors
            n_at_tot = int(getattr(proj, "n_atoms", 0) if proj is not None else 0)
            n_s_est = int(proj.index.shape[1]) if (proj is not None and hasattr(proj, "index")) else 0
            n_at_pad = (-(-n_at_tot // ranks) * ranks) if n_at_tot > 0 else 0
            per_orb_b = 16.0 * (_FUNCTIONS_PER_ORBITAL * n_r + 2 * n_at_pad * n_s_est) * ns
            blocks = load_orbital_blocks(
                self.wfn, self.levels.energy, mesh=self.mesh, grid=grid,
                per_orbital_bytes=per_orb_b, k_spec="full_bz",
            )
            alias_free = bool(btf.is_alias_free_wfn_grid(blocks.index, grid))
            if self._carrier_reuse is not None:
                self._carrier_reuse["alias_free"] = alias_free
            self.crystal = replace(crystal, blocks=blocks, levels=self.levels, k_star=None)
            if self.potentials is not None:
                self.potentials.crystal = self.crystal
            crystal = self.crystal
        else:
            self.crystal = replace(crystal, levels=self.levels)
            if self.potentials is not None:
                self.potentials.crystal = self.crystal
            crystal = self.crystal

        k_chunk = blocks.k_chunk_size(blocks.n_bands)
        n_padded = None if share is None else len(share.places) * ranks
        table = k_sh = u = atoms_s1 = ast_1 = local_s1 = None
        set1_list = None
        try:
            table, _, u = blocks.tables(
                [p], crystal.hamiltonian, n_at_padded=n_padded, return_diag=False,
                nk_norm=n_k, g_grid=crystal.g_grid, g_tables=crystal.g_tables,
                alias_free=alias_free, k_chunk=k_chunk,
            )
            if share is None:
                blocks.release_device_cache()
            if share is not None and own is not None:
                weights_use = blocks.per_slot(np.stack([p])) / float(n_k)
                u = btc.orbitals_by_few(
                    u, own, blocks, weights_use, unit=self.levels.edge_ry, tol=float(_KERNEL_TOL), mesh=self.mesh,
                )
                orbitals = (blocks.k_crys, blocks.k_of, blocks.per_slot(self.levels.energy), u)
                atoms_s1, k_sh, ast_1, left_out, _ = shard_atoms_and_sphere_kernels(
                    orbitals=orbitals, own=own, share=share, n_r=n_r, e_ref=self.levels.top_ry,
                    weights=weights_use,
                    unit=self.levels.edge_ry, tol=float(_KERNEL_TOL), orbital_tol=float(_KERNEL_TOL),
                    band_of=blocks.band_of, index_host=index_host, pos_host=pos_host,
                    counts_all=counts_all, grid=grid,
                    mesh_xy=self.mesh, k_star=None, gather_wyckoff_reps=False,
                )
                del orbitals
                u = None
                blocks.release_device_cache()
                if ast_1 is not None:
                    local_s1 = getattr(ast_1, "local", None)
                    safe_delete(ast_1.g, ast_1.fold)
                    safe_delete_owned(ast_1.c, getattr(own, "c", None))
                    ast_1 = None
                btc.check_orbitals(left_out, float(_KERNEL_TOL))
            else:
                if hasattr(u, "close"):
                    u.close()
                release_spill_tree(u, is_leaf=is_host_spill)
                u = None
                atoms_s1 = None
            set1_list = btf.build_orbital_sets_g(
                table, k_sh, atoms_s1, crystal.g_grid, crystal.g_tables,
                mesh=self.mesh, long_waves=crystal.long_waves, alias_free=alias_free,
                theta_is_g=True, kernels_sharded=(atoms_s1 is not None),
            )
            safe_delete(table, k_sh)
            table = k_sh = None

            # Update _atoms_set1 and _local_functions_set1 (releasing any prior distinct set-1 state;
            # never touching _atoms_set0 / _local_functions_set0 / self.local_functions).
            prev_s1 = getattr(self, "_atoms_set1", None)
            if prev_s1 is not None and prev_s1 is not self._atoms_set0 and prev_s1 is not crystal.atoms:
                release_spill_tree(prev_s1, is_leaf=is_host_spill)
            self._atoms_set1 = atoms_s1 if atoms_s1 is not None else self._atoms_set0
            prev_loc_s1 = getattr(self, "_local_functions_set1", None)
            loc_s0 = getattr(self, "_local_functions_set0", None)
            if prev_loc_s1 is not None and prev_loc_s1 is not loc_s0 and prev_loc_s1 is not self.local_functions:
                safe_delete(prev_loc_s1)
            self._local_functions_set1 = local_s1

            fields_is_qs = is_q_store(self.fields)
            fields_raw = getattr(self.fields, "raw", None) if fields_is_qs else self.fields
            with AsyncQStoreWriter(self.closure.store) as writer:
                for iq in range(self.n_q):
                    paired = bool(self.real[iq])
                    f_iq = self.fields_for(range(iq, iq + 1))
                    f_use = f_iq
                    try:
                        if paired and jnp.iscomplexobj(f_use):
                            spec = getattr(getattr(f_use, "sharding", None), "spec", ROWS)
                            f_real = real_rows_sharded_program(self.mesh, spec)(f_use)
                            safe_delete_owned(f_use, fields_raw)
                            f_use = f_real
                        waves, _ = self.potentials.waves(iq)
                        blk = self.potentials._block_units(paired, 20 + 24 * 1)
                        mom = btf.moment_program(
                            self.mesh, self.potentials.plan, blk, paired, 1,
                        )(f_use, waves, tuple(set1_list))
                        try:
                            if atoms_s1 is not None:
                                at_blk = self.potentials._block_units(paired, 4.0)
                                on_atoms = btf.atom_projection_program(
                                    self.mesh, self.potentials.plan, at_blk, paired,
                                )(f_use, waves, atoms_s1.index, atoms_s1.basis)
                                try:
                                    mom_nl = btf.atom_moments_program(self.mesh, 1)(
                                        mom, on_atoms, tuple(s.kernel for s in set1_list),
                                    )
                                    if mom_nl is not mom:
                                        safe_delete(mom)
                                        mom = mom_nl
                                finally:
                                    safe_delete(on_atoms)
                            for kappa in range(4):
                                self.closure.put(4 + kappa, range(iq, iq + 1), mom[kappa:kappa + 1], writer=writer)
                        finally:
                            safe_delete(mom)
                    finally:
                        if f_use is not f_iq:
                            safe_delete_owned(f_use, fields_raw)
                        safe_delete_owned(f_iq, fields_raw)
            with _bind_live_stages(self.meta):
                stored1 = bt._stored_moments(
                    self.wfns, self.meta, self.config, self.levels, self.qids, self.mesh,
                    available_device_bytes=0.0, only_set1=True,
                )
                try:
                    with AsyncQStoreWriter(self.stored.store) as writer:
                        for rows in self.groups:
                            for kappa in range(4):
                                self.stored.put(
                                    4 + kappa, rows,
                                    stored1.get_device(kappa * self.n_q + rows.start, kappa * self.n_q + rows.stop),
                                    writer=writer,
                                )
                finally:
                    stored1.release()
            self.lap("carrier moments update")
        except BaseException:
            if atoms_s1 is not None and atoms_s1 is not getattr(self, "_atoms_set1", None):
                release_spill_tree(atoms_s1, is_leaf=is_host_spill)
            if local_s1 is not None and local_s1 is not getattr(self, "_local_functions_set1", None):
                safe_delete(local_s1)
            if ast_1 is not None:
                safe_delete(ast_1.g, ast_1.fold, getattr(ast_1, "local", None))
                safe_delete_owned(ast_1.c, getattr(own, "c", None))
            raise
        finally:
            if hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()
            safe_delete(table, k_sh)
            if hasattr(u, "close"):
                u.close()
            release_spill_tree(u, is_leaf=is_host_spill)
            if set1_list:
                safe_delete(*(a for s in set1_list for a in (s.theta, s.constant, s.kernel)))

    def _fields(self, V_q) -> None:
        """``F`` of every q as rows ``(n_q, nu, n_G)``, their frame ``h`` and closure moments."""
        from common.host_spill import safe_delete_owned
        from common.q_store import AsyncQStoreWriter, is_q_store, slice_q_span, update_q_span
        from ..v_source import VSource
        mesh, potentials, self.fields = self.mesh, self.potentials, None
        coulomb = VSource.of(V_q, mesh_xy=mesh).store
        groups = self.groups
        trs = bool(getattr(self, "trs_holds", False))
        # Determine self.real across ALL q before constructing frame/closure Stacks (P2-4)
        # so multi-q TRIM grids allocate float64 (2x smaller). Gate on TRS so magnetic SOC
        # systems without TRS never assume real matrices at q = -q.
        all_trim = trs and all(potentials.fixed(iq) for iq in range(self.n_q))
        cached_v: dict[int, object] = {}
        cached_bytes = 0.0
        fixed_by_group: list[list[bool]] = []
        try:
            if all_trim:
                paired_mask = [_is_paired_q(potentials, iq) for iq in range(self.n_q)]
                if all(paired_mask):
                    coulomb_is_real = not np.issubdtype(np.dtype(coulomb.dtype), np.complexfloating)
                    if coulomb_is_real:
                        self.real[:] = True
                        fixed_by_group = [[True] * len(rows) for rows in groups]
                    else:
                        for g_idx, rows in enumerate(groups):
                            v = coulomb.get_device(rows.start, rows.stop, mesh_xy=mesh)
                            fixed = [potentials.fixed(iq) and bool(r)
                                     for iq, r in zip(rows, algebra.real_matrices(v, mesh, bt._REAL_TOL))]
                            self.real[rows.start:rows.stop] = [f and paired_mask[iq] for iq, f in zip(rows, fixed)]
                            fixed_by_group.append(fixed)
                            v_bytes = float(len(rows)) * 16.0 * float(self.n_mu * self.n_mu) / max(1, int(mesh.size))
                            if g_idx == 0 or (coulomb.tier != "device" and self.roomy(cached_bytes + v_bytes)):
                                cached_v[g_idx] = v
                                cached_bytes += v_bytes
                            else:
                                safe_delete_owned(v, coulomb.raw)
                            if not all(fixed):
                                break
            keep_real_fields = bool(all_trim and self.real.all() and int(self.wfn.nspinor) == 1)
            # frame h_sub = V l^{-H} q(P) and h_inv = q(P) l^{-1} are Cholesky-derived (triangular, NOT Hermitian).
            self.frame = Stack(self, 1, readonly_ok=True, hermitian=False)
            if getattr(self, "_keep_handoff", False) and not getattr(self, "_handoff_defer_frame", False):
                self._frame_h_inv = Stack(self, 1, readonly_ok=True, hermitian=False)
            n_moment_sets = 2 if (self.n_sets >= 2 or getattr(self, "_keep_carrier_reuse", False)) else 1
            self.closure = Stack(self, 4 * n_moment_sets, readonly_ok=True, waits=True)
            stores = [self.frame.store, self.closure.store]
            if getattr(self, "_frame_h_inv", None) is not None:
                stores.append(self._frame_h_inv.store)
            with AsyncQStoreWriter(stores) as writer:
                for g_idx, rows in enumerate(groups):
                    v = cached_v.pop(g_idx, None)
                    if v is not None:
                        fixed = fixed_by_group[g_idx]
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
                    safe_delete_owned(v, coulomb.raw)
                    if not algebra.all_finite([frame["h_sub"], frame["h_inv"]], mesh):
                        raise ValueError(
                            "GATE forces_coulomb: got: a Coulomb matrix between interpolation vectors that is not "
                            "positive; want: V_q = zeta^+ v zeta; why: the fields are normalized with it; fix: "
                            "rebuild zeta and V.")
                    for i, iq in enumerate(rows):
                        f, waves, paired, odd = potentials.make(iq, slice_q_span(frame["h_inv"], i, 1, mesh),
                                                                real=fixed[i])
                        if iq + 1 < self.n_q and hasattr(potentials, "prefetch"):
                            potentials.prefetch(iq + 1)
                        self._odd_part = max(float(getattr(self, "_odd_part", 0.0)), float(odd))
                        moments = potentials.closure(f, waves, paired)
                        for row in range(4 * self.n_sets):
                            self.closure.put(row, range(iq, iq + 1), moments[row:row + 1], writer=writer)
                        self.real[iq] = paired
                        if self.fields is not None:
                            fields_is_cplx = np.issubdtype(np.dtype(self.fields.dtype), np.complexfloating)
                            if fields_is_cplx:
                                keep_real_fields = False
                            elif jnp.iscomplexobj(f):
                                if paired:
                                    spec = getattr(getattr(f, "sharding", None), "spec", ROWS)
                                    f_real = real_rows_sharded_program(mesh, spec)(f)
                                    safe_delete_owned(f, f_real)
                                    f = f_real
                                else:
                                    raise ValueError(
                                        f"Preparation._fields: real-fields container received non-paired "
                                        f"complex field at q={iq}"
                                    )
                        if not (keep_real_fields and not jnp.iscomplexobj(f)):
                            f = f if jnp.iscomplexobj(f) else complex_rows(f, waves.partner, mesh)
                        if self.fields is None:                         # allocate once for ALL n_q >= 1 (no Gamma bypass)
                            p_sz = max(1, int(mesh.size))
                            n_mu_f = int(f.shape[1])
                            n_loc_f = n_mu_f // p_sz
                            fields_1q_bytes = (
                                float(np.prod(f.shape[1:], dtype=float))
                                * float(np.dtype(f.dtype).itemsize) / float(p_sz)
                            )
                            total_fields_bytes = float(self.n_q) * fields_1q_bytes
                            eff_target = float(self.dyson_target_bytes)
                            if eff_target <= 0.0:
                                eff_target = float(getattr(self, "device_budget", 0.0) or 0.0)
                            need_chunked = (
                                eff_target > 0.0
                                and fields_1q_bytes > _FIELDS_CHUNK_TRIGGER_FRAC * eff_target
                                and n_loc_f > 1
                            )
                            if need_chunked:
                                from common.q_sweep import allocate_q_spill_output
                                chunk_cap = min(
                                    _FIELDS_CHUNK_MAX_BYTES,
                                    max(1.0, _FIELDS_CHUNK_TRIGGER_FRAC * eff_target),
                                )
                                k_chunks = min(n_loc_f, max(2, int(math.ceil(fields_1q_bytes / chunk_cap))))
                                chunk_loc = -(-n_loc_f // k_chunks)
                                k_chunks = -(-n_loc_f // chunk_loc)
                                inner_store = allocate_q_spill_output(
                                    (self.n_q * k_chunks, p_sz * chunk_loc, int(f.shape[2])),
                                    f.dtype, f.sharding,
                                    tag="forces_fields", as_q_store=True,
                                    live_host_bytes=self._live_host_bytes(),
                                    scratch_dir=_prep_scratch_dir(self), tier=None,
                                )
                                self.fields = ChunkedFieldsQStore(
                                    inner_store, n_q=self.n_q, n_mu=n_mu_f, n_chunks=k_chunks, mesh_xy=mesh,
                                )
                                if self.fields.tier == "host" and hasattr(self.fields, "readonly_ok"):
                                    self.fields.readonly_ok = True
                                self._record_host_peak()
                            elif eff_target > 0.0 and total_fields_bytes > _FIELDS_QSTORE_SHARE * eff_target:
                                from common.q_sweep import allocate_q_spill_output
                                self.fields = allocate_q_spill_output(
                                    (self.n_q, *f.shape[1:]), f.dtype, f.sharding,
                                    tag="forces_fields", as_q_store=True,
                                    live_host_bytes=self._live_host_bytes(),
                                    scratch_dir=_prep_scratch_dir(self), tier=None,
                                )
                                if self.fields.tier == "host" and hasattr(self.fields, "readonly_ok"):
                                    self.fields.readonly_ok = True
                                self._record_host_peak()
                            elif self.n_q == 1:
                                self.fields = f
                            else:
                                self.fields = jnp.zeros((self.n_q, *f.shape[1:]), f.dtype, device=f.sharding)
                        if is_q_store(self.fields):
                            self.fields.put_device(iq, f, delete=True)
                        elif self.fields is not f:
                            self.fields = update_q_span(self.fields, f, iq, mesh)
                    self.frame.put(0, rows, frame["h_sub"], writer=writer)
                    if getattr(self, "_frame_h_inv", None) is not None:
                        self._frame_h_inv.put(0, rows, frame["h_inv"], writer=writer)
            if is_q_store(self.fields) and self.fields.tier == "disk":
                self.fields.flush(agree=True)
        finally:
            for cv in cached_v.values():
                safe_delete_owned(cv, coulomb.raw)
            cached_v.clear()
        if (not is_q_store(self.fields) and self.real.all()
                and int(self.wfn.nspinor) == 1 and jnp.iscomplexobj(self.fields)):
            spec = getattr(getattr(self.fields, "sharding", None), "spec", ROWS)
            self.fields = real_rows_sharded_program(mesh, spec)(self.fields)
        self.lap(
            "fields and closure moments",
            *(() if (is_q_store(self.fields) and not self.fields.is_resident) else (self.fields,)),
        )

    # -----------------------------------------------------------------------
    # Sums over stored bands
    # -----------------------------------------------------------------------

    def _with_states(self, states) -> tuple:
        """LorraX's tables at the interpolation points with ``states`` behind the bands, and the place of the first."""
        from common.host_spill import safe_delete
        from ..wavefunction_bundle import psi_specs
        parent, n = self.wfns.green_parent, int(self.wfns.slices.nb_full)
        if parent is None or int(parent.psi_nmu.shape[0]) != len(self.energy):
            raise ValueError(
                "GATE forces_states: got: orbitals at the k points of the wedge; want: at every k; why: the states of "
                "an exciton have no symmetry; fix: a WFN made with nosym and noinv.")
        first = int(states.first)
        n_win = int(states.mix.shape[1])
        if first < 0 or first + n_win > n:
            raise ValueError(
                f"GATE forces_states: got: state band window [{first}, {first + n_win}) outside loaded "
                f"parent bands [0, {n}); want: 0 <= first and first + n_win <= {n}; why: rotated states "
                "combine loaded bands only; fix: raise number_bands to cover qp_rotations.")
        more = -(-int(states.weight.shape[1]) // int(self.mesh.size)) * int(self.mesh.size)
        mix_win = np.zeros((len(self.energy), n_win, more), np.complex128)
        mix_win[:, :, :states.mix.shape[2]] = states.mix
        behind = _behind_program(
            self.mesh, *psi_specs(parent.layout), parent.psi_mun is not None, first, n_win)
        mix_dev = everywhere(mix_win, self.mesh)
        try:
            rows, columns = behind(parent.psi_nmu, parent.psi_mun, mix_dev)
        finally:
            safe_delete(mix_dev)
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
        from common.host_spill import safe_delete
        wfns, behind = (self.wfns, 0) if states is None else self._with_states(states)
        out = None
        waiting: dict = {}
        try:
            from .._bank_moments import stored_band_products
            from ..response_bank import _bank_execution
            execute = _bank_execution(self.meta, self.mesh, dict(seconds={}, memory=[], compiled=[]),
                                      self.config)
            out, batch = Stack(self, n, readonly_ok=True), []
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
        except BaseException:
            if out is not None:
                out.release()
            raise
        finally:
            if waiting:
                safe_delete(*waiting.values())
                waiting.clear()
            if states is not None:
                gp = getattr(wfns, "green_parent", None)
                if gp is not None:
                    safe_delete(gp.psi_nmu, gp.psi_mun)
                safe_delete(getattr(wfns, "enk", None), getattr(wfns, "occ", None))
