"""Bands above ``number_bands`` in the screened interaction ("the tail").

chi0 is summed over the stored bands ``a <= P``.  The transitions into the other bands
start at the edge ``Delta = eps_P - eps_VBM`` (tens of eV), so they respond almost
statically.  They are added here without empty states, without a second ISDF fit and
without new poles in the W model.  Theory: docs/theory/band-tail.md.

1.  Closure moments ``M_kappa`` (kappa = 0..3) of ALL transitions between the Coulomb
    potentials of the interpolation vectors (:mod:`gw.band_tail_moments`,
    :mod:`gw.band_tail_fields`), minus the stored bands
    (:func:`gw._bank_moments.stored_band_moments`).
2.  Four moments give the static response of the tail ``K_t(0)`` and its value on the
    imaginary axis (:mod:`solvers.moment_tail`, :mod:`gw.band_tail_algebra`).
3.  The static part goes into the Coulomb matrix the W model is built with,
    ``V~ = V - h_sub [1 - C] h_sub^+`` with ``C = [1 + K_t(0)]^-1``.  Nothing else in
    that stage changes.
4.  What is left, ``W - V - (W_A - V~)``, decays on the scale of the edge.  One Dyson
    inverse at each of two imaginary frequencies fixes it as three poles at universal
    energies with matrix residues.  They are Hermitian, not positive, and enter Sigma_c
    as a :class:`gw.mpa.sigma_pole_source.SharedPoleSource` in a second, short sweep.

Both stages go through the q points in groups (:func:`gw.band_tail_algebra.group_width`):
many small q at a time as whole matrices, one per device, or one large q split over the
mesh.  Between the stages intermediates park in host memory or rank-local scratch via the
unified 3-tier ``QStore`` / ``QDiskSpill`` policy.  Where ``q = -q`` all matrices are
real, a quarter of the work: that is every matrix of a supercell at Gamma.

Scope: one-shot scalar charge RPA with ``compute_mode = tangential``, time-reversal
symmetry, a nonmagnetic semilocal DFT start.  Everything else refuses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
import dataclasses
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import collectives, q_store, timing
from common.gpu_utils import host_bytes_per_process, record_host_hold
from common.gvec_fft_box import pad_mask
from common.host_spill import (
    restore_tree_from_host, safe_delete, safe_delete_owned, spill_tree_to_host,
)
from common.log import get_logger, message, record
from common.units import RYD_TO_EV
from solvers.moment_tail import COMMON_POLES, TRIAL_NODES

from . import band_tail_algebra as algebra, band_tail_fields as btf
from .band_tail_crystal import Crystal, build_crystal, read_levels
from .stage_inventory import (
    BAND_TAIL_ACC_FIELDS,
    BAND_TAIL_FFT_TILE_FRAC,
    BAND_TAIL_PARK_HOST_FRAC,
    BAND_TAIL_STORED_DEV_FRAC,
    BAND_TAIL_V_DEV_FRAC,
)

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_MU = P(None, ("x", "y"), None)
#: A static response below this is none: the tail was left out (``omitted_moments``).
_NO_TAIL = 1.0e-5
#: V with imaginary parts below this fraction is real.
_REAL_TOL = 1.0e-6


#: Share of the device budget one block of transforms may take (at most 4 GiB).  Every block
#: reads the tables and the atoms' bases once, more than a GiB in large cells.
_FFT_TILE = BAND_TAIL_FFT_TILE_FRAC


def _trial_nodes() -> tuple:
    """Trial shift nodes ``(0.0, *COMMON_POLES)`` from :mod:`solvers.moment_tail`."""
    return tuple(TRIAL_NODES)


def band_tail_enabled(config) -> bool:
    """Whether the deck asks for the tail (``w_band_tail = true``)."""
    return bool(getattr(getattr(config, "screening", None), "w_band_tail", False))


def internal_electrons_enabled(config) -> bool:
    """Whether the band sum of G is closed as well (``sigma_band_tail = true``)."""
    return bool(getattr(getattr(config, "sigma", None), "band_tail", False))


def _check_kgrid_gq_closure(meta, sym, *, op=None) -> None:
    """Refuse a shifted or non-G_q-closed k grid when ``sigma_band_tail`` runs on a reduced q wedge."""
    if op is not None:
        if op.is_whole_zone():
            return
        used_sym_idx = getattr(op, "sym_idx", None)
    else:
        q_irr = getattr(sym, "q_irr_full_idx", None)
        nk_tot = getattr(sym, "nk_tot", None)
        if q_irr is None or nk_tot is None or int(np.asarray(q_irr).size) >= int(nk_tot):
            return
        used_sym_idx = getattr(sym, "sym_idx_q", None)
    kpts = getattr(sym, "unfolded_kpts", None)
    sym_mats_k = getattr(sym, "sym_mats_k", None)
    kgrid = getattr(meta, "kgrid", None)
    if kpts is None or sym_mats_k is None or kgrid is None:
        return
    kpts_arr = np.asarray(kpts, dtype=np.float64)
    if kpts_arr.ndim != 2 or kpts_arr.shape[0] == 0 or kpts_arr.shape[1] != 3:
        return
    kg = np.asarray(kgrid, dtype=np.float64)
    if kg.shape != (3,) or not np.all(kg > 0):
        return
    mats = np.asarray(sym_mats_k, dtype=np.int64)
    if mats.ndim != 3 or mats.shape[1:] != (3, 3):
        return
    if used_sym_idx is not None and len(used_sym_idx):
        ops = mats[np.unique(np.asarray(used_sym_idx, dtype=np.int64))]
    else:
        ops = mats
    # Include TRS (-I) explicitly alongside every symmetry operation of the q wedge.
    ops = np.concatenate([ops, (-np.eye(3, dtype=np.int64))[None, :, :]], axis=0)
    k0 = kpts_arr[0]
    shift_res = (ops @ k0 - k0[None, :]) * kg[None, :]
    shift_miss = float(np.max(np.abs(shift_res - np.rint(shift_res))))
    step_vecs = np.diag(1.0 / kg)
    step_res = np.einsum("sij,ja->sia", ops, step_vecs) * kg[None, :, None]
    step_miss = float(np.max(np.abs(step_res - np.rint(step_res))))
    miss = max(shift_miss, step_miss)
    if miss > 1.0e-5:
        raise ValueError(
            f"GATE sigma_band_tail_kgrid: got: a shifted or non-G_q-closed k grid (max grid "
            f"closure residual {miss:.2e}) with a reduced q wedge; want: a k grid closed under "
            "every symmetry operation of the q wedge and time reversal; why: sigma_band_tail "
            "sums the closure over the irreducible q wedge and averages over the star of k to "
            "restore the full zone; fix: use an unshifted/G_q-closed k grid, or set "
            "sigma_band_tail = false.")


def validate_band_tail(meta, sym, *, sigma_band_tail: bool = False, op=None) -> None:
    """Refuse a WFN the closure is not derived for.

    What the deck alone decides is refused when it is read
    (:func:`gw.gw_config.refuse_unsupported_band_tail`).
    """
    def refuse(got, want, why):
        raise ValueError(f"GATE w_band_tail_scope: got: {got}; want: {want}; why: {why}; "
                         "fix: set w_band_tail = false.")
    if not bool(sym.trs_allowed):
        refuse("a crystal without time-reversal symmetry", "time reversal",
               "the closure tables average k and -k")
    if int(getattr(meta, "nspin", 1)) != 1:
        refuse(f"nspin = {meta.nspin}", "one spin channel",
               "the occupied tables are built for one")
    if sigma_band_tail:
        _check_kgrid_gq_closure(meta, sym, op=op)


# ---------------------------------------------------------------------------
# What is kept between the stages
# ---------------------------------------------------------------------------

def _is_parked_leaf(x) -> bool:
    return (isinstance(x, collectives.HostSpill)
            or collectives.is_q_spill(x)
            or q_store.is_q_store(x)
            or isinstance(x, jax.Array))


def _release_parked(tree) -> None:
    for leaf in jax.tree.leaves(tree, is_leaf=_is_parked_leaf):
        if q_store.is_q_store(leaf):
            leaf.release()
        elif collectives.is_host_spill(leaf):
            collectives.release_host_spill(leaf)
        else:
            safe_delete(leaf)


def _parked_host_bytes(tree) -> int:
    total = 0
    seen: set[int] = set()
    for leaf in jax.tree.leaves(tree, is_leaf=_is_parked_leaf):
        lid = id(leaf)
        if lid in seen:
            continue
        seen.add(lid)
        if q_store.is_q_store(leaf):
            total += int(leaf.host_resident_bytes())
        elif isinstance(leaf, collectives.HostSpill):
            total += sum(int(buf.nbytes) for _, buf in leaf.shards if buf is not None)
        elif collectives.is_q_spill(leaf):
            total += int(q_store.wrap_q_store(leaf).host_resident_bytes())
    return total


def _live_tail_parked_host_bytes(tail: BandTail, mesh_xy) -> float:
    """Per-local-device host bytes currently parked on ``tail`` (held, fields, live v_screen)."""
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    v_park = (
        tail._v_screen_store
        if tail._v_screen_store is not None
        else (None if tail.v_screen is None else getattr(tail.v_screen, "values", tail.v_screen))
    )
    total = _parked_host_bytes((v_park, tail._held_store, tail._fields_store)) + sum(
        _parked_host_bytes((g.held, [f for f, _ in g.fields if not isinstance(f, (int, np.integer))]))
        for g in tail.groups
    )
    return float(total) / float(n_loc)


@dataclass
class _Group:
    """Some consecutive q and what the second stage needs of them, in host memory or disk scratch."""

    rows: range
    real: bool = False                  # its matrices are real
    #: ``h_sub``, ``h_inv``, ``weak`` = C = [1 + K_t(0)]^-1, ``change`` = K_t(i nu_s) - K_t(0)
    #: for s = 1, 2, and the ``trials`` of the internal electrons (or store counts when disk-backed).
    held: dict = field(default_factory=dict)
    fields: list = field(default_factory=list)     # (HostSpill or q-index, paired) per q

    @property
    def span(self) -> tuple:
        return self.rows.start, self.rows.stop


@dataclass
class BandTail:
    """The tail of one run, between the screening stage and Sigma_c."""

    edge_ry: float
    wedge: object                       # the container of V without values
    v_screen: object = None             # V~ in that container (device/host/disk via store.raw)
    groups: list = field(default_factory=list)
    residues: list = field(default_factory=list)   # B_k: stores (nq, mu, mu) Ry of the poles
    crystal: Crystal | None = None      # kept, with ``potentials``, for the internal electrons
    potentials: object = None
    electrons: object = None            # their Sigma_c (band_tail_electrons.ElectronTail)
    n_external: int = 0
    receipt: dict = field(default_factory=lambda: dict(seconds={}))
    _v_screen_store: object = None      # owning QStore backing v_screen.values
    _held_store: object = None          # optional DiskQStore for all parked held matrices
    _fields_store: object = None        # optional DiskQStore for all parked fields
    _sym_policy: object = None          # cached QgridTrsPolicy hoisted once per BandTail
    _park_to_disk: bool = False         # whether single-q lazy disk parking is active

    @property
    def poles_ry(self) -> np.ndarray:
        return self.edge_ry * np.asarray(COMMON_POLES)

    def release_v_screen(self) -> None:
        """Free ``V~`` once the W model and the static W are written."""
        if self._v_screen_store is not None:
            self._v_screen_store.release()
            self._v_screen_store = None
        if self.v_screen is not None:
            collectives.release_host_spill(getattr(self.v_screen, "values", self.v_screen))
            self.v_screen = None

    def release_work(self) -> None:
        """Release Stage-1->Stage-2 parked work (groups, stores, potentials, crystal)."""
        if self.potentials is not None:
            close_fn = getattr(self.potentials, "close", None)
            if callable(close_fn):
                close_fn()
            self.potentials = None
        if self._held_store is not None:
            self._held_store.release()
            self._held_store = None
        if self._fields_store is not None:
            self._fields_store.release()
            self._fields_store = None
        self._sym_policy = None
        self._park_to_disk = False
        for g in self.groups:
            _release_parked(g.held)
            _release_parked([f for f, _ in g.fields if not isinstance(f, (int, np.integer))])
            g.held = {}
            g.fields = []
        self.groups = []
        if self.crystal is not None:
            rel = getattr(self.crystal, "release", None)
            if callable(rel):
                rel()
            self.crystal = None
        resid_bytes = sum(
            int(s.host_resident_bytes())
            for s in self.residues
            if hasattr(s, "host_resident_bytes")
        )
        record_host_hold("band tail", resid_bytes)

    def release_all(self) -> None:
        """Idempotently release every GPU, host, disk, and file resource held by the tail."""
        self.release_v_screen()
        for store in self.residues:
            if q_store.is_q_store(store):
                store.release()
            else:
                collectives.release_host_spill(store)
        self.residues = []
        self.release_work()
        record_host_hold("band tail", 0.0)


class Laps:
    """Wall time by name, summed over the groups.

    Synchronizes device work only when ``LORRAX_STAGE_SYNC=1`` (via
    :func:`common.timing.stage_wait`) or when ``sync=True`` at a stage boundary.
    """

    def __init__(self, walls: dict):
        self.walls, self.last = walls, time.monotonic()

    def __call__(self, name: str, *arrays, sync: bool = False) -> None:
        if arrays:
            if sync:
                jax.block_until_ready(arrays)
            else:
                timing.stage_wait(*arrays)
        now = time.monotonic()
        self.walls[name] = self.walls.get(name, 0.0) + now - self.last
        self.last = now


def _device_budget() -> float:
    from lxkit import memory
    return float(memory.run().get("budget", 32 << 30))


def _array_device_bytes(arr, mesh_xy) -> float:
    if not isinstance(arr, jax.Array) or arr.is_deleted():
        return 0.0
    sh = getattr(arr, "sharding", None)
    if sh is not None and hasattr(sh, "shard_shape"):
        return float(int(np.prod(sh.shard_shape(arr.shape))) * np.dtype(arr.dtype).itemsize)
    return float(arr.nbytes) / max(1, int(mesh_xy.size))


def _resident_object_bytes(obj, mesh_xy, *, _seen: set[int] | None = None) -> float:
    """Deterministic per-device bytes of live ``jax.Array`` fields on ``obj``."""
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, np.generic)):
        return 0.0
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return 0.0
    seen.add(oid)
    if isinstance(obj, jax.Array):
        return _array_device_bytes(obj, mesh_xy)
    if q_store.is_q_store(obj):
        return _resident_object_bytes(obj.raw, mesh_xy, _seen=seen) if obj.is_resident else 0.0
    if collectives.is_host_spill(obj):
        return 0.0
    if isinstance(obj, (list, tuple)):
        return sum(_resident_object_bytes(x, mesh_xy, _seen=seen) for x in obj)
    if isinstance(obj, dict):
        return sum(_resident_object_bytes(v, mesh_xy, _seen=seen) for v in obj.values())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_resident_object_bytes(getattr(obj, f.name, None), mesh_xy, _seen=seen)
                   for f in dataclasses.fields(obj))
    total = 0.0
    for attr in ("store", "source", "psi_mun", "psi_nmu", "green_parent",
                 "values", "matrices", "pair"):
        val = getattr(obj, attr, None)
        if val is not None and val is not obj:
            total += _resident_object_bytes(val, mesh_xy, _seen=seen)
    return total


def _remaining_hbm(mesh_xy, *residents, extra_bytes: float = 0.0) -> float:
    """Deterministic remaining per-device HBM budget after booked live residents."""
    seen: set[int] = set()
    used = float(extra_bytes) + sum(
        _resident_object_bytes(r, mesh_xy, _seen=seen) for r in residents
    )
    return max(0.0, _device_budget() - used)


def _should_park_to_disk(proposed_host_bytes: float, mesh_xy) -> bool:
    """Agreed decision to park Stage-1->Stage-2 intermediates on rank-local disk scratch."""
    from distrib_la import mesh_is_cpu
    pol = collectives.disk_q_spill_policy()
    if pol == "on":
        return True
    is_cpu = bool(mesh_xy is not None and mesh_is_cpu(mesh_xy))
    tpin = collectives.tier_pin_policy()
    if pol == "off" or is_cpu or tpin in ("gpu", "host"):
        return False
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    # Leave half of the 0.75 host-spill headroom (0.75 * 0.50 = 0.375) for W screening
    # alongside parked band-tail intermediates (matches gw.stage_inventory.band_tail_plan).
    hcap = float(host_bytes_per_process(BAND_TAIL_PARK_HOST_FRAC)) / float(n_loc)
    local_disk = collectives.should_use_disk_q_spill(
        qm_bytes=float(proposed_host_bytes),
        host_budget_bytes=hcap,
        live_host_bytes=0.0,
        is_cpu=False,
    )
    return collectives.reduce_scalar_processes(float(bool(local_disk)), op="or") > 0.0


def matrix_store(
    n_rows: int,
    n: int,
    mesh_xy,
    *,
    waits: bool,
    live_host_bytes: float = 0.0,
    available_device_bytes: float | None = None,
    device_fraction: float = BAND_TAIL_V_DEV_FRAC,
):
    """An empty stack ``(n_rows, n, n)`` of complex faces.

    On the devices if it is small relative to remaining HBM and does not have to wait for
    another stage (and disk spill is not forced); else in host memory, or on disk where
    the run's policy or the coordinated host budget say so.
    """
    from common.q_store import allocate_q_store
    from common.q_sweep import allocate_q_spill_output
    shape, face = (n_rows, n, n), NamedSharding(mesh_xy, _FACE)
    avail = _device_budget() if available_device_bytes is None else max(0.0, float(available_device_bytes))
    store_bytes = 16.0 * float(n_rows) * float(n) * float(n) / max(1, int(mesh_xy.size))
    if (not waits and collectives.disk_q_spill_policy() != "on"
            and avail > 0.0 and store_bytes < float(device_fraction) * avail):
        return allocate_q_store(shape, np.complex128, face, tier="device", tag="band_tail")
    return allocate_q_spill_output(
        shape, np.complex128, face, live_host_bytes=float(live_host_bytes),
        tag="band_tail", as_q_store=True,
    )


# ---------------------------------------------------------------------------
# The potentials of the interpolation vectors
# ---------------------------------------------------------------------------

def _zeta_reader(zeta_source, meta, mesh_xy):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists."""
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return (zeta_source.materialize_1q_zeta, np.asarray(zeta_source.gvec_components),
                np.asarray(zeta_source.ngk_per_q), lambda *_exc: None)
    from file_io.isdf_header import off_box_lattice
    from file_io.restart_bundle import open_zeta
    loader = open_zeta(str(zeta_source), mesh=mesh_xy,
                       centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid))
    loader.__enter__()
    closed = [False]

    def close(exc_type=None, exc_val=None, exc_tb=None):
        if not closed[0]:
            closed[0] = True
            loader.__exit__(exc_type, exc_val, exc_tb)

    try:
        g_all = np.asarray(loader.gvec_components)
        ngk = np.asarray(loader.ngk_per_q)
    except BaseException as exc:
        close(type(exc), exc, exc.__traceback__)
        raise

    def read(iq):
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        # A collective read must not wait for a collective of the device queue.
        return jax.block_until_ready(meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True))

    return read, g_all, ngk, close


def _wedge_q(op, meta) -> np.ndarray:
    """Crystal q of V's rows, in the convention of the zeta sphere."""
    if op.is_whole_zone():
        kg = np.asarray(meta.kgrid, int)
        q = np.stack(np.unravel_index(np.arange(int(op.values.shape[0])), kg), -1) / kg
        return np.where(q > 0.5 + 1e-9, q - 1.0, q)
    return np.asarray(op.q_irr_frac, dtype=np.float64)


class Potentials:
    """``F_nu = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` for the rows of V, against the tables.

    ``zeta`` is read once per q; the fields are then passed around as rows split over all
    ranks, ``(1, nu, n_G)``.
    """

    def __init__(self, crystal: Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
        from common.fft_helpers import SphereBoxPlan
        from vcoul import CoulombGeometry
        from .compute_vcoul import compute_v_q_per_G
        from .v_q_g_flat import v_head_fn_in_V
        self.crystal, self.mesh, self.n_q = crystal, mesh_xy, int(op.values.shape[0])
        self._n_sets = len(crystal.sets)
        self._read, g_all, ngk, self._close_fn = _zeta_reader(zeta_source, meta, mesh_xy)
        try:
            if int(g_all.shape[0]) != self.n_q:
                raise ValueError(
                    f"GATE w_band_tail_zeta_rows: got: {g_all.shape[0]} zeta rows for {self.n_q} "
                    "rows of V; want: one per q; why: fields and Coulomb matrix must share q; "
                    "fix: rebuild zeta.")
            self.q = _wedge_q(op, meta)
            geometry = CoulombGeometry.from_wfn(wfn)
            self._cart = np.asarray(geometry.bvec, float)
            bare = config.head.bare_coulomb_cutoff
            v = np.asarray(compute_v_q_per_G(
                self.q, g_all, bvec=geometry.bvec, cell_volume=float(meta.cell_volume),
                sys_dim=int(meta.sys_dim),
                vcoul_cutoff_ry=float(wfn.ecutwfc if bare is None else bare),
                bdot=np.asarray(wfn.bdot, float) if int(meta.sys_dim) == 0 else None,
                fft_grid=np.asarray(meta.fft_grid, np.int32),
                v_head_fn=v_head_fn_in_V(
                    mc_average_vcoul_body=bool(getattr(config.head, "mc_average_vcoul_body", False)),
                    sys_dim=int(meta.sys_dim), kgrid=tuple(int(n) for n in meta.kgrid),
                    bvec=geometry.bvec, cell_volume=float(meta.cell_volume))), dtype=np.float64)
            n_g = int(g_all.shape[-1])
            self.live = pad_mask(ngk, n_g)
            self.v = np.where(self.live, v, 0.0)
            self.g = np.where(self.live[:, None, :], g_all, 0)
            self.plan = SphereBoxPlan.from_gvecs(self.g[:, 0], self.g[:, 1], self.g[:, 2],
                                                 crystal.grid, mask=self.live)
            self._position = (None if crystal.atoms is None
                              else np.asarray(crystal.atoms.position.addressable_data(0)))
            self._n_local = -(-int(meta.mu_basis.n_packed) // int(mesh_xy.size))
            # Skip Bloch phase=1 at Gamma only when every TRIM q is Gamma so multi-q
            # TRIM points share one compiled moment_program / pull_program executable.
            self._skip_zero_phase = bool(all(
                np.all(q == 0.0)
                for q in self.q
                if np.abs(2.0 * q - np.rint(2.0 * q)).max() < 1.0e-9
            ))
        except BaseException as exc:
            self.close(type(exc), exc, exc.__traceback__)
            raise

    def close(self, exc_type=None, exc_val=None, exc_tb=None) -> None:
        fn = getattr(self, "_close_fn", None)
        if callable(fn):
            fn(exc_type, exc_val, exc_tb)

    def __enter__(self) -> "Potentials":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(exc_type, exc_val, exc_tb)
        return False

    def fixed(self, iq: int) -> bool:
        """Whether ``q = -q`` up to a reciprocal lattice vector."""
        return bool(np.abs(2.0 * self.q[iq] - np.rint(2.0 * self.q[iq])).max() < 1.0e-9)

    def _everywhere(self, tree):
        put = partial(collectives.device_put_process_local,
                      sharding=NamedSharding(self.mesh, P()))
        return jax.tree.map(put, tree)

    def waves(self, iq: int) -> tuple:
        """``(Waves, whether two fields may share a transform)``."""
        waves, paired = btf.make_waves(
            self.q[iq], self.g[iq].T, self.live[iq], cart=self._cart, plan=self.plan,
            position=self._position, skip_zero_phase=self._skip_zero_phase)
        return self._everywhere(waves), paired

    def block(self, paired: bool) -> int:
        """Complex fields per transform: as many as fill a tile, never more than a rank has.

        One field needs 15 + 5 weighted copies and 12 products per orbital set.
        """
        from runtime.tiles import static_cap_bytes, tile_units
        size = 16.0 * (20 + 24 * self._n_sets) * int(np.prod(self.crystal.grid))
        return tile_units(size, -(-self._n_local // (2 if paired else 1)), balanced=True,
                          cap_bytes=static_cap_bytes(_FFT_TILE))

    def pull_block_size(self, paired: bool) -> int:
        """Complex fields per transform in :meth:`pull` (26 batched grids + cuFFT workspace vs 68)."""
        from runtime.tiles import static_cap_bytes, tile_units
        size = 16.0 * 48.0 * int(np.prod(self.crystal.grid))
        return tile_units(size, -(-self._n_local // (2 if paired else 1)), balanced=True,
                          cap_bytes=static_cap_bytes(_FFT_TILE))

    def make(self, iq: int, h_inv, *, real: bool, sync_odd: bool = True) -> tuple:
        """``(F, waves, paired, odd part taken out)`` of one q; ``h_inv`` ``(1, nu, mu)``."""
        waves, paired = self.waves(iq)
        zeta, odd = self._read(iq), 0.0
        paired = paired and real
        if paired:
            f, odd = btf.field_even_real_program(self.mesh)(
                zeta, h_inv, self._everywhere(self.v[iq]), waves.partner)
        else:
            f = btf.field_program(self.mesh)(zeta, h_inv, self._everywhere(self.v[iq]))
        safe_delete(zeta)
        return f, waves, paired, (float(odd) if sync_odd else odd)

    def closure(self, f, waves, paired: bool):
        """Closure moments of every orbital set, ``(set kappa, nu, mu)``, real where paired."""
        c = self.crystal
        return btf.moment_program(
            self.mesh, self.plan, self.block(paired), paired, len(c.sets), c.atoms is not None)(
                f, waves, tuple(c.sets), c.atoms)

    def empty_pull(self):
        atoms = self.crystal.atoms
        shape = None if atoms is None else (atoms.basis.shape[0], atoms.basis.shape[2])
        return btf.empty_pull_program(self.mesh, int(np.prod(self.crystal.grid)), shape)()

    def pull(self, acc, iq: int, f, s, paired: bool):
        """Add ``sum_kappa Tr[S_kappa M_kappa]`` of one q; ``s`` ``(4, nu, mu)``."""
        return btf.pull_program(self.mesh, self.plan, self.pull_block_size(paired), paired,
                                self.crystal.atoms is not None)(
            acc, f, s, self.waves(iq)[0], self.crystal.atoms)


# ---------------------------------------------------------------------------
# The two stages around the W model
# ---------------------------------------------------------------------------

def _symmetry_policy(op, meta, sym):
    """Resolve the q-wedge TRS projection policy once for all groups and stages."""
    if op.is_whole_zone():
        return None
    from .v_q_g_flat import q_wedge
    res = q_wedge(sym=sym, centroid_indices=meta.mu_basis.canonical_indices, meta=meta,
                  context="band_tail")
    return None if res is None else res[1]


def _project_symmetry(x, op, span, meta, sym, *, policy=None):
    """Real (time-reversal even) matrices at q = -q, as V itself is stored."""
    if op.is_whole_zone():
        return x
    if policy is None:
        policy = _symmetry_policy(op, meta, sym)
        if policy is None:
            return x
    out, _ = policy.project_fixed_q(x, np.asarray(op.full_rows)[slice(*span)], measure=False)
    return out


def _stored_moments(wfns, meta, config, levels, qids, mesh_xy, *,
                    available_device_bytes: float | None = None):
    """Store of ``stored_band_moments``: row ``(4 set + kappa) n_q + iq``.

    As many q at a time as fit a quarter of remaining HBM.  Consumed and freed within
    Stage 1 before W screening starts, so it stays device-resident when ``<= 15%`` of
    available HBM (spilling to host/disk otherwise).  When Set 0 and Set 1 share the same
    final-band count, fuses both into one compiled pass sharing all 4 ``Gu_b`` builds.
    """
    from ._bank_moments import stored_band_moments
    from .response_bank import _bank_execution
    receipt = dict(seconds={}, memory=[], compiled=[])
    has_window = levels.window is not None
    n_sets = 2 if has_window else 1
    fuse_sets = has_window and (int(levels.n_internal) == int(levels.n_stored))
    n_q, n = len(qids), int(meta.mu_basis.n_packed)
    avail = _device_budget() if available_device_bytes is None else max(0.0, float(available_device_bytes))
    store = matrix_store(4 * n_sets * n_q, n, mesh_xy, waits=False,
                         available_device_bytes=avail, device_fraction=BAND_TAIL_STORED_DEV_FRAC)
    store_dev_bytes = (
        16.0 * float(4 * n_sets * n_q) * float(n * n) / max(1, int(mesh_xy.size))
        if store.is_resident else 0.0
    )
    avail_batch = max(0.0, avail - store_dev_bytes)
    n_out_batch = (4 * n_sets + 1) if fuse_sets else 5
    per_q_m = 16.0 * float(n_out_batch) * float(n) * float(n) / max(1, int(mesh_xy.size))
    width = min(n_q, max(1, int(0.25 * avail_batch // max(1.0, per_q_m))))
    try:
        if fuse_sets:
            for q0 in (min(q, n_q - width) for q in range(0, n_q, width)):
                moments = stored_band_moments(
                    wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids[q0:q0 + width]),
                    execute=_bank_execution(meta, mesh_xy, receipt, config),
                    extra_lefts=(levels.window,))
                for idx in range(4 * n_sets):
                    store.put_device(idx * n_q + q0, moments[idx], delete=True)
                safe_delete(moments)
        else:
            sets = [{}] + ([] if not has_window
                           else [dict(left=levels.window, n_final=levels.n_internal)])
            for i, kw in enumerate(sets):
                # Equal batches, the last one shifted back: one compiled program.
                for q0 in (min(q, n_q - width) for q in range(0, n_q, width)):
                    moments = stored_band_moments(
                        wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids[q0:q0 + width]),
                        execute=_bank_execution(meta, mesh_xy, receipt, config), **kw)
                    for kappa in range(4):
                        store.put_device((4 * i + kappa) * n_q + q0, moments[kappa], delete=True)
                    safe_delete(moments)
        if not store.is_resident:
            store.flush(agree=True)
    except BaseException:
        store.release()
        raise
    return store


@lru_cache(maxsize=16)
def _all_finite_batch_program(mesh, count: int):
    """Single-collective finiteness check across ``count`` face stacks."""
    def local(*tiles):
        ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in tiles]))
        return jax.lax.pmin(ok.astype(jnp.int32), ("x", "y"))

    return jax.jit(
        jax.shard_map(
            local, mesh=mesh, in_specs=(_FACE,) * int(count),
            out_specs=P(), check_vma=False,
        ),
        out_shardings=NamedSharding(mesh, P()),
    )


def _all_finite_dev(leaves: list, mesh_xy):
    """Device finiteness scalar ``int32`` (1=all finite) across ``leaves``, or host ``bool`` fallback."""
    if not leaves:
        return True
    if all(
        isinstance(t, jax.Array)
        and int(t.ndim) == 3
        and getattr(getattr(t, "sharding", None), "spec", None) == _FACE
        for t in leaves
    ):
        return _all_finite_batch_program(mesh_xy, len(leaves))(*leaves)
    return bool(algebra.all_finite(leaves, mesh_xy))


@lru_cache(maxsize=4)
def _weakest_scale_program(mesh):
    """Per-q unitarily- and pad-invariant screening diagnostic ``1 - s(I - C)`` on ``_FACE``.

    Uses the Rayleigh spectral scale ``s(D) = Tr(D^2) / Tr(D)`` (capped at ``||D||_F``) of
    ``D = I - C >= 0``, which vanishes on null/pad slots (where ``C = I``) and is invariant
    under any unitary frame rotation ``C -> Q^H C Q`` or identity padding ``C (+) I_k``.
    """
    from lxkit import ordered_psum

    def local(tile):
        if int(tile.shape[1]) == 0 or int(tile.shape[2]) == 0:
            return jnp.ones(tile.shape[0], dtype=jnp.float64)
        rows = jax.lax.axis_index("x") * tile.shape[1] + jnp.arange(tile.shape[1])
        cols = jax.lax.axis_index("y") * tile.shape[2] + jnp.arange(tile.shape[2])
        on_diag = rows[:, None] == cols[None, :]
        tr_loc = jnp.sum(jnp.where(on_diag, 1.0 - tile.real, 0.0), axis=(1, 2))
        diff = on_diag.astype(tile.dtype) - tile
        tr2_loc = jnp.sum(jnp.real(diff * jnp.conj(diff)), axis=(1, 2))
        sums = ordered_psum(jnp.stack([tr_loc, tr2_loc], axis=0), ("x", "y"))
        tr, tr2 = sums[0], sums[1]
        frob = jnp.sqrt(jnp.maximum(tr2, 0.0))
        use_rayleigh = tr > frob
        scale = jnp.where(use_rayleigh, tr2 / jnp.where(use_rayleigh, tr, 1.0), frob)
        return 1.0 - scale

    return jax.jit(
        jax.shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
        out_shardings=NamedSharding(mesh, P()),
    )


@lru_cache(maxsize=4)
def _trial_stats_program(mesh):
    """Fused ``(column_sums(products), diagonal(zeroth))`` on device (1 sync instead of 2)."""
    from lxkit import ordered_psum
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh, 3)

    def _col_local(a):
        col = ordered_psum(jnp.sum(jnp.real(a), axis=1), "x")
        gathered = jax.lax.all_gather(jnp.swapaxes(col, 0, 1), "y", axis=0, tiled=True)
        return jnp.swapaxes(gathered, 0, 1)

    col_sum = jax.shard_map(
        _col_local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False,
    )

    def _stats(products, zeroth):
        return col_sum(products), jnp.sum(jnp.real(slots(zeroth)), axis=-1)

    rep = NamedSharding(mesh, P())
    return jax.jit(_stats, out_shardings=(rep, rep))


def _eval_trial_bounds(a, m0, lowest: float) -> tuple:
    """Validate pre-fetched trial resolvent bounds and return ``(lo, hi)``."""
    a_np, m0_np = np.asarray(a), np.asarray(m0)
    lo = hi = np.nan
    if np.isfinite(m0_np).all():
        ratio = np.where(
            m0_np > 1.0e-8 * m0_np.max(),
            a_np * lowest / np.where(m0_np > 0, m0_np, 1.0),
            0.5,
        )
        lo, hi = float(ratio.min()), float(ratio.max())
    if not (lo >= -0.05 and hi <= 1.05):
        raise ValueError(
            f"GATE sigma_band_tail_trial: got: averaged moments whose resolvent is {lo:.2f} to "
            f"{hi:.2f} of its bound; want: 0 to 1; why: the omitted bands of the external window "
            "are a small difference that is lost in the error of the subtraction, and Sigma_c of "
            "single states would be arbitrary; fix: raise number_bands or the centroid count, or "
            "set sigma_band_tail = false.")
    return round(lo, 4), round(hi, 4)


def _check_trial(products, zeroth, lowest: float, mesh_xy) -> tuple:
    """Refuse trial functions that no positive measure could give.

    For a positive measure on ``x >= x_0`` every diagonal element of its resolvent sum
    ``A = M_0 T_0 + M_1 T_1`` at shift ``w`` lies between 0 and ``M_0 / (x_0 + w)``;
    ``lowest = x_0 + w``.  ``products`` are the terms of those elements, column by column.
    Returns the extreme ratios to that bound.
    """
    a_dev, m0_dev = _trial_stats_program(mesh_xy)(products, zeroth)
    a, m0 = jax.device_get((a_dev, m0_dev))
    return _eval_trial_bounds(a, m0, lowest)


def _refuse_unsound(mesh_xy, *trees) -> None:
    """``GATE w_band_tail_moments``: every matrix the algebra returned must be finite."""
    ok = _all_finite_dev(jax.tree.leaves(trees), mesh_xy)
    if isinstance(ok, jax.Array):
        ok = bool(int(jax.device_get(ok)))
    if not ok:
        raise ValueError(
            "GATE w_band_tail_moments: got: moments of the omitted bands that no positive measure "
            "has; want: positive ones; why: closure minus stored bands is lost in the error of the "
            "subtraction; fix: raise number_bands or the centroid count, or set w_band_tail = "
            "false.")


def _first_stage(rows, tail: BandTail, fields: Potentials, coulomb, stored, levels, meta, sym, lap,
                 *, whole: bool, left_out_all: list[int]) -> _Group:
    """Frame, closure moments and static response of one group; ``V~`` goes to the store."""
    from common.q_store import slice_q_span
    from common.q_sweep import allocate_q_spill_output
    mesh, line = fields.mesh, tail.n_external > 0
    group, parts = _Group(rows), []
    fit = partial(algebra.in_field, mesh=mesh)
    v = coulomb.get_device(*group.span, mesh_xy=mesh)
    fixed = [fields.fixed(iq) and bool(r)
             for iq, r in zip(rows, algebra.real_matrices(v, mesh, _REAL_TOL))]
    real_init = real = all(fixed)
    v_fit = fit(v, real=real)
    out = algebra.run_stage(algebra.frame_stage, mesh, [v_fit], whole=whole)
    # Keep small group V_q alive across closure so static_stage avoids a 2nd H2D/disk fetch.
    keep_v = bool(coulomb.is_resident or _array_device_bytes(v, mesh) <= 0.04 * _device_budget())
    if not keep_v:
        safe_delete_owned(v_fit, v, coulomb.raw)
        safe_delete_owned(v, coulomb.raw)
        v = v_fit = None
    h_sub = out["h_sub"]
    h_inv = out["h_inv"]
    if "h" in out:
        safe_delete_owned(out["h"], h_sub, h_inv)
    frame_ok = _all_finite_dev([h_sub, h_inv], mesh)
    if isinstance(frame_ok, jax.Array):
        frame_ok = bool(int(jax.device_get(frame_ok)))
    if not frame_ok:
        if keep_v:
            safe_delete_owned(v_fit, v, coulomb.raw)
            safe_delete_owned(v, coulomb.raw)
        safe_delete(h_sub, h_inv)
        raise ValueError(
            "GATE w_band_tail_coulomb: got: a Coulomb matrix between interpolation vectors that is "
            "not positive; want: V_q = zeta^+ v zeta; why: the potentials are normalized with it; "
            "fix: rebuild zeta and V.")
    lap("Coulomb frame", h_sub, h_inv)
    odd_dev_list: list[jax.Array] = []
    odd_host = float(tail.receipt.get("odd_part", 0.0))
    for i, iq in enumerate(rows):
        h_inv_1q = slice_q_span(h_inv, i, 1, mesh)
        f, waves, paired, odd = fields.make(iq, h_inv_1q, real=fixed[i], sync_odd=False)
        safe_delete_owned(h_inv_1q, h_inv)
        if isinstance(odd, jax.Array):
            odd_dev_list.append(odd)
        else:
            odd_host = max(odd_host, float(odd))
        lap("fields", f)
        parts.append(fields.closure(f, waves, paired))
        lap("closure moments", parts[-1])
        real = real and paired
        if line:
            if tail._fields_store is None and tail._park_to_disk and fields.n_q == 1:
                f_dtype = np.float64 if (paired and not jnp.iscomplexobj(f)) else np.complex128
                tail._fields_store = allocate_q_spill_output(
                    (fields.n_q, int(f.shape[1]), int(f.shape[2])), f_dtype,
                    NamedSharding(mesh, _BY_MU), force_disk=True, tag="band_tail_fields",
                    as_q_store=True,
                )
            if tail._fields_store is not None:
                if (paired and not jnp.iscomplexobj(f)
                        and np.dtype(tail._fields_store.dtype) == np.dtype(np.complex128)):
                    f_put = btf.from_real_rows_program(mesh)(f, waves.partner)
                    safe_delete(f)
                else:
                    f_put = f
                tail._fields_store.put_device(iq, f_put, delete=True)
                group.fields.append((int(iq), paired))
            else:
                group.fields.append((collectives.spill_to_host(f), paired))
        else:
            safe_delete(f)
    group.real = real
    h_sub_fit, h_inv_fit = fit(h_sub, real=real), fit(h_inv, real=real)
    safe_delete_owned(h_sub, h_sub_fit)
    safe_delete_owned(h_inv, h_inv_fit)
    h_sub, h_inv = h_sub_fit, h_inv_fit
    closure_ops = algebra.by_moment(parts, mesh, real=real)
    safe_delete(*parts)
    del parts
    row = range(rows.start, stored.n_q, fields.n_q)                 # of each stored moment
    stored_ops = []
    for i in row:
        s_raw = stored.get_device(i, i + len(rows), consume=True)
        s_fit = fit(s_raw, real=real)
        safe_delete_owned(s_raw, s_fit)
        stored_ops.append(s_fit)
    if keep_v:
        if real == real_init:
            v_op = v_fit
            safe_delete_owned(v, v_op, coulomb.raw)
        else:
            safe_delete_owned(v_fit, v, coulomb.raw)
            v_op = fit(v, real=real)
            safe_delete_owned(v, v_op, coulomb.raw)
        v = v_fit = None
    else:
        v_raw = coulomb.get_device(*group.span, mesh_xy=mesh)
        v_op = fit(v_raw, real=real)
        safe_delete_owned(v_raw, v_op, coulomb.raw)
        del v_raw
    operands = [*closure_ops, *stored_ops, h_sub, v_op]
    del closure_ops, stored_ops
    first = levels.first_ry / tail.edge_ry
    out = algebra.run_stage(
        algebra.static_stage, mesh, operands, whole=whole, n_sets=len(levels.sets),
        g_s=2.0 / max(1, int(meta.nspinor_wfnfile)), edge=tail.edge_ry, first=first)
    del operands
    safe_delete_owned(v_op, coulomb.raw)
    del v_op
    # Batch finiteness, unitarily-invariant weakest screening scale, per-q odd scalars, and trial stats.
    sound_dev = _all_finite_dev(jax.tree.leaves((out["weak"], out["change"])), mesh)
    weakest_dev = _weakest_scale_program(mesh)(out["weak"])
    check_devs = _trial_stats_program(mesh)(*out["check"]) if line else None
    fetch_items = [weakest_dev]
    if isinstance(sound_dev, jax.Array):
        fetch_items.append(sound_dev)
    if odd_dev_list:
        fetch_items.extend(odd_dev_list)
    if check_devs is not None:
        fetch_items.extend(check_devs)
    fetched = list(jax.device_get(tuple(fetch_items)))
    idx_f = 0
    weakest = np.asarray(fetched[idx_f])
    idx_f += 1
    if isinstance(sound_dev, jax.Array):
        sound_ok = bool(int(fetched[idx_f]))
        idx_f += 1
    else:
        sound_ok = bool(sound_dev)
    if odd_dev_list:
        n_odd = len(odd_dev_list)
        for odd_v in fetched[idx_f:idx_f + n_odd]:
            odd_host = max(odd_host, float(odd_v))
        idx_f += n_odd
    if check_devs is not None:
        check_a, check_m0 = fetched[idx_f], fetched[idx_f + 1]
    receipt = tail.receipt
    receipt["odd_part"] = odd_host
    if not sound_ok:
        raise ValueError(
            "GATE w_band_tail_moments: got: moments of the omitted bands that no positive measure "
            "has; want: positive ones; why: closure minus stored bands is lost in the error of the "
            "subtraction; fix: raise number_bands or the centroid count, or set w_band_tail = "
            "false.")
    receipt["weakest"] = min(receipt.get("weakest", np.inf), float(weakest.min()))
    left_out = [iq for iq, w in zip(rows, weakest) if w > 1.0 - _NO_TAIL]
    if left_out:
        receipt["q_without_tail"] = receipt.get("q_without_tail", 0) + len(left_out)
        left_out_all.extend(int(iq) for iq in left_out)
    if line:
        # out["check"] evaluates out["trials"][1] at shift COMMON_POLES[0] (band_tail_algebra.static_stage).
        lo, hi = _eval_trial_bounds(check_a, check_m0, first + float(COMMON_POLES[0]))
        old = receipt.get("trial_range", (lo, hi))
        receipt["trial_range"] = (min(lo, old[0]), max(hi, old[1]))
        safe_delete(*out["check"])
    v_scr = fit(out["v_screen"], real=False)
    safe_delete_owned(out["v_screen"], v_scr)
    if not real:
        v_proj = _project_symmetry(v_scr, tail.wedge, group.span, meta, sym,
                                   policy=tail._sym_policy)
        safe_delete_owned(v_scr, v_proj)
        v_scr = v_proj
    lap("static response", v_scr, out["weak"], out["change"])
    tail._v_screen_store.put_device(rows.start, v_scr, delete=True)
    if tail._held_store is None and tail._park_to_disk and fields.n_q == 1:
        held_list = [h_sub, h_inv, out["weak"], *out["change"],
                     *(t for pair in out["trials"] for t in pair)]
        h_dtype = np.float64 if group.real else np.complex128
        tail._held_store = allocate_q_spill_output(
            (len(held_list) * fields.n_q, int(h_sub.shape[1]), int(h_sub.shape[2])),
            h_dtype, NamedSharding(mesh, _FACE), force_disk=True, tag="band_tail_held",
            as_q_store=True,
        )
    if tail._held_store is not None:
        held_list = [h_sub, h_inv, out["weak"], *out["change"],
                     *(t for pair in out["trials"] for t in pair)]
        need_c128 = (np.dtype(tail._held_store.dtype) == np.dtype(np.complex128))
        for m_idx, arr in enumerate(held_list):
            arr_put = fit(arr, real=False) if need_c128 else fit(arr, real=True)
            safe_delete_owned(arr, arr_put)
            tail._held_store.put_device(m_idx * fields.n_q + rows.start, arr_put, delete=True)
        group.held = {"_store_count": len(held_list), "_n_trials": len(out["trials"])}
    else:
        group.held = spill_tree_to_host(dict(h_sub=h_sub, h_inv=h_inv, weak=out["weak"],
                                             change=out["change"], trials=out["trials"]))
    lap("to the host")
    return group


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``."""
    from common.q_sweep import allocate_q_spill_output
    from symmetry_maps import QirrOperator
    from .v_source import VSource

    if zeta_source is None:
        raise ValueError(
            "GATE w_band_tail_zeta: got: no interpolation vectors in G space; want: the live zeta "
            "or zeta_q.h5; why: the moments are integrals over their potentials; fix: do not "
            "restart without the zeta file, or set write_zeta = true (INI: write_zeta_file = true).")
    raw_qids = getattr(sym, "q_irr_full_idx", None)
    if raw_qids is None:
        raise ValueError(
            "GATE w_band_tail_wedge: got: sym.q_irr_full_idx is None; want: irreducible q row "
            "indices matching V; why: the band tail maps each row of V to its q point; fix: "
            "supply a valid SymMaps or set w_band_tail = false.")
    started = time.monotonic()
    op, qids = QirrOperator.of(V_q), np.asarray(raw_qids, np.int64)
    n_q, n = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
    if n_q != qids.size:
        raise ValueError(
            f"GATE w_band_tail_wedge: got: V on {n_q} q rows, screening on {qids.size}; "
            "want: the same irreducible rows; why: the tail is built once per row of V; fix: use "
            "an orbit-closed centroid set.")
    line = internal_electrons_enabled(config)
    validate_band_tail(meta, sym, sigma_band_tail=line, op=op)
    levels = read_levels(wfns, wfn, meta, n_external=int(wfns.slices.nb_sigma) if line else 0)
    avail_entry = _remaining_hbm(mesh_xy, wfns, op.values)
    v_store = matrix_store(n_q, n, mesh_xy, waits=False, available_device_bytes=avail_entry)
    tail = BandTail(edge_ry=levels.edge_ry, wedge=dataclasses.replace(op, values=None),
                    n_external=int(wfns.slices.nb_sigma) if line else 0,
                    _v_screen_store=v_store,
                    _sym_policy=_symmetry_policy(op, meta, sym))
    receipt = tail.receipt
    lap = Laps(receipt["seconds"])
    crystal = None
    stored = None
    fields = None
    try:
        with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
            crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt)
            lap("orbital tables")
        ledger = getattr(meta, "tangential_capacity", None)
        if ledger is None:
            prev_live = None
        elif hasattr(ledger, "_live_stages"):
            prev_live = ledger._live_stages
        else:
            prev_live = getattr(ledger, "live_stages", None)
        if ledger is not None and prev_live is None:
            ledger.live_stages = ()
        try:
            avail_stored = _remaining_hbm(mesh_xy, wfns, op.values, crystal, v_store)
            with timing.section("band_tail.stored", announce=True, label="band tail: stored bands"):
                stored = _stored_moments(
                    wfns, meta, config, levels, qids, mesh_xy,
                    available_device_bytes=avail_stored,
                )
                lap("stored bands")
        finally:
            if ledger is not None and prev_live is not None:
                ledger.live_stages = prev_live
        with timing.section("band_tail.closure", announce=True, label="band tail: static response"):
            fields = Potentials(crystal, op, wfn, meta, config, zeta_source=zeta_source,
                                mesh_xy=mesh_xy)
            coulomb = VSource.of(V_q, mesh_xy=mesh_xy).store
            n_held = 5 + (2 * len(_trial_nodes()) if line else 0)
            ranks = max(1, int(mesh_xy.size))
            n_g = int(fields.g.shape[-1])
            v_store_planned_host = (
                16.0 * float(n_q * n * n) / float(ranks)
                if v_store.tier == "host" else 0.0
            )
            if hasattr(fields, "fixed"):
                all_real = bool(n_q > 0 and all(fields.fixed(iq) for iq in range(n_q)))
            else:
                q_arr = _wedge_q(op, meta)
                all_real = bool(
                    q_arr.size > 0
                    and float(np.max(np.abs(2.0 * q_arr - np.rint(2.0 * q_arr)))) < 1.0e-9
                )
            route_dtype = np.float64 if all_real else np.complex128
            park_elem = 8.0 if (n_q == 1 and all_real) else 16.0
            proposed_park_bytes = (
                park_elem * float(n_held * n_q) * float(n * n) / float(ranks)
                + (park_elem * float(n_q) * float(n * n_g) / float(ranks) if line else 0.0)
                + v_store_planned_host
            )
            if _should_park_to_disk(proposed_park_bytes, mesh_xy):
                tail._park_to_disk = True
                # For single-q (Gamma supercells), allocate lazily in _first_stage so real
                # matrices/fields park directly as float64 (50% fewer disk/transfer bytes).
                if n_q > 1:
                    tail._held_store = allocate_q_spill_output(
                        (n_held * n_q, n, n), np.complex128, NamedSharding(mesh_xy, _FACE),
                        force_disk=True, tag="band_tail_held", as_q_store=True,
                    )
                    if line:
                        tail._fields_store = allocate_q_spill_output(
                            (n_q, n, n_g), np.complex128, NamedSharding(mesh_xy, _BY_MU),
                            force_disk=True, tag="band_tail_fields", as_q_store=True,
                        )
            # Route selection uses static run budget (available_bytes=None) and real/complex dtype
            # so restart-determinism never flips based on transient Stage-1 spills.
            width = algebra.group_width(n_q, n, mesh_xy, dtype=route_dtype)
            from distrib_la import mesh_platform, record_routing_decision
            from lxkit import memory as _lx_mem
            static_room = int(0.8 * _device_budget())
            elem_bytes = int(np.dtype(route_dtype).itemsize)
            ws_route = (
                int((float(algebra.MATRICES_PER_Q) * float(width) / float(ranks) + 2.0)
                    * n * n * elem_bytes)
                if width > 1
                else int(float(algebra.FACES_PER_Q) * n * n * elem_bytes / float(ranks))
            )
            route_reason = (
                f"width={width} static budget"
                if width > 1
                else ("forced distributed" if _lx_mem.force_distributed_la()
                      else "width=1 distributed")
            )
            record_routing_decision(
                stage="band_tail",
                op="band_tail",
                shape=f"({n_q}, {n}, {n}) {np.dtype(route_dtype)}",
                workspace_bytes=ws_route,
                room_bytes=static_room,
                route="local-batch" if width > 1 else "distributed-face",
                reason=route_reason,
                platform=mesh_platform(mesh_xy),
            )
            left_out_all: list[int] = []
            for q0 in range(0, n_q, width):
                tail.groups.append(_first_stage(
                    range(q0, min(q0 + width, n_q)), tail, fields, coulomb, stored, levels,
                    meta, sym, lap, whole=width > 1, left_out_all=left_out_all))
            fields.close()
            stored.release()
            stored = None
            if left_out_all:
                log.warning(
                    "the bands left out of W are lost in the error of the subtraction at some q; "
                    "no tail is added there",
                    extra=message(
                        "w_band_tail_left_out",
                        found=("q rows", ", ".join(str(iq) for iq in left_out_all)),
                        needs="omitted bands that weigh more than the error of the stored ones",
                        fix="none if number_bands is close to the size of the basis; else more centroids"))
            if not v_store.is_resident:
                v_store.flush(agree=True)
            if tail._held_store is not None:
                tail._held_store.flush(agree=True)
            if tail._fields_store is not None:
                tail._fields_store.flush(agree=True)
            tail.v_screen = op.with_values(v_store.raw)
            if line:
                crystal_bytes = int(crystal.to_host())
                tail.crystal, tail.potentials = crystal, fields
            else:
                rel_c = getattr(crystal, "release", None)
                if callable(rel_c):
                    rel_c()
                crystal_bytes = 0
                crystal = None
            parked = (
                crystal_bytes
                + int(v_store.host_resident_bytes())
                + sum(_parked_host_bytes((g.held, [f for f, _ in g.fields if not isinstance(f, (int, np.integer))]))
                      for g in tail.groups)
            )
            record_host_hold("band tail", parked)
            lap("to the host", tail.v_screen.values if v_store.is_resident else (), sync=True)
    except BaseException as exc:
        if fields is not None:
            fields.close(type(exc), exc, exc.__traceback__)
        if stored is not None:
            stored.release()
        if crystal is not None and tail.crystal is None:
            rel_c = getattr(crystal, "release", None)
            if callable(rel_c):
                rel_c()
        tail.release_all()
        raise
    receipt.update(edge_ev=tail.edge_ry * RYD_TO_EV, n_stored=levels.n_stored, n_mu=n, n_q=n_q,
                   q_per_group=width, real_groups=sum(g.real for g in tail.groups),
                   v_screen_tier=v_store.tier)
    receipt["seconds"]["total before W"] = time.monotonic() - started
    log.info(
        f"  W above band {levels.n_stored}: edge {receipt['edge_ev']:.1f} eV; Coulomb matrix "
        f"weakened to >= {receipt['weakest']:.3f}; (H - e) psi beyond the cutoff "
        f"{receipt['orbital_remainder_ry']:.2f} Ry; {receipt['seconds']['total before W']:.1f} s")
    return tail


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy) -> None:
    """Stage 2, after the W model: two Dyson inverses fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    del config
    lap = Laps(tail.receipt["seconds"])
    n_q, n = int(tail.wedge.n_wedge), int(meta.mu_basis.n_packed)
    line = tail.crystal is not None
    acc, weights = None, tail.wedge.star_sizes()
    qm_bytes = 16.0 * float(n_q) * float(n * n) / max(1, int(mesh_xy.size))
    # W ~ 2 B_k g_k / (z^2 - g_k^2), and the matrices that wait for the stored bands' part.
    # Coordinate cumulative host bytes across live parked Stage-1->Stage-2 intermediates
    # plus all 3 + 4 Stage-2 stores so they spill cleanly to DiskQStore instead of
    # over-committing host RAM (matches gw.stage_inventory.band_tail_plan: cum_h = park_host).
    tail.residues = []
    low = []
    try:
        if line:
            tail.crystal.to_device(mesh_xy)
            acc = tail.potentials.empty_pull()
        acc_bytes = (
            max(
                float(BAND_TAIL_ACC_FIELDS * 8 * int(np.prod(tail.crystal.grid))),
                _resident_object_bytes(acc, mesh_xy),
            )
            if line else 0.0
        )
        avail_finish = _remaining_hbm(
            mesh_xy, wfns, tail.crystal if line else None, extra_bytes=acc_bytes,
        )
        cum_host = _live_tail_parked_host_bytes(tail, mesh_xy)
        for _ in COMMON_POLES:
            st = matrix_store(n_q, n, mesh_xy, waits=True, live_host_bytes=cum_host,
                              available_device_bytes=avail_finish)
            if st.tier == "host":
                cum_host += qm_bytes
            tail.residues.append(st)
        if line:
            dev_left = avail_finish
            for _ in range(4):
                st = matrix_store(n_q, n, mesh_xy, waits=False, live_host_bytes=cum_host,
                                  available_device_bytes=dev_left)
                if st.tier == "device":
                    dev_left = max(0.0, dev_left - qm_bytes)
                elif st.tier == "host":
                    cum_host += qm_bytes
                low.append(st)
        if tail._sym_policy is None and not tail.wedge.is_whole_zone():
            tail._sym_policy = _symmetry_policy(tail.wedge, meta, sym)
        header = validate_tangential_model(
            handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
            capacity=meta.tangential_capacity)
        rep = NamedSharding(mesh_xy, P())
        with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
            with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
                while tail.groups:
                    group = tail.groups.pop(0)
                    q0, q1 = group.span
                    if tail._held_store is not None:
                        n_held = int(group.held["_store_count"])
                        n_trials = int(group.held["_n_trials"])
                        mats = []
                        for m_idx in range(n_held):
                            m_raw = tail._held_store.get_device(
                                m_idx * n_q + q0, m_idx * n_q + q1, consume=True)
                            m_fit = algebra.in_field(m_raw, mesh_xy, real=group.real)
                            safe_delete_owned(m_raw, m_fit)
                            mats.append(m_fit)
                        trial_flat = mats[5:]
                        held = dict(
                            h_sub=mats[0], h_inv=mats[1], weak=mats[2],
                            change=mats[3:5],
                            trials=[(trial_flat[2 * k], trial_flat[2 * k + 1])
                                    for k in range(n_trials)],
                        )
                    else:
                        held = restore_tree_from_host(group.held, consume=True)
                    group.held = {}
                    b, poles2, _ = read_tangential_matrix(io, group.span, meta=meta, header=header)
                    if group.real:
                        b_r, poles2 = algebra.real_columns(b, poles2, mesh_xy)
                        safe_delete_owned(b, b_r)
                        b = b_r
                    lap("read the W model", held, b)
                    operands = [held["h_sub"], held["h_inv"], held["weak"], *held["change"], b,
                                *(t for pair in held["trials"] for t in pair)]
                    out = algebra.run_stage(algebra.pole_stage, mesh_xy, operands, poles2,
                                            whole=tail.receipt["q_per_group"] > 1, edge=tail.edge_ry)
                    _release_parked(operands)
                    del operands, held, b
                    _refuse_unsound(mesh_xy, out)
                    lap("common poles", out)
                    for store, x in zip((*tail.residues, *low), (*out["residues"], *out["low"])):
                        x_c = algebra.in_field(x, mesh_xy, real=False)
                        safe_delete_owned(x, x_c)
                        if not group.real:
                            x_p = _project_symmetry(x_c, tail.wedge, group.span, meta, sym,
                                                    policy=tail._sym_policy)
                            safe_delete_owned(x_c, x_p)
                            x_c = x_p
                        store.put_device(q0, x_c, delete=True)
                    lap("to the host")
                    pull_parts = tuple(out["pull"])
                    for i, (iq, (f_ref, paired)) in enumerate(zip(group.rows, group.fields)):
                        s = _weighted_program(mesh_xy, paired, len(pull_parts))(
                            pull_parts,
                            collectives.device_put_process_local_cached(np.int32(i), rep),
                            collectives.device_put_process_local_cached(np.float64(weights[iq]), rep),
                        )
                        if tail._fields_store is not None:
                            f_dev = tail._fields_store.get_device(int(f_ref), int(f_ref) + 1, consume=True)
                        else:
                            f_dev = collectives.restore_from_host(f_ref, consume=True)
                        acc = tail.potentials.pull(acc, iq, f_dev, s, paired)
                        safe_delete(f_dev, s)
                    group.fields = []
                    _release_parked(pull_parts)
                    lap("electron closure", acc)
                    del out
        for st in (*tail.residues, *low):
            if not st.is_resident:
                st.flush(agree=True)
        if line:
            from lxkit import memory as _lx_mem
            from .band_tail_electrons import internal_electron_sigma
            el_room = (
                int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, low))
                if bool(_lx_mem.run()) else None
            )
            tail.electrons = internal_electron_sigma(
                tail, acc, low, wfns, meta, mesh_xy, sym=sym, lap=lap,
                room_bytes=el_room,
            )
            acc = None
            low = []
    except BaseException:
        if acc is not None:
            _release_parked(acc)
        for st in low:
            st.release()
        tail.release_all()
        raise
    tail.release_work()


@lru_cache(maxsize=8)
def _weighted_program(mesh_xy, real: bool, n_parts: int = 4):
    """One q of the four pull matrices, times the size of its star: ``(4, nu, mu)``."""
    face = NamedSharding(mesh_xy, _FACE)
    rep = NamedSharding(mesh_xy, P())

    def pick(parts, i, w):
        x = w * jnp.stack([jax.lax.dynamic_index_in_dim(p, i, keepdims=False) for p in parts])
        return jnp.real(x) if real else x + 0j

    return jax.jit(pick, in_shardings=((face,) * int(n_parts), rep, rep), out_shardings=face)


@lru_cache(maxsize=4)
def _stack_poles_program(mesh_xy, n_poles: int):
    face = NamedSharding(mesh_xy, _FACE)
    out_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _stack(*parts):
        return jnp.stack(parts, axis=0)

    return jax.jit(_stack, in_shardings=(face,) * int(n_poles), out_shardings=out_sh)


def _pole_matrices(stores: list, mesh_xy, *, available_device_bytes: float | None = None):
    """The residues for ``SharedPoleSource``: one device array ``(pole, nq, mu, mu)``, or the
    stores themselves where that would take a large share of remaining HBM."""
    n_q, n, _ = stores[0].shape
    avail = _device_budget() if available_device_bytes is None else max(0.0, float(available_device_bytes))
    need_bytes = 16.0 * float(len(stores) * n_q) * float(n * n) / max(1, int(mesh_xy.size))
    if avail <= 0.0 or need_bytes > 0.2 * avail:
        return stores
    parts = []
    try:
        for store in stores:
            parts.append(store.materialize_device(consume=True))
            store.release()
        return _stack_poles_program(mesh_xy, len(parts))(*parts)
    finally:
        safe_delete(*parts)


def add_band_tail_sigma(body, tail: BandTail, wfns, meta, mesh_xy, *, config, options: dict,
                        efermi_ry: float):
    """``Sigma_c`` of the common poles, evaluated and laid out exactly like ``body``.

    With internal electrons their band-diagonal term is added too.
    """
    from common.production_report import emit_milestone
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .mpa.sigma_pole_source import SharedPoleSource
    if not tail.residues:
        raise ValueError(
            "GATE band_tail_order: got: add_band_tail_sigma called with empty pole residues; "
            "want: finish_band_tail completed before Sigma_c; why: the common-pole residues "
            "are computed from the finalized tangential W model; fix: run finish_band_tail "
            "before add_band_tail_sigma.")
    lap = Laps(tail.receipt["seconds"])
    diagrams = config.screening.diagrams
    basis = meta.mu_basis
    from lxkit import memory as _lx_mem
    avail_sigma = _remaining_hbm(mesh_xy, wfns, body)
    source = SharedPoleSource(
        tail.poles_ry, _pole_matrices(tail.residues, mesh_xy, available_device_bytes=avail_sigma),
        n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy, consume=True,
        provenance=dict(pole_model="band_tail_common_poles",
                        screening_diagrams=str(getattr(diagrams, "value", diagrams))),
        q_wedge=None if tail.wedge.is_whole_zone() else tail.wedge,
        already_packed=True, active_mask=basis.active_mask)
    sigma_opts = dict(options, fixed_quadrature_session=None, consume_source=True)
    if (sigma_opts.get("stage_plan") is None and sigma_opts.get("room_bytes") is None
            and bool(_lx_mem.run())):
        src_b = None if getattr(source, "host_staged", True) else getattr(source, "B", None)
        sigma_opts["room_bytes"] = int(_remaining_hbm(mesh_xy, wfns, body, src_b))
    with timing.section("band_tail.sigma", announce=True, label="band tail: Sigma_c"):
        extra = compute_sigma_c_mpa_omega_grid(
            wfns, source, meta, mesh_xy, sigma_w_model="mpa", odd_reference=False,
            **sigma_opts)
        total = body.sigma_c_kij + extra.sigma_c_kij
        if tail.electrons is not None:
            total = total.with_head(tail.electrons.relative_to(efermi_ry))
        lap("Sigma_c", jax.tree.leaves(
            getattr(total, "matrices", None) or getattr(total, "pair", total)), sync=True)
    tail.residues = []
    record_host_hold("band tail", 0.0)
    r = tail.receipt
    log.debug("band tail receipt", extra=record("band_tail.receipt", **r))
    details = [
        ("edge", f"{r.get('edge_ev', tail.edge_ry * RYD_TO_EV):.1f} eV"),
        ("poles", f"{len(COMMON_POLES)} common"),
    ]
    if "electron_term_mev" in r:
        lo_e, hi_e = r["electron_term_mev"]
        details.append(("sigma_band_tail", f"[{lo_e:+.0f}, {hi_e:+.0f}] meV"))
    emit_milestone(
        "Completed band-tail Sigma_c",
        elapsed_s=r.get("seconds", {}).get("Sigma_c"),
        details=tuple(details),
    )
    return dataclasses.replace(body, sigma_c_kij=total)
