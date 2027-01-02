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
import contextlib
import dataclasses
import inspect
import os
import time

import jax
from jax import shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import collectives, q_store, timing
from common.gpu_utils import device_budget_bytes, host_bytes_per_process, host_holds, record_host_hold
from common.gvec_fft_box import pad_mask
from common.hermitian_pack import (
    hermitian_pack_shape as _hermitian_pack_shape,
    pack_hermitian_face_program as _pack_hermitian_face_program,
    unpack_hermitian_face_program as _unpack_hermitian_face_program,
)
from common.host_spill import (
    release_spill_tree, restore_tree_from_host, safe_delete, safe_delete_owned,
    spill_tree_host_bytes, spill_tree_to_host,
)
from common.log import get_logger, message, record
from common.units import RYD_TO_EV
from solvers import moment_tail as _moment_tail
from solvers.moment_tail import COMMON_POLES

from . import band_tail_algebra as algebra, band_tail_fields as btf
from .band_tail_crystal import Crystal, build_crystal, read_levels
from .stage_inventory import (
    BAND_TAIL_ACC_FIELDS,
    BAND_TAIL_FFT_TILE_FRAC,
    BAND_TAIL_PARK_HOST_FRAC,
    BAND_TAIL_STORED_DEV_FRAC,
    BAND_TAIL_TURNED_CEIL,
    BAND_TAIL_TURNED_FRAC,
    BAND_TAIL_V_DEV_FRAC,
)

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_MU = P(None, ("x", "y"), None)
#: A static response below this is none: the tail was left out (``omitted_moments``).
_NO_TAIL = 1.0e-5
#: V with imaginary parts below this fraction is real.
_REAL_TOL = 1.0e-6
#: The same for what is stored in float64: nothing but rounding may be lost.
_NO_IMAGINARY_PART = 1.0e-13


#: Share of the device budget one block of transforms may take (at most 4 GiB).  Every block
#: reads the tables and the atoms' bases once, more than a GiB in large cells.
_FFT_TILE = BAND_TAIL_FFT_TILE_FRAC
_PARK_STORE_ATTRS = (
    "_held_store", "_held_real_store",
    "_frame_store", "_frame_real_store",
    "_fields_store", "_fields_real_store",
    "_outside_store", "_outside_real_store",
)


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
        q_irr, nk_tot = getattr(sym, "q_irr_full_idx", None), getattr(sym, "nk_tot", None)
        if q_irr is None or nk_tot is None or int(np.asarray(q_irr).size) >= int(nk_tot):
            return
        used_sym_idx = getattr(sym, "sym_idx_q", None)
    kpts, sym_mats_k, kgrid = (
        getattr(sym, "unfolded_kpts", None), getattr(sym, "sym_mats_k", None), getattr(meta, "kgrid", None),
    )
    if kpts is None or sym_mats_k is None or kgrid is None:
        return
    kpts_arr = np.asarray(kpts, dtype=np.float64)
    kg_raw = np.asarray(kgrid, dtype=np.float64)
    mats = np.asarray(sym_mats_k, dtype=np.int64)
    if (kpts_arr.ndim != 2 or kpts_arr.shape[0] == 0 or kpts_arr.shape[1] != 3
            or kg_raw.shape != (3,) or not np.all(kg_raw > 0) or not np.array_equal(kg_raw, np.rint(kg_raw))
            or mats.ndim != 3 or mats.shape[1:] != (3, 3)):
        return
    ops = mats[np.unique(np.asarray(used_sym_idx, dtype=np.int64))] if (used_sym_idx is not None and len(used_sym_idx)) else mats
    ops = np.concatenate([ops, (-np.eye(3, dtype=np.int64))[None, :, :]], axis=0)
    from symmetry_maps import lattice_integer_action
    k0 = kpts_arr[0]
    _, _, ok = lattice_integer_action(np.rint(kg_raw).astype(np.int64), ops, ops @ k0 - k0[None, :], tau_step_tol=1.0e-5)
    if not bool(ok.all()):
        raise ValueError(
            f"GATE sigma_band_tail_kgrid: got: a shifted or non-G_q-closed k grid ({int(np.sum(~ok))}/{ok.size} "
            "q-wedge/TRS operations fail integer lattice closure) with a reduced q wedge; want: a k "
            "grid closed under every symmetry operation of the q wedge and time reversal; why: "
            "sigma_band_tail sums the closure over the irreducible q wedge and averages over the "
            "star of k to restore the full zone; fix: use an unshifted/G_q-closed k grid, or set "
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


def _file_backed_zeta_path(zeta_source, mesh_xy) -> str | None:
    """Return agreed on-disk ``zeta_q.h5`` path when ``zeta_source`` is file-backed, else ``None``.

    A live source may have its file as well: it is complete once the source is closed, which
    the driver does before Stage 2.
    """
    from file_io.commit_state import agreed_path_exists
    if zeta_source is None:
        return None
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return os.fspath(zeta_source.path) if getattr(zeta_source, "in_file", False) else None
    raw = zeta_source if isinstance(zeta_source, (str, os.PathLike)) else getattr(zeta_source, "path", None)
    cand = os.fspath(raw) if isinstance(raw, (str, os.PathLike)) else ""
    return cand if (cand and agreed_path_exists(cand, is_file=True, mesh=mesh_xy)) else None


def _crystal_park_estimate_bytes(crystal, mesh_xy) -> float:
    """Per-local-device host bytes ``crystal.to_host()`` will park for Stage 2."""
    est_fn = getattr(crystal, "park_host_bytes", None)
    return float(est_fn(mesh_xy)) if callable(est_fn) else 0.0


def _groups_host_bytes(groups) -> int:
    """Host-resident bytes parked across ``groups`` (``held`` + host-spilled ``fields`` + ``outside``)."""
    return sum(
        spill_tree_host_bytes(
            (g.held, [f for f, _ in g.fields if collectives.is_host_spill(f)], g.outside),
            include_numpy=False,
        )
        for g in groups
    )


def _live_tail_parked_host_bytes(tail: BandTail, mesh_xy) -> float:
    """Per-local-device host bytes currently parked on ``tail`` (held, fields, live v_screen)."""
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    v_park = (
        tail._v_screen_store
        if tail._v_screen_store is not None
        else (None if tail.v_screen is None else getattr(tail.v_screen, "values", tail.v_screen))
    )
    stores = (v_park, *(getattr(tail, a) for a in _PARK_STORE_ATTRS))
    total = spill_tree_host_bytes(stores, include_numpy=False) + _groups_host_bytes(tail.groups)
    return float(total) / float(n_loc)


@dataclass
class _Group:
    """Some consecutive q and what the second stage needs of them, in host memory or disk scratch."""

    rows: range
    real: bool = False                  # its matrices are real
    real_frame: bool = False            # frame_stage dtype (matches Stage 1 bit-exact)
    packed_herm: bool = False           # weak/change/window parked via mirror-half Hermitian pack
    whole: bool | None = None           # per-group whole-matrix route (False for small tail groups)
    #: ``weak`` = C = [1 + K_t(0)]^-1, ``change`` = K_t(i nu_s) - K_t(0) for s = 1, 2 (3 with five moments),
    #: the 4 (5) Hermitian ``window`` moments (and optional ``h_sub``, ``h_inv`` when not deferred),
    #: or disk-store metadata when disk-backed.
    held: dict = field(default_factory=dict)
    fields: list = field(default_factory=list)     # (HostSpill or q-ref, paired) per q
    outside: list = field(default_factory=list)    # per q parked Hermitian C_0..C_2 for gw.band_tail_outside

    @property
    def span(self) -> tuple:
        return self.rows.start, self.rows.stop


def _group_whole(tail: "BandTail", group: _Group, n: int, mesh, *, dtype=None) -> bool:
    """Per-group whole-matrix route: never routes a tail group smaller than P to 1-GPU local_batch."""
    if group.whole is not None:
        return bool(group.whole)
    width = int(tail.receipt.get("q_per_group", 1))
    n_grp = len(group.rows)
    if width <= 1 or n_grp <= 1:
        return False
    if n_grp >= width:
        return True
    dt = (np.float64 if group.real else np.complex128) if dtype is None else dtype
    return algebra.group_width(n_grp, int(n), mesh, dtype=dt) > 1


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
    indicators: dict | None = None      # per state: half the distance of the two bounds, the outside term (Ry)
    outside: object = None              # products outside of the space (gw.band_tail_outside.OutsideTerm)
    first: float = 1.0                  # lowest energy of the omitted electrons over the edge
    poles: tuple = COMMON_POLES         # energies of ``residues`` over the edge
    exact_product: bool = False         # one exact product for the stored bands (gw.band_tail_exact)
    samples: object = None              # W from samples on the imaginary axis (gw.band_tail_samples.SampleRule)
    n_external: int = 0
    receipt: dict = field(default_factory=lambda: dict(seconds={}))
    _v_screen_store: object = None      # owning QStore backing v_screen.values
    _held_store: object = None          # optional complex128 DiskQStore for parked Hermitian matrices
    _held_real_store: object = None     # optional float64 DiskQStore for real parked Hermitian matrices
    _frame_store: object = None         # optional complex128 DiskQStore for (h_sub, h_inv) when parked
    _frame_real_store: object = None    # optional float64 DiskQStore for real (h_sub, h_inv) when parked
    _fields_store: object = None        # optional complex128 DiskQStore for parked fields
    _fields_real_store: object = None   # optional float64 DiskQStore for real parked fields
    _outside_store: object = None       # optional complex128 DiskQStore for Hermitian-packed outside C_0..C_2
    _outside_real_store: object = None  # optional float64 DiskQStore for real Hermitian-packed outside C_0..C_2
    _sym_policy: object = None          # cached QgridTrsPolicy hoisted once per BandTail
    _park_to_disk: bool = False         # whether lazy disk parking is active
    _defer_frame: bool = False          # recompute (h_sub, h_inv) from live V_q in Stage 2
    _herm_pack_shape: tuple[int, int] | None = None
    _zeta_path: str | None = None       # file-backed zeta_q.h5 path for Stage-2 re-streaming
    _g_s: float | None = None           # spin degeneracy factor from psp.dft_scalars

    @property
    def poles_ry(self) -> np.ndarray:
        return self.edge_ry * np.asarray(self.poles)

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
            fn = getattr(self.potentials, "close", None)
            if callable(fn):
                fn()
            self.potentials = None
        for attr in _PARK_STORE_ATTRS:
            st = getattr(self, attr, None)
            if st is not None:
                st.release()
                setattr(self, attr, None)
        if self.outside is not None:
            rel_out = getattr(self.outside, "release", None)
            if callable(rel_out):
                rel_out()
            self.outside = None
        self._sym_policy = self._herm_pack_shape = self._zeta_path = None
        self._park_to_disk = self._defer_frame = False
        for g in self.groups:
            release_spill_tree((g.held, [f for f, _ in g.fields if collectives.is_host_spill(f)], g.outside))
            g.held, g.fields, g.outside = {}, [], []
        self.groups = []
        if self.crystal is not None:
            rel = getattr(self.crystal, "release", None)
            if callable(rel):
                rel()
            self.crystal = None
        record_host_hold("band tail", spill_tree_host_bytes(self.residues, include_numpy=False))

    def release_all(self) -> None:
        """Idempotently release every GPU, host, disk, and file resource held by the tail."""
        self.release_v_screen()
        release_spill_tree(self.residues)
        self.residues = []
        self.release_work()
        record_host_hold("band tail", 0.0)


@dataclass
class BandTailHandoff:
    """Reusable ground-state crystal, frame, fields, and moments handed from ``run_forces`` to ``build_band_tail``.

    Ownership transfers to :func:`build_band_tail` when passed via ``prebuilt=``; callers that
    abort before calling :func:`build_band_tail` MUST call :meth:`release` in ``finally``.
    """

    crystal: Crystal | None = None
    potentials: object = None
    frame_h_sub: object = None          # QStore (n_q, n_mu, n_mu) of h_sub
    frame_h_inv: object = None          # Optional QStore (n_q, n_mu, n_mu) of h_inv (when not defer_frame)
    fields: jax.Array | None = None     # Optional (n_q, nu, n_G) device fields (when sigma_band_tail)
    stored: object = None               # QStore (4*n_sets*n_q, n_mu, n_mu): set-0 (and optional bt set-1)
    closure: object = None              # QStore (4*n_sets*n_q, n_mu, n_mu): set-0 (and optional bt set-1)
    real: np.ndarray | None = None      # (n_q,) bool: paired (real field/moments) per q
    fixed_q: np.ndarray | None = None   # (n_q,) bool: fixed(iq) & real_matrices(V_q) per q
    frame_real: np.ndarray | None = None  # (n_q,) bool: whether frame_stage ran in float64 per q
    odd_part: float = 0.0               # max relative odd norm from Potentials.make
    receipt: dict = field(default_factory=dict)  # crystal receipt (orbital_remainder_ry, etc.)
    has_bt_window: bool = False         # True iff set-1 in stored/closure/crystal matches sigma_band_tail window
    bt_window: np.ndarray | None = None # (n_k, n) window array used when has_bt_window=True
    bt_n_external: int = 0              # n_external used when has_bt_window=True
    bt_n_internal: int = 0              # n_internal used when has_bt_window=True
    kernel_tol: float = 1.0e-5          # kernel_tol used to build crystal (forces Invariant #2)
    n_q: int = 0
    n_g: int = 0                        # fields.g.shape[-1] for proposed_park_bytes estimate
    all_fixed_trim: bool = False        # True iff all(potentials.fixed(iq) for iq in range(n_q))

    def release(self) -> None:
        """Idempotently release every GPU, host, disk, and file resource still held on this handoff."""
        if self.potentials is not None:
            fn = getattr(self.potentials, "close", None)
            if callable(fn):
                fn()
            self.potentials = None
        for attr in ("frame_h_sub", "frame_h_inv", "stored", "closure"):
            st = getattr(self, attr, None)
            if st is not None:
                rel = getattr(st, "release", None)
                if callable(rel):
                    rel()
                setattr(self, attr, None)
        if self.fields is not None:
            release_spill_tree(self.fields)
            self.fields = None
        if self.crystal is not None:
            rel = getattr(self.crystal, "release", None)
            if callable(rel):
                rel()
            self.crystal = None
        self.has_bt_window = False
        self.bt_window = None


@lru_cache(maxsize=4)
def _real_rows_by_mu_program(mesh):
    """Convert ``(1, nu, n_G)`` complex even fields on ``_BY_MU`` to ``float64`` :func:`btf.real_rows`."""
    return jax.jit(
        shard_map(btf.real_rows, mesh=mesh, in_specs=_BY_MU, out_specs=_BY_MU, check_vma=False),
        out_shardings=NamedSharding(mesh, _BY_MU),
    )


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
    return max(0.0, float(device_budget_bytes()) - used)


def _should_park_to_disk(proposed_host_bytes: float, mesh_xy) -> bool:
    """Agreed decision to park Stage-1->Stage-2 intermediates on rank-local disk scratch.

    A copy of zeta in host memory counts as free: it goes when the first stage ends.
    """
    from common.stage_plan import choose_q_tier
    from distrib_la import mesh_is_cpu
    pol, tpin = collectives.disk_q_spill_policy(), collectives.tier_pin_policy()
    if pol == "on":
        return True
    if pol == "off" or (mesh_xy is not None and mesh_is_cpu(mesh_xy)) or tpin in ("gpu", "host"):
        return False
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    free = float(host_bytes_per_process(BAND_TAIL_PARK_HOST_FRAC)) + BAND_TAIL_PARK_HOST_FRAC * host_holds().get("zeta", 0.0)
    hcap = free / float(n_loc)
    local_disk = choose_q_tier(
        float(proposed_host_bytes), room_bytes=0.0, host_budget_bytes=hcap,
        device_headroom_frac=0.0, host_headroom_frac=1.0,
        disk_policy=pol, tier_pin=tpin, is_cpu=False,
    ) == "disk"
    return collectives.reduce_scalar_processes(float(local_disk), op="or") > 0.0


def matrix_store(
    n_rows: int, n: int, mesh_xy, *, waits: bool, live_host_bytes: float = 0.0,
    available_device_bytes: float | None = None, device_fraction: float = BAND_TAIL_V_DEV_FRAC,
    dtype=np.complex128,
):
    """A store of ``(n_rows, n, n)`` faces on device, host, or disk; on the device it holds nothing yet."""
    from common.q_store import DeviceQStore, allocate_q_store
    from common.q_sweep import allocate_q_spill_output
    shape, face = (n_rows, n, n), NamedSharding(mesh_xy, _FACE)
    avail = float(device_budget_bytes()) if available_device_bytes is None else max(0.0, float(available_device_bytes))
    store_bytes = float(np.dtype(dtype).itemsize) * float(n_rows * n * n) / max(1, int(mesh_xy.size))
    if (not waits and collectives.disk_q_spill_policy() != "on"
            and avail > 0.0 and store_bytes < float(device_fraction) * avail):
        later = getattr(DeviceQStore, "later", None)
        if callable(later):
            return later(shape, dtype, face, mesh_xy=mesh_xy)
        return allocate_q_store(shape, dtype, face, tier="device", tag="band_tail")
    return allocate_q_spill_output(
        shape, dtype, face, live_host_bytes=float(live_host_bytes), tag="band_tail", as_q_store=True,
    )


# ---------------------------------------------------------------------------
# The potentials of the interpolation vectors
# ---------------------------------------------------------------------------

def _zeta_reader(zeta_source, meta, mesh_xy, *, room_bytes: int | None = None):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists.

    ``read(iq, take=f)`` keeps no whole zeta on the device: ``f(part, first)`` gets every rank's
    own rows ``first .. first + m`` as ``(1, m P, n_G)``, part after part, and owns them
    (``rows=m`` sets their number; :func:`isdf.zstore.read_rows`).  The source is the copy in
    host memory or the file; a store that still has to be solved gives one part, the whole.
    """
    from file_io.slab_io import SlabIO
    from isdf.zstore import read_rows, zeta_file_fetch
    from .hl_ppm import _live_zeta_room_kw, _open_hl_zeta_reader

    ctx, is_live = _open_hl_zeta_reader(zeta_source, meta=meta, mesh_xy=mesh_xy)
    loader = ctx.__enter__()
    closed, streams = [False], []        # the file's row stream, from the first read on

    def close(exc_type=None, exc_val=None, exc_tb=None):
        if not closed[0]:
            closed[0] = True
            for stream in filter(None, streams):
                stream.close(context_error=exc_val, agree=exc_val is None)
            ctx.__exit__(exc_type, exc_val, exc_tb)

    try:
        g_all = np.asarray(loader.gvec_components)
        ngk = np.asarray(loader.ngk_per_q)
    except BaseException as exc:
        close(type(exc), exc, exc.__traceback__)
        raise

    if is_live and hasattr(loader, "read_1q"):
        def read(iq, take=None, *, rows=None):
            return loader.read_1q(iq, take, rows=rows, **_live_zeta_room_kw(loader, room_bytes))
        read.takes_parts = True
        return read, g_all, ngk, close
    if is_live:
        extra_kw = _live_zeta_room_kw(loader, room_bytes)
        return partial(loader.materialize_1q_zeta, **extra_kw), g_all, ngk, close

    def read(iq, take=None, *, rows=None):
        if not streams:
            streams.append(SlabIO.open_row_stream(str(zeta_source), "zeta_q_G", mesh=mesh_xy))
        if streams[0] is not None:
            mu_pad = int(meta.mu_basis.n_packed)
            fetch = zeta_file_fetch(
                streams[0], mesh_xy, meta.mu_basis, mu_pad, int(loader.n_rmu), int(iq))
            return read_rows(mesh_xy, mu_pad, int(g_all.shape[-1]), fetch, take, rows=rows)
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        # A collective read must not wait for a collective of the device queue.
        z = jax.block_until_ready(meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True))
        return z if take is None else take(z, 0)

    read.takes_parts = True
    return read, g_all, ngk, close


def _five(crystal) -> bool:
    """Whether the crystal was built for five closure moments."""
    return bool(getattr(crystal, "five", False))


def _wedge_q(op, meta) -> np.ndarray:
    """Crystal q of V's rows, in the convention of the zeta sphere."""
    if op.is_whole_zone():
        from symmetry_maps import bgw_integer_q_to_fractional
        kg = np.asarray(meta.kgrid, dtype=np.int64)
        coords = np.stack(np.unravel_index(np.arange(int(op.values.shape[0])), tuple(kg)), axis=-1)
        return bgw_integer_q_to_fractional(coords, kg)
    return np.asarray(op.q_irr_frac, dtype=np.float64)


class Potentials:
    """``F_nu = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` for the rows of V, against the tables.

    ``zeta`` is read once per q; the fields are then passed around as rows split over all
    ranks, ``(1, nu, n_G)``.
    """

    def __init__(self, crystal: Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy, reader=None):
        from common.fft_helpers import SphereBoxPlan
        from symmetry_maps import self_negative_q_mask
        from .compute_vcoul import compute_v_q_per_G
        from .gw_init_vcoul import _vcoul_bvec_and_cutoff
        from .v_q_g_flat import v_head_fn_in_V
        self.crystal, self.mesh, self.n_q = crystal, mesh_xy, int(op.values.shape[0])
        self._n_sets = len(crystal.sets)
        self._read, g_all, ngk, self._close_fn = reader or _zeta_reader(zeta_source, meta, mesh_xy)
        try:
            if int(g_all.shape[0]) != self.n_q:
                raise ValueError(
                    f"GATE w_band_tail_zeta_rows: got: {g_all.shape[0]} zeta rows for {self.n_q} "
                    "rows of V; want: one per q; why: fields and Coulomb matrix must share q; "
                    "fix: rebuild zeta.")
            self.q = _wedge_q(op, meta)
            bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(config, wfn)
            self._cart = np.asarray(bvec, float)
            v = np.asarray(compute_v_q_per_G(
                self.q, g_all, bvec=bvec, cell_volume=float(meta.cell_volume),
                sys_dim=int(meta.sys_dim),
                vcoul_cutoff_ry=vcoul_cutoff_ry,
                bdot=np.asarray(wfn.bdot, float) if int(meta.sys_dim) == 0 else None,
                fft_grid=np.asarray(meta.fft_grid, np.int32),
                v_head_fn=v_head_fn_in_V(
                    mc_average_vcoul_body=bool(getattr(config.head, "mc_average_vcoul_body", False)),
                    sys_dim=int(meta.sys_dim), kgrid=tuple(int(n) for n in meta.kgrid),
                    bvec=bvec, cell_volume=float(meta.cell_volume))), dtype=np.float64)
            n_g = int(g_all.shape[-1])
            self.live = pad_mask(ngk, n_g)
            self.v = np.where(self.live, v, 0.0)
            self.g = np.where(self.live[:, None, :], g_all, 0)
            self.plan = SphereBoxPlan.from_gvecs(self.g[:, 0], self.g[:, 1], self.g[:, 2],
                                                 crystal.grid, mask=self.live)
            pos_fn = getattr(crystal, "atom_positions_for_waves", None)
            self._position = pos_fn() if callable(pos_fn) else None
            self._n_local = -(-int(meta.mu_basis.n_packed) // int(mesh_xy.size))
            self._fixed_mask = self_negative_q_mask(op.full_rows, kgrid=meta.kgrid)
            # Skip Bloch phase=1 at Gamma only when every TRIM q is Gamma so multi-q
            # TRIM points share one compiled moment_program / pull_program executable.
            self._skip_zero_phase = bool(
                np.all(np.asarray(op.full_rows, dtype=np.int64)[self._fixed_mask] == 0)
            )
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
        return bool(self._fixed_mask[int(iq)])

    def waves(self, iq: int) -> tuple:
        """``(Waves, whether two fields may share a transform)``."""
        waves, paired = btf.make_waves(
            self.q[iq], self.g[iq].T, self.live[iq], cart=self._cart, plan=self.plan,
            position=self._position, skip_zero_phase=self._skip_zero_phase)
        return jax.tree.map(partial(collectives.replicate_to_mesh, mesh=self.mesh), waves), paired

    def _block_units(self, paired: bool, fields_per_orb: float) -> int:
        from runtime.tiles import static_cap_bytes, tile_units
        size = 16.0 * float(fields_per_orb) * int(np.prod(self.crystal.grid))
        return tile_units(size, -(-self._n_local // (2 if paired else 1)), balanced=True,
                          cap_bytes=static_cap_bytes(_FFT_TILE))

    def block(self, paired: bool, with_local: bool = False) -> int:
        """Complex fields per transform: as many as fill a tile, never more than a rank has."""
        products = (26 if _five(self.crystal) else 12) * self._n_sets + (6 if with_local else 0)
        return self._block_units(paired, 20 + 2 * products)

    def pull_block_size(self, paired: bool, with_local: bool = False) -> int:
        """Complex fields per transform in :meth:`pull` (26 batched grids + cuFFT workspace vs 68)."""
        return self._block_units(
            paired, 48.0 * (26 + (14 if _five(self.crystal) else 0) + (6 if with_local else 0)) / 26)

    def make(self, iq: int, h_inv, *, real: bool, sync_odd: bool = True) -> tuple:
        """``(F, waves, paired, odd part taken out)`` of one q; ``h_inv`` ``(1, nu, mu)``.

        Where two fields may share a transform they are real functions.  Then the parts of zeta become real
        rows as they come, half as large, and so are the products with ``h_inv``.
        """
        waves, paired = self.waves(iq)
        paired, v, odd = paired and real, self.v[iq], 0.0
        if not paired:
            rows = self._read(iq)
        else:
            partner = np.asarray(waves.partner.addressable_data(0))
            v, rep = 0.5 * (v + v[partner]), NamedSharding(self.mesh, P())
            put, rows = btf.even_rows_program(self.mesh), None
            odd = collectives.device_put_process_local_cached(np.float64(0.0), rep)

            def take(part, first: int) -> None:
                nonlocal rows, odd
                if rows is None:
                    rows = jnp.zeros((1, int(h_inv.shape[2]), int(part.shape[2])), jnp.float64,
                                     device=NamedSharding(self.mesh, _BY_MU))
                rows, odd = put(rows, odd, part, waves.partner,
                                collectives.device_put_process_local_cached(np.int32(first), rep))
                safe_delete(part)

            if getattr(self._read, "takes_parts", False):
                self._read(iq, take=take)
            else:
                take(self._read(iq), 0)
        # Real rows stay real: beside complex q the group's matrices are complex, and complex rows count as fields.
        h_own = algebra.in_field(h_inv, self.mesh, real=True) if paired else h_inv
        f = btf.field_program(self.mesh)(rows, h_own, collectives.replicate_to_mesh(v, self.mesh))
        safe_delete(rows)
        safe_delete_owned(h_own, h_inv)
        return f, waves, paired, (float(odd) if sync_odd else odd)

    def closure(self, f, waves, paired: bool, *, with_local: bool = False):
        """Closure moments of every orbital set, ``(set kappa, nu, mu)``, real where paired.

        ``with_local``: behind them those of a purely local Hamiltonian (:func:`btf.moment_program`).
        """
        c = self.crystal
        moments = btf.moment_program(
            self.mesh, self.plan, self.block(paired, with_local), paired, len(c.sets), with_local)(
                f, waves, tuple(c.sets))
        if c.atoms is None:
            return moments
        on_atoms = self.on_atoms(f, waves, paired)
        try:
            return btf.atom_moments_program(self.mesh, len(c.sets))(moments, on_atoms, tuple(s.kernel for s in c.sets))
        finally:
            safe_delete(on_atoms)

    def on_atoms(self, f, waves, paired: bool):
        """The fields in the bases of this rank's atoms, :func:`gw.band_tail_fields.atom_projection_program`."""
        atoms, block = self.crystal.atoms, self._block_units(paired, 4.0)
        return btf.atom_projection_program(self.mesh, self.plan, block, paired)(f, waves, atoms.index, atoms.basis)

    def row_parts(self, f, paired: bool, *, n_mats: int = 4) -> list:
        """``[(start, rows)]``: the fields of every rank in parts whose products with ``n_mats`` matrices fill a tile."""
        from runtime.tiles import static_cap_bytes, tile_units
        n = int(f.shape[1]) // int(self.mesh.size)
        n_rows = tile_units((8.0 if paired else 16.0) * max(4, int(n_mats)) * int(f.shape[2]), n, balanced=True,
                            cap_bytes=static_cap_bytes(BAND_TAIL_TURNED_FRAC, ceil=BAND_TAIL_TURNED_CEIL))
        return [(collectives.replicate_to_mesh(np.int32(i), self.mesh), n_rows) for i in range(0, n, n_rows)]

    def empty_pull(self, *, with_local: bool = False):
        return btf.empty_pull_for_crystal(
            self.mesh, self.crystal, plan=self.plan, **(dict(local=True) if with_local else {}))

    def pull_sets(self, accs: tuple, iq: int, f, s_list: tuple, paired: bool, *, waves=None) -> tuple:
        """Share ``waves`` and ``on_atoms`` across ``accs`` using each set's own bounded single-kind pull kernel.

        Entries of ``accs`` may be :class:`btf.PulledG` accumulators or compact 26-row outside tables
        (which carry zero atom contribution and skip ``atom_pulls_program``).  Running one kind per
        compiled kernel reuses cached non-indicator ``full5`` executables and avoids inflating
        plane-slab / ``cyl_fin`` HBM by 2-5x when ``band_tail_indicators = true``.
        """
        own_w = waves is None
        w = self.waves(iq)[0] if own_w else waves
        try:
            first_pg = next(a for a in accs if isinstance(a, btf.PulledG))
            pulled = []
            for a, s in zip(accs, s_list):
                kind = btf._pull_kind(a)
                n_both = btf.N_SECOND + btf._PULL_KINDS[kind][1]
                block = self._block_units(paired, 48.0 * n_both / 26.0)
                t = a.table if isinstance(a, btf.PulledG) else a
                for start, n_rows in self.row_parts(f, paired, n_mats=int(s.shape[0])):
                    t = btf.pull_table_program(self.mesh, self.plan, block, paired, n_rows, kind)(
                        t, f, s, w, first_pg.g_grid, first_pg.g_tables, start)
                pulled.append(dataclasses.replace(a, table=t) if isinstance(a, btf.PulledG) else t)
            accs = tuple(pulled)
            if self.crystal.atoms is None or not any(isinstance(a, btf.PulledG) and a.kernel is not None for a in accs):
                return accs
            on_atoms = self.on_atoms(f, w, paired)
            try:
                out = []
                for a, s in zip(accs, s_list):
                    if isinstance(a, btf.PulledG) and a.kernel is not None:
                        of_atoms = s[1: (5 if a.five else 4)]
                        a = dataclasses.replace(a, kernel=btf.atom_pulls_program(self.mesh)(a.kernel, on_atoms, of_atoms))
                    out.append(a)
                return tuple(out)
            finally:
                safe_delete(on_atoms)
        finally:
            if own_w:
                safe_delete(*jax.tree.leaves(w))

    def pull(self, acc, iq: int, f, s, paired: bool, *, waves=None):
        """Add ``sum_kappa Tr[S_kappa M_kappa]`` of one q; ``s`` ``(4 or 5, nu, mu)``, two more where ``acc.local``."""
        return self.pull_sets((acc,), iq, f, (s,), paired, waves=waves)[0]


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
                    available_device_bytes: float | None = None,
                    only_set1: bool = False):
    """Store of ``stored_band_moments``: row ``(4 set + kappa) n_q + iq``; float64 if all are made at once and real."""
    from ._bank_moments import stored_band_moments
    from .response_bank import _bank_execution
    receipt = dict(seconds={}, memory=[], compiled=[])
    has_window = levels.window is not None
    if only_set1:
        if not has_window:
            raise ValueError("_stored_moments(only_set1=True) requires levels.window")
        n_sets, fuse_sets = 1, False
        passes = [(0, dict(left=levels.window, n_final=levels.n_internal))]
    else:
        n_sets = 2 if has_window else 1
        fuse_sets = has_window and (int(levels.n_internal) == int(levels.n_stored))
        passes = (
            [(0, dict(extra_lefts=(levels.window,)))] if fuse_sets
            else [(0, {})] + ([(4, dict(left=levels.window, n_final=levels.n_internal))] if has_window else [])
        )
    n_q, n = len(qids), int(meta.mu_basis.n_packed)
    avail = float(device_budget_bytes()) if available_device_bytes is None else max(0.0, float(available_device_bytes))

    def store_of(dtype):
        return matrix_store(
            4 * n_sets * n_q, n, mesh_xy, waits=False, available_device_bytes=avail, dtype=dtype,
            device_fraction=BAND_TAIL_STORED_DEV_FRAC * np.dtype(dtype).itemsize / 16.0,
        )

    store = store_of(np.complex128)
    ranks = max(1, int(mesh_xy.size))
    avail_batch = max(0.0, avail - (16.0 * float(4 * n_sets * n_q * n * n) / ranks if store.is_resident else 0.0))
    per_q_m = 16.0 * float((4 * n_sets + 1) if fuse_sets else 5) * float(n * n) / ranks
    width = min(n_q, max(1, int(0.25 * avail_batch // max(1.0, per_q_m))))
    try:
        for row0, kw in passes:
            for q0 in (min(q, n_q - width) for q in range(0, n_q, width)):
                moments = stored_band_moments(
                    wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids[q0:q0 + width]),
                    execute=_bank_execution(meta, mesh_xy, receipt, config), dft_energy=levels.band_energy, **kw)
                real = len(passes) == 1 and width == n_q and all(
                    bool(np.all(algebra.real_matrices(moments[idx], mesh_xy, _NO_IMAGINARY_PART)))
                    for idx in range(int(moments.shape[0])))
                if real:                                        # half to move and to keep
                    store.release()
                    store = store_of(np.float64)
                for idx in range(int(moments.shape[0])):
                    m_raw = moments[idx]
                    m_idx = algebra.in_field(m_raw, mesh_xy, real=real)
                    safe_delete_owned(m_raw, m_idx, moments)
                    store.put_device((row0 + idx) * n_q + q0, m_idx, delete=True)
                safe_delete(moments)
        if not store.is_resident:
            store.flush(agree=True)
    except BaseException:
        store.release()
        raise
    return store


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
    a_dev, m0_dev = algebra.trial_stats_program(mesh_xy)(products, zeroth)
    a, m0 = jax.device_get((a_dev, m0_dev))
    return _eval_trial_bounds(a, m0, lowest)


def _refuse_unsound(mesh_xy, *trees) -> None:
    """``GATE w_band_tail_moments``: every matrix the algebra returned must be finite."""
    if not algebra.all_finite(jax.tree.leaves(trees), mesh_xy):
        raise ValueError(
            "GATE w_band_tail_moments: got: moments of the omitted bands that no positive measure "
            "has; want: positive ones; why: closure minus stored bands is lost in the error of the "
            "subtraction; fix: raise number_bands or the centroid count, or set w_band_tail = "
            "false.")


def _cast_field(arr, mesh, *, real: bool, keep=None):
    out = algebra.in_field(arr, mesh, real=real)
    safe_delete_owned(arr, out, keep)
    return out


def _apply_face_op(arr, fn):
    out = fn(arr)
    safe_delete_owned(arr, out)
    return out


def _to_complex_sym(arr, mesh, *, real: bool, tail: BandTail, span, meta, sym):
    out = _cast_field(arr, mesh, real=False)
    if not real:
        proj = _project_symmetry(out, tail.wedge, span, meta, sym, policy=tail._sym_policy)
        safe_delete_owned(out, proj)
        out = proj
    return out


def _drop_local_functions(crystal) -> None:
    """Free the atoms' local functions themselves, which only the forces need (5.7 GB per GPU for 368 atoms on four).

    A function of its own, so that no name of the caller keeps them alive.
    """
    states = getattr(crystal, "atom_states", None)
    if states is not None:
        drop = dict(local=None, **({"envelope": None} if hasattr(states, "envelope") else {}))
        crystal.atom_states = dataclasses.replace(states, **drop)


def _accepts_kw(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _merge_sequence_picks(receipt: dict, picks: dict, rows) -> None:
    """Merge optional per-q ``first_sound`` choice indices into ``receipt['sequence_picks']`` and warn on fallbacks."""
    if not picks:
        return
    stored = receipt.setdefault("sequence_picks", {})
    flagged, row_list = [], list(rows)
    for key, vals in picks.items():
        arr = np.asarray(vals, dtype=np.int64).reshape(-1)
        counts = stored.setdefault(str(key), {})
        for idx_i, p in enumerate(arr):
            pi = int(p)
            counts[str(pi)] = counts.get(str(pi), 0) + 1
            if pi > 0 or pi == -1:
                q_lbl = row_list[idx_i] if idx_i < len(row_list) else idx_i
                flagged.append(f"{key}[q={q_lbl}]={pi}")
    if flagged:
        log.warning(
            "band tail fallback sequence choice used",
            extra=message(
                "w_band_tail_sequence_pick",
                found=("picks", ", ".join(flagged[:16]) + (" ..." if len(flagged) > 16 else "")),
                needs="primary choice (pick = 0) at every q",
                fix="inspect receipt['sequence_picks']; raise number_bands or centroid count if widespread"))


def _get_or_alloc_disk_store(tail: BandTail, attr: str, shape, dtype, sharding, tag: str):
    st = getattr(tail, attr)
    if st is None:
        from common.q_sweep import allocate_q_spill_output
        st = allocate_q_spill_output(shape, dtype, sharding, force_disk=True, tag=tag, as_q_store=True)
        setattr(tail, attr, st)
    return st


def _park_field(tail: BandTail, iq: int, f, paired: bool, mesh, n_q: int) -> tuple:
    """Park one q-point's field ``f`` (file-backed zeta ref, disk store, or host spill)."""
    if tail._zeta_path is not None:
        safe_delete(f)
        return int(iq), paired
    if tail._park_to_disk:
        is_real_f = bool(paired and not jnp.iscomplexobj(f))
        attr, dtype, tag, kind = (
            ("_fields_real_store", np.float64, "band_tail_fields_real", "real_disk")
            if is_real_f else
            ("_fields_store", np.complex128, "band_tail_fields", "cplx_disk")
        )
        st = _get_or_alloc_disk_store(
            tail, attr, (n_q, int(f.shape[1]), int(f.shape[2])), dtype, NamedSharding(mesh, _BY_MU), tag,
        )
        st.put_device(iq, f, delete=True)
        return (kind, int(iq)), paired
    return collectives.spill_to_host(f), paired


def _restore_field(tail: BandTail, iq: int, i: int, f_ref, paired: bool, h_inv_for_fields, mesh) -> tuple:
    """Restore one q-point's field ``f`` and optional ``waves`` for Stage-2 pull."""
    if h_inv_for_fields is not None:
        from common.q_store import slice_q_span
        h_inv_1q = slice_q_span(h_inv_for_fields, i, 1, mesh)
        f_dev, waves_iq, _, odd_iq = tail.potentials.make(iq, h_inv_1q, real=paired, sync_odd=False)
        safe_delete_owned(h_inv_1q, h_inv_for_fields)
        if isinstance(odd_iq, jax.Array):
            safe_delete(odd_iq)
        return f_dev, waves_iq
    if isinstance(f_ref, tuple) and len(f_ref) == 2 and f_ref[0] in ("real_disk", "cplx_disk"):
        st = tail._fields_real_store if f_ref[0] == "real_disk" else tail._fields_store
        return st.get_device(int(f_ref[1]), int(f_ref[1]) + 1, consume=True), None
    return collectives.restore_from_host(f_ref, consume=True), None


def _park_outside(tail: BandTail, iq: int, local, paired: bool, mesh, n_q: int) -> tuple:
    """Hermitian-pack (when eligible) and park one q's ``C_0..C_2 (3, N, N)`` on disk or host."""
    packed = tail._herm_pack_shape is not None
    arr = _apply_face_op(local, _pack_hermitian_face_program(mesh)) if packed else local
    if tail._park_to_disk:
        is_real = bool(paired and not jnp.iscomplexobj(arr))
        attr, dtype, tag, kind = (
            ("_outside_real_store", np.float64, "band_tail_outside_real", "real_disk")
            if is_real else
            ("_outside_store", np.complex128, "band_tail_outside", "cplx_disk")
        )
        st = _get_or_alloc_disk_store(
            tail, attr, (3 * n_q, *arr.shape[1:]), dtype, NamedSharding(mesh, _FACE), tag,
        )
        st.put_device(3 * int(iq), arr, delete=True)
        return kind, int(iq), packed
    return spill_tree_to_host(arr), packed


def _restore_outside(tail: BandTail, entry, mesh):
    """Restore and Hermitian-unpack one q's ``C_0..C_2 (3, N, N)`` back to device."""
    if isinstance(entry, tuple) and len(entry) == 3 and entry[0] in ("real_disk", "cplx_disk"):
        kind, iq_ref, packed = entry
        st = tail._outside_real_store if kind == "real_disk" else tail._outside_store
        c = st.get_device(3 * int(iq_ref), 3 * int(iq_ref) + 3, consume=True)
    elif isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], bool):
        spilled, packed = entry
        c = restore_tree_from_host(spilled, consume=True)
    else:
        c, packed = restore_tree_from_host(entry, consume=True), False
    return _apply_face_op(c, _unpack_hermitian_face_program(mesh)) if packed else c


def _park_held(tail: BandTail, group: _Group, herm_mats: list, h_sub, h_inv, n_window: int,
               mesh, n_q: int) -> None:
    """Hermitian-pack (when eligible) and park Stage-1->Stage-2 matrices on disk or host."""
    group.packed_herm = tail._herm_pack_shape is not None
    if group.packed_herm:
        pack_fn = _pack_hermitian_face_program(mesh)
        herm_mats = [_apply_face_op(a, pack_fn) for a in herm_mats]
    if tail._park_to_disk:
        h_dtype, suf, face = (np.float64 if group.real else np.complex128), ("_real" if group.real else ""), NamedSharding(mesh, _FACE)
        h_store = _get_or_alloc_disk_store(
            tail, f"_held{suf}_store", (len(herm_mats) * n_q, *herm_mats[0].shape[1:]),
            h_dtype, face, f"band_tail_held{suf}")
        for m_idx, arr in enumerate(herm_mats):
            h_store.put_device(m_idx * n_q + group.rows.start, arr, delete=True)
        if not tail._defer_frame:
            f_store = _get_or_alloc_disk_store(
                tail, f"_frame{suf}_store", (2 * n_q, *h_sub.shape[1:]), h_dtype, face, f"band_tail_frame{suf}")
            f_store.put_device(group.rows.start, h_sub, delete=True)
            f_store.put_device(n_q + group.rows.start, h_inv, delete=True)
        group.held = dict(_store_count=len(herm_mats), _n_window=n_window,
                          _real_store=bool(group.real), _has_frame=not tail._defer_frame)
    else:
        at = len(herm_mats) - n_window
        to_spill = dict(weak=herm_mats[0], change=herm_mats[1:at], window=herm_mats[at:])
        if not tail._defer_frame:
            to_spill["h_sub"], to_spill["h_inv"] = h_sub, h_inv
        group.held = spill_tree_to_host(to_spill)


def _restore_held(tail: BandTail, group: _Group, coulomb, n_q: int, mesh) -> dict:
    """Recompute deferred frame first (peak HBM hygiene), then restore ``group.held`` and unpack Hermitian faces."""
    q0, q1 = group.span
    unpack_fn = _unpack_hermitian_face_program(mesh) if group.packed_herm else None
    need_frame = (
        not bool(group.held.get("_has_frame", False))
        if "_store_count" in group.held
        else ("h_sub" not in group.held or "h_inv" not in group.held)
    )
    frame_h: dict = {}
    if need_frame:
        v_fit = _cast_field(coulomb.get_device(q0, q1, mesh_xy=mesh), mesh, real=group.real_frame, keep=coulomb.raw)
        whole_g = _group_whole(tail, group, int(v_fit.shape[1]), mesh, dtype=v_fit.dtype)
        fr = algebra.run_stage(algebra.frame_stage, mesh, [v_fit], whole=whole_g)
        safe_delete_owned(v_fit, coulomb.raw)
        h_sub_r, h_inv_r = fr["h_sub"], fr["h_inv"]
        if "h" in fr:
            safe_delete_owned(fr["h"], h_sub_r, h_inv_r)
        if group.real != group.real_frame:
            h_sub_r, h_inv_r = _cast_field(h_sub_r, mesh, real=group.real), _cast_field(h_inv_r, mesh, real=group.real)
        frame_h["h_sub"], frame_h["h_inv"] = h_sub_r, h_inv_r
    if "_store_count" in group.held:
        use_real = bool(group.held.get("_real_store", False))
        h_store = tail._held_real_store if use_real else tail._held_store
        mats = []
        for m_idx in range(int(group.held["_store_count"])):
            m_fit = _cast_field(h_store.get_device(m_idx * n_q + q0, m_idx * n_q + q1, consume=True),
                                mesh, real=group.real)
            mats.append(_apply_face_op(m_fit, unpack_fn) if unpack_fn is not None else m_fit)
        at = len(mats) - int(group.held["_n_window"])
        held = dict(weak=mats[0], change=mats[1:at], window=mats[at:])
        if group.held.get("_has_frame", False):
            f_store = tail._frame_real_store if use_real else tail._frame_store
            for f_idx, key in enumerate(("h_sub", "h_inv")):
                held[key] = _cast_field(f_store.get_device(f_idx * n_q + q0, f_idx * n_q + q1, consume=True),
                                        mesh, real=group.real)
    else:
        held = restore_tree_from_host(group.held, consume=True)
        if unpack_fn is not None:
            held["weak"] = _apply_face_op(held["weak"], unpack_fn)
            for k in ("change", "window"):
                if held.get(k):
                    held[k] = [_apply_face_op(a, unpack_fn) for a in held[k]]
    group.held = {}
    if frame_h:
        held.update(frame_h)
    return held


def _finish_first_stage_group(
    rows, group: _Group, tail: BandTail, coulomb, levels, meta, sym, lap, *,
    mesh, n_q: int, real: bool, whole: bool, h_sub, h_inv, v_op,
    closure_stage: list, stored_ops: list, load_set1_fn, left_out_all: list[int],
    odd_dev_list: list[jax.Array], odd_host: float, fourth: tuple = (), between: list | None = None,
) -> _Group:
    """Shared static_stage, optional deferred trial_stage, validation, V~ write, and parking.

    ``between``: the stored bands' response at the frequencies of ``tail.samples``; then the samples of W take
    the place of the static response, and ``V~`` is written only where a W model gives the single poles
    (:mod:`gw.band_tail_samples`).
    """
    line = tail.n_external > 0
    n_sets = len(levels.sets)
    defer_set1 = (not whole) and (n_sets == 2)
    first = levels.first_ry / tail.edge_ry
    g_s = float(tail._g_s) if tail._g_s is not None else (2.0 / max(1, int(meta.nspinor_wfnfile)))
    # The stage takes the matrices out of this list and frees each after its last use: nobody else may hold them.
    fourth_stage = fourth[::2] if defer_set1 else fourth
    if between is None:
        operands = [*closure_stage, *stored_ops, h_sub, v_op() if (whole and not defer_set1) else v_op, *fourth_stage]
        stage, more = algebra.static_stage, {}
    else:
        from .band_tail_samples import samples_stage
        with_v = tail._v_screen_store is not None
        operands = [*closure_stage, *stored_ops, h_sub,
                    *(([v_op() if (whole and not defer_set1) else v_op]) if with_v else []), *fourth_stage,
                    *((load() for load in between) if (whole and not defer_set1) else between)]
        between.clear()
        stage = samples_stage
        more = dict(nodes=tuple(float(u) / tail.edge_ry for u in tail.samples.nodes), with_v=with_v,
                    weights=tuple(tuple(float(x) for x in row) for row in tail.samples.weights))
    closure_stage.clear()
    stored_ops.clear()
    out = algebra.run_stage(
        stage, mesh, operands,
        whole=(False if defer_set1 else whole), n_sets=(1 if defer_set1 else n_sets),
        g_s=g_s, edge=tail.edge_ry, first=first, return_trials=False,
        **({"return_picks": True} if _accepts_kw(stage, "return_picks") else {}), **more)
    operands.clear()
    if fourth_stage:
        safe_delete(*fourth_stage)
    raw_picks = dict(out.pop("picks", {}) or {})
    if defer_set1:
        closure1_ops, stored1_ops = load_set1_fn()
        fourth1 = fourth[1::2] or None
        tr_kw = dict(fourth=fourth1) if fourth1 is not None else {}
        if _accepts_kw(algebra.trial_stage, "return_picks"):
            tr_kw["return_picks"] = True
        try:
            tr = algebra.trial_stage(
                algebra.face_ops(mesh), closure1_ops, stored1_ops, h_sub,
                edge=tail.edge_ry, first=first, return_trials=False, **tr_kw)
        finally:
            if fourth1 is not None:
                safe_delete(*fourth1)
        del closure1_ops, stored1_ops
        out["window"], out["check"] = tr["window"], tr["check"]
        raw_picks.update(tr.get("picks", {}) or {})
    # Batch finiteness, unitarily-invariant weakest screening scale, per-q odd scalars, picks, and trial stats.
    sound_dev = algebra.all_finite_dev(
        jax.tree.leaves((out["weak"], out["change"], out.get("window", ()))), mesh)
    weakest_dev = algebra.weakest_scale_program(mesh)(out["weak"]) if between is None else out.pop("tail")
    check_devs = algebra.trial_stats_program(mesh)(*out["check"]) if line else ()
    pick_keys = list(raw_picks)
    pick_devs = tuple(raw_picks[k] for k in pick_keys)
    sound_items = (sound_dev,) if isinstance(sound_dev, jax.Array) else ()
    fetched = list(jax.device_get((weakest_dev, *sound_items, *odd_dev_list, *check_devs, *pick_devs)))
    weakest, idx_f = np.asarray(fetched[0]), 1
    if between is not None:                                         # of 1 / (1 + K_t(0)), as the static stage has it
        weakest = 1.0 / (1.0 + np.maximum(weakest, 0.0))
    sound_ok = bool(np.all(fetched[idx_f])) if sound_items else bool(sound_dev)
    idx_f += len(sound_items)
    for odd_v in fetched[idx_f:idx_f + len(odd_dev_list)]:
        odd_host = max(odd_host, float(odd_v))
    idx_f += len(odd_dev_list)
    receipt = tail.receipt
    receipt["odd_part"] = odd_host
    if pick_keys:
        picks_host = dict(zip(pick_keys, fetched[idx_f + len(check_devs):]))
        _merge_sequence_picks(receipt, picks_host, rows)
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
        # out["check"] is [prod, window[0]] at TRIAL_NODES[1]; check[1] aliases window[0].
        lo, hi = _eval_trial_bounds(fetched[idx_f], fetched[idx_f + 1], first + float(COMMON_POLES[0]))
        old = receipt.get("trial_range", (lo, hi))
        receipt["trial_range"] = (min(lo, old[0]), max(hi, old[1]))
        safe_delete_owned(out["check"][0], *out["window"])
        out["check"] = []
    if tail._v_screen_store is not None:
        v_scr = _to_complex_sym(out["v_screen"], mesh, real=real, tail=tail, span=group.span, meta=meta, sym=sym)
        lap("static response" if between is None else "samples of W", v_scr, out["weak"], out["change"])
        tail._v_screen_store.put_device(rows.start, v_scr, delete=True)
    else:
        lap("samples of W", out["weak"], out["change"])
    if tail._defer_frame:
        safe_delete(h_sub)
        if h_inv is not None:
            safe_delete(h_inv)
        h_sub = h_inv = None
    _park_held(
        tail, group, [out["weak"], *out["change"], *out["window"]],
        h_sub, h_inv, len(out["window"]), mesh, n_q,
    )
    lap("to the host")
    return group


def _first_stage(rows, tail: BandTail, fields: Potentials, coulomb, stored, levels, meta, sym, lap,
                 *, whole: bool, left_out_all: list[int], tables_done=None, stored4=None, filled=None,
                 stored_x=None) -> _Group:
    """Frame, closure moments and static response of one group; ``V~`` goes to the store.

    ``tables_done()`` is called when the last group needs the orbital tables and zeta no more.
    ``filled`` (:class:`gw.band_tail_filled.FilledPairs`): the stored pairs of two filled bands leave the closure
    of W with one exact product.  ``stored_x``: the stored bands' response at the frequencies of ``tail.samples``,
    row ``a n_q + iq``; the samples of W are made of the same closure moments, so they hold that product as well.
    """
    from common.q_store import slice_q_span
    mesh, line = fields.mesh, tail.n_external > 0
    group, parts, five = _Group(rows, whole=bool(whole)), [], stored4 is not None
    v = coulomb.get_device(*group.span, mesh_xy=mesh)
    fixed = [fields.fixed(iq) and bool(r)
             for iq, r in zip(rows, algebra.real_matrices(v, mesh, _REAL_TOL))]
    real_init = real = all(fixed)
    v_fit = algebra.in_field(v, mesh, real=real)
    out = algebra.run_stage(algebra.frame_stage, mesh, [v_fit], whole=whole)
    # A small V_q that would have to come from the host or the disk again stays for the static stage.
    keep_v = not coulomb.is_resident and _array_device_bytes(v, mesh) <= 0.04 * float(device_budget_bytes())
    if not keep_v:
        safe_delete_owned(v_fit, v, coulomb.raw)
        safe_delete_owned(v, coulomb.raw)
        v = v_fit = None
    h_sub, h_inv = out["h_sub"], out["h_inv"]
    if "h" in out:
        safe_delete_owned(out["h"], h_sub, h_inv)
    if not algebra.all_finite([h_sub, h_inv], mesh):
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
    more = {} if tail.outside is None else dict(with_local=True)
    for i, iq in enumerate(rows):
        h_inv_1q = slice_q_span(h_inv, i, 1, mesh)
        f, waves, paired, odd = fields.make(iq, h_inv_1q, real=fixed[i], sync_odd=False)
        safe_delete_owned(h_inv_1q, h_inv)
        if i + 1 == len(rows) and tail._defer_frame:                # made anew for the second stage
            safe_delete(h_inv)
            h_inv = None
        if isinstance(odd, jax.Array):
            odd_dev_list.append(odd)
        else:
            odd_host = max(odd_host, float(odd))
        lap("fields", f)
        moments = fields.closure(f, waves, paired, **more)
        lap("closure moments", moments)
        if tail.outside is not None:
            moments, local = tail.outside.add(iq, f, waves, moments)
            group.outside.append(_park_outside(tail, iq, local, paired, mesh, fields.n_q))
            lap("outside of the space")
        if filled is not None:
            h_sub_1q = slice_q_span(h_sub, i, 1, mesh)
            moments = filled.subtract(iq, f, waves, moments, h_sub_1q)
            safe_delete_owned(h_sub_1q, h_sub)
            lap("filled pairs", moments)
        parts.append(moments)
        del moments
        real = real and paired
        if line:
            group.fields.append(_park_field(tail, iq, f, paired, mesh, fields.n_q))
        else:
            safe_delete(f)
    group.real, group.real_frame = real, real_init
    h_sub = _cast_field(h_sub, mesh, real=real)
    h_inv = None if h_inv is None else _cast_field(h_inv, mesh, real=real)
    closure_ops = algebra.by_moment(parts, mesh, real=real)
    safe_delete(*parts)
    del parts
    closure4 = tuple(closure_ops[4::5]) if five else ()             # M_4 is the last one of each set
    closure_ops = [x for i, x in enumerate(closure_ops) if i % 5 < 4] if five else closure_ops
    n_sets = len(levels.sets)
    defer_set1 = (not whole) and (n_sets == 2)
    if tables_done is not None:
        tables_done(closure_ops)
    # The matrices of the external states wait in host memory while those of W are inverted.
    closure1_ops = spill_tree_to_host(closure_ops[4:]) if defer_set1 else None

    def _load_stored(row_indices):
        return [
            _cast_field(stored.get_device(i, i + len(rows), consume=True), mesh, real=real)
            for i in row_indices
        ]

    row = list(range(rows.start, stored.n_q, fields.n_q))           # of each stored moment
    stored_ops = _load_stored(row[:4] if defer_set1 else row)
    fourth = (*closure4, *(_cast_field(stored4.get_device(
        i * fields.n_q + rows.start, i * fields.n_q + rows.stop, consume=True), mesh, real=real) for i in range(n_sets))
    ) if five else ()
    def _load_between(a):
        return _cast_field(stored_x.get_device(a * fields.n_q + rows.start, a * fields.n_q + rows.stop, consume=True),
                           mesh, real=real)

    # Read by the stage one at a time on faces: eight matrices per q that do not wait beside the closure.
    between = None if stored_x is None else [partial(_load_between, a) for a in range(len(tail.samples.nodes))]

    def v_op():
        nonlocal v, v_fit
        if keep_v:
            if real == real_init:
                out_v = v_fit
                safe_delete_owned(v, out_v, coulomb.raw)
            else:
                safe_delete_owned(v_fit, v, coulomb.raw)
                out_v = _cast_field(v, mesh, real=real, keep=coulomb.raw)
            v = v_fit = None
            return out_v
        return _cast_field(coulomb.get_device(*group.span, mesh_xy=mesh), mesh, real=real, keep=coulomb.raw)

    def _load_set1():
        nonlocal closure1_ops
        c1, closure1_ops = list(restore_tree_from_host(closure1_ops, consume=True)), None
        return c1, _load_stored(row[4:])

    closure_stage = closure_ops[:4] if defer_set1 else closure_ops
    del closure_ops
    try:
        return _finish_first_stage_group(
            rows, group, tail, coulomb, levels, meta, sym, lap,
            mesh=mesh, n_q=fields.n_q, real=real, whole=whole, h_sub=h_sub, h_inv=h_inv, v_op=v_op,
            closure_stage=closure_stage, stored_ops=stored_ops,
            load_set1_fn=_load_set1,
            left_out_all=left_out_all, odd_dev_list=odd_dev_list, odd_host=odd_host, fourth=fourth,
            between=between,
        )
    except BaseException:
        if closure1_ops is not None:
            release_spill_tree(closure1_ops)
        if fourth:
            safe_delete(*fourth)
        if between:
            safe_delete(*between)
        if keep_v:
            safe_delete_owned(v_fit, v, coulomb.raw)
            safe_delete_owned(v, coulomb.raw)
        raise


def _first_stage_prebuilt(
    rows, tail: BandTail, prebuilt: BandTailHandoff, fields: Potentials | None,
    coulomb, stored_set1, levels, meta, sym, lap, *,
    mesh, n_q: int, whole: bool, left_out_all: list[int], use_prebuilt_set1: bool,
    tables_done=None,
) -> _Group:
    """Stage-1 group reusing handed-off frame, fields, set-0 (and optional set-1) moments."""
    from common.q_store import is_q_store, slice_q_span
    line = tail.n_external > 0
    group = _Group(rows, whole=bool(whole))
    q0, q1 = group.span
    real_init = bool(np.all(prebuilt.fixed_q[q0:q1]))
    real = bool(real_init and np.all(prebuilt.real[q0:q1]))
    group.real = real
    group.real_frame = (
        bool(np.all(prebuilt.frame_real[q0:q1])) if prebuilt.frame_real is not None else real_init
    )
    h_sub = _cast_field(
        prebuilt.frame_h_sub.get_device(q0, q1, consume=True, copy_if_resident=True),
        mesh, real=real,
    )
    h_inv = None
    if not tail._defer_frame:
        if prebuilt.frame_h_inv is not None:
            h_inv = _cast_field(
                prebuilt.frame_h_inv.get_device(q0, q1, consume=True, copy_if_resident=True),
                mesh, real=real,
            )
        else:
            v_fit = _cast_field(coulomb.get_device(q0, q1, mesh_xy=mesh), mesh, real=group.real_frame, keep=coulomb.raw)
            fr = algebra.run_stage(algebra.frame_stage, mesh, [v_fit], whole=whole)
            safe_delete_owned(v_fit, coulomb.raw)
            h_inv = _cast_field(fr["h_inv"], mesh, real=real)
            safe_delete_owned(fr.get("h_sub"), h_inv)
            if "h" in fr:
                safe_delete_owned(fr["h"], h_inv)

    odd_host = max(float(tail.receipt.get("odd_part", 0.0)), float(prebuilt.odd_part))
    need_closure1 = bool(line and not use_prebuilt_set1)
    parts1: list[jax.Array] = []
    if line:
        fields_is_qs = is_q_store(prebuilt.fields)
        fields_owner = getattr(prebuilt.fields, "raw", None) if fields_is_qs else prebuilt.fields
        for iq in rows:
            paired = bool(prebuilt.real[iq])
            if need_closure1 or tail._zeta_path is None:
                if fields_is_qs:
                    f_iq = prebuilt.fields.get_device(iq, iq + 1, copy_if_resident=True)
                else:
                    f_iq = slice_q_span(prebuilt.fields, iq, 1, mesh)
                if paired and jnp.iscomplexobj(f_iq):
                    f_real = _real_rows_by_mu_program(mesh)(f_iq)
                    safe_delete_owned(f_iq, fields_owner)
                    f_iq = f_real
                if need_closure1:
                    waves, _ = fields.waves(iq)
                    parts1.append(fields.closure(f_iq, waves, paired))
                    lap("closure moments", parts1[-1])
                group.fields.append(_park_field(tail, iq, f_iq, paired, mesh, n_q))
            else:
                group.fields.append((int(iq), paired))

    def _load_4(store, row_offset: int):
        return [
            _cast_field(
                store.get_device((row_offset + k) * n_q + q0, (row_offset + k) * n_q + q1,
                                 consume=True, copy_if_resident=True),
                mesh, real=real,
            )
            for k in range(4)
        ]

    n_sets = len(levels.sets)
    defer_set1 = (not whole) and (n_sets == 2)
    closure0 = _load_4(prebuilt.closure, 0)
    stored0 = _load_4(prebuilt.stored, 0)
    closure1_eager = None
    if need_closure1:
        closure1_eager = algebra.by_moment(parts1, mesh, real=real)
        safe_delete(*parts1)
        del parts1
        if defer_set1:
            closure1_eager = spill_tree_to_host(closure1_eager)

    if n_sets == 2 and not defer_set1:
        closure1 = _load_4(prebuilt.closure, 4) if use_prebuilt_set1 else closure1_eager
        stored1 = _load_4(prebuilt.stored, 4) if use_prebuilt_set1 else _load_4(stored_set1, 0)
        closure_stage = [*closure0, *closure1]
        stored_ops = [*stored0, *stored1]
    else:
        closure_stage = closure0
        stored_ops = stored0

    if tables_done is not None:
        tables_done(closure_stage)

    def v_op():
        return _cast_field(coulomb.get_device(q0, q1, mesh_xy=mesh), mesh, real=real, keep=coulomb.raw)

    def _load_set1():
        nonlocal closure1_eager
        if use_prebuilt_set1:
            c1 = _load_4(prebuilt.closure, 4)
        else:
            c1, closure1_eager = list(restore_tree_from_host(closure1_eager, consume=True)), None
        s1 = _load_4(prebuilt.stored, 4) if use_prebuilt_set1 else _load_4(stored_set1, 0)
        return c1, s1

    try:
        return _finish_first_stage_group(
            rows, group, tail, coulomb, levels, meta, sym, lap,
            mesh=mesh, n_q=n_q, real=real, whole=whole, h_sub=h_sub, h_inv=h_inv, v_op=v_op,
            closure_stage=closure_stage, stored_ops=stored_ops,
            load_set1_fn=_load_set1, left_out_all=left_out_all, odd_dev_list=[], odd_host=odd_host,
        )
    except BaseException:
        if closure1_eager is not None:
            release_spill_tree(closure1_eager)
        raise


def _build_set1_crystal_from_handoff(
    base_crystal: Crystal, wfn, meta, config, levels, *,
    mesh_xy, sym, receipt: dict, kernel_tol: float,
) -> Crystal:
    """Build set-1 (``levels.window``) orbital tables, sphere kernels, and ``AtomStates``
    reusing ``base_crystal``'s ``v_scf`` (and ``projectors``/``g_grid`` when symmetry permits)
    without calling :func:`build_crystal` or recomputing density/DFT potential.
    """
    from common.collectives import gather_to_host, is_host_spill
    from . import band_tail_crystal as btc, band_tail_moments as btm
    from .band_tail_fields import S2ZetaGrid, build_orbital_sets_g, is_alias_free_wfn_grid
    from .band_tail_orbitals import ShardedProjectors, load_orbital_blocks, process_world

    grid = tuple(int(v) for v in base_crystal.grid)
    n_r, n_k, ns = int(np.prod(grid)), int(levels.energy.shape[0]), int(wfn.nspinor)
    p_sz, ranks = int(mesh_xy.size), process_world(mesh_xy)
    ham_base = base_crystal.hamiltonian
    cart = (
        np.asarray(base_crystal._cart_host, dtype=np.float64)
        if base_crystal._cart_host is not None
        else np.asarray(btc.here(ham_base.cart), dtype=np.float64)
    )
    g_cart_dev = (
        ham_base.g_cart if ham_base.g_cart is not None else btm.box_momenta_device(grid, cart)
    )
    v_scf_base = ham_base.v_scf
    proj_base = ham_base.projectors
    long_waves = float(base_crystal.long_waves)

    k_star, k_spec, k_star_reason = btc._resolve_band_tail_k_star(wfn, levels, grid, sym)
    receipt.update(
        k_star_used=bool(k_star is not None),
        nk_star=(int(k_star.wfn_rows.size) if k_star is not None else n_k),
        nk_full=n_k,
    )
    if k_star is None and k_star_reason:
        receipt["k_star_fallback_reason"] = k_star_reason
    need_spatial_sym = bool(k_star is not None and k_star.needs_spatial_sym)

    v_scf_use = v_scf_base
    proj_use = proj_base
    g_grid_use = base_crystal.g_grid
    g_tables_use = base_crystal.g_tables
    table = atoms_sh = k_sh = atom_states = wyckoff_basis_reps = blocks = None
    try:
        if need_spatial_sym:
            from symmetry_maps import symmetrize_scalar_fft_field
            v_scf_use = symmetrize_scalar_fft_field(v_scf_base, k_star.sym)

        has_nonlocal = proj_base is not None
        n_at_total = int(proj_base.n_atoms) if isinstance(proj_base, ShardedProjectors) else (
            int(proj_base.index.shape[0]) if has_nonlocal else 0
        )
        n_s_est = int(proj_base.index.shape[1]) if has_nonlocal else 0
        n_at_pad_est = (-(-n_at_total // ranks) * ranks) if has_nonlocal else 0
        per_orbital_bytes = 16.0 * (btc._FUNCTIONS_PER_ORBITAL * n_r + 2 * n_at_pad_est * n_s_est) * ns

        energy_use = levels.energy[k_star.rep_full_k] if k_star is not None else levels.energy
        blocks = load_orbital_blocks(
            wfn, energy_use, mesh=mesh_xy, grid=grid, per_orbital_bytes=per_orbital_bytes,
            k_spec=k_spec,
        )
        k_chunk = blocks.k_chunk_size(blocks.n_bands)

        share = own = index_host = pos_host = counts_all = None
        if has_nonlocal:
            from psp.pseudos import load_pseudopotentials_agreed
            from psp.species import extract_species
            from psp.vnl_ops import build_vnl_setup
            base_dir = getattr(config, "input_dir", None) or "."
            pseudos, _ = load_pseudopotentials_agreed(
                getattr(config, "_pseudo_dir", None) or base_dir, base_dir, mesh=mesh_xy)
            species_list = extract_species(pseudos)
            setup = build_vnl_setup(
                wfn, pseudos=pseudos, nspinor=ns, derivatives=False, build_compact=False,
                species_list=species_list, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)),
            )
            share = btc._Share.of(
                int(setup.atom_tau.shape[0]), mesh_xy,
                order=(None if need_spatial_sym else getattr(base_crystal, "atom_order", None)),
            )
            if need_spatial_sym or not isinstance(proj_base, ShardedProjectors):
                (proj_use, own, found, orbits, sym_spheres,
                 index_host, pos_host, counts_all) = btc._build_projectors(
                    wfn, pseudos, setup, share, v_scf_use - levels.top_ry, grid=grid, cart=cart,
                    g_cart_dev=g_cart_dev, mesh=mesh_xy, species_list=species_list, k_star=k_star,
                )
                if k_star is not None and orbits is not None:
                    k_star = dataclasses.replace(k_star, orbits=orbits, sym_spheres=sym_spheres)
                receipt.update(found)
            else:
                n_at = int(proj_base.n_atoms)
                index_host = np.asarray(gather_to_host(proj_base.index), dtype=np.int32)[:n_at]
                pos_cand = base_crystal.atom_positions_for_waves()
                pos_host = (
                    np.asarray(gather_to_host(proj_base.position), dtype=np.float64)[:n_at]
                    if pos_cand is None else np.asarray(pos_cand, dtype=np.float64)[:n_at]
                )
                counts_all = np.asarray(gather_to_host(proj_base.counts), dtype=np.int32)[:n_at]
                slot_arr = np.array([s if s < share.n_atoms else -1 for s in share.places], dtype=np.int32)
                valid, safe = slot_arr >= 0, np.maximum(slot_arr, 0)
                indices_own_arr = np.where(valid[:, None], index_host[safe], np.int32(0))
                pos_own_arr = np.where(valid[:, None, None], pos_host[safe], 0.0)
                counts_own_arr = np.where(valid, counts_all[safe], 0).astype(np.int32)
                rows_p = btc._ProjectorRows.of(setup, grid, cart, 4.0 * float(wfn.ecutwfc))
                cells = np.ravel_multi_index(tuple((rows_p.g % np.asarray(grid)).T), grid)
                t_dev = jnp.sum(g_cart_dev * g_cart_dev, axis=0).reshape(grid)
                b_own_dev, c_own_dev = btc.own_projector_powers(
                    rows_p, share.own, v_scf_use - levels.top_ry, cart=cart, cells=cells, t=t_dev,
                    indices=indices_own_arr, counts=counts_own_arr, mesh=mesh_xy)
                own = btm.OwnAtoms(tuple(share.own), indices_own_arr, pos_own_arr, b_own_dev, c_own_dev,
                                   btc._kinds(share, getattr(setup, "atom_z", None)))

        ham_use = btm.Hamiltonian(g_cart_dev, ham_base.cart, v_scf_use, proj_use)
        if need_spatial_sym or g_grid_use is None or g_tables_use is None:
            g_grid_use = S2ZetaGrid.from_cutoff(
                grid, cart, btc._resolve_ecut_zeta_ry(config, wfn), p_sz, long_waves=long_waves,
                sym=(k_star.sym if need_spatial_sym else None),
            )
            g_tables_use = g_grid_use.device_tables(mesh_xy)

        n_padded = None if share is None else len(share.places) * ranks
        window_use = (
            levels.window[k_star.rep_full_k] * k_star.star_counts[:, None]
            if k_star is not None else levels.window
        )
        nk_norm = k_star.nk_full if k_star is not None else n_k
        alias_free = is_alias_free_wfn_grid(
            blocks.index, grid, sym=(k_star.sym if need_spatial_sym else None))
        weights_use, orbital_tol = blocks.per_slot(np.stack([window_use])) / nk_norm, float(kernel_tol)
        table, _, u = blocks.tables(
            [window_use], ham_use, n_at_padded=n_padded, return_diag=False,
            nk_norm=nk_norm, g_grid=g_grid_use, g_tables=g_tables_use, alias_free=alias_free,
            k_chunk=k_chunk,
        )
        if need_spatial_sym:
            from symmetry_maps import symmetrize_band_tail_theta_g
            table_sym = symmetrize_band_tail_theta_g(
                table, k_star.sym, grid, g_tables_use.g_int, g_tables_use.partner_loc,
                valid=g_tables_use.valid, mesh=mesh_xy, n_2z_pad=g_grid_use.n_2z_pad,
            )
            if table_sym is not table:
                safe_delete(table)
            table = table_sym
        if share is None:
            blocks.release_device_cache()
        elif not btc.by_orbits(k_star):
            u = btc.orbitals_by_few(u, own, blocks, weights_use, unit=levels.edge_ry, tol=orbital_tol, mesh=mesh_xy)

        if share is not None:
            orbitals = (blocks.k_crys, blocks.k_of, blocks.per_slot(energy_use), u)
            atoms_sh, k_sh, atom_states, left_out, wyckoff_basis_reps = btc.shard_atoms_and_sphere_kernels(
                orbitals=orbitals, own=own, share=share, n_r=n_r, e_ref=levels.top_ry,
                weights=weights_use,
                unit=levels.edge_ry, tol=float(kernel_tol), orbital_tol=orbital_tol,
                band_of=blocks.band_of, index_host=index_host, pos_host=pos_host,
                counts_all=counts_all, grid=grid,
                mesh_xy=mesh_xy, k_star=k_star,
            )
            del u
            receipt.update(sphere_rank=int(atoms_sh.rank), orbital_weight_left_out=left_out)
            btc.check_orbitals(left_out, orbital_tol)

        sets1 = build_orbital_sets_g(
            table, k_sh, atoms_sh, g_grid_use, g_tables_use,
            mesh=mesh_xy, long_waves=long_waves, alias_free=alias_free,
            theta_is_g=True, kernels_sharded=(atoms_sh is not None),
        )
        safe_delete(table)
        table = None
        receipt.update(
            theta_g_channels=(btf.THETA_COMPRESSED_42 if alias_free else btf.THETA_COMPRESSED_65),
            theta_g_n_modes=int(g_grid_use.n_2z), theta_g_alias_free=bool(alias_free),
        )
        out_crystal = Crystal(
            grid=grid, levels=levels, blocks=blocks, hamiltonian=ham_use, atoms=atoms_sh,
            sets=sets1, atom_states=atom_states, long_waves=long_waves, k_star=k_star,
            g_grid=g_grid_use, g_tables=g_tables_use, _atom_positions_host=pos_host,
            _wyckoff_basis_reps=wyckoff_basis_reps, _cart_host=cart.copy(),
            atom_order=(None if share is None else share.order_array),
        )
    except BaseException:
        safe_delete(table, k_sh)
        if v_scf_use is not v_scf_base:
            safe_delete(v_scf_use)
        if proj_use is not proj_base:
            release_spill_tree(proj_use, is_leaf=is_host_spill)
        if g_tables_use is not base_crystal.g_tables:
            release_spill_tree(g_tables_use, is_leaf=is_host_spill)
        if atoms_sh is not None:
            release_spill_tree(atoms_sh, is_leaf=is_host_spill)
        if atom_states is not None:
            release_spill_tree((atom_states.g, atom_states.fold, atom_states.c), is_leaf=is_host_spill)
        if blocks is not None and hasattr(blocks, "release_device_cache"):
            blocks.release_device_cache()
        if callable(getattr(base_crystal, "release", None)):
            base_crystal.release()
        raise

    # Free ONLY parts of base_crystal that were NOT transferred onto out_crystal.
    if base_crystal.sets:
        safe_delete(*(a for s in base_crystal.sets for a in (s.theta, s.constant, s.kernel)))
    if base_crystal.atoms is not None and base_crystal.atoms is not out_crystal.atoms:
        release_spill_tree(base_crystal.atoms, is_leaf=is_host_spill)
    if base_crystal.atom_states is not None and base_crystal.atom_states is not out_crystal.atom_states:
        ast_b = base_crystal.atom_states
        release_spill_tree((ast_b.g, ast_b.fold, ast_b.c), is_leaf=is_host_spill)
    if v_scf_use is not v_scf_base:
        safe_delete(v_scf_base)
    if proj_use is not proj_base and proj_base is not None:
        release_spill_tree(proj_base, is_leaf=is_host_spill)
    if g_tables_use is not base_crystal.g_tables and base_crystal.g_tables is not None:
        release_spill_tree(base_crystal.g_tables, is_leaf=is_host_spill)
    if base_crystal.blocks is not None and hasattr(base_crystal.blocks, "release_device_cache"):
        base_crystal.blocks.release_device_cache()
    return out_crystal


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy,
                    defer_frame: bool = False,
                    prebuilt: BandTailHandoff | None = None, zeta_done=None) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``.

    When ``prebuilt`` (:class:`BandTailHandoff`, e.g. from :func:`gw.forces.run_forces`) is
    supplied, takes ownership of it and reuses its crystal, frame, fields, and set-0 (plus
    optional set-1) moments without repeating ``build_crystal``, ``frame_stage``, or zeta reads.

    ``zeta_done()`` releases the caller's zeta.  It is called after the last read, before the orbital tables and the
    atoms' functions move to host memory: both together would be its peak (24 and 19 GB per rank for 368 atoms on
    four ranks).
    """
    from psp.dft_scalars import spin_degeneracy_factor
    from symmetry_maps import QirrOperator, self_negative_q_mask
    from .v_source import VSource

    try:
        if zeta_source is None and prebuilt is None:
            raise ValueError(
                "GATE w_band_tail_zeta: got: no interpolation vectors in G space; want: the live zeta "
                "or zeta_q.h5; why: the moments are integrals over their potentials; fix: do not "
                "restart without the zeta file, or set write_zeta = true (INI: write_zeta_file = true).")
        plain = dict(band_tail_outside=False, band_tail_moments=4, band_tail_exact=False)
        more = [key for key, x in plain.items() if getattr(getattr(config, "sigma", None), key, x) != x]
        if prebuilt is not None and more:
            raise ValueError(
                f"GATE band_tail_outside_forces: got: {', '.join(more)} in a run with forces; want: forces or these "
                "keys; why: the forces do not contain what they add; fix: remove the keys, or drop the forces.")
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
        if prebuilt is not None and int(prebuilt.n_q) != n_q:
            raise ValueError(
                f"build_band_tail: prebuilt handoff has n_q={prebuilt.n_q}, expected {n_q}")
        line = internal_electrons_enabled(config)
        validate_band_tail(meta, sym, sigma_band_tail=line, op=op)
        five = int(getattr(getattr(config, "sigma", None), "band_tail_moments", 4)) == 5
        levels = read_levels(wfns, wfn, meta, n_external=int(wfns.slices.nb_sigma) if line else 0, five=five)
        samples = None
        if bool(getattr(getattr(config, "screening", None), "w_imaginary_samples", False)):
            from .band_tail_samples import rule_for_run
            samples = rule_for_run(wfns, wfn, meta, config, closures=line and prebuilt is None)
        avail_entry = _remaining_hbm(mesh_xy, wfns, op.values, prebuilt)
        # With samples of W a pole model is built only for the single poles below the window's ceiling;
        # without it nothing reads a weakened Coulomb matrix.
        v_store = (matrix_store(n_q, n, mesh_xy, waits=False, available_device_bytes=avail_entry)
                   if (samples is None or samples.ceiling is not None) else None)
        g_s = (
            spin_degeneracy_factor(wfn)
            if (wfn is not None and hasattr(wfn, "occupation_state_capacity"))
            else (2.0 / max(1, int(meta.nspinor_wfnfile)))
        )
        tail = BandTail(edge_ry=levels.edge_ry, wedge=dataclasses.replace(op, values=None),
                        n_external=int(wfns.slices.nb_sigma) if line else 0,
                        samples=samples,
                        _v_screen_store=v_store,
                        _sym_policy=_symmetry_policy(op, meta, sym),
                        _g_s=g_s)
        receipt = tail.receipt
        lap = Laps(receipt["seconds"])
        crystal = None
        stored = stored4 = stored_x = None
        fields = filled = None
        try:
            use_prebuilt_set1 = False
            if prebuilt is None:
                with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
                    crystal = build_crystal(
                        wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt, sym=sym, five=five)
                    _drop_local_functions(crystal)
                    if line and levels.window is not None:
                        tail.first = float(levels.first_ry) / float(levels.edge_ry)
                    tail.exact_product = bool(line and getattr(getattr(config, "sigma", None), "band_tail_exact", False))
                    lap("orbital tables")
            else:
                receipt.update(prebuilt.receipt)
                receipt.setdefault("orbital_remainder_ry", 0.0)
                use_prebuilt_set1 = bool(
                    line
                    and prebuilt.has_bt_window
                    and prebuilt.crystal is not None
                    and prebuilt.potentials is not None
                    and prebuilt.fields is not None
                    and prebuilt.stored is not None
                    and prebuilt.closure is not None
                    and int(prebuilt.bt_n_external) == int(tail.n_external)
                    and int(prebuilt.bt_n_internal) == int(levels.n_internal)
                    and prebuilt.bt_window is not None
                    and levels.window is not None
                    and prebuilt.bt_window.shape == levels.window.shape
                    and np.allclose(prebuilt.bt_window, levels.window, rtol=0.0, atol=1.0e-12)
                )
                if line:
                    if prebuilt.crystal is None or prebuilt.potentials is None or prebuilt.fields is None:
                        raise ValueError(
                            "build_band_tail(sigma_band_tail=True) requires prebuilt crystal, potentials, and fields")
                    base_crystal, prebuilt.crystal = prebuilt.crystal, None
                    if use_prebuilt_set1:
                        crystal = dataclasses.replace(base_crystal, levels=levels)
                    else:
                        with timing.section("band_tail.orbitals", announce=True, label="band tail: external set-1 tables"):
                            crystal = _build_set1_crystal_from_handoff(
                                base_crystal, wfn, meta, config, levels,
                                mesh_xy=mesh_xy, sym=sym, receipt=receipt, kernel_tol=prebuilt.kernel_tol,
                            )
                            lap("orbital tables")
                    fields, prebuilt.potentials = prebuilt.potentials, None
                    fields.crystal = crystal
                    fields._n_sets = len(crystal.sets)
                    pos_fn = getattr(crystal, "atom_positions_for_waves", None)
                    fields._position = pos_fn() if callable(pos_fn) else None

            ledger = getattr(meta, "tangential_capacity", None)
            prev_live = (
                None if ledger is None else
                (ledger._live_stages if hasattr(ledger, "_live_stages") else getattr(ledger, "live_stages", None))
            )
            if ledger is not None and prev_live is None:
                ledger.live_stages = ()
            try:
                if prebuilt is None:
                    avail_stored = _remaining_hbm(mesh_xy, wfns, op.values, crystal, v_store)
                    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands"):
                        stored = _stored_moments(
                            wfns, meta, config, levels, qids, mesh_xy, available_device_bytes=avail_stored,
                        )
                        if _five(crystal):
                            from .band_tail_fifth import stored_moment
                            stored4 = matrix_store(
                                len(levels.sets) * n_q, n, mesh_xy, waits=False,
                                available_device_bytes=0.5 * avail_stored)
                            stored4 = stored_moment(
                                wfns, meta, config, levels, qids, mesh_xy, store=stored4,
                                available_device_bytes=0.5 * avail_stored)
                        lap("stored bands")
                        if samples is not None:
                            from .band_tail_samples import stored_response
                            stored_x = matrix_store(
                                len(samples.nodes) * n_q, n, mesh_xy, waits=False,
                                available_device_bytes=0.5 * avail_stored)
                            stored_x = stored_response(
                                wfns, meta, config, qids, mesh_xy, samples.nodes, store=stored_x, receipt=receipt,
                                available_device_bytes=0.5 * avail_stored)
                            lap("stored bands at the frequencies")
                elif line and not use_prebuilt_set1:
                    avail_stored = _remaining_hbm(mesh_xy, wfns, op.values, crystal, v_store, prebuilt)
                    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands (set-1)"):
                        stored = _stored_moments(
                            wfns, meta, config, levels, qids, mesh_xy,
                            available_device_bytes=avail_stored, only_set1=True,
                        )
                        lap("stored bands")
            finally:
                if ledger is not None and prev_live is not None:
                    ledger.live_stages = prev_live

            with timing.section("band_tail.closure", announce=True, label="band tail: static response"):
                if prebuilt is None:
                    fields = Potentials(crystal, op, wfn, meta, config, zeta_source=zeta_source, mesh_xy=mesh_xy)
                coulomb = VSource.of(V_q, mesh_xy=mesh_xy).store
                zeta_path = _file_backed_zeta_path(zeta_source, mesh_xy) if line else None
                tail._defer_frame = bool(defer_frame)
                tail._herm_pack_shape = _hermitian_pack_shape(n, mesh_xy)
                ranks = max(1, int(mesh_xy.size))
                if prebuilt is not None:
                    all_real = bool(n_q > 0 and prebuilt.all_fixed_trim)
                    n_g_fields = int(fields.g.shape[-1]) if (fields is not None and hasattr(fields, "g")) else int(prebuilt.n_g)
                else:
                    all_real = bool(n_q > 0 and (
                        all(fields.fixed(iq) for iq in range(n_q)) if hasattr(fields, "fixed")
                        else np.all(self_negative_q_mask(op.full_rows, kgrid=meta.kgrid))
                    ))
                    n_g_fields = int(fields.g.shape[-1])
                route_dtype = np.float64 if all_real else np.complex128
                park_elem = 8.0 if all_real else 16.0
                herm_elems = (
                    float(tail._herm_pack_shape[0] * tail._herm_pack_shape[1])
                    if tail._herm_pack_shape is not None else float(n * n)
                )
                want_outside = bool(line and getattr(getattr(config, "sigma", None), "band_tail_outside", False))
                n_nodes = 4 if _five(crystal) else 3          # weak and change; one more in window
                n_herm = ((n_nodes if samples is None else len(samples.energies))
                          + (n_nodes + 1 if line else 0) + (3 if want_outside else 0))
                proposed_park_bytes = (
                    park_elem * float(n_q) * (
                        float((0 if tail._defer_frame else 2) * n * n) + float(n_herm) * herm_elems
                    ) / float(ranks)
                    + (16.0 * float(n_q * n * n) / float(ranks)
                       if (v_store is not None and v_store.tier == "host") else 0.0)
                    + (_crystal_park_estimate_bytes(crystal, mesh_xy) if line else 0.0)
                )
                with_fields = proposed_park_bytes + (
                    park_elem * float(n_q) * float(n * n_g_fields) / float(ranks) if line else 0.0)
                # Where the fields find room in host memory too, zeta need not be read a second time.
                if zeta_path is not None and not _should_park_to_disk(with_fields, mesh_xy):
                    zeta_path, tail._park_to_disk = None, False
                else:
                    tail._park_to_disk = _should_park_to_disk(
                        with_fields if zeta_path is None else proposed_park_bytes, mesh_xy)
                tail._zeta_path = zeta_path
                # Route uses static run budget + real/complex dtype for restart determinism.
                width = algebra.group_width(n_q, n, mesh_xy, dtype=route_dtype)
                from distrib_la import mesh_platform, record_routing_decision
                from lxkit import memory as _lx_mem
                elem_b = int(np.dtype(route_dtype).itemsize)
                ws_route = int(
                    ((float(algebra.MATRICES_PER_Q) * float(width) / float(ranks) + 2.0) if width > 1
                     else float(algebra.FACES_PER_Q) / float(ranks)) * n * n * elem_b
                )
                record_routing_decision(
                    stage="band_tail", op="band_tail",
                    shape=f"({n_q}, {n}, {n}) {np.dtype(route_dtype)}",
                    workspace_bytes=ws_route, room_bytes=int(0.8 * float(device_budget_bytes())),
                    route="local-batch" if width > 1 else "distributed-face",
                    reason=(f"width={width} static budget" if width > 1
                            else ("forced distributed" if _lx_mem.force_distributed_la() else "width=1 distributed")),
                    platform=mesh_platform(mesh_xy),
                )
                if want_outside:
                    from .band_tail_outside import OutsideTerm
                    tail.outside = OutsideTerm(
                        fields, crystal, tail.wedge.star_sizes(), volume=float(meta.cell_volume), spin=g_s)
                if prebuilt is None and bool(getattr(getattr(config, "sigma", None), "band_tail_exact", False)):
                    from . import band_tail_filled
                    if band_tail_filled.MOMENTS:
                        filled = band_tail_filled.FilledPairs(
                            fields, wfn, meta, levels, mesh_xy, n_moments=5 if _five(crystal) else 4)
                        lap("filled pairs", filled.psi, filled.at)
                left_out_all: list[int] = []
                tables: list[int] = []                              # host bytes of the orbital tables, once they are there

                def away(made=()):
                    """Before the last group's matrices are inverted: zeta goes, then the tables make room."""
                    jax.block_until_ready(made)                     # no transfer reads zeta any more
                    if filled is not None:
                        filled.release()
                    if fields is not None:
                        fields.close()
                    if zeta_done is not None:
                        zeta_done()
                    if line:
                        tables.append(int(crystal.to_host()))

                for q0 in range(0, n_q, width):
                    rows_g = range(q0, min(q0 + width, n_q))
                    n_grp = len(rows_g)
                    whole_g = (
                        width > 1
                        and n_grp > 1
                        and (n_grp >= width or algebra.group_width(n_grp, n, mesh_xy, dtype=route_dtype) > 1)
                    )
                    last_g = dict(tables_done=away if rows_g.stop == n_q else None)
                    if prebuilt is None:
                        tail.groups.append(_first_stage(
                            rows_g, tail, fields, coulomb, stored, levels,
                            meta, sym, lap, whole=whole_g, left_out_all=left_out_all,
                            **({} if stored4 is None else dict(stored4=stored4)),
                            **({} if filled is None else dict(filled=filled)),
                            **({} if stored_x is None else dict(stored_x=stored_x)), **last_g))
                    else:
                        tail.groups.append(_first_stage_prebuilt(
                            rows_g, tail, prebuilt, fields, coulomb, stored, levels,
                            meta, sym, lap, mesh=mesh_xy, n_q=n_q, whole=whole_g,
                            left_out_all=left_out_all, use_prebuilt_set1=use_prebuilt_set1, **last_g))
                if tail.outside is not None:
                    receipt["outside"] = tail.outside.finish()
                    lap("outside of the space", tail.outside.grids)
                if filled is not None:
                    filled.release()
                    receipt["filled_pairs"] = dict(
                        moments=tuple(filled.places), n_filled=int(filled.n_filled), grid=tuple(filled.grid),
                        seconds=float(filled.seconds))
                    log.info(
                        "  W closure: one exact product for the pairs of two filled bands in "
                        f"{', '.join(f'M_{k}' for k in filled.places)}; {filled.n_filled} filled bands, grid "
                        f"{'x'.join(str(n) for n in filled.grid)}, {filled.seconds:.1f} s")
                if stored4 is not None:
                    stored4.release()
                    stored4 = None
                if stored_x is not None:
                    stored_x.release()
                    stored_x = None
                if fields is not None:
                    fields.close()
                if stored is not None:
                    stored.release()
                    stored = None
                if prebuilt is not None:
                    prebuilt.release()
                if left_out_all:
                    log.warning(
                        "the bands left out of W are lost in the error of the subtraction at some q; "
                        "no tail is added there",
                        extra=message(
                            "w_band_tail_left_out",
                            found=("q rows", ", ".join(str(iq) for iq in left_out_all)),
                            needs="omitted bands that weigh more than the fit error of the stored ones, "
                                  "which are subtracted at the interpolation points",
                            fix="none if number_bands is close to the size of the basis; else points refined in "
                                "the Coulomb metric (interp-points --refine coulomb); more unrefined ones may not help"))
                for st in (v_store, *(getattr(tail, a) for a in _PARK_STORE_ATTRS)):
                    if st is not None and not st.is_resident:
                        st.flush(agree=True)
                tail.v_screen = None if v_store is None else op.with_values(v_store.raw)
                if line:
                    crystal_bytes = tables[0] if tables else int(crystal.to_host())
                    tail.crystal, tail.potentials = crystal, fields
                else:
                    rel_c = getattr(crystal, "release", None)
                    if callable(rel_c):
                        rel_c()
                    crystal_bytes, crystal = 0, None
                parked = (crystal_bytes + (0 if v_store is None else int(v_store.host_resident_bytes()))
                          + _groups_host_bytes(tail.groups))
                record_host_hold("band tail", parked)
                lap("to the host", tail.v_screen.values if (v_store is not None and v_store.is_resident) else (),
                    sync=True)
        except BaseException as exc:
            if filled is not None:
                filled.release()
            if fields is not None:
                fields.close(type(exc), exc, exc.__traceback__)
            if stored is not None:
                stored.release()
            if stored4 is not None:
                stored4.release()
            if stored_x is not None:
                stored_x.release()
            if crystal is not None and tail.crystal is None:
                rel_c = getattr(crystal, "release", None)
                if callable(rel_c):
                    rel_c()
            tail.release_all()
            raise
    finally:
        if prebuilt is not None:
            prebuilt.release()
    receipt.update(edge_ev=tail.edge_ry * RYD_TO_EV, n_stored=levels.n_stored, n_mu=n, n_q=n_q,
                   q_per_group=width, real_groups=sum(g.real for g in tail.groups),
                   v_screen_tier=None if v_store is None else v_store.tier)
    receipt["seconds"]["total before W"] = time.monotonic() - started
    log.info(
        f"  W above band {levels.n_stored}: edge {receipt['edge_ev']:.1f} eV; Coulomb matrix "
        f"weakened to >= {receipt['weakest']:.3f}; (H - e) psi beyond the cutoff "
        f"{receipt['orbital_remainder_ry']:.2f} Ry; {receipt['seconds']['total before W']:.1f} s")
    if samples is not None:
        from .band_tail_samples import condition
        ev = RYD_TO_EV
        log.info(
            f"  W from {len(samples.nodes)} samples on the imaginary axis: frequencies "
            + " ".join(f"{u * ev:.2f}" for u in samples.nodes) + " eV; energies "
            + " ".join(f"{g * ev:.2f}" for g in samples.energies)
            + f" eV (condition number {condition(samples):.1e}); window {samples.window * ev:.2f} eV, "
            f"{samples.n_energy} energies on each side; stored bands from {receipt['sample_times']} times "
            f"(error {receipt['sample_time_error']:.1e}); "
            + ("no single poles" if samples.ceiling is None else
               f"single poles of the W model below {samples.ceiling * ev:.2f} eV")
            + f"; lowest transition {samples.lowest * ev:.2f} eV")
    return tail


#: File with the two indicators of :func:`gw.band_tail_electrons.closure_indicators`, beside ``sigma_diag.dat``.
INDICATOR_FILE = "band_tail_indicators.dat"


def _indicator_path(config) -> str | None:
    """``band_tail_indicators.dat`` in the folder of ``sigma_diag_file``; ``None`` without that key."""
    name = getattr(getattr(config, "paths", None), "sigma_diag_file", None)
    return os.path.join(os.path.dirname(os.path.abspath(str(name))), INDICATOR_FILE) if name else None


def _report_indicators(tail: BandTail, found: dict, closed, sym, path: str | None) -> dict:
    """The indicators on the k points of ``sigma_diag.dat`` (eV), their file and the receipt of the two band edges.

    ``closed``: the band-diagonal term of the run before the exact product, closure plus outside term (Ry).
    ``closure`` in the result is the mean of the two estimates alone, so that they are ``closure -+ spread``.
    """
    from file_io.sigma_output import write_band_tail_indicators
    from symmetry_maps import reduce_full_bz_to_file_wedge
    levels, n = tail.crystal.levels, int(tail.n_external)
    wfn = getattr(tail.crystal.blocks, "wfn", None)
    file_sym = wfn.symmetry() if callable(getattr(wfn, "symmetry", None)) else sym

    def wedge(a):
        return np.asarray(reduce_full_bz_to_file_wedge(file_sym, np.asarray(a, dtype=np.float64)))
    zero = np.zeros_like(np.asarray(closed, dtype=np.float64))
    spread, outside = found.get("spread"), found.get("outside")
    closure = np.asarray(closed, dtype=np.float64) - (zero if outside is None else outside)
    energy_ev = RYD_TO_EV * wedge(levels.energy[:, :n])
    filled = wedge(levels.occupation[:, :n]) > 0.5
    out = dict(
        kpoints=wedge(np.asarray(sym.unfolded_kpts, dtype=np.float64)), energy_ev=energy_ev, filled=filled,
        closure_ev=RYD_TO_EV * wedge(closure),
        spread_ev=None if spread is None else RYD_TO_EV * wedge(spread),
        outside_ev=None if outside is None else RYD_TO_EV * wedge(outside))
    edges = {}
    for name, mask, pick in (("valence edge", filled, np.argmax), ("conduction edge", ~filled, np.argmin)):
        if not mask.any():
            continue
        at = np.unravel_index(pick(np.where(mask, energy_ev, -np.inf if pick is np.argmax else np.inf)), mask.shape)
        edges[name] = dict(
            k=int(at[0]), band=int(at[1]) + 1, closure_mev=round(1000.0 * float(out["closure_ev"][at]), 3),
            **({} if spread is None else dict(spread_mev=round(1000.0 * float(out["spread_ev"][at]), 3))),
            **({} if outside is None else dict(outside_mev=round(1000.0 * float(out["outside_ev"][at]), 3))))
    tail.receipt["indicators"] = edges
    if path is not None:
        collectives.rank0_transaction(
            path, stage="band_tail.indicators",
            write=lambda: write_band_tail_indicators(
                path, out["kpoints"], out["energy_ev"], out["closure_ev"], out["spread_ev"], out["outside_ev"]))
    return out


def _result_stores(residues: list, low: list, n_q: int, n: int, mesh_xy, *, line: bool, host_bytes: float,
                   device_bytes: float, n_poles: int = len(COMMON_POLES), n_low: int = 4,
                   exact_stores: list | None = None, n_exact: int = 0,
                   spread_stores: list | None = None, n_spread: int = 0) -> None:
    """Fill the lists with stores of the second stage's matrices, each placed beside those before it.

    ``host_bytes``: what waits in host memory already.  The residues and exact-product stores wait on
    host/disk (``waits=True``), while the matrices of the internal electrons are used at once and stay
    on the device where they are small.
    """
    qm_bytes = 16.0 * float(n_q) * float(n * n) / max(1, int(mesh_xy.size))
    specs = [
        (n_poles, True, residues),
        (n_low if line else 0, False, low),
    ]
    if spread_stores is not None and int(n_spread) > 0:
        specs.append((int(n_spread), False, spread_stores))
    if exact_stores is not None and int(n_exact) > 0:
        specs.append((int(n_exact), True, exact_stores))
    for count, waits, target in specs:
        for _ in range(count):
            st = matrix_store(n_q, n, mesh_xy, waits=waits, live_host_bytes=host_bytes, available_device_bytes=device_bytes)
            if not waits and st.tier == "device":
                device_bytes = max(0.0, device_bytes - qm_bytes)
            elif st.tier == "host":
                host_bytes += qm_bytes
            target.append(st)


@lru_cache(maxsize=8)
def _outside_matrices_program(mesh, real: bool):
    """Compact 3-matrix outside pull ``(o_0, o_1, o_2)`` ``(3, nu, mu)`` from ``c (3, nu, mu)`` and ``k (3,)``."""
    def local(c, k):
        x = jnp.stack([k[0] * c[0] + k[1] * c[1] + k[2] * c[2],
                       k[1] * c[0] + 2.0 * k[2] * c[1],
                       k[2] * c[0]])
        return jnp.real(x) if real else x + 0j
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P()), out_specs=_FACE, check_vma=False))


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy,
                     V_q=None) -> None:
    """Stage 2, after the W model: two Dyson inverses fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    from .v_source import VSource
    indicator_file = _indicator_path(config)
    # The stage of the samples does not form the two estimates apart (GATE w_imaginary_samples_indicators).
    indicators = (tail.samples is None
                  and bool(getattr(getattr(config, "sigma", None), "band_tail_indicators", False)))
    lap = Laps(tail.receipt["seconds"])
    n_q, n = int(tail.wedge.n_wedge), int(meta.mu_basis.n_packed)
    line = tail.crystal is not None
    joint = tail.samples is not None                # Sigma_c reads samples of W on the imaginary axis
    model = not joint or tail.samples.ceiling is not None          # a W model, if only for its lowest poles
    acc, weights = None, tail.wedge.star_sizes()
    # Output only (gw.band_tail_electrons.closure_indicators): the same traces with half the difference of the
    # two bounds in place of their mean, and with the part of the outside term alone.
    acc_spread = acc_outside = acc_out26 = None
    spread_low: list = []
    # W ~ 2 B_k g_k / (z^2 - g_k^2), and the matrices that wait for the stored bands' part.
    tail.residues, low = [], []
    exact = None
    close_zeta, prev_pot_read = None, None
    five = bool(line and _five(tail.crystal))
    fused_out = bool(line and indicators and tail.outside is not None)

    def _finish_zeta(exc=None) -> None:
        nonlocal close_zeta
        if close_zeta is not None:
            close_zeta(type(exc), exc, exc.__traceback__) if exc is not None else close_zeta()
            close_zeta = None
            if tail.potentials is not None:
                tail.potentials._read = prev_pot_read

    try:
        if tail._defer_frame and tail.groups and V_q is None:
            raise ValueError(
                "GATE band_tail_order: got: finish_band_tail called without V_q while "
                "defer_frame=True; want: live bare V_q; why: Stage 2 recomputes (h_sub, h_inv) "
                "from V_q instead of parking them; fix: pass V_q to finish_band_tail or call "
                "build_band_tail with defer_frame=False.")
        coulomb = VSource.of(V_q, mesh_xy=mesh_xy).store if (tail._defer_frame and V_q is not None) else None
        crystal_on_device = False

        def _ensure_pull_crystal() -> None:
            nonlocal acc, acc_spread, acc_out26, crystal_on_device
            if not line or crystal_on_device:
                return
            tail.crystal.to_device(mesh_xy)
            acc = tail.potentials.empty_pull(**({} if (tail.outside is None or fused_out) else dict(with_local=True)))
            if indicators and five:
                acc_spread = tail.potentials.empty_pull()
            if fused_out:
                acc_out26 = btf.empty_outside_pull_g(mesh_xy, tail.crystal.g_grid)
            crystal_on_device = True

        acc_rows = (
            btf.pull_rows(five, tail.outside is not None and not fused_out)
            + (btf.pull_rows(True, False) if (indicators and five) else 0)
            + (btf._OUTSIDE_LOCAL_ROWS if fused_out else 0)
        ) if line else 0
        acc_bytes = (
            float(BAND_TAIL_ACC_FIELDS * 8 * int(np.prod(tail.crystal.grid))) / max(1, int(mesh_xy.size))
            * float(acc_rows) / float(btf.ACC_G_ROWS)
            if line else 0.0
        )
        avail_finish = _remaining_hbm(mesh_xy, wfns, tail.crystal if line else None, extra_bytes=acc_bytes)
        cum_host = _live_tail_parked_host_bytes(tail, mesh_xy)
        wide_poles = getattr(_moment_tail, "WIDE_POLES", (1.116, 2.117, 4.442, 10.049))
        tail.poles = wide_poles if five else COMMON_POLES
        if joint:
            from .band_tail_samples import linear_stage
            tail.poles = tuple(float(g) / tail.edge_ry for g in tail.samples.energies)
            mixing = tuple(tuple(float(x) for x in row) for row in tail.samples.weights)
            over_edge = tuple(float(u) / tail.edge_ry for u in tail.samples.nodes)
        if line and tail.exact_product:
            from .band_tail_exact import ExactProduct
            exact = ExactProduct(tail, tail.crystal.blocks.wfn, meta, mesh_xy, n_q)

        if tail._sym_policy is None and not tail.wedge.is_whole_zone():
            tail._sym_policy = _symmetry_policy(tail.wedge, meta, sym)
        header = None if not model else validate_tangential_model(
            handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
            capacity=meta.tangential_capacity)
        rep = NamedSharding(mesh_xy, P())
        need_zeta_stream = bool(line and tail._zeta_path is not None)
        if need_zeta_stream:
            read_zeta, _, _, close_zeta = _zeta_reader(tail._zeta_path, meta, mesh_xy)
            prev_pot_read = getattr(tail.potentials, "_read", None)
            tail.potentials._read = read_zeta
        with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
            with (open_tangential_model(handle["path"], mesh_xy=mesh_xy) if model else contextlib.nullcontext()) as io:
                while tail.groups:
                    group = tail.groups.pop(0)
                    q0 = group.rows.start
                    held = _restore_held(tail, group, coulomb, n_q, mesh_xy)
                    b = poles2 = None
                    if model:
                        b, poles2, _ = read_tangential_matrix(io, group.span, meta=meta, header=header)
                        if group.real:
                            b_r, poles2 = algebra.real_columns(b, poles2, mesh_xy)
                            safe_delete_owned(b, b_r)
                            b = b_r
                    lap("read the W model", held, b)
                    h_inv_for_fields = held["h_inv"] if need_zeta_stream else None
                    # As in the first stage: the list alone holds them, each goes after its last use.
                    operands = ([held["h_sub"], *((held["h_inv"], b) if model else ()), held["weak"], *held["change"],
                                 *held.get("window", ())] if joint else
                                [held["h_sub"], held["h_inv"], held["weak"], *held["change"], b,
                                 *held.get("window", ())])
                    del held, b
                    dressed = ()
                    try:
                        if joint:
                            out = algebra.run_stage(
                                linear_stage, mesh_xy, operands, *((poles2,) if model else ()),
                                whole=_group_whole(tail, group, n, mesh_xy), edge=tail.edge_ry,
                                first=float(tail.first), poles=tail.poles,
                                **(dict(weights=mixing, nodes=over_edge, ceiling=float(tail.samples.ceiling))
                                   if model else {}),
                                **({} if exact is None else dict(reach=exact.reach)))
                            if model:                               # how many single poles the stored states read
                                tail.receipt["low_poles"] = tail.receipt.get("low_poles", 0) + int(round(float(
                                    np.asarray(out.pop("n_low")).sum())))
                        else:
                            out = algebra.run_stage(
                                algebra.pole_stage, mesh_xy, operands, poles2,
                                whole=_group_whole(tail, group, n, mesh_xy), edge=tail.edge_ry,
                                **(dict(first=float(tail.first)) if five else {}),
                                **(dict(spread=True) if five and indicators else {}),
                                **({"return_picks": True} if _accepts_kw(algebra.pole_stage, "return_picks") else {}),
                                **({} if exact is None else dict(reach=exact.reach)))
                        operands.clear()
                        pole_picks = out.pop("picks", None)
                        if pole_picks:
                            _merge_sequence_picks(tail.receipt, jax.device_get(pole_picks), group.rows)
                        _refuse_unsound(mesh_xy, out)
                        lap("common poles", out)
                        _res_out, _low_out = list(out.pop("residues")), list(out.pop("low"))
                        _more_out = [] if exact is None else list(out.pop("between"))
                        dressed = () if exact is None else tuple(out.pop("dressed"))
                        _spread_out = list(out.pop("spread_low", ()))
                        spread_parts = tuple(out.pop("spread_pull", ()))
                        if not tail.residues:                       # now: they would lie beside the peak of the algebra
                            _result_stores(
                                tail.residues, low, n_q, n, mesh_xy, line=line,
                                host_bytes=cum_host, device_bytes=avail_finish,
                                n_poles=len(tail.poles), n_low=len(_low_out),
                                exact_stores=(None if exact is None else exact.stores),
                                n_exact=len(_more_out),
                                spread_stores=(spread_low if _spread_out else None),
                                n_spread=len(_spread_out),
                            )
                        for store, x in zip(
                            (*tail.residues, *low, *spread_low, *(() if exact is None else exact.stores)),
                            (*_res_out, *_low_out, *_spread_out, *_more_out),
                        ):
                            c_x = _to_complex_sym(x, mesh_xy, real=group.real, tail=tail,
                                                  span=group.span, meta=meta, sym=sym)
                            if c_x is not x:
                                safe_delete(x)
                            store.put_device(q0, c_x, delete=True)
                        del _res_out, _low_out, _more_out, _spread_out
                        lap("to the host")
                        pull_parts = tuple(out.pop("pull"))
                        del out
                        if group.fields:
                            _ensure_pull_crystal()
                        for i, (iq, (f_ref, paired)) in enumerate(zip(group.rows, group.fields)):
                            s = _weighted_program(mesh_xy, paired, len(pull_parts))(
                                pull_parts,
                                collectives.device_put_process_local_cached(np.int32(i), rep),
                                collectives.device_put_process_local_cached(np.float64(weights[iq]), rep),
                            )
                            s_spread = s_out3 = None
                            if spread_parts and acc_spread is not None:
                                s_spread = _weighted_program(mesh_xy, paired, len(spread_parts))(
                                    spread_parts,
                                    collectives.device_put_process_local_cached(np.int32(i), rep),
                                    collectives.device_put_process_local_cached(np.float64(weights[iq]), rep),
                                )
                            if i + 1 == len(group.rows):
                                release_spill_tree(pull_parts)
                                release_spill_tree(spread_parts)
                            f_dev, waves_iq = _restore_field(tail, iq, i, f_ref, paired, h_inv_for_fields, mesh_xy)
                            if exact is not None:
                                if waves_iq is None:
                                    waves_iq = tail.potentials.waves(iq)[0]
                                dr_iq = _weighted_program(mesh_xy, paired, len(dressed))(
                                    dressed, collectives.device_put_process_local_cached(np.int32(i), rep),
                                    collectives.device_put_process_local_cached(np.float64(1.0), rep))
                                try:
                                    exact.add(f_dev, dr_iq, paired, partner=(waves_iq.partner if paired else None))
                                finally:
                                    safe_delete(dr_iq)
                                lap("exact product", None)
                            if tail.outside is not None:
                                c_out = _restore_outside(tail, group.outside.pop(0), mesh_xy)
                                try:
                                    if fused_out:
                                        k_dev = collectives.replicate_to_mesh(
                                            -float(weights[iq]) * tail.outside.coefficients, mesh_xy)
                                        try:
                                            s_out3 = _outside_matrices_program(mesh_xy, paired)(c_out, k_dev)
                                        finally:
                                            safe_delete(k_dev)
                                    else:
                                        s_joined = tail.outside.join(s, c_out, weights[iq])
                                        if s_joined is not s:
                                            safe_delete(s)
                                        s = s_joined
                                finally:
                                    safe_delete(c_out)
                            if s_spread is None and s_out3 is None:
                                acc = tail.potentials.pull(acc, iq, f_dev, s, paired, waves=waves_iq)
                            else:
                                accs_in, s_in = [acc], [s]
                                if s_spread is not None:
                                    accs_in.append(acc_spread)
                                    s_in.append(s_spread)
                                if s_out3 is not None:
                                    accs_in.append(acc_out26)
                                    s_in.append(s_out3)
                                res = tail.potentials.pull_sets(
                                    tuple(accs_in), iq, f_dev, tuple(s_in), paired, waves=waves_iq)
                                acc, k_r = res[0], 1
                                if s_spread is not None:
                                    acc_spread, k_r = res[k_r], k_r + 1
                                if s_out3 is not None:
                                    acc_out26 = res[k_r]
                            safe_delete(f_dev, s, s_spread, s_out3,
                                        *(jax.tree.leaves(waves_iq) if waves_iq is not None else ()))
                        group.fields = []
                        release_spill_tree((pull_parts, dressed, spread_parts))
                        dressed = ()
                        lap("electron closure", acc)
                    finally:
                        if dressed:
                            release_spill_tree(dressed)
                        safe_delete(h_inv_for_fields)
        _ensure_pull_crystal()
        if fused_out and acc is not None and acc_out26 is not None:
            tot_tab, out_tab = btf._merge_closure_and_outside_g_program(mesh_xy, five)(acc.table, acc_out26)
            safe_delete(acc.table, acc_out26)
            acc_out26 = None
            acc = dataclasses.replace(acc, table=tot_tab, local=True)
            acc_outside = btf.wrap_outside_pull_g(mesh_xy, tail.crystal, out_tab)
        _finish_zeta()
        for st in (*tail.residues, *low, *(() if exact is None else exact.stores), *spread_low):
            if not st.is_resident:
                st.flush(agree=True)
        if line:
            from lxkit import memory as _lx_mem
            from .band_tail_electrons import internal_electron_sigma
            outside_grids = getattr(tail.outside, "grids", None)
            exact_res = [] if exact is None else [exact.rows, exact.stores]
            el_room = (
                int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, low, outside_grids, *exact_res))
                if bool(_lx_mem.run()) else None
            )
            tail.electrons = internal_electron_sigma(
                tail, acc, low, wfns, meta, mesh_xy, sym=sym, lap=lap, room_bytes=el_room,
            )
            acc, low = None, []
            # Closure and outside term, before the exact product; read only where the indicators follow.
            closed = tail.electrons.value if (acc_spread is not None or acc_outside is not None) else None
            if exact is not None:
                exact_room = (
                    int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, outside_grids,
                                       exact.rows, exact.stores))
                    if bool(_lx_mem.run()) else None
                )
                try:
                    x = exact.finish(wfns, sym, room_bytes=exact_room)
                finally:
                    exact.release()
                    exact = None
                lap("exact product", None)
                tail.electrons = dataclasses.replace(
                    tail.electrons, value=tail.electrons.value + x["exchange"] + x["correlation"])
                near = tail.crystal.levels.window[:, : tail.n_external] > 0.0
                mev = 1000.0 * RYD_TO_EV
                tail.receipt["exact_product"] = {
                    **{name: [round(float(mev * f(x[name][near])), 3) for f in (np.min, np.mean, np.max)]
                       for name in ("exchange", "correlation")},
                    "mixed over fitted": round(float(np.mean((x["mixed_x"] / x["fitted_x"])[near])), 6),
                    "grid": x["grid"], "tile": x["tile"]}
            if joint:
                # Sigma_c of the stored internal states, linear in the samples: it joins the band-diagonal term.
                from .band_tail_samples import stored_electron_sigma
                from .ppm_windows import sigma_regularization_for_config
                with timing.section("band_tail.sigma", announce=True, label="band tail: Sigma_c of the stored bands"):
                    (value, slope), own = stored_electron_sigma(
                        tail, wfns, meta, mesh_xy, irr_idx=np.asarray(sym.irr_idx_k),
                        eta=float(sigma_regularization_for_config(config).resolved_ry),
                        room_bytes=(int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, outside_grids))
                                    if bool(_lx_mem.run()) else None))
                    el = tail.electrons
                    tail.electrons = dataclasses.replace(
                        el, value=el.value + value - slope * (own - el.energy), slope=el.slope + slope)
                    lap("Sigma_c")
                r = tail.receipt
                log.info(
                    "  Sigma_c from the samples of W: an error of one sample counts "
                    f"{r['sample_amplification'][0]:.1f} times for the nearest internal state "
                    f"({r['sample_distance_ev'][0]:+.2f} eV from the external energy; negative: it can be reached) "
                    f"and {r['sample_amplification'][1]:.1f} times for the farthest ({r['sample_distance_ev'][1]:+.2f} eV)"
                    + (f"; {r['low_poles']} single poles" if model else ""))
                if r["sample_outside"]["states"]:
                    lo, top, bottom, hi = r["sample_window_ev"]
                    log.warning(
                        "Sigma_c of states outside of the window of the samples of W is not accurate",
                        extra=message(
                            "w_imaginary_samples_outside",
                            found=("states", f"{r['sample_outside']['states']} of {r['sample_outside']['of']}, in bands "
                                   + ", ".join(str(b) for b in r["sample_outside"]["bands"])),
                            needs=f"DFT energies between {lo:.2f} and {top:.2f} eV or between {bottom:.2f} and {hi:.2f} eV; "
                                  "outside, Sigma_c is the value at the end of the range and Z is 1: eqp0.dat, eqp1.dat "
                                  "and sigma_diag.dat hold these states without a mark, off by about 0.1 eV within a "
                                  "few eV of the window and by more than 1 eV far from it",
                            fix="widen sigma_w_qp_window_ev, do not use these states, or set w_imaginary_samples = false"))
            if acc_spread is not None or acc_outside is not None:
                # After every result: nothing that a level is made of reads these.
                from .band_tail_electrons import closure_indicators
                a_spread, a_outside, l_spread = acc_spread, acc_outside, spread_low
                acc_spread, acc_outside, spread_low = None, None, []
                found = closure_indicators(
                    tail, a_spread, l_spread, a_outside, wfns, meta, mesh_xy, sym=sym, lap=lap, room_bytes=el_room)
                tail.indicators = _report_indicators(tail, found, closed, sym, indicator_file)
    except BaseException as exc:
        _finish_zeta(exc)
        if acc is not None:
            release_spill_tree(acc)
        if exact is not None:
            exact.release()
        for st in (*low, *spread_low):
            st.release()
        for extra in (acc_spread, acc_outside, acc_out26):
            if extra is not None:
                release_spill_tree(extra)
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
    """Residues for ``SharedPoleSource``: stacked device array or host/disk stores."""
    from .hl_ppm import _should_stage_shared_poles_on_host
    n_q, n, _ = stores[0].shape
    avail = float(device_budget_bytes()) if available_device_bytes is None else max(0.0, float(available_device_bytes))
    if _should_stage_shared_poles_on_host(
        n_poles=len(stores), n_q=int(n_q), mu_pad=int(n), mesh_xy=mesh_xy,
        room_bytes=avail, extra_matrices=0, room_fraction=0.20, allow_cpu_budget_check=True,
    ):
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
    if tail.samples is not None:
        if tail.electrons is None:
            raise ValueError(
                "GATE band_tail_order: got: add_band_tail_sigma called before the samples of W were read; "
                "want: finish_band_tail completed before Sigma_c; why: Sigma_c of the stored and of the omitted "
                "internal states is computed there; fix: run finish_band_tail before add_band_tail_sigma.")
        total = body.sigma_c_kij.with_head(tail.electrons.relative_to(efermi_ry))
        record_host_hold("band tail", 0.0)
        r = tail.receipt
        log.debug("band tail receipt", extra=record("band_tail.receipt", **r))
        emit_milestone(
            "Completed Sigma_c from samples of W",
            elapsed_s=r.get("seconds", {}).get("Sigma_c"),
            details=(("edge", f"{r.get('edge_ev', tail.edge_ry * RYD_TO_EV):.1f} eV"),
                     ("samples", f"{len(tail.samples.nodes)} imaginary frequencies")))
        return dataclasses.replace(body, sigma_c_kij=total)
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
        ("poles", f"{len(tail.poles)} common"),
    ]
    if "electron_term_mev" in r:
        lo_e, hi_e = r["electron_term_mev"]
        details.append(("sigma_band_tail", f"[{lo_e:+.0f}, {hi_e:+.0f}] meV"))
    if "exact_product" in r:
        details.append(("exact product", ", ".join(f"{a} {b}" for a, b in r["exact_product"].items())))
    if "outside" in r:
        o = r["outside"]
        details.append(("outside", (
            f"{o['rank']:.0f} of {o['charges']:.0f} fields, pairs from {o['low_ha']:.2f} (space ends at "
            f"{o['nominal_ha']:.2f}) to {o['high_ha']:.2f} Ha, width {o['width_ha']:.2f} Ha, next order "
            f"{100.0 * o['next_order']:.1f} %, c = " + " ".join(f"{x:.4e}" for x in o["coefficients"]))))
    edges = r.get("indicators", {})
    if edges:                                                       # one line per band edge; the file has all states
        keys = [k for k in ("closure_mev", "spread_mev", "outside_mev") if k in next(iter(edges.values()))]
        names = dict(closure_mev="closure", spread_mev="half distance", outside_mev="outside")
        details.append(("indicators", ", ".join(names[k] for k in keys) + " (meV)"))
        for name, e in edges.items():
            details.append((name, f"k {e['k']} band {e['band']}: " + ", ".join(
                f"{e[k]:+.1f}" if k == "closure_mev" else f"{e[k]:+.2f}" for k in keys)))
    emit_milestone(
        "Completed band-tail Sigma_c",
        elapsed_s=r.get("seconds", {}).get("Sigma_c"),
        details=tuple(details),
    )
    return dataclasses.replace(body, sigma_c_kij=total)
