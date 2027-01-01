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
import os
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import collectives, q_store, timing
from common.gpu_utils import device_budget_bytes, host_bytes_per_process, host_holds, record_host_hold
from common.gvec_fft_box import pad_mask
from common.hermitian_pack import hermitian_pack_shape as _hermitian_pack_shape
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
    BAND_TAIL_STAGE1_PARK_ATOMS_MIN_BYTES,
    BAND_TAIL_STORED_DEV_FRAC,
    BAND_TAIL_TURNED_CEIL,
    BAND_TAIL_TURNED_FRAC,
    BAND_TAIL_V_DEV_FRAC,
)
from .wave_rows import real_rows_sharded_program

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
#: Minimum per-GPU bytes of ``atoms.basis + sets.kernel`` before parking them during Stage-1 ``Potentials.make``/``moment_program``.
_STAGE1_PARK_ATOMS_MIN_BYTES = BAND_TAIL_STAGE1_PARK_ATOMS_MIN_BYTES


def _config_dir_hints(config=None) -> tuple:
    """Extract explicit path hints from ``config`` (``scratch_dir``/``tmp_dir``/``run_dir``) for ``collectives.resolve_scratch_dir``."""
    if config is None:
        return ()
    cands: list = []
    for obj in (config, getattr(config, "files", None), getattr(config, "io", None)):
        if obj is None:
            continue
        for attr in ("scratch_dir", "tmp_dir", "run_dir"):
            val = getattr(obj, attr, None)
            if isinstance(val, (str, os.PathLike)) and os.fspath(val):
                cands.append(val)
    return tuple(cands)


def _agree_disk(store) -> bool:
    """True when ``store`` is disk-backed and requires rank-agreed reads."""
    return bool(getattr(store, "tier", None) == "disk")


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
    """Per-local-device uncommitted (GPU-resident) bytes ``crystal.to_host()`` will park for Stage 2."""
    est_fn = getattr(crystal, "park_host_bytes", None)
    if not callable(est_fn):
        return 0.0
    if isinstance(crystal, Crystal):
        return float(est_fn(mesh_xy, uncommitted_only=True))
    return float(est_fn(mesh_xy))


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
    """Per-local-device host bytes currently parked on ``tail`` (stores, legacy groups, live v_screen)."""
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    v_park = (
        tail._v_screen_store
        if tail._v_screen_store is not None
        else (None if tail.v_screen is None else getattr(tail.v_screen, "values", tail.v_screen))
    )
    store_host = sum(
        int(st.host_resident_bytes())
        for st in (v_park, *tail._park_stores.values())
        if st is not None and hasattr(st, "host_resident_bytes")
    )
    v_extra = (
        0 if (v_park is None or hasattr(v_park, "host_resident_bytes"))
        else spill_tree_host_bytes(v_park, include_numpy=False)
    )
    total = store_host + v_extra + _groups_host_bytes(tail.groups)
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
    _stores: dict | None = field(default=None, repr=False)  # non-owning ref to tail._park_stores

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
    outside: object = None              # products outside of the space (gw.band_tail_outside.OutsideTerm)
    first: float = 1.0                  # lowest energy of the omitted electrons over the edge
    poles: tuple = COMMON_POLES         # energies of ``residues`` over the edge
    exact_product: bool = False         # one exact product for the stored bands (gw.band_tail_exact)
    n_external: int = 0
    receipt: dict = field(default_factory=lambda: dict(seconds={}))
    _v_screen_store: object = None      # owning QStore backing v_screen.values
    _park_stores: dict = field(default_factory=dict)   # (kind, is_real[, overflow]) -> QStoreBase / PackedHermitianQStore
    _park_cursors: dict = field(default_factory=dict)  # store_key -> next free slot index
    _park_caps: dict = field(default_factory=dict)     # (kind, is_real) -> compact q capacity
    scratch_dir: str | None = None                     # explicit scratch dir from config/hints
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
        for st in self._park_stores.values():
            if st is not None:
                st.release()
        self._park_stores.clear()
        self._park_cursors.clear()
        self._park_caps.clear()
        if self.outside is not None:
            rel_out = getattr(self.outside, "release", None)
            if callable(rel_out):
                rel_out()
            self.outside = None
        self._sym_policy = self._herm_pack_shape = self._zeta_path = None
        self._park_to_disk = self._defer_frame = False
        for g in self.groups:
            release_spill_tree((g.held, [f for f, _ in g.fields if collectives.is_host_spill(f)], g.outside))
            g.held, g.fields, g.outside, g._stores = {}, [], [], None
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
    dtype=np.complex128, scratch_dir: str | None = None,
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
        shape, dtype, face, live_host_bytes=float(live_host_bytes),
        scratch_dir=scratch_dir, tag="band_tail", as_q_store=True,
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

    def __init__(self, crystal: Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy, reader=None,
                 dyson_target_bytes: float | None = None):
        from common.fft_helpers import SphereBoxPlan
        from symmetry_maps import self_negative_q_mask
        from .compute_vcoul import compute_v_q_per_G
        from .gw_init_vcoul import _vcoul_bvec_and_cutoff
        from .v_q_g_flat import v_head_fn_in_V
        self.crystal, self.mesh, self.n_q = crystal, mesh_xy, int(op.values.shape[0])
        self._n_sets = len(crystal.sets)
        if dyson_target_bytes is None:
            dyson_target_bytes = getattr(meta, "dyson_target_bytes", None)
        if dyson_target_bytes is None:
            dyson_target_bytes = getattr(getattr(meta, "tangential_capacity", None), "dyson_target_bytes", None)
        self._tile_budget_bytes = btf._quantize_tile_budget_bytes(dyson_target_bytes)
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

        Streams zeta in bounded row parts directly into ``F`` (eliminating the full ``rows``
        buffer so peak HBM is ``1x fields_1q`` instead of ``2x``).  Where two fields may share
        a transform they are real functions: parts become real rows in place and accumulate into
        real ``F`` using ``real(h_inv)``.
        """
        waves, paired = self.waves(iq)
        paired, v = bool(paired and real), self.v[iq]
        rep = NamedSharding(self.mesh, P())
        if paired:
            partner = np.asarray(waves.partner.addressable_data(0))
            v = 0.5 * (v + v[partner])
        v_dev = collectives.replicate_to_mesh(v, self.mesh)
        h_own = algebra.in_field(h_inv, self.mesh, real=True) if paired else h_inv
        step = btf.field_part_program(self.mesh, paired)
        f_acc = None
        odd_init = collectives.device_put_process_local_cached(np.float64(0.0), rep) if paired else 0.0
        odd = odd_init
        done = 0

        def take(part, first: int) -> None:
            nonlocal f_acc, odd, done
            m_loc = int(part.shape[1]) // int(self.mesh.size)
            skip = max(0, done - int(first))
            try:
                if f_acc is None:
                    f_dtype = jnp.float64 if paired else jnp.result_type(h_own.dtype, part.dtype, v_dev.dtype)
                    f_acc = q_store.zeros_sharded(
                        (1, int(h_own.shape[1]), int(part.shape[2])),
                        f_dtype, NamedSharding(self.mesh, _BY_MU),
                    )
                first_d = collectives.device_put_process_local_cached(np.int32(first), rep)
                skip_d = collectives.device_put_process_local_cached(np.int32(skip), rep)
                if paired:
                    prev_odd = odd
                    f_acc, odd = step(f_acc, odd, part, h_own, v_dev, waves.partner, first_d, skip_d)
                    if isinstance(prev_odd, jax.Array) and prev_odd is not odd_init and prev_odd is not odd:
                        safe_delete(prev_odd)
                else:
                    f_acc = step(f_acc, part, h_own, v_dev, first_d, skip_d)
                done = max(done, int(first) + m_loc)
            finally:
                safe_delete(part)

        try:
            if getattr(self._read, "takes_parts", False):
                self._read(iq, take=take)
            else:
                take(self._read(iq), 0)
        except BaseException:
            safe_delete(f_acc, *jax.tree.leaves(waves))
            if isinstance(odd, jax.Array) and odd is not odd_init:
                safe_delete(odd)
            raise
        finally:
            safe_delete(v_dev)
            safe_delete_owned(h_own, h_inv)
        if sync_odd and isinstance(odd, jax.Array):
            odd_val = float(odd)
            if odd is not odd_init:
                safe_delete(odd)
            odd = odd_val
        return f_acc, waves, paired, (float(odd) if sync_odd else odd)

    def closure(self, f, waves, paired: bool, *, with_local: bool = False):
        """Closure moments of every orbital set, ``(set kappa, nu, mu)``, real where paired.

        ``with_local``: behind them those of a purely local Hamiltonian (:func:`btf.moment_program`).
        """
        c = self.crystal
        moments = btf.moment_program(
            self.mesh, self.plan, self.block(paired, with_local), paired, len(c.sets), with_local,
            tile_budget_bytes=getattr(self, "_tile_budget_bytes", None),
        )(f, waves, tuple(c.sets))
        if c.atoms is None:
            return moments
        restored_s1 = bool(getattr(c, "has_parked_stage1_atoms", False))
        if restored_s1:
            c.restore_stage1_atoms(self.mesh, consume=False)
        try:
            n_mu = int(f.shape[1])
            n_own = int(c.atoms.index.shape[0]) // int(self.mesh.size)
            rank = int(c.atoms.basis.shape[2])
            a_chunk = btf.on_atoms_chunk_size(n_mu, n_own, rank, paired)
            if a_chunk >= n_own:
                on_atoms = self.on_atoms(f, waves, paired)
                try:
                    return btf.atom_moments_program(self.mesh, len(c.sets))(
                        moments, on_atoms, tuple(s.kernel for s in c.sets),
                    )
                finally:
                    safe_delete(on_atoms)
            block = self._block_units(paired, 4.0)
            proj_fn = btf.atom_projection_chunk_program(self.mesh, self.plan, block, paired, a_chunk)
            mom_fn = btf.atom_moments_chunk_program(self.mesh, len(c.sets), a_chunk)
            kernels = tuple(s.kernel for s in c.sets)
            rep = NamedSharding(self.mesh, P())
            for done in range(0, n_own, a_chunk):
                a0 = min(done, n_own - a_chunk)
                skip = done - a0
                a0_d = collectives.device_put_process_local_cached(np.int32(a0), rep)
                skip_d = collectives.device_put_process_local_cached(np.int32(skip), rep)
                on_chunk = proj_fn(f, waves, c.atoms.index, c.atoms.basis, a0_d, skip_d)
                try:
                    moments = mom_fn(moments, on_chunk, kernels, a0_d)
                finally:
                    safe_delete(on_chunk)
            return moments
        finally:
            if restored_s1:
                c.drop_live_stage1_atoms()

    def on_atoms(self, f, waves, paired: bool):
        """The fields in the bases of this rank's atoms, :func:`gw.band_tail_fields.atom_projection_program`."""
        atoms, block = self.crystal.atoms, self._block_units(paired, 4.0)
        return btf.atom_projection_program(self.mesh, self.plan, block, paired)(f, waves, atoms.index, atoms.basis)

    def row_parts(self, f, paired: bool) -> list:
        """``[(start, rows)]``: the fields of every rank in parts whose products with four matrices fill a tile."""
        from runtime.tiles import static_cap_bytes, tile_units
        n = int(f.shape[1]) // int(self.mesh.size)
        n_rows = tile_units((8.0 if paired else 16.0) * 4 * int(f.shape[2]), n, balanced=True,
                            cap_bytes=static_cap_bytes(BAND_TAIL_TURNED_FRAC, ceil=BAND_TAIL_TURNED_CEIL))
        return [(collectives.replicate_to_mesh(np.int32(i), self.mesh), n_rows) for i in range(0, n, n_rows)]

    def empty_pull(self, *, with_local: bool = False):
        return btf.empty_pull_for_crystal(
            self.mesh, self.crystal, plan=self.plan, **(dict(local=True) if with_local else {}))

    def pull(self, acc, iq: int, f, s, paired: bool, *, waves=None):
        """Add ``sum_kappa Tr[S_kappa M_kappa]`` of one q; ``s`` ``(4 or 5, nu, mu)``, two more where ``acc.local``."""
        w = self.waves(iq)[0] if waves is None else waves
        owns_w = waves is None
        try:
            block = self.pull_block_size(paired, acc.local)
            tb = getattr(self, "_tile_budget_bytes", None)
            for start, n_rows in self.row_parts(f, paired):
                acc = btf.pull_program(
                    self.mesh, self.plan, block, paired, n_rows, tile_budget_bytes=tb,
                )(acc, f, s, w, start)
            if self.crystal.atoms is None:
                return acc
            of_atoms = s[1: (5 if acc.five else 4)]
            try:
                n_mu = int(f.shape[1])
                n_own = int(self.crystal.atoms.index.shape[0]) // int(self.mesh.size)
                rank = int(self.crystal.atoms.basis.shape[2])
                a_chunk = btf.on_atoms_chunk_size(n_mu, n_own, rank, paired)
                if a_chunk >= n_own:
                    on_atoms = self.on_atoms(f, w, paired)
                    try:
                        return dataclasses.replace(
                            acc, kernel=btf.atom_pulls_program(self.mesh)(acc.kernel, on_atoms, of_atoms),
                        )
                    finally:
                        safe_delete(on_atoms)
                p_block = self._block_units(paired, 4.0)
                proj_fn = btf.atom_projection_chunk_program(self.mesh, self.plan, p_block, paired, a_chunk)
                pull_fn = btf.atom_pulls_chunk_program(self.mesh, a_chunk)
                rep = NamedSharding(self.mesh, P())
                kernel = acc.kernel
                for done in range(0, n_own, a_chunk):
                    a0 = min(done, n_own - a_chunk)
                    skip = done - a0
                    a0_d = collectives.device_put_process_local_cached(np.int32(a0), rep)
                    skip_d = collectives.device_put_process_local_cached(np.int32(skip), rep)
                    on_chunk = proj_fn(f, w, self.crystal.atoms.index, self.crystal.atoms.basis, a0_d, skip_d)
                    try:
                        kernel = pull_fn(kernel, on_chunk, of_atoms, a0_d, skip_d)
                    finally:
                        safe_delete(on_chunk)
                return dataclasses.replace(acc, kernel=kernel)
            finally:
                safe_delete_owned(of_atoms, s)
        finally:
            if owns_w:
                safe_delete(*jax.tree.leaves(w))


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
                    only_set1: bool = False,
                    scratch_dir: str | None = None):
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
            scratch_dir=scratch_dir,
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
        crystal.atom_states = dataclasses.replace(states, local=None)


def _alloc_park_slot(
    tail: BandTail, kind: str, is_real: bool, n_slots: int, inner_shape: tuple[int, int],
    dtype, sharding, *, hermitian_pack: bool, default_cap_q: int, slots_per_q: int,
) -> tuple:
    """Allocate ``n_slots`` contiguous slots in a canonical host/disk :class:`QStore` (compact per real/complex q)."""
    base_key = (str(kind), bool(is_real))
    tier = "disk" if tail._park_to_disk else "host"
    suf = "_real" if is_real else ""
    tag = f"band_tail_{kind}{suf}"

    # Find an existing store for base_key (primary or overflow) that fits n_slots.
    cand_key = base_key
    overflow = 0
    while cand_key in tail._park_stores:
        st = tail._park_stores[cand_key]
        cur = int(tail._park_cursors.get(cand_key, 0))
        if cur + int(n_slots) <= int(st.n_q):
            tail._park_cursors[cand_key] = cur + int(n_slots)
            return cand_key, st, cur
        overflow += 1
        cand_key = (str(kind), bool(is_real), overflow)

    if overflow == 0:
        cap_q = int(tail._park_caps.get(base_key, 0))
        if cap_q <= 0:
            cap_q = max(1, int(default_cap_q))
        cap_slots = max(int(n_slots), cap_q * int(slots_per_q))
    else:
        cap_slots = max(int(n_slots), max(1, int(default_cap_q)) * int(slots_per_q))
    st = q_store.allocate_q_store(
        (cap_slots, int(inner_shape[0]), int(inner_shape[1])), dtype, sharding,
        tier=tier, scratch_dir=getattr(tail, "scratch_dir", None), tag=tag, preallocate=False,
        hermitian_pack=bool(hermitian_pack),
    )
    tail._park_stores[cand_key] = st
    tail._park_cursors[cand_key] = int(n_slots)
    return cand_key, st, 0


def _park_field(tail: BandTail, iq: int, f, paired: bool, mesh, n_q: int) -> tuple:
    """Park one q-point's field ``f`` (file-backed zeta ref, or canonical host/disk :class:`QStore`)."""
    if tail._zeta_path is not None:
        safe_delete(f)
        return int(iq), paired
    is_real_f = bool(paired and not jnp.iscomplexobj(f))
    dtype = np.float64 if is_real_f else np.complex128
    key, st, slot = _alloc_park_slot(
        tail, "fields", is_real_f, 1, (int(f.shape[1]), int(f.shape[2])), dtype,
        NamedSharding(mesh, _BY_MU), hermitian_pack=False, default_cap_q=n_q, slots_per_q=1,
    )
    st.put_device(slot, f, delete=True)
    return (key, int(slot)), paired


def _prefetch_field_entry(tail: BandTail, f_ref) -> None:
    if isinstance(f_ref, tuple) and len(f_ref) == 2 and f_ref[0] in tail._park_stores:
        key, slot = f_ref
        tail._park_stores[key].prefetch(int(slot))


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
    if isinstance(f_ref, tuple) and len(f_ref) == 2 and f_ref[0] in tail._park_stores:
        key, slot = f_ref
        st = tail._park_stores[key]
        return st.get_device(int(slot), int(slot) + 1, mesh_xy=mesh, consume=True, agree=_agree_disk(st)), None
    return collectives.restore_from_host(f_ref, consume=True), None


def _park_outside(tail: BandTail, iq: int, local, paired: bool, mesh, n_q: int) -> tuple:
    """Hermitian-pack (via :class:`PackedHermitianQStore`) and park one q's ``C_0..C_2 (3, N, N)``."""
    del iq
    is_real = bool(paired and not jnp.iscomplexobj(local))
    dtype = np.float64 if is_real else np.complex128
    n_c = int(local.shape[0])
    key, st, slot = _alloc_park_slot(
        tail, "outside", is_real, n_c, (int(local.shape[1]), int(local.shape[2])), dtype,
        NamedSharding(mesh, _FACE), hermitian_pack=True, default_cap_q=n_q, slots_per_q=n_c,
    )
    st.put_device(slot, local, delete=True)
    return key, int(slot), n_c


def _prefetch_outside_entry(tail: BandTail, entry) -> None:
    if isinstance(entry, tuple) and len(entry) == 3 and entry[0] in tail._park_stores:
        key, slot, n_c = entry
        tail._park_stores[key].prefetch(range(int(slot), int(slot) + int(n_c)))


def _restore_outside(tail: BandTail, entry, mesh):
    """Restore (and unpack via :class:`PackedHermitianQStore`) one q's ``C_0..C_2 (3, N, N)`` back to device."""
    if isinstance(entry, tuple) and len(entry) == 3 and entry[0] in tail._park_stores:
        key, slot, n_c = entry
        st = tail._park_stores[key]
        return st.get_device(int(slot), int(slot) + int(n_c), mesh_xy=mesh, consume=True, agree=_agree_disk(st))
    return restore_tree_from_host(entry, consume=True)


def _park_held(tail: BandTail, group: _Group, herm_mats: list, h_sub, h_inv, n_window: int,
               mesh, n_q: int) -> None:
    """Park Stage-1->Stage-2 matrices via canonical :class:`PackedHermitianQStore` (held) & :class:`QStore` (frame)."""
    n_grp, n_mats = len(group.rows), len(herm_mats)
    is_real = bool(group.real)
    h_dtype, face = (np.float64 if is_real else np.complex128), NamedSharding(mesh, _FACE)
    h_key, h_store, h_slot = _alloc_park_slot(
        tail, "held", is_real, n_mats * n_grp, (int(herm_mats[0].shape[1]), int(herm_mats[0].shape[2])),
        h_dtype, face, hermitian_pack=True, default_cap_q=n_q, slots_per_q=n_mats,
    )
    group.packed_herm = bool(getattr(h_store, "is_packed", False))
    for m_idx, arr in enumerate(herm_mats):
        h_store.put_device(h_slot + m_idx * n_grp, arr, delete=True)
    frame_ref = None
    if not tail._defer_frame:
        f_key, f_store, f_slot = _alloc_park_slot(
            tail, "frame", is_real, 2 * n_grp, (int(h_sub.shape[1]), int(h_sub.shape[2])),
            h_dtype, face, hermitian_pack=False, default_cap_q=n_q, slots_per_q=2,
        )
        f_store.put_device(f_slot, h_sub, delete=True)
        f_store.put_device(f_slot + n_grp, h_inv, delete=True)
        frame_ref = (f_key, int(f_slot))
    group.held = dict(
        store_key=h_key, slot=int(h_slot), n_grp=n_grp, n_mats=n_mats,
        n_window=int(n_window), frame_ref=frame_ref,
    )
    group._stores = tail._park_stores


def _prefetch_group_held(tail: BandTail, group: _Group) -> None:
    if "store_key" not in group.held:
        return
    h_key = group.held["store_key"]
    slot, n_grp = int(group.held["slot"]), int(group.held["n_grp"])
    if h_key in tail._park_stores:
        tail._park_stores[h_key].prefetch(range(slot, slot + n_grp))
    frame_ref = group.held.get("frame_ref")
    if frame_ref is not None and frame_ref[0] in tail._park_stores:
        f_key, f_slot = frame_ref
        tail._park_stores[f_key].prefetch(range(int(f_slot), int(f_slot) + n_grp))


def _restore_held(tail: BandTail, group: _Group, coulomb, n_q: int, mesh) -> dict:
    """Recompute deferred frame first (peak HBM hygiene), then restore ``group.held`` with lookahead prefetch."""
    del n_q
    q0, q1 = group.span
    need_frame = (
        group.held.get("frame_ref") is None
        if "store_key" in group.held
        else ("h_sub" not in group.held or "h_inv" not in group.held)
    )
    frame_h: dict = {}
    if need_frame:
        v_fit = _cast_field(
            coulomb.get_device(q0, q1, mesh_xy=mesh, agree=_agree_disk(coulomb)),
            mesh, real=group.real_frame, keep=coulomb.raw,
        )
        whole_g = _group_whole(tail, group, int(v_fit.shape[1]), mesh, dtype=v_fit.dtype)
        fr = algebra.run_stage(algebra.frame_stage, mesh, [v_fit], whole=whole_g)
        safe_delete_owned(v_fit, coulomb.raw)
        h_sub_r, h_inv_r = fr["h_sub"], fr["h_inv"]
        if "h" in fr:
            safe_delete_owned(fr["h"], h_sub_r, h_inv_r)
        if group.real != group.real_frame:
            h_sub_r, h_inv_r = _cast_field(h_sub_r, mesh, real=group.real), _cast_field(h_inv_r, mesh, real=group.real)
        frame_h["h_sub"], frame_h["h_inv"] = h_sub_r, h_inv_r
    if "store_key" in group.held:
        h_store = tail._park_stores[group.held["store_key"]]
        slot, n_grp, n_mats = int(group.held["slot"]), int(group.held["n_grp"]), int(group.held["n_mats"])
        agree_h = _agree_disk(h_store)
        mats = []
        for m_idx in range(n_mats):
            if m_idx + 1 < n_mats:
                h_store.prefetch(range(slot + (m_idx + 1) * n_grp, slot + (m_idx + 2) * n_grp))
            raw_m = h_store.get_device(
                slot + m_idx * n_grp, slot + (m_idx + 1) * n_grp,
                mesh_xy=mesh, consume=True, agree=agree_h,
            )
            mats.append(_cast_field(raw_m, mesh, real=group.real))
        at = len(mats) - int(group.held["n_window"])
        held = dict(weak=mats[0], change=mats[1:at], window=mats[at:])
        frame_ref = group.held.get("frame_ref")
        if frame_ref is not None:
            f_key, f_slot = frame_ref
            f_store = tail._park_stores[f_key]
            agree_f = _agree_disk(f_store)
            f_store.prefetch(range(int(f_slot) + n_grp, int(f_slot) + 2 * n_grp))
            held["h_sub"] = _cast_field(
                f_store.get_device(int(f_slot), int(f_slot) + n_grp, mesh_xy=mesh, consume=True, agree=agree_f),
                mesh, real=group.real,
            )
            held["h_inv"] = _cast_field(
                f_store.get_device(
                    int(f_slot) + n_grp, int(f_slot) + 2 * n_grp, mesh_xy=mesh, consume=True, agree=agree_f,
                ),
                mesh, real=group.real,
            )
    else:
        held = restore_tree_from_host(group.held, consume=True)
    group.held = {}
    if frame_h:
        held.update(frame_h)
    return held


def _finish_first_stage_group(
    rows, group: _Group, tail: BandTail, coulomb, levels, meta, sym, lap, *,
    mesh, n_q: int, real: bool, whole: bool, h_sub, h_inv, v_op,
    closure_stage: list, stored_ops: list, load_set1_fn, left_out_all: list[int],
    odd_dev_list: list[jax.Array], odd_host: float, fourth: tuple = (),
) -> _Group:
    """Shared static_stage, optional deferred trial_stage, validation, V~ write, and parking."""
    line = tail.n_external > 0
    n_sets = len(levels.sets)
    defer_set1 = (not whole) and (n_sets == 2)
    first = levels.first_ry / tail.edge_ry
    g_s = float(tail._g_s) if tail._g_s is not None else (2.0 / max(1, int(meta.nspinor_wfnfile)))
    # The stage takes the matrices out of this list and frees each after its last use: nobody else may hold them.
    fourth_stage = fourth[::2] if defer_set1 else fourth
    operands = [*closure_stage, *stored_ops, h_sub, v_op() if (whole and not defer_set1) else v_op, *fourth_stage]
    closure_stage.clear()
    stored_ops.clear()
    out = algebra.run_stage(
        algebra.static_stage, mesh, operands,
        whole=(False if defer_set1 else whole), n_sets=(1 if defer_set1 else n_sets),
        g_s=g_s, edge=tail.edge_ry, first=first, return_trials=False)
    operands.clear()
    if fourth_stage:
        safe_delete(*fourth_stage)
    if defer_set1:
        closure1_ops, stored1_ops = load_set1_fn()
        fourth1 = fourth[1::2] or None
        tr_kw = dict(fourth=fourth1) if fourth1 is not None else {}
        try:
            tr = algebra.trial_stage(
                algebra.face_ops(mesh), closure1_ops, stored1_ops, h_sub,
                edge=tail.edge_ry, first=first, return_trials=False, **tr_kw)
        finally:
            if fourth1 is not None:
                safe_delete(*fourth1)
        del closure1_ops, stored1_ops
        out["window"], out["check"] = tr["window"], tr["check"]
    # Batch finiteness, unitarily-invariant weakest screening scale, per-q odd scalars, and trial stats.
    sound_dev = algebra.all_finite_dev(jax.tree.leaves((out["weak"], out["change"])), mesh)
    weakest_dev = algebra.weakest_scale_program(mesh)(out["weak"])
    check_devs = algebra.trial_stats_program(mesh)(*out["check"]) if line else ()
    sound_items = (sound_dev,) if isinstance(sound_dev, jax.Array) else ()
    fetched = list(jax.device_get((weakest_dev, *sound_items, *odd_dev_list, *check_devs)))
    weakest, idx_f = np.asarray(fetched[0]), 1
    sound_ok = bool(np.all(fetched[idx_f])) if sound_items else bool(sound_dev)
    idx_f += len(sound_items)
    for odd_v in fetched[idx_f:idx_f + len(odd_dev_list)]:
        odd_host = max(odd_host, float(odd_v))
    idx_f += len(odd_dev_list)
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
        # out["check"] is [prod, window[0]] at TRIAL_NODES[1]; check[1] aliases window[0].
        lo, hi = _eval_trial_bounds(fetched[idx_f], fetched[idx_f + 1], first + float(COMMON_POLES[0]))
        old = receipt.get("trial_range", (lo, hi))
        receipt["trial_range"] = (min(lo, old[0]), max(hi, old[1]))
        safe_delete_owned(out["check"][0], *out["window"])
        out["check"] = []
    v_scr = _to_complex_sym(out["v_screen"], mesh, real=real, tail=tail, span=group.span, meta=meta, sym=sym)
    lap("static response", v_scr, out["weak"], out["change"])
    tail._v_screen_store.put_device(rows.start, v_scr, delete=True)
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
                 *, whole: bool, left_out_all: list[int], tables_done=None, stored4=None) -> _Group:
    """Frame, closure moments and static response of one group; ``V~`` goes to the store.

    ``tables_done()`` is called when the last group needs the orbital tables and zeta no more.
    """
    from common.q_store import slice_q_span
    mesh, line = fields.mesh, tail.n_external > 0
    group, parts, five = _Group(rows, whole=bool(whole)), [], stored4 is not None
    v = coulomb.get_device(*group.span, mesh_xy=mesh, agree=_agree_disk(coulomb))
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
        agree_s = _agree_disk(stored)
        return [
            _cast_field(stored.get_device(i, i + len(rows), consume=True, agree=agree_s), mesh, real=real)
            for i in row_indices
        ]

    row = list(range(rows.start, stored.n_q, fields.n_q))           # of each stored moment
    stored_ops = _load_stored(row[:4] if defer_set1 else row)
    agree_s4 = _agree_disk(stored4) if five else False
    fourth = (*closure4, *(_cast_field(stored4.get_device(
        i * fields.n_q + rows.start, i * fields.n_q + rows.stop, consume=True, agree=agree_s4,
    ), mesh, real=real) for i in range(n_sets))) if five else ()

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
        return _cast_field(
            coulomb.get_device(*group.span, mesh_xy=mesh, agree=_agree_disk(coulomb)),
            mesh, real=real, keep=coulomb.raw,
        )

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
        )
    except BaseException:
        if closure1_ops is not None:
            release_spill_tree(closure1_ops)
        if fourth:
            safe_delete(*fourth)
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
        prebuilt.frame_h_sub.get_device(
            q0, q1, consume=True, copy_if_resident=True, agree=_agree_disk(prebuilt.frame_h_sub),
        ),
        mesh, real=real,
    )
    h_inv = None
    if not tail._defer_frame:
        if prebuilt.frame_h_inv is not None:
            h_inv = _cast_field(
                prebuilt.frame_h_inv.get_device(
                    q0, q1, consume=True, copy_if_resident=True, agree=_agree_disk(prebuilt.frame_h_inv),
                ),
                mesh, real=real,
            )
        else:
            v_fit = _cast_field(
                coulomb.get_device(q0, q1, mesh_xy=mesh, agree=_agree_disk(coulomb)),
                mesh, real=group.real_frame, keep=coulomb.raw,
            )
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
        fields_agree = _agree_disk(prebuilt.fields) if fields_is_qs else False
        fields_owner = getattr(prebuilt.fields, "raw", None) if fields_is_qs else prebuilt.fields
        for iq in rows:
            paired = bool(prebuilt.real[iq])
            if need_closure1 or tail._zeta_path is None:
                if fields_is_qs:
                    f_iq = prebuilt.fields.get_device(iq, iq + 1, copy_if_resident=True, agree=fields_agree)
                else:
                    f_iq = slice_q_span(prebuilt.fields, iq, 1, mesh)
                if paired and jnp.iscomplexobj(f_iq):
                    f_real = real_rows_sharded_program(mesh, _BY_MU)(f_iq)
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
        agree_st = _agree_disk(store)
        return [
            _cast_field(
                store.get_device((row_offset + k) * n_q + q0, (row_offset + k) * n_q + q1,
                                 consume=True, copy_if_resident=True, agree=agree_st),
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
        return _cast_field(
            coulomb.get_device(q0, q1, mesh_xy=mesh, agree=_agree_disk(coulomb)),
            mesh, real=real, keep=coulomb.raw,
        )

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
    via :func:`band_tail_crystal.rebuild_own_atoms_from_crystal` and
    :func:`band_tail_crystal.build_orbital_set_from_crystal`.
    """
    from common.collectives import is_host_spill
    from . import band_tail_crystal as btc, band_tail_moments as btm
    from .band_tail_fields import S2ZetaGrid, is_alias_free_wfn_grid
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
    owns_g_cart = ham_base.g_cart is None
    g_cart_dev = (
        ham_base.g_cart if not owns_g_cart else btm.box_momenta_device(grid, cart)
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
    atoms_sh = atom_states = wyckoff_basis_reps = blocks = None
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

        share = own = index_host = pos_host = counts_all = None
        if has_nonlocal:
            rebuilt = btc.rebuild_own_atoms_from_crystal(
                base_crystal, wfn, config, mesh_xy=mesh_xy, e_ref=levels.top_ry,
                need_spatial_sym=need_spatial_sym, k_star=k_star,
                v_scf=v_scf_use, g_cart_dev=g_cart_dev, receipt=receipt,
            )
            proj_use, own, share = rebuilt.projectors, rebuilt.own, rebuilt.share
            index_host, pos_host, counts_all = rebuilt.index_host, rebuilt.pos_host, rebuilt.counts_all
            k_star = rebuilt.k_star

        ham_use = btm.Hamiltonian(g_cart_dev, ham_base.cart, v_scf_use, proj_use)
        if need_spatial_sym or g_grid_use is None or g_tables_use is None:
            g_grid_use = S2ZetaGrid.from_cutoff(
                grid, cart, btc._resolve_ecut_zeta_ry(config, wfn), p_sz, long_waves=long_waves,
                sym=(k_star.sym if need_spatial_sym else None),
            )
            g_tables_use = g_grid_use.device_tables(mesh_xy)

        window_use = (
            levels.window[k_star.rep_full_k] * k_star.star_counts[:, None]
            if k_star is not None else levels.window
        )
        nk_norm = k_star.nk_full if k_star is not None else n_k
        alias_free = is_alias_free_wfn_grid(
            blocks.index, grid, sym=(k_star.sym if need_spatial_sym else None))
        sets1, atoms_sh, atom_states, wyckoff_basis_reps = btc.build_orbital_set_from_crystal(
            blocks=blocks, weights_set=window_use, energy_use=energy_use, ham=ham_use,
            g_grid=g_grid_use, g_tables=g_tables_use, grid=grid, long_waves=long_waves,
            e_ref=levels.top_ry, edge_ry=levels.edge_ry, kernel_tol=float(kernel_tol),
            mesh_xy=mesh_xy, nk_norm=nk_norm, alias_free=alias_free,
            own=own, share=share, index_host=index_host, pos_host=pos_host,
            counts_all=counts_all, k_star=k_star, receipt=receipt,
        )
        out_crystal = Crystal(
            grid=grid, levels=levels, blocks=blocks, hamiltonian=ham_use, atoms=atoms_sh,
            sets=sets1, atom_states=atom_states, long_waves=long_waves, k_star=k_star,
            g_grid=g_grid_use, g_tables=g_tables_use, _atom_positions_host=pos_host,
            _wyckoff_basis_reps=wyckoff_basis_reps, _cart_host=cart.copy(),
            atom_order=(None if share is None else share.order_array),
        )
    except BaseException:
        if owns_g_cart:
            safe_delete_owned(g_cart_dev, ham_base.g_cart)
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


def _early_park_crystal_stage1(crystal, mesh_xy, *, line: bool, scratch_dir: str | None) -> None:
    """Levers L3-bt & L4-bt: shed Stage-2-only crystal leaves immediately and phase-park large basis+kernels."""
    if not isinstance(crystal, Crystal):
        return
    if not line:
        crystal.drop_stage2_only()
    else:
        crystal.park_stage2_only(mesh_xy, scratch_dir=scratch_dir, live_host_bytes=0.0)
    if crystal.atoms is not None:
        s1_atom_b = _array_device_bytes(getattr(crystal.atoms, "basis", None), mesh_xy) + sum(
            _array_device_bytes(getattr(s, "kernel", None), mesh_xy) for s in (crystal.sets or ())
        )
        if s1_atom_b >= float(_STAGE1_PARK_ATOMS_MIN_BYTES):
            # Stage-2 leaves are already committed in host RAM (reflected in MemAvailable): pass live_host_bytes=0.0.
            crystal.park_stage1_atoms(mesh_xy, scratch_dir=scratch_dir, live_host_bytes=0.0)


def _crystal_to_host(crystal, mesh_xy, tail: BandTail) -> int:
    """Park ``crystal`` between Stage 1 and Stage 2, preserving 0-arg mock ``to_host()`` compatibility."""
    if isinstance(crystal, Crystal):
        crystal.release_stage1_kernels()
        # Already-parked tail stores are committed in host RAM (reflected in MemAvailable): pass live_host_bytes=0.0.
        return int(crystal.to_host(
            mesh=mesh_xy, scratch_dir=tail.scratch_dir,
            live_host_bytes=0.0,
            force_disk=(True if tail._park_to_disk else None),
        ))
    return int(crystal.to_host())


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy,
                    defer_frame: bool = False,
                    prebuilt: BandTailHandoff | None = None, zeta_done=None,
                    dyson_target_bytes: float | None = None) -> BandTail:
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
        avail_entry = _remaining_hbm(mesh_xy, wfns, op.values, prebuilt)
        scratch_dir = collectives.resolve_scratch_dir(*_config_dir_hints(config), V_q, zeta_source, prebuilt)
        v_store = matrix_store(
            n_q, n, mesh_xy, waits=False, available_device_bytes=avail_entry, scratch_dir=scratch_dir,
        )
        g_s = (
            spin_degeneracy_factor(wfn)
            if (wfn is not None and hasattr(wfn, "occupation_state_capacity"))
            else (2.0 / max(1, int(meta.nspinor_wfnfile)))
        )
        tail = BandTail(edge_ry=levels.edge_ry, wedge=dataclasses.replace(op, values=None),
                        n_external=int(wfns.slices.nb_sigma) if line else 0,
                        _v_screen_store=v_store,
                        scratch_dir=scratch_dir,
                        _sym_policy=_symmetry_policy(op, meta, sym),
                        _g_s=g_s)
        receipt = tail.receipt
        lap = Laps(receipt["seconds"])
        crystal = None
        stored = stored4 = None
        fields = None
        try:
            use_prebuilt_set1 = False
            if prebuilt is None:
                with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
                    crystal = build_crystal(
                        wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt, sym=sym, five=five)
                    _drop_local_functions(crystal)
                    _early_park_crystal_stage1(crystal, mesh_xy, line=line, scratch_dir=scratch_dir)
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
                            _drop_local_functions(crystal)
                            _early_park_crystal_stage1(crystal, mesh_xy, line=line, scratch_dir=scratch_dir)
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
                            wfns, meta, config, levels, qids, mesh_xy,
                            available_device_bytes=avail_stored, scratch_dir=scratch_dir,
                        )
                        if _five(crystal):
                            from .band_tail_fifth import stored_moment
                            stored4 = matrix_store(
                                len(levels.sets) * n_q, n, mesh_xy, waits=False,
                                available_device_bytes=0.5 * avail_stored, scratch_dir=scratch_dir)
                            stored4 = stored_moment(
                                wfns, meta, config, levels, qids, mesh_xy, store=stored4)
                        lap("stored bands")
                elif line and not use_prebuilt_set1:
                    avail_stored = _remaining_hbm(mesh_xy, wfns, op.values, crystal, v_store, prebuilt)
                    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands (set-1)"):
                        stored = _stored_moments(
                            wfns, meta, config, levels, qids, mesh_xy,
                            available_device_bytes=avail_stored, only_set1=True, scratch_dir=scratch_dir,
                        )
                        lap("stored bands")
            finally:
                if ledger is not None and prev_live is not None:
                    ledger.live_stages = prev_live

            with timing.section("band_tail.closure", announce=True, label="band tail: static response"):
                if prebuilt is None:
                    fields = Potentials(
                        crystal, op, wfn, meta, config, zeta_source=zeta_source, mesh_xy=mesh_xy,
                        dyson_target_bytes=dyson_target_bytes,
                    )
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
                n_herm = n_nodes + (n_nodes + 1 if line else 0) + (3 if want_outside else 0)
                proposed_park_bytes = (
                    park_elem * float(n_q) * (
                        float((0 if tail._defer_frame else 2) * n * n) + float(n_herm) * herm_elems
                    ) / float(ranks)
                    + (16.0 * float(n_q * n * n) / float(ranks) if v_store.tier == "host" else 0.0)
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
                if prebuilt is not None:
                    fixed_q_mask = np.asarray(prebuilt.fixed_q, dtype=bool)
                    paired_q_mask = np.asarray(prebuilt.real, dtype=bool) & fixed_q_mask
                else:
                    if hasattr(fields, "_fixed_mask"):
                        fixed_q_mask = np.asarray(fields._fixed_mask, dtype=bool)
                    elif hasattr(fields, "fixed"):
                        fixed_q_mask = np.array([bool(fields.fixed(iq)) for iq in range(n_q)], dtype=bool)
                    else:
                        fixed_q_mask = np.asarray(self_negative_q_mask(op.full_rows, kgrid=meta.kgrid), dtype=bool)
                    paired_q_mask = fixed_q_mask
                group_ranges = [range(q0, min(q0 + width, n_q)) for q0 in range(0, n_q, width)]
                n_grp_real = sum(len(r) for r in group_ranges if all(fixed_q_mask[iq] for iq in r))
                n_grp_cplx = n_q - n_grp_real
                n_q_real = int(np.sum(paired_q_mask))
                n_q_cplx = n_q - n_q_real
                tail._park_caps = {
                    ("held", True): n_grp_real,
                    ("held", False): n_grp_cplx,
                    ("frame", True): n_grp_real,
                    ("frame", False): n_grp_cplx,
                    ("fields", True): n_q_real,
                    ("fields", False): n_q_cplx,
                    ("outside", True): n_q_real,
                    ("outside", False): n_q_cplx,
                }
                left_out_all: list[int] = []
                tables: list[int] = []                              # host bytes of the orbital tables, once they are there

                def away(made=()):
                    """Before the last group's matrices are inverted: zeta goes, then the tables make room."""
                    jax.block_until_ready(made)                     # no transfer reads zeta any more
                    if fields is not None:
                        fields.close()
                    if zeta_done is not None:
                        zeta_done()
                    if line:
                        tables.append(_crystal_to_host(crystal, mesh_xy, tail))

                for rows_g in group_ranges:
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
                            **({} if stored4 is None else dict(stored4=stored4)), **last_g))
                    else:
                        tail.groups.append(_first_stage_prebuilt(
                            rows_g, tail, prebuilt, fields, coulomb, stored, levels,
                            meta, sym, lap, mesh=mesh_xy, n_q=n_q, whole=whole_g,
                            left_out_all=left_out_all, use_prebuilt_set1=use_prebuilt_set1, **last_g))
                if tail.outside is not None:
                    receipt["outside"] = tail.outside.finish()
                    lap("outside of the space", tail.outside.grids)
                if stored4 is not None:
                    stored4.release()
                    stored4 = None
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
                for st in (v_store, *tail._park_stores.values()):
                    if st is not None and not st.is_resident:
                        st.flush(agree=True)
                tail.v_screen = op.with_values(v_store.raw)
                if line:
                    crystal_bytes = tables[0] if tables else _crystal_to_host(crystal, mesh_xy, tail)
                    tail.crystal, tail.potentials = crystal, fields
                else:
                    rel_c = getattr(crystal, "release", None)
                    if callable(rel_c):
                        rel_c()
                    crystal_bytes, crystal = 0, None
                park_store_host = sum(int(st.host_resident_bytes()) for st in tail._park_stores.values())
                parked = (
                    crystal_bytes + int(v_store.host_resident_bytes())
                    + park_store_host + _groups_host_bytes(tail.groups)
                )
                record_host_hold("band tail", parked)
                lap("to the host", tail.v_screen.values if v_store.is_resident else (), sync=True)
        except BaseException as exc:
            if fields is not None:
                fields.close(type(exc), exc, exc.__traceback__)
            if stored is not None:
                stored.release()
            if stored4 is not None:
                stored4.release()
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
                   v_screen_tier=v_store.tier)
    receipt["seconds"]["total before W"] = time.monotonic() - started
    log.info(
        f"  W above band {levels.n_stored}: edge {receipt['edge_ev']:.1f} eV; Coulomb matrix "
        f"weakened to >= {receipt['weakest']:.3f}; (H - e) psi beyond the cutoff "
        f"{receipt['orbital_remainder_ry']:.2f} Ry; {receipt['seconds']['total before W']:.1f} s")
    return tail


def _result_stores(residues: list, low: list, n_q: int, n: int, mesh_xy, *, line: bool, host_bytes: float,
                   device_bytes: float, n_poles: int = len(COMMON_POLES), n_low: int = 4,
                   exact_stores: list | None = None, n_exact: int = 0,
                   scratch_dir: str | None = None) -> None:
    """Fill the lists with stores of the second stage's matrices, each placed beside those before it.

    ``host_bytes``: what waits in host memory already.  Residues, ``low``, and exact-product stores
    all park off-GPU (``waits=True``, Lever L4-bt) so Stage-2 pull never shares HBM with them.
    """
    qm_bytes = 16.0 * float(n_q) * float(n * n) / max(1, int(mesh_xy.size))
    specs = [
        (n_poles, True, residues),
        (n_low if line else 0, True, low),
    ]
    if exact_stores is not None and int(n_exact) > 0:
        specs.append((int(n_exact), True, exact_stores))
    for count, waits, target in specs:
        for _ in range(count):
            st = matrix_store(
                n_q, n, mesh_xy, waits=waits, live_host_bytes=host_bytes,
                available_device_bytes=device_bytes, scratch_dir=scratch_dir,
            )
            if not waits and st.tier == "device":
                device_bytes = max(0.0, device_bytes - qm_bytes)
            elif st.tier == "host":
                host_bytes += qm_bytes
            target.append(st)


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy,
                     V_q=None) -> None:
    """Stage 2, after the W model: two Dyson inverses fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    from .v_source import VSource
    if tail.scratch_dir is None:
        tail.scratch_dir = collectives.resolve_scratch_dir(*_config_dir_hints(config), V_q)
    lap = Laps(tail.receipt["seconds"])
    n_q, n = int(tail.wedge.n_wedge), int(meta.mu_basis.n_packed)
    line = tail.crystal is not None
    acc, weights = None, tail.wedge.star_sizes()
    # W ~ 2 B_k g_k / (z^2 - g_k^2), and the matrices that wait for the stored bands' part.
    tail.residues, low = [], []
    exact = None
    close_zeta, prev_pot_read = None, None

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
        crystal_pull_ready = False

        def _ensure_pull_crystal() -> None:
            """Stage 2 Phase 2a: restore ONLY ``atoms`` (incl. ``basis``) and ``g_tables`` for pull."""
            nonlocal acc, crystal_pull_ready
            if not line or crystal_pull_ready:
                return
            if isinstance(tail.crystal, Crystal):
                tail.crystal.to_device_for_pull(mesh_xy)
            else:
                tail.crystal.to_device(mesh_xy)
            acc = tail.potentials.empty_pull(**({} if tail.outside is None else dict(with_local=True)))
            crystal_pull_ready = True

        acc_bytes = (
            float(BAND_TAIL_ACC_FIELDS * 8 * int(np.prod(tail.crystal.grid))) / max(1, int(mesh_xy.size))
            * btf.pull_rows(_five(tail.crystal), tail.outside is not None) / btf.ACC_G_ROWS
            if line else 0.0
        )
        avail_finish = _remaining_hbm(mesh_xy, wfns, tail.crystal if line else None, extra_bytes=acc_bytes)
        cum_host = _live_tail_parked_host_bytes(tail, mesh_xy)
        five = bool(line and _five(tail.crystal))
        wide_poles = getattr(_moment_tail, "WIDE_POLES", (1.116, 2.117, 4.442, 10.049))
        tail.poles = wide_poles if five else COMMON_POLES
        if line and tail.exact_product:
            from .band_tail_exact import ExactProduct
            exact = ExactProduct(
                tail, tail.crystal.blocks.wfn, meta, mesh_xy, n_q, scratch_dir=tail.scratch_dir,
            )

        if tail._sym_policy is None and not tail.wedge.is_whole_zone():
            tail._sym_policy = _symmetry_policy(tail.wedge, meta, sym)
        header = validate_tangential_model(
            handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
            capacity=meta.tangential_capacity)
        rep = NamedSharding(mesh_xy, P())
        need_zeta_stream = bool(line and tail._zeta_path is not None)
        if need_zeta_stream:
            read_zeta, _, _, close_zeta = _zeta_reader(tail._zeta_path, meta, mesh_xy)
            prev_pot_read = getattr(tail.potentials, "_read", None)
            tail.potentials._read = read_zeta
        with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
            with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
                if tail.groups:
                    _prefetch_group_held(tail, tail.groups[0])
                while tail.groups:
                    group = tail.groups.pop(0)
                    q0 = group.rows.start
                    held = _restore_held(tail, group, coulomb, n_q, mesh_xy)
                    if tail.groups:
                        _prefetch_group_held(tail, tail.groups[0])
                    b, poles2, _ = read_tangential_matrix(io, group.span, meta=meta, header=header)
                    if group.real:
                        b_r, poles2 = algebra.real_columns(b, poles2, mesh_xy)
                        safe_delete_owned(b, b_r)
                        b = b_r
                    lap("read the W model", held, b)
                    h_inv_for_fields = held["h_inv"] if need_zeta_stream else None
                    # As in the first stage: the list alone holds them, each goes after its last use.
                    operands = [held["h_sub"], held["h_inv"], held["weak"], *held["change"], b,
                                *held.get("window", ())]
                    del held, b
                    dressed = ()
                    try:
                        out = algebra.run_stage(
                            algebra.pole_stage, mesh_xy, operands, poles2,
                            whole=_group_whole(tail, group, n, mesh_xy), edge=tail.edge_ry,
                            **(dict(first=float(tail.first)) if five else {}),
                            **({} if exact is None else dict(reach=exact.reach)))
                        operands.clear()
                        _refuse_unsound(mesh_xy, out)
                        lap("common poles", out)
                        _res_out, _low_out = list(out.pop("residues")), list(out.pop("low"))
                        _more_out = [] if exact is None else list(out.pop("between"))
                        dressed = () if exact is None else tuple(out.pop("dressed"))
                        if not tail.residues:                       # now: they would lie beside the peak of the algebra
                            _result_stores(
                                tail.residues, low, n_q, n, mesh_xy, line=line,
                                host_bytes=cum_host, device_bytes=avail_finish,
                                n_poles=len(tail.poles), n_low=len(_low_out),
                                exact_stores=(None if exact is None else exact.stores),
                                n_exact=len(_more_out), scratch_dir=tail.scratch_dir,
                            )
                        for store, x in zip((*tail.residues, *low, *(() if exact is None else exact.stores)),
                                            (*_res_out, *_low_out, *_more_out)):
                            c_x = _to_complex_sym(x, mesh_xy, real=group.real, tail=tail,
                                                  span=group.span, meta=meta, sym=sym)
                            if c_x is not x:
                                safe_delete(x)
                            store.put_device(q0, c_x, delete=True)
                        del _res_out, _low_out, _more_out
                        lap("to the host")
                        pull_parts = tuple(out.pop("pull"))
                        del out
                        if group.fields:
                            _ensure_pull_crystal()
                            _prefetch_field_entry(tail, group.fields[0][0])
                            if tail.outside is not None and group.outside:
                                _prefetch_outside_entry(tail, group.outside[0])
                        n_gf = len(group.fields)
                        for i, (iq, (f_ref, paired)) in enumerate(zip(group.rows, group.fields)):
                            if i + 1 < n_gf:
                                _prefetch_field_entry(tail, group.fields[i + 1][0])
                            s = _weighted_program(mesh_xy, paired, len(pull_parts))(
                                pull_parts,
                                collectives.device_put_process_local_cached(np.int32(i), rep),
                                collectives.device_put_process_local_cached(np.float64(weights[iq]), rep),
                            )
                            if i + 1 == len(group.rows):
                                release_spill_tree(pull_parts)
                            f_dev, waves_iq = _restore_field(tail, iq, i, f_ref, paired, h_inv_for_fields, mesh_xy)
                            if exact is not None:
                                dr_iq = _weighted_program(mesh_xy, paired, len(dressed))(
                                    dressed, collectives.device_put_process_local_cached(np.int32(i), rep),
                                    collectives.device_put_process_local_cached(np.float64(1.0), rep))
                                try:
                                    exact.add(f_dev, dr_iq, paired, waves=waves_iq)
                                finally:
                                    safe_delete(dr_iq)
                                lap("exact product", None)
                            if tail.outside is not None:
                                o_cur = group.outside.pop(0)
                                if group.outside:
                                    _prefetch_outside_entry(tail, group.outside[0])
                                c_out = _restore_outside(tail, o_cur, mesh_xy)
                                try:
                                    s_joined = tail.outside.join(s, c_out, weights[iq])
                                finally:
                                    safe_delete(c_out)
                                if s_joined is not s:
                                    safe_delete(s)
                                s = s_joined
                            acc = tail.potentials.pull(acc, iq, f_dev, s, paired, waves=waves_iq)
                            safe_delete(f_dev, s, *(jax.tree.leaves(waves_iq) if waves_iq is not None else ()))
                        group.fields = []
                        release_spill_tree((pull_parts, dressed))
                        dressed = ()
                        lap("electron closure", acc)
                    finally:
                        if dressed:
                            release_spill_tree(dressed)
                        safe_delete(h_inv_for_fields)
        _ensure_pull_crystal()
        _finish_zeta()
        for st in (
            *tail.residues, *low, *(() if exact is None else exact.stores),
            *([] if (exact is None or exact.rows_store is None) else [exact.rows_store]),
        ):
            if not st.is_resident:
                st.flush(agree=True)
        if line:
            # Stage 2 Phase 2b: pull/fields/turned are gone; now restore hamiltonian + atom_states for electron closure.
            if isinstance(tail.crystal, Crystal):
                tail.crystal.restore_stage2_only(mesh_xy)
            from lxkit import memory as _lx_mem
            from .band_tail_electrons import internal_electron_sigma
            outside_grids = getattr(tail.outside, "grids", None)
            exact_res = [] if exact is None else [exact.rows_store, exact.stores]
            el_room = (
                int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, low, outside_grids, *exact_res))
                if bool(_lx_mem.run()) else None
            )
            tail.electrons = internal_electron_sigma(
                tail, acc, low, wfns, meta, mesh_xy, sym=sym, lap=lap, room_bytes=el_room,
            )
            acc, low = None, []
            if exact is not None:
                # Stage 2 Phase 2c: shed heavy crystal & outside arrays before ExactProduct.finish.
                if isinstance(tail.crystal, Crystal):
                    tail.crystal.release_for_exact()
                if tail.outside is not None:
                    rel_out = getattr(tail.outside, "release", None)
                    if callable(rel_out):
                        rel_out()
                    tail.outside = None
                    outside_grids = None
                exact_room = (
                    int(_remaining_hbm(mesh_xy, wfns, tail.crystal, tail.residues, outside_grids,
                                       exact.rows_store, exact.stores))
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
    except BaseException as exc:
        _finish_zeta(exc)
        if acc is not None:
            release_spill_tree(acc)
        if exact is not None:
            exact.release()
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
    emit_milestone(
        "Completed band-tail Sigma_c",
        elapsed_s=r.get("seconds", {}).get("Sigma_c"),
        details=tuple(details),
    )
    return dataclasses.replace(body, sigma_c_kij=total)
