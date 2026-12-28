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
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import collectives, q_store, timing
from common.gpu_utils import device_budget_bytes, host_bytes_per_process, record_host_hold
from common.gvec_fft_box import pad_mask
from common.host_spill import (
    release_spill_tree, restore_tree_from_host, safe_delete, safe_delete_owned,
    spill_tree_host_bytes, spill_tree_to_host,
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
    kg_raw = np.asarray(kgrid, dtype=np.float64)
    if kg_raw.shape != (3,) or not np.all(kg_raw > 0) or not np.array_equal(kg_raw, np.rint(kg_raw)):
        return
    kg = np.rint(kg_raw).astype(np.int64)
    mats = np.asarray(sym_mats_k, dtype=np.int64)
    if mats.ndim != 3 or mats.shape[1:] != (3, 3):
        return
    if used_sym_idx is not None and len(used_sym_idx):
        ops = mats[np.unique(np.asarray(used_sym_idx, dtype=np.int64))]
    else:
        ops = mats
    # Include TRS (-I) explicitly alongside every symmetry operation of the q wedge.
    ops = np.concatenate([ops, (-np.eye(3, dtype=np.int64))[None, :, :]], axis=0)
    from symmetry_maps import lattice_integer_action
    k0 = kpts_arr[0]
    _, _, ok = lattice_integer_action(kg, ops, ops @ k0 - k0[None, :], tau_step_tol=1.0e-5)
    if not bool(ok.all()):
        n_bad = int(np.sum(~ok))
        raise ValueError(
            f"GATE sigma_band_tail_kgrid: got: a shifted or non-G_q-closed k grid ({n_bad}/{ok.size} "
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

def _hermitian_pack_shape(n: int, mesh) -> tuple[int, int] | None:
    """Packed global face shape ``(rows, cols)`` on a square mesh ``px == py`` with ``B >= 2``.

    Every rank holds the exact same local tile of ``B * (B + 1) // 2`` elements:
    - even ``B = 2k``: local ``(k, 2k + 1)`` -> global ``(p * k, p * (2k + 1))``;
    - odd  ``B = 2k + 1``: local ``(k + 1, 2k + 1)`` -> global ``(p * (k + 1), p * B)``.
    Returns ``None`` on non-square meshes or tiny tiles ``B < 2``.
    """
    if mesh is None:
        return None
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py or px <= 0 or n <= 0 or (n % px) != 0:
        return None
    b = n // px
    if b < 2:
        return None
    if b % 2 == 0:
        return px * (b // 2), px * (b + 1)
    return px * ((b + 1) // 2), px * b


@lru_cache(maxsize=8)
def _pack_hermitian_face_program(mesh):
    """Pack a Hermitian face stack ``(nq, N, N)`` on ``_FACE`` to exact half ``(nq, p*h, p*w)``."""
    p = int(mesh.shape["x"])
    if p != int(mesh.shape["y"]):
        raise ValueError(f"_pack_hermitian_face_program requires square mesh, got {mesh.shape}")

    def local(a):
        nq, b, _ = a.shape
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        if b % 2 == 0:
            k = b // 2
            tri_k = jnp.arange(k)[:, None] <= jnp.arange(k)[None, :]
            tl = a[:, :k, :k]
            tr = a[:, :k, k:]
            br = a[:, k:, k:]
            br_flip = br[:, ::-1, ::-1]
            br_diag = jnp.diagonal(br, axis1=1, axis2=2)[:, :, None]
            p_diag = jnp.concatenate(
                [jnp.where(tri_k[None, :, :], tl, br_flip), tr, br_diag], axis=2,
            )
            if p == 1:
                return p_diag
            zero_col = jnp.zeros((nq, k, 1), dtype=a.dtype)
            p_upper = jnp.concatenate([a[:, :k, :], zero_col], axis=2)
            p_lower = jnp.concatenate([jnp.swapaxes(a[:, :, k:], -1, -2), zero_col], axis=2)
            return jnp.where(rx == ry, p_diag, jnp.where(rx < ry, p_upper, p_lower))
        h = (b + 1) // 2
        h_top = b // 2
        tri = jnp.arange(h)[:, None] <= jnp.arange(b)[None, :]
        bot_flip = jnp.concatenate(
            [jnp.zeros((nq, 1, b), dtype=a.dtype), a[:, b - h + 1 :, :][:, ::-1, ::-1]],
            axis=1,
        )
        p_diag = jnp.where(tri[None, :, :], a[:, :h, :], bot_flip)
        if p == 1:
            return p_diag
        zero_row = jnp.zeros((nq, 1, b), dtype=a.dtype)
        p_upper = jnp.concatenate([a[:, :h_top, :], zero_row], axis=1)
        p_lower = jnp.swapaxes(a[:, :, h_top:], -1, -2)
        return jnp.where(rx == ry, p_diag, jnp.where(rx < ry, p_upper, p_lower))

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False),
        out_shardings=NamedSharding(mesh, _FACE),
    )


@lru_cache(maxsize=8)
def _unpack_hermitian_face_program(mesh):
    """Unpack a mirror-half Hermitian face stack ``(nq, p*h, p*w)`` back to ``(nq, N, N)``."""
    from common.collectives import to_transpose_partner

    p = int(mesh.shape["x"])
    if p != int(mesh.shape["y"]):
        raise ValueError(f"_unpack_hermitian_face_program requires square mesh, got {mesh.shape}")

    def local(packed):
        _, h_loc, w_loc = packed.shape
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        is_even = (w_loc == 2 * h_loc + 1)
        b = (w_loc - 1) if is_even else w_loc
        if is_even:
            k = h_loc
            r_k = jnp.arange(k)[:, None]
            c_k = jnp.arange(k)[None, :]
            p_tl = packed[:, :, :k]
            tr = packed[:, :, k:b]
            tl = jnp.where(r_k <= c_k, p_tl, jnp.conj(jnp.swapaxes(p_tl, -1, -2)))
            bl = jnp.conj(jnp.swapaxes(tr, -1, -2))
            br_u = p_tl[:, ::-1, ::-1]
            br_strict = jnp.where(r_k < c_k, br_u, jnp.conj(jnp.swapaxes(br_u, -1, -2)))
            br_diag = packed[:, :, b]
            br = jnp.where(r_k == c_k, br_diag[:, :, None], br_strict)
            d_rec = jnp.concatenate(
                [jnp.concatenate([tl, tr], axis=2), jnp.concatenate([bl, br], axis=2)],
                axis=1,
            )
            if p == 1:
                return d_rec
            partner = to_transpose_partner(packed, p)
            u_rec = jnp.concatenate([packed[:, :, :b], jnp.conj(partner[:, :, :b])], axis=1)
            l_rec = jnp.concatenate(
                [
                    jnp.conj(jnp.swapaxes(partner[:, :, :b], -1, -2)),
                    jnp.swapaxes(packed[:, :, :b], -1, -2),
                ],
                axis=2,
            )
            return jnp.where(rx == ry, d_rec, jnp.where(rx < ry, u_rec, l_rec))
        h_top = b // 2
        bot_rows = packed[:, 1:, :][:, ::-1, ::-1]
        u_full = jnp.concatenate([packed, bot_rows], axis=1)
        r_b = jnp.arange(b)[:, None]
        c_b = jnp.arange(b)[None, :]
        d_rec = jnp.where(r_b <= c_b, u_full, jnp.conj(jnp.swapaxes(u_full, -1, -2)))
        if p == 1:
            return d_rec
        partner = to_transpose_partner(packed, p)
        u_rec = jnp.concatenate([packed[:, :h_top, :], jnp.conj(partner)], axis=1)
        l_rec = jnp.concatenate(
            [
                jnp.conj(jnp.swapaxes(partner[:, :h_top, :], -1, -2)),
                jnp.swapaxes(packed, -1, -2),
            ],
            axis=2,
        )
        return jnp.where(rx == ry, d_rec, jnp.where(rx < ry, u_rec, l_rec))

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False),
        out_shardings=NamedSharding(mesh, _FACE),
    )


def _file_backed_zeta_path(zeta_source, mesh_xy) -> str | None:
    """Return on-disk ``zeta_q.h5`` path when ``zeta_source`` is file-backed, else ``None``.

    Collectively agrees via :func:`file_io.commit_state.agreed_path_exists` so every rank
    takes the same streaming vs parking branch (ephemeral live ``ZetaG`` returns ``None``).
    """
    from file_io.commit_state import agreed_path_exists

    if zeta_source is None or hasattr(zeta_source, "materialize_1q_zeta"):
        return None
    if isinstance(zeta_source, (str, os.PathLike)):
        cand = os.fspath(zeta_source)
    else:
        raw = getattr(zeta_source, "path", None)
        cand = os.fspath(raw) if isinstance(raw, (str, os.PathLike)) else ""
    if not cand:
        return None
    return cand if agreed_path_exists(cand, is_file=True, mesh=mesh_xy) else None


def _crystal_park_estimate_bytes(crystal, mesh_xy) -> float:
    """Per-local-device host bytes ``crystal.to_host()`` will park for Stage 2."""
    if crystal is None:
        return 0.0
    est_fn = getattr(crystal, "park_host_bytes", None)
    if callable(est_fn):
        return float(est_fn(mesh_xy))
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    ham = getattr(crystal, "hamiltonian", None)
    atoms = getattr(crystal, "atoms", None)
    ast = getattr(crystal, "atom_states", None)
    ast_arrays = None if ast is None else (
        getattr(ast, "g", None), getattr(ast, "fold", None), getattr(ast, "c", None),
    )
    dev_bytes = _resident_object_bytes((ham, atoms, ast_arrays), mesh_xy)
    host_bytes = float(spill_tree_host_bytes((ham, atoms, ast_arrays), include_numpy=True))
    blocks = getattr(crystal, "blocks", None)
    if blocks is not None and getattr(blocks, "own", None):
        host_bytes += sum(float(np.asarray(c).nbytes) for _, c in blocks.own)
    if ast is not None and getattr(ast, "shift", None) is not None:
        host_bytes += float(np.asarray(ast.shift).nbytes)
    return dev_bytes + host_bytes / float(n_loc)


def _live_tail_parked_host_bytes(tail: BandTail, mesh_xy) -> float:
    """Per-local-device host bytes currently parked on ``tail`` (held, fields, live v_screen)."""
    n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
    v_park = (
        tail._v_screen_store
        if tail._v_screen_store is not None
        else (None if tail.v_screen is None else getattr(tail.v_screen, "values", tail.v_screen))
    )
    total = spill_tree_host_bytes(
        (
            v_park, tail._held_store, tail._held_real_store,
            tail._frame_store, tail._frame_real_store,
            tail._fields_store, tail._fields_real_store,
        ),
        include_numpy=False,
    ) + sum(
        spill_tree_host_bytes(
            (g.held, [f for f, _ in g.fields if collectives.is_host_spill(f)]),
            include_numpy=False,
        )
        for g in tail.groups
    )
    return float(total) / float(n_loc)


@dataclass
class _Group:
    """Some consecutive q and what the second stage needs of them, in host memory or disk scratch."""

    rows: range
    real: bool = False                  # its matrices are real
    real_frame: bool = False            # frame_stage dtype (matches Stage 1 bit-exact)
    packed_herm: bool = False           # weak/change/window parked via mirror-half Hermitian pack
    #: ``weak`` = C = [1 + K_t(0)]^-1, ``change`` = K_t(i nu_s) - K_t(0) for s = 1, 2,
    #: the 4 Hermitian ``window`` moments (and optional ``h_sub``, ``h_inv`` when not deferred),
    #: or disk-store metadata when disk-backed.
    held: dict = field(default_factory=dict)
    fields: list = field(default_factory=list)     # (HostSpill or q-ref, paired) per q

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
    _held_store: object = None          # optional complex128 DiskQStore for parked Hermitian matrices
    _held_real_store: object = None     # optional float64 DiskQStore for real parked Hermitian matrices
    _frame_store: object = None         # optional complex128 DiskQStore for (h_sub, h_inv) when parked
    _frame_real_store: object = None    # optional float64 DiskQStore for real (h_sub, h_inv) when parked
    _fields_store: object = None        # optional complex128 DiskQStore for parked fields
    _fields_real_store: object = None   # optional float64 DiskQStore for real parked fields
    _sym_policy: object = None          # cached QgridTrsPolicy hoisted once per BandTail
    _park_to_disk: bool = False         # whether lazy disk parking is active
    _defer_frame: bool = False          # recompute (h_sub, h_inv) from live V_q in Stage 2
    _herm_pack_shape: tuple[int, int] | None = None
    _zeta_path: str | None = None       # file-backed zeta_q.h5 path for Stage-2 re-streaming
    _g_s: float | None = None           # spin degeneracy factor from psp.dft_scalars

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
        for attr in (
            "_held_store", "_held_real_store",
            "_frame_store", "_frame_real_store",
            "_fields_store", "_fields_real_store",
        ):
            st = getattr(self, attr, None)
            if st is not None:
                st.release()
                setattr(self, attr, None)
        self._sym_policy = None
        self._park_to_disk = False
        self._defer_frame = False
        self._herm_pack_shape = None
        self._zeta_path = None
        for g in self.groups:
            release_spill_tree(g.held)
            release_spill_tree([f for f, _ in g.fields if collectives.is_host_spill(f)])
            g.held = {}
            g.fields = []
        self.groups = []
        if self.crystal is not None:
            rel = getattr(self.crystal, "release", None)
            if callable(rel):
                rel()
            self.crystal = None
        resid_bytes = spill_tree_host_bytes(self.residues, include_numpy=False)
        record_host_hold("band tail", resid_bytes)

    def release_all(self) -> None:
        """Idempotently release every GPU, host, disk, and file resource held by the tail."""
        self.release_v_screen()
        release_spill_tree(self.residues)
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
    """Agreed decision to park Stage-1->Stage-2 intermediates on rank-local disk scratch."""
    from common.stage_plan import choose_q_tier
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
    local_disk = (
        choose_q_tier(
            float(proposed_host_bytes),
            room_bytes=0.0,
            host_budget_bytes=hcap,
            device_headroom_frac=0.0,
            host_headroom_frac=1.0,
            disk_policy=pol,
            tier_pin=tpin,
            is_cpu=False,
        ) == "disk"
    )
    return collectives.reduce_scalar_processes(float(local_disk), op="or") > 0.0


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
    avail = (
        float(device_budget_bytes())
        if available_device_bytes is None else max(0.0, float(available_device_bytes))
    )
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

def _zeta_reader(zeta_source, meta, mesh_xy, *, room_bytes: int | None = None):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists."""
    from .hl_ppm import _live_zeta_room_kw, _open_hl_zeta_reader

    ctx, is_live = _open_hl_zeta_reader(zeta_source, meta=meta, mesh_xy=mesh_xy)
    loader = ctx.__enter__()
    closed = [False]

    def close(exc_type=None, exc_val=None, exc_tb=None):
        if not closed[0]:
            closed[0] = True
            ctx.__exit__(exc_type, exc_val, exc_tb)

    try:
        g_all = np.asarray(loader.gvec_components)
        ngk = np.asarray(loader.ngk_per_q)
    except BaseException as exc:
        close(type(exc), exc, exc.__traceback__)
        raise

    if is_live:
        extra_kw = _live_zeta_room_kw(loader, room_bytes)
        read = (
            (lambda iq, _fn=loader.materialize_1q_zeta, _kw=extra_kw: _fn(iq, **_kw))
            if extra_kw else loader.materialize_1q_zeta
        )
        return read, g_all, ngk, close

    def read(iq):
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        # A collective read must not wait for a collective of the device queue.
        return jax.block_until_ready(meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True))

    return read, g_all, ngk, close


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

    def __init__(self, crystal: Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
        from common.fft_helpers import SphereBoxPlan
        from symmetry_maps import self_negative_q_mask
        from .compute_vcoul import compute_v_q_per_G
        from .gw_init_vcoul import _vcoul_bvec_and_cutoff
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
            if callable(pos_fn):
                self._position = pos_fn()
            else:
                self._position = (None if crystal.atoms is None
                                  else np.asarray(crystal.atoms.position.addressable_data(0)))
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
        v_q = collectives.replicate_to_mesh(self.v[iq], self.mesh)
        if paired:
            f, odd = btf.field_even_real_program(self.mesh)(zeta, h_inv, v_q, waves.partner)
        else:
            f = btf.field_program(self.mesh)(zeta, h_inv, v_q)
        safe_delete(zeta)
        return f, waves, paired, (float(odd) if sync_odd else odd)

    def closure(self, f, waves, paired: bool):
        """Closure moments of every orbital set, ``(set kappa, nu, mu)``, real where paired."""
        c = self.crystal
        return btf.moment_program(
            self.mesh, self.plan, self.block(paired), paired, len(c.sets), c.atoms is not None)(
                f, waves, tuple(c.sets), c.atoms)

    def empty_pull(self):
        fn = getattr(btf, "empty_pull_for_crystal", None)
        if callable(fn):
            return fn(self.mesh, self.crystal, plan=self.plan)
        atoms = self.crystal.atoms
        shape = None if atoms is None else (atoms.basis.shape[0], atoms.basis.shape[2])
        return btf.empty_pull_program(self.mesh, int(np.prod(self.crystal.grid)), shape)()

    def pull(self, acc, iq: int, f, s, paired: bool, *, waves=None):
        """Add ``sum_kappa Tr[S_kappa M_kappa]`` of one q; ``s`` ``(4, nu, mu)``."""
        w = self.waves(iq)[0] if waves is None else waves
        return btf.pull_program(self.mesh, self.plan, self.pull_block_size(paired), paired,
                                self.crystal.atoms is not None)(
            acc, f, s, w, self.crystal.atoms)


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
    avail = (
        float(device_budget_bytes())
        if available_device_bytes is None else max(0.0, float(available_device_bytes))
    )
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
    keep_v = bool(coulomb.is_resident or _array_device_bytes(v, mesh) <= 0.04 * float(device_budget_bytes()))
    if not keep_v:
        safe_delete_owned(v_fit, v, coulomb.raw)
        safe_delete_owned(v, coulomb.raw)
        v = v_fit = None
    h_sub = out["h_sub"]
    h_inv = out["h_inv"]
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
            if tail._zeta_path is not None:
                safe_delete(f)
                group.fields.append((int(iq), paired))
            elif tail._park_to_disk:
                is_real_f = bool(paired and not jnp.iscomplexobj(f))
                if is_real_f:
                    if tail._fields_real_store is None:
                        tail._fields_real_store = allocate_q_spill_output(
                            (fields.n_q, int(f.shape[1]), int(f.shape[2])), np.float64,
                            NamedSharding(mesh, _BY_MU), force_disk=True,
                            tag="band_tail_fields_real", as_q_store=True,
                        )
                    tail._fields_real_store.put_device(iq, f, delete=True)
                    group.fields.append((("real_disk", int(iq)), paired))
                else:
                    if tail._fields_store is None:
                        tail._fields_store = allocate_q_spill_output(
                            (fields.n_q, int(f.shape[1]), int(f.shape[2])), np.complex128,
                            NamedSharding(mesh, _BY_MU), force_disk=True,
                            tag="band_tail_fields", as_q_store=True,
                        )
                    tail._fields_store.put_device(iq, f, delete=True)
                    group.fields.append((("cplx_disk", int(iq)), paired))
            else:
                group.fields.append((collectives.spill_to_host(f), paired))
        else:
            safe_delete(f)
    group.real = real
    group.real_frame = real_init
    h_sub_fit, h_inv_fit = fit(h_sub, real=real), fit(h_inv, real=real)
    safe_delete_owned(h_sub, h_sub_fit)
    safe_delete_owned(h_inv, h_inv_fit)
    h_sub, h_inv = h_sub_fit, h_inv_fit
    closure_ops = algebra.by_moment(parts, mesh, real=real)
    safe_delete(*parts)
    del parts
    row = list(range(rows.start, stored.n_q, fields.n_q))           # of each stored moment
    n_sets = len(levels.sets)
    defer_set1 = (not whole) and (n_sets == 2)
    row_first = row[:4] if defer_set1 else row
    stored_ops = []
    for i in row_first:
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
    first = levels.first_ry / tail.edge_ry
    g_s = (
        float(tail._g_s)
        if tail._g_s is not None else (2.0 / max(1, int(meta.nspinor_wfnfile)))
    )
    if defer_set1:
        closure0_ops, closure1_ops = closure_ops[:4], closure_ops[4:]
        del closure_ops
        operands0 = [*closure0_ops, *stored_ops, h_sub, v_op]
        del closure0_ops, stored_ops
        out = algebra.run_stage(
            algebra.static_stage, mesh, operands0, whole=False, n_sets=1,
            g_s=g_s, edge=tail.edge_ry, first=first, return_trials=False)
        del operands0
        safe_delete_owned(v_op, coulomb.raw)
        del v_op
        stored1_ops = []
        for i in row[4:]:
            s_raw = stored.get_device(i, i + len(rows), consume=True)
            s_fit = fit(s_raw, real=real)
            safe_delete_owned(s_raw, s_fit)
            stored1_ops.append(s_fit)
        tr = algebra.trial_stage(
            algebra.face_ops(mesh), closure1_ops, stored1_ops, h_sub,
            edge=tail.edge_ry, first=first, return_trials=False)
        del closure1_ops, stored1_ops
        out["window"] = tr["window"]
        out["trials"] = tr["trials"]
        out["check"] = tr["check"]
    else:
        operands = [*closure_ops, *stored_ops, h_sub, v_op]
        del closure_ops, stored_ops
        out = algebra.run_stage(
            algebra.static_stage, mesh, operands, whole=whole, n_sets=n_sets,
            g_s=g_s, edge=tail.edge_ry, first=first, return_trials=False)
        del operands
        safe_delete_owned(v_op, coulomb.raw)
        del v_op
    # Batch finiteness, unitarily-invariant weakest screening scale, per-q odd scalars, and trial stats.
    sound_dev = algebra.all_finite_dev(jax.tree.leaves((out["weak"], out["change"])), mesh)
    weakest_dev = algebra.weakest_scale_program(mesh)(out["weak"])
    check_devs = algebra.trial_stats_program(mesh)(*out["check"]) if line else None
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
        sound_ok = bool(np.all(fetched[idx_f]))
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
        # out["check"] is [prod, window[0]] evaluated at TRIAL_NODES[1] == COMMON_POLES[0].
        # check[1] aliases window[0], so ONLY delete check[0] (prod), never check[1].
        lo, hi = _eval_trial_bounds(check_a, check_m0, first + float(COMMON_POLES[0]))
        old = receipt.get("trial_range", (lo, hi))
        receipt["trial_range"] = (min(lo, old[0]), max(hi, old[1]))
        safe_delete_owned(out["check"][0], *out["window"])
        out["check"] = []
    v_scr = fit(out["v_screen"], real=False)
    safe_delete_owned(out["v_screen"], v_scr)
    if not real:
        v_proj = _project_symmetry(v_scr, tail.wedge, group.span, meta, sym,
                                   policy=tail._sym_policy)
        safe_delete_owned(v_scr, v_proj)
        v_scr = v_proj
    lap("static response", v_scr, out["weak"], out["change"])
    tail._v_screen_store.put_device(rows.start, v_scr, delete=True)
    if tail._defer_frame:
        safe_delete(h_sub, h_inv)
        h_sub = h_inv = None
    pack_herm = tail._herm_pack_shape is not None
    group.packed_herm = pack_herm
    herm_mats = [out["weak"], *out["change"], *out["window"]]
    if pack_herm:
        pack_fn = _pack_hermitian_face_program(mesh)
        packed_list = []
        for arr in herm_mats:
            p_arr = pack_fn(arr)
            safe_delete_owned(arr, p_arr)
            packed_list.append(p_arr)
        herm_mats = packed_list
    if tail._park_to_disk:
        h_dtype = np.float64 if group.real else np.complex128
        h_attr = "_held_real_store" if group.real else "_held_store"
        h_store = getattr(tail, h_attr)
        if h_store is None:
            h_store = allocate_q_spill_output(
                (len(herm_mats) * fields.n_q, int(herm_mats[0].shape[1]), int(herm_mats[0].shape[2])),
                h_dtype, NamedSharding(mesh, _FACE), force_disk=True,
                tag="band_tail_held_real" if group.real else "band_tail_held",
                as_q_store=True,
            )
            setattr(tail, h_attr, h_store)
        for m_idx, arr in enumerate(herm_mats):
            h_store.put_device(m_idx * fields.n_q + rows.start, arr, delete=True)
        if not tail._defer_frame:
            f_attr = "_frame_real_store" if group.real else "_frame_store"
            f_store = getattr(tail, f_attr)
            if f_store is None:
                f_store = allocate_q_spill_output(
                    (2 * fields.n_q, int(h_sub.shape[1]), int(h_sub.shape[2])),
                    h_dtype, NamedSharding(mesh, _FACE), force_disk=True,
                    tag="band_tail_frame_real" if group.real else "band_tail_frame",
                    as_q_store=True,
                )
                setattr(tail, f_attr, f_store)
            f_store.put_device(0 * fields.n_q + rows.start, h_sub, delete=True)
            f_store.put_device(1 * fields.n_q + rows.start, h_inv, delete=True)
        group.held = {
            "_store_count": len(herm_mats),
            "_n_window": len(out["window"]),
            "_real_store": bool(group.real),
            "_has_frame": not tail._defer_frame,
        }
    else:
        to_spill = dict(weak=herm_mats[0], change=herm_mats[1:3], window=herm_mats[3:])
        if not tail._defer_frame:
            to_spill["h_sub"] = h_sub
            to_spill["h_inv"] = h_inv
        group.held = spill_tree_to_host(to_spill)
    lap("to the host")
    return group


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy,
                    defer_frame: bool = False) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``."""
    from psp.dft_scalars import spin_degeneracy_factor
    from symmetry_maps import QirrOperator, self_negative_q_mask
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
    g_s = (
        spin_degeneracy_factor(wfn)
        if (wfn is not None and hasattr(wfn, "occupation_state_capacity"))
        else (2.0 / max(1, int(meta.nspinor_wfnfile)))
    )
    tail = BandTail(edge_ry=levels.edge_ry, wedge=dataclasses.replace(op, values=None),
                    n_external=int(wfns.slices.nb_sigma) if line else 0,
                    _v_screen_store=v_store,
                    _sym_policy=_symmetry_policy(op, meta, sym),
                    _g_s=g_s)
    receipt = tail.receipt
    lap = Laps(receipt["seconds"])
    crystal = None
    stored = None
    fields = None
    try:
        with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
            crystal = build_crystal(
                wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt, sym=sym)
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
            zeta_path = _file_backed_zeta_path(zeta_source, mesh_xy) if line else None
            tail._zeta_path = zeta_path
            tail._defer_frame = bool(defer_frame)
            tail._herm_pack_shape = _hermitian_pack_shape(n, mesh_xy)
            n_frame_held = 0 if tail._defer_frame else 2
            n_herm_held = 3 + (4 if line else 0)
            ranks = max(1, int(mesh_xy.size))
            n_g = int(fields.g.shape[-1])
            v_store_planned_host = (
                16.0 * float(n_q * n * n) / float(ranks)
                if v_store.tier == "host" else 0.0
            )
            if hasattr(fields, "fixed"):
                all_real = bool(n_q > 0 and all(fields.fixed(iq) for iq in range(n_q)))
            else:
                all_real = bool(n_q > 0 and np.all(self_negative_q_mask(op.full_rows, kgrid=meta.kgrid)))
            route_dtype = np.float64 if all_real else np.complex128
            park_elem = 8.0 if all_real else 16.0
            herm_elems = (
                float(tail._herm_pack_shape[0] * tail._herm_pack_shape[1])
                if tail._herm_pack_shape is not None else float(n * n)
            )
            held_park_bytes = (
                park_elem * float(n_q)
                * (float(n_frame_held * n * n) + float(n_herm_held) * herm_elems)
                / float(ranks)
            )
            fields_park_bytes = (
                park_elem * float(n_q) * float(n * n_g) / float(ranks)
                if (line and zeta_path is None) else 0.0
            )
            crystal_park_bytes = _crystal_park_estimate_bytes(crystal, mesh_xy) if line else 0.0
            proposed_park_bytes = (
                held_park_bytes + fields_park_bytes + v_store_planned_host + crystal_park_bytes
            )
            if _should_park_to_disk(proposed_park_bytes, mesh_xy):
                tail._park_to_disk = True
            # Route selection uses static run budget (available_bytes=None) and real/complex dtype
            # so restart-determinism never flips based on transient Stage-1 spills.
            width = algebra.group_width(n_q, n, mesh_xy, dtype=route_dtype)
            from distrib_la import mesh_platform, record_routing_decision
            from lxkit import memory as _lx_mem
            static_room = int(0.8 * float(device_budget_bytes()))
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
            for st in (
                tail._held_store, tail._held_real_store,
                tail._frame_store, tail._frame_real_store,
                tail._fields_store, tail._fields_real_store,
            ):
                if st is not None:
                    st.flush(agree=True)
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
                + sum(
                    spill_tree_host_bytes(
                        (g.held, [f for f, _ in g.fields if collectives.is_host_spill(f)]),
                        include_numpy=False,
                    )
                    for g in tail.groups
                )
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


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy,
                     V_q=None) -> None:
    """Stage 2, after the W model: two Dyson inverses fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from common.q_store import slice_q_span
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    from .v_source import VSource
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
    close_zeta = None
    prev_pot_read = None
    try:
        if tail._defer_frame and tail.groups and V_q is None:
            raise ValueError(
                "GATE band_tail_order: got: finish_band_tail called without V_q while "
                "defer_frame=True; want: live bare V_q; why: Stage 2 recomputes (h_sub, h_inv) "
                "from V_q instead of parking them; fix: pass V_q to finish_band_tail or call "
                "build_band_tail with defer_frame=False.")
        coulomb = (
            VSource.of(V_q, mesh_xy=mesh_xy).store
            if (tail._defer_frame and V_q is not None) else None
        )
        if line:
            tail.crystal.to_device(mesh_xy)
            acc = tail.potentials.empty_pull()
            if (isinstance(acc, btf.PulledG)
                    and isinstance(tail.crystal.atoms, btf.ShardedAtoms)):
                ax_s, n_pg_s, n_blk_s = btf.choose_plane_blocks(
                    acc.g_grid.grid, 2, axis=acc.g_grid.axis)
                if n_blk_s > 1:
                    tail.crystal.atoms = btf.ensure_atom_slabs(
                        tail.crystal.atoms, mesh_xy, n_pg=n_pg_s, n_blk=n_blk_s, axis=ax_s)
        acc_dev = _resident_object_bytes(acc, mesh_xy) if line else 0.0
        acc_bytes = (
            (
                acc_dev if acc_dev > 0.0
                else float(BAND_TAIL_ACC_FIELDS * 8 * int(np.prod(tail.crystal.grid))) / max(1, int(mesh_xy.size))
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
        need_zeta_stream = bool(line and tail._zeta_path is not None)
        if need_zeta_stream:
            read_zeta, _, _, close_zeta = _zeta_reader(tail._zeta_path, meta, mesh_xy)
            prev_pot_read = getattr(tail.potentials, "_read", None)
            tail.potentials._read = read_zeta
        with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
            with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
                while tail.groups:
                    group = tail.groups.pop(0)
                    q0, q1 = group.span
                    unpack_fn = _unpack_hermitian_face_program(mesh_xy) if group.packed_herm else None
                    if "_store_count" in group.held:
                        n_held = int(group.held["_store_count"])
                        use_real_st = bool(group.held.get("_real_store", False))
                        h_store = tail._held_real_store if use_real_st else tail._held_store
                        mats = []
                        for m_idx in range(n_held):
                            m_raw = h_store.get_device(
                                m_idx * n_q + q0, m_idx * n_q + q1, consume=True)
                            m_fit = algebra.in_field(m_raw, mesh_xy, real=group.real)
                            safe_delete_owned(m_raw, m_fit)
                            if unpack_fn is not None:
                                m_u = unpack_fn(m_fit)
                                safe_delete_owned(m_fit, m_u)
                                m_fit = m_u
                            mats.append(m_fit)
                        if "_n_window" in group.held:
                            n_win = int(group.held["_n_window"])
                            held = dict(weak=mats[0], change=mats[1:3], window=mats[3:3 + n_win])
                            if group.held.get("_has_frame", False):
                                f_store = tail._frame_real_store if use_real_st else tail._frame_store
                                for f_idx, key in enumerate(("h_sub", "h_inv")):
                                    f_raw = f_store.get_device(
                                        f_idx * n_q + q0, f_idx * n_q + q1, consume=True)
                                    f_fit = algebra.in_field(f_raw, mesh_xy, real=group.real)
                                    safe_delete_owned(f_raw, f_fit)
                                    held[key] = f_fit
                        else:
                            # Legacy disk layout: [h_sub, h_inv, weak, change(2), *trials].
                            n_trials = int(group.held["_n_trials"])
                            trial_flat = mats[5:]
                            held = dict(
                                h_sub=mats[0], h_inv=mats[1], weak=mats[2],
                                change=mats[3:5],
                                trials=[(trial_flat[2 * k], trial_flat[2 * k + 1])
                                        for k in range(n_trials)],
                            )
                    else:
                        held = restore_tree_from_host(group.held, consume=True)
                        if unpack_fn is not None:
                            w_u = unpack_fn(held["weak"])
                            safe_delete_owned(held["weak"], w_u)
                            held["weak"] = w_u
                            ch_u = []
                            for a in held["change"]:
                                a_u = unpack_fn(a)
                                safe_delete_owned(a, a_u)
                                ch_u.append(a_u)
                            held["change"] = ch_u
                            if held.get("window"):
                                win_u = []
                                for a in held["window"]:
                                    a_u = unpack_fn(a)
                                    safe_delete_owned(a, a_u)
                                    win_u.append(a_u)
                                held["window"] = win_u
                    group.held = {}
                    if "h_sub" not in held or "h_inv" not in held:
                        v_raw = coulomb.get_device(q0, q1, mesh_xy=mesh_xy)
                        v_fit = algebra.in_field(v_raw, mesh_xy, real=group.real_frame)
                        safe_delete_owned(v_raw, v_fit, coulomb.raw)
                        del v_raw
                        fr = algebra.run_stage(
                            algebra.frame_stage, mesh_xy, [v_fit],
                            whole=tail.receipt["q_per_group"] > 1,
                        )
                        safe_delete_owned(v_fit, coulomb.raw)
                        del v_fit
                        h_sub_r, h_inv_r = fr["h_sub"], fr["h_inv"]
                        if "h" in fr:
                            safe_delete_owned(fr["h"], h_sub_r, h_inv_r)
                        if group.real != group.real_frame:
                            h_sub_f = algebra.in_field(h_sub_r, mesh_xy, real=group.real)
                            h_inv_f = algebra.in_field(h_inv_r, mesh_xy, real=group.real)
                            safe_delete_owned(h_sub_r, h_sub_f)
                            safe_delete_owned(h_inv_r, h_inv_f)
                            h_sub_r, h_inv_r = h_sub_f, h_inv_f
                        held["h_sub"] = h_sub_r
                        held["h_inv"] = h_inv_r
                    b, poles2, _ = read_tangential_matrix(io, group.span, meta=meta, header=header)
                    if group.real:
                        b_r, poles2 = algebra.real_columns(b, poles2, mesh_xy)
                        safe_delete_owned(b, b_r)
                        b = b_r
                    lap("read the W model", held, b)
                    if held.get("window"):
                        tail_ops = list(held["window"])
                    else:
                        tail_ops = [t for pair in held.get("trials", ()) for t in pair]
                    h_inv_for_fields = held["h_inv"] if need_zeta_stream else None
                    operands = [held["h_sub"], held["h_inv"], held["weak"], *held["change"], b,
                                *tail_ops]
                    to_release = [
                        x for x in operands
                        if (h_inv_for_fields is None or x is not h_inv_for_fields)
                    ]
                    try:
                        out = algebra.run_stage(
                            algebra.pole_stage, mesh_xy, operands, poles2,
                            whole=tail.receipt["q_per_group"] > 1, edge=tail.edge_ry)
                        release_spill_tree(to_release)
                        del operands, to_release, held, b, tail_ops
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
                            waves_iq = None
                            if need_zeta_stream:
                                h_inv_1q = slice_q_span(h_inv_for_fields, i, 1, mesh_xy)
                                f_dev, waves_iq, _, odd_iq = tail.potentials.make(
                                    iq, h_inv_1q, real=paired, sync_odd=False,
                                )
                                safe_delete_owned(h_inv_1q, h_inv_for_fields)
                                if isinstance(odd_iq, jax.Array):
                                    safe_delete(odd_iq)
                            elif (isinstance(f_ref, tuple) and len(f_ref) == 2
                                  and f_ref[0] in ("real_disk", "cplx_disk")):
                                f_store = (tail._fields_real_store if f_ref[0] == "real_disk"
                                           else tail._fields_store)
                                f_dev = f_store.get_device(int(f_ref[1]), int(f_ref[1]) + 1, consume=True)
                            elif tail._fields_store is not None and isinstance(f_ref, (int, np.integer)):
                                f_dev = tail._fields_store.get_device(int(f_ref), int(f_ref) + 1, consume=True)
                            else:
                                f_dev = collectives.restore_from_host(f_ref, consume=True)
                            if waves_iq is not None:
                                acc = tail.potentials.pull(acc, iq, f_dev, s, paired, waves=waves_iq)
                                safe_delete(f_dev, s, *jax.tree.leaves(waves_iq))
                            else:
                                acc = tail.potentials.pull(acc, iq, f_dev, s, paired)
                                safe_delete(f_dev, s)
                        group.fields = []
                        release_spill_tree(pull_parts)
                        lap("electron closure", acc)
                        del out
                    finally:
                        safe_delete(h_inv_for_fields)
                        h_inv_for_fields = None
        if close_zeta is not None:
            close_zeta()
            close_zeta = None
            if tail.potentials is not None:
                tail.potentials._read = prev_pot_read
        if (line and tail.crystal is not None
                and isinstance(tail.crystal.atoms, btf.ShardedAtoms)
                and tail.crystal.atoms.slabs is not None):
            safe_delete(*jax.tree.leaves(tail.crystal.atoms.slabs))
            tail.crystal.atoms = dataclasses.replace(tail.crystal.atoms, slabs=None)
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
    except BaseException as exc:
        if close_zeta is not None:
            close_zeta(type(exc), exc, exc.__traceback__)
            close_zeta = None
            if tail.potentials is not None:
                tail.potentials._read = prev_pot_read
        if acc is not None:
            release_spill_tree(acc)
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
    from .hl_ppm import _should_stage_shared_poles_on_host
    n_q, n, _ = stores[0].shape
    avail = (
        float(device_budget_bytes())
        if available_device_bytes is None else max(0.0, float(available_device_bytes))
    )
    if _should_stage_shared_poles_on_host(
        n_poles=len(stores), n_q=int(n_q), mu_pad=int(n), mesh_xy=mesh_xy,
        room_bytes=avail, extra_matrices=0, room_fraction=0.20,
        allow_cpu_budget_check=True,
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
