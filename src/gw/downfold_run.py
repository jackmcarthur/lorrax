"""The modernized 1-q Q_ibz streaming downfold pipeline + legacy W0_lr backfill.

Operates natively on the parent's stored ``Q_ibz`` wedge and ``nk_parent``
raw-parent wavefunctions — NEVER unfolding parent ``V_qmunu``, ``W0_qmunu``, or
``psi_parent_y`` to the full BZ.

Two modes share the exact same 1-q 2D-sharded streaming transfer loop:
- ``mode = "overlap"``: fresh-centroid overlap projection onto a precomputed
  small centroid table (``centroids_file_small``) or freshly generated
  orbit-closed BSE-window centroids.  Never builds ``S_LL`` unless
  ``report_residual = true``.
- ``mode = "cur"``: orbit-closed CUR subset selection on 1-q ``S_LL(q=0)`` via
  manual ``all_to_all('y')`` into ``make_sharded_pivoted_cholesky_select``.

Also provides :func:`reconstruct_w0_lr_sidecar` (aliased as
:func:`reconstruct_w0_lr_for_restart`) to backfill ``W0_lr`` for legacy parent
bundles written without ``W0_lr`` / ``zeta_q.h5`` using only the ``n_L``
long-range ``G_z`` plane waves (zero full-sphere Route-G FFTs).
"""
from __future__ import annotations

import contextlib
from functools import lru_cache, partial
import glob
import hashlib
import math
import os
import re
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

from common import timing
from common.log import get_logger, message
from runtime.tiles import CPU_SCAN_CHUNK_BYTES, PJRT_DOUBLE_BUF_BYTES

log = get_logger(__name__)

_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "np", "jax", "jnp", "NamedSharding", "P",
    "barrier", "broadcast_from_process", "device_put_process_local", "gather_to_host",
    "process_count", "process_rank", "put_local_device_shards", "rank0_transaction",
    "_reserve_staging_path", "_unlink_if_present",
    "open_h5_settled", "prestripe_new_file", "rank0_read_payload", "set_commit_state",
    "_psi_nmu_to_mun_program", "read_downfold_geometry",
    "read_downfold_provenance", "read_interaction_orbits",
    "read_lr_channels_meta", "read_lr_channels_q_slice",
    "read_1q_face_sharded", "read_raw_parent_psi_slice",
    "_centroid_table_md5",
    "BandWindow", "R19_ANCHOR", "SelectionReport", "announce_ranks",
    "build_transfer", "congruence", "negate_q_index", "observable_norm2",
    "pair_density_gram_parent", "record_kept_rank", "select_cur_centroids",
    "select_cur_centroids_by_accuracy",
    "slice_psi_chunk_y", "transform_head_vector", "transform_head_wings",
    "transform_lr_q_slice", "writer_d2h_done_on_submit",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jax = jnp = NamedSharding = P = _LAZY
    barrier = broadcast_from_process = device_put_process_local = gather_to_host = _LAZY
    process_count = process_rank = put_local_device_shards = rank0_transaction = _LAZY
    _reserve_staging_path = _unlink_if_present = _LAZY
    open_h5_settled = prestripe_new_file = rank0_read_payload = set_commit_state = _LAZY
    _psi_nmu_to_mun_program = read_downfold_geometry = _LAZY
    read_downfold_provenance = read_interaction_orbits = _LAZY
    read_lr_channels_meta = read_lr_channels_q_slice = _LAZY
    read_1q_face_sharded = read_raw_parent_psi_slice = _LAZY
    _centroid_table_md5 = _LAZY
    BandWindow = R19_ANCHOR = SelectionReport = announce_ranks = _LAZY
    build_transfer = congruence = negate_q_index = observable_norm2 = _LAZY
    pair_density_gram_parent = record_kept_rank = select_cur_centroids = _LAZY
    select_cur_centroids_by_accuracy = _LAZY
    slice_psi_chunk_y = transform_head_vector = transform_head_wings = _LAZY
    transform_lr_q_slice = writer_d2h_done_on_submit = _LAZY


def _load_deps() -> None:
    """Lazily populate heavy runtime/JAX/HDF5 imports on first execution."""
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import (
        _reserve_staging_path,
        _unlink_if_present,
        barrier,
        broadcast_from_process,
        device_put_process_local,
        gather_to_host,
        process_count,
        process_rank,
        put_local_device_shards,
        rank0_transaction,
    )
    from common.q_sweep import writer_d2h_done_on_submit
    from file_io.commit_state import (
        open_h5_settled,
        prestripe_new_file,
        rank0_read_payload,
        set_commit_state,
    )
    from file_io.restart_bundle import (
        _psi_nmu_to_mun_program,
        read_downfold_geometry,
        read_downfold_provenance,
        read_interaction_orbits,
        read_lr_channels_meta,
        read_lr_channels_q_slice,
        read_1q_face_sharded,
        read_raw_parent_psi_slice,
    )
    from file_io.wfn_basis import centroid_table_md5 as _centroid_table_md5
    from gw.downfold import (
        BandWindow,
        R19_ANCHOR,
        SelectionReport,
        announce_ranks,
        build_transfer,
        congruence,
        negate_q_index,
        observable_norm2,
        pair_density_gram_parent,
        record_kept_rank,
        select_cur_centroids,
        select_cur_centroids_by_accuracy,
        slice_psi_chunk_y,
        transform_head_vector,
        transform_head_wings,
        transform_lr_q_slice,
    )
    _ns = locals()
    for _k in _DEFERRED_EXPORTS:
        globals().setdefault(_k, _ns[_k])
    _DEPS_LOADED = True


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DownfoldResult",
    "resolve_restart_file",
    "run_downfold",
    "child_covariance_tol",
    "stage_bse_deck",
    "dress_w0_lr_q_slice",
    "reconstruct_w0_lr_sidecar",
    "reconstruct_w0_lr_for_restart",
]

DOWNFOLD_PROVENANCE_VERSION = 4

_MUNU_TENSORS = ("V_qmunu", "W0_qmunu", "V_qmunu_nohead", "W0_qmunu_nohead")
_MULT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*x\s*$", re.IGNORECASE)

#: Provenance header of the centroid tables the downfold writes.
_TABLE_HEADER = "LORRAX ISDF centroid coordinates (fractional crystal units)\n"


class DownfoldResult:
    """Everything the run learned, for the report and for the provenance."""

    def __init__(
        self,
        source_file: str,
        output_file: str,
        mu_large: int,
        mu_small: int,
        n_q: int,
        n_bands: int,
        keep_idx,
        selection: object,
        rank_per_q,
        eps_w: dict | None = None,
        norms: dict | None = None,
        wrote_nohead: tuple = (),
        centroid_file: str = "",
        parent_centroid_file: str = "",
        zeta_file: str = "",
        mode: str = "overlap",
        bse_deck_file: str = "",
        wrote_w0_lr: bool = False,
        wrote_head_wings: bool = False,
        q_storage: str = "ibz",
        kappa_per_q=None,
        window_left: tuple[int, int] = (0, 0),
        window_right: tuple[int, int] = (0, 0),
        n_occ: int = 0,
        nk_tot: int = 0,
        nk_parent: int = 0,
        kgrid: tuple[int, int, int] = (1, 1, 1),
        w0_lr_source: str = "",
        wfn_file: str = "",
        parent_input_file: str = "",
    ):
        self.source_file = source_file
        self.output_file = output_file
        self.mu_large = mu_large
        self.mu_small = mu_small
        self.n_q = n_q
        self.n_bands = n_bands
        self.keep_idx = keep_idx
        self.selection = selection
        self.rank_per_q = rank_per_q
        self.eps_w = {} if eps_w is None else eps_w
        self.norms = {} if norms is None else norms
        self.wrote_nohead = wrote_nohead
        self.centroid_file = centroid_file
        self.parent_centroid_file = parent_centroid_file
        self.zeta_file = zeta_file
        self.mode = mode
        self.bse_deck_file = bse_deck_file
        self.wrote_w0_lr = wrote_w0_lr
        self.wrote_head_wings = wrote_head_wings
        self.q_storage = q_storage
        if kappa_per_q is None:
            _load_deps()
            kappa_per_q = np.empty((0,), dtype=np.float64)
        self.kappa_per_q = kappa_per_q
        self.window_left = window_left
        self.window_right = window_right
        self.n_occ = n_occ
        self.nk_tot = nk_tot
        self.nk_parent = nk_parent
        self.kgrid = kgrid
        self.w0_lr_source = w0_lr_source
        self.wfn_file = wfn_file
        self.parent_input_file = parent_input_file

    def __repr__(self) -> str:
        return (
            f"DownfoldResult(source_file={self.source_file!r}, output_file={self.output_file!r}, "
            f"mu_large={self.mu_large!r}, mu_small={self.mu_small!r}, mode={self.mode!r})"
        )


class _NoStages:
    """No-op stand-in when :func:`run_downfold` runs without a CLI ``StageSequence``."""

    def begin(self, *args, **kwargs) -> None:
        pass

    def result(self, text: str) -> None:
        pass

    def end(self) -> None:
        pass


# ---------------------------------------------------------------------------
# locating the parent bundle & covariance tolerances
# ---------------------------------------------------------------------------

def _safe_delete_written(arr) -> None:
    """Delete a JAX array after ``write_slab`` unless PHDF5 deferred a replicated <= 16 MiB write."""
    _load_deps()
    if not isinstance(arr, jax.Array) or arr.is_deleted():
        return
    sh = getattr(arr, "sharding", None)
    if getattr(sh, "is_fully_replicated", False) and int(arr.nbytes) <= CPU_SCAN_CHUNK_BYTES:
        return
    arr.delete()


def resolve_restart_file(path: str, *, mesh=None, local_only: bool = False) -> str:
    """A run directory or an ``.h5`` -> THE parent restart file (rank-0 stat/glob + broadcast)."""
    def _resolve_local() -> str:
        from file_io.paths import INTERACTIONS_FILENAME, _note_legacy_file
        if os.path.isfile(path):
            return os.path.abspath(path)
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"GATE downfold_source_missing: got: source_restart={path!r}; "
                f"want: an existing GW run directory or tmp/{INTERACTIONS_FILENAME}; "
                "why: source_restart is neither a file nor a directory; "
                "fix: point source_restart at the parent GW run directory or .h5 file."
            )
        canon_cands = [
            p for p in (
                os.path.join(path, "tmp", INTERACTIONS_FILENAME),
                os.path.join(path, INTERACTIONS_FILENAME),
            )
            if os.path.isfile(p)
        ]
        if len(canon_cands) == 1:
            return os.path.abspath(canon_cands[0])
        if len(canon_cands) > 1:
            raise ValueError(
                f"GATE downfold_bundle_ambiguous: got: {len(canon_cands)} bundles under {path} "
                f"({[os.path.basename(c) for c in canon_cands]}); want: a single restart file; "
                "why: multiple bundles exist in one directory; "
                "fix: set source_restart directly to the intended .h5 file."
            )
        cands = sorted(glob.glob(os.path.join(path, "tmp", "isdf_tensors_*.h5")))
        cands += sorted(glob.glob(os.path.join(path, "isdf_tensors_*.h5")))
        if not cands:
            raise FileNotFoundError(
                f"GATE downfold_bundle_missing: got: no {INTERACTIONS_FILENAME} or isdf_tensors_*.h5 under {path}; "
                "want: a finished GW restart bundle; "
                "why: downfold requires parent V_qmunu, W0_qmunu, and psi_parent_y; "
                "fix: run `lorrax gw` in the parent GW directory first "
                f"(GW writes tmp/{INTERACTIONS_FILENAME} automatically by default)."
            )
        if len(cands) > 1:
            raise ValueError(
                f"GATE downfold_bundle_ambiguous: got: {len(cands)} bundles under {path} "
                f"({[os.path.basename(c) for c in cands]}); want: a single restart file; "
                "why: multiple centroid counts exist in one directory; "
                "fix: set source_restart directly to the intended .h5 file."
            )
        _note_legacy_file(os.path.basename(cands[0]), INTERACTIONS_FILENAME)
        return os.path.abspath(cands[0])

    if local_only or (mesh is None and "jax" not in sys.modules):
        return _resolve_local()
    _load_deps()
    return str(rank0_read_payload(
        str(path), stage="downfold.resolve_restart_file", read=_resolve_local, mesh=mesh,
    ))


def _read_recorded_isdf_header_rank0(path: str, *, mesh=None, mesh_xy=None):
    """Read ``isdf_header`` on rank 0 only and broadcast to all ranks (no P-rank MDS storm)."""
    import dataclasses
    _load_deps()
    from file_io.isdf_header import IsdfHeader
    from file_io.restart_bundle import read_recorded_isdf_header

    eff_mesh = mesh if mesh is not None else mesh_xy

    def _read():
        hdr = read_recorded_isdf_header(path)
        return {f.name: getattr(hdr, f.name) for f in dataclasses.fields(IsdfHeader)}

    payload = rank0_read_payload(
        str(path), stage="downfold.read_recorded_isdf_header", read=_read, mesh=eff_mesh,
    )
    return IsdfHeader(**payload)


def _load_centroid_basis_rank0(centroids_file: str, fft_grid, *, sym, mesh=None, mesh_xy=None):
    """Rank-0 centroid text read + broadcast + local orbit-closure check (no P-rank MDS storm)."""
    _load_deps()
    from file_io.centroids import LoadedCentroids, read_centroid_table, rows_to_frac
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    eff_mesh = mesh if mesh is not None else mesh_xy
    box = tuple(int(v) for v in fft_grid)

    def _read():
        c_frac, rows, lat, src_n = read_centroid_table(centroids_file, box)
        return (
            os.path.abspath(centroids_file),
            np.asarray(c_frac, dtype=np.float64),
            np.asarray(rows, dtype=np.int64),
            tuple(int(v) for v in lat),
            int(src_n),
        )

    abs_path, centroids_frac, centroid_indices, lattice, source_n_rmu = rank0_read_payload(
        str(centroids_file), stage="downfold.load_centroid_basis", read=_read, mesh=eff_mesh,
    )
    sym_matrices = np.asarray(sym.sym_matrices)
    n_sym = int(sym_matrices.shape[0])
    translations = np.asarray(sym.translations)
    if (translations.ndim != 2 or translations.shape[1] != 3
            or int(translations.shape[0]) < n_sym):
        raise ValueError(
            "load_centroid_basis: SymMaps translations and spatial symmetry "
            f"rows disagree: sym_matrices={sym_matrices.shape}, "
            f"translations={translations.shape}."
        )
    closure = verify_centroid_orbit_closure(
        rows_to_frac(centroid_indices, lattice),
        sym_matrices,
        tnp=translations[:n_sym],
        tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(lattice))),
    )
    return LoadedCentroids(
        path=abs_path,
        centroids_frac=centroids_frac,
        centroid_indices=centroid_indices,
        lattice=lattice,
        n_rmu=int(centroid_indices.shape[0]),
        source_n_rmu=source_n_rmu,
        closure=closure,
    )


def _can_use_single_face(mesh_xy, ns: int) -> bool:
    """True when 1x ``psi_nmu`` (``psi_mun=None`` / ``left_is_nmu=True``) is legal."""
    return (int(ns) != 4) and (int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"]))


def _downfold_host_budget_per_rank(
    mesh_xy, *, host_fraction: float = 0.50,
) -> tuple[bool, float | None]:
    """Return ``(is_cpu, host_cap_per_rank)`` via a single agreed ``host_bytes_per_process`` query."""
    _load_deps()
    from common.gpu_utils import host_bytes_per_process
    from distrib_la import mesh_platform

    is_cpu = str(mesh_platform(mesh_xy)).upper() == "CPU"
    if is_cpu:
        return True, None
    n_loc = max(1, len(mesh_xy.local_devices))
    raw_cap = float(host_bytes_per_process(fraction=float(host_fraction))) / float(n_loc)
    host_cap = raw_cap if (math.isfinite(raw_cap) and raw_cap < 1e18) else None
    return False, host_cap


def _should_use_disk_q_spill_for_downfold(
    qm_bytes_per_rank: float,
    mesh_xy,
    *,
    live_host_bytes: float = 0.0,
    host_fraction: float = 0.50,
    force: bool | None = None,
    host_budget_bytes: float | None = None,
    is_cpu: bool | None = None,
) -> bool:
    """Decide ``QDiskSpill`` vs ``QHostSpill`` matching ``gw_init`` / ``response_bank`` policy."""
    _load_deps()
    from common.collectives import should_use_disk_q_spill

    if is_cpu is None:
        if force is not None or host_budget_bytes is not None:
            from distrib_la import mesh_platform
            is_cpu = str(mesh_platform(mesh_xy)).upper() == "CPU"
            host_cap = (
                float(host_budget_bytes)
                if (host_budget_bytes is not None and math.isfinite(float(host_budget_bytes)) and float(host_budget_bytes) < 1e18)
                else None
            )
        else:
            is_cpu, host_cap = _downfold_host_budget_per_rank(
                mesh_xy, host_fraction=host_fraction,
            )
    else:
        host_cap = (
            float(host_budget_bytes)
            if (host_budget_bytes is not None and math.isfinite(float(host_budget_bytes)) and float(host_budget_bytes) < 1e18)
            else None
        )
    return bool(should_use_disk_q_spill(
        qm_bytes=float(qm_bytes_per_rank),
        host_budget_bytes=host_cap,
        live_host_bytes=float(live_host_bytes),
        is_cpu=bool(is_cpu),
        force=force,
    ))


def _wedge_q_slots(tables) -> np.ndarray:
    """Full-BZ index of each wedge slot: ``irr_idx == i`` and ``sym_idx == 0``."""
    _load_deps()
    irr = np.asarray(tables.irr_idx_q).astype(np.int64).ravel()
    sym = np.asarray(tables.sym_idx_q).astype(np.int64).ravel()
    n_ibz = int(np.asarray(tables.q_irr_frac).shape[0])
    slots = np.empty(n_ibz, dtype=np.int64)
    for i in range(n_ibz):
        hit = np.flatnonzero((irr == i) & (sym == 0))
        if hit.size != 1:
            raise ValueError(
                f"GATE downfold_wedge_slot: got: wedge slot {i} carried by {hit.size} "
                "full-BZ q with sym_idx == 0; want: exactly 1; "
                "why: wedge restriction must be unambiguous; "
                "fix: regenerate the parent bundle with current gw_jax."
            )
        slots[i] = int(hit[0])
    return slots


CHILD_COVARIANCE_TOL = 1e-9
CHILD_COVARIANCE_KAPPA_EXPONENT = 0.41
CHILD_COVARIANCE_KAPPA_COEFF = 8.3e5
CHILD_COVARIANCE_KAPPA_SAFETY = 4.0
_EPS_MACH = float(sys.float_info.epsilon)


def child_covariance_tol(kappa_eff) -> float:
    """The child-covariance gate's tolerance at THIS run's conditioning."""
    try:
        kap = float(kappa_eff)
    except (TypeError, ValueError):
        kap = float("nan")
    if not math.isfinite(kap) or kap <= 0.0:
        return float(CHILD_COVARIANCE_TOL)
    scaled = (CHILD_COVARIANCE_KAPPA_SAFETY * CHILD_COVARIANCE_KAPPA_COEFF
              * kap ** CHILD_COVARIANCE_KAPPA_EXPONENT * _EPS_MACH)
    return float(max(CHILD_COVARIANCE_TOL, scaled))


def _md5(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


# ---------------------------------------------------------------------------
# On-device cached helpers (zero jit-in-loop, zero ordered_psum)
# ---------------------------------------------------------------------------

def _unlink_staging_rank0(*paths: str) -> None:
    """Best-effort rank-0 unlink of private staging files (no collective, no os.path.exists)."""
    if process_rank() != 0:
        return
    for p in paths:
        if p:
            _unlink_if_present(p)


def _consume_consolidated_orbits(geom: dict, mu_L: int, print_fn):
    """Consume ``QirrTables`` embedded in consolidated ``read_downfold_geometry``."""
    status = geom.get("interaction_orbits_status")
    if status == "full":
        print_fn(
            "  [downfold/star] the parent stores V_qmunu on the FULL BZ, "
            "so it carries no centroid source map and this run's "
            "selection is POINT-GRANULAR: orbit closure is UNMEASURED, "
            "which is an absence and not a pass, and the child cannot be "
            "wedge-stored (there is no wedge in its lineage).  Set the "
            "PARENT run's restart_q_storage = auto to get both."
        )
        return None
    if status == "error":
        print_fn(
            f"  [downfold/star] the parent's q_irr tables could not be read "
            f"({geom.get('interaction_orbits_error')}).  Falling back to a "
            "POINT-GRANULAR selection with closure UNMEASURED — an absence, not a pass."
        )
        return None
    tables = geom.get("interaction_orbits")
    if tables is None:
        return None
    perm = np.asarray(tables.sym_perm)
    if int(perm.shape[1]) < int(mu_L):
        raise ValueError(
            f"downfold: the parent's stored sym_perm describes {int(perm.shape[1])} centroids "
            f"but the bundle declares mu_L={mu_L}.  The table and the tensor are not about the same "
            "centroid set, and selecting orbits against the wrong table would produce a child whose "
            "'orbits' are arbitrary index classes."
        )
    print_fn(
        f"  [downfold/star] parent centroid source map read from its own "
        f"q_irr tables: {int(perm.shape[0])} op rows "
        f"({int(tables.n_sym_spatial)} spatial + TRS) over "
        f"{int(perm.shape[1])} centroids, {int(np.asarray(tables.q_irr_frac).shape[0])} "
        f"of {int(np.asarray(tables.irr_idx_q).shape[0])} q on the wedge."
    )
    return tables


@lru_cache(maxsize=16)
def _slice_band_window_nmu_program(mesh_xy, n_live: int, nb_pad: int):
    """Slice ``(nk_p, nb_all_pad, ns, mu_pad)`` at dynamic ``start`` along band axis 1 and zero-pad to ``nb_pad``."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    n_live_i = int(n_live)
    pad = int(nb_pad) - n_live_i

    def _slice(psi_all, start):
        chunk = jax.lax.dynamic_slice_in_dim(psi_all, start, n_live_i, axis=1)
        if pad > 0:
            chunk = jnp.pad(chunk, ((0, 0), (0, pad), (0, 0), (0, 0)))
        return chunk

    return jax.jit(_slice, out_shardings=out_sh)


@lru_cache(maxsize=16)
def _downfold_zeta_kernels(mesh_xy, mu_L_file: int, scatter_xy: bool = False):
    """Cached on-device sharded ``z_S[q] = conj(T[q]) @ z_L[q]`` and g0 slice kernels.

    Uses ``lxkit.ordered_psum_scatter`` when ``scatter_xy=True`` so ``z_S[q]``
    lands rank-disjoint on ``P(None, ('x', 'y'), None)`` (hitting ``SlabIO``
    ``async_contig=True`` natively), and ``lxkit.ordered_psum`` onto
    ``P(None, 'x', None)`` otherwise.
    """
    _load_deps()
    from jax import lax, shard_map
    from lxkit import ordered_psum, ordered_psum_scatter

    n_mu_l = int(mu_L_file)
    py = int(mesh_xy.shape["y"])
    use_scatter = bool(scatter_xy) and py > 1

    if use_scatter:
        def _contract_local(T_all, q_idx, z_L_q):
            T_q = lax.dynamic_slice_in_dim(T_all, q_idx, 1, axis=0)[0]
            col_idx = lax.axis_index("y") * int(T_q.shape[1]) + jnp.arange(int(T_q.shape[1]))
            T_q = jnp.where(col_idx[None, :] < n_mu_l, T_q, 0)
            part = jnp.conj(T_q) @ z_L_q[0]
            return ordered_psum_scatter(part, "y", scatter_dimension=0, tiled=True)[None]

        out_spec = P(None, ("x", "y"), None)
        g0_spec = P(("x", "y"))
    else:
        def _contract_local(T_all, q_idx, z_L_q):
            # T_all: (n_q_or_1, mu_S_x, mu_L_y), z_L_q: (1, mu_L_y, ngkmax)
            T_q = lax.dynamic_slice_in_dim(T_all, q_idx, 1, axis=0)[0]
            col_idx = lax.axis_index("y") * int(T_q.shape[1]) + jnp.arange(int(T_q.shape[1]))
            T_q = jnp.where(col_idx[None, :] < n_mu_l, T_q, 0)
            part = jnp.conj(T_q) @ z_L_q[0]
            return ordered_psum(part, "y")[None]

        out_spec = P(None, "x", None)
        g0_spec = P("x")

    contract = jax.jit(
        shard_map(
            _contract_local, mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(), P(None, "y", None)),
            out_specs=out_spec, check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, out_spec),
    )

    def _g0_col(z_S_q):
        return z_S_q[0, :, 0]

    g0_slice = jax.jit(_g0_col, out_shardings=NamedSharding(mesh_xy, g0_spec))
    return contract, g0_slice


_ZETA_G_CHUNK_BYTES = PJRT_DOUBLE_BUF_BYTES
_ZETA_G_CHUNK_MAX_BYTES = 1024 * 1024 * 1024
_PSI_WRITE_STRIP_BYTES = PJRT_DOUBLE_BUF_BYTES
_HEAD_WING_FOLD_TOL = 1e-6
_FACE_HERM_REL_TOL = 1e-6


def _effective_zeta_g_chunk_bytes(
    chunk_bytes: int | None = None,
    *,
    room_bytes: float | int | None = None,
) -> int:
    """Scale zeta G-chunk budget in power-of-2 buckets ``[256 MiB, 1 GiB]`` from agreed room."""
    if chunk_bytes is not None:
        return max(1, int(chunk_bytes))
    from lxkit import memory
    return memory.room_cap_bytes(
        0.10, floor=_ZETA_G_CHUNK_BYTES, ceil=_ZETA_G_CHUNK_MAX_BYTES, room_bytes=room_bytes,
    )


def _overlap_psi_band_chunk(nb_win_pad: int, mesh_xy) -> int:
    """Band-chunk width for Stage 3 overlap ``psi^S`` sampling using ``band_divisor = lcm(px, py)``."""
    band_div = max(1, int(math.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))))
    cap = max(band_div, -(-256 // band_div) * band_div)
    return min(cap, max(band_div, int(nb_win_pad)))


@lru_cache(maxsize=16)
def _check_face_finite_herm_program(mesh_xy):
    """Cached on-GPU ``(all_finite_i32, max_herm_err, max_abs)`` on a 2D face ``(1, M, M)``."""
    _load_deps()
    from jax import shard_map
    from common.collectives import to_transpose_partner

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rep = NamedSharding(mesh_xy, P())
    if px == py:
        def _local(a_loc):
            fin_loc = jnp.all(jnp.isfinite(a_loc)).astype(jnp.int32)
            fin = jax.lax.pmin(fin_loc, ("x", "y"))
            max_abs = jax.lax.pmax(jnp.max(jnp.abs(a_loc)), ("x", "y"))
            a_adj = to_transpose_partner(jnp.conj(jnp.swapaxes(a_loc, -1, -2)), px)
            max_herm = jax.lax.pmax(jnp.max(jnp.abs(a_loc - a_adj)), ("x", "y"))
            return fin, max_herm, max_abs

        sm = shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=P(None, "x", "y"),
            out_specs=(P(), P(), P()),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=(rep, rep, rep))

    def _fallback(a):
        fin = jnp.all(jnp.isfinite(a)).astype(jnp.int32)
        max_abs = jnp.max(jnp.abs(a))
        max_herm = jnp.max(jnp.abs(a - jnp.conj(jnp.swapaxes(a, -1, -2))))
        return fin, max_herm, max_abs

    return jax.jit(_fallback, out_shardings=(rep, rep, rep))


@lru_cache(maxsize=16)
def _all_finite_program(mesh_xy, spec):
    """Cached on-GPU ``all(isfinite(x))`` returning a replicated ``int32`` flag."""
    _load_deps()
    from jax import shard_map

    rep = NamedSharding(mesh_xy, P())

    def _local(x):
        fin_loc = jnp.all(jnp.isfinite(x)).astype(jnp.int32)
        return jax.lax.pmin(fin_loc, ("x", "y"))

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=spec,
        out_specs=P(),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=rep)


@lru_cache(maxsize=16)
def _all_finite_accum_program(mesh_xy, spec):
    """Cached on-GPU ``acc & all(isfinite(x))`` returning a replicated ``bool_`` scalar."""
    _load_deps()
    from jax import shard_map

    rep = NamedSharding(mesh_xy, P())

    def _local(x, acc):
        fin_loc = jnp.all(jnp.isfinite(x)).astype(jnp.int32)
        fin_all = jax.lax.pmin(fin_loc, ("x", "y")).astype(jnp.bool_)
        return acc & fin_all

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(spec, P()),
        out_specs=P(),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=rep)


@lru_cache(maxsize=16)
def _head_wing_fold_program(mesh_xy):
    """Cached on-GPU ``L @ W[0] @ R -> (3, 3)`` replicated complex128 (zero gather of W)."""
    _load_deps()
    from jax import shard_map
    from lxkit import ordered_psum

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rep = NamedSharding(mesh_xy, P())
    if px == py:
        def _local(w_xy, l_x, r_y):
            wr_x = ordered_psum(jnp.einsum("mn,nb->mb", w_xy[0], r_y), "y")
            return ordered_psum(jnp.einsum("am,mb->ab", l_x, wr_x), "x")

        sm = shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(None, "x"), P("y", None)),
            out_specs=P(),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=rep)

    def _fallback(w, l_mat, r_mat):
        return jnp.einsum("am,mn,nb->ab", l_mat, w[0], r_mat)

    return jax.jit(_fallback, out_shardings=rep)


@lru_cache(maxsize=16)
def _head_wing_project_and_err_program(mesh_xy):
    """Project ``(L_S, R_S)`` back through ``T_0`` on device: ``(L_proj, R_proj, wing_proj_err)``.

    Computes ``L_proj = L_S @ T_0`` and ``R_proj = T_0^H @ R_S`` without
    gathering ``T_0``, plus ``wing_proj_err = max(||L_proj - L_L||_F / ||L_L||_F,
    ||R_proj - R_L||_F / ||R_L||_F)`` so pre-commit verification can gate BOTH:
    1. Unconditional exact algebraic identity ``L_S W_S(0) R_S == L_proj W_L(0) R_proj``,
    2. Exact-span identity ``L_S W_S(0) R_S == L_L W_L(0) R_L`` whenever ``wing_proj_err <= tol``.
    """
    _load_deps()
    from jax import shard_map
    from common.collectives import to_transpose_partner
    from lxkit import ordered_psum

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rep = NamedSharding(mesh_xy, P())
    if px == py:
        sh_lx = NamedSharding(mesh_xy, P(None, "x"))
        sh_ry = NamedSharding(mesh_xy, P("y", None))

        def _local(t_xy, l_s_x, r_s_y, l_l_x, r_l_y):
            t0 = t_xy[0]
            l_proj_y = ordered_psum(jnp.einsum("as,sl->al", l_s_x, t0), "x")
            l_proj_x = to_transpose_partner(l_proj_y, px)
            r_s_x = to_transpose_partner(r_s_y, px)
            r_proj_y = ordered_psum(jnp.einsum("sl,sa->la", jnp.conj(t0), r_s_x), "x")
            l_diff2 = ordered_psum(jnp.sum(jnp.abs(l_proj_x - l_l_x) ** 2), "x")
            l_ref2 = ordered_psum(jnp.sum(jnp.abs(l_l_x) ** 2), "x")
            r_diff2 = ordered_psum(jnp.sum(jnp.abs(r_proj_y - r_l_y) ** 2), "y")
            r_ref2 = ordered_psum(jnp.sum(jnp.abs(r_l_y) ** 2), "y")
            l_err = jnp.sqrt(l_diff2) / jnp.maximum(jnp.sqrt(l_ref2), 1e-30)
            r_err = jnp.sqrt(r_diff2) / jnp.maximum(jnp.sqrt(r_ref2), 1e-30)
            return l_proj_x, r_proj_y, jnp.maximum(l_err, r_err)

        sm = shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(None, "x"), P("y", None), P(None, "x"), P("y", None)),
            out_specs=(P(None, "x"), P("y", None), P()),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=(sh_lx, sh_ry, rep))

    def _fallback(t_mat, l_s, r_s, l_l, r_l):
        t0 = t_mat[0]
        l_proj = jnp.einsum("as,sl->al", l_s, t0)
        r_proj = jnp.einsum("sl,sa->la", jnp.conj(t0), r_s)
        l_err = jnp.linalg.norm(l_proj - l_l) / jnp.maximum(jnp.linalg.norm(l_l), 1e-30)
        r_err = jnp.linalg.norm(r_proj - r_l) / jnp.maximum(jnp.linalg.norm(r_l), 1e-30)
        return l_proj, r_proj, jnp.maximum(l_err, r_err)

    return jax.jit(_fallback, out_shardings=(rep, rep, rep))


@lru_cache(maxsize=16)
def _zeta_x_to_xy_program(mesh_xy):
    """Zero-collective local slice ``P(None, 'x', None) -> P(None, ('x', 'y'), None)``."""
    _load_deps()
    from jax import shard_map

    py = int(mesh_xy.shape["y"])

    def _local(z_x):
        sub = int(z_x.shape[1]) // py
        return jax.lax.dynamic_slice_in_dim(z_x, jax.lax.axis_index("y") * sub, sub, axis=1)

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=P(None, "x", None),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None)))


@lru_cache(maxsize=16)
def _zeta_canon_to_f_bare_program(mesh_xy, n_L: int, mu_L: int, mu_L_pad: int):
    """On-device ``zeta_canon (1, mu_L_pad, n_L_pad) -> F_bare (1, n_L, mu_L_pad)`` at ``P(None, None, ('x','y'))``."""
    _load_deps()
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    world = px * py
    nl = int(n_L)
    mul = int(mu_L)
    mup = int(mu_L_pad)
    out_spec = P(None, None, ("x", "y")) if (mup % world == 0) else P(None, None, None)
    out_sh = NamedSharding(mesh_xy, out_spec)

    def _go(zeta_canon, inv_sqrt_vol):
        z_live = zeta_canon[:, :, :nl]
        mask = (jnp.arange(mup) < mul)[None, :, None]
        z_masked = jnp.where(mask, z_live, 0)
        return jnp.transpose(z_masked, (0, 2, 1)) * inv_sqrt_vol

    return jax.jit(_go, out_shardings=out_sh)


def _stream_transport_zeta_1q(
    *,
    src_io,
    src_dset: str,
    dst_io,
    dst_dset: str,
    q_src: int,
    q_dst: int,
    T_all,
    q_T_dev,
    mu_L: int,
    mu_L_pad: int,
    mu_S: int,
    ngkmax: int,
    mesh_xy,
    contract_q,
    slice_g0,
    capture_g0: bool = False,
    chunk_bytes: int | None = None,
):
    """Stream 1-q ``zeta_q_G`` transport in bounded ``G``-chunks with 1 device sync per ``q``."""
    _load_deps()
    py = max(1, int(mesh_xy.shape["y"]))
    px = max(1, int(mesh_xy.shape["x"]))
    world = px * py
    mu_S_pad = int(T_all.shape[1])
    eff_chunk_bytes = _effective_zeta_g_chunk_bytes(chunk_bytes)
    # Bound total live per-rank (z_L + z_S) staging <= eff_chunk_bytes (256 MiB .. 1 GiB).
    from runtime.tiles import tile_units
    row_bytes = max(1, (int(mu_L_pad) // py + mu_S_pad // px) * 16)
    g_chunk = tile_units(row_bytes, max(1, int(ngkmax)), cap_bytes=eff_chunk_bytes)
    fin_accum_fn = _all_finite_accum_program(mesh_xy, P(None, "x", None))
    can_split_xy = (py > 1 and mu_S_pad % world == 0)
    to_xy_fn = _zeta_x_to_xy_program(mesh_xy) if can_split_xy else None
    rep = NamedSharding(mesh_xy, P())
    fin_acc = device_put_process_local(np.bool_(True), rep)
    g0_dev = None
    g0_col = None
    try:
        for g0 in range(0, int(ngkmax), g_chunk):
            g_valid = min(g_chunk, int(ngkmax) - g0)
            z_L_chunk = src_io.read_slab(
                src_dset,
                shape=(1, int(mu_L_pad), g_chunk),
                valid_shape=(1, int(mu_L), g_valid),
                dtype=np.complex128,
                offset=(int(q_src), 0, int(g0)),
                mesh=mesh_xy,
                partition_spec=P(None, "y", None),
            )
            z_S_chunk = None
            z_S_write = None
            try:
                z_S_chunk = contract_q(T_all, q_T_dev, z_L_chunk)
                if isinstance(z_L_chunk, jax.Array) and not z_L_chunk.is_deleted():
                    z_L_chunk.delete()
                z_L_chunk = None
                _z_spec = getattr(getattr(z_S_chunk, "sharding", None), "spec", None)
                if _z_spec == P(None, ("x", "y"), None):
                    fin_next = _all_finite_accum_program(mesh_xy, P(None, ("x", "y"), None))(
                        z_S_chunk, fin_acc,
                    )
                else:
                    fin_next = fin_accum_fn(z_S_chunk, fin_acc)
                fin_acc.delete()
                fin_acc = fin_next
                if capture_g0 and g0 == 0:
                    g0_dev = slice_g0(z_S_chunk)
                if _z_spec != P(None, ("x", "y"), None) and to_xy_fn is not None:
                    z_S_write = to_xy_fn(z_S_chunk)
                    z_S_chunk.delete()
                    z_S_chunk = None
                else:
                    z_S_write = z_S_chunk
                    z_S_chunk = None
                use_contig_del = writer_d2h_done_on_submit(dst_io)
                dst_io.write_slab(
                    dst_dset,
                    z_S_write,
                    offset=(int(q_dst), 0, int(g0)),
                    valid_shape=(1, int(mu_S), g_valid),
                    dtype=np.complex128,
                    async_contig=True,
                    overlap=True,
                    delete=use_contig_del,
                )
                if not use_contig_del:
                    dst_io.sync_writes()
                    _safe_delete_written(z_S_write)
                z_S_write = None
            finally:
                if z_L_chunk is not None and isinstance(z_L_chunk, jax.Array) and not z_L_chunk.is_deleted():
                    z_L_chunk.delete()
                if z_S_chunk is not None and isinstance(z_S_chunk, jax.Array) and not z_S_chunk.is_deleted():
                    z_S_chunk.delete()
                if z_S_write is not None and isinstance(z_S_write, jax.Array) and not z_S_write.is_deleted():
                    _safe_delete_written(z_S_write)
        fin_val = bool(np.asarray(jax.device_get(fin_acc)))
        if g0_dev is not None:
            g0_col = np.asarray(gather_to_host(g0_dev))[:int(mu_S)].copy()
        if not fin_val:
            raise ValueError(
                f"GATE downfold_nonfinite: got: non-finite entries in downfolded "
                f"zeta_q_G at q_dst={q_dst}; want: all finite; "
                "why: NaN/Inf in zeta_S would corrupt the child zeta_q.h5; "
                "fix: inspect parent zeta_q.h5 and downfold transfer matrix."
            )
    finally:
        if g0_dev is not None and isinstance(g0_dev, jax.Array) and not g0_dev.is_deleted():
            g0_dev.delete()
        if fin_acc is not None and isinstance(fin_acc, jax.Array) and not fin_acc.is_deleted():
            fin_acc.delete()
    return g0_col


def _pair_density_gram_parent_hoisted(
    psi_left_mun,
    psi_right_nmu,
    window,
    *,
    left_plan,
    right_plan=None,
    kgrid,
    mesh_xy,
    q_rows,
    band_offset: int = 0,
    return_q_host_spill: bool = True,
    psi_left_nmu=None,
    use_disk_spill: bool = False,
    disk_spill_dir: str | None = None,
):
    """Hoisted multi-q ``pair_density_gram_parent`` supporting 1x ``psi_parent`` + ``QHostSpill``/``QDiskSpill``."""
    _load_deps()
    from gw.subtile_stream import is_psi_nmu_sharding
    from isdf.core import c_q_from_psi_sm

    grid = tuple(int(v) for v in kgrid)
    use_left_nmu = (
        psi_left_mun is None
        or psi_left_nmu is not None
        or is_psi_nmu_sharding(psi_left_mun)
    )
    if use_left_nmu:
        left_nmu = (
            psi_left_nmu if psi_left_nmu is not None
            else (psi_right_nmu if psi_left_mun is None else psi_left_mun)
        )
        nb_pad = int(left_nmu.shape[1])
        c_left_mun = None
        c_left_nmu = left_nmu
    else:
        nb_pad = int(psi_left_mun.shape[3])
        c_left_mun = psi_left_mun
        c_left_nmu = None
    off = int(band_offset)
    (bl0, bl1), (br0, br1) = window.left, window.right
    w_right = np.zeros((nb_pad,), dtype=np.float64)
    w_left = np.zeros((nb_pad,), dtype=np.float64)
    r0, r1 = int(br0) - off, int(br1) - off
    l0, l1 = int(bl0) - off, int(bl1) - off
    if not (0 <= r0 < r1 <= nb_pad and 0 <= l0 < l1 <= nb_pad):
        raise ValueError(
            f"_pair_density_gram_parent_hoisted: shifted window left={(l0, l1)}, "
            f"right={(r0, r1)} out of band slice extent {nb_pad} (band_offset={off})")
    w_right[r0:r1] = 1.0
    w_left[l0:l1] = 1.0
    return c_q_from_psi_sm(
        c_left_mun,
        psi_nmu_parent=c_left_nmu,
        psi_right_nmu_parent=psi_right_nmu,
        weight_l=w_right,
        weight_r=w_left,
        k_unfold_plan=left_plan,
        right_plan=right_plan,
        kgrid=grid,
        mesh_xy=mesh_xy,
        q_rows=q_rows,
        q_order=negate_q_index(grid),
        equal_windows=window.symmetric,
        return_q_host_spill=bool(return_q_host_spill),
        use_disk_spill=bool(use_disk_spill),
        disk_spill_dir=disk_spill_dir,
    )


@lru_cache(maxsize=16)
def _lr_dress_1q_kernels(mesh_xy):
    """2D-sharded 1-q Woodbury dressing using ``lxkit.ordered_psum`` (native hardware all-reduce)."""
    _load_deps()
    from jax import shard_map
    from lxkit import ordered_psum

    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])

    def _fchi_local(f_y, mat_xy, pref):
        part = jnp.einsum("qam,qmn->qan", f_y, mat_xy)
        return pref * ordered_psum(part, "x")

    f_times_m = jax.jit(
        shard_map(
            _fchi_local, mesh=mesh_xy,
            in_specs=(P(None, None, "x"), P(None, "x", "y"), P()),
            out_specs=P(None, None, "y"), check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, P(None, None, "y")),
    )

    def _chifh_local(mat_xy, f_y, pref):
        part = jnp.einsum("qmn,qan->qma", mat_xy, jnp.conj(f_y))
        return pref * ordered_psum(part, "y")

    m_times_fh = jax.jit(
        shard_map(
            _chifh_local, mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(None, None, "y"), P()),
            out_specs=P(None, "x", None), check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, P(None, "x", None)),
    )

    def _to_x_from_y_local(f_y):
        from common.collectives import to_transpose_partner
        return to_transpose_partner(f_y, px)

    y_to_x = (
        jax.jit(
            shard_map(
                _to_x_from_y_local, mesh=mesh_xy,
                in_specs=P(None, None, "y"),
                out_specs=P(None, None, "x"), check_vma=False,
            ),
            out_shardings=NamedSharding(mesh_xy, P(None, None, "x")),
        )
        if px == py else None
    )

    def _solve_local(f_x, chifh_x, fchiw_x, v_rep):
        G_x = f_x + fchiw_x
        Q = ordered_psum(jnp.einsum("qam,qmb->qab", G_x, chifh_x), "x")
        A = jnp.eye(Q.shape[-1], dtype=Q.dtype)[None] + Q * v_rep[:, None, :]
        Ft_x = jnp.linalg.solve(A, G_x)
        P_mat = jnp.linalg.solve(A, Q)
        P_mat = 0.5 * (P_mat + jnp.conj(jnp.swapaxes(P_mat, -1, -2)))
        sub = int(Ft_x.shape[2]) // py
        Ft_xy = jax.lax.dynamic_slice_in_dim(
            Ft_x, jax.lax.axis_index("y") * sub, sub, axis=2)
        return Ft_xy, P_mat

    solve_woodbury = jax.jit(
        shard_map(
            _solve_local, mesh=mesh_xy,
            in_specs=(P(None, None, "x"), P(None, "x", None), P(None, None, "x"), P()),
            out_specs=(P(None, None, ("x", "y")), P()),
            check_vma=False,
        ),
        out_shardings=(NamedSharding(mesh_xy, P(None, None, ("x", "y"))), NamedSharding(mesh_xy, P())),
    )
    return f_times_m, m_times_fh, y_to_x, solve_woodbury


def dress_w0_lr_q_slice(F_q, chi0_q, W0_q, v_q, pref: float, mesh_xy):
    """Compute dressed ``(Ft_q, P_q)`` for 1 q-slice using standard ``jax.lax.psum``.

    Parameters
    ----------
    F_q : (1, n_L, mu_pad) complex128
        Bare channel rows ``zeta_q(mu, G_a) / sqrt(Omega)``.
    chi0_q, W0_q : (1, mu_pad, mu_pad) complex128 at ``P(None, 'x', 'y')``
    v_q : (1, n_L) float64
    pref : float
        Dyson prefactor ``_w_solve_pref_scalar(meta)`` (``W = (1 - pref * V chi0)^-1 V``).

    Returns ``(Ft_q at P(None, None, ('x', 'y')), P_q host (1, n_L, n_L))``.
    """
    _load_deps()
    from distrib_la import ensure_sharding

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    mu_pad = int(W0_q.shape[-1])
    rep = NamedSharding(mesh_xy, P())
    v_dev = device_put_process_local(np.asarray(v_q, dtype=np.float64).reshape(1, -1), rep)
    pref_dev = device_put_process_local(np.float64(pref), rep)
    pref1_dev = device_put_process_local(np.float64(1.0), rep)

    if px == py and mu_pad % (px * py) == 0:
        f_times_m, m_times_fh, y_to_x, solve_woodbury = _lr_dress_1q_kernels(mesh_xy)
        face = NamedSharding(mesh_xy, P(None, "x", "y"))
        f_x = ensure_sharding(F_q, NamedSharding(mesh_xy, P(None, None, "x")))
        f_y = ensure_sharding(F_q, NamedSharding(mesh_xy, P(None, None, "y")))
        chi_xy = ensure_sharding(chi0_q, face)
        w_xy = ensure_sharding(W0_q, face)
        fchi_y = f_times_m(f_x, chi_xy, pref_dev)
        chifh_x = m_times_fh(chi_xy, f_y, pref_dev)
        fchi_x = y_to_x(fchi_y)
        fchiw_y = f_times_m(fchi_x, w_xy, pref1_dev)
        fchiw_x = y_to_x(fchiw_y)
        Ft_xy, P_dev = solve_woodbury(f_x, chifh_x, fchiw_x, v_dev)
        P_host = np.asarray(gather_to_host(P_dev), dtype=np.complex128)
        return Ft_xy, P_host

    # Non-square or non-divisible fallback (small toy grids)
    if int(mesh_xy.size) > 1 and 16 * int(mu_pad) * int(mu_pad) > (256 << 20):
        raise RuntimeError(
            f"GATE downfold_replicated_fallback_oom: dress_w0_lr_q_slice refused "
            f"replicated O(mu^2) gather on {px}x{py} mesh (mu_pad={mu_pad}, "
            f"single matrix {16 * int(mu_pad) * int(mu_pad) / (1 << 20):.1f} MiB > 256 MiB); "
            "use a square mesh with mu_pad divisible by px*py."
        )
    from gw.lr_channels import dress as _dress
    F_h = np.asarray(gather_to_host(F_q), dtype=np.complex128)
    chi_h = np.asarray(gather_to_host(chi0_q), dtype=np.complex128)
    W_h = np.asarray(gather_to_host(W0_q), dtype=np.complex128)
    Fchi = float(pref) * (F_h @ chi_h)
    chiFh = float(pref) * (chi_h @ np.conj(np.swapaxes(F_h, -1, -2)))
    FchiW = Fchi @ W_h
    Ft_h, P_h = _dress(jnp.asarray(F_h), jnp.asarray(Fchi), jnp.asarray(chiFh),
                       jnp.asarray(FchiW), jnp.asarray(np.asarray(v_q, dtype=np.float64).reshape(1, -1)))
    sh_out = NamedSharding(mesh_xy, P(None, None, ("x", "y") if mu_pad % (px * py) == 0 else None))
    return device_put_process_local(np.asarray(Ft_h, dtype=np.complex128), sh_out), np.asarray(P_h, dtype=np.complex128)




#: Threshold above which ``mu_small = auto`` warns about downstream fine-grid BSE W_R HBM.
AUTO_MU_SMALL_BSE_WARN_THRESHOLD = 10_000


def _warn_if_auto_mu_small_large(
    n_mu_pred: int,
    n_ranks: int,
    *,
    threshold: int = AUTO_MU_SMALL_BSE_WARN_THRESHOLD,
    ref_fine_nk: int = 400,
) -> bool:
    """Log an actionable OOM-risk warning when ``mu_small = auto`` predicts huge ``N_mu_df``.

    Returns ``True`` iff the warning was emitted.
    """
    n_mu = int(n_mu_pred)
    ranks = max(1, int(n_ranks))
    if n_mu <= int(threshold):
        return False
    w_r_fine_bytes = 8.0 * float(n_mu) * float(n_mu) * float(ref_fine_nk) / float(ranks)
    w_r_fine_gb = w_r_fine_bytes / 1e9
    log.warning(
        f"mu_small = auto predicted N_mu_df={n_mu} (> {int(threshold)}); "
        f"a 20x20x1 fine-grid BSE W_R_fine (float64, {int(ref_fine_nk)} k-pts) would require "
        f"{w_r_fine_gb:.1f} GB/rank at P={ranks} "
        f"(8 * {n_mu}^2 * {int(ref_fine_nk)} / {ranks} bytes), which risks OOM in fine-grid BSE. "
        "Set an explicit mu_small (e.g. 16x, 24x, or an integer <= 8192) or raise "
        "downfold_tolerance_mev / P.",
        extra=message(
            "downfold_auto_mu_small_bse_oom_risk",
            found=(
                "mu_small=auto predicted N_mu_df",
                f"{n_mu} (W_R_fine@20x20x1 ~ {w_r_fine_gb:.1f} GB/rank at P={ranks})",
            ),
            needs=(
                f"N_mu_df <= {int(threshold)} (or larger P) so fine-grid BSE W_R_fine "
                "fits comfortably in device HBM"
            ),
            fix="set explicit mu_small (e.g. 16x, 24x, or an integer) or raise downfold_tolerance_mev / P",
        ),
    )
    return True


# ---------------------------------------------------------------------------
# Narrow fit-window WFN.h5 host-RAM cache (eliminates 3x duplicate WFN reads)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _band_to_g_sharded(mesh_xy, ngk_pad: int):
    """Cached JIT: ``P(None, ('x','y'), None, None)`` -> ``P(None, None, None, ('x','y'))``."""
    import lxkit
    _load_deps()
    from jax import shard_map

    ngk_p = int(ngk_pad)

    def _local(psi_b):
        pad_g = ngk_p - int(psi_b.shape[3])
        if pad_g > 0:
            psi_b = jnp.pad(psi_b, ((0, 0), (0, 0), (0, 0), (0, pad_g)))
        return lxkit.all_to_all(
            psi_b, ("x", "y"), split_axis=3, concat_axis=1, tiled=True
        )

    return jax.jit(
        shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=P(None, ("x", "y"), None, None),
            out_specs=P(None, None, None, ("x", "y")),
            check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, P(None, None, None, ("x", "y"))),
    )


@lru_cache(maxsize=16)
def _g_to_band_sharded(mesh_xy, ngkmax: int):
    """Cached JIT: ``P(None, None, None, ('x','y'))`` -> ``P(None, ('x','y'), None, None)``."""
    import lxkit
    _load_deps()
    from jax import shard_map

    ngk_m = int(ngkmax)

    def _local(psi_g):
        psi_b = lxkit.all_to_all(
            psi_g, ("x", "y"), split_axis=1, concat_axis=3, tiled=True
        )
        return psi_b[:, :, :, :ngk_m]

    return jax.jit(
        shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=P(None, None, None, ("x", "y")),
            out_specs=P(None, ("x", "y"), None, None),
            check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)),
    )


@lru_cache(maxsize=16)
def _concat_k_band_sharded(mesh_xy):
    """Cached JIT: concatenate single-k band-sharded slices along k-axis 0."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))

    @partial(jax.jit, out_shardings=out_sh)
    def _concat(parts):
        return jnp.concatenate(parts, axis=0)

    return _concat


@lru_cache(maxsize=16)
def _concat_b_band_sharded(mesh_xy):
    """Cached JIT: concatenate band-sharded strips along band-axis 1."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))

    @partial(jax.jit, out_shardings=out_sh)
    def _concat(parts):
        return jnp.concatenate(parts, axis=1)

    return _concat


@lru_cache(maxsize=16)
def _zeros_band_sharded(mesh_xy, nk: int, nb_pad: int, ns: int, ngkmax: int):
    """Cached JIT: allocate zero-initialized ``(nk, nb_pad, ns, ngkmax)`` at ``P(None, ('x','y'), None, None)``."""
    _load_deps()
    from jax import shard_map

    nb_loc = int(nb_pad) // int(mesh_xy.size)
    nk_i, ns_i, ngk_i = int(nk), int(ns), int(ngkmax)
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))

    def _local():
        return jnp.zeros((nk_i, nb_loc, ns_i, ngk_i), dtype=jnp.complex128)

    return jax.jit(
        shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=(),
            out_specs=P(None, ("x", "y"), None, None),
            check_vma=False,
        ),
        out_shardings=out_sh,
    )


@lru_cache(maxsize=16)
def _scatter_axis_band_sharded(mesh_xy, axis: int):
    """Cached JIT: rank-local in-place scatter along local ``axis`` (0=k, 1=local-band) donating ``out``."""
    _load_deps()
    from jax import shard_map

    ax = int(axis)
    spec = P(None, ("x", "y"), None, None)
    out_sh = NamedSharding(mesh_xy, spec)

    def _local(out, strip, off):
        return jax.lax.dynamic_update_slice_in_dim(out, strip, off, axis=ax)

    return jax.jit(
        shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=(spec, spec, P()),
            out_specs=spec,
            check_vma=False,
        ),
        out_shardings=out_sh,
        donate_argnums=(0,),
    )


@contextlib.contextmanager
def _cached_wfn_window(
    wfn,
    mesh_xy,
    band_range: tuple[int, int],
    *,
    max_host_fraction: float = 0.25,
    max_h2d_strip_bytes: int = 256 << 20,
    bispinor: bool = False,
):
    """Temporarily cache a narrow ``WFN.h5`` band window in G-sharded host RAM.

    During ``mode = "overlap"`` downfold with freshly generated small centroids,
    three stages otherwise read the exact same narrow fit-window bands from
    ``WFN.h5`` back-to-back: ``build_feature_metric_diagonal`` (``metric.load``),
    ``prune_candidates_by_sketch`` (``left.load``), and ``load_parent_psi_G``
    (``sample_psi_small``).  Storing the raw IBZ window G-sharded across ranks
    on ``P(None, None, None, ('x','y'))`` keeps per-process host RAM small
    (``O(nk_ibz * nb_win * ns * ngkmax / P)``), serves arbitrary band-chunk
    widths and k-slices bit-exact via one ``all_to_all`` (plus public
    ``wfn.unfold_parent_to_full_k`` when full-BZ unfolding is requested), and
    falls back seamlessly to streaming when the window exceeds
    ``max_host_fraction`` of available host RAM or when bispinor (``ns == 4``)
    lifting is active.
    """
    _load_deps()
    from common.gpu_utils import host_bytes_per_process
    from runtime.padding import padded_axis
    from wfn_loader import IBZRows

    cache_lo = max(0, int(band_range[0]))
    cache_hi = min(int(wfn.nbands), int(band_range[1]))
    nb_cache = cache_hi - cache_lo
    nk_raw = int(wfn.nkpts)
    ns = int(wfn.nspinor)
    ngkmax = int(wfn.ngkmax)
    p_size = int(mesh_xy.size)
    if nb_cache <= 0 or nk_raw <= 0 or ngkmax <= 0 or ns == 4 or bool(bispinor):
        yield False
        return

    ngk_pad = int(padded_axis(ngkmax, p_size, name="downfold.wfn_cache_g").carrier)
    ngk_loc = ngk_pad // p_size
    g_sharding = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))
    local_devs = tuple(
        getattr(g_sharding, "_addressable_device_assignment", None)
        or [d for d in mesh_xy.devices.flat if d.process_index == jax.process_index()]
    )
    n_loc = max(1, len(local_devs))
    cache_bytes = n_loc * nk_raw * nb_cache * ns * ngk_loc * 16
    # host_bytes_per_process is already process-agreed via all_gather_processes.
    host_cap = int(host_bytes_per_process(float(max_host_fraction)))
    if cache_bytes > host_cap:
        log.info(
            f"  [downfold/wfn-cache] skipping host cache for bands [{cache_lo}:{cache_hi}) "
            f"({cache_bytes / 1e9:.2f} GB/proc > {host_cap / 1e9:.2f} GB "
            f"[{int(round(100.0 * float(max_host_fraction)))}% host cap]); streaming WFN.h5"
        )
        yield False
        return

    wfn.adopt_mesh(mesh_xy)
    orig_load = wfn.load
    had_instance_load = "load" in getattr(wfn, "__dict__", {})
    prev_instance_load = wfn.__dict__.get("load") if had_instance_load else None
    band_spec = P(None, ("x", "y"), None, None)

    host_shards = {
        dev: np.empty((nk_raw, nb_cache, ns, ngk_loc), dtype=np.complex128)
        for dev in local_devs
    }
    from common.collectives import PINNED_BURST_FLUSH_BYTES

    ngk_proc = n_loc * ngk_loc
    strip_cap = max(1, min(int(PINNED_BURST_FLUSH_BYTES), int(max_h2d_strip_bytes), 256 << 20))
    bytes_per_band = max(1, nk_raw * ns * ngk_proc * 16)
    max_bands = max(p_size, strip_cap // bytes_per_band)
    chunk_b = min(nb_cache, max(p_size, (max_bands // p_size) * p_size))
    # Match _serve_ibz: chunk over k whenever the populate per-process transfer
    # would exceed strip_cap on nk_raw * chunk_b * ns * ngk_proc * 16.
    if nk_raw > 1 and (nk_raw * chunk_b * ns * ngk_proc * 16) > strip_cap:
        chunk_b = min(nb_cache, p_size)
        bytes_per_k_chunk = max(1, chunk_b * ns * ngk_proc * 16)
        k_step = max(1, strip_cap // bytes_per_k_chunk)
    else:
        k_step = nk_raw

    b2g = _band_to_g_sharded(mesh_xy, ngk_pad)
    g2b = _g_to_band_sharded(mesh_xy, ngkmax)
    rep_sh_c = NamedSharding(mesh_xy, P())
    scatter_k = _scatter_axis_band_sharded(mesh_xy, 0)
    scatter_b = _scatter_axis_band_sharded(mesh_xy, 1)

    try:
        with timing.section(
            "downfold.wfn_window_cache", announce=True,
            label=f"cache WFN bands [{cache_lo}:{cache_hi}) in host RAM",
        ):
            for lo in range(cache_lo, cache_hi, chunk_b):
                hi = min(lo + chunk_b, cache_hi)
                if k_step >= nk_raw:
                    k_batches = [(0, nk_raw, "ibz")]
                else:
                    k_batches = [
                        (
                            k0,
                            min(k0 + k_step, nk_raw),
                            IBZRows(np.arange(k0, min(k0 + k_step, nk_raw), dtype=np.int64)),
                        )
                        for k0 in range(0, nk_raw, k_step)
                    ]
                for k0, k1, k_arg in k_batches:
                    psi_b = orig_load(
                        bands=(lo, hi), k=k_arg, sharding=band_spec, bispinor=False,
                    )
                    try:
                        psi_g = b2g(psi_b)
                    finally:
                        psi_b.delete()
                    try:
                        for sh in psi_g.addressable_shards:
                            host_shards[sh.device][k0:k1, lo - cache_lo:hi - cache_lo, :, :] = (
                                np.asarray(sh.data)[:, :hi - lo, :, :]
                            )
                    finally:
                        psi_g.delete()
        log.info(
            f"  [downfold/wfn-cache] cached bands [{cache_lo}:{cache_hi}) "
            f"({nb_cache} bands x {nk_raw} IBZ k, {cache_bytes / 1e9:.2f} GB/proc, "
            f"cap {host_cap / 1e9:.2f} GB) in G-sharded host RAM"
        )

        def _serve_ibz(
            ibz_rows: np.ndarray, b_lo: int, b_hi: int, *, pad_to: int | None = None
        ) -> jax.Array:
            nb_logical = b_hi - b_lo
            raw_target = max(nb_logical, int(pad_to)) if pad_to is not None else nb_logical
            nb_padded = int(
                padded_axis(raw_target, p_size, name="downfold.wfn_cache_b").carrier
            )
            nk_req = int(ibz_rows.size)
            strip_limit = strip_cap
            # Respect <= 256 MiB/device (== per-rank on 1-GPU/rank) PJRT pinned-pool H2D strip invariant.
            bytes_per_k_pband = max(1, p_size * ns * ngk_loc * 16)
            if nk_req > 1 and nk_req * bytes_per_k_pband > strip_limit:
                k_step_s = max(1, strip_limit // bytes_per_k_pband)
                out = _zeros_band_sharded(mesh_xy, nk_req, nb_padded, ns, ngkmax)()
                try:
                    for k0 in range(0, nk_req, k_step_s):
                        k_part = _serve_ibz(ibz_rows[k0:k0 + k_step_s], b_lo, b_hi, pad_to=pad_to)
                        try:
                            out = scatter_k(
                                out, k_part, device_put_process_local(np.int32(k0), rep_sh_c)
                            )
                        finally:
                            k_part.delete()
                except Exception:
                    if not out.is_deleted():
                        out.delete()
                    raise
                return out

            bytes_per_band_req = max(1, nk_req * ns * ngk_loc * 16)
            max_strip_b = strip_limit // bytes_per_band_req
            strip_b = max(p_size, (max_strip_b // p_size) * p_size)

            if nb_padded <= strip_b:
                local_pairs = []
                rel_base = b_lo - cache_lo
                for dev in local_devs:
                    if nb_logical == nb_padded:
                        buf = np.ascontiguousarray(
                            host_shards[dev][ibz_rows, rel_base:rel_base + nb_padded, :, :]
                        )
                    else:
                        buf = np.zeros(
                            (nk_req, nb_padded, ns, ngk_loc), dtype=np.complex128
                        )
                        if nb_logical > 0:
                            buf[:, :nb_logical, :, :] = host_shards[dev][
                                ibz_rows, rel_base:rel_base + nb_logical, :, :
                            ]
                    local_pairs.append((dev, buf))
                psi_g = put_local_device_shards(
                    (nk_req, nb_padded, ns, ngk_pad), g_sharding, local_pairs
                )
                psi_b = g2b(psi_g)
                psi_g.delete()
                return psi_b

            # Pre-allocate the sharded target buffer once and scatter each rank-aligned
            # local band strip in-place via donated dynamic_update_slice (1x peak HBM).
            nb_loc = nb_padded // p_size
            w_loc_max = max(1, strip_b // p_size)
            out = _zeros_band_sharded(mesh_xy, nk_req, nb_padded, ns, ngkmax)()
            try:
                for l0 in range(0, nb_loc, w_loc_max):
                    l1 = min(l0 + w_loc_max, nb_loc)
                    w_loc = l1 - l0
                    w_strip = p_size * w_loc
                    local_pairs = []
                    for dev in local_devs:
                        buf = np.zeros(
                            (nk_req, p_size, w_loc, ns, ngk_loc), dtype=np.complex128
                        )
                        src_dev = host_shards[dev]
                        for r in range(p_size):
                            g_lo = r * nb_loc + l0
                            n_phys = min(w_loc, max(0, nb_logical - g_lo))
                            if n_phys > 0:
                                rel0 = (b_lo - cache_lo) + g_lo
                                buf[:, r, :n_phys, :, :] = src_dev[
                                    ibz_rows, rel0:rel0 + n_phys, :, :
                                ]
                        local_pairs.append((dev, buf.reshape(nk_req, w_strip, ns, ngk_loc)))
                    psi_g = put_local_device_shards(
                        (nk_req, w_strip, ns, ngk_pad), g_sharding, local_pairs
                    )
                    psi_b = g2b(psi_g)
                    psi_g.delete()
                    try:
                        out = scatter_b(
                            out, psi_b, device_put_process_local(np.int32(l0), rep_sh_c)
                        )
                    finally:
                        psi_b.delete()
            except Exception:
                if not out.is_deleted():
                    out.delete()
                raise
            return out

        def _cached_load(
            *,
            bands: tuple[int, int],
            k="full_bz",
            sharding=None,
            bispinor: bool = False,
            bispinor_lift: str | None = None,
            pad_to: int | None = None,
            **extra_kw,
        ) -> jax.Array:
            b_lo, b_hi = int(bands[0]), int(bands[1])
            _fall_kw = dict(
                bands=bands, k=k, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift,
                **({"pad_to": pad_to} if pad_to is not None else {}),
                **extra_kw,
            )
            if (
                bispinor
                or bool(extra_kw)
                or not (cache_lo <= b_lo < b_hi <= cache_hi)
                or sharding != band_spec
            ):
                return orig_load(**_fall_kw)
            if isinstance(k, IBZRows):
                ibz_rows = np.asarray(k.rows, dtype=np.int64)
                return _serve_ibz(ibz_rows, b_lo, b_hi, pad_to=pad_to)
            if isinstance(k, str) and k == "ibz":
                return _serve_ibz(np.arange(nk_raw, dtype=np.int64), b_lo, b_hi, pad_to=pad_to)

            # Full-BZ unfold path via WfnLoader's public star-group + unfold API.
            if isinstance(k, str):
                if k != "full_bz":
                    return orig_load(**_fall_kw)
                full_k_req = None
                req_list = list(range(int(wfn.symmetry().nk_tot)))
            else:
                full_k_req = np.asarray(k, dtype=np.int64)
                req_list = [int(v) for v in full_k_req.tolist()]
            if not req_list:
                return orig_load(**_fall_kw)
            try:
                groups = wfn.full_k_parent_groups(full_k_req)
            except ValueError:
                return orig_load(**_fall_kw)
            pos_of = {fk: idx for idx, fk in enumerate(req_list)}
            slots: list[jax.Array | None] = [None] * len(req_list)
            try:
                for parent, children in groups:
                    parent_psi = _serve_ibz(
                        np.asarray([int(parent)], dtype=np.int64),
                        b_lo, b_hi, pad_to=pad_to,
                    )
                    try:
                        for fk in children:
                            fk_i = int(fk)
                            slots[pos_of[fk_i]] = wfn.unfold_parent_to_full_k(
                                parent_psi, parent=int(parent), full_k=fk_i, bispinor=False,
                            )
                    finally:
                        parent_psi.delete()
                if len(slots) == 1:
                    return slots[0]
                out = _concat_k_band_sharded(mesh_xy)(tuple(slots))
            except BaseException:
                for s in slots:
                    if isinstance(s, jax.Array) and not s.is_deleted():
                        s.delete()
                raise
            for s in slots:
                if isinstance(s, jax.Array) and not s.is_deleted():
                    s.delete()
            return out

        wfn.load = _cached_load
        yield True
    finally:
        if had_instance_load:
            wfn.load = prev_instance_load
        elif "load" in getattr(wfn, "__dict__", {}):
            delattr(wfn, "load")
        host_shards.clear()


# ---------------------------------------------------------------------------
# QSGW rotated-orbital support for mode = "overlap" (and rotated-parent CUR)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _rotate_psi_g_chunk_program(mesh_xy, nb_out_pad: int):
    """Accumulate ``acc += sum_m c_chunk[:, m] U_chunk[:, m, :]`` at ``P(None, ('x','y'), None, None)``."""
    _load_deps()
    from jax import shard_map

    p_world = int(mesh_xy.size)
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))

    def _local(acc_loc, c_loc, u_loc):
        from lxkit import ordered_psum_scatter
        part = jnp.einsum("kmsg,kmn->knsg", c_loc, u_loc, optimize=True)
        if p_world > 1:
            delta = ordered_psum_scatter(part, ("x", "y"), scatter_dimension=1, tiled=True)
        else:
            delta = part
        return acc_loc + delta

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, ("x", "y"), None, None),
            P(None, ("x", "y"), None, None),
            P(None, ("x", "y"), None),
        ),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=out_sh, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _rotate_psi_nmu_chunk_program(mesh_xy, nb_win_pad: int):
    """Accumulate ``acc += sum_m psi_chunk[:, m] U_chunk[:, m, :]`` at ``P(None, 'x', None, 'y')``."""
    _load_deps()
    from jax import shard_map

    px = int(mesh_xy.shape["x"])
    out_sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))

    def _local(acc_loc, psi_loc, u_loc):
        from lxkit import ordered_psum_scatter
        part = jnp.einsum("kmsu,kmn->knsu", psi_loc, u_loc, optimize=True)
        if px > 1:
            delta = ordered_psum_scatter(part, "x", scatter_dimension=1, tiled=True)
        else:
            delta = part
        return acc_loc + delta

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, "x", None, "y"),
            P(None, "x", None, "y"),
            P(None, "x", None),
        ),
        out_specs=P(None, "x", None, "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=out_sh, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _zeros_psi_nmu_program(mesh_xy, nk: int, nb_pad: int, ns: int, mu_pad: int):
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))

    @partial(jax.jit, out_shardings=out_sh)
    def _zeros():
        return jnp.zeros((int(nk), int(nb_pad), int(ns), int(mu_pad)), dtype=jnp.complex128)

    return _zeros


@lru_cache(maxsize=16)
def _reshard_4d_program(mesh_xy, spec: P):
    _load_deps()
    out_sh = NamedSharding(mesh_xy, spec)

    @partial(jax.jit, out_shardings=out_sh)
    def _go(x):
        return jax.lax.with_sharding_constraint(x, out_sh)

    return _go


def _resolve_downfold_qp_rotations_path(
    cfg,
    src: str,
    *,
    is_parent_qp_rotated: bool,
    wfn_is_matched_qp: bool,
    mesh_xy,
    parent_is_qsgw: bool = False,
) -> str:
    """Resolve an authenticated ``sigma_mnk.h5`` (/qp_rotations) or legacy rotations file.

    * Explicit ``cfg.qp_rotations_file`` is always honoured (and refuses if lacking
      ``/qp_rotations``).
    * When the parent bundle carries ``qp_wfn_stamp`` OR comes from a QSGW run
      (``calculation = "qsgw"``) and the open WFN is DFT (not ``WFN_qp.h5``),
      probes the parent run directory via
      :func:`file_io.paths.resolve_qp_rotations_path` + :func:`file_io.qp_wfn.has_qp_rotations`.
    * Never silently auto-loads rotations for a plain G0W0 DFT parent bundle.
    """
    from file_io.paths import resolve_qp_rotations_path
    from file_io.qp_wfn import has_qp_rotations

    explicit = str(getattr(cfg, "qp_rotations_file", "") or "").strip()
    if explicit:
        abs_p = os.path.abspath(explicit)
        if not has_qp_rotations(abs_p, mesh=mesh_xy):
            raise ValueError(
                f"GATE downfold_qp_rotations_missing: got: qp_rotations_file={abs_p!r} "
                "does not contain a committed /qp_rotations/U_mnk (or legacy /U_mnk) dataset; "
                "want: a committed QSGW sigma_mnk.h5 or qp_wfn_rotations.h5 file; "
                "why: rotated-orbital downfolding requires unitary U_mnk matrices; "
                "fix: point qp_rotations_file at the parent QSGW sigma_mnk.h5."
            )
        return abs_p

    if (is_parent_qp_rotated or parent_is_qsgw) and not wfn_is_matched_qp:
        src_dir = os.path.dirname(os.path.abspath(src))
        parent_run_dir = (
            os.path.dirname(src_dir) if os.path.basename(src_dir) == "tmp" else src_dir
        )
        cand = str(resolve_qp_rotations_path(parent_run_dir))
        if has_qp_rotations(cand, mesh=mesh_xy):
            return os.path.abspath(cand)
    return ""


def _load_downfold_qp_rotation(
    rot_path: str,
    *,
    wfn,
    parent_k_rows: np.ndarray,
    parent_k_frac: np.ndarray,
    full_k_frac: np.ndarray,
    kgrid: tuple[int, int, int],
    b_lo: int,
    b_hi: int,
    qp_wfn_stamp: dict | None,
    mesh_xy,
) -> dict:
    """Authenticate and load ``U_mnk`` columns for ``[b_lo, b_hi)`` on WFN and parent k-rows."""
    _load_deps()
    from file_io.qp_wfn import (
        QP_WFN_UNITARITY_TOL,
        QPRotationsSlabSource,
        authenticate_qp_rotations_source_wfn,
    )
    from file_io.restart_bundle import read_kirr_to_kfull, read_qp_rotations_header

    header = read_qp_rotations_header(rot_path, mesh=mesh_xy)
    authenticate_qp_rotations_source_wfn(header, wfn, artifact_path=rot_path, mesh=mesh_xy)

    rot_kgrid = tuple(int(v) for v in np.asarray(header["kgrid"], dtype=np.int64).tolist())
    if rot_kgrid != tuple(int(v) for v in kgrid):
        raise ValueError(
            f"GATE downfold_qp_rotations_kgrid: got: {rot_path} kgrid={rot_kgrid} "
            f"!= parent kgrid={tuple(int(v) for v in kgrid)}; want: matching k-grid; "
            "why: U_mnk k-rows must align with the parent bundle; "
            "fix: point qp_rotations_file at the sigma_mnk.h5 from this parent run."
        )
    q0, q1 = (int(x) for x in np.asarray(header["band_range"]).tolist())
    nb_rot = q1 - q0
    if not (q0 <= int(b_lo) < int(b_hi) <= q1):
        raise ValueError(
            f"GATE downfold_qp_window_outside_block: got: downfold window [{b_lo}, {b_hi}) "
            f"outside QP rotation block [{q0}, {q1}) in {rot_path}; "
            f"want: {q0} <= b_lo < b_hi <= {q1}; "
            "why: outside the rotated Σ block there are no QP states; "
            "fix: narrow the downfold band window inside [{q0}, {q1})."
        )
    if isinstance(qp_wfn_stamp, dict):
        st_lo = qp_wfn_stamp.get("band_start")
        st_hi = qp_wfn_stamp.get("band_stop")
        if st_lo is not None and st_hi is not None and (int(st_lo), int(st_hi)) != (q0, q1):
            raise ValueError(
                f"GATE downfold_qp_stamp_mismatch: got: parent qp_wfn_stamp band range "
                f"[{(int(st_lo))}, {int(st_hi)}) != {rot_path} band_range [{q0}, {q1}); "
                "want: matching rotated band block; "
                "why: mismatched U_mnk would rotate psi_S into a different eigenbasis than psi_L; "
                "fix: supply the exact sigma_mnk.h5 that generated the parent bundle."
            )

    kirr_wfn = np.asarray(
        read_kirr_to_kfull(rot_path, wfn.kpoints, header["kpoints_crys"], artifact=header),
        dtype=np.int64,
    )
    rot_kpts = np.asarray(header["kpoints_crys"], dtype=np.float64)
    parent_k_arr = np.asarray(parent_k_rows, dtype=np.int64)
    if parent_k_arr.size:
        dk_par = np.asarray(parent_k_frac, dtype=np.float64) - rot_kpts[parent_k_arr]
        dk_par -= np.rint(dk_par)
        if float(np.max(np.abs(dk_par))) > 1.0e-6:
            raise ValueError(
                f"GATE downfold_qp_rotations_kcoords: got: {rot_path} kpoints_crys[parent_k_rows] "
                f"disagrees with WFN parent k-points (max|dk|={float(np.max(np.abs(dk_par))):.3e}); "
                "want: matching full-BZ k-point ordering; "
                "fix: supply the sigma_mnk.h5 produced on this exact parent WFN."
            )
    full_k_arr = np.asarray(full_k_frac, dtype=np.float64)
    if rot_kpts.shape != full_k_arr.shape:
        raise ValueError(
            f"GATE downfold_qp_rotations_kcoords: got: {rot_path} kpoints_crys shape "
            f"{rot_kpts.shape} != WFN full-BZ shape {full_k_arr.shape}."
        )
    dk_full = full_k_arr - rot_kpts
    dk_full -= np.rint(dk_full)
    if dk_full.size and float(np.max(np.abs(dk_full))) > 1.0e-6:
        raise ValueError(
            f"GATE downfold_qp_rotations_kcoords: got: {rot_path} kpoints_crys disagrees "
            f"with WFN full-BZ k-points (max|dk|={float(np.max(np.abs(dk_full))):.3e})."
        )
    wfn_src = QPRotationsSlabSource(rot_path, header=header, kirr_to_kfull=kirr_wfn)
    par_src = QPRotationsSlabSource(rot_path, header=header, kirr_to_kfull=parent_k_arr)

    col0 = int(b_lo) - q0
    col1 = int(b_hi) - q0
    nb_win = col1 - col0

    def _read_u_win_rank0():
        ds_name = f"{wfn_src.group}/U_mnk" if wfn_src.group else "U_mnk"
        # Read each unique stored k-row ONCE (1 matrix at a time), verify unitarity,
        # and slice ONLY the narrow [b_lo, b_hi) window columns.
        uniq_rows = sorted({int(r) for r in wfn_src.src_rows.tolist()} | {int(r) for r in par_src.src_rows.tolist()})
        row_win: dict[int, np.ndarray] = {}
        eye_rot = np.eye(nb_rot, dtype=np.complex128)
        with open_h5_settled(rot_path, "r") as fh:
            u_ds = fh[ds_name]
            for r in uniq_rows:
                u_k = np.asarray(u_ds[r], dtype=np.complex128)
                if u_k.shape != (nb_rot, nb_rot) or not np.all(np.isfinite(u_k)):
                    raise ValueError(
                        f"GATE downfold_qp_rotations_invalid: {rot_path} U_mnk[{r}] "
                        f"has invalid shape {u_k.shape} or non-finite entries."
                    )
                res_u = float(np.max(np.abs(u_k.conj().T @ u_k - eye_rot)))
                if res_u > float(QP_WFN_UNITARITY_TOL):
                    raise ValueError(
                        f"GATE downfold_qp_rotations_nonunitary: {rot_path} U_mnk[{r}] "
                        f"failed unitarity check: max|U^H U - I| = {res_u:.3e} > {QP_WFN_UNITARITY_TOL:g}."
                    )
                row_win[r] = np.ascontiguousarray(u_k[:, col0:col1], dtype=np.complex128)
        u_wfn = np.empty((int(kirr_wfn.size), nb_rot, nb_win), dtype=np.complex128)
        for ik, (sr, cj) in enumerate(zip(wfn_src.src_rows.tolist(), wfn_src.conj_flags.tolist())):
            mat = row_win[int(sr)]
            u_wfn[ik] = np.conj(mat) if cj else mat
        u_par = np.empty((int(parent_k_arr.size), nb_rot, nb_win), dtype=np.complex128)
        for ik, (sr, cj) in enumerate(zip(par_src.src_rows.tolist(), par_src.conj_flags.tolist())):
            mat = row_win[int(sr)]
            u_par[ik] = np.conj(mat) if cj else mat
        return u_wfn, u_par

    u_wfn_win, u_par_win = rank0_read_payload(
        rot_path, stage="downfold.read_qp_rotations", read=_read_u_win_rank0, mesh=mesh_xy,
    )
    return {
        "path": os.path.abspath(rot_path),
        "band_range": (q0, q1),
        "window_range": (int(b_lo), int(b_hi)),
        "U_wfn_win": np.asarray(u_wfn_win, dtype=np.complex128),
        "U_parent_win": np.asarray(u_par_win, dtype=np.complex128),
        "E_qp_nk_rydberg": np.asarray(header["E_qp_nk_rydberg"], dtype=np.float64),
        "header": header,
    }


def _rotate_parent_psi_l_window(
    src: str,
    qp_rot: dict,
    *,
    b0_parent: int,
    mu_L_pad: int,
    nk_parent: int,
    ns: int,
    mesh_xy,
):
    """Rotate DFT parent ``psi_parent_y`` on ``[q0, q1)`` into QSGW window ``[b_lo, b_hi)``."""
    _load_deps()
    from runtime.padding import mesh_divisor, padded_axis

    q0, q1 = qp_rot["band_range"]
    b_lo, b_hi = qp_rot["window_range"]
    nb_rot = q1 - q0
    nb_win = b_hi - b_lo
    b_div = int(mesh_divisor(mesh_xy))
    nb_win_pad = int(padded_axis(nb_win, b_div, name="downfold.rot_psi_l_win").carrier)
    u_par = np.asarray(qp_rot["U_parent_win"], dtype=np.complex128)

    acc = _zeros_psi_nmu_program(mesh_xy, nk_parent, nb_win_pad, ns, mu_L_pad)()
    rot_fn = _rotate_psi_nmu_chunk_program(mesh_xy, nb_win_pad)
    u_sh = NamedSharding(mesh_xy, P(None, "x", None))

    world = max(1, int(mesh_xy.size))
    per_band = max(1, (nk_parent * ns * mu_L_pad * 16) // world)
    chunk_b = max(b_div, (max(1, _PSI_WRITE_STRIP_BYTES // per_band) // b_div) * b_div)

    try:
        for m0 in range(0, nb_rot, chunk_b):
            m1 = min(nb_rot, m0 + chunk_b)
            n_m = m1 - m0
            psi_c = read_raw_parent_psi_slice(
                src, mesh_xy,
                band_range=(q0 - b0_parent + m0, q0 - b0_parent + m1),
                mu_pad=mu_L_pad,
                band_divisor=b_div,
            )
            mb_pad = int(psi_c.shape[1])
            u_buf = np.zeros((nk_parent, mb_pad, nb_win_pad), dtype=np.complex128)
            u_buf[:, :n_m, :nb_win] = u_par[:, m0:m1, :]
            u_dev = device_put_process_local(u_buf, u_sh)
            try:
                acc = rot_fn(acc, psi_c, u_dev)
            finally:
                psi_c.delete()
                u_dev.delete()
    except BaseException:
        if isinstance(acc, jax.Array) and not acc.is_deleted():
            acc.delete()
        raise
    return acc


@contextlib.contextmanager
def _rotated_wfn_context(wfn, qp_rot: dict, mesh_xy):
    """Temporarily rotate ``wfn.load`` outputs into the QSGW eigenbasis on ``[b_lo, b_hi)``.

    Preserves ``isinstance(wfn, WfnLoader)`` and composes cleanly underneath
    :func:`_cached_wfn_window` so both fresh centroid generation and ``psi_S``
    sampling operate strictly on rotated QSGW orbitals.
    """
    _load_deps()
    from runtime.padding import padded_axis
    from wfn_loader import IBZRows

    q0, q1 = qp_rot["band_range"]
    b_lo_win, b_hi_win = qp_rot["window_range"]
    nb_rot = q1 - q0
    u_wfn_win = np.asarray(qp_rot["U_wfn_win"], dtype=np.complex128)  # (nk_file, nb_rot, nb_win)
    nk_file = int(wfn.nkpts)
    ngkmax = int(wfn.ngkmax)
    p_size = int(mesh_xy.size)
    band_spec = P(None, ("x", "y"), None, None)
    u_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))

    wfn.adopt_mesh(mesh_xy)
    orig_load = wfn.load
    had_instance_load = "load" in getattr(wfn, "__dict__", {})
    prev_instance_load = wfn.__dict__.get("load") if had_instance_load else None

    def _rotate_ibz_rows(
        ibz_rows: np.ndarray,
        lo: int,
        hi: int,
        *,
        sharding,
        bispinor: bool,
        bispinor_lift,
        pad_to: int | None,
    ):
        nb_out = int(hi) - int(lo)
        raw_target = max(nb_out, int(pad_to)) if pad_to is not None else nb_out
        nb_out_pad = int(padded_axis(raw_target, p_size, name="downfold.rot_wfn_out").carrier)
        nk_req = int(ibz_rows.size)
        ns_eff = 4 if bool(bispinor) else int(wfn.nspinor)
        col0 = int(lo) - b_lo_win
        col1 = int(hi) - b_lo_win
        u_sub = u_wfn_win[ibz_rows, :, col0:col1]  # (nk_req, nb_rot, nb_out)

        acc = _zeros_band_sharded(mesh_xy, nk_req, nb_out_pad, ns_eff, ngkmax)()
        rot_fn = _rotate_psi_g_chunk_program(mesh_xy, nb_out_pad)
        bytes_per_m = max(1, (nk_req * ns_eff * ngkmax * 16) // max(1, p_size))
        chunk_m = max(p_size, (max(1, (128 << 20) // bytes_per_m) // p_size) * p_size)

        try:
            for m0 in range(0, nb_rot, chunk_m):
                m1 = min(nb_rot, m0 + chunk_m)
                n_m = m1 - m0
                c_chunk = orig_load(
                    bands=(q0 + m0, q0 + m1),
                    k=IBZRows(tuple(int(r) for r in ibz_rows.tolist())),
                    sharding=band_spec,
                    bispinor=bispinor,
                    bispinor_lift=bispinor_lift,
                )
                mb_pad = int(c_chunk.shape[1])
                u_buf = np.zeros((nk_req, mb_pad, nb_out_pad), dtype=np.complex128)
                u_buf[:, :n_m, :nb_out] = u_sub[:, m0:m1, :]
                u_dev = device_put_process_local(u_buf, u_sh)
                try:
                    acc = rot_fn(acc, c_chunk, u_dev)
                finally:
                    c_chunk.delete()
                    u_dev.delete()
        except BaseException:
            if isinstance(acc, jax.Array) and not acc.is_deleted():
                acc.delete()
            raise

        if sharding is not None and sharding != band_spec:
            out = _reshard_4d_program(mesh_xy, sharding)(acc)
            if out is not acc:
                acc.delete()
            return out
        return acc

    def _rotated_load(
        *,
        bands: tuple[int, int],
        k="full_bz",
        sharding=None,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
        pad_to: int | None = None,
        **extra_kw,
    ):
        lo, hi = int(bands[0]), int(bands[1])
        if bool(extra_kw) or not (b_lo_win <= lo < hi <= b_hi_win):
            return orig_load(
                bands=bands, k=k, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift,
                **({"pad_to": pad_to} if pad_to is not None else {}),
                **extra_kw,
            )
        if isinstance(k, IBZRows):
            rows = np.asarray(k.rows, dtype=np.int64)
            return _rotate_ibz_rows(
                rows, lo, hi, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift, pad_to=pad_to,
            )
        if isinstance(k, str) and k == "ibz":
            return _rotate_ibz_rows(
                np.arange(nk_file, dtype=np.int64), lo, hi, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift, pad_to=pad_to,
            )
        if isinstance(k, str):
            if k != "full_bz":
                return orig_load(
                    bands=bands, k=k, sharding=sharding,
                    bispinor=bispinor, bispinor_lift=bispinor_lift,
                    **({"pad_to": pad_to} if pad_to is not None else {}),
                )
            full_k_req = None
            req_list = list(range(int(wfn.symmetry().nk_tot)))
        else:
            full_k_req = np.asarray(k, dtype=np.int64)
            req_list = [int(v) for v in full_k_req.tolist()]
        groups = wfn.full_k_parent_groups(full_k_req)
        pos_of = {fk: idx for idx, fk in enumerate(req_list)}
        slots: list[jax.Array | None] = [None] * len(req_list)
        try:
            for parent, children in groups:
                parent_psi = _rotate_ibz_rows(
                    np.asarray([int(parent)], dtype=np.int64), lo, hi,
                    sharding=band_spec,
                    bispinor=bispinor, bispinor_lift=bispinor_lift, pad_to=pad_to,
                )
                try:
                    for fk in children:
                        fk_i = int(fk)
                        slots[pos_of[fk_i]] = wfn.unfold_parent_to_full_k(
                            parent_psi, parent=int(parent), full_k=fk_i, bispinor=bispinor,
                        )
                finally:
                    parent_psi.delete()
            if len(slots) == 1:
                out = slots[0]
                slots[0] = None
            else:
                out = _concat_k_band_sharded(mesh_xy)(tuple(slots))
        except BaseException:
            for s in slots:
                if isinstance(s, jax.Array) and not s.is_deleted():
                    s.delete()
            raise
        for s in slots:
            if isinstance(s, jax.Array) and not s.is_deleted():
                s.delete()
        if sharding is not None and sharding != band_spec:
            res = _reshard_4d_program(mesh_xy, sharding)(out)
            if res is not out:
                out.delete()
            return res
        return out

    try:
        wfn.load = _rotated_load
        yield True
    finally:
        if had_instance_load:
            wfn.load = prev_instance_load
        elif "load" in getattr(wfn, "__dict__", {}):
            delattr(wfn, "load")


# ---------------------------------------------------------------------------
# Auto-generation of fresh orbit-closed BSE-window centroids (mode = "overlap")
# ---------------------------------------------------------------------------

def _generate_small_centroids_for_window(
    *,
    wfn,
    sym,
    window: BandWindow,
    target_n: int | str,
    mesh_xy,
    tolerance_mev: float = 1.0,
    oversample: float = 3.0,
    seed: int = 0,
):
    """Generate fresh orbit-closed BSE-window centroids via library centroid primitives.

    Uses ``centroid.sampling_metric``, ``centroid.count_rule``, ``centroid.kmeans_isdf``,
    ``centroid.sketch_select``, and ``symmetry_maps`` directly (never importing any CLI).
    """
    _load_deps()
    from centroid.charge_density import symmetrize_on_grid
    from centroid.count_rule import count_rule_for_windows
    from centroid.kmeans_isdf import (
        BOHR_TO_ANG,
        _decide_init_method,
        _restore_orbit_pool,
        ensure_unique_centroids,
        snap_centroids_to_grid,
        weighted_kmeans_jax,
    )
    from centroid.sampling_metric import build_feature_metric_diagonal, full_k_quadrature_weights
    from centroid.sketch_select import prune_candidates_by_sketch
    from symmetry_maps import (
        filter_lattice_invariant_group,
        recover_atomic_space_group,
        snap_representatives_to_lattice,
        unfold_orbits_on_lattice,
    )

    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    n_rtot = int(np.prod(fft_grid))
    avec_ang = np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat) * BOHR_TO_ANG

    R = Rinv = tau = None
    n_sym = 1
    orbit_aware = False
    atom_crys = getattr(wfn, "atom_crys", None)
    atom_types = getattr(wfn, "atom_types", None)
    if atom_crys is not None and atom_types is not None and len(atom_types) > 0:
        R, Rinv, tau = recover_atomic_space_group(
            np.asarray(wfn.avec, dtype=np.float64),
            np.asarray(atom_crys, dtype=np.float64),
            np.asarray(atom_types),
        )
        R, Rinv, tau, _ = filter_lattice_invariant_group(fft_grid, R, Rinv, tau)
        n_sym = int(R.shape[0])
        orbit_aware = (n_sym > 1)

    wfn.adopt_mesh(mesh_xy)
    metric_diag, density_pair = build_feature_metric_diagonal(
        wfn, sym, window.left, window.right, gamma_mode="charge",
        dist_mesh=mesh_xy, verbose=False, return_densities=True,
    )
    if R is not None:
        metric_diag = symmetrize_on_grid(metric_diag, R, tau)
    weight = np.sqrt(np.maximum(metric_diag, 0.0))

    is_auto = isinstance(target_n, str) and target_n.strip().lower() == "auto"
    if is_auto:
        rule, _ = count_rule_for_windows(
            left=window.left,
            right=window.right,
            nspinor=int(wfn.nspinor),
            n_occ_bands=int(wfn.nelec),
            n_electrons=float(getattr(wfn, "num_electrons", np.nan)),
            atomic_numbers=[int(z) for z in np.asarray(atom_types)] if atom_types is not None else [],
            tolerance_mev=float(tolerance_mev),
            densities=density_pair,
            cell_volume=float(wfn.cell_volume),
        )
        N_c = int(rule.predicted(False))
    else:
        N_c = int(target_n)
    N_c = max(1, min(N_c, n_rtot))
    if is_auto:
        _warn_if_auto_mu_small_large(N_c, int(mesh_xy.size))
    M_cand = min(n_rtot, int(np.ceil(N_c * float(oversample))) if oversample > 1.0 else N_c)
    if orbit_aware:
        kmeans_target = max(1, min(n_rtot, int(np.ceil(M_cand / n_sym))))
    else:
        kmeans_target = max(1, min(n_rtot, M_cand))

    init_method, _ = _decide_init_method(kmeans_target, n_rtot)
    _, cent_dev, _, _ = weighted_kmeans_jax(
        avec_ang, weight, N_c=kmeans_target, seed=int(seed),
        mesh=mesh_xy, mesh_axis=("x", "y"), init_method=init_method,
        R=R, Rinv=Rinv, tau=tau, return_labels=False,
    )
    # Broadcast rank-0 centroids_frac before snapping so 1-ulp GPU reduction
    # differences can never diverge snapped candidate sets or orbit_id across ranks.
    centroids_frac = np.asarray(
        broadcast_from_process(
            np.asarray(cent_dev, dtype=np.float64), src_rank=0, mesh=mesh_xy,
        ),
        dtype=np.float64,
    )

    def _snap_rank0():
        if orbit_aware:
            idx_s, orb_s = unfold_orbits_on_lattice(
                snap_representatives_to_lattice(centroids_frac, fft_grid, Rinv, tau),
                fft_grid, Rinv, tau,
            )
            before = len(idx_s)
            idx_s = _restore_orbit_pool(idx_s, fft_grid, weight, Rinv, tau, M_cand)
            if len(idx_s) > before:
                idx_s, orb_s = unfold_orbits_on_lattice(idx_s, fft_grid, Rinv, tau)
            return np.asarray(idx_s, dtype=np.int64), np.asarray(orb_s, dtype=np.int32)
        idx_s, _snapped, n_dups = snap_centroids_to_grid(
            centroids_frac, fft_grid, deduplicate=True)
        if n_dups > 0:
            snapped = ensure_unique_centroids(centroids_frac, fft_grid, rho=weight)
            idx_s = (np.round(snapped * np.asarray(fft_grid))
                     .astype(np.int64) % np.asarray(fft_grid))
        return np.asarray(idx_s, dtype=np.int64), None

    indices, orbit_id = rank0_read_payload(
        "downfold.small_centroids_snap",
        stage="downfold.snap_indices_S",
        read=_snap_rank0,
        mesh=mesh_xy,
    )

    if len(indices) > N_c and float(oversample) > 1.0:
        keep_idx, _rank, *_ = prune_candidates_by_sketch(
            wfn=wfn, sym=sym, cand_idx=indices, n_keep=N_c, mesh=mesh_xy,
            orbit_id=orbit_id, n_point_budget=int(N_c),
            bispinor=False, gamma_mode="charge",
            k_weights=full_k_quadrature_weights(wfn, sym),
            verbose=False,
            band_range_left=window.left, band_range_right=window.right,
            seed=int(seed),
        )
        indices = np.asarray(keep_idx, dtype=np.int32)
    else:
        indices = np.asarray(indices, dtype=np.int32)
    # Cross-rank consensus: broadcast rank 0's (indices, lattice) so all ranks
    # hold bit-identical small centroids even if floating-point tie-breaks diverged.
    hdr_local = np.array([int(indices.shape[0]), *fft_grid], dtype=np.int64)
    hdr_bcast = np.asarray(
        broadcast_from_process(hdr_local, src_rank=0, mesh=mesh_xy), dtype=np.int64
    )
    n_pts_bcast = int(hdr_bcast[0])
    lattice_bcast = (int(hdr_bcast[1]), int(hdr_bcast[2]), int(hdr_bcast[3]))
    idx_buf = (
        np.ascontiguousarray(indices, dtype=np.int32)
        if (process_rank() == 0 and indices.shape == (n_pts_bcast, 3))
        else np.zeros((n_pts_bcast, 3), dtype=np.int32)
    )
    indices = np.asarray(
        broadcast_from_process(idx_buf, src_rank=0, mesh=mesh_xy), dtype=np.int32
    )
    return indices, lattice_bcast


# ---------------------------------------------------------------------------
# Staging ready-to-run bse.in beside the downfolded bundle
# ---------------------------------------------------------------------------

_DECK_PATH_KEYS = frozenset({
    "wfn_file",
    "wfnq_file",
    "wfn_co_file",
    "wfnq_co_file",
    "wfn_fi_file",
    "wfnq_fi_file",
    "dipole_file",
    "kin_ion_file",
    "centroids_file_charge",
    "centroids_file_current",
    "parallel_transport_file",
    "static_gauge_hall_file",
    "eqp_corrections",
    "eqp_co_corrections",
    "qp_rotations_file",
    "sc_initial_qp_rotations_file",
    "head_dense_file",
    "bgw_vcoul_file",
    "cd_chi0_rules_file",
    "eqp0_file",
    "eqp1_file",
})

_DEFAULT_PARENT_FILES = (
    ("wfn_file", "WFN.h5"),
    ("onebody_file", "onebody.h5"),
    ("dipole_file", "dipole.h5"),
    ("kin_ion_file", "kin_ion.h5"),
)


def stage_bse_deck(
    parent_input_file: str,
    output_restart: str,
    child_centroids_file: str,
    *,
    window: BandWindow | None = None,
    n_occ: int | None = None,
) -> str:
    """Stage ``<output_restart>/lorrax.in`` (for TOML parents) or ``bse.in`` (for legacy INI parents).

    Resolves every relative path key against ``os.path.dirname(parent_input_file)``
    to an absolute path and points ``interp_points_file`` / ``centroids_file`` at
    ``child_centroids_file``.
    """
    _load_deps()
    from common.deck_toml import is_toml_deck, stage_downfold_bse_toml
    parent_abs = os.path.abspath(parent_input_file)
    parent_dir = os.path.dirname(parent_abs)
    parent_is_toml = is_toml_deck(parent_abs)
    out_deck = os.path.join(
        os.path.abspath(output_restart),
        "lorrax.in" if parent_is_toml else "bse.in",
    )

    # Resolve implicit parent defaults symmetrically on ALL ranks BEFORE the
    # rank-0 transaction so agreed_path_exists never runs asymmetrically on rank 0.
    from file_io.commit_state import agreed_path_exists
    from file_io.onebody import resolve_onebody_path
    default_parent_present = {
        fname: agreed_path_exists(os.path.join(parent_dir, fname), is_file=True)
        for _, fname in _DEFAULT_PARENT_FILES
    }
    _dip_parent, _ = resolve_onebody_path(
        parent_dir, None, component="dipole", legacy_name="dipole.h5",
    )
    _kin_parent, _ = resolve_onebody_path(
        parent_dir, None, component="kin_ion", legacy_name="kin_ion.h5",
    )
    default_parent_paths = {
        "wfn_file": (
            os.path.abspath(os.path.join(parent_dir, "WFN.h5"))
            if default_parent_present.get("WFN.h5", False) else ""
        ),
        "dipole_file": (
            os.path.abspath(_dip_parent)
            if agreed_path_exists(_dip_parent, is_file=True) else ""
        ),
        "kin_ion_file": (
            os.path.abspath(_kin_parent)
            if agreed_path_exists(_kin_parent, is_file=True) else ""
        ),
    }

    def _stage_deck_rank0() -> None:
        if parent_is_toml:
            deck_text = stage_downfold_bse_toml(
                parent_abs,
                child_centroids_file,
                default_parent_present=default_parent_present,
                window=window,
                n_occ=n_occ,
            )
            os.makedirs(os.path.dirname(out_deck), exist_ok=True)
            deck_staging = _reserve_staging_path(out_deck)
            try:
                with open(deck_staging, "w", encoding="utf-8") as fh:
                    fh.write(deck_text)
                os.replace(deck_staging, out_deck)
                deck_staging = ""
            finally:
                if deck_staging:
                    try:
                        os.unlink(deck_staging)
                    except OSError:
                        pass
            log.info(f"  [downfold] staged ready-to-run BSE deck: {out_deck}")
            return

        from gw.gw_config import _locate_input_blocks, _read_input_section
        with open(parent_abs, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        start, end, kp_idx, kp_end = _locate_input_blocks(lines)
        if start is not None:
            sec_proxy, _ = _read_input_section(end, kp_end, kp_idx, lines, start, parent_abs)
            section = sec_proxy.name
            items = dict(sec_proxy.items())
        else:
            section = "cohsex"
            items = {}
        resolved: dict[str, str] = {}
        for k, v in items.items():
            kl = k.lower()
            val = v.strip()
            if kl == "centroids_file":
                resolved[kl] = os.path.abspath(child_centroids_file) if child_centroids_file else val
            elif kl in _DECK_PATH_KEYS and val:
                if not os.path.isabs(val):
                    resolved[kl] = os.path.normpath(os.path.join(parent_dir, val))
                else:
                    resolved[kl] = val
            else:
                resolved[kl] = val

        if child_centroids_file:
            resolved["centroids_file"] = os.path.abspath(child_centroids_file)

        # Materialize implicit parent defaults (WFN.h5, onebody.h5 / dipole.h5 / kin_ion.h5) if present in parent_dir
        for key, _fname in _DEFAULT_PARENT_FILES:
            if key not in resolved or not resolved[key]:
                cand_p = default_parent_paths.get(key, "")
                if cand_p:
                    resolved[key] = cand_p

        # If the downfold window is VBM-centered symmetric, set the BSE band counts
        # to match the downfolded window (overriding wider parent BSE defaults).
        # Preserve number_cond_bands_coarse when kgrid_fine is set, since it sets
        # the H-transform protecting conduction bands (from WFN.h5 + eqp1.dat);
        # otherwise clamp explicit coarse counts to the downfolded window so staged
        # decks never trip GATE bse_window_outside_zeta_fit.
        if window is not None and n_occ is not None and window.symmetric:
            nv = int(n_occ) - int(window.left[0])
            nc = int(window.left[1]) - int(n_occ)
            if nv > 0 and nc > 0:
                resolved["number_val_bands_fine"] = str(nv)
                resolved["number_cond_bands_fine"] = str(nc)
                has_kgrid_fine = bool(str(resolved.get("kgrid_fine", "")).strip())
                if "number_val_bands_coarse" in resolved and resolved["number_val_bands_coarse"]:
                    try:
                        cur_nv = int(str(resolved["number_val_bands_coarse"]).strip())
                        resolved["number_val_bands_coarse"] = str(nv if (cur_nv <= 0 or cur_nv > nv) else cur_nv)
                    except ValueError:
                        resolved["number_val_bands_coarse"] = str(nv)
                if "number_cond_bands_coarse" in resolved and resolved["number_cond_bands_coarse"]:
                    if has_kgrid_fine:
                        try:
                            cur_nc = int(str(resolved["number_cond_bands_coarse"]).strip())
                            resolved["number_cond_bands_coarse"] = str(max(cur_nc, nc))
                        except ValueError:
                            resolved["number_cond_bands_coarse"] = str(nc)
                    else:
                        try:
                            cur_nc = int(str(resolved["number_cond_bands_coarse"]).strip())
                            resolved["number_cond_bands_coarse"] = str(nc if (cur_nc <= 0 or cur_nc > nc) else cur_nc)
                        except ValueError:
                            resolved["number_cond_bands_coarse"] = str(nc)

        os.makedirs(os.path.dirname(out_deck), exist_ok=True)
        lines = [
            f"# Auto-staged BSE deck by gw.downfold_run from {parent_abs}",
            "# For dense fine-grid BSE (kgrid_fine) on this downfolded bundle:",
            "#   1. Replace eqp_corrections with eqp_co_corrections (same eqp1.dat)",
            "#   2. Add: kgrid_fine = <N1> <N2> <N3>   and   w_head_densify = srlr",
            f"[{section}]",
        ]
        for k, v in resolved.items():
            lines.append(f"{k} = {v}")
        lines.append("")
        staging_deck = _reserve_staging_path(out_deck)
        try:
            with open(staging_deck, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
            os.replace(staging_deck, out_deck)
            staging_deck = None
        finally:
            if staging_deck is not None:
                _unlink_if_present(staging_deck)
        log.info(f"  [downfold] staged ready-to-run BSE deck: {out_deck}")

    rank0_transaction(out_deck, stage="downfold.stage_bse_deck", write=_stage_deck_rank0)
    return out_deck


# ---------------------------------------------------------------------------
# Helper: unpack 1-q packed Gram back to canonical order
# ---------------------------------------------------------------------------

def _unpack_1q_gram(gram_packed, left_basis, right_basis):
    """Unpack ``(1, n_packed_L, n_packed_R)`` at ``P(None, 'x', 'y')`` to canonical order."""
    if left_basis is right_basis:
        if left_basis.is_identity:
            return gram_packed
        return left_basis.unpack_operator(gram_packed)
    out = gram_packed
    if not left_basis.is_identity:
        out = left_basis.unpack_axis(out, 1)
    if not right_basis.is_identity:
        out = right_basis.unpack_axis(out, 2)
    return out


# ---------------------------------------------------------------------------
# Main 1-q Q_ibz Streaming Downfold Pipeline
# ---------------------------------------------------------------------------

def _resolve_parent_centroid_path(
    cfg, src, mu_L, geom, out_tmp_dir, parent_gw_cfg, print_fn, *, mesh=None, mesh_xy=None,
):
    """Locate parent centroid coordinate table via rank-0 lookup (no P-rank MDS storm)."""
    _load_deps()
    from file_io.commit_state import agreed_path_exists

    eff_mesh = mesh if mesh is not None else mesh_xy
    explicit = str(getattr(cfg, "parent_centroids_file", "") or "").strip()
    if explicit:
        return os.path.abspath(explicit)
    deck_cent = getattr(getattr(parent_gw_cfg, "paths", None), "centroids_file", "") or ""
    if deck_cent:
        p_dir = os.path.dirname(os.path.abspath(cfg.parent_input_file))
        cand = deck_cent if os.path.isabs(deck_cent) else os.path.normpath(os.path.join(p_dir, deck_cent))
        cand_abs = os.path.abspath(cand)
        if agreed_path_exists(cand_abs, is_file=True, mesh=eff_mesh):
            return cand_abs
    found, _ = resolve_parent_centroids(
        cfg, src, mu_L, geom, out_tmp_dir, print_fn=print_fn, mesh=eff_mesh,
    )
    if found:
        return os.path.abspath(found)
    raise ValueError(
        f"GATE downfold_parent_centroids_missing: got: no centroid table for parent mu_L={mu_L}; "
        "want: parent centroid coordinate file matching parent bundle; "
        "why: raw-parent k-unfold plan requires the parent centroid coordinates; "
        "fix: set parent_centroids_file in [downfold] or ensure centroids_file in parent_input_file exists."
    )


def run_downfold(
    cfg, mesh_xy, *, print_fn=print, stages=None, allow_metallic: bool = False
) -> DownfoldResult:
    """Modern 1-q Q_ibz streaming downfold supporting ``mode = 'auto'``, ``'overlap'``, and ``'cur'``."""
    _load_deps()
    from bse.bse_window import refuse_metallic_bse_wfn
    from common.bispinor_init import LARGE_BLOCK_LIFT
    from common.centroid_basis import PackedCentroidBasis
    from common.preprocessing_output import stage_row
    from common.psi_G_store import load_parent_psi_G
    from file_io.centroids import rows_to_frac, write_centroid_file
    from file_io.isdf_header import IsdfHeader, mark_zeta_done, write_isdf_header
    from file_io.mf_header import copy_mf_header
    from file_io.qp_wfn import QP_STATE_SOURCE_DATASET, encode_qp_state_source_provenance
    from file_io.restart_bundle import (
        RESTART_FORMAT_VERSION,
        _loaded_band_axis,
        open_zeta as ZetaLoader,
    )
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import (
        BAND_WINDOW_CARRIER_DATASET,
        BAND_WINDOW_SCHEMA_DATASET,
        BAND_WINDOW_SCHEMA_VERSION,
        COULOMB_POLICY_DATASET,
        LR_CHANNELS_GROUP,
        R_MU_FFT_IDX_DATASET,
        SYM_MATRICES_DATASET,
        ZETA_CUTOFF_RY_DATASET,
        ZETA_FIT_PROVENANCE_DATASET,
        ZETA_FIT_WINDOWS_DATASET,
        ZETA_VQ_LR_GROUP,
        _shape_receipt_attrs,
        format_coulomb_policy,
    )
    W_SERIES_ATTR = "screening_diagrams"
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.gw_config import LorraxConfig
    from runtime.padding import mesh_divisor, padded_axis, padded_mu_axis, padded_mu_extent
    from symmetry_maps import (
        CLOSURE_TOL_DEFAULT,
        QirrTables,
        centroid_source_map_and_wrap,
        stamp_qirr_tensor,
        verify_centroid_orbit_closure,
    )
    from wfn_loader import WfnLoader

    has_stages = stages is not None
    stg = stages if has_stages else _NoStages()
    emit_row = stage_row if has_stages else (lambda _lbl, _val: None)

    mem_gb = float(getattr(cfg, "memory_per_device_gb", 0.0) or 0.0)
    if mem_gb > 0.0:
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb(mem_gb)
    else:
        from common.gpu_utils import device_budget_bytes
        device_budget_bytes()

    src = resolve_restart_file(cfg.source_restart, mesh=mesh_xy)
    req_mode = str(getattr(cfg, "mode", "auto")).strip().lower()
    log.info(f"  [downfold] parent bundle: {src}  (mode={req_mode})")

    raw_out = str(getattr(cfg, "output_restart", "") or "").strip()
    if raw_out:
        out_dir = os.path.abspath(raw_out)
    else:
        inp_p = str(getattr(cfg, "input_path", "") or "").strip()
        src_parent = os.path.dirname(os.path.abspath(src))
        src_run_dir = (
            os.path.dirname(src_parent)
            if os.path.basename(src_parent) == "tmp"
            else src_parent
        )
        base_dir = os.path.dirname(os.path.abspath(inp_p)) if inp_p else src_run_dir
        out_dir = os.path.abspath(os.path.join(base_dir, "downfold"))
    tmp_dir = os.path.join(out_dir, "tmp")
    rank0_transaction(
        tmp_dir, stage="downfold.mkdir", write=lambda: os.makedirs(tmp_dir, exist_ok=True),
    )

    # ---- Stage 1: consolidated rank-0 metadata & symmetry authentication -
    explicit_lr_file = str(getattr(cfg, "w0_lr_file", "") or "").strip()
    stg.begin(1, "Parent metadata & symmetry", name="downfold.stage_meta")
    with timing.section("downfold.load_meta", announce=True, label="parent bundle metadata"):
        geom = read_downfold_geometry(
            src, mesh=mesh_xy, include_orbits=True, include_lr_meta=(not explicit_lr_file),
        )
        parent_pop_range = geom.get("psi_populated_band_range")
        mu_L = int(geom["n_rmu_logical"])
        mu_L_pad = int(padded_mu_extent(mu_L, mesh_xy))
        kgrid = tuple(int(v) for v in geom["kgrid"])
        nk_tot = int(np.prod(kgrid))
        nb_parent = int(geom["nb"])
        nk_parent = int(geom["nk_parent"])
        ns = int(geom["nspinor"])
        parent_k_rows = np.asarray(geom["parent_k_rows"], dtype=np.int64)
        parent_tables = _consume_consolidated_orbits(geom, mu_L, print_fn)
        is_parent_ibz = (parent_tables is not None and geom.get("v_q_storage") == "ibz")
        if is_parent_ibz:
            q_slots_full = _wedge_q_slots(parent_tables)
        else:
            q_slots_full = np.arange(int(geom["nq_disk"]), dtype=np.int64)
        n_q_disk = int(q_slots_full.shape[0])

        parent_input = getattr(cfg, "parent_input_file", "")
        if not parent_input:
            from gw.downfold_config import discover_parent_input_file
            parent_input = discover_parent_input_file(src)
        parent_gw_cfg = LorraxConfig.from_input_file(parent_input)

    # Detect parent QP-rotation provenance before opening WFN; mode="auto" can
    # use rotated-orbital "overlap" whenever WFN_qp.h5 matches or /qp_rotations
    # (from qp_rotations_file or sibling sigma_mnk.h5) is available.
    qp_src = geom.get("qp_state_source")
    parent_qp_stamp = qp_src.get("qp_wfn_stamp") if isinstance(qp_src, dict) else None
    is_qp_rotated = parent_qp_stamp is not None

    wfn = WfnLoader(parent_gw_cfg.paths.wfn_file, mesh=mesh_xy)
    zl_src = None
    staging_zeta = ""
    staging_out = ""
    try:
        from file_io.qp_wfn import (
            QP_STATE_SOURCE_SCHEMA as _QP_SRC_SCHEMA,
            QP_WFN_SCHEME as _QP_WFN_SCHEME,
        )
        from file_io.restart_bundle import read_qp_wfn_stamp as _read_qp_wfn_stamp

        wfn_path_live = getattr(wfn, "path", None)
        wfn_qp_stamp = None
        if is_qp_rotated and isinstance(wfn_path_live, (str, os.PathLike)) and str(wfn_path_live):
            wfn_qp_stamp = rank0_read_payload(
                str(wfn_path_live),
                stage="downfold.read_wfn_qp_stamp",
                read=lambda: _read_qp_wfn_stamp(str(wfn_path_live)),
                mesh=mesh_xy,
            )
        wfn_is_matched_qp = (
            is_qp_rotated
            and isinstance(wfn_qp_stamp, dict)
            and isinstance(parent_qp_stamp, dict)
            and wfn_qp_stamp.get("scheme") == parent_qp_stamp.get("scheme")
            and int(wfn_qp_stamp.get("band_start", -1)) == int(parent_qp_stamp.get("band_start", -2))
            and int(wfn_qp_stamp.get("band_stop", -1)) == int(parent_qp_stamp.get("band_stop", -2))
        )
        parent_is_qsgw = (
            str(getattr(getattr(parent_gw_cfg, "qp_solver", None), "value", "")).strip().lower()
            == "self_consistent"
        )
        qp_rot_path = _resolve_downfold_qp_rotations_path(
            cfg,
            src,
            is_parent_qp_rotated=is_qp_rotated,
            wfn_is_matched_qp=wfn_is_matched_qp,
            mesh_xy=mesh_xy,
            parent_is_qsgw=parent_is_qsgw,
        )
        can_overlap = (not is_qp_rotated) or wfn_is_matched_qp or bool(qp_rot_path)
        if req_mode == "auto":
            mode = "overlap" if can_overlap else "cur"
            if is_qp_rotated and wfn_is_matched_qp:
                _mode_why = "QP-rotated parent with matching WFN_qp.h5"
            elif is_qp_rotated and qp_rot_path:
                _mode_why = f"QP-rotated parent with /qp_rotations ({os.path.basename(qp_rot_path)})"
            elif is_qp_rotated:
                _mode_why = "QP-rotated parent without /qp_rotations (accuracy-sized CUR)"
            elif qp_rot_path:
                _mode_why = f"DFT parent rotated via {os.path.basename(qp_rot_path)}"
            else:
                _mode_why = "DFT-orbital parent bundle"
            log.info(f"  [downfold] mode=auto -> {mode} ({_mode_why})")
        else:
            mode = req_mode
        if mode == "overlap" and not can_overlap:
            raise ValueError(
                "GATE downfold_overlap_qp_wfn: got: mode='overlap' on a QP-rotated parent bundle "
                "without matching WFN_qp.h5 or /qp_rotations; "
                "want: qp_rotations_file = sigma_mnk.h5 (or sibling sigma_mnk.h5 / WFN_qp.h5), "
                "or mode='cur' / mode='auto'; "
                "why: overlap mode resamples psi_S from WFN.h5 (DFT orbitals), which disagrees with "
                "QP-rotated parent psi_L unless rotated into the QSGW eigenbasis; "
                "fix: set qp_rotations_file = <parent_run>/sigma_mnk.h5, or set mode = cur / auto."
            )
        if mode == "cur":
            raw_mu_s = cfg.mu_small
            if isinstance(raw_mu_s, str) and _MULT_RE.match(raw_mu_s):
                raise ValueError(
                    f"GATE downfold_mu_small_multiplier_mode: got: mu_small={raw_mu_s!r} with "
                    f"resolved mode='cur' (requested mode={req_mode!r}); "
                    "want: integer or 'auto' for mode = cur (multipliers like '16x' apply to mode = overlap); "
                    "why: band-multiplier sizing scales fresh BSE-window centroid generation; "
                    "fix: pass an explicit integer mu_small or mu_small = auto."
                )
            if str(raw_mu_s).strip().lower() == "from_file":
                raise ValueError(
                    "GATE downfold_cur_centroids_file_small: got: centroids_file_small set with "
                    f"mu_small unset under resolved mode='cur' (requested mode={req_mode!r}); "
                    "want: integer or 'auto' mu_small without centroids_file_small; "
                    "why: CUR selects a subset of parent centroids rather than projecting onto an external table; "
                    "fix: omit centroids_file_small and set mu_small = <int> or mu_small = auto."
                )

        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        # P0-11: Authenticate parent WFN fingerprint & Coulomb policy against parent_gw_cfg + wfn.
        from common.parallel_transport import (
            WFN_FINGERPRINT_SCHEME as _WFN_FP_SCHEME,
            wfn_fingerprint as _df_wfn_fp,
        )
        from file_io.tagged_arrays import (
            ARTIFACT_IDENTITY_DATASET as _ART_ID_DS,
            CHARGE_ZETA_IDENTITY_DATASET as _CZ_ID_DS,
            _encode_charge_zeta_identity as _enc_cz_id,
            build_artifact_identity as _build_df_art_id,
            compare_coulomb_policy as _cmp_df_cp,
            coulomb_policy_from_config as _cp_from_cfg,
        )
        try:
            live_wfn_fp = str(_df_wfn_fp(wfn))
        except Exception:
            live_wfn_fp = ""
        # When downfolding a QP-rotated parent using its DFT WFN.h5 + /qp_rotations,
        # the parent bundle may carry WFN_qp.h5's fingerprint while wfn is DFT WFN.h5;
        # _load_downfold_qp_rotation authenticates wfn against /qp_rotations's source
        # fingerprint and matches qp_wfn_stamp's band range instead.
        if (
            isinstance(qp_src, dict)
            and qp_src.get("wfn_fingerprint")
            and live_wfn_fp
            and not (is_qp_rotated and bool(qp_rot_path))
        ):
            if str(qp_src["wfn_fingerprint"]) != live_wfn_fp:
                raise ValueError(
                    f"GATE downfold_parent_wfn_mismatch: source_restart {src} "
                    f"wfn_fingerprint={qp_src['wfn_fingerprint']!r} disagrees with "
                    f"parent_input_file WFN {live_wfn_fp!r}; "
                    "fix: point parent_input_file at the deck that generated source_restart."
                )
        parent_cp = geom.get("coulomb_policy")
        if parent_cp is not None:
            expected_parent_cp = _cp_from_cfg(parent_gw_cfg)
            _cp_check_keys = ("sys_dim", "bare_coulomb_cutoff", "mc_average_vcoul_body", "use_bgw_vcoul")
            _cp_bad = [
                (k, s, r) for k, s, r in _cmp_df_cp(parent_cp, expected_parent_cp)
                if k in _cp_check_keys and s not in ("<absent>", "") and r != ""
            ]
            if _cp_bad:
                detail = "; ".join(f"{k}: parent={s!r} vs deck={r!r}" for k, s, r in _cp_bad)
                raise ValueError(
                    f"GATE downfold_parent_coulomb_policy: source_restart {src} "
                    f"disagrees with parent_input_file ({detail}); "
                    "fix: use the matching parent_input_file."
                )
        sym_wfn = wfn.symmetry()
        if (np.array_equal(parent_k_rows, np.arange(sym_wfn.nk_tot))
                and sym_wfn.nk_red != sym_wfn.nk_tot):
            sym_use = sym_wfn.trivial_view()
        else:
            sym_use = sym_wfn

        # Determine b0_parent, n_occ & resolve fit window consistently in absolute WFN band indices
        refuse_metallic_bse_wfn(
            wfn,
            where="downfold",
            allow_metallic=bool(allow_metallic or getattr(cfg, "allow_metallic", False)),
        )
        b0_parent = int(geom["band_window"][0]) if geom.get("band_window") is not None else 0
        nb_abs_hi = b0_parent + nb_parent
        if geom.get("band_window") is not None and len(geom["band_window"]) >= 3:
            n_occ = int(geom["band_window"][2])
        else:
            n_occ = int(wfn.nelec)
        if hasattr(cfg, "resolve_window"):
            window = cfg.resolve_window(n_occ, nb_abs_hi)
        else:
            window = BandWindow(left=tuple(cfg.band_range_left), right=tuple(cfg.band_range_right))
            window.validate(nb_abs_hi)
        b_lo = min(int(window.left[0]), int(window.right[0]))
        b_hi = max(int(window.left[1]), int(window.right[1]))
        if b_lo < b0_parent or b_hi > nb_abs_hi:
            raise ValueError(
                f"GATE downfold_window_below_b0: got: [{b_lo}, {b_hi}) vs stored parent band span "
                f"[{b0_parent}, {nb_abs_hi}); want: {b0_parent} <= b_lo < b_hi <= {nb_abs_hi}; "
                "why: parent restart omits frozen bands below b0_parent; "
                "fix: narrow the downfold window inside the parent's stored band range."
            )
        if parent_pop_range is not None:
            pop_lo = max(b0_parent, int(parent_pop_range[0]))
            pop_hi = min(nb_abs_hi, int(parent_pop_range[1]))
            if pop_lo >= pop_hi:
                raise ValueError(
                    f"GATE downfold_parent_populated_empty: got: parent psi_populated_band_range "
                    f"[{parent_pop_range[0]}, {parent_pop_range[1]}) outside parent band span "
                    f"[{b0_parent}, {nb_abs_hi}); want: non-empty overlap; "
                    "why: parent bundle carries an invalid populated band window."
                )
        else:
            pop_lo, pop_hi = b0_parent, nb_abs_hi
        if b_lo < pop_lo or b_hi > pop_hi:
            raise ValueError(
                f"GATE downfold_window_outside_parent_populated: got: [{b_lo}, {b_hi}) vs "
                f"parent populated psi band range [{pop_lo}, {pop_hi}); "
                f"want: {pop_lo} <= b_lo < b_hi <= {pop_hi}; "
                "why: parent downfolded bundle only populated psi_parent_y on [pop_lo, pop_hi); "
                "fix: narrow the downfold window inside the parent's populated band range."
            )

        log.info(
            f"  [downfold] parent: mu_L={mu_L} (pad {mu_L_pad}), "
            f"n_q_disk={n_q_disk} ({'Q_ibz' if is_parent_ibz else 'full_bz'} of {nk_tot}), "
            f"nk_parent={nk_parent}, nb={nb_parent}, ns={ns}, kgrid={kgrid}"
        )
        log.info(f"  [downfold] retained window: {window.describe()} (n_occ={n_occ})")

        # Build parent PackedCentroidBasis & CentroidKUnfoldPlan
        parent_cent_path = _resolve_parent_centroid_path(
            cfg, src, mu_L, geom, tmp_dir, parent_gw_cfg, print_fn, mesh=mesh_xy)
        centroids_L = _load_centroid_basis_rank0(
            parent_cent_path, fft_grid, sym=sym_use, mesh=mesh_xy)
        if int(centroids_L.n_rmu) != mu_L:
            raise ValueError(
                f"GATE downfold_parent_centroids_count: got: {centroids_L.n_rmu} rows in "
                f"{parent_cent_path}; want: {mu_L}; why: parent centroid table must match parent bundle; "
                "fix: pass the matching parent_centroids_file."
            )
        parent_cent_md5_live = _centroid_table_md5(
            centroids_L.centroid_indices, centroids_L.lattice, fft_grid)
        if geom.get("centroids_charge_md5") and str(geom["centroids_charge_md5"]) != str(parent_cent_md5_live):
            raise ValueError(
                f"GATE downfold_parent_centroids_md5: parent_centroids_file {parent_cent_path} "
                f"md5={parent_cent_md5_live!r} disagrees with source_restart {src} "
                f"centroids_charge_md5={geom['centroids_charge_md5']!r}; "
                "fix: pass the exact parent_centroids_file used to build source_restart."
            )
        parent_k_frac = np.asarray(wfn.kvecs(k=sym_use.parent_k_domain), dtype=np.float64)
        basis_L = PackedCentroidBasis.build(
            centroids_L.centroid_indices, sym_use, centroids_L.lattice, mesh_xy)
        plan_L = build_centroid_k_unfold_plan(
            sym_use, centroids_L.centroid_indices, centroids_L.lattice, mesh_xy,
            nspinor=ns, parent_k_frac=parent_k_frac, layout=basis_L.layout)
        if not np.array_equal(parent_k_rows, plan_L.parent_full_rows):
            raise ValueError(
                "GATE downfold_parent_k_rows_mismatch: got: psi_parent_k_rows disagrees with "
                "authenticated WFN symmetry plan; want: matching raw-parent k rows; "
                "why: raw-parent gauge would be corrupted; fix: verify parent_input_file matches source_restart."
            )
        emit_row(
            "parent bundle",
            f"mu_L={mu_L}, {n_q_disk} q ({'Q_ibz' if is_parent_ibz else 'full_bz'} of {nk_tot}), "
            f"kgrid={kgrid[0]}x{kgrid[1]}x{kgrid[2]}",
        )
        emit_row("fit window", f"{window.describe()} (n_occ={n_occ}, nb={nb_parent}, ns={ns})")
        stg.result(f"parent mu_L={mu_L}, {n_q_disk} q ({'Q_ibz' if is_parent_ibz else 'full_bz'})")

        # Load and authenticate /qp_rotations when rotating into the QSGW eigenbasis:
        # - Case B: QP-rotated parent + DFT WFN.h5 + mode=="overlap" -> rotate wfn to match psi_L
        # - Case C: DFT parent + explicit qp_rotations_file -> rotate BOTH psi_L and wfn (and child enk_full)
        qp_rot = None
        need_qp_rot = bool(qp_rot_path) and ((not is_qp_rotated) or (mode == "overlap"))
        if need_qp_rot:
            full_k_frac = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
            qp_rot = _load_downfold_qp_rotation(
                qp_rot_path,
                wfn=wfn,
                parent_k_rows=parent_k_rows,
                parent_k_frac=parent_k_frac,
                full_k_frac=full_k_frac,
                kgrid=kgrid,
                b_lo=b_lo,
                b_hi=b_hi,
                qp_wfn_stamp=parent_qp_stamp,
                mesh_xy=mesh_xy,
            )
            q0_rot, q1_rot = qp_rot["band_range"]
            if (not is_qp_rotated) and (q0_rot < pop_lo or q1_rot > pop_hi):
                raise ValueError(
                    f"GATE downfold_qp_rot_outside_parent_populated: got: qp_rotations band_range "
                    f"[{q0_rot}, {q1_rot}) vs parent populated psi band range [{pop_lo}, {pop_hi}); "
                    f"want: {pop_lo} <= q0 < q1 <= {pop_hi}; "
                    "why: rotating DFT parent psi_L into the QSGW eigenbasis requires every band "
                    "in [q0, q1) to be populated in parent psi_parent_y; "
                    "fix: downfold from a GW restart whose psi_parent_y covers [q0, q1)."
                )
            log.info(
                f"  [downfold] QSGW orbital rotation active: {os.path.basename(qp_rot['path'])} "
                f"(block [{q0_rot}:{q1_rot}) -> window [{b_lo}:{b_hi}), "
                f"parent_psi={'already QP' if is_qp_rotated else 'rotated from DFT'})"
            )
            emit_row(
                "QSGW basis",
                f"rotated [{b_lo}:{b_hi}) via {os.path.basename(qp_rot['path'])} (block [{q0_rot}:{q1_rot}))",
            )

        write_win_only = (mode == "overlap") or (qp_rot is not None and not is_qp_rotated)

        # ---- Stage 2: Read ONLY the BSE fit-window slice of parent psi ---
        stg.begin(2, "Fit-window wavefunctions", name="downfold.stage_psi_win")
        single_face_ok = _can_use_single_face(mesh_xy, ns)
        with timing.section("downfold.load_psi_win", announce=True, label="parent fit-window psi slice"):
            if qp_rot is not None and not is_qp_rotated:
                psi_L_nmu_win_canon = _rotate_parent_psi_l_window(
                    src,
                    qp_rot,
                    b0_parent=b0_parent,
                    mu_L_pad=mu_L_pad,
                    nk_parent=nk_parent,
                    ns=ns,
                    mesh_xy=mesh_xy,
                )
            else:
                psi_L_nmu_win_canon = read_raw_parent_psi_slice(
                    src, mesh_xy,
                    band_range=(b_lo - b0_parent, b_hi - b0_parent),
                    mu_pad=mu_L_pad,
                    band_divisor=int(mesh_divisor(mesh_xy)),
                )
            nb_win_pad = int(psi_L_nmu_win_canon.shape[1])
            psi_L_nmu_win = basis_L.pack_axis(psi_L_nmu_win_canon, 3)
            need_sll = (mode == "cur") or bool(cfg.report_residual)
            psi_L_mun_win = (
                None if single_face_ok
                else (_psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_L_nmu_win)
                      if need_sll else None)
            )
        stg.result(
            f"{'rotated' if (qp_rot is not None and not is_qp_rotated) else 'loaded'} "
            f"bands [{b_lo}:{b_hi}) on {nk_parent} parent k (mu_L={mu_L})"
        )

        # ---- Stage 3: Select / load / generate small basis R^S -----------
        stg.begin(3, "Small ISDF basis selection", name="downfold.stage_small_basis")
        psi_S_nmu_win_canon = None
        wfn_cache_active = False
        wfn_cache_nb = 0
        if mode == "overlap":
            cent_small_in = str(getattr(cfg, "centroids_file_small", "") or "").strip()
            _cache_hi = min(int(wfn.nbands), int(b_hi))
            _wfn_rot_ctx = (
                _rotated_wfn_context(wfn, qp_rot, mesh_xy)
                if qp_rot is not None else contextlib.nullcontext(False)
            )
            with _wfn_rot_ctx:
                _wfn_cache_ctx = (
                    _cached_wfn_window(wfn, mesh_xy, (int(b_lo), _cache_hi), bispinor=(ns == 4))
                    if not cent_small_in else contextlib.nullcontext(False)
                )
                with _wfn_cache_ctx as _wfn_cached:
                    wfn_cache_active = bool(_wfn_cached)
                    wfn_cache_nb = max(0, int(b_hi) - int(b_lo)) if wfn_cache_active else 0
                    with timing.section("downfold.select_overlap", announce=True, label="fresh small centroids"):
                        if cent_small_in:
                            loaded_S = _load_centroid_basis_rank0(
                                cent_small_in, fft_grid, sym=sym_use, mesh=mesh_xy)
                            indices_S = np.asarray(loaded_S.centroid_indices, dtype=np.int32)
                            lattice_S = tuple(int(v) for v in loaded_S.lattice)
                        else:
                            raw_mu = cfg.mu_small
                            if isinstance(raw_mu, str) and raw_mu.lower() == "auto":
                                target_n: int | str = "auto"
                            elif isinstance(raw_mu, str) and _MULT_RE.match(raw_mu):
                                mult = float(_MULT_RE.match(raw_mu).group(1))
                                n_win = max(int(window.left[1] - window.left[0]),
                                            int(window.right[1] - window.right[0]))
                                target_n = max(1, int(round(mult * n_win)))
                            else:
                                target_n = int(raw_mu)
                            indices_S, lattice_S = _generate_small_centroids_for_window(
                                wfn=wfn,
                                sym=sym_use,
                                window=window,
                                target_n=target_n,
                                mesh_xy=mesh_xy,
                                tolerance_mev=float(cfg.downfold_tolerance_mev),
                            )
                        mu_S = int(indices_S.shape[0])
                        mu_S_pad = int(padded_mu_extent(mu_S, mesh_xy))
                        keep_idx = np.empty((0,), dtype=np.int64)
                        sel = SelectionReport(
                            mu_large=mu_L, mu_small=mu_S, rcond=float(cfg.downfold_rcond),
                            select_tol=0.0, eigen_rank_pool=mu_S, select_rank=mu_S,
                            eigen_rank_kept=None, requested_auto=(str(cfg.mu_small).lower() == "auto"),
                            mu_small_requested=mu_S,
                        )
                    if psi_L_nmu_win is not psi_L_nmu_win_canon:
                        psi_L_nmu_win_canon.delete()

                    basis_S = PackedCentroidBasis.build(indices_S, sym_use, lattice_S, mesh_xy)
                    plan_S = build_centroid_k_unfold_plan(
                        sym_use, indices_S, lattice_S, mesh_xy,
                        nspinor=ns, parent_k_frac=parent_k_frac, layout=basis_S.layout)

                    # Sample psi^S directly from WFN.h5 (or rotated QSGW WFN context) ONLY on
                    # the retained band window [b_lo, b_hi).
                    with timing.section("downfold.sample_psi_small", announce=True, label="sample psi at small centroids"):
                        nb_win = int(b_hi - b_lo)
                        log.info(
                            f"  [downfold] sampling {'QSGW-rotated ' if qp_rot is not None else ''}"
                            f"psi^S on retained window [{b_lo}:{b_hi}) ({nb_win} of {nb_parent} parent bands)"
                        )
                        meta_S = SimpleNamespace(
                            nspinor=ns,
                            nk_tot=nk_tot,
                            fft_grid=fft_grid,
                            b_id_4_user=b_hi,
                            memory_per_device_gb=float(getattr(cfg, "memory_per_device_gb", 0.0) or 0.0),
                        )
                        _p_band = max(1, int(mesh_divisor(mesh_xy)))
                        band_chunk = max(
                            _p_band,
                            -(-_overlap_psi_band_chunk(nb_win_pad, mesh_xy) // _p_band) * _p_band,
                        )
                        loaded_psi_S = load_parent_psi_G(
                            wfn=wfn,
                            mesh_xy=mesh_xy,
                            meta=meta_S,
                            band_range=(b_lo, b_hi),
                            band_chunk=band_chunk,
                            centroid_indices=indices_S,
                            centroid_lattice=lattice_S,
                            placement="none",
                            bispinor=(ns == 4),
                            bispinor_lift=(LARGE_BLOCK_LIFT if ns == 4 else None),
                            k_domain=sym_use.parent_k_domain,
                            single_face=True,
                            print_fn=print_fn,
                        )
                        psi_S_nmu_win_canon, _ = loaded_psi_S.faces
                        if int(psi_S_nmu_win_canon.shape[1]) != nb_win_pad:
                            _psi_s_pad = _slice_band_window_nmu_program(
                                mesh_xy, nb_win, nb_win_pad
                            )(
                                psi_S_nmu_win_canon,
                                device_put_process_local(np.int32(0), NamedSharding(mesh_xy, P())),
                            )
                            psi_S_nmu_win_canon.delete()
                            psi_S_nmu_win_canon = _psi_s_pad
                        psi_S_nmu_win = basis_S.pack_axis(psi_S_nmu_win_canon, 3)
                        psi_S_mun_win = (
                            None if single_face_ok
                            else _psi_nmu_to_mun_program(
                                mesh_xy, P(None, None, "x", "y"))(psi_S_nmu_win)
                        )
        else:
            # mode == "cur":
            # - mu_small == "auto": size directly by true cancellation-free observable
            #   residual on W0_qmunu / V_qmunu at q=0 (+ 1 finite q) against downfold_tolerance_mev.
            # - explicit integer mu_small: orbit-closed pivoted-Cholesky subset on S_LL(q=0).
            is_cur_auto = (str(cfg.mu_small).strip().lower() == "auto")
            sym_perm_cur = (
                None if parent_tables is None
                else np.asarray(parent_tables.sym_perm)[:, :mu_L]
            )
            if is_cur_auto:
                with timing.section(
                    "downfold.select_cur_accuracy",
                    announce=True,
                    label="accuracy-sized CUR selection on observable probes",
                ):
                    q0_matches = np.flatnonzero(q_slots_full == 0)
                    q0_slot = int(q0_matches[0]) if q0_matches.size else 0
                    probe_slots = [q0_slot]
                    for _qs in range(n_q_disk):
                        if _qs != q0_slot:
                            probe_slots.append(_qs)
                            break
                    probe_q_fulls = [int(q_slots_full[_qs]) for _qs in probe_slots]
                    probe_names = tuple(
                        nm for nm in ("W0_qmunu", "V_qmunu") if nm in geom["present"]
                    )
                    if not probe_names and geom["present"]:
                        probe_names = (geom["present"][0],)

                    S_probe_packed = _pair_density_gram_parent_hoisted(
                        (None if single_face_ok else psi_L_mun_win),
                        psi_L_nmu_win,
                        window,
                        left_plan=plan_L,
                        right_plan=plan_L,
                        kgrid=kgrid,
                        mesh_xy=mesh_xy,
                        q_rows=probe_q_fulls,
                        band_offset=b_lo,
                        return_q_host_spill=False,
                    )
                    probe_items: list[tuple[str, jax.Array, dict[str, jax.Array]]] = []
                    probe_owned: list[jax.Array] = [S_probe_packed]
                    S_q0 = None
                    try:
                        with SlabIO(src, mode="r", mesh=mesh_xy) as probe_io:
                            for p_idx, (qs_i, qf_i) in enumerate(zip(probe_slots, probe_q_fulls)):
                                S_p_sl = (
                                    S_probe_packed if len(probe_slots) == 1
                                    else S_probe_packed[p_idx:p_idx + 1]
                                )
                                S_p_canon = _unpack_1q_gram(S_p_sl, basis_L, basis_L)
                                if S_p_sl is not S_probe_packed and S_p_sl is not S_p_canon:
                                    S_p_sl.delete()
                                if S_p_canon is not S_probe_packed:
                                    probe_owned.append(S_p_canon)
                                if p_idx == 0:
                                    S_q0 = jax.lax.with_sharding_constraint(
                                        S_p_canon[0], NamedSharding(mesh_xy, P("x", "y"))
                                    )
                                    probe_owned.append(S_q0)
                                ops_map: dict[str, jax.Array] = {}
                                for op_nm in probe_names:
                                    A_p = probe_io.read_slab(
                                        op_nm,
                                        shape=(1, mu_L_pad, mu_L_pad),
                                        valid_shape=(1, mu_L, mu_L),
                                        offset=(qs_i, 0, 0),
                                        dtype=np.complex128,
                                        mesh=mesh_xy,
                                        partition_spec=P(None, "x", "y"),
                                    )
                                    probe_owned.append(A_p)
                                    ops_map[op_nm] = A_p
                                probe_items.append((f"q_full={qf_i}", S_p_canon, ops_map))
                        keep_idx, sel = select_cur_centroids_by_accuracy(
                            S_q0,
                            probe_items,
                            tolerance_mev=float(cfg.downfold_tolerance_mev),
                            rcond=cfg.downfold_rcond,
                            select_tol=cfg.downfold_select_tol,
                            mesh_xy=mesh_xy,
                            mu_large_logical=mu_L,
                            nk_tot=nk_tot,
                            n_left=int(window.left[1] - window.left[0]),
                            sym_perm=sym_perm_cur,
                            print_fn=print_fn,
                        )
                    finally:
                        for _arr in probe_owned:
                            if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                _arr.delete()
            else:
                with timing.section("downfold.select_cur", announce=True, label="CUR selection on 1-q S_LL(q=0)"):
                    S_LL_q0_packed = _pair_density_gram_parent_hoisted(
                        (None if single_face_ok else psi_L_mun_win),
                        psi_L_nmu_win,
                        window,
                        left_plan=plan_L,
                        right_plan=plan_L,
                        kgrid=kgrid,
                        mesh_xy=mesh_xy,
                        q_rows=[0],
                        band_offset=b_lo,
                        return_q_host_spill=False,
                    )
                    S_LL_q0_canon = _unpack_1q_gram(S_LL_q0_packed, basis_L, basis_L)
                    if S_LL_q0_packed is not S_LL_q0_canon:
                        S_LL_q0_packed.delete()
                    S_q0 = jax.lax.with_sharding_constraint(
                        S_LL_q0_canon[0], NamedSharding(mesh_xy, P("x", "y")))
                    try:
                        keep_idx, sel = select_cur_centroids(
                            S_q0, cfg.mu_small, rcond=cfg.downfold_rcond,
                            select_tol=cfg.downfold_select_tol, mesh_xy=mesh_xy,
                            mu_large_logical=mu_L, print_fn=print_fn,
                            sym_perm=sym_perm_cur,
                            validate_ceiling=False,
                        )
                    finally:
                        if isinstance(S_q0, jax.Array) and not S_q0.is_deleted():
                            S_q0.delete()
                        if isinstance(S_LL_q0_canon, jax.Array) and not S_LL_q0_canon.is_deleted():
                            S_LL_q0_canon.delete()
            mu_S = int(sel.mu_small)
            mu_S_pad = int(padded_mu_extent(mu_S, mesh_xy))
            indices_S = np.asarray(centroids_L.centroid_indices[keep_idx], dtype=np.int32)
            lattice_S = tuple(int(v) for v in centroids_L.lattice)
            log.info(sel.describe())

            basis_S = PackedCentroidBasis.build(indices_S, sym_use, lattice_S, mesh_xy)
            plan_S = build_centroid_k_unfold_plan(
                sym_use, indices_S, lattice_S, mesh_xy,
                nspinor=ns, parent_k_frac=parent_k_frac, layout=basis_S.layout)

            psi_S_nmu_win_canon = slice_psi_chunk_y(psi_L_nmu_win_canon, keep_idx, mu_S_pad, mesh_xy)
            if psi_L_nmu_win is not psi_L_nmu_win_canon:
                psi_L_nmu_win_canon.delete()
            psi_S_nmu_win = basis_S.pack_axis(psi_S_nmu_win_canon, 3)
            if (not write_win_only) and (psi_S_nmu_win is not psi_S_nmu_win_canon):
                psi_S_nmu_win_canon.delete()
                psi_S_nmu_win_canon = None
            psi_S_mun_win = (
                None if single_face_ok
                else _psi_nmu_to_mun_program(
                    mesh_xy, P(None, None, "x", "y"))(psi_S_nmu_win)
            )

        # ---- Stage 4: Verify geometric orbit closure on R^S for Q_ibz ----
        # Use sym_wfn.sym_matrices (already sliced to [:ntran]; raw wfn.sym_matrices is 48-padded with zeros!).
        sym_mats_spatial = np.asarray(sym_wfn.sym_matrices)
        tnp_spatial = np.asarray(sym_wfn.translations)
        if is_parent_ibz and int(parent_tables.n_sym_spatial) < int(sym_mats_spatial.shape[0]):
            n_sp_par = int(parent_tables.n_sym_spatial)
            sym_mats_spatial = sym_mats_spatial[:n_sp_par]
            tnp_spatial = tnp_spatial[:n_sp_par]
        frac_S = rows_to_frac(indices_S, lattice_S)
        closure_verdict = verify_centroid_orbit_closure(
            frac_S,
            sym_mats_spatial,
            tnp=tnp_spatial,
            tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(lattice_S))),
        )
        store_child_wedge = False
        child_qirr_tables = None
        if is_parent_ibz:
            if not closure_verdict.closed:
                raise ValueError(
                    f"GATE downfold_small_centroids_not_orbit_closed: got: small centroid set "
                    f"(mu_S={mu_S}) has worst symmetry closure residual {closure_verdict.worst_residual:.3e}; "
                    "want: orbit-closed small centroids matching the parent Q_ibz wedge; "
                    "why: a non-orbit-closed child basis cannot carry native Q_ibz unfold tables; "
                    "fix: generate small centroids with crystal symmetries enabled (orbit-closed)."
                )
            has_parent_trs = (
                int(np.asarray(parent_tables.sym_perm).shape[0]) > int(parent_tables.n_sym_spatial)
            )
            perm_S, L_S = centroid_source_map_and_wrap(
                indices_S, sym_mats_spatial, tnp_spatial,
                np.asarray(lattice_S, dtype=np.int32), extend_trs=has_parent_trs, validate=True,
            )
            L_S_arr = np.asarray(L_S)
            L_S_dtype = (np.int8 if (L_S_arr.size == 0 or int(np.max(np.abs(L_S_arr))) <= 127) else np.int16)
            child_qirr_tables = QirrTables(
                irr_idx_q=np.asarray(parent_tables.irr_idx_q),
                sym_idx_q=np.asarray(parent_tables.sym_idx_q),
                q_irr_frac=np.asarray(parent_tables.q_irr_frac),
                sym_perm=np.asarray(perm_S, dtype=np.int32),
                L_table=L_S_arr.astype(L_S_dtype),
                n_sym_spatial=int(parent_tables.n_sym_spatial),
            )
            store_child_wedge = True

        emit_row(
            "small basis",
            f"mu_S={mu_S} ({mode}, {'orbit-closed Q_ibz' if store_child_wedge else 'full_bz'})",
        )
        stg.result(f"mu_S={mu_S} ({mode}, {'Q_ibz' if store_child_wedge else 'full_bz'})")

        # ---- Stage 4: 1-q Q_ibz overlap transfer & projection ------------
        stg.begin(4, "1-q Q_ibz overlap transfer & projection", name="downfold.stage_transfer")
        _wfn_layout_desc = (
            f"WFN host-cached ({wfn_cache_nb} bands)" if wfn_cache_active
            else "WFN streaming"
        )
        _downfold_layout = f"{_wfn_layout_desc} · transfer 1-q face"
        emit_row("layout", _downfold_layout)
        if not has_stages:
            log.info(f"  layout  {_downfold_layout}")
        # Optional W0_lr & zeta_q.h5 sources
        lr_src_path = explicit_lr_file
        if explicit_lr_file:
            lr_meta = read_lr_channels_meta(explicit_lr_file, mesh=mesh_xy)
        elif geom.get("has_w0_lr"):
            lr_src_path = src
            lr_meta = geom.get("w0_lr_meta")
        else:
            lr_meta = None
        if explicit_lr_file and lr_meta is None:
            raise ValueError(
                f"GATE downfold_w0_lr_file_missing_group: got: w0_lr_file={explicit_lr_file!r} "
                "has no W0_lr group; want: an HDF5 file carrying group W0_lr; "
                "why: w0_lr_file was explicitly specified to transport dressed long-range channels; "
                "fix: point w0_lr_file at a valid W0_lr sidecar (e.g. from reconstruct_w0_lr_sidecar) "
                "or unset w0_lr_file."
            )
        _parent_sys_dim = int(getattr(parent_gw_cfg, "sys_dim", 0) or 0)
        if lr_meta is None and _parent_sys_dim in (2, 3):
            log.warning(
                f"parent bundle {os.path.basename(src)} has no W0_lr group (sys_dim={_parent_sys_dim}); "
                "downfolded bundle will omit W0_lr (fine-grid BSE w_head_densify=srlr will refuse "
                "with GATE srlr_downfold)",
                extra=message(
                    "downfold_missing_w0_lr",
                    found=("W0_lr source", f"absent in {os.path.basename(src)} (sys_dim={_parent_sys_dim})"),
                    needs="parent W0_lr group or w0_lr_file sidecar to enable fine-grid BSE (srlr)",
                    fix="ensure parent GW persisted W0_lr, or run gw.downfold_run.reconstruct_w0_lr_sidecar and pass w0_lr_file",
                ),
            )
        lr_slot_by_qfull: dict[int, int] = {}
        q_slots_set = {int(q) for q in q_slots_full}
        if lr_meta is not None:
            _lr_bad = []
            if int(lr_meta.get("n_mu_logical", -1)) != int(mu_L):
                _lr_bad.append(f"n_mu_logical={lr_meta.get('n_mu_logical')} != {mu_L}")
            if _parent_sys_dim in (2, 3) and int(lr_meta.get("sys_dim", -1)) != _parent_sys_dim:
                _lr_bad.append(f"sys_dim={lr_meta.get('sys_dim')} != {_parent_sys_dim}")
            _parent_w0_ser = (geom.get("w0_provenance") or {}).get("W0_qmunu")
            _lr_ser = lr_meta.get("screening_diagrams")
            if _parent_w0_ser and _lr_ser and str(_lr_ser) != str(_parent_w0_ser):
                _lr_bad.append(f"screening_diagrams={_lr_ser!r} != parent {_parent_w0_ser!r}")
            _parent_w0_bt = ((geom.get("w0_provenance") or {}).get("w_band_tail")) or "off"
            _lr_bt = lr_meta.get("w_band_tail") or "off"
            if str(_lr_bt) != str(_parent_w0_bt):
                _lr_bad.append(f"w_band_tail={_lr_bt!r} != parent {_parent_w0_bt!r}")
            if lr_meta.get("centroid_md5") and str(lr_meta["centroid_md5"]) != str(parent_cent_md5_live):
                _lr_bad.append(f"centroid_md5={lr_meta['centroid_md5']!r} != {parent_cent_md5_live!r}")
            if lr_meta.get("wfn_fingerprint") and live_wfn_fp and str(lr_meta["wfn_fingerprint"]) != live_wfn_fp:
                _lr_bad.append(f"wfn_fingerprint={lr_meta['wfn_fingerprint']!r} != {live_wfn_fp!r}")
            if lr_meta.get("bvec") is not None:
                _bvec_wfn = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
                if not np.allclose(np.asarray(lr_meta["bvec"], dtype=np.float64), _bvec_wfn, rtol=1e-6, atol=1e-6):
                    _lr_bad.append("bvec mismatch vs WFN")
            if lr_meta.get("cell_volume") is not None:
                if not np.isclose(float(lr_meta["cell_volume"]), float(wfn.cell_volume), rtol=1e-6, atol=1e-6):
                    _lr_bad.append(
                        f"cell_volume={float(lr_meta['cell_volume']):.6g} != {float(wfn.cell_volume):.6g}")
            if lr_meta.get("coulomb_policy") is not None and parent_cp is not None:
                _lr_cp_bad = [
                    (k, s, r) for k, s, r in _cmp_df_cp(lr_meta["coulomb_policy"], parent_cp)
                    if k in ("sys_dim", "bare_coulomb_cutoff", "mc_average_vcoul_body", "use_bgw_vcoul")
                    and s not in ("<absent>", "") and r not in ("<absent>", "")
                ]
                if _lr_cp_bad:
                    _lr_bad.append("coulomb_policy mismatch: " + ", ".join(f"{k}:{s}!={r}" for k, s, r in _lr_cp_bad))
            if _lr_bad:
                raise ValueError(
                    f"GATE downfold_w0_lr_provenance: W0_lr source {lr_src_path!r} "
                    f"disagrees with parent bundle {src!r} ({'; '.join(_lr_bad)}); "
                    "fix: rebuild w0_lr_file from this exact parent restart bundle."
                )
            kg_arr = np.asarray(kgrid, dtype=np.int64)
            lr_q = np.asarray(lr_meta["q_frac"], dtype=np.float64)
            for si in range(int(lr_q.shape[0])):
                qi_xyz = np.rint(lr_q[si] * kg_arr).astype(np.int64) % kg_arr
                q_flat = int(qi_xyz[0] * (kg_arr[1] * kg_arr[2]) + qi_xyz[1] * kg_arr[2] + qi_xyz[2])
                lr_slot_by_qfull[q_flat] = si
            if len(lr_slot_by_qfull) != int(lr_meta["n_q"]) or not set(lr_slot_by_qfull).issubset(q_slots_set):
                raise ValueError(
                    f"GATE downfold_w0_lr_q_mismatch: got: W0_lr carries {len(lr_slot_by_qfull)}/{lr_meta['n_q']} "
                    f"q slots matching parent q_slots ({len(q_slots_set)}); want: every W0_lr q slot covered "
                    "by the parent restart's Q wedge; why: unvisited W0_lr/Ft rows would stay zero; "
                    "fix: ensure w0_lr_file was built for this exact parent restart bundle."
                )

        vq_lr_meta = geom.get("zeta_vq_lr_meta")
        vq_lr_slot_by_qfull: dict[int, int] = {}
        if vq_lr_meta is not None:
            if int(vq_lr_meta.get("n_rmu_logical", mu_L)) != mu_L:
                raise ValueError(
                    f"GATE downfold_zeta_vq_lr_mu_mismatch: parent zeta_vq_lr has "
                    f"n_rmu_logical={vq_lr_meta.get('n_rmu_logical')} != parent mu_L={mu_L}."
                )
            _kg_vq = np.asarray(kgrid, dtype=np.int64)
            _vq_q = np.asarray(vq_lr_meta["q_frac"], dtype=np.float64)
            for si in range(int(_vq_q.shape[0])):
                qi_xyz = np.rint(_vq_q[si] * _kg_vq).astype(np.int64) % _kg_vq
                q_flat = int(qi_xyz[0] * (_kg_vq[1] * _kg_vq[2]) + qi_xyz[1] * _kg_vq[2] + qi_xyz[2])
                vq_lr_slot_by_qfull[q_flat] = si
            if len(vq_lr_slot_by_qfull) != int(vq_lr_meta["n_q"]) or not set(vq_lr_slot_by_qfull).issubset(q_slots_set):
                raise ValueError(
                    f"GATE downfold_zeta_vq_lr_q_mismatch: got: zeta_vq_lr carries "
                    f"{len(vq_lr_slot_by_qfull)}/{vq_lr_meta['n_q']} q slots matching parent q_slots "
                    f"({len(q_slots_set)}); want: every zeta_vq_lr q slot covered by parent Q wedge."
                )

        # Optional sibling zeta.h5 / legacy zeta_q.h5 streaming (zero T_store!)
        from file_io.commit_state import agreed_path_exists
        from file_io.paths import resolve_interactions_path, resolve_zeta_path

        src_zeta_path = str(rank0_read_payload(
            src,
            stage="downfold.resolve_src_zeta",
            read=lambda: resolve_zeta_path(
                os.path.dirname(os.path.abspath(src)), mu_l=0, for_write=False
            ),
            mesh=mesh_xy,
        ))
        out_zeta_path = ""
        zl_src = None
        zeta_slot_by_qfull: dict[int, int] = {}
        zeta_ngkmax = 0
        zeta_nq = 0
        if agreed_path_exists(src_zeta_path, is_file=True, mesh=mesh_xy):
            hdr_z = _read_recorded_isdf_header_rank0(src_zeta_path, mesh=mesh_xy)
            _z_lat = hdr_z.centroid_lattice or fft_grid
            _z_cent_md5 = _centroid_table_md5(np.asarray(hdr_z.r_mu_fft_idx, dtype=np.int32), _z_lat, fft_grid)
            _z_fp = None
            if getattr(hdr_z, "fit_provenance", None):
                import json as _df_json
                try:
                    _z_pobj = _df_json.loads(str(hdr_z.fit_provenance))
                    if isinstance(_z_pobj, dict):
                        _z_fp = _z_pobj.get("wfn_fingerprint")
                except (ValueError, TypeError):
                    _z_fp = None
            _z_prov_bad = []
            if str(_z_cent_md5) != str(parent_cent_md5_live):
                _z_prov_bad.append(f"centroids_md5={_z_cent_md5!r} != parent {parent_cent_md5_live!r}")
            if _z_fp and live_wfn_fp and str(_z_fp) != live_wfn_fp:
                _z_prov_bad.append(f"wfn_fingerprint={_z_fp!r} != WFN {live_wfn_fp!r}")
            if _z_prov_bad:
                raise ValueError(
                    f"GATE downfold_sibling_zeta_provenance: sibling {src_zeta_path} "
                    f"disagrees with parent bundle ({'; '.join(_z_prov_bad)}); "
                    "fix: remove stale sibling zeta_q.h5 or regenerate it for this parent."
                )
            if hdr_z.zeta_layout == "G_flat" and bool(hdr_z.zeta_is_done) and int(hdr_z.n_rmu) == mu_L:
                zl_src = ZetaLoader(src_zeta_path, mesh=mesh_xy, centroid_lattice=hdr_z.centroid_lattice)
                zeta_nq = int(np.asarray(zl_src.ngk_per_q).shape[0])
                zeta_ngkmax = int(zl_src.ngkmax_zeta)
                z_perm = _zeta_q_to_restart_q(zl_src, kgrid, zeta_nq, n_q=nk_tot, print_fn=print_fn)
                for zi, qf in enumerate(z_perm):
                    zeta_slot_by_qfull[int(qf)] = int(zi)
                if len(zeta_slot_by_qfull) != zeta_nq or not set(zeta_slot_by_qfull).issubset(q_slots_set):
                    log.warning(
                        f"  [downfold/zeta] skipping sibling zeta_q.h5 ({zeta_nq} q rows) because "
                        f"it does not match parent restart q wedge ({n_q_disk} q rows).",
                        extra=message(
                            "downfold_sibling_zeta_q_mismatch",
                            found=("zeta_q.h5 q rows", f"{zeta_nq} not matching parent {n_q_disk}"),
                            needs="sibling zeta_q.h5 q wedge matching parent restart bundle",
                            fix="regenerate sibling zeta_q.h5 with matching q storage if downfolded zeta is needed",
                        ),
                    )
                    zl_src.close()
                    zl_src = None
                    zeta_slot_by_qfull.clear()
                else:
                    out_zeta_path = resolve_zeta_path(tmp_dir, mu_l=0, for_write=True)
                    staging_zeta = str(rank0_transaction(
                        out_zeta_path,
                        stage="downfold.reserve_zeta",
                        write=lambda: _reserve_staging_path(out_zeta_path),
                        return_value=True,
                    ))
                    small_z_hdr = IsdfHeader.build(
                        r_mu_fft_idx=indices_S,
                        fft_grid=fft_grid,
                        lattice=(None if tuple(lattice_S) == fft_grid else lattice_S),
                        density=hdr_z.density,
                        vertex_mu_L=int(hdr_z.vertex_mu_L),
                        zeta_layout="G_flat",
                        gvec_components=np.asarray(hdr_z.gvec_components),
                        ngk_per_q=np.asarray(hdr_z.ngk_per_q),
                        zeta_cutoff_ry=float(hdr_z.zeta_cutoff_ry),
                    )
                    def _init_out_zeta_file() -> None:
                        prestripe_new_file(
                            staging_zeta,
                            expected_bytes=int(zeta_nq) * int(mu_S) * int(zeta_ngkmax) * 16,
                            nranks=int(process_count()),
                        )
                        copy_mf_header(src_zeta_path, staging_zeta, dst_mode="w")
                        write_isdf_header(staging_zeta, small_z_hdr, mode="a")

                    rank0_transaction(
                        staging_zeta, stage="downfold.zeta_header", write=_init_out_zeta_file,
                    )
            else:
                log.warning(
                    f"  [downfold/zeta] skipping sibling {os.path.basename(src_zeta_path)}: "
                    f"layout={hdr_z.zeta_layout!r}, done={bool(hdr_z.zeta_is_done)}, "
                    f"n_rmu={int(hdr_z.n_rmu)} (expected layout='G_flat', done=True, n_rmu={mu_L}).",
                    extra=message(
                        "downfold_sibling_zeta_skipped",
                        found=(
                            "sibling zeta_q.h5",
                            f"layout={hdr_z.zeta_layout!r}, done={bool(hdr_z.zeta_is_done)}, n_rmu={int(hdr_z.n_rmu)}",
                        ),
                        needs=f"layout='G_flat', zeta_is_done=True, n_rmu={mu_L}",
                        fix="remove stale zeta_q.h5 or rerun Stage 1 with write_zeta_file=true if downfolded zeta is needed",
                    ),
                )

        # ---- Stage 6: Pre-create staged child bundle & run 1-q Q_ibz stream -----
        out_file = resolve_interactions_path(tmp_dir, n_rmu=mu_S, for_write=True)
        staging_out = str(rank0_transaction(
            out_file,
            stage="downfold.reserve_out",
            write=lambda: _reserve_staging_path(out_file),
            return_value=True,
        ))
        div = mesh_divisor(mesh_xy)
        mu_S_tag = padded_mu_axis(mu_S, div)
        band_tag = _loaded_band_axis(nb_parent, mesh_xy)

        g0_L_dev = None
        if geom.get("G0_mu_nu") is not None:
            g0_pad = np.zeros((mu_L_pad,), dtype=np.complex128)
            g0_pad[:mu_L] = np.asarray(geom["G0_mu_nu"], dtype=np.complex128)[:mu_L]
            g0_L_dev = device_put_process_local(g0_pad, NamedSharding(mesh_xy, P("y")))

        g0_S_dev = None
        g0_S_host = None
        head_wing_L_S = head_wing_R_S = None
        g0_from_zeta = None

        operands_fn, project_fn = congruence(mesh_xy)
        check_face_fn = _check_face_finite_herm_program(mesh_xy)
        fold_fn = _head_wing_fold_program(mesh_xy)
        wing_proj_fn = _head_wing_project_and_err_program(mesh_xy)
        px_m, py_m = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        world_m = max(1, px_m * py_m)
        reports = [None] * n_q_disk
        ev_all = np.zeros((n_q_disk, mu_S_pad), dtype=np.float64)
        res_names = tuple(n for n in ("W0_qmunu", "V_qmunu") if n in geom["present"]) if cfg.report_residual else ()
        eps = {n: np.full(n_q_disk, np.nan) for n in res_names}
        norms = {n: (np.full(n_q_disk, np.nan), np.full(n_q_disk, np.nan)) for n in res_names}

        w0_series = geom.get("w0_provenance", {}).get("W0_qmunu")
        w0_band_tail = (geom.get("w0_provenance") or {}).get("w_band_tail")
        expected_out_bytes = (
            len(geom["present"]) * n_q_disk * mu_S * mu_S * 16
            + nk_parent * nb_parent * ns * mu_S * 16
            + nk_tot * nb_parent * 8
            + (mu_S * 16 if g0_L_dev is not None else 0)
            + (int(lr_meta["n_q"]) * int(lr_meta["n_L"]) * mu_S * 16 if lr_meta is not None else 0)
            + (int(vq_lr_meta["n_q"]) * mu_S * int(vq_lr_meta["nG_lr"]) * 16 if vq_lr_meta is not None else 0)
        )

        try:
            with SlabIO(src, mode="r", mesh=mesh_xy) as src_io, \
                 SlabIO(staging_out, mode="w", mesh=mesh_xy, expected_bytes=expected_out_bytes) as dst_io:
                # Queue metadata attrs for SlabIO close
                dst_io.write_attr("restart_format_version", np.int64(RESTART_FORMAT_VERSION))
                dst_io.write_attr("psi_parent_k_rows", parent_k_rows.astype(np.int64))
                dst_io.write_attr("kgrid", np.asarray(kgrid, dtype=np.int64))
                dst_io.write_attr("n_rmu_logical", np.int64(mu_S))
                if geom.get("band_window") is not None:
                    bw = np.asarray(geom["band_window"], dtype=np.int64)
                    bw_split = (np.asarray(geom["band_window_split"], dtype=np.int64)
                                if geom.get("band_window_split") is not None
                                else np.asarray([bw[4], bw[4]], dtype=np.int64))
                    bw_car = bw.copy()
                    bw_car[4] = bw[0] + band_tag.carrier
                    dst_io.write_attr(BAND_WINDOW_SCHEMA_DATASET, np.int64(BAND_WINDOW_SCHEMA_VERSION))
                    dst_io.write_attr("band_window", bw)
                    dst_io.write_attr(BAND_WINDOW_CARRIER_DATASET, bw_car)
                    dst_io.write_attr("band_window_split", bw_split)
                # Stamp the child bundle's ACTUAL retained downfold window (absolute WFN
                # band indices) as zeta_fit_windows so bse_window refuses any BSE band window
                # outside the pair densities the downfold preserved.
                child_zfw = np.asarray(
                    [int(window.left[0]), int(window.left[1]),
                     int(window.right[0]), int(window.right[1])],
                    dtype=np.int64,
                )
                dst_io.write_attr(ZETA_FIT_WINDOWS_DATASET, child_zfw)
                dst_io.write_attr(
                    COULOMB_POLICY_DATASET,
                    np.asarray(format_coulomb_policy(geom.get("coulomb_policy") or {}).encode("utf-8"), dtype="S"),
                )
                if qp_rot is not None and not is_qp_rotated:
                    _child_fp = (
                        str(qp_src["wfn_fingerprint"])
                        if (isinstance(qp_src, dict) and qp_src.get("wfn_fingerprint"))
                        else live_wfn_fp
                    )
                    if _child_fp:
                        q0_r, q1_r = qp_rot["band_range"]
                        _child_qp_src = {
                            "schema": _QP_SRC_SCHEMA,
                            "wfn_fingerprint_scheme": _WFN_FP_SCHEME,
                            "wfn_fingerprint": _child_fp,
                            "qp_wfn_stamp": {
                                "scheme": _QP_WFN_SCHEME,
                                "band_start": int(q0_r),
                                "band_stop": int(q1_r),
                                "source": os.path.basename(str(qp_rot["path"])),
                            },
                        }
                        dst_io.write_attr(
                            QP_STATE_SOURCE_DATASET,
                            encode_qp_state_source_provenance(_child_qp_src),
                        )
                elif geom.get("qp_state_source") is not None:
                    dst_io.write_attr(
                        QP_STATE_SOURCE_DATASET,
                        encode_qp_state_source_provenance(geom["qp_state_source"]),
                    )
                if geom.get("charge_zeta_identity") is not None:
                    dst_io.write_attr(
                        _CZ_ID_DS,
                        _enc_cz_id(geom["charge_zeta_identity"]),
                    )
                _child_cent_md5 = _centroid_table_md5(indices_S, lattice_S, fft_grid)
                _child_art_id = _build_df_art_id(
                    wfn=wfn,
                    cfg=parent_gw_cfg,
                    sections=("wfn", "basis", "coulomb", "screening"),
                    extras={
                        "wfn": {"kgrid": kgrid, "nspinor": ns},
                        "basis": {
                            "n_rmu_charge": int(mu_S),
                            "centroids_charge_md5": _child_cent_md5,
                        },
                        "coulomb": {"policy": geom.get("coulomb_policy") or _cp_from_cfg(parent_gw_cfg)},
                        "screening": {"w_series": str(w0_series or "")},
                    },
                )
                import json as _df_art_json
                dst_io.write_attr(
                    _ART_ID_DS,
                    np.asarray(
                        _df_art_json.dumps(_child_art_id, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                        dtype="S",
                    ),
                )
                _zfit_meta = geom.get("zeta_fit_metadata") or {}
                if _zfit_meta.get("zeta_fit_provenance") is not None:
                    _zfp = _zfit_meta["zeta_fit_provenance"]
                    if isinstance(_zfp, dict):
                        _zfp_bytes = _df_art_json.dumps(
                            _zfp, sort_keys=True, separators=(",", ":")
                        ).encode("utf-8")
                    elif isinstance(_zfp, str):
                        _zfp_bytes = _zfp.encode("utf-8")
                    else:
                        _zfp_bytes = bytes(_zfp)
                    dst_io.write_attr(
                        ZETA_FIT_PROVENANCE_DATASET,
                        np.asarray(_zfp_bytes, dtype="S"),
                    )
                _child_zcut = _zfit_meta.get("zeta_cutoff_ry")
                if _child_zcut is None and vq_lr_meta is not None:
                    _child_zcut = vq_lr_meta.get("zeta_cutoff_ry")
                if _child_zcut is not None:
                    dst_io.write_attr(ZETA_CUTOFF_RY_DATASET, np.float64(_child_zcut))
                dst_io.write_attr(
                    R_MU_FFT_IDX_DATASET,
                    np.ascontiguousarray(indices_S, dtype=np.int32),
                )
                dst_io.stamp_dataset_attrs(
                    R_MU_FFT_IDX_DATASET,
                    {
                        "centroid_lattice": np.asarray(lattice_S, dtype=np.int64),
                        "fft_grid": np.asarray(fft_grid, dtype=np.int64),
                    },
                )
                _child_sym_mats = _zfit_meta.get("sym_matrices")
                if _child_sym_mats is None:
                    _child_sym_mats = sym_mats_spatial
                if _child_sym_mats is not None:
                    dst_io.write_attr(
                        SYM_MATRICES_DATASET,
                        np.ascontiguousarray(_child_sym_mats, dtype=np.int32),
                    )

                # Pre-create ALL large child datasets upfront with early_alloc=True
                _contig_targets: list[str] = []
                for name in geom["present"]:
                    t_attrs = _shape_receipt_attrs(
                        (n_q_disk, mu_S_pad, mu_S_pad), (n_q_disk, mu_S, mu_S),
                        axis_receipts=[(1, mu_S_tag), (2, mu_S_tag)],
                    )
                    if name == "V_qmunu":
                        t_attrs["V_ready"] = True
                    elif name == "W0_qmunu":
                        t_attrs["W0_ready"] = True
                        if w0_series is not None:
                            t_attrs[W_SERIES_ATTR] = str(w0_series)
                        if w0_band_tail is not None:
                            t_attrs["w_band_tail"] = str(w0_band_tail)
                    dst_io.create_dataset(name, shape=(n_q_disk, mu_S, mu_S),
                                          dtype=np.complex128, attrs=t_attrs, early_alloc=True)
                    _contig_targets.append(name)

                psi_attrs = _shape_receipt_attrs(
                    (nk_parent, band_tag.carrier, ns, mu_S_pad),
                    (nk_parent, nb_parent, ns, mu_S),
                    axis_receipts=[(1, band_tag), (3, mu_S_tag)],
                )
                psi_attrs["psi_layout"] = "face"
                dst_io.create_dataset("psi_parent_y", shape=(nk_parent, nb_parent, ns, mu_S),
                                      dtype=np.complex128, attrs=psi_attrs, early_alloc=True)
                _contig_targets.append("psi_parent_y")

                enk_host = np.array(geom["enk_full"], dtype=np.float64, copy=True)
                if qp_rot is not None and not is_qp_rotated:
                    q0_r, q1_r = qp_rot["band_range"]
                    enk_host[:, q0_r - b0_parent : q1_r - b0_parent] = qp_rot["E_qp_nk_rydberg"]
                enk_attrs = _shape_receipt_attrs(
                    (nk_tot, band_tag.carrier), (nk_tot, nb_parent),
                    axis_receipts=[(1, band_tag)],
                )
                dst_io.write_attr("enk_full", enk_host)
                dst_io.stamp_dataset_attrs("enk_full", enk_attrs)

                g0_attrs = None
                if g0_L_dev is not None:
                    g0_attrs = _shape_receipt_attrs((mu_S_pad,), (mu_S,), axis_receipts=[(0, mu_S_tag)])
                else:
                    log.warning(
                        f"  [downfold] parent restart {os.path.basename(src)} lacks G0_mu_nu; "
                        "child bundle will omit G0_mu_nu (downstream BSE q=0 head may refuse).",
                        extra=message(
                            "downfold_parent_missing_g0",
                            found=("G0_mu_nu", "absent in parent restart"),
                            needs="G0_mu_nu in parent restart for BSE q=0 head correction",
                            fix="verify parent Stage 1 restart wrote G0_mu_nu",
                        ),
                    )

                if lr_meta is not None:
                    dst_io.create_dataset(
                        f"{LR_CHANNELS_GROUP}/Ft",
                        shape=(int(lr_meta["n_q"]), int(lr_meta["n_L"]), mu_S),
                        dtype=np.complex128,
                        early_alloc=True,
                    )
                    _contig_targets.append(f"{LR_CHANNELS_GROUP}/Ft")
                if vq_lr_meta is not None:
                    dst_io.create_dataset(
                        f"{ZETA_VQ_LR_GROUP}/zeta",
                        shape=(int(vq_lr_meta["n_q"]), mu_S, int(vq_lr_meta["nG_lr"])),
                        dtype=np.complex128,
                        early_alloc=True,
                    )
                    _contig_targets.append(f"{ZETA_VQ_LR_GROUP}/zeta")

                # Prepare pure-POSIX async_contig writes ONCE across all large child datasets
                if _contig_targets and hasattr(dst_io, "prepare_contig_write"):
                    dst_io.prepare_contig_write(tuple(_contig_targets))

                # Write child psi_parent_y in dynamic <= 256 MiB/rank strips in BOTH overlap & cur modes
                with timing.section("downfold.write_psi", announce=True, label="write child psi_parent_y"):
                    b_div = int(np.lcm(px_m, py_m))
                    if write_win_only:
                        nb_win_w = int(b_hi - b_lo)
                        per_band_ov = max(1, (nk_parent * ns * mu_S_pad * 16) // world_m)
                        b_chunk_ov = max(
                            b_div,
                            (max(1, _PSI_WRITE_STRIP_BYTES // per_band_ov) // b_div) * b_div,
                        )
                        if nb_win_w <= b_chunk_ov:
                            dst_io.write_slab(
                                "psi_parent_y", psi_S_nmu_win_canon,
                                offset=(0, b_lo - b0_parent, 0, 0),
                                global_shape=(nk_parent, nb_parent, ns, mu_S),
                                valid_shape=(nk_parent, nb_win_w, ns, mu_S),
                                async_contig=True,
                                overlap=True,
                                delete=False,
                            )
                            if not writer_d2h_done_on_submit(dst_io):
                                dst_io.sync_writes()
                        else:
                            rep_sh_ov = NamedSharding(mesh_xy, P())
                            for bc0 in range(0, nb_win_w, b_chunk_ov):
                                bc1 = min(nb_win_w, bc0 + b_chunk_ov)
                                n_loc = bc1 - bc0
                                n_pad_c = int(padded_axis(n_loc, b_div, name="overlap psi chunk").carrier)
                                psi_c_ov = _slice_band_window_nmu_program(
                                    mesh_xy, n_loc, n_pad_c,
                                )(
                                    psi_S_nmu_win_canon,
                                    device_put_process_local(np.int32(bc0), rep_sh_ov),
                                )
                                use_del = writer_d2h_done_on_submit(dst_io)
                                dst_io.write_slab(
                                    "psi_parent_y", psi_c_ov,
                                    offset=(0, b_lo - b0_parent + bc0, 0, 0),
                                    global_shape=(nk_parent, nb_parent, ns, mu_S),
                                    valid_shape=(nk_parent, n_loc, ns, mu_S),
                                    async_contig=True,
                                    overlap=True,
                                    delete=use_del,
                                )
                                if not use_del:
                                    dst_io.sync_writes()
                                    psi_c_ov.delete()
                        if psi_S_nmu_win is not psi_S_nmu_win_canon:
                            psi_S_nmu_win_canon.delete()
                        psi_S_nmu_win_canon = None
                    else:
                        per_band_cur = max(1, (nk_parent * ns * (mu_L_pad + mu_S_pad) * 16) // world_m)
                        b_chunk = max(
                            b_div,
                            (max(1, _PSI_WRITE_STRIP_BYTES // per_band_cur) // b_div) * b_div,
                        )
                        pop_rel_lo = int(pop_lo - b0_parent)
                        pop_rel_hi = int(pop_hi - b0_parent)
                        for bc0 in range(pop_rel_lo, pop_rel_hi, b_chunk):
                            bc1 = min(pop_rel_hi, bc0 + b_chunk)
                            n_loc = bc1 - bc0
                            n_pad_c = int(padded_axis(n_loc, b_div, name="cur psi chunk").carrier)
                            psi_c_L = src_io.read_slab(
                                "psi_parent_y",
                                shape=(nk_parent, n_pad_c, ns, mu_L_pad),
                                valid_shape=(nk_parent, n_loc, ns, mu_L),
                                offset=(0, bc0, 0, 0),
                                dtype=np.complex128,
                                mesh=mesh_xy,
                                partition_spec=P(None, "x", None, "y"),
                            )
                            psi_c_S = slice_psi_chunk_y(psi_c_L, keep_idx, mu_S_pad, mesh_xy)
                            psi_c_L.delete()
                            use_del = writer_d2h_done_on_submit(dst_io)
                            dst_io.write_slab(
                                "psi_parent_y", psi_c_S,
                                offset=(0, bc0, 0, 0),
                                global_shape=(nk_parent, nb_parent, ns, mu_S),
                                valid_shape=(nk_parent, n_loc, ns, mu_S),
                                async_contig=True,
                                overlap=True,
                                delete=use_del,
                            )
                            if not use_del:
                                dst_io.sync_writes()
                                psi_c_S.delete()

                # Optional external lr_io & dst_zeta_io handles (ExitStack guarantees
                # exception propagation onto dst_zeta_io._context_error and zero fd leaks).
                with contextlib.ExitStack() as _io_stack:
                    ext_lr_io = (
                        _io_stack.enter_context(SlabIO(lr_src_path, mode="r", mesh=mesh_xy))
                        if (lr_meta is not None and os.path.abspath(lr_src_path) != os.path.abspath(src))
                        else None
                    )
                    dst_zeta_io = (
                        _io_stack.enter_context(SlabIO(staging_zeta, mode="a", mesh=mesh_xy))
                        if (zl_src is not None and staging_zeta)
                        else None
                    )
                    z_contract_q = z_slice_g0 = zero_i32 = None
                    if dst_zeta_io is not None or vq_lr_meta is not None:
                        z_contract_q, z_slice_g0 = _downfold_zeta_kernels(
                            mesh_xy, mu_L, scatter_xy=(mu_S_pad % world_m == 0),
                        )
                        rep_sh = NamedSharding(mesh_xy, P())
                        zero_i32 = device_put_process_local(np.int32(0), rep_sh)
                    if dst_zeta_io is not None:
                        dst_zeta_io.create_dataset(
                            "zeta_q_G",
                            shape=(zeta_nq, mu_S, zeta_ngkmax),
                            dtype=np.complex128,
                            early_alloc=True,
                        )
                        if hasattr(dst_zeta_io, "prepare_contig_write"):
                            dst_zeta_io.prepare_contig_write(("zeta_q_G",))

                    lr_reader = ext_lr_io if ext_lr_io is not None else src_io
                    ft_fin_fn = (
                        _all_finite_program(
                            mesh_xy,
                            P(None, None, ("x", "y")) if (mu_S_pad % world_m == 0) else P(None, None, None),
                        )
                        if lr_meta is not None else None
                    )

                    # ---- THE FUSED 1-q Q_ibz STREAMING LOOP ------------------
                    # Hoist pair_density_gram_parent ONCE across all q_slots_full
                    # into QHostSpill or QDiskSpill (1x psi_parent + host-RAM tiering).
                    from common.collectives import (
                        is_q_spill as _is_q_spill,
                        is_host_spill as _is_host_spill,
                        release_host_spill as _release_host_spill,
                        release_q_slice as _release_q_slice,
                        slice_host_spill as _slice_host_spill,
                    )
                    from file_io.restart_bundle import write_1q_face_sharded
                    _gram_spill = bool(n_q_disk > 1)
                    if _gram_spill:
                        _ss_qm = float(n_q_disk * int(basis_S.n_packed) * int(basis_S.n_packed) * 16) / float(world_m)
                        _sl_qm = float(n_q_disk * int(basis_S.n_packed) * int(basis_L.n_packed) * 16) / float(world_m)
                        _ll_qm = (
                            float(n_q_disk * int(basis_L.n_packed) * int(basis_L.n_packed) * 16) / float(world_m)
                            if cfg.report_residual else 0.0
                        )
                        _df_is_cpu, _df_host_cap = _downfold_host_budget_per_rank(mesh_xy, host_fraction=0.50)
                        _disk_ss = _should_use_disk_q_spill_for_downfold(
                            _ss_qm, mesh_xy, live_host_bytes=0.0,
                            is_cpu=_df_is_cpu, host_budget_bytes=_df_host_cap,
                        )
                        _live_h = 0.0 if _disk_ss else _ss_qm
                        _disk_sl = _should_use_disk_q_spill_for_downfold(
                            _sl_qm, mesh_xy, live_host_bytes=_live_h,
                            is_cpu=_df_is_cpu, host_budget_bytes=_df_host_cap,
                        )
                        _live_h += 0.0 if _disk_sl else _sl_qm
                        _disk_ll = (
                            _should_use_disk_q_spill_for_downfold(
                                _ll_qm, mesh_xy, live_host_bytes=_live_h,
                                is_cpu=_df_is_cpu, host_budget_bytes=_df_host_cap,
                            )
                            if cfg.report_residual else False
                        )
                    else:
                        _disk_ss = _disk_sl = _disk_ll = False
                    S_SS_all = None
                    S_SL_all = None
                    S_LL_all = None
                    try:
                        with timing.section("downfold.gram_hoisted", announce=True,
                                            label=f"hoisted pair-density Grams ({n_q_disk} q)"):
                            S_SS_all = _pair_density_gram_parent_hoisted(
                                (None if single_face_ok else psi_S_mun_win),
                                psi_S_nmu_win, window,
                                left_plan=plan_S, right_plan=plan_S,
                                kgrid=kgrid, mesh_xy=mesh_xy,
                                q_rows=q_slots_full, band_offset=b_lo,
                                return_q_host_spill=_gram_spill,
                                use_disk_spill=_disk_ss,
                                disk_spill_dir=tmp_dir,
                            )
                            S_SL_all = _pair_density_gram_parent_hoisted(
                                (psi_S_nmu_win if single_face_ok else psi_S_mun_win),
                                psi_L_nmu_win, window,
                                left_plan=plan_S, right_plan=plan_L,
                                kgrid=kgrid, mesh_xy=mesh_xy,
                                q_rows=q_slots_full, band_offset=b_lo,
                                return_q_host_spill=_gram_spill,
                                use_disk_spill=_disk_sl,
                                disk_spill_dir=tmp_dir,
                            )
                            if cfg.report_residual:
                                S_LL_all = _pair_density_gram_parent_hoisted(
                                    (None if single_face_ok else psi_L_mun_win),
                                    psi_L_nmu_win, window,
                                    left_plan=plan_L, right_plan=plan_L,
                                    kgrid=kgrid, mesh_xy=mesh_xy,
                                    q_rows=q_slots_full, band_offset=b_lo,
                                    return_q_host_spill=_gram_spill,
                                    use_disk_spill=_disk_ll,
                                    disk_spill_dir=tmp_dir,
                                )

                        with timing.section("downfold.transfer_1q", announce=True,
                                            label=f"1-q streaming transfer ({n_q_disk} q)"):
                            present_names = tuple(geom["present"])
                            from common.gpu_utils import host_bytes_per_process
                            _raw_pf_avail = float(host_bytes_per_process(0.9))
                            _df_pf_avail = (
                                _raw_pf_avail / float(max(1, len(present_names)))
                                if (math.isfinite(_raw_pf_avail) and _raw_pf_avail < 1e18)
                                else None
                            )
                            from file_io._rank_local_scratch import capped_stripe_workers
                            _df_pf_threads = capped_stripe_workers(max(1, 4 // max(1, len(present_names))))
                            df_sched = [
                                (qs, nm)
                                for qs in range(n_q_disk)
                                for nm in present_names
                            ]
                            with contextlib.ExitStack() as pf_stack:
                                pf_by_name = {
                                    nm: pf_stack.enter_context(
                                        src_io.open_prefetch(
                                            nm,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, mu_L_pad, mu_L_pad),
                                            dtype=np.complex128,
                                            max_inflight=1,
                                            io_threads=_df_pf_threads,
                                            host_avail_bytes=_df_pf_avail,
                                        )
                                    )
                                    for nm in present_names
                                }
                                next_tok = None
                                if df_sched:
                                    qs0, nm0 = df_sched[0]
                                    next_tok = pf_by_name[nm0].submit(
                                        offset=(qs0, 0, 0),
                                        valid_shape=(1, mu_L, mu_L),
                                    )
                                sched_idx = 0
                                zeta_chunk_bytes = (
                                    _effective_zeta_g_chunk_bytes()
                                    if (dst_zeta_io is not None or vq_lr_meta is not None) else None
                                )
                                if n_q_disk > 0:
                                    for _g_sp in (S_SS_all, S_SL_all, S_LL_all):
                                        if _g_sp is not None and _is_q_spill(_g_sp):
                                            _g_sp.prefetch(0)
                                from common.progress import LoopProgress
                                _q_prog = LoopProgress(
                                    n_q_disk,
                                    title="1-q Q_ibz overlap transfer & projection",
                                    item_name="q-point",
                                    max_updates=10,
                                    quiet_single=True,
                                ).start()
                                for q_slot in range(n_q_disk):
                                    q_full = int(q_slots_full[q_slot])

                                    if _is_host_spill(S_SS_all):
                                        S_SS_p = _slice_host_spill(S_SS_all, q_slot, q_slot + 1)
                                        if _is_q_spill(S_SS_all):
                                            _release_q_slice(S_SS_all, q_slot, q_slot + 1)
                                            if q_slot + 1 < n_q_disk:
                                                S_SS_all.prefetch(q_slot + 1)
                                        owns_ss_p = True
                                    else:
                                        S_SS_p = S_SS_all if n_q_disk == 1 else S_SS_all[q_slot:q_slot + 1]
                                        owns_ss_p = (S_SS_p is not S_SS_all)
                                    S_SS_q = _unpack_1q_gram(S_SS_p, basis_S, basis_S)
                                    if S_SS_p is not S_SS_q and owns_ss_p:
                                        S_SS_p.delete()

                                    if _is_host_spill(S_SL_all):
                                        S_SL_p = _slice_host_spill(S_SL_all, q_slot, q_slot + 1)
                                        if _is_q_spill(S_SL_all):
                                            _release_q_slice(S_SL_all, q_slot, q_slot + 1)
                                            if q_slot + 1 < n_q_disk:
                                                S_SL_all.prefetch(q_slot + 1)
                                        owns_sl_p = True
                                    else:
                                        S_SL_p = S_SL_all if n_q_disk == 1 else S_SL_all[q_slot:q_slot + 1]
                                        owns_sl_p = (S_SL_p is not S_SL_all)
                                    S_SL_q = _unpack_1q_gram(S_SL_p, basis_S, basis_L)
                                    if S_SL_p is not S_SL_q and owns_sl_p:
                                        S_SL_p.delete()

                                    T_q, _, rep_q, ev_q = build_transfer(
                                        S_SS_q, S_SL_q, mesh_xy, rcond=cfg.downfold_rcond,
                                        print_fn=print_fn, announce=False,
                                    )
                                    if S_SL_q is not S_SL_all:
                                        S_SL_q.delete()
                                    reports[q_slot] = rep_q[0]
                                    ev_all[q_slot] = ev_q[0]
                                    ops_q = operands_fn(T_q, T_q)

                                    # At q=0, transport head vector & head wings BEFORE projecting
                                    # W0_qmunu so we can verify L_S W_S(0) R_S == L_L W_L(0) R_L
                                    # while W_L(0) and W_S(0) are both live on GPU.
                                    L_L_dev = R_L_dev = L_S_dev = R_S_dev = None
                                    L_proj_dev = R_proj_dev = wing_err_dev = None
                                    if q_full == 0:
                                        if g0_L_dev is not None:
                                            g0_S_dev = transform_head_vector(g0_L_dev, T_q, 0, mesh_xy)
                                            g0_S_host = np.asarray(
                                                gather_to_host(g0_S_dev), dtype=np.complex128
                                            ).ravel()
                                            g0_S_dev.delete()
                                            g0_S_dev = None
                                            if not np.all(np.isfinite(g0_S_host[:mu_S])):
                                                raise ValueError(
                                                    "GATE downfold_nonfinite: got: non-finite entries in "
                                                    "downfolded G0_mu_nu at q=0; want: all finite; "
                                                    "why: NaN/Inf in G0_mu_nu corrupts BSE q=0 head; "
                                                    "fix: inspect parent G0_mu_nu and transfer solve."
                                                )
                                        if (geom.get("head_wing_L") is not None
                                                and geom.get("head_wing_R") is not None):
                                            head_wing_L_S, head_wing_R_S = transform_head_wings(
                                                geom["head_wing_L"], geom["head_wing_R"], T_q, mesh_xy,
                                                mu_L_logical=mu_L, mu_S_logical=mu_S,
                                            )
                                            if not (np.all(np.isfinite(head_wing_L_S))
                                                    and np.all(np.isfinite(head_wing_R_S))):
                                                raise ValueError(
                                                    "GATE downfold_nonfinite: got: non-finite entries in "
                                                    "downfolded head_wing_L/R at q=0; want: all finite; "
                                                    "why: NaN/Inf in head wings corrupts q->0 head/wings; "
                                                    "fix: inspect parent head_wing_L/R and transfer solve."
                                                )
                                            L_L_pad = np.zeros((3, mu_L_pad), dtype=np.complex128)
                                            R_L_pad = np.zeros((mu_L_pad, 3), dtype=np.complex128)
                                            L_L_pad[:, :mu_L] = np.asarray(geom["head_wing_L"], dtype=np.complex128)[:, :mu_L]
                                            R_L_pad[:mu_L, :] = np.asarray(geom["head_wing_R"], dtype=np.complex128)[:mu_L, :]
                                            L_S_pad = np.zeros((3, mu_S_pad), dtype=np.complex128)
                                            R_S_pad = np.zeros((mu_S_pad, 3), dtype=np.complex128)
                                            L_S_pad[:, :mu_S] = np.asarray(head_wing_L_S, dtype=np.complex128)[:, :mu_S]
                                            R_S_pad[:mu_S, :] = np.asarray(head_wing_R_S, dtype=np.complex128)[:mu_S, :]
                                            sh_lx = NamedSharding(mesh_xy, P(None, "x") if px_m == py_m else P())
                                            sh_ry = NamedSharding(mesh_xy, P("y", None) if px_m == py_m else P())
                                            L_L_dev = device_put_process_local(L_L_pad, sh_lx)
                                            R_L_dev = device_put_process_local(R_L_pad, sh_ry)
                                            L_S_dev = device_put_process_local(L_S_pad, sh_lx)
                                            R_S_dev = device_put_process_local(R_S_pad, sh_ry)
                                            L_proj_dev, R_proj_dev, wing_err_dev = wing_proj_fn(
                                                T_q, L_S_dev, R_S_dev, L_L_dev, R_L_dev,
                                            )

                                    S_LL_q = None
                                    if cfg.report_residual:
                                        if _is_host_spill(S_LL_all):
                                            S_LL_p = _slice_host_spill(S_LL_all, q_slot, q_slot + 1)
                                            if _is_q_spill(S_LL_all):
                                                _release_q_slice(S_LL_all, q_slot, q_slot + 1)
                                                if q_slot + 1 < n_q_disk:
                                                    S_LL_all.prefetch(q_slot + 1)
                                            owns_ll_p = True
                                        else:
                                            S_LL_p = S_LL_all if n_q_disk == 1 else S_LL_all[q_slot:q_slot + 1]
                                            owns_ll_p = (S_LL_p is not S_LL_all)
                                        S_LL_q = _unpack_1q_gram(S_LL_p, basis_L, basis_L)
                                        if S_LL_p is not S_LL_q and owns_ll_p:
                                            S_LL_p.delete()

                                    try:
                                        for name in present_names:
                                            tok_cur = next_tok
                                            next_tok = None
                                            A_L_q = pf_by_name[name].get(tok_cur)
                                            sched_idx += 1
                                            if sched_idx < len(df_sched):
                                                nq_s, n_nm = df_sched[sched_idx]
                                                next_tok = pf_by_name[n_nm].submit(
                                                    offset=(nq_s, 0, 0),
                                                    valid_shape=(1, mu_L, mu_L),
                                                )
                                            A_S_q = project_fn(A_L_q, *ops_q)
                                            fin_dev, herm_dev, abs_dev = check_face_fn(A_S_q)
                                            want_res = bool(cfg.report_residual and name in res_names)
                                            want_fold = bool(
                                                q_full == 0 and name == "W0_qmunu"
                                                and L_L_dev is not None and L_S_dev is not None
                                            )
                                            if want_res:
                                                nL_dev = observable_norm2(A_L_q, S_LL_q, mesh_xy)
                                                nS_dev = observable_norm2(A_S_q, S_SS_q, mesh_xy)
                                            else:
                                                nL_dev = nS_dev = None
                                            if want_fold:
                                                fold_L_dev = fold_fn(A_L_q, L_L_dev, R_L_dev)
                                                fold_L_proj_dev = fold_fn(A_L_q, L_proj_dev, R_proj_dev)
                                                fold_S_dev = fold_fn(A_S_q, L_S_dev, R_S_dev)
                                            else:
                                                fold_L_dev = fold_L_proj_dev = fold_S_dev = None

                                            # Single paired device_get for face gates + residual norms + head-wing fold
                                            pull_items = [fin_dev, herm_dev, abs_dev]
                                            if want_res:
                                                pull_items.extend([nL_dev, nS_dev])
                                            if want_fold:
                                                pull_items.extend([fold_L_dev, fold_L_proj_dev, fold_S_dev, wing_err_dev])
                                            pulled = jax.device_get(tuple(pull_items))
                                            for _d in pull_items:
                                                if isinstance(_d, jax.Array) and not _d.is_deleted():
                                                    _d.delete()
                                            if want_fold:
                                                wing_err_dev = None
                                            fin_h = int(np.asarray(pulled[0]))
                                            herm_h = float(np.asarray(pulled[1]))
                                            abs_h = float(np.asarray(pulled[2]))
                                            p_idx = 3
                                            if want_res:
                                                nL_val = float(np.asarray(pulled[p_idx])[0])
                                                nS_val = float(np.asarray(pulled[p_idx + 1])[0])
                                                p_idx += 2
                                                norms[name][0][q_slot] = nL_val
                                                norms[name][1][q_slot] = nS_val
                                                ratio = (nS_val / nL_val) if nL_val > 0.0 else np.nan
                                                eps[name][q_slot] = (
                                                    float(np.sqrt(max(0.0, 1.0 - ratio)))
                                                    if np.isfinite(ratio) else np.nan
                                                )
                                            if want_fold:
                                                fold_L_h = np.asarray(pulled[p_idx], dtype=np.complex128)
                                                fold_L_proj_h = np.asarray(pulled[p_idx + 1], dtype=np.complex128)
                                                fold_S_h = np.asarray(pulled[p_idx + 2], dtype=np.complex128)
                                                wing_proj_err = float(np.asarray(pulled[p_idx + 3]))
                                            else:
                                                fold_L_h = fold_L_proj_h = fold_S_h = None
                                                wing_proj_err = 0.0

                                            A_L_q.delete()

                                            if not fin_h or not math.isfinite(herm_h) or not math.isfinite(abs_h):
                                                A_S_q.delete()
                                                raise ValueError(
                                                    f"GATE downfold_nonfinite: got: non-finite entries in projected "
                                                    f"{name} at q_slot={q_slot} (q_full={q_full}); want: all finite; "
                                                    "why: NaN/Inf in projected interaction would corrupt the child bundle; "
                                                    "fix: inspect parent tensor and transfer conditioning."
                                                )
                                            if herm_h > _FACE_HERM_REL_TOL * max(abs_h, 1.0):
                                                A_S_q.delete()
                                                raise ValueError(
                                                    f"GATE downfold_non_hermitian: got: projected {name} at "
                                                    f"q_slot={q_slot} (q_full={q_full}) has max|A-A^H|={herm_h:.3e} "
                                                    f"(max|A|={abs_h:.3e}, rel={herm_h / max(abs_h, 1e-300):.3e} > "
                                                    f"{_FACE_HERM_REL_TOL:g}); want: Hermitian static V/W0; "
                                                    "why: congruence T A T^H must preserve Hermiticity; "
                                                    "fix: verify parent V/W0 Hermiticity and downfold transfer."
                                                )
                                            if want_fold:
                                                if not (
                                                    np.all(np.isfinite(fold_L_h))
                                                    and np.all(np.isfinite(fold_L_proj_h))
                                                    and np.all(np.isfinite(fold_S_h))
                                                    and math.isfinite(wing_proj_err)
                                                ):
                                                    A_S_q.delete()
                                                    raise ValueError(
                                                        "GATE downfold_nonfinite: got: non-finite q=0 head-wing "
                                                        "Schur fold L W(0) R; want: finite 3x3 fold tensor."
                                                    )
                                                alg_denom = max(float(np.linalg.norm(fold_L_proj_h)), 1e-30)
                                                rel_alg = float(np.linalg.norm(fold_S_h - fold_L_proj_h)) / alg_denom
                                                raw_denom = max(float(np.linalg.norm(fold_L_h)), 1e-30)
                                                rel_raw = float(np.linalg.norm(fold_S_h - fold_L_h)) / raw_denom
                                                if not math.isfinite(rel_alg) or rel_alg > _HEAD_WING_FOLD_TOL:
                                                    A_S_q.delete()
                                                    raise ValueError(
                                                        f"GATE downfold_head_wing_fold_mismatch: got: q=0 algebraic "
                                                        f"Schur fold rel diff ||L_S W_S(0) R_S - (L_S T_0) W_L(0) (T_0^H R_S)|| "
                                                        f"/ ref = {rel_alg:.3e}; want: <= {_HEAD_WING_FOLD_TOL:g}; "
                                                        "why: covariant head-wing transport violated congruence identity; "
                                                        "fix: inspect W0_qmunu(0), head_wing_L/R, and transfer solve."
                                                    )
                                                if wing_proj_err <= _HEAD_WING_FOLD_TOL and (
                                                    not math.isfinite(rel_raw) or rel_raw > _HEAD_WING_FOLD_TOL
                                                ):
                                                    A_S_q.delete()
                                                    raise ValueError(
                                                        f"GATE downfold_head_wing_fold_mismatch: got: q=0 exact-span "
                                                        f"Schur fold rel diff ||L_S W_S(0) R_S - L_L W_L(0) R_L|| / "
                                                        f"||L_L W_L(0) R_L|| = {rel_raw:.3e} (wing_proj_err={wing_proj_err:.3e}); "
                                                        f"want: <= {_HEAD_WING_FOLD_TOL:g}; "
                                                        "why: child head_wing_L/R and W0_qmunu(0) failed to reproduce "
                                                        "parent q->0 head fold; fix: inspect parent head wings and transfer."
                                                    )
                                                log.info(
                                                    f"  [downfold/wings] q=0 Schur fold gate PASSED "
                                                    f"(alg={rel_alg:.2e}, raw={rel_raw:.2e}, wing_proj={wing_proj_err:.2e})"
                                                )

                                            if (writer_d2h_done_on_submit(dst_io)
                                                    and int(A_S_q.shape[1]) % world_m == 0):
                                                dst_io.write_slab(
                                                    name,
                                                    A_S_q,
                                                    offset=(q_slot, 0, 0),
                                                    valid_shape=(1, mu_S, mu_S),
                                                    async_contig=True,
                                                    overlap=True,
                                                    delete=True,
                                                )
                                            else:
                                                write_1q_face_sharded(
                                                    dst_io, name, A_S_q, mesh_xy,
                                                    offset_q=q_slot, valid_mu=mu_S, valid_nu=mu_S,
                                                )
                                                _safe_delete_written(A_S_q)
                                    finally:
                                        for _wdev in (L_L_dev, R_L_dev, L_S_dev, R_S_dev, L_proj_dev, R_proj_dev, wing_err_dev):
                                            if isinstance(_wdev, jax.Array) and not _wdev.is_deleted():
                                                _wdev.delete()
                                        if S_LL_q is not None and S_LL_q is not S_LL_all:
                                            S_LL_q.delete()

                                    if lr_meta is not None and q_full in lr_slot_by_qfull:
                                        lr_slot = lr_slot_by_qfull[q_full]
                                        Ft_L_q = read_lr_channels_q_slice(
                                            lr_reader, lr_slot, lr_meta["n_L"], mu_L, mu_L_pad, mesh_xy,
                                            dtype=lr_meta["dtype"], partition_spec=P(None, None, "y"),
                                        )
                                        Ft_S_q = transform_lr_q_slice(Ft_L_q, T_q, mesh_xy)
                                        Ft_L_q.delete()
                                        ft_fin_dev = ft_fin_fn(Ft_S_q)
                                        ft_fin_ok = int(np.asarray(jax.device_get(ft_fin_dev)))
                                        ft_fin_dev.delete()
                                        if not ft_fin_ok:
                                            Ft_S_q.delete()
                                            raise ValueError(
                                                f"GATE downfold_nonfinite: got: non-finite entries in "
                                                f"W0_lr/Ft at q_slot={q_slot} (lr_slot={lr_slot}); "
                                                "want: all finite; why: NaN/Inf in Ft_S corrupts fine-grid srlr; "
                                                "fix: inspect parent W0_lr/Ft and transfer solve."
                                            )
                                        use_del_ft = writer_d2h_done_on_submit(dst_io)
                                        dst_io.write_slab(
                                            f"{LR_CHANNELS_GROUP}/Ft", Ft_S_q,
                                            offset=(lr_slot, 0, 0),
                                            global_shape=(int(lr_meta["n_q"]), int(lr_meta["n_L"]), mu_S),
                                            valid_shape=(1, int(lr_meta["n_L"]), mu_S),
                                            async_contig=True,
                                            overlap=True,
                                            delete=use_del_ft,
                                        )
                                        if not use_del_ft:
                                            dst_io.sync_writes()
                                            _safe_delete_written(Ft_S_q)

                                    if vq_lr_meta is not None and q_full in vq_lr_slot_by_qfull:
                                        vq_slot = vq_lr_slot_by_qfull[q_full]
                                        _stream_transport_zeta_1q(
                                            src_io=src_io,
                                            src_dset=f"{ZETA_VQ_LR_GROUP}/zeta",
                                            dst_io=dst_io,
                                            dst_dset=f"{ZETA_VQ_LR_GROUP}/zeta",
                                            q_src=vq_slot,
                                            q_dst=vq_slot,
                                            T_all=T_q,
                                            q_T_dev=zero_i32,
                                            mu_L=mu_L,
                                            mu_L_pad=mu_L_pad,
                                            mu_S=mu_S,
                                            ngkmax=int(vq_lr_meta["nG_lr"]),
                                            mesh_xy=mesh_xy,
                                            contract_q=z_contract_q,
                                            slice_g0=z_slice_g0,
                                            capture_g0=False,
                                            chunk_bytes=zeta_chunk_bytes,
                                        )

                                    if dst_zeta_io is not None and q_full in zeta_slot_by_qfull:
                                        z_slot = zeta_slot_by_qfull[q_full]
                                        g0_cap = _stream_transport_zeta_1q(
                                            src_io=zl_src.slab_io,
                                            src_dset=zl_src._zeta_dataset_name,
                                            dst_io=dst_zeta_io,
                                            dst_dset="zeta_q_G",
                                            q_src=z_slot,
                                            q_dst=z_slot,
                                            T_all=T_q,
                                            q_T_dev=zero_i32,
                                            mu_L=mu_L,
                                            mu_L_pad=mu_L_pad,
                                            mu_S=mu_S,
                                            ngkmax=zeta_ngkmax,
                                            mesh_xy=mesh_xy,
                                            contract_q=z_contract_q,
                                            slice_g0=z_slice_g0,
                                            capture_g0=(q_full == 0),
                                            chunk_bytes=zeta_chunk_bytes,
                                        )
                                        if q_full == 0 and g0_cap is not None:
                                            g0_from_zeta = g0_cap

                                    T_q.delete()
                                    if S_SS_q is not S_SS_all:
                                        S_SS_q.delete()
                                    _q_prog.step()
                    finally:
                        _q_prog.finish()
                        _release_host_spill(S_SS_all)
                        _release_host_spill(S_SL_all)
                        _release_host_spill(S_LL_all)

                    # Pre-commit residual refusal gate (NaN-safe!) BEFORE closing/committing dst_io
                    if cfg.report_residual:
                        _announce_residual(eps, print_fn)
                        all_eps_vals = [np.asarray(v, dtype=np.float64) for v in eps.values() if np.asarray(v).size > 0]
                        worst_eps = (
                            float(max(float(np.max(v)) for v in all_eps_vals))
                            if all_eps_vals else float("nan")
                        )
                        if (cfg.residual_refuse_above is not None
                                and (not np.isfinite(worst_eps) or worst_eps > float(cfg.residual_refuse_above))):
                            raise ValueError(
                                f"GATE downfold_residual_above_limit: got: worst eps_W={worst_eps:.3e}; "
                                f"want: <= {float(cfg.residual_refuse_above):g}; "
                                "why: residual_refuse_above tripped (or eps_W is non-finite); "
                                "fix: raise mu_small or lower downfold_rcond."
                            )

                    # Pre-commit zeta g0 cross-check BEFORE closing/committing zeta or child bundle
                    if out_zeta_path:
                        _gate_g0_against_zeta(g0_from_zeta, g0_S_host, print_fn)

                    # Queue G0_mu_nu and W0_lr small metadata inside the same SlabIO session
                    if g0_S_host is not None and g0_attrs is not None:
                        dst_io.write_attr("G0_mu_nu", np.asarray(g0_S_host[:mu_S], dtype=np.complex128))
                        dst_io.stamp_dataset_attrs("G0_mu_nu", g0_attrs)
                    if lr_meta is not None:
                        for k_lr in ("P", "gvec", "v", "q_frac"):
                            dst_io.write_attr(f"{LR_CHANNELS_GROUP}/{k_lr}", np.asarray(lr_meta[k_lr]))
                        lr_attrs = {
                            "n_z": int(lr_meta["n_z"]),
                            "sys_dim": int(lr_meta["sys_dim"]),
                            "head_kernel": str(lr_meta["head_kernel"]),
                            "convention": "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); "
                                          "W0 = J + Ft^H [diag(1/v) - P]^-1 Ft (gw.lr_channels)",
                        }
                        lr_series = lr_meta.get("screening_diagrams") or w0_series
                        if lr_series is not None:
                            lr_attrs[W_SERIES_ATTR] = str(lr_series)
                        lr_bt = lr_meta.get("w_band_tail") or w0_band_tail
                        if lr_bt is not None:
                            lr_attrs["w_band_tail"] = str(lr_bt)
                        dst_io.stamp_dataset_attrs(LR_CHANNELS_GROUP, lr_attrs)
                    if vq_lr_meta is not None:
                        dst_io.write_attr(
                            f"{ZETA_VQ_LR_GROUP}/gvec",
                            np.ascontiguousarray(vq_lr_meta["gvec"], dtype=np.int32),
                        )
                        dst_io.write_attr(
                            f"{ZETA_VQ_LR_GROUP}/q_frac",
                            np.ascontiguousarray(vq_lr_meta["q_frac"], dtype=np.float64),
                        )
                        vq_lr_attrs = {
                            "alpha": float(vq_lr_meta["alpha"]),
                            "eps_lr": float(vq_lr_meta["eps_lr"]),
                            "e_cut_fit": float(vq_lr_meta["e_cut_fit"]),
                            "n_z": int(vq_lr_meta["n_z"]),
                            "bvec": np.ascontiguousarray(vq_lr_meta["bvec"], dtype=np.float64),
                            "adot": np.ascontiguousarray(vq_lr_meta["adot"], dtype=np.float64),
                            "cell_volume": float(vq_lr_meta["cell_volume"]),
                            "zeta_cutoff_ry": float(vq_lr_meta["zeta_cutoff_ry"]),
                            "n_rmu_logical": int(mu_S),
                            "q_storage": str(
                                vq_lr_meta.get("q_storage", "ibz" if store_child_wedge else "full")
                            ),
                        }
                        dst_io.stamp_dataset_attrs(ZETA_VQ_LR_GROUP, vq_lr_attrs)
                if zl_src is not None:
                    try:
                        zl_src.close()
                    finally:
                        zl_src = None

            # Free fit-window psi buffers now
            psi_L_nmu_win.delete()
            if psi_L_mun_win is not None:
                psi_L_mun_win.delete()
            psi_S_nmu_win.delete()
            if psi_S_mun_win is not None:
                psi_S_mun_win.delete()
            if g0_L_dev is not None:
                g0_L_dev.delete()
                g0_L_dev = None

            # Report ranks & check constant rank across q
            announce_ranks(reports, cfg.downfold_rcond, mu_S_pad, print_fn, ev=ev_all)
            rank_per_q = np.array([r.rank_criterion for r in reports], dtype=np.int64)
            kappa_per_q = np.array(
                [r.kappa_eff if r.kappa_eff is not None else np.nan for r in reports],
                dtype=np.float64,
            )
            record_kept_rank(sel, reports[0])
            if rank_per_q.size > 1 and int(rank_per_q.max() - rank_per_q.min()) > 0:
                log.warning(
                    f"retained rank varies across q ({int(rank_per_q.min())}..{int(rank_per_q.max())})",
                    extra=message(
                        "downfold_rank_varies_across_q",
                        found=("retained rank", f"min {int(rank_per_q.min())}, max {int(rank_per_q.max())} (rcond={cfg.downfold_rcond:g})"),
                        needs="uniform retained rank across q for smooth Wigner-Seitz srlr interpolation",
                        fix="raise mu_small or adjust downfold_rcond if fine-grid srlr degrades",
                    ),
                )

            emit_row(
                "projected",
                f"{len(geom['present'])} tensors over {n_q_disk} q "
                f"(W0_lr={'yes' if lr_meta is not None else 'no'}, "
                f"wings={'yes' if (head_wing_L_S is not None and head_wing_R_S is not None) else 'no'})",
            )
            stg.result(
                f"{len(geom['present'])} tensors over {n_q_disk} q "
                f"(rank {int(rank_per_q.min())}..{int(rank_per_q.max())})"
            )

            # ---- Stage 5: Finalize staged child bundle, centroids, zeta & atomic publish ----
            stg.begin(5, "Child bundle, provenance & BSE deck", name="downfold.stage_finalize")
            child_cent_file = os.path.join(tmp_dir, f"centroids_frac_{mu_S}_downfold.txt")
            child_md5 = _centroid_table_md5(indices_S, lattice_S, fft_grid)

            def _finalize_and_publish_rank0() -> None:
                nonlocal staging_out, staging_zeta
                staging_cent = _reserve_staging_path(child_cent_file)
                try:
                    write_centroid_file(
                        staging_cent, indices_S, lattice_S, fft_grid,
                        header=_TABLE_HEADER + f"downfold ({mode}, mu_S={mu_S}) from {src}",
                    )
                    if out_zeta_path and staging_zeta:
                        _gate_g0_against_zeta(g0_from_zeta, g0_S_host, print_fn)
                        mark_zeta_done(staging_zeta)

                    with open_h5_settled(staging_out, "a") as f:
                        set_commit_state(f, False)
                        f.attrs["centroids_charge_md5"] = child_md5
                        w0_prov = geom.get("w0_provenance") or {}
                        if w0_prov.get("gw") is not None:
                            f.attrs["gw_screening_diagrams"] = str(w0_prov["gw"])
                        if w0_prov.get("gw_compute_mode") is not None:
                            f.attrs["gw_compute_mode"] = str(w0_prov["gw_compute_mode"])

                        # Head scalars & S_cart_head (preserving provenance attrs)
                        _missing_head_groups = []
                        if geom.get("vhead") is not None:
                            if "vhead" in f:
                                del f["vhead"]
                            f.create_dataset("vhead", data=np.asarray(geom["vhead"]))
                        else:
                            _missing_head_groups.append("vhead")
                        if geom.get("whead") is not None:
                            if "whead" in f:
                                del f["whead"]
                            ds_wh = f.create_dataset("whead", data=np.asarray(geom["whead"]))
                            if geom.get("omega_grid") is not None:
                                ds_wh.attrs["omega_grid"] = np.asarray(geom["omega_grid"])
                            wh_series = w0_prov.get("whead") or w0_series
                            if wh_series is not None:
                                ds_wh.attrs[W_SERIES_ATTR] = str(wh_series)
                            for _wk, _wv in (geom.get("whead_attrs") or {}).items():
                                ds_wh.attrs[_wk] = str(_wv)
                        else:
                            _missing_head_groups.append("whead")
                        if geom.get("S_cart") is not None:
                            if "S_cart_head" in f:
                                del f["S_cart_head"]
                            ds_sc = f.create_dataset("S_cart_head", data=np.asarray(geom["S_cart"]))
                            for _sk, _sv in (geom.get("S_cart_attrs") or {}).items():
                                ds_sc.attrs[_sk] = float(_sv) if _sk == "omega_ry" else str(_sv)
                        else:
                            _missing_head_groups.append("S_cart_head")

                        # Head wings (if present)
                        if head_wing_L_S is not None and head_wing_R_S is not None:
                            if geom.get("S_cart_direct") is not None:
                                if "S_cart_head_direct" in f:
                                    del f["S_cart_head_direct"]
                                ds_sd = f.create_dataset("S_cart_head_direct",
                                                         data=np.asarray(geom["S_cart_direct"], dtype=np.complex128))
                                ds_sd.attrs["omega_ry"] = 0.0
                                ds_sd.attrs["convention"] = "cartesian_q2_coefficient_direct"
                            for wname, wdata, conv in (
                                ("head_wing_L", head_wing_L_S,
                                 "chi0(0,G) = -sum_mu (q.L)_mu conj(zeta_mu(G)); q Cartesian 1/bohr; "
                                 "V = Z^H diag(v/Omega) Z in Ry; S_cart_head = S_direct + L W(Gamma) R / Omega"),
                                ("head_wing_R", head_wing_R_S,
                                 "chi0(G,0) = -sum_mu zeta_mu(G) (R q)_mu"),
                            ):
                                if wname in f:
                                    del f[wname]
                                dsw = f.create_dataset(wname, data=np.asarray(wdata, dtype=np.complex128))
                                dsw.attrs["omega_ry"] = 0.0
                                dsw.attrs["convention"] = conv
                        else:
                            _missing_head_groups.append("head_wing_L/R")
                        if _missing_head_groups:
                            log.warning(
                                f"  [downfold] parent restart {os.path.basename(src)} lacked "
                                f"{', '.join(_missing_head_groups)}; omitted from child bundle.",
                                extra=message(
                                    "downfold_parent_missing_head_groups",
                                    found=("missing parent head/wing groups", ", ".join(_missing_head_groups)),
                                    needs="vhead, whead, S_cart_head, and head_wing_L/R for complete BSE q=0 head transport",
                                    fix="check parent GW restart if downstream BSE requires these head/wing groups",
                                ),
                            )

                        # Native Q_ibz wedge stamps on V_qmunu, W0_qmunu, and _nohead twins
                        if store_child_wedge and child_qirr_tables is not None:
                            for name in geom["present"]:
                                stamp_qirr_tensor(
                                    f, name, tables=child_qirr_tables,
                                    closure_verdict=closure_verdict,
                                    n_rmu_logical=mu_S, data_ready=True,
                                )

                        # Downfold provenance group
                        if "downfold_provenance" in f:
                            del f["downfold_provenance"]
                        g = f.create_group("downfold_provenance")
                        g.attrs["downfold_provenance_version"] = np.int64(DOWNFOLD_PROVENANCE_VERSION)
                        g.attrs["mode"] = mode
                        g.attrs["plan"] = str(getattr(cfg, "plan", "auto"))
                        g.attrs["q_storage"] = "ibz" if store_child_wedge else "full_bz"
                        g.attrs["parent_file"] = str(src)
                        g.attrs["parent_mu"] = np.int64(mu_L)
                        g.attrs["mu_small"] = np.int64(mu_S)
                        g.attrs["downfold_rcond"] = np.float64(cfg.downfold_rcond)
                        g.attrs["downfold_select_tol"] = np.float64(sel.select_tol)
                        g.attrs["window"] = np.asarray(
                            [window.left[0], window.left[1], window.right[0], window.right[1]],
                            dtype=np.int64,
                        )
                        g.attrs["psi_populated_band_range"] = np.asarray(
                            ([b_lo, b_hi] if write_win_only else [pop_lo, pop_hi]),
                            dtype=np.int64,
                        )
                        if qp_rot is not None:
                            g.attrs["qp_rotations_file"] = str(os.path.abspath(qp_rot["path"]))
                            g.attrs["qp_rotated_in_downfold"] = bool(not is_qp_rotated)
                        if getattr(sel, "accuracy_sized", False):
                            g.attrs["accuracy_sized"] = True
                            if sel.achieved_error_mev is not None:
                                g.attrs["achieved_error_mev"] = np.float64(sel.achieved_error_mev)
                            if sel.tolerance_mev is not None:
                                g.attrs["tolerance_mev"] = np.float64(sel.tolerance_mev)
                            if sel.achieved_eps_w is not None:
                                g.attrs["achieved_eps_w"] = np.float64(sel.achieved_eps_w)
                        g.attrs["eigen_rank_pool"] = np.int64(sel.eigen_rank_pool)
                        g.attrs["select_rank"] = np.int64(sel.select_rank)
                        g.attrs["eigen_rank_kept"] = np.int64(sel.eigen_rank_kept)
                        g.attrs["r19_anchor"] = R19_ANCHOR
                        g.attrs["mu_small_requested"] = np.int64(sel.mu_small_requested)
                        g.attrs["selection_granularity"] = ("orbit" if sel.orbit_mode else "point")
                        g.attrs["centroids_file"] = str(os.path.abspath(child_cent_file))
                        g.attrs["centroids_charge_md5"] = child_md5
                        if parent_cent_path:
                            g.attrs["parent_centroids_file"] = str(os.path.abspath(parent_cent_path))
                            if os.path.isfile(parent_cent_path):
                                g.attrs["parent_centroids_md5"] = _md5(parent_cent_path)
                        if out_zeta_path:
                            g.attrs["zeta_file"] = str(os.path.abspath(out_zeta_path))
                        if lr_meta is not None:
                            g.attrs["w0_lr_source"] = str(os.path.abspath(lr_src_path))
                        if geom.get("centroids_charge_md5") is not None:
                            g.attrs["parent_centroids_charge_md5"] = str(geom["centroids_charge_md5"])
                        g.create_dataset("keep_idx", data=np.asarray(keep_idx, dtype=np.int64))
                        g.create_dataset("retained_rank_per_q", data=np.asarray(rank_per_q, dtype=np.int64))
                        g.create_dataset("kappa_eff_per_q", data=np.asarray(kappa_per_q, dtype=np.float64))
                        for name, e in eps.items():
                            g.create_dataset(f"eps_w_{name}", data=np.asarray(e, dtype=np.float64))
                        set_commit_state(f, True)

                    # Atomic publication AFTER all pre-commit gates & metadata commit succeeded
                    os.replace(staging_cent, child_cent_file)
                    staging_cent = None
                    if out_zeta_path and staging_zeta:
                        os.replace(staging_zeta, out_zeta_path)
                        staging_zeta = ""
                    os.replace(staging_out, out_file)
                    staging_out = ""
                finally:
                    if staging_cent is not None:
                        _unlink_if_present(staging_cent)

            rank0_transaction(out_file, stage="downfold.finalize", write=_finalize_and_publish_rank0)
            staging_out = ""
            staging_zeta = ""
        except BaseException:
            _unlink_staging_rank0(staging_out, staging_zeta)
            staging_out = ""
            staging_zeta = ""
            for _buf in (
                psi_L_nmu_win, psi_L_mun_win, psi_S_nmu_win, psi_S_mun_win,
                psi_S_nmu_win_canon, g0_L_dev, g0_S_dev,
            ):
                if isinstance(_buf, jax.Array) and not _buf.is_deleted():
                    _buf.delete()
            raise

        # Auto-stage ready-to-run bse.in (atomically staged inside stage_bse_deck)
        bse_deck_path = ""
        if bool(getattr(cfg, "write_bse_deck", True)):
            bse_deck_path = stage_bse_deck(
                parent_input, out_dir, child_cent_file, window=window, n_occ=n_occ)

        stg.result(
            f"wrote {os.path.basename(out_file)}"
            + (f" + {os.path.basename(bse_deck_path)}" if bse_deck_path else "")
        )
        stg.end()

        log.info(
            f"  [downfold] wrote {out_file} (mode={mode}, mu {mu_L} -> {mu_S}, "
            f"q_storage={'ibz' if store_child_wedge else 'full_bz'}, n_q={n_q_disk}, "
            f"W0_lr={'yes' if lr_meta is not None else 'no'})"
        )
        return DownfoldResult(
            source_file=src,
            output_file=out_file,
            mu_large=mu_L,
            mu_small=mu_S,
            n_q=n_q_disk,
            n_bands=nb_parent,
            keep_idx=keep_idx,
            selection=sel,
            rank_per_q=rank_per_q,
            eps_w=eps,
            norms=norms,
            wrote_nohead=tuple(n for n in geom["present"] if n.endswith("_nohead")),
            centroid_file=child_cent_file,
            parent_centroid_file=parent_cent_path,
            zeta_file=out_zeta_path,
            mode=mode,
            bse_deck_file=bse_deck_path,
            wrote_w0_lr=(lr_meta is not None),
            wrote_head_wings=(head_wing_L_S is not None and head_wing_R_S is not None),
            q_storage=("ibz" if store_child_wedge else "full_bz"),
            kappa_per_q=kappa_per_q,
            window_left=tuple(window.left),
            window_right=tuple(window.right),
            n_occ=n_occ,
            nk_tot=nk_tot,
            nk_parent=nk_parent,
            kgrid=kgrid,
            w0_lr_source=(os.path.abspath(lr_src_path) if lr_meta is not None else ""),
            wfn_file=os.path.abspath(parent_gw_cfg.paths.wfn_file),
            parent_input_file=os.path.abspath(parent_input),
        )
    finally:
        _unlink_staging_rank0(staging_out, staging_zeta)
        if zl_src is not None:
            try:
                zl_src.close()
            finally:
                zl_src = None
        if hasattr(wfn, "close"):
            wfn.close()


# ---------------------------------------------------------------------------
# Fast Legacy W0_lr Sidecar Reconstruction (Task 6)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _lr_overlap_block_program(mesh_xy, *, conjugate_overlap: bool):
    """Cached fixed-shape 2D-sharded block contraction over ALL ``n_L`` channels, fusing ``Z_acc`` donation.

    Scans over ``a in range(n_L)`` inside one compiled ``shard_map`` executable so
    ``c1``/``c2``/``p1``/``p2`` stay resident on GPU across all ``n_L`` channels (9x
    fewer Python/JAX dispatches on 2D slabs, zero per-channel H2D transfers) and
    accumulates directly into donated ``z_acc`` in place.

    Inputs (all fixed shapes -> 1 XLA compile per block size across all ``(k, q)``):
      ``z_acc``: ``(n_L, mu_pad)`` at ``P(None, ('x', 'y'))`` (donated)
      ``c1``: ``(bm_pad, ns, ngkmax)`` at ``P('x', None, None)``
      ``c2``: ``(bn_pad, ns, ngkmax)`` at ``P('y', None, None)``
      ``dst_idx``: ``(n_L, ngkmax)`` int32 replicated gather indices into ``c2``
      ``valid``: ``(n_L, ngkmax)`` bool replicated match mask
      ``p1``: ``(bm_pad, ns, mu_pad)`` at ``P(None, None, ('x', 'y'))``
      ``p2``: ``(bn_pad, ns, mu_pad)`` at ``P(None, None, ('x', 'y'))``
    Returns:
      ``z_acc + z_cols``: ``(n_L, mu_pad)`` at ``P(None, ('x', 'y'))``
    """
    _load_deps()
    from jax import shard_map

    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y")))

    def _local(z_acc, c1, c2, dst_idx_all, valid_all, p1, p2):
        bm_l, ns_l, ng = c1.shape
        bn_l = c2.shape[0]
        c1_mat = jnp.conj(c1).reshape(bm_l, ns_l * ng)
        p1_eff = jnp.conj(p1) if conjugate_overlap else p1
        p2_eff = p2 if conjugate_overlap else jnp.conj(p2)

        def _body(_carry, dv):
            dst_a, val_a = dv
            c2_aligned = jnp.where(val_a[None, None, :], jnp.take(c2, dst_a, axis=2), 0)
            o_loc = jnp.matmul(c1_mat, c2_aligned.reshape(bn_l, ns_l * ng).T)
            o_m = jax.lax.all_gather(o_loc, "x", axis=0, tiled=True) if px > 1 else o_loc
            o_full = jax.lax.all_gather(o_m, "y", axis=1, tiled=True) if py > 1 else o_m
            o_eff = jnp.conj(o_full) if conjugate_overlap else o_full
            t_msu = jnp.einsum("mn,nsu->msu", o_eff, p2_eff)
            return None, jnp.einsum("msu,msu->u", p1_eff, t_msu)

        _, z_cols = jax.lax.scan(_body, None, (dst_idx_all, valid_all))
        return z_acc + z_cols

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, ("x", "y")),
            P("x", None, None),
            P("y", None, None),
            P(),
            P(),
            P(None, None, ("x", "y")),
            P(None, None, ("x", "y")),
        ),
        out_specs=P(None, ("x", "y")),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=out_sh, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _reshard_psi_mu_xy_program(mesh_xy):
    """Reshard unfolded ``(nk, nb_pad, ns, mu_packed)`` to ``P(None, None, None, ('x', 'y'))``."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))

    @partial(jax.jit, out_shardings=out_sh)
    def _go(x):
        return jax.lax.with_sharding_constraint(x, out_sh)

    return _go


@lru_cache(maxsize=16)
def _pad_mu_xy_program(mesh_xy, mu_xy_pad: int):
    """Pad axis 3 of ``(nk, nb_pad, ns, mu_packed)`` to ``mu_xy_pad`` at ``P(..., ('x','y'))``."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))
    target = int(mu_xy_pad)

    @partial(jax.jit, out_shardings=out_sh)
    def _go(x):
        pad_n = target - int(x.shape[3])
        if pad_n == 0:
            return x
        return jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, pad_n)))

    return _go


@lru_cache(maxsize=8)
def _reshard_wfn_ki_program(mesh_xy, axis_name: str):
    """Dynamically select ``k_idx`` from a ``(nk_chunk, nb_pad, ns, ngkmax)`` WFN chunk and reshard to ``axis_name``.

    Loading ``WFN.h5`` with ``P(None, ('x','y'), None, None)`` satisfies PHDF5's
    ``nb_padded % world == 0`` invariant on every mesh and tail band chunk; this
    program then promotes the single-``k`` tile to ``P('x', None, None)`` or
    ``P('y', None, None)`` for the 2D band-chunk contraction with 1 compile per chunk size.
    """
    _load_deps()
    in_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))
    rep_sh = NamedSharding(mesh_xy, P())
    out_sh = NamedSharding(mesh_xy, P(axis_name, None, None))

    @partial(jax.jit, in_shardings=(in_sh, rep_sh), out_shardings=out_sh)
    def _go(c4d, k_idx):
        return jax.lax.with_sharding_constraint(
            jax.lax.dynamic_index_in_dim(c4d, k_idx, axis=0, keepdims=False),
            out_sh,
        )

    return _go


@lru_cache(maxsize=8)
def _slice_psi_ki_program(mesh_xy):
    """Dynamically select ``k_idx`` from ``(nk, nb_pad, ns, mu_xy_pad)`` at ``P(None, None, None, ('x','y'))``."""
    _load_deps()
    in_sh = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))
    rep_sh = NamedSharding(mesh_xy, P())
    out_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))

    @partial(jax.jit, in_shardings=(in_sh, rep_sh), out_shardings=out_sh)
    def _go(psi4d, k_idx):
        return jax.lax.with_sharding_constraint(
            jax.lax.dynamic_index_in_dim(psi4d, k_idx, axis=0, keepdims=False),
            out_sh,
        )

    return _go


#: Fraction of live per-process ``MemAvailable`` that ``_project_lr_Z_distributed``
#: may spend caching left-window WFN slabs ``c_L`` on host (leaving the other half
#: free for OS page cache, MPI/HDF5 staging, gather tables, and transient spills).
_C_L_CACHE_HOST_FRACTION = 0.50
#: Conservative fallback cap used ONLY when ``/proc/meminfo`` ``MemAvailable`` is
#: unreadable (so the cache is never unbounded on non-Linux hosts).
_C_L_CACHE_FALLBACK_CAP_BYTES = float(4 << 30)


def _resolve_c_l_host_cache_budget_bytes(
    *,
    host_avail_per_proc_bytes: float | None = None,
) -> float:
    """Return the collectively-agreed per-process host RAM cap for ``c_L`` caching.

    Uses :data:`_C_L_CACHE_HOST_FRACTION` (50%) of live per-process ``MemAvailable``
    agreed as the minimum across all ranks via ``common.gpu_utils.host_bytes_per_process``
    so every rank takes the exact same collective ``wfn.load`` path.  Falls back to
    4 GiB only if ``MemAvailable`` is unreadable.
    """
    if host_avail_per_proc_bytes is None:
        from common.gpu_utils import host_bytes_per_process
        budget = float(host_bytes_per_process(fraction=_C_L_CACHE_HOST_FRACTION))
    else:
        avail = float(host_avail_per_proc_bytes)
        if not math.isfinite(avail) or avail >= 1e18:
            return _C_L_CACHE_FALLBACK_CAP_BYTES
        budget = float(_C_L_CACHE_HOST_FRACTION) * avail
    # host_bytes_per_process returns ~1e21 (1e12 GB) when /proc/meminfo is unreadable.
    if not math.isfinite(budget) or budget >= 1e18:
        return _C_L_CACHE_FALLBACK_CAP_BYTES
    return max(0.0, budget)


def _should_cache_c_l_on_host(
    est_c_l_host_per_proc_bytes: float,
    *,
    host_avail_per_proc_bytes: float | None = None,
) -> tuple[bool, float]:
    """Decide collectively whether ``c_L`` WFN slabs fit inside the host RAM cache budget."""
    budget = _resolve_c_l_host_cache_budget_bytes(
        host_avail_per_proc_bytes=host_avail_per_proc_bytes,
    )
    est = max(0.0, float(est_c_l_host_per_proc_bytes))
    return (est <= budget), budget


def _project_lr_Z_distributed(
    *,
    wfn,
    psi_all_packed,
    plan_L,
    basis_L,
    b0_p: int,
    left_abs: tuple[int, int],
    right_abs: tuple[int, int],
    kgrid: tuple[int, int, int],
    q_frac: np.ndarray,
    gvec_lr_all: np.ndarray,
    mesh_xy,
) -> np.ndarray:
    """Bounded-HBM 2D-sharded bare ISDF RHS ``Z_q(mu_packed, G_a)`` for ALL ``Q_ibz``.

    Streams ``WFN.h5`` in bounded ``(k, band_chunk)`` tiles on GPU with fixed-shape
    ``ngkmax`` gather tables (never replicating full ``WFN.h5`` or full unfolded
    ``psi``, and compiling only once per block shape).  Matches the exact bare ISDF
    RHS to ``< 1e-13`` while keeping peak HBM under ``~1.5 GB/rank`` on 5,000+ band
    supercells.
    """
    _load_deps()
    from common.collectives import (
        release_host_spill,
        slice_host_spill,
        spill_to_q_host,
    )
    from lxkit import memory
    from runtime.padding import padded_axis

    wfn.adopt_mesh(mesh_xy)
    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    world = px * py
    mu_packed = int(basis_L.n_packed)
    mu_xy_pad = int(padded_axis(mu_packed, world, name="reconstruct_lr.mu").carrier)
    n_q, n_L, _ = (int(s) for s in gvec_lr_all.shape)

    gvecs_full = np.asarray(wfn.gvecs(k="full_bz"), dtype=np.int64)
    ngk_full = np.asarray(wfn.ngk_valid(k="full_bz"), dtype=np.int64)
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    nk = int(kvecs_full.shape[0])
    kg = np.asarray(kgrid, dtype=np.int64)
    k_int = np.rint(kvecs_full * kg[None, :]).astype(np.int64) % kg[None, :]
    k_lut = {tuple(int(v) for v in row): i for i, row in enumerate(k_int)}
    q_int_all = np.rint(np.asarray(q_frac, dtype=np.float64) * kg[None, :]).astype(np.int64) % kg[None, :]

    l0, l1 = int(left_abs[0]), int(left_abs[1])
    r0, r1 = int(right_abs[0]), int(right_abs[1])
    complete_lr = (l0, l1) != (r0, r1)
    # Bound BOTH WFN(G) chunk (<= 512 MiB/rank) AND unfolded psi chunk (<= 512 MiB/rank
    # at P(None, None, None, 'x') = 1/px), aligned to world = px*py so PHDF5 WfnLoader
    # reads at canonical P(None, ('x','y'), None, None) match unfolded psi band padding exactly.
    ngkmax = int(gvecs_full.shape[1])
    ns_wfn = int(wfn.nspinor)
    b_align = int(world)
    mu_per_x = max(1, (mu_packed + px - 1) // px)
    per_band_wfn_x = max(1, 16 * ns_wfn * max(1, ngkmax))
    per_band_unf = max(1, 16 * nk * ns_wfn * mu_per_x)
    max_bands_x = max(b_align, int((512 << 20) // per_band_wfn_x) * px)
    max_bands_y = max(b_align, int((512 << 20) // per_band_wfn_x) * py)
    max_bands_unf = max(b_align, int((512 << 20) // per_band_unf))
    max_bands_x = max(b_align, (min(max_bands_x, max_bands_unf) // b_align) * b_align)
    max_bands_y = max(b_align, (min(max_bands_y, max_bands_unf) // b_align) * b_align)
    bm_chunk = min(max(b_align, min(512, max_bands_x)), max(b_align, ((l1 - l0 + b_align - 1) // b_align) * b_align))
    bn_chunk = min(max(b_align, min(512, max_bands_y)), max(b_align, ((r1 - r0 + b_align - 1) // b_align) * b_align))

    rep_sh = NamedSharding(mesh_xy, P())
    sh_wfn = P(None, ("x", "y"), None, None)
    reshard_c1 = _reshard_wfn_ki_program(mesh_xy, "x")
    reshard_c2 = _reshard_wfn_ki_program(mesh_xy, "y")
    slice_psi_k = _slice_psi_ki_program(mesh_xy)
    idx0_dev = device_put_process_local(np.int32(0), rep_sh)

    pad_mu_xy = _pad_mu_xy_program(mesh_xy, mu_xy_pad)

    def _unfold_band_chunk(b_start: int, b_stop: int, align: int):
        """Unfold ONLY bands [b_start, b_stop) from raw-parent psi -> (nk, nb_pad, ns, mu_xy_pad) at P(..., ('x','y'))."""
        nb_c = b_stop - b_start
        nb_p = int(padded_axis(nb_c, max(b_align, int(align)), name="reconstruct_lr.nb").carrier)
        sl = _slice_band_window_nmu_program(mesh_xy, nb_c, nb_p)(
            psi_all_packed, device_put_process_local(np.int32(b_start - b0_p), rep_sh)
        )
        unf = _unfold_packed_psi_with_plan(sl, plan_L, mesh_xy)
        sl.delete()
        res = _reshard_psi_mu_xy_program(mesh_xy)(unf)
        unf.delete()
        if mu_xy_pad != mu_packed:
            padded = pad_mu_xy(res)
            res.delete()
            return padded
        return res

    m_blocks = [(m0, min(l1, m0 + bm_chunk)) for m0 in range(l0, l1, bm_chunk)]
    n_blocks = [(n0, min(r1, n0 + bn_chunk)) for n0 in range(r0, r1, bn_chunk)]

    _is_cpu_mesh = all(getattr(d, "platform", "") == "cpu" for d in mesh_xy.local_devices)

    psi_L_spills: list = [None] * len(m_blocks)
    c_L_chunks: list = []
    c_L_map: list[list] | None = None
    Z_acc: list = []
    wfn_k_cap_bytes = int(memory.room_cap_bytes(0.25, floor=64 << 20, ceil=512 << 20, default=512 << 20))

    def _wfn_k_chunk_size(b0: int, b1: int) -> int:
        nb_pad_blk = ((b1 - b0 + b_align - 1) // b_align) * b_align
        per_k_dev = max(1, (nb_pad_blk // max(1, world)) * ns_wfn * max(1, ngkmax) * 16)
        return max(1, min(nk, wfn_k_cap_bytes // per_k_dev))

    def _build_stacked_tables_presorted(gv_src, gv_dst_sorted, dst_order, lo, span, shifts_nL):
        nv1, nv2 = int(gv_src.shape[0]), int(gv_dst_sorted.size)
        dst_arr = np.zeros((n_L, int(ngkmax)), dtype=np.int32)
        val_arr = np.zeros((n_L, int(ngkmax)), dtype=bool)
        if nv1 == 0 or nv2 == 0:
            return dst_arr, val_arr, False
        any_hit = False
        for a in range(n_L):
            target = gv_src + shifts_nL[a][None, :]
            in_box = (target >= lo) & (target < lo + span)
            ok_box = np.all(in_box, axis=1)
            if not np.any(ok_box):
                continue
            key1 = ((target[:, 0] - lo) * span + (target[:, 1] - lo)) * span + (target[:, 2] - lo)
            pos = np.searchsorted(gv_dst_sorted, key1)
            in_bounds = ok_box & (pos < nv2)
            valid_pos = np.where(in_bounds, pos, 0)
            matched = in_bounds & (gv_dst_sorted[valid_pos] == key1)
            src_idx = np.nonzero(matched)[0]
            if src_idx.size > 0:
                dst_arr[a, src_idx] = dst_order[valid_pos[src_idx]].astype(np.int32)
                val_arr[a, src_idx] = True
                any_hit = True
        return dst_arr, val_arr, any_hit

    try:
        # Spill each band block as ONE QHostSpill (zero O(nk) device-slice/sync storm).
        for mi, (m0, m1) in enumerate(m_blocks):
            p_dev = _unfold_band_chunk(m0, m1, b_align)
            psi_L_spills[mi] = spill_to_q_host(p_dev, delete=True)

        # Account for BOTH psi_L_spills and c_L_spills against the collectively-agreed
        # host RAM budget (50% of live per-process MemAvailable); else stream c_L on demand.
        c_l_padded_bands = sum(
            ((m1 - m0 + b_align - 1) // b_align) * b_align for m0, m1 in m_blocks
        )
        local_devs = max(1, len(mesh_xy.local_devices))
        est_psi_l_host_per_proc = (
            float(c_l_padded_bands * nk * ns_wfn * mu_xy_pad * 16) / float(max(1, world))
        ) * float(local_devs)
        est_c_l_host_per_proc = (
            float(c_l_padded_bands * nk * ns_wfn * ngkmax * 16) / float(max(1, world))
        ) * float(local_devs)
        cache_c_l, c_l_host_budget = _should_cache_c_l_on_host(
            est_c_l_host_per_proc + est_psi_l_host_per_proc
        )
        if process_rank() == 0:
            log.info(
                f"  [downfold/w0_lr] c_L host cache: {'ON' if cache_c_l else 'OFF'} "
                f"(est c_L={est_c_l_host_per_proc / (1 << 30):.2f} + "
                f"psi_L={est_psi_l_host_per_proc / (1 << 30):.2f} GiB/proc vs "
                f"{c_l_host_budget / (1 << 30):.2f} GiB/proc budget)"
            )
        if cache_c_l:
            c_L_map = [[None] * len(m_blocks) for _ in range(nk)]
            for mi, (m0, m1) in enumerate(m_blocks):
                k_chunk_m = _wfn_k_chunk_size(m0, m1)
                for k0 in range(0, nk, k_chunk_m):
                    k1 = min(nk, k0 + k_chunk_m)
                    c_chunk = wfn.load(bands=(m0, m1), k=list(range(k0, k1)), sharding=sh_wfn)
                    c_qspill = spill_to_q_host(c_chunk, delete=True)
                    c_L_chunks.append(c_qspill)
                    for ki in range(k1 - k0):
                        c_L_map[k0 + ki][mi] = (c_qspill, ki)

        def _get_c_l(k_idx: int, mi: int):
            if c_L_map is not None:
                c_qspill, ki = c_L_map[k_idx][mi]
                c1_4d = slice_host_spill(c_qspill, ki, ki + 1)
            else:
                m0, m1 = m_blocks[mi]
                c1_4d = wfn.load(bands=(m0, m1), k=[k_idx], sharding=sh_wfn)
            c1_dev = reshard_c1(c1_4d, idx0_dev)
            if c1_dev is not c1_4d and not c1_4d.is_deleted():
                c1_4d.delete()
            return c1_dev

        def _get_psi_l(k_idx: int, mi: int):
            p1_4d = slice_host_spill(psi_L_spills[mi], k_idx, k_idx + 1)
            p1_k = slice_psi_k(p1_4d, idx0_dev)
            if p1_k is not p1_4d and not p1_4d.is_deleted():
                p1_4d.delete()
            return p1_k

        sh_z_q = NamedSharding(mesh_xy, P(None, ("x", "y")))
        Z_acc = [
            jax.lax.with_sharding_constraint(jnp.zeros((n_L, mu_xy_pad), dtype=jnp.complex128), sh_z_q)
            for _ in range(n_q)
        ]

        prog_lr = _lr_overlap_block_program(mesh_xy, conjugate_overlap=False)
        prog_rl = _lr_overlap_block_program(mesh_xy, conjugate_overlap=True)

        # Compute (d_lr, v_lr) / (d_rl, v_rl) lazily inside k_big & q_slot (O(n_L * ngkmax)
        # host RAM instead of O(nk * n_q * n_L * ngkmax) = 326-652 GB/node!).
        from common.progress import LoopProgress
        _lr_prog = LoopProgress(
            len(n_blocks),
            title="W0_lr bare LR projection",
            item_name="band block",
            max_updates=10,
            quiet_single=True,
        ).start()
        for ni, (n0, n1) in enumerate(n_blocks):
            psi_R_allk = _unfold_band_chunk(n0, n1, b_align)
            k_chunk_n = _wfn_k_chunk_size(n0, n1)
            try:
                for k0 in range(0, nk, k_chunk_n):
                    k1_hi = min(nk, k0 + k_chunk_n)
                    c2_chunk_4d = wfn.load(bands=(n0, n1), k=list(range(k0, k1_hi)), sharding=sh_wfn)
                    try:
                        for ki_off, k_big in enumerate(range(k0, k1_hi)):
                            gv_big = gvecs_full[k_big, :int(ngk_full[k_big])]
                            if gv_big.shape[0] > 0:
                                lo_b = int(gv_big.min())
                                span_b = int(gv_big.max()) - lo_b + 1
                                key2 = (
                                    ((gv_big[:, 0] - lo_b) * span_b + (gv_big[:, 1] - lo_b)) * span_b
                                    + (gv_big[:, 2] - lo_b)
                                )
                                ord_b = np.argsort(key2)
                                srt_b = key2[ord_b]
                            else:
                                lo_b, span_b = 0, 1
                                ord_b = np.empty((0,), dtype=np.int64)
                                srt_b = np.empty((0,), dtype=np.int64)

                            c2_dev = reshard_c2(
                                c2_chunk_4d,
                                device_put_process_local(np.int32(ki_off), rep_sh),
                            )
                            p2_k = slice_psi_k(
                                psi_R_allk,
                                device_put_process_local(np.int32(k_big), rep_sh),
                            )
                            try:
                                for q_slot in range(n_q):
                                    q_int = q_int_all[q_slot]
                                    q_vec = np.asarray(q_frac[q_slot], dtype=np.float64)

                                    # --- (A) LR term: k1 = k_big - q (left), k2 = k_big (right) ---
                                    k1_int = (k_int[k_big] - q_int) % kg
                                    k1 = k_lut[tuple(int(v) for v in k1_int)]
                                    g_umk_lr = np.rint(kvecs_full[k1] + q_vec - kvecs_full[k_big]).astype(np.int64)
                                    gv_k1 = gvecs_full[k1, :int(ngk_full[k1])]
                                    shifts_lr = [
                                        g_umk_lr + np.asarray(gvec_lr_all[q_slot, a], dtype=np.int64)
                                        for a in range(n_L)
                                    ]
                                    dst_lr, val_lr, has_lr = _build_stacked_tables_presorted(
                                        gv_k1, srt_b, ord_b, lo_b, span_b, shifts_lr,
                                    )
                                    if has_lr:
                                        dst_dev = device_put_process_local(dst_lr, rep_sh)
                                        val_dev = device_put_process_local(val_lr, rep_sh)
                                        try:
                                            for mi in range(len(m_blocks)):
                                                c1_dev = _get_c_l(k1, mi)
                                                p1_k = _get_psi_l(k1, mi)
                                                try:
                                                    Z_acc[q_slot] = prog_lr(
                                                        Z_acc[q_slot], c1_dev, c2_dev, dst_dev, val_dev, p1_k, p2_k,
                                                    )
                                                finally:
                                                    c1_dev.delete()
                                                    if not _is_cpu_mesh and not p1_k.is_deleted():
                                                        p1_k.delete()
                                        finally:
                                            dst_dev.delete()
                                            val_dev.delete()

                                    # --- (B) RL partner when L != R: k1 = k_big (right), k2 = k_big + q (left) ---
                                    if complete_lr:
                                        k2_int = (k_int[k_big] + q_int) % kg
                                        k2 = k_lut[tuple(int(v) for v in k2_int)]
                                        g_umk_rl = np.rint(kvecs_full[k_big] + q_vec - kvecs_full[k2]).astype(np.int64)
                                        gv_k2 = gvecs_full[k2, :int(ngk_full[k2])]
                                        shifts_rl = [
                                            -(g_umk_rl + np.asarray(gvec_lr_all[q_slot, a], dtype=np.int64))
                                            for a in range(n_L)
                                        ]
                                        dst_rl, val_rl, has_rl = _build_stacked_tables_presorted(
                                            gv_k2, srt_b, ord_b, lo_b, span_b, shifts_rl,
                                        )
                                        if has_rl:
                                            dst_dev = device_put_process_local(dst_rl, rep_sh)
                                            val_dev = device_put_process_local(val_rl, rep_sh)
                                            try:
                                                for mi in range(len(m_blocks)):
                                                    c1_dev = _get_c_l(k2, mi)
                                                    p1_k = _get_psi_l(k2, mi)
                                                    try:
                                                        Z_acc[q_slot] = prog_rl(
                                                            Z_acc[q_slot], c1_dev, c2_dev, dst_dev, val_dev, p1_k, p2_k,
                                                        )
                                                    finally:
                                                        c1_dev.delete()
                                                        if not _is_cpu_mesh and not p1_k.is_deleted():
                                                            p1_k.delete()
                                            finally:
                                                dst_dev.delete()
                                                val_dev.delete()
                            finally:
                                c2_dev.delete()
                                p2_k.delete()
                    finally:
                        if not c2_chunk_4d.is_deleted():
                            c2_chunk_4d.delete()
            finally:
                psi_R_allk.delete()
            _lr_prog.step(note=f"block {ni + 1}/{len(n_blocks)} (bands [{n0}:{n1}))")
        _lr_prog.finish()

        Z_all = np.zeros((n_q, mu_packed, n_L), dtype=np.complex128)
        for q_slot in range(n_q):
            z_host = np.asarray(gather_to_host(Z_acc[q_slot]), dtype=np.complex128)[:, :mu_packed]
            Z_all[q_slot] = z_host.T
            Z_acc[q_slot].delete()
        Z_acc.clear()
        return Z_all
    finally:
        for sp in c_L_chunks:
            if sp is not None:
                release_host_spill(sp)
        c_L_chunks.clear()
        if c_L_map is not None:
            c_L_map.clear()
        for sp in psi_L_spills:
            if sp is not None:
                release_host_spill(sp)
        psi_L_spills.clear()
        if isinstance(idx0_dev, jax.Array) and not idx0_dev.is_deleted():
            idx0_dev.delete()
        for z_a in Z_acc:
            if isinstance(z_a, jax.Array) and not z_a.is_deleted():
                z_a.delete()
        Z_acc.clear()


def _unfold_packed_psi_with_plan(psi_nmu_packed, plan, mesh_xy):
    """Unfold raw-parent ``(nk_p, nb, ns, mu_packed)`` -> full-BZ ``(nk, nb, ns, mu_packed)``."""
    _load_deps()
    from file_io.restart_bundle import _unfold_face_program
    from distrib_la import ensure_sharding

    spec = P(None, None, None, "x")
    rep_sh = NamedSharding(mesh_xy, P())
    psi_x = ensure_sharding(psi_nmu_packed, NamedSharding(mesh_xy, spec))
    tables = plan.wavefunction_unfold_tables()
    n_sym_spatial = int(tables["n_sym_spatial"])
    table_args = tuple(
        device_put_process_local(np.asarray(tables[k]), rep_sh)
        for k in ("irr_idx", "sym_idx", "k_irr_frac", "local_perm",
                  "L_table", "spin_action_full")
    )
    unfold = _unfold_face_program(
        mesh_xy, tuple(int(s) for s in psi_x.shape),
        str(psi_x.dtype), n_sym_spatial,
    )
    return unfold(psi_x, *table_args)


def reconstruct_w0_lr_sidecar(
    parent_restart: str,
    parent_input_file: str,
    out_h5: str,
    mesh_xy,
    *,
    print_fn=print,
) -> str:
    """Backfill ``W0_lr`` for a legacy parent bundle written without ``W0_lr`` / ``zeta_q.h5``.

    Computes ONLY the ``n_L`` bare long-range ``G_z`` columns ``F_bare (Q_ibz, n_L, N_L)``
    directly from ``WFN.h5`` + ``psi_parent_y`` (using ``C_q`` + ``B_q`` on ``Q_ibz`` and
    projecting ONLY the ``n_L`` plane waves — ZERO full-sphere Route-G FFTs), computes
    static ``chi0(omega=0)`` directly via 2D-sharded :func:`gw.w_isdf.compute_chi0` on the
    raw-parent faces, and dresses ``(Ft, P)`` via Woodbury against stored ``W0_qmunu``.
    Writes the ``W0_lr`` group to ``out_h5`` (ready for ``w0_lr_file`` in ``[downfold]``).
    """
    _load_deps()
    from common.centroid_basis import PackedCentroidBasis
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import (
        ARTIFACT_IDENTITY_DATASET,
        COULOMB_POLICY_DATASET,
        LR_CHANNELS_GROUP,
    )
    W_SERIES_ATTR = "screening_diagrams"
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.gw_config import LorraxConfig
    from gw import lr_channels as lr_mod
    from gw.minimax_screening import build_static_quadrature
    from gw.v_q_g_flat import v_head_fn_in_V
    from gw.w_isdf import _w_solve_pref_scalar, compute_chi0
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from isdf.core import c_q_from_psi_sm, factor_c_q
    from isdf.zeta_mubatch import _b_bh
    from runtime.padding import padded_mu_extent
    from vcoul import lr_channels as vcoul_lr_channels
    from wfn_loader import WfnLoader

    src = resolve_restart_file(parent_restart, mesh=mesh_xy)
    geom = read_downfold_geometry(src, mesh=mesh_xy)
    mu_L = int(geom["n_rmu_logical"])
    mu_L_pad = int(padded_mu_extent(mu_L, mesh_xy))
    kgrid = tuple(int(v) for v in geom["kgrid"])
    nk_tot = int(np.prod(kgrid))
    nb_parent = int(geom["nb"])
    ns = int(geom["nspinor"])
    parent_k_rows = np.asarray(geom["parent_k_rows"], dtype=np.int64)
    parent_tables = read_interaction_orbits(src, mu_L, print_fn, mesh=mesh_xy)
    is_ibz = (parent_tables is not None and geom.get("v_q_storage") == "ibz")
    if is_ibz:
        q_slots_full = _wedge_q_slots(parent_tables)
        q_frac = np.asarray(parent_tables.q_irr_frac, dtype=np.float64)
    else:
        q_slots_full = np.arange(int(geom["nq_disk"]), dtype=np.int64)
        kg_arr = np.asarray(kgrid, dtype=np.int64)
        grid_idx = np.stack(
            np.meshgrid(np.arange(kg_arr[0]), np.arange(kg_arr[1]), np.arange(kg_arr[2]), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        q_frac = (grid_idx / kg_arr[None, :])[q_slots_full]
    n_q = int(q_slots_full.shape[0])

    parent_gw_cfg = LorraxConfig.from_input_file(parent_input_file)
    if parent_gw_cfg.screening.w_band_tail:
        raise ValueError(
            "GATE downfold_w0_lr_band_tail: got: a w_band_tail parent without W0_lr; want: a "
            "parent GW bundle without w_band_tail; why: W0_lr is not written under w_band_tail "
            "and this rebuild takes chi0 from the stored bands alone, which disagrees with a W0 "
            "containing omitted bands; fix: rerun GW with w_band_tail = false, or run BSE on "
            "the coarse grid without srlr.")
    wfn = WfnLoader(parent_gw_cfg.paths.wfn_file, mesh=mesh_xy)
    try:
        from bse.bse_window import refuse_metallic_bse_wfn
        refuse_metallic_bse_wfn(wfn, where="reconstruct_w0_lr_from_restart")
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        bvec = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
        cell_volume = float(wfn.cell_volume)
        sys_dim = int(parent_gw_cfg.sys_dim)
        # P0-11b: Validate WFN fingerprint, parent Coulomb policy, and parent centroids MD5.
        from common.parallel_transport import wfn_fingerprint as _rec_wfn_fp
        from file_io.tagged_arrays import (
            compare_coulomb_policy as _rec_cmp_cp,
            coulomb_policy_from_config as _rec_cp_cfg,
            format_coulomb_policy as _rec_fmt_cp,
            build_artifact_identity as _rec_build_art,
        )
        try:
            _rec_live_fp = str(_rec_wfn_fp(wfn))
        except Exception:
            _rec_live_fp = ""
        _rec_qp = geom.get("qp_state_source")
        if isinstance(_rec_qp, dict) and _rec_qp.get("wfn_fingerprint") and _rec_live_fp:
            if str(_rec_qp["wfn_fingerprint"]) != _rec_live_fp:
                raise ValueError(
                    f"GATE reconstruct_w0_lr_wfn_mismatch: {src} wfn_fingerprint="
                    f"{_rec_qp['wfn_fingerprint']!r} disagrees with {parent_input_file} WFN "
                    f"{_rec_live_fp!r}; fix: pass the matching parent_input_file."
                )
        _rec_parent_cp = geom.get("coulomb_policy")
        if _rec_parent_cp is not None:
            _rec_exp_cp = _rec_cp_cfg(parent_gw_cfg)
            _rec_cp_bad = [
                (k, s, r) for k, s, r in _rec_cmp_cp(_rec_parent_cp, _rec_exp_cp)
                if k in ("sys_dim", "bare_coulomb_cutoff", "mc_average_vcoul_body", "use_bgw_vcoul")
                and s not in ("<absent>", "") and r != ""
            ]
            if _rec_cp_bad:
                detail = "; ".join(f"{k}: parent={s!r} vs deck={r!r}" for k, s, r in _rec_cp_bad)
                raise ValueError(
                    f"GATE reconstruct_w0_lr_coulomb_policy: {src} disagrees with "
                    f"{parent_input_file} ({detail}); fix: pass the matching parent_input_file."
                )
        if sys_dim not in (2, 3):
            raise ValueError(
                f"GATE reconstruct_w0_lr_dim: got: sys_dim={sys_dim}; want: 2 or 3; "
                "why: W0_lr long-range channels exist only for 2D slabs and 3D bulk; "
                "fix: no W0_lr backfill is needed for 0D systems."
            )
        n_z = lr_mod.slab_shells(bvec) if sys_dim == 2 else 0
        mc_avg = bool(getattr(parent_gw_cfg.head, "mc_average_vcoul_body", False))
        vfn = v_head_fn_in_V(
            mc_average_vcoul_body=mc_avg, sys_dim=sys_dim,
            kgrid=kgrid, bvec=bvec, cell_volume=cell_volume,
        )
        ch = vcoul_lr_channels(
            q_frac, bvec=bvec, sys_dim=sys_dim, n_z=n_z,
            head_fn=(None if vfn is None else (lambda K: cell_volume * vfn(K))),
        )
        head_kernel = "point" if vfn is None else "minibz_average"
        n_L = int(ch.gvec.shape[1])

        sym_wfn = wfn.symmetry()
        if (np.array_equal(parent_k_rows, np.arange(sym_wfn.nk_tot))
                and sym_wfn.nk_red != sym_wfn.nk_tot):
            sym_use = sym_wfn.trivial_view()
        else:
            sym_use = sym_wfn

        p_dir = os.path.dirname(os.path.abspath(parent_input_file))
        cent_path = parent_gw_cfg.paths.centroids_file
        if not os.path.isabs(cent_path):
            cent_path = os.path.normpath(os.path.join(p_dir, cent_path))
        centroids_L = _load_centroid_basis_rank0(cent_path, fft_grid, sym=sym_use, mesh=mesh_xy)
        _rec_cent_md5 = _centroid_table_md5(
            centroids_L.centroid_indices, centroids_L.lattice, fft_grid)
        if geom.get("centroids_charge_md5") and str(geom["centroids_charge_md5"]) != str(_rec_cent_md5):
            raise ValueError(
                f"GATE reconstruct_w0_lr_centroids_md5: {cent_path} md5={_rec_cent_md5!r} "
                f"disagrees with {src} centroids_charge_md5={geom['centroids_charge_md5']!r}; "
                "fix: pass the matching parent_input_file / centroids_file."
            )
        parent_k_frac = np.asarray(wfn.kvecs(k=sym_use.parent_k_domain), dtype=np.float64)
        basis_L = PackedCentroidBasis.build(
            centroids_L.centroid_indices, sym_use, centroids_L.lattice, mesh_xy)
        plan_L = build_centroid_k_unfold_plan(
            sym_use, centroids_L.centroid_indices, centroids_L.lattice, mesh_xy,
            nspinor=ns, parent_k_frac=parent_k_frac, layout=basis_L.layout)

        # Resolve band window & zeta_fit_windows from restart
        if geom.get("band_window") is not None:
            bw = [int(v) for v in geom["band_window"]]
            b0_p, b1_p, b2_p, b3_p, b4_p = bw[0], bw[1], bw[2], bw[3], bw[4]
        else:
            b0_p, b1_p, b2_p, b3_p, b4_p = 0, 0, int(wfn.nelec), nb_parent, nb_parent
        if geom.get("band_window_split") is not None:
            b4_chi, b4_sigma = (int(v) for v in np.asarray(geom["band_window_split"]).reshape(-1)[:2])
        else:
            b4_chi, b4_sigma = b4_p, b4_p
        if geom.get("zeta_fit_windows") is not None:
            l0, l1, r0, r1 = (int(v) for v in np.asarray(geom["zeta_fit_windows"]).reshape(-1))
        else:
            l0, l1, r0, r1 = b0_p, b3_p, b0_p, b4_p

        # Read full parent psi_parent_y (guard pre-pack delete when is_identity=True).
        # Run _project_lr_Z_distributed FIRST before building chi0_q_packed & C_q_host.
        single_face_ok = _can_use_single_face(mesh_xy, ns)
        psi_all_raw = read_raw_parent_psi_slice(src, mesh_xy, band_range=(0, nb_parent), mu_pad=mu_L_pad)
        nb_all_pad = int(psi_all_raw.shape[1])
        psi_all_packed = basis_L.pack_axis(psi_all_raw, 3)
        if psi_all_packed is not psi_all_raw:
            psi_all_raw.delete()

        Z_all_host = _project_lr_Z_distributed(
            wfn=wfn,
            psi_all_packed=psi_all_packed,
            plan_L=plan_L,
            basis_L=basis_L,
            b0_p=b0_p,
            left_abs=(l0, l1),
            right_abs=(r0, r1),
            kgrid=kgrid,
            q_frac=q_frac,
            gvec_lr_all=ch.gvec,
            mesh_xy=mesh_xy,
        )

        psi_all_mun = (
            None if single_face_ok
            else _psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_all_packed)
        )

        rep_sh = NamedSharding(mesh_xy, P())
        enk_host = np.asarray(geom["enk_full"], dtype=np.float64)
        enk_pad = np.zeros((nk_tot, nb_all_pad), dtype=np.float64)
        enk_pad[:, :nb_parent] = enk_host
        # Populate occupations from the WFN's true occupation table (supports metals &
        # thermally broadened systems, closing P0-11b hardcoded-step-occupation bug),
        # falling back to step occupations only when the loader exposes no occs array.
        occ_pad = np.zeros((nk_tot, nb_all_pad), dtype=np.float64)
        _wfn_occs = getattr(wfn, "occs", None)
        if _wfn_occs is not None:
            _occ_w = np.asarray(_wfn_occs, dtype=np.float64)
            if _occ_w.ndim == 3:
                _occ_w = _occ_w[0]
            _occ_sl = _occ_w[:, b0_p:b0_p + nb_parent]
            if int(_occ_sl.shape[0]) == nk_tot:
                _occ_full = _occ_sl
            else:
                from symmetry_maps import unfold_file_wedge_to_full_bz as _unfold_occ
                _occ_full = np.asarray(_unfold_occ(sym_wfn, _occ_sl), dtype=np.float64)
            _cap = float(getattr(wfn, "occupation_state_capacity", 1.0) or 1.0)
            if _cap > 1.0 and float(np.max(_occ_full)) > 1.0 + 1e-6:
                _occ_full = _occ_full / _cap
            occ_pad[:, :int(_occ_full.shape[1])] = np.clip(_occ_full, 0.0, 1.0)
        else:
            occ_pad[:, :max(0, b2_p - b0_p)] = 1.0
        enk_full_dev = device_put_process_local(enk_pad, rep_sh)
        occ_full_dev = device_put_process_local(occ_pad, rep_sh)
        enk_par_dev = device_put_process_local(enk_pad[parent_k_rows], rep_sh)
        occ_par_dev = device_put_process_local(occ_pad[parent_k_rows], rep_sh)

        slices_chi = BandSlices.from_band_edges(
            b0_p, b1_p, b2_p, b3_p, b0_p + nb_all_pad,
            b4_chi=b4_chi, b4_sigma=max(b4_sigma, b0_p + nb_all_pad),
            b4_logical=b4_p,
        )
        gp = ParentGreenCarrier(
            psi_nmu=psi_all_packed, psi_mun=psi_all_mun,
            enk=enk_par_dev, occ=occ_par_dev, plan=plan_L,
        )
        wfns_chi = Wavefunctions(
            enk=enk_full_dev, occ=occ_full_dev, slices=slices_chi, green_parent=gp,
        )
        quad_static, e_ref = build_static_quadrature(
            wfns_chi, parent_gw_cfg.minimax_config, print_fn=print_fn)
        nspin_wfn = int(getattr(wfn, "nspin", 1) or 1)
        nspinor_wfn = int(getattr(wfn, "nspinor", ns) or ns)
        meta_chi = SimpleNamespace(
            nspin=nspin_wfn,
            nspinor=ns,
            nspinor_wfnfile=nspinor_wfn,
            nk_tot=nk_tot,
            nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
            kgrid=kgrid,
            cell_volume=cell_volume,
            n_rmu=mu_L,
            n_rmu_padded=mu_L_pad,
            mu_basis=basis_L,
        )
        pref = float(_w_solve_pref_scalar(meta_chi))
        from common.collectives import (
            allocate_q_disk_spill as _allocate_q_disk_spill,
            is_q_spill as _is_q_spill,
            is_host_spill as _is_host_spill,
            release_host_spill as _release_host_spill,
            release_q_slice as _release_q_slice,
            slice_host_spill as _slice_host_spill,
        )
        out_abs = os.path.abspath(out_h5)
        out_dir_lr = os.path.dirname(out_abs) or "."

        def _prepare_staging_h5() -> str:
            os.makedirs(out_dir_lr, exist_ok=True)
            return _reserve_staging_path(out_abs)

        staging_h5 = str(rank0_transaction(
            out_abs, stage="downfold.w0_lr_sidecar_reserve",
            write=_prepare_staging_h5, return_value=True,
        ))
        world_lr = max(1, int(mesh_xy.size))
        mu_packed_lr = int(basis_L.n_packed)
        face_qm_bytes = float(n_q * mu_packed_lr * mu_packed_lr * 16) / float(world_lr)
        _lr_is_cpu, _lr_host_cap = _downfold_host_budget_per_rank(mesh_xy, host_fraction=0.50)
        use_disk_chi0 = _should_use_disk_q_spill_for_downfold(
            face_qm_bytes, mesh_xy, live_host_bytes=0.0,
            is_cpu=_lr_is_cpu, host_budget_bytes=_lr_host_cap,
        )
        live_after_chi0 = 0.0 if use_disk_chi0 else face_qm_bytes
        use_disk_cq = _should_use_disk_q_spill_for_downfold(
            face_qm_bytes, mesh_xy, live_host_bytes=live_after_chi0,
            is_cpu=_lr_is_cpu, host_budget_bytes=_lr_host_cap,
        )
        chi0_disk_spill = (
            _allocate_q_disk_spill(
                (n_q, mu_packed_lr, mu_packed_lr),
                np.complex128,
                NamedSharding(mesh_xy, P(None, "x", "y")),
                scratch_dir=out_dir_lr,
                tag="downfold_lr_chi0",
            )
            if use_disk_chi0 else None
        )
        chi0_q_packed = None
        C_q_host = None
        inv_sqrt_vol_dev = device_put_process_local(np.float64(1.0 / np.sqrt(cell_volume)), rep_sh)
        zeta_to_f_bare = _zeta_canon_to_f_bare_program(mesh_xy, n_L, mu_L, mu_L_pad)
        ft_fin_fn = _all_finite_program(
            mesh_xy,
            P(None, None, ("x", "y")) if (mu_L_pad % world_lr == 0) else P(None, None, None),
        )
        w0_series = (geom.get("w0_provenance") or {}).get("W0_qmunu")
        _rec_cp_dict = _rec_parent_cp or _rec_cp_cfg(parent_gw_cfg)
        _rec_art_id = _rec_build_art(
            wfn=wfn, cfg=parent_gw_cfg,
            sections=("wfn", "basis", "coulomb", "screening"),
            extras={
                "wfn": {"kgrid": kgrid, "nspinor": ns, "bvec": bvec, "cell_volume": cell_volume},
                "basis": {"n_rmu_charge": int(mu_L), "centroids_charge_md5": _rec_cent_md5},
                "coulomb": {"policy": _rec_cp_dict},
                "screening": {"w_series": str(w0_series or ""), "w0_lr_n_z": int(n_z)},
            },
        )
        expected_lr_bytes = (
            n_q * n_L * mu_L * 16 + n_q * n_L * n_L * 16 + n_q * n_L * 24 + 65536
        )
        try:
            chi0_q_packed = compute_chi0(
                wfns_chi, quad_static, meta_chi, mesh_xy,
                energy_reference=e_ref, selected_q=q_slots_full,
                return_host_spill=True,
                out_spill=chi0_disk_spill,
            )
            if chi0_q_packed is chi0_disk_spill:
                chi0_disk_spill = None
            enk_full_dev.delete()
            occ_full_dev.delete()
            enk_par_dev.delete()
            occ_par_dev.delete()

            # Fit-window weights for hoisted ISDF Gram C_q -> 1-q B_q
            wl = np.zeros((nb_all_pad,), dtype=np.float64)
            wr = np.zeros((nb_all_pad,), dtype=np.float64)
            wl[l0 - b0_p:l1 - b0_p] = 1.0
            wr[r0 - b0_p:r1 - b0_p] = 1.0
            complete_lr = (l0, l1) != (r0, r1)
            q_neg = negate_q_index(kgrid) if complete_lr else None
            zeta_rcond = float(parent_gw_cfg.backend.zeta_rcond)
            need_pad_diag = (basis_L.n_packed > mu_L)

            C_q_host = c_q_from_psi_sm(
                (None if single_face_ok else psi_all_mun),
                psi_all_packed, wl, wr,
                k_unfold_plan=plan_L, kgrid=kgrid, mesh_xy=mesh_xy,
                q_rows=q_slots_full, q_neg_idx=q_neg,
                pad_active_mask=(basis_L.active_mask if need_pad_diag else None),
                n_logical=(float(mu_L) if need_pad_diag else None),
                equal_windows=(not complete_lr),
                return_q_host_spill=True,
                use_disk_spill=use_disk_cq,
                disk_spill_dir=out_dir_lr,
            )
            psi_all_packed.delete()
            if psi_all_mun is not None:
                psi_all_mun.delete()

            P_list = np.zeros((n_q, n_L, n_L), dtype=np.complex128)
            py_m = int(mesh_xy.shape["y"])
            n_L_pad = int(np.ceil(n_L / max(1, py_m)) * py_m)

            # Stream Ft_q 1-q at a time directly into SlabIO(staging_h5) (0 O(N_q) HBM!)
            with SlabIO(src, mode="r", mesh=mesh_xy) as src_io, \
                 SlabIO(staging_h5, mode="w", mesh=mesh_xy, expected_bytes=expected_lr_bytes) as dst_io:
                ft_dset = f"{LR_CHANNELS_GROUP}/Ft"
                dst_io.create_dataset(
                    ft_dset,
                    shape=(n_q, n_L, mu_L),
                    dtype=np.complex128,
                    early_alloc=True,
                )
                if hasattr(dst_io, "prepare_contig_write"):
                    dst_io.prepare_contig_write((ft_dset,))
                for q_slot in range(n_q):
                    # 1. Slice 1-q ISDF Gram C_q from hoisted spill -> rank-truncated factor B_q
                    C_q = _slice_host_spill(C_q_host, q_slot, q_slot + 1)
                    if _is_q_spill(C_q_host):
                        _release_q_slice(C_q_host, q_slot, q_slot + 1)
                    B_q = factor_c_q(
                        C_q, mesh_xy, vertex_mu_L=0,
                        n_rmu_logical=(basis_L.n_packed if need_pad_diag else mu_L),
                        solver_kind="rank_truncate", zeta_rcond=zeta_rcond, consume=True,
                    )
                    # 2. Apply B_q to pre-projected n_L-column bare Z_q and unpack ON DEVICE
                    Z_q_pad = np.zeros((1, basis_L.n_packed, n_L_pad), dtype=np.complex128)
                    Z_q_pad[0, :, :n_L] = Z_all_host[q_slot]
                    Z_q_dev = device_put_process_local(Z_q_pad, NamedSharding(mesh_xy, P(None, "x", "y")))
                    zeta_q_dev = _b_bh(mesh_xy, B_q, Z_q_dev)
                    B_q.delete()
                    Z_q_dev.delete()
                    zeta_q_canon_dev = (
                        zeta_q_dev if basis_L.is_identity
                        else basis_L.unpack_axis(zeta_q_dev, 1, spec=P(None, "x", "y"))
                    )
                    if zeta_q_canon_dev is not zeta_q_dev:
                        zeta_q_dev.delete()
                    F_bare_dev = zeta_to_f_bare(zeta_q_canon_dev, inv_sqrt_vol_dev)
                    zeta_q_canon_dev.delete()

                    # 3. Slice 1-q static chi0 from spill & read 1-q stored W0_q -> Woodbury dress!
                    if _is_host_spill(chi0_q_packed):
                        chi0_q_p = _slice_host_spill(chi0_q_packed, q_slot, q_slot + 1)
                        if _is_q_spill(chi0_q_packed):
                            _release_q_slice(chi0_q_packed, q_slot, q_slot + 1)
                    else:
                        chi0_q_p = chi0_q_packed[q_slot:q_slot + 1]
                    if basis_L.is_identity:
                        chi0_dev = chi0_q_p
                    else:
                        chi0_dev = basis_L.unpack_operator(chi0_q_p)
                        if chi0_dev is not chi0_q_p:
                            chi0_q_p.delete()
                    W0_q = read_1q_face_sharded(src_io, "W0_qmunu", q_slot, mu_L, mu_L_pad, mesh_xy)

                    Ft_q, P_q = dress_w0_lr_q_slice(
                        F_bare_dev, chi0_dev, W0_q, ch.v[q_slot:q_slot + 1], pref, mesh_xy)
                    F_bare_dev.delete()
                    chi0_dev.delete()
                    W0_q.delete()

                    # Pre-write finiteness check on Ft_q
                    ft_fin_dev = ft_fin_fn(Ft_q)
                    ft_fin_ok = int(np.asarray(jax.device_get(ft_fin_dev)))
                    ft_fin_dev.delete()
                    if not ft_fin_ok:
                        Ft_q.delete()
                        raise ValueError(
                            f"GATE downfold_nonfinite: got: non-finite entries in reconstructed "
                            f"W0_lr/Ft at q_slot={q_slot}; want: all finite; "
                            "why: NaN/Inf in Ft would corrupt fine-grid srlr; "
                            "fix: verify parent_input_file matches parent_restart."
                        )
                    use_del_ft = writer_d2h_done_on_submit(dst_io)
                    dst_io.write_slab(
                        ft_dset, Ft_q,
                        offset=(q_slot, 0, 0),
                        global_shape=(n_q, n_L, mu_L),
                        valid_shape=(1, n_L, mu_L),
                        async_contig=True,
                        overlap=True,
                        delete=use_del_ft,
                    )
                    if not use_del_ft:
                        dst_io.sync_writes()
                        _safe_delete_written(Ft_q)
                    P_list[q_slot] = P_q[0]

                # Verify P finiteness & P <= 0 definiteness on q != 0 BEFORE commit/publish
                if not np.all(np.isfinite(P_list)):
                    raise ValueError(
                        "GATE reconstruct_w0_lr_negative_P: got non-finite entries in P_list; "
                        "want finite P <= 0; why: reconstructed chi0, F_bare, and stored W0 produced NaN/Inf; "
                        "fix: verify parent_input_file matches parent_restart."
                    )
                lam = np.linalg.eigvalsh(P_list)
                if not np.all(np.isfinite(lam)):
                    raise ValueError(
                        "GATE reconstruct_w0_lr_negative_P: got non-finite eigenvalues of P_list; "
                        "want finite P <= 0; why: eigvalsh(P_list) produced NaN/Inf; "
                        "fix: verify parent_input_file matches parent_restart."
                    )
                off = np.linalg.norm(q_frac, axis=1) > 1e-12
                if off.any():
                    ratio = lam[:, -1] / np.maximum(np.abs(lam[:, 0]), 1e-300)
                    worst = float(np.max(ratio[off]))
                    if not np.isfinite(worst) or worst > 1e-3:
                        raise ValueError(
                            f"GATE reconstruct_w0_lr_negative_P: got max lam_max/|lam_min|={worst:.3e}; "
                            "want <= 1e-3 (P <= 0); why: reconstructed chi0, F_bare, and stored W0 disagree; "
                            "fix: verify parent_input_file matches parent_restart."
                        )

                # Queue ALL W0_lr arrays, attrs, and artifact_identity inside ONE SlabIO session
                # (single-phase COMMIT_STATE 0 -> 1 on staging_h5 before atomic os.replace).
                dst_io.write_attr(f"{LR_CHANNELS_GROUP}/P", np.asarray(P_list, dtype=np.complex128))
                dst_io.write_attr(f"{LR_CHANNELS_GROUP}/gvec", np.asarray(ch.gvec, dtype=np.int32))
                dst_io.write_attr(f"{LR_CHANNELS_GROUP}/v", np.asarray(ch.v, dtype=np.float64))
                dst_io.write_attr(f"{LR_CHANNELS_GROUP}/q_frac", np.asarray(q_frac, dtype=np.float64))
                lr_group_attrs = {
                    "n_z": int(n_z),
                    "sys_dim": int(sys_dim),
                    "head_kernel": str(head_kernel),
                    "convention": (
                        "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); W0 = J + Ft^H "
                        "[diag(1/v) - P]^-1 Ft (gw.lr_channels)"
                    ),
                    "bvec": np.asarray(bvec, dtype=np.float64),
                    "cell_volume": float(cell_volume),
                    "centroid_md5": str(_rec_cent_md5),
                    "coulomb_policy": _rec_fmt_cp(_rec_cp_dict),
                }
                if w0_series is not None:
                    lr_group_attrs[W_SERIES_ATTR] = str(w0_series)
                if _rec_live_fp:
                    lr_group_attrs["wfn_fingerprint"] = str(_rec_live_fp)
                dst_io.stamp_dataset_attrs(LR_CHANNELS_GROUP, lr_group_attrs)
                import json as _rec_json
                dst_io.write_attr(
                    ARTIFACT_IDENTITY_DATASET,
                    np.asarray(
                        _rec_json.dumps(_rec_art_id, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                        dtype="S",
                    ),
                )
                _rec_coul_sec = (_rec_art_id.get("sections") or {}).get("coulomb")
                _rec_pol_str = _rec_coul_sec.get("policy_str") if isinstance(_rec_coul_sec, dict) else None
                if _rec_pol_str:
                    dst_io.write_attr(
                        COULOMB_POLICY_DATASET,
                        np.asarray(str(_rec_pol_str).encode("utf-8"), dtype="S"),
                    )

            rank0_transaction(
                out_abs,
                stage="downfold.w0_lr_publish",
                write=lambda: os.replace(staging_h5, out_abs),
            )
            staging_h5 = ""
        except BaseException:
            if process_rank() == 0 and staging_h5:
                _unlink_if_present(staging_h5)
            raise
        finally:
            _release_host_spill(C_q_host)
            _release_host_spill(chi0_q_packed)
            _release_host_spill(chi0_disk_spill)
            for _arr in (
                enk_full_dev, occ_full_dev, enk_par_dev, occ_par_dev,
                psi_all_packed, psi_all_mun, inv_sqrt_vol_dev,
            ):
                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                    _arr.delete()

        log.info(
            f"  [downfold/w0_lr] reconstructed W0_lr sidecar: {out_abs} "
            f"({n_q} q, n_L={n_L}, mu_L={mu_L}, sys_dim={sys_dim})"
        )
        return out_abs
    finally:
        if hasattr(wfn, "close"):
            wfn.close()


reconstruct_w0_lr_for_restart = reconstruct_w0_lr_sidecar


# ---------------------------------------------------------------------------
# Reporting & Backwards-Compatible Helpers (tested by existing unit suites)
# ---------------------------------------------------------------------------

def _announce_residual(eps: dict, print_fn) -> None:
    _load_deps()
    log.info(
        "  [downfold/residual] eps_W(q) = sqrt(1 - ||W_S||^2/||W||^2), the "
        "relative error of the downfolded observable on the retained window."
    )
    for name, e in eps.items():
        finite = e[np.isfinite(e)]
        if finite.size == 0:
            log.info(f"  [downfold/residual] {name}: no finite value (||W||^2 == 0)")
            continue
        log.info(
            f"  [downfold/residual] {name}: eps_W min/median/max = "
            f"{finite.min():.3e} / {np.median(finite):.3e} / "
            f"{finite.max():.3e} over {finite.size} q  "
            f"(worst at q={int(np.nanargmax(e))})"
        )


def write_downfolded_zeta(src_restart, out_file, T, keep_idx, mu_S, n_q,
                          kgrid, g0_S, *, print_fn=print) -> str:
    """Transport ``zeta_q.h5`` from an explicit ``T`` stack (legacy compatibility surface)."""
    _load_deps()
    from common.collectives import single_device_mesh
    from file_io.commit_state import agreed_path_exists
    from file_io.isdf_header import IsdfHeader, mark_zeta_done, write_isdf_header
    from file_io.mf_header import copy_mf_header
    from file_io.restart_bundle import open_zeta as ZetaLoader
    from file_io.slab_io import SlabIO

    sh_T = getattr(T, "sharding", None)
    _mesh_hint = sh_T.mesh if isinstance(sh_T, NamedSharding) else None
    src_zeta = os.path.join(os.path.dirname(os.path.abspath(src_restart)), "zeta_q.h5")
    if not agreed_path_exists(src_zeta, is_file=True, mesh=_mesh_hint):
        return ""
    hdr = _read_recorded_isdf_header_rank0(src_zeta, mesh=_mesh_hint)
    if hdr.zeta_layout != "G_flat" or not bool(hdr.zeta_is_done):
        return ""

    keep = np.asarray(keep_idx, dtype=np.int64)
    mu_L_file = int(hdr.n_rmu)
    if keep.size and int(keep.max()) >= mu_L_file:
        raise ValueError(
            f"downfold: parent zeta_q.h5 holds {mu_L_file} centroids but keep_idx reaches {int(keep.max())}."
        )

    sh_T = getattr(T, "sharding", None)
    if isinstance(sh_T, NamedSharding):
        mesh_xy = sh_T.mesh
    else:
        mesh_xy = single_device_mesh()
        T = device_put_process_local(np.asarray(T), NamedSharding(mesh_xy, P(None, "x", "y")))

    zl = ZetaLoader(src_zeta, mesh=mesh_xy, centroid_lattice=hdr.centroid_lattice)
    staging_zeta = ""
    try:
        nq_disk = int(np.asarray(zl.ngk_per_q).shape[0])
        if nq_disk > int(n_q):
            return ""
        perm = _zeta_q_to_restart_q(zl, kgrid, nq_disk, n_q=int(n_q), print_fn=print_fn)
        g0_host = (None if g0_S is None else np.asarray(gather_to_host(g0_S)).ravel())
        ngkmax = int(zl.ngkmax_zeta)
        mu_L_pad = int(T.shape[2])
        out_zeta = os.path.join(os.path.dirname(out_file), "zeta_q.h5")
        staging_zeta = str(rank0_transaction(
            out_zeta,
            stage="downfold.zeta_reserve",
            write=lambda: _reserve_staging_path(out_zeta),
            return_value=True,
        ))
        small_hdr = IsdfHeader.build(
            r_mu_fft_idx=np.asarray(hdr.r_mu_fft_idx)[keep],
            fft_grid=tuple(int(v) for v in zl.fft_grid),
            lattice=hdr.centroid_lattice,
            density=hdr.density,
            vertex_mu_L=int(hdr.vertex_mu_L),
            zeta_layout="G_flat",
            gvec_components=np.asarray(hdr.gvec_components),
            ngk_per_q=np.asarray(hdr.ngk_per_q),
            zeta_cutoff_ry=float(hdr.zeta_cutoff_ry),
        )
        def _init_zeta_out() -> None:
            prestripe_new_file(
                staging_zeta,
                expected_bytes=int(nq_disk) * int(mu_S) * int(ngkmax) * 16,
                nranks=int(process_count()),
            )
            copy_mf_header(src_zeta, staging_zeta, dst_mode="w")
            write_isdf_header(staging_zeta, small_hdr, mode="a")

        rank0_transaction(staging_zeta, stage="downfold.zeta_header", write=_init_zeta_out)

        contract_q, slice_g0 = _downfold_zeta_kernels(mesh_xy, mu_L_file)
        rep = NamedSharding(mesh_xy, P())
        g0_chk = None
        with SlabIO(staging_zeta, mode="a", mesh=mesh_xy) as writer:
            writer.create_dataset(
                "zeta_q_G", shape=(nq_disk, int(mu_S), ngkmax),
                dtype=np.complex128, early_alloc=True,
            )
            if hasattr(writer, "prepare_contig_write"):
                writer.prepare_contig_write(("zeta_q_G",))
            zeta_chunk_bytes = _effective_zeta_g_chunk_bytes()
            from common.progress import LoopProgress
            with LoopProgress(
                nq_disk,
                title="downfolding zeta_q_G",
                item_name="q-point",
                max_updates=10,
                quiet_single=True,
            ) as _z_prog:
                for q in range(nq_disk):
                    q_dev = device_put_process_local(np.int32(perm[q]), rep)
                    g0_cap = _stream_transport_zeta_1q(
                        src_io=zl.slab_io,
                        src_dset=zl._zeta_dataset_name,
                        dst_io=writer,
                        dst_dset="zeta_q_G",
                        q_src=q,
                        q_dst=q,
                        T_all=T,
                        q_T_dev=q_dev,
                        mu_L=mu_L_file,
                        mu_L_pad=mu_L_pad,
                        mu_S=int(mu_S),
                        ngkmax=ngkmax,
                        mesh_xy=mesh_xy,
                        contract_q=contract_q,
                        slice_g0=slice_g0,
                        capture_g0=(int(perm[q]) == 0),
                        chunk_bytes=zeta_chunk_bytes,
                    )
                    if int(perm[q]) == 0 and g0_cap is not None:
                        g0_chk = g0_cap
                    _z_prog.step()
        _gate_g0_against_zeta(g0_chk, g0_host, print_fn)

        def _finalize_zeta_out() -> None:
            mark_zeta_done(staging_zeta)
            os.replace(staging_zeta, out_zeta)

        rank0_transaction(out_zeta, stage="downfold.zeta_written", write=_finalize_zeta_out)
        staging_zeta = ""
    except BaseException:
        if process_rank() == 0 and staging_zeta:
            _unlink_if_present(staging_zeta)
        raise
    finally:
        zl.close()
    return out_zeta


def _zeta_q_to_restart_q(zl, kgrid, nq_disk, *, n_q=None, print_fn=print):
    """``perm[i]`` = the restart's flat-q index of zeta's q slot ``i``."""
    _load_deps()
    kg = np.asarray(kgrid, dtype=np.int64)
    idx = np.stack(np.meshgrid(np.arange(kg[0]), np.arange(kg[1]),
                               np.arange(kg[2]), indexing="ij"),
                   axis=-1).reshape(-1, 3)
    keyed = {tuple(int(v) for v in row): i for i, row in enumerate(idx)}
    qraw = np.asarray(zl.kpoints, dtype=np.float64)
    if qraw.shape[0] < nq_disk:
        if n_q is not None and int(nq_disk) < int(n_q):
            raise ValueError(
                f"downfold: parent zeta_q.h5 holds {nq_disk} q against {n_q} "
                f"and mf_header/kpoints/rk labels only {qraw.shape[0]} of them."
            )
        return np.arange(nq_disk, dtype=np.int64)
    perm = np.empty(nq_disk, dtype=np.int64)
    for i in range(nq_disk):
        key = tuple(int(v) % int(kg[a]) for a, v in enumerate(np.rint(qraw[i] * kg)))
        if key not in keyed:
            raise ValueError(
                f"downfold: zeta_q.h5 q #{i} = {qraw[i]} is not on kgrid {tuple(int(v) for v in kg)}."
            )
        perm[i] = keyed[key]
    if len(set(perm.tolist())) != nq_disk:
        raise ValueError("downfold: zeta_q.h5 q labels contain duplicates after wrapping.")
    return perm


def _isdf_fft_grid(src_restart, *, mesh=None, local_only: bool = False):
    from file_io.mf_header import read_mf_header
    from file_io.paths import resolve_zeta_path
    src_dir = os.path.dirname(os.path.abspath(src_restart))

    def _read():
        zeta = resolve_zeta_path(src_dir, mu_l=0, for_write=False)
        if not os.path.isfile(zeta):
            return None, None, zeta
        try:
            return tuple(int(v) for v in read_mf_header(zeta).fft_grid), None, zeta
        except (OSError, KeyError, ValueError) as exc:
            return None, str(exc), zeta

    if local_only or (mesh is None and "jax" not in sys.modules):
        grid, err, zeta = _read()
    else:
        _load_deps()
        grid, err, zeta = rank0_read_payload(
            src_dir, stage="downfold.isdf_fft_grid", read=_read, mesh=mesh,
        )
    if err is not None:
        from common.log import message as _log_msg
        log.warning(
            f"  [downfold/zeta] could not read fft_grid from {zeta}: {err}",
            extra=_log_msg(
                "downfold_zeta_fft_grid_unreadable",
                found=(os.path.basename(zeta), str(err)),
            ),
        )
        return None
    return grid


def _gate_g0_against_zeta(g0_from_zeta, g0_S_host, print_fn) -> None:
    if g0_S_host is None or g0_from_zeta is None:
        return
    _load_deps()
    g0_z = np.asarray(g0_from_zeta).ravel()
    g0 = np.asarray(g0_S_host).ravel()[:g0_z.shape[0]]
    if not (np.all(np.isfinite(g0_z)) and np.all(np.isfinite(g0))):
        raise ValueError(
            "GATE downfold_zeta_g0_mismatch: got: non-finite entries in "
            "zeta_S(q=0, G=0) or g0_S; want: finite matching q=0 G=0 head vectors; "
            "why: non-finite head vector corrupts downstream BSE q=0 head; "
            "fix: inspect parent zeta_q.h5 and G0_mu_nu."
        )
    denom = max(float(np.max(np.abs(g0))), 1e-300)
    rel = float(np.max(np.abs(g0_z - g0))) / denom
    verdict = "AGREE" if (np.isfinite(rel) and rel < 1e-8) else "DISAGREE"
    log.info(f"  [downfold/zeta] g0 cross-check: zeta_S(q=0, G=0) vs g0_S -> {verdict} (max rel {rel:.3e}).")
    if not np.isfinite(rel) or rel >= 1e-8:
        raise ValueError(
            f"GATE downfold_zeta_g0_mismatch: got: max rel diff={rel:.3e} between "
            "zeta_S(q=0, G=0) and g0_S; want: finite < 1e-8; "
            "why: downfolded zeta_q.h5 disagrees with transported G0_mu_nu; "
            "fix: verify sibling zeta_q.h5 matches parent restart bundle."
        )


def resolve_parent_centroids(cfg, src_restart, mu_large, geom, out_dir, *,
                             print_fn=print, mesh=None, mesh_xy=None) -> tuple:
    """Resolve the parent basis's centroid coordinates (rank-0 MDS-safe lookup)."""
    _load_deps()
    from file_io.centroids import count_centroid_rows, write_centroid_file
    from file_io.mf_header import read_mf_header
    from file_io.restart_bundle import read_recorded_isdf_header

    eff_mesh = mesh if mesh is not None else mesh_xy
    stamped = geom.get("centroids_charge_md5")
    if isinstance(stamped, bytes):
        stamped = stamped.decode("utf-8")

    def _verdict(rows, lattice, fft_grid):
        if stamped is None:
            return True, f"row count {mu_large} only"
        if _centroid_table_md5(rows, lattice, fft_grid) == stamped:
            return True, "content-verified against centroids_charge_md5"
        return False, "content does NOT match centroids_charge_md5"

    def _locate_rank0():
        named = str(getattr(cfg, "parent_centroids_file", "") or "").strip()
        if named:
            if not os.path.isfile(named):
                raise FileNotFoundError(f"downfold: parent_centroids_file = {named} does not exist.")
            return ("found", named, _isdf_fft_grid(src_restart, local_only=True), None)

        from file_io.paths import resolve_zeta_path
        src_zeta = resolve_zeta_path(os.path.dirname(os.path.abspath(src_restart)), mu_l=0, for_write=False)
        if os.path.isfile(src_zeta):
            try:
                hdr = read_recorded_isdf_header(src_zeta)
                grid = tuple(int(v) for v in read_mf_header(src_zeta).fft_grid)
            except (OSError, KeyError, ValueError) as exc:
                if str(exc).startswith("GATE "):
                    raise
                hdr = None
            if hdr is not None:
                idx = np.asarray(hdr.r_mu_fft_idx, dtype=np.int64)
                lattice = (grid if hdr.centroid_lattice is None
                           else tuple(int(v) for v in hdr.centroid_lattice))
                if idx.shape[0] == int(mu_large):
                    ok, _ = _verdict(idx, lattice, grid)
                    if ok:
                        out = os.path.join(out_dir, f"centroids_frac_{mu_large}_parent.txt")
                        return ("from_zeta", out, grid, (idx, lattice, src_zeta))

        bundle_dir = os.path.dirname(os.path.abspath(src_restart))
        search_dirs = [bundle_dir, os.path.dirname(bundle_dir)]
        cands: list = []
        for d in search_dirs:
            cands += sorted(glob.glob(os.path.join(d, f"centroids_frac_{mu_large}*.txt")))
        seen = set()
        cands = [c for c in cands if not (c in seen or seen.add(c))]
        for c in cands:
            try:
                n_rows = count_centroid_rows(c)
            except (OSError, ValueError):
                continue
            if n_rows == int(mu_large):
                return ("found", c, None, None)
        return ("missing", "", None, None)

    status, path_out, grid_out, zeta_payload = rank0_read_payload(
        src_restart, stage="downfold.resolve_parent_centroids", read=_locate_rank0, mesh=eff_mesh,
    )
    if status == "from_zeta" and zeta_payload is not None:
        idx, lattice, src_zeta = zeta_payload

        def _write_parent_cent() -> None:
            staging = _reserve_staging_path(path_out)
            try:
                write_centroid_file(
                    staging, idx, lattice, grid_out,
                    header=_TABLE_HEADER + f"downfold parent basis from {src_zeta}",
                )
                os.replace(staging, path_out)
                staging = ""
            finally:
                if staging:
                    _unlink_if_present(staging)

        rank0_transaction(path_out, stage="downfold.parent_centroids", write=_write_parent_cent)
        return path_out, grid_out
    return path_out, grid_out


def _write_centroid_subset(cfg, keep_idx, out_file, parent_table, fft_grid, *,
                           print_fn, mesh=None):
    """Write the kept rows of ``parent_table`` and stamp ``centroids_charge_md5``."""
    _load_deps()
    from file_io.centroids import read_centroid_header, read_centroid_table, write_centroid_file

    if not parent_table:
        return "", ""
    src = parent_table

    def _read_parent():
        lat = read_centroid_header(src)[1]
        if fft_grid is None and lat is not None:
            return None, lat
        if fft_grid is None:
            r = np.loadtxt(src, ndmin=2)
            return np.asarray(r), None
        _, r, lat_r, _ = read_centroid_table(src, fft_grid)
        return np.asarray(r), tuple(int(v) for v in lat_r)

    rows, lattice = rank0_read_payload(
        src, stage="downfold.read_centroid_subset", read=_read_parent, mesh=mesh,
    )
    if rows is None:
        return "", os.path.abspath(src)
    if rows.shape[0] <= int(np.max(keep_idx)):
        raise ValueError(
            f"downfold: parent_centroids_file {src} has {rows.shape[0]} rows "
            f"but keep_idx reaches {int(np.max(keep_idx))}."
        )
    out = os.path.join(os.path.dirname(out_file),
                       f"centroids_frac_{len(keep_idx)}_downfold.txt")
    kept = rows[np.asarray(keep_idx)]

    def _write_subset():
        staging = _reserve_staging_path(out)
        try:
            if fft_grid is None:
                np.savetxt(staging, kept, fmt="%.12f")
                os.replace(staging, out)
                staging = None
            else:
                write_centroid_file(
                    staging, kept, lattice, fft_grid,
                    header=_TABLE_HEADER + f"downfold kept rows ({len(keep_idx)} of "
                                           f"{rows.shape[0]}) of {os.path.abspath(src)}",
                )
                os.replace(staging, out)
                staging = None
                md5 = _centroid_table_md5(kept, lattice, fft_grid)
                with open_h5_settled(out_file, "a") as f:
                    f.attrs["centroids_charge_md5"] = md5
        finally:
            if staging is not None:
                _unlink_if_present(staging)

    rank0_transaction(out, stage="downfold.centroids", write=_write_subset)
    return out, os.path.abspath(src)
