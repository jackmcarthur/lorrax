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
import dataclasses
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
    "h5py", "np", "jax", "jnp", "NamedSharding", "P",
    "_reserve_staging_path", "barrier", "broadcast_from_process",
    "device_put_process_local", "gather_to_host",
    "process_count", "process_rank", "put_local_device_shards", "rank0_transaction",
    "open_h5_settled", "prestripe_new_file", "rank0_read_payload", "set_commit_state",
    "_psi_nmu_to_mun_program", "read_downfold_geometry",
    "read_downfold_provenance", "read_interaction_orbits",
    "read_lr_channels_meta", "read_lr_channels_q_slice",
    "read_1q_face_sharded", "read_raw_parent_psi_slice",
    "_centroid_table_md5",
    "BandWindow", "R19_ANCHOR", "SelectionReport", "announce_ranks",
    "build_transfer", "congruence", "negate_q_index", "observable_norm2",
    "pair_density_gram_parent", "record_kept_rank", "select_cur_centroids",
    "slice_psi_chunk_y", "transform_head_vector", "transform_head_wings",
    "transform_lr_q_slice",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    h5py = np = jax = jnp = NamedSharding = P = _LAZY
    _reserve_staging_path = barrier = broadcast_from_process = _LAZY
    device_put_process_local = gather_to_host = _LAZY
    process_count = process_rank = put_local_device_shards = rank0_transaction = _LAZY
    open_h5_settled = prestripe_new_file = rank0_read_payload = set_commit_state = _LAZY
    _psi_nmu_to_mun_program = read_downfold_geometry = _LAZY
    read_downfold_provenance = read_interaction_orbits = _LAZY
    read_lr_channels_meta = read_lr_channels_q_slice = _LAZY
    read_1q_face_sharded = read_raw_parent_psi_slice = _LAZY
    _centroid_table_md5 = _LAZY
    BandWindow = R19_ANCHOR = SelectionReport = announce_ranks = _LAZY
    build_transfer = congruence = negate_q_index = observable_norm2 = _LAZY
    pair_density_gram_parent = record_kept_rank = select_cur_centroids = _LAZY
    slice_psi_chunk_y = transform_head_vector = transform_head_wings = _LAZY
    transform_lr_q_slice = _LAZY


def _load_deps() -> None:
    """Lazily populate heavy runtime/JAX/HDF5 imports on first execution."""
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import h5py
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import (
        _reserve_staging_path,
        barrier,
        broadcast_from_process,
        device_put_process_local,
        gather_to_host,
        process_count,
        process_rank,
        put_local_device_shards,
        rank0_transaction,
    )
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


def resolve_restart_file(path: str) -> str:
    """A run directory or an ``.h5`` -> THE parent restart file."""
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
            try:
                os.unlink(p)
            except OSError:
                pass


def _load_centroid_basis_rank0(centroids_file: str, fft_grid, *, sym, mesh_xy):
    """Read centroid table on rank 0 once via ``rank0_read_payload`` and verify closure in memory."""
    _load_deps()
    from file_io.centroids import LoadedCentroids, read_centroid_table, rows_to_frac
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    grid = tuple(int(v) for v in fft_grid)
    path_abs = os.path.abspath(centroids_file)
    centroids_frac, centroid_indices, lattice, source_n_rmu = rank0_read_payload(
        path_abs,
        stage="downfold.read_centroid_table",
        read=lambda: read_centroid_table(path_abs, grid),
        mesh=mesh_xy,
    )
    n_rmu = int(centroid_indices.shape[0])
    sym_matrices = np.asarray(sym.sym_matrices)
    n_sym = int(sym_matrices.shape[0])
    translations = np.asarray(sym.translations)
    if translations.ndim != 2 or translations.shape[1] != 3 or int(translations.shape[0]) < n_sym:
        raise ValueError(
            "load_centroid_basis: SymMaps translations and spatial symmetry "
            f"rows disagree: sym_matrices={sym_matrices.shape}, translations={translations.shape}."
        )
    closure = verify_centroid_orbit_closure(
        rows_to_frac(centroid_indices, lattice),
        sym_matrices,
        tnp=translations[:n_sym],
        tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(lattice))),
    )
    return LoadedCentroids(
        path=path_abs,
        centroids_frac=centroids_frac,
        centroid_indices=centroid_indices,
        lattice=tuple(int(v) for v in lattice),
        n_rmu=n_rmu,
        source_n_rmu=int(source_n_rmu),
        closure=closure,
    )


def _read_recorded_isdf_header_rank0(path: str, *, mesh_xy):
    """Read ``IsdfHeader`` on rank 0 once via ``rank0_read_payload`` (no P-rank MDS storm)."""
    _load_deps()
    from file_io.isdf_header import IsdfHeader
    from file_io.restart_bundle import read_recorded_isdf_header

    def _read():
        hdr = read_recorded_isdf_header(path)
        return {f.name: getattr(hdr, f.name) for f in dataclasses.fields(IsdfHeader)}

    payload = rank0_read_payload(
        path, stage="downfold.read_recorded_isdf_header", read=_read, mesh=mesh_xy,
    )
    return IsdfHeader(**payload)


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
def _all_finite_program(mesh_xy):
    """Cached JIT returning replicated scalar bool ``jnp.all(jnp.isfinite(x))``."""
    _load_deps()
    rep = NamedSharding(mesh_xy, P())

    @partial(jax.jit, out_shardings=rep)
    def _check(x):
        return jnp.all(jnp.isfinite(x))

    return _check


@lru_cache(maxsize=16)
def _face_finite_hermitian_program(mesh_xy):
    """Cached 2D-sharded ``(is_finite_i32, max_abs_diff, max_abs_val)`` on ``(1, m, m)`` at ``P(None, 'x', 'y')``."""
    _load_deps()
    from jax import shard_map
    from common.collectives import to_transpose_partner

    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    rep = NamedSharding(mesh_xy, P())
    if px == py:
        def _local(a_loc):
            fin = jax.lax.pmin(jnp.all(jnp.isfinite(a_loc)).astype(jnp.int32), ("x", "y"))
            a_t = to_transpose_partner(a_loc, px)
            diff = jnp.max(jnp.abs(a_loc - jnp.conj(jnp.swapaxes(a_t, 1, 2))))
            scale = jnp.max(jnp.abs(a_loc))
            return (
                fin,
                jax.lax.pmax(diff, ("x", "y")),
                jax.lax.pmax(scale, ("x", "y")),
            )

        sm = shard_map(
            _local, mesh=mesh_xy,
            in_specs=P(None, "x", "y"),
            out_specs=(P(), P(), P()),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=(rep, rep, rep))

    @partial(jax.jit, out_shardings=(rep, rep, rep))
    def _fallback(a):
        fin = jnp.all(jnp.isfinite(a)).astype(jnp.int32)
        diff = jnp.max(jnp.abs(a - jnp.conj(jnp.swapaxes(a, 1, 2))))
        scale = jnp.max(jnp.abs(a))
        return fin, diff, scale

    return _fallback


@lru_cache(maxsize=16)
def _wing_fold_program(mesh_xy):
    """Cached 2D-sharded ``L @ W[0] @ R`` -> ``(3, 3)`` replicated (zero matrix gather)."""
    _load_deps()
    from jax import shard_map
    from lxkit import ordered_psum

    rep = NamedSharding(mesh_xy, P())

    def _local(l_x, w_xy, r_y):
        tmp_x = ordered_psum(jnp.einsum("mn,nb->mb", w_xy[0], r_y), "y")
        return ordered_psum(jnp.einsum("am,mb->ab", l_x, tmp_x), "x")

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x"), P(None, "x", "y"), P("y", None)),
        out_specs=P(),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=rep)


@lru_cache(maxsize=16)
def _wing_backproject_program(mesh_xy):
    """Cached 2D-sharded ``L_proj = L_S @ T_0`` (``P(None, 'y')``) and ``R_proj = T_0^H @ R_S`` (``P('y', None)``)."""
    _load_deps()
    from jax import shard_map
    from lxkit import ordered_psum

    def _local(l_s_x, r_s_x, t_xy):
        t0 = t_xy[0]
        lp_y = ordered_psum(jnp.einsum("as,sl->al", l_s_x, t0), "x")
        rp_y = ordered_psum(jnp.einsum("sl,sa->la", jnp.conj(t0), r_s_x), "x")
        return lp_y, rp_y

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x"), P("x", None), P(None, "x", "y")),
        out_specs=(P(None, "y"), P("y", None)),
        check_vma=False,
    )
    return jax.jit(
        sm,
        out_shardings=(NamedSharding(mesh_xy, P(None, "y")), NamedSharding(mesh_xy, P("y", None))),
    )


@lru_cache(maxsize=16)
def _vec_diff_norm_program(mesh_xy):
    """Cached 2D-mesh norm ``(||a - b||_F, ||a||_F)`` for ``P(None, 'y')`` wing vectors."""
    _load_deps()
    from jax import shard_map
    from lxkit import ordered_psum

    rep = NamedSharding(mesh_xy, P())

    def _local(a_y, b_y):
        d2 = ordered_psum(jnp.sum(jnp.abs(a_y - b_y) ** 2), "y")
        n2 = ordered_psum(jnp.sum(jnp.abs(a_y) ** 2), "y")
        return jnp.sqrt(d2), jnp.sqrt(n2)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "y"), P(None, "y")),
        out_specs=(P(), P()),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=(rep, rep))


@lru_cache(maxsize=16)
def _slice_band_window_nmu_program(mesh_xy, start: int, stop: int, nb_pad: int):
    """Slice ``(nk_p, nb_all_pad, ns, mu_pad)`` along band axis 1 and zero-pad to ``nb_pad``."""
    _load_deps()
    out_sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    n_live = int(stop) - int(start)
    pad = int(nb_pad) - n_live

    def _slice(psi_all):
        chunk = psi_all[:, int(start):int(stop), :, :]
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
    chunk_bytes: int = _ZETA_G_CHUNK_BYTES,
    fin_checks_out: list | None = None,
):
    """Stream 1-q ``zeta_q_G`` transport in bounded ``G``-chunks ``<= 256 MiB/rank`` (``z_L + z_S``)."""
    _load_deps()
    py = max(1, int(mesh_xy.shape["y"]))
    px = max(1, int(mesh_xy.shape["x"]))
    # Account for both z_L (mu_L_pad/py) and z_S/part (mu_S_pad/px) live simultaneously.
    row_bytes = max(
        1,
        (int(mu_L_pad) // py + int(T_all.shape[1]) // px) * 16,
    )
    g_chunk = max(1, min(int(ngkmax), int(chunk_bytes) // row_bytes))
    check_fin = _all_finite_program(mesh_xy) if fin_checks_out is not None else None
    g0_col = None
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
        try:
            z_S_chunk = contract_q(T_all, q_T_dev, z_L_chunk)
            if isinstance(z_L_chunk, jax.Array) and not z_L_chunk.is_deleted():
                z_L_chunk.delete()
            z_L_chunk = None
            if check_fin is not None and fin_checks_out is not None:
                fin_checks_out.append(check_fin(z_S_chunk))
            if capture_g0 and g0 == 0:
                g0_dev = slice_g0(z_S_chunk)
                try:
                    g0_col = np.asarray(gather_to_host(g0_dev))[:int(mu_S)].copy()
                finally:
                    if isinstance(g0_dev, jax.Array) and not g0_dev.is_deleted():
                        g0_dev.delete()
            _z_spec = getattr(getattr(z_S_chunk, "sharding", None), "spec", None)
            _used_axes = set()
            if _z_spec is not None:
                for _ax in _z_spec:
                    if isinstance(_ax, tuple):
                        _used_axes.update(_ax)
                    elif _ax is not None:
                        _used_axes.add(_ax)
            _can_async_contig = _used_axes == set(mesh_xy.axis_names)
            dst_io.write_slab(
                dst_dset,
                z_S_chunk,
                offset=(int(q_dst), 0, int(g0)),
                valid_shape=(1, int(mu_S), g_valid),
                dtype=np.complex128,
                async_contig=_can_async_contig,
                overlap=True,
                delete=True,
            )
            z_S_chunk = None
        finally:
            if z_L_chunk is not None and isinstance(z_L_chunk, jax.Array) and not z_L_chunk.is_deleted():
                z_L_chunk.delete()
            if z_S_chunk is not None:
                _safe_delete_written(z_S_chunk)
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
    """Hoisted multi-q ``pair_density_gram_parent`` streaming directly into ``QHostSpill`` / ``QDiskSpill``."""
    _load_deps()
    if not return_q_host_spill:
        return pair_density_gram_parent(
            psi_left_mun,
            psi_right_nmu,
            window,
            left_plan=left_plan,
            right_plan=right_plan,
            kgrid=kgrid,
            mesh_xy=mesh_xy,
            q_rows=q_rows,
            band_offset=band_offset,
            psi_left_nmu=psi_left_nmu,
        )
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
        return_q_host_spill=True,
        use_disk_spill=bool(use_disk_spill),
        disk_spill_dir=disk_spill_dir,
    )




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
    _load_deps()
    from jax import shard_map

    ngk_p = int(ngk_pad)

    def _local(psi_b):
        pad_g = ngk_p - int(psi_b.shape[3])
        if pad_g > 0:
            psi_b = jnp.pad(psi_b, ((0, 0), (0, 0), (0, 0), (0, pad_g)))
        return jax.lax.all_to_all(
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
    _load_deps()
    from jax import shard_map

    ngk_m = int(ngkmax)

    def _local(psi_g):
        psi_b = jax.lax.all_to_all(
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
    ``max_host_fraction`` of available host RAM or when ``bispinor`` / ``ns == 4``.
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
    if bispinor or ns == 4 or nb_cache <= 0 or nk_raw <= 0 or ngkmax <= 0:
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

    strip_cap = max(1, min(int(PINNED_BURST_FLUSH_BYTES), int(max_h2d_strip_bytes), 256 << 20))
    bytes_per_band = max(1, nk_raw * ns * ngk_loc * 16)
    max_bands = max(p_size, strip_cap // bytes_per_band)
    chunk_b = min(nb_cache, max(p_size, (max_bands // p_size) * p_size))
    # Cap populate D2H strips at <= 256 MiB/device (== per-rank on 1-GPU/rank) using true ngk_loc.
    if nk_raw > 1 and (nk_raw * chunk_b * ns * ngk_loc * 16) > strip_cap:
        chunk_b = min(nb_cache, p_size)
        bytes_per_k_chunk = max(1, chunk_b * ns * ngk_loc * 16)
        k_step = max(1, strip_cap // bytes_per_k_chunk)
    else:
        k_step = nk_raw

    b2g = _band_to_g_sharded(mesh_xy, ngk_pad)
    g2b = _g_to_band_sharded(mesh_xy, ngkmax)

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
                k_parts = [
                    _serve_ibz(ibz_rows[k0:k0 + k_step_s], b_lo, b_hi, pad_to=pad_to)
                    for k0 in range(0, nk_req, k_step_s)
                ]
                out = _concat_k_band_sharded(mesh_xy)(tuple(k_parts))
                for p_arr in k_parts:
                    p_arr.delete()
                return out

            bytes_per_band_req = max(1, nk_req * ns * ngk_loc * 16)
            max_strip_b = strip_limit // bytes_per_band_req
            strip_b = max(p_size, (max_strip_b // p_size) * p_size)

            def _serve_strip(s0: int, s1: int) -> jax.Array:
                w_strip = s1 - s0
                phys_hi = min(s1, nb_logical)
                n_phys = max(0, phys_hi - s0)
                local_pairs = []
                rel_base = b_lo - cache_lo + s0
                for dev in local_devs:
                    if n_phys == w_strip:
                        buf = np.ascontiguousarray(
                            host_shards[dev][ibz_rows, rel_base:rel_base + w_strip, :, :]
                        )
                    else:
                        buf = np.zeros(
                            (nk_req, w_strip, ns, ngk_loc), dtype=np.complex128
                        )
                        if n_phys > 0:
                            buf[:, :n_phys, :, :] = host_shards[dev][
                                ibz_rows, rel_base:rel_base + n_phys, :, :
                            ]
                    local_pairs.append((dev, buf))
                psi_g = put_local_device_shards(
                    (nk_req, w_strip, ns, ngk_pad), g_sharding, local_pairs
                )
                psi_b = g2b(psi_g)
                psi_g.delete()
                return psi_b

            if nb_padded <= strip_b:
                return _serve_strip(0, nb_padded)
            b_parts = [
                _serve_strip(s0, min(s0 + strip_b, nb_padded))
                for s0 in range(0, nb_padded, strip_b)
            ]
            out = _concat_b_band_sharded(mesh_xy)(tuple(b_parts))
            for p_arr in b_parts:
                p_arr.delete()
            return out

        def _cached_load(
            *,
            bands: tuple[int, int],
            k="full_bz",
            sharding=None,
            bispinor: bool = False,
            bispinor_lift: str | None = None,
            pad_to: int | None = None,
        ) -> jax.Array:
            b_lo, b_hi = int(bands[0]), int(bands[1])
            def _orig_fallback():
                if pad_to is not None:
                    return orig_load(
                        bands=bands, k=k, sharding=sharding,
                        bispinor=bispinor, bispinor_lift=bispinor_lift,
                        pad_to=pad_to,
                    )
                return orig_load(
                    bands=bands, k=k, sharding=sharding,
                    bispinor=bispinor, bispinor_lift=bispinor_lift,
                )
            if (
                bispinor
                or not (cache_lo <= b_lo < b_hi <= cache_hi)
                or sharding != band_spec
            ):
                return _orig_fallback()
            if isinstance(k, IBZRows):
                ibz_rows = np.asarray(k.rows, dtype=np.int64)
                return _serve_ibz(ibz_rows, b_lo, b_hi, pad_to=pad_to)
            if isinstance(k, str) and k == "ibz":
                return _serve_ibz(np.arange(nk_raw, dtype=np.int64), b_lo, b_hi, pad_to=pad_to)

            # Full-BZ unfold path via WfnLoader's public star-group + unfold API.
            if isinstance(k, str):
                if k != "full_bz":
                    return _orig_fallback()
                full_k_req = None
                req_list = list(range(int(wfn.symmetry().nk_tot)))
            else:
                full_k_req = np.asarray(k, dtype=np.int64)
                req_list = [int(v) for v in full_k_req.tolist()]
            if not req_list:
                return _orig_fallback()
            try:
                groups = wfn.full_k_parent_groups(full_k_req)
            except ValueError:
                return _orig_fallback()
            pos_of = {fk: idx for idx, fk in enumerate(req_list)}
            slots: list[jax.Array | None] = [None] * len(req_list)
            try:
                for parent, children in groups:
                    parent_psi = _serve_ibz(
                        np.asarray([int(parent)], dtype=np.int64), b_lo, b_hi, pad_to=pad_to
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
    centroids_frac = np.asarray(cent_dev)

    if orbit_aware:
        indices, orbit_id = unfold_orbits_on_lattice(
            snap_representatives_to_lattice(centroids_frac, fft_grid, Rinv, tau),
            fft_grid, Rinv, tau,
        )
        before = len(indices)
        indices = _restore_orbit_pool(indices, fft_grid, weight, Rinv, tau, M_cand)
        if len(indices) > before:
            indices, orbit_id = unfold_orbits_on_lattice(indices, fft_grid, Rinv, tau)
    else:
        indices, snapped, n_dups = snap_centroids_to_grid(
            centroids_frac, fft_grid, deduplicate=True)
        if n_dups > 0:
            snapped = ensure_unique_centroids(centroids_frac, fft_grid, rho=weight)
            indices = (np.round(snapped * np.asarray(fft_grid))
                       .astype(np.int64) % np.asarray(fft_grid))
        orbit_id = None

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
    "wfn_fi_file",
    "wfnq_fi_file",
    "dipole_file",
    "kin_ion_file",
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
        # the H-transform protecting conduction bands (from WFN.h5 + eqp1.dat).
        if window is not None and n_occ is not None and window.symmetric:
            nv = int(n_occ) - int(window.left[0])
            nc = int(window.left[1]) - int(n_occ)
            if nv > 0 and nc > 0:
                resolved["number_val_bands_fine"] = str(nv)
                resolved["number_cond_bands_fine"] = str(nc)
                has_kgrid_fine = bool(str(resolved.get("kgrid_fine", "")).strip())
                if "number_val_bands_coarse" in resolved and resolved["number_val_bands_coarse"]:
                    resolved["number_val_bands_coarse"] = str(nv)
                if "number_cond_bands_coarse" in resolved and resolved["number_cond_bands_coarse"]:
                    if has_kgrid_fine:
                        try:
                            cur_nc = int(str(resolved["number_cond_bands_coarse"]).strip())
                            resolved["number_cond_bands_coarse"] = str(max(cur_nc, nc))
                        except ValueError:
                            pass
                    else:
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
        deck_staging = _reserve_staging_path(out_deck)
        try:
            with open(deck_staging, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
            os.replace(deck_staging, out_deck)
            deck_staging = ""
        finally:
            if deck_staging:
                try:
                    os.unlink(deck_staging)
                except OSError:
                    pass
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
    cfg, src, mu_L, geom, out_tmp_dir, parent_gw_cfg, print_fn, *, mesh_xy=None,
):
    """Locate parent centroid coordinate table via rank-0 lookup (no P-rank MDS storm)."""
    _load_deps()
    explicit = str(getattr(cfg, "parent_centroids_file", "") or "").strip()
    if explicit:
        return os.path.abspath(explicit)
    deck_cent = getattr(getattr(parent_gw_cfg, "paths", None), "centroids_file", "") or ""
    if deck_cent:
        p_dir = os.path.dirname(os.path.abspath(cfg.parent_input_file))
        cand = deck_cent if os.path.isabs(deck_cent) else os.path.normpath(os.path.join(p_dir, deck_cent))
        cand_abs = os.path.abspath(cand)
        from file_io.commit_state import agreed_path_exists
        if agreed_path_exists(cand_abs, is_file=True, mesh=mesh_xy):
            return cand_abs
    found, _ = resolve_parent_centroids(
        cfg, src, mu_L, geom, out_tmp_dir, print_fn=print_fn, mesh_xy=mesh_xy,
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
    cfg, mesh_xy, *, print_fn=print, stages=None
) -> DownfoldResult:
    """Modern 1-q Q_ibz streaming downfold supporting ``mode = 'auto'``, ``'overlap'``, and ``'cur'``."""
    _load_deps()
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

    src = rank0_read_payload(
        cfg.source_restart,
        stage="downfold.resolve_restart_file",
        read=lambda: resolve_restart_file(cfg.source_restart),
        mesh=mesh_xy,
    )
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
            parent_input = rank0_read_payload(
                src,
                stage="downfold.discover_parent_input",
                read=lambda: discover_parent_input_file(src),
                mesh=mesh_xy,
            )
        parent_gw_cfg = LorraxConfig.from_input_file(parent_input)

    # Resolve mode="auto" from parent QP-rotation provenance, and keep explicit
    # mode="overlap" refusing on QP-rotated parents (WFN.h5 carries DFT orbitals).
    qp_src = geom.get("qp_state_source")
    is_qp_rotated = isinstance(qp_src, dict) and qp_src.get("qp_wfn_stamp") is not None
    if req_mode == "auto":
        mode = "cur" if is_qp_rotated else "overlap"
        log.info(
            f"  [downfold] mode=auto -> {mode} "
            f"({'QP-rotated parent bundle' if is_qp_rotated else 'DFT-orbital parent bundle'})"
        )
    else:
        mode = req_mode
    if mode == "overlap" and is_qp_rotated:
        raise ValueError(
            "GATE downfold_overlap_qp_wfn: got: mode='overlap' on a QP-rotated parent bundle; "
            "want: mode='cur' (or mode='auto', or DFT-orbital parent for mode='overlap'); "
            "why: overlap mode resamples psi_S from WFN.h5 (DFT orbitals), which disagrees with "
            "QP-rotated parent psi_L; fix: set mode = cur or mode = auto in [downfold]."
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

    wfn = WfnLoader(parent_gw_cfg.paths.wfn_file, mesh=mesh_xy)
    zl_src = None
    try:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        # P0-11: Authenticate parent WFN fingerprint & Coulomb policy against parent_gw_cfg + wfn.
        from common.parallel_transport import wfn_fingerprint as _df_wfn_fp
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
        if isinstance(qp_src, dict) and qp_src.get("wfn_fingerprint") and live_wfn_fp:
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
            cfg, src, mu_L, geom, tmp_dir, parent_gw_cfg, print_fn, mesh_xy=mesh_xy)
        centroids_L = _load_centroid_basis_rank0(
            parent_cent_path, fft_grid, sym=sym_use, mesh_xy=mesh_xy)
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

        # ---- Stage 2: Read ONLY the BSE fit-window slice of parent psi ---
        can_single_face = (
            ns != 4 and int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"])
        )
        stg.begin(2, "Fit-window wavefunctions", name="downfold.stage_psi_win")
        with timing.section("downfold.load_psi_win", announce=True, label="parent fit-window psi slice"):
            psi_L_nmu_win_canon = read_raw_parent_psi_slice(
                src, mesh_xy, band_range=(b_lo - b0_parent, b_hi - b0_parent),
                mu_pad=mu_L_pad, band_divisor=int(mesh_divisor(mesh_xy)),
            )
            nb_win_pad = int(psi_L_nmu_win_canon.shape[1])
            psi_L_nmu_win = basis_L.pack_axis(psi_L_nmu_win_canon, 3)
            need_sll = (mode == "cur") or bool(cfg.report_residual)
            psi_L_mun_win = (
                _psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_L_nmu_win)
                if (need_sll and not can_single_face) else None
            )
        stg.result(f"loaded bands [{b_lo}:{b_hi}) on {nk_parent} parent k (mu_L={mu_L})")

        # ---- Stage 3: Select / load / generate small basis R^S -----------
        stg.begin(3, "Small ISDF basis selection", name="downfold.stage_small_basis")
        psi_S_nmu_win_canon = None
        wfn_cache_active = False
        wfn_cache_nb = 0
        if mode == "overlap":
            cent_small_in = str(getattr(cfg, "centroids_file_small", "") or "").strip()
            _wfn_cache_ctx = (
                _cached_wfn_window(wfn, mesh_xy, (int(b_lo), int(b_hi)), bispinor=(ns == 4))
                if not cent_small_in else contextlib.nullcontext(False)
            )
            with _wfn_cache_ctx as _wfn_cached:
                wfn_cache_active = bool(_wfn_cached)
                wfn_cache_nb = max(0, int(b_hi) - int(b_lo)) if wfn_cache_active else 0
                with timing.section("downfold.select_overlap", announce=True, label="fresh small centroids"):
                    if cent_small_in:
                        loaded_S = _load_centroid_basis_rank0(
                            cent_small_in, fft_grid, sym=sym_use, mesh_xy=mesh_xy)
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

                # Sample psi^S directly from WFN.h5 ONLY on the exact retained band window [b_lo, b_hi)
                # (load_parent_psi_G pads the band axis to P = px * py matching psi_L_nmu_win with exact
                # zero-pad tail past b_hi and single_face=True avoids allocating a second psi_mun copy).
                with timing.section("downfold.sample_psi_small", announce=True, label="sample psi at small centroids"):
                    nb_win = int(b_hi - b_lo)
                    log.info(
                        f"  [downfold] sampling psi^S on retained window [{b_lo}:{b_hi}) "
                        f"({nb_win} of {nb_parent} parent bands)"
                    )
                    meta_S = SimpleNamespace(
                        nspinor=ns,
                        nk_tot=nk_tot,
                        fft_grid=fft_grid,
                        b_id_4_user=b_hi,
                        memory_per_device_gb=float(getattr(cfg, "memory_per_device_gb", 0.0) or 0.0),
                    )
                    band_chunk = min(max(int(mesh_divisor(mesh_xy)), 256), max(int(mesh_divisor(mesh_xy)), nb_win_pad))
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
                            mesh_xy, 0, nb_win, nb_win_pad
                        )(psi_S_nmu_win_canon)
                        psi_S_nmu_win_canon.delete()
                        psi_S_nmu_win_canon = _psi_s_pad
                    psi_S_nmu_win = basis_S.pack_axis(psi_S_nmu_win_canon, 3)
                    psi_S_mun_win = (
                        None if can_single_face
                        else _psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_S_nmu_win)
                    )
        else:
            # mode == "cur": build ONLY 1-q S_LL(q=0) and select whole orbits!
            with timing.section("downfold.select_cur", announce=True, label="CUR selection on 1-q S_LL(q=0)"):
                S_LL_q0_packed = pair_density_gram_parent(
                    psi_L_mun_win, psi_L_nmu_win, window,
                    left_plan=plan_L, right_plan=plan_L,
                    kgrid=kgrid, mesh_xy=mesh_xy, q_rows=[0], band_offset=b_lo,
                    psi_left_nmu=(psi_L_nmu_win if can_single_face else None),
                )
                S_LL_q0_canon = _unpack_1q_gram(S_LL_q0_packed, basis_L, basis_L)
                if S_LL_q0_packed is not S_LL_q0_canon:
                    S_LL_q0_packed.delete()
                S_q0 = jax.lax.with_sharding_constraint(
                    S_LL_q0_canon[0], NamedSharding(mesh_xy, P("x", "y")))
                keep_idx, sel = select_cur_centroids(
                    S_q0, cfg.mu_small, rcond=cfg.downfold_rcond,
                    select_tol=cfg.downfold_select_tol, mesh_xy=mesh_xy,
                    mu_large_logical=mu_L, print_fn=print_fn,
                    sym_perm=(None if parent_tables is None
                              else np.asarray(parent_tables.sym_perm)[:, :mu_L]),
                    validate_ceiling=(str(cfg.mu_small).strip().lower() == "auto"),
                )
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
            if psi_S_nmu_win is not psi_S_nmu_win_canon:
                psi_S_nmu_win_canon.delete()
            psi_S_mun_win = (
                None if can_single_face
                else _psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_S_nmu_win)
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
            parent_has_trs = (
                int(parent_tables.sym_perm.shape[0]) > int(parent_tables.n_sym_spatial)
            )
            perm_S, L_S = centroid_source_map_and_wrap(
                indices_S, sym_mats_spatial, tnp_spatial,
                np.asarray(lattice_S, dtype=np.int32), extend_trs=parent_has_trs, validate=True,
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

        src_zeta_path = resolve_zeta_path(
            os.path.dirname(os.path.abspath(src)), mu_l=0, for_write=False
        )
        out_zeta_path = ""
        out_zeta_staging = ""
        out_staging = ""
        zl_src = None
        zeta_slot_by_qfull: dict[int, int] = {}
        zeta_ngkmax = 0
        zeta_nq = 0
        try:
            if agreed_path_exists(src_zeta_path, is_file=True, mesh=mesh_xy):
                hdr_z = _read_recorded_isdf_header_rank0(src_zeta_path, mesh_xy=mesh_xy)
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
                        out_zeta_staging = rank0_transaction(
                            out_zeta_path,
                            stage="downfold.reserve_zeta",
                            write=lambda: _reserve_staging_path(out_zeta_path),
                            return_value=True,
                        )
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
                                out_zeta_staging,
                                expected_bytes=int(zeta_nq) * int(mu_S) * int(zeta_ngkmax) * 16,
                                nranks=int(process_count()),
                            )
                            copy_mf_header(src_zeta_path, out_zeta_staging, dst_mode="w")
                            write_isdf_header(out_zeta_staging, small_z_hdr, mode="a")

                        rank0_transaction(
                            out_zeta_path, stage="downfold.zeta_header", write=_init_out_zeta_file,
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
            out_staging = rank0_transaction(
                out_file,
                stage="downfold.reserve_out",
                write=lambda: _reserve_staging_path(out_file),
                return_value=True,
            )
            div = mesh_divisor(mesh_xy)
            mu_S_tag = padded_mu_axis(mu_S, div)
            band_tag = _loaded_band_axis(nb_parent, mesh_xy)

            g0_L_dev = None
            if geom.get("G0_mu_nu") is not None:
                g0_pad = np.zeros((mu_L_pad,), dtype=np.complex128)
                g0_pad[:mu_L] = np.asarray(geom["G0_mu_nu"], dtype=np.complex128)[:mu_L]
                g0_L_dev = device_put_process_local(g0_pad, NamedSharding(mesh_xy, P("y")))

            g0_S_dev = None
            head_wing_L_S = head_wing_R_S = None
            g0_from_zeta = None
            wing_fold_check = None

            operands_fn, project_fn = congruence(mesh_xy)
            check_face_fn = _face_finite_hermitian_program(mesh_xy)
            check_fin_fn = _all_finite_program(mesh_xy)
            reports = [None] * n_q_disk
            ev_all = np.zeros((n_q_disk, mu_S_pad), dtype=np.float64)
            res_names = tuple(n for n in ("W0_qmunu", "V_qmunu") if n in geom["present"]) if cfg.report_residual else ()
            eps = {n: np.full(n_q_disk, np.nan) for n in res_names}
            norms = {n: (np.full(n_q_disk, np.nan), np.full(n_q_disk, np.nan)) for n in res_names}

            pending_face_checks: list = []
            pending_ft_checks: list = []
            pending_zeta_checks: list = []
            pending_norms: list = []

            w0_series = geom.get("w0_provenance", {}).get("W0_qmunu")
            expected_out_bytes = (
                len(geom["present"]) * n_q_disk * mu_S * mu_S * 16
                + nk_parent * nb_parent * ns * mu_S * 16
                + nk_tot * nb_parent * 8
                + (mu_S * 16 if g0_L_dev is not None else 0)
                + (int(lr_meta["n_q"]) * int(lr_meta["n_L"]) * mu_S * 16 if lr_meta is not None else 0)
                + (int(vq_lr_meta["n_q"]) * mu_S * int(vq_lr_meta["nG_lr"]) * 16 if vq_lr_meta is not None else 0)
            )

            px_m, py_m = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            world_m = px_m * py_m

            with SlabIO(src, mode="r", mesh=mesh_xy) as src_io, \
                 SlabIO(out_staging, mode="w", mesh=mesh_xy, expected_bytes=expected_out_bytes) as dst_io:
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
                if geom.get("qp_state_source") is not None:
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

                # Pre-create ALL child datasets upfront (early_alloc=True enables async_contig POSIX)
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
                    dst_io.create_dataset(name, shape=(n_q_disk, mu_S, mu_S),
                                          dtype=np.complex128, attrs=t_attrs, early_alloc=True)

                psi_attrs = _shape_receipt_attrs(
                    (nk_parent, band_tag.carrier, ns, mu_S_pad),
                    (nk_parent, nb_parent, ns, mu_S),
                    axis_receipts=[(1, band_tag), (3, mu_S_tag)],
                )
                psi_attrs["psi_layout"] = "face"
                dst_io.create_dataset("psi_parent_y", shape=(nk_parent, nb_parent, ns, mu_S),
                                      dtype=np.complex128, attrs=psi_attrs, early_alloc=True)

                enk_host = np.asarray(geom["enk_full"], dtype=np.float64)
                enk_attrs = _shape_receipt_attrs(
                    (nk_tot, band_tag.carrier), (nk_tot, nb_parent),
                    axis_receipts=[(1, band_tag)],
                )
                dst_io.create_dataset("enk_full", shape=(nk_tot, nb_parent),
                                      dtype=np.float64, attrs=enk_attrs)

                if g0_L_dev is not None:
                    g0_attrs = _shape_receipt_attrs((mu_S_pad,), (mu_S,), axis_receipts=[(0, mu_S_tag)])
                    dst_io.create_dataset("G0_mu_nu", shape=(mu_S,), dtype=np.complex128, attrs=g0_attrs)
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
                if vq_lr_meta is not None:
                    dst_io.create_dataset(
                        f"{ZETA_VQ_LR_GROUP}/zeta",
                        shape=(int(vq_lr_meta["n_q"]), mu_S, int(vq_lr_meta["nG_lr"])),
                        dtype=np.complex128,
                        early_alloc=True,
                    )

                # Write enk_full directly as NumPy (SlabIO snapshots host arrays immediately,
                # avoiding deferred replicated jax.Array use-after-delete on multi-rank PHDF5!).
                enk_pad = np.zeros((nk_tot, band_tag.carrier), dtype=np.float64)
                enk_pad[:, :nb_parent] = enk_host
                dst_io.write_slab("enk_full", enk_pad, valid_shape=(nk_tot, nb_parent))
                dst_io.sync_writes()

                # Write child psi_parent_y with <= 256 MiB dynamic band chunks in BOTH modes
                with timing.section("downfold.write_psi", announce=True, label="write child psi_parent_y"):
                    b_div = int(np.lcm(px_m, py_m))
                    mu_w_pad = mu_S_pad if mode == "overlap" else max(mu_L_pad, mu_S_pad)
                    per_band_psi_bytes = max(1, nk_parent * ns * max(1, mu_w_pad // py_m) * 16)
                    raw_b_chunk = max(b_div, (256 << 20) // per_band_psi_bytes)
                    b_chunk = max(b_div, (raw_b_chunk // b_div) * b_div)
                    if mode == "overlap":
                        nb_win_live = int(b_hi - b_lo)
                        if nb_win_live <= b_chunk:
                            dst_io.write_slab(
                                "psi_parent_y", psi_S_nmu_win_canon,
                                offset=(0, b_lo - b0_parent, 0, 0),
                                global_shape=(nk_parent, nb_parent, ns, mu_S),
                                valid_shape=(nk_parent, nb_win_live, ns, mu_S),
                                async_contig=True,
                                overlap=True,
                                delete=False,
                            )
                        else:
                            for rel0 in range(0, nb_win_live, b_chunk):
                                rel1 = min(nb_win_live, rel0 + b_chunk)
                                n_loc = rel1 - rel0
                                n_pad_c = int(padded_axis(n_loc, b_div, name="overlap psi chunk").carrier)
                                psi_strip = _slice_band_window_nmu_program(
                                    mesh_xy, rel0, rel1, n_pad_c
                                )(psi_S_nmu_win_canon)
                                dst_io.write_slab(
                                    "psi_parent_y", psi_strip,
                                    offset=(0, b_lo - b0_parent + rel0, 0, 0),
                                    global_shape=(nk_parent, nb_parent, ns, mu_S),
                                    valid_shape=(nk_parent, n_loc, ns, mu_S),
                                    async_contig=True,
                                    overlap=True,
                                    delete=True,
                                )
                        dst_io.sync_writes()
                        if psi_S_nmu_win is not psi_S_nmu_win_canon:
                            psi_S_nmu_win_canon.delete()
                        psi_S_nmu_win_canon = None
                    else:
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
                            dst_io.write_slab(
                                "psi_parent_y", psi_c_S,
                                offset=(0, bc0, 0, 0),
                                global_shape=(nk_parent, nb_parent, ns, mu_S),
                                valid_shape=(nk_parent, n_loc, ns, mu_S),
                                async_contig=True,
                                overlap=True,
                                delete=True,
                            )

                # Optional external lr_io & dst_zeta_io handles (ExitStack guarantees
                # exception propagation onto dst_zeta_io._context_error and zero fd leaks).
                with contextlib.ExitStack() as _io_stack:
                    ext_lr_io = (
                        _io_stack.enter_context(SlabIO(lr_src_path, mode="r", mesh=mesh_xy))
                        if (lr_meta is not None and os.path.abspath(lr_src_path) != os.path.abspath(src))
                        else None
                    )
                    dst_zeta_io = (
                        _io_stack.enter_context(SlabIO(out_zeta_staging, mode="a", mesh=mesh_xy))
                        if (zl_src is not None and out_zeta_staging)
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

                    lr_reader = ext_lr_io if ext_lr_io is not None else src_io

                    # ---- THE FUSED 1-q Q_ibz STREAMING LOOP ------------------
                    # Hoist pair_density_gram_parent ONCE across all q_slots_full
                    # into QHostSpill / QDiskSpill (eliminating Qx redundant GEMM +
                    # k-FFT passes with 0 monolithic Q*M GPU allocation and O(N_q^0)
                    # Host RAM when QDiskSpill engages).
                    from common.collectives import (
                        is_q_spill as _is_q_spill,
                        is_host_spill as _is_host_spill,
                        release_host_spill as _release_host_spill,
                        release_q_slice as _release_q_slice,
                        should_use_disk_q_spill as _should_disk_q,
                        slice_host_spill as _slice_host_spill,
                    )
                    from common.gpu_utils import host_bytes_per_process
                    from distrib_la import ensure_sharding, mesh_platform as _mesh_platform
                    from file_io.restart_bundle import write_1q_face_sharded

                    _gram_spill = bool(n_q_disk > 1)
                    _df_is_cpu = (str(_mesh_platform(mesh_xy)).upper() == "CPU")
                    _n_loc_devs = max(1, len(mesh_xy.local_devices))
                    _gram_host_budget = (
                        float(host_bytes_per_process(0.80)) if _gram_spill else None
                    )
                    _ss_bytes = float(_n_loc_devs) * float(n_q_disk) * 16.0 * float(basis_S.n_packed) ** 2 / float(world_m)
                    _sl_bytes = float(_n_loc_devs) * float(n_q_disk) * 16.0 * float(basis_S.n_packed) * float(basis_L.n_packed) / float(world_m)
                    _ll_bytes = (
                        float(_n_loc_devs) * float(n_q_disk) * 16.0 * float(basis_L.n_packed) ** 2 / float(world_m)
                        if cfg.report_residual else 0.0
                    )
                    _live_gram_host = 0.0
                    use_disk_ss = _gram_spill and _should_disk_q(
                        qm_bytes=_ss_bytes, host_budget_bytes=_gram_host_budget,
                        live_host_bytes=_live_gram_host, is_cpu=_df_is_cpu,
                    )
                    if _gram_spill and not use_disk_ss:
                        _live_gram_host += _ss_bytes
                    use_disk_sl = _gram_spill and _should_disk_q(
                        qm_bytes=_sl_bytes, host_budget_bytes=_gram_host_budget,
                        live_host_bytes=_live_gram_host, is_cpu=_df_is_cpu,
                    )
                    if _gram_spill and not use_disk_sl:
                        _live_gram_host += _sl_bytes
                    use_disk_ll = bool(cfg.report_residual) and _gram_spill and _should_disk_q(
                        qm_bytes=_ll_bytes, host_budget_bytes=_gram_host_budget,
                        live_host_bytes=_live_gram_host, is_cpu=_df_is_cpu,
                    )
                    S_SS_all = None
                    S_SL_all = None
                    S_LL_all = None
                    pending_face_strips: list = []
                    try:
                        with timing.section("downfold.gram_hoisted", announce=True,
                                            label=f"hoisted pair-density Grams ({n_q_disk} q)"):
                            S_SS_all = _pair_density_gram_parent_hoisted(
                                psi_S_mun_win, psi_S_nmu_win, window,
                                left_plan=plan_S, right_plan=plan_S,
                                kgrid=kgrid, mesh_xy=mesh_xy,
                                q_rows=q_slots_full, band_offset=b_lo,
                                return_q_host_spill=_gram_spill,
                                psi_left_nmu=(psi_S_nmu_win if can_single_face else None),
                                use_disk_spill=use_disk_ss,
                            )
                            S_SL_all = _pair_density_gram_parent_hoisted(
                                psi_S_mun_win, psi_L_nmu_win, window,
                                left_plan=plan_S, right_plan=plan_L,
                                kgrid=kgrid, mesh_xy=mesh_xy,
                                q_rows=q_slots_full, band_offset=b_lo,
                                return_q_host_spill=_gram_spill,
                                psi_left_nmu=(psi_S_nmu_win if can_single_face else None),
                                use_disk_spill=use_disk_sl,
                            )
                            if cfg.report_residual:
                                S_LL_all = _pair_density_gram_parent_hoisted(
                                    psi_L_mun_win, psi_L_nmu_win, window,
                                    left_plan=plan_L, right_plan=plan_L,
                                    kgrid=kgrid, mesh_xy=mesh_xy,
                                    q_rows=q_slots_full, band_offset=b_lo,
                                    return_q_host_spill=_gram_spill,
                                    psi_left_nmu=(psi_L_nmu_win if can_single_face else None),
                                    use_disk_spill=use_disk_ll,
                                )

                        with timing.section("downfold.transfer_1q", announce=True,
                                            label=f"1-q streaming transfer ({n_q_disk} q)"):
                            present_names = tuple(geom["present"])
                            _df_pf_avail = float(host_bytes_per_process(0.9)) / float(max(1, len(present_names)))
                            _pf_threads = 2 if len(present_names) <= 2 else 1
                            _use_contig_face_write = bool(
                                mu_S_pad % world_m == 0 and dst_io.prepare_contig_write(present_names)
                            )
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
                                            io_threads=_pf_threads,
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
                                for q_slot in range(n_q_disk):
                                    q_full = int(q_slots_full[q_slot])

                                    if _is_host_spill(S_SS_all):
                                        S_SS_p = _slice_host_spill(S_SS_all, q_slot, q_slot + 1)
                                        if _is_q_spill(S_SS_all):
                                            _release_q_slice(S_SS_all, q_slot, q_slot + 1)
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

                                    # While T_q is hot at q=0, transport head vector & wings BEFORE
                                    # present_names so we can verify L_S W_S(0) R_S vs L_L W_L(0) R_L.
                                    if q_full == 0:
                                        if g0_L_dev is not None:
                                            g0_S_dev = transform_head_vector(g0_L_dev, T_q, 0, mesh_xy)
                                        if (geom.get("head_wing_L") is not None
                                                and geom.get("head_wing_R") is not None):
                                            head_wing_L_S, head_wing_R_S = transform_head_wings(
                                                geom["head_wing_L"], geom["head_wing_R"], T_q, mesh_xy,
                                                mu_L_logical=mu_L, mu_S_logical=mu_S,
                                            )

                                    S_LL_q = None
                                    if cfg.report_residual:
                                        if _is_host_spill(S_LL_all):
                                            S_LL_p = _slice_host_spill(S_LL_all, q_slot, q_slot + 1)
                                            if _is_q_spill(S_LL_all):
                                                _release_q_slice(S_LL_all, q_slot, q_slot + 1)
                                            owns_ll_p = True
                                        else:
                                            S_LL_p = S_LL_all if n_q_disk == 1 else S_LL_all[q_slot:q_slot + 1]
                                            owns_ll_p = (S_LL_p is not S_LL_all)
                                        S_LL_q = _unpack_1q_gram(S_LL_p, basis_L, basis_L)
                                        if S_LL_p is not S_LL_q and owns_ll_p:
                                            S_LL_p.delete()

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
                                        fin_d, diff_d, scale_d = check_face_fn(A_S_q)
                                        pending_face_checks.append((q_slot, name, fin_d, diff_d, scale_d))
                                        if cfg.report_residual and name in res_names:
                                            pending_norms.append((
                                                q_slot, name,
                                                observable_norm2(A_L_q, S_LL_q, mesh_xy),
                                                observable_norm2(A_S_q, S_SS_q, mesh_xy),
                                            ))
                                        if (q_full == 0 and name == "W0_qmunu"
                                                and head_wing_L_S is not None
                                                and head_wing_R_S is not None):
                                            _ll_pad = np.zeros((3, mu_L_pad), dtype=np.complex128)
                                            _rl_pad = np.zeros((mu_L_pad, 3), dtype=np.complex128)
                                            _ll_pad[:, :mu_L] = np.asarray(geom["head_wing_L"], dtype=np.complex128)[:, :mu_L]
                                            _rl_pad[:mu_L, :] = np.asarray(geom["head_wing_R"], dtype=np.complex128)[:mu_L, :]
                                            _ls_pad = np.zeros((3, mu_S_pad), dtype=np.complex128)
                                            _rs_pad = np.zeros((mu_S_pad, 3), dtype=np.complex128)
                                            _ls_pad[:, :mu_S] = np.asarray(head_wing_L_S, dtype=np.complex128)[:, :mu_S]
                                            _rs_pad[:mu_S, :] = np.asarray(head_wing_R_S, dtype=np.complex128)[:mu_S, :]
                                            _ll_x = device_put_process_local(_ll_pad, NamedSharding(mesh_xy, P(None, "x")))
                                            _ll_y = device_put_process_local(_ll_pad, NamedSharding(mesh_xy, P(None, "y")))
                                            _rl_y = device_put_process_local(_rl_pad, NamedSharding(mesh_xy, P("y", None)))
                                            _ls_x = device_put_process_local(_ls_pad, NamedSharding(mesh_xy, P(None, "x")))
                                            _rs_x = device_put_process_local(_rs_pad, NamedSharding(mesh_xy, P("x", None)))
                                            _rs_y = device_put_process_local(_rs_pad, NamedSharding(mesh_xy, P("y", None)))
                                            _lp_y = _rp_y = _lp_x = None
                                            try:
                                                _wfold = _wing_fold_program(mesh_xy)
                                                _fold_L_d = _wfold(_ll_x, A_L_q, _rl_y)
                                                _fold_S_d = _wfold(_ls_x, A_S_q, _rs_y)
                                                _lp_y, _rp_y = _wing_backproject_program(mesh_xy)(_ls_x, _rs_x, T_q)
                                                _lp_x = ensure_sharding(_lp_y, NamedSharding(mesh_xy, P(None, "x")))
                                                _fold_Lp_d = _wfold(_lp_x, A_L_q, _rp_y)
                                                _wdiff_d, _wnorm_d = _vec_diff_norm_program(mesh_xy)(_ll_y, _lp_y)
                                                wing_fold_check = (
                                                    _fold_L_d, _fold_S_d, _fold_Lp_d, _wdiff_d, _wnorm_d,
                                                )
                                            finally:
                                                if _lp_x is not _lp_y and isinstance(_lp_x, jax.Array) and not _lp_x.is_deleted():
                                                    _lp_x.delete()
                                                for _t in (_ll_x, _ll_y, _rl_y, _ls_x, _rs_x, _rs_y, _lp_y, _rp_y):
                                                    if isinstance(_t, jax.Array) and not _t.is_deleted():
                                                        _t.delete()
                                        A_L_q.delete()
                                        if _use_contig_face_write:
                                            dst_io.write_slab(
                                                name, A_S_q,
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
                                                sync=False, pending_out=pending_face_strips,
                                            )
                                            _safe_delete_written(A_S_q)
                                            if len(pending_face_strips) >= 2:
                                                dst_io.sync_writes()
                                                for _st in pending_face_strips:
                                                    if isinstance(_st, jax.Array) and not _st.is_deleted():
                                                        _st.delete()
                                                pending_face_strips.clear()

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
                                        pending_ft_checks.append((q_slot, check_fin_fn(Ft_S_q)))
                                        dst_io.write_slab(
                                            f"{LR_CHANNELS_GROUP}/Ft", Ft_S_q,
                                            offset=(lr_slot, 0, 0),
                                            global_shape=(int(lr_meta["n_q"]), int(lr_meta["n_L"]), mu_S),
                                            valid_shape=(1, int(lr_meta["n_L"]), mu_S),
                                            async_contig=True,
                                            overlap=True,
                                            delete=True,
                                        )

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
                                            fin_checks_out=pending_zeta_checks,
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
                                            fin_checks_out=pending_zeta_checks,
                                        )
                                        if q_full == 0 and g0_cap is not None:
                                            g0_from_zeta = g0_cap

                                    T_q.delete()
                                    if S_SS_q is not S_SS_all:
                                        S_SS_q.delete()
                            if pending_face_strips:
                                dst_io.sync_writes()
                                for _st in pending_face_strips:
                                    if isinstance(_st, jax.Array) and not _st.is_deleted():
                                        _st.delete()
                                pending_face_strips.clear()
                    finally:
                        _release_host_spill(S_SS_all)
                        _release_host_spill(S_SL_all)
                        _release_host_spill(S_LL_all)

                    # Write G0_mu_nu and W0_lr small metadata inside the same SlabIO session.
                    # Gather g0_S_host at exact logical shape (mu_S,) so SlabIO reopen after
                    # prepare_contig_write never clashes with pre-created (mu_S,) extent.
                    g0_S_host = None
                    if g0_S_dev is not None:
                        g0_S_host = np.asarray(gather_to_host(g0_S_dev), dtype=np.complex128).ravel()[:mu_S]
                        g0_S_dev.delete()
                        g0_S_dev = None
                        if not np.all(np.isfinite(g0_S_host)):
                            raise ValueError(
                                "GATE downfold_nonfinite: got: non-finite G0_mu_nu; "
                                "want: all-finite q=0 head vector; why: transform_head_vector overflowed; "
                                "fix: inspect parent G0_mu_nu and downfold_rcond."
                            )
                        dst_io.write_slab("G0_mu_nu", g0_S_host)
                        dst_io.sync_writes()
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

            # ---- Pre-commit numerical gates (ONE batched D2H pull) -----------
            _face_pulled, _ft_pulled, _z_pulled, _norms_pulled, _wing_pulled = jax.device_get((
                [(f, d, s) for _, _, f, d, s in pending_face_checks],
                [f for _, f in pending_ft_checks],
                pending_zeta_checks,
                [(nL, nS) for _, _, nL, nS in pending_norms],
                wing_fold_check,
            ))
            if not np.all(np.isfinite(ev_all)):
                raise ValueError(
                    "GATE downfold_nonfinite: got: non-finite S_SS eigenvalues; "
                    "want: all-finite spectrum across q; why: transfer eigensolve failed; "
                    "fix: inspect parent restart wavefunctions and downfold_rcond."
                )
            for (q_s, nm, _, _, _), (fin_v, diff_v, scale_v) in zip(pending_face_checks, _face_pulled):
                if int(np.asarray(fin_v)) == 0:
                    raise ValueError(
                        f"GATE downfold_nonfinite: got: non-finite entries in {nm} at q_slot={q_s}; "
                        "want: all-finite projected tensor; why: congruence overflowed or ingested NaN; "
                        "fix: inspect parent tensors and downfold_rcond."
                    )
                dv = float(np.asarray(diff_v))
                sv = float(np.asarray(scale_v))
                if not (np.isfinite(dv) and np.isfinite(sv)):
                    raise ValueError(
                        f"GATE downfold_nonfinite: got: non-finite Hermiticity residual in {nm} at q_slot={q_s}; "
                        "want: finite Hermitian tensor; why: congruence produced NaN/Inf; "
                        "fix: inspect parent tensors and downfold_rcond."
                    )
                if sv > 0.0 and (dv / sv) > 1e-5:
                    raise ValueError(
                        f"GATE downfold_non_hermitian: got: max |A - A^H|/max|A| = {dv / sv:.3e} "
                        f"in {nm} at q_slot={q_s}; want: <= 1e-5; "
                        "why: projected interaction tensor broke Hermiticity before commit; "
                        "fix: inspect parent tensor Hermiticity and downfold_rcond."
                    )
            for (q_s, _), ft_ok in zip(pending_ft_checks, _ft_pulled):
                if not bool(np.asarray(ft_ok)):
                    raise ValueError(
                        f"GATE downfold_nonfinite: got: non-finite W0_lr/Ft at q_slot={q_s}; "
                        "want: all-finite long-range channels; why: W0_lr transport overflowed; "
                        "fix: inspect parent W0_lr and downfold_rcond."
                    )
            for z_idx, z_ok in enumerate(_z_pulled):
                if not bool(np.asarray(z_ok)):
                    raise ValueError(
                        f"GATE downfold_nonfinite: got: non-finite zeta_q_G chunk #{z_idx}; "
                        "want: all-finite downfolded zeta; why: zeta contraction overflowed; "
                        "fix: inspect parent zeta_q.h5 and downfold_rcond."
                    )
            for (q_s, nm, _, _), (nL_h, nS_h) in zip(pending_norms, _norms_pulled):
                nL_val = float(np.asarray(nL_h)[0])
                nS_val = float(np.asarray(nS_h)[0])
                norms[nm][0][q_s] = nL_val
                norms[nm][1][q_s] = nS_val
                ratio = (nS_val / nL_val) if (np.isfinite(nL_val) and nL_val > 0.0 and np.isfinite(nS_val)) else np.nan
                eps[nm][q_s] = (
                    float(np.sqrt(max(0.0, 1.0 - ratio)))
                    if np.isfinite(ratio) else np.nan
                )
            if _wing_pulled is not None:
                fL_h = np.asarray(_wing_pulled[0], dtype=np.complex128)
                fS_h = np.asarray(_wing_pulled[1], dtype=np.complex128)
                fLp_h = np.asarray(_wing_pulled[2], dtype=np.complex128)
                wdiff_h = float(np.asarray(_wing_pulled[3]))
                wnorm_h = float(np.asarray(_wing_pulled[4]))
                if not (np.all(np.isfinite(fL_h)) and np.all(np.isfinite(fS_h))
                        and np.all(np.isfinite(fLp_h))
                        and np.isfinite(wdiff_h) and np.isfinite(wnorm_h)):
                    raise ValueError(
                        "GATE downfold_nonfinite: got: non-finite q=0 head-wing Schur fold; "
                        "want: finite L_S W_S(0) R_S and L_L W_L(0) R_L; "
                        "why: head-wing or W0(0) transport produced NaN/Inf; "
                        "fix: inspect parent head_wing_L/R and W0_qmunu."
                    )
                fLp_norm = max(float(np.linalg.norm(fLp_h)), 1e-300)
                fL_norm = max(float(np.linalg.norm(fL_h)), 1e-300)
                rel_proj_fold = float(np.linalg.norm(fS_h - fLp_h)) / fLp_norm
                rel_fold = float(np.linalg.norm(fS_h - fL_h)) / fL_norm
                wing_proj_err = wdiff_h / max(wnorm_h, 1e-300)
                log.info(
                    f"  [downfold/wings] q=0 Schur fold check: rel_err={rel_fold:.3e} "
                    f"(projected identity={rel_proj_fold:.3e}, wing proj_err={wing_proj_err:.3e})"
                )
                if not np.isfinite(rel_proj_fold) or rel_proj_fold > 1e-6:
                    raise ValueError(
                        f"GATE downfold_head_wing_fold_mismatch: got: projected Schur fold error "
                        f"{rel_proj_fold:.3e}; want: <= 1e-6; "
                        "why: L_S W_S(0) R_S disagrees with (L_S T_0) W_L(0) (T_0^H R_S); "
                        "fix: inspect transform_head_wings and q=0 congruence."
                    )
                if wing_proj_err < 1e-6 and (not np.isfinite(rel_fold) or rel_fold > 1e-6):
                    raise ValueError(
                        f"GATE downfold_head_wing_fold_mismatch: got: L_S W_S(0) R_S vs L_L W_L(0) R_L "
                        f"rel_err={rel_fold:.3e} (wing_proj_err={wing_proj_err:.3e}); want: <= 1e-6; "
                        "why: covariant head-wing transport broke Schur head fold; "
                        "fix: raise mu_small or inspect parent head_wing_L/R."
                    )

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

            if cfg.report_residual:
                _announce_residual(eps, print_fn)
                if eps:
                    worst_eps = float(np.max(np.concatenate(
                        [np.asarray(v, dtype=np.float64).ravel() for v in eps.values()]
                    )))
                else:
                    worst_eps = float("nan")
                if cfg.residual_refuse_above is not None:
                    limit = float(cfg.residual_refuse_above)
                    if not np.isfinite(worst_eps) or worst_eps > limit:
                        raise ValueError(
                            f"GATE downfold_residual_above_limit: got: worst eps_W={worst_eps:.3e}; "
                            f"want: finite <= {limit:g}; "
                            "why: residual_refuse_above tripped; "
                            "fix: raise mu_small or lower downfold_rcond."
                        )

            # g0_S_host was already gathered & checked finite before writing G0_mu_nu.
            if g0_S_host is None and g0_S_dev is not None:
                g0_S_host = np.asarray(gather_to_host(g0_S_dev), dtype=np.complex128).ravel()[:mu_S]
                g0_S_dev.delete()
                g0_S_dev = None
            if g0_S_dev is not None:
                g0_S_dev.delete()
            if g0_L_dev is not None:
                g0_L_dev.delete()
            if g0_S_host is not None and not np.all(np.isfinite(g0_S_host)):
                raise ValueError(
                    "GATE downfold_nonfinite: got: non-finite transported G0_mu_nu; "
                    "want: all-finite q=0 head vector; why: head-vector transport overflowed; "
                    "fix: inspect parent G0_mu_nu and downfold_rcond."
                )
            if g0_from_zeta is not None and not np.all(np.isfinite(g0_from_zeta)):
                raise ValueError(
                    "GATE downfold_nonfinite: got: non-finite zeta_S(q=0, G=0); "
                    "want: all-finite zeta head column; why: zeta transport overflowed; "
                    "fix: inspect parent zeta_q.h5 and downfold_rcond."
                )

            # Gate g0 parity BEFORE marking staged zeta done (never publish on mismatch)
            if out_zeta_staging:
                def _mark_and_gate_zeta() -> None:
                    _gate_g0_against_zeta(g0_from_zeta, g0_S_host, print_fn)
                    mark_zeta_done(out_zeta_staging)

                rank0_transaction(
                    out_zeta_path, stage="downfold.zeta_done", write=_mark_and_gate_zeta,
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

            # ---- Stage 5: Child bundle, provenance & BSE deck ----------------
            stg.begin(5, "Child bundle, provenance & BSE deck", name="downfold.stage_finalize")
            # Atomically write child centroid file & compute centroids_charge_md5 directly
            child_cent_file = os.path.join(tmp_dir, f"centroids_frac_{mu_S}_downfold.txt")
            child_md5 = _centroid_table_md5(indices_S, lattice_S, fft_grid)

            def _write_child_centroids_rank0() -> None:
                cent_staging = _reserve_staging_path(child_cent_file)
                try:
                    write_centroid_file(
                        cent_staging, indices_S, lattice_S, fft_grid,
                        header=_TABLE_HEADER + f"downfold ({mode}, mu_S={mu_S}) from {src}",
                    )
                    os.replace(cent_staging, child_cent_file)
                    cent_staging = ""
                finally:
                    if cent_staging:
                        try:
                            os.unlink(cent_staging)
                        except OSError:
                            pass

            rank0_transaction(
                child_cent_file, stage="downfold.child_centroids", write=_write_child_centroids_rank0,
            )

            # ---- Stage 7: ONE consolidated rank-0 finalize + atomic os.replace publish ----
            def _finalize_child_bundle():
                with open_h5_settled(out_staging, "a") as f:
                    set_commit_state(f, False)
                    f.attrs["centroids_charge_md5"] = child_md5
                    w0_prov = geom.get("w0_provenance") or {}
                    if w0_prov.get("gw") is not None:
                        f.attrs["gw_screening_diagrams"] = str(w0_prov["gw"])
                    if w0_prov.get("gw_compute_mode") is not None:
                        f.attrs["gw_compute_mode"] = str(w0_prov["gw_compute_mode"])

                    # Head scalars & S_cart_head (warn explicitly on any missing parent group)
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
                            if _wv is not None:
                                ds_wh.attrs[_wk] = str(_wv)
                    else:
                        _missing_head_groups.append("whead")
                    if geom.get("S_cart") is not None:
                        if "S_cart_head" in f:
                            del f["S_cart_head"]
                        ds_sc = f.create_dataset("S_cart_head", data=np.asarray(geom["S_cart"]))
                        _sc_a = geom.get("S_cart_attrs") or {}
                        ds_sc.attrs["convention"] = str(_sc_a.get("convention") or "cartesian_q2_coefficient")
                        ds_sc.attrs["omega_ry"] = float(_sc_a.get("omega_ry", 0.0))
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
                        ([b_lo, b_hi] if mode == "overlap" else [pop_lo, pop_hi]),
                        dtype=np.int64,
                    )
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
                        try:
                            g.attrs["parent_centroids_md5"] = _md5(parent_cent_path)
                        except OSError:
                            pass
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
                if out_zeta_staging:
                    os.replace(out_zeta_staging, out_zeta_path)
                os.replace(out_staging, out_file)

            rank0_transaction(out_file, stage="downfold.finalize", write=_finalize_child_bundle)
            out_staging = ""
            out_zeta_staging = ""
        except BaseException:
            _unlink_staging_rank0(out_staging, out_zeta_staging)
            raise

        # Auto-stage ready-to-run bse.in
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
        if zl_src is not None:
            try:
                zl_src.close()
            finally:
                zl_src = None
        if hasattr(wfn, "close"):
            wfn.close()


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


def _isdf_fft_grid(src_restart):
    from file_io.mf_header import read_mf_header
    from file_io.paths import resolve_zeta_path
    zeta = resolve_zeta_path(os.path.dirname(os.path.abspath(src_restart)), mu_l=0, for_write=False)
    if not os.path.isfile(zeta):
        return None
    try:
        return tuple(int(v) for v in read_mf_header(zeta).fft_grid)
    except (OSError, KeyError, ValueError) as exc:
        from common.log import message as _log_msg
        log.warning(
            f"  [downfold/zeta] could not read fft_grid from {zeta}: {exc}",
            extra=_log_msg(
                "downfold_zeta_fft_grid_unreadable",
                found=(os.path.basename(zeta), str(exc)),
            ),
        )
        return None


def _gate_g0_against_zeta(g0_from_zeta, g0_S_host, print_fn) -> None:
    if g0_S_host is None or g0_from_zeta is None:
        return
    _load_deps()
    g0 = np.asarray(g0_S_host).ravel()[:g0_from_zeta.shape[0]]
    g0_z = np.asarray(g0_from_zeta).ravel()
    if not (np.all(np.isfinite(g0)) and np.all(np.isfinite(g0_z))):
        raise ValueError(
            "GATE downfold_zeta_g0_mismatch: got: non-finite g0_S or zeta_S(q=0, G=0); "
            "want: all-finite matching q=0 G=0 head column; "
            "why: non-finite head or zeta transport; "
            "fix: inspect parent G0_mu_nu and zeta_q.h5."
        )
    denom = max(float(np.max(np.abs(g0))), 1e-300)
    rel = float(np.max(np.abs(g0_z - g0))) / denom
    verdict = "AGREE" if (np.isfinite(rel) and rel < 1e-8) else "DISAGREE"
    log.info(f"  [downfold/zeta] g0 cross-check: zeta_S(q=0, G=0) vs g0_S -> {verdict} (max rel {rel:.3e}).")
    if not np.isfinite(rel) or rel >= 1e-8:
        raise ValueError(
            f"GATE downfold_zeta_g0_mismatch: got: max rel diff={rel:.3e} between "
            f"zeta_S(q=0, G=0) and g0_S; want: finite < 1e-8; "
            "why: downfolded zeta_q.h5 disagrees with transported G0_mu_nu; "
            "fix: verify sibling zeta_q.h5 matches parent restart bundle."
        )


def resolve_parent_centroids(cfg, src_restart, mu_large, geom, out_dir, *,
                             print_fn=print, mesh_xy=None) -> tuple:
    """Resolve the parent basis's centroid coordinates (rank-0 MDS-safe lookup)."""
    _load_deps()
    from file_io.centroids import count_centroid_rows, write_centroid_file
    from file_io.mf_header import read_mf_header
    from file_io.restart_bundle import read_recorded_isdf_header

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
            return ("found", named, _isdf_fft_grid(src_restart), None)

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
        src_restart, stage="downfold.resolve_parent_centroids", read=_locate_rank0, mesh=mesh_xy,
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
                    try:
                        os.unlink(staging)
                    except OSError:
                        pass

        rank0_transaction(path_out, stage="downfold.parent_centroids", write=_write_parent_cent)
        return path_out, grid_out
    return path_out, grid_out

