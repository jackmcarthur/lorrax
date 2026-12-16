"""fH interpolation: band energies on an arbitrary k set from coarse-grid ψ.

The coarse-grid nodal basis (``isdf.galerkin``: orthonormal coefficients
``C̃_k`` on an orbit-closed node set, :func:`htransform_nodes`) carries the
band Hamiltonian of the fitted window as a node-pair kernel.  With the f-transform
``f(ε) = shift − a·ε^n``-type map of :func:`f_transform_eigs`, which
compresses the window's spectrum into a band-limited kernel,

    fH(R)   = N_k^{-1} Σ_k e^{+ik·R} C̃_k f(E_k) C̃_k†   (build_fH_R, ifftn)
    fH(k')  = Σ_R Σ_T w_ij e^{−ik'·(R+LT)} fH(R)_ij    (node_fourier, per path k')
    E(k')   = f^{-1}(eig fH(k'))                       (newton_inv)

``w_ij`` are the per-node-pair Wigner–Seitz weights of ``common.ws_images``
(minimal ``|R + LT + r_i − r_j|``, ``1/N_deg``), so every off-grid sum is
covariant under the space group.

``h_transform`` runs that on a k path; ``bandstructure.bse_setup`` runs the
same fH on a fine grid for the BSE.  The CLI is ``bandstructure.htransform``.
"""
import hashlib
import os
import time
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import erf
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import Meta
from common import timing
from common.band_degeneracy import DEGENERACY_TOL_RY
from common.log import get_logger
from common.units import RYD_TO_EV
from file_io.restart_bundle import read_eqp_energies
from runtime.padding import spec_divisor
from common.wfn_transforms import get_enk_bandrange
from isdf.galerkin import (
    GalerkinBasisMismatch,
    LOWER_MANIFOLD_MIN_GAP_EV,
    find_gapped_lower_manifold_split,
    fit_galerkin_basis,
    galerkin_rank_record,
    htransform_node_budget,
    read_embedded_nodes,
    read_galerkin_basis,
    spinor_band_count,
    verify_lower_manifold_split,
    write_galerkin_basis,
)
from common.fft_helpers import (
    FLAT_K_FFT_VALUE_RTOL,
    make_flat_k_ifftn,
    xla_reference,
)
from jax import shard_map
from common.staged_reshard import (
    concatenate_sharded_axis,
    face_to_batch_reshard,
    face_to_batch_reshard_supported,
)
from common.sharding_fit import fit_sharding as _fit
# Q's free r axis is zero-padded through ``runtime.padding`` and split over
# the full mesh product.  ``common.staged_reshard`` owns the exact
# product-band → product-r exchange used to put streamed wavefunctions there.
from common.ws_images import (pair_ws_box_fft_grid, pair_ws_code_fourier,
                              pair_ws_code_fourier_1r_step,
                              pair_ws_fold_box, pair_ws_grid_plan,  # noqa: F401
                              pair_ws_grid_plan_uses_fft,  # noqa: F401
                              pair_ws_images, pair_ws_local_codes,
                              pair_ws_lut)
from common.collectives import (
    allocate_q_host_spill,
    device_put_process_local,
    gather_to_host,
    is_host_spill,
    is_q_spill,
    release_host_spill,
    restore_from_host,
    slice_host_spill,
    spill_to_host,
    stream_q_host_row_slab_4d,
    to_transpose_partner,
    transpose_xy,
    write_q_host_slice,
    write_q_host_subtile,
)
from runtime.padding import padded_axis
from lxkit import ordered_psum, user_cache_dir
from distrib_la import (cuda_lhs_jit, eigh_local, mesh_key as _mesh_key,
                        panel_matmul, plan as _linalg_plan)

logger = get_logger(__name__)

#: Coarse grids at or below this k-point count dispatch flat-k IFFTs via the
#: XLA/cuFFT backend rather than loading a cold ``kconv_mathdx`` cubin (~318 ms
#: host/driver load for ~0.2 ms compute on 4^3 grids).
SMALL_KGRID_XLA_MAX_NK = 128

#: Cap per-chunk H2D upload of int16 WS pair-code tiles below PJRT's 512 MiB pinned limit.
_WS_CODE_H2D_CAP_BYTES = 256 << 20


def ibz_unfold_cache_key(ibz_unfold) -> str | None:
    """Content-addressed cache key for an ``ibz_unfold`` descriptor (never ``id()``)."""
    if ibz_unfold is None:
        return None
    h = hashlib.blake2b(digest_size=16)
    for attr in (
        "nk_irr", "nk_tot", "n_sym_spatial", "n_nodes", "nspinor",
        "irr_idx", "sym_idx", "node_perm", "node_L", "k_irr_frac",
        "spin_action_full", "tau_phase", "kirr_fullids",
    ):
        val = getattr(ibz_unfold, attr, None)
        h.update(attr.encode("ascii"))
        if val is None:
            h.update(b":none;")
        elif isinstance(val, (int, float, bool, str)):
            h.update(f":{val!r};".encode("utf-8"))
        else:
            arr = np.ascontiguousarray(np.asarray(val))
            h.update(f":{arr.dtype.str}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes())
    return h.hexdigest()


def _put_ws_code_chunked(shape: tuple[int, ...], sharding: NamedSharding,
                         payload: dict, index_key_fn) -> jax.Array:
    """Upload ``(n_c, r0_loc, r1_loc)`` int16 WS tiles in <= 256 MiB H2D chunks."""
    n_c = int(shape[0])
    max_local_bytes = max((int(a.nbytes) for a in payload.values()), default=0)
    if n_c <= 1 or max_local_bytes <= _WS_CODE_H2D_CAP_BYTES:
        return jax.make_array_from_callback(
            shape, sharding, lambda ix, p=payload: p[index_key_fn(ix[1:])])
    bytes_per_c = max(1, max_local_bytes // n_c)
    step_c = max(1, _WS_CODE_H2D_CAP_BYTES // bytes_per_c)
    chunks = []
    for c0 in range(0, n_c, step_c):
        c1 = min(n_c, c0 + step_c)
        c_shape = (c1 - c0,) + tuple(shape[1:])
        sub = {k: np.ascontiguousarray(v[c0:c1]) for k, v in payload.items()}
        chunks.append(jax.make_array_from_callback(
            c_shape, sharding, lambda ix, p=sub: p[index_key_fn(ix[1:])]))
    return jnp.concatenate(chunks, axis=0)

#: On-disk cache schema version for ``node_pair_table`` WS tie-code tiles.
_WS_DISK_CACHE_VERSION = 1


def _summa_panel_bytes(room_bytes) -> int:
    """Scale 2D SUMMA ``panel_bytes`` to ``max(64 MiB, min(1 GiB, room // 8))``."""
    floor_b = 64 << 20
    ceil_b = 1 << 30
    if isinstance(room_bytes, (int, float, np.integer, np.floating)):
        room_f = float(room_bytes)
        if not np.isfinite(room_f):
            return ceil_b if room_f > 0.0 else floor_b
        if room_f > 0.0:
            return max(floor_b, min(ceil_b, int(room_f) // 8))
    return floor_b


def _make_flat_k_ifftn_fast(mesh_xy: Mesh, kgrid_t: tuple[int, int, int],
                            sharding_spec, *, norm: str = "backward"):
    """Flat-k IFFT dispatcher: XLA/cuFFT for small grids (<=128 k), else mathdx."""
    if int(np.prod(kgrid_t)) <= SMALL_KGRID_XLA_MAX_NK:
        with xla_reference():
            return make_flat_k_ifftn(mesh_xy, kgrid_t, sharding_spec, norm=norm)
    return make_flat_k_ifftn(mesh_xy, kgrid_t, sharding_spec, norm=norm)


def _build_mesh_xy() -> Mesh:
    """The run's ('x','y') mesh — the one the module-top startup call built.

    History, shortest form: this was seven lines hand-rolling a mesh (one of
    five dialects, 2026-07-30 audit), then ``resolve_mesh``, then
    ``prepare_mesh`` once measurement answered the warm-up question — without
    the clique warm-up this driver's first collective fires from an XLA
    parallel-executor worker thread and jaxlib refuses communicator creation
    (MPI_Is_thread_main false; P=16 job 7884867 failed on all 16 ranks at the
    first ``load_centroids`` collective).  Since 2026-08-01 the mesh and its
    warm-up come from ``initialize_communicator_stack()`` at the top of this
    module, so this helper only hands back ``RUNTIME.mesh`` for the library
    callers (``initialize_wfns`` with ``mesh_xy=None``) that resolve the mesh
    late.  A second ``prepare_mesh()`` here would be a second Mesh object —
    a second set of communicators and a second copy of every shape-keyed jit
    cache.
    """
    from common.collectives import resolve_mesh
    return resolve_mesh()


# Canonical 1.0 interpolation basis cache prefix (``interp_basis_<N>.h5``)
# and legacy alias (``galerkin_dft.h5``) kept readable for existing runs.
# A QP run reuses a DFT fit only when this file (or a link the user placed
# here) carries the exact provenance; no other directory is searched.
INTERP_BASIS_PREFIX = "interp_basis"
GALERKIN_BASIS_FILE = "galerkin_dft.h5"

_WARMED_MESH_KEYS: set = set()


def _prewarm_mesh_cliques(mesh_xy: Mesh) -> None:
    """Warm mesh collective cliques once per mesh before SlabIO/reshard reads."""
    if int(mesh_xy.size) <= 1:
        return
    mkey = _mesh_key(mesh_xy)
    if mkey in _WARMED_MESH_KEYS:
        return
    from common.collectives import warm_mesh_cliques
    warm_mesh_cliques(mesh_xy, print_fn=lambda *_a, **_k: None)
    _WARMED_MESH_KEYS.add(mkey)


def _read_basis_header_probe(path: str) -> tuple[tuple[int, int] | None, int | None]:
    """Rank-local probe of ``(band_range, n_nodes)`` from a basis HDF5 file."""
    try:
        from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
        with open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S) as f:
            stored_br = None
            if "galerkin_band_range" in f:
                arr = np.asarray(
                    f["galerkin_band_range"][()], dtype=np.int64).reshape(-1)
                if arr.size == 2:
                    stored_br = (int(arr[0]), int(arr[1]))
            stored_n = None
            if "galerkin_node_shape" in f:
                narr = np.asarray(
                    f["galerkin_node_shape"][()], dtype=np.int64).reshape(-1)
                if narr.size >= 1:
                    stored_n = int(narr[0])
            return stored_br, stored_n
    except Exception:
        return None, None


def galerkin_basis_cache_path(input_dir: str, band_range: tuple[int, int], *,
                              centroid_subset_idx=None,
                              n_nodes: int | None = None) -> str | None:
    """Resolve a collision-safe interpolation basis cache path beside ``input_dir``.

    Canonical 1.0 filenames carry the interpolation-point count ``<N>``:

    - Base: ``interp_basis_<N>.h5``
    - Band-range collision fallback: ``interp_basis_<N>_b<b0>-<b1>.h5``
    - Downfolded subset: ``interp_basis_<N>_b<b0>-<b1>_df<hash>.h5``

    Readers probe matching ``interp_basis_<N>*.h5`` first, then fall back to
    legacy ``galerkin_dft*.h5`` (emitting a ``runtime.renames._note``) so
    existing runs reuse seamlessly.  When ``n_nodes`` is omitted (``None``),
    any existing matching ``interp_basis_*.h5`` is still preferred before
    falling back to legacy ``galerkin_dft*.h5`` for backward compatibility.
    Returns ``None`` when no candidate exists and ``input_dir`` is not
    writable.  Rank 0 inspects the filesystem once and broadcasts.
    """
    import re
    from common.collectives import rank0_read

    b0, b1 = int(band_range[0]), int(band_range[1])
    base_dir = os.path.abspath(os.fspath(input_dir))
    sel_tag = None
    if centroid_subset_idx is not None:
        sel_arr = np.asarray(centroid_subset_idx, dtype=np.int64).ravel()
        sel_tag = hashlib.sha256(sel_arr.tobytes()).hexdigest()[:10]
    n_int = None if n_nodes is None else int(n_nodes)

    def _decide():
        writable = os.path.isdir(base_dir) and os.access(base_dir, os.W_OK | os.X_OK)
        if n_int is not None:
            if sel_tag is not None:
                new_df = os.path.join(
                    base_dir,
                    f"{INTERP_BASIS_PREFIX}_{n_int}_b{b0}-{b1}_df{sel_tag}.h5",
                )
                if os.path.isfile(new_df):
                    return [new_df, None]
                legacy_df = os.path.join(
                    base_dir, f"galerkin_dft_b{b0}-{b1}_df{sel_tag}.h5")
                if os.path.isfile(legacy_df):
                    _, st_n = _read_basis_header_probe(legacy_df)
                    if st_n is None or st_n == n_int:
                        return [legacy_df, [os.path.basename(legacy_df), os.path.basename(new_df)]]
                return [new_df, None] if writable else [None, None]

            new_base = os.path.join(base_dir, f"{INTERP_BASIS_PREFIX}_{n_int}.h5")
            new_br = os.path.join(
                base_dir, f"{INTERP_BASIS_PREFIX}_{n_int}_b{b0}-{b1}.h5")
            target = new_base
            if os.path.isfile(new_base):
                st_br, _ = _read_basis_header_probe(new_base)
                if st_br is None or st_br == (b0, b1):
                    return [new_base, None]
                target = new_br
                if os.path.isfile(new_br):
                    return [new_br, None]

            # Legacy fallback: reuse matching galerkin_dft*.h5 seamlessly.
            legacy_base = os.path.join(base_dir, GALERKIN_BASIS_FILE)
            if os.path.isfile(legacy_base):
                st_br, st_n = _read_basis_header_probe(legacy_base)
                if ((st_br is None or st_br == (b0, b1))
                        and (st_n is None or st_n == n_int)):
                    return [legacy_base, [os.path.basename(legacy_base), os.path.basename(target)]]
            legacy_br = os.path.join(base_dir, f"galerkin_dft_b{b0}-{b1}.h5")
            if os.path.isfile(legacy_br):
                st_br, st_n = _read_basis_header_probe(legacy_br)
                if ((st_br is None or st_br == (b0, b1))
                        and (st_n is None or st_n == n_int)):
                    return [legacy_br, [os.path.basename(legacy_br), os.path.basename(target)]]
            return [target, None] if writable else [None, None]

        # n_nodes is None: probe any existing matching interp_basis_<N>*.h5 first.
        entries = sorted(os.listdir(base_dir)) if os.path.isdir(base_dir) else []
        if sel_tag is not None:
            pat_df = re.compile(
                rf"^{re.escape(INTERP_BASIS_PREFIX)}_\d+_b{b0}-{b1}_df{re.escape(sel_tag)}\.h5$"
            )
            for entry in entries:
                if pat_df.match(entry):
                    cand = os.path.join(base_dir, entry)
                    if os.path.isfile(cand):
                        return [cand, None]
            legacy_df = os.path.join(
                base_dir, f"galerkin_dft_b{b0}-{b1}_df{sel_tag}.h5")
            if os.path.isfile(legacy_df):
                return [
                    legacy_df,
                    [os.path.basename(legacy_df),
                     f"{INTERP_BASIS_PREFIX}_<N>_b{b0}-{b1}_df{sel_tag}.h5"],
                ]
            return [legacy_df, None] if writable else [None, None]

        pat_base = re.compile(rf"^{re.escape(INTERP_BASIS_PREFIX)}_\d+\.h5$")
        pat_br = re.compile(
            rf"^{re.escape(INTERP_BASIS_PREFIX)}_\d+_b{b0}-{b1}\.h5$"
        )
        fallback_new = None
        for entry in entries:
            if pat_base.match(entry):
                cand = os.path.join(base_dir, entry)
                if os.path.isfile(cand):
                    st_br, _ = _read_basis_header_probe(cand)
                    if st_br == (b0, b1):
                        return [cand, None]
                    if st_br is None and fallback_new is None:
                        fallback_new = cand
        for entry in entries:
            if pat_br.match(entry):
                cand = os.path.join(base_dir, entry)
                if os.path.isfile(cand):
                    return [cand, None]
        if fallback_new is not None:
            return [fallback_new, None]

        default_path = os.path.join(base_dir, GALERKIN_BASIS_FILE)
        candidate = default_path
        if os.path.isfile(default_path):
            st_br, _ = _read_basis_header_probe(default_path)
            if st_br is not None and st_br != (b0, b1):
                candidate = os.path.join(base_dir, f"galerkin_dft_b{b0}-{b1}.h5")
        if os.path.isfile(candidate):
            return [
                candidate,
                [os.path.basename(candidate), f"{INTERP_BASIS_PREFIX}_<N>.h5"],
            ]
        return [candidate, None] if writable else [None, None]

    n_key = "any" if n_int is None else str(n_int)
    chosen, legacy_note = rank0_read(
        f"{base_dir}:galerkin_basis_cache_path:b{b0}-{b1}:{sel_tag or 'full'}:n{n_key}",
        stage="galerkin_basis/resolve_path",
        read=_decide,
    )
    if legacy_note is not None:
        from runtime import renames
        renames._note(legacy_note[0], legacy_note[1], "interpolation basis")
    return chosen


def validate_centroid_subset_idx(selection, n_parent: int) -> np.ndarray:
    """Validate the ordered parent-to-child centroid row selection."""
    from file_io.centroids import validate_centroid_selection
    try:
        return validate_centroid_selection(selection, n_parent)
    except ValueError as exc:
        raise ValueError(f"htransform centroid subset: {exc}") from exc


def _node_rows(path):
    """Rank 0's reader of a node cache: its ``(n, 3)`` rows (JSON), or None
    when there is none yet."""
    if not os.path.isfile(path):
        return None
    return np.loadtxt(path, dtype=np.int64, ndmin=2).tolist()


def _window_density_on_grid(wfn, sym, band_range: tuple[int, int],
                            mesh_xy: Mesh | None,
                            band_chunk: int = 64) -> np.ndarray:
    """Real-space spin-summed window density ``rho_W(r)`` on the WFN FFT grid."""
    from centroid.sampling_metric import _quadrature_tables
    from common.collectives import single_device_mesh
    from common.wfn_layout import band_sphere_spec
    from gw.qsgw_density import rho_from_wfns
    from wfn_loader import IBZRows

    b0, b1 = (int(v) for v in band_range)
    ns = int(wfn.nspinor)
    mesh = single_device_mesh() if mesh_xy is None else mesh_xy
    parents, star_plan, _ = _quadrature_tables(wfn, sym)
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    k_spec = IBZRows(tuple(int(p) for p in parents))
    box_index = wfn.box_index(k=k_spec, cache=False)
    rho_k = np.zeros((len(parents),) + fft_grid, dtype=np.float64)
    for lo in range(b0, b1, int(band_chunk)):
        hi = min(lo + int(band_chunk), b1)
        psi_g = wfn.load(bands=(lo, hi), k=k_spec, sharding=band_sphere_spec())
        unit = np.ones((len(parents), hi - lo), dtype=np.float64)
        part = np.asarray(rho_from_wfns(
            psi_g, unit, np.ones(len(parents)), mesh=mesh, box_index=box_index,
            fft_grid=fft_grid, cell_volume=float(wfn.cell_volume),
            spin_degeneracy=float(2 // ns), per_k=True))
        rho_k += part
        del psi_g, part
    sym_rows = np.unique(np.concatenate([star_plan[int(p)][0] for p in parents]))
    row_slot = {int(r): i for i, r in enumerate(sym_rows)}
    row_w = np.zeros((len(parents), len(sym_rows)), np.float64)
    for i, p in enumerate(parents):
        for r, wt in zip(*star_plan[int(p)]):
            row_w[i, row_slot[int(r)]] += float(wt)
    row_fields = np.einsum("kg,kr->gr", row_w, rho_k.reshape(len(parents), -1))
    out = np.zeros(int(np.prod(fft_grid)), dtype=np.float64)
    for slot, r in enumerate(sym_rows):
        pb = sym.fft_grid_pullback(
            np.asarray([int(r)], dtype=np.int32), fft_grid,
            validate=True, cache=False)[0]
        out += row_fields[slot][pb]
    return np.maximum(out.reshape(fft_grid), 0.0)


def _orbit_kmeans_from_density(wfn, rho_window: np.ndarray, n_points: int,
                               mesh_xy: Mesh | None) -> np.ndarray:
    """Orbit-closed density-weighted k-means directly on ``rho_window``
    (supports isolated upper manifolds ``b0 > 0`` without GW's b0==0 gate)."""
    import math
    import symmetry_maps
    from centroid.charge_density import symmetrize_on_grid
    from centroid.kmeans_isdf import (
        _restore_orbit_pool,
        snap_centroids_to_grid,
        weighted_kmeans_jax,
    )
    from common.collectives import single_device_mesh

    mesh = single_device_mesh() if mesh_xy is None else mesh_xy
    mesh_axis = tuple(mesh.axis_names)
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    R, Rinv, tau = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn.avec), np.asarray(wfn.atom_crys),
        np.asarray(wfn.atom_types))
    R, Rinv, tau, _ = symmetry_maps.filter_lattice_invariant_group(
        fft_grid, R, Rinv, tau)
    n_sym = int(R.shape[0])
    avec_bohr = np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat)
    w_sym = symmetrize_on_grid(rho_window, R, tau)
    if n_sym > 1:
        n_rep = max(1, int(math.ceil(int(n_points) / float(n_sym))))
        reps = np.asarray(weighted_kmeans_jax(
            avec_bohr, w_sym, n_rep, return_labels=False,
            R=R, Rinv=Rinv, tau=tau, seed=0,
            mesh=mesh, mesh_axis=mesh_axis)[1])
        idx, _ = symmetry_maps.unfold_orbits_on_lattice(
            symmetry_maps.snap_representatives_to_lattice(
                reps, fft_grid, Rinv, tau), fft_grid, Rinv, tau)
        return np.asarray(_restore_orbit_pool(
            idx, fft_grid, w_sym, Rinv, tau, int(n_points)), dtype=np.int64)
    centers = np.asarray(weighted_kmeans_jax(
        avec_bohr, w_sym, int(n_points), return_labels=False, seed=0,
        mesh=mesh, mesh_axis=mesh_axis)[1])
    idx, _, _ = snap_centroids_to_grid(centers, fft_grid, deduplicate=True)
    return np.asarray(idx, dtype=np.int64)


def _detect_downfolded_bundle(input_dir: str, centroid_path: str,
                              params: dict | None = None,
                              mesh_xy: Mesh | None = None) -> bool:
    """Detect whether ``centroid_path`` / ``input_dir`` belongs to a downfolded child bundle."""
    from file_io.commit_state import rank0_read_payload

    cpath = os.path.abspath(str(centroid_path)) if centroid_path else ""
    idir = os.path.abspath(str(input_dir)) if input_dir else (
        os.path.dirname(cpath) if cpath else ""
    )
    restart_hint = None
    if params:
        r_raw = params.get("restart_file")
        if r_raw:
            restart_hint = (r_raw if os.path.isabs(str(r_raw))
                            else os.path.join(idir, str(r_raw)))

    def _probe() -> bool:
        if cpath and "downfold" in os.path.basename(cpath).lower():
            return True
        if cpath and os.path.isfile(cpath):
            try:
                with open(cpath, "r", encoding="utf-8", errors="ignore") as fh:
                    for _ in range(8):
                        ln = fh.readline()
                        if not ln:
                            break
                        if not ln.lstrip().startswith("#"):
                            break
                        if "downfold" in ln.lower():
                            return True
            except OSError:
                pass
        cands = []
        if restart_hint:
            cands.append(restart_hint)
        if idir:
            cands.append(os.path.join(idir, "tmp", "zeta_V_W0_restart.h5"))
            cands.append(os.path.join(idir, "zeta_V_W0_restart.h5"))
        for rpath in cands:
            if rpath and os.path.isfile(rpath):
                try:
                    from file_io.restart_bundle import read_downfold_provenance
                    if read_downfold_provenance(rpath) is not None:
                        return True
                except (OSError, ValueError, KeyError, RuntimeError):
                    pass
        return False

    return bool(rank0_read_payload(
        f"{cpath}:{idir}:downfold_probe",
        stage="htransform.downfold_probe",
        read=_probe,
        mesh=mesh_xy,
    ))


def estimate_htransform_node_count(wfn, nb_fit: int, *, band_start: int = 0,
                                   centroid_path: str = "", input_dir: str = "",
                                   params: dict | None = None,
                                   mesh_xy: Mesh | None = None) -> tuple[int, bool]:
    """Single-source-of-truth Layer-1 node estimate for ``MEMORY PLAN`` & setup.

    Matches :func:`bse.bse_jax._estimate_htransform_plan` and
    :func:`htransform_nodes`: uses :func:`isdf.galerkin.htransform_node_budget`
    instead of hardcoded ``nb_fit * 22`` and accounts for downfolded child
    centroid decoupling.  Returns ``(n_nodes_est, is_decoupled)``.
    """
    from file_io.commit_state import rank0_read_payload
    from isdf.galerkin import KMEANS_ABOVE

    nbf = max(1, int(nb_fit))
    ns = int(getattr(wfn, "nspinor", 1) or 1)
    atom_types = getattr(wfn, "atom_types", None)
    n_atoms = int(getattr(wfn, "nat", 0) or (len(atom_types) if atom_types is not None else 1) or 1)
    fft_grid = getattr(wfn, "fft_grid", None)
    n_rtot = (int(np.prod([int(v) for v in fft_grid]))
              if fft_grid is not None else None)
    n_mu_est = 0
    if centroid_path:
        cpath = os.path.abspath(str(centroid_path))

        def _count_rows() -> int:
            if not os.path.isfile(cpath):
                return 0
            try:
                from file_io.centroids import count_centroid_rows
                return int(count_centroid_rows(cpath))
            except (OSError, ValueError, KeyError, RuntimeError):
                return 0

        n_mu_est = int(rank0_read_payload(
            f"{cpath}:centroid_count",
            stage="htransform.centroid_count",
            read=_count_rows,
            mesh=mesh_xy,
        ))
    is_downfolded = _detect_downfolded_bundle(
        input_dir, centroid_path, params=params, mesh_xy=mesh_xy)
    rank_short = (n_mu_est > 0 and ns * n_mu_est < nbf)
    decoupled = bool(is_downfolded or rank_short)
    budget_cap = n_rtot if (decoupled or n_mu_est <= 0) else n_mu_est
    budget = htransform_node_budget(
        n_bands=nbf,
        nspinor=ns,
        n_atoms=n_atoms,
        cell_volume=getattr(wfn, "cell_volume", None),
        n_semicore=0.0,
        refined=(int(band_start) == 0),
        max_nodes=budget_cap,
    )
    want = int(budget.n_nodes)
    if (not decoupled) and n_mu_est > 0 and n_mu_est <= KMEANS_ABOVE * want:
        return int(n_mu_est), False
    return int(want), decoupled


def htransform_nodes(wfn, centroid_indices, band_range, *, wfn_path: str,
                     basis_path: str | None, log_fn=None,
                     rho_window: np.ndarray | None = None,
                     sym=None, mesh_xy: Mesh | None = None,
                     n_semicore: float = 0.0,
                     centroid_lattice=None,
                     decouple_nodes: bool = False,
                     return_cache_path: bool = False,
                     cache_dir: str | None = None):
    """The node set of the nodal basis, ``(n, 3)`` lattice indices.

    Uses Layer-1 :func:`isdf.galerkin.htransform_node_budget` on spinor bands
    ``W = (2 / n_s) * (b1 - b0)`` (fixing the 2x scalar-vs-spinor mismatch)
    with the per-state-normalized L^2 phase-space prior when the window
    density ``rho_window`` is available (or computed on demand from the WFN).
    Up to ``KMEANS_ABOVE x want`` centroids the nodes are the ISDF centroids
    (rows on their own ``centroid_lattice``); above it an orbit-closed
    density-weighted k-means selection of ``want`` FFT-box points is built
    directly on ``rho_window`` (for ALL ``b0 >= 0``, zero extra WFN reads and
    zero pair-product QRCP).  Cached nodes are probed from embedded ``/nodes``
    inside existing ``interp_basis_*.h5`` files first, with read-only legacy
    fallback to ``galerkin_nodes_*.txt``; no new sidecar ``.txt`` files are
    written (``write_galerkin_basis`` embeds ``/nodes`` directly inside
    ``interp_basis_<N>.h5``).  Every rank must enter.
    """
    import hashlib
    import json
    from centroid.kmeans_isdf import KMEANS_VERSION
    from common.collectives import rank0_read
    from common.parallel_transport import wfn_fingerprint
    from isdf.galerkin import KMEANS_ABOVE, NODE_SELECTION_VERSION
    from wfn_loader import WfnLoader

    log = log_fn if log_fn is not None else (lambda *a, **k: None)
    centroids = np.asarray(centroid_indices, dtype=np.int64).reshape(-1, 3)
    b0, b1 = (int(v) for v in band_range)
    nb = b1 - b0
    nspinor = int(getattr(wfn, "nspinor", 2))
    W = spinor_band_count(nb, nspinor)
    n_atoms = int(getattr(wfn, "nat", len(getattr(wfn, "atom_types", (1,))) or 1))
    cell_volume = getattr(wfn, "cell_volume", None)
    n_sc = 0.0 if b0 > 0 else float(n_semicore)
    sym_eff = sym
    if sym_eff is None and isinstance(wfn, WfnLoader):
        sym_eff = wfn.symmetry()
    # Scan rho_window when centroids exceed the absolute Weyl floor (subsampling)
    # OR when decouple_nodes=True (downfolded BSE centroid targets whose count
    # and placement cover only the BSE sub-window, not the full Galerkin manifold).
    rho_w = rho_window
    if (rho_w is None and sym_eff is not None and isinstance(wfn, WfnLoader)
            and (bool(decouple_nodes)
                 or centroids.shape[0] > KMEANS_ABOVE * max(1, 4 * W))):
        rho_w = _window_density_on_grid(wfn, sym_eff, (b0, b1), mesh_xy)
    use_refined = (b0 == 0)
    n_rtot = int(np.prod(wfn.fft_grid)) if getattr(wfn, "fft_grid", None) is not None else None
    budget_cap = n_rtot if bool(decouple_nodes) else int(centroids.shape[0])
    budget = htransform_node_budget(
        n_bands=nb,
        nspinor=nspinor,
        n_atoms=n_atoms,
        rho_window=rho_w,
        cell_volume=cell_volume,
        n_semicore=n_sc,
        refined=use_refined,
        max_nodes=budget_cap,
    )
    want = int(budget.n_nodes)
    if not bool(decouple_nodes) and centroids.shape[0] <= KMEANS_ABOVE * want:
        return (centroids, None) if return_cache_path else centroids
    if rho_w is None and sym_eff is not None and isinstance(wfn, WfnLoader):
        rho_w = _window_density_on_grid(wfn, sym_eff, (b0, b1), mesh_xy)
    use_density_kmeans = (rho_w is not None)
    selector_name = (
        "bandstructure.fh_interp._orbit_kmeans_from_density"
        if use_density_kmeans
        else "isdf.galerkin._expand_orbit_closed_nodes"
    )
    params = dict(selector=selector_name,
                  version=NODE_SELECTION_VERSION, kmeans=KMEANS_VERSION,
                  n_points=want, spinor_bands=W, orbit=True, rho_power=1,
                  seed=0, fit_window=[[b0, b1], [b0, b1]])
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()
                         ).hexdigest()[:10]
    wfn_hash = wfn_fingerprint(wfn)
    tag = f"{want}_b{b0}-{b1}_{wfn_hash[:12]}_{key}"
    fft_grid_t = tuple(int(v) for v in wfn.fft_grid)
    nodes_payload = {
        "selector": selector_name,
        "version": str(NODE_SELECTION_VERSION),
        "kmeans_version": str(KMEANS_VERSION),
        "n_points": int(want),
        "spinor_bands": int(W),
        "params_hash": str(key),
        "wfn_hash": str(wfn_hash),
        "lattice": fft_grid_t,
    }
    if cache_dir is not None:
        search_dir = os.path.abspath(os.fspath(cache_dir))
    elif basis_path is not None and basis_path != "auto":
        bp = os.path.abspath(os.fspath(basis_path))
        search_dir = bp if os.path.isdir(bp) else os.path.dirname(bp)
    else:
        search_dir = None
    explicit_h5 = (
        os.path.abspath(os.fspath(basis_path))
        if (basis_path is not None and basis_path != "auto"
            and str(basis_path).endswith(".h5"))
        else None
    )
    as_nodes = lambda rows: np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    if search_dir is not None:
        def _probe_cached_nodes():
            cands: list[str] = []
            if explicit_h5 is not None and os.path.isfile(explicit_h5):
                cands.append(explicit_h5)
            if os.path.isdir(search_dir):
                prefix = f"{INTERP_BASIS_PREFIX}_"
                for entry in sorted(os.listdir(search_dir)):
                    if (entry.startswith(prefix) and entry.endswith(".h5")
                            and ".partial." not in entry):
                        cand = os.path.join(search_dir, entry)
                        if cand not in cands and os.path.isfile(cand):
                            cands.append(cand)
            for cand in cands:
                try:
                    embedded = read_embedded_nodes(
                        cand,
                        expected_params_hash=key,
                        expected_wfn_hash=wfn_hash,
                    )
                except OSError:
                    embedded = None
                if embedded is not None:
                    return ["embedded", cand, embedded["indices"].tolist()]
            legacy_txt = os.path.join(search_dir, f"galerkin_nodes_{tag}.txt")
            rows = _node_rows(legacy_txt)
            if rows is not None:
                return ["legacy_txt", legacy_txt, rows]
            return None

        hit = rank0_read(
            f"{search_dir}:htransform_nodes:{tag}",
            stage="htransform_nodes/reuse",
            read=_probe_cached_nodes,
        )
        if hit is not None:
            src_kind, src_path, rows = hit
            nodes = as_nodes(rows)
            if src_kind == "legacy_txt":
                from runtime import renames
                renames._note(
                    os.path.basename(src_path),
                    f"{INTERP_BASIS_PREFIX}_{nodes.shape[0]}.h5:/nodes",
                    "interpolation nodes sidecar",
                )
            log(f"  [nodes] REUSED {src_path}: {nodes.shape[0]} k-means nodes "
                f"for {nb} file / {W} spinor bands (budget {want}, N_mu {centroids.shape[0]})")
            return (nodes, nodes_payload) if return_cache_path else nodes
    t0 = time.perf_counter()
    if use_density_kmeans:
        local = as_nodes(_orbit_kmeans_from_density(wfn, rho_w, want, mesh_xy))
    else:
        from isdf.galerkin import _expand_orbit_closed_nodes
        local = as_nodes(_expand_orbit_closed_nodes(
            centroids[:0], centroids, sym_eff,
            type("_M", (), {"fft_grid": wfn.fft_grid})(),
            target_n=want)) if sym_eff is not None else centroids[:want]
    nodes = as_nodes(rank0_read(f"{wfn_path}:htransform_nodes:{tag}",
                                stage="htransform_nodes/broadcast",
                                read=local.tolist))
    log(f"  [nodes] k-means: {nodes.shape[0]} orbit-closed nodes for "
        f"{nb} file / {W} spinor bands (L^2 prior {want}, floor "
        f"{budget.floor:.1f}, Weyl {budget.weyl_floor:.0f}, "
        f"f_mat={budget.material_fraction:.2f}) instead of the "
        f"{centroids.shape[0]} ISDF centroids, {time.perf_counter() - t0:.1f} s")
    return (nodes, nodes_payload) if return_cache_path else nodes


def streaming_galerkin_solve(wfn, sym, meta, centroid_indices, mesh_xy: Mesh,
                             band_range: tuple[int, int],
                             log_fn=None,
                             band_chunk_size: int = 64,
                             bispinor: bool = False,
                             qr_eps: float = 1.0e-3,
                             basis_path: str | None = None,
                             rank_record_fn=None, *,
                             wfn_path: str | None = None,
                             need_backmap: bool = True,
                             ctilde_spec: P | None = None,
                             centroid_lattice=None,
                             decouple_galerkin_nodes: bool | str = False,
                             k_storage: str = "full_bz",
                             progress_fn=None,
                             cache_dir: str | None = None,
                             centroid_subset_idx=None):
    """Resolve htransform policy around the reusable nodal fit service.

    ``centroid_indices`` are rows on ``centroid_lattice`` (default: the FFT box).
    The nodes are :func:`htransform_nodes` (``wfn_path`` is the WFN file the
    k-means reads when the bundle has more centroids than the adaptive node
    budget; ``None`` keeps the centroids).  ``basis_path`` is either an explicit
    immutable basis file path, ``"auto"`` (resolved via
    :func:`galerkin_basis_cache_path` inside ``cache_dir`` using the selected
    ``n_nodes`` as ``interp_basis_<N>.h5`` with legacy ``galerkin_dft*.h5``
    fallback), or ``None`` (fit in memory without an artifact).  If the file
    exists and ``read_galerkin_basis`` finds the exact provenance (WFN
    fingerprint, centroids, nodes, band window, grids, selection version), it
    is reused.  A file fitted for other inputs is left untouched and the
    basis is refit in memory.  With no file the fit is published there with
    embedded ``/nodes`` metadata (zero ``galerkin_nodes_*.txt`` sidecars).
    """
    if log_fn is None:
        log_fn = lambda *args, **kwargs: None
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    cent_lat = (fft_grid if centroid_lattice is None
                else tuple(int(v) for v in centroid_lattice))
    centroids_arr = np.asarray(centroid_indices, dtype=np.int64).reshape(-1, 3)
    nb_fit = int(band_range[1]) - int(band_range[0])
    nspinor = int(meta.nspinor)
    auto_decouple = (
        isinstance(decouple_galerkin_nodes, str)
        and decouple_galerkin_nodes.strip().lower() == "auto"
    )
    decouple_flag = (
        (nspinor * int(centroids_arr.shape[0]) < nb_fit)
        if auto_decouple else bool(decouple_galerkin_nodes)
    )
    auto_path = (basis_path == "auto")
    nodes_search_dir = (
        cache_dir if auto_path
        else (os.path.dirname(os.path.abspath(os.fspath(basis_path)))
              if basis_path is not None else None)
    )
    nodes_payload = None
    if wfn_path is None:
        nodes, node_lat = centroids_arr, cent_lat
    else:
        nodes, nodes_payload = htransform_nodes(
            wfn, centroid_indices, band_range, wfn_path=wfn_path,
            basis_path=(None if auto_path else basis_path),
            cache_dir=nodes_search_dir,
            log_fn=log_fn, sym=sym, mesh_xy=mesh_xy,
            centroid_lattice=cent_lat,
            decouple_nodes=bool(decouple_flag),
            return_cache_path=True)
        if not isinstance(nodes_payload, dict):
            nodes_payload = None
        same_as_centroids = (
            nodes.shape == centroids_arr.shape
            and np.array_equal(nodes, centroids_arr))
        node_lat = cent_lat if same_as_centroids else fft_grid
    if auto_path:
        resolved_basis_path = (
            galerkin_basis_cache_path(
                cache_dir, band_range,
                centroid_subset_idx=centroid_subset_idx,
                n_nodes=int(nodes.shape[0]),
            )
            if cache_dir is not None else None
        )
    else:
        resolved_basis_path = os.fspath(basis_path) if basis_path is not None else None
    if resolved_basis_path is not None:
        from file_io.commit_state import rank0_read_payload
        _basis_exists = bool(rank0_read_payload(
            resolved_basis_path,
            stage="htransform.galerkin_basis.lexists",
            read=lambda: os.path.lexists(resolved_basis_path),
            mesh=mesh_xy,
        ))
        publish = not _basis_exists
    else:
        publish = False
    if resolved_basis_path is not None and not publish:
        _prewarm_mesh_cliques(mesh_xy)
        try:
            with timing.section("ht.galerkin_load"):
                basis = read_galerkin_basis(
                    os.fspath(resolved_basis_path), wfn=wfn, meta=meta,
                    centroid_indices=centroid_indices, node_indices=nodes,
                    band_range=band_range, bispinor=bispinor, refit_rcond=qr_eps,
                    mesh_xy=mesh_xy,
                    need_backmap=bool(need_backmap),
                    ctilde_spec=ctilde_spec,
                    centroid_lattice=cent_lat,
                    node_lattice=node_lat,
                    sym=sym,
                    k_storage=k_storage)
        except GalerkinBasisMismatch as exc:
            log_fn(f"  [galerkin-basis] REFIT: {resolved_basis_path} was fitted for "
                   f"other inputs ({exc}); fitting in memory, the file is "
                   "left unchanged")
        else:
            log_fn(
                f"  [galerkin-basis] REUSED {resolved_basis_path}: physical rank "
                f"{basis.rank_physical} in carried extent "
                f"{basis.rank_carrier}, {len(basis.node_indices)} nodes, "
                f"metric eps {basis.metric_eps:.3e}")
            if rank_record_fn is not None:
                rank_record_fn(galerkin_rank_record(basis, meta=meta))
            return basis

    # Fit strictly on IBZ k_domain="ibz" (when sym.nk_red < sym.nk_tot) so
    # sampling, metric NNLS, Loewdin, and disk interp_basis_<N>.h5 stay O(nk_irr).
    try:
        basis = fit_galerkin_basis(
            wfn, sym, meta, centroid_indices, mesh_xy, band_range,
            node_indices=nodes,
            centroid_lattice=cent_lat,
            node_lattice=node_lat,
            log_fn=log_fn,
            band_chunk_size=band_chunk_size,
            bispinor=bispinor,
            refit_rcond=qr_eps,
            rank_record_fn=rank_record_fn,
            k_storage="ibz",
            need_backmap=bool(need_backmap),
            progress_fn=progress_fn,
        )
    except ValueError as exc:
        if (auto_decouple and not decouple_flag and wfn_path is not None
                and "not positive definite" in str(exc)
                and int(centroids_arr.shape[0]) < int(np.prod(fft_grid))):
            log_fn(
                f"  [nodes] centroid set ({centroids_arr.shape[0]} sites) could not "
                f"resolve {nb_fit}-band Galerkin Gram; auto-decoupling nodes onto "
                "the FFT grid"
            )
            nodes, nodes_payload = htransform_nodes(
                wfn, centroid_indices, band_range, wfn_path=wfn_path,
                basis_path=(None if auto_path else basis_path),
                cache_dir=nodes_search_dir,
                log_fn=log_fn, sym=sym, mesh_xy=mesh_xy,
                centroid_lattice=cent_lat, decouple_nodes=True,
                return_cache_path=True)
            if not isinstance(nodes_payload, dict):
                nodes_payload = None
            node_lat = fft_grid
            if auto_path and cache_dir is not None:
                resolved_basis_path = galerkin_basis_cache_path(
                    cache_dir, band_range,
                    centroid_subset_idx=centroid_subset_idx,
                    n_nodes=int(nodes.shape[0]),
                )
                if resolved_basis_path is not None:
                    from file_io.commit_state import rank0_read_payload
                    publish = not bool(rank0_read_payload(
                        resolved_basis_path,
                        stage="htransform.galerkin_basis.lexists_decoupled",
                        read=lambda: os.path.lexists(resolved_basis_path),
                        mesh=mesh_xy,
                    ))
                else:
                    publish = False
            basis = fit_galerkin_basis(
                wfn, sym, meta, centroid_indices, mesh_xy, band_range,
                node_indices=nodes,
                centroid_lattice=cent_lat,
                node_lattice=node_lat,
                log_fn=log_fn,
                band_chunk_size=band_chunk_size,
                bispinor=bispinor,
                refit_rcond=qr_eps,
                rank_record_fn=rank_record_fn,
                k_storage="ibz",
                need_backmap=bool(need_backmap),
                progress_fn=progress_fn,
            )
        else:
            raise
    if publish and auto_path and cache_dir is not None:
        final_n = len(basis.requested_nodes or basis.node_indices)
        if final_n != int(nodes.shape[0]):
            resolved_basis_path = galerkin_basis_cache_path(
                cache_dir, band_range,
                centroid_subset_idx=centroid_subset_idx,
                n_nodes=int(final_n),
            )
            if resolved_basis_path is not None:
                from file_io.commit_state import rank0_read_payload
                publish = not bool(rank0_read_payload(
                    resolved_basis_path,
                    stage="htransform.galerkin_basis.lexists_expanded",
                    read=lambda: os.path.lexists(resolved_basis_path),
                    mesh=mesh_xy,
                ))
            else:
                publish = False
    if publish and resolved_basis_path is not None:
        with timing.section("ht.galerkin_write"):
            write_galerkin_basis(
                os.fspath(resolved_basis_path), basis, wfn=wfn, meta=meta,
                centroid_indices=centroid_indices, bispinor=bispinor,
                refit_rcond=qr_eps, mesh_xy=mesh_xy,
                centroid_lattice=cent_lat, node_lattice=node_lat,
                nodes_payload=nodes_payload)
        log_fn(
            f"  [galerkin-basis] FITTED and published physical rank "
            f"{basis.rank_physical} to {resolved_basis_path}")
    elif resolved_basis_path is None:
        log_fn("  [galerkin-basis] FITTED (no basis artifact requested)")
    if k_storage == "full_bz" and basis.is_ibz:
        from isdf.galerkin import unfold_galerkin_basis
        basis = unfold_galerkin_basis(basis, mesh_xy)
    return basis


def _f_params_from_energies(enk_nb_nk: jax.Array, top_band_index: int,
                            a_band_index: int | None = None) -> tuple[float, float, float]:
    """Compute f-transform parameters from eigenvalues.

    Parameters
    ----------
    top_band_index : int
        Index of the highest band (sets epsilon0 = max eigenvalue of this band).
    a_band_index : int or None
        Index of the band whose bandwidth sets `a = 4 * bandwidth`.
        If None, defaults to top_band_index (original behavior).
        Set this to the highest band you want to keep accurately.
    """
    if a_band_index is None:
        a_band_index = top_band_index
    if isinstance(enk_nb_nk, np.ndarray):
        E_top_k = enk_nb_nk[int(top_band_index)]
        E_a_k = enk_nb_nk[int(a_band_index)]
        shift = float(np.max(E_top_k))
        gap = 4.0 * float(np.max(E_a_k) - np.min(E_a_k) + 1e-14)
        return gap, 3.0, shift
    # ONE jit for the two host floats this returns.  Eagerly these five
    # lines are six single-primitive XLA modules — ``dynamic_slice`` and
    # ``squeeze`` for each band index (one compile each, shapes match),
    # ``_reduce_max`` x2, ``_reduce_min``, ``subtract``, ``add`` — measured
    # at 6 of this driver's 137 (job 7884866).  The band indices are static,
    # so the whole thing folds into one module per (shape, index pair).
    #
    # Bit-identical: the ops and their order are unchanged, ``max``/``min``
    # are order-independent reductions, and ``(max - min) + 1e-14`` is a
    # subtract feeding an add with no multiply for a fusion to contract into
    # an FMA.  ``* 4.0`` stays on the host exactly where it was.
    stats = np.asarray(jax.device_get(
        _f_params_jit(enk_nb_nk, int(top_band_index), int(a_band_index))))
    shift = float(stats[0])
    gap = 4.0 * float(stats[1])
    n = 3.0
    return gap, n, shift


@partial(jax.jit, static_argnames=('top_band_index', 'a_band_index'))
def _f_params_jit(enk_nb_nk: jax.Array, top_band_index: int,
                  a_band_index: int) -> jax.Array:
    """``[max ε_top, max ε_a - min ε_a + 1e-14]`` — see the caller."""
    E_top_k = enk_nb_nk[top_band_index]
    E_a_k = enk_nb_nk[a_band_index]
    return jnp.stack([jnp.max(E_top_k),
                      jnp.max(E_a_k) - jnp.min(E_a_k) + 1e-14])


def _f_prep(a, n, shift, x):
    dtype = jnp.result_type(x, 0.0)
    return (jnp.asarray(a, dtype=dtype), jnp.asarray(n, dtype=dtype),
            jnp.asarray(shift, dtype=dtype), jnp.asarray(x, dtype=dtype))


@jax.jit
def _fun_jit(a, n, shift, x: jax.Array) -> jax.Array:
    a, n, shift, x = _f_prep(a, n, shift, x)
    erf_half = erf(n * 0.5)
    y = x - shift
    cond_left = y <= -a
    cond_mid = jnp.logical_and(y < 0, ~cond_left)
    f_left = y + 0.5 * a
    arg = n * (0.5 + y / a)
    term1 = a * (jnp.exp(-(n * 0.5) ** 2) - jnp.exp(-((n * (a + 2 * y)) / (2 * a)) ** 2)) / (2 * n * jnp.sqrt(jnp.pi) * erf_half)
    term2 = (a + 2 * y) * (erf_half - erf(arg)) / (4 * erf_half)
    f_mid = term1 + term2
    f = jnp.where(cond_left, f_left, 0.0)
    f = jnp.where(cond_mid, f_mid, f)
    f = jnp.where(y >= 0, 0.0, f)
    return jnp.where(f > 0, 0.0, f)


def fun(a: float, n: float, shift: float, x: jax.Array) -> jax.Array:
    """Transform function f(x) — matches Fortran fun(). Works in unshifted space."""
    return _fun_jit(a, n, shift, jnp.asarray(x))


@jax.jit
def _dfun_jit(a, n, shift, x: jax.Array) -> jax.Array:
    a, n, shift, x = _f_prep(a, n, shift, x)
    erf_half = erf(n * 0.5)
    y = x - shift
    cond_left = y <= -a
    cond_mid = jnp.logical_and(y < 0, ~cond_left)
    df = jnp.zeros_like(y)
    df = jnp.where(cond_left, 1.0, df)
    arg = n * (0.5 + y / a)
    df = jnp.where(cond_mid, 0.5 - erf(arg) / (2 * erf_half), df)
    return jnp.where(y >= 0, 0.0, df)


def dfun(a: float, n: float, shift: float, x: jax.Array) -> jax.Array:
    """Derivative of transform function — matches Fortran dfun()."""
    return _dfun_jit(a, n, shift, jnp.asarray(x))


def f_transform_eigs(enk_nb_nk: jax.Array,
                     a_band_index: int | None = None) -> tuple[jax.Array, float, float, float]:
    """Apply f-transform to eigenvalues. Returns (f_eps, a, n, shift)."""
    nb, _ = enk_nb_nk.shape
    a, n, shift = _f_params_from_energies(enk_nb_nk, top_band_index=nb - 1,
                                          a_band_index=a_band_index)
    f_eps = fun(a, n, shift, enk_nb_nk)
    return f_eps, a, n, shift


def outer_r_shell_mask(kgrid: tuple[int, int, int]) -> np.ndarray:
    """Mask the outer shell of the ``ifftn`` R classes of a coarse grid.

    Class ``c`` carries the label ``R_i`` in ``[-n_i/2, n_i/2)`` per axis;
    each periodic axis with more than one point contributes its largest
    ``|R_i|``.  Host-only metadata for :func:`image_locality`; the node-pair
    Fourier sums use per-pair Wigner-Seitz images, not these labels.
    """
    grid = np.asarray(tuple(int(v) for v in kgrid), dtype=np.int64)
    if grid.shape != (3,) or np.any(grid <= 0):
        raise ValueError(f"outer_r_shell_mask: invalid k grid {tuple(grid)}")
    axes = [np.where(np.arange(n) >= (n + 1) // 2, np.arange(n) - n,
                     np.arange(n)) for n in grid]
    r_grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    edge = grid // 2
    active = grid > 1
    return np.any((np.abs(r_grid) == edge[None, :]) & active[None, :], axis=1)


@jax.jit
def _fh_locality_metrics(fh_r: jax.Array,
                         outer_shell: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Two scale-free locality metrics without gathering a lattice image.

    ``fh_r`` is face-sharded on its matrix axes; each local tile reduces
    first and only the R-vector/scalars are communicated.
    """
    norm_sq_r = jnp.sum(jnp.real(fh_r * jnp.conj(fh_r)), axis=(1, 2))
    shell = jnp.asarray(outer_shell, dtype=bool)
    total_sq = jnp.sum(norm_sq_r)
    shell_sq = jnp.sum(jnp.where(shell, norm_sq_r, 0.0))
    shell_max_sq = jnp.max(jnp.where(shell, norm_sq_r, 0.0))
    r0_sq = norm_sq_r[0]
    shell_fraction = jnp.where(
        total_sq > 0.0, jnp.sqrt(shell_sq / total_sq), 0.0)
    shell_max_over_r0 = jnp.where(
        r0_sq > 0.0, jnp.sqrt(shell_max_sq / r0_sq), 0.0)
    return shell_fraction, shell_max_over_r0


def image_locality(operator_R: jax.Array,
                   kgrid: tuple[int, int, int]) -> tuple[float, float]:
    """``(outer-shell L2 fraction, outer-shell max / |R=0|)`` of a lattice image.

    ``operator_R`` is ``(nk, rank, rank)``, ``P(None, 'x', 'y')`` (``fH_R``,
    or a band operator's ``orbital._operator_R``) in ``ifftn`` class order;
    the outer shell is :func:`outer_r_shell_mask`.  Two scale-free numbers,
    reduced without gathering the image.  A locality diagnostic, not a
    fine-k accuracy statement.
    """
    fraction, max_over_r0 = jax.device_get(_fh_locality_metrics(
        operator_R, jnp.asarray(outer_r_shell_mask(kgrid))))
    return float(fraction), float(max_over_r0)


_NODE_TABLES: dict = {}


def clear_node_tables() -> int:
    """Delete and clear cached GPU/host WS buffers in ``_NODE_TABLES``.

    Reclaims cached int16 Wigner–Seitz pair-code tiles (0.63 GB on 50 Ry,
    6+ GB on 80 Ry — both GPU ``jax.Array`` and Tier-2 host spills) once
    H-transform interpolation finishes and before downstream stages such as
    BSE Davidson/Haydock allocate solver memory.
    Returns the number of table entries cleared.
    """
    n_cleared = len(_NODE_TABLES)
    seen: set[int] = set()
    for table in list(_NODE_TABLES.values()):
        if not isinstance(table, dict):
            continue
        for val in table.values():
            if id(val) in seen:
                continue
            if isinstance(val, jax.Array):
                seen.add(id(val))
                try:
                    if not val.is_deleted():
                        val.delete()
                except RuntimeError:
                    pass
            elif is_host_spill(val):
                seen.add(id(val))
                release_host_spill(val)
    _NODE_TABLES.clear()
    return n_cleared


def _ws_disk_cache_path(kgrid_t, nodes, targets, lattice_bohr, sys_dim: int,
                        rank: int, ns: int, t_carrier: int, mesh_xy: Mesh,
                        local_slice_keys) -> os.PathLike:
    """Process-local persistent cache path for ``node_pair_table``."""
    h = hashlib.sha256()
    h.update(f"v{_WS_DISK_CACHE_VERSION}:".encode("ascii"))
    h.update(repr((kgrid_t, int(sys_dim), int(rank), int(ns), int(t_carrier),
                   tuple(mesh_xy.axis_names),
                   tuple(int(mesh_xy.shape[a]) for a in mesh_xy.axis_names),
                   local_slice_keys)).encode("ascii"))
    h.update(np.ascontiguousarray(nodes, dtype=np.float64).tobytes())
    if targets is not None:
        h.update(b"|T|")
        h.update(np.ascontiguousarray(targets, dtype=np.float64).tobytes())
    h.update(b"|L|")
    h.update(np.ascontiguousarray(lattice_bohr, dtype=np.float64).tobytes())
    return user_cache_dir("ws_code_tables") / f"ws_{h.hexdigest()[:24]}.npz"


def _load_ws_disk_cache(cache_path, kgrid_t, expected_tile_shapes):
    """Load & validate cached WS patterns, images, and local int16 code tiles."""
    if not os.path.isfile(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            if int(z["version"]) != _WS_DISK_CACHE_VERSION:
                return None
            if tuple(int(v) for v in z["kgrid"].reshape(-1)) != kgrid_t:
                return None
            patterns = np.asarray(z["patterns"], dtype=np.int64)
            img = np.asarray(z["img"])
            valid = np.asarray(z["valid"])
            if patterns.ndim != 1 or patterns.size == 0:
                return None
            if img.ndim != 3 or valid.ndim != 2 or img.shape[:2] != valid.shape:
                return None
            if int(img.shape[0]) != int(np.prod(kgrid_t)):
                return None
            tiles = []
            for i, exp_shape in enumerate(expected_tile_shapes):
                t = np.asarray(z[f"tile_{i}"])
                if t.dtype != np.int16 or tuple(t.shape) != tuple(exp_shape):
                    return None
                if t.size and (int(t.min()) < 0 or int(t.max()) >= patterns.size):
                    return None
                tiles.append(t)
            return patterns, img, valid, tiles
    except Exception:
        return None


def _save_ws_disk_cache(cache_path, kgrid_t, patterns, img, valid, tiles) -> None:
    """Atomically stream WS tie-code tiles directly to disk (zero BytesIO copy)."""
    path_str = os.fspath(cache_path)
    parent = os.path.dirname(path_str)
    tmp_path = f"{path_str}.tmp.{os.getpid()}.{time.monotonic_ns()}"
    try:
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "version": np.int64(_WS_DISK_CACHE_VERSION),
            "kgrid": np.asarray(kgrid_t, dtype=np.int64),
            "patterns": np.asarray(patterns, dtype=np.int64),
            "img": np.asarray(img),
            "valid": np.asarray(valid),
        }
        for i, t in enumerate(tiles):
            payload[f"tile_{i}"] = np.asarray(t, dtype=np.int16)
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path_str)
    except OSError:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def _put_ws_code_host_spill(shape: tuple[int, ...], sharding: NamedSharding,
                            payload: dict, index_key_fn):
    """Stage ``(n_c, r0, r1)`` int16 WS tiles into a 1-R ``QHostSpill`` (<= 1-R HBM)."""
    n_c = int(shape[0])
    spill = allocate_q_host_spill(shape, np.int16, sharding, preallocate=True)
    slab_shape = (1,) + tuple(shape[1:])
    for r in range(n_c):
        sub = {k: np.ascontiguousarray(v[r:r + 1]) for k, v in payload.items()}
        slab = jax.make_array_from_callback(
            slab_shape, sharding, lambda ix, p=sub: p[index_key_fn(ix[1:])])
        write_q_host_slice(spill, r, slab, delete=True)
    return spill


def node_pair_table(B_at_mu, kgrid, mesh_xy: Mesh, *,
                    spill_to_host: bool | None = None) -> dict:
    """Per-pair Wigner–Seitz code tables of the node-pair R tensors.

    Built once per (k grid, node and target geometry) from
    ``common.ws_images`` on the scalar nodes of ``B_at_mu``
    (:class:`isdf.galerkin.NodalInterp`), one candidate-image table over the
    nodes and targets, but tie codes only for addressable node x node and
    target x node tiles, indexed per spin block of the
    ``(s, nu)`` axes; exact-null pad rows take pattern 0 (their tensor rows
    are zero).  ``code`` ``(n_c, rank, rank)`` (node x node: fH_R, operator
    images) and ``target_code`` ``(n_c, t_carrier, rank)`` (target x node:
    the back-map L_R; ``code`` itself when the targets are the nodes) are
    placed on the face layout ``P(None, 'x', 'y')`` (Tier 1 GPU-resident when
    ``tiles / P <= 25% room``, or Tier 2 1-R host-staged ``QHostSpill`` when
    room is tight or ``spill_to_host=True``), each rank building only its own
    tile in bounded host chunks and streaming the validated local tiles
    directly to ``lxkit.user_cache_dir('ws_code_tables')``.  The only
    replicated code data is the small tie-pattern LUT; no all-site pair
    matrix is retained.  Admitted by ``lxkit.memory`` (one route: the face).
    """
    from lxkit import memory
    from common.gpu_utils import shared_device_room
    from common.collectives import all_gather_processes
    nodes = np.asarray(B_at_mu.node_frac, dtype=np.float64)
    targets = (None if B_at_mu.targets_are_nodes else
               np.asarray(B_at_mu.target_frac, dtype=np.float64))
    rank, ns = int(B_at_mu.shape[0]), int(B_at_mu.shape[1])
    t_carrier = rank if targets is None else int(B_at_mu.target.shape[2])
    kgrid_t = tuple(int(v) for v in kgrid)
    n = nodes.shape[0]
    n_c = int(np.prod(kgrid_t))
    ranks = int(mesh_xy.size)
    stage = f"htransform WS code tables ({n_c} x {t_carrier} x {rank})"
    tiles = 2.0 * n_c * rank * (rank + (0 if targets is None else t_carrier))
    room = shared_device_room(stage)
    room_val = int(room) if isinstance(room, (int, np.integer)) else 0
    if spill_to_host is None:
        host_staged = (
            room_val > 0 and n_c > 1
            and (tiles / max(ranks, 1)) > 0.25 * float(room_val)
        )
    else:
        host_staged = bool(spill_to_host)
    key = (_mesh_key(mesh_xy), kgrid_t, nodes.tobytes(),
           None if targets is None else targets.tobytes(),
           np.asarray(B_at_mu.lattice_bohr).tobytes(), int(B_at_mu.sys_dim),
           rank, ns, t_carrier, bool(host_staged))
    table = _NODE_TABLES.get(key)
    if table is not None:
        return table
    admit_tiles = (tiles / max(n_c, 1)) if host_staged else tiles
    admit_label = (
        "1-R int16 code slab (host-staged QHostSpill)"
        if host_staged else "int16 code tiles (exact extents)"
    )
    memory.admit(stage, (("face", memory.Price(
        operands=memory.Term(0.0, admit_tiles, admit_label),
        ranks=ranks, label=stage)),), room_val)
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))

    def carried(extent, count, offset):
        rows = np.arange(extent)          # (s, site) row -> site index
        return np.where(rows < ns * count, offset + rows % count, -1)

    node = carried(rank, n, 0)
    layouts = [((n_c, rank, rank), node)]
    if targets is not None:
        target = carried(t_carrier, targets.shape[0], n)
        layouts.append(((n_c, t_carrier, rank), target))
    index_key = lambda ix: tuple((s.start, s.stop, s.step) for s in ix)
    indices = []
    local_slice_keys = []
    expected_tile_shapes = []
    for shape, _row in layouts:
        local = list(face.addressable_devices_indices_map(shape).values())
        indices.append(local)
        local_slice_keys.append(tuple(index_key(ix) for ix in local))
        for ix in local:
            expected_tile_shapes.append((
                len(range(*ix[0].indices(shape[0]))),
                len(range(*ix[1].indices(shape[1]))),
                len(range(*ix[2].indices(shape[2]))),
            ))
    cache_path = _ws_disk_cache_path(
        kgrid_t, nodes, targets, B_at_mu.lattice_bohr, int(B_at_mu.sys_dim),
        rank, ns, t_carrier, mesh_xy, tuple(local_slice_keys))
    cached = _load_ws_disk_cache(cache_path, kgrid_t, expected_tile_shapes)
    all_hit = bool(np.all(all_gather_processes(
        np.array([1 if cached is not None else 0], dtype=np.int64)) == 1))
    put_fn = _put_ws_code_host_spill if host_staged else _put_ws_code_chunked
    if all_hit and cached is not None:
        patterns, img_arr, valid_arr, flat_tiles = cached
        kgrid_arr = np.asarray(kgrid_t, dtype=np.int64)
        placed, start = [], 0
        for (shape, _row), local in zip(layouts, indices):
            payload = {index_key(ix[1:]): arr for ix, arr in
                       zip(local, flat_tiles[start:start + len(local)])}
            placed.append(put_fn(shape, face, payload, index_key))
            start += len(local)
        del flat_tiles
    else:
        images = pair_ws_images(
            kgrid_t, B_at_mu.lattice_bohr,
            nodes if targets is None else np.concatenate([nodes, targets]),
            int(B_at_mu.sys_dim))
        blocks = []
        for (_shape, row), local in zip(layouts, indices):
            blocks.extend((row[ix[1]], node[ix[2]]) for ix in local)
        local_codes, local_patterns = pair_ws_local_codes(images, blocks)
        # Only the small mask dictionary is replicated. Every process must use
        # the same LUT, including processes whose own face lacks a tie pattern.
        size = max(int(v) for v in all_gather_processes(
            np.array([local_patterns.size], np.int64)).reshape(-1))
        masks = np.pad(local_patterns, (0, size - local_patterns.size))
        patterns = np.unique(all_gather_processes(masks).reshape(-1))
        patterns = patterns[patterns != 0]
        if patterns.size >= np.iinfo(np.int16).max:
            raise ValueError("node_pair_table: tie patterns exceed the int16 code")
        remap = np.searchsorted(patterns, local_patterns).astype(np.int16)
        # Convert local_codes in-place so host RAM stays ~1x instead of 2x
        # (local_codes + flat_tiles) before direct streaming disk save.
        flat_tiles: list = []
        layout_payloads: list[tuple[tuple[int, ...], dict]] = []
        start = 0
        for (shape, row), local in zip(layouts, indices):
            payload = {}
            for offset_i, ix in enumerate(local):
                raw_c = local_codes[start + offset_i]
                local_codes[start + offset_i] = None
                arr = np.where(
                    (row[ix[1]][:, None] >= 0)[None]
                    & (node[ix[2]][None, :] >= 0)[None], remap[raw_c], 0).astype(
                        np.int16, copy=False)
                del raw_c
                payload[index_key(ix[1:])] = arr
                flat_tiles.append(arr)
            layout_payloads.append((shape, payload))
            start += len(local)
        del local_codes
        img_arr, valid_arr, kgrid_arr = (
            images["img"], images["valid"], images["kgrid"])
        _save_ws_disk_cache(
            cache_path, kgrid_t, patterns, img_arr, valid_arr, flat_tiles)
        del flat_tiles
        placed = [
            put_fn(shape, face, payload, index_key)
            for shape, payload in layout_payloads
        ]
        del layout_payloads
    code = placed[0]
    target_code = placed[-1]
    bits = np.left_shift(np.int64(1), np.arange(img_arr.shape[1], dtype=np.int64))
    member = (patterns[:, None] & bits[None, :]) != 0
    scalar = dict(weights=member / member.sum(axis=1, keepdims=True),
                  img=img_arr, valid=valid_arr, kgrid=kgrid_arr)
    # The staged face→q exchange factories issue collectives, so they are built
    # here, synchronously on every rank and outside every jit.
    table = dict(scalar, code=code, target_code=target_code,
                 host_staged=bool(host_staged),
                 exchange=face_to_batch_reshard(mesh_xy),
                 exchange_comp=face_to_batch_reshard(mesh_xy, lead=1),
                 _cache_key=key)
    _NODE_TABLES[key] = table
    return table


#: The two routes of a node-pair ``(rank, rank)`` stage, fastest first
#: (memory model, route completeness): ``q-batched`` gives each rank WHOLE
#: matrices for its own q rows after one face→q exchange; ``face`` takes one
#: q at a time with every matrix tiled over the mesh, the mesh route beside it.
NODE_ROUTES = ("q-batched", "face")

_COMPILED_CACHE: dict = {}


def _operand_signature(operands) -> tuple:
    """Hashable static signature ``(shape, dtype, sharding)`` for AOT cache reuse."""
    def _sig(x):
        if x is None:
            return None
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            sh = getattr(x, "sharding", None)
            sh_key = (_mesh_key(sh.mesh), tuple(sh.spec)) if isinstance(sh, NamedSharding) else sh
            return (tuple(int(s) for s in x.shape), str(x.dtype), sh_key)
        return (type(x).__name__, x)
    return tuple(_sig(x) for x in operands)


def compile_and_price(cache_key, build_fn, operands):
    """Compile ``build_fn().lower(*operands).compile()`` and price bytes once per signature.

    Shared single source of truth across ``admit_node_route``, ``build_fH_R``,
    and ``bse_setup.compute_wfns_fi``: caches ``(executable, max_rank_bytes)``
    when ``cache_key is not None`` so repeated calls skip re-lowering,
    re-compiling, and the ``agreed_chunk`` collective.
    """
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    ckey = (cache_key, _operand_signature(operands)) if cache_key is not None else None
    if ckey is not None and ckey in _COMPILED_CACHE:
        return _COMPILED_CACHE[ckey]
    ex = build_fn().lower(*operands).compile()
    got = float(-agreed_chunk(-compiled_new_bytes(ex)))
    if ckey is not None:
        _COMPILED_CACHE[ckey] = (ex, got)
    return ex, got


def should_force_face_route(analytic_qbat_new: float, room_bytes: float, *,
                            threshold: float = 0.90) -> bool:
    """Single-source-of-truth route gate shared by htransform, bse_setup, and orbital."""
    from lxkit import memory
    if memory.force_distributed_la() and jax.device_count() > 1:
        return True
    room_f = float(room_bytes) if isinstance(
        room_bytes, (int, float, np.integer, np.floating)) else 0.0
    return room_f > 0.0 and float(analytic_qbat_new) > float(threshold) * room_f


def _herm_q_local(mat):
    """True in-place-friendly 4x4 block Hermitization of ``(q_local, R, R)`` (0.062x scratch).

    For ``R >= 256``, slices and updates 3D ``(1, b, b)`` blocks directly on
    ``mat`` with ``optimization_barrier`` before each write-back (preventing
    in-place transpose aliasing while keeping temp scratch at ``1/16 * R^2``
    = ``0.062x`` instead of ``1-2x`` full-matrix copies).  Bit-exact (0.0 err)
    to ``0.5 * (mat + mat^H)``.
    """
    if mat.ndim < 3 or int(mat.shape[-1]) != int(mat.shape[-2]):
        return 0.5 * (mat + jnp.swapaxes(mat, -1, -2).conj())
    r0 = int(mat.shape[-1])
    if r0 < 256 or mat.ndim != 3:
        return 0.5 * (mat + jnp.swapaxes(mat, -1, -2).conj())
    q_loc = int(mat.shape[0])
    b = r0 // 4
    edges = (0, b, 2 * b, 3 * b, r0)

    def _q_body(qi, buf):
        qi32 = jnp.asarray(qi, dtype=jnp.int32)
        for bi in range(4):
            i0, i1 = edges[bi], edges[bi + 1]
            h = i1 - i0
            i0_32 = jnp.int32(i0)
            d = lax.dynamic_slice(buf, (qi32, i0_32, i0_32), (1, h, h))[0]
            d = lax.optimization_barrier(0.5 * (d + jnp.conj(d.T)))
            buf = lax.dynamic_update_slice(buf, d[None], (qi32, i0_32, i0_32))
            for bj in range(bi + 1, 4):
                j0, j1 = edges[bj], edges[bj + 1]
                w = j1 - j0
                j0_32 = jnp.int32(j0)
                a_blk = lax.dynamic_slice(buf, (qi32, i0_32, j0_32), (1, h, w))[0]
                b_blk = lax.dynamic_slice(buf, (qi32, j0_32, i0_32), (1, w, h))[0]
                h_ij = lax.optimization_barrier(0.5 * (a_blk + jnp.conj(b_blk.T)))
                buf = lax.dynamic_update_slice(buf, h_ij[None], (qi32, i0_32, j0_32))
                buf = lax.dynamic_update_slice(buf, jnp.conj(h_ij.T)[None], (qi32, j0_32, i0_32))
        return buf

    if q_loc == 1:
        return _q_body(jnp.int32(0), mat)
    return lax.fori_loop(0, q_loc, _q_body, mat)


def hermitize_face(x, mesh_xy: Mesh):
    """``0.5 * (x + x^H)`` on a ``P(..., 'x', 'y')`` face without all-gather.

    Uses point-to-point :func:`common.collectives.transpose_xy` whenever the
    last two axes are tiled across a square ``('x', 'y')`` mesh, so per-rank
    collective bytes fall as ``1/P`` instead of GSPMD all-gathering a replica.
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if (px == py and int(mesh_xy.size) > 1
            and x.shape[-2] % px == 0 and x.shape[-1] % py == 0):
        return 0.5 * (x + transpose_xy(x, mesh_xy).conj())
    return 0.5 * (x + jnp.swapaxes(x, -1, -2).conj())


def node_fourier(batch_k, operator_R, code, table, mesh_xy: Mesh, *,
                 route: str = "q-batched", hermitian: bool = True):
    """The one node-pair R→k' sum (traceable), optionally Hermitized.

    ``operator_R`` ``(nk, m, rank)`` on ``P(None,'x','y')`` or component-batched
    ``(nk, n_comp, m, rank)`` on ``P(None, None, 'x', 'y')`` (class-major
    ``ifftn`` R order) and ``code`` (``table['code']`` or ``table['target_code']``,
    passed as a traced argument so it is never a compile-time constant); the
    per-pair weights act elementwise through ``pair_ws_code_fourier``, which is
    local on the matrix face.  ``route`` (:data:`NODE_ROUTES`): ``q-batched``,
    one staged face→q exchange follows (whole matrices of the rank's q rows),
    after which Hermitization is local; ``face``, the batch stays on
    ``P(..., 'x', 'y')`` and Hermitization uses point-to-point
    :func:`common.collectives.transpose_xy` (zero all-gather).
    """
    batched_comp = (operator_R.ndim == 4)
    face_spec = P(None, None, 'x', 'y') if batched_comp else P(None, 'x', 'y')
    q_spec = P(('x', 'y'), None, None, None) if batched_comp else P(('x', 'y'), None, None)
    pin = lambda x: jax.lax.with_sharding_constraint(
        x, _fit(mesh_xy, face_spec, x.shape, "node_fourier.X_q(face)"))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if int(operator_R.shape[-2]) % px == 0 and int(operator_R.shape[-1]) % py == 0:
        mat = shard_map(
            lambda op_l, c_l, k_l: pair_ws_code_fourier(op_l, table, k_l, code=c_l),
            mesh=mesh_xy, in_specs=(face_spec, P(None, 'x', 'y'), P()),
            out_specs=face_spec, check_vma=False,
        )(operator_R, code, batch_k)
    else:
        mat = pin(pair_ws_code_fourier(operator_R, table, batch_k, code=code,
                                       pin=pin))
    if route == "face":
        return pin(hermitize_face(mat, mesh_xy)) if hermitian else mat
    if route != "q-batched":
        raise ValueError(f"node_fourier: route {route!r} not in {NODE_ROUTES}")
    if (not batched_comp
            and face_to_batch_reshard_supported(mesh_xy, mat.shape, axes=("x", "y"))):
        mat = table["exchange"](mat)
    elif (batched_comp
            and table.get("exchange_comp") is not None
            and face_to_batch_reshard_supported(
                mesh_xy, (mat.shape[0], mat.shape[2], mat.shape[3]), axes=("x", "y"))):
        mat = jnp.moveaxis(table["exchange_comp"](jnp.moveaxis(mat, 1, 0)), 0, 1)
    else:
        mat = jax.lax.with_sharding_constraint(
            mat, _fit(mesh_xy, q_spec, mat.shape, "node_fourier.X_q(qbatch)"))
    if not hermitian:
        return mat
    return _herm_q_local(mat)


def _pair_ws_lut_kernel(mesh_xy: Mesh, table: dict):
    """Cached JIT computing replicated ``(n_c, b_q, n_pat)`` WS phase LUT."""
    def _build():
        rep = NamedSharding(mesh_xy, P())
        scalar_tab = {
            "img": table["img"],
            "valid": table["valid"],
            "weights": table["weights"],
        }

        @partial(jax.jit, out_shardings=rep)
        def _lut(k_batch):
            return pair_ws_lut(scalar_tab, k_batch)

        return _lut

    return _cached(("ws_lut_1r", _mesh_key(mesh_xy), table["_cache_key"]), _build)


def _zeros_face_kernel(mesh_xy: Mesh, shape: tuple[int, ...], dtype, spec: P):
    """Cached zero-allocator on ``face`` sharding (zero H2D)."""
    sh_t = tuple(int(s) for s in shape)
    dt = jnp.dtype(dtype)

    def _build():
        sh = _fit(mesh_xy, spec, sh_t, "node_fourier_1r.acc")

        @partial(jax.jit, out_shardings=sh)
        def _zeros():
            return jnp.zeros(sh_t, dtype=dt)

        return _zeros

    return _cached(("zeros_face_1r", _mesh_key(mesh_xy), sh_t, str(dt), tuple(spec)), _build)


def _slice_axis0_1r_kernel(mesh_xy: Mesh, spec: P):
    """Cached 1-row axis-0 dynamic slice preserving sharding (1 compile for all R)."""
    def _build():
        sh = NamedSharding(mesh_xy, spec)
        rep = NamedSharding(mesh_xy, P())

        @partial(jax.jit, in_shardings=(sh, rep), out_shardings=sh)
        def _sl(arr, r_idx):
            return lax.dynamic_slice_in_dim(arr, r_idx, 1, axis=0)

        return _sl

    return _cached(("slice_ax0_1r", _mesh_key(mesh_xy), tuple(spec)), _build)


def _slice_lut_r_kernel(mesh_xy: Mesh):
    """Cached 1-R slice of replicated ``(n_c, b_q, n_pat)`` LUT."""
    def _build():
        rep = NamedSharding(mesh_xy, P())

        @partial(jax.jit, in_shardings=(rep, rep), out_shardings=rep)
        def _sl(lut_all, r_idx):
            return lax.dynamic_slice_in_dim(lut_all, r_idx, 1, axis=0)[0]

        return _sl

    return _cached(("slice_lut_1r", _mesh_key(mesh_xy)), _build)


def _accum_1r_kernel(mesh_xy: Mesh, batched_comp: bool, sharded_face: bool):
    """Cached donated 1-R accumulator into ``(b_q, [n_comp,] m, rank)`` on ``face``."""
    def _build():
        face_spec = P(None, None, "x", "y") if batched_comp else P(None, "x", "y")
        code_spec = P(None, "x", "y")
        if sharded_face:
            face_sh = NamedSharding(mesh_xy, face_spec)
            _sharded = shard_map(
                lambda a_l, op_l, c_l, lut_l: pair_ws_code_fourier_1r_step(
                    a_l, op_l[0], c_l[0], lut_l),
                mesh=mesh_xy,
                in_specs=(face_spec, face_spec, code_spec, P()),
                out_specs=face_spec, check_vma=False,
            )

            @partial(jax.jit, donate_argnums=(0,), out_shardings=face_sh)
            def _accum_sharded(acc, op_r, code_r, lut_r):
                return _sharded(acc, op_r, code_r, lut_r)

            return _accum_sharded

        @partial(jax.jit, donate_argnums=(0,))
        def _accum_fallback(acc, op_r, code_r, lut_r):
            return pair_ws_code_fourier_1r_step(acc, op_r[0], code_r[0], lut_r)

        return _accum_fallback

    return _cached(("accum_1r", _mesh_key(mesh_xy), bool(batched_comp),
                    bool(sharded_face)), _build)


def _finalize_1r_kernel(mesh_xy: Mesh, route: str, hermitian: bool,
                        batched_comp: bool, table: dict, acc_shape: tuple[int, ...]):
    """Cached post-1R-stream finalizer (face Hermitize or staged face->q exchange)."""
    sh_t = tuple(int(s) for s in acc_shape)

    def _build():
        face_spec = P(None, None, "x", "y") if batched_comp else P(None, "x", "y")
        q_spec = P(("x", "y"), None, None, None) if batched_comp else P(("x", "y"), None, None)
        if route == "face":
            face_sh = _fit(mesh_xy, face_spec, sh_t, "node_fourier_1r.face")

            @partial(jax.jit, donate_argnums=(0,), out_shardings=face_sh)
            def _fin_face(mat):
                return hermitize_face(mat, mesh_xy) if hermitian else mat

            return _fin_face

        q_sh = _fit(mesh_xy, q_spec, sh_t, "node_fourier_1r.qbatch")

        @partial(jax.jit, out_shardings=q_sh)
        def _fin_q(mat):
            if (not batched_comp
                    and face_to_batch_reshard_supported(mesh_xy, mat.shape, axes=("x", "y"))):
                mat = table["exchange"](mat)
            elif (batched_comp
                    and table.get("exchange_comp") is not None
                    and face_to_batch_reshard_supported(
                        mesh_xy, (mat.shape[0], mat.shape[2], mat.shape[3]),
                        axes=("x", "y"))):
                mat = jnp.moveaxis(
                    table["exchange_comp"](jnp.moveaxis(mat, 1, 0)), 0, 1)
            else:
                mat = jax.lax.with_sharding_constraint(mat, q_sh)
            return _herm_q_local(mat) if hermitian else mat

        return _fin_q

    return _cached(("finalize_1r", _mesh_key(mesh_xy), route, bool(hermitian),
                    bool(batched_comp), table["_cache_key"], sh_t), _build)


def node_fourier_1r_stream(batch_k, operator_R, code, table: dict,
                           mesh_xy: Mesh, *, route: str = "face",
                           hermitian: bool = True) -> jax.Array:
    """Class-II 1-``R`` streamed multi-``q`` Fourier sum (``<= 2 * M_R / N_k`` slab HBM).

    Streams ``(operator_R[r], code[r])`` ONE lattice ``R``-slab at a time from
    host ``QHostSpill`` (or GPU ``jax.Array``) into a batch of ``b_q`` fine
    matrices simultaneously, using depth-1 double-buffered H2D/compute overlap
    and donated in-place accumulation.  Bit-exact to :func:`node_fourier`.
    """
    if route not in NODE_ROUTES:
        raise ValueError(f"node_fourier_1r_stream: route {route!r} not in {NODE_ROUTES}")
    rep = NamedSharding(mesh_xy, P())
    if isinstance(batch_k, jax.Array) and getattr(batch_k, "sharding", None) == rep:
        k_dev = batch_k
    else:
        k_dev = device_put_process_local(
            np.atleast_2d(np.asarray(batch_k, dtype=np.float64)), rep)
    op_shape = tuple(int(s) for s in operator_R.shape)
    n_c = int(op_shape[0])
    batched_comp = (len(op_shape) == 4)
    b_q = int(k_dev.shape[0])
    m_dim, r_dim = int(op_shape[-2]), int(op_shape[-1])
    out_dtype = jnp.result_type(jnp.dtype(operator_R.dtype), jnp.complex128)
    face_spec = P(None, None, "x", "y") if batched_comp else P(None, "x", "y")
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    sharded_face = (m_dim % px == 0 and r_dim % py == 0)
    acc_shape = ((b_q, int(op_shape[1]), m_dim, r_dim)
                 if batched_comp else (b_q, m_dim, r_dim))

    lut_all = _pair_ws_lut_kernel(mesh_xy, table)(k_dev)
    acc = _zeros_face_kernel(mesh_xy, acc_shape, out_dtype, face_spec)()
    accum_fn = _accum_1r_kernel(mesh_xy, batched_comp, sharded_face)
    slice_lut = _slice_lut_r_kernel(mesh_xy)
    op_is_host = is_host_spill(operator_R)
    code_is_host = is_host_spill(code)
    slice_op = None if op_is_host else _slice_axis0_1r_kernel(mesh_xy, face_spec)
    slice_code = None if code_is_host else _slice_axis0_1r_kernel(mesh_xy, P(None, "x", "y"))

    prev_slabs = None
    cur_op = None
    cur_code = None
    try:
        for r in range(n_c):
            r_dev = device_put_process_local(np.int32(r), rep)
            cur_op = (slice_host_spill(operator_R, r, r + 1)
                      if op_is_host else slice_op(operator_R, r_dev))
            cur_code = (slice_host_spill(code, r, r + 1)
                        if code_is_host else slice_code(code, r_dev))
            lut_r = slice_lut(lut_all, r_dev)
            if prev_slabs is not None:
                jax.block_until_ready(acc)
                for s_arr in prev_slabs:
                    if isinstance(s_arr, jax.Array) and not s_arr.is_deleted():
                        s_arr.delete()
                prev_slabs = None
            acc = accum_fn(acc, cur_op, cur_code, lut_r)
            prev_slabs = (cur_op, cur_code)
            cur_op = None
            cur_code = None
        if prev_slabs is not None:
            jax.block_until_ready(acc)
            for s_arr in prev_slabs:
                if isinstance(s_arr, jax.Array) and not s_arr.is_deleted():
                    s_arr.delete()
            prev_slabs = None
    finally:
        for s_arr in ((cur_op, cur_code) + (prev_slabs or ())):
            if isinstance(s_arr, jax.Array) and not s_arr.is_deleted():
                s_arr.delete()
        if isinstance(lut_all, jax.Array) and not lut_all.is_deleted():
            lut_all.delete()

    if route == "face" and not hermitian:
        return acc
    fin_fn = _finalize_1r_kernel(
        mesh_xy, route, hermitian, batched_comp, table, acc_shape)
    out = fin_fn(acc)
    if route == "q-batched":
        jax.block_until_ready(out)
        if isinstance(acc, jax.Array) and not acc.is_deleted():
            acc.delete()
    return out


_FOLD_BOX_KERNELS: dict = {}


def _get_fold_box_jit(mesh_xy: Mesh, grid_plan: dict, *, batched_comp: bool = False):
    """Cached ``jax.jit`` wrapper around the local ``shard_map`` WS-box fold.

    Running ``node_fold_box`` eagerly triggers ~12 ``<unnamed function>``
    compiles (``zeros``, ``fori_loop``, ``reshape``, ``unmap``) with unaliased
    copies of the full WS box (up to 3x ``box_fH`` live simultaneously, causing
    a 79 GB peak on rank-20k 2D grids).  A single cached jitted executable
    folds strictly in one output allocation plus bounded tile scratch.
    """
    key = (_mesh_key(mesh_xy), grid_plan["cache_key"], bool(batched_comp))
    fn = _FOLD_BOX_KERNELS.get(key)
    if fn is None:
        in_spec = P(None, None, "x", "y") if batched_comp else P(None, "x", "y")
        out_spec = (P(None, None, None, None, "x", "y") if batched_comp
                    else P(None, None, None, "x", "y"))
        out_sh = NamedSharding(mesh_xy, out_spec)

        def _local_fold(x_loc, c_loc):
            return pair_ws_fold_box(x_loc, grid_plan, code=c_loc)

        sharded_fold = shard_map(
            _local_fold, mesh=mesh_xy, in_specs=(in_spec, P(None, "x", "y")),
            out_specs=out_spec, check_vma=False,
        )

        @partial(jax.jit, out_shardings=out_sh)
        def _fold(op_r, code_in):
            return sharded_fold(op_r, code_in)

        fn = _FOLD_BOX_KERNELS[key] = _fold
    return fn


def node_fold_box(operator_R, code, grid_plan: dict, mesh_xy: Mesh):
    """Fold face-sharded ``operator_R`` into a compact WS box with zero collectives.

    Accepts ``(n_c, m, n)`` on ``P(None, 'x', 'y')`` or component-batched
    ``(n_c, n_comp, m, n)`` on ``P(None, None, 'x', 'y')``.  Runs
    :func:`common.ws_images.pair_ws_fold_box` strictly locally inside a cached
    ``jax.jit`` + ``shard_map`` so flat-pair slabbing never touches sharded
    axes and folding stays in one output allocation.
    """
    batched_comp = (operator_R.ndim == 4)
    return _get_fold_box_jit(
        mesh_xy, grid_plan, batched_comp=batched_comp)(operator_R, code)


def node_fourier_grid(box, grid_plan: dict, table: dict, mesh_xy: Mesh, *,
                      route: str = "q-batched", hermitian: bool = True,
                      q_start=None, q_count: int | None = None,
                      aligned_start: bool = False, iz_slice=None,
                      iz_pad_to: int | None = None):
    """Exact WS-box-pruned 3D/2D FFT on a uniform fine grid, zero FFT collectives.

    Evaluates ``box`` (from :func:`node_fold_box`, sharded on ``'x', 'y'``)
    locally inside ``shard_map`` via :func:`common.ws_images.pair_ws_box_fft_grid`,
    then performs the same face→q exchange and Hermitization as :func:`node_fourier`.
    """
    batched_comp = (box.ndim == 6)
    box_spec = (P(None, None, None, None, 'x', 'y') if batched_comp
                else P(None, None, None, 'x', 'y'))
    face_spec = P(None, None, 'x', 'y') if batched_comp else P(None, 'x', 'y')
    q_spec = P(('x', 'y'), None, None, None) if batched_comp else P(('x', 'y'), None, None)

    if iz_slice is not None:
        def _local_iz(b_loc, iz_loc):
            return pair_ws_box_fft_grid(
                b_loc, grid_plan, iz_slice=iz_loc, iz_pad_to=iz_pad_to)
        mat = shard_map(
            _local_iz, mesh=mesh_xy, in_specs=(box_spec, P()),
            out_specs=face_spec, check_vma=False)(box, iz_slice)
    elif q_start is not None:
        def _local_slice(b_loc, q0_loc):
            return pair_ws_box_fft_grid(
                b_loc, grid_plan, q_start=q0_loc, q_count=q_count,
                aligned_start=aligned_start)
        mat = shard_map(
            _local_slice, mesh=mesh_xy, in_specs=(box_spec, P()),
            out_specs=face_spec, check_vma=False)(box, q_start)
    else:
        def _local_full(b_loc):
            return pair_ws_box_fft_grid(
                b_loc, grid_plan, q_count=q_count, aligned_start=aligned_start)
        mat = shard_map(
            _local_full, mesh=mesh_xy, in_specs=box_spec,
            out_specs=face_spec, check_vma=False)(box)

    pin = lambda x: jax.lax.with_sharding_constraint(
        x, _fit(mesh_xy, face_spec, x.shape, "node_fourier_grid.X_q(face)"))
    mat = pin(mat)
    if route == "face":
        return pin(hermitize_face(mat, mesh_xy)) if hermitian else mat
    if route != "q-batched":
        raise ValueError(f"node_fourier_grid: route {route!r} not in {NODE_ROUTES}")
    if (not batched_comp
            and face_to_batch_reshard_supported(mesh_xy, mat.shape, axes=("x", "y"))):
        mat = table["exchange"](mat)
    elif (batched_comp
            and table.get("exchange_comp") is not None
            and face_to_batch_reshard_supported(
                mesh_xy, (mat.shape[0], mat.shape[2], mat.shape[3]), axes=("x", "y"))):
        mat = jnp.moveaxis(table["exchange_comp"](jnp.moveaxis(mat, 1, 0)), 0, 1)
    else:
        mat = jax.lax.with_sharding_constraint(
            mat, _fit(mesh_xy, q_spec, mat.shape, "node_fourier_grid.X_q(qbatch)"))
    if not hermitian:
        return mat
    return _herm_q_local(mat)


def node_route_map(route: str, fn, *xs):
    """``fn`` over a q batch (the leading axis of every ``xs``), traceable.

    ``q-batched``: the whole batch at once.  ``face``: one q at a time
    (``lax.map``), so one face tile per matrix is live; per-batch scalars
    (top-block steps, residual) come back per q.
    """
    if route == "q-batched":
        return fn(*xs)
    first = lambda v: v[0] if getattr(v, "ndim", 0) else v
    return lax.map(lambda x: jax.tree.map(first, fn(*(v[None] for v in x))),
                   tuple(xs))


def admit_node_route(stage: str, program, operands, *, rank: int,
                     mesh_xy: Mesh, routes=NODE_ROUTES, cache_key=None,
                     analytic_bytes: float | None = None):
    """THE route of one node-pair stage, admitted by ``lxkit.memory``.

    When ``analytic_bytes`` is supplied and the fastest ``q-batched`` route
    fits ``room`` with >4x headroom, ``memory.admit`` accepts the analytic
    upper bound directly (with ``face`` still registered as the lazy mesh
    backup for ``require_backup``), avoiding a redundant ``.lower().compile()``
    + ``agreed_chunk`` collective before first execution.
    """
    from lxkit import memory
    from common.gpu_utils import shared_device_room
    ranks = int(mesh_xy.size)
    built = {}

    def _get(route):
        if route not in built:
            rkey = (cache_key, route) if cache_key is not None else None
            built[route] = compile_and_price(rkey, lambda r=route: program(r), operands)
        return built[route]

    def priced(route):
        def price():
            _ex, got = _get(route)
            src = f"{stage}, {route} kernel (compiled, never run)"
            if route == "face":
                return memory.Price(xla=memory.Term(0.0, got * ranks, src),
                                    ranks=ranks, label=src)
            return memory.Price(xla=memory.Term(got, 0.0, src), ranks=ranks,
                                label=src, whole=int(rank))
        return price

    room = shared_device_room(stage)
    room = int(room) if isinstance(room, (int, np.integer)) else 0
    fast_qbatched = (
        analytic_bytes is not None
        and len(routes) >= 1
        and routes[0] == "q-batched"
        and room > 0
        and 4.0 * float(analytic_bytes) < float(room)
    )
    if fast_qbatched:
        src = f"{stage}, q-batched analytic bound (>4x room headroom)"
        candidates = (
            ("q-batched", memory.Price(
                operands=memory.Term(float(analytic_bytes), 0.0, src),
                ranks=ranks, label=src, whole=int(rank))),
        ) + tuple((r, priced(r)) for r in routes[1:])
        route = memory.admit(stage, candidates, room)
        if route == "q-batched":
            # Compile & cache once WITHOUT running ``agreed_chunk`` or
            # ``compiled_new_bytes`` memory pricing, returning a real compiled
            # executable (preserving ``.out_info`` for callers and tests).
            ckey = (((cache_key, "q-batched"), _operand_signature(operands))
                    if cache_key is not None else None)
            if ckey is not None and ckey in _COMPILED_CACHE:
                return route, _COMPILED_CACHE[ckey][0]
            ex = program("q-batched").lower(*operands).compile()
            if ckey is not None:
                _COMPILED_CACHE[ckey] = (ex, float(analytic_bytes))
            return route, ex
        return route, _get(route)[0]
    route = memory.admit(stage, tuple((r, priced(r)) for r in routes), room)
    return route, _get(route)[0]


#: Top-block eigensolver of the interpolated fH(q).  fH(q) is numerically of
#: rank ~n_fit (f <= 0 on the fitted states, ~0 on the rest of the carried
#: rank), and only its most-negative block is read: the block is the fitted
#: states plus TOP_BLOCK_PAD columns, refined by subspace iteration on -fH.
#: Measured, Si 4^3 window (0, 32) of 36 fitted bands, 1100 nodes: pad 16 / 32
#: / 64 reach the tolerance in 9 / 7 / 7 iterations (312 nodes: 13 / 11 / 9).
#: The converged window is every band the stage's consumer reads (fine-k: the
#: returned window; path and moments: their states).  Bands near f -> 0
#: converge last, at rate ~|lam_{b+1}| / |lam|: the 144-node toy of
#: tests/test_nodal_htransform_cpu.py needs 11 for all 16 fitted bands.
#: A healthy basis can need more than 16 steps when spectral gaps are small.
#: The bounded cap permits that refinement; the topmost guards, at f = 0
#: beside the null space, need not converge and are not read.  The loop stops at convergence.
TOP_BLOCK_PAD = 32
TOP_BLOCK_TOL = 1.0e-10
TOP_BLOCK_POWER = 2
TOP_BLOCK_MAX_ITER = 128
_TOP_BLOCK_SEED = 20261020


#: Window residual above which a top-block solve REFUSES (it logs between
#: TOP_BLOCK_TOL and this): the eigenvalue error is ~ residual^2 |lam|/gap.
TOP_BLOCK_REFUSE = 1.0e-6
#: The relative residual of a Ritz pair is floored at this fraction of the
#: block's largest |lam|, so the fitted states near the window top (f -> 0)
#: are held to an absolute bound.
TOP_BLOCK_FLOOR = 1.0e-2


def start_columns(rank: int, nb: int, n_pad: int = TOP_BLOCK_PAD):
    """The ``(rank, n_pad')`` fixed pseudo-random start columns of
    :func:`coarse_start_block` (``n_pad' = min(n_pad, rank - nb)``), host;
    a kernel takes them as an operand, never as a baked constant."""
    n_pad = max(0, min(int(n_pad), int(rank) - int(nb)))
    g = np.random.default_rng(_TOP_BLOCK_SEED).standard_normal(
        (int(rank), n_pad, 2))
    return (g[..., 0] + 1j * g[..., 1]) / np.sqrt(2.0 * int(rank))


def coarse_start_block(ctilde, kgrid, q, columns=None, *, ibz_unfold=None):
    """Start block ``(bs, rank, nb + n_pad)`` of :func:`top_block_eigh`.

    The coefficients ``C_k`` (``ctilde`` ``(nk, nb, rank)``, C-order
    Gamma-centred ``kgrid`` — or ``(nk_irr, nb, rank)`` with ``ibz_unfold``)
    of the coarse k nearest each ``q`` (``(bs, 3)`` fractional), then the
    ``(rank, n_pad)`` ``columns`` (:func:`start_columns`; built here when
    ``None``).  Traceable.
    """
    nk, nb, rank = (int(n) for n in ctilde.shape)
    grid = np.asarray(kgrid, dtype=np.float64)
    near = jnp.round(q * grid)
    idx = jnp.mod(near, grid).astype(jnp.int32)
    flat = (idx[:, 0] * int(kgrid[1]) + idx[:, 1]) * int(kgrid[2]) + idx[:, 2]
    if (ibz_unfold is not None
            and nk == int(ibz_unfold.nk_irr) < int(ibz_unfold.nk_tot)):
        irr = jnp.asarray(ibz_unfold.irr_idx, dtype=jnp.int32)[flat]
        s_row = jnp.asarray(ibz_unfold.sym_idx, dtype=jnp.int32)[flat]
        anti = s_row >= int(ibz_unfold.n_sym_spatial)
        n_pts = int(ibz_unfold.n_nodes)
        ns = int(ibz_unfold.nspinor)
        phys = ns * n_pts
        perm_pt = jnp.asarray(ibz_unfold.node_perm, dtype=jnp.int32)[s_row]
        L_pt = jnp.asarray(ibz_unfold.node_L, dtype=jnp.int32)[s_row].astype(jnp.float64)
        k_p = jnp.asarray(ibz_unfold.k_irr_frac, dtype=jnp.float64)[irr]
        phase = jnp.exp(2j * jnp.pi * jnp.einsum("qi,qmi->qm", k_p, L_pt))
        spin_act = jnp.asarray(ibz_unfold.spin_action_full, dtype=ctilde.dtype)[flat]
        tau_ph = jnp.asarray(ibz_unfold.tau_phase, dtype=ctilde.dtype)[flat]
        base = jnp.take(ctilde, irr, axis=0)
        if ns == 1:
            y = jnp.take_along_axis(base, perm_pt[:, None, :], axis=2) * phase[:, None, :]
            y = jnp.where(anti[:, None, None], jnp.conj(y), y)
            y = y * (spin_act[:, 0, 0] * tau_ph)[:, None, None]
        else:
            g0 = jnp.take_along_axis(base, perm_pt[:, None, :], axis=2) * phase[:, None, :]
            g1 = jnp.take_along_axis(base, (perm_pt + n_pts)[:, None, :], axis=2) * phase[:, None, :]
            g0 = jnp.where(anti[:, None, None], jnp.conj(g0), g0)
            g1 = jnp.where(anti[:, None, None], jnp.conj(g1), g1)
            y0 = (spin_act[:, 0, 0][:, None, None] * g0
                  + spin_act[:, 0, 1][:, None, None] * g1) * tau_ph[:, None, None]
            y1 = (spin_act[:, 1, 0][:, None, None] * g0
                  + spin_act[:, 1, 1][:, None, None] * g1) * tau_ph[:, None, None]
            y = jnp.concatenate((y0, y1), axis=2)
        if rank > phys:
            y = jnp.pad(y, ((0, 0), (0, 0), (0, rank - phys)))
        x0 = jnp.swapaxes(y, 1, 2)
    else:
        x0 = jnp.swapaxes(jnp.take(ctilde, flat, axis=0), 1, 2)
    g = jnp.asarray(start_columns(rank, nb) if columns is None else columns)
    return jnp.concatenate(
        [x0, jnp.broadcast_to(g, (q.shape[0],) + tuple(g.shape))], axis=2)


def _svqb_polar_pass(a, *, normalize_cols: bool = True, ref_scale=None,
                     col_eps: float = 1.0e-14, eig_eps: float = 1.0e-13,
                     reduce_axis: str | None = None):
    """One null-safe symmetric polar SVQB pass via BLAS-3 GEMM + ``eigh_local``.

    Uses the symmetric Loewdin factor ``T = W diag(lam^{-1/2}) W^H`` so the
    output is strictly invariant to arbitrary degenerate eigenvector choices
    in ``eigh_local(G)`` (critical on Pass 2 where ``G = Pi_r`` has all
    nonzero eigenvalues degenerate at ``1.0``), preserving canonical phase
    determinism across ``q-batched`` and ``face`` routes.  When
    ``reduce_axis`` is set (e.g. ``'y'`` inside 2D ``shard_map``), reductions
    across the row-sharded vector axis use ``ordered_psum(..., reduce_axis)``.
    """
    herm = lambda m: jnp.swapaxes(m, -1, -2).conj()
    if normalize_cols:
        if reduce_axis is not None:
            col_sq = jnp.sum(a.real * a.real + a.imag * a.imag, axis=-2)
            col_norm = jnp.sqrt(ordered_psum(col_sq, reduce_axis))
        else:
            col_norm = jnp.linalg.norm(a, axis=-2)
        max_col = jnp.max(col_norm, axis=-1, keepdims=True)
        scale = max_col if ref_scale is None else jnp.maximum(max_col, ref_scale)
        col_cut = jnp.maximum(col_eps * scale, 1.0e-300)
        col_active = col_norm > col_cut
        inv_col = jnp.where(col_active, 1.0 / jnp.where(col_active, col_norm, 1.0), 0.0)
        y = a * inv_col[..., None, :]
    else:
        y = a

    gram = herm(y) @ y
    if reduce_axis is not None:
        gram = ordered_psum(gram, reduce_axis)
    gram = 0.5 * (gram + herm(gram))
    lam, vec = eigh_local(gram)
    lam_max = jnp.maximum(lam[..., -1:], 0.0)
    eig_cut = jnp.maximum(eig_eps * lam_max, 1.0e-300)
    keep = lam > eig_cut
    inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
    transform = (vec * inv_sqrt[..., None, :]) @ herm(vec)
    return y @ transform


def _batched_svqb(a, *, reduce_axis: str | None = None):
    """Rank-local or row-sharded null-safe 2-pass panel SVQB replacing unblocked BLAS-2 ``geqr2`` QR.

    Uses FP64 Tensor-Core GEMMs (``Y^H Y`` and CGS2 panel deflation) plus tiny
    panel ``distrib_la.eigh_local`` solves instead of ``vmap(jnp.linalg.qr)``.
    Processes columns in at most 4 BLAS-3 panels in deterministic order (matching
    coarse-band / Ritz ordering so dominant modes deflate trailing panels before
    Gram squaring, resolving eigenvalue dynamic ranges down to ``1e-12``).
    Produces an exact rank-``r`` orthogonal projector ``Q^H Q = Pi_r`` (``I_b``
    when full rank) to ``~1e-15`` with zero ``NaN``/``Inf`` on rank-deficient
    ``-(K @ X)`` blocks and canonical eigenvector phases across routes.
    """
    b = int(a.shape[-1])
    if b == 0:
        return a
    panel_size = max(16, (b + 3) // 4)
    if b <= panel_size:
        q1 = _svqb_polar_pass(
            a, normalize_cols=True, col_eps=1.0e-14, eig_eps=1.0e-13,
            reduce_axis=reduce_axis)
        return _svqb_polar_pass(
            q1, normalize_cols=False, eig_eps=1.0e-12, reduce_axis=reduce_axis)
    herm = lambda m: jnp.swapaxes(m, -1, -2).conj()
    if reduce_axis is not None:
        col_norm0 = jnp.sqrt(ordered_psum(
            jnp.sum(a.real * a.real + a.imag * a.imag, axis=-2), reduce_axis))
    else:
        col_norm0 = jnp.linalg.norm(a, axis=-2)
    ref_scale = jnp.max(col_norm0, axis=-1, keepdims=True)

    def _proj(q_prev, blk):
        p_mat = herm(q_prev) @ blk
        if reduce_axis is not None:
            p_mat = ordered_psum(p_mat, reduce_axis)
        return blk - q_prev @ p_mat

    n_panels = (b + panel_size - 1) // panel_size
    b_pad = n_panels * panel_size
    pad_w = b_pad - b
    a_pad = jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad_w)]) if pad_w else a
    q_init = jnp.zeros_like(a_pad)
    col_axis = a_pad.ndim - 1

    # Fold panels via lax.fori_loop instead of Python-unrolling 4x (cuts 11
    # unrolled eigh_local calls inside top_block_eigh's while_loop down to 3).
    # Columns >= start of q_acc are identically zero, so _proj(q_acc, blk) is
    # mathematically identical to projecting onto panels[:p] (and a no-op at p=0).
    def _panel_body(p_idx, q_acc):
        start = p_idx * panel_size
        blk = jax.lax.dynamic_slice_in_dim(a_pad, start, panel_size, axis=col_axis)
        blk = _proj(q_acc, blk)
        blk = _proj(q_acc, blk)
        q1 = _svqb_polar_pass(
            blk, normalize_cols=True, ref_scale=ref_scale,
            col_eps=1.0e-14, eig_eps=1.0e-13, reduce_axis=reduce_axis)
        q_blk = _svqb_polar_pass(
            q1, normalize_cols=False, eig_eps=1.0e-12, reduce_axis=reduce_axis)
        q_blk = _proj(q_acc, q_blk)
        q_blk = _svqb_polar_pass(
            q_blk, normalize_cols=False, eig_eps=1.0e-12, reduce_axis=reduce_axis)
        return jax.lax.dynamic_update_slice_in_dim(q_acc, q_blk, start, axis=col_axis)

    q_all = jax.lax.fori_loop(0, n_panels, _panel_body, q_init)
    return q_all[..., :, :b] if pad_w else q_all


def _top_block_eigh_face_kernel(mesh_xy: Mesh, ndim: int, lo: int, hi: int,
                                n_pow: int, tol: float, max_iter: int):
    """Explicit 2D-sharded ``top_block_eigh`` on ``K: P(...,'x','y')``, ``X/V: P(...,'y',None)``.

    Cuts ``face`` vector HBM by ``p_y`` (4x on 4x4) and executes ``-(K @ X)``
    via local cuBLAS FP64 DMMA ``K_loc @ X_loc`` + ``lax.psum(..., 'y')`` +
    point-to-point :func:`to_transpose_partner` on square meshes (zero all-gather).
    """
    def _build():
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        batch_none = (None,) * max(0, int(ndim) - 2)
        face_spec = P(*batch_none, "x", "y")
        vec_spec = P(*batch_none, "y", None)
        eig_spec = P(*batch_none, None)
        face_sh = NamedSharding(mesh_xy, face_spec)
        vec_sh = NamedSharding(mesh_xy, vec_spec)
        eig_sh = NamedSharding(mesh_xy, eig_spec)
        herm = lambda m: jnp.swapaxes(m, -1, -2).conj()

        def _local_eigh(K_loc, X0_loc):
            batch_shape = X0_loc.shape[:-2]
            n_y = int(X0_loc.shape[-2])
            b = int(X0_loc.shape[-1])
            mu_dtype = jnp.real(jnp.zeros((), dtype=X0_loc.dtype)).dtype
            mu0 = jnp.zeros(batch_shape + (b,), dtype=mu_dtype)
            U0 = jnp.zeros(batch_shape + (b, b), dtype=X0_loc.dtype)
            init = (jnp.int32(0), X0_loc, jnp.zeros_like(X0_loc), mu0, U0,
                    jnp.asarray(jnp.inf, dtype=mu_dtype), jnp.bool_(False))

            def _apply_neg_k(X_loc):
                y_x = ordered_psum(-(K_loc @ X_loc), "y")
                if px == py:
                    return to_transpose_partner(y_x, px)
                row_axis = y_x.ndim - 2
                y_full = lax.all_gather(y_x, "x", axis=row_axis, tiled=True)
                return lax.dynamic_slice_in_dim(
                    y_full, lax.axis_index("y") * n_y, n_y, axis=row_axis)

            def more(carry):
                return ~carry[6]

            def step(carry):
                it, raw_V, _X_prev, mu_prev, U_prev, _res_prev, _done = carry
                X = _batched_svqb(raw_V, reduce_axis="y")
                Y = _apply_neg_k(X)

                def _power_branch(_):
                    return (Y, mu_prev, U_prev,
                            jnp.asarray(jnp.inf, dtype=mu_dtype), jnp.bool_(False))

                def _ritz_branch(_):
                    H = ordered_psum(herm(X) @ Y, "y")
                    mu, U = eigh_local(0.5 * (H + herm(H)))
                    mu, U = mu[..., ::-1], U[..., ::-1]
                    U_win = U[..., lo:hi]
                    R_win = Y @ U_win - (X @ U_win) * mu[..., None, lo:hi]
                    r_sq = jnp.sum(
                        R_win.real * R_win.real + R_win.imag * R_win.imag,
                        axis=-2)
                    r_norm = jnp.sqrt(ordered_psum(r_sq, "y"))
                    floor = TOP_BLOCK_FLOOR * jnp.max(
                        jnp.abs(mu), axis=-1, keepdims=True)
                    res = r_norm / jnp.maximum(
                        jnp.maximum(jnp.abs(mu[..., lo:hi]), floor), 1e-300)
                    max_res = jnp.max(res)
                    done = (max_res <= tol) | (it >= max_iter)
                    return Y @ U, mu, U, max_res, done

                raw_next, mu_new, U_new, res_new, done = lax.cond(
                    it < n_pow, _power_branch, _ritz_branch, None)
                it_next = jnp.where(done, it, it + jnp.int32(1))
                return it_next, raw_next, X, mu_new, U_new, res_new, done

            steps, _, X_fin, mu, U, res, _ = lax.while_loop(more, step, init)
            return -mu, X_fin @ U, steps, res

        _sharded = shard_map(
            _local_eigh, mesh=mesh_xy,
            in_specs=(face_spec, vec_spec),
            out_specs=(eig_spec, vec_spec, P(), P()),
            check_vma=False,
        )

        @jax.jit
        def _run(K, X0):
            K_s = jax.lax.with_sharding_constraint(K, face_sh)
            X0_s = jax.lax.with_sharding_constraint(X0, vec_sh)
            lam, V, steps, res = _sharded(K_s, X0_s)
            return (
                jax.lax.with_sharding_constraint(lam, eig_sh),
                jax.lax.with_sharding_constraint(V, vec_sh),
                steps,
                res,
            )

        return _run

    return _cached(("top_block_eigh_face", _mesh_key(mesh_xy), int(ndim),
                    int(lo), int(hi), int(n_pow), float(tol), int(max_iter)),
                   _build)


def top_block_eigh(K, X0, window, *, tol: float = TOP_BLOCK_TOL,
                   power: int = TOP_BLOCK_POWER,
                   max_iter: int = TOP_BLOCK_MAX_ITER,
                   mesh_xy: Mesh | None = None):
    """Most-negative ``b``-block of Hermitian ``K`` (``(..., n, n)``).

    ``X0`` ``(..., n, b)`` (:func:`coarse_start_block`).  ``power`` steps
    ``X <- svqb(-K X)``, then a Rayleigh-Ritz ``eigh`` of ``X^H (-K) X``
    (``b x b``); while the relative residual ``||K v - lam v|| / |lam|``
    (``|lam|`` floored at ``TOP_BLOCK_FLOOR`` of the block's largest) of the
    Ritz pairs in ``window = (lo, hi)`` (ascending order; every pair a
    consumer reads) exceeds ``tol``, one more step, up to ``max_iter`` in
    all (the batch iterates together).  When ``mesh_xy`` is given (``face``
    route), shards ``X``/``V`` on ``P(..., 'y', None)`` across ``mesh_xy``
    (``p_y``x lower vector HBM + explicit local cuBLAS FP64 DMMA GEMMs).
    Uses null-safe 2-pass panel SVQB (:func:`_batched_svqb`) so rank-deficient
    ``-(K @ X)`` (with ``TOP_BLOCK_PAD`` null guard columns) stays 100% BLAS-3
    GEMM + small ``eigh_local`` with zero unblocked ``geqr2`` QR calls.
    Returns ``(lam (..., b)`` ascending, ``V (..., n, b)``, steps, max window residual)``.
    """
    lo, hi = (int(v) for v in window)
    n_pow = int(power)
    if (mesh_xy is not None and int(mesh_xy.size) > 1
            and "x" in mesh_xy.axis_names and "y" in mesh_xy.axis_names):
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        if int(K.shape[-2]) % px == 0 and int(K.shape[-1]) % py == 0:
            return _top_block_eigh_face_kernel(
                mesh_xy, int(K.ndim), lo, hi, n_pow, float(tol), int(max_iter)
            )(K, X0)
    herm = lambda m: jnp.swapaxes(m, -1, -2).conj()
    # Fold the initial SVQB, power steps, and Rayleigh-Ritz iterations into ONE
    # ``lax.while_loop`` with a single traced copy of ``_batched_svqb`` and
    # ``eigh_local`` (cuts StableHLO size ~3.4x and lowering time ~4.5x on both
    # cold and persistent-cache-warm runs while staying bit-exact).
    # Negate only the skinny (..., n, b) product -(K @ X), never K itself,
    # avoiding an extra (..., n, n) HBM copy.
    batch_shape = X0.shape[:-2]
    b = int(X0.shape[-1])
    mu_dtype = jnp.real(jnp.zeros((), dtype=X0.dtype)).dtype
    mu0 = jnp.zeros(batch_shape + (b,), dtype=mu_dtype)
    U0 = jnp.zeros(batch_shape + (b, b), dtype=X0.dtype)
    init = (jnp.int32(0), X0, jnp.zeros_like(X0), mu0, U0,
            jnp.asarray(jnp.inf, dtype=mu_dtype), jnp.bool_(False))

    def more(carry):
        return ~carry[6]

    def step(carry):
        it, raw_V, _X_prev, mu_prev, U_prev, _res_prev, _done = carry
        X = _batched_svqb(raw_V)
        Y = -(K @ X)

        def _power_branch(_):
            return (Y, mu_prev, U_prev,
                    jnp.asarray(jnp.inf, dtype=mu_dtype), jnp.bool_(False))

        def _ritz_branch(_):
            H = herm(X) @ Y
            mu, U = eigh_local(0.5 * (H + herm(H)))
            mu, U = mu[..., ::-1], U[..., ::-1]
            # Compute residuals ONLY on the requested window [lo:hi] and defer
            # the full V = X @ U rotation until after convergence.
            U_win = U[..., lo:hi]
            R_win = Y @ U_win - (X @ U_win) * mu[..., None, lo:hi]
            floor = TOP_BLOCK_FLOOR * jnp.max(jnp.abs(mu), axis=-1, keepdims=True)
            res = (jnp.linalg.norm(R_win, axis=-2)
                   / jnp.maximum(jnp.maximum(jnp.abs(mu[..., lo:hi]), floor),
                                 1e-300))
            max_res = jnp.max(res)
            done = (max_res <= tol) | (it >= max_iter)
            # Rotate Y into the Ritz eigenbasis before SVQB so column
            # equilibration cancels arbitrarily wide eigenvalue dynamic ranges.
            return Y @ U, mu, U, max_res, done

        raw_next, mu_new, U_new, res_new, done = lax.cond(
            it < n_pow, _power_branch, _ritz_branch, None)
        it_next = jnp.where(done, it, it + jnp.int32(1))
        return it_next, raw_next, X, mu_new, U_new, res_new, done

    steps, _, X_fin, mu, U, res, _ = lax.while_loop(more, step, init)
    return -mu, X_fin @ U, steps, res


def log_top_block(log_fn, where: str, n_fit: int, steps, residual) -> None:
    """The one receipt line of the top-block solves of one stage; a window
    residual above ``TOP_BLOCK_REFUSE`` (or not finite) refuses."""
    steps, residual = int(np.max(steps)), float(np.max(residual))
    log_fn(f"  [top-block] {where}: block {n_fit} fitted + {TOP_BLOCK_PAD} "
           f"columns; subspace iterations max {steps}, max window residual "
           f"{residual:.2e} (tol {TOP_BLOCK_TOL:.0e})"
           + ("" if residual <= TOP_BLOCK_TOL else
              f"  NOT CONVERGED in {TOP_BLOCK_MAX_ITER} iterations"))
    if np.isfinite(residual) and TOP_BLOCK_TOL < residual <= TOP_BLOCK_REFUSE:
        from common.log import message
        logger.warning(
            f"subspace eigensolve did not reach tolerance on {where}",
            extra=message(
                id="htransform_top_block_unconverged",
                found=("max window residual", f"{residual:.2e} after {steps} iter"),
                needs=f"<= {TOP_BLOCK_TOL:.0e} (refusal threshold {TOP_BLOCK_REFUSE:.0e})",
                fix="check guard bands, nodal metric, and band-window separation",
            ),
        )
    if not np.isfinite(residual) or residual > TOP_BLOCK_REFUSE:
        raise RuntimeError(
            f"GATE top_block_not_converged: got: {where} window residual "
            f"{residual:.3e} after {steps} subspace iterations; want: <= "
            f"{TOP_BLOCK_REFUSE:.0e} (the subspace iteration did not converge; "
            "inspect the fitted window, spectral separation and node metric)")


def select_active_eigenpairs(eigenvalues: jax.Array,
                             eigenvectors: jax.Array,
                             active_character: jax.Array,
                             n_active: int,
                             *, n_physical: int | None = None,
                             n_return: int | None = None,
                             return_vectors: bool = False):
    """Select the transformed eigenpairs with maximum active-subspace weight.

    ``eigenvectors[..., :, j]`` is eigenvector ``j`` of the already-built
    htransform matrix and ``active_character`` is the Fourier interpolant of

        P_A(k) = sum_{n < n_active} |c_nk><c_nk|.

    The returned values are ordered by energy.  Selection itself is by
    ``<u_j|P_A|u_j>`` with stable energy/index tie-breaking.  Eigenvector phase
    cancels in this expectation value.  ``return_vectors=True`` returns the
    selected columns in the identical energy order for an observable that must
    use the driver's published states; no phase fixing is applied.

    When vectors are requested, all ``n_active`` selected vectors are returned.
    The caller applies the final post-inverse energy permutation and truncates
    to ``n_return`` once, so energy and coefficient ordering have one owner.

    ``n_physical`` excludes fH's rank-minus-state null carrier *before*
    character ranking.  Away from a coarse node the independently
    interpolated fH and P_A matrices need not commute, so a null-carrier
    eigenvector can have nonzero character; it is not a fitted state and may
    never displace one.

    The character operator is positive at the coarse samples by construction.
    Its finite Fourier interpolant need not be positive between samples, so no
    clipping or projector fiction is applied: signed character values are
    ranked directly and the caller receives the boundary gap needed for the
    numerical-ambiguity refusal.

    Returns
    -------
    values, scores, score_gap, score_tol, cluster_values, cluster_mask,
    min_nonreturned_value[, selected_vectors]
        Batched arrays.  ``cluster_values`` and ``cluster_mask`` describe the
        complete score-tied cluster crossing the selection boundary, not just
        the last selected and first rejected neighbours.  ``score_tol`` is a
        backward-error scale, not a physics tolerance.
    """
    rank = int(eigenvalues.shape[-1])
    n_total = rank if n_physical is None else int(n_physical)
    if not (0 < n_total <= rank):
        raise ValueError(
            f"select_active_eigenpairs: n_physical={n_total} must lie in "
            f"[1, {rank}].")
    eigenvalues = eigenvalues[..., :n_total]
    eigenvectors = eigenvectors[..., :, :n_total]
    n_active = int(n_active)
    if not (0 < n_active < n_total):
        raise ValueError(
            f"select_active_eigenpairs: n_active={n_active} must lie in "
            f"[1, {n_total - 1}] for an active/guard split.")
    n_return = n_active if n_return is None else int(n_return)
    if not (0 < n_return <= n_active):
        raise ValueError(
            f"select_active_eigenpairs: n_return={n_return} must lie in "
            f"[1, {n_active}] for the selected active block.")

    scores = jnp.real(jnp.einsum(
        '...mi,...mn,...ni->...i',
        jnp.conj(eigenvectors), active_character, eigenvectors,
        optimize=True))
    # ``eigh`` orders by energy.  A stable descending-character sort therefore
    # resolves equal characters by lower energy and finally by the incumbent
    # eigenpair index; no backend-dependent phase enters the assignment.
    by_character = jnp.argsort(-scores, axis=-1, stable=True)
    selected_idx = by_character[..., :n_active]
    rejected_idx = by_character[..., n_active:]

    selected_values = jnp.take_along_axis(
        eigenvalues, selected_idx, axis=-1)
    selected_scores = jnp.take_along_axis(scores, selected_idx, axis=-1)

    # Publish bands in energy order after the state-character selection.
    by_energy = jnp.argsort(selected_values, axis=-1, stable=True)
    selected_values = jnp.take_along_axis(
        selected_values, by_energy, axis=-1)
    selected_scores = jnp.take_along_axis(
        selected_scores, by_energy, axis=-1)
    selected_idx = jnp.take_along_axis(selected_idx, by_energy, axis=-1)
    rejected_values = jnp.take_along_axis(
        eigenvalues, rejected_idx, axis=-1)
    nonreturned_values = jnp.concatenate(
        (selected_values[..., n_return:], rejected_values), axis=-1)
    min_nonreturned_value = jnp.min(nonreturned_values, axis=-1)

    last_selected_idx = by_character[..., n_active - 1:n_active]
    first_rejected_idx = rejected_idx[..., :1]
    character_values = jnp.take_along_axis(
        eigenvalues, by_character, axis=-1)
    character_scores = jnp.take_along_axis(scores, by_character, axis=-1)
    score_gap = (jnp.take_along_axis(scores, last_selected_idx, axis=-1)
                 - jnp.take_along_axis(scores, first_rejected_idx, axis=-1)
                 ).squeeze(axis=-1)
    score_scale = jnp.maximum(1.0, jnp.max(jnp.abs(scores), axis=-1))
    score_tol = (64.0 * jnp.finfo(scores.dtype).eps
                 * float(n_total) * score_scale)
    links = ((character_scores[..., :-1] - character_scores[..., 1:])
             <= score_tol[..., None])
    left_links = links[..., :n_active - 1]
    left_connected = jnp.flip(
        jnp.cumprod(jnp.flip(left_links, axis=-1), axis=-1), axis=-1).astype(bool)
    left_connected = jnp.concatenate(
        (left_connected,
         jnp.ones(left_connected.shape[:-1] + (1,), dtype=bool)), axis=-1)
    right_links = links[..., n_active:]
    right_connected = jnp.cumprod(right_links, axis=-1).astype(bool)
    right_connected = jnp.concatenate(
        (jnp.ones(right_connected.shape[:-1] + (1,), dtype=bool),
         right_connected), axis=-1)
    boundary_link = links[..., n_active - 1]
    cluster_mask = (jnp.concatenate(
        (left_connected, right_connected), axis=-1)
        & boundary_link[..., None])
    out = (selected_values, selected_scores, score_gap, score_tol,
           character_values, cluster_mask, min_nonreturned_value)
    if return_vectors:
        vector_idx = jnp.broadcast_to(
            selected_idx[..., None, :],
            eigenvectors.shape[:-1] + (selected_idx.shape[-1],))
        selected_vectors = jnp.take_along_axis(
            eigenvectors, vector_idx, axis=-1)
        return out + (selected_vectors,)
    return out


_FH_KERNELS: dict = {}


def _cached(key, build):
    fn = _FH_KERNELS.get(key)
    if fn is None:
        fn = _FH_KERNELS[key] = build()
    return fn


def _pad_and_reshard_2d_kernel(mesh_xy: Mesh, nb_pad: int, col_pad: int):
    """Pad trailing axes of ``(nk, nb, col)`` and reshard onto ``P(None, 'x', 'y')``."""
    def _build():
        face_xy = NamedSharding(mesh_xy, P(None, "x", "y"))

        @partial(jax.jit, out_shardings=face_xy)
        def _to_2d(arr):
            pad_b = nb_pad - int(arr.shape[1])
            pad_c = col_pad - int(arr.shape[2])
            if pad_b or pad_c:
                arr = jnp.pad(arr, ((0, 0), (0, pad_b), (0, pad_c)))
            return arr
        return _to_2d

    return _cached(("pad_reshard_2d", _mesh_key(mesh_xy), int(nb_pad), int(col_pad)), _build)


def _flat_k_ifft_2d_kernel(mesh_xy: Mesh, kgrid_co: tuple[int, int, int], *,
                           paired: bool = False):
    """Cached flat-k donated IFFT on ``P(None,'x','y')`` (zero ``jnp.stack``)."""
    kgrid_t = tuple(int(v) for v in kgrid_co)

    def _build():
        flat_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        local_ifftn = _make_flat_k_ifftn_fast(
            mesh_xy, kgrid_t, P(None, None, None, "x", "y"), norm="backward")
        if paired:
            @partial(jax.jit, in_shardings=(flat_xy, flat_xy),
                     out_shardings=(flat_xy, flat_xy), donate_argnums=(0, 1))
            def _ifft_pair_seq(fh_k, act_k):
                return local_ifftn(fh_k), local_ifftn(act_k)
            return _ifft_pair_seq

        @partial(jax.jit, in_shardings=(flat_xy,), out_shardings=flat_xy,
                 donate_argnums=(0,))
        def _ifft_one(op_k):
            return local_ifftn(op_k)
        return _ifft_one

    return _cached(("flat_k_ifft_2d", _mesh_key(mesh_xy), kgrid_t, bool(paired)), _build)


def _take_axis_sharded_kernel(mesh_xy: Mesh, spec: P, axis: int):
    """Cached axis gather preserving sharding (zero all-gather)."""
    def _build():
        sh = NamedSharding(mesh_xy, spec)
        rep = NamedSharding(mesh_xy, P())

        @partial(jax.jit, in_shardings=(sh, rep), out_shardings=sh)
        def _take(x, idx):
            return jnp.take(x, idx, axis=axis)
        return _take

    return _cached(("take_axis_sharded", _mesh_key(mesh_xy), tuple(spec), int(axis)), _build)


def _build_R_image_2d_summa_kernel(mesh_xy: Mesh, kgrid_co: tuple[int, int, int],
                                   nb_co: int, rank: int, panel_bytes: int, *,
                                   has_backmap: bool = False,
                                   only_backmap: bool = False,
                                   active_slice: tuple[int, int] | None = None,
                                   fused_fh_active: bool = False,
                                   t_carrier: int | None = None,
                                   skip_ifft: bool = False):
    """Unified 2D-sharded ``P(None,'x','y')`` SUMMA ``panel_matmul`` (+ optional flat-k IFFT) builder."""
    kgrid_t = tuple(int(v) for v in kgrid_co)

    def _build():
        flat_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        rep_ = NamedSharding(mesh_xy, P())
        local_ifftn = (None if skip_ifft else _make_flat_k_ifftn_fast(
            mesh_xy, kgrid_t, P(None, None, None, "x", "y"), norm="backward"))

        def _fh_k(c2d, f_eps_in):
            nb_pad = int(c2d.shape[1])
            neg_f = jnp.clip(-f_eps_in.T, 0.0, None)
            bw = jnp.sqrt(neg_f)
            if nb_pad > nb_co:
                neg_f = jnp.pad(neg_f, ((0, 0), (0, nb_pad - nb_co)))
                bw = jnp.pad(bw, ((0, 0), (0, nb_pad - nb_co)))
            A = jax.lax.with_sharding_constraint(c2d * bw[:, :, None], flat_xy)
            fh = -jnp.conj(panel_matmul(
                A, A, mesh=mesh_xy, panel_bytes=panel_bytes,
                transa="C", transb="N"))[:, :rank, :rank]
            return jax.lax.with_sharding_constraint(fh, flat_xy), neg_f

        def _act_k(c2d, s0, s1):
            idx = jnp.arange(int(c2d.shape[1]), dtype=jnp.int32)
            mask = ((idx >= s0) & (idx < s1)).astype(c2d.real.dtype)
            A_act = jax.lax.with_sharding_constraint(
                c2d * mask[None, :, None], flat_xy)
            act = jnp.conj(panel_matmul(
                A_act, A_act, mesh=mesh_xy, panel_bytes=panel_bytes,
                transa="C", transb="N"))[:, :rank, :rank]
            return jax.lax.with_sharding_constraint(act, flat_xy)

        def _bm_k(c2d, f_eps_in, t2d):
            nb_pad = int(c2d.shape[1])
            neg_f = jnp.clip(-f_eps_in.T, 0.0, None)
            if nb_pad > nb_co:
                neg_f = jnp.pad(neg_f, ((0, 0), (0, nb_pad - nb_co)))
            T_w = jax.lax.with_sharding_constraint(
                t2d * neg_f[:, :, None], flat_xy)
            tc = int(t_carrier) if t_carrier is not None else int(t2d.shape[2])
            return jax.lax.with_sharding_constraint(
                panel_matmul(
                    T_w, jnp.conj(c2d), mesh=mesh_xy, panel_bytes=panel_bytes,
                    transa="T", transb="N")[:, :tc, :rank],
                flat_xy)

        if only_backmap:
            @cuda_lhs_jit(
                mesh_xy,
                in_shardings=(flat_xy, rep_, flat_xy),
                out_shardings=flat_xy)
            def _bm_2d(c2d, f_eps_in, t2d):
                L_k = _bm_k(c2d, f_eps_in, t2d)
                return L_k if skip_ifft else local_ifftn(L_k)
            return _bm_2d

        if fused_fh_active:
            assert active_slice is not None and not has_backmap
            s0, s1 = active_slice

            @cuda_lhs_jit(mesh_xy, in_shardings=(flat_xy, rep_),
                          out_shardings=(flat_xy, flat_xy))
            def _fh_act_2d(c2d, f_eps_in):
                fh, _ = _fh_k(c2d, f_eps_in)
                fh_out = fh if skip_ifft else local_ifftn(fh)
                act = _act_k(c2d, s0, s1)
                act_out = act if skip_ifft else local_ifftn(act)
                return fh_out, act_out
            return _fh_act_2d

        if active_slice is not None:
            s0, s1 = active_slice

            @cuda_lhs_jit(mesh_xy, in_shardings=(flat_xy,), out_shardings=flat_xy)
            def _act_2d(c2d):
                act = _act_k(c2d, s0, s1)
                return act if skip_ifft else local_ifftn(act)
            return _act_2d

        @cuda_lhs_jit(
            mesh_xy,
            in_shardings=(flat_xy, rep_) + ((flat_xy,) if has_backmap else ()),
            out_shardings=(flat_xy, flat_xy) if has_backmap else flat_xy)
        def _fh_2d(c2d, f_eps_in, *target):
            fh, neg_f = _fh_k(c2d, f_eps_in)
            if not target:
                return fh if skip_ifft else local_ifftn(fh)
            t2d = target[0]
            T_w = jax.lax.with_sharding_constraint(
                t2d * neg_f[:, :, None], flat_xy)
            tc = int(t_carrier) if t_carrier is not None else int(t2d.shape[2])
            L_k = jax.lax.with_sharding_constraint(
                panel_matmul(
                    T_w, jnp.conj(c2d), mesh=mesh_xy, panel_bytes=panel_bytes,
                    transa="T", transb="N")[:, :tc, :rank],
                flat_xy)
            if skip_ifft:
                return fh, L_k
            return local_ifftn(fh), local_ifftn(L_k)
        return _fh_2d

    return _cached(("build_R_image_2d", _mesh_key(mesh_xy), kgrid_t, int(nb_co),
                    int(rank), int(panel_bytes), bool(has_backmap),
                    bool(only_backmap), active_slice,
                    bool(fused_fh_active), t_carrier, bool(skip_ifft)), _build)


def _dist_gram_and_fH_kernel(mesh_xy: Mesh, nb_co: int, panel_bytes: int,
                             active_slice: tuple[int, int] | None, *,
                             weighted: bool = False):
    """2D-sharded Gram ``G = C C^H`` + sharded diagonal subtract + Parseval stats."""
    def _build():
        face_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        rep_ = NamedSharding(mesh_xy, P())
        axes = tuple(mesh_xy.axis_names)

        def _local_stats_and_fH(G_loc, bw_pad, kw_blk=None):
            out_dtype = G_loc.real.dtype
            m_loc, n_loc = int(G_loc.shape[1]), int(G_loc.shape[2])
            ix = lax.axis_index("x")
            iy = lax.axis_index("y")
            rows = ix * m_loc + jnp.arange(m_loc, dtype=jnp.int32)
            cols = iy * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
            valid_r = rows < nb_co
            valid_c = cols < nb_co
            valid_rc = valid_r[:, None] & valid_c[None, :]
            is_diag = rows[:, None] == cols[None, :]
            G_minus_I = jnp.where(
                valid_rc[None],
                G_loc - jnp.where(is_diag & valid_rc, 1.0, 0.0)[None],
                0.0)
            proj_err = lax.pmax(jnp.max(jnp.abs(G_minus_I)).astype(out_dtype), axis_name=axes)

            bw_r = bw_pad[:, rows]
            bw_c = bw_pad[:, cols]
            small_fH_raw = -bw_r[:, :, None] * G_loc * bw_c[:, None, :]
            if weighted:
                kw = kw_blk.astype(out_dtype)
                fh_e2_loc = jnp.sum(
                    kw[:, None, None] * (
                        small_fH_raw.real * small_fH_raw.real
                        + small_fH_raw.imag * small_fH_raw.imag)).astype(out_dtype)
                fh_tr_loc = jnp.sum(
                    kw[:, None, None] * jnp.where(
                        (is_diag & valid_rc)[None], small_fH_raw.real, 0.0)
                ).astype(out_dtype)
            else:
                fh_e2_loc = jnp.sum(
                    small_fH_raw.real * small_fH_raw.real
                    + small_fH_raw.imag * small_fH_raw.imag).astype(out_dtype)
                fh_tr_loc = jnp.sum(
                    jnp.where((is_diag & valid_rc)[None], small_fH_raw.real, 0.0)
                ).astype(out_dtype)
            if active_slice is not None:
                s0, s1 = active_slice
                in_act_r = (rows >= s0) & (rows < s1)
                in_act_c = (cols >= s0) & (cols < s1)
                in_act = in_act_r[:, None] & in_act_c[None, :]
                G_act = jnp.where(in_act[None], G_loc, 0.0)
                if weighted:
                    kw = kw_blk.astype(out_dtype)
                    act_e2_loc = jnp.sum(
                        kw[:, None, None] * (
                            G_act.real * G_act.real + G_act.imag * G_act.imag)
                    ).astype(out_dtype)
                    act_tr_loc = jnp.sum(
                        kw[:, None, None] * jnp.where(
                            (is_diag & in_act)[None], G_loc.real, 0.0)
                    ).astype(out_dtype)
                else:
                    act_e2_loc = jnp.sum(
                        G_act.real * G_act.real + G_act.imag * G_act.imag).astype(out_dtype)
                    act_tr_loc = jnp.sum(
                        jnp.where((is_diag & in_act)[None], G_loc.real, 0.0)
                    ).astype(out_dtype)
            else:
                act_e2_loc = jnp.asarray(0.0, dtype=out_dtype)
                act_tr_loc = jnp.asarray(0.0, dtype=out_dtype)
            fh_e2, fh_tr, act_e2, act_tr = ordered_psum(
                (fh_e2_loc, fh_tr_loc, act_e2_loc, act_tr_loc), axes)
            # Place +1.0 on pad diagonal rows so pad eigenvalues sit strictly
            # above physical f(eps) <= 0.0 in ascending eigh order.
            pad_diag = is_diag & (~valid_r[:, None])
            small_fH_padded = small_fH_raw + jnp.where(pad_diag, 1.0, 0.0)[None]
            return small_fH_padded, proj_err, fh_e2, fh_tr, act_e2, act_tr

        in_s = (P(None, "x", "y"), P(), P()) if weighted else (P(None, "x", "y"), P())
        _sharded_local = shard_map(
            _local_stats_and_fH, mesh=mesh_xy,
            in_specs=in_s,
            out_specs=(P(None, "x", "y"), P(), P(), P(), P(), P()),
            check_vma=False)

        in_sh = (face_xy, rep_, rep_) if weighted else (face_xy, rep_)

        @cuda_lhs_jit(mesh_xy, in_shardings=in_sh,
                      out_shardings=(face_xy, rep_, rep_, rep_, rep_, rep_))
        def _chunk_fn(c_blk, bw_pad, *kw_args):
            G_blk = panel_matmul(
                c_blk, c_blk, mesh=mesh_xy, panel_bytes=panel_bytes,
                transa="N", transb="C")
            small_fH, proj_err, fh_e2, fh_tr, act_e2, act_tr = _sharded_local(
                G_blk, bw_pad, *kw_args)
            small_fH = hermitize_face(small_fH, mesh_xy)
            return small_fH, proj_err, fh_e2, fh_tr, act_e2, act_tr
        return _chunk_fn

    return _cached(("dist_gram_fH", _mesh_key(mesh_xy), int(nb_co),
                    int(panel_bytes), active_slice, bool(weighted)), _build)


def _dist_eval_check_kernel(mesh_xy: Mesh, nb_co: int):
    """Compare distributed ``eigh`` eigenvalues against ``f_blk`` and invert via ``newton_inv``."""
    def _build():
        rep_ = NamedSharding(mesh_xy, P())

        @partial(jax.jit, in_shardings=(rep_, rep_, rep_, rep_),
                 out_shardings=(rep_, rep_, rep_))
        def _check(evals_pad, f_blk, e_blk, f_params):
            a_f, n_f, shift = f_params[0], f_params[1], f_params[2]
            out_dtype = jnp.result_type(e_blk.dtype, evals_pad.real.dtype)
            recovered_f = evals_pad[:, :nb_co].real
            f_err = jnp.max(jnp.abs(
                recovered_f - jnp.sort(f_blk, axis=1))).astype(out_dtype)
            recovered_e, inv_res = newton_inv(a_f, n_f, shift, recovered_f)
            e_err = jnp.max(jnp.abs(
                jnp.sort(recovered_e, axis=1)
                - jnp.sort(e_blk, axis=1))).astype(out_dtype)
            return f_err, e_err, jnp.max(inv_res).astype(out_dtype)
        return _check

    return _cached(("dist_eval_check", _mesh_key(mesh_xy), int(nb_co)), _build)


def _state_and_ortho_receipt_distributed(
        ctilde_2d: jax.Array, f_eps: jax.Array, enk_sigma: jax.Array,
        f_params_dev: jax.Array, mesh_xy: Mesh, nb_co: int, *,
        k_chunk: int, panel_bytes: int,
        active_slice: tuple[int, int] | None = None,
        k_weights: np.ndarray | None = None,
        nk_total: int | None = None):
    """Distributed 2D-sharded orthonormality + coarse-spectrum + Parseval receipt.

    Never materializes a replicated ``(nb, nb)`` Gram matrix, identity matrix,
    or local ``eigvalsh`` input on any rank.  When ``k_weights`` is provided
    (IBZ star multiplicities), runs strictly on ``nk_irr`` rows while
    computing exact full-BZ Parseval ``fh_e2 / fh_tr / act_e2 / act_tr``.
    """
    nk = int(ctilde_2d.shape[0])
    nb_pad = int(ctilde_2d.shape[1])
    chunk = max(1, min(int(k_chunk), nk))
    f_eps_T = f_eps.T
    enk_T = enk_sigma.T
    bw_all = jnp.sqrt(jnp.clip(-f_eps_T, 0.0, None))
    if nb_pad > nb_co:
        bw_all = jnp.pad(bw_all, ((0, 0), (0, nb_pad - nb_co)))

    weighted = k_weights is not None
    kw_dev = (device_put_process_local(
        np.asarray(k_weights, dtype=np.float64).reshape(nk),
        NamedSharding(mesh_xy, P())) if weighted else None)
    chunk_fn = _dist_gram_and_fH_kernel(
        mesh_xy, nb_co, panel_bytes, active_slice, weighted=weighted)
    check_fn = _dist_eval_check_kernel(mesh_xy, nb_co)
    eigh_plan = _linalg_plan("eigh", mesh_xy, n=nb_pad)

    proj_err = f_err = e_err = inv_res = 0.0
    fh_e2 = fh_tr = act_e2 = act_tr = 0.0
    for start in range(0, nk, chunk):
        stop = min(start + chunk, nk)
        c_blk = ctilde_2d[start:stop]
        bw_blk = bw_all[start:stop]
        f_blk = f_eps_T[start:stop]
        e_blk = enk_T[start:stop]
        kw_args = (kw_dev[start:stop],) if weighted else ()
        small_fH, p_e, fe2, ftr, ae2, atr = chunk_fn(c_blk, bw_blk, *kw_args)
        evals_pad, _ = eigh_plan.batched(small_fH)
        fe, ee, ir = check_fn(evals_pad, f_blk, e_blk, f_params_dev)
        vals = [float(v) for v in jax.device_get((p_e, fe, ee, ir, fe2, ftr, ae2, atr))]
        proj_err = max(proj_err, vals[0])
        f_err = max(f_err, vals[1])
        e_err = max(e_err, vals[2])
        inv_res = max(inv_res, vals[3])
        fh_e2 += vals[4]
        fh_tr += vals[5]
        act_e2 += vals[6]
        act_tr += vals[7]
    inv_nk = 1.0 / float(nk_total if nk_total is not None else nk)
    return (proj_err, f_err, e_err, inv_res,
            fh_e2 * inv_nk, fh_tr * inv_nk, act_e2 * inv_nk, act_tr * inv_nk)


def _local_e2_and_r0_trace(operator_R_local):
    """Per-rank ``(||op_R||_F^2, Tr(op_{R=0}))`` helper inside ``shard_map``."""
    out_dtype = operator_R_local.real.dtype
    local_e2 = jnp.sum(
        operator_R_local.real * operator_R_local.real
        + operator_R_local.imag * operator_R_local.imag).astype(out_dtype)
    r0 = operator_R_local[0]
    m_loc, n_loc = int(r0.shape[0]), int(r0.shape[1])
    ix = lax.axis_index("x")
    iy = lax.axis_index("y")
    if m_loc == n_loc:
        local_tr = jnp.where(
            ix == iy,
            jnp.sum(jnp.diag(r0.real)).astype(out_dtype),
            jnp.asarray(0.0, dtype=out_dtype))
    else:
        rows = ix * m_loc + jnp.arange(m_loc, dtype=jnp.int32)
        lo = iy * n_loc
        hi = lo + n_loc
        in_col = (rows >= lo) & (rows < hi)
        cols = jnp.clip(rows - lo, 0, max(n_loc - 1, 0))
        diag_vals = r0[jnp.arange(m_loc, dtype=jnp.int32), cols].real
        local_tr = jnp.sum(jnp.where(in_col, diag_vals, 0.0)).astype(out_dtype)
    return local_e2, local_tr


def _parseval_and_locality_receipt_kernel(mesh_xy: Mesh, *,
                                          has_active: bool = False,
                                          has_locality: bool = False):
    """Fused Parseval (fH_R [+ active_R]) + optional locality receipt in 1 sync."""
    def _build():
        axes = tuple(mesh_xy.axis_names)

        def _local(fh_R_loc, *extra):
            fh_e2_l, fh_tr_l = _local_e2_and_r0_trace(fh_R_loc)
            idx = 0
            if has_active:
                act_e2_l, act_tr_l = _local_e2_and_r0_trace(extra[idx])
                idx += 1
            else:
                act_e2_l = jnp.asarray(0.0, dtype=fh_e2_l.dtype)
                act_tr_l = jnp.asarray(0.0, dtype=fh_tr_l.dtype)
            if has_locality:
                shell = jnp.asarray(extra[idx], dtype=bool)
                norm_sq_r_l = jnp.sum(
                    fh_R_loc.real * fh_R_loc.real + fh_R_loc.imag * fh_R_loc.imag,
                    axis=(1, 2)).astype(fh_e2_l.dtype)
                fh_e2, fh_tr, act_e2, act_tr, norm_sq_r = ordered_psum(
                    (fh_e2_l, fh_tr_l, act_e2_l, act_tr_l, norm_sq_r_l), axes)
                total_sq = jnp.sum(norm_sq_r)
                shell_sq = jnp.sum(jnp.where(shell, norm_sq_r, 0.0))
                shell_max_sq = jnp.max(jnp.where(shell, norm_sq_r, 0.0))
                r0_sq = norm_sq_r[0]
                shell_frac = jnp.where(total_sq > 0.0, jnp.sqrt(shell_sq / total_sq), 0.0)
                shell_max_r0 = jnp.where(r0_sq > 0.0, jnp.sqrt(shell_max_sq / r0_sq), 0.0)
                return fh_e2, fh_tr, act_e2, act_tr, shell_frac, shell_max_r0
            fh_e2, fh_tr, act_e2, act_tr = ordered_psum(
                (fh_e2_l, fh_tr_l, act_e2_l, act_tr_l), axes)
            zero = jnp.asarray(0.0, dtype=fh_e2.dtype)
            return fh_e2, fh_tr, act_e2, act_tr, zero, zero

        in_specs = (P(None, "x", "y"),)
        if has_active:
            in_specs = in_specs + (P(None, "x", "y"),)
        if has_locality:
            in_specs = in_specs + (P(),)
        return jax.jit(shard_map(
            _local, mesh=mesh_xy, in_specs=in_specs,
            out_specs=(P(),) * 6, check_vma=False))

    return _cached(("parseval_locality_receipt", _mesh_key(mesh_xy),
                    bool(has_active), bool(has_locality)), _build)


def _slice_axis1_1k_kernel(mesh_xy: Mesh):
    """Cached 1-k slice along axis 1 of replicated ``(nb, nk)`` energies."""
    def _build():
        rep = NamedSharding(mesh_xy, P())

        @partial(jax.jit, in_shardings=(rep, rep), out_shardings=rep)
        def _sl(arr, k_idx):
            return lax.dynamic_slice_in_dim(arr, k_idx, 1, axis=1)

        return _sl

    return _cached(("slice_ax1_1k", _mesh_key(mesh_xy)), _build)


def _flat_k_ifft_slab_parseval_kernel(mesh_xy: Mesh,
                                      kgrid_co: tuple[int, int, int],
                                      mu_loc_total: int, *,
                                      want_stats: bool = True):
    """Cached row-slab 3D IFFT + exact slab Parseval/locality stats (<= 1*M_R HBM)."""
    kgrid_t = tuple(int(v) for v in kgrid_co)

    def _build():
        sh4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        sh3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        rep_ = NamedSharding(mesh_xy, P())
        axes = tuple(mesh_xy.axis_names)
        local_ifftn = _make_flat_k_ifftn_fast(
            mesh_xy, kgrid_t, P(None, None, None, "x", "y"), norm="backward")

        def _local_slab_stats(op_r_loc, rs_l):
            out_dtype = op_r_loc.real.dtype
            norm_sq_r_l = jnp.sum(
                op_r_loc.real * op_r_loc.real + op_r_loc.imag * op_r_loc.imag,
                axis=(1, 2)).astype(out_dtype)
            e2_l = jnp.sum(norm_sq_r_l).astype(out_dtype)
            r0 = op_r_loc[0]
            s_h, n_loc = int(r0.shape[0]), int(r0.shape[1])
            ix = lax.axis_index("x")
            iy = lax.axis_index("y")
            rows = ix * int(mu_loc_total) + rs_l + jnp.arange(s_h, dtype=jnp.int32)
            lo = iy * n_loc
            hi = lo + n_loc
            in_col = (rows >= lo) & (rows < hi)
            cols = jnp.clip(rows - lo, 0, max(n_loc - 1, 0))
            diag_vals = r0[jnp.arange(s_h, dtype=jnp.int32), cols].real
            tr_l = jnp.sum(jnp.where(in_col, diag_vals, 0.0)).astype(out_dtype)
            return ordered_psum((e2_l, tr_l, norm_sq_r_l), axes)

        _sharded_stats = shard_map(
            _local_slab_stats, mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P()),
            out_specs=(P(), P(), P()), check_vma=False,
        )

        if want_stats:
            @partial(jax.jit, in_shardings=(sh4d, rep_),
                     out_shardings=(sh3d, rep_, rep_, rep_))
            def _run_stats(slab_k_4d, rs_dev):
                op_r_slab = local_ifftn(slab_k_4d[0])
                e2_s, tr_s, norm_s = _sharded_stats(op_r_slab, rs_dev)
                return op_r_slab, e2_s, tr_s, norm_s

            return _run_stats

        @partial(jax.jit, in_shardings=(sh4d,), out_shardings=sh3d)
        def _run_nostats(slab_k_4d):
            return local_ifftn(slab_k_4d[0])

        return _run_nostats

    return _cached(("flat_k_ifft_slab_parseval", _mesh_key(mesh_xy), kgrid_t,
                    int(mu_loc_total), bool(want_stats)), _build)


def _stream_build_R_image_2d(
    ctilde_2d: jax.Array,
    f_eps_work: jax.Array | None,
    kgrid_t: tuple[int, int, int],
    mesh_xy: Mesh,
    nb_co: int,
    rank: int,
    panel_bytes: int,
    *,
    mode: str,
    active_slice: tuple[int, int] | None = None,
    backmap_2d: jax.Array | None = None,
    t_carrier: int | None = None,
    use_ibz: bool = False,
    ibz_unfold=None,
    want_stats: bool = True,
):
    """Class-II 1-``R`` streamed operator builder (``<= 2 * M_R`` GPU HBM, bit-exact to IFFT).

    Step 1: computes 1-``k`` SUMMA ``op_k`` + optional 1-``k`` IBZ symmetry unfold
            into a temporary ``QHostSpill`` (``<= 2 * M_R`` GPU HBM, 1 compile).
    Step 2: streams local row slabs through donated 3D flat-k IFFT into the output
            1-``R`` ``QHostSpill`` while accumulating exact Parseval & locality stats
            (``<= 1 * M_R`` GPU HBM, ``1x`` PCIe, bit-exact to Tier-1 IFFT).
    """
    nk_full = int(kgrid_t[0]) * int(kgrid_t[1]) * int(kgrid_t[2])
    nk_work = int(ctilde_2d.shape[0])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rank_L = int(t_carrier) if (mode == "backmap" and t_carrier is not None) else int(rank)
    rank_R = int(rank)
    flat_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
    sh4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep_ = NamedSharding(mesh_xy, P())
    dtype_np = np.dtype(ctilde_2d.dtype)

    if mode == "fH":
        op_1k_fn = _build_R_image_2d_summa_kernel(
            mesh_xy, kgrid_t, nb_co, rank, panel_bytes, skip_ifft=True)
        left_is_target = False
    elif mode == "active":
        op_1k_fn = _build_R_image_2d_summa_kernel(
            mesh_xy, kgrid_t, nb_co, rank, panel_bytes,
            active_slice=active_slice, skip_ifft=True)
        left_is_target = False
    elif mode == "backmap":
        op_1k_fn = _build_R_image_2d_summa_kernel(
            mesh_xy, kgrid_t, nb_co, rank, panel_bytes,
            only_backmap=True, t_carrier=t_carrier, skip_ifft=True)
        left_is_target = bool(ibz_unfold is not None and ibz_unfold.target_perm is not None)
    else:
        raise ValueError(f"_stream_build_R_image_2d: unknown mode {mode!r}")

    slice_c = _slice_axis0_1r_kernel(mesh_xy, P(None, "x", "y"))
    slice_f = _slice_axis1_1k_kernel(mesh_xy) if f_eps_work is not None else None
    op_k_spill = allocate_q_host_spill(
        (nk_full, rank_L, rank_R), dtype_np, flat_xy, preallocate=True)
    op_R_spill = None
    try:
        if use_ibz and ibz_unfold is not None:
            from isdf.galerkin import unfold_galerkin_operator
            ns = int(ibz_unfold.nspinor)
            star_of: list[list[int]] = [[] for _ in range(nk_work)]
            for kf in range(nk_full):
                star_of[int(ibz_unfold.irr_idx[kf])].append(kf)
            sym0_is_id = (
                not np.any(ibz_unfold.node_L[0])
                and np.array_equal(ibz_unfold.node_perm[0], np.arange(ibz_unfold.n_nodes))
                and (not left_is_target
                     or (ibz_unfold.target_L is not None
                         and not np.any(ibz_unfold.target_L[0])
                         and ibz_unfold.target_perm is not None
                         and np.array_equal(
                             ibz_unfold.target_perm[0],
                             np.arange(ibz_unfold.n_targets))))
            )
            eye_ns = np.eye(ns, dtype=np.complex128)
            for k_irr in range(nk_work):
                k_dev = device_put_process_local(np.int32(k_irr), rep_)
                c_1k = slice_c(ctilde_2d, k_dev)
                if mode == "fH":
                    f_1k = slice_f(f_eps_work, k_dev)
                    op_irr_1k = op_1k_fn(c_1k, f_1k)
                    f_1k.delete()
                elif mode == "active":
                    op_irr_1k = op_1k_fn(c_1k)
                else:
                    f_1k = slice_f(f_eps_work, k_dev)
                    b_1k = slice_c(backmap_2d, k_dev)
                    op_irr_1k = op_1k_fn(c_1k, f_1k, b_1k)
                    f_1k.delete()
                    b_1k.delete()
                c_1k.delete()
                try:
                    for kf in star_of[k_irr]:
                        is_id_row = (
                            sym0_is_id
                            and int(ibz_unfold.sym_idx[kf]) == 0
                            and np.allclose(
                                ibz_unfold.spin_action_full[kf], eye_ns, atol=1e-14)
                        )
                        if is_id_row:
                            write_q_host_slice(op_k_spill, kf, op_irr_1k, delete=False)
                        else:
                            op_u = unfold_galerkin_operator(
                                op_irr_1k, ibz_unfold, mesh_xy,
                                left_is_target=left_is_target,
                                k_rows=(kf,), irr_row=k_irr)
                            write_q_host_slice(op_k_spill, kf, op_u, delete=True)
                finally:
                    if isinstance(op_irr_1k, jax.Array) and not op_irr_1k.is_deleted():
                        op_irr_1k.delete()
        else:
            for kf in range(nk_full):
                k_dev = device_put_process_local(np.int32(kf), rep_)
                c_1k = slice_c(ctilde_2d, k_dev)
                if mode == "fH":
                    f_1k = slice_f(f_eps_work, k_dev)
                    op_1k = op_1k_fn(c_1k, f_1k)
                    f_1k.delete()
                elif mode == "active":
                    op_1k = op_1k_fn(c_1k)
                else:
                    f_1k = slice_f(f_eps_work, k_dev)
                    b_1k = slice_c(backmap_2d, k_dev)
                    op_1k = op_1k_fn(c_1k, f_1k, b_1k)
                    f_1k.delete()
                    b_1k.delete()
                c_1k.delete()
                write_q_host_slice(op_k_spill, kf, op_1k, delete=True)

        # Step 2: row-slabbed donated 3D IFFT into op_R_spill (1x PCIe, <= 1*M_R HBM).
        mu_loc = rank_L // px
        nu_loc = rank_R // py
        m_r_bytes = max(1, mu_loc * nu_loc * int(dtype_np.itemsize))
        row_all_k_bytes = max(1, nk_full * nu_loc * int(dtype_np.itemsize))
        slab_cap = min(max(m_r_bytes, 16 << 20), 256 << 20)
        slab_rows = max(1, min(mu_loc, slab_cap // row_all_k_bytes))
        op_R_spill = allocate_q_host_spill(
            (nk_full, rank_L, rank_R), dtype_np, flat_xy, preallocate=True)
        ifft_slab_fn = _flat_k_ifft_slab_parseval_kernel(
            mesh_xy, kgrid_t, mu_loc, want_stats=want_stats)
        e2_tot = 0.0
        tr_tot = 0.0
        norm_sq_r = np.zeros((nk_full,), dtype=np.float64)
        for rs in range(0, mu_loc, slab_rows):
            s_h = min(slab_rows, mu_loc - rs)
            is_last = (rs + s_h >= mu_loc)
            slab_k_4d = stream_q_host_row_slab_4d(
                op_k_spill, rs, s_h, sh4d, consume=is_last)
            try:
                if want_stats:
                    rs_dev = device_put_process_local(np.int32(rs), rep_)
                    slab_r, e2_s, tr_s, norm_s = ifft_slab_fn(slab_k_4d, rs_dev)
                    e2_h, tr_h, norm_h = jax.device_get((e2_s, tr_s, norm_s))
                    e2_tot += float(e2_h)
                    tr_tot += float(tr_h)
                    norm_sq_r += np.asarray(norm_h, dtype=np.float64)
                else:
                    slab_r = ifft_slab_fn(slab_k_4d)
            finally:
                if isinstance(slab_k_4d, jax.Array) and not slab_k_4d.is_deleted():
                    slab_k_4d.delete()
            write_q_host_subtile(
                op_R_spill, slab_r, rs=rs, rlo=0, rhi=s_h,
                cs=0, clo=0, chi=nu_loc, q0=0, delete=True)
        return op_R_spill, e2_tot, tr_tot, norm_sq_r
    except BaseException:
        if op_R_spill is not None:
            release_host_spill(op_R_spill)
        raise
    finally:
        release_host_spill(op_k_spill)


def build_fH_R(ctilde: jax.Array, enk_sigma: jax.Array,
               kgrid_co: tuple[int, int, int], mesh_xy: Mesh,
               *, a_band_index: int | None = None,
               active_band_range: tuple[int, int] | None = None,
               log_fn=None, quality_record_fn=None, backmap=None,
               keep_active_on_device: bool | None = None,
               use_2d_summa: bool | None = None,
               ibz_unfold=None,
               stream_r: bool | None = None):
    """f-transformed Hamiltonian in real-space lattice representation.

    Math (htransform paper):
        fH_k  = -Σ_n |sqrt(-f(ε_n,k))|² ctilde_n,k ctilde_n,k^H
              = Σ_n f(ε_n,k) ctilde_n,k ctilde_n,k^H
        fH_R  = (1/N_k) Σ_k e^{+2πi k·R} fH_k                          # IFFT
    where f(ε) is the smooth bandwidth-bound transform from
    ``f_transform_eigs`` (≤0 for ε<shift, =0 for ε≥shift). For any q,
    fH_q = Herm[Σ_R e^{-2πi q·R} fH_R] recovers the rank-α-basis Hamiltonian
    whose eigenvalues are f(ε_n,q) and whose eigenvectors are c_n,q,
    enabling both bandstructure interpolation (eigvalsh + newton_inv on
    eigvals) and wfn recovery (eigh, then ψ_n,q(r_μ) = Σ_α c_n,q[α]·B[α,s,μ]).

    The paper/archive use the conjugate sign pair.  Because every ``fH_k`` is
    Hermitian and both implementations Hermitize the reconstructed matrix,
    the two spellings are exactly equivalent; keeping the signs here aligned
    with the actual IFFT prevents a documentation-only convention mismatch.

    Args:
        ctilde:    (nk_co, nb, rank) Galerkin coefficients in the rank-α basis.
                   The rank axis is consumed as paired ``'x'``/``'y'`` views
                   (or 2D ``P(None,'x','y')`` SUMMA at large band counts);
                   callers may pass either view or a replicated array.
        enk_sigma: (nb, nk_co) DFT band energies in Ry.
        kgrid_co:  (nkx, nky, nkz) coarse uniform k-grid.
        mesh_xy:   ('x','y') device mesh.
        a_band_index: optional band index whose bandwidth sets ``a``;
                   defaults to top of the htransform window (nb-1).
        active_band_range: if set, also build the Fourier-interpolated
                   character operator from this half-open compact-row range.
                   This is the corrected-QP/DFT-guard selector; it uses the
                   same compact gauge and canonical flat-k transform as fH.
        log_fn:    optional logger.
        quality_record_fn: optional callback receiving the shared
                   row-isometry and real-space-locality receipt.  The
                   reduction preserves the matrix sharding and transfers only
                   scalars to the host.
        backmap:   optional ``(nk, nb, t_carrier)`` states at the back-map
                   targets (``NodalInterp.target_values``); the same program
                   then also returns the back-map image
                   ``L_R = IFFT[Phi^T (-f) C^H]`` ``(nk, t_carrier, rank)``
                   on ``P(None, 'x', 'y')`` as a fifth value.
        keep_active_on_device: optional override for gating ``active_R`` host
                   spill.  ``None`` (default) keeps ``active_R`` on device and
                   fuses the ``fH_R`` + ``active_R`` flat-k IFFT whenever
                   ``2 * op_bytes < 0.25 * room`` and ``backmap is None``;
                   otherwise spills ``active_R`` to host.
        use_2d_summa: optional override for 2D ``P(None,'x','y')`` SUMMA
                   ``panel_matmul`` contraction + distributed receipt.
                   ``None`` auto-enables when 1D ``ctilde`` exceeds 256 MiB/rank.

    Returns:
        fH_R:    (nk_co, rank, rank), sharded P(None, 'x', 'y') (lattice-R index).
        params:  (a_f, n_f, shift) — for ``newton_inv`` on the eigvals of fH_q.
        f_eps:   (nb, nk_co) f-transformed eigenvalues, replicated.
        active_R_handle: on-device ``jax.Array`` ``P(None,'x','y')`` when
                   room permits fusing, else process-local host spill of the
                   active-character operator, or None.
    """
    if log_fn is None:
        log_fn = lambda *a, **kw: None

    from lxkit import memory
    from common.gpu_utils import shared_device_room
    from runtime.tiles import tile_units

    rep_ = NamedSharding(mesh_xy, P())
    enk_dev = (
        enk_sigma
        if (isinstance(enk_sigma, jax.Array)
            and getattr(enk_sigma, "sharding", None) == rep_)
        else device_put_process_local(np.asarray(enk_sigma, dtype=np.float64), rep_))
    a_f, n_f, shift = _f_params_from_energies(
        enk_sigma, top_band_index=int(enk_sigma.shape[0]) - 1,
        a_band_index=a_band_index)
    f_eps = fun(a_f, n_f, shift, enk_dev)
    log_fn(f"  f-transform: a={a_f * RYD_TO_EV:.5f} eV, n={n_f:.2f}, "
           f"shift={shift * RYD_TO_EV:.5f} eV"
           + (f" (a from band {a_band_index})" if a_band_index is not None else ""))
    kgrid_t = tuple(int(v) for v in kgrid_co)
    nk_full = int(kgrid_t[0]) * int(kgrid_t[1]) * int(kgrid_t[2])
    nk_in, nb_co, _rank = (int(v) for v in ctilde.shape)
    del use_2d_summa  # Unified 2D SUMMA P(None,'x','y') path serves all meshes/sizes.
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = int(mesh_xy.size)

    # Determine whether to contract fH_k / active_k / L_k + ortho receipt strictly on IBZ.
    use_ibz = False
    if (ibz_unfold is not None
            and int(ibz_unfold.nk_tot) == nk_full
            and 0 < int(ibz_unfold.nk_irr) < nk_full):
        if nk_in == int(ibz_unfold.nk_irr):
            use_ibz = True
        elif nk_in == nk_full:
            # Verify energies are star-invariant before slicing IBZ parents.
            enk_h = np.asarray(jax.device_get(enk_dev), dtype=np.float64)
            parent_full = ibz_unfold.kirr_fullids[ibz_unfold.irr_idx]
            if (enk_h.shape[1] == nk_full
                    and float(np.max(np.abs(enk_h - enk_h[:, parent_full]))) <= 1.0e-10):
                use_ibz = True
    nk_work = int(ibz_unfold.nk_irr) if use_ibz else nk_in
    if use_ibz:
        kirr_dev = device_put_process_local(ibz_unfold.kirr_fullids, rep_)
        if int(enk_dev.shape[1]) == nk_full:
            enk_work = jnp.take(enk_dev, kirr_dev, axis=1)
            f_eps_work = jnp.take(f_eps, kirr_dev, axis=1)
        else:
            enk_work = enk_dev
            f_eps_work = f_eps
        if nk_in == nk_full:
            c_sh = getattr(ctilde, "sharding", None)
            c_spec = c_sh.spec if isinstance(c_sh, NamedSharding) else P()
            ctilde_work = _take_axis_sharded_kernel(mesh_xy, c_spec, 0)(ctilde, kirr_dev)
        else:
            ctilde_work = ctilde
        if backmap is not None and int(backmap.shape[0]) == nk_full:
            b_sh = getattr(backmap, "sharding", None)
            b_spec = b_sh.spec if isinstance(b_sh, NamedSharding) else P()
            backmap_work = _take_axis_sharded_kernel(mesh_xy, b_spec, 0)(backmap, kirr_dev)
        else:
            backmap_work = backmap
        k_weights = ibz_unfold.star_weights
    else:
        enk_work = enk_dev
        f_eps_work = f_eps
        ctilde_work = ctilde
        backmap_work = backmap
        k_weights = None
    nk_co = nk_full

    if active_band_range is not None:
        active_start, active_stop = map(int, active_band_range)
        if not (0 <= active_start < active_stop <= nb_co):
            raise ValueError(
                "build_fH_R: active_band_range="
                f"[{active_start},{active_stop}) must lie inside [0, "
                f"{nb_co}).")
        if active_stop - active_start >= nb_co:
            raise ValueError(
                "build_fH_R: the active range covers every fitted state; "
                "use the ordinary full-H energy ordering because no DFT "
                "guard boundary exists.")
    else:
        active_start = active_stop = 0

    _stage = (f"htransform R images ({nk_co} x {_rank}^2"
              + ("" if backmap is None else
                 f" + {int(backmap.shape[2])} x {_rank} back-map") + ")")
    _room = shared_device_room(_stage)
    _room_val = int(_room) if isinstance(_room, (int, np.integer)) else 0
    op_bytes_per_rank = (
        float(nk_co) * float(_rank) * float(_rank) * 16.0 / max(ranks, 1))
    t_car_est = None if backmap_work is None else int(backmap_work.shape[2])
    extra_op_est = (1.0 + (float(t_car_est) / max(float(_rank), 1.0)
                           if t_car_est is not None else 0.0))
    ws_est_per_rank = (
        2.0 * float(nk_co) * float(_rank) * float(_rank + (t_car_est or 0))
        / max(ranks, 1))
    tier1_residency = op_bytes_per_rank * extra_op_est + ws_est_per_rank
    tier1_unfold_peak = (
        (2.0 + (float(nk_work) / max(float(nk_co), 1.0) if use_ibz else 0.0))
        * op_bytes_per_rank * extra_op_est)
    can_stream_r = (
        nk_co > 1
        and _rank % px == 0 and _rank % py == 0
        and (t_car_est is None or t_car_est % px == 0)
    )
    if stream_r is None:
        use_stream_r = (
            can_stream_r and _room_val > 0
            and (tier1_residency > 0.25 * float(_room_val)
                 or tier1_unfold_peak > 0.70 * float(_room_val))
        )
    else:
        use_stream_r = bool(stream_r) and can_stream_r
    if active_band_range is not None:
        if use_stream_r:
            keep_on_dev = False
        elif keep_active_on_device is None:
            keep_on_dev = (
                backmap is None
                and _room_val > 0
                and 2.0 * op_bytes_per_rank < 0.25 * float(_room_val))
        else:
            keep_on_dev = bool(keep_active_on_device) and (backmap is None)
    else:
        keep_on_dev = False

    def _rel_err(e2_r, tr_r, e2_expected, tr_expected):
        e2_r, tr_r = float(e2_r), float(tr_r)
        e_rel = (abs(e2_r - e2_expected) / e2_expected
                 if e2_expected > 0.0 else abs(e2_r))
        tr_rel = (abs(tr_r - tr_expected) / abs(tr_expected)
                  if abs(tr_expected) > 0.0 else abs(tr_r))
        return max(e_rel, tr_rel)

    def _parseval_rel(op_R, e2_expected, tr_expected):
        e2_r, tr_r = jax.device_get(
            _parseval_and_locality_receipt_kernel(mesh_xy)(op_R)[:2])
        return _rel_err(e2_r, tr_r, e2_expected, tr_expected)

    f_params_dev = device_put_process_local(
        np.array([a_f, n_f, shift], dtype=np.float64), rep_)
    active_slice_arg = ((active_start, active_stop)
                        if active_band_range is not None else None)
    state_k_chunk = min(nk_work, int(tile_units(max(1, nb_co * nb_co * 16), nk_work)))
    panel_bytes = _summa_panel_bytes(_room_val)

    nb_pad = -(-nb_co // px) * px
    rank_pad = -(-_rank // py) * py
    ctilde_2d = _pad_and_reshard_2d_kernel(mesh_xy, nb_pad, rank_pad)(ctilde_work)
    log_fn(
        f"  [route] Galerkin coefficient carrier: 2D SUMMA P(None,'x','y') "
        f"({nk_work}" + (f"/{nk_co} IBZ" if use_ibz else "")
        + f" x {nb_pad} x {rank_pad}); O(1/P) band+rank sharding")

    (_projection_defect, f_recovery_error, energy_recovery_error,
     inverse_residual, _fh_e2_k, _fh_tr_k, _act_e2_k, _act_tr_k) = (
        _state_and_ortho_receipt_distributed(
            ctilde_2d, f_eps_work, enk_work, f_params_dev, mesh_xy, nb_co,
            k_chunk=max(1, min(nk_work, state_k_chunk)),
            panel_bytes=panel_bytes, active_slice=active_slice_arg,
            k_weights=k_weights, nk_total=nk_co))
    log_fn(
        "  [receipt] coefficient orthonormality over "
        + (f"{nk_work} IBZ (all {nk_co})" if use_ibz else f"all {nk_co}")
        + f" coarse k: max|C Cᴴ − I|={_projection_defect:.3e}")

    L_R = None
    active_R_handle = None
    active_fft_rel = 0.0
    _quality_t0 = None
    _outer_shell = outer_r_shell_mask(kgrid_co) if quality_record_fn is not None else None

    if use_stream_r:
        m_r_per_rank = op_bytes_per_rank / max(float(nk_co), 1.0)
        log_fn(
            "  [route] Class-II 1-R streamed build_fH_R -> QHostSpill "
            f"(<= 2 x {m_r_per_rank / 1e6:.1f} MB/rank GPU HBM; "
            f"Tier-1 residency {tier1_residency / 1e9:.2f} GB, "
            f"unfold peak {tier1_unfold_peak / 1e9:.2f} GB vs "
            f"room {_room_val / 1e9:.2f} GB)")
        memory.admit(_stage, (("face", memory.Price(
            operands=memory.Term(0.0, 2.0 * m_r_per_rank * ranks,
                                 f"{_stage} Class-II 1-R streamed"),
            ranks=ranks, label=_stage)),), _room_val)
        if active_band_range is not None:
            active_R_handle, act_e2_r, act_tr_r, _ = _stream_build_R_image_2d(
                ctilde_2d, None, kgrid_t, mesh_xy, nb_co, _rank, panel_bytes,
                mode="active", active_slice=(active_start, active_stop),
                use_ibz=use_ibz, ibz_unfold=ibz_unfold, want_stats=True)
            active_fft_rel = _rel_err(act_e2_r, act_tr_r, _act_e2_k, _act_tr_k)
        if quality_record_fn is not None:
            from time import perf_counter as _quality_clock
            _quality_t0 = _quality_clock()
        fH_R, fh_e2_r, fh_tr_r, _norm_sq_r = _stream_build_R_image_2d(
            ctilde_2d, f_eps_work, kgrid_t, mesh_xy, nb_co, _rank, panel_bytes,
            mode="fH", use_ibz=use_ibz, ibz_unfold=ibz_unfold, want_stats=True)
        fft_rel = _rel_err(fh_e2_r, fh_tr_r, _fh_e2_k, _fh_tr_k)
        if _outer_shell is not None:
            total_sq = float(np.sum(_norm_sq_r))
            shell_sq = float(np.sum(_norm_sq_r[_outer_shell]))
            shell_max_sq = float(np.max(_norm_sq_r[_outer_shell])) if np.any(_outer_shell) else 0.0
            r0_sq = float(_norm_sq_r[0])
            _shell_fraction = float(np.sqrt(shell_sq / total_sq)) if total_sq > 0.0 else 0.0
            _shell_max_over_r0 = float(np.sqrt(shell_max_sq / r0_sq)) if r0_sq > 0.0 else 0.0
        else:
            _shell_fraction = _shell_max_over_r0 = 0.0
        if backmap_work is not None:
            t_car = int(backmap_work.shape[2])
            t_pad = -(-t_car // py) * py
            bm_2d = _pad_and_reshard_2d_kernel(mesh_xy, nb_pad, t_pad)(backmap_work)
            L_R, _, _, _ = _stream_build_R_image_2d(
                ctilde_2d, f_eps_work, kgrid_t, mesh_xy, nb_co, _rank, panel_bytes,
                mode="backmap", backmap_2d=bm_2d, t_carrier=t_car,
                use_ibz=use_ibz, ibz_unfold=ibz_unfold, want_stats=False)
            if isinstance(bm_2d, jax.Array) and not bm_2d.is_deleted():
                bm_2d.delete()
            del bm_2d
    elif active_band_range is not None and keep_on_dev:
        log_fn(
            "  [route] dual dense operators: keeping active_R on device "
            f"(2 x {op_bytes_per_rank / 1e6:.1f} MB < 25% of room); "
            "fused fH_R + active_R IFFT and single path pass")
        analytic_total = (2.0 * op_bytes_per_rank * 2.5) * ranks
        fused_fn = _build_R_image_2d_summa_kernel(
            mesh_xy, kgrid_t, nb_co, _rank, panel_bytes,
            active_slice=(active_start, active_stop), fused_fh_active=True,
            skip_ifft=use_ibz)
        memory.admit(_stage, (("face", memory.Price(
            operands=memory.Term(0.0, analytic_total,
                                 f"{_stage} fused fH+active 2D SUMMA"),
            ranks=ranks, label=_stage)),), _room_val)
        fH_out, act_out = fused_fn(ctilde_2d, f_eps_work)
        if use_ibz:
            from isdf.galerkin import unfold_galerkin_operator
            ifft_one = _flat_k_ifft_2d_kernel(mesh_xy, kgrid_t, paired=False)
            fh_full = unfold_galerkin_operator(fH_out, ibz_unfold, mesh_xy, left_is_target=False)
            del fH_out
            fH_R = ifft_one(fh_full)
            del fh_full
            act_full = unfold_galerkin_operator(act_out, ibz_unfold, mesh_xy, left_is_target=False)
            del act_out
            active_R_handle = ifft_one(act_full)
            del act_full
        else:
            fH_R, active_R_handle = fH_out, act_out
        if quality_record_fn is not None:
            from time import perf_counter as _quality_clock
            _quality_t0 = _quality_clock()
        receipt_args = (fH_R, active_R_handle) + (
            (jnp.asarray(_outer_shell),) if _outer_shell is not None else ())
        fh_e2_r, fh_tr_r, act_e2_r, act_tr_r, _shell_fraction, _shell_max_over_r0 = (
            float(v) for v in jax.device_get(
                _parseval_and_locality_receipt_kernel(
                    mesh_xy, has_active=True,
                    has_locality=_outer_shell is not None)(*receipt_args)))
        fft_rel = _rel_err(fh_e2_r, fh_tr_r, _fh_e2_k, _fh_tr_k)
        active_fft_rel = _rel_err(act_e2_r, act_tr_r, _act_e2_k, _act_tr_k)
    else:
        if active_band_range is not None:
            act_out = _build_R_image_2d_summa_kernel(
                mesh_xy, kgrid_t, nb_co, _rank, panel_bytes,
                active_slice=(active_start, active_stop),
                skip_ifft=use_ibz)(ctilde_2d)
            if use_ibz:
                from isdf.galerkin import unfold_galerkin_operator
                act_full = unfold_galerkin_operator(act_out, ibz_unfold, mesh_xy, left_is_target=False)
                del act_out
                active_R = _flat_k_ifft_2d_kernel(mesh_xy, kgrid_t, paired=False)(act_full)
                del act_full
            else:
                active_R = act_out
            active_fft_rel = _parseval_rel(active_R, _act_e2_k, _act_tr_k)
            log_fn(
                "  [route] dual dense operators: process-local active_R host "
                "spill; fH eigenspaces and active character evaluated in "
                "separate path passes")
            active_R_handle = spill_to_host(active_R)
            del active_R

        extra_op = (1.0 + (float(backmap_work.shape[2]) / max(float(_rank), 1.0)
                           if backmap_work is not None else 0.0))
        analytic_per_rank = 2.5 * extra_op * op_bytes_per_rank
        t_car = None if backmap_work is None else int(backmap_work.shape[2])
        if backmap_work is not None:
            t_pad = -(-t_car // py) * py
            bm_2d = _pad_and_reshard_2d_kernel(mesh_xy, nb_pad, t_pad)(backmap_work)
            operands_2d = (ctilde_2d, f_eps_work, bm_2d)
        else:
            operands_2d = (ctilde_2d, f_eps_work)
        fh_fn = _build_R_image_2d_summa_kernel(
            mesh_xy, kgrid_t, nb_co, _rank, panel_bytes,
            has_backmap=backmap_work is not None, t_carrier=t_car,
            skip_ifft=use_ibz)
        memory.admit(_stage, (("face", memory.Price(
            operands=memory.Term(0.0, analytic_per_rank * ranks,
                                 f"{_stage} 2D SUMMA"),
            ranks=ranks, label=_stage)),), _room_val)
        fh_res = fh_fn(*operands_2d)
        del operands_2d
        if use_ibz:
            from isdf.galerkin import unfold_galerkin_operator
            ifft_one = _flat_k_ifft_2d_kernel(mesh_xy, kgrid_t, paired=False)
            if backmap_work is not None:
                fh_irr, L_irr = fh_res
                fh_full = unfold_galerkin_operator(fh_irr, ibz_unfold, mesh_xy, left_is_target=False)
                del fh_irr
                fH_R = ifft_one(fh_full)
                del fh_full
                L_full = unfold_galerkin_operator(
                    L_irr, ibz_unfold, mesh_xy,
                    left_is_target=(ibz_unfold.target_perm is not None))
                del L_irr
                L_R = ifft_one(L_full)
                del L_full
            else:
                fh_full = unfold_galerkin_operator(fh_res, ibz_unfold, mesh_xy, left_is_target=False)
                del fh_res
                fH_R = ifft_one(fh_full)
                del fh_full
        else:
            if backmap_work is not None:
                fH_R, L_R = fh_res
            else:
                fH_R = fh_res
        if quality_record_fn is not None:
            from time import perf_counter as _quality_clock
            _quality_t0 = _quality_clock()
        receipt_args = (fH_R,) + (
            (jnp.asarray(_outer_shell),) if _outer_shell is not None else ())
        fh_e2_r, fh_tr_r, _, _, _shell_fraction, _shell_max_over_r0 = (
            float(v) for v in jax.device_get(
                _parseval_and_locality_receipt_kernel(
                    mesh_xy, has_active=False,
                    has_locality=_outer_shell is not None)(*receipt_args)))
        fft_rel = _rel_err(fh_e2_r, fh_tr_r, _fh_e2_k, _fh_tr_k)

    del ctilde_2d
    log_fn(
        f"  [receipt] all-{nk_co}-coarse-k Parseval energy+DC FFT receipt "
        f"relative residual={fft_rel:.3e} "
        f"(limit {FLAT_K_FFT_VALUE_RTOL:.1e})")
    if not np.isfinite(fft_rel) or fft_rel > FLAT_K_FFT_VALUE_RTOL:
        raise ValueError(
            "build_fH_R: canonical flat-k FFT Parseval receipt violated the "
            f"registered value-level contract: relative residual "
            f"{fft_rel:.6e} exceeds {FLAT_K_FFT_VALUE_RTOL:.1e}.  "
            "The forward/inverse pair must preserve every coarse-k fH tile; "
            "do not publish or interpolate this Hamiltonian.")
    if active_band_range is not None:
        log_fn(
            "  [receipt] active-character P_A from compact rows "
            f"[{active_start},{active_stop}) "
            f"({active_stop - active_start} state(s)): "
            f"Parseval energy+DC FFT receipt relative residual="
            f"{active_fft_rel:.3e} (limit {FLAT_K_FFT_VALUE_RTOL:.1e}); "
            "P_A(k) is positive by construction, off-grid P_A(q) is "
            "unclipped")
        if (not np.isfinite(active_fft_rel)
                or active_fft_rel > FLAT_K_FFT_VALUE_RTOL):
            raise ValueError(
                "build_fH_R: active-character canonical flat-k FFT "
                f"Parseval residual {active_fft_rel:.6e} exceeds "
                f"{FLAT_K_FFT_VALUE_RTOL:.1e}; do not select or publish "
                "an active returned subspace.")
    log_fn(
        f"  [receipt] all-coarse transformed spectrum: "
        f"max|eig(-A A^H)-f(eps)|={f_recovery_error:.3e} Ry; "
        f"max recovered-energy residual="
        f"{energy_recovery_error:.3e} Ry; Newton residual="
        f"{inverse_residual:.3e} Ry")
    require_newton_converged(
        inverse_residual, where="build_fH_R all-coarse recovery")
    if quality_record_fn is not None:
        from time import perf_counter as _quality_clock
        quality_record_fn({
            "row_isometry_max": _projection_defect,
            "outer_shell_l2_fraction": _shell_fraction,
            "outer_shell_max_over_r0": _shell_max_over_r0,
            "outer_shell_vectors": int(np.count_nonzero(_outer_shell)),
            "r_vectors": int(_outer_shell.size),
            "locality_wall_seconds": float(_quality_clock() - _quality_t0),
        })
    if backmap is not None:
        return (fH_R, (a_f, n_f, shift), f_eps, active_R_handle, L_R)
    return (fH_R, (a_f, n_f, shift), f_eps, active_R_handle)


NEWTON_RESIDUAL_MAX = 1.0e-12


def _newton_inv_masked(a, n, shift, y: jax.Array,
                       mask: jax.Array | None = None,
                       max_iter: int = 50) -> tuple[jax.Array, jax.Array]:
    """Rank-local traceable Newton inverse with optional boolean validity mask."""
    dxmax = a / 2.0
    x0 = y + shift  # Fortran initial guess: x = y + s

    residual0 = fun(a, n, shift, x0) - y
    if mask is not None:
        residual0 = jnp.where(mask, residual0, 0.0)

    def cond_fun(carry):
        iteration, _x_curr, residual = carry
        return jnp.logical_and(
            iteration < max_iter,
            jnp.max(jnp.abs(residual)) > NEWTON_RESIDUAL_MAX)

    def body_fun(carry):
        iteration, x_curr, residual = carry
        df_val = dfun(a, n, shift, x_curr)
        dx = jnp.where(df_val != 0.0, -residual / df_val, 0.0)
        dx = jnp.clip(dx, -dxmax, dxmax)
        x_next = x_curr + dx
        residual_next = fun(a, n, shift, x_next) - y
        if mask is not None:
            residual_next = jnp.where(mask, residual_next, 0.0)
        return iteration + 1, x_next, residual_next

    _iteration, x, residual = lax.while_loop(
        cond_fun, body_fun, (jnp.asarray(0), x0, residual0))
    return x, jnp.max(jnp.abs(residual))


def newton_inv(a: float, n: float, shift: float, y: jax.Array,
               max_iter: int = 50) -> tuple[jax.Array, jax.Array]:
    """Invert ``f`` and return ``(x, max|f(x)-y|)``.

    The global 1e-12 early stop, 50-step cap, ``a/2`` step clip and exact
    ``df != 0`` condition are the archived implementation's convergence
    contract.  ``y`` may have any shape: one array-valued ``lax.while_loop``
    owns the inverse for every caller, and the global max residual is returned
    so each caller can refuse at its existing host seam.
    """
    return _newton_inv_masked(a, n, shift, y, mask=None, max_iter=max_iter)


def require_newton_converged(residual: float, *, where: str) -> None:
    """Host refusal shared by the two htransform consumers."""
    if not np.isfinite(residual) or residual > NEWTON_RESIDUAL_MAX:
        raise ValueError(
            f"{where}: f-transform Newton inverse did not converge: "
            f"max|f(x)-y|={residual:.6e} Ry exceeds the archived "
            f"{NEWTON_RESIDUAL_MAX:.1e}-Ry residual cap after 50 steps")


def band_window(params, guard_bands: int, log=print) -> tuple[int, int]:
    """The bands htransform returns and the bands it fits.

    Returned: nval + ncond, the input file's band request (resolved by
    :func:`gw.gw_config.resolve_band_request`, so ``number_bands_protected``
    works too).  Fitted: that plus ``--guard-bands`` above it.  The BSE's
    band-interpolation keys ``number_cond_bands_coarse`` and
    ``number_val_bands_coarse`` set the BSE's window, not this one, so an
    input file shared with the BSE runs here unchanged.
    """
    n_return = int(params["nval"]) + int(params["ncond"])
    bse_keys = [k for k in ("number_cond_bands_coarse", "number_val_bands_coarse")
                if str(params.get(k, "") or "").strip()]
    if bse_keys:
        log(f"  {', '.join(bse_keys)}: BSE key(s), not read here; htransform fits "
            f"nval + ncond + {guard_bands} guard bands = {n_return + guard_bands}")
    return n_return, n_return + int(guard_bands)


def load_wfns_and_enk_for_sigma(wfn, sym, nval: int, ncond: int, nband: int):
    nelec = int(wfn.nelec)
    nsigmarange = (int(nelec - nval), int(nelec + ncond))
    enk_sigma, _ = get_enk_bandrange(wfn, sym, nsigmarange, nsigmarange)
    return nsigmarange, np.ascontiguousarray(np.asarray(enk_sigma, dtype=np.float64).T)


def qp_window_energies(eqp_path: str, sym, band_window: tuple[int, int],
                       enk_dft, nelec: int) -> jax.Array:
    """QP energies on the htransform window, scissored above the eqp file.

    Inside the bands the eqp file covers, the energies are its QP energies
    (:func:`file_io.restart_bundle.read_eqp_energies`).  When the window
    reaches above the file's top band ``b_qp``, the bands ``[b_qp, end)``
    keep their DFT energies plus one rigid conduction scissor,

        E_n(k) = E_DFT,n(k) + Δ_c,   Δ_c = <E_QP − E_DFT> over the file's
                                           conduction bands [nelec, b_qp),

    the k-weighted mean of :func:`gw.scissor.fit_scissor` with
    ``conduction_rigid_mean`` (the law the SC loop applies to its sum-band
    tail), logged at INFO.  Without it the window would mix QP levels below
    ``b_qp`` with unshifted DFT levels above it.

    Parameters
    ----------
    eqp_path : str
        BerkeleyGW-format eqp file (eV).
    sym : SymMaps
        The deck WFN's symmetry tables (full-BZ placement of the file).
    band_window : (int, int)
        Absolute half-open band window of the htransform fit.
    enk_dft : array, (nb, nk_full), Ry
        DFT energies of ``band_window`` on the full BZ.
    nelec : int
        Number of occupied bands; the scissor is fitted on the corrected
        bands at and above it.

    Returns
    -------
    jax.Array, (nb, nk_full), Ry
    """
    from file_io.restart_bundle import read_bgw_eqp

    start, end = int(band_window[0]), int(band_window[1])
    _kpts, _e_dft, e_qp, band_offset = read_bgw_eqp(eqp_path)
    qp_stop = int(band_offset) + int(e_qp.shape[1])
    if end <= qp_stop:
        return read_eqp_energies(eqp_path, sym, band_window)
    name = os.path.basename(eqp_path)
    if qp_stop <= max(start, int(nelec)):
        raise ValueError(
            f"{name} ends at band {qp_stop}, below the first conduction band "
            f"{int(nelec)}; a scissor for the window [{start}, {end}) needs "
            "QP-corrected conduction bands.")
    corrected = np.asarray(read_eqp_energies(eqp_path, sym, (start, qp_stop)))
    return jnp.asarray(scissor_above_qp(enk_dft, corrected, start=start,
                                        nelec=nelec, name=name))


def scissor_above_qp(enk_dft, corrected, *, start: int, nelec: int,
                     name: str, k_weights=None) -> np.ndarray:
    """``enk_dft`` (nb, nk) Ry with its first rows replaced by ``corrected``
    (the QP energies of bands ``[start, start + len(corrected))``) and the rows
    above shifted by the k-weighted mean QP-DFT shift of the corrected conduction
    bands, logged as one ``[QP scissor]`` line.  Shared by ``--eqp-file``
    (:func:`qp_window_energies`) and ``--qp-rotations``
    (:func:`resolve_qp_hamiltonian_state`)."""
    from gw.scissor import fit_scissor

    dft = np.asarray(enk_dft, dtype=np.float64)
    corrected = np.asarray(corrected, dtype=np.float64)
    n_corr, nk = corrected.shape
    qp_stop, end = start + n_corr, start + dft.shape[0]
    first_c = max(int(nelec) - start, 0)
    fit_mask = np.zeros((nk, n_corr), dtype=bool)
    fit_mask[:, first_c:] = True
    kw = (np.ones(nk, dtype=np.float64) if k_weights is None
          else np.asarray(k_weights, dtype=np.float64))
    fit = fit_scissor(
        dft[:n_corr].T * RYD_TO_EV, corrected.T * RYD_TO_EV,
        np.zeros((nk, n_corr), dtype=bool), fit_mask,
        k_weights=kw, conduction_rigid_mean=True)
    out = dft.copy()
    out[:n_corr] = corrected
    out[n_corr:] = dft[n_corr:] + fit.beta_c_ev / RYD_TO_EV
    logger.info(
        f"  [QP scissor] bands [{qp_stop}, {end}) lie above {name}: DFT "
        f"{fit.beta_c_ev:+.4f} eV, the mean QP-DFT shift of its conduction "
        f"bands [{start + first_c}, {qp_stop}) (rms {fit.rmse_c_ev:.4f} eV "
        f"over {fit.n_fit_c} states)")
    return out


def _validate_qp_unitarity_2d_kernel(mesh_xy: Mesh, nb_qp: int, panel_bytes: int):
    """On-device 2D-sharded finiteness + ``max|U^H U - I|`` check (zero host/GPU replica)."""
    def _build():
        face_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        rep_ = NamedSharding(mesh_xy, P())
        axes = tuple(mesh_xy.axis_names)

        def _local_check(u_loc, gram_loc):
            m_loc, n_loc = int(gram_loc.shape[1]), int(gram_loc.shape[2])
            ix = lax.axis_index("x")
            iy = lax.axis_index("y")
            rows = ix * m_loc + jnp.arange(m_loc, dtype=jnp.int32)
            cols = iy * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
            valid_rc = (rows < nb_qp)[:, None] & (cols < nb_qp)[None, :]
            is_diag = (rows[:, None] == cols[None, :]) & valid_rc
            u_valid = jnp.where(valid_rc[None], u_loc, 0.0)
            fin_l = jnp.all(jnp.isfinite(u_valid)).astype(jnp.int32)
            diff = jnp.where(
                valid_rc[None],
                gram_loc - jnp.where(is_diag, 1.0, 0.0)[None],
                0.0)
            res_l = jnp.max(jnp.abs(diff)).astype(jnp.float64)
            return (lax.pmin(fin_l, axis_name=axes),
                    lax.pmax(res_l, axis_name=axes))

        _sharded_check = shard_map(
            _local_check, mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(None, "x", "y")),
            out_specs=(P(), P()), check_vma=False)

        @partial(jax.jit, in_shardings=(face_xy,), out_shardings=(rep_, rep_))
        def _run(u_dev):
            gram = panel_matmul(
                u_dev, u_dev, mesh=mesh_xy, panel_bytes=panel_bytes,
                transa="C", transb="N")
            return _sharded_check(u_dev, gram)
        return _run

    return _cached(("qp_unitarity_2d", _mesh_key(mesh_xy), int(nb_qp),
                    int(panel_bytes)), _build)


def _apply_qp_block_2d_kernel(mesh_xy: Mesh, band_offset: int, nb_qp: int,
                              nb_pad: int, col_pad: int, panel_bytes: int,
                              out_spec: P):
    """2D-sharded ``C_QP = U^T C_DFT`` using ``panel_matmul`` (zero replicated U)."""
    def _build():
        face_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        out_sh = NamedSharding(mesh_xy, out_spec)

        @partial(jax.jit, out_shardings=out_sh)
        def _rot(values, u_dev):
            orig_cols = int(values.shape[2])
            blk = values[:, band_offset:band_offset + nb_qp, :]
            pad_b = nb_pad - nb_qp
            pad_c = col_pad - orig_cols
            if pad_b or pad_c:
                blk = jnp.pad(blk, ((0, 0), (0, pad_b), (0, pad_c)))
            blk_2d = jax.lax.with_sharding_constraint(blk, face_xy)
            rot_2d = panel_matmul(
                u_dev, blk_2d, mesh=mesh_xy, panel_bytes=panel_bytes,
                transa="T", transb="N")
            rot = rot_2d[:, :nb_qp, :orig_cols]
            return values.at[:, band_offset:band_offset + nb_qp, :].set(rot)
        return _rot

    return _cached(("qp_block_2d", _mesh_key(mesh_xy), int(band_offset),
                    int(nb_qp), int(nb_pad), int(col_pad), int(panel_bytes),
                    tuple(out_spec)), _build)


def _qp_rotations_group(h5):
    """Return ``(grp, prefix)`` for ``/qp_rotations`` (``sigma_mnk.h5``) or root (legacy)."""
    import h5py
    if ("qp_rotations" in h5 and isinstance(h5["qp_rotations"], h5py.Group)
            and "U_mnk" in h5["qp_rotations"]):
        return h5["qp_rotations"], "qp_rotations/"
    return h5, ""


def _read_star_map_from_qp_group(grp, h5, ds_name: str, *, path: str,
                                 k_axis: int = 0):
    """Read IBZ star-unfold tables for ``grp[ds_name]`` (``/qp_rotations`` or root)."""
    from file_io.qp_wfn import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_FULL,
        K_STORAGE_VALUES,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
    )
    base = os.path.basename(path)
    if ds_name not in grp:
        raise KeyError(f"Dataset {ds_name!r} missing from {path}")
    ds = grp[ds_name]
    raw_stored = ds.attrs.get(K_STORAGE_ATTR, K_STORAGE_FULL)
    stored = (raw_stored.decode("ascii")
              if isinstance(raw_stored, (bytes, bytearray)) else str(raw_stored))
    if stored not in K_STORAGE_VALUES:
        raise ValueError(
            f"{base}: {ds_name}.{K_STORAGE_ATTR} is {stored!r}, which is "
            f"neither {K_STORAGE_VALUES[0]!r} nor {K_STORAGE_VALUES[1]!r}.")
    if stored == K_STORAGE_FULL:
        return None
    version = int(ds.attrs.get(K_STORAGE_VERSION_ATTR, -1))
    if version != K_STORAGE_VERSION:
        raise ValueError(
            f"{base}: {ds_name} is stored on the IBZ at format version "
            f"{version}, but this reader implements version {K_STORAGE_VERSION}.")
    if N_SYM_SPATIAL_ATTR not in ds.attrs:
        raise ValueError(
            f"{base}: {ds_name} claims IBZ storage without {N_SYM_SPATIAL_ATTR!r}.")
    n_sym_spatial = int(ds.attrs[N_SYM_SPATIAL_ATTR])
    table_src = (
        grp if (IRR_IDX_DATASET in grp and SYM_IDX_DATASET in grp)
        else h5
    )
    missing = [n for n in (IRR_IDX_DATASET, SYM_IDX_DATASET) if n not in table_src]
    if missing:
        raise ValueError(
            f"{base}: {ds_name} claims IBZ storage but carries no {missing}.")
    irr = np.asarray(table_src[IRR_IDX_DATASET][()], dtype=np.int32)
    sidx = np.asarray(table_src[SYM_IDX_DATASET][()], dtype=np.int32)
    nk_stored = int(ds.shape[k_axis])
    if irr.shape != sidx.shape or irr.ndim != 1:
        raise ValueError(
            f"{base}: {IRR_IDX_DATASET} {irr.shape} and "
            f"{SYM_IDX_DATASET} {sidx.shape} must both be (nk_full,)")
    n_star = int(np.unique(irr).size)
    if n_star != nk_stored:
        raise ValueError(
            f"{base}: {ds_name} stores {nk_stored} k rows but "
            f"{IRR_IDX_DATASET} describes {n_star} stars over {irr.size} full-BZ k.")
    if int(sidx.max(initial=-1)) >= 2 * n_sym_spatial:
        raise ValueError(
            f"{base}: {SYM_IDX_DATASET} reaches {int(sidx.max())} "
            f"exceeding 2*{N_SYM_SPATIAL_ATTR}={2 * n_sym_spatial}.")
    return irr, sidx, n_sym_spatial


def _read_qp_rotations_group_header(h5, path: str):
    """Read QP rotations metadata + small energy tables from ``/qp_rotations`` or root."""
    from file_io.commit_state import assert_committed
    from file_io.qp_wfn import (
        QP_ROT_FULL_ENERGIES_DATASET,
        QP_ROT_METADATA_DATASETS,
        QP_ROT_WFN_FINGERPRINT_ATTR,
        QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR,
        _require_wfn_fingerprint,
        broadcast_ibz_to_full_bz,
    )

    assert_committed(h5, path=path)
    name = os.path.basename(path)
    grp, prefix = _qp_rotations_group(h5)
    if "U_mnk" not in grp or "E_qp_nk_rydberg" not in grp:
        raise ValueError(
            f"{name} is not a complete QP rotation artifact; missing U_mnk or E_qp_nk_rydberg.")

    def _get_ds(key: str):
        if key in grp:
            return grp[key]
        if grp is not h5 and key in h5:
            return h5[key]
        return None

    missing = [k for k in QP_ROT_METADATA_DATASETS if _get_ds(k) is None]
    if missing:
        raise ValueError(
            f"{name} is not a complete QP rotation artifact; missing {sorted(set(missing))}.")
    star = _read_star_map_from_qp_group(grp, h5, "U_mnk", path=path)
    u_stored_shape = tuple(int(v) for v in grp["U_mnk"].shape)
    band_range = np.asarray(_get_ds("band_range")[()], dtype=np.int64)
    rot_kpts = np.asarray(_get_ds("kpoints_crys")[()], dtype=np.float64)
    rot_grid = np.asarray(_get_ds("kgrid")[()], dtype=np.int64)
    kirr_ds = _get_ds("kirr_to_kfull")
    kirr_to_kfull = (np.asarray(kirr_ds[()], dtype=np.int64)
                     if kirr_ds is not None else None)

    def _read_small_full(ds_name: str):
        ds_star = _read_star_map_from_qp_group(grp, h5, ds_name, path=path)
        arr = np.asarray(grp[ds_name][()], dtype=np.float64)
        return (arr if ds_star is None
                else np.asarray(broadcast_ibz_to_full_bz(arr, *ds_star), dtype=np.float64))

    e_qp = _read_small_full("E_qp_nk_rydberg")
    e_full = (_read_small_full(QP_ROT_FULL_ENERGIES_DATASET)
              if QP_ROT_FULL_ENERGIES_DATASET in grp else None)

    attr_src = (
        grp.attrs
        if (QP_ROT_WFN_FINGERPRINT_ATTR in grp.attrs
            or QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR in grp.attrs)
        else h5.attrs
    )
    has_scheme = QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR in attr_src
    has_fp = QP_ROT_WFN_FINGERPRINT_ATTR in attr_src
    if has_scheme != has_fp:
        raise ValueError(
            f"{name} has an incomplete source-WFN identity: fingerprint "
            "and scheme attributes must appear together.")
    if has_fp:
        def _txt(v):
            return v.decode("ascii") if isinstance(v, bytes) else str(v)
        scheme = _txt(attr_src[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR])
        fp = _require_wfn_fingerprint(
            _txt(attr_src[QP_ROT_WFN_FINGERPRINT_ATTR]),
            where=f"{name} source-WFN fingerprint")
    else:
        scheme = fp = None
    return {
        "grp_prefix": prefix,
        "star": star,
        "u_stored_shape": u_stored_shape,
        "band_range": band_range,
        "kpoints_crys": rot_kpts,
        "kgrid": rot_grid,
        "kirr_to_kfull": kirr_to_kfull,
        "E_qp_nk_rydberg": e_qp,
        "E_full_nk_rydberg": e_full,
        "source_wfn_fingerprint_scheme": scheme,
        "source_wfn_fingerprint": fp,
    }


def _read_qp_rotations_artifact_dual(path: str, *, fallback_reader):
    """Read full QP artifact from ``sigma_mnk.h5`` (``/qp_rotations``) or legacy root."""
    from file_io.commit_state import open_h5_settled
    from file_io.qp_wfn import broadcast_ibz_to_full_bz

    with open_h5_settled(path, "r") as h5:
        grp, prefix = _qp_rotations_group(h5)
        if not prefix:
            pass
        else:
            hdr = _read_qp_rotations_group_header(h5, path)
            u_ds = grp["U_mnk"]
            nk_stored = int(u_ds.shape[0])
            row_bytes = max(
                1,
                int(np.prod(u_ds.shape[1:])) * int(np.dtype(u_ds.dtype).itemsize),
            )
            k_chunk = max(1, (256 << 20) // row_bytes)
            u_stored = np.empty(u_ds.shape, dtype=u_ds.dtype)
            for k0 in range(0, nk_stored, k_chunk):
                k1 = min(nk_stored, k0 + k_chunk)
                u_stored[k0:k1] = u_ds[k0:k1]
            star = hdr["star"]
            u_full = (u_stored if star is None
                      else np.asarray(broadcast_ibz_to_full_bz(u_stored, *star)))
            out = {
                "U_mnk": u_full,
                "E_qp_nk_rydberg": hdr["E_qp_nk_rydberg"],
                "band_range": hdr["band_range"],
                "kpoints_crys": hdr["kpoints_crys"],
                "kgrid": hdr["kgrid"],
                "kirr_to_kfull": hdr["kirr_to_kfull"],
                "source_wfn_fingerprint_scheme": hdr["source_wfn_fingerprint_scheme"],
                "source_wfn_fingerprint": hdr["source_wfn_fingerprint"],
            }
            if hdr["E_full_nk_rydberg"] is not None:
                out["E_full_nk_rydberg"] = hdr["E_full_nk_rydberg"]
            return out
    return fallback_reader(path)


def _read_qp_rotations_metadata_and_slab_u(path: str, mesh_xy: Mesh,
                                           target_dtype, *, kgrid, kpoints_crys,
                                           wfn, panel_bytes: int):
    """Read QP metadata via settled h5py + stream ``U_mnk`` via ``SlabIO`` at ``P(None,'x','y')``.

    Transparently reads ``/qp_rotations`` inside ``sigma_mnk.h5`` as well as
    legacy root-level ``qp_wfn_rotations.h5``.
    """
    from file_io.commit_state import open_h5_settled
    from file_io.qp_wfn import authenticate_qp_rotations_source_wfn
    from file_io.slab_io import SlabIO

    name = os.path.basename(path)
    px = int(mesh_xy.shape["x"])
    with open_h5_settled(path, "r") as h5:
        hdr = _read_qp_rotations_group_header(h5, path)

    u_ds_name = hdr["grp_prefix"] + "U_mnk"
    star = hdr["star"]
    u_stored_shape = hdr["u_stored_shape"]
    band_range = hdr["band_range"]
    rot_kpts = hdr["kpoints_crys"]
    rot_grid = hdr["kgrid"]
    kirr_to_kfull = hdr["kirr_to_kfull"]
    meta_artifact = {
        "band_range": band_range,
        "kpoints_crys": rot_kpts,
        "kgrid": rot_grid,
        "source_wfn_fingerprint_scheme": hdr["source_wfn_fingerprint_scheme"],
        "source_wfn_fingerprint": hdr["source_wfn_fingerprint"],
        "E_qp_nk_rydberg": hdr["E_qp_nk_rydberg"],
        "E_full_nk_rydberg": hdr["E_full_nk_rydberg"],
    }
    authenticate_qp_rotations_source_wfn(meta_artifact, wfn, artifact_path=path)

    if band_range.shape != (2,):
        raise ValueError(f"{name} band_range has shape {band_range.shape}, expected (2,).")
    q0, q1 = int(band_range[0]), int(band_range[1])
    if q1 <= q0:
        raise ValueError(f"{name} has empty/reversed QP band range [{q0},{q1}).")
    expected_kpts = np.asarray(kpoints_crys, dtype=np.float64)
    if rot_kpts.shape != expected_kpts.shape:
        raise ValueError(
            f"{name} kpoints_crys has shape {rot_kpts.shape}, expected "
            f"{expected_kpts.shape} from the WFN symmetry service.")
    if not np.all(np.isfinite(rot_kpts)) or not np.all(np.isfinite(expected_kpts)):
        raise ValueError(f"{name} kpoints_crys contains non-finite values.")
    expected_grid = np.asarray(kgrid, dtype=np.int64)
    if (rot_grid.shape != (3,) or expected_grid.shape != (3,)
            or not np.array_equal(rot_grid, expected_grid)):
        raise ValueError(
            f"{name} kgrid {rot_grid.tolist()} does not match the "
            f"WFN/symmetry kgrid {expected_grid.tolist()}.")
    dk = rot_kpts - expected_kpts
    dk -= np.rint(dk)
    worst_k = float(np.max(np.abs(dk))) if dk.size else 0.0
    if worst_k > 1.0e-6:
        bad = int(np.argmax(np.max(np.abs(dk), axis=1)))
        raise ValueError(
            f"{name} full-BZ k-point {bad} is {rot_kpts[bad].tolist()}, "
            f"but the WFN symmetry service has {expected_kpts[bad].tolist()} "
            f"(periodic max|Delta k|={worst_k:.3e}).")

    nk = int(expected_kpts.shape[0])
    nb_qp = q1 - q0
    E = np.asarray(hdr["E_qp_nk_rydberg"], dtype=np.float64)
    if E.shape != (nk, nb_qp):
        raise ValueError(f"{name} E_qp_nk_rydberg has shape {E.shape}, expected ({nk},{nb_qp}).")
    if not np.all(np.isfinite(E)):
        raise ValueError(f"{name} E_qp_nk_rydberg contains non-finite values.")
    if len(u_stored_shape) != 3 or u_stored_shape[1:] != (nb_qp, nb_qp):
        raise ValueError(
            f"{name} U_mnk has shape {u_stored_shape}, expected (*, {nb_qp}, {nb_qp}).")
    if star is None and u_stored_shape[0] != nk:
        raise ValueError(
            f"{name} U_mnk has shape {u_stored_shape}, expected ({nk},{nb_qp},{nb_qp}).")

    full_energies = meta_artifact.get("E_full_nk_rydberg")
    if full_energies is not None:
        full_e = np.asarray(full_energies, dtype=np.float64)
        if (full_e.ndim != 2 or full_e.shape[0] != nk or full_e.shape[1] < q1
                or not np.all(np.isfinite(full_e))):
            raise ValueError(
                f"{name} has invalid complete final energy ladder shape {full_e.shape}.")
        if not np.array_equal(full_e[:, q0:q1], E):
            raise ValueError(
                f"{name} has a complete final energy ladder whose active slice "
                "differs from E_qp_nk_rydberg.")

    nb_pad = -(-nb_qp // px) * px
    with SlabIO(path, mode="r", mesh=mesh_xy) as io_h:
        u_raw = io_h.read_slab(
            u_ds_name, shape=(u_stored_shape[0], nb_pad, nb_pad),
            partition_spec=P(None, "x", "y"))
    if u_raw.dtype != target_dtype:
        u_raw = u_raw.astype(target_dtype)
    if star is None and int(u_raw.shape[0]) != nk:
        raise ValueError(
            f"{name} U_mnk has {u_raw.shape[0]} rows, expected {nk}.")
    if star is not None and int(np.asarray(star[0]).size) != nk:
        raise ValueError(
            f"{name} U_mnk star map has {np.asarray(star[0]).size} rows, expected {nk}.")
    # Validate finiteness & unitarity strictly on nk_irr when IBZ-stored (|G|x faster!).
    all_fin, u_res = [float(v) for v in jax.device_get(
        _validate_qp_unitarity_2d_kernel(mesh_xy, nb_qp, panel_bytes)(u_raw))]
    if int(all_fin) == 0:
        raise ValueError(f"{name} U_mnk contains non-finite values.")
    if not np.isfinite(u_res) or u_res > 1.0e-10:
        raise ValueError(
            f"{name} U_mnk is not unitary: max|U^H U-I|={u_res:.3e} > 1e-10.")
    star_info = (star, kirr_to_kfull) if star is not None else None
    return u_raw, E, (q0, q1), full_energies, nb_pad, star_info


@partial(jax.jit, static_argnames=("band_offset",))
def _apply_qp_block_to_compact_state(
        ctilde, enk_sigma, U_mnk, E_qp_nk, *, band_offset: int):
    """One fixed-shape compact implementation of ``C_QP = U.T C_DFT``."""
    nb_qp = U_mnk.shape[1]
    c_qp = jnp.einsum(
        "kmn,kma->kna", U_mnk,
        ctilde[:, band_offset:band_offset + nb_qp, :], optimize=True)
    ctilde_out = ctilde.at[
        :, band_offset:band_offset + nb_qp, :].set(c_qp)
    enk_out = enk_sigma.at[
        band_offset:band_offset + nb_qp, :].set(E_qp_nk.T)
    return ctilde_out, enk_out


def resolve_qp_hamiltonian_state(
        *, basis, enk_sigma, sym, meta, wfn, wfn_path: str,
        qp_rotations_file: str, eqp_file: str | None = None,
        log_fn=None, nodes=None):
    """Overlay a matched QP block on a reusable mean-field Galerkin fit.

    ``nodes`` (an ``isdf.galerkin.NodalInterp``, optional): the states at the
    nodes and at the back-map targets take the same block rotation,
    Phi_QP = Uᵀ Phi; the rotated copy is returned as a fourth value.  A
    consumer that reads psi at the targets (the BSE fine grid's back-map
    ``L_R``) needs it: with C_QP beside the unrotated Phi the back-map
    returns the DFT orbitals with QP energies.

    ``basis`` remains the immutable fit artifact.  Only its compact state
    rows are rotated, using the same convention as
    :func:`file_io.qp_wfn.write_qp_wfn_h5`::

        C_QP[k,n,a] = sum_m U[k,m,n] C_DFT[k,m,a] = U[k].T C_DFT[k]

    On multi-device square meshes (``mesh.size > 1``), ``U_mnk`` is loaded via
    ``SlabIO`` at ``P(None,'x','y')``, validated for unitarity on-device, and
    applied with 2D SUMMA ``distrib_la.panel_matmul`` so no rank ever
    materializes a full ``(nk, nb_qp, nb_qp)`` host or GPU replica.

    Returns the rotated compact rows, matched energy table, and the exact
    absolute half-open QP range read from the canonical artifact.
    """
    say = log_fn if log_fn is not None else (lambda *_a, **_k: None)
    path = os.fspath(qp_rotations_file)
    from file_io.qp_wfn import (
        authenticate_qp_rotations_source_wfn,
        refuse_conflicting_qp_state_sources,
    )
    refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, eqp_file=eqp_file, qp_rotations_file=path)

    from file_io.restart_bundle import (
        read_qp_rotations_artifact, validate_qp_rotations_frame)

    ctilde = basis.ctilde
    nk = int(ctilde.shape[0])
    nb_fit = int(ctilde.shape[1])
    fit0, fit1 = (int(v) for v in basis.band_range)
    mesh_xy = ctilde.sharding.mesh
    from common.gpu_utils import shared_device_room
    from file_io.commit_state import rank0_read_payload
    _path_isfile, _path_nonempty = rank0_read_payload(
        path,
        stage="htransform.qp_rotations.stat",
        read=lambda: (
            bool(os.path.isfile(path)),
            bool(os.path.isfile(path) and os.path.getsize(path) > 0),
        ),
        mesh=mesh_xy,
    )
    if not _path_isfile:
        raise FileNotFoundError(f"QP rotation artifact does not exist: {path}")
    use_slab_2d = (
        isinstance(ctilde.sharding, NamedSharding)
        and int(mesh_xy.size) > 1
        and "x" in mesh_xy.axis_names
        and "y" in mesh_xy.axis_names
        and int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"])
        and _path_nonempty
        and getattr(read_qp_rotations_artifact, "__module__", "") == "file_io.restart_bundle"
    )
    panel_bytes = _summa_panel_bytes(
        shared_device_room("resolve_qp_hamiltonian_state.summa_panel")
    )
    ibz_unfold = getattr(basis, "ibz_unfold", None)
    if ibz_unfold is None and nodes is not None:
        ibz_unfold = getattr(nodes, "ibz_unfold", None)
    nk_full = (int(np.asarray(sym.unfolded_kpts).shape[0])
               if getattr(sym, "unfolded_kpts", None) is not None
               else int(enk_sigma.shape[1]))
    star_info = None
    if use_slab_2d:
        U_dev_2d, E, (q0, q1), full_energies, nb_pad, star_info = (
            _read_qp_rotations_metadata_and_slab_u(
                path, mesh_xy, ctilde.dtype,
                kgrid=meta.kgrid, kpoints_crys=sym.unfolded_kpts,
                wfn=wfn, panel_bytes=panel_bytes))
        u_nk = int(U_dev_2d.shape[0])
    else:
        if (_path_nonempty
                and getattr(read_qp_rotations_artifact, "__module__", "")
                == "file_io.restart_bundle"):
            artifact = _read_qp_rotations_artifact_dual(
                path, fallback_reader=read_qp_rotations_artifact)
        else:
            artifact = read_qp_rotations_artifact(path)
        authenticate_qp_rotations_source_wfn(
            artifact, wfn, artifact_path=path)
        U, E, (q0, q1) = validate_qp_rotations_frame(
            artifact, kgrid=meta.kgrid, kpoints_crys=sym.unfolded_kpts,
            artifact_path=path)
        full_energies = artifact.get("E_full_nk_rydberg")
        u_nk = int(U.shape[0])

    # Determine whether U_mnk matches the basis's IBZ star tables so C_QP = U^T C_DFT
    # executes strictly on nk_irr (|G|x fewer GEMMs and zero full-BZ U_mnk HBM).
    star_matches_ibz = False
    if (use_slab_2d and star_info is not None and ibz_unfold is not None):
        (s_irr, s_sym, s_nss), s_kirr = star_info
        star_matches_ibz = (
            int(u_nk) == int(ibz_unfold.nk_irr)
            and np.array_equal(np.asarray(s_irr, dtype=np.int32), ibz_unfold.irr_idx)
            and np.array_equal(np.asarray(s_sym, dtype=np.int32), ibz_unfold.sym_idx)
            and int(s_nss) == int(ibz_unfold.n_sym_spatial)
            and (s_kirr is None or np.array_equal(
                np.asarray(s_kirr, dtype=np.int32), ibz_unfold.kirr_fullids))
        )
    if use_slab_2d and star_info is not None and not star_matches_ibz:
        from file_io.qp_wfn import broadcast_ibz_to_full_bz
        U_dev_2d = broadcast_ibz_to_full_bz(U_dev_2d, *star_info[0])
        if U_dev_2d.dtype != ctilde.dtype:
            U_dev_2d = U_dev_2d.astype(ctilde.dtype)
        u_nk = int(U_dev_2d.shape[0])
        star_info = None

    nb_qp = q1 - q0
    if fit1 - fit0 != nb_fit:
        raise ValueError(
            f"Galerkin basis range [{fit0},{fit1}) has width {fit1-fit0}, "
            f"but ctilde carries {nb_fit} rows.")
    if not (fit0 <= q0 < q1 <= fit1):
        raise ValueError(
            f"QP range [{q0},{q1}) must be wholly contained in the fitted "
            f"Galerkin range [{fit0},{fit1}).  A disjoint block would apply "
            "no QP correction, while any partial overlap/cut-through would "
            "slice U_mnk and destroy the unitary state transformation.  "
            "Fit a window containing the complete QP block.")
    ctilde_is_ibz = (ibz_unfold is not None and nk == int(ibz_unfold.nk_irr) < nk_full)
    if not star_matches_ibz and not ctilde_is_ibz and u_nk != nk:
        raise ValueError(
            f"{os.path.basename(path)} has {u_nk} full-zone QP rows, "
            f"but the Galerkin compact state has {nk} rows.")
    if ctilde_is_ibz and not star_matches_ibz and use_slab_2d:
        # Full-BZ U_mnk with IBZ ctilde: slice IBZ rows of U_mnk.
        kirr_dev = device_put_process_local(ibz_unfold.kirr_fullids, NamedSharding(mesh_xy, P()))
        U_dev_2d = _take_axis_sharded_kernel(mesh_xy, P(None, "x", "y"), 0)(U_dev_2d, kirr_dev)
        u_nk = int(U_dev_2d.shape[0])
    elif ctilde_is_ibz and not use_slab_2d:
        U = U[ibz_unfold.kirr_fullids]
        u_nk = int(U.shape[0])

    enk_nk = int(enk_sigma.shape[1])
    if int(enk_sigma.shape[0]) != nb_fit or enk_nk not in (nk_full, nk):
        raise ValueError(
            f"enk_sigma has shape {tuple(enk_sigma.shape)}, expected "
            f"({nb_fit}, {nk_full}) from the Galerkin state table.")

    corrected_range = (q0, q1)
    tail = "DFT"
    if full_energies is not None:
        if full_energies.shape[0] != nk_full or full_energies.shape[1] < fit1:
            raise ValueError("SC energy ladder does not cover the fitted Galerkin window")
        enk_sigma = np.asarray(full_energies[:, fit0:fit1]).T
        if enk_nk != nk_full and ibz_unfold is not None:
            enk_sigma = enk_sigma[:, ibz_unfold.kirr_fullids]
        corrected_range = (fit0, fit1)
        tail = "SC"
    elif q0 == fit0 and q1 < fit1 and q1 > int(wfn.nelec):
        _dft = np.asarray(jax.device_get(enk_sigma))
        E_sc = E if enk_nk == nk_full else E[ibz_unfold.kirr_fullids]
        enk_sigma = scissor_above_qp(
            _dft, np.asarray(E_sc).T, start=q0, nelec=int(wfn.nelec),
            name=os.path.basename(path),
            k_weights=(None if enk_nk == nk_full else ibz_unfold.star_weights),
        ).astype(_dft.dtype)
        corrected_range = (fit0, fit1)
        tail = "scissored DFT"

    companion_sharding = NamedSharding(mesh_xy, P())
    enk_dev = device_put_process_local(
        np.asarray(enk_sigma, dtype=np.dtype(enk_sigma.dtype)),
        companion_sharding)
    E_for_enk = E if enk_nk == nk_full else E[ibz_unfold.kirr_fullids]
    E_dev = device_put_process_local(
        np.asarray(E_for_enk, dtype=np.dtype(enk_sigma.dtype)),
        companion_sharding)

    if use_slab_2d:
        px = int(mesh_xy.shape["x"])
        col_pad = -(-int(ctilde.shape[2]) // px) * px
        if star_matches_ibz and not ctilde_is_ibz:
            # Rotate strictly on nk_irr, then unfold back to full BZ (exact phase!).
            from isdf.galerkin import unfold_galerkin_array
            kirr_dev = device_put_process_local(ibz_unfold.kirr_fullids, companion_sharding)
            c_irr = _take_axis_sharded_kernel(mesh_xy, ctilde.sharding.spec, 0)(ctilde, kirr_dev)
            c_qp_irr = _apply_qp_block_2d_kernel(
                mesh_xy, q0 - fit0, nb_qp, nb_pad, col_pad, panel_bytes,
                ctilde.sharding.spec)(c_irr, U_dev_2d)
            del c_irr
            ctilde_qp = unfold_galerkin_array(c_qp_irr, ibz_unfold, mesh_xy, is_target=False)
            del c_qp_irr
        else:
            ctilde_qp = _apply_qp_block_2d_kernel(
                mesh_xy, q0 - fit0, nb_qp, nb_pad, col_pad, panel_bytes,
                ctilde.sharding.spec)(ctilde, U_dev_2d)
        enk_qp = enk_dev.at[q0 - fit0:q0 - fit0 + nb_qp, :].set(E_dev.T)
        nodes_qp = None
        if nodes is not None:
            def _rotate_states_2d(values, *, is_target: bool = False):
                if values is None:
                    return None
                v_nk = int(values.shape[0])
                if v_nk not in (nk, nk_full) or int(values.shape[1]) != nb_fit:
                    raise ValueError(
                        f"GATE qp_nodal_states: got node/target states of shape "
                        f"{tuple(values.shape)}; want ({nk}, {nb_fit}, ...) on the "
                        f"fitted window [{fit0},{fit1}); why: Phi_QP = Uᵀ Phi rotates "
                        "the same band rows as C; fix: report it.")
                cp = -(-int(values.shape[2]) // px) * px
                out_spec = (values.sharding.spec
                            if isinstance(values.sharding, NamedSharding) else P())
                if star_matches_ibz and v_nk == nk_full:
                    from isdf.galerkin import unfold_galerkin_array
                    kirr_dev = device_put_process_local(
                        ibz_unfold.kirr_fullids, companion_sharding)
                    v_irr = _take_axis_sharded_kernel(mesh_xy, out_spec, 0)(values, kirr_dev)
                    v_qp_irr = _apply_qp_block_2d_kernel(
                        mesh_xy, q0 - fit0, nb_qp, nb_pad, cp, panel_bytes,
                        out_spec)(v_irr, U_dev_2d)
                    del v_irr
                    return unfold_galerkin_array(
                        v_qp_irr, ibz_unfold, mesh_xy, is_target=is_target)
                return _apply_qp_block_2d_kernel(
                    mesh_xy, q0 - fit0, nb_qp, nb_pad, cp, panel_bytes,
                    out_spec)(values, U_dev_2d)
            from isdf.galerkin import NodalInterp
            nodes_qp = NodalInterp(
                _rotate_states_2d(nodes.nodal, is_target=False),
                nodes.node_frac, nodes.lattice_bohr,
                nodes.sys_dim, nodes.nspinor,
                target=_rotate_states_2d(nodes.target, is_target=True),
                target_frac=nodes.target_frac,
                ibz_unfold=ibz_unfold)
    else:
        U_dev = device_put_process_local(
            np.asarray(U, dtype=np.dtype(ctilde.dtype)), companion_sharding)
        c_qp_blk = jnp.einsum(
            "kmn,kma->kna", U_dev,
            ctilde[:, q0 - fit0:q0 - fit0 + nb_qp, :], optimize=True)
        ctilde_qp = ctilde.at[:, q0 - fit0:q0 - fit0 + nb_qp, :].set(c_qp_blk)
        enk_qp = enk_dev.at[q0 - fit0:q0 - fit0 + nb_qp, :].set(E_dev.T)
        nodes_qp = None
        if nodes is not None:
            def _rotate_states(values):
                if values is None:
                    return None
                if int(values.shape[0]) != nk or int(values.shape[1]) != nb_fit:
                    raise ValueError(
                        f"GATE qp_nodal_states: got node/target states of shape "
                        f"{tuple(values.shape)}; want ({nk}, {nb_fit}, ...) on the "
                        f"fitted window [{fit0},{fit1}); why: Phi_QP = Uᵀ Phi rotates "
                        "the same band rows as C; fix: report it.")
                v_blk = jnp.einsum(
                    "kmn,kma->kna", U_dev,
                    values[:, q0 - fit0:q0 - fit0 + nb_qp, :], optimize=True)
                return values.at[:, q0 - fit0:q0 - fit0 + nb_qp, :].set(v_blk)
            from isdf.galerkin import NodalInterp
            nodes_qp = NodalInterp(
                _rotate_states(nodes.nodal), nodes.node_frac, nodes.lattice_bohr,
                nodes.sys_dim, nodes.nspinor, target=_rotate_states(nodes.target),
                target_frac=nodes.target_frac,
                ibz_unfold=ibz_unfold)
    say(
        f"  [QP state] {os.path.basename(path)}: full "
        f"H_QP=U diag(E_QP) U^H on bands [{q0},{q1}); "
        f"{tail} tail energies, "
        f"DFT tail orbitals in fitted window [{fit0},{fit1}); "
        f"compact rotation O({u_nk}*{nb_qp}^2*{int(ctilde.shape[2])})"
        + (f" (IBZ {u_nk}/{nk_full})" if u_nk < nk_full else "")
        + ", no "
        "WFN/FFT rebuild"
        + (" [SlabIO P(None,'x','y') + 2D panel_matmul]" if use_slab_2d else ""))
    say(
        "  [QP provenance] canonical source-WFN fingerprint, band_range, "
        "kgrid and full-BZ k coordinates all match the selected mean-field "
        "WFN; the QP artifact carries energies/rotations only, so no "
        "bispinor WFN is loaded or constructed")
    if nodes is not None:
        return ctilde_qp, enk_qp, corrected_range, nodes_qp
    return ctilde_qp, enk_qp, corrected_range


def setup_wfn_and_sym(wfn_file: str, mesh_xy: Mesh | None = None):
    # Pass the device mesh so the loader can pick a sharded read backend
    # (the collective phdf5 FFI read, on GPU or the CUDA-free host lib),
    # band-sharding ψ instead of replicating the whole WFN on every rank.
    # Single-process / no-mesh transparently stays eager.
    from wfn_loader import WfnLoader     # the public API; the caller's startup sealed the path
    wfn = WfnLoader(wfn_file, mesh=mesh_xy)
    sym = wfn.symmetry()
    return wfn, sym


def _clean_label(raw: str | None) -> str | None:
    if not raw:
        return None
    label = raw.strip()
    if not label:
        return None
    # Map common aliases to actual Unicode Greek letters so Matplotlib displays them
    if label.lower() in {'gg', 'gamma', '\\u0393'}:
        label = 'Γ'
    elif label.lower() in {'gl', 'lambda', '\\u039b'}:
        label = 'Λ'
    elif label.lower() in {'gs', 'sigma', '\\u03a3'}:
        label = 'Σ'
    return label


def generate_kpath_from_qe_segments(params: dict, wfn) -> tuple[jnp.ndarray, np.ndarray, list[str | None]] | None:
    seginfo = params.get("kpoints_crystal_b")
    if not seginfo:
        return None
    segments = seginfo.get("segments", [])
    if len(segments) < 2:
        return None
    nodes_crys = [np.asarray(seg["k"], dtype=float) for seg in segments]
    labels = [_clean_label(seg.get("label")) for seg in segments]
    pts_crys = [nodes_crys[0]]
    node_indices = [0]
    for i in range(len(nodes_crys) - 1):
        k0 = nodes_crys[i]
        k1 = nodes_crys[i + 1]
        # QE's crystal_b: a corner's count is the number of steps to the
        # NEXT corner; the last corner's count is unused.
        n = max(1, int(segments[i].get("n", 1)))
        for t in range(1, n + 1):
            alpha = t / float(n)
            pts_crys.append((1.0 - alpha) * k0 + alpha * k1)
        node_indices.append(len(pts_crys) - 1)
    kpoints = np.stack(pts_crys, axis=0)
    return jnp.asarray(kpoints, dtype=jnp.float64), np.asarray(node_indices, dtype=int), labels


def initialize_wfns(input_path: str, params: dict, log_fn, eqp_file: str | None = None,
                    mesh_xy: Mesh | None = None,
                    n_guard_bands: int = 0, centroid_subset_idx=None,
                    centroid_record_fn=None,
                    rank_record_fn=None, wfn_sym=None, *,
                    require_all_occupied: bool = False,
                    basis_path: str | None = None,
                    need_backmap: bool = True,
                    compact_ctilde: bool = False,
                    decouple_galerkin_nodes: bool | str = False,
                    k_storage: str = "full_bz",
                    progress_fn=None):
    """Load ψ, build the Galerkin ``ctilde``/``B_at_mu`` over the deck's window.

    ``n_guard_bands`` widens the htransform window ABOVE the deck's
    ``(nelec − nval, nelec + ncond)`` by that many bands, and only that.  It
    is the two-window contract's one lever: ``f(ε)`` is identically zero for
    ε ≥ ``shift`` := ``max_k ε[nb−1]``, so the top of the htransform's OWN
    window contributes nothing to ``fH`` and ``jnp.linalg.eigh`` fills those
    slots out of fH's null space.  A caller that needs the top of its window
    BACK — ``bse.vq_interp.refit_prepare``, whose ζ' must be fitted on exactly
    the producer's window — buys guard bands above it so every band it asks
    for is interior.  Default ``0`` is the historical behaviour, byte for
    byte: no caller that omits it loads a band it did not load before.

    The widening moves ``ncond`` (and, with it, ``nband``, which is what
    ``Meta`` zero-pads ψ above — a guard band past ``nband`` would arrive as
    exact zeros and the Galerkin solve would never say so).  It does NOT move
    ``nval``: the shoulder is at the TOP of the window, and the bottom edge is
    the deck's own.

    Measured, on the two parents of
    ``tests/known_failures/2026-08-11-fifth-wall-is-the-f-transform-shoulder.md``:
    with zero guards the top four bands of a 20-band window collapse to
    ``min_k ‖O[m,:]‖`` = 0.23…0.27 in the α-space overlap, and the on-grid
    tile null reads 1.267 against a 5.0e-02 bracket.
    """
    from file_io.centroids import load_centroid_basis

    input_dir = os.path.dirname(os.path.abspath(input_path))

    def _resolve(path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(input_dir, path)

    # Build the mesh up front so the loader is mesh-aware (sharded read).
    if mesh_xy is None:
        mesh_xy = _build_mesh_xy()
    wfn_file = _resolve(params["wfn_file"])
    eqp_path_requested = _resolve(eqp_file) if eqp_file else None
    from file_io.qp_wfn import refuse_conflicting_qp_state_sources
    refuse_conflicting_qp_state_sources(
        wfn_path=wfn_file, eqp_file=eqp_path_requested,
        qp_rotations_file=None)
    if wfn_sym is None:
        wfn, sym = setup_wfn_and_sym(wfn_file, mesh_xy=mesh_xy)
    else:
        wfn, sym = wfn_sym
    # number_bands_protected resolves here as in gw (once per params dict).
    from gw.gw_config import resolve_band_request
    resolve_band_request(params, wfn, log_fn)
    nval = int(params["nval"])
    ncond = int(params["ncond"])
    nband = int(params["nband"])
    if require_all_occupied and nval != int(wfn.nelec):
        b_split = int(wfn.nelec) - nval
        energies = getattr(wfn, "energies", None)
        if 0 < nval < int(wfn.nelec) and energies is not None:
            occs = getattr(wfn, "occs", None)
            try:
                split = verify_lower_manifold_split(
                    energies, b_split, nelec=int(wfn.nelec), occs=occs)
            except ValueError as exc:
                alt = find_gapped_lower_manifold_split(
                    energies, requested_b_min=b_split,
                    nelec=int(wfn.nelec), occs=occs)
                hint = (
                    f"Nearest verified gapped split below band {b_split} is "
                    f"b_split={alt.b_split} (nval={int(wfn.nelec) - alt.b_split}, "
                    f"global gap {alt.global_gap_ev:.2f} eV), or set "
                    f"nval={int(wfn.nelec)}."
                    if alt.isolated else f"Set nval={int(wfn.nelec)}.")
                raise ValueError(
                    "standalone htransform output requires every occupied band "
                    f"unless omitted lower bands [0,{b_split}) are separated by "
                    f"a verified global gap >= {LOWER_MANIFOLD_MIN_GAP_EV:.1f} eV: "
                    f"{exc}. {hint}"
                ) from None
            log_fn(
                f"  [lower-manifold] isolating upper manifold "
                f"[{b_split}, {int(wfn.nelec) + ncond}) above deep semicore "
                f"[0, {b_split}) across verified {split.global_gap_ev:.2f} eV "
                f"global gap (>= {LOWER_MANIFOLD_MIN_GAP_EV:.1f} eV; "
                "multiplet-clean)")
        else:
            raise ValueError(
                "standalone htransform output requires every occupied band in "
                "its one contiguous Hamiltonian: "
                f"nval={nval}, occupied bands={int(wfn.nelec)}, so absolute "
                f"bands [0,{b_split}) would be omitted. A lower spectral "
                "boundary without a verified >= "
                f"{LOWER_MANIFOLD_MIN_GAP_EV:.1f} eV global gap can produce "
                f"uncontrolled off-grid ringing. Set nval={int(wfn.nelec)}. "
                "Internal BSE interpolation retains its explicit window "
                "contract and does not use this standalone gate.")
    _cent_raw = params.get("centroids_file")
    if not _cent_raw:
        from file_io.commit_state import agreed_path_exists
        _cent_raw = (
            "interp_points.dat"
            if agreed_path_exists(os.path.join(input_dir, "interp_points.dat"), is_file=True, mesh=mesh_xy)
            else ("centroids_frac.txt"
                  if agreed_path_exists(os.path.join(input_dir, "centroids_frac.txt"), is_file=True, mesh=mesh_xy)
                  else "interp_points.dat")
        )
    centroid_path = _resolve(_cent_raw)
    centroid_basis = load_centroid_basis(
        centroid_path, tuple(int(x) for x in wfn.fft_grid), sym=sym,
        selection=centroid_subset_idx)
    # Rows on any lattice: the nodal fit samples psi at rows / lattice.
    centroid_indices = centroid_basis.centroid_indices
    if not centroid_basis.orbit_closed:
        raise ValueError(
            f"htransform: centroid set {centroid_basis.path} is not "
            "orbit-closed under the WFN space group (worst residual "
            f"{centroid_basis.closure.worst_residual:.3e}).  The nodal basis "
            "needs the node set mapped onto itself; regenerate the set "
            "with centroid.kmeans_cli in orbit-aware mode.")
    n_rmu = centroid_basis.n_rmu
    if centroid_subset_idx is not None:
        log_fn(
            f"  [reduced-galerkin] centroid fit born in the downfold basis: "
            f"ordered parent subset {centroid_basis.source_n_rmu} -> "
            f"{n_rmu} rows.  No "
            "parent-width B_at_mu or projected wavefunction is formed.")
    if centroid_record_fn is not None:
        centroid_record_fn(centroid_basis)

    n_guard_bands = int(n_guard_bands)
    if n_guard_bands < 0:
        raise ValueError(
            f"initialize_wfns: n_guard_bands={n_guard_bands} is negative; the "
            f"guard bands sit ABOVE the deck's window and there is no such "
            f"thing as a negative one.  Pass 0 for the historical window.")
    if n_guard_bands:
        _ncond_deck, _nband_deck = ncond, nband
        ncond = _ncond_deck + n_guard_bands
        nband = max(_nband_deck, int(wfn.nelec) + ncond)
        _b_hi = int(wfn.nelec) + ncond
        if _b_hi > int(wfn.nbands):
            raise SystemExit(
                f"initialize_wfns: {n_guard_bands} guard band(s) above the "
                f"deck's window would need bands up to {_b_hi}, and "
                f"{os.path.basename(wfn_file)} carries {int(wfn.nbands)}.  "
                f"A guard band the file cannot supply arrives as EXACT ZEROS "
                f"(``Meta``'s past-mnband pad), which the Galerkin solve "
                f"absorbs without complaint and the f-transform then reports "
                f"as a perfectly representable band.  Re-run the WFN with "
                f"more bands, or drop the guard count to "
                f"{max(0, int(wfn.nbands) - int(wfn.nelec) - _ncond_deck)}.")
        log_fn(f"  [two-window] htransform window WIDENED by "
               f"{n_guard_bands} guard band(s) above the deck's: ncond "
               f"{_ncond_deck} → {ncond} (bands "
               f"[{int(wfn.nelec) - nval}, {_b_hi}) of {int(wfn.nbands)}); "
               f"nband {_nband_deck} → {nband} so the guards are READ rather "
               f"than zero-padded.  f(ε) ≡ 0 for ε ≥ max_k ε[nb−1], so the "
               f"guards absorb the shoulder and every band the caller asks "
               f"for is interior to fH.")
    # Htransform interpolates the one-particle Hamiltonian.  A bispinor GW
    # deck changes the QP energies supplied through eqp1.dat; it does not
    # require rebuilding a four-component interpolation basis.  The source
    # WFN's canonical spinors therefore remain the sole wavefunction route.
    # This also keeps scalar/bare/full energy arms in one fixed gauge.
    _gw_bispinor = bool(params.get("bispinor", False))
    bispinor = False
    if _gw_bispinor:
        log_fn("  [route] bispinor QP energies with the canonical spinor "
               "WFN interpolation basis (no synthetic small components)")
    meta = Meta.from_system(wfn, sym, nval, ncond, nband, n_rmu, bispinor)
    # ``sys_dim`` IS A DECK KEY AND ``Meta`` HAS NO FIELD FOR IT.  The GW
    # driver stamps it on the Meta it builds (``gw_jax.main``:
    # ``meta.sys_dim = config.sys_dim``) and every dimension-aware consumer
    # reads ``meta.sys_dim`` off that stamp.  This is the OTHER Meta in the
    # tree — the one the bandstructure driver, ``bse.bse_densify``'s
    # ``kgrid_fine`` densification, ``bse.exciton_bands``' ``--w-coarse-grid``
    # leg and ``bse.vq_interp.refit_prepare`` all use — so it is stamped here,
    # from the same key, once, rather than at each of those four call sites.
    #
    # WITHOUT THIS the stamp was simply absent, and every consumer that reads
    # it defensively fell back to bulk 3D: ``gw.coulomb.get_kernel(None)``
    # returns ``Bulk3D``, and the former head-densify guard returned without
    # deciding anything.  The second one was the expensive
    # case — on a slab deck the C1 head channel re-attached ``8π/|q|²``, the
    # untruncated 3D pole, where the true 2D head goes as ``8π·z_c/|q_∥|``,
    # and the error GROWS as the fine grid densifies.  See
    # ``gw.head_densify.build_fine_head_scalars`` and
    # ``bse.bse_densify.build_w_head_channel``.
    #
    # ``read_lorrax_input`` resolves ``sys_dim`` from ``gw_config._DEFAULTS``
    # for every deck, so the key is present on every real caller; a params
    # dict assembled by hand and missing it is refused rather than defaulted,
    # because a default here is exactly the silent 3D assumption above.
    if "sys_dim" not in params:
        raise KeyError(
            "initialize_wfns: params carries no 'sys_dim', so the Meta this "
            "builds cannot be stamped with the deck's dimensionality and "
            "every dimension-aware consumer downstream would silently assume "
            "bulk 3D.  Build params with gw.gw_config.read_lorrax_input (it "
            "fills the key from _DEFAULTS for every deck), or set it "
            "explicitly.  Do NOT default it here.")
    meta.sys_dim = int(params["sys_dim"])
    # Route completeness for every htransform / BSE stage after this entry
    # (htransform, exciton_bands, kgrid_fine, vq_interp): a whole matrix of
    # side >= N_mu/2 on a rank needs a mesh route (GATE nmu2_no_backup), as
    # gw.tangential_recipe sets it for GW.
    from lxkit import memory
    memory.set_nmu(int(meta.n_rmu))
    nsigmarange, enk_sigma = load_wfns_and_enk_for_sigma(wfn, sym, nval, ncond, nband)

    # Optionally override energies with EQP values from a file only if explicitly requested via CLI
    if eqp_file:
        # --eqp-file is an explicit request: a file that cannot be found or
        # parsed must refuse, not silently fall back to the DFT energies —
        # the output would be a DFT bandstructure labeled as quasiparticle.
        eqp_path = eqp_path_requested
        if not os.path.isfile(eqp_path):
            raise SystemExit(f"FATAL: --eqp-file was given but not found: {eqp_path}")
        try:
            enk_sigma = qp_window_energies(
                eqp_path, sym, nsigmarange, enk_sigma, int(wfn.nelec))
            log_fn(
                f"Using DIAGONAL QP APPROXIMATION from "
                f"{os.path.basename(eqp_path)} for band window "
                f"{nsigmarange}: energies only in the current WFN labels; "
                "no U_mnk/off-diagonal QP mixing")
        except Exception as exc:
            raise SystemExit(
                f"FATAL: --eqp-file {os.path.basename(eqp_path)} could not be "
                f"consumed: {exc}\nExpected a BerkeleyGW-format eqp file: "
                f"LORRAX's GW ``eqp1.dat`` on the IRREDUCIBLE WEDGE "
                f"({getattr(sym, 'nk_red', '?')} k-blocks for this deck, in "
                f"WFN order) or a full-zone file with a block for each of the "
                f"deck's {getattr(sym, 'nk_tot', '?')} full-BZ k-points, each "
                f"block a '(3f13.9,i8)' crystal-coordinate header followed by "
                f"that many '(2i8,2f15.9)' band rows in eV, with QP shifts "
                f"equal across every symmetry star.  Pass it directly; no "
                f"pre-conversion step is needed or accepted."
            ) from exc

    band_range = (int(nsigmarange[0]), int(nsigmarange[1]))
    if basis_path == "auto":
        _solve_basis_path = "auto"
    else:
        _solve_basis_path = _resolve(basis_path) if basis_path else None
    _decouple_req: bool | str = decouple_galerkin_nodes
    if (isinstance(decouple_galerkin_nodes, str)
            and decouple_galerkin_nodes.strip().lower() == "auto"):
        if _detect_downfolded_bundle(
                input_dir, centroid_path, params=params, mesh_xy=mesh_xy):
            log_fn(
                f"  [nodes] downfolded child centroid table detected "
                f"({os.path.basename(centroid_path)}, N_mu={n_rmu}); "
                "auto-decoupling Galerkin nodes onto the FFT grid")
            _decouple_req = True
        else:
            _decouple_req = "auto"
    else:
        _decouple_req = bool(decouple_galerkin_nodes)
    basis = streaming_galerkin_solve(
        wfn, sym, meta, centroid_indices, mesh_xy, band_range,
        log_fn=log_fn, bispinor=bispinor,
        qr_eps=params.get("htransform_qr_eps", 1.0e-3),
        rank_record_fn=rank_record_fn,
        basis_path=_solve_basis_path,
        wfn_path=wfn_file,
        need_backmap=bool(need_backmap),
        ctilde_spec=(P(None, None, ("x", "y")) if compact_ctilde else None),
        centroid_lattice=centroid_basis.lattice,
        decouple_galerkin_nodes=_decouple_req,
        k_storage=k_storage,
        progress_fn=progress_fn,
        cache_dir=input_dir,
        centroid_subset_idx=centroid_subset_idx,
    )
    log_fn(f"Loaded wavefunctions: nk={sym.nk_tot}, "
           f"nb={band_range[1]-band_range[0]}, rank={basis.rank_carrier}")
    return wfn, sym, meta, mesh_xy, basis, enk_sigma


def initialize_kpath(wfn, params):
    info = generate_kpath_from_qe_segments(params, wfn)
    if info is None:
        return None, None, None, None, []
    kpath_frac, node_indices, node_labels = info
    bvec = np.asarray(wfn.bvec, dtype=float)
    blat = float(wfn.blat)
    # WFN blat already carries 2π/alat; bvec is dimensionless.
    k_cart = np.asarray(kpath_frac) @ bvec * blat
    seg_len = np.linalg.norm(np.diff(k_cart, axis=0), axis=1)
    x_path = np.concatenate([[0.0], np.cumsum(seg_len)])
    # Compare against the CANONICAL label ``_clean_label`` emits (the real
    # 'Γ' character).  Until 2026-08-01 this tested the eight-character
    # literal ``'\\u0393'``, which no cleaned label ever equals, so
    # gamma_positions was always empty and the ``argmin(norm)`` fallback in
    # ``h_transform`` picked index 0 — right only because Γ headed every
    # path used so far and ties (the zero pad rows) resolve to the first
    # index (scorecard BE).
    gamma_positions = [int(idx) for idx, lbl in zip(node_indices, node_labels)
                       if (lbl or '').strip() == 'Γ']
    return kpath_frac, x_path, node_indices, node_labels, gamma_positions


def resolve_local_vbm_index(nelec: int, band_start: int,
                            n_return_bands: int) -> int:
    """Return the VBM column inside one absolute contiguous band window."""
    idx = int(nelec) - 1 - int(band_start)
    if idx < 0 or idx >= int(n_return_bands):
        raise ValueError(
            "htransform: the returned absolute band window does not contain "
            f"the VBM: nelec={int(nelec)}, band_start={int(band_start)}, "
            f"n_return_bands={int(n_return_bands)} gives local index {idx}. "
            "A bandstructure referenced to the VBM must retain that level.")
    return idx


def _reshard_ctilde_xy_kernel(mesh_xy: Mesh):
    """Cached JIT reshard of ``ctilde`` onto ``P(None, None, ('x', 'y'))``."""
    def _build():
        target_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))

        @partial(jax.jit, out_shardings=target_sh)
        def _reshard(arr):
            return jax.lax.with_sharding_constraint(arr, target_sh)

        return _reshard

    return _cached(("reshard_ctilde_xy", _mesh_key(mesh_xy)), _build)


def compact_galerkin_state(ctilde, mesh_xy: Mesh, *, log_fn=print):
    """Keep ``ctilde`` fully rank-sharded across the whole mesh, ``P(None, None, ('x', 'y'))``.

    QP rotations consume the immutable fit artifact in its ``P(None,None,('x','y'))``
    layout; past that seam only the compact coefficients and the basis-at-nodes
    table survive.  Keeping ``P(None, None, ('x', 'y'))`` maintains ``O(1/P)``
    per-rank storage instead of ``O(sqrt(P))`` ``P(None, None, 'x')``.  When
    ``ctilde`` is already in ``P(None, None, ('x', 'y'))``, this is a zero-cost
    no-op; otherwise it reshards via a cached JIT ``with_sharding_constraint``
    (or process-local placement for host arrays) without raw ``jax.device_put``.
    """
    target_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))
    if getattr(ctilde, "sharding", None) != target_sh:
        if isinstance(ctilde, jax.Array):
            ctilde = _reshard_ctilde_xy_kernel(mesh_xy)(ctilde)
        else:
            ctilde = device_put_process_local(ctilde, target_sh)
    log_fn("  [route] compact Galerkin state handed to htransform as "
           "P(None,None,('x','y')); released immutable fit carrier")
    return ctilde


def _order_path_state_carriers(energies, coefficient_batches, nq: int,
                               nb_keep: int, mesh_xy: Mesh,
                               batch_eig_shard, batch_vec_shard):
    """Apply one stable band permutation to energies and vectors."""
    order = jax.lax.with_sharding_constraint(
        jnp.argsort(energies, axis=1, stable=True), batch_eig_shard)
    ordered_energies = jnp.take_along_axis(
        energies[:nq], order[:nq], axis=1)[:, :nb_keep]
    coefficients = concatenate_sharded_axis(
        coefficient_batches, 0, mesh_xy, batch_vec_shard.spec)
    gather_index = jnp.broadcast_to(
        order[:, None, :], coefficients.shape)
    ordered_coefficients = jnp.take_along_axis(
        coefficients, gather_index, axis=2)[:, :, :nb_keep]
    return ordered_energies, ordered_coefficients


def _active_kpath_kernel(mesh_xy: Mesh, route: str, ws_table: dict,
                         n_qp_corrected: int, states: int, nb_keep: int,
                         return_coeffs: bool):
    """Cached active-character scoring kernel for the second path pass."""
    def _build():
        batch_eig_shard = NamedSharding(mesh_xy, P(("x", "y"), None))
        batch_scalar_shard = NamedSharding(mesh_xy, P(("x", "y"),))
        batch_vec_shard = NamedSharding(mesh_xy, P(("x", "y"), None, None))
        out_sh = (batch_eig_shard, batch_eig_shard, batch_scalar_shard,
                  batch_scalar_shard, batch_eig_shard, batch_eig_shard,
                  batch_scalar_shard) + ((batch_vec_shard,) if return_coeffs else ())

        if route == "q-batched":
            out_specs = (
                P(("x", "y"), None), P(("x", "y"), None), P(("x", "y"),),
                P(("x", "y"),), P(("x", "y"), None), P(("x", "y"), None),
                P(("x", "y"),),
            ) + ((P(("x", "y"), None, None),) if return_coeffs else ())

            def _local_select(lam_l, vec_l, act_raw_l):
                act_h = _herm_q_local(act_raw_l)
                return select_active_eigenpairs(
                    lam_l, vec_l, act_h, n_qp_corrected, n_physical=states,
                    n_return=nb_keep, return_vectors=return_coeffs)

            _sharded_select = shard_map(
                _local_select, mesh=mesh_xy,
                in_specs=(P(("x", "y"), None), P(("x", "y"), None, None),
                          P(("x", "y"), None, None)),
                out_specs=out_specs, check_vma=False)

            @partial(jax.jit, out_shardings=out_sh)
            def _active_kpath_qbatched(batch_k, values, vectors, active_R, code):
                act_raw = node_fourier(
                    batch_k, active_R, code, ws_table, mesh_xy,
                    route="q-batched", hermitian=False)
                return _sharded_select(values, vectors, act_raw)
            return _active_kpath_qbatched

        @partial(jax.jit, out_shardings=out_sh)
        def _active_kpath_batch(batch_k, values, vectors, active_R, code):
            def one(k, lam, vec):
                return select_active_eigenpairs(
                    lam, vec, node_fourier(k, active_R, code, ws_table,
                                           mesh_xy, route=route),
                    n_qp_corrected, n_physical=states, n_return=nb_keep,
                    return_vectors=return_coeffs)
            return node_route_map(route, one, batch_k, values, vectors)
        return _active_kpath_batch

    return _cached(("ht_active", _mesh_key(mesh_xy), route, ws_table["_cache_key"],
                    int(n_qp_corrected), int(states), int(nb_keep),
                    bool(return_coeffs)), _build)


def _active_stream_solve_kernel(mesh_xy: Mesh, route: str,
                                n_qp_corrected: int, states: int, nb_keep: int,
                                return_coeffs: bool):
    """Cached active-character scoring kernel for 1-R streamed ``mat_act``."""
    def _build():
        batch_eig_shard = NamedSharding(mesh_xy, P(("x", "y"), None))
        batch_scalar_shard = NamedSharding(mesh_xy, P(("x", "y"),))
        batch_vec_shard = NamedSharding(mesh_xy, P(("x", "y"), None, None))
        out_sh = (batch_eig_shard, batch_eig_shard, batch_scalar_shard,
                  batch_scalar_shard, batch_eig_shard, batch_eig_shard,
                  batch_scalar_shard) + ((batch_vec_shard,) if return_coeffs else ())

        if route == "q-batched":
            out_specs = (
                P(("x", "y"), None), P(("x", "y"), None), P(("x", "y"),),
                P(("x", "y"),), P(("x", "y"), None), P(("x", "y"), None),
                P(("x", "y"),),
            ) + ((P(("x", "y"), None, None),) if return_coeffs else ())

            def _local_select(lam_l, vec_l, act_raw_l):
                act_h = _herm_q_local(act_raw_l)
                return select_active_eigenpairs(
                    lam_l, vec_l, act_h, n_qp_corrected, n_physical=states,
                    n_return=nb_keep, return_vectors=return_coeffs)

            _sharded_select = shard_map(
                _local_select, mesh=mesh_xy,
                in_specs=(P(("x", "y"), None), P(("x", "y"), None, None),
                          P(("x", "y"), None, None)),
                out_specs=out_specs, check_vma=False)

            @partial(jax.jit, out_shardings=out_sh)
            def _active_stream_q(values, vectors, act_raw):
                return _sharded_select(values, vectors, act_raw)
            return _active_stream_q

        @partial(jax.jit, out_shardings=out_sh)
        def _active_stream_face(values, vectors, act_face):
            def one(lam, vec, act_m):
                return select_active_eigenpairs(
                    lam, vec, act_m, n_qp_corrected, n_physical=states,
                    n_return=nb_keep, return_vectors=return_coeffs)
            return node_route_map("face", one, values, vectors, act_face)
        return _active_stream_face

    return _cached(("ht_active_stream", _mesh_key(mesh_xy), route,
                    int(n_qp_corrected), int(states), int(nb_keep),
                    bool(return_coeffs)), _build)


def _active_diag_metrics(score_gap, score_tol, sel_scores, cluster_e,
                         cluster_mask, min_out_e, ret_e, valid_l=None):
    """Per-rank active-selection diagnostics: ``(ambiguous, safe, span, unsafe, min_sel)``."""
    ambiguous = score_gap <= score_tol
    if valid_l is not None:
        ambiguous = ambiguous & valid_l
    span = jnp.where(
        ambiguous,
        jnp.max(jnp.where(cluster_mask, cluster_e, -jnp.inf), axis=1)
        - jnp.min(jnp.where(cluster_mask, cluster_e, jnp.inf), axis=1),
        0.0)
    unsafe = ambiguous & (span > DEGENERACY_TOL_RY)
    safe = ambiguous & (span <= DEGENERACY_TOL_RY)
    return ambiguous, safe, span, unsafe, jnp.min(sel_scores, axis=1)


def _kpath_batch_kernel(mesh_xy: Mesh, route: str, kgrid_t: tuple[int, int, int],
                        ws_table: dict, states: int, nb_keep: int,
                        use_active: bool, active_on_device: bool,
                        n_qp_corrected: int, return_coeffs: bool,
                        ibz_unfold=None):
    """Module-level cached k-path solver kernel.

    On ``route == "q-batched"``, fuses ``hermitize + top_block_eigh +
    (select_active_eigenpairs when active_R stays on device) +
    _newton_inv_masked + sort + diagnostics`` inside ONE q-local
    ``shard_map(in_specs=P(('x','y'), ...))`` so neither ``top_block_eigh`` nor
    ``newton_inv`` emits any cross-rank collectives inside its ``while_loop``.
    """
    def _build():
        rep = NamedSharding(mesh_xy, P())
        q_mat = P(("x", "y"), None, None)
        q_eig = P(("x", "y"), None)
        q_sc = P(("x", "y"),)
        batch_mat_shard = NamedSharding(mesh_xy, q_mat)
        batch_eig_shard = NamedSharding(mesh_xy, q_eig)
        batch_vec_shard = NamedSharding(mesh_xy, q_mat)
        batch_scalar_shard = NamedSharding(mesh_xy, q_sc)
        axes = tuple(mesh_xy.axis_names)

        def _herm(m):
            return _herm_q_local(m)

        def _sort_keep(e_arr, vecs):
            order = jnp.argsort(e_arr, axis=1, stable=True)
            e_keep = jnp.take_along_axis(e_arr, order, axis=1)[:, :nb_keep]
            if not return_coeffs:
                return e_keep, None
            c_keep = jnp.take_along_axis(
                vecs, jnp.broadcast_to(order[:, None, :], vecs.shape),
                axis=2)[:, :, :nb_keep]
            return e_keep, c_keep

        if route == "q-batched":
            fused_active = bool(use_active and active_on_device)
            spilled_active = bool(use_active and not active_on_device)

            if fused_active:
                def _local_eigh(mat_fh_in, x0_l):
                    mat_fh = _herm(mat_fh_in)
                    values, vectors, steps_l, res_l = top_block_eigh(
                        mat_fh, x0_l, (0, nb_keep))
                    lam_phys, v_phys = values[:, :states], vectors[:, :, :states]
                    m_vec = lax.pmax(jnp.stack((
                        steps_l.astype(jnp.float64), res_l.astype(jnp.float64),
                    )), axis_name=axes)
                    return lam_phys, v_phys, m_vec[0].astype(jnp.int32), m_vec[1]

                def _local_active(lam_phys, v_phys, steps_g, res_g,
                                  mat_act_in, f_params_l, valid_l):
                    a_f, n_f, shift = f_params_l[0], f_params_l[1], f_params_l[2]
                    sel = select_active_eigenpairs(
                        lam_phys, v_phys, _herm(mat_act_in),
                        n_qp_corrected, n_physical=states, n_return=nb_keep,
                        return_vectors=return_coeffs)
                    (lam_sel, sel_scores, score_gap, score_tol,
                     cluster_lam, cluster_mask, min_out_lam) = sel[:7]
                    n_sel = int(lam_sel.shape[-1])
                    n_clus = int(cluster_lam.shape[-1])
                    lam_cat = jnp.concatenate(
                        (lam_sel.real, cluster_lam.real, min_out_lam.real[:, None]),
                        axis=-1)
                    e_cat, inv_res_l = _newton_inv_masked(
                        a_f, n_f, shift, lam_cat, mask=valid_l[:, None])
                    e_sel = e_cat[:, :n_sel]
                    cluster_e = e_cat[:, n_sel:n_sel + n_clus]
                    min_out_e = e_cat[:, n_sel + n_clus]
                    ret_e, c_ord = _sort_keep(e_sel, sel[7] if return_coeffs else None)
                    ambiguous, safe, span, unsafe, min_sel = _active_diag_metrics(
                        score_gap, score_tol, sel_scores, cluster_e, cluster_mask,
                        min_out_e, ret_e, valid_l=valid_l)
                    m_vec = lax.pmax(jnp.stack((
                        -jnp.min(jnp.where(valid_l, score_gap, jnp.inf)),
                        -jnp.min(jnp.where(valid_l, min_sel, jnp.inf)),
                        -jnp.min(jnp.where(valid_l, min_out_e - ret_e[:, -1], jnp.inf)),
                        jnp.max(jnp.where(valid_l, score_tol, -jnp.inf)),
                        jnp.max(jnp.where(valid_l, min_sel - score_gap, -jnp.inf)),
                        jnp.max(jnp.where(unsafe, span, 0.0)),
                        inv_res_l.astype(jnp.float64),
                    )), axis_name=axes)
                    d_sum = ordered_psum(jnp.stack((
                        jnp.sum(ambiguous.astype(jnp.float64)),
                        jnp.sum(safe.astype(jnp.float64)),
                    )), axes)
                    diag = jnp.stack((
                        -m_vec[0], m_vec[3], -m_vec[1], m_vec[4],
                        d_sum[0], d_sum[1], m_vec[5], -m_vec[2],
                    ))
                    res = (ret_e, c_ord) if return_coeffs else (ret_e,)
                    return res + (steps_g, res_g, m_vec[6], diag)

                _sharded_eigh = shard_map(
                    _local_eigh, mesh=mesh_xy,
                    in_specs=(q_mat, q_mat),
                    out_specs=(q_eig, q_mat, P(), P()),
                    check_vma=False)
                out_specs = ((q_eig, q_mat) if return_coeffs else (q_eig,)) + (P(),) * 4
                out_sh = ((batch_eig_shard, batch_vec_shard) if return_coeffs
                          else (batch_eig_shard,)) + (rep,) * 4
                _sharded_active = shard_map(
                    _local_active, mesh=mesh_xy,
                    in_specs=(q_eig, q_mat, P(), P(), q_mat, P(), q_sc),
                    out_specs=out_specs, check_vma=False)

                @partial(jax.jit, out_shardings=out_sh)
                def _kpath_q_fused(batch_k, fH_R, active_R, code, coeffs,
                                   columns, f_params, valid_mask):
                    # Sequential evaluation (ZERO jnp.stack((fH_R, active_R))):
                    # evaluate fH(q) + top_block_eigh, drop mat_fh_raw via an
                    # optimization_barrier, THEN evaluate active(q) reusing HBM.
                    mat_fh_raw = node_fourier(
                        batch_k, fH_R, code, ws_table, mesh_xy,
                        route="q-batched", hermitian=False)
                    x0 = jax.lax.with_sharding_constraint(
                        coarse_start_block(coeffs, kgrid_t, batch_k, columns,
                                           ibz_unfold=ibz_unfold),
                        batch_mat_shard)
                    lam_phys, v_phys, steps_g, res_g = _sharded_eigh(mat_fh_raw, x0)
                    lam_phys, v_phys, steps_g, res_g, batch_k_act = (
                        jax.lax.optimization_barrier(
                            (lam_phys, v_phys, steps_g, res_g, batch_k)))
                    mat_act_raw = node_fourier(
                        batch_k_act, active_R, code, ws_table, mesh_xy,
                        route="q-batched", hermitian=False)
                    valid_sh = jax.lax.with_sharding_constraint(
                        valid_mask, batch_scalar_shard)
                    return _sharded_active(
                        lam_phys, v_phys, steps_g, res_g,
                        mat_act_raw, f_params, valid_sh)
                return _kpath_q_fused

            def _local_q(mat_in, x0_l, *tail):
                mat_fh = _herm(mat_in)
                values, vectors, steps_l, res_l = top_block_eigh(
                    mat_fh, x0_l, (0, nb_keep))
                lam_phys, v_phys = values[:, :states], vectors[:, :, :states]
                if spilled_active:
                    m_vec = lax.pmax(jnp.stack((
                        steps_l.astype(jnp.float64), res_l.astype(jnp.float64),
                    )), axis_name=axes)
                    return lam_phys, v_phys, m_vec[0].astype(jnp.int32), m_vec[1]
                f_params_l, valid_l = tail
                a_f, n_f, shift = f_params_l[0], f_params_l[1], f_params_l[2]
                e_loc, inv_res_l = _newton_inv_masked(
                    a_f, n_f, shift, lam_phys.real, mask=valid_l[:, None])
                e_keep, c_keep = _sort_keep(e_loc, v_phys)
                m_vec = lax.pmax(jnp.stack((
                    steps_l.astype(jnp.float64), res_l.astype(jnp.float64),
                    inv_res_l.astype(jnp.float64),
                )), axis_name=axes)
                res = (e_keep, c_keep) if return_coeffs else (e_keep,)
                return res + (m_vec[0].astype(jnp.int32), m_vec[1], m_vec[2])

            in_specs = (q_mat, q_mat) if spilled_active else (q_mat, q_mat, P(), q_sc)
            if spilled_active:
                out_specs = (q_eig, q_mat, P(), P())
                out_sh = (batch_eig_shard, batch_vec_shard, rep, rep)
            else:
                out_specs = ((q_eig, q_mat) if return_coeffs else (q_eig,)) + (P(),) * 3
                out_sh = ((batch_eig_shard, batch_vec_shard) if return_coeffs
                          else (batch_eig_shard,)) + (rep,) * 3
            _sharded = shard_map(
                _local_q, mesh=mesh_xy, in_specs=in_specs,
                out_specs=out_specs, check_vma=False)

            @partial(jax.jit, out_shardings=out_sh)
            def _kpath_q(batch_k, *args):
                if spilled_active:
                    fH_R, code, coeffs, columns = args
                    tail = ()
                else:
                    fH_R, code, coeffs, columns, f_params, valid_mask = args
                    tail = (f_params, jax.lax.with_sharding_constraint(
                        valid_mask, batch_scalar_shard))
                mat_raw = node_fourier(
                    batch_k, fH_R, code, ws_table, mesh_xy,
                    route="q-batched", hermitian=False)
                x0 = jax.lax.with_sharding_constraint(
                    coarse_start_block(coeffs, kgrid_t, batch_k, columns,
                                       ibz_unfold=ibz_unfold),
                    batch_mat_shard)
                return _sharded(mat_raw, x0, *tail)
            return _kpath_q

        # Face route (mesh-distributed backup; accepts matching operand arity)
        keep_vecs = bool(use_active or return_coeffs)
        out_sh = ((batch_eig_shard, batch_vec_shard, rep, rep) if keep_vecs
                  else (batch_eig_shard, rep, rep))

        @partial(jax.jit, out_shardings=out_sh)
        def _kpath_face(batch_k, fH_R, *rest):
            if use_active and active_on_device:
                _active_R, code, coeffs, columns = rest[:4]
            else:
                code, coeffs, columns = rest[:3]

            def one(k):
                mat = node_fourier(k, fH_R, code, ws_table, mesh_xy, route="face")
                x0 = coarse_start_block(coeffs, kgrid_t, k, columns,
                                        ibz_unfold=ibz_unfold)
                values, vectors, steps, res = top_block_eigh(
                    mat, x0, (0, nb_keep), mesh_xy=mesh_xy)
                return values[:, :states], vectors[:, :, :states], steps, res

            values, vectors, steps, res = node_route_map("face", one, batch_k)
            return (values, vectors, steps, res) if keep_vecs else (values, steps, res)
        return _kpath_face

    ibz_key = ibz_unfold_cache_key(ibz_unfold)
    return _cached(("ht_kpath_batch", _mesh_key(mesh_xy), route, kgrid_t,
                    ws_table["_cache_key"], int(states), int(nb_keep),
                    bool(use_active), bool(active_on_device),
                    int(n_qp_corrected), bool(return_coeffs), ibz_key), _build)


def _kpath_stream_solve_kernel(mesh_xy: Mesh, route: str,
                               kgrid_t: tuple[int, int, int],
                               states: int, nb_keep: int,
                               use_active: bool, return_coeffs: bool,
                               ibz_unfold=None):
    """Cached solver kernel for Class-II 1-R streamed ``mat_fh`` batches.

    On ``q-batched``, donates ``mat_fh`` into ``_herm_q_local`` +
    ``top_block_eigh`` (strictly ``<= 2x fH_mat``).  On ``face``, runs explicit
    2D-sharded :func:`top_block_eigh` with ``P(..., 'y', None)`` vectors.
    """
    def _build():
        rep = NamedSharding(mesh_xy, P())
        q_mat = P(("x", "y"), None, None)
        q_eig = P(("x", "y"), None)
        q_sc = P(("x", "y"),)
        batch_mat_shard = NamedSharding(mesh_xy, q_mat)
        batch_eig_shard = NamedSharding(mesh_xy, q_eig)
        batch_vec_shard = NamedSharding(mesh_xy, q_mat)
        batch_scalar_shard = NamedSharding(mesh_xy, q_sc)
        face_shard = NamedSharding(mesh_xy, P(None, "x", "y"))
        axes = tuple(mesh_xy.axis_names)

        def _sort_keep(e_arr, vecs):
            order = jnp.argsort(e_arr, axis=1, stable=True)
            e_keep = jnp.take_along_axis(e_arr, order, axis=1)[:, :nb_keep]
            if not return_coeffs:
                return e_keep, None
            c_keep = jnp.take_along_axis(
                vecs, jnp.broadcast_to(order[:, None, :], vecs.shape),
                axis=2)[:, :, :nb_keep]
            return e_keep, c_keep

        if route == "q-batched":
            def _local_q(mat_in, x0_l, *tail):
                mat_fh = _herm_q_local(mat_in)
                values, vectors, steps_l, res_l = top_block_eigh(
                    mat_fh, x0_l, (0, nb_keep))
                lam_phys, v_phys = values[:, :states], vectors[:, :, :states]
                if use_active:
                    m_vec = lax.pmax(jnp.stack((
                        steps_l.astype(jnp.float64), res_l.astype(jnp.float64),
                    )), axis_name=axes)
                    return lam_phys, v_phys, m_vec[0].astype(jnp.int32), m_vec[1]
                f_params_l, valid_l = tail
                a_f, n_f, shift = f_params_l[0], f_params_l[1], f_params_l[2]
                e_loc, inv_res_l = _newton_inv_masked(
                    a_f, n_f, shift, lam_phys.real, mask=valid_l[:, None])
                e_keep, c_keep = _sort_keep(e_loc, v_phys)
                m_vec = lax.pmax(jnp.stack((
                    steps_l.astype(jnp.float64), res_l.astype(jnp.float64),
                    inv_res_l.astype(jnp.float64),
                )), axis_name=axes)
                res = (e_keep, c_keep) if return_coeffs else (e_keep,)
                return res + (m_vec[0].astype(jnp.int32), m_vec[1], m_vec[2])

            in_specs = (q_mat, q_mat) if use_active else (q_mat, q_mat, P(), q_sc)
            if use_active:
                out_specs = (q_eig, q_mat, P(), P())
                out_sh = (batch_eig_shard, batch_vec_shard, rep, rep)
            else:
                out_specs = ((q_eig, q_mat) if return_coeffs else (q_eig,)) + (P(),) * 3
                out_sh = ((batch_eig_shard, batch_vec_shard) if return_coeffs
                          else (batch_eig_shard,)) + (rep,) * 3
            _sharded = shard_map(
                _local_q, mesh=mesh_xy, in_specs=in_specs,
                out_specs=out_specs, check_vma=False)

            @partial(jax.jit, out_shardings=out_sh)
            def _solve_q(mat_raw, batch_k, coeffs, columns, *tail):
                mat_q = jax.lax.with_sharding_constraint(mat_raw, batch_mat_shard)
                x0 = jax.lax.with_sharding_constraint(
                    coarse_start_block(coeffs, kgrid_t, batch_k, columns,
                                       ibz_unfold=ibz_unfold),
                    batch_mat_shard)
                if use_active:
                    return _sharded(mat_q, x0)
                f_params, valid_mask = tail
                return _sharded(
                    mat_q, x0, f_params,
                    jax.lax.with_sharding_constraint(valid_mask, batch_scalar_shard))
            return _solve_q

        keep_vecs = bool(use_active or return_coeffs)
        out_sh = ((batch_eig_shard, batch_vec_shard, rep, rep) if keep_vecs
                  else (batch_eig_shard, rep, rep))

        @partial(jax.jit, out_shardings=out_sh)
        def _solve_face(mat_face, batch_k, coeffs, columns, *_tail):
            mat_s = jax.lax.with_sharding_constraint(mat_face, face_shard)

            def one(m_one, k_one):
                x0 = coarse_start_block(coeffs, kgrid_t, k_one, columns,
                                        ibz_unfold=ibz_unfold)
                values, vectors, steps, res = top_block_eigh(
                    m_one, x0, (0, nb_keep), mesh_xy=mesh_xy)
                return values[:, :states], vectors[:, :, :states], steps, res

            values, vectors, steps, res = node_route_map("face", one, mat_s, batch_k)
            return (values, vectors, steps, res) if keep_vecs else (values, steps, res)
        return _solve_face

    ibz_key = ibz_unfold_cache_key(ibz_unfold)
    return _cached(("ht_kpath_stream_solve", _mesh_key(mesh_xy), route, kgrid_t,
                    int(states), int(nb_keep), bool(use_active),
                    bool(return_coeffs), ibz_key), _build)


def _gather_path_energies_kernel(mesh_xy: Mesh):
    """Single final ``all_gather`` of ``(nq, nb_keep)`` path energies onto ``P()``."""
    def _build():
        rep = NamedSharding(mesh_xy, P())

        @partial(jax.jit, static_argnames=("nq",), out_shardings=rep)
        def _gather(batches, nq):
            return jnp.concatenate(batches, axis=0)[:nq]
        return _gather

    return _cached(("ht_gather_energies", _mesh_key(mesh_xy)), _build)


def _post_kpath_kernel(mesh_xy: Mesh, states: int, nb_keep: int,
                       use_active: bool, return_coeffs: bool):
    """Cached post-kpath Newton inverse + sorting kernel (rank-local q-sharded Newton)."""
    def _build():
        rep = NamedSharding(mesh_xy, P())
        q_eig, q_sc = P(("x", "y"), None), P(("x", "y"),)
        batch_eig_shard = NamedSharding(mesh_xy, q_eig)
        batch_vec_shard = NamedSharding(mesh_xy, P(("x", "y"), None, None))
        batch_scalar_shard = NamedSharding(mesh_xy, q_sc)
        axes = tuple(mesh_xy.axis_names)

        def _make_sharded_newton(is_2d: bool):
            spec = q_eig if is_2d else q_sc
            return shard_map(
                lambda y_l, fp, vl: (lambda e, r: (e, lax.pmax(r, axis_name=axes)))(
                    *_newton_inv_masked(fp[0], fp[1], fp[2], y_l.real,
                                        mask=vl[:, None] if is_2d else vl)),
                mesh=mesh_xy, in_specs=(spec, P(), q_sc),
                out_specs=(spec, P()), check_vma=False)

        _sharded_newton_2d = _make_sharded_newton(True)
        _sharded_newton_1d = _make_sharded_newton(False)
        out_sh = ((rep,) * (3 if use_active else 2)
                  + ((batch_vec_shard,) if return_coeffs else ()))

        def _order(energies, coefficient_batches, nq):
            if return_coeffs:
                return _order_path_state_carriers(
                    energies, coefficient_batches, nq, nb_keep, mesh_xy,
                    batch_eig_shard, batch_vec_shard)
            return jnp.sort(energies[:nq], axis=1)[:, :nb_keep], None

        if not use_active:
            @partial(jax.jit, static_argnames=("nq",), out_shardings=out_sh)
            def _post_kpath(batches, coefficient_batches, f_params, nq):
                lam = jax.lax.with_sharding_constraint(
                    jnp.concatenate(batches, axis=0)[:, :states], batch_eig_shard)
                valid = jax.lax.with_sharding_constraint(
                    jnp.arange(lam.shape[0]) < nq, batch_scalar_shard)
                energies, inv_res = _sharded_newton_2d(lam, f_params, valid)
                ret_e, c_ord = _order(energies, coefficient_batches, nq)
                return (ret_e, inv_res, c_ord) if return_coeffs else (ret_e, inv_res)
            return _post_kpath

        @partial(jax.jit, static_argnames=("nq",), out_shardings=out_sh)
        def _post_active_kpath(batches, selection, coefficient_batches, f_params, nq):
            lam_car = jax.lax.with_sharding_constraint(
                jnp.concatenate(batches, axis=0), batch_eig_shard)
            valid = jax.lax.with_sharding_constraint(
                jnp.arange(lam_car.shape[0]) < nq, batch_scalar_shard)
            sel_s = [jnp.concatenate(tuple(x[k] for x in selection), axis=0) for k in range(6)]
            energies, inv_res = _sharded_newton_2d(lam_car, f_params, valid)
            cluster_e_pad, cluster_res = _sharded_newton_2d(
                jax.lax.with_sharding_constraint(sel_s[3], batch_eig_shard), f_params, valid)
            min_out_e_pad, out_res = _sharded_newton_1d(
                jax.lax.with_sharding_constraint(sel_s[5], batch_scalar_shard), f_params, valid)
            ret_e, c_ord = _order(energies, coefficient_batches, nq)
            score_gap, score_tol = sel_s[1][:nq], sel_s[2][:nq]
            ambiguous, safe, span, unsafe, min_sel = _active_diag_metrics(
                score_gap, score_tol, sel_s[0][:nq], cluster_e_pad[:nq],
                sel_s[4][:nq], min_out_e_pad[:nq], ret_e)
            diagnostics = jnp.stack((
                jnp.min(score_gap), jnp.max(score_tol),
                jnp.min(min_sel), jnp.max(min_sel - score_gap),
                jnp.sum(ambiguous), jnp.sum(safe),
                jnp.max(jnp.where(unsafe, span, 0.0)),
                jnp.min(min_out_e_pad[:nq] - ret_e[:, -1]),
            ))
            out = (ret_e, jnp.maximum(jnp.maximum(inv_res, cluster_res), out_res), diagnostics)
            return out + (c_ord,) if return_coeffs else out
        return _post_active_kpath

    return _cached(("ht_post", _mesh_key(mesh_xy), int(states), int(nb_keep),
                    bool(use_active), bool(return_coeffs)), _build)


def h_transform(meta, ctilde, enk_sigma, wfn, kpath_data, log_fn, mesh_xy: Mesh,
                a_band_index: int | None = None,
                band_start: int = 0, n_return_bands: int | None = None,
                qp_corrected_band_range: tuple[int, int] | None = None,
                progress_fn=None, quality_record_fn=None, sym=None,
                return_coeffs: bool = False, B_at_mu=None,
                metal_efermi_ry: float | None = None,
                on_fH_built=None,
                use_active_projector: bool | None = None):
    """Band energies on ``kpath_data`` from the nodal fH (module docstring).

    ``B_at_mu`` (:class:`isdf.galerkin.NodalInterp`) supplies the node
    geometry of the per-pair Wigner–Seitz sums; it is required.

    The returned path energies are relative to a zero: the path maximum of
    the top occupied band (the VBM) by default, or ``metal_efermi_ry``
    (Ry, a metal's DFT E_F) as given, never re-derived on the path.
    ``result["energy_zero"]`` names which.
    """
    if B_at_mu is None:
        raise ValueError("h_transform: B_at_mu (the nodal geometry) is required")
    nk = int(meta.nkx * meta.nky * meta.nkz)
    states = ctilde.shape[1]
    rank = ctilde.shape[2]
    kgrid = (meta.nkx, meta.nky, meta.nkz)
    nb_keep = states if n_return_bands is None else int(n_return_bands)
    if nb_keep <= 0 or nb_keep > states:
        raise ValueError(
            f"htransform: n_return_bands={nb_keep} must be in [1, {states}] "
            "for the fitted Galerkin window.")
    fermi_band_idx = resolve_local_vbm_index(
        int(wfn.nelec), int(band_start), nb_keep)
    n_guard_bands = int(states) - nb_keep
    fit_start = int(band_start)
    fit_stop = fit_start + int(states)
    return_stop = fit_start + nb_keep
    require_qp_interior_margin = False
    if qp_corrected_band_range is not None:
        qp_start, qp_stop = map(int, qp_corrected_band_range)
        if qp_start != fit_start:
            raise ValueError(
                "htransform: authenticated QP corrected range must start at "
                f"the returned/fitted band start {fit_start}, found "
                f"[{qp_start},{qp_stop}).  A shifted active block needs an "
                "explicit returned-band offset; do not relabel it as a "
                "prefix.")
        if not (return_stop <= qp_stop <= fit_stop):
            raise ValueError(
                "htransform: the authenticated QP corrected range must "
                f"contain the returned window [{fit_start},{return_stop}) "
                "and remain inside the "
                f"fit [{fit_start},{fit_stop}); found [{qp_start},{qp_stop}).")
        if qp_stop < fit_stop and qp_stop == return_stop:
            raise ValueError(
                "htransform: a partial QP corrected block ending at "
                f"{qp_stop} has no corrected interior above the returned "
                f"window [{fit_start},{return_stop}).  Widen canonical QP "
                "U/E or return fewer bands; a DFT guard boundary may not "
                "coincide with the published boundary.")
        n_qp_corrected = qp_stop - qp_start
        n_corrected_margin = qp_stop - return_stop
        n_dft_guards = fit_stop - qp_stop
        # If every fitted state is QP corrected there is no active/DFT-guard
        # boundary: the incumbent full-H energy ordering is exact.  Otherwise
        # the same compact projector/FFT path selects the complete corrected
        # block and the returned-interior margin is logged below (diagnostic).
        active_band_range = (
            None if qp_stop == fit_stop else
            (qp_start - fit_start, qp_stop - fit_start))
        require_qp_interior_margin = active_band_range is not None
        log_fn(
            f"  [three-window] standalone htransform returns {nb_keep} "
            f"band(s) from [{fit_start},{return_stop}), authenticates "
            f"{n_qp_corrected} QP-corrected band(s) from "
            f"[{qp_start},{qp_stop}) ({n_corrected_margin} corrected "
            f"interior margin), and fits [{fit_start},{fit_stop}) "
            f"({n_dft_guards} outer DFT guard band(s)).")
    else:
        n_qp_corrected = nb_keep
        # Two-window DFT and diagonal --eqp-file runs have strictly monotone f(eps)
        # with NO mixed QP/DFT boundary, so skip the second dense (N_k, R, R)
        # active_R operator unless explicitly requested via use_active_projector=True.
        want_active = bool(use_active_projector) and bool(n_guard_bands)
        active_band_range = ((0, nb_keep) if want_active else None)
        log_fn(
            f"  [two-window] standalone htransform returns {nb_keep} band(s) "
            f"from absolute window [{fit_start}, {return_stop}) and fits "
            f"{states} band(s) ({n_guard_bands} guard band(s) above"
            + ("; active_R projector requested" if want_active
               else "; monotone f(eps) ordering, skipping redundant active_R")
            + ").")

    rep = NamedSharding(mesh_xy, P())  # fully replicated, used for diagnostics

    ibz_unfold = getattr(B_at_mu, "ibz_unfold", None)
    nk_in = int(ctilde.shape[0])
    coeffs = ctilde.reshape(nk_in, states, rank)
    _captured_q: list = []

    def _capture_quality(rec):
        _captured_q.append(rec)
        if quality_record_fn is not None:
            quality_record_fn(rec)

    with timing.section("ht.build_fH_R") as _sec_fh:
        fH_R, (a_f, n_f, shift), f_eps, active_R_handle = build_fH_R(
            coeffs, enk_sigma, kgrid, mesh_xy,
            a_band_index=a_band_index,
            active_band_range=active_band_range, log_fn=log_fn,
            quality_record_fn=_capture_quality,
            ibz_unfold=ibz_unfold)
        _sec_fh.watch(fH_R, f_eps)
    if on_fH_built is not None:
        _scale_b = states - 1 if a_band_index is None else int(a_band_index)
        on_fH_built(
            band_start=fit_start,
            f_transform={
                "scale_band_local": _scale_b,
                "shoulder_band_local": states - 1,
                "a_ry": float(a_f),
                "n": float(n_f),
                "shift_ry": float(shift),
            },
            quality_record=_captured_q[-1] if _captured_q else None,
            elapsed_s=_sec_fh.elapsed,
        )
    use_active = active_R_handle is not None
    active_on_device = isinstance(active_R_handle, jax.Array)

    def _release_handle(h):
        if h is None:
            return
        if is_host_spill(h):
            release_host_spill(h)
        elif isinstance(h, jax.Array) and not h.is_deleted():
            h.delete()

    try:
        # The top of the fit window is identically invisible to fH at the k where
        # it sets ``shift``.  Returning that band gives an arbitrary null-space
        # direction even when ctilde is exactly orthonormal.  The BSE consumer has
        # enforced this two-window contract since the fifth-wall diagnosis; the
        # standalone band writer must pass through the same gate before it can
        # publish a curve.
        from .bse_setup import _f_shoulder_gate
        _f_shoulder_gate(
            f_eps, 0, nb_keep, shift, log_fn, rank=rank,
            where="htransform")
        with timing.section("ht.ws_code_table"):
            # The Loewdin coefficients are orthonormal by construction (the
            # quadrature metric is folded into C), so fH_q needs no metric.
            log_fn(f"  [route] fH_q metric: identity (Loewdin nodal coefficients; "
                   f"no dense {rank}x{rank} identity object); per-node-pair WS images")

            ws_table = node_pair_table(B_at_mu, kgrid, mesh_xy)
            ws_code = ws_table["code"]

        stream_eval = bool(is_host_spill(fH_R) or is_host_spill(ws_code))

        # ── Kpath-batch processing ───────────────────────────────────────────
        batch_vec_shard = NamedSharding(mesh_xy, P(('x', 'y'), None, None))
        kgrid_t = tuple(int(v) for v in kgrid)
        _ibz_for_start = ibz_unfold if nk_in < nk else None

        def _kpath_program(route):
            return _kpath_batch_kernel(
                mesh_xy, route, kgrid_t, ws_table, int(states), int(nb_keep),
                bool(use_active), bool(active_on_device), int(n_qp_corrected),
                bool(return_coeffs),
                ibz_unfold=_ibz_for_start)

        def _kpath_stream_program(route):
            return _kpath_stream_solve_kernel(
                mesh_xy, route, kgrid_t, int(states), int(nb_keep),
                bool(use_active), bool(return_coeffs),
                ibz_unfold=_ibz_for_start)

        fermi_energy = float(wfn.efermi)
        energy_reference_ry = None
        kpath_frac, x_path, node_indices, node_labels, gamma_positions = kpath_data
        energies_on_path = None
        energies_sorted = None
        path_range = None
        gamma_exact = None
        coincident_path_indices = np.empty((0,), dtype=np.int32)
        coincident_coarse_indices = np.empty((0,), dtype=np.int32)
        coincident_exact = None
        coincident_max_abs_ry = None
        coincident_rms_ry = None
        coincident_worst_band = None
        coincident_top_max_abs_ry = None
        coincident_top_rms_ry = None
        coeffs_on_path = None
        layout_receipt = None

        if kpath_frac is not None:
            with timing.section("ht.kpath_prep"):
                ndev = spec_divisor(mesh_xy, P(('x', 'y'), None), axis=0)
                nq = int(kpath_frac.shape[0])
                from common.gpu_utils import shared_device_room
                from common.memory_plan import estimate_htransform_qbat_bytes
                from runtime.tiles import tile_units
                # Donated in-place _herm_q_local keeps <= 2x fH_mat live per q.
                _bytes_per_q_global = max(
                    1, 2 * 16 * int(rank) * int(rank)
                    + 5 * 16 * int(rank) * int(states + TOP_BLOCK_PAD))
                _bytes_per_q_dev = max(1, (_bytes_per_q_global + max(ndev, 1) - 1) // max(ndev, 1))
                _room = shared_device_room("htransform path q-batch")
                _room_f = float(_room) if isinstance(_room, (int, float, np.integer, np.floating)) else 0.0
                if _room_f > 0.0:
                    _raw_bs = max(1, min(nq, int(_room_f) // (5 * _bytes_per_q_dev)))
                else:
                    _raw_bs = int(tile_units(_bytes_per_q_dev, nq))
                _max_carrier = padded_axis(
                    nq, mesh_xy, name="htransform q batch cap",
                    spec=P(("x", "y"), None), axis=0).carrier
                batch_size = min(
                    _max_carrier,
                    padded_axis(
                        _raw_bs, mesh_xy, name="htransform q batch",
                        spec=P(("x", "y"), None), axis=0).carrier)
                n_pad = padded_axis(
                    nq, batch_size, name="htransform path-q carrier").pad
                _k_np = (np.asarray(kpath_frac, dtype=np.float64) + 0.5) % 1.0 - 0.5
                wrapped_pad_np = (
                    np.pad(_k_np, ((0, int(n_pad)), (0, 0))) if n_pad else _k_np)
                wrapped_k = device_put_process_local(wrapped_pad_np, rep)
                nq_padded = int(wrapped_pad_np.shape[0])
                valid_mask = device_put_process_local(
                    (np.arange(nq_padded, dtype=np.int32) < nq), rep)
                columns = device_put_process_local(start_columns(
                    rank, int(coeffs.shape[1])), rep)
                f_params_dev = device_put_process_local(
                    np.array([a_f, n_f, shift], dtype=np.float64), rep)

                analytic_qbat_bytes, analytic_qbat_new = estimate_htransform_qbat_bytes(
                    rank=int(rank),
                    t_carrier=0,
                    nb_co=int(states),
                    bs=int(batch_size),
                    ndev=int(ndev),
                    nk_co=(1 if stream_eval else int(nk) * (2 if (use_active and active_on_device) else 1)),
                    use_grid_fft=False,
                    top_block_pad=TOP_BLOCK_PAD,
                )
                _force_face = should_force_face_route(analytic_qbat_new, _room_f)
                if _force_face:
                    log_fn(
                        f"  htransform: routing kpath fH(q) to 'face' (q-batched workspace "
                        f"{analytic_qbat_new / 1e9:.2f} GB, total {analytic_qbat_bytes / 1e9:.2f} GB "
                        f"vs {_room_f / 1e9:.2f} GB room)")
                _ibz_key = None if _ibz_for_start is None else ibz_unfold_cache_key(_ibz_for_start)
                if stream_eval:
                    _probe_mat_sh = (
                        NamedSharding(mesh_xy, P(None, "x", "y"))
                        if _force_face else batch_vec_shard)
                    _probe_mat = jax.ShapeDtypeStruct(
                        (batch_size, rank, rank), ctilde.dtype,
                        sharding=_probe_mat_sh)
                    if use_active:
                        stream_probe = (
                            _probe_mat, wrapped_k[:batch_size], coeffs, columns)
                    else:
                        stream_probe = (
                            _probe_mat, wrapped_k[:batch_size], coeffs, columns,
                            f_params_dev, valid_mask[:batch_size])
                    route, _kpath_batch = admit_node_route(
                        f"htransform path fH(q) 1-R streamed top block ({rank}^2)",
                        _kpath_stream_program,
                        stream_probe,
                        rank=rank, mesh_xy=mesh_xy,
                        routes=("face",) if _force_face else NODE_ROUTES,
                        cache_key=("ht_kpath_stream", _mesh_key(mesh_xy),
                                   kgrid_t, int(states), int(nb_keep),
                                   bool(use_active), bool(return_coeffs), _ibz_key),
                        analytic_bytes=None if _force_face else analytic_qbat_bytes)
                    fused_one_pass = (route == "q-batched") and (not use_active)
                else:
                    if not use_active:
                        probe_operands = (
                            wrapped_k[:batch_size], fH_R, ws_code, coeffs, columns,
                            f_params_dev, valid_mask[:batch_size])
                    elif active_on_device:
                        probe_operands = (
                            wrapped_k[:batch_size], fH_R, active_R_handle, ws_code,
                            coeffs, columns, f_params_dev, valid_mask[:batch_size])
                    else:
                        probe_operands = (
                            wrapped_k[:batch_size], fH_R, ws_code, coeffs, columns)
                    route, _kpath_batch = admit_node_route(
                        f"htransform path fH(q) top block ({rank}^2)", _kpath_program,
                        probe_operands,
                        rank=rank, mesh_xy=mesh_xy,
                        routes=("face",) if _force_face else NODE_ROUTES,
                        cache_key=("ht_kpath", _mesh_key(mesh_xy),
                                   kgrid_t, int(states),
                                   int(nb_keep), bool(use_active), bool(active_on_device),
                                   int(n_qp_corrected), bool(return_coeffs),
                                   ws_table["_cache_key"], _ibz_key),
                        analytic_bytes=None if _force_face else analytic_qbat_bytes)
                    fused_one_pass = (route == "q-batched") and (
                        (not use_active) or active_on_device)
                layout_receipt = (
                    "face (dist-eigh)" if route == "face"
                    else f"q-batched (compact, qc={batch_size})"
                )
                log_fn(f"  layout  {layout_receipt}")
                log_fn(
                    f"  kpath fH(q) route {route}: q-batch={batch_size}, ndev={ndev}, "
                    + (f"whole ({rank}, {rank}) matrices/device="
                       f"{batch_size // ndev}"
                       + (" [q-local shard_map fused]" if fused_one_pass else "")
                       if route == "q-batched" else
                       f"one q at a time, ({rank}, {rank}) tiled over the mesh")
                    + (" [Class-II 1-R streamed]" if stream_eval else ""))
            with timing.section("ht.kpath_loop"):
                lambda_q_list = []
                active_selection_list = []
                physical_eigenpairs = []
                path_coeff_chunks = []
                fused_diag_list = []
                fused_inv_res_list = []
                from common.progress import LoopProgress
                _lbls = [str(lbl).strip() for lbl in (node_labels or ()) if str(lbl).strip()]
                _path_tag = "-".join(_lbls) if _lbls else f"{nq} k-points"
                _path_progress = LoopProgress(
                    nq, progress_fn or (lambda *_: None),
                    title=f"band interpolation along {_path_tag}",
                    item_name="k-point", max_updates=min(nq, 12),
                    enabled=(progress_fn is not None and jax.process_index() == 0),
                    quiet_single=False).start()
                block_stats = []
                prev_pending = None
                for i in range(0, nq_padded, batch_size):
                    bk = wrapped_k[i:i + batch_size]
                    if stream_eval:
                        # Class-II 1-R host-staged stream: 1 pass over R updates all b_q matrices.
                        mat_b = node_fourier_1r_stream(
                            bk, fH_R, ws_code, ws_table, mesh_xy,
                            route=route, hermitian=(route == "face"))
                        if use_active:
                            out_b = _kpath_batch(mat_b, bk, coeffs, columns)
                        else:
                            out_b = _kpath_batch(
                                mat_b, bk, coeffs, columns,
                                f_params_dev, valid_mask[i:i + batch_size])
                        jax.block_until_ready(out_b)
                        if isinstance(mat_b, jax.Array) and not mat_b.is_deleted():
                            mat_b.delete()
                        if fused_one_pass:
                            if return_coeffs:
                                e_b, c_b, steps, res, inv_r = out_b
                                lambda_q_list.append(e_b)
                                path_coeff_chunks.append(c_b)
                            else:
                                e_b, steps, res, inv_r = out_b
                                lambda_q_list.append(e_b)
                            block_stats.append((steps, res))
                            fused_inv_res_list.append(inv_r)
                        elif use_active:
                            *batch_out, steps, res = out_b
                            block_stats.append((steps, res))
                            physical_eigenpairs.append(tuple(batch_out))
                        else:
                            *batch_out, steps, res = out_b
                            block_stats.append((steps, res))
                            if return_coeffs:
                                lambda_q_list.append(batch_out[0])
                                path_coeff_chunks.append(batch_out[1][:, :, :states])
                            else:
                                lambda_q_list.append(batch_out[0])
                    elif not use_active:
                        out_b = _kpath_batch(
                            bk, fH_R, ws_code, coeffs, columns,
                            f_params_dev, valid_mask[i:i + batch_size])
                        if prev_pending is not None:
                            jax.block_until_ready(prev_pending)
                        prev_pending = out_b
                        if fused_one_pass:
                            if return_coeffs:
                                e_b, c_b, steps, res, inv_r = out_b
                                lambda_q_list.append(e_b)
                                path_coeff_chunks.append(c_b)
                            else:
                                e_b, steps, res, inv_r = out_b
                                lambda_q_list.append(e_b)
                            block_stats.append((steps, res))
                            fused_inv_res_list.append(inv_r)
                        else:
                            *batch_out, steps, res = out_b
                            block_stats.append((steps, res))
                            if return_coeffs:
                                lambda_q_list.append(batch_out[0])
                                path_coeff_chunks.append(batch_out[1][:, :, :states])
                            else:
                                lambda_q_list.append(batch_out[0])
                    elif active_on_device:
                        out_b = _kpath_batch(
                            bk, fH_R, active_R_handle, ws_code, coeffs, columns,
                            f_params_dev, valid_mask[i:i + batch_size])
                        if prev_pending is not None:
                            jax.block_until_ready(prev_pending)
                        prev_pending = out_b
                        if fused_one_pass:
                            if return_coeffs:
                                e_b, c_b, steps, res, inv_r, diag_b = out_b
                                lambda_q_list.append(e_b)
                                path_coeff_chunks.append(c_b)
                            else:
                                e_b, steps, res, inv_r, diag_b = out_b
                                lambda_q_list.append(e_b)
                            block_stats.append((steps, res))
                            fused_inv_res_list.append(inv_r)
                            fused_diag_list.append(diag_b)
                        else:
                            *batch_out, steps, res = out_b
                            block_stats.append((steps, res))
                            physical_eigenpairs.append(tuple(batch_out))
                    else:
                        *batch_out, steps, res = _kpath_batch(
                            bk, fH_R, ws_code, coeffs, columns)
                        batch_pair = tuple(batch_out)
                        if prev_pending is not None:
                            jax.block_until_ready(prev_pending)
                        prev_pending = batch_pair
                        block_stats.append((steps, res))
                        physical_eigenpairs.append(batch_pair)
                    _batch_valid = max(0, min(batch_size, nq - i))
                    if _batch_valid > 0:
                        _path_progress.step(count=_batch_valid)
                if prev_pending is not None:
                    jax.block_until_ready(prev_pending)
                    prev_pending = None
                _stats_host = jax.device_get(block_stats)
                log_top_block(log_fn, "htransform path", states,
                              [s for s, _ in _stats_host],
                              [r for _, r in _stats_host])
                if use_active and not fused_one_pass:
                    # Release fH_R before scoring active_R in the second pass.
                    _release_handle(fH_R)
                    fH_R = None
                    active_stream = bool(is_q_spill(active_R_handle) or is_host_spill(ws_code))
                    if active_stream:
                        log_fn(
                            "  [route] released fH_R; streaming 1-R active_R to score "
                            "retained fitted-state eigenspaces in a second path pass")
                        _active_stream_fn = _active_stream_solve_kernel(
                            mesh_xy, route, n_qp_corrected, states, nb_keep, return_coeffs)
                        for i, (values, vectors) in zip(
                                range(0, nq_padded, batch_size), physical_eigenpairs):
                            act_b = node_fourier_1r_stream(
                                wrapped_k[i:i + batch_size], active_R_handle, ws_code,
                                ws_table, mesh_xy, route=route,
                                hermitian=(route == "face"))
                            batch_result = _active_stream_fn(values, vectors, act_b)
                            jax.block_until_ready(batch_result)
                            if isinstance(act_b, jax.Array) and not act_b.is_deleted():
                                act_b.delete()
                            lambda_q_list.append(batch_result[0])
                            if return_coeffs:
                                active_selection_list.append(batch_result[1:-1])
                                path_coeff_chunks.append(batch_result[-1])
                            else:
                                active_selection_list.append(batch_result[1:])
                        _release_handle(active_R_handle)
                        active_R_handle = None
                    else:
                        if active_on_device:
                            active_R = active_R_handle
                        else:
                            active_R = restore_from_host(active_R_handle)
                            jax.block_until_ready(active_R)
                        active_R_handle = None
                        log_fn(
                            "  [route] released fH_R before active_R restore; scoring "
                            "retained fitted-state eigenspaces in a second path pass")
                        _active_kpath_batch = _active_kpath_kernel(
                            mesh_xy, route, ws_table, n_qp_corrected, states, nb_keep,
                            return_coeffs)
                        prev_act = None
                        for i, (values, vectors) in zip(
                                range(0, nq_padded, batch_size), physical_eigenpairs):
                            batch_result = _active_kpath_batch(
                                wrapped_k[i:i + batch_size], values, vectors, active_R,
                                ws_code)
                            if prev_act is not None:
                                jax.block_until_ready(prev_act)
                            prev_act = batch_result
                            lambda_q_list.append(batch_result[0])
                            if return_coeffs:
                                active_selection_list.append(batch_result[1:-1])
                                path_coeff_chunks.append(batch_result[-1])
                            else:
                                active_selection_list.append(batch_result[1:])
                        if prev_act is not None:
                            jax.block_until_ready(prev_act)
                        _release_handle(active_R)
                        del active_R
                else:
                    _release_handle(fH_R)
                    fH_R = None
                    _release_handle(active_R_handle)
                    active_R_handle = None
            with timing.section("ht.post_kpath"):
                if fused_one_pass:
                    energies_sorted_jax = _gather_path_energies_kernel(mesh_xy)(
                        tuple(lambda_q_list), int(nq))
                    coeffs_on_path = (
                        concatenate_sharded_axis(
                            tuple(path_coeff_chunks), 0, mesh_xy, batch_vec_shard.spec)
                        if return_coeffs else None)
                    inverse_residual = float(np.max(jax.device_get(fused_inv_res_list)))
                    if use_active:
                        diag_arr = np.asarray(jax.device_get(fused_diag_list), dtype=np.float64)
                        min_score_gap = float(np.min(diag_arr[:, 0]))
                        max_score_tol = float(np.max(diag_arr[:, 1]))
                        min_selected_character = float(np.min(diag_arr[:, 2]))
                        max_rejected_character = float(np.max(diag_arr[:, 3]))
                        n_ambiguous = float(np.sum(diag_arr[:, 4]))
                        n_degenerate_safe = float(np.sum(diag_arr[:, 5]))
                        max_unsafe_energy_span = float(np.max(diag_arr[:, 6]))
                        min_returned_interior_margin = float(np.min(diag_arr[:, 7]))
                else:
                    _post_fn = _post_kpath_kernel(
                        mesh_xy, int(states), int(nb_keep), use_active, return_coeffs)
                    if not use_active:
                        post_result = _post_fn(
                            tuple(lambda_q_list), tuple(path_coeff_chunks),
                            f_params_dev, int(nq))
                        energies_sorted_jax, inverse_residual = post_result[:2]
                        coeffs_on_path = post_result[2] if return_coeffs else None
                    else:
                        post_result = _post_fn(
                            tuple(lambda_q_list), tuple(active_selection_list),
                            tuple(path_coeff_chunks), f_params_dev, int(nq))
                        (energies_sorted_jax, inverse_residual,
                         selection_diagnostics) = post_result[:3]
                        coeffs_on_path = post_result[3] if return_coeffs else None
                        (min_score_gap, max_score_tol, min_selected_character,
                         max_rejected_character, n_ambiguous, n_degenerate_safe,
                         max_unsafe_energy_span,
                         min_returned_interior_margin) = map(
                             float, np.asarray(jax.device_get(selection_diagnostics)))
                if use_active:
                    log_fn(
                        "  [gate] active/guard character selection: "
                        f"min score gap={min_score_gap:.6e} (max numerical floor "
                        f"{max_score_tol:.6e}); min selected character="
                        f"{min_selected_character:.6e}, max first-rejected "
                        f"character={max_rejected_character:.6e}; "
                        f"numerically tied q={int(n_ambiguous)}, of which "
                        f"energy-degenerate-safe={int(n_degenerate_safe)}")
                    if require_qp_interior_margin:
                        log_fn(
                            "  [gate] authenticated QP returned-interior margin: "
                            f"min(nonreturned fitted energy) - max(returned energy)="
                            f"{min_returned_interior_margin:.6e} Ry (must exceed "
                            f"{DEGENERACY_TOL_RY:.6e} Ry); corrected="
                            f"{n_qp_corrected}, returned={nb_keep}, fitted={states}")
                    if max_unsafe_energy_span > DEGENERACY_TOL_RY:
                        raise ValueError(
                            "htransform active-subspace selection is numerically "
                            "underdetermined: the active/guard character boundary is "
                            "unresolved while the complete score-tied boundary "
                            "cluster spans up to "
                            f"{max_unsafe_energy_span:.6e} Ry, above the canonical "
                            f"multiplet tolerance {DEGENERACY_TOL_RY:.6e} Ry.  "
                            "Supply QP U/E through every interleaving guard or widen "
                            "the active state block; do not publish a round-off-chosen "
                            "band assignment.")
                    if (require_qp_interior_margin
                            and min_returned_interior_margin <= DEGENERACY_TOL_RY):
                        log_fn(
                            "  [note] returned QP bands interleave in energy with "
                            "non-returned fitted states (margin "
                            f"{min_returned_interior_margin:.6e} Ry); selection is by "
                            "active character, so the published bands are unaffected")
                energies_on_path = energies_sorted_jax
                require_newton_converged(
                    float(inverse_residual), where="htransform path")
                log_fn(f"  [gate] _post_kpath out spec: "
                       f"{energies_sorted_jax.sharding.spec} "
                       f"(must be P() — a q-sharded fetch dies at P>1)")
                energies_sorted = gather_to_host(energies_sorted_jax)
            with timing.section("ht.kpath_host_tail"):
                fermi_energy = (float(np.max(energies_sorted[:, fermi_band_idx]))
                                if metal_efermi_ry is None
                                else float(metal_efermi_ry))
                energy_reference_ry = fermi_energy
                if not np.all(np.isfinite(_k_np)):
                    raise ValueError(
                        "htransform path contains non-finite crystal coordinates; "
                        "coarse/path identity cannot be measured.")
                labelled_gamma_positions = tuple(int(i) for i in gamma_positions)
                if not gamma_positions:
                    # Label-less path: nearest-to-Γ point, EXCLUDING the batch pad
                    # rows (they are exact zeros and would win the tie on any path
                    # that does not start at Γ).  Host numpy — two values for a log
                    # line and the plot markers, no reason for two eager XLA modules.
                    gamma_positions = [int(np.argmin(np.linalg.norm(_k_np, axis=1)))]

                # Every actual path/coarse coincidence, through the symmetry
                # service's periodic coordinate owner.  This replaces the old
                # ``enk_sigma[:, 0] == Gamma`` assumption, which was false on a
                # shifted mesh and observed only one point even on an unshifted one.
                # It is a receipt rather than an accuracy refusal: the nodal basis is
                # exact on the coarse grid, so a path point on it reads rounding.
                if sym is not None:
                    path_rows = []
                    coarse_rows = []
                    for iq, q_frac in enumerate(_k_np):
                        try:
                            ik_coarse = int(sym.find_qpoint_index(q_frac))
                        except ValueError:
                            continue
                        path_rows.append(iq)
                        coarse_rows.append(ik_coarse)
                    coincident_path_indices = np.asarray(path_rows, dtype=np.int32)
                    coincident_coarse_indices = np.asarray(
                        coarse_rows, dtype=np.int32)

                if coincident_path_indices.size:
                    enk_host = (enk_sigma if isinstance(enk_sigma, np.ndarray)
                                else np.asarray(gather_to_host(enk_sigma), dtype=np.float64))
                    # Match the publication route exactly.  With an active/DFT-guard
                    # boundary it selects the COMPLETE authenticated corrected block
                    # before returning its lowest interior; without that boundary it
                    # energy-orders the whole fitted Hamiltonian.
                    n_reference_candidates = (
                        states if not use_active else n_qp_corrected)
                    candidate = enk_host[
                        :n_reference_candidates, coincident_coarse_indices].T
                    coincident_exact = np.sort(candidate, axis=1)[:, :nb_keep]
                    coincident_delta = (
                        energies_sorted[coincident_path_indices] - coincident_exact)
                    coincident_max_abs_ry = float(np.max(np.abs(coincident_delta)))
                    coincident_rms_ry = float(np.sqrt(np.mean(
                        np.square(coincident_delta))))
                    worst_flat = int(np.argmax(np.abs(coincident_delta)))
                    worst_match, worst_band = np.unravel_index(
                        worst_flat, coincident_delta.shape)
                    coincident_worst_band = int(band_start) + int(worst_band) + 1
                    top_slice = coincident_delta[:, -min(4, nb_keep):]
                    coincident_top_max_abs_ry = float(np.max(np.abs(top_slice)))
                    coincident_top_rms_ry = float(np.sqrt(np.mean(np.square(top_slice))))
                    log_fn(
                        "  [receipt] path/coarse coincidences: "
                        f"{coincident_path_indices.size} path row(s), "
                        f"max|Delta E|={coincident_max_abs_ry:.6e} Ry, "
                        f"RMS={coincident_rms_ry:.6e} Ry; worst path row "
                        f"{int(coincident_path_indices[worst_match])}, coarse row "
                        f"{int(coincident_coarse_indices[worst_match])}, returned "
                        f"band {int(worst_band)}")

                    # Plot an exact Gamma marker only when a Gamma-labelled path row
                    # is also the coarse mesh's periodic Gamma row.  A nearest path
                    # point or row zero is not an exact Gamma reference.
                    try:
                        coarse_gamma = int(sym.find_qpoint_index(
                            np.zeros(3, dtype=np.float64)))
                    except ValueError:
                        coarse_gamma = None
                    match_by_path = dict(zip(
                        coincident_path_indices.tolist(),
                        coincident_coarse_indices.tolist()))
                    for gamma_path in labelled_gamma_positions:
                        if match_by_path.get(gamma_path) == coarse_gamma:
                            match_row = int(np.where(
                                coincident_path_indices == gamma_path)[0][0])
                            gamma_exact = coincident_exact[match_row].copy()
                            break
                else:
                    log_fn(
                        "  [receipt] path/coarse coincidences: none; no nearest-point "
                        "value is labelled exact")
                # Shift all reported energies so the zero (VBM, or a metal's DFT
                # E_F) is at 0
                if energies_on_path is not None:
                    energies_on_path = energies_on_path - fermi_energy
                if energies_sorted is not None:
                    energies_sorted = energies_sorted - fermi_energy
                if gamma_exact is not None:
                    gamma_exact = gamma_exact - fermi_energy
                if coincident_exact is not None:
                    coincident_exact = coincident_exact - fermi_energy
                # Recompute path range after shift and report
                path_range = (float(energies_sorted.min()), float(energies_sorted.max()))
                log_fn(
                    f"Path energy range: {path_range[0] * RYD_TO_EV:.5f} to "
                    f"{path_range[1] * RYD_TO_EV:.5f} eV "
                    + ("(VBM@0)" if metal_efermi_ry is None else "(E_F (DFT)@0)"))
                # Gamma deltas (in meV) remain unchanged by uniform shift.  Unlike
                # the old receipt this is emitted only for an authenticated
                # path/coarse Gamma coincidence.
                if gamma_exact is not None:
                    gamma_path = next(
                        i for i in labelled_gamma_positions
                        if i in coincident_path_indices.tolist()
                        and coincident_coarse_indices[
                             np.where(coincident_path_indices == i)[0][0]]
                         == coarse_gamma)
                    delta = ((energies_sorted[gamma_path] - gamma_exact)
                             * RYD_TO_EV * 1000.0)
                    log_fn("Γ Δε (meV): "
                           + ", ".join(f"{d:+.2f}" for d in delta[:6]))
                # After shifting, the Fermi level indicator is at 0
                fermi_energy = 0.0
            _path_progress.finish(details=(
                ("bands", f"{nb_keep} interpolated ({n_guard_bands} guard)"),
            ))
    finally:
        _release_handle(fH_R)
        _release_handle(active_R_handle)

    return {
        "nk_total": nk,
        "nb_keep": nb_keep,
        "nb_fit": int(states),
        "band_start": int(band_start),
        "n_guard_bands": n_guard_bands,
        "path_progress_emitted": bool(progress_fn is not None and kpath_frac is not None),
        # Ry.  The exact pre-shift path VBM subtracted from every returned
        # path-energy carrier, or None when no path was requested.
        "energy_reference_ry": energy_reference_ry,
        "energy_zero": "VBM" if metal_efermi_ry is None else "E_F (DFT)",
        "fermi_energy": fermi_energy,
        "energies_on_path": energies_on_path,
        "energies_sorted": energies_sorted,
        "path_range": path_range,
        "gamma_exact": gamma_exact,
        "f_transform": {
            "a_ry": float(a_f),
            "n": float(n_f),
            "shift_ry": float(shift),
            "scale_band_local": int(
                states - 1 if a_band_index is None else a_band_index),
            "shoulder_band_local": int(states - 1),
        },
        "coincident_path_indices": coincident_path_indices,
        "coincident_coarse_indices": coincident_coarse_indices,
        "coincident_exact": coincident_exact,
        "coincident_max_abs_ry": coincident_max_abs_ry,
        "coincident_rms_ry": coincident_rms_ry,
        "coincident_worst_band": coincident_worst_band,
        "coincident_top_max_abs_ry": coincident_top_max_abs_ry,
        "coincident_top_rms_ry": coincident_top_rms_ry,
        "coeffs_on_path": coeffs_on_path,
        "coeffs_on_path_count": (
            int(kpath_frac.shape[0])
            if return_coeffs and kpath_frac is not None else None),
        "kpath_data": (kpath_frac, x_path, node_indices, node_labels, gamma_positions),
        "layout": layout_receipt,
    }
