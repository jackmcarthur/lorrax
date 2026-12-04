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
    fit_galerkin_basis,
    galerkin_rank_record,
    read_galerkin_basis,
    write_galerkin_basis,
)
from common.fft_helpers import (
    FLAT_K_FFT_VALUE_RTOL,
    make_flat_k_ifftn,
    make_local_flat_k_fftn,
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
                              pair_ws_fold_box, pair_ws_grid_plan,
                              pair_ws_images, pair_ws_local_codes)
from common.collectives import (
    device_put_process_local,
    gather_to_host,
    restore_from_host,
    spill_to_host,
    to_transpose_partner,
    transpose_xy,
)
from runtime.padding import padded_axis
from distrib_la import batched_chol_qr2, eigh_local, mesh_key as _mesh_key

logger = get_logger(__name__)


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


# The deck's own Galerkin basis artifact, resolved beside the input deck.
# A QP run reuses a DFT fit only when this file (or a link the user placed
# here) carries the exact provenance; no other directory is searched.
GALERKIN_BASIS_FILE = "galerkin_dft.h5"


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


def htransform_nodes(wfn, centroid_indices, band_range, *, wfn_path: str,
                     basis_path: str | None, log_fn=None):
    """The node set of the nodal basis, ``(n, 3)`` FFT-grid indices.

    ``want = NODES_PER_FITTED_BAND x fitted bands`` (owner rule: the fit's
    cost must not grow with the ISDF bundle).  Up to ``KMEANS_ABOVE x want``
    centroids the nodes are the ISDF centroids (a selection that drops a few
    percent saves nothing and worsens the metric); above it an orbit-closed,
    charge-density-weighted k-means selection of ``want`` points with the
    existing centroid machinery (``centroid.kmeans_cli.orbit_kmeans_points``:
    the crystal's symmetries, fit window = the fitted bands on both legs),
    cached beside the basis artifact as
    ``galerkin_nodes_<N>_b<b0>-<b1>_<wfn>_<params>.txt`` (``params``: a hash
    of the selector, its version, the k-means version
    ``centroid.kmeans_isdf.KMEANS_VERSION`` and the arguments) and reused
    when all of them match.  Rank 0 decides the cache hit, and rank 0's node
    set reaches every rank through ``common.collectives.rank0_read``, on a
    hit and after a fresh selection alike (the k-means need not be bitwise
    identical across ranks).  Every rank must enter.
    """
    import hashlib
    import json
    from centroid.kmeans_isdf import KMEANS_VERSION
    from common.collectives import rank0_atomic_file_transaction, rank0_read
    from common.parallel_transport import wfn_fingerprint
    from isdf.galerkin import (KMEANS_ABOVE, NODE_SELECTION_VERSION,
                               NODES_PER_FITTED_BAND)
    log = log_fn if log_fn is not None else (lambda *a, **k: None)
    centroids = np.asarray(centroid_indices, dtype=np.int64).reshape(-1, 3)
    b0, b1 = (int(v) for v in band_range)
    want = NODES_PER_FITTED_BAND * (b1 - b0)
    if centroids.shape[0] <= KMEANS_ABOVE * want:
        return centroids
    params = dict(selector="centroid.kmeans_cli.orbit_kmeans_points",
                  version=NODE_SELECTION_VERSION, kmeans=KMEANS_VERSION,
                  n_points=want, orbit=True, rho_power=1, seed=0,
                  fit_window=[[b0, b1], [b0, b1]])
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()
                         ).hexdigest()[:10]
    tag = f"{want}_b{b0}-{b1}_{wfn_fingerprint(wfn)[:12]}_{key}"
    cache = (os.path.join(os.path.dirname(os.path.abspath(basis_path)),
                          f"galerkin_nodes_{tag}.txt")
             if basis_path is not None else None)
    as_nodes = lambda rows: np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    if cache is not None:
        rows = rank0_read(cache, stage="htransform_nodes/reuse",
                          read=lambda: _node_rows(cache))
        if rows is not None:
            nodes = as_nodes(rows)
            log(f"  [nodes] REUSED {cache}: {nodes.shape[0]} k-means nodes "
                f"for {b1 - b0} fitted bands (N_mu {centroids.shape[0]})")
            return nodes
    from centroid.kmeans_cli import orbit_kmeans_points
    t0 = time.perf_counter()
    local = as_nodes(orbit_kmeans_points(
        wfn_path, want, fit_window=((b0, b1), (b0, b1))))
    if cache is None:
        nodes = as_nodes(rank0_read(f"{wfn_path}:htransform_nodes",
                                    stage="htransform_nodes/broadcast",
                                    read=local.tolist))
    else:
        header = (f"htransform nodes: orbit-closed k-means (symmetric, rho-power "
                  f"1, fit window {b0}:{b1},{b0}:{b1}), requested {want}; FFT "
                  f"indices; WFN {wfn_fingerprint(wfn)}; selector {params}")

        def check(path):
            if not np.array_equal(np.loadtxt(path, dtype=np.int64, ndmin=2),
                                  local):
                raise ValueError(f"htransform node cache {path} does not "
                                 "read back as written")

        rank0_atomic_file_transaction(
            cache, stage="htransform_nodes/publish",
            write=lambda path: np.savetxt(path, local, fmt="%d", header=header),
            validate_file=check)
        nodes = as_nodes(rank0_read(cache, stage="htransform_nodes/read",
                                    read=lambda: _node_rows(cache)))
    log(f"  [nodes] k-means: {nodes.shape[0]} orbit-closed nodes for "
        f"{b1 - b0} fitted bands ({NODES_PER_FITTED_BAND} per band) instead "
        f"of the {centroids.shape[0]} ISDF centroids, "
        f"{time.perf_counter() - t0:.1f} s")
    return nodes


def streaming_galerkin_solve(wfn, sym, meta, centroid_indices, mesh_xy: Mesh,
                             band_range: tuple[int, int],
                             log_fn=None,
                             band_chunk_size: int = 64,
                             bispinor: bool = False,
                             qr_eps: float = 1.0e-3,
                             basis_path: str | None = None,
                             rank_record_fn=None, *,
                             wfn_path: str | None = None):
    """Resolve htransform policy around the reusable nodal fit service.

    The nodes are :func:`htransform_nodes` (``wfn_path`` is the WFN file the
    k-means reads when the bundle has more centroids than the default node
    count; ``None`` keeps the centroids).  ``basis_path`` is the one
    immutable basis artifact this deck owns (the CLI passes
    ``galerkin_dft.h5`` beside the deck; nothing else is searched).  If it
    exists and ``read_galerkin_basis`` finds the exact provenance (WFN
    fingerprint, centroids, nodes, band window, grids, selection version), it
    is reused.  A file fitted for other inputs is left untouched and the
    basis is refit in memory.  With no file the fit is published there.  The
    log names which case applied.  ``None`` fits without any artifact.
    """
    if log_fn is None:
        log_fn = lambda *args, **kwargs: None
    nodes = (np.asarray(centroid_indices, dtype=np.int64).reshape(-1, 3)
             if wfn_path is None else htransform_nodes(
                 wfn, centroid_indices, band_range, wfn_path=wfn_path,
                 basis_path=basis_path, log_fn=log_fn))
    publish = basis_path is not None and not os.path.lexists(basis_path)
    if basis_path is not None and not publish:
        try:
            basis = read_galerkin_basis(
                os.fspath(basis_path), wfn=wfn, meta=meta,
                centroid_indices=centroid_indices, node_indices=nodes,
                band_range=band_range, bispinor=bispinor, refit_rcond=qr_eps,
                mesh_xy=mesh_xy)
        except GalerkinBasisMismatch as exc:
            log_fn(f"  [galerkin-basis] REFIT: {basis_path} was fitted for "
                   f"other inputs ({exc}); fitting in memory, the file is "
                   "left unchanged")
        else:
            log_fn(
                f"  [galerkin-basis] REUSED {basis_path}: physical rank "
                f"{basis.rank_physical} in carried extent "
                f"{basis.rank_carrier}, {len(basis.node_indices)} nodes, "
                f"metric eps {basis.metric_eps:.3e}")
            if rank_record_fn is not None:
                rank_record_fn(galerkin_rank_record(basis, meta=meta))
            return basis

    # The centroid-face loader plans its own memory (the GW face path).
    basis = fit_galerkin_basis(
        wfn, sym, meta, centroid_indices, mesh_xy, band_range,
        node_indices=nodes,
        log_fn=log_fn,
        band_chunk_size=band_chunk_size,
        bispinor=bispinor,
        refit_rcond=qr_eps,
        rank_record_fn=rank_record_fn,
    )
    if publish:
        write_galerkin_basis(
            os.fspath(basis_path), basis, wfn=wfn, meta=meta,
            centroid_indices=centroid_indices, bispinor=bispinor,
            refit_rcond=qr_eps, mesh_xy=mesh_xy)
        log_fn(
            f"  [galerkin-basis] FITTED and published physical rank "
            f"{basis.rank_physical} to {basis_path}")
    elif basis_path is None:
        log_fn("  [galerkin-basis] FITTED (no basis artifact requested)")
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


def node_pair_table(B_at_mu, kgrid, mesh_xy: Mesh) -> dict:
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
    placed on the face layout ``P(None, 'x', 'y')``, each rank building only
    its own tile in bounded host chunks. The only replicated code data is
    the small tie-pattern LUT; no all-site pair matrix is retained.
    Admitted by ``lxkit.memory`` (one route: the face).
    """
    from lxkit import memory
    from common.gpu_utils import shared_device_room
    nodes = np.asarray(B_at_mu.node_frac, dtype=np.float64)
    targets = (None if B_at_mu.targets_are_nodes else
               np.asarray(B_at_mu.target_frac, dtype=np.float64))
    rank, ns = int(B_at_mu.shape[0]), int(B_at_mu.shape[1])
    t_carrier = rank if targets is None else int(B_at_mu.target.shape[2])
    key = (_mesh_key(mesh_xy), tuple(int(v) for v in kgrid), nodes.tobytes(),
           None if targets is None else targets.tobytes(),
           np.asarray(B_at_mu.lattice_bohr).tobytes(), int(B_at_mu.sys_dim),
           rank, ns, t_carrier)
    table = _NODE_TABLES.get(key)
    if table is not None:
        return table
    n = nodes.shape[0]
    n_c = int(np.prod([int(v) for v in kgrid]))
    ranks = int(mesh_xy.size)
    stage = f"htransform WS code tables ({n_c} x {t_carrier} x {rank})"
    tiles = 2.0 * n_c * rank * (rank + (0 if targets is None else t_carrier))
    room = shared_device_room(stage)
    memory.admit(stage, (("face", memory.Price(
        operands=memory.Term(0.0, tiles, "int16 code tiles (exact extents)"),
        ranks=ranks, label=stage)),),
        int(room) if isinstance(room, (int, np.integer)) else 0)
    images = pair_ws_images(
        tuple(int(v) for v in kgrid), B_at_mu.lattice_bohr,
        nodes if targets is None else np.concatenate([nodes, targets]),
        int(B_at_mu.sys_dim))
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))

    def carried(extent, count, offset):
        rows = np.arange(extent)          # (s, site) row -> site index
        return np.where(rows < ns * count, offset + rows % count, -1)

    node = carried(rank, n, 0)
    layouts = [((n_c, rank, rank), node)]
    if targets is not None:
        target = carried(t_carrier, targets.shape[0], n)
        layouts.append(((n_c, t_carrier, rank), target))
    indices, blocks = [], []
    for shape, row in layouts:
        local = list(face.addressable_devices_indices_map(shape).values())
        indices.append(local)
        blocks.extend((row[ix[1]], node[ix[2]]) for ix in local)
    local_codes, local_patterns = pair_ws_local_codes(images, blocks)
    # Only the small mask dictionary is replicated. Every process must use
    # the same LUT, including processes whose own face lacks a tie pattern.
    from common.collectives import all_gather_processes
    size = max(int(v) for v in all_gather_processes(
        np.array([local_patterns.size], np.int64)).reshape(-1))
    masks = np.pad(local_patterns, (0, size - local_patterns.size))
    patterns = np.unique(all_gather_processes(masks).reshape(-1))
    patterns = patterns[patterns != 0]
    if patterns.size >= np.iinfo(np.int16).max:
        raise ValueError("node_pair_table: tie patterns exceed the int16 code")
    remap = np.searchsorted(patterns, local_patterns).astype(np.int16)
    placed, start = [], 0
    index_key = lambda ix: tuple((s.start, s.stop, s.step) for s in ix)
    for (shape, row), local in zip(layouts, indices):
        payload = {index_key(ix): np.where(
                       (row[ix[1]][:, None] >= 0)[None]
                       & (node[ix[2]][None, :] >= 0)[None], remap[c], 0)
                   for ix, c in
                   zip(local, local_codes[start:start + len(local)])}
        placed.append(jax.make_array_from_callback(
            shape, face, lambda ix, payload=payload: payload[index_key(ix)]))
        start += len(local)
    code = placed[0]
    target_code = placed[-1]
    bits = np.left_shift(np.int64(1), np.arange(images["img"].shape[1], dtype=np.int64))
    member = (patterns[:, None] & bits[None, :]) != 0
    scalar = dict(weights=member / member.sum(axis=1, keepdims=True),
                  img=images["img"], valid=images["valid"], kgrid=images["kgrid"])
    # The staged face→q exchange factory issues a collective, so it is built
    # here, synchronously on every rank and outside every jit.
    table = dict(scalar, code=code, target_code=target_code,
                 exchange=face_to_batch_reshard(mesh_xy),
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
    mat = pin(pair_ws_code_fourier(operator_R, table, batch_k, code=code,
                                   pin=pin))
    if route == "face":
        return pin(hermitize_face(mat, mesh_xy)) if hermitian else mat
    if route != "q-batched":
        raise ValueError(f"node_fourier: route {route!r} not in {NODE_ROUTES}")
    if (not batched_comp
            and face_to_batch_reshard_supported(mesh_xy, mat.shape, axes=("x", "y"))):
        mat = table["exchange"](mat)
    else:
        mat = jax.lax.with_sharding_constraint(
            mat, _fit(mesh_xy, q_spec, mat.shape, "node_fourier.X_q(qbatch)"))
    if not hermitian:
        return mat
    return 0.5 * (mat + jnp.swapaxes(mat, -1, -2).conj())


def node_fold_box(operator_R, code, grid_plan: dict, mesh_xy: Mesh):
    """Fold face-sharded ``operator_R`` into a compact WS box with zero collectives.

    Accepts ``(n_c, m, n)`` on ``P(None, 'x', 'y')`` or component-batched
    ``(n_c, n_comp, m, n)`` on ``P(None, None, 'x', 'y')``.  Runs
    :func:`common.ws_images.pair_ws_fold_box` strictly locally inside
    ``shard_map`` so flat-pair slabbing never touches sharded axes.
    """
    batched_comp = (operator_R.ndim == 4)
    in_spec = P(None, None, 'x', 'y') if batched_comp else P(None, 'x', 'y')
    out_spec = (P(None, None, None, None, 'x', 'y') if batched_comp
                else P(None, None, None, 'x', 'y'))

    def _local_fold(x_loc, c_loc):
        return pair_ws_fold_box(x_loc, grid_plan, code=c_loc)

    return shard_map(
        _local_fold, mesh=mesh_xy, in_specs=(in_spec, P(None, 'x', 'y')),
        out_specs=out_spec, check_vma=False)(operator_R, code)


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
    else:
        mat = jax.lax.with_sharding_constraint(
            mat, _fit(mesh_xy, q_spec, mat.shape, "node_fourier_grid.X_q(qbatch)"))
    if not hermitian:
        return mat
    return 0.5 * (mat + jnp.swapaxes(mat, -1, -2).conj())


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
                     mesh_xy: Mesh, routes=NODE_ROUTES, cache_key=None):
    """THE route of one node-pair stage, admitted by ``lxkit.memory``."""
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


def coarse_start_block(ctilde, kgrid, q, columns=None):
    """Start block ``(bs, rank, nb + n_pad)`` of :func:`top_block_eigh`.

    The coefficients ``C_k`` (``ctilde`` ``(nk, nb, rank)``, C-order
    Gamma-centred ``kgrid``) of the coarse k nearest each ``q`` (``(bs, 3)``
    fractional), then the ``(rank, n_pad)`` ``columns``
    (:func:`start_columns`; built here when ``None``).  Traceable.
    """
    nk, nb, rank = (int(n) for n in ctilde.shape)
    grid = np.asarray(kgrid, dtype=np.float64)
    near = jnp.round(q * grid)
    idx = jnp.mod(near, grid).astype(jnp.int32)
    flat = (idx[:, 0] * int(kgrid[1]) + idx[:, 1]) * int(kgrid[2]) + idx[:, 2]
    x0 = jnp.swapaxes(jnp.take(ctilde, flat, axis=0), 1, 2)
    g = jnp.asarray(start_columns(rank, nb) if columns is None else columns)
    return jnp.concatenate(
        [x0, jnp.broadcast_to(g, (q.shape[0],) + tuple(g.shape))], axis=2)


def top_block_eigh(K, X0, window, *, tol: float = TOP_BLOCK_TOL,
                   power: int = TOP_BLOCK_POWER,
                   max_iter: int = TOP_BLOCK_MAX_ITER):
    """Most-negative ``b``-block of Hermitian ``K`` (``(..., n, n)``).

    ``X0`` ``(..., n, b)`` (:func:`coarse_start_block`).  ``power`` steps
    ``X <- qr(-K X)``, then a Rayleigh-Ritz ``eigh`` of ``X^H (-K) X``
    (``b x b``); while the relative residual ``||K v - lam v|| / |lam|``
    (``|lam|`` floored at ``TOP_BLOCK_FLOOR`` of the block's largest) of the
    Ritz pairs in ``window = (lo, hi)`` (ascending order; every pair a
    consumer reads) exceeds ``tol``, one more step, up to ``max_iter`` in
    all (the batch iterates together).
    Only matmuls on ``K`` and ``b x b`` eighs.  Returns ``(lam (..., b)``
    ascending, ``V (..., n, b)``, steps, max window residual)``.
    """
    lo, hi = (int(v) for v in window)
    herm = lambda m: jnp.swapaxes(m, -1, -2).conj()
    # Negate only the skinny (..., n, b) product -(K @ X), never K itself,
    # avoiding an extra (..., n, n) HBM copy.
    X = batched_chol_qr2(X0, return_r=False)
    for _ in range(int(power)):
        X = batched_chol_qr2(-(K @ X), return_r=False)

    def ritz(X, step):
        Y = -(K @ X)
        H = herm(X) @ Y
        mu, U = eigh_local(0.5 * (H + herm(H)))
        mu, U = mu[..., ::-1], U[..., ::-1]
        # Compute residuals ONLY on the requested window [lo:hi] and defer the
        # full V = X @ U rotation until after convergence (cuts loop GEMMs and
        # avoids carrying an extra (..., n, b) matrix across iterations).
        U_win = U[..., lo:hi]
        R_win = Y @ U_win - (X @ U_win) * mu[..., None, lo:hi]
        floor = TOP_BLOCK_FLOOR * jnp.max(jnp.abs(mu), axis=-1, keepdims=True)
        res = (jnp.linalg.norm(R_win, axis=-2)
               / jnp.maximum(jnp.maximum(jnp.abs(mu[..., lo:hi]), floor),
                             1e-300))
        return X, Y, mu, U, jnp.int32(step), jnp.max(res)

    def more(carry):
        return (carry[5] > tol) & (carry[4] < max_iter)

    def step(carry):
        return ritz(batched_chol_qr2(carry[1], return_r=False), carry[4] + 1)

    X_fin, _, mu, U, steps, res = lax.while_loop(
        more, step, ritz(X, int(power)))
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


def _ctilde_x_to_y_kernel(mesh_xy: Mesh):
    def _build():
        px = int(mesh_xy.shape["x"])
        coeff_x = NamedSharding(mesh_xy, P(None, None, "x"))
        coeff_y = NamedSharding(mesh_xy, P(None, None, "y"))

        def _move(a):
            return to_transpose_partner(a, px)

        return jax.jit(
            shard_map(_move, mesh=mesh_xy, in_specs=coeff_x.spec,
                      out_specs=coeff_y.spec, check_vma=False),
            out_shardings=coeff_y)
    return _cached(("ctilde_x_to_y", _mesh_key(mesh_xy)), _build)


def _build_R_image_kernel(mesh_xy: Mesh, kgrid_co: tuple[int, int, int],
                          *, has_backmap: bool = False,
                          active_slice: tuple[int, int] | None = None):
    """Cached contraction + in-place flat-k IFFT kernel for ``fH_R`` / ``L_R`` / ``active_R``."""
    kgrid_t = tuple(int(v) for v in kgrid_co)

    def _build():
        flat_xy = NamedSharding(mesh_xy, P(None, "x", "y"))
        coeff_x = NamedSharding(mesh_xy, P(None, None, "x"))
        coeff_y = NamedSharding(mesh_xy, P(None, None, "y"))
        rep_ = NamedSharding(mesh_xy, P())
        local_ifftn = make_flat_k_ifftn(
            mesh_xy, kgrid_t, P(None, None, None, "x", "y"), norm="backward")
        if active_slice is not None:
            s0, s1 = active_slice

            @partial(jax.jit, in_shardings=(coeff_x, coeff_y), out_shardings=flat_xy)
            def _active_fn(ctilde_i, ctilde_j):
                active_k = jnp.einsum(
                    "kim,kin->kmn", ctilde_i[:, s0:s1, :],
                    jnp.conj(ctilde_j[:, s0:s1, :]), optimize=True)
                return local_ifftn(jax.lax.with_sharding_constraint(active_k, flat_xy))
            return _active_fn

        @partial(jax.jit,
                 in_shardings=(coeff_x, coeff_y, rep_) + (
                     (coeff_x,) if has_backmap else ()),
                 out_shardings=(flat_xy, flat_xy) if has_backmap else flat_xy)
        def _fh_fn(ctilde_i, ctilde_j, f_eps_in, *target):
            neg_f = jnp.clip(-f_eps_in.T, 0.0, None)
            bw = jnp.sqrt(neg_f)
            fH_k = -jnp.einsum(
                "kim,kin->kmn", ctilde_i * bw[..., None],
                jnp.conj(ctilde_j * bw[..., None]), optimize=True)
            fH_k = jax.lax.with_sharding_constraint(fH_k, flat_xy)
            if not target:
                return local_ifftn(fH_k)
            L_k = jnp.einsum("kna,kn,knb->kab", target[0], neg_f,
                             jnp.conj(ctilde_j), optimize=True)
            return local_ifftn(fH_k), local_ifftn(
                jax.lax.with_sharding_constraint(L_k, flat_xy))
        return _fh_fn

    return _cached(("build_R_image", _mesh_key(mesh_xy), kgrid_t,
                    bool(has_backmap), active_slice), _build)


def _state_and_ortho_receipt_kernel(mesh_xy: Mesh, k_chunk: int, *,
                                    return_parseval: bool = False,
                                    active_slice: tuple[int, int] | None = None):
    """Fused k-chunked ``max|C C^H - I|`` + coarse-spectrum (+ optional Parseval) receipt.

    When ``return_parseval=True``, also accumulates exact algebraic k-space
    Parseval invariants from the already-computed ``(chunk, nb, nb)`` Gram
    ``G_k = C_k C_k^H`` and ``small_fH_k = -W_k W_k^H``:
        ``(1/N_k) sum_k ||fH_k||_F^2 = (1/N_k) sum_k ||small_fH_k||_F^2``,
        ``(1/N_k) sum_k Tr(fH_k)     = (1/N_k) sum_k Tr(small_fH_k)``,
    and the matching ``active_k`` energy and trace when ``active_slice`` is set.
    """
    def _build():
        coeff_x = NamedSharding(mesh_xy, P(None, None, "x"))
        rep_ = NamedSharding(mesh_xy, P())
        n_out = 8 if return_parseval else 4

        @partial(jax.jit, in_shardings=(coeff_x, rep_, rep_, rep_),
                 out_shardings=(rep_,) * n_out)
        def _receipt(ctilde_i, f_eps_in, enk_in, f_params):
            nk, nb_ = int(ctilde_i.shape[0]), int(ctilde_i.shape[1])
            chunk = min(int(k_chunk), nk)
            n_chunks = (nk + chunk - 1) // chunk
            a_f, n_f, shift = f_params[0], f_params[1], f_params[2]
            eye_nb = jnp.eye(nb_, dtype=ctilde_i.dtype)[None]
            f_eps_T, enk_T = f_eps_in.T, enk_in.T
            bw_all = jnp.sqrt(jnp.clip(-f_eps_T, 0.0, None))
            out_dtype = jnp.result_type(enk_in.dtype, ctilde_i.real.dtype)

            def _one_chunk(i, acc):
                start = jnp.minimum(i * chunk, nk - chunk)
                c_blk = lax.dynamic_slice_in_dim(ctilde_i, start, chunk, axis=0)
                f_blk = lax.dynamic_slice_in_dim(f_eps_T, start, chunk, axis=0)
                e_blk = lax.dynamic_slice_in_dim(enk_T, start, chunk, axis=0)
                bw_blk = lax.dynamic_slice_in_dim(bw_all, start, chunk, axis=0)
                G = jnp.einsum("kim,kjm->kij", c_blk, jnp.conj(c_blk),
                               optimize=True)
                proj_err = jnp.max(jnp.abs(G - eye_nb)).astype(out_dtype)
                small_fH_raw = -bw_blk[:, :, None] * G * bw_blk[:, None, :]
                small_fH = 0.5 * (small_fH_raw + jnp.swapaxes(small_fH_raw, -1, -2).conj())
                recovered_f = jax.vmap(jnp.linalg.eigvalsh)(small_fH)
                f_err = jnp.max(jnp.abs(
                    recovered_f - jnp.sort(f_blk, axis=1))).astype(out_dtype)
                recovered_e, inv_res = newton_inv(a_f, n_f, shift, recovered_f.real)
                e_err = jnp.max(jnp.abs(
                    jnp.sort(recovered_e, axis=1)
                    - jnp.sort(e_blk, axis=1))).astype(out_dtype)
                max_part = tuple(jnp.maximum(a, b) for a, b in zip(
                    acc[:4], (proj_err, f_err, e_err, jnp.max(inv_res).astype(out_dtype))))
                if not return_parseval:
                    return max_part
                # Count every coarse k exactly once even when the tail chunk overlaps.
                keep_k = ((start + jnp.arange(chunk, dtype=jnp.int32)) >= (i * chunk)).astype(out_dtype)
                # Exact algebraic identity: ||-W^T W^*||_F^2 == ||-W W^H||_F^2,
                # Tr(-W^T W^*) == Tr(-W W^H) for ANY C_k (orthonormal or not).
                fh_e2_blk = jnp.sum(
                    small_fH_raw.real * small_fH_raw.real
                    + small_fH_raw.imag * small_fH_raw.imag, axis=(1, 2)).astype(out_dtype)
                fh_tr_blk = jnp.einsum("kii->k", small_fH_raw.real).astype(out_dtype)
                fh_e2 = acc[4] + jnp.sum(keep_k * fh_e2_blk)
                fh_tr = acc[5] + jnp.sum(keep_k * fh_tr_blk)
                if active_slice is not None:
                    s0, s1 = active_slice
                    G_act = G[:, s0:s1, s0:s1]
                    act_e2_blk = jnp.sum(
                        G_act.real * G_act.real + G_act.imag * G_act.imag,
                        axis=(1, 2)).astype(out_dtype)
                    act_tr_blk = jnp.einsum("kii->k", G_act.real).astype(out_dtype)
                    act_e2 = acc[6] + jnp.sum(keep_k * act_e2_blk)
                    act_tr = acc[7] + jnp.sum(keep_k * act_tr_blk)
                else:
                    act_e2, act_tr = acc[6], acc[7]
                return max_part + (fh_e2, fh_tr, act_e2, act_tr)

            zero = jnp.asarray(0.0, dtype=out_dtype)
            res = lax.fori_loop(0, n_chunks, _one_chunk, (zero,) * n_out)
            if not return_parseval:
                return res
            inv_nk = jnp.asarray(1.0 / float(nk), dtype=out_dtype)
            return res[:4] + (res[4] * inv_nk, res[5] * inv_nk,
                              res[6] * inv_nk, res[7] * inv_nk)
        return _receipt

    return _cached(("state_ortho_receipt", _mesh_key(mesh_xy), int(k_chunk),
                    bool(return_parseval), active_slice), _build)


def _parseval_receipt_kernel(mesh_xy: Mesh):
    """O(nk * rank^2 / P) Parseval energy + R=0 DC trace receipt on ``P(None, 'x', 'y')``.

    Verifies exact IFFT energy conservation ``sum_R ||X_R||_F^2 == (1/N_k) sum_k ||X_k||_F^2``
    and exact DC trace ``Tr(X_{R=0}) == (1/N_k) sum_k Tr(X_k)`` without running
    a redundant forward FFT or rebuilding ``C C^H``.
    """
    def _build():
        axes = tuple(mesh_xy.axis_names)

        def _local(operator_R_local):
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
            return (lax.psum(local_e2, axis_name=axes),
                    lax.psum(local_tr, axis_name=axes))

        return jax.jit(shard_map(
            _local, mesh=mesh_xy, in_specs=P(None, "x", "y"),
            out_specs=(P(), P()), check_vma=False))

    return _cached(("parseval_receipt", _mesh_key(mesh_xy)), _build)


def _fft_receipt_kernel(mesh_xy: Mesh, kgrid_co: tuple[int, int, int],
                        active_slice: tuple[int, int] | None = None):
    """Unified slab-streamed FFT round-trip receipt for ``fH_R`` or ``active_R``."""
    kgrid_t = tuple(int(v) for v in kgrid_co)

    def _build():
        local_fftn_slab = make_local_flat_k_fftn(mesh_xy, kgrid_t, norm="backward")
        axes = tuple(mesh_xy.axis_names)

        def _local(operator_R_local, ctilde_i, ctilde_j, *extra):
            local_rank = int(operator_R_local.shape[-2])
            rows = max(1, (local_rank + 15) // 16)
            slabs = (local_rank + rows - 1) // rows
            if active_slice is None:
                bw = jnp.sqrt(jnp.clip(-extra[0].T, 0.0, None))
                rhs_j = jnp.conj(ctilde_j * bw[..., None])
            else:
                s0, s1 = active_slice
                bw, rhs_j = None, jnp.conj(ctilde_j[:, s0:s1, :])

            def _slab_receipt(i, maxima):
                start = jnp.minimum(i * rows, local_rank - rows)
                r_slab = lax.dynamic_slice_in_dim(operator_R_local, start, rows, axis=1)
                c_slab = lax.dynamic_slice_in_dim(ctilde_i, start, rows, axis=2)
                if active_slice is None:
                    expected_k = -jnp.einsum(
                        "kim,kin->kmn", c_slab * bw[..., None], rhs_j, optimize=True)
                else:
                    s0, s1 = active_slice
                    expected_k = jnp.einsum(
                        "kim,kin->kmn", c_slab[:, s0:s1, :], rhs_j, optimize=True)
                rec = local_fftn_slab(r_slab)
                return (jnp.maximum(maxima[0], jnp.max(jnp.abs(rec - expected_k))),
                        jnp.maximum(maxima[1], jnp.max(jnp.abs(expected_k))))

            zero = jnp.asarray(0.0, dtype=operator_R_local.real.dtype)
            abs_err, scale = lax.fori_loop(0, slabs, _slab_receipt, (zero, zero))
            return (lax.pmax(abs_err, axis_name=axes),
                    lax.pmax(scale, axis_name=axes))

        in_specs = (P(None, "x", "y"), P(None, None, "x"), P(None, None, "y")) + (
            (P(),) if active_slice is None else ())
        return jax.jit(shard_map(
            _local, mesh=mesh_xy, in_specs=in_specs,
            out_specs=(P(), P()), check_vma=False))

    return _cached(("fft_receipt", _mesh_key(mesh_xy), kgrid_t, active_slice), _build)


def build_fH_R(ctilde: jax.Array, enk_sigma: jax.Array,
               kgrid_co: tuple[int, int, int], mesh_xy: Mesh,
               *, a_band_index: int | None = None,
               active_band_range: tuple[int, int] | None = None,
               log_fn=None, quality_record_fn=None, backmap=None):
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
                   The rank axis is consumed as paired ``'x'``/``'y'`` views;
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

    The program is admitted by ``lxkit.memory`` at its compiled footprint
    (one route: every image on the face) and that executable runs.

    Returns:
        fH_R:    (nk_co, rank, rank), sharded P(None, 'x', 'y') (lattice-R index).
        params:  (a_f, n_f, shift) — for ``newton_inv`` on the eigvals of fH_q.
        f_eps:   (nb, nk_co) f-transformed eigenvalues, replicated.
        active_R_spill: process-local host spill of the active-character
                   operator, or None.  The caller restores it only after
                   consuming and deleting ``fH_R`` so the two dense
                   operators never coexist in device memory.
    """
    if log_fn is None:
        log_fn = lambda *a, **kw: None

    f_eps, a_f, n_f, shift = f_transform_eigs(enk_sigma, a_band_index=a_band_index)
    log_fn(f"  f-transform: a={a_f * RYD_TO_EV:.5f} eV, n={n_f:.2f}, "
           f"shift={shift * RYD_TO_EV:.5f} eV"
           + (f" (a from band {a_band_index})" if a_band_index is not None else ""))

    coeff_x = NamedSharding(mesh_xy, P(None, None, 'x'))
    rep_ = NamedSharding(mesh_xy, P())
    kgrid_t = tuple(int(v) for v in kgrid_co)

    if active_band_range is not None:
        active_start, active_stop = map(int, active_band_range)
        if not (0 <= active_start < active_stop <= int(ctilde.shape[1])):
            raise ValueError(
                "build_fH_R: active_band_range="
                f"[{active_start},{active_stop}) must lie inside [0, "
                f"{int(ctilde.shape[1])}).")
        if active_stop - active_start >= int(ctilde.shape[1]):
            raise ValueError(
                "build_fH_R: the active range covers every fitted state; "
                "use the ordinary full-H energy ordering because no DFT "
                "guard boundary exists.")
    else:
        active_start = active_stop = 0

    # Keep one rank-sharded view for each output matrix axis instead of a
    # replicated (nk, nb, rank) carrier.
    ctilde_x = jax.device_put(ctilde, coeff_x)
    ctilde_y = _ctilde_x_to_y_kernel(mesh_xy)(ctilde_x)
    log_fn(
        "  [route] Galerkin coefficient carrier: paired rank shards "
        "P(None,None,'x') / P(None,None,'y'); no replicated ctilde in fH")

    def _parseval_rel(op_R, e2_expected, tr_expected):
        e2_r, tr_r = jax.device_get(_parseval_receipt_kernel(mesh_xy)(op_R))
        e2_r, tr_r = float(e2_r), float(tr_r)
        e_rel = (abs(e2_r - e2_expected) / e2_expected
                 if e2_expected > 0.0 else abs(e2_r))
        tr_rel = (abs(tr_r - tr_expected) / abs(tr_expected)
                  if abs(tr_expected) > 0.0 else abs(tr_r))
        return max(e_rel, tr_rel)

    # Certify coefficient orthonormality, the complete coarse spectrum, and
    # exact k-space Parseval energy + DC trace invariants in ONE k-chunked pass
    # before any dense-grid operator is live.  Chunk size bounds the replicated
    # (k_chunk, nb, nb) scratch via runtime.tiles.tile_units.
    from runtime.tiles import tile_units
    nk_co, nb_co = int(ctilde.shape[0]), int(ctilde.shape[1])
    state_k_chunk = min(nk_co, int(tile_units(max(1, nb_co * nb_co * 16), nk_co)))
    f_params_dev = device_put_process_local(
        np.array([a_f, n_f, shift], dtype=np.float64), rep_)
    active_slice_arg = ((active_start, active_stop)
                        if active_band_range is not None else None)
    (_proj_err, _f_err, _e_err, _inv_res,
     _fh_e2_k, _fh_tr_k, _act_e2_k, _act_tr_k) = jax.device_get(
        _state_and_ortho_receipt_kernel(
            mesh_xy, state_k_chunk, return_parseval=True,
            active_slice=active_slice_arg)(
            ctilde_x, f_eps, enk_sigma, f_params_dev))
    _projection_defect = float(_proj_err)
    f_recovery_error = float(_f_err)
    energy_recovery_error = float(_e_err)
    inverse_residual = float(_inv_res)
    _fh_e2_k, _fh_tr_k = float(_fh_e2_k), float(_fh_tr_k)
    _act_e2_k, _act_tr_k = float(_act_e2_k), float(_act_tr_k)
    log_fn(
        f"  [receipt] coefficient orthonormality over all "
        f"{nk_co} coarse k: max|C Cᴴ − I|={_projection_defect:.3e}")

    if active_band_range is not None:
        active_R = _build_R_image_kernel(
            mesh_xy, kgrid_t, active_slice=(active_start, active_stop))(
            ctilde_x, ctilde_y)
        active_fft_rel = _parseval_rel(active_R, _act_e2_k, _act_tr_k)
        log_fn(
            "  [route] dual dense operators: process-local active_R host "
            "spill; fH eigenspaces and active character evaluated in "
            "separate path passes")
        active_R_spill = spill_to_host(active_R)
    else:
        active_R_spill = None
        active_fft_rel = 0.0

    from lxkit import memory
    from common.gpu_utils import shared_device_room
    operands = (ctilde_x, ctilde_y, f_eps) + (
        () if backmap is None else (jax.device_put(backmap, coeff_x),))
    executable, _got = compile_and_price(
        ("build_fH_R", _mesh_key(mesh_xy), kgrid_t, backmap is not None),
        lambda: _build_R_image_kernel(mesh_xy, kgrid_t, has_backmap=backmap is not None),
        operands)
    _rank = int(ctilde.shape[2])
    _stage = (f"htransform R images ({nk_co} x {_rank}^2"
              + ("" if backmap is None else
                 f" + {int(backmap.shape[2])} x {_rank} back-map") + ")")
    _room = shared_device_room(_stage)
    memory.admit(_stage, (("face", memory.Price(
        xla=memory.Term(0.0, _got * int(mesh_xy.size),
                        f"{_stage} (compiled, never run)"),
        ranks=int(mesh_xy.size), label=_stage)),),
        int(_room) if isinstance(_room, (int, np.integer)) else 0)
    fH_R = executable(*operands)
    del operands
    L_R = None
    if backmap is not None:
        fH_R, L_R = fH_R
    fft_rel = _parseval_rel(fH_R, _fh_e2_k, _fh_tr_k)
    del ctilde_x, ctilde_y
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
        _quality_t0 = _quality_clock()
        _outer_shell = outer_r_shell_mask(kgrid_co)
        _shell_fraction, _shell_max_over_r0 = image_locality(fH_R, kgrid_co)
        quality_record_fn({
            "row_isometry_max": _projection_defect,
            "outer_shell_l2_fraction": _shell_fraction,
            "outer_shell_max_over_r0": _shell_max_over_r0,
            "outer_shell_vectors": int(np.count_nonzero(_outer_shell)),
            "r_vectors": int(_outer_shell.size),
            "locality_wall_seconds": float(_quality_clock() - _quality_t0),
        })
    if backmap is not None:
        return (fH_R, (a_f, n_f, shift), f_eps, active_R_spill, L_R)
    return (fH_R, (a_f, n_f, shift), f_eps, active_R_spill)


NEWTON_RESIDUAL_MAX = 1.0e-12


def newton_inv(a: float, n: float, shift: float, y: jax.Array,
               max_iter: int = 50) -> tuple[jax.Array, jax.Array]:
    """Invert ``f`` and return ``(x, max|f(x)-y|)``.

    The global 1e-12 early stop, 50-step cap, ``a/2`` step clip and exact
    ``df != 0`` condition are the archived implementation's convergence
    contract.  ``y`` may have any shape: one array-valued ``lax.while_loop``
    owns the inverse for every caller, and the global max residual is returned
    so each caller can refuse at its existing host seam.
    """
    dxmax = a / 2.0
    x0 = y + shift  # Fortran initial guess: x = y + s

    residual0 = fun(a, n, shift, x0) - y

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
        return iteration + 1, x_next, residual_next

    _iteration, x, residual = lax.while_loop(
        cond_fun, body_fun, (jnp.asarray(0), x0, residual0))
    return x, jnp.max(jnp.abs(residual))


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
    return nsigmarange, jnp.asarray(enk_sigma).transpose(1, 0)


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
                     name: str) -> np.ndarray:
    """``enk_dft`` (nb, nk) Ry with its first rows replaced by ``corrected``
    (the QP energies of bands ``[start, start + len(corrected))``) and the rows
    above shifted by the mean QP-DFT shift of the corrected conduction bands,
    logged as one ``[QP scissor]`` line.  Shared by ``--eqp-file``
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
    fit = fit_scissor(
        dft[:n_corr].T * RYD_TO_EV, corrected.T * RYD_TO_EV,
        np.zeros((nk, n_corr), dtype=bool), fit_mask,
        k_weights=np.ones(nk), conduction_rigid_mean=True)
    out = dft.copy()
    out[:n_corr] = corrected
    out[n_corr:] = dft[n_corr:] + fit.beta_c_ev / RYD_TO_EV
    logger.info(
        f"  [QP scissor] bands [{qp_stop}, {end}) lie above {name}: DFT "
        f"{fit.beta_c_ev:+.4f} eV, the mean QP-DFT shift of its conduction "
        f"bands [{start + first_c}, {qp_stop}) (rms {fit.rmse_c_ev:.4f} eV "
        f"over {fit.n_fit_c} states)")
    return out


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

    The existing ``build_fH_R`` then constructs
    ``f(H_QP) = U f(E_QP) U^H`` without a second Hamiltonian, WFN or FFT
    implementation.  A wider fitted window is supported exactly as the
    canonical QP-WFN writer supports it: the complete QP block is replaced,
    while rows outside it retain their DFT orbitals and use the complete SC
    energy ladder when the artifact supplies it.  Otherwise the rows above the
    block take their DFT energies plus the block's mean conduction shift (the
    ``--eqp-file`` scissor, :func:`scissor_above_qp`), so the whole fitted
    window is QP-corrected and the returned bands may reach the block's top.
    Cutting through the QP block is refused because a sliced eigenvector
    matrix is not unitary.

    Scaling is ``O(nk * nb_qp^2 * rank)`` work.  Persistent output has the
    same shape as ``basis.ctilde``; the only additional inputs are the
    ``nk * nb_qp^2`` rotation artifact and its matched energies.  There is one
    executable shape, including for band-window remainders: the complete QP
    block is one fixed operand and no chunk/remainder kernel exists.

    Returns the rotated compact rows, matched energy table, and the exact
    absolute half-open QP range read from the canonical artifact.  The range
    is carried to the standalone output contract; callers must not infer a
    corrected extent from the returned array shapes.
    """
    say = log_fn if log_fn is not None else (lambda *_a, **_k: None)
    path = os.fspath(qp_rotations_file)
    from file_io.qp_wfn import refuse_conflicting_qp_state_sources
    refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, eqp_file=eqp_file, qp_rotations_file=path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"QP rotation artifact does not exist: {path}")

    from file_io.qp_wfn import (authenticate_qp_rotations_source_wfn)
    from file_io.restart_bundle import (
        read_qp_rotations_artifact, validate_qp_rotations_frame)
    artifact = read_qp_rotations_artifact(path)
    authenticate_qp_rotations_source_wfn(
        artifact, wfn, artifact_path=path)
    U, E, (q0, q1) = validate_qp_rotations_frame(
        artifact, kgrid=meta.kgrid, kpoints_crys=sym.unfolded_kpts,
        artifact_path=path)
    nb_qp = q1 - q0
    fit0, fit1 = (int(v) for v in basis.band_range)
    ctilde = basis.ctilde
    nk = int(ctilde.shape[0])
    nb_fit = int(ctilde.shape[1])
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
    if int(U.shape[0]) != nk:
        raise ValueError(
            f"{os.path.basename(path)} has {U.shape[0]} full-zone QP rows, "
            f"but the Galerkin compact state has {nk} rows.")
    expected_enk = (nb_fit, nk)
    if tuple(enk_sigma.shape) != expected_enk:
        raise ValueError(
            f"enk_sigma has shape {tuple(enk_sigma.shape)}, expected "
            f"{expected_enk} from the Galerkin state table.")

    corrected_range = (q0, q1)
    full_energies = artifact.get("E_full_nk_rydberg")
    tail = "DFT"
    if full_energies is not None:
        if full_energies.shape[0] != nk or full_energies.shape[1] < fit1:
            raise ValueError("SC energy ladder does not cover the fitted Galerkin window")
        enk_sigma = np.asarray(full_energies[:, fit0:fit1]).T
        corrected_range = (fit0, fit1)
        tail = "SC"
    elif q0 == fit0 and q1 < fit1 and q1 > int(wfn.nelec):
        # Without the SC ladder the rows above the QP block keep their DFT
        # orbitals and take DFT + the block's mean conduction shift, as
        # --eqp-file does above the eqp file: the fitted H is then QP-like
        # over the whole window, and every fitted row counts as corrected.
        _dft = np.asarray(jax.device_get(enk_sigma))
        enk_sigma = scissor_above_qp(
            _dft, np.asarray(E).T, start=q0, nelec=int(wfn.nelec),
            name=os.path.basename(path)).astype(_dft.dtype)
        corrected_range = (fit0, fit1)
        tail = "scissored DFT"

    # The Galerkin owner defines the compact state's global placement.  The
    # energy table and both QP companions arrive as identical host arrays on
    # every process, so place each process's incumbent shards without JAX's
    # hidden cross-process equality/all-gather transport before entering the
    # one multi-host JIT.
    companion_sharding = NamedSharding(ctilde.sharding.mesh, P())
    enk_dev = device_put_process_local(
        np.asarray(enk_sigma, dtype=np.dtype(enk_sigma.dtype)),
        companion_sharding)
    U_dev = device_put_process_local(
        np.asarray(U, dtype=np.dtype(ctilde.dtype)), companion_sharding)
    E_dev = device_put_process_local(
        np.asarray(E, dtype=np.dtype(enk_sigma.dtype)),
        companion_sharding)
    ctilde_qp, enk_qp = _apply_qp_block_to_compact_state(
        ctilde, enk_dev, U_dev, E_dev, band_offset=q0 - fit0)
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
            return _apply_qp_block_to_compact_state(
                values, enk_dev, U_dev, E_dev, band_offset=q0 - fit0)[0]
        from isdf.galerkin import NodalInterp
        nodes_qp = NodalInterp(
            _rotate_states(nodes.nodal), nodes.node_frac, nodes.lattice_bohr,
            nodes.sys_dim, nodes.nspinor, target=_rotate_states(nodes.target),
            target_frac=nodes.target_frac)
    say(
        f"  [QP state] {os.path.basename(path)}: full "
        f"H_QP=U diag(E_QP) U^H on bands [{q0},{q1}); "
        f"{tail} tail energies, "
        f"DFT tail orbitals in fitted window [{fit0},{fit1}); "
        f"compact rotation O({nk}*{nb_qp}^2*{int(ctilde.shape[2])}), no "
        "WFN/FFT rebuild")
    say(
        "  [QP provenance] canonical source-WFN fingerprint, band_range, "
        "kgrid and full-BZ k coordinates all match the selected mean-field "
        "WFN; the QP artifact carries energies/rotations only, so no "
        "bispinor WFN is loaded or constructed")
    # This exact range comes from the authenticated artifact metadata above;
    # the standalone driver carries it to the active/projected output seam.
    # Do not reconstruct it later from a deck count or an array shape.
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
                    basis_path: str | None = None):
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
        raise ValueError(
            "standalone htransform output requires every occupied band in "
            "its one contiguous Hamiltonian: "
            f"nval={nval}, occupied bands={int(wfn.nelec)}, so absolute "
            f"bands [{int(wfn.nelec)-nval},{int(wfn.nelec)}) would be "
            "omitted. A lower spectral boundary can be recovered exactly at "
            "sampled k while producing uncontrolled off-grid ringing. Set "
            f"nval={int(wfn.nelec)}. Internal BSE interpolation retains its "
            "explicit window contract and does not use this standalone gate.")
    centroid_path = _resolve(params.get("centroids_file", "centroids_frac.txt"))
    centroid_basis = load_centroid_basis(
        centroid_path, tuple(int(x) for x in wfn.fft_grid), sym=sym,
        selection=centroid_subset_idx)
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
    basis_path = _resolve(basis_path) if basis_path else None
    basis = streaming_galerkin_solve(
        wfn, sym, meta, centroid_indices, mesh_xy, band_range,
        log_fn=log_fn, bispinor=bispinor,
        qr_eps=params.get("htransform_qr_eps", 1.0e-3),
        rank_record_fn=rank_record_fn,
        basis_path=basis_path,
        wfn_path=wfn_file,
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


def compact_galerkin_state(ctilde, mesh_xy: Mesh, *, log_fn=print):
    """ctilde on one rank-axis shard, ``P(None, None, 'x')``, synced.

    QP rotations consume the immutable fit artifact in its replicated layout;
    past that seam only the compact coefficients and the basis-at-nodes
    table survive.  Placing ctilde here, and dropping the caller's
    ``GalerkinBasis`` wrapper, frees the full replica before ``build_fH_R``
    allocates either rank-by-rank operator (the builder consumes rank-sharded
    views anyway).  ``ctilde`` is a committed device array, so this is a
    reshard, not a host placement.
    """
    ctilde = jax.device_put(ctilde, NamedSharding(mesh_xy, P(None, None, 'x')))
    jax.block_until_ready(ctilde)
    log_fn("  [route] compact Galerkin state handed to htransform as "
           "P(None,None,'x'); released immutable replicated fit carrier")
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


def _post_kpath_kernel(mesh_xy: Mesh, states: int, nb_keep: int,
                       use_active: bool, return_coeffs: bool):
    """Cached post-kpath Newton inverse + sorting kernel (traced f_params)."""
    def _build():
        rep = NamedSharding(mesh_xy, P())
        batch_eig_shard = NamedSharding(mesh_xy, P(("x", "y"), None))
        batch_vec_shard = NamedSharding(mesh_xy, P(("x", "y"), None, None))

        if not use_active:
            out_sh = (rep, rep, batch_vec_shard) if return_coeffs else (rep, rep)

            @partial(jax.jit, static_argnames=("nq",), out_shardings=out_sh)
            def _post_kpath(batches, coefficient_batches, f_params, nq):
                a_f, n_f, shift = f_params[0], f_params[1], f_params[2]
                lam = jnp.concatenate(batches, axis=0)[:, :states]
                energies, inv_res = newton_inv(
                    a_f, n_f, shift, (lam if return_coeffs else lam[:nq]).real)
                if return_coeffs:
                    e_ord, c_ord = _order_path_state_carriers(
                        energies, coefficient_batches, nq, nb_keep, mesh_xy,
                        batch_eig_shard, batch_vec_shard)
                    return e_ord, inv_res, c_ord
                return jnp.sort(energies, axis=1)[:, :nb_keep], inv_res
            return _post_kpath

        out_sh = (rep, rep, rep, batch_vec_shard) if return_coeffs else (rep, rep, rep)

        @partial(jax.jit, static_argnames=("nq",), out_shardings=out_sh)
        def _post_active_kpath(batches, selection, coefficient_batches, f_params, nq):
            a_f, n_f, shift = f_params[0], f_params[1], f_params[2]
            lam_car = jnp.concatenate(batches, axis=0)
            (selected_scores, score_gap, score_tol, cluster_lambda,
             cluster_mask, min_nonreturned_lambda) = (
                jnp.concatenate(tuple(x[k] for x in selection), axis=0)[:nq]
                for k in range(6))
            energies, inv_res = newton_inv(
                a_f, n_f, shift, (lam_car if return_coeffs else lam_car[:nq]).real)
            cluster_e, cluster_res = newton_inv(a_f, n_f, shift, cluster_lambda.real)
            min_out_e, out_res = newton_inv(a_f, n_f, shift, min_nonreturned_lambda.real)
            if return_coeffs:
                ret_e, c_ord = _order_path_state_carriers(
                    energies, coefficient_batches, nq, nb_keep, mesh_xy,
                    batch_eig_shard, batch_vec_shard)
            else:
                ret_e = jnp.sort(energies, axis=1)[:, :nb_keep]
            ambiguous = score_gap <= score_tol
            span = jnp.where(
                ambiguous,
                jnp.max(jnp.where(cluster_mask, cluster_e, -jnp.inf), axis=1)
                - jnp.min(jnp.where(cluster_mask, cluster_e, jnp.inf), axis=1),
                0.0)
            unsafe = jnp.logical_and(ambiguous, span > DEGENERACY_TOL_RY)
            min_sel = jnp.min(selected_scores, axis=1)
            diagnostics = jnp.stack((
                jnp.min(score_gap), jnp.max(score_tol),
                jnp.min(min_sel), jnp.max(min_sel - score_gap),
                jnp.sum(ambiguous),
                jnp.sum(jnp.logical_and(ambiguous, span <= DEGENERACY_TOL_RY)),
                jnp.max(jnp.where(unsafe, span, 0.0)),
                jnp.min(min_out_e - ret_e[:, -1]),
            ))
            out = (ret_e, jnp.maximum(jnp.maximum(inv_res, cluster_res), out_res),
                   diagnostics)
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
                metal_efermi_ry: float | None = None):
    """Band energies on ``kpath_data`` from the nodal fH (module docstring).

    ``B_at_mu`` (:class:`isdf.galerkin.NodalInterp`) supplies the node
    geometry of the per-pair Wigner–Seitz sums; it is required.

    The returned path energies are relative to a zero: the path maximum of
    the top occupied band (the VBM) by default, or ``metal_efermi_ry``
    (Ry, a metal's DFT E_F) as given, never re-derived on the path.
    ``result["energy_zero"]`` names which.
    """
    from time import perf_counter as _perf   # instrument:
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
        active_band_range = ((0, nb_keep) if n_guard_bands else None)
        log_fn(
            f"  [two-window] standalone htransform returns {nb_keep} band(s) "
            f"from absolute window [{fit_start}, {return_stop}) and fits "
            f"{states} band(s) ({n_guard_bands} guard band(s) above).")

    rep = NamedSharding(mesh_xy, P())  # fully replicated, used for diagnostics

    _t0 = _perf()                                          # instrument:
    coeffs = ctilde.reshape(nk, states, rank)
    fH_R, (a_f, n_f, shift), f_eps, active_R_spill = build_fH_R(
        coeffs, enk_sigma, kgrid, mesh_xy,
        a_band_index=a_band_index,
        active_band_range=active_band_range, log_fn=log_fn,
        quality_record_fn=quality_record_fn)
    jax.block_until_ready((fH_R, f_eps))                   # instrument:
    timing.record("ht.build_fH_R", _perf() - _t0)          # instrument:
    use_active = active_R_spill is not None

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
    _t0 = _perf()                                          # instrument:
    # The Loewdin coefficients are orthonormal by construction (the
    # quadrature metric is folded into C), so fH_q needs no metric.
    log_fn(f"  [route] fH_q metric: identity (Loewdin nodal coefficients; "
           f"no dense {rank}x{rank} identity object); per-node-pair WS images")

    ws_table = node_pair_table(B_at_mu, kgrid, mesh_xy)
    ws_code = ws_table["code"]
    timing.record("ht.ws_code_table", _perf() - _t0)              # instrument:

    # ── Kpath-batch processing ───────────────────────────────────────────
    # fH_R stays SHARDED P(None, 'x', 'y'): the (rank, rank) face is split
    # across the mesh, the lattice-R axis is not.  The q-Fourier sum contracts
    # ONLY over R, so every device builds its own (i, j) tile with NO
    # communication; the single collective is the reshard onto the q axis just
    # before the eigvalsh, after which each device owns whole (rank, rank)
    # matrices for its own q-rows and the eigvalsh runs ndev-parallel.
    #
    # It used to be ``fH_R_rep = jax.device_put(fH_R, rep)``.  That is
    # nk · rank² · 16 B on EVERY device (MoS2 12×12: ~51 GB/rank at rank 4716,
    # and it is the term that breaks a 90 GB rank envelope at n_μ ≈ 3.1k) and,
    # because the source is sharded, JAX routes it through ``x._value`` — a
    # host gather of the same size per process.  Identical de-replication to
    # ``bandstructure/bse_setup.py::_fourier`` (see its lines 166-178 / 247-259
    # for the measured OOM this removes); the arithmetic is unchanged.

    # Sharding specs for batched (bs, rank, rank) → (bs, rank) eigvalsh.
    batch_mat_shard = NamedSharding(mesh_xy, P(('x', 'y'), None, None))
    batch_eig_shard = NamedSharding(mesh_xy, P(('x', 'y'), None))
    batch_vec_shard = NamedSharding(mesh_xy, P(('x', 'y'), None, None))

    def _top_block(batch_k, fH_R, code, coeffs, columns, route):
        """Fitted-state eigenpairs of fH(q) (:func:`top_block_eigh`) on one
        of :data:`NODE_ROUTES` (whole matrices per rank, or one q at a time
        on the face)."""
        def one(k):
            mat = node_fourier(k, fH_R, code, ws_table, mesh_xy, route=route)
            x0 = coarse_start_block(coeffs, kgrid, k, columns)
            if route == "q-batched":
                x0 = jax.lax.with_sharding_constraint(x0, batch_mat_shard)
            values, vectors, steps, res = top_block_eigh(mat, x0, (0, nb_keep))
            return values[:, :states], vectors[:, :, :states], steps, res
        return node_route_map(route, one, batch_k)

    # One kernel per route; ``admit_node_route`` below prices each by its
    # compiled program and returns the admitted one's executable (cached by
    # geometry + WS table).
    if not use_active and not return_coeffs:
        def _kpath_program(route):
            @partial(jax.jit, out_shardings=(batch_eig_shard, rep, rep))
            def _kpath_batch(batch_k, fH_R, code, coeffs, columns):
                values, _, steps, res = _top_block(batch_k, fH_R, code,
                                                   coeffs, columns, route)
                return values, steps, res
            return _kpath_batch
    else:
        def _kpath_program(route):
            @partial(
                jax.jit,
                out_shardings=(batch_eig_shard, batch_vec_shard, rep, rep))
            def _kpath_batch(batch_k, fH_R, code, coeffs, columns):
                return _top_block(batch_k, fH_R, code, coeffs, columns, route)
            return _kpath_batch

    fermi_energy = float(wfn.efermi)
    # Exact scalar subtracted from every reported path energy below.  Keep it
    # even though the historical ``fermi_energy`` return remains zero after
    # shifting, so downstream plots can reference the same spectrum to a
    # separately authenticated physical chemical potential without trying to
    # reconstruct this offset from an approximate path/coarse coincidence.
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
    coeffs_on_path = None

    if kpath_frac is not None:
        # Wrap + pad the tiny (nq, 3) path coordinate table on host (zero XLA
        # compiles and zero D2H round-trip at the coincidence receipt below),
        # then commit once with device_put_process_local.
        _t0 = _perf()                                      # instrument:
        ndev = spec_divisor(mesh_xy, P(('x', 'y'), None), axis=0)
        nq = int(kpath_frac.shape[0])
        # Byte-driven k-path batch sized from device room (falling back to
        # runtime.tiles.tile_units when room is unavailable, e.g. CPU): avoids
        # scanning fH_R and syncing once per ndev points while staying within
        # memory.room headroom.
        from common.gpu_utils import shared_device_room
        from runtime.tiles import tile_units
        _bytes_per_q_global = max(
            1, 4 * 16 * int(rank) * int(rank) + 4 * 16 * int(rank) * int(nb_keep))
        _bytes_per_q_dev = max(1, (_bytes_per_q_global + max(ndev, 1) - 1) // max(ndev, 1))
        _room = shared_device_room("htransform path q-batch")
        if isinstance(_room, (int, np.integer)) and int(_room) > 0:
            _raw_bs = max(1, min(nq, int(_room) // (5 * _bytes_per_q_dev)))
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
        columns = device_put_process_local(start_columns(
            rank, int(coeffs.shape[1])), rep)
        route, _kpath_batch = admit_node_route(
            f"htransform path fH(q) top block ({rank}^2)", _kpath_program,
            (wrapped_k[:batch_size], fH_R, ws_code, coeffs, columns),
            rank=rank, mesh_xy=mesh_xy,
            cache_key=("ht_kpath", _mesh_key(mesh_xy),
                       tuple(int(v) for v in kgrid), int(states),
                       int(nb_keep), bool(use_active), bool(return_coeffs),
                       ws_table["_cache_key"]))
        log_fn(
            f"  kpath fH(q) route {route}: q-batch={batch_size}, ndev={ndev}, "
            + (f"whole ({rank}, {rank}) matrices/device="
               f"{batch_size // ndev}" if route == "q-batched" else
               f"one q at a time, ({rank}, {rank}) tiled over the mesh"))
        timing.record("ht.kpath_prep", _perf() - _t0)      # instrument:
        _t0 = _perf()                                      # instrument:
        lambda_q_list = []
        active_selection_list = []
        physical_eigenpairs = []
        path_coeff_chunks = []
        from common.progress import LoopProgress
        _n_batches = int(nq_padded // batch_size)
        _path_progress = LoopProgress(
            _n_batches, progress_fn or (lambda *_: None),
            title="Hamiltonian interpolation along k path",
            item_name="k batch", max_updates=min(_n_batches, 12),
            enabled=progress_fn is not None).start()
        block_stats = []
        for i in range(0, nq_padded, batch_size):
            *batch_out, steps, res = _kpath_batch(
                wrapped_k[i:i+batch_size], fH_R, ws_code, coeffs, columns)
            block_stats.append((steps, res))
            if use_active:
                batch_pair = tuple(batch_out)
                physical_eigenpairs.append(batch_pair)
                jax.block_until_ready(batch_pair)
            elif return_coeffs:
                lambda_q_list.append(batch_out[0])
                path_coeff_chunks.append(batch_out[1][:, :, :states])
                jax.block_until_ready(batch_out)
            else:
                lambda_q_list.append(batch_out[0])
                jax.block_until_ready(batch_out[0])
            _path_progress.step()
        _path_progress.finish()
        _stats_host = jax.device_get(block_stats)
        log_top_block(log_fn, "htransform path", states,
                      [s for s, _ in _stats_host],
                      [r for _, r in _stats_host])
        if use_active:
            # ``Array.delete`` is deliberate: a Python ``del`` would leave
            # release timing to refcounts and could overlap the 13.18-GiB
            # fH_R and P_A(R) shards at MoS2-72.  The retained fitted-state
            # eigenpairs are O(nq*rank*states), not O(nk*rank^2).
            fH_R.delete()
            del fH_R
            active_R = restore_from_host(active_R_spill)
            jax.block_until_ready(active_R)
            del active_R_spill
            log_fn(
                "  [route] released fH_R before active_R restore; scoring "
                "retained fitted-state eigenspaces in a second path pass")
            _active_kpath_batch = _active_kpath_kernel(
                mesh_xy, route, ws_table, n_qp_corrected, states, nb_keep,
                return_coeffs)
            for i, (values, vectors) in zip(
                    range(0, nq_padded, batch_size), physical_eigenpairs):
                batch_result = _active_kpath_batch(
                    wrapped_k[i:i+batch_size], values, vectors, active_R,
                    ws_code)
                lambda_q_list.append(batch_result[0])
                if return_coeffs:
                    active_selection_list.append(batch_result[1:-1])
                    path_coeff_chunks.append(batch_result[-1])
                else:
                    active_selection_list.append(batch_result[1:])
                jax.block_until_ready(batch_result)
            active_R.delete()
            del active_R
        timing.record("ht.kpath_loop", _perf() - _t0,      # instrument:
                      count=len(lambda_q_list))            # instrument:
        _t0 = _perf()                                      # instrument:
        f_params_dev = device_put_process_local(
            np.array([a_f, n_f, shift], dtype=np.float64), rep)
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
        timing.record("ht.post_kpath", _perf() - _t0)      # instrument:
        _t0 = _perf()                                      # instrument:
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
            enk_host = np.asarray(gather_to_host(enk_sigma), dtype=np.float64)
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
        timing.record("ht.kpath_host_tail", _perf() - _t0)  # instrument:

    return {
        "nk_total": nk,
        "nb_keep": nb_keep,
        "nb_fit": int(states),
        "band_start": int(band_start),
        "n_guard_bands": n_guard_bands,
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
        "coeffs_on_path": coeffs_on_path,
        "coeffs_on_path_count": (
            int(kpath_frac.shape[0])
            if return_coeffs and kpath_frac is not None else None),
        "kpath_data": (kpath_frac, x_path, node_indices, node_labels, gamma_positions),
    }
