"""Orbit-closed nodal htransform basis.

The nodes are an orbit-closed, charge-density-weighted k-means set (the
centroid machinery of ``centroid.kmeans_cli``): the run's own ISDF centroids
when there are at most ``KMEANS_ABOVE x NODES_PER_FITTED_BAND`` per fitted
band, else a smaller selection at ``NODES_PER_FITTED_BAND`` per band
(``bandstructure.fh_interp.htransform_nodes``, cached beside the basis
artifact).  Every coarse state of the fitted window
is sampled there once, through GW's centroid face kernel
(``common.psi_G_store.load_parent_psi_G``, a direct sum over the G sphere):

    Phi_k[(s, nu), n] = psi_{nk,s}(r_nu)                       nodal values.

A point set is integer rows on a lattice, ``r = rows / lattice``: the FFT
box for k-means nodes and box centroid tables, a finer centroid lattice for a
refined centroid file (``file_io.centroids``); nodes and centroids each carry
their own.

Nodal values carry no metric, so the basis adds the diagonal quadrature
metric ``W = diag(w_nu)`` of the nodes: one non-negative weight per node
orbit, the least-squares solution of ``Phi_k^H W Phi_k = 1`` over all coarse
k (NNLS on the orbit-folded normal equations).  ``W`` is invariant under the
node permutation of every crystal operation.  A per-k Loewdin step makes the
coefficients exactly orthonormal,

    G_k = Phi_k^H W Phi_k,   C_k = W^{1/2} Phi_k G_k^{-1/2},   C_k^H C_k = 1,

and ``ctilde[k, n, (s, nu)] = C_k[(s, nu), n]`` is used exactly like an
orthonormal coefficient array (``C f C^H``).  ``C f C^H`` is unchanged by
window unitaries that commute with ``f`` and ``G_k`` is gauge-covariant, so a
node-pair kernel with per-pair Wigner-Seitz images (``common.ws_images``) is
exactly covariant.  The fit logs ``eps = max_k ||G_k - 1||_2``.  A
zero-weight node's row of ``C`` is exactly zero, so it is dropped from the
rank axis (whole orbits, since ``W`` is orbit-tied); the ISDF centroids stay
the back-map targets.

:class:`NodalInterp` carries the nodal values ``Phi``, the node geometry and,
when the nodes are not the ISDF centroids, the same states sampled at the
centroids (the back-map TARGETS, ``Phi^T``).  The BSE recovers ``psi(r_mu)``
at the centroids at a fine q from the back-map kernel ``Phi^T (-f) C^H``
(``bandstructure.bse_setup``).  :func:`iter_galerkin_rchunks` continues the
coefficient space to the full grid (least-squares rows) for the refit
consumers only.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map
from common.collectives import device_put_process_local, gather_to_host
from common.log import get_logger, message
from common.wfn_transforms import FULL_BLOCH_TRANSFORM_SCHEME
from runtime.padding import spec_divisor

log = get_logger(__name__)


__all__ = [
    "COUNT_A_ATOM",
    "COUNT_A_BAND",
    "COUNT_BUFFER",
    "COUNT_GAMMA",
    "COUNT_MATERIAL_DENSITY",
    "COUNT_UNREFINED",
    "GalerkinBasis",
    "GalerkinBasisMismatch",
    "HTransformNodeBudget",
    "LOWER_MANIFOLD_MIN_GAP_EV",
    "LowerManifoldSplit",
    "NODE_EXPANSION_FACTOR",
    "NODE_METRIC_EPS_TARGET",
    "NODE_METRIC_EPS_WARN",
    "NodalInterp",
    "find_gapped_lower_manifold_split",
    "fit_galerkin_basis",
    "galerkin_rank_record",
    "htransform_node_budget",
    "iter_galerkin_rchunks",
    "read_galerkin_basis",
    "spinor_band_count",
    "verify_lower_manifold_split",
    "write_galerkin_basis",
]


NODE_SELECTION_VERSION = "kmeans-nodes-orbit-nnls-loewdin-v3"

#: Metric quality above which the fit warns.  Si 4^3 (36 fitted spinor
#: bands, orbit-closed k-means, fit window 0:36): eps 0.37 / 0.12 / 1.6e-2 /
#: 1.9e-3 / 1.0e-3 at 312 / 432 / 588 / 780 / 1100 nodes; off-grid DFT max
#: error 62.7 meV at 312 nodes against 27.4 at 780 (MAE 8.03 / 6.76): the
#: max doubles between eps 0.1 and 0.4.  MoS2 9x9 at 1198 centroids reads
#: eps 1.7e-2 with the same error as the 1183-node k-means set (4.6e-2).
NODE_METRIC_EPS_WARN = 1.0e-1
#: Layer-2 self-auditing metric target (half of NODE_METRIC_EPS_WARN).
NODE_METRIC_EPS_TARGET = 5.0e-2
#: Bounded Layer-2 node expansion multiplier when initial eps > target.
NODE_EXPANSION_FACTOR = 1.4
#: Minimum verified global band gap (eV) for Kohn-analytic lower-manifold
#: isolation of deep semicore states [0, b_split) from [b_split, b1).
LOWER_MANIFOLD_MIN_GAP_EV = 3.0
#: Legacy node count per fitted spinor band that reached eps <= 1e-2 on Si 4^3.
NODES_PER_FITTED_BAND = 22
#: The ISDF centroids are kept as the nodes up to this factor above the
#: Layer-1 adaptive node budget (a selection that drops only a few percent
#: saves nothing and can worsen eps: MoS2 1198 -> 1183).
KMEANS_ABOVE = 1.25
#: Phase-space skin & quadrature constants shared with ``centroid.count_rule``
#: (fe3883cc3).
COUNT_A_ATOM = 0.1425
COUNT_A_BAND = 0.0157
COUNT_MATERIAL_DENSITY = 1.0e-3
COUNT_GAMMA = 1.45
COUNT_UNREFINED = 1.65
COUNT_BUFFER = 1.10
_BASIS_FORMAT = 6
_BASIS_ARRAYS = ("galerkin_ctilde", "galerkin_nodal", "galerkin_loewdin",
                 "galerkin_target")
_BASIS_META = "galerkin_"


class GalerkinBasisMismatch(ValueError):
    """A complete basis artifact fitted for other inputs or another format.

    Raised only by the provenance/format comparison, so a caller may refit
    on it; a corrupt or incomplete artifact still raises plain ValueError.
    """


class _StaticArrayKey:
    """Hashable O(1) wrapper around a read-only host NumPy array for JAX pytree aux_data.

    Avoids converting (N_mu, 3) float arrays into nested Python tuples on every
    JIT dispatch (tree_flatten) while preserving exact value-based equality and
    cache keys across JAX compilations.
    """
    __slots__ = ("array", "_shape", "_dtype", "_digest", "_hash")

    def __init__(self, arr: np.ndarray):
        import hashlib
        contiguous = np.ascontiguousarray(arr)
        self.array = contiguous
        self._shape = contiguous.shape
        self._dtype = contiguous.dtype
        self._digest = hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).digest()
        self._hash = hash((self._shape, self._dtype, self._digest))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, _StaticArrayKey):
            return False
        return (self._shape == other._shape
                and self._dtype == other._dtype
                and self._digest == other._digest)


@jax.tree_util.register_pytree_node_class
class NodalInterp:
    """Nodal values of the fitted states, the node geometry and the targets.

    ``nodal`` ``(nk, nb, rank)`` holds ``Phi_k[(s, nu), n] = psi_{nk,s}(r_nu)``
    on the carried ``(s, nu)`` rank axis (rows past ``ns*n_nodes`` are
    exact-null pad).  The geometry every node-pair Fourier sum needs is
    static pytree data: ``node_frac`` ``(n_nodes, 3)`` lattice coordinates
    (carried row ``s*n_nodes + nu`` sits at node ``nu``), the lattice
    ``(3, 3)`` rows ``a_i`` in bohr, ``sys_dim`` and ``nspinor``.

    The back-map TARGETS are the ISDF centroids, where the BSE reads
    ``psi``: ``target`` ``(nk, nb, t_carrier)`` holds the same states there
    on the ``(s, mu)`` axis and ``target_frac`` ``(n_mu, 3)`` their
    positions; both ``None`` when the nodes are the centroids (then the
    targets are the nodes).  ``shape`` is ``(rank, nspinor, n_mu)``, the
    extents the BSE consumers read.
    """

    def __init__(self, nodal, node_frac, lattice_bohr, sys_dim, nspinor,
                 target=None, target_frac=None, *, rank_carrier=None,
                 n_targets=None, _aux_keys=None):
        self.nodal = nodal
        if _aux_keys is not None:
            self._node_key, self._lattice_key, self._target_key = _aux_keys
            self.node_frac = self._node_key.array
            self.lattice_bohr = self._lattice_key.array
            self.target_frac = (None if self._target_key is None
                                else self._target_key.array)
        else:
            self.node_frac = np.asarray(node_frac, dtype=np.float64)
            self.lattice_bohr = np.asarray(lattice_bohr, dtype=np.float64)
            self._node_key = _StaticArrayKey(self.node_frac)
            self._lattice_key = _StaticArrayKey(self.lattice_bohr)
            self.target_frac = (None if target_frac is None else
                                np.asarray(target_frac, dtype=np.float64))
            self._target_key = (None if self.target_frac is None else
                                _StaticArrayKey(self.target_frac))
        self.sys_dim = int(sys_dim)
        self.nspinor = int(nspinor)
        if (target is None) != (self.target_frac is None):
            raise ValueError("NodalInterp: target and target_frac go together")
        self.target = target
        if nodal is not None:
            self._rank_carrier = int(nodal.shape[2])
        elif rank_carrier is not None:
            self._rank_carrier = int(rank_carrier)
        else:
            raise ValueError(
                "NodalInterp: rank_carrier is required when nodal is None")
        if self.target_frac is not None:
            self._n_targets = int(self.target_frac.shape[0])
        elif n_targets is not None:
            self._n_targets = int(n_targets)
        else:
            self._n_targets = int(self.node_frac.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.node_frac.shape[0])

    @property
    def targets_are_nodes(self) -> bool:
        return self.target is None

    @property
    def target_values(self):
        """``(nk, nb, t_carrier)`` states at the targets (the nodes' own
        nodal values when the targets are the nodes)."""
        val = self.nodal if self.target is None else self.target
        if val is None:
            raise RuntimeError(
                "NodalInterp was loaded with need_backmap=False; "
                "nodal/target back-map values are not resident")
        return val

    @property
    def target_positions(self) -> np.ndarray:
        return self.node_frac if self.target is None else self.target_frac

    @property
    def shape(self):
        return (self._rank_carrier, self.nspinor, self._n_targets)

    def tree_flatten(self):
        aux = (self._node_key, self._lattice_key, self.sys_dim,
               self.nspinor, self._target_key,
               self._rank_carrier, self._n_targets)
        return (self.nodal, self.target), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children[0], aux[0].array, aux[1].array,
                   aux[2], aux[3], target=children[1],
                   target_frac=None if aux[4] is None else aux[4].array,
                   rank_carrier=aux[5], n_targets=aux[6],
                   _aux_keys=(aux[0], aux[1], aux[4]))


@dataclass(frozen=True)
class GalerkinBasis:
    """One fitted nodal basis.

    ``ctilde`` ``(nk, nb, rank)`` holds the orthonormal coefficients
    ``C_k`` (module docstring) on the ``(s, nu)`` rank axis;
    ``basis_at_nodes`` is the :class:`NodalInterp` (nodal values and node
    geometry); ``loewdin`` is ``G_k^{-1/2}`` on the band x/y face,
    with both band extents mesh-padded (the artifact stores physical bands).
    ``node_weights``
    are the metric weights ``w_nu``, ``metric_eps = max_k ||G_k - 1||_2``.
    ``rank_physical = ns * n_nodes`` excludes the exact-null mesh pad.
    ``node_indices`` are the nodes' rows on their lattice (zero-weight nodes
    dropped; ``basis_at_nodes.node_frac`` holds the positions);
    ``requested_nodes`` the node set the fit was asked for, when
    it differs (the artifact's provenance).  ``refit_rcond`` (deck
    key ``htransform_qr_eps``) is used only by :func:`iter_galerkin_rchunks`,
    the relative cutoff of its node-Gram pseudo-inverse.  ``fit_seconds`` is
    the fit wall.
    """

    ctilde: jax.Array
    basis_at_nodes: NodalInterp
    rank_physical: int
    band_range: tuple[int, int]
    node_indices: tuple
    loewdin: jax.Array = None
    node_weights: tuple = ()
    metric_eps: float = 0.0
    refit_rcond: float = 1.0e-3
    n_orbits: int = 0
    fit_seconds: float = 0.0
    requested_nodes: tuple = ()
    expanded_from: int = 0

    def __post_init__(self) -> None:
        if self.ctilde.ndim != 3:
            raise ValueError(
                f"GalerkinBasis.ctilde must be (nk, nb, rank); got "
                f"{tuple(self.ctilde.shape)}")
        rank = int(self.ctilde.shape[2])
        if tuple(self.basis_at_nodes.shape[:1]) != (rank,) \
                or self.basis_at_nodes.node_frac.shape != (
                    len(self.node_indices), 3):
            raise ValueError(
                "GalerkinBasis rank mismatch: ctilde carries "
                f"{rank}, interpolation operator "
                f"{tuple(self.basis_at_nodes.shape)}, node table "
                f"{self.basis_at_nodes.node_frac.shape}")
        ns = int(self.basis_at_nodes.shape[1])
        n_nodes = len(self.node_indices)
        if int(self.rank_physical) != ns * n_nodes or \
                not 0 < int(self.rank_physical) <= rank:
            raise ValueError(
                f"GalerkinBasis.rank_physical={self.rank_physical} must be "
                f"nspinor*n_nodes={ns}*{n_nodes} inside the carrier {rank}")
        b0, b1 = (int(v) for v in self.band_range)
        if b1 - b0 != int(self.ctilde.shape[1]):
            raise ValueError(
                f"GalerkinBasis band range [{b0},{b1}) has width {b1-b0}, "
                f"but ctilde carries {int(self.ctilde.shape[1])} bands")

    @property
    def rank_carrier(self) -> int:
        return int(self.ctilde.shape[2])


def galerkin_rank_record(basis: GalerkinBasis, *, meta) -> dict:
    """The node receipt of a fitted or restored basis (host only)."""
    nk, nb, carrier = (int(n) for n in basis.ctilde.shape)
    physical = int(basis.rank_physical)
    return {
        "method": "kmeans_nodes",
        "selection_version": NODE_SELECTION_VERSION,
        "stacked_states": nk * nb,
        "centroids": int(basis.basis_at_nodes.shape[2]),
        "nodes": len(basis.node_indices),
        "orbits": int(basis.n_orbits),
        "retained_rank": physical,
        "carried_rank": carrier,
        "null_padding": carrier - physical,
        "fit_seconds": float(basis.fit_seconds),
        "metric_eps": float(basis.metric_eps),
        "zero_weight_nodes": (len(basis.requested_nodes) - len(basis.node_indices)
                              if basis.requested_nodes else 0),
    }


def _basis_text(value: str) -> np.ndarray:
    return np.frombuffer(str(value).encode(), dtype=np.uint8).astype(np.int32)


def _basis_decode(value) -> str:
    raw = np.asarray(value, dtype=np.int32).reshape(-1)
    if np.any((raw < 0) | (raw > 255)):
        raise ValueError("Galerkin basis text metadata contains a non-byte")
    return bytes(raw.astype(np.uint8)).decode()


def _basis_digest(indices, lattice=None, fft_grid=None) -> tuple[tuple[int, ...], str]:
    """Shape and digest of point rows on ``lattice``; the lattice enters the
    digest only off the FFT box, so a box set keeps its earlier identity."""
    values = np.ascontiguousarray(np.asarray(indices, dtype="<i8"))
    shape = tuple(int(n) for n in values.shape)
    digest = hashlib.sha256()
    digest.update(np.asarray(shape, dtype="<i8").tobytes())
    digest.update(values.tobytes())
    if lattice is not None:
        grid = np.asarray(lattice, dtype="<i8").reshape(3)
        if fft_grid is None or not np.array_equal(grid, np.asarray(fft_grid, dtype="<i8").reshape(3)):
            digest.update(grid.tobytes())
    return shape, digest.hexdigest()


def _basis_provenance(*, wfn, meta, centroid_indices, node_indices,
                      band_range, bispinor, refit_rcond,
                      centroid_lattice=None, node_lattice=None) -> dict:
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME, wfn_fingerprint)

    b0, b1 = (int(n) for n in band_range)
    fft_grid = tuple(int(n) for n in meta.fft_grid)
    cent_lat = fft_grid if centroid_lattice is None else tuple(int(n) for n in centroid_lattice)
    node_lat = fft_grid if node_lattice is None else tuple(int(n) for n in node_lattice)
    shape, centroid_hash = _basis_digest(centroid_indices, cent_lat, fft_grid)
    node_shape, node_hash = _basis_digest(node_indices, node_lat, fft_grid)
    refit_rcond = float(refit_rcond)
    if b1 <= b0:
        raise ValueError("Galerkin basis band window is empty")
    if not 0.0 < refit_rcond < 1.0:
        raise ValueError("htransform_qr_eps must lie in (0,1)")
    return {
        "band_range": (b0, b1), "nk": int(meta.nk_tot), "nb": b1 - b0,
        "nspinor": int(meta.nspinor),
        "fft_grid": tuple(int(n) for n in meta.fft_grid),
        "kgrid": tuple(int(n) for n in meta.kgrid),
        "bispinor": bool(bispinor), "centroid_shape": shape,
        "centroid_hash": centroid_hash, "node_shape": node_shape,
        "node_hash": node_hash, "wfn_hash": wfn_fingerprint(wfn),
        "wfn_scheme": WFN_FINGERPRINT_SCHEME,
        "transform_scheme": FULL_BLOCH_TRANSFORM_SCHEME,
        "refit_rcond": refit_rcond, "selection": NODE_SELECTION_VERSION,
    }


def _basis_check(basis: GalerkinBasis, provenance: dict) -> None:
    if tuple(basis.band_range) != provenance["band_range"] \
            or tuple(basis.ctilde.shape[:2]) != (
                provenance["nk"], provenance["nb"]) \
            or tuple(basis.basis_at_nodes.shape[1:]) != (
                provenance["nspinor"], provenance["centroid_shape"][0]):
        raise ValueError("Galerkin basis payload disagrees with provenance")
    if basis.refit_rcond != provenance["refit_rcond"]:
        raise ValueError("Galerkin basis qr_eps disagrees with provenance")
    if len(basis.requested_nodes or basis.node_indices) != \
            provenance["node_shape"][0]:
        raise ValueError("Galerkin basis node count disagrees with provenance")


def _basis_write_meta(io, basis: GalerkinBasis, provenance: dict) -> None:
    integer = {
        "format": [_BASIS_FORMAT], "rank": [basis.rank_physical],
        "band_range": provenance["band_range"],
        "nk_nb_nspinor": [provenance[k] for k in ("nk", "nb", "nspinor")],
        "fft_grid": provenance["fft_grid"], "kgrid": provenance["kgrid"],
        "bispinor": [provenance["bispinor"]],
        "centroid_shape": provenance["centroid_shape"],
        "node_shape": provenance["node_shape"],
        "targets": [int(not basis.basis_at_nodes.targets_are_nodes)],
        "orbits": [basis.n_orbits],
    }
    for name, value in integer.items():
        io.write_attr(_BASIS_META + name, np.asarray(value, dtype=np.int32))
    io.write_attr(_BASIS_META + "controls", np.asarray([
        provenance["refit_rcond"], basis.fit_seconds, basis.metric_eps], dtype=np.float64))
    io.write_attr(_BASIS_META + "node_weights",
                  np.asarray(basis.node_weights, dtype=np.float64))
    kept = set(basis.node_indices)
    io.write_attr(_BASIS_META + "node_keep", np.asarray(
        [int(row in kept) for row in (basis.requested_nodes or basis.node_indices)],
        dtype=np.int32))
    for name, value in (
            ("centroid_hash", provenance["centroid_hash"]),
            ("node_hash", provenance["node_hash"]),
            ("wfn_hash", provenance["wfn_hash"]),
            ("wfn_scheme", provenance["wfn_scheme"]),
            ("transform_scheme", provenance["transform_scheme"]),
            ("selection", provenance["selection"])):
        io.write_attr(_BASIS_META + name, _basis_text(value))
    # SlabIO's write_attr queues a small dataset for the rank-0 reopen after
    # collective close; read_small is its matching collective reader.
    io.write_attr(_BASIS_META + "complete", np.asarray([1], dtype=np.int32))


def write_galerkin_basis(path, basis: GalerkinBasis, *, wfn, meta,
                         centroid_indices, bispinor, refit_rcond,
                         mesh_xy: Mesh, centroid_lattice=None,
                         node_lattice=None) -> None:
    """Collectively publish one immutable mesh-neutral basis artifact.

    ``centroid_lattice`` / ``node_lattice`` are the lattices of the centroid
    rows and of ``basis.node_indices`` (default: the FFT box); both enter the
    provenance digests.
    """
    import os
    from common.collectives import barrier, process_count, process_rank
    from file_io.slab_io import SlabIO

    provenance = _basis_provenance(
        wfn=wfn, meta=meta, centroid_indices=centroid_indices,
        centroid_lattice=centroid_lattice,
        node_indices=basis.requested_nodes or basis.node_indices,
        node_lattice=node_lattice, band_range=basis.band_range,
        bispinor=bispinor, refit_rcond=refit_rcond)
    _basis_check(basis, provenance)
    destination = os.path.abspath(os.fspath(path))
    job, step = os.environ.get("SLURM_JOB_ID", "local"), os.environ.get(
        "SLURM_STEP_ID")
    if process_count() > 1 and not step:
        raise RuntimeError("multi-process basis publication requires a shared step id")
    token = f"{job}.{step}" if step else f"{job}.{os.getpid()}"
    staging = destination + ".partial." + token
    if os.path.lexists(destination) or os.path.lexists(staging):
        raise FileExistsError(
            f"immutable Galerkin destination/staging exists: "
            f"{destination} / {staging}")
    barrier("galerkin_basis.staging")
    physical = int(basis.rank_physical)
    nk, nb = (int(n) for n in basis.ctilde.shape[:2])
    nodes = basis.basis_at_nodes
    values = (basis.ctilde, nodes.nodal, basis.loewdin, nodes.target)
    shapes = ((nk, nb, physical), (nk, nb, physical), (nk, nb, nb),
              (nk, nb, int(nodes.nspinor) * int(nodes.shape[2])))
    values, shapes = (values, shapes) if nodes.target is not None else (
        values[:3], shapes[:3])
    with SlabIO(staging, mode="w", mesh=mesh_xy) as io:
        for name, value, shape in zip(_BASIS_ARRAYS, values, shapes):
            io.create_dataset(name, shape=shape, dtype=value.dtype)
            io.write_slab(name, value)
        _basis_write_meta(io, basis, provenance)
    if process_rank() == 0:
        try:
            os.link(staging, destination)  # no-clobber atomic visibility
            os.unlink(staging)
        except OSError:
            pass  # peers must reach the attribution barrier before refusal
    barrier("galerkin_basis.published")
    if os.path.lexists(staging) or not os.path.isfile(destination):
        raise RuntimeError("atomic Galerkin basis publication failed")


def _basis_read_meta(io) -> dict:
    small = lambda name, dtype: np.asarray(io.read_small(
        _BASIS_META + name, dtype=dtype)).reshape(-1)
    if int(small("complete", np.int32)[0]) != 1:
        raise ValueError("Galerkin basis artifact is incomplete")
    version = int(small("format", np.int32)[0])
    if version != _BASIS_FORMAT:
        raise GalerkinBasisMismatch(
            f"Galerkin basis format {version} is unsupported (this build "
            f"reads the nodal format {_BASIS_FORMAT}); it is refit")
    band = small("band_range", np.int32)
    extents = small("nk_nb_nspinor", np.int32)
    controls = small("controls", np.float64)
    counts = small("orbits", np.int32)
    text = lambda name: _basis_decode(small(name, np.int32))
    if text("selection") != NODE_SELECTION_VERSION:
        raise GalerkinBasisMismatch(
            f"Galerkin basis node version {text('selection')} is not "
            f"{NODE_SELECTION_VERSION}; it is refit")
    return {
        "rank": int(small("rank", np.int32)[0]),
        "band_range": tuple(int(n) for n in band),
        "nk": int(extents[0]), "nb": int(extents[1]),
        "nspinor": int(extents[2]),
        "fft_grid": tuple(int(n) for n in small("fft_grid", np.int32)),
        "kgrid": tuple(int(n) for n in small("kgrid", np.int32)),
        "bispinor": bool(small("bispinor", np.int32)[0]),
        "centroid_shape": tuple(int(n) for n in small(
            "centroid_shape", np.int32)),
        "node_shape": tuple(int(n) for n in small("node_shape", np.int32)),
        "targets": bool(small("targets", np.int32)[0]),
        "centroid_hash": text("centroid_hash"),
        "node_hash": text("node_hash"), "wfn_hash": text("wfn_hash"),
        "wfn_scheme": text("wfn_scheme"),
        "transform_scheme": text("transform_scheme"),
        "refit_rcond": float(controls[0]), "fit_seconds": float(controls[1]),
        "metric_eps": float(controls[2]),
        "node_weights": tuple(float(v) for v in small(
            "node_weights", np.float64)),
        "selection": text("selection"),
        "n_orbits": int(counts[0]),
        "node_keep": small("node_keep", np.int32).astype(bool),
    }


def read_galerkin_basis(path, *, wfn, meta, centroid_indices, node_indices,
                        band_range, bispinor, refit_rcond, mesh_xy: Mesh,
                        extra_rank_pad: int = 0,
                        need_backmap: bool = True,
                        ctilde_spec: P | None = None,
                        centroid_lattice=None,
                        node_lattice=None) -> GalerkinBasis:
    """Collectively validate and read a basis on the caller's target mesh.

    The centroid and node rows are compared with the artifact together with
    their lattices (``centroid_lattice``, ``node_lattice``, defaulting to
    ``meta.fft_grid``).  When ``need_backmap=False``, skips reading unread
    ``nodal``, ``loewdin``, and ``target`` datasets while preserving full
    provenance and geometry metadata.  ``ctilde_spec`` optionally places
    ``ctilde`` directly into its consumer layout (e.g. ``P(None, None, 'x')``)
    to eliminate a post-read reshard.
    """
    import os
    from file_io.slab_io import SlabIO

    expected = _basis_provenance(
        wfn=wfn, meta=meta, centroid_indices=centroid_indices,
        centroid_lattice=centroid_lattice, node_indices=node_indices,
        node_lattice=node_lattice, band_range=band_range, bispinor=bispinor,
        refit_rcond=refit_rcond)
    with SlabIO(os.path.abspath(os.fspath(path)), mode="r", mesh=mesh_xy) as io:
        stored = _basis_read_meta(io)
        mismatches = [key for key in expected if stored.get(key) != expected[key]]
        if mismatches:
            raise GalerkinBasisMismatch(
                "Galerkin basis provenance mismatch: " + ", ".join(mismatches))
        carrier = _rank_carrier(stored["rank"], mesh_xy, extra_rank_pad)
        rows = P(None, None, ("x", "y"))
        c_spec = rows if ctilde_spec is None else ctilde_spec
        nk, nb = stored["nk"], stored["nb"]
        # SlabIO's registered shape>dataset contract zero-extends the physical
        # logical dataset directly into the mesh-legal carrier shape.
        ctilde = io.read_slab(
            _BASIS_ARRAYS[0], shape=(nk, nb, carrier), partition_spec=c_spec)
        nodal = None
        loewdin = None
        target = None
        if need_backmap:
            nb_pad = -(-nb // int(mesh_xy.shape['x'])) * int(mesh_xy.shape['x'])
            nodal = io.read_slab(
                _BASIS_ARRAYS[1], shape=(nk, nb, carrier), partition_spec=rows)
            loewdin = io.read_slab(
                _BASIS_ARRAYS[2], shape=(nk, nb_pad, nb_pad),
                partition_spec=P(None, 'x', 'y'))
            if stored["targets"]:
                t_carrier = _rank_carrier(
                    stored["nspinor"] * stored["centroid_shape"][0], mesh_xy, 0)
                target = io.read_slab(
                    _BASIS_ARRAYS[3], shape=(nk, nb, t_carrier),
                    partition_spec=rows)
    requested = np.asarray(node_indices, dtype=np.int64).reshape(-1, 3)
    kept = requested[stored["node_keep"]]
    basis = GalerkinBasis(
        ctilde=ctilde,
        basis_at_nodes=_node_interp(
            kept, node_lattice, nodal, meta=meta, wfn=wfn,
            nspinor=stored["nspinor"], target=target,
            centroid_indices=centroid_indices,
            centroid_lattice=centroid_lattice,
            rank_carrier=carrier,
            n_targets=stored["centroid_shape"][0]),
        rank_physical=stored["rank"], band_range=stored["band_range"],
        node_indices=_index_rows(kept), loewdin=loewdin,
        node_weights=stored["node_weights"],
        metric_eps=stored["metric_eps"],
        refit_rcond=stored["refit_rcond"], n_orbits=stored["n_orbits"],
        fit_seconds=stored["fit_seconds"],
        requested_nodes=(_index_rows(requested)
                         if len(kept) != len(requested) else ()))
    _basis_check(basis, expected)
    return basis


def _rank_carrier(physical: int, mesh_xy: Mesh, extra_rank_pad: int) -> int:
    from runtime.padding import padded_axis
    if int(extra_rank_pad) < 0:
        raise ValueError("extra_rank_pad must be non-negative")
    return padded_axis(
        int(physical), mesh_xy, name="Galerkin nodal rank carrier",
        specs=((P("x", None), 0), (P(None, "y"), 1),
               (P(None, None, ("x", "y")), 2)),
        extra=int(extra_rank_pad)).carrier


def _index_rows(indices) -> tuple:
    """Lattice rows ``(n, 3)`` as a hashable tuple of int triples."""
    return tuple(tuple(int(v) for v in row)
                 for row in np.asarray(indices, dtype=np.int64).reshape(-1, 3))


def _node_interp(node_indices, node_lattice, nodal, *, meta, wfn,
                 nspinor: int, target=None, centroid_indices=None,
                 centroid_lattice=None, rank_carrier: int | None = None,
                 n_targets: int | None = None) -> NodalInterp:
    """The :class:`NodalInterp` of the nodes around ``nodal`` (positions
    ``rows / lattice``); with ``target`` the states at the ISDF centroids
    ``centroid_indices`` on ``centroid_lattice``."""
    from common.ws_images import lattice_bohr
    from file_io.centroids import rows_to_frac
    node_lat = meta.fft_grid if node_lattice is None else node_lattice
    cent_lat = meta.fft_grid if centroid_lattice is None else centroid_lattice
    rows = lambda idx: np.asarray(idx, dtype=np.int64).reshape(-1, 3)
    return NodalInterp(nodal, rows_to_frac(rows(node_indices), node_lat),
                       lattice_bohr(wfn), int(meta.sys_dim), nspinor,
                       target=target,
                       target_frac=None if target is None else
                       rows_to_frac(rows(centroid_indices), cent_lat),
                       rank_carrier=rank_carrier, n_targets=n_targets)


#: Scratch bound for one streamed normal-equation node-pair block.
QUADRATURE_BLOCK_BYTES = 1 << 26


_PRICED_EXECUTABLES: dict = {}


def _run_priced(label, fn, operands, mesh):
    """Compile once per (fn, operand layout), admit and execute beside inputs."""
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    device_budget_bytes()
    key = (fn, tuple((tuple(a.shape), str(a.dtype), getattr(a, "sharding", None))
                     for a in jax.tree.leaves(operands)))
    cached = _PRICED_EXECUTABLES.get(key)
    if cached is None:
        executable = fn.lower(*operands).compile()
        new = -agreed_chunk(-compiled_new_bytes(executable))
        cached = _PRICED_EXECUTABLES[key] = (executable, new)
    executable, new = cached
    memory.admit(label, (("mesh stage", memory.Price(
        xla=memory.Term(0.0, new * int(mesh.size), label),
        ranks=int(mesh.size), label=label)),), memory.room())
    return executable(*operands)


@lru_cache(maxsize=None)
def _mul_last_axis(mesh: Mesh, spec: P):
    return jax.jit(jnp.multiply, out_shardings=NamedSharding(mesh, spec))


@lru_cache(maxsize=None)
def _transpose_partner_kernel(mesh: Mesh, in_spec: P, out_spec: P):
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])
    fn = shard_map(partial(to_transpose_partner, p=p), mesh=mesh,
                   in_specs=in_spec, out_specs=out_spec, check_vma=False)
    return jax.jit(fn, out_shardings=NamedSharding(mesh, out_spec))


@lru_cache(maxsize=None)
def _panel_matmul_kernel(mesh: Mesh, transa: str = 'N', transb: str = 'N'):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    return cuda_lhs_jit(
        mesh,
        partial(panel_matmul, mesh=mesh, panel_bytes=TILE_BYTES,
                transa=transa, transb=transb),
        out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))


def _scale_inv_sqrt(z, v):
    return z * v[:, None, :] ** -0.5


@lru_cache(maxsize=None)
def _scale_inv_sqrt_kernel(mesh: Mesh):
    return jax.jit(_scale_inv_sqrt,
                   out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))


@lru_cache(maxsize=None)
def _regularize_normal_kernel(mesh: Mesh, n_orb: int):
    from common.collectives import transpose_xy
    from lxkit import ordered_psum
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])

    @partial(shard_map, mesh=mesh, in_specs=P('x', 'y'),
             out_specs=P('x', 'y'), check_vma=False)
    def _add_ridge_local(a_loc):
        ix = jax.lax.axis_index('x')
        iy = jax.lax.axis_index('y')
        lm, ln = a_loc.shape
        if px == py and lm == ln:
            idx = jnp.arange(lm)
            diag_loc = jnp.where(ix == iy, a_loc[idx, idx],
                                 jnp.zeros((lm,), a_loc.dtype))
            tr = ordered_psum(jnp.sum(diag_loc), ('x', 'y'))
            ridge = (1e-14 * tr / n_orb).astype(a_loc.dtype)
            g = ix * lm + idx
            add = jnp.where(ix == iy,
                            jnp.where(g < n_orb, ridge, jnp.ones((), a_loc.dtype)),
                            jnp.zeros((), a_loc.dtype))
            return a_loc.at[idx, idx].add(add)
        r = ix * lm + jnp.arange(lm)
        c = iy * ln + jnp.arange(ln)
        is_diag = r[:, None] == c[None, :]
        tr = ordered_psum(
            jnp.sum(jnp.where(is_diag, a_loc, jnp.zeros((), a_loc.dtype))),
            ('x', 'y'))
        ridge = (1e-14 * tr / n_orb).astype(a_loc.dtype)
        diag_val = jnp.where(r[:, None] < n_orb, ridge, jnp.ones((), a_loc.dtype))
        return a_loc + jnp.where(is_diag, diag_val, jnp.zeros((), a_loc.dtype))

    @partial(jax.jit, out_shardings=NamedSharding(mesh, P('x', 'y')),
             donate_argnums=(0,))
    def _regularize(a):
        a = 0.5 * (a + transpose_xy(a, mesh))
        return _add_ridge_local(a)
    return _regularize


@lru_cache(maxsize=None)
def _nodal_face_kernel(mesh: Mesh, nb_pad: int, physical: int, carrier: int):
    from common.staged_reshard import permute_sharded_axis
    yspec, fspec = P(None, 'x', None, 'y'), P(None, 'x', 'y')

    @partial(shard_map, mesh=mesh, in_specs=yspec, out_specs=fspec, check_vma=False)
    def _flatten(x):
        return x.reshape(x.shape[:2] + (-1,))

    @partial(jax.jit, out_shardings=NamedSharding(mesh, fspec))
    def _nodal(a, source):
        a = jnp.pad(a, ((0, 0), (0, nb_pad - int(a.shape[1])), (0, 0), (0, 0)))
        flat = permute_sharded_axis(_flatten(a), 2, source, mesh, fspec)
        return flat * (jnp.arange(carrier) < physical)
    return _nodal


@lru_cache(maxsize=None)
def _compact_rows_kernel(mesh: Mesh, nb: int):
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])
    rows = NamedSharding(mesh, P(None, None, ('x', 'y')))

    @partial(shard_map, mesh=mesh, in_specs=P(None, 'x', 'y'),
             out_specs=rows.spec, check_vma=False)
    def _body(a):
        if p > 1:
            a = jax.lax.all_to_all(a, 'x', split_axis=2, concat_axis=1, tiled=True)
        return to_transpose_partner(a[:, :nb], p)
    return jax.jit(_body, out_shardings=rows)


@lru_cache(maxsize=None)
def _physical_gram_kernel(mesh: Mesh, nb: int):
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])

    @partial(shard_map, mesh=mesh, in_specs=P(None, 'x', 'y'),
             out_specs=P(None, 'x', 'y'), check_vma=False)
    def _local(g_loc):
        g_loc = jnp.conj(g_loc)
        ix = jax.lax.axis_index('x')
        iy = jax.lax.axis_index('y')
        lm, ln = g_loc.shape[1], g_loc.shape[2]
        if px == py and lm == ln:
            idx = jnp.arange(lm)
            g = ix * lm + idx
            add = jnp.where(ix == iy, (g >= nb).astype(g_loc.dtype),
                            jnp.zeros((), g_loc.dtype))
            return g_loc.at[:, idx, idx].add(add[None, :])
        r = ix * lm + jnp.arange(lm)
        c = iy * ln + jnp.arange(ln)
        is_pad_diag = (r[:, None] == c[None, :]) & (r[:, None] >= nb)
        return g_loc + is_pad_diag.astype(g_loc.dtype)[None, :, :]

    return jax.jit(_local, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))


@lru_cache(maxsize=None)
def _slice_pad_bands_kernel(mesh: Mesh, lo: int, hi: int, pad_hi: int):
    @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, None, ('x', 'y'))))
    def _slice_pad(a):
        return jnp.pad(a[:, lo:hi], ((0, 0), (0, pad_hi), (0, 0)))
    return _slice_pad


@lru_cache(maxsize=None)
def _uncompact_kernel(mesh: Mesh):
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=P(None, None, ('x', 'y')),
             out_specs=face.spec, check_vma=False)
    def _uncompact(a):
        a = to_transpose_partner(a, p)
        return jax.lax.all_to_all(a, 'x', split_axis=1, concat_axis=2, tiled=True) if p > 1 else a
    return jax.jit(_uncompact, out_shardings=face)


@lru_cache(maxsize=None)
def _contract_axis_kernel(mesh: Mesh, nspinor: int, nodes: int):
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=face.spec, out_specs=face.spec, check_vma=False)
    def _contract(a):
        a = to_transpose_partner(a, p).reshape(a.shape[:2] + (nspinor, nodes // p))
        return jnp.transpose(jnp.conj(a), (3, 0, 1, 2)).reshape(1, nodes // p, -1)
    return jax.jit(_contract, out_shardings=face)


@lru_cache(maxsize=None)
def _add_gram_kernel(mesh: Mesh):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES

    @cuda_lhs_jit(mesh, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')),
                  donate_argnums=(1,))
    def _add_gram(a, g):
        return g + panel_matmul(a, a, mesh=mesh, panel_bytes=TILE_BYTES, transb='C')
    return _add_gram


@lru_cache(maxsize=None)
def _normalize_gram_kernel(mesh: Mesh, n_nodes: int):
    @partial(jax.jit, out_shardings=(NamedSharding(mesh, P(None, 'x', 'y')),
                                     NamedSharding(mesh, P())), donate_argnums=(0,))
    def _normalize(g):
        scale = jnp.sqrt(jnp.maximum(jnp.real(jnp.diagonal(g[0])), 1e-300))
        live = jnp.arange(int(g.shape[1])) < n_nodes
        unit = g / scale[None, :, None] / scale[None, None, :]
        return jnp.where(live[:, None] & live[None, :], unit, 0), scale
    return _normalize


@lru_cache(maxsize=None)
def _gram_factor_kernel(mesh: Mesh, n_nodes: int):
    @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))
    def _factor(lam, vec, scale, cut):
        keep = lam[0] > cut * jnp.max(lam[0])
        col = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam[0], 1.0)), 0.0)
        row = jnp.where(jnp.arange(int(vec.shape[1])) < n_nodes, 1.0 / scale, 0.0)
        return vec * row[None, :, None] * col[None, None, :]
    return _factor


@lru_cache(maxsize=None)
def _rows_kernel(mesh: Mesh, n_nodes: int, rank: int, nspinor: int):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    p = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=face.spec,
             out_specs=P(None, ('y', 'x')), check_vma=False)
    def _compact(z):
        if p > 1:
            z = jax.lax.all_to_all(z, 'x', split_axis=2, concat_axis=1, tiled=True)
        return z[0, :n_nodes]

    @cuda_lhs_jit(mesh, out_shardings=(NamedSharding(mesh, P(None, None, ('y', 'x'))),
                                       NamedSharding(mesh, P()), face))
    def _rows(factor, acc):
        zeta = panel_matmul(factor, panel_matmul(factor, acc, mesh=mesh,
            panel_bytes=TILE_BYTES, transa='C'), mesh=mesh, panel_bytes=TILE_BYTES)
        fitted = jnp.sum(jnp.real(jnp.conj(acc) * zeta))
        values = _compact(zeta)
        out = jnp.zeros((rank, nspinor, values.shape[-1]), dtype=values.dtype)
        def spin(s, out):
            return jax.lax.dynamic_update_slice(out, values[:, None, :],
                (jnp.int32(s * n_nodes), jnp.int32(s), jnp.int32(0)))
        return jax.lax.fori_loop(0, nspinor, spin, out), fitted, zeta
    return _rows


@lru_cache(maxsize=None)
def _part_residual_kernel(mesh: Mesh, nspinor: int):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    rep = NamedSharding(mesh, P())

    @cuda_lhs_jit(mesh, out_shardings=(rep, rep))
    def _part_residual(phi, psi, zeta):
        bands = int(phi.shape[2]) // (int(psi.shape[0]) * nspinor)
        sampled = _psi_matrix(psi, mesh, bands)
        predicted = panel_matmul(phi, zeta, mesh=mesh, panel_bytes=TILE_BYTES, transa='C')
        return jnp.sum(jnp.abs(sampled - predicted) ** 2), jnp.sum(jnp.abs(sampled) ** 2)
    return _part_residual


@lru_cache(maxsize=None)
def _quadrature_normal_kernel(mesh: Mesh, width: int, rows: int, padded: int,
                              q: int, nk: int):
    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, None, None, 'x'), P(None, None, None, 'y'), P('x'), P('y')),
             out_specs=(P('x', 'y'), P('x')), check_vma=False)
    def normal(left, right, oi, oj):
        def add_k(a, k):
            l = jnp.pad(left[k], ((0, 0), (0, 0), (0, padded - width)))
            li = jnp.pad(oi, (0, padded - width), constant_values=q)
            def add_rows(a, i):
                start = i * rows
                part = jax.lax.dynamic_slice_in_dim(l, start, rows, axis=2)
                dot = jnp.einsum('bsi,btj->sitj', part, jnp.conj(right[k]))
                block = jnp.sum(jnp.real(dot * jnp.conj(dot)), axis=(0, 2))
                folded = jax.ops.segment_sum(block.T, oj, q).T
                labels_i = jax.lax.dynamic_slice_in_dim(li, start, rows)
                return a + jax.ops.segment_sum(folded, labels_i, q), None
            a, _ = jax.lax.scan(add_rows, a, jnp.arange(padded // rows))
            return a, None
        a, _ = jax.lax.scan(add_k, jnp.zeros((q, q), jnp.float64), jnp.arange(nk))
        norm = jnp.sum(jnp.real(left * jnp.conj(left)), axis=(0, 1, 2))
        return a, jax.ops.segment_sum(norm, oi, q)
    return jax.jit(normal, out_shardings=(NamedSharding(mesh, P('x', 'y')),
                                          NamedSharding(mesh, P('x'))))


def _orbit_pack(labels, p):
    """Whole-orbit point blocks; only linear geometry metadata is on hosts."""
    labels = np.asarray(labels, dtype=np.int32)
    n_orb = int(labels.max()) + 1
    q = -(-n_orb // p)
    counts = np.bincount(labels, minlength=n_orb)
    groups, loads = [[] for _ in range(p)], np.zeros(p, dtype=np.int64)
    quotas = np.minimum(q, np.maximum(0, n_orb - np.arange(p) * q))
    for orbit in np.argsort(-counts, kind="stable"):
        owner = min((i for i in range(p) if len(groups[i]) < quotas[i]),
                    key=lambda i: (loads[i], i))
        groups[owner].append(int(orbit))
        loads[owner] += counts[orbit]
    width = int(loads.max())
    source = np.zeros((p, width), dtype=np.int32)
    point_orbit = np.full((p, width), q, dtype=np.int32)
    order = np.zeros(p * q, dtype=np.int32)
    for owner, group in enumerate(groups):
        offset = 0
        for local, orbit in enumerate(group):
            points = np.flatnonzero(labels == orbit)
            source[owner, offset:offset + len(points)] = points
            point_orbit[owner, offset:offset + len(points)] = local
            order[owner * q + local] = orbit
            offset += len(points)
    return source.ravel(), point_orbit.ravel(), order, q


def _quadrature_normal(phi, labels, mesh, block_bytes):
    """Fold point-pair normal equations straight into an orbit x/y face.

    ``phi`` is ``(nk,nb,ns,n_mu_pad)`` on ``P(None,None,None,'y')``.
    Each point moves into a whole-orbit-owned block. Only one k and a
    bounded left-point block of ``sum_b phi_bsi conj(phi_btj)`` is live;
    neither the point-pair matrix nor the orbit normal matrix is gathered.
    """
    from common.staged_reshard import permute_sharded_axis
    p = int(mesh.shape['x'])
    nk, nb, ns, _ = phi.shape
    source, point_orbit, order, q = _orbit_pack(labels, p)
    width = len(source) // p
    yspec, xspec = P(None, None, None, 'y'), P(None, None, None, 'x')
    packed = permute_sharded_axis(phi, 3, source, mesh, yspec)
    packed = _mul_last_axis(mesh, yspec)(packed, jnp.asarray(point_orbit < q))
    partner = _transpose_partner_kernel(mesh, yspec, xspec)(packed)
    rows = max(1, min(width, int(block_bytes) //
                       max(1, 32 * ns * ns * width)))
    padded = -(-width // rows) * rows

    fn = _quadrature_normal_kernel(mesh, width, rows, padded, q, nk)
    oi = device_put_process_local(point_orbit, NamedSharding(mesh, P('x')))
    oj = device_put_process_local(point_orbit, NamedSharding(mesh, P('y')))
    a, b = _run_priced('nodal orbit normal equations', fn,
                        (partner, packed, oi, oj), mesh)
    n_orb = int(np.max(labels)) + 1
    return _regularize_normal_kernel(mesh, n_orb)(a), b, order


def _nodal_face(phi, indices, mesh, extra_rank_pad=0):
    """Canonical spin/node rank face, without a replicated coefficient copy.

    The raw manual reshape orders the sharded rank as (owner,spin,node).
    The shared two-exchange permutation selects the requested nodes and
    restores (spin,node), including exact-null carrier padding.
    """
    nk, nb, ns, nmu = (int(n) for n in phi.shape)
    p = int(mesh.shape['x'])
    nb_pad = -(-nb // p) * p
    indices = np.asarray(indices, dtype=np.int32)
    local = nmu // p
    source = np.concatenate([(indices // local) * (ns * local)
                             + s * local + indices % local for s in range(ns)])
    physical = ns * len(indices)
    carrier = _rank_carrier(physical, mesh, extra_rank_pad)
    source = np.pad(source, (0, carrier - physical))
    return _nodal_face_kernel(mesh, nb_pad, physical, carrier)(
        phi, jnp.asarray(source, dtype=jnp.int32))


def _compact_rows(face, nb, mesh):
    """Band/rank face to product-rank rows: one all-to-all and one permute."""
    return _compact_rows_kernel(mesh, int(nb))(face)


def _weighted_gram(phi, w, mesh):
    """``sum_s,nu conj(phi_m) w phi_n`` on the band x/y face."""
    nnode = len(w)
    raw = _nodal_face(phi, np.arange(nnode), mesh)
    ns = int(phi.shape[2])
    weights = np.pad(np.tile(np.sqrt(w), ns),
                     (0, int(raw.shape[2]) - ns * nnode))
    weighted = _mul_last_axis(mesh, P(None, 'x', 'y'))(raw, jnp.asarray(weights))
    gram = _run_priced('nodal weighted band Gram',
                       _panel_matmul_kernel(mesh, transb='C'),
                       (weighted, weighted), mesh)
    return _physical_gram_kernel(mesh, int(phi.shape[1]))(gram)


def _quadrature_metric(phi, labels, *, block_bytes: int = QUADRATURE_BLOCK_BYTES,
                        mesh_xy=None):
    """Orbit-tied nonnegative metric and its distributed band Gram.

    ``phi`` is ``(nk,nb,ns,n_mu_pad)`` on ``P(None,None,None,'y')``;
    ``labels`` names its physical nodes. Only the O(n_orbit) solution and
    node weights return to the host. The orbit normal matrix stays on the
    entire mesh, including every principal solve of the nonnegative fit.
    """
    from common.collectives import single_device_mesh
    from distrib_la import solve_nonnegative_quadratic
    if mesh_xy is None:
        mesh_xy = getattr(getattr(phi, 'sharding', None), 'mesh', None)
    mesh_xy = mesh_xy if mesh_xy is not None else single_device_mesh()
    if not isinstance(phi, jax.Array):
        phi = device_put_process_local(phi, NamedSharding(
            mesh_xy, P(None, None, None, 'y')))
    n_orb = int(np.max(labels)) + 1
    a, b, order = _quadrature_normal(phi, labels, mesh_xy, block_bytes)
    solution = solve_nonnegative_quadratic(a, b, mesh=mesh_xy,
                                           n_logical=n_orb)
    packed = np.asarray(gather_to_host(solution))[:n_orb]
    canonical = np.empty(n_orb, dtype=np.float64)
    canonical[order[:n_orb]] = packed
    w = canonical[np.asarray(labels)]
    return w, _weighted_gram(phi, w, mesh_xy)


def _loewdin(gram, *, mesh_xy=None, n_bands=None):
    """Distributed ``G^{-1/2}`` per k and ``max_k ||G_k - 1||_2``.

    A Gram whose smallest eigenvalue is within ``nb`` ulp of its largest
    is singular to roundoff and is refused. Dummy band pads have G=1.
    """
    from common.collectives import single_device_mesh
    from common.gpu_utils import shared_device_room
    from distrib_la import plan as linalg_plan
    mesh_xy = mesh_xy or getattr(getattr(gram, 'sharding', None), 'mesh', None)
    mesh_xy = mesh_xy if mesh_xy is not None else single_device_mesh()
    nb = int(gram.shape[-1]) if n_bands is None else int(n_bands)
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    if not isinstance(gram, jax.Array):
        gram = device_put_process_local(gram, face)
    vals, vecs = linalg_plan('eigh', mesh_xy, backend='distributed',
        n=int(gram.shape[-1]), batched_route='auto',
        budget_bytes=shared_device_room('nodal band Gram eigh')).batched(gram)
    vals_host = np.asarray(gather_to_host(vals))
    floor = nb * np.finfo(np.float64).eps * np.abs(vals_host).max(axis=-1)
    if not np.all(vals_host > floor[:, None]):
        raise ValueError(
            "fit_galerkin_basis: the quadrature-metric Gram Phi^H W Phi is "
            f"not positive definite (min eigenvalue {float(vals_host.min()):.3e}, "
            f"roundoff floor {float(floor.max()):.3e}); "
            "the centroid set does not resolve the fitted window")
    scaled = _scale_inv_sqrt_kernel(mesh_xy)(vecs, vals)
    inv_half = _run_priced('nodal Loewdin inverse root',
                           _panel_matmul_kernel(mesh_xy, transb='C'),
                           (scaled, vecs), mesh_xy)
    return inv_half, float(np.max(np.abs(vals_host - 1.0)))


def _orbit_labels(indices, lattice, sym, what: str):
    """Orbit label of every point of an orbit-closed set of rows on
    ``lattice`` (refused otherwise, naming the remedy)."""
    from symmetry_maps import (centroid_source_map_and_wrap,
                               permutation_orbit_labels)
    sym_matrices = np.asarray(sym.sym_matrices)
    try:
        perm, _wrap = centroid_source_map_and_wrap(
            np.asarray(indices, dtype=np.int64), sym_matrices,
            np.asarray(sym.translations)[:sym_matrices.shape[0]],
            tuple(int(n) for n in lattice))
    except RuntimeError as exc:
        raise ValueError(
            f"fit_galerkin_basis: the {what} are not orbit-closed under the "
            f"WFN's {sym_matrices.shape[0]} spatial operations, and the nodal "
            "htransform basis requires closure.  Regenerate them with "
            "centroid.kmeans_cli with the crystal's symmetries (its default; "
            f"do not pass --no-symmetries).  ({exc})"
        ) from None
    return permutation_orbit_labels(perm), int(sym_matrices.shape[0])


def _sample(wfn, meta, indices, lattice, bispinor, mesh_xy, band_range,
            band_chunk_size, *, on_chunk=None):
    """Mesh-legal ``(nk,nb,ns,n_pad)`` y-face samples, without a host gather.

    ``psi_{nk,s}(rows / lattice)`` at every full-zone k through GW's face
    kernel (``common.psi_G_store.load_parent_psi_G``: one ψ(G) read, a direct
    sum over each rank's G slots), on the FFT box or off it; returned at
    ``P(None, None, None, 'y')``.
    """
    from common.psi_G_store import load_parent_psi_G
    nb = int(band_range[1]) - int(band_range[0])
    psi_y, psi_x = load_parent_psi_G(
        wfn=wfn, mesh_xy=mesh_xy, meta=meta,
        band_range=tuple(int(v) for v in band_range),
        band_chunk=int(band_chunk_size),
        centroid_indices=np.asarray(indices, dtype=np.int64),
        centroid_lattice=tuple(int(v) for v in lattice), placement="none",
        bispinor=bool(bispinor), k_domain="full_bz",
        on_chunk=on_chunk, print_fn=log.debug).faces
    del psi_x
    psi_y = jax.jit(lambda a: a, out_shardings=NamedSharding(
        mesh_xy, P(None, None, None, 'y')))(psi_y)
    if int(psi_y.shape[2]) != int(meta.nspinor) or int(psi_y.shape[1]) != nb:
        raise ValueError(
            f"fit_galerkin_basis: centroid faces {tuple(psi_y.shape)} do "
            f"not carry ({nb} bands, {int(meta.nspinor)} spinor components)")
    return psi_y


def spinor_band_count(n_bands: int, nspinor: int) -> int:
    """Convert file band count to spinor bands ``W = (2 / n_s) * n_bands``."""
    ns = int(nspinor)
    if ns not in (1, 2):
        raise ValueError(
            f"spinor_band_count: expected nspinor in (1, 2), got {ns}")
    nb = int(n_bands)
    if nb <= 0:
        raise ValueError(
            f"spinor_band_count: n_bands must be positive, got {nb}")
    return (2 // ns) * nb


@dataclass(frozen=True)
class HTransformNodeBudget:
    """Layer-1 per-state-normalized L^2 phase-space nodal budget."""

    n_nodes: int
    floor: float
    weyl_floor: float
    spinor_bands: int
    n_semicore: float
    material_fraction: float
    window_material: float
    kappa: float
    j_target: float
    refined: bool


def _lens_same(k: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Overlap volume of two equal Fermi balls of radius ``r`` at separation ``k``."""
    full = (4.0 * np.pi / 3.0) * (r ** 3)
    part = np.pi * ((2.0 * r - k) ** 2) * (k + 4.0 * r) / 12.0
    return np.where(k <= 0.0, full, np.where(k >= 2.0 * r, 0.0, part))


def _l2_phase_space_floor(
    vol: np.ndarray,
    r: np.ndarray,
    rho_bin: np.ndarray,
    kappa: float,
    j_target: float,
    n_k: int,
) -> float:
    """Level-set count of the per-state-normalized L^2 symbol ``n_tilde_W(r, k)``."""
    k_edge = 2.0 * r
    x = (np.arange(int(n_k), dtype=np.float64) + 0.5) / float(n_k)
    k_max = k_edge + 30.0 * kappa
    k = x[None, :] * k_max[:, None]
    dk = k_max[:, None] / float(n_k)
    overlap = _lens_same(k, r[:, None])
    k_join = np.maximum(k_edge - 2.0 * kappa, r)[:, None]
    at_join = _lens_same(k_join, r[:, None])
    overlap = np.where(
        k > k_join,
        at_join * np.exp(-np.maximum(k - k_join, 0.0) / kappa),
        overlap,
    )
    weight = overlap / np.maximum(rho_bin[:, None], COUNT_MATERIAL_DENSITY)
    cells = vol[:, None] * (4.0 * np.pi * (k ** 2) * dk / ((2.0 * np.pi) ** 3))
    order = np.argsort(-weight, axis=None)
    w_s = weight.ravel()[order]
    c_s = cells.ravel()[order]
    count = np.cumsum(c_s)
    covered = np.cumsum(w_s * c_s)
    left_out = np.maximum(1.0 - covered / covered[-1], 1.0e-300)
    return float(np.interp(-math.log(j_target), -np.log(left_out), count))


def htransform_node_budget(
    *,
    n_bands: int,
    nspinor: int,
    n_atoms: int,
    rho_window: np.ndarray | None = None,
    cell_volume: float | None = None,
    n_semicore: float = 0.0,
    eps_target: float = NODE_METRIC_EPS_TARGET,
    refined: bool = True,
    max_nodes: int | None = None,
    n_bins: int = 128,
    n_k: int = 400,
) -> HTransformNodeBudget:
    """Layer-1 per-state-normalized L^2 phase-space nodal rank bound.

    Reuses ``centroid.count_rule``'s skin & quadrature constants on
    ``L = R = W = (2 / n_s) * n_bands`` spinor bands with the scale-invariant
    symbol ``lens(k; k_W, k_W) / max(rho_W(r), 1e-3)`` and exponential skin
    continuation beyond ``k_join = max(2 k_W - 2 kappa, k_W)``.  Equal
    per-band weighting matches ``eps = max_k ||G_k - I||_2`` across localized
    3d/semicore and delocalized sp/metallic states, is invariant to slab
    vacuum and scalar-vs-spinor storage, and obeys the Weyl floor ``4W - N_sc``.
    """
    W = spinor_band_count(n_bands, nspinor)
    n_at = int(n_atoms)
    if n_at <= 0:
        raise ValueError(f"htransform_node_budget: n_atoms must be positive, got {n_at}")
    if not (0.0 < float(eps_target) < 1.0):
        raise ValueError(
            f"htransform_node_budget: eps_target must lie in (0, 1), got {eps_target}")
    n_sc = min(max(0.0, float(n_semicore)), float(W))
    weyl_floor = max(1.0, 4.0 * float(W) - n_sc)
    j_target = float(np.clip((float(eps_target) / 5.0) ** 2, 1.0e-7, 0.25))

    if rho_window is not None:
        if cell_volume is None or not (np.isfinite(float(cell_volume)) and float(cell_volume) > 0.0):
            raise ValueError("htransform_node_budget: rho_window requires positive cell_volume")
        r_arr = np.maximum(np.asarray(rho_window, dtype=np.float64).ravel(), 0.0)
        if r_arr.size == 0 or not (float(r_arr.sum()) > 0.0):
            raise ValueError("htransform_node_budget: rho_window must be non-empty and positive")
        omega = float(cell_volume)
        dv = omega / float(r_arr.size)
        r_arr = r_arr * (float(W) / (float(r_arr.sum()) * dv))
        k_w = (3.0 * np.pi ** 2 * r_arr) ** (1.0 / 3.0)
        material = r_arr > COUNT_MATERIAL_DENSITY
        if not material.any():
            material = np.ones_like(material)
        omega_mat = omega * float(material.mean())
        w_mat = float(r_arr[material].sum() * dv)
        kappa = float(
            (3.0 * np.pi ** 2 / omega_mat) ** (1.0 / 3.0)
            * (COUNT_A_ATOM * (float(n_at) ** (1.0 / 3.0))
               + 2.0 * COUNT_A_BAND * (w_mat ** (1.0 / 3.0)))
        )
        low = max(float(k_w.max()) * 1.0e-5, 1.0e-8)
        log_k = np.log(np.maximum(k_w, low))
        hist, edges = np.histogram(log_k, bins=int(n_bins))
        sum_k, _ = np.histogram(log_k, bins=edges, weights=k_w)
        sum_rho, _ = np.histogram(log_k, bins=edges, weights=r_arr)
        filled = hist > 0
        floor = _l2_phase_space_floor(
            hist[filled].astype(np.float64) * dv,
            sum_k[filled] / hist[filled],
            sum_rho[filled] / hist[filled],
            kappa, j_target, int(n_k),
        )
        mat_frac = omega_mat / omega
        n_fft = int(r_arr.size)
    else:
        # Uniform-density scale-invariant fallback (independent of cell volume)
        # with exact Weyl volume 4*W - N_sc.
        omega = (float(cell_volume)
                 if cell_volume is not None and float(cell_volume) > 0.0 else 1.0)
        w_eff = max(0.25, weyl_floor / 4.0)
        rho_u = w_eff / omega
        r_u = np.array([(3.0 * np.pi ** 2 * rho_u) ** (1.0 / 3.0)], dtype=np.float64)
        kappa = float(
            (3.0 * np.pi ** 2 / omega) ** (1.0 / 3.0)
            * (COUNT_A_ATOM * (float(n_at) ** (1.0 / 3.0))
               + 2.0 * COUNT_A_BAND * (float(W) ** (1.0 / 3.0)))
        )
        floor = _l2_phase_space_floor(
            np.array([omega], dtype=np.float64), r_u,
            np.array([max(rho_u, COUNT_MATERIAL_DENSITY)], dtype=np.float64),
            kappa, j_target, int(n_k),
        )
        mat_frac = 1.0
        w_mat = float(W)
        n_fft = None

    floor = max(floor, weyl_floor)
    factor = (COUNT_GAMMA * COUNT_UNREFINED if refined
              else COUNT_BUFFER * COUNT_GAMMA * COUNT_UNREFINED)
    n_nodes = max(int(math.ceil(factor * floor)), int(math.ceil(weyl_floor)), int(n_bands))
    if max_nodes is not None:
        n_nodes = min(n_nodes, max(1, int(max_nodes)))
    if n_fft is not None:
        n_nodes = min(n_nodes, n_fft)
    return HTransformNodeBudget(
        n_nodes=int(n_nodes),
        floor=float(floor),
        weyl_floor=float(weyl_floor),
        spinor_bands=int(W),
        n_semicore=float(n_sc),
        material_fraction=float(mat_frac),
        window_material=float(w_mat),
        kappa=float(kappa),
        j_target=float(j_target),
        refined=bool(refined),
    )


@dataclass(frozen=True)
class LowerManifoldSplit:
    """Verified Kohn-analytic gapped lower-manifold isolation decision."""

    b_split: int
    global_gap_ev: float
    direct_min_gap_ev: float
    isolated: bool


def _as_nk_nb(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        if a.shape[0] != 1:
            raise ValueError(f"{name}: expected single spin channel, got shape {a.shape}")
        a = a[0]
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name}: expected non-empty (nk, nb) array, got shape {a.shape}")
    return a


def verify_lower_manifold_split(
    enk_ry: np.ndarray,
    b_split: int,
    *,
    nelec: int,
    occs: np.ndarray | None = None,
    min_gap_ev: float = LOWER_MANIFOLD_MIN_GAP_EV,
) -> LowerManifoldSplit:
    """Verify that ``b_split`` isolates deep states ``[0, b_split)`` below a
    global band gap ``>= min_gap_ev`` (default 3.0 eV) and is multiplet-clean.

    By Kohn's exponential localization theorem, the isolated upper-manifold
    projector remains C^infinity analytic in k with zero lower-edge ringing.
    """
    from common.band_degeneracy import DEGENERACY_TOL_RY, boundary_min_gaps
    from common.units import RYD_TO_EV

    b = int(b_split)
    n_occ = int(nelec)
    if b == 0:
        return LowerManifoldSplit(0, float("inf"), float("inf"), False)
    e = _as_nk_nb(enk_ry, "enk_ry")
    nb_tot = int(e.shape[1])
    if not (0 < b < n_occ) or b >= nb_tot:
        raise ValueError(
            f"lower-manifold split b_split={b} must satisfy 0 < b_split < "
            f"nelec={n_occ} within nbands={nb_tot}")
    if occs is not None:
        occ_2d = _as_nk_nb(occs, "occs")
        if occ_2d.shape[1] < b:
            raise ValueError(
                f"lower-manifold split b_split={b} exceeds occs band count {occ_2d.shape[1]}")
        min_occ = float(np.min(occ_2d[:, :b]))
        if min_occ < 1.0 - 1.0e-3:
            raise ValueError(
                f"lower-manifold split b_split={b} cuts partially occupied "
                f"metallic states (min occupation {min_occ:.3f} < 1.0 in [0,{b}))")
    direct_ry = float(np.min(e[:, b] - e[:, b - 1]))
    multiplet_ry = float(boundary_min_gaps(e, is_full_spectrum=True)[b])
    global_ry = float(np.min(e[:, b]) - np.max(e[:, b - 1]))
    direct_ev = direct_ry * RYD_TO_EV
    global_ev = global_ry * RYD_TO_EV
    if multiplet_ry <= DEGENERACY_TOL_RY or direct_ry <= DEGENERACY_TOL_RY:
        raise ValueError(
            f"lower-manifold split b_split={b} cuts a degenerate multiplet "
            f"(min direct separation {direct_ev * 1e3:.3f} meV)")
    if global_ev < float(min_gap_ev):
        raise ValueError(
            f"lower-manifold split b_split={b} has global gap {global_ev:.3f} eV "
            f"(direct min gap {direct_ev:.3f} eV) below required "
            f"{float(min_gap_ev):.2f} eV")
    return LowerManifoldSplit(
        b_split=b,
        global_gap_ev=float(global_ev),
        direct_min_gap_ev=float(direct_ev),
        isolated=True,
    )


def find_gapped_lower_manifold_split(
    enk_ry: np.ndarray,
    *,
    requested_b_min: int,
    nelec: int,
    occs: np.ndarray | None = None,
    min_gap_ev: float = LOWER_MANIFOLD_MIN_GAP_EV,
) -> LowerManifoldSplit:
    """Return the highest verified ``b_split <= requested_b_min`` separated by
    a global gap ``>= min_gap_ev``, or ``b_split=0`` if none exists."""
    e = _as_nk_nb(enk_ry, "enk_ry")
    occ_2d = None if occs is None else _as_nk_nb(occs, "occs")
    hi = min(int(requested_b_min), int(nelec) - 1, int(e.shape[1]) - 1)
    for b in range(hi, 0, -1):
        try:
            return verify_lower_manifold_split(
                e, b, nelec=int(nelec), occs=occ_2d, min_gap_ev=float(min_gap_ev))
        except ValueError:
            continue
    return LowerManifoldSplit(0, float("inf"), float("inf"), False)


def _expand_orbit_closed_nodes(
    nodes: np.ndarray,
    pool: np.ndarray,
    sym,
    meta,
    *,
    target_n: int,
    lattice=None,
) -> np.ndarray:
    """Expand ``nodes`` to at least ``target_n`` (capped at ``len(pool)``) by
    appending complete spatial symmetry orbits from ``pool``."""
    n_pool = int(pool.shape[0])
    if target_n >= n_pool:
        return pool
    lat = tuple(int(n) for n in (meta.fft_grid if lattice is None else lattice))
    pool_labels, _ = _orbit_labels(pool, lat, sym, "candidate pool")
    existing = set(_index_rows(nodes))
    first_idx: dict[int, int] = {}
    orbits: dict[int, list[int]] = {}
    for i, orb in enumerate(pool_labels.tolist()):
        if orb not in first_idx:
            first_idx[orb] = i
            orbits[orb] = []
        orbits[orb].append(i)
    added = []
    n_cur = int(nodes.shape[0])
    for orb in sorted(orbits, key=first_idx.__getitem__):
        pts = pool[orbits[orb]]
        rows = _index_rows(pts)
        if any(r in existing for r in rows):
            continue
        if n_cur + len(rows) > n_pool:
            return pool
        added.append(pts)
        n_cur += len(rows)
        if n_cur >= target_n:
            break
    if not added:
        return pool
    return np.concatenate([nodes, *added], axis=0)


def fit_galerkin_basis(
        wfn, sym, meta, centroid_indices, mesh_xy: Mesh,
        band_range: tuple[int, int], *,
        centroid_lattice=None,
        node_indices=None,
        candidate_nodes=None,
        eps_target: float = NODE_METRIC_EPS_TARGET,
        expansion_factor: float = NODE_EXPANSION_FACTOR,
        expand_nodes_fn=None,
        node_lattice=None,
        log_fn=None,
        band_chunk_size: int = 64,
        bispinor: bool = False,
        refit_rcond: float = 1.0e-3,
        extra_rank_pad: int = 0,
        rank_record_fn=None,
        progress_fn=None,
) -> GalerkinBasis:
    """Sample the fitted window at the nodes (module docstring).

    ``centroid_indices`` are rows on ``centroid_lattice`` (default: the FFT box);
    ``node_indices`` are rows on ``node_lattice`` (default: the ISDF centroids
    on their lattice).  Both sets must be orbit-closed (refused otherwise, naming
    the remedy).  When ``eps > eps_target`` (default 0.05) and a larger
    orbit-closed candidate pool (``candidate_nodes`` or ``centroid_indices`` on
    the same lattice) or ``expand_nodes_fn`` is available, Layer 2 performs one
    bounded ``expansion_factor`` (1.4x) orbit-closed node expansion capped at
    the pool size.  When the nodes are not the centroids the window is also
    sampled at the centroids, the back-map targets.  ``refit_rcond`` is recorded
    for :func:`iter_galerkin_rchunks`.
    """
    if log_fn is None:
        log_fn = lambda *a, **kw: None
    t0 = time.perf_counter()
    b_start, b_end = (int(v) for v in band_range)
    nb = b_end - b_start
    nspinor = int(meta.nspinor)
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    cent_lat = (fft_grid if centroid_lattice is None
                else tuple(int(v) for v in centroid_lattice))
    node_lat = ((cent_lat if node_indices is None else fft_grid)
                if node_lattice is None
                else tuple(int(v) for v in node_lattice))
    centroids = np.asarray(centroid_indices, dtype=np.int64).reshape(-1, 3)
    nodes = (centroids if node_indices is None else
             np.asarray(node_indices, dtype=np.int64).reshape(-1, 3))
    same = (node_lat == cent_lat and nodes.shape == centroids.shape
            and np.array_equal(nodes, centroids))
    n_mu = int(nodes.shape[0])
    if nb <= 0:
        raise ValueError(
            f"fit_galerkin_basis: empty band range [{b_start},{b_end})")
    if not (0.0 < float(refit_rcond) < 1.0):
        raise ValueError(
            f"fit_galerkin_basis: htransform_qr_eps={refit_rcond!r} must lie "
            "in (0,1)")
    if getattr(meta, "mu_basis", None) is not None:
        raise ValueError(
            "fit_galerkin_basis: meta carries a packed centroid basis "
            "(meta.mu_basis); the nodal htransform samples the canonical "
            "centroid table and needs meta.mu_basis = None")

    labels, n_ops = _orbit_labels(nodes, node_lat, sym, "nodes")
    if not same:
        _orbit_labels(centroids, cent_lat, sym, "ISDF centroids (targets)")
    n_orbits = int(labels.max()) + 1
    pool = (np.asarray(candidate_nodes, dtype=np.int64).reshape(-1, 3)
            if candidate_nodes is not None else
            (centroids if (node_lat == cent_lat and not same
                           and centroids.shape[0] > nodes.shape[0]) else None))
    can_expand = (
        eps_target is not None
        and float(eps_target) > 0.0
        and float(expansion_factor) > 1.0
        and ((pool is not None and pool.shape[0] > nodes.shape[0])
             or expand_nodes_fn is not None)
    )
    from common import timing
    from common.progress import LoopProgress

    w_nnls = max(1, nb // 5)
    w_loewdin = max(1, nb // 5)
    _bar = LoopProgress(
        nb + w_nnls + w_loewdin,
        progress_fn,
        title="Galerkin basis fit",
        item_name="step",
        max_updates=10,
        enabled=(progress_fn is not None and jax.process_index() == 0),
    ).start()
    _sampled = [0]

    def _on_chunk(lo, wc, _chunk):
        lo_i = max(int(lo), b_start)
        hi_i = min(int(lo) + int(wc), b_end)
        cnt = max(0, hi_i - lo_i)
        if cnt > 0 and _sampled[0] < nb:
            step_n = min(cnt, nb - _sampled[0])
            _sampled[0] += step_n
            _bar.step(count=step_n, note=f"read & sample bands {lo_i + 1}-{hi_i} / {b_end}")

    with timing.section("ht.wfn_read"):
        phi = _sample(wfn, meta, nodes, node_lat, bispinor, mesh_xy,
                      (b_start, b_end), band_chunk_size,
                      on_chunk=_on_chunk)     # (nk, nb, ns, n_mu)
    if _sampled[0] < nb:
        _bar.step(count=nb - _sampled[0], note=f"read & sample bands {b_start + 1}-{b_end}")
    t_sample = time.perf_counter() - t0
    nnls_stepped = False
    with timing.section("ht.galerkin_fit"):
        try:
            w, gram = _quadrature_metric(phi, labels, mesh_xy=mesh_xy)
            _bar.step(count=w_nnls, note="orbit NNLS weights")
            nnls_stepped = True
            inv_half, eps = _loewdin(gram, mesh_xy=mesh_xy, n_bands=nb)
            del gram
        except ValueError:
            if not can_expand:
                _bar.finish()
                raise
            w, inv_half, eps = None, None, float("inf")

        expanded_from = 0
        if can_expand and eps > float(eps_target):
            n0 = int(nodes.shape[0])
            target_n = int(math.ceil(float(expansion_factor) * n0))
            expanded = None
            if pool is not None and pool.shape[0] > n0:
                expanded = _expand_orbit_closed_nodes(
                    nodes, pool, sym, meta,
                    target_n=min(target_n, int(pool.shape[0])),
                    lattice=node_lat)
            elif expand_nodes_fn is not None:
                cand = np.asarray(expand_nodes_fn(target_n), dtype=np.int64).reshape(-1, 3)
                if cand.shape[0] > n0:
                    expanded = cand
            if expanded is not None and expanded.shape[0] > n0:
                exp_labels, _ = _orbit_labels(
                    expanded, node_lat, sym, "expanded nodes")
                exp_phi = _sample(
                    wfn, meta, expanded, node_lat, bispinor, mesh_xy,
                    (b_start, b_end), band_chunk_size)
                try:
                    exp_w, exp_gram = _quadrature_metric(
                        exp_phi, exp_labels, mesh_xy=mesh_xy)
                    exp_inv_half, exp_eps = _loewdin(
                        exp_gram, mesh_xy=mesh_xy, n_bands=nb)
                    del exp_gram
                except ValueError:
                    del exp_phi
                    if inv_half is None:
                        _bar.finish()
                        raise
                    exp_inv_half, exp_eps = None, float("inf")
                if exp_inv_half is not None and exp_eps < eps:
                    log_fn(
                        f"  [nodes/layer2] metric eps {eps:.3e} > target "
                        f"{float(eps_target):.3e}; expanded {n0} -> "
                        f"{expanded.shape[0]} orbit-closed nodes, eps -> {exp_eps:.3e}")
                    del phi
                    if inv_half is not None:
                        del inv_half
                    nodes, labels, phi, w, inv_half, eps = (
                        expanded, exp_labels, exp_phi, exp_w, exp_inv_half, exp_eps)
                    same = (node_lat == cent_lat and nodes.shape == centroids.shape
                            and np.array_equal(nodes, centroids))
                    n_mu = int(nodes.shape[0])
                    n_orbits = int(labels.max()) + 1
                    expanded_from = n0
                else:
                    del exp_phi, exp_inv_half
        if inv_half is None:
            _bar.finish()
            raise ValueError(
                "fit_galerkin_basis: the quadrature-metric Gram Phi^H W Phi is "
                "not positive definite even after Layer-2 node expansion")

        # Zero-weight rows are exactly null. Select them on the distributed
        # rank; even pre-drop centroid targets stay on the mesh throughout.
        requested, keep = nodes, w > 0.0
        kept_indices = np.flatnonzero(keep)
        n_zero = int(np.count_nonzero(~keep))
        nodes, w, labels = nodes[keep], w[keep], labels[keep]
        n_mu = int(nodes.shape[0])
        n_orbits = int(np.unique(labels).size)
        if n_zero:
            same = False
        raw = _nodal_face(phi, kept_indices, mesh_xy, extra_rank_pad)
        rank_phys = nspinor * n_mu
        carrier = int(raw.shape[2])
        weights = np.pad(np.tile(np.sqrt(w), nspinor), (0, carrier - rank_phys))
        weighted = _mul_last_axis(mesh_xy, P(None, 'x', 'y'))(raw, jnp.asarray(weights))
        coeff = _run_priced('nodal orthonormal coefficients',
                            _panel_matmul_kernel(mesh_xy, transa='T'),
                            (inv_half, weighted), mesh_xy)
        ctilde = _compact_rows(coeff, nb, mesh_xy)
        nodal = _compact_rows(raw, nb, mesh_xy)
        del coeff, raw, weighted
    if not nnls_stepped:
        _bar.step(count=w_nnls, note="orbit NNLS weights")
    _bar.step(count=w_loewdin, note="Loewdin orthonormalization")
    from_centroids = (node_lat == cent_lat
                      and requested.shape == centroids.shape
                      and np.array_equal(requested, centroids))
    target = None
    if not same:
        if from_centroids:
            target_phi = phi
        else:
            with timing.section("ht.wfn_read"):
                target_phi = _sample(
                    wfn, meta, centroids, cent_lat, bispinor, mesh_xy,
                    (b_start, b_end), band_chunk_size)
        with timing.section("ht.galerkin_fit"):
            target_face = _nodal_face(target_phi, np.arange(len(centroids)), mesh_xy)
            target = _compact_rows(target_face, nb, mesh_xy)
            del target_phi, target_face
    del phi
    _bar.finish()
    loewdin = inv_half
    seconds = time.perf_counter() - t0
    log_fn(
        f"  [nodes] {n_mu} nodes"
        + (" (the ISDF centroids)" if same else
           (f" (the ISDF centroids less {n_zero} zero-weight" if from_centroids
            else " (k-means") + f"; back-map targets: the "
           f"{centroids.shape[0]} ISDF centroids)")
        + f", {n_orbits} orbit(s) under {n_ops} ops; {int(meta.nk_tot)} k x "
        f"{nb} bands x {nspinor} spinor; metric eps=max_k||Phi^H W Phi - "
        f"1||_2={eps:.3e}, {n_zero} zero-weight node(s) dropped of "
        f"{requested.shape[0]}; rank {rank_phys} (+"
        f"{carrier - rank_phys} pad); fit {seconds:.2f} s (sampling "
        f"{t_sample:.2f} s)")
    if eps > NODE_METRIC_EPS_WARN:
        w_spinor = spinor_band_count(nb, nspinor)
        log.warning(
            "the nodal Loewdin frame mixes window-edge states",
            extra=message(
                "galerkin_nodal_metric_large",
                found=("nodal metric eps", f"{eps:.3e}"),
                needs=f"eps <= {NODE_METRIC_EPS_WARN:g}",
                lines=("the off-grid interpolation error grows",
                       f"use at least {NODES_PER_FITTED_BAND} x {w_spinor} fitted spinor bands = "
                       f"{NODES_PER_FITTED_BAND * w_spinor} orbit-closed nodes; this set "
                       f"has {requested.shape[0]}",),
                fix="more orbit-closed ISDF centroids: python -m centroid.kmeans_cli "
                    "with a larger n_centroids"))
    basis = GalerkinBasis(
        ctilde=ctilde,
        basis_at_nodes=_node_interp(
            nodes, node_lat, nodal, meta=meta, wfn=wfn, nspinor=nspinor,
            target=target, centroid_indices=None if same else centroids,
            centroid_lattice=cent_lat),
        rank_physical=rank_phys,
        band_range=(b_start, b_end),
        node_indices=_index_rows(nodes),
        requested_nodes=_index_rows(requested) if n_zero else (),
        loewdin=loewdin,
        node_weights=tuple(float(v) for v in w),
        metric_eps=eps,
        refit_rcond=float(refit_rcond),
        n_orbits=n_orbits,
        fit_seconds=float(seconds),
        expanded_from=int(expanded_from),
    )
    if rank_record_fn is not None:
        rank_record_fn(galerkin_rank_record(basis, meta=meta))
    return basis


def _coefficient_matrix(ctilde, *, n_nodes, nspinor, mesh, band_range=None,
                         band_carrier=None):
    """``conj(C)`` as a node/contracted-state face, with no complete C copy.

    The contracted axis is owner-major (band owner, k, local band, spin),
    the same ordering used by :func:`_psi_matrix`. Only local reshapes and
    the shared two-exchange rank permutation change its representation.
    """
    from common.staged_reshard import permute_sharded_axis
    p = int(mesh.shape['x'])
    lo, hi = (0, int(ctilde.shape[1])) if band_range is None else band_range
    width = hi - lo
    bands = -(-width // p) * p if band_carrier is None else int(band_carrier)
    nodes = -(-n_nodes // p) * p
    fspec = P(None, 'x', 'y')
    part = _slice_pad_bands_kernel(mesh, int(lo), int(hi), bands - width)(ctilde)
    flat = _uncompact_kernel(mesh)(part)
    # Desired local order is (spin, this owner's nodes), including null pads.
    point = np.arange(nodes).reshape(p, -1)
    source = np.stack([s * n_nodes + point for s in range(nspinor)], axis=1)
    valid = np.broadcast_to((point < n_nodes)[:, None], source.shape).ravel()
    source = np.where(valid, source.ravel(), 0).astype(np.int32)
    flat = permute_sharded_axis(flat, 2, source, mesh, fspec)
    flat = _mul_last_axis(mesh, fspec)(flat, jnp.asarray(valid))
    return _contract_axis_kernel(mesh, int(nspinor), nodes)(flat)


def _psi_matrix(psi, mesh, bands):
    """Product-r samples to a contracted-state/r face, preserving volume."""
    p = int(mesh.shape['x'])
    spec = P(None, None, None, ('y', 'x'))
    if int(psi.shape[1]) < bands:
        psi = jnp.pad(psi, ((0, 0), (0, bands - int(psi.shape[1])),
                            (0, 0), (0, 0)))
    def body(a):
        if p > 1:
            a = jax.lax.all_to_all(a, 'x', split_axis=1, concat_axis=3,
                                   tiled=True)
        return a.reshape(1, -1, a.shape[-1])
    return shard_map(body, mesh=mesh, in_specs=spec,
        out_specs=P(None, 'x', 'y'), check_vma=False)(psi)


def _node_gram_factor(basis: GalerkinBasis, *, nspinor: int, mesh_xy: Mesh,
                      coefficient_blocks=None):
    """Face factor ``B B^H = G^+`` of the coefficient node Gram.

    Coefficient blocks, normal products, eigensystems and the inverse factor
    stay tiled over the mesh. Only the linear diagonal and eigenvalues are
    replicated. The relative eigenvalue cutoff remains ``refit_rcond**2``.
    """
    from common.gpu_utils import shared_device_room
    from distrib_la import plan as linalg_plan
    n_nodes = int(basis.basis_at_nodes.n_nodes)
    n = -(-n_nodes // int(mesh_xy.shape['x'])) * int(mesh_xy.shape['x'])
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    blocks = ([_coefficient_matrix(basis.ctilde, n_nodes=n_nodes,
                nspinor=nspinor, mesh=mesh_xy)] if coefficient_blocks is None
              else coefficient_blocks)
    gram = jnp.zeros((1, n, n), blocks[0].dtype, device=face)
    add_gram = _add_gram_kernel(mesh_xy)
    for block in blocks:
        gram = _run_priced('Galerkin refit node Gram', add_gram,
                           (block, gram), mesh_xy)
    unit, scale = _normalize_gram_kernel(mesh_xy, n_nodes)(gram)
    lam, vec = linalg_plan('eigh', mesh_xy, backend='distributed', n=n,
                           batched_route='auto', budget_bytes=shared_device_room(
                               'Galerkin node Gram eigh')).batched(unit)
    cut = jnp.asarray(float(basis.refit_rcond) ** 2, dtype=jnp.float64)
    return _gram_factor_kernel(mesh_xy, n_nodes)(lam, vec, scale, cut)


@lru_cache(maxsize=None)
def _zeta_kernel(mesh: Mesh, nspinor: int):
    """One coefficient-block/r product with all operands on mesh faces."""
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    psi_spec = NamedSharding(mesh, P(None, None, None, ('y', 'x')))

    @cuda_lhs_jit(mesh, donate_argnums=(2,),
                  in_shardings=(psi_spec, face, face), out_shardings=face)
    def accumulate(psi, phi, acc):
        bands = int(phi.shape[2]) // (int(psi.shape[0]) * nspinor)
        sampled = _psi_matrix(psi, mesh, bands)
        return acc + panel_matmul(phi, sampled, mesh=mesh,
                                  panel_bytes=TILE_BYTES)
    return accumulate


def iter_galerkin_rchunks(
        source, basis: GalerkinBasis, meta, mesh_xy: Mesh, *,
        r_chunk_ranges, retained_band_range: tuple[int, int],
        receipt: dict | None = None):
    """Yield bounded basis rows and requested WFN rows together.

    The least-squares rows of the coefficient space on the grid,

    ``zeta_nu(r) = sum_nu' G^+[nu, nu'] sum_{k,n,s} conj(C_{k,n,(s,nu')}) psi_{nk,s}(r)``,

    with ``G`` the node Gram of ``C``: the frame vector ``C_k e_n`` (the fH_k
    eigenvector of band n) maps to the WFN state ``psi_nk``, as the back-map
    does at the nodes.  This is accumulated from the caller-owned canonical :class:`PsiGStore` during
    the same WFN/FFT pass that retains ``retained_band_range`` for the
    consumer.  Yields ``(r0, r1, B_chunk, psi_parts)`` with ``B_chunk``
    ``(rank, nspinor, r_carrier)`` the spin-block rows
    ``B[(s, nu), s', r] = delta_{s s'} zeta_nu(r)``, so
    ``psi(r) = sum_rho c_rho B[rho, :, r]`` for nodal values ``c``, and
    ``psi_parts`` the ordered ``((band_lo, band_hi), psi_chunk)`` pairs of the
    retained range.  A ``receipt`` dict receives, once the generator is
    exhausted, the full-r relative residuals ``||psi - C B|| / ||psi||`` of
    the fit over the basis window (``"fh"``, from the normal equations) and
    over the retained window (``"zeta"``, direct).
    """
    b_start, b_end = (int(v) for v in basis.band_range)
    keep_start, keep_end = (int(v) for v in retained_band_range)
    if not b_start <= keep_start < keep_end <= b_end:
        raise ValueError(
            "iter_galerkin_rchunks: retained band range "
            f"[{keep_start},{keep_end}) escapes basis range "
            f"[{b_start},{b_end})")
    if (not source.band_chunk_ranges
            or int(source.band_chunk_ranges[0][0]) != b_start
            or int(source.band_chunk_ranges[-1][1]) != b_end):
        raise ValueError(
            "iter_galerkin_rchunks: PsiGStore must span the fitted basis "
            f"range [{b_start},{b_end}); got {source.band_chunk_ranges}")
    rank = int(basis.rank_carrier)
    nspinor = int(meta.nspinor)
    n_nodes = int(basis.basis_at_nodes.n_nodes)
    bc = int(source.band_chunk_carrier)
    row_layout = NamedSharding(mesh_xy, P(None, None, ('y', 'x')))
    psi_layout = NamedSharding(mesh_xy, P(None, None, None, ('y', 'x')))
    r_divisor = spec_divisor(mesh_xy, row_layout.spec, axis=2)

    phis = [_coefficient_matrix(
        basis.ctilde, n_nodes=n_nodes, nspinor=nspinor, mesh=mesh_xy,
        band_range=(int(lo) - b_start, int(hi) - b_start), band_carrier=bc)
        for lo, hi in source.band_chunk_ranges]
    factor = _node_gram_factor(basis, nspinor=nspinor, mesh_xy=mesh_xy,
                               coefficient_blocks=phis)
    n_face = int(factor.shape[1])
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    p = int(mesh_xy.shape['x'])
    # The residual uses the default band carrier, whereas the source may
    # carry a wider padded tail. Reuse only the same logical block and
    # carrier; clipped pieces still need their own coefficient map.
    residual_rows = {
        (int(lo), int(hi)): phi
        for (lo, hi), phi in zip(source.band_chunk_ranges, phis)
        if -(-(int(hi) - int(lo)) // p) * p == bc
    }
    _rows = _rows_kernel(mesh_xy, n_nodes, rank, nspinor)
    _part_residual = _part_residual_kernel(mesh_xy, nspinor)
    _zeta = _zeta_kernel(mesh_xy, nspinor)

    scalar = lambda x: float(np.asarray(x.addressable_data(0)))
    # |psi|^2 and fitted part over the basis window; residual and |psi|^2
    # over the retained window.
    totals = np.zeros(4)

    for r0, r1 in r_chunk_ranges:
        r0, r1 = int(r0), int(r1)
        if not 0 <= r0 < r1 <= int(meta.n_rtot):
            raise ValueError(
                f"iter_galerkin_rchunks: r slab [{r0},{r1}) escapes "
                f"[0,{int(meta.n_rtot)})")
        from runtime.padding import padded_axis
        r_carrier = padded_axis(
            r1 - r0, r_divisor,
            name="Galerkin iteration real-space carrier").carrier
        acc = jnp.zeros((1, n_face, r_carrier), jnp.complex128, device=face)
        retained = []
        for bc_idx, (bc_range, psi_bc) in enumerate(
                source.iter_rchunk_bandwise(
                    r0, r1, product_r_spec=psi_layout.spec)):
            acc = _run_priced('Galerkin refit sampled overlap', _zeta,
                              (psi_bc, phis[bc_idx], acc), mesh_xy)
            if receipt is not None:
                n_valid = int(bc_range[1]) - int(bc_range[0])
                totals[0] += scalar(jnp.sum(jnp.abs(psi_bc[:, :n_valid]) ** 2))
            lo = max(int(bc_range[0]), keep_start)
            hi = min(int(bc_range[1]), keep_end)
            if lo < hi:
                offset = lo - int(bc_range[0])
                retained.append(
                    ((lo, hi), psi_bc[:, offset:offset + (hi - lo)]))
            else:
                del psi_bc
        basis_chunk, fitted, zeta = _run_priced(
            'Galerkin refit basis rows', _rows, (factor, acc), mesh_xy)
        del acc
        if receipt is not None:
            totals[1] += scalar(fitted)
            for (lo, hi), psi in retained:
                rows = residual_rows.get((lo, hi))
                if rows is None:
                    rows = _coefficient_matrix(
                        basis.ctilde, n_nodes=n_nodes, nspinor=nspinor,
                        mesh=mesh_xy, band_range=(lo - b_start, hi - b_start))
                res2, nrm2 = _run_priced('Galerkin refit residual',
                    _part_residual, (rows, psi, zeta), mesh_xy)
                totals[2] += scalar(res2)
                totals[3] += scalar(nrm2)
        del zeta
        if sum(hi - lo for (lo, hi), _ in retained) != keep_end - keep_start:
            raise RuntimeError(
                "iter_galerkin_rchunks: retained WFN pieces do not cover "
                f"[{keep_start},{keep_end})")
        yield r0, r1, basis_chunk, tuple(retained)
    if receipt is not None:
        receipt["fh"] = float(np.sqrt(max(totals[0] - totals[1], 0.0)
                                      / max(totals[0], 1e-300)))
        receipt["zeta"] = float(np.sqrt(totals[2] / max(totals[3], 1e-300)))

