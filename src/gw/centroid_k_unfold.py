"""Raw-parent k contractions on an orbit-packed centroid basis.

This module is the GW adapter between three existing owners:

* :class:`symmetry_maps.SymMaps` owns the typed full-k parent/action tables;
* :mod:`symmetry_maps` owns centroid pullbacks and operator transport;
* :mod:`common.grouped_layout` owns reversible whole-orbit packing.

It contains no independent symmetry algebra.  A plan is immutable host
metadata plus one device helper: contract on raw WFN parent k rows in the
run's orbit-packed centroid order (``common.centroid_basis``), then unfold
the resulting two-endpoint operator to full k, still in that order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ffi import _services

_services.ensure_on_path()

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.grouped_layout import (
    SquareGroupedShardLayout,
    build_square_grouped_shard_layout,
)
from symmetry_maps import (
    centroid_source_map_and_wrap,
    permutation_orbit_labels,
    unfold_spin_centroid_operator,
    unfold_wavefunction_local,
)


def _readonly(value, dtype) -> np.ndarray:
    out = np.array(value, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


#: ``id(plan) -> (plan, dirac_halves())``; the plan is held so its id stays unique.
_DIRAC_HALVES: dict = {}
_CCT_COLUMN_TILES: dict = {}  # immutable plan/tile metadata; no numerical operands


class OperationClasses(NamedTuple):
    """Full-k rows grouped by operation (:meth:`CentroidKUnfoldPlan.operation_classes`).

    ``ops[c]`` the typed row, ``antiunitary[c]`` its kind, ``counts[c, p]``
    the number of full-k rows of class ``c`` whose parent is ``p``,
    ``class_of_row[r]`` the class of full-k row ``r``, ``local_perm[c, mu]``
    the owner-local source centroid, ``parent_rows[p]`` the parent's own
    identity row.
    """
    ops: np.ndarray
    antiunitary: np.ndarray
    counts: np.ndarray
    class_of_row: np.ndarray
    local_perm: np.ndarray
    parent_rows: np.ndarray


def parent_rows(irr_idx, n_parent: int, array, *, axis: int = 0):
    """Select raw-parent rows from a full-k scalar table.

    This helper is only for quantities such as energies and occupations
    that are invariant within a star.  Wavefunctions must be loaded from
    the raw WFN parent rows; selecting file-wedge rows from an unfolded
    wavefunction is not equivalent when that row carries a nonidentity or
    antiunitary action.  ``irr_idx`` maps each full-k row to its raw parent
    (``SymMaps.irr_idx_k``); every k plan (the centroid plan here, the
    plane-wave sphere plan) selects through this one function.

    NumPy scalar tables stay on the host through this selection, so a
    caller can place only the parent rows. JAX tables remain on device.
    """
    irr_idx = np.asarray(irr_idx)
    host = isinstance(array, np.ndarray)
    src = array if host else jnp.asarray(array)
    axis = int(axis) % src.ndim
    if int(src.shape[axis]) != int(irr_idx.shape[0]):
        raise ValueError(
            "parent_rows: full-k axis has extent "
            f"{src.shape[axis]}, expected {int(irr_idx.shape[0])}.")
    take = np.take if host else jnp.take
    return take(src, _parent_source(irr_idx, int(n_parent), host=host), axis=axis)


_PARENT_SOURCE = {}


def _parent_source(irr_idx, n_parent: int, *, host=False):
    """The raw-parent -> full-row indices, placed lazily once per k plan.

    A pure function of ``(irr_idx, n_parent)``; it was rebuilt and transferred
    on every call (per Σ window and response group). One cache entry keeps
    the host indices and, only after a JAX consumer needs it, their device
    placement. Both spellings therefore use exactly the same parent choice.
    """
    key = (irr_idx.dtype.str, irr_idx.shape, np.ascontiguousarray(irr_idx).tobytes(), n_parent)
    hit = _PARENT_SOURCE.get(key)
    if hit is not None:
        source, placed = hit
        if host or placed is not None:
            return source if host else placed
    else:
        source = None
    # irr_idx maps full rows to raw WFN parent rows.  Several raw rows may
    # be symmetry-redundant, but every parent used by a child carries the
    # same scalar value.  Scatter picks one child per raw parent without
    # imposing a star-wedge gauge on wavefunctions.
    if source is None:
        source = np.full((int(n_parent),), -1, dtype=np.int32)
        for full, parent in enumerate(irr_idx):
            source[int(parent)] = int(full)
        unused = source < 0
        if np.any(unused):
            # Unused raw WFN rows have no full-zone consumer.  Their values
            # are immaterial but keeping the parent carrier rectangular makes
            # the direct irr_idx gather simple and stable.  Fill from row zero.
            source[unused] = 0
    if host:
        _PARENT_SOURCE[key] = source, None
        return source
    placed = jnp.asarray(source)
    if not isinstance(placed, jax.core.Tracer):
        _PARENT_SOURCE[key] = source, placed
    return placed


@dataclass(frozen=True, eq=False)
class CentroidKUnfoldPlan:
    """Authenticated raw-parent/full-k transport for one centroid basis.

    ``eq=False`` deliberately gives identity hashing.  A plan is orchestration
    metadata closed over by compiled kernels, not numerical pytree data; two
    independently authenticated plans must not share a specialization merely
    because their small host tables happen to compare equal.
    """

    mesh_xy: Mesh
    layout: SquareGroupedShardLayout
    irr_idx: np.ndarray
    sym_idx: np.ndarray
    sym_perm: np.ndarray
    L_table: np.ndarray
    k_parent_frac: np.ndarray
    spin_action_full: np.ndarray
    n_sym_spatial: int
    nspinor: int
    #: The spatial Seitz rows and the centroid lattice the centroid tables
    #: were built from (the FFT grid for box cells), kept so route G's typed
    #: ψ(G) children (``isdf.zeta_mubatch``) transport under the SAME action.
    #: ``None`` only on hand-assembled test plans.
    spatial_ops: np.ndarray | None = None
    translations: np.ndarray | None = None
    lattice: np.ndarray | None = None
    #: The full-k row that IS raw parent ``i`` (``SymMaps.kirr_fullids``): a
    #: full-k operator selected on these rows is the raw-gauge operator a
    #: band projection with the raw parent wavefunctions expects.  ``sym``
    #: is the typed table source for the band-index broadcast back to full
    #: k (``symmetry_maps.unfold_file_wedge_band_operator``).  ``None`` only on
    #: hand-assembled test plans.
    parent_full_rows: np.ndarray | None = None
    sym: object = None

    @property
    def n_parent(self) -> int:
        return int(self.k_parent_frac.shape[0])

    @property
    def centroid_local_perm(self) -> np.ndarray:
        """Owner-local gather offsets of the packed centroid source map.

        ``sym_perm`` never crosses an X shard (the grouped layout refused
        any orbit that would), so ``sym_perm % shard`` is the offset the
        manual-mode local unfold gathers with.  Same reduction
        :func:`unfold_spin_centroid_operator` performs for ``axis_local``.
        """
        return np.where(self.sym_perm < 0, -1,
                        self.sym_perm % int(self.layout.axis_shard_size)).astype(np.int32)

    def wavefunction_unfold_tables(self) -> dict:
        """Host tables for ``symmetry_maps.unfold_wavefunction_local`` on a
        packed face: the parents' rows and operations of every full-k row,
        the parents' k, the owner-local centroid offsets and wraps over the
        COMPLETE packed endpoint, and the spinor representation.  A consumer
        streams children of a packed parent face from these without a full-k
        face ever being resident (the fractional-occupation pair scans)."""
        return dict(
            irr_idx=self.irr_idx, sym_idx=self.sym_idx,
            k_irr_frac=self.k_parent_frac,
            local_perm=self.centroid_local_perm, L_table=self.L_table,
            spin_action_full=self.spin_action_full,
            n_sym_spatial=int(self.n_sym_spatial))

    def cct_column_tiles(self, width):
        """Whole-orbit column tiles within each Y owner for the parent Gram.

        Return packed centroid indices ``(tile,Y,width)``, and the existing
        batch-local permutation/wrap tables. Every active centroid occurs
        once; ``-1`` slots are zeros. The band-distributed right face remains
        on its original Y owner, so selecting a tile needs no communication.
        """
        key = (self, int(width))
        if key not in _CCT_COLUMN_TILES:
            _CCT_COLUMN_TILES[key] = {'mu': _cct_column_bins(self, int(width))}
        tables = _CCT_COLUMN_TILES[key]
        if 'operands' not in tables:
            mu = tables['mu']
            nt, py, width = mu.shape
            perm, wraps, _ = mu_batch_tables(self, mu.reshape(-1, width))
            tables['operands'] = (mu,
                _readonly(perm.reshape(nt, py, perm.shape[1], width), np.int32),
                _readonly(wraps.reshape(nt, py, wraps.shape[1], width, 3), np.int32))
        return tables['operands']

    def cct_column_shape(self, width):
        """Score the same closed bins before materializing symmetry/wrap tables."""
        key = (self, int(width))
        if key not in _CCT_COLUMN_TILES:
            _CCT_COLUMN_TILES[key] = {'mu': _cct_column_bins(self, int(width))}
        nt, _, width = _CCT_COLUMN_TILES[key]['mu'].shape
        return nt, width

    def unfold_face(self, face, *, vertex=0, spin_axis, mu_axis,
                    mesh_axis=None, tables=None):
        """Unfold a raw-parent face by the typed action, then apply its Lorentz vertex."""
        from common.gamma_matrices import gamma_apply, gamma_perm_phase

        t = self.wavefunction_unfold_tables() if tables is None else tables
        child = unfold_wavefunction_local(
            face, irr_idx=t["irr_idx"], sym_idx=t["sym_idx"],
            k_irr_frac=t["k_irr_frac"], local_perm=t["local_perm"],
            L_table=t["L_table"], spin_action_full=t["spin_action_full"],
            n_sym_spatial=t["n_sym_spatial"], spin_axis=spin_axis,
            mu_axis=mu_axis, mesh_axis=mesh_axis)
        if vertex:
            child = gamma_apply(child, *gamma_perm_phase(vertex), axis=spin_axis)
        return child

    def operation_classes(self) -> "OperationClasses":
        """The full-k rows grouped by typed operation, for a k-summed consumer.

        A quantity summed over full k whose child value is its parent's value
        under the row's action (a centroid density, a head wing) is summed
        per parent, weighted into its operation classes by ``counts``, and
        transported once per class (:meth:`transport_classes`).  Refuses when
        a parent with children is not its own identity row: its full-k tables
        then do not hold the raw parent's value.
        """
        irr = np.asarray(self.irr_idx, dtype=np.int64)
        sym = np.asarray(self.sym_idx, dtype=np.int64)
        ops, class_of_row = np.unique(sym, return_inverse=True)
        counts = np.zeros((ops.size, self.n_parent), dtype=np.float64)
        np.add.at(counts, (class_of_row, irr), 1.0)
        perm = np.asarray(self.centroid_local_perm)[ops]
        if np.any(perm < 0):
            raise ValueError(
                "CentroidKUnfoldPlan.operation_classes: an operation row the "
                "plan selects has no centroid action.")
        rows = self.parent_full_rows
        used = np.flatnonzero(counts.sum(axis=0) > 0)
        if rows is None:
            raise ValueError(
                "CentroidKUnfoldPlan.operation_classes: the plan names no "
                "parent full-k rows (hand-assembled plan).")
        rows = np.asarray(rows, dtype=np.int64)
        own = sym[rows[used]]
        eye_mu = np.arange(perm.shape[1]) % int(self.layout.axis_shard_size)
        bad = ((irr[rows[used]] != used) | (own >= int(self.n_sym_spatial))
               | ~np.all(np.asarray(self.centroid_local_perm)[own] == eye_mu, axis=1))
        if self.spatial_ops is not None:
            spatial = own % int(self.n_sym_spatial)
            shift = np.asarray(self.translations)[spatial]
            bad |= ~np.all(np.asarray(self.spatial_ops)[spatial] == np.eye(3), axis=(1, 2))
            bad |= ~np.all(np.isclose(shift, np.rint(shift)), axis=1)
        if np.any(bad):
            p = int(used[np.flatnonzero(bad)[0]])
            raise ValueError(
                "GATE parent_identity_row: got parent "
                f"{p} whose full-k row {int(rows[p])} carries parent "
                f"{int(irr[rows[p]])} under operation {int(sym[rows[p]])}; "
                "want every parent with children to be its own identity row; "
                "why: the per-parent sum reads the parent's value from that row.")
        return OperationClasses(
            ops=ops.astype(np.int32),
            antiunitary=ops >= int(self.n_sym_spatial),
            counts=counts, class_of_row=class_of_row.astype(np.int32),
            local_perm=perm.astype(np.int32), parent_rows=rows.astype(np.int32))

    def dirac_halves(self):
        """The four-spinor action split into its Pauli halves: ``(plan, parity)``.

        ``symmetry_maps.spinor_rotation_for_sym_row`` builds the bispinor
        action as ``diag(U, p U)`` with ``p = det R`` per row, so an operator
        block between spin halves ``h`` and ``h'`` transports with ``U`` on
        both endpoints and the sign ``p^(h+h')``.  Returns this plan with
        ``nspinor = 2`` and the ``U`` rows, and ``p`` per full-k row (float);
        one object per plan, so compiled consumers keep their cache.
        Refuses a spin table that is not of that form.
        """
        hit = _DIRAC_HALVES.get(id(self))
        if hit is not None and hit[0] is self:
            return hit[1]
        if int(self.nspinor) != 4:
            raise ValueError("dirac_halves: the plan is not four-spinor")
        four = np.asarray(self.spin_action_full)
        upper, lower = four[:, :2, :2], four[:, 2:, 2:]
        norm = np.sum(np.abs(upper) ** 2, axis=(1, 2))
        parity = np.real(np.sum(lower * np.conj(upper), axis=(1, 2))) / norm
        if (np.any(np.abs(four[:, :2, 2:]) > 1e-12) or np.any(np.abs(four[:, 2:, :2]) > 1e-12)
                or not np.allclose(lower, parity[:, None, None] * upper, atol=1e-12)
                or not np.allclose(np.abs(parity), 1.0, atol=1e-12)):
            raise ValueError(
                "GATE dirac_halves: got a four-spinor action that is not diag(U, pU) "
                "with p = +-1; want the typed bispinor action; why: the spin-half "
                "blocks of an operator transport independently only under it")
        import dataclasses
        half = dataclasses.replace(
            self, spin_action_full=_readonly(upper, np.complex128), nspinor=2)
        out = (half, _readonly(np.rint(parity), np.float64))
        _DIRAC_HALVES[id(self)] = (self, out)
        return out

    @staticmethod
    def transport_classes(values, local_perm, *, class_axis, mu_axis,
                          mesh_axis, mix=None, mix_axis=None):
        """``sum_c mix_c . values_c[perm_c(mu)]`` on one μ-local shard.

        Inside ``shard_map``: ``local_perm`` is the complete
        ``OperationClasses.local_perm`` (sliced here by ``mesh_axis``),
        ``values`` carries the class axis and the local μ axis, and ``mix``
        ``(C, a, b)`` acts on ``mix_axis`` (``None`` for a scalar density).
        The class axis is summed away.  The child μ reads its source centroid
        exactly as :func:`symmetry_maps.unfold_wavefunction_local` does.
        """
        ndim = int(values.ndim)
        class_axis, mu_axis = int(class_axis) % ndim, int(mu_axis) % ndim
        mu_loc = int(values.shape[mu_axis])
        perm = jnp.asarray(local_perm, dtype=jnp.int32)
        if mesh_axis is not None:
            perm = jax.lax.dynamic_slice_in_dim(
                perm, jax.lax.axis_index(mesh_axis) * mu_loc, mu_loc, axis=1)
        shape = [1] * ndim
        shape[class_axis], shape[mu_axis] = int(perm.shape[0]), mu_loc
        if class_axis > mu_axis:
            perm = perm.T
        moved = jnp.take_along_axis(values, perm.reshape(shape), axis=mu_axis)
        if mix is not None:
            mix_axis = int(mix_axis) % ndim
            moved = jnp.moveaxis(moved, (class_axis, mix_axis), (0, -1))
            moved = jnp.einsum("cab,c...b->c...a",
                               jnp.asarray(mix, dtype=moved.dtype), moved)
            moved = jnp.moveaxis(moved, (0, -1), (class_axis, mix_axis))
        return jnp.sum(moved, axis=class_axis)

    @property
    def n_full(self) -> int:
        return int(self.irr_idx.shape[0])

    @property
    def n_centroid_logical(self) -> int:
        return int(self.layout.axis.n_logical)

    @property
    def n_centroid_packed(self) -> int:
        return int(self.layout.axis.n_padded)

    def parent_rows(self, array, *, axis: int = 0):
        """Select raw-parent rows from a full-k scalar table (:func:`parent_rows`)."""
        return parent_rows(self.irr_idx, self.n_parent, array, axis=axis)

    def unfold_operator(self, operator_parent, *, operator_transpose=None, right_plan=None,
                        conjugate=False):
        """Transport the centroid-major ``(k_parent,mu,s,nu,s)`` Green to full k locally, in that order.

        ``conjugate=True`` returns the conjugated full-k operator in the same pass.
        """
        right = self if right_plan is None else right_plan
        return unfold_spin_centroid_operator(
            operator_parent,
            right_sym_perm=None if right_plan is None else right.sym_perm,
            right_L_table=None if right_plan is None else right.L_table,
            operator_transpose=operator_transpose,
            conjugate=conjugate,
            irr_idx=self.irr_idx,
            sym_idx=self.sym_idx,
            sym_perm=self.sym_perm,
            L_table=self.L_table,
            k_irr_frac=self.k_parent_frac,
            spin_action_full=self.spin_action_full,
            n_sym_spatial=self.n_sym_spatial,
            mesh_xy=self.mesh_xy,
            # Grouped-layout padding is a suffix of EACH owner shard, not a
            # single global suffix.  The packed source maps permute those pad
            # rows among themselves and the loader made them exactly zero, so
            # the prefix-mask convention of the generic service is neither
            # needed nor correct here: the complete packed extent is active.
            logical_centroid_extent=self.n_centroid_packed,
            axis_local=True,
        )

    def unfold_load_tables(self, right_plan=None):
        """:meth:`unfold_operator` as load tables (``symmetry_maps.unfold_load_tables``), same arguments.

        For a consumer that reads the parent Green and does the typed unfold
        on its own load (``ffi.fft.make_kconv_klead_unfold``,
        ``make_kconv_lorentz_unfold``).  ``right_plan`` is the right endpoint's
        plan of a rectangular Green (charge x current), as in :meth:`unfold_operator`.
        """
        from symmetry_maps import unfold_load_tables
        return unfold_load_tables(
            irr_idx=self.irr_idx, sym_idx=self.sym_idx, sym_perm=self.sym_perm,
            L_table=self.L_table, k_irr_frac=self.k_parent_frac,
            spin_action_full=self.spin_action_full, n_sym_spatial=self.n_sym_spatial,
            mesh_xy=self.mesh_xy, logical_centroid_extent=self.n_centroid_packed,
            right_sym_perm=None if right_plan is None else right_plan.sym_perm,
            right_L_table=None if right_plan is None else right_plan.L_table)



def build_centroid_k_unfold_plan(
    sym,
    centroid_fft_idx,
    lattice,
    mesh_xy: Mesh,
    *,
    nspinor: int,
    parent_k_frac=None,
    layout=None,
) -> CentroidKUnfoldPlan:
    """Bind canonical symmetry tables to one orbit-packed centroid basis.

    ``centroid_fft_idx`` ``(n, 3)`` are integer rows on ``lattice``
    ``(M1, M2, M3)`` (``meta.mu_basis.lattice``; the FFT grid for box cells).

    ``layout`` is the run's :class:`SquareGroupedShardLayout`
    (``meta.mu_basis.layout``): the plan's tables are conjugated into THAT
    order, so its unfold acts directly on the arrays the run computes on.
    Omitted (tests), the layout is built here from the same orbits.

    ``parent_k_frac`` is the raw WFN k table.  When omitted, the exact file
    wedge rows owned by ``SymMaps.kirr_fullids`` are used; that mapping is
    coordinate-authenticated and ordered like the raw WFN.  It is used only
    for Bloch phases here, never as a source of parent wavefunctions.
    """
    shape = tuple(int(mesh_xy.shape[a]) for a in ('x', 'y'))
    if shape[0] != shape[1]:
        raise ValueError(
            "build_centroid_k_unfold_plan requires the GW square mesh; "
            f"got {shape}.")
    ns = int(nspinor)
    if ns not in (1, 2, 4):
        raise ValueError(
            f"build_centroid_k_unfold_plan: nspinor must be 1, 2 or 4; got {ns}.")

    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    sym_perm, wraps = centroid_source_map_and_wrap(
        np.asarray(centroid_fft_idx, dtype=np.int32),
        np.asarray(sym.sym_matrices)[:n_spatial],
        np.asarray(sym.translations)[:n_spatial],
        np.asarray(lattice, dtype=np.int32),
        extend_trs=True, required_rows=np.asarray(sym.sym_idx_k),
    )
    available = np.all(sym_perm >= 0, axis=1)
    groups = permutation_orbit_labels(sym_perm[available])
    if layout is None:
        layout = build_square_grouped_shard_layout(groups, shape)
    elif int(layout.axis.n_logical) != int(sym_perm.shape[-1]):
        raise ValueError(
            "build_centroid_k_unfold_plan: the run's centroid layout holds "
            f"{layout.axis.n_logical} centroids, the table {sym_perm.shape[-1]}.")
    packed_perm = np.full((sym_perm.shape[0], layout.axis.n_padded), -1, dtype=np.int32)
    packed_perm[available] = layout.axis.pack_permutations_host(sym_perm[available])
    packed_wraps = layout.axis.pack_host(wraps, axis=1, fill_value=0)

    irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
    sym_idx = np.asarray(sym.sym_idx_k, dtype=np.int32)
    if irr.ndim != 1 or sym_idx.shape != irr.shape:
        raise ValueError(
            "build_centroid_k_unfold_plan: SymMaps k tables must have the "
            f"same rank-one shape; got {irr.shape}/{sym_idx.shape}.")
    if parent_k_frac is None:
        parent_k_frac = np.asarray(sym.unfolded_kpts)[
            np.asarray(sym.kirr_fullids, dtype=np.int32)]
    parent_k = np.asarray(parent_k_frac, dtype=np.float64)
    if parent_k.ndim != 2 or parent_k.shape[1] != 3:
        raise ValueError(
            "build_centroid_k_unfold_plan: parent_k_frac must be "
            f"(n_parent,3); got {parent_k.shape}.")
    if irr.size and (int(irr.min()) < 0 or int(irr.max()) >= parent_k.shape[0]):
        raise ValueError(
            "build_centroid_k_unfold_plan: irr_idx_k addresses outside the "
            f"raw parent table of length {parent_k.shape[0]}.")
    spin = np.asarray(sym.spinor_action(sym_idx, nspinor=ns),
                      dtype=np.complex128)
    return CentroidKUnfoldPlan(
        mesh_xy=mesh_xy,
        layout=layout,
        irr_idx=_readonly(irr, np.int32),
        sym_idx=_readonly(sym_idx, np.int32),
        sym_perm=_readonly(packed_perm, np.int32),
        L_table=_readonly(packed_wraps, np.int64),
        k_parent_frac=_readonly(parent_k, np.float64),
        spin_action_full=_readonly(spin, np.complex128),
        n_sym_spatial=n_spatial,
        nspinor=ns,
        spatial_ops=_readonly(
            np.asarray(sym.sym_matrices)[:n_spatial], np.int64),
        translations=_readonly(
            np.asarray(sym.translations)[:n_spatial], np.float64),
        lattice=_readonly(np.asarray(lattice).reshape(3), np.int64),
        parent_full_rows=(
            _readonly(np.asarray(sym.kirr_fullids), np.int32)
            if getattr(sym, 'kirr_fullids', None) is not None
            and int(np.asarray(sym.kirr_fullids).shape[0]) == parent_k.shape[0]
            else None),
        sym=sym,
    )


# ---------------------------------------------------------------------------
# μ-batch ζ fit: whole-orbit centroid batches and orbit-closed rank r blocks
# (docs/architecture/zeta_fit_mubatch.md, "Symmetry: parent k").  The batch
# loop computes pair projectors on raw parent k for one batch B of centroids
# (replicated) and one r block of its own rank, then unfolds them to full k
# with route G's k-convolution (``ffi.fft.make_fused_conv_kplane``).  Both
# endpoint gathers are local exactly when B and the r block are unions of
# whole orbits; these builders make them so and hand back the endpoint tables
# in the local frame.
# ---------------------------------------------------------------------------

class MuOrbitBatches(NamedTuple):
    """Whole-orbit centroid batches of one plan (see :func:`orbit_mu_batches`).

    ``mu[β, slot]`` is the PACKED centroid in slot ``slot`` of batch ``β``
    (``-1`` pad).  Slot ``p·c + j`` (``c = b / n_ranks``) is owned by rank
    ``p`` after the batch transpose.  ``left_perm[β, row, slot]`` is the
    batch-local slot of the source centroid of action row ``row`` and
    ``left_L[β, row, slot]`` its lattice wrap: ``plan.centroid_local_perm``
    / ``plan.L_table`` semantics with the batch as the local extent.  Rows
    outside ``rows`` (the ones ``plan.sym_idx`` never selects) are ``-1``;
    pad slots map to themselves with zero wrap.
    """
    mu: np.ndarray
    left_perm: np.ndarray
    left_L: np.ndarray
    rows: np.ndarray
    n_ranks: int

    @property
    def n_batch(self) -> int:
        return int(self.mu.shape[0])

    @property
    def b(self) -> int:
        return int(self.mu.shape[1])

    @property
    def c(self) -> int:
        return self.b // int(self.n_ranks)

    @property
    def rank_mu(self) -> np.ndarray:
        """``(n_batch, n_ranks, c)``: each rank's rows after the transpose."""
        return self.mu.reshape(self.n_batch, int(self.n_ranks), self.c)

    def packed_to_slot(self, mu_pad: int) -> np.ndarray:
        """``(mu_pad,)`` flat slot ``β·b + slot`` of every packed centroid; ``-1``
        for the layout's pad slots, whose Z rows are exactly zero."""
        out = np.full((int(mu_pad),), -1, dtype=np.int64)
        flat = self.mu.reshape(-1)
        hit = flat >= 0
        out[flat[hit]] = np.flatnonzero(hit)
        return out


def mu_batch_tables(k_unfold_plan, mu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-local endpoint tables for given batches; refuses a split orbit.

    ``mu`` is ``(n_batch, b)`` packed centroids (``-1`` pad).  Returns
    ``(left_perm, left_L, rows)`` in :class:`MuOrbitBatches` semantics.  A
    batch not closed under every row ``plan.sym_idx`` selects raises naming
    the batch, row and centroid: the unfold would need a source outside it.
    """
    plan = k_unfold_plan
    mu = np.asarray(mu, dtype=np.int64)
    n_rows_all = int(plan.sym_perm.shape[0])
    rows = np.unique(np.asarray(plan.sym_idx, dtype=np.int64))
    sym_perm = np.asarray(plan.sym_perm, dtype=np.int64)
    L = np.asarray(plan.L_table, dtype=np.int64)
    if np.any(sym_perm[rows] < 0):
        raise ValueError(
            "mu_batch_tables: a row plan.sym_idx selects has no centroid "
            "action; the plan should have refused it.")
    n_batch, b = mu.shape
    left_perm = np.full((n_batch, n_rows_all, b), -1, dtype=np.int32)
    left_L = np.zeros((n_batch, n_rows_all, b, 3), dtype=np.int32)
    seen = np.zeros((int(plan.n_centroid_packed),), dtype=np.int64)
    for beta in range(n_batch):
        slots = np.flatnonzero(mu[beta] >= 0)
        members = mu[beta, slots]
        seen[members] += 1
        slot_of = np.full((int(plan.n_centroid_packed),), -1, dtype=np.int64)
        slot_of[members] = slots
        for row in rows:
            src = slot_of[sym_perm[row, members]]
            if np.any(src < 0):
                bad = int(np.flatnonzero(src < 0)[0])
                raise ValueError(
                    f"mu_batch_tables: batch {beta} is not a union of whole "
                    f"orbits: action row {int(row)} takes packed centroid "
                    f"{int(members[bad])} (slot {int(slots[bad])}) from "
                    f"{int(sym_perm[row, members[bad]])}, which is outside "
                    "the batch.  Fix: build the batches with orbit_mu_batches.")
            left_perm[beta, row] = np.arange(b)
            left_perm[beta, row, slots] = src
            left_L[beta, row, slots] = L[row, members]
    active = np.asarray(plan.layout.axis.active_mask, dtype=bool)
    if np.any(seen[active] != 1) or np.any(seen[~active] != 0):
        raise ValueError(
            "mu_batch_tables: every active packed centroid must sit in "
            f"exactly one slot and no layout pad in any; got counts "
            f"{np.unique(seen[active]).tolist()} (active) / "
            f"{np.unique(seen[~active]).tolist()} (pads).")
    return left_perm, left_L, rows.astype(np.int32)


def unfold_orbits(k_unfold_plan):
    """The active centroids' orbits under the rows the k unfold applies.

    ``(members, sizes)``: one packed-index array per orbit (packed order
    inside) and their sizes.  The rows are ``plan.sym_idx``'s, a subset of
    the operations the centroid layout was packed with, so these orbits can
    be finer than ``meta.mu_basis``'s groups.  They are what a whole-orbit
    μ batch must keep together (:func:`orbit_mu_batches`).
    """
    plan = k_unfold_plan
    rows = np.unique(np.asarray(plan.sym_idx, dtype=np.int64))
    labels = permutation_orbit_labels(np.asarray(plan.sym_perm)[rows])
    act = np.flatnonzero(np.asarray(plan.layout.axis.active_mask, dtype=bool))
    lab = labels[act]
    order = np.argsort(lab, kind="stable")
    _, start, sizes = np.unique(lab[order], return_index=True,
                                return_counts=True)
    return np.split(act[order], start[1:]), sizes


def widest_unfold_orbit(k_unfold_plan) -> int:
    """The widest orbit of :func:`unfold_orbits`: the smallest whole-orbit owner bin."""
    _, sizes = unfold_orbits(k_unfold_plan)
    return int(max(sizes, default=1))


def _cct_column_bins(plan, width):
    """Pack orbit bins before materializing their authenticated endpoint tables."""
    py = int(plan.mesh_xy.shape['y'])
    extent = int(plan.n_centroid_packed) // py
    members, _ = unfold_orbits(plan)
    bins = []
    for y in range(py):
        groups = [m for m in members if int(m[0]) // extent == y]
        if any(np.any(m // extent != y) for m in groups):
            raise ValueError("CCT column tile orbit crosses its Y owner")
        if not groups:
            bins.append([])
            continue
        sizes = np.asarray([len(m) for m in groups])
        by_size = sorted(range(len(groups)),
                         key=lambda i: (-int(sizes[i]), int(groups[i][0])))
        owner, loads, _ = _partition_orbit_bins(
            (groups, sizes, by_size), 1, width)
        bins.append([np.sort(np.concatenate(
            [groups[i] for i in np.flatnonzero(owner == b)]))
            for b in range(len(loads))])
    n_tile = max(map(len, bins))
    width = max(len(m) for by_owner in bins for m in by_owner)
    mu = np.full((n_tile, py, width), -1, np.int32)
    for y, by_owner in enumerate(bins):
        for b, members in enumerate(by_owner):
            mu[b, y, :len(members)] = members
    return _readonly(mu, np.int32)


def _unfold_orbit_packing(plan):
    """The orbit members and stable LPT order, shared by shape search and materialization."""
    members, sizes = unfold_orbits(plan)
    by_size = sorted(range(len(members)),
                     key=lambda g: (-int(sizes[g]), int(members[g][0])))
    return members, sizes, by_size


def _partition_orbit_bins(packing, n_ranks, b_target):
    """The existing LPT bin assignment without allocating endpoint/wrap tables.

    Returns ``(owner, loads, b)``. Every candidate uses the same largest-first
    order and least-load tie break as :func:`orbit_mu_batches`; only the
    selected candidate needs its centroid slots and symmetry-action tables.
    """
    import heapq

    members, sizes, by_size = packing
    P_ = int(n_ranks)
    up = lambda v: -(-int(v) // P_) * P_
    b_cap = max(up(int(sizes.max())), (int(b_target) // P_) * P_)
    n_batch = max(1, -(-int(np.sum(sizes)) // b_cap))
    while True:
        heap = [(0, beta) for beta in range(n_batch)]
        owner = np.empty((len(members),), dtype=np.int64)
        loads = np.zeros((n_batch,), dtype=np.int64)
        ok = True
        for g in by_size:
            load, beta = heapq.heappop(heap)
            if load + int(sizes[g]) > b_cap:
                ok = False
                break
            owner[g] = beta
            loads[beta] = load + int(sizes[g])
            heapq.heappush(heap, (int(loads[beta]), beta))
        if ok:
            return owner, loads, up(int(loads.max()))
        n_batch += 1


def orbit_mu_batches(k_unfold_plan, mu_pad: int, n_ranks: int, *,
                     b_target: int) -> MuOrbitBatches:
    """Pack the plan's centroid orbits whole into batches of about ``b_target``.

    Orbits are those of the rows ``plan.sym_idx`` selects (the only ones the
    k unfold applies), in the packed order.  The batch width ``b`` is a
    multiple of ``n_ranks`` and at least the largest orbit: when the target
    is smaller the batch is widened to hold one orbit, and the caller prices
    the returned ``b``.  The batch count is the smallest at which
    largest-first placement onto the least-loaded batch fits every orbit
    (LPT), so the active centroids are spread evenly over the batches and the
    realized ``b`` is the largest load rounded up to ``n_ranks``.  Inside a
    batch the members are in packed order and each rank's ``c`` slots get
    ``⌊n/P⌋`` or ``⌈n/P⌉`` of them, pads trailing.  An orbit may span ranks:
    the batch is replicated and unfolded before the transpose.  The layout's
    pad slots belong to no batch (their face rows, hence Z rows, are zero).
    """
    plan = k_unfold_plan
    P_ = int(n_ranks)
    if int(mu_pad) != int(plan.n_centroid_packed):
        raise ValueError(
            f"orbit_mu_batches: mu_pad={mu_pad} is not the plan's packed "
            f"centroid extent {plan.n_centroid_packed}.")
    if P_ < 1 or int(b_target) < 1:
        raise ValueError(
            f"orbit_mu_batches: need n_ranks, b_target >= 1; got {P_}, {b_target}.")
    packing = _unfold_orbit_packing(plan)
    members, _, _ = packing
    owner, loads, b = _partition_orbit_bins(packing, P_, b_target)
    n_batch = len(loads)
    c = b // P_
    mu = np.full((n_batch, b), -1, dtype=np.int32)
    for beta in range(n_batch):
        mem = np.sort(np.concatenate(
            [members[g] for g in np.flatnonzero(owner == beta)]))
        q, r = divmod(int(mem.size), P_)
        cursor = 0
        for p in range(P_):
            take = q + (1 if p < r else 0)
            mu[beta, p * c:p * c + take] = mem[cursor:cursor + take]
            cursor += take
    left_perm, left_L, rows = mu_batch_tables(plan, mu)
    return MuOrbitBatches(mu=mu, left_perm=left_perm, left_L=left_L,
                          rows=rows, n_ranks=P_)


__all__ = [
    "CentroidKUnfoldPlan",
    "MuOrbitBatches",
    "OperationClasses",
    "build_centroid_k_unfold_plan",
    "mu_batch_tables",
    "orbit_mu_batches",
    "unfold_orbits",
    "widest_unfold_orbit",
]
