"""The one in-memory centroid order: whole symmetry orbits per shard.

Every centroid axis a gwjax run computes on (ψ faces, Z_q, C_q, ζ(μ,G), V,
χ0, W, pole residues, G, Σ) is in the ORBIT-PACKED order of
:mod:`common.grouped_layout`: complete symmetry orbits live on one X (or Y)
shard so every symmetry action is a rank-local gather, and each shard ends in
exact-zero pad slots. Files keep the CANONICAL centroid-file order at the
logical extent. Their in-memory I/O staging carrier is suffix padded to the
mesh multiple (``runtime.padding.padded_mu_axis``); no processor padding is
persisted.  This object owns the packed order
and the two conversions, which are legal only at the I/O seam: a reader
packs what it read, a writer unpacks what it is about to write.  Nothing
between the seams converts.

Each device conversion uses an all-to-all round trip per axis. The extent
change is a rank-local prefix pad/crop; a temporary split-axis pad can be
needed for divisibility. No all-gather of the input carrier is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from common.staged_reshard import permute_sharded_axis as _permute_sharded_axis

from common.grouped_layout import (
    SquareGroupedShardLayout,
    build_square_grouped_shard_layout,
    identity_square_grouped_shard_layout,
)
from runtime.padding import PaddedAxis, padded_mu_extent, spec_divisor


@dataclass(frozen=True, eq=False)
class PackedCentroidBasis:
    """Canonical centroid table, its orbit-packed runtime layout, and the
    conversions between the two carriers.  ``eq=False``: identity-keyed
    orchestration metadata, like the k-unfold plan that borrows its layout.

    ``canonical_indices`` ``(n_logical, 3)`` int32 are rows on ``lattice``
    ``(M1, M2, M3)``: centroid ``mu`` sits at ``canonical_indices[mu] /
    lattice`` in crystal coordinates (FFT-box cells when ``lattice`` is the
    FFT grid).  Every consumer of the rows reads the lattice from here."""

    mesh_xy: Mesh
    layout: SquareGroupedShardLayout
    canonical_indices: np.ndarray
    n_canonical: int
    lattice: tuple

    @classmethod
    def build(cls, centroid_indices, sym, lattice, mesh_xy: Mesh, *,
              identity: bool = False) -> "PackedCentroidBasis":
        """Pack orbits of available centroid actions without changing the physical group.

        ``centroid_indices`` ``(n, 3)`` integer rows on ``lattice`` (three
        extents; the FFT grid for box cells).
        """
        lattice = tuple(int(v) for v in np.asarray(lattice).reshape(3))
        idx = np.array(jax.device_get(centroid_indices), dtype=np.int32,
                       order="C", copy=True)
        idx.setflags(write=False)
        shape = tuple(int(mesh_xy.shape[a]) for a in ('x', 'y'))
        groups = None
        if not identity:
            from symmetry_maps import (
                centroid_source_map_and_wrap, permutation_orbit_labels)
            n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
            try:
                perm, _ = centroid_source_map_and_wrap(
                    idx, np.asarray(sym.sym_matrices)[:n_spatial],
                    np.asarray(sym.translations)[:n_spatial],
                    np.asarray(lattice, dtype=np.int32), extend_trs=True, validate=False)
                available = np.all(np.sort(perm, axis=1) == np.arange(idx.shape[0]), axis=1)
                if np.any(available):
                    groups = permutation_orbit_labels(perm[available])
            except (ValueError, RuntimeError):
                # not orbit-closed: nothing to pack, keep the canonical order
                groups = None
            if groups is not None and int(groups.max()) + 1 == int(idx.shape[0]):
                groups = None
        n_canonical = int(padded_mu_extent(int(idx.shape[0]), mesh_xy))
        layout = (
            identity_square_grouped_shard_layout(
                int(idx.shape[0]), n_canonical, shape)
            if groups is None
            else build_square_grouped_shard_layout(groups, shape))
        return cls(mesh_xy=mesh_xy, layout=layout, canonical_indices=idx,
                   n_canonical=n_canonical, lattice=lattice)

    # ---- extents and tables ------------------------------------------------
    @property
    def n_logical(self) -> int:
        return int(self.layout.axis.n_logical)

    @property
    def n_packed(self) -> int:
        return int(self.layout.axis.n_padded)

    @property
    def is_identity(self) -> bool:
        p2c = self.layout.axis.packed_to_canonical
        return (self.n_packed == self.n_canonical
                and bool(np.array_equal(p2c[:self.n_logical],
                                        np.arange(self.n_logical))))

    @property
    def active_mask(self) -> np.ndarray:
        return self.layout.axis.active_mask

    @property
    def packed_indices(self) -> np.ndarray:
        """The centroid table in packed order.  Pad slots repeat row 0; the
        loader zeroes them (:attr:`active_mask`)."""
        out = self.layout.axis.pack_host(
            self.canonical_indices, axis=0, fill_value=0)
        out[~self.active_mask] = self.canonical_indices[0]
        return out

    def describe(self) -> str:
        ax = self.layout.axis
        if self.is_identity:
            return (f"centroid order: canonical (identity layout), "
                    f"{self.n_logical} centroids on a carrier of {self.n_packed}")
        return (f"centroid order: orbit-packed, {ax.n_groups} orbits on "
                f"{ax.n_shards} shards of {ax.shard_size} slots "
                f"({self.n_logical} centroids, {ax.n_pad} pad slots, "
                f"canonical carrier {self.n_canonical})")

    def pack_tables(self, sym_perm, L_table):
        """Pack available canonical actions while preserving unavailable whole rows."""
        perm, wraps = np.asarray(sym_perm), np.asarray(L_table)
        missing = np.all(perm == -1, axis=1)
        if wraps.shape != perm.shape + (3,) or np.any(wraps[missing] != 0):
            raise ValueError("centroid tables require zero wraps for unavailable actions")
        packed = np.full((perm.shape[0], self.n_packed), -1, dtype=np.int32)
        packed[~missing] = self.layout.axis.pack_permutations_host(perm[~missing])
        return packed, self.layout.axis.pack_host(wraps, axis=1, fill_value=0)

    def unpack_tables(self, sym_perm_packed, L_table_packed):
        """Unpack available actions without indexing the unavailable-row sentinel."""
        ax = self.layout.axis
        perm = np.asarray(sym_perm_packed)
        if perm.ndim != 2 or perm.shape[1] != self.n_packed:
            raise ValueError("packed centroid table has the wrong extent")
        missing = np.all(perm == -1, axis=1)
        valid = perm[~missing]
        if np.any(valid < 0) or np.any(valid >= self.n_packed):
            raise ValueError("centroid action is neither available nor wholly unavailable")
        canonical = np.full((perm.shape[0], self.n_logical), -1, dtype=np.int32)
        canonical[~missing] = ax.packed_to_canonical[valid[:, ax.canonical_to_packed]]
        wraps = ax.unpack_host(L_table_packed, axis=1)
        check_perm, check_wraps = self.pack_tables(canonical, wraps)
        if not (np.array_equal(check_perm, perm)
                and np.array_equal(check_wraps, L_table_packed)):
            raise ValueError("packed centroid action or pad does not round trip")
        return canonical, wraps

    # ---- host arrays -------------------------------------------------------
    def pack_host(self, array, *, axis: int = -1):
        """Canonical (logical or suffix-padded) host axis → packed."""
        src = np.asarray(array)
        axis = int(axis) % src.ndim
        if int(src.shape[axis]) != self.n_logical:
            src = np.take(src, np.arange(self.n_logical), axis=axis)
        return self.layout.axis.pack_host(src, axis=axis, fill_value=0)

    def unpack_host(self, array, *, axis: int = -1):
        """Packed host axis → canonical logical extent."""
        return self.layout.axis.unpack_host(np.asarray(array), axis=axis)

    # ---- device arrays (the I/O seam) --------------------------------------
    @property
    def solve_axis(self) -> PaddedAxis:
        """Dense-solve receipt; interleaved pads are inside the solve extent.

        The active-slot mask remains owned by the layout. A prefix receipt
        must never reinterpret it as the first ``n_logical`` packed slots.
        """
        return PaddedAxis(
            name="centroid solve", logical=(self.n_logical if self.is_identity
                                            else self.n_packed),
            carrier=self.n_packed, divisor=int(self.mesh_xy.size))

    @lru_cache(maxsize=None)
    def _maps(self, n_shards: int):
        """Inverse permutations on a common, locally padded I/O carrier.

        Either order can have the larger extent. Embed each original shard
        as its own prefix in the common carrier, map physical rows by the
        layout, and pair the remaining zero slots bijectively. Both extent
        changes are then local pad/crop operations around one permutation.
        """
        extent = max(self.n_canonical, self.n_packed)
        if any(n % n_shards for n in (self.n_canonical, self.n_packed)):
            raise ValueError("centroid basis: carrier must divide the shard count")
        slots = np.arange(extent, dtype=np.int32).reshape(n_shards, -1)
        canonical = slots[:, :self.n_canonical // n_shards].reshape(-1)
        packed = slots[:, :self.n_packed // n_shards].reshape(-1)
        dst = canonical[:self.n_logical]
        src = packed[self.layout.axis.canonical_to_packed]
        dst_pad = np.ones(extent, dtype=bool)
        src_pad = np.ones(extent, dtype=bool)
        dst_pad[dst] = False
        src_pad[src] = False
        unpack = np.empty(extent, dtype=np.int32)
        unpack[dst] = src
        unpack[dst_pad] = np.flatnonzero(src_pad)
        return unpack, np.argsort(unpack).astype(np.int32)

    @staticmethod
    def _spec(arr, spec):
        if spec is not None:
            return spec
        return arr.sharding.spec

    def _shards(self, spec, axis):
        return int(spec_divisor(self.mesh_xy, spec, axis))

    @lru_cache(maxsize=None)
    def _axis_kernel(self, axis, spec, unpack):
        """Keep one compiled I/O permutation per basis, axis and sharding.

        Eager shard_map execution recreates tiny executables on every call.
        Compile the same local pad/permutation/crop as one distributed unit.
        JAX specializes this callable for each operand shape and dtype.
        """
        n_shards = self._shards(spec, axis)
        inverse, forward = self._maps(n_shards)
        source = inverse if unpack else forward
        # Either order may have the larger extent: pad to the common carrier,
        # permute, crop to the target (rank-local prefix operations).
        common = max(self.n_canonical, self.n_packed) // n_shards
        target = (self.n_canonical if unpack else self.n_packed) // n_shards
        return jax.jit(lambda arr: _permute_sharded_axis(
            arr, axis, source, self.mesh_xy, spec, pad_to=common,
            crop_to=target))

    @lru_cache(maxsize=None)
    def _operator_kernel(self, spec, unpack, q_tile_bytes=256 << 20, consume=False):
        convert = self.unpack_axis if unpack else self.pack_axis
        @partial(jax.jit, donate_argnums=(0,) if consume else ())
        def kernel(op):
            if (op.ndim < 3 or (len(spec) and spec[0] is not None)
                    or len(spec) < op.ndim
                    or any(spec[i] is not None for i in range(op.ndim - 2))
                    or any(spec[op.ndim-i] is None for i in (1, 2))):
                return convert(convert(op, -2, spec=spec), -1, spec=spec)
            from common.staged_reshard import permute_sharded_operator
            # All batch axes are replicated here. Flatten them INSIDE this
            # program so q tiling also bounds (pole,q,mu,nu) fields, including
            # a singleton pole. No eager reshape copy survives the transfer.
            prefix = tuple(op.shape[:-2])
            field = op.reshape((int(np.prod(prefix)),) + tuple(op.shape[-2:]))
            face = P(None, spec[op.ndim - 2], spec[op.ndim - 1])
            conversions = []
            for axis in (1, 2):
                shards = self._shards(face, axis)
                inverse, forward = self._maps(shards)
                source = inverse if unpack else forward
                common = max(self.n_canonical, self.n_packed) // shards
                target = (self.n_canonical if unpack else self.n_packed) // shards
                conversions.append((axis, source, common, target))
            out = permute_sharded_operator(field, conversions, self.mesh_xy, face,
                                           q_tile_bytes=q_tile_bytes)
            return out.reshape(prefix + tuple(out.shape[-2:]))
        return kernel

    def pack_axis(self, arr, axis: int, *, spec=None):
        """Canonical suffix-padded carrier → packed, on one sharded axis."""
        if self.is_identity:
            return arr
        spec = self._spec(arr, spec)
        axis = int(axis) % int(arr.ndim)
        if int(arr.shape[axis]) != self.n_canonical:
            raise ValueError(
                f"centroid basis: pack_axis expects the canonical carrier "
                f"{self.n_canonical} on axis {axis}; got {arr.shape}.")
        return self._axis_kernel(axis, spec, False)(arr)

    def unpack_axis(self, arr, axis: int, *, spec=None):
        """Packed → canonical suffix-padded carrier, on one sharded axis."""
        if self.is_identity:
            return arr
        spec = self._spec(arr, spec)
        axis = int(axis) % int(arr.ndim)
        if int(arr.shape[axis]) != self.n_packed:
            raise ValueError(
                f"centroid basis: unpack_axis expects the packed carrier "
                f"{self.n_packed} on axis {axis}; got {arr.shape}.")
        return self._axis_kernel(axis, spec, True)(arr)

    def pack_operator(self, op, *, spec=None, consume=False):
        """Both centroid axes of a canonical ``(..., mu, nu)`` operator.

        ``consume`` transfers its buffer as in :meth:`unpack_operator`.
        """
        if self.is_identity:
            return op
        spec = self._spec(op, spec)
        out = self._operator_kernel(spec, False, consume=consume)(op)
        if consume:
            out.block_until_ready()
            if not op.is_deleted():
                op.delete()
        return out

    def unpack_operator(self, op, *, spec=None, consume=False):
        """Packed operator to canonical order; ``consume`` transfers its buffer.

        Identity conversion returns the operand itself. Otherwise an owned
        input is retired after the conversion, including unequal carriers
        where XLA cannot alias the output onto it.
        """
        if self.is_identity:
            return op
        spec = self._spec(op, spec)
        out = self._operator_kernel(spec, True, consume=consume)(op)
        if consume:
            out.block_until_ready()
            if not op.is_deleted():
                op.delete()
        return out


__all__ = ["PackedCentroidBasis"]
