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
import threading

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.staged_reshard import (
    _permute_axis_local,
    permute_sharded_axis as _permute_sharded_axis,
)

from common.grouped_layout import (
    SquareGroupedShardLayout,
    build_square_grouped_shard_layout,
    identity_square_grouped_shard_layout,
)
from runtime.padding import PaddedAxis, padded_mu_extent, spec_divisor


_COMPILED_BASIS_LOCK = threading.Lock()
_COMPILED_BASIS_CACHE: dict = {}


def _sharding_cache_key(sharding, ndim: int):
    if isinstance(sharding, NamedSharding):
        return (sharding.mesh, PackedCentroidBasis._normalize_spec(sharding.spec, ndim))
    return sharding


def _compiled_basis_lookup(kernel, arr):
    key = (kernel, tuple(int(s) for s in arr.shape), str(arr.dtype),
           _sharding_cache_key(getattr(arr, "sharding", None), int(arr.ndim)))
    with _COMPILED_BASIS_LOCK:
        return _COMPILED_BASIS_CACHE.get(key)


def _compiled_basis_store(kernel, arr, executable):
    key = (kernel, tuple(int(s) for s in arr.shape), str(arr.dtype),
           _sharding_cache_key(getattr(arr, "sharding", None), int(arr.ndim)))
    with _COMPILED_BASIS_LOCK:
        _COMPILED_BASIS_CACHE[key] = executable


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
    def _normalize_spec(spec, ndim: int) -> P:
        raw = tuple(spec) if spec is not None else ()
        if len(raw) < ndim:
            raw = raw + (None,) * (ndim - len(raw))
        return P(*raw[:ndim])

    @classmethod
    def _spec(cls, arr, spec) -> P:
        return cls._normalize_spec(arr.sharding.spec if spec is None else spec, int(arr.ndim))

    def _shards(self, spec, axis):
        return int(spec_divisor(self.mesh_xy, spec, axis))

    def _source_arg(self, n_shards: int, unpack: bool, *, traced: bool = False):
        inverse, forward = self._maps(n_shards)
        source = inverse if unpack else forward
        if traced:
            return jnp.asarray(source, jnp.int32)
        from common.collectives import device_put_process_local_cached
        return device_put_process_local_cached(source, NamedSharding(self.mesh_xy, P()))

    def packed_roundtrip_keep_mask(self, n_shards: int) -> np.ndarray:
        """Boolean mask of packed slots ``[0, n_packed)`` preserved by ``pack(unpack(x))``.

        When ``n_packed <= n_canonical``, every packed slot lands inside the
        canonical carrier so the roundtrip is the exact identity (all True).
        When ``n_packed > n_canonical``, only packed slots whose canonical
        image survives the crop to ``n_canonical`` are retained; dropped pad
        slots become exact zero.
        """
        if self.n_packed <= self.n_canonical:
            return np.ones(self.n_packed, dtype=bool)
        extent = self.n_packed
        slots = np.arange(extent, dtype=np.int32).reshape(n_shards, -1)
        canonical = np.zeros(extent, dtype=bool)
        canonical[slots[:, :self.n_canonical // n_shards].reshape(-1)] = True
        _, forward = self._maps(n_shards)
        return canonical[forward]

    @lru_cache(maxsize=None)
    def _axis_jit(self, axis: int, spec: P, common: int, target: int,
                  consume: bool = False):
        """Keep one compiled I/O permutation per ``(basis, axis, spec, common, target)``.

        Passing the permutation vector as a runtime ``P()`` operand shares one
        compiled executable across ``pack_axis`` and ``unpack_axis`` whenever
        ``n_packed == n_canonical``.
        """
        @partial(jax.jit, donate_argnums=(0,) if consume else ())
        def kernel(arr, source):
            return _permute_sharded_axis(
                arr, axis, source, self.mesh_xy, spec, pad_to=common,
                crop_to=target)
        return kernel

    def _axis_program(self, axis: int, spec: P, unpack: bool, *,
                      traced: bool = False, consume: bool = False):
        """Return ``(jit_kernel, (source_arg,))`` for one axis conversion."""
        n_shards = self._shards(spec, axis)
        common = max(self.n_canonical, self.n_packed) // n_shards
        target = (self.n_canonical if unpack else self.n_packed) // n_shards
        return (self._axis_jit(axis, spec, common, target,
                               consume=bool(consume and not traced)),
                (self._source_arg(n_shards, unpack, traced=traced),))

    def _axis_kernel(self, axis, spec, unpack):
        def _run(arr):
            norm = self._normalize_spec(spec, int(arr.ndim))
            kernel, extra = self._axis_program(
                int(axis) % int(arr.ndim), norm, bool(unpack),
                traced=isinstance(arr, jax.core.Tracer))
            return kernel(arr, *extra)
        return _run

    @lru_cache(maxsize=None)
    def _operator_jit(self, spec: P, common_x: int, target_x: int,
                      common_y: int, target_y: int,
                      q_tile_bytes: int = 256 << 20, consume: bool = False):
        """Compiled two-axis operator permutation sharing one executable across
        ``pack_operator`` and ``unpack_operator`` when ``n_packed == n_canonical``."""
        ndim = len(spec)
        sharded_face = (
            ndim >= 3
            and all(spec[i] is None for i in range(ndim - 2))
            and spec[ndim - 2] is not None
            and spec[ndim - 1] is not None
        )
        mesh = self.mesh_xy
        if sharded_face:
            face = P(None, spec[ndim - 2], spec[ndim - 1])
            recipes_meta = []
            for ax, common, target in ((1, common_x, target_x), (2, common_y, target_y)):
                names = face[ax]
                names = (names,) if isinstance(names, str) else tuple(names)
                count = int(np.prod([mesh.shape[n] for n in names]))
                recipes_meta.append((ax, names[0] if len(names) == 1 else names, count, common, target))

        @partial(jax.jit, donate_argnums=(0,) if consume else ())
        def kernel(op, src_x, src_y):
            if not sharded_face:
                x = _permute_sharded_axis(
                    op, op.ndim - 2, src_x, mesh, spec,
                    pad_to=common_x, crop_to=target_x)
                return _permute_sharded_axis(
                    x, op.ndim - 1, src_y, mesh, spec,
                    pad_to=common_y, crop_to=target_y)
            from jax import shard_map
            from jax.experimental.layout import Layout, with_layout_constraint
            # All batch axes are replicated here. Flatten them INSIDE this
            # program so q tiling also bounds (pole,q,mu,nu) fields, including
            # a singleton pole. No eager reshape copy survives the transfer.
            prefix = tuple(op.shape[:-2])
            field = op.reshape((int(np.prod(prefix)),) + tuple(op.shape[-2:]))
            local = tuple(int(n) // int(spec_divisor(mesh, face, i))
                          for i, n in enumerate(field.shape))
            rows = min(local[0], max(1, int(q_tile_bytes) //
                       (int(field.dtype.itemsize) * int(np.prod(local[1:])))))

            def body(x, sx, sy):
                x = with_layout_constraint(x, Layout(major_to_minor=tuple(range(x.ndim))))

                def convert(tile):
                    for (ax, name, count, pad, crop), src in zip(recipes_meta, (sx, sy)):
                        tile = _permute_axis_local(tile, ax, src, name, count,
                                                   pad_to=pad, crop_to=crop)
                    return tile

                if rows == local[0]:
                    return convert(x)
                out_shape = (local[0], target_x, target_y)

                def chunk(out, i):
                    start = jax.lax.optimization_barrier(jnp.minimum(i * rows, local[0] - rows))
                    tile = jax.lax.optimization_barrier(
                        jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0))
                    value = convert(tile)
                    return jax.lax.dynamic_update_slice(
                        out, value, (start, jnp.int32(0), jnp.int32(0))), None

                out, _ = jax.lax.scan(
                    chunk, jnp.zeros(out_shape, x.dtype),
                    jnp.arange((local[0] + rows - 1) // rows, dtype=jnp.int32), unroll=1)
                return out

            out = shard_map(body, mesh=mesh, in_specs=(face, P(), P()),
                            out_specs=face, check_vma=False)(field, src_x, src_y)
            return out.reshape(prefix + tuple(out.shape[-2:]))

        return kernel

    def _operator_program(self, ndim: int, spec, unpack: bool, *,
                          q_tile_bytes: int = 256 << 20, consume: bool = False,
                          traced: bool = False):
        """Return ``(jit_kernel, (src_x, src_y))`` for a two-axis operator conversion."""
        spec = self._normalize_spec(spec, int(ndim))
        sx = self._shards(spec, int(ndim) - 2)
        sy = self._shards(spec, int(ndim) - 1)
        common_x = max(self.n_canonical, self.n_packed) // sx
        target_x = (self.n_canonical if unpack else self.n_packed) // sx
        common_y = max(self.n_canonical, self.n_packed) // sy
        target_y = (self.n_canonical if unpack else self.n_packed) // sy
        kernel = self._operator_jit(
            spec, common_x, target_x, common_y, target_y,
            q_tile_bytes=q_tile_bytes, consume=consume)
        return kernel, (
            self._source_arg(sx, unpack, traced=traced),
            self._source_arg(sy, unpack, traced=traced),
        )

    def _operator_kernel(self, spec, unpack, q_tile_bytes=256 << 20, consume=False):
        def _run(op):
            kernel, extra = self._operator_program(
                int(op.ndim), spec, bool(unpack),
                q_tile_bytes=q_tile_bytes, consume=consume,
                traced=isinstance(op, jax.core.Tracer))
            return kernel(op, *extra)
        return _run

    def pack_axis(self, arr, axis: int, *, spec=None, consume: bool = False):
        """Canonical suffix-padded carrier → packed, on one sharded axis."""
        if self.is_identity:
            return arr
        spec = self._spec(arr, spec)
        axis = int(axis) % int(arr.ndim)
        if int(arr.shape[axis]) != self.n_canonical:
            raise ValueError(
                f"centroid basis: pack_axis expects the canonical carrier "
                f"{self.n_canonical} on axis {axis}; got {arr.shape}.")
        traced = isinstance(arr, jax.core.Tracer)
        kernel, extra = self._axis_program(
            axis, spec, False, traced=traced, consume=consume)
        hit = None if (traced or consume) else _compiled_basis_lookup(kernel, arr)
        out = hit(arr, *extra) if hit is not None else kernel(arr, *extra)
        if consume and not traced:
            out.block_until_ready()
            if not arr.is_deleted():
                arr.delete()
        return out

    def unpack_axis(self, arr, axis: int, *, spec=None, consume: bool = False):
        """Packed → canonical suffix-padded carrier, on one sharded axis."""
        if self.is_identity:
            return arr
        spec = self._spec(arr, spec)
        axis = int(axis) % int(arr.ndim)
        if int(arr.shape[axis]) != self.n_packed:
            raise ValueError(
                f"centroid basis: unpack_axis expects the packed carrier "
                f"{self.n_packed} on axis {axis}; got {arr.shape}.")
        traced = isinstance(arr, jax.core.Tracer)
        kernel, extra = self._axis_program(
            axis, spec, True, traced=traced, consume=consume)
        hit = None if (traced or consume) else _compiled_basis_lookup(kernel, arr)
        out = hit(arr, *extra) if hit is not None else kernel(arr, *extra)
        if consume and not traced:
            out.block_until_ready()
            if not arr.is_deleted():
                arr.delete()
        return out

    def pack_operator(self, op, *, spec=None, consume=False):
        """Both centroid axes of a canonical ``(..., mu, nu)`` operator.

        ``consume`` transfers its buffer as in :meth:`unpack_operator`.
        """
        if self.is_identity:
            return op
        spec = self._spec(op, spec)
        traced = isinstance(op, jax.core.Tracer)
        kernel, extra = self._operator_program(
            int(op.ndim), spec, False, consume=consume, traced=traced)
        hit = None if (traced or consume) else _compiled_basis_lookup(kernel, op)
        out = hit(op, *extra) if hit is not None else kernel(op, *extra)
        if consume and not traced:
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
        traced = isinstance(op, jax.core.Tracer)
        kernel, extra = self._operator_program(
            int(op.ndim), spec, True, consume=consume, traced=traced)
        hit = None if (traced or consume) else _compiled_basis_lookup(kernel, op)
        out = hit(op, *extra) if hit is not None else kernel(op, *extra)
        if consume and not traced:
            out.block_until_ready()
            if not op.is_deleted():
                op.delete()
        return out


__all__ = ["PackedCentroidBasis"]
