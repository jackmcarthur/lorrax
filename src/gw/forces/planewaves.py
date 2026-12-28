"""Functions as rows of plane-wave coefficients, split over all ranks.

A stack ``(k, n, n_G)`` holds ``n`` functions per k: bands, or one function per interpolation point.
Its rows ``n`` are split over the whole mesh.  A matrix between two such sets is a face
``(k, 'x', 'y')``.  The forces need three operations:

* :func:`combine`     ``out_m = sum_n A[m, n] x_n``                (one GEMM);
* :func:`overlaps`    ``A[m, n] = <x_m | y_n>``                    (one GEMM);
* :class:`Convolution` products on the FFT grid summed over k, without communication.

No rank holds more rows than its own, apart from the chunk of plane waves a product works on.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan

from ..band_tail_crystal import everywhere, here
from ..band_tail_fields import (
    _apply_face_to_wave_rows, _compiled, _mirrored, _padded, _wave_chunks)

ROWS = P(None, ("x", "y"), None)
FACE = P(None, "x", "y")
REP = P()


def zeros(shape, spec, mesh):
    """Complex zeros, split like ``spec`` from the start (``zeros_like`` of another shape is not)."""
    return jnp.zeros(shape, jnp.complex128, device=NamedSharding(mesh, spec))


# ---------------------------------------------------------------------------
# Products with matrices
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _combine_program(mesh, conj: bool):
    p = int(mesh.shape["x"])

    def local(matrix, rows):
        n_k, n, n_g = rows.shape
        width, starts = _wave_chunks(n_g, 16.0 * (p * n + matrix.shape[1]))

        def one(args):                                              # the work space of one k at a time
            a, x = args
            return _apply_face_to_wave_rows(jnp.conj(a) if conj else a, _padded(x, width), starts, width, p)[:, :n_g]
        return lax.map(one, (matrix, rows))
    return _compiled(mesh, local, (FACE, ROWS), ROWS)


def combine(matrix, rows, mesh, *, conj: bool = False):
    """``out[k, m] = sum_n A[k, m, n] rows[k, n]``, ``A`` = ``matrix`` or its conjugate."""
    return _combine_program(mesh, conj)(matrix, rows)


@lru_cache(maxsize=4)
def _overlap_program(mesh):
    p = int(mesh.shape["x"])

    def local(left, right):
        n_k, n_l, n_g = left.shape
        n_r = right.shape[1]
        width, starts = _wave_chunks(n_g, 16.0 * n_k * p * (n_l + n_r))

        def one_k(a, b):
            def add(total, start):
                x, y = (lax.dynamic_slice_in_dim(t, start, width, axis=1) for t in (a, b))
                x = lax.all_gather(x, "y", axis=0, tiled=True)
                return total + jnp.conj(x) @ _mirrored(y, p).T, None
            return lax.scan(add, jnp.zeros((p * n_l, p * n_r), left.dtype), starts, unroll=1)[0]
        return jax.vmap(one_k)(_padded(left, width), _padded(right, width))
    return _compiled(mesh, local, (ROWS, ROWS), FACE)


def overlaps(left, right, mesh):
    """``A[k, m, n] = <left_m | right_n>``."""
    return _overlap_program(mesh)(left, right)


@lru_cache(maxsize=2)
def _row_product_program(mesh):
    def local(a, b):
        own = jnp.sum(a.real * b.real + a.imag * b.imag, axis=2).T
        return lax.all_gather(own, ("x", "y"), axis=0, tiled=True).T
    return _compiled(mesh, local, (ROWS, ROWS), REP)


def row_products(left, right, mesh) -> np.ndarray:
    """``Re <left_n|right_n>`` ``(k, n)``, on the host of every rank."""
    return np.asarray(here(_row_product_program(mesh)(left, right)))


@lru_cache(maxsize=8)
def _part_program(mesh, axis: int, count: int):
    """Tiles of ``count`` rows (``axis = 1``) or columns (2) of every rank, from the ``start``-th on."""
    p = int(mesh.shape["x"])

    def local(a, start):
        n = a.shape[axis] // p
        x = a.reshape(*a.shape[:axis], p, n, *a.shape[axis + 1:])
        x = lax.dynamic_slice_in_dim(x, start, count, axis=axis + 1)
        return x.reshape(*a.shape[:axis], p * count, *a.shape[axis + 1:])
    return _compiled(mesh, local, (FACE, REP), FACE)


def part(matrix, axis: int, start: int, count: int, mesh):
    """The face of the interpolation points ``start .. start + count - 1`` of every rank."""
    if count * int(mesh.size) == matrix.shape[axis]:
        return matrix
    return _part_program(mesh, axis, count)(matrix, everywhere(np.int32(start), mesh))


# ---------------------------------------------------------------------------
# Orbitals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Spheres:
    """The plane waves of the orbitals at every k of the full zone, in the order of the WFN."""

    grid: tuple                         # FFT grid of the density
    kgrid: tuple
    k_crys: np.ndarray                  # (n_k, 3)
    place: np.ndarray                   # (n_k,) flat position on the k grid
    g: np.ndarray                       # (n_k, n_G, 3); pads zero
    live: np.ndarray                    # (n_k, n_G)


@dataclass(frozen=True)
class Orbitals:
    """Bands ``first .. first + count - 1`` of every k, padded to a multiple of the ranks."""

    rows: jax.Array                     # (n_k, n, n_G)
    points: jax.Array                   # (n_k, n, mu): values at the interpolation points
    energy: np.ndarray                  # (n_k, n) Ry from the top of the valence bands
    first: int
    count: int

    @property
    def live(self) -> np.ndarray:
        return np.arange(self.rows.shape[1]) < self.count

    def pad(self, values) -> np.ndarray:
        """Numbers ``(n_k, all bands)`` on these rows, zero on the padding."""
        n = min(self.count, np.shape(values)[1] - self.first)
        out = np.zeros(self.energy.shape, np.result_type(values))
        out[:, :n] = np.asarray(values)[:, self.first:self.first + n]
        return out


def grid_place(k_crys, kgrid) -> np.ndarray:
    """Flat position of crystal momenta on the (Gamma-centred) k grid."""
    n = np.asarray(kgrid)
    m = np.rint(np.asarray(k_crys) * n).astype(int)
    if np.abs(np.asarray(k_crys) * n - m).max() > 1.0e-6:
        raise ValueError(
            "GATE forces_kgrid: got: a shifted k grid; want: one that contains Gamma; why: the "
            "convolution over k needs k + q on the grid; fix: use an unshifted grid.")
    return np.ravel_multi_index(tuple((m % n).T), tuple(kgrid))


def read_spheres(wfn, meta) -> Spheres:
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    k, g = np.asarray(wfn.kvecs(k="full_bz"), float), np.asarray(wfn.gvecs(k="full_bz"))
    live = np.arange(g.shape[1])[None] < np.asarray(wfn.ngk_valid(k="full_bz"))[:, None]
    return Spheres(tuple(int(n) for n in meta.fft_grid), kgrid, k, grid_place(k, kgrid),
                   np.where(live[..., None], g, 0), live)


@lru_cache(maxsize=2)
def _points_program(mesh, plan, lattice):
    """Values at the interpolation points as a face, from rows of coefficients."""
    from lxkit import all_to_all
    from runtime.tiles import tile_units

    def local(rows, index, k_crys, points, mask):
        n_k, n, n_g = rows.shape
        few = tile_units(16.0 * 3 * plan.full_size, n, balanced=True)

        def at_k(args):
            c, ix, k = args
            c = jnp.pad(c, ((0, -n % few), (0, 0))).reshape(-1, few, n_g)
            return lax.map(lambda x: plan.to_points(x, ix, r_mu=points, lattice=lattice, kvecs_frac=k,
                                                    compact_index=True), c).reshape(-1, len(points))[:n]
        return all_to_all(lax.map(at_k, (rows, index, k_crys)) * mask, "y", split_axis=2, concat_axis=1, tiled=True)
    return _compiled(mesh, local, (ROWS, REP, REP, REP, REP), FACE)


def at_points(rows, spheres: Spheres, meta, mesh):
    """Rows of coefficients at the interpolation points, a face.

    Normalized on the grid, as the orbitals the interpolation vectors were fitted to.
    """
    basis, plan = meta.mu_basis, SphereBoxPlan.from_gvecs_3d(spheres.g, spheres.grid, mask=spheres.live)
    flat = np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(spheres.grid), -1, 0)), spheres.grid)
    index = plan.compact_box_index_np(np.where(
        spheres.live, flat, plan.full_size + np.arange(flat.shape[1])))
    return _points_program(mesh, plan, tuple(int(n) for n in basis.lattice))(rows, *(everywhere(a, mesh) for a in (
        index, spheres.k_crys, np.asarray(basis.packed_indices, np.int32), np.asarray(basis.active_mask, float))))


def load_orbitals(wfn, spheres: Spheres, energy, bands: tuple, meta, mesh) -> Orbitals:
    """Bands ``bands[0] .. bands[1] - 1`` of every k; each rank reads its own rows."""
    from common.collectives import process_rank, put_local_device_shards
    first, count = int(bands[0]), int(bands[1]) - int(bands[0])
    ranks, rank = int(mesh.size), int(process_rank())
    size = -(-count // ranks)
    lo, hi = (min(r * size, count) for r in (rank, rank + 1))
    own = np.zeros((len(spheres.k_crys), size, spheres.g.shape[1]), np.complex128)
    if hi > lo:
        own[:, :hi - lo] = np.asarray(wfn.load_process_local(
            bands=(first + lo, first + hi), k="full_bz", as_numpy=True))[:, :, 0]
    rows = put_local_device_shards((len(own), size * ranks, own.shape[2]),
                                   NamedSharding(mesh, ROWS),
                                   [(mesh.local_devices[0], jnp.asarray(own))])
    last = first + np.minimum(np.arange(size * ranks), count - 1)
    return Orbitals(rows, at_points(rows, spheres, meta, mesh), np.asarray(energy, float)[:, last], first, count)


# ---------------------------------------------------------------------------
# Products on the grid, summed over k
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _convolution_program(mesh, orbital_plan, field_plan, kgrid):
    from common.fft_helpers import make_local_kfft_klead
    from runtime.tiles import static_cap_bytes, tile_units
    grid, n_k = orbital_plan.fft_grid, int(np.prod(kgrid))
    n_r = int(np.prod(grid))
    to_cells = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward")
    to_momenta = make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="forward")

    def local(fields, inner, outer, waves, spheres):
        n = inner.shape[1]
        # Four functions on the grid of every k, and the work space of their transforms.
        few = tile_units(16.0 * 7 * n_k * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def on_lattice(c, tables, plan):
            """Bloch functions ``(k, point, G)`` on the grid points of all cells of the supercell."""
            index, phase, place = tables
            u = plan.compact_to_rbox(plan.scatter_to_compact(c, index, compact_index=True),
                                     norm="forward").reshape(*c.shape[:2], n_r) * phase[:, None]
            whole = u if len(place) == n_k == 1 else jnp.zeros(
                (n_k, c.shape[1], n_r), u.dtype).at[place].set(u)
            return to_cells(whole)

        def back(psi):
            index, phase, place = spheres
            u = to_momenta(psi)[place] * jnp.conj(phase)[:, None]
            box = orbital_plan.rbox_to_compact(u.reshape(*u.shape[:2], *grid), norm="forward")
            return orbital_plan.gather_from_compact(box, index, compact_index=True)

        def cut(x):
            x = jnp.pad(x, ((0, 0), (0, -n % few), (0, 0)))
            return jnp.moveaxis(x.reshape(x.shape[0], -1, few, x.shape[2]), 1, 0)

        def one(args):
            a = on_lattice(args[0], waves, field_plan)
            return (back(on_lattice(args[1], spheres, orbital_plan) * a),
                    back(on_lattice(args[2], spheres, orbital_plan) * jnp.conj(a)))
        out = lax.map(one, tuple(map(cut, (fields, inner, outer))))
        return tuple(jnp.moveaxis(x, 0, 1).reshape(x.shape[1], -1, x.shape[3])[:, :n] for x in out)
    return _compiled(mesh, local, (ROWS, ROWS, ROWS, REP, REP), (ROWS, ROWS))


class Convolution:
    """``T_k(r) = sum_q V_(k-q)(r) A_q(r)`` and ``Y_k(r) = sum_q G_(k+q)(r) A_q(r)^*``.

    ``A`` ``(n_q, mu, n_G)`` are potentials, one per interpolation point and q; ``V`` and ``G``
    ``(n_k, mu, n_G)`` orbital sums with that point as second argument.  ``T`` and ``Y`` come back on
    the spheres of the orbitals.  The q may be a part of the grid.
    """

    def __init__(self, spheres: Spheres, q_crys, q_g, q_live, mesh):
        from scipy.fft import next_fast_len
        q_g = np.where(q_live[..., None], q_g, 0)
        # The smallest box whose products alias only outside the spheres of the orbitals.
        reach = 2 * np.abs(spheres.g).max(axis=(0, 1)) + np.abs(q_g).max(axis=(0, 1)) + 1
        grid = tuple(next_fast_len(int(n)) for n in reach)
        r = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1).reshape(-1, 3)
        put = partial(everywhere, mesh=mesh)

        def tables(k, g, live):
            plan = SphereBoxPlan.from_gvecs_3d(g, grid, mask=live)
            flat = np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(grid), -1, 0)), grid)
            index = plan.compact_box_index_np(np.where(live, flat, len(r) + np.arange(g.shape[1])))
            return plan, tuple(map(put, (index, np.exp(2j * np.pi * (np.asarray(k, float) @ r.T)),
                                         grid_place(k, spheres.kgrid).astype(np.int32))))
        orbital_plan, self.spheres = tables(spheres.k_crys, spheres.g, spheres.live)
        field_plan, self.waves = tables(q_crys, q_g, q_live)
        self.program = _convolution_program(mesh, orbital_plan, field_plan, spheres.kgrid)

    def __call__(self, fields, inner, outer) -> tuple:
        """``(T, Y)`` from ``A, V, G``."""
        return self.program(fields, inner, outer, self.waves, self.spheres)
