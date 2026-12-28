"""Functions as rows of plane-wave coefficients, split over all ranks.

A stack ``(k, n, n_G)`` holds ``n`` functions per k: bands, or one function per interpolation point.
Its rows ``n`` are split over the whole mesh.  A matrix between two such sets is a face
``(k, 'x', 'y')``.  The forces need three operations:

* :func:`combine`     ``out_m = sum_n A[m, n] x_n``                (one GEMM);
* :func:`overlaps`    ``A[m, n] = <x_m | y_n>``                    (one GEMM);
* :class:`Convolution` products on the FFT grid summed over k, without communication.

**Spinors.**  The two components of an orbital stand one after the other in its row, so ``n_G`` counts both.  Its values
at the points run over (point, component), the component fastest: two columns, or two functions, belong to a point.
Fields and matrices between points have no spin.

No rank holds more rows than its own, apart from the chunk of plane waves a product works on.

**Real functions.**  Where every k and q equals its opposite, as in a large cell at Gamma, the fields and all sums over
orbitals are real functions of r.  Their rows are LorraX's real ones (:func:`gw.band_tail_fields.real_rows`): half
the memory, a quarter of the work in a product, and two of them share a transform.  :func:`split` turns complex rows
into real ones of their real and imaginary parts in turn, :func:`join` puts them back together.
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
    _apply_face_to_wave_rows, _compiled, _from_real_rows, _mirrored, _padded, _pair_real, _unpair, _wave_chunks)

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
        width, starts = _wave_chunks(n_g, float(rows.dtype.itemsize) * (p * n + matrix.shape[1]))

        def one(args):                                              # the work space of one k at a time
            a, x = args
            return _apply_face_to_wave_rows(jnp.conj(a) if conj else a, _padded(x, width), starts, width, p)[:, :n_g]
        return lax.map(one, (matrix, rows))
    return _compiled(mesh, local, (FACE, ROWS), ROWS)


def combine(matrix, rows, mesh, *, conj: bool = False):
    """``out[k, m] = sum_n A[k, m, n] rows[k, n]``, ``A`` = ``matrix`` or its conjugate."""
    return _combine_program(mesh, conj)(matrix, rows)


@lru_cache(maxsize=8)
def _interleave_program(mesh, count: int):
    return _compiled(mesh, lambda *a: jnp.stack(a, axis=2).reshape(len(a[0]), -1, a[0].shape[2]), (FACE,) * count, FACE)


@lru_cache(maxsize=8)
def _separate_program(mesh, count: int):
    def local(rows):
        rows = rows.reshape(len(rows), -1, count, rows.shape[2])
        return tuple(rows[:, :, i] for i in range(count))
    return _compiled(mesh, local, (ROWS,), (ROWS,) * count)


def combine_all(matrices, rows, mesh, *, conj: bool = False) -> list:
    """:func:`combine` of several matrices with the same rows, which are sent around once."""
    n = len(matrices)
    if n == 1:
        return [combine(matrices[0], rows, mesh, conj=conj)]
    return list(_separate_program(mesh, n)(combine(_interleave_program(mesh, n)(*matrices), rows, mesh, conj=conj)))


@lru_cache(maxsize=2)
def _split_program(mesh):
    return _compiled(mesh, lambda x, partner: jax.vmap(_unpair)(x, partner), (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _join_program(mesh):
    return _compiled(mesh, lambda x, partner: jax.vmap(_pair_real)(x, partner), (ROWS, REP), ROWS)


def split(rows, partner, mesh):
    """Real rows ``(k, 2 n, n_G)``: real and imaginary part of every function in turn; ``partner`` of the spheres."""
    return _split_program(mesh)(rows, partner)


def join(rows, partner, mesh):
    """The complex functions of :func:`split`."""
    return _join_program(mesh)(rows, partner)


@lru_cache(maxsize=2)
def _complex_program(mesh):
    return _compiled(mesh, _from_real_rows, (ROWS, REP), ROWS)


def complex_rows(rows, partner, mesh):
    """Coefficients of real functions from their real rows."""
    return _complex_program(mesh)(rows, partner)


@lru_cache(maxsize=4)
def _parts_program(mesh, axis: int):
    def local(a):
        both = jnp.stack([a.real, a.imag], axis=axis + 1)
        return both.reshape(*a.shape[:axis], -1, *a.shape[axis + 1:])
    return _compiled(mesh, local, (FACE,), FACE)


def parts(matrix, axis: int, mesh):
    """A complex face as a real one, real and imaginary part of every row (1) or column (2) in turn."""
    return _parts_program(mesh, axis)(matrix)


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


@lru_cache(maxsize=8)
def _piece_program(mesh, count: int):
    return _compiled(mesh, lambda x, start: lax.dynamic_slice_in_dim(x, start, count, axis=1), (ROWS, REP), ROWS)


def piece(rows, start: int, count: int, mesh):
    """Rows ``start .. start + count - 1`` of every rank."""
    if count * int(mesh.size) == rows.shape[1]:
        return rows
    return _piece_program(mesh, count)(rows, everywhere(np.int32(start), mesh))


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
    partner: np.ndarray | None = None   # (n_k, n_G) place of -G - 2k, if every k is its own opposite; not for spinors
    spins: int = 1                      # components of an orbital


@dataclass(frozen=True)
class Orbitals:
    """Bands ``first .. first + count - 1`` of every k, padded to a multiple of the ranks."""

    rows: jax.Array                     # (n_k, n, n_G), n_G of all components
    points: jax.Array                   # (n_k, n, mu): values at the interpolation points, components fastest
    energy: np.ndarray                  # (n_k, n) Ry from the top of the valence bands
    first: int
    count: int
    split: jax.Array | None = None      # (n_k, 2 n, n_G) real rows, if every k is its own opposite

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


def partners(k_crys, g, live, grid) -> np.ndarray | None:
    """The place of ``-G - 2k`` in every sphere, pads their own; None unless every k is its own opposite."""
    from common.gvec_fft_box import gvec_inversion_partner
    twice = np.rint(2.0 * np.asarray(k_crys)).astype(np.int64)
    if np.abs(2.0 * np.asarray(k_crys) - twice).max() > 1.0e-9:
        return None
    out = np.tile(np.arange(g.shape[1], dtype=np.int32), (len(g), 1))
    for place, g_k, on, shift in zip(out, g, live, twice):
        on = np.flatnonzero(on)
        place[on] = on[gvec_inversion_partner(g_k[on], grid, require_complete=True, shift=shift)]
    return out


def read_spheres(wfn, meta) -> Spheres:
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    k, g = np.asarray(wfn.kvecs(k="full_bz"), float), np.asarray(wfn.gvecs(k="full_bz"))
    live = np.arange(g.shape[1])[None] < np.asarray(wfn.ngk_valid(k="full_bz"))[:, None]
    grid, g, spins = tuple(int(n) for n in meta.fft_grid), np.where(live[..., None], g, 0), int(wfn.nspinor)
    return Spheres(grid, kgrid, k, grid_place(k, kgrid), g, live,
                   partners(k, g, live, grid) if spins == 1 else None, spins)


@lru_cache(maxsize=2)
def _points_program(mesh, plan, lattice, spins: int):
    """Values at the interpolation points as a face, from rows of coefficients."""
    from lxkit import all_to_all
    from runtime.tiles import tile_units

    def local(rows, index, k_crys, points, mask):
        n_k, n, n_g = len(rows), rows.shape[1] * spins, index.shape[1]
        few = tile_units(16.0 * 3 * plan.full_size, n, balanced=True)

        def at_k(args):
            c, ix, k = args
            c = jnp.pad(c.reshape(n, n_g), ((0, -n % few), (0, 0))).reshape(-1, few, n_g)
            return lax.map(lambda x: plan.to_points(x, ix, r_mu=points, lattice=lattice, kvecs_frac=k,
                                                    compact_index=True), c).reshape(-1, len(points))[:n]
        out = (lax.map(at_k, (rows, index, k_crys)) * mask).reshape(n_k, -1, spins, len(points))
        return all_to_all(jnp.swapaxes(out, 2, 3).reshape(n_k, -1, len(points) * spins), "y", split_axis=2,
                          concat_axis=1, tiled=True)
    return _compiled(mesh, local, (ROWS, REP, REP, REP, REP), FACE)


def at_points(rows, spheres: Spheres, meta, mesh):
    """Rows of coefficients at the interpolation points, a face.

    Normalized on the grid, as the orbitals the interpolation vectors were fitted to.
    """
    basis, plan = meta.mu_basis, SphereBoxPlan.from_gvecs_3d(spheres.g, spheres.grid, mask=spheres.live)
    flat = np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(spheres.grid), -1, 0)), spheres.grid)
    index = plan.compact_box_index_np(np.where(
        spheres.live, flat, plan.full_size + np.arange(flat.shape[1])))
    program = _points_program(mesh, plan, tuple(int(n) for n in basis.lattice), spheres.spins)
    return program(rows, *(everywhere(a, mesh) for a in (
        index, spheres.k_crys, np.asarray(basis.packed_indices, np.int32), np.asarray(basis.active_mask, float))))


@lru_cache(maxsize=4)
def _from_points_program(mesh, plan, lattice, spins: int, scale: float):
    """Adjoint of :func:`_points_program`: ``(n_k, n_b, n_mu * spins)`` -> ``(n_k, n_b, spins * n_G)``."""
    from runtime.tiles import tile_units

    def local(values, index, k_crys, points):
        n_k, n_b = values.shape[0], values.shape[1]
        n, n_mu, n_g = n_b * spins, len(points), index.shape[1]
        few = tile_units(16.0 * 3 * plan.full_size, n, balanced=True)
        vals = jnp.swapaxes(values.reshape(n_k, n_b, n_mu, spins), 2, 3).reshape(n_k, n, n_mu)

        def at_k(args):
            v, ix, k = args
            v = jnp.pad(v, ((0, -n % few), (0, 0))).reshape(-1, few, n_mu)
            out = lax.map(
                lambda x: plan.from_points(x, ix, r_mu=points, lattice=lattice, kvecs_frac=k,
                                           norm="forward", compact_index=True),
                v,
            ).reshape(-1, n_g)[:n]
            return out * scale

        return lax.map(at_k, (vals, index, k_crys)).reshape(n_k, n_b, spins * n_g)

    return _compiled(mesh, local, (ROWS, REP, REP, REP), ROWS)


def from_points(values, spheres: Spheres, points_idx, lattice, mesh):
    """Rows ``open_n(G) = N_r^(-1/2) sum_mu exp(-2 pi i (k + G) . r_mu) values_n(mu)``."""
    pts = np.asarray(points_idx, np.int32)
    lat_t = tuple(int(n) for n in lattice)
    spins = int(values.shape[2]) // len(pts)
    box = spheres.grid
    if lat_t != spheres.grid and np.any(spheres.live):
        max_g = np.max(np.abs(spheres.g[spheres.live]), axis=0)
        box = tuple(max(int(n), 2 * int(m) + 2) for n, m in zip(spheres.grid, max_g))
    plan = SphereBoxPlan.from_gvecs_3d(spheres.g, box, mask=spheres.live)
    flat = np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(box), -1, 0)), box)
    index = plan.compact_box_index_np(np.where(
        spheres.live, flat, plan.full_size + np.arange(flat.shape[1])))
    scale = 1.0 / np.sqrt(np.prod(spheres.grid))
    program = _from_points_program(mesh, plan, lat_t, spins, scale)
    return program(values, *(everywhere(a, mesh) for a in (index, spheres.k_crys, pts)))


def load_orbitals(wfn, spheres: Spheres, energy, bands: tuple, meta, mesh) -> Orbitals:
    """Bands ``bands[0] .. bands[1] - 1`` of every k; each rank reads its own rows."""
    from common.collectives import process_rank, put_local_device_shards
    first, count = int(bands[0]), int(bands[1]) - int(bands[0])
    ranks, rank = int(mesh.size), int(process_rank())
    size = -(-count // ranks)
    lo, hi = (min(r * size, count) for r in (rank, rank + 1))
    own = np.zeros((len(spheres.k_crys), size, spheres.spins * spheres.g.shape[1]), np.complex128)
    if hi > lo:
        own[:, :hi - lo] = np.asarray(wfn.load_process_local(
            bands=(first + lo, first + hi), k="full_bz", as_numpy=True)).reshape(len(own), hi - lo, -1)
    rows = put_local_device_shards((len(own), size * ranks, own.shape[2]),
                                   NamedSharding(mesh, ROWS),
                                   [(mesh.local_devices[0], jnp.asarray(own))])
    last = first + np.minimum(np.arange(size * ranks), count - 1)
    return Orbitals(rows, at_points(rows, spheres, meta, mesh), np.asarray(energy, float)[:, last], first, count,
                    None if spheres.partner is None else split(rows, everywhere(spheres.partner, mesh), mesh))


# ---------------------------------------------------------------------------
# Products on the grid, summed over k
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _convolution_program(mesh, orbital_plan, field_plan, kgrid, spins: int, table: tuple, real: bool):
    """``real``: all rows are real ones, and points in pairs are real and imaginary part of one function."""
    from common.fft_helpers import make_local_kfft_klead
    from runtime.tiles import static_cap_bytes, tile_units
    grid, n_k = orbital_plan.fft_grid, int(np.prod(kgrid))
    n_r = int(np.prod(grid))
    to_cells = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward")
    to_momenta = make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="forward")
    pairs = spins**2                                                # functions per point: its component times theirs

    def local(fields, inner, outer, waves, spheres):
        n, many = fields[0].shape[1], 2 if real else 1
        # The functions on the grid of every k, one result, and the work space of the transforms.
        each = 16.0 * (2 * (len(fields) + pairs * (len(inner) + len(outer))) + pairs) * n_k * n_r
        few = many * tile_units(each, -(-n // many), balanced=True, cap_bytes=static_cap_bytes(0.1))

        def on_lattice(c, tables, plan):
            """Bloch functions ``(k, point, G)`` on the grid points of all cells of the supercell."""
            index, phase, place, partner = tables
            c = c.reshape(len(c), -1, index.shape[1])
            c = jax.vmap(_pair_real)(c, partner) if real else c
            u = plan.compact_to_rbox(plan.scatter_to_compact(c, index, compact_index=True),
                                     norm="forward").reshape(*c.shape[:2], n_r) * phase[:, None]
            whole = u if len(place) == n_k == 1 else jnp.zeros(
                (n_k, c.shape[1], n_r), u.dtype).at[place].set(u)
            return to_cells(whole)

        def back(psi):
            index, phase, place, partner = spheres
            u = to_momenta(psi)[place] * jnp.conj(phase)[:, None]
            box = orbital_plan.rbox_to_compact(u.reshape(*u.shape[:2], *grid), norm="forward")
            c = orbital_plan.gather_from_compact(box, index, compact_index=True)
            return (jax.vmap(_unpair)(c, partner) if real else c).reshape(len(c), few, -1)

        def times(psi, a, conj):
            if real:
                return lax.complex(psi.real * a.real, psi.imag * a.imag)
            return (psi.reshape(len(psi), -1, pairs, n_r) * (jnp.conj(a) if conj else a)[:, :, None]).reshape(psi.shape)

        def cut(x):                                                 # all functions of a few points
            x = jnp.pad(x.reshape(len(x), n, -1), ((0, 0), (0, -n % few), (0, 0)))
            return jnp.moveaxis(x.reshape(x.shape[0], -1, few, x.shape[2]), 1, 0)

        def one(args):
            a = [on_lattice(x, waves, field_plan) for x in args[0]]
            v, g = ([on_lattice(x, spheres, orbital_plan) for x in xs] for xs in args[1:])
            return ([back(sum(w * times(v[i], a[c], False) for c, i, to, w in table if to == j))
                     for j in range(len(g))],
                    [back(sum(w * times(g[j], a[c], True) for c, to, j, w in table if to == i))
                     for i in range(len(v))])
        out = lax.map(one, jax.tree.map(cut, (fields, inner, outer)))
        return jax.tree.map(lambda x: jnp.moveaxis(x, 0, 1).reshape(x.shape[1], -1, x.shape[3])[:, :n].reshape(
            x.shape[1], n * spins, -1), out)
    return _compiled(mesh, local, (ROWS, ROWS, ROWS, REP, REP), (ROWS, ROWS))


class Convolution:
    """``T_k(r) = sum_q V_(k-q)(r) A_q(r)`` and ``Y_k(r) = sum_q G_(k+q)(r) A_q(r)^*``, summed over terms.

    ``A`` ``(n_q, mu, n_G)`` are potentials, one per interpolation point and q; ``V`` and ``G``
    ``(n_k, mu, n_G)`` orbital sums with that point as second argument, for spinors with its component, and the field
    multiplies all components alike.  ``T`` and ``Y`` come back on the spheres of the orbitals.  The q may be a part of
    the grid.  Real rows in give real rows back.
    A term ``(c, i, j, w)`` adds ``w V_i A_c`` to ``T_j`` and ``w G_j A_c^*`` to ``Y_i``.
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
            partner = partners(k, g, live, grid) if spheres.partner is not None else np.zeros(1, np.int32)
            return plan, tuple(map(put, (index, np.exp(2j * np.pi * (np.asarray(k, float) @ r.T)),
                                         grid_place(k, spheres.kgrid).astype(np.int32), partner)))
        self.grid = grid
        orbital_plan, self.spheres = tables(spheres.k_crys, spheres.g, spheres.live)
        field_plan, self.waves = tables(q_crys, q_g, q_live)
        self.program = partial(_convolution_program, mesh, orbital_plan, field_plan, spheres.kgrid, spheres.spins)

    def __call__(self, fields, inner, outer, table) -> tuple:
        """The lists ``(T, Y)`` from those of ``A, V, G``."""
        real = not jnp.iscomplexobj(fields[0])
        return self.program(table, real)(fields, inner, outer, self.waves, self.spheres)
