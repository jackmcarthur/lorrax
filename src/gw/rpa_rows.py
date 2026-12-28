"""Functions given by plane-wave rows that are split over all ranks, and what the RPA forces do with them.

A stack ``(k, n, n_G)`` of ``n`` functions per k (orbitals, or one function per interpolation point)
has its rows ``n`` split over the whole mesh, ``P(None, ('x', 'y'), None)``.  Matrices between two
such sets are faces ``P(None, 'x', 'y')``.  Three operations are enough:

* :func:`combine`: ``out_m = sum_n A[m, n] x_n``;
* :func:`overlaps`: ``A[m, n] = <x_m | y_n>``;
* :func:`sandwich`: products on the FFT grid and the convolution over the k grid, for every
  interpolation point on its own, without communication.

Nothing is stored for pairs (k, q), and no rank holds more rows than its share, except for the
chunk of plane waves a product works on.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from .band_tail_fields import _BY_ROW, _FACE, _compiled, _padded, _wave_chunks

_REP = P()


# ---------------------------------------------------------------------------
# Products with matrices
# ---------------------------------------------------------------------------

def _block(rows, p: int):
    """Rows ``(n, k, w)`` of this rank to all rows of block ``x``."""
    del p
    return lax.all_gather(rows, "y", axis=0, tiled=True)


def _mirrored_block(rows, p: int):
    """... to all rows of block ``y``."""
    from common.collectives import to_transpose_partner
    return to_transpose_partner(_block(rows, p), p)


@lru_cache(maxsize=8)
def _combine_program(mesh, conj: bool):
    from lxkit import ordered_psum_scatter
    p = int(mesh.shape["x"])

    def local(matrix, rows):
        a = jnp.conj(matrix) if conj else matrix                    # (k, m / p, n / p)
        n_k, n, n_g = rows.shape
        width, starts = _wave_chunks(n_g, 16.0 * n_k * (p * n + a.shape[1]))
        x = _padded(rows, width)

        def one(_, start):
            c = jnp.moveaxis(lax.dynamic_slice_in_dim(x, start, width, axis=2), 1, 0)
            c = jnp.einsum("kmn,nkw->mkw", a, _mirrored_block(c, p))
            return None, ordered_psum_scatter(c, "y", scatter_dimension=0, tiled=True)
        _, out = lax.scan(one, None, starts)                        # (chunk, m, k, w)
        out = jnp.moveaxis(out, 0, 2)
        return jnp.moveaxis(out.reshape(*out.shape[:2], -1)[..., :n_g], 0, 1)
    return _compiled(mesh, local, (_FACE, _BY_ROW), _BY_ROW)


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
        left, right = _padded(left, width), _padded(right, width)

        def add(total, start):
            a, b = (jnp.moveaxis(lax.dynamic_slice_in_dim(t, start, width, axis=2), 1, 0)
                    for t in (left, right))
            return total + jnp.einsum("mkw,nkw->kmn", jnp.conj(_block(a, p)),
                                      _mirrored_block(b, p)), None
        out, _ = lax.scan(add, jnp.zeros((n_k, p * n_l, p * n_r), left.dtype), starts)
        return out
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW), _FACE)


def overlaps(left, right, mesh):
    """``A[k, m, n] = <left_m | right_n>``."""
    return _overlap_program(mesh)(left, right)


@lru_cache(maxsize=2)
def _row_product_program(mesh):
    def local(a, b):
        own = jnp.sum(a.real * b.real + a.imag * b.imag, axis=2).T
        return lax.all_gather(own, ("x", "y"), axis=0, tiled=True).T
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW), _REP)


def row_products(left, right, mesh) -> np.ndarray:
    """``Re <left_n|right_n>`` ``(k, n)``, on the host of every rank."""
    return np.asarray(_row_product_program(mesh)(left, right).addressable_data(0))


# ---------------------------------------------------------------------------
# Orbitals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Orbitals:
    """The lowest ``n`` bands of every k of the full zone."""

    rows: jax.Array                     # (n_k, n padded, n_G)
    points: jax.Array                   # (n_k, n padded, mu): values at the interpolation points
    energy: np.ndarray                  # (n_k, n padded) Ry; padding repeats the last band
    live: np.ndarray                    # (n padded,) bool

    @property
    def count(self) -> int:
        return int(self.live.sum())


@dataclass(frozen=True)
class Spheres:
    """Plane waves of the orbitals on the FFT box of the density."""

    grid: tuple
    kgrid: tuple
    k_crys: np.ndarray                  # (n_k, 3), as the coefficients need it
    place: np.ndarray                   # (n_k,) flat position on the k grid
    index: np.ndarray                   # (n_k, n_G) flat cells of the box; pads outside
    g: np.ndarray                       # (n_k, n_G, 3); pads zero
    live: np.ndarray                    # (n_k, n_G)


def read_spheres(wfn, meta) -> Spheres:
    grid = tuple(int(n) for n in meta.fft_grid)
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    k = np.asarray(wfn.kvecs(k="full_bz"), float)
    index = np.asarray(wfn.box_index(k="full_bz"), np.int32)
    live = np.arange(index.shape[1])[None] < np.asarray(wfn.ngk_valid(k="full_bz"))[:, None]
    return Spheres(grid, kgrid, k, grid_place(k, kgrid), index,
                   np.where(live[..., None], np.asarray(wfn.gvecs(k="full_bz")), 0), live)


def grid_place(k_crys, kgrid) -> np.ndarray:
    """Flat position of crystal momenta on the (Gamma-centred) k grid."""
    n = np.asarray(kgrid)
    m = np.rint(np.asarray(k_crys) * n).astype(int)
    if np.abs(np.asarray(k_crys) * n - m).max() > 1.0e-6:
        raise ValueError(
            "GATE rpa_kgrid: got: a shifted k grid; want: one that contains Gamma; why: the "
            "convolution over k needs k + q on the grid; fix: use an unshifted grid.")
    return np.ravel_multi_index(tuple((m % n).T), tuple(kgrid))


@lru_cache(maxsize=4)
def _points_program(mesh):
    """Values at the interpolation points as a face, from rows of coefficients."""
    from lxkit import all_to_all
    from runtime.tiles import tile_units

    def local(rows, g, k_crys, points, scale):
        n_k, n, n_g = rows.shape
        few = tile_units(32.0 * n_g, len(points), balanced=True)
        r = jnp.pad(points, ((0, -len(points) % few), (0, 0))).reshape(-1, few, 3)

        def at_k(args):
            c, g_k, k = args
            momentum = (g_k + k).astype(jnp.float64)
            out = lax.map(lambda x: c @ jnp.exp(2j * jnp.pi * (momentum @ x.T)), r)
            return jnp.moveaxis(out, 0, 1).reshape(n, -1)[:, :len(points)]
        out = lax.map(at_k, (rows, g, k_crys)) * scale
        return all_to_all(out, "y", split_axis=2, concat_axis=1, tiled=True)
    return _compiled(mesh, local, (_BY_ROW, _REP, _REP, _REP, _REP), _FACE)


def _everywhere(a, mesh):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.ascontiguousarray(a), NamedSharding(mesh, _REP))


def load_orbitals(wfn, spheres: Spheres, energy, count: int, meta, mesh, *, scale: float) -> Orbitals:
    """Bands ``0 .. count - 1`` of every k; each rank reads its own rows.

    ``scale`` turns the values of orbitals with ``mean |psi|^2 = 1`` into those the interpolation
    vectors were fitted with.
    """
    from common.collectives import process_rank, put_local_device_shards
    if int(wfn.nspinor) != 1:
        raise ValueError(
            "GATE rpa_forces_spinor: got: two-component orbitals; want: scalar ones; why: products "
            "on the grid carry no spin index yet; fix: run the forces without spin-orbit coupling.")
    ranks, rank = int(mesh.size), int(process_rank())
    n = -(-count // ranks) * ranks
    own = range(rank * n // ranks, (rank + 1) * n // ranks)
    shape = (len(spheres.k_crys), len(own), spheres.index.shape[1])
    rows, lo, hi = np.zeros(shape, np.complex128), min(own.start, count), min(own.stop, count)
    if hi > lo:
        got = np.asarray(wfn.load_process_local(bands=(lo, hi), k="full_bz", as_numpy=True))
        rows[:, :hi - lo] = got[:, :, 0]
    rows = put_local_device_shards((shape[0], n, shape[2]), NamedSharding(mesh, _BY_ROW),
                                   [(mesh.local_devices[0], jnp.asarray(rows))])
    basis = meta.mu_basis
    points = np.asarray(basis.packed_indices, float) / np.asarray(basis.lattice, float)
    values = _points_program(mesh)(
        rows, *(_everywhere(a, mesh) for a in (
            spheres.g, spheres.k_crys, points, scale * np.asarray(basis.active_mask, float))))
    pad = np.minimum(np.arange(n), count - 1)
    return Orbitals(rows, values, np.asarray(energy)[:, pad], np.arange(n) < count)


# ---------------------------------------------------------------------------
# Products on the grid, convolution over k
# ---------------------------------------------------------------------------

def _k_axes(kgrid, x, forward: bool):
    """Discrete transform over the leading flat k axis; ``forward`` carries ``1 / N_k``."""
    if int(np.prod(kgrid)) == 1:
        return x
    y = x.reshape(*kgrid, -1)
    y = (jnp.fft.fftn if forward else jnp.fft.ifftn)(y, axes=(0, 1, 2), norm="forward")
    return y.reshape(x.shape)


@lru_cache(maxsize=12)
def _sandwich_program(mesh, plan, kgrid, kind: str):
    """``kind``: "both" ``(T, Y)`` from ``A, V, G``; "inner" ``T`` from ``A, V``; "pair" ``Z`` from ``V, G``."""
    from runtime.tiles import static_cap_bytes, tile_units
    n_r, n_grid = int(np.prod(plan.fft_grid)), int(np.prod(kgrid))

    def local(operands, waves, spheres):
        n = operands[0].shape[1]
        # Up to four functions on the grid of every k, and the work space of their transforms.
        few = tile_units(16.0 * 7 * n_grid * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def on_lattice(c, tables):
            """Bloch functions ``(k, point, G)`` on the grid points of all cells of the supercell."""
            index, phase, place = tables
            u = plan.compact_to_rbox(plan.scatter_to_compact(c, index, compact_index=True),
                                     norm="forward").reshape(*c.shape[:2], n_r)
            psi = jnp.zeros((n_grid, c.shape[1], n_r), c.dtype).at[place].set(u * phase[:, None])
            return _k_axes(kgrid, psi, False)

        def back(psi, tables):
            index, phase, place = tables
            u = _k_axes(kgrid, psi, True)[place] * jnp.conj(phase)[:, None]
            box = plan.rbox_to_compact(u.reshape(*u.shape[:2], *plan.fft_grid), norm="forward")
            return plan.gather_from_compact(box, index, compact_index=True)

        def cut(x):
            x = jnp.pad(x, ((0, 0), (0, -n % few), (0, 0)))
            return jnp.moveaxis(x.reshape(x.shape[0], -1, few, x.shape[2]), 1, 0)

        def one(args):
            if kind == "pair":
                v, g = (on_lattice(x, spheres) for x in args)
                return (back(g * jnp.conj(v), waves),)
            a, v = on_lattice(args[0], waves), on_lattice(args[1], spheres)
            t = back(v * a, spheres)
            if kind == "inner":
                return (t,)
            return t, back(on_lattice(args[2], spheres) * jnp.conj(a), spheres)
        out = lax.map(one, tuple(map(cut, operands)))
        return tuple(jnp.moveaxis(x, 0, 1).reshape(x.shape[1], -1, x.shape[3])[:, :n] for x in out)
    count = 3 if kind == "both" else 2
    return _compiled(mesh, local, ((_BY_ROW,) * count, _REP, _REP),
                     (_BY_ROW,) * (2 if kind == "both" else 1))


class Sandwich:
    """``T_k(r) = sum_q V_(k-q)(r) A_q(r)`` and ``Y_k(r) = sum_q G_(k+q)(r) A_q(r)^*``.

    ``A`` ``(n_q, mu, n_G)`` are fields, one function per interpolation point and q; ``V`` and
    ``G`` ``(n_k, mu, n_G)`` orbital sums with the point as second argument.  ``T`` and ``Y`` are
    returned on the spheres of the orbitals.  The q may be a part of the grid.
    """

    def __init__(self, spheres: Spheres, q_crys, q_g, q_live, q_place, mesh):
        from scipy.fft import next_fast_len

        from common.fft_helpers import SphereBoxPlan
        q_g = np.where(q_live[..., None], q_g, 0)
        # The smallest box whose products alias only outside the spheres of the orbitals.
        reach = 2 * np.abs(spheres.g).max(axis=(0, 1)) + np.abs(q_g).max(axis=(0, 1)) + 1
        grid = tuple(next_fast_len(int(n)) for n in reach)
        self.mesh, self.plan, self.kgrid = mesh, SphereBoxPlan.full(grid), spheres.kgrid
        axes = [np.arange(n) / n for n in grid]
        r = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

        def cells(g, live):
            flat = np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(grid), -1, 0)), grid)
            return np.where(live, flat, len(r) + np.arange(g.shape[1])[None]).astype(np.int32)

        def phases(k):
            return np.exp(2j * np.pi * (np.asarray(k, float) @ r.T))
        put = partial(_everywhere, mesh=mesh)
        self.waves = tuple(map(put, (cells(q_g, q_live), phases(q_crys),
                                     np.asarray(q_place, np.int32))))
        self.spheres = tuple(map(put, (cells(spheres.g, spheres.live), phases(spheres.k_crys),
                                       np.asarray(spheres.place, np.int32))))

    def _program(self, kind: str, *operands):
        return _sandwich_program(self.mesh, self.plan, self.kgrid, kind)(
            operands, self.waves, self.spheres)

    def __call__(self, field, inner, outer) -> tuple:
        """``(T, Y)`` from ``A, V, G``."""
        return self._program("both", field, inner, outer)

    def inner(self, field, inner):
        """``T`` alone."""
        return self._program("inner", field, inner)[0]

    def pair(self, inner, outer):
        """``Z_q(r) = (1/N_k) sum_k G_(k+q)(r) V_k(r)^*`` on the spheres of the fields, ``(n_q, mu, n_G)``."""
        return self._program("pair", inner, outer)[0] * (1.0 / int(np.prod(self.kgrid)))


# ---------------------------------------------------------------------------
# The Hamiltonian on rows
# ---------------------------------------------------------------------------

def _transforms(grid):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def to_grid(c, index):
        return full.compact_to_rbox(full.scatter_to_compact(c, index, compact_index=True),
                                    norm="forward").reshape(*c.shape[:-1], n_r)

    def to_sphere(u, index):
        box = full.rbox_to_compact(u.reshape(*u.shape[:-1], *grid), norm="forward")
        return full.gather_from_compact(box, index, compact_index=True)
    return to_grid, to_sphere


@lru_cache(maxsize=4)
def _hamiltonian_program(mesh, grid):
    from runtime.tiles import static_cap_bytes, tile_units

    from .band_tail_moments import nonlocal_action
    to_grid, to_sphere = _transforms(grid)
    n_r = int(np.prod(grid))

    def local(rows, index, kinetic, k_crys, ham, origin):
        n = rows.shape[1]
        few = tile_units(16.0 * 5 * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def one(args):
            c, ix, t, k = args

            def some(c):
                u = to_grid(c, ix)
                v = ham.v_loc.reshape(-1) * u
                if ham.projectors is not None:
                    v = v + nonlocal_action(u[:, None], k, ham.projectors)[:, 0]
                return (t - origin)[None] * c + to_sphere(v, ix)
            c = jnp.pad(c, ((0, -n % few), (0, 0))).reshape(-1, few, c.shape[1])
            return lax.map(some, c).reshape(-1, c.shape[2])[:n]
        return lax.map(one, (rows, index, kinetic, k_crys))
    return _compiled(mesh, local, (_BY_ROW, *([_REP] * 5)), _BY_ROW)


class Hamiltonian:
    """``H - origin`` of the ground state on rows, inside the spheres of the orbitals."""

    def __init__(self, ham, spheres: Spheres, mesh):
        put = partial(_everywhere, mesh=mesh)

        def here(a):
            return np.asarray(a.addressable_data(0) if isinstance(a, jax.Array) else a)
        momentum = (spheres.g + spheres.k_crys[:, None]) @ here(ham.cart)
        self.mesh, self.grid = mesh, spheres.grid
        self.kinetic_host = np.sum(momentum**2, axis=2)
        self.index, self.k_crys, self.kinetic = map(put, (
            spheres.index, spheres.k_crys, self.kinetic_host))
        self.ham = jax.tree.map(lambda a: put(here(a)), ham)

    def __call__(self, rows, origin: float):
        return _hamiltonian_program(self.mesh, self.grid)(
            rows, self.index, self.kinetic, self.k_crys, self.ham,
            _everywhere(np.float64(origin), self.mesh))


# ---------------------------------------------------------------------------
# First-order rotations among bands
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _rotation_program(mesh):
    def local(total, operator, energy, weight, slope):
        rows, cols = (lax.axis_index(s) * n + jnp.arange(n)
                      for s, n in zip(("x", "y"), operator.shape[1:]))
        d = energy[:, rows][:, :, None] - energy[:, cols][:, None, :]
        dw = weight[:, rows][:, :, None] - weight[:, cols][:, None, :]
        mean = 0.5 * (slope[:, rows][:, :, None] + slope[:, cols][:, None, :])
        near = jnp.abs(d) < 1.0e-4
        return total + operator * jnp.where(near, mean, dw / jnp.where(near, 1.0, d))
    return _compiled(mesh, local, (_FACE, _FACE, _REP, _REP, _REP), _FACE, donate_argnums=(0,))


def add_rotation(total, operator, energy, weight, slope, mesh):
    """``total += O[m, n] (w_m - w_n) / (E_m - E_n)``, the slope of ``w`` where energies agree.

    ``sum_n w(E_n) <n|O|n>`` changes with the Hamiltonian by ``sum_mn`` of this times
    ``<n|dH|m>``, as long as the space of the bands stays the same.
    """
    put = partial(_everywhere, mesh=mesh)
    return _rotation_program(mesh)(total, operator, put(energy), put(weight), put(slope))
