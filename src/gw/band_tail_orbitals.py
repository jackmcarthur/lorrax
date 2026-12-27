"""The orbitals of the band tail, split over the ranks.

The tables of :mod:`gw.band_tail_moments` are sums over all needed orbitals of the full
k grid.  No rank holds them all: they are cut into blocks ``(k, bands)`` of one width, rank
``r`` owns blocks ``r, r + P, ...``, reads only those, and keeps them on the host.  Three
sweeps use them: the density, the tables together with the orbitals' values on the atoms'
spheres, and the values of single states at the end.  All blocks have one shape (missing
bands are zero), and every rank makes the same number of steps, so all ranks run the same
programs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from . import band_tail_moments as btm

_RANKS = P(("x", "y"))
_WIDTH = 16                             # bands per block at most


@partial(jax.jit, static_argnames=("grid",))
def _density_step(rho, coeff, index, weights, *, grid):
    from common.fft_helpers import SphereBoxPlan
    full = SphereBoxPlan.full(grid)
    psi = full.compact_to_rbox(full.scatter_to_compact(coeff, index, compact_index=True),
                               norm="forward")
    return rho + jnp.sum(weights[:, None, None, None, None] * (psi.real**2 + psi.imag**2),
                         axis=(0, 1))


@partial(jax.jit, donate_argnums=(0, 1))
def _table_step(theta, spill, coeff, index, k_crys, eps, weights, ham, at):
    """One block into the tables; its ``psi`` and ``(H - eps) psi`` at the points ``at``."""
    g = btm.orbital_functions(coeff, index, k_crys, eps, ham)
    new, spill = btm.add_tables(theta[0], spill, g, weights)
    theta = new[None]
    if at is None:
        return theta, spill, None
    values = jnp.stack([g[0], btm.remainder(g)])[..., at]           # (2, nb, ns, n_at, n_s)
    return theta, spill, jnp.transpose(values, (3, 0, 1, 2, 4))


@jax.jit
def _value_step(pull, coeff, index, k_crys, eps, ham):
    return btm.table_values(pull, btm.orbital_functions(coeff, index, k_crys, eps, ham))


@lru_cache(maxsize=4)
def _to_atom_owners(mesh):
    """``(atom, 2, band, spin, point)``: from split over bands to split over atoms."""
    from lxkit import all_to_all
    return jax.jit(shard_map(
        lambda x: all_to_all(x, ("x", "y"), split_axis=0, concat_axis=2, tiled=True),
        mesh=mesh, in_specs=P(None, None, ("x", "y"), None, None),
        out_specs=P(("x", "y"), None, None, None, None), check_vma=False))


def _global(local, axis: int, mesh):
    """This rank's tile of an array that is split over all ranks along ``axis``."""
    from common.collectives import put_local_device_shards
    shape = list(local.shape)
    shape[axis] *= int(mesh.size)
    spec = P(*(("x", "y") if a == axis else None for a in range(local.ndim)))
    return put_local_device_shards(tuple(shape), NamedSharding(mesh, spec),
                                   [(mesh.local_devices[0], local)])


def _tile(a):
    return np.asarray(a.addressable_shards[0].data)


@dataclass
class OrbitalBlocks:
    """This rank's blocks of the lowest ``n`` orbitals of every k of the full zone.

    ``slot`` runs over ``steps * P * width`` places, step by step and rank by rank;
    ``k_of`` and ``band_of`` name the orbital of each, -1 for the empty ones.
    """

    mesh: object
    grid: tuple
    k_crys: np.ndarray                  # (n_k, 3)
    energy: np.ndarray                  # (n_k, n), Ry
    index: np.ndarray                   # (n_k, n_G) flat box cells, pads outside the box
    width: int
    steps: int
    k_of: np.ndarray
    band_of: np.ndarray
    own: list = field(default_factory=list)      # (k, coeff (width, ns, n_G)) per step

    @property
    def rank(self) -> int:
        from common.collectives import process_rank
        return int(process_rank())

    def own_slots(self, step: int) -> slice:
        lo = (step * int(self.mesh.size) + self.rank) * self.width
        return slice(lo, lo + self.width)

    def per_slot(self, values):
        """``(..., n_k, n)`` numbers of the orbitals in slot order, 0 in empty slots."""
        values = np.asarray(values)
        return np.where(self.band_of >= 0, values[..., self.k_of, self.band_of], 0.0)

    def from_slots(self, values):
        """The inverse of :meth:`per_slot`: ``(..., n_slots)`` to ``(..., n_k, n)``."""
        out = np.zeros((*np.shape(values)[:-1], *self.energy.shape))
        live = self.band_of >= 0
        out[..., self.k_of[live], self.band_of[live]] = np.asarray(values)[..., live]
        return out

    def _blocks(self):
        for step, (k, coeff) in enumerate(self.own):
            yield step, jnp.asarray(coeff), jnp.asarray(self.index[k]), jnp.asarray(self.k_crys[k])

    def density(self, occupations, cell_volume: float, spin_factor: float) -> np.ndarray:
        """``rho(r)`` in e/bohr^3 on the FFT grid, on every rank."""
        weights = self.per_slot(occupations)
        rho = jnp.zeros(self.grid)
        for step, coeff, index, _ in self._blocks():
            rho = _density_step(rho, coeff, index, jnp.asarray(weights[self.own_slots(step)]),
                                grid=self.grid)
        scale = float(spin_factor) / (len(self.k_crys) * float(cell_volume))
        return _summed(rho, self.mesh) * scale

    def tables(self, sets, ham: btm.Hamiltonian, *, n_at_padded: int | None = None):
        """Tables of the orbital sets ``(set, n_k, n)`` and the values on the own atoms.

        Returns ``theta (set, N_LEFT, N_ORB, n_r)`` and ``spill (set,)`` summed over the
        ranks, divided by ``N_k``, and ``u (own atom, 2, slot, ns, n_s)`` on the host: the
        periodic parts of ``psi`` and ``(H - eps) psi`` for the atoms of this rank's share of
        ``n_at_padded`` rows (None: no projectors).
        """
        sets = np.asarray(sets, float) / len(self.k_crys)
        weights, eps = self.per_slot(sets), self.per_slot(self.energy)
        theta = jnp.zeros((1, len(sets), btm.N_LEFT, btm.N_ORB, int(np.prod(self.grid))))
        spill, u = jnp.zeros(len(sets)), None
        at = None if n_at_padded is None else ham.projectors.index
        slots = int(self.mesh.size) * self.width
        for step, coeff, index, k in self._blocks():
            own = self.own_slots(step)
            theta, spill, values = _table_step(
                theta, spill, coeff, index, k, jnp.asarray(eps[own]),
                jnp.asarray(weights[:, own]), ham, at)
            if at is not None:
                pad = int(n_at_padded) - int(values.shape[0])
                values = jnp.pad(values, ((0, pad), (0, 0), (0, 0), (0, 0), (0, 0)))
                part = _tile(_to_atom_owners(self.mesh)(_global(values, 2, self.mesh)))
                if u is None:
                    u = np.empty((*part.shape[:2], self.steps * slots, *part.shape[3:]), part.dtype)
                u[:, :, step * slots:(step + 1) * slots] = part
        return _reduced(theta, self.mesh), _summed(spill, self.mesh), u

    def values(self, pull, ham: btm.Hamiltonian) -> np.ndarray:
        """:func:`band_tail_moments.table_values` of every orbital: ``(e, n_k, n)``."""
        from common.collectives import gather_indexed_blocks
        eps, out, places = self.per_slot(self.energy), [], []
        for step, coeff, index, k in self._blocks():
            out.append(np.asarray(_value_step(pull, coeff, index, k,
                                              jnp.asarray(eps[self.own_slots(step)]), ham)))
            places.append(step * int(self.mesh.size) + self.rank)
        n_blocks = self.steps * int(self.mesh.size)
        got = gather_indexed_blocks(np.stack(out), np.asarray(places), n_blocks)
        return self.from_slots(np.moveaxis(got, 0, 1).reshape(got.shape[1], -1))


@lru_cache(maxsize=4)
def _sum_program(mesh):
    from lxkit import ordered_psum
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ("x", "y")), mesh=mesh,
                             in_specs=_RANKS, out_specs=P(), check_vma=False), donate_argnums=0)


def _reduced(a, mesh):
    """Per-rank arrays ``(1, ...)`` summed over the ranks, on every device; ``a`` is consumed."""
    return a[0] if int(mesh.size) == 1 else _sum_program(mesh)(_global(a, 0, mesh))


def _summed(a, mesh) -> np.ndarray:
    return np.asarray(a) if int(mesh.size) == 1 else _tile(_reduced(a[None], mesh))


def load_orbital_blocks(wfn, energy, *, mesh, grid, per_orbital_bytes: float) -> OrbitalBlocks:
    """Read this rank's blocks of the lowest ``energy.shape[1]`` bands.

    ``per_orbital_bytes`` is what one orbital costs in the widest sweep; it sets the width
    of the blocks, alike on every rank.
    """
    from common.collectives import process_rank
    from runtime.tiles import tile_units
    n_k, n = energy.shape
    width = min(_WIDTH, tile_units(per_orbital_bytes, n))
    ranks = int(mesh.size)
    blocks = [(k, lo) for k in range(n_k) for lo in range(0, n, width)]
    steps = -(-len(blocks) // ranks)
    blocks += [(-1, 0)] * (steps * ranks - len(blocks))
    k_of = np.repeat([k for k, _ in blocks], width)
    band_of = np.concatenate([lo + np.arange(width) for _, lo in blocks])
    band_of = np.where((k_of >= 0) & (band_of < n), band_of, -1)
    index = np.asarray(wfn.box_index(k="full_bz"), np.int32)
    out = OrbitalBlocks(mesh, tuple(int(x) for x in grid),
                        np.asarray(wfn.kvecs(k="full_bz"), float), np.asarray(energy, float),
                        index, width, steps, np.maximum(k_of, 0), band_of)
    mine = blocks[int(process_rank())::ranks]
    shape = (width, int(wfn.nspinor), index.shape[1])
    found = {}
    # One read per band range: the loader reads every parent k once and unfolds its star.
    for lo in sorted({lo for k, lo in mine if k >= 0}):
        ks = [k for k, first in mine if first == lo and k >= 0]
        got = np.asarray(wfn.load_process_local(bands=(lo, min(n, lo + width)), k=ks,
                                                as_numpy=True))
        for k, c in zip(ks, got):
            found[k, lo] = np.concatenate(
                [c, np.zeros((width - c.shape[0], *shape[1:]), c.dtype)])
    empty = np.zeros(shape, np.complex128)
    out.own = [(max(k, 0), found.get((k, lo), empty)) for k, lo in mine]
    return out
