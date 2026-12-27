"""The orbitals of the band tail, split over the ranks.

The tables of :mod:`gw.band_tail_moments` are sums over all needed orbitals of the full
k grid.  No rank holds them all: they are cut into blocks ``(k, bands)`` of one width, rank
``r`` owns a contiguous slice ``[r * steps : (r + 1) * steps]``, reads only those, and keeps
them on the host.  Three sweeps use them: the density, the tables together with the orbitals'
values on the atoms' spheres, and the values of single states at the end.  All blocks have
one shape (missing bands are zero), and every rank makes the same number of steps, so all
ranks run the same programs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from . import band_tail_moments as btm

_RANKS = P(("x", "y"))
_WIDTH = 16                             # bands per block at most


def process_world(mesh) -> int:
    """Number of host processes spanning ``mesh`` (1 on single-process multi-device meshes)."""
    local = getattr(mesh, "local_devices", None)
    n_local = len(local) if local is not None else 1
    return max(1, int(mesh.size) // max(1, n_local))


@lru_cache(maxsize=8)
def _density_program(plan):
    def _step(rho, coeff, index, weights):
        psi = plan.compact_to_rbox(plan.scatter_to_compact(coeff, index, compact_index=True),
                                   norm="forward")
        return rho + jnp.sum(weights[:, None, None, None, None] * (psi.real**2 + psi.imag**2),
                             axis=(0, 1))

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=8)
def _table_program(plan, has_at: bool):
    def _step(theta, spill, diag_abs, diag_sq, coeff, index, k_crys, eps, weights, ham, at):
        """One block into the tables; its ``psi`` and ``(H - eps) psi`` at the points ``at``."""
        g = btm.orbital_functions(coeff, index, k_crys, eps, ham, plan=plan)
        new, spill = btm.add_tables(theta[0], spill, g, weights)
        left = btm.remainder(g)
        diag = jnp.sum(jnp.mean(g[0].real * left.real + g[0].imag * left.imag, axis=-1), axis=-1)
        abs_w = jnp.abs(weights)
        diag_abs = diag_abs + abs_w @ jnp.abs(diag)
        diag_sq = diag_sq + abs_w @ (diag * diag)
        theta = new[None]
        if not has_at:
            return theta, spill, diag_abs, diag_sq, None
        # Gather sphere points before stacking to avoid a full-grid 2x stack buffer.
        psi_at = jnp.take(g[0], at, axis=-1)                        # (nb, ns, n_at, n_s)
        rem_at = 2.0 * (jnp.take(g[15], at, axis=-1) - jnp.take(g[1], at, axis=-1))
        values = jnp.stack([psi_at, rem_at], axis=0)                # (2, nb, ns, n_at, n_s)
        return theta, spill, diag_abs, diag_sq, jnp.transpose(values, (3, 0, 1, 2, 4))

    return jax.jit(_step, donate_argnums=(0, 1, 2, 3))


@lru_cache(maxsize=8)
def _value_program(plan):
    def _step(pull, coeff, index, k_crys, eps, ham):
        return btm.table_values(
            pull, btm.orbital_functions(coeff, index, k_crys, eps, ham, plan=plan))

    return jax.jit(_step)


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
    local_devs = list(mesh.local_devices)
    n_local = len(local_devs)
    spec = P(*(("x", "y") if a == axis else None for a in range(local.ndim)))
    if n_local == 1:
        shape = list(local.shape)
        shape[axis] *= int(mesh.size)
        return put_local_device_shards(tuple(shape), NamedSharding(mesh, spec),
                                       [(local_devs[0], local)])
    if local.shape[axis] % n_local != 0:
        raise ValueError(
            f"_global: local axis {axis} length {local.shape[axis]} is not divisible by "
            f"{n_local} local devices")
    shape = list(local.shape)
    shape[axis] *= process_world(mesh)
    chunks = np.split(np.asarray(local), n_local, axis=axis)
    return put_local_device_shards(tuple(shape), NamedSharding(mesh, spec),
                                   list(zip(local_devs, chunks)))


def _tile(a):
    return np.asarray(a.addressable_shards[0].data)


@dataclass
class OrbitalBlocks:
    """This rank's blocks of the lowest ``n`` orbitals of every k of the full zone.

    ``slot`` runs over ``steps * P * width`` places in contiguous ``(k, band)`` block order;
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
    plan: object = None
    _compact_index: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        from common.fft_helpers import SphereBoxPlan
        if self.plan is None:
            self.plan = SphereBoxPlan.from_box_index(self.index, self.grid) or SphereBoxPlan.full(
                self.grid)
        if self._compact_index is None:
            self._compact_index = self.plan.compact_box_index_np(self.index)

    @property
    def ranks(self) -> int:
        return process_world(self.mesh)

    @property
    def rank(self) -> int:
        from common.collectives import process_rank
        return 0 if self.ranks == 1 else int(process_rank())

    def own_slots(self, step: int) -> slice:
        lo = (self.rank * self.steps + step) * self.width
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
            yield (step, jnp.asarray(coeff), jnp.asarray(self._compact_index[k]),
                   jnp.asarray(self.k_crys[k]))

    def density(self, occupations, cell_volume: float, spin_factor: float) -> np.ndarray:
        """``rho(r)`` in e/bohr^3 on the FFT grid, on every rank."""
        weights = self.per_slot(occupations)
        rho = jnp.zeros(self.grid)
        density_fn = _density_program(self.plan)
        for step, coeff, index, _ in self._blocks():
            rho = density_fn(rho, coeff, index, jnp.asarray(weights[self.own_slots(step)]))
        scale = float(spin_factor) / (len(self.k_crys) * float(cell_volume))
        return _summed(rho, self.mesh) * scale

    def tables(self, sets, ham: btm.Hamiltonian, *, n_at_padded: int | None = None,
               return_diag: bool = False):
        """Tables of the orbital sets ``(set, n_k, n)`` and the values on the own atoms.

        Returns ``theta (set, N_LEFT, N_ORB, n_r)`` and ``spill (set,)`` summed over the
        ranks, divided by ``N_k``, and ``u (own atom, 2, slot, ns, n_s)`` on the host: the
        periodic parts of ``psi`` and ``(H - eps) psi`` for the atoms of this rank's share of
        ``n_at_padded`` rows (None: no projectors).  When ``return_diag=True``, also appends
        ``(diag_abs, diag_sq)`` weighted per-band ``<H - eps>`` diagnostics.
        """
        from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, tile_units
        sets = np.asarray(sets, float) / len(self.k_crys)
        weights, eps = self.per_slot(sets), self.per_slot(self.energy)
        theta = jnp.zeros((1, len(sets), btm.N_LEFT, btm.N_ORB, int(np.prod(self.grid))))
        spill = jnp.zeros(len(sets))
        diag_abs = jnp.zeros(len(sets))
        diag_sq = jnp.zeros(len(sets))
        u = None
        at = None if n_at_padded is None else ham.projectors.index
        ranks = self.ranks
        slots = ranks * self.width
        table_fn = _table_program(self.plan, at is not None)
        for step, coeff, index, k in self._blocks():
            own = self.own_slots(step)
            theta, spill, diag_abs, diag_sq, values = table_fn(
                theta, spill, diag_abs, diag_sq, coeff, index, k, jnp.asarray(eps[own]),
                jnp.asarray(weights[:, own]), ham, at)
            if at is not None:
                pad = int(n_at_padded) - int(values.shape[0])
                if pad > 0:
                    values = jnp.pad(values, ((0, pad), (0, 0), (0, 0), (0, 0), (0, 0)))
                if ranks == 1:
                    part = np.asarray(values)
                else:
                    own_atoms = int(n_at_padded) // ranks
                    bytes_per_own_atom = (
                        16.0 * ranks * 2 * int(values.shape[2]) * int(values.shape[3])
                        * int(values.shape[4]))
                    a_chunk = tile_units(bytes_per_own_atom, own_atoms,
                                         cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True)
                    if a_chunk >= own_atoms:
                        part = _tile(_to_atom_owners(self.mesh)(_global(values, 2, self.mesh)))
                    else:
                        v_by_rank = values.reshape(ranks, own_atoms, *values.shape[1:])
                        chunks = []
                        for a0 in range(0, own_atoms, a_chunk):
                            a1 = min(a0 + a_chunk, own_atoms)
                            sub = v_by_rank[:, a0:a1].reshape(
                                ranks * (a1 - a0), *values.shape[1:])
                            chunks.append(
                                _tile(_to_atom_owners(self.mesh)(_global(sub, 2, self.mesh))))
                        part = np.concatenate(chunks, axis=0)
                if u is None:
                    u = np.empty((*part.shape[:2], self.steps * slots, *part.shape[3:]), part.dtype)
                for r in range(ranks):
                    dst = (r * self.steps + step) * self.width
                    u[:, :, dst:dst + self.width] = part[:, :, r * self.width:(r + 1) * self.width]
        theta_out = _reduced(theta, self.mesh)
        spill_out = _summed(spill, self.mesh)
        if return_diag:
            return (theta_out, spill_out, u,
                    _summed(diag_abs, self.mesh), _summed(diag_sq, self.mesh))
        return theta_out, spill_out, u

    def values(self, pull, ham: btm.Hamiltonian) -> np.ndarray:
        """:func:`band_tail_moments.table_values` of every orbital: ``(e, n_k, n)``."""
        from common.collectives import gather_indexed_blocks
        eps, out, places = self.per_slot(self.energy), [], []
        value_fn = _value_program(self.plan)
        for step, coeff, index, k in self._blocks():
            out.append(np.asarray(value_fn(pull, coeff, index, k,
                                           jnp.asarray(eps[self.own_slots(step)]), ham)))
            places.append(self.rank * self.steps + step)
        n_blocks = self.steps * self.ranks
        got = gather_indexed_blocks(np.stack(out), np.asarray(places), n_blocks)
        return self.from_slots(np.moveaxis(got, 0, 1).reshape(got.shape[1], -1))


@lru_cache(maxsize=4)
def _sum_program(mesh):
    from lxkit import ordered_psum
    # Output shape (1, ...) matches input shard shape (1, ...) so donate_argnums=0 fires in-place.
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ("x", "y"))[None], mesh=mesh,
                             in_specs=_RANKS, out_specs=P(), check_vma=False), donate_argnums=0)


def _reduced(a, mesh):
    """Per-rank arrays ``(1, ...)`` summed over the ranks, on every device; ``a`` is consumed."""
    if int(mesh.size) == 1:
        return a[0]
    if process_world(mesh) == 1:
        from common.collectives import device_put_process_local
        return device_put_process_local(np.asarray(a[0]), NamedSharding(mesh, P()))
    out = _sum_program(mesh)(_global(a, 0, mesh))
    res = out[0]
    if res is not out and not out.is_deleted():
        out.delete()
    return res


def _summed(a, mesh) -> np.ndarray:
    return np.asarray(a) if process_world(mesh) == 1 else _tile(_reduced(a[None], mesh))


def load_orbital_blocks(wfn, energy, *, mesh, grid, per_orbital_bytes: float) -> OrbitalBlocks:
    """Read this rank's contiguous blocks of the lowest ``energy.shape[1]`` bands.

    ``per_orbital_bytes`` is what one orbital costs in the widest sweep; it sets the width
    of the blocks, alike on every rank.
    """
    from common.collectives import process_rank
    from runtime.tiles import tile_units
    n_k, n = energy.shape
    ranks = process_world(mesh)
    # Cap width by ceil(n_k * n / ranks) so Gamma-only supercells utilize all GPUs.
    width = min(_WIDTH, tile_units(per_orbital_bytes, n), max(1, -(-(n_k * n) // ranks)))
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
    rank = 0 if ranks == 1 else int(process_rank())
    mine = blocks[rank * steps:(rank + 1) * steps]
    shape = (width, int(wfn.nspinor), index.shape[1])
    found = {}
    # One read per band range on a contiguous k-slice: avoids P-way Lustre amplification.
    for lo in sorted({lo for k, lo in mine if k >= 0}):
        ks = [k for k, first in mine if first == lo and k >= 0]
        got = np.asarray(wfn.load_process_local(bands=(lo, min(n, lo + width)), k=ks,
                                                as_numpy=True), dtype=np.complex128)
        for k, c in zip(ks, got):
            found[k, lo] = np.concatenate(
                [c, np.zeros((width - c.shape[0], *shape[1:]), np.complex128)])
    empty = np.zeros(shape, np.complex128)
    out.own = [(max(k, 0), found.get((k, lo), empty)) for k, lo in mine]
    return out
