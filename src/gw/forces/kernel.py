"""The electron-hole kernel of an exciton: what the BSE wrote, in the form the backward pass takes.

:mod:`bse.bse_gradient` differentiates the energy of the excitons ``Omega = bands + exchange + attraction`` in the
band energies, the orbitals at the interpolation points and ``W(0)``.  Three things are left to do with the atoms:

* bands: the density matrix ``P`` replaces the weights; its diagonal goes with the GW energies;
* orbitals: ``2 Re sum conj(d psi_n(r_mu)) Q_n(mu)`` is ``2 Re <d psi_n|open_n>`` with ``open_n`` a sum of plane
  waves, :meth:`Kernel.opened`, which joins what the carriers' orbitals follow anyway;
* ``W(0)``: the pair distribution ``D`` stands where the Green's function stands in Sigma_c, at one more frequency,
  ``nu = 0``: ``attraction = - sum_q Tr[W_q D_q^T]``, :meth:`Kernel.line`.

So the kernel costs no pass of its own.  Theory: docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding

from .planewaves import FACE, REP, ROWS, Orbitals, Spheres, _compiled, everywhere
from .preparation import Preparation, Stack


@dataclass(frozen=True)
class Kernel:
    """Bands count from ``first``, k points as in the full zone of the WFN.  Energies in Ry."""

    path: str
    first: int
    omega: float                        # = bands + exchange + direct, with the energies the BSE was given
    bands: float
    exchange: float
    direct: float
    kgrid: tuple
    density_matrix: np.ndarray          # (n_k, n, n): dOmega = sum P[m, n] <n|dH|m>
    slope: np.ndarray                   # (n_k, n, mu): Q, points as in the centroid file, components fastest
    virial: np.ndarray                  # (n_k, n): Re <psi_n|Q_n>
    #: With ``qp_rotations_file`` the bands above are quasiparticle states: ``<band|state>`` and their energies.
    rotation: np.ndarray | None = None  # (n_k, m, m), both from rotation_first on
    rotation_energy: np.ndarray | None = None
    rotation_first: int = 0

    @property
    def stop(self) -> int:
        return self.first + self.density_matrix.shape[1]

    def on_rows(self, orbitals: Orbitals, values, axis: int) -> np.ndarray:
        """An axis of the window as an axis of rows of ``orbitals``, which hold the whole window."""
        before = self.first - orbitals.first
        pad = [(0, 0)] * np.ndim(values)
        pad[axis] = (before, orbitals.rows.shape[1] - before - np.shape(values)[axis])
        return np.pad(values, pad)

    def rest(self, orbitals: Orbitals, weights, mesh):
        """``P`` without the weights that go with the GW energies, a face."""
        from common.collectives import device_put_process_local
        p = self.on_rows(orbitals, self.on_rows(orbitals, self.density_matrix, 1), 2)
        n = np.arange(p.shape[1])
        p[:, n, n] -= weights
        return device_put_process_local(p, NamedSharding(mesh, FACE))

    def opened(self, orbitals: Orbitals, spheres: Spheres, basis, mesh):
        """Rows ``open_n(G) = N_r^(-1/2) sum_mu exp(-i (k + G) r_mu) Q_n(mu)``."""
        from common.collectives import device_put_process_local
        rows = device_put_process_local(
            self.on_rows(orbitals, self.slope, 1) / np.sqrt(np.prod(spheres.grid)), NamedSharding(mesh, ROWS))
        points = basis.canonical_indices / np.asarray(basis.lattice)
        return _plane_waves_program(mesh)(rows, *(everywhere(a, mesh) for a in (
            spheres.k_crys[:, None] + spheres.g, spheres.live * 1.0, points)))

    def line(self, prep: Preparation) -> Stack:
        """``N_k D_q^T`` between interpolation points, ``D_q = sum_R exp(2 pi i q R) D_R``."""
        from file_io.slab_io import SlabIO
        basis, mesh, n_r = prep.meta.mu_basis, prep.mesh, int(np.prod(self.kgrid))
        n = basis.n_canonical
        with SlabIO(self.path, mode="r", mesh=mesh) as io:
            d = io.read_slab("pair_distribution", shape=(n_r, n, n), dtype=np.float64, mesh=mesh, partition_spec=FACE,
                             offset=(0, 0, 0), valid_shape=(n_r, basis.n_logical, basis.n_logical))
        d = basis.pack_operator(d, spec=FACE)
        cells = np.stack(np.unravel_index(np.arange(n_r), self.kgrid), axis=1)
        q = np.stack(np.unravel_index(prep.qids, self.kgrid), axis=1) / np.asarray(self.kgrid)
        phase, out = n_r * np.exp(2.0j * np.pi * (q @ cells.T)), Stack(prep, 1)
        for rows in prep.groups:
            out.put(0, rows, _to_momenta_program(mesh)(jnp.asarray(phase[rows.start:rows.stop]), d))
        return out


@lru_cache(maxsize=2)
def _to_momenta_program(mesh):
    return jax.jit(lambda phase, d: jnp.einsum("qr,rmn->qnm", phase, d), out_shardings=NamedSharding(mesh, FACE))


@lru_cache(maxsize=2)
def _plane_waves_program(mesh):
    """``sum_mu values[n, mu] exp(-2 pi i (k + G) r_mu)``, the adjoint of the values at the points; by component."""
    from runtime.tiles import tile_units

    def local(values, waves, live, points):
        n, shape = len(points), values.shape
        values = jnp.swapaxes(values.reshape(*shape[:2], n, -1), 2, 3).reshape(len(values), -1, n)
        few = tile_units(16.0 * 3 * waves.shape[1], n, balanced=True)
        tiles = jnp.pad(points, ((0, -n % few), (0, 0))).reshape(-1, few, 3)

        def at_k(args):
            v, g, on = args
            v = jnp.moveaxis(jnp.pad(v, ((0, 0), (0, -n % few))).reshape(len(v), -1, few), 1, 0)

            def add(total, tile):
                return total + tile[0] @ jnp.exp(-2.0j * jnp.pi * (tile[1] @ g.T)), None
            return on * lax.scan(add, jnp.zeros((v.shape[1], len(g)), v.dtype), (v, tiles), unroll=1)[0]
        return lax.map(at_k, (values, waves, live)).reshape(*shape[:2], -1)
    return _compiled(mesh, local, (ROWS, REP, REP, REP), ROWS)


def read_kernel(path: str, k_crys, mesh) -> Kernel | None:
    """The slopes in ``path``, or None if it holds weights only."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    def read():
        with open_h5_settled(path, "r") as f:
            if "pair_distribution" not in f:
                return None
            of = f["pair_distribution"].attrs
            return ({k: float(of[k]) for k in ("omega", "bands", "exchange", "direct")}, int(of["first_band"]),
                    tuple(int(n) for n in of["kgrid"]),
                    *(f[k][()] for k in ("kpts", "density_matrix", "psi_slope", "virial")),
                    (f["rotation"][()], f["rotation_energy"][()], int(of["rotation_first"])) if "rotation" in f else None)
    found = rank0_read_payload(path, stage="forces.kernel", read=read, mesh=mesh)
    if found is None:
        return None
    numbers, first, kgrid, k, p, slope, virial, turned = found
    d = np.asarray(k_crys)[:, None] - k[None]
    at = np.abs(d - np.rint(d)).max(axis=2).argmin(axis=1)          # read_weights has checked that the grids agree
    return Kernel(path, first, **numbers, kgrid=kgrid, density_matrix=p[at], virial=virial[at],
                  slope=np.swapaxes(slope[at], 2, 3).reshape(*slope.shape[:2], -1),
                  **({} if turned is None else dict(
                      rotation=turned[0][at], rotation_energy=turned[1][at], rotation_first=turned[2])))
