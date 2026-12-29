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

from dataclasses import dataclass, replace
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding

from ..band_tail_crystal import here
from .planewaves import FACE, REP, ROWS, Orbitals, Spheres, _compiled, everywhere, from_points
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
    gauge_m: np.ndarray | None = None   # optional (n, n) unitary row rotation M applied to (slope, density_matrix)

    @property
    def stop(self) -> int:
        return self.first + self.density_matrix.shape[1]

    def rotated(self, gauge) -> "Kernel":
        """Rotate ``density_matrix`` (``M^* P M^T = U^H P U``) and ``slope`` (``M Q``) into ``gauge``'s real basis."""
        if not gauge.is_closed(self.first, self.stop):
            raise ValueError(
                f"GATE exciton_gradient_orbitals: got: BSE window [{self.first}, {self.stop}) splitting a "
                "degenerate Gamma multiplet; want: multiplet-closed BSE window; why: rotating a partial "
                "multiplet requires slopes for the omitted partners; fix: align nval/ncond to closed multiplets."
            )
        m = gauge.submatrix(self.first, self.stop)
        dm_rot = np.einsum("ma,kab,nb->kmn", m.conj(), self.density_matrix, m)
        slope_rot = np.einsum("ma,kap->kmp", m, self.slope)
        return replace(self, density_matrix=dm_rot, slope=slope_rot, gauge_m=m)

    def virial_from_overlaps(self, orbitals: Orbitals, r_face, mesh) -> np.ndarray:
        """``Re <psi_old_n | opened_old_n>`` recovered from rotated ``r = <psi_new | opened_new>``."""
        n_orb = int(orbitals.rows.shape[1])
        m_pad = np.zeros((n_orb, n_orb), dtype=np.complex128)
        lo = self.first - orbitals.first
        hi = lo + int(self.gauge_m.shape[0])
        m_pad[lo:hi, lo:hi] = self.gauge_m
        return np.asarray(here(_rotated_virial_program(mesh)(r_face, everywhere(m_pad, mesh))))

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
        rows = device_put_process_local(self.on_rows(orbitals, self.slope, 1), NamedSharding(mesh, ROWS))
        return from_points(rows, spheres, basis.canonical_indices, basis.lattice, mesh)

    def line(self, prep: Preparation) -> Stack:
        """``N_k D_q^T`` between interpolation points, ``D_q = sum_R exp(2 pi i q R) D_R``."""
        from bse.bse_gradient import read_pair_distribution
        from common import collectives
        from common.host_spill import safe_delete
        from common.q_store import slice_q_span
        basis, mesh = prep.meta.mu_basis, prep.mesh
        kgrid = tuple(int(n) for n in self.kgrid)
        d = read_pair_distribution(self.path, kgrid, basis, mesh, partition_spec=FACE)
        d = basis.pack_operator(d, spec=FACE)
        qids_dev = everywhere(np.asarray(prep.qids, np.int32), mesh)
        dq = _to_momenta_program(mesh, kgrid)(d, qids_dev)
        safe_delete(d)
        out = None
        try:
            out = Stack(prep, 1, readonly_ok=True)
            for rows in prep.groups:
                span = slice_q_span(dq, rows.start, len(rows), mesh)
                try:
                    out.put(0, rows, collectives.transpose_xy(span, mesh))
                finally:
                    if span is not dq:
                        safe_delete(span)
        except BaseException:
            if out is not None:
                out.release()
            raise
        finally:
            safe_delete(dq)
        return out


@lru_cache(maxsize=2)
def _rotated_virial_program(mesh):
    """``Re diag(M^T r M^*)`` on a distributed ``FACE`` overlap matrix ``r``."""
    from lxkit import ordered_psum

    def local(r, m_pad):
        nx, ny = int(r.shape[1]), int(r.shape[2])
        ix, iy = lax.axis_index("x") * nx, lax.axis_index("y") * ny
        m_x = lax.dynamic_slice_in_dim(m_pad, ix, nx, axis=0)
        m_y = lax.dynamic_slice_in_dim(m_pad, iy, ny, axis=0)
        part = jnp.einsum("an,kab,bn->kn", m_x, r, jnp.conj(m_y)).real
        return ordered_psum(part, ("x", "y"))

    return _compiled(mesh, local, (FACE, REP), REP)


@lru_cache(maxsize=4)
def _to_momenta_program(mesh, kgrid: tuple[int, int, int]):
    """Distributed ``N_k * sum_R exp(2 pi i q . R) D_R`` via local k-FFT (zero Shardy replication)."""
    from common.fft_helpers import make_local_kfft_klead
    kfft = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward")
    scale = float(np.prod(kgrid))

    def local(d, qids):
        dq = kfft(d.astype(jnp.complex128)) * scale
        return jnp.take(dq, qids, axis=0)

    return _compiled(mesh, local, (FACE, REP), FACE)


def read_kernel(path: str, k_crys, mesh) -> Kernel | None:
    """The slopes in ``path``, or None if it holds weights only."""
    from bse.bse_gradient import read_exciton_gradient

    eg = read_exciton_gradient(path, k_crys=k_crys, mesh=mesh)
    if eg is None:
        return None
    slope = np.swapaxes(eg.psi_slope, 2, 3).reshape(*eg.psi_slope.shape[:2], -1)
    return Kernel(
        eg.path, eg.first, omega=eg.omega, bands=eg.bands, exchange=eg.exchange, direct=eg.direct,
        kgrid=eg.kgrid, density_matrix=eg.density_matrix, virial=eg.virial, slope=slope,
    )
