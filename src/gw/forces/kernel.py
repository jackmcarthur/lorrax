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

from dataclasses import dataclass, field
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from ..band_tail_crystal import here
from .planewaves import FACE, REP, ROWS, Orbitals, Spheres, _compiled, everywhere, from_points
from .preparation import Preparation, Stack

_SLOPE_SLAB = P(None, None, None, ("x", "y"))


class _LazySlope:
    """Data descriptor preserving dataclass ``Kernel.slope`` while reading SlabIO lazily."""

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        val = object.__getattribute__(obj, "_slope")
        if val is not None:
            return val
        return obj._read_slope_host()

    def __set__(self, obj, value):
        object.__setattr__(obj, "_slope", value)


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
    slope: np.ndarray | None = field(repr=False, compare=False)
    virial: np.ndarray                  # (n_k, n): Re <psi_n|Q_n>
    gauge_m: np.ndarray | None = None   # optional (n, n) unitary row rotation M applied to (slope, density_matrix)
    k_order: np.ndarray | None = None
    slope_shape: tuple[int, int, int, int] | None = None
    _mesh: object = field(default=None, repr=False, compare=False)
    #: With ``qp_rotations_file`` the bands above are quasiparticle states: ``<band|state>`` and their energies.
    rotation: np.ndarray | None = None  # (n_k, m, m), both from rotation_first on
    rotation_energy: np.ndarray | None = None
    rotation_first: int = 0
    #: ``H_QP`` (Ry) ``(n_k, m, m)`` between filled and empty bands, if the states are those of either kind alone.
    rotation_between: np.ndarray | None = None
    exciton_weights: np.ndarray | None = None

    @property
    def stop(self) -> int:
        return self.first + self.density_matrix.shape[1]

    def _read_slope_host(self) -> np.ndarray:
        """Read ``(n_k, n, mu * spins)`` host slope lazily from ``SlabIO`` (used on direct ``.slope`` access)."""
        from bse.bse_gradient import read_psi_slope_slab
        from common.collectives import gather_to_host
        from common.host_spill import safe_delete
        from file_io.commit_state import open_h5_settled

        if self._mesh is not None:
            slab = read_psi_slope_slab(self.path, self._mesh, partition_spec=_SLOPE_SLAB)
            try:
                raw = np.asarray(gather_to_host(slab))
            finally:
                safe_delete(slab)
            if self.slope_shape is not None:
                raw = raw[..., :int(self.slope_shape[3])]
        else:
            with open_h5_settled(self.path, "r") as f:
                raw = np.asarray(f["psi_slope"][()])
        if self.k_order is not None:
            raw = raw[self.k_order]
        arr = np.swapaxes(raw, 2, 3).reshape(*raw.shape[:2], -1)
        if self.gauge_m is not None:
            arr = np.einsum("ma,kap->kmp", self.gauge_m, arr)
        return arr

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
        raw_slope = object.__getattribute__(self, "_slope")
        slope_rot = None if raw_slope is None else np.einsum("ma,kap->kmp", m, raw_slope)
        new_gauge_m = m if self.gauge_m is None else (m @ self.gauge_m)
        return Kernel(
            self.path, self.first, omega=self.omega, bands=self.bands, exchange=self.exchange, direct=self.direct,
            kgrid=self.kgrid, density_matrix=dm_rot, slope=slope_rot, virial=self.virial, gauge_m=new_gauge_m,
            k_order=self.k_order, slope_shape=self.slope_shape, _mesh=self._mesh,
            exciton_weights=self.exciton_weights,
        )

    @staticmethod
    def _orb_nb(orbitals: Orbitals) -> int:
        return int(orbitals.rows_shape[1]) if hasattr(orbitals, "rows_shape") else int(orbitals.rows.shape[1])

    def virial_from_overlaps(self, orbitals: Orbitals, r_face, mesh) -> np.ndarray:
        """``Re <psi_old_n | opened_old_n>`` recovered from rotated ``r = <psi_new | opened_new>``."""
        n_orb = self._orb_nb(orbitals)
        m_pad = np.zeros((n_orb, n_orb), dtype=np.complex128)
        lo = self.first - orbitals.first
        hi = lo + int(self.gauge_m.shape[0])
        m_pad[lo:hi, lo:hi] = self.gauge_m
        return np.asarray(here(_rotated_virial_program(mesh)(r_face, everywhere(m_pad, mesh))))

    def on_rows(self, orbitals: Orbitals, values, axis: int) -> np.ndarray:
        """An axis of the window as an axis of rows of ``orbitals``, which hold the whole window."""
        before = self.first - orbitals.first
        pad = [(0, 0)] * np.ndim(values)
        pad[axis] = (before, self._orb_nb(orbitals) - before - np.shape(values)[axis])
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
        from common.host_spill import safe_delete
        raw_slope = object.__getattribute__(self, "_slope")
        if raw_slope is None:
            from bse.bse_gradient import read_psi_slope_slab
            slab = read_psi_slope_slab(self.path, mesh, partition_spec=_SLOPE_SLAB)
            try:
                n_mu = int(self.slope_shape[3]) if self.slope_shape is not None else len(basis.canonical_indices)
                before = self.first - orbitals.first
                has_k_order = self.k_order is not None
                has_gauge = self.gauge_m is not None
                k_ord_dev = everywhere(
                    self.k_order if has_k_order else np.zeros(1, dtype=np.int32), mesh,
                )
                gauge_dev = everywhere(
                    np.asarray(self.gauge_m, dtype=np.complex128) if has_gauge else np.zeros((1, 1), dtype=np.complex128),
                    mesh,
                )
                rows = _slope_slab_to_rows_program(
                    mesh, self._orb_nb(orbitals), int(before), int(n_mu), has_gauge, has_k_order,
                )(slab, k_ord_dev, gauge_dev)
            finally:
                safe_delete(slab)
            try:
                return from_points(rows, spheres, basis.canonical_indices, basis.lattice, mesh)
            finally:
                safe_delete(rows)
        from common.collectives import device_put_process_local
        rows = device_put_process_local(self.on_rows(orbitals, raw_slope, 1), NamedSharding(mesh, ROWS))
        try:
            return from_points(rows, spheres, basis.canonical_indices, basis.lattice, mesh)
        finally:
            safe_delete(rows)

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
            out = Stack(prep, 1, readonly_ok=True, hermitian=False)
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


Kernel.slope = _LazySlope()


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


@lru_cache(maxsize=8)
def _slope_slab_to_rows_program(
    mesh, nb_pad: int, before: int, n_mu: int, has_gauge: bool, has_k_order: bool,
):
    """Convert SlabIO ``psi_slope (n_k, n_bse, n_s, n_mu_pad)`` on ``_SLOPE_SLAB`` -> ``ROWS (n_k, nb_pad, n_mu*n_s)``."""
    from lxkit import all_to_all

    def local(slab, k_order, gauge_m):
        if has_k_order:
            slab = jnp.take(slab, k_order, axis=0)
        if has_gauge:
            slab = jnp.einsum("ma,kasp->kmsp", gauge_m, slab)
        n_k, n_bse, n_s, n_mu_loc = (int(d) for d in slab.shape)
        flat = jnp.swapaxes(slab, 2, 3).reshape(n_k, n_bse, n_mu_loc * n_s)
        after = int(nb_pad) - int(before) - n_bse
        padded = jnp.pad(flat, ((0, 0), (int(before), after), (0, 0)))

        def _one_k(x_k):
            y_k = all_to_all(x_k, ("x", "y"), split_axis=0, concat_axis=1, tiled=True)
            return lax.slice_in_dim(y_k, 0, int(n_mu) * n_s, axis=1)

        return lax.map(_one_k, padded)

    return _compiled(mesh, local, (_SLOPE_SLAB, REP, REP), ROWS)


def read_kernel(path: str, k_crys, mesh) -> Kernel | None:
    """The slopes in ``path``, or None if it holds weights only."""
    from bse.bse_gradient import read_exciton_gradient

    eg = read_exciton_gradient(path, k_crys=k_crys, mesh=mesh, load_slope=False)
    if eg is None:
        return None
    slope = (
        None if eg.psi_slope is None
        else np.swapaxes(eg.psi_slope, 2, 3).reshape(*eg.psi_slope.shape[:2], -1)
    )
    return Kernel(
        eg.path, eg.first, omega=eg.omega, bands=eg.bands, exchange=eg.exchange, direct=eg.direct,
        kgrid=eg.kgrid, density_matrix=eg.density_matrix, virial=eg.virial, slope=slope,
        k_order=eg.k_order, slope_shape=eg.psi_slope_shape, _mesh=mesh,
        rotation=eg.rotation, rotation_energy=eg.rotation_energy, rotation_first=eg.rotation_first,
        rotation_between=eg.rotation_between, exciton_weights=getattr(eg, "exciton_weights", None),
    )
