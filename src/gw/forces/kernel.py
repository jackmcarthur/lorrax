"""The electron-hole kernel of an exciton: what the BSE wrote, in the form the backward pass takes.

The energy of the excitons is ``Omega = bands + exchange + attraction``.  :mod:`bse.bse_gradient` hands over their
amplitudes ``A_cv`` and the pair distribution ``D``.  Three things are left to do with the atoms:

* bands: the density matrix ``P`` replaces the weights; its diagonal goes with the GW energies;
* orbitals: exchange and attraction change by ``sum_n 2 Re <dn|open_n>``, :meth:`Kernel.opened`, which joins what the
  carriers' orbitals follow anyway;
* ``W(0)``: the pair distribution stands where the Green's function stands in Sigma_c, at one more frequency,
  ``nu = 0``: ``attraction = - sum_q Tr[W_q D_q^T]``, :meth:`Kernel.line`.

The screening and the backward pass are shared with the carriers, whatever the number of excitons.  The orbitals cost one
product with all fields per exciton that has a weight (:meth:`gw.forces.bands.StoredBands.act`, as for exact exchange), two
at Gamma with real orbitals if the amplitude is complex.  Theory: docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from common.units import RYD_TO_EV

from .bands import _add_into_program, _maybe_mirror_rows
from .planewaves import FACE, REP, Orbitals, _compiled, at_points, combine, device_face, everywhere, overlaps
from .preparation import Preparation, Stack

#: Largest difference between exchange and attraction with the orbitals on the grid and those of the BSE run, relative to
#: the sizes of the two.  It is the error of the interpolation, unless the amplitudes belong to other orbitals.
_SAME_ENERGIES = 0.05
#: DFT energies (Ry) closer than this count as equal.  The rest of the force code has ``TOL_DEGENERACY_RY`` = 1e-6 Ry (the
#: difference quotients of :mod:`gw.forces.planewaves`); which limit is right here is open.  Between the two the ratio of (EF 8)
#: counts as one, and a pair of an exciton's band with another kind of state is left out.
_ONE_LEVEL = 1.0e-4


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
    energies: np.ndarray                # (n_k, n) the BSE was given
    amplitudes: np.ndarray              # (S, n_k, c, v) of the excitons with a weight,
    shares: np.ndarray                  # (S,) their weights, and
    exchange_weight: float              # the factor of rho^+ V rho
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

    def rotated(self, gauge) -> "Kernel":
        """The same excitons between the real orbitals ``sum_a M[m, a] |a>`` of ``gauge``."""
        if not gauge.is_closed(self.first, self.stop):
            raise ValueError(
                f"GATE exciton_gradient_orbitals: got: BSE window [{self.first}, {self.stop}) splitting a "
                "degenerate Gamma multiplet; want: multiplet-closed BSE window; why: rotating a partial "
                "multiplet requires amplitudes for the omitted partners; fix: align nval/ncond to closed multiplets."
            )
        m, n_v = gauge.submatrix(self.first, self.stop), self.amplitudes.shape[3]
        return replace(
            self, density_matrix=np.einsum("ma,kab,nb->kmn", m.conj(), self.density_matrix, m),
            energies=self.energies @ (np.abs(m) ** 2).T,
            amplitudes=np.einsum("ca,skab,vb->skcv", m[n_v:, n_v:].conj(), self.amplitudes, m[:n_v, :n_v]))

    def on_rows(self, orbitals: Orbitals, values, axis: int) -> np.ndarray:
        """An axis of the window as an axis of rows of ``orbitals``, which hold the whole window."""
        before = self.first - orbitals.first
        pad = [(0, 0)] * np.ndim(values)
        pad[axis] = (before, orbitals.rows.shape[1] - before - np.shape(values)[axis])
        return np.pad(values, pad)

    def opened(self, orbitals: Orbitals, stored, field, matrices: Stack, row: int):
        """Rows ``open_n``: exchange and attraction change by ``sum_n 2 Re <dn|open_n>`` with the orbitals.

        With the partners ``|P_c> = sum_v A_cv^* |v>`` of an electron and ``|P_v> = sum_c A_cv |c>`` of a hole,

            attraction:  open_n(r) = - sum_nu W(r, nu) [sum_a psi_a(r) P_a(nu)^*] P_n(nu),  ``a`` of the kind of ``n``;
            exchange:    open_c = w U P_c,  open_v = w U^* P_v,  with ``U`` the potential of ``rho = sum_c psi_c P_c^*``.

        The varied orbital stays on the grid, as in :mod:`gw.forces.bands`: its products with the others were not among
        those the interpolation vectors were fitted to.  ``row`` of ``matrices``: ``-(1 + K)^-1`` at zero frequency, weights
        of q included.
        """
        from common.host_spill import safe_delete
        from distrib_la import matmul
        from lxkit import memory
        mesh, prep, n_v = stored.mesh, stored.prep, self.amplitudes.shape[3]
        n = self.first + np.arange(self.stop - self.first)
        kinds = [np.pad(on * np.ones((len(orbitals.energy), 1)), ((0, 0), (self.first, 0)))
                 for on in (n >= prep.n_occ, n < prep.n_occ)]       # electrons and holes, over all bands
        only = [everywhere(orbitals.pad(x)[..., None], mesh) for x in kinds]
        only_both = only[0] + only[1]
        half = matmul(stored.frame, matrices.all_q(row), mesh=mesh, batched_route="auto")
        total, excitons = jnp.zeros_like(orbitals.rows), list(zip(self.shares, self.amplitudes))
        if orbitals.real_gamma:                                     # both energies are sums over the two real parts of A
            excitons = [(share, x + 0.0j) for share, a in excitons for x in _real_parts(a)]
        else:                                                       # sum_a psi_a(r) P_a(nu)^* is not real, whatever W is
            half_c = half + 0.0j
            if half_c is not half:
                safe_delete(half)
                half = half_c
        real = bool(getattr(stored, "opposite", None) is not None and not jnp.iscomplexobj(half))
        n_ex = len(excitons)
        if n_ex > 0:
            spins = int(getattr(getattr(stored, "spheres", None), "spins", 1))
            ranks = max(1, int(mesh.size))
            pts_bytes = 2.0 * float(orbitals.points.nbytes) / ranks
            row_bytes = (
                4.0 * float(8 if real else 16) * float(orbitals.rows.shape[0])
                * float(spins) * float(orbitals.rows.shape[2]) / ranks
            )
            per_ex_bytes = max(1.0, pts_bytes + row_bytes)
            budget = getattr(prep, "device_budget", None)
            if budget is None or float(budget) <= 0.0:
                batch = min(4, n_ex)
            else:
                batch = max(1, min(4, n_ex, int(0.10 * float(budget) / per_ex_bytes)))
        else:
            batch = 1
        own_fields_cache = False
        mir_orb = None
        try:
            if hasattr(stored, "acquire_mirrored_fields") and getattr(stored, "_mirrored_fields", None) is None:
                own_fields_cache = bool(stored.acquire_mirrored_fields())
            orb_basis = (
                orbitals.split
                if (real and getattr(orbitals, "split", None) is not None)
                else (None if real else orbitals.rows)
            )
            if orb_basis is not None:
                room = memory.room_or_none(bucketed=True)
                if room is None:
                    room = getattr(prep, "device_budget", None)
                mir_orb = _maybe_mirror_rows(orb_basis, mesh, room)
            for c0 in range(0, n_ex, batch):
                partner_points, chunk_shares = [], []
                try:
                    for share, a in excitons[c0:c0 + batch]:
                        mix = np.zeros((len(a), len(n), len(n)), complex)       # |P_n> = sum_m mix[n, m] |m>
                        mix[:, n_v:, :n_v], mix[:, :n_v, n_v:] = np.conj(a), np.swapaxes(a, 1, 2)
                        mix_dev = device_face(self.on_rows(orbitals, self.on_rows(orbitals, mix, 1), 2), mesh)
                        partner = combine(mix_dev, orbitals.rows, mesh)
                        safe_delete(mix_dev)
                        try:
                            pts = at_points(partner, stored.spheres, prep.meta, mesh, real_gamma=orbitals.real_gamma)
                            partner_points.append(pts)
                            chunk_shares.append(float(share))
                            if self.exchange_weight != 0.0:
                                partner_orb = replace(orbitals, rows=partner, points=pts)
                                if orbitals.real_gamma:
                                    re = field.density(orbitals, partner * only[0])
                                    u = self.exchange_weight * _potential_at_zero(
                                        prep.potentials, (0.5 * re).reshape(field.grid))
                                    if float(np.max(np.abs(u.imag))) <= 1.0e-12 * max(float(np.max(np.abs(u.real))), 1.0e-30):
                                        ex = field.on(np.real(u), partner_orb)
                                        ex_term = float(share) * (ex * only_both)
                                        safe_delete(ex)
                                    else:
                                        ex_e = field.on(u, partner_orb)
                                        ex_h = field.on(np.conj(u), partner_orb)
                                        ex_term = float(share) * (ex_e * only[0] + ex_h * only[1])
                                        safe_delete(ex_e, ex_h)
                                else:
                                    re, im = (field.density(orbitals, z * partner * only[0]) for z in (1.0, -1.0j))
                                    u = self.exchange_weight * _potential_at_zero(
                                        prep.potentials, 0.5 * (re - 1.0j * im).reshape(field.grid))
                                    ex_e = field.on(u, partner_orb)
                                    ex_h = field.on(np.conj(u), partner_orb)
                                    ex_term = float(share) * (ex_e * only[0] + ex_h * only[1])
                                    safe_delete(ex_e, ex_h)
                                total = _add_into_program()(total, ex_term)
                                safe_delete(ex_term)
                        finally:
                            safe_delete(partner)
                    attr = stored.act_excitons(
                        half, orbitals, partner_points, chunk_shares, kinds, mirrored_orbitals=mir_orb)
                    total = _add_into_program()(total, attr)
                    safe_delete(attr)
                finally:
                    safe_delete(*partner_points)
        finally:
            if mir_orb is not None:
                safe_delete(mir_orb)
            if own_fields_cache and hasattr(stored, "release_mirrored_fields"):
                stored.release_mirrored_fields()
            safe_delete(half)
        prep.lap("exchange and attraction", total)
        return total

    def overlaps(self, orbitals: Orbitals, opened, n_occ: int, mesh) -> np.ndarray:
        """``r[k, m, n] = <m|open_n>``.  Its trace over the electrons, or the holes, is exchange plus attraction."""
        from common.collectives import gather_to_host
        r = np.asarray(gather_to_host(overlaps(orbitals.rows, opened, mesh)))
        each, filled = np.einsum("knn->n", r).real, orbitals.first + np.arange(r.shape[1]) < n_occ
        found, want = np.array([each[~filled].sum(), each[filled].sum()]), self.exchange + self.direct
        error = np.abs(found - want).max() / max(abs(self.exchange) + abs(self.direct), 1.0e-30)
        if not error < _SAME_ENERGIES:
            raise ValueError(
                f"GATE exciton_gradient_orbitals: got: exchange and attraction of {found[0] * RYD_TO_EV:.5f} and "
                f"{found[1] * RYD_TO_EV:.5f} eV from the orbitals of electron and hole, and {want * RYD_TO_EV:.5f} eV in "
                f"{self.path}; want: the same to {_SAME_ENERGIES:.0%} of their sizes; why: the amplitudes belong to single "
                "orbitals, phases included; fix: a BSE run on the restart file of this GW run, with the same WFN and "
                "centroids, or more interpolation points.")
        return r

    def mixing(self, orbitals: Orbitals, r, weights, n_occ: int) -> np.ndarray:
        """``mixing[m, n]`` of :class:`gw.forces.bands.Outer`: ``(r[m, n] - r[n, m]^*) / (e_n - e_m)``, and the bands.

        Among the electrons of the window, or among its holes, that is ``P[m, n]`` times the ratio of their distances in
        GW and DFT, as the amplitudes solve the BSE; for equal energies the ratio counts as one.  Taken that way it has no
        small denominators.  ``weights``: the part of the diagonal that goes with the GW energies.
        """
        band, e = orbitals.first + np.arange(r.shape[1]), orbitals.energy
        kind = np.where((band >= self.first) & (band < self.stop), np.where(band < n_occ, 1, 2), 0)
        d, d_gw = (x[:, None, :] - x[:, :, None] for x in (e, self.on_rows(orbitals, self.energies, 1)))
        apart, same = np.abs(d) >= _ONE_LEVEL, (kind[:, None] == kind) & (kind > 0)
        d = np.where(apart, d, 1.0)
        p = self.on_rows(orbitals, self.on_rows(orbitals, self.density_matrix, 1), 2)
        out = np.where(same, p * np.where(apart, d_gw / d, 1.0), np.where(apart, (r - np.conj(np.swapaxes(r, 1, 2))) / d, 0.0))
        at = np.arange(len(band))
        out[:, at, at] -= weights
        return out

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


def _real_parts(amplitude) -> list:
    """Real and imaginary part, with the phase that makes the second one small; without it if it is rounding."""
    turned = amplitude * np.exp(-0.5j * np.angle(np.sum(amplitude**2)))
    return [x for x in (turned.real, turned.imag) if np.sum(x**2) > 1.0e-10 * np.sum(np.abs(amplitude) ** 2)]


def _potential_at_zero(potentials, density) -> np.ndarray:
    """``v`` at ``q = 0`` of a function on the grid, with the plane waves and the cutoff of the interpolation vectors."""
    from common.fft_helpers import SphereBoxPlan
    box = SphereBoxPlan.full(density.shape)
    iq = int(np.flatnonzero(~np.any(np.round(potentials.q, 9), axis=1))[0])
    live, waves = potentials.live[iq], np.asarray(box.rbox_to_compact(jnp.asarray(density, complex)))
    at = tuple(potentials.g[iq][:, live] % np.array(density.shape)[:, None])
    out = np.zeros(density.shape, complex)
    out[at] = potentials.v[iq][live] * waves[at]
    return np.asarray(box.compact_to_rbox(jnp.asarray(out))) * density.size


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
    """The kernel in ``path``, or None if it holds weights only."""
    from bse.bse_gradient import read_exciton_gradient
    found = read_exciton_gradient(path, k_crys=k_crys, mesh=mesh)
    return None if found is None else Kernel(**{k: v for k, v in vars(found).items() if k != "kpts"})
