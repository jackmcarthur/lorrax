"""Excitons between the states of the quasiparticle Hamiltonian, when that is a matrix between bands.

A one-shot GW run writes ``H_QP`` as a matrix between all bands of its Sigma window, and the BSE with
``qp_rotations_file`` takes its eigenstates ``n'``.  Then the DFT start matters little: a start whose empty level has a
wrong shape is put right by the mixing.  The energy of the excitons is

    Omega = Tr[rho H_QP] + exchange + attraction,        rho = sum_n'm' |m'> P[m', n'] <n'| = sum_a p_a |a><a| ,

with the whole density matrix of electron and hole.  Its eigenstates ``a`` are few, :class:`States`.  With the atoms

* the bands of the window do not mix among themselves in any way that counts: ``n'`` depend on the space of these bands
  only, and the exciton is stationary against rotations of its own ``n'``.  They follow where they leave the window;
* the operator ``H_QP`` changes: ``|a>`` stand where the carriers of :func:`gw.forces.energies.carrier_energy` stand,
  with ``Sigma_c`` read at ``<a|H|a>``;
* exchange and attraction mix ``n'`` with quasiparticle states that the exciton does not have, in other bands or across
  the gap: first order, with quasiparticle energies.  There ``dH_QP`` is taken as ``dH``.

The bands above the stored ones, a small part of ``Sigma_c``, see the diagonal of ``rho`` between bands only.
Theory: docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax

from .bands import Backward, Outer, _raw_rows, _raw_split, _rows_shape, _temp_rows_ctx, power_terms
from .kernel import Kernel
from .planewaves import (
    REP, ROWS, Orbitals, _compiled, at_points, combine, device_face, everywhere, imaginary_part, load_orbitals,
    make_real_gamma_orbitals, overlaps, row_products, split)
from .quadrature import REACH

#: Quasiparticle energies (Ry) closer than this do not count as different.
_SAME_ENERGY = 1.0e-4
#: Share of the depth that imaginary frequencies serve at which Sigma_c is read at most.
_READ = 0.95
#: Functions that miss being real, but for one phase each, by no more than this are taken as real.
_REAL = 1.0e-6


@lru_cache(maxsize=2)
def _doubled_phases_program(mesh):
    """``sum_G c(G) c(-G)`` of every row: ``exp(2 i theta)`` for a real function times ``exp(i theta)``."""
    def _active_doubled_phases(rows, partner):
        opposite = jnp.take_along_axis(rows, partner[:, None], axis=2)
        return lax.all_gather(jnp.sum(rows * opposite, axis=2).T, ("x", "y"), axis=0, tiled=True).T
    return _compiled(mesh, _active_doubled_phases, (ROWS, REP), REP)


@dataclass(frozen=True)
class States:
    """The eigenstates of ``rho`` with a weight: ``|a> = sum_i mix[i, a] |i>`` over the bands ``first ..``."""

    first: int
    mix: np.ndarray                     # (n_k, bands, n_a)
    weight: np.ndarray                  # (n_k, n_a) p_a: electrons sum to 1 over all k, holes to -1
    energy: np.ndarray                  # (n_k, n_a) <a|H|a>, Ry from the top of the valence bands

    @classmethod
    def of(cls, kernel: Kernel, energy, *, mesh=None) -> "States":
        """``energy`` ``(n_k, n)``: of the bands.  The smallest weights are left out like those of carriers."""
        from .driver import without_small
        lo = int(kernel.first) - int(kernel.rotation_first)
        n_dm = int(kernel.density_matrix.shape[1])
        n_rot = int(kernel.rotation.shape[2])
        if lo < 0 or lo + n_dm > n_rot:
            raise ValueError(
                f"GATE exciton_gradient_qp_rotation: got: kernel band window "
                f"[{int(kernel.first)}, {int(kernel.first) + n_dm}) outside qp_rotations window "
                f"[{int(kernel.rotation_first)}, {int(kernel.rotation_first) + n_rot}); "
                "want: 0 <= kernel.first - kernel.rotation_first and "
                "kernel.first - kernel.rotation_first + n_dm <= rotation.shape[2]; "
                "why: every BSE transition band must live inside the rotated QP window; "
                "fix: regenerate exciton_gradient.h5 with matching qp_rotations_file."
            )
        own = kernel.rotation[:, :, lo:lo + n_dm]
        p = 0.5 * (kernel.density_matrix + np.conj(np.swapaxes(kernel.density_matrix, 1, 2)))
        p, v = np.linalg.eigh(p)
        p = without_small(p)
        n_a = int((p != 0.0).sum(axis=1).max())
        if mesh is not None:
            from common.collectives import broadcast_from_process
            n_a = int(np.asarray(broadcast_from_process(np.array([n_a], dtype=np.int64), mesh=mesh))[0])
        order = np.argsort(-np.abs(p), axis=1)[:, :n_a]
        mix = np.take_along_axis(own @ v, order[:, None, :], axis=2)
        weight = np.take_along_axis(p, order, axis=1)
        window = np.asarray(energy)[:, kernel.rotation_first:kernel.rotation_first + mix.shape[1]]
        state_e = np.einsum("kia,ki->ka", np.abs(mix) ** 2, window)
        if mesh is not None:
            mix = np.asarray(broadcast_from_process(mix, mesh=mesh), dtype=np.complex128)
            weight = np.asarray(broadcast_from_process(weight, mesh=mesh), dtype=np.float64)
            state_e = np.asarray(broadcast_from_process(state_e, mesh=mesh), dtype=np.float64)
        return cls(kernel.rotation_first, mix, weight, state_e)

    def window(self, stored) -> tuple:
        """The bands of ``mix``, these states in them, and the phases ``(n_k, bands)`` that the bands have in the WFN.

        At Gamma the bands and the states lose their phases if they are real functions without them: half the work.  The
        stored bands could be mixed within a multiplet for that, but ``rho`` belongs to the bands of the WFN.
        """
        prep, mesh, n = stored.prep, stored.mesh, self.mix.shape[1]
        bands = load_orbitals(prep.wfn, stored.spheres, prep.energy, (self.first, self.first + n), prep.meta, mesh)
        phase = np.ones(self.mix.shape[:2], complex)
        if stored.real_gamma:
            with _temp_rows_ctx(bands) as b_rows:
                doubled = np.asarray(_doubled_phases_program(mesh)(b_rows, everywhere(stored.spheres.partner, mesh)))[:, :n]
                turn = np.ones(_rows_shape(bands)[:2], complex)
                turn[:, :n] = np.exp(-0.5j * np.angle(doubled))
                rows = b_rows * everywhere(turn[..., None], mesh)
            if imaginary_part(rows, stored.spheres, n, mesh) < _REAL:
                phase = np.conj(turn[:, :n])
                bands = make_real_gamma_orbitals(rows, stored.spheres, prep.energy, self.first, n, prep.meta, mesh)
        mix = phase[..., None] * self.mix
        mix = mix * np.exp(-0.5j * np.angle(np.sum(mix**2, axis=1, keepdims=True)))
        return bands, replace(self, mix=mix), phase

    def diagonal(self) -> np.ndarray:
        """``<i|rho|i>`` of the lowest bands, up to the last one of the window."""
        return np.pad(np.einsum("kia,ka->ki", np.abs(self.mix) ** 2, self.weight), ((0, 0), (self.first, 0)))

    def read_at(self, gap: float) -> np.ndarray:
        """Where ``Sigma_c`` is read: at ``<a|H|a>``, but not so deep in the bands that ``a`` could emit an excitation.

        From there on it is a straight line in the energy.  This needs imaginary frequencies only.
        """
        reach = _READ * REACH * gap
        return np.clip(self.energy, -reach, gap + reach)

    def depth(self, gap: float) -> tuple:
        """How far (Ry) inside their bands ``Sigma_c`` is read for electrons and holes with a weight."""
        on, electron, energy = self.weight != 0.0, self.energy > 0.5 * gap, self.read_at(gap)
        return (float(max((energy - gap)[on & electron].max(initial=0.0), 0.0)),
                float(max((-energy)[on & ~electron].max(initial=0.0), 0.0)))


def _padded(matrix, n_rows: int, n_columns: int) -> np.ndarray:
    return np.pad(matrix, ((0, 0), (0, n_rows - matrix.shape[1]), (0, n_columns - matrix.shape[2])))


def rotated(stored, bands: Orbitals, mix, energy, first: int = 0) -> Orbitals:
    """``sum_i mix[k, i, a] |i>`` over ``bands``, as orbitals ``first ..``."""
    mesh, n, real = stored.mesh, mix.shape[2], bands.real_gamma and np.abs(mix.imag).max() < _REAL
    size = -(-n // mesh.size) * mesh.size
    mix = mix.real if real else mix
    n_b_pad = int(_rows_shape(bands)[1])
    with _temp_rows_ctx(bands) as b_rows:
        rows = combine(device_face(_padded(np.swapaxes(mix, 1, 2), size, n_b_pad), mesh), b_rows, mesh)
    if real:
        return make_real_gamma_orbitals(rows, stored.spheres, np.pad(np.asarray(energy, float), ((0, 0), (first, 0))), first, n,
                                        stored.prep.meta, mesh)
    partner = stored.spheres.partner
    return Orbitals(rows, at_points(rows, stored.spheres, stored.prep.meta, mesh),
                    np.asarray(energy, float)[:, np.minimum(np.arange(size), n - 1)], first, n,
                    None if partner is None else split(rows, everywhere(partner, mesh), mesh))


def _diagonal(face) -> np.ndarray:
    """The real diagonal of a face, on every host."""
    from common.collectives import gather_to_host
    return np.real(np.einsum("knn->kn", np.asarray(gather_to_host(face))))


def _on_rows(values, rows, mesh):
    return rows * everywhere(np.asarray(values), mesh)[..., None]


def across_the_gap(between, rho, slope, u, energy, filled) -> np.ndarray:
    """``mixing[m, n]`` of filled with empty bands, as :meth:`gw.forces.bands.Backward.rotation` takes it, for an exciton
    whose holes are made of filled bands alone and whose electrons of empty ones.

    ``|dn> = sum_m |m><m|dH|n> / (e_n - e_m)`` of the DFT orbitals turns the two spaces into each other.  ``Omega`` gains
    ``[H_QP, rho]`` from it, where ``between`` is the part of ``H_QP`` between the spaces, and ``slope`` from exchange and
    attraction, ``<m'|Q_n'> - <n'|Q_m'>^*`` between quasiparticle states; ``u``: ``<band|state>``; energies in Ry.
    """
    gap = filled[:, None] != filled[None, :]
    d = energy[:, None, :] - energy[:, :, None]
    active = gap & (np.abs(d) > _SAME_ENERGY)
    gain = between @ rho - rho @ between + u @ np.where(gap, slope, 0.0) @ np.conj(np.swapaxes(u, 1, 2))
    return np.where(active, gain / np.where(active, d, 1.0), 0.0)


def follow(work, kernel: Kernel, states: States, window: Orbitals, phase, outer: Outer, terms, z, pulls, row: int,
           first_power: int, back: Backward, own_orbitals: float, captured: dict) -> tuple:
    """``(Slope of the omitted bands, chi of the states, (window, its chi))``: ``Omega`` at fixed ``rho``.

    ``window, states, phase``: of :meth:`States.window`; ``outer``: the states ``a``, with what the xc potential leaves on
    them; ``terms``: the stored bands' for these states.
    ``own_orbitals``: largest relative difference between the orbitals of this run and those of ``kernel``;
    ``captured``: see :meth:`gw.forces.bands.Backward.add`.
    """
    from common.collectives import gather_to_host
    from common.host_spill import safe_delete
    from .energies import _following, _outer_slope, _weights
    prep, stored, mesh = work.prep, work.stored, work.prep.mesh
    n_k, n = len(prep.energy), states.mix.shape[1]
    u = phase[..., None] * kernel.rotation                          # <band|quasiparticle state>
    with work.closure.aside():
        back.add(terms, z, outer, capture_y=captured)
    # The omitted bands, with the bands of the window and the diagonal of rho.
    p, _ = _weights(prep)
    tail = Outer(window, mesh)
    mine = _outer_slope(work, power_terms(prep.energy - prep.shift, p, first_power), z, pulls, row, tail, window.pad(p) / n_k, back)
    # The energies at which Sigma_c is read are <a|H|a> and <i|H|i>.
    def _scaled_rows(x):
        with _temp_rows_ctx(x.orbitals) as x_rows:
            return _on_rows(0.5 * _diagonal(x.mixing) * x.orbitals.live, x_rows, mesh)

    chi_states, chi = _scaled_rows(outer), _scaled_rows(tail)
    # Exchange and attraction: slopes on the quasiparticle states of the exciton.
    size = int(_rows_shape(window)[1])
    qp = rotated(stored, window, u, kernel.rotation_energy, states.first)
    opened = None
    try:
        opened = kernel.opened(qp, stored.spheres, prep.meta.mu_basis, mesh)
        expected = kernel.on_rows(qp, kernel.virial, 1)
        with _temp_rows_ctx(qp) as qp_rows:
            error = np.abs(row_products(qp_rows, opened, mesh) - expected).max() / max(float(np.abs(expected).max()), 1.0e-30)
            if not error < own_orbitals:
                raise ValueError(
                    f"GATE exciton_gradient_orbitals: got: slopes in {kernel.path} that fit the quasiparticle states of this run "
                    f"to {error:.0e}; want: {own_orbitals:.0e}; why: they belong to single orbitals, phases included; fix: a BSE "
                    "run on the restart file and the qp_rotations_file of this GW run, with the same WFN and centroids.")
            r = np.asarray(gather_to_host(overlaps(qp_rows, opened, mesh)))[:, :n, :n]
        e, state = kernel.rotation_energy, states.first + np.arange(n)
        inside = (state >= kernel.first) & (state < kernel.stop)
        kind = np.where(inside, np.where(state < prep.n_occ, 1, 2), 0)                  # hole, electron, none of the exciton's
        d = e[:, None, :] - e[:, :, None]
        other, across = (kind[:, None] != kind[None, :]) & (np.abs(d) > _SAME_ENERGY), 0.0
        slope = r - np.conj(np.swapaxes(r, 1, 2))
        if kernel.rotation_between is not None:
            filled = state < prep.n_occ
            rho = (states.mix * states.weight[:, None, :]) @ np.conj(np.swapaxes(states.mix, 1, 2))
            between = phase[:, :, None] * kernel.rotation_between * np.conj(phase[:, None, :])
            across, other = across_the_gap(between, rho, slope, u, prep.energy[:, state], filled), other & (
                filled[:, None] == filled[None, :])
            prep.receipt["mixing_across"] = float(np.abs(across).max())
        mixing = np.where(other, slope / np.where(other, d, 1.0), 0.0)
        mixing = u @ mixing @ np.conj(np.swapaxes(u, 1, 2)) + across
        chi = chi + back.rotation(window, device_face(_padded(mixing, size, size), mesh))
        prep.receipt["mixing_outside"] = float(np.abs(mixing).max())
        # What leaves the window: every state is a sum of its bands.
        tail.open = tail.open + combine(device_face(_padded(np.conj(states.mix), size, outer.open.shape[1]), mesh), outer.open, mesh)
        tail.open = tail.open + combine(device_face(_padded(np.conj(u), size, opened.shape[1]), mesh), opened, mesh)
    finally:
        safe_delete(_raw_rows(qp), qp.points, _raw_split(qp), opened)
    return mine, chi_states, (window, chi + _following(work, tail, back))
