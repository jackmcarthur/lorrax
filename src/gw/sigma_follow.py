"""The states of a density matrix move with the atoms: what a gradient at fixed states leaves out.

The energy

    J(R) = sum_mn P_mn <n| H_KS - V_xc + Sigma_x + [Sigma_c(e_m) + Sigma_c(e_n)] / 2 |m>

is read in the Kohn-Sham states ``n`` of the geometry ``R``, at their energies ``e_n``.  Its slope is

    dJ = (fixed states, fixed energies) + sum_n (dJ_c/de_n) de_n + sum_n 2 Re <dn|Q_n>,
    Q_n = sum_m P_mn H_GW |m>.

``dn`` and ``de_n`` belong to the change of the Kohn-Sham Hamiltonian alone.  So both terms are again
a one-body matrix against ``dH_KS``, plus sources ``R_i`` for the occupied orbitals, whose response is
solved once for everything (:mod:`gw.rpa_relaxation`).  No self-consistency beyond that of the DFT run
enters: ``J`` is a function of the positions, and its complete slope sums to zero over the atoms.

Between two bands ``m, n`` of the same occupation the matrix is
``(<m|Q_n> - <n|Q_m>^*) / (e_n - e_m)``; a pair of an occupied and an empty state goes to ``R_i``; what
an empty state mixes with above the stored bands is one more linear solve.
"""
from __future__ import annotations

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax

from common.log import get_logger

from .rpa_forces import exchange_action
from .rpa_rows import _FACE, _REP, _compiled, _everywhere, combine, overlaps
from .sigma_density import _face, density_action

log = get_logger(__name__)

#: States closer than this (Ry) count as degenerate: only their common slope is defined.
_DEGENERATE = 1.0e-5


@lru_cache(maxsize=4)
def _rotation_program(mesh):
    def local(odd, energy, filled, slope):
        rows, cols = (lax.axis_index(s) * n + jnp.arange(n)
                      for s, n in zip(("x", "y"), odd.shape[1:]))
        d = energy[:, cols][:, None, :] - energy[:, rows][:, :, None]
        same = (filled[rows][:, None] == filled[cols][None])[None]
        diagonal = (rows[:, None] == cols[None])[None]
        near = (jnp.abs(d) < _DEGENERATE) & same & ~diagonal
        lost = lax.pmax(jnp.max(jnp.where(near, jnp.abs(odd), 0.0)), ("x", "y"))
        use = same & ~near & ~diagonal
        t = jnp.where(use, -2.0j * odd / jnp.where(use, d, 1.0), 0.0)
        return t + jnp.where(diagonal, slope[:, rows][:, :, None], 0.0), lost
    return _compiled(mesh, local, (_FACE, _REP, _REP, _REP), (_FACE, _REP))


def _outside(states, x):
    """The part of rows that lies above all stored bands."""
    bands, mesh = states.bands.rows, states.mesh
    return x - combine(overlaps(x, bands, mesh), bands, mesh, conj=True)


def _solve_above(states, problem, source, energy, *, tol=1.0e-7, max_steps=100):
    """``(H - e_n) x_n = source_n`` above the stored bands, by conjugate gradients."""
    shift = jnp.asarray(energy)[..., None]

    def apply(x):
        return _outside(states, states.hamiltonian(x, 0.0) - x * shift)
    r = _outside(states, source)
    x, first = jnp.zeros_like(r), problem.dot(r, r)
    if first == 0.0:
        return x, 0
    y = _outside(states, r * problem.inverse)
    p, old, steps, size = y, problem.dot(r, y), 0, first
    while size > tol**2 * first and steps < max_steps:
        q = apply(p)
        step = old / problem.dot(p, q)
        x, r = x + step * p, r - step * q
        y = _outside(states, r * problem.inverse)
        new, size, steps = problem.dot(r, y), problem.dot(r, r), steps + 1
        p, old = y + (new / old) * p, new
    if not size <= tol**2 * first:
        raise ValueError(
            f"GATE sigma_follow_converged: got: a residual of {np.sqrt(size / first):.1e} after {steps} "
            f"steps; want: {tol:.0e}; why: an empty state mixes with everything above the stored "
            "bands; fix: raise number_bands.")
    return x, steps


def moving_states(result, problem, *, one_body: bool, exchange: bool) -> tuple:
    """``(chi, R)``: ``dJ = sum_n 2 Re <psi_n|dH_KS|chi_n> + sum_i 2 Re <dpsi_i|R_i>`` beyond fixed states.

    Rows over the stored bands and over the occupied orbitals.  ``Sigma_c`` is always in it;
    ``one_body`` and ``exchange`` as in :func:`gw.sigma_density.density_gradient`.
    """
    from .band_tail_algebra import _herm_program
    prep, states, ext = result.preparation, result.states, result.external
    mesh, bands, occupied = prep.mesh, states.bands, states.occupied
    (n_k, n), n_b, n_o = ext.density.shape[:2], bands.rows.shape[1], occupied.rows.shape[1]
    n_occ = occupied.count
    energy = ext.orbitals.energy                                    # of the bands, Ry
    q, slope = density_action(result, slopes=True)
    if one_body:
        q = q + ext.mixed(ext.rows, energy[:, :, None]) - ext.mixed(problem.local(problem.xc(),
                                                                                  ext.rows))
    if exchange:
        q = q + ext.mixed(exchange_action(prep, states, ext.orbitals))
    empty = (np.arange(n) >= n_occ) * 1.0

    def placed(rows, count, keep):
        """Rows of the first states as rows of a longer or shorter set."""
        one = np.tile(np.eye(count, n) * keep, (n_k, 1, 1))
        return combine(_face(_everywhere(one + 0j, mesh), mesh), rows, mesh)
    # Mixing of bands with the same occupation, and the energies on the diagonal.
    g = overlaps(bands.rows, placed(q, n_b, np.ones(n)), mesh)      # <m|Q_n>
    diagonal = np.zeros((n_k, n_b))
    diagonal[:, :min(n, n_b)] = slope[:, :n_b]
    t, lost = _rotation_program(mesh)(
        _herm_program(mesh)(1.0j * g), *(_everywhere(a, mesh) for a in (
            bands.energy, np.arange(n_b) < n_occ, diagonal)))
    lost = float(lost.addressable_data(0))
    if lost > 1.0e-4 * np.abs(ext.density).max():
        log.warning(
            f"moving states: the density matrix treats degenerate bands differently ({lost:.1e} Ry); "
            "the slope of one of them alone is not defined and their mixing is left out.")
    chi = 0.5 * combine(t, bands.rows, mesh, conj=True)
    # Empty states with everything above the stored bands.
    above, steps = _solve_above(states, problem, -1.0 * q * jnp.asarray(empty)[None, :, None], energy)
    chi = chi + placed(above, n_b, empty)
    # Occupied with empty states: through the response of the occupied orbitals.
    mixed = overlaps(occupied.rows, q * jnp.asarray(empty)[None, :, None], mesh)
    rhs = placed(q, n_o, 1.0 - empty) - combine(mixed, ext.rows, mesh, conj=True)
    prep.receipt.update(steps_above=steps)
    return chi, rhs
