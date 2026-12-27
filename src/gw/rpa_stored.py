"""The stored bands' part of the RPA force: one response function per band.

Everything the stored bands contribute to ``E_c`` is a sum of separable terms

    L = (1/N_k) sum_q sum_k sum_ia  f(E_i) g(E_a)  <a,k+q| F |i,k> X_q <F i,k|a,k+q> ,

one per decaying exponential and, for the subtraction in the closure moments, one per power of
``E_a - E_i`` (:mod:`gw.rpa_algebra`).  Its derivative has three parts:

* ``f(E_i) sum_a g(E_a) ...`` acting on ``psi_i``: the right-hand side ``R_i`` of the response of an
  occupied orbital.  One leg of the pair is the varied orbital, whose products were never fitted
  by the interpolation vectors, so this leg is evaluated on the FFT grid;
* the rotation of the stored bands among themselves, ``D``; the same for the occupied ones;
* occupied bands as final states (powers only): the part of ``R`` outside the stored bands.

They are returned as orbitals: ``dE = sum_n 2 Re <psi_n|dH|chi_n> + sum_i 2 Re <dpsi_i|R_i>``.
Cost per term: a few products ``N_mu N_G N_band`` and ``N_mu`` transforms of the k-grid times the FFT
grid; plus ``N_mu^2 N_G`` per matrix ``X``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from common import collectives, timing

from . import band_tail as bt, band_tail_algebra as algebra
from .rpa_algebra import N_POWERS
from .rpa_rows import (
    Orbitals, Sandwich, add_rotation, combine, grid_place, load_orbitals, overlaps, read_spheres)


@dataclass
class Response:
    """Rows ``(n_k, n, n_G)`` that contract with a change of the Hamiltonian."""

    spheres: object
    occupied: Orbitals
    bands: Orbitals
    chi_occupied: jax.Array             # of the occupied bands
    chi: jax.Array                      # of all stored bands
    rhs: jax.Array                      # R_i
    value: float                        # sum of the terms, for a check


def _terms(rule, levels, bands: Orbitals, occupied: Orbitals, n_occ: int):
    """``(matrix, f, f', g, g')``: weights of the occupied and of the stored bands."""
    e_i, e_a = occupied.energy - levels.top_ry, bands.energy - levels.top_ry
    live_i, live_a = occupied.live[None] * 1.0, bands.live[None] * 1.0
    empty = live_a * (np.arange(e_a.shape[1]) >= n_occ)
    for j, tau in enumerate(rule.tau):
        f = live_i * np.exp(np.minimum(e_i, 0.0) * tau)
        g = empty * np.exp(-np.maximum(e_a, 0.0) * tau)
        yield j, f, tau * f, g, -tau * g
    for kappa in range(N_POWERS):
        for m in range(kappa + 1):
            c, p = float(comb(kappa, m)) * live_i, kappa - m
            yield (len(rule.tau) + kappa, c * (-e_i) ** p, -p * c * (-e_i) ** max(p - 1, 0),
                   live_a * e_a**m, m * live_a * e_a ** max(m - 1, 0))


def stored_response(energy, wfn, meta, mesh_xy, *, lap=None) -> Response:
    """``energy`` is a :class:`gw.rpa_energy.RpaEnergy` with its derivative weights."""
    lap = lap or bt.Laps({})
    levels, fields, n_k = energy.levels, energy.potentials, len(energy.levels.band_energy)
    n_occ = int(np.flatnonzero((levels.occupation > 1e-10).any(axis=0)).max()) + 1
    spheres = read_spheres(wfn, meta)
    scale = 1.0 / np.sqrt(np.prod(spheres.grid))
    occupied, bands = (load_orbitals(wfn, spheres, levels.band_energy, n, meta, mesh_xy, scale=scale)
                       for n in (n_occ, levels.n_stored))
    to_points = [collectives.transpose_xy(o.points, mesh_xy) for o in (occupied, bands)]
    f_rows = jnp.concatenate([collectives.restore_from_host(f) for f, _ in energy.fields])
    run = Sandwich(spheres, fields.q, np.moveaxis(fields.g, 1, 2), fields.live,
                   grid_place(fields.q, spheres.kgrid), mesh_xy)
    lap("orbitals")

    def zeros(like, n):
        return jnp.zeros_like(like, shape=(like.shape[0], n, n))
    d_bands = zeros(bands.points, bands.rows.shape[1])
    d_occ = zeros(occupied.points, occupied.rows.shape[1])
    rhs, final, value, loaded = 0.0, 0.0, 0.0, (None, None)
    for c, f, df, g, dg in _terms(energy.rule, levels, bands, occupied, n_occ):
        if energy.stored[c] is None:
            continue
        if loaded[0] != c:
            half = energy.stored[c].materialize_device(consume=False)
            loaded = c, combine(half, f_rows, mesh_xy, conj=True)
            del half
        inner = combine(to_points[0] * jnp.asarray(f)[:, None], occupied.rows, mesh_xy, conj=True)
        outer = combine(to_points[1] * jnp.asarray(g)[:, None], bands.rows, mesh_xy, conj=True)
        t, y = run(loaded[1], inner, outer)
        del inner, outer
        q_i = combine(occupied.points, y, mesh_xy)
        t_a = combine(bands.points, t, mesh_xy)
        o_i, o_a = overlaps(occupied.rows, q_i, mesh_xy), overlaps(bands.rows, t_a, mesh_xy)
        d_occ = add_rotation(d_occ, o_i, occupied.energy, f, df, mesh_xy)
        d_bands = add_rotation(d_bands, o_a, bands.energy, g, dg, mesh_xy)
        value += float((algebra.diagonal(o_i, mesh_xy) * f).sum()) / n_k
        rhs = rhs + q_i * (jnp.asarray(f) / n_k)[..., None]
        if c >= len(energy.rule.tau):
            weight = g[:, :occupied.rows.shape[1]] * occupied.live / n_k
            final = final + combine(occupied.points, t, mesh_xy) * jnp.asarray(weight)[..., None]
        del t, y, q_i, t_a, o_i, o_a
    lap("stored bands", rhs, d_bands)

    def response(d, orbitals):
        return combine(algebra._herm_program(mesh_xy)(d), orbitals.rows, mesh_xy,
                       conj=True) * (0.5 / n_k)
    # Final states: what D holds already, their mixing with stored bands, is taken out.
    inside = overlaps(final, bands.rows, mesh_xy)
    rhs = rhs + final - combine(inside, bands.rows, mesh_xy, conj=True)
    out = Response(spheres, occupied, bands, response(d_occ, occupied), response(d_bands, bands),
                   rhs, value)
    lap("response orbitals", out.chi, out.rhs)
    return out

