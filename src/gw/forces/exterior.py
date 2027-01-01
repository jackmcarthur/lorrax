"""Two omitted transitions outside of the interpolation space, in the RPA correlation energy and in its slope.

``E_c`` of :mod:`gw.forces.energies` is made of the response ``K`` between the interpolation vectors.  The product of an
occupied and an omitted state is not fitted, and a part of it lies outside of the space ``P`` of these vectors.  Beyond
``P`` the screening is a few per cent, so the second order in the interaction is enough (docs/theory/rpa-forces.md,
section 6a).  With ``d mu(x)`` the measure of all transitions between Coulomb-normalized plane waves,

    E_out = -(g_s^2 / 2 N_k) sum_q int int { Tr[d mu(x) d mu(x')] - Tr[P d mu(x) P d mu(x')] } / (x + x') ,

the direct second-order energy of all pairs of transitions minus that of the pairs inside ``P``.  The numerator is zero
where one of the two products is fitted, so the sums run over all states, and completeness leaves the moments of the
pair energy ``s = x + x'``,

    t_p = sum_q w_q sum_{l+m=p} binom(p, l) { Tr[C_l C_m] - Tr[P C_l P C_m] },    p = 0, 1, 2,

with the closures ``C_l`` of the occupied states for a local Hamiltonian: the density and the kinetic-energy density
alone.  This is the term of :mod:`gw.band_tail_outside` with the occupied states in the place of the external one, and
its routines make it: the full trace is a convolution on the FFT grid, the part inside ``P`` a trace of the local
closure moments of :func:`gw.band_tail_fields.moment_program`.  ``1/s`` is the polynomial of
:func:`gw.band_tail_outside.inverse_mean`; both electrons start in occupied orbitals now, so both widths are the
kinetic energy of an occupied orbital where two of them meet, and the next order counts 2/3 as much as in the
self-energy (the series of ``ln(1 + K) - K`` against that of ``K / (1 + K)``).  Nothing is fitted.

Slope.  The energy is a function of eight numbers, each a functional of the density ``rho`` and of
``tau_ab = Re d_a psi* d_b psi`` of the occupied orbitals at fixed interpolation vectors.  Its derivative is therefore a
local potential and a tensor on the grid, ``dE = sum_r [v d rho + w_ab d tau_ab]``.  The closure pass of
:mod:`gw.forces.closure` reads a table of exactly these channels orbital by orbital, so the term joins that table:
the full trace and the numbers of the polynomial as grids (:func:`gw.band_tail_outside.add_to_table`), the part
inside ``P`` as one more pull of matrices between the fields, read with the local Hamiltonian only (:meth:`Exterior.pulls`,
:meth:`Exterior.into_table`).  The slope of the polynomial in its own numbers is taken by differences of the closed form.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import PartitionSpec as P
from lxkit import ordered_psum

from common.host_spill import safe_delete
from common.log import get_logger

from .. import band_tail_algebra as algebra, band_tail_fields as btf, band_tail_outside as bto
from ..band_tail_moments import N_LEFT
from ..wave_rows import compiled

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_ROW = P(None, ("x", "y"), None)
_G_SHARD = P(("x", "y"), None)
_G_TABLE = P(("x", "y"), None, None, None)
#: Third over second order of ``ln(1 + K) - K`` for one pole, over that of ``K / (1 + K)`` in the self-energy.
THIRD_ORDER = 2.0 / 3.0
#: The numbers the closed form is made of: moments of the pair energy outside the space, and grid sums of the density.
NUMBERS = ("t0", "t1", "t2", "meet", "meet2", "kinetic_meet", "count", "kinetic")
#: Relative step of the differences that give the slope of the closed form in its numbers.
_STEP = 1.0e-5
#: Orbital functions of the local Hamiltonian among the ``N_LEFT`` of a table: all but ``p = -V_NL psi``.
_LOCAL = (0, 2, 3, 4)


def _local_rows() -> np.ndarray:
    """Which rows of a pull accumulator a purely local Hamiltonian reads, ``(ACC_G_ROWS,)`` of 0 and 1.

    Row 0 is ``t_0``, rows 1 to 5 are ``t_1`` by orbital function, the next 25 ``t_2`` by left and orbital function
    (:func:`gw.band_tail_fields._pull_channels`).  The function ``p`` stands for the nonlocal potential.
    """
    keep = np.zeros(btf.ACC_G_ROWS, dtype=np.float64)
    keep[0] = 1.0
    for j in _LOCAL:
        keep[1 + j] = 1.0
        for i in _LOCAL:
            keep[1 + N_LEFT + N_LEFT * i + j] = 1.0
    return keep


def closed_form(numbers, *, high: float, volume: float, spin: float) -> tuple:
    """``(E_out in Ry, details)`` from the :data:`NUMBERS`; ``high``: pair energy at the largest wave vector (Ha).

    The moments ``t_p`` are in powers of Ry, the grid sums as :func:`gw.band_tail_outside._whole_tables_program` makes
    them.  As in :meth:`gw.band_tail_outside.OutsideTerm.finish`, with the occupied orbitals for both electrons.
    """
    t0, t1, t2, meet, meet2, kin_meet, count, kin = (float(x) for x in numbers)
    here = max(0.5 * kin_meet / max(meet, 1.0e-30), 0.0)            # <p^2>/2 of an occupied orbital where two meet
    average = max(0.5 * kin / max(count, 1.0e-30), 0.0)
    low = (0.5 * t1 / t0) ** 2 / high                               # mean of q^(-3/2) on [low, high]: their geometric mean
    width = min(2.0 / 3.0 * 2.0 * here, 0.5 * low)
    density = max(spin * meet2 / max(meet, 1.0e-30) / volume, 0.0)
    ratio = THIRD_ORDER * max(bto.next_order(density, low, 2.0 * here, average), 0.0)
    c = np.array([1.0 / high, 0.0, 0.0]) if low >= 0.99 * high else bto.inverse_mean(low, high, width)
    c = c / (1.0 + ratio) * 0.5 ** np.arange(1, 4)                  # 1/s and s^p in Ry
    energy = -0.5 * spin**2 * float(c @ np.array([t0, t1, t2]))
    return energy, dict(low_ha=low, width_ha=width, kinetic_ha=(here, average), next_order=ratio, coefficients=c)


def closed_form_slope(numbers, **fixed) -> np.ndarray:
    """``dE_out / d number`` by central differences of :func:`closed_form`, which is smooth in all of them."""
    x, g = np.asarray(numbers, dtype=np.float64), np.zeros(len(numbers))
    for j in range(len(x)):
        h = _STEP * abs(x[j]) if x[j] != 0.0 else _STEP
        up, down = x.copy(), x.copy()
        up[j], down[j] = x[j] + h, x[j] - h
        g[j] = (closed_form(up, **fixed)[0] - closed_form(down, **fixed)[0]) / (2.0 * h)
    return g


@lru_cache(maxsize=4)
def _traces_program(mesh, n_first: int):
    """The faces of :func:`btf.moment_program` ``with_local`` of one q, taken apart.

    ``(moments of the sets, [C_1, C_2], numbers)``: the numbers are ``Tr[C_0 C_0]``, ``2 Tr[C_0 C_1]``,
    ``2 Tr[C_0 C_2] + 2 Tr[C_1 C_1]`` and the trace of ``P``, times the weight of the q.  ``C_0`` is ``M_0`` itself.
    """
    def local(faces, field, coulomb, weight):
        c0, c1, c2 = faces[0], faces[n_first], faces[n_first + 1]

        def trace(a, b):
            return jnp.sum(a.real * b.real + a.imag * b.imag)
        inverse = jnp.where(coulomb > 0.0, 1.0 / jnp.where(coulomb > 0.0, coulomb, 1.0), 0.0)
        numbers = jnp.stack([trace(c0, c0), 2.0 * trace(c0, c1), 2.0 * (trace(c0, c2) + trace(c1, c1)),
                             jnp.sum((field.real**2 + field.imag**2) * inverse)])
        return faces[:n_first], jnp.stack([c1, c2]), weight * ordered_psum(numbers, ("x", "y"))
    rep = P()
    return compiled(mesh, local, (_FACE, _BY_ROW, rep, rep), (_FACE, _FACE, rep))


@lru_cache(maxsize=2)
def _second_program():
    """``t_2`` of the full trace from the tables of :func:`gw.band_tail_outside._whole_tables_program`."""
    def run(t, density):
        twice = jnp.asarray([1.0 if a == b else 2.0 for a, b in bto._PAIRS])
        return (jnp.vdot(density[0], t[2]) + jnp.sum(twice * jnp.sum(density[1:] * t[3:], axis=1))) / t.shape[1]
    return jax.jit(run)


@lru_cache(maxsize=4)
def _even_program(grid: tuple):
    """Kernels ``(n, n_r)`` made even in r.

    A sum over q that holds the opposite of every q gives even kernels by itself.  One over a wedge gives the same
    energy, because both factors are the same density, but not the same slope.
    """
    def run(kernels):
        k = kernels.reshape(-1, *grid)
        return (0.5 * (k + jnp.roll(jnp.flip(k, axis=(1, 2, 3)), 1, axis=(1, 2, 3)))).reshape(kernels.shape)
    return jax.jit(run)


@lru_cache(maxsize=4)
def _grids_program(mesh):
    """``dE / d rho``, a row of zeros and ``dE / d tau_ab`` on the grid ``(8, n_r)``, as :func:`bto.add_to_table` takes them.

    ``t (9, n_r)``: the full trace's tables; ``density (7, n_r)``; ``g (8,)``: the slope of the closed form in its
    :data:`NUMBERS`.  A table counts ``tau_ab`` and ``tau_ba`` separately, so the six rows are those of one of them.
    """
    def local(t, density, g):
        rho, n_r = density[0], int(density.shape[1])
        trace = density[1] + density[4] + density[6]
        v = 2.0 * (g[0] * t[0] + g[1] * t[1] + g[2] * t[2]) + 2.0 * g[3] * rho + 3.0 * g[4] * rho * rho + g[5] * trace + g[6]
        w = (2.0 * g[2] * t[3:]).at[jnp.asarray((0, 3, 5))].add((g[5] * rho + g[7])[None])
        return jnp.concatenate([v[None], jnp.zeros_like(v)[None], w]) / n_r
    rep = P()
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(rep, rep, rep), out_specs=rep, check_vma=False))


@lru_cache(maxsize=4)
def _local_table_program(mesh):
    """An accumulated pull with the rows a local Hamiltonian reads, and no others."""
    return jax.jit(shard_map(lambda table, keep: table * keep[None, :], mesh=mesh, in_specs=(_G_SHARD, P()),
                             out_specs=_G_SHARD, check_vma=False))


@lru_cache(maxsize=4)
def _sum_program(mesh):
    return jax.jit(shard_map(lambda a, b: a + b, mesh=mesh, in_specs=(_G_TABLE, _G_TABLE), out_specs=_G_TABLE,
                             check_vma=False))


class Exterior:
    """Collects the term over q while the closure moments are made; then its value, and what its slope needs."""

    def __init__(self, prep, potentials, crystal, local):
        self.prep, self.mesh, self.potentials, self.local = prep, prep.mesh, potentials, local
        self.spin, self.volume = float(prep.g_s), float(prep.meta.cell_volume)
        self.density = bto.extract_density_tau(crystal.sets[0], self.mesh)
        self.whole = self.inside = self.grids = self.slope = None
        self.count, self.energy, self.value = 0.0, 0.0, 0.0

    def release(self) -> None:
        """Release the device arrays and the matrices that wait."""
        safe_delete(self.density, self.whole, self.inside, self.grids)
        self.density = self.whole = self.inside = self.grids = self.potentials = None
        local, self.local = self.local, None
        if local is not None:
            local.release()

    def add(self, iq: int, f, waves, faces, n_first: int, writer=None):
        """One q: the moments of the sets from the ``faces`` of :meth:`Potentials.closure` ``with_local``.

        The local closures ``C_1, C_2`` wait in ``self.local`` for the slope.
        """
        from common.collectives import replicate_to_mesh
        fields, weight = self.potentials, float(self.prep.q_weight[iq])
        v = np.where(fields.live[iq], fields.v[iq], 0.0)
        v_dev, w_dev = replicate_to_mesh(v, self.mesh), replicate_to_mesh(np.float64(weight), self.mesh)
        try:
            moments, local, inside = _traces_program(self.mesh, int(n_first))(faces, f, v_dev, w_dev)
            whole = bto._whole_program(fields.plan)(waves.second, waves.index, v_dev, w_dev)
        finally:
            safe_delete(v_dev, w_dev)
        safe_delete(faces)
        for name, new in (("inside", inside), ("whole", whole)):
            old = getattr(self, name)
            setattr(self, name, new if old is None else old + new)
            if old is not None:
                safe_delete(old, new)
        self.count += weight * float(np.count_nonzero(v > 0.0))
        for kappa in range(2):
            self.local.put(kappa, range(iq, iq + 1), local[kappa:kappa + 1], writer=writer)
        safe_delete(local)
        return moments

    def finish(self) -> float:
        """After the last q: the energy (Ry per cell), the slope of the closed form and the grids of :func:`_grids_program`."""
        from common.collectives import replicate_to_mesh
        prep, grid = self.prep, tuple(int(x) for x in self.potentials.plan.fft_grid)
        whole = _even_program(grid)(self.whole)
        t, sums = bto._whole_tables_program(grid)(whole, self.density, self.density)
        safe_delete(whole)
        t0_whole, t1_whole, meet, meet2, kin_meet, _, count, kin = (float(x) for x in np.asarray(sums))
        t2_whole = float(_second_program()(t, self.density))
        t0_in, t1_in, t2_in, rank = (float(x) for x in np.asarray(self.inside))
        total = max(float(np.sum(prep.q_weight)), 1.0e-30)
        rank, charges = rank / total, self.count / total
        high = (6.0 * pi**2 * max(charges, 0.0) / self.volume) ** (2.0 / 3.0)
        numbers = np.array([t0_whole - t0_in, t1_whole - t1_in, t2_whole - t2_in, meet, meet2, kin_meet, count, kin])
        receipt = dict(rank=round(rank, 1), charges=round(charges, 1), high_ha=round(high, 3),
                       whole=(t0_whole, t1_whole, t2_whole), inside=(t0_in, t1_in, t2_in))
        try:
            if (not np.isfinite(numbers).all() or numbers[0] <= 1.0e-12 * max(t0_whole, 0.0) or numbers[1] <= 0.0
                    or high <= 0.0):
                receipt.update(energy_ry=0.0, skipped_reason="space_complete")
                return 0.0
            fixed = dict(high=high, volume=self.volume, spin=self.spin)
            self.energy, detail = closed_form(numbers, **fixed)
            self.slope = closed_form_slope(numbers, **fixed)
            # What the slope's functional gives for the orbitals themselves: every number is homogeneous in them.
            self.value = float(self.slope @ (np.array([2.0, 2.0, 2.0, 2.0, 3.0, 2.0, 1.0, 1.0]) * numbers))
            g_dev = replicate_to_mesh(self.slope, self.mesh)
            try:
                self.grids = _grids_program(self.mesh)(t, self.density, g_dev)
            finally:
                safe_delete(g_dev)
            receipt.update(energy_ry=self.energy, low_ha=round(detail["low_ha"], 3), width_ha=round(detail["width_ha"], 3),
                           kinetic_ha=tuple(round(x, 3) for x in detail["kinetic_ha"]),
                           next_order=round(detail["next_order"], 4),
                           coefficients=[float(x) for x in detail["coefficients"]],
                           moments=tuple(float(x) for x in numbers[:3]))
            return self.energy
        finally:
            prep.receipt["exterior"] = receipt
            safe_delete(t, sums, self.density, self.whole, self.inside)
            self.density = self.whole = self.inside = None

    @property
    def active(self) -> bool:
        """Whether the term has a slope: not where the space holds every plane wave of the interaction."""
        return self.slope is not None

    def pulls(self, iq: int):
        """``s (4, nu, mu)`` of one q: what multiplies the changes of ``C_0, C_1, C_2`` inside the space, and zeros.

        ``t_p`` inside counts with the opposite sign, and the traces are quadratic in the closures.
        """
        rows, ops = range(iq, iq + 1), algebra.face_ops(self.mesh)
        c = [self.prep.closure.get(0, rows), self.local.get(0, rows), self.local.get(1, rows)]
        k = -2.0 * float(self.prep.q_weight[iq]) * self.slope[:3]
        parts = [ops.lin((k[0], c[0]), (k[1], c[1]), (k[2], c[2])), ops.lin((k[1], c[0]), (2.0 * k[2], c[1])),
                 ops.lin((k[2], c[0])), ops.lin((0.0, c[0]))]
        s = jnp.concatenate(parts)
        safe_delete(*c, *parts)
        return s

    def into_table(self, table_g, acc, crystal):
        """The closure's table in plane waves with the term in it; ``acc``: the pull of :meth:`pulls` over all q."""
        from common.collectives import replicate_to_mesh
        mesh = self.mesh
        keep = replicate_to_mesh(_local_rows(), mesh)
        try:
            local = replace(acc, table=_local_table_program(mesh)(acc.table, keep))
        finally:
            safe_delete(keep, acc.table)
        inside, constant = btf.finish_and_fold_pull_g_program(mesh, crystal.g_grid, False, with_constant=True)(
            local, None, np.float64(crystal.long_waves))
        joined = _sum_program(mesh)(table_g, inside)
        safe_delete(table_g, inside, constant)
        try:
            return bto.add_to_table(joined, self.grids, crystal.g_grid, crystal.g_tables, mesh)
        finally:
            safe_delete(joined)
