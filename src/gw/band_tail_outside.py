"""Products outside of the interpolation space: omitted internal electron times omitted transition.

Every sum over omitted states in :mod:`gw.band_tail` is taken between the interpolation
vectors.  The products of two omitted states are not fitted, and a part of their Coulomb
interaction lies outside of that space ``P`` (docs/theory/band-tail.md, section 5a).  At
momentum transfers beyond the space the screening is a few per cent, so the second order in
the interaction is enough,

    Sigma_out(n) = -(g_s / N_k^2) sum_q sum_{j, ia} [|<nj|v|ia>|^2 - |<nj|P v P|ia>|^2] / (X_j + x_ai) .

The numerator vanishes when j or a is a stored band, so both sums run over ALL states, and
completeness leaves the moments of the pair energy ``s = X_j + x_ai``,

    t_p(n) = sum_q sum_{l+m=p} binom(p, l) { Tr[A_l C_m] - Tr[P A_l P C_m] },   p = 0, 1, 2,

with the closures ``A_l`` of the external state and ``C_m`` of the occupied ones.  For a local
Hamiltonian they contain the density and the kinetic-energy density alone (``D = Q - Q'``, Ry):

    A_0 = n(D),   A_1 = Q.Q' n(D),
    A_2 = [Q.Q' (Q^2 + Q'^2) - Q^2 Q'^2] n(D) + 4 Q_a Q'_b tau_ab(D),    tau_ab = Re d_a psi* d_b psi,

times ``(v_Q v_Q')^1/2``.  The mean of ``1/s`` follows from the three moments with the
distribution that free electrons have between the boundary of the space and the largest wave
vector of the fields, broadened by their own momenta (:func:`inverse_mean`); the next order in
the interaction is a ratio to this term (:func:`next_order`).  There is no parameter.

Nothing is stored per state.  The result is a local potential for ``|psi_n|^2`` and a tensor
for ``d_a psi* d_b psi``, summed over q, which the program of the internal electrons reads
together with its own tables (:func:`add_to_table`).
"""
from __future__ import annotations

from functools import lru_cache
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from lxkit import ordered_psum

from . import band_tail_fields as btf
from .wave_rows import apply_face_to_wave_rows, compiled, from_real_rows, padded, wave_chunks

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Channels of :meth:`btf.OrbitalSetG.to_rbox_66` that hold the density and ``tau`` (xx xy xz yy yz zz).
_DENSITY = (0, 9, 10, 11, 12, 13, 14)
_SYM = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
#: Rows of the accumulated tables: t_0, t_1, t_2 of the density, then t_2 of ``tau``.
N_ROWS = 9


def inverse_mean(low: float, high: float, width: float) -> np.ndarray:
    """``c`` with ``1/s ~ c_0 + c_1 s + c_2 s^2`` for the pair energies of nearly free electrons.

    The two electrons take up ``Q``.  Wave vectors ``Q^2 dQ`` and ``v^2 ~ Q^-4`` give the mean
    energies ``q`` the distribution ``q^(-3/2)`` on ``[low, high]``.  At fixed ``Q`` the f sum rule
    fixes the mean of ``s`` at ``q``, and the momenta of the two orbitals give it the variance
    ``width * q``; the gamma distribution has both and positive energies only.  ``c`` reproduces
    the mean of ``1/s`` for this distribution times any polynomial of second degree.
    """
    from math import lgamma, log
    x, w = np.polynomial.legendre.leggauss(160)
    u = 0.5 * (log(low) + log(high)) + 0.5 * (log(high) - log(low)) * x
    q = np.exp(u)
    k = q / width

    def moment(p):
        ratio = np.exp(p * log(width) + np.array([lgamma(y + p) - lgamma(y) for y in k]))
        return float(np.sum(w * q ** -0.5 * ratio))
    a = np.array([[moment(i + j) for j in range(3)] for i in range(3)])
    return np.linalg.solve(a, np.array([moment(i - 1) for i in range(3)]))


def next_order(density: float, low: float, pair: float, occupied: float) -> float:
    """Third over second order in the interaction, both between omitted states (Hartree units).

    ``K = 16 pi n / Q^4`` of the single-pole response, integrated over ``Q^2 > low`` with the
    weights of the two orders: ``9/28``.  The brackets are the same widths as in
    :func:`inverse_mean`, which count more in third order.  ``pair`` is the kinetic energy of the
    two electrons where they meet, ``occupied`` that of an average occupied orbital, ``density``
    the electron density seen by such a pair, ``int rho_n n^2 / int rho_n n``.
    """
    ratio = 9.0 / 28.0 * 16.0 * pi * density / low**2
    return ratio * (1.0 + 70.0 / 81.0 * (pair + occupied) / low) / (1.0 + 0.4 * pair / low)


def _weights(second):
    """``1, Q^2, -i Q_a, -i Q^2 Q_a`` of the plane waves from :class:`btf.Waves`: ``(8, n_G)``."""
    return jnp.concatenate([second[5:6], 0.5 * second[1:2], 0.5 * second[6:9], 0.25 * second[2:5]])


@lru_cache(maxsize=8)
def _projected_program(mesh, plan, block: int, paired: bool, r_super_cap: int):
    """``-Tr[P A_l P C_m]`` of one q as tables ``(9, n_r)``, and the trace of ``P``."""
    import runtime.tiles as _tiles
    p, n_r = int(mesh.shape["x"]), int(np.prod(plan.fft_grid))
    r_cap = btf._r_super_cap_bytes(r_super_cap)
    hoist_cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))

    def local(field, waves, density, face, coulomb, weight):
        f = field[0]
        if paired and not jnp.iscomplexobj(f):
            f = from_real_rows(f, waves.partner)
        n, n_g = f.shape
        w = _weights(waves.second)
        w_box = plan.scatter_to_compact(w, waves.index, compact_index=True)
        rho, tau = density[0], density[1:]

        def up(x, which):
            box = plan.scatter_to_compact(x, waves.index, compact_index=True)
            return plan.compact_to_rbox(
                box[None] * w_box[jnp.asarray(which)][:, None], norm="forward",
            ).reshape(len(which), int(x.shape[0]), n_r)

        def bubble(x):
            """``C_1 x, C_2 x``: ``(2, b, n_G)``."""
            u = up(x, tuple(range(8)))
            grad = u[2:5]
            stress = jnp.stack([sum(tau[_SYM[a][b]] * grad[b] for b in range(3)) for a in range(3)])
            d = btf._to_waves(jnp.concatenate([
                rho * grad, rho * u[5:8] + 4.0 * stress, (rho * u[1])[None]]), waves, plan)
            first = sum(jnp.conj(w[2 + a]) * d[a] for a in range(3))
            second = sum(jnp.conj(w[5 + a]) * d[a] + jnp.conj(w[2 + a]) * d[3 + a] for a in range(3))
            return jnp.stack([first, second - jnp.conj(w[1]) * d[6]])

        def right(x_s, _tiles_per, _rows, r_tile, width, _n_g_pad, _dtype):
            return lax.map(lambda x: jnp.moveaxis(padded(jnp.conj(bubble(x)), width), 1, 0),
                           x_s).reshape(r_tile, 2, -1)

        c12 = btf._moment_super_loop(
            f, waves, p, block, 1, 2, 16.0, r_cap, hoist_cap, False, right)
        # y_m = P C_m F: the matrices are Hermitian, so the conjugate is the transpose.
        width, starts = wave_chunks(n_g, 16.0 * p * n * 2)
        rows = padded(f, width)
        y = [apply_face_to_wave_rows(jnp.conj(c), rows, starts, width, p)[:, :n_g]
             for c in (face[0] + 0j, c12[0], c12[1])]

        n_blk = -(-n // block)

        def cut(a):
            return jnp.pad(a, ((0, n_blk * block - n), (0, 0))).reshape(n_blk, block, n_g)

        def re(a, b):
            return jnp.sum(a.real * b.real + a.imag * b.imag, axis=-2)

        def add(acc, args):
            x, y0, y1, y2 = args
            u, z0 = up(x, tuple(range(8))), up(y0, tuple(range(8)))
            z1, z2 = up(y1, (0, 2, 3, 4)), up(y2, (0,))
            t0 = re(u[0], z0[0])
            t1 = jnp.sum(re(u[2:5], z0[2:5]), axis=0) + re(u[0], z1[0])
            t2 = (jnp.sum(re(u[5:8], z0[2:5]) + re(u[2:5], z0[5:8]), axis=0) - re(u[1], z0[1])
                  + 2.0 * jnp.sum(re(u[2:5], z1[1:4]), axis=0) + re(u[0], z2[0]))
            t_ab = [2.0 * (re(u[2 + a], z0[2 + b]) + re(u[2 + b], z0[2 + a])) for a, b in _PAIRS]
            return acc - weight * jnp.stack([t0, t1, t2, *t_ab]), None

        out, _ = lax.scan(add, jnp.zeros((N_ROWS, n_r)), tuple(cut(a) for a in (f, *y)))
        inverse = jnp.where(coulomb > 0.0, 1.0 / jnp.where(coulomb > 0.0, coulomb, 1.0), 0.0)
        rank = jnp.sum((f.real**2 + f.imag**2) * inverse[None])
        return ordered_psum((out, rank), ("x", "y"))

    rep = P()
    return compiled(mesh, local, (_BY_ROW, rep, rep, _FACE, rep, rep), (rep, rep))


@lru_cache(maxsize=8)
def _whole_program(plan):
    """Kernels of the full trace ``Tr[A_l C_m]`` of one q on the grid, ``(15, n_r)`` complex.

    ``sum_QQ' f(Q) g(Q') a(Q-Q') b(Q'-Q)`` is the convolution of ``a`` and ``b`` with the product
    of the transforms of ``f`` and ``g``.  Rows: ``(a, b)`` = (n, n) for p = 0, 1, 2; (tau, n);
    (n, tau).
    """
    n_r = int(np.prod(plan.fft_grid))

    def run(second, index, coulomb, weight):
        w = _weights(second)
        # Pairs with one factor -i Q_a are odd: g[j, i] = -g[i, j].
        odd = [0, 0, 1, 1, 1, 1, 1, 1]
        need = [(0, 0), (0, 1), (1, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
                (1, 2), (1, 3), (1, 4)] + [(2 + a, 2 + b) for a in range(3) for b in range(a, 3)] + [
                (2 + a, 5 + b) for a in range(3) for b in range(3)]
        rows = jnp.stack([coulomb * jnp.conj(w[i]) * w[j] for i, j in need])
        box = plan.scatter_to_compact(rows, index, compact_index=True)
        grids = plan.compact_to_rbox(box, norm="forward").reshape(len(need), n_r)
        place = {pair: k for k, pair in enumerate(need)}

        def g(i, j):
            """Transform of ``v conj(w_i) w_j``."""
            if (i, j) in place:
                return grids[place[i, j]]
            sign = 1.0 if odd[i] == odd[j] else -1.0
            return sign * grids[place[j, i]]

        def pair(left, right):
            """One term of ``A`` (weights L, R) against one of ``C`` (L', R')."""
            (l1, r1), (l2, r2) = left, right
            return jnp.conj(g(r2, l1)) * g(l2, r1)
        one, square = (0, 0), (1, 1)
        slope = [(2 + a, 2 + a) for a in range(3)]
        mixed = [(5 + a, 2 + a) for a in range(3)] + [(2 + a, 5 + a) for a in range(3)]
        zero = pair(one, one)
        first = sum(pair(s, one) + pair(one, s) for s in slope)
        second_ = (sum(pair(m, one) + pair(one, m) for m in mixed) - pair(square, one) - pair(one, square)
                   + 2.0 * sum(pair(s, t) for s in slope for t in slope))
        left = [2.0 * (pair((2 + a, 2 + b), one) + pair((2 + b, 2 + a), one)) for a, b in _PAIRS]
        right = [2.0 * (pair(one, (2 + a, 2 + b)) + pair(one, (2 + b, 2 + a))) for a, b in _PAIRS]
        return weight * jnp.stack([zero, first, second_, *left, *right])

    return jax.jit(run)


@lru_cache(maxsize=4)
def _whole_tables_program(grid: tuple):
    """Convolution of the kernels with the occupied densities: tables ``(9, n_r)``."""
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def run(kernels, density):
        def forward(x):
            return full.rbox_to_compact(x.reshape(-1, *grid) + 0j, norm="forward")

        k_g = forward(kernels)
        d_g = forward(density)
        back = jnp.concatenate([
            k_g[:2] * d_g[:1],
            (k_g[2] * d_g[0] + sum((1.0 if a == b else 2.0) * k_g[9 + i] * d_g[1 + i]
                                   for i, (a, b) in enumerate(_PAIRS)))[None],
            k_g[3:9] * d_g[:1]])
        return full.compact_to_rbox(back, norm="forward").real.reshape(N_ROWS, n_r)

    return jax.jit(run)


@lru_cache(maxsize=4)
def _add_program(mesh, g_grid):
    """Add real grids to the sharded table ``(n_2z, 2, 5, 16)`` of the internal electrons."""
    plan_2z, grid, p = g_grid.sphere_plan_2z, g_grid.grid, int(mesh.size)

    def local(table, extra, g_tables):
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        x = btf._rbox_real_to_g_psum_scatter(extra / p, cell_all, g_tables.partner_loc, plan_2z, grid)
        x = jnp.where(g_tables.valid[:, None], x, 0.0)
        table = table.at[:, 0, 0, 0].add(x[:, 0]).at[:, 1, 0, 0].add(x[:, 1])
        for i, (a, b) in enumerate(_PAIRS):
            table = table.at[:, 0, 2 + a, 2 + b].add(x[:, 2 + i])
            if a != b:
                table = table.at[:, 0, 2 + b, 2 + a].add(x[:, 2 + i])
        return table

    spec = P(("x", "y"), None, None, None)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(spec, P(), btf._G_TABLES_SPEC),
                             out_specs=spec, check_vma=False),
                   out_shardings=NamedSharding(mesh, spec))


class OutsideTerm:
    """Collects the term over q in the first stage of the band tail."""

    def __init__(self, fields, crystal, weights, *, volume: float, spin: float):
        self.fields, self.mesh, self.spin = fields, fields.mesh, float(spin)
        self.volume, self.weights = float(volume), np.asarray(weights, dtype=np.float64)
        pick = jnp.asarray(_DENSITY)
        self.density = crystal.sets[0].to_rbox_66(self.mesh)[pick]
        # The average external state fixes the scalars; every state is read with the same ones.
        self.window = (crystal.sets[1].to_rbox_66(self.mesh)[pick] if len(crystal.sets) > 1
                       else self.density)
        self.projected = self.whole = self.rank = None
        self.count = 0.0

    def add(self, iq: int, f, waves, paired: bool, closure) -> None:
        """One q: the fields ``f``, their waves, and the closure moments with ``C_0`` in front."""
        from common.collectives import replicate_to_mesh
        fields = self.fields
        weight, v = float(self.weights[iq]), np.where(fields.live[iq], fields.v[iq], 0.0)
        v_dev = replicate_to_mesh(v, self.mesh)
        w_dev = replicate_to_mesh(np.float64(weight), self.mesh)
        block = fields._block_units(False, 40.0)
        projected, rank = _projected_program(
            self.mesh, fields.plan, block, bool(paired), int(btf._R_SUPER_TILE_BYTES))(
                f, waves, self.density, closure, v_dev, w_dev)
        whole = _whole_program(fields.plan)(waves.second, waves.index, v_dev, w_dev)
        self.projected = projected if self.projected is None else self.projected + projected
        self.whole = whole if self.whole is None else self.whole + whole
        self.rank = weight * rank if self.rank is None else self.rank + weight * rank
        self.count += weight * float(np.count_nonzero(v > 0.0))

    def finish(self) -> tuple:
        """``(grids (8, n_r), receipt)``: potential, its slope in ``X = e_j - E``, tensor."""
        t = _whole_tables_program(tuple(int(x) for x in self.fields.plan.fft_grid))(
            self.whole, self.density) + self.projected
        n_r, spin = int(t.shape[1]), self.spin
        # Averages over the external window; densities per volume, energies in Hartree.
        rho, tau = self.window[0], self.window[jnp.asarray((1, 4, 6))].sum(0)
        occ, tau_occ = self.density[0], self.density[jnp.asarray((1, 4, 6))].sum(0)
        numbers = jnp.stack([
            jnp.vdot(rho, t[0]), jnp.vdot(rho, t[1]), jnp.vdot(rho, occ), jnp.vdot(rho, occ * occ),
            jnp.vdot(tau, occ), jnp.vdot(rho, tau_occ), jnp.sum(occ), jnp.sum(tau_occ)]) / n_r
        t0, t1, meet, meet2, kin_n, kin_i, count, kin = (float(x) for x in np.asarray(numbers))
        external, occupied = 0.5 * kin_n / meet, 0.5 * kin_i / meet       # <p^2>/2 where they meet
        total = float(self.weights.sum())
        rank, charges = float(self.rank) / total, self.count / total
        nominal, high = ((6.0 * pi**2 * m / self.volume) ** (2.0 / 3.0) for m in (rank, charges))
        # The mean of q^(-3/2) on [low, high] is their geometric mean, and the width leaves it alone.
        low = (0.5 * t1 / t0) ** 2 / high
        width = 2.0 / 3.0 * (external + occupied)
        ratio = next_order(spin * meet2 / meet / self.volume, low, external + occupied, 0.5 * kin / count)
        c = inverse_mean(low, high, width) / (1.0 + ratio)
        c = c * 0.5 ** np.arange(1, 4)                                     # 1/s and s^p in Ry
        grids = (spin / n_r) * jnp.concatenate([
            (c[0] * t[0] + c[1] * t[1] + c[2] * t[2])[None],
            (c[1] * t[0] + 2.0 * c[2] * t[1])[None], c[2] * t[3:]])
        self.density = self.window = self.projected = self.whole = None
        return grids, dict(
            rank=round(rank, 1), charges=round(charges, 1), low_ha=round(low, 3),
            nominal_ha=round(nominal, 3), high_ha=round(high, 3), width_ha=round(width, 3),
            kinetic_ha=(round(external, 3), round(occupied, 3)), next_order=round(ratio, 4),
            coefficients=[float(x) for x in c])


def add_to_table(table, grids, g_grid, g_tables, mesh):
    """The table of the internal electrons with the outside term in it."""
    return _add_program(mesh, g_grid)(table, grids, g_tables)
