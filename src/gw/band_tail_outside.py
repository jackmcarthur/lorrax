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

Nothing is stored per state.  The full trace becomes a local potential for ``|psi_n|^2`` and a tensor
for ``d_a psi* d_b psi``, summed over q, which the program of the internal electrons reads
together with its own tables (:func:`add_to_table`).  The part inside the space costs almost nothing:
``A_l`` and ``C_m`` are the closure moments ``M_0 .. M_2`` without their nonlocal terms, so the first
stage has the ``C_m`` and the pull of the second one takes them as additional matrices ``S_l``
(:func:`_join_program`).
"""
from __future__ import annotations

from functools import lru_cache
from math import log, pi

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete
from lxkit import ordered_psum

from . import band_tail_fields as btf
from .wave_rows import compiled

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Channels of :meth:`btf.OrbitalSetG.to_rbox_66` that hold the density and ``tau`` (xx xy xz yy yz zz).
_DENSITY = (0, 9, 10, 11, 12, 13, 14)
#: Direct indices into ``OrbitalSetG.theta`` for ``alias_free=True`` (42 ch) vs ``alias_free=False`` (65 ch).
_DENSITY_42 = (0, 6, 7, 8, 9, 10, 11)
_DENSITY_65 = (0, 9, 10, 11, 12, 13, 14)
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

    Enforces ``width <= 0.5 * low`` (``k_min = low / width >= 2.0`` so ``E[1/s]`` is strictly
    convergent) and evaluates ``w^p * Gamma(k + p) / Gamma(k)`` algebraically without ``lgamma``.
    """
    lo, hi = float(low), float(high)
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0.0 or hi <= 0.0:
        return np.zeros(3, dtype=np.float64)
    if lo >= 0.99 * hi:
        return np.array([1.0 / hi, 0.0, 0.0], dtype=np.float64)
    w_eff = min(max(float(width), 0.0), 0.5 * lo)
    # Rescale energies by lo so the 3x3 Hankel matrix stays O(1) across any energy scale.
    hi_s, w_s = hi / lo, w_eff / lo
    x, w_g = np.polynomial.legendre.leggauss(160)
    u = 0.5 * log(hi_s) * (1.0 + x)
    q = np.exp(u)
    base = w_g * (q ** -0.5)

    # Exact algebraic evaluation of w_s^p * Gamma(k + p) / Gamma(k) with k = q / w_s >= 2:
    #   p = -1 -> 1 / (q - w_s)          [= w_s^-1 / (k - 1)]
    #   p =  0 -> 1
    #   p =  1 -> q                      [= w_s * k]
    #   p =  2 -> q * (q + w_s)          [= w_s^2 * k * (k + 1)]
    #   p =  3 -> q * (q + w_s) * (q + 2 w_s)
    #   p =  4 -> q * (q + w_s) * (q + 2 w_s) * (q + 3 w_s)
    q1 = q + w_s
    q2 = q + 2.0 * w_s
    q3 = q + 3.0 * w_s
    moms = {
        -1: float(np.sum(base / (q - w_s))),
        0: float(np.sum(base)),
        1: float(np.sum(base * q)),
        2: float(np.sum(base * q * q1)),
        3: float(np.sum(base * q * q1 * q2)),
        4: float(np.sum(base * q * q1 * q2 * q3)),
    }
    a = np.array([[moms[i + j] for j in range(3)] for i in range(3)], dtype=np.float64)
    rhs = np.array([moms[i - 1] for i in range(3)], dtype=np.float64)
    c_s = np.linalg.solve(a, rhs)
    c = c_s / (lo ** np.arange(1, 4, dtype=np.float64))
    if not bool(np.isfinite(c).all()):
        raise ValueError(f"band_tail_outside.inverse_mean: non-finite coefficients {c} for ({lo}, {hi}, {width})")
    return c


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
def _density_tau_rbox_program(mesh, g_grid, alias_free: bool):
    """Extract ONLY the 7 density + ``tau_ab`` channels directly from sharded ``OrbitalSetG.theta`` (8 ch IFFT)."""
    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    pick_np = np.asarray(_DENSITY_42 if alias_free else _DENSITY_65, dtype=np.int32)

    def local(theta_g, g_tables):
        sel = jnp.take(theta_g, jnp.asarray(pick_np), axis=1)
        sel = jnp.where(g_tables.valid[:, None], sel, 0.0)
        padded = jnp.pad(sel, ((0, 0), (0, 1)))                    # (n_2z_loc, 8) -> 4 complex IFFT pairs
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        return btf._g_real_rows_to_rbox(padded, g_tables.partner_loc, cell_all, plan_2z, n_r)[:7]

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(btf._G_SHARD, btf._G_TABLES_SPEC), out_specs=P(), check_vma=False))


def extract_density_tau(orbital_set, mesh) -> jax.Array:
    """Reconstruct ONLY the 7 ``(rho, tau_ab)`` channels ``(7, n_r)`` (8x smaller than ``to_rbox_66``)."""
    return _density_tau_rbox_program(mesh, orbital_set.g_grid, bool(orbital_set.alias_free))(
        orbital_set.theta, orbital_set.g_tables)


@lru_cache(maxsize=4)
def _split_program(mesh, n_moments: int):
    """The faces of :func:`btf.moment_program` ``with_local`` of one q, taken apart.

    ``C_0, C_1, C_2`` of the occupied states, and ``[Tr W_0 C_0, Tr (W_0 C_1 + W_1 C_0), trace of P]`` with the
    ``W_l`` of the average external state, all of them of the local Hamiltonian.
    """
    def local(faces, field, coulomb, weight):
        n = int(faces.shape[0]) - btf.LOCAL_FACES
        c, w0, w1 = jnp.stack([faces[0], faces[n], faces[n + 1]]), faces[n_moments], faces[n + 2]

        def trace(a, b):
            return jnp.sum(a.real * b.real + a.imag * b.imag)
        inverse = jnp.where(coulomb > 0.0, 1.0 / jnp.where(coulomb > 0.0, coulomb, 1.0), 0.0)
        numbers = jnp.stack([trace(w0, c[0]), trace(w0, c[1]) + trace(w1, c[0]),
                             jnp.sum((field.real**2 + field.imag**2) * inverse)])
        return faces[:n], c, weight * ordered_psum(numbers, ("x", "y"))
    rep = P()
    return compiled(mesh, local, (_FACE, _BY_ROW, rep, rep), (_FACE, _FACE, rep))


@lru_cache(maxsize=4)
def _join_program(mesh):
    """The pull matrices ``s_0 .. s_3 (, s_4)`` of one q with ``-Tr[P A_l P C_m]`` of every external state.

    With ``k = -g_s c`` that adds ``k_0 C_0 + k_1 C_1 + k_2 C_2`` to ``S_0``, ``k_1 C_0 + 2 k_2 C_1`` to ``S_1`` and ``k_2 C_0`` to ``S_2``.
    The atoms and the powers of the nonlocal potential have no part in it: the second ``s_1, s_2`` stand behind.
    """
    def local(s, c, k):
        zero = s[0] + k[0] * c[0] + k[1] * c[1] + k[2] * c[2]
        return jnp.concatenate([zero[None], s[1:], jnp.stack([
            s[1] + k[1] * c[0] + 2.0 * k[2] * c[1], s[2] + k[2] * c[0]])])
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_FACE, _FACE, P()), out_specs=_FACE, check_vma=False))


@lru_cache(maxsize=8)
def _whole_program(plan):
    """Kernels of the full trace ``Tr[A_l C_m]`` of one q on the grid, ``(9, n_r)`` float64.

    Chunked into ``<= 8`` complex boxes per FFT (never materializing 26 boxes at once):
    - Chunk 1 (8 boxes): ``g(0, 0..7)`` forms ``zero``, ``first``, ``mixed - square`` part of ``second``, and ``left`` (``= right``).
    - Chunk 2 (6 boxes): ``g(2+a, 2+b)`` (``a <= b``) adds ``2 sum_{a,b} |g(2+a, 2+b)|^2`` to ``second``.
    Rows: ``(n, n)`` for ``p = 0, 1, 2``, then ``(tau, n) = (n, tau)`` (6 symmetric pairs).
    """
    n_r = int(np.prod(plan.fft_grid))

    def _to_r(rows, index):
        box = plan.scatter_to_compact(rows, index, compact_index=True)
        return plan.compact_to_rbox(box, norm="forward").reshape(int(rows.shape[0]), n_r)

    def _abs2(z):
        return z.real * z.real + z.imag * z.imag

    def _re_dot(a, b):
        return a.real * b.real + a.imag * b.imag

    def run(second, index, coulomb, weight):
        w = _weights(second)
        # Chunk 1 (8 boxes): g(0, j) for j = 0..7.
        # Note g(2+a, 0) = -g(0, 2+a), g(5+a, 0) = -g(0, 5+a), g(1, 0) = g(0, 1).
        rows1 = coulomb[None] * jnp.conj(w[0:1]) * w                # (8, n_G)
        g0 = _to_r(rows1, index)                                    # (8, n_r)
        zero = _abs2(g0[0])
        first = 2.0 * (_abs2(g0[2]) + _abs2(g0[3]) + _abs2(g0[4]))
        second_a = (
            4.0 * (_re_dot(g0[5], g0[2]) + _re_dot(g0[6], g0[3]) + _re_dot(g0[7], g0[4]))
            - 2.0 * _abs2(g0[1])
        )
        # left[a, b] == right[a, b] == 4 Re(conj(g(0, 2+a)) * g(0, 2+b)).
        left = [4.0 * _re_dot(g0[2 + a], g0[2 + b]) for a, b in _PAIRS]

        # Chunk 2 (6 boxes): g(2+a, 2+b) for a <= b; off-diagonals contribute twice (a, b) and (b, a).
        rows2 = jnp.stack([coulomb * jnp.conj(w[2 + a]) * w[2 + b] for a, b in _PAIRS])
        g2 = _to_r(rows2, index)                                    # (6, n_r)
        second_b = 2.0 * sum((1.0 if a == b else 2.0) * _abs2(g2[i]) for i, (a, b) in enumerate(_PAIRS))
        return weight * jnp.stack([zero, first, second_a + second_b, *left])

    return jax.jit(run)


@lru_cache(maxsize=4)
def _whole_tables_program(grid: tuple):
    """Chunked (``<= 5`` boxes) convolution of kernels with occupied densities + fused 8 scalar reductions."""
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))
    tau_diag = (1, 4, 6)

    def _fwd_chunked(arr):
        n = int(arr.shape[0])
        out = []
        for s0 in range(0, n, 4):
            sl = arr[s0:s0 + 4]
            out.append(full.rbox_to_compact(sl.reshape(-1, *grid) + 0j, norm="forward"))
        return jnp.concatenate(out, axis=0)

    def _inv_chunked(arr):
        n = int(arr.shape[0])
        out = []
        for s0 in range(0, n, 4):
            sl = arr[s0:s0 + 4]
            out.append(full.compact_to_rbox(sl, norm="forward").real.reshape(-1, n_r))
        return jnp.concatenate(out, axis=0)

    def run(kernels, density, window):
        k_g = _fwd_chunked(kernels)
        d_g = _fwd_chunked(density)
        # kernels[3:9] holds both left (tau, n) and right (n, tau), which are equal.
        back = jnp.concatenate([
            k_g[:2] * d_g[:1],
            (k_g[2] * d_g[0] + sum((1.0 if a == b else 2.0) * k_g[3 + i] * d_g[1 + i]
                                   for i, (a, b) in enumerate(_PAIRS)))[None],
            k_g[3:9] * d_g[:1]])
        t = _inv_chunked(back)
        rho = window[0]
        tau = window[tau_diag[0]] + window[tau_diag[1]] + window[tau_diag[2]]
        occ = density[0]
        tau_occ = density[tau_diag[0]] + density[tau_diag[1]] + density[tau_diag[2]]
        numbers = jnp.stack([
            jnp.vdot(rho, t[0]), jnp.vdot(rho, t[1]), jnp.vdot(rho, occ), jnp.vdot(rho, occ * occ),
            jnp.vdot(tau, occ), jnp.vdot(rho, tau_occ), jnp.sum(occ), jnp.sum(tau_occ),
        ]) / float(n_r)
        return t, numbers

    return jax.jit(run)


@lru_cache(maxsize=4)
def _build_grids_program(mesh):
    """Build replicated ``grids (8, n_r)`` on ``mesh`` without bare eager mesh array ops."""
    def local(t, scale, c):
        return scale * jnp.concatenate([
            (c[0] * t[0] + c[1] * t[1] + c[2] * t[2])[None],
            (c[1] * t[0] + 2.0 * c[2] * t[1])[None],
            c[2] * t[3:],
        ])

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(), P(), P()), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _zero_grids_program(mesh, n_r: int):
    """Zero ``(8, n_r)`` replicated grids on ``mesh`` for the ``space_complete`` guard."""
    return jax.jit(shard_map(
        lambda: jnp.zeros((8, int(n_r)), dtype=jnp.float64),
        mesh=mesh, in_specs=(), out_specs=P(), check_vma=False))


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
    """Collects the term over q in the first stage of the band tail, and joins it to the pull of the second."""

    def __init__(self, fields, crystal, weights, *, volume: float, spin: float):
        self.fields, self.mesh, self.spin = fields, fields.mesh, float(spin)
        self.volume, self.weights = float(volume), np.asarray(weights, dtype=np.float64)
        self.n_moments = 5 if crystal.five else 4
        # Extract ONLY the 7 density + tau channels directly in G-space (8x smaller than to_rbox_66).
        self.density = extract_density_tau(crystal.sets[0], self.mesh)
        # The average external state fixes the scalars; every state is read with the same ones.
        self.window = extract_density_tau(crystal.sets[1], self.mesh)
        self.whole = self.numbers = self.grids = self.coefficients = None
        self.count = 0.0

    def release(self) -> None:
        """Idempotently release any device arrays held by this term."""
        safe_delete(self.density, self.window, self.whole, self.numbers, self.grids)
        self.density = self.window = self.whole = self.numbers = self.grids = self.fields = None

    def add(self, iq: int, f, waves, faces) -> tuple:
        """One q: ``(moments of the sets, C_0 .. C_2)`` from the ``faces`` of :meth:`Potentials.closure` ``with_local``."""
        from common.collectives import replicate_to_mesh
        fields = self.fields
        weight, v = float(self.weights[iq]), np.where(fields.live[iq], fields.v[iq], 0.0)
        v_dev = replicate_to_mesh(v, self.mesh)
        w_dev = replicate_to_mesh(np.float64(weight), self.mesh)
        try:
            moments, local, numbers = _split_program(self.mesh, self.n_moments)(faces, f, v_dev, w_dev)
            whole = _whole_program(fields.plan)(waves.second, waves.index, v_dev, w_dev)
        finally:
            safe_delete(v_dev, w_dev)
        if self.numbers is None:
            self.numbers = numbers
        else:
            prev_n = self.numbers
            self.numbers = prev_n + numbers
            safe_delete(prev_n, numbers)
        if self.whole is None:
            self.whole = whole
        else:
            prev_w = self.whole
            self.whole = prev_w + whole
            safe_delete(prev_w, whole)
        self.count += weight * float(np.count_nonzero(v > 0.0))
        return moments, local

    def finish(self) -> dict:
        """After the last q: ``grids (8, n_r)`` of the full trace, potential, its slope in ``X = e_j - E``, tensor.

        The part inside the space follows with :meth:`join`.  Returns the receipt."""
        from common.collectives import replicate_to_mesh

        grid_t = tuple(int(x) for x in self.fields.plan.fft_grid)
        t, numbers = _whole_tables_program(grid_t)(self.whole, self.density, self.window)
        n_r, spin = int(t.shape[1]), self.spin
        t0_whole, t1_whole, meet, meet2, kin_n, kin_i, count, kin = (float(x) for x in np.asarray(numbers))
        inside0, inside1, rank = (float(x) for x in np.asarray(self.numbers))
        safe_delete(self.density, self.window, self.whole, self.numbers, numbers)
        self.density = self.window = self.whole = self.numbers = self.fields = None
        try:
            t0, t1 = t0_whole - inside0, t1_whole - inside1
            total = max(float(self.weights.sum()), 1.0e-30)
            rank, charges = rank / total, self.count / total
            nominal = (6.0 * pi**2 * max(rank, 0.0) / self.volume) ** (2.0 / 3.0)
            high = (6.0 * pi**2 * max(charges, 0.0) / self.volume) ** (2.0 / 3.0)
            if (not (np.isfinite(t0) and np.isfinite(t1) and np.isfinite(high))
                    or t0 <= 1.0e-12 * max(t0_whole, 0.0) or t1 <= 0.0 or high <= 0.0):
                self.grids = _zero_grids_program(self.mesh, n_r)()
                self.coefficients = np.zeros(3, dtype=np.float64)
                return dict(
                    rank=round(rank, 1), charges=round(charges, 1), low_ha=0.0,
                    nominal_ha=round(nominal, 3), high_ha=round(high, 3), width_ha=0.0,
                    kinetic_ha=(0.0, 0.0), next_order=0.0,
                    coefficients=[0.0, 0.0, 0.0], skipped_reason="space_complete")
            meet_safe, count_safe = max(meet, 1.0e-30), max(count, 1.0e-30)
            external = max(0.5 * kin_n / meet_safe, 0.0)            # <p^2>/2 where they meet
            occupied = max(0.5 * kin_i / meet_safe, 0.0)
            occ_avg = max(0.5 * kin / count_safe, 0.0)
            # The mean of q^(-3/2) on [low, high] is their geometric mean, and the width leaves it alone.
            low = (0.5 * t1 / t0) ** 2 / high
            if not np.isfinite(low) or low <= 0.0:
                self.grids = _zero_grids_program(self.mesh, n_r)()
                self.coefficients = np.zeros(3, dtype=np.float64)
                return dict(
                    rank=round(rank, 1), charges=round(charges, 1), low_ha=0.0,
                    nominal_ha=round(nominal, 3), high_ha=round(high, 3), width_ha=0.0,
                    kinetic_ha=(round(external, 3), round(occupied, 3)), next_order=0.0,
                    coefficients=[0.0, 0.0, 0.0], skipped_reason="space_complete")
            width = min(2.0 / 3.0 * (external + occupied), 0.5 * low)
            ratio = max(next_order(max(spin * meet2 / meet_safe / self.volume, 0.0),
                                   low, external + occupied, occ_avg), 0.0)
            if low >= 0.99 * high:
                c = np.array([1.0 / high, 0.0, 0.0], dtype=np.float64) / (1.0 + ratio)
            else:
                c = inverse_mean(low, high, width) / (1.0 + ratio)
            if not bool(np.isfinite(c).all()):
                raise ValueError(
                    f"band_tail_outside.finish: non-finite coefficients {c} "
                    f"(low={low}, high={high}, width={width}, ratio={ratio})")
            c = c * 0.5 ** np.arange(1, 4)                          # 1/s and s^p in Ry
            c_dev = replicate_to_mesh(np.asarray(c, dtype=np.float64), self.mesh)
            scale_dev = replicate_to_mesh(np.float64(spin / n_r), self.mesh)
            try:
                self.grids = _build_grids_program(self.mesh)(t, scale_dev, c_dev)
            finally:
                safe_delete(c_dev, scale_dev)
            self.coefficients = spin * c
            return dict(
                rank=round(rank, 1), charges=round(charges, 1), low_ha=round(low, 3),
                nominal_ha=round(nominal, 3), high_ha=round(high, 3), width_ha=round(width, 3),
                kinetic_ha=(round(external, 3), round(occupied, 3)), next_order=round(ratio, 4),
                coefficients=[float(x) for x in c])
        finally:
            safe_delete(t)

    def join(self, s, local_or_parked, weight: float):
        """The pull matrices ``s`` of one q with the part inside the space (:func:`_join_program`).

        Accepts either an already-restored device array ``(3, nu, mu)`` (preferred; caller owns lifetime)
        or a legacy ``HostSpill`` (restored and deleted locally).
        """
        from common.collectives import is_host_spill, replicate_to_mesh
        from common.host_spill import restore_tree_from_host

        owns_c = bool(is_host_spill(local_or_parked))
        c = restore_tree_from_host(local_or_parked, consume=True) if owns_c else local_or_parked
        k_dev = replicate_to_mesh(-float(weight) * self.coefficients, self.mesh)
        try:
            return _join_program(self.mesh)(s, c, k_dev)
        finally:
            safe_delete(k_dev)
            if owns_c:
                safe_delete(c)


def add_to_table(table, grids, g_grid, g_tables, mesh):
    """The table of the internal electrons with the outside term in it."""
    return _add_program(mesh, g_grid)(table, grids, g_tables)
