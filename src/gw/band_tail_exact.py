"""One exact product for the stored bands: the fit error of their charges in second order.

A charge ``c = psi_j psi_n*`` enters exchange, the stored electrons of ``Sigma_c`` and the subtraction
of the stored bands from the closures through its fit ``c~ = sum_mu zeta_mu c(r_mu)``.  Each of them is a
sum of

    sum_j w_j <c~|K|c~>,

``K`` a matrix between Coulomb-orthonormal fields, and the error of the fit enters once.  With

    2 Re <c|K|c~> - <c~|K|c~> = <c|K|c> - <c - c~|K|c - c~>

only its square is left.  The product with one exact charge needs no second fit:

    sum_j w_j <c|K|c~> = sum_mu psi_n*(r_mu) int psi_n(r) sum_q Xi^q_mu(r) D^(k+q)(r_mu, r) dr,
    Xi_mu = sum_nu F_nu (K h^+)_(nu mu),      D(r_mu, r) = sum_j w_j psi_j(r_mu) psi_j*(r),

matrix products on the plane-wave spheres and one transform per interpolation point, matrix and k.
``Sigma_c`` depends on the energy of the stored electron ``x = e_j - E_n`` through
``B(x) = sum_p v v^+ / (2 w (x + w))``; for this small correction a polynomial of degree 2 in x,
separately for filled and empty j, is enough.  The mixed products are sums of some 1e9 terms of random
sign in their last digits and are formed in single precision, the matrices ``K`` and the fitted products
in double.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete
from lxkit import ordered_psum, ordered_psum_scatter

from .wave_rows import apply_face_to_wave_rows, compiled, from_real_rows

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Powers of ``x`` kept.
N_POWER = 3
#: The matrices: exchange, then the powers for filled and for empty stored bands.
N_MATRIX = 1 + 2 * N_POWER


def polynomial(energies, reach):
    """Coefficients ``(3, ...)`` of the parabola through ``1 / (x + w)`` at the Chebyshev points of ``[0, reach]``."""
    y = 0.5 * float(reach) * (1.0 - np.cos(np.pi * (np.arange(N_POWER) + 0.5) / N_POWER))
    inverse = np.linalg.inv(np.stack([y**p for p in range(N_POWER)], axis=1))
    return jnp.tensordot(inverse, 1.0 / (y.reshape(-1, *([1] * jnp.ndim(energies))) + energies), axes=1)


def interactions(ops, h, v, energies, residues, nodes, pull, *, edge: float, filled: float, empty: float) -> tuple:
    """``(conj(h K), h K h^+)`` of the :data:`N_MATRIX` interactions ``K``, energies in Ry.

    ``v`` and ``energies`` the W model over the edge, ``residues`` at ``nodes`` (over the edge) the common
    poles, ``pull`` the matrices ``S_l`` of the closures; ``filled``, ``empty``: largest ``|x|`` over the edge.
    What belongs to ``x^t``: ``-V`` for exchange; ``B`` minus nothing for filled bands, ``-B`` for empty ones, and
    ``S_t`` for both, because the closures count all bands.
    """
    from solvers.moment_tail import _ops_col_scale
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)
    out, dressed = [ops.mm(h, h, tb="C", alpha=-1.0)], [ops.lin((-1.0, h))]
    for reach, sign in ((filled, 1.0), (empty, -1.0)):
        a = polynomial(w, reach)
        g = [polynomial(jnp.asarray(x), reach) for x in nodes]
        for t in range(N_POWER):
            k = ops.herm(ops.mm(_ops_col_scale(ops, v, jnp.where(live, 0.5 / w * a[t], 0.0)), v, tb="C"))
            k = ops.lin((1.0, k), *((0.5 * x * g[i][t], d) for i, (x, d) in enumerate(zip(nodes, residues))))
            # x = -|x| for filled bands.
            k = ops.lin((sign * (-1.0) ** (t if sign > 0 else 0) * edge**-t, k), (1.0, pull[t]))
            hk = ops.mm(h, k)
            dressed.append(hk)
            out.append(ops.herm(ops.mm(hk, h, tb="C")))
    return [jnp.conj(x) for x in dressed], out


@lru_cache(maxsize=4)
def _rows_program(mesh, paired: bool):
    """``Xi_mu`` of every matrix, rows split over the ranks as the fields: ``sum_nu conj(h K)_(mu nu) F_nu``.

    Of real functions (``paired``) the real rows, as the fields themselves come.
    """
    p, dtype = int(mesh.shape["x"]), jnp.float32 if paired else jnp.complex64

    def local(field, mats):
        return lax.map(lambda mat: apply_face_to_wave_rows(mat, field[0], p).astype(dtype), mats)
    return compiled(mesh, local, (_BY_ROW, _FACE), _BY_ROW)


def _good_size(n: int) -> int:
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


@lru_cache(maxsize=4)
def _values_program(mesh, plan, lattice: tuple, n_tile: int):
    """``psi_j(r_mu)`` of the rank's stored bands: ``(k, j, s, mu)``."""
    bands, rep = P(None, ("x", "y"), None, None), P()

    def local(psi, points, index, k_crys):
        n_k, nb, ns, n_g = psi.shape

        def one_k(a):
            coef, at, k = a
            tiles = jnp.pad(coef, ((0, -nb % n_tile), (0, 0), (0, 0))).reshape(-1, n_tile, ns, n_g)
            out = lax.map(lambda c: plan.to_points(c, at, r_mu=points, lattice=lattice, norm="forward",
                                                   kvecs_frac=k, compact_index=True), tiles)
            return out.reshape(-1, ns, int(points.shape[0]))[:nb]
        return lax.map(one_k, (psi, index, k_crys))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(bands, rep, rep, rep), out_specs=bands, check_vma=False))


def _phase(g, grid):
    """``exp(2 pi i g.r)`` on the grid for ``g`` ``(3,)`` in units of the reciprocal vectors."""
    e = [jnp.exp(2j * jnp.pi * g[c] * jnp.arange(m) / m).astype(jnp.complex64) for c, m in enumerate(grid)]
    return e[0][:, None, None] * e[1][:, None] * e[2]


@lru_cache(maxsize=4)
def _pair_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, pairs: tuple, n_w: int, n_mat: int, real: bool):
    """The sums of :data:`pairs` ``(output, weight, matrix, factor)`` for ``b`` points of every rank.

    ``xi`` ``(matrix, q, b, n_G)`` are their rows, ``first`` the place of the first one on its rank;
    ``at_mu`` and ``ext_mu`` the values at the points of the stored and of the external orbitals.  ``real``: every q
    has real functions ``exp(i q r) Xi(r)``, given by their real rows, and two of them share a transform.
    """
    p, grid, n_out = int(mesh.size), plan.fft_grid, N_POWER + 1

    def up(plan_i, coef, index):
        return plan_i.compact_to_rbox(plan_i.scatter_to_compact(coef, index, compact_index=True), norm="forward")

    def local(psi, at_mu, weights, xi, ext, ext_mu, first, live, index_k, index_q, partner, q_crys, target, shift, star):
        n_k, n_q = int(psi.shape[0]), int(xi.shape[1])
        mine = lax.dynamic_slice_in_dim(jnp.arange(n_loc), first, b)
        chunk = (jnp.arange(p)[:, None] * n_loc + mine[None]).reshape(-1)           # of every rank

        def density(k):
            """``D_w(r_mu, r)`` of the rank's points: ``(w, b, s, s', *grid)``."""
            a = at_mu[k][:, :, chunk] * live[chunk]
            part = jnp.einsum("wj,jsm,jtg->wmstg", weights[:, k], jnp.conj(a), psi[k])
            part = ordered_psum_scatter(part, ("x", "y"), scatter_dimension=1, tiled=True)
            return up(plan, part.reshape(-1, int(psi.shape[-1])), index_k[k]).reshape(n_w, b, ns, ns, *grid)

        def field(a):
            """``Xi`` of one q ``(mat, b, *grid)``, complex, or real without its Bloch phase."""
            rows, index, mirror, q = a
            if not real:
                return up(plan_z, rows.reshape(n_mat * b, -1), index).reshape(n_mat, b, *grid)
            rows = jnp.pad(rows, ((0, n_mat % 2), (0, 0), (0, 0)))
            two = from_real_rows(rows[0::2], mirror) + 1j * from_real_rows(rows[1::2], mirror)
            two = up(plan_z, two.reshape(-1, two.shape[-1]), index).reshape(-1, b, *grid) * _phase(q, grid)
            return jnp.stack([two.real, two.imag], axis=1).reshape(-1, b, *grid)[:n_mat]
        fields = lax.map(field, (jnp.swapaxes(xi, 0, 1), index_q, partner, q_crys))  # (q, mat, b, *grid)
        dens = lax.map(density, jnp.arange(n_k))                                     # (k', w, b, s, s', *grid)

        def one_k(k):
            def add(total, q):
                d, x = dens[target[k, q]], fields[q]
                turn = star[q].astype(jnp.float32) * _phase(shift[k, q] - (q_crys[q] if real else 0.0), grid)
                new = [sum(c * x[m][:, None, None] * jnp.conj(d[w]) for out, w, m, c in pairs if out == o) for o in range(n_out)]
                return total + jnp.stack(new) * turn, None
            total, _ = lax.scan(add, jnp.zeros((n_out, b, ns, ns, *grid), jnp.complex64), jnp.arange(n_q))
            z = plan.gather_from_compact(plan.rbox_to_compact(
                jnp.conj(total).reshape(-1, *grid), norm="forward"), index_k[k], compact_index=True)
            z = jnp.conj(z).reshape(n_out, b, ns, ns, -1)
            here = jnp.conj(ext_mu[k][:, :, mine])                                    # (n, s, b)
            half = jnp.einsum("ntg,pmstg->pnms", ext[k], z)
            return jnp.einsum("pnms,nsm->pn", half.astype(jnp.complex128), here)
        out = lax.map(one_k, jnp.arange(n_k))
        return ordered_psum(jnp.moveaxis(out, 0, 1), ("x", "y"))
    rep, bands = P(), P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(bands, bands, P(None, None, ("x", "y")), P(None, None, ("x", "y"), None), rep,
                  P(None, None, None, ("x", "y")), *([rep] * 9)),
        out_specs=rep, check_vma=False))


@lru_cache(maxsize=4)
def _tile_program(mesh, b: int, n_q: int, real: bool):
    """``b`` rows of every rank from ``first`` on, of every q: ``(matrix, q, b, n_G)``, without the ``counted`` first ones."""
    def local(rows, first, counted, mirror):
        parts = [lax.dynamic_slice_in_dim(x, first, b, axis=1) for x in rows]
        if not real:
            parts = [x if jnp.iscomplexobj(x) else from_real_rows(x, mirror[iq]) for iq, x in enumerate(parts)]
        return jnp.where((jnp.arange(b) >= counted)[:, None], jnp.stack(parts, axis=1), 0)
    rep = P()
    return jax.jit(shard_map(local, mesh=mesh, in_specs=((_BY_ROW,) * n_q, rep, rep, rep),
                             out_specs=P(None, None, ("x", "y"), None), check_vma=False))


def _complex_rows(rows, mirror) -> np.ndarray:
    """:func:`gw.wave_rows.from_real_rows` in host memory."""
    m = rows[..., mirror]
    return (0.5 * ((rows + m) + 1j * (m - rows))).astype(np.complex64)


class ExactProduct:
    """Collects the matrices q by q in the second stage, then sums over the stored bands."""

    def __init__(self, tail, wfn, meta, mesh, n_q: int):
        levels = tail.crystal.levels
        self.tail, self.wfn, self.meta, self.mesh, self.n_q = tail, wfn, meta, mesh, n_q
        e, f = levels.band_energy, levels.occupation
        self.f = np.zeros_like(e)
        self.f[:, : f.shape[1]] = f
        self.stored = np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)
        filled, empty = self.f > 0.5, (self.f <= 0.5) & (self.stored > 0)
        top, bottom = float(e[filled].max()), float(e[empty].min())
        self.reach = ((top - float(e[filled].min())) / tail.edge_ry, (float(e[empty].max()) - bottom) / tail.edge_ry)
        self.rows, self.real, self.on_device = [], [], True
        #: The matrices between centroids, one store for each; the second stage fills them.
        self.stores: list = []

    def add(self, f, dressed, paired: bool) -> None:
        """Rows ``Xi`` of the next q from its fields; ``dressed`` ``(matrix, mu, nu)``.

        They wait on the devices if those of all q take less than a sixth of the budget, else in host memory."""
        from runtime.tiles import static_cap_bytes
        x = _rows_program(self.mesh, bool(paired))(f, dressed)
        self.real.append(bool(paired))
        if len(self.rows) == 0:                                     # complex rows are twice as large as real ones
            every = float(x.nbytes) * (2.0 if paired else 1.0) * self.n_q / int(self.mesh.size)
            self.on_device = every * (0.5 if all(map(self.tail.potentials.fixed, range(self.n_q))) else 1.0) <= static_cap_bytes(
                1.0 / 6.0, floor=1 << 30, ceil=16 << 30)
        if self.on_device:
            self.rows.append(x)
            return
        self.rows.append(np.concatenate(
            [np.asarray(s.data) for s in sorted(x.addressable_shards, key=lambda s: s.index[1].start or 0)], axis=1))
        safe_delete(x)

    def finish(self, wfns, sym, *, room_bytes=None) -> dict:
        """``2 (mixed - fitted)`` of every external state ``(k, n)`` in Ry: exchange and ``Sigma_c``."""
        from common.collectives import device_put_process_local, device_put_process_tiles
        from . import cohsex_sigma
        from .band_tail_electrons import symmetrized
        tail, mesh, meta, fields = self.tail, self.mesh, self.meta, self.tail.potentials
        levels, n_ext = tail.crystal.levels, int(tail.n_external)
        e, e0 = levels.band_energy, levels.top_ry
        rep = NamedSharding(mesh, P())

        def put(x, spec=None):
            return device_put_process_local(np.ascontiguousarray(x), rep if spec is None else NamedSharding(mesh, spec))
        occupied, vacant = self.f * self.stored, (1.0 - self.f) * self.stored
        w = np.stack([s * (e - e0) ** m for s in (occupied, vacant) for m in range(N_POWER)])
        # x^t = sum_m binom(t, m) (e_j - e0)^m (e0 - E_n)^(t - m); output 0 is exchange, 1 + p the power p of e0 - E_n.
        pairs = [(0, 0, 0, 1.0)] + [
            (1 + t - m, s * N_POWER + m, 1 + s * N_POWER + t, float(comb(t, m)))
            for s in range(2) for t in range(N_POWER) for m in range(t + 1)]

        # ---- the plane waves on a grid that is just large enough
        box = np.asarray(self.wfn.box_index(k="full_bz"))
        full = np.asarray(tail.crystal.grid)
        n_k, n_g = box.shape
        live = box < int(np.prod(full))
        g = np.stack(np.unravel_index(np.where(live, box, 0), tuple(full)), axis=-1)
        g = np.where(live[..., None], (g + full // 2) % full - full // 2, 0)
        z_live = np.asarray(fields.live) & (np.asarray(fields.v) > 0.0)
        g_z = np.where(z_live[:, None, :], fields.g, 0)
        grid = tuple(_good_size(int(2 * np.abs(g[..., c]).max() + np.abs(g_z[:, c]).max() + 2)) for c in range(3))
        plan = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], grid, mask=live)
        plan_z = SphereBoxPlan.from_gvecs(g_z[:, 0], g_z[:, 1], g_z[:, 2], grid, mask=z_live)

        def compact(plan_i, g_i, on):
            flat = np.ravel_multi_index(tuple(np.moveaxis(g_i % np.asarray(plan_i.fft_grid), -1, 0)), plan_i.fft_grid)
            size = int(np.prod(plan_i.bbox_shape))
            return np.where(on, plan_i.compact_box_index_np(np.where(on, flat, 0)),
                            size + np.arange(g_i.shape[-2])).astype(np.int32)
        k_crys = np.asarray(self.wfn.kvecs(k="full_bz"), dtype=np.float64)
        moved = k_crys[:, None] + np.asarray(fields.q)[None]                          # (k, q, 3)
        apart = moved[:, :, None] - k_crys[None, None]
        target = np.argmin(np.sum(np.abs(apart - np.rint(apart)), axis=-1), axis=-1)
        shift = moved - k_crys[target]
        assert np.abs(shift - np.rint(shift)).max() < 1.0e-6

        # ---- orbitals: all stored bands split over the ranks, the external ones on every rank
        from .band_tail_orbitals import load_orbital_blocks
        blocks = load_orbital_blocks(self.wfn, e[:, : levels.n_internal], mesh=mesh, grid=tuple(full),
                                     per_orbital_bytes=1.0e6)
        psi, owned = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=False)
        nb = int(psi.shape[1])
        weights = np.zeros((len(w), n_k, nb), np.float32)
        weights[:, :, : levels.n_internal] = w[:, :, : levels.n_internal]
        ns = int(psi.shape[2])
        ext = jax.jit(lambda a: a[:, :n_ext], out_shardings=rep)(psi)
        from runtime.tiles import static_cap_bytes
        room, basis = static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30), meta.mu_basis
        whole = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], tuple(int(v) for v in full), mask=live)
        n_tile = max(1, min(nb // int(mesh.size), int(room // (48.0 * ns * float(np.prod(full))))))
        at_mu = _values_program(mesh, whole, tuple(int(v) for v in basis.lattice), n_tile)(
            psi, put(np.asarray(basis.packed_indices, dtype=np.int32)), put(compact(whole, g, live)), put(k_crys))
        ext_mu = jax.jit(lambda a: a[:, :n_ext],
                         out_shardings=NamedSharding(mesh, P(None, None, None, ("x", "y"))))(at_mu)
        single = jax.jit(lambda *a: tuple(x.astype(jnp.complex64) for x in a), out_shardings=tuple(
            x.sharding for x in (psi, at_mu, ext)))(psi, at_mu, ext)
        safe_delete(ext, at_mu, *([psi] if owned else []))
        psi, at_mu, ext = single
        n_loc = int(self.rows[0].shape[1]) // (int(mesh.size) if self.on_device else len(mesh.local_devices))
        real = all(self.real)                                       # else all rows are made complex
        waves = [fields.waves(iq)[0].partner for iq in range(self.n_q)] if any(self.real) else None
        mirror = np.zeros(g_z[:, 0].shape, np.int32) if waves is None else np.stack([np.asarray(x) for x in waves])
        size = 8.0 * float(np.prod(grid)) * (
            ns * ns * (n_k * len(w) + 3 * (N_POWER + 1)) + self.n_q * (N_MATRIX + 1) * (0.5 if real else 1.0))
        b = max(1, min(n_loc, int(room // size)))
        b = -(-n_loc // -(-n_loc // b))                             # equal tiles
        run = _pair_program(mesh, plan, plan_z, b, n_loc, ns, tuple(pairs), len(w), N_MATRIX, real)
        fixed = (put(np.asarray(basis.active_mask, np.float32)), put(compact(plan, g, live)),
                 put(compact(plan_z, np.moveaxis(g_z, 1, 2), z_live)), put(mirror),
                 put(np.asarray(fields.q, float)), put(target.astype(np.int32)),
                 put(np.rint(shift)), put(np.asarray(tail.wedge.star_sizes(), float)))
        weights = put(weights, P(None, None, ("x", "y")))
        spec = NamedSharding(mesh, P(None, None, ("x", "y"), None))
        shape = (N_MATRIX, len(self.rows), int(mesh.size) * b, int(self.rows[0].shape[2]))
        first = sorted(ix[2].start or 0 for ix in spec.addressable_devices_indices_map(shape).values())
        total = 0.0
        for done in range(0, n_loc, b):
            at = min(done, n_loc - b)                    # the last tile overlaps: what was counted is set to zero

            def tile(ix, at=at, counted=done - at):
                own = first.index(ix[2].start or 0) * n_loc + at
                part = [x[:, own: own + b] for x in self.rows]
                if not real:
                    part = [_complex_rows(x, mirror[iq]) if self.real[iq] else x for iq, x in enumerate(part)]
                part = np.stack(part, axis=1)
                part[:, :, :counted] = 0.0
                return part
            if self.on_device:
                xi = _tile_program(mesh, b, len(self.rows), real)(
                    tuple(self.rows), np.int32(at), np.int32(done - at), fixed[3])
            else:
                xi = device_put_process_tiles(shape, spec, tile)
            total = total + run(psi, at_mu, weights, xi, ext, ext_mu, np.int32(at), *fixed)
            safe_delete(xi)
        safe_delete(ext, weights, at_mu, ext_mu, psi, *(self.rows if self.on_device else ()))
        self.rows = []
        # The fit uses orbitals with sum |psi|^2 = 1 over the FFT grid, here their mean square is 1.
        mixed = np.real(np.asarray(total)) / (n_k * float(np.prod(full)))            # (1 + power, k, n)

        # ---- the same sums with fitted products
        lists = [(0, 0)] + [(1 + s * N_POWER + t, s * N_POWER + m)
                            for s in range(2) for t in range(N_POWER) for m in range(t + 1)]
        diag = cohsex_sigma.compute_sigma_x_stored_tail(
            wfns, self.stores, tail.wedge, list(w), lists, meta, mesh, nb_out=n_ext, room_bytes=room_bytes)
        fitted = np.zeros_like(mixed)
        for (m, i), d in zip(lists, diag):
            t, power = (m - 1) % N_POWER, i % N_POWER
            fitted[0 if m == 0 else 1 + t - power] += (1.0 if m == 0 else comb(t, power)) * -np.real(d)[:, :n_ext]
        back = (e0 - e[:, :n_ext])[None] ** np.arange(N_POWER)[:, None, None]
        change = 2.0 * (mixed - fitted)
        parts = np.stack([change[0], np.sum(back * change[1:], axis=0), mixed[0], fitted[0]])
        irr = np.asarray(sym.irr_idx_k)
        return dict(zip(("exchange", "correlation", "mixed_x", "fitted_x"), symmetrized(parts, e[:, :n_ext], irr)),
                    grid=grid, tile=b)
