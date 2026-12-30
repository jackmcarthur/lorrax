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
separately for filled and empty j, is enough.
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

from .wave_rows import apply_face_to_wave_rows, compiled, from_real_rows, padded, real_rows, wave_chunks

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Powers of ``x`` kept.
N_POWER = 3
#: The matrices: exchange, then the powers for filled and for empty stored bands.
N_MATRIX = 1 + 2 * N_POWER


def polynomial(energies, reach):
    """Coefficients ``(3, ...)`` of the parabola through ``1 / (x + w)`` at the Chebyshev points of ``[0, reach]``."""
    y = 0.5 * reach * (1.0 - jnp.cos(jnp.pi * (jnp.arange(N_POWER) + 0.5) / N_POWER))
    inverse = jnp.linalg.inv(jnp.stack([y**p for p in range(N_POWER)], axis=1))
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
    """``Xi_mu`` of every matrix, rows split over the ranks as the fields: ``sum_nu conj(h K)_(mu nu) F_nu``."""
    p = int(mesh.shape["x"])

    def local(field, mats, partner):
        f = field[0]
        n, n_g = f.shape
        real = paired and not jnp.iscomplexobj(mats)
        rows = (real_rows(f) if jnp.iscomplexobj(f) else f) if real else (
            f if jnp.iscomplexobj(f) else from_real_rows(f, partner))
        width, starts = wave_chunks(n_g, (8.0 if real else 16.0) * p * n * 2)
        rows = padded(rows, width)

        def one(mat):
            out = apply_face_to_wave_rows(mat, rows, starts, width, p)[:, :n_g]
            return from_real_rows(out, partner) if real else out
        return lax.map(one, mats)
    return compiled(mesh, local, (_BY_ROW, _FACE, P()), _BY_ROW)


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
def _pair_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, pairs: tuple, n_w: int, n_mat: int):
    """The sums of :data:`pairs` ``(output, weight, matrix, factor)`` for ``b`` points of every rank.

    ``xi`` ``(matrix, q, b, n_G)`` are their rows, ``first`` the place of the first one on its rank.
    """
    p = int(mesh.size)

    def up(plan_i, coef, index):
        return plan_i.compact_to_rbox(plan_i.scatter_to_compact(coef, index, compact_index=True), norm="forward")

    def local(psi, weights, xi, ext, first, points, live, g_int, k_crys, index_k, index_q, target, shift, star):
        n_k, n_q = int(psi.shape[0]), int(xi.shape[1])
        mine = lax.dynamic_slice_in_dim(jnp.arange(n_loc), first, b)
        rank = lax.axis_index("x") * int(mesh.shape["y"]) + lax.axis_index("y")
        chunk = (jnp.arange(p)[:, None] * n_loc + mine[None]).reshape(-1)           # of every rank
        r_all, on = points[chunk], live[chunk]
        r_own = points[rank * n_loc + mine]

        def at_points(k, coef, r):
            phase = jnp.exp(2j * jnp.pi * ((g_int[k] + k_crys[k]) @ r.T))           # (n_G, m)
            return coef @ phase                                                     # (n, s, m)

        def density(k):
            """``conj D_w(r_mu, r)`` of the rank's points: ``(w, b, s, s', *grid)``."""
            a = at_points(k, psi[k], r_all) * on
            part = jnp.einsum("wj,jsm,jtg->wmstg", weights[:, k], jnp.conj(a), psi[k])
            part = lax.psum_scatter(part, ("x", "y"), scatter_dimension=1, tiled=True)
            return up(plan, part.reshape(-1, int(psi.shape[-1])), index_k[k]).reshape(n_w, b, ns, ns, *plan.fft_grid)
        field = lax.map(lambda a: up(plan_z, a[0].reshape(n_mat * b, -1), a[1]).reshape(n_mat, b, *plan.fft_grid),
                        (jnp.swapaxes(xi + 0j, 0, 1), index_q))                      # (q, mat, b, *grid)
        dens = lax.map(density, jnp.arange(n_k))                                     # (k', w, b, s, s', *grid)

        def umklapp(g0):
            e = [jnp.exp(2j * jnp.pi * g0[c] * jnp.arange(m) / m) for c, m in enumerate(plan.fft_grid)]
            return e[0][:, None, None] * e[1][:, None] * e[2]

        def one_k(k):
            total = jnp.zeros((N_POWER + 1, b, ns, ns, *plan.fft_grid), jnp.complex128)

            def add(total, q):
                d, x = jnp.conj(dens[target[k, q]]), star[q] * field[q] * umklapp(shift[k, q])
                for out, w, m, c in pairs:
                    total = total.at[out].add(c * x[m][:, None, None] * d[w])
                return total, None
            total, _ = lax.scan(add, total, jnp.arange(n_q))
            z = plan.gather_from_compact(plan.rbox_to_compact(
                jnp.conj(total).reshape(-1, *plan.fft_grid), norm="forward"), index_k[k], compact_index=True)
            z = jnp.conj(z).reshape(N_POWER + 1, b, ns, ns, -1)
            here = jnp.conj(at_points(k, ext[k], r_own))                              # (n, s, b)
            return jnp.einsum("ntg,pmstg,nsm->pn", ext[k], z, here)
        out = lax.map(one_k, jnp.arange(n_k))
        return lax.psum(jnp.moveaxis(out, 0, 1), ("x", "y"))
    rep, bands = P(), P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(bands, P(None, None, ("x", "y")), P(None, None, ("x", "y"), None), *([rep] * 11)),
        out_specs=rep, check_vma=False))


class ExactProduct:
    """Collects the matrices q by q in the second stage, then sums over the stored bands."""

    def __init__(self, tail, wfn, meta, mesh, n_q: int, *, make_store):
        levels = tail.crystal.levels
        self.tail, self.wfn, self.meta, self.mesh, self.n_q = tail, wfn, meta, mesh, n_q
        e, f = levels.band_energy, levels.occupation
        self.f = np.zeros_like(e)
        self.f[:, : f.shape[1]] = f
        self.stored = np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)
        filled, empty = self.f > 0.5, (self.f <= 0.5) & (self.stored > 0)
        top, bottom = float(e[filled].max()), float(e[empty].min())
        self.reach = ((top - float(e[filled].min())) / tail.edge_ry, (float(e[empty].max()) - bottom) / tail.edge_ry)
        self.rows, self.stores = [], [make_store() for _ in range(N_MATRIX)]

    def add(self, f, dressed, partner, paired: bool) -> None:
        """Rows ``Xi`` of the next q from its fields, kept on the host; ``dressed`` ``(matrix, mu, nu)``."""
        x = _rows_program(self.mesh, bool(paired))(f, dressed, partner)
        self.rows.append(np.concatenate(
            [np.asarray(s.data) for s in sorted(x.addressable_shards, key=lambda s: s.index[1].start or 0)], axis=1))
        safe_delete(x)

    def finish(self, wfns, sym, *, room_bytes=None) -> dict:
        """``2 (mixed - fitted)`` of every external state ``(k, n)`` in Ry: exchange and ``Sigma_c``."""
        from common.collectives import device_put_process_local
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
            flat = np.ravel_multi_index(tuple(np.moveaxis(g_i % np.asarray(grid), -1, 0)), grid)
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
        weights = np.zeros((len(w), n_k, nb))
        weights[:, :, : levels.n_internal] = w[:, :, : levels.n_internal]
        ns = int(psi.shape[2])
        ext = jax.jit(lambda a: a[:, :n_ext], out_shardings=rep)(psi)
        basis = meta.mu_basis
        points = np.asarray(basis.packed_indices, dtype=np.float64) / np.asarray(basis.lattice, dtype=np.float64)
        n_loc = int(self.rows[0].shape[1]) // len(mesh.local_devices)
        size = 16.0 * float(np.prod(grid)) * ns * ns * (n_k * len(w) + self.n_q * N_MATRIX + 2 * (N_POWER + 1))
        from runtime.tiles import static_cap_bytes
        b = max(1, min(n_loc, int(static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30) // size)))
        run = _pair_program(mesh, plan, plan_z, b, n_loc, ns, tuple(pairs), len(w), N_MATRIX)
        fixed = (put(points), put(np.asarray(basis.active_mask) * 1.0), put(g.astype(np.float64)), put(k_crys),
                 put(compact(plan, g, live)), put(compact(plan_z, np.moveaxis(g_z, 1, 2), z_live)),
                 put(target.astype(np.int32)), put(np.rint(shift)), put(np.asarray(tail.wedge.star_sizes(), float)))
        weights = put(weights, P(None, None, ("x", "y")))
        spec = NamedSharding(mesh, P(None, None, ("x", "y"), None))
        total, devices = 0.0, len(mesh.local_devices)
        for done in range(0, n_loc, b):
            at = min(done, n_loc - b)                    # the last tile overlaps: what was counted is set to zero
            tile = np.stack([np.concatenate([x[:, i * n_loc + at: i * n_loc + at + b] for i in range(devices)], axis=1)
                             for x in self.rows], axis=1)
            for i in range(devices):
                tile[:, :, i * b: i * b + done - at] = 0.0
            xi = jax.make_array_from_process_local_data(spec, tile)
            total = total + run(psi, weights, xi, ext, np.int32(at), *fixed)
            safe_delete(xi)
        self.rows = []
        safe_delete(ext, weights, *([psi] if owned else []))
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
