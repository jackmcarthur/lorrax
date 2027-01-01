"""One exact product for the pairs of two filled orbitals that the closure of W subtracts.

The closure moments of :mod:`gw.band_tail` count all final bands with exact products,
``M^all_kappa = (1/N_k) sum_i f_i <F psi_i|(H - e_i)^kappa|F psi_i>``, and the stored bands are taken out
with fitted products ``c~ = sum_mu rho(r_mu) conj(h)_(mu nu) / N_r`` of the charges
``rho = psi_i* psi_a``.  The pairs of a filled and an empty stored band come back with the same fitted
products in the response of the stored bands, so that their fit error only moves weight between two
energies.  The pairs of two filled bands come back nowhere (the response has no such transitions), and
their fit error stays in the even moments of the omitted bands in first order,

    delta M_kappa = -(1/N_k) sum_(i a filled) f_i f_a (e_a - e_i)^kappa 2 Re[c~ (c - c~)^+] .

The fit is orthogonal to its residual only in the sum over all pairs of its two windows, not for the
filled pairs alone.  At long waves these pairs hold the densities of the bands while the weight of the
omitted bands goes to zero, so the error can exceed what is left.  The odd moments of the filled pairs
cancel between ``(i, a)`` and ``(a, i)``.

With one exact charge the error enters squared, as for the stored bands of Sigma
(:mod:`gw.band_tail_exact`),

    sum c c^+  ~  X + X^+ - M~,      X = Y h / N_r,      Y_(nu mu) = sum_G conj(F_nu(G)) Pi_mu(G),
    Pi_mu(r) = sum_(i a) f_i f_a (e_a - e_i)^kappa rho_ia(r) conj(rho_ia(r_mu))
             = sum_k sum_(s t) conj(D^k_mu,st(r)) D^(k+q)_mu,st(r),
    D^k_mu,st(r) = sum_i f_i e_i^m conj(psi_i,s(r_mu)) u_i,t(r),

so ``Pi`` is a right-hand side of the ISDF fit with both windows equal to the filled bands: one density
matrix per point and k, one product and one transform per point and q, and one overlap with the fields.
No sum runs over pairs of bands.  The fitted value ``M~ = h^+ S h / N_r^2`` is ``Pi`` at the points,
``S_(mu' mu) = Pi_mu(r_mu')``.  What the closure gets is

    M^all_kappa  ->  M^all_kappa - (X + X^+ - 2 M~)          kappa in :data:`MOMENTS` (``M_0``),

while the stored moments stay as they are: they also make the regular part of the omitted measure.
"""
from __future__ import annotations

import time
from functools import lru_cache
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete
from lxkit import ordered_psum

from .wave_rows import compiled, real_part_rows, wave_rows_product

_BY_ROW = P(None, ("x", "y"), None)
_BY_BAND = P(None, ("x", "y"))
_FACE = P(None, "x", "y")
#: Even moments whose filled pairs get the exact product; those the closure does not form are left out.
#: ``M_0`` carries the error: the pairs ``i = a`` at q = 0, the densities of the bands, have no weight in the higher
#: moments.  With ``(0, 2, 4)`` the levels of hBN, MgO, NaCl (Na 2s 2p) and GaAs (Ga 3d) move by at most 0.014 meV
#: (a Na 2s level; 0.008 meV in the other crystals), for five times the density matrices.
MOMENTS = (0,)


def pair_terms(moments) -> tuple:
    """``(output, power of e_i, power of e_a, factor)`` of ``(e_a - e_i)^kappa`` for every ``kappa``."""
    return tuple((o, kappa - m, m, float(comb(kappa, m)) * (-1.0) ** (kappa - m))
                 for o, kappa in enumerate(moments) for m in range(kappa + 1))


def _phase(g, grid):
    """``exp(2 pi i g.r)`` on the grid for ``g`` ``(3,)`` in units of the reciprocal vectors."""
    e = [jnp.exp(2j * jnp.pi * g[c] * jnp.arange(m) / m) for c, m in enumerate(grid)]
    return e[0][:, None, None] * e[1][:, None] * e[2]


@lru_cache(maxsize=4)
def _everywhere_program(mesh, n: int):
    """The first ``n`` bands of ``(k, band, ...)``, split over the ranks by bands, on every rank."""
    p_y = int(mesh.shape["y"])

    def local(x):
        nb_loc = int(x.shape[1])
        ids = (lax.axis_index("x") * p_y + lax.axis_index("y")) * nb_loc + jnp.arange(nb_loc, dtype=jnp.int32)
        dst = jnp.where(ids < n, ids, jnp.int32(n))

        def one_k(x_k):
            return ordered_psum(jnp.zeros((n, *x_k.shape[1:]), x_k.dtype).at[dst].set(x_k, mode="drop"), ("x", "y"))
        return lax.map(one_k, x)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_BY_BAND,), out_specs=P(), check_vma=False))


@lru_cache(maxsize=8)
def _rows_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, terms: tuple, n_w: int, n_out: int,
                  n_q: int, stream: bool):
    """``Pi`` of ``n_q`` q for ``b`` points of every rank from ``first`` on: ``n_q`` times ``(n_out, b, n_G)``, not yet over ``N_k``.

    ``psi`` ``(k, i, s, n_g)`` and ``at`` ``(k, i, s, mu)`` are the filled orbitals on their spheres and at all
    points, ``weights`` ``(n_w, k, i)`` the occupations times powers of the energies; ``target`` ``(q, k)`` and
    ``shift`` ``(q, k, 3)`` say where ``k + q`` lies.  The density matrices of a tile are made once for all q;
    ``stream``: two k at a time for every q instead, where those of all k do not fit.
    """
    p_y, grid = int(mesh.shape["y"]), plan.fft_grid

    def local(psi, at, weights, first, index_k, index_q, target, shift):
        n_k, n_g = int(psi.shape[0]), int(psi.shape[-1])
        mine = (lax.axis_index("x") * p_y + lax.axis_index("y")) * n_loc + first + jnp.arange(b)

        def density(k):
            """``D_w(r_mu, r)`` of the rank's points: ``(w, b, s, t, *grid)``."""
            a = jnp.take(at[k], mine, axis=2)
            part = jnp.einsum("wi,ism,itg->wmstg", weights[:, k], jnp.conj(a), psi[k])
            box = plan.scatter_to_compact(part.reshape(-1, n_g), index_k[k], compact_index=True)
            return plan.compact_to_rbox(box, norm="forward").reshape(n_w, b, ns, ns, *grid)
        dens = None if stream else lax.map(density, jnp.arange(n_k))

        def one_q(of_q):
            index, to, by = of_q

            def add(total, k):
                left, right = (density(j) if stream else dens[j] for j in (k, to[k]))
                new = [sum(c * jnp.sum(jnp.conj(left[wl]) * right[wr], axis=(1, 2)) for o, wl, wr, c in terms if o == out)
                       for out in range(n_out)]
                return total + jnp.stack(new) * _phase(-by[k], grid), None
            total, _ = lax.scan(add, jnp.zeros((n_out, b, *grid), jnp.complex128), jnp.arange(n_k))
            return plan_z.gather_from_compact(plan_z.rbox_to_compact(total.reshape(-1, *grid), norm="forward"),
                                              index, compact_index=True).reshape(n_out, b, -1)
        out = lax.map(one_q, (index_q, target, shift))
        return tuple(out[i] for i in range(n_q))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(),) * 8, out_specs=(_BY_ROW,) * n_q, check_vma=False))


@lru_cache(maxsize=4)
def _real_rows_program(mesh):
    """The real rows of ``Re Pi`` where q = -q, as the fields themselves come; ``partner``: the place of ``-G - 2q``."""
    return jax.jit(shard_map(real_part_rows, mesh=mesh, in_specs=(_BY_ROW, P()), out_specs=_BY_ROW, check_vma=False))


@lru_cache(maxsize=4)
def _put_program(mesh):
    """The rows of a tile into those of all points, from ``first`` on every rank."""
    def local(rows, tile, first):
        return lax.dynamic_update_slice_in_dim(rows, tile, first, axis=1)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_BY_ROW, _BY_ROW, P()), out_specs=_BY_ROW, check_vma=False),
                   donate_argnums=0)


@lru_cache(maxsize=4)
def _overlap_program(mesh, real: bool):
    """``Y_(nu mu) = sum_G conj(F_nu) Pi_mu`` of every moment as faces; between real rows a real product."""
    p = int(mesh.shape["x"])

    def local(field, rows):
        return lax.map(lambda r: wave_rows_product(field[0], r, p, conj=not real), rows)
    return compiled(mesh, local, (_BY_ROW, _BY_ROW), _FACE)


@lru_cache(maxsize=8)
def _points_program(mesh, ns: int, terms: tuple, n_w: int, n_out: int):
    """``S_(mu' mu) = Pi_mu(r_mu')`` of one q as faces ``(n_out, mu', mu)``, not yet over ``N_k``."""
    p_x, p_y = int(mesh.shape["x"]), int(mesh.shape["y"])

    def local(at, weights, target):
        n_k, n = int(at.shape[0]), int(at.shape[-1])
        m_x, m_y = n // p_x, n // p_y
        rows, cols = lax.axis_index("x") * m_x + jnp.arange(m_x), lax.axis_index("y") * m_y + jnp.arange(m_y)

        def density(k):
            """``D_w`` at the points: ``(w, mu', t, mu, s)``."""
            return jnp.einsum("wi,itm,isn->wmtns", weights[:, k], jnp.take(at[k], rows, axis=2),
                              jnp.conj(jnp.take(at[k], cols, axis=2)))

        def add(total, k):
            left, right = density(k), density(target[k])
            new = [sum(c * jnp.sum(jnp.conj(left[wl]) * right[wr], axis=(1, 3)) for o, wl, wr, c in terms if o == out)
                   for out in range(n_out)]
            return total + jnp.stack(new), None
        return lax.scan(add, jnp.zeros((n_out, m_x, m_y), jnp.complex128), jnp.arange(n_k))[0]
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(),) * 3, out_specs=_FACE, check_vma=False))


@lru_cache(maxsize=8)
def _repeat_program(mesh, n: int):
    return jax.jit(lambda h: jnp.broadcast_to(h, (n, *h.shape[1:])), out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=8)
def _subtract_program(mesh, places: tuple):
    """``moments[kappa] - d[o]`` for the moments ``places`` of the first orbital set."""
    def subtract(moments, d):
        for o, kappa in enumerate(places):
            moments = moments.at[kappa].add(-(d[o] if jnp.iscomplexobj(moments) else jnp.real(d[o])).astype(moments.dtype))
        return moments
    return jax.jit(subtract, out_shardings=NamedSharding(mesh, _FACE), donate_argnums=0)


def first_order(ops, y, s, h, *, scale: float):
    """``X + X^+ - 2 M~`` as ``Z + Z^+``, ``Z = (Y - h^+ S scale) h scale``: what the fitted filled pairs miss.

    ``y`` and ``s`` ``(n, mu, mu)`` are the overlaps with the fields and the products at the points, ``h``
    ``(n, mu, mu)`` the frame of the subtraction (``h_sub``), ``scale`` ``1 / N_r``.  All in one number field.
    """
    fitted = ops.mm(h, s, ta="C")
    z = ops.mm(ops.lin((1.0, y), (-scale, fitted)), h, alpha=scale)
    return ops.lin((2.0, ops.herm(z)))


def _good_size(n: int) -> int:
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


class FilledPairs:
    """The filled orbitals on their spheres and at the points; :meth:`subtract` corrects the closure of one q."""

    def __init__(self, fields, wfn, meta, levels, mesh, *, n_moments: int, moments=None):
        from common.collectives import device_put_process_local
        from runtime.tiles import static_cap_bytes
        from .band_tail_exact import _values_program
        from .band_tail_orbitals import load_orbital_blocks

        started = time.monotonic()
        self.mesh, self.fields = mesh, fields
        self._kept, self._rows_room = {}, None                           # rows of q that were made ahead
        self.places = tuple(k for k in (MOMENTS if moments is None else moments) if k < int(n_moments))
        self.terms, self.n_w = pair_terms(self.places), max(self.places) + 1
        rep = NamedSharding(mesh, P())

        def put(x):
            return device_put_process_local(np.ascontiguousarray(x) if np.ndim(x) else np.asarray(x), rep)
        self._put = put
        e, occ = np.asarray(levels.band_energy, float), np.asarray(levels.occupation, float)
        filled = np.flatnonzero((np.abs(occ) > 1.0e-10).any(axis=0))
        nv = self.n_filled = int(filled.max()) + 1
        f = np.zeros((e.shape[0], nv))
        f[:, : min(nv, occ.shape[1])] = occ[:, :nv]
        x = e[:, :nv] - float(levels.top_ry)
        weights = np.stack([f * x**m for m in range(self.n_w)])

        # ---- the plane waves on a grid that is just large enough for the products and their projection
        box, full = np.asarray(wfn.box_index(k="full_bz")), np.asarray(fields.crystal.grid)
        self.n_k, self.n_r = int(box.shape[0]), float(np.prod(full))
        live = box < int(np.prod(full))
        g = np.stack(np.unravel_index(np.where(live, box, 0), tuple(full)), axis=-1)
        g = np.where(live[..., None], (g + full // 2) % full - full // 2, 0)
        z_live = np.asarray(fields.live) & (np.asarray(fields.v) > 0.0)
        g_z = np.where(z_live[:, None, :], fields.g, 0)
        grid = tuple(_good_size(int(2 * np.abs(g[..., c]).max() + np.abs(g_z[:, c]).max() + 2)) for c in range(3))
        self.grid = grid
        self.plan = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], grid, mask=live)
        self.plan_z = SphereBoxPlan.from_gvecs(g_z[:, 0], g_z[:, 1], g_z[:, 2], grid, mask=z_live)

        def compact(plan_i, g_i, on):
            flat = np.ravel_multi_index(tuple(np.moveaxis(g_i % np.asarray(plan_i.fft_grid), -1, 0)), plan_i.fft_grid)
            size = int(np.prod(plan_i.bbox_shape))
            return np.where(on, plan_i.compact_box_index_np(np.where(on, flat, 0)),
                            size + np.arange(g_i.shape[-2])).astype(np.int32)
        self._index_q = compact(self.plan_z, np.moveaxis(g_z, 1, 2), z_live)
        k_crys = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        moved = k_crys[:, None] + np.asarray(fields.q)[None]                          # (k, q, 3)
        apart = moved[:, :, None] - k_crys[None, None]
        self._target = np.argmin(np.sum(np.abs(apart - np.rint(apart)), axis=-1), axis=-1).astype(np.int32)
        shift = moved - k_crys[self._target]
        miss = float(np.abs(shift - np.rint(shift)).max()) if shift.size else 0.0
        if not miss < 1.0e-6:
            raise ValueError(
                f"GATE band_tail_exact_kgrid: got: k + q misses the k-grid by {miss:.2e}; want: every k + q on the "
                "full k-grid (error < 1e-6); why: the exact product of the filled pairs takes the orbitals at "
                "k + q; fix: use a commensurate k/q grid or set band_tail_exact = false.")
        self._shift = np.rint(shift)

        # ---- the filled orbitals and their values at the points, on every rank
        blocks = load_orbital_blocks(wfn, e[:, :nv], mesh=mesh, grid=tuple(int(v) for v in full), per_orbital_bytes=1.0e6)
        psi_raw, owned = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=False)
        at_raw = None
        try:
            nb, self.ns = int(psi_raw.shape[1]), int(psi_raw.shape[2])
            room, basis = static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30), meta.mu_basis
            self._room = float(room)
            whole = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], tuple(int(v) for v in full), mask=live)
            n_tile = max(1, min(nb // int(mesh.size), int(room // (48.0 * self.ns * self.n_r))))
            fixed = (put(np.asarray(basis.packed_indices, dtype=np.int32)), put(compact(whole, g, live)), put(k_crys))
            try:
                at_raw = _values_program(mesh, whole, tuple(int(v) for v in basis.lattice), n_tile)(psi_raw, *fixed)
            finally:
                safe_delete(*fixed)
            everywhere = _everywhere_program(mesh, nv)
            self.psi = everywhere(psi_raw)
            at = everywhere(at_raw)
            mask = put(np.asarray(basis.active_mask, np.float64))
            self.at = jax.jit(lambda a, m: a * m, out_shardings=rep)(at, mask)
            safe_delete(at, mask)
        finally:
            if owned:
                safe_delete(psi_raw)
            if at_raw is not None:
                safe_delete(at_raw)
            if hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()
        self.weights, self.index_k = put(weights), put(compact(self.plan, g, live))
        self.n_loc = int(basis.n_packed) // int(mesh.size)
        jax.block_until_ready((self.psi, self.at))
        self.seconds = time.monotonic() - started                       # orbitals, and every call of subtract

    def release(self) -> None:
        """Idempotently free what waits on the devices."""
        for name in ("psi", "at", "weights", "index_k"):
            x = getattr(self, name, None)
            if x is not None:
                safe_delete(x)
                setattr(self, name, None)
        safe_delete(*self._kept.values())
        self._kept.clear()

    def _tile(self) -> tuple:
        """``(points per rank and step, whether the density matrices come two k at a time, q per pass)``."""
        from runtime.tiles import static_cap_bytes
        n_grid, n_out = float(np.prod(self.grid)), len(self.places)
        every = 16.0 * n_grid * self.ns * self.ns * self.n_w
        stream = every * self.n_k > 0.5 * self._room
        size = every * (2 if stream else self.n_k) + 16.0 * n_grid * (3 * n_out + 2 * self.ns * self.ns)
        b = max(1, min(self.n_loc, int(self._room // size)))
        rows_of_q = 16.0 * n_out * self.n_loc * float(self._index_q.shape[-1])
        room = self._rows_room if self._rows_room is not None else static_cap_bytes(1.0 / 6.0, floor=1 << 30, ceil=16 << 30)
        n_q = max(1, min(int(self._index_q.shape[0]), int(room // max(rows_of_q, 1.0))))
        return -(-self.n_loc // -(-self.n_loc // b)), bool(stream), n_q

    def _make(self, iq: int) -> None:
        """``Pi`` of the q from ``iq`` on, as many as find room, from the same density matrices: ``(moment, mu, n_G)`` each."""
        put = self._put
        b, stream, n_q = self._tile()
        n_all, n_g = int(self._index_q.shape[0]), int(self._index_q.shape[-1])
        qs = [min(iq + j, n_all - 1) for j in range(n_q)]              # the last pass repeats its last q
        run = _rows_program(self.mesh, self.plan, self.plan_z, b, self.n_loc, self.ns, self.terms, self.n_w,
                            len(self.places), n_q, stream)
        fixed = (put(self._index_q[qs]), put(np.ascontiguousarray(self._target[:, qs].T)),
                 put(np.ascontiguousarray(np.moveaxis(self._shift[:, qs], 1, 0))))
        out = [None] * n_q
        try:
            for done in range(0, self.n_loc, b):
                first = put(np.int32(min(done, self.n_loc - b)))       # the last tile overlaps: the same rows again
                tiles = run(self.psi, self.at, self.weights, first, self.index_k, *fixed)
                for j, tile in enumerate(tiles):
                    if b == self.n_loc:
                        out[j] = tile
                        continue
                    if out[j] is None:
                        out[j] = jnp.zeros((tile.shape[0], self.n_loc * int(self.mesh.size), n_g), tile.dtype,
                                           device=NamedSharding(self.mesh, _BY_ROW))
                    out[j] = _put_program(self.mesh)(out[j], tile, first)
                    safe_delete(tile)
        finally:
            safe_delete(*fixed)
        for j, q in enumerate(qs):
            if q in self._kept or qs.index(q) != j:
                safe_delete(out[j])
            else:
                self._kept[q] = out[j]

    def rows(self, iq: int, real: bool, partner=None):
        """``Pi`` of one q at all points, ``(moment, mu, n_G)`` split over the ranks by rows; not yet over ``N_k``.

        ``real``: the real rows of ``Re Pi`` (q = -q); ``partner``: the place of ``-G - 2q`` among the plane waves.
        """
        if iq not in self._kept:
            self._make(iq)
        out = self._kept.pop(iq)
        if not real:
            return out
        halved = _real_rows_program(self.mesh)(out, partner)
        safe_delete(out)
        return halved

    def first_order(self, iq: int, f, waves, h):
        """``X + X^+ - 2 M~`` of one q ``(moment, nu, nu)`` in ``Ry^kappa``; ``f`` its fields, ``h`` ``(1, nu, mu)``."""
        from . import band_tail_algebra as algebra
        mesh, n_out = self.mesh, len(self.places)
        real = not jnp.iscomplexobj(f)
        rows = self.rows(iq, real, waves.partner if real else None)
        y = _overlap_program(mesh, real)(f, rows)
        safe_delete(rows)
        target = self._put(self._target[:, iq])
        s = _points_program(mesh, self.ns, self.terms, self.n_w, n_out)(self.at, self.weights, target)
        safe_delete(target)
        one = real and not jnp.iscomplexobj(h)                          # the field of the matrices
        h_all = _repeat_program(mesh, n_out)(algebra.in_field(h, mesh, real=one))
        y_f, s_f = algebra.in_field(y, mesh, real=one), algebra.in_field(s, mesh, real=one)
        d = first_order(algebra.face_ops(mesh), y_f, s_f, h_all, scale=1.0 / self.n_r)
        safe_delete(*{id(x): x for x in (y, s, y_f, s_f, h_all)}.values())
        out = algebra.face_ops(mesh).lin((1.0 / self.n_k, d))
        safe_delete(d)
        return out

    def subtract(self, iq: int, f, waves, moments, h):
        """The closure moments ``(set kappa, nu, mu)`` of one q without the first order of the fitted filled pairs."""
        started = time.monotonic()
        d = self.first_order(iq, f, waves, h)
        out = jax.block_until_ready(_subtract_program(self.mesh, self.places)(moments, d))
        safe_delete(d)
        self.seconds += time.monotonic() - started
        return out
