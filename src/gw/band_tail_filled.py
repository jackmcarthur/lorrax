"""One exact product for the pairs of two filled orbitals that the closure of W subtracts.

With one exact charge ``rho = psi_i* psi_a`` the fit error enters squared (as in :mod:`gw.band_tail_exact`):

    sum c c^+  ~  X + X^+ - M~,      X = Y h / N_r,      Y_(nu mu) = sum_G conj(F_nu(G)) Pi_mu(G),
    Pi_mu(r) = sum_k sum_(s t) conj(D^k_mu,st(r)) D^(k+q)_mu,st(r),   S_(mu' mu) = Pi_mu(r_mu'),
    D^k_mu,st(r) = sum_i w_{k,i} conj(psi_i,s(r_mu)) u_i,t(r).

Orbitals stay band-sharded ``P(None, ('x', 'y'), None, None)`` (``O(1/P)`` HBM); on regular k-grids,
exact ``q``-separation via :func:`ffi.fft.make_local_kfft_klead` builds all ``N_k`` densities and all
``N_q`` point matrices ``S^{(q)}`` in one pass over ``N_k``.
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
from ffi.fft import make_local_kfft_klead
from lxkit import ordered_psum_scatter

from .wave_rows import _panels, compiled, real_part_rows, unpair_rows, wave_rows_product

_BY_ROW = P(None, ("x", "y"), None)
_BAND_4D = P(None, ("x", "y"), None, None)
_BAND_W = P(None, None, ("x", "y"))
_FACE = P(None, "x", "y")
MOMENTS = (0,)


def pair_terms(moments) -> tuple:
    """``(output, power of e_i, power of e_a, factor)`` of ``(e_a - e_i)^kappa`` for every ``kappa``."""
    return tuple((o, kappa - m, m, float(comb(kappa, m)) * (-1.0) ** (kappa - m))
                 for o, kappa in enumerate(moments) for m in range(kappa + 1))


def pair_occupation_weights(occ, energy, e_top: float, moments) -> tuple[np.ndarray, tuple]:
    """``(weights (n_ch, N_k, nv), terms ((out_idx, left_ch, right_ch, coeff), ...))`` for filled pairs.

    Default semiconductor/insulator law: ``f_{k,i} f_{k',a} (e_{k',a} - e_{k,i})^kappa``.
    Swapping in multi-threshold metal weights (e.g. ``min(f_i, f_a) = sum_theta a_theta 1_{f_i>=theta} 1_{f_a>=theta}``)
    requires editing only this helper (zero kernel changes).
    """
    e, o = np.asarray(energy, dtype=np.float64), np.asarray(occ, dtype=np.float64)
    filled = np.flatnonzero((np.abs(o) > 1.0e-10).any(axis=0))
    nv = int(filled.max()) + 1 if filled.size else 1
    f = np.zeros((e.shape[0], nv), dtype=np.float64)
    f[:, :min(nv, o.shape[1])] = o[:, :nv]
    x = e[:, :nv] - float(e_top)
    return np.stack([f * x**m for m in range((max(moments) + 1) if moments else 1)]), pair_terms(moments)


def _phase(g, grid):
    """``exp(2 pi i g.r)`` on the grid for ``g`` ``(3,)`` in units of the reciprocal vectors."""
    e = [jnp.exp(2j * jnp.pi * g[c] * jnp.arange(m) / m) for c, m in enumerate(grid)]
    return e[0][:, None, None] * e[1][:, None] * e[2]


def _validate_kgrid(kgrid, k_crys: np.ndarray, q_crys: np.ndarray, target: np.ndarray):
    """Validate an exact 3D cyclic lattice bijection ``(kgrid_t, k_of_grid, k_rel, q_flat)``, else ``None``."""
    if kgrid is None:
        return None
    kg, nk = np.asarray(kgrid, dtype=np.int64), int(k_crys.shape[0])
    if kg.shape != (3,) or not np.all(kg > 0) or int(np.prod(kg)) != nk:
        return None
    u_k, u_q = (k_crys - k_crys[0]) * kg[None], q_crys * kg[None]
    if any(u.size and float(np.abs(u - np.rint(u)).max()) >= 1.0e-6 for u in (u_k, u_q)):
        return None
    kg_t = tuple(int(v) for v in kg)
    idx_k, idx_q = np.rint(u_k).astype(np.int64) % kg, np.rint(u_q).astype(np.int64) % kg
    flat_k = np.ravel_multi_index(tuple(idx_k.T), kg_t)
    if len(np.unique(flat_k)) != nk:
        return None
    k_of_grid = np.empty(nk, dtype=np.int32)
    k_of_grid[flat_k] = np.arange(nk, dtype=np.int32)
    q_flat = np.ravel_multi_index(tuple(idx_q.T), kg_t).astype(np.int32) if q_crys.shape[0] else np.zeros(0, np.int32)
    if q_crys.shape[0]:
        moved = (idx_k[:, None] + idx_q[None]) % kg
        if not np.array_equal(k_of_grid[np.ravel_multi_index(tuple(moved.reshape(-1, 3).T), kg_t)].reshape(target.shape), target):
            return None
    return kg_t, k_of_grid, np.ascontiguousarray(k_crys[k_of_grid] - k_crys[0], dtype=np.float64), q_flat


def _kffts(mesh, kgrid):
    if kgrid is None:
        return None, None
    return (make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="backward"),
            make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="backward"))


def _contract_terms(left, right, terms: tuple, n_out: int, spin_axes: tuple, lead_k: bool):
    return jnp.stack([
        sum(c * jnp.sum(jnp.conj(left[:, wl] if lead_k else left[wl])
                        * (right[:, wr] if lead_k else right[wr]), axis=spin_axes)
            for o, wl, wr, c in terms if o == out)
        for out in range(n_out)
    ], axis=1 if lead_k else 0)


@lru_cache(maxsize=4)
def _mask_at_program(mesh):
    """Zero inactive centroid padding slots on band-sharded ``at (k, band, s, mu)`` in place."""
    return jax.jit(shard_map(lambda a, m: a * m, mesh=mesh, in_specs=(_BAND_4D, P()), out_specs=_BAND_4D, check_vma=False),
                   out_shardings=NamedSharding(mesh, _BAND_4D), donate_argnums=0)


def _density_k(psi, at, weights, index_k, k, chunk, plan, p: int, b: int, ns: int, n_w: int):
    """Band-sharded ``D_k(r_mu, r)`` for this rank's ``b`` points via ``<= 256 MiB`` GEMM + psum_scatter panels."""
    nb_loc, n_g = int(psi.shape[1]), int(psi.shape[-1])
    wa = jnp.transpose(weights[:, k, :, None, None] * jnp.conj(jnp.take(at[k], chunk, axis=2))[None],
                       (0, 3, 2, 1)).reshape(n_w * p * b * ns, nb_loc)
    width, n_panel = _panels(n_g, 16.0 * float(n_w * p * b * ns * ns))

    def _one_panel(at_g):
        psi_p = lax.dynamic_slice_in_dim(psi[k], at_g, width, axis=2).reshape(nb_loc, ns * width)
        return ordered_psum_scatter((wa @ psi_p).reshape(n_w, p * b, ns, ns, width), ("x", "y"),
                                    scatter_dimension=1, tiled=True)

    if n_panel == 1:
        c_k = _one_panel(jnp.int32(0))
    else:
        c_k, _ = lax.scan(
            lambda buf, j: (lax.dynamic_update_slice_in_dim(
                buf, _one_panel(jnp.minimum(j * width, n_g - width)), jnp.minimum(j * width, n_g - width), axis=4), None),
            jnp.zeros((n_w, b, ns, ns, n_g), psi.dtype),
            lax.optimization_barrier(jnp.arange(n_panel, dtype=jnp.int32)))
    box = plan.scatter_to_compact(c_k.reshape(-1, n_g), index_k[k], compact_index=True)
    return plan.compact_to_rbox(box, norm="forward").reshape(n_w, b, ns, ns, *plan.fft_grid)


@lru_cache(maxsize=16)
def _rows_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, terms: tuple, n_w: int, n_out: int,
                  n_q: int, stream: bool, kgrid: tuple | None = None, real_gamma: bool = False):
    """``Pi`` of ``n_q`` q for ``b`` centroids/rank: exact k-FFT ``q``-separation when ``kgrid`` given, else direct."""
    p, grid = int(mesh.size), plan.fft_grid
    kfft_fwd, kfft_inv = _kffts(mesh, kgrid if (kgrid is not None and not stream) else None)

    def _to_waves(total, index, partner):
        if real_gamma:
            m = n_out * b
            r = total.real.reshape(m, *grid)
            if m % 2:
                r = jnp.pad(r, ((0, 1), (0, 0), (0, 0), (0, 0)))
            g = plan_z.gather_from_compact(
                plan_z.rbox_to_compact(lax.complex(r[0::2], r[1::2]), norm="forward"), index, compact_index=True)
            return unpair_rows(g, partner)[:m].reshape(n_out, b, -1)
        return plan_z.gather_from_compact(
            plan_z.rbox_to_compact(total.reshape(-1, *grid), norm="forward"), index, compact_index=True
        ).reshape(n_out, b, -1)

    def local(psi, at, weights, first, index_k, k_of_grid, k_rel, index_q, q_arg1, q_arg2, partner):
        n_k = int(psi.shape[0])
        ks = lax.optimization_barrier(jnp.arange(n_k, dtype=jnp.int32))
        chunk = (jnp.arange(p, dtype=jnp.int32)[:, None] * n_loc + first + jnp.arange(b, dtype=jnp.int32)[None]).reshape(-1)
        dens_k = lambda k: _density_k(psi, at, weights, index_k, k, chunk, plan, p, b, ns, n_w)
        if kfft_fwd is not None:
            d_r = kfft_fwd(lax.map(lambda g: dens_k(k_of_grid[g]) * _phase(k_rel[g], grid), ks))
            conv_q = kfft_inv(_contract_terms(d_r, d_r, terms, n_out, (2, 3), True))
            out = lax.map(lambda x: _to_waves(conv_q[x[1]] * _phase(-x[2], grid), x[0], partner), (index_q, q_arg1, q_arg2))
        else:
            dens = None if stream else lax.map(dens_k, ks)
            one_q = lambda x: _to_waves(lax.scan(
                lambda tot, k: (tot + _contract_terms(
                    dens_k(k) if stream else dens[k], dens_k(x[1][k]) if stream else dens[x[1][k]],
                    terms, n_out, (1, 2), False) * _phase(-x[2][k], grid), None),
                jnp.zeros((n_out, b, *grid), jnp.complex128), ks)[0], x[0], partner)
            out = lax.map(one_q, (index_q, q_arg1, q_arg2))
        return tuple(out[i] for i in range(n_q))

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_BAND_4D, _BAND_4D, _BAND_W, *([P()] * 8)), out_specs=(_BY_ROW,) * n_q, check_vma=False))


@lru_cache(maxsize=4)
def _real_rows_program(mesh):
    return jax.jit(shard_map(real_part_rows, mesh=mesh, in_specs=(_BY_ROW, P()), out_specs=_BY_ROW, check_vma=False))


@lru_cache(maxsize=4)
def _put_program(mesh):
    return jax.jit(shard_map(lambda rows, tile, first: lax.dynamic_update_slice_in_dim(rows, tile, first, axis=1),
                             mesh=mesh, in_specs=(_BY_ROW, _BY_ROW, P()), out_specs=_BY_ROW, check_vma=False), donate_argnums=0)


@lru_cache(maxsize=4)
def _overlap_program(mesh, real: bool):
    p = int(mesh.shape["x"])
    return compiled(mesh, lambda field, rows: lax.map(lambda r: wave_rows_product(field[0], r, p, conj=not real), rows),
                    (_BY_ROW, _BY_ROW), _FACE)


@lru_cache(maxsize=16)
def _points_all_q_program(mesh, m_x: int, m_y: int, b_x: int, b_y: int, ns: int, terms: tuple,
                          n_w: int, n_out: int, kgrid: tuple | None = None, n_q: int = 1):
    """Build ``S^{(q)}`` for ``n_q`` q via 2-step ``ordered_psum_scatter`` (``x`` then ``y``) + k-FFT when ``kgrid`` given."""
    p_x, p_y = int(mesh.shape["x"]), int(mesh.shape["y"])
    kfft_fwd, kfft_inv = _kffts(mesh, kgrid)
    rr, cc = np.meshgrid(np.minimum(np.arange(0, m_x, b_x, dtype=np.int32), m_x - b_x),
                         np.minimum(np.arange(0, m_y, b_y, dtype=np.int32), m_y - b_y), indexing="ij")
    r_sched_np, c_sched_np = np.ascontiguousarray(rr.ravel()), np.ascontiguousarray(cc.ravel())

    def local(at, weights, k_of_grid, q_or_target):
        n_k, nb_loc = int(at.shape[0]), int(at.shape[1])
        ks = lax.optimization_barrier(jnp.arange(n_k, dtype=jnp.int32))

        def _one_tile(r0, c0):
            all_r = (jnp.arange(p_x, dtype=jnp.int32)[:, None] * m_x + r0 + jnp.arange(b_x, dtype=jnp.int32)[None]).reshape(-1)
            all_c = (jnp.arange(p_y, dtype=jnp.int32)[:, None] * m_y + c0 + jnp.arange(b_y, dtype=jnp.int32)[None]).reshape(-1)

            def dens(k):
                wa = jnp.transpose(weights[:, k, :, None, None] * jnp.take(at[k], all_r, axis=2)[None],
                                   (0, 3, 2, 1)).reshape(n_w * p_x * b_x * ns, nb_loc)
                rhs = jnp.transpose(jnp.conj(jnp.take(at[k], all_c, axis=2)), (0, 2, 1)).reshape(nb_loc, p_y * b_y * ns)
                part = ordered_psum_scatter((wa @ rhs).reshape(n_w, p_x * b_x, ns, p_y * b_y, ns), "x",
                                            scatter_dimension=1, tiled=True)
                return ordered_psum_scatter(part, "y", scatter_dimension=3, tiled=True)

            if kfft_fwd is not None:
                d_r = kfft_fwd(lax.map(lambda g: dens(k_of_grid[g]), ks))
                return kfft_inv(_contract_terms(d_r, d_r, terms, n_out, (2, 4), True))[q_or_target]
            return lax.scan(
                lambda tot, k: (tot + _contract_terms(dens(k), dens(q_or_target[k]), terms, n_out, (1, 3), False), None),
                jnp.zeros((n_out, b_x, b_y), jnp.complex128), ks)[0][None]

        if len(r_sched_np) == 1:
            s_all = _one_tile(jnp.int32(0), jnp.int32(0))
        else:
            sched, z0 = lax.optimization_barrier((jnp.asarray(r_sched_np), jnp.asarray(c_sched_np))), jnp.int32(0)
            s_all, _ = lax.scan(
                lambda buf, rc: (lax.dynamic_update_slice(buf, _one_tile(rc[0], rc[1]), (z0, z0, rc[0], rc[1])), None),
                jnp.zeros((n_q, n_out, m_x, m_y), jnp.complex128), sched)
        return tuple(s_all[i] for i in range(n_q))

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_BAND_4D, _BAND_W, P(), P()), out_specs=(_FACE,) * n_q, check_vma=False))


@lru_cache(maxsize=8)
def _repeat_program(mesh, n: int):
    return jax.jit(lambda h: jnp.broadcast_to(h, (n, *h.shape[1:])), out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=8)
def _subtract_program(mesh, places: tuple):
    def subtract(moments, d):
        for o, kappa in enumerate(places):
            moments = moments.at[kappa].add(-(d[o] if jnp.iscomplexobj(moments) else jnp.real(d[o])).astype(moments.dtype))
        return moments
    return jax.jit(subtract, out_shardings=NamedSharding(mesh, _FACE), donate_argnums=0)


def first_order(ops, y, s, h, *, scale: float):
    """``X + X^+ - 2 M~`` as ``Z + Z^+``, ``Z = (Y - h^+ S scale) h scale``: what the fitted filled pairs miss."""
    z = ops.mm(ops.lin((1.0, y), (-scale, ops.mm(h, s, ta="C"))), h, alpha=scale)
    return ops.lin((2.0, ops.herm(z)))


def _cache_qs(kept: dict, qs: list, items, wrap=lambda x: x) -> None:
    for j, q in enumerate(qs):
        if q in kept or qs.index(q) != j:
            safe_delete(items[j])
        else:
            kept[q] = wrap(items[j])


class FilledPairs:
    """Band-sharded filled orbitals on spheres and at centroids; :meth:`subtract` corrects the closure of one q."""

    def __init__(self, fields, wfn, meta, levels, mesh, *, n_moments: int, moments=None):
        from common.collectives import device_put_process_local
        from runtime.tiles import static_cap_bytes
        from .band_tail_exact import _good_size, _values_program
        from .band_tail_orbitals import load_orbital_blocks

        started = time.monotonic()
        self.mesh, self._kept, self._kept_s, self._rows_room = mesh, {}, {}, None
        self.places = tuple(k for k in (MOMENTS if moments is None else moments) if k < int(n_moments))
        rep = NamedSharding(mesh, P())
        put = lambda x: device_put_process_local(np.ascontiguousarray(x) if np.ndim(x) else np.asarray(x), rep)
        self._put = put
        weights, self.terms = pair_occupation_weights(levels.occupation, levels.band_energy, levels.top_ry, self.places)
        self.n_w, self.n_filled = int(weights.shape[0]), int(weights.shape[2])

        box, full = np.asarray(wfn.box_index(k="full_bz")), np.asarray(fields.crystal.grid)
        self.n_k, self.n_r = int(box.shape[0]), float(np.prod(full))
        live = box < int(np.prod(full))
        g = np.where(live[..., None], (np.stack(np.unravel_index(np.where(live, box, 0), tuple(full)), axis=-1)
                                       + full // 2) % full - full // 2, 0)
        z_live = np.asarray(fields.live) & (np.asarray(fields.v) > 0.0)
        g_z = np.where(z_live[:, None, :], fields.g, 0)
        self.grid = tuple(_good_size(int(2 * np.abs(g[..., c]).max() + np.abs(g_z[:, c]).max() + 2)) for c in range(3))
        self.plan = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], self.grid, mask=live)
        self.plan_z = SphereBoxPlan.from_gvecs(g_z[:, 0], g_z[:, 1], g_z[:, 2], self.grid, mask=z_live)
        compact = lambda pi, gi, on: np.where(
            on, pi.compact_box_index_np(np.where(on, np.ravel_multi_index(
                tuple(np.moveaxis(gi % np.asarray(pi.fft_grid), -1, 0)), pi.fft_grid), 0)),
            int(np.prod(pi.bbox_shape)) + np.arange(gi.shape[-2])).astype(np.int32)
        self._index_q = compact(self.plan_z, np.moveaxis(g_z, 1, 2), z_live)
        k_crys, self._q_crys = np.asarray(wfn.kvecs(k="full_bz"), float), np.asarray(fields.q, float)
        moved = k_crys[:, None] + self._q_crys[None]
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
        ksep = _validate_kgrid(getattr(meta, "kgrid", None), k_crys, self._q_crys, self._target)
        self._kgrid, self._k_of_grid, self._k_rel, self._q_flat = (None,) * 4 if ksep is None else ksep

        blocks = load_orbital_blocks(wfn, np.asarray(levels.band_energy, float)[:, :self.n_filled],
                                     mesh=mesh, grid=tuple(int(v) for v in full), per_orbital_bytes=1.0e6)
        psi_raw, owned = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=False)
        self.psi, self.at, self._owns_psi, at_raw = None, None, bool(owned), None
        try:
            nb, self.ns = int(psi_raw.shape[1]), int(psi_raw.shape[2])
            room, basis = static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30), meta.mu_basis
            self._room = float(room)
            whole = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], tuple(int(v) for v in full), mask=live)
            n_tile = max(1, min(nb // int(mesh.size), int(room // (48.0 * self.ns * self.n_r))))
            fixed = (put(np.asarray(basis.packed_indices, np.int32)), put(compact(whole, g, live)), put(k_crys))
            try:
                at_raw = _values_program(mesh, whole, tuple(int(v) for v in basis.lattice), n_tile)(psi_raw, *fixed)
            finally:
                safe_delete(*fixed)
            mask = put(np.asarray(basis.active_mask, np.float64))
            try:
                self.at, at_raw = _mask_at_program(mesh)(at_raw, mask), None
            finally:
                safe_delete(mask)
            self.psi = psi_raw
            w_pad = np.zeros((self.n_w, self.n_k, nb), dtype=np.float64)
            w_pad[:, :, :self.n_filled] = weights
            self.weights = device_put_process_local(w_pad, NamedSharding(mesh, _BAND_W))
            self.index_k, self.n_loc = put(compact(self.plan, g, live)), int(basis.n_packed) // int(mesh.size)
        except BaseException:
            if owned and self.psi is None:
                safe_delete(psi_raw)
            safe_delete(at_raw)
            self.release()
            raise
        finally:
            if hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()
        jax.block_until_ready((self.psi, self.at))
        self.seconds = time.monotonic() - started

    def release(self) -> None:
        """Idempotently free what waits on the devices."""
        if self.psi is not None and getattr(self, "_owns_psi", True):
            safe_delete(self.psi)
        self.psi = None
        for name in ("at", "weights", "index_k"):
            safe_delete(getattr(self, name, None))
            setattr(self, name, None)
        safe_delete(*(v[0] if isinstance(v, tuple) else v for v in self._kept.values()))
        self._kept.clear()
        kept_s = getattr(self, "_kept_s", None)
        if kept_s:
            safe_delete(*kept_s.values())
            kept_s.clear()

    def _tile(self) -> tuple:
        from runtime.tiles import static_cap_bytes
        n_grid, n_out = float(np.prod(self.grid)), len(self.places)
        every = 16.0 * n_grid * self.ns * self.ns * self.n_w
        stream = every * self.n_k > 0.5 * self._room
        size = (2.0 * every * self.n_k + 16.0 * n_grid * (2 * n_out * self.n_k + n_out)
                if (getattr(self, "_kgrid", None) is not None and not stream)
                else every * (2 if stream else self.n_k) + 16.0 * n_grid * (3 * n_out + 2 * self.ns * self.ns))
        b = max(1, min(self.n_loc, int(self._room // max(size, 1.0))))
        room = self._rows_room if self._rows_room is not None else static_cap_bytes(1.0 / 6.0, floor=1 << 30, ceil=16 << 30)
        n_q = max(1, min(int(self._index_q.shape[0]), int(room // max(16.0 * n_out * self.n_loc * float(self._index_q.shape[-1]), 1.0))))
        return -(-self.n_loc // -(-self.n_loc // b)), bool(stream), n_q

    def _make(self, iq: int, *, real: bool = False, partner=None) -> None:
        put = self._put
        b, stream, n_q = self._tile()
        n_all, n_g = int(self._index_q.shape[0]), int(self._index_q.shape[-1])
        qs, q_crys_all = [min(iq + j, n_all - 1) for j in range(n_q)], getattr(self, "_q_crys", None)
        real_gamma = bool(real and partner is not None and len(set(qs)) == 1
                          and q_crys_all is not None and float(np.abs(q_crys_all[qs[0]]).max()) < 1.0e-12)
        kgrid = getattr(self, "_kgrid", None)
        use_qsep = kgrid is not None and not stream
        run = _rows_program(self.mesh, self.plan, self.plan_z, b, self.n_loc, self.ns, self.terms, self.n_w,
                            len(self.places), n_q, stream, kgrid if use_qsep else None, real_gamma)
        part_arg = partner if real_gamma else put(np.int32(0))
        fixed = ((put(self._k_of_grid), put(self._k_rel), put(self._index_q[qs]), put(self._q_flat[qs]), put(q_crys_all[qs]))
                 if use_qsep else
                 (put(np.int32(0)), put(np.float64(0.0)), put(self._index_q[qs]),
                  put(np.ascontiguousarray(self._target[:, qs].T)), put(np.ascontiguousarray(np.moveaxis(self._shift[:, qs], 1, 0)))))
        out = [None] * n_q
        try:
            for done in range(0, self.n_loc, b):
                first = put(np.int32(min(done, self.n_loc - b)))
                tiles = run(self.psi, self.at, self.weights, first, self.index_k, *fixed, part_arg)
                for j, tile in enumerate(tiles):
                    if b == self.n_loc:
                        out[j] = tile
                    else:
                        if out[j] is None:
                            out[j] = jnp.zeros((tile.shape[0], self.n_loc * int(self.mesh.size), n_g), tile.dtype,
                                               device=NamedSharding(self.mesh, _BY_ROW))
                        out[j] = _put_program(self.mesh)(out[j], tile, first)
                        safe_delete(tile)
                safe_delete(first)
        finally:
            safe_delete(*fixed)
            if not real_gamma:
                safe_delete(part_arg)
        _cache_qs(self._kept, qs, out, lambda x: (x, real_gamma))

    def rows(self, iq: int, real: bool, partner=None):
        """``Pi`` of one q at all points, ``(moment, mu, n_G)`` split over the ranks by rows; not yet over ``N_k``."""
        if iq not in self._kept:
            self._make(iq, real=real, partner=partner)
        out, is_real = self._kept.pop(iq) if isinstance(self._kept[iq], tuple) else (self._kept.pop(iq), False)
        if not real or is_real:
            return out
        halved = _real_rows_program(self.mesh)(out, partner)
        safe_delete(out)
        return halved

    def _points(self, iq: int):
        from runtime.tiles import static_cap_bytes, tile_units
        p_x, p_y = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        m_x, m_y, n_out = int(self.at.shape[-1]) // p_x, int(self.at.shape[-1]) // p_y, len(self.places)
        side = max(1, int(np.sqrt(tile_units(
            16.0 * self.n_w * self.ns * self.ns * max(p_x * p_y, self.n_k),
            max(m_x, m_y) ** 2, cap_bytes=min(128 << 20, int(0.25 * self._room)),
        ))))
        b_x = tile_units(1.0, m_x, balanced=True, cap_bytes=side)
        b_y = tile_units(1.0, m_y, balanced=True, cap_bytes=side)
        kgrid = getattr(self, "_kgrid", None)
        if kgrid is None:
            fixed = (self._put(np.int32(0)), self._put(self._target[:, iq]))
            try:
                return _points_all_q_program(self.mesh, m_x, m_y, b_x, b_y, self.ns, self.terms, self.n_w, n_out)(
                    self.at, self.weights, *fixed)[0]
            finally:
                safe_delete(*fixed)
        if iq not in self._kept_s:
            n_all = int(self._q_flat.shape[0])
            s_room = self._rows_room if self._rows_room is not None else static_cap_bytes(1.0 / 6.0, floor=1 << 30, ceil=16 << 30)
            n_q = tile_units(16.0 * n_out * m_x * m_y, n_all, cap_bytes=int(s_room))
            qs = [min(iq + j, n_all - 1) for j in range(n_q)]
            fixed = (self._put(self._k_of_grid), self._put(self._q_flat[qs]))
            try:
                built = _points_all_q_program(self.mesh, m_x, m_y, b_x, b_y, self.ns, self.terms,
                                              self.n_w, n_out, kgrid, n_q)(self.at, self.weights, *fixed)
            finally:
                safe_delete(*fixed)
            _cache_qs(self._kept_s, qs, built)
        return self._kept_s.pop(iq)

    def first_order(self, iq: int, f, waves, h):
        """``X + X^+ - 2 M~`` of one q ``(moment, nu, nu)`` in ``Ry^kappa``; ``f`` its fields, ``h`` ``(1, nu, mu)``."""
        from . import band_tail_algebra as algebra
        mesh, n_out, real = self.mesh, len(self.places), not jnp.iscomplexobj(f)
        rows = self.rows(iq, real, waves.partner if real else None)
        y = _overlap_program(mesh, real)(f, rows)
        safe_delete(rows)
        s, one = self._points(iq), real and not jnp.iscomplexobj(h)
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
        out = _subtract_program(self.mesh, self.places)(moments, d)
        safe_delete(d)
        self.seconds += time.monotonic() - started
        return out
