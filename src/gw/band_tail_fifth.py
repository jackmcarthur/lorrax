"""The fifth closure moment ``M_4 = <c|(H - eps)^2|c>``, ``c = [H, F] psi``, and its transpose.

:mod:`gw.band_tail_moments` and :mod:`gw.band_tail_fields` form ``M_0 .. M_3``, which give a lower
bound of what the omitted internal electrons contribute to a state.  With ``M_4`` there is an upper one
too (:func:`gw.band_tail_algebra.upper_moments`), and the mean of the two is a central estimate.

``(H - eps) c`` has the same orbital functions as the right side of ``M_3``: with the 14 independent
weights ``w_k`` of the second power (:data:`gw.band_tail_fields._INDEP_SECOND`) and the matching
combinations ``h_k`` of :data:`gw.band_tail_moments.ORBITAL_FUNCTIONS`

    M_4 = sum_kl int conj(w_k F_mu) Theta_kl(r) (w_l F_nu),   Theta_kl = (1/N_k) sum_ik f Re conj(h_k) h_l,

105 tables on the FFT grid, and one matrix per atom for the nonlocal potential,

    K_4 = sum_(m=1..4) D_m N_m,   N_m = H_0^m - h_0^m,

with the orbital weights ``D_m`` in a small basis of its own.  The tables are whole on every device
(``105 N_r`` numbers per orbital set); fields and orbitals are split as everywhere in the band tail.
No use of crystal symmetry in the sums over k.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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

from . import band_tail_fields as btf, band_tail_moments as btm, band_tail_orbitals as bto
from .wave_rows import (
    apply_face_to_wave_rows, compiled, from_real_rows, padded, real_rows, unpair_rows, wave_chunks)

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
_RANKS = P(("x", "y"))
N_FUNC = 14
_ROW, _COL = np.triu_indices(N_FUNC)
N_TABLE = len(_ROW)
#: Column of :data:`btm.ORBITAL_FUNCTIONS` behind each of the 14 weights; three of them take half of
#: the function that belongs to ``2 Q^2`` (the dependent weight).
_FUNC = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
_WITH_KINETIC = (8, 11, 13)
#: The constant field meets the weight 1.
_ONE = 4
#: Weights of the first power in terms of the 14: ``-1/4 (w_8 + w_11 + w_13), w_4, w_5, w_6, w_7``.
_FIRST_OF = (4, 5, 6, 7)


def second_functions(g):
    """The 14 functions ``h_k`` from the orbital functions ``(16, nb, ns, n_r)``."""
    rows = [g[i] - 0.5 * g[15] if k in _WITH_KINETIC else g[i] for k, i in enumerate(_FUNC)]
    return jnp.stack(rows)


# ---------------------------------------------------------------------------
# Tables of the orbitals
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _table_program(mesh, plan, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
                   proj_mode: str, a_chunk: int, pair_real: bool):
    from common.wfn_layout import band_sphere_spec

    def local(acc, psi, index, k_crys, eps, weight, ham_t):
        hoisted, psi_t, eps_t, w_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode,
            pair_real=pair_real, w_chunk=weight)

        def step(carry, args):
            c, e, w, k = args
            h = second_functions(bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted))
            wh = w[:, None, :, None, None] * h[None]                 # (set, 14, nb, ns, n_r)

            def one(_, pair):
                a, b = pair
                x, y = wh[:, a], h[b][None]
                z = (x.real * y.real + x.imag * y.imag) if jnp.iscomplexobj(x) else x * y
                return None, jnp.sum(z, axis=(1, 2))
            _, rows = lax.scan(one, None, (jnp.asarray(_ROW), jnp.asarray(_COL)))
            return carry + jnp.swapaxes(rows, 0, 1), None

        out, _ = lax.scan(step, acc[0], (psi_t, eps_t, w_t, k_of))
        return out[None]

    acc_spec = P(("x", "y"), None, None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(acc_spec, band_sphere_spec(), P(), P(), P(None, ("x", "y")), P(None, None, ("x", "y")),
                  bto._ham_specs_for_mode(proj_mode)),
        out_specs=acc_spec, check_vma=False), donate_argnums=(0,))


@lru_cache(maxsize=4)
def _sum_ranks_program(mesh):
    spec = P(("x", "y"), None, None, None)
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ("x", "y")), mesh=mesh, in_specs=spec,
                             out_specs=P(), check_vma=False))


def orbital_tables(blocks, sets, ham, *, n_k: int, k_chunk: int | None = None):
    """``Theta`` ``(set, 105, n_r)`` of orbital sets ``(set, n_k, n)``, whole on every device."""
    from common.collectives import device_put_process_local
    mesh, n_r = blocks.mesh, int(np.prod(blocks.grid))
    sets = np.asarray(sets, dtype=np.float64) / float(n_k)
    n_sets, nk_rows = int(sets.shape[0]), int(sets.shape[1])
    nb_pad, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx, k_crys, eps, cover = (
        blocks._prepare_scan_inputs(ham, blocks.n_bands))
    w = np.zeros((n_sets, nk_rows, nb_pad))
    w[:, :, : blocks.n_bands] = sets
    w = device_put_process_local(w, NamedSharding(mesh, P(None, None, ("x", "y"))))
    spec = NamedSharding(mesh, P(("x", "y"), None, None, None))
    acc = jax.jit(lambda: jnp.zeros((int(mesh.size), n_sets, N_TABLE, n_r)), out_shardings=spec)()
    program = None
    try:
        for k0, k1, psi in blocks.iter_psi_g_chunks(blocks.n_bands, k_chunk=k_chunk, keep_resident=False):
            if program is None:
                pair_real = blocks._can_pair_real_gamma(ham, psi_g_sample=psi if nk_rows == 1 else None)
                program = _table_program(mesh, blocks.plan, n_sets, n_bchunks, bw, nb_loc,
                                         proj_mode, a_chunk, pair_real)
            acc = program(acc, psi, idx[k0:k1], k_crys[k0:k1], eps[k0:k1], w[:, k0:k1], ham_t)
        return _sum_ranks_program(mesh)(acc)
    finally:
        safe_delete(eps, w, cover)


# ---------------------------------------------------------------------------
# The nonlocal potential
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _power_program(grid: tuple):
    """``h_0^m beta``, m = 0..3, on the sphere of one atom, and the couplings of ``N_1 .. N_4``."""
    full = SphereBoxPlan.full(grid)

    def run(z, cells, t, v_loc, index, count, e):
        def up(c):
            return full.compact_to_rbox(full.scatter_to_compact(c, cells, compact_index=True), norm="forward")

        def on_sphere(f):
            return jnp.where(jnp.arange(index.shape[0]) < count, f.reshape(f.shape[0], -1)[:, index], 0.0)

        def down(f):
            return full.gather_from_compact(full.rbox_to_compact(f, norm="forward"), cells, compact_index=True)
        t_sphere = full.gather_from_compact(t[None] + 0j, cells, compact_index=True).real
        rows, gram, c = [], [], z
        f = up(z)
        for m in range(4):
            rows.append(on_sphere(f))
            if m < 3:
                gram.append(jnp.conj(z) @ c.T)
                box = full.rbox_to_compact(f, norm="forward")
                f = full.compact_to_rbox(t * box, norm="forward") + v_loc * f
                c = down(f)
        del t_sphere
        nb, ns = int(z.shape[0]), int(e.shape[0])
        flat = jnp.transpose(e, (2, 0, 3, 1)).reshape(nb * ns, nb * ns)
        g = [jnp.einsum("ij,st->isjt", x, jnp.eye(ns, dtype=x.dtype)).reshape(nb * ns, nb * ns) for x in gram]
        t1 = flat @ g[0] @ flat
        t2 = flat @ g[1] @ flat + flat @ g[0] @ t1
        t3 = flat @ g[2] @ flat + flat @ g[1] @ t1 + flat @ g[0] @ t2
        word, zero = [flat, t1, t2, t3], jnp.zeros_like(flat)
        out = []
        for m in range(1, 5):
            block = [[word[m - 1 - i - j] if i + j <= m - 1 else zero for j in range(4)] for i in range(4)]
            out.append(jnp.block(block).reshape(4 * nb, ns, 4 * nb, ns))
        return (jnp.concatenate(rows).real, jnp.max(jnp.abs(jnp.concatenate(rows).imag)),
                jnp.transpose(jnp.stack(out), (0, 2, 4, 1, 3)))            # (m, s, t, x, y)
    return jax.jit(run)


def nonlocal_powers(z_batch, cells, couplings, v_loc, *, t, indices, counts):
    """``(b (n_own, 4 n_beta, n_s), C (n_own, 4, ns, ns, 4 n_beta, 4 n_beta))``: ``N_m = b^T C_m b``."""
    grid = tuple(int(n) for n in v_loc.shape)
    run = _power_program(grid)
    cells = jnp.asarray(cells, jnp.int32)
    b, c = [], []
    for a in range(int(z_batch.shape[0])):
        rows, _, coupling = run(z_batch[a], cells, t, v_loc, jnp.asarray(indices[a], jnp.int32),
                                jnp.int32(counts[a]), jnp.asarray(couplings[a], jnp.complex128))
        b.append(rows)
        c.append(coupling)
    return jnp.stack(b), jnp.stack(c)


def _pairs(s, power: int):
    """Orbital weights of ``N_1 ..`` in ``K_power``: rows ``(psi* psi, r* psi + psi* r, r* r)``.

    ``M_power = <c|(H - eps)^(power-2)|c>`` with ``c = (H - eps) F psi - F r``, ``s = e_ref - eps``."""
    zero = jnp.zeros_like(s)

    def term(p, m, sign):
        return sign * comb(p, m) * s ** (p - m) if 0 <= m <= p else zero
    return jnp.stack([jnp.stack([term(power, m, 1.0), term(power - 1, m, -1.0), term(power - 2, m, 1.0)])
                      for m in range(1, power + 1)])


@dataclass(frozen=True)
class AtomParts:
    """The nonlocal part of the fifth moment: atoms on every device, single states on their rank."""

    index: object                       # (n_at, n_s) into the grid
    basis: object                       # (n_at, n_s, r)
    kernel: object                      # (set, n_at, r, r)
    cover: object                       # (n_r, m), band_tail_moments.cover_table
    own: tuple                          # atom of each place of this rank, None behind the last
    g: object                           # (n_own, 2, i, spin, a): psi and r in the local functions
    fold: object                        # (n_own, a, x, r)
    coupling: object                    # (n_own, 4, spin, spin, x, y)
    shift: np.ndarray                   # (i,) e_ref - eps
    error: float


@lru_cache(maxsize=8)
def _kernel_program(n_local: int, rank: int, real_gamma: bool):
    """Basis and kernels of one atom: probes, one power step, Rayleigh-Ritz."""
    from distrib_la import eigh_local

    def run(u, position, k_crys, k_of, w_basis, orb_ids, b, c, w, shift, unit, inv_nr2, key):
        phi, g, left, env = btm._local_functions_batched_body(
            u[None], position[None], k_crys, k_of, w_basis, orb_ids, b[None], unit, key,
            n_local=n_local, real_gamma=real_gamma)
        phi, g = phi[0], g[0]                                        # (a, n_s), (2, i, spin, a)
        d = _pairs(shift, 4)
        g0, g1 = g[0], g[1]
        mixed = d[:, 0, :, None, None] * g0 + d[:, 1, :, None, None] * g1
        rest = d[:, 1, :, None, None] * g0 + d[:, 2, :, None, None] * g1
        density = (jnp.einsum("pi,isa,mitb->pmstab", w, jnp.conj(g0), mixed)
                   + jnp.einsum("pi,isa,mitb->pmstab", w, jnp.conj(g1), rest))
        n_sets, n_x, n_s = int(w.shape[0]), int(b.shape[0]), int(phi.shape[1])
        f = (phi[:, None, :] * btm._b_tilde(b[None], env)[0][None]).reshape(-1, n_s)

        def act(v):
            """``K_4 v`` of every set: ``(set, n_s, m)``."""
            cy = jnp.einsum("mstxy,byv->mstbxv", c, (f @ v).reshape(n_local, n_x, -1))
            z = jnp.einsum("pmstab,mstbxv->paxv", density, cy).real.reshape(n_sets, n_local * n_x, -1)
            return jnp.einsum("xs,pxv->psv", f, z)

        def columns(y):
            size = jnp.sqrt(jnp.sum(y * y, axis=(1, 2), keepdims=True))
            return jnp.moveaxis(y / jnp.where(size > 0, size, 1.0), 0, 1).reshape(n_s, -1)
        width = min(n_s, rank + 32)
        probes = jax.random.normal(jax.random.fold_in(key, 3), (n_s, -(-width // n_sets)), jnp.float64)
        long = btm.long_waves(position[None], b[None])[0]
        q, _ = jnp.linalg.qr(columns(act(probes)))
        q, _ = jnp.linalg.qr(jnp.concatenate([long, columns(act(q))], axis=1))
        small = jnp.einsum("sr,psq->prq", q, act(q))
        small = 0.5 * (small + jnp.swapaxes(small, 1, 2))
        size = jnp.sqrt(jnp.sum(small**2, axis=(1, 2), keepdims=True))
        norm = small / jnp.where(size > 0, size, 1.0)
        _, v = eigh_local(btm.kept_first(jnp.sum(norm @ norm, axis=0), q.T @ long, 2.0 * n_sets))
        keep = v[:, ::-1][:, : min(rank, int(v.shape[1]))]
        basis = q @ keep
        kernel = jnp.einsum("ra,prq,qb->pab", keep, small, keep)
        test = jax.random.normal(jax.random.fold_in(key, 4), (n_s, 8), jnp.float64)
        ref = act(test)
        got = jnp.einsum("sr,prv->psv", basis, jnp.einsum("prq,qv->prv", kernel, basis.T @ test))
        error = jnp.sqrt(jnp.max(jnp.sum((ref - got) ** 2, axis=(1, 2))
                                 / jnp.maximum(jnp.sum(ref**2, axis=(1, 2)), 1.0e-300)))
        fold = (f @ basis).reshape(n_local, n_x, -1)
        return basis, kernel * inv_nr2, g, fold, left[0], error
    return jax.jit(run)


def atom_parts(orbitals, own, b, c, *, weights, e_ref: float, unit: float, n_r: int, share,
               index_host, counts, mesh, n_local: int = 160, rank: int = 512) -> AtomParts:
    """``K_4`` of every atom for the sets ``weights`` ``(set, i)``; ``orbitals`` as for ``sphere_kernels``."""
    from common.collectives import device_put_process_local, gather_indexed_blocks
    k_crys, k_of, eps, u = orbitals
    shift = float(e_ref) - np.asarray(eps, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    size = np.maximum(np.sum(np.abs(weights), axis=1, keepdims=True), 1.0e-300)
    w_basis = np.max(np.abs(weights) / size, axis=0)
    key, inv = jax.random.key(11), 1.0 / float(n_r) ** 2
    real_gamma = bool((not jnp.iscomplexobj(u[0])) and float(np.max(np.abs(np.asarray(k_crys)))) == 0.0)
    n_s = int(own.index.shape[1])
    rank = min(rank, n_s)
    run = _kernel_program(n_local, rank, real_gamma)
    out = []
    for a in range(len(own.numbers)):
        u_a = jnp.asarray(u[a])
        if int(u_a.shape[-1]) < n_s:
            u_a = jnp.pad(u_a, ((0, 0), (0, 0), (0, 0), (0, n_s - int(u_a.shape[-1]))))
        out.append(run(u_a, jnp.asarray(own.position[a]), jnp.asarray(k_crys, jnp.float64),
                       jnp.asarray(k_of, jnp.int32), jnp.asarray(w_basis), jnp.arange(len(shift), dtype=jnp.int32),
                       b[a], c[a], jnp.asarray(weights), jnp.asarray(shift), float(unit), inv, key))
    basis, kernel, g, fold, left, error = zip(*out)
    rows = np.asarray(share.places)
    where = np.where(rows < share.n_atoms, rows, -1)
    rep = NamedSharding(mesh, P())

    def everywhere(parts):
        return device_put_process_local(np.asarray(gather_indexed_blocks(
            np.stack([np.asarray(x) for x in parts]), where, share.n_atoms)), rep)
    basis_all = everywhere(basis)
    kernel_all = jnp.swapaxes(everywhere(kernel), 0, 1)
    index = np.asarray(index_host, dtype=np.int32)[: share.n_atoms]
    cover = btm.cover_table(index, np.asarray(counts)[: share.n_atoms], n_r)
    live = [x for x, a in zip(error, own.numbers) if a is not None]
    return AtomParts(
        index=device_put_process_local(index, rep), basis=basis_all, kernel=kernel_all,
        cover=device_put_process_local(cover, rep), own=tuple(own.numbers), g=jnp.stack(g),
        fold=jnp.stack(fold), coupling=c, shift=shift, error=max([float(x) for x in live], default=0.0))


# ---------------------------------------------------------------------------
# A constant potential does nothing
# ---------------------------------------------------------------------------

def _box_weights(grid, g_cart):
    """The 14 weights at q = 0 on the whole box: ``(14, *grid)``."""
    q2, m = jnp.sum(g_cart * g_cart, axis=0) + 0j, -1j * g_cart
    rows = [q2 * q2, *(4.0 * q2 * m[a] for a in range(3)), jnp.ones_like(q2), *(2.0 * m[a] for a in range(3)),
            *(4.0 * m[a] * m[b] * (1.0 if a == b else 2.0) for a, b in btf._PAIRS)]
    return jnp.stack(rows).reshape(N_FUNC, *grid)


_PLACE = np.zeros((N_FUNC, N_FUNC), dtype=np.int64)
_PLACE[_ROW, _COL] = np.arange(N_TABLE)
_PLACE[_COL, _ROW] = np.arange(N_TABLE)


@lru_cache(maxsize=4)
def _constant_program(grid: tuple, has_atoms: bool):
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def run(theta, atoms, g_cart, long_waves):
        w, taper = _box_weights(grid, g_cart), btf._low_pass_weights(grid, g_cart, long_waves)
        rows = theta[:, jnp.asarray(_PLACE[:, _ONE])]                    # (set, 14, n_r)
        if has_atoms:
            index, basis, kernel, cover = atoms
            on = jnp.einsum("asr,parq,aq->pas", basis, kernel, jnp.sum(basis, axis=1))
            rows = rows.at[:, _ONE].add(n_r * btm.spread(on, cover))
        g = full.rbox_to_compact(rows.reshape(-1, *grid) + 0j, norm="forward").reshape(-1, N_FUNC, *grid)
        c = taper * jnp.sum(jnp.conj(w)[None] * g, axis=1)
        return jnp.real(full.compact_to_rbox(c, norm="forward")).reshape(-1, n_r)
    return jax.jit(run)


def constant_rows(theta, atoms: AtomParts | None, g_cart, *, grid, long_waves: float):
    """What the tables give for ``F = 1`` in its long waves, ``(set, n_r)``: taken out of ``M_4``."""
    parts = None if atoms is None else (atoms.index, atoms.basis, atoms.kernel, atoms.cover)
    return _constant_program(tuple(int(n) for n in grid), atoms is not None)(
        theta, parts, g_cart, np.float64(long_waves))


# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------

def _apply_tables(theta, e):
    """``y_k = sum_l Theta_kl e_l``: ``theta (105, n_r)``, ``e (b, 14, n_r)``."""
    return jnp.stack([sum(theta[int(_PLACE[k, l])][None] * e[:, l] for l in range(N_FUNC))
                      for k in range(N_FUNC)], axis=1)


def _fourteen(plan, waves):
    """``x (b, n_G) -> (b, 14, n_r)``: the field times each weight on the grid."""
    sec, n_r = btf._scatter_second_14(waves, plan), int(np.prod(plan.fft_grid))

    def up(x):
        box = plan.scatter_to_compact(x, waves.index, compact_index=True)
        return plan.compact_to_rbox(box[:, None] * sec[None], norm="forward").reshape(int(x.shape[0]), N_FUNC, n_r)
    return up


def _on_spheres(f, waves, index, basis):
    """``basis^T F`` atom by atom, real and imaginary parts as rows: ``(n_at, 2 b, r)``."""
    s = jnp.take(f, index, axis=1)                                       # (b, n_at, n_s)
    if waves.phase is not None:
        s = s * waves.phase[None]
    return jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag]), basis)


@lru_cache(maxsize=8)
def _moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool, r_super_cap: int):
    import runtime.tiles as _tiles
    p, n_r = int(mesh.shape["x"]), int(np.prod(plan.fft_grid))
    many, elem = (2 if paired else 1), (8.0 if paired else 16.0)
    r_cap = btf._r_super_cap_bytes(r_super_cap)
    hoist = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))

    def local(field, waves, theta, constant, atoms):
        f = field[0]
        n_g = int(f.shape[1])
        up = _fourteen(plan, waves)
        w = jnp.conj(waves.second[btf._INDEP_SECOND])

        def right(v, width):
            e = up(v)
            on = None
            if with_atoms:
                index, basis, kernel, cover = atoms
                kc = jnp.einsum("parq,abq->pabr", kernel, _on_spheres(e[:, _ONE], waves, index, basis))
                re, im = jnp.split(jnp.einsum("pabr,asr->bpas", kc, basis), 2, axis=0)
                s = lax.complex(re, im)
                if waves.phase is not None:
                    s = s * jnp.conj(waves.phase)[None, None]
                on = n_r * btm.spread(s, cover)                         # (b, set, n_r)
            out = []
            for i in range(n_sets):
                y = _apply_tables(theta[i], e)
                extra = -constant[i][None] * e[:, _ONE]
                y = y.at[:, _ONE].add(extra if on is None else extra + on[:, i])
                out.append(jnp.sum(w[None] * btf._to_waves(y, waves, plan), axis=1))
            r = jnp.stack(out)
            r = unpair_rows(r, waves.partner) if paired else jnp.conj(r)
            return jnp.moveaxis(padded(r, width), 1, 0)

        def make(x_s, _bpt, _rows, r_tile, width, _pad, _dtype):
            return lax.map(lambda v: right(v, width), x_s).reshape(r_tile, n_sets, -1)
        del n_g
        return btf._moment_super_loop(f, waves, p, block, many, n_sets, elem, r_cap, hoist, paired, make)

    rep = P()
    return compiled(mesh, local, (_BY_ROW, rep, rep, rep, rep), _FACE)


@lru_cache(maxsize=8)
def _pull_program(mesh, plan, block: int, paired: bool, with_atoms: bool):
    """``acc += `` the tables of ``Tr[S_4 M_4]`` of one q; every rank its own rows."""
    p, n_r = int(mesh.shape["x"]), int(np.prod(plan.fft_grid))
    many = 2 if paired else 1

    def local(acc, acc_atoms, field, s, waves, atoms):
        f = field[0]
        n, n_g = f.shape
        up = _fourteen(plan, waves)
        width, starts = wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 2)
        f_eff = real_rows(f) if (paired and jnp.iscomplexobj(f)) else f
        s_eff = jnp.real(s[0]) if paired else jnp.conj(s[0])
        y = apply_face_to_wave_rows(s_eff, padded(f_eff, width), starts, width, p)[:, :n_g]
        rows = many * block
        n_blk = -(-n // rows)

        def cut(a):
            return jnp.pad(a, ((0, n_blk * rows - n), (0, 0))).reshape(n_blk, rows, n_g)

        def step(carry, args):
            tab, at = carry
            x_b, y_b = args
            if paired:
                x_b, y_b = (a[0::2] + 1j * a[1::2] for a in
                            (from_real_rows(x_b, waves.partner), from_real_rows(y_b, waves.partner)))
            e, t = up(x_b), up(y_b)

            def one(_, pair):
                k, l = pair
                a = jnp.sum(e[:, k].real * t[:, l].real + e[:, k].imag * t[:, l].imag, axis=0)
                b = jnp.sum(e[:, l].real * t[:, k].real + e[:, l].imag * t[:, k].imag, axis=0)
                return None, jnp.where(k == l, a, a + b)
            _, add = lax.scan(one, None, (jnp.asarray(_ROW), jnp.asarray(_COL)))
            if with_atoms:
                index, basis = atoms
                at = at + jnp.einsum("abr,abq->arq", _on_spheres(e[:, _ONE], waves, index, basis),
                                     _on_spheres(t[:, _ONE], waves, index, basis))
            return (tab + add, at), None
        (tab, at), _ = lax.scan(step, (acc[0], acc_atoms[0]), (cut(f_eff), cut(y)))
        return tab[None], at[None]

    rep = P()
    acc_spec, at_spec = P(("x", "y"), None, None), P(("x", "y"), None, None, None)
    return compiled(mesh, local, (acc_spec, at_spec, _BY_ROW, _FACE, rep, rep), (acc_spec, at_spec))


# ---------------------------------------------------------------------------
# Single states
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _finish_program(mesh, grid: tuple, with_atoms: bool):
    """Tables of the value and of the slope, and the matrices of the atoms."""
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def local(acc, acc_atoms, g_cart, long_waves, atoms):
        t = ordered_psum(acc[0], ("x", "y")) / n_r
        w, taper = _box_weights(grid, g_cart), btf._low_pass_weights(grid, g_cart, long_waves)
        c_g = -taper * full.rbox_to_compact(t[int(_PLACE[_ONE, _ONE])].reshape(grid) + 0j, norm="forward")
        fold = jnp.real(full.compact_to_rbox(w * c_g[None], norm="forward")).reshape(N_FUNC, n_r)
        value = t.at[jnp.asarray(_PLACE[:, _ONE])].add(fold)

        def half(k, l):
            return t[int(_PLACE[k, l])] * (1.0 if k == l else 0.5)
        # d/dX of M_4 is 4 M_3: weights of the first power on the left.
        slope = jnp.stack([jnp.stack([-0.25 * sum(half(m, l) for m in _WITH_KINETIC) for l in range(N_FUNC)]),
                           *(jnp.stack([half(k, l) for l in range(N_FUNC)]) for k in _FIRST_OF)])
        q2 = jnp.sum(g_cart * g_cart, axis=0) + 0j
        first = jnp.stack([q2, jnp.ones_like(q2), *(-2j * g_cart[a] for a in range(3))]).reshape(5, *grid)
        fold1 = jnp.real(full.compact_to_rbox(first * c_g[None], norm="forward")).reshape(5, n_r)
        slope = 4.0 * slope.at[:, _ONE].add(fold1)
        if not with_atoms:
            return value, slope, None
        index, basis = atoms
        at = ordered_psum(acc_atoms[0], ("x", "y"))
        c_r = jnp.real(full.compact_to_rbox(c_g, norm="forward")).reshape(n_r)
        a_own = n_r * jnp.einsum("asr,as->ar", basis, c_r[index])
        one = jnp.einsum("ar,aq->arq", a_own, jnp.sum(basis, axis=1))
        at = at + one
        return value, slope, 0.5 * (at + jnp.swapaxes(at, 1, 2))

    rep = P()
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(("x", "y"), None, None), P(("x", "y"), None, None, None),
                                                         rep, rep, rep), out_specs=rep, check_vma=False))


@lru_cache(maxsize=8)
def _values_program(mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_req: int, proj_mode: str,
                    a_chunk: int, pair_real: bool):
    from common.wfn_layout import band_sphere_spec

    def local(value, slope, psi, index, k_crys, eps, ham_t):
        hoisted, psi_t, eps_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode, pair_real=pair_real)

        def inner(a, b, table):
            z = (a.real * b.real + a.imag * b.imag) if jnp.iscomplexobj(a) else a * b
            return jnp.sum(z * table[None, None], axis=(1, 2))

        def step(_, args):
            c, e, k = args
            g = bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted)
            h = second_functions(g)

            def pair(total, x):
                i, a, b = x
                return total + inner(h[a], h[b], value[i]), None

            def first(total, x):
                a, b = x
                return total + inner(g[a], h[b], slope[a, b]), None
            zero = jnp.zeros(int(h.shape[1]))
            v0, _ = lax.scan(pair, zero, (jnp.arange(N_TABLE), jnp.asarray(_ROW), jnp.asarray(_COL)))
            ia, ib = np.divmod(np.arange(5 * N_FUNC), N_FUNC)
            v1, _ = lax.scan(first, zero, (jnp.asarray(ia), jnp.asarray(ib)))
            return None, jnp.stack([v0, v1])
        _, out = lax.scan(step, None, (psi_t, eps_t, k_of))
        return bto._gather_band_values(out, int(psi.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(), P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")),
                                    bto._ham_specs_for_mode(proj_mode)), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _atom_values_program():
    """``(2, i)`` of one atom: value of ``Tr[P K_4]`` and ``4 Tr[P K_3]``."""
    def run(pull, fold, c, g, shift, inv_nr2):
        half = jnp.einsum("axr,rq->axq", fold, pull)
        cf = jnp.einsum("mstxy,byq->mstbxq", c, fold)
        core = jnp.einsum("axq,mstbxq->mstab", half, cf)                 # (4, s, t, a, b)
        g0, g1 = g[0], g[1]

        def quad(x, m, y):
            return jnp.einsum("isa,stab,itb->i", jnp.conj(x), core[m], y).real

        def power(p):
            d, total = _pairs(shift, p), 0.0
            for m in range(p):
                total = (total + d[m, 0] * quad(g0, m, g0) + d[m, 2] * quad(g1, m, g1)
                         + d[m, 1] * (quad(g0, m, g1) + quad(g1, m, g0)))
            return total
        return inv_nr2 * jnp.stack([power(4), 4.0 * power(3)])
    return jax.jit(run)


# ---------------------------------------------------------------------------
# The object the band tail keeps
# ---------------------------------------------------------------------------

#: The large arrays of :class:`AtomParts` that wait in host memory between the stages.
_BASES = ("index", "basis", "g", "fold", "coupling")


class FifthMoment:
    """Tables and atoms of the fifth moment, from the orbital sweep to the values of single states."""

    def __init__(self, theta, atoms: AtomParts | None, crystal, mesh):
        self.crystal, self.mesh, self.atoms = crystal, mesh, atoms
        self.grid = tuple(int(n) for n in crystal.grid)
        self.long_waves, self.n_sets = float(crystal.long_waves), int(theta.shape[0])
        self.theta = theta
        self.constant = constant_rows(theta, atoms, self._waves_of_box(), grid=self.grid, long_waves=self.long_waves)
        self.acc = None

    def _waves_of_box(self):
        from common.collectives import device_put_process_local
        return device_put_process_local(np.asarray(self.crystal.hamiltonian.g_cart), NamedSharding(self.mesh, P()))

    def moment(self, fields, f, waves, paired: bool):
        """``M_4^dagger`` of every set as faces ``(set, nu, mu)``."""
        block = fields._block_units(paired, 14.0 + 16.0 * self.n_sets)
        a = self.atoms
        return _moment_program(self.mesh, fields.plan, block, bool(paired), self.n_sets, a is not None,
                               int(btf._R_SUPER_TILE_BYTES))(
            f, waves, self.theta, self.constant,
            None if a is None else (a.index, a.basis, a.kernel, a.cover))

    def drop_tables(self) -> None:
        """After the first stage only the bases of the atoms are needed, and those not before W is done."""
        safe_delete(self.theta, self.constant)
        self.theta = self.constant = None
        if self.atoms is not None:
            safe_delete(self.atoms.kernel, self.atoms.cover)
            self.atoms = replace(self.atoms, kernel=None, cover=None)
        self.rest()

    def rest(self) -> None:
        """The bases of the atoms to host memory, until :meth:`pull` or :meth:`states` needs them."""
        from common.collectives import is_host_spill
        if self.atoms is not None and not is_host_spill(self.atoms.basis):
            from common.host_spill import spill_tree_to_host
            self.atoms = replace(self.atoms, **spill_tree_to_host({k: getattr(self.atoms, k) for k in _BASES}))

    def _atoms_back(self) -> None:
        from common.collectives import is_host_spill
        if self.atoms is not None and is_host_spill(self.atoms.basis):
            from common.host_spill import restore_tree_from_host
            self.atoms = replace(self.atoms, **restore_tree_from_host(
                {k: getattr(self.atoms, k) for k in _BASES}, consume=True))

    def pull(self, fields, f, s, waves, paired: bool) -> None:
        """Add ``Tr[S_4 M_4]`` of one q; ``s`` ``(1, nu, mu)``."""
        self._atoms_back()
        mesh, n_r, a = self.mesh, int(np.prod(self.grid)), self.atoms
        if self.acc is None:
            n_at, r = (1, 1) if a is None else (int(a.basis.shape[0]), int(a.basis.shape[2]))
            spec = (NamedSharding(mesh, P(("x", "y"), None, None)),
                    NamedSharding(mesh, P(("x", "y"), None, None, None)))
            self.acc = jax.jit(lambda: (jnp.zeros((int(mesh.size), N_TABLE, n_r)),
                                        jnp.zeros((int(mesh.size), n_at, r, r))), out_shardings=spec)()
        block = fields._block_units(paired, 34.0)
        self.acc = _pull_program(mesh, fields.plan, block, bool(paired), a is not None)(
            *self.acc, f, s, waves, None if a is None else (a.index, a.basis))

    def states(self, n_external: int) -> np.ndarray:
        """``(value, slope in X)`` of ``sum_q Tr[S_4 M_4^n]`` for the lowest bands: ``(2, n_k, n)``.

        The last use of this object."""
        self._atoms_back()
        crystal, a = self.crystal, self.atoms
        blocks, ham = crystal.blocks, crystal.hamiltonian
        value, slope, at = _finish_program(self.mesh, self.grid, a is not None)(
            *self.acc, self._waves_of_box(), np.float64(self.long_waves),
            None if a is None else (a.index, a.basis))
        safe_delete(*self.acc, *(() if a is None else (a.index, a.basis)))
        self.acc = self.atoms = None
        n_req = min(int(n_external), blocks.n_bands)
        x = blocks._run_values_scan(
            n_req, ham, None,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_program(
                self.mesh, blocks.plan, n_bc, bw, nb_l, n_req, pm, ac, pr), (value, slope))
        safe_delete(value, slope)
        if a is not None:
            from common.collectives import psum_replicate
            run, inv = _atom_values_program(), 1.0 / float(np.prod(self.grid)) ** 2
            at = np.asarray(at)
            total = np.zeros((2, len(a.shift)))
            for i, number in enumerate(a.own):               # every rank runs all its places
                part = np.asarray(run(jnp.asarray(at[int(number or 0)]), a.fold[i], a.coupling[i], a.g[i],
                                      jnp.asarray(a.shift), inv))
                total += part if number is not None else 0.0
            if int(jax.process_count()) > 1:
                total = np.asarray(psum_replicate(np.ascontiguousarray(total), self.mesh))
            x = x + blocks.from_slots(total)[..., :n_req]
        return x


def stored_moment(wfns, meta, config, levels, qids, mesh, *, store) -> object:
    """``(1/N_k) sum_i f_i (E_a - E_i)^4`` over the stored bands, row ``set n_q + iq``: occupied states, average state."""
    from ._bank_moments import stored_band_products
    from ._bank_quadrature import response_weights
    from .response_bank import _bank_execution
    receipt = dict(seconds={}, memory=[], compiled=[])
    energy, f, u, reference, _ = response_weights(wfns, meta)
    dft = levels.band_energy
    e = np.concatenate([dft, energy[:, dft.shape[1]:]], axis=1) - reference
    window = np.zeros_like(f)
    window[:, : levels.window.shape[1]] = levels.window
    sets = ((f, np.where(f + u > 0.0, 1.0, 0.0)),
            (window, np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)))
    execute, n_q = _bank_execution(meta, mesh, receipt, config), len(qids)
    for i, (first, final) in enumerate(sets):
        for iq in range(n_q):
            total = None
            for terms in ((0, 1, 2, 3), (4,)):
                left, right = np.zeros((4, *e.shape)), np.zeros((4, *e.shape))
                for j, m in enumerate(terms):
                    left[j], right[j] = comb(4, m) * (-e) ** (4 - m) * first, final * e**m
                x = stored_band_products(wfns, meta, left, right, waves=False, mesh_xy=mesh,
                                         q_ids=(int(qids[iq]),), execute=execute)
                part = jnp.sum(x, axis=0)
                safe_delete(x)
                total = part if total is None else total + part
            store.put_device(i * n_q + iq, total, delete=True)
    if not store.is_resident:
        store.flush(agree=True)
    return store
