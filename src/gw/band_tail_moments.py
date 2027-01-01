"""Closure moments of the density response from the occupied orbitals alone.

For fields ``F_nu`` (functions on the FFT grid with crystal momentum q) the band tail needs,
for kappa = 0..3 and WITHOUT empty states,

    M_kappa[mu, nu] = (1/N_k) sum_{ik} f_ik <F_mu psi_ik| (H - eps_ik)^kappa |F_nu psi_ik>.

The sum over final states is complete, so subtracting the stored bands
(:mod:`gw.band_tail`) leaves the bands that are not stored.  Energies in Ry,
``H = p^2 + V(r) + V_NL``, ``p = -i grad``.  This module holds what does not depend on q: the
orbital tables and the atomic matrices.  :mod:`gw.band_tail_fields` contracts them with the
fields; :mod:`gw.band_tail_orbitals` splits the orbitals over the ranks.

Local part.  Write ``h = p^2 + V - eps``.  A plane wave only shifts the momentum,

    (h) e^{iQr} psi = e^{iQr} (h + 2 Q.p + Q^2) psi,

so powers are polynomials in Q times derivatives of the orbital.  With the orbital
functions ``g_I`` of :data:`ORBITAL_FUNCTIONS` and the filtered fields ``w_J F``

    M_kappa = sum_{IJ} int conj(w_I F_mu) Theta_IJ(r) (w_J F_nu),
    Theta_IJ(r) = (1/N_k) sum_ik f_ik Re conj(g_I) g_J .

The orbitals count as eigenstates.  In a finite plane-wave sphere they leave
``r = (H - eps) psi`` beyond it, which is no transition.  ``(H - eps) F psi`` is
therefore replaced by ``c = [H, F] psi = (H - eps) F psi - F r``:

    M_1 = <F psi|c>,   M_2 = <c|c>,   M_3 = <c|H - eps|c> .

Nonlocal part.  ``V_NL`` acts inside spheres around the atoms.  There

    (H - eps)^kappa - (h)^kappa = sum_m binom(kappa, m) (-eps)^(kappa-m) N_m,
    N_m = H_0^m - h_0^m   (eps = 0),

and the orbital sum collapses into one matrix per atom on the grid points ``s`` of the
sphere, again independent of q and of low rank:

    K_kappa(s, s') = sum_m binom(kappa, m) [sum_ik f (-eps)^(kappa-m) conj(psi(s)) psi(s')] N_m(s, s').

Time-reversal symmetry is assumed (the tables and kernels are real); the caller refuses
magnetic runs.  Spinor orbitals and spin-orbit projectors are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.gvec_fft_box import negate_box_cells

from .wave_rows import pack_real_pairs as _pack_real_pairs, unpack_real_pairs as _unpack_real_pairs

#: The orbital functions, in table order.  ``d`` is the Cartesian gradient, ``h`` the local
#: part of ``H - eps`` and ``p = -V_nl psi`` what ``h psi`` is for an eigenstate.
ORBITAL_FUNCTIONS = (
    "psi", "p", "d_x psi", "d_y psi", "d_z psi", "h p",
    "h d_x psi + d_x p", "h d_y psi + d_y p", "h d_z psi + d_z p",
    "d_x d_x psi", "d_x d_y psi", "d_x d_z psi",
    "d_y d_y psi", "d_y d_z psi", "d_z d_z psi", "(h psi + p) / 2")
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
N_LEFT = 5
N_ORB = len(ORBITAL_FUNCTIONS)
#: Columns behind the 15 weights of the second power; the first power uses 0 .. 4.
SECOND_POWER = np.array([0, 15, *range(2, 15)])
N_MOMENTS = 4


# ---------------------------------------------------------------------------
# Tables of the occupied orbitals
# ---------------------------------------------------------------------------

def cover_table(index, counts, n_r: int) -> np.ndarray:
    """Which sphere slots ``atom * n_s + s`` lie on each grid point: ``(n_r, m)``.

    ``index`` ``(n_at, n_s)`` are the spheres' grid points, the first ``counts[a]`` of them
    real.  Free places hold ``n_at * n_s``.  :func:`spread` sums over them by gathers.
    """
    index = np.asarray(index)
    n_at, n_s = index.shape
    live = np.arange(n_s)[None] < np.asarray(counts)[:, None]
    slot = np.flatnonzero(live.ravel())
    point = index.ravel()[slot]
    order = np.argsort(point, kind="stable")
    slot, point = slot[order], point[order]
    place = np.arange(len(point)) - np.searchsorted(point, point, side="left")
    out = np.full((int(n_r), int(place.max(initial=0)) + 1), n_at * n_s, np.int32)
    out[point, place] = slot
    return out


def spread(values, cover):
    """Sphere values ``(..., n_at, n_s)`` summed onto the grid, ``(..., n_r)``."""
    flat = values.reshape(*values.shape[:-2], -1)
    return sum(jnp.take(flat, cover[:, j], axis=-1, mode="fill", fill_value=0)
               for j in range(cover.shape[1]))


@lru_cache(maxsize=16)
def _overlap_block_gemm_program():
    """Batched gather + GEMM of inter-atomic normalized projector overlaps (zero scatter/scan)."""
    def _run(beta, slot_a, slot_b):
        norms = jnp.linalg.norm(beta, axis=2, keepdims=True)
        unit = jnp.where(norms > 1.0e-14, beta / jnp.where(norms > 1.0e-14, norms, 1.0), 0.0)
        flat = jnp.swapaxes(unit, 1, 2).reshape(-1, beta.shape[1])
        ua = jnp.take(flat, slot_a, axis=0, mode="fill", fill_value=0.0)
        ub = jnp.take(flat, slot_b, axis=0, mode="fill", fill_value=0.0)
        return jax.lax.dot_general(ua, ub, (((1,), (1,)), ((0,), (0,))))

    return jax.jit(_run)


def _max_atom_projector_overlap_device(
    beta, lo_s: np.ndarray, hi_s: np.ndarray, starts: np.ndarray, ends: np.ndarray, sentinel: int,
) -> float:
    """Compute ``max_{a < b} ||<beta_a|beta_b>||_2`` on device via batched block-GEMM."""
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES

    lens = ends - starts
    n_pairs, n_beta = int(starts.size), int(beta.shape[1])
    blk = 1 << max(4, min(9, int(int(lens.max()) - 1).bit_length()))
    n_blks = (lens + blk - 1) // blk
    pair_blk_starts = (np.cumsum(n_blks) - n_blks).astype(np.int32)
    n_blocks = int(pair_blk_starts[-1] + n_blks[-1])

    bytes_per_block = max(8 * blk, 16 * blk * max(1, n_beta) + 8 * n_beta * n_beta)
    max_blk = max(16, int(PJRT_DOUBLE_BUF_BYTES // bytes_per_block))
    max_blk = 1 << max(4, max_blk.bit_length() - 1)

    sa_all = np.full((n_blocks, blk), sentinel, dtype=np.int32)
    sb_all = np.full((n_blocks, blk), sentinel, dtype=np.int32)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), lens)
    within = np.arange(lo_s.size, dtype=np.int32) - np.repeat(starts.astype(np.int32), lens)
    dest_blk, dest_col = pair_blk_starts[pair_id] + (within // blk), within % blk
    sa_all[dest_blk, dest_col], sb_all[dest_blk, dest_col] = lo_s, hi_s

    prog = _overlap_block_gemm_program()
    bm_total = np.empty((n_blocks, n_beta, n_beta), dtype=np.float64)
    for b0 in range(0, n_blocks, max_blk):
        b1 = min(b0 + max_blk, n_blocks)
        m = b1 - b0
        m_pad = 1 << max(4, int(m - 1).bit_length())
        sa_c = np.full((m_pad, blk), sentinel, dtype=np.int32)
        sb_c = np.full((m_pad, blk), sentinel, dtype=np.int32)
        sa_c[:m], sb_c[:m] = sa_all[b0:b1], sb_all[b0:b1]
        bm_total[b0:b1] = np.asarray(prog(beta, jnp.asarray(sa_c), jnp.asarray(sb_c)))[:m]
    return float(np.linalg.svd(np.add.reduceat(bm_total, pair_blk_starts, axis=0), compute_uv=False).max())


def _pairs_from_slot_rows(rows: np.ndarray, n_at: int, n_s: int, sentinel: int):
    """Extract sorted inter-atomic ``(pair_a, pair_b, lo_s, hi_s, starts, ends)`` from ``(m, ncols)`` slot rows."""
    empty = (np.empty(0, dtype=np.int32),) * 6
    if rows.size == 0 or rows.shape[1] < 2:
        return empty
    ncols = int(rows.shape[1])
    key_dtype = np.int32 if n_at * n_at < (1 << 31) else np.int64
    valid_cols = [rows[:, c] < sentinel for c in range(ncols)]
    lo_ss, hi_ss, keys_list = [], [], []
    for i in range(ncols - 1):
        for j in range(i + 1, ncols):
            valid = valid_cols[j] if i == 0 else (valid_cols[i] & valid_cols[j])
            if not bool(valid.any()):
                continue
            s1, s2 = rows[valid, i], rows[valid, j]
            a1, a2 = s1 // n_s, s2 // n_s
            diff = a1 != a2
            if not bool(diff.any()):
                continue
            s1, s2, a1, a2 = s1[diff], s2[diff], a1[diff], a2[diff]
            swap = a1 > a2
            lo_ss.append(np.where(swap, s2, s1).astype(np.int32))
            hi_ss.append(np.where(swap, s1, s2).astype(np.int32))
            keys_list.append(
                np.minimum(a1, a2).astype(key_dtype) * n_at + np.maximum(a1, a2).astype(key_dtype))
    if not lo_ss:
        return empty
    pair_keys = np.concatenate(keys_list)
    order = np.argsort(pair_keys, kind="quicksort")
    keys_s, lo_s_s, hi_s_s = pair_keys[order], np.concatenate(lo_ss)[order], np.concatenate(hi_ss)[order]
    breaks = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], breaks)).astype(np.int32)
    ends = np.concatenate((breaks, [keys_s.size])).astype(np.int32)
    uniq_keys = keys_s[starts]
    return (uniq_keys // n_at).astype(np.int32), (uniq_keys % n_at).astype(np.int32), lo_s_s, hi_s_s, starts, ends


def overlapping_atom_pairs(index_host, counts_all):
    """Vectorized overlapping atom-sphere pairs ``(pair_a, pair_b, lo_s, hi_s, starts, ends)`` (no ``O(N_r)`` cover).

    Returns sorted unique atom pairs ``a < b`` and grouped flat ``atom * n_s + s`` slot lists sliced by
    ``[starts[p]:ends[p]]`` for each pair ``p`` (empty int32 arrays when all spheres are disjoint).
    """
    empty = (np.empty(0, dtype=np.int32),) * 6
    idx = np.asarray(index_host, dtype=np.int32)
    cnt = np.asarray(counts_all, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] < 2 or idx.shape[1] == 0:
        return empty
    n_at, n_s = int(idx.shape[0]), int(idx.shape[1])
    sentinel = n_at * n_s
    live = np.arange(n_s, dtype=np.int32)[None, :] < cnt[:n_at, None]
    slot = np.flatnonzero(live.ravel()).astype(np.int32)
    if slot.size < 2:
        return empty
    pts = idx[:n_at].ravel()[slot]
    order = np.argsort(pts, kind="stable")
    pts_s, slot_s = pts[order], slot[order]
    run_breaks = np.flatnonzero(pts_s[1:] != pts_s[:-1]) + 1
    run_starts = np.concatenate(([0], run_breaks))
    run_ends = np.concatenate((run_breaks, [pts_s.size]))
    run_lens = run_ends - run_starts
    multi = run_lens >= 2
    if not bool(multi.any()):
        return empty
    m_starts, m_lens = run_starts[multi], run_lens[multi]
    n_multi, max_k = int(m_starts.size), int(m_lens.max())
    row_id = np.repeat(np.arange(n_multi, dtype=np.int32), m_lens)
    col_id = np.arange(int(m_lens.sum()), dtype=np.int32) - np.repeat(np.cumsum(m_lens) - m_lens, m_lens)
    rows = np.full((n_multi, max_k), sentinel, dtype=np.int32)
    rows[row_id, col_id] = slot_s[np.repeat(m_starts, m_lens) + col_id]
    return _pairs_from_slot_rows(rows, n_at, n_s, sentinel)


def max_atom_projector_overlap(projectors: Projectors, *, beta_host=None, cover_host=None) -> float:
    """Max normalized inter-atomic projector overlap ``max_{a != b} ||<beta_a|beta_b>||_2``."""
    cover = np.asarray(projectors.cover if cover_host is None else cover_host)
    n_at, n_beta, n_s = (int(d) for d in projectors.beta.shape[:3])
    if n_at < 2 or n_beta == 0 or cover.ndim != 2 or cover.shape[1] < 2:
        return 0.0
    sentinel = n_at * n_s
    rows = cover[cover[:, 1] < sentinel]
    _, _, lo_s_s, hi_s_s, starts, ends = _pairs_from_slot_rows(rows, n_at, n_s, sentinel)
    if starts.size == 0:
        return 0.0

    if beta_host is None and isinstance(projectors.beta, jax.Array):
        from lxkit import device_vendor
        devs = projectors.beta.devices()
        if devs and device_vendor(next(iter(devs))) != "cpu":
            return _max_atom_projector_overlap_device(
                projectors.beta, lo_s_s, hi_s_s, starts, ends, sentinel)

    beta = np.asarray(projectors.beta if beta_host is None else beta_host, dtype=np.float64)
    norms = np.sqrt(np.einsum("abs,abs->ab", beta, beta))
    inv_norms = np.where(norms > 1.0e-14, 1.0 / np.where(norms > 1.0e-14, norms, 1.0), 0.0)
    unit_flat = (beta * inv_norms[:, :, None]).transpose(0, 2, 1).reshape(-1, n_beta)
    mats = np.stack([unit_flat[lo_s_s[st:en]].T @ unit_flat[hi_s_s[st:en]]
                     for st, en in zip(starts, ends)], axis=0)
    return float(np.linalg.svd(mats, compute_uv=False).max())


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "position", "beta", "coupling", "cover"),
         meta_fields=("couplings_is_real",))
@dataclass(frozen=True)
class Projectors:
    """The nonlocal potential of all atoms on their spheres of FFT grid points.

    ``index`` (n_at, n_s) points into the flattened grid and ``position`` (n_at, n_s, 3)
    is the unwrapped crystal position.  ``beta`` (n_at, n_beta, n_s) are real, ``coupling``
    (n_at, ns, ns, n_beta, n_beta) in Ry, zero padded.  ``cover`` is :func:`cover_table`.
    """

    index: jax.Array
    position: jax.Array
    beta: jax.Array
    coupling: jax.Array
    cover: jax.Array
    couplings_is_real: bool | None = None

    def __iter__(self):
        return iter((self.index, self.position, self.beta, self.coupling, self.cover))


class Hamiltonian(NamedTuple):
    """What :func:`orbital_functions` applies: ``p^2 + v_scf + projectors``, on the FFT grid."""

    g_cart: jax.Array                   # (3, n_r), Cartesian G of the box, FFT order
    cart: jax.Array                     # K_cart = K_crys @ cart
    v_scf: jax.Array                    # (nx, ny, nz), Ry
    projectors: Projectors | None

    @property
    def v_loc(self) -> jax.Array:
        """Backward-compatible alias for :attr:`v_scf`."""
        return self.v_scf


def box_momenta_device(grid, cart) -> jax.Array:
    """Cartesian G of every cell of the FFT box on device, ``(3, n_r)``."""
    from vcoul import fft_box_g_cart
    return fft_box_g_cart(grid, cart, device=True, layout="flat_3n")


def box_momenta(grid, cart) -> np.ndarray:
    """Cartesian G of every cell of the FFT box, ``(3, n_r)``."""
    from vcoul import fft_box_g_cart
    return fft_box_g_cart(grid, cart, device=False, layout="flat_3n")


def _abs2(z):
    return (z.real * z.real + z.imag * z.imag) if jnp.iscomplexobj(z) else (z * z)


def _re_conj_mul(a, b):
    return (a.real * b.real + a.imag * b.imag) if jnp.iscomplexobj(a) else (a * b)


def _apply_vnl_replicated(psi_flat, k_crys, proj, *, n_r: int, real_gamma: bool):
    """Apply replicated nonlocal potential ``-V_NL psi`` on flattened grid ``(nb, ns, n_r)``."""
    at, position, beta, coupling, cover = proj
    if real_gamma:
        on = jnp.einsum("astxy,ayr,ntar->nsax", coupling.real, beta, psi_flat[..., at] / float(n_r))
        return -spread(jnp.einsum("nsax,axr->nsar", on, beta), cover)
    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, k_crys))
    on = jnp.einsum("astxy,ayr,ntar->nsax", coupling, beta, psi_flat[..., at] * phase / float(n_r))
    return -spread(jnp.einsum("nsax,axr->nsar", on, beta) * jnp.conj(phase), cover)


def _orbital_functions_core(
    coeff, index, k_crys, eps, g_cart, cart, v_scf, apply_vnl, *,
    plan: SphereBoxPlan | None = None, real_gamma: bool = False, phi_only: bool = False,
    scan_ffts: bool = False,
):
    """Shared FFT/kinetic/potential/remainder core for :data:`ORBITAL_FUNCTIONS` (or ``[psi, (H-e)psi]``)."""
    from psp.dft_operators import local_potential

    grid = v_scf.shape
    wfn_plan = SphereBoxPlan.full(grid) if plan is None else plan
    n_r = int(np.prod(grid))
    nb, ns = int(coeff.shape[0]), int(coeff.shape[1])

    if real_gamma:
        c_in, _ = _pack_real_pairs(coeff)
        k_cart = g_cart.reshape(3, *grid)
    else:
        c_in = coeff
        k_cart = (g_cart + (k_crys @ cart)[:, None]).reshape(3, *grid)
    c_box = wfn_plan.scatter_to_compact(c_in, index, compact_index=True)
    k_c = wfn_plan.extract_compact_from_box(k_cart)
    k2_c = jnp.sum(k_c * k_c, axis=0)
    eps_bc = eps[:, None, None, None, None]
    t_c = k2_c

    def _apply_v(field):
        return local_potential(field, v_scf) - eps_bc * field

    def _to_rbox(spec_stack):
        if scan_ffts:
            def _one_r(s):
                r = wfn_plan.compact_to_rbox(s, norm="forward")
                return _unpack_real_pairs(r, nb, axis=0) if real_gamma else r
            return jax.lax.map(_one_r, spec_stack)
        r = wfn_plan.compact_to_rbox(spec_stack, norm="forward")
        return _unpack_real_pairs(r, nb, axis=1) if real_gamma else r

    if phi_only:
        r2 = _to_rbox(jnp.stack([c_box, t_c * c_box], axis=0))
        psi, t_psi = r2[0], r2[1]
        psi_flat = psi.reshape(nb, ns, n_r)
        p = jnp.zeros_like(psi) if apply_vnl is None else apply_vnl(psi_flat).reshape(nb, ns, *grid)
        rem = t_psi + _apply_v(psi) - p
        return jnp.stack([psi_flat, rem.reshape(nb, ns, n_r)], axis=0)

    ik_c = 1j * k_c
    c_terms = [
        c_box,
        *(ik_c[a] * c_box for a in range(3)),
        *(ik_c[a] * ik_c[b] * c_box for a, b in _PAIRS),
        t_c * c_box,
    ]
    if apply_vnl is None:
        r_base = _to_rbox(jnp.stack(c_terms + [t_c * ik_c[a] * c_box for a in range(3)], axis=0))
        psi, grads, t_psi = r_base[0], (r_base[1], r_base[2], r_base[3]), r_base[10]
        p = hp = jnp.zeros_like(psi)
        h_grads = [r_base[11 + a] + _apply_v(grads[a]) for a in range(3)]
    else:
        full = wfn_plan if wfn_plan.is_full else SphereBoxPlan.full(grid)
        r_base = _to_rbox(jnp.stack(c_terms, axis=0))
        psi, grads, t_psi = r_base[0], (r_base[1], r_base[2], r_base[3]), r_base[10]
        p = apply_vnl(psi.reshape(nb, ns, n_r)).reshape(nb, ns, *grid)
        if real_gamma:
            p_g = full.rbox_to_compact(_pack_real_pairs(p)[0], norm="forward")
            # Hermitian-symmetrized multipliers on full box: exact Re(IFFT(M * p_g)) on Nyquist planes.
            neg = [(-jnp.arange(n)) % n for n in grid]
            k_neg = k_cart[:, neg[0]][:, :, neg[1]][:, :, :, neg[2]]
            t_full = 0.5 * (jnp.sum(k_cart * k_cart, axis=0) + jnp.sum(k_neg * k_neg, axis=0))
            ik_full = 0.5j * (k_cart - k_neg)
        else:
            p_g = full.rbox_to_compact(p, norm="forward")
            t_full, ik_full = jnp.sum(k_cart * k_cart, axis=0), 1j * k_cart
        c_full = wfn_plan.embed_compact_to_box(c_box)
        if scan_ffts:
            def _one_full(s):
                r = full.compact_to_rbox(s, norm="forward")
                return _unpack_real_pairs(r, nb, axis=0) if real_gamma else r
            hp = _one_full(t_full * p_g) + _apply_v(p)
            r3 = jax.lax.map(lambda ik_a: _one_full(ik_a * p_g + t_full * ik_a * c_full), ik_full)
            h_grads = [r3[a] + _apply_v(grads[a]) for a in range(3)]
        else:
            r4 = full.compact_to_rbox(jnp.stack([
                t_full * p_g, *(ik_full[a] * p_g + t_full * ik_full[a] * c_full for a in range(3)),
            ], axis=0), norm="forward")
            if real_gamma:
                r4 = _unpack_real_pairs(r4, nb, axis=1)
            hp = r4[0] + _apply_v(p)
            h_grads = [r4[1 + a] + _apply_v(grads[a]) for a in range(3)]
    out = [psi, p, *grads, hp, *h_grads, *(r_base[4 + i] for i in range(6)),
           0.5 * (t_psi + _apply_v(psi) + (0.0 if apply_vnl is None else p))]
    return jnp.stack([x.reshape(nb, ns, n_r) for x in out])


def orbital_functions(coeff, index, k_crys, eps, ham: Hamiltonian, *,
                      plan: SphereBoxPlan | None = None, real_gamma: bool = False, phi_only: bool = False,
                      scan_ffts: bool = False):
    """:data:`ORBITAL_FUNCTIONS` of a block of orbitals: ``(N_ORB, nb, ns, n_r)``.

    Batches the 11 ``ecutwfc``-sphere IFFTs into one pruned transform and the 4 ``p_g``-dependent
    IFFTs into one full-box transform.  With ``real_gamma=True`` (``k = 0``, ``ns = 1``, real
    orbitals & couplings), packs pairs 2-for-1 and returns ``float64``.  ``phi_only``: just ``psi``
    and ``(H - eps) psi`` ``(2, nb, ns, n_r)``, with two transforms.
    """
    n_r = int(np.prod(ham.v_scf.shape))
    apply_vnl = (
        None if ham.projectors is None
        else lambda psi_flat: _apply_vnl_replicated(
            psi_flat, k_crys, ham.projectors, n_r=n_r, real_gamma=real_gamma)
    )
    return _orbital_functions_core(
        coeff, index, k_crys, eps, ham.g_cart, ham.cart, ham.v_scf, apply_vnl,
        plan=plan, real_gamma=real_gamma, phi_only=phi_only, scan_ffts=scan_ffts,
    )


def remainder(functions):
    """``r = (H - eps) psi``: what an orbital in a finite plane-wave sphere leaves over."""
    return 2.0 * (functions[15] - functions[1])


def add_tables(theta, spill, functions, weights):
    """``Theta[set, I, J, r] += sum f Re conj(g_I) g_J`` and ``spill[set] += sum f |r|^2``."""
    ns = int(functions.shape[2])
    left = remainder(functions)
    size = sum(jnp.mean(_abs2(left[:, sp]), axis=-1) for sp in range(ns))
    w_fl = weights[:, None, :, None, None] * functions[:N_LEFT][None]
    delta = sum(
        jnp.sum(_re_conj_mul(w_fl[:, :, None, :, sp, :], functions[None, None, :, :, sp, :]), axis=3)
        for sp in range(ns)
    )
    return theta + delta, spill + jnp.sum(weights * size[None, :], axis=1)


#: Channel counts for compressed orbital tables (matching ``band_tail_fields.compress_theta_g_local``
#: and ``symmetry_maps.symmetrize_band_tail_theta_g``).
THETA_MODE_CHANNELS: dict[str, int] = {
    "ch42": 42,
    "ch65": 65,
    "full80": N_LEFT * N_ORB,
}
_D_PAIR_IDX = ((0, 1, 2), (1, 3, 4), (2, 4, 5))


def _build_theta_channel_spec(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only ``(i_idx, j_idx, j_scale, h15_scale)`` tables defining ``mode``."""
    entries: list[tuple[int, int, float, float]] = []
    if mode == "full80":
        for i in range(N_LEFT):
            for j in range(N_ORB):
                entries.append((i, j, 1.0, 0.0))
    elif mode == "ch65":
        for i in range(N_LEFT):
            for j in range(i, N_LEFT):
                entries.append((i, j, 1.0, 0.0))
        for i in range(N_LEFT):
            for col in range(5, 9):
                entries.append((i, col, 1.0, 0.0))
        for i in range(N_LEFT):
            for col in range(9, 15):
                entries.append((i, col, 1.0, -0.5 if col in (9, 12, 14) else 0.0))
    elif mode == "ch42":
        entries.extend((
            (0, 0, 1.0, 0.0), (0, 1, 1.0, 0.0), (1, 1, 1.0, 0.0),
            (1, 2, 1.0, 0.0), (1, 3, 1.0, 0.0), (1, 4, 1.0, 0.0),
        ))
        for a, b in _PAIRS:
            entries.append((2 + a, 2 + b, 1.0, 0.0))
        for i in range(N_LEFT):
            for col in range(5, 9):
                entries.append((i, col, 1.0, 0.0))
        for col in range(9, 15):
            entries.append((1, col, 1.0, -0.5 if col in (9, 12, 14) else 0.0))
        for i in (0, 2, 3, 4):
            entries.append((i, 15, -0.5, 0.0))
    else:
        raise ValueError(f"Unknown theta channel mode {mode!r}; expected one of {tuple(THETA_MODE_CHANNELS)}.")
    i_idx = np.asarray([e[0] for e in entries], dtype=np.int32)
    j_idx = np.asarray([e[1] for e in entries], dtype=np.int32)
    j_scale = np.asarray([e[2] for e in entries], dtype=np.float64)
    h15_scale = np.asarray([e[3] for e in entries], dtype=np.float64)
    for arr in (i_idx, j_idx, j_scale, h15_scale):
        arr.setflags(write=False)
    return i_idx, j_idx, j_scale, h15_scale


_THETA_CHANNEL_SPECS: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
    m: _build_theta_channel_spec(m) for m in THETA_MODE_CHANNELS
}


def theta_channel_spec(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(i_idx, j_idx, j_scale, h15_scale)`` for ``mode in ('ch42', 'ch65', 'full80')``."""
    try:
        return _THETA_CHANNEL_SPECS[mode]
    except KeyError as exc:
        raise ValueError(
            f"Unknown theta channel mode {mode!r}; expected one of {tuple(THETA_MODE_CHANNELS)}."
        ) from exc


def theta_channel_chunks(mode: str, ch_blk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pad ``theta_channel_spec(mode)`` to a multiple of ``ch_blk`` -> ``(n_chunks, ch_blk)`` arrays."""
    i_idx, j_idx, j_scale, h15_scale = theta_channel_spec(mode)
    blk = max(1, int(ch_blk))
    n_ch = int(i_idx.size)
    n_chunks = -(-n_ch // blk)
    pad = n_chunks * blk - n_ch
    if pad:
        i_idx = np.pad(i_idx, (0, pad), constant_values=0)
        j_idx = np.pad(j_idx, (0, pad), constant_values=0)
        j_scale = np.pad(j_scale, (0, pad), constant_values=0.0)
        h15_scale = np.pad(h15_scale, (0, pad), constant_values=0.0)
    return (
        np.ascontiguousarray(i_idx.reshape(n_chunks, blk)),
        np.ascontiguousarray(j_idx.reshape(n_chunks, blk)),
        np.ascontiguousarray(j_scale.reshape(n_chunks, blk)),
        np.ascontiguousarray(h15_scale.reshape(n_chunks, blk)),
        n_chunks,
    )


def _eval_channels_indexed(functions, weights, i_idx, j_idx, j_scale, h15_scale, *, has_h15: bool = True):
    """Evaluate ``(n_sets, m, n_r)`` compressed channels directly from ``functions (16, bw, ns, n_r)``."""
    ns = int(functions.shape[2])
    gi = functions[i_idx]                                               # (m, bw, ns, n_r)
    gj = functions[j_idx]                                               # (m, bw, ns, n_r)
    js = j_scale[:, None, None]                                         # (m, 1, 1)
    w = weights[:, None, :, None]                                       # (n_sets, 1, bw, 1)
    is_c = jnp.iscomplexobj(functions)
    if has_h15:
        g15 = functions[15]                                             # (bw, ns, n_r)
        hs = h15_scale[:, None, None]                                   # (m, 1, 1)
        if is_c:
            return sum(
                jnp.sum(
                    w * (
                        gi[:, :, sp, :].real * (js * gj[:, :, sp, :].real + hs * g15[None, :, sp, :].real)
                        + gi[:, :, sp, :].imag * (js * gj[:, :, sp, :].imag + hs * g15[None, :, sp, :].imag)
                    )[None],
                    axis=2,
                )
                for sp in range(ns)
            )
        return sum(
            jnp.sum(
                w * (gi[:, :, sp, :] * (js * gj[:, :, sp, :] + hs * g15[None, :, sp, :]))[None],
                axis=2,
            )
            for sp in range(ns)
        )
    if is_c:
        return sum(
            jnp.sum(
                w * (js * (gi[:, :, sp, :].real * gj[:, :, sp, :].real
                           + gi[:, :, sp, :].imag * gj[:, :, sp, :].imag))[None],
                axis=2,
            )
            for sp in range(ns)
        )
    return sum(
        jnp.sum(w * (js * (gi[:, :, sp, :] * gj[:, :, sp, :]))[None], axis=2)
        for sp in range(ns)
    )


def extract_channels_chunk(functions, weights, ch_start: int, ch_end: int, *, mode: str = "ch42"):
    """Compute channels ``[ch_start, ch_end)`` of ``mode`` directly from ``functions (16, bw, ns, n_r)``.

    Never materializes ``(5, 16, n_r)``; returns ``(n_sets, ch_end - ch_start, n_r)`` float64.
    """
    i_idx, j_idx, j_scale, h15_scale = theta_channel_spec(mode)
    n_ch = int(i_idx.size)
    s0, s1 = int(ch_start), int(ch_end)
    if s0 < 0 or s1 < s0 or s1 > n_ch:
        raise ValueError(f"extract_channels_chunk: slice [{s0}, {s1}) outside [0, {n_ch}] for mode {mode!r}.")
    if s0 == s1:
        return jnp.zeros((int(weights.shape[0]), 0, int(functions.shape[-1])), dtype=jnp.float64)
    hs_sub = h15_scale[s0:s1]
    return _eval_channels_indexed(
        functions, weights,
        jnp.asarray(i_idx[s0:s1]), jnp.asarray(j_idx[s0:s1]),
        jnp.asarray(j_scale[s0:s1]), jnp.asarray(hs_sub),
        has_h15=bool(np.any(hs_sub != 0.0)),
    )


def add_tables_compressed(th_ch, sp, functions, weights, *, mode: str = "ch42"):
    """Accumulate compressed ``(n_sets, n_ch, n_r)`` tables and ``spill (n_sets,)`` directly from ``g``."""
    ns = int(functions.shape[2])
    left = remainder(functions)
    size = sum(jnp.mean(_abs2(left[:, s_i]), axis=-1) for s_i in range(ns))
    sp_new = sp + jnp.sum(weights * size[None, :], axis=1)
    if mode == "full80":
        w_fl = weights[:, None, :, None, None] * functions[:N_LEFT][None]
        delta = sum(
            jnp.sum(_re_conj_mul(w_fl[:, :, None, :, s_i, :], functions[None, None, :, :, s_i, :]), axis=3)
            for s_i in range(ns)
        ).reshape(int(weights.shape[0]), N_LEFT * N_ORB, int(functions.shape[-1]))
        return th_ch + delta, sp_new
    i_idx, j_idx, j_scale, h15_scale = theta_channel_spec(mode)
    delta = _eval_channels_indexed(
        functions, weights,
        jnp.asarray(i_idx), jnp.asarray(j_idx),
        jnp.asarray(j_scale), jnp.asarray(h15_scale),
        has_h15=True,
    )
    return th_ch + delta, sp_new


def unpack_compressed_theta_to_5x16(theta_comp, *, mode: str, g_cart_loc=None, partner_loc=None):
    """Unpack compressed ``(..., n_ch)`` G-space real-row tables into ``(..., 5, 16)`` in ``O(N_{2z}/P)``.

    For ``mode == 'ch42'``, requires rank-local ``g_cart_loc (n_2z_loc, 3)`` and
    ``partner_loc (n_2z_loc,)`` with leading axis ``n_2z_loc`` on ``theta_comp``.
    """
    if mode == "full80":
        return theta_comp.reshape(*theta_comp.shape[:-1], N_LEFT, N_ORB)
    if mode == "ch65":
        sym5_idx = (
            (0, 1, 2, 3, 4),
            (1, 5, 6, 7, 8),
            (2, 6, 9, 10, 11),
            (3, 7, 10, 12, 13),
            (4, 8, 11, 13, 14),
        )
        zero = jnp.zeros_like(theta_comp[..., 0])
        rows = []
        for i in range(N_LEFT):
            row = [
                *(theta_comp[..., sym5_idx[i][j]] for j in range(N_LEFT)),
                *(theta_comp[..., 15 + 4 * i + k] for k in range(4)),
                *(theta_comp[..., 35 + 6 * i + k] for k in range(6)),
                zero,
            ]
            rows.append(jnp.stack(row, axis=-1))
        return jnp.stack(rows, axis=-2)
    if mode == "ch42":
        if g_cart_loc is None or partner_loc is None:
            raise ValueError("unpack_compressed_theta_to_5x16(mode='ch42') requires g_cart_loc and partner_loc.")
        r = theta_comp
        rn = jnp.take(r, partner_loc, axis=0)
        bshape = (int(r.shape[0]),) + (1,) * (r.ndim - 2)
        g3 = tuple(g_cart_loc[:, a].reshape(bshape) for a in range(3))
        c00, c01, c11 = r[..., 0], r[..., 1], r[..., 2]
        g_row0 = tuple(-0.5 * g3[a] * rn[..., 0] for a in range(3))
        d_ab = tuple(r[..., 6 + p] for p in range(6))
        zero = jnp.zeros_like(c00)
        row0 = [
            c00, c01, *g_row0,
            *(r[..., 12 + k] for k in range(4)),
            *(-0.5 * g3[a] * g3[b] * c00 - d_ab[p] for p, (a, b) in enumerate(_PAIRS)),
            -2.0 * r[..., 38],
        ]
        row1 = [
            c01, c11, r[..., 3], r[..., 4], r[..., 5],
            *(r[..., 16 + k] for k in range(4)),
            *(r[..., 32 + p] for p in range(6)),
            zero,
        ]
        rows = [jnp.stack(row0, axis=-1), jnp.stack(row1, axis=-1)]
        for a in range(3):
            row_a = [
                g_row0[a], r[..., 3 + a],
                *(d_ab[_D_PAIR_IDX[a][b]] for b in range(3)),
                *(r[..., 12 + 4 * (2 + a) + k] for k in range(4)),
                *(
                    -0.5 * (g3[c] * rn[..., 6 + _D_PAIR_IDX[a][b]]
                            + g3[b] * rn[..., 6 + _D_PAIR_IDX[a][c]]
                            - g3[a] * rn[..., 6 + _D_PAIR_IDX[b][c]])
                    for b, c in _PAIRS
                ),
                -2.0 * r[..., 39 + a],
            ]
            rows.append(jnp.stack(row_a, axis=-1))
        return jnp.stack(rows, axis=-2)
    raise ValueError(f"Unknown theta channel mode {mode!r}; expected one of {tuple(THETA_MODE_CHANNELS)}.")


def table_values(pull, functions):
    """``sum_IJr pull[e, I, J, r] Re conj(g_I) g_J`` orbital by orbital: ``(e, nb)``."""
    ns = int(functions.shape[2])
    fl = functions[:N_LEFT]
    prod = sum(_re_conj_mul(fl[:, None, :, sp, :], functions[None, :, :, sp, :]) for sp in range(ns))
    return jnp.sum(pull[:, :, :, None, :] * prod[None], axis=(1, 2, 4))


def _build_table_val_row_specs(mode: str):
    """Precompute per-row vectorized contraction metadata for :func:`table_values_compressed`."""
    if mode == "slope12":
        i_idx, j_idx, j_scale, h15_scale = (a[:12] for a in theta_channel_spec("ch42"))
    elif mode == "slope15":
        i_idx, j_idx, j_scale, h15_scale = (a[:15] for a in theta_channel_spec("ch65"))
    else:
        i_idx, j_idx, j_scale, h15_scale = theta_channel_spec(mode)
    n_ch = int(i_idx.size)
    rows = []
    for i in range(N_LEFT):
        slots = np.asarray([c for c in range(n_ch) if int(i_idx[c]) == i], dtype=np.int32)
        if slots.size == 0:
            continue
        j_cols = np.asarray(j_idx[slots], dtype=np.int32)
        js = np.asarray(j_scale[slots], dtype=np.float64)
        hs = np.asarray(h15_scale[slots], dtype=np.float64)
        j_slice = (
            slice(int(j_cols[0]), int(j_cols[-1]) + 1)
            if (j_cols.size > 0 and np.array_equal(j_cols, np.arange(j_cols[0], j_cols[0] + j_cols.size, dtype=np.int32)))
            else None
        )
        s_slice = (
            slice(int(slots[0]), int(slots[-1]) + 1)
            if (slots.size > 0 and np.array_equal(slots, np.arange(slots[0], slots[0] + slots.size, dtype=np.int32)))
            else None
        )
        js_is_one = bool(np.all(js == 1.0))
        hs_terms = tuple((int(slots[k]), float(hs[k])) for k in range(int(slots.size)) if hs[k] != 0.0)
        for arr in (slots, j_cols, js):
            arr.setflags(write=False)
        rows.append((i, slots, s_slice, j_cols, j_slice, js, js_is_one, hs_terms))
    return n_ch, tuple(rows)


_TABLE_VAL_ROW_SPECS: dict[str, tuple[int, tuple]] = {
    m: _build_table_val_row_specs(m) for m in ("ch42", "ch65", "full80", "slope12", "slope15")
}


def table_values_compressed(pull_ch, functions, *, mode: str = "ch65"):
    """``sum_{c,r} pull_ch[e, c, r] * theta_ch[c](functions)(r)`` orbital by orbital: ``(e, nb)``.

    Supports ``mode`` in ``('ch42', 'ch65', 'full80', 'slope12', 'slope15')`` without materializing
    the 80-channel ``(5, 16, nb, n_r)`` product tensor (5 vectorized row contractions, at most 1
    grid per left index ``i``).
    """
    try:
        expected_ch, row_specs = _TABLE_VAL_ROW_SPECS[mode]
    except KeyError as exc:
        raise ValueError(
            f"Unknown theta channel mode {mode!r}; expected one of {tuple(_TABLE_VAL_ROW_SPECS)}."
        ) from exc
    n_e, n_ch = int(pull_ch.shape[0]), int(pull_ch.shape[1])
    if n_ch != expected_ch:
        raise ValueError(
            f"table_values_compressed: pull_ch has {n_ch} channels, expected {expected_ch} for mode {mode!r}."
        )
    is_c = jnp.iscomplexobj(functions)
    g15 = functions[15]
    total = None
    for i, slots, s_slice, j_cols, j_slice, js, js_is_one, hs_terms in row_specs:
        gi = functions[i]                                               # (nb, ns, n_r)
        p_row = pull_ch[:, s_slice, :] if s_slice is not None else jnp.take(pull_ch, jnp.asarray(slots), axis=1)
        if not js_is_one:
            p_row = p_row * jnp.asarray(js)[None, :, None]
        g_j = functions[j_slice] if j_slice is not None else jnp.take(functions, jnp.asarray(j_cols), axis=0)
        p15 = sum(h_w * pull_ch[:, c_s, :] for c_s, h_w in hs_terms) if hs_terms else None
        if is_c:
            row_re = jnp.einsum("ecr,cbsr->ebsr", p_row, g_j.real)
            row_im = jnp.einsum("ecr,cbsr->ebsr", p_row, g_j.imag)
            if p15 is not None:
                row_re = row_re + p15[:, None, None, :] * g15.real[None]
                row_im = row_im + p15[:, None, None, :] * g15.imag[None]
            part = jnp.sum(gi.real[None] * row_re + gi.imag[None] * row_im, axis=(2, 3))
        else:
            row_sum = jnp.einsum("ecr,cbsr->ebsr", p_row, g_j)
            if p15 is not None:
                row_sum = row_sum + p15[:, None, None, :] * g15[None]
            part = jnp.sum(gi[None] * row_sum, axis=(2, 3))
        total = part if total is None else (total + part)
    return jnp.zeros((n_e, int(functions.shape[1])), dtype=jnp.float64) if total is None else total


def table_value_and_slope(table, functions, weights, *, mode: str):
    """``sum_n w_n`` of :func:`table_values_compressed` for one table ``(c, n_r)``, and its slope in the functions.

    The value is quadratic in them, so half their product with the slope.  Written out, every row of the slope is one sum over
    few products; what JAX makes of the value reads the table five times more often.
    """
    rows = [[] for _ in range(16)]
    for i, slots, _, j_cols, _, js, _, hs_terms in _TABLE_VAL_ROW_SPECS[mode][1]:
        for p, j in [*((table[int(c)] * float(x), int(j)) for c, j, x in zip(slots, j_cols, js)),
                     *((table[int(c)] * float(x), 15) for c, x in hs_terms)]:
            rows[i].append((p, j))
            rows[j].append((p, i))
    nothing = jnp.zeros_like(functions[0])
    slope = jnp.stack([sum((p * functions[j] for p, j in row), nothing) for row in rows]) * weights[None, :, None, None]
    if jnp.iscomplexobj(functions):
        return 0.5 * jnp.sum(slope.real * functions.real + slope.imag * functions.imag), jnp.conj(slope)
    return 0.5 * jnp.sum(slope * functions), slope


# ---------------------------------------------------------------------------
# Nonlocal part: one matrix per atom and power
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SphereBasis:
    """A small real basis on every atom's projector sphere, the same for all orbital sets.

    ``index`` (n_at, n_s) flat FFT grid indices, ``position`` (n_at, n_s, 3) unwrapped crystal
    positions, ``basis`` (n_at, n_s, r) orthonormal columns (zero padded).
    """

    index: np.ndarray
    position: np.ndarray
    basis: np.ndarray


def sphere_points(tau_crys, radius: float, grid, avec_cart):
    """Grid points within ``radius`` (bohr) of ``tau_crys``: flat index and crystal position."""
    grid = np.asarray(grid)
    avec = np.asarray(avec_cart, float)
    reach = np.ceil(radius * np.linalg.norm(np.linalg.inv(avec), axis=0) * grid).astype(int) + 1
    centre = np.rint(np.asarray(tau_crys) * grid).astype(int)
    m = np.stack(np.meshgrid(*[np.arange(c - r, c + r + 1) for c, r in zip(centre, reach)],
                             indexing="ij"), -1).reshape(-1, 3)
    d = (m / grid - np.asarray(tau_crys)) @ avec
    m = m[np.einsum("ij,ij->i", d, d) <= radius * radius]
    wrapped = m % grid
    flat = (wrapped[:, 0] * grid[1] + wrapped[:, 1]) * grid[2] + wrapped[:, 2]
    if np.unique(flat).size != flat.size:
        raise ValueError(
            f"GATE band_tail_sphere: got: projector sphere of {radius:.2f} bohr overlaps its own "
            "periodic image; want: a sphere inside one cell; why: the nonlocal kernel is built "
            "per atom; fix: use a larger cell, or set w_band_tail = false.")
    return flat.astype(np.int32), m / grid


def _is_t_even(grid: tuple[int, int, int], cart) -> bool:
    """Whether ``|G|^2`` is inversion-symmetric on every FFT box point including Nyquist."""
    m = np.asarray(cart, dtype=np.float64)
    m = m @ m.T
    for d in range(3):
        if int(grid[d]) % 2 == 0:
            for b in range(3):
                if b != d and abs(m[d, b]) > 1.0e-12 * math.sqrt(max(m[d, d] * m[b, b], 0.0)):
                    return False
    return True


def _coupling_powers_jax(e, gam0, gam1):
    """Batched on-device ``C (A, 3, ns, ns, 3 n_beta, 3 n_beta)`` from ``e`` and ``gam0, gam1``."""
    a_cnt, ns, nb = int(e.shape[0]), int(e.shape[1]), int(e.shape[3])
    flat = jnp.transpose(e, (0, 3, 1, 4, 2)).reshape(a_cnt, nb * ns, nb * ns)
    if ns == 1:
        g0, g1 = gam0, gam1
    else:
        eye_ns = jnp.eye(ns, dtype=gam0.dtype)
        g0 = jnp.einsum("aij,st->aisjt", gam0, eye_ns).reshape(a_cnt, nb * ns, nb * ns)
        g1 = jnp.einsum("aij,st->aisjt", gam1, eye_ns).reshape(a_cnt, nb * ns, nb * ns)
    t1 = jnp.matmul(jnp.matmul(flat, g0), flat)
    t2 = jnp.matmul(jnp.matmul(t1, g0), flat) + jnp.matmul(jnp.matmul(flat, g1), flat)
    zero = jnp.zeros_like(flat)
    r0 = jnp.concatenate([flat, zero, zero], axis=-1)
    r1 = jnp.concatenate([t1, flat, zero], axis=-1)
    r2 = jnp.concatenate([t2, t1, flat], axis=-1)
    z3 = jnp.concatenate([zero, zero, zero], axis=-1)
    c = jnp.stack([
        jnp.concatenate([r0, z3, z3], axis=-2),
        jnp.concatenate([r1, r0, z3], axis=-2),
        jnp.concatenate([r2, r1, r0], axis=-2),
    ], axis=1)
    return jnp.transpose(c.reshape(a_cnt, 3, 3 * nb, ns, 3 * nb, ns), (0, 1, 3, 5, 2, 4))


@lru_cache(maxsize=16)
def _power_step_program(grid: tuple, pair_real: bool = False, with_coupling: bool = False):
    """Batched ``(beta, h_0 beta, h_0^2 beta)`` on atom spheres and ``<beta|h_0^{0,1}|beta>``."""
    full = SphereBoxPlan.full(grid)

    def _fft_core(z_in, cells, t, v_loc):
        z_box = full.scatter_to_compact(z_in, cells, compact_index=True)
        r2 = full.compact_to_rbox(jnp.stack([z_box, t * z_box], axis=0), norm="forward")
        b0 = r2[0]
        b1 = r2[1] + v_loc * b0
        g1 = full.rbox_to_compact(b1, norm="forward")
        b2 = full.compact_to_rbox(t * g1, norm="forward") + v_loc * b1
        return b0, b1, b2, g1

    def _core(z, z_left, cells, neg_cells, t, v_loc, indices, counts, couplings=None):
        a_cnt, n_b = int(z.shape[0]), int(z.shape[1])
        m = a_cnt * n_b
        if pair_real:
            z_pair, m_pad = _pack_real_pairs(z.reshape(m, z.shape[2]))
            b0, b1, b2, g1 = _fft_core(z_pair, cells, t, v_loc)
            g1_pos = full.gather_from_compact(g1, cells, compact_index=True)
            g1_neg = full.gather_from_compact(g1, neg_cells, compact_index=True)
            first = jnp.stack([
                0.5 * (g1_pos + jnp.conj(g1_neg)), -0.5j * (g1_pos - jnp.conj(g1_neg)),
            ], axis=1).reshape(m_pad, -1)[:m].reshape(a_cnt, n_b, -1)
            all_b = _unpack_real_pairs(
                jnp.stack([b0, b1, b2], axis=0).reshape(3, m_pad // 2, -1), m, axis=1,
            ).reshape(3, a_cnt, n_b, -1)
            # The powers of a function that is zero are zero.  In a pair it would come back as the rounding of its
            # partner, 1e-16 of it, and whatever divides the rows by their norms (the envelope of the powers, the
            # overlap of the atoms) would take that for a projector.  Which rows share a transform depends on the
            # atoms before them in the batch, so on the number of processes.
            live = jnp.any(z != 0.0, axis=2)
            first = jnp.where(live[:, :, None], first, 0.0)
            all_b = jnp.where(live[None, :, :, None], all_b, 0.0)
        else:
            b0, b1, b2, g1 = _fft_core(z.reshape(m, z.shape[2]), cells, t, v_loc)
            first = full.gather_from_compact(g1, cells, compact_index=True).reshape(a_cnt, n_b, -1)
            all_b = jnp.stack([b0, b1, b2], axis=0).reshape(3, a_cnt, n_b, -1)
        gathered = jax.vmap(lambda ba, idx: ba[:, :, idx])(jnp.swapaxes(all_b, 0, 1), indices)
        mask = jnp.arange(indices.shape[1])[None, :] < counts[:, None]
        gathered = jnp.where(mask[:, None, None, :], gathered, 0.0)
        gam0 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), z)
        gam1 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), first)
        if with_coupling:
            return gathered.reshape(a_cnt, 3 * n_b, int(gathered.shape[3])), _coupling_powers_jax(
                couplings, gam0, gam1)
        return gathered, gam0, gam1

    if with_coupling:
        return jax.jit(lambda z, zl, c, nc, t, v, idx, cnt, cp: _core(z, zl, c, nc, t, v, idx, cnt, cp))
    return jax.jit(lambda z, zl, c, nc, t, v, idx, cnt: _core(z, zl, c, nc, t, v, idx, cnt))


def _inversion_partner(cells, grid: tuple) -> np.ndarray | None:
    """Return int32 partner index mapping ``cells[i] -> -cells[i]`` in ``cells``, or ``None``."""
    from common.gvec_fft_box import gvec_inversion_partner
    c = np.asarray(cells, dtype=np.int32).reshape(-1)
    if c.size == 0:
        return np.empty(0, dtype=np.int32)
    partner = gvec_inversion_partner(c, grid, require_complete=False)
    return None if bool(np.any(partner < 0)) else np.ascontiguousarray(partner, dtype=np.int32)


def _z_inversion_error_on_device(z_batch, partner):
    """Pure traced scalar ``max |Z(G) - conj(Z(-G))| / max |Z|`` on device."""
    peak = jnp.max(jnp.abs(z_batch))
    diff = jnp.max(jnp.abs(z_batch - jnp.conj(jnp.take(z_batch, partner, axis=-1))))
    return jnp.where(peak <= 1.0e-30, 0.0, diff / jnp.maximum(peak, 1.0e-30))


@lru_cache(maxsize=4)
def _z_inversion_error_program():
    """On-device ``z_inversion_error`` returning 1 scalar float (zero full ``z_batch`` D2H)."""
    return jax.jit(_z_inversion_error_on_device)


def z_inversion_error(z_batch, cells, grid: tuple) -> float:
    """Verify ``Z(G) == conj(Z(-G))`` on the G list so real-paired FFTs cannot disarm reality gates."""
    if int(z_batch.shape[0]) == 0 or int(z_batch.shape[1]) == 0 or int(z_batch.shape[2]) == 0:
        return 0.0
    partner = _inversion_partner(cells, grid)
    if partner is None:
        return 1.0
    if isinstance(z_batch, jax.Array):
        return float(_z_inversion_error_program()(z_batch, jnp.asarray(partner)))
    z_np = np.asarray(z_batch)
    peak = float(np.max(np.abs(z_np)))
    return 0.0 if peak <= 1.0e-30 else float(np.max(np.abs(z_np - np.conj(z_np[..., partner])))) / peak


def _equal_chunks(n: int, chunk: int):
    """Yield equal-width overlapping ``(lo, hi, skip)`` slices covering ``0..n`` (1 compile shape)."""
    filled = 0
    for k0 in range(0, n, chunk):
        lo = min(k0, n - chunk)
        hi = lo + chunk
        yield lo, hi, filled - lo
        filled = hi


def nonlocal_powers_batch(
    z_batch, cells, couplings, v_loc, *, cart, indices, counts, t=None, z_is_real: bool = False,
):
    """Batched ``N_m = H_0^m - h_0^m`` across ``n_own`` atoms, returning device ``(b_own, c_own)``."""
    from runtime.tiles import TILE_BYTES, tile_units
    grid = tuple(int(n) for n in v_loc.shape)
    n_r = int(np.prod(grid))
    if t is None:
        from vcoul import fft_box_g2
        t = fft_box_g2(grid, bvec=cart, device=True)
    z_dev = jnp.asarray(z_batch)
    n_own, nb = int(z_dev.shape[0]), int(z_dev.shape[1])
    indices_np, counts_np = np.asarray(indices, dtype=np.int32), np.asarray(counts, dtype=np.int32)
    n_s = int(indices_np.shape[1])
    if n_own == 0:
        return (jnp.zeros((0, 3 * nb, n_s), jnp.float64),
                jnp.zeros((0, 3, 1, 1, 3 * nb, 3 * nb), jnp.complex128))

    cells_dev = jnp.asarray(cells, dtype=jnp.int32)
    indices_dev, counts_dev = jnp.asarray(indices_np), jnp.asarray(counts_np)
    couplings_dev = (
        couplings if isinstance(couplings, jax.Array)
        else jnp.asarray(np.stack([np.asarray(c, dtype=np.complex128) for c in couplings], axis=0))
    )
    t_even = _is_t_even(grid, cart)
    pair_real = bool(z_is_real) and (n_own * nb) >= 2 and t_even
    bytes_per_atom = (48.0 if pair_real else 112.0) * nb * n_r

    if bytes_per_atom > float(TILE_BYTES):
        pr1 = bool(z_is_real) and nb >= 2 and t_even
        neg_cells = jnp.asarray(negate_box_cells(cells, grid), dtype=jnp.int32) if pr1 else cells_dev
        width = tile_units((48.0 if pr1 else 112.0) * n_r, nb)
        step_fn = _power_step_program(grid, pair_real=pr1, with_coupling=False)
        b_list, g0_list, g1_list = [], [], []
        for i in range(n_own):
            b_a = np.zeros((3, nb, n_s), np.float64 if pr1 else np.complex128)
            g0_a, g1_a = np.zeros((nb, nb), np.complex128), np.zeros((nb, nb), np.complex128)
            for lo, hi, _ in _equal_chunks(nb, width):
                on, g0, g1 = step_fn(z_dev[i:i + 1, lo:hi], z_dev[i:i + 1], cells_dev, neg_cells,
                                     t, v_loc, indices_dev[i:i + 1], counts_dev[i:i + 1])
                b_a[:, lo:hi], g0_a[:, lo:hi], g1_a[:, lo:hi] = np.asarray(on[0]), np.asarray(g0[0]), np.asarray(g1[0])
            b_list.append(jnp.asarray(b_a.reshape(3 * nb, n_s)))
            g0_list.append(jnp.asarray(g0_a))
            g1_list.append(jnp.asarray(g1_a))
        return jnp.stack(b_list, axis=0), _coupling_powers_jax(
            couplings_dev, jnp.stack(g0_list, axis=0), jnp.stack(g1_list, axis=0))

    neg_cells = jnp.asarray(negate_box_cells(cells, grid), dtype=jnp.int32) if pair_real else cells_dev
    a_chunk = min(n_own, tile_units(bytes_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True))
    prog = _power_step_program(grid, pair_real=pair_real, with_coupling=True)
    if a_chunk >= n_own:
        return prog(z_dev, z_dev, cells_dev, neg_cells, t, v_loc, indices_dev, counts_dev, couplings_dev)
    b_ch, c_ch = [], []
    for lo, hi, skip in _equal_chunks(n_own, a_chunk):
        b_p, c_p = prog(z_dev[lo:hi], z_dev[lo:hi], cells_dev, neg_cells, t, v_loc,
                        indices_dev[lo:hi], counts_dev[lo:hi], couplings_dev[lo:hi])
        b_ch.append(b_p if skip == 0 else b_p[skip:])
        c_ch.append(c_p if skip == 0 else c_p[skip:])
    return jnp.concatenate(b_ch, axis=0), jnp.concatenate(c_ch, axis=0)


def nonlocal_powers(z, cells, coupling, v_loc, *, cart, index, t=None, z_is_real: bool = False):
    """Single-atom ``N_m = H_0^m - h_0^m`` returning NumPy ``(b, C)`` via :func:`nonlocal_powers_batch`."""
    idx = np.asarray(index, dtype=np.int32)
    b, c = nonlocal_powers_batch(
        jnp.asarray(z)[None], cells, np.asarray(coupling)[None], v_loc,
        cart=cart, indices=idx[None], counts=np.array([idx.size], dtype=np.int32),
        t=t, z_is_real=z_is_real,
    )
    return np.array(b[0], copy=True), np.array(c[0], copy=True)


# ---------------------------------------------------------------------------
# Sphere kernel basis compression (per-atom & fused Wyckoff)
# ---------------------------------------------------------------------------

# Sizes of the program for atoms related by symmetry: (local functions, probes, max basis rank).  First tier
# reaching tolerance on every rank wins.
_SIZES = ((40, 64, 192), (80, 128, 384), (160, 256, 768), (320, 512, 1536), (640, 512, 1536))
#: Independent test probes used to verify the kernel range residual.
_PROBE_TEST = 16
#: ``K_kappa = sum_m D_(kappa, m) N_m``: the 6 pairs (kappa, m) for 3 kernels (and 10 in ``_POWERS_FOUR`` for 4).
_POWERS = ((1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3))
_POWERS_FOUR = (*_POWERS, (4, 1), (4, 2), (4, 3), (4, 4))
#: Powers of :func:`long_waves` ``(i, j, k)`` with ``i + j + k <= 6``.  A wave of 1 Ry has a phase of 5 at
#: the surface of a sphere of 5 bohr, and polynomials of degree 6 represent it to a few per cent; the
#: error enters squared.
_LONG_POWERS = np.array([(i, j, k) for i in range(7) for j in range(7 - i) for k in range(7 - i - j)])
N_LONG = len(_LONG_POWERS)


def long_waves(position, b):
    """Orthonormal polynomials on the points of a sphere: ``(a, n_s, min(N_LONG, n_s))``.

    For long waves ``M_3`` and ``M_4`` are small differences of large terms, and what a compressed kernel
    leaves out is not small against them.  With these functions in its basis long waves miss nothing.
    ``position`` ``(a, n_s, 3)``, ``b`` ``(a, x, n_s)`` vanishes on padded points.
    Uses ``jnp.linalg.qr`` (never ``batched_chol_qr2``) and handles ``n_s < N_LONG`` or rank-deficient
    padded spheres without NaNs.
    """
    on = jnp.any(b != 0.0, axis=1)[..., None]                                        # (a, n_s, 1)
    count = jnp.maximum(jnp.sum(on, axis=1, keepdims=True), 1)
    x = jnp.where(on, position - jnp.sum(jnp.where(on, position, 0.0), axis=1, keepdims=True) / count, 0.0)
    x = x / jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1.0e-30)
    p = [jnp.ones_like(x), x]                                                         # Legendre
    for n in range(1, int(_LONG_POWERS.max())):
        p.append(((2 * n + 1) * x * p[n] - n * p[n - 1]) / (n + 1))
    p = jnp.stack(p)
    i, j, k = _LONG_POWERS.T
    out = jnp.moveaxis(p[i, ..., 0] * p[j, ..., 1] * p[k, ..., 2], 0, -1) * on        # (a, n_s, N_LONG)
    n_s = int(out.shape[1])
    k_eff = min(N_LONG, n_s)
    out = out[..., :k_eff]
    live = jnp.any(on, axis=1, keepdims=True)                                         # (a, 1, 1)

    def _qr_one(mat, on_a, live_a):
        q, r = jnp.linalg.qr(mat, mode="reduced")                                     # (n_s, k_eff), (k_eff, k_eff)
        diag = jnp.abs(jnp.diagonal(r, axis1=-2, axis2=-1))
        tol = 1.0e-12 * jnp.maximum(jnp.max(diag), 1.0e-30)
        q_live = jnp.where((diag > tol)[None, :], q, 0.0) * on_a
        return jnp.where(live_a, q_live, 0.0)

    return jax.vmap(_qr_one)(out, on, live)


def kept_first(gram, inside, above: float):
    """``gram`` ``(..., k, k)`` split into the space of the orthonormal columns ``inside``, at ``above``, and the rest."""
    back = jnp.swapaxes(inside, -1, -2)
    left = gram @ inside
    middle = back @ left
    return (gram - left @ back - inside @ jnp.swapaxes(left, -1, -2)
            + inside @ (middle + above * jnp.eye(middle.shape[-1], dtype=gram.dtype)) @ back)


def _pair_coefficients(s, n_kernels: int = 3):
    """``D_(kappa, m)`` in ``(psi* psi, r* psi + psi* r, r* r)`` for ``s = e_ref - eps``: ``(pairs, 3, i)``.

    ``kappa`` up to ``n_kernels``, 3 or 4, in the order of :data:`_POWERS`.
    """
    one, zero = jnp.ones_like(s), jnp.zeros_like(s)
    rows = [
        (one, zero, zero),
        (2.0 * s, -one, zero), (one, zero, zero),
        (3.0 * s * s, -2.0 * s, one), (3.0 * s, -one, zero), (one, zero, zero),
        (4.0 * s * s * s, -3.0 * s * s, 2.0 * s), (6.0 * s * s, -3.0 * s, one), (4.0 * s, -one, zero), (one, zero, zero),
    ]
    return jnp.stack([jnp.stack(x) for x in rows[: n_kernels * (n_kernels + 1) // 2]])


def _density_to_km(density):
    """Pack lower-triangular ``(kappa, m)`` pairs ``(A, set, 6 or 10, ...)`` -> ``(A, set, 3 or 4, 3 or 4, ...)``."""
    n = {6: 3, 10: 4}[int(density.shape[2])]
    z = jnp.zeros_like(density[:, :, 0])
    return jnp.stack([
        jnp.stack([density[:, :, k * (k + 1) // 2 + m] if m <= k else z for m in range(n)], axis=2)
        for k in range(n)
    ], axis=2)


def _kernel_action_batched(density_km, c, y):
    """Batched ``core_kappa y``: ``(A, set, 3, a, x, v)``, real."""
    if not jnp.iscomplexobj(density_km):
        cy = jnp.einsum("emstxy,ebyv->emstbxv", c.real if jnp.iscomplexobj(c) else c, y)
        return jnp.einsum("epkmstab,emstbxv->epkaxv", density_km, cy)
    if not jnp.iscomplexobj(c):
        cy = jnp.einsum("emstxy,ebyv->emstbxv", c, y)
        return jnp.einsum("epkmstab,emstbxv->epkaxv", density_km.real, cy)
    cy_r = jnp.einsum("emstxy,ebyv->emstbxv", c.real, y)
    cy_i = jnp.einsum("emstxy,ebyv->emstbxv", c.imag, y)
    return (jnp.einsum("epkmstab,emstbxv->epkaxv", density_km.real, cy_r)
            - jnp.einsum("epkmstab,emstbxv->epkaxv", density_km.imag, cy_i))


def _kernel_action_per_op_batched(density_km, c, y):
    """Batched ``core_(p, kappa) y_(p, kappa)`` skipping exact-zero upper-triangular blocks."""
    d_cplx, c_cplx = jnp.iscomplexobj(density_km), jnp.iscomplexobj(c)
    c_real = c.real if c_cplx else c
    acc = [None, None, None]
    for m in range(3):
        d_m, y_m = density_km[:, :, m:, m], y[:, :, m:]
        if not d_cplx:
            part = jnp.einsum("estxy,epkstayv->epkaxv", c_real[:, m],
                              jnp.einsum("epkstab,epkbyv->epkstayv", d_m, y_m))
        elif not c_cplx:
            part = jnp.einsum("estxy,epkstayv->epkaxv", c[:, m],
                              jnp.einsum("epkstab,epkbyv->epkstayv", d_m.real, y_m))
        else:
            dy_r = jnp.einsum("epkstab,epkbyv->epkstayv", d_m.real, y_m)
            dy_i = jnp.einsum("epkstab,epkbyv->epkstayv", d_m.imag, y_m)
            part = (jnp.einsum("estxy,epkstayv->epkaxv", c.real[:, m], dy_r)
                    - jnp.einsum("estxy,epkstayv->epkaxv", c.imag[:, m], dy_i))
        for j in range(3 - m):
            k = m + j
            acc[k] = part[:, :, j] if acc[k] is None else acc[k] + part[:, :, j]
    return jnp.stack(acc, axis=2)


def _envelope_weights(b_batch):
    """Square-root projector envelope ``w_env = sqrt(sum_x (b_x / ||b_x||)^2)``: ``(..., n_s)``."""
    norm = jnp.linalg.norm(b_batch, axis=-1, keepdims=True)
    return jnp.sqrt(jnp.maximum(jnp.sum((b_batch / jnp.where(norm > 0.0, norm, 1.0)) ** 2, axis=-2), 0.0))


def _b_tilde(b_batch, w_env):
    """Envelope-divided projectors ``b_x / w_env`` (0 where ``w_env == 0``)."""
    w = w_env[..., None, :]
    return jnp.where(w > 0.0, b_batch / jnp.where(w > 0.0, w, 1.0), 0.0)


def _orth_tilde_qr(tilde_phi, n_local: int):
    """CholQR2 orthonormalization of weighted rows ``tilde_phi (..., n_local, n_s)``."""
    from distrib_la import batched_chol_qr2

    tp_fin = jnp.all(jnp.isfinite(tilde_phi), axis=(-2, -1))
    alive = tp_fin & (jnp.sum(tilde_phi * tilde_phi, axis=(-2, -1)) > jnp.finfo(tilde_phi.dtype).tiny)
    tp_safe = jnp.where(alive[..., None, None], tilde_phi, 0.0)
    k = min(int(tilde_phi.shape[-1]), n_local)
    q_t = jnp.swapaxes(batched_chol_qr2(jnp.swapaxes(tp_safe, -1, -2), return_r=False), -1, -2)
    if k < n_local:
        pad = [(0, 0)] * q_t.ndim
        pad[-2] = (0, n_local - k)
        q_t = jnp.pad(q_t, pad)
    return jnp.where(tp_fin[..., None, None], jnp.where(alive[..., None, None], q_t, 0.0), jnp.nan)


def _sketch_omega(orb_ids, key, n_local: int, ns: int):
    return jax.vmap(
        lambda oid: jax.random.normal(jax.random.fold_in(key, oid), (n_local, 4 * ns), jnp.float64)
    )(orb_ids)


def _weighted_orbital_rows(u, phase_k, w, unit, *, w_env=None, real_gamma: bool = False):
    """Prepare Bloch-phased envelope-weighted orbitals ``x_w``, squared weights ``wf``, and 2D rows."""
    lead = u.shape[:-4]
    n_i, ns, n_s = int(u.shape[-3]), int(u.shape[-2]), int(u.shape[-1])
    x = u if (real_gamma or phase_k is None) else u * phase_k[..., None, :, None, :]
    if w_env is not None:
        x = x * w_env[..., None, None, None, :]
    w_pos = jnp.maximum(w, 0.0)
    scale = jnp.array([1.0, 1.0 / unit], dtype=jnp.float64)
    wf = (scale * scale)[:, None, None, None] * w_pos[None, :, None, None]
    xw = x * (scale[:, None, None, None] * jnp.sqrt(w_pos)[None, :, None, None])
    if real_gamma:
        return x, wf, jnp.swapaxes(xw, -4, -3).reshape(*lead, n_i, 2 * ns, n_s), xw.reshape(*lead, -1, n_s)
    xw_ri = jnp.stack([xw.real, xw.imag], axis=-5)
    return x, wf, jnp.moveaxis(xw_ri, -3, -5).reshape(*lead, n_i, 4 * ns, n_s), xw_ri.reshape(*lead, -1, n_s)


@lru_cache(maxsize=8)
def _local_sketch_program(n_local: int):
    def _step(phi_acc, u_ch, phase, k_ch, w_ch, id_ch, w_env, unit, key):
        _, _, rows, _ = _weighted_orbital_rows(u_ch, phase[k_ch], w_ch, unit, w_env=w_env)
        return phi_acc + jnp.einsum("blc,bcs->ls", _sketch_omega(id_ch, key, n_local, int(u_ch.shape[2])), rows)
    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _local_orth_program(n_local: int):
    return jax.jit(lambda tilde_phi: _orth_tilde_qr(tilde_phi, n_local))


@lru_cache(maxsize=4)
def _local_power_program():
    def _step(phi_acc, phi_t, u_ch, phase, k_ch, w_ch, w_env, unit):
        _, _, _, rows = _weighted_orbital_rows(u_ch, phase[k_ch], w_ch, unit, w_env=w_env)
        return phi_acc + (rows @ phi_t).T @ rows
    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=4)
def _local_project_program():
    def _step(caught, whole, phi_t, w_env, u_ch, phase, k_ch, w_ch, unit):
        x_w, wf, _, _ = _weighted_orbital_rows(u_ch, phase[k_ch], w_ch, unit, w_env=w_env)
        g_ch = x_w @ phi_t
        return caught + jnp.sum(wf * _abs2(g_ch)), whole + jnp.sum(wf * _abs2(x_w)), g_ch
    return jax.jit(_step, donate_argnums=(0, 1))


def _local_functions_batched_body(
    u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key,
    *, n_local: int, real_gamma: bool = False,
):
    """Pure traced batched local orbital compression in the envelope-weighted ``tilde_phi`` basis."""
    a_cnt, _, n_i, ns, n_s = (int(d) for d in u_batch.shape)
    w_env = _envelope_weights(b_batch)
    phase_k = (None if real_gamma
               else jnp.exp(2j * jnp.pi * jnp.einsum("kc,asc->aks", k_crys, pos_batch))[:, k_of])
    x_w, wf, rows_sk, rows_2d = _weighted_orbital_rows(
        u_batch, phase_k, w_basis, unit, w_env=w_env, real_gamma=real_gamma)
    omega = _sketch_omega(orb_ids, key, n_local, ns)
    tilde_phi = jnp.einsum("ilc,aics->als", omega[:, :, :2 * ns] if real_gamma else omega, rows_sk)

    def _power_step(_, tp):
        pt = jnp.swapaxes(_orth_tilde_qr(tp, n_local), -1, -2)
        return jnp.matmul(jnp.swapaxes(jnp.matmul(rows_2d, pt), -1, -2), rows_2d)

    tilde_phi = _orth_tilde_qr(jax.lax.fori_loop(0, 3, _power_step, tilde_phi), n_local)
    g = jnp.matmul(x_w.reshape(a_cnt, -1, n_s), jnp.swapaxes(tilde_phi, -1, -2)).reshape(
        a_cnt, 2, n_i, ns, n_local)
    caught = jnp.sum(wf * _abs2(g), axis=(1, 2, 3, 4))
    whole = jnp.sum(wf * _abs2(x_w), axis=(1, 2, 3, 4))
    left_out = jnp.where(whole <= 1.0e-30, 0.0, jnp.maximum(0.0, 1.0 - caught / jnp.maximum(whole, 1.0e-30)))
    return tilde_phi, g, left_out, w_env


@lru_cache(maxsize=16)
def _local_functions_batched_program(n_local: int, real_gamma: bool = False):
    """Fused single-chunk batched local orbital compression across ``a_batch`` atoms."""
    def _run(u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key):
        tp, g, lo, _ = _local_functions_batched_body(
            u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key,
            n_local=n_local, real_gamma=real_gamma)
        return tp, g, lo
    return jax.jit(_run)


def _stream_local_functions(values, slots, n_slots: int, phase_dev, k_of_np, w_basis_np, orb_ids_np, b_dev,
                            unit: float, key, *, n_local: int, block: int, n_s: int):
    """The same for one atom, ``block`` orbitals at a time: ``values(slots) (1, 2, block, ns, n_s)``, on the device."""
    w_env, unit_dev = _envelope_weights(b_dev), jnp.asarray(float(unit), dtype=jnp.float64)
    sketch_fn, orth_fn = _local_sketch_program(n_local), _local_orth_program(n_local)
    power_fn, proj_fn = _local_power_program(), _local_project_program()

    def _block(arr, lo: int, dtype, fill=0):
        buf, part = np.full(block, fill, dtype=dtype), arr[lo:lo + block]
        buf[:len(part)] = part
        return jnp.asarray(buf)

    def _iter_blocks():
        for lo in range(0, len(slots), block):
            yield (values(_block(slots, lo, np.int32, n_slots))[0], _block(k_of_np, lo, np.int32),
                   _block(w_basis_np, lo, np.float64), _block(orb_ids_np, lo, np.int32))

    tilde_phi = jnp.zeros((n_local, n_s), dtype=jnp.float64)
    for u_d, k_d, w_d, id_d in _iter_blocks():
        tilde_phi = sketch_fn(tilde_phi, u_d, phase_dev, k_d, w_d, id_d, w_env, unit_dev, key)
    for _ in range(3):
        phi_t = orth_fn(tilde_phi).T
        tilde_phi = jnp.zeros((n_local, n_s), dtype=jnp.float64)
        for u_d, k_d, w_d, _ in _iter_blocks():
            tilde_phi = power_fn(tilde_phi, phi_t, u_d, phase_dev, k_d, w_d, w_env, unit_dev)
    tilde_phi = orth_fn(tilde_phi)
    phi_t = tilde_phi.T
    caught, whole, g_blocks = jnp.zeros((), jnp.float64), jnp.zeros((), jnp.float64), []
    for u_d, k_d, w_d, _ in _iter_blocks():
        caught, whole, g_b = proj_fn(caught, whole, phi_t, w_env, u_d, phase_dev, k_d, w_d, unit_dev)
        g_blocks.append(g_b)
    left_out = jnp.where(whole <= 1.0e-30, 0.0, jnp.maximum(0.0, 1.0 - caught / jnp.maximum(whole, 1.0e-30)))
    return tilde_phi, jnp.concatenate(g_blocks, axis=1)[:, :len(slots)], left_out


def _density_and_factors(phi, g, w, shift, b, *, w_env=None, n_kernels: int = 3, joined: bool = True):
    """Build lower-triangular ``density_km (A, set, n_kernels, n_kernels, ns, ns, a, b)`` and ``f (A, m_dim, n_s)``.

    Not ``joined`` (one atom): in place of ``f`` its factors, local functions ``(a, n_s)`` and projector powers ``(x, n_s)``.
    """
    a_cnt, n_s = int(phi.shape[0]), int(phi.shape[-1])
    d = _pair_coefficients(shift, n_kernels)
    mixed = d[None, :, 0, :, None, None] * g[:, 0, None] + d[None, :, 1, :, None, None] * g[:, 1, None]
    rest = d[None, :, 1, :, None, None] * g[:, 0, None] + d[None, :, 2, :, None, None] * g[:, 1, None]
    g0c = jnp.conj(g[:, 0]) if jnp.iscomplexobj(g) else g[:, 0]
    g1c = jnp.conj(g[:, 1]) if jnp.iscomplexobj(g) else g[:, 1]
    density_km = _density_to_km(
        jnp.einsum("pi,eisa,enitb->epnstab", w, g0c, mixed)
        + jnp.einsum("pi,eisa,enitb->epnstab", w, g1c, rest)
    )
    b_eff = _b_tilde(b, _envelope_weights(b) if w_env is None else w_env)
    if not joined:
        return density_km, (phi[0], b_eff[0])
    return density_km, (phi[:, :, None, :] * b_eff[:, None, :, :]).reshape(a_cnt, -1, n_s)


def _lu_graded_range_basis(v, om):
    """Randomized LU-graded CholQR2 range basis ``(q_live, live_col, bad_v)`` for ``v (A, n_s, n_cols)``."""
    from distrib_la import batched_chol_qr2

    a_cnt, n_s = int(v.shape[0]), int(v.shape[1])
    k_v = int(om.shape[1])
    v_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
    v_scale = jnp.max(jnp.abs(v), axis=(-2, -1), keepdims=True)
    v_alive = v_fin & (v_scale[..., 0, 0] > jnp.finfo(v.dtype).tiny)
    v_s = jnp.where(
        v_alive[..., None, None],
        v / jnp.where(v_alive[..., None, None], v_scale, 1.0),
        0.0,
    )
    if a_cnt == 1:
        lu_f0, _, perm0 = jax.lax.linalg.lu(jnp.matmul(v_s[0], om))
        lu_f, perm = lu_f0[None], perm0[None]
    else:
        lu_f, _, perm = jax.lax.linalg.lu(jnp.matmul(v_s, om))
    lu_ok = jnp.all(jnp.isfinite(lu_f), axis=(-2, -1))
    l_mat = jnp.where(lu_ok[..., None, None], jnp.tril(lu_f, -1), 0.0) + jnp.eye(n_s, k_v, dtype=v_s.dtype)
    pl = jnp.zeros_like(l_mat).at[jnp.arange(a_cnt)[:, None], perm, :].set(l_mat)
    q_v = batched_chol_qr2(pl, return_r=False)
    r_v = jnp.matmul(jnp.swapaxes(q_v, -1, -2), v_s)
    r_row_norm = jnp.linalg.norm(r_v, axis=-1)
    r_max = jnp.max(r_row_norm, axis=-1, keepdims=True)
    col_ok = v_alive[..., None] & (r_row_norm > 1.0e-12 * jnp.maximum(r_max, jnp.finfo(r_v.dtype).tiny))
    bad_v = (
        (~v_fin) | (~lu_ok)
        | (~jnp.all(jnp.isfinite(q_v), axis=(-2, -1)))
        | (~jnp.all(jnp.isfinite(r_v), axis=(-2, -1)))
    )
    live_col = (~bad_v)[..., None] & col_ok
    return jnp.where(live_col[..., None, :], q_v, 0.0), live_col, bad_v


def _rayleigh_ritz_and_residual(q_live, small_all, live_col, bad_v, kv_test, rank: int):
    """Non-dilationary single-``eigh_local`` Rayleigh-Ritz on ``q_live`` + test-probe residual."""
    from distrib_la import eigh_local

    a_cnt, k_v = int(q_live.shape[0]), int(q_live.shape[2])
    keep = min(k_v, int(rank))
    small_all = jnp.where(
        bad_v[..., None, None, None, None], 0.0,
        0.5 * (small_all + jnp.swapaxes(small_all, -1, -2)),
    )
    size = jnp.sqrt(jnp.sum(small_all ** 2, axis=(-2, -1), keepdims=True))
    k_norm = (small_all / jnp.where(size > 0.0, size, 1.0)).reshape(a_cnt, -1, k_v, k_v)
    gram_k = jnp.sum(jnp.matmul(k_norm, k_norm), axis=1)
    # Distinct negative sentinels on decoupled inactive (~live_col) slots prevent nullspace mixing.
    sentinel = -(1.0 + jnp.arange(k_v, dtype=gram_k.dtype) / float(max(k_v, 1)))
    gram_safe = jnp.where((~live_col)[..., :, None] & jnp.eye(k_v, dtype=jnp.bool_),
                          sentinel[None, :, None], gram_k)
    if a_cnt == 1:
        ev0, u0 = eigh_local(gram_safe[0])
        ev_all, u_all = ev0[None], u0[None]
    else:
        ev_all, u_all = eigh_local(gram_safe)
    ev_k = ev_all[..., ::-1][..., :keep]
    ev_k = jnp.where((ev_k < 0.0) & jnp.isfinite(ev_k), 0.0, ev_k)
    u_k = u_all[..., ::-1][..., :keep]
    basis_out = jnp.matmul(q_live, u_k)
    kernel_out = jnp.einsum("ear,epkab,ebq->epkrq", u_k, small_all, u_k)
    if keep < int(rank):
        pad_r = int(rank) - keep
        basis_out = jnp.pad(basis_out, ((0, 0), (0, 0), (0, pad_r)))
        ev_k = jnp.pad(ev_k, ((0, 0), (0, pad_r)))
        kernel_out = jnp.pad(kernel_out, ((0, 0), (0, 0), (0, 0), (0, pad_r), (0, pad_r)))
    c_proj = jnp.matmul(jnp.swapaxes(basis_out, -1, -2)[:, None], kv_test)
    res_test = kv_test - jnp.matmul(basis_out[:, None], c_proj)
    err_den = jnp.sum(kv_test ** 2, axis=(-2, -1))
    err_num = jnp.sum(res_test ** 2, axis=(-2, -1))
    kernel_err = jnp.sqrt(jnp.max(jnp.where(
        err_den > 1.0e-30, err_num / jnp.maximum(err_den, 1.0e-30), 0.0), axis=-1))
    basis_out = jnp.where(bad_v[..., None, None], jnp.nan, basis_out)
    kernel_out = jnp.where(bad_v[..., None, None, None, None], jnp.nan, kernel_out)
    ev_out = jnp.where(bad_v[..., None], jnp.nan, ev_k)
    return basis_out, kernel_out, ev_out, jnp.where(bad_v, jnp.nan, kernel_err)


@dataclass(frozen=True)
class OwnAtoms:
    """Stacked device representation of a rank's own atoms passed to :func:`sphere_kernels`."""

    numbers: tuple                      # global atom numbers (None for padded slots)
    index: np.ndarray                   # (n_own, n_s) int32
    position: np.ndarray                # (n_own, n_s, 3) float64
    b: jax.Array                        # (n_own, 3*n_beta, n_s) float64 or complex128
    c: jax.Array                        # (n_own, 3, ns, ns, 3*n_beta, 3*n_beta) complex128
    kind: tuple = ()                    # atoms with the same number have projectors of one shape; (): all differ


@dataclass(frozen=True)
class AtomStates:
    """What a rank keeps of its own atoms to evaluate single states later."""

    own: tuple                          # global atom numbers (None: a repeat, not counted)
    g: object                           # (n_own, 2, i, spin, a) or list of (2, i, spin, a)
    fold: object                        # (n_own, a, x, r) or list of (a, x, r)
    c: object                           # (n_own, 3, spin, spin, x, y) or list
    shift: np.ndarray                   # (i,): e_ref - eps
    n_r: int
    local: object = None                # (n_own, a, n_s): the functions behind ``g``, orthonormal, of orbitals times the envelope
    envelope: object = None             # (n_own, n_s) float64: projector envelope weights (0 on padding slots)


@lru_cache(maxsize=4)
def _reduce_max_vec_program(mesh):
    axes = tuple(mesh.axis_names)
    return jax.jit(shard_map(
        lambda a: jax.lax.pmax(a[0], axes),
        mesh=mesh, in_specs=P(axes), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _reduce_sum_vec_program(mesh):
    from lxkit import ordered_psum
    axes = tuple(mesh.axis_names)
    # Tiny vector: omit donate_argnums=0 so 1-local-device zero-copy wraps never mutate caller buffers.
    return jax.jit(shard_map(
        lambda a: ordered_psum(a[0], axes),
        mesh=mesh, in_specs=P(axes), out_specs=P(), check_vma=False))


def _process_reduce_device(arr_dev: jax.Array, mesh, op: str) -> np.ndarray:
    """Reduce a small per-process device array across ``mesh`` (``'max'`` or ``'sum'``) -> host."""
    local_devs = list(mesh.local_devices)
    n_local = len(local_devs)
    if max(1, int(mesh.size) // max(1, n_local)) == 1:
        return np.asarray(arr_dev)
    if n_local == 1:
        from common.collectives import put_local_device_shards
        axes = tuple(mesh.axis_names)
        spec = P(axes, *((None,) * arr_dev.ndim))
        sharded = put_local_device_shards(
            (int(mesh.size), *arr_dev.shape), NamedSharding(mesh, spec),
            [(local_devs[0], arr_dev[None])])
        out = (_reduce_max_vec_program(mesh) if op == "max" else _reduce_sum_vec_program(mesh))(sharded)
        res = np.asarray(out.addressable_data(0))
        if not out.is_deleted():
            out.delete()
        return res
    if op == "max":
        from common.collectives import all_gather_processes
        return np.max(np.asarray(all_gather_processes(np.asarray(arr_dev))), axis=0)
    from common.collectives import psum_replicate
    return np.asarray(psum_replicate(np.ascontiguousarray(np.asarray(arr_dev)), mesh))


def largest_of_ranks(mesh):
    """The function that turns a number of every process into the largest of them."""
    return lambda x: type(x)(_process_reduce_device(jnp.asarray([float(x)]), mesh, "max")[0])


def _nonreal_b_flag(b_arr):
    """Pure traced float64 flag (1.0 if ``beta`` has significant imag part, else 0.0)."""
    nb_third = int(b_arr.shape[1]) // 3
    if not jnp.iscomplexobj(b_arr) or int(b_arr.size) == 0 or nb_third == 0:
        return jnp.asarray(0.0, dtype=jnp.float64)
    return (jnp.max(jnp.abs(b_arr[:, :nb_third].imag))
            > 1.0e-6 * jnp.max(jnp.abs(b_arr.real))).astype(jnp.float64)


def _c_imag_real_bounds(c_arr):
    """Pure traced ``(max |imag|, max |real|)`` on pre-masked ``c_arr`` (inf-safe)."""
    if not jnp.iscomplexobj(c_arr) or int(c_arr.size) == 0:
        return jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)
    return (jnp.max(jnp.where(jnp.isfinite(c_arr.imag), jnp.abs(c_arr.imag), jnp.inf)),
            jnp.max(jnp.where(jnp.isfinite(c_arr.real), jnp.abs(c_arr.real), 0.0)))


@lru_cache(maxsize=4)
def _check_nonreal_b_program():
    return jax.jit(_nonreal_b_flag)


@lru_cache(maxsize=2)
def _c_real_bounds_program():
    """Max |imag| and |real| of live atoms' ``c`` (for agreed float64 AtomStates.c downcast)."""
    return jax.jit(lambda c_all, live_mask: jnp.stack(
        _c_imag_real_bounds(jnp.where(live_mask[:, None, None, None, None, None], c_all, 0.0))))


@lru_cache(maxsize=2)
def _c_real_part_program():
    return jax.jit(lambda c_all: c_all.real)


@lru_cache(maxsize=2)
def _envelope_weights_program():
    """Fused masked projector envelope ``(n_own, n_s)`` float64 (0.0 on padded rows)."""
    return jax.jit(lambda b_all, live_mask: jnp.where(
        live_mask[:, None], jnp.asarray(_envelope_weights(b_all), dtype=jnp.float64), jnp.float64(0.0)))


@lru_cache(maxsize=4)
def _atom_orbitals_program(pad_s: int):
    """``(1, 2, len(slots), ns, n_s)`` of atom ``at`` of a group, zeros for slots behind the last one."""
    def _run(u, at, slots):
        part = jax.vmap(lambda field: field.at[at, slots].get(mode="fill", fill_value=0), in_axes=1)(u)[None]
        return jnp.pad(part, ((0, 0),) * 4 + ((0, pad_s),)) if pad_s else part
    return jax.jit(_run)


@lru_cache(maxsize=4)
def _all_orbitals_program(pad_s: int):
    return jax.jit(lambda u, slots: jnp.pad(jnp.take(u, slots, axis=2), ((0, 0),) * 4 + ((0, pad_s),)))


@lru_cache(maxsize=8)
def _scatter_slots_back_program(n_i_orig: int):
    n_orig = int(n_i_orig)

    def _run(g_can, slot_perm):
        out = jnp.zeros(
            (g_can.shape[0], g_can.shape[1], n_orig, g_can.shape[3], g_can.shape[4]),
            dtype=g_can.dtype,
        )
        return out.at[:, :, slot_perm, :, :].set(g_can)

    return jax.jit(_run)


# ---------------------------------------------------------------------------
# Fused Wyckoff sphere-kernel program (single shard_map / JIT per tier)
# ---------------------------------------------------------------------------

def _wyckoff_pad_k_tiles(mask_s, perm_s, fperm_s, k_chunk: int):
    """Pad/reshape one slot's ``(k_atom, ...)`` op tables into ``(n_tiles, kc, ...)``."""
    k_atom, n_s = int(perm_s.shape[0]), int(perm_s.shape[1])
    kc = max(1, min(int(k_chunk), k_atom))
    n_tiles = (k_atom + kc - 1) // kc
    k_pad = n_tiles * kc - k_atom
    if k_pad > 0:
        mask_s = jnp.pad(mask_s, ((0, k_pad),))
        id_p = jnp.broadcast_to(jnp.arange(n_s, dtype=jnp.int32)[None, :], (k_pad, n_s))
        perm_s = jnp.concatenate([perm_s, id_p], axis=0)
        fperm_s = jnp.concatenate([fperm_s, id_p], axis=0)
    return (mask_s.reshape(n_tiles, kc), perm_s.reshape(n_tiles, kc, n_s),
            fperm_s.reshape(n_tiles, kc, n_s), n_tiles, kc)


def _wyckoff_apply_body(
    v, density_km_own, c_safe, f_own, slot_idx, op_mask, op_perm, op_fperm, inv_n_spatial,
    *, n_local: int, k_chunk: int, per_op: bool = False,
):
    """Slot-batched BLAS-3 GEMM local sum of ``Pi_{s,a0} K_star^{(b)} Pi_{s,a0}^T V``."""
    n_sets, n_b, m_dim = int(density_km_own.shape[1]), int(c_safe.shape[4]), int(f_own.shape[1])
    n_op, n_slots = n_sets * 3, int(slot_idx.shape[0])
    n_s, n_cols = (int(v.shape[2]), int(v.shape[3])) if per_op else (int(v.shape[0]), int(v.shape[1]))
    v_flat = v.reshape(n_op, n_s, n_cols) if per_op else None

    def _slot_step(acc, item):
        slot, mask_s, perm_s, fperm_s = item
        f_b, d_b, c_b = f_own[slot], density_km_own[slot][None], c_safe[slot][None]
        m_t, p_t, fp_t, n_tiles, kc = _wyckoff_pad_k_tiles(mask_s, perm_s, fperm_s, k_chunk)
        k_offs = jnp.arange(kc, dtype=jnp.int32)[None, :]

        def _tile_step(acc_t, tile):
            m_c, p_c, fp_c = tile
            if per_op:
                v_b = jnp.take(v_flat, fp_c.T, axis=1).reshape(n_op, n_s, kc * n_cols)
                y_b = jnp.matmul(f_b[None], v_b).reshape(1, n_sets, 3, n_local, n_b, kc * n_cols)
                h_b = _kernel_action_per_op_batched(d_b, c_b, y_b)[0]
            else:
                v_2d = jnp.take(v, fp_c.T, axis=0).reshape(n_s, kc * n_cols)
                y_2d = jnp.matmul(f_b, v_2d).reshape(1, n_local, n_b, kc * n_cols)
                h_b = _kernel_action_batched(d_b, c_b, y_2d)[0]
            w_flat = jnp.matmul(f_b.T[None], h_b.reshape(n_op, m_dim, kc * n_cols)).reshape(
                n_op, n_s * kc, n_cols)
            delta = jnp.sum(
                jnp.where(m_c[None, None, :, None], jnp.take(w_flat, p_c.T * kc + k_offs, axis=1), 0.0),
                axis=2,
            )
            return acc_t + delta, None

        if n_tiles == 1:
            acc, _ = _tile_step(acc, (m_t[0], p_t[0], fp_t[0]))
        else:
            acc, _ = jax.lax.scan(_tile_step, acc, (m_t, p_t, fp_t))
        return acc, None

    init = jnp.zeros((n_op, n_s, n_cols), dtype=jnp.float64)
    if n_slots == 1:
        acc, _ = _slot_step(init, (slot_idx[0], op_mask[0], op_perm[0], op_fperm[0]))
    else:
        acc, _ = jax.lax.scan(_slot_step, init, (slot_idx, op_mask, op_perm, op_fperm))
    out = acc * inv_n_spatial
    return out.reshape(n_sets, 3, n_s, n_cols) if per_op else out


def _wyckoff_rep_live_rank_body(w_r, tol):
    """Multiplet-closed live rank for one Wyckoff rep ``w_r (rank,)`` (zero loops)."""
    rank_i = int(w_r.shape[0])
    if rank_i == 0:
        return jnp.asarray(0, dtype=jnp.int32)
    w_safe = jnp.where(jnp.isfinite(w_r), w_r, 0.0)
    w_max = w_safe[0]
    r0 = jnp.maximum(jnp.sum(w_safe > (tol * tol) * w_max).astype(jnp.int32), jnp.asarray(1, jnp.int32))
    if rank_i == 1:
        return jnp.where(w_max > 0.0, r0, jnp.asarray(0, dtype=jnp.int32))
    link_tail = (w_safe[1:] > 1.0e-12 * w_max) & (
        jnp.abs(w_safe[:-1] - w_safe[1:]) <= 1.0e-3 * jnp.maximum(w_safe[:-1], 1.0e-30))
    link = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), link_tail], axis=0)
    stops = (jnp.arange(rank_i, dtype=jnp.int32) >= r0) & (~link)
    r_closed = jnp.where(jnp.any(stops), jnp.argmax(stops).astype(jnp.int32), jnp.asarray(rank_i, jnp.int32))
    return jnp.where(w_max > 0.0, r_closed, jnp.asarray(0, dtype=jnp.int32))


def _wyckoff_tier_body(
    local_inputs, b_own, c_own, live_own, own_rep_idx, own_from_rep_perm,
    op_slot_idx, op_mask, op_perm, op_fperm, w, shift, n_r, inv_n_spatial, tol, rep_counts,
    *, axes, n_local: int, n_probe: int, rank: int, n_sets: int, real_gamma: bool, k_chunk: int,
    single_chunk: bool,
):
    """Single fused traced body for one Wyckoff tier (shared by ``shard_map`` and local ``jit``)."""
    local_key, probe_key = jax.random.split(jax.random.key(7), 2)
    nonreal_b_loc = _nonreal_b_flag(b_own)
    b_real = b_own.real if jnp.iscomplexobj(b_own) else b_own

    if single_chunk:
        u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, unit = local_inputs
        pad_s = int(pos_own.shape[-2]) - int(u_batch.shape[-1])
        if pad_s > 0:
            u_batch = jnp.pad(u_batch, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
        tp_own, g_own, lo_own, w_env = _local_functions_batched_body(
            u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, b_real, unit, local_key,
            n_local=n_local, real_gamma=real_gamma)
    else:
        tp_own, g_own, lo_own = local_inputs
        w_env = None

    density_km, f_raw = _density_and_factors(
        tp_own, g_own, w, shift, b_real, w_env=w_env)
    density_km_own = jnp.where(live_own[:, None, None, None, None, None, None, None], density_km, 0.0)
    f_own = jnp.where(live_own[:, None, None], f_raw, 0.0)
    c_safe = jnp.where(live_own[:, None, None, None, None, None], c_own, 0.0)

    n_own, n_b, n_s = int(b_real.shape[0]), int(b_real.shape[1]), int(b_real.shape[2])
    n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, int(n_sets)))))
    n_cols = int(n_sets) * 3 * n_pow
    k_v = min(n_s, n_cols)
    all_probes = jax.random.normal(probe_key, (n_s, n_pow + _PROBE_TEST), jnp.float64)
    probe_vec, v_test = all_probes[:, :n_pow], all_probes[:, n_pow:]
    om = jax.random.normal(jax.random.fold_in(probe_key, 1), (n_cols, k_v), jnp.float64)

    if axes is not None:
        from lxkit import ordered_psum
        _all_sum = lambda x: ordered_psum(x, axes)
    else:
        _all_sum = lambda x: x

    def _rep_step(_, rep_tables):
        sl_idx, m_rep, p_rep, fp_rep = rep_tables
        v0 = _all_sum(_wyckoff_apply_body(
            probe_vec, density_km_own, c_safe, f_own, sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk, per_op=False))
        q0 = jnp.swapaxes(_orth_tilde_qr(jnp.swapaxes(v0, -1, -2), n_pow), -1, -2).reshape(
            n_sets, 3, n_s, n_pow)
        v1 = _all_sum(_wyckoff_apply_body(
            q0, density_km_own, c_safe, f_own, sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk, per_op=True))
        size = jnp.sqrt(jnp.sum(v1 ** 2, axis=(2, 3), keepdims=True))
        v_w = jnp.moveaxis(v1 / jnp.where(size > 0.0, size, 1.0), 2, 0).reshape(1, n_s, -1)
        q_live_b, live_col_b, bad_v_b = _lu_graded_range_basis(v_w, om)
        kv_all = _all_sum(_wyckoff_apply_body(
            jnp.concatenate([q_live_b[0], v_test], axis=1),
            density_km_own, c_safe, f_own, sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk, per_op=False))
        small_all = jnp.einsum(
            "esr,epkst->epkrt", q_live_b, kv_all[:, :, :k_v].reshape(1, n_sets, 3, n_s, k_v),
        ) / (n_r ** 2)
        b_rep, k_rep, ev_rep, ke_rep = _rayleigh_ritz_and_residual(
            q_live_b, small_all, live_col_b, bad_v_b, kv_all[None, :, :, k_v:], rank)
        return None, (b_rep[0], k_rep[0], ev_rep[0], ke_rep[0])

    if int(op_slot_idx.shape[0]) == 1:
        _, (b0, k0, w0, ke0) = _rep_step(None, (op_slot_idx[0], op_mask[0], op_perm[0], op_fperm[0]))
        b_reps, k_reps, w_reps, ke_reps = b0[None], k0[None], w0[None], ke0[None]
    else:
        _, (b_reps, k_reps, w_reps, ke_reps) = jax.lax.scan(
            _rep_step, None, (op_slot_idx, op_mask, op_perm, op_fperm))

    lo_fin = jnp.all(jnp.where(live_own, jnp.isfinite(lo_own), True))
    lo_safe = jnp.where(live_own & jnp.isfinite(lo_own), lo_own, 0.0)
    lo_loc = jnp.max(lo_safe) if int(lo_safe.size) > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    reps_fin = (jnp.all(jnp.isfinite(b_reps)) & jnp.all(jnp.isfinite(k_reps))
                & jnp.all(jnp.isfinite(w_reps)) & jnp.all(jnp.isfinite(ke_reps)))
    not_fin = (~(lo_fin & reps_fin)).astype(jnp.float64)
    c_im_loc, c_re_loc = _c_imag_real_bounds(c_safe)
    c_real_own = c_own.real if jnp.iscomplexobj(c_own) else c_own

    if axes is not None:
        is_root = jnp.asarray(True)
        for ax in axes:
            is_root = is_root & (jax.lax.axis_index(ax) == 0)
        b_reps, k_reps, w_reps, ke_reps = jax.lax.psum(
            jax.tree.map(lambda a: jnp.where(is_root, a, jnp.zeros_like(a)),
                         (b_reps, k_reps, w_reps, ke_reps)),
            axes,
        )  # exact-reduce: root-rank broadcast (single nonzero owner)
        red = jax.lax.pmax(jnp.stack([nonreal_b_loc, not_fin, lo_loc, c_im_loc, c_re_loc]), axes)
        nonreal_b, any_nonfinite, lo_max, c_im_max, c_re_max = red[0], red[1], red[2], red[3], red[4]
    else:
        nonreal_b, any_nonfinite, lo_max, c_im_max, c_re_max = (
            nonreal_b_loc, not_fin, lo_loc, c_im_loc, c_re_loc)

    # Close degenerate multiplets per Wyckoff rep so span(B_full[a0]) is strictly G_{a0}-invariant.
    rep_live_ranks = jax.vmap(lambda wr: _wyckoff_rep_live_rank_body(wr, tol))(w_reps)
    need_f = jnp.maximum(jnp.max(rep_live_ranks), jnp.asarray(1, dtype=jnp.int32)).astype(jnp.float64)
    ke_safe = jnp.where(jnp.isfinite(ke_reps), ke_reps, 0.0)
    k_err_f = jnp.max(ke_safe) if int(ke_safe.size) > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    stats_vec = jnp.stack([nonreal_b, any_nonfinite, lo_max, need_f, k_err_f, c_im_max, c_re_max])

    b_mask = ((jnp.arange(n_s, dtype=jnp.int32)[None, :, None] < rep_counts[:, None, None])
              & (jnp.arange(int(rank), dtype=jnp.int32)[None, None, :] < rep_live_ranks[:, None, None]))
    b_reps_clean = jnp.where(b_mask, b_reps, 0.0)
    r_m = jnp.arange(int(rank), dtype=jnp.int32)[None, :] < rep_live_ranks[:, None]
    k_reps_clean = jnp.where(r_m[:, None, None, :, None] & r_m[:, None, None, None, :], k_reps, 0.0)
    basis_own = jax.vmap(lambda ri, pm, lv: jnp.where(lv, b_reps_clean[ri, pm, :], 0.0))(
        own_rep_idx, own_from_rep_perm, live_own)
    fold_own_full = jnp.matmul(f_own, basis_own).reshape(n_own, int(n_local), n_b, int(rank))
    return b_reps_clean, k_reps_clean, stats_vec, fold_own_full, g_own, c_real_own


def _make_wyckoff_tier_fn(axes, n_local: int, n_probe: int, rank: int, n_sets: int,
                          real_gamma: bool, k_chunk: int, single_chunk: bool):
    kw = dict(axes=axes, n_local=n_local, n_probe=n_probe, rank=rank, n_sets=n_sets,
              real_gamma=real_gamma, k_chunk=k_chunk, single_chunk=single_chunk)
    if single_chunk:
        def _run_sc(u_batch, pos_own, b_own, c_own, live_own, ri, rp, sl, mk, pm, fp,
                    kc, ko, wb, oi, w, sh, nr, un, ins, tol, rc):
            return _wyckoff_tier_body(
                (u_batch, pos_own, kc, ko, wb, oi, un),
                b_own, c_own, live_own, ri, rp, sl, mk, pm, fp, w, sh, nr, ins, tol, rc, **kw)
        return _run_sc
    return lambda tp_own, g_own, lo_own, *rest: _wyckoff_tier_body((tp_own, g_own, lo_own), *rest, **kw)


@lru_cache(maxsize=16)
def _wyckoff_tier_local_program(
    n_local: int, n_probe: int, rank: int, n_sets: int,
    real_gamma: bool, k_chunk: int, single_chunk: bool,
):
    """Single-JIT fused Wyckoff sphere-kernel program for single-rank runs (``ranks == 1``)."""
    return jax.jit(_make_wyckoff_tier_fn(
        None, n_local, n_probe, rank, n_sets, real_gamma, k_chunk, single_chunk))


@lru_cache(maxsize=16)
def _wyckoff_tier_shard_program(
    mesh, n_local: int, n_probe: int, rank: int, n_sets: int,
    real_gamma: bool, k_chunk: int, single_chunk: bool,
):
    """Single-``shard_map`` fused Wyckoff sphere-kernel program across all ranks of ``mesh``."""
    axes = tuple(mesh.axis_names)
    px = lambda nd: P(axes, *((None,) * (nd - 1)))
    out_specs = (P(), P(), P(), px(4), px(5), px(6))
    in_specs = (
        (px(5), px(3), px(3), px(6), px(1), px(1), px(2), px(2), px(3), px(4), px(4), *(P(),) * 11)
        if single_chunk else
        (px(3), px(5), px(1), px(3), px(6), px(1), px(1), px(2), px(2), px(3), px(4), px(4), *(P(),) * 6)
    )
    fn = _make_wyckoff_tier_fn(axes, n_local, n_probe, rank, n_sets, real_gamma, k_chunk, single_chunk)
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))


def _wyckoff_shard_arg(arr, mesh, *, dummy_fill: str = "zero"):
    """Wrap one process-local array along leading mesh axes (zero-copy when 1 local device/rank)."""
    from common.collectives import put_local_device_shards

    local_devs = list(mesh.local_devices)
    axes = tuple(mesh.axis_names)
    sharding = NamedSharding(mesh, P(axes, *((None,) * (arr.ndim - 1))))
    glob_shape = (int(mesh.size) * int(arr.shape[0]), *arr.shape[1:])
    if len(local_devs) == 1:
        return put_local_device_shards(glob_shape, sharding, [(local_devs[0], arr)])
    dummy_np = (np.broadcast_to(np.arange(int(arr.shape[-1]), dtype=np.int32), arr.shape).copy()
                if dummy_fill == "id_perm" else np.zeros(arr.shape, dtype=np.dtype(arr.dtype)))
    shards = [(local_devs[0], arr)] + [(d, dummy_np) for d in local_devs[1:]]
    return put_local_device_shards(glob_shape, sharding, shards)


def _wyckoff_rep_arg(arr_np, mesh):
    """Place a replicated host array/scalar on ``mesh`` without a collective."""
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr_np), NamedSharding(mesh, P()))


# ---------------------------------------------------------------------------
# Shared sphere_kernels staging, gate checks, and tier drivers
# ---------------------------------------------------------------------------

def _raise_nonreal_projectors():
    raise ValueError(
        "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
        "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
        "report the pseudopotential.")


def _raise_nonfinite_kernel():
    raise ValueError(
        "GATE w_band_tail_orbitals: got: non-finite eigenvalue, basis, or kernel in "
        "sphere_kernels; want: finite per-atom nonlocal kernels; why: a local eigh "
        "or range-finder step failed numerically; fix: check pseudopotentials and "
        "WFN occupations, or set w_band_tail = false.")


def _check_tier_saturation(converged: bool, need: int, max_rank: int, k_err: float,
                           left_out: float, tol: float):
    if not converged and (need >= max_rank or k_err > 10.0 * tol):
        raise ValueError(
            f"GATE w_band_tail_orbitals: got: nonlocal sphere kernel rank saturated at "
            f"need={need}/{max_rank} (probe residual {k_err:.2e}, orbital weight left out "
            f"{left_out:.2e}); want: rank strictly below {max_rank} and probe residual <= "
            f"{10.0 * tol:g}; why: the fixed per-atom basis cap is too small to represent "
            "the nonlocal kernels accurately; fix: add a larger number to "
            "band_tail_moments._COLUMNS (_SIZES for a wedge of k points) or set w_band_tail = false.")


class _OwnValues:
    """The values of the orbitals on the own atoms, on the device for one group of atoms at a time.

    ``u (n_own, 2, slots, ns, n_s)`` is an array, or a :class:`gw.band_tail_orbitals.AtomValues`, which evaluates a
    group when it is asked for.  ``slots``: the places of the orbitals in canonical order.
    """

    def __init__(self, u, slots, n_s: int):
        self.u, self.slots, self.pad_s = u, slots, int(n_s) - int(u.shape[4])
        self.n_own = self.n_group = int(u.shape[0])
        self._held = None

    def group(self, lo: int, hi: int) -> jax.Array:
        """The values of the own atoms ``lo .. hi``; kept until another group or nothing is wanted.  Collective."""
        if self._held is None or self._held[0] != (lo, hi):
            self._held = None                           # this group leaves before the next one comes
            read = getattr(self.u, "read", None)
            self._held = (lo, hi), (read(lo, hi) if read is not None else
                                    jnp.asarray(self.u if (lo, hi) == (0, self.n_own) else self.u[lo:hi]))
        return self._held[1]

    def atoms(self, which):
        """``(own atom, values(slots))`` for ascending own atoms.  All ranks must want atoms of the same groups."""
        for lo, hi, skip in _equal_chunks(self.n_own, self.n_group):
            for a in (int(i) for i in which if lo + skip <= i < hi):
                yield a, partial(self._orbitals, lo, hi, jnp.asarray(a - lo, dtype=jnp.int32))
        if self._held is not None and self._held[0][0] > 0:
            self._held = None                           # the next pass starts with the first group again

    def _orbitals(self, lo: int, hi: int, at, slots) -> jax.Array:
        return _atom_orbitals_program(self.pad_s)(self.group(lo, hi), at, slots)

    def whole(self) -> jax.Array:
        """All of them in canonical order, for cells where they are small."""
        u = self.group(0, self.n_own)
        in_order = self.pad_s == 0 and np.array_equal(self.slots, np.arange(int(u.shape[2])))
        return u if in_order else _all_orbitals_program(self.pad_s)(u, jnp.asarray(self.slots))

    def close(self) -> None:
        """Free the group, and what its reader keeps for further ones."""
        self._held = None
        if hasattr(self.u, "close"):
            self.u.close()


def _atoms_per_group(ctx, n_local: int) -> int:
    """How many own atoms have their orbital values on the device at once, alike on all ranks.

    The free memory before the first group (agreed between the ranks, in whole GiB) holds a group, ``n_local`` local
    functions of all own atoms and the work on one atom.  Groups of equal size keep the compiled shapes the same, and
    a slightly different room gives the same groups.
    """
    from runtime.tiles import tile_units
    if ctx.room is None:
        return ctx.n_own
    kept = ctx.n_own * n_local * (8.0 * ctx.n_s + ctx.elem_bytes * 2 * ctx.n_i * ctx.ns)
    return tile_units(ctx.elem_bytes * 2 * ctx.n_slots * ctx.ns * ctx.n_s, ctx.n_own,
                      cap_bytes=int(0.9 * ctx.room - kept - 1.5 * ctx.dev_cap), balanced=True)


def _local_functions_of(ctx, atoms, n_local: int) -> list:
    """``[(local functions, g, weight left out)]`` of these own atoms, one after the other."""
    key, unit = jax.random.split(jax.random.key(7), 2)[0], jnp.asarray(float(ctx.unit), jnp.float64)
    b = ctx.b_all_dev.real if jnp.iscomplexobj(ctx.b_all_dev) else ctx.b_all_dev
    pos, k_crys = jnp.asarray(ctx.pos_padded_np), jnp.asarray(ctx.k_crys_np, jnp.float64)
    slots, k_of = jnp.asarray(ctx.slots), jnp.asarray(ctx.k_of_np, jnp.int32)
    w_basis, orb_ids = jnp.asarray(ctx.w_basis, jnp.float64), jnp.asarray(ctx.orb_ids, jnp.int32)
    made = []
    for a, values in ctx.values.atoms(atoms):
        if ctx.single_chunk:
            made.append(tuple(x[0] for x in _local_functions_batched_program(n_local, ctx.real_gamma)(
                values(slots), pos[a:a + 1], k_crys, k_of, w_basis, orb_ids, b[a:a + 1], unit, key)))
        else:
            made.append(_stream_local_functions(
                values, ctx.slots, ctx.n_slots, jnp.exp(2j * jnp.pi * (k_crys @ pos[a].T)), ctx.k_of_np, ctx.w_basis,
                ctx.orb_ids, b[a], float(ctx.unit), key, n_local=n_local, block=ctx.block, n_s=ctx.n_s))
        jax.block_until_ready(made[-1])                 # nothing pending may hold a group when the next one comes
    return made


def _build_wyckoff_op_tables(orbits, sym_spheres, numbers, n_atoms: int, n_s: int):
    """Build host per-rep slot & op permutation tables for the fused Wyckoff kernel."""
    reps = tuple(int(a0) for a0 in orbits.reps)
    n_reps, n_own = len(reps), len(numbers)
    rep_idx_map = {a0: ri for ri, a0 in enumerate(reps)}
    n_at_orb = max(int(n_atoms), int(orbits.inv_atom_map.shape[1]))
    k_atom = max(1, max(
        int(np.bincount(orbits.inv_atom_map[:, a0], minlength=n_at_orb).max(initial=0)) for a0 in reps))
    max_slots = max(1, min(n_own, max(int(np.sum(orbits.rep_of_atom == a0)) for a0 in reps)))
    atom_to_slot = {int(a): sl for sl, a in enumerate(numbers) if a is not None}
    id_perm = np.arange(n_s, dtype=np.int32)
    op_slot_idx = np.zeros((n_reps, max_slots), dtype=np.int32)
    op_mask = np.zeros((n_reps, max_slots, k_atom), dtype=bool)
    op_perm = np.broadcast_to(id_perm[None, None, None, :], (n_reps, max_slots, k_atom, n_s)).copy()
    op_fperm = np.broadcast_to(id_perm[None, None, None, :], (n_reps, max_slots, k_atom, n_s)).copy()
    for ri, a0 in enumerate(reps):
        inv_col = orbits.inv_atom_map[:, a0]
        slot_pos = 0
        for b_src, sl in atom_to_slot.items():
            ops_b = np.flatnonzero(inv_col == b_src)
            if ops_b.size == 0:
                continue
            m_b = int(ops_b.size)
            op_slot_idx[ri, slot_pos] = sl
            op_mask[ri, slot_pos, :m_b] = True
            op_perm[ri, slot_pos, :m_b, :] = sym_spheres.perm[ops_b, a0, :]
            op_fperm[ri, slot_pos, :m_b, :] = sym_spheres.forward_perm[ops_b, b_src, :]
            slot_pos += 1
    own_rep_idx = np.zeros(n_own, dtype=np.int32)
    own_from_rep_perm = np.broadcast_to(id_perm[None, :], (n_own, n_s)).copy()
    for sl, a in enumerate(numbers):
        if a is not None:
            a_i = int(a)
            own_rep_idx[sl] = rep_idx_map[int(orbits.rep_of_atom[a_i])]
            own_from_rep_perm[sl] = sym_spheres.perm[int(orbits.op_from_rep[a_i]), a_i, :]
    rep_counts = np.array([int(sym_spheres.counts[a0]) for a0 in reps], dtype=np.int32)
    return (rep_idx_map, k_atom, op_slot_idx, op_mask, op_perm, op_fperm,
            own_rep_idx, own_from_rep_perm, rep_counts)


def _run_sphere_tiers(step_fn, tol: float, orbital_tol: float | None = None):
    """Run ``_SIZES`` tiers until convergence; enforce non-finite & rank-saturation gates."""
    orb_tol = float(tol if orbital_tol is None else orbital_tol)
    converged, need, left_out, k_err, payload, chosen_rank = False, 1, 0.0, 0.0, None, int(_SIZES[-1][2])
    for sizes in _SIZES:
        chosen_rank = int(sizes[2])
        payload, any_nonfinite, need, left_out, k_err = step_fn(sizes)
        if any_nonfinite:
            _raise_nonfinite_kernel()
        if left_out <= orb_tol and need < chosen_rank and k_err <= 10.0 * tol:
            converged = True
            break
    _check_tier_saturation(converged, need, chosen_rank, k_err, left_out, tol)
    return payload, min(-(-max(need, 1) // 8) * 8, chosen_rank), chosen_rank, left_out


def _sphere_kernels_wyckoff(ctx, sym_spheres, orbits):
    from runtime.tiles import TILE_BYTES, tile_units

    n_spatial, n_sets = int(orbits.n_spatial), int(ctx.weights.shape[0])
    (rep_idx_map, k_atom, op_slot_idx_np, op_mask_np, op_perm_np, op_fperm_np,
     own_rep_idx_np, own_from_rep_perm_np, rep_counts_np) = _build_wyckoff_op_tables(
        orbits, sym_spheres, ctx.numbers, ctx.n_atoms, ctx.n_s)
    ranks_w = (max(1, int(ctx.mesh.size) // max(1, len(list(ctx.mesh.local_devices))))
               if ctx.mesh is not None else 1)
    fuse_local = ctx.n_own * 16.0 * 6 * ctx.n_i * ctx.ns * ctx.n_s <= ctx.dev_cap

    shard = (lambda x, fill="zero": _wyckoff_shard_arg(x, ctx.mesh, dummy_fill=fill)) if ranks_w > 1 else (
        lambda x, fill="zero": x)
    rep = (lambda x: _wyckoff_rep_arg(x, ctx.mesh)) if ranks_w > 1 else (
        lambda x: np.ascontiguousarray(x) if np.ndim(x) > 0 else np.asarray(x))

    u_arg = shard(ctx.values.whole()) if fuse_local else None

    shared_own_args = (
        shard(ctx.b_all_dev), shard(ctx.c_all_dev), shard(np.ascontiguousarray(ctx.live_own, bool)),
        shard(own_rep_idx_np), shard(own_from_rep_perm_np, "id_perm"),
        shard(op_slot_idx_np), shard(op_mask_np), shard(op_perm_np, "id_perm"), shard(op_fperm_np, "id_perm"),
    )
    tail_rep_args = (
        rep(np.asarray(ctx.weights, np.float64)), rep(np.asarray(ctx.shift, np.float64)),
        rep(np.asarray(float(ctx.n_r), np.float64)), rep(np.asarray(1.0 / float(n_spatial), np.float64)),
        rep(np.asarray(float(ctx.tol), np.float64)), rep(rep_counts_np),
    )
    if fuse_local:
        pos_arg = shard(np.ascontiguousarray(ctx.pos_padded_np, np.float64))
        local_rep_args = (
            rep(ctx.k_crys_np), rep(ctx.k_of_np), rep(ctx.w_basis), rep(ctx.orb_ids),
            *tail_rep_args[:3], rep(np.asarray(float(ctx.unit), np.float64)), *tail_rep_args[3:],
        )

    def _step(sizes):
        n_local, n_probe, rank = (int(v) for v in sizes)
        n_pow = max(n_probe, math.ceil((rank + 48) / (3 * max(1, n_sets))))
        n_cols_r = n_sets * 3 * n_pow
        m_dim = n_local * ctx.n_b_tot
        bytes_per_k = max(
            8.0 * (min(ctx.n_s, n_cols_r) + _PROBE_TEST) * (
                ctx.n_s * (1 + n_sets * 3) + m_dim * (1 + n_sets * 3 + 6 * ctx.ns * ctx.ns)),
            8.0 * n_cols_r * (2 * ctx.n_s + m_dim * (2 + 4 * ctx.ns * ctx.ns)),
        )
        k_chunk = max(1, tile_units(bytes_per_k, k_atom, cap_bytes=TILE_BYTES, balanced=True))
        tier_fn = (
            _wyckoff_tier_shard_program(ctx.mesh, n_local, n_probe, rank, n_sets, ctx.real_gamma, k_chunk, fuse_local)
            if ranks_w > 1 else
            _wyckoff_tier_local_program(n_local, n_probe, rank, n_sets, ctx.real_gamma, k_chunk, fuse_local)
        )
        if fuse_local:
            outs = tier_fn(u_arg, pos_arg, *shared_own_args, *local_rep_args)
        else:
            ctx.values.n_group = _atoms_per_group(ctx, n_local)
            tp_d, g_pre_d, lo_d = (jnp.stack(x) for x in zip(*_local_functions_of(ctx, range(ctx.n_own), n_local)))
            outs = tier_fn(shard(tp_d), shard(g_pre_d), shard(lo_d), *shared_own_args, *tail_rep_args)
        locs = tuple(x.addressable_data(0) for x in outs) if ranks_w > 1 else outs
        b_loc, k_loc, st_loc, f_loc, g_loc, cr_loc = locs
        st = np.asarray(st_loc)
        if bool(st[0] > 0.5):
            _raise_nonreal_projectors()
        return ((b_loc, k_loc, f_loc, g_loc, outs[4], cr_loc, float(st[5]), float(st[6])),
                bool(st[1] > 0.5), int(round(float(st[3]))), float(st[2]), float(st[4]))

    (b_reps_loc, k_reps_loc, fold_own_loc, g_own_loc, g_owner, c_real_loc, c_im_max, c_re_max), r, max_rank, left_out = (
        _run_sphere_tiers(_step, ctx.tol, ctx.orbital_tol))

    b_reps_np, k_reps_np = jax.device_get((b_reps_loc, k_reps_loc))
    b_cut = np.asarray(b_reps_np[:, :, :r], np.float64)
    k_cut = np.asarray(k_reps_np[:, :, :, :r, :r], np.float64)
    basis_all = np.empty((ctx.n_atoms, ctx.n_s, r), dtype=np.float64)
    kernels_all = np.empty((n_sets, 3, ctx.n_atoms, r, r), dtype=np.float64)
    for a in range(ctx.n_atoms):
        ri = rep_idx_map[int(orbits.rep_of_atom[a])]
        basis_all[a] = b_cut[ri, sym_spheres.perm[int(orbits.op_from_rep[a]), a, :], :]
        kernels_all[:, :, a] = k_cut[ri]

    c_is_real = (not jnp.iscomplexobj(ctx.c_all_dev)) or (np.isfinite(c_im_max) and c_im_max <= 1.0e-12 * c_re_max)
    idx_g, pos_g = (ctx.gathered_index_pos if ctx.gathered_index_pos is not None else
                    (np.asarray(sym_spheres.index, np.int32), np.asarray(sym_spheres.position, np.float64)))
    return (jnp.asarray(basis_all) if ctx.gather_device is not None else basis_all,
            jnp.asarray(kernels_all) if ctx.gather_device is not None else kernels_all,
            idx_g, pos_g, fold_own_loc if r == max_rank else fold_own_loc[:, :, :, :r],
            g_own_loc, g_owner, c_real_loc if c_is_real else ctx.c_all_dev, left_out, None, None)


#: Random sums of the orbitals on a sphere: more than the functions that the orbitals need there.
_SUMS = 640
#: Columns that span the kernels of an atom, tried in turn.
_COLUMNS = (384, 768, 1536)


class LocalOrbitals(NamedTuple):
    """The orbitals on the spheres of this process as sums of few functions, :class:`LocalFunctions`."""

    functions: jax.Array                # (own atom, l, s), orthonormal, of orbitals times the envelope of the projectors
    g: jax.Array                        # (own atom, 2, orbital, spin, l): psi and (H - eps) psi
    left_out: float                     # the largest share of the weight that they do not hold


def _basis_weights(weights, k_of, band_of) -> tuple:
    """Weight of every orbital in the choice of the functions, the largest of all sets, and its number."""
    abs_w, tiny = np.abs(weights), np.finfo(np.float64).tiny       # math.fsum: the same sum for any number of ranks
    share = np.max(abs_w / np.array([[max(math.fsum(row), tiny)] for row in abs_w]), axis=0)
    if band_of is None:
        return share, np.arange(len(share), dtype=np.int32)
    band = np.asarray(band_of, dtype=np.int64)
    number = np.asarray(k_of, dtype=np.int64) * (int(band.max(initial=0)) + 1) + band
    return np.where(band >= 0, share, 0.0), np.where(band >= 0, number, 0).astype(np.int32)


@lru_cache(maxsize=4)
def _part_on_spheres_program(real: bool, project: bool):
    """One part of the orbitals: added to the random sums, or (``project``) their components along the functions."""
    def phase(pos, k_crys, k_of):
        return None if real else jnp.exp(2j * jnp.pi * jnp.einsum("kc,sc->ks", k_crys, pos))[k_of]

    def add(sums, u, env, pos, k_crys, k_of, weight, number, unit, key):
        omega = _sketch_omega(number, key, int(sums.shape[1]), int(u.shape[3]))
        omega = omega[:, :, :2 * int(u.shape[3])] if real else omega

        def one(args):
            total, u, env, pos = args
            rows = _weighted_orbital_rows(u, phase(pos, k_crys, k_of), weight, unit, w_env=env, real_gamma=real)[2]
            return total + jnp.einsum("ilc,ics->ls", omega, rows)
        return jax.lax.map(one, (sums, u, env, pos))

    def along(g, whole, u, functions, env, pos, k_crys, k_of, weight, unit, place):
        def one(args):
            u, functions, env, pos = args
            x, w, _, _ = _weighted_orbital_rows(u, phase(pos, k_crys, k_of), weight, unit, w_env=env, real_gamma=real)
            return x @ functions.T, jnp.sum(w * _abs2(x))
        part, size = jax.lax.map(one, (u, functions, env, pos))
        return g.at[:, :, place].set(part, mode="drop"), whole + size
    return jax.jit(along, donate_argnums=(0, 1)) if project else jax.jit(add, donate_argnums=(0,))


@jax.jit
def _by_weight(g, weight, unit):
    """The functions of every atom in the order of their weight in the orbitals: ``(weights, rotation)``."""
    from distrib_la import eigh_local

    def one(g):
        x = g * (jnp.array([1.0, 1.0 / unit])[:, None, None, None] * jnp.sqrt(jnp.maximum(weight, 0.0))[None, :, None, None])
        x = x.reshape(-1, x.shape[-1])
        ev, v = eigh_local((jnp.conj(x.T) @ x).real)
        return ev[::-1], v[:, ::-1]
    return jax.lax.map(one, g)


class LocalFunctions:
    """The few functions that span all orbitals on a sphere, for the atoms of this process, from two passes over the orbitals.

    The orbitals come in parts ``u = [psi, (H - eps) psi]`` ``(own atom, 2, orbital, spin, s)`` and are not kept.
    :meth:`sketch` adds them up with random factors, and the sums span what the orbitals do; :meth:`project` takes the
    components of the orbitals along them; :meth:`finish` leaves the functions with the most weight.  ``slots``: the places
    of the orbitals of a part among all, -1 for none.
    """

    def __init__(self, atoms: "OwnAtoms", k_crys, k_of, weights, band_of, *, unit: float):
        self.weight, self.number = _basis_weights(np.asarray(weights, float), k_of, band_of)
        self.k_of, self.k_crys = np.asarray(k_of, np.int32), jnp.asarray(k_crys, jnp.float64)
        self.live = np.array([a is not None for a in atoms.numbers], dtype=bool)
        self.where = _envelope_weights(jnp.asarray(atoms.b).real), jnp.asarray(atoms.position, jnp.float64)
        self.unit, self.key = jnp.asarray(float(unit)), jax.random.split(jax.random.key(7), 2)[0]
        self.sums = self.functions = self.g = self.whole = None

    def _of(self, slots) -> tuple:
        at = np.asarray(slots).reshape(-1)
        return [np.where(at >= 0, a[np.maximum(at, 0)], 0).astype(a.dtype) for a in (self.k_of, self.weight, self.number)], at

    def sketch(self, u, slots) -> None:
        if self.sums is None:
            self.sums = jnp.zeros((u.shape[0], _SUMS, u.shape[4]))
        of, _ = self._of(slots)
        self.sums = jax.block_until_ready(_part_on_spheres_program(not jnp.iscomplexobj(u), False)(  # the parts must not pile up
            self.sums, u, *self.where, self.k_crys, *of, self.unit, self.key))

    def project(self, u, slots) -> None:
        if self.functions is None:
            self.functions = _orthonormal_functions(self.sums)
            self.sums, self.whole = None, jnp.zeros(u.shape[0])
            self.g = jnp.zeros((*u.shape[:2], len(self.k_of), u.shape[3], _SUMS), u.dtype)
        (k_of, weight, _), at = self._of(slots)
        self.g, self.whole = jax.block_until_ready(_part_on_spheres_program(not jnp.iscomplexobj(u), True)(
            self.g, self.whole, u, self.functions, *self.where, self.k_crys, k_of, weight, self.unit,
            np.where(at >= 0, at, len(self.k_of) + np.arange(len(at)))))

    def finish(self, tol: float, agree) -> LocalOrbitals:
        """``agree``: the largest value of all ranks."""
        held, rotation = _by_weight(self.g, jnp.asarray(self.weight), self.unit)
        whole = np.where(self.live, np.asarray(self.whole), 0.0)
        left = np.maximum(1.0 - np.cumsum(np.asarray(held), axis=1) / np.maximum(whole, 1.0e-30)[:, None], 0.0)
        left = np.where((whole > 1.0e-30)[:, None], left, 0.0)
        if agree(float(not np.isfinite(left).all())) > 0.5:
            _raise_nonfinite_kernel()
        n = int(np.count_nonzero(left.max(axis=0, initial=0.0) > tol)) + 1
        n = min(_SUMS, -(-int(agree(n)) // 16) * 16)
        rotation = rotation[:, :, :n]
        return LocalOrbitals(jnp.einsum("alm,als->ams", rotation, self.functions),
                             jnp.einsum("aucpl,alm->aucpm", self.g, rotation), agree(float(left[:, n - 1].max(initial=0.0))))


@jax.jit
def _orthonormal_functions(sums):
    """The functions of :func:`_orthonormal_range` for ``sums (atom, function, point)``, one atom after another."""
    return jax.lax.map(lambda y: _orthonormal_range(y.T).T, sums)


def _orthonormal_range(y):
    """Orthonormal functions that hold the columns of ``y`` ``(n_s, n)``, zeros behind them if there are fewer points.

    Not through ``y^T y``: it squares the sizes, so that all below 3e-7 of the largest is lost in its rounding.  The third
    moment of oxygen has that much, and the slope of the RPA energy in it: 0.01 eV/A in 184 atoms.
    """
    q = jnp.linalg.qr(y)[0]
    return jnp.pad(q, ((0, 0), (0, y.shape[1] - q.shape[1])))


@lru_cache(maxsize=8)
def _atom_kernels_program(n_columns: int, n_kernels: int = 3, keep_long: bool = False):
    """``K_kappa`` of one atom in a basis of its own: a dict of what :func:`sphere_kernels` returns, at ``place`` of ``held``.

    ``(held, place, i, tilde, g, b, c, w, shift, n_r[, position]) -> held`` for the own atom ``i``; ``held`` None gives its shapes.

    ``K = f^T core f`` with the products ``f`` of local functions and projector powers, made for some projectors at a
    time: all of them would take 5 GB for 320 functions, 52 projector powers and 40,000 points.  ``n_columns`` random
    functions, each under its own random mixture of all kernels, span the range of them together.  With functions for
    each kernel by itself that of the occupied states lacks some as soon as a second set takes half of them.  The
    eigenvectors of the sum of the squares, each kernel with its own scale, order it.  ``weight``: the eigenvalues;
    ``error``: what random functions lose, the worst kernel.  ``n_kernels``: 3, or 4 for five moments.
    ``keep_long``: the basis contains :func:`long_waves` (concatenated FIRST before QR and preserved even when
    kernel rank ``<= N_LONG``).
    """
    from distrib_la import eigh_local
    from runtime.tiles import tile_units

    def one(tilde, g, b, c, w, shift, n_r, position=None, w_env=None):
        n_l, n_s, n_x, n_sets = int(tilde.shape[0]), int(tilde.shape[1]), int(b.shape[0]), int(w.shape[0])
        density_km, factors = _density_and_factors(
            tilde[None], g[None], w, shift, b[None],
            w_env=(_envelope_weights(b) if w_env is None else w_env)[None],
            n_kernels=n_kernels, joined=False)
        (phi, b_x), n_ops = factors, n_kernels * n_sets
        some = tile_units(8.0 * n_l * n_s, n_x, cap_bytes=1 << 30, balanced=True)       # projectors at a time
        b_x = jnp.pad(b_x, ((0, -n_x % some), (0, 0))).reshape(-1, some, n_s)

        def f_some(b_some):
            return (phi[:, None] * b_some[None]).reshape(n_l * some, n_s)

        def f_of(v):                                                # (n_s, m) -> (l x, m)
            out = jax.lax.map(lambda x: (f_some(x) @ v).reshape(n_l, some, -1), b_x)    # (step, l, some, m)
            return jnp.swapaxes(out, 0, 1).reshape(n_l, -1, int(v.shape[1]))[:, :n_x].reshape(n_l * n_x, -1)

        def f_back(h):                                              # (l x, m) -> (n_s, m)
            h = jnp.pad(h.reshape(n_l, n_x, -1), ((0, 0), (0, -n_x % some), (0, 0)))
            h = jnp.swapaxes(h.reshape(n_l, -1, some, int(h.shape[2])), 0, 1).reshape(int(b_x.shape[0]), n_l * some, -1)
            return jax.lax.scan(lambda y, a: (y + f_some(a[0]).T @ a[1], None),
                                jnp.zeros((n_s, int(h.shape[2])), jnp.float64), (b_x, h))[0]

        def core(v):                                                # (l x, m) -> (kernel, l x, m)
            m = int(v.shape[1])
            return _kernel_action_batched(density_km, c[None], v.reshape(1, n_l, n_x, m)).reshape(n_ops, n_l * n_x, m)
        random = jax.random.normal(jax.random.key(7), (n_s, n_columns + _PROBE_TEST), jnp.float64)
        mixture = jax.random.normal(jax.random.key(8), (n_ops, 1, n_columns), jnp.float64)
        h = core(f_of(random))
        size = jnp.sqrt(jnp.sum(h[..., :n_columns] ** 2, axis=(1, 2), keepdims=True))
        h = h / jnp.where(size > 0.0, size, 1.0)
        y = f_back(jnp.sum(mixture * h[..., :n_columns], axis=0))
        waves = None
        if keep_long:
            waves = long_waves(position[None], b[None])[0]          # (n_s, min(N_LONG, n_s))
            scale_y = jnp.maximum(jnp.sqrt(jnp.max(jnp.sum(y * y, axis=0))), 1.0)
            y = jnp.concatenate([waves * scale_y, y], axis=1)       # waves FIRST so QR keeps them to 1e-16
        q = _orthonormal_range(y)
        fold = f_of(q)
        small = jnp.einsum("xr,kxq->krq", fold, core(fold))
        small = 0.5 * (small + jnp.swapaxes(small, -1, -2))
        scale = jnp.sqrt(jnp.sum(small ** 2, axis=(1, 2), keepdims=True))
        scaled = small / jnp.where(scale > 0.0, scale, 1.0)
        squares = jnp.sum(jnp.matmul(scaled, scaled), axis=0)
        sq_top = (jnp.sum(squares * squares) / jnp.maximum(jnp.trace(squares), 1.0e-30)) if keep_long else 0.0
        if keep_long:                                               # each kernel adds at most 1 to an eigenvalue
            squares = kept_first(squares, q.T @ waves, 2.0 * n_ops)
        ev, u = eigh_local(squares)
        ev, u = jnp.maximum(ev[::-1], 0.0), u[:, ::-1]
        # Compute live_cols BEFORE clamping ev so rank <= N_LONG never wipes out the atom basis!
        live_cols = ev > 0.0
        if keep_long:
            # kept_first replaces P*squares*P with (2*n_ops)*P, so ev[0] - 2*n_ops == 0 when the kernel lies
            # inside span(waves).  Use sq_top = ||squares||_F^2 / tr(squares) <= lambda_max(squares) so smooth
            # atoms keep O(1) top weight and never tier-saturate on ~1e-14 noise outside span(waves).
            n_kept = jnp.sum((jnp.sum(waves * waves, axis=0) > 0.5).astype(jnp.int32))
            ev_rest_max = jnp.max(jnp.where(jnp.arange(ev.shape[0]) >= n_kept, ev, 0.0))
            top = jnp.maximum(ev_rest_max, sq_top)
            ev = jnp.minimum(ev, top)
        basis = (q @ u) * live_cols                                 # nothing for an atom without projectors
        exact = f_back(jnp.moveaxis(h[..., n_columns:], 0, 1).reshape(n_l * n_x, -1)).reshape(n_s, n_ops, _PROBE_TEST)
        exact = jnp.moveaxis(exact, 1, 0)
        lost = exact - jnp.einsum("sr,krm->ksm", basis, jnp.einsum("sr,ksm->krm", basis, exact))
        norm = jnp.sum(exact ** 2, axis=(1, 2))
        return dict(
            basis=basis, weight=ev, fold=(fold @ u).reshape(n_l, n_x, -1),
            kernel=jnp.einsum("ra,krq,qb->kab", u, small, u).reshape(n_sets, n_kernels, u.shape[0], u.shape[0]) / n_r ** 2,
            error=jnp.sqrt(jnp.max(jnp.where(norm > 0.0, jnp.sum(lost ** 2, axis=(1, 2)) / jnp.where(norm > 0.0, norm, 1.0), 0.0))))

    # Written in place: results that stay between the work space of one atom and the next leave the memory in pieces.
    def into(held, place, i, tilde, g, b, c, w, shift, n_r, position=None, w_env=None):
        made = one(tilde[i], g[i], b[i], c[i], w, shift, n_r,
                   None if position is None else position[i],
                   None if w_env is None else w_env[i])
        return made if held is None else jax.tree.map(lambda a, x: a.at[place].set(x), held, made)
    return jax.jit(into, donate_argnums=(0,))


@lru_cache(maxsize=32)
def _cut_kernels_program(rank: int):
    """The leading ``rank`` functions of stacked ``(basis, fold, kernel)``, zeros behind the last one."""
    def cut(a, axes):
        for axis in axes:
            n = int(a.shape[axis])
            a = jax.lax.slice_in_dim(a, 0, min(rank, n), axis=axis)
            a = jnp.pad(a, [(0, max(rank - n, 0) if i == axis else 0) for i in range(a.ndim)])
        return a
    return jax.jit(lambda basis, fold, kernel: (cut(basis, (-1,)), cut(fold, (-1,)), cut(kernel, (-2, -1))))


def _sphere_kernels_per_atom(ctx, *, use_mesh_reduce: bool, reduce_fn, gather):
    """The kernels in a basis for each atom, made of the local functions that keep the orbitals.

    One atom of every kind finds the number of columns that the tolerance needs, then all atoms use it.
    """
    live, at = np.asarray(ctx.live_own, bool), 0
    kernel_args = (jnp.asarray(ctx.weights, jnp.float64), jnp.asarray(ctx.shift, jnp.float64),
                   jnp.asarray(float(ctx.n_r), jnp.float64))

    agree = largest_of_ranks(ctx.mesh) if use_mesh_reduce else lambda x: type(x)(reduce_fn(x, "max"))

    tilde, g, left_out = ctx.u if isinstance(ctx.u, LocalOrbitals) else ctx.local_orbitals(agree)
    env_dev = _envelope_weights_program()(ctx.b_all_dev, jnp.asarray(live, dtype=bool))
    n_kernels = int(ctx.c_all_dev.shape[1])
    keep_long = bool(getattr(ctx, "keep_long", False))
    position = jnp.asarray(ctx.pos_padded_np, jnp.float64) if keep_long else None

    def kernels(atoms, n_columns: int):
        """``(the kernels of these own atoms, columns that count, largest error)``, the last two of all ranks."""
        program = (_atom_kernels_program(n_columns)
                   if (n_kernels == 3 and not keep_long)
                   else _atom_kernels_program(n_columns, n_kernels, keep_long))
        operands = (tilde, g, ctx.b_all_dev, ctx.c_all_dev, *kernel_args,
                    *(() if position is None else (position,)))
        made = jax.tree.map(lambda a: jnp.zeros((len(atoms), *a.shape), a.dtype, device=tilde.sharding),
                            jax.eval_shape(program, None, 0, 0, *operands, w_env=env_dev))
        for place, i in enumerate(atoms):
            made = program(made, jnp.int32(place), jnp.int32(i), *operands, w_env=env_dev)
        weight, error = (np.asarray(made[k])[live[atoms]] for k in ("weight", "error"))
        if agree(float(not (np.isfinite(weight).all() and np.isfinite(error).all()))) > 0.5:
            _raise_nonfinite_kernel()
        return made, agree(int((weight > ctx.tol ** 2 * weight[:, :1]).sum(axis=1).max(initial=1))), agree(float(error.max(initial=0.0)))

    # Every rank calls the program equally often: they compile together.
    first = np.unique(np.asarray(ctx.kind if len(ctx.kind) else range(ctx.n_own)), return_index=True)[1]
    for atoms in (np.resize(first, agree(len(first))), np.arange(ctx.n_own)):
        while True:
            made, n_columns = None, _COLUMNS[at]                    # frees the last ones first
            made, need, error = kernels(atoms, n_columns)
            width = int(made["basis"].shape[2])
            if at == len(_COLUMNS) - 1 or (need < width - n_columns // 8 and error <= 10.0 * ctx.tol):
                break
            at += 1
    width = int(made["basis"].shape[2])
    _check_tier_saturation(need < width and error <= 10.0 * ctx.tol, need, width, error, left_out, ctx.tol)
    r, on = min(-(-max(need, 1) // 8) * 8, width), jnp.asarray(live * 1.0)
    b_cut, fold_dev, k_cut = _cut_kernels_program(r)(made.pop("basis"), made.pop("fold"), made.pop("kernel"))
    basis_dev = b_cut * on[:, None, None]
    kernel_dev = k_cut * on[:, None, None, None, None]
    del made, b_cut, k_cut
    if ctx.gathered_index_pos is not None:
        idx_g, pos_g = ctx.gathered_index_pos
    else:
        idx_g = gather([ctx.idx_padded_np[i].astype(np.int64) for i in range(ctx.n_own)], ctx.numbers).astype(np.int32)
        pos_g = gather([ctx.pos_padded_np[i] for i in range(ctx.n_own)], ctx.numbers)
    if ctx.gather_device is not None:
        basis_out, kernels_out = ctx.gather_device(basis_dev), jnp.moveaxis(ctx.gather_device(kernel_dev), 0, 2)
    else:
        basis_out = gather([np.asarray(basis_dev[i]) for i in range(ctx.n_own)], ctx.numbers)
        kernels_out = np.moveaxis(gather([np.asarray(kernel_dev[i]) for i in range(ctx.n_own)], ctx.numbers), 0, 2)
    c_states_dev = ctx.c_all_dev
    if jnp.iscomplexobj(c_states_dev):
        c_im, c_re = (agree(float(x)) for x in _c_real_bounds_program()(ctx.c_all_dev, jnp.asarray(live)))
        if np.isfinite(c_im) and c_im <= 1.0e-12 * c_re:
            c_states_dev = _c_real_part_program()(ctx.c_all_dev)
    return basis_out, kernels_out, idx_g, pos_g, fold_dev, g, g, c_states_dev, left_out, tilde, env_dev


def sphere_kernels(orbitals, atoms: OwnAtoms, *, n_atoms: int, n_r: int, e_ref: float, weights,
                   n_s: int, unit: float = 1.0, tol: float = 1.0e-6, reduce=None, gather=None,
                   gather_device=None, band_of=None, gathered_index_pos=None, mesh=None,
                   sym_spheres=None, orbits=None, orbital_tol=None, keep_long: bool = False):
    """``K_kappa`` of every atom for each orbital set, and what single states need.

    ``orbitals``: ``(k_crys, k_of, eps, u)``, ``u`` the :class:`LocalOrbitals`, or the values as in :class:`_OwnValues`.
    ``atoms`` with four projector powers give four kernels.
    ``orbital_tol``: weight that the local functions of an atom may leave out, ``tol`` if None.
    ``keep_long``: the bases contain :func:`long_waves` (not for symmetry orbits of atoms).
    """
    from lxkit import memory
    from runtime.tiles import static_cap_bytes, tile_units

    if not isinstance(atoms, OwnAtoms):
        raise TypeError(f"sphere_kernels requires OwnAtoms, got {type(atoms).__name__}")
    use_mesh_reduce = (mesh is not None and reduce is None)
    reduce_fn = reduce or (lambda a, op: a)
    if gather is None:
        gather = lambda values, nums: np.stack([values[nums.index(a)] for a in range(n_atoms)])

    k_crys, k_of, eps, u = orbitals
    k_crys_np, k_of_np = np.asarray(k_crys, dtype=np.float64), np.asarray(k_of, dtype=np.int32)
    weights = np.asarray(weights, float)
    shift, n_i = e_ref - np.asarray(eps, dtype=np.float64), len(eps)

    use_wyckoff = (
        sym_spheres is not None and orbits is not None
        and len(orbits.reps) > 0 and n_atoms > 0 and (mesh is not None or reduce is None)
    )
    numbers = list(atoms.numbers)
    n_own = len(numbers)
    b_raw = atoms.b
    b_is_complex = bool(jnp.iscomplexobj(b_raw) if isinstance(b_raw, jax.Array) else np.iscomplexobj(b_raw))
    if use_wyckoff:
        b_all_dev = b_raw if isinstance(b_raw, jax.Array) else np.ascontiguousarray(b_raw)
    elif b_is_complex:
        b_chk = b_raw if isinstance(b_raw, jax.Array) else jnp.asarray(b_raw)
        nonreal = _check_nonreal_b_program()(b_chk)
        if (bool(float(_process_reduce_device(nonreal, mesh, "max")) > 0.5)
                if use_mesh_reduce else bool(reduce_fn(bool(float(nonreal) > 0.5), "or"))):
            _raise_nonreal_projectors()
        b_all_dev = b_chk.real
    else:
        b_all_dev = b_raw if isinstance(b_raw, jax.Array) else jnp.asarray(b_raw, dtype=jnp.float64)
    c_all_dev = atoms.c if isinstance(atoms.c, jax.Array) else jnp.asarray(atoms.c)

    # Canonicalize orbital slot order to (k, band) and drop padded band_of < 0 slots: the same sums on any number of ranks.
    n_i_orig, shift_orig, slot_perm = n_i, shift, None
    if band_of is not None:
        band_raw = np.asarray(band_of, dtype=np.int64)
        live_idx = np.flatnonzero(band_raw >= 0)
        if live_idx.size > 0:
            cand = live_idx[np.lexsort((band_raw[live_idx], k_of_np[live_idx]))]
            if not (cand.size == n_i and np.array_equal(cand, np.arange(n_i, dtype=cand.dtype))):
                slot_perm = np.ascontiguousarray(cand, dtype=np.int32)
                k_of_np = np.ascontiguousarray(k_of_np[slot_perm], dtype=np.int32)
                weights = np.ascontiguousarray(weights[:, slot_perm], dtype=np.float64)
                shift = np.ascontiguousarray(shift[slot_perm], dtype=np.float64)
                band_of, n_i = band_raw[slot_perm], int(slot_perm.size)
    slots = np.arange(n_i, dtype=np.int32) if slot_perm is None else slot_perm
    made = isinstance(u, LocalOrbitals)
    if made and slot_perm is not None:
        u = u._replace(g=jnp.take(u.g, jnp.asarray(slot_perm), axis=2))
    values = None if made else _OwnValues(u, slots, n_s)

    ns, u_is_real = (int(u.g.shape[3]), not jnp.iscomplexobj(u.g)) if made else (int(u.shape[3]), u.dtype.kind != "c")
    elem_bytes = 8.0 if u_is_real else 16.0
    dev_cap = int(static_cap_bytes(0.08, default=512 << 20))
    # Per orbital: its values, weighted, as real rows in both orders.
    block = tile_units(elem_bytes * 8 * ns * n_s, n_i, cap_bytes=dev_cap, balanced=True)

    w_basis, orb_ids = _basis_weights(weights, k_of_np, band_of)

    def local_orbitals(agree):
        """The two passes over orbitals that are there as arrays."""
        local, whole = LocalFunctions(atoms, k_crys_np, k_of_np, weights, band_of, unit=unit), values.whole()
        for step in (local.sketch, local.project):
            for lo in range(0, n_i, block):
                part = whole[:, :, lo:lo + block]
                behind = block - int(part.shape[2])
                step(jnp.pad(part, ((0, 0), (0, 0), (0, behind), (0, 0), (0, 0))) if behind else part,
                     np.where(np.arange(block) < block - behind, lo + np.arange(block), -1))
        return local.finish(float(tol if orbital_tol is None else orbital_tol), agree)

    ctx = SimpleNamespace(
        u=u, values=values, slots=slots, n_slots=n_i if made else int(u.shape[2]),
        idx_padded_np=np.asarray(atoms.index, np.int32),
        pos_padded_np=np.asarray(atoms.position, np.float64), b_all_dev=b_all_dev, c_all_dev=c_all_dev,
        live_own=np.array([a is not None for a in numbers], dtype=bool), numbers=numbers,
        k_crys_np=k_crys_np, k_of_np=k_of_np, w_basis=w_basis, orb_ids=orb_ids, weights=weights, shift=shift,
        n_atoms=n_atoms, n_own=n_own, n_i=n_i, ns=ns, n_s=n_s,
        n_b_tot=int(b_all_dev.shape[1]), n_r=n_r, unit=unit, tol=tol,
        real_gamma=bool(u_is_real and float(np.max(np.abs(k_crys_np))) == 0.0),
        single_chunk=(block >= n_i), block=block, elem_bytes=elem_bytes, dev_cap=dev_cap,
        mesh=mesh, gather_device=gather_device, gathered_index_pos=gathered_index_pos,
        kind=tuple(atoms.kind), orbital_tol=float(tol if orbital_tol is None else orbital_tol),
        local_orbitals=local_orbitals, keep_long=bool(keep_long),
    )
    if keep_long and use_wyckoff:
        raise ValueError("sphere_kernels: keep_long works atom by atom, without symmetry orbits")
    ctx.room = memory.room_or_none(bucketed=True)
    try:
        basis_out, kernels_out, idx_g, pos_g, fold_dev, g_loc, g_owner, c_states_dev, left_out, local_dev, env_dev = (
            _sphere_kernels_wyckoff(ctx, sym_spheres, orbits) if use_wyckoff else
            _sphere_kernels_per_atom(ctx, use_mesh_reduce=use_mesh_reduce, reduce_fn=reduce_fn, gather=gather)
        )
    finally:
        if values is not None:
            values.close()

    if slot_perm is not None:
        g_out_states = _scatter_slots_back_program(n_i_orig)(g_loc, jnp.asarray(slot_perm, dtype=jnp.int32))
        if g_out_states is not g_owner and isinstance(g_owner, jax.Array) and not g_owner.is_deleted():
            g_owner.delete()
        shift_states = shift_orig
    else:
        g_out_states, shift_states = g_loc, shift
    return (SphereBasis(idx_g, pos_g, basis_out), kernels_out,
            AtomStates(tuple(numbers), g_out_states, fold_dev, c_states_dev, shift_states, n_r, local_dev, env_dev),
            left_out)


# ---------------------------------------------------------------------------
# Single-state nonlocal values from AtomStates
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _atom_values_batched_program():
    """Batched single-state nonlocal values across own atoms on GPU (1 fused JIT, 1 sync)."""
    def _run_batch(pull_all, idx_own, fold_own, c_own, g_own, shift, live_mask, inv_nr2):
        pull_own = jnp.moveaxis(pull_all[:, :, idx_own], 2, 0)
        p_sym = 0.5 * (pull_own + jnp.swapaxes(pull_own, -1, -2))
        c_eff = c_own.real if (not jnp.iscomplexobj(g_own) and jnp.iscomplexobj(c_own)) else c_own
        half = jnp.einsum("aAxr,aekrq->aekAxq", fold_own, p_sym)
        cf = jnp.einsum("amstxy,aByq->amstBxq", c_eff, fold_own)
        cm0 = jnp.einsum("aekAxq,astBxq->aekstAB", half, cf[:, 0])
        cm1 = jnp.einsum("aekAxq,astBxq->aekstAB", half[:, :, 1:], cf[:, 1])
        c33 = jnp.einsum("aeAxq,astBxq->aestAB", half[:, :, 2], cf[:, 2])
        c11, c21, c31 = cm0[:, :, 0], cm0[:, :, 1], cm0[:, :, 2]
        c22, c32 = cm1[:, :, 0], cm1[:, :, 1]
        c_p = jnp.stack([c11 + c22 + c33, 2.0 * c21 + 3.0 * c32, 3.0 * c31], axis=2)
        c_q = jnp.stack([c21 + c32, c31], axis=2)
        g0, g1 = g_own[:, 0], g_own[:, 1]
        if not jnp.iscomplexobj(c_eff) and jnp.iscomplexobj(g_own):
            n_i_loc = int(g0.shape[1])
            g0_ri = jnp.concatenate([g0.real, g0.imag], axis=1)
            g1_ri = jnp.concatenate([g1.real, g1.imag], axis=1)
            kg0 = jnp.einsum("aepstAB,aitB->aepisA", c_p, g0_ri)
            kg1 = jnp.einsum("aepstAB,aitB->aepisA", c_q, g1_ri)
            pp_2 = jnp.einsum("aisA,aepisA->aepi", g0_ri, kg0)
            pr_2 = jnp.einsum("aisA,aepisA->aepi", g0_ri, kg1)
            rr_2 = jnp.einsum("aisA,aeisA->aei", g1_ri, kg1[:, :, 1])
            pp = pp_2[..., :n_i_loc] + pp_2[..., n_i_loc:]
            pr = pr_2[..., :n_i_loc] + pr_2[..., n_i_loc:]
            rr = rr_2[..., :n_i_loc] + rr_2[..., n_i_loc:]
        else:
            g0c = jnp.conj(g0) if jnp.iscomplexobj(g0) else g0
            g1c = jnp.conj(g1) if jnp.iscomplexobj(g1) else g1
            kg0 = jnp.einsum("aepstAB,aitB->aepisA", c_p, g0)
            kg1 = jnp.einsum("aepstAB,aitB->aepisA", c_q, g1)
            pp = jnp.einsum("aisA,aepisA->aepi", g0c, kg0).real
            pr = jnp.einsum("aisA,aepisA->aepi", g0c, kg1).real
            rr = jnp.einsum("aisA,aeisA->aei", g1c, kg1[:, :, 1]).real
        s1 = shift[None, None, :]
        parts = (pp[:, :, 0] + s1 * pp[:, :, 1] + (s1 * s1) * pp[:, :, 2]
                 - 2.0 * pr[:, :, 0] - 4.0 * s1 * pr[:, :, 1] + rr)
        return jnp.sum(parts * live_mask[:, None, None], axis=0) * inv_nr2

    return jax.jit(_run_batch)


@lru_cache(maxsize=4)
def _atom_values_four_program():
    """:func:`_atom_values_batched_program` for the four kernels of five moments."""
    def _run_batch(pull_all, idx_own, fold_own, c_own, g_own, shift, live_mask, inv_nr2):
        pull_own = jnp.moveaxis(pull_all[:, :, idx_own], 2, 0)
        p_sym = 0.5 * (pull_own + jnp.swapaxes(pull_own, -1, -2))                       # (a, e, kappa, r, q)
        c_eff = c_own.real if (not jnp.iscomplexobj(g_own) and jnp.iscomplexobj(c_own)) else c_own
        g0, g1 = g_own[:, 0], g_own[:, 1]
        d, half, total = _pair_coefficients(shift, 4), jnp.einsum("aAxr,aekrq->aekAxq", fold_own, p_sym), 0.0

        def between(left, right):
            return jnp.einsum("aisA,aekisA->aeki", jnp.conj(left), right).real
        for m in range(4):                                                              # N_m in K_kappa, kappa >= m
            core = jnp.einsum("aekAxq,astBxq->aekstAB", half[:, :, m:],
                              jnp.einsum("astxy,aByq->astBxq", c_eff[:, m], fold_own))
            k0, k1 = (jnp.einsum("aekstAB,aitB->aekisA", core, g) for g in (g0, g1))
            at = jnp.asarray([k * (k + 1) // 2 + m for k in range(m, 4)])
            total = (total + jnp.einsum("ki,aeki->aei", d[at, 0], between(g0, k0))
                     + jnp.einsum("ki,aeki->aei", d[at, 1], between(g0, k1) + between(g1, k0))
                     + jnp.einsum("ki,aeki->aei", d[at, 2], between(g1, k1)))
        return jnp.sum(total * live_mask[:, None, None], axis=0) * inv_nr2

    return jax.jit(_run_batch)


def _slice_state_seq(seq, lo: int, hi: int, n_own: int):
    """Return ``(hi - lo, ...)`` device array from stacked device/host array or legacy list."""
    if isinstance(seq, jax.Array):
        return seq if (lo == 0 and hi == n_own) else seq[lo:hi]
    if isinstance(seq, np.ndarray):
        return jnp.asarray(seq if (lo == 0 and hi == n_own) else seq[lo:hi])
    return jnp.asarray(np.stack(seq[lo:hi], axis=0))


def _state_item_meta(seq):
    if isinstance(seq, (jax.Array, np.ndarray)):
        return seq.shape[1:], bool(jnp.iscomplexobj(seq) if isinstance(seq, jax.Array) else np.iscomplexobj(seq))
    x0 = seq[0]
    return x0.shape, bool(jnp.iscomplexobj(x0) if isinstance(x0, jax.Array) else np.iscomplexobj(x0))


def atom_state_values(pull, states: AtomStates, *, mesh_xy=None):
    """Nonlocal part of :func:`state_values` from this rank's atoms: ``(e, i)``."""
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES, tile_units

    n_own = len(states.own)
    if n_own == 0:
        zero_dev = jnp.zeros((int(pull.shape[0]), len(states.shift)), dtype=jnp.float64)
        return (_process_reduce_device(zero_dev, mesh_xy, "sum") if mesh_xy is not None
                else np.zeros((int(pull.shape[0]), len(states.shift)), dtype=np.float64))
    pull_dev = pull if isinstance(pull, jax.Array) else np.ascontiguousarray(pull)
    shift_arr = np.ascontiguousarray(states.shift, dtype=np.float64)
    inv_nr2 = np.asarray(1.0 / (float(states.n_r) ** 2), dtype=np.float64)
    idx_own = np.array([a or 0 for a in states.own], dtype=np.int32)
    live_own = np.array([1.0 if a is not None else 0.0 for a in states.own], dtype=np.float64)

    n_e, n_k = int(pull_dev.shape[0]), int(pull_dev.shape[1])
    (n_loc, n_b, r), _ = _state_item_meta(states.fold)
    (_, n_i_st, ns, _), g_cplx = _state_item_meta(states.g)
    _, c_cplx = _state_item_meta(states.c)
    c_mat_elem = 16.0 if (g_cplx and c_cplx) else 8.0
    c_arr_elem, g_elem = (16.0 if c_cplx else 8.0), (16.0 if g_cplx else 8.0)
    bytes_per_atom = (
        16.0 * n_e * n_k * (r * r) + 8.0 * n_e * n_k * n_loc * n_b * r
        + c_mat_elem * n_k * (ns * ns) * n_loc * n_b * r
        + c_mat_elem * n_e * n_k * (n_k + 1) / 2 * (ns * ns) * (n_loc * n_loc)
        + g_elem * n_e * 5 * n_i_st * ns * n_loc + c_arr_elem * n_k * (ns * ns) * (n_b * n_b)
    )
    chunk = tile_units(bytes_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True)
    if not isinstance(states.g, jax.Array):
        h2d_per_atom = (g_elem * 2 * n_i_st * ns * n_loc + 8.0 * n_loc * n_b * r
                        + c_arr_elem * n_k * (ns * ns) * (n_b * n_b))
        chunk = min(chunk, tile_units(h2d_per_atom, n_own, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
    chunk = max(1, chunk)

    batched_fn = _atom_values_batched_program() if n_k == 3 else _atom_values_four_program()
    total_dev = None
    for lo, hi, skip in _equal_chunks(n_own, chunk):
        mask_ch = live_own[lo:hi].copy() if skip > 0 else np.ascontiguousarray(live_own[lo:hi], dtype=np.float64)
        if skip > 0:
            mask_ch[:skip] = 0.0
        part_dev = batched_fn(
            pull_dev, np.ascontiguousarray(idx_own[lo:hi], dtype=np.int32),
            _slice_state_seq(states.fold, lo, hi, n_own),
            _slice_state_seq(states.c, lo, hi, n_own),
            _slice_state_seq(states.g, lo, hi, n_own),
            shift_arr, mask_ch, inv_nr2,
        )
        total_dev = part_dev if total_dev is None else (total_dev + part_dev)
    return _process_reduce_device(total_dev, mesh_xy, "sum") if mesh_xy is not None else np.asarray(total_dev)
