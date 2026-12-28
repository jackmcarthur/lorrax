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

A constant potential then does nothing, and ``M_2`` is a Gram matrix.  In the tables
``-V_NL psi`` takes the place of ``h psi``; the matrices below get products with ``r``.

Nonlocal part.  ``V_NL`` acts inside spheres around the atoms.  There

    (H - eps)^kappa - (h)^kappa = sum_m binom(kappa, m) (-eps)^(kappa-m) N_m,
    N_m = H_0^m - h_0^m   (eps = 0),

and the orbital sum collapses into one matrix per atom on the grid points ``s`` of the
sphere, again independent of q and of low rank:

    K_kappa(s, s') = sum_m binom(kappa, m) [sum_ik f (-eps)^(kappa-m) conj(psi(s)) psi(s')] N_m(s, s').

Nothing is stored or summed for pairs (k, q).

Time-reversal symmetry is assumed (the tables and kernels are real); the caller
refuses magnetic runs.  Spinor orbitals and spin-orbit projectors are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.gvec_fft_box import negate_box_cells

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
    real.  Free places hold ``n_at * n_s``.  :func:`spread` sums over them by gathers:
    a scatter-add of overlapping spheres is slow on GPUs and its order is not fixed.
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
    """Batched gather + GEMM of inter-atomic normalized projector overlaps (zero segment_sum/scatter)."""
    def _run(beta, slot_a, slot_b):
        norms = jnp.linalg.norm(beta, axis=2, keepdims=True)            # (n_at, n_beta, 1)
        unit = jnp.where(
            norms > 1.0e-14, beta / jnp.where(norms > 1.0e-14, norms, 1.0), 0.0)
        flat = jnp.swapaxes(unit, 1, 2).reshape(-1, beta.shape[1])      # (n_at * n_s, n_beta)
        ua = jnp.take(flat, slot_a, axis=0, mode="fill", fill_value=0.0)
        ub = jnp.take(flat, slot_b, axis=0, mode="fill", fill_value=0.0)
        return jax.lax.dot_general(ua, ub, (((1,), (1,)), ((0,), (0,))))

    return jax.jit(_run)


def _max_atom_projector_overlap_device(
    beta,
    lo_s: np.ndarray,
    hi_s: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    sentinel: int,
) -> float:
    """Compute ``max_{a < b} ||<beta_a|beta_b>||_2`` on device via batched block-GEMM.

    Packs each overlapping atom pair's shared sphere slots into fixed-width tiles
    ``(n_blocks, blk)`` and evaluates ``U_a @ U_b^T`` via one batched ``dot_general``
    (zero ``segment_sum``, zero ``scatter``, zero ``lax.scan``, zero D2H of ``beta``).
    """
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES

    lens = ends - starts
    n_pairs = int(starts.size)
    max_len = int(lens.max())
    blk = 1 << max(4, min(9, int(max_len - 1).bit_length()))            # power of 2 in [16, 512]
    n_blks_per_pair = (lens + blk - 1) // blk
    pair_blk_starts = np.empty(n_pairs, dtype=np.int32)
    pair_blk_starts[0] = 0
    if n_pairs > 1:
        np.cumsum(n_blks_per_pair[:-1], out=pair_blk_starts[1:])
    n_blocks = int(pair_blk_starts[-1] + n_blks_per_pair[-1])

    # Cap each host->device tile transfer and device gather/GEMM working set <= PJRT_DOUBLE_BUF_BYTES.
    n_beta = int(beta.shape[1])
    bytes_per_block = max(8 * blk, 16 * blk * max(1, n_beta) + 8 * n_beta * n_beta)
    max_blocks_per_call = max(16, int(PJRT_DOUBLE_BUF_BYTES // bytes_per_block))
    # Round cap down to a power of 2 so multi-call chunks compile only 1 shape.
    max_blocks_per_call = 1 << max(4, max_blocks_per_call.bit_length() - 1)

    sa_all = np.full((n_blocks, blk), sentinel, dtype=np.int32)
    sb_all = np.full((n_blocks, blk), sentinel, dtype=np.int32)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), lens)
    within = np.arange(lo_s.size, dtype=np.int32) - np.repeat(starts.astype(np.int32), lens)
    dest_blk = pair_blk_starts[pair_id] + (within // blk)
    dest_col = within % blk
    sa_all[dest_blk, dest_col] = lo_s
    sb_all[dest_blk, dest_col] = hi_s

    prog = _overlap_block_gemm_program()
    bm_total = np.empty((n_blocks, n_beta, n_beta), dtype=np.float64)
    for b0 in range(0, n_blocks, max_blocks_per_call):
        b1 = min(b0 + max_blocks_per_call, n_blocks)
        m = b1 - b0
        # Power-of-2 bucket >= 16 keeps XLA compile cache tiny across materials.
        m_pad = 1 << max(4, int(m - 1).bit_length())
        if m_pad == m:
            sa_c = np.ascontiguousarray(sa_all[b0:b1], dtype=np.int32)
            sb_c = np.ascontiguousarray(sb_all[b0:b1], dtype=np.int32)
        else:
            sa_c = np.full((m_pad, blk), sentinel, dtype=np.int32)
            sb_c = np.full((m_pad, blk), sentinel, dtype=np.int32)
            sa_c[:m] = sa_all[b0:b1]
            sb_c[:m] = sb_all[b0:b1]
        part = prog(beta, jnp.asarray(sa_c), jnp.asarray(sb_c))
        bm_total[b0:b1] = np.asarray(part)[:m]
    mats = np.add.reduceat(bm_total, pair_blk_starts, axis=0)
    return float(np.linalg.svd(mats, compute_uv=False).max())


def max_atom_projector_overlap(
    projectors: Projectors,
    *,
    beta_host=None,
    cover_host=None,
) -> float:
    """Max normalized inter-atomic projector overlap ``max_{a != b} ||<beta_a|beta_b>||_2``.

    Computed directly over shared grid points recorded in ``projectors.cover`` in
    O(K log K) sorted-pair work (never O(N_at^2)), avoiding a full D2H copy of
    ``projectors.beta`` when ``beta`` already resides on an accelerator.
    """
    cover = np.asarray(projectors.cover if cover_host is None else cover_host)
    n_at, n_beta, n_s = (int(projectors.beta.shape[0]),
                         int(projectors.beta.shape[1]),
                         int(projectors.beta.shape[2]))
    if n_at < 2 or n_beta == 0 or cover.ndim != 2 or cover.shape[1] < 2:
        return 0.0
    sentinel = n_at * n_s
    # Filter in native int32 BEFORE extracting pairs so non-overlapping grid points are skipped.
    multi = cover[:, 1] < sentinel
    if not bool(multi.any()):
        return 0.0
    rows = cover[multi]
    ncols = rows.shape[1]
    key_dtype = np.int32 if n_at * n_at < (1 << 31) else np.int64
    lo_ss, hi_ss, keys_list = [], [], []
    # Precompute atom index per valid column slice lazily (only dividing valid entries).
    valid_cols = [rows[:, c] < sentinel for c in range(ncols)]
    for i in range(ncols - 1):
        s1_full = rows[:, i]
        for j in range(i + 1, ncols):
            valid = valid_cols[j]
            if not bool(valid.any()):
                continue
            # Also guard column i for arbitrary caller-supplied covers not built by cover_table.
            if i > 0:
                valid = valid & valid_cols[i]
                if not bool(valid.any()):
                    continue
            s1 = s1_full[valid]
            s2 = rows[valid, j]
            a1 = s1 // n_s
            a2 = s2 // n_s
            if bool(np.all(a1 < a2)):
                lo_s, hi_s, lo_a, hi_a = s1, s2, a1, a2
            else:
                swap = a1 > a2
                lo_a = np.where(swap, a2, a1)
                hi_a = np.where(swap, a1, a2)
                lo_s = np.where(swap, s2, s1)
                hi_s = np.where(swap, s1, s2)
                diff = lo_a != hi_a
                if not bool(diff.any()):
                    continue
                lo_a, hi_a, lo_s, hi_s = lo_a[diff], hi_a[diff], lo_s[diff], hi_s[diff]
            lo_ss.append(lo_s)
            hi_ss.append(hi_s)
            keys_list.append(lo_a.astype(key_dtype) * n_at + hi_a.astype(key_dtype))
    if not lo_ss:
        return 0.0
    lo_s_all = np.concatenate(lo_ss)
    hi_s_all = np.concatenate(hi_ss)
    pair_keys = np.concatenate(keys_list)
    order = np.argsort(pair_keys, kind="quicksort")
    keys_s = pair_keys[order]
    lo_s_s = lo_s_all[order]
    hi_s_s = hi_s_all[order]
    breaks = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [keys_s.size]))

    # When beta is already resident on an accelerator and no host copy was supplied,
    # compute the overlap matrices directly on device via batched block-GEMM.
    use_device = False
    if beta_host is None and isinstance(projectors.beta, jax.Array):
        from lxkit import device_vendor
        devs = projectors.beta.devices()
        if devs and device_vendor(next(iter(devs))) != "cpu":
            use_device = True
    if use_device:
        return _max_atom_projector_overlap_device(
            projectors.beta, lo_s_s, hi_s_s, starts, ends, sentinel)

    beta = np.asarray(projectors.beta if beta_host is None else beta_host, dtype=np.float64)
    norms = np.sqrt(np.einsum("abs,abs->ab", beta, beta))               # zero-copy norm
    inv_norms = np.where(norms > 1.0e-14, 1.0 / np.where(norms > 1.0e-14, norms, 1.0), 0.0)
    unit_flat = (beta * inv_norms[:, :, None]).transpose(0, 2, 1).reshape(-1, n_beta)
    n_pairs = int(starts.size)
    mats = np.empty((n_pairs, n_beta, n_beta), dtype=np.float64)
    for k in range(n_pairs):
        st, en = int(starts[k]), int(ends[k])
        mats[k] = unit_flat[lo_s_s[st:en]].T @ unit_flat[hi_s_s[st:en]]
    return float(np.linalg.svd(mats, compute_uv=False).max())


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "position", "beta", "coupling", "cover"),
         meta_fields=("couplings_is_real",))
@dataclass(frozen=True)
class Projectors:
    """The nonlocal potential of all atoms on their spheres of FFT grid points.

    ``index`` (n_at, n_s) points into the flattened grid and ``position`` (n_at, n_s, 3)
    is the crystal position of the point itself (not wrapped).  ``beta`` (n_at, n_beta, n_s) are
    real, ``coupling`` (n_at, ns, ns, n_beta, n_beta) in Ry.  Zero padded.  ``cover`` is
    the :func:`cover_table`.  ``couplings_is_real`` caches whether ``coupling`` has negligible
    imaginary part (static metadata, zero GPU sync in ``_can_pair_real_gamma``).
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


def _pack_real_pairs(x):
    """Pack pairs along axis 0 into ``x[0::2] + 1j * x[1::2]`` (zero-padding odd length)."""
    m = int(x.shape[0])
    pad = m % 2
    if pad:
        x = jnp.concatenate([x, jnp.zeros((1, *x.shape[1:]), x.dtype)], axis=0)
    return x[0::2] + 1j * x[1::2], m + pad


def _unpack_real_pairs(x, m: int, *, axis: int = 0):
    """Unpack paired ``(real, imag)`` along ``axis`` back to ``float64`` length ``m``."""
    stacked = jnp.stack([x.real, x.imag], axis=axis + 1)
    shape = (*x.shape[:axis], x.shape[axis] * 2, *x.shape[axis + 1:])
    unpacked = stacked.reshape(shape)
    return unpacked if shape[axis] == m else jax.lax.slice_in_dim(unpacked, 0, m, axis=axis)


def orbital_functions(coeff, index, k_crys, eps, ham: Hamiltonian, *,
                      plan: SphereBoxPlan | None = None, real_gamma: bool = False):
    """:data:`ORBITAL_FUNCTIONS` of a block of orbitals: ``(N_ORB, nb, ns, n_r)``.

    ``coeff`` ``(nb, ns, n_G)`` are plane-wave coefficients, ``index`` ``(n_G,)`` their flat
    cells in ``plan``'s compact box (full FFT box when ``plan is None``; pads outside it).
    Batches the 11 ``ecutwfc``-sphere IFFTs into one pruned batched transform and the 4
    ``p_g``-dependent IFFTs into one full-box batched transform.  When ``real_gamma=True``
    (``k = 0``, ``ns = 1``, real-gauged orbitals and real couplings), packs pairs
    ``c_even + 1j * c_odd`` 2-for-1 and returns ``float64``.
    """
    from psp.dft_operators import local_potential
    grid = ham.v_scf.shape
    full = SphereBoxPlan.full(grid)
    wfn_plan = full if plan is None else plan
    n_r = int(np.prod(grid))
    nb, ns = int(coeff.shape[0]), int(coeff.shape[1])

    if real_gamma:
        c_in, _ = _pack_real_pairs(coeff)
        k_cart = ham.g_cart.reshape(3, *grid)
    else:
        c_in = coeff
        k_cart = (ham.g_cart + (k_crys @ ham.cart)[:, None]).reshape(3, *grid)
    c_box = wfn_plan.scatter_to_compact(c_in, index, compact_index=True)
    k_c = wfn_plan.extract_compact_from_box(k_cart)
    k2_c = jnp.sum(k_c * k_c, axis=0)
    t_c = k2_c if real_gamma else (k2_c - eps[:, None, None, None, None])
    eps_bc = eps[:, None, None, None, None]

    def _apply_v(field):
        v_f = local_potential(field, ham.v_scf)
        return (v_f - eps_bc * field) if real_gamma else v_f

    ik_c = 1j * k_c

    def _to_rbox(spec_stack):
        r = wfn_plan.compact_to_rbox(spec_stack, norm="forward")
        return _unpack_real_pairs(r, nb, axis=1) if real_gamma else r

    c_terms = [
        c_box,
        *(ik_c[a] * c_box for a in range(3)),
        *(ik_c[a] * ik_c[b] * c_box for a, b in _PAIRS),
        t_c * c_box,
    ]
    if ham.projectors is None:
        c_terms += [t_c * ik_c[a] * c_box for a in range(3)]
        r_all = _to_rbox(jnp.stack(c_terms, axis=0))
        psi, grads, t_psi = r_all[0], (r_all[1], r_all[2], r_all[3]), r_all[10]
        p = jnp.zeros_like(psi)
        out = [
            psi, p, *grads, p,
            *(r_all[11 + a] + _apply_v(grads[a]) for a in range(3)),
            *(r_all[4 + i] for i in range(6)),
            0.5 * (t_psi + _apply_v(psi)),
        ]
        return jnp.stack([x.reshape(nb, ns, n_r) for x in out])

    r11 = _to_rbox(jnp.stack(c_terms, axis=0))
    psi, grads, t_psi = r11[0], (r11[1], r11[2], r11[3]), r11[10]

    at, position, beta, coupling, cover = ham.projectors
    if real_gamma:
        on = psi.reshape(nb, 1, n_r)[..., at] / n_r
        on = jnp.einsum("astxy,ayr,ntar->nsax", coupling.real, beta, on)
        p = -spread(jnp.einsum("nsax,axr->nsar", on, beta), cover).reshape(nb, 1, *grid)
        p_in, _ = _pack_real_pairs(p)
        p_g = full.rbox_to_compact(p_in, norm="forward")
        # Hermitian-symmetrized multipliers on full box: exact Re(IFFT(M * p_g)) on Nyquist planes.
        neg_x = (-jnp.arange(grid[0])) % grid[0]
        neg_y = (-jnp.arange(grid[1])) % grid[1]
        neg_z = (-jnp.arange(grid[2])) % grid[2]
        k_neg = k_cart[:, neg_x][:, :, neg_y][:, :, :, neg_z]
        t_full = 0.5 * (jnp.sum(k_cart * k_cart, axis=0) + jnp.sum(k_neg * k_neg, axis=0))
        ik_full = 0.5j * (k_cart - k_neg)
    else:
        phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, k_crys))
        on = psi.reshape(nb, ns, n_r)[..., at] * phase / n_r
        on = jnp.einsum("astxy,ayr,ntar->nsax", coupling, beta, on)
        p = -spread(jnp.einsum("nsax,axr->nsar", on, beta) * jnp.conj(phase), cover).reshape(
            nb, ns, *grid)
        p_g = full.rbox_to_compact(p, norm="forward")
        t_full = jnp.sum(k_cart * k_cart, axis=0) - eps_bc
        ik_full = 1j * k_cart

    c_full = wfn_plan.embed_compact_to_box(c_box)
    batch4 = jnp.stack([
        t_full * p_g,
        *(ik_full[a] * p_g + t_full * ik_full[a] * c_full for a in range(3)),
    ], axis=0)
    r4 = full.compact_to_rbox(batch4, norm="forward")
    if real_gamma:
        r4 = _unpack_real_pairs(r4, nb, axis=1)

    out = [
        psi, p, *grads,
        r4[0] + _apply_v(p),
        *(r4[1 + a] + _apply_v(grads[a]) for a in range(3)),
        *(r11[4 + i] for i in range(6)),
        0.5 * (t_psi + _apply_v(psi) + p),
    ]
    return jnp.stack([x.reshape(nb, ns, n_r) for x in out])


def orbital_functions_real(coeff, index, eps, ham: Hamiltonian, *,
                           plan: SphereBoxPlan | None = None):
    """2-for-1 real-orbital :func:`orbital_functions` at Gamma (``k = 0``, ``ns = 1``)."""
    return orbital_functions(coeff, index, None, eps, ham, plan=plan, real_gamma=True)


def remainder(functions):
    """``r = (H - eps) psi``: what an orbital in a finite plane-wave sphere leaves over."""
    return 2.0 * (functions[15] - functions[1])


def _real_dot(a, b, weights):
    """``sum_{orbital, spin} w Re conj(a) b``: ``a`` (nb, ns, n_r), ``b`` (..., nb, ns, n_r)."""
    if jnp.iscomplexobj(a) or jnp.iscomplexobj(b):
        return jnp.sum(weights[:, None, None] * (a.real * b.real + a.imag * b.imag), axis=(-3, -2))
    return jnp.sum(weights[:, None, None] * (a * b), axis=(-3, -2))


def add_tables(theta, spill, functions, weights):
    """``Theta[set, I, J, r] += sum f Re conj(g_I) g_J`` and ``spill[set] += sum f |r|^2``.

    ``weights`` ``(set, nb)`` are the occupations over ``N_k``.  Single fused non-innermost
    reduction over ``nb`` with stride-1 ``n_r``, zero ``dynamic-update-slice`` / ``scatter``
    ops, zero 16-way Python unroll, and no ``(5, 16, nb, n_r)`` intermediate materialization.
    """
    is_c = jnp.iscomplexobj(functions)
    ns = int(functions.shape[2])
    left = remainder(functions)
    if is_c:
        size = sum(jnp.mean(left[:, sp].real**2 + left[:, sp].imag**2, axis=-1)
                   for sp in range(ns))
    else:
        size = sum(jnp.mean(left[:, sp] * left[:, sp], axis=-1)
                   for sp in range(ns))
    fl = functions[:N_LEFT]                                             # (N_LEFT, nb, ns, n_r)
    w_fl = weights[:, None, :, None, None] * fl[None]                   # (set, N_LEFT, nb, ns, n_r)
    if is_c:
        delta = sum(
            jnp.sum(
                w_fl[:, :, None, :, sp, :].real * functions[None, None, :, :, sp, :].real
                + w_fl[:, :, None, :, sp, :].imag * functions[None, None, :, :, sp, :].imag,
                axis=3,
            )
            for sp in range(ns)
        )
    else:
        delta = sum(
            jnp.sum(w_fl[:, :, None, :, sp, :] * functions[None, None, :, :, sp, :], axis=3)
            for sp in range(ns)
        )
    return theta + delta, spill + jnp.sum(weights * size[None, :], axis=1)


def table_values(pull, functions):
    """``sum_IJr pull[e, I, J, r] Re conj(g_I) g_J`` orbital by orbital: ``(e, nb)``.

    The transpose of :func:`add_tables` for one orbital with ``f = 1``.  Single coalesced
    stride-1 ``n_r`` contraction across all ``(e, I, J)`` channels.
    """
    is_c = jnp.iscomplexobj(functions)
    ns = int(functions.shape[2])
    fl = functions[:N_LEFT]                                             # (N_LEFT, nb, ns, n_r)
    if is_c:
        prod = sum(
            fl[:, None, :, sp, :].real * functions[None, :, :, sp, :].real
            + fl[:, None, :, sp, :].imag * functions[None, :, :, sp, :].imag
            for sp in range(ns)
        )                                                               # (N_LEFT, N_ORB, nb, n_r)
    else:
        prod = sum(
            fl[:, None, :, sp, :] * functions[None, :, :, sp, :]
            for sp in range(ns)
        )
    return jnp.sum(pull[:, :, :, None, :] * prod[None], axis=(1, 2, 4))


# ---------------------------------------------------------------------------
# Nonlocal part: one matrix per atom and power
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SphereBasis:
    """A small real basis on every atom's projector sphere, the same for all orbital sets.

    ``index`` (n_at, n_s) points into the flattened FFT grid, ``position`` (n_at, n_s, 3)
    is the crystal position of the point itself (not wrapped into the cell).  ``basis``
    ``(n_at, n_s, r)`` has orthonormal columns.  Short spheres and small ranks are zero
    padded.
    """

    index: np.ndarray
    position: np.ndarray
    basis: np.ndarray


def sphere_points(tau_crys, radius: float, grid, avec_cart):
    """Grid points within ``radius`` (bohr) of ``tau_crys``: flat index and crystal position."""
    grid = np.asarray(grid)
    inv = np.linalg.inv(np.asarray(avec_cart, float))
    reach = np.ceil(radius * np.linalg.norm(inv, axis=0) * grid).astype(int) + 1
    centre = np.rint(np.asarray(tau_crys) * grid).astype(int)
    m = np.stack(np.meshgrid(*[np.arange(c - r, c + r + 1) for c, r in zip(centre, reach)],
                             indexing="ij"), -1).reshape(-1, 3)
    d = (m / grid - np.asarray(tau_crys)) @ np.asarray(avec_cart, float)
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
    c = np.asarray(cart, dtype=np.float64)
    m = c @ c.T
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
    m0 = jnp.concatenate([r0, z3, z3], axis=-2)
    m1 = jnp.concatenate([r1, r0, z3], axis=-2)
    m2 = jnp.concatenate([r2, r1, r0], axis=-2)
    c = jnp.stack([m0, m1, m2], axis=1)
    return jnp.transpose(
        c.reshape(a_cnt, 3, 3 * nb, ns, 3 * nb, ns), (0, 1, 3, 5, 2, 4))


@lru_cache(maxsize=16)
def _power_step_program(grid: tuple, pair_real: bool = False, with_coupling: bool = False):
    """Batched ``(beta, h_0 beta, h_0^2 beta)`` on atom spheres and ``<beta|h_0^{0,1}|beta>``.

    Operates on ``z (A, n_b, n_G)`` with left-side ``z_left (A, n_b_left, n_G)`` (single-atom
    :func:`nonlocal_powers` passes ``A = 1``).  Cuts 6 -> 4 FFTs generally and 6 -> 2
    full-width FFTs when ``pair_real=True`` (2-for-1 complex pairing of real projectors).
    When ``with_coupling=True``, also builds ``C (A, 3, ns, ns, 3 n_b, 3 n_b)`` directly on
    device inside the same JIT (zero ``gam0``/``gam1`` D2H sync).
    """
    full = SphereBoxPlan.full(grid)

    def _fft_core(z_in, cells, t, v_loc):
        z_box = full.scatter_to_compact(z_in, cells, compact_index=True)
        r2 = full.compact_to_rbox(jnp.stack([z_box, t * z_box], axis=0), norm="forward")
        b0 = r2[0]
        b1 = r2[1] + v_loc * b0
        g1 = full.rbox_to_compact(b1, norm="forward")
        b2 = full.compact_to_rbox(t * g1, norm="forward") + v_loc * b1
        return b0, b1, b2, g1

    def _finish(all_b, first, z_left, z, indices, counts, couplings=None):
        # all_b: (3, A, n_b, n_r) -> gathered (A, 3, n_b, n_s)
        gathered = jax.vmap(lambda ba, idx: ba[:, :, idx])(
            jnp.swapaxes(all_b, 0, 1), indices)
        mask = jnp.arange(indices.shape[1])[None, :] < counts[:, None]
        gathered = jnp.where(mask[:, None, None, :], gathered, 0.0)
        gam0 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), z)
        gam1 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), first)
        if with_coupling:
            a_cnt, n_b, n_s = int(gathered.shape[0]), int(gathered.shape[2]), int(gathered.shape[3])
            return gathered.reshape(a_cnt, 3 * n_b, n_s), _coupling_powers_jax(couplings, gam0, gam1)
        return gathered, gam0, gam1

    def _run_complex(z, z_left, cells, neg_cells, t, v_loc, indices, counts, couplings=None):
        a_cnt, n_b = int(z.shape[0]), int(z.shape[1])
        b0, b1, b2, g1 = _fft_core(z.reshape(a_cnt * n_b, z.shape[2]), cells, t, v_loc)
        first = full.gather_from_compact(g1, cells, compact_index=True).reshape(a_cnt, n_b, -1)
        all_b = jnp.stack([b0, b1, b2], axis=0).reshape(3, a_cnt, n_b, -1)
        return _finish(all_b, first, z_left, z, indices, counts, couplings)

    def _run_real(z, z_left, cells, neg_cells, t, v_loc, indices, counts, couplings=None):
        a_cnt, n_b = int(z.shape[0]), int(z.shape[1])
        m = a_cnt * n_b
        z_pair, m_pad = _pack_real_pairs(z.reshape(m, z.shape[2]))
        b0_p, b1_p, b2_p, g1_p = _fft_core(z_pair, cells, t, v_loc)
        g1_pos = full.gather_from_compact(g1_p, cells, compact_index=True)
        g1_neg = full.gather_from_compact(g1_p, neg_cells, compact_index=True)
        first_even = 0.5 * (g1_pos + jnp.conj(g1_neg))
        first_odd = -0.5j * (g1_pos - jnp.conj(g1_neg))
        first = jnp.stack([first_even, first_odd], axis=1).reshape(m_pad, -1)[:m].reshape(
            a_cnt, n_b, -1)
        all_pair = jnp.stack([b0_p, b1_p, b2_p], axis=0).reshape(3, m_pad // 2, -1)
        all_real = _unpack_real_pairs(all_pair, m, axis=1).reshape(3, a_cnt, n_b, -1)
        return _finish(all_real, first, z_left, z, indices, counts, couplings)

    core = _run_real if pair_real else _run_complex
    if with_coupling:
        def _step_c(z, z_left, cells, neg_cells, t, v_loc, indices, counts, couplings):
            return core(z, z_left, cells, neg_cells, t, v_loc, indices, counts, couplings)

        return jax.jit(_step_c)

    def _step(z, z_left, cells, neg_cells, t, v_loc, indices, counts):
        return core(z, z_left, cells, neg_cells, t, v_loc, indices, counts)

    return jax.jit(_step)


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
    if peak <= 1.0e-30:
        return 0.0
    return float(np.max(np.abs(z_np - np.conj(z_np[..., partner])))) / peak


def _coupling_powers(e: np.ndarray, gam0: np.ndarray, gam1: np.ndarray) -> np.ndarray:
    """Build ``C (3, ns, ns, 3 n_beta, 3 n_beta)`` from coupling ``e`` and ``<beta|h_0^{0,1}|beta>``."""
    ns, nb = int(e.shape[0]), int(e.shape[2])
    flat = e.transpose(2, 0, 3, 1).reshape(nb * ns, nb * ns)
    g0, g1 = np.kron(gam0, np.eye(ns)), np.kron(gam1, np.eye(ns))
    t1 = flat @ g0 @ flat
    t2 = t1 @ g0 @ flat + flat @ g1 @ flat
    zero = np.zeros_like(flat)
    c = np.stack([np.block([[flat, zero, zero], [zero] * 3, [zero] * 3]),
                  np.block([[t1, flat, zero], [flat, zero, zero], [zero] * 3]),
                  np.block([[t2, t1, flat], [t1, flat, zero], [flat, zero, zero]])])
    return c.reshape(3, 3 * nb, ns, 3 * nb, ns).transpose(0, 2, 4, 1, 3)


def nonlocal_powers(z, cells, coupling, v_loc, *, cart, index, t=None, z_is_real: bool = False):
    """``N_m = H_0^m - h_0^m`` of one atom as ``sum_xy b_x C_m b_y^dagger``.

    ``z`` ``(n_beta, n_G)`` are the projectors at K = 0 in plane waves, ``cells`` ``(n_G,)`` their
    flat cells in the FFT box; ``coupling`` (ns, ns, n_beta, n_beta) in Ry; ``index`` the atom's
    sphere points.  Returns ``b`` (3 n_beta, n_s) = ``(beta, h_0 beta, h_0^2 beta)`` at those
    points and ``C`` (3, ns, ns, 3 n_beta, 3 n_beta).
    """
    from runtime.tiles import tile_units
    grid = tuple(int(n) for n in v_loc.shape)
    if t is None:
        from vcoul import fft_box_g2
        t = fft_box_g2(grid, bvec=cart, device=True)
    e, z_dev, index_dev = np.asarray(coupling), jnp.asarray(z), jnp.asarray(index, dtype=jnp.int32)
    nb, n_s = int(e.shape[2]), len(index)
    cells_dev = jnp.asarray(cells, jnp.int32)
    pair_real = bool(z_is_real) and nb >= 2 and _is_t_even(grid, cart)
    neg_cells_dev = (jnp.asarray(negate_box_cells(cells, grid), jnp.int32)
                     if pair_real else cells_dev)
    width = tile_units((48.0 if pair_real else 112.0) * int(np.prod(grid)), nb)
    b = np.zeros((3, nb, n_s), np.float64 if pair_real else np.complex128)
    gam = np.zeros((2, nb, nb), np.complex128)
    power_step = _power_step_program(grid, pair_real=pair_real, with_coupling=False)
    indices_1 = index_dev[None]
    counts_1 = jnp.asarray([n_s], dtype=jnp.int32)
    z_left = z_dev[None]
    for lo in (min(k, nb - width) for k in range(0, nb, width)):    # equal tiles
        on, g0, g1 = power_step(
            z_dev[None, lo:lo + width], z_left, cells_dev, neg_cells_dev,
            t, v_loc, indices_1, counts_1)
        b[:, lo:lo + width] = np.asarray(on[0])
        gam[0][:, lo:lo + width] = np.asarray(g0[0])
        gam[1][:, lo:lo + width] = np.asarray(g1[0])
    return b.reshape(3 * nb, n_s), _coupling_powers(e, gam[0], gam[1])


def nonlocal_powers_batch(
    z_batch,
    cells,
    couplings,
    v_loc,
    *,
    cart,
    indices,
    counts,
    t=None,
    z_is_real: bool = False,
):
    """Batched :func:`nonlocal_powers` across ``n_own`` atoms, returning device ``(b_own, c_own)``.

    Shares one ``v_loc``/``t`` read across each ``TILE_BYTES``-bounded batch of own atoms,
    evaluates ``_coupling_powers_jax`` directly on device inside ``_power_step_program`` (zero
    ``gam0``/``gam1`` D2H sync), and returns stacked device arrays
    ``(b_own_dev (n_own, 3*n_beta, n_s), c_own_dev (n_own, 3, ns, ns, 3*n_beta, 3*n_beta))``.
    """
    from runtime.tiles import TILE_BYTES, tile_units
    grid = tuple(int(n) for n in v_loc.shape)
    n_r = int(np.prod(grid))
    if t is None:
        from vcoul import fft_box_g2
        t = fft_box_g2(grid, bvec=cart, device=True)
    z_dev = jnp.asarray(z_batch)
    n_own, nb = int(z_dev.shape[0]), int(z_dev.shape[1])
    indices_np = np.asarray(indices, dtype=np.int32)
    counts_np = np.asarray(counts, dtype=np.int32)
    n_s = int(indices_np.shape[1])
    cells_dev = jnp.asarray(cells, dtype=jnp.int32)
    pair_real = bool(z_is_real) and (n_own * nb) >= 2 and _is_t_even(grid, cart)
    bytes_per_atom = (48.0 if pair_real else 112.0) * nb * n_r

    if n_own == 0:
        return (jnp.zeros((0, 3 * nb, n_s), jnp.float64),
                jnp.zeros((0, 3, 1, 1, 3 * nb, 3 * nb), jnp.complex128))

    # Fallback to per-atom tiled path if even a single atom exceeds TILE_BYTES.
    if bytes_per_atom > float(TILE_BYTES):
        b_list, c_list = [], []
        for i in range(n_own):
            bi, ci = nonlocal_powers(
                z_dev[i], cells_dev, couplings[i], v_loc,
                cart=cart, index=indices_np[i], t=t, z_is_real=z_is_real)
            bi[:, int(counts_np[i]):] = 0.0
            b_list.append(jnp.asarray(bi))
            c_list.append(jnp.asarray(ci))
        return jnp.stack(b_list, axis=0), jnp.stack(c_list, axis=0)

    neg_cells_dev = (jnp.asarray(negate_box_cells(cells, grid), dtype=jnp.int32)
                     if pair_real else cells_dev)
    a_chunk = min(n_own, tile_units(bytes_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True))
    prog = _power_step_program(grid, pair_real=pair_real, with_coupling=True)
    indices_dev = jnp.asarray(indices_np)
    counts_dev = jnp.asarray(counts_np)
    couplings_dev = (couplings if isinstance(couplings, jax.Array)
                     else jnp.asarray(np.stack([np.asarray(c, dtype=np.complex128) for c in couplings], axis=0)))

    # Fast single-batch path (zero slice / re-stack churn).
    if a_chunk >= n_own:
        return prog(
            z_dev, z_dev, cells_dev, neg_cells_dev, t, v_loc,
            indices_dev, counts_dev, couplings_dev,
        )

    # Equal-sized chunks (overlapping last tile if needed) so XLA compiles only one shape.
    b_chunks, c_chunks = [], []
    filled = 0
    for k in range(0, n_own, a_chunk):
        lo = min(k, n_own - a_chunk)
        hi = lo + a_chunk
        z_sl = z_dev[lo:hi]
        b_ch, c_ch = prog(
            z_sl, z_sl, cells_dev, neg_cells_dev, t, v_loc,
            indices_dev[lo:hi], counts_dev[lo:hi], couplings_dev[lo:hi],
        )
        skip = filled - lo
        b_chunks.append(b_ch if skip == 0 else b_ch[skip:])
        c_chunks.append(c_ch if skip == 0 else c_ch[skip:])
        filled = hi
    return jnp.concatenate(b_chunks, axis=0), jnp.concatenate(c_chunks, axis=0)


# Sizes of the per-atom program: local orbital functions per sphere, random vectors per
# kernel, basis functions kept before the common cut.  The first that reaches the
# tolerance for every atom is used.  All ranks take the same one: they must compile the
# same programs.
_SIZES = ((40, 64, 192), (80, 128, 384), (160, 256, 768))
#: Oversampling probes added per operator for range-finder stability.
_PROBE_OVERSAMPLE = 16
#: Independent test probes used to verify the kernel range residual.
_PROBE_TEST = 16


#: ``K_kappa = sum_m D_(kappa, m) N_m``: the pairs (kappa, m) in the order of ``D``.
_POWERS = ((1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3))


def _pair_coefficients(s):
    """``D_(kappa, m)`` in ``(psi* psi, r* psi + psi* r, r* r)`` of one orbital: ``(6, 3, i)``.

    ``s = e_ref - eps``.  The nonlocal parts of ``<c|c>`` and ``<c|H - eps|c>`` with
    ``c = (H - eps) F psi - F r = [H, F] psi``, expanded in ``N_m``.
    """
    one, zero = jnp.ones_like(s), jnp.zeros_like(s)
    return jnp.stack([jnp.stack(x) for x in (
        (one, zero, zero),
        (2.0 * s, -one, zero), (one, zero, zero),
        (3.0 * s * s, -2.0 * s, one), (3.0 * s, -one, zero), (one, zero, zero))])


def _density_to_km(density):
    """Pack lower-triangular ``(kappa, m)`` pairs ``(A, set, 6, ...)`` -> ``(A, set, 3, 3, ...)``."""
    z = jnp.zeros_like(density[:, :, 0])
    r0 = jnp.stack([density[:, :, 0], z, z], axis=2)
    r1 = jnp.stack([density[:, :, 1], density[:, :, 2], z], axis=2)
    r2 = jnp.stack([density[:, :, 3], density[:, :, 4], density[:, :, 5]], axis=2)
    return jnp.stack([r0, r1, r2], axis=2)


def _kernel_action_batched(density_km, c, y):
    """Batched ``core_kappa y``: ``density_km (A, set, 3, 3, s, t, a, b)``,
    ``c (A, 3, s, t, x, y)``, ``y (A, a, x, v)`` (real) -> ``(A, set, 3, a, x, v)``, real."""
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
    """Batched ``core_(p, kappa) y_(p, kappa)``: ``y (A, set, 3, a, x, v)`` (real) -> same shape.

    Iterates over ``m in (0, 1, 2)`` on the lower-triangular slice ``k >= m`` so exact-zero
    upper-triangular blocks are skipped and peak ``dy`` residency is reduced by 3x.
    """
    d_cplx = jnp.iscomplexobj(density_km)
    c_cplx = jnp.iscomplexobj(c)
    c_real = c.real if c_cplx else c
    acc = [None, None, None]
    for m in range(3):
        d_m = density_km[:, :, m:, m]                               # (A, set, 3-m, s, t, a, b)
        y_m = y[:, :, m:]                                           # (A, set, 3-m, b, y, v)
        if not d_cplx:
            dy = jnp.einsum("epkstab,epkbyv->epkstayv", d_m, y_m)
            part = jnp.einsum("estxy,epkstayv->epkaxv", c_real[:, m], dy)
        elif not c_cplx:
            dy = jnp.einsum("epkstab,epkbyv->epkstayv", d_m.real, y_m)
            part = jnp.einsum("estxy,epkstayv->epkaxv", c[:, m], dy)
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
    metric = jnp.sum((b_batch / jnp.where(norm > 0.0, norm, 1.0)) ** 2, axis=-2)
    return jnp.sqrt(jnp.maximum(metric, 0.0))


def _b_tilde(b_batch, w_env):
    """Envelope-divided projectors ``b_x / w_env`` (strictly bounded ``<= ||b_x||``, 0 where ``w_env==0``)."""
    w = w_env[..., None, :]
    return jnp.where(w > 0.0, b_batch / jnp.where(w > 0.0, w, 1.0), 0.0)


def _orth_tilde_qr(tilde_phi, n_local: int):
    """CholQR2 orthonormalization of weighted rows ``tilde_phi (..., n_local, n_s)``.

    Routes through :func:`distrib_la.batched_chol_qr2` (pure batched GEMMs + tiny Cholesky on
    well-conditioned inputs, with automatic ``lax.cond`` exact QR fallback on ill-conditioned,
    rank-deficient, or ``n_s < n_local`` inputs), zero-padding when ``n_s < n_local`` and
    zero-masking dead/local-only atoms while propagating non-finite inputs as ``NaN``.
    """
    from distrib_la import batched_chol_qr2

    tp_fin = jnp.all(jnp.isfinite(tilde_phi), axis=(-2, -1))
    norm2 = jnp.sum(tilde_phi * tilde_phi, axis=(-2, -1))
    alive = tp_fin & (norm2 > jnp.finfo(tilde_phi.dtype).tiny)
    tp_safe = jnp.where(alive[..., None, None], tilde_phi, 0.0)
    n_s = int(tilde_phi.shape[-1])
    k = min(n_s, n_local)
    q = batched_chol_qr2(jnp.swapaxes(tp_safe, -1, -2), return_r=False)  # (..., n_s, k)
    q_t = jnp.swapaxes(q, -1, -2)                                        # (..., k, n_s)
    if k < n_local:
        pad = [(0, 0)] * q_t.ndim
        pad[-2] = (0, n_local - k)
        q_t = jnp.pad(q_t, pad)
    out = jnp.where(alive[..., None, None], q_t, 0.0)
    return jnp.where(tp_fin[..., None, None], out, jnp.nan)


def _abs2(z):
    return z.real * z.real + z.imag * z.imag if jnp.iscomplexobj(z) else z * z


def _sketch_omega(orb_ids, key, n_local: int, ns: int):
    return jax.vmap(
        lambda oid: jax.random.normal(
            jax.random.fold_in(key, oid), (n_local, 4 * ns), jnp.float64)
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
        rows_sk = jnp.swapaxes(xw, -4, -3).reshape(*lead, n_i, 2 * ns, n_s)
        rows_2d = xw.reshape(*lead, -1, n_s)
    else:
        xw_ri = jnp.stack([xw.real, xw.imag], axis=-5)
        rows_sk = jnp.moveaxis(xw_ri, -3, -5).reshape(*lead, n_i, 4 * ns, n_s)
        rows_2d = xw_ri.reshape(*lead, -1, n_s)
    return x, wf, rows_sk, rows_2d


@lru_cache(maxsize=8)
def _local_sketch_program(n_local: int):
    """Initial canonical-ID random sketch step over one bounded orbital chunk."""
    def _step(phi_acc, u_chunk, phase, k_chunk, w_chunk, id_chunk, w_env, unit, key):
        _, _, rows, _ = _weighted_orbital_rows(
            u_chunk, phase[k_chunk], w_chunk, unit, w_env=w_env)
        omega = _sketch_omega(id_chunk, key, n_local, int(u_chunk.shape[2]))
        return phi_acc + jnp.einsum("blc,bcs->ls", omega, rows)

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _local_orth_program(n_local: int):
    """CholQR2 orthonormalization of envelope-weighted rows ``tilde_phi (n_local, n_s)``."""
    def _orth(tilde_phi):
        return _orth_tilde_qr(tilde_phi, n_local)

    return jax.jit(_orth)


@lru_cache(maxsize=4)
def _local_power_program():
    """One subspace power-iteration accumulation step over a bounded orbital chunk."""
    def _step(phi_acc, phi_t, u_chunk, phase, k_chunk, w_chunk, w_env, unit):
        _, _, _, rows = _weighted_orbital_rows(
            u_chunk, phase[k_chunk], w_chunk, unit, w_env=w_env)
        return phi_acc + (rows @ phi_t).T @ rows

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=4)
def _local_project_program():
    """Project one bounded orbital chunk onto ``tilde_phi`` and accumulate captured weight."""
    def _step(caught, whole, phi_t, w_env, u_chunk, phase, k_chunk, w_chunk, unit):
        x_w, wf, _, _ = _weighted_orbital_rows(
            u_chunk, phase[k_chunk], w_chunk, unit, w_env=w_env)
        g_chunk = x_w @ phi_t                                       # (2, blk, ns, n_local)
        c_add = jnp.sum(wf * _abs2(g_chunk))
        w_add = jnp.sum(wf * _abs2(x_w))
        return caught + c_add, whole + w_add, g_chunk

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
        tp = _orth_tilde_qr(tp, n_local)
        pt = jnp.swapaxes(tp, -1, -2)
        return jnp.matmul(jnp.swapaxes(jnp.matmul(rows_2d, pt), -1, -2), rows_2d)

    tilde_phi = jax.lax.fori_loop(0, 3, _power_step, tilde_phi)

    tilde_phi = _orth_tilde_qr(tilde_phi, n_local)
    phi_t = jnp.swapaxes(tilde_phi, -1, -2)
    g = jnp.matmul(x_w.reshape(a_cnt, -1, n_s), phi_t).reshape(a_cnt, 2, n_i, ns, n_local)
    caught = jnp.sum(wf * _abs2(g), axis=(1, 2, 3, 4))
    whole = jnp.sum(wf * _abs2(x_w), axis=(1, 2, 3, 4))
    left_out = jnp.where(
        whole <= 1.0e-30, 0.0, jnp.maximum(0.0, 1.0 - caught / jnp.maximum(whole, 1.0e-30)))
    return tilde_phi, g, left_out, w_env


@lru_cache(maxsize=16)
def _local_functions_batched_program(n_local: int, real_gamma: bool = False):
    """Fused single-chunk batched local orbital compression across ``a_batch`` atoms."""
    def _run(u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key):
        tilde_phi, g, left_out, _ = _local_functions_batched_body(
            u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key,
            n_local=n_local, real_gamma=real_gamma)
        return tilde_phi, g, left_out

    return jax.jit(_run)


def _stream_local_functions(u_atom, phase_dev, k_of_np, w_basis_np, orb_ids_np, b_dev, unit: float,
                            key, *, n_local: int, block: int, n_s: int):
    """Stream ``u_atom (2, n_i, ns, n_s_in)`` from host in ``<= 256 MiB`` chunks.

    Returns ``(tilde_phi_dev (n_local, n_s), g_dev (2, n_i, ns, n_local), left_out_float)``.
    Avoids ever padding or transferring the full ``u_atom`` monolith to device.
    """
    n_orig, ns, n_s_in = int(u_atom.shape[1]), int(u_atom.shape[2]), int(u_atom.shape[3])
    pad_s = n_s - n_s_in
    w_env = _envelope_weights(b_dev)
    unit_dev = jnp.asarray(float(unit), dtype=jnp.float64)
    u_is_dev = isinstance(u_atom, jax.Array)

    def _pack_chunk(lo: int):
        hi = min(lo + block, n_orig)
        m = hi - lo
        u_sl = u_atom[:, lo:hi]
        if u_is_dev:
            u_d = (u_sl if m == block and pad_s == 0
                   else jnp.pad(u_sl, ((0, 0), (0, block - m), (0, 0), (0, pad_s))))
        elif m == block and pad_s == 0:
            u_d = jnp.asarray(np.ascontiguousarray(u_sl))
        else:
            u_c = np.zeros((2, block, ns, n_s), dtype=u_atom.dtype)
            u_c[:, :m, :, :n_s_in] = u_sl
            u_d = jnp.asarray(u_c)
        if m == block:
            k_c = np.ascontiguousarray(k_of_np[lo:hi], dtype=np.int32)
            w_c = np.ascontiguousarray(w_basis_np[lo:hi], dtype=np.float64)
            id_c = np.ascontiguousarray(orb_ids_np[lo:hi], dtype=np.int32)
        else:
            k_c = np.zeros(block, dtype=np.int32)
            k_c[:m] = k_of_np[lo:hi]
            w_c = np.zeros(block, dtype=np.float64)
            w_c[:m] = w_basis_np[lo:hi]
            id_c = np.zeros(block, dtype=np.int32)
            id_c[:m] = orb_ids_np[lo:hi]
        return (u_d, jnp.asarray(k_c), jnp.asarray(w_c), jnp.asarray(id_c), m)

    sketch_fn = _local_sketch_program(n_local)
    orth_fn = _local_orth_program(n_local)
    power_fn = _local_power_program()
    proj_fn = _local_project_program()

    def _iter_chunks():
        for lo in range(0, n_orig, block):
            pkg = _pack_chunk(lo)
            try:
                yield lo, pkg
            finally:
                for idx_a, arr in enumerate(pkg[:4]):
                    if idx_a == 0 and u_is_dev and pkg[4] == block and pad_s == 0:
                        continue
                    if isinstance(arr, jax.Array) and not arr.is_deleted():
                        arr.delete()

    tilde_phi = jnp.zeros((n_local, n_s), dtype=jnp.float64)
    for _, (u_d, k_d, w_d, id_d, _) in _iter_chunks():
        tilde_phi = sketch_fn(tilde_phi, u_d, phase_dev, k_d, w_d, id_d, w_env, unit_dev, key)

    for _ in range(3):
        tilde_phi = orth_fn(tilde_phi)
        phi_t = tilde_phi.T
        phi_next = jnp.zeros((n_local, n_s), dtype=jnp.float64)
        for _, (u_d, k_d, w_d, _, _) in _iter_chunks():
            phi_next = power_fn(phi_next, phi_t, u_d, phase_dev, k_d, w_d, w_env, unit_dev)
        tilde_phi = phi_next

    tilde_phi = orth_fn(tilde_phi)
    phi_t = tilde_phi.T
    caught = jnp.zeros((), dtype=jnp.float64)
    whole = jnp.zeros((), dtype=jnp.float64)
    g_chunks = []
    for _, (u_d, k_d, w_d, _, m) in _iter_chunks():
        caught, whole, g_c = proj_fn(
            caught, whole, phi_t, w_env, u_d, phase_dev, k_d, w_d, unit_dev)
        g_chunks.append(g_c[:, :m])
    g_dev = g_chunks[0] if len(g_chunks) == 1 else jnp.concatenate(g_chunks, axis=1)

    caught_f, whole_f = float(caught), float(whole)
    left_out = 0.0 if whole_f <= 1.0e-30 else max(0.0, 1.0 - caught_f / whole_f)
    return tilde_phi, g_dev, left_out


def _atom_kernel_body(
    phi, g, w, shift, b, c, n_r,
    *, n_local: int, n_probe: int, rank: int, phi_is_weighted: bool = False, w_env=None,
):
    """Pure traced body of :func:`_atom_kernel_program` and :func:`_sphere_tier_batched_program`.

    Uses direct sphere-space CholQR2 via :func:`_orth_tilde_qr` for ``y0_m``, randomized
    rank-revealing LU grading (``v_s @ om = P L U``) + :func:`distrib_la.batched_chol_qr2`
    on the well-conditioned unit-lower factor ``P L`` (so rank-deficient ``v_s`` still hits
    the BLAS-3 CholQR2 fast path), and non-dilationary direct Rayleigh-Ritz on ``Q_live``
    with a single batched ``eigh_local`` call — eliminating normal-equation ``kappa(f)^2``
    and ``kappa(K)^2`` squaring, ``1/sqrt(ev)`` amplification, and Jordan-Wielandt dilation
    with zero ``gesvdj`` and zero unconditional ``geqrf``.
    """
    from distrib_la import batched_chol_qr2, eigh_local

    batched = (phi.ndim == 3)
    if not batched:
        phi, g, b, c = phi[None], g[None], b[None], c[None]
        if w_env is not None:
            w_env = w_env[None]
    a_cnt, n_s = int(phi.shape[0]), int(phi.shape[-1])
    n_b, n_sets = int(b.shape[1]), int(w.shape[0])
    n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, n_sets))))
    keys = jax.random.split(jax.random.key(7), 2)
    d = _pair_coefficients(shift)
    mixed = d[None, :, 0, :, None, None] * g[:, 0, None] + d[None, :, 1, :, None, None] * g[:, 1, None]
    rest = d[None, :, 1, :, None, None] * g[:, 0, None] + d[None, :, 2, :, None, None] * g[:, 1, None]
    g0c = jnp.conj(g[:, 0]) if jnp.iscomplexobj(g) else g[:, 0]
    g1c = jnp.conj(g[:, 1]) if jnp.iscomplexobj(g) else g[:, 1]
    density = (jnp.einsum("pi,eisa,enitb->epnstab", w, g0c, mixed)
               + jnp.einsum("pi,eisa,enitb->epnstab", w, g1c, rest))
    density_km = _density_to_km(density)
    if phi_is_weighted:
        w_e = _envelope_weights(b) if w_env is None else w_env
        b_eff = _b_tilde(b, w_e)
    else:
        b_eff = b
    f = (phi[:, :, None, :] * b_eff[:, None, :, :]).reshape(a_cnt, -1, n_s)  # (A, m_dim, n_s)
    m_dim = int(f.shape[1])
    f_t = jnp.swapaxes(f, -1, -2)                                       # (A, n_s, m_dim)

    # Single PRNG draw for independent range-finder and residual test probes.
    all_probes = jax.random.normal(keys[1], (n_s, n_pow + _PROBE_TEST), f.dtype)
    probe_vec, v_test = all_probes[:, :n_pow], all_probes[:, n_pow:]

    # Oversampled range-finder + 1 subspace power iteration h_1 = K(Q_0) via CholQR2.
    probe = jnp.matmul(f, probe_vec).reshape(a_cnt, n_local, n_b, n_pow)
    h0 = _kernel_action_batched(density_km, c, probe)                   # (A, set, 3, a, x, n_pow)
    h0_m = h0.reshape(a_cnt, n_sets * 3, m_dim, n_pow)
    v0 = jnp.matmul(f_t[:, None], h0_m)                                 # (A, set*3, n_s, n_pow)
    q0_t = _orth_tilde_qr(jnp.swapaxes(v0, -1, -2), n_pow)              # (A, set*3, n_pow, n_s)
    y0_m = jnp.matmul(f[:, None], jnp.swapaxes(q0_t, -1, -2))           # (A, set*3, m_dim, n_pow)
    y0 = y0_m.reshape(a_cnt, n_sets, 3, n_local, n_b, n_pow)
    h1 = _kernel_action_per_op_batched(density_km, c, y0)
    size = jnp.sqrt(jnp.sum(h1**2, axis=(3, 4, 5), keepdims=True))
    h1 = h1 / jnp.where(size > 0, size, 1.0)
    h = jnp.moveaxis(h1, (3, 4), (1, 2)).reshape(a_cnt, m_dim, -1)      # (A, m_dim, n_cols)
    # Direct sphere-space randomized rank-revealing LU grading + CholQR2 + non-dilationary
    # direct Rayleigh-Ritz on Q_live (single eigh_local, zero Jordan-Wielandt dilation, zero
    # gesvdj). Mixing v_s with isotropic om and factoring v_s @ om = P L U yields a full-rank
    # well-conditioned unit-lower factor P L (|L_ij| <= 1) that hits the BLAS-3 CholQR2 fast
    # path even when v_s is rank-deficient AND orders Q_v by descending singular value so
    # small_all = Q_live^T K Q_live is graded (preventing kappa(K)^2 rounding loss in k_norm^2).
    v = jnp.matmul(f_t, h)                                              # (A, n_s, n_cols)
    v_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
    v_scale = jnp.max(jnp.abs(v), axis=(-2, -1), keepdims=True)
    v_alive = v_fin & (v_scale[..., 0, 0] > jnp.finfo(v.dtype).tiny)
    v_s = jnp.where(
        v_alive[..., None, None],
        v / jnp.where(v_alive[..., None, None], v_scale, 1.0),
        0.0,
    )
    n_cols = int(v_s.shape[-1])
    k_v = min(n_s, n_cols)
    keep = min(k_v, int(rank))
    om = jax.random.normal(jax.random.fold_in(keys[1], 1), (n_cols, k_v), v_s.dtype)
    lu_f, _, perm = jax.lax.linalg.lu(jnp.matmul(v_s, om))              # (A, n_s, k_v), (A, n_s)
    lu_ok = jnp.all(jnp.isfinite(lu_f), axis=(-2, -1))
    l_mat = (
        jnp.where(lu_ok[..., None, None], jnp.tril(lu_f, -1), 0.0)
        + jnp.eye(n_s, k_v, dtype=v_s.dtype)
    )
    a_idx = jnp.arange(a_cnt)[:, None]
    pl = jnp.zeros_like(l_mat).at[a_idx, perm, :].set(l_mat)
    q_v = batched_chol_qr2(pl, return_r=False)                          # (A, n_s, k_v)
    r_v = jnp.matmul(jnp.swapaxes(q_v, -1, -2), v_s)                    # (A, k_v, n_cols)
    r_row_norm = jnp.linalg.norm(r_v, axis=-1)                          # (A, k_v)
    r_max = jnp.max(r_row_norm, axis=-1, keepdims=True)                 # (A, 1)
    col_ok = v_alive[..., None] & (
        r_row_norm > 1.0e-12 * jnp.maximum(r_max, jnp.finfo(r_v.dtype).tiny)
    )
    bad_v = (
        (~v_fin)
        | (~lu_ok)
        | (~jnp.all(jnp.isfinite(q_v), axis=(-2, -1)))
        | (~jnp.all(jnp.isfinite(r_v), axis=(-2, -1)))
    )
    # Keep q_live and small_all finite on bad_v so eigh_local never sees NaN inputs;
    # poison all outputs with NaN for bad_v atoms after Rayleigh-Ritz.
    live_col = (~bad_v)[..., None] & col_ok                             # (A, k_v)
    q_live = jnp.where(live_col[..., None, :], q_v, 0.0)                # (A, n_s, k_v)
    fold_all = jnp.matmul(f, q_live)                                    # (A, m_dim, k_v)
    fold_shape = fold_all.reshape(a_cnt, n_local, n_b, k_v)
    k_fold = _kernel_action_batched(density_km, c, fold_shape)
    small_all = jnp.einsum("eaxr,epkaxq->epkrq", fold_shape, k_fold) / n_r**2
    small_all = 0.5 * (small_all + jnp.swapaxes(small_all, -1, -2))
    small_all = jnp.where(bad_v[..., None, None, None, None], 0.0, small_all)
    size = jnp.sqrt(jnp.sum(small_all**2, axis=(-2, -1), keepdims=True))
    k_norm = (small_all / jnp.where(size > 0, size, 1.0)).reshape(a_cnt, -1, k_v, k_v)
    gram_k = jnp.sum(jnp.matmul(k_norm, k_norm), axis=1)                # (A, k_v, k_v)
    # Stamp distinct negative sentinels on decoupled inactive (~live_col) diagonal slots so
    # dead columns never mix with live nullspace modes or form a degenerate zero block in syevd.
    idx_k = jnp.arange(k_v, dtype=gram_k.dtype)
    sentinel = -(1.0 + idx_k / float(max(k_v, 1)))
    eye_k = jnp.eye(k_v, dtype=jnp.bool_)
    gram_safe = jnp.where((~live_col)[..., :, None] & eye_k, sentinel[None, :, None], gram_k)
    ev_all, u_all = eigh_local(gram_safe)
    ev_k = ev_all[..., ::-1][..., :keep]                                # (A, keep)
    ev_k = jnp.where((ev_k < 0.0) & jnp.isfinite(ev_k), 0.0, ev_k)
    u_k = u_all[..., ::-1][..., :keep]                                  # (A, k_v, keep)
    basis_out = jnp.matmul(q_live, u_k)                                 # (A, n_s, keep)
    kernel_out = jnp.einsum("ear,epkab,ebq->epkrq", u_k, small_all, u_k)
    fold_2d = jnp.matmul(fold_all, u_k)                                 # (A, m_dim, keep)
    if keep < int(rank):
        pad_r = int(rank) - keep
        basis_out = jnp.pad(basis_out, ((0, 0), (0, 0), (0, pad_r)))
        fold_2d = jnp.pad(fold_2d, ((0, 0), (0, 0), (0, pad_r)))
        ev_k = jnp.pad(ev_k, ((0, 0), (0, pad_r)))
        kernel_out = jnp.pad(
            kernel_out, ((0, 0), (0, 0), (0, 0), (0, pad_r), (0, pad_r)))

    # Independent test-probe residual check via direct sphere-space residual
    # ||f^T h_test - basis (fold^T h_test)||_F / ||f^T h_test||_F (machine-precision floor).
    h_test = _kernel_action_batched(
        density_km, c, jnp.matmul(f, v_test).reshape(a_cnt, n_local, n_b, _PROBE_TEST))
    h_test_m = h_test.reshape(a_cnt, n_sets * 3, m_dim, _PROBE_TEST)
    kv_test = jnp.matmul(f_t[:, None], h_test_m)
    c_proj = jnp.matmul(jnp.swapaxes(fold_2d, -1, -2)[:, None], h_test_m)
    res_test = kv_test - jnp.matmul(basis_out[:, None], c_proj)
    err_den = jnp.sum(kv_test ** 2, axis=(-2, -1))
    err_num = jnp.sum(res_test ** 2, axis=(-2, -1))
    kernel_err = jnp.sqrt(jnp.max(jnp.where(
        err_den > 1.0e-30, err_num / jnp.maximum(err_den, 1.0e-30), 0.0), axis=-1))

    fold_out = fold_2d.reshape(a_cnt, n_local, n_b, int(rank))
    basis_out = jnp.where(bad_v[..., None, None], jnp.nan, basis_out)
    kernel_out = jnp.where(bad_v[..., None, None, None, None], jnp.nan, kernel_out)
    ev_out = jnp.where(bad_v[..., None], jnp.nan, ev_k)
    fold_out = jnp.where(bad_v[..., None, None, None], jnp.nan, fold_out)
    kernel_err = jnp.where(bad_v, jnp.nan, kernel_err)
    if not batched:
        return dict(
            basis=basis_out[0], kernel=kernel_out[0], weight=ev_out[0],
            fold=fold_out[0], kernel_err=kernel_err[0],
        )
    return dict(
        basis=basis_out, kernel=kernel_out, weight=ev_out,
        fold=fold_out, kernel_err=kernel_err,
    )


@lru_cache(maxsize=8)
def _atom_kernel_program(n_local: int, n_probe: int, rank: int, phi_is_weighted: bool = False):
    """``K_kappa`` of one atom (2D ``phi``) or ``a_batch`` atoms (3D ``phi``) from ``g``."""
    def _run(phi, g, w, shift, b, c, n_r):
        return _atom_kernel_body(
            phi, g, w, shift, b, c, n_r,
            n_local=n_local, n_probe=n_probe, rank=rank, phi_is_weighted=phi_is_weighted)

    return jax.jit(_run)


@dataclass(frozen=True)
class OwnAtoms:
    """Stacked device representation of a rank's own atoms passed to :func:`sphere_kernels`."""

    numbers: tuple                      # global atom numbers (None for padded slots)
    index: np.ndarray                   # (n_own, n_s) int32
    position: np.ndarray                # (n_own, n_s, 3) float64
    b: jax.Array                        # (n_own, 3*n_beta, n_s) float64 or complex128
    c: jax.Array                        # (n_own, 3, ns, ns, 3*n_beta, 3*n_beta) complex128


@dataclass(frozen=True)
class AtomStates:
    """What a rank keeps of its own atoms to evaluate single states later.

    ``g``, ``fold``, and ``c`` are kept stacked on device (``(n_own, ...)``) during the band
    tail stage (spilled to host in :meth:`gw.band_tail_crystal.Crystal.to_host`), while also
    accepting legacy per-atom lists for unit tests.
    """

    own: tuple                          # global atom numbers (None: a repeat, not counted)
    g: object                           # (n_own, 2, i, spin, a) or list of (2, i, spin, a)
    fold: object                        # (n_own, a, x, r) or list of (a, x, r)
    c: object                           # (n_own, 3, spin, spin, x, y) or list
    shift: np.ndarray                   # (i,): e_ref - eps
    n_r: int


def _sphere_tier_metrics_body(live_mask, weight, basis, kernel, lo, kerr, tol):
    """Pure traced cross-rank-identical tier metrics ``[not_finite, need, left_out, k_err]``."""
    w_fin = jnp.all(jnp.where(live_mask[:, None], jnp.isfinite(weight), True))
    b_fin = jnp.all(jnp.where(live_mask[:, None, None], jnp.isfinite(basis), True))
    k_fin = jnp.all(jnp.where(live_mask[:, None, None, None, None], jnp.isfinite(kernel), True))
    lo_fin = jnp.all(jnp.where(live_mask, jnp.isfinite(lo), True))
    ke_fin = jnp.all(jnp.where(live_mask, jnp.isfinite(kerr), True))
    not_finite = ~(w_fin & b_fin & k_fin & lo_fin & ke_fin)
    # Mask non-finite entries before pmax reductions so NaN cannot poison cross-rank pmax;
    # not_finite still faithfully catches any non-finite value on live atoms.
    w_safe = jnp.where(jnp.isfinite(weight), weight, 0.0)
    need_per = jnp.sum(w_safe > (tol ** 2) * w_safe[:, :1], axis=1)
    lo_safe = jnp.where(jnp.isfinite(lo), lo, 0.0)
    ke_safe = jnp.where(jnp.isfinite(kerr), kerr, 0.0)
    need_loc = jnp.max(jnp.where(live_mask, need_per, 1))
    lo_loc = jnp.max(jnp.where(live_mask, lo_safe, 0.0))
    ke_loc = jnp.max(jnp.where(live_mask, ke_safe, 0.0))
    return jnp.stack([
        not_finite.astype(jnp.float64),
        need_loc.astype(jnp.float64),
        lo_loc.astype(jnp.float64),
        ke_loc.astype(jnp.float64),
    ])


@lru_cache(maxsize=2)
def _sphere_tier_metrics_program():
    """Fused cross-rank-identical tier convergence metrics (all 4 reduce via ``max``)."""
    return jax.jit(_sphere_tier_metrics_body)


@lru_cache(maxsize=16)
def _sphere_tier_batched_program(
    n_local: int, n_probe: int, rank: int, real_gamma: bool, with_metrics: bool,
):
    """Single-JIT fused local orbital compression + atom kernel (+ tier metrics when 1 batch)."""
    if with_metrics:
        def _run_full(
            u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, c_batch,
            w, shift, n_r, unit, key, live_mask, tol,
        ):
            tilde_phi, g_b, lo_b, w_env = _local_functions_batched_body(
                u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key,
                n_local=n_local, real_gamma=real_gamma)
            out = _atom_kernel_body(
                tilde_phi, g_b, w, shift, b_batch, c_batch, n_r,
                n_local=n_local, n_probe=n_probe, rank=rank,
                phi_is_weighted=True, w_env=w_env)
            metrics = _sphere_tier_metrics_body(
                live_mask, out["weight"], out["basis"], out["kernel"],
                lo_b, out["kernel_err"], tol)
            return out["basis"], out["kernel"], out["fold"], g_b, metrics

        return jax.jit(_run_full)

    def _run_batch(
        u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, c_batch,
        w, shift, n_r, unit, key,
    ):
        tilde_phi, g_b, lo_b, w_env = _local_functions_batched_body(
            u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key,
            n_local=n_local, real_gamma=real_gamma)
        out = _atom_kernel_body(
            tilde_phi, g_b, w, shift, b_batch, c_batch, n_r,
            n_local=n_local, n_probe=n_probe, rank=rank,
            phi_is_weighted=True, w_env=w_env)
        return (out["basis"], out["kernel"], out["weight"],
                out["fold"], g_b, out["kernel_err"], lo_b)

    return jax.jit(_run_batch)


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
    ranks = max(1, int(mesh.size) // max(1, n_local))
    if ranks == 1:
        return np.asarray(arr_dev)
    if n_local == 1:
        from common.collectives import put_local_device_shards
        axes = tuple(mesh.axis_names)
        spec = P(axes, *((None,) * arr_dev.ndim))
        sharded = put_local_device_shards(
            (int(mesh.size), *arr_dev.shape), NamedSharding(mesh, spec),
            [(local_devs[0], arr_dev[None])])
        prog = _reduce_max_vec_program(mesh) if op == "max" else _reduce_sum_vec_program(mesh)
        out = prog(sharded)
        res = np.asarray(out.addressable_data(0))
        if not out.is_deleted():
            out.delete()
        return res
    if op == "max":
        from common.collectives import all_gather_processes
        return np.max(np.asarray(all_gather_processes(np.asarray(arr_dev))), axis=0)
    from common.collectives import psum_replicate
    return np.asarray(psum_replicate(np.ascontiguousarray(np.asarray(arr_dev)), mesh))


@lru_cache(maxsize=2)
def _c_real_bounds_program():
    """Max |imag| and |real| of live atoms' ``c`` (for agreed float64 AtomStates.c downcast)."""
    def _run(c_all, live_mask):
        mask = live_mask[:, None, None, None, None, None]
        c_live = jnp.where(mask, c_all, 0.0)
        if int(c_live.size) == 0:
            return jnp.array([0.0, 1.0], dtype=jnp.float64)
        im_safe = jnp.where(jnp.isfinite(c_live.imag), jnp.abs(c_live.imag), jnp.inf)
        re_safe = jnp.where(jnp.isfinite(c_live.real), jnp.abs(c_live.real), 0.0)
        return jnp.stack([jnp.max(im_safe), jnp.max(re_safe)])

    return jax.jit(_run)


@lru_cache(maxsize=2)
def _c_real_part_program():
    return jax.jit(lambda c_all: c_all.real)


def _wyckoff_prep_own_body(phi, g, w, shift, b, c, live_mask, *, w_env=None):
    """Pure traced star-weighted ``density_km_own``, ``f_own``, and live-masked ``c_safe``."""
    a_cnt, n_s = int(phi.shape[0]), int(phi.shape[-1])
    d = _pair_coefficients(shift)
    mixed = d[None, :, 0, :, None, None] * g[:, 0, None] + d[None, :, 1, :, None, None] * g[:, 1, None]
    rest = d[None, :, 1, :, None, None] * g[:, 0, None] + d[None, :, 2, :, None, None] * g[:, 1, None]
    g0c = jnp.conj(g[:, 0]) if jnp.iscomplexobj(g) else g[:, 0]
    g1c = jnp.conj(g[:, 1]) if jnp.iscomplexobj(g) else g[:, 1]
    density = (jnp.einsum("pi,eisa,enitb->epnstab", w, g0c, mixed)
               + jnp.einsum("pi,eisa,enitb->epnstab", w, g1c, rest))
    density_km = _density_to_km(density)
    w_e = _envelope_weights(b) if w_env is None else w_env
    b_eff = _b_tilde(b, w_e)
    f = (phi[:, :, None, :] * b_eff[:, None, :, :]).reshape(a_cnt, -1, n_s)
    mask_f = live_mask[:, None, None]
    mask_d = live_mask[:, None, None, None, None, None, None, None]
    mask_c = live_mask[:, None, None, None, None, None]
    return jnp.where(mask_d, density_km, 0.0), jnp.where(mask_f, f, 0.0), jnp.where(mask_c, c, 0.0)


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
    return (
        mask_s.reshape(n_tiles, kc),
        perm_s.reshape(n_tiles, kc, n_s),
        fperm_s.reshape(n_tiles, kc, n_s),
        n_tiles,
        kc,
    )


def _wyckoff_apply_all_body(
    v, density_km_own, c_safe, f_own, slot_idx, op_mask, op_perm, op_fperm, inv_n_spatial,
    *, n_local: int, k_chunk: int,
):
    """Slot-batched BLAS-3 GEMM local sum of ``Pi_{s,a0} K_star^{(b)} Pi_{s,a0}^T V``."""
    n_sets = int(density_km_own.shape[1])
    n_op = n_sets * 3
    n_b = int(c_safe.shape[4])
    m_dim = int(f_own.shape[1])
    n_s, n_cols = int(v.shape[0]), int(v.shape[1])
    n_slots = int(slot_idx.shape[0])

    def _slot_step(acc, item):
        slot, mask_s, perm_s, fperm_s = item
        f_b = f_own[slot]                                           # (m_dim, n_s)
        d_b = density_km_own[slot][None]                            # (1, n_sets, 3, 3, ns, ns, a, b)
        c_b = c_safe[slot][None]                                    # (1, 3, ns, ns, n_b, n_b)
        m_t, p_t, fp_t, n_tiles, kc = _wyckoff_pad_k_tiles(mask_s, perm_s, fperm_s, k_chunk)
        k_offs = jnp.arange(kc, dtype=jnp.int32)[None, :]

        def _tile_step(acc_t, tile):
            m_c, p_c, fp_c = tile                                   # (kc,), (kc, n_s), (kc, n_s)
            v_2d = jnp.take(v, fp_c.T, axis=0).reshape(n_s, kc * n_cols)
            y_2d = jnp.matmul(f_b, v_2d)                            # (m_dim, kc * n_cols)
            h_b = _kernel_action_batched(
                d_b, c_b, y_2d.reshape(1, n_local, n_b, kc * n_cols))[0]
            h_m = h_b.reshape(n_op, m_dim, kc * n_cols)
            w_b = jnp.matmul(f_b.T[None], h_m)                      # (n_op, n_s, kc * n_cols)
            w_flat = w_b.reshape(n_op, n_s * kc, n_cols)
            flat_idx = p_c.T * kc + k_offs                          # (n_s, kc)
            delta = jnp.sum(
                jnp.where(m_c[None, None, :, None], jnp.take(w_flat, flat_idx, axis=1), 0.0),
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
    return acc * inv_n_spatial


def _wyckoff_apply_per_op_body(
    v_op, density_km_own, c_safe, f_own, slot_idx, op_mask, op_perm, op_fperm, inv_n_spatial,
    *, n_local: int, k_chunk: int,
):
    """Slot-batched BLAS-3 GEMM local per-(set, kappa) sum ``Pi_{s,a0} K_star^{(b)} Pi_{s,a0}^T V_op``."""
    n_sets = int(density_km_own.shape[1])
    n_op = n_sets * 3
    n_b = int(c_safe.shape[4])
    m_dim = int(f_own.shape[1])
    n_s, n_pow = int(v_op.shape[2]), int(v_op.shape[3])
    n_slots = int(slot_idx.shape[0])
    v_flat = v_op.reshape(n_op, n_s, n_pow)

    def _slot_step(acc, item):
        slot, mask_s, perm_s, fperm_s = item
        f_b = f_own[slot]                                           # (m_dim, n_s)
        d_b = density_km_own[slot][None]                            # (1, n_sets, 3, 3, ns, ns, a, b)
        c_b = c_safe[slot][None]                                    # (1, 3, ns, ns, n_b, n_b)
        m_t, p_t, fp_t, n_tiles, kc = _wyckoff_pad_k_tiles(mask_s, perm_s, fperm_s, k_chunk)
        k_offs = jnp.arange(kc, dtype=jnp.int32)[None, :]

        def _tile_step(acc_t, tile):
            m_c, p_c, fp_c = tile                                   # (kc,), (kc, n_s), (kc, n_s)
            v_b = jnp.take(v_flat, fp_c.T, axis=1).reshape(n_op, n_s, kc * n_pow)
            y_b = jnp.matmul(f_b[None], v_b).reshape(1, n_sets, 3, n_local, n_b, kc * n_pow)
            h_b = _kernel_action_per_op_batched(d_b, c_b, y_b)[0]
            h_m = h_b.reshape(n_op, m_dim, kc * n_pow)
            w_b = jnp.matmul(f_b.T[None], h_m)                      # (n_op, n_s, kc * n_pow)
            w_flat = w_b.reshape(n_op, n_s * kc, n_pow)
            flat_idx = p_c.T * kc + k_offs                          # (n_s, kc)
            delta = jnp.sum(
                jnp.where(m_c[None, None, :, None], jnp.take(w_flat, flat_idx, axis=1), 0.0),
                axis=2,
            )
            return acc_t + delta, None

        if n_tiles == 1:
            acc, _ = _tile_step(acc, (m_t[0], p_t[0], fp_t[0]))
        else:
            acc, _ = jax.lax.scan(_tile_step, acc, (m_t, p_t, fp_t))
        return acc, None

    init = jnp.zeros((n_op, n_s, n_pow), dtype=jnp.float64)
    if n_slots == 1:
        acc, _ = _slot_step(init, (slot_idx[0], op_mask[0], op_perm[0], op_fperm[0]))
    else:
        acc, _ = jax.lax.scan(_slot_step, init, (slot_idx, op_mask, op_perm, op_fperm))
    return (acc * inv_n_spatial).reshape(n_sets, 3, n_s, n_pow)


def _wyckoff_orth_q0_body(v0, n_sets: int, n_pow: int):
    """CholQR2 orthonormalize range-finder output ``v0 (n_sets*3, n_s, n_pow)``."""
    n_s = int(v0.shape[1])
    q0_t = _orth_tilde_qr(jnp.swapaxes(v0, -1, -2), n_pow)
    return jnp.swapaxes(q0_t, -1, -2).reshape(n_sets, 3, n_s, n_pow)


def _wyckoff_range_q_body(v1, om):
    """LU-graded CholQR2 range basis ``q_live (n_s, k_v)`` from ``v1 (n_sets, 3, n_s, n_pow)``."""
    from distrib_la import batched_chol_qr2

    size = jnp.sqrt(jnp.sum(v1 ** 2, axis=(2, 3), keepdims=True))
    v1_n = v1 / jnp.where(size > 0.0, size, 1.0)
    n_s = int(v1_n.shape[2])
    v = jnp.moveaxis(v1_n, 2, 0).reshape(n_s, -1)                  # (n_s, n_cols)
    v_fin = jnp.all(jnp.isfinite(v))
    v_scale = jnp.max(jnp.abs(v))
    v_alive = v_fin & (v_scale > jnp.finfo(v.dtype).tiny)
    v_s = jnp.where(v_alive, v / jnp.where(v_alive, v_scale, 1.0), 0.0)
    k_v = int(om.shape[1])
    lu_f, _, perm = jax.lax.linalg.lu(jnp.matmul(v_s, om))
    lu_ok = jnp.all(jnp.isfinite(lu_f))
    l_mat = jnp.where(lu_ok, jnp.tril(lu_f, -1), 0.0) + jnp.eye(n_s, k_v, dtype=v_s.dtype)
    pl = jnp.zeros_like(l_mat).at[perm, :].set(l_mat)
    q_v = batched_chol_qr2(pl[None], return_r=False)[0]             # (n_s, k_v)
    r_v = jnp.matmul(q_v.T, v_s)                                    # (k_v, n_cols)
    r_row_norm = jnp.linalg.norm(r_v, axis=-1)
    r_max = jnp.max(r_row_norm)
    col_ok = v_alive & (
        r_row_norm > 1.0e-12 * jnp.maximum(r_max, jnp.finfo(r_v.dtype).tiny)
    )
    bad_v = (
        (~v_fin)
        | (~lu_ok)
        | (~jnp.all(jnp.isfinite(q_v)))
        | (~jnp.all(jnp.isfinite(r_v)))
    )
    live_col = (~bad_v) & col_ok
    q_live = jnp.where(live_col[None, :], q_v, 0.0)
    return q_live, live_col, bad_v


def _wyckoff_rayleigh_ritz_body(q_live, kv_all, live_col, bad_v, n_r, n_sets: int, rank: int):
    """Direct Rayleigh-Ritz on ``q_live`` and independent test-probe residual check."""
    from distrib_la import eigh_local

    n_s, k_v = int(q_live.shape[0]), int(q_live.shape[1])
    keep = min(k_v, int(rank))
    kv_q = kv_all[:, :, :k_v].reshape(n_sets, 3, n_s, k_v)
    kv_test = kv_all[:, :, k_v:]                                    # (n_sets * 3, n_s, _PROBE_TEST)
    small_all = jnp.einsum("sr,pkst->pkrt", q_live, kv_q) / (n_r ** 2)
    small_all = 0.5 * (small_all + jnp.swapaxes(small_all, -1, -2))
    small_all = jnp.where(bad_v, 0.0, small_all)
    size = jnp.sqrt(jnp.sum(small_all ** 2, axis=(-2, -1), keepdims=True))
    k_norm = (small_all / jnp.where(size > 0.0, size, 1.0)).reshape(-1, k_v, k_v)
    gram_k = jnp.sum(jnp.matmul(k_norm, k_norm), axis=0)
    idx_k = jnp.arange(k_v, dtype=gram_k.dtype)
    sentinel = -(1.0 + idx_k / float(max(k_v, 1)))
    eye_k = jnp.eye(k_v, dtype=jnp.bool_)
    gram_safe = jnp.where((~live_col)[:, None] & eye_k, sentinel[:, None], gram_k)
    ev_all, u_all = eigh_local(gram_safe)
    ev_k = ev_all[::-1][:keep]
    ev_k = jnp.where((ev_k < 0.0) & jnp.isfinite(ev_k), 0.0, ev_k)
    u_k = u_all[:, ::-1][:, :keep]
    basis_out = jnp.matmul(q_live, u_k)                             # (n_s, keep)
    kernel_out = jnp.einsum("ar,pkab,bq->pkrq", u_k, small_all, u_k)
    if keep < int(rank):
        pad_r = int(rank) - keep
        basis_out = jnp.pad(basis_out, ((0, 0), (0, pad_r)))
        ev_k = jnp.pad(ev_k, (0, pad_r))
        kernel_out = jnp.pad(kernel_out, ((0, 0), (0, 0), (0, pad_r), (0, pad_r)))
    c_proj = jnp.matmul(basis_out.T[None], kv_test)
    res_test = kv_test - jnp.matmul(basis_out[None], c_proj)
    err_den = jnp.sum(kv_test ** 2, axis=(-2, -1))
    err_num = jnp.sum(res_test ** 2, axis=(-2, -1))
    kernel_err = jnp.sqrt(jnp.max(jnp.where(
        err_den > 1.0e-30, err_num / jnp.maximum(err_den, 1.0e-30), 0.0)))
    basis_out = jnp.where(bad_v, jnp.nan, basis_out)
    kernel_out = jnp.where(bad_v, jnp.nan, kernel_out)
    ev_out = jnp.where(bad_v, jnp.nan, ev_k)
    kernel_err = jnp.where(bad_v, jnp.nan, kernel_err)
    return basis_out, kernel_out, ev_out, kernel_err


def _wyckoff_rep_live_rank_body(w_r, tol):
    """Multiplet-closed live rank for one Wyckoff rep ``w_r (rank,)`` (zero loops)."""
    rank_i = int(w_r.shape[0])
    if rank_i == 0:
        return jnp.asarray(0, dtype=jnp.int32)
    w_safe = jnp.where(jnp.isfinite(w_r), w_r, 0.0)
    w_max = w_safe[0]
    has_pos = w_max > 0.0
    r0 = jnp.maximum(
        jnp.sum(w_safe > (tol * tol) * w_max).astype(jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
    )
    if rank_i == 1:
        return jnp.where(has_pos, r0, jnp.asarray(0, dtype=jnp.int32))
    w_prev = w_safe[:-1]
    w_curr = w_safe[1:]
    link_tail = (w_curr > 1.0e-12 * w_max) & (
        jnp.abs(w_prev - w_curr) <= 1.0e-3 * jnp.maximum(w_prev, 1.0e-30)
    )
    link = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), link_tail], axis=0)
    stops = (jnp.arange(rank_i, dtype=jnp.int32) >= r0) & (~link)
    r_closed = jnp.where(
        jnp.any(stops),
        jnp.argmax(stops).astype(jnp.int32),
        jnp.asarray(rank_i, dtype=jnp.int32),
    )
    return jnp.where(has_pos, r_closed, jnp.asarray(0, dtype=jnp.int32))


def _wyckoff_tier_body(
    *,
    axes,
    n_local: int,
    n_probe: int,
    rank: int,
    n_sets: int,
    real_gamma: bool,
    k_chunk: int,
    single_chunk: bool,
    local_inputs,
    b_own,
    c_own,
    live_own,
    own_rep_idx,
    own_from_rep_perm,
    op_slot_idx,
    op_mask,
    op_perm,
    op_fperm,
    w,
    shift,
    n_r,
    inv_n_spatial,
    tol,
    rep_counts,
):
    """Single fused traced body for one Wyckoff tier (shared by ``shard_map`` and local ``jit``)."""
    local_key, probe_key = jax.random.split(jax.random.key(7), 2)
    if jnp.iscomplexobj(b_own):
        nb_third = int(b_own.shape[1]) // 3
        if int(b_own.size) > 0 and nb_third > 0:
            im_max = jnp.max(jnp.abs(b_own[:, :nb_third].imag))
            re_max = jnp.max(jnp.abs(b_own.real))
            nonreal_b_loc = (im_max > 1.0e-6 * re_max).astype(jnp.float64)
        else:
            nonreal_b_loc = jnp.asarray(0.0, dtype=jnp.float64)
        b_real = b_own.real
    else:
        nonreal_b_loc = jnp.asarray(0.0, dtype=jnp.float64)
        b_real = b_own

    if single_chunk:
        u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, unit = local_inputs
        n_s_target = int(pos_own.shape[-2])
        if int(u_batch.shape[-1]) < n_s_target:
            u_batch = jnp.pad(
                u_batch,
                ((0, 0), (0, 0), (0, 0), (0, 0), (0, n_s_target - int(u_batch.shape[-1]))),
            )
        tp_own, g_own, lo_own, w_env = _local_functions_batched_body(
            u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, b_real, unit, local_key,
            n_local=n_local, real_gamma=real_gamma,
        )
    else:
        tp_own, g_own, lo_own = local_inputs
        w_env = None

    density_km_own, f_own, c_safe = _wyckoff_prep_own_body(
        tp_own, g_own, w, shift, b_real, c_own, live_own, w_env=w_env,
    )
    n_own, n_b, n_s = int(b_real.shape[0]), int(b_real.shape[1]), int(b_real.shape[2])
    n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, int(n_sets)))))
    n_cols = int(n_sets) * 3 * n_pow
    k_v = min(n_s, n_cols)
    all_probes = jax.random.normal(probe_key, (n_s, n_pow + _PROBE_TEST), jnp.float64)
    probe_vec, v_test = all_probes[:, :n_pow], all_probes[:, n_pow:]
    om = jax.random.normal(jax.random.fold_in(probe_key, 1), (n_cols, k_v), jnp.float64)

    if axes is not None:
        from lxkit import ordered_psum

        def _all_sum(x):
            return ordered_psum(x, axes)
    else:
        def _all_sum(x):
            return x

    def _rep_step(_, rep_tables):
        sl_idx, m_rep, p_rep, fp_rep = rep_tables
        v0_loc = _wyckoff_apply_all_body(
            probe_vec, density_km_own, c_safe, f_own,
            sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk,
        )
        v0 = _all_sum(v0_loc)
        q0 = _wyckoff_orth_q0_body(v0, n_sets, n_pow)
        v1_loc = _wyckoff_apply_per_op_body(
            q0, density_km_own, c_safe, f_own,
            sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk,
        )
        v1 = _all_sum(v1_loc)
        q_live, live_col, bad_v = _wyckoff_range_q_body(v1, om)
        q_and_test = jnp.concatenate([q_live, v_test], axis=1)
        kv_loc = _wyckoff_apply_all_body(
            q_and_test, density_km_own, c_safe, f_own,
            sl_idx, m_rep, p_rep, fp_rep, inv_n_spatial,
            n_local=n_local, k_chunk=k_chunk,
        )
        kv_all = _all_sum(kv_loc)
        b_rep, k_rep, ev_rep, ke_rep = _wyckoff_rayleigh_ritz_body(
            q_live, kv_all, live_col, bad_v, n_r, n_sets, rank,
        )
        return None, (b_rep, k_rep, ev_rep, ke_rep)

    n_reps = int(op_slot_idx.shape[0])
    if n_reps == 1:
        _, (b0, k0, w0, ke0) = _rep_step(None, (op_slot_idx[0], op_mask[0], op_perm[0], op_fperm[0]))
        b_reps, k_reps, w_reps, ke_reps = b0[None], k0[None], w0[None], ke0[None]
    else:
        _, (b_reps, k_reps, w_reps, ke_reps) = jax.lax.scan(
            _rep_step, None, (op_slot_idx, op_mask, op_perm, op_fperm),
        )

    lo_live_fin = jnp.all(jnp.where(live_own, jnp.isfinite(lo_own), True))
    lo_safe = jnp.where(live_own & jnp.isfinite(lo_own), lo_own, 0.0)
    lo_loc = jnp.max(lo_safe) if int(lo_safe.size) > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    reps_fin = (
        jnp.all(jnp.isfinite(b_reps))
        & jnp.all(jnp.isfinite(k_reps))
        & jnp.all(jnp.isfinite(w_reps))
        & jnp.all(jnp.isfinite(ke_reps))
    )
    not_fin = (~(lo_live_fin & reps_fin)).astype(jnp.float64)
    if jnp.iscomplexobj(c_safe):
        if int(c_safe.size) > 0:
            c_im_loc = jnp.max(jnp.where(jnp.isfinite(c_safe.imag), jnp.abs(c_safe.imag), jnp.inf))
            c_re_loc = jnp.max(jnp.where(jnp.isfinite(c_safe.real), jnp.abs(c_safe.real), 0.0))
        else:
            c_im_loc = jnp.asarray(0.0, dtype=jnp.float64)
            c_re_loc = jnp.asarray(1.0, dtype=jnp.float64)
        c_real_own = c_own.real
    else:
        c_im_loc = jnp.asarray(0.0, dtype=jnp.float64)
        c_re_loc = jnp.asarray(1.0, dtype=jnp.float64)
        c_real_own = c_own

    if axes is not None:
        is_root = jnp.asarray(True)
        for ax in axes:
            is_root = is_root & (jax.lax.axis_index(ax) == 0)
        b_reps, k_reps, w_reps, ke_reps = jax.lax.psum(
            jax.tree.map(
                lambda a: jnp.where(is_root, a, jnp.zeros_like(a)),
                (b_reps, k_reps, w_reps, ke_reps),
            ),
            axes,
        )  # exact-reduce: root-rank broadcast (single nonzero owner)
        red_all = jax.lax.pmax(jnp.stack([nonreal_b_loc, not_fin, lo_loc, c_im_loc, c_re_loc]), axes)
        nonreal_b, any_nonfinite, lo_max, c_im_max, c_re_max = (
            red_all[0], red_all[1], red_all[2], red_all[3], red_all[4],
        )
    else:
        nonreal_b, any_nonfinite, lo_max, c_im_max, c_re_max = (
            nonreal_b_loc, not_fin, lo_loc, c_im_loc, c_re_loc,
        )

    # Close any degenerate multiplet of gram_k on each Wyckoff rep so span(B_full[a0])
    # is strictly G_{a0}-invariant (zero splitting of site-symmetry irreps).
    rep_live_ranks = jax.vmap(lambda wr: _wyckoff_rep_live_rank_body(wr, tol))(w_reps)
    need_f = jnp.maximum(jnp.max(rep_live_ranks), jnp.asarray(1, dtype=jnp.int32)).astype(jnp.float64)
    ke_safe = jnp.where(jnp.isfinite(ke_reps), ke_reps, 0.0)
    k_err_f = jnp.max(ke_safe) if int(ke_safe.size) > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    stats_vec = jnp.stack([nonreal_b, any_nonfinite, lo_max, need_f, k_err_f, c_im_max, c_re_max])

    s_idx = jnp.arange(n_s, dtype=jnp.int32)[None, :, None]
    r_idx = jnp.arange(int(rank), dtype=jnp.int32)[None, None, :]
    b_mask = (s_idx < rep_counts[:, None, None]) & (r_idx < rep_live_ranks[:, None, None])
    b_reps_clean = jnp.where(b_mask, b_reps, 0.0)
    r_mask_1d = jnp.arange(int(rank), dtype=jnp.int32)[None, :] < rep_live_ranks[:, None]
    k_mask = r_mask_1d[:, None, None, :, None] & r_mask_1d[:, None, None, None, :]
    k_reps_clean = jnp.where(k_mask, k_reps, 0.0)

    def _own_basis(ri, perm_a, live_a):
        return jnp.where(live_a, b_reps_clean[ri, perm_a, :], 0.0)

    basis_own = jax.vmap(_own_basis)(own_rep_idx, own_from_rep_perm, live_own)
    fold_own_full = jnp.matmul(f_own, basis_own).reshape(n_own, int(n_local), n_b, int(rank))
    return b_reps_clean, k_reps_clean, stats_vec, fold_own_full, g_own, c_real_own


@lru_cache(maxsize=16)
def _wyckoff_tier_local_program(
    n_local: int,
    n_probe: int,
    rank: int,
    n_sets: int,
    real_gamma: bool,
    k_chunk: int,
    single_chunk: bool,
):
    """Single-JIT fused Wyckoff sphere-kernel program for single-rank runs (``ranks == 1``)."""
    if single_chunk:
        def _run_sc(
            u_batch, pos_own, b_own, c_own, live_own, own_rep_idx, own_from_rep_perm,
            op_slot_idx, op_mask, op_perm, op_fperm,
            k_crys, k_of, w_basis, orb_ids, w, shift, n_r, unit, inv_n_spatial, tol, rep_counts,
        ):
            return _wyckoff_tier_body(
                axes=None, n_local=n_local, n_probe=n_probe, rank=rank, n_sets=n_sets,
                real_gamma=real_gamma, k_chunk=k_chunk, single_chunk=True,
                local_inputs=(u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, unit),
                b_own=b_own, c_own=c_own, live_own=live_own,
                own_rep_idx=own_rep_idx, own_from_rep_perm=own_from_rep_perm,
                op_slot_idx=op_slot_idx, op_mask=op_mask, op_perm=op_perm, op_fperm=op_fperm,
                w=w, shift=shift, n_r=n_r, inv_n_spatial=inv_n_spatial, tol=tol, rep_counts=rep_counts,
            )

        return jax.jit(_run_sc)

    def _run_pre(
        tp_own, g_own, lo_own, b_own, c_own, live_own, own_rep_idx, own_from_rep_perm,
        op_slot_idx, op_mask, op_perm, op_fperm,
        w, shift, n_r, inv_n_spatial, tol, rep_counts,
    ):
        return _wyckoff_tier_body(
            axes=None, n_local=n_local, n_probe=n_probe, rank=rank, n_sets=n_sets,
            real_gamma=real_gamma, k_chunk=k_chunk, single_chunk=False,
            local_inputs=(tp_own, g_own, lo_own),
            b_own=b_own, c_own=c_own, live_own=live_own,
            own_rep_idx=own_rep_idx, own_from_rep_perm=own_from_rep_perm,
            op_slot_idx=op_slot_idx, op_mask=op_mask, op_perm=op_perm, op_fperm=op_fperm,
            w=w, shift=shift, n_r=n_r, inv_n_spatial=inv_n_spatial, tol=tol, rep_counts=rep_counts,
        )

    return jax.jit(_run_pre)


@lru_cache(maxsize=16)
def _wyckoff_tier_shard_program(
    mesh,
    n_local: int,
    n_probe: int,
    rank: int,
    n_sets: int,
    real_gamma: bool,
    k_chunk: int,
    single_chunk: bool,
):
    """Single-``shard_map`` fused Wyckoff sphere-kernel program across all ranks of ``mesh``."""
    axes = tuple(mesh.axis_names)
    p1 = P(axes)
    p2 = P(axes, None)
    p3 = P(axes, None, None)
    p4 = P(axes, None, None, None)
    p5 = P(axes, None, None, None, None)
    p6 = P(axes, None, None, None, None, None)
    out_specs = (P(), P(), P(), p4, p5, p6)

    if single_chunk:
        in_specs = (
            p5, p3, p3, p6, p1, p1, p2,
            p2, p3, p4, p4,
            P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(),
        )

        def _run_sc(
            u_batch, pos_own, b_own, c_own, live_own, own_rep_idx, own_from_rep_perm,
            op_slot_idx, op_mask, op_perm, op_fperm,
            k_crys, k_of, w_basis, orb_ids, w, shift, n_r, unit, inv_n_spatial, tol, rep_counts,
        ):
            return _wyckoff_tier_body(
                axes=axes, n_local=n_local, n_probe=n_probe, rank=rank, n_sets=n_sets,
                real_gamma=real_gamma, k_chunk=k_chunk, single_chunk=True,
                local_inputs=(u_batch, pos_own, k_crys, k_of, w_basis, orb_ids, unit),
                b_own=b_own, c_own=c_own, live_own=live_own,
                own_rep_idx=own_rep_idx, own_from_rep_perm=own_from_rep_perm,
                op_slot_idx=op_slot_idx, op_mask=op_mask, op_perm=op_perm, op_fperm=op_fperm,
                w=w, shift=shift, n_r=n_r, inv_n_spatial=inv_n_spatial, tol=tol, rep_counts=rep_counts,
            )

        return jax.jit(shard_map(
            _run_sc, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))

    in_specs = (
        p3, p5, p1, p3, p6, p1, p1, p2,
        p2, p3, p4, p4,
        P(), P(), P(), P(), P(), P(),
    )

    def _run_pre(
        tp_own, g_own, lo_own, b_own, c_own, live_own, own_rep_idx, own_from_rep_perm,
        op_slot_idx, op_mask, op_perm, op_fperm,
        w, shift, n_r, inv_n_spatial, tol, rep_counts,
    ):
        return _wyckoff_tier_body(
            axes=axes, n_local=n_local, n_probe=n_probe, rank=rank, n_sets=n_sets,
            real_gamma=real_gamma, k_chunk=k_chunk, single_chunk=False,
            local_inputs=(tp_own, g_own, lo_own),
            b_own=b_own, c_own=c_own, live_own=live_own,
            own_rep_idx=own_rep_idx, own_from_rep_perm=own_from_rep_perm,
            op_slot_idx=op_slot_idx, op_mask=op_mask, op_perm=op_perm, op_fperm=op_fperm,
            w=w, shift=shift, n_r=n_r, inv_n_spatial=inv_n_spatial, tol=tol, rep_counts=rep_counts,
        )

    return jax.jit(shard_map(
        _run_pre, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False))


def _wyckoff_shard_arg(arr, mesh, *, dummy_fill: str = "zero"):
    """Wrap one process-local array along leading mesh axes (zero-copy when 1 local device/rank)."""
    from common.collectives import put_local_device_shards

    local_devs = list(mesh.local_devices)
    axes = tuple(mesh.axis_names)
    spec = P(axes, *((None,) * (arr.ndim - 1)))
    sharding = NamedSharding(mesh, spec)
    glob_shape = (int(mesh.size) * int(arr.shape[0]), *arr.shape[1:])
    if len(local_devs) == 1:
        return put_local_device_shards(glob_shape, sharding, [(local_devs[0], arr)])
    if dummy_fill == "id_perm":
        id_p = np.arange(int(arr.shape[-1]), dtype=np.int32)
        dummy_np = np.broadcast_to(id_p, arr.shape).copy()
    else:
        dummy_np = np.zeros(arr.shape, dtype=np.dtype(arr.dtype))
    shards = [(local_devs[0], arr)] + [(d, dummy_np) for d in local_devs[1:]]
    return put_local_device_shards(glob_shape, sharding, shards)


def _wyckoff_rep_arg(arr_np, mesh):
    """Place a replicated host array/scalar on ``mesh`` without a collective."""
    from common.collectives import device_put_process_local

    return device_put_process_local(np.asarray(arr_np), NamedSharding(mesh, P()))


@lru_cache(maxsize=4)
def _take_slots_axis2_program():
    """Gather canonical live orbital slots along axis 2 of device ``u (n_own, 2, n_i, ns, n_s)``."""
    return jax.jit(lambda x, idx: jnp.take(x, idx, axis=2))


@lru_cache(maxsize=8)
def _scatter_slots_back_program(n_i_orig: int):
    """Scatter canonical-slot ``g (n_own, 2, n_can, ns, n_local)`` back into original slot order."""
    n_orig = int(n_i_orig)

    def _run(g_can, slot_perm):
        out = jnp.zeros(
            (g_can.shape[0], g_can.shape[1], n_orig, g_can.shape[3], g_can.shape[4]),
            dtype=g_can.dtype,
        )
        return out.at[:, :, slot_perm, :, :].set(g_can)

    return jax.jit(_run)


@lru_cache(maxsize=4)
def _check_nonreal_b_program():
    def _run(b_all):
        nb_third = int(b_all.shape[1]) // 3
        im_max = jnp.max(jnp.abs(b_all[:, :nb_third].imag))
        re_max = jnp.max(jnp.abs(b_all.real))
        return (im_max > 1.0e-6 * re_max).astype(jnp.float64)

    return jax.jit(_run)


def sphere_kernels(orbitals, atoms, *, n_atoms: int, n_r: int, e_ref: float, weights,
                   n_s: int, unit: float = 1.0, tol: float = 1.0e-6, reduce=None, gather=None,
                   gather_device=None, band_of=None, gathered_index_pos=None, mesh=None,
                   sym_spheres=None, orbits=None):
    """``K_kappa`` of every atom for each orbital set, and what single states need.

    ``atoms`` is either an :class:`OwnAtoms` (already padded & stacked on device) or a list of
    ``(number, index, position, b, c)`` for the atoms THIS rank works on (number None: computed
    to keep the ranks in step, not counted): the points of :func:`sphere_points` with the powers
    of :func:`nonlocal_powers` (``b`` at those points) built with ``v_loc - e_ref``.  ``orbitals``
    is ``(k_crys (n_k, 3), k_of (i,), eps (i,), u)``; ``u[a]`` ``(2, i, n_spin, n_s)`` are ``psi``
    and ``(H - eps) psi`` (periodic parts) at the points of own atom ``a``, zero padded to ``n_s``
    points and normalized to ``mean |psi|^2 = 1``.  ``weights`` ``(set, i)`` are the occupations
    over ``N_k`` of each set; the basis serves all sets.  ``unit`` (Ry) is the edge, in which the
    remainders count.  ``tol`` is the relative weight a basis may drop.
    ``reduce(number, op)`` combines the ranks ('max', 'or'), ``gather(values, numbers)``
    collects one block per atom; None on a single process.  When ``mesh`` is supplied, tier
    metrics are reduced in ONE 4-element device ``lax.pmax`` (zero KV-store RPCs).  When
    ``gathered_index_pos=(index_host, pos_host)`` is supplied, skips re-gathering ``index`` and
    ``position``.  When ``gather_device`` is supplied (``(n_own, ...) -> (n_atoms, ...)`` on
    device), ``basis.basis`` and ``kernels`` are gathered directly on device with zero CPU bounce.
    ``band_of`` ``(i,)`` (optional, ``-1`` on padded slots) gives canonical ``(k, band)`` PRNG
    keys for P-invariance.

    Returns ``(SphereBasis, kernels (set, 3, n_at, r, r), AtomStates, worst orbital weight
    left out)``.
    """
    use_mesh_reduce = (mesh is not None and reduce is None)
    reduce_fn = reduce or (lambda a, op: a)
    if gather is None:
        def gather(values, numbers):
            return np.stack([values[numbers.index(a)] for a in range(n_atoms)])
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES, static_cap_bytes, tile_units
    k_crys, k_of, eps, u = orbitals
    k_crys_np = np.asarray(k_crys, dtype=np.float64)
    k_of_np = np.asarray(k_of, dtype=np.int32)
    weights = np.asarray(weights, float)
    shift, n_i = e_ref - np.asarray(eps, dtype=np.float64), len(eps)

    use_wyckoff = (
        sym_spheres is not None
        and orbits is not None
        and len(orbits.reps) > 0
        and n_atoms > 0
        and (mesh is not None or reduce is None)
    )
    if isinstance(atoms, OwnAtoms):
        numbers = list(atoms.numbers)
        n_own = len(numbers)
        pos_padded_np = np.asarray(atoms.position, dtype=np.float64)
        idx_padded_np = np.asarray(atoms.index, dtype=np.int32)
        b_raw = atoms.b
        b_is_complex = bool(jnp.iscomplexobj(b_raw) if isinstance(b_raw, jax.Array)
                            else np.iscomplexobj(b_raw))
        if use_wyckoff:
            # Wyckoff fused program validates projector reality & casts .real inside the single JIT/shard_map.
            b_all_dev = b_raw if isinstance(b_raw, jax.Array) else np.ascontiguousarray(b_raw)
        elif b_is_complex:
            b_check_dev = b_raw if isinstance(b_raw, jax.Array) else jnp.asarray(b_raw)
            nonreal_dev = _check_nonreal_b_program()(b_check_dev)
            nonreal_any = (bool(float(_process_reduce_device(nonreal_dev, mesh, "max")) > 0.5)
                           if use_mesh_reduce else bool(reduce_fn(bool(float(nonreal_dev) > 0.5), "or")))
            if nonreal_any:
                raise ValueError(
                    "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
                    "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
                    "report the pseudopotential.")
            b_all_dev = b_check_dev.real
        else:
            b_all_dev = b_raw if isinstance(b_raw, jax.Array) else jnp.asarray(b_raw, dtype=jnp.float64)
        c_all_dev = atoms.c if isinstance(atoms.c, jax.Array) else jnp.asarray(atoms.c)
        pads = None
    else:
        numbers = [x[0] for x in atoms]
        n_own = len(atoms)
        b_is_complex = any(
            bool(jnp.iscomplexobj(b) if isinstance(b, jax.Array) else np.iscomplexobj(b))
            for _, _, _, b, _ in atoms
        )

        def _is_nonreal_b(b_arr) -> bool:
            xp = jnp if isinstance(b_arr, jax.Array) else np
            if not xp.iscomplexobj(b_arr):
                return False
            nb_third = int(b_arr.shape[0]) // 3
            return bool(xp.max(xp.abs(b_arr[:nb_third].imag)) > 1.0e-6 * xp.max(xp.abs(b_arr.real)))

        # Decided together: an exception on one rank alone would leave the others waiting.
        if b_is_complex or reduce is not None:
            nonreal_loc = bool(any(_is_nonreal_b(b) for _, _, _, b, _ in atoms))
            nonreal_any = (
                bool(float(_process_reduce_device(
                    jnp.asarray(1.0 if nonreal_loc else 0.0, dtype=jnp.float64), mesh, "max")) > 0.5)
                if use_mesh_reduce else bool(reduce_fn(nonreal_loc, "or"))
            )
            if nonreal_any:
                raise ValueError(
                    "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
                    "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
                    "report the pseudopotential.")

        pads = [n_s - len(x[1]) for x in atoms]
        pos_padded_np = np.stack([np.pad(np.asarray(x[2], dtype=np.float64), ((0, p), (0, 0)))
                                  for x, p in zip(atoms, pads)], axis=0)
        idx_padded_np = None
        b_dev_list = []
        for (_, _, _, b_arr, _), p in zip(atoms, pads):
            if isinstance(b_arr, jax.Array):
                br = b_arr.real if jnp.iscomplexobj(b_arr) else b_arr
                b_dev_list.append(br if p == 0 else jnp.pad(br, ((0, 0), (0, p))))
            else:
                br = np.asarray(b_arr.real, dtype=np.float64)
                b_dev_list.append(jnp.asarray(br if p == 0 else np.pad(br, ((0, 0), (0, p)))))
        b_all_dev = jnp.stack(b_dev_list, axis=0)                       # (n_own, 3*n_beta, n_s)
        c_all_dev = jnp.asarray(np.stack([np.asarray(x[4]) for x in atoms], axis=0))

    u_is_dev = isinstance(u, jax.Array)
    # Canonicalize orbital slot order to (k, band) and drop padded band_of < 0 slots so
    # reduction sums inside sphere_kernels are bit-identical across processor counts P.
    n_i_orig = n_i
    shift_orig = shift
    slot_perm = None
    temp_u_can = None
    if band_of is not None:
        band_arr_raw = np.asarray(band_of, dtype=np.int64)
        live_idx = np.flatnonzero(band_arr_raw >= 0)
        if live_idx.size > 0:
            cand_perm = live_idx[np.lexsort((band_arr_raw[live_idx], k_of_np[live_idx]))]
            is_identity = (
                cand_perm.size == n_i
                and np.array_equal(cand_perm, np.arange(n_i, dtype=cand_perm.dtype))
            )
            if not is_identity:
                slot_perm = np.ascontiguousarray(cand_perm, dtype=np.int32)
                k_of_np = np.ascontiguousarray(k_of_np[slot_perm], dtype=np.int32)
                weights = np.ascontiguousarray(weights[:, slot_perm], dtype=np.float64)
                shift = np.ascontiguousarray(shift[slot_perm], dtype=np.float64)
                band_of = band_arr_raw[slot_perm]
                n_i = int(slot_perm.size)
                if u_is_dev:
                    u = _take_slots_axis2_program()(u, jnp.asarray(slot_perm, dtype=jnp.int32))
                    temp_u_can = u
                else:
                    u = [
                        np.ascontiguousarray(np.take(np.asarray(u[a]), slot_perm, axis=1))
                        for a in range(n_own)
                    ]

    if u_is_dev:
        ns = int(u.shape[3])
        n_s_in = int(u.shape[4])
        u_is_real = not jnp.iscomplexobj(u)
    else:
        u0 = u[0]
        ns = int(u0.shape[2])
        n_s_in = int(u0.shape[3])
        u_is_real = not (jnp.iscomplexobj(u0) if isinstance(u0, jax.Array) else np.iscomplexobj(u0))
    elem_bytes = 8.0 if u_is_real else 16.0
    dev_cap = min(int(static_cap_bytes(0.08, default=512 << 20)), 1 << 30)
    # Cap each H2D chunk of u[a] to <= 256 MiB (when on host) and working set <= dev_cap.
    h2d_per_orb = elem_bytes * 2 * ns * n_s
    work_per_orb = 16.0 * 8 * ns * n_s
    block = tile_units(work_per_orb, n_i, cap_bytes=dev_cap if u_is_dev else TILE_BYTES, balanced=True)
    if not u_is_dev:
        block = min(block, tile_units(h2d_per_orb, n_i, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
    # MP-smearing weights may be slightly negative: use |weights| for the non-negative basis metric.
    # Use math.fsum so denom is invariant to NumPy SIMD alignment across P.
    abs_w = np.abs(weights)
    tiny = np.finfo(np.float64).tiny
    denom = np.array([[max(math.fsum(row), tiny)] for row in abs_w], dtype=np.float64)
    w_basis = np.max(abs_w / denom, axis=0)
    if band_of is not None:
        band_arr = np.asarray(band_of, dtype=np.int64)
        live_slots = band_arr >= 0
        w_basis = np.where(live_slots, w_basis, 0.0)
        n_b_stride = int(band_arr.max(initial=0)) + 1
        orb_ids = np.where(live_slots, k_of_np.astype(np.int64) * n_b_stride + band_arr, 0).astype(
            np.int32)
    else:
        orb_ids = np.arange(n_i, dtype=np.int32)

    real_gamma = bool(u_is_real and float(np.max(np.abs(k_crys_np))) == 0.0)
    n_b_tot = int(b_all_dev.shape[1])
    live_own = np.array([a is not None for a in numbers], dtype=bool)
    single_chunk = (block >= n_i)
    pad_s = n_s - n_s_in

    if use_wyckoff:
        n_spatial = int(orbits.n_spatial)
        n_sets = int(weights.shape[0])
        reps = tuple(int(a0) for a0 in orbits.reps)
        n_reps = len(reps)
        rep_idx_map = {a0: ri for ri, a0 in enumerate(reps)}
        n_at_orb = max(int(n_atoms), int(orbits.inv_atom_map.shape[1]))
        # Uniform per-slot op bound from replicated host orbits: ZERO cross-rank collectives.
        k_atom = max(
            1,
            max(
                int(np.bincount(orbits.inv_atom_map[:, a0], minlength=n_at_orb).max(initial=0))
                for a0 in reps
            ),
        )
        max_orbit_sz = max(int(np.sum(orbits.rep_of_atom == a0)) for a0 in reps)
        max_slots_per_rep = max(1, min(n_own, max_orbit_sz))
        atom_to_slot = {int(a): sl for sl, a in enumerate(numbers) if a is not None}
        id_perm = np.arange(n_s, dtype=np.int32)
        op_slot_idx_np = np.zeros((n_reps, max_slots_per_rep), dtype=np.int32)
        op_mask_np = np.zeros((n_reps, max_slots_per_rep, k_atom), dtype=bool)
        op_perm_np = np.broadcast_to(
            id_perm[None, None, None, :], (n_reps, max_slots_per_rep, k_atom, n_s)).copy()
        op_fperm_np = np.broadcast_to(
            id_perm[None, None, None, :], (n_reps, max_slots_per_rep, k_atom, n_s)).copy()
        for ri, a0 in enumerate(reps):
            inv_col = orbits.inv_atom_map[:, a0]
            slot_pos = 0
            for b_src, sl in atom_to_slot.items():
                ops_b = np.flatnonzero(inv_col == b_src)
                if ops_b.size == 0:
                    continue
                m_b = int(ops_b.size)
                op_slot_idx_np[ri, slot_pos] = sl
                op_mask_np[ri, slot_pos, :m_b] = True
                op_perm_np[ri, slot_pos, :m_b, :] = sym_spheres.perm[ops_b, a0, :]
                op_fperm_np[ri, slot_pos, :m_b, :] = sym_spheres.forward_perm[ops_b, b_src, :]
                slot_pos += 1
        own_rep_idx_np = np.zeros(n_own, dtype=np.int32)
        own_from_rep_perm_np = np.broadcast_to(id_perm[None, :], (n_own, n_s)).copy()
        for sl, a in enumerate(numbers):
            if a is not None:
                a_i = int(a)
                own_rep_idx_np[sl] = rep_idx_map[int(orbits.rep_of_atom[a_i])]
                own_from_rep_perm_np[sl] = sym_spheres.perm[int(orbits.op_from_rep[a_i]), a_i, :]
        rep_counts_np = np.array([int(sym_spheres.counts[a0]) for a0 in reps], dtype=np.int32)
        inv_n_spatial_np = np.asarray(1.0 / float(n_spatial), dtype=np.float64)
        ranks_w = (max(1, int(mesh.size) // max(1, len(list(mesh.local_devices))))
                   if mesh is not None else 1)

        u_atom_bytes = elem_bytes * 2 * n_i * ns * n_s
        work_per_atom = 16.0 * 6 * n_i * ns * n_s
        a_batch = tile_units(work_per_atom, n_own, cap_bytes=dev_cap, balanced=True)
        if not u_is_dev:
            a_batch = min(a_batch, tile_units(
                u_atom_bytes, n_own, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
        a_batch = max(1, a_batch)
        fuse_local = bool(single_chunk and a_batch >= n_own)

        def _compute_local_own(n_local: int):
            local_key = jax.random.split(jax.random.key(7), 2)[0]
            k_crys_d = jnp.asarray(k_crys_np, dtype=jnp.float64)
            k_of_d = jnp.asarray(k_of_np, dtype=jnp.int32)
            w_basis_d = jnp.asarray(w_basis, dtype=jnp.float64)
            orb_ids_d = jnp.asarray(orb_ids, dtype=jnp.int32)
            unit_d = jnp.asarray(float(unit), dtype=jnp.float64)
            pos_d = jnp.asarray(pos_padded_np)
            b_loc_d = (b_all_dev if isinstance(b_all_dev, jax.Array)
                       else jnp.asarray(b_all_dev))
            if jnp.iscomplexobj(b_loc_d):
                b_loc_d = b_loc_d.real
            if single_chunk:
                loc_fn = _local_functions_batched_program(n_local, real_gamma)
                tp_ch, g_ch, lo_ch = [], [], []
                filled = 0
                for k0 in range(0, n_own, a_batch):
                    lo_i = min(k0, n_own - a_batch)
                    hi_i = lo_i + a_batch
                    if u_is_dev:
                        u_sl = u[lo_i:hi_i]
                        u_batch = u_sl if pad_s == 0 else jnp.pad(
                            u_sl, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                    else:
                        u_sl = np.stack([u[i] for i in range(lo_i, hi_i)], axis=0)
                        if pad_s > 0:
                            u_sl = np.pad(u_sl, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                        u_batch = jnp.asarray(u_sl)
                    tp_c, g_c, lo_c = loc_fn(
                        u_batch, pos_d[lo_i:hi_i], k_crys_d, k_of_d,
                        w_basis_d, orb_ids_d, b_loc_d[lo_i:hi_i], unit_d, local_key)
                    if not u_is_dev and isinstance(u_batch, jax.Array) and not u_batch.is_deleted():
                        u_batch.delete()
                    skip = filled - lo_i
                    tp_ch.append(tp_c if skip == 0 else tp_c[skip:])
                    g_ch.append(g_c if skip == 0 else g_c[skip:])
                    lo_ch.append(lo_c if skip == 0 else lo_c[skip:])
                    filled = hi_i
                return jnp.concatenate(tp_ch, axis=0), jnp.concatenate(g_ch, axis=0), jnp.concatenate(lo_ch, axis=0)
            tp_list, g_list, lo_list = [], [], []
            for a_i in range(n_own):
                phase_dev = jnp.exp(2j * jnp.pi * (k_crys_d @ pos_d[a_i].T))
                tp_i, g_i, lo_i = _stream_local_functions(
                    u[a_i], phase_dev, k_of_np, w_basis, orb_ids, b_loc_d[a_i], float(unit),
                    local_key, n_local=n_local, block=block, n_s=n_s)
                tp_list.append(tp_i)
                g_list.append(g_i)
                lo_list.append(jnp.asarray(lo_i, dtype=jnp.float64))
            return jnp.stack(tp_list, axis=0), jnp.stack(g_list, axis=0), jnp.stack(lo_list, axis=0)

        # Stage tier-invariant inputs once outside the tier loop (zero eager JAX ops on Wyckoff path).
        temp_u_batch = None
        if fuse_local:
            if u_is_dev:
                u_in = u
            else:
                u_host_np = np.stack([u[i] for i in range(n_own)], axis=0)
                if pad_s > 0:
                    u_host_np = np.pad(u_host_np, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                if ranks_w > 1:
                    u_in = _wyckoff_shard_arg(u_host_np, mesh)
                    temp_u_batch = u_in
                else:
                    u_in = np.ascontiguousarray(u_host_np)
        else:
            u_in = None

        if ranks_w > 1:
            u_arg = (_wyckoff_shard_arg(u_in, mesh) if (fuse_local and u_is_dev) else u_in)
            pos_arg = _wyckoff_shard_arg(pos_padded_np, mesh) if fuse_local else None
            b_arg = _wyckoff_shard_arg(b_all_dev, mesh)
            c_arg = _wyckoff_shard_arg(c_all_dev, mesh)
            live_arg = _wyckoff_shard_arg(live_own, mesh)
            own_rep_arg = _wyckoff_shard_arg(own_rep_idx_np, mesh)
            own_perm_arg = _wyckoff_shard_arg(own_from_rep_perm_np, mesh, dummy_fill="id_perm")
            op_slot_arg = _wyckoff_shard_arg(op_slot_idx_np, mesh)
            op_mask_arg = _wyckoff_shard_arg(op_mask_np, mesh)
            op_perm_arg = _wyckoff_shard_arg(op_perm_np, mesh, dummy_fill="id_perm")
            op_fperm_arg = _wyckoff_shard_arg(op_fperm_np, mesh, dummy_fill="id_perm")
            k_crys_arg = _wyckoff_rep_arg(k_crys_np, mesh) if fuse_local else None
            k_of_arg = _wyckoff_rep_arg(k_of_np, mesh) if fuse_local else None
            w_basis_arg = _wyckoff_rep_arg(w_basis, mesh) if fuse_local else None
            orb_ids_arg = _wyckoff_rep_arg(orb_ids, mesh) if fuse_local else None
            unit_arg = _wyckoff_rep_arg(np.asarray(float(unit), dtype=np.float64), mesh) if fuse_local else None
            w_arg = _wyckoff_rep_arg(weights, mesh)
            shift_arg = _wyckoff_rep_arg(shift, mesh)
            n_r_arg = _wyckoff_rep_arg(np.asarray(float(n_r), dtype=np.float64), mesh)
            inv_ns_arg = _wyckoff_rep_arg(inv_n_spatial_np, mesh)
            tol_arg = _wyckoff_rep_arg(np.asarray(float(tol), dtype=np.float64), mesh)
            rep_counts_arg = _wyckoff_rep_arg(rep_counts_np, mesh)
        else:
            # Pass NumPy arrays directly into jax.jit to avoid per-shape eager jit(_asarray) compiles.
            u_arg = u_in
            pos_arg = np.ascontiguousarray(pos_padded_np, dtype=np.float64) if fuse_local else None
            b_arg = b_all_dev
            c_arg = c_all_dev
            live_arg = np.ascontiguousarray(live_own, dtype=bool)
            own_rep_arg = own_rep_idx_np
            own_perm_arg = own_from_rep_perm_np
            op_slot_arg = op_slot_idx_np
            op_mask_arg = op_mask_np
            op_perm_arg = op_perm_np
            op_fperm_arg = op_fperm_np
            k_crys_arg = np.ascontiguousarray(k_crys_np, dtype=np.float64) if fuse_local else None
            k_of_arg = np.ascontiguousarray(k_of_np, dtype=np.int32) if fuse_local else None
            w_basis_arg = np.ascontiguousarray(w_basis, dtype=np.float64) if fuse_local else None
            orb_ids_arg = np.ascontiguousarray(orb_ids, dtype=np.int32) if fuse_local else None
            unit_arg = np.asarray(float(unit), dtype=np.float64) if fuse_local else None
            w_arg = np.ascontiguousarray(weights, dtype=np.float64)
            shift_arg = np.ascontiguousarray(shift, dtype=np.float64)
            n_r_arg = np.asarray(float(n_r), dtype=np.float64)
            inv_ns_arg = inv_n_spatial_np
            tol_arg = np.asarray(float(tol), dtype=np.float64)
            rep_counts_arg = rep_counts_np

        converged, need, left_out, k_err = False, 1, 0.0, 0.0
        c_im_max, c_re_max = 0.0, 1.0
        b_reps_loc = k_reps_loc = fold_own_loc = g_own_loc = c_real_loc = None
        chosen_sizes = _SIZES[-1]

        try:
            for sizes in _SIZES:
                chosen_sizes = sizes
                n_local, n_probe, rank = sizes
                n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, n_sets))))
                n_cols_range = n_sets * 3 * n_pow
                k_v = min(n_s, n_cols_range)
                max_n_cols = k_v + _PROBE_TEST
                m_dim = int(n_local) * n_b_tot
                bytes_per_k_all = 8.0 * max_n_cols * (
                    n_s * (1 + n_sets * 3) + m_dim * (1 + n_sets * 3 + 6 * ns * ns)
                )
                bytes_per_k_per_op = 8.0 * n_cols_range * (
                    2 * n_s + m_dim * (2 + 4 * ns * ns)
                )
                k_chunk = max(
                    1,
                    tile_units(
                        max(bytes_per_k_all, bytes_per_k_per_op),
                        k_atom,
                        cap_bytes=TILE_BYTES,
                        balanced=True,
                    ),
                )
                if ranks_w > 1:
                    tier_fn = _wyckoff_tier_shard_program(
                        mesh, int(n_local), int(n_probe), int(rank), n_sets,
                        real_gamma, k_chunk, fuse_local,
                    )
                else:
                    tier_fn = _wyckoff_tier_local_program(
                        int(n_local), int(n_probe), int(rank), n_sets,
                        real_gamma, k_chunk, fuse_local,
                    )

                if fuse_local:
                    b_reps_out, k_reps_out, stats_out, fold_out, g_out, c_real_out = tier_fn(
                        u_arg, pos_arg, b_arg, c_arg, live_arg, own_rep_arg, own_perm_arg,
                        op_slot_arg, op_mask_arg, op_perm_arg, op_fperm_arg,
                        k_crys_arg, k_of_arg, w_basis_arg, orb_ids_arg,
                        w_arg, shift_arg, n_r_arg, unit_arg, inv_ns_arg, tol_arg, rep_counts_arg,
                    )
                else:
                    tp_own_d, g_pre_d, lo_own_d = _compute_local_own(int(n_local))
                    if ranks_w > 1:
                        tp_arg = _wyckoff_shard_arg(tp_own_d, mesh)
                        g_pre_arg = _wyckoff_shard_arg(g_pre_d, mesh)
                        lo_arg = _wyckoff_shard_arg(lo_own_d, mesh)
                    else:
                        tp_arg, g_pre_arg, lo_arg = tp_own_d, g_pre_d, lo_own_d
                    b_reps_out, k_reps_out, stats_out, fold_out, g_out, c_real_out = tier_fn(
                        tp_arg, g_pre_arg, lo_arg, b_arg, c_arg, live_arg, own_rep_arg, own_perm_arg,
                        op_slot_arg, op_mask_arg, op_perm_arg, op_fperm_arg,
                        w_arg, shift_arg, n_r_arg, inv_ns_arg, tol_arg, rep_counts_arg,
                    )

                if ranks_w > 1:
                    b_reps_loc = b_reps_out.addressable_data(0)
                    k_reps_loc = k_reps_out.addressable_data(0)
                    stats_loc = stats_out.addressable_data(0)
                    fold_own_loc = fold_out.addressable_data(0)
                    g_own_loc = g_out.addressable_data(0)
                    c_real_loc = c_real_out.addressable_data(0)
                else:
                    b_reps_loc, k_reps_loc, stats_loc = b_reps_out, k_reps_out, stats_out
                    fold_own_loc, g_own_loc, c_real_loc = fold_out, g_out, c_real_out

                # Single 7-scalar host sync per tier.
                stats_np = np.asarray(stats_loc)
                nonreal_b_any = bool(stats_np[0] > 0.5)
                if nonreal_b_any:
                    raise ValueError(
                        "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
                        "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
                        "report the pseudopotential.")
                any_nonfinite = bool(stats_np[1] > 0.5)
                left_out = float(stats_np[2])
                need = int(round(float(stats_np[3])))
                k_err = float(stats_np[4])
                c_im_max = float(stats_np[5])
                c_re_max = float(stats_np[6])
                if any_nonfinite:
                    raise ValueError(
                        "GATE w_band_tail_orbitals: got: non-finite eigenvalue, basis, or kernel in "
                        "sphere_kernels; want: finite per-atom nonlocal kernels; why: a local eigh "
                        "or range-finder step failed numerically; fix: check pseudopotentials and "
                        "WFN occupations, or set w_band_tail = false.")
                if left_out <= tol and need < int(rank) and k_err <= 10.0 * tol:
                    converged = True
                    break
        finally:
            if temp_u_batch is not None and isinstance(temp_u_batch, jax.Array) and not temp_u_batch.is_deleted():
                temp_u_batch.delete()
            if temp_u_can is not None and isinstance(temp_u_can, jax.Array) and not temp_u_can.is_deleted():
                temp_u_can.delete()

        if not converged and (need >= int(chosen_sizes[2]) or k_err > 10.0 * tol):
            raise ValueError(
                f"GATE w_band_tail_orbitals: got: nonlocal sphere kernel rank saturated at "
                f"need={need}/{chosen_sizes[2]} (probe residual {k_err:.2e}, orbital weight left out "
                f"{left_out:.2e}); want: rank strictly below {chosen_sizes[2]} and probe residual <= "
                f"{10.0 * tol:g}; why: the fixed per-atom basis cap is too small to represent "
                "the nonlocal kernels accurately; fix: add a larger tier to "
                "band_tail_moments._SIZES or set w_band_tail = false.")

        r = min(-(-max(need, 1) // 8) * 8, int(chosen_sizes[2]))
        basis_reps_np, kernel_reps_np = jax.device_get((b_reps_loc, k_reps_loc))
        basis_reps_cut = np.asarray(basis_reps_np[:, :, :r], dtype=np.float64)
        kernel_reps_cut = np.asarray(kernel_reps_np[:, :, :, :r, :r], dtype=np.float64)

        basis_all = np.empty((n_atoms, n_s, r), dtype=np.float64)
        kernels_all = np.empty((n_sets, 3, n_atoms, r, r), dtype=np.float64)
        for a in range(n_atoms):
            a0 = int(orbits.rep_of_atom[a])
            t_op = int(orbits.op_from_rep[a])
            ri = rep_idx_map[a0]
            basis_all[a] = basis_reps_cut[ri, sym_spheres.perm[t_op, a, :], :]
            kernels_all[:, :, a] = kernel_reps_cut[ri]

        fold_own_dev = fold_own_loc if r == int(chosen_sizes[2]) else fold_own_loc[:, :, :, :r]
        c_is_real_all = (
            (not jnp.iscomplexobj(c_all_dev))
            or (np.isfinite(c_im_max) and c_im_max <= 1.0e-12 * c_re_max)
        )
        c_states_dev = c_real_loc if c_is_real_all else c_all_dev

        if gathered_index_pos is not None:
            idx_gathered, pos_gathered = gathered_index_pos
        else:
            idx_gathered = np.asarray(sym_spheres.index, dtype=np.int32)
            pos_gathered = np.asarray(sym_spheres.position, dtype=np.float64)
        basis_out = jnp.asarray(basis_all) if gather_device is not None else basis_all
        kernels_out = jnp.asarray(kernels_all) if gather_device is not None else kernels_all
        if slot_perm is not None:
            g_out_states = _scatter_slots_back_program(n_i_orig)(
                g_own_loc, jnp.asarray(slot_perm, dtype=jnp.int32))
            if isinstance(g_out, jax.Array) and not g_out.is_deleted():
                g_out.delete()
            shift_states = shift_orig
        else:
            g_out_states = g_own_loc
            shift_states = shift
        basis = SphereBasis(idx_gathered, pos_gathered, basis_out)
        states = AtomStates(
            tuple(numbers),
            g_out_states,
            fold_own_dev,
            c_states_dev,
            shift_states,
            n_r,
        )
        return basis, kernels_out, states, left_out

    w_dev = jnp.asarray(weights, dtype=jnp.float64)
    shift_dev = jnp.asarray(shift, dtype=jnp.float64)
    n_r_dev = jnp.asarray(float(n_r), dtype=jnp.float64)
    unit_dev = jnp.asarray(float(unit), dtype=jnp.float64)
    k_crys_dev = jnp.asarray(k_crys_np, dtype=jnp.float64)
    k_of_dev = jnp.asarray(k_of_np, dtype=jnp.int32)
    w_basis_dev = jnp.asarray(w_basis, dtype=jnp.float64)
    orb_ids_dev = jnp.asarray(orb_ids, dtype=jnp.int32)
    local_key = jax.random.split(jax.random.key(7), 2)[0]
    pos_all_dev = jnp.asarray(pos_padded_np)
    live_mask_dev = jnp.asarray(live_own)
    tol_dev = jnp.asarray(float(tol), dtype=jnp.float64)

    def _run_tier(sizes):
        n_local, n_probe, rank = sizes
        if single_chunk:
            # Fused single-chunk batched path across a_batch own atoms (zero host bounce!).
            u_atom_bytes = elem_bytes * 2 * n_i * ns * n_s
            n_sets = int(weights.shape[0])
            n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, n_sets))))
            n_cols = n_sets * 3 * n_pow
            dy_factor = 16.0 if not real_gamma else 8.0
            work_per_atom = max(
                16.0 * 6 * n_i * ns * n_s,
                8.0 * (n_local * n_b_tot * n_s * 3 + n_cols * n_cols * 4),
                dy_factor * n_sets * 3 * (ns * ns) * n_local * n_b_tot * n_pow
                + 32.0 * n_s * n_cols,
            )
            a_batch = tile_units(work_per_atom, n_own, cap_bytes=dev_cap, balanced=True)
            if not u_is_dev:
                a_batch = min(a_batch, tile_units(
                    u_atom_bytes, n_own, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
            a_batch = max(1, a_batch)

            if a_batch >= n_own:
                # Single fused JIT for ALL own atoms + metrics: zero slices, zero stacks!
                if u_is_dev:
                    u_batch = u if pad_s == 0 else jnp.pad(
                        u, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                else:
                    u_sl = np.stack([u[i] for i in range(n_own)], axis=0)
                    if pad_s > 0:
                        u_sl = np.pad(u_sl, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                    u_batch = jnp.asarray(u_sl)
                fused_fn = _sphere_tier_batched_program(n_local, n_probe, rank, real_gamma, True)
                basis_d, kernel_d, fold_d, g_d, metrics_d = fused_fn(
                    u_batch, pos_all_dev, k_crys_dev, k_of_dev,
                    w_basis_dev, orb_ids_dev, b_all_dev, c_all_dev,
                    w_dev, shift_dev, n_r_dev, unit_dev, local_key, live_mask_dev, tol_dev,
                )
                if not u_is_dev and isinstance(u_batch, jax.Array) and not u_batch.is_deleted():
                    u_batch.delete()
                return basis_d, kernel_d, fold_d, g_d, metrics_d

            batch_fn = _sphere_tier_batched_program(n_local, n_probe, rank, real_gamma, False)
            b_ch, k_ch, w_ch, f_ch, g_ch, ke_ch, lo_ch = [], [], [], [], [], [], []
            filled = 0
            for k0 in range(0, n_own, a_batch):
                lo = min(k0, n_own - a_batch)
                hi = lo + a_batch
                if u_is_dev:
                    u_sl = u[lo:hi]
                    u_batch = u_sl if pad_s == 0 else jnp.pad(
                        u_sl, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                else:
                    u_sl = np.stack([u[i] for i in range(lo, hi)], axis=0)
                    if pad_s > 0:
                        u_sl = np.pad(u_sl, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_s)))
                    u_batch = jnp.asarray(u_sl)
                ob, ok, ow, of, og, oke, olo = batch_fn(
                    u_batch, pos_all_dev[lo:hi], k_crys_dev, k_of_dev,
                    w_basis_dev, orb_ids_dev, b_all_dev[lo:hi], c_all_dev[lo:hi],
                    w_dev, shift_dev, n_r_dev, unit_dev, local_key,
                )
                if not u_is_dev and isinstance(u_batch, jax.Array) and not u_batch.is_deleted():
                    u_batch.delete()
                skip = filled - lo
                b_ch.append(ob if skip == 0 else ob[skip:])
                k_ch.append(ok if skip == 0 else ok[skip:])
                w_ch.append(ow if skip == 0 else ow[skip:])
                f_ch.append(of if skip == 0 else of[skip:])
                g_ch.append(og if skip == 0 else og[skip:])
                ke_ch.append(oke if skip == 0 else oke[skip:])
                lo_ch.append(olo if skip == 0 else olo[skip:])
                filled = hi
            basis_d = jnp.concatenate(b_ch, axis=0)
            kernel_d = jnp.concatenate(k_ch, axis=0)
            weight_d = jnp.concatenate(w_ch, axis=0)
            fold_d = jnp.concatenate(f_ch, axis=0)
            g_d = jnp.concatenate(g_ch, axis=0)
            kerr_d = jnp.concatenate(ke_ch, axis=0)
            lo_d = jnp.concatenate(lo_ch, axis=0)
            metrics_d = _sphere_tier_metrics_program()(
                live_mask_dev, weight_d, basis_d, kernel_d, lo_d, kerr_d, tol_dev)
            return basis_d, kernel_d, fold_d, g_d, metrics_d

        # Multi-chunk bounded host-streaming fallback when u[a] exceeds device tile cap.
        kernel_fn = _atom_kernel_program(n_local, n_probe, rank, phi_is_weighted=True)
        basis_list, kernel_list, weight_list, fold_list, g_list, kerr_list, lo_list = (
            [], [], [], [], [], [], [])
        for a in range(n_own):
            phase_dev = jnp.exp(2j * jnp.pi * (k_crys_dev @ pos_all_dev[a].T))
            phi_dev, g_dev, lo_a = _stream_local_functions(
                u[a], phase_dev, k_of_np, w_basis, orb_ids, b_all_dev[a], float(unit), local_key,
                n_local=n_local, block=block, n_s=n_s)
            out_a = kernel_fn(
                phi_dev, g_dev, w_dev, shift_dev, b_all_dev[a], c_all_dev[a], n_r_dev)
            basis_list.append(out_a["basis"])
            kernel_list.append(out_a["kernel"])
            weight_list.append(out_a["weight"])
            fold_list.append(out_a["fold"])
            g_list.append(g_dev)
            kerr_list.append(out_a["kernel_err"])
            lo_list.append(jnp.asarray(lo_a, dtype=jnp.float64))
        basis_d = jnp.stack(basis_list, axis=0)
        kernel_d = jnp.stack(kernel_list, axis=0)
        weight_d = jnp.stack(weight_list, axis=0)
        fold_d = jnp.stack(fold_list, axis=0)
        g_d = jnp.stack(g_list, axis=0)
        kerr_d = jnp.stack(kerr_list, axis=0)
        lo_d = jnp.stack(lo_list, axis=0)
        metrics_d = _sphere_tier_metrics_program()(
            live_mask_dev, weight_d, basis_d, kernel_d, lo_d, kerr_d, tol_dev)
        return basis_d, kernel_d, fold_d, g_d, metrics_d

    converged, need, left_out, k_err = False, 1, 0.0, 0.0
    basis_dev = kernel_dev = fold_dev = g_all_dev = None
    try:
        for sizes in _SIZES:
            basis_dev, kernel_dev, fold_dev, g_all_dev, metrics_dev = _run_tier(sizes)
            if use_mesh_reduce:
                metrics_np = _process_reduce_device(metrics_dev, mesh, "max")
                any_nonfinite = bool(metrics_np[0] > 0.5)
                need = int(metrics_np[1])
                left_out = float(metrics_np[2])
                k_err = float(metrics_np[3])
            else:
                metrics_np = np.asarray(metrics_dev)
                any_nonfinite = bool(reduce_fn(bool(metrics_np[0] > 0.5), "or"))
                if not any_nonfinite:
                    need = int(reduce_fn(int(metrics_np[1]), "max"))
                    left_out = float(reduce_fn(float(metrics_np[2]), "max"))
                    k_err = float(reduce_fn(float(metrics_np[3]), "max"))
            if any_nonfinite:
                raise ValueError(
                    "GATE w_band_tail_orbitals: got: non-finite eigenvalue, basis, or kernel in "
                    "sphere_kernels; want: finite per-atom nonlocal kernels; why: a local eigh "
                    "or range-finder step failed numerically; fix: check pseudopotentials and "
                    "WFN occupations, or set w_band_tail = false.")
            if left_out <= tol and need < sizes[2] and k_err <= 10.0 * tol:
                converged = True
                break
    finally:
        if temp_u_can is not None and isinstance(temp_u_can, jax.Array) and not temp_u_can.is_deleted():
            temp_u_can.delete()
    if not converged and (need >= sizes[2] or k_err > 10.0 * tol):
        raise ValueError(
            f"GATE w_band_tail_orbitals: got: nonlocal sphere kernel rank saturated at "
            f"need={need}/{sizes[2]} (probe residual {k_err:.2e}, orbital weight left out "
            f"{left_out:.2e}); want: rank strictly below {sizes[2]} and probe residual <= "
            f"{10.0 * tol:g}; why: the fixed per-atom basis cap is too small to represent "
            "the nonlocal kernels accurately; fix: add a larger tier to "
            "band_tail_moments._SIZES or set w_band_tail = false.")
    r = min(-(-max(need, 1) // 8) * 8, sizes[2])
    if gathered_index_pos is not None:
        idx_gathered, pos_gathered = gathered_index_pos
    else:
        if idx_padded_np is not None:
            idx_gathered = gather([idx_padded_np[i].astype(np.int64) for i in range(n_own)],
                                  numbers).astype(np.int32)
        else:
            idx_gathered = gather(
                [np.pad(np.asarray(x[1], np.int64), (0, p)) for x, p in zip(atoms, pads)],
                numbers).astype(np.int32)
        pos_gathered = gather([pos_padded_np[i] for i in range(n_own)], numbers)
    if gather_device is not None:
        basis_gathered = gather_device(basis_dev[:, :, :r])
        kernels = jnp.moveaxis(gather_device(kernel_dev[:, :, :, :r, :r]), 0, 2)
    else:
        basis_np = np.asarray(basis_dev[:, :, :r])
        kernel_np = np.asarray(kernel_dev[:, :, :, :r, :r])
        basis_gathered = gather([basis_np[i] for i in range(n_own)], numbers)
        kernels = np.moveaxis(gather([kernel_np[i] for i in range(n_own)], numbers), 0, 2)
    if jnp.iscomplexobj(c_all_dev):
        c_bounds_dev = _c_real_bounds_program()(c_all_dev, live_mask_dev)
        if use_mesh_reduce:
            c_bounds_np = _process_reduce_device(c_bounds_dev, mesh, "max")
            c_im_max, c_re_max = float(c_bounds_np[0]), float(c_bounds_np[1])
        else:
            c_bounds_np = np.asarray(c_bounds_dev)
            c_im_max = float(reduce_fn(float(c_bounds_np[0]), "max"))
            c_re_max = float(reduce_fn(float(c_bounds_np[1]), "max"))
        c_states_dev = (
            _c_real_part_program()(c_all_dev)
            if (np.isfinite(c_im_max) and c_im_max <= 1.0e-12 * c_re_max)
            else c_all_dev
        )
    else:
        c_states_dev = c_all_dev
    if slot_perm is not None:
        g_out_states = _scatter_slots_back_program(n_i_orig)(
            g_all_dev, jnp.asarray(slot_perm, dtype=jnp.int32))
        if isinstance(g_all_dev, jax.Array) and not g_all_dev.is_deleted():
            g_all_dev.delete()
        shift_states = shift_orig
    else:
        g_out_states = g_all_dev
        shift_states = shift
    basis = SphereBasis(idx_gathered, pos_gathered, basis_gathered)
    # Keep AtomStates stacked on device (zero D2H copy; spilled cleanly in Crystal.to_host()).
    states = AtomStates(
        tuple(numbers),
        g_out_states,
        fold_dev[:, :, :, :r],
        c_states_dev,
        shift_states,
        n_r,
    )
    return basis, kernels, states, left_out


@lru_cache(maxsize=4)
def _atom_values_batched_program():
    """Batched single-state nonlocal values across own atoms on GPU (1 fused JIT, 1 sync total).

    Algebraically groups the 6 lower-triangular ``(kappa, m)`` cores by power of ``shift``
    and ``(g0, g1)`` channel (3 core contractions + 5 ``core @ g`` products instead of 30
    unrolled einsums inside ``vmap``), and folds ``pull`` atom-indexing + ``1 / n_r^2``
    scaling into the same JIT to eliminate eager gather/transpose dispatches.
    """
    def _run_batch(pull_all, idx_own, fold_own, c_own, g_own, shift, live_mask, inv_nr2):
        pull_own = jnp.moveaxis(pull_all[:, :, idx_own], 2, 0)          # (A, e, 3, r, r)
        p_sym = 0.5 * (pull_own + jnp.swapaxes(pull_own, -1, -2))
        c_eff = c_own.real if (not jnp.iscomplexobj(g_own) and jnp.iscomplexobj(c_own)) else c_own
        half = jnp.einsum("aAxr,aekrq->aekAxq", fold_own, p_sym)       # (A, e, 3, a, x, q)
        cf = jnp.einsum("amstxy,aByq->amstBxq", c_eff, fold_own)       # (A, 3, s, t, b, x, q)
        # Only the 6 lower-triangular (kappa >= m) cores: exact minimum FLOPs in 3 einsums.
        cm0 = jnp.einsum("aekAxq,astBxq->aekstAB", half, cf[:, 0])     # c11, c21, c31
        cm1 = jnp.einsum("aekAxq,astBxq->aekstAB", half[:, :, 1:], cf[:, 1])  # c22, c32
        c33 = jnp.einsum("aeAxq,astBxq->aestAB", half[:, :, 2], cf[:, 2])     # c33
        c11, c21, c31 = cm0[:, :, 0], cm0[:, :, 1], cm0[:, :, 2]
        c22, c32 = cm1[:, :, 0], cm1[:, :, 1]
        # Combine linearly by (u, v) and power of shift s = e_ref - eps:
        # P(C): Re <g0|C|g0> on [c11+c22+c33, 2*c21+3*c32, 3*c31]
        # Q(C): Re <g0|C|g1> on [-2*(c21+c32), -4*c31];  R(C): Re <g1|C|g1> on c31 (reuses c31@g1).
        c_p = jnp.stack([c11 + c22 + c33, 2.0 * c21 + 3.0 * c32, 3.0 * c31], axis=2)
        c_q = jnp.stack([c21 + c32, c31], axis=2)
        g0, g1 = g_own[:, 0], g_own[:, 1]
        if not jnp.iscomplexobj(c_eff) and jnp.iscomplexobj(g_own):
            n_i_loc = int(g0.shape[1])
            g0_ri = jnp.concatenate([g0.real, g0.imag], axis=1)         # (A, 2*i, s, a) float64
            g1_ri = jnp.concatenate([g1.real, g1.imag], axis=1)
            kg0 = jnp.einsum("aepstAB,aitB->aepisA", c_p, g0_ri)
            pp_2 = jnp.einsum("aisA,aepisA->aepi", g0_ri, kg0)
            pp = pp_2[..., :n_i_loc] + pp_2[..., n_i_loc:]
            kg1 = jnp.einsum("aepstAB,aitB->aepisA", c_q, g1_ri)
            pr_2 = jnp.einsum("aisA,aepisA->aepi", g0_ri, kg1)
            pr = pr_2[..., :n_i_loc] + pr_2[..., n_i_loc:]
            rr_2 = jnp.einsum("aisA,aeisA->aei", g1_ri, kg1[:, :, 1])
            rr = rr_2[..., :n_i_loc] + rr_2[..., n_i_loc:]
        else:
            g0c = jnp.conj(g0) if jnp.iscomplexobj(g0) else g0
            g1c = jnp.conj(g1) if jnp.iscomplexobj(g1) else g1
            kg0 = jnp.einsum("aepstAB,aitB->aepisA", c_p, g0)
            pp = jnp.einsum("aisA,aepisA->aepi", g0c, kg0).real
            kg1 = jnp.einsum("aepstAB,aitB->aepisA", c_q, g1)
            pr = jnp.einsum("aisA,aepisA->aepi", g0c, kg1).real
            rr = jnp.einsum("aisA,aeisA->aei", g1c, kg1[:, :, 1]).real
        s1 = shift[None, None, :]
        s2 = s1 * s1
        parts = (pp[:, :, 0] + s1 * pp[:, :, 1] + s2 * pp[:, :, 2]
                 - 2.0 * pr[:, :, 0] - 4.0 * s1 * pr[:, :, 1] + rr)
        return jnp.sum(parts * live_mask[:, None, None], axis=0) * inv_nr2

    return jax.jit(_run_batch)


def _slice_state_seq(seq, lo: int, hi: int, n_own: int):
    """Return ``(hi - lo, ...)`` device array from stacked device/host array or legacy list."""
    if isinstance(seq, jax.Array):
        return seq if (lo == 0 and hi == n_own) else seq[lo:hi]
    if isinstance(seq, np.ndarray):
        return jnp.asarray(seq if (lo == 0 and hi == n_own) else seq[lo:hi])
    return jnp.asarray(np.stack(seq[lo:hi], axis=0))


def atom_state_values(pull, states: AtomStates, *, mesh_xy=None):
    """Nonlocal part of :func:`state_values` from this rank's atoms: ``(e, i)``.

    ``pull`` ``(e, 3, n_at, r, r)`` is the kernel part of :func:`closure_pull`.  When
    ``mesh_xy`` is supplied, reduces across process ranks directly on device via
    ``ordered_psum`` before the single tiny ``(e, i)`` D2H transfer (skipping any host
    ``psum_replicate`` bounce).
    """
    n_own = len(states.own)
    if n_own == 0:
        zero_dev = jnp.zeros((int(pull.shape[0]), len(states.shift)), dtype=jnp.float64)
        if mesh_xy is not None:
            return _process_reduce_device(zero_dev, mesh_xy, "sum")
        return np.zeros((int(pull.shape[0]), len(states.shift)), dtype=np.float64)
    pull_dev = pull if isinstance(pull, jax.Array) else np.ascontiguousarray(pull)
    shift_arr = np.ascontiguousarray(states.shift, dtype=np.float64)
    inv_nr2 = np.asarray(1.0 / (float(states.n_r) ** 2), dtype=np.float64)
    idx_own = np.array([a or 0 for a in states.own], dtype=np.int32)
    live_own = np.array([1.0 if a is not None else 0.0 for a in states.own], dtype=np.float64)
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES, tile_units
    n_e = int(pull_dev.shape[0])
    if isinstance(states.fold, jax.Array):
        n_loc, n_b, r = int(states.fold.shape[1]), int(states.fold.shape[2]), int(states.fold.shape[3])
    else:
        f0 = states.fold[0]
        n_loc, n_b, r = int(f0.shape[0]), int(f0.shape[1]), int(f0.shape[2])
    if isinstance(states.g, jax.Array):
        n_i_st, ns = int(states.g.shape[2]), int(states.g.shape[3])
        g_cplx = bool(jnp.iscomplexobj(states.g))
    else:
        g0 = states.g[0]
        n_i_st, ns = int(g0.shape[1]), int(g0.shape[2])
        g_cplx = bool(jnp.iscomplexobj(g0) if isinstance(g0, jax.Array) else np.iscomplexobj(g0))
    if isinstance(states.c, jax.Array):
        c_cplx = bool(jnp.iscomplexobj(states.c))
    else:
        c0 = states.c[0]
        c_cplx = bool(jnp.iscomplexobj(c0) if isinstance(c0, jax.Array) else np.iscomplexobj(c0))
    c_mat_elem = 16.0 if (g_cplx and c_cplx) else 8.0
    c_arr_elem = 16.0 if c_cplx else 8.0
    g_elem = 16.0 if g_cplx else 8.0
    bytes_per_atom = (
        16.0 * n_e * 3 * (r * r)
        + 8.0 * n_e * 3 * n_loc * n_b * r
        + c_mat_elem * 3 * (ns * ns) * n_loc * n_b * r
        + c_mat_elem * n_e * 6 * (ns * ns) * (n_loc * n_loc)
        + g_elem * n_e * 5 * n_i_st * ns * n_loc
        + c_arr_elem * 3 * (ns * ns) * (n_b * n_b)
    )
    chunk = tile_units(bytes_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True)
    if not isinstance(states.g, jax.Array):
        h2d_per_atom = (
            g_elem * 2 * n_i_st * ns * n_loc
            + 8.0 * n_loc * n_b * r
            + c_arr_elem * 3 * (ns * ns) * (n_b * n_b)
        )
        chunk = min(chunk, tile_units(h2d_per_atom, n_own, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
    chunk = max(1, chunk)
    batched_fn = _atom_values_batched_program()
    total_dev = None
    filled = 0
    for k0 in range(0, n_own, chunk):
        lo = min(k0, n_own - chunk)
        hi = lo + chunk
        skip = filled - lo
        idx_ch = np.ascontiguousarray(idx_own[lo:hi], dtype=np.int32)
        fold_ch = _slice_state_seq(states.fold, lo, hi, n_own)
        c_ch = _slice_state_seq(states.c, lo, hi, n_own)
        g_ch = _slice_state_seq(states.g, lo, hi, n_own)
        if skip > 0:
            mask_ch = live_own[lo:hi].copy()
            mask_ch[:skip] = 0.0
        else:
            mask_ch = np.ascontiguousarray(live_own[lo:hi], dtype=np.float64)
        part_dev = batched_fn(pull_dev, idx_ch, fold_ch, c_ch, g_ch, shift_arr, mask_ch, inv_nr2)
        total_dev = part_dev if total_dev is None else (total_dev + part_dev)
        filled = hi
    if mesh_xy is not None:
        return _process_reduce_device(total_dev, mesh_xy, "sum")
    return np.asarray(total_dev)
