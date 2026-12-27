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
from functools import lru_cache
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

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
def _overlap_mats_program(num_segments: int, chunk_size: int):
    """Chunked device ``segment_sum`` of inter-atomic normalized projector overlaps."""
    def _run(beta, a_idx, p_a, b_idx, p_b, seg_ids):
        norms = jnp.linalg.norm(beta, axis=2)                           # (n_at, n_beta)
        inv_norms = jnp.where(
            norms > 1.0e-14, 1.0 / jnp.where(norms > 1.0e-14, norms, 1.0), 0.0)
        beta_t = jnp.swapaxes(beta, 1, 2)                               # (n_at, n_s, n_beta)
        n_beta = beta.shape[1]
        n_chunks = a_idx.shape[0] // chunk_size
        a_c = a_idx.reshape(n_chunks, chunk_size)
        pa_c = p_a.reshape(n_chunks, chunk_size)
        b_c = b_idx.reshape(n_chunks, chunk_size)
        pb_c = p_b.reshape(n_chunks, chunk_size)
        seg_c = seg_ids.reshape(n_chunks, chunk_size)

        def _body(acc, chunk):
            ai, pai, bi, pbi, si = chunk
            ua = beta_t[ai, pai] * inv_norms[ai]                        # (C, n_beta)
            ub = beta_t[bi, pbi] * inv_norms[bi]                        # (C, n_beta)
            outer = ua[:, :, None] * ub[:, None, :]                     # (C, n_beta, n_beta)
            add = jax.ops.segment_sum(
                outer, si, num_segments=num_segments, indices_are_sorted=True)
            return acc + add, None

        init = jnp.zeros((num_segments, n_beta, n_beta), dtype=jnp.float64)
        mats, _ = jax.lax.scan(_body, init, (a_c, pa_c, b_c, pb_c, seg_c))
        return mats

    return jax.jit(_run)


def _max_atom_projector_overlap_device(
    beta,
    lo_a: np.ndarray,
    lo_p: np.ndarray,
    hi_a: np.ndarray,
    hi_p: np.ndarray,
    seg_ids: np.ndarray,
    n_pairs: int,
) -> float:
    """Compute ``max_{a < b} ||<beta_a|beta_b>||_2`` on device without copying ``beta`` to host."""
    chunk_size = 4096
    # Bucket num_segments to power of 2 to keep XLA compile cache tiny.
    num_segments = 1 << max(6, int(n_pairs - 1).bit_length())
    n_beta = int(beta.shape[1])
    # Cap each host->device index transfer well below PJRT_DOUBLE_BUF_BYTES.
    max_entries_per_call = 1 << 20                                      # ~20 MB of int32 indices
    prog = _overlap_mats_program(num_segments, chunk_size)
    mats_total = np.zeros((n_pairs, n_beta, n_beta), dtype=np.float64)
    n_tot = int(seg_ids.size)
    for start in range(0, n_tot, max_entries_per_call):
        stop = min(start + max_entries_per_call, n_tot)
        m = stop - start
        pad = (-m) % chunk_size
        if pad == 0:
            a_arr = np.ascontiguousarray(lo_a[start:stop], dtype=np.int32)
            pa_arr = np.ascontiguousarray(lo_p[start:stop], dtype=np.int32)
            b_arr = np.ascontiguousarray(hi_a[start:stop], dtype=np.int32)
            pb_arr = np.ascontiguousarray(hi_p[start:stop], dtype=np.int32)
            s_arr = np.ascontiguousarray(seg_ids[start:stop], dtype=np.int32)
        else:
            a_arr = np.zeros(m + pad, dtype=np.int32)
            pa_arr = np.zeros(m + pad, dtype=np.int32)
            b_arr = np.zeros(m + pad, dtype=np.int32)
            pb_arr = np.zeros(m + pad, dtype=np.int32)
            s_arr = np.full(m + pad, num_segments, dtype=np.int32)
            a_arr[:m] = lo_a[start:stop]
            pa_arr[:m] = lo_p[start:stop]
            b_arr[:m] = hi_a[start:stop]
            pb_arr[:m] = hi_p[start:stop]
            s_arr[:m] = seg_ids[start:stop]
        part = prog(
            beta,
            jnp.asarray(a_arr), jnp.asarray(pa_arr),
            jnp.asarray(b_arr), jnp.asarray(pb_arr),
            jnp.asarray(s_arr),
        )
        mats_total += np.asarray(part)[:n_pairs]
    return float(np.linalg.svd(mats_total, compute_uv=False).max())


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
    # Filter in native int32 BEFORE casting/divmod to avoid touching non-overlapping grid points.
    multi = cover[:, 1] < sentinel
    if not bool(multi.any()):
        return 0.0
    rows = cover[multi]
    ncols = rows.shape[1]
    a_rows, p_rows = np.divmod(rows, n_s)
    lo_as, hi_as, lo_ps, hi_ps = [], [], [], []
    for i in range(ncols - 1):
        a1_col, p1_col = a_rows[:, i], p_rows[:, i]
        for j in range(i + 1, ncols):
            valid = rows[:, j] < sentinel
            if not bool(valid.any()):
                continue
            a1, p1 = a1_col[valid], p1_col[valid]
            a2, p2 = a_rows[valid, j], p_rows[valid, j]
            swap = a1 > a2
            lo_a = np.where(swap, a2, a1)
            hi_a = np.where(swap, a1, a2)
            lo_p = np.where(swap, p2, p1)
            hi_p = np.where(swap, p1, p2)
            # Only distinct atoms (sphere_points guarantees unique points per atom).
            diff = lo_a != hi_a
            if not bool(diff.any()):
                continue
            lo_as.append(lo_a[diff])
            hi_as.append(hi_a[diff])
            lo_ps.append(lo_p[diff])
            hi_ps.append(hi_p[diff])
    if not lo_as:
        return 0.0
    lo_a_all = np.concatenate(lo_as)
    hi_a_all = np.concatenate(hi_as)
    lo_p_all = np.concatenate(lo_ps)
    hi_p_all = np.concatenate(hi_ps)
    pair_keys = lo_a_all.astype(np.int64) * n_at + hi_a_all.astype(np.int64)
    order = np.argsort(pair_keys, kind="quicksort")
    keys_s = pair_keys[order]
    lo_a_s = lo_a_all[order]
    hi_a_s = hi_a_all[order]
    lo_p_s = lo_p_all[order]
    hi_p_s = hi_p_all[order]
    breaks = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [keys_s.size]))
    n_pairs = int(starts.size)

    # When beta is already resident on an accelerator and no host copy was supplied,
    # compute the overlap matrices directly on device via chunked segment_sum.
    use_device = False
    if beta_host is None and isinstance(projectors.beta, jax.Array):
        from lxkit import device_vendor
        devs = projectors.beta.devices()
        if devs and device_vendor(next(iter(devs))) != "cpu":
            use_device = True
    if use_device:
        seg_ids = np.repeat(np.arange(n_pairs, dtype=np.int32), ends - starts)
        return _max_atom_projector_overlap_device(
            projectors.beta, lo_a_s, lo_p_s, hi_a_s, hi_p_s, seg_ids, n_pairs)

    beta = np.asarray(projectors.beta if beta_host is None else beta_host, dtype=np.float64)
    norms = np.sqrt(np.einsum("abs,abs->ab", beta, beta))               # zero-copy norm
    inv_norms = np.where(norms > 1.0e-14, 1.0 / np.where(norms > 1.0e-14, norms, 1.0), 0.0)
    mats = np.empty((n_pairs, n_beta, n_beta), dtype=np.float64)
    uniq_a = lo_a_s[starts]
    uniq_b = hi_a_s[starts]
    for k in range(n_pairs):
        st, en = int(starts[k]), int(ends[k])
        ai, bi = int(uniq_a[k]), int(uniq_b[k])
        mats[k] = ((beta[ai][:, lo_p_s[st:en]] @ beta[bi][:, hi_p_s[st:en]].T)
                   * (inv_norms[ai, :, None] * inv_norms[bi, None, :]))
    return float(np.linalg.svd(mats, compute_uv=False).max())


class Projectors(NamedTuple):
    """The nonlocal potential of all atoms on their spheres of FFT grid points.

    ``index`` (n_at, n_s) points into the flattened grid and ``position`` (n_at, n_s, 3)
    is the crystal position of the point (not wrapped).  ``beta`` (n_at, n_beta, n_s) are
    real, ``coupling`` (n_at, ns, ns, n_beta, n_beta) in Ry.  Zero padded.  ``cover`` is
    the :func:`cover_table`.
    """

    index: jax.Array
    position: jax.Array
    beta: jax.Array
    coupling: jax.Array
    cover: jax.Array


class Hamiltonian(NamedTuple):
    """What :func:`orbital_functions` applies: ``p^2 + v_loc + projectors``, on the FFT grid."""

    g_cart: jax.Array                   # (3, n_r), Cartesian G of the box, FFT order
    cart: jax.Array                     # K_cart = K_crys @ cart
    v_loc: jax.Array                    # (nx, ny, nz), Ry
    projectors: Projectors | None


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
    grid = ham.v_loc.shape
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
    v_shift = (ham.v_loc[None, None] - eps[:, None, None, None, None]
               if real_gamma else ham.v_loc)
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
            *(r_all[11 + a] + v_shift * grads[a] for a in range(3)),
            *(r_all[4 + i] for i in range(6)),
            0.5 * (t_psi + v_shift * psi),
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
        t_full = jnp.sum(k_cart * k_cart, axis=0) - eps[:, None, None, None, None]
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
        r4[0] + v_shift * p,
        *(r4[1 + a] + v_shift * grads[a] for a in range(3)),
        *(r11[4 + i] for i in range(6)),
        0.5 * (t_psi + v_shift * psi + p),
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

    ``weights`` ``(set, nb)`` are the occupations over ``N_k``.  Fuses all orbital sets in a
    single pass per left channel ``I`` (5 passes instead of ``5 * n_sets``) without forming
    tiny batched matmuls per grid point.
    """
    is_c = jnp.iscomplexobj(functions)
    left = remainder(functions)
    size = (jnp.sum(jnp.mean(left.real**2 + left.imag**2, axis=-1), axis=-1)
            if is_c else jnp.sum(jnp.mean(left * left, axis=-1), axis=-1))
    for i in range(N_LEFT):
        gi = functions[i]                                               # (nb, ns, n_r)
        if is_c:
            prod = jnp.sum(gi.real * functions.real + gi.imag * functions.imag, axis=-2)
        else:
            prod = jnp.sum(gi * functions, axis=-2)                     # (N_ORB, nb, n_r)
        add_i = jnp.sum(weights[:, None, :, None] * prod[None], axis=2)  # (set, N_ORB, n_r)
        theta = theta.at[:, i].add(add_i)
    return theta, spill + weights @ size


def table_values(pull, functions):
    """``sum_IJr pull[e, I, J, r] Re conj(g_I) g_J`` orbital by orbital: ``(e, nb)``.

    The transpose of :func:`add_tables` for one orbital with ``f = 1``.  Fuses all ``e``
    channels in one pass over ``I`` (5 passes instead of ``5 * e``).
    """
    is_c = jnp.iscomplexobj(functions)
    out = jnp.zeros((pull.shape[0], functions.shape[1]), dtype=jnp.float64)
    for i in range(N_LEFT):
        gi = functions[i]
        if is_c:
            prod = jnp.sum(gi.real * functions.real + gi.imag * functions.imag, axis=-2)
        else:
            prod = jnp.sum(gi * functions, axis=-2)                     # (N_ORB, nb, n_r)
        out = out + jnp.sum(pull[:, i, :, None, :] * prod[None, :, :, :], axis=(1, 3))
    return out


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


@lru_cache(maxsize=16)
def _power_step_program(grid: tuple, pair_real: bool = False):
    """Batched ``(beta, h_0 beta, h_0^2 beta)`` on atom spheres and ``<beta|h_0^{0,1}|beta>``.

    Operates on ``z (A, n_b, n_G)`` with left-side ``z_left (A, n_b_left, n_G)`` (single-atom
    :func:`nonlocal_powers` passes ``A = 1``).  Cuts 6 -> 4 FFTs generally and 6 -> 2
    full-width FFTs when ``pair_real=True`` (2-for-1 complex pairing of real projectors).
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

    def _finish(all_b, first, z_left, z, indices, counts):
        # all_b: (3, A, n_b, n_r) -> gathered (A, 3, n_b, n_s)
        gathered = jax.vmap(lambda ba, idx: ba[:, :, idx])(
            jnp.swapaxes(all_b, 0, 1), indices)
        mask = jnp.arange(indices.shape[1])[None, :] < counts[:, None]
        gathered = jnp.where(mask[:, None, None, :], gathered, 0.0)
        gam0 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), z)
        gam1 = jnp.einsum("abg,acg->abc", jnp.conj(z_left), first)
        return gathered, gam0, gam1

    def _step_complex(z, z_left, cells, neg_cells, t, v_loc, indices, counts):
        a_cnt, n_b = int(z.shape[0]), int(z.shape[1])
        b0, b1, b2, g1 = _fft_core(z.reshape(a_cnt * n_b, z.shape[2]), cells, t, v_loc)
        first = full.gather_from_compact(g1, cells, compact_index=True).reshape(a_cnt, n_b, -1)
        all_b = jnp.stack([b0, b1, b2], axis=0).reshape(3, a_cnt, n_b, -1)
        return _finish(all_b, first, z_left, z, indices, counts)

    def _step_real(z, z_left, cells, neg_cells, t, v_loc, indices, counts):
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
        return _finish(all_real, first, z_left, z, indices, counts)

    return jax.jit(_step_real if pair_real else _step_complex)


def z_inversion_error(z_batch, cells, grid: tuple) -> float:
    """Verify ``Z(G) == conj(Z(-G))`` on the G list so real-paired FFTs cannot disarm reality gates."""
    if int(z_batch.shape[0]) == 0 or int(z_batch.shape[1]) == 0 or int(z_batch.shape[2]) == 0:
        return 0.0
    grid_t = tuple(int(n) for n in grid)
    n_r = grid_t[0] * grid_t[1] * grid_t[2]
    c = np.asarray(cells, dtype=np.int32).reshape(-1)
    if bool(np.any((c < 0) | (c >= n_r))):
        return 1.0
    neg_c = negate_box_cells(c, grid_t)
    order = np.argsort(c)
    c_sorted = c[order]
    pos = np.searchsorted(c_sorted, neg_c)
    pos_c = np.minimum(pos, c_sorted.size - 1)
    if not bool(np.all((pos < c_sorted.size) & (c_sorted[pos_c] == neg_c))):
        return 1.0
    partner = order[pos_c]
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
    power_step = _power_step_program(grid, pair_real=pair_real)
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
    """Batched :func:`nonlocal_powers` across ``n_own`` atoms, returning device ``b_own``.

    Shares one ``v_loc``/``t`` read across each ``TILE_BYTES``-bounded batch of own atoms and
    returns ``(b_own_dev (n_own, 3*n_beta, n_s), c_own_list)`` with ``b_own_dev`` kept on
    device (zero D2H round-trip before device gather / ``sphere_kernels``).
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
        return jnp.zeros((0, 3 * nb, n_s), jnp.float64), []

    # Fallback to per-atom tiled path if even a single atom exceeds TILE_BYTES.
    if bytes_per_atom > float(TILE_BYTES):
        b_list, c_list = [], []
        for i in range(n_own):
            bi, ci = nonlocal_powers(
                z_dev[i], cells_dev, couplings[i], v_loc,
                cart=cart, index=indices_np[i], t=t, z_is_real=z_is_real)
            bi[:, int(counts_np[i]):] = 0.0
            b_list.append(jnp.asarray(bi))
            c_list.append(ci)
        return jnp.stack(b_list, axis=0), c_list

    neg_cells_dev = (jnp.asarray(negate_box_cells(cells, grid), dtype=jnp.int32)
                     if pair_real else cells_dev)
    a_chunk = min(n_own, tile_units(bytes_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True))
    prog = _power_step_program(grid, pair_real=pair_real)
    indices_dev = jnp.asarray(indices_np)
    counts_dev = jnp.asarray(counts_np)

    # Run equal-sized chunks (overlapping last tile if needed) so XLA compiles only one shape.
    b_parts: list[jax.Array] = [None] * n_own                           # type: ignore[list-item]
    c_list: list[np.ndarray] = [None] * n_own                           # type: ignore[list-item]
    for k in range(0, n_own, a_chunk):
        lo = min(k, n_own - a_chunk)
        hi = lo + a_chunk
        z_sl = z_dev[lo:hi]
        b_ch, gam0_ch, gam1_ch = prog(
            z_sl, z_sl, cells_dev, neg_cells_dev, t, v_loc,
            indices_dev[lo:hi], counts_dev[lo:hi],
        )
        gam0_np, gam1_np = np.asarray(gam0_ch), np.asarray(gam1_ch)
        for j in range(hi - lo):
            idx_a = lo + j
            if b_parts[idx_a] is None:
                b_parts[idx_a] = b_ch[j].reshape(3 * nb, n_s)
                c_list[idx_a] = _coupling_powers(np.asarray(couplings[idx_a]), gam0_np[j], gam1_np[j])
    return jnp.stack(b_parts, axis=0), c_list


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


def _kernel_action_batched(density, c, y):
    """Batched ``core_kappa y``: ``density (A, set, 6, s, t, a, b)``, ``c (A, 3, s, t, x, y)``,
    ``y (A, a, x, v)`` -> ``(A, set, 3, a, x, v)``, real."""
    cy = jnp.einsum("emstxy,ebyv->emstbxv", c, y)
    out = [0.0, 0.0, 0.0]
    for n, (kappa, m) in enumerate(_POWERS):
        out[kappa - 1] = out[kappa - 1] + jnp.einsum(
            "epstab,estbxv->epaxv", density[:, :, n], cy[:, m - 1]).real
    return jnp.stack(out, axis=2)


def _kernel_action_per_op_batched(density, c, y):
    """Batched ``core_(p, kappa) y_(p, kappa)``: ``y (A, set, 3, a, x, v)`` -> same shape."""
    out = [0.0, 0.0, 0.0]
    for n, (kappa, m) in enumerate(_POWERS):
        cy = jnp.einsum("estxy,epbyv->epstbxv", c[:, m - 1], y[:, :, kappa - 1])
        out[kappa - 1] = out[kappa - 1] + jnp.einsum(
            "epstab,epstbxv->epaxv", density[:, :, n], cy).real
    return jnp.stack(out, axis=2)


def _inverse_root(gram, keep: int):
    from distrib_la import eigh_local
    ev, u = eigh_local(gram)
    ev, u = ev[..., ::-1][..., :keep], u[..., ::-1][..., :keep]
    ok = ev > 1.0e-13 * jnp.maximum(ev[..., :1], jnp.finfo(ev.dtype).tiny)
    scale = jnp.where(ok, 1.0 / jnp.sqrt(jnp.where(ok, ev, 1.0)), 0.0)
    return u * scale[..., None, :]


def _chol_or_eigh_whiten(gram, rhs, n: int, *, reg: float = 1.0e-14, cond_tol: float = 0.0):
    """Whiten ``rhs (..., n, m)`` by ``gram (..., n, n)^{-1/2}`` via Cholesky + ``eigh_local`` fallback.

    Falls back via a single outer ``lax.cond`` to :func:`distrib_la.eigh_local` only when
    Cholesky is non-finite or (if ``cond_tol > 0``) ill-conditioned.
    """
    from distrib_la import tri_solve_local
    g_sym = 0.5 * (gram + jnp.swapaxes(gram, -1, -2))
    diag = jnp.abs(jnp.diagonal(g_sym, axis1=-2, axis2=-1))
    diag_max = jnp.max(diag, axis=-1)
    alive = diag_max > jnp.finfo(g_sym.dtype).tiny
    eye = jnp.eye(n, dtype=g_sym.dtype)
    g_reg = g_sym + (reg * diag_max)[..., None, None] * eye if reg > 0.0 else g_sym
    g_safe = jnp.where(alive[..., None, None], g_reg, eye)
    chol = jnp.linalg.cholesky(g_safe)
    ok = jnp.all(jnp.isfinite(chol))
    if cond_tol > 0.0:
        c_diag = jnp.diagonal(chol, axis1=-2, axis2=-1)
        c_max = jnp.max(c_diag, axis=-1, keepdims=True)
        ok = ok & jnp.all(jnp.where(
            alive[..., None],
            c_diag > cond_tol * jnp.maximum(c_max, jnp.finfo(c_diag.dtype).tiny),
            True,
        ))

    def _fast(op):
        rhs_, chol_, alive_, _ = op
        q = tri_solve_local(chol_, rhs_)
        return jnp.where(alive_[..., None, None], q, 0.0)

    def _slow(op):
        rhs_, _, _, g_ = op
        return jnp.matmul(jnp.swapaxes(_inverse_root(g_, n), -1, -2), rhs_)

    return jax.lax.cond(ok, _fast, _slow, (rhs, chol, alive, g_sym))


def _orth_rows(phi, metric, n_local: int, *, exact: bool = False):
    """Metric-orthonormalize rows ``phi (..., n_local, n_s)`` in envelope ``metric``."""
    gram = jnp.matmul(phi * metric[..., None, :], jnp.swapaxes(phi, -1, -2))
    return _chol_or_eigh_whiten(
        gram, phi, n_local,
        reg=0.0 if exact else 1.0e-14,
        cond_tol=1.0e-6 if exact else 0.0,
    )


def _abs2(z):
    return z.real * z.real + z.imag * z.imag if jnp.iscomplexobj(z) else z * z


def _sketch_omega(orb_ids, key, n_local: int, ns: int):
    return jax.vmap(
        lambda oid: jax.random.normal(
            jax.random.fold_in(key, oid), (n_local, 4 * ns), jnp.float64)
    )(orb_ids)


def _weighted_orbital_rows(u, phase_k, w, unit, real_gamma: bool = False):
    """Prepare Bloch-phased orbitals ``x``, squared weights ``wf``, sketch rows, and 2D rows."""
    lead = u.shape[:-4]
    n_i, ns, n_s = int(u.shape[-3]), int(u.shape[-2]), int(u.shape[-1])
    x = u if (real_gamma or phase_k is None) else u * phase_k[..., None, :, None, :]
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
    def _step(phi_acc, u_chunk, phase, k_chunk, w_chunk, id_chunk, unit, key):
        _, _, rows, _ = _weighted_orbital_rows(u_chunk, phase[k_chunk], w_chunk, unit)
        omega = _sketch_omega(id_chunk, key, n_local, int(u_chunk.shape[2]))
        return phi_acc + jnp.einsum("blc,bcs->ls", omega, rows)

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _local_orth_program(n_local: int, exact: bool = True):
    """Orthonormalize ``phi (n_local, n_s)`` in the projector envelope ``metric``."""
    def _orth(phi, metric):
        return _orth_rows(phi, metric, n_local, exact=exact)

    return jax.jit(_orth)


@lru_cache(maxsize=4)
def _local_power_program():
    """One subspace power-iteration accumulation step over a bounded orbital chunk."""
    def _step(phi_acc, phi_m, u_chunk, phase, k_chunk, w_chunk, unit):
        _, _, _, rows = _weighted_orbital_rows(u_chunk, phase[k_chunk], w_chunk, unit)
        return phi_acc + (rows @ phi_m).T @ rows

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=4)
def _local_project_program():
    """Project one bounded orbital chunk onto ``phi`` and accumulate captured weight."""
    def _step(caught, whole, phi_m, metric, u_chunk, phase, k_chunk, w_chunk, unit):
        x, wf, _, _ = _weighted_orbital_rows(u_chunk, phase[k_chunk], w_chunk, unit)
        g_chunk = x @ phi_m                                         # (2, blk, ns, n_local)
        c_add = jnp.sum(wf * _abs2(g_chunk))
        w_add = jnp.sum((wf * _abs2(x)) @ metric)
        return caught + c_add, whole + w_add, g_chunk

    return jax.jit(_step, donate_argnums=(0, 1))


@lru_cache(maxsize=16)
def _local_functions_batched_program(n_local: int, real_gamma: bool = False):
    """Fused single-chunk batched local orbital compression across ``a_batch`` atoms."""
    def _run(u_batch, pos_batch, k_crys, k_of, w_basis, orb_ids, b_batch, unit, key):
        a_cnt, _, n_i, ns, n_s = (int(d) for d in u_batch.shape)
        norm = jnp.linalg.norm(b_batch, axis=-1, keepdims=True)
        metric = jnp.sum((b_batch / jnp.where(norm > 0.0, norm, 1.0)) ** 2, axis=-2)
        phase_k = (None if real_gamma
                   else jnp.exp(2j * jnp.pi * jnp.einsum("kc,asc->aks", k_crys, pos_batch))[:, k_of])
        x, wf, rows_sk, rows_2d = _weighted_orbital_rows(
            u_batch, phase_k, w_basis, unit, real_gamma=real_gamma)
        omega = _sketch_omega(orb_ids, key, n_local, ns)
        phi = jnp.einsum("ilc,aics->als", omega[:, :, :2 * ns] if real_gamma else omega, rows_sk)

        for _ in range(3):
            phi = _orth_rows(phi, metric, n_local, exact=False)
            phi_m = jnp.swapaxes(phi * metric[:, None, :], -1, -2)
            phi = jnp.matmul(jnp.swapaxes(jnp.matmul(rows_2d, phi_m), -1, -2), rows_2d)

        phi = _orth_rows(phi, metric, n_local, exact=True)
        phi_m = jnp.swapaxes(phi * metric[:, None, :], -1, -2)
        g = jnp.matmul(x.reshape(a_cnt, -1, n_s), phi_m).reshape(a_cnt, 2, n_i, ns, n_local)
        caught = jnp.sum(wf * _abs2(g), axis=(1, 2, 3, 4))
        whole = jnp.sum(jnp.sum(wf * _abs2(x), axis=(1, 2, 3)) * metric, axis=-1)
        left_out = jnp.where(
            whole <= 1.0e-30, 0.0, jnp.maximum(0.0, 1.0 - caught / jnp.maximum(whole, 1.0e-30)))
        return phi, g, left_out

    return jax.jit(_run)


def _stream_local_functions(u_atom, phase_dev, k_of_np, w_basis_np, orb_ids_np, b_dev, unit: float,
                            key, *, n_local: int, block: int, n_s: int):
    """Stream ``u_atom (2, n_i, ns, n_s_in)`` from host in ``<= 256 MiB`` chunks.

    Returns ``(phi_dev (n_local, n_s), g_dev (2, n_i, ns, n_local), left_out_float)``.
    Avoids ever padding or transferring the full ``u_atom`` monolith to device.
    """
    n_orig, ns, n_s_in = int(u_atom.shape[1]), int(u_atom.shape[2]), int(u_atom.shape[3])
    pad_s = n_s - n_s_in
    norm = jnp.linalg.norm(b_dev, axis=1, keepdims=True)
    metric = jnp.sum((b_dev / jnp.where(norm > 0, norm, 1.0)) ** 2, axis=0)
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
    orth_reg_fn = _local_orth_program(n_local, False)
    orth_exact_fn = _local_orth_program(n_local, True)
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

    phi = jnp.zeros((n_local, n_s), dtype=jnp.float64)
    for _, (u_d, k_d, w_d, id_d, _) in _iter_chunks():
        phi = sketch_fn(phi, u_d, phase_dev, k_d, w_d, id_d, unit_dev, key)

    for _ in range(3):
        phi = orth_reg_fn(phi, metric)
        phi_m = (phi * metric).T
        phi_next = jnp.zeros((n_local, n_s), dtype=jnp.float64)
        for _, (u_d, k_d, w_d, _, _) in _iter_chunks():
            phi_next = power_fn(phi_next, phi_m, u_d, phase_dev, k_d, w_d, unit_dev)
        phi = phi_next

    phi = orth_exact_fn(phi, metric)
    phi_m = (phi * metric).T
    caught = jnp.zeros((), dtype=jnp.float64)
    whole = jnp.zeros((), dtype=jnp.float64)
    g_chunks = []
    for _, (u_d, k_d, w_d, _, m) in _iter_chunks():
        caught, whole, g_c = proj_fn(
            caught, whole, phi_m, metric, u_d, phase_dev, k_d, w_d, unit_dev)
        g_chunks.append(g_c[:, :m])
    g_dev = g_chunks[0] if len(g_chunks) == 1 else jnp.concatenate(g_chunks, axis=1)

    caught_f, whole_f = float(caught), float(whole)
    left_out = 0.0 if whole_f <= 1.0e-30 else max(0.0, 1.0 - caught_f / whole_f)
    return phi, g_dev, left_out


@lru_cache(maxsize=8)
def _atom_kernel_program(n_local: int, n_probe: int, rank: int):
    """``K_kappa`` of one atom (2D ``phi``) or ``a_batch`` atoms (3D ``phi``) from ``g``.

    Uses oversampled randomized range finding with 1 subspace power iteration (Cholesky + TRSM
    fast path with ``lax.cond`` fallback to ``eigh_local``), reused ``gh0``/``gh``, and an
    algebraic ``m_dim``-space test-probe residual check ``kernel_err``.  Never wraps
    ``eigh_local`` inside ``vmap`` so CUDA HLO preserves conditional Jacobi fallback.
    """
    from distrib_la import eigh_local

    def _run(phi, g, w, shift, b, c, n_r):
        batched = (phi.ndim == 3)
        if not batched:
            phi, g, b, c = phi[None], g[None], b[None], c[None]
        a_cnt, n_s = int(phi.shape[0]), int(phi.shape[-1])
        n_b, n_sets = int(b.shape[1]), int(w.shape[0])
        n_pow = max(int(n_probe), math.ceil((int(rank) + 48) / (3 * max(1, n_sets))))
        keys = jax.random.split(jax.random.key(7), 3)
        d = _pair_coefficients(shift)
        mixed = d[None, :, 0, :, None, None] * g[:, 0, None] + d[None, :, 1, :, None, None] * g[:, 1, None]
        rest = d[None, :, 1, :, None, None] * g[:, 0, None] + d[None, :, 2, :, None, None] * g[:, 1, None]
        density = (jnp.einsum("pi,eisa,enitb->epnstab", w, jnp.conj(g[:, 0]), mixed)
                   + jnp.einsum("pi,eisa,enitb->epnstab", w, jnp.conj(g[:, 1]), rest))
        f = (phi[:, :, None, :] * b[:, None, :, :]).reshape(a_cnt, -1, n_s)  # (A, m_dim, n_s)
        m_dim = int(f.shape[1])
        gram = jnp.matmul(f, jnp.swapaxes(f, -1, -2))                       # (A, m_dim, m_dim)

        # Oversampled range-finder + 1 subspace power iteration h_1 = K(Q_0).
        probe_vec = jax.random.normal(keys[1], (n_s, n_pow), f.dtype)
        probe = jnp.matmul(f, probe_vec).reshape(a_cnt, n_local, n_b, n_pow)
        h0 = _kernel_action_batched(density, c, probe)                      # (A, set, 3, a, x, n_pow)
        h0_m = h0.reshape(a_cnt, n_sets * 3, m_dim, n_pow)
        gh0 = jnp.matmul(gram[:, None], h0_m)                               # (A, set*3, m_dim, n_pow)
        g_batch = jnp.matmul(jnp.swapaxes(h0_m, -1, -2), gh0)               # (A, set*3, n_pow, n_pow)
        y0_m = jnp.swapaxes(
            _chol_or_eigh_whiten(g_batch, jnp.swapaxes(gh0, -1, -2), n_pow), -1, -2)
        y0 = y0_m.reshape(a_cnt, n_sets, 3, n_local, n_b, n_pow)
        h1 = _kernel_action_per_op_batched(density, c, y0)
        size = jnp.sqrt(jnp.sum(h1**2, axis=(3, 4, 5), keepdims=True))
        h1 = h1 / jnp.where(size > 0, size, 1.0)
        h = jnp.moveaxis(h1, (3, 4), (1, 2)).reshape(a_cnt, m_dim, -1)      # (A, m_dim, n_cols)
        gh = jnp.matmul(gram, h)
        inv_r2 = _inverse_root(jnp.matmul(jnp.swapaxes(h, -1, -2), gh), rank)
        dual = jnp.matmul(h, inv_r2)                                        # basis = f^T dual
        fold = jnp.matmul(gh, inv_r2)                                       # f = fold basis^T
        basis_raw = jnp.matmul(jnp.swapaxes(f, -1, -2), dual)               # (A, n_s, rank)

        # Independent test-probe residual check via direct sphere-space residual
        # ||f^T h_test - basis (fold^T h_test)||_F / ||f^T h_test||_F (machine-precision floor).
        v_test = jax.random.normal(keys[2], (n_s, _PROBE_TEST), f.dtype)
        h_test = _kernel_action_batched(
            density, c, jnp.matmul(f, v_test).reshape(a_cnt, n_local, n_b, _PROBE_TEST))
        h_test_m = h_test.reshape(a_cnt, n_sets * 3, m_dim, _PROBE_TEST)
        kv_test = jnp.matmul(jnp.swapaxes(f, -1, -2)[:, None], h_test_m)
        c_proj = jnp.matmul(jnp.swapaxes(fold, -1, -2)[:, None], h_test_m)
        res_test = kv_test - jnp.matmul(basis_raw[:, None], c_proj)
        err_den = jnp.sum(kv_test ** 2, axis=(-2, -1))
        err_num = jnp.sum(res_test ** 2, axis=(-2, -1))
        kernel_err = jnp.sqrt(jnp.max(jnp.where(
            err_den > 1.0e-30, err_num / jnp.maximum(err_den, 1.0e-30), 0.0), axis=-1))

        fold_shape = fold.reshape(a_cnt, n_local, n_b, rank)
        k_fold = _kernel_action_batched(density, c, fold_shape)
        small = jnp.einsum("eaxr,epkaxq->epkrq", fold_shape, k_fold) / n_r**2
        small = 0.5 * (small + jnp.swapaxes(small, -1, -2))
        size = jnp.sqrt(jnp.sum(small**2, axis=(-2, -1), keepdims=True))
        k_norm = (small / jnp.where(size > 0, size, 1.0)).reshape(a_cnt, -1, rank, rank)
        ev, u = eigh_local(jnp.sum(jnp.matmul(k_norm, k_norm), axis=1))
        ev, u = ev[..., ::-1], u[..., ::-1]
        basis_out = jnp.matmul(basis_raw, u)
        kernel_out = jnp.einsum("ear,epkab,ebq->epkrq", u, small, u)
        fold_out = jnp.matmul(fold, u).reshape(a_cnt, n_local, n_b, rank)
        if not batched:
            return dict(
                basis=basis_out[0], kernel=kernel_out[0], weight=ev[0],
                fold=fold_out[0], kernel_err=kernel_err[0],
            )
        return dict(
            basis=basis_out, kernel=kernel_out, weight=ev,
            fold=fold_out, kernel_err=kernel_err,
        )

    return jax.jit(_run)


@dataclass(frozen=True)
class AtomStates:
    """What a rank keeps of its own atoms to evaluate single states later."""

    own: tuple                      # global atom numbers (None: a repeat, not counted)
    g: list                         # (2, i, spin, a): psi and (H - eps) psi in the local functions
    fold: list                      # (a, x, r): products phi_a b_x in the kernel basis
    c: list                         # (3, spin, spin, x, y)
    shift: np.ndarray               # (i,): e_ref - eps
    n_r: int


@lru_cache(maxsize=2)
def _sphere_tier_metrics_program():
    """Fused cross-rank-identical tier convergence metrics (avoids rank-divergent eager compiles)."""
    def _run(live_mask, weight, basis, kernel, lo, kerr, tol):
        w_fin = jnp.all(jnp.where(live_mask[:, None], jnp.isfinite(weight), True))
        b_fin = jnp.all(jnp.where(live_mask[:, None, None], jnp.isfinite(basis), True))
        k_fin = jnp.all(jnp.where(live_mask[:, None, None, None, None], jnp.isfinite(kernel), True))
        lo_fin = jnp.all(jnp.where(live_mask, jnp.isfinite(lo), True))
        ke_fin = jnp.all(jnp.where(live_mask, jnp.isfinite(kerr), True))
        finite_all = w_fin & b_fin & k_fin & lo_fin & ke_fin
        need_per = jnp.sum(weight > (tol ** 2) * weight[:, :1], axis=1)
        need_loc = jnp.max(jnp.where(live_mask, need_per, 1))
        lo_loc = jnp.max(jnp.where(live_mask, lo, 0.0))
        ke_loc = jnp.max(jnp.where(live_mask, kerr, 0.0))
        return jnp.stack([
            finite_all.astype(jnp.float64),
            need_loc.astype(jnp.float64),
            lo_loc.astype(jnp.float64),
            ke_loc.astype(jnp.float64),
        ])

    return jax.jit(_run)


def sphere_kernels(orbitals, atoms, *, n_atoms: int, n_r: int, e_ref: float, weights,
                   n_s: int, unit: float = 1.0, tol: float = 1.0e-6, reduce=None, gather=None,
                   gather_device=None, band_of=None):
    """``K_kappa`` of every atom for each orbital set, and what single states need.

    ``atoms`` is a list of ``(number, index, position, b, c)`` for the atoms THIS rank
    works on (number None: computed to keep the ranks in step, not counted): the points
    of :func:`sphere_points` with the powers of :func:`nonlocal_powers` (``b`` at those
    points) built with ``v_loc - e_ref``.  ``orbitals`` is ``(k_crys (n_k, 3), k_of (i,),
    eps (i,), u)``; ``u[a]`` ``(2, i, n_spin, n_s)`` are ``psi`` and ``(H - eps) psi``
    (periodic parts) at the points of own atom ``a``, zero padded to ``n_s`` points and
    normalized to ``mean |psi|^2 = 1``.  ``weights`` ``(set, i)`` are the occupations over
    ``N_k`` of each set; the basis serves all sets.  ``unit`` (Ry) is the edge, in which the
    remainders count.  ``tol`` is the relative weight a basis may drop.
    ``reduce(number, op)`` combines the ranks ('max', 'or'), ``gather(values, numbers)``
    collects one block per atom; None on a single process.  When ``gather_device`` is
    supplied (``(n_own, ...) -> (n_atoms, ...)`` on device), ``basis.basis`` and ``kernels``
    are gathered directly on device with zero CPU bounce.  ``band_of`` ``(i,)`` (optional,
    ``-1`` on padded slots) gives canonical ``(k, band)`` PRNG keys for P-invariance.

    Returns ``(SphereBasis, kernels (set, 3, n_at, r, r), AtomStates, worst orbital weight
    left out)``.
    """
    reduce = reduce or (lambda a, op: a)
    if gather is None:
        def gather(values, numbers):
            return np.stack([values[numbers.index(a)] for a in range(n_atoms)])
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES, tile_units
    k_crys, k_of, eps, u = orbitals
    k_crys_np = np.asarray(k_crys, dtype=np.float64)
    k_of_np = np.asarray(k_of, dtype=np.int32)
    weights = np.asarray(weights, float)
    shift, n_i = e_ref - np.asarray(eps, dtype=np.float64), len(eps)
    n_own = len(atoms)
    u_is_dev = isinstance(u, jax.Array)
    u0 = u[0]
    ns = int(u0.shape[2])
    u_is_real = not (jnp.iscomplexobj(u0) if isinstance(u0, jax.Array) else np.iscomplexobj(u0))
    elem_bytes = 8.0 if u_is_real else 16.0
    # Cap each H2D chunk of u[a] to <= 256 MiB and working set <= TILE_BYTES.
    h2d_per_orb = elem_bytes * 2 * ns * n_s
    work_per_orb = 16.0 * 8 * ns * n_s
    block = min(
        tile_units(h2d_per_orb, n_i, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True),
        tile_units(work_per_orb, n_i, cap_bytes=TILE_BYTES, balanced=True),
    )
    # MP-smearing weights may be slightly negative: use |weights| for the non-negative basis metric.
    abs_w = np.abs(weights)
    denom = np.maximum(abs_w.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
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

    # Check projector reality without bouncing device-resident real arrays through CPU.
    def _is_nonreal_b(b_arr) -> bool:
        xp = jnp if isinstance(b_arr, jax.Array) else np
        if not xp.iscomplexobj(b_arr):
            return False
        nb_third = int(b_arr.shape[0]) // 3
        return bool(xp.max(xp.abs(b_arr[:nb_third].imag)) > 1.0e-6 * xp.max(xp.abs(b_arr.real)))

    # Decided together: an exception on one rank alone would leave the others waiting.
    if reduce(bool(any(_is_nonreal_b(b) for _, _, _, b, _ in atoms)), "or"):
        raise ValueError(
            "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
            "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
            "report the pseudopotential.")

    w_dev = jnp.asarray(weights, dtype=jnp.float64)
    shift_dev = jnp.asarray(shift, dtype=jnp.float64)
    n_r_dev = jnp.asarray(float(n_r), dtype=jnp.float64)
    unit_dev = jnp.asarray(float(unit), dtype=jnp.float64)
    k_crys_dev = jnp.asarray(k_crys_np, dtype=jnp.float64)
    k_of_dev = jnp.asarray(k_of_np, dtype=jnp.int32)
    w_basis_dev = jnp.asarray(w_basis, dtype=jnp.float64)
    orb_ids_dev = jnp.asarray(orb_ids, dtype=jnp.int32)
    local_key = jax.random.split(jax.random.key(7), 2)[0]
    real_gamma = bool(u_is_real and float(np.max(np.abs(k_crys_np))) == 0.0)

    # Prepare padded per-atom arrays once (keeping device b_arr on device when already resident).
    pads = [n_s - len(x[1]) for x in atoms]
    pos_padded_np = np.stack([np.pad(np.asarray(x[2], dtype=np.float64), ((0, p), (0, 0)))
                              for x, p in zip(atoms, pads)], axis=0)
    pos_all_dev = jnp.asarray(pos_padded_np)
    b_dev_list = []
    for (_, _, _, b_arr, _), p in zip(atoms, pads):
        if isinstance(b_arr, jax.Array):
            br = b_arr.real if jnp.iscomplexobj(b_arr) else b_arr
            b_dev_list.append(br if p == 0 else jnp.pad(br, ((0, 0), (0, p))))
        else:
            br = np.asarray(b_arr.real, dtype=np.float64)
            b_dev_list.append(jnp.asarray(br if p == 0 else np.pad(br, ((0, 0), (0, p)))))
    b_all_dev = jnp.stack(b_dev_list, axis=0)                           # (n_own, 3*n_beta, n_s)
    c_all_dev = jnp.asarray(np.stack([np.asarray(x[4]) for x in atoms], axis=0))
    n_b_tot = int(b_all_dev.shape[1])
    live_own = np.array([atom[0] is not None for atom in atoms], dtype=bool)
    single_chunk = (block >= n_i)
    n_s_in = int(u0.shape[3])

    def _run_tier(sizes):
        n_local, n_probe, rank = sizes
        kernel_fn = _atom_kernel_program(n_local, n_probe, rank)
        if single_chunk:
            # Fused single-chunk batched path across a_batch own atoms (zero host bounce!).
            u_atom_bytes = elem_bytes * 2 * n_i * ns * n_s
            work_per_atom = max(
                16.0 * 6 * n_i * ns * n_s,
                8.0 * (n_local * n_b_tot * n_s * 3 + (n_local * n_b_tot) ** 2 * 4),
            )
            a_batch = min(n_own, 8, tile_units(work_per_atom, n_own, cap_bytes=TILE_BYTES, balanced=True))
            if not u_is_dev:
                a_batch = min(a_batch, tile_units(
                    u_atom_bytes, n_own, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
            a_batch = max(1, a_batch)
            local_fn = _local_functions_batched_program(n_local, real_gamma=real_gamma)

            basis_parts: list[jax.Array] = [None] * n_own               # type: ignore[list-item]
            kernel_parts: list[jax.Array] = [None] * n_own              # type: ignore[list-item]
            weight_parts: list[jax.Array] = [None] * n_own              # type: ignore[list-item]
            fold_parts: list[jax.Array] = [None] * n_own                # type: ignore[list-item]
            g_parts: list[jax.Array] = [None] * n_own                   # type: ignore[list-item]
            kerr_parts: list[jax.Array] = [None] * n_own                # type: ignore[list-item]
            lo_parts: list[jax.Array] = [None] * n_own                  # type: ignore[list-item]

            pad_s = n_s - n_s_in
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
                phi_b, g_b, lo_b = local_fn(
                    u_batch, pos_all_dev[lo:hi], k_crys_dev, k_of_dev,
                    w_basis_dev, orb_ids_dev, b_all_dev[lo:hi], unit_dev, local_key,
                )
                if not u_is_dev and isinstance(u_batch, jax.Array) and not u_batch.is_deleted():
                    u_batch.delete()
                out_b = kernel_fn(
                    phi_b, g_b, w_dev, shift_dev, b_all_dev[lo:hi], c_all_dev[lo:hi], n_r_dev)
                for j in range(hi - lo):
                    idx_a = lo + j
                    if basis_parts[idx_a] is None:
                        basis_parts[idx_a] = out_b["basis"][j]
                        kernel_parts[idx_a] = out_b["kernel"][j]
                        weight_parts[idx_a] = out_b["weight"][j]
                        fold_parts[idx_a] = out_b["fold"][j]
                        g_parts[idx_a] = g_b[j]
                        kerr_parts[idx_a] = out_b["kernel_err"][j]
                        lo_parts[idx_a] = lo_b[j]
            return (
                jnp.stack(basis_parts, axis=0),
                jnp.stack(kernel_parts, axis=0),
                jnp.stack(weight_parts, axis=0),
                jnp.stack(fold_parts, axis=0),
                jnp.stack(g_parts, axis=0),
                jnp.stack(kerr_parts, axis=0),
                jnp.stack(lo_parts, axis=0),
            )

        # Multi-chunk bounded host-streaming fallback when u[a] exceeds device tile cap.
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
        return (
            jnp.stack(basis_list, axis=0),
            jnp.stack(kernel_list, axis=0),
            jnp.stack(weight_list, axis=0),
            jnp.stack(fold_list, axis=0),
            jnp.stack(g_list, axis=0),
            jnp.stack(kerr_list, axis=0),
            jnp.stack(lo_list, axis=0),
        )

    converged, need, left_out, k_err = False, 1, 0.0, 0.0
    basis_dev = kernel_dev = weight_dev = fold_dev = g_all_dev = None
    live_mask_dev = jnp.asarray(live_own)
    tol_dev = jnp.asarray(float(tol), dtype=jnp.float64)
    metrics_fn = _sphere_tier_metrics_program()
    for sizes in _SIZES:
        basis_dev, kernel_dev, weight_dev, fold_dev, g_all_dev, kerr_dev, lo_dev = _run_tier(sizes)
        # Single fused JIT + scalar sync per tier, identical across all ranks (even when live_own is all False).
        metrics_np = np.asarray(metrics_fn(
            live_mask_dev, weight_dev, basis_dev, kernel_dev, lo_dev, kerr_dev, tol_dev))
        finite_local = bool(metrics_np[0] > 0.5)
        if reduce(not finite_local, "or"):
            raise ValueError(
                "GATE w_band_tail_orbitals: got: non-finite eigenvalue, basis, or kernel in "
                "sphere_kernels; want: finite per-atom nonlocal kernels; why: a local eigh "
                "or range-finder step failed numerically; fix: check pseudopotentials and "
                "WFN occupations, or set w_band_tail = false.")
        need = int(reduce(int(metrics_np[1]), "max"))
        left_out = float(reduce(float(metrics_np[2]), "max"))
        k_err = float(reduce(float(metrics_np[3]), "max"))
        if left_out <= tol and need < sizes[2] and k_err <= 10.0 * tol:
            converged = True
            break
    if not converged and (need >= sizes[2] or k_err > 10.0 * tol):
        raise ValueError(
            f"GATE w_band_tail_orbitals: got: nonlocal sphere kernel rank saturated at "
            f"need={need}/{sizes[2]} (probe residual {k_err:.2e}, orbital weight left out "
            f"{left_out:.2e}); want: rank strictly below {sizes[2]} and probe residual <= "
            f"{10.0 * tol:g}; why: the fixed per-atom basis cap is too small to represent "
            "the nonlocal kernels accurately; fix: add a larger tier to "
            "band_tail_moments._SIZES or set w_band_tail = false.")
    r = min(-(-max(need, 1) // 8) * 8, sizes[2])
    numbers = [x[0] for x in atoms]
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
    basis = SphereBasis(idx_gathered, pos_gathered, basis_gathered)
    g_np = np.asarray(g_all_dev)
    fold_np = np.asarray(fold_dev[:, :, :, :r])
    states = AtomStates(
        tuple(numbers),
        [g_np[i] for i in range(n_own)],
        [fold_np[i] for i in range(n_own)],
        [np.asarray(x[4]) for x in atoms],
        shift,
        n_r,
    )
    return basis, kernels, states, left_out


@lru_cache(maxsize=4)
def _atom_values_batched_program():
    """Batched single-state nonlocal values across own atoms on GPU (1 sync total)."""
    def _one(pull, fold, c, g, shift):
        pull = 0.5 * (pull + jnp.swapaxes(pull, -1, -2))
        half = jnp.einsum("axr,ekrq->ekaxq", fold, pull)
        cf = jnp.einsum("mstxy,byq->mstbxq", c, fold)
        d = _pair_coefficients(shift)
        out = 0.0
        for n, (kappa, m) in enumerate(_POWERS):
            core = jnp.einsum("eaxq,stbxq->estab", half[:, kappa - 1], cf[m - 1])
            k_g = jnp.einsum("estab,zitb->ezisa", core, g)
            pp, pr, rr = (jnp.einsum("isa,eisa->ei", jnp.conj(g[u]), k_g[:, v]).real
                          for u, v in ((0, 0), (0, 1), (1, 1)))
            out = out + d[n, 0] * pp + 2.0 * d[n, 1] * pr + d[n, 2] * rr
        return out

    def _run_batch(pull_own, fold_own, c_own, g_own, shift, live_mask):
        parts = jax.vmap(_one, in_axes=(0, 0, 0, 0, None))(
            pull_own, fold_own, c_own, g_own, shift)
        return jnp.sum(parts * live_mask[:, None, None], axis=0)

    return jax.jit(_run_batch)


def atom_state_values(pull, states: AtomStates):
    """Nonlocal part of :func:`state_values` from this rank's atoms: ``(e, i)``.

    ``pull`` ``(e, 3, n_at, r, r)`` is the kernel part of :func:`closure_pull`.
    """
    n_own = len(states.own)
    if n_own == 0:
        return np.zeros((int(pull.shape[0]), len(states.shift)), dtype=np.float64)
    pull_dev = jnp.asarray(pull)
    shift_dev = jnp.asarray(states.shift, dtype=jnp.float64)
    idx_own = np.array([a or 0 for a in states.own], dtype=np.int32)
    live_own = np.array([1.0 if a is not None else 0.0 for a in states.own], dtype=np.float64)
    batched_fn = _atom_values_batched_program()
    total_dev = jnp.zeros((int(pull_dev.shape[0]), len(states.shift)), dtype=jnp.float64)
    chunk = 32
    for lo in range(0, n_own, chunk):
        hi = min(lo + chunk, n_own)
        pull_ch = jnp.moveaxis(pull_dev[:, :, jnp.asarray(idx_own[lo:hi])], 2, 0)
        fold_ch = jnp.asarray(np.stack(states.fold[lo:hi], axis=0))
        c_ch = jnp.asarray(np.stack(states.c[lo:hi], axis=0))
        g_ch = jnp.asarray(np.stack(states.g[lo:hi], axis=0))
        mask_ch = jnp.asarray(live_own[lo:hi])
        total_dev = total_dev + batched_fn(pull_ch, fold_ch, c_ch, g_ch, shift_dev, mask_ch)
    return np.asarray(total_dev) / states.n_r**2
