"""Native JAX Barnett Exponential-of-Semicircle (ES) Type-2 3D NUFFT.

Evaluates batches of 3D trigonometric polynomials at arbitrary fractional coordinates u_mu in R^3:

    f_c(u_mu) = sum_{j=0}^{n_G-1} F[c, j] exp(2 pi i g_j . u_mu),     g_j in Z^3,

with exact analytic spatial gradients df_c / du_mu and a hand-written custom_vjp pullback,
using zero external NUFFT dependencies (100% CUDA / ROCm / CPU portable).

Design (two halves):
  Half A (one-time setup, NEVER called inside L-BFGS):
    - 20-point 1D Gauss-Legendre quadrature on [0, 1] computes the exact 1D Fourier transform
      hat_phi_ES(g) of Barnett's ES kernel phi_ES(z) = exp(beta * (sqrt(1 - z^2) - 1)), |z| <= 1,
      where the 1D stencil spans 2*w oversampled grid cells (half-width w: w=6 -> 12 pts, ~1e-11;
      w=8 -> 16 pts, ~3e-14 at sigma=2.0 with Barnett's optimal beta = 2.30 * (2*w)).
    - Deconvolve Fourier modes by 1 / (hat_phi_x(g_x) hat_phi_y(g_y) hat_phi_z(g_z)).
    - Run ONE 3D IFFT onto a smooth oversampled grid (N1, N2, N3), storing U with channels-last
      layout (N1, N2, N3, C) for 100% coalesced GPU stencil gathers.

  Half B (inside L-BFGS, pure JAX, ZERO 3D FFTs):
    - Separable 3D gather-contract along z, y, x scanning over the outer x-stencil index and
      byte-bounded point chunks (fits GPU L2 cache; generalizes cleanly to CUDA, ROCm, and CPU).
    - Exact analytic derivative phi'_ES(z) = -(beta * z / sqrt(1 - z^2)) * phi_ES(z) with safe
      endpoint guard at |z| >= 1 - eps (exact integer grid coordinates).
    - Provides:
        * eval_nufft(U, pts, ...)           -> (C, M) with custom_vjp
        * eval_and_grad_nufft(U, pts, ...)  -> (val (C, M), dval (3, C, M)) in ONE fused gather pass
        * pull_nufft(U, pts, bar, ...)      -> grad_pts (M, 3): Re sum_c conj(bar[c, mu]) d_d f_c(u_mu)
"""
from __future__ import annotations

from functools import partial
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common.fft_helpers import local_ifftn3

_DEFAULT_CHUNK_BYTES = 24 << 20   # 24 MiB L2-resident gather buffer target (byte-driven, never hardcoded tiles)


def _smooth_even(n: int) -> int:
    """Smallest even integer >= n with prime factors in {2, 3, 5, 7}."""
    n = max(2, int(n))
    if n % 2 == 1:
        n += 1
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def default_beta(w: int = 8, sigma: float = 2.0) -> float:
    """Optimal ES shape parameter beta = pi * (2*w) * (1 - 1/(2*sigma)) (2.356 * 2*w at sigma=2.0).

    Follows Barnett, Magland, af Klinteberg (SISC 2019) optimal Kaiser-Bessel/ES scaling for half-width w
    (stencil length 2*w) and oversampling sigma > 1.0: gives <= 1e-10 (value & grad) at w=6 and <= 1e-13 at w=8.
    """
    k_len = 2 * int(w)
    sig = float(sigma)
    if sig <= 1.0:
        raise ValueError(f"oversampling sigma must be > 1.0, got {sigma}")
    return float(math.pi * k_len * (1.0 - 0.5 / sig))


def oversampled_grid(bounds, w: int = 8, sigma: float = 2.0) -> tuple[int, int, int]:
    """Smooth oversampled 3D grid (N1, N2, N3) for integer mode bounds |g_d| <= bounds[d].

    Guarantees N_d >= ceil(sigma * (2 * h_d + 1)) and N_d >= 4 * w + 2 so the 2*w stencil
    never wraps onto itself even on minimal grids.
    """
    w_i = int(w)
    min_len = 4 * w_i + 2
    dims = []
    for h in bounds:
        n_raw = max(int(math.ceil(float(sigma) * (2 * int(h) + 1))), min_len)
        dims.append(_smooth_even(n_raw))
    return (dims[0], dims[1], dims[2])


def nufft_grid_bytes(n_channels: int, bounds, w: int = 8, sigma: float = 2.0, itemsize: int = 16) -> int:
    """Total bytes of the oversampled 3D NUFFT grid U (N1, N2, N3, C)."""
    n1, n2, n3 = oversampled_grid(bounds, w=w, sigma=sigma)
    return int(n_channels) * int(n1) * int(n2) * int(n3) * int(itemsize)


def es_hat_1d(g_1d, n_grid: int, w: int = 8, beta: float | None = None, sigma: float = 2.0, n_gl: int = 20):
    """Exact 1D Fourier transform hat_phi_ES(g) via n_gl-point Gauss-Legendre quadrature on [0, 1].

    For psi(delta) = phi_ES(delta / w) on [-w, w],
      hat_phi_ES(g) = int_{-w}^{w} phi_ES(delta / w) exp(-2 pi i g delta / N) d(delta)
                    = 2 w int_0^1 exp(beta * (sqrt(1 - z^2) - 1)) cos(2 pi w g z / N) dz.
    Returns float64 array of same shape as g_1d.
    """
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    g_arr = np.asarray(g_1d, dtype=np.float64)
    t_gl, w_gl = np.polynomial.legendre.leggauss(int(n_gl))
    z = 0.5 * (t_gl + 1.0)
    wz = 0.5 * w_gl
    phi_w = (2.0 * w_i) * wz * np.exp(b * (np.sqrt(1.0 - z * z) - 1.0))
    ang = (2.0 * np.pi * w_i / float(n_grid)) * g_arr[..., None] * z
    return np.cos(ang) @ phi_w


def _ifftn3(arr, use_local_fft: bool):
    if use_local_fft:
        return local_ifftn3(arr)
    return jnp.fft.ifftn(arr, axes=(-3, -2, -1))


def prepare_sparse(coeffs, g_int, bounds, w: int = 8, sigma: float = 2.0, beta: float | None = None,
                   n_gl: int = 20, use_local_fft: bool = False):
    """Half A (sparse modes): deconvolve and IFFT (..., C, n_G) -> (..., N1, N2, N3, C) oversampled smooth grid.

    Parameters
    ----------
    coeffs : (..., C, n_G) complex array of Fourier coefficients (padding slots must be zero).
    g_int  : (n_G, 3) integer array of reciprocal lattice vectors with |g_int[:, d]| <= bounds[d].
    bounds : 3-tuple of ints (h0, h1, h2) giving max |g_d|.
    """
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3 = oversampled_grid(bounds, w=w_i, sigma=sigma)
    n_tot = n1 * n2 * n3
    h0, h1, h2 = (int(x) for x in bounds)

    # 1D inverse deconvolution lookup tables on [-h_d, h_d]
    inv0 = jnp.asarray(1.0 / es_hat_1d(np.arange(-h0, h0 + 1), n1, w=w_i, beta=b, n_gl=n_gl))
    inv1 = jnp.asarray(1.0 / es_hat_1d(np.arange(-h1, h1 + 1), n2, w=w_i, beta=b, n_gl=n_gl))
    inv2 = jnp.asarray(1.0 / es_hat_1d(np.arange(-h2, h2 + 1), n3, w=w_i, beta=b, n_gl=n_gl))

    g_arr = jnp.asarray(g_int, jnp.int32)
    deconv = inv0[g_arr[:, 0] + h0] * inv1[g_arr[:, 1] + h1] * inv2[g_arr[:, 2] + h2]
    c_arr = jnp.asarray(coeffs)
    c_dec = c_arr * deconv

    flat_idx = ((g_arr[:, 0] % n1) * n2 + (g_arr[:, 1] % n2)) * n3 + (g_arr[:, 2] % n3)
    lead = c_arr.shape[:-2]
    nc = c_arr.shape[-2]
    box = jnp.zeros(lead + (nc, n_tot), c_arr.dtype).at[..., flat_idx].add(c_dec)
    grid = _ifftn3(box.reshape(lead + (nc, n1, n2, n3)), use_local_fft) * float(n_tot)
    # Transpose channels last: (..., C, N1, N2, N3) -> (..., N1, N2, N3, C)
    n_lead = len(lead)
    perm = tuple(range(n_lead)) + (n_lead + 1, n_lead + 2, n_lead + 3, n_lead)
    return jnp.transpose(grid, perm)


def prepare_box(f_box, box, w: int = 8, sigma: float = 2.0, beta: float | None = None,
                n_gl: int = 20, mode_bounds=None, use_local_fft: bool = False):
    """Half A (dense FFT box): deconvolve, zero-pad, and IFFT (..., C, B1, B2, B3) -> (..., N1, N2, N3, C).

    Runs 100% on-device with zero host round-trip. Expects ``f_box`` in standard FFT frequency order
    (``np.fft.fftfreq`` layout) with bandlimit ``|g_d| <= (B_d - 1) // 2`` (guaranteed for ``series_box``).
    """
    b1, b2, b3 = (int(x) for x in box)
    if mode_bounds is None:
        h0, h1, h2 = (b1 - 1) // 2, (b2 - 1) // 2, (b3 - 1) // 2
    else:
        h0, h1, h2 = (int(x) for x in mode_bounds)
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3 = oversampled_grid((h0, h1, h2), w=w_i, sigma=sigma)

    def _pad_deconv_1d(arr, axis, b_len, n_len, h_max):
        # Active frequencies: [0 .. h_max] at front, [-h_max .. -1] at back
        pos_g = np.arange(0, h_max + 1, dtype=np.float64)
        neg_g = np.arange(-h_max, 0, dtype=np.float64)
        inv_pos = jnp.asarray(1.0 / es_hat_1d(pos_g, n_len, w=w_i, beta=b, n_gl=n_gl))
        inv_neg = jnp.asarray(1.0 / es_hat_1d(neg_g, n_len, w=w_i, beta=b, n_gl=n_gl))
        ndim = arr.ndim
        ax = axis % ndim
        bshape_pos = [1] * ndim
        bshape_pos[ax] = h_max + 1
        bshape_neg = [1] * ndim
        bshape_neg[ax] = h_max

        sl_pos = [slice(None)] * ndim
        sl_pos[ax] = slice(0, h_max + 1)
        sl_neg = [slice(None)] * ndim
        sl_neg[ax] = slice(b_len - h_max, b_len)

        hi_part = arr[tuple(sl_pos)] * inv_pos.reshape(bshape_pos)
        lo_part = arr[tuple(sl_neg)] * inv_neg.reshape(bshape_neg)
        pad_len = n_len - (2 * h_max + 1)
        if pad_len > 0:
            z_shape = list(arr.shape)
            z_shape[ax] = pad_len
            mid = jnp.zeros(z_shape, arr.dtype)
            return jnp.concatenate([hi_part, mid, lo_part], axis=ax)
        return jnp.concatenate([hi_part, lo_part], axis=ax)

    x = jnp.asarray(f_box)
    x = _pad_deconv_1d(x, -3, b1, n1, h0)
    x = _pad_deconv_1d(x, -2, b2, n2, h1)
    x = _pad_deconv_1d(x, -1, b3, n3, h2)
    grid = _ifftn3(x, use_local_fft) * float(n1 * n2 * n3)
    n_lead = x.ndim - 4
    perm = tuple(range(n_lead)) + (n_lead + 1, n_lead + 2, n_lead + 3, n_lead)
    return jnp.transpose(grid, perm)


def _es_weights_1d(u_1d, n_grid: int, w: int, beta: float, need_grad: bool):
    """1D periodic stencil indices (M, 2w), ES kernel weights phi_ES (M, 2w), and optional d(phi_ES)/du (M, 2w)."""
    k_len = 2 * w
    # Map u into [0, 1) cleanly for all real coordinates
    u_mod = u_1d - jnp.floor(u_1d)
    x = u_mod * float(n_grid)
    m0 = jnp.floor(x).astype(jnp.int32) - (w - 1)
    off = jnp.arange(k_len, dtype=jnp.int32)
    idx = (m0[:, None] + off[None, :]) % int(n_grid)
    delta = x[:, None] - (m0[:, None] + off[None, :]).astype(u_1d.dtype)
    z = delta / float(w)

    # Exact Barnett ES kernel phi_ES(z) = exp(beta * (sqrt(1 - z^2) - 1)), |z| < 1.
    # At exact grid nodes, the boundary stencil entry hits z = -1.0 where phi = exp(-beta) and 1/sqrt(1-z^2) diverges;
    # guarding |z| < 1 - 1e-13 eliminates 0/0 / NaN cleanly while preserving full accuracy.
    inside = jnp.abs(z) < (1.0 - 1e-13)
    z_safe = jnp.where(inside, z, 0.0)
    sq = jnp.sqrt(1.0 - z_safe * z_safe)
    ker = jnp.where(inside, jnp.exp(beta * (sq - 1.0)), 0.0)
    if not need_grad:
        return idx, ker, None
    scale = float(n_grid) / float(w)
    dker = jnp.where(inside, (-beta * z_safe / sq) * ker * scale, 0.0)
    return idx, ker, dker


def _point_chunk_size(m: int, k_len: int, nc: int, itemsize: int, chunk_bytes: int) -> int:
    """Byte-driven point chunk size m_blk so each x-slice gather (m_blk, K, K, C) stays within chunk_bytes."""
    bytes_per_pt = max(1, int(k_len) * int(k_len) * int(nc) * int(itemsize))
    m_blk = max(1, min(int(m), int(chunk_bytes) // bytes_per_pt))
    return m_blk


def _contract_block_val(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz):
    """Separable 3D gather-contract for one chunk of points -> (m_blk, C), scanning over x-stencil."""
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]   # (m_blk, K, K)

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len, k_len, nc)
        # Contract z then y
        tmp_y = jnp.einsum("mjkc,mk->mjc", g_a, wz)
        tmp_x = jnp.einsum("mjc,mj->mc", tmp_y, wy)
        return acc + tmp_x * wx[:, a][:, None], None

    val, _ = lax.scan(step_x, jnp.zeros((m_blk, nc), u_flat.dtype), jnp.arange(k_len, dtype=jnp.int32))
    return val


def _contract_block_val_grad(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz):
    """Fused separable 3D gather-contract -> (val (m_blk, C), dx (m_blk, C), dy (m_blk, C), dz (m_blk, C)).

    Stacks ``[wz, dwz]`` and ``[wy, dwy]`` so ``g_a`` and ``az`` are each read ONCE per x-slice.
    """
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]
    wz2 = jnp.stack([wz, dwz], axis=-1)             # (m_blk, K, 2)
    wy2 = jnp.stack([wy, dwy], axis=-1)             # (m_blk, K, 2)

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len, k_len, nc)
        # Single z-contraction reads g_a ONCE for both wz and dwz -> (m_blk, K, C, 2)
        az2 = jnp.einsum("mjkc,mkd->mjcd", g_a, wz2)
        # Single y-contraction reads az ONCE for both wy and dwy -> (m_blk, C, 2)
        b0y = jnp.einsum("mjc,mjd->mcd", az2[..., 0], wy2)
        b0, by = b0y[..., 0], b0y[..., 1]
        bz = jnp.einsum("mjc,mj->mc", az2[..., 1], wy)
        wxa = wx[:, a][:, None]
        dwxa = dwx[:, a][:, None]
        v0, vx, vy, vz = acc
        return (v0 + b0 * wxa, vx + b0 * dwxa, vy + by * wxa, vz + bz * wxa), None

    z0 = jnp.zeros((m_blk, nc), u_flat.dtype)
    return lax.scan(step_x, (z0, z0, z0, z0), jnp.arange(k_len, dtype=jnp.int32))[0]


def _contract_block_grad_only(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz):
    """Separable 3D gather-contract returning only spatial derivatives (dx, dy, dz), each (m_blk, C).

    Stacks ``[wz, dwz]`` and ``[wy, dwy]`` so ``g_a`` and ``az`` are each read ONCE per x-slice.
    """
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]
    wz2 = jnp.stack([wz, dwz], axis=-1)             # (m_blk, K, 2)
    wy2 = jnp.stack([wy, dwy], axis=-1)             # (m_blk, K, 2)

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len, k_len, nc)
        az2 = jnp.einsum("mjkc,mkd->mjcd", g_a, wz2)
        b0y = jnp.einsum("mjc,mjd->mcd", az2[..., 0], wy2)
        b0, by = b0y[..., 0], b0y[..., 1]
        bz = jnp.einsum("mjc,mj->mc", az2[..., 1], wy)
        wxa = wx[:, a][:, None]
        dwxa = dwx[:, a][:, None]
        vx, vy, vz = acc
        return (vx + b0 * dwxa, vy + by * wxa, vz + bz * wxa), None

    z0 = jnp.zeros((m_blk, nc), u_flat.dtype)
    return lax.scan(step_x, (z0, z0, z0), jnp.arange(k_len, dtype=jnp.int32))[0]


def _eval_nufft_raw(u_grid, pts, w: int, beta: float, chunk_bytes: int):
    """Forward evaluation without custom_vjp wrapper -> (C, M)."""
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    ix, wx, _ = _es_weights_1d(pts[:, 0], n1, w, beta, need_grad=False)
    iy, wy, _ = _es_weights_1d(pts[:, 1], n2, w, beta, need_grad=False)
    iz, wz, _ = _es_weights_1d(pts[:, 2], n3, w, beta, need_grad=False)

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk
    parts = []
    if n_full > 0:
        n_m = n_full * m_blk
        b_ix = ix[:n_m].reshape(n_full, m_blk, k_len)
        b_iy = iy[:n_m].reshape(n_full, m_blk, k_len)
        b_iz = iz[:n_m].reshape(n_full, m_blk, k_len)
        b_wx = wx[:n_m].reshape(n_full, m_blk, k_len)
        b_wy = wy[:n_m].reshape(n_full, m_blk, k_len)
        b_wz = wz[:n_m].reshape(n_full, m_blk, k_len)
        if n_full == 1:
            parts.append(_contract_block_val(u_flat, n2, n3, b_ix[0], b_iy[0], b_iz[0], b_wx[0], b_wy[0], b_wz[0]))
        else:
            def scan_blk(_, a):
                return None, _contract_block_val(u_flat, n2, n3, a[0], a[1], a[2], a[3], a[4], a[5])
            _, out_b = lax.scan(scan_blk, None, (b_ix, b_iy, b_iz, b_wx, b_wy, b_wz))
            parts.append(out_b.reshape(n_m, nc))
    if rem > 0:
        parts.append(_contract_block_val(
            u_flat, n2, n3, ix[n_full * m_blk:], iy[n_full * m_blk:], iz[n_full * m_blk:],
            wx[n_full * m_blk:], wy[n_full * m_blk:], wz[n_full * m_blk:]))
    out = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
    return out.T


def pull_nufft(u_grid, pts, bar, w: int = 8, beta: float | None = None, sigma: float = 2.0,
               chunk_bytes: int = _DEFAULT_CHUNK_BYTES):
    """Exact adjoint pullback: grad[mu, d] = Re sum_c conj(bar[c, mu]) * d/du_d f_c(u_mu) -> (M, 3).

    Follows the convention of ``place_fast._pull_psi_one`` (dS = Re sum conj(bar) df).
    """
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w_i
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    ix, wx, dwx = _es_weights_1d(pts[:, 0], n1, w_i, b, need_grad=True)
    iy, wy, dwy = _es_weights_1d(pts[:, 1], n2, w_i, b, need_grad=True)
    iz, wz, dwz = _es_weights_1d(pts[:, 2], n3, w_i, b, need_grad=True)
    cbar = jnp.conj(bar.T)   # (M, C)

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk

    def one_blk(ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b, cb_b):
        vx, vy, vz = _contract_block_grad_only(
            u_flat, n2, n3, ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b)
        gx = jnp.real(jnp.sum(cb_b * vx, axis=1))
        gy = jnp.real(jnp.sum(cb_b * vy, axis=1))
        gz = jnp.real(jnp.sum(cb_b * vz, axis=1))
        return jnp.stack([gx, gy, gz], axis=1)

    parts = []
    if n_full > 0:
        n_m = n_full * m_blk
        args = (
            ix[:n_m].reshape(n_full, m_blk, k_len),
            iy[:n_m].reshape(n_full, m_blk, k_len),
            iz[:n_m].reshape(n_full, m_blk, k_len),
            wx[:n_m].reshape(n_full, m_blk, k_len),
            wy[:n_m].reshape(n_full, m_blk, k_len),
            wz[:n_m].reshape(n_full, m_blk, k_len),
            dwx[:n_m].reshape(n_full, m_blk, k_len),
            dwy[:n_m].reshape(n_full, m_blk, k_len),
            dwz[:n_m].reshape(n_full, m_blk, k_len),
            cbar[:n_m].reshape(n_full, m_blk, nc),
        )
        if n_full == 1:
            parts.append(one_blk(*(a[0] for a in args)))
        else:
            _, out_b = lax.scan(lambda _, a: (None, one_blk(*a)), None, args)
            parts.append(out_b.reshape(n_m, 3))
    if rem > 0:
        s = n_full * m_blk
        parts.append(one_blk(
            ix[s:], iy[s:], iz[s:], wx[s:], wy[s:], wz[s:], dwx[s:], dwy[s:], dwz[s:], cbar[s:]))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)


def eval_and_grad_nufft(u_grid, pts, w: int = 8, beta: float | None = None, sigma: float = 2.0,
                        chunk_bytes: int = _DEFAULT_CHUNK_BYTES):
    """Fused single-pass evaluation of ``val (C, M)`` and exact analytic spatial gradient ``dval (3, C, M)``.

    Reads ``u_grid`` once (half the HBM traffic of separate forward + pullback); ideal when C is small
    (e.g. SeriesObjective probe series where C = 2*P ~ 32).
    """
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w_i
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    ix, wx, dwx = _es_weights_1d(pts[:, 0], n1, w_i, b, need_grad=True)
    iy, wy, dwy = _es_weights_1d(pts[:, 1], n2, w_i, b, need_grad=True)
    iz, wz, dwz = _es_weights_1d(pts[:, 2], n3, w_i, b, need_grad=True)

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk

    def one_blk(ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b):
        v0, vx, vy, vz = _contract_block_val_grad(
            u_flat, n2, n3, ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b)
        return jnp.stack([v0, vx, vy, vz], axis=0)   # (4, m_blk, C)

    parts = []
    if n_full > 0:
        n_m = n_full * m_blk
        args = (
            ix[:n_m].reshape(n_full, m_blk, k_len),
            iy[:n_m].reshape(n_full, m_blk, k_len),
            iz[:n_m].reshape(n_full, m_blk, k_len),
            wx[:n_m].reshape(n_full, m_blk, k_len),
            wy[:n_m].reshape(n_full, m_blk, k_len),
            wz[:n_m].reshape(n_full, m_blk, k_len),
            dwx[:n_m].reshape(n_full, m_blk, k_len),
            dwy[:n_m].reshape(n_full, m_blk, k_len),
            dwz[:n_m].reshape(n_full, m_blk, k_len),
        )
        if n_full == 1:
            parts.append(one_blk(*(a[0] for a in args)))
        else:
            _, out_b = lax.scan(lambda _, a: (None, one_blk(*a)), None, args)
            # out_b: (n_full, 4, m_blk, C) -> (4, n_m, C)
            parts.append(jnp.transpose(out_b, (1, 0, 2, 3)).reshape(4, n_m, nc))
    if rem > 0:
        s = n_full * m_blk
        parts.append(one_blk(ix[s:], iy[s:], iz[s:], wx[s:], wy[s:], wz[s:], dwx[s:], dwy[s:], dwz[s:]))
    stacked = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)   # (4, M, C)
    stacked = jnp.transpose(stacked, (0, 2, 1))                                 # (4, C, M)
    return stacked[0], stacked[1:]


def _make_custom_vjp_eval(w: int, beta: float, chunk_bytes: int):
    @jax.custom_vjp
    def _eval(u_grid, pts):
        return _eval_nufft_raw(u_grid, pts, w, beta, chunk_bytes)

    def _fwd(u_grid, pts):
        val = _eval_nufft_raw(u_grid, pts, w, beta, chunk_bytes)
        return val, (u_grid, pts)

    def _bwd(res, ct):
        # JAX complex VJP convention: dL = Re sum ct * df, so bar = conj(ct) in place_fast convention.
        u_grid, pts = res
        grad_pts = pull_nufft(u_grid, pts, jnp.conj(ct), w=w, beta=beta, chunk_bytes=chunk_bytes)
        # Note: u_grid is constant (Half A), return zero cotangent for u_grid
        return (jnp.zeros_like(u_grid), grad_pts)

    _eval.defvjp(_fwd, _bwd)
    return _eval


_EVAL_VJP_CACHE: dict[tuple[int, float, int], object] = {}


def eval_nufft(u_grid, pts, w: int = 8, beta: float | None = None, sigma: float = 2.0,
               chunk_bytes: int = _DEFAULT_CHUNK_BYTES):
    """Evaluate 3D ES Type-2 NUFFT at fractional points ``pts (M, 3)`` -> ``(C, M)``, with exact custom_vjp."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    key = (w_i, b, int(chunk_bytes))
    fn = _EVAL_VJP_CACHE.get(key)
    if fn is None:
        fn = _make_custom_vjp_eval(w_i, b, int(chunk_bytes))
        _EVAL_VJP_CACHE[key] = fn
    return fn(u_grid, pts)


def eval_bloch_nufft(u_grid, kvec, pts, scale: float = 1.0, w: int = 8, beta: float | None = None,
                     sigma: float = 2.0, chunk_bytes: int = _DEFAULT_CHUNK_BYTES):
    """Evaluate ``scale * exp(2 pi i kvec . u_mu) * sum_G F[c, G] exp(2 pi i G . u_mu)`` -> ``(C, M)``."""
    ek = jnp.exp((2j * jnp.pi) * (pts @ kvec)) * scale
    return eval_nufft(u_grid, pts, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes) * ek[None, :]


def pull_bloch_nufft(u_grid, kvec, pts, bar, x_val=None, scale: float = 1.0, w: int = 8,
                     beta: float | None = None, sigma: float = 2.0, chunk_bytes: int = _DEFAULT_CHUNK_BYTES):
    """Exact pullback of ``f_c(u) = scale * exp(2 pi i k.u) * g_c(u)``: ``grad[mu, :] = Re sum_c conj(bar) d f_c / d u``.

    If ``x_val`` (= ``f_c(u)``, shape ``(C, M)``) is supplied, the Bloch phase derivative term
    ``-2 pi Im(sum_c conj(bar[c, mu]) x_val[c, mu]) * kvec`` reuses ``x_val`` at zero extra cost.
    """
    ek = jnp.exp((2j * jnp.pi) * (pts @ kvec)) * scale
    # d f = ek * d g + (2 pi i k) * f  =>  Re(conj(bar) * df) = Re(conj(bar * conj(ek)) * dg) - 2 pi Im(conj(bar) * f) k
    bar_g = bar * jnp.conj(ek)[None, :]
    grad_g = pull_nufft(u_grid, pts, bar_g, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes)
    if x_val is None:
        x_val = eval_nufft(u_grid, pts, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes) * ek[None, :]
    grad_k = (-2.0 * jnp.pi) * jnp.imag(jnp.sum(jnp.conj(bar) * x_val, axis=0))[:, None] * kvec[None, :]
    return grad_g + grad_k
