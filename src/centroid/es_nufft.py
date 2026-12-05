"""Native JAX Barnett Exponential-of-Semicircle (ES) Type-2 3D NUFFT.

Evaluates batches of 3D trigonometric polynomials at arbitrary fractional coordinates ``u_mu in R^3``:

    f_c(u_mu) = sum_{j=0}^{n_G-1} F[c, j] exp(2 pi i g_j . u_mu),     g_j in Z^3,

with exact analytic spatial gradients ``df_c / du_mu`` and a hand-written ``custom_vjp`` pullback,
using zero external NUFFT dependencies (100% CUDA / ROCm / CPU portable).

Design (two halves):
  Half A (one-time setup, NEVER called inside L-BFGS):
    - 20-point 1D Gauss-Legendre quadrature on ``[0, 1]`` computes the exact 1D Fourier transform
      ``hat_phi_ES(g)`` of Barnett's ES kernel ``phi_ES(z) = exp(beta * (sqrt(1 - z^2) - 1))``, ``|z| <= 1``,
      where the 1D stencil spans ``2*w`` oversampled grid cells (half-width ``w``: ``w=6`` -> 12 pts, ``~1e-11``;
      ``w=8`` -> 16 pts, ``~3e-14`` at ``sigma=2.0`` with Barnett's optimal ``beta = pi * (2*w) * (1 - 1/(2*sigma))``).
    - Deconvolve Fourier modes by ``1 / (hat_phi_x(g_x) hat_phi_y(g_y) hat_phi_z(g_z))``.
    - Run ONE 3D IFFT via ``common.fft_helpers.local_ifftn3`` onto a smooth oversampled grid
      ``(N1, N2, N3)``, storing ``U`` channels-last ``(N1, N2, N3, C)`` for coalesced GPU stencil gathers.

  Half B (inside L-BFGS, pure JAX, ZERO 3D FFTs):
    - Separable 3D gather-contract along z, y, x scanning over the outer x-stencil index and
      byte-bounded point chunks (fits GPU L2 cache; generalizes across CUDA, ROCm, and CPU).
    - Exact analytic derivative ``phi'_ES(z) = -(beta * z / sqrt(1 - z^2)) * phi_ES(z)`` with safe
      endpoint guard at ``|z| >= 1 - 1e-13`` (exact integer grid coordinates).
    - Provides:
        * ``eval_nufft(U, pts, ...)``          -> ``(C, M)`` with ``custom_vjp``
        * ``eval_and_grad_nufft(U, pts, ...)`` -> ``(val (C, M), dval (3, C, M))`` in ONE fused gather pass
        * ``pull_nufft(U, pts, bar, ...)``     -> ``grad_pts (M, 3)``: ``Re sum_c conj(bar[c, mu]) d_d f_c(u_mu)``
        * ``eval_bloch_nufft`` / ``pull_bloch_nufft`` with exact Bloch phase ``exp(2 pi i k . u_mu)``.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common.fft_helpers import local_ifftn3

_DEFAULT_CHUNK_BYTES = 24 << 20   # 24 MiB L2-resident gather buffer target (byte-driven)


def _smooth_even(n: int) -> int:
    """Smallest even integer ``>= n`` with prime factors in ``{2, 3, 5, 7}``."""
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
    """Optimal ES shape parameter ``beta = pi * (2*w) * (1 - 1/(2*sigma))`` (Barnett, Magland, af Klinteberg SISC 2019)."""
    k_len = 2 * int(w)
    sig = float(sigma)
    if sig <= 1.0:
        raise ValueError(f"oversampling sigma must be > 1.0, got {sigma}")
    return float(math.pi * k_len * (1.0 - 0.5 / sig))


def oversampled_grid(bounds, w: int = 8, sigma: float = 2.0) -> tuple[int, int, int]:
    """Smooth oversampled 3D grid ``(N1, N2, N3)`` for integer mode bounds ``|g_d| <= bounds[d]``."""
    w_i = int(w)
    min_len = 4 * w_i + 2
    dims = []
    for h in bounds:
        n_raw = max(int(math.ceil(float(sigma) * (2 * int(h) + 1))), min_len)
        dims.append(_smooth_even(n_raw))
    return (dims[0], dims[1], dims[2])


def nufft_grid_bytes(n_channels: int, bounds, w: int = 8, sigma: float = 2.0, itemsize: int = 16) -> int:
    """Total bytes of the oversampled 3D NUFFT grid ``U (N1, N2, N3, C)``."""
    n1, n2, n3 = oversampled_grid(bounds, w=w, sigma=sigma)
    return int(n_channels) * int(n1) * int(n2) * int(n3) * int(itemsize)


def es_hat_1d(g_1d, n_grid: int, w: int = 8, beta: float | None = None, sigma: float = 2.0, n_gl: int = 20):
    """Exact 1D Fourier transform ``hat_phi_ES(g)`` via ``n_gl``-point Gauss-Legendre quadrature on ``[0, 1]``."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    g_arr = np.asarray(g_1d, dtype=np.float64)
    t_gl, w_gl = np.polynomial.legendre.leggauss(int(n_gl))
    z = 0.5 * (t_gl + 1.0)
    wz = 0.5 * w_gl
    phi_w = (2.0 * w_i) * wz * np.exp(b * (np.sqrt(1.0 - z * z) - 1.0))
    ang = (2.0 * np.pi * w_i / float(n_grid)) * g_arr[..., None] * z
    return np.cos(ang) @ phi_w


def prepare_sparse(coeffs, g_int, bounds, w: int = 8, sigma: float = 2.0, beta: float | None = None,
                   n_gl: int = 20):
    """Half A (sparse modes): deconvolve and 3D IFFT ``(..., C, n_G) -> (..., N1, N2, N3, C)``.

    Parameters
    ----------
    coeffs : ``(..., C, n_G)`` complex array of Fourier coefficients (padding slots must be zero).
    g_int  : ``(n_G, 3)`` integer array of reciprocal lattice vectors with ``|g_int[:, d]| <= bounds[d]``.
    bounds : 3-tuple of ints ``(h0, h1, h2)`` giving ``max |g_d|``.
    """
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3 = oversampled_grid(bounds, w=w_i, sigma=sigma)
    n_tot = n1 * n2 * n3
    h0, h1, h2 = (int(x) for x in bounds)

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
    grid = local_ifftn3(box.reshape(lead + (nc, n1, n2, n3))) * float(n_tot)
    n_lead = len(lead)
    perm = tuple(range(n_lead)) + (n_lead + 1, n_lead + 2, n_lead + 3, n_lead)
    return jnp.transpose(grid, perm)


def prepare_box(f_box, box, w: int = 8, sigma: float = 2.0, beta: float | None = None,
                n_gl: int = 20, mode_bounds=None):
    """Half A (dense FFT box): deconvolve, zero-pad, and 3D IFFT ``(..., C, B1, B2, B3) -> (..., N1, N2, N3, C)``."""
    b1, b2, b3 = (int(x) for x in box)
    if mode_bounds is None:
        h0, h1, h2 = (b1 - 1) // 2, (b2 - 1) // 2, (b3 - 1) // 2
    else:
        h0, h1, h2 = (int(x) for x in mode_bounds)
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3 = oversampled_grid((h0, h1, h2), w=w_i, sigma=sigma)

    def _pad_deconv_1d(arr, axis, b_len, n_len, h_max):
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
    grid = local_ifftn3(x) * float(n1 * n2 * n3)
    n_lead = x.ndim - 4
    perm = tuple(range(n_lead)) + (n_lead + 1, n_lead + 2, n_lead + 3, n_lead)
    return jnp.transpose(grid, perm)


def _es_weights_1d(u_1d, n_grid: int, w: int, beta: float, need_grad: bool):
    """1D periodic stencil indices ``(M, 2w)``, ES weights ``phi_ES (M, 2w)``, and optional ``d(phi_ES)/du (M, 2w)``."""
    k_len = 2 * w
    u_mod = u_1d - jnp.floor(u_1d)
    x = u_mod * float(n_grid)
    m0 = jnp.floor(x).astype(jnp.int32) - (w - 1)
    off = jnp.arange(k_len, dtype=jnp.int32)
    idx = (m0[:, None] + off[None, :]) % int(n_grid)
    delta = x[:, None] - (m0[:, None] + off[None, :]).astype(u_1d.dtype)
    z = delta / float(w)

    inside = jnp.abs(z) < (1.0 - 1e-13)
    z_safe = jnp.where(inside, z, 0.0)
    sq = jnp.sqrt(1.0 - z_safe * z_safe)
    ker = jnp.where(inside, jnp.exp(beta * (sq - 1.0)), 0.0)
    if not need_grad:
        return idx, ker, None
    scale = float(n_grid) / float(w)
    dker = jnp.where(inside, (-beta * z_safe / sq) * ker * scale, 0.0)
    return idx, ker, dker


def prepare_eval_weights(pts, grid_shape, w: int = 8, beta: float | None = None, sigma: float = 2.0,
                         need_grad: bool = True):
    """Precompute 1D periodic ES stencil indices and weights once across all k-points for a given ``pts (M, 3)``."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3 = (int(x) for x in grid_shape[:3])
    ix, wx, dwx = _es_weights_1d(pts[:, 0], n1, w_i, b, need_grad=need_grad)
    iy, wy, dwy = _es_weights_1d(pts[:, 1], n2, w_i, b, need_grad=need_grad)
    iz, wz, dwz = _es_weights_1d(pts[:, 2], n3, w_i, b, need_grad=need_grad)
    return (ix, iy, iz, wx, wy, wz, dwx, dwy, dwz)


def _point_chunk_size(m: int, k_len: int, nc: int, itemsize: int, chunk_bytes: int) -> int:
    """Byte-driven point chunk size ``m_blk`` so each x-slice gather ``(m_blk, K, K, C)`` fits ``chunk_bytes``."""
    bytes_per_pt = max(1, int(k_len) * int(k_len) * int(nc) * int(itemsize))
    return max(1, min(int(m), int(chunk_bytes) // bytes_per_pt))


def _contract_block_val(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz):
    """Zero-transpose coalesced separable 3D gather-contract -> ``(m_blk, C)``, scanning over x-stencil."""
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len, k_len, nc)
        # Coalesced along innermost C: avoids XLA's (m_blk, K, K, C) -> (m_blk, K, C, K) transpose copy!
        tmp_y = jnp.sum(g_a * wz[:, None, :, None], axis=2)
        tmp_x = jnp.sum(tmp_y * wy[:, :, None], axis=1)
        return acc + tmp_x * wx[:, a][:, None], None

    val, _ = lax.scan(step_x, jnp.zeros((m_blk, nc), u_flat.dtype), jnp.arange(k_len, dtype=jnp.int32))
    return val


def _contract_block_val_grad(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz):
    """Zero-transpose coalesced fused 3D gather-contract -> ``(val, dx, dy, dz)``, each ``(m_blk, C)``."""
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len, k_len, nc)
        az = jnp.sum(g_a * wz[:, None, :, None], axis=2)
        adz = jnp.sum(g_a * dwz[:, None, :, None], axis=2)
        b0 = jnp.sum(az * wy[:, :, None], axis=1)
        by = jnp.sum(az * dwy[:, :, None], axis=1)
        bz = jnp.sum(adz * wy[:, :, None], axis=1)
        wxa = wx[:, a][:, None]
        dwxa = dwx[:, a][:, None]
        v0, vx, vy, vz = acc
        return (v0 + b0 * wxa, vx + b0 * dwxa, vy + by * wxa, vz + bz * wxa), None

    z0 = jnp.zeros((m_blk, nc), u_flat.dtype)
    return lax.scan(step_x, (z0, z0, z0, z0), jnp.arange(k_len, dtype=jnp.int32))[0]


def _contract_block_pull(u_flat, n2: int, n3: int, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz, cb_b):
    """Contract-C-first exact pullback -> ``(m_blk, 3)`` float64 with ZERO stencil transpose or C-sized intermediates.

    Because the ES weights ``wx, wy, wz, dwx, dwy, dwz`` are purely real, taking ``Re(sum_c conj(bar[c, m]) * U[...])``
    immediately collapses the innermost contiguous ``C`` axis via a single zero-transpose batched GEMV into a tiny
    ``float64 (m_blk, K, K)`` scalar field, eliminating both the ``(m_blk, K, K, C)`` transpose-copy and all ``(3, m_blk, C)``
    accumulators while reducing real FLOPs.
    """
    m_blk, k_len = ix.shape
    nc = u_flat.shape[-1]
    yz_off = iy[:, :, None] * n3 + iz[:, None, :]

    def step_x(acc, a):
        idx_a = (ix[:, a][:, None, None] * (n2 * n3) + yz_off).reshape(-1)
        g_a = jnp.take(u_flat, idx_a, axis=0).reshape(m_blk, k_len * k_len, nc)
        r_a = jnp.real(jnp.einsum("mnc,mc->mn", g_a, cb_b)).reshape(m_blk, k_len, k_len)
        az = jnp.sum(r_a * wz[:, None, :], axis=2)
        adz = jnp.sum(r_a * dwz[:, None, :], axis=2)
        b0 = jnp.sum(az * wy, axis=1)
        by = jnp.sum(az * dwy, axis=1)
        bz = jnp.sum(adz * wy, axis=1)
        wxa = wx[:, a]
        dwxa = dwx[:, a]
        return acc + jnp.stack([b0 * dwxa, by * wxa, bz * wxa], axis=1), None

    return lax.scan(step_x, jnp.zeros((m_blk, 3), jnp.float64), jnp.arange(k_len, dtype=jnp.int32))[0]


def _eval_nufft_raw(u_grid, pts, w: int, beta: float, chunk_bytes: int, weights=None):
    """Forward evaluation without ``custom_vjp`` wrapper -> ``(C, M)``."""
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    if weights is None:
        ix, wx, _ = _es_weights_1d(pts[:, 0], n1, w, beta, need_grad=False)
        iy, wy, _ = _es_weights_1d(pts[:, 1], n2, w, beta, need_grad=False)
        iz, wz, _ = _es_weights_1d(pts[:, 2], n3, w, beta, need_grad=False)
    else:
        ix, iy, iz, wx, wy, wz = weights[:6]

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk
    parts = []
    if n_full > 0:
        n_m = n_full * m_blk
        b_args = (
            ix[:n_m].reshape(n_full, m_blk, k_len),
            iy[:n_m].reshape(n_full, m_blk, k_len),
            iz[:n_m].reshape(n_full, m_blk, k_len),
            wx[:n_m].reshape(n_full, m_blk, k_len),
            wy[:n_m].reshape(n_full, m_blk, k_len),
            wz[:n_m].reshape(n_full, m_blk, k_len),
        )
        if n_full == 1:
            parts.append(_contract_block_val(u_flat, n2, n3, *(a[0] for a in b_args)))
        else:
            _, out_b = lax.scan(lambda _, a: (None, _contract_block_val(u_flat, n2, n3, *a)), None, b_args)
            parts.append(out_b.reshape(n_m, nc))
    if rem > 0:
        s = n_full * m_blk
        parts.append(_contract_block_val(
            u_flat, n2, n3, ix[s:], iy[s:], iz[s:], wx[s:], wy[s:], wz[s:]))
    out = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
    return out.T


def pull_nufft(u_grid, pts, bar, w: int = 8, beta: float | None = None, sigma: float = 2.0,
               chunk_bytes: int = _DEFAULT_CHUNK_BYTES, weights=None):
    """Exact adjoint pullback: ``grad[mu, d] = Re sum_c conj(bar[c, mu]) * d/du_d f_c(u_mu)`` -> ``(M, 3)``."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w_i
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    if weights is None or weights[6] is None:
        ix, wx, dwx = _es_weights_1d(pts[:, 0], n1, w_i, b, need_grad=True)
        iy, wy, dwy = _es_weights_1d(pts[:, 1], n2, w_i, b, need_grad=True)
        iz, wz, dwz = _es_weights_1d(pts[:, 2], n3, w_i, b, need_grad=True)
    else:
        ix, iy, iz, wx, wy, wz, dwx, dwy, dwz = weights
    cbar = jnp.conj(bar.T)

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk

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
            parts.append(_contract_block_pull(u_flat, n2, n3, *(a[0] for a in args)))
        else:
            _, out_b = lax.scan(lambda _, a: (None, _contract_block_pull(u_flat, n2, n3, *a)), None, args)
            parts.append(out_b.reshape(n_m, 3))
    if rem > 0:
        s = n_full * m_blk
        parts.append(_contract_block_pull(
            u_flat, n2, n3, ix[s:], iy[s:], iz[s:], wx[s:], wy[s:], wz[s:], dwx[s:], dwy[s:], dwz[s:], cbar[s:]))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)


def eval_and_grad_nufft(u_grid, pts, w: int = 8, beta: float | None = None, sigma: float = 2.0,
                        chunk_bytes: int = _DEFAULT_CHUNK_BYTES, weights=None):
    """Fused single-pass evaluation of ``val (C, M)`` and exact analytic spatial gradient ``dval (3, C, M)``."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    n1, n2, n3, nc = u_grid.shape
    m = pts.shape[0]
    k_len = 2 * w_i
    u_flat = u_grid.reshape(n1 * n2 * n3, nc)
    if weights is None or weights[6] is None:
        ix, wx, dwx = _es_weights_1d(pts[:, 0], n1, w_i, b, need_grad=True)
        iy, wy, dwy = _es_weights_1d(pts[:, 1], n2, w_i, b, need_grad=True)
        iz, wz, dwz = _es_weights_1d(pts[:, 2], n3, w_i, b, need_grad=True)
    else:
        ix, iy, iz, wx, wy, wz, dwx, dwy, dwz = weights

    m_blk = _point_chunk_size(m, k_len, nc, jnp.dtype(u_grid.dtype).itemsize, chunk_bytes)
    n_full = m // m_blk
    rem = m - n_full * m_blk

    def one_blk(ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b):
        v0, vx, vy, vz = _contract_block_val_grad(
            u_flat, n2, n3, ix_b, iy_b, iz_b, wx_b, wy_b, wz_b, dwx_b, dwy_b, dwz_b)
        return jnp.stack([v0, vx, vy, vz], axis=0)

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
            parts.append(jnp.transpose(out_b, (1, 0, 2, 3)).reshape(4, n_m, nc))
    if rem > 0:
        s = n_full * m_blk
        parts.append(one_blk(ix[s:], iy[s:], iz[s:], wx[s:], wy[s:], wz[s:], dwx[s:], dwy[s:], dwz[s:]))
    stacked = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    stacked = jnp.transpose(stacked, (0, 2, 1))
    return stacked[0], stacked[1:]


def _make_custom_vjp_eval(w: int, beta: float, chunk_bytes: int):
    @jax.custom_vjp
    def _eval(u_grid, pts):
        return _eval_nufft_raw(u_grid, pts, w, beta, chunk_bytes)

    def _fwd(u_grid, pts):
        val = _eval_nufft_raw(u_grid, pts, w, beta, chunk_bytes)
        return val, (u_grid, pts)

    def _bwd(res, ct):
        u_grid, pts = res
        grad_pts = pull_nufft(u_grid, pts, jnp.conj(ct), w=w, beta=beta, chunk_bytes=chunk_bytes)
        return (jnp.zeros_like(u_grid), grad_pts)

    _eval.defvjp(_fwd, _bwd)
    return _eval


_EVAL_VJP_CACHE: dict[tuple[int, float, int], object] = {}


def eval_nufft(u_grid, pts, w: int = 8, beta: float | None = None, sigma: float = 2.0,
               chunk_bytes: int = _DEFAULT_CHUNK_BYTES, weights=None):
    """Evaluate 3D ES Type-2 NUFFT at fractional points ``pts (M, 3)`` -> ``(C, M)``, with exact ``custom_vjp``."""
    w_i = int(w)
    b = default_beta(w_i, sigma) if beta is None else float(beta)
    if weights is not None:
        return _eval_nufft_raw(u_grid, pts, w_i, b, int(chunk_bytes), weights=weights)
    key = (w_i, b, int(chunk_bytes))
    fn = _EVAL_VJP_CACHE.get(key)
    if fn is None:
        fn = _make_custom_vjp_eval(w_i, b, int(chunk_bytes))
        _EVAL_VJP_CACHE[key] = fn
    return fn(u_grid, pts)


def eval_bloch_nufft(u_grid, kvec, pts, scale: float = 1.0, w: int = 8, beta: float | None = None,
                     sigma: float = 2.0, chunk_bytes: int = _DEFAULT_CHUNK_BYTES, weights=None, ek=None):
    """Evaluate ``scale * exp(2 pi i kvec . u_mu) * sum_G F[c, G] exp(2 pi i G . u_mu)`` -> ``(C, M)``."""
    ek_v = (jnp.exp((2j * jnp.pi) * (pts @ kvec)) * scale) if ek is None else ek
    return eval_nufft(u_grid, pts, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes, weights=weights) * ek_v[None, :]


def pull_bloch_nufft(u_grid, kvec, pts, bar, x_val=None, scale: float = 1.0, w: int = 8,
                     beta: float | None = None, sigma: float = 2.0, chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
                     weights=None, ek=None):
    """Exact pullback of ``f_c(u) = scale * exp(2 pi i k.u) * g_c(u)``: ``grad[mu, :] = Re sum_c conj(bar) d f_c / d u``."""
    ek_v = (jnp.exp((2j * jnp.pi) * (pts @ kvec)) * scale) if ek is None else ek
    bar_g = bar * jnp.conj(ek_v)[None, :]
    grad_g = pull_nufft(u_grid, pts, bar_g, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes, weights=weights)
    if x_val is None:
        x_val = eval_nufft(u_grid, pts, w=w, beta=beta, sigma=sigma, chunk_bytes=chunk_bytes, weights=weights) * ek_v[None, :]
    grad_k = (-2.0 * jnp.pi) * jnp.imag(jnp.sum(jnp.conj(bar) * x_val, axis=0))[:, None] * kvec[None, :]
    return grad_g + grad_k
