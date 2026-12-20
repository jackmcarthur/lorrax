"""Coarse k-grid to fine: the exact interpolation, and the one densifier.

AUTHORITY RULE — coarse to fine is a PER-PAIR WIGNER–SEITZ EMBEDDING IN REAL
SPACE.  Each centroid pair's coarse R classes go to their images of minimal
|R + L T + r_μ − r_ν| on the finer R lattice (``common.ws_images``), which
evaluates a band-limited trigonometric polynomial of the coarse samples on ANY
finer uniform grid, covariant under every operation that maps the centroid set
onto itself.  When the grids nest it passes through every coarse sample; for a
non-divisor target (for example 8→12) it passes through the subset of points
the two grids share.  When the requested grid equals the coarse one the bundle
is returned untouched, byte for byte.
There is exactly one sharded implementation of that densification
(``make_w_densifier``), the (μ, ν) sharding survives it end to end, and no step
materialises a replicated N_μ²-class array.

WHAT THE INTERPOLANT IS ALLOWED TO SEE.  Only the smooth BODY.  W's Γ head is a
Kronecker delta, and the trigonometric interpolant of a delta is a Dirichlet
kernel — it smears a fraction of the head's ~10³ meV prefactor onto fine q that
should carry none of it, and it cannot produce either the bulk 1/q² rise or
the slab 1/|q| cusp inside the coarse Γ cell at all.  So the loader DEFERS the
rank-1 whead injection whenever a
densification is pending, this module densifies the head-excluded body, and
``build_w_head_channel`` re-attaches an analytic per-fine-q head from the one
ratified integrand (``gw.head_densify``).

What is grid-dependent and what is not is the module's other rule.  ψ and the
quasiparticle energies are re-interpolated through one htransform; ``W``'s
direct term is densified; the q=0 exchange BODY is built from the centroids and
the G-sphere alone and is therefore k-grid INVARIANT, so it is carried through
unchanged.  Only the rank-1 head scalar depends on the grid, and whether to
rebuild the EXCHANGE head is the deck's ``head_minibz_average`` key — read here
the same way every other consumer of that key in the tree reads it, default
off.  This path once forced that rebuild on regardless, which quietly replaced
the deck's disk body with a model reconstruction of itself.
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.fft_helpers import make_kfft_kminor, make_local_kfft_kminor
from common.ws_images import lattice_bohr, pair_ws_embed, pair_ws_images

from .bse_window import PAD_EPS_GUARD_RY
from common.log import get_logger, message

log = get_logger(__name__)

_LR_CONVERT_CACHE: dict = {}


def clear_lr_convert_cache() -> None:
    """Drop compiled long-range row conversion executables cached by :func:`_lr_row_faces`."""
    _LR_CONVERT_CACHE.clear()

#: Relative imaginary threshold below which direct ``float64`` R-space W
#: densification is accepted without falling back to ``complex128``.
_REAL_W_R_DENSIFY_TOL = 1.0e-10


def _reorder_lr_op(rows, order): return jnp.take_along_axis(rows, order[:, :, None], axis=1)
def _pad_q_op(c, carrier): return jnp.pad(c, ((0, carrier - c.shape[0]), (0, 0), (0, 0)))
def _id_op(c): return c
def _hermitize_xy_op(a, mesh_xy):
    from common.collectives import transpose_xy
    return 0.5 * (a + jnp.conj(transpose_xy(a, mesh_xy)))


class _HashableEmbedding:
    """Content-hashed wrapper for ``w_pair_embedding`` dicts so ``make_w_densifier`` caches cleanly."""
    __slots__ = ("data", "_key", "_hash")

    def __init__(self, data: dict):
        self.data = data
        parts = []
        for k in sorted(data):
            v = data[k]
            if isinstance(v, np.ndarray):
                arr = np.ascontiguousarray(v)
                digest = hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest()
                parts.append((k, arr.shape, str(arr.dtype), digest))
            elif isinstance(v, (list, tuple)):
                parts.append((k, tuple(v)))
            else:
                parts.append((k, v))
        self._key = tuple(parts)
        self._hash = hash(self._key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, _HashableEmbedding) and self._key == other._key


@lru_cache(maxsize=None)
def _sjit(fn, out_shardings, static_argnames=()):
    return jax.jit(fn, static_argnames=static_argnames, out_shardings=out_shardings)


@partial(jax.jit, static_argnames=("nq",))
def _slice_lead(o, nq):
    return o[:nq]


@lru_cache(maxsize=None)
def _add_rank_lr_fn(mesh_xy, tile_bytes: int):
    from jax import lax, shard_map
    from runtime.tiles import tile_units
    w_spec = P("x", "y", None, None, None)

    def _local(W, ax, ay, dd, sign):  # W (μ_loc, ν_loc, nx, ny, nz); ax/ay (n_q, n_L, μ_loc/ν_loc)
        shape = W.shape
        W = W.reshape(shape[0], shape[1], -1)
        n_q = W.shape[2]
        bq = tile_units(2 * 16 * shape[0] * shape[1], n_q)

        def term(q0):                 # (μ_loc, ν_loc, bq)
            take = lambda a: lax.dynamic_slice_in_dim(a, q0, bq, axis=0)
            return jnp.einsum("qam,qab,qbn->mnq", jnp.conj(take(ax)), take(dd), take(ay))
        if bq == n_q:
            return (W + sign * term(0)).reshape(shape)

        def step(W, i):
            q0 = jnp.minimum(i * bq, n_q - bq)
            t = jnp.where(jnp.arange(bq) >= i * bq - q0, term(q0), 0)
            blk = lax.dynamic_slice_in_dim(W, q0, bq, axis=2)
            return lax.dynamic_update_slice_in_dim(W, blk + sign * t, q0, axis=2), None
        W, _ = lax.scan(step, W, jnp.arange(-(-n_q // bq)), unroll=1)
        return W.reshape(shape)

    return jax.jit(
        shard_map(_local, mesh=mesh_xy, out_specs=w_spec,
                  in_specs=(w_spec, P(None, None, "x"), P(None, None, "y"), P(), P())),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=16)
def _add_rank_lr_r_fn(
    mesh_xy,
    fine_grid: tuple[int, int, int],
    tile_bytes: int,
    real_output: bool = False,
    return_imag_stats: bool = False,
):
    """Cached donated in-place R-space LR update:
    ``W_R[μ,ν,R] += sign · IFFT_ortho(Σ_{a,b} conj(A[q,a,μ]) D[q,a,b] A[q,b,ν])``.

    Tiles over ``(μ_loc, ν_loc)`` bounded by ``TILE_BYTES`` and uses the O(N_k log N_k)
    local k-minor IFFT (never a dense DFT, never a second full fine-grid W buffer).
    Works for arbitrary non-commensurate ``fine_grid``.  When ``real_output=True``
    (or ``W_R`` is already ``float64``), accumulates ``jnp.real(lr_r)`` in place.
    """
    from jax import lax, shard_map
    from runtime.tiles import tile_units
    w_spec = P("x", "y", None, None, None)
    fine_grid = tuple(int(n) for n in fine_grid)
    nk_f = math.prod(fine_grid)
    ifft = make_local_kfft_kminor(mesh_xy, fine_grid, kind="ifftn", norm="ortho")

    def _local(W_R, ax, ay, dd, sign):
        n_mu, n_nu = int(W_R.shape[0]), int(W_R.shape[1])
        use_real = bool(real_output) or (not jnp.iscomplexobj(W_R))
        base = jnp.real(W_R) if (use_real and jnp.iscomplexobj(W_R)) else W_R
        # Bounded (bm, bn) tile: holds lr_q + lr_r inside TILE_BYTES.
        per_pair = 2 * 16 * nk_f
        cells = tile_units(per_pair, n_mu * n_nu)
        bn = min(n_nu, cells)
        bm = min(n_mu, max(1, cells // bn))
        nm, nn = -(-n_mu // bm), -(-n_nu // bn)
        bm, bn = -(-n_mu // nm), -(-n_nu // nn)

        if nm == 1 and nn == 1:
            ad = jnp.einsum("qab,qbn->qan", dd, ay)
            lr_q = jnp.einsum("qam,qan->mnq", jnp.conj(ax), ad).reshape((n_mu, n_nu) + fine_grid)
            lr_r = ifft(lr_q)
            delta = jnp.real(lr_r) if use_real else lr_r
            out = base + sign * delta
            if not return_imag_stats:
                return out
            scale = jnp.abs(sign)
            mi = lax.pmax(jnp.max(jnp.abs(jnp.imag(lr_r))) * scale, ("x", "y"))
            mr = lax.pmax(jnp.max(jnp.abs(jnp.real(lr_r))) * scale, ("x", "y"))
            return out, jnp.stack([mi, mr])

        if return_imag_stats:
            scale = jnp.abs(sign)

            def step_stats(carry, i):
                acc, max_im, max_re = carry
                im = i // nn
                in_ = i % nn
                m0 = jnp.minimum(im * bm, n_mu - bm)
                n0 = jnp.minimum(in_ * bn, n_nu - bn)
                keep_m = jnp.arange(bm) >= im * bm - m0
                keep_n = jnp.arange(bn) >= in_ * bn - n0
                ax_b = lax.dynamic_slice_in_dim(ax, m0, bm, axis=2)
                ay_b = lax.dynamic_slice_in_dim(ay, n0, bn, axis=2)
                ad = jnp.einsum("qab,qbn->qan", dd, ay_b)
                lr_q = jnp.einsum("qam,qan->mnq", jnp.conj(ax_b), ad).reshape((bm, bn) + fine_grid)
                lr_r = ifft(lr_q)
                mask = (keep_m[:, None] & keep_n[None, :])[:, :, None, None, None]
                lr_r = jnp.where(mask, lr_r, 0)
                max_im = jnp.maximum(max_im, jnp.max(jnp.abs(jnp.imag(lr_r))) * scale)
                max_re = jnp.maximum(max_re, jnp.max(jnp.abs(jnp.real(lr_r))) * scale)
                delta = jnp.real(lr_r) if use_real else lr_r
                cur = lax.dynamic_slice(acc, (m0, n0, 0, 0, 0), (bm, bn) + fine_grid)
                return (lax.dynamic_update_slice(acc, cur + sign * delta, (m0, n0, 0, 0, 0)),
                        max_im, max_re), None

            zero_s = lax.pcast(jnp.asarray(0.0, dtype=base.real.dtype), ("x", "y"), to="varying")
            (out, max_im, max_re), _ = lax.scan(
                step_stats, (base, zero_s, zero_s), jnp.arange(nm * nn), unroll=1)
            mi = lax.pmax(max_im, ("x", "y"))
            mr = lax.pmax(max_re, ("x", "y"))
            return out, jnp.stack([mi, mr])

        def step(acc, i):
            im = i // nn
            in_ = i % nn
            m0 = jnp.minimum(im * bm, n_mu - bm)
            n0 = jnp.minimum(in_ * bn, n_nu - bn)
            keep_m = jnp.arange(bm) >= im * bm - m0
            keep_n = jnp.arange(bn) >= in_ * bn - n0
            ax_b = lax.dynamic_slice_in_dim(ax, m0, bm, axis=2)
            ay_b = lax.dynamic_slice_in_dim(ay, n0, bn, axis=2)
            ad = jnp.einsum("qab,qbn->qan", dd, ay_b)
            lr_q = jnp.einsum("qam,qan->mnq", jnp.conj(ax_b), ad).reshape((bm, bn) + fine_grid)
            lr_r = ifft(lr_q)
            mask = (keep_m[:, None] & keep_n[None, :])[:, :, None, None, None]
            lr_r = jnp.where(mask, lr_r, 0)
            delta = jnp.real(lr_r) if use_real else lr_r
            cur = lax.dynamic_slice(acc, (m0, n0, 0, 0, 0), (bm, bn) + fine_grid)
            return lax.dynamic_update_slice(acc, cur + sign * delta, (m0, n0, 0, 0, 0)), None

        out, _ = lax.scan(step, base, jnp.arange(nm * nn), unroll=1)
        return out

    out_specs = (w_spec, P()) if return_imag_stats else w_spec
    return jax.jit(
        shard_map(_local, mesh=mesh_xy, out_specs=out_specs,
                  in_specs=(w_spec, P(None, None, "x"), P(None, None, "y"), P(), P())),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=16)
def _add_gamma_head_to_r_fn(
    mesh_xy,
    real_output: bool = False,
    return_imag_stats: bool = False,
):
    """Cached donated in-place constant-in-R Gamma head update:
    ``W_R[μ,ν,R] += scale_r · conj(g0_X[μ]) · g0_Y[ν]``."""
    from jax import lax, shard_map
    w_spec = P("x", "y", None, None, None)

    def _local(W_R, g0_x, g0_y, scale_r):
        head = (scale_r * jnp.conj(g0_x)[:, None] * g0_y[None, :])[:, :, None, None, None]
        use_real = bool(real_output) or (not jnp.iscomplexobj(W_R))
        base = jnp.real(W_R) if (use_real and jnp.iscomplexobj(W_R)) else W_R
        out = base + (jnp.real(head) if use_real else head)
        if not return_imag_stats:
            return out
        mi = lax.pmax(jnp.max(jnp.abs(jnp.imag(head))), ("x", "y"))
        mr = lax.pmax(jnp.max(jnp.abs(jnp.real(head))), ("x", "y"))
        return out, jnp.stack([mi, mr])

    out_specs = (w_spec, P()) if return_imag_stats else w_spec
    return jax.jit(
        shard_map(_local, mesh=mesh_xy, out_specs=out_specs,
                  in_specs=(w_spec, P("x"), P("y"), P())),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _w_q0_from_w_r_fn(mesh_xy):
    """Exact ``W_q[:, :, 0, 0, 0] = sum_R W_R / sqrt(nk_fine)`` on ``P('x', 'y')``."""
    from jax import shard_map

    def _local(W_R):
        nk = math.prod(int(n) for n in W_R.shape[2:])
        return jnp.sum(W_R, axis=(2, 3, 4)) / jnp.sqrt(jnp.asarray(nk, dtype=W_R.real.dtype))

    return jax.jit(
        shard_map(_local, mesh=mesh_xy,
                  in_specs=(P("x", "y", None, None, None),),
                  out_specs=P("x", "y")),
    )


def pad_W_R_to_grid(W_R_coarse: jax.Array, fine_grid: tuple[int, int, int],
                    *, embedding: dict | None, sharding=None,
                    pos_b=None) -> jax.Array:
    """Embed a coarse-grid real-space ``W_R`` into a finer R lattice.

    Enables a CHEAP coarse-grid W (e.g. GW/W on 6×6) to drive the BSE direct
    term on a FINE exciton sampling (e.g. 12×12).  The tile
    ``W_{μν}(R)`` couples ``r_μ + R`` with ``r_ν`` (the full-Bloch gauge of
    the ISDF centroids), so each centroid pair keeps the images of minimal
    ``|R + L T + r_μ − r_ν|`` with ``1/N_deg`` (``common.ws_images``,
    Wannier90's ``use_ws_distance``); a fine ``fftn`` of the result is the
    covariant trigonometric interpolant of the coarse ``W(k)``, exact at
    every k common to both grids.

    Parameters
    ----------
    W_R_coarse : (n_mu, n_nu, ncx, ncy, ncz)
        ``ifftn(W_q_coarse, axes=last-3, norm='ortho')``; μ and ν share the
        centroid positions of ``embedding['pos']``.
    fine_grid : (nfx, nfy, nfz), each at least the coarse extent.
    embedding : the ``common.ws_images.pair_ws_images`` table of the coarse
        grid (:func:`w_pair_embedding`); may be None only when ``fine_grid``
        equals the coarse grid.
    sharding : optional ``NamedSharding`` of the (μ, ν, R) carrier (inside a
        jit: pins the scan carry and the per-class weights to W's layout).
    pos_b : optional (n_nu, 3) column positions
        A rectangular block's columns; rows take ``embedding['pos']``.
        Omit for the full square tensor on one centroid set.

    Returns
    -------
    W_R_fine : (n_mu, n_nu, nfx, nfy, nfz), scaled by ``√(∏nf/∏nc)`` so the
        ortho ``fftn`` reproduces the coarse samples.  ``fine == coarse``
        returns ``W_R_coarse`` unchanged (byte-identical no-op, any shape).
    """
    coarse = tuple(int(s) for s in W_R_coarse.shape[-3:])
    fine = tuple(int(s) for s in fine_grid)
    if fine == coarse:
        return W_R_coarse                         # exact no-op (fast path)
    if W_R_coarse.ndim != 5:
        raise ValueError(
            f"pad_W_R_to_grid: expected (mu, nu, kx, ky, kz), got shape "
            f"{tuple(W_R_coarse.shape)}")
    if embedding is None or tuple(embedding["kgrid"]) != coarse:
        raise ValueError(
            f"pad_W_R_to_grid: densifying {coarse} -> {fine} needs the "
            f"per-pair Wigner-Seitz table of exactly this coarse grid "
            f"(w_pair_embedding); got "
            f"{None if embedding is None else tuple(embedding['kgrid'])}.")
    pin = ((lambda x: jax.lax.with_sharding_constraint(x, sharding))
           if sharding is not None else None)
    out = pair_ws_embed(W_R_coarse, embedding, fine, pos_b=pos_b, pin=pin)
    scale = jnp.sqrt(jnp.asarray(np.prod(fine) / np.prod(coarse),
                                 dtype=W_R_coarse.real.dtype))
    out = out * scale
    return out if pin is None else pin(out)


def w_tile_centroid_frac(wfn, centroids_file, keep_idx, n_mu: int, *,
                         restart_file, log_fn=log.debug) -> np.ndarray:
    """``(n_mu, 3)`` positions ``r_μ = n/M ∈ [0,1)`` of a W tile's μ axis.

    The centroid table's rows ``n`` on their lattice ``M`` (the FFT grid for a
    table of box cells, ``file_io.centroids.rows_to_frac``) in tile order (the
    full-Bloch gauge of every μ-indexed ISDF tile: ``W_μν(R)`` couples
    ``r_μ + R`` with ``r_ν``): the ordered child rows ``keep_idx`` of a
    downfolded bundle, else every row (``bse.exciton_bands.resolve_isdf_basis``
    resolves both).  Their digest (rows and lattice) must match the
    ``centroids_charge_md5`` receipt ``restart_file`` carries (GW and the
    downfold stamp it over the tile's own rows), so nothing positioned by them
    can sit on another run's centroids; a restart without a receipt is not
    checked, and ``log_fn`` says so in one line.  The table must have exactly
    the tile's logical ``n_mu`` rows.  The ONE source of these positions for
    the W densifier (:func:`w_pair_embedding`), the c1 head channel's gauge
    phase (``gw.head_densify.attach_head_channel``) and the srlr model rows
    (:func:`_srlr_terms`); a run computes them once and hands the same array
    to all three.
    """
    from file_io.commit_state import open_h5_settled
    from file_io.centroids import read_centroid_table, rows_to_frac
    from file_io.wfn_basis import centroid_table_md5
    grid = tuple(int(x) for x in wfn.fft_grid)
    _, idx, lattice, _ = read_centroid_table(centroids_file, grid)
    idx = np.asarray(idx, dtype=np.int64)
    if keep_idx is not None:
        idx = idx[np.asarray(keep_idx, dtype=np.int64)]
    if idx.shape[0] != int(n_mu):
        raise ValueError(
            f"GATE w_pair_centroids: {centroids_file} gives {idx.shape[0]} "
            f"centroid rows for a W tile of {int(n_mu)} rows; the W "
            f"densifier would embed the tile on the wrong positions.")
    with open_h5_settled(restart_file, "r") as f:
        receipt = f.attrs.get("centroids_charge_md5")
    if receipt is not None:
        receipt = receipt.decode() if isinstance(receipt, bytes) else str(receipt)
        digest = centroid_table_md5(idx, lattice, grid)
        if receipt != digest:
            raise ValueError(
                f"GATE w_pair_centroids: the centroid rows of "
                f"{centroids_file} are not the μ axis {restart_file} was "
                f"built on (index digest {digest} vs receipt {receipt}); the "
                f"W densifier would embed the tile on the wrong positions.")
    else:
        log_fn(f"  w_tile_centroid_frac: {restart_file} carries no "
               f"centroids_charge_md5 receipt; the centroid rows of "
               f"{centroids_file} are not checked against the W tile.")
    return rows_to_frac(idx, lattice)


def w_pair_embedding(coarse_grid, wfn, centroid_frac, n_mu_carrier: int,
                     sys_dim: int) -> dict:
    """The per-pair Wigner–Seitz table of a W tile's μ axis.

    ``centroid_frac`` is :func:`w_tile_centroid_frac` (FFT points ``idx/N`` in
    tile order, checked against the restart's ``centroids_charge_md5``
    receipt), computed once per run by the caller.  Carrier pad rows up to
    ``n_mu_carrier`` take the first centroid's position (their tiles are zero).
    """
    return pair_ws_images(coarse_grid, lattice_bohr(wfn),
                          np.asarray(centroid_frac, dtype=np.float64),
                          int(sys_dim), n_carrier=int(n_mu_carrier))


@lru_cache(maxsize=16)
def _build_w_densifier(
    mesh_xy: Mesh,
    w_spec: P,
    fine_grid: tuple[int, int, int],
    output: str,
    tile_bytes: int,
    emb_wrap: _HashableEmbedding | None,
    real_output: bool = False,
    return_imag_stats: bool = False,
):
    """Cached compiled-program factory behind :func:`make_w_densifier`."""
    if real_output and output != "R":
        raise ValueError("make_w_densifier: real_output=True requires output='R'")
    embedding = None if emb_wrap is None else emb_wrap.data
    w_sh = NamedSharding(mesh_xy, w_spec)
    rep_sh = NamedSharding(mesh_xy, P())
    out_sh = (w_sh, rep_sh) if return_imag_stats else w_sh
    shard_axes = tuple(
        ax for entry in tuple(w_spec) if entry is not None
        for ax in (entry if isinstance(entry, tuple) else (entry,))
    )

    @partial(jax.jit, out_shardings=out_sh)
    def _densify(W_q_coarse):
        coarse = tuple(int(n) for n in W_q_coarse.shape[-3:])
        if coarse == fine_grid:
            if output == "k":
                return W_q_coarse
            w_r = make_kfft_kminor(mesh_xy, coarse, w_spec,
                                   kind="ifftn", norm="ortho")(W_q_coarse)
            if not real_output and not return_imag_stats:
                return w_r
            if not return_imag_stats:
                return jnp.real(w_r)
            from jax import lax, shard_map

            def _local_stats(w):
                mi = jnp.max(jnp.abs(jnp.imag(w)))
                mr = jnp.max(jnp.abs(jnp.real(w)))
                if shard_axes:
                    mi = lax.pmax(mi, shard_axes)
                    mr = lax.pmax(mr, shard_axes)
                return (jnp.real(w) if real_output else w), jnp.stack([mi, mr])

            return shard_map(_local_stats, mesh=mesh_xy, in_specs=(w_spec,),
                             out_specs=(w_spec, P()), check_vma=False)(w_r)
        if embedding is None or tuple(embedding["kgrid"]) != coarse:
            raise ValueError(f"make_w_densifier: {coarse} -> {fine_grid} needs "
                             "the per-pair Wigner-Seitz table of the coarse grid")
        if (W_q_coarse.ndim != 5 or W_q_coarse.shape[0] != W_q_coarse.shape[1]
                or embedding["pos"].shape[0] != W_q_coarse.shape[0]):
            raise ValueError("make_w_densifier: the square W carrier and its "
                             "centroid positions must have the same extent")
        if any(f < c for f, c in zip(fine_grid, coarse)):
            raise ValueError(f"make_w_densifier: fine grid {fine_grid} must be "
                             f"at least the coarse grid {coarse}")
        if any(axis is not None for axis in tuple(w_spec)[2:]):
            raise ValueError(f"make_w_densifier: k axes must be replicated, got {w_spec}")
        from jax import lax, shard_map
        from runtime.tiles import tile_units
        nk_c, nk_f = math.prod(coarse), math.prod(fine_grid)
        ifft = make_local_kfft_kminor(mesh_xy, coarse, kind="ifftn", norm="ortho")
        fft = (None if output == "R"
               else make_local_kfft_kminor(mesh_xy, fine_grid, kind="fftn", norm="ortho"))
        positions = jnp.asarray(embedding["pos"])
        pos_x, pos_y = P(tuple(w_spec)[0], None), P(tuple(w_spec)[1], None)

        def local(W, mu, nu):
            n_mu, n_nu = (int(v) for v in W.shape[:2])
            out_dtype = W.real.dtype if real_output else W.dtype
            out_itemsize = W.real.dtype.itemsize if real_output else W.dtype.itemsize
            # One coarse inverse and the fine R (plus q when output=='k') blocks,
            # plus this class's image weights.  The fixed tile bounds transients from shapes.
            per_pair = W.dtype.itemsize * nk_c + out_itemsize * (1 if output == "R" else 2) * nk_f
            per_pair += W.real.dtype.itemsize * int(embedding["img"].shape[1]) * 3
            cells = tile_units(per_pair, n_mu * n_nu)
            # Whole contiguous column rows avoid packing strided rectangles.
            # If one row exceeds the tile, split its columns with bm == 1.
            bn = min(n_nu, cells)
            bm = min(n_mu, max(1, cells // bn))
            nm, nn = -(-n_mu // bm), -(-n_nu // bn)
            bm, bn = -(-n_mu // nm), -(-n_nu // nn)
            # Cut from the two-dimensional view: a five-dimensional slice
            # permits XLA to hoist a whole-input FFT-layout copy out of scan.
            source = W.reshape(n_mu, n_nu * nk_c)

            if return_imag_stats:
                scale_fine = jnp.sqrt(jnp.asarray(nk_f / nk_c, dtype=W.real.dtype))

                def step_stats(carry, i):
                    acc, max_im, max_re = carry
                    m0 = jnp.minimum((i // nn) * bm, n_mu - bm)
                    n0 = jnp.minimum((i % nn) * bn, n_nu - bn)
                    block = lax.dynamic_slice(source, (m0, n0 * nk_c), (bm, bn * nk_c))
                    r = ifft(block.reshape((bm, bn) + coarse))
                    max_im = jnp.maximum(max_im, jnp.max(jnp.abs(jnp.imag(r))))
                    max_re = jnp.maximum(max_re, jnp.max(jnp.abs(jnp.real(r))))
                    r_in = jnp.real(r) if real_output else r
                    images = dict(embedding, pos=lax.dynamic_slice_in_dim(mu, m0, bm))
                    r_fine = pad_W_R_to_grid(r_in, fine_grid, embedding=images,
                                             pos_b=lax.dynamic_slice_in_dim(nu, n0, bn))
                    result = r_fine if output == "R" else fft(r_fine)
                    return (lax.dynamic_update_slice(acc, result, (m0, n0, 0, 0, 0)),
                            max_im, max_re), None

                zero_s = jnp.asarray(0.0, dtype=W.real.dtype)
                initial = (jnp.zeros((n_mu, n_nu) + fine_grid, out_dtype), zero_s, zero_s)
                (result, max_im, max_re), _ = lax.scan(step_stats, initial, jnp.arange(nm * nn), unroll=1)
                max_im = max_im * scale_fine
                max_re = max_re * scale_fine
                if shard_axes:
                    max_im = lax.pmax(max_im, shard_axes)
                    max_re = lax.pmax(max_re, shard_axes)
                return result, jnp.stack([max_im, max_re])

            def step(acc, i):
                m0 = jnp.minimum((i // nn) * bm, n_mu - bm)
                n0 = jnp.minimum((i % nn) * bn, n_nu - bn)
                block = lax.dynamic_slice(source, (m0, n0 * nk_c), (bm, bn * nk_c))
                r = ifft(block.reshape((bm, bn) + coarse))
                r_in = jnp.real(r) if real_output else r
                images = dict(embedding, pos=lax.dynamic_slice_in_dim(mu, m0, bm))
                r_fine = pad_W_R_to_grid(r_in, fine_grid, embedding=images,
                                         pos_b=lax.dynamic_slice_in_dim(nu, n0, bn))
                result = r_fine if output == "R" else fft(r_fine)
                return lax.dynamic_update_slice(acc, result, (m0, n0, 0, 0, 0)), None

            initial = jnp.zeros((n_mu, n_nu) + fine_grid, out_dtype)
            result, _ = lax.scan(step, initial, jnp.arange(nm * nn), unroll=1)
            return result

        out_specs = (w_spec, P()) if return_imag_stats else w_spec
        run = shard_map(local, mesh=mesh_xy, in_specs=(w_spec, pos_x, pos_y),
                        out_specs=out_specs, check_vma=False)
        return run(W_q_coarse, positions, positions)

    return _densify


def make_w_densifier(
    mesh_xy: Mesh,
    w_spec: P,
    fine_grid: tuple[int, int, int],
    *,
    output: str = "k",
    embedding: dict | None = None,
    real_output: bool = False,
):
    """THE coarse→fine W densifier — the ONE sharded implementation (LRU-cached).

    Returns a jitted ``fn(W_q_coarse) -> W_fine`` that takes a coarse-grid
    ``W_q`` of shape ``(μ, ν, ncx, ncy, ncz)`` sharded as ``w_spec`` (the k
    axes must be replicated in ``w_spec``; only μ/ν may be sharded) and
    produces the fine-grid W via  ifftn(k→R) → per-pair Wigner–Seitz
    embedding into the fine R lattice (:func:`pad_W_R_to_grid` with
    ``embedding`` from :func:`w_pair_embedding`; covariant trig
    interpolation) → optionally fftn(R→k).  ``embedding`` may be None only
    when ``fine_grid == coarse`` (a plain inverse for ``output='R'``;
    ``output='k'`` returns its input unchanged):

      * ``output='R'`` → ``W_R_fine`` — direct R-space output (zero fine FFT);
        with ``real_output=True`` allocates ``W_R_fine`` directly in ``float64``
        (halving HBM from birth for static retarded ``W_R``);
      * ``output='k'`` → ``W_q_fine`` — q-space fine W.

    SHARDING / SCALING ENVELOPE.  A scan inside one shard_map transforms and
    embeds independent centroid-face tiles through the k-convolution
    router's local k-minor factory (nvidia-mathdx on CUDA, the plan route on
    CPU).  Each completed tile is written directly into the final fine W.
    The coarse input and fine output remain resident; intermediate FFTs and
    Wigner-Seitz weights occupy one fixed tile, rather than additional whole
    coarse/fine W carriers.  The (μ,ν) sharding survives end to end.
    No step materializes a replicated N_μ²-class array — the eager
    ``local_ifftn3``/``local_fftn3`` + ``device_put`` form this replaces
    all-gathered the full tensor per rank (audit P0-4/P2-7) and is what the
    ``tools/lint/test_fft_shardmap_context.py`` gate now bans.
    """
    if output not in ("k", "R"):
        raise ValueError(f"make_w_densifier: output must be 'k' or 'R', got {output!r}")
    if real_output and output != "R":
        raise ValueError("make_w_densifier: real_output=True requires output='R'")
    from runtime import tiles
    fine_grid = tuple(int(s) for s in fine_grid)
    emb_wrap = None if embedding is None else _HashableEmbedding(embedding)
    return _build_w_densifier(
        mesh_xy, w_spec, fine_grid, output, int(tiles.TILE_BYTES), emb_wrap,
        real_output=bool(real_output))


make_w_densifier.cache_info = _build_w_densifier.cache_info
make_w_densifier.cache_clear = _build_w_densifier.cache_clear


@lru_cache(maxsize=16)
def _compile_w_densifier(densifier, shape: tuple[int, ...], dtype, sharding):
    """Cache AOT-compiled W densifier executables keyed only on static metadata (no ``jax.Array``)."""
    aval = (
        jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
        if sharding is not None
        else jax.ShapeDtypeStruct(shape, dtype)
    )
    return densifier.lower(aval).compile()


def densify_w(W_q_coarse, *, mesh_xy, densifier):
    """Admit and execute one coarse-to-fine W interpolation.

    Price the exact output and bounded scratch beside the resident input,
    then run the executable whose price was read. The caller retains the
    coarse input until its last use; this helper keeps no operand cache.

    Parameters
    ----------
    W_q_coarse : jax.Array
        ``(mu, nu, *coarse_grid)`` complex W, with only centroid axes sharded.
    mesh_xy : Mesh
        The same mesh used to build ``densifier``.
    densifier : callable
        The jitted program from :func:`make_w_densifier`.

    Returns
    -------
    jax.Array
        ``(mu, nu, *fine_grid)`` in the program's declared k- or R-space
        convention and centroid-face sharding.
    """
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from common.gpu_utils import shared_device_room
    from lxkit import memory

    shape = tuple(int(s) for s in W_q_coarse.shape)
    dtype = jnp.dtype(W_q_coarse.dtype)
    sharding = getattr(W_q_coarse, "sharding", None)
    try:
        compiled = _compile_w_densifier(densifier, shape, dtype, sharding)
    except TypeError:
        compiled = densifier.lower(W_q_coarse).compile()
    new_bytes = -agreed_chunk(-compiled_new_bytes(compiled))
    output_bytes = int(compiled.memory_analysis().output_size_in_bytes)
    scratch_bytes = max(0, new_bytes - output_bytes)
    stage = "BSE coarse-to-fine W interpolation"
    room = shared_device_room(stage)
    memory.admit(stage, (("centroid face", memory.Price(
        xla=memory.Term(scratch_bytes, output_bytes * int(mesh_xy.size),
                        "W interpolation (compiled output and bounded scratch)"),
        ranks=int(mesh_xy.size), label=stage)),),
        int(room) if isinstance(room, (int, np.integer)) else 0)
    return compiled(W_q_coarse)


densify_w.cache_info = _compile_w_densifier.cache_info
densify_w.cache_clear = _compile_w_densifier.cache_clear


def decimate_W_q_to_subgrid(W_q: jax.Array,
                            coarse_grid: tuple[int, int, int]) -> jax.Array:
    """Sub-sample a fine-grid ``W_q`` onto a coarse BZ sub-grid (every m-th q).

    ``W_q`` is ``(μ, ν, nfx, nfy, nfz)`` on a FINE BZ grid; returns the tiles at
    the coarse sub-grid BZ points ``q_j = j·(nf/nc)`` (which coincide with a
    coarse ``nc``-point grid since ``nf`` is a multiple of ``nc``).  This is the
    honest "what a coarse-grid W sampling looks like, in the SAME ISDF μ-basis"
    — used to drive ``pad_W_R_to_grid`` from a single fine restart (the q=0 tile,
    incl. its rank-1 head, is preserved because q=0 is on both grids).
    """
    nf = tuple(int(s) for s in W_q.shape[-3:])
    coarse_grid = tuple(int(s) for s in coarse_grid)
    for a, (f, c) in enumerate(zip(nf, coarse_grid)):
        if c <= 0 or f % c != 0:
            raise ValueError(
                f"decimate_W_q_to_subgrid: fine axis {a} length {f} must be a "
                f"positive multiple of coarse {c}.")
    rx, ry, rz = (nf[0] // coarse_grid[0], nf[1] // coarse_grid[1],
                  nf[2] // coarse_grid[2])
    return W_q[:, :, ::rx, ::ry, ::rz]


def _parse_grid_spec(spec) -> Optional[tuple[int, int, int]]:
    """Parse a ``kgrid_fine`` value → ``(nx, ny, nz)`` or ``None`` (unset).

    Accepts ``"NX NY NZ"``, ``"NX,NY,NZ"``, a 3-tuple/list, or an empty
    string / None (→ ``None``).  Single source for both the cohsex.in key and
    any driver flag.
    """
    if spec is None:
        return None
    if isinstance(spec, (tuple, list)):
        parts = list(spec)
    else:
        s = str(spec).strip()
        if not s:
            return None
        parts = s.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(f"kgrid_fine must have 3 integers, got {spec!r}")
    return tuple(int(x) for x in parts)


def _read_lorrax_input_quietly(input_file: Optional[str]) -> dict:
    """The deck as a dict, or ``{}`` when no deck file exists on disk.

    Missing decks return ``{}`` so callers can operate on a restart with no
    deck beside it; an existing deck that fails to parse fails closed with
    ``GATE bse_deck_parse`` rather than silently falling back to defaults.
    """
    if input_file is None or not os.path.isfile(str(input_file)):
        return {}
    try:
        from gw.gw_config import read_lorrax_input
        return read_lorrax_input(input_file) or {}
    except Exception as exc:
        raise ValueError(
            f"GATE bse_deck_parse: failed to parse {input_file}: {exc}"
        ) from exc


def _resolve_kgrid_fine(kgrid_fine, input_file: Optional[str]):
    """Resolve the fine grid: explicit ``kgrid_fine`` arg wins; else read the
    ``kgrid_fine`` key from ``input_file`` (cohsex.in).  Returns a 3-tuple or
    ``None`` (feature off)."""
    fine = _parse_grid_spec(kgrid_fine)
    if fine is not None:
        return fine
    if input_file is not None and os.path.isfile(str(input_file)):
        try:
            from gw.gw_config import read_lorrax_input
            return _parse_grid_spec(read_lorrax_input(input_file).get("kgrid_fine"))
        except Exception as exc:
            raise ValueError(
                f"GATE bse_deck_parse: failed to parse {input_file}: {exc}"
            ) from exc
    return None


def _resolve_kgrid_fine_shift(input_file: Optional[str]) -> tuple[float, float, float]:
    """The deck's ``kgrid_fine_shift`` (kgrid.x's dk, fractions of one fine step), or 0."""
    from bandstructure.bse_setup import parse_kgrid_shift
    params = _read_lorrax_input_quietly(input_file)
    return parse_kgrid_shift(params.get("kgrid_fine_shift", ""))


def coarse_conduction_count(params: dict, n_cond: int, *, log_fn=log.debug):
    """``number_cond_bands_coarse``: the conduction bands of the coarse grid that
    enter the H-transform (None: every conduction band of the deck's window).

    ``number_val_bands_coarse`` is accepted and has no effect: the H-transform
    fits every valence band of the window.  Fewer coarse than fine conduction
    bands refuses; fewer than four guard bands above the fine window warns.
    """
    raw_v = str(params.get("number_val_bands_coarse", "") or "").strip()
    if raw_v:
        log.warning("number_val_bands_coarse has no effect: the H-transform always fits "
                    "every valence band of the GW window (a requirement of its f(H)); "
                    "number_val_bands_fine chooses the BSE window",
                    extra=message(id="number_val_bands_coarse_ignored",
                                  found=("number_val_bands_coarse", raw_v),
                                  fix="remove number_val_bands_coarse"))
    raw = str(params.get("number_cond_bands_coarse", "") or "").strip()
    if not raw:
        return None
    try:
        nc_co = int(raw)
    except ValueError:
        raise ValueError(f"deck key `number_cond_bands_coarse` takes an integer, "
                         f"got {raw!r}") from None
    if nc_co < int(n_cond):
        raise ValueError(
            f"GATE bse_window_outside_coarse: number_cond_bands_fine = {n_cond} "
            f"exceeds number_cond_bands_coarse = {nc_co}; the fine window is "
            f"interpolated from the coarse bands, so it cannot be wider.  fix: "
            f"raise number_cond_bands_coarse (4 or more above the fine window).")
    return nc_co


#: Deck values for ``w_head_densify``: ``srlr`` only (since 2026-10-22).  It
#: moves the whole long-range part of W (head and, in a slab, its G_z
#: channels) into a fitted model (:func:`_srlr_terms`); the old ``c1`` and
#: ``legacy`` refuse with one line (``runtime.renames.DECK_VALUES``).
W_HEAD_DENSIFY_MODES = ("srlr",)


def resolve_w_head_densify(mode, params=None) -> str:
    """The coarse→fine W interpolation model: always ``'srlr'``.

    The explicit argument, else the deck's ``w_head_densify``, may only say
    ``srlr``; an old value refuses with the renames table's line.
    """
    from runtime.renames import check_deck_value
    val = mode
    if val is None and params is not None:
        val = params.get("w_head_densify")
    if val is None:
        return "srlr"
    val = check_deck_value("gw", "w_head_densify", str(val)).strip().lower()
    if val not in W_HEAD_DENSIFY_MODES:
        raise ValueError(f"w_head_densify = {val!r}: srlr is the only model")
    return val


def build_w_head_channel(wfn, sym, meta, params, *, coarse_grid, fine_grid,
                         whead, ref_grid, input_file, restart_file, geometry,
                         mesh=None,
                         gamma_cell: str = "fine", log_fn=log.debug, static_sample=None):
    """The C1 head channel ``S_fine(q)`` for a coarse→fine W, end to end.

    ONE composer for BOTH shipping densification paths — the ``kgrid_fine``
    bundle densification (:func:`_interpolate_bse_data_to_grid`) and
    ``exciton_bands --w-coarse-grid``.  They differ only in which grid the
    reference head was measured on (``ref_grid``), and that difference is an
    argument rather than two code paths.

    Resolves ``S_cart`` (restart dataset, else a ``dipole.h5`` rebuild),
    evaluates the integrand's own cell average on ``ref_grid`` so the caller's
    ``whead`` can be checked against it, and hands the anchored per-q scalars
    back.  Everything it prints is meant to be read: the provenance ratio is
    the one number that says whether the head being re-attached describes the
    same screening the run solved with.

    Parameters
    ----------
    wfn, sym, meta : loader / symmetry table / system parameters
        ``meta.sys_dim`` selects the
        bulk-3D or slab-2D ``vcoul`` kernel and is REQUIRED — a Meta without it
        is refused, not assumed bulk (see the body); ``sym`` is read only by the
        ``dipole.h5`` fallback route for ``S_cart`` (a restart that carries
        ``S_cart_head`` never touches it).  Both densification call sites
        already hold all three from their htransform leg, which is also where
        the ``sys_dim`` stamp is put on.
    params : dict
        Deck keys.  ``head_minibz_average`` must match the GW run — it selects
        the Baldereschi-Tosatti analytic-sphere branch of the estimator.
    geometry : vcoul.CoulombGeometry
        The lattice (``blat·bvec`` rows and Ω) the fine q and ``S_fine`` are
        evaluated on, ``CoulombGeometry.from_wfn(wfn)``.  The caller builds it
        once and passes the same object's ``bvec`` to
        ``gw.head_densify.attach_head_channel``, so the head's q and its gauge
        phase sit on one lattice.
    coarse_grid, fine_grid, ref_grid : tuple[int, int, int]
    whead : float
        The head scalar the loader injects, Ry·bohr³, real.
    gamma_cell : {"fine", "coarse"}
        ``"coarse"`` is the control variant; see
        :func:`gw.head_densify.build_fine_head_scalars`.

    Returns
    -------
    numpy.ndarray, shape ``fine_grid``, float64
    """
    from gw import head_densify
    from gw.head_correction import resolve_head_S_cart
    from ffi import _services
    _services.ensure_on_path()

    params = params or {}

    # ── DIMENSIONALITY FIRST, before the S tensor and before the Γ-cell
    # integral: an unsupported/unstamped deck must hear that, not "your
    # dipole.h5 is missing".
    #
    # ``Meta`` has no ``sys_dim`` field — it is STAMPED on the two Metas the
    # tree builds, by ``gw.gw_jax.main`` and by
    # ``bandstructure.htransform.initialize_wfns`` (which is the one BOTH
    # shipping densification paths hold: the ``kgrid_fine`` bundle leg below
    # and ``bse.exciton_bands``' ``--w-coarse-grid`` leg).  Until 2026-08-17
    # this read ``getattr(meta, "sys_dim", None)`` into a guard that RETURNED
    # on ``None``, and htransform did not stamp: so the bulk-3D refusal could
    # not fire on either path, and a ``sys_dim = 2`` deck re-attached
    # ``8π/|q|²`` — the untruncated 3D pole — where the true 2D head goes as
    # ``8π·z_c/|q_∥|``.  That error has no fixed size: it GROWS as the fine
    # grid densifies, which is the one thing a densification is for.
    sys_dim = getattr(meta, "sys_dim", None)
    if sys_dim is None:
        raise ValueError(
            "the W Γ head: the Meta handed to "
            "bse.bse_densify.build_w_head_channel carries no ``sys_dim``, so "
            "gw.head_densify cannot safely select a bulk or slab kernel.  "
            "``Meta`` has no sys_dim field; it is "
            "stamped, by gw.gw_jax.main on the GW driver's Meta and by "
            "bandstructure.htransform.initialize_wfns on this caller's.  A "
            "Meta arriving here without it was built by a third site, and "
            "that site is the fix — do not default it to 3 here.")
    sd = head_densify._validated_sys_dim(sys_dim)

    if static_sample is None:
        S_cart, prov = resolve_head_S_cart(
            restart_file, input_file=input_file, wfn=wfn, sym=sym, meta=meta,
            params={**params, "_mesh": mesh}, print_fn=log_fn)
    else:
        S_cart, prov = static_sample.S_cart, static_sample.source
    if S_cart is None:
        raise ValueError(
            f"the W Γ head needs the S tensor and could not get "
            f"one: {prov}.  The Γ head is re-attached per fine q from the "
            f"integrand ⟨v/(1 − v qᵀSq)⟩, and without S there is no integrand "
            f"— only the coarse cell AVERAGE, which is the number the "
            f"trigonometric interpolant already mishandles.  Fix by rerunning "
            f"GW so the restart carries S_cart_head, or by putting the run's "
            f"dipole.h5 beside the deck.")

    geom = geometry
    analytic_sphere = bool(params.get("head_minibz_average", False))
    gamma_ref = head_densify.gamma_cell_head_scalar(
        geom, ref_grid, S_cart, sys_dim=sd,
        analytic_sphere=analytic_sphere)
    ratio = float(whead) / gamma_ref

    S_fine = head_densify.build_fine_head_scalars(
        geom, coarse_grid, fine_grid, S_cart,
        head_ref=float(whead), gamma_ref=gamma_ref, ref_grid=ref_grid,
        sys_dim=sd,
        analytic_sphere=analytic_sphere, gamma_cell=gamma_cell)

    # THE SUM RULE, reported on the deck.  The head channel's zone average is
    # a property of the material and the cell, and the grid-independent number
    # it converges to is (1/N_c)·⟨S⟩ over the COARSE cell — so the target has
    # to be expressed on the coarse cell even when the reference head was
    # measured on a different one (which is exactly the ``--w-coarse-grid``
    # case, where a natively fine restart is decimated).  Getting this wrong
    # does not change a single number that ships; it changes what the log
    # claims, which is worse, because a diagnostic nobody can trust is a
    # diagnostic nobody reads.
    cg = tuple(coarse_grid)
    gamma_coarse = (gamma_ref if tuple(ref_grid) == cg
                    else head_densify.gamma_cell_head_scalar(
                        geom, cg, S_cart, sys_dim=sd,
                        analytic_sphere=analytic_sphere))
    n_c = cg[0] * cg[1] * cg[2]
    target = float(whead) * (gamma_coarse / gamma_ref) / n_c
    weight = head_densify.coarse_gamma_cell_weights(
        head_densify.fine_q_cart(geom.bvec, fine_grid), cg, fine_grid,
        bvec=geom.bvec)
    zone = head_densify.head_channel_zone_average(S_fine)
    log_fn(
        f"[w-head] S_cart: {prov}; provenance ratio whead/⟨v/(1−vqSq)⟩ on "
        f"{tuple(ref_grid)} = {ratio:.6f} (1.0 means the restart's head and "
        f"this S are the same screening)")
    log_fn(
        f"[w-head] head channel re-attached at "
        f"{int(np.count_nonzero(S_fine))} fine q carrying total weight "
        f"{float(np.sum(weight)):.6f} (= N_f/N_c = "
        f"{(fine_grid[0]*fine_grid[1]*fine_grid[2])/n_c:.6f}; more points than "
        f"weight means boundary/common-cell sharing), of "
        f"{fine_grid[0]*fine_grid[1]*fine_grid[2]} fine q total")
    # A zero injected head (head_correction = off) re-attaches a zero channel;
    # the two ratios below are then undefined and are printed as such.
    scale = (f"×{S_fine[0, 0, 0]/float(whead):.3f}" if float(whead) else "×n/a")
    rule = (f"{100.0*abs(zone/target - 1.0):.1f}%" if target else "n/a, zero head")
    log_fn(
        f"[w-head] S(Γ_fine) = {S_fine[0, 0, 0]:.4f} vs injected "
        f"{float(whead):.4f} Ry·bohr³ ({scale} "
        f"for a {(fine_grid[0]*fine_grid[1]*fine_grid[2])/n_c:.0f}× finer "
        f"cell); SUM RULE: zone average {zone:.6f} vs the grid-independent "
        f"{target:.6f} ({rule} — a midpoint "
        f"quadrature error that shrinks under refinement, 0 when fine == "
        f"coarse) [gamma_cell={gamma_cell}]")
    if abs(ratio - 1.0) > 0.05:
        import warnings
        msg = (f"W Γ head: the injected head and the S tensor "
               f"disagree by {100*abs(ratio-1.0):.1f}% on {tuple(ref_grid)} "
               f"(whead={float(whead):.4f}, integrand={gamma_ref:.4f} "
               f"Ry·bohr³).  The re-attached head keeps the INJECTED scale, "
               f"so nothing silently changes magnitude, but its q-dependence "
               f"comes from an S that does not reproduce it — most often a "
               f"deck vhead/whead_0freq override pinned to an external value, "
               f"or a head_minibz_average / wcoul0_source that differs from "
               f"the GW run's.")
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        log.debug(f"[w-head] [WARN] {msg}")   # the warnings.warn above carries it
    return S_fine


def _srlr_terms(restart_file, wfn, sym, meta, params, *, coarse_grid,
                fine_grid, n_rmu, n_rmu_pad, mesh_xy, input_file, centroid_frac,
                lr_grid=None, log_fn=log.debug, downfolded: bool | None = None):
    """The long-range W terms of the srlr W interpolation, on the coarse and fine q.

    ``lr_grid``: the q grid the restart's W0_lr (and ``sym``) is on, default
    ``coarse_grid``.  ``exciton_bands --w-coarse-grid`` passes its native fine
    grid: the rows are unfolded there and decimated to the ``coarse_grid``
    sub-grid (every m-th q, as :func:`decimate_W_q_to_subgrid`), so the model
    is fitted on, and subtracted at, exactly the q the interpolant sees.

    W = J + F̃ᴴ D F̃ exactly at every coarse q (``gw.lr_channels``).  The
    densified W is

        X(q_c) = W(q_c) − w(|q_c|) LR_m(q_c)  (q_c ≠ 0),   X(0) = W(0) − LR(0),
        W(q_f) = T[X](q_f) + w(|q_f|) LR_m(q_f)  (q_f ≠ 0),  W(Γ) = T[X](0) + LR(0),

    with T the trigonometric densifier, LR_m = F̃_mᴴ [diag(1/v) − P_m]⁻¹ F̃_m the
    fitted model (``gw.lr_channels.fit_model``; v the split's own kernel at
    the coarse q, the fine grid's at the fine q) and LR(0)
    the exact coarse-Γ term (literal G = 0 has v = 0 there; the Γ head stays
    c1's).  Subtracting the MODEL, not the exact LR, keeps every coarse tile
    exact (on a mini-BZ-averaged 3D deck up to the coarse→fine change of the
    head's cell average); the model's own error only changes how smooth X is.

    The model's Bloch phase sits on ``centroid_frac``
    (:func:`w_tile_centroid_frac`, the points the tile is collocated on and
    the body embedding uses), not on the centroid file's rounded spelling.

    Returns ``(A_c, D_c, A_f, D_f)``: per coarse / fine q (flat fft order) the
    rows ``A (n_q, n_L, mu_carrier)`` and ``D (n_q, n_L, n_L)`` (window
    included) of the rank-n_L terms Aᴴ D A. A stays sharded over all ranks;
    only owned centroid blocks enter the unchanged host polynomial fit.
    """
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import CoulombGeometry, inscribed_radius, lr_channels
    from file_io.restart_bundle import read_downfold_provenance, read_lr_channels
    from gw import lr_channels as LC
    from gw.head_correction import resolve_head_S_cart

    from common.gpu_utils import device_budget_bytes
    device_budget_bytes()
    def _is_downfolded() -> bool:
        return bool(downfolded) or (read_downfold_provenance(restart_file) is not None)
    lr = read_lr_channels(restart_file, mesh=mesh_xy)
    if lr is None:
        if _is_downfolded():
            raise ValueError(
                f"GATE srlr_downfold: {restart_file} is a downfolded bundle with "
                f"no W0_lr group; want: transported W0_lr matching N_mu_S={n_rmu}; "
                "fix: ensure the parent GW bundle carries W0_lr (or pass w0_lr_file "
                "from gw.downfold_run.reconstruct_w0_lr_sidecar) and re-run "
                "gw.downfold_cli.")
        raise ValueError(
            f"GATE srlr_restart_channels: {restart_file} has no W0_lr group; "
            "want: the dressed long-range channels the static Dyson route "
            "persists beside W0 (gw.lr_channels); fix: rerun GW with this "
            "tree (a static-Dyson W0, e.g. compute_mode = cohsex); srlr is "
            "the only W interpolation.")
    t = lr["tables"]
    sys_dim = int(lr["sys_dim"])
    if sys_dim != int(meta.sys_dim):
        raise ValueError(f"srlr: W0_lr was written for sys_dim {sys_dim}, "
                         f"the deck says {int(meta.sys_dim)}")
    # A full-zone W0 (no unfold tables) has one W0_lr row per zone q, each its
    # own identity image; _unfold_lr_channels checks that and passes them on.
    if t is not None and not np.allclose(t.q_irr_frac, lr["q_frac"], atol=1e-10):
        raise ValueError("srlr: the W0_lr rows are not W0's q wedge")
    _, n_L, n_file = lr["Ft"].shape
    if int(lr["n_mu_logical"]) != n_rmu:
        if _is_downfolded():
            raise ValueError(
                f"GATE srlr_downfold: {restart_file} is a downfolded bundle whose "
                f"W0_lr carries {lr['n_mu_logical']} centroids, but the bundle has "
                f"N_mu_S={n_rmu}; fix: re-run gw.downfold_cli with W0_lr transport "
                "matching the child basis.")
        raise ValueError(f"srlr: W0_lr carries {lr['n_mu_logical']} centroids, the bundle {n_rmu}")
    c0 = int(lr["n_z"]) if sys_dim == 2 else 0
    bvec = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)

    lg = tuple(int(n) for n in (coarse_grid if lr_grid is None else lr_grid))
    cg = tuple(int(n) for n in coarse_grid)
    Ft, Pf, v_c, K_full, q_full = _unfold_lr_channels(
        lr, sym, coarse_grid=lg, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
        mesh_xy=mesh_xy)
    if lg != cg:
        if any(f % c for f, c in zip(lg, cg)):
            raise ValueError(f"srlr: the coarse grid {cg} is not a sub-grid of "
                             f"the restart's {lg}")
        sub = np.ravel_multi_index(tuple(np.meshgrid(
            *[np.arange(c) * (f // c) for f, c in zip(lg, cg)], indexing="ij")),
            lg).ravel()
        Ft, Pf, v_c, K_full, q_full = (a[sub] for a in (Ft, Pf, v_c, K_full, q_full))
    K0 = K_full[:, c0].copy()
    if sys_dim == 2:
        K0[:, 2] = 0.0
    qc = K0 @ bvec                                         # WS-representative q, Cartesian

    # ── the model ─────────────────────────────────────────────────────────
    q_ins = inscribed_radius(bvec, sys_dim)
    r_a, r_b = LC.WINDOW_INNER * q_ins, LC.WINDOW_OUTER * q_ins
    r_mu = np.asarray(centroid_frac, dtype=np.float64) @ (2.0 * np.pi * np.linalg.inv(bvec).T)
    S_cart, _prov = resolve_head_S_cart(
        restart_file, input_file=input_file, wfn=wfn, sym=sym, meta=meta,
        params={**params, "_mesh": mesh_xy}, print_fn=log_fn)
    if S_cart is None:
        raise ValueError(f"GATE srlr_head_tensor: no S tensor ({_prov}); the P "
                         "model's head anchor needs S_cart_head or dipole.h5.")
    from common.collectives import (agree_io_error, device_put_process_local,
                                    device_put_process_tiles, psum_replicate)
    from jax import shard_map
    carrier = int(Ft.shape[-1])
    r_mu_carrier = np.zeros((carrier, 3), dtype=np.float64)
    r_mu_carrier[:n_rmu] = r_mu
    gamma = int(np.argmin(np.linalg.norm(qc, axis=1)))
    D0 = LC.screened_lr(Pf[gamma][None], v_c[gamma][None])[0]
    local_models, local_gamma = {}, {}
    residual = np.zeros(2)
    error = None
    try:
        for shard in Ft.addressable_shards:
            mu = shard.index[-1]
            key = (mu.start or 0, mu.stop or carrier)
            local = np.asarray(shard.data)
            model, info = LC.fit_model(qc, local, Pf, r_mu=r_mu_carrier[slice(*key)],
                S_cart=S_cart, c0=c0, sys_dim=sys_dim, r_fit=r_b)
            sel = (np.linalg.norm(qc, axis=1) > 1e-9) & (np.linalg.norm(qc, axis=1) < r_b)
            norm2 = float(np.sum(np.abs(local[sel])**2))
            residual += (float(info['relres_F'])**2*norm2, norm2)
            local_models[key], local_gamma[key] = model, local[gamma].copy()
    except Exception as exc:
        error = exc
    agree_io_error(error, path=restart_file, stage='srlr.local_centroid_fit')
    residual = psum_replicate(residual, mesh_xy)
    if not np.all(np.isfinite(residual)):
        raise ValueError('srlr: nonfinite distributed form-factor fit residual')
    info['relres_F'] = float(np.sqrt(residual[0]/max(residual[1], 1e-300)))
    mu_sh = NamedSharding(mesh_xy, P(None, None, ('x', 'y')))
    rep = NamedSharding(mesh_xy, P())
    m0 = next(iter(local_models.values()))
    n_mon = int(m0["cF"].shape[0])
    # Stage compact polynomial coefficients once on device so both coarse and
    # fine terms() evaluate F_m(q) directly on GPU with zero (n, n_L, mu) H2D copy.
    cF_dev = device_put_process_tiles(
        (n_mon, n_L, carrier), mu_sh,
        lambda idx: local_models[(idx[-1].start or 0, idx[-1].stop or carrier)]["cF"].reshape(
            n_mon, n_L, (idx[-1].stop or carrier) - (idx[-1].start or 0)))
    rmu_dev = device_put_process_tiles(
        (carrier, 3), NamedSharding(mesh_xy, P(('x', 'y'), None)),
        lambda idx: local_models[(idx[0].start or 0, idx[0].stop or carrier)]["r_mu"])
    gam_dev = device_put_process_tiles(
        (n_L, carrier), NamedSharding(mesh_xy, P(None, ('x', 'y'))),
        lambda idx: local_gamma[(idx[-1].start or 0, idx[-1].stop or carrier)])

    def terms(qcs, v):
        n = len(qcs)
        D = np.zeros((n, n_L, n_L), np.complex128)
        qn = np.linalg.norm(qcs, axis=1)
        w = LC.window(qn, r_a, r_b)
        on = np.flatnonzero((w > 0.0) & (qn > 1e-9))
        g = np.flatnonzero(qn <= 1e-9)
        if on.size:
            D[on] = w[on, None, None]*LC.screened_lr(LC.model_P(m0, qcs[on]), v[on])
        D[g] = D0
        from lxkit import memory
        memory.admit('srlr model rows', (('owned centroid rows', memory.priced(
            0, 'placed long-range row array', spread=16*n*n_L*carrier,
            ranks=int(mesh_xy.size))),), memory.room(bucketed=False))
        has_on, has_g = bool(on.size), bool(g.size)
        A_on_d = device_put_process_local(
            LC._monomials(qcs[on, :m0["dim"]], m0["deg"], m0["r_fit"]) if has_on
            else np.zeros((0, n_mon), np.float64), rep)
        qc_on_d = device_put_process_local(
            qcs[on] if has_on else np.zeros((0, 3), np.float64), rep)
        on_d = device_put_process_local(on.astype(np.int32), rep)
        g_d = device_put_process_local(g.astype(np.int32), rep)

        A = _srlr_terms_kernel(mesh_xy, int(n), int(n_L), has_on, has_g)(
            cF_dev, rmu_dev, gam_dev, A_on_d, qc_on_d, on_d, g_d)
        return A, D, on.size

    A_c, D_c, n_on_c = terms(qc, v_c)
    fg = np.asarray(fine_grid, dtype=np.int64)
    q_fine = np.stack(np.meshgrid(*[np.arange(n) / n for n in fg],
                                  indexing="ij"), -1).reshape(-1, 3)
    # The fine q take the kernel V would carry on the fine grid: the point
    # v, or (3D mc_average_vcoul_body, W0_lr's ``head_kernel``) the head's
    # average over the FINE mini-BZ cell, as c1's per-fine-q head does.  At a
    # shared q ≠ 0 the tile then moves by that cell-average change only.
    head_fn = None
    if lr["head_kernel"] == "minibz_average":
        from vcoul import build_v_head_miniBZ_fn_3d
        omega = float(CoulombGeometry.from_wfn(wfn).cell_volume)
        vfn = build_v_head_miniBZ_fn_3d(tuple(fine_grid), bvec, omega)
        head_fn = lambda K: omega * vfn(K)                 # noqa: E731  (bare units)
    ch_f = lr_channels(q_fine, bvec=bvec, sys_dim=sys_dim, n_z=c0, head_fn=head_fn)
    Kf = q_fine + ch_f.gvec[:, c0]
    if sys_dim == 2:
        Kf[:, 2] = 0.0
    A_f, D_f, n_on_f = terms(Kf @ bvec, ch_f.v)
    n_c, n_f = len(qc), len(Kf)
    grid = lambda g: "x".join(str(int(n)) for n in g)      # noqa: E731
    for line in (
            f"W interpolation (srlr): coarse {grid(coarse_grid)} -> fine {grid(fine_grid)}",
            f"  long-range subspace G_L: {n_L} plane wave(s) per q"
            + (f" (G_z = -{c0}..{c0})" if sys_dim == 2 else " (G = 0)"),
            f"  fit on {info['n_fit']} coarse q: F~ degree {info['deg_F']} "
            f"(rel. residual {info['relres_F']:.4f}), P degree {info['deg_P']} in q^2, "
            f"direction-resolved to degree {'/'.join(str(d) for d in info['deg_P_dir'])} "
            f"(rel. residual {info['relres_P']:.4f})",
            "  P head q.S.q, fitted S diagonal "
            + " ".join(f"{s:.4f}" for s in np.diag(info["S_fit"]))
            + ", anchor " + " ".join(f"{s:.4f}" for s in np.diag(np.real(S_cart))[:info["S_fit"].shape[0]]),
            f"  window w(q): 1 below {r_a:.4f}, 0 above {r_b:.4f} bohr^-1 "
            f"(q_ins {q_ins:.4f})",
            f"  model used at {n_on_c} of {n_c} coarse q and {n_on_f} of {n_f} fine q, "
            f"Gamma exact; skipped (w = 0, interpolant only): {n_c - n_on_c - 1} "
            f"coarse q, {n_f - n_on_f - 1} fine q",
            f"  head kernel {lr['head_kernel']}; S anchor {_prov}"):
        log.debug(line)
    from common.log import block as _log_block
    log.info(
        f"coarse {grid(coarse_grid)} -> fine {grid(fine_grid)}; "
        f"n_L = {n_L} LR channel{'s' if n_L != 1 else ''}, "
        f"fit res F~ {info['relres_F']:.4f} / P {info['relres_P']:.4f}, "
        f"head {lr['head_kernel']}",
        extra=_log_block("detail", label="W densify (srlr)"),
    )
    return A_c, D_c, A_f, D_f


@lru_cache(maxsize=32)
def _srlr_terms_kernel(mesh_xy: Mesh, n: int, n_L: int, has_on: bool, has_g: bool):
    """Cached ``shard_map`` kernel for SR/LR long-range channel evaluation."""
    from jax import shard_map

    mu_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))

    def _eval_local(cF_l, rmu_l, gam_l, A_l, qc_l, on_l, g_l):
        out = jnp.zeros((n, n_L, rmu_l.shape[0]), dtype=jnp.complex128)
        if has_on:
            F_on = (jnp.einsum("qm,mlu->qlu", A_l, cF_l)
                    * jnp.exp(-1j * (qc_l @ rmu_l.T))[:, None, :])
            out = out.at[on_l].set(F_on)
        if has_g:
            out = out.at[g_l].set(gam_l[None])
        return out

    return jax.jit(
        shard_map(_eval_local, mesh=mesh_xy,
                  in_specs=(P(None, None, ('x', 'y')), P(('x', 'y'), None),
                            P(None, ('x', 'y')), P(), P(), P(), P()),
                  out_specs=P(None, None, ('x', 'y')), check_vma=False),
        out_shardings=mu_sh)


class _HashableUnfoldSpec:
    """Content-hashed wrapper for ``(sym, tp)`` host tables so LR unfold caches cleanly."""
    __slots__ = ("sym", "tp", "_key", "_hash")

    def __init__(self, sym, tp):
        self.sym = sym
        self.tp = tp
        parts = []
        for label, val in (
            ("sym_idx_q", getattr(tp, "sym_idx_q", None)),
            ("irr_idx_q", getattr(tp, "irr_idx_q", None)),
            ("sym_perm", getattr(tp, "sym_perm", None)),
            ("L_table", getattr(tp, "L_table", None)),
            ("q_irr_frac", getattr(tp, "q_irr_frac", None)),
            ("kvecs_asints", getattr(sym, "kvecs_asints", None)),
            ("q_irr_kgrid_int", getattr(sym, "q_irr_kgrid_int", None)),
            ("sym_irr_idx_q", getattr(sym, "irr_idx_q", None)),
            ("sym_mats_k", getattr(sym, "sym_mats_k", None)),
            ("sym_matrices", getattr(sym, "sym_matrices", None)),
            ("translations", getattr(sym, "translations", None)),
        ):
            if val is None:
                parts.append((label, None))
            else:
                arr = np.ascontiguousarray(val)
                digest = hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest()
                parts.append((label, arr.shape, str(arr.dtype), digest))
        self._key = tuple(parts)
        self._hash = hash(self._key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, _HashableUnfoldSpec) and self._key == other._key


@lru_cache(maxsize=16)
def _build_unfold_lr_channels_kernel(
    mesh_xy: Mesh,
    coarse_grid: tuple[int, int, int],
    n_qi: int,
    carrier: int,
    spec: _HashableUnfoldSpec,
):
    """Cached ``lax.scan`` LR-channel unfold kernel (O(1) compile size independent of ``n_L``)."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import unfold_isdf_one_leg

    mu3 = NamedSharding(mesh_xy, P(None, None, ("x", "y")))
    col_sh = NamedSharding(mesh_xy, P(None, "x"))
    sym, tp = spec.sym, spec.tp
    zero_gvec = np.zeros((int(n_qi), 3), dtype=np.int32)

    @partial(jax.jit, out_shardings=mu3)
    def _unfold_all_channels(ft_in, g_tau_phase):
        ft_l = jnp.swapaxes(ft_in, 0, 1)  # (n_L, n_qi, carrier)

        def _one_channel(_, ft_a):
            row = unfold_isdf_one_leg(
                jax.lax.with_sharding_constraint(ft_a, col_sh),
                source_gvec_components=zero_gvec,
                sym=sym, sym_idx=tp.sym_idx_q, sym_perm=tp.sym_perm,
                L_table=tp.L_table, q_irr_frac=tp.q_irr_frac,
                kgrid=coarse_grid, mesh_xy=mesh_xy,
                component_action="scalar",
            )
            return None, row

        _, unfolded_l = jax.lax.scan(_one_channel, None, ft_l)
        return jnp.swapaxes(unfolded_l, 0, 1) * g_tau_phase[:, :, None]

    return _unfold_all_channels



def _unfold_lr_channels(lr, sym, *, coarse_grid, n_rmu, n_rmu_pad, mesh_xy):
    """W0_lr's F̃ and P from the q wedge onto the full coarse zone (flat fft order).

    Each channel row is one ζ-like leg (``symmetry_maps.unfold_isdf_one_leg``
    with the channel's G); P_ab → c_a c_b* P_ab with the same τ phases,
    conjugated on antiunitary rows; slab channels are reordered by the target
    G_z.  Returns ``Ft (n_q, n_L, n_rmu_pad)``, ``P (n_q, n_L, n_L)``, the
    split's kernel ``v (n_q, n_L)`` (a function of |K|), the target channel
    momenta ``K (n_q, n_L, 3)`` and ``q_full (n_q, 3)``, both crystal.

    A W0 stored on the full zone (``tables`` None: a q grid the WFN's symmetry
    does not reduce) has one row per zone q.  Its unfold is the identity: each
    row is its own image, F̃, P, v and K = q + G pass through unchanged (no τ
    phase, no conjugation).  The rows must be the whole coarse zone in flat fft
    order (GATE ``srlr_wedge_tables``).
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import bgw_integer_q_to_fractional, tau_phase_row
    from common.collectives import device_put_process_local

    t = lr["tables"]
    sys_dim = int(lr["sys_dim"])
    c0 = int(lr["n_z"]) if sys_dim == 2 else 0
    n_qi, n_L, _ = lr["Ft"].shape
    grid = np.asarray(coarse_grid, dtype=np.int64)
    carrier = int(lr["Ft"].shape[-1])
    mu3 = NamedSharding(mesh_xy, P(None, None, ("x", "y")))
    if t is None:
        # Full-zone W0: identity tables, the rows are already the zone.
        Ft, q_src, tp = lr["Ft"], np.asarray(lr["q_frac"], dtype=np.float64), None
        nq = int(n_qi)
    else:
        tp = t.padded(carrier)
        ft_arr = lr["Ft"]
        ft_dev = (ft_arr if isinstance(ft_arr, jax.Array)
                  else device_put_process_local(ft_arr, mu3))
        gvecs_all = np.asarray(lr["gvec"], dtype=np.int32)
        S_all_u = np.asarray(sym.sym_mats_k, dtype=np.int64)
        n_sp_u = int(np.asarray(sym.sym_matrices).shape[0])
        tau_u = np.asarray(sym.translations, dtype=np.float64)
        idx_u = np.asarray(sym.irr_idx_q, dtype=np.int32)
        rows_u = np.asarray(tp.sym_idx_q, dtype=np.int32)
        nq_u = int(idx_u.shape[0])
        s_sp_u = rows_u % n_sp_u
        tau_rows_u = tau_u[s_sp_u]
        has_tau_u = np.any(np.abs(tau_rows_u) > 1e-12, axis=1)
        g_tau_phase = np.ones((nq_u, n_L), dtype=np.complex128)
        if np.any(has_tau_u):
            G_parent = gvecs_all[idx_u[has_tau_u]].astype(np.float64)
            S_sub = S_all_u[s_sp_u[has_tau_u]].astype(np.float64)
            rot_G = np.einsum("qij,qaj->qai", S_sub, G_parent)
            ph = np.exp(-1j * np.einsum("qai,qi->qa", rot_G, tau_rows_u[has_tau_u]))
            trs_sub = rows_u[has_tau_u] >= n_sp_u
            g_tau_phase[has_tau_u] = np.where(trs_sub[:, None], np.conj(ph), ph)
        g_tau_dev = device_put_process_local(g_tau_phase, NamedSharding(mesh_xy, P()))
        unfold_fn = _build_unfold_lr_channels_kernel(
            mesh_xy, tuple(int(x) for x in coarse_grid), int(n_qi), int(carrier),
            _HashableUnfoldSpec(sym, tp),
        )
        Ft = unfold_fn(ft_dev, g_tau_dev)                                   # (nq, n_L, μ_pad)
        nq = Ft.shape[0]
        q_src = tp.q_irr_frac

    # The same star rows the one-leg unfold used: each target channel's
    # momentum, its τ phase c_a (P transforms as c_a c_b* P, conjugated on
    # antiunitary rows), and the channel order (slab: by G_z).
    q_int = np.asarray(sym.kvecs_asints, dtype=np.int64)
    fft_int = np.stack(np.meshgrid(*[np.arange(n) for n in grid],
                                   indexing="ij"), -1).reshape(-1, 3)
    if q_int.shape != fft_int.shape or not np.array_equal(np.mod(q_int, grid), fft_int):
        raise ValueError(
            "GATE srlr_q_order: SymMaps' q rows are not the bundle's flat fft "
            "order; the unfolded rows would land on other q.")
    q_full = bgw_integer_q_to_fractional(q_int, grid)
    if tp is None:
        dq = q_src - q_full if q_src.shape == q_full.shape else None
        if dq is None or not np.allclose(dq - np.round(dq), 0.0, atol=1e-10):
            raise ValueError(
                f"GATE srlr_wedge_tables: W0 is stored on the full zone but "
                f"W0_lr carries {q_src.shape[0]} rows that are not the "
                f"{q_full.shape[0]} coarse q in flat fft order; want: one row "
                f"per zone q (an unreduced q grid) or restart_q_storage = ibz; "
                f"why: without unfold tables a row can only stand for its own "
                f"q; fix: rerun GW with restart_q_storage = ibz.")
        idx, rows = np.arange(nq), None
    else:
        S_all = np.asarray(sym.sym_mats_k, dtype=np.int64)
        n_sp = int(np.asarray(sym.sym_matrices).shape[0])
        tau = np.asarray(sym.translations, dtype=np.float64)
        idx, rows = np.asarray(tp.irr_idx_q), np.asarray(tp.sym_idx_q)
    Pf = np.empty((nq, n_L, n_L), np.complex128)
    vf = np.empty((nq, n_L))
    K_full = np.empty((nq, n_L, 3))
    orders = np.empty((nq, n_L), dtype=np.int32)
    for iq in range(nq):
        p = int(idx[iq])
        Kp = np.asarray(q_src[p], dtype=np.float64) + lr["gvec"][p]
        if rows is None:                                   # identity image
            Pq, Kt = np.asarray(lr["P"][p]), Kp
        else:
            s = int(rows[iq])
            ph = tau_phase_row(S_all[s % n_sp], tau[s % n_sp], Kp)
            c = np.ones(n_L, np.complex128) if ph is None else ph
            Pq = c[:, None] * lr["P"][p] * np.conj(c)[None, :]
            if s >= n_sp:
                Pq = np.conj(Pq)
            Kt = (S_all[s] @ Kp.T).T
        order = np.argsort(Kt[:, 2], kind="stable") if sys_dim == 2 else np.arange(1)
        if sys_dim == 2 and not np.allclose(Kt[order, 2], np.arange(-c0, c0 + 1)):
            raise ValueError(
                f"GATE srlr_channel_relabel: q {iq} maps the G_z channels to "
                f"{Kt[order, 2].tolist()}; want the set -n_z..n_z.")
        orders[iq], Pf[iq], K_full[iq] = order, Pq[np.ix_(order, order)], Kt[order]
        vf[iq] = np.asarray(lr["v"][p])[order]
    Ft = _sjit(_reorder_lr_op, mu3)(Ft, device_put_process_local(orders, NamedSharding(mesh_xy, P())))
    return Ft, Pf, vf, K_full, q_full


_unfold_lr_channels.cache_info = _build_unfold_lr_channels_kernel.cache_info
_unfold_lr_channels.cache_clear = _build_unfold_lr_channels_kernel.cache_clear


def _lr_row_faces(A, n_mu: int, mesh_xy, *, room_bytes: int | None = None):
    """Convert all-rank centroid carrier ``A (n_q, n_L, mu_carrier)`` to the ``('x', 'y')`` faces."""
    if not isinstance(A, jax.Array):
        raise ValueError("long-range rows must remain a distributed device array")
    if int(A.shape[-1]) < n_mu:
        raise ValueError("long-range row carrier is shorter than the W face")
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from lxkit import memory
    room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)

    def face(axis):
        key = (mesh_xy, axis, n_mu, A.shape, A.dtype, A.sharding)
        hit = _LR_CONVERT_CACHE.get(key)
        if hit is None:
            @partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P(None, None, axis)))
            def convert(a):
                return a[..., :n_mu]
            executable = convert.lower(A).compile()
            needed = -agreed_chunk(-compiled_new_bytes(executable))
            _LR_CONVERT_CACHE[key] = (executable, needed)
        else:
            executable, needed = hit
        memory.admit(f"srlr rows on {axis} face", (("centroid face", memory.priced(
            0, "compiled long-range row conversion", spread=needed * int(mesh_xy.size),
            ranks=int(mesh_xy.size))),), room)
        return executable(A)

    return face("x"), face("y")


def _add_rank_lr(W_q, A, D, mesh_xy, sign):
    """``W_q[μ,ν,q] += sign · Σ_ab conj(A[q,a,μ]) D[q,a,b] A[q,b,ν]`` in W's layout, in place."""
    from common.collectives import device_put_process_local
    from runtime import tiles
    from common.gpu_utils import device_budget_bytes
    device_budget_bytes()
    a_x, a_y = _lr_row_faces(A, int(W_q.shape[0]), mesh_xy)
    rep = NamedSharding(mesh_xy, P())
    d = device_put_process_local(D, rep)
    sign_dev = device_put_process_local(np.asarray(sign, dtype=np.float64), rep)
    return _add_rank_lr_fn(mesh_xy, int(tiles.TILE_BYTES))(W_q, a_x, a_y, d, sign_dev)


def _add_rank_lr_to_r(
    W_R,
    A,
    D,
    mesh_xy,
    sign,
    *,
    real_output: bool | None = None,
    return_imag_stats: bool = False,
):
    """``W_R[μ,ν,R] += sign · IFFT_ortho(Σ_ab conj(A[q,a,μ]) D[q,a,b] A[q,b,ν])``, in place.

    Donates ``W_R`` and updates it in bounded ``(μ, ν)`` tiles via the local k-minor
    O(N_k log N_k) IFFT, eliminating the full-fine-grid ``FFT(W_SR) -> IFFT(W_q)``
    round-trip and halving peak fine-W HBM for all arbitrary non-commensurate grids.
    """
    from common.collectives import device_put_process_local
    from runtime import tiles
    from common.gpu_utils import device_budget_bytes
    device_budget_bytes()
    fine_grid = tuple(int(n) for n in W_R.shape[2:])
    use_real = (not jnp.iscomplexobj(W_R)) if real_output is None else bool(real_output)
    a_x, a_y = _lr_row_faces(A, int(W_R.shape[0]), mesh_xy)
    rep = NamedSharding(mesh_xy, P())
    d = device_put_process_local(D, rep)
    sign_dev = device_put_process_local(np.asarray(sign, dtype=np.float64), rep)
    return _add_rank_lr_r_fn(
        mesh_xy, fine_grid, int(tiles.TILE_BYTES),
        real_output=use_real, return_imag_stats=bool(return_imag_stats),
    )(W_R, a_x, a_y, d, sign_dev)


def _add_gamma_head_to_r(
    W_R,
    g0_X,
    g0_Y,
    S_gamma: float,
    cell_volume: float,
    mesh_xy,
    *,
    real_output: bool | None = None,
    return_imag_stats: bool = False,
):
    """Add the Γ-only rank-1 head ``(S_gamma / (Ω √N_k)) conj(g0_X) g0_Y`` directly in R-space."""
    S_val = float(S_gamma)
    if S_val == 0.0:
        return (W_R, None) if return_imag_stats else W_R
    from common.collectives import device_put_process_local
    nk = math.prod(int(n) for n in W_R.shape[2:])
    scale_r = S_val / (float(cell_volume) * math.sqrt(nk))
    use_real = (not jnp.iscomplexobj(W_R)) if real_output is None else bool(real_output)
    rep = NamedSharding(mesh_xy, P())
    return _add_gamma_head_to_r_fn(
        mesh_xy, real_output=use_real, return_imag_stats=bool(return_imag_stats),
    )(W_R, g0_X, g0_Y, device_put_process_local(np.asarray(scale_r, dtype=np.float64), rep))


@lru_cache(maxsize=8)
def _stack_imag_stats_fn(mesh_xy: Mesh, with_gh: bool):
    """Pack replicated ``(max|Im|, max|Re|)`` stat pairs into one array for a single D2H gather."""
    rep = NamedSharding(mesh_xy, P())
    if with_gh:
        @partial(jax.jit, out_shardings=rep)
        def _stack3(a, b, c):
            return jnp.stack((a, b, c), axis=0)
        return _stack3

    @partial(jax.jit, out_shardings=rep)
    def _stack2(a, b):
        return jnp.stack((a, b), axis=0)
    return _stack2


def densify_w_srlr(
    W_coarse,
    A_c, D_c,
    A_f, D_f,
    *,
    mesh_xy: Mesh,
    w_spec: P,
    fine_grid: tuple[int, int, int],
    embedding: dict | None,
    output: str = "R",
    gamma_head: tuple | None = None,
    real_output: bool = False,
):
    """SR/LR coarse→fine W densification in R-space (``output='R'``) or q-space (``output='k'``).

    For ``output='R'`` computes
    ``W_R_fine = W^SR_R_fine + IFFT_ortho(w(|q_fi|) W^LR_q_fi) + const Γ head``
    directly in R-space with zero full-fine-grid ``FFT -> IFFT`` round-trip and 50% lower
    peak fine-W HBM, for ALL arbitrary non-commensurate grids (e.g. 3×3 → 5×5, 5×5 → 8×8).
    When ``real_output=True`` (``output='R'`` only), allocates ``W_R_fine`` directly in
    ``float64`` (cutting HBM in half from birth) while verifying per-tile
    ``max|Im| / max|Re| < 1e-10``; falls back cleanly to ``complex128`` if a non-real
    ``W_R`` is encountered.
    """
    if output not in ("R", "k"):
        raise ValueError(f"densify_w_srlr: output must be 'R' or 'k', got {output!r}")
    if real_output and output != "R":
        raise ValueError("densify_w_srlr: real_output=True requires output='R'")
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    W_sr_c = _add_rank_lr(W_coarse, A_c, D_c, mesh_xy, -1.0)
    if output == "R" and real_output:
        from common.collectives import gather_to_host
        from runtime import tiles
        fg = tuple(int(s) for s in fine_grid)
        emb_wrap = None if embedding is None else _HashableEmbedding(embedding)
        densifier_r = _build_w_densifier(
            mesh_xy, w_spec, fg, "R", int(tiles.TILE_BYTES), emb_wrap,
            real_output=True, return_imag_stats=True)
        W_fine, sr_stats = densify_w(W_sr_c, mesh_xy=mesh_xy, densifier=densifier_r)
        W_fine, lr_stats = _add_rank_lr_to_r(
            W_fine, A_f, D_f, mesh_xy, 1.0, real_output=True, return_imag_stats=True)
        gh_stats = None
        if gamma_head is not None:
            g0_X, g0_Y, S_gamma, cell_volume = gamma_head
            W_fine, gh_stats = _add_gamma_head_to_r(
                W_fine, g0_X, g0_Y, S_gamma, cell_volume, mesh_xy,
                real_output=True, return_imag_stats=True)
        if gh_stats is not None:
            stats_h = np.asarray(gather_to_host(
                _stack_imag_stats_fn(mesh_xy, True)(sr_stats, lr_stats, gh_stats)))
            im_sr, re_sr = float(stats_h[0, 0]), float(stats_h[0, 1])
            im_lr, re_lr = float(stats_h[1, 0]), float(stats_h[1, 1])
            im_gh, re_gh = float(stats_h[2, 0]), float(stats_h[2, 1])
        else:
            stats_h = np.asarray(gather_to_host(
                _stack_imag_stats_fn(mesh_xy, False)(sr_stats, lr_stats)))
            im_sr, re_sr = float(stats_h[0, 0]), float(stats_h[0, 1])
            im_lr, re_lr = float(stats_h[1, 0]), float(stats_h[1, 1])
            im_gh, re_gh = 0.0, 0.0
        im_tot = im_sr + im_lr + im_gh
        re_scale = max(re_sr, re_lr, re_gh)
        non_real = (
            (not np.isfinite(im_tot))
            or (not np.isfinite(re_scale))
            or (im_tot > 0.0 and (re_scale == 0.0 or im_tot >= _REAL_W_R_DENSIFY_TOL * re_scale))
        )
        if non_real:
            ratio = (im_tot / re_scale) if (np.isfinite(re_scale) and re_scale > 0.0) else float("inf")
            log.warning(
                "densify_w_srlr(real_output=True): non-real W_R detected "
                "(max|Im|/max|Re|=%.3e >= %.1e); falling back to complex128",
                ratio, _REAL_W_R_DENSIFY_TOL,
                extra=message(
                    id="bse_densify_w_r_non_real_fallback",
                    found=("max|Im(W_R)| / max|Re(W_R)|", f"{ratio:.3e}"),
                    needs=f"< {_REAL_W_R_DENSIFY_TOL:.1e}",
                    lines=("falling back to complex128 R-space W densification",)),
            )
            if isinstance(W_fine, jax.Array) and not W_fine.is_deleted():
                W_fine.delete()
            del W_fine
            densifier_c = make_w_densifier(
                mesh_xy, w_spec, fine_grid, output="R", embedding=embedding, real_output=False)
            W_fine = densify_w(W_sr_c, mesh_xy=mesh_xy, densifier=densifier_c)
            del W_sr_c
            W_fine = _add_rank_lr_to_r(W_fine, A_f, D_f, mesh_xy, 1.0, real_output=False)
            if gamma_head is not None:
                g0_X, g0_Y, S_gamma, cell_volume = gamma_head
                W_fine = _add_gamma_head_to_r(
                    W_fine, g0_X, g0_Y, S_gamma, cell_volume, mesh_xy, real_output=False)
            return W_fine
        del W_sr_c
        return W_fine

    densifier = make_w_densifier(
        mesh_xy, w_spec, fine_grid, output=output, embedding=embedding, real_output=False)
    W_fine = densify_w(W_sr_c, mesh_xy=mesh_xy, densifier=densifier)
    del W_sr_c
    if output == "R":
        W_fine = _add_rank_lr_to_r(W_fine, A_f, D_f, mesh_xy, 1.0, real_output=False)
        if gamma_head is not None:
            g0_X, g0_Y, S_gamma, cell_volume = gamma_head
            W_fine = _add_gamma_head_to_r(
                W_fine, g0_X, g0_Y, S_gamma, cell_volume, mesh_xy, real_output=False)
        return W_fine
    W_fine = _add_rank_lr(W_fine, A_f, D_f, mesh_xy, 1.0)
    if gamma_head is not None:
        g0_X, g0_Y, S_gamma, cell_volume, centroid_frac, bvec = gamma_head
        S_grid = np.zeros(tuple(int(n) for n in fine_grid), dtype=np.float64)
        S_grid.flat[0] = float(S_gamma)
        from gw.head_densify import attach_head_channel
        W_fine = attach_head_channel(
            W_fine, g0_X, g0_Y, S_grid, cell_volume,
            centroid_frac=centroid_frac, bvec=bvec)
    return W_fine


#: Bound of the operator identity in :func:`densified_dipoles`.  At a fine q
#: that is also a coarse k the interpolated operator is ``U^† C^T O C^* U``
#: exactly — the lattice image's FFT round trip and nothing else — so a
#: deviation above round-off is bookkeeping (a conjugation, a band order),
#: never a fit error, and the bound does not scale with the deck.
DENSIFIED_DIPOLE_ONGRID_RTOL = 1.0e-8

#: Floor of the state identity: at a coarse k the fine window states span
#: the coarse states the fH's energy order puts at the window's positions,
#: ``σ(C_k^* U_q) = 1`` on those rows, up to the fit's projection defect
#: ``max|C Cᴴ − I|`` (the measured margin is 10x that defect, plus this floor).
DENSIFIED_DIPOLE_STATE_FLOOR = 1.0e-8

#: Two coarse energies closer than this (Ry) are one degenerate level when
#: the on-grid identity reads which coarse states a window edge holds.
DENSIFIED_DIPOLE_DEGEN_RY = 1.0e-6

#: Component names of the four lattice images :func:`densified_dipoles` builds.
_DIPOLE_IMAGES = ("v_x", "v_y", "v_z", "f(H)")

#: Pair rules for same-occupation (vv', cc') pairs of the window position
#: operator, and the exact-degeneracy floor (Ry): the rule and the floor of
#: ``tdagw.td_system.position_from_velocity`` (pinned by a CPU test).
DENSIFIED_POSITION_PAIR_RULES = ("mask", "cut", "cv")
DENSIFIED_POSITION_EXACT_DEGENERACY_RY = 1.0e-12
#: q points per host block of the fine-state position rotation.
_POSITION_Q_CHUNK = 64
#: Appended to the route label when the dipoles are the exact r of the fine
#: QP states (the label is what eigenvectors.h5 / Haydock outputs record).
DENSIFIED_POSITION_FORM = "exact r in the fine QP states (DFT eigenbasis of their f(H) block, v1)"


def _position_from_velocity_rule(v, e, n_val, *, rule, gap_ry):
    r"""``r_nm = v_nm / (i (E_n − E_m))`` over every window pair, one pair rule.

    ``v`` (3, nq, nb, nb) is ``⟨n|v̂|m⟩`` between eigenstates of the
    velocity's own Hamiltonian with energies ``e`` (nq, nb), valence rows
    first.  The diagonal and exact degeneracies (|ΔE| below
    :data:`DENSIFIED_POSITION_EXACT_DEGENERACY_RY`) carry no position; c↔v
    pairs are kept as they are; same-occupation pairs follow ``rule``:
    ``mask`` multiplies by ``1 − exp(−ΔE²/(2 gap²))``, ``cut`` zeroes
    ``|ΔE| < gap``, ``cv`` zeroes them all.  Both v and r are Hermitized.
    This is ``tdagw.td_system.position_from_velocity``'s rule without its
    gates and receipt (the callers gate).
    """
    v = np.asarray(v, dtype=np.complex128)
    e = np.asarray(e, dtype=np.float64)
    nb = int(e.shape[-1])
    v = 0.5 * (v + np.conj(np.swapaxes(v, -1, -2)))
    de = e[:, :, None] - e[:, None, :]                       # E_n - E_m
    occ = np.arange(nb) < int(n_val)
    cv = occ[:, None] != occ[None, :]
    off = ~np.eye(nb, dtype=bool)
    same = off & ~cv
    exact = np.abs(de) < DENSIFIED_POSITION_EXACT_DEGENERACY_RY
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((off[None] & ~exact)[None], v / (1j * de[None]), 0.0)
    if rule == "mask":
        r = r * np.where(same[None], -np.expm1(-de ** 2 / (2.0 * gap_ry ** 2)),
                         1.0)[None]
    elif rule == "cut":
        r = np.where((same[None] & (np.abs(de) < gap_ry))[None], 0.0, r)
    else:
        r = np.where(same[None, None], 0.0, r)
    r[:, :, np.arange(nb), np.arange(nb)] = 0.0
    return 0.5 * (r + np.conj(np.swapaxes(r, -1, -2)))


@jax.jit
def _batched_herm_eigh(f_win):
    """Batched Hermitian eigendecomposition over the leading q axis via ``distrib_la.eigh_local``."""
    from distrib_la import eigh_local
    fq = 0.5 * (f_win + jnp.conj(jnp.swapaxes(f_win, -1, -2)))
    return jax.vmap(eigh_local)(fq)


@partial(jax.jit, static_argnames=("n_val", "rule"))
def _position_finish_jit(v_win, w, eps, *, n_val: int, rule: str, gap_ry):
    """Batched GPU rotation + position rule in the DFT eigenbasis of ``f_win``."""
    nb = int(eps.shape[-1])
    order = jnp.argsort(eps, axis=1, stable=True)
    eps_s = jnp.take_along_axis(eps, order, axis=1)
    w_s = jnp.take_along_axis(w, order[:, None, :], axis=2)
    vp = jnp.einsum("qim,aqij,qjn->aqmn", jnp.conj(w_s), v_win, w_s)
    vp = 0.5 * (vp + jnp.conj(jnp.swapaxes(vp, -1, -2)))
    de = eps_s[:, :, None] - eps_s[:, None, :]
    idx = jnp.arange(nb)
    occ = idx < n_val
    cv = occ[:, None] != occ[None, :]
    off = idx[:, None] != idx[None, :]
    same = off & ~cv
    exact = jnp.abs(de) < DENSIFIED_POSITION_EXACT_DEGENERACY_RY
    valid = off[None] & ~exact
    safe_de = jnp.where(valid, de, 1.0)
    rp = jnp.where(valid[None], vp / (1j * safe_de[None]), 0.0)
    if rule == "mask":
        rp = rp * jnp.where(same[None], -jnp.expm1(-de ** 2 / (2.0 * gap_ry ** 2)), 1.0)[None]
    elif rule == "cut":
        rp = jnp.where((same[None] & (jnp.abs(de) < gap_ry))[None], 0.0, rp)
    else:
        rp = jnp.where(same[None, None], 0.0, rp)
    rp = jnp.where(off[None, None], rp, 0.0)
    rp = 0.5 * (rp + jnp.conj(jnp.swapaxes(rp, -1, -2)))
    cv_eig_sum = jnp.sum(jnp.abs(rp[:, :, n_val:, :n_val]) ** 2)
    r_win = jnp.einsum("qim,aqmn,qjn->aqij", w_s, rp, jnp.conj(w_s))
    offblock = jnp.maximum(
        jnp.linalg.norm(w_s[:, :n_val, n_val:], axis=(1, 2)),
        jnp.linalg.norm(w_s[:, n_val:, :n_val], axis=(1, 2)),
    )
    return r_win, eps_s, offblock, cv_eig_sum


@jax.jit
def _unweight_velocity_jit(o_win, u, inv_g):
    """Batched GPU ``G^{-1} o_win G^{-1}`` with ``G^{-1} = u diag(inv_g) u^H``."""
    g_inv = jnp.einsum("qij,qj,qkj->qik", u, inv_g, jnp.conj(u))
    return jnp.einsum("qij,aqjk,qkl->aqil", g_inv, o_win, g_inv)


def _position_in_fine_states(v_win, f_win, n_val, newton, *, rule, gap_ry,
                             chunk=_POSITION_Q_CHUNK,
                             newton_on_device: bool = False):
    r"""⟨ĩ|r̂|j̃⟩ in fine states that are NOT eigenstates of the velocity's H.

    With ``eqp_corrections`` the fine states |ĩ⟩ diagonalize the interpolated QP
    ``f(H)``; the velocity's own (DFT) ``f(H)`` block ``f_win`` is then not
    diagonal in them.  Per q: ``f_win = W diag(φ) Wᴴ``, ``ε = f⁻¹(φ)``
    (``newton``), ``v' = Wᴴ v W``, ``r' = v'/(i Δε)`` with the pair rule
    (:func:`_position_from_velocity_rule`), ``r = W r' Wᴴ``.  Exact for
    the c↔v pairs when W does not mix the window's valence and conduction
    rows; ``offblock`` measures that mixing.

    Runs batched ``distrib_la.eigh_local`` + einsum on the process-local
    device rather than a single-threaded host LAPACK loop.  When
    ``newton_on_device=True``, ``newton(phi_dev)`` runs directly on the device
    ``phi`` array and returns device ``eps_dev`` without host round-trips.

    Returns ``(r_win (3, nq, nb, nb), eps (nq, nb) Ry, offblock (nq,),
    cv_eig_sum)``, the last the Σ|v'_cv/Δε|² of the eigenbasis (the window
    sum the rotation must preserve).
    """
    nq, nb = int(f_win.shape[0]), int(f_win.shape[-1])
    if nq == 0:
        return (np.empty((3, 0, nb, nb), np.complex128),
                np.empty((0, nb), np.float64),
                np.zeros(0, np.float64), 0.0)
    dev = jax.local_devices()[0]
    from runtime import tiles
    per_q = max(1, 16 * 8 * nb * nb)
    q_step = max(int(chunk), tiles.tile_units(per_q, nq, floor=1))

    def _invert_phi(phi_dev):
        if newton_on_device:
            return jnp.asarray(newton(phi_dev), dtype=jnp.float64)
        eps_val = newton(np.asarray(phi_dev, dtype=np.float64))
        if isinstance(eps_val, jax.Array):
            return eps_val.astype(jnp.float64)
        return jnp.asarray(np.asarray(eps_val, dtype=np.float64), device=dev)

    if q_step >= nq:
        f_dev = (f_win.astype(jnp.complex128) if isinstance(f_win, jax.Array)
                 else jnp.asarray(np.asarray(f_win, dtype=np.complex128), device=dev))
        v_dev = (v_win.astype(jnp.complex128) if isinstance(v_win, jax.Array)
                 else jnp.asarray(np.asarray(v_win, dtype=np.complex128), device=dev))
        phi, w = _batched_herm_eigh(f_dev)
        eps_dev = _invert_phi(phi)
        r_dev, eps_s, off_dev, cv_sum = _position_finish_jit(
            v_dev, w, eps_dev, n_val=int(n_val), rule=str(rule),
            gap_ry=jnp.asarray(float(gap_ry), dtype=jnp.float64, device=dev))
        r_h, eps_h, off_h, cv_h = jax.device_get((r_dev, eps_s, off_dev, cv_sum))
        return (np.asarray(r_h, dtype=np.complex128),
                np.asarray(eps_h, dtype=np.float64),
                np.asarray(off_h, dtype=np.float64),
                float(cv_h))
    r_win = np.empty((3, nq, nb, nb), np.complex128)
    eps_all = np.empty((nq, nb), np.float64)
    offblock = np.zeros(nq, np.float64)
    cv_eig_sum = 0.0
    gap_dev = jnp.asarray(float(gap_ry), dtype=jnp.float64, device=dev)
    for q0 in range(0, nq, q_step):
        sl = slice(q0, min(nq, q0 + q_step))
        cur = sl.stop - sl.start
        pad_q = q_step - cur
        if pad_q > 0:
            f_blk = np.asarray(f_win[sl], dtype=np.complex128)
            f_blk = np.pad(f_blk, ((0, pad_q), (0, 0), (0, 0)), mode="edge")
            v_blk = np.asarray(v_win[:, sl], dtype=np.complex128)
            v_blk = np.pad(v_blk, ((0, 0), (0, pad_q), (0, 0), (0, 0)), mode="constant")
            f_dev = jnp.asarray(f_blk, device=dev)
            v_dev = jnp.asarray(v_blk, device=dev)
        else:
            f_dev = (f_win[sl].astype(jnp.complex128) if isinstance(f_win, jax.Array)
                     else jnp.asarray(np.asarray(f_win[sl], dtype=np.complex128), device=dev))
            v_dev = (v_win[:, sl].astype(jnp.complex128) if isinstance(v_win, jax.Array)
                     else jnp.asarray(np.asarray(v_win[:, sl], dtype=np.complex128), device=dev))
        phi, w = _batched_herm_eigh(f_dev)
        eps_dev = _invert_phi(phi)
        r_dev, eps_s, off_dev, cv_sum = _position_finish_jit(
            v_dev, w, eps_dev, n_val=int(n_val), rule=str(rule), gap_ry=gap_dev)
        r_h, eps_h, off_h, cv_h = jax.device_get((r_dev, eps_s, off_dev, cv_sum))
        r_win[:, sl] = np.asarray(r_h, dtype=np.complex128)[:, :cur]
        eps_all[sl] = np.asarray(eps_h, dtype=np.float64)[:cur]
        offblock[sl] = np.asarray(off_h, dtype=np.float64)[:cur]
        cv_eig_sum += float(cv_h)
    return r_win, eps_all, offblock, cv_eig_sum


def _qp_window_mixing(f_win, n_val):
    """``(max v↔c mixing, max relative off-diagonal)`` of f(H) in the fine states.

    ``f_win`` (nq, nb, nb) is the velocity's DFT f(H) block in the fine
    window, valence rows first.  The two numbers of the r-fix record
    (``max_offblock_mixing``, ``fh_offdiag_rel_max``), computed the same way
    whether or not the fix is applied: they say when ``dipole_position_fix``
    is needed (the fine QP states are not DFT eigenstates).
    """
    dev = jax.local_devices()[0]
    f_arr = np.asarray(f_win, dtype=np.complex128)
    _, w_dev = _batched_herm_eigh(jnp.asarray(f_arr, device=dev))
    w = np.asarray(w_dev)
    mix = np.maximum(np.linalg.norm(w[:, :n_val, n_val:], axis=(1, 2)),
                     np.linalg.norm(w[:, n_val:, :n_val], axis=(1, 2)))
    off = np.linalg.norm(
        f_arr - np.einsum("qii->qi", f_arr)[..., None] * np.eye(f_arr.shape[-1]),
        axis=(1, 2)) / np.maximum(np.linalg.norm(f_arr, axis=(1, 2)), 1e-300)
    return float(mix.max()), float(off.max())


#: Smallest eigenvalue of the weight ``g`` over the fine window, relative to
#: its largest, that :func:`_velocity_from_weighted` divides by (the weight
#: is >= 1 - e^-4 on the window's own bands at every coarse k).
DENSIFIED_VELOCITY_WEIGHT_FLOOR = 1.0e-3


def velocity_weight(energies, e_cut, width):
    r"""``g(ε) = 1 − exp(−((e_cut − ε)/width)²)`` below ``e_cut``, 0 above.

    The weight :func:`densified_dipoles` carries the velocity with when the
    fit window's top band meets an unfitted band: ``e_cut`` is the lowest
    energy of the first unfitted band, so ``g`` vanishes (C¹) on every state
    a band crossing can move in or out of the window, and ``width`` is half
    the distance from the BSE window's top to ``e_cut``, so ``g ≥ 1 − e⁻⁴``
    on the window.  Energies in Ry, any shape.
    """
    x = (float(e_cut) - np.asarray(energies, dtype=np.float64)) / float(width)
    return np.where(x > 0.0, -np.expm1(-x * x), 0.0)


def _velocity_weight_jnp(energies, e_cut: float, width: float):
    x = (float(e_cut) - energies) / float(width)
    return jnp.where(x > 0.0, -jnp.expm1(-x * x), 0.0)


def _velocity_from_weighted(o_win, f_win, g_of_f, *, where, on_device: bool = False):
    r"""``⟨i|v̂|j⟩`` in the fine window from the interpolated ``g v g``.

    ``o_win`` (3, nq, nb, nb) is the window block of the htransform-carried
    ``g(H) v g(H)`` and ``f_win`` (nq, nb, nb) the window block of the
    velocity's own f(H), both in the same fine states; ``g_of_f`` maps
    f-eigenvalues to the weight (Newton inverse, then
    :func:`velocity_weight`).  Returns ``(G^{-1} o_win G^{-1}, floor)`` with
    ``G = g(f_win)`` and ``floor`` the min/max eigenvalue of ``G``.  Exact
    where the window is an invariant subspace of f(H) (every coarse k, the
    DFT path); otherwise the error is the window's leak out of that
    subspace times ``1 − g``, small on the window.
    """
    dev = jax.local_devices()[0]
    f_dev = (f_win.astype(jnp.complex128) if isinstance(f_win, jax.Array)
             else jnp.asarray(np.asarray(f_win, dtype=np.complex128), device=dev))
    w_dev, u_dev = _batched_herm_eigh(f_dev)
    if on_device:
        g_dev = jnp.asarray(g_of_f(w_dev), dtype=jnp.float64)
        floor = float(jnp.min(jnp.min(g_dev, axis=-1) / jnp.maximum(jnp.max(g_dev, axis=-1), 1e-300)))
    else:
        g = np.asarray(g_of_f(np.asarray(w_dev, dtype=np.float64)), dtype=np.float64)
        floor = float(np.min(g.min(axis=-1) / np.maximum(g.max(axis=-1), 1e-300)))
        g_dev = jnp.asarray(g, dtype=jnp.float64, device=dev)
    if not floor > DENSIFIED_VELOCITY_WEIGHT_FLOOR:
        raise ValueError(
            f"GATE densified_velocity_weight: got min/max weight {floor:.3e} "
            f"over the fine window ({where}); want > "
            f"{DENSIFIED_VELOCITY_WEIGHT_FLOOR:.0e}; why: the velocity is "
            f"interpolated as g v g and divided back in the window, and g "
            f"vanishes where unfitted bands enter the fit window; fix: more "
            f"conduction guard bands above the BSE window (raise ncond).")
    o_dev = (o_win.astype(jnp.complex128) if isinstance(o_win, jax.Array)
             else jnp.asarray(np.asarray(o_win, dtype=np.complex128), device=dev))
    inv_g_dev = 1.0 / g_dev
    out_dev = _unweight_velocity_jit(o_dev, u_dev, inv_g_dev)
    return np.asarray(out_dev, dtype=np.complex128), floor


@dataclass(frozen=True)
class _ShardedVelocityParents:
    """2D band-sharded ``(3, n_parent, nbp, nbp)`` parent velocity tiles."""
    array: jax.Array
    nb_fit: int


@lru_cache(maxsize=8)
def _onebody_parent_squeeze_kernel(mesh_xy: Mesh):
    sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _op(v):
        return jnp.squeeze(v, axis=2)

    return jax.jit(_op, out_shardings=sh)


@lru_cache(maxsize=8)
def _onebody_parent_reorder_kernel(mesh_xy: Mesh):
    sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _op(v, inv):
        return jnp.take(jnp.squeeze(v, axis=2), inv, axis=1)

    return jax.jit(_op, out_shardings=sh)


def _read_dipole_parent_window_onebody(
    path,
    parent_rows,
    band_start: int,
    band_stop: int,
    *,
    nk_full: int,
    mesh: Mesh,
    carrier: int,
    slab_group: str,
):
    """Read parent velocity rows from ``onebody.h5`` (``/dipole``) into ``P(None, None, 'x', 'y')``."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.dipole import DIPOLE_DATASET, require_dipole_format
    from file_io.onebody import open_onebody_group
    from file_io.slab_io import SlabIO

    def _read_meta():
        with open_h5_settled(str(path), "r") as f:
            grp, _ = open_onebody_group(f, "dipole")
            require_dipole_format(grp.attrs, dipole_path=path)
            sh = tuple(int(s) for s in grp[DIPOLE_DATASET].shape)
            if len(sh) != 4 or sh[0] != 3 or not (1 <= sh[2] <= sh[3]):
                raise ValueError(
                    f"{path}: /dipole/{DIPOLE_DATASET} must be (3, nk, nb_rows, nb) "
                    f"with 1 <= nb_rows <= nb, got {sh}"
                )
            return int(sh[1]), int(sh[2]), int(sh[3])

    nk_file, nb_rows_file, nb_file = rank0_read_payload(
        str(path), stage="bse_densify.read_dipole_parent_window/meta",
        read=_read_meta, mesh=mesh,
    )
    if nk_file != int(nk_full):
        raise ValueError(
            "dipole_cart must retain its full-BZ file indexing; "
            f"got {nk_file} rows, want {nk_full}"
        )
    b0, b1 = int(band_start), int(band_stop)
    if not 0 <= b0 < b1 <= int(nb_file):
        raise ValueError(
            f"dipole band window [{b0},{b1}) outside the file's {nb_file} bands"
        )
    if b1 > int(nb_rows_file):
        raise ValueError(
            f"GATE dipole_band_window: {path!s} stores rectangular rows "
            f"[0,{nb_rows_file}) x cols [0,{nb_file}), which cannot satisfy "
            f"required square band window [{b0},{b1})."
        )
    rows = np.asarray(parent_rows, dtype=np.int64).reshape(-1)
    if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= int(nk_file)):
        raise ValueError(
            f"dipole parent rows out of range [0, {nk_file}): "
            f"min={int(rows.min())}, max={int(rows.max())}"
        )
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    if sorted_rows.size and np.any(np.diff(sorted_rows) == 0):
        raise ValueError("dipole parent rows must be distinct")
    nb = b1 - b0
    cc = int(carrier)
    if cc < nb:
        raise ValueError(f"dipole carrier {cc} smaller than band window width {nb}")
    if sorted_rows.size == 0:
        return jnp.zeros(
            (3, 0, cc, cc), dtype=np.complex128,
            device=NamedSharding(mesh, P(None, None, "x", "y")),
        )
    with SlabIO(path, mode="r", mesh=mesh, group=slab_group) as io:
        if (sorted_rows.size == int(nk_file)
                and np.array_equal(sorted_rows, np.arange(nk_file, dtype=np.int64))
                and np.array_equal(order, np.arange(nk_file, dtype=np.int64))):
            return io.read_slab(
                DIPOLE_DATASET,
                shape=(3, int(nk_file), cc, cc),
                offset=(0, 0, b0, b0),
                valid_shape=(3, int(nk_file), nb, nb),
                partition_spec=P(None, None, "x", "y"),
                dtype=np.complex128,
            )
        offsets = np.asarray([(0, int(r), b0, b0) for r in sorted_rows], np.int64)
        valid = np.asarray([(3, 1, nb, nb)] * len(sorted_rows), np.int64)
        v = io.read_slabs(
            DIPOLE_DATASET, shape=(3, 1, cc, cc),
            offsets=offsets, valid_shapes=valid,
            partition_spec=P(None, None, "x", "y"),
            window_axis=1, dtype=np.complex128,
        )
    if np.array_equal(order, np.arange(len(rows), dtype=np.int64)):
        return _onebody_parent_squeeze_kernel(mesh)(v)
    inv = device_put_process_local(
        np.argsort(order).astype(np.int32), NamedSharding(mesh, P())
    )
    return _onebody_parent_reorder_kernel(mesh)(v, inv)


def _read_stored_velocity_sharded(path, *, wfn, wfn_path, sym, mesh, band_range):
    """Read parent velocity rows directly into 2D-sharded ``P(None, None, 'x', 'y')`` tiles.

    Authenticates the artifact identically to ``bandstructure.orbital.stored_velocity``
    and uses ``read_dipole_parent_window(..., carrier=nbp)`` (or the ``onebody.h5``
    ``/dipole`` group reader) so no full ``(n_parent, 3, nb, nb)`` host or
    replicated device stack is materialized.
    """
    from file_io.dipole import velocity_stamp
    from file_io.onebody import detect_slab_group
    from file_io.restart_bundle import read_dipole_parent_window
    from runtime.padding import padded_axis

    label, basis_kind, energies = velocity_stamp(path, wfn=wfn, wfn_path=wfn_path)
    if basis_kind == "qp" and not label.startswith("v_DFT +"):
        raise ValueError(
            f"GATE qp_velocity_sigma_term: {path} is a QP-basis velocity "
            f"labelled {label!r}; want v_DFT + a Sigma term "
            "(sc_head_update = parallel_transport); why: the DFT velocity "
            "with QP energies is not d(H_QP)/dk (claim 3218)")
    rows = np.asarray(sym.kirr_fullids, dtype=np.int64)
    b0, b1 = (int(b) for b in band_range)
    nb_fit = b1 - b0
    nbp = int(padded_axis(nb_fit, mesh, name="densified velocity bands").carrier)
    slab_grp = detect_slab_group(path, "dipole", mesh=mesh)
    if slab_grp:
        parents_sh = _read_dipole_parent_window_onebody(
            path, rows, b0, b1, nk_full=int(sym.nk_tot), mesh=mesh,
            carrier=nbp, slab_group=slab_grp,
        )
    else:
        parents_sh = read_dipole_parent_window(
            path, rows, b0, b1, nk_full=int(sym.nk_tot), mesh=mesh, carrier=nbp,
            require_square=True)
    return _ShardedVelocityParents(parents_sh, nb_fit), energies[rows], label, path


@lru_cache(maxsize=16)
def _unfold_dipole_4comp_kernel(mesh_xy: Mesh, nbp: int, weighted: bool):
    """Build all 4 2D-sharded ``(4, nk_co, nbp, nbp)`` dipole+f(H) components in ONE kernel."""
    from jax import lax, shard_map

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    bx, by = int(nbp) // px, int(nbp) // py
    in_specs = (
        (P(None, None, "x", "y"), P(), P(), P(), P(), P(None, "x"), P(None, "y"))
        if weighted else
        (P(None, None, "x", "y"), P(), P(), P(), P())
    )

    def _local(parents_loc, take_loc, trs_loc, rot_all, f_pad, *g_args):
        p_t = parents_loc[:, take_loc]  # (3, nk_co, bx, by)
        p_t = jnp.where(trs_loc[None, :, None, None], jnp.conj(p_t), p_t)
        vel = jnp.einsum("kab,bkmn->akmn", rot_all, p_t)
        if weighted:
            g_x, g_y = g_args
            vel = vel * (g_x[None, :, :, None] * g_y[None, :, None, :])
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        diag_mask = (rx * bx + jnp.arange(bx, dtype=jnp.int32))[:, None] == (
            ry * by + jnp.arange(by, dtype=jnp.int32))[None, :]
        f_x = lax.dynamic_slice_in_dim(f_pad, rx * bx, bx, axis=1)
        f_mat = jnp.where(diag_mask[None], f_x[:, :, None].astype(parents_loc.dtype),
                          jnp.asarray(0.0, dtype=parents_loc.dtype))
        return jnp.concatenate((vel, f_mat[None]), axis=0)

    return jax.jit(shard_map(
        _local, mesh=mesh_xy, in_specs=in_specs,
        out_specs=P(None, None, "x", "y"), check_vma=False))


@lru_cache(maxsize=16)
def _on_grid_ref_comp_kernel(mesh_xy: Mesh):
    """Contract ``W^H O(co) W`` across all components directly from 2D-sharded tiles."""
    from jax import shard_map
    from lxkit import ordered_psum

    def _local(op_loc, co_loc, wx_loc, wy_loc):
        part = jnp.einsum("nmi,cnmp,npj->ncij", jnp.conj(wx_loc), op_loc[:, co_loc],
                          wy_loc, optimize=True)
        return ordered_psum(part, ("x", "y"))

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, None, "x", "y"), P(), P(None, "x", None), P(None, "y", None)),
        out_specs=P(), check_vma=False))


@lru_cache(maxsize=16)
def _on_grid_state_metrics_mesh_kernel(
    mesh_xy: Mesh, nb_fit: int, nbp: int, has_state_c: bool
):
    """Distributed on-grid overlap ``W = C_k^* U_q``, defect, and ``sigma(W_S)``.

    Contracts over the mesh-sharded ``rank`` axis via ``ordered_psum`` so
    neither ``C_sub`` nor ``U_sub`` is ever gathered onto one device or host.
    Emits ``(W_x, W_y, state_dev, defect)`` directly on ``mesh_xy``.
    """
    from jax import shard_map
    from lxkit import ordered_psum

    p_size = int(mesh_xy.size)
    c_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))
    u_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    wx_sh = NamedSharding(mesh_xy, P(None, "x", None))
    wy_sh = NamedSharding(mesh_xy, P(None, "y", None))
    rep_sh = NamedSharding(mesh_xy, P())

    def _local(c_l, u_l, cs_l, co_l, fi_l, mask_l):
        c_sub = c_l[co_l]
        u_sub = u_l[fi_l]
        W = ordered_psum(
            jnp.einsum("nma,nai->nmi", jnp.conj(c_sub), u_sub), ("x", "y")
        )
        if has_state_c:
            cs_sub = cs_l[co_l]
            W_state = ordered_psum(
                jnp.einsum("nma,nai->nmi", jnp.conj(cs_sub), u_sub), ("x", "y")
            )
        else:
            W_state = W
        gram = ordered_psum(
            jnp.einsum("nma,npa->nmp", c_sub, jnp.conj(c_sub)), ("x", "y")
        )
        defect = jnp.max(
            jnp.abs(gram - jnp.eye(nb_fit, dtype=gram.dtype)[None])
        )
        masked = jnp.where(mask_l[:, :, None], W_state, 0.0)
        sigmas = jax.vmap(lambda m: jnp.linalg.svd(m, compute_uv=False))(masked)
        state_dev = jnp.max(jnp.abs(sigmas - 1.0))
        return W, state_dev, defect

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, None, ("x", "y")),
            P(None, ("x", "y"), None),
            P(None, None, ("x", "y")),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(), P(), P()),
        check_vma=False,
    )

    @partial(jax.jit, out_shardings=(wx_sh, wy_sh, rep_sh, rep_sh))
    def _run(C_all, U_all, C_state_all, co_idx_dev, fi_idx_dev, row_mask_dev):
        rank = int(C_all.shape[2])
        rem = rank % p_size
        if rem:
            pad = p_size - rem
            C_all = jnp.pad(C_all, ((0, 0), (0, 0), (0, pad)))
            U_all = jnp.pad(U_all, ((0, 0), (0, pad), (0, 0)))
            if has_state_c:
                C_state_all = jnp.pad(C_state_all, ((0, 0), (0, 0), (0, pad)))
        C_sh = jax.lax.with_sharding_constraint(C_all, c_sh)
        U_sh = jax.lax.with_sharding_constraint(U_all, u_sh)
        CS_sh = (
            jax.lax.with_sharding_constraint(C_state_all, c_sh)
            if has_state_c else C_sh
        )
        W, state_dev, defect = sm(
            C_sh, U_sh, CS_sh, co_idx_dev, fi_idx_dev, row_mask_dev
        )
        pad_b = nbp - nb_fit
        W_pad = jnp.pad(W, ((0, 0), (0, pad_b), (0, 0))) if pad_b else W
        W_x = jax.lax.with_sharding_constraint(W_pad, wx_sh)
        W_y = jax.lax.with_sharding_constraint(W_pad, wy_sh)
        return W_x, W_y, state_dev, defect

    return _run


@lru_cache(maxsize=16)
def _on_grid_rel_mesh_kernel(mesh_xy: Mesh):
    """Compute max relative on-grid operator deviation on ``mesh_xy`` (zero dev0 gather)."""
    rep_sh = NamedSharding(mesh_xy, P())

    @partial(jax.jit, out_shardings=rep_sh)
    def _rel(out_check, fi_idx_dev, ref_blocks):
        o_sub = out_check[fi_idx_dev]
        n = int(o_sub.shape[0])
        scale = jnp.linalg.norm(ref_blocks.reshape(n, -1), axis=1)
        dev = jnp.linalg.norm((o_sub - ref_blocks).reshape(n, -1), axis=1)
        return jnp.max(dev / jnp.where(scale > 0.0, scale, 1.0))

    return _rel


@partial(jax.jit, static_argnames=("has_state_c",))
def _on_grid_state_metrics_jit(C, U, C_state, row_mask, *, has_state_c: bool):
    """Batched on-device ``W``, ``C C^H - I`` defect, and masked singular values ``sigma(W_S)``."""
    W = jnp.einsum("nma,nai->nmi", jnp.conj(C), U)
    W_state = jnp.einsum("nma,nai->nmi", jnp.conj(C_state), U) if has_state_c else W
    gram = jnp.einsum("nma,npa->nmp", C, jnp.conj(C))
    nb_fit = int(C.shape[1])
    defect = jnp.max(jnp.abs(gram - jnp.eye(nb_fit, dtype=gram.dtype)[None]))
    # Inserting zero rows preserves W_S^H W_S and all nb_fi singular values
    # because row_mask[n] always selects >= nb_fi rows.
    masked = jnp.where(row_mask[:, :, None], W_state, 0.0)
    sigmas = jax.vmap(lambda m: jnp.linalg.svd(m, compute_uv=False))(masked)
    state_dev = jnp.max(jnp.abs(sigmas - 1.0))
    return W, state_dev, defect


@jax.jit
def _on_grid_rel_dev_jit(O, ref):
    n = int(O.shape[0])
    scale = jnp.linalg.norm(ref.reshape(n, -1), axis=1)
    dev = jnp.linalg.norm((O - ref).reshape(n, -1), axis=1)
    return jnp.max(dev / jnp.where(scale > 0.0, scale, 1.0))


def _match_shared_k_pairs(k_coarse, q_fine):
    kc = np.asarray(k_coarse, dtype=np.float64)
    pairs = []
    for i, q in enumerate(np.asarray(q_fine, dtype=np.float64)):
        d = kc - q[None, :]
        d -= np.round(d)
        hit = np.flatnonzero(np.all(np.abs(d) < 1e-8, axis=1))
        if hit.size:
            pairs.append((i, int(hit[0])))
    if not pairs:
        raise ValueError(
            "GATE densified_dipole_on_grid: no fine q coincides with a coarse "
            "k (Γ is on every uniform grid); want the fine and coarse grids "
            "of one zone; why: the identity cannot be read; fix: report it.")
    return (np.asarray([p[0] for p in pairs], dtype=np.int64),
            np.asarray([p[1] for p in pairs], dtype=np.int64))


def _window_row_mask(e_fh: np.ndarray, window_start: int, nb_fi: int) -> np.ndarray:
    e_sorted = np.sort(e_fh, axis=1)
    lo = e_sorted[:, window_start] - DENSIFIED_DIPOLE_DEGEN_RY
    hi = e_sorted[:, window_start + nb_fi - 1] + DENSIFIED_DIPOLE_DEGEN_RY
    return (e_fh >= lo[:, None]) & (e_fh <= hi[:, None])


def densified_dipoles(velocity, *, sym, basis, fine, fh_energies,
                      coarse_grid, n_val, window_start, a_band_index,
                      mesh_xy, log_fn=log.debug, full_window: bool = False,
                      qp_states: bool = False, pair_rule: str = "mask",
                      pair_gap_ev: float = 0.05,
                      mixing_receipt: bool = False, probe=None,
                      state_ctilde=None) -> dict:
    r"""r-form dipoles of a ``kgrid_fine`` bundle, in the gauge of its own ψ.

    ``state_ctilde``: the compact rows of the coarse states the fH was built
    on when they are not ``basis.ctilde`` (``qp_rotations_file``: the QP rows
    C_QP = Uᵀ C); the on-grid state identity reads them, the operator images
    keep ``basis.ctilde`` and the velocity's own DFT rows.

    ``probe``: on a shifted fine grid, a ``compute_wfns_fi`` bundle (with
    coefficients) at the coarse k, on which the on-grid identities are read;
    no point of the shifted grid is a coarse k.

    The coarse WFN's velocity matrix ``v(k)`` (``psp.get_dipole_mtxels``'
    ``dipole.h5``, unfolded in the loader's gauge, which is the Galerkin
    fit's) is carried through the htransform that densified ψ and contracted
    with the SAME fine eigenvectors ``U_q`` that build the densified ψ
    (``compute_wfns_fi``'s ``coeffs_fi``), so no map between two sets of
    states, and no gauge fit, exists:

    .. math::
        v_B(k) = C_k^{T} g(k)\, v(k)\, g(k)\, C_k^{*},\qquad
        V_R = \frac{1}{N_k}\sum_k e^{2\pi i k\cdot R}\, v_B(k),\qquad
        v(q) = G_q^{-1}\, U_q^\dagger\,
            \mathrm{Herm}\sum_R e^{-2\pi i q\cdot R} V_R\; U_q\, G_q^{-1}

    (``bandstructure.orbital.interpolate_band_operator``, the htransform's
    band-operator route), with ``g = velocity_weight(ε)`` of the velocity's
    own energies and ``G_q = g(U_q^† f(H)(q) U_q)`` the same weight in the
    fine window (:func:`_velocity_from_weighted`).  ``g`` vanishes above the
    lowest energy of the first unfitted band: where the fit window's top band
    meets it the projected ``v`` is not smooth in k (Si 4³→8³, 36 fitted
    bands: outer-shell image 26 % unweighted, against 1.9 % for f(H)).  A
    window whose top band stays below every unfitted band takes ``g ≡ 1``,
    the unweighted route.  The transition energies are the velocity's own:
    the file's ``band_energies`` (DFT for ``dipole.h5``), never ``eqp_corrections``,
    because ``r = v/ΔE`` is scissor-invariant.  Under ``eqp_corrections`` the fine
    states are eigenvectors of the QP ``f(H)``, so each band's energy is the
    Rayleigh quotient of the file's ``f(H)`` in it, Newton-inverted (exact
    when the two Hamiltonians share eigenvectors, second order otherwise):

    .. math::
        E_n(q) = f^{-1}\big(U_{qn}^\dagger\, [f(H)]_{\mathrm{file}}(q)\,
        U_{qn}\big),\qquad
        d^\alpha_{cvq} = \frac{v^\alpha_{cv}(q)}{E_c(q) - E_v(q)},

    the ``d^α_{cvk} = ⟨ck|v̂_α|vk⟩/ΔE`` of
    ``absorption_common.slice_dipole_to_bse_window``.  No centroid inner
    product enters, so the centroid set cannot bias it.

    Two receipts.  The on-grid identity is a gate: at every fine q that is a
    coarse k the fine window states span the coarse states that hold the
    window's positions in the order of ``fh_energies`` (the fH's own,
    QP under ``eqp_corrections``, which can move a band across a window edge: MoS₂
    9×9 at Γ), degenerate partners included, ``σ(W_S) = 1`` for
    ``W = C_k^* U_q`` (catches a q list or band window that is not the
    htransform's), and the four images reproduce ``W^† O(k) W``
    to :data:`DENSIFIED_DIPOLE_ONGRID_RTOL` (catches a contraction
    convention).  Each image's outer-shell locality
    (``fh_interp.image_locality``) is a diagnostic: a velocity whose gauge
    differs from ``ctilde``'s is not smooth in k and shows up there, which no
    identity at the coarse points can see.

    Parameters
    ----------
    velocity : tuple
        ``(parents, energies, label, path)``: ``bandstructure.orbital.
        stored_velocity`` of ``path`` (authenticated against the htransform's
        WFN), ``parents`` (n_parent, 3, nb_fit, nb_fit) Ry·bohr on
        ``basis.band_range`` at the file-wedge rows. ``energies`` remains
        (n_parent, nb_file) Ry, including unfitted bands for edge weighting.
    sym
        The WFN's symmetry maps (``irr_idx_k``, ``unfolded_kpts``, the polar
        time-odd unfold).
    basis : isdf.galerkin.GalerkinBasis
        The htransform's basis: ``ctilde`` (nk_co, nb_fit, rank) over the
        absolute bands ``basis.band_range``.
    fine : SimpleNamespace
        ``compute_wfns_fi(..., return_coeffs=True)``: ``coeffs_fi``
        (nk_f, rank, nb_fi), q-sharded ``P(('x','y'))``, valence rows first;
        ``q_frac`` (nk_f, 3).
    fh_energies : array (nk_co, nb_fit)
        The coarse energies (Ry) the htransform's ``f(H)`` was built from
        (``enk_sigma.T``), in ``ctilde``'s k order: they decide which
        coarse states a window position holds.
    coarse_grid : tuple of int
        (nkx, nky, nkz) of ``ctilde``'s flat k axis.
    n_val : int
        Valence rows of ``coeffs_fi``.
    window_start : int
        First fitted band ``coeffs_fi`` returns (``compute_wfns_fi``'s
        ``band_window_fi[0]``, relative to ``basis.band_range[0]``).
    a_band_index : int or None
        The htransform's ``a`` band (``htransform_a_band``).
    mesh_xy : jax.sharding.Mesh
        The ('x','y') mesh.  COLLECTIVE over it.
    full_window : bool
        Also return the velocity over EVERY pair of the fine window (the
        TD-aGW equation of motion needs the vv' and cc' blocks, not only
        c <- v): ``v_window`` and ``e_dft_window`` below.  Off by default;
        the default outputs do not depend on it.
    qp_states : bool
        The exact-position fix, opt-in (``dipole_position_fix``; the
        loader passes ``eqp_file is not None and velocity_position_fix``).
        Under ``eqp_corrections`` the fine states are eigenstates of a QUASIPARTICLE
        f(H); with strongly band-dependent QP shifts that interpolant mixes
        the velocity's DFT bands, the DFT f(H) block is not diagonal in them,
        and ``v/ΔE`` of its Rayleigh quotients is not their position (CrI3
        8→12: Σ|d|² 0.986, onset 0.87 against the native fine grid; the fix
        0.05 %).  Then the dipoles are the ``⟨c̃|r̂|ṽ⟩`` of
        :func:`_position_in_fine_states`, exact when the DFT f(H)
        interpolant is the more accurate one.  Off (default): ``v/ΔE_RQ``;
        Si 4³→8³, a near-scissor QP ladder, is 4x closer to the native grid
        this way (the DFT f(H) block mixes v↔c by 3.8 % there).
    mixing_receipt : bool
        Log the receipt that decides the opt-in (the loader passes
        ``eqp_file is not None``): max valence↔conduction mixing of the DFT
        f(H) eigenbasis in the fine states and the largest relative f(H)
        off-diagonal (:func:`_qp_window_mixing`).
    pair_rule, pair_gap_ev : str, float
        Same-occupation pairs of the window position (``r_window``, and the
        c̃ṽ dipoles where W mixes valence and conduction rows):
        ``mask`` (default) ``1 − exp(−ΔE²/(2 gap²))``, ``cut``, ``cv``;
        ``tdagw.td_system.position_from_velocity``'s rule and scale.

    Returns
    -------
    dict
        ``d_alpha`` (3, nk_f, nc, nv) complex128 host, bohr; ``de_cv``
        (nk_f, nc, nv) float64 host, Ry; ``q_frac`` (nk_f, 3), the fine k
        list both are indexed by; ``source`` (absolute path),
        ``velocity`` (the file's operator label), ``route``; ``on_grid_rel``
        and ``n_on_grid``; ``image_locality`` {image: (outer-shell L2
        fraction, outer-shell max / R=0)}.  With ``full_window``:
        ``v_window`` (3, nk_f, nb_fi, nb_fi) complex128 host, Ry·bohr,
        ``⟨i|v̂_α|j⟩`` (bra i, ket j, valence rows first, the same U_q
        contraction as ``d_alpha``), and ``e_dft_window`` (nk_f, nb_fi)
        float64 host, Ry, the velocity's own band energies (the Newton
        inversion above), so ``d_alpha = v_window[:, :, nv:, :nv] /
        (e_dft_window[:, nv:, None] - e_dft_window[:, None, :nv])`` on the
        DFT path; and ``r_window`` (3, nk_f, nb_fi, nb_fi) complex128 host,
        bohr, ``⟨ĩ|r̂_α|j̃⟩`` over every window pair in the same states (the
        pair rule above; no intraband position, i.e. a zero diagonal in the
        velocity's eigenbasis, which the QP path rotates into the fine
        states), so ``d_alpha = i r_window[:, :, nv:, :nv]`` on the QP path.  With ``qp_states``: ``d_alpha`` is the exact
        r-form (``route`` names :data:`DENSIFIED_POSITION_FORM`),
        ``d_alpha_rq`` the previous ``v/ΔE_RQ`` (diagnostic), ``rfix`` the
        rotation's record (off-block mixing, window-sum invariance,
        Σ|d|² after/before, the RQ shift of the lowest transition).
    """
    from bandstructure.fh_interp import (f_transform_eigs, image_locality,
                                         newton_inv, require_newton_converged)
    from bandstructure.orbital import interpolate_band_operator
    from common.collectives import device_put_process_local, gather_to_host
    from common.units import RYD_TO_EV
    from lxkit import device_put_process_tiles
    from runtime.padding import padded_axis
    from symmetry_maps import star_tables_of

    parents, e_parent, label, path = velocity
    b0, b1 = (int(b) for b in basis.band_range)
    nb_fit = b1 - b0
    nbp = int(padded_axis(nb_fit, mesh_xy, name="densified velocity bands").carrier)
    if isinstance(parents, _ShardedVelocityParents):
        if int(parents.nb_fit) != nb_fit:
            raise ValueError(
                f"GATE densified_velocity_bands: {path} supplied operator shape "
                f"({parents.nb_fit}, {parents.nb_fit}); want ({nb_fit}, {nb_fit}) "
                f"on the htransform window [{b0},{b1}); read that fitted window "
                "before unfolding or interpolation.")
        parents_sh = parents.array
        nbp = int(parents_sh.shape[-1])
        n_parent = int(parents_sh.shape[1])
    else:
        if tuple(parents.shape[-2:]) != (nb_fit, nb_fit):
            raise ValueError(
                f"GATE densified_velocity_bands: {path} supplied operator shape "
                f"{parents.shape[-2:]}; want ({nb_fit}, {nb_fit}) on the "
                f"htransform window [{b0},{b1}); read that fitted window before "
                "unfolding or interpolation.")
        parents_np = np.asarray(parents, dtype=np.complex128)
        n_parent = int(parents_np.shape[0])

        def _parent_tile(idx):
            c_sl, p_sl, x_sl, y_sl = idx
            c0, c1, _ = c_sl.indices(3)
            p0, p1, _ = p_sl.indices(n_parent)
            x0, x1, _ = x_sl.indices(nbp)
            y0, y1, _ = y_sl.indices(nbp)
            tile = np.zeros((c1 - c0, p1 - p0, x1 - x0, y1 - y0), dtype=np.complex128)
            vx1, vy1 = min(x1, nb_fit), min(y1, nb_fit)
            if vx1 > x0 and vy1 > y0:
                tile[:, :, :vx1 - x0, :vy1 - y0] = np.moveaxis(
                    parents_np[p0:p1, c0:c1, x0:vx1, y0:vy1], 1, 0)
            return tile

        parents_sh = device_put_process_tiles(
            (3, n_parent, nbp, nbp),
            NamedSharding(mesh_xy, P(None, None, "x", "y")),
            _parent_tile,
        )
        del parents_np

    nk_co = int(np.prod(coarse_grid))
    irr_k, sym_rows, n_sym_spatial = star_tables_of(sym)
    if n_parent != int(sym.nk_red):
        raise ValueError(
            f"unfold_file_wedge_to_full_bz: operand has {n_parent} rows but "
            f"the FILE wedge is sym.nk_red = {int(sym.nk_red)}.")
    rotations = np.asarray(
        sym.cartesian_action(sym_rows, axial=False, time_odd=True),
        dtype=np.float64,
    )
    if sym_rows.shape != (int(sym.nk_tot),) or rotations.shape != (nk_co, 3, 3):
        raise ValueError(
            f"densified_dipoles: invalid polar symmetry table shapes "
            f"sym_idx_k={sym_rows.shape}, rotations={rotations.shape} for nk={nk_co}.")
    trs_k = np.asarray(sym_rows >= int(n_sym_spatial), dtype=bool)
    e_full = np.asarray(e_parent, dtype=np.float64)[irr_k][:, b0:b1]   # (nk, nb_fit) Ry
    f_eps, a_f, n_f, shift = f_transform_eigs(
        jnp.asarray(e_full.T), a_band_index=a_band_index)
    f_full = np.asarray(f_eps, dtype=np.float64).T                     # (nk, nb_fit)
    # When the fit window's top band meets an unfitted band, v projected on
    # the window is not smooth in k (the projector jumps where they cross;
    # Si 4³, 36 fitted of 100 bands: v image outer shell 26 % against 1.9 %
    # for f(H)).  The velocity is then carried as g v g with g =
    # velocity_weight, zero above the first unfitted band's lowest energy,
    # and g is divided back in the fine window (_velocity_from_weighted).
    # An isolated window top keeps the unweighted route, bit for bit.
    nb_win = int(fine.coeffs_fi.shape[-1])
    e_all = np.asarray(e_parent, dtype=np.float64)
    e_cut = float(e_all[:, b1].min()) if e_all.shape[1] > b1 else np.inf
    weight = None
    g_x = g_y = None
    if e_cut < float(e_all[:, b1 - 1].max()):
        e_win = float(np.sort(e_all[:, b0:b1], axis=1)[:, window_start + nb_win - 1].max())
        if not e_cut > e_win:
            raise ValueError(
                f"GATE densified_velocity_weight: the first band above the fit "
                f"window [{b0},{b1}) of {path} reaches {e_cut:.6f} Ry, at or "
                f"below the BSE window's top {e_win:.6f} Ry; why: the window's "
                f"own states then cross unfitted bands and no smooth weight "
                f"separates them; fix: raise ncond (more guard bands).")
        weight = (e_cut, 0.5 * (e_cut - e_win))
        g_full = velocity_weight(e_full, *weight)                      # (nk, nb_fit)
        g_pad = np.zeros((nk_co, nbp), dtype=np.float64)
        g_pad[:, :nb_fit] = g_full
        g_x = device_put_process_local(g_pad, NamedSharding(mesh_xy, P(None, "x")))
        g_y = device_put_process_local(g_pad, NamedSharding(mesh_xy, P(None, "y")))

    q_frac = np.asarray(fine.q_frac, dtype=np.float64)
    nq = int(q_frac.shape[0])
    coeffs = _coefficients_by_q(fine.coeffs_fi, padded_axis(
        nq, mesh_xy, name="densified dipole q carrier").carrier, mesh_xy)
    coeffs_probe = q_probe = None
    if probe is not None:
        q_probe = np.asarray(probe.q_frac, dtype=np.float64)
        coeffs_probe = _coefficients_by_q(probe.coeffs_fi, padded_axis(
            int(q_probe.shape[0]), mesh_xy, name="dipole probe q carrier").carrier,
            mesh_xy)

    # Precompute on-grid shared k-point states W = C_k^* U_q distributed over
    # the sharded rank axis via ordered_psum (zero dev0 gather and zero
    # (n_shared, nb_fit, rank) host/single-GPU allocation).
    rep = NamedSharding(mesh_xy, P())
    q_check = q_frac if probe is None else q_probe
    coeffs_check = fine.coeffs_fi if probe is None else probe.coeffs_fi
    fi_idx, co_idx = _match_shared_k_pairs(sym.unfolded_kpts, q_check)
    n_shared = int(fi_idx.size)
    has_state_c = state_ctilde is not None
    p_size = int(mesh_xy.size)

    def _ensure_rank_sharded(arr, rank_axis: int):
        if isinstance(arr, jax.Array):
            return arr
        arr_np = np.asarray(arr, dtype=np.complex128)
        rem = int(arr_np.shape[rank_axis]) % p_size
        if rem:
            pad_cfg = [(0, 0)] * arr_np.ndim
            pad_cfg[rank_axis] = (0, p_size - rem)
            arr_np = np.pad(arr_np, pad_cfg)
        spec_list: list = [None] * arr_np.ndim
        spec_list[rank_axis] = ("x", "y")
        return device_put_process_local(arr_np, NamedSharding(mesh_xy, P(*spec_list)))

    C_all_dev = _ensure_rank_sharded(basis.ctilde, 2)
    U_all_dev = _ensure_rank_sharded(coeffs_check, 1)
    C_state_dev = (
        _ensure_rank_sharded(state_ctilde, 2) if has_state_c else C_all_dev
    )
    nb_fi = int(U_all_dev.shape[2])
    co_dev = device_put_process_local(co_idx.astype(np.int32), rep)
    fi_dev = device_put_process_local(fi_idx.astype(np.int32), rep)
    row_mask_dev = device_put_process_local(
        _window_row_mask(np.asarray(fh_energies, dtype=np.float64)[co_idx],
                         int(window_start), nb_fi),
        rep,
    )
    W_x, W_y, state_dev_jax, defect_jax = _on_grid_state_metrics_mesh_kernel(
        mesh_xy, nb_fit, nbp, has_state_c
    )(C_all_dev, U_all_dev, C_state_dev, co_dev, fi_dev, row_mask_dev)
    state_dev_h, defect_h = jax.device_get((state_dev_jax, defect_jax))
    del row_mask_dev
    if C_all_dev is not basis.ctilde:
        del C_all_dev
    if U_all_dev is not coeffs_check:
        del U_all_dev
    if has_state_c and C_state_dev is not state_ctilde:
        del C_state_dev

    take_dev = device_put_process_local(irr_k.astype(np.int32), rep)
    trs_dev = device_put_process_local(trs_k, rep)
    rot_dev = device_put_process_local(rotations, rep)
    f_pad = np.zeros((nk_co, nbp), dtype=np.float64)
    f_pad[:, :nb_fit] = f_full
    f_pad_dev = device_put_process_local(f_pad, rep)

    unfold_4 = _unfold_dipole_4comp_kernel(mesh_xy, nbp, weight is not None)
    ref_comp_fn = _on_grid_ref_comp_kernel(mesh_xy)

    locality = {}

    def _record(component, operator_R):
        locality[_DIPOLE_IMAGES[component]] = image_locality(
            operator_R, tuple(coarse_grid))

    # Batch all 4 dipole+f(H) components in ONE interpolate_band_operator pass
    # (4x fewer ctilde / WS-Fourier passes; orbital._component_batch_size still
    # bounds peak HBM automatically when room is tight).
    op_4 = (unfold_4(parents_sh, take_dev, trs_dev, rot_dev, f_pad_dev, g_x, g_y)
            if weight is not None
            else unfold_4(parents_sh, take_dev, trs_dev, rot_dev, f_pad_dev))
    del parents_sh
    out = interpolate_band_operator(
        op_4, basis.ctilde, coeffs, q_frac,
        tuple(coarse_grid), mesh_xy, B_at_mu=basis.basis_at_nodes,
        image_record_fn=_record)
    out_probe = (interpolate_band_operator(
        op_4, basis.ctilde, coeffs_probe, q_probe,
        tuple(coarse_grid), mesh_xy, B_at_mu=basis.basis_at_nodes)
        if probe is not None else None)
    ref_blocks = ref_comp_fn(op_4, co_dev, W_x, W_y)
    op_4.delete()
    del op_4, coeffs, coeffs_probe, W_x, W_y, take_dev, trs_dev, rot_dev, co_dev, f_pad_dev, g_x, g_y

    win = np.asarray(gather_to_host(_slice_lead(out, int(nq))))  # (nq, 4, nb, nb)
    f_win = win[:, 3]
    v_win, weight_floor = np.moveaxis(win[:, :3], 1, 0), 1.0
    if weight is not None:
        _w_res = [0.0]

        def _g_of_f_dev(phi_dev):
            e_dev, res_dev = newton_inv(a_f, n_f, shift, phi_dev)
            _w_res[0] = max(_w_res[0], float(res_dev))
            return _velocity_weight_jnp(e_dev, *weight)

        v_win, weight_floor = _velocity_from_weighted(
            v_win, f_win, _g_of_f_dev, where=str(path), on_device=True)
        require_newton_converged(_w_res[0], where="densified_dipoles weight")
    del win
    v_cv = v_win[:, :, n_val:, :n_val]                          # (3, nq, nc, nv)
    lam = np.real(np.einsum("qii->qi", f_win))
    e_dft, residual = newton_inv(a_f, n_f, shift, jnp.asarray(lam))
    require_newton_converged(float(residual), where="densified_dipoles")
    e_dft = np.asarray(e_dft, dtype=np.float64)                 # (nq, nb_fi)
    de_cv = e_dft[:, n_val:, None] - e_dft[:, None, :n_val]     # (nq, nc, nv)
    if not (np.all(np.isfinite(v_cv)) and float(de_cv.min()) > 0.0):
        raise ValueError(
            f"GATE densified_dipole_gap: got min (E_c - E_v) = "
            f"{float(de_cv.min()) * RYD_TO_EV:.6g} eV over the fine "
            f"grid in {path}'s energies (finite velocity: "
            f"{bool(np.all(np.isfinite(v_cv)))}); want every transition "
            f"positive and finite; why: r = v/(E_c - E_v) is undefined at a "
            f"band inversion of the velocity's own Hamiltonian; fix: a window "
            f"whose conduction bands lie above its valence bands in that "
            f"Hamiltonian (dipole_qsgw.h5 for a QSGW state).")
    d_alpha = v_cv / de_cv[None]                                # (3, nq, nc, nv)
    if pair_rule not in DENSIFIED_POSITION_PAIR_RULES:
        raise ValueError(
            f"GATE densified_pair_rule: got {pair_rule!r}; want one of "
            f"{' | '.join(DENSIFIED_POSITION_PAIR_RULES)}; why: the rule "
            f"decides the same-occupation pairs of the window position; fix: "
            f"pass pair_rule='mask' (default).")
    gap_ry = float(pair_gap_ev) / RYD_TO_EV
    d_alpha_rq = rfix = r_window = None
    if qp_states:
        _rfix_res = [0.0]

        def _newton_dev(phi_dev):
            e_dev, res_dev = newton_inv(a_f, n_f, shift, phi_dev)
            _rfix_res[0] = max(_rfix_res[0], float(res_dev))
            return e_dev

        r_window, eps_eig, offblock, cv_eig_sum = _position_in_fine_states(
            v_win, f_win, n_val, _newton_dev, rule=pair_rule, gap_ry=gap_ry,
            newton_on_device=True)
        require_newton_converged(_rfix_res[0], where="densified_dipoles r-fix")
        de_eig = eps_eig[:, n_val:, None] - eps_eig[:, None, :n_val]
        if not float(de_eig.min()) > 0.0:
            raise ValueError(
                f"GATE densified_position_gap: got min (eps_c - eps_v) = "
                f"{float(de_eig.min()) * RYD_TO_EV:.6g} eV in the DFT "
                f"eigenbasis of the fine f(H) block; want > 0 at every q; why: "
                f"r = v/(i dE) needs the window's conduction rows above its "
                f"valence rows in the velocity's Hamiltonian; fix: a window "
                f"whose QP and DFT orders agree across the gap.")
        d_alpha_rq = d_alpha
        d_alpha = 1j * r_window[:, :, n_val:, :n_val]
        f_off = float(np.max(np.linalg.norm(
            f_win - np.einsum("qii->qi", f_win)[..., None] * np.eye(f_win.shape[-1]),
            axis=(1, 2)) / np.maximum(np.linalg.norm(f_win, axis=(1, 2)), 1e-300)))
        sum_fix = float(np.sum(np.abs(d_alpha) ** 2))
        sum_rq = float(np.sum(np.abs(d_alpha_rq) ** 2))
        low_shift = (de_cv.min(axis=(1, 2)) - de_eig.min(axis=(1, 2))) * RYD_TO_EV * 1e3
        rfix = {"applied": True, "pair_rule": pair_rule, "pair_gap_ev": float(pair_gap_ev),
                "max_offblock_mixing": float(offblock.max()),
                "fh_offdiag_rel_max": f_off,
                "window_sum_eig_over_fixed": float(cv_eig_sum / sum_fix) if sum_fix > 0 else float("nan"),
                "sum_d2_fixed_over_rq": float(sum_fix / sum_rq) if sum_rq > 0 else float("nan"),
                "lowest_dE_rq_minus_eig_meV_mean": float(low_shift.mean()),
                "lowest_dE_rq_minus_eig_meV_max": float(np.abs(low_shift).max())}
        log_fn(f"[kgrid_fine dipoles] r-fix (fine states of a QP f(H)): r from the "
               f"DFT eigenbasis of their f(H) block, rotated back; max off-block "
               f"(v<->c) mixing {rfix['max_offblock_mixing']:.3e}; f(H) off-diagonal "
               f"max {f_off:.3e} (relative); window sum |d|^2 eigenbasis/fixed "
               f"{rfix['window_sum_eig_over_fixed']:.12f}; sum |d|^2 fixed/RQ "
               f"{rfix['sum_d2_fixed_over_rq']:.6f}; lowest dE RQ - eigen mean "
               f"{rfix['lowest_dE_rq_minus_eig_meV_mean']:.3f} meV, max "
               f"{rfix['lowest_dE_rq_minus_eig_meV_max']:.3f} meV")
    elif full_window:
        r_window = _position_from_velocity_rule(v_win, e_dft, n_val,
                                                rule=pair_rule, gap_ry=gap_ry)
    mixing = None
    if mixing_receipt and not qp_states:
        mixing = _qp_window_mixing(f_win, n_val)
        log_fn(f"[kgrid_fine dipoles] eqp_corrections without dipole_position_fix: d = "
               f"v/dE_RQ; QP/DFT window mixing receipt: max off-block (v<->c) "
               f"mixing {mixing[0]:.3e}, f(H) off-diagonal max {mixing[1]:.3e} "
               f"(relative); large values (strongly band-dependent QP shifts, "
               f"CrI3-type) call for dipole_position_fix")

    out_check = out if probe is None else out_probe
    on_grid_rel = float(jax.device_get(
        _on_grid_rel_mesh_kernel(mesh_xy)(out_check, fi_dev, ref_blocks)
    ))
    state_dev, defect, n_on_grid = float(state_dev_h), float(defect_h), int(n_shared)
    del fi_dev, ref_blocks
    if probe is not None:
        del out_probe
    v_window = v_win if full_window else None                   # (3, nq, nb, nb)
    del out, f_win
    shift_mev = float(np.max(np.abs(
        e_dft - np.asarray(gather_to_host(fine.enk_full))))) * RYD_TO_EV * 1e3
    log_fn(f"[kgrid_fine dipoles] {path} ({label}) carried through the "
           f"htransform on bands [{b0},{b1}): d_alpha {d_alpha.shape} in the "
           f"densified ψ gauge (the bundle's own U_q)")
    state_tol = DENSIFIED_DIPOLE_STATE_FLOOR + 10.0 * defect
    log_fn(f"[kgrid_fine dipoles] on-grid identity at {n_on_grid} fine q "
           f"that are coarse k: states max|σ(C*U) - 1| = {state_dev:.3e} "
           f"(gate {state_tol:.1e} = 1e-8 + 10 max|C Cᴴ - I|), images max rel "
           f"deviation {on_grid_rel:.3e} (gate "
           f"{DENSIFIED_DIPOLE_ONGRID_RTOL:.0e})")
    log_fn(f"[kgrid_fine dipoles] transition energies from {path}'s "
           f"band_energies (Rayleigh quotients of its f(H) in the fine "
           f"states): max |E - eps_bundle| = {shift_mev:.3f} meV (the eqp_corrections "
           f"shift; 0 without eqp_corrections)")
    log_fn("[kgrid_fine dipoles] velocity carried unweighted (fit window top isolated)"
           if weight is None else
           f"[kgrid_fine dipoles] velocity carried as g v g (fit window top meets "
           f"band {b1} at {weight[0]:.6f} Ry; width {weight[1]:.6f} Ry); window "
           f"weight min/max {weight_floor:.6f} (gate {DENSIFIED_VELOCITY_WEIGHT_FLOOR:.0e})")
    log_fn("[kgrid_fine dipoles] image locality, outer-shell L2 fraction "
           "(diagnostic): " + ", ".join(
               f"{name} {locality[name][0]:.3e}" for name in _DIPOLE_IMAGES
               if name in locality))
    if not (state_dev <= state_tol
            and on_grid_rel <= DENSIFIED_DIPOLE_ONGRID_RTOL):
        raise ValueError(
            f"GATE densified_dipole_on_grid: got max|σ(C*U) - 1| = "
            f"{state_dev:.3e} and image deviation {on_grid_rel:.3e} at the "
            f"{n_on_grid} fine q that are coarse k; want <= {state_tol:.1e} "
            f"and <= {DENSIFIED_DIPOLE_ONGRID_RTOL:.0e} (identities of the "
            f"interpolant); why: the fine q list, the band window or the "
            f"contraction convention disagrees with the htransform that built "
            f"ψ, so the dipoles are not in its gauge; fix: report it, this is "
            f"a bookkeeping defect.")
    result = {
        "d_alpha": d_alpha,
        "de_cv": de_cv,
        "q_frac": q_frac,
        "source": os.path.abspath(str(path)),
        "velocity": str(label),
        "route": "kgrid_fine htransform velocity (bse_densify.densified_dipoles)"
                 + (f" + {DENSIFIED_POSITION_FORM}" if qp_states else ""),
        "on_grid_rel": float(on_grid_rel),
        "on_grid_state_dev": float(state_dev),
        "n_on_grid": int(n_on_grid),
        "image_locality": locality,
        "velocity_weight": None if weight is None else {
            "e_cut_ry": weight[0], "width_ry": weight[1], "floor": float(weight_floor)},
    }
    if full_window:
        result["v_window"] = v_window
        result["e_dft_window"] = e_dft
        result["r_window"] = r_window
        result["pair_rule"] = pair_rule
        result["pair_gap_ev"] = float(pair_gap_ev)
    if qp_states:
        result["d_alpha_rq"] = d_alpha_rq
        result["rfix"] = rfix
    if mixing is not None:
        result["qp_mixing"] = {"max_offblock_mixing": mixing[0],
                               "fh_offdiag_rel_max": mixing[1]}
    return result


def _coefficients_by_q(coeffs, carrier, mesh_xy):
    """``coeffs`` (nq, rank, nb) zero-padded to ``carrier`` q rows, q-sharded.

    ``compute_wfns_fi`` hands its eigenvectors over face-sharded,
    ``P(None, 'x', 'y')``; ``interpolate_band_operator`` reads them
    ``P(('x','y'), None, None)``, one whole matrix per q per device.  The pad
    is local on the face and the move is the staged two-``all_to_all``
    reshard (``common.staged_reshard``), never a replicate-then-repartition;
    a shape it cannot serve takes the plain constraint.
    """
    from common.staged_reshard import (face_to_batch_reshard,
                                       face_to_batch_reshard_supported)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if int(coeffs.shape[1]) % px == 0 and int(coeffs.shape[2]) % py == 0:
        padded = _sjit(_pad_q_op, NamedSharding(mesh_xy, P(None, "x", "y")), ("carrier",))(
            coeffs, int(carrier))
        if face_to_batch_reshard_supported(mesh_xy, padded.shape):
            return face_to_batch_reshard(mesh_xy)(padded)
        return _sjit(_id_op, NamedSharding(mesh_xy, P(("x", "y"), None, None)))(padded)
    return _sjit(_pad_q_op, NamedSharding(mesh_xy, P(("x", "y"), None, None)), ("carrier",))(
        coeffs, int(carrier))


@lru_cache(maxsize=16)
def _split_pad_kernel(mesh_xy: Mesh, n_val: int, n_cond: int,
                      nv_pad: int, nc_pad: int, n_rmu_pad: int,
                      coupling_legs: bool = True):
    """Module-level cached JIT splitting fine ``(psi, enk)`` into BSE carriers."""
    x4 = NamedSharding(mesh_xy, P(None, None, None, "x"))
    y4 = NamedSharding(mesh_xy, P(None, None, None, "y"))
    rep = NamedSharding(mesh_xy, P())
    sh_c_y_cx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_v_x_vy = NamedSharding(mesh_xy, P(None, "y", None, "x"))
    if coupling_legs:
        out_sh = (x4, y4, x4, y4, rep, rep)
    else:
        out_sh = (x4, y4, sh_c_y_cx, sh_v_x_vy, rep, rep)

    @partial(jax.jit, out_shardings=out_sh)
    def _split_pad(psi, enk):
        # psi (nk_f, n_val+n_cond, ns, n_mu); enk (nk_f, n_val+n_cond).
        psi_v = psi[:, :n_val]
        psi_c = psi[:, n_val:n_val + n_cond]
        psi_v = jnp.pad(psi_v, ((0, 0), (0, nv_pad - n_val), (0, 0),
                                (0, n_rmu_pad - psi.shape[3])))
        psi_c = jnp.pad(psi_c, ((0, 0), (0, nc_pad - n_cond), (0, 0),
                                (0, n_rmu_pad - psi.shape[3])))
        # ε pad = SIGNED SENTINEL, not zero (module note): ΔE = ε_c − ε_v is
        # the diagonal of the operator the BSE drivers diagonalise.
        eps_v = jnp.pad(enk[:, :n_val], ((0, 0), (0, nv_pad - n_val)),
                        constant_values=-PAD_EPS_GUARD_RY)
        eps_c = jnp.pad(enk[:, n_val:n_val + n_cond],
                        ((0, 0), (0, nc_pad - n_cond)),
                        constant_values=PAD_EPS_GUARD_RY)
        if coupling_legs:
            psi_v_x = jax.lax.with_sharding_constraint(psi_v, x4)
            psi_v_y = jax.lax.with_sharding_constraint(psi_v, y4)
            psi_c_x = jax.lax.with_sharding_constraint(psi_c, x4)
            psi_c_y = jax.lax.with_sharding_constraint(psi_c, y4)
            return psi_v_x, psi_v_y, psi_c_x, psi_c_y, eps_v, eps_c
        psi_c_x = jax.lax.with_sharding_constraint(psi_c, x4)
        psi_v_y = jax.lax.with_sharding_constraint(psi_v, y4)
        psi_c_y_cx = jax.lax.with_sharding_constraint(psi_c, sh_c_y_cx)
        psi_v_x_vy = jax.lax.with_sharding_constraint(psi_v, sh_v_x_vy)
        return psi_c_x, psi_v_y, psi_c_y_cx, psi_v_x_vy, eps_v, eps_c

    return _split_pad


#: Minimum verified global sub-gap (eV) for tightening the coarse H-transform
#: valence window on downfolded bundles (Kohn-analytic exponential localization:
#: < 0.1 meV off-grid H-transform error while strictly refusing entangled bands
#: or split multiplets).
DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV = 0.5


def _resolve_coarse_valence_window(
    params: dict,
    *,
    wfn,
    n_val: int,
    qp_rotations_file: str | None,
    is_downfolded: bool,
    htransform_a_band: int | None = None,
    log_fn=log.debug,
) -> dict:
    """Optionally tighten ``params['nval']`` across verified multiplet-clean global gaps.

    Skipped whenever ``qp_rotations_file is not None`` or an explicit
    window-relative ``htransform_a_band is not None`` is supplied (since
    shifting ``params['nval']`` would silently shift a window-relative band
    index).

    1. For all diagonal-QP / DFT fine-grid runs with ``params['nval'] == wfn.nelec``
       and ``n_val < wfn.nelec``, isolates the upper valence manifold above any
       verified ``>= 3.0 eV`` deep semicore gap (``LOWER_MANIFOLD_MIN_GAP_EV``).
    2. On downfolded bundles (``is_downfolded=True``, ``decouple_galerkin_nodes=True``)
       when ``params['nval'] > n_val``, also searches for a higher verified
       multiplet-clean global sub-gap ``>= DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV``
       (0.5 eV) at or below ``nelec - n_val``.
       Absolute band alignment for ``eqp_co_corrections`` and ``dipole.h5`` is exact
       because ``initialize_wfns`` indexes ``[nelec - nval, nelec + ncond)`` in
       absolute WFN band numbers and ``b_min = params['nval'] - n_val`` tracks the
       same shift.
    """
    _wfn_nelec = getattr(wfn, "nelec", None)
    _energies = getattr(wfn, "energies", None)
    if (qp_rotations_file is not None
            or htransform_a_band is not None
            or _wfn_nelec is None
            or _energies is None):
        return params
    nelec = int(_wfn_nelec)
    cur_nval = int(params["nval"])
    if int(n_val) >= cur_nval or int(n_val) >= nelec:
        return params

    from isdf.galerkin import find_gapped_lower_manifold_split
    occs = getattr(wfn, "occs", None)
    req_b_min = nelec - int(n_val)
    cur_b_start = max(0, nelec - cur_nval)

    # Tier 1: verified >= 3.0 eV deep semicore isolation (native + downfolded)
    if cur_nval == nelec:
        _split = find_gapped_lower_manifold_split(
            _energies,
            requested_b_min=req_b_min,
            nelec=nelec,
            occs=occs,
        )
        if _split.isolated and int(_split.b_split) > cur_b_start:
            new_nval = nelec - int(_split.b_split)
            log_fn(
                f"  [kgrid_fine] isolating upper valence manifold above verified "
                f"{_split.global_gap_ev:.2f} eV semicore gap: "
                f"nval {cur_nval} -> {new_nval} "
                f"(omitting deep semicore [0, {int(_split.b_split)}))"
            )
            params = dict(params, nval=new_nval)
            cur_nval = new_nval
            cur_b_start = int(_split.b_split)

    # Tier 2: downfolded bundles with tight BSE fine window (n_val < cur_nval)
    if bool(is_downfolded) and cur_nval > int(n_val):
        _sub = find_gapped_lower_manifold_split(
            _energies,
            requested_b_min=req_b_min,
            nelec=nelec,
            occs=occs,
            min_gap_ev=DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV,
        )
        if _sub.isolated and int(_sub.b_split) > cur_b_start:
            new_nval = nelec - int(_sub.b_split)
            log_fn(
                f"  [kgrid_fine] downfolded bundle: tightening coarse valence fit "
                f"window above verified {_sub.global_gap_ev:.2f} eV multiplet-clean "
                f"global sub-gap: nval {cur_nval} -> {new_nval} "
                f"(fitting valence [{int(_sub.b_split)}, {nelec}), "
                f"BSE fine window needs {int(n_val)}v)"
            )
            params = dict(params, nval=new_nval)
        elif cur_nval > 2 * int(n_val):
            log_fn(
                f"  [kgrid_fine] downfolded bundle: retaining nval={cur_nval} "
                f"(BSE fine window needs {int(n_val)}v) — no verified >= "
                f"{DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV:.1f} eV multiplet-clean global "
                f"sub-gap inside [{cur_b_start}, {req_b_min}]"
            )
    return params


def _deck_full_bse_enabled(params: dict, data: dict | None = None) -> bool:
    """Return True when ``full_bse`` is explicitly enabled in ``params`` or ``data``."""
    if data is not None and bool(data.get("full_bse", False)):
        return True
    from gw.gw_config import _DECK_NAMED_KEYS
    from .bse_deck import as_bool
    named = params.get(_DECK_NAMED_KEYS)
    if named is not None:
        return "full_bse" in named and as_bool("full_bse", params.get("full_bse", ""))
    raw = params.get("full_bse")
    if isinstance(raw, bool):
        return raw
    if raw is None or str(raw).strip() == "":
        return False
    return as_bool("full_bse", raw)


def _interpolate_bse_data_to_grid(
    data: dict,
    fine_grid: tuple[int, int, int],
    restart_file: str,
    input_file: str,
    mesh_xy: Mesh,
    *,
    head_channel: dict | None = None,
    htransform_a_band: int | None = None,
    htransform_rank_record_fn=None,
    htransform_quality_record_fn=None,
    eqp_file: str | None = None,
    qp_rotations_file: str | None = None,
    velocity_file: str | None = None,
    velocity_full_window: bool = False,
    velocity_pair_rule: str = "mask",
    velocity_pair_gap_ev: float = 0.05,
    velocity_position_fix: bool = False,
    fine_shift=(0.0, 0.0, 0.0),
    coupling_legs: bool = True,
    wfn=None,
    sym=None,
    log_fn=log.debug,
) -> dict:
    """Interpolate the WHOLE coarse BSE ``data`` bundle onto ``fine_grid``.

    ``fine_shift`` is ``kgrid_fine_shift`` (kgrid.x's dk, fractions of one
    fine step): ψ and ε are evaluated at k_i = (i + dk)/N.  Only k − k' enters
    the direct term, and that difference does not depend on dk, so W stays on
    the unshifted fine q grid; the Q = 0 exchange tile is k-independent.

    The single coarse→fine densification the ``kgrid_fine`` knob drives, living
    in the GENERAL init so EVERY solver consumes a fine-grid bundle unchanged.
    Each piece goes through the shared builder its exciton_bands sibling uses
    (until 2026-07-31 the W leg was a SECOND, eager copy — ``local_ifftn3``/
    ``local_fftn3`` outside any shard_map, all-gathering the (μ,ν)-sharded W
    per rank; audit P0-4):

      * ψ_{v,c}(k) and QP ε_{v,c}(k) on the fine mesh ← ONE htransform fH
        (``bandstructure.htransform.initialize_wfns`` +
        ``bandstructure.bse_setup.compute_wfns_fi`` with ``kgrid_fine=fine_grid``);
        the fH is built over the full loaded band window and only the BSE
        sub-window [nval−n_val, nval+n_cond) is returned (interior, guarded).
      * V_Q exchange q=0 tile ← CARRIED THROUGH unchanged by default.  A Q=0
        exciton's exchange is the single q=0 tile (dense in k,k'), and that
        tile's BODY is built from the centroids and the G-sphere alone, so it
        is k-grid-INVARIANT: densifying it is unnecessary.  Only the rank-1
        head scalar ``<v>_mBZ`` is grid-dependent (the cell is BZ/N_k).  The
        deck's ``head_minibz_average`` key (default off) chooses: OFF keeps the
        coarse bundle's tile exactly, deck ``vhead`` and all; ON rebuilds it
        through ``bse.vq_interp.build_vq_evaluator`` (the SAME builder
        exciton_bands calls) at Q=0 with the FINE mini-BZ head
        (``minibz_head_vlr(..., kgrid=fine_grid)``), replacing the disk body
        and the deck head.  Until 2026-08-09 this path forced the ON branch
        unconditionally, ignoring the key — see the block comment below.
      * W direct ← ``make_w_densifier(output='k')`` — the ONE sharded
        coarse→fine densifier (shard_map FFTs + jitted per-pair R embedding, (μ,ν)
        sharding preserved end to end); the exciton_bands ``--w-coarse-grid``
        flag runs the SAME factory with ``output='R'``.  ``kgrid_fine`` drives
        it automatically (the banner below is the "W-pad fired" proof).
        Its operand is the head-EXCLUDED body and the Γ head is re-attached
        analytically afterwards — see ``head_channel`` below.

    Band dims (n_val/n_cond and their mesh-pads), n_rmu(_pad), and the q=0 head
    projectors g0 are grid-INVARIANT and carried through untouched; only the k
    axis (and W's k-axes) change.  Returns a new bundle with the SAME keys.

    Parameters
    ----------
    eqp_file : str or None
        The wedge ``eqp1.dat`` (``eqp_corrections``).  Its QP energies enter the fH
        through ``initialize_wfns``, the one reader on this path, so the fine
        ε are quasiparticle; the coarse bundle's ε are not re-sliced after.
    qp_rotations_file : str or None
        The GW run's ``qp_wfn_rotations.h5`` (``qp_rotations_file``, exclusive
        with ``eqp_file``).  The htransform's compact states take the QP block
        (``fh_interp.resolve_qp_hamiltonian_state``, C_QP = Uᵀ C_DFT), so the fH
        is f(H_QP) = U f(E_QP) Uᴴ and the fine ψ, ε are its eigenstates, while
        W, V, the ISDF tensors and the long-range anchor stay the bundle's.
        The velocity is carried in the DFT rows it was measured in: its
        lattice image Cᵀ v C* equals C_QPᵀ (Uᴴ v U) C_QP* for a unitary U, and
        the fine QP states take it from there; the on-grid state identity is
        read against the rotated rows.
    velocity_file : str or None
        The COARSE WFN's ``dipole.h5`` (``dipole_file``).  Authenticated against
        the deck WFN before the fit, then carried through the same htransform
        as ψ (:func:`densified_dipoles`); the bundle's ``dipoles`` key holds
        the fine-grid window dipoles in its own ψ gauge, ``None`` without it.
    velocity_full_window : bool
        Pass ``full_window`` to :func:`densified_dipoles`, so ``dipoles``
        also holds the velocity over every window pair (TD-aGW).
    velocity_pair_rule, velocity_pair_gap_ev : str, float
        :func:`densified_dipoles`' ``pair_rule`` / ``pair_gap_ev`` (the
        same-occupation pairs of ``r_window``).
    velocity_position_fix : bool
        With ``eqp_file``: the exact-position fix of
        :func:`densified_dipoles` (``qp_states``), opt-in
        (``dipole_position_fix``); off, ``v/ΔE_RQ`` and the mixing receipt.
    head_channel : dict or None
        C1's split-and-reattach hand-off from the loader, ``None`` on the
        ``legacy`` arm.  When present it carries ``whead`` (the head scalar the
        loader would have injected at q=0, Ry·bohr³), ``cell_volume`` (Ω), and
        optionally ``gamma_cell`` (``"fine"`` = C1, ``"coarse"`` = the red
        twin).  Its presence is also the SIGNAL that the loader deferred the
        injection, so the W tile in ``data`` is the pre-injection body; the two
        must not disagree, which is why one dict carries both the decision and
        the numbers rather than a flag beside a value.
    """
    from bandstructure import fh_interp as ht
    from bandstructure.bse_setup import compute_wfns_fi
    from gw.gw_config import (
        read_lorrax_input,
        resolve_band_request,
    )

    from . import vq_interp

    coarse_grid = (int(data["nkx"]), int(data["nky"]), int(data["nkz"]))
    fine_grid = tuple(int(s) for s in fine_grid)
    for a, (f, c) in enumerate(zip(fine_grid, coarse_grid)):
        if c <= 0 or f < c:
            raise ValueError(
                f"kgrid_fine axis {a}: fine {f} must be at least the coarse "
                f"restart extent {c}; trigonometric densification cannot "
                f"coarsen an axis.")
    n_val = int(data["n_val"]); n_cond = int(data["n_cond"])
    nv_pad = int(data["n_val_pad"]); nc_pad = int(data["n_cond_pad"])
    n_rmu = int(data["n_rmu"]); n_rmu_pad = int(data["n_rmu_pad"])
    nk_f = fine_grid[0] * fine_grid[1] * fine_grid[2]
    log_fn(f"[kgrid_fine] coarse {coarse_grid[0]}x{coarse_grid[1]}x{coarse_grid[2]}"
           f" → fine {fine_grid[0]}x{fine_grid[1]}x{fine_grid[2]} "
           f"({nk_f} k-pts); interpolating ψ/ε (htransform), V_Q (vq_interp), "
           f"W (per-pair Wigner-Seitz embedding in R)")

    params = read_lorrax_input(input_file)
    # The deck's Sigma window: number_bands_protected resolves as in gw.
    from .bse_window import _parse_wfn_path
    if wfn is not None:
        wfn_sym = (wfn, sym if sym is not None else wfn.symmetry())
    else:
        wfn_sym = ht.setup_wfn_and_sym(_parse_wfn_path(input_file), mesh_xy=mesh_xy)
    resolve_band_request(params, wfn_sym[0], log_fn)
    from file_io.commit_state import rank0_read_payload
    from file_io.restart_bundle import read_downfold_provenance
    _restart_exists = (
        restart_file is not None
        and bool(rank0_read_payload(
            os.fspath(restart_file),
            stage="bse_densify.restart.isfile",
            read=lambda: os.path.isfile(os.fspath(restart_file)),
            mesh=mesh_xy,
        ))
    )
    _is_downfolded = _restart_exists and read_downfold_provenance(restart_file) is not None
    # Isolate the upper valence manifold above verified multiplet-clean global gaps
    # (deep semicore >= 3.0 eV always; downfolded sub-manifold >= 0.5 eV when
    # tight BSE fine windows sit far above deeper valence manifolds).
    params = _resolve_coarse_valence_window(
        params,
        wfn=wfn_sym[0],
        n_val=int(n_val),
        qp_rotations_file=qp_rotations_file,
        is_downfolded=bool(_is_downfolded),
        htransform_a_band=htransform_a_band,
        log_fn=log_fn,
    )
    fine_shift = tuple(float(x) for x in fine_shift)
    nc_coarse = coarse_conduction_count(params, n_cond, log_fn=log_fn)
    n_extra_guard = 0
    if nc_coarse is not None:
        # The H-transform's window is the deck's [nelec - nval, nelec + ncond);
        # number_cond_bands_coarse narrows its conduction side, or widens it
        # with guard bands loaded above ncond (initialize_wfns' one lever).
        n_extra_guard = max(0, nc_coarse - int(params["ncond"]))
        params = dict(params, ncond=min(int(params["ncond"]), nc_coarse))

    # The restart and fresh htransform WFN first meet at this seam.
    from file_io.qp_wfn import refuse_conflicting_qp_state_sources
    refuse_conflicting_qp_state_sources(
        wfn_path=_parse_wfn_path(input_file),
        state_artifact_path=restart_file,
        where="kgrid_fine restart/htransform state")

    # P0-12b: On kgrid_fine + local_fields=true (need_W=False, read_psi=False),
    # both unfold_parent_faces AND _densified_w are skipped. Authenticate
    # coulomb_policy (sys_dim, mc_average_vcoul_body, use_bgw_vcoul,
    # bare_coulomb_cutoff) and coarse kgrid/nspinor unconditionally right here.
    from file_io.restart_bundle import read_coulomb_policy_from_h5 as _read_cp_dens
    _dens_cp = _read_cp_dens(restart_file) if _restart_exists else None
    if isinstance(_dens_cp, dict):
        _dens_bad = []
        if params.get("sys_dim") is not None and _dens_cp.get("sys_dim"):
            if str(int(params["sys_dim"])) != str(_dens_cp["sys_dim"]).strip():
                _dens_bad.append(
                    f"sys_dim: restart={_dens_cp['sys_dim']!r} vs deck={int(params['sys_dim'])!r}"
                )
        for _bk in ("mc_average_vcoul_body", "use_bgw_vcoul"):
            if params.get(_bk) is not None and _dens_cp.get(_bk):
                _db = str(params[_bk]).strip().lower() in ("true", "1", "yes")
                _fb = str(_dens_cp[_bk]).strip().lower() in ("true", "1", "yes")
                if _db != _fb:
                    _dens_bad.append(f"{_bk}: restart={_fb} vs deck={_db}")
        if params.get("bare_coulomb_cutoff") not in (None, "") and _dens_cp.get("bare_coulomb_cutoff"):
            try:
                if abs(float(params["bare_coulomb_cutoff"]) - float(_dens_cp["bare_coulomb_cutoff"])) > 1e-6:
                    _dens_bad.append(
                        f"bare_coulomb_cutoff: restart={_dens_cp['bare_coulomb_cutoff']!r} "
                        f"vs deck={params['bare_coulomb_cutoff']!r}"
                    )
            except (TypeError, ValueError):
                pass
        if _dens_bad:
            raise ValueError(
                f"GATE bse_densify_coulomb_policy: {restart_file} disagrees with deck "
                f"{input_file!r} ({'; '.join(_dens_bad)}); regenerate the GW restart."
            )
    if wfn_sym is not None and getattr(wfn_sym[0], "kgrid", None) is not None:
        _w_kg = tuple(int(x) for x in np.asarray(wfn_sym[0].kgrid).reshape(-1)[:3])
        if _w_kg != tuple(int(x) for x in coarse_grid):
            raise ValueError(
                f"GATE bse_densify_kgrid_mismatch: {restart_file} coarse kgrid="
                f"{tuple(int(x) for x in coarse_grid)} != WFN kgrid={_w_kg}."
            )
    if (
        data.get("w_loaded", True)
        and data.get("W_q") is not None
        and _deck_full_bse_enabled(params, data)
    ):
        from .bse_nontda import check_restart_reciprocity
        check_restart_reciprocity(data["W_q"], log=log_fn, input_file=input_file)

    # ── WHICH ISDF BASIS THE htransform FITS IN ───────────────────────────
    # On a NATIVE bundle: the deck's own table, and ``keep`` is None — this
    # block is then a no-op and everything below is the program it always was.
    #
    # On a DOWNFOLDED bundle the two questions come apart, and the densifier
    # has to answer them through ``exciton_bands.resolve_isdf_basis``, the ONE
    # owner of this contract.  The nodal fit evaluates its basis at the
    # ordered ``keep`` rows, so it is born at μ_S.
    # Without that route, the pad below is asked for
    # (μ_S_pad − μ_L) columns — NEGATIVE — and the run dies in ``jnp.pad``
    # with an index error that names neither the downfold nor the basis.
    # Same defect class as PIPELINE_HEALTH row 4, which closed this for
    # exciton_bands and never reached the ``kgrid_fine`` path.
    from .exciton_bands import resolve_isdf_basis
    centroids_path, keep_idx = resolve_isdf_basis(
        restart_file, params, input_file, n_rmu_bundle=n_rmu, log=log_fn,
        fft_grid=tuple(int(x) for x in wfn_sym[0].fft_grid))
    params["centroids_file"] = centroids_path
    # HOST numpy closed over the trace, not a device_put: an eager device_put
    # of a host array is the hidden-all-gather site; a numpy array becomes an
    # HLO constant and is process-local by construction.
    keep = None if keep_idx is None else np.asarray(keep_idx, dtype=np.int32)

    # ── ψ_{v,c}(k_fine), ε_{v,c}(k_fine): ONE htransform fH ───────────────
    # On a downfolded bundle, child centroids are BSE-window back-map targets
    # (often much smaller than the full Galerkin node budget), so decouple the
    # Galerkin nodal basis from the downfolded centroid targets.
    _fit_subset = keep
    (wfn, sym, meta, _mesh, basis,
     enk_sigma) = ht.initialize_wfns(
         input_file, params, log_fn, mesh_xy=mesh_xy, eqp_file=eqp_file,
         centroid_subset_idx=_fit_subset,
         rank_record_fn=htransform_rank_record_fn,
         wfn_sym=wfn_sym, n_guard_bands=n_extra_guard,
         decouple_galerkin_nodes=bool(_is_downfolded))
    # Read only the authoritative guarded fit window, after the fit releases
    # its temporaries. Authentication still precedes every velocity field read.
    velocity = None
    if velocity_file is not None:
        velocity = _read_stored_velocity_sharded(
            velocity_file, wfn=wfn, wfn_path=_parse_wfn_path(input_file),
            sym=sym, mesh=mesh_xy, band_range=basis.band_range)
    ctilde, B_at_mu = basis.ctilde, basis.basis_at_nodes
    if qp_rotations_file is not None:
        # f(H_QP) in the nodal basis: the QP block of the compact rows rotated
        # by U, its energies E_QP; refuses a block outside the fitted window.
        # The states at the nodes and at the back-map targets (the centroids,
        # where ψ_fine is read) take the same rotation.
        ctilde, enk_sigma, _, B_at_mu = ht.resolve_qp_hamiltonian_state(
            basis=basis, enk_sigma=enk_sigma, sym=sym, meta=meta, wfn=wfn,
            wfn_path=_parse_wfn_path(input_file),
            qp_rotations_file=qp_rotations_file, log_fn=log_fn,
            nodes=B_at_mu)
    nb_window = int(ctilde.shape[1])
    nval_in = int(params["nval"])          # window-relative CBM index
    b_min, b_max = nval_in - n_val, nval_in + n_cond
    if b_min < 0 or b_max > nb_window:
        raise ValueError(
            f"kgrid_fine BSE window [{b_min},{b_max}) escapes the htransform fH "
            f"window [0,{nb_window}); the deck's nval and "
            f"number_cond_bands_coarse (or ncond) must load >= {n_val} valence "
            f"and >= {n_cond} conduction bands.")
    # SPLASH RADIUS OF THE f-SHOULDER (``2026-08-11-fifth-wall-is-the-f-\
    # transform-shoulder.md`` §7, audited here).  The check above refuses
    # ``b_max > nb_window`` and so PERMITS ``b_max == nb_window`` — a deck
    # whose ``nband`` equals ``nval + ncond`` has no conduction guard at all
    # and lands exactly where the refit did: f(eps) is identically zero at and
    # above ``max_k eps`` of the window's own top band, so the top of the BSE
    # conduction selection comes back from eigh as a null-space direction.
    # ``compute_wfns_fi``'s f-shoulder gate refuses; this says it first, in
    # the deck's own vocabulary.
    _n_guard = nb_window - b_max
    if _n_guard < 4:
        log.warning(f"kgrid_fine: only {_n_guard} conduction guard "
                    f"band(s) above the BSE window [{b_min},{b_max}) inside the "
                    f"{nb_window}-band htransform window.  The f-transform's shift "
                    f"is max_k eps of THAT window's top band, so f == 0 there and "
                    f"the shoulder below it carries ~1% of fH's weight; the top of "
                    f"the returned window may be arbitrary.  Raise "
                    f"number_cond_bands_coarse (or ncond).",
                    extra=message(
                        id="bse_coarse_guard_bands_few",
                        found=("number_cond_bands_coarse - number_cond_bands_fine",
                               str(_n_guard)),
                        needs="at least 4",
                        fix="raise number_cond_bands_coarse (or ncond)"))
    bundle = compute_wfns_fi(
        ctilde=ctilde, B_at_mu=B_at_mu, enk_sigma=enk_sigma,
        kgrid_co=coarse_grid, kgrid_fine=fine_grid, kgrid_shift=fine_shift,
        band_window_fi=(b_min, b_max), mesh_xy=mesh_xy, log_fn=log_fn,
        a_band_index=htransform_a_band,
        batch_size=int(params.get("wfn_fi_q_chunk", 0)),
        htransform_quality_record_fn=htransform_quality_record_fn,
        return_coeffs=velocity is not None, n_mu_out=n_rmu_pad,
        need_x=False)
    htransform_layout = getattr(bundle, "layout", None)
    dipoles = None
    if velocity is not None:
        from common.collectives import gather_to_host
        probe = None
        if any(fine_shift):
            # No point of a shifted grid is a coarse k, so the interpolant's
            # on-grid identities are read on a probe batch AT the coarse k.
            probe = compute_wfns_fi(
                ctilde=ctilde, B_at_mu=B_at_mu, enk_sigma=enk_sigma,
                kgrid_co=coarse_grid, q_list=np.asarray(sym.unfolded_kpts),
                band_window_fi=(b_min, b_max), mesh_xy=mesh_xy, log_fn=log_fn,
                a_band_index=htransform_a_band,
                batch_size=int(params.get("wfn_fi_q_chunk", 0)),
                return_coeffs=True, n_mu_out=n_rmu_pad,
                need_x=False)
        dipoles = densified_dipoles(
            velocity, sym=sym, basis=basis, fine=bundle,
            fh_energies=np.asarray(gather_to_host(enk_sigma)).T,
            coarse_grid=coarse_grid, n_val=n_val, window_start=b_min,
            a_band_index=htransform_a_band, mesh_xy=mesh_xy, log_fn=log_fn,
            full_window=velocity_full_window,
            qp_states=(eqp_file is not None or qp_rotations_file is not None)
            and bool(velocity_position_fix),
            pair_rule=velocity_pair_rule, pair_gap_ev=velocity_pair_gap_ev,
            mixing_receipt=eqp_file is not None or qp_rotations_file is not None,
            probe=probe,
            state_ctilde=None if qp_rotations_file is None else ctilde)
        del probe
        del bundle.coeffs_fi, velocity

    split_fn = _split_pad_kernel(
        mesh_xy, int(n_val), int(n_cond), int(nv_pad), int(nc_pad), int(n_rmu_pad),
        coupling_legs=bool(coupling_legs))
    psi_c_Y_cX = psi_v_X_vY = None
    if coupling_legs:
        psi_v_X, psi_v_Y, psi_c_X, psi_c_Y, eps_v, eps_c = split_fn(
            bundle.psi_rmu_Y, bundle.enk_full)
    else:
        psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_v, eps_c = split_fn(
            bundle.psi_rmu_Y, bundle.enk_full)
        psi_v_X = psi_c_Y = None
    # Fine states and optional dipoles retain the interpolation results.
    # Drop the fitted basis, unsplit bundle, and cached WS pair-code tables
    # before V/W interpolation and BSE Davidson/Haydock allocate HBM.
    del basis, ctilde, B_at_mu, enk_sigma, bundle
    ht.clear_node_tables()

    # ── V_Q exchange q=0 tile on the fine grid ────────────────────────────
    # A Q=0 exciton's exchange kernel is DENSE in (k,k') through the ONE q=0
    # tile (the since-deleted bse_serial single-device matvec); so the fine
    # k-grid's exchange q-set is just q=0.
    #
    # WHAT IS AND IS NOT GRID-DEPENDENT.  The q=0 exchange BODY
    # V_{μν} = Σ_{G≠0} conj(ζ̃_{0,μ}(G)) v(G) ζ̃_{0,ν}(G) is built from the
    # centroids and the G-sphere alone — it never sees the k-grid, so it needs
    # no densification and the coarse bundle's tile is already the fine grid's
    # answer.  The ONE k-grid-dependent piece is the rank-1 HEAD scalar, whose
    # mini-BZ cell average <v>_mBZ is taken over BZ/N_k and therefore shrinks
    # coarse→fine.  That rescale is what the original rebuild (964c682b,
    # 2026-07-20) was after, and its comment said so.
    #
    # It bought the rescale by forcing ``head_minibz_average=True`` and
    # REPLACING the whole tile, which cost two things the deck never agreed to:
    # (i) the opt-in mini-BZ head average — documented in KNOWN_FAILURES as
    # averaging the WRONG MOMENT (a scalar <v> where the nonanalytic head needs
    # the 3×3 second moment <v q_a q_b>) — reached every coarse→fine user who
    # had not set the key; and (ii) the deck's exact disk body and its
    # loader-injected ``vhead`` rank-1 head (``bse_head._inject_q0_head``)
    # were discarded and substituted by an LR-only model reconstruction.
    #
    # Both now follow the deck's ``head_minibz_average`` key, default off, like
    # every other reader of that key in the tree (``exciton_bands.main``'s
    # ``head_mbz``, ``head_correction.HeadResolver``'s ``analytic_sphere``,
    # ``vq_interp.build_vq_evaluator``).  What the OFF arm gives
    # up is only the head RESCALE, and at Q=0 the head is annihilated by
    # ⟨u_ck|u_vk⟩ = 0 up to the ISDF orthogonality residual
    # (LT_HEAD_PROBLEM.md §2.1) — so a stale head SCALE is inert to that
    # residual, while a replaced BODY is not.
    head_mbz = bool(params.get("head_minibz_average", False))
    if head_mbz:
        # Opt-in: rebuild the tile with the FINE mini-BZ head via the SAME
        # vq_interp builder exciton_bands uses; the body is the b26p/stencil
        # model reproduced at the q=0 training point (run_nulls certifies the
        # reproduction).  Uses embedded ``zeta_vq_lr`` in ``tmp/interactions.h5``
        # with zero ``zeta.h5`` on disk, falling back to sibling ``zeta.h5`` /
        # ``zeta_q.h5`` only for pre-1.0 bundles.
        from file_io.commit_state import agreed_path_exists
        from file_io.paths import resolve_zeta_path
        _zeta_cand = resolve_zeta_path(os.path.dirname(os.path.abspath(restart_file)))
        _zeta_opt = (
            _zeta_cand
            if agreed_path_exists(_zeta_cand, is_file=True, mesh=mesh_xy)
            else None
        )
        vqm = vq_interp.build_vq_evaluator(
            restart_file, mesh_xy, n_rmu_pad, zeta_file=_zeta_opt,
            input_file=input_file, head_minibz_average=True,
            log_fn=log_fn,
            run_diagnostics=bool(params["sigma_freq_debug_output"]))
        gstar, head_val = vq_interp.minibz_head_vlr(
            vqm.zx, vqm.prep, np.zeros(3), kgrid=fine_grid)
        V_q0 = vqm.eval_vq(jnp.zeros(3), vqm.prep["V_SRc"], vqm.pinvF,
                           vqm.coeffs_packed,
                           jnp.asarray(head_val, dtype=jnp.float64),
                           jnp.asarray(gstar, dtype=jnp.int32))
        V_q0 = _sjit(_hermitize_xy_op, NamedSharding(mesh_xy, P("x", "y")), ("mesh_xy",))(
            V_q0, mesh_xy=mesh_xy)   # Hermitize (stencil residue) via ppermute
        log_fn(f"[kgrid_fine] V_q0 exchange tile REBUILT via vq_interp "
               f"eval_vq(Q=0), fine mini-BZ head <v_LR>={head_val:.4f} "
               f"(gstar={gstar}) — head_minibz_average=true (deck opt-in).  "
               f"The deck's disk body and vhead rank-1 head are REPLACED; that "
               f"average is the scalar <v>, not the moment tensor the head "
               f"needs (tests/KNOWN_FAILURES.md).")
    else:
        V_q0 = data["V_q0"]
        log_fn("[kgrid_fine] V_q0 exchange tile CARRIED THROUGH from the "
               "coarse bundle unchanged (head_minibz_average off = the "
               "default): the q=0 body is k-grid-independent and the deck's "
               "loader-injected vhead rank-1 head is preserved exactly.  The "
               "head SCALE carried is the coarse mini-BZ <v>; at Q=0 the head "
               "is annihilated by ISDF orthogonality, so the stale scale is "
               "inert to the orthogonality residual (LT_HEAD_PROBLEM.md §2.1). "
               "Set head_minibz_average=true to rebuild with the fine mini-BZ "
               "head instead.")

    # ── W direct: coarse W_q → ifft(R) → per-pair WS embedding → fine → fft
    # back, all inside the ONE sharded densifier (shard_map FFTs + jitted embedding with
    # out_shardings) — the (μ,ν) sharding never drops, so per-rank peak is the
    # local (μ_loc, ν_loc, nk_fine) tile, never a replicated N_μ² array.
    # srlr, the only model: the interpolant sees W minus its fitted long-range
    # model (head and, in a slab, the G_z channels), which is added back
    # exactly at every fine q (``_srlr_terms``).
    resolve_w_head_densify(None, params)                  # an old value refuses here

    def _densified_w():
        """W on the fine grid (directly in R-space) and its fine Γ head diagonal ``q0_head_ry``."""
        # Popped: once the fine W_R exists the coarse tile has no reference left.
        W_coarse = data.pop("W_q")
        # The tile's μ positions, read and receipt-checked ONCE: the embedding, the
        # srlr model rows and the Γ head phase all take this array.
        r_mu = w_tile_centroid_frac(wfn, centroids_path, keep, n_rmu,
                                    restart_file=restart_file, log_fn=log_fn)
        A_c, D_c, A_f, D_f = _srlr_terms(
            restart_file, wfn, sym, meta, params, coarse_grid=coarse_grid,
            fine_grid=fine_grid, n_rmu=n_rmu, n_rmu_pad=int(W_coarse.shape[0]),
            mesh_xy=mesh_xy, input_file=input_file, centroid_frac=r_mu,
            log_fn=log_fn, downfolded=(keep is not None))

        # ── fine Γ head scalar (resolved before R-space update) ───────────────
        q0_head_ry = 0.0
        gamma_head = None
        if head_channel is None and data.get("q0_head_ry", 0.0):
            raise ValueError(
                f"GATE densify_q0_head: coarse bundle carries q0_head_ry="
                f"{data['q0_head_ry']!r} Ry but no head_channel; want 0.  why: "
                f"the fine bundle would lose or mis-scale the Γ head.  fix: the "
                f"loader must defer whead on a densifying run.")
        if head_channel is not None:
            from vcoul import CoulombGeometry
            from .bse_head import q0_head_diagonal
            geom = CoulombGeometry.from_wfn(wfn)
            S_fine = build_w_head_channel(
                wfn, sym, meta, params,
                coarse_grid=coarse_grid, fine_grid=fine_grid,
                whead=head_channel["whead"], ref_grid=coarse_grid,
                input_file=input_file, restart_file=restart_file, geometry=geom,
                mesh=mesh_xy,
                gamma_cell=head_channel.get("gamma_cell", "fine"), log_fn=log_fn,
                static_sample=head_channel.get("static_sample"))
            # The srlr model owns the head at every fine q ≠ 0; this channel
            # keeps Γ only.
            S_gamma = float(np.asarray(S_fine, dtype=np.float64).flat[0])
            if head_channel.get("q0_head", "rank1") == "diagonal":
                q0_head_ry = q0_head_diagonal(
                    S_gamma, head_channel["cell_volume"],
                    int(np.prod(fine_grid)))
                S_gamma = 0.0
            if S_gamma != 0.0:
                gamma_head = (data["g0_X"], data["g0_Y"], S_gamma,
                              head_channel["cell_volume"])

        # Build W_R directly in R-space: W_SR_R + IFFT_ortho(W_LR_q_fi) + const Γ head.
        # Eliminates the full-fine-grid FFT(W_SR) -> IFFT(W_q) round-trip and cuts peak
        # fine-W HBM by 50% for all arbitrary non-commensurate grids.
        emb = w_pair_embedding(coarse_grid, wfn, r_mu,
                               int(W_coarse.shape[0]), meta.sys_dim)
        use_real_w_r = bool(data.get("w_r_static_real", False))
        W_R_fine = densify_w_srlr(
            W_coarse, A_c, D_c, A_f, D_f,
            mesh_xy=mesh_xy, w_spec=P("x", "y", None, None, None),
            fine_grid=fine_grid, embedding=emb, output="R",
            gamma_head=gamma_head, real_output=use_real_w_r)
        del W_coarse, A_c, D_c, A_f, D_f
        log_fn(f"[kgrid_fine] W embedded per centroid pair (Wigner-Seitz) directly in R "
               f"{coarse_grid[0]}x{coarse_grid[1]}x{coarse_grid[2]}→"
               f"{fine_grid[0]}x{fine_grid[1]}x{fine_grid[2]} "
               f"(output='R', dtype={W_R_fine.dtype}, zero fine FFT round-trip) with the "
               f"SR/LR long-range model re-added in R-space")
        if head_channel is not None:
            log_fn(f"[kgrid_fine] fine Γ head: q0_head="
                   f"{head_channel.get('q0_head', 'rank1')}, diagonal "
                   f"{q0_head_ry:.8e} Ry (fine q ≠ 0 heads in the srlr model)")
        W_q0_precond = _w_q0_from_w_r_fn(mesh_xy)(W_R_fine)
        return W_R_fine, W_q0_precond, q0_head_ry

    # A kernel without the direct term (the loader's ``need_W=False``) has no W
    # to densify and no screened head: its placeholder rides through unchanged.
    import time as _time
    from common.production_report import emit_milestone as _emit_milestone
    _t_w_dens = _time.perf_counter()
    if data.get("w_loaded", True):
        W_R_fine, W_q0_precond, q0_head_ry = _densified_w()
        w_updates = {"W_q": None, "W_R": W_R_fine, "_W_q0_for_precond": W_q0_precond}
        _emit_milestone(
            f"Densified screened W {coarse_grid[0]}x{coarse_grid[1]}x{coarse_grid[2]} -> "
            f"{fine_grid[0]}x{fine_grid[1]}x{fine_grid[2]} in R-space",
            elapsed_s=_time.perf_counter() - _t_w_dens,
        )
    else:
        q0_head_ry = 0.0
        w_updates = {"W_q": data["W_q"]}

    out = dict(data)
    out.pop("M", None)
    out.update({
        "psi_c_X": psi_c_X, "psi_c_Y": psi_c_Y,
        "psi_v_X": psi_v_X, "psi_v_Y": psi_v_Y,
        "psi_c_Y_cX": psi_c_Y_cX, "psi_v_X_vY": psi_v_X_vY,
        "eps_c": eps_c, "eps_v": eps_v,
        **w_updates, "V_q0": V_q0, "q0_head_ry": q0_head_ry,
        "V_q_full": None,                       # finite-q resolvent not a fine use
        # The finite-q EXCHANGE tiles survive the densification, on the COARSE
        # q-grid they were stored on, and they are exact there.  V_{μν}(q) is
        # built from ζ_q and the G-sphere; it never sees the BSE k-grid, so the
        # coarse tile IS the fine solve's answer at any Q that lies on the
        # coarse grid.  What the coarse restart cannot supply is a tile at a
        # fine q that is not also a coarse q — that needs an exchange model at
        # arbitrary q (``--vq-mode interp``), not an interpolation of this
        # array, and no such tile is invented here.
        #
        # Kept under a SEPARATE key with its own grid stamp rather than left in
        # ``V_q_full``: every other consumer of ``V_q_full`` (bse_w_exact's
        # finite-q resolvent) indexes it with the bundle's own grid and would
        # silently read the wrong tile on a densified bundle.  ``None`` there is
        # the refusal those consumers already have; this key is opt-in and
        # carries the grid that indexes it.
        "V_q_coarse": data["V_q_full"],
        "V_q_coarse_grid": coarse_grid,
        "nkx": fine_grid[0], "nky": fine_grid[1], "nkz": fine_grid[2],
        # kgrid_fine_shift: the bundle's k rows are (i + dk)/N.
        "k_shift": fine_shift,
        # The fine window dipoles in this bundle's ψ gauge, or None: a
        # densified bundle never slices a dipole file (window_dipoles).
        "dipoles": dipoles,
        "htransform_layout": htransform_layout,
    })
    return out
