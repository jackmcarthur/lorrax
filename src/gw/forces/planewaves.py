"""Functions as rows of plane-wave coefficients, split over all ranks.

A stack ``(k, n, n_G)`` holds ``n`` functions per k: bands, or one function per interpolation point.
Its rows ``n`` are split over the whole mesh.  A matrix between two such sets is a face
``(k, 'x', 'y')``.  The forces need three operations:

* :func:`combine`     ``out_m = sum_n A[m, n] x_n``                (one GEMM);
* :func:`overlaps`    ``A[m, n] = <x_m | y_n>``                    (one GEMM);
* :class:`Convolution` products on the FFT grid summed over k, without communication.

**Spinors.**  The two components of an orbital stand one after the other in its row, so ``n_G`` counts both.  Its values
at the points run over (point, component), the component fastest: two columns, or two functions, belong to a point.
Fields and matrices between points have no spin.

No rank holds more rows than its own, apart from the chunk of plane waves a product works on.

**Real functions.**  Where every k and q equals its opposite, as in a large cell at Gamma, the fields and all sums over
orbitals are real functions of r.  Their rows are LorraX's real ones (:func:`gw.band_tail_fields.real_rows`): half
the memory, a quarter of the work in a product, and two of them share a transform.  :func:`split` turns complex rows
into real ones of their real and imaginary parts in turn, :func:`join` puts them back together.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan

from ..band_tail_crystal import everywhere, here
from ..degen_average import TOL_DEGENERACY_RY
from ..wave_rows import (
    _panels,
    apply_face_to_wave_rows as _apply_face_to_wave_rows,
    compiled as _compiled,
    from_real_rows as _from_real_rows,
    mirrored as _mirrored,
    pack_real_pairs as _pack_real_pairs,
    padded as _padded,
    pair_real_rows as _pair_real,
    real_rows_sharded_program as _real_rows_sharded_program,
    unpack_real_pairs as _unpack_real_pairs,
    unpair_rows as _unpair,
    wave_chunks as _wave_chunks,
    wave_rows_product as _wave_rows_product,
)

ROWS = P(None, ("x", "y"), None)
MIRRORED_ROWS = P(None, "y", None)
FACE = P(None, "x", "y")
REP = P()


def zeros(shape, spec, mesh):
    """Complex zeros, split like ``spec`` from the start (``zeros_like`` of another shape is not)."""
    return jnp.zeros(shape, jnp.complex128, device=NamedSharding(mesh, spec))


def device_face(matrix, mesh):
    """A matrix ``(k, m, n)`` that every host has, as a face."""
    from common.collectives import device_put_process_local
    return device_put_process_local(np.ascontiguousarray(np.asarray(matrix, np.complex128)), NamedSharding(mesh, FACE))


def device_rows(rows, mesh):
    """Rows ``(k, n, n_G)`` that every host has, split over the ranks."""
    from common.collectives import device_put_process_local
    return device_put_process_local(np.ascontiguousarray(rows), NamedSharding(mesh, ROWS))


# ---------------------------------------------------------------------------
# Products with matrices
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _combine_program(mesh, conj: bool, mirrored: bool = False):
    p = int(mesh.shape["x"])
    in_spec = MIRRORED_ROWS if mirrored else ROWS

    def _pw_combine(matrix, rows):
        def one(args):                                              # the work space of one k at a time
            a, x = args
            return _apply_face_to_wave_rows(jnp.conj(a) if conj else a, x, p, already_mirrored=mirrored)
        return lax.map(one, (matrix, rows))
    return _compiled(mesh, _pw_combine, (FACE, in_spec), ROWS)


def combine(matrix, rows, mesh, *, conj: bool = False, mirrored: bool = False):
    """``out[k, m] = sum_n A[k, m, n] rows[k, n]``, ``A`` = ``matrix`` or its conjugate."""
    return _combine_program(mesh, conj, mirrored=mirrored)(matrix, rows)


@lru_cache(maxsize=2)
def _mirror_rows_program(mesh):
    """Pre-gather and mirror ``ROWS`` ``(k, n, n_G)`` to ``P(None, 'y', None)`` in bounded wave chunks."""
    p = int(mesh.shape["x"])

    def _pw_mirror_rows(rows):
        _, n, n_g = rows.shape
        width, starts = _wave_chunks(n_g, float(rows.dtype.itemsize) * float(2 * p * n))

        def one_k(x):
            def step(_, start):
                blk = lax.dynamic_slice_in_dim(x, start, width, axis=1)
                return None, _mirrored(blk, p)
            _, chunks = lax.scan(step, None, starts, unroll=1)
            return jnp.moveaxis(chunks, 0, 1).reshape(p * n, -1)[:, :n_g]

        return lax.map(one_k, _padded(rows, width))

    return _compiled(mesh, _pw_mirror_rows, (ROWS,), MIRRORED_ROWS)


def mirror_rows(rows, mesh):
    """Pre-gather and transpose-mirror ``ROWS`` to ``MIRRORED_ROWS`` ``P(None, 'y', None)``."""
    return _mirror_rows_program(mesh)(rows)


@lru_cache(maxsize=8)
def _interleave_program(mesh, count: int):
    return _compiled(mesh, lambda *a: jnp.stack(a, axis=2).reshape(len(a[0]), -1, a[0].shape[2]), (FACE,) * count, FACE)


@lru_cache(maxsize=8)
def _separate_program(mesh, count: int):
    def _pw_separate(rows):
        rows = rows.reshape(len(rows), -1, count, rows.shape[2])
        return tuple(rows[:, :, i] for i in range(count))
    return _compiled(mesh, _pw_separate, (ROWS,), (ROWS,) * count)


def combine_all(matrices, rows, mesh, *, conj: bool = False, mirrored_rows=None) -> list:
    """:func:`combine` of several matrices with the same rows, which are sent around once."""
    n = len(matrices)
    mat_use = matrices[0] if n == 1 else _interleave_program(mesh, n)(*matrices)
    out = (
        _combine_program(mesh, conj, mirrored=True)(mat_use, mirrored_rows)
        if mirrored_rows is not None
        else combine(mat_use, rows, mesh, conj=conj)
    )
    return [out] if n == 1 else list(_separate_program(mesh, n)(out))


@lru_cache(maxsize=2)
def _split_program(mesh):
    return _compiled(mesh, lambda x, partner: jax.vmap(_unpair)(x, partner), (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _join_program(mesh):
    return _compiled(mesh, lambda x, partner: jax.vmap(_pair_real)(x, partner), (ROWS, REP), ROWS)


def split(rows, partner, mesh):
    """Real rows ``(k, 2 n, n_G)``: real and imaginary part of every function in turn; ``partner`` of the spheres."""
    return _split_program(mesh)(rows, partner)


def join(rows, partner, mesh):
    """The complex functions of :func:`split`."""
    return _join_program(mesh)(rows, partner)


@lru_cache(maxsize=2)
def _complex_program(mesh):
    def _pw_complex_rows(x, partner):
        return jax.vmap(_from_real_rows)(x, partner) if partner.ndim == 2 else _from_real_rows(x, partner)
    return _compiled(mesh, _pw_complex_rows, (ROWS, REP), ROWS)


def complex_rows(rows, partner, mesh):
    """Coefficients of real functions from their real rows."""
    return _complex_program(mesh)(rows, partner)


@lru_cache(maxsize=4)
def _parts_program(mesh, axis: int):
    def _pw_parts(a):
        both = jnp.stack([a.real, a.imag], axis=axis + 1)
        return both.reshape(*a.shape[:axis], -1, *a.shape[axis + 1:])
    return _compiled(mesh, _pw_parts, (FACE,), FACE)


def parts(matrix, axis: int, mesh):
    """A complex face as a real one, real and imaginary part of every row (1) or column (2) in turn."""
    return _parts_program(mesh, axis)(matrix)


@lru_cache(maxsize=8)
def _overlap_program(mesh, mirrored_right: bool = False):
    p = int(mesh.shape["x"])
    right_spec = MIRRORED_ROWS if mirrored_right else ROWS

    def _pw_overlap(left, right):
        if not mirrored_right:
            return lax.map(lambda both: _wave_rows_product(*both, p, conj=True), (left, right))
        _, n_l, n_g = left.shape
        n_r_cols = int(right.shape[1])
        out_dtype = jnp.result_type(left.dtype, right.dtype)
        width, n_panel = _panels(n_g, float(out_dtype.itemsize) * float(p * n_l + n_r_cols))

        def one_k(args):
            a, b = args
            a_c, b_c = jnp.conj(a).astype(out_dtype), b.astype(out_dtype)

            def fetch(j):
                at = jnp.minimum(j * width, n_g - width)
                x = lax.dynamic_slice_in_dim(a_c, at, width, axis=1)
                if n_panel * width > n_g:
                    x = jnp.where(jnp.arange(width) + at >= j * width, x, 0)
                return lax.all_gather(x, "y", axis=0, tiled=True)

            def mul(total, j, x_g):
                at = jnp.minimum(j * width, n_g - width)
                return total + x_g @ lax.dynamic_slice_in_dim(b_c, at, width, axis=1).T

            out = jnp.zeros((p * n_l, n_r_cols), out_dtype)
            now = fetch(0)
            if n_panel > 1:
                def step(carry, j):
                    acc, cur = carry
                    nxt = fetch(j + 1)
                    return (mul(acc, j, cur), nxt), None

                steps = lax.optimization_barrier(jnp.arange(n_panel - 1, dtype=jnp.int32))
                (out, now), _ = lax.scan(step, (out, now), steps, unroll=1)
            return mul(out, n_panel - 1, now)
        return lax.map(one_k, (left, right))
    return _compiled(mesh, _pw_overlap, (ROWS, right_spec), FACE)


def overlaps(left, right, mesh, *, mirrored_right: bool = False):
    """``A[k, m, n] = <left_m | right_n>`` (``right`` on ``MIRRORED_ROWS`` when ``mirrored_right=True``)."""
    return _overlap_program(mesh, mirrored_right=mirrored_right)(left, right)


def project_out_rows(x, basis, mesh, *, mirrored_basis=None):
    """Remove the projection of ``ROWS`` ``x`` onto orthonormal ``ROWS`` ``basis``."""
    if mirrored_basis is not None:
        ov = overlaps(x, mirrored_basis, mesh, mirrored_right=True)
        return x - combine(ov, mirrored_basis, mesh, conj=True, mirrored=True)
    return x - combine(overlaps(x, basis, mesh), basis, mesh, conj=True)


def _divide_energy_diff(num, e_left, e_right, *, tol: float, strict: bool, mask=None, fallback=0.0):
    """``num / (e_right - e_left)`` on a ``FACE`` tile, using ``fallback`` where masked or ``|d|`` is tiny."""
    rows, cols = (lax.axis_index(ax) * n + jnp.arange(n) for ax, n in zip(("x", "y"), num.shape[1:]))
    d = e_right[:, cols][:, None, :] - e_left[:, rows][:, :, None]
    small = (jnp.abs(d) <= tol) if strict else (jnp.abs(d) < tol)
    skip = small if mask is None else (small | ~mask(rows, cols))
    return jnp.where(skip, fallback, num / jnp.where(skip, 1.0, d))


@lru_cache(maxsize=8)
def _energy_diff_program(mesh, mode: str):
    """Unified energy-difference quotient on ``FACE`` (``'mixing'``, ``'denominator'``, ``'diagonal'``, ``'weighted'``)."""
    if mode == "mixing":
        def _pw_energy_diff_mixing(r, r_adjoint, s, energy, weight):
            w_tol = 1.0e-6 * jnp.max(jnp.abs(weight))
            # Use the Taylor slope s whenever weights agree, or when |d| < TOL_DEGENERACY_RY.
            # When weights differ on weakly split bands (1e-6 <= |d| < 1e-4 Ry), divide cleanly
            # so O((w_n - w_m) / (e_n - e_m)) first-order orbital mixing is preserved.
            return _divide_energy_diff(
                r - r_adjoint, energy, energy, tol=TOL_DEGENERACY_RY, strict=False,
                mask=lambda rows, cols: jnp.abs(weight[:, rows][:, :, None] - weight[:, cols][:, None, :]) > w_tol,
                fallback=s,
            )
        return _compiled(mesh, _pw_energy_diff_mixing, (FACE, FACE, FACE, REP, REP), FACE)
    if mode == "denominator":
        def _pw_energy_diff_denominator(a, e_left, e_right, outside):
            return _divide_energy_diff(
                a, e_left, e_right, tol=TOL_DEGENERACY_RY, strict=True,
                mask=lambda rows, _: outside[rows][None, :, None],
                fallback=0.0,
            )
        return _compiled(mesh, _pw_energy_diff_denominator, (FACE, REP, REP, REP), FACE)
    if mode == "diagonal":
        def _pw_energy_diff_diagonal(r, r_adjoint, energy, slope):
            rows, cols = (lax.axis_index(a) * n + jnp.arange(n) for a, n in zip(("x", "y"), r.shape[1:]))
            out = _divide_energy_diff(r - r_adjoint, energy, energy, tol=TOL_DEGENERACY_RY, strict=False, fallback=0.0)
            return jnp.where(rows[:, None] == cols, slope[:, rows][:, :, None], out)
        return _compiled(mesh, _pw_energy_diff_diagonal, (FACE, FACE, REP, REP), FACE)
    if mode == "weighted":
        def _pw_energy_diff_weighted(total, operator, energy, weight, slope):
            rows, cols = (lax.axis_index(s) * n + jnp.arange(n) for s, n in zip(("x", "y"), operator.shape[1:]))
            d = energy[:, cols][:, None, :] - energy[:, rows][:, :, None]
            dw = weight[:, cols][:, None, :] - weight[:, rows][:, :, None]
            w_scale = jnp.maximum(jnp.max(jnp.abs(weight)), 1.0e-30)
            same_w = jnp.abs(dw) <= 1.0e-10 * w_scale
            # Use the 1e-4 Ry Taylor fallback ONLY when weights agree (|w_m - w_n| <= 1e-10 * scale);
            # whenever weights differ, divide cleanly down to TOL_DEGENERACY_RY (1e-6 Ry) so weakly
            # split bands keep their O((w_m - w_n) / (e_m - e_n)) first-order orbital mixing.
            use_fallback = (jnp.abs(d) < TOL_DEGENERACY_RY) | ((jnp.abs(d) < 1.0e-4) & same_w)
            mean = 0.5 * (slope[:, rows][:, :, None] + slope[:, cols][:, None, :])
            coeff = jnp.where(use_fallback, mean, dw / jnp.where(use_fallback, 1.0, d))
            return total + operator * coeff
        return _compiled(mesh, _pw_energy_diff_weighted, (FACE, FACE, REP, REP, REP), FACE, donate_argnums=(0,))
    raise ValueError(f"_energy_diff_program: unknown mode {mode!r}")


@lru_cache(maxsize=2)
def _row_product_program(mesh):
    def _pw_row_product(a, b):
        own = jnp.sum(a.real * b.real + a.imag * b.imag, axis=2).T
        return lax.all_gather(own, ("x", "y"), axis=0, tiled=True).T
    return _compiled(mesh, _pw_row_product, (ROWS, ROWS), REP)


def row_products(left, right, mesh) -> np.ndarray:
    """``Re <left_n|right_n>`` ``(k, n)``, on the host of every rank."""
    return np.asarray(here(_row_product_program(mesh)(left, right)))


@lru_cache(maxsize=16)
def _part_program(mesh, axis: int, count: int, spin_up: bool = False):
    """Tiles of ``count`` rows (``axis = 1``) or columns (2) of every rank, optionally taking spin-up only."""
    p = int(mesh.shape["x" if axis == 1 else "y"])

    def _pw_part(a, start):
        n = a.shape[axis] // p
        if spin_up:
            x = a.reshape(*a.shape[:axis], p, n // 2, 2, *a.shape[axis + 1:])
            x = lax.dynamic_slice_in_dim(x, start, count, axis=axis + 1)
            x = x[(slice(None),) * (axis + 2) + (0,)]
        else:
            x = a.reshape(*a.shape[:axis], p, n, *a.shape[axis + 1:])
            x = lax.dynamic_slice_in_dim(x, start, count, axis=axis + 1)
        return x.reshape(*a.shape[:axis], p * count, *a.shape[axis + 1:])
    return _compiled(mesh, _pw_part, (FACE, REP), FACE)


def part(matrix, axis: int, start: int, count: int, mesh):
    """The face of the interpolation points ``start .. start + count - 1`` of every rank."""
    if count * int(mesh.size) == matrix.shape[axis]:
        return matrix
    return _part_program(mesh, axis, count)(matrix, everywhere(np.int32(start), mesh))


def part_spin_up(matrix, axis: int, start: int, count: int, mesh):
    """Spin-up component of ``count`` interpolation points per rank from ``start`` (zero replication)."""
    return _part_program(mesh, axis, count, spin_up=True)(matrix, everywhere(np.int32(start), mesh))


def piece(rows, start: int, count: int, mesh):
    """Rows ``start .. start + count - 1`` of every rank."""
    if count * int(mesh.size) == rows.shape[1]:
        return rows
    return _slice_rows_local_program(mesh, count)(rows, everywhere(np.int32(start), mesh))


@lru_cache(maxsize=2)
def _concat_rows_local_program(mesh):
    """Concatenate two ``ROWS`` arrays along the local band axis (0 collectives)."""
    return _compiled(mesh, lambda a, b: jnp.concatenate([a, b], axis=1), (ROWS, ROWS), ROWS)


@lru_cache(maxsize=16)
def _slice_rows_local_program(mesh, count: int):
    """Zero-comm rank-local slice ``[j_lo, j_lo + count)`` of ``ROWS`` ``(n_k, P * L, n_G)``."""
    return _compiled(mesh, lambda rows, j_lo: lax.dynamic_slice_in_dim(rows, j_lo, count, axis=1), (ROWS, REP), ROWS)


@lru_cache(maxsize=16)
def _slice_mirrored_local_program(mesh, count: int):
    """Zero-comm rank-local slice ``[j_lo, j_lo + count)`` of ``MIRRORED_ROWS`` ``(n_k, p * L_s, n_G)``."""
    p = int(mesh.shape["x"])

    def _pw_slice_mirrored_local(mir, j_lo):
        n_k, pl, n_g = mir.shape
        x = mir.reshape(n_k, p, pl // p, n_g)
        return lax.dynamic_slice_in_dim(x, j_lo, count, axis=2).reshape(n_k, p * count, n_g)

    return _compiled(mesh, _pw_slice_mirrored_local, (MIRRORED_ROWS, REP), MIRRORED_ROWS)


def _slice_face_cols_local_program(mesh, count: int):
    """Zero-comm rank-local column slice ``[j_lo, j_lo + count)`` of ``FACE`` (delegates to :func:`_part_program`)."""
    return _part_program(mesh, 2, count, spin_up=False)


def _slice_face_rows_local_program(mesh, count: int):
    """Zero-comm rank-local row slice ``[j_lo, j_lo + count)`` of ``FACE`` (delegates to :func:`_part_program`)."""
    return _part_program(mesh, 1, count, spin_up=False)


@lru_cache(maxsize=16)
def _part_padded_program(mesh, axis: int, count: int):
    """Zero-comm rank-local ``FACE`` slice ``[start : start + count)`` along ``axis``, zero-filled past ``n_loc``."""
    p = int(mesh.shape["x" if axis == 1 else "y"])

    def _pw_part_padded(a, start):
        n = int(a.shape[axis]) // p
        x = a.reshape(*a.shape[:axis], p, n, *a.shape[axis + 1:])
        idx = start + jnp.arange(count, dtype=jnp.int32)
        x = jnp.take(x, idx, axis=axis + 1, mode="fill", fill_value=0)
        return x.reshape(*a.shape[:axis], p * count, *a.shape[axis + 1:])

    return _compiled(mesh, _pw_part_padded, (FACE, REP), FACE)


@lru_cache(maxsize=16)
def _scatter_face_cols_program(mesh, count: int):
    """Zero-comm donated scatter of a ``FACE`` column chunk ``(k, m_x, p * count)`` at local offset ``c_lo``."""
    p = int(mesh.shape["y"])

    def _pw_scatter_face_cols(dst, src, c_lo):
        n_loc = int(dst.shape[2]) // p
        dst_4 = dst.reshape(dst.shape[0], dst.shape[1], p, n_loc)
        src_4 = src.reshape(src.shape[0], src.shape[1], p, count)
        col = jnp.arange(n_loc, dtype=jnp.int32)
        rel = col - c_lo
        in_rng = (rel >= 0) & (rel < count)
        vals = jnp.take(src_4, jnp.where(in_rng, rel, jnp.int32(0)), axis=3)
        out_4 = jnp.where(in_rng[None, None, None, :], vals, dst_4)
        return out_4.reshape(dst.shape)

    return _compiled(mesh, _pw_scatter_face_cols, (FACE, FACE, REP), FACE, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _slice_rows_padded_program(mesh, count: int):
    """Zero-comm rank-local ``ROWS`` slice ``[start : start + count)`` zero-filled past ``n_loc``."""
    def _pw_slice_rows_padded(rows, start):
        idx = start + jnp.arange(count, dtype=jnp.int32)
        return jnp.take(rows, idx, axis=1, mode="fill", fill_value=0)

    return _compiled(mesh, _pw_slice_rows_padded, (ROWS, REP), ROWS)


@lru_cache(maxsize=16)
def _scatter_rows_local_program(mesh, count: int):
    """Zero-comm donated scatter of a ``ROWS`` chunk ``(q, count, n_G)`` at local row offset ``c_lo``."""
    def _pw_scatter_rows_local(dst, src, c_lo):
        n_loc = int(dst.shape[1])
        row = jnp.arange(n_loc, dtype=jnp.int32)
        rel = row - c_lo
        in_rng = (rel >= 0) & (rel < count)
        vals = jnp.take(src, jnp.where(in_rng, rel, jnp.int32(0)), axis=1)
        return jnp.where(in_rng[None, :, None], vals, dst)

    return _compiled(mesh, _pw_scatter_rows_local, (ROWS, ROWS, REP), ROWS, donate_argnums=(0,))


@lru_cache(maxsize=4)
def _add_leading_rows_local_program(mesh):
    """Zero-comm ``dst[:, :n_src, :] += src`` on rank-local ``ROWS`` shards."""
    def _pw_add_leading_rows_local(dst, src):
        return dst.at[:, :src.shape[1], :].add(src)
    return _compiled(mesh, _pw_add_leading_rows_local, (ROWS, ROWS), ROWS)


@lru_cache(maxsize=16)
def _embed_rows_local_program(mesh, count: int):
    """Zero-comm embed local ``(n_k, k_act, n_G)`` at ``j_lo`` into zero ``(n_k, count, n_G)`` on ``ROWS``."""
    def _pw_embed_rows_local(x_act, j_lo):
        out = jnp.zeros((x_act.shape[0], int(count), x_act.shape[2]), dtype=x_act.dtype)
        return lax.dynamic_update_slice_in_dim(out, x_act, j_lo, axis=1)
    return _compiled(mesh, _pw_embed_rows_local, (ROWS, REP), ROWS)


@lru_cache(maxsize=4)
def _contiguous_to_cyclic_rows_program(mesh):
    """Permute contiguous ``ROWS`` ``(n_k, P * L, n_G)`` to cyclic ``e = j * P + r`` via wave-chunked ``all_to_all``."""
    from lxkit import all_to_all
    ranks = int(mesh.size)

    def _pw_contiguous_to_cyclic_rows(rows):
        _, l_loc, n_g = rows.shape
        c_max = (l_loc + ranks - 1) // ranks
        width, starts = _wave_chunks(n_g, float(rows.dtype.itemsize) * float(2 * ranks * c_max + l_loc))
        r_me = lax.axis_index(("x", "y"))
        r_dst = jnp.arange(ranks, dtype=jnp.int32)
        delta = jnp.mod(r_dst - r_me * l_loc, ranks)
        src_l = (delta[:, None] + jnp.arange(c_max, dtype=jnp.int32)[None, :] * ranks).reshape(-1)
        e_want = jnp.arange(l_loc, dtype=jnp.int32) * ranks + r_me
        recv_idx = (e_want // l_loc) * c_max + ((e_want % l_loc) // ranks)

        def one_k(row_k):
            def step(_, start):
                blk = lax.dynamic_slice_in_dim(row_k, start, width, axis=1)
                send_flat = jnp.take(blk, src_l, axis=0, mode="fill", fill_value=0)
                recv_flat = all_to_all(send_flat, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
                return None, jnp.take(recv_flat, recv_idx, axis=0)
            _, chunks = lax.scan(step, None, starts, unroll=1)
            return jnp.moveaxis(chunks, 0, 1).reshape(l_loc, -1)[:, :n_g]

        return lax.map(one_k, _padded(rows, width))

    return _compiled(mesh, _pw_contiguous_to_cyclic_rows, (ROWS,), ROWS)


def _contiguous_to_cyclic_rows(rows, mesh):
    """Permute contiguous ``ROWS`` ``(n_k, P * L, n_G)`` to cyclic layout (identity no-op at ``P == 1``)."""
    if int(mesh.size) <= 1:
        return rows
    return _contiguous_to_cyclic_rows_program(mesh)(rows)


# ---------------------------------------------------------------------------
# Orbitals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Spheres:
    """The plane waves of the orbitals at every k of the full zone, in the order of the WFN."""

    grid: tuple                         # FFT grid of the density
    kgrid: tuple
    k_crys: np.ndarray                  # (n_k, 3)
    place: np.ndarray                   # (n_k,) flat position on the k grid
    g: np.ndarray                       # (n_k, n_G, 3); pads zero
    live: np.ndarray                    # (n_k, n_G)
    partner: np.ndarray | None = None   # (n_k, n_G) place of -G - 2k, if every k is its own opposite; not for spinors
    spins: int = 1                      # components of an orbital


class _LazyRows:
    """Data descriptor preserving ``Orbitals.rows`` while reconstructing deduplicated rows on demand."""

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        val = obj.__dict__.get("rows")
        if val is not None:
            return val
        return obj._materialize_rows()

    def __set__(self, obj, value):
        obj.__dict__["rows"] = value


class _LazySplit:
    """Data descriptor preserving ``Orbitals.split`` while slicing leading occupied prefix on demand."""

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        val = obj.__dict__.get("split")
        if val is not None:
            return val
        return obj._materialize_split()

    def __set__(self, obj, value):
        obj.__dict__["split"] = value


@dataclass(frozen=True)
class Orbitals:
    """Bands ``first .. first + count - 1`` of every k, padded to a multiple of the ranks."""

    rows: jax.Array | None              # (n_k, n, n_G), n_G of all components (None when deduplicated real_gamma/view)
    points: jax.Array                   # (n_k, n, mu): values at the interpolation points (float64 when real_gamma)
    energy: np.ndarray                  # (n_k, n) Ry from the top of the valence bands
    first: int
    count: int
    split: jax.Array | None = None      # (n_k, n or 2 n, n_G) real rows, if every k is its own opposite
    real_gamma: bool = False            # True iff Gamma scalar orbitals are in real gauge (psi(-G) = psi*(G))
    order: np.ndarray | None = None     # (n,) int32 logical offset from ``first`` per slot, ``-1`` on pad (None = contiguous)
    _partner: jax.Array | None = field(default=None, repr=False, compare=False)
    _mesh: object = field(default=None, repr=False, compare=False)
    _parent: object = field(default=None, repr=False, compare=False)
    _parent_local_rows: int = field(default=0, repr=False, compare=False)
    _rows_shape: tuple[int, int, int] | None = field(default=None, repr=False, compare=False)

    @property
    def raw_rows(self) -> jax.Array | None:
        """Backing resident ``rows`` array without triggering lazy reconstruction."""
        return self.__dict__.get("rows")

    @property
    def raw_split(self) -> jax.Array | None:
        """Backing resident ``split`` array without triggering lazy slicing."""
        return self.__dict__.get("split")

    @property
    def has_resident_rows(self) -> bool:
        """True iff complex ``rows`` is stored directly on device (False when deduplicated)."""
        return self.__dict__.get("rows") is not None

    def replace(self, **changes) -> "Orbitals":
        """Return a modified copy without triggering lazy ``rows``/``split`` descriptors."""
        raw_rows = self.raw_rows
        data = {
            "rows": raw_rows,
            "points": self.points,
            "energy": self.energy,
            "first": self.first,
            "count": self.count,
            "split": self.raw_split,
            "real_gamma": self.real_gamma,
            "order": self.order,
            "_partner": self._partner,
            "_mesh": self._mesh,
            "_parent": self._parent,
            "_parent_local_rows": self._parent_local_rows,
            "_rows_shape": self._rows_shape,
        }
        unknown = set(changes) - set(data)
        if unknown:
            raise TypeError(f"Orbitals.replace() got unexpected keyword argument(s): {sorted(unknown)}")
        if "rows" in changes and changes["rows"] is not None:
            new_rows = changes["rows"]
            if "_rows_shape" not in changes and hasattr(new_rows, "shape"):
                changes["_rows_shape"] = tuple(int(d) for d in new_rows.shape)
            if "_parent" not in changes:
                changes["_parent"] = None
            if "_parent_local_rows" not in changes:
                changes["_parent_local_rows"] = 0
            if "split" not in changes and new_rows is not raw_rows:
                changes["split"] = None
        data.update(changes)
        return Orbitals(**data)

    @property
    def rows_shape(self) -> tuple[int, int, int]:
        """Global ``(n_k, n_pad, spins * n_G)`` shape without triggering lazy row reconstruction."""
        raw = self.__dict__.get("rows")
        if raw is not None:
            return tuple(int(d) for d in raw.shape)
        sp = self.__dict__.get("split")
        if sp is not None:
            s = sp.shape
            return (int(s[0]), int(s[1]) if self.real_gamma else int(s[1]) // 2, int(s[2]))
        if self._rows_shape is not None:
            return tuple(int(d) for d in self._rows_shape)
        if self._parent is not None and self._mesh is not None and self._parent_local_rows > 0:
            ps = self._parent.rows_shape
            return (int(ps[0]), int(self._mesh.size) * int(self._parent_local_rows), int(ps[2]))
        return (int(self.energy.shape[0]), int(self.energy.shape[1]), 0)

    def _materialize_split(self):
        parent = self._parent
        if parent is not None and self._parent_local_rows > 0 and self._mesh is not None:
            p_sp = parent.raw_split
            if p_sp is not None:
                l_s = self._parent_local_rows if parent.real_gamma else 2 * self._parent_local_rows
                return _slice_rows_local_program(self._mesh, l_s)(p_sp, everywhere(np.int32(0), self._mesh))
        return None

    def _materialize_rows(self):
        from common.host_spill import safe_delete
        if self.real_gamma and self._partner is not None and self._mesh is not None:
            sp = self.raw_split
            own_sp = False
            if sp is None:
                sp = self._materialize_split()
                own_sp = sp is not None
            if sp is not None:
                try:
                    return complex_rows(sp, self._partner, self._mesh)
                finally:
                    if own_sp:
                        safe_delete(sp)
        parent = self._parent
        if parent is not None and self._parent_local_rows > 0 and self._mesh is not None:
            p_r = parent.raw_rows
            if p_r is not None:
                return _slice_rows_local_program(self._mesh, self._parent_local_rows)(
                    p_r, everywhere(np.int32(0), self._mesh),
                )
        return None

    @contextmanager
    def temp_rows(self):
        """Yield complex ``rows`` and immediately delete any temporarily reconstructed buffer on exit."""
        from common.host_spill import safe_delete
        raw = self.raw_rows
        if raw is not None:
            yield raw
            return
        arr = self._materialize_rows()
        try:
            yield arr
        finally:
            if arr is not None:
                safe_delete(arr)

    @contextmanager
    def temp_split(self):
        """Yield real ``split`` and immediately delete any temporarily sliced buffer on exit."""
        from common.host_spill import safe_delete
        raw = self.raw_split
        if raw is not None:
            yield raw
            return
        arr = self._materialize_split()
        try:
            yield arr
        finally:
            if arr is not None:
                safe_delete(arr)

    @property
    def live(self) -> np.ndarray:
        if self.order is not None:
            return np.asarray(self.order, dtype=np.int32) >= 0
        return np.arange(self.rows_shape[1]) < self.count

    @property
    def band_indices(self) -> np.ndarray:
        """Logical global band index per slot (``first + offset``), or ``-1`` on padding."""
        if self.order is None:
            idx = np.arange(self.rows_shape[1], dtype=np.int32)
            return np.where(idx < self.count, np.int32(self.first) + idx, np.int32(-1))
        o = np.asarray(self.order, dtype=np.int32)
        return np.where(o >= 0, np.int32(self.first) + o, np.int32(-1))

    def slots_of(self, other: "Orbitals") -> np.ndarray:
        """Slot index in ``self`` for every slot of ``other``, or ``-1`` on padding/absent bands."""
        self_b = self.band_indices
        other_b = other.band_indices
        out = np.full(other_b.shape, -1, dtype=np.int32)
        valid_s = self_b >= 0
        if not np.any(valid_s):
            return out
        max_b = int(self_b[valid_s].max())
        inv = np.full(max_b + 1, -1, dtype=np.int32)
        inv[self_b[valid_s]] = np.flatnonzero(valid_s).astype(np.int32)
        in_range = (other_b >= 0) & (other_b <= max_b)
        out[in_range] = inv[other_b[in_range]]
        return out

    def pad(self, values) -> np.ndarray:
        """Numbers ``(n_k, all bands)`` on these rows, zero on the padding."""
        vals = np.asarray(values)
        out = np.zeros(self.energy.shape, np.result_type(vals))
        if self.order is None:
            n = min(self.count, vals.shape[1] - self.first)
            if n > 0:
                out[:, :n] = vals[:, self.first:self.first + n]
            return out
        idx = self.band_indices
        valid = (idx >= 0) & (idx < vals.shape[1])
        out[:, valid] = vals[:, idx[valid]]
        return out


Orbitals.rows = _LazyRows()
Orbitals.split = _LazySplit()


def is_hybrid_occ_prefix(bands: Orbitals, occupied: Orbitals, mesh) -> bool:
    """True iff rank-local slots ``0 .. L_occ - 1`` of ``bands`` match ``occupied`` slot-for-slot."""
    if bands is occupied:
        return True
    if bands.order is None or occupied.order is not None:
        return False
    ranks = int(mesh.size)
    l_b = int(bands.rows_shape[1]) // ranks
    l_o = int(occupied.rows_shape[1]) // ranks
    if l_o > l_b:
        return False
    b_idx = bands.band_indices.reshape(ranks, l_b)[:, :l_o].reshape(-1)
    return bool(np.array_equal(b_idx, occupied.band_indices))


# ---------------------------------------------------------------------------
# Real gauge at Gamma for scalar orbitals (Speedup #6)
# ---------------------------------------------------------------------------

#: Degeneracy grouping tolerance (Ry) and maximum allowed |psi(-G) - conj(psi(G))| for real Gamma gauge.
_REAL_GAMMA_DEGEN_TOL = TOL_DEGENERACY_RY
_REAL_GAMMA_TOL = 1.0e-11


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def _multiplet_groups(
    energy_1d: np.ndarray, count: int, *, n_occ: int | None = None, tol: float = _REAL_GAMMA_DEGEN_TOL,
) -> list[tuple[int, int]]:
    """Partition ``[0, count)`` into maximal contiguous degenerate multiplets (never crossing ``n_occ``)."""
    e = np.asarray(energy_1d, dtype=np.float64)[:count]
    groups: list[tuple[int, int]] = []
    lo = 0
    for i in range(1, count):
        cross_occ = n_occ is not None and i == int(n_occ)
        if cross_occ or abs(float(e[i]) - float(e[i - 1])) >= tol:
            groups.append((lo, i))
            lo = i
    if count > 0:
        groups.append((lo, count))
    return groups


def _takagi_unitary(s_mat: np.ndarray) -> np.ndarray | None:
    """Unitary ``M`` solving ``M^T M = S`` for complex symmetric unitary ``S``, or ``None`` if invalid."""
    d = int(s_mat.shape[0])
    s = 0.5 * (s_mat + s_mat.T)
    if float(np.max(np.abs(s.conj().T @ s - np.eye(d)))) > 1.0e-8:
        return None
    if d == 1:
        m = np.array([[np.exp(0.5j * float(np.angle(s[0, 0])))]], dtype=np.complex128)
    else:
        a, b = s.real, s.imag
        evals_a, q = np.linalg.eigh(a)
        b1 = q.T @ b @ q
        b1 = 0.5 * (b1 + b1.T)
        lo = 0
        while lo < d:
            hi = lo + 1
            while hi < d and abs(float(evals_a[hi]) - float(evals_a[lo])) <= 1.0e-7:
                hi += 1
            if hi - lo > 1:
                _, q_sub = np.linalg.eigh(b1[lo:hi, lo:hi])
                q[:, lo:hi] = q[:, lo:hi] @ q_sub
            lo = hi
        diag_s = q.T @ s @ q
        lam = np.diag(diag_s)
        if float(np.max(np.abs(diag_s - np.diag(lam)))) > 1.0e-7:
            return None
        if float(np.max(np.abs(np.abs(lam) - 1.0))) > 1.0e-8:
            return None
        m = np.exp(0.5j * np.angle(lam))[:, None] * q.T
    if (
        float(np.max(np.abs(m.T @ m - s))) > 1.0e-8
        or float(np.max(np.abs(m.conj().T @ m - np.eye(d)))) > 1.0e-8
    ):
        return None
    return np.ascontiguousarray(m, dtype=np.complex128)


@dataclass(frozen=True)
class RealGammaGauge:
    """Block-diagonal unitary row rotation ``rows_new = M @ rows_old`` for real-gauge Gamma scalar orbitals.

    Each entry in ``blocks`` is ``(lo, hi, mat)`` where ``mat`` is a ``(hi - lo, hi - lo)`` complex128
    unitary matrix acting on contiguous degenerate multiplet ``[lo, hi)``.
    """

    count: int
    blocks: tuple  # tuple[tuple[int, int, np.ndarray], ...]

    def is_closed(self, first: int, stop: int) -> bool:
        """Whether ``[first, stop)`` lies within ``[0, count)`` without splitting any degenerate multiplet."""
        if first < 0 or stop > self.count or first >= stop:
            return False
        for lo, hi, _ in self.blocks:
            if (lo < first < hi) or (lo < stop < hi):
                return False
        return True

    def expand_window(self, first: int, stop: int) -> tuple[int, int]:
        """Expand ``[first, stop)`` to the minimal union of degenerate multiplets containing it."""
        out_lo, out_hi = int(first), int(stop)
        for lo, hi, _ in self.blocks:
            if hi > out_lo and lo < out_hi:
                out_lo = min(out_lo, lo)
                out_hi = max(out_hi, hi)
        return out_lo, out_hi

    def submatrix(self, first: int, stop: int) -> np.ndarray:
        """Dense ``(stop - first, stop - first)`` block-diagonal unitary row rotation ``M`` on ``[first, stop)``."""
        if not self.is_closed(first, stop):
            raise ValueError(
                f"GATE real_gamma_gauge: got: band slice [{first}, {stop}) splitting a degenerate multiplet; "
                "want: multiplet-closed band boundaries; why: real-gauge rotation mixes bands within a multiplet; "
                "fix: align band windows to degenerate multiplet boundaries."
            )
        n = int(stop) - int(first)
        m = np.eye(n, dtype=np.complex128)
        for lo, hi, mat in self.blocks:
            if lo >= first and hi <= stop:
                m[lo - first:hi - first, lo - first:hi - first] = mat
        return m

    def slots_for_slice(self, first: int, stop: int, nb_padded: int, ranks: int) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return ``(slot_idx, m_slots, cross_rank)`` of shape ``(nb_padded, width)`` for slice ``[first, stop)``."""
        if not self.is_closed(first, stop):
            raise ValueError(f"RealGammaGauge.slots_for_slice: slice [{first}, {stop}) is not multiplet-closed")
        local_blocks = [(lo - first, hi - first, mat) for lo, hi, mat in self.blocks if lo >= first and hi <= stop]
        max_d = _next_pow2(max((hi - lo for lo, hi, _ in local_blocks), default=1))
        slot_idx = np.zeros((nb_padded, max_d), dtype=np.int32)
        m_slots = np.zeros((nb_padded, max_d), dtype=np.complex128)
        for lo, hi, mat in local_blocks:
            d = hi - lo
            slot_idx[lo:hi, :d] = np.arange(lo, hi, dtype=np.int32)[None, :]
            m_slots[lo:hi, :d] = mat
        b_loc = nb_padded // max(1, int(ranks))
        cross_rank = any((lo // b_loc) != ((hi - 1) // b_loc) for lo, hi, _ in local_blocks)
        return slot_idx, m_slots, cross_rank


@lru_cache(maxsize=4)
def _real_gamma_overlap_program(mesh, cross_rank: bool):
    """Block-diagonal time-reversal overlaps ``S[i, j] = <psi_i | T psi_{slot[i, j]}>`` on ``ROWS``."""
    ranks = int(mesh.size)

    def _pw_real_gamma_overlap(rows, partner, slot_idx, slot_valid):
        c = rows[0]                                                 # (b_loc, n_g)
        b_loc, n_g = int(c.shape[0]), int(c.shape[1])
        nb_padded = b_loc * ranks
        ct = jnp.conj(jnp.take(c, partner[0], axis=-1))
        r_idx = lax.axis_index(("x", "y"))
        lo_r = r_idx * b_loc
        own_idx = lo_r + jnp.arange(b_loc, dtype=jnp.int32)
        s_idx_own = slot_idx[own_idx]                               # (b_loc, max_d)
        s_val_own = slot_valid[own_idx]                             # (b_loc, max_d)
        if not cross_rank:
            loc_j = jnp.where(s_val_own, s_idx_own - lo_r, jnp.int32(0))

            def step_j(_, args):
                idx_j, val_j = args
                return None, jnp.where(val_j, jnp.sum(jnp.conj(c) * ct[idx_j], axis=-1), 0.0)

            _, s_own_t = lax.scan(step_j, None, (loc_j.T, s_val_own.T))
            s_own = s_own_t.T
        else:
            width, starts = _wave_chunks(n_g, 16.0 * float(nb_padded + 3 * b_loc))
            c_pad, ct_pad = _padded(c, width), _padded(ct, width)

            def step_g(acc, start):
                c_w = lax.dynamic_slice_in_dim(c_pad, start, width, axis=1)
                ct_w = lax.dynamic_slice_in_dim(ct_pad, start, width, axis=1)
                ct_all = lax.all_gather(ct_w, ("x", "y"), axis=0, tiled=True)

                def step_j(_, args):
                    idx_j, val_j = args
                    return None, jnp.where(val_j, jnp.sum(jnp.conj(c_w) * ct_all[idx_j], axis=-1), 0.0)

                _, ds_t = lax.scan(step_j, None, (s_idx_own.T, s_val_own.T))
                return acc + ds_t.T, None

            s_own, _ = lax.scan(
                step_g, jnp.zeros((b_loc, int(slot_idx.shape[1])), jnp.complex128), starts, unroll=1,
            )
        return lax.all_gather(s_own, ("x", "y"), axis=0, tiled=True)

    return _compiled(mesh, _pw_real_gamma_overlap, (ROWS, REP, REP, REP), REP)


@lru_cache(maxsize=8)
def _apply_real_gamma_gauge_program(mesh, cross_rank: bool, symmetrize: bool):
    """Apply block-diagonal unitary row rotation ``M`` on ``ROWS`` (``(1, nb_pad, n_g)``)."""
    ranks = int(mesh.size)

    def _pw_apply_real_gamma_gauge(rows, partner, slot_idx, m_slots):
        c = rows[0]                                                 # (b_loc, n_g)
        b_loc, n_g = int(c.shape[0]), int(c.shape[1])
        nb_padded = b_loc * ranks
        r_idx = lax.axis_index(("x", "y"))
        lo_r = r_idx * b_loc
        own_idx = lo_r + jnp.arange(b_loc, dtype=jnp.int32)
        s_idx_own = slot_idx[own_idx]                               # (b_loc, max_d)
        m_own = m_slots[own_idx]                                    # (b_loc, max_d)
        if not cross_rank:
            loc_j = jnp.clip(s_idx_own - lo_r, 0, max(0, b_loc - 1))

            def step_j(acc, args):
                idx_j, mj = args
                return acc + mj[:, None] * c[idx_j], None

            out_c, _ = lax.scan(step_j, jnp.zeros_like(c), (loc_j.T, m_own.T))
        else:
            width, starts = _wave_chunks(n_g, 16.0 * float(nb_padded + 3 * b_loc))
            c_pad = _padded(c, width)

            def step_g(_, start):
                c_w = lax.dynamic_slice_in_dim(c_pad, start, width, axis=1)
                c_all = lax.all_gather(c_w, ("x", "y"), axis=0, tiled=True)

                def step_j(acc, args):
                    idx_j, mj = args
                    return acc + mj[:, None] * c_all[idx_j], None

                w_out, _ = lax.scan(step_j, jnp.zeros((b_loc, width), c.dtype), (s_idx_own.T, m_own.T))
                return None, w_out

            _, chunks = lax.scan(step_g, None, starts, unroll=1)
            out_c = jnp.moveaxis(chunks, 0, 1).reshape(b_loc, -1)[:, :n_g]
        if symmetrize:
            out_c = 0.5 * (out_c + jnp.conj(jnp.take(out_c, partner[0], axis=-1)))
        return out_c[None]

    return _compiled(mesh, _pw_apply_real_gamma_gauge, (ROWS, REP, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _real_gamma_error_program(mesh):
    """Max ``|c(G) - conj(c(-G))|`` across all live bands and live plane waves."""
    def _pw_real_gamma_error(rows, partner, live_g, count_dev):
        c = rows[0]
        b_loc = int(c.shape[0])
        own_idx = lax.axis_index(("x", "y")) * b_loc + jnp.arange(b_loc, dtype=jnp.int32)
        mask = (own_idx < count_dev)[:, None] & live_g[0][None, :]
        diff = jnp.abs(c - jnp.conj(jnp.take(c, partner[0], axis=-1)))
        return lax.pmax(jnp.max(jnp.where(mask, diff, 0.0)), ("x", "y"))

    return _compiled(mesh, _pw_real_gamma_error, (ROWS, REP, REP, REP), REP)


@lru_cache(maxsize=2)
def _symmetrize_real_gamma_program(mesh):
    """Exact projection ``0.5 * (c(G) + conj(c(-G)))`` after verifying realness to ``< 1e-11``."""
    return _compiled(
        mesh,
        lambda rows, partner: 0.5 * (rows + jnp.conj(jnp.take(rows, partner[0], axis=-1))),
        (ROWS, REP),
        ROWS,
        donate_argnums=(0,),
    )


def imaginary_part(rows, spheres: Spheres, count: int, mesh) -> float:
    """``max |c(G) - c(-G)^*|`` over the first ``count`` rows at Gamma: zero for functions that are real on the grid."""
    return float(here(_real_gamma_error_program(mesh)(
        rows, everywhere(spheres.partner, mesh), everywhere(spheres.live, mesh), everywhere(np.int32(count), mesh))))


def build_real_gamma_gauge(
    rows,
    energy,
    count: int,
    spheres: Spheres,
    wfn,
    mesh,
    *,
    n_occ: int | None = None,
    tol_degen: float = _REAL_GAMMA_DEGEN_TOL,
    real_tol: float = _REAL_GAMMA_TOL,
) -> tuple[jax.Array, RealGammaGauge] | None:
    """Rotate Gamma scalar orbitals into a verified real gauge (``psi(-G) = psi*(G) < 1e-11``), or return ``None``."""
    from common.collectives import broadcast_from_process, process_rank_world
    from common.host_spill import safe_delete

    if not (
        len(spheres.k_crys) == 1
        and bool(np.allclose(spheres.k_crys, 0.0, atol=1.0e-12))
        and int(spheres.spins) == 1
        and bool(getattr(wfn, "trs_holds", False))
        and spheres.partner is not None
        and int(count) > 0
    ):
        return None

    count_i = int(count)
    nb_padded = int(rows.shape[1])
    ranks = int(mesh.size)
    b_loc = nb_padded // ranks
    groups = _multiplet_groups(np.asarray(energy, dtype=np.float64)[0], count_i, n_occ=n_occ, tol=tol_degen)
    max_d = _next_pow2(max((hi - lo for lo, hi in groups), default=1))
    slot_idx = np.zeros((nb_padded, max_d), dtype=np.int32)
    slot_valid = np.zeros((nb_padded, max_d), dtype=bool)
    for lo, hi in groups:
        d = hi - lo
        slot_idx[lo:hi, :d] = np.arange(lo, hi, dtype=np.int32)[None, :]
        slot_valid[lo:hi, :d] = True
    cross_rank = any((lo // b_loc) != ((hi - 1) // b_loc) for lo, hi in groups)

    partner_dev = everywhere(spheres.partner, mesh)
    s_slots = np.asarray(here(_real_gamma_overlap_program(mesh, cross_rank)(
        rows, partner_dev, everywhere(slot_idx, mesh), everywhere(slot_valid, mesh),
    )))

    rank, world = process_rank_world()
    ok = True
    m_slots = np.zeros((nb_padded, max_d), dtype=np.complex128)
    blocks_list: list[tuple[int, int, np.ndarray]] = []
    if rank == 0:
        for lo, hi in groups:
            d = hi - lo
            m_b = _takagi_unitary(s_slots[lo:hi, :d])
            if m_b is None:
                ok = False
                break
            m_slots[lo:hi, :d] = m_b
            blocks_list.append((lo, hi, m_b))
    if world > 1:
        ok = bool(int(broadcast_from_process(np.array([1 if ok else 0], dtype=np.int64), mesh=mesh)[0]))
        if not ok:
            return None
        m_slots = np.ascontiguousarray(broadcast_from_process(m_slots, mesh=mesh), dtype=np.complex128)
        if rank != 0:
            blocks_list = [(lo, hi, m_slots[lo:hi, :hi - lo].copy()) for lo, hi in groups]
    elif not ok:
        return None

    rows_rot = _apply_real_gamma_gauge_program(mesh, cross_rank, False)(
        rows, partner_dev, everywhere(slot_idx, mesh), everywhere(m_slots, mesh),
    )
    err = imaginary_part(rows_rot, spheres, count_i, mesh)
    if not (np.isfinite(err) and err <= float(real_tol)):
        safe_delete(rows_rot)
        return None
    rows_sym = _symmetrize_real_gamma_program(mesh)(rows_rot, partner_dev)
    return rows_sym, RealGammaGauge(count=count_i, blocks=tuple(blocks_list))


def apply_real_gamma_gauge(rows, gauge: RealGammaGauge, first: int, count: int, spheres: Spheres, mesh):
    """Apply an existing verified :class:`RealGammaGauge` to ``rows`` of slice ``[first, first + count)``."""
    slot_idx, m_slots, cross_rank = gauge.slots_for_slice(first, first + count, int(rows.shape[1]), int(mesh.size))
    return _apply_real_gamma_gauge_program(mesh, cross_rank, True)(
        rows, everywhere(spheres.partner, mesh), everywhere(slot_idx, mesh), everywhere(m_slots, mesh),
    )


def make_real_gamma_orbitals(
    rows_rot, spheres: Spheres, energy, first: int, count: int, meta, mesh, *, consume: bool = True,
) -> Orbitals:
    """Package already-rotated real-gauge Gamma scalar rows into :class:`Orbitals` (deduplicated float64 split only)."""
    from common.host_spill import safe_delete
    rows_shape = tuple(int(d) for d in rows_rot.shape)
    nb_padded = rows_shape[1]
    last = int(first) + np.minimum(np.arange(nb_padded), int(count) - 1)
    pts = at_points(rows_rot, spheres, meta, mesh, real_gamma=True)
    sp = _real_rows_sharded_program(mesh, ROWS)(rows_rot)
    if spheres.partner is not None:
        partner_dev = everywhere(spheres.partner, mesh)
        if consume:
            safe_delete(rows_rot)
        return Orbitals(
            None, pts, np.asarray(energy, float)[:, last], int(first), int(count), sp,
            real_gamma=True, _partner=partner_dev, _mesh=mesh, _rows_shape=rows_shape,
        )
    return Orbitals(
        rows_rot, pts, np.asarray(energy, float)[:, last], int(first), int(count), sp,
        real_gamma=True, _mesh=mesh, _rows_shape=rows_shape,
    )


def grid_place(k_crys, kgrid) -> np.ndarray:
    """Flat position of crystal momenta on the (Gamma-centred) k grid."""
    n = np.asarray(kgrid)
    m = np.rint(np.asarray(k_crys) * n).astype(int)
    if np.abs(np.asarray(k_crys) * n - m).max() > 1.0e-6:
        raise ValueError(
            "GATE forces_kgrid: got: a shifted k grid; want: one that contains Gamma; why: the "
            "convolution over k needs k + q on the grid; fix: use an unshifted grid.")
    return np.ravel_multi_index(tuple((m % n).T), tuple(kgrid))


def partners(k_crys, g, live, grid) -> np.ndarray | None:
    """The place of ``-G - 2k`` in every sphere, pads their own; None unless every k is its own opposite."""
    from common.gvec_fft_box import gvec_inversion_partner
    twice = np.rint(2.0 * np.asarray(k_crys)).astype(np.int64)
    if np.abs(2.0 * np.asarray(k_crys) - twice).max() > 1.0e-9:
        return None
    out = np.tile(np.arange(g.shape[1], dtype=np.int32), (len(g), 1))
    for place, g_k, on, shift in zip(out, g, live, twice):
        on = np.flatnonzero(on)
        place[on] = on[gvec_inversion_partner(g_k[on], grid, require_complete=True, shift=shift)]
    return out


def read_spheres(wfn, meta) -> Spheres:
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    k, g = np.asarray(wfn.kvecs(k="full_bz"), float), np.asarray(wfn.gvecs(k="full_bz"))
    live = np.arange(g.shape[1])[None] < np.asarray(wfn.ngk_valid(k="full_bz"))[:, None]
    grid, g, spins = tuple(int(n) for n in meta.fft_grid), np.where(live[..., None], g, 0), int(wfn.nspinor)
    return Spheres(grid, kgrid, k, grid_place(k, kgrid), g, live,
                   partners(k, g, live, grid) if spins == 1 else None, spins)


@lru_cache(maxsize=4)
def _points_program(mesh, plan, lattice, spins: int, real_gamma: bool = False):
    """Values at interpolation points as a face (2-for-1 ``float64`` IFFTs when ``real_gamma``)."""
    from lxkit import all_to_all
    from runtime.tiles import tile_units

    def _pw_to_points(rows, index, k_crys, points, mask):
        n_k, n_b, n_g = len(rows), int(rows.shape[1]), int(index.shape[1])
        n = (n_b + 1) // 2 if real_gamma else n_b * spins
        few = tile_units(16.0 * 3 * plan.full_size, n, balanced=True)

        def at_k(args):
            c, ix, k = args
            c_in = _pack_real_pairs(c)[0] if real_gamma else c.reshape(n, n_g)
            k_use = jnp.zeros(3, dtype=jnp.float64) if real_gamma else k
            batched = jnp.pad(c_in, ((0, -n % few), (0, 0))).reshape(-1, few, n_g)
            vals = lax.map(
                lambda x: plan.to_points(x, ix, r_mu=points, lattice=lattice, kvecs_frac=k_use, compact_index=True),
                batched,
            ).reshape(-1, len(points))[:n]
            return _unpack_real_pairs(vals, n_b) if real_gamma else vals

        out = lax.map(at_k, (rows, index, k_crys)) * mask
        if not real_gamma:
            out = jnp.swapaxes(out.reshape(n_k, -1, spins, len(points)), 2, 3).reshape(n_k, -1, len(points) * spins)
        return all_to_all(out, "y", split_axis=2, concat_axis=1, tiled=True)
    return _compiled(mesh, _pw_to_points, (ROWS, REP, REP, REP, REP), FACE)


def at_points(rows, spheres: Spheres, meta, mesh, *, real_gamma: bool = False):
    """Rows of coefficients at the interpolation points, a face.

    Normalized on the grid, as the orbitals the interpolation vectors were fitted to.
    When ``real_gamma`` is True, returns a ``float64`` face using paired 2-for-1 transforms.
    """
    basis = meta.mu_basis
    plan, index = SphereBoxPlan.from_gvecs_with_index(spheres.g, spheres.grid, spheres.live)
    lattice = tuple(int(n) for n in basis.lattice)
    program = _points_program(mesh, plan, lattice, spheres.spins, bool(real_gamma and spheres.spins == 1))
    return program(rows, *(everywhere(a, mesh) for a in (
        index, spheres.k_crys, np.asarray(basis.packed_indices, np.int32), np.asarray(basis.active_mask, float))))


@lru_cache(maxsize=8)
def _from_points_program(
    mesh, plan, lattice, spins: int, scale: float, unique_points: bool = False, real_gamma: bool = False,
):
    """Adjoint of :func:`_points_program`: ``(n_k, n_b, n_mu * spins)`` -> ``(n_k, n_b, spins * n_G)``."""
    from runtime.tiles import tile_units

    if real_gamma:
        def _pw_from_points_real_gamma(values, index, partner, points):
            v_real, ix, part = values[0], index[0], partner[0]
            n_b, n_mu, n_g = int(v_real.shape[0]), int(points.shape[0]), int(index.shape[1])
            pairs, n_even = _pack_real_pairs(v_real)
            n_pairs = n_even // 2
            few = tile_units(16.0 * 3 * plan.full_size, n_pairs, balanced=True)
            batched = jnp.pad(pairs, ((0, -n_pairs % few), (0, 0))).reshape(-1, few, n_mu)
            z_g = lax.map(
                lambda x: plan.from_points(
                    x, ix, r_mu=points, lattice=lattice, kvecs_frac=None,
                    norm="forward", mesh=mesh, compact_index=True, unique_points=unique_points,
                ),
                batched,
            ).reshape(-1, n_g)[:n_pairs] * scale
            z_neg = jnp.conj(jnp.take(z_g, part, axis=-1))
            even = 0.5 * (z_g + z_neg)
            odd = -0.5j * (z_g - z_neg)
            return jnp.stack([even, odd], axis=1).reshape(n_even, n_g)[:n_b][None]

        return _compiled(mesh, _pw_from_points_real_gamma, (ROWS, REP, REP, REP), ROWS)

    def _pw_from_points(values, index, k_crys, points):
        n_k, n_b = values.shape[0], values.shape[1]
        n, n_mu, n_g = n_b * spins, len(points), index.shape[1]
        few = tile_units(16.0 * 3 * plan.full_size, n, balanced=True)
        vals = jnp.swapaxes(values.reshape(n_k, n_b, n_mu, spins), 2, 3).reshape(n_k, n, n_mu)

        def at_k(args):
            v, ix, k = args
            v = jnp.pad(v, ((0, -n % few), (0, 0))).reshape(-1, few, n_mu)
            out = lax.map(
                lambda x: plan.from_points(x, ix, r_mu=points, lattice=lattice, kvecs_frac=k,
                                           norm="forward", mesh=mesh, compact_index=True,
                                           unique_points=unique_points),
                v,
            ).reshape(-1, n_g)[:n]
            return out * scale

        return lax.map(at_k, (vals, index, k_crys)).reshape(n_k, n_b, spins * n_g)

    return _compiled(mesh, _pw_from_points, (ROWS, REP, REP, REP), ROWS)


def from_points(values, spheres: Spheres, points_idx, lattice, mesh, *, real_gamma: bool = False):
    """Rows ``open_n(G) = N_r^(-1/2) sum_mu exp(-2 pi i (k + G) . r_mu) values_n(mu)``.

    When ``real_gamma`` is True and ``values`` are real scalar Gamma rows with inversion partners,
    uses paired 2-for-1 transforms.
    """
    pts = np.asarray(points_idx, np.int32)
    lat_t = tuple(int(n) for n in lattice)
    spins = int(values.shape[2]) // len(pts)
    box = spheres.grid
    if lat_t != spheres.grid and np.any(spheres.live):
        max_g = np.max(np.abs(spheres.g[spheres.live]), axis=0)
        box = tuple(max(int(n), 2 * int(m) + 2) for n, m in zip(spheres.grid, max_g))
    plan, index = SphereBoxPlan.from_gvecs_with_index(spheres.g, box, spheres.live)
    scale = 1.0 / np.sqrt(np.prod(spheres.grid))
    is_unique = False
    if lat_t == box and len(pts) > 0:
        bx, by, bz = box
        flat_pts = ((pts[:, 0] % bx) * by + (pts[:, 1] % by)) * bz + (pts[:, 2] % bz)
        is_unique = (np.unique(flat_pts).size == flat_pts.size)
    use_rg = bool(
        real_gamma
        and spins == 1
        and not jnp.iscomplexobj(values)
        and spheres.partner is not None
        and len(spheres.k_crys) == 1
        and np.allclose(spheres.k_crys, 0.0, atol=1.0e-12)
    )
    if use_rg:
        program = _from_points_program(mesh, plan, lat_t, 1, scale, unique_points=is_unique, real_gamma=True)
        return program(values, *(everywhere(a, mesh) for a in (index, spheres.partner, pts)))
    vals_in = values if jnp.iscomplexobj(values) else values.astype(jnp.complex128)
    program = _from_points_program(mesh, plan, lat_t, spins, scale, unique_points=is_unique, real_gamma=False)
    return program(vals_in, *(everywhere(a, mesh) for a in (index, spheres.k_crys, pts)))


@lru_cache(maxsize=2)
def _flatten_spinor_rows_program(mesh):
    return _compiled(
        mesh,
        lambda psi: psi.reshape(psi.shape[0], psi.shape[1], -1),
        (P(None, ("x", "y"), None, None),),
        ROWS,
        donate_argnums=(0,),
    )


def load_orbital_rows(wfn, spheres: Spheres, bands: tuple, mesh):
    """Raw distributed orbital rows ``(n_k, nb_padded, spins * n_G)`` on ``ROWS``."""
    from common.collectives import device_put_process_local, gather_to_host
    first, count = int(bands[0]), int(bands[1]) - int(bands[0])
    ranks = int(mesh.size)
    size = -(-count // ranks)
    nb_padded = size * ranks
    n_k, n_g_tot = len(spheres.k_crys), spheres.spins * spheres.g.shape[1]
    want_4d = P(None, ("x", "y"), None, None)
    psi = wfn.load(bands=(first, first + count), k="full_bz", sharding=want_4d, pad_to=nb_padded)
    sh = getattr(psi, "sharding", None)
    want_sh = NamedSharding(mesh, want_4d)
    if (
        isinstance(psi, jax.Array)
        and int(psi.ndim) == 4
        and int(psi.shape[1]) == nb_padded
        and (
            sh == want_sh
            or (hasattr(sh, "is_equivalent_to") and sh.is_equivalent_to(want_sh, 4))
        )
    ):
        return _flatten_spinor_rows_program(mesh)(psi)
    if isinstance(psi, jax.Array) and not psi.is_fully_addressable:
        psi = gather_to_host(psi)
    arr = np.asarray(psi, dtype=np.complex128).reshape(n_k, int(psi.shape[1]), n_g_tot)
    if arr.shape[1] < nb_padded:
        arr = np.pad(arr, ((0, 0), (0, nb_padded - arr.shape[1]), (0, 0)))
    else:
        arr = arr[:, :nb_padded]
    return device_put_process_local(arr, NamedSharding(mesh, ROWS))


def load_orbitals(
    wfn, spheres: Spheres, energy, bands: tuple, meta, mesh, *, gauge: RealGammaGauge | None = None,
) -> Orbitals:
    """Bands ``bands[0] .. bands[1] - 1`` of every k, sharded across all ranks as ``ROWS``."""
    from common.host_spill import safe_delete
    first, count = int(bands[0]), int(bands[1]) - int(bands[0])
    rows = load_orbital_rows(wfn, spheres, bands, mesh)
    if gauge is not None and spheres.partner is not None and gauge.is_closed(first, first + count):
        rows_rot = apply_real_gamma_gauge(rows, gauge, first, count, spheres, mesh)
        safe_delete(rows)
        return make_real_gamma_orbitals(rows_rot, spheres, energy, first, count, meta, mesh)
    nb_padded = int(rows.shape[1])
    last = first + np.minimum(np.arange(nb_padded), count - 1)
    return Orbitals(rows, at_points(rows, spheres, meta, mesh), np.asarray(energy, float)[:, last], first, count,
                    None if spheres.partner is None else split(rows, everywhere(spheres.partner, mesh), mesh))


# ---------------------------------------------------------------------------
# Products on the grid, summed over k
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _convolution_program(
    mesh, orbital_plan, field_plan, kgrid, spins: int, table: tuple, real: bool,
    trs_spinor: bool = False, orb_gamma: bool = False, field_gamma: bool = False,
    need_t: bool = True,
):
    """``real``: all rows are real ones, and points in pairs are real and imaginary part of one function.

    ``trs_spinor``: for ``spins == 2`` with measured TRS, real time-even weights, and real supercell
    potentials, ``inner`` and ``outer`` hold only the 2 spin-up blocks ``(uu, ud)``; ``back`` reconstructs
    ``du = -conj(ud(-k, -G))`` and ``dd = conj(uu(-k, -G))`` without extra FFTs.
    ``need_t``: when ``False``, skips ``inner`` (``V``) transforms and the ``T`` branch completely.
    """
    from common.fft_helpers import make_local_kfft_klead
    from runtime.tiles import static_cap_bytes, tile_units
    grid, n_k = orbital_plan.fft_grid, int(np.prod(kgrid))
    n_r = int(np.prod(grid))
    to_cells = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward")
    to_momenta = make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="forward")
    pairs = spins**2                                                # functions per point: its component times theirs
    active_pairs = 2 if trs_spinor else pairs
    n_y_only = max((i for _, i, _, _ in table), default=-1) + 1

    def _run_common(fields, inner, outer, waves, spheres, trs_tables):
        n, many = fields[0].shape[1], 2 if real else 1
        # The functions on the grid of every k, one result, and the work space of the transforms.
        n_orb = (len(inner) if need_t else 0) + len(outer)
        each = 16.0 * (2 * (len(fields) + active_pairs * n_orb) + active_pairs) * n_k * n_r
        few = many * tile_units(each, -(-n // many), balanced=True, cap_bytes=static_cap_bytes(0.05))

        def on_lattice(c, tables, plan, is_gamma: bool):
            """Bloch functions ``(k, point, G)`` on the grid points of all cells of the supercell."""
            index, phase, place, partner = tables
            c = c.reshape(len(c), -1, index.shape[1])
            c = jax.vmap(_pair_real)(c, partner) if real else c
            u = plan.compact_to_rbox(plan.scatter_to_compact(c, index, compact_index=True),
                                     norm="forward")
            if not is_gamma:
                px, py, pz = phase
                u = u * px[:, None, :, None, None]
                u = u * py[:, None, None, :, None]
                u = u * pz[:, None, None, None, :]
            u = u.reshape(*c.shape[:2], n_r)
            whole = u if len(place) == n_k == 1 else jnp.zeros(
                (n_k, c.shape[1], n_r), u.dtype).at[place].set(u)
            return to_cells(whole)

        def back(psi):
            index, phase, place, partner = spheres
            u = to_momenta(psi)[place]
            u = u.reshape(*u.shape[:2], *grid)
            if not orb_gamma:
                px, py, pz = phase
                u = u * jnp.conj(px)[:, None, :, None, None]
                u = u * jnp.conj(py)[:, None, None, :, None]
                u = u * jnp.conj(pz)[:, None, None, None, :]
            box = orbital_plan.rbox_to_compact(u, norm="forward")
            c = orbital_plan.gather_from_compact(box, index, compact_index=True)
            if trs_spinor:
                k_neg_idx, neg_index = trs_tables
                c_half = c.reshape(len(c), few, 2, -1)
                c_neg = orbital_plan.gather_from_compact(
                    box[k_neg_idx], neg_index, compact_index=True,
                ).reshape(len(c), few, 2, -1)
                c_uu, c_ud = c_half[:, :, 0], c_half[:, :, 1]
                c_dd, c_du = jnp.conj(c_neg[:, :, 0]), -jnp.conj(c_neg[:, :, 1])
                return jnp.stack([c_uu, c_ud, c_du, c_dd], axis=2).reshape(len(c), few, -1)
            return (jax.vmap(_unpair)(c, partner) if real else c).reshape(len(c), few, -1)

        def times(psi, a, conj):
            if real:
                return lax.complex(psi.real * a.real, psi.imag * a.imag)
            if trs_spinor:
                # Safety contract (zero host sync inside the FFT loop): callers (StoredBands.act)
                # gate trs_spinor=True on measured trs_holds, time-even q/-q weights, and real-in-r
                # supercell potentials a(R, r) (Im(a) == 0), which validates a.real here and guarantees
                # T_dd(k, G) = conj(T_uu(-k, -G)) in back().
                return (psi.reshape(len(psi), -1, 2, n_r) * a.real[:, :, None]).reshape(psi.shape)
            return (psi.reshape(len(psi), -1, pairs, n_r) * (jnp.conj(a) if conj else a)[:, :, None]).reshape(psi.shape)

        def for_all(make, tree):
            """``make`` of all functions of a few points at a time, in place: stacked or padded results are second copies."""
            pad = max(few - n, 0)
            tree = jax.tree.map(
                lambda x: (
                    jnp.pad(x.reshape(len(x), n, -1), ((0, 0), (0, pad), (0, 0)))
                    if pad else x.reshape(len(x), n, -1)
                ),
                tree,
            )
            total = max(n, few)

            def some(start):
                return make(jax.tree.map(lambda x: lax.dynamic_slice_in_dim(x, start, few, axis=1), tree))

            def step(out, start):
                return jax.tree.map(lambda a, x: lax.dynamic_update_slice_in_dim(a, x, start, axis=1), out, some(start)), None
            starts = lax.optimization_barrier(jnp.minimum(jnp.arange(0, total, few, dtype=jnp.int32), total - few))
            out = jax.tree.map(lambda x: jnp.zeros((x.shape[0], total, x.shape[2]), x.dtype), jax.eval_shape(some, starts[0]))
            return jax.tree.map(lambda x: x[:, :n].reshape(x.shape[0], n * spins, -1), lax.scan(step, out, starts, unroll=1)[0])

        if not need_t:
            def one_y(args):
                a = [on_lattice(x, waves, field_plan, field_gamma) for x in args[0]]
                g = [on_lattice(x, spheres, orbital_plan, orb_gamma) for x in args[1]]
                return [back(sum(w * times(g[j], a[c], True) for c, to, j, w in table if to == i))
                        for i in range(n_y_only)]
            return for_all(one_y, (fields, outer))

        def one(args):
            a = [on_lattice(x, waves, field_plan, field_gamma) for x in args[0]]
            v, g = ([on_lattice(x, spheres, orbital_plan, orb_gamma) for x in xs] for xs in args[1:])
            return ([back(sum(w * times(v[i], a[c], False) for c, i, to, w in table if to == j))
                     for j in range(len(g))],
                    [back(sum(w * times(g[j], a[c], True) for c, to, j, w in table if to == i))
                     for i in range(len(v))])
        return for_all(one, (fields, inner, outer))

    if not need_t:
        def _pw_conv_y_only(fields, outer, waves, spheres, trs_tables):
            return _run_common(fields, (), outer, waves, spheres, trs_tables)
        return _compiled(mesh, _pw_conv_y_only, (ROWS, ROWS, REP, REP, REP), ROWS)

    def _pw_conv_ty(fields, inner, outer, waves, spheres, trs_tables):
        return _run_common(fields, inner, outer, waves, spheres, trs_tables)
    return _compiled(mesh, _pw_conv_ty, (ROWS, ROWS, ROWS, REP, REP, REP), (ROWS, ROWS))


@lru_cache(maxsize=4)
def _one_state_program(mesh, orbital_plan, field_plan, add_up: bool):
    """Fields ``F_nu`` times one state at Gamma, all real functions as real rows: ``psi F_nu`` for every ``nu``, or
    (``add_up``) ``sum_nu F_nu theta_nu``.

    ``(fields (1, nu, n_G), state (1, 1, n_G) or theta (1, nu, n_G), waves, spheres)``; on the sphere of the orbitals.
    """
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(orbital_plan.fft_grid))

    def on_grid(c, tables, plan):
        index, _, _, partner = tables
        return plan.compact_to_rbox(plan.scatter_to_compact(_pair_real(c, partner[0]), index[0], compact_index=True), norm="forward")

    def on_sphere(u, spheres):
        index, _, _, partner = spheres
        box = orbital_plan.rbox_to_compact(u, norm="forward")
        return _unpair(orbital_plan.gather_from_compact(box, index[0], compact_index=True), partner[0])

    def _pw_one_state(fields, other, waves, spheres):
        f0 = fields[0]
        n = int(f0.shape[0])
        few = max(2, 2 * tile_units(16.0 * 6 * n_r, max(1, -(-n // 2)), balanced=True, cap_bytes=static_cap_bytes(0.05)))
        if add_up:
            o0 = other[0]
            if n <= few:
                pad = n % 2
                f_in = jnp.pad(f0, ((0, pad), (0, 0))) if pad else f0
                o_in = jnp.pad(o0, ((0, pad), (0, 0))) if pad else o0
                a = on_grid(f_in, waves, field_plan)
                b = on_grid(o_in, spheres, orbital_plan)
                total = jnp.sum(a.real * b.real + a.imag * b.imag, axis=0)
            else:
                starts = lax.optimization_barrier(jnp.arange(0, n, few, dtype=jnp.int32))
                row_off = jnp.arange(few, dtype=jnp.int32)

                def add_chunk(total, start):
                    begin = jnp.minimum(start, n - few)
                    f_blk = lax.dynamic_slice_in_dim(f0, begin, few, axis=0)
                    o_blk = lax.dynamic_slice_in_dim(o0, begin, few, axis=0)
                    a = on_grid(f_blk, waves, field_plan)
                    b = on_grid(o_blk, spheres, orbital_plan)
                    keep = (begin + row_off) >= start
                    part_re = jnp.where(keep[0::2, None, None, None], a.real * b.real, 0.0)
                    part_im = jnp.where(keep[1::2, None, None, None], a.imag * b.imag, 0.0)
                    return total + jnp.sum(part_re + part_im, axis=0), None

                total, _ = lax.scan(add_chunk, jnp.zeros(orbital_plan.fft_grid), starts, unroll=1)
            return on_sphere(ordered_psum(total, ("x", "y"))[None] + 0.0j, spheres)[None, :1]

        psi = on_grid(jnp.concatenate([other[0], jnp.zeros_like(other[0])]), spheres, orbital_plan)[0].real
        if n <= few:
            pad = n % 2
            f_in = jnp.pad(f0, ((0, pad), (0, 0))) if pad else f0
            out = on_sphere(psi * on_grid(f_in, waves, field_plan), spheres)[:n]
            return out[None]

        starts = lax.optimization_barrier(jnp.arange(0, n, few, dtype=jnp.int32))

        def make_chunk(f_blk):
            return on_sphere(psi * on_grid(f_blk, waves, field_plan), spheres)

        sample = jax.eval_shape(make_chunk, lax.dynamic_slice_in_dim(f0, 0, few, axis=0))
        init = jnp.zeros((n, sample.shape[1]), sample.dtype)

        def step_chunk(out, start):
            begin = jnp.minimum(start, n - few)
            f_blk = lax.dynamic_slice_in_dim(f0, begin, few, axis=0)
            return lax.dynamic_update_slice_in_dim(out, make_chunk(f_blk), begin, axis=0), None

        out, _ = lax.scan(step_chunk, init, starts, unroll=1)
        return out[None]
    return _compiled(mesh, _pw_one_state, (ROWS, ROWS if add_up else REP, REP, REP), REP if add_up else ROWS)


class Convolution:
    """``T_k(r) = sum_q V_(k-q)(r) A_q(r)`` and ``Y_k(r) = sum_q G_(k+q)(r) A_q(r)^*``, summed over terms.

    ``A`` ``(n_q, mu, n_G)`` are potentials, one per interpolation point and q; ``V`` and ``G``
    ``(n_k, mu, n_G)`` orbital sums with that point as second argument, for spinors with its component, and the field
    multiplies all components alike.  ``T`` and ``Y`` come back on the spheres of the orbitals.  The q may be a part of
    the grid.  Real rows in give real rows back.
    A term ``(c, i, j, w)`` adds ``w V_i A_c`` to ``T_j`` and ``w G_j A_c^*`` to ``Y_i``.
    """

    def __init__(self, spheres: Spheres, q_crys, q_g, q_live, mesh):
        from scipy.fft import next_fast_len
        from common.kpoint_utils import match_kpoints_periodic
        q_g = np.where(q_live[..., None], q_g, 0)
        # The smallest box whose products alias only outside the spheres of the orbitals.
        reach = 2 * np.abs(spheres.g).max(axis=(0, 1)) + np.abs(q_g).max(axis=(0, 1)) + 1
        grid = tuple(next_fast_len(int(n)) for n in reach)
        put = partial(everywhere, mesh=mesh)
        axes = tuple(np.arange(n, dtype=np.float64) / n for n in grid)

        def _is_gamma(k_arr):
            return bool(len(k_arr) == 1 and np.allclose(k_arr, 0.0, atol=1.0e-12))

        def tables(k, g, live):
            plan, index = SphereBoxPlan.from_gvecs_with_index(g, grid, live)
            partner = partners(k, g, live, grid) if spheres.partner is not None else np.zeros(1, np.int32)
            k_arr = np.asarray(k, float)
            gamma = _is_gamma(k_arr)
            if gamma:
                phase = None
            else:
                phase = tuple(
                    put(np.exp(2j * np.pi * np.outer(k_arr[:, ax], frac)))
                    for ax, frac in enumerate(axes)
                )
            return plan, gamma, (put(index), phase, put(grid_place(k, spheres.kgrid).astype(np.int32)), put(partner))
        self.grid = grid
        orbital_plan, orb_gamma, self.spheres = tables(spheres.k_crys, spheres.g, spheres.live)
        field_plan, field_gamma, self.waves = tables(q_crys, q_g, q_live)
        # Precompute (-k, -G - m_shift) gather map for spinor TRS half-block reconstruction.
        k_c = np.asarray(spheres.k_crys, float)
        k_neg_idx, max_err_k = match_kpoints_periodic(k_c, k_c, sign=+1, tol=None, require_bijection=False)
        k_closed = bool(max_err_k < 1.0e-6 and int(np.unique(k_neg_idx).size) == len(k_c))
        m_shift = np.rint(k_c + k_c[k_neg_idx]).astype(np.int64)
        g_neg = -np.asarray(spheres.g, np.int64) - m_shift[:, None, :]
        flat_neg = np.ravel_multi_index(tuple(np.moveaxis(g_neg % np.asarray(grid), -1, 0)), grid)
        neg_index = orbital_plan.compact_box_index_np(
            np.where(spheres.live, flat_neg, int(np.prod(grid)) + np.arange(spheres.g.shape[1]))
        ).astype(np.int32)
        vol = orbital_plan.full_size if orbital_plan.is_full else orbital_plan.bbox_size
        in_box = bool((not np.any(spheres.live)) or np.all((neg_index[spheres.live] >= 0) & (neg_index[spheres.live] < vol)))
        self.trs_ready = bool(spheres.spins == 2 and k_closed and in_box)
        self.trs_tables = (put(k_neg_idx), put(neg_index))
        self.one_state = partial(_one_state_program, mesh, orbital_plan, field_plan)
        self.program = partial(
            _convolution_program, mesh, orbital_plan, field_plan, spheres.kgrid, spheres.spins,
            orb_gamma=orb_gamma, field_gamma=field_gamma,
        )

    def with_state(self, fields, state):
        """``F_nu psi`` ``(1, nu, n_G)`` for one state ``(1, 1, n_G)`` at Gamma, both real rows."""
        return self.one_state(False)(fields, state, self.waves, self.spheres)

    def added_up(self, fields, theta):
        """``sum_nu F_nu theta_nu`` ``(1, 1, n_G)`` of real rows at Gamma, on every rank."""
        return self.one_state(True)(fields, theta, self.waves, self.spheres)

    def __call__(self, fields, inner, outer, table, *, trs_spinor: bool = False, need_t: bool = True) -> tuple:
        """The lists ``(T, Y)`` from those of ``A, V, G`` (or ``([], Y)`` when ``need_t=False``)."""
        real = not jnp.iscomplexobj(fields[0])
        use_trs = bool(trs_spinor and self.trs_ready and not real)
        if not need_t:
            y_out = self.program(table, real, use_trs, need_t=False)(
                fields, outer, self.waves, self.spheres, self.trs_tables,
            )
            return [], y_out
        return self.program(table, real, use_trs, need_t=True)(
            fields, inner, outer, self.waves, self.spheres, self.trs_tables,
        )
