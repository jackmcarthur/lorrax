"""2x2 block-cyclic recursive Cholesky, triangular solve, HPD check, and inverse on ``P(None, 'x', 'y')``.

For positive definite face stacks whose local Cholesky working set
(:func:`distrib_la.plan.analytic_op_bytes`) exceeds the canonical per-rank panel budget
(:func:`lxkit.memory.panel_budget_bytes` capped at :data:`distrib_la.plan.ANALYTIC_TILE_BYTES`)
on a ``p x p`` square mesh (``p >= 2``), :func:`block_cholesky_factor`, :func:`block_tri_solve`,
:func:`block_cho_solve`, :func:`block_cho_solve_fwd`, :func:`block_hpd_check`,
:func:`block_cholesky`, and :func:`block_inverse` run 2x2 block-cyclic recursion built entirely on
:func:`distrib_la.panel_matmul` (FP64 Tensor Cores, bounded SUMMA panels via
:func:`_panel_budget`).

The halves are taken inside every rank's own tile (``h = (n // p) // 2``, supporting both even
and odd tile extents), keeping all ``p^2`` ranks load-balanced at every level with zero data
redistribution.  Cholesky, triangular solves, and HPD checks never form an explicit ``A^-1`` or
``L^-1`` inside the factorization, preserving LAPACK-grade ``O(eps)`` backward stability even at
``cond(A) ~ 1e10`` while running at Tensor Core GEMM throughput.  Multi-RHS forward steps
concatenate ``[A12 | B1]`` and ``[A22 | B2]`` locally along axis 2 so every recursion level fuses
the Schur complement and RHS updates into a single :func:`panel_matmul`, and every leaf gathers
``A`` once across ``('x','y')`` for a single local Cholesky, while the ranks of a mesh column share
the RHS columns by one exchange across ``'x'`` there and one back (never ``'y'``).
:func:`block_cho_solve` retains a recursive factor tree ``(l11_tree, u12, l22_tree)`` so backward
solves consume ``u12`` directly with ``transa='N'`` (zero factor-assembly or backward-solve
``ppermute`` transposes); its leaves are whole factors on every rank, ``n n_leaf`` elements in all.  Non-positive-definite inputs
cleanly NaN-poison every failed batch row across all outputs (never raising FFI errors).

Non-Hermitian :func:`block_inverse` (``hermitian=False``) uses the same 2x2 block recursion for
matrices whose leading blocks are invertible without pivoting (positive definite Hermitian part
or ``|1 - A| < 1``).
"""
from __future__ import annotations

from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from lxkit import all_to_all, memory, ordered_psum, to_transpose_partner

from distrib_la._collectives import warm_mesh_cliques
from distrib_la._panel_matmul import cuda_lhs_jit, panel_matmul
from distrib_la.blocks import face_diagonal_mask, hermitian_part
from distrib_la.local_lu import solve_local, tri_solve_local
from distrib_la.matmul import summa_panel_bytes
from distrib_la.plan import ANALYTIC_TILE_BYTES, CHOLESKY_LOCAL_TILES, analytic_op_bytes

__all__ = [
    "block_cholesky",
    "block_cholesky_local",
    "block_cholesky_factor",
    "block_cholesky_factor_local",
    "block_cho_solve",
    "block_cho_solve_local",
    "block_cho_solve_fwd",
    "block_cho_solve_fwd_local",
    "block_hpd_check",
    "block_hpd_check_local",
    "block_inverse",
    "block_inverse_local",
    "complement_solve",
    "block_potrs",
    "block_tri_solve",
    "block_tri_solve_local",
]

_FACE = P(None, "x", "y")
#: Optional element-count leaf override (``None`` in production: leaf size is byte-driven via
#: ``distrib_la.plan.analytic_op_bytes("cholesky", n, dtype) <= panel_bytes``; tests may
#: monkeypatch ``_GATHER_EXTENT`` to an integer to force multi-level recursion at small ``n``).
_GATHER_EXTENT: int | None = None
#: Maximum gathered RHS/batch workspace per rank inside leaf gathered programs (bounded also by
#: ``panel_bytes // 2`` on tight budgets; tests may monkeypatch smaller caps).
_GATHER_CHUNK_BYTES = 512 << 20
#: Columns per sweep on one device for non-Hermitian ``block_inverse_local``.
_SWEEP_EXTENT = 384
#: Quantized SUMMA panel budget bounds, bytes per rank (canonical ``ANALYTIC_TILE_BYTES`` ceiling).
_PANEL_CAP_FLOOR = 64 << 20
_PANEL_CAP_CEIL = ANALYTIC_TILE_BYTES


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _glue(x11, x12, x21, x22):
    return jnp.concatenate([jnp.concatenate([x11, x12], axis=2),
                            jnp.concatenate([x21, x22], axis=2)], axis=1)


def _gather_face_full(sub):
    """Gather local ``(b_c, m, k_loc)`` face tile across ``'y'`` then ``'x'`` (leading-axis)."""
    g = lax.all_gather(jnp.moveaxis(sub, 2, 0), "y", axis=0, tiled=True)
    g = lax.all_gather(jnp.moveaxis(g, 2, 0), "x", axis=0, tiled=True)
    return jnp.moveaxis(g, 2, 0)


def _slice_own_tile(x, rows: int, cols: int):
    x = lax.dynamic_slice_in_dim(x, lax.axis_index("x") * rows, rows, axis=1)
    return lax.dynamic_slice_in_dim(x, lax.axis_index("y") * cols, cols, axis=2)


def _run_batched_chunks(inputs, b_chunk: int, eval_chunk, init_fn):
    """Run ``eval_chunk(*sub_inputs)`` directly if ``nb <= b_chunk``, else via ``lax.scan``."""
    nb = int(inputs[0].shape[0])
    if nb <= b_chunk:
        return eval_chunk(*inputs)
    n_chunks = -(-nb // b_chunk)
    starts = lax.optimization_barrier(
        jnp.minimum(jnp.arange(n_chunks, dtype=jnp.int32) * b_chunk, nb - b_chunk))

    def step(acc, start):
        subs = tuple(lax.dynamic_slice_in_dim(x, start, b_chunk, axis=0) for x in inputs)
        part = eval_chunk(*subs)
        return jax.tree.map(
            lambda buf, val: lax.dynamic_update_slice_in_dim(buf, val, start, axis=0),
            acc, part), None

    out, _ = lax.scan(step, init_fn(), starts, unroll=1)
    return out


def _poison_rows(arrs, ok_row):
    """NaN-poison every failed batch row symmetrically across all arrays in ``arrs``."""
    mask = ok_row[:, None, None]
    return jax.tree.map(lambda x: jnp.where(mask, x, jnp.asarray(jnp.nan, x.dtype)), arrs)


def _local_chol_factor(g, *, assume_hermitian: bool = False):
    del assume_hermitian
    low = jnp.linalg.cholesky(0.5 * (g + _dagger(g)))
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    return _poison_rows(low, ok)


def _local_tri_inv(low):
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    one = jnp.broadcast_to(jnp.eye(low.shape[-1], dtype=low.dtype), low.shape)
    return _poison_rows(tri_solve_local(low, one), ok)


def _local_chol_pair(g, *, assume_hermitian: bool = False):
    del assume_hermitian
    low = jnp.linalg.cholesky(0.5 * (g + _dagger(g)))
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    one = jnp.broadcast_to(jnp.eye(g.shape[-1], dtype=g.dtype), g.shape)
    inv_l = tri_solve_local(low, one)
    return _poison_rows((low, inv_l), ok)


def _local_tri_solve(low, rhs, *, trans: str = "N"):
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    is_c = (trans == "C")
    return _poison_rows(tri_solve_local(low, rhs, transpose=is_c, conjugate=is_c), ok)


def _local_potrs(low, rhs):
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    y = tri_solve_local(low, rhs, transpose=False, conjugate=False)
    x = tri_solve_local(low, y, transpose=True, conjugate=True)
    return _poison_rows(x, ok)


def _local_cho_solve(a, rhs, *, assume_hermitian: bool = False, return_logdet: bool = False):
    del assume_hermitian
    low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
    diag = jnp.diagonal(low, axis1=-2, axis2=-1).real
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1)) & jnp.all(diag > 0.0, axis=-1)
    y = tri_solve_local(low, rhs, transpose=False, conjugate=False)
    x = _poison_rows(tri_solve_local(low, y, transpose=True, conjugate=True), ok)
    if not return_logdet:
        return x
    ld = jnp.where(
        ok,
        2.0 * jnp.sum(jnp.log(jnp.where(diag > 0.0, diag, 1.0)), axis=-1),
        jnp.asarray(jnp.nan, diag.dtype),
    )
    return x, ld


def _local_cho_solve_fwd_1(a, rhs, *, return_factor: bool):
    low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    y = tri_solve_local(low, rhs, transpose=False, conjugate=False)
    return _poison_rows((low, y) if return_factor else y, ok)


def _local_cho_solve_fwd_2(a, rhs0, rhs1, *, return_factor: bool):
    low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
    ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
    k = int(rhs0.shape[-1])
    y_both = tri_solve_local(
        low, jnp.concatenate([rhs0, rhs1], axis=-1), transpose=False, conjugate=False)
    y0, y1 = y_both[:, :, :k], y_both[:, :, k:]
    return _poison_rows((low, y0, y1) if return_factor else (y0, y1), ok)


def _local_hpd_check(a, *, assume_hermitian: bool = False):
    del assume_hermitian
    low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
    return jnp.all(jnp.isfinite(low), axis=(-2, -1))


def block_cho_solve_fwd_local(a, b, *, return_factor: bool = False, assume_hermitian: bool = False):
    """Local fused Cholesky + 1- or 2-RHS forward TRSM ``L Y = B`` with symmetric NaN poisoning."""
    del assume_hermitian
    if isinstance(b, tuple):
        if len(b) != 2:
            raise ValueError(
                f"GATE block_inverse_rhs: got tuple of length {len(b)}; want single RHS array "
                "or 2-tuple (b0, b1).")
        return _local_cho_solve_fwd_2(a, b[0], b[1], return_factor=bool(return_factor))
    return _local_cho_solve_fwd_1(a, b, return_factor=bool(return_factor))


block_cholesky_local = _local_chol_pair
block_cholesky_factor_local = _local_chol_factor
block_tri_solve_local = _local_tri_solve
block_cho_solve_local = _local_cho_solve
block_hpd_check_local = _local_hpd_check


def block_inverse_local(a, *, hermitian: bool = True, assume_hermitian: bool = False):
    """Inverse of a stack ``(b, n, n)`` on one device; traceable (:func:`local_batch` kernels).

    For ``hermitian=True`` runs direct zero-padding Cholesky + triangular solve + Gram
    (``L = cholesky(Herm(a))``, ``X = L^-1``, ``X^H X``): 3 XLA ops, ROCm >2 GiB safe via
    :func:`tri_solve_local`, and cleanly returns ``NaN`` on non-HPD inputs.  When
    ``assume_hermitian=True``, skips explicit Hermitian projection ``0.5 * (a + a^H)``.

    For ``hermitian=False`` runs unpivoted block Gauss-Jordan sweeps of width
    :data:`_SWEEP_EXTENT` in a single ``lax.scan`` loop.
    """
    n = int(a.shape[-1])
    if n == 0:
        return a
    if hermitian:
        low = jnp.linalg.cholesky(a if assume_hermitian else 0.5 * (a + _dagger(a)))
        ok = jnp.all(jnp.isfinite(low), axis=(-2, -1))
        one = jnp.broadcast_to(jnp.eye(n, dtype=a.dtype), a.shape)
        inv_l = tri_solve_local(low, one)
        return _poison_rows(_dagger(inv_l) @ inv_l, ok)

    width = min(_SWEEP_EXTENT, n)
    steps = -(-n // width)
    pad = steps * width - n
    if pad:                                                         # ones on the new diagonal
        a = jnp.pad(a, ((0, 0), (0, pad), (0, pad)))
        idx = jnp.arange(n, n + pad)
        a = a.at[:, idx, idx].set(jnp.asarray(1.0, dtype=a.dtype))
    one = jnp.broadcast_to(jnp.eye(width, dtype=a.dtype), (a.shape[0], width, width))

    def sweep(m, k):
        lo = k * width
        col = lax.dynamic_slice_in_dim(m, lo, width, axis=2)
        row = lax.dynamic_slice_in_dim(m, lo, width, axis=1)
        d = solve_local(lax.dynamic_slice_in_dim(col, lo, width, axis=1), one)
        right = d @ row
        left = col @ d
        m = m - col @ right
        m = lax.dynamic_update_slice_in_dim(m, left, lo, axis=2)
        m = lax.dynamic_update_slice_in_dim(m, right, lo, axis=1)
        return lax.dynamic_update_slice(m, -d, (jnp.zeros((), lo.dtype), lo, lo)), None
    out, _ = lax.scan(sweep, a, jnp.arange(steps))
    return -out[:, :n, :n]


def _on_tiles(mesh, fn, n_in: int, n_out: int):
    face = NamedSharding(mesh, _FACE)
    out_sh = face if n_out == 1 else (face,) * n_out
    return jax.jit(
        shard_map(fn, mesh=mesh, in_specs=(_FACE,) * n_in,
                  out_specs=_FACE if n_out == 1 else (_FACE,) * n_out,
                  check_vma=False),
        out_shardings=out_sh,
    )


@lru_cache(maxsize=32)
def _split_program(mesh, h: int, hermitian: bool):
    if hermitian:
        return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, h:]), 1, 3)
    return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, :h], a[:, h:, h:]),
                     1, 4)


@lru_cache(maxsize=32)
def _split_lower_program(mesh, h: int):
    return _on_tiles(mesh, lambda l: (l[:, :h, :h], l[:, h:, :h], l[:, h:, h:]), 1, 3)


@lru_cache(maxsize=32)
def _vsplit_program(mesh, h: int):
    return _on_tiles(mesh, lambda b: (b[:, :h, :], b[:, h:, :]), 1, 2)


@lru_cache(maxsize=8)
def _vstack_program(mesh):
    return _on_tiles(mesh, lambda x1, x2: jnp.concatenate([x1, x2], axis=1), 2, 1)


@lru_cache(maxsize=8)
def _hcat_program(mesh):
    """Locally concatenate two face stacks along axis 2 (zero cross-rank communication)."""
    return _on_tiles(mesh, lambda b0, b1: jnp.concatenate([b0, b1], axis=2), 2, 1)


@lru_cache(maxsize=32)
def _hsplit_program(mesh, k0: int):
    """Locally split a concatenated face stack along axis 2 at local column ``k0``."""
    return _on_tiles(mesh, lambda x: (x[:, :, :k0], x[:, :, k0:]), 1, 2)


@lru_cache(maxsize=32)
def _col_slice_program(mesh, start: int, stop: int | None):
    """Locally slice axis-2 columns ``[start:stop]`` of a face stack (zero communication)."""
    return _on_tiles(mesh, lambda x: x[:, :, start:stop], 1, 1)


@lru_cache(maxsize=32)
def _split_concat_program(mesh, h: int):
    """Fuse 2x2 Hermitian split of ``A`` with vsplit+hcat of ``B``: ``(A11, [A12|B1], [A22|B2])``."""
    def local(a, b):
        return (
            a[:, :h, :h],
            jnp.concatenate([a[:, :h, h:], b[:, :h, :]], axis=2),
            jnp.concatenate([a[:, h:, h:], b[:, h:, :]], axis=2),
        )
    return _on_tiles(mesh, local, 2, 3)


@lru_cache(maxsize=8)
def _join_program(mesh, hermitian: bool):
    if not hermitian:
        return _on_tiles(mesh, lambda x, w, wl, z: _glue(x, -w, -wl, z), 4, 1)
    p = int(mesh.shape["x"])

    def join(x, w, z):
        # Lower-left block is the conjugate transpose of w (handles even and odd tile halves).
        wl = _dagger(to_transpose_partner(w, p))
        return _glue(x, -w, -wl, z)
    return _on_tiles(mesh, join, 3, 1)


@lru_cache(maxsize=8)
def _join_lower_from_u_program(mesh):
    """Assemble lower-triangular ``L = [[L11, 0], [U12^H, L22]]`` in recursive block order."""
    p = int(mesh.shape["x"])

    def join(l11, u12, l22):
        zero12 = jnp.zeros_like(u12)
        l21 = _dagger(to_transpose_partner(u12, p))
        return _glue(l11, zero12, l21, l22)
    return _on_tiles(mesh, join, 3, 1)


@lru_cache(maxsize=8)
def _join_lower_program(mesh):
    """Assemble lower-triangular ``[[X11, 0], [X21, X22]]`` in recursive block order."""
    def join(x11, x21, x22):
        zero12 = jnp.zeros((x11.shape[0], x11.shape[1], x22.shape[2]), x11.dtype)
        return _glue(x11, zero12, x21, x22)
    return _on_tiles(mesh, join, 3, 1)


@lru_cache(maxsize=8)
def _poison_nonfinite_rows_program(mesh, n_out: int):
    """Symmetrically NaN-poison any batch row with a non-finite entry in any output tile."""
    face = NamedSharding(mesh, _FACE)
    out_sh = face if n_out == 1 else (face,) * n_out

    def local(*arrs):
        ok_loc = jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(a), axis=(1, 2)) for a in arrs]), axis=0)
        ok_all = lax.pmin(ok_loc.astype(jnp.int32), ("x", "y")) != 0
        out = tuple(
            jnp.where(ok_all[:, None, None], a, jnp.asarray(jnp.nan, a.dtype)) for a in arrs)
        return out[0] if n_out == 1 else out

    return cuda_lhs_jit(
        mesh,
        shard_map(
            local, mesh=mesh, in_specs=(_FACE,) * n_out,
            out_specs=_FACE if n_out == 1 else (_FACE,) * n_out,
            check_vma=False,
        ),
        donate_argnums=tuple(range(n_out)),
        out_shardings=out_sh,
    )


@lru_cache(maxsize=4)
def _diag_logdet_program(mesh):
    """``2 * sum(log(diag(L)))`` from a face-sharded Cholesky factor ``L`` (``NaN`` if non-HPD)."""
    def _diag_logdet_local(low):
        real_dt = jnp.real(low).dtype
        diag = face_diagonal_mask(low.shape[1], low.shape[2])
        d_re = low.real
        ok_loc = jnp.all(jnp.isfinite(low), axis=(1, 2)) & jnp.all(jnp.where(diag, d_re > 0.0, True), axis=(1, 2))
        ok_all = lax.pmin(ok_loc.astype(jnp.int32), ("x", "y")) != 0
        s_loc = jnp.sum(jnp.where(diag, 2.0 * jnp.log(jnp.where(diag & (d_re > 0.0), d_re, 1.0)), 0.0), axis=(1, 2))
        s_all = ordered_psum(s_loc, ("x", "y"))
        return jnp.where(ok_all, s_all, jnp.asarray(jnp.nan, real_dt))

    return jax.jit(
        shard_map(_diag_logdet_local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
        out_shardings=NamedSharding(mesh, P()),
    )


#: ``op -> (local_fn, n_in, n_out, is_replicated_out)`` for single-device and gathered ops.
_LOCAL_FACE_OPS = {
    "inv_h": (partial(block_inverse_local, hermitian=True), 1, 1, False),
    "inv_g": (partial(block_inverse_local, hermitian=False), 1, 1, False),
    "chol": (_local_chol_pair, 1, 2, False),
    "chol_factor": (_local_chol_factor, 1, 1, False),
    "tri_inv": (_local_tri_inv, 1, 1, False),
    "tri_N": (partial(_local_tri_solve, trans="N"), 2, 1, False),
    "tri_C": (partial(_local_tri_solve, trans="C"), 2, 1, False),
    "potrs": (_local_potrs, 2, 1, False),
    "cho_solve": (partial(_local_cho_solve, return_logdet=False), 2, 1, False),
    "cho_solve_logdet": (partial(_local_cho_solve, return_logdet=True), 2, 2, "face_rep"),
    "cho_solve_fwd_1": (partial(_local_cho_solve_fwd_1, return_factor=False), 2, 1, False),
    "cho_solve_fwd_1_f": (partial(_local_cho_solve_fwd_1, return_factor=True), 2, 2, False),
    "cho_solve_fwd_2": (partial(_local_cho_solve_fwd_2, return_factor=False), 3, 2, False),
    "cho_solve_fwd_2_f": (partial(_local_cho_solve_fwd_2, return_factor=True), 3, 3, False),
    "hpd_check": (_local_hpd_check, 1, 1, True),
}


@lru_cache(maxsize=32)
def _local_op_program(mesh, op: str):
    """Single-device (``p == 1``) face-layout program for ``op`` in :data:`_LOCAL_FACE_OPS`."""
    fn, n_in, n_out, is_rep = _LOCAL_FACE_OPS[op]
    if is_rep == "face_rep":
        return jax.jit(
            shard_map(fn, mesh=mesh, in_specs=(_FACE,) * n_in, out_specs=(_FACE, P()), check_vma=False),
            out_shardings=(NamedSharding(mesh, _FACE), NamedSharding(mesh, P())),
        )
    if is_rep:
        return jax.jit(
            shard_map(fn, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return _on_tiles(mesh, fn, n_in, n_out)


@lru_cache(maxsize=32)
def _gathered_op_program(mesh, op: str, chunk_bytes: int):
    """Whole-matrix gathered program for 1-input square ops with batch chunking."""
    fn, n_in, n_out, is_rep = _LOCAL_FACE_OPS[op]
    assert n_in == 1
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def body(a):
        nb, rows, cols = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        item = int(a.dtype.itemsize)
        mat_bytes = max(1, (rows * p) * (cols * p) * item)
        b_chunk = max(1, cap // mat_bytes)

        def eval_chunk(sub):
            out = fn(_gather_face_full(sub))
            if is_rep:
                return out
            return jax.tree.map(lambda x: _slice_own_tile(x, rows, cols), out)

        def make_init():
            if is_rep:
                return jnp.zeros((nb,), dtype=jnp.bool_)
            shape = (nb, rows, cols)
            return (jnp.zeros(shape, a.dtype) if n_out == 1
                    else tuple(jnp.zeros(shape, a.dtype) for _ in range(n_out)))

        out = _run_batched_chunks((a,), b_chunk, eval_chunk, make_init)
        if is_rep:
            return lax.pmin(out.astype(jnp.int32), ("x", "y")).astype(jnp.bool_)
        return out

    if is_rep:
        return jax.jit(
            shard_map(body, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return _on_tiles(mesh, body, 1, n_out)


def _solve_x_rhs(l_full, ok_row, rhs_local, *, is_c: bool, solve_bwd: bool, cap: int, p: int):
    """Solve ``L X = B`` / ``L^H X = B`` / ``L L^H X = B`` for face tiles of ``B`` with ``L`` on every rank.

    The ``p`` ranks of a mesh column hold the same columns, each some of their rows.  One exchange over ``'x'`` gives
    every rank whole columns, ``k / p^2`` of them, a second one brings the rows back.  Gathered, each of them would
    solve for all ``k / p`` columns and throw ``(p - 1) / p`` of the result away: ``p`` times the work and ``p / 2``
    times the transfers, more than the products of the recursion from 16 ranks on.  Columns go in chunks where the
    whole ones a rank gets exceed ``cap`` bytes.
    """
    bc, rows, k_loc = int(rhs_local.shape[0]), int(rhs_local.shape[1]), int(rhs_local.shape[2])
    width = -(-k_loc // p) * p                                      # zero columns fill up the last share
    nan = jnp.asarray(jnp.nan, rhs_local.dtype)
    mask = ok_row[:, None, None]
    if width == 0:
        return rhs_local
    if width > k_loc:
        rhs_local = jnp.pad(rhs_local, ((0, 0), (0, 0), (0, width - k_loc)))

    def solve_strip(b_strip):
        sol = all_to_all(b_strip, "x", split_axis=2, concat_axis=1, tiled=True)
        if solve_bwd or not is_c:
            sol = tri_solve_local(l_full, sol, transpose=False, conjugate=False)
        if solve_bwd or is_c:
            sol = tri_solve_local(l_full, sol, transpose=True, conjugate=True)
        own = all_to_all(sol, "x", split_axis=1, concat_axis=2, tiled=True)
        return jnp.where(mask, own, nan)

    c_chunk = p * max(1, cap // max(1, bc * rows * p * int(rhs_local.dtype.itemsize)))
    if width <= c_chunk:
        out = solve_strip(rhs_local)
    else:
        n_chunks = -(-width // c_chunk)
        starts = lax.optimization_barrier(
            jnp.minimum(jnp.arange(n_chunks, dtype=jnp.int32) * c_chunk, width - c_chunk))

        def step(acc, start):
            sub = lax.dynamic_slice_in_dim(rhs_local, start, c_chunk, axis=2)
            return lax.dynamic_update_slice_in_dim(acc, solve_strip(sub), start, axis=2), None

        out, _ = lax.scan(step, jnp.zeros_like(rhs_local), starts, unroll=1)
    return out[:, :, :k_loc]


@lru_cache(maxsize=16)
def _gathered_x_tri_solve_program(mesh, trans: str, chunk_bytes: int):
    """Leaf ``L X = B`` (``'N'``) or ``L^H X = B`` (``'C'``): gather ``L`` full, exchange ``B`` over ``'x'``."""
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))
    is_c = (trans == "C")

    def body(l_in, rhs):
        rows, k_loc = int(rhs.shape[1]), int(rhs.shape[2])
        n = rows * p
        item = int(rhs.dtype.itemsize)
        mat_bytes = max(1, (n * n + n * k_loc) * item)
        b_chunk = max(1, cap // mat_bytes)

        def eval_chunk(l_sub, b_sub):
            l_full = _gather_face_full(l_sub)
            ok = jnp.all(jnp.isfinite(l_full), axis=(-2, -1))
            return _solve_x_rhs(l_full, ok, b_sub, is_c=is_c, solve_bwd=False, cap=cap, p=p)

        return _run_batched_chunks(
            (l_in, rhs), b_chunk, eval_chunk, lambda: jnp.zeros_like(rhs))

    return _on_tiles(mesh, body, 2, 1)


@lru_cache(maxsize=16)
def _gathered_x_potrs_program(mesh, chunk_bytes: int):
    """Leaf ``L L^H X = B``: gather ``L`` full ONCE, exchange ``B`` over ``'x'``, fwd+bwd solve."""
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def body(l_in, rhs):
        rows, k_loc = int(rhs.shape[1]), int(rhs.shape[2])
        n = rows * p
        item = int(rhs.dtype.itemsize)
        mat_bytes = max(1, (n * n + n * k_loc) * item)
        b_chunk = max(1, cap // mat_bytes)

        def eval_chunk(l_sub, b_sub):
            l_full = _gather_face_full(l_sub)
            ok = jnp.all(jnp.isfinite(l_full), axis=(-2, -1))
            return _solve_x_rhs(l_full, ok, b_sub, is_c=False, solve_bwd=True, cap=cap, p=p)

        return _run_batched_chunks(
            (l_in, rhs), b_chunk, eval_chunk, lambda: jnp.zeros_like(rhs))

    return _on_tiles(mesh, body, 2, 1)


@lru_cache(maxsize=32)
def _gathered_x_cho_solve_program(mesh, chunk_bytes: int, return_logdet: bool = False):
    """Leaf ``A X = B``: gather ``A`` full, factor once, exchange ``B`` over ``'x'``, fwd+bwd solve."""
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def _gathered_cho_solve_body(a_in, rhs):
        nb, rows, k_loc = int(rhs.shape[0]), int(rhs.shape[1]), int(rhs.shape[2])
        n = rows * p
        item = int(rhs.dtype.itemsize)
        mat_bytes = max(1, (n * n + n * k_loc) * item)
        b_chunk = max(1, cap // mat_bytes)
        real_dt = jnp.real(a_in).dtype

        def eval_chunk(a_sub, b_sub):
            a_full = _gather_face_full(a_sub)
            l_full = jnp.linalg.cholesky(0.5 * (a_full + _dagger(a_full)))
            diag = jnp.diagonal(l_full, axis1=-2, axis2=-1).real
            ok = jnp.all(jnp.isfinite(l_full), axis=(-2, -1)) & jnp.all(diag > 0.0, axis=-1)
            sol = _solve_x_rhs(l_full, ok, b_sub, is_c=False, solve_bwd=True, cap=cap, p=p)
            if not return_logdet:
                return sol
            ld = jnp.where(
                ok,
                2.0 * jnp.sum(jnp.log(jnp.where(diag > 0.0, diag, 1.0)), axis=-1),
                jnp.asarray(jnp.nan, real_dt),
            )
            return sol, ld

        if return_logdet:
            return _run_batched_chunks(
                (a_in, rhs), b_chunk, eval_chunk,
                lambda: (jnp.zeros_like(rhs), jnp.zeros((nb,), dtype=real_dt)),
            )
        return _run_batched_chunks(
            (a_in, rhs), b_chunk, eval_chunk, lambda: jnp.zeros_like(rhs))

    if return_logdet:
        return jax.jit(
            shard_map(
                _gathered_cho_solve_body, mesh=mesh,
                in_specs=(_FACE, _FACE), out_specs=(_FACE, P()), check_vma=False,
            ),
            out_shardings=(NamedSharding(mesh, _FACE), NamedSharding(mesh, P())),
        )
    return _on_tiles(mesh, _gathered_cho_solve_body, 2, 1)


@lru_cache(maxsize=16)
def _whole_factor_tri_solve_c_program(mesh, chunk_bytes: int):
    """Leaf ``L^H X = B`` with the whole factor ``L`` on every rank already."""
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def body(l_full, rhs):
        ok = jnp.all(jnp.isfinite(l_full), axis=(-2, -1))
        return _solve_x_rhs(l_full, ok, rhs, is_c=True, solve_bwd=False, cap=cap, p=p)

    return jax.jit(shard_map(body, mesh=mesh, in_specs=(P(), _FACE), out_specs=_FACE, check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=64)
def _gathered_x_cho_solve_fwd_program(mesh, n_rhs: int, return_factor: bool, chunk_bytes: int, *,
                                      whole_factor: bool = False, return_logdet: bool = False):
    """Leaf fused Cholesky + multi-RHS forward TRSM: gather ``A`` full once, exchange all ``B`` over ``'x'`` once.

    Supports any ``n_rhs >= 1`` with arbitrary (possibly mismatched) column widths by concatenating
    all RHS local column tiles along axis 2 into a single exchange + single ``tri_solve_local``
    (column-chunked automatically inside :func:`_solve_x_rhs` if total width exceeds ``chunk_bytes``).
    With ``whole_factor`` every rank keeps all of ``L`` for the backward solve instead of its tile.
    When ``return_logdet=True``, appends replicated ``2 * sum(log(diag(L)))`` to the returned tuple.
    """
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))
    n_out = n_rhs + (1 if return_factor else 0)

    def _gathered_cho_solve_fwd_body(a_in, *rhs_list):
        nb, rows = int(a_in.shape[0]), int(a_in.shape[1])
        n = rows * p
        item = int(a_in.dtype.itemsize)
        k_locs = tuple(int(r.shape[2]) for r in rhs_list)
        k_tot = sum(k_locs)
        mat_bytes = max(1, (n * n + n * k_tot) * item)
        b_chunk = max(1, cap // mat_bytes)
        real_dt = jnp.real(a_in).dtype

        def eval_chunk(a_sub, *b_subs):
            a_full = _gather_face_full(a_sub)
            l_full = jnp.linalg.cholesky(0.5 * (a_full + _dagger(a_full)))
            diag = jnp.diagonal(l_full, axis1=-2, axis2=-1).real
            ok = jnp.all(jnp.isfinite(l_full), axis=(-2, -1)) & jnp.all(diag > 0.0, axis=-1)
            if n_rhs == 1:
                ys = (_solve_x_rhs(l_full, ok, b_subs[0], is_c=False, solve_bwd=False, cap=cap, p=p),)
            else:
                y_cat = _solve_x_rhs(
                    l_full, ok, jnp.concatenate(b_subs, axis=2),
                    is_c=False, solve_bwd=False, cap=cap, p=p,
                )
                parts = []
                off = 0
                for kl in k_locs:
                    parts.append(y_cat[:, :, off:off + kl])
                    off += kl
                ys = tuple(parts)
            ld_tail = (
                (jnp.where(
                    ok,
                    2.0 * jnp.sum(jnp.log(jnp.where(diag > 0.0, diag, 1.0)), axis=-1),
                    jnp.asarray(jnp.nan, real_dt),
                ),)
                if return_logdet else ()
            )
            if return_factor:
                l_own = _poison_rows(l_full if whole_factor else _slice_own_tile(l_full, rows, rows), ok)
                return (l_own, *ys, *ld_tail)
            if return_logdet:
                return (*ys, *ld_tail)
            return ys[0] if n_rhs == 1 else ys

        def make_init():
            y_inits = tuple(jnp.zeros_like(r) for r in rhs_list)
            ld_init = (jnp.zeros((nb,), dtype=real_dt),) if return_logdet else ()
            if return_factor:
                l_init = jnp.zeros((nb, n, n), a_in.dtype) if whole_factor else jnp.zeros_like(a_in)
                return (l_init, *y_inits, *ld_init)
            if return_logdet:
                return (*y_inits, *ld_init)
            return y_inits[0] if n_rhs == 1 else y_inits

        return _run_batched_chunks((a_in, *rhs_list), b_chunk, eval_chunk, make_init)

    if (whole_factor and return_factor) or return_logdet:
        l_specs = (P() if whole_factor else _FACE,) if return_factor else ()
        ld_specs = (P(),) if return_logdet else ()
        specs = (*l_specs, *(_FACE,) * n_rhs, *ld_specs)
        out_specs = specs[0] if len(specs) == 1 else specs
        out_sh = NamedSharding(mesh, specs[0]) if len(specs) == 1 else tuple(NamedSharding(mesh, s) for s in specs)
        return jax.jit(
            shard_map(
                _gathered_cho_solve_fwd_body, mesh=mesh,
                in_specs=(_FACE,) * (1 + n_rhs), out_specs=out_specs, check_vma=False,
            ),
            out_shardings=out_sh,
        )
    return _on_tiles(mesh, _gathered_cho_solve_fwd_body, 1 + n_rhs, n_out)


# ---------------------------------------------------------------------------
# 2x2 block-cyclic recursion built on panel_matmul (FP64 Tensor Cores)
# ---------------------------------------------------------------------------

def _panel_budget(a=None, mesh=None) -> int:
    """Compile-safe static SUMMA panel budget from ``lxkit.memory.panel_budget_bytes``."""
    del a, mesh
    return memory.panel_budget_bytes(0.10, floor=_PANEL_CAP_FLOOR, ceil=_PANEL_CAP_CEIL)


def _leaf_chunk_bytes(panel_bytes: int) -> int:
    """Leaf gather cap bounded by both ``_GATHER_CHUNK_BYTES`` and ``panel_bytes // 2``."""
    return max(1, min(int(_GATHER_CHUNK_BYTES), max(1, int(panel_bytes) // 2)))


def _is_leaf(n: int, dtype, p: int, panel_bytes: int) -> bool:
    """Byte-driven leaf predicate aligned with ``distrib_la.plan.analytic_op_bytes``.

    When :data:`_GATHER_EXTENT` is monkeypatched (tests), honors that explicit extent cutoff;
    otherwise gathers when ``analytic_op_bytes("cholesky", n, dtype) <= panel_bytes`` (strictly
    ``O(1) <= 10%`` of device budget, capped at :data:`ANALYTIC_TILE_BYTES`).
    """
    if n < 2 * p:
        return True
    if _GATHER_EXTENT is not None:
        return n <= int(_GATHER_EXTENT)
    return analytic_op_bytes("cholesky", n, dtype) <= int(panel_bytes)


def _max_leaf_n(dtype, p: int, panel_bytes: int | None = None) -> int:
    """Largest ``n`` treated as a single gathered leaf by :func:`_is_leaf`."""
    if _GATHER_EXTENT is not None:
        return max(2 * int(p) - 1, int(_GATHER_EXTENT))
    pb = _panel_budget() if panel_bytes is None else int(panel_bytes)
    item = max(1, int(jnp.dtype(dtype).itemsize))
    return max(2 * int(p) - 1, math.isqrt(max(1, pb) // max(1, int(CHOLESKY_LOCAL_TILES) * item)))


def _take(box):
    """Pop a 1-element ownership box ``[x]`` (releasing caller's ref) or pass ``x`` through."""
    return box.pop() if isinstance(box, list) else box


def _safe_delete(arr) -> None:
    """Delete concrete live ``jax.Array``; no-op for tracers or already-deleted buffers."""
    if not isinstance(arr, jax.core.Tracer) and isinstance(arr, jax.Array) and not arr.is_deleted():
        arr.delete()


def _rec_mm(a, b, *, mesh, panel_bytes: int, transa: str = "N", transb: str = "N",
            c=None, alpha: float = 1.0, beta: float = 1.0):
    """Geometry-aware :func:`panel_matmul` sized by :func:`summa_panel_bytes` (capped at ``panel_bytes``)."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = int(a.shape[2] if transa != "N" else a.shape[1])
    n = int(b.shape[1] if transb != "N" else b.shape[2])
    pbytes = summa_panel_bytes(
        int(a.dtype.itemsize), int(a.shape[0]), a.shape, b.shape, m, n, px, py,
        ceil=panel_bytes,
    )
    return panel_matmul(
        a, b, mesh=mesh, panel_bytes=pbytes,
        transa=transa, transb=transb, c=c, alpha=alpha, beta=beta,
    )


def _check(a, mesh) -> tuple:
    """``(side of the mesh, whether the matrix is a leaf, static panel budget, force_split)``."""
    p, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if a.ndim != 3 or p != py or int(a.shape[-1]) % p or int(a.shape[-2]) != int(a.shape[-1]):
        raise ValueError(
            f"GATE block_inverse_shape: got: {tuple(a.shape)} on a {p}x{py} "
            "mesh; want: 3D stack (b, n, n) of square matrices that tile a square mesh; "
            "why: the 2x2 block recursion halves every rank's tile on a square mesh; fix: pad "
            "the matrix to a multiple of p with a leading batch axis, or use "
            "distrib_la.local_batch with block_inverse_local.")
    panel_bytes = _panel_budget(a, mesh)
    n = int(a.shape[-1])
    small = _is_leaf(n, a.dtype, p, panel_bytes)
    force_split = False
    if small and _GATHER_EXTENT is None and n >= 2 * p and memory.force_distributed_la():
        # Honor LORRAX_FORCE_DISTRIBUTED_LA=1 by exercising distributed 2x2 recursion
        # at top level while letting children settle cleanly at byte-driven leaves.
        small = False
        force_split = True
    return p, small, panel_bytes, force_split


def _check_rhs(a, b, mesh) -> tuple:
    """Validate square ``a (nb, n, n)`` and RHS ``b (nb, n, k)`` on ``mesh``."""
    p, small, panel_bytes, force_split = _check(a, mesh)
    if (b.ndim != 3 or int(b.shape[0]) != int(a.shape[0]) or int(b.shape[1]) != int(a.shape[1])
            or int(b.shape[2]) % p or b.dtype != a.dtype):
        raise ValueError(
            f"GATE block_inverse_rhs: got: a={tuple(a.shape)} ({a.dtype}), "
            f"b={tuple(b.shape)} ({b.dtype}) on {p}x{p} mesh; want: matching batch, rows, dtype, "
            "and rhs columns divisible by p.")
    return p, small, panel_bytes, force_split


def _rec_tri_solve(l, b, trans: str, mesh, p: int, panel_bytes: int, *, force_split: bool = False):
    """2x2 block-cyclic recursive triangular solve ``L X = B`` (``'N'``) or ``L^H X = B`` (``'C'``)."""
    l = _take(l)
    b_owned = isinstance(b, list)
    b = _take(b)
    n = int(l.shape[-1])
    if not force_split and _is_leaf(n, l.dtype, p, panel_bytes):
        out = _gathered_x_tri_solve_program(mesh, trans, _leaf_chunk_bytes(panel_bytes))(l, b)
        if b_owned and out is not b:
            _safe_delete(b)
        return out
    h = (n // p) // 2
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    l11, l21, l22 = _split_lower_program(mesh, h)(l)
    del l
    b1, b2 = _vsplit_program(mesh, h)(b)
    if b_owned:
        _safe_delete(b)
    del b
    if trans == "N":
        l11_b, b1_b = [l11], [b1]
        del l11, b1
        x1 = _rec_tri_solve(l11_b, b1_b, "N", mesh, p, panel_bytes)
        b2_rem_b = [mm(l21, x1, c=b2, alpha=-1.0, beta=1.0)]
        l22_b = [l22]
        del l21, b2, l22
        x2 = _rec_tri_solve(l22_b, b2_rem_b, "N", mesh, p, panel_bytes)
        return _vstack_program(mesh)(x1, x2)
    l22_b, b2_b = [l22], [b2]
    del l22, b2
    x2 = _rec_tri_solve(l22_b, b2_b, "C", mesh, p, panel_bytes)
    b1_rem_b = [mm(l21, x2, transa="C", c=b1, alpha=-1.0, beta=1.0)]
    l11_b = [l11]
    del l21, b1, l11
    x1 = _rec_tri_solve(l11_b, b1_rem_b, "C", mesh, p, panel_bytes)
    return _vstack_program(mesh)(x1, x2)


def _rec_tri_solve_tree_c(l_tree, b, mesh, p: int, panel_bytes: int):
    """Solve ``L^H X = B`` from a recursive factor tree ``l_leaf`` or ``(l11_tree, u12, l22_tree)``.

    A leaf is the whole factor on every rank.  Uses ``u12 = L21^H`` directly with ``transa='N'``, eliminating both ``_join_lower_from_u_program``
    and the ``ppermute`` transpose in every backward-solve GEMM.
    """
    l_tree = _take(l_tree)
    b = _take(b)
    if not isinstance(l_tree, tuple):
        return _whole_factor_tri_solve_c_program(mesh, _leaf_chunk_bytes(panel_bytes))(l_tree, b)
    l11_tree, u12, l22_tree = l_tree
    del l_tree
    h = int(u12.shape[1]) // p
    b1, b2 = _vsplit_program(mesh, h)(b)
    del b
    l22_b, b2_b = [l22_tree], [b2]
    del l22_tree, b2
    x2 = _rec_tri_solve_tree_c(l22_b, b2_b, mesh, p, panel_bytes)
    b1_rem_b = [_rec_mm(u12, x2, mesh=mesh, panel_bytes=panel_bytes, c=b1, alpha=-1.0, beta=1.0)]
    l11_b = [l11_tree]
    del u12, b1, l11_tree
    x1 = _rec_tri_solve_tree_c(l11_b, b1_rem_b, mesh, p, panel_bytes)
    return _vstack_program(mesh)(x1, x2)


def _rec_cho_solve_fwd(a, b_cat, mesh, p: int, panel_bytes: int, *,
                       return_factor: bool, return_tree: bool = False,
                       return_logdet: bool = False, force_split: bool = False):
    """Fused 2x2 recursive Cholesky + concatenated-RHS forward TRSM ``L Y = B_cat``.

    ``b_cat`` is either ``None`` (Cholesky factor only, ``return_factor=True``) or a single
    axis-2-concatenated RHS face stack.  Returns ``L`` when ``b_cat is None``, ``(L, Y)`` when
    ``return_factor=True``, else ``Y``.  With ``return_tree=True`` (and a RHS), ``L`` is returned as a
    recursive ``(l11_tree, u12, l22_tree)`` tree (zero assembly ``ppermute``), a leaf as the whole factor on every rank.
    With ``return_logdet=True`` (requires ``b_cat is not None``), appends ``2 * sum(log(diag(L)))``
    accumulated directly from the Cholesky leaf factors with zero extra HBM.
    """
    a = _take(a)
    b_cat = _take(b_cat)
    n = int(a.shape[-1])
    if not force_split and _is_leaf(n, a.dtype, p, panel_bytes):
        chunk_bytes = _leaf_chunk_bytes(panel_bytes)
        if b_cat is None:
            return _gathered_op_program(mesh, "chol_factor", chunk_bytes)(a)
        return _gathered_x_cho_solve_fwd_program(
            mesh, 1, return_factor, chunk_bytes,
            whole_factor=return_tree, return_logdet=return_logdet)(a, b_cat)

    h = (n // p) // 2
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    if b_cat is None:
        a11, a12, a22 = _split_program(mesh, h, True)(a)
        del a
        a11_b, a12_b = [a11], [a12]
        del a11, a12
        l11, u12 = _rec_cho_solve_fwd(a11_b, a12_b, mesh, p, panel_bytes, return_factor=True)
        schur_b = [mm(u12, u12, transa="C", c=a22, alpha=-1.0, beta=1.0)]
        del a22
        l22 = _rec_cho_solve_fwd(schur_b, None, mesh, p, panel_bytes, return_factor=True)
        l_full = _join_lower_from_u_program(mesh)(l11, u12, l22)
        del l11, u12, l22
        return l_full

    h2 = (n // p) - h
    a11, rhs1, c2 = _split_concat_program(mesh, h)(a, b_cat)
    del a, b_cat
    a11_b, rhs1_b = [a11], [rhs1]
    del a11, rhs1
    res1 = _rec_cho_solve_fwd(
        a11_b, rhs1_b, mesh, p, panel_bytes,
        return_factor=return_factor, return_tree=return_tree, return_logdet=return_logdet)
    if return_factor and return_logdet:
        l11, sol1, ld1 = res1
    elif return_factor:
        l11, sol1 = res1
    elif return_logdet:
        sol1, ld1 = res1
    else:
        sol1 = res1
    del res1
    u12 = _col_slice_program(mesh, 0, h2)(sol1)
    rem2 = mm(u12, sol1, transa="C", c=c2, alpha=-1.0, beta=1.0)
    del c2
    y1 = _col_slice_program(mesh, h2, None)(sol1)
    del sol1
    if not return_factor:
        del u12
    schur, b2_rem = _hsplit_program(mesh, h2)(rem2)
    del rem2
    schur_b, b2_rem_b = [schur], [b2_rem]
    del schur, b2_rem
    res2 = _rec_cho_solve_fwd(
        schur_b, b2_rem_b, mesh, p, panel_bytes,
        return_factor=return_factor, return_tree=return_tree, return_logdet=return_logdet)
    if return_factor and return_logdet:
        l22, y2, ld2 = res2
    elif return_factor:
        l22, y2 = res2
    elif return_logdet:
        y2, ld2 = res2
    else:
        y2 = res2
    del res2
    y = _vstack_program(mesh)(y1, y2)
    del y1, y2
    if return_factor:
        if return_tree:
            return ((l11, u12, l22), y, ld1 + ld2) if return_logdet else ((l11, u12, l22), y)
        l_full = _join_lower_from_u_program(mesh)(l11, u12, l22)
        del l11, u12, l22
        return (l_full, y, ld1 + ld2) if return_logdet else (l_full, y)
    return (y, ld1 + ld2) if return_logdet else y


def _rec_cho_solve(a, b, mesh, p: int, panel_bytes: int, *,
                   return_logdet: bool = False, force_split: bool = False):
    """Fused 2x2 recursive Cholesky solve ``A X = B`` (``1.25`` GEMM, zero explicit inverses)."""
    a = _take(a)
    b = _take(b)
    n = int(a.shape[-1])
    if not force_split and _is_leaf(n, a.dtype, p, panel_bytes):
        return _gathered_x_cho_solve_program(
            mesh, _leaf_chunk_bytes(panel_bytes), return_logdet=return_logdet)(a, b)
    h = (n // p) // 2
    h2 = (n // p) - h
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    a11, rhs1, c2 = _split_concat_program(mesh, h)(a, b)
    del a, b
    a11_b, rhs1_b = [a11], [rhs1]
    del a11, rhs1
    res1 = _rec_cho_solve_fwd(
        a11_b, rhs1_b, mesh, p, panel_bytes,
        return_factor=True, return_tree=True, return_logdet=return_logdet)
    if return_logdet:
        l11_tree, sol1, ld1 = res1
    else:
        l11_tree, sol1 = res1
    del res1
    u12 = _col_slice_program(mesh, 0, h2)(sol1)
    rem2 = mm(u12, sol1, transa="C", c=c2, alpha=-1.0, beta=1.0)
    del c2
    y1 = _col_slice_program(mesh, h2, None)(sol1)
    del sol1
    schur, b2_rem = _hsplit_program(mesh, h2)(rem2)
    del rem2
    schur_b, b2_rem_b = [schur], [b2_rem]
    del schur, b2_rem
    res2 = _rec_cho_solve(
        schur_b, b2_rem_b, mesh, p, panel_bytes, return_logdet=return_logdet)
    if return_logdet:
        x2, ld2 = res2
    else:
        x2 = res2
    del res2
    y1_rem_b = [mm(u12, x2, c=y1, alpha=-1.0, beta=1.0)]
    l11_b = [l11_tree]
    del u12, y1, l11_tree
    x1 = _rec_tri_solve_tree_c(l11_b, y1_rem_b, mesh, p, panel_bytes)
    sol = _vstack_program(mesh)(x1, x2)
    return (sol, ld1 + ld2) if return_logdet else sol


def _rec_tri_inv(l, mesh, p: int, panel_bytes: int, *, force_split: bool = False):
    """2x2 recursive lower-triangular inverse ``L^-1`` (``0.25`` GEMM, ``O(eps sqrt(cond))``)."""
    l = _take(l)
    n = int(l.shape[-1])
    if not force_split and _is_leaf(n, l.dtype, p, panel_bytes):
        return _gathered_op_program(mesh, "tri_inv", _leaf_chunk_bytes(panel_bytes))(l)
    h = (n // p) // 2
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    l11, l21, l22 = _split_lower_program(mesh, h)(l)
    del l
    l11_b = [l11]
    del l11
    x11 = _rec_tri_inv(l11_b, mesh, p, panel_bytes)
    x22 = _rec_tri_inv(l22, mesh, p, panel_bytes)
    l21_x11_b = [mm(l21, x11, alpha=-1.0)]
    l22_b = [l22]
    del l21, l22
    x21 = _rec_tri_solve(l22_b, l21_x11_b, "N", mesh, p, panel_bytes)
    return _join_lower_program(mesh)(x11, x21, x22)


def _rec_hpd_check(a, mesh, p: int, panel_bytes: int, *, force_split: bool = False):
    """2x2 recursive HPD certificate (``0.25`` GEMM, exact per-batch NaN propagation)."""
    a = _take(a)
    n = int(a.shape[-1])
    if not force_split and _is_leaf(n, a.dtype, p, panel_bytes):
        return _gathered_op_program(mesh, "hpd_check", _leaf_chunk_bytes(panel_bytes))(a)
    h = (n // p) // 2
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    a11, a12, a22 = _split_program(mesh, h, True)(a)
    del a
    a11_b, a12_b = [a11], [a12]
    del a11, a12
    u12 = _rec_cho_solve_fwd(a11_b, a12_b, mesh, p, panel_bytes, return_factor=False)
    schur_b = [mm(u12, u12, transa="C", c=a22, alpha=-1.0, beta=1.0)]
    del u12, a22
    return _rec_hpd_check(schur_b, mesh, p, panel_bytes)


def _block_inverse_rec(a, mesh, p: int, hermitian: bool, panel_bytes: int, *,
                       force_split: bool = False):
    """2x2 block-cyclic recursion for Hermitian (``0.67`` GEMM) or general face stacks."""
    a = _take(a)
    n = int(a.shape[-1])
    if not force_split and _is_leaf(n, a.dtype, p, panel_bytes):
        return _gathered_op_program(
            mesh, "inv_h" if hermitian else "inv_g", _leaf_chunk_bytes(panel_bytes))(a)
    h = (n // p) // 2
    mm = partial(_rec_mm, mesh=mesh, panel_bytes=panel_bytes)
    if hermitian:
        a11, a12, a22 = _split_program(mesh, h, True)(a)
        del a
        a11_b = [a11]
        del a11
        x = _block_inverse_rec(a11_b, mesh, p, True, panel_bytes)
        y = mm(x, a12)
        schur_b = [mm(a12, y, transa="C", c=a22, alpha=-1.0, beta=1.0)]
        del a12, a22
        z = _block_inverse_rec(schur_b, mesh, p, True, panel_bytes)
        w = mm(y, z)
        x11 = mm(w, y, transb="C", c=x, beta=1.0)
        del x, y
        return _join_program(mesh, True)(x11, w, z)
    a11, a12, a21, a22 = _split_program(mesh, h, False)(a)
    del a
    a11_b = [a11]
    del a11
    x = _block_inverse_rec(a11_b, mesh, p, False, panel_bytes)
    y = mm(x, a12)
    del a12
    yl = mm(a21, x)
    schur_b = [mm(a21, y, c=a22, alpha=-1.0, beta=1.0)]
    del a21, a22
    z = _block_inverse_rec(schur_b, mesh, p, False, panel_bytes)
    w = mm(y, z)
    del y
    x11 = mm(w, yl, c=x, beta=1.0)
    del x
    wl = mm(z, yl)
    del yl
    return _join_program(mesh, False)(x11, w, wl, z)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def block_cholesky_factor(a, *, mesh, assume_hermitian: bool = False):
    """Cholesky factor ``L`` with ``L L^H = a`` for a positive definite face stack (no ``L^-1``).

    ``L`` is triangular in the 2x2 recursive block-cyclic order of :func:`block_tri_solve`.
    Non-HPD inputs cleanly NaN-poison every failed batch row.  Safe to call while tracing.
    When ``assume_hermitian=True``, skips the full-FACE ``hermitian_part`` transpose exchange.
    """
    p, small, panel_bytes, force_split = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a
    if p == 1:
        return _local_op_program(mesh, "chol_factor")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "chol_factor", _leaf_chunk_bytes(panel_bytes))(a)
    a_in = a if assume_hermitian else [hermitian_part(a, mesh=mesh)]
    l_fac = _rec_cho_solve_fwd(
        a_in, None, mesh, p, panel_bytes,
        return_factor=True, force_split=force_split)
    return _poison_nonfinite_rows_program(mesh, 1)(l_fac)


def block_tri_solve(l, b, *, mesh, trans: str = "N"):
    """Solve ``L X = B`` (``trans='N'``) or ``L^H X = B`` (``trans='C'``) for ``L`` from
    :func:`block_cholesky_factor`, :func:`block_cho_solve_fwd`, or :func:`block_cholesky`."""
    if trans not in ("N", "C"):
        raise ValueError(f"block_tri_solve: trans must be 'N' or 'C', got {trans!r}")
    p, small, panel_bytes, force_split = _check_rhs(l, b, mesh)
    if int(b.shape[0]) == 0 or int(b.shape[1]) == 0 or int(b.shape[2]) == 0:
        return b
    op = f"tri_{trans}"
    if p == 1:
        return _local_op_program(mesh, op)(l, b)
    if not (isinstance(l, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_x_tri_solve_program(mesh, trans, _leaf_chunk_bytes(panel_bytes))(l, b)
    return _rec_tri_solve(l, b, trans, mesh, p, panel_bytes, force_split=force_split)


def block_potrs(l, b, *, mesh):
    """Solve ``L L^H X = B`` for ``L`` from :func:`block_cholesky_factor` (or :func:`block_cholesky`).

    Leaf solves gather ``L`` once (forward + backward TRSM in one program); multi-level
    recursive solves run forward ``_rec_tri_solve('N')`` then backward ``_rec_tri_solve('C')``,
    eagerly freeing the concrete intermediate ``Y``.  Safe to call while tracing.
    """
    p, small, panel_bytes, force_split = _check_rhs(l, b, mesh)
    if int(b.shape[0]) == 0 or int(b.shape[1]) == 0 or int(b.shape[2]) == 0:
        return b
    if p == 1:
        return _local_op_program(mesh, "potrs")(l, b)
    if not (isinstance(l, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_x_potrs_program(mesh, _leaf_chunk_bytes(panel_bytes))(l, b)
    y_box = [_rec_tri_solve(l, b, "N", mesh, p, panel_bytes, force_split=force_split)]
    try:
        x = _rec_tri_solve(l, y_box, "C", mesh, p, panel_bytes, force_split=force_split)
    finally:
        if y_box:
            _safe_delete(y_box.pop())
    return _poison_nonfinite_rows_program(mesh, 1)(x)


def block_cho_solve_fwd(a, b, *, mesh, return_factor: bool = False, assume_hermitian: bool = False):
    """Fused Cholesky + forward triangular solve ``L Y = B`` (single RHS or 2-tuple ``(B0, B1)``).

    When ``return_factor=False``, returns ``Y`` (for single ``b``) or ``(Y0, Y1)`` (for a 2-tuple
    of same-shape RHS faces).  When ``return_factor=True``, returns ``(L, Y)`` or ``(L, Y0, Y1)``
    where ``L`` matches :func:`block_tri_solve`.  Non-HPD rows are NaN-poisoned across all outputs.
    When ``assume_hermitian=True``, skips the full-FACE ``hermitian_part`` transpose exchange.
    """
    if isinstance(b, tuple):
        if len(b) != 2:
            raise ValueError(
                f"GATE block_inverse_rhs: got tuple of length {len(b)}; want single RHS array "
                "or 2-tuple (b0, b1) of same-shape RHS face stacks.")
        rhs_tuple = b
        p, small, panel_bytes, force_split = _check_rhs(a, rhs_tuple[0], mesh)
        _check_rhs(a, rhs_tuple[1], mesh)
        if rhs_tuple[0].shape != rhs_tuple[1].shape or rhs_tuple[0].dtype != rhs_tuple[1].dtype:
            raise ValueError(
                f"GATE block_inverse_rhs: 2-RHS shapes/dtypes disagree: "
                f"{tuple(rhs_tuple[0].shape)} ({rhs_tuple[0].dtype}) vs "
                f"{tuple(rhs_tuple[1].shape)} ({rhs_tuple[1].dtype}).")
    else:
        p, small, panel_bytes, force_split = _check_rhs(a, b, mesh)
        rhs_tuple = (b,)

    n_rhs = len(rhs_tuple)
    nb, n, k = int(rhs_tuple[0].shape[0]), int(rhs_tuple[0].shape[1]), int(rhs_tuple[0].shape[2])
    if nb == 0 or n == 0:
        if return_factor:
            return (a, *rhs_tuple)
        return rhs_tuple[0] if n_rhs == 1 else rhs_tuple
    if k == 0:
        if return_factor:
            return (block_cholesky_factor(a, mesh=mesh, assume_hermitian=assume_hermitian), *rhs_tuple)
        return rhs_tuple[0] if n_rhs == 1 else rhs_tuple

    if p == 1:
        op = f"cho_solve_fwd_{n_rhs}{'_f' if return_factor else ''}"
        return _local_op_program(mesh, op)(a, *rhs_tuple)
    if not (isinstance(a, jax.core.Tracer) or any(isinstance(r, jax.core.Tracer) for r in rhs_tuple)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_x_cho_solve_fwd_program(
            mesh, n_rhs, bool(return_factor), _leaf_chunk_bytes(panel_bytes))(a, *rhs_tuple)

    b_arg = rhs_tuple[0] if n_rhs == 1 else [_hcat_program(mesh)(rhs_tuple[0], rhs_tuple[1])]
    a_in = a if assume_hermitian else [hermitian_part(a, mesh=mesh)]
    res = _rec_cho_solve_fwd(
        a_in, b_arg, mesh, p, panel_bytes,
        return_factor=bool(return_factor), force_split=force_split)
    if return_factor:
        l_fac, y_cat = res
        del res
        if n_rhs == 1:
            return _poison_nonfinite_rows_program(mesh, 2)(l_fac, y_cat)
        y0, y1 = _hsplit_program(mesh, k // p)(y_cat)
        del y_cat
        return _poison_nonfinite_rows_program(mesh, 3)(l_fac, y0, y1)
    if n_rhs == 1:
        return _poison_nonfinite_rows_program(mesh, 1)(res)
    y0, y1 = _hsplit_program(mesh, k // p)(res)
    del res
    return _poison_nonfinite_rows_program(mesh, 2)(y0, y1)


def block_cho_solve(a, b, *, mesh, assume_hermitian: bool = False, return_logdet: bool = False):
    """Solve ``A X = B`` for Hermitian positive definite face stack ``A`` (``NaN`` if non-HPD).

    When ``assume_hermitian=True``, skips the full-FACE ``hermitian_part`` transpose exchange.
    When ``return_logdet=True``, returns ``(X, logdet)`` where ``logdet`` is replicated ``(b,)``
    ``2 * sum(log(diag(L)))`` extracted directly from the recursive Cholesky leaves without
    materializing ``L`` (zero extra FACE HBM, zero ``_join_lower_from_u``).
    """
    p, small, panel_bytes, force_split = _check_rhs(a, b, mesh)
    nb, n, k = int(b.shape[0]), int(b.shape[1]), int(b.shape[2])
    if nb == 0 or n == 0:
        if not return_logdet:
            return b
        real_dt = jnp.real(a).dtype
        if isinstance(a, jax.core.Tracer):
            return b, jnp.zeros((nb,), dtype=real_dt)
        from distrib_la._collectives import device_put_process_local
        import numpy as _np
        return b, device_put_process_local(
            _np.zeros((nb,), dtype=_np.dtype(real_dt)), NamedSharding(mesh, P()))
    if k == 0:
        if not return_logdet:
            return b
        low = block_cholesky_factor(a, mesh=mesh, assume_hermitian=assume_hermitian)
        return b, _diag_logdet_program(mesh)(low)
    if p == 1:
        return _local_op_program(mesh, "cho_solve_logdet" if return_logdet else "cho_solve")(a, b)
    if not (isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_x_cho_solve_program(
            mesh, _leaf_chunk_bytes(panel_bytes), return_logdet=bool(return_logdet))(a, b)
    a_in = a if assume_hermitian else [hermitian_part(a, mesh=mesh)]
    if return_logdet:
        sol, logdet = _rec_cho_solve(
            a_in, b, mesh, p, panel_bytes, return_logdet=True, force_split=force_split)
        return _poison_nonfinite_rows_program(mesh, 1)(sol), logdet
    sol = _rec_cho_solve(
        a_in, b, mesh, p, panel_bytes, return_logdet=False, force_split=force_split)
    return _poison_nonfinite_rows_program(mesh, 1)(sol)


def block_hpd_check(a, *, mesh, assume_hermitian: bool = False):
    """Return replicated ``(b,)`` bool on ``P()``: ``True`` iff each matrix in ``a`` is HPD."""
    p, small, panel_bytes, force_split = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        if isinstance(a, jax.core.Tracer):
            return jnp.ones((int(a.shape[0]),), dtype=jnp.bool_)
        from distrib_la._collectives import device_put_process_local
        import numpy as _np
        return device_put_process_local(
            _np.ones((int(a.shape[0]),), dtype=_np.bool_), NamedSharding(mesh, P()))
    if p == 1:
        return _local_op_program(mesh, "hpd_check")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "hpd_check", _leaf_chunk_bytes(panel_bytes))(a)
    a_in = a if assume_hermitian else [hermitian_part(a, mesh=mesh)]
    return _rec_hpd_check(a_in, mesh, p, panel_bytes, force_split=force_split)


def block_cholesky(a, *, mesh, assume_hermitian: bool = False) -> tuple:
    """``(L, L^-1)`` with ``L L^H = a`` for a positive definite face stack, same layout.

    ``L`` is triangular in 2x2 recursive block-cyclic order; ``L L^H = a`` and ``L^-1 L = I``
    hold to ``O(eps sqrt(cond))``.  ``NaN`` if not positive definite.
    """
    p, small, panel_bytes, force_split = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a, a
    if p == 1:
        return _local_op_program(mesh, "chol")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "chol", _leaf_chunk_bytes(panel_bytes))(a)
    a_in = a if assume_hermitian else [hermitian_part(a, mesh=mesh)]
    l_fac = _rec_cho_solve_fwd(
        a_in, None, mesh, p, panel_bytes,
        return_factor=True, force_split=force_split)
    l_inv = _rec_tri_inv(l_fac, mesh, p, panel_bytes, force_split=force_split)
    return _poison_nonfinite_rows_program(mesh, 2)(l_fac, l_inv)


def block_inverse(a, *, mesh, hermitian: bool = True, assume_hermitian: bool = False):
    """Inverse of a face stack ``(b, n, n)`` at ``P(None, 'x', 'y')``, f64 or c128, same layout.

    Needs a square mesh and ``n`` a multiple of its side.  Both ``hermitian=True`` (``0.67``
    GEMM) and ``hermitian=False`` run 2x2 block-cyclic recursion built on
    :func:`distrib_la.panel_matmul`.  Non-HPD Hermitian inputs cleanly return ``NaN``.  Safe to
    call while tracing.
    """
    p, small, panel_bytes, force_split = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a
    op = "inv_h" if hermitian else "inv_g"
    if p == 1:
        return _local_op_program(mesh, op)(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, op, _leaf_chunk_bytes(panel_bytes))(a)
    a_in = [hermitian_part(a, mesh=mesh)] if (hermitian and not assume_hermitian) else a
    inv_a = _block_inverse_rec(a_in, mesh, p, hermitian, panel_bytes, force_split=force_split)
    return _poison_nonfinite_rows_program(mesh, 1)(inv_a) if hermitian else inv_a


def complement_solve(pivoted, *, mesh):
    """``(A, 1 - A) -> A^-1 (1 - A) = A^-1 - 1`` by :func:`block_inverse`, checked as every solve is.

    For face stacks whose leading blocks are all invertible, so that no pivots are needed.  In a
    :func:`checked_program` the first program holds the products and their check alone; ``pivoted``
    (``Plan.batched`` of a ``solve_lu``) solves in the whole-chain program, which runs where the check fails.
    """
    from distrib_la._result_check import (_add_diagonal, call_site, checked, in_checked_retry, matrix_sketch,
                                          raise_if_failed, rhs_sketch, solve_errors)

    def solve(a, b):
        if in_checked_retry():
            return pivoted(a, b)
        how = dict(n=int(a.shape[-1]), dtype=a.dtype)
        sketch = (*matrix_sketch(a, mesh), *rhs_sketch(b, mesh))
        x = _add_diagonal(block_inverse(a, mesh=mesh, hermitian=False), jnp.full(a.shape[:-1], -1.0, a.dtype), mesh)
        x, status = checked("solve_lu", (lambda y: y,), lambda y: solve_errors(sketch, y, mesh), (x,),
                            mesh=mesh, final=False, **how)
        raise_if_failed(status, "solve_lu", *how.values(), call_site())
        return x
    return solve
