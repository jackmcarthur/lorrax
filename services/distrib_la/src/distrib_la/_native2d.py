"""``native2d`` — face-distributed Cholesky and partial-pivot LU in JAX.

Absorbed from LORRAX ``src/common/cholesky_2d.py`` at 96a6399.  It is a
BACKEND, not a mode of ``native``: a different algorithm with a different
memory profile, chosen by name.

What it is for
--------------
The replicated route reshards ``C_q`` from ``P(None,'x','y')`` to
``P(('x','y'),None,None)`` and pays an involuntary full rematerialization
for it.  This one works directly on the 2-D sharded matrix::

    n = 10k, P = 128     reshard route   1.6 GB/device  (may OOM)
                         2-D blocked     5   MB/device

O(J log P) communication rounds via ``psum``, √P less bandwidth than a 1-D
distribution, and ``lax.map`` over the q axis so the whole stack is ONE XLA
dispatch (~18x over a Python loop).

The tile layout is INTERNAL
---------------------------
The kernel works on 5-axis tiles ``(nq, J, J, b, b)`` at
``P(None,'x','y',None,None)``, which is not the facade's
``P(None,'x','y')``.  That mismatch used to be the caller's problem:
``isdf/core.py`` held ``dense_to_tiles`` at :3233 and ``tiles_to_dense`` at
:3241 with two ``with_sharding_constraint`` calls between them, so the
5-axis layout leaked into a physics module.  Here it lives behind
:func:`cholesky` and nothing outside this file names ``J`` or ``b``.

Marking, and the defect that made it a shared helper
----------------------------------------------------
This is the ONE kernel in distrib_la written with VMA checking ON (every
FFI wrapper passes ``check_vma=False``, which exempts its carries), so it
is the one that has to mark its loop carry.  It used to carry a private
``try: lax.pcast / except AttributeError: identity`` guard commented "jax
<= 0.8 has no VMA tracking" — and that comment was FALSE.  Tracking starts
at jax 0.7.0 and 0.7.x has no ``lax.pcast`` at all, so the except-branch
installed a NO-OP on exactly the generation that enforces the marking,
including the container the file's own docstring named.
jax is pinned to 0.9, and :func:`lxkit.mark_varying` is ``lax.pcast``.
"""
from __future__ import annotations

import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from lxkit import mark_varying

from jax import shard_map
from distrib_la.resolve import mesh_key

__all__ = ["cholesky", "block_size_for", "dense_to_tiles", "tiles_to_dense",
           "batched_distributed_solve_lu"]


_CHOL_BLOCK_MAX = 512
_CHOL_BLOCK_MIN = 64


def block_size_for(n: int, Pr: int, Pc: int) -> tuple[int, int]:
    """``(block_size, J)`` for an ``n x n`` matrix on a ``Pr x Pc`` mesh.

    The constraints are fundamental to any 2-D blocked algorithm::

        (block_size * J) >= n   with exact equality whenever a bounded divisor exists
        J % Pr == 0             tile ROWS distribute evenly on 'x'
        J % Pc == 0             tile COLS distribute evenly on 'y'

    When ``tile = n / lcm(Pr, Pc)`` exceeds :data:`_CHOL_BLOCK_MAX`, chooses the
    largest exact divisor in ``[_CHOL_BLOCK_MIN, _CHOL_BLOCK_MAX]`` so the
    streaming panel width ``N*b/sqrt(P)`` stays bounded at large ``n``.  On
    prime/rough tiles with no divisor in that range, never falls back to an
    unbounded ``(tile, lcm)`` panel: returns a balanced padded block
    ``b in [_CHOL_BLOCK_MIN, _CHOL_BLOCK_MAX]`` with ``J = ceil(tile / b) * lcm``
    (matching :func:`_cusolvermp._lu_relabeled_tile_block` safety; :func:`cholesky`
    pads the tail with identity and slices back to ``n``).
    """
    target_J = math.lcm(Pr, Pc)
    if n % target_J == 0:
        tile = n // target_J
        if tile <= _CHOL_BLOCK_MAX:
            return tile, target_J
        for b in range(_CHOL_BLOCK_MAX, _CHOL_BLOCK_MIN - 1, -1):
            if tile % b == 0:
                return b, n // b
        # Rough/prime tile > _CHOL_BLOCK_MAX: balanced padded block in [_CHOL_BLOCK_MIN, _CHOL_BLOCK_MAX].
        k = (tile + _CHOL_BLOCK_MAX - 1) // _CHOL_BLOCK_MAX
        b = (tile + k - 1) // k
        b4 = ((b + 3) // 4) * 4
        if b4 <= _CHOL_BLOCK_MAX:
            b = b4
        b = max(_CHOL_BLOCK_MIN, min(_CHOL_BLOCK_MAX, b))
        k_eff = (tile + b - 1) // b
        return b, k_eff * target_J
    for mult in range(2, 20):
        J = target_J * mult
        if n % J == 0:
            return n // J, J
    for b in range(n, 0, -1):
        if n % b == 0:
            J = n // b
            if J % Pr == 0 and J % Pc == 0:
                return b, J
    raise ValueError(
        f"native2d: no valid block size for n={n} on a {Pr}x{Pc} mesh.  n "
        f"must be divisible by lcm({Pr},{Pc})={target_J}, or by a multiple "
        f"of it.  Pad n, or use a backend with no tile decomposition.")


def dense_to_tiles(A: jax.Array, b: int) -> jax.Array:
    """``(..., n, n)`` dense → ``(..., J, J, b, b)`` lower tiles, J = n/b.

    Tiles strictly above the diagonal (i < j) are zeroed: this kernel
    reads the lower triangle only, and leaving the upper live would make a
    non-Hermitian input silently produce a plausible answer.
    """
    *batch, n, _ = A.shape
    if n % b:
        raise ValueError(f"native2d: n={n} must be divisible by b={b}")
    J = n // b
    # (..., n, n) -> (..., J, b, J, b) -> (..., J, J, b, b)
    tiles = jnp.moveaxis(A.reshape(*batch, J, b, J, b), -2, -3)
    i, j = jnp.meshgrid(jnp.arange(J), jnp.arange(J), indexing="ij")
    mask = (i >= j).reshape((1,) * len(batch) + (J, J, 1, 1))
    return jnp.where(mask, tiles, 0.0)


def tiles_to_dense(tiles: jax.Array, b: int) -> jax.Array:
    """``(..., J, J, b, b)`` → ``(..., n, n)`` dense, n = J*b.  The exact
    inverse of :func:`dense_to_tiles` on the lower triangle."""
    *batch, J, _, _, _ = tiles.shape
    return jnp.moveaxis(tiles, -3, -2).reshape(*batch, J * b, J * b)


def _chol_2d_single(mesh: Mesh, J: int, b: int):
    """The core right-looking blocked Cholesky, one matrix.

    Takes ``(J, J, b, b)`` tiles sharded ``P('x','y',None,None)`` and
    returns the factor in the same format and sharding::

        for k in range(J):
            1. POTRF: the diagonal owner factors L[k,k] = chol(A[k,k])
            2. broadcast L[k,k] via psum          (O(log P) rounds)
            3. TRSM: column-k owners set L[i>k,k] = A[i,k] @ L[k,k]^-H
            4. broadcast the panel L[:,k] via psum
            5. SYRK: everyone updates A[i,j] -= L[i,k] @ L[j,k]^H, i,j>k
    """
    Pr = int(mesh.shape["x"])
    Pc = int(mesh.shape["y"])
    if J % Pr or J % Pc:
        raise ValueError(
            f"native2d: J={J} tiles must divide by both mesh axes "
            f"({Pr},{Pc}); block_size_for() picks a J that does.")
    J_row, J_col = J // Pr, J // Pc

    @partial(shard_map, mesh=mesh,
             in_specs=P("x", "y", None, None),
             out_specs=P("x", "y", None, None))
    def _local(A_local: jax.Array) -> jax.Array:
        px = lax.axis_index("x")
        py = lax.axis_index("y")
        dtype = A_local.dtype
        my_row_start = px * J_row          # JAX uses BLOCK distribution
        my_col_start = py * J_col
        row_offsets = jnp.arange(J_row)
        col_offsets = jnp.arange(J_col)
        eye_b = jnp.eye(b, dtype=dtype)
        across = tuple((r * Pc + c, c * Pc + r) for r in range(Pr) for c in range(Pc))

        def right_solve_LH(block, L):
            """Solve X @ L^H = block for X."""
            from distrib_la.local_lu import tri_solve_local   # 2^31-byte span route (ROCM)
            return tri_solve_local(L.conj(), block.T, native=lambda l, rhs: solve_triangular(
                l, rhs, lower=True, trans="N")).T

        def body_k(A_local, k):
            diag_px = k // J_row           # who owns diagonal block (k, k)
            diag_py = k // J_col
            is_diag_owner = jnp.logical_and(px == diag_px, py == diag_py)
            is_col_k_owner = (py == diag_py)
            k_loc_row = k % J_row          # local indices, valid on owner
            k_loc_col = k % J_col

            # 1. POTRF on the diagonal owner (non-owners factor I to avoid NaNs).
            diag_in = jnp.where(is_diag_owner, A_local[k_loc_row, k_loc_col], eye_b)
            Lkk_local = jnp.linalg.cholesky(diag_in)
            A_local = jnp.where(
                is_diag_owner,
                A_local.at[k_loc_row, k_loc_col].set(Lkk_local),
                A_local)

            # 2. Broadcast Lkk via psum (tree-based, O(log P)).
            Lkk = lax.psum(  # exact-reduce: diagonal-block owner's tile, zeros elsewhere
                jnp.where(is_diag_owner, Lkk_local, jnp.zeros((b, b), dtype)),
                ("x", "y"))

            # 3. Vectorized TRSM: column-k owners update all local rows i > k in one solve.
            row_gt_k = (my_row_start + row_offsets) > k
            col_k = A_local[:, k_loc_col]
            solved_col = right_solve_LH(col_k.reshape(J_row * b, b), Lkk).reshape(J_row, b, b)
            trsm_mask = is_col_k_owner & row_gt_k[:, None, None]
            A_local = A_local.at[:, k_loc_col].set(jnp.where(trsm_mask, solved_col, col_k))

            # 4. Stream bounded panels L_row (J_row, b, b) = N*b/Pr and L_col (J_col, b, b) = N*b/Pc
            # instead of gathering the full (J, b, b) = N*b column on every rank.
            L_row_src = jnp.where(
                is_col_k_owner & row_gt_k[:, None, None],
                A_local[:, k_loc_col],
                jnp.zeros((J_row, b, b), dtype))
            L_row = lax.psum(L_row_src, "y")  # exact-reduce: column-k owner's local rows, zeros elsewhere

            if Pr == Pc:
                L_col = (L_row if Pr == 1
                         else lax.ppermute(mark_varying(L_row, "y"), ("x", "y"), perm=across))
            else:
                g = my_col_start + col_offsets
                owned = (g >= my_row_start) & (g < my_row_start + J_row)
                idx = jnp.clip(g - my_row_start, 0, J_row - 1)
                L_col_src = jnp.where(owned[:, None, None], L_row[idx],
                                      jnp.zeros((J_col, b, b), dtype))
                L_col = lax.psum(L_col_src, "x")  # exact-reduce: disjoint row owners along x

            # 5. SYRK: stream over local columns j_loc with lax.scan (unroll=1),
            # updating only active lower-triangle columns with one GEMM per column.
            L_row_2d = L_row.reshape(J_row * b, b)

            def do_syrk_col(A_cur, j_loc):
                j_glob = my_col_start + j_loc
                active_col = (j_glob > k) & ((my_row_start + J_row - 1) >= j_glob)

                def _update_col(A_in):
                    Ljk = L_col[j_loc]
                    upd = (L_row_2d @ Ljk.conj().T).reshape(J_row, b, b)
                    should = row_gt_k & ((my_row_start + row_offsets) >= j_glob)
                    col_out = jnp.where(should[:, None, None], A_in[:, j_loc] - upd, A_in[:, j_loc])
                    return A_in.at[:, j_loc].set(col_out)

                return lax.cond(active_col, _update_col, lambda A_in: A_in, A_cur), None

            A_local, _ = lax.scan(do_syrk_col, A_local, col_offsets, unroll=1)
            return A_local, None

        A_local, _ = lax.scan(body_k, A_local, jnp.arange(J), unroll=1)
        return A_local

    return _local


_KERNEL_CACHE: dict = {}


def _batched_kernel(mesh: Mesh, J: int, b: int):
    """``jit(lax.map(single))`` over the q axis — ONE XLA dispatch for the
    whole stack (~18x over a Python loop), memoized per (mesh, J, b)."""
    key = (mesh_key(mesh), J, b)
    fn = _KERNEL_CACHE.get(key)
    if fn is None:
        single = _chol_2d_single(mesh, J, b)
        fn = jax.jit(lambda stack: lax.map(single, stack))
        _KERNEL_CACHE[key] = fn
    return fn


@lru_cache(maxsize=32)
def _cholesky_pad_eye_fn(mesh: Mesh, n: int, n_pad: int, dtype_str: str):
    """Cached identity-padding kernel for face-sharded ``cholesky``."""
    del dtype_str
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    n_i, np_i = int(n), int(n_pad)
    pad = np_i - n_i

    @partial(jax.jit, out_shardings=face_sh)
    def _pad_eye(a):
        out = jnp.pad(a, ((0, 0), (0, pad), (0, pad)))
        idx = jnp.arange(n_i, np_i)
        return out.at[:, idx, idx].set(1.0)

    return _pad_eye


@lru_cache(maxsize=32)
def _cholesky_unpad_fn(mesh: Mesh, n: int, n_pad: int, dtype_str: str):
    """Cached leading ``[:, :n, :n]`` unpad kernel for face-sharded ``cholesky``."""
    del n_pad, dtype_str
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    n_i = int(n)

    @partial(jax.jit, out_shardings=face_sh)
    def _unpad(x):
        return x[:, :n_i, :n_i]

    return _unpad


def cholesky(A: jax.Array, *, mesh: Mesh,
             block_size: int | None = None) -> jax.Array:
    """Cholesky-factor every ``A[q]``; DENSE in, DENSE out.

    ``A`` is ``(nq, n, n)`` at ``P(None,'x','y')`` and the returned
    lower-triangular factor is in the same shape and sharding.  The 5-axis
    tile layout the kernel runs on exists only between these two lines.

    ``block_size`` defaults to :func:`block_size_for`; passing one is how a
    caller that has already computed a decomposition avoids recomputing it,
    not an invitation to pick a different tiling.
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"native2d cholesky: expected (nq, n, n); got {A.shape}")
    n = int(A.shape[1])
    Pr, Pc = int(mesh.shape["x"]), int(mesh.shape["y"])
    if block_size is None:
        block_size, J = block_size_for(n, Pr, Pc)
        n_pad = block_size * J
    else:
        block_size = int(block_size)
        if n % block_size:
            raise ValueError(
                f"native2d cholesky: n={n} is not divisible by "
                f"block_size={block_size}")
        J = n // block_size
        n_pad = n

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    dt_str = str(A.dtype)
    if n_pad > n:
        A_work = _cholesky_pad_eye_fn(mesh, n, n_pad, dt_str)(A)
    else:
        A_work = A

    tiles = jax.lax.with_sharding_constraint(
        dense_to_tiles(A_work, block_size),
        NamedSharding(mesh, P(None, "x", "y", None, None)))
    L_tiles = _batched_kernel(mesh, J, block_size)(tiles)
    L_dense = jax.lax.with_sharding_constraint(
        tiles_to_dense(L_tiles, block_size), face_sh)
    if n_pad > n:
        L_dense = _cholesky_unpad_fn(mesh, n, n_pad, dt_str)(L_dense)
    return L_dense


def _lu_kernel(mesh, n, nrhs, width):
    """Partial-pivot ``P A = L U`` and ``U X = L^-1 P B`` on x/y faces.

    Pivot steps exchange only two rows of the column panel. Their composed
    permutation moves at most ``2 * width`` full row pieces once per panel.
    Pivot reductions and row swaps use the x (process-column) communicator;
    the trailing updates are local GEMMs. Storage consists of local faces
    and fixed-width row/column panels, never a replicated full matrix.
    """
    key = ("solve_lu", mesh_key(mesh), n, nrhs, width)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, nc, rc = n // px, n // py, nrhs // py
    panels = -(-n // width)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, "x", "y"), P(None, "x", "y")),
             out_specs=P(None, "x", "y"), check_vma=False)
    def local(a, rhs):
        x, y = lax.axis_index("x"), lax.axis_index("y")
        rows = x * m + jnp.arange(m)
        columns = y * nc + jnp.arange(nc)
        slots = jnp.arange(width)
        is_complex = jnp.issubdtype(a.dtype, jnp.complexfloating)
        meta_cols = 1 if is_complex else 2
        # Active-slab blocking skips already-factored regions in trailing GEMMs
        # and triangular substitutions (~2.7x fewer trailing FLOPs, bounded temps).
        nr_slabs = min(8, max(1, m // 64))
        nc_slabs = min(8, max(1, nc // 64))
        rb, rem_r = divmod(m, nr_slabs)
        cb, rem_c = divmod(nc, nc_slabs)

        def column_panel(a, start):
            col = start + slots
            idx = col - y * nc
            owned = (idx >= 0) & (idx < nc) & (col < n)
            panel = jnp.take(a, jnp.clip(idx, 0, nc - 1), axis=1)
            return lax.psum(jnp.where(owned[None, :], panel, 0), "y")  # exact-reduce: disjoint col owners along y

        def row_panel(a, start):
            row = start + slots
            idx = row - x * m
            owned = (idx >= 0) & (idx < m) & (row < n)
            panel = jnp.take(a, jnp.clip(idx, 0, m - 1), axis=0)
            return lax.psum(jnp.where(owned[:, None], panel, 0), "x")  # exact-reduce: disjoint row owners along x

        def store_rows(a, values, start):
            row = start + slots
            idx = row - x * m
            idx = jnp.where((idx >= 0) & (idx < m) & (row < n), idx, m)
            return a.at[idx].set(values, mode="drop")

        def store_columns(a, values, start):
            col = start + slots
            idx = col - y * nc
            idx = jnp.where((idx >= 0) & (idx < nc) & (col < n), idx, nc)
            return a.at[:, idx].set(values, mode="drop")

        def diagonal(panel, start):
            block = row_panel(panel, start)
            valid = start + slots < n
            return jnp.where(valid[:, None] & valid[None, :], block,
                             jnp.eye(width, dtype=panel.dtype))

        def update_trailing(a, lower, upper, start):
            r0 = jnp.clip(start + width - x * m, 0, m)
            c0 = jnp.clip(start + width - y * nc, 0, nc)

            def _apply(a_in):
                if nr_slabs == 1 and nc_slabs == 1:
                    return a_in - lower @ upper
                ri0 = jnp.minimum(r0 // rb, nr_slabs)
                ci0 = jnp.minimum(c0 // cb, nc_slabs)

                def _rect(mat, r_off, r_sz, c_off, c_sz):
                    r_off = jnp.int32(r_off)
                    c_off = jnp.int32(c_off)
                    l_sl = lax.dynamic_slice_in_dim(lower, r_off, r_sz, axis=0)
                    u_sl = lax.dynamic_slice_in_dim(upper, c_off, c_sz, axis=1)
                    a_sl = lax.dynamic_slice(mat, (r_off, c_off), (r_sz, c_sz))
                    return lax.dynamic_update_slice(mat, a_sl - l_sl @ u_sl, (r_off, c_off))

                def _row_slab(ri, mat):
                    r_off = ri * rb
                    mat = lax.fori_loop(
                        ci0, nc_slabs,
                        lambda ci, cur: _rect(cur, r_off, rb, ci * cb, cb),
                        mat)
                    if rem_c > 0:
                        mat = _rect(mat, r_off, rb, nc_slabs * cb, rem_c)
                    return mat

                a_out = lax.fori_loop(ri0, nr_slabs, _row_slab, a_in)
                if rem_r > 0:
                    r_off = nr_slabs * rb
                    a_out = lax.fori_loop(
                        ci0, nc_slabs,
                        lambda ci, cur: _rect(cur, r_off, rem_r, ci * cb, cb),
                        a_out)
                    if rem_c > 0:
                        a_out = _rect(a_out, r_off, rem_r, nc_slabs * cb, rem_c)
                return a_out

            return lax.cond((r0 < m) & (c0 < nc), _apply, lambda a_in: a_in, a)

        def update_rhs(b, panel, z, start, *, backward):
            if backward:
                r1 = jnp.clip(start - x * m, 0, m)

                def _apply_bwd(b_in):
                    if nr_slabs == 1:
                        return b_in - panel @ z
                    ri_end = jnp.minimum((r1 + rb - 1) // rb, nr_slabs)

                    def _slab(ri, cur):
                        r_off = ri * rb
                        p_sl = lax.dynamic_slice_in_dim(panel, r_off, rb, axis=0)
                        b_sl = lax.dynamic_slice_in_dim(cur, r_off, rb, axis=0)
                        return lax.dynamic_update_slice_in_dim(cur, b_sl - p_sl @ z, r_off, axis=0)

                    b_out = lax.fori_loop(0, ri_end, _slab, b_in)
                    if rem_r > 0:
                        r_off = nr_slabs * rb
                        b_out = lax.cond(
                            r1 > r_off,
                            lambda cur: lax.dynamic_update_slice_in_dim(
                                cur,
                                lax.dynamic_slice_in_dim(cur, r_off, rem_r, axis=0)
                                - lax.dynamic_slice_in_dim(panel, r_off, rem_r, axis=0) @ z,
                                r_off, axis=0),
                            lambda cur: cur,
                            b_out)
                    return b_out

                return lax.cond(r1 > 0, _apply_bwd, lambda b_in: b_in, b)

            r0 = jnp.clip(start + width - x * m, 0, m)

            def _apply_fwd(b_in):
                if nr_slabs == 1:
                    return b_in - panel @ z
                ri0 = jnp.minimum(r0 // rb, nr_slabs)

                def _slab(ri, cur):
                    r_off = ri * rb
                    p_sl = lax.dynamic_slice_in_dim(panel, r_off, rb, axis=0)
                    b_sl = lax.dynamic_slice_in_dim(cur, r_off, rb, axis=0)
                    return lax.dynamic_update_slice_in_dim(cur, b_sl - p_sl @ z, r_off, axis=0)

                b_out = lax.fori_loop(ri0, nr_slabs, _slab, b_in)
                if rem_r > 0:
                    r_off = nr_slabs * rb
                    b_out = lax.dynamic_update_slice_in_dim(
                        b_out,
                        lax.dynamic_slice_in_dim(b_out, r_off, rem_r, axis=0)
                        - lax.dynamic_slice_in_dim(panel, r_off, rem_r, axis=0) @ z,
                        r_off, axis=0)
                return b_out

            return lax.cond(r0 < m, _apply_fwd, lambda b_in: b_in, b)

        def one(pair):
            a, b = pair
            buf_zero = jnp.zeros((px + 1, width + meta_cols), dtype=a.dtype)
            eye_w = jnp.eye(width, dtype=a.dtype)

            def factor_panel(i, carry):
                a, b = carry
                start = lax.optimization_barrier(i * width)
                panel = column_panel(a, start)

                def pivot_column(j, carry):
                    panel, pivots, l11 = carry
                    k = start + j

                    def pivot(carry):
                        panel, pivots, l11 = carry
                        active = rows >= k
                        magnitude = jnp.where(active, jnp.abs(panel[:, j]), -1.0)
                        local_idx = jnp.argmax(magnitude)
                        local_has = jnp.any(active)
                        local_max = jnp.where(local_has, magnitude[local_idx], -1.0)
                        local_row = jnp.where(local_has, rows[local_idx], n)
                        local_p_vec = jnp.where(local_has, panel[local_idx],
                                                jnp.zeros(width, a.dtype))
                        owns_k = (k // m == x)
                        k_loc = jnp.clip(k - x * m, 0, m - 1)
                        local_k_vec = jnp.where(owns_k, panel[k_loc],
                                                jnp.zeros(width, a.dtype))
                        # Fuse pivot-magnitude argmax, tie-broken row index, and
                        # rows (p, k) exchange into ONE packed psum over 'x'
                        # (3x fewer sequential collectives than pmax + pmin + psum).
                        if is_complex:
                            meta = lax.complex(local_max, local_row.astype(local_max.dtype))
                            p_entry = jnp.concatenate((local_p_vec, meta[None]))
                        else:
                            meta = jnp.stack((local_max, local_row.astype(local_max.dtype)))
                            p_entry = jnp.concatenate((local_p_vec, meta))
                        k_entry = jnp.pad(local_k_vec, (0, meta_cols))
                        buf = buf_zero.at[x].set(p_entry).at[px].set(k_entry)
                        gathered = lax.psum(buf, "x")  # exact-reduce: disjoint rank slots along x

                        all_mags = gathered[:px, width].real
                        all_rows = jnp.round(
                            gathered[:px, width].imag if is_complex else gathered[:px, width + 1]
                        ).astype(jnp.int32)
                        win_x = jnp.argmax(all_mags)
                        p = all_rows[win_x]
                        last = gathered[win_x, :width]
                        row_k = gathered[px, :width]

                        p_loc = jnp.clip(p - x * m, 0, m - 1)
                        owns_p = (p // m == x)
                        panel = jnp.where(owns_k, panel.at[k_loc].set(last), panel)
                        panel = jnp.where(owns_p, panel.at[p_loc].set(row_k), panel)

                        below = rows > k
                        multiplier = jnp.where(below, panel[:, j] / last[j], 0)
                        update = multiplier[:, None] * jnp.where(slots > j, last, 0)[None, :]
                        panel = panel - update
                        panel = panel.at[:, j].set(jnp.where(below, multiplier, panel[:, j]))
                        # Row k is never touched again by j' > j; accumulate l11 directly
                        # to avoid an extra diagonal() collective after the panel loop.
                        return panel, pivots.at[j].set(p), l11.at[j].set(last)

                    return lax.cond(k < n, pivot, lambda c: c, (panel, pivots, l11))

                panel, pivots, l11 = lax.fori_loop(
                    0, width, pivot_column, (panel, start + slots, eye_w))
                # Compose the panel's exact GEPP swaps before touching full
                # faces. Repeated targets retain identical origins and values.
                targets = jnp.concatenate((start + slots, pivots))

                def compose(j, origins):
                    k, p = start + j, pivots[j]
                    first, last = origins[j], origins[width + j]
                    return jnp.where(targets == k, last,
                                     jnp.where(targets == p, first, origins))

                origins = lax.fori_loop(0, width, compose, targets)
                idx = jnp.clip(origins - x * m, 0, m - 1)
                owned = (origins < n) & (origins // m == x)
                values = jnp.concatenate((a[idx], b[idx]), axis=1)
                values = lax.psum(jnp.where(owned[:, None], values, 0), "x")  # exact-reduce: disjoint row owners along x
                dest = targets - x * m
                dest = jnp.where((dest >= 0) & (dest < m) & (targets < n), dest, m)
                a = a.at[dest].set(values[:, :nc], mode="drop")
                b = b.at[dest].set(values[:, nc:], mode="drop")

                a_rows = row_panel(a, start)
                upper_raw = solve_triangular(l11, a_rows, lower=True, unit_diagonal=True)
                trailing = (columns >= start + width)[None, :]
                upper = jnp.where(trailing, upper_raw, 0)
                lower = jnp.where((rows >= start + width)[:, None], panel, 0)
                a = update_trailing(a, lower, upper, start)
                # Trailing update never touches rows [start, start + width), so
                # a_rows still holds the exact prior columns (saves a redundant row_panel).
                a = store_rows(a, jnp.where(trailing, upper, a_rows), start)
                a = store_columns(a, panel, start)
                return a, b

            a, b = lax.fori_loop(0, panels, factor_panel, (a, b))

            def substitute(i, b, *, backward):
                start = lax.optimization_barrier((panels - 1 - i if backward else i) * width)
                panel = column_panel(a, start)
                block = diagonal(panel, start)
                z = solve_triangular(block, row_panel(b, start), lower=not backward,
                                     unit_diagonal=not backward)
                live = rows < start if backward else rows >= start + width
                panel = jnp.where(live[:, None], panel, 0)
                b = update_rhs(b, panel, z, start, backward=backward)
                return store_rows(b, z, start)

            b = lax.fori_loop(0, panels, partial(substitute, backward=False), b)
            return lax.fori_loop(0, panels, partial(substitute, backward=True), b)

        return lax.map(one, (a, rhs))

    fn = jax.jit(local)
    _KERNEL_CACHE[key] = fn
    return fn


def batched_distributed_solve_lu(A, B, *, mesh, block_size=None):
    """Solve general ``A[q] X[q] = B[q]`` with global partial pivoting.

    ``A`` is ``(q,n,n)`` and ``B`` is ``(q,n,nrhs)``, both at
    ``P(None,'x','y')``; the result keeps B's shape/layout. Extents are
    producer-padded to the mesh. Inert rows must carry an identity block
    in A and zeros in B, as for the other distributed LU providers.
    Singular factors produce nonfinite results, refused by the plan's
    existing common result check. No normal equations are formed.
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if (A.ndim != 3 or B.ndim != 3 or A.shape[0] != B.shape[0]
            or A.shape[-1] != A.shape[-2] or A.shape[-1] != B.shape[-2]
            or A.dtype != B.dtype):
        raise ValueError("native2d solve_lu requires A(q,n,n), B(q,n,nrhs) of one dtype")
    if A.dtype not in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128):
        raise ValueError("native2d solve_lu requires float32/64 or complex64/128")
    n, nrhs = int(A.shape[-1]), int(B.shape[-1])
    if n < 1 or nrhs < 1 or n % px or n % py or nrhs % py:
        raise ValueError("native2d solve_lu requires positive mesh-padded n and nrhs")
    width = min(128, n, 128 if block_size is None else int(block_size))
    if width < 1:
        raise ValueError("native2d solve_lu block_size must be positive")
    face = NamedSharding(mesh, P(None, "x", "y"))
    return _lu_kernel(mesh, n, nrhs, width)(
        lax.with_sharding_constraint(A, face), lax.with_sharding_constraint(B, face))


def _potrs_kernel(mesh, n: int, nrhs: int, width: int):
    """Pure-JAX distributed Cholesky triangular solve ``L L^H X = B`` on ``P(None, 'x', 'y')``.

    Works on any 2D mesh (square or rectangular, CPU or ROCm/CUDA) with O(width * n) panel
    workspace per rank and zero matrix replication.
    """
    key = ("potrs", mesh_key(mesh), int(n), int(nrhs), int(width))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, nc, rc = n // px, n // py, nrhs // py
    panels = -(-n // width)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, "x", "y"), P(None, "x", "y")),
             out_specs=P(None, "x", "y"), check_vma=False)
    def local(L_stack, B_stack):
        x, y = lax.axis_index("x"), lax.axis_index("y")
        rows = x * m + jnp.arange(m)
        slots = jnp.arange(width)

        def column_panel(mat, start):
            col = start + slots
            idx = col - y * nc
            owned = (idx >= 0) & (idx < nc) & (col < n)
            panel = jnp.take(mat, jnp.clip(idx, 0, nc - 1), axis=1)
            return lax.psum(jnp.where(owned[None, :], panel, 0), "y")  # exact-reduce: disjoint column owners along y

        def row_panel_x(mat, start):
            row = start + slots
            idx = row - x * m
            owned = (idx >= 0) & (idx < m) & (row < n)
            panel = jnp.take(mat, jnp.clip(idx, 0, m - 1), axis=0)
            return lax.psum(jnp.where(owned[:, None], panel, 0), "x")  # exact-reduce: disjoint row owners along x

        def store_rows(mat, values, start):
            row = start + slots
            idx = row - x * m
            idx = jnp.where((idx >= 0) & (idx < m) & (row < n), idx, m)
            return mat.at[idx].set(values, mode="drop")

        def diag_block(panel, start):
            block = row_panel_x(panel, start)
            valid = start + slots < n
            return jnp.where(valid[:, None] & valid[None, :], block,
                             jnp.eye(width, dtype=panel.dtype))

        def one(pair):
            L, b = pair

            def fwd_step(i, b_cur):
                start = lax.optimization_barrier(i * width)
                panel = column_panel(L, start)
                block = diag_block(panel, start)
                z = solve_triangular(block, row_panel_x(b_cur, start), lower=True, unit_diagonal=False)
                below = (rows >= start + width)[:, None]
                b_cur = b_cur - jnp.where(below, panel, 0) @ z
                return store_rows(b_cur, z, start)

            def bwd_step(i, b_cur):
                start = lax.optimization_barrier((panels - 1 - i) * width)
                # Gather row slab L[start:start+w, :] across 'y', then slice local row range [x*m:(x+1)*m]
                # to form (L^H)[rows, start:start+w] = conj(L[start:start+w, rows])^T.
                l_row = row_panel_x(L, start)                              # (width, nc)
                l_full = lax.all_gather(l_row, "y", axis=1, tiled=True)    # (width, n)
                # Diagonal block L[start:start+w, start:start+w]
                col_idx = jnp.clip(start + slots, 0, n - 1)
                valid = start + slots < n
                block = jnp.where(valid[:, None] & valid[None, :], l_full[:, col_idx],
                                  jnp.eye(width, dtype=L.dtype))
                z = solve_triangular(block, row_panel_x(b_cur, start), lower=True,
                                     trans="C", unit_diagonal=False)
                l_for_x = lax.dynamic_slice_in_dim(l_full, x * m, m, axis=1)
                panel_uh = jnp.conj(l_for_x).T                             # (m, width)
                above = (rows < start)[:, None]
                b_cur = b_cur - jnp.where(above, panel_uh, 0) @ z
                return store_rows(b_cur, z, start)

            y_sol = lax.fori_loop(0, panels, fwd_step, b)
            return lax.fori_loop(0, panels, bwd_step, y_sol)

        return lax.map(one, (L_stack, B_stack))

    fn = jax.jit(local)
    _KERNEL_CACHE[key] = fn
    return fn


def batched_distributed_potrs(L, B, *, mesh, block_size=None):
    """Solve ``L[q] L[q]^H X[q] = B[q]`` for lower-triangular ``L`` on ``P(None, 'x', 'y')``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if (L.ndim != 3 or B.ndim != 3 or L.shape[0] != B.shape[0]
            or L.shape[-1] != L.shape[-2] or L.shape[-1] != B.shape[-2]
            or L.dtype != B.dtype):
        raise ValueError("native2d potrs requires L(q,n,n), B(q,n,nrhs) of one dtype")
    n, nrhs = int(L.shape[-1]), int(B.shape[-1])
    if n < 1 or nrhs < 1 or n % px or n % py or nrhs % py:
        raise ValueError("native2d potrs requires positive mesh-padded n and nrhs")
    width = min(128, n, 128 if block_size is None else int(block_size))
    face = NamedSharding(mesh, P(None, "x", "y"))
    return _potrs_kernel(mesh, n, nrhs, width)(
        lax.with_sharding_constraint(L, face), lax.with_sharding_constraint(B, face))
