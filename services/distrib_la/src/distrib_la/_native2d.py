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
from lxkit import mark_varying, to_transpose_partner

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
                         else to_transpose_partner(mark_varying(L_row, "y"), Pr))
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

            col_sched = lax.optimization_barrier(col_offsets)
            A_local, _ = lax.scan(do_syrk_col, A_local, col_sched, unroll=1)
            return A_local, None

        k_sched = lax.optimization_barrier(jnp.arange(J))
        A_local, _ = lax.scan(body_k, A_local, k_sched, unroll=1)
        return A_local

    return _local


_KERNEL_CACHE: dict = {}


def _batched_kernel(mesh: Mesh, J: int, b: int):
    """``cuda_lhs_jit(lax.map(single))`` over the q axis — ONE XLA dispatch for the
    whole stack (~18x over a Python loop), memoized per (mesh, J, b)."""
    key = (mesh_key(mesh), J, b)
    fn = _KERNEL_CACHE.get(key)
    if fn is None:
        from ._panel_matmul import cuda_lhs_jit
        single = _chol_2d_single(mesh, J, b)
        tile_sh = NamedSharding(mesh, P(None, "x", "y", None, None))
        fn = cuda_lhs_jit(mesh, lambda stack: lax.map(single, stack), out_shardings=tile_sh)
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
    """Tournament-pivoted blocked CALU ``P A = L U`` and ``U X = L^-1 P B`` on x/y faces.

    Replaces column-by-column GEPP collectives with communication-avoiding tournament
    pivoting (CALU): each panel runs BLAS-3/LAPACK ``jax.lax.linalg.lu`` local candidate
    selection (skipping fully factored ranks), an ``O(width^2)`` binary-tree ``ppermute``
    tournament reduction along ``'x'`` (zero ``all_gather``, ``O(log sqrt(P))`` depth),
    an exact bijective row permutation composition, ONE fused pytree ``lax.psum('x')`` swap
    across ``(a, b, panel)`` (which also yields ``a_rows``, eliminating ``row_panel``), a
    single ``jax.lax.linalg.lu`` diagonal factorization composing its local pivot ``P_loc``
    into ``(a, b)`` with explicit scale-aware singular->NaN poisoning, BLAS-3
    ``solve_triangular`` (non-conjugate ``trans='T'``) for ``L_21``, and a single full-tile
    trailing GEMM ``A_22 -= L_21 @ U_12``.  Storage consists of local faces and fixed-width
    row/column panels, never a replicated full matrix.
    """
    key = ("solve_lu", mesh_key(mesh), n, nrhs, width)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, nc = n // px, n // py
    panels = -(-n // width)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, "x", "y"), P(None, "x", "y")),
             out_specs=P(None, "x", "y"), check_vma=False)
    def local(a, rhs):
        x, y = lax.axis_index("x"), lax.axis_index("y")
        is_r0 = (x == 0) & (y == 0)
        local_idx_m = jnp.arange(m, dtype=jnp.int32)
        rows = (x * m + local_idx_m).astype(jnp.int32)
        columns = (y * nc + jnp.arange(nc, dtype=jnp.int32)).astype(jnp.int32)
        slots = jnp.arange(width, dtype=jnp.int32)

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
            del start
            # Single full-tile GEMM (lower/upper are already zeroed on factored prefix);
            # XLA fuses `a - lower @ upper` in place without carrying `a` through lax.cond
            # (Rule K-2), keeping HBM minimal and zero critical-path penalty at panel sync.
            return a - lower @ upper

        def update_rhs(b, panel, z, start, *, backward):
            del start, backward
            return b - panel @ z

        def one(pair):
            a, b = pair
            dtype = a.dtype
            eye_w = jnp.eye(width, dtype=dtype)
            zero_s = jnp.zeros((), dtype=dtype)
            nan_s = jnp.asarray(jnp.nan, dtype=dtype)
            real_dtype = jnp.abs(zero_s).dtype
            n_i32 = jnp.int32(n)
            width_i32 = jnp.int32(width)
            a_scale = jnp.max(jnp.abs(a))
            if px * py > 1:
                a_scale = lax.pmax(a_scale, ("x", "y"))
            sing_tol = jnp.asarray(
                max(16.0, min(64.0, 2.0 * math.sqrt(float(n)))) * float(jnp.finfo(real_dtype).eps),
                dtype=real_dtype,
            ) * a_scale

            def local_select(panel, start):
                r_start_loc = jnp.clip(start - x * m, jnp.int32(0), jnp.int32(m))
                n_active = jnp.int32(m) - r_start_loc

                def _do_local(p_in):
                    src_i = jnp.minimum(local_idx_m + r_start_loc, jnp.int32(m - 1))
                    is_act_row = local_idx_m < n_active
                    raw_shifted = p_in[src_i]
                    work_panel = jnp.where(
                        is_act_row[:, None] & jnp.isfinite(raw_shifted), raw_shifted, zero_s
                    )
                    _, _, perm = lax.linalg.lu(work_panel)
                    # Stably compact active indices (< n_active) ahead of padded zero rows
                    # so even an all-zero panel can never emit an inactive row index < start.
                    is_act_p = perm < n_active
                    pos_p = jnp.cumsum(is_act_p.astype(jnp.int32)) - jnp.int32(1)
                    dst_p = jnp.where(is_act_p, pos_p, width_i32)
                    sel_loc = jnp.zeros((width,), dtype=jnp.int32).at[dst_p].set(perm, mode="drop")
                    orig_loc = jnp.clip(r_start_loc + sel_loc, jnp.int32(0), jnp.int32(m - 1))
                    has_cand = (slots < n_active) & ((start + slots) < n_i32)
                    c_rows = jnp.where(has_cand, rows[orig_loc], n_i32)
                    c_vals = jnp.where(
                        has_cand[:, None], p_in[orig_loc], jnp.zeros((width, width), dtype=dtype)
                    )
                    return c_vals, c_rows

                def _empty_local(_):
                    return (
                        jnp.zeros((width, width), dtype=dtype),
                        jnp.full((width,), n_i32, dtype=jnp.int32),
                    )

                return lax.cond(n_active > jnp.int32(0), _do_local, _empty_local, panel)

            def global_select(cand_vals, cand_rows, start):
                valid_slot = (start + slots) < n_i32
                if px == 1:
                    piv = jnp.where(valid_slot, cand_rows, (start + slots).astype(jnp.int32))
                    if py > 1:
                        piv = lax.psum(
                            jnp.where(y == 0, piv, jnp.zeros((width,), dtype=jnp.int32)), "y"
                        )  # exact-reduce: rank-y0 int32 pivot broadcast
                    return piv

                m2 = 2 * width

                def _merge_pair(pair_m):
                    cv, cr, pv, pr = pair_m
                    av = jnp.concatenate((cv, pv), axis=0)
                    ar = jnp.concatenate((cr, pr), axis=0)
                    valid_c = ar < n_i32
                    n_valid_c = jnp.sum(valid_c.astype(jnp.int32))
                    c_pos = jnp.cumsum(valid_c.astype(jnp.int32)) - jnp.int32(1)
                    c_dst = jnp.where(valid_c, c_pos, jnp.int32(m2))
                    comp_rows = jnp.full((m2,), n_i32, dtype=jnp.int32).at[c_dst].set(
                        ar, mode="drop"
                    )
                    comp_vals = jnp.zeros((m2, width), dtype=dtype).at[c_dst].set(
                        av, mode="drop"
                    )
                    comp_safe = jnp.where(jnp.isfinite(comp_vals), comp_vals, zero_s)
                    _, _, perm_g = lax.linalg.lu(comp_safe)
                    is_act_g = perm_g < n_valid_c
                    pos_g = jnp.cumsum(is_act_g.astype(jnp.int32)) - jnp.int32(1)
                    dst_g = jnp.where(is_act_g, pos_g, width_i32)
                    sel_g = jnp.zeros((width,), dtype=jnp.int32).at[dst_g].set(perm_g, mode="drop")
                    out_valid = slots < n_valid_c
                    out_rows = jnp.where(out_valid, comp_rows[sel_g], n_i32)
                    out_vals = jnp.where(
                        out_valid[:, None], comp_vals[sel_g], jnp.zeros((width, width), dtype=dtype)
                    )
                    return out_vals, out_rows

                # O(width^2) binary-tree tournament along 'x' (ceil(log2(px)) ppermute steps,
                # zero all_gather, bounded memory independent of P up to P=4096).
                cur_vals, cur_rows = cand_vals, cand_rows
                for s in range((px - 1).bit_length()):
                    step = 1 << s
                    perm_x = tuple((r, (r - step) % px) for r in range(px))
                    partner_vals = lax.ppermute(cur_vals, "x", perm=perm_x)
                    partner_rows = lax.ppermute(cur_rows, "x", perm=perm_x)
                    do_merge = ((x % (2 * step)) == 0) & ((x + step) < px) & (y == 0)
                    cur_vals, cur_rows = lax.cond(
                        do_merge,
                        _merge_pair,
                        lambda p_in: (p_in[0], p_in[1]),
                        (cur_vals, cur_rows, partner_vals, partner_rows),
                    )
                piv_r0 = jnp.where(valid_slot, cur_rows, (start + slots).astype(jnp.int32))
                return lax.psum(
                    jnp.where(is_r0, piv_r0, jnp.zeros((width,), dtype=jnp.int32)),
                    ("x", "y"),
                )  # exact-reduce: rank-(0,0) int32 pivot broadcast

            def compose_tournament(pivots, start):
                # Exact bijective row permutation (targets <- origins) of length
                # 2 * width with pairwise-distinct valid targets:
                #   head [0:w_valid]:     start + j <- pivots[j]
                #   tail (T \ S <- S \ T): holes outside [start, start + w_valid)
                #                          filled by displaced rows from [start, start + w_valid).
                valid = (start + slots) < n_i32
                w_valid = jnp.minimum(width_i32, n_i32 - start)
                dst_head = jnp.where(valid, start + slots, n_i32)
                src_head = jnp.where(valid, pivots, n_i32)

                in_t_minus_s = valid & (pivots >= start + w_valid)
                in_s_minus_t = valid & ~jnp.any(
                    (pivots[None, :] == (start + slots)[:, None]) & valid[None, :],
                    axis=1,
                )
                rank_in = jnp.cumsum(in_s_minus_t.astype(jnp.int32)) - jnp.int32(1)
                rank_out = jnp.cumsum(in_t_minus_s.astype(jnp.int32)) - jnp.int32(1)

                disp_slot = jnp.where(in_s_minus_t, rank_in, width_i32)
                disp_src = jnp.full((width,), n_i32, dtype=jnp.int32).at[disp_slot].set(
                    start + slots, mode="drop"
                )

                dst_tail = jnp.where(in_t_minus_s, pivots, n_i32)
                src_tail = jnp.where(
                    in_t_minus_s,
                    disp_src[jnp.clip(rank_out, jnp.int32(0), width_i32 - jnp.int32(1))],
                    n_i32,
                )
                return (
                    jnp.concatenate((dst_head, dst_tail)),
                    jnp.concatenate((src_head, src_tail)),
                )

            def factor_panel(i, carry):
                a, b = carry
                start = lax.optimization_barrier(jnp.int32(i * width))
                panel = column_panel(a, start)

                # 1. Local tournament candidate selection + O(width^2) binary-tree reduction along 'x'.
                cand_vals, cand_rows = local_select(panel, start)

                # 2. Rank-(0,0)-agreed global tournament + exact bijective composition.
                pivots = global_select(cand_vals, cand_rows, start)
                targets, origins = compose_tournament(pivots, start)

                # 3. Fused pytree (a, b, panel) row gather in ONE psum('x') without
                #    concatenating panel onto (a, b); head rows a_vals[:width] yield a_rows.
                idx = jnp.clip(origins - x * m, 0, m - 1)
                owned = (origins < n_i32) & (origins // m == x)
                ab_part = jnp.concatenate((a[idx], b[idx]), axis=1)
                ab_vals, p_vals = lax.psum(
                    (
                        jnp.where(owned[:, None], ab_part, 0),
                        jnp.where(owned[:, None], panel[idx], 0),
                    ),
                    "x",
                )  # exact-reduce: disjoint row owners along x
                a_vals = ab_vals[:, :nc]
                b_vals = ab_vals[:, nc:]

                # 4. Single LAPACK/cuSOLVER/rocSOLVER LU of the diagonal block P_11:
                #    P_loc @ P_11 = L_11 @ U_11, composing P_loc into head rows of
                #    (a_vals, b_vals, p_vals) and preserving singular -> NaN refusal.
                valid = (start + slots) < n_i32
                w_valid = jnp.minimum(width_i32, n_i32 - start)
                lu11_init = jnp.where(valid[:, None] & valid[None, :], p_vals[:width], eye_w)

                def _factor_diag_block(mat):
                    lu_f, _, perm_f = lax.linalg.lu(mat)
                    diag_f = jnp.diagonal(lu_f)
                    # Preserve singular -> nonfinite refusal even when BLAS-3/LAPACK FMA
                    # leaves O(eps * ||A||_max) rounding residue on a rank-deficient pivot
                    # or when U_11[j, j] == 0 at the final valid column.
                    singular_f = (~jnp.isfinite(a_scale)) | jnp.any(
                        valid & ((jnp.abs(diag_f) <= sing_tol) | ~jnp.isfinite(diag_f))
                    )
                    perm_bad_f = jnp.any(valid & (perm_f >= w_valid))
                    bad_f = singular_f | perm_bad_f
                    lu_out = jnp.where(bad_f, nan_s, lu_f)
                    perm_out = jnp.where(bad_f, slots, perm_f.astype(jnp.int32))
                    return lu_out, perm_out

                if px * py == 1:
                    lu11, perm11 = _factor_diag_block(lu11_init)
                else:
                    def _r0_diag(mat):
                        lu_o, perm_o = _factor_diag_block(mat)
                        return jnp.concatenate((lu_o, perm_o.astype(dtype)[:, None]), axis=1)

                    packed_diag = lax.cond(
                        is_r0,
                        _r0_diag,
                        lambda _: jnp.zeros((width, width + 1), dtype=dtype),
                        lu11_init,
                    )
                    packed_diag = lax.psum(packed_diag, ("x", "y"))  # exact-reduce: rank-(0,0) diag LU broadcast
                    lu11 = packed_diag[:, :width]
                    perm11 = jnp.round(packed_diag[:, width].real).astype(jnp.int32)

                # Compose P_loc into head rows [start, start + w_valid) before writing
                # (a, b, panel); tail rows [width:] are displaced >= start + w_valid and untouched.
                a_head = a_vals[:width][perm11]
                b_head = b_vals[:width][perm11]
                p_head = p_vals[:width][perm11]
                a_vals = jnp.concatenate((a_head, a_vals[width:]), axis=0)
                b_vals = jnp.concatenate((b_head, b_vals[width:]), axis=0)
                p_vals = jnp.concatenate((p_head, p_vals[width:]), axis=0)

                dest = targets - x * m
                dest = jnp.where((dest >= 0) & (dest < m) & (targets < n_i32), dest, m)
                a = a.at[dest].set(a_vals, mode="drop")
                b = b.at[dest].set(b_vals, mode="drop")
                panel = panel.at[dest].set(p_vals, mode="drop")

                # 5. BLAS-3 triangular solves:
                #    L_21 @ U_11 = A_21  <=>  U_11^T @ L_21^T = A_21^T (non-conjugate trans="T")
                #    L_11 @ U_12 = P_loc @ A_12  (using a_head, zero extra collective).
                below_panel = (rows >= start + width_i32)[:, None]
                a21 = jnp.where(below_panel, panel, zero_s)
                l21 = solve_triangular(
                    lu11, a21.T, lower=False, trans="T", unit_diagonal=False
                ).T
                in_diag = (rows >= start) & (rows < start + width_i32)
                diag_idx = jnp.clip(rows - start, 0, width - 1)
                panel_out = jnp.where(
                    below_panel,
                    l21,
                    jnp.where(in_diag[:, None], lu11[diag_idx], panel),
                )

                a_rows = a_head
                upper_raw = solve_triangular(lu11, a_rows, lower=True, unit_diagonal=True)
                trailing = (columns >= start + width_i32)[None, :]
                upper = jnp.where(trailing, upper_raw, zero_s)
                lower = jnp.where(below_panel, l21, zero_s)
                a = update_trailing(a, lower, upper, start)
                # Trailing update never touches rows [start, start + width), so
                # a_rows still holds the exact prior columns (saves a redundant row_panel).
                a = store_rows(a, jnp.where(trailing, upper, a_rows), start)
                a = store_columns(a, panel_out, start)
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
    default_width = 64 if px > 8 else 128
    if block_size is None:
        width = min(default_width, n)
    else:
        bs = int(block_size)
        if bs < 1:
            raise ValueError("native2d solve_lu block_size must be positive")
        width = min(n, bs)
    face = NamedSharding(mesh, P(None, "x", "y"))
    return _lu_kernel(mesh, n, nrhs, width)(
        lax.with_sharding_constraint(A, face), lax.with_sharding_constraint(B, face))


def _potrs_kernel(mesh, n: int, nrhs: int, width: int):
    """Pure-JAX distributed Cholesky triangular solve ``L L^H X = B`` on ``P(None, 'x', 'y')``.

    Works on any 2D mesh (square or rectangular, CPU or ROCm/CUDA) with O(width * n / sqrt(P))
    panel workspace per rank and zero matrix or full-row replication (uses transpose-partner
    ``lax.ppermute`` on square meshes and bounded ``(width, n/px)`` ``lax.psum('y')`` on
    rectangular meshes).
    """
    key = ("potrs", mesh_key(mesh), int(n), int(nrhs), int(width))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, nc = n // px, n // py
    panels = -(-n // width)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, "x", "y"), P(None, "x", "y")),
             out_specs=P(None, "x", "y"), check_vma=False)
    def local(L_stack, B_stack):
        x, y = lax.axis_index("x"), lax.axis_index("y")
        rows = (x * m + jnp.arange(m, dtype=jnp.int32)).astype(jnp.int32)
        slots = jnp.arange(width, dtype=jnp.int32)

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

        def diag_block_from_row(l_row, start):
            col = start + slots
            c_idx = col - y * nc
            c_owned = (c_idx >= 0) & (c_idx < nc) & (col < n)
            block_part = jnp.take(l_row, jnp.clip(c_idx, 0, nc - 1), axis=1)
            block_raw = lax.psum(
                jnp.where(c_owned[None, :], block_part, 0), "y"
            )  # exact-reduce: disjoint column owners along y
            valid = col < n
            return jnp.where(valid[:, None] & valid[None, :], block_raw,
                             jnp.eye(width, dtype=l_row.dtype))

        def one(pair):
            L, b = pair

            def fwd_step(i, b_cur):
                start = lax.optimization_barrier(jnp.int32(i * width))
                panel = column_panel(L, start)
                block = diag_block(panel, start)
                z = solve_triangular(block, row_panel_x(b_cur, start), lower=True, unit_diagonal=False)
                below = (rows >= start + width)[:, None]
                b_cur = b_cur - jnp.where(below, panel, 0) @ z
                return store_rows(b_cur, z, start)

            def bwd_step(i, b_cur):
                start = lax.optimization_barrier(jnp.int32((panels - 1 - i) * width))
                # Row slab L[start:start+w, y*nc:(y+1)*nc], shape (width, nc) = O(width * n / sqrt(P)).
                l_row = row_panel_x(L, start)
                block = diag_block_from_row(l_row, start)
                z = solve_triangular(block, row_panel_x(b_cur, start), lower=True,
                                     trans="C", unit_diagonal=False)
                # Transport ONLY the (width, m) slice L[start:start+w, x*m:(x+1)*m] needed by
                # this rank (O(1/sqrt(P)) memory, zero full-row all_gather('y')).
                if px == py:
                    l_for_x = to_transpose_partner(l_row, px)
                else:
                    loc_c = rows - y * nc
                    owned_c = (loc_c >= 0) & (loc_c < nc)
                    l_part = jnp.where(
                        owned_c[None, :],
                        jnp.take(l_row, jnp.clip(loc_c, 0, nc - 1), axis=1),
                        0,
                    )
                    l_for_x = lax.psum(l_part, "y")  # exact-reduce: disjoint column owners along y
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
    if block_size is not None and int(block_size) < 1:
        raise ValueError(f"native2d potrs requires block_size >= 1, got {block_size}")
    default_width = 64 if px > 8 else 128
    width = min(default_width, n, default_width if block_size is None else int(block_size))
    face = NamedSharding(mesh, P(None, "x", "y"))
    return _potrs_kernel(mesh, n, nrhs, width)(
        lax.with_sharding_constraint(L, face), lax.with_sharding_constraint(B, face))
