"""bse/bse_davidson_helpers.py — initial-subspace + diagonal preconditioner
helpers tailored to the (block, nc_pad, nv_pad, nk) BSE vector layout.

These plug into ``solvers.davidson.davidson`` without that solver knowing
anything about excitons. The trial-vector layout matches the matvec from
``bse_stack_matvec.build_bse_stack_matvec``:

    X.shape   = (m, nc_pad, nv_pad, nk)         (m = batch axis)
    X.sharding = P(None, "x", "y", None)        (c on x, v on y)

The leading-energy initial subspace + (E_c − E_v) diagonal preconditioner
are the BSE analogues of plane-wave selection / QE's ``g_psi`` for DFT.

Multi-process notes
-------------------
JAX 0.5+ refuses to *fetch* (``np.asarray``) or *close over* sharded arrays
that span devices belonging to other processes. The helpers below therefore:

- ``init_bse_subspace`` selects transition seeds on owned band tiles and
  gathers only their bounded energy/index candidates. Gaussian rows are
  generated at physical shape under the same distributed layout.
- ``bse_diagonal_precond`` separates its array ``data`` from its jitted
  ``apply`` callable. Planned solvers pass that data explicitly; ``__call__``
  retains the host convenience interface for existing callers.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Callable, Optional
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from lxkit import device_put_process_local, ordered_psum
from common.collectives import single_device_mesh
from solvers.lanczos import _supported_start_block

from .bse_preconditioner import exchange_spin_weight


# ═══════════════════════════════════════════════════════════════════════
#  Initial subspace: lowest (c, v, k) transitions + random tail
# ═══════════════════════════════════════════════════════════════════════

def init_bse_subspace(
    eps_c,
    eps_v,
    n_eig: int,
    *,
    n_cond: Optional[int] = None,
    n_val: Optional[int] = None,
    n_random: int = 5,
    mesh: Optional[Mesh] = None,
    sharding: Optional[NamedSharding] = None,
    seed: int = 0,
    dtype=jnp.complex128,
) -> jax.Array:
    """Build a starting subspace of ``n_eig`` BSE trial vectors.

    Returns the trial subspace ``V`` of shape ``(n_eig, nc, nv, nk)``,
    composed of two parts:

    - The first ``n_eig − n_random`` vectors are unit vectors at the
      lowest ``(c, v, k)`` transitions sorted by ``E_c − E_v`` (ties by
      global transition index). Cheap
      and diverse; tends to span the low excitons because H_BSE's
      dominant diagonal is the energy difference.
    - The last ``n_random`` are deterministic complex Gaussian vectors
      (normalised), seeded by ``seed``. They cover spectral regions
      missed by the energy-sorted picks.

    A full logical-manifold request uses every physical unit vector instead:
    its Gram matrix is exactly the identity, with no redundant random tail.

    Parameters
    ----------
    eps_c : (nk, nc) jax array (any sharding) — nc is the PADDED extent
    eps_v : (nk, nv) jax array (any sharding) — nv is the PADDED extent
    n_eig : total subspace size returned
    n_cond, n_val : LOGICAL band counts (``data['n_cond']`` /
        ``data['n_val']``).  The returned subspace has exact-zero support
        outside the logical block, so no trial vector lives in the padded,
        decoupled subspace the loader's ``PAD_EPS_GUARD_RY`` sentinel
        parks at ~1e3 Ry.  Default None means "the arrays are unpadded",
        which is only true when ``n_*_pad == n_*``; every production
        caller should pass them.
    n_random : how many of those slots are random (default 5)
    mesh, sharding : if given, the result is shard-constrained to
        ``sharding`` (canonically P(None, "x", "y", None), the stack matvec's).
    seed : JAX RNG seed. Default 0 → reproducible across process grids.

    Returns
    -------
    V : (n_eig, nc, nv, nk) — unit-norm complex jax array, sharded if
        ``sharding`` was provided.
    """
    nk, nc = eps_c.shape
    if eps_v.shape[0] != nk:
        raise ValueError("init_bse_subspace: conduction and valence k counts differ")
    nv = eps_v.shape[1]
    nc_log = nc if n_cond is None else int(n_cond)
    nv_log = nv if n_val is None else int(n_val)
    if not (0 < nc_log <= nc and 0 < nv_log <= nv):
        raise ValueError(
            f"init_bse_subspace: logical extents (n_cond={nc_log}, "
            f"n_val={nv_log}) must be in (0, padded] = (0, {nc}] x (0, {nv}]")
    physical = nc_log * nv_log * nk
    if not 0 < n_eig <= physical:
        raise ValueError(f"init_bse_subspace: n_eig={n_eig} must be in [1, {physical}] "
                         "for the logical transition space")
    n_random = 0 if n_eig == physical else max(0, min(n_random, n_eig))
    n_pick = n_eig - n_random
    if sharding is None:
        if mesh is None:
            mesh = single_device_mesh()
        sharding = NamedSharding(mesh, P(None, 'x', 'y', None))
    mesh = sharding.mesh
    sc, sv = NamedSharding(mesh, P(None, 'x')), NamedSharding(mesh, P(None, 'y'))
    ec = device_put_process_local(eps_c, sc)
    ev = device_put_process_local(eps_v, sv)
    from lxkit import memory
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import compiled_price
    key = jnp.int64(seed)
    signature = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype,
                      sharding=x.sharding if x.committed else None)
                      for x in (ec, ev, key))
    executable = _compiled_bse_seed(signature, sharding, nc_log, nv_log,
                                    n_eig, n_random, dtype)
    stage = 'BSE initial subspace'
    price = compiled_price(compiled=executable, ranks=int(mesh.size), face=True, source=stage)
    device_budget_bytes()
    memory.book(price, stage=stage)
    memory.admit(stage, price, memory.room(bucketed=False))
    return executable(ec, ev, key)


@lru_cache(maxsize=16)
def _compiled_bse_seed(signature, sharding, nc_log, nv_log, n_eig, n_random, dtype):
    """AOT once per abstract geometry; no energy tables or seed values retained."""
    return _bse_seed_program.lower(*signature, sharding=sharding,
        nc_log=nc_log, nv_log=nv_log, n_eig=n_eig, n_random=n_random, dtype=dtype).compile()


@partial(jax.jit, static_argnames=('sharding', 'nc_log', 'nv_log', 'n_eig', 'n_random', 'dtype'))
def _bse_seed_program(ec, ev, seed, *, sharding, nc_log, nv_log, n_eig, n_random, dtype):
    """Lowest-transition unit rows and physical Gaussians on band faces.

    Only score/index candidates, at most ``P * n_pick`` entries, are gathered.
    The whole seed and the transition energy field remain distributed.
    """
    n_pick = n_eig - n_random
    mesh = sharding.mesh
    sh = NamedSharding(mesh, P(None, 'x', 'y', None))

    @partial(jax.shard_map, mesh=mesh, in_specs=(P(None, 'x'), P(None, 'y')),
             out_specs=P(None, 'x', 'y', None), check_vma=False)
    def unit_rows(ec, ev):
        nk, lc = ec.shape
        lv = ev.shape[1]
        physical = nk*nc_log*nv_log
        c = jnp.arange(lc, dtype=jnp.int64) + jax.lax.axis_index('x')*lc
        v = jnp.arange(lv, dtype=jnp.int64) + jax.lax.axis_index('y')*lv
        k = jnp.arange(nk, dtype=jnp.int64)
        indices = ((k[:, None, None]*nc_log+c[None, :, None])*nv_log
                   + v[None, None, :])
        live = (c[None, :, None] < nc_log) & (v[None, None, :] < nv_log)
        if n_pick == physical:
            # The complete physical basis needs no ordering or random tail.
            picks = jnp.arange(physical, dtype=jnp.int64)
        elif n_pick:
            energy = ec[:, :, None]-ev[:, None, :]
            scores = jnp.where(live & jnp.isfinite(energy),
                               energy, jnp.inf).reshape(-1)
            ids = jnp.where(live, indices, physical).reshape(-1)
            scores, ids = jax.lax.sort((scores, ids), num_keys=2)
            keep = min(n_pick, scores.size)
            scores = jax.lax.all_gather(scores[:keep], ('x', 'y')).reshape(-1)
            ids = jax.lax.all_gather(ids[:keep], ('x', 'y')).reshape(-1)
            _, picks = jax.lax.sort((scores, ids), num_keys=2)
            picks = picks[:n_pick]
        else:
            picks = jnp.empty((0,), dtype=jnp.int64)
        return ((indices[None] == picks[:, None, None, None]) & live[None]
                ).transpose(0, 2, 3, 1).astype(dtype)

    starts = unit_rows(ec, ev)
    if n_random:
        nk, nc = ec.shape
        nv = ev.shape[1]
        shape = (nc, nv, nk)
        random, _ = _supported_start_block(
            nc*nv*nk, n_random, seed, None, vector_shape=shape,
            support_shape=(nc_log, nv_log, nk),
            constrain=lambda x: jax.lax.with_sharding_constraint(x, sh))
        random = random.T.reshape(n_random, *shape)
        norms = jnp.sqrt(jnp.sum(jnp.abs(random)**2, axis=(1, 2, 3), keepdims=True))
        random /= jnp.maximum(norms, 1e-30)
        starts = jnp.concatenate((starts, random.astype(dtype)), axis=0)
    return jax.lax.with_sharding_constraint(starts, sharding)


# ═══════════════════════════════════════════════════════════════════════
#  The EXACT transition-space diagonal of H_BSE
# ═══════════════════════════════════════════════════════════════════════

#: The transition-space dimension at or above which ``davidson_precond auto``
#: turns the exact assembled diagonal on.
#:
#: THIS NUMBER IS A PLACEHOLDER, NOT A MEASUREMENT.  What is measured, and only
#: on the 1024-dimension record deck, is that the exact diagonal is correct, is
#: physics-neutral, costs one dispatch to apply, and saves no iterations there
#: (``DAVIDSON_COMPETITIVE.md`` §14, ``PRECOND_BUILD_FREE.md``).  The reason to
#: expect it to pay at large ``bse_dim`` is that the build is a fixed one-off
#: whose cost grows like the ISDF rank while a matvec grows with the whole
#: problem, so any iteration it saves is worth more as the deck grows.  Nobody
#: has yet run a deck large enough to see that happen.  Until someone does, the
#: value below is a guess placed an order of magnitude above the largest deck we
#: have measured, and the run that would replace it with a number is written out
#: in PRECOND_BUILD_FREE.md under "what would settle it".
EXACT_PRECOND_AUTO_MIN_DIM = 100_000


def resolve_precond_route(route: str, bse_dim: int) -> str:
    """Turn ``bare`` / ``exact`` / ``auto`` into ``bare`` or ``exact``.

    ``auto`` picks the exact diagonal at or above
    :data:`EXACT_PRECOND_AUTO_MIN_DIM` and the bare transition energy below it.
    Anything else is returned unchanged, so the two explicit routes always mean
    exactly what they say.
    """
    if route != "auto":
        return route
    return "exact" if int(bse_dim) >= EXACT_PRECOND_AUTO_MIN_DIM else "bare"


# ── the build kernel, at MODULE scope ─────────────────────────────────
# This used to be an ``@jax.jit`` defined inside ``build_bse_exact_diagonal``.
# A jit wrapper created in a function body is a NEW object every call, so its
# trace / lower / compile-cache-probe cache is new every call too: the "build"
# re-constructed its XLA program on every call.  Measured on the record deck at
# P=4, that re-construction is ~26 ms per call and the program it rebuilds runs
# in 1.26 ms — arithmetic and both cross-rank reductions included.  The
# reductions are two tupled reduce-scatters carrying 4.7 MiB, so they were never
# the cost either.  The body below was character-identical to the old one when
# the jit moved; the FEAST consolidation then restructured it to carry two static
# routes, and the REAL route's output is still bit-identical to what shipped
# before either change (np.array_equal on the record deck, measured when the
# jit moved; no test of it is in the tree).
# TWO STATIC KNOBS, AND WHY EACH EXISTS.  This kernel is now the ONE
# ``diag(H_BSE)`` in the tree: ``bse_gmres.build_preconditioner_diagonal_sharded``
# used to assemble the same object independently, and the two differed in exactly
# two ways that are behaviour, not style (PRECOND_BUILD_FREE.md §7.1).  Both are
# static, so each route traces its own program and neither can perturb the other.
#
# ``complex_out``.  Davidson divides a real residual by ``diag − lambda`` and takes
# ``real()``; the shifted GMRES solves (the former FEAST route among them) divide
# by ``z − diag`` at a COMPLEX shift and want the operator's antihermitian residue
# kept.  On the record deck that residue is
# ``max|Im| = 1.13e-14 Ry = 1.5e-13 eV`` against a 0.62 Ry signal — negligible in
# size, but it is the solve's to keep or drop, not this function's, so the flag
# carries it rather than deciding it.
#
# ``W_q0=None``.  The RPA density-response route solves with
# ``include_W=False``, where the direct term is absent rather than zero-valued.
# Passing ``None`` drops the term at TRACE time, so those routes compile a program
# with no W contraction in it at all instead of multiplying by a zero tile.
_EXACT_DIAG_TILE_BYTES = 128 << 20


def _exchange_diagonal_face(M, V_q0, mesh):
    """2D face-sharded ``V_x[c,v,k] = sum_{M,N} M[k,c,v,M] V_q0[M,N] conj(M[k,c,v,N])``.

    Keeps ``M`` at ``P(None, 'x', 'y', None)`` and ``V_q0`` strictly at
    ``P('x', 'y')`` via a ``px x py`` systolic ``ppermute`` ring so ``V_q0``
    (``O(N_mu^2)``) is never replicated on any rank. Tiles flattened
    ``(k, c_loc, v_loc)`` transitions to <= 128 MiB per working slice so
    exact_diag adds < 0.5 GB transient even for huge ``M``.
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    perm_x = tuple((i, (i + 1) % px) for i in range(px))
    perm_y = tuple((i, (i + 1) % py) for i in range(py))

    def _local(M_loc, V_loc):
        mx, my = int(V_loc.shape[0]), int(V_loc.shape[1])
        nk_loc, nc_loc, nv_loc, n_mu = (int(s) for s in M_loc.shape)
        n_tr = nk_loc * nc_loc * nv_loc
        acc_dtype = jnp.result_type(M_loc.dtype, V_loc.dtype)
        elem_bytes = int(jnp.dtype(acc_dtype).itemsize)
        chunk_size = max(1, min(n_tr, _EXACT_DIAG_TILE_BYTES // max(1, elem_bytes * max(mx, my, 1))))
        n_chunks = (n_tr + chunk_size - 1) // chunk_size
        M_flat = M_loc.reshape(n_tr, n_mu)
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        acc0 = jnp.zeros((n_tr,), dtype=acc_dtype)

        def _y_step(carry_y, sy):
            v_cur, acc_y = carry_y
            by = (ry - sy) % py
            zero = jnp.int32(0)

            def _x_step(carry_x, sx):
                v_x, acc_x = carry_x
                bx = (rx - sx) % px
                if n_chunks == 1:
                    m_left = jax.lax.dynamic_slice(M_flat, (zero, bx * jnp.int32(mx)), (n_tr, mx))
                    m_right = jax.lax.dynamic_slice(M_flat, (zero, by * jnp.int32(my)), (n_tr, my))
                    s_tile = m_left @ v_x
                    acc_x = acc_x + jnp.sum(s_tile * jnp.conj(m_right), axis=1)
                else:
                    def _chunk_step(acc_c, c_idx):
                        t0 = jnp.minimum(c_idx * jnp.int32(chunk_size), jnp.int32(n_tr - chunk_size))
                        keep = jnp.arange(chunk_size, dtype=jnp.int32) >= (c_idx * jnp.int32(chunk_size) - t0)
                        m_left = jax.lax.dynamic_slice(M_flat, (t0, bx * jnp.int32(mx)), (chunk_size, mx))
                        m_right = jax.lax.dynamic_slice(M_flat, (t0, by * jnp.int32(my)), (chunk_size, my))
                        s_tile = m_left @ v_x
                        contrib = jnp.sum(s_tile * jnp.conj(m_right), axis=1)
                        contrib = jnp.where(keep, contrib, jnp.zeros((), dtype=acc_dtype))
                        prev = jax.lax.dynamic_slice_in_dim(acc_c, t0, chunk_size, axis=0)
                        return jax.lax.dynamic_update_slice_in_dim(acc_c, prev + contrib, t0, axis=0), None

                    acc_x, _ = jax.lax.scan(
                        _chunk_step, acc_x, jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
                if px > 1:
                    v_x = jax.lax.ppermute(v_x, "x", perm_x)
                return (v_x, acc_x), None

            (v_cur, acc_y), _ = jax.lax.scan(
                _x_step, (v_cur, acc_y), jnp.arange(px, dtype=jnp.int32), unroll=1)
            if py > 1:
                v_cur = jax.lax.ppermute(v_cur, "y", perm_y)
            return (v_cur, acc_y), None

        (_, acc_final), _ = jax.lax.scan(
            _y_step, (V_loc, acc0), jnp.arange(py, dtype=jnp.int32), unroll=1)
        return acc_final.reshape(nk_loc, nc_loc, nv_loc).transpose(1, 2, 0)

    return shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y", None), P("x", "y")),
        out_specs=P("x", "y", None),
        check_vma=False,
    )(M, V_q0)


def _exchange_diagonal_face_factorized(psi_c_Y_cX, psi_v_X_vY, V_q0, mesh):
    """Factorized 2D face-sharded ``V_x[c,v,k]`` without materializing ``M``.

    On square meshes (``px == py``), every ring step moves ONLY single ``mx``/``my``
    μ-blocks via 1-block ``ordered_psum`` + ``ppermute`` (zero full-``N_mu``
    ``all_gather``, zero ``O(sqrt(P))`` buffer) while keeping ``m_left``,
    ``m_right_conj``, and ``s_tile`` each ``<= 128 MiB/rank``.

    Loop nesting chooses the minimum-communication order automatically:
    - When ``n_kb == 1``: hoists the larger band-side broadcast (``pc_bx`` out of
      ``sy`` when ``nc_loc >= nv_loc``, else ``pv_by`` out of ``sx``).
    - When ``n_kb > 1``: puts the ``V_loc`` ring outside ``k`` ONLY when the
      ``V_loc`` ring volume exceeds the ``k``-comm volume; otherwise iterates
      ``k``-chunks on the outside and reuses the single-block hoisted square ring
      (preventing ``O(P)`` communication storms on large-``nk`` decks).
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    perm_x = tuple((i, (i + 1) % px) for i in range(px))
    perm_y = tuple((i, (i + 1) % py) for i in range(py))

    def _local(pc_loc, pv_loc, V_loc):
        mx, my = int(V_loc.shape[0]), int(V_loc.shape[1])
        nk_loc, nc_loc, ns = int(pc_loc.shape[0]), int(pc_loc.shape[1]), int(pc_loc.shape[2])
        nv_loc = int(pv_loc.shape[1])
        n_mu_tot = mx * px
        acc_dtype = jnp.result_type(pc_loc.dtype, pv_loc.dtype, V_loc.dtype)
        elem_bytes = int(jnp.dtype(acc_dtype).itemsize)

        max_tr = max(1, _EXACT_DIAG_TILE_BYTES // max(1, elem_bytes * max(mx, my, 1)))
        if nc_loc * nv_loc <= max_tr:
            c_blk, v_blk = nc_loc, nv_loc
        else:
            v_blk = min(nv_loc, max(1, math.isqrt(max_tr)))
            c_blk = max(1, min(nc_loc, max_tr // v_blk))
            v_blk = max(1, min(nv_loc, max_tr // c_blk))
        n_cb = (nc_loc + c_blk - 1) // c_blk
        n_vb = (nv_loc + v_blk - 1) // v_blk
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        acc0 = jnp.zeros((nc_loc, nv_loc, nk_loc), dtype=acc_dtype)
        zero = jnp.int32(0)

        def _accum_block_tiles(acc_in, v_x, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_len):
            n_steps = k_len * n_cb * n_vb

            def _tile_step(acc_t, step_idx):
                k_local = step_idx // jnp.int32(n_cb * n_vb)
                rem = step_idx % jnp.int32(n_cb * n_vb)
                cb_i = rem // jnp.int32(n_vb)
                vb_i = rem % jnp.int32(n_vb)
                c0 = jnp.minimum(cb_i * jnp.int32(c_blk), jnp.int32(nc_loc - c_blk))
                v0 = jnp.minimum(vb_i * jnp.int32(v_blk), jnp.int32(nv_loc - v_blk))
                keep_c = jnp.arange(c_blk, dtype=jnp.int32) >= (cb_i * jnp.int32(c_blk) - c0)
                keep_v = jnp.arange(v_blk, dtype=jnp.int32) >= (vb_i * jnp.int32(v_blk) - v0)
                keep_cvk = (keep_c[:, None] & keep_v[None, :]) & keep_k[k_local]
                pc_kx = jax.lax.dynamic_slice(pc_bx, (k_local, c0, zero, zero), (1, c_blk, ns, mx))[0]
                pv_kx = jax.lax.dynamic_slice(pv_bx, (k_local, v0, zero, zero), (1, v_blk, ns, mx))[0]
                pc_ky = jax.lax.dynamic_slice(pc_by, (k_local, c0, zero, zero), (1, c_blk, ns, my))[0]
                pv_ky = jax.lax.dynamic_slice(pv_by, (k_local, v0, zero, zero), (1, v_blk, ns, my))[0]
                m_left = jnp.einsum("csM,vsM->cvM", jnp.conj(pc_kx), pv_kx).reshape(c_blk * v_blk, mx)
                m_right_conj = jnp.einsum("csN,vsN->cvN", pc_ky, jnp.conj(pv_ky)).reshape(c_blk * v_blk, my)
                s_tile = m_left @ v_x
                contrib = jnp.sum(s_tile * m_right_conj, axis=1).reshape(c_blk, v_blk)
                contrib = jnp.where(keep_cvk, contrib, jnp.zeros((), dtype=acc_dtype))
                k_g = k0 + k_local
                prev = jax.lax.dynamic_slice(acc_t, (c0, v0, k_g), (c_blk, v_blk, 1))
                return jax.lax.dynamic_update_slice(
                    acc_t, prev + contrib[:, :, None], (c0, v0, k_g)), None

            acc_out, _ = jax.lax.scan(
                _tile_step, acc_in, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)
            return acc_out

        def _run_sq_ring(acc_in, pc_sl, pv_sl, k0, keep_k, k_len):
            """1-block square systolic ring hoisting the larger band-side broadcast."""
            zero_pc = jnp.zeros_like(pc_sl)
            zero_pv = jnp.zeros_like(pv_sl)
            if nc_loc >= nv_loc:
                # Outer sx hoists pc_bx (larger nc_loc) out of sy (px psums instead of P).
                def _x_step_outer(carry_x, sx):
                    v_cur, pv_bx, acc_x = carry_x
                    bx = (rx - sx) % px
                    pc_bx = (
                        ordered_psum(jnp.where(ry == bx, pc_sl, zero_pc), "y")
                        if py > 1 else pc_sl
                    )

                    def _y_step_inner(carry_y, sy):
                        v_y, pc_by, acc_y = carry_y
                        by = (ry - sy) % py
                        pv_by = (
                            ordered_psum(jnp.where(rx == by, pv_sl, zero_pv), "x")
                            if px > 1 else pv_sl
                        )
                        acc_y = _accum_block_tiles(
                            acc_y, v_y, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_len)
                        if py > 1:
                            v_y = jax.lax.ppermute(v_y, "y", perm_y)
                            pc_by = jax.lax.ppermute(pc_by, "y", perm_y)
                        return (v_y, pc_by, acc_y), None

                    (v_cur, _, acc_x), _ = jax.lax.scan(
                        _y_step_inner, (v_cur, pc_sl, acc_x),
                        jnp.arange(py, dtype=jnp.int32), unroll=1,
                    )
                    if px > 1:
                        v_cur = jax.lax.ppermute(v_cur, "x", perm_x)
                        pv_bx = jax.lax.ppermute(pv_bx, "x", perm_x)
                    return (v_cur, pv_bx, acc_x), None

                (_, _, acc_out), _ = jax.lax.scan(
                    _x_step_outer, (V_loc, pv_sl, acc_in),
                    jnp.arange(px, dtype=jnp.int32), unroll=1,
                )
                return acc_out

            # nv_loc > nc_loc: outer sy hoists pv_by out of sx (py psums instead of P).
            def _y_step_outer(carry_y, sy):
                v_cur, pc_by, acc_y = carry_y
                by = (ry - sy) % py
                pv_by = (
                    ordered_psum(jnp.where(rx == by, pv_sl, zero_pv), "x")
                    if px > 1 else pv_sl
                )

                def _x_step_inner(carry_x, sx):
                    v_x, pv_bx, acc_x = carry_x
                    bx = (rx - sx) % px
                    pc_bx = (
                        ordered_psum(jnp.where(ry == bx, pc_sl, zero_pc), "y")
                        if py > 1 else pc_sl
                    )
                    acc_x = _accum_block_tiles(
                        acc_x, v_x, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_len)
                    if px > 1:
                        v_x = jax.lax.ppermute(v_x, "x", perm_x)
                        pv_bx = jax.lax.ppermute(pv_bx, "x", perm_x)
                    return (v_x, pv_bx, acc_x), None

                (v_cur, _, acc_y), _ = jax.lax.scan(
                    _x_step_inner, (v_cur, pv_sl, acc_y),
                    jnp.arange(px, dtype=jnp.int32), unroll=1,
                )
                if py > 1:
                    v_cur = jax.lax.ppermute(v_cur, "y", perm_y)
                    pc_by = jax.lax.ppermute(pc_by, "y", perm_y)
                return (v_cur, pc_by, acc_y), None

            (_, _, acc_out), _ = jax.lax.scan(
                _y_step_outer, (V_loc, pc_sl, acc_in),
                jnp.arange(py, dtype=jnp.int32), unroll=1,
            )
            return acc_out

        v_ring_bytes = px * py * mx * my * elem_bytes

        if px == py:
            per_k_block = max(1, (nc_loc + nv_loc) * ns * mx * elem_bytes)
            k_blk = max(1, min(nk_loc, int((2 * _EXACT_DIAG_TILE_BYTES) // per_k_block)))
            n_kb = (nk_loc + k_blk - 1) // k_blk

            if n_kb == 1:
                all_k = jnp.ones((nk_loc,), dtype=jnp.bool_)
                return _run_sq_ring(acc0, pc_loc, pv_loc, zero, all_k, nk_loc)

            # Volume trade-off when n_kb > 1:
            # - k-outer repeats V_loc ring n_kb times: extra V volume = (n_kb - 1) * v_ring_bytes.
            # - V-outer runs V_loc ring ONCE, but runs 1-block ordered_psum inside _k_step_sq
            #   for every (sx, sy) without hoisting: k-comm volume = px * py * nk_loc * per_k_block.
            v_extra_bytes = (n_kb - 1) * v_ring_bytes
            k_comm_bytes = px * py * nk_loc * per_k_block
            if v_extra_bytes <= k_comm_bytes:
                def _k_outer_sq(acc_k, kb_i):
                    k0 = jnp.minimum(kb_i * jnp.int32(k_blk), jnp.int32(nk_loc - k_blk))
                    keep_k = jnp.arange(k_blk, dtype=jnp.int32) >= (kb_i * jnp.int32(k_blk) - k0)
                    pc_sl = jax.lax.dynamic_slice_in_dim(pc_loc, k0, k_blk, axis=0)
                    pv_sl = jax.lax.dynamic_slice_in_dim(pv_loc, k0, k_blk, axis=0)
                    return _run_sq_ring(acc_k, pc_sl, pv_sl, k0, keep_k, k_blk), None

                acc_final, _ = jax.lax.scan(
                    _k_outer_sq, acc0, jnp.arange(n_kb, dtype=jnp.int32), unroll=1)
                return acc_final

            # Huge V_loc vs small k-comm: iterate global block coordinates (by, bx) so
            # V_loc broadcasts once per (by, bx) and every 1-block ordered_psum selects
            # exactly one owner along its axis (zero all_gather, zero O(sqrt(P)) buffer).
            zero_v = jnp.zeros_like(V_loc)

            def _by_step_sq_k(acc_y, by):
                v_col = (
                    ordered_psum(jnp.where(ry == by, V_loc, zero_v), "y")
                    if py > 1 else V_loc
                )

                def _bx_step_sq_k(acc_x, bx):
                    v_blk = (
                        ordered_psum(jnp.where(rx == bx, v_col, zero_v), "x")
                        if px > 1 else v_col
                    )

                    def _k_step_sq(acc_k, kb_i):
                        k0 = jnp.minimum(kb_i * jnp.int32(k_blk), jnp.int32(nk_loc - k_blk))
                        keep_k = jnp.arange(k_blk, dtype=jnp.int32) >= (kb_i * jnp.int32(k_blk) - k0)
                        pc_sl = jax.lax.dynamic_slice_in_dim(pc_loc, k0, k_blk, axis=0)
                        pv_sl = jax.lax.dynamic_slice_in_dim(pv_loc, k0, k_blk, axis=0)
                        zero_pc_sl = jnp.zeros_like(pc_sl)
                        zero_pv_sl = jnp.zeros_like(pv_sl)
                        if py > 1:
                            pc_bx = ordered_psum(jnp.where(ry == bx, pc_sl, zero_pc_sl), "y")
                            pc_by = ordered_psum(jnp.where(ry == by, pc_sl, zero_pc_sl), "y")
                        else:
                            pc_bx = pc_by = pc_sl
                        if px > 1:
                            pv_bx = ordered_psum(jnp.where(rx == bx, pv_sl, zero_pv_sl), "x")
                            pv_by = ordered_psum(jnp.where(rx == by, pv_sl, zero_pv_sl), "x")
                        else:
                            pv_bx = pv_by = pv_sl
                        acc_k = _accum_block_tiles(
                            acc_k, v_blk, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_blk)
                        return acc_k, None

                    acc_x, _ = jax.lax.scan(
                        _k_step_sq, acc_x, jnp.arange(n_kb, dtype=jnp.int32), unroll=1)
                    return acc_x, None

                acc_y, _ = jax.lax.scan(
                    _bx_step_sq_k, acc_y, jnp.arange(px, dtype=jnp.int32), unroll=1)
                return acc_y, None

            acc_final, _ = jax.lax.scan(
                _by_step_sq_k, acc0, jnp.arange(py, dtype=jnp.int32), unroll=1)
            return acc_final

        # Non-square fallback: only put V_loc ring outside k when V_loc ring extra volume
        # exceeds the P-fold k-gather volume; otherwise gather once per k_blk outside (sy, sx).
        per_k_gather = max(1, (nc_loc + nv_loc) * ns * n_mu_tot * elem_bytes)
        k_blk = max(1, min(nk_loc, int((2 * _EXACT_DIAG_TILE_BYTES) // per_k_gather)))
        n_kb = (nk_loc + k_blk - 1) // k_blk
        v_extra_rect = (n_kb - 1) * v_ring_bytes
        k_gather_rect = max(0, px * py - 1) * nk_loc * per_k_gather

        if v_extra_rect <= k_gather_rect:
            def _k_outer_rect(acc_k, kb_i):
                k0 = jnp.minimum(kb_i * jnp.int32(k_blk), jnp.int32(nk_loc - k_blk))
                keep_k = jnp.arange(k_blk, dtype=jnp.int32) >= (kb_i * jnp.int32(k_blk) - k0)
                pc_sl = jax.lax.dynamic_slice_in_dim(pc_loc, k0, k_blk, axis=0)
                pv_sl = jax.lax.dynamic_slice_in_dim(pv_loc, k0, k_blk, axis=0)
                if py > 1:
                    pc_t = jnp.transpose(pc_sl, (3, 0, 1, 2))
                    pc_full = jnp.transpose(
                        jax.lax.all_gather(pc_t, "y", axis=0, tiled=True), (1, 2, 3, 0),
                    )
                else:
                    pc_full = pc_sl
                if px > 1:
                    pv_t = jnp.transpose(pv_sl, (3, 0, 1, 2))
                    pv_full = jnp.transpose(
                        jax.lax.all_gather(pv_t, "x", axis=0, tiled=True), (1, 2, 3, 0),
                    )
                else:
                    pv_full = pv_sl

                def _y_step_r(carry_y, sy):
                    v_cur, acc_y = carry_y
                    by = (ry - sy) % py
                    by_m = by * jnp.int32(my)
                    pc_by = jax.lax.dynamic_slice_in_dim(pc_full, by_m, my, axis=3)
                    pv_by = jax.lax.dynamic_slice_in_dim(pv_full, by_m, my, axis=3)

                    def _x_step_r(carry_x, sx):
                        v_x, acc_x = carry_x
                        bx = (rx - sx) % px
                        bx_m = bx * jnp.int32(mx)
                        pc_bx = jax.lax.dynamic_slice_in_dim(pc_full, bx_m, mx, axis=3)
                        pv_bx = jax.lax.dynamic_slice_in_dim(pv_full, bx_m, mx, axis=3)
                        acc_x = _accum_block_tiles(
                            acc_x, v_x, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_blk)
                        if px > 1:
                            v_x = jax.lax.ppermute(v_x, "x", perm_x)
                        return (v_x, acc_x), None

                    (v_cur, acc_y), _ = jax.lax.scan(
                        _x_step_r, (v_cur, acc_y), jnp.arange(px, dtype=jnp.int32), unroll=1)
                    if py > 1:
                        v_cur = jax.lax.ppermute(v_cur, "y", perm_y)
                    return (v_cur, acc_y), None

                (_, acc_k), _ = jax.lax.scan(
                    _y_step_r, (V_loc, acc_k), jnp.arange(py, dtype=jnp.int32), unroll=1)
                return acc_k, None

            acc_final, _ = jax.lax.scan(
                _k_outer_rect, acc0, jnp.arange(n_kb, dtype=jnp.int32), unroll=1)
            return acc_final

        def _y_step_rect(carry_y, sy):
            v_cur, acc_y = carry_y
            by = (ry - sy) % py
            by_m = by * jnp.int32(my)

            def _x_step_rect(carry_x, sx):
                v_x, acc_x = carry_x
                bx = (rx - sx) % px
                bx_m = bx * jnp.int32(mx)

                def _k_step_rect(acc_k, kb_i):
                    k0 = jnp.minimum(kb_i * jnp.int32(k_blk), jnp.int32(nk_loc - k_blk))
                    keep_k = jnp.arange(k_blk, dtype=jnp.int32) >= (kb_i * jnp.int32(k_blk) - k0)
                    pc_sl = jax.lax.dynamic_slice_in_dim(pc_loc, k0, k_blk, axis=0)
                    pv_sl = jax.lax.dynamic_slice_in_dim(pv_loc, k0, k_blk, axis=0)
                    if py > 1:
                        pc_t = jnp.transpose(pc_sl, (3, 0, 1, 2))
                        pc_full = jnp.transpose(
                            jax.lax.all_gather(pc_t, "y", axis=0, tiled=True), (1, 2, 3, 0),
                        )
                    else:
                        pc_full = pc_sl
                    if px > 1:
                        pv_t = jnp.transpose(pv_sl, (3, 0, 1, 2))
                        pv_full = jnp.transpose(
                            jax.lax.all_gather(pv_t, "x", axis=0, tiled=True), (1, 2, 3, 0),
                        )
                    else:
                        pv_full = pv_sl
                    pc_bx = jax.lax.dynamic_slice_in_dim(pc_full, bx_m, mx, axis=3)
                    pv_bx = jax.lax.dynamic_slice_in_dim(pv_full, bx_m, mx, axis=3)
                    pc_by = jax.lax.dynamic_slice_in_dim(pc_full, by_m, my, axis=3)
                    pv_by = jax.lax.dynamic_slice_in_dim(pv_full, by_m, my, axis=3)
                    acc_k = _accum_block_tiles(
                        acc_k, v_x, pc_bx, pv_bx, pc_by, pv_by, k0, keep_k, k_blk)
                    return acc_k, None

                acc_x, _ = jax.lax.scan(
                    _k_step_rect, acc_x, jnp.arange(n_kb, dtype=jnp.int32), unroll=1)
                if px > 1:
                    v_x = jax.lax.ppermute(v_x, "x", perm_x)
                return (v_x, acc_x), None

            (v_cur, acc_y), _ = jax.lax.scan(
                _x_step_rect, (v_cur, acc_y), jnp.arange(px, dtype=jnp.int32), unroll=1)
            if py > 1:
                v_cur = jax.lax.ppermute(v_cur, "y", perm_y)
            return (v_cur, acc_y), None

        (_, acc_final), _ = jax.lax.scan(
            _y_step_rect, (V_loc, acc0), jnp.arange(py, dtype=jnp.int32), unroll=1)
        return acc_final

    return shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", None, "y"), P(None, "y", None, "x"), P("x", "y")),
        out_specs=P("x", "y", None),
        check_vma=False,
    )(psi_c_Y_cX, psi_v_X_vY, V_q0)


@partial(jax.jit, static_argnames=("nk", "sharding", "complex_out", "exchange_channel"))
def _exact_diagonal_kernel(eps_c, eps_v, psi_c_X, psi_v_Y, W_q0, M,
                           V_q0, occupation_weights=None, *, nk, sharding,
                           complex_out: bool = False,
                           exchange_channel: str = "singlet",
                           psi_c_Y_cX=None, psi_v_X_vY=None):
    dE = eps_c.T[:, None, :] - eps_v.T[None, :, :]          # (c, v, k)

    if W_q0 is None:
        # include_W=False: no screened-direct term.  Not "W_d = 0" — the
        # contraction is not emitted.
        W_d_c = None
        W_d_re = None
    else:
        a = jnp.sum(jnp.abs(psi_c_X) ** 2, axis=2)          # (k, c, mu)
        b = jnp.sum(jnp.abs(psi_v_Y) ** 2, axis=2)          # (k, v, nu)
        if complex_out:
            Y = jnp.einsum('kcM,MN->kcN', a.astype(W_q0.dtype), W_q0)
            W_d_c = jnp.einsum('kcN,kvN->cvk', Y, b.astype(W_q0.dtype))
            W_d_re = None
        else:
            # a and b are strictly real, so Re(a W_q0 b) = a Re(W_q0) b:
            # real DGEMM (4x fewer FLOPs, 2x smaller Y intermediate/reduce-scatter).
            Y = jnp.einsum('kcM,MN->kcN', a, jnp.real(W_q0))
            W_d_re = jnp.einsum('kcN,kvN->cvk', Y, b)
            W_d_c = None

    if M is None:
        if psi_c_Y_cX is None or psi_v_X_vY is None:
            raise ValueError(
                "build_bse_exact_diagonal: M=None requires psi_c_Y_cX and psi_v_X_vY")
        use_face_vx = (
            isinstance(sharding, NamedSharding)
            and tuple(sharding.mesh.axis_names) == ("x", "y")
            and int(psi_c_Y_cX.shape[1]) % int(sharding.mesh.shape["x"]) == 0
            and int(psi_v_X_vY.shape[1]) % int(sharding.mesh.shape["y"]) == 0
            and int(V_q0.shape[0]) % int(sharding.mesh.shape["x"]) == 0
            and int(V_q0.shape[1]) % int(sharding.mesh.shape["y"]) == 0
        )
        if use_face_vx:
            V_x_raw = _exchange_diagonal_face_factorized(
                psi_c_Y_cX, psi_v_X_vY, V_q0, sharding.mesh)
        else:
            M_tmp = jnp.einsum("kcsm,kvsm->kcvm", jnp.conj(psi_c_X), psi_v_Y)
            S = jnp.einsum('kcvM,MN->kcvN', M_tmp, V_q0)
            V_x_raw = jnp.einsum('kcvN,kcvN->cvk', S, jnp.conj(M_tmp))
    else:
        use_face_vx = (
            isinstance(sharding, NamedSharding)
            and tuple(sharding.mesh.axis_names) == ("x", "y")
            and int(sharding.mesh.size) >= 1
            and int(M.shape[1]) % int(sharding.mesh.shape["x"]) == 0
            and int(M.shape[2]) % int(sharding.mesh.shape["y"]) == 0
            and int(V_q0.shape[0]) % int(sharding.mesh.shape["x"]) == 0
            and int(V_q0.shape[1]) % int(sharding.mesh.shape["y"]) == 0
        )
        if use_face_vx:
            V_x_raw = _exchange_diagonal_face(M, V_q0, sharding.mesh)
        else:
            S = jnp.einsum('kcvM,MN->kcvN', M, V_q0)
            V_x_raw = jnp.einsum('kcvN,kcvN->cvk', S, jnp.conj(M))
    # The matvec's scalar-singlet exchange weight (bse_preconditioner owns it).
    V_x_c = V_x_raw * exchange_spin_weight(
        psi_c_X.shape[2], exchange_channel)

    if complex_out:
        num = V_x_c if W_d_c is None else (V_x_c - W_d_c)
        kernel_diag = num / nk
        if occupation_weights is not None:
            from .bse_preconditioner import MASKED_PAIR_RY
            w2 = (occupation_weights * occupation_weights).astype(kernel_diag.dtype)
            out = dE.astype(kernel_diag.dtype) + w2 * kernel_diag
            out = jnp.where(occupation_weights > 0, out,
                            jnp.asarray(MASKED_PAIR_RY, dtype=out.dtype))
        else:
            out = dE.astype(num.dtype) + kernel_diag
    else:
        V_x = jnp.real(V_x_c)
        kernel_diag = V_x / nk if W_d_re is None else (V_x - W_d_re) / nk
        if occupation_weights is not None:
            from .bse_preconditioner import MASKED_PAIR_RY
            out = dE + occupation_weights * occupation_weights * kernel_diag
            out = jnp.where(occupation_weights > 0, out, MASKED_PAIR_RY)
        else:
            out = dE + kernel_diag
    if sharding is not None:
        out = jax.lax.with_sharding_constraint(out, sharding)
    return out


class _DiagMemo:
    """Single-slot identity memo for the assembled diagonal.

    WHY IDENTITY AND NOT EQUALITY.  Comparing the operands by value would cost
    a reduction over every one of them — more than the build it is trying to
    skip.  Comparing by ``id`` alone is unsound: CPython recycles ids, so a
    freed W and a newly allocated one can collide and hand back a stale
    diagonal.  This holds a WEAK reference to each operand and requires
    ``ref() is operand`` for all of them.  A live referent cannot have had its
    id recycled, so a hit is exactly "the same arrays as last time" and a
    changed W — a different object — always misses.  Weak, so the memo pins no
    device buffer; the only strong reference it keeps is the diagonal itself,
    which is one ``(nc, nv, nk)`` real array.

    This is the same idiom, and for the same reason, as the ``g_index``
    device-buffer cache in ``common/wfn_transforms`` (``_GINDEX_DEV_BY_ID``):
    identity first because hashing the content costs more than the work being
    saved, weak references because an ``id`` on its own is a recycled-address
    hazard.
    """

    __slots__ = ("_refs", "_value", "_meta", "hits", "misses")

    def __init__(self):
        self._refs = None
        self._value = None
        self._meta = None
        self.hits = 0
        self.misses = 0

    def get(self, meta, operands):
        if (self._value is None or self._refs is None
                or self._meta != meta or len(self._refs) != len(operands)):
            self.misses += 1
            return None
        for ref, op in zip(self._refs, operands):
            if ref() is not op:          # dead ref -> None is not op -> miss
                self.misses += 1
                return None
        self.hits += 1
        return self._value

    def put(self, meta, operands, value):
        try:
            refs = tuple(weakref.ref(op) for op in operands)
        except TypeError:                # un-weakref-able backend array
            self.clear()
            return value
        self._refs = refs
        self._value = value
        self._meta = meta
        return value

    def clear(self):
        self._refs = None
        self._value = None
        self._meta = None


_DIAG_MEMO = _DiagMemo()


def clear_exact_diagonal_memo():
    """Drop the memoised diagonal.  Call between decks in one process."""
    _DIAG_MEMO.clear()


def exact_diagonal_memo_stats():
    """``{hits, misses, loaded}`` — what the memo has done in this process."""
    return {"hits": _DIAG_MEMO.hits, "misses": _DIAG_MEMO.misses,
            "loaded": _DIAG_MEMO._value is not None}


def build_bse_exact_diagonal(
    eps_c, eps_v, psi_c_X, psi_v_Y, W_q0, M, V_q0, nk: int,
    *, sharding=None, memo: bool = True, complex_out: bool = False,
    exchange_channel: str = "singlet", occupation_weights=None,
    psi_c_Y_cX=None, psi_v_X_vY=None,
):
    """``diag(H_BSE)[c, v, k]`` — assembled exactly, once per solve.

    WHAT THIS IS FOR
    ----------------
    LORRAX's Davidson preconditions with the **bare** transition energy
    ``ΔE = E_c − E_v``.  BerkeleyGW hands PRIMME the **exact assembled
    diagonal** of the BSE Hamiltonian (``Common/primme_interface.f90``), and
    quantum-chemistry TDDFT calls the same object the standard preconditioner,
    of which ``ΔE`` is the acknowledged cheap approximation.  This closes that
    gap: it is what the reference implementation uses.

    THE FORM, AND HOW ITS NORMALISATION WAS ESTABLISHED
    ---------------------------------------------------
    The diagonal element of a term is what the matvec returns for a unit
    trial vector, so each term below is its own contraction read off the
    matvec (``bse_stack_matvec``):

        V_x[c,v,k] = Σ_MN  M[k,c,v,M] · V_q0[M,N] · conj(M[k,c,v,N])
        W_d[c,v,k] = Σ_MN  a[k,c,M] · W_q0[M,N] · b[k,v,N]
            with a[k,c,M] = Σ_spinor |psi_c_X[k,c,·,M]|²
                 b[k,v,N] = Σ_spinor |psi_v_Y[k,v,·,N]|²

        diag(H) = ΔE + (w·V_x − W_d) / nk,   w = exchange_spin_weight(nspinor)

    **The ``1/nk`` and the coefficient on ``V_x`` are MEASURED, not assumed.**
    Fitting ``diag(H_dense) − ΔE = α·V_x + β·W_d`` by least squares against the
    dense materialisation of this very operator returns
    ``α = +0.015625 = +1/64``, ``β = −0.015625 = −1/64`` on a deck with
    ``nk = 64``, with a fit residual of **1.5e-15 eV** against a 0.123 eV
    signal.  Note α = +1/nk and NOT +2/nk: the spin-singlet factor of two does
    not appear on this noncolinear/spin-orbit deck (w = 1). A scalar deck has
    w = 2, as in the matvec's own encode.

    COST — AND WHAT IT IS NOT
    -------------------------
    The arithmetic is ~0.30 GFLOP, under a third of one matvec.  The wall cost
    is not the arithmetic and it is not the collectives either.  Measured on the
    record deck at P=4, the whole program — both cross-rank reduce-scatters
    included — executes in **1.26 ms**; what used to cost ~0.4 s was **building
    the XLA program**.  The jit wrapper lived INSIDE this function, so a fresh wrapper
    object — and therefore a fresh trace/lower/compile-probe — was created on
    every call.  It is now at module scope (:func:`_exact_diagonal_kernel`),
    so a process pays program construction once and every later build is a
    dispatch; and the memo below removes even that.  See
    ``PRECOND_BUILD_FREE.md`` for the measured split.

    MEMO
    ----
    ``memo=True`` (default) returns the previously assembled diagonal when
    called again with **the same operand objects**.  Identity, not equality:
    a hit needs ``is`` on every operand, checked through weak references, so a
    changed W is a different object, misses, and rebuilds.  Nothing is pinned.
    :func:`clear_exact_diagonal_memo` drops the slot;
    :func:`exact_diagonal_memo_stats` reports hits/misses.

    SHARDING
    --------
    The BUILD contracts over μ (on ``x``) and ν (on ``y``) and therefore emits
    collectives — once, here.  The APPLICATION
    (:func:`bse_diagonal_precond`) is elementwise on the ``(c, v, k)`` shards
    and emits **none**.  No ``shard_map`` is opened by either.

    Parameters
    ----------
    W_q0 : (nmu, nnu) — the ``q = 0`` slice of ``W_q``.  Take it BEFORE the
        driver's donated ifft consumes ``W_q``; reading it from ``W_R``
        instead would make the answer depend on that ifft's norm convention.
        ``None`` means ``include_W=False``: the screened-direct term is not
        emitted at all (the RPA density-response route).
    complex_out : keep the assembled diagonal COMPLEX instead of taking
        ``real()``.  The shifted GMRES solves want it (they divide by
        ``z − diag`` at a complex shift); Davidson does not.  See
        the note over :func:`_exact_diagonal_kernel`.

    Returns
    -------
    diag : (nc_pad, nv_pad, nk) — real by default, complex under
        ``complex_out``; same layout as ``ΔE`` either way.
    """
    operands = (eps_c, eps_v, psi_c_X, psi_v_Y, W_q0, M, V_q0)
    ex_ops = (psi_c_Y_cX, psi_v_X_vY) if M is None else (M,)
    memo_operands = (eps_c, eps_v, psi_c_X, psi_v_Y, W_q0, V_q0) + ex_ops
    if occupation_weights is not None:
        memo_operands = memo_operands + (occupation_weights,)
    # An operand that is ``None`` (``W_q0`` under include_W=False) has no weak
    # reference, so the identity memo cannot express "the same arrays as last
    # time" for it.  Skip the memo outright rather than lean on _DiagMemo.put's
    # un-weakref-able bail-out, which would do the right thing silently.
    if memo and any(op is None for op in memo_operands):
        memo = False
    # ``complex_out`` is part of the memo key, not just the program key: the two
    # routes return DIFFERENT objects for the same operands, and a memo that
    # ignored the flag would hand a shifted solve Davidson's real diagonal.
    meta = (int(nk), sharding, bool(complex_out), exchange_channel,
            occupation_weights is not None, M is None)
    if memo:
        hit = _DIAG_MEMO.get(meta, memo_operands)
        if hit is not None:
            return hit
    out = _exact_diagonal_kernel(*operands, occupation_weights=occupation_weights,
                                 nk=int(nk), sharding=sharding,
                                 complex_out=bool(complex_out),
                                 exchange_channel=exchange_channel,
                                 psi_c_Y_cX=psi_c_Y_cX, psi_v_X_vY=psi_v_X_vY)
    if memo:
        _DIAG_MEMO.put(meta, memo_operands, out)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Diagonal preconditioner: 1 / (ΔE − λ + ε)
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BSEDiagonalPreconditioner:
    """A diagonal preconditioner with explicit distributed array operands.

    ``apply(data, R, Lambda, X=None)`` is suitable inside a whole-solver JIT.
    ``preconditioner(R, Lambda, X=None)`` is the host convenience form.
    """

    data: tuple
    apply: Callable

    def __call__(self, R, Lambda, X=None):
        return self.apply(self.data, R, Lambda, X)


@partial(jax.jit, static_argnames=("epsilon_shift", "sharding", "olsen"))
def _bse_diagonal_precond_kernel(data, R, Lambda, X=None, *,
                                 epsilon_shift: float = 1e-3,
                                 sharding=None, olsen: bool = False):
    eps_c_in, eps_v_in, diag_in = data
    if diag_in is None:
        # ΔE[c, v, k] = E_c[k] − E_v[k]; same convention as the stack matvec's
        # D term.  The BARE route: correct, cheap, and an approximation.
        D = eps_c_in.T[:, None, :] - eps_v_in.T[None, :, :]
    else:
        # The EXACT assembled diagonal, built once per solve.  Same shape,
        # same sharding, same elementwise application — the route change
        # costs nothing per iteration.
        D = diag_in
    if sharding is not None:
        D = jax.lax.with_sharding_constraint(D, sharding)
    # Broadcast: R is (m, c, v, k), Lambda is (m,), D is (c, v, k).
    denom = (D[None, :, :, :]
             - Lambda[:, None, None, None]
             + jnp.asarray(epsilon_shift, dtype=D.dtype))
    denom_safe = jnp.where(jnp.abs(denom) < 1e-12,
                           jnp.asarray(1e-12, dtype=denom.dtype),
                           denom)
    P_out = R / denom_safe
    if olsen and X is not None:
        # OLSEN correction: P = (D−λ)^-1 R − α (D−λ)^-1 X,
        # α = <X, (D−λ)^-1 R> / <X, (D−λ)^-1 X>, batched over m.
        DX = X / denom_safe
        num = jnp.einsum('m...,m...->m', jnp.conj(X), P_out)
        den = jnp.einsum('m...,m...->m', jnp.conj(X), DX)
        alpha = num / jnp.where(jnp.abs(den) < 1e-30,
                                jnp.asarray(1e-30, dtype=den.dtype), den)
        P_out = P_out - alpha[:, None, None, None] * DX
    norms = jnp.sqrt(jnp.sum(jnp.abs(P_out) ** 2, axis=(1, 2, 3),
                             keepdims=True))
    return P_out / jnp.maximum(norms, 1e-30)


def bse_diagonal_precond(
    eps_c,
    eps_v,
    *,
    epsilon_shift: float = 1e-3,
    sharding: Optional[NamedSharding] = None,
    diag_H=None,
    olsen: bool = False,
):
    """Build a diagonal preconditioner ``precond_fn(R, Lambda) → P``.

    The BSE Hamiltonian's leading diagonal element is
    ``H_diag[c, v, k] ≈ (E_c[k] − E_v[k])`` (the V & W diagonals contribute
    a smaller correction). Davidson convergence improves dramatically
    when the residual is filtered by the inverse of ``(H_diag − λ)``.

    Multi-process safety
    --------------------
    The returned object's ``data`` holds eps_c, eps_v, and optional diag_H.
    Its ``apply(data, R, Lambda, X=None)`` callable closes only over static
    settings. Pass both parts explicitly to a planned solver; calling the
    convenience ``__call__`` inside a new JIT would capture its data.

    Parameters
    ----------
    eps_c : (nk, nc) jax array
    eps_v : (nk, nv) jax array
    epsilon_shift : Ry, regularises near band edges. Default 1e-3 ≈ 13.6 meV.
    sharding : optional NamedSharding for the (nc, nv, nk) ΔE tensor;
        canonically the X sharding with batch axis dropped (e.g.
        ``P("x", "y", None)``).

    Returns
    -------
    precond_fn : BSEDiagonalPreconditioner
        Callable as (R, Lambda, X=None) → P. R, P shape (m, nc, nv, nk);
        Lambda shape (m,). Its data/apply split supports whole-solver JIT.
    """
    impl = partial(_bse_diagonal_precond_kernel,
                   epsilon_shift=float(epsilon_shift),
                   sharding=sharding, olsen=bool(olsen))
    return BSEDiagonalPreconditioner((eps_c, eps_v, diag_H), impl)


# ═══════════════════════════════════════════════════════════════════════
#  Occupation weights: the diagonal and the start block of a weighted window
# ═══════════════════════════════════════════════════════════════════════

@partial(jax.jit, static_argnames=("sharding",))
def _occupation_diagonal_kernel(diag, ec, ev, w, *, sharding=None):
    from .bse_preconditioner import MASKED_PAIR_RY, energy_diff_cv_k
    dE = energy_diff_cv_k(ec, ev)
    out = dE if diag is None else dE + w * w * (diag - dE)
    out = jnp.where(w > 0, out, MASKED_PAIR_RY)
    return out if sharding is None else jax.lax.with_sharding_constraint(out, sharding)


def occupation_diagonal(diag_H, eps_c, eps_v, weights, *, sharding=None):
    """The diagonal of ``A = dE + w K w`` from the unweighted one: ``dE + w^2
    (diag_H - dE)`` on the pairs with ``w > 0`` and
    ``bse_preconditioner.MASKED_PAIR_RY`` on the masked ones.  ``diag_H`` None
    is the bare ``dE``.  ``(n_c, n_v, nk)``, real, on ``sharding``."""
    return _occupation_diagonal_kernel(diag_H, eps_c, eps_v, weights, sharding=sharding)


@partial(jax.jit, static_argnames=('sharding', 'nc_log', 'nv_log', 'n_rows', 'n_random', 'dtype'))
def _occupation_seed_program(ec, ev, weights, seed, *, sharding, nc_log, nv_log, n_rows, n_random, dtype):
    """Lowest-dE active (``weights > 0``) unit vectors plus normalized masked Gaussians."""
    n_pick = n_rows - n_random
    mesh = sharding.mesh
    sh = NamedSharding(mesh, P(None, 'x', 'y', None))

    @partial(jax.shard_map, mesh=mesh,
             in_specs=(P(None, 'x'), P(None, 'y'), P('x', 'y', None)),
             out_specs=(P(None, 'x', 'y', None), P()), check_vma=False)
    def active_unit_rows(ec_loc, ev_loc, w_loc):
        nk, lc = ec_loc.shape
        lv = ev_loc.shape[1]
        physical = nk * nc_log * nv_log
        c = jnp.arange(lc, dtype=jnp.int64) + jax.lax.axis_index('x') * lc
        v = jnp.arange(lv, dtype=jnp.int64) + jax.lax.axis_index('y') * lv
        k = jnp.arange(nk, dtype=jnp.int64)
        indices = ((k[:, None, None] * nc_log + c[None, :, None]) * nv_log
                   + v[None, None, :])
        live = (c[None, :, None] < nc_log) & (v[None, None, :] < nv_log)
        w_kcv = w_loc.transpose(2, 0, 1)
        energy = ec_loc[:, :, None] - ev_loc[:, None, :]
        active = live & (w_kcv > 0) & jnp.isfinite(energy)
        if n_pick:
            scores = jnp.where(active, energy, jnp.inf).reshape(-1)
            ids = jnp.where(active, indices, physical).reshape(-1)
            scores, ids = jax.lax.sort((scores, ids), num_keys=2)
            keep = min(n_pick, scores.size)
            scores = jax.lax.all_gather(scores[:keep], ('x', 'y')).reshape(-1)
            ids = jax.lax.all_gather(ids[:keep], ('x', 'y')).reshape(-1)
            scores, ids = jax.lax.sort((scores, ids), num_keys=2)
            picks_scores = scores[:n_pick]
            picks = ids[:n_pick]
            valid_pick = jnp.isfinite(picks_scores)
        else:
            picks = jnp.empty((0,), dtype=jnp.int64)
            valid_pick = jnp.empty((0,), dtype=jnp.bool_)
        rows = ((indices[None] == picks[:, None, None, None]) & active[None]
                & valid_pick[:, None, None, None]).transpose(0, 2, 3, 1).astype(dtype)
        return rows, valid_pick

    unit_rows, valid_pick = active_unit_rows(ec, ev, weights)
    nk, nc = ec.shape
    nv = ev.shape[1]
    shape = (nc, nv, nk)
    rand_block, _ = _supported_start_block(
        nc * nv * nk, n_rows, seed, None, vector_shape=shape,
        support_shape=(nc_log, nv_log, nk),
        constrain=lambda x: jax.lax.with_sharding_constraint(x, sh))
    rand_block = rand_block.T.reshape(n_rows, *shape).astype(dtype)
    rand_block = jnp.where(weights[None] > 0, rand_block, jnp.zeros((), dtype))
    rnorms = jnp.sqrt(jnp.sum(jnp.abs(rand_block) ** 2, axis=(1, 2, 3), keepdims=True))
    rand_block = jnp.where(rnorms > 0, rand_block / jnp.maximum(rnorms, 1e-30),
                           jnp.zeros((), dtype))
    if n_pick == 0:
        starts = rand_block
    elif n_random == 0:
        starts = jnp.where(valid_pick[:, None, None, None], unit_rows, rand_block)
    else:
        picked = jnp.where(valid_pick[:, None, None, None], unit_rows, rand_block[:n_pick])
        starts = jnp.concatenate((picked, rand_block[n_pick:]), axis=0)
    return jax.lax.with_sharding_constraint(starts, sharding)


def occupation_start_block(eps_c, eps_v, weights, *, n_rows, n_cond, n_val, mesh, sharding,
                           n_random=0, seed=0, dtype=jnp.complex128):
    """Start block for a window with occupation weights: lowest-``dE`` active
    (``weights > 0``) unit vectors with unit-norm masked Gaussian tail fallback.

    Every row is strictly zero on masked (``weights <= 0``) and padded pairs and
    normalized to unit norm (never unnormalized masked Gaussians)."""
    if sharding is None:
        if mesh is None:
            mesh = single_device_mesh()
        sharding = NamedSharding(mesh, P(None, 'x', 'y', None))
    mesh = sharding.mesh
    nk, nc = eps_c.shape
    nv = eps_v.shape[1]
    nc_log = nc if n_cond is None else int(n_cond)
    nv_log = nv if n_val is None else int(n_val)
    n_rows = int(n_rows)
    n_random = max(0, min(int(n_random), n_rows))
    sc = NamedSharding(mesh, P(None, 'x'))
    sv = NamedSharding(mesh, P(None, 'y'))
    sw = NamedSharding(mesh, P('x', 'y', None))
    ec = device_put_process_local(eps_c, sc)
    ev = device_put_process_local(eps_v, sv)
    w = device_put_process_local(weights, sw)
    return _occupation_seed_program(
        ec, ev, w, jnp.int64(seed),
        sharding=sharding, nc_log=nc_log, nv_log=nv_log,
        n_rows=n_rows, n_random=n_random, dtype=dtype)


@lru_cache(maxsize=16)
def _w_q_reciprocity_program(mesh: Mesh, kgrid: tuple[int, int, int], spec: P, tol: float):
    """Cached on-device check ``max|W(q) - conj(W(-q))| <= tol * max|W(q)|`` (exact real W_R iff)."""
    nkx, nky, nkz = (int(v) for v in kgrid)
    ix = np.asarray((-np.arange(nkx)) % nkx, dtype=np.int32)
    iy = np.asarray((-np.arange(nky)) % nky, dtype=np.int32)
    iz = np.asarray((-np.arange(nkz)) % nkz, dtype=np.int32)
    wsh = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())
    axes = tuple(mesh.axis_names)

    def _local(w_q):
        w_neg = w_q[:, :, ix[:, None, None], iy[None, :, None], iz[None, None, :]]
        err_loc = jnp.max(jnp.abs(w_q - jnp.conj(w_neg)))
        mag_loc = jnp.max(jnp.abs(w_q))
        err = jax.lax.pmax(err_loc, axes)
        mag = jax.lax.pmax(mag_loc, axes)
        return err <= (tol * jnp.maximum(mag, 1e-300))

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(spec,), out_specs=P(), check_vma=False),
        in_shardings=(wsh,), out_shardings=rep,
    )


def w_q_is_real_in_r(W_q, mesh_xy: Mesh, *, tol: float = 1e-12) -> bool:
    """Return True iff ``ifftn(W_q)`` is real (i.e. ``W_q(q) == conj(W_q(-q))`` within ``tol``)."""
    if W_q is None or not isinstance(W_q, jax.Array) or W_q.ndim != 5:
        return False
    if isinstance(W_q, jax.core.Tracer):
        return False
    from common.collectives import gather_to_host
    sh = getattr(W_q, "sharding", None)
    spec = sh.spec if isinstance(sh, NamedSharding) else P("x", "y", None, None, None)
    kgrid = tuple(int(v) for v in W_q.shape[-3:])
    ok = _w_q_reciprocity_program(mesh_xy, kgrid, spec, float(tol))(W_q)
    return bool(gather_to_host(ok))


@lru_cache(maxsize=16)
def _donated_kfft_kminor_real(mesh: Mesh, kgrid: tuple[int, int, int], spec: P):
    """Cached donated k-minor IFFT fused with ``jnp.real`` (zero host syncs, direct float64)."""
    from ffi.fft import make_kfft_kminor as _kfft
    kfft = _kfft(mesh, kgrid, spec, kind="ifftn", norm="ortho")
    wsh = NamedSharding(mesh, spec)

    def _ifft_real(w_q):
        return jnp.real(kfft(w_q))

    return jax.jit(_ifft_real, in_shardings=(wsh,), out_shardings=wsh, donate_argnums=(0,))


# ═══════════════════════════════════════════════════════════════════════
#  Full BSE: the paired diagonal preconditioner and its q = 0 slice of W
# ═══════════════════════════════════════════════════════════════════════

def w_q0_for_precond(data):
    """The ``q = 0`` slice ``W_q[:, :, 0, 0, 0]`` of a payload's screened tile,
    stashed on the payload as ``data['_W_q0_for_precond']``.

    The exact diagonal's screened-direct term reads it
    (:func:`build_bse_exact_diagonal`).  It must be taken before the solve's
    donated transform consumes ``W_q``, and one stashed object makes the
    diagonal's identity memo hit on a second solve of the same payload (the
    two reasons ``bse_solve.solve_bse_sharded`` records at its own stash,
    which uses the same key).  ``(n_mu, n_nu)`` at ``P('x', 'y')``, Ry.
    """
    if data.get("_W_q0_for_precond") is None:
        if data.get("W_q") is None:
            raise ValueError(
                "the exact diagonal needs the q=0 slice of W_q, but this payload's "
                "W_q has already been consumed by the donated ifft and no slice was "
                "stashed.  Reload the payload.")
        data["_W_q0_for_precond"] = data["W_q"][:, :, 0, 0, 0]
    return data["_W_q0_for_precond"]


def payload_w_r(data, mesh_xy, sh, *, include_W=True):
    """The payload's screened tile in R space, transformed once and left on it.

    THE transform of an eigensolver's or a Haydock recursion's payload:
    ``data["W_R"] = ifftn_ortho(W_q)`` over the k axes, so every application of
    the screened-direct term is a pointwise product in R with no transform of W
    in it.  ``W_q`` is DONATED to the memoised transform
    (``fft_helpers.get_donated_kfft_kminor``) and the caller-side reference
    dropped: one (mu, nu, k) tile per rank for the whole solve, where a
    transform inside the solve's own jit kept both alive.  A payload that
    already carries ``W_R`` (a second solve, the Haydock run after the
    eigensolve, ``exciton_bands``' per-Q payloads) is used as it is.  Without
    ``include_W`` the W term is never built and the tile is a placeholder
    operand.  Take :func:`w_q0_for_precond` first when the exact diagonal is
    wanted.  Callers that must keep ``W_q`` (the resolvent and ladder code)
    use ``bse_gmres.ensure_W_R`` instead, which borrows it."""
    if not include_W:
        return data["W_q"] if data.get("W_q") is not None else data.get("W_R")
    if data.get("W_R") is None:
        kgrid = tuple(int(n) for n in data["W_q"].shape[-3:])
        use_real_fast = bool(data.get("w_r_static_real")) and (
            bool(data.get("_w_r_static_real_verified"))
            or w_q_is_real_in_r(data["W_q"], mesh_xy)
        )
        if use_real_fast:
            # Certified real-in-R W0(r, r', w=0) (W(q) == conj(W(-q))):
            # fuse real extraction directly into the donated Mode-5 IFFT.
            ifft_real = _donated_kfft_kminor_real(mesh_xy, kgrid, sh.W.spec)
            w_r = ifft_real(data["W_q"])
            data["W_q"] = None
            data["W_R"] = w_r
        else:
            from common.fft_helpers import get_donated_kfft_kminor
            from bse.bse_stack_matvec import maybe_real_w_r
            ifft = get_donated_kfft_kminor(
                mesh_xy, kgrid, sh.W.spec, kind="ifftn", norm="ortho")
            w_r = ifft(data["W_q"])
            data["W_q"] = None      # release the caller-side reference
            data["W_R"] = maybe_real_w_r(w_r, mesh_xy)
    elif (isinstance(data["W_R"], jax.Array)
          and not isinstance(data["W_R"], jax.core.Tracer)
          and jnp.dtype(data["W_R"].dtype) == jnp.dtype(jnp.complex128)):
        from bse.bse_stack_matvec import maybe_real_w_r
        data["W_R"] = maybe_real_w_r(data["W_R"], mesh_xy)
    return data["W_R"]


def bse_pair_diagonal_precond(
    eps_c,
    eps_v,
    *,
    epsilon_shift: float = 1e-3,
    sharding: Optional[NamedSharding] = None,
    diag_H=None,
    low=None,
    olsen: bool = False,
):
    """The full-BSE counterpart of :func:`bse_diagonal_precond`: the paired
    correction ``[t_X; t_Y] = (H_D - omega)^-1 [R_X; R_Y]``.

    ``olsen`` adds the Olsen correction in the metric ``Sigma``
    (``solvers.bse_sp_davidson.sp_diagonal_precond``); ``apply`` then takes
    the Ritz pair too, ``apply(data, RX, RY, omega, X, Y)``.

    ``low = (eps_c_low, eps_v_low, diag_low)`` is the finite-momentum form:
    the lower-right block of ``H`` is ``-A'`` with its own diagonal ``D_low``
    (the antiresonant pair's energies, ``bse_nontda.operand_sets``), so
    ``H_D = diag(D, -D_low)`` and ``t_Y = -R_Y / (D_low + omega + eps)``.
    ``diag_low`` is that set's exact diagonal or None for its bare ``dE``.

    ``H_D = diag(D, -D)`` is the diagonal of the full operator
    ``H = [[A, B], [-B*, -A*]]``: ``A`` is Hermitian, so its diagonal ``D`` is
    real and the lower block's is ``-D``; the coupling block ``B`` sits off
    the diagonal of ``H`` and contributes nothing.  ``D`` is therefore the
    Tamm-Dancoff operator's diagonal, from the same two sources: ``diag_H``
    from :func:`build_bse_exact_diagonal` (the exact one,
    ``dE + (w V_x - W_d) / nk``), or the bare ``dE = E_c - E_v`` when
    ``diag_H`` is None.  The division is
    ``solvers.bse_sp_davidson.sp_diagonal_precond``:

        t_X = R_X / (D - omega + eps),     t_Y = -R_Y / (D + omega + eps).

    Unlike the Tamm-Dancoff preconditioner it does not normalise its output
    per row: ``t_X`` and ``t_Y`` are one direction and share one scale, which
    the solver applies.  Elementwise on the ``(c, v, k)`` shards: no
    collective.

    Parameters
    ----------
    eps_c : (nk, nc) Ry — conduction energies, the operator's (head-shifted).
    eps_v : (nk, nv) Ry
    epsilon_shift : Ry, added to both denominators (default 1e-3).
    sharding : NamedSharding of the ``(nc, nv, nk)`` diagonal, canonically
        ``P('x', 'y', None)``.
    diag_H : (nc, nv, nk) real, Ry, or None.

    Returns
    -------
    BSEDiagonalPreconditioner
        ``data = (eps_c, eps_v, diag_H)`` and
        ``apply(data, RX, RY, omega) -> (tX, tY)`` on ``(m, nc, nv, nk)``
        blocks with ``omega`` ``(m,)`` complex; pass both parts to the solver.
        (The bundle's host call is ``precond(RX, RY, omega)`` here.)
    """
    from solvers.bse_sp_davidson import sp_diagonal_precond
    from .bse_preconditioner import energy_diff_cv_k
    divide = sp_diagonal_precond(epsilon_shift=epsilon_shift, olsen=olsen)

    def _diagonal(eps_c_in, eps_v_in, diag_in):
        D = energy_diff_cv_k(eps_c_in, eps_v_in) if diag_in is None else diag_in
        return D if sharding is None else jax.lax.with_sharding_constraint(D, sharding)

    def _apply(data, RX, RY, omega, X=None, Y=None):
        D = _diagonal(*data[:3])
        if len(data) == 3:
            return divide(D, RX, RY, omega, X, Y)
        return divide((D, _diagonal(*data[3:])), RX, RY, omega, X, Y)

    return BSEDiagonalPreconditioner(
        (eps_c, eps_v, diag_H) + (() if low is None else tuple(low)), _apply)


__all__ = ["init_bse_subspace", "bse_diagonal_precond", "BSEDiagonalPreconditioner",
           "build_bse_exact_diagonal", "clear_exact_diagonal_memo",
           "exact_diagonal_memo_stats", "resolve_precond_route",
           "EXACT_PRECOND_AUTO_MIN_DIM", "bse_pair_diagonal_precond", "w_q0_for_precond",
           "occupation_diagonal", "occupation_start_block"]
