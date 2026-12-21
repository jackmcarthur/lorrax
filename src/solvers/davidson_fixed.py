"""Planned block Davidson with local or distributed vector storage.

The complete iteration is one ``lax.while_loop`` with fixed-capacity storage.
Only active vectors enter projections, orthogonalization, reconstruction and
H applications. ``distrib_la`` owns the runtime-size native linear algebra;
its small host size synchronizations are part of this explicit local route.
The public host interface delegates to this same iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp

from distrib_la import plan_subspace
from solvers.subspace_numerics import _rank_whitener

RUNNING, CONVERGED, ITERATION_LIMIT, NO_DIRECTIONS, BAD_INITIAL, NONFINITE, BAD_TOLERANCE, STALLED = range(8)


class DavidsonInfo(NamedTuple):
    status: jax.Array
    iterations: jax.Array
    matvecs: jax.Array
    restarts: jax.Array
    active_size: jax.Array
    residuals: jax.Array


class _State(NamedTuple):
    basis: jax.Array
    images: jax.Array
    projected: jax.Array
    size: jax.Array
    iterations: jax.Array
    status: jax.Array
    vectors: jax.Array
    values: jax.Array
    residuals: jax.Array
    matvecs: jax.Array
    restarts: jax.Array
    best_residual: jax.Array
    stalled: jax.Array


def _take(a, start, size):
    return jax.lax.dynamic_slice_in_dim(a, start, size)


def _put(a, b, start):
    return jax.lax.dynamic_update_slice_in_dim(a, b, start, axis=0)


def _tail_block_width(block: int) -> int:
    """Power-of-two small-tier width for 2-tier ``_active_blocks`` (``<= block // 4``, min 1)."""
    if block < 4:
        return 1
    return 1 << ((block // 4).bit_length() - 1)


def _active_blocks(count, block, state, operation, constrain=lambda x: x):
    """2-tier active block dispatch: full ``block`` width plus one power-of-two ``small`` tier.

    Collapses the former ``O(log2(block))`` binary-tail ladder (up to 6 separate traces of
    ``apply_h``) to at most 2 traced widths: ``block`` and ``small = _tail_block_width(block)``.
    For ``0 <= count <= block`` (the Davidson correction step, where rows ``[count, block)``
    are zero-padded):
      * ``count == 0``: 0 operator calls;
      * ``1 <= count <= block // 2``: ``ceil(count / small)`` calls at width ``small``;
      * ``block // 2 < count <= block``: 1 call at width ``block``.
    For ``count > block``: ``count // block`` full calls followed by ``small``-width tail steps.
    """
    count = jnp.asarray(count, jnp.int32)
    full = count // block
    rem = count - full * block
    half = block // 2
    if block == 1:
        return jax.lax.fori_loop(
            jnp.int32(0), full,
            lambda i, s: constrain(operation(i * block, block, s)), constrain(state))
    # When count < block (full == 0) and rem > half, promote to one full-width call so we reuse
    # the full-tier trace (rows [count, block) are zero-padded and masked out by the caller).
    promote = (full == 0) & (rem > half)
    n_full = jnp.where(promote, jnp.int32(1), full)
    state = jax.lax.fori_loop(
        jnp.int32(0), n_full,
        lambda i, s: constrain(operation(i * block, block, s)), constrain(state))
    tail_rem = jnp.where(promote, jnp.int32(0), rem)
    offset = full * block
    small = _tail_block_width(block)
    n_small = (tail_rem + small - 1) // small
    state = jax.lax.fori_loop(
        jnp.int32(0), n_small,
        lambda i, s: constrain(operation(offset + i * small, small, s)), constrain(state))
    return state


@dataclass(frozen=True)
class DavidsonPlan:
    """Static memory geometry and a composable jitted ``solve`` callable.

    ``solve(data, initial, tolerance, max_iterations)`` returns eigenvalues,
    row eigenvectors, and ``DavidsonInfo``. Operator/preconditioner data are
    explicit array pytrees, so a new same-shape Hamiltonian reuses compilation.
    Status CONVERGED means every true residual is below
    ``tolerance * max(1, abs(eigenvalue))``. Inspect status on every return.
    """
    n_eig: int
    capacity: int
    vector_shape: tuple[int, ...]
    subspace: object
    normalizer: object
    solve: object
    _progress_holder: tuple = ()

    def set_progress(self, callback) -> None:
        """Swap the live per-iteration progress callback without retracing."""
        if self._progress_holder:
            self._progress_holder[0][0] = callback

    @property
    def workspace_specs(self):
        """Persistent arrays and native scratch known before lowering.

        Operator scratch, fusion temporaries, output buffers and backend
        handles are not estimated here. Compile with ``solve.lower(...).compile()``
        and inspect ``memory_analysis()`` for XLA's complete buffer schedule.
        """
        cap, b = self.capacity, self.n_eig
        return {
            'basis': jax.ShapeDtypeStruct((cap,)+self.vector_shape, jnp.complex128),
            'images': jax.ShapeDtypeStruct((cap,)+self.vector_shape, jnp.complex128),
            'projected': jax.ShapeDtypeStruct((cap, cap), jnp.complex128),
            'coefficients': jax.ShapeDtypeStruct((cap, b), jnp.complex128),
            **self.subspace.workspace_specs,
            **{'normalizer_'+k: v for k, v in self.normalizer.workspace_specs.items()},
        }


def _whiten(p, normalizer):
    coefficients, rank = _rank_whitener(normalizer.gram(p, p, p.shape[0]))
    rank = rank.astype(jnp.int32)
    def retained(p):
        result, _ = normalizer.reconstruct(
            p, p, coefficients, p.shape[0], p, columns=rank, compute_image=False)
        return normalizer.normalize(result, rank)
    result = jax.lax.cond(rank > 0,
        lambda p: normalizer.constrain(retained(p)),
        lambda p: normalizer.constrain(jnp.zeros_like(p)), p)
    return normalizer.constrain(result), rank


def _make_step(apply_h, precondition, subspace, normalizer, block, capacity, data, tolerance, budget, stall_patience,
               lock_converged=False, n_converge=None, margin_lock=1.0, progress_holder=None):
    """Only small correction blocks cross conditionals; capacity buffers alias.

    ``lock_converged``: a root whose residual already passes the test adds no
    correction (soft locking), so the whitening drops its row and H is applied
    only to the corrections of unconverged roots.  Its Ritz pair stays in the
    basis and is re-tested every iteration.
    ``n_converge``: the stop (and the stall test) reads only the lowest
    ``n_converge`` roots; the rest are margin roots that keep the block wide
    enough to hold a multiplet split at the boundary.  ``None``: every root.
    ``margin_lock`` (> 1, with locking and ``n_converge``): a margin root also
    locks once its residual is below ``margin_lock`` times the tolerance; it
    stays in the basis as a guard but stops costing corrections.
    """
    n_test = block if n_converge is None else int(n_converge)
    loose_margin = lock_converged and float(margin_lock) != 1.0 and n_test < block
    def step(st):
        v, hv, h, m = st.basis, st.images, st.projected, st.size
        e, c = subspace.eigh(h, m)
        x, hx = subspace.reconstruct(v, hv, c, m, st.vectors)
        residual = hx-e.reshape((block,)+(1,)*(x.ndim-1))*x
        norms = jnp.sqrt(jnp.sum(jnp.abs(residual)**2, axis=tuple(range(1, x.ndim))))
        passes = norms < tolerance*jnp.maximum(1., jnp.abs(e))
        converged = jnp.all(passes[:n_test])
        status = jnp.where(converged, CONVERGED,
                           jnp.where(st.iterations+1 >= budget, ITERATION_LIMIT, RUNNING))
        finite = jnp.all(jnp.isfinite(e)) & jnp.all(jnp.isfinite(norms))
        status = jnp.where(finite, status, NONFINITE).astype(jnp.int32)
        worst = jnp.max(norms[:n_test])
        improved = worst < .99*st.best_residual
        best = jnp.where(improved, worst, st.best_residual)
        stalled = jnp.where(improved, 0, st.stalled+1).astype(jnp.int32)
        status = jnp.where((status == RUNNING) & (stall_patience > 0) &
                           (stalled >= stall_patience), STALLED, status).astype(jnp.int32)
        restart = (status == RUNNING) & (m+block > capacity)

        def correction(_):
            p = precondition(data, residual, e, x)
            if lock_converged:
                open_ = ~passes
                if loose_margin:
                    loose = norms < (tolerance*float(margin_lock))*jnp.maximum(1., jnp.abs(e))
                    open_ = open_ & ~(loose & (jnp.arange(block) >= n_test))
                p = jnp.where(open_.reshape((block,)+(1,)*(x.ndim-1)), p, jnp.zeros((), p.dtype))
            finite_correction = jnp.all(jnp.isfinite(p))
            p = jax.lax.cond(
                restart, lambda p: normalizer.orthogonalize(x, p, block),
                lambda p: subspace.orthogonalize(v, p, m), p)
            p = normalizer.constrain(p)
            p, rank = _whiten(p, normalizer)
            # A basis cannot exceed the vector-space dimension. Near/full
            # spectrum requests can have capacity < 2*block; retain only the
            # directions that fit after the optional Ritz restart.
            room = capacity-jnp.where(restart, block, m)
            rank = jnp.minimum(rank, jnp.maximum(0, room)).astype(jnp.int32)
            row_idx = jnp.arange(block, dtype=jnp.int32).reshape((block,) + (1,) * (p.ndim - 1))
            p_live = jnp.where(row_idx < rank, p, jnp.zeros((), p.dtype))
            hp = _active_blocks(rank, block, jnp.zeros_like(p),
                                lambda i, w, hp: _put(hp, apply_h(data, _take(p_live, i, w)), i),
                                constrain=normalizer.constrain)
            hp = jnp.where(row_idx < rank, hp, jnp.zeros((), hp.dtype))
            return normalizer.constrain(p), normalizer.constrain(hp), rank, finite_correction & jnp.all(jnp.isfinite(hp))

        p, hp, rank, finite_correction = jax.lax.cond(
            status == RUNNING, correction,
            lambda _: (normalizer.constrain(jnp.zeros_like(x)), normalizer.constrain(jnp.zeros_like(x)), jnp.int32(0), jnp.bool_(True)), None)
        p, hp = normalizer.constrain(p), normalizer.constrain(hp)
        # These operations alias the capacity buffers. Carrying them through
        # lax.cond generated full-capacity copies even in the identity branch.
        reset_count = jnp.where(restart, block, 0).astype(jnp.int32)
        base = jnp.where(restart, block, m).astype(jnp.int32)
        v, hv = subspace.store(v, hv, x, hx, 0, reset_count)
        h = jax.lax.cond(
            restart,
            lambda h_: subspace.project(v, hv, base, h_, jnp.int32(0), reset_count),
            lambda h_: h_,
            h,
        )
        v, hv = subspace.store(v, hv, p, hp, base, rank)
        h = jax.lax.cond(
            rank > 0,
            lambda h_: subspace.project(v, hv, base+rank, h_, base, rank),
            lambda h_: h_,
            h,
        )
        status = jnp.where((status == RUNNING) & (rank == 0), NO_DIRECTIONS, status)
        status = jnp.where(finite_correction, status, NONFINITE).astype(jnp.int32)
        it_next = st.iterations + 1
        mv_next = st.matvecs + rank
        if progress_holder is not None:
            from runtime.jax_support import jit_debug_callback, jit_debug_callback_safe
            if jit_debug_callback_safe():
                n_conv = jnp.sum(passes[:n_test]).astype(jnp.int32)
                def _emit_progress(it_v, nc_v, wr_v, mv_v, st_v):
                    fn = progress_holder[0]
                    if fn is not None:
                        fn(it_v, nc_v, wr_v, mv_v, st_v)
                jit_debug_callback(_emit_progress, it_next, n_conv, worst, mv_next, status)
        return _State(v, hv, h, base+rank, it_next, status, x, e, norms,
                      mv_next, st.restarts+restart.astype(jnp.int32), best, stalled)
    return step


def plan_davidson(apply_h, precondition, *, n_eig, capacity, vector_shape, vector_sharding=None,
                  lock_converged=False, n_converge=None, margin_lock=1.0,
                  enable_progress: bool = False):
    """Plan a complex128 local solver before solver compilation.

    ``apply_h(data, vectors)`` preserves ``(rows, *vector_shape)`` and must
    accept full blocks and power-of-two tail widths. ``precondition(data,
    residuals, eigenvalues, vectors)`` returns a full correction block.
    Both must be JAX-traceable. Distributed vectors use synchronized collective
    iterations; independent k-points use separate local plans.

    Capacity is capped at ``prod(vector_shape)``: more independent vectors
    cannot exist. It must cover ``min(2*n_eig, prod(vector_shape))``; no
    iteration changes an array shape.
    There is no hidden default capacity or persistent compilation cache.
    The service resolves CUDA active BLAS or the CPU compatibility provider.
    ``lock_converged`` turns on soft locking and ``n_converge`` (``<= n_eig``) stops on
    the lowest roots only (:func:`_make_step`); both default to the old behaviour.
    """
    if not isinstance(n_eig, int) or not isinstance(capacity, int):
        raise TypeError('n_eig and capacity must be Python integers')
    vector_shape = tuple(vector_shape)
    if not vector_shape or any(not isinstance(n, int) or n < 1 for n in vector_shape):
        raise ValueError('vector_shape must contain positive Python integers')
    dimension = prod(vector_shape)
    capacity = min(capacity, dimension)
    if not 1 <= n_eig <= dimension or capacity < min(2*n_eig, dimension):
        raise ValueError('require 1 <= n_eig <= vector size and capacity >= min(2*n_eig, vector size)')
    if n_converge is not None and not (isinstance(n_converge, int) and 1 <= n_converge <= n_eig):
        raise ValueError('n_converge must be a Python integer with 1 <= n_converge <= n_eig')
    if not float(margin_lock) >= 1.0:
        raise ValueError('margin_lock must be >= 1 (a multiple of the tolerance)')
    subspace = plan_subspace(capacity=capacity, n_eig=n_eig, vector_sharding=vector_sharding)
    normalizer = plan_subspace(capacity=n_eig, n_eig=n_eig, vector_sharding=vector_sharding)
    block = n_eig
    progress_holder = [None] if enable_progress else None

    def solve(data, initial, tolerance=1e-8, max_iterations=100, stall_patience=0):
        if initial.shape != (block,)+vector_shape or initial.dtype != jnp.complex128:
            raise ValueError('initial shape/dtype differs from the declared complex128 plan')
        if jnp.ndim(tolerance) != 0 or jnp.ndim(max_iterations) != 0:
            raise ValueError('tolerance and max_iterations must be scalars')
        if not jnp.issubdtype(jnp.asarray(max_iterations).dtype, jnp.integer):
            raise TypeError('max_iterations must be an integer')
        x, rank = _whiten(initial, normalizer)
        # A deficient seed is refused; do not apply H to its zero tail.
        hx = normalizer.constrain(jax.lax.cond(
            rank == block, lambda x: normalizer.constrain(apply_h(data, x)),
            lambda x: normalizer.constrain(jnp.zeros_like(x)), x))
        v = jnp.zeros((capacity,)+vector_shape, x.dtype)
        if vector_sharding is not None:
            v = jax.lax.with_sharding_constraint(v, vector_sharding)
            x = jax.lax.with_sharding_constraint(x, vector_sharding)
            hx = jax.lax.with_sharding_constraint(hx, vector_sharding)
        v, hv = subspace.store(v, jnp.zeros_like(v), x, hx, 0, block)
        h = subspace.project(v, hv, block, jnp.zeros((capacity, capacity), x.dtype), 0, block)
        status = jnp.where(rank != block, BAD_INITIAL,
                           jnp.where(max_iterations <= 0, ITERATION_LIMIT, RUNNING))
        status = jnp.where(jnp.isfinite(tolerance) & (tolerance > 0), status, BAD_TOLERANCE)
        status = jnp.where(jnp.all(jnp.isfinite(initial)) & jnp.all(jnp.isfinite(hx)), status, NONFINITE).astype(jnp.int32)
        state = _State(v, hv, h, jnp.int32(block), jnp.int32(0), status, x,
                       jnp.zeros(block), jnp.full(block, jnp.inf), jnp.where(rank == block, block, 0).astype(jnp.int32), jnp.int32(0), jnp.asarray(jnp.inf), jnp.int32(0))
        result = jax.lax.while_loop(
            lambda st: (st.status == RUNNING) & (st.iterations < max_iterations),
            _make_step(apply_h, precondition, subspace, normalizer, block, capacity, data, tolerance, max_iterations, stall_patience,
                       lock_converged=lock_converged, n_converge=n_converge,
                       margin_lock=margin_lock, progress_holder=progress_holder), state)
        info = DavidsonInfo(result.status, result.iterations, result.matvecs,
                            result.restarts, result.size, result.residuals)
        return result.values, result.vectors, info

    if vector_sharding is not None:
        # Constrain persistent allocations inside the compiled function; only
        # the small projected matrices and convergence scalars are replicated.
        solve = jax.jit(solve)
    else:
        solve = jax.jit(solve, in_shardings=jax.sharding.SingleDeviceSharding(jax.local_devices()[0]))
    return DavidsonPlan(
        n_eig, capacity, vector_shape, subspace, normalizer, solve,
        _progress_holder=((progress_holder,) if progress_holder is not None else ()),
    )


def plan_local_davidson(apply_h, precondition, *, n_eig, capacity, vector_shape,
                        enable_progress: bool = False):
    """One-device specialization of :func:`plan_davidson` (same algorithm)."""
    return plan_davidson(apply_h, precondition, n_eig=n_eig,
                         capacity=capacity, vector_shape=vector_shape,
                         enable_progress=enable_progress)
