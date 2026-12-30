"""Non-negative SPD quadratics with principal systems on distributed faces."""
from __future__ import annotations

from functools import lru_cache
import weakref
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from lxkit import (device_put_process_local, device_put_process_local_cached,
                   memory, ordered_psum)
from distrib_la._result_check import _DeferredContextJit, checked_program
from distrib_la.blocks import face_diagonal_mask
from distrib_la.local_lu import solve_local, solve_local_hpd_or_lu
from distrib_la.plan import plan, _exchange, ensure_sharding
from distrib_la.resolve import resolve_backend, mesh_platform
from distrib_la.workspace import local_lu_workspace, lu_workspace_query, provider_contexts


_LOWER_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: Small-matrix ceiling (matching ``isdf.galerkin._LOEWDIN_LOCAL_MAX_N``) below
#: which ``solve_nonnegative_quadratic`` routes to ``_local_fused`` on every
#: platform (CUDA, ROCm, CPU) unless ``LORRAX_FORCE_DISTRIBUTED_LA`` is set.
_LOCAL_FUSED_MAX_N = 64

#: Minimum diagonal pivot accepted from Cholesky on unit-diagonal scaled SPD
#: principal blocks before falling back to pivoted LU inside ``lax.cond``.
_CHOL_DIAG_MIN = 1e-12


def _solve_spd_local(system, rhs):
    """Cholesky-first solve for unit-diagonal SPD ``system @ x = rhs`` with LU fallback."""
    return solve_local_hpd_or_lu(
        system, rhs,
        check_hermitian=False,
        min_diag_rel=_CHOL_DIAG_MIN,
        lu_fn=solve_local,
    )


def _operand_sig(operands):
    sig = []
    for o in operands:
        sh = getattr(o, "sharding", None)
        sh = getattr(sh, "sharding", sh)
        sig.append((tuple(int(d) for d in o.shape), str(o.dtype), sh))
    return tuple(sig)


def _cached_executable(fn, operands, label):
    """Compile ``fn`` once per ``(fn, operand signature)`` and retain ``(executable, new_bytes)``."""
    sig = _operand_sig(operands)
    try:
        bucket = _LOWER_CACHE.get(fn)
        if bucket is not None and sig in bucket:
            return bucket[sig]
    except TypeError:
        bucket = None
    executable = fn.lower(*operands).compile()
    analysis = executable.memory_analysis()
    if analysis is None:
        raise RuntimeError(f"{label}: compiler returned no memory price")
    new = (int(analysis.output_size_in_bytes) + int(analysis.temp_size_in_bytes)
           - int(analysis.alias_size_in_bytes))
    try:
        bucket = _LOWER_CACHE.setdefault(fn, {})
        if len(bucket) >= 16:
            bucket.pop(next(iter(bucket)))
        bucket[sig] = (executable, new)
    except TypeError:
        pass
    return executable, new


def _lower(fn, operands, mesh, label, *, linear=None, agree=False):
    """Compile (cached) and price the complete program plus its native workspace."""
    executable, new = _cached_executable(fn, operands, label)
    vendor, outside = 0, provider_contexts(linear) if linear is not None else memory.Term()
    if linear is not None and mesh_platform(mesh) == 'CUDA':
        n = int(operands[0].shape[0])
        if linear.backend == 'one_device':
            vendor = local_lu_workspace(mesh, n, operands[0].dtype)
        else:
            # One RHS column per rank leaves exactly one getrs chunk, so
            # the native query is cap-independent; no cap state is posted.
            vendor = lu_workspace_query(mesh, n, int(mesh.shape['y']), operands[0].dtype, 0, linear.budget_bytes)
    if agree:
        # Positive metadata only: the shared budget hook rejects negative values.
        figures = _exchange(f'nonnegative/{linear.backend}/{operands[0].shape[0]}',
                            dict(xla=max(0, new), vendor=vendor))
        new = max(row['xla'] for row in figures)
        vendor = max(row['vendor'] for row in figures)
    price = memory.Price(
        xla=(memory.Term(max(0, new), source='compiled one-system principal program')
             if linear is not None and linear.backend == 'one_device' else
             memory.Term(0.0, max(0, new) * int(mesh.size), 'compiled principal-pivot program')),
        vendor=memory.Term(float(vendor), source='native LU workspace query'),
        outside=outside, ranks=int(mesh.size), label=label,
        whole=(int(operands[0].shape[0]) if linear is not None
               and linear.backend == 'one_device' and mesh_platform(mesh) == 'CUDA' else 0))
    run = (lambda *args: fn.finish(args, executable(*args))) if hasattr(fn, 'finish') else executable
    return run, price


@lru_cache(maxsize=8)
def _programs(mesh, n, n_logical, linear):
    """Minimal principal-system solver bundle retained for :func:`_principal` admission."""
    face = NamedSharding(mesh, P("x", "y"))
    rows = NamedSharding(mesh, P("x"))
    nrhs = int(mesh.shape["y"])

    def solve(h, c, free):
        system = jnp.where(free[:, None] & free[None, :], h, 0.0)
        system = system + jnp.diag((~free).astype(h.dtype))
        rhs = jnp.broadcast_to(jnp.where(free, c, 0.0)[:, None], (n, nrhs))
        return linear.batched(system[None], rhs[None])[0, :, 0]

    return (
        None,
        checked_program(solve, mesh, rows, in_shardings=(face, rows, rows)),
    )


def _principal(mesh, n, n_logical, linear, operands, programs):
    """Admit the complete first provider with a real, lazily priced mesh backup."""
    label = 'nonnegative quadratic principal solve'
    run, price = _lower(programs[1], operands, mesh, label, linear=linear,
                        agree=linear.backend == 'one_device')
    held = {linear.backend: (run, programs)}

    def backup():
        backend = resolve_backend('solve_lu', 'distributed', mesh, n=n, size_route=False)
        other = plan('solve_lu', mesh, backend=backend, n=n, batched_route='auto')
        bundle = _programs(mesh, n, n_logical, other)
        run, price = _lower(bundle[1], operands, mesh, label, linear=other, agree=True)
        held['distributed face'] = (run, bundle)
        return price

    routes = [(linear.backend, price)]
    if linear.backend == 'one_device':
        routes.append(('distributed face', backup))
    room = memory.room()
    if linear.backend == 'one_device' and price.bytes() > room:
        # A whole matrix is eligible only within the planning room.
        routes = [('distributed face', backup())]
    chosen = memory.admit(label, routes, room)
    run, bundle = held[chosen]
    return run, *bundle[2:]


def _raw_batched_solve_lu(linear, mesh, n: int, one_tile: bool):
    """Trace-safe single-system LU solve for ``lax.while_loop`` (zero host callbacks).

    The active-set loop itself certifies exact KKT residual ``||H z - c||_inf``
    and finiteness on every pivot, so inner solves avoid per-iteration host
    callbacks and redundant random-probe sketches.
    """
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    if getattr(linear, "batched_route", None) == "batch_reshard" or getattr(linear, "is_native", False):
        def _solve_reshard(a3, b3):
            return linear._batch_reshard((a3, b3), {})
        return _solve_reshard
    entry_fn = getattr(linear, "_entry", None)
    if entry_fn is not None:
        many, post = entry_fn("many", rounds=1)
        raw_call = getattr(many, "_raw_call", None)
        if raw_call is not None:
            extra = {"one_tile": bool(one_tile)} if getattr(linear, "backend", None) == "cusolvermp" else {}

            def _solve_raw(a3, b3):
                out = raw_call(ensure_sharding(a3, face3), ensure_sharding(b3, face3),
                               mesh=mesh, **extra)
                return post(linear.backend, *out) if post is not None else out

            return _solve_raw
    return lambda a3, b3: linear.batched(a3, b3)


def _raw_batched_solve_spd(linear, mesh, n: int, one_tile: bool):
    """Cholesky-first trace-safe distributed SPD solve with automatic LU fallback.

    On ``native2d`` (pure-JAX 2D blocked Cholesky + ``potrs``, which returns NaN
    rather than throwing on non-PD blocks), factors ``L L^T = A`` with 2x fewer
    flops and O(n/b) vs O(n) collectives, falling back inside ``lax.cond`` to
    :func:`_raw_batched_solve_lu` if any entry of ``L`` is non-finite or near
    singular.  Vendor FFI LU plans (``cusolvermp`` / ``scalapack``) remain on
    ``solve_lu`` because ``cusolverMpPotrf`` aborts with an FFI error on
    ``info != 0`` rather than returning NaN and carries separate workspace pricing.
    """
    raw_lu = _raw_batched_solve_lu(linear, mesh, n, one_tile)
    if getattr(linear, "backend", None) != "native2d":
        return raw_lu
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    from distrib_la.block_inverse import _max_leaf_n, block_cholesky_factor, block_potrs

    # Use 2x2 block-cyclic Cholesky + potrs on square meshes when recursion depth d <= 2
    # (preventing exponential trace unrolling inside while_loop); fall back to _native2d otherwise.
    use_block = (px == py) and (int(n) <= 4 * _max_leaf_n(jnp.float64, px))
    if not use_block:
        from distrib_la._native2d import (
            batched_distributed_potrs as native2d_potrs,
            cholesky as native2d_cholesky,
        )

    face3 = NamedSharding(mesh, P(None, "x", "y"))
    replicated = NamedSharding(mesh, P())

    def _solve_native2d_spd(a3, b3):
        a3_sh = ensure_sharding(a3, face3)
        b3_sh = ensure_sharding(b3, face3)
        chol3 = (
            block_cholesky_factor(a3_sh, mesh=mesh)
            if use_block else native2d_cholesky(a3_sh, mesh=mesh)
        )
        chol_ok = jax.lax.with_sharding_constraint(
            jnp.all(jnp.isfinite(chol3))
            & jnp.all(jnp.diagonal(chol3, axis1=-2, axis2=-1) > jnp.asarray(_CHOL_DIAG_MIN, dtype=chol3.dtype)),
            replicated,
        )
        return jax.lax.cond(
            chol_ok,
            lambda _: (block_potrs(chol3, b3_sh, mesh=mesh) if use_block
                       else native2d_potrs(chol3, b3_sh, mesh=mesh)),
            lambda _: raw_lu(a3_sh, b3_sh),
            operand=None,
        )

    return _solve_native2d_spd


@lru_cache(maxsize=8)
def _fused_program(mesh, n, n_logical, linear, one_tile=False, *, use_local: bool = False):
    """Single cached active-set NNLS executable (``normalize -> while_loop -> finish``).

    Zero per-pivot host syncs and one compiled program across all active-set
    pivots and ``maxiter`` values (``maxiter`` is a traced ``int32`` scalar).
    When ``use_local=True``, ``linear is None``, or ``linear.backend == 'one_device'``,
    gathers the fitting matrix once, runs the entire principal-pivot
    ``lax.while_loop`` locally on rank-(0,0) via ``solve_local`` (zero
    collectives inside the loop), and broadcasts the final vector and status
    once via ``ordered_psum`` for bit-identical cross-rank consensus.
    Distributed backends keep ``H`` strictly sharded on ``P('x','y')`` and wrap
    the executable with ``_DeferredContextJit`` so pricing never opens vendor
    contexts prematurely.
    """
    face = NamedSharding(mesh, P("x", "y"))
    rows = NamedSharding(mesh, P("x"))
    replicated = NamedSharding(mesh, P())
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nrhs = py

    if use_local or linear is None or getattr(linear, "backend", None) == "one_device":
        def _local_fused(a_loc, b_loc, maxiter_i32):
            a_full = a_loc
            if px > 1:
                a_full = jax.lax.all_gather(a_full, "x", axis=0, tiled=True)
            if py > 1:
                a_full = jnp.swapaxes(
                    jax.lax.all_gather(jnp.swapaxes(a_full, 0, 1), "y", axis=0, tiled=True),
                    0, 1,
                )
            b_full = jax.lax.all_gather(b_loc, "x", axis=0, tiled=True) if px > 1 else b_loc

            def _run_r0(ops):
                a_m, b_v, max_it = ops
                idx_n = jnp.arange(n, dtype=jnp.int32)
                logical = idx_n < n_logical
                diagonal = jnp.diag(a_m)
                diag_ok = jnp.all(jnp.where(logical, (diagonal > 0.0) & jnp.isfinite(diagonal), True))
                safe_diag = jnp.where(
                    logical & (diagonal > 0.0) & jnp.isfinite(diagonal), diagonal, 1.0
                )
                scale = jnp.sqrt(safe_diag)
                h = a_m / scale[:, None] / scale[None, :]
                h = jnp.where(logical[:, None] & logical[None, :], h, 0.0)
                eye_mask = idx_n[:, None] == idx_n[None, :]
                h = jnp.where(eye_mask & (~logical[:, None]), jnp.ones((), a_m.dtype), h)
                c = jnp.where(logical, b_v / scale, 0.0)
                valid = diag_ok & jnp.all(jnp.isfinite(h)) & jnp.all(jnp.isfinite(c))
                free0 = logical & (c > 0.0)
                eps = jnp.finfo(h.dtype).eps
                tiny = jnp.finfo(h.dtype).tiny

                def cond_fn(carry):
                    it, _free, _z, _best, _pat, done, failed, _cnt, _res = carry
                    return valid & (~done) & (~failed) & (it < max_it)

                def body_fn(carry):
                    it, free, _z, best, pat, _done, _failed, _cnt, _res = carry
                    system = jnp.where(free[:, None] & free[None, :], h, 0.0)
                    system = jnp.where(eye_mask & (~free[:, None]), jnp.ones((), h.dtype), system)
                    rhs = jnp.where(free, c, 0.0)
                    z_new = _solve_spd_local(system, rhs)
                    hz = h @ z_new
                    gradient = hz - c
                    xtol = 64 * n_logical * eps * jnp.maximum(tiny, jnp.max(jnp.abs(z_new)))
                    gtol = 64 * n_logical * eps * jnp.maximum(
                        tiny, jnp.maximum(jnp.max(jnp.abs(c)), jnp.max(jnp.abs(hz)))
                    )
                    bad = logical & jnp.where(free, z_new < -xtol, gradient < -gtol)
                    residual = jnp.max(jnp.where(free, jnp.abs(gradient), 0.0))
                    finite = jnp.all(jnp.isfinite(z_new)) & jnp.all(jnp.isfinite(gradient))
                    res_ratio = (residual / jnp.maximum(gtol, tiny)).astype(h.dtype)
                    count = jnp.sum(bad).astype(jnp.int32)
                    step_failed = (~finite) | (~jnp.isfinite(res_ratio)) | (res_ratio > 32.0)
                    step_done = (~step_failed) & (count == 0)

                    improved = count < best
                    has_pat = pat > 0
                    best_next = jnp.where(improved, count, best)
                    pat_next = jnp.where(
                        improved,
                        jnp.int32(3),
                        jnp.where(has_pat, pat - jnp.int32(1), jnp.int32(0)),
                    )
                    use_block = improved | has_pat
                    last_idx = jnp.max(jnp.where(bad, idx_n, jnp.int32(-1)))
                    flip = jnp.where(use_block, bad, idx_n == last_idx)
                    free_next = jnp.where(step_done | step_failed, free, logical & (free ^ flip))
                    return (
                        it + jnp.int32(1),
                        free_next,
                        z_new,
                        best_next,
                        pat_next,
                        step_done,
                        step_failed,
                        count,
                        res_ratio,
                    )

                init = (
                    jnp.int32(0),
                    free0,
                    jnp.zeros((n,), dtype=c.dtype),
                    jnp.int32(n_logical + 1),
                    jnp.int32(3),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    jnp.int32(n_logical),
                    jnp.asarray(0.0, dtype=h.dtype),
                )
                _it, free_fin, z_fin, _best, _pat, done, failed, count, res_ratio = jax.lax.while_loop(
                    cond_fn, body_fn, init
                )
                x_full = jnp.where(logical & done & free_fin, jnp.maximum(z_fin, 0.0) / scale, 0.0)
                status = jnp.stack([
                    valid.astype(jnp.float64),
                    done.astype(jnp.float64),
                    failed.astype(jnp.float64),
                    count.astype(jnp.float64),
                    res_ratio.astype(jnp.float64),
                ])
                return x_full, status

            if px * py == 1:
                return _run_r0((a_full, b_full, maxiter_i32))

            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)

            def _skip_other(_ops):
                return jnp.zeros((n,), dtype=b_full.dtype), jnp.zeros((5,), dtype=jnp.float64)

            x_r0, st_r0 = jax.lax.cond(is_r0, _run_r0, _skip_other, (a_full, b_full, maxiter_i32))
            x_full, status = ordered_psum((x_r0, st_r0), ("x", "y"))
            if px > 1:
                m_loc = n // px
                x_loc = jax.lax.dynamic_slice_in_dim(
                    x_full, jax.lax.axis_index("x") * m_loc, m_loc, axis=0
                )
            else:
                x_loc = x_full
            return x_loc, status

        mapped = jax.shard_map(
            _local_fused,
            mesh=mesh,
            in_specs=(P("x", "y"), P("x"), P()),
            out_specs=(P("x"), P()),
            check_vma=False,
        )
        return jax.jit(
            mapped,
            in_shardings=(face, rows, replicated),
            out_shardings=(rows, replicated),
        )

    face3 = NamedSharding(mesh, P(None, "x", "y"))
    raw_solve = _raw_batched_solve_spd(linear, mesh, n, bool(one_tile))

    def _set_inactive_diag_local(mat_loc, active_x):
        on_diag = face_diagonal_mask(int(mat_loc.shape[0]), int(mat_loc.shape[1]))
        return jnp.where(on_diag & (~active_x)[:, None], jnp.asarray(1.0, dtype=mat_loc.dtype), mat_loc)

    _set_inactive_diag = jax.shard_map(
        _set_inactive_diag_local,
        mesh=mesh,
        in_specs=(P("x", "y"), P("x")),
        out_specs=P("x", "y"),
        check_vma=False,
    )

    def _dist_fused(a, b, maxiter_i32):
        idx_n = jnp.arange(n, dtype=jnp.int32)
        logical = jax.lax.with_sharding_constraint(idx_n < n_logical, rows)
        diagonal = jax.lax.with_sharding_constraint(jnp.diag(a), rows)
        diag_ok = jnp.all(jnp.where(logical, (diagonal > 0.0) & jnp.isfinite(diagonal), True))
        safe_diag = jnp.where(
            logical & (diagonal > 0.0) & jnp.isfinite(diagonal), diagonal, 1.0
        )
        scale = jax.lax.with_sharding_constraint(jnp.sqrt(safe_diag), rows)
        h = a / scale[:, None] / scale[None, :]
        h = jax.lax.with_sharding_constraint(jnp.where(logical[:, None] & logical[None, :], h, 0.0), face)
        h = jax.lax.with_sharding_constraint(_set_inactive_diag(h, logical), face)
        c = jax.lax.with_sharding_constraint(jnp.where(logical, b / scale, 0.0), rows)
        valid = diag_ok & jnp.all(jnp.isfinite(h)) & jnp.all(jnp.isfinite(c))
        valid = jax.lax.with_sharding_constraint(valid, replicated)
        free0 = jax.lax.with_sharding_constraint(logical & (c > 0.0), rows)
        eps = jnp.finfo(h.dtype).eps
        tiny = jnp.finfo(h.dtype).tiny

        def cond_fn(carry):
            it, _free, _z, _best, _pat, done, failed, _cnt, _res = carry
            return valid & (~done) & (~failed) & (it < maxiter_i32)

        def body_fn(carry):
            it, free, _z, best, pat, _done, _failed, _cnt, _res = carry
            system = jax.lax.with_sharding_constraint(jnp.where(free[:, None] & free[None, :], h, 0.0), face)
            system = jax.lax.with_sharding_constraint(_set_inactive_diag(system, free), face)
            rhs = jnp.broadcast_to(jnp.where(free, c, 0.0)[:, None], (n, nrhs))
            rhs = jax.lax.with_sharding_constraint(rhs, face)
            z_new = raw_solve(
                jax.lax.with_sharding_constraint(system[None], face3),
                jax.lax.with_sharding_constraint(rhs[None], face3),
            )[0, :, 0]
            z_new = jax.lax.with_sharding_constraint(z_new, rows)
            hz = jax.lax.with_sharding_constraint(h @ z_new, rows)
            gradient = hz - c
            xtol = 64 * n_logical * eps * jnp.maximum(tiny, jnp.max(jnp.abs(z_new)))
            gtol = 64 * n_logical * eps * jnp.maximum(
                tiny, jnp.maximum(jnp.max(jnp.abs(c)), jnp.max(jnp.abs(hz)))
            )
            bad = logical & jnp.where(free, z_new < -xtol, gradient < -gtol)
            residual = jnp.max(jnp.where(free, jnp.abs(gradient), 0.0))
            finite = jnp.all(jnp.isfinite(z_new)) & jnp.all(jnp.isfinite(gradient))
            res_ratio = (residual / jnp.maximum(gtol, tiny)).astype(h.dtype)
            count = jnp.sum(bad).astype(jnp.int32)
            step_failed = (~finite) | (~jnp.isfinite(res_ratio)) | (res_ratio > 32.0)
            step_done = (~step_failed) & (count == 0)

            improved = count < best
            has_pat = pat > 0
            best_next = jnp.where(improved, count, best)
            pat_next = jnp.where(
                improved,
                jnp.int32(3),
                jnp.where(has_pat, pat - jnp.int32(1), jnp.int32(0)),
            )
            use_block = improved | has_pat
            last_idx = jnp.max(jnp.where(bad, idx_n, jnp.int32(-1)))
            flip = jnp.where(use_block, bad, idx_n == last_idx)
            free_next = jax.lax.with_sharding_constraint(
                jnp.where(step_done | step_failed, free, logical & (free ^ flip)),
                rows,
            )
            return (
                jax.lax.with_sharding_constraint(it + jnp.int32(1), replicated),
                free_next,
                z_new,
                jax.lax.with_sharding_constraint(best_next, replicated),
                jax.lax.with_sharding_constraint(pat_next, replicated),
                jax.lax.with_sharding_constraint(step_done, replicated),
                jax.lax.with_sharding_constraint(step_failed, replicated),
                jax.lax.with_sharding_constraint(count, replicated),
                jax.lax.with_sharding_constraint(res_ratio, replicated),
            )

        init = (
            jax.lax.with_sharding_constraint(jnp.int32(0), replicated),
            free0,
            jax.lax.with_sharding_constraint(jnp.zeros((n,), dtype=c.dtype), rows),
            jax.lax.with_sharding_constraint(jnp.int32(n_logical + 1), replicated),
            jax.lax.with_sharding_constraint(jnp.int32(3), replicated),
            jax.lax.with_sharding_constraint(jnp.bool_(False), replicated),
            jax.lax.with_sharding_constraint(jnp.bool_(False), replicated),
            jax.lax.with_sharding_constraint(jnp.int32(n_logical), replicated),
            jax.lax.with_sharding_constraint(jnp.asarray(0.0, dtype=h.dtype), replicated),
        )
        _it, free_fin, z_fin, _best, _pat, done, failed, count, res_ratio = jax.lax.while_loop(
            cond_fn, body_fn, init
        )
        x_out = jnp.where(logical & done & free_fin, jnp.maximum(z_fin, 0.0) / scale, 0.0)
        status = jnp.stack([
            valid.astype(jnp.float64),
            done.astype(jnp.float64),
            failed.astype(jnp.float64),
            count.astype(jnp.float64),
            res_ratio.astype(jnp.float64),
        ])
        return x_out, status

    jitted = jax.jit(
        _dist_fused,
        in_shardings=(face, rows, replicated),
        out_shardings=(rows, replicated),
    )
    return _DeferredContextJit(jitted)


def _admit_fused_local_floor_bytes(mesh, n: int, dtype, local_linear) -> int:
    """Zero-compile analytic lower bound on local fused active-set bytes per rank."""
    item = int(np.dtype(dtype).itemsize)
    cuda_lu_ws = (
        int(local_lu_workspace(mesh, int(n), dtype))
        if (local_linear is not None
            and getattr(local_linear, "backend", None) == "one_device"
            and mesh_platform(mesh) == "CUDA")
        else 0
    )
    return 2 * item * int(n) * int(n) + cuda_lu_ws


def _admit_fused(mesh, n, n_logical, linear, operands, *, use_local: bool = False,
                 room: int | None = None):
    """Admit the fused active-set program with a real, lazily priced mesh backup."""
    label = "nonnegative quadratic principal solve"
    room = memory.room() if room is None else int(room)
    is_local = bool(use_local) or linear is None or getattr(linear, "backend", None) == "one_device"
    if is_local:
        local_linear = None if use_local else linear
        held: dict = {}

        def backup():
            backend = resolve_backend("solve_lu", "distributed", mesh, n=n, size_route=False)
            other = plan("solve_lu", mesh, backend=backend, n=n, batched_route="auto")
            other_one_tile = (
                bool(other.lu_one_tile(n)) if getattr(other, "backend", None) == "cusolvermp" else False
            )
            other_fn = _fused_program(mesh, n, n_logical, other, other_one_tile)
            other_run, other_price = _lower(other_fn, operands, mesh, label, linear=other, agree=True)
            held["distributed face"] = other_run
            return other_price

        if (
            int(mesh.size) > 1
            and operands
            and _admit_fused_local_floor_bytes(mesh, n, operands[0].dtype, local_linear) > room
        ):
            routes = [("distributed face", backup())]
        else:
            fn = _fused_program(mesh, n, n_logical, None, False, use_local=True)
            agree_local = (local_linear is not None and local_linear.backend == "one_device")
            run, price = _lower(fn, operands, mesh, label, linear=local_linear, agree=agree_local)
            route_name = "local_fused" if (use_local or local_linear is None) else local_linear.backend
            held[route_name] = run
            routes = [(route_name, price), ("distributed face", backup)]
            if price.bytes() > room:
                routes = [("distributed face", backup())]
        chosen = memory.admit(label, routes, room)
        return held[chosen]

    one_tile = bool(linear.lu_one_tile(n)) if getattr(linear, "backend", None) == "cusolvermp" else False
    fn = _fused_program(mesh, n, n_logical, linear, one_tile)
    run, price = _lower(fn, operands, mesh, label, linear=linear, agree=False)
    memory.admit(label, [(linear.backend, price)], room)
    return run


def solve_nonnegative_quadratic(a, b, *, mesh, n_logical, maxiter=None):
    """Minimize ``0.5*x.T@a@x - b.T@x`` with ``x >= 0``.

    Parameters
    ----------
    a : jax.Array
        Real float64 SPD ``(n_pad, n_pad)`` on ``P('x','y')``. Units are
        objective / x**2. Any regularization belongs to the caller.
    b : jax.Array
        Real float64 ``(n_pad,)`` on ``P('x')``, replicated along y. Units
        are objective / x.
    mesh : jax.sharding.Mesh
        The named x/y device mesh. Accelerator legs use their existing local
        capacity route where the complete program and native scratch fit;
        a whole-mesh LU is its lazy backup. No matrix is gathered to hosts.
    n_logical : int
        Physical variable count in ``[1,n_pad]``. Pad variables are fixed
        exactly to zero and are excluded from convergence checks.
    maxiter : int, optional
        Maximum principal solves; defaults to ``20*n_logical``. A failed
        solve or non-convergence raises instead of returning partial weights.

    Returns
    -------
    jax.Array
        Non-negative ``(n_pad,)`` solution on ``P('x')``, in x units.

    Notes
    -----
    The caller resolves the shared ``lxkit.memory`` run budget first.
    Positive diagonal scaling preserves the quadratic and its active set.
    Block principal pivots exchange variables with negative primal or dual
    values. Three unsuccessful block pivots switch to one variable per
    pivot until the violation count decreases. The entire active-set loop
    runs on device inside one fused ``lax.while_loop`` executable with zero
    per-pivot host syncs; only the final 5-scalar status leaves the mesh.
    """
    n, n_logical = int(a.shape[0]), int(n_logical)
    if (a.ndim != 2 or a.shape != (n, n) or b.shape != (n,)
            or a.dtype != np.dtype("float64") or b.dtype != a.dtype
            or not 0 < n_logical <= n):
        raise ValueError("nonnegative quadratic requires float64 square A, vector b, "
                         "and 0 < n_logical <= padded extent")
    if n % int(mesh.shape["x"]) or n % int(mesh.shape["y"]):
        raise ValueError("nonnegative quadratic extent must be mesh padded")
    maxiter = 20 * n_logical if maxiter is None else int(maxiter)
    if maxiter < 1:
        raise ValueError("nonnegative quadratic maxiter must be positive")
    face = NamedSharding(mesh, P("x", "y"))
    rows = NamedSharding(mesh, P("x"))
    rep = NamedSharding(mesh, P())
    if not isinstance(a, jax.Array):
        a = device_put_process_local(np.asarray(a, dtype=np.float64), face)
    if not isinstance(b, jax.Array):
        b = device_put_process_local(np.asarray(b, dtype=np.float64), rows)
    maxiter_dev = device_put_process_local_cached(np.int32(maxiter), rep)
    room = memory.room()
    from distrib_la import resolve as _resolve
    plat = _resolve.mesh_platform(mesh)
    use_local_small = (n <= _LOCAL_FUSED_MAX_N and not memory.force_distributed_la())
    import inspect as _inspect
    _plan_params = _inspect.signature(plan).parameters
    _nb_kw = (
        {"nb": 1}
        if ("nb" in _plan_params
            or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _plan_params.values()))
        else {}
    )
    if plat in ("CUDA", "ROCM"):
        backend = resolve_backend("solve_lu", "distributed", mesh, n=n, room=room, nb=1)
        linear = plan("solve_lu", mesh, backend=backend, n=n,
                      batched_route="auto", budget_bytes=room, **_nb_kw)
    elif use_local_small:
        linear = None
    else:
        linear = plan("solve_lu", mesh, backend="distributed", n=n,
                      batched_route="auto", budget_bytes=room, **_nb_kw)
    run = _admit_fused(
        mesh, n, n_logical, linear, (a, b, maxiter_dev),
        use_local=use_local_small, room=room,
    )
    x_out, status = run(a, b, maxiter_dev)
    valid_s, done_s, failed_s, count_s, res_s = np.asarray(status.addressable_data(0))
    if not bool(valid_s):
        raise ValueError("nonnegative quadratic requires finite data and positive diagonal")
    if bool(failed_s):
        raise RuntimeError("GATE nonnegative_quadratic: principal solve failed "
                           f"the KKT residual check ({float(res_s):g} tolerance units)")
    if not bool(done_s):
        raise RuntimeError("GATE nonnegative_quadratic: principal pivots did not "
                           f"converge after {maxiter} solves ({int(count_s)} KKT violations)")
    return x_out
