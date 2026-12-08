"""Host convenience API for the single planned Davidson implementation.

Use ``plan_davidson`` directly when operator arrays must change without a new
trace, or when composing the whole solve inside another JIT. This interface
resolves a plan from the initial vector geometry and reports its final status.
"""
from __future__ import annotations

import inspect
from math import prod
import time

import jax
import jax.numpy as jnp
import numpy as np

from common.collectives import gather_to_host
from common.log import get_logger
from solvers.davidson_fixed import (
    BAD_INITIAL, BAD_TOLERANCE, NONFINITE, CONVERGED, STALLED, plan_davidson,
)

# The measured Si clustered-band default; a capacity is still explicit in the
# composable API. See docs/architecture/iterative_eigensolvers.md for memory/conditioning policy.
DEFAULT_M_MAX_FACTOR = 10
log = get_logger(__name__)
TRACE_COUNTS: dict = {}
MATVEC_APPLICATIONS = [0]
LAST_RUN: dict = {}
#: Planned solvers kept by the caller's ``plan_key`` (one compile for a run of
#: same-shape solves whose operands are all arguments).  Small and process-local.
_PLANS: dict = {}
_PLANS_MAX = 8


def instrumentation_summary():
    return (f'[dav-instr] matvec applications (vectors): {MATVEC_APPLICATIONS[0]}\n'
            f'[dav-instr] solver traces: {sum(TRACE_COUNTS.values())}\n'
            '[dav-instr] history contains a final snapshot, not per-iteration host callbacks')


def _count_converged(conv, n_eig):
    return int(sum(bool(conv[i]) for i in range(n_eig)))


def _gather_replicated_tree(tree):
    """Fetch a pytree of small replicated outputs in one device-to-host sync."""
    leaves, treedef = jax.tree.flatten(tree)
    if all(getattr(x, "is_fully_addressable", True) for x in leaves):
        return treedef.unflatten([np.asarray(y) for y in jax.device_get(leaves)])
    if all(getattr(x, "is_fully_replicated", False) for x in leaves):
        shards = [x.addressable_data(0) for x in leaves]
        return treedef.unflatten([np.asarray(y) for y in jax.device_get(shards)])
    return jax.tree.map(gather_to_host, tree)


def _default_precond(r, eigenvalues):
    norms = jnp.sqrt(jnp.sum(jnp.abs(r)**2, axis=tuple(range(1, r.ndim))))
    return r/jnp.maximum(norms, 1e-30).reshape((r.shape[0],)+(1,)*(r.ndim-1))


def davidson(apply_H, *, n_eig, precond_fn=None, init_fn=None, X0=None,
             m_max=None, max_iter=100, tol=1e-8, stall_patience=20, verbose=True,
             data=None, lock_converged=False, n_converge=None, plan_key=None,
             margin_lock=1.0, progress_title: str | None = None,
             residual_scale: float = 1.0, residual_unit: str = "Ry",
             progress_details_fn=None):
    """Lowest Hermitian eigenpairs, using fixed-capacity active-only iteration.

    ``X0`` has shape ``(n_eig, *vector_shape)``; vector axes retain their
    NamedSharding. Capacity defaults to ``10*n_eig``, at least twice the
    requested roots, capped at the declared vector-space dimension. A two-
    or three-argument preconditioner is accepted.
    The third argument is the current Ritz vectors. When ``data`` is given,
    both callbacks take that explicit pytree as their first argument; use this
    form for distributed arrays so none is captured as a compiled constant.

    Convergence requires every true residual below ``tol*max(1,abs(e))``.
    ``stall_patience`` stops after that many iterations without a 1% reduction
    of the largest residual (zero disables it). Stalling is not convergence.
    Eigenvalues return on the host; eigenvectors preserve distributed storage.
    ``lock_converged`` stops correcting roots that already pass the test
    (soft locking: fewer H applications, same stopping rule).
    ``n_converge`` (``<= n_eig``) stops when the lowest ``n_converge`` roots pass;
    ``margin_lock`` (> 1) locks the others at that multiple of ``tol``;
    the others are margin roots.  ``None``: every root.
    ``plan_key`` (hashable) reuses the planned solver of an earlier call with the
    same key, so a run of solves compiles once.  The caller's key must fix
    everything static (operator and preconditioner programs, shapes, sharding,
    capacity); every device array must reach the solve through ``data``.
    ``LAST_RUN`` holds one final snapshot and an explicit termination status.
    """
    if X0 is None:
        if init_fn is None:
            raise ValueError('Provide either init_fn or X0')
        X0, _ = init_fn(apply_H if data is None else lambda v: apply_H(data, v), n_eig)
    initial = jnp.asarray(X0[:n_eig], dtype=jnp.complex128)
    capacity = min(prod(initial.shape[1:]),
                   max(int(m_max if m_max is not None else DEFAULT_M_MAX_FACTOR*n_eig), 2*n_eig))
    if precond_fn is None:
        precond_fn = _default_precond if data is None else lambda payload, r, e: _default_precond(r, e)
    # Inspect the callable without swallowing an internal TypeError during a
    # trace, which previously hid preconditioner defects as arity fallbacks.
    try:
        inspect.signature(precond_fn).bind(*((None,)* (3 if data is None else 4)))
        uses_x = True
    except TypeError:
        uses_x = False
    explicit_data = data is not None
    def precondition(payload, r, e, x):
        args = (payload, r, e) if explicit_data else (r, e)
        return precond_fn(*args, x) if uses_x else precond_fn(*args)
    def apply(payload, v):
        # Tally trace events here, not solver executions or shape visits.
        key = ('planned_H', v.shape)
        TRACE_COUNTS[key] = TRACE_COUNTS.get(key, 0)+1
        return apply_H(payload, v) if explicit_data else apply_H(v)
    sharding = initial.sharding if isinstance(initial.sharding, jax.sharding.NamedSharding) else None
    use_progress = progress_title is not None
    full_key = None if plan_key is None else (plan_key, n_eig, capacity, initial.shape[1:],
                                              sharding, bool(lock_converged), n_converge,
                                              float(margin_lock), use_progress)
    plan = _PLANS.get(full_key) if full_key is not None else None
    if plan is None:
        plan = plan_davidson(apply, precondition, n_eig=n_eig, capacity=capacity,
                             vector_shape=initial.shape[1:], vector_sharding=sharding,
                             lock_converged=lock_converged, n_converge=n_converge,
                             margin_lock=margin_lock, enable_progress=use_progress)
        if full_key is not None:
            if len(_PLANS) >= _PLANS_MAX:
                _PLANS.pop(next(iter(_PLANS)))
            _PLANS[full_key] = plan
    prog = None
    if use_progress:
        from common.progress import DavidsonProgress
        n_show = n_eig if n_converge is None else int(n_converge)
        prog = DavidsonProgress(
            n_eig=n_show, max_iter=int(max_iter), tol=float(tol),
            title=str(progress_title), residual_scale=float(residual_scale),
            residual_unit=str(residual_unit),
        )
        plan.set_progress(prog.update)
        prog.start()
    started = time.perf_counter()
    try:
        values, vectors, info = plan.solve(data if explicit_data else (), initial, tol, max_iter, stall_patience)
        values, (status, iterations, matvecs, restarts, active, residuals) = _gather_replicated_tree(
            (values, info))
    finally:
        if use_progress:
            plan.set_progress(None)
    status, iterations, matvecs = int(status), int(iterations), int(matvecs)
    MATVEC_APPLICATIONS[0] = matvecs
    LAST_RUN.clear()
    LAST_RUN.update(status=status, history_kind='final_snapshot', iter=[iterations],
                    mv=[matvecs], m=[int(active)], eig=[values.copy()],
                    res=[np.asarray(residuals)], t=[time.perf_counter()-started],
                    restarts=int(restarts))
    if prog is not None:
        details = ()
        if progress_details_fn is not None and status not in (BAD_INITIAL, BAD_TOLERANCE, NONFINITE):
            details = tuple(progress_details_fn(values, status, iterations, matvecs, int(restarts), residuals))
        prog.finish(details=details)
    if status == BAD_INITIAL:
        raise ValueError('davidson: initial subspace is rank deficient')
    if status == BAD_TOLERANCE:
        raise ValueError('davidson: tolerance must be finite and positive')
    if status == NONFINITE:
        raise FloatingPointError('davidson: nonfinite operator/preconditioner output')
    if verbose:
        n_test = n_eig if n_converge is None else int(n_converge)
        count = _count_converged(residuals < tol*np.maximum(1., np.abs(values)), n_test)
        label = 'Converged' if status == CONVERGED else 'STALLED' if status == STALLED else 'NOT CONVERGED'
        log.debug(f'Davidson: {label}; {count}/{n_test} roots, {iterations} iterations, '
                  f'{matvecs} matvecs, {int(restarts)} restarts; max residual={np.max(residuals[:n_test]):.3e}')
    return values, vectors
