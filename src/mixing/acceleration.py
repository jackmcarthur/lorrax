"""
Anderson and rCROP acceleration for the self-consistent loops.

These methods accelerate fixed-point iterations of the form:
    x^{(k+1)} = g(x^{(k)}) = x^{(k)} + f(x^{(k)})

where f(x) = 0 at the solution. In the context of GW self-consistency:
    x  ↔ Σ^{in}_{mnk}               (the iterate, kept in its own shape and layout)
    f(x) = Σ^{out}[x] - Σ^{in}[x]  (residual)

One method, host-driven (not jitted), because the residual function calls
pre-jitted pipelines: :func:`anderson_nojit` — Anderson type II, one map
evaluation per iteration; the SC loop (``gw.sc_iteration``) uses it.  (rCROP,
two evaluations per iteration, retired with its one caller, fixed-Sigma EQP2.)

References:
    Wan & Międlar, "On the Convergence of CROP-Anderson Acceleration Method"
"""

from __future__ import annotations

import os
from typing import Callable, NamedTuple

# Enable 64-bit precision before importing JAX
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
from jax import lax
from lxkit import device_put_process_local, ordered_psum, ordered_reduce
import jax.numpy as jnp
import numpy as np


# -----------------------------------------------------------------------------
# Result containers
# -----------------------------------------------------------------------------


class AccelerationResult(NamedTuple):
    """Result from an acceleration method."""

    x: jnp.ndarray  # Final iterate
    residual_norms: jnp.ndarray  # Residual norm at each iteration
    iterations: int  # Number of iterations performed
    converged: bool  # Whether tolerance was reached


class AndersonState(NamedTuple):
    """Everything :func:`anderson_nojit` carries from one evaluation to the next.

    ``X``/``F`` are the history stacks ``(m,) + shape`` in ring order
    (``head``, ``filled``) and ``(x, f)`` the newest pair; ``best`` is the
    evaluated pair of least residual, ``None`` when it lies in that window
    (the first minimum of ``res`` locates it); ``res`` holds every residual
    norm; ``fallback`` says whether the next step is the secant fallback.  The
    next iterate is a function of these alone, so a fresh process handed this
    state continues the same trajectory.
    """

    X: object
    F: object
    head: int
    filled: int
    x: object
    f: object
    best: tuple | None
    res: tuple
    fallback: bool


def _ensure_distrib_la():
    """Import top-level ``distrib_la`` (ensuring services are on sys.path)."""
    try:
        import distrib_la
        return distrib_la
    except ImportError:
        from ffi import _services
        _services.ensure_on_path()
        import distrib_la
        return distrib_la


def _pin_entry(v, entry_sharding):
    """Pin one history entry to the operand layout (identity if unsharded).

    Uses ``distrib_la.ensure_sharding`` for already-device arrays and
    ``lxkit.device_put_process_local`` for host arrays (zero raw
    ``jax.device_put`` calls, zero redundant reshards when layout matches).
    """
    if entry_sharding is None:
        return v
    if isinstance(v, jax.Array):
        if getattr(v, "sharding", None) == entry_sharding:
            return v
        return _ensure_distrib_la().ensure_sharding(v, entry_sharding)
    return device_put_process_local(v, entry_sharding)


def _spec_axes(spec) -> tuple:
    """Return every named mesh axis referenced in a ``PartitionSpec``."""
    out = []
    for entry in tuple(spec):
        if entry is None:
            continue
        out += list(entry) if isinstance(entry, (tuple, list)) else [entry]
    return tuple(out)


def _sharding_key(sharding):
    """Hashable cache key for a JAX sharding (or None)."""
    from jax.sharding import NamedSharding
    if isinstance(sharding, NamedSharding):
        return ("named", id(sharding.mesh), sharding.spec)
    return ("other", sharding)


_ANDERSON_STEP_CACHE: dict = {}
_ANDERSON_NORM_CACHE: dict = {}


def _get_anderson_norm_kernel(shape, dtype, entry_sharding, has_metric: bool):
    """Cached fixed-shape ``||f||_metric`` kernel (1 scalar host read, 0 recompiles)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    key = (tuple(int(s) for s in shape), str(dtype), _sharding_key(entry_sharding), bool(has_metric))
    fn = _ANDERSON_NORM_CACHE.get(key)
    if fn is not None:
        return fn
    if len(_ANDERSON_NORM_CACHE) >= 64:
        _ANDERSON_NORM_CACHE.clear()

    is_named = isinstance(entry_sharding, NamedSharding)
    mesh = entry_sharding.mesh if is_named else None
    entry_spec = entry_sharding.spec if is_named else None
    reduce_axes = (
        tuple(a for a in mesh.axis_names if a in _spec_axes(entry_spec))
        if is_named else ()
    )

    def _local_norm(f_loc, metric_loc):
        w = f_loc * metric_loc if has_metric else f_loc
        sq = jnp.sum(jnp.abs(w) ** 2)
        if reduce_axes:
            sq = ordered_psum(sq, reduce_axes)
        return jnp.sqrt(sq)

    if reduce_axes:
        metric_spec = entry_spec if has_metric else P()
        mapped = jax.shard_map(
            _local_norm,
            mesh=mesh,
            in_specs=(entry_spec, metric_spec),
            out_specs=P(),
            check_vma=False,
        )
        fn = jax.jit(mapped)
    elif is_named:
        fn = jax.jit(_local_norm, out_shardings=NamedSharding(mesh, P()))
    else:
        fn = jax.jit(_local_norm)

    _ANDERSON_NORM_CACHE[key] = fn
    return fn


def _get_anderson_step_kernel(
    m: int,
    shape,
    dtype,
    entry_sharding,
    has_metric: bool,
    cond_max: float = 1.0e12,
    *,
    donate: bool = True,
):
    """Single fixed-shape ``@jax.jit`` Anderson type-II step with on-device Gram solve.

    Eliminates per-iteration static ``jnp.roll`` recompiles, duplicate host-to-device
    metric copies, and sequential host syncs.  All history buffers (``Xhist``, ``Fhist``)
    and iterates (``x``, ``f``, ``best_x``, ``best_f``, ``metric``) remain sharded at
    ``entry_sharding`` (e.g. ``P(None, 'x', 'y')``) inside one ``shard_map``; the only
    cross-rank collective is one rank-ordered ``lxkit.ordered_psum`` of the ``O(m^2)``
    inner-product table (~3.5 KB at ``m = 20``), with zero all-gather of ``H`` or history.

    The Walker-Ni conditioning filter embeds any active subset ``U`` of the unit-column
    Gram matrix ``G`` into fixed shape ``(m, m)`` by setting inactive diagonal entries
    to ``1.0`` and inactive off-diagonals to ``0.0``.  Because every active diagonal entry
    of ``G`` equals ``1.0``, ``tr(G_U) = |U|`` implies ``lambda_min(G_U) <= 1 <= lambda_max(G_U)``,
    so the embedded matrix preserves ``(lambda_min, lambda_max)`` of ``G_U`` exactly and
    ``(M + 1e-12 I)^{-1} b_U`` recovers ``(G_U + 1e-12 I)^{-1} b_U`` on ``U`` and ``0``
    elsewhere.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P

    m_int = int(m)
    key = (
        m_int,
        tuple(int(s) for s in shape),
        str(dtype),
        _sharding_key(entry_sharding),
        bool(has_metric),
        float(cond_max),
        bool(donate),
    )
    fn = _ANDERSON_STEP_CACHE.get(key)
    if fn is not None:
        return fn
    if len(_ANDERSON_STEP_CACHE) >= 64:
        _ANDERSON_STEP_CACHE.clear()

    eigh_local = _ensure_distrib_la().eigh_local
    is_named = isinstance(entry_sharding, NamedSharding)
    mesh = entry_sharding.mesh if is_named else None
    entry_spec = entry_sharding.spec if is_named else None
    stack_spec = P(None, *entry_spec) if is_named else None
    reduce_axes = (
        tuple(a for a in mesh.axis_names if a in _spec_axes(entry_spec))
        if is_named else ()
    )
    cond_cap = float(cond_max)
    state_ndim = len(shape)
    ax_hist = tuple(range(1, state_ndim + 1))
    ax_vec = tuple(range(state_ndim))

    def _local_step(
        Xhist, Fhist, x, f, best_x, best_f, metric_arr,
        head, filled, use_fallback, beta,
    ):
        # Apply metric locally on each shard (zero all-gather).
        if has_metric:
            W_hist = Fhist * metric_arr[None]
            w_new = f * metric_arr
            w_best = best_f * metric_arr
        else:
            W_hist = Fhist
            w_new = f
            w_best = best_f

        # Form differences in ring order directly (zero jnp.roll, zero history copy).
        dW_ring = W_hist - w_new[None]
        hist_sq_ring = jnp.sum(jnp.abs(W_hist) ** 2, axis=ax_hist)
        dW_sq_ring = jnp.sum(jnp.abs(dW_ring) ** 2, axis=ax_hist)
        G_raw_ring = jnp.real(jnp.tensordot(jnp.conj(dW_ring), dW_ring, axes=(ax_hist, ax_hist)))
        b_raw_ring = -jnp.real(jnp.tensordot(jnp.conj(dW_ring), w_new, axes=(ax_hist, ax_vec)))

        # Two-point secant fallback partials (best_f vs f).
        best_sq = jnp.sum(jnp.abs(w_best) ** 2)
        dW_best = w_best - w_new
        dW_best_sq = jnp.sum(jnp.abs(dW_best) ** 2)
        b_best_raw = -jnp.real(jnp.tensordot(jnp.conj(dW_best), w_new, axes=(ax_vec, ax_vec)))

        # Single rank-ordered collective of all O(m^2) inner-product scalars.
        if reduce_axes:
            (
                hist_sq_ring,
                dW_sq_ring,
                G_raw_ring,
                b_raw_ring,
                best_sq,
                dW_best_sq,
                b_best_raw,
            ) = ordered_psum(
                (
                    hist_sq_ring,
                    dW_sq_ring,
                    G_raw_ring,
                    b_raw_ring,
                    best_sq,
                    dW_best_sq,
                    b_best_raw,
                ),
                reduce_axes,
            )

        # Permute the tiny (m,) / (m, m) reduced arrays into chronological order
        # c = 0 .. m-1 (oldest valid first, invalid slots c >= filled masked out).
        ar = jnp.arange(m_int, dtype=jnp.int32)
        ring_slot = (head - filled + ar) % m_int
        hist_sq_c = hist_sq_ring[ring_slot]
        dW_sq_c = dW_sq_ring[ring_slot]
        G_raw_c = G_raw_ring[ring_slot][:, ring_slot]
        b_raw_c = b_raw_ring[ring_slot]

        hist_norms_c = jnp.sqrt(jnp.maximum(hist_sq_c, 0.0))
        col_c = jnp.sqrt(jnp.maximum(dW_sq_c, 0.0))
        valid_c = (ar < filled) & (hist_norms_c > 1.0e-14) & (col_c > 0.0)
        scale_c = jnp.where(col_c > 0.0, col_c, 1.0)
        G_c = G_raw_c / (scale_c[:, None] * scale_c[None, :])
        G_c = 0.5 * (G_c + G_c.T)
        G_c = G_c.at[ar, ar].set(1.0)
        b_c = b_raw_c / scale_c

        # Fixed-shape on-device Walker-Ni conditioning filter (drops oldest first).
        eye_m = jnp.eye(m_int, dtype=jnp.float64)

        def _cond(carry):
            s, found, _ = carry
            return (~found) & (s < m_int) & jnp.any(valid_c & (ar >= s))

        def _body(carry):
            s, _, _ = carry
            mask_s = valid_c & (ar >= s)
            G_masked = jnp.where(mask_s[:, None] & mask_s[None, :], G_c, 0.0)
            M = G_masked + jnp.where(mask_s[:, None] & mask_s[None, :], 0.0, eye_m)
            w, _ = eigh_local(M)
            w0_pos = w[0] > 0.0
            cond_ok = w0_pos & ((w[-1] / jnp.where(w0_pos, w[0], 1.0)) <= cond_cap)
            return (
                jnp.where(cond_ok, s, s + 1),
                cond_ok,
                jnp.where(cond_ok, mask_s, jnp.zeros(m_int, dtype=jnp.bool_)),
            )

        _, _, final_mask = lax.while_loop(
            _cond,
            _body,
            (jnp.int32(0), jnp.bool_(False), jnp.zeros(m_int, dtype=jnp.bool_)),
        )

        # Solve (G_U + 1e-12 I) y = b_U in fixed (m, m) shape.
        G_use = jnp.where(final_mask[:, None] & final_mask[None, :], G_c, 0.0)
        A = G_use + jnp.diag(jnp.where(final_mask, 1.0e-12, 1.0))
        rhs = jnp.where(final_mask, b_c, 0.0)
        sol = jnp.linalg.solve(A, rhs)
        gamma_c = jnp.where(final_mask, sol / scale_c, 0.0)
        alpha_new = 1.0 - jnp.sum(gamma_c)
        n_used = jnp.sum(final_mask, dtype=jnp.int32)

        # Scatter chronological weights back to ring order (bijection on 0..m-1).
        gamma_ring = jnp.zeros(m_int, dtype=jnp.float64).at[ring_slot].set(gamma_c)

        # Exact 2-point secant weights for nonmonotone fallback (best vs current).
        valid_b = jnp.sqrt(jnp.maximum(best_sq, 0.0)) > 1.0e-14
        col_b = jnp.sqrt(jnp.maximum(jnp.where(valid_b, dW_best_sq, 0.0), 0.0))
        use_b = valid_b & (col_b > 0.0)
        scale_b = jnp.where(use_b, col_b, 1.0)
        b_b = b_best_raw / scale_b
        gamma_b = jnp.where(use_b, (b_b / (1.0 + 1.0e-12)) / scale_b, 0.0)
        a2_0 = gamma_b
        a2_1 = 1.0 - gamma_b

        # Fuse Anderson / fallback linear combination and mixing step locally.
        gamma_r = jnp.where(use_fallback, 0.0, gamma_ring).astype(Xhist.dtype)
        w_x = jnp.where(use_fallback, a2_1, alpha_new).astype(Xhist.dtype)
        w_b = jnp.where(use_fallback, a2_0, 0.0).astype(Xhist.dtype)
        x_opt = jnp.tensordot(gamma_r, Xhist, axes=(0, 0)) + w_x * x + w_b * best_x
        f_opt = jnp.tensordot(gamma_r, Fhist, axes=(0, 0)) + w_x * f + w_b * best_f
        x_next = x_opt + beta.astype(Xhist.dtype) * f_opt

        # Update ring buffers in-place (donated when enabled).
        Xhist_new = Xhist.at[head].set(x)
        Fhist_new = Fhist.at[head].set(f)
        return x_next, Xhist_new, Fhist_new, n_used

    donate_argnums = (0, 1) if donate else ()
    if reduce_axes:
        metric_spec = entry_spec if has_metric else P()
        mapped = jax.shard_map(
            _local_step,
            mesh=mesh,
            in_specs=(
                stack_spec, stack_spec,
                entry_spec, entry_spec, entry_spec, entry_spec,
                metric_spec,
                P(), P(), P(), P(),
            ),
            out_specs=(entry_spec, stack_spec, stack_spec, P()),
            check_vma=False,
        )
        fn = jax.jit(mapped, donate_argnums=donate_argnums)
    elif is_named:
        stack_sh = NamedSharding(mesh, stack_spec)
        rep_sh = NamedSharding(mesh, P())
        fn = jax.jit(
            _local_step,
            donate_argnums=donate_argnums,
            out_shardings=(entry_sharding, stack_sh, stack_sh, rep_sh),
        )
    else:
        fn = jax.jit(_local_step, donate_argnums=donate_argnums)

    _ANDERSON_STEP_CACHE[key] = fn
    return fn


# -----------------------------------------------------------------------------
# Least-squares solvers
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# The accelerator the SC loop calls
# -----------------------------------------------------------------------------


def _rows_sq_norm(a):
    """Per row of a (k, *state) stack: sum |a|^2 over the state (a rank's partial)."""
    return jnp.sum(jnp.abs(a) ** 2, axis=tuple(range(1, a.ndim)))


def _rows_gram(a):
    ax = tuple(range(1, a.ndim))
    return jnp.tensordot(jnp.conj(a), a, axes=(ax, ax))


def _rows_dot(a, f):
    return jnp.tensordot(jnp.conj(a), f, axes=(tuple(range(1, a.ndim)), tuple(range(f.ndim))))


def _sq_norm(v):
    return jnp.sum(jnp.abs(v) ** 2)


def _solve_alpha_filtered(Fw: jnp.ndarray, cond_max: float = 1.0e12):
    """The CROP affine least squares with the Walker-Ni conditioning filter.

    ``Fw`` is ``(k+1,) + operand_shape``: history entries in chronological
    order (zero-norm slots invalid), newest last; ``alpha`` minimises
    ``||sum_i alpha_i Fw_i||`` subject to ``sum_i alpha_i = 1``, each
    difference normalised before the Gram is formed.  The OLDEST valid differences are dropped until the unit-column Gram
    has condition number <= ``cond_max`` (1e12 on the Gram = 1e6 on R, the
    DFTK / Walker-Ni cap).  One (k, k) Gram and one length-k reduction, as
    before; the reduced solves are on the host.  Returns (alpha, n_used).
    """
    k = Fw.shape[0] - 1
    ax = tuple(range(1, Fw.ndim))
    bshape = (k,) + (1,) * (Fw.ndim - 1)
    f_new = Fw[-1]
    F_hist = Fw[:k]
    # Every reduction over the (sharded) state runs in rank order (lxkit.ordered_reduce):
    # as jnp.sum/tensordot on the sharded history XLA added the ranks' partials with a
    # library all-reduce in device-topology order, so the mixing step, and every later
    # map, depended on the GCD placement (det lane 2026-10-16).
    hist_norms = np.sqrt(np.asarray(ordered_reduce(_rows_sq_norm, F_hist)))
    valid = hist_norms > 1e-14
    F_prev = jnp.where(jnp.asarray(valid).reshape(bshape),
                       F_hist - f_new[None], 0.0 + 0.0j)
    col = np.sqrt(np.asarray(ordered_reduce(_rows_sq_norm, F_prev)))
    scale = np.where(col > 0.0, col, 1.0)
    F_s = F_prev / jnp.asarray(scale).reshape(bshape)
    G = np.real(np.asarray(ordered_reduce(_rows_gram, F_s)))
    b = -np.real(np.asarray(ordered_reduce(_rows_dot, F_s, f_new)))
    use = [i for i in range(k) if valid[i] and col[i] > 0.0]
    while use:
        Gu = G[np.ix_(use, use)]
        w = np.linalg.eigvalsh(Gu)
        if w[0] > 0.0 and w[-1] / w[0] <= cond_max:
            break
        use = use[1:]                       # drop the oldest difference
    gamma = np.zeros(k)
    if use:
        Gu = G[np.ix_(use, use)] + 1e-12 * np.eye(len(use))
        gamma[use] = np.linalg.solve(Gu, b[use]) / scale[use]
    alpha = np.concatenate([gamma, [1.0 - gamma.sum()]])
    return jnp.asarray(alpha, dtype=Fw.dtype), len(use)


def anderson_nojit(
    residual_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: jnp.ndarray,
    m: int = 5,
    maxit: int = 100,
    tol: float = 1e-10,
    print_fn: Callable = None,
    entry_sharding=None,
    metric=None,
    resume: Callable[[], AndersonState] | None = None,
    on_eval: Callable[[AndersonState], None] | None = None,
) -> AccelerationResult:
    """Anderson type II (Pulay/DIIS): ONE map evaluation per iteration.

    ``on_eval`` receives the :class:`AndersonState` after every evaluation
    but the budget's last; ``resume`` loads one (a callable, so the caller
    keeps no reference to its buffers) and skips the evaluation of ``x0``,
    which then fixes only shape and layout: the run continues at the step
    that state implies, with ``maxit`` counting from the original first step.

    Every evaluated pair (x_i, f_i = G(x_i) - x_i) enters a history of the
    newest ``m + 1``; the next and only evaluation is at

        x_{k+1} = sum_i alpha_i (x_i + f_i),
        alpha = argmin || sum_i alpha_i f_i ||_metric,  sum_i alpha_i = 1,

    with beta = 1 (no damping), except the first step, x_1 = x_0 + f_0 / 2.
    On an affine map every later iterate is the same for any first beta != 0
    (the history spans the same affine set), while along a mode with Picard
    eigenvalue lambda the map-1 residual is |1 + lambda| / 2 of map 0's
    instead of |lambda|: 0.75 instead of 2.5 on the CrI3 bispinor mode.
    The step index is the global map index, so a resume from a map-0
    state takes the same half step.  This is CROP with real residuals (Wan &
    Miedlar 2024, "CROP-Anderson"); rCROP reaches the same iterates on an
    affine map at two evaluations per iteration, the second re-evaluating a
    residual the linear model already predicts.

    Two safeguards, neither costing a map evaluation nor carrying a tunable
    constant (the threshold is the literature's numerical default):

    * conditioning filter (Walker & Ni 2011; DFTK): the oldest differences
      are dropped until the unit-column Gram has cond <= 1e12 (cond(R) <=
      1e6), :func:`_solve_alpha_filtered`;
    * nonmonotone fallback (after Ouyang et al. 2023): an evaluation worse
      than every residual in the window means the multisecant model failed
      there, so the next point is the two-point secant between the best
      evaluated pair and the rejected one -- a free line search along the
      failed step; never twice in a row; the rejected pair stays in the
      history (it is valid secant data).

    There is deliberately NO restart on the map's discrete events: early QSGW
    maps grow the sampled Sigma grid on every call, and restarting there
    reduced the method to Picard steps, which diverge on an expansive map
    (CrI3 / Fe bispinor, 2026-09-24).  The jumps are far below the
    secant-model error at that stage, and stale pairs are down-weighted by
    the least squares itself.

    alpha is solved over the REAL numbers: the iterates are Hermitian
    matrices, a real vector space, and the Gram of Hermitian residuals is
    real.  THE ITERATE KEEPS ITS OWN SHAPE AND LAYOUT: the history is a stack on a leading, never-sharded
    axis at ``P(None, *entry_sharding.spec)``, the only collective is one
    (m+1, m+1) Gram plus a length-(m+1) reduction, and the update is an
    elementwise combination over the history axis.  Residency: 2(m+1)
    history entries.
    """
    if m < 1:
        raise ValueError(f"anderson_nojit: m must be >= 1, got {m}")
    shape = x0.shape
    dtype = x0.dtype

    from jax.sharding import NamedSharding, PartitionSpec as P
    is_named = isinstance(entry_sharding, NamedSharding)
    if entry_sharding is None:
        stack_sharding = None
    elif is_named:
        stack_sharding = NamedSharding(
            entry_sharding.mesh, P(None, *entry_sharding.spec))
    else:
        stack_sharding = entry_sharding

    has_metric = metric is not None
    step_fn = _get_anderson_step_kernel(
        m, shape, dtype, entry_sharding, has_metric=has_metric)
    norm_fn = _get_anderson_norm_kernel(
        shape, dtype, entry_sharding, has_metric=has_metric)

    def _entry(v):
        return _pin_entry(v, entry_sharding)

    def _stack(v):
        return _pin_entry(v, stack_sharding)

    def _zeros_hist():
        return jnp.zeros((m,) + shape, dtype=dtype, device=stack_sharding)

    def _resolve_metric():
        if not has_metric:
            return np.float64(1.0)
        raw = metric() if callable(metric) else metric
        if isinstance(raw, jax.Array):
            return _entry(raw)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != shape:
            arr = np.broadcast_to(arr, shape)
        if entry_sharding is None:
            return jnp.asarray(arr, dtype=jnp.float64)
        return device_put_process_local(arr, entry_sharding)

    def _norm(v, metric_dev):
        return float(jax.device_get(norm_fn(v, metric_dev)))

    fresh = resume is None
    if fresh:
        Xhist, Fhist, head, filled = _zeros_hist(), _zeros_hist(), 0, 0
        x = _entry(x0)
        f = _entry(residual_fn(x))
        metric_dev = _resolve_metric()
        res_history, fallback, best = [_norm(f, metric_dev)], False, None
    else:
        Xhist, Fhist, head, filled, x, f, best, res_history, fallback = resume()
        Xhist, Fhist = _stack(Xhist), _stack(Fhist)
        x, f = _entry(x), _entry(f)
        if best is not None:
            best = (_entry(best[0]), _entry(best[1]))
        metric_dev = _resolve_metric()
        res_history = list(res_history)
    resume = None

    def _best_in_window():
        return int(np.argmin(res_history)) >= len(res_history) - 1 - filled

    if best is None:  # in the window: the first minimum, as the loop keeps it
        i = int(np.argmin(res_history)) - (len(res_history) - 1 - filled)
        slot = (head - filled + i) % m
        best = (x, f) if i == filled else (_entry(Xhist[slot]), _entry(Fhist[slot]))
    best_res = min(res_history)
    window_res = res_history[-(m + 1):]

    def _state():
        return AndersonState(Xhist, Fhist, head, filled, x, f,
                             None if _best_in_window() else best,
                             tuple(res_history), fallback)

    if fresh:
        if res_history[0] <= tol:
            return AccelerationResult(x=x, residual_norms=jnp.array(res_history),
                                      iterations=0, converged=True)
        if on_eval is not None and maxit > 0:
            on_eval(_state())

    for it in range(len(res_history) - 1, maxit):
        x_next, Xhist, Fhist, n_used = step_fn(
            Xhist,
            Fhist,
            x,
            f,
            best[0],
            best[1],
            metric_dev,
            np.int32(head),
            np.int32(filled),
            np.bool_(fallback),
            np.float64(0.5 if it == 0 else 1.0),
        )
        if print_fn is not None:
            n_used_int = int(jax.device_get(n_used))
            print_fn(f"  Anderson step {it:02d}: window {n_used_int + 1}"
                     f"{', secant fallback to the best pair' if fallback else ''}")
        head = (head + 1) % m
        filled = min(filled + 1, m)

        x = x_next
        f = _entry(residual_fn(x))
        metric_dev = _resolve_metric()
        res = _norm(f, metric_dev)
        res_history.append(res)
        fallback = (not fallback) and res > max(window_res)
        window_res = (window_res + [res])[-(m + 1):]
        if res < best_res:
            best, best_res = (x, f), res
        if res <= tol:
            return AccelerationResult(x=x, residual_norms=jnp.array(res_history),
                                      iterations=it + 1, converged=True)
        if on_eval is not None and it + 1 < maxit:
            on_eval(_state())

    return AccelerationResult(x=x, residual_norms=jnp.array(res_history),
                              iterations=maxit, converged=False)
