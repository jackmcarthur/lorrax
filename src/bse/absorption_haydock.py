"""ε₂(ω) via Haydock continued fraction — eigenvector-free route.

LIBRARY ONLY since 2026-12-01.  ``python -m bse.absorption_haydock`` was
retired: ``haydock = true`` in the input file of ``python -m bse.bse_jax`` runs
this recursion on the eigensolve's payload (:func:`haydock_coefficients`,
:func:`write_haydock_outputs`).

Mirrors BGW's ``BSE/haydock.f90 → iterate.f90 → absh.f90`` pathway:

  - seed Lanczos at the dipole vector ``|d^α⟩``, one per polarisation
    α ∈ {x, y, z};  3-block recursion shares the BSE matvec
  - iterate in fixed-size chunks (capped at ``number_iterations``) without
    reorthogonalisation, accumulating ``α_n`` and ``β_n`` (``β_n`` already
    factored out of the next vector), and stop early once ε₂(ω) converges on
    the user's ``[omega_min, omega_max]`` grid
  - at evaluation time, build ε₂(ω) from the backward continued fraction,
    initialized by default with the causal Haydock–Nex asymptotic square-root
    terminator ``t(z) = ((z − a_∞) − √((z − a_∞)² − 4 b_∞²)) / 2`` when no
    exact Krylov breakdown occurred:

        g(z) = 1 / (z − α_0 − β_0²/(z − α_1 − β_1²/(z − α_2 − … − t(z))))
        ε_2^α(ω) = (16π² / (V_cell · N_k · n_spin · n_spinor))
                   × ‖d^α‖² · (−Im g(ω+iη) / π)

The Haydock trick: never form a single eigenvector; spectrum lives in
the (α_n, β_n) recurrence.

THIS ROUTE IS THE CONVENTION-FREE WITNESS, and it needed no change when
the two eigenvector routes were adjudicated on 2026-08-09.  It never
forms an ``A``, so it cannot conjugate one wrongly: it evaluates
``⟨d|(z − H)⁻¹|d⟩`` with the seed ``|d⟩ = Σ_t d_t |t⟩`` taken straight
from ``slice_dipole_to_bse_window`` (correct, because
``⟨t|r̂|0⟩ = ⟨ck|r̂|vk⟩ = d_t``) and the Lanczos inner product
``⟨s|H|s⟩`` conjugating the bra as usual (on a ``kgrid_fine`` bundle the
seed is the bundle's own fine-gauge dipoles, ``window_dipoles``).  Its
spectral weights are
therefore ``|⟨S|d⟩|² = |Σ_t conj(A_t) d_t|²``, which is exactly
``|⟨0|r̂|S⟩|²`` for the contraction in
``absorption_common.exciton_dipole_projections``.  Any sum-over-states
ε₂ that disagrees with this route disagrees with the resolvent.

Convention on ``n_spin`` vs ``n_spinor``: BGW's ``n_spin`` is 2 only for
collinear spin-polarised calcs.  For our spinor calcs ``n_spin = 1`` and
``n_spinor = 2``.
"""
from __future__ import annotations

if __name__ == "__main__":  # retired entry point: refuse before importing jax
    raise SystemExit(
        "GATE bse_retired_entry: `python -m bse.absorption_haydock` was retired 2026-12-01 "
        "(got: the standalone command; want: `haydock = true` in the input file of "
        "`python -m bse.bse_jax`).  Why: the standalone run placed its independent-particle "
        "column at DFT transition energies and skipped the band_degeneracy and retired-key "
        "checks the main driver makes.  Fix: add `haydock = true` (with `number_iterations`, "
        "`energy_resolution`, `dipole_file`) to the input file and run `python -m bse.bse_jax`.")

from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P


from .absorption_common import (RYD2EV, jdos_from_transitions, kramers_kronig_eps1, project_dipoles, write_absorption_dat, write_absorption_h5)
from .bse_davidson_helpers import payload_w_r
from .bse_head import head_shifted_eps_c
from .bse_ring_comm import make_bse_shardings
from .bse_stack_matvec import build_bse_stack_matvec
from common.log import get_logger

log = get_logger(__name__)


def _identity(x):
    return x


def _default_inner_real(u, v):
    return jnp.einsum("a...,a...->a", u.conj(), v).real


@lru_cache(maxsize=8)
def _sharded_inner_real_fn(mesh_xy):
    """Deterministic ``ordered_psum`` real inner product over ``('x', 'y')`` trial tiles."""
    from lxkit import ordered_psum
    x_spec = P(None, "x", "y", None)

    def _local_dot(u, v):
        loc = jnp.sum(jnp.real(u.conj() * v), axis=(1, 2, 3))
        return ordered_psum(loc, ("x", "y"))

    return jax.shard_map(
        _local_dot, mesh=mesh_xy, in_specs=(x_spec, x_spec),
        out_specs=P(), check_vma=False,
    )


#: Minimum completed Haydock steps (without Krylov breakdown) required before
#: attaching the Haydock-Nex asymptotic square-root terminator.
HAYDOCK_TERMINATOR_MIN_STEPS = 12

#: Default fixed chunk length for adaptive Haydock convergence checks.
HAYDOCK_DEFAULT_CHUNK = 20

#: Default relative spectral convergence tolerance on ``[omega_min, omega_max]``.
HAYDOCK_DEFAULT_TOL = 1.0e-3

#: Default number of consecutive passing chunk checks required to stop early.
HAYDOCK_DEFAULT_CONSECUTIVE = 2


def _haydock_progress_cb(step, total, max_beta) -> None:
    """Rank-0 throttled framed progress bar emitted from ``haydock_recursion_block``."""
    if int(jax.process_index()) != 0:
        return
    import logging
    import time
    from common.log import block

    s_i = int(step)
    n_i = max(1, int(total))
    pct = int(round(100.0 * s_i / n_i))
    filled = min(10, max(0, int(round(10.0 * s_i / n_i))))
    bar = "█" * filled + "░" * (10 - filled)
    ts = time.strftime("%H:%M:%S", time.localtime())
    line = (
        f"             [ {ts} | {bar} | {pct:3d}% ] "
        f"[haydock] iter {s_i}/{n_i} · |beta| {float(max_beta):.2e} Ry"
    )
    logging.getLogger("lorrax.bse.haydock").info(
        line, extra=block("progress", phase="bar"),
    )


def _haydock_init_state(d_block, constrain=_identity, inner_real=_default_inner_real):
    """Initialize normalized Lanczos vectors and seed norms for a dipole block."""
    norm2 = jnp.maximum(inner_real(d_block, d_block), 0.0)                   # (block,)
    norms = jnp.sqrt(norm2)
    alive0 = norms > 0.0
    bcast = (-1,) + (1,) * (d_block.ndim - 1)
    safe_norms = jnp.where(alive0, norms, 1.0)
    s_curr = constrain(jnp.where(
        alive0.reshape(bcast), d_block / safe_norms.reshape(bcast), 0.0))
    s_prev = constrain(jnp.zeros_like(s_curr))
    init_b = jnp.zeros(d_block.shape[0], dtype=jnp.float64)
    return (s_curr, s_prev, init_b, alive0), norms


def _haydock_scan_steps(
    matvec_block,
    state,
    n_steps: int,
    *,
    constrain=_identity,
    inner_real=_default_inner_real,
    step_offset=0,
    total_steps=None,
    n_active=None,
    progress_stride: int = 0,
):
    """Advance block Haydock state ``(s_curr, s_prev, b_curr, alive)`` by ``n_steps`` steps.

    When ``n_active`` is supplied as a traced ``int32`` scalar (``<= n_steps``),
    steps with ``local_idx >= n_active`` are skipped via ``lax.cond`` so one
    fixed-shape compiled ``lax.scan`` handles both full chunks and any trailing
    partial chunk with zero extra XLA compilations and zero wasted matvecs.
    """
    n_steps_i = int(n_steps)
    bcast = (-1,) + (1,) * (state[0].ndim - 1)
    step0 = jnp.asarray(step_offset, dtype=jnp.int32)
    tot = jnp.asarray(n_steps_i if total_steps is None else total_steps, dtype=jnp.int32)
    stride = int(progress_stride)
    n_act = None if n_active is None else jnp.asarray(n_active, dtype=jnp.int32)
    scalar_dtype = state[2].dtype
    zero_vec = jnp.zeros_like(state[2])

    def _step_active(args):
        carry, local_idx = args
        s_curr, s_prev, b_curr, alive = carry
        Hs = constrain(matvec_block(s_curr))
        a = jnp.asarray(jnp.where(alive, inner_real(s_curr, Hs), 0.0), dtype=scalar_dtype)
        a_b = a.reshape(bcast)
        b_b = b_curr.reshape(bcast)
        r = constrain(jnp.where(
            alive.reshape(bcast), Hs - a_b * s_curr - b_b * s_prev, 0.0))
        b_next_raw = jnp.sqrt(jnp.maximum(inner_real(r, r), 0.0))            # (block,)
        hs_norm = jnp.sqrt(jnp.maximum(inner_real(Hs, Hs), 0.0))
        eps_breakdown = 1e-14 * jnp.maximum(hs_norm, 1.0)
        still_alive = alive & (b_next_raw > eps_breakdown)
        b_next = jnp.asarray(jnp.where(still_alive, b_next_raw, 0.0), dtype=scalar_dtype)
        safe_b = jnp.where(still_alive, b_next_raw, 1.0)
        s_next = constrain(jnp.where(
            still_alive.reshape(bcast), r / safe_b.reshape(bcast), 0.0))
        s_prev_next = constrain(jnp.where(still_alive.reshape(bcast), s_curr, 0.0))
        if stride > 0:
            from runtime.jax_support import jit_debug_callback, jit_debug_callback_safe
            if jit_debug_callback_safe():
                step1 = step0 + local_idx + jnp.int32(1)
                should_log = ((step1 % jnp.int32(stride)) == 0) | (step1 == tot)

                def _emit(cb_args):
                    s_v, t_v, b_v = cb_args
                    jit_debug_callback(_haydock_progress_cb, s_v, t_v, b_v, ordered=False)
                    return ()

                lax.cond(should_log, _emit, lambda _: (), (step1, tot, jnp.max(b_next)))
        return (s_next, s_prev_next, b_next, still_alive), (a, b_next)

    def _step_noop(args):
        carry, _local_idx = args
        s_curr, s_prev, b_curr, alive = carry
        return (constrain(s_curr), constrain(s_prev), b_curr, alive), (zero_vec, zero_vec)

    def body(carry, local_idx):
        if n_act is None:
            return _step_active((carry, local_idx))
        return lax.cond(local_idx < n_act, _step_active, _step_noop, (carry, local_idx))

    next_state, (alphas_T, betas_T) = lax.scan(
        body, state, jnp.arange(n_steps_i, dtype=jnp.int32))
    # scan stacks along axis 0 → transpose to (block, n_steps)
    return next_state, alphas_T.T, betas_T.T


@jax.jit(static_argnames=("matvec_block", "n_iter", "constrain", "inner_real", "progress_stride"))
def haydock_recursion_block(matvec_block, d_block, n_iter, constrain=_identity,
                            inner_real=_default_inner_real, progress_stride=None):
    """Run a fixed-length block Haydock recurrence (no reorthogonalisation).

    Parameters
    ----------
    matvec_block : (block, n_cond, n_val, nk) → (block, n_cond, n_val, nk)
        Applies the BSE Hamiltonian to a block of trial vectors.
    d_block : jax.Array, shape (block, n_cond, n_val, nk)
        Seed dipole vectors |d^α⟩, one per polarization (block = 1..3).
    n_iter : int
        Number of recurrence steps.
    constrain : the trial layout constraint (``sh.X``), applied to the carried
        Lanczos vectors so the loop body keeps them on the transition tiles:
        without it the propagator is free to carry them replicated, which costs
        a gather of every vector per step.
    inner_real : callable ``(u, v) -> (block,)`` real inner product (uses
        ``ordered_psum`` when called from :func:`haydock_program`).
    progress_stride : optional int
        Emit throttled rank-0 progress callback every ``progress_stride`` steps
        (default ``max(1, n_iter // 20)``; pass ``0`` to silence).

    Returns
    -------
    alphas : (block, n_iter) float — α_n = ⟨s_n|H|s_n⟩.
    betas  : (block, n_iter) float — β_n = ‖r_n‖ for r_n = (H−α_n)s_n − β_{n−1} s_{n−1}.
    norms  : (block,) float        — ‖d^α‖.
    """
    n_iter_i = int(n_iter)
    stride = max(1, n_iter_i // 20) if progress_stride is None else int(progress_stride)
    state0, norms = _haydock_init_state(d_block, constrain=constrain, inner_real=inner_real)
    _, alphas, betas = _haydock_scan_steps(
        matvec_block, state0, n_iter_i,
        constrain=constrain, inner_real=inner_real,
        step_offset=0, total_steps=n_iter_i, n_active=None,
        progress_stride=stride,
    )
    return alphas, betas, norms


@jax.jit(static_argnames=("constrain", "inner_real"))
def _haydock_init_block_jit(d_block, constrain=_identity, inner_real=_default_inner_real):
    """Jitted state initializer for standalone chunked Haydock recursion."""
    return _haydock_init_state(d_block, constrain=constrain, inner_real=inner_real)


@jax.jit(static_argnames=("matvec_block", "chunk_size", "constrain", "inner_real"))
def _haydock_chunk_block_jit(
    matvec_block, state, chunk_size, chunk_ctrl,
    constrain=_identity, inner_real=_default_inner_real,
):
    """Single fixed-shape jitted chunk step for standalone adaptive Haydock recursion."""
    return _haydock_scan_steps(
        matvec_block, state, int(chunk_size),
        constrain=constrain, inner_real=inner_real,
        step_offset=chunk_ctrl[0], total_steps=chunk_ctrl[1],
        n_active=chunk_ctrl[2], progress_stride=0,
    )


@lru_cache(maxsize=16)
def _haydock_program_cached(mesh_xy, kgrid, n_iter, exchange_channel, backend_tag):
    del backend_tag
    sh = make_bse_shardings(mesh_xy)
    matvec_stack = build_bse_stack_matvec(mesh_xy, *kgrid, kernel="bse",
                                         exchange_channel=exchange_channel)
    inner_real = _sharded_inner_real_fn(mesh_xy)
    rep = NamedSharding(mesh_xy, P())
    sh_c_yx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_v_xy = NamedSharding(mesh_xy, P(None, "y", None, "x"))

    @partial(
        jax.jit,
        in_shardings=(
            sh.X, sh.psi_x, sh.psi_y, sh_c_yx, sh_v_xy,
            sh.eps, sh.eps, sh.W, sh.V,
        ),
        out_shardings=(rep, rep, rep),
    )
    def _run(d_seed, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0):
        def matvec_block(X_block):
            return matvec_stack(
                jax.lax.with_sharding_constraint(X_block, sh.X),
                psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0)

        return haydock_recursion_block(
            matvec_block, d_seed, n_iter,
            constrain=lambda x: jax.lax.with_sharding_constraint(x, sh.X),
            inner_real=inner_real)

    return _run


def haydock_program(mesh_xy, kgrid, n_iter, exchange_channel="singlet"):
    """The jitted recursion ``(d_seed, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY,
    eps_c, eps_v, W_R, V_q0) -> (alphas, betas, norms)``: every device array an
    argument, the stack matvec inside one ``lax.scan`` of ``n_iter`` steps."""
    from .bse_stack_matvec import _w_route_tag
    kgrid_t = tuple(int(v) for v in kgrid)
    return _haydock_program_cached(
        mesh_xy, kgrid_t, int(n_iter), str(exchange_channel),
        _w_route_tag(mesh_xy, kgrid_t))


@lru_cache(maxsize=16)
def _haydock_init_program_cached(mesh_xy):
    """Cached jitted distributed initializer for chunked Haydock recursion."""
    sh = make_bse_shardings(mesh_xy)
    inner_real = _sharded_inner_real_fn(mesh_xy)
    rep = NamedSharding(mesh_xy, P())

    @partial(
        jax.jit,
        in_shardings=(sh.X,),
        out_shardings=((sh.X, sh.X, rep, rep), rep),
    )
    def _init(d_seed):
        return _haydock_init_state(
            d_seed,
            constrain=lambda x: jax.lax.with_sharding_constraint(x, sh.X),
            inner_real=inner_real,
        )

    return _init


@lru_cache(maxsize=16)
def _haydock_chunk_program_cached(mesh_xy, kgrid, chunk_size, exchange_channel, backend_tag):
    """Cached single-compile distributed chunk step for adaptive Haydock recursion."""
    del backend_tag
    sh = make_bse_shardings(mesh_xy)
    matvec_stack = build_bse_stack_matvec(mesh_xy, *kgrid, kernel="bse",
                                         exchange_channel=exchange_channel)
    inner_real = _sharded_inner_real_fn(mesh_xy)
    rep = NamedSharding(mesh_xy, P())
    sh_c_yx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_v_xy = NamedSharding(mesh_xy, P(None, "y", None, "x"))

    @partial(
        jax.jit,
        in_shardings=(
            sh.X, sh.X, rep, rep, rep,
            sh.psi_x, sh.psi_y, sh_c_yx, sh_v_xy,
            sh.eps, sh.eps, sh.W, sh.V,
        ),
        out_shardings=((sh.X, sh.X, rep, rep), rep, rep),
    )
    def _chunk(
        s_curr, s_prev, b_curr, alive, chunk_ctrl,
        psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0,
    ):
        def matvec_block(X_block):
            return matvec_stack(
                jax.lax.with_sharding_constraint(X_block, sh.X),
                psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0)

        return _haydock_scan_steps(
            matvec_block,
            (s_curr, s_prev, b_curr, alive),
            int(chunk_size),
            constrain=lambda x: jax.lax.with_sharding_constraint(x, sh.X),
            inner_real=inner_real,
            step_offset=chunk_ctrl[0],
            total_steps=chunk_ctrl[1],
            n_active=chunk_ctrl[2],
            progress_stride=0,
        )

    return _chunk


def haydock_chunk_program(mesh_xy, kgrid, chunk_size, exchange_channel="singlet"):
    """Single fixed-shape jitted distributed chunk step of ``chunk_size`` iterations."""
    from .bse_stack_matvec import _w_route_tag
    kgrid_t = tuple(int(v) for v in kgrid)
    return _haydock_chunk_program_cached(
        mesh_xy, kgrid_t, int(chunk_size), str(exchange_channel),
        _w_route_tag(mesh_xy, kgrid_t))


def _relative_spectral_diff(
    spec_new: np.ndarray,
    spec_old: np.ndarray,
    norms: np.ndarray,
) -> float:
    """Max relative spectral change across all active polarizations on the ω grid.

    Returns ``NaN`` (never a falsely small number) if any active polarization
    contains non-finite values so convergence checks cannot swallow NaNs.
    """
    active = [a for a in range(norms.size) if np.isfinite(norms[a]) and norms[a] > 0.0]
    if not active:
        return 0.0
    worst = 0.0
    for a in active:
        s_new = spec_new[:, a]
        s_old = spec_old[:, a]
        if not (np.all(np.isfinite(s_new)) and np.all(np.isfinite(s_old))):
            return float("nan")
        scale = float(max(np.max(np.abs(s_new)), np.max(np.abs(s_old))))
        diff = float(np.max(np.abs(s_new - s_old)))
        rel = 0.0 if scale == 0.0 else diff / scale
        if rel > worst:
            worst = rel
    return float(worst)


def _run_haydock_adaptive_loop(
    init_fn,
    chunk_fn,
    *,
    max_iter: int,
    chunk_size: int,
    omegas_Ry: np.ndarray,
    eta_Ry: float,
    tol: float,
    terminator: bool = True,
    min_consecutive: int = HAYDOCK_DEFAULT_CONSECUTIVE,
    agree_stop: bool = False,
):
    """Chunked adaptive Haydock convergence driver (shared by local and distributed routes).

    Executes fixed-size compiled chunks via ``chunk_fn(state, step_offset, n_active)``
    (zero recompilation across chunks and partial tail chunks), evaluates ε₂(ω) on
    ``omegas_Ry`` after each chunk, and stops once ``max_rel_diff <= tol`` for
    ``min_consecutive`` consecutive checks or all polarizations reach exact Krylov
    breakdown, while capping strictly at ``max_iter``.
    """
    import logging

    max_iter_i = int(max_iter)
    if max_iter_i < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter_i}")
    eff_chunk = max(1, min(int(chunk_size), max_iter_i))
    tol_f = float(tol)
    min_consec_i = max(1, int(min_consecutive))
    omegas_arr = np.asarray(omegas_Ry, dtype=np.float64)
    eta_f = float(eta_Ry)
    hlog = logging.getLogger("lorrax.bse.haydock")
    is_rank0 = int(jax.process_index()) == 0

    state, norms_dev = init_fn()
    norms_np = np.asarray(norms_dev, dtype=np.float64)
    n_pol = int(norms_np.size)
    alive_np = np.asarray(state[3], dtype=bool)

    if not np.any(alive_np):
        summary = f"converged in 0/{max_iter_i} steps (zero dipole norm), max rel diff = 0.00e+00"
        if is_rank0:
            hlog.info("  [haydock] %s", summary)
        info = {
            "steps_done": 1,
            "max_iter": max_iter_i,
            "converged": True,
            "reason": "zero_dipole",
            "max_rel_diff": 0.0,
            "tol": tol_f,
            "chunk_size": eff_chunk,
            "terminator": bool(terminator),
            "n_chunks": 0,
            "summary": summary,
        }
        return (
            np.zeros((n_pol, 1), dtype=np.float64),
            np.zeros((n_pol, 1), dtype=np.float64),
            norms_np,
            info,
        )

    all_gather_fn = None
    if agree_stop:
        from common.collectives import all_gather_processes
        all_gather_fn = all_gather_processes

    alphas_chunks: list[np.ndarray] = []
    betas_chunks: list[np.ndarray] = []
    prev_spec: np.ndarray | None = None
    steps_done = 0
    n_chunks = 0
    consec = 0
    max_rel_diff: float | None = None
    converged = False
    reason = "max_iter"

    while steps_done < max_iter_i:
        n_act = min(eff_chunk, max_iter_i - steps_done)
        state, a_chunk_dev, b_chunk_dev = chunk_fn(state, steps_done, n_act)
        a_chunk = np.asarray(a_chunk_dev, dtype=np.float64)[:, :n_act]
        b_chunk = np.asarray(b_chunk_dev, dtype=np.float64)[:, :n_act]
        alive_np = np.asarray(state[3], dtype=bool)

        alphas_chunks.append(a_chunk)
        betas_chunks.append(b_chunk)
        steps_done += n_act
        n_chunks += 1

        alphas_so_far = np.concatenate(alphas_chunks, axis=1)
        betas_so_far = np.concatenate(betas_chunks, axis=1)
        curr_spec = absorption_from_haydock(
            omegas_arr, eta_f, alphas_so_far, betas_so_far, norms_np,
            V_cell=1.0, n_k=1, n_spin=1, n_spinor=1, terminator=terminator,
        )
        max_beta = float(np.max(np.abs(b_chunk[:, -1]))) if b_chunk.size else 0.0

        spec_finite = bool(np.all(np.isfinite(curr_spec)))
        if prev_spec is not None:
            max_rel_diff = _relative_spectral_diff(curr_spec, prev_spec, norms_np)
            step_ok = bool(np.isfinite(max_rel_diff) and max_rel_diff <= tol_f)
            consec = (consec + 1) if step_ok else 0
            if is_rank0:
                hlog.info(
                    "  [haydock] iter %d/%d (max|beta| = %.3e Ry, max rel diff = %.2e)",
                    steps_done, max_iter_i, max_beta, max_rel_diff,
                )
        else:
            step_ok = False
            if is_rank0:
                hlog.info(
                    "  [haydock] iter %d/%d (max|beta| = %.3e Ry)",
                    steps_done, max_iter_i, max_beta,
                )
        prev_spec = curr_spec

        # Decide early stop: breakdown, non-finite abort, or consecutive convergence.
        stop_code = 0  # 0=continue, 1=converged, 2=breakdown, 3=nonfinite
        if not spec_finite:
            stop_code = 3
        elif not np.any(alive_np):
            stop_code = 2
        elif consec >= min_consec_i:
            stop_code = 1

        if all_gather_fn is not None and steps_done < max_iter_i:
            # Rank-0 consensus via host KV control store prevents collective deadlock.
            stop_code = int(all_gather_fn(np.asarray([stop_code], dtype=np.int32))[0, 0])

        if stop_code == 3:
            converged = False
            reason = "nonfinite"
            break
        if stop_code == 2:
            converged = True
            reason = "breakdown"
            max_rel_diff = 0.0
            break
        if stop_code == 1:
            converged = True
            reason = "converged"
            break

    if reason == "max_iter" and max_rel_diff is not None and np.isfinite(max_rel_diff) and max_rel_diff <= tol_f:
        converged = True
        reason = "converged"

    if reason == "converged":
        summary = (
            f"converged in {steps_done}/{max_iter_i} steps, "
            f"max rel diff = {max_rel_diff:.2e} (tol = {tol_f:.1e})"
        )
    elif reason == "breakdown":
        summary = (
            f"converged in {steps_done}/{max_iter_i} steps (exact Krylov breakdown), "
            f"max rel diff = 0.00e+00"
        )
    elif reason == "nonfinite":
        summary = f"stopped at {steps_done}/{max_iter_i} steps (non-finite spectrum)"
    else:
        diff_txt = "n/a" if max_rel_diff is None else f"{max_rel_diff:.2e}"
        summary = (
            f"reached max_iter {max_iter_i}, max rel diff = {diff_txt} "
            f"(tol = {tol_f:.1e}) — increase number_iterations if broadening is sharp"
        )
    if is_rank0:
        hlog.info("  [haydock] %s", summary)

    alphas_np = np.concatenate(alphas_chunks, axis=1)
    betas_np = np.concatenate(betas_chunks, axis=1)
    info = {
        "steps_done": int(steps_done),
        "max_iter": max_iter_i,
        "converged": bool(converged),
        "reason": reason,
        "max_rel_diff": None if max_rel_diff is None else float(max_rel_diff),
        "tol": tol_f,
        "chunk_size": eff_chunk,
        "terminator": bool(terminator),
        "n_chunks": int(n_chunks),
        "summary": summary,
    }
    return alphas_np, betas_np, norms_np, info


def haydock_recursion_adaptive(
    matvec_block,
    d_block,
    max_iter: int,
    *,
    omegas_Ry,
    eta_Ry: float,
    tol: float = HAYDOCK_DEFAULT_TOL,
    chunk_size: int = HAYDOCK_DEFAULT_CHUNK,
    terminator: bool = True,
    min_consecutive: int = HAYDOCK_DEFAULT_CONSECUTIVE,
    constrain=_identity,
    inner_real=_default_inner_real,
):
    """Run chunked adaptive block Haydock recursion on an arbitrary ``matvec_block``.

    Compiles a single fixed-shape ``lax.scan`` of ``min(chunk_size, max_iter)``
    steps and evaluates ε₂(ω) on ``omegas_Ry`` after each chunk until converged
    or capped at ``max_iter``.

    Returns
    -------
    alphas : (block, steps_done) float64
    betas  : (block, steps_done) float64
    norms  : (block,) float64
    info   : dict — convergence receipt (``steps_done``, ``max_iter``,
             ``converged``, ``reason``, ``max_rel_diff``, ``n_chunks``, ``summary``).
    """
    max_iter_i = int(max_iter)
    eff_chunk = max(1, min(int(chunk_size), max_iter_i))

    def _init():
        return _haydock_init_block_jit(d_block, constrain=constrain, inner_real=inner_real)

    def _chunk(state, step_offset, n_act):
        ctrl = jnp.asarray([int(step_offset), max_iter_i, int(n_act)], dtype=jnp.int32)
        return _haydock_chunk_block_jit(
            matvec_block, state, eff_chunk, ctrl,
            constrain=constrain, inner_real=inner_real,
        )

    return _run_haydock_adaptive_loop(
        _init,
        _chunk,
        max_iter=max_iter_i,
        chunk_size=eff_chunk,
        omegas_Ry=np.asarray(omegas_Ry, dtype=np.float64),
        eta_Ry=float(eta_Ry),
        tol=float(tol),
        terminator=bool(terminator),
        min_consecutive=int(min_consecutive),
        agree_stop=False,
    )


def haydock_coefficients(
    data,
    mesh_xy,
    d_block_np,
    n_iter,
    *,
    omegas_Ry=None,
    eta_Ry=None,
    tol=None,
    chunk_size: int = HAYDOCK_DEFAULT_CHUNK,
    terminator: bool = True,
    min_consecutive: int = HAYDOCK_DEFAULT_CONSECUTIVE,
    return_info: bool = False,
):
    """``(alphas, betas, norms)`` (host) of the Haydock recursion on a loaded payload.

    ``d_block_np`` is the ``(n_pol, n_cond_pad, n_val_pad, nk)`` seed block
    (``build_dipole_vector_bse`` rows of the requested polarizations).  It is
    placed straight onto the trial layout ``sh.X`` (no whole copy on one
    device), and every device array enters the compiled recursion as an
    argument.  ``data["W_R"]`` is used when present (the eigensolve's), else
    built once by ``bse_davidson_helpers.payload_w_r``.

    When ``omegas_Ry`` and ``eta_Ry`` are supplied with ``tol > 0`` (or default
    ``tol = None``), runs chunked adaptive stopping via a single fixed-shape
    compiled chunk program (:func:`haydock_chunk_program`) capped at ``n_iter``.
    When ``omegas_Ry`` is omitted (or ``tol <= 0``), runs the fixed ``n_iter``
    steps via :func:`haydock_program` for full backward compatibility.
    """
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    from .bse_stack_matvec import factorized_v_slices

    n_iter_i = int(n_iter)
    sh = make_bse_shardings(mesh_xy)
    kgrid = (int(data["nkx"]), int(data["nky"]), int(data["nkz"]))
    W_R = payload_w_r(data, mesh_xy, sh)
    from common import timing
    from common.collectives import device_put_process_local
    d_seed = device_put_process_local(d_block_np, sh.X)
    psi_c_Y_cX, psi_v_X_vY = factorized_v_slices(data, mesh_xy)
    eps_c_shifted = head_shifted_eps_c(data["eps_c"], data)
    exchange_channel = data.get("exchange_channel", "singlet")

    use_adaptive = (
        omegas_Ry is not None
        and eta_Ry is not None
        and (tol is None or float(tol) > 0.0)
    )
    if use_adaptive:
        eff_tol = HAYDOCK_DEFAULT_TOL if tol is None else float(tol)
        eff_chunk = max(1, min(int(chunk_size), n_iter_i))
        rep = NamedSharding(mesh_xy, P())
        init_prog = _haydock_init_program_cached(mesh_xy)
        chunk_prog = haydock_chunk_program(mesh_xy, kgrid, eff_chunk, exchange_channel)

        def _init():
            return init_prog(d_seed)

        def _chunk(state, step_offset, n_act):
            s_curr, s_prev, b_curr, alive = state
            ctrl = device_put_process_local(
                np.asarray([int(step_offset), n_iter_i, int(n_act)], dtype=np.int32),
                rep,
            )
            return chunk_prog(
                s_curr, s_prev, b_curr, alive, ctrl,
                data["psi_c_X"], data["psi_v_Y"], psi_c_Y_cX, psi_v_X_vY,
                eps_c_shifted, data["eps_v"], W_R, data["V_q0"],
            )

        with timing.section(
            "bse.haydock.iterate", announce=True,
            label=f"Haydock recursion (adaptive <= {n_iter_i} steps)",
        ):
            alphas_np, betas_np, norms_np, info = _run_haydock_adaptive_loop(
                _init,
                _chunk,
                max_iter=n_iter_i,
                chunk_size=eff_chunk,
                omegas_Ry=np.asarray(omegas_Ry, dtype=np.float64),
                eta_Ry=float(eta_Ry),
                tol=eff_tol,
                terminator=bool(terminator),
                min_consecutive=int(min_consecutive),
                agree_stop=True,
            )
        return (alphas_np, betas_np, norms_np, info) if return_info else (alphas_np, betas_np, norms_np)

    with timing.section("bse.haydock.iterate", announce=True, label=f"Haydock recursion ({n_iter_i} steps)"):
        alphas, betas, norms = haydock_program(
            mesh_xy, kgrid, n_iter_i, exchange_channel)(
            d_seed, data["psi_c_X"], data["psi_v_Y"], psi_c_Y_cX, psi_v_X_vY,
            eps_c_shifted, data["eps_v"], W_R, data["V_q0"])
        alphas_np, betas_np, norms_np = np.asarray(alphas), np.asarray(betas), np.asarray(norms)
    if return_info:
        info = {
            "steps_done": n_iter_i,
            "max_iter": n_iter_i,
            "converged": False,
            "reason": "fixed",
            "max_rel_diff": None,
            "tol": 0.0 if tol is not None else None,
            "chunk_size": n_iter_i,
            "terminator": bool(terminator),
            "n_chunks": 1,
            "summary": f"fixed {n_iter_i} steps (adaptive stopping disabled)",
        }
        return alphas_np, betas_np, norms_np, info
    return alphas_np, betas_np, norms_np


#: Header of column 4 of ``absorption_haydock*_eh.dat``: the transition sum at
#: the DFT/QP transition energies with the same prefactor and broadening as ε₂.
HAYDOCK_COLUMN4 = "eps2(omega) without electron-hole interaction"


def haydock_sqrt_terminator(z, a_inf: float, b_inf: float) -> np.ndarray:
    """Causal Haydock–Nex asymptotic square-root terminator ``t(z)``.

    Solves the semi-infinite constant-chain continued-fraction fixed point
    (Haydock 1980; Benedict, Shirley & Bohn 1998):

        t(z) = b_∞² / (z − a_∞ − t(z))
             = ((z − a_∞) − √((z − a_∞)² − 4 b_∞²)) / 2

    evaluated in the branch-cut-free, cancellation-free form for ``Im(z) >= 0``:

        u = z − a_∞
        s(u) = √(u − 2 b_∞) · √(u + 2 b_∞)
        t(z) = 2 b_∞² / (u + s(u))

    which guarantees ``Im(t(z)) <= 0`` everywhere on the upper half-plane,
    ``t(z) -> b_∞² / z`` as ``|z| -> ∞``, and causal ``-Im(g(z)) >= 0``.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    a = float(a_inf)
    b = float(b_inf)
    if not (np.isfinite(a) and np.isfinite(b) and b > 0.0):
        return np.zeros_like(z_arr)
    u = z_arr - a
    # Normalize -0.0j -> +0.0j so real-axis evaluations stay on the causal +i0+ edge.
    u = np.where(u.imag == 0.0, u.real + 0.0j, u)
    s = np.sqrt(u - 2.0 * b) * np.sqrt(u + 2.0 * b)
    return (2.0 * b * b) / (u + s)


def _estimate_haydock_terminator_params(
    alphas_row: np.ndarray,
    betas_row: np.ndarray,
    n_eff: int,
    *,
    min_steps: int = HAYDOCK_TERMINATOR_MIN_STEPS,
) -> tuple[float, float] | None:
    """Robustly estimate asymptotic ``(a_inf, b_inf)`` from the recursion tail.

    Uses the median over a symmetric even-length tail window (so period-2 gap
    oscillations and occasional ghost outliers do not bias the estimate).
    Returns ``None`` if fewer than ``min_steps`` active steps ran, if the final
    step hit Krylov breakdown, or if the tail is degenerate / non-finite.
    """
    if n_eff < int(min_steps):
        return None
    has_last_beta = betas_row.size >= n_eff
    b_active = betas_row[:n_eff] if has_last_beta else betas_row[:n_eff - 1]
    if b_active.size == 0 or not np.all(np.isfinite(b_active)):
        return None
    b_scale = float(np.max(b_active))
    if not (np.isfinite(b_scale) and b_scale > 0.0):
        return None
    # Exact or near-exact breakdown on the final step -> Krylov subspace is closed.
    if has_last_beta and float(betas_row[n_eff - 1]) <= 1e-12 * b_scale:
        return None
    tail_len = max(6, (n_eff // 2) & ~1)
    a_tail = alphas_row[n_eff - tail_len : n_eff]
    b_tail = b_active[-tail_len:]
    if not (np.all(np.isfinite(a_tail)) and np.all(np.isfinite(b_tail))):
        return None
    a_inf = float(np.median(a_tail))
    b_inf = float(np.median(b_tail))
    if not (np.isfinite(a_inf) and np.isfinite(b_inf) and b_inf > 1e-12 * b_scale):
        return None
    return a_inf, b_inf


def write_haydock_outputs(*, out_prefix, directions, labels, alphas, betas, norms,
                          d_alpha, de_cv, V_cell, nk, eta_eV, n_spin, n_spinor,
                          omega_min_eV, omega_max_eV, n_omega, no_eps1,
                          n_iter, terminator: bool = True, metadata=None):
    """ε₂ (continued fraction), the independent-particle ε₂ (column 4 of the
    ``.dat``, h5 dataset ``jdos``), optionally ε₁ (Kramers-Kronig), and
    the per-polarization ``.dat`` files plus ``<out_prefix>.h5``; rank 0 writes.

    ``directions`` (n_pol, 3) are the Cartesian unit polarizations of the
    recursions run (rows of ``alphas``, ``absorption_common.polarization_directions``)
    and ``labels`` their names: ``b1 b2 b3`` for the three axes, ``e`` for a
    deck ``polarization``.  The h5 arrays carry one column per direction.
    Returns the ``.dat`` paths (on every rank).
    """
    omegas_eV = np.linspace(omega_min_eV, omega_max_eV, n_omega)
    omegas_Ry = omegas_eV / RYD2EV
    eta_Ry = eta_eV / RYD2EV
    eps2, term_info = absorption_from_haydock(
        omegas_Ry, eta_Ry, alphas, betas, norms, V_cell, nk, n_spin, n_spinor,
        terminator=bool(terminator), return_terminator_info=True,
    )
    jdos = jdos_from_transitions(
        project_dipoles(d_alpha, directions), de_cv, omegas_Ry, V_cell, nk, eta_Ry,
        n_spin, n_spinor)
    if no_eps1:
        eps1 = np.ones_like(eps2)
    else:
        eps1 = np.stack([kramers_kronig_eps1(omegas_Ry, eps2[:, a])
                         for a in range(eps2.shape[1])], axis=1)
    if not (np.all(np.isfinite(eps2)) and np.all(np.isfinite(eps1))
            and np.all(np.isfinite(jdos))):
        raise ValueError(
            "GATE haydock_nonfinite_spectrum: got non-finite values in Haydock "
            f"absorption spectrum (eps2_finite={bool(np.all(np.isfinite(eps2)))}, "
            f"eps1_finite={bool(np.all(np.isfinite(eps1)))}, "
            f"jdos_finite={bool(np.all(np.isfinite(jdos)))}); "
            "want all finite spectral entries before writing output files; "
            "why: writing NaN/Inf silently produces invalid .dat/.h5 with rc=0; "
            "fix: inspect dipole norms, Haydock (alpha, beta), and eta_eV > 0"
        )
    # ONE writer.  The (α, β) are replicated, so every rank holds the same
    # spectrum; at P>1 four ranks truncating the same h5 collided ("Unable to
    # synchronously create file (file signature not found)", rc 137 on
    # 2026-09-24's P4 gate run, before and after the stack-matvec move).
    out_prefix_p = Path(out_prefix)
    # every Haydock file carries the prefix: <prefix>_b1_eh.dat ... and <prefix>.h5
    dat_paths = [str(out_prefix_p.with_name(
        f"{out_prefix_p.name}_eh.dat" if label == "e"
        else f"{out_prefix_p.name}_{label}_eh.dat")) for label in labels]
    from common.collectives import rank0_transaction

    out_h5 = out_prefix_p.with_name(f"{out_prefix_p.name}.h5")
    term_applied = np.asarray(term_info["applied"], dtype=bool)
    term_kind = (
        "haydock_nex_sqrt" if bool(np.any(term_applied))
        else ("off" if not bool(terminator) else "none")
    )

    def _write_haydock_outputs():
        for col, label in enumerate(labels):
            out_dat = dat_paths[col]
            # BerkeleyGW's four header lines only; the run's facts go to the log
            # and to the .h5 below.
            e = np.asarray(directions[col], dtype=np.float64)
            write_absorption_dat(out_dat, omegas_eV, eps2[:, col], eps1[:, col],
                                 jdos[:, col], col4=HAYDOCK_COLUMN4)
            term_txt = (
                f"haydock_nex_sqrt(a_inf={term_info['a_inf_Ry'][col]:.4f}, "
                f"b_inf={term_info['b_inf_Ry'][col]:.4f} Ry)"
                if bool(term_applied[col]) else ("off" if not bool(terminator) else "none")
            )
            log.info(f"[haydock] wrote {out_dat}: polarization {label} = Cartesian "
                     f"({e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}), V_cell = {V_cell:.6f} bohr^3, "
                     f"N_k = {nk}, eta = {eta_eV:.4f} eV, n_spin = {n_spin}, "
                     f"n_spinor = {n_spinor}, n_iter = {n_iter}, terminator = {term_txt}, "
                     f"|d| = {norms[col]:.6e}")
        write_absorption_h5(
            out_h5,
            omegas_eV=omegas_eV,
            eps2_3pol=eps2, eps1_3pol=eps1, jdos_3pol=jdos,
            haydock_alphas=alphas, haydock_betas=betas, haydock_norms=norms,
            metadata={
                "route": "haydock",
                "V_cell_bohr3": V_cell,
                "N_k": nk,
                "eta_eV": eta_eV,
                "n_spin": n_spin,
                "n_spinor": n_spinor,
                "n_iter": n_iter,
                "terminator": term_kind,
                "haydock_terminator": bool(terminator),
                "terminator_applied": term_applied,
                "terminator_a_inf_Ry": term_info["a_inf_Ry"],
                "terminator_b_inf_Ry": term_info["b_inf_Ry"],
                "polarizations": " ".join(labels),
                "polarization_vectors": np.asarray(directions, dtype=np.float64).tolist(),
                **(metadata or {}),
            },
        )
        log.info(f"[haydock] wrote {out_h5}")

    rank0_transaction(
        out_h5,
        stage="bse.haydock.write_outputs",
        write=_write_haydock_outputs,
    )
    return dat_paths


def absorption_from_haydock(
    omegas_Ry, eta_Ry, alphas, betas, norms,
    V_cell, n_k, n_spin, n_spinor,
    *,
    terminator: bool = True,
    return_terminator_info: bool = False,
):
    """Build ε₂(ω) from the Haydock (α_n, β_n) coefficients.

    Evaluates the backward continued fraction independently per row of ``alphas``
    (polarization):

        g(z) = 1 / (z − α_0 − β_0² / (z − α_1 − … − β_{n−2}² / (z − α_{n−1} − t(z))))
        ε_2(ω) = (16π² / (V_cell · N_k · n_spin · n_spinor)) · ‖d‖² · (−Im g(ω + iη) / π)

    When ``terminator=True`` (default) and no Krylov breakdown occurred with at
    least :data:`HAYDOCK_TERMINATOR_MIN_STEPS` steps, ``t(z)`` is initialized with
    the causal Haydock–Nex asymptotic square-root terminator
    (:func:`haydock_sqrt_terminator`); otherwise ``t(z) = 0``.
    """
    omegas_Ry = np.asarray(omegas_Ry, dtype=np.float64)
    alphas = np.asarray(alphas, dtype=np.float64)                            # (n_pol, n_iter)
    betas = np.asarray(betas, dtype=np.float64)
    norms = np.asarray(norms, dtype=np.float64)
    z = omegas_Ry + 1j * float(eta_Ry)
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    n_pol, n_iter = alphas.shape
    eps2 = np.zeros((omegas_Ry.size, n_pol), dtype=np.float64)
    term_applied = [False] * n_pol
    a_infs = np.full(n_pol, np.nan, dtype=np.float64)
    b_infs = np.zeros(n_pol, dtype=np.float64)

    for a in range(n_pol):
        if not (np.isfinite(norms[a]) and norms[a] > 0.0):
            eps2[:, a] = 0.0
            continue
        # Truncate at first Krylov breakdown (betas[a, k] <= 0) so dead trailing
        # entries never divide by zero or poison the backward continued fraction.
        n_eff = n_iter
        broke_down = False
        if n_iter > 1:
            dead = np.flatnonzero(betas[a, :n_iter - 1] <= 0.0)
            if dead.size:
                n_eff = int(dead[0]) + 1
                broke_down = True
        if not (
            np.all(np.isfinite(alphas[a, :n_eff]))
            and np.all(np.isfinite(betas[a, :max(0, n_eff - 1)]))
        ):
            eps2[:, a] = np.nan
            continue
        cf = np.zeros_like(z)
        if terminator and not broke_down:
            est = _estimate_haydock_terminator_params(alphas[a], betas[a], n_eff)
            if est is not None:
                a_inf, b_inf = est
                cf = haydock_sqrt_terminator(z, a_inf, b_inf)
                term_applied[a] = True
                a_infs[a] = a_inf
                b_infs[a] = b_inf
        for n in range(n_eff - 1, 0, -1):
            cf = (betas[a, n - 1] ** 2) / (z - alphas[a, n] - cf)
        g = 1.0 / (z - alphas[a, 0] - cf)
        eps2[:, a] = -pref * (norms[a] ** 2) * g.imag / np.pi

    if return_terminator_info:
        return eps2, {
            "requested": bool(terminator),
            "applied": term_applied,
            "a_inf_Ry": a_infs,
            "b_inf_Ry": b_infs,
        }
    return eps2
