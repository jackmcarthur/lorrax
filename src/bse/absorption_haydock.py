"""ε₂(ω) via Haydock continued fraction — eigenvector-free route.

LIBRARY ONLY since 2026-12-01.  ``python -m bse.absorption_haydock`` was
retired: ``haydock = true`` in the input file of ``python -m bse.bse_jax`` runs
this recursion on the eigensolve's payload (:func:`haydock_coefficients`,
:func:`write_haydock_outputs`).

Mirrors BGW's ``BSE/haydock.f90 → iterate.f90 → absh.f90`` pathway:

  - seed Lanczos at the dipole vector ``|d^α⟩``, one per polarisation
    α ∈ {x, y, z};  3-block recursion shares the BSE matvec
  - iterate ``n_iter`` steps without reorthogonalisation, accumulating
    ``α_n`` and ``β_n``  (``β_n`` already factored out of the next vector)
  - at evaluation time, build ε₂(ω) from the backward continued fraction:

        g(z) = 1 / (z − α_1 − β_1²/(z − α_2 − β_2²/(z − α_3 − …)))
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


@jax.jit(static_argnames=("matvec_block", "n_iter", "constrain", "inner_real", "progress_stride"))
def haydock_recursion_block(matvec_block, d_block, n_iter, constrain=_identity,
                            inner_real=_default_inner_real, progress_stride=None):
    """Run a block Haydock recurrence (no reorthogonalisation).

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
    norm2 = jnp.maximum(inner_real(d_block, d_block), 0.0)                   # (block,)
    norms = jnp.sqrt(norm2)
    alive0 = norms > 0.0
    bcast = (-1,) + (1,) * (d_block.ndim - 1)
    safe_norms = jnp.where(alive0, norms, 1.0)
    s_curr = constrain(jnp.where(
        alive0.reshape(bcast), d_block / safe_norms.reshape(bcast), 0.0))
    s_prev = constrain(jnp.zeros_like(s_curr))

    def body(carry, step_idx):
        s_curr, s_prev, b_curr, alive = carry
        Hs = constrain(matvec_block(s_curr))
        a = jnp.where(alive, inner_real(s_curr, Hs), 0.0)                    # (block,)
        a_b = a.reshape(bcast)
        b_b = b_curr.reshape(bcast)
        r = constrain(jnp.where(
            alive.reshape(bcast), Hs - a_b * s_curr - b_b * s_prev, 0.0))
        b_next_raw = jnp.sqrt(jnp.maximum(inner_real(r, r), 0.0))            # (block,)
        hs_norm = jnp.sqrt(jnp.maximum(inner_real(Hs, Hs), 0.0))
        eps_breakdown = 1e-14 * jnp.maximum(hs_norm, 1.0)
        still_alive = alive & (b_next_raw > eps_breakdown)
        b_next = jnp.where(still_alive, b_next_raw, 0.0)
        safe_b = jnp.where(still_alive, b_next_raw, 1.0)
        s_next = constrain(jnp.where(
            still_alive.reshape(bcast), r / safe_b.reshape(bcast), 0.0))
        s_prev_next = constrain(jnp.where(still_alive.reshape(bcast), s_curr, 0.0))
        if stride > 0:
            step1 = step_idx + jnp.int32(1)
            should_log = ((step1 % jnp.int32(stride)) == 0) | (step1 == jnp.int32(n_iter_i))

            def _emit(args):
                s_v, b_v = args
                jax.debug.callback(_haydock_progress_cb, s_v, n_iter_i, b_v, ordered=False)
                return ()

            lax.cond(should_log, _emit, lambda _: (), (step1, jnp.max(b_next)))
        return (s_next, s_prev_next, b_next, still_alive), (a, b_next)

    init_b = jnp.zeros(d_block.shape[0], dtype=jnp.float64)
    (_, _, _, _), (alphas_T, betas_T) = lax.scan(
        body, (s_curr, s_prev, init_b, alive0), jnp.arange(n_iter_i, dtype=jnp.int32))
    # scan stacks along axis 0 → transpose to (block, n_iter)
    return alphas_T.T, betas_T.T, norms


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


def haydock_coefficients(data, mesh_xy, d_block_np, n_iter):
    """``(alphas, betas, norms)`` (host) of the Haydock recursion on a loaded payload.

    ``d_block_np`` is the ``(n_pol, n_cond_pad, n_val_pad, nk)`` seed block
    (``build_dipole_vector_bse`` rows of the requested polarizations).  It is
    placed straight onto the trial layout ``sh.X`` (no whole copy on one
    device), and every device array enters :func:`haydock_program` as an
    argument.  ``data["W_R"]`` is used when present (the eigensolve's), else
    built once by ``bse_davidson_helpers.payload_w_r``.
    """
    from .bse_stack_matvec import factorized_v_slices

    sh = make_bse_shardings(mesh_xy)
    kgrid = (int(data["nkx"]), int(data["nky"]), int(data["nkz"]))
    W_R = payload_w_r(data, mesh_xy, sh)
    from common import timing
    from common.collectives import device_put_process_local
    d_seed = device_put_process_local(d_block_np, sh.X)
    psi_c_Y_cX, psi_v_X_vY = factorized_v_slices(data, mesh_xy)
    with timing.section("bse.haydock.iterate", announce=True, label=f"Haydock recursion ({int(n_iter)} steps)"):
        alphas, betas, norms = haydock_program(
            mesh_xy, kgrid, int(n_iter), data.get("exchange_channel", "singlet"))(
            d_seed, data["psi_c_X"], data["psi_v_Y"], psi_c_Y_cX, psi_v_X_vY,
            head_shifted_eps_c(data["eps_c"], data), data["eps_v"], W_R,
            data["V_q0"])
        alphas_np, betas_np, norms_np = np.asarray(alphas), np.asarray(betas), np.asarray(norms)
    return alphas_np, betas_np, norms_np


#: Header of column 4 of ``absorption_haydock*_eh.dat``: the transition sum at
#: the DFT/QP transition energies with the same prefactor and broadening as ε₂.
HAYDOCK_COLUMN4 = "eps2(omega) without electron-hole interaction"


def write_haydock_outputs(*, out_prefix, directions, labels, alphas, betas, norms,
                          d_alpha, de_cv, V_cell, nk, eta_eV, n_spin, n_spinor,
                          omega_min_eV, omega_max_eV, n_omega, no_eps1,
                          n_iter, metadata=None):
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
    eps2 = absorption_from_haydock(
        omegas_Ry, eta_Ry, alphas, betas, norms, V_cell, nk, n_spin, n_spinor)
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

    def _write_haydock_outputs():
        for col, label in enumerate(labels):
            out_dat = dat_paths[col]
            # BerkeleyGW's four header lines only; the run's facts go to the log
            # and to the .h5 below.
            e = np.asarray(directions[col], dtype=np.float64)
            write_absorption_dat(out_dat, omegas_eV, eps2[:, col], eps1[:, col],
                                 jdos[:, col], col4=HAYDOCK_COLUMN4)
            log.info(f"[haydock] wrote {out_dat}: polarization {label} = Cartesian "
                     f"({e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}), V_cell = {V_cell:.6f} bohr^3, "
                     f"N_k = {nk}, eta = {eta_eV:.4f} eV, n_spin = {n_spin}, "
                     f"n_spinor = {n_spinor}, n_iter = {n_iter}, |d| = {norms[col]:.6e}")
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
):
    """Build ε₂(ω) from the Haydock (α_n, β_n) coefficients.

    One independent continued fraction per row of ``alphas`` (polarisation).
    """
    alphas = np.asarray(alphas)                                              # (n_pol, n_iter)
    betas = np.asarray(betas)
    norms = np.asarray(norms)
    z = omegas_Ry + 1j * eta_Ry
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    n_pol, n_iter = alphas.shape
    eps2 = np.zeros((omegas_Ry.size, n_pol), dtype=np.float64)
    for a in range(n_pol):
        if not (np.isfinite(norms[a]) and norms[a] > 0.0):
            eps2[:, a] = 0.0
            continue
        # Truncate at first Krylov breakdown (betas[a, k] <= 0) so dead trailing
        # entries never divide by zero or poison the backward continued fraction.
        n_eff = n_iter
        if n_iter > 1:
            dead = np.flatnonzero(betas[a, :n_iter - 1] <= 0.0)
            if dead.size:
                n_eff = int(dead[0]) + 1
        if not (
            np.all(np.isfinite(alphas[a, :n_eff]))
            and np.all(np.isfinite(betas[a, :max(0, n_eff - 1)]))
        ):
            eps2[:, a] = np.nan
            continue
        cf = np.zeros_like(z)
        for n in range(n_eff - 1, 0, -1):
            cf = (betas[a, n - 1] ** 2) / (z - alphas[a, n] - cf)
        g = 1.0 / (z - alphas[a, 0] - cf)
        eps2[:, a] = -pref * (norms[a] ** 2) * g.imag / np.pi
    return eps2
