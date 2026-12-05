"""Phase 10 Lane 1 verification suite: BSE roofline, solvers, non-TDA, occupations, densify & QP rotation.

Covers every Wave 10 Lane 1 deliverable and surgical fix on CPU (1x1 and 2x2 meshes):
  1. Vectorized transition spectrum (blocked GEMM replacing 1500-step lax.scan) & Kramers-Kronig (<1e-13).
  2. Auto structural plan_key reuse in solve_bse_sharded (0 re-trace on 2nd call; False opts out).
  3. 2-tier _active_blocks in davidson_fixed (<=2 distinct apply_H widths traced across all ranks).
  4. haydock_program LRU caching & zero-lax.scan single-trial fast path in bse_stack_matvec.
  5. occupation_start_block lowest-dE active seeding + normalization & folded occupation exact diagonal.
  6. Surgical A: init_bse_subspace preserves live transitions with energy <= 0 (un-scissored H2- bug).
  7. Surgical B: chol_qr fallback uses jax.vmap (zero lax.map / AllGather loop in HLO; <1e-13 accuracy).
  8. Non-TDA Cholesky-direct PD check (0 upfront eigh_local(K) calls on PD; refuses indefinite & marginal)
     and bse_sp_davidson power-of-two width bucketing + batched host panel gather.
  9. bse_densify: hoisted @lru_cache _split_pad_kernel, on-device _position_in_fine_states & SVD.
 10. bse_qp_rotation: 2D-sharded star_relation_residuals, _source_band_matrices_sharded, unitarity & column slice.
 11. payload_w_r static-real zero-sync float64 fast path & active_subspace CUDA devsize wiring.
 12. C++ kconv_outer_cuda_ffi.cc unified planner invariants & rtc_build.cc / CMakeLists.txt source checks.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from common.collectives import gather_to_host  # noqa: E402
from lxkit import device_put_process_local  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]


def _mesh(side: int) -> Mesh:
    if jax.device_count() < side * side:
        pytest.skip(f"need {side * side} host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P4: Vectorized transition spectrum & Kramers-Kronig
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", (1, 2))
@pytest.mark.parametrize("broadening", ("lorentzian", "gaussian"))
@pytest.mark.parametrize("n_omega", (64, 300))
def test_vectorized_transition_spectrum_matches_exact_formula(side, broadening, n_omega):
    """Blocked vectorized _transition_spectrum_program matches explicit sum to <1e-13."""
    from bse.absorption_common import _transition_spectrum_program

    mesh = _mesh(side)
    rng = np.random.default_rng(101 + side + n_omega)
    nk, nc, nv = 8, 4, 4
    d_np = (rng.standard_normal((3, nk, nc, nv)) + 1j * rng.standard_normal((3, nk, nc, nv)))
    de_np = rng.uniform(0.5, 6.0, size=(nk, nc, nv))
    de_np[0, 0, 0] = np.inf  # padded/non-finite transition must be excluded cleanly
    omega_np = np.linspace(0.0, 8.0, n_omega)
    eta = 0.15

    sh_d = NamedSharding(mesh, P(None, None, "x", "y"))
    sh_e = NamedSharding(mesh, P(None, "x", "y"))
    sh_r = NamedSharding(mesh, P())
    fn = _transition_spectrum_program(mesh, broadening)
    got = np.asarray(gather_to_host(fn(
        device_put_process_local(d_np, sh_d),
        device_put_process_local(de_np, sh_e),
        device_put_process_local(omega_np, sh_r),
        jnp.asarray(eta, dtype=jnp.float64),
    )))

    # Reference formula (exact double-precision sum over finite transitions: 3 pols + jdos).
    live = np.isfinite(de_np).reshape(-1)
    de = np.where(live, de_np.reshape(-1), 0.0)
    w_dip = (np.abs(d_np) ** 2).reshape(3, -1)
    w_all = np.vstack([w_dip, np.ones((1, de.size))])
    w_all = np.where(live[None, :], w_all, 0.0)
    diff = omega_np[:, None] - de[None, :]
    if broadening == "lorentzian":
        kern = (eta / np.pi) / (diff * diff + eta * eta)
    else:
        kern = np.exp(-0.5 * (diff / eta) ** 2) / (eta * np.sqrt(2.0 * np.pi))
    ref = kern @ w_all.T
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("n_omega", (128, 600))
def test_vectorized_kramers_kronig_matches_loop_reference(n_omega):
    """Blocked matrix-vector kramers_kronig_eps1 matches original scalar loop to <1e-14."""
    from bse.absorption_common import kramers_kronig_eps1

    omega = np.linspace(0.0, 12.0, n_omega)
    eps2 = np.exp(-0.5 * ((omega - 3.5) / 0.4) ** 2) + 0.6 * np.exp(-0.5 * ((omega - 6.2) / 0.7) ** 2)
    got = kramers_kronig_eps1(omega, eps2)

    # Exact original loop formula.
    dw = np.gradient(omega)
    ref = np.ones_like(omega)
    for i in range(n_omega):
        mask = np.arange(n_omega) != i
        w = omega[mask]
        denom = w * w - omega[i] * omega[i]
        safe = np.abs(denom) > 1e-12
        integrand = np.where(safe, w * eps2[mask] / np.where(safe, denom, 1.0), 0.0)
        ref[i] = 1.0 + (2.0 / np.pi) * np.sum(dw[mask] * integrand)

    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. P1: Auto structural plan_key reuse + opt-out in solve_bse_sharded
# ---------------------------------------------------------------------------

def test_auto_plan_key_reuses_compiled_davidson_plan_and_supports_opt_out():
    """Repeated solve_bse_sharded reuses DavidsonPlan with 0 re-trace; False opts out."""
    import importlib
    import ffi.fft as _fft
    from bse.bse_solve import solve_bse_sharded

    dav = importlib.import_module("solvers.davidson")

    mesh = _mesh(1)
    rng = np.random.default_rng(202)
    nkx, nky, nkz = 2, 1, 1
    nk = nkx * nky * nkz
    nc, nv, nmu = 4, 4, 4
    psi_c = rng.standard_normal((nk, nc, 1, nmu)) + 1j * rng.standard_normal((nk, nc, 1, nmu))
    psi_v = rng.standard_normal((nk, nv, 1, nmu)) + 1j * rng.standard_normal((nk, nv, 1, nmu))
    eps_v = np.tile(np.linspace(-1.0, -0.2, nv), (nk, 1))
    eps_c = np.tile(np.linspace(0.5, 2.0, nc), (nk, 1))
    V0 = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
    V0 = 0.02 * (V0 + V0.conj().T)
    M = np.einsum("kcsu,kvsu->kcvu", psi_c.conj(), psi_v)

    data = {
        "nkx": nkx, "nky": nky, "nkz": nkz,
        "n_cond": nc, "n_val": nv, "n_cond_pad": nc, "n_val_pad": nv,
        "psi_c_X": device_put_process_local(psi_c, NamedSharding(mesh, P(None, "x", None, None))),
        "psi_v_X": device_put_process_local(psi_v, NamedSharding(mesh, P(None, "y", None, None))),
        "psi_c_Y": None, "psi_v_Y": None,
        "eps_c": device_put_process_local(eps_c, NamedSharding(mesh, P(None, "x"))),
        "eps_v": device_put_process_local(eps_v, NamedSharding(mesh, P(None, "y"))),
        "V_q0": device_put_process_local(V0, NamedSharding(mesh, P("x", "y"))),
        "M": device_put_process_local(M, NamedSharding(mesh, P(None, "x", "y", None))),
        "W_q": None, "W_R": None, "coupling_legs": False,
        "exchange_channel": "singlet",
    }

    dav._PLANS.clear()
    dav.TRACE_COUNTS.clear()
    with _fft.xla_reference():
        w1, _, _ = solve_bse_sharded(
            data, mesh, n_eig=2, include_W=False,
            davidson_tol_Ry=1e-4, max_iter=30, davidson_margin=2,
            davidson_precond="bare", davidson_plan_key=None,
        )
        n_plans_1 = len(dav._PLANS)
        traces_1 = sum(dav.TRACE_COUNTS.values())
        assert n_plans_1 == 1

        # Second call with default davidson_plan_key=None MUST reuse cached plan (0 new traces!).
        w2, _, _ = solve_bse_sharded(
            data, mesh, n_eig=2, include_W=False,
            davidson_tol_Ry=1e-4, max_iter=30, davidson_margin=2,
            davidson_precond="bare", davidson_plan_key=None,
        )
        assert len(dav._PLANS) == n_plans_1
        assert sum(dav.TRACE_COUNTS.values()) == traces_1
        np.testing.assert_allclose(w1, w2, rtol=1e-14, atol=1e-14)

        # Explicit davidson_plan_key=False opts out of plan caching.
        w3, _, _ = solve_bse_sharded(
            data, mesh, n_eig=2, include_W=False,
            davidson_tol_Ry=1e-4, max_iter=30, davidson_margin=2,
            davidson_precond="bare", davidson_plan_key=False,
        )
        assert len(dav._PLANS) == n_plans_1
        np.testing.assert_allclose(w1, w3, rtol=1e-14, atol=1e-14)
    dav._PLANS.clear()


# ---------------------------------------------------------------------------
# 3. P1: 2-tier _active_blocks in davidson_fixed
# ---------------------------------------------------------------------------

def test_davidson_fixed_two_tier_active_blocks_limits_traced_widths():
    """plan_davidson traces at most 2 apply_H block widths and converges to <1e-11."""
    from solvers.davidson_fixed import CONVERGED, _tail_block_width, plan_davidson

    assert _tail_block_width(28) == 4
    assert _tail_block_width(16) == 4
    assert _tail_block_width(12) == 2
    assert _tail_block_width(4) == 1
    assert _tail_block_width(1) == 1

    rng = np.random.default_rng(303)
    n, block = 80, 12
    A_raw = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H_np = np.diag(np.linspace(1.0, 12.0, n)) + 0.03 * (A_raw + A_raw.conj().T)
    H_dev = jnp.asarray(H_np, dtype=jnp.complex128)
    diag = jnp.real(jnp.diag(H_dev))

    traced_widths = set()

    def apply_H(H, X):
        traced_widths.add(int(X.shape[0]))
        return X @ H.T

    def precond(H, R, e, _X):
        d = jnp.real(jnp.diag(H))[None, :] - e[:, None]
        return R / jnp.where(jnp.abs(d) > 0.1, d, jnp.where(d >= 0, 0.1, -0.1))

    X0 = jnp.eye(block, n, dtype=jnp.complex128)
    plan = plan_davidson(
        apply_H, precond, n_eig=block, capacity=60, vector_shape=(n,),
        lock_converged=True, n_converge=6,
    )
    vals, vecs, info = plan.solve(H_dev, X0, jnp.float64(1e-10), jnp.int32(80), jnp.int32(20))
    assert int(info.status) == CONVERGED
    assert len(traced_widths) <= 2, f"expected <=2 traced block widths, got {sorted(traced_widths)}"
    assert traced_widths <= {block, _tail_block_width(block)}
    ref = np.linalg.eigvalsh(H_np)[:6]
    np.testing.assert_allclose(np.asarray(vals)[:6], ref, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. P1: haydock_program LRU cache & single-trial zero-scan fast path
# ---------------------------------------------------------------------------

def test_haydock_program_lru_cache_and_single_trial_fast_path():
    """haydock_program caches compiled closures; single-trial matvec emits no trial scan."""
    import ffi.fft as _fft
    from bse.absorption_haydock import _haydock_program_cached, haydock_program
    from bse.bse_stack_matvec import build_bse_stack_matvec, make_bse_shardings

    mesh = _mesh(2)
    _haydock_program_cached.cache_clear()
    with _fft.xla_reference():
        p1 = haydock_program(mesh, (2, 1, 1), n_iter=10, exchange_channel="singlet")
        p2 = haydock_program(mesh, (2, 1, 1), n_iter=10, exchange_channel="singlet")
        p3 = haydock_program(mesh, (2, 1, 1), n_iter=10, exchange_channel="triplet")
        assert p1 is p2
        assert p1 is not p3
        assert _haydock_program_cached.cache_info().hits >= 1

        # Single-trial matvec with W takes zero-scan fast path inside _eval_block_outer_or_xla.
        sh = make_bse_shardings(mesh)
        matvec = build_bse_stack_matvec(mesh, 2, 1, 1)
        nk, nc, nv, nmu = 2, 4, 4, 4
        rng = np.random.default_rng(314)
        pc = rng.standard_normal((nk, nc, 1, nmu)) + 1j * rng.standard_normal((nk, nc, 1, nmu))
        pv = rng.standard_normal((nk, nv, 1, nmu)) + 1j * rng.standard_normal((nk, nv, 1, nmu))
        ec = np.tile(np.linspace(0.5, 2.0, nc), (nk, 1))
        ev = np.tile(np.linspace(-1.0, -0.2, nv), (nk, 1))
        W_R = rng.standard_normal((nmu, nmu, 2, 1, 1))
        V0 = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
        M = np.einsum("kcsu,kvsu->kcvu", pc.conj(), pv)
        X1 = rng.standard_normal((1, nc, nv, nk)) + 1j * rng.standard_normal((1, nc, nv, nk))
        args = (
            device_put_process_local(X1, sh.X),
            device_put_process_local(pc, sh.psi_x),
            device_put_process_local(pc, sh.psi_y),
            device_put_process_local(pv, sh.psi_x),
            device_put_process_local(pv, sh.psi_y),
            device_put_process_local(ec, sh.eps),
            device_put_process_local(ev, sh.eps),
            device_put_process_local(W_R, sh.W),
            device_put_process_local(V0, sh.V),
            device_put_process_local(M, sh.M),
        )
        jaxpr = jax.make_jaxpr(matvec)(*args)
        assert not any(eqn.primitive.name == "scan" for eqn in jaxpr.jaxpr.eqns)


# ---------------------------------------------------------------------------
# 5 & 6. P6 + Surgical A: occupation_start_block, folded exact diag, init_bse_subspace <= 0
# ---------------------------------------------------------------------------

def test_occupation_start_block_and_folded_exact_diagonal():
    """occupation_start_block seeds lowest-dE active unit vectors; exact diag folds weights."""
    from bse.bse_davidson_helpers import (
        build_bse_exact_diagonal,
        occupation_diagonal,
        occupation_start_block,
    )
    from bse.bse_preconditioner import MASKED_PAIR_RY

    mesh = _mesh(2)
    rng = np.random.default_rng(404)
    nk, nc, nv, nmu = 4, 4, 4, 4
    eps_v = np.tile(np.array([-0.8, -0.5, -0.3, -0.1]), (nk, 1))
    eps_c = np.tile(np.array([0.2, 0.6, 1.1, 1.8]), (nk, 1))
    # Mask the lowest transition (c=0, v=3, k=0) to verify active-only seeding!
    weights = np.ones((nc, nv, nk), dtype=np.float64) * 0.75
    weights[0, 3, :] = 0.0
    weights[1, 3, 0] = 0.0

    X0 = occupation_start_block(
        eps_c, eps_v, weights, n_rows=6, n_cond=nc, n_val=nv,
        mesh=mesh, sharding=NamedSharding(mesh, P(None, "x", "y", None)),
    )
    X0_h = np.asarray(gather_to_host(X0))
    assert X0_h.shape == (6, nc, nv, nk)
    # Zero support on every masked transition.
    assert np.max(np.abs(X0_h[:, weights == 0.0])) == 0.0
    # Every row is unit-norm and mutually orthonormal.
    flat = X0_h.reshape(6, -1)
    np.testing.assert_allclose(flat @ flat.conj().T, np.eye(6), atol=1e-12)
    # Row 0 MUST be an active lowest-dE unit vector (not a dense random Gaussian!).
    dE = eps_c.T[:, None, :] - eps_v.T[None, :, :]
    active_dE = np.where(weights > 0.0, dE, np.inf)
    best_flat = int(np.argmin(active_dE))
    assert np.isclose(np.max(np.abs(flat[0])), 1.0, atol=1e-13)
    assert np.isclose(np.abs(flat[0, best_flat]), 1.0, atol=1e-13)

    # Folded occupation_weights inside build_bse_exact_diagonal matches occupation_diagonal.
    psi_c = rng.standard_normal((nk, nc, 1, nmu)) + 1j * rng.standard_normal((nk, nc, 1, nmu))
    psi_v = rng.standard_normal((nk, nv, 1, nmu)) + 1j * rng.standard_normal((nk, nv, 1, nmu))
    V0 = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
    V0 = 0.05 * (V0 + V0.conj().T)
    W0 = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
    W0 = 0.04 * (W0 + W0.conj().T)
    M = np.einsum("kcsu,kvsu->kcvu", psi_c.conj(), psi_v)

    diag_sh = NamedSharding(mesh, P("x", "y", None))
    ec_d = device_put_process_local(eps_c, NamedSharding(mesh, P(None, "x")))
    ev_d = device_put_process_local(eps_v, NamedSharding(mesh, P(None, "y")))
    pc_d = device_put_process_local(psi_c, NamedSharding(mesh, P(None, "x", None, None)))
    pv_d = device_put_process_local(psi_v, NamedSharding(mesh, P(None, "y", None, None)))
    V0_d = device_put_process_local(V0, NamedSharding(mesh, P("x", "y")))
    W0_d = device_put_process_local(W0, NamedSharding(mesh, P("x", "y")))
    M_d = device_put_process_local(M, NamedSharding(mesh, P(None, "x", "y", None)))
    w_d = device_put_process_local(weights, diag_sh)

    diag_raw = build_bse_exact_diagonal(ec_d, ev_d, pc_d, pv_d, W0_d, M_d, V0_d, nk,
                                        sharding=diag_sh, memo=False)
    diag_ref = occupation_diagonal(diag_raw, ec_d, ev_d, w_d, sharding=diag_sh)
    diag_folded = build_bse_exact_diagonal(ec_d, ev_d, pc_d, pv_d, W0_d, M_d, V0_d, nk,
                                           sharding=diag_sh, memo=False, occupation_weights=w_d)
    got_f = np.asarray(gather_to_host(diag_folded))
    ref_f = np.asarray(gather_to_host(diag_ref))
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-14, atol=1e-14)
    assert np.all(got_f[weights == 0.0] == MASKED_PAIR_RY)


def test_surgical_a_init_bse_subspace_keeps_nonpositive_live_energies():
    """Surgical A: init_bse_subspace must NOT discard live transitions with energy <= 1e-12."""
    from bse.bse_davidson_helpers import init_bse_subspace

    mesh = _mesh(2)
    nk, nc_pad, nv_pad = 2, 4, 4
    n_cond, n_val = 2, 2
    # Live transitions have dE = -0.05, 0.0, +1e-15, +0.20 Ry; padded slots sit at huge sentinels.
    eps_v = np.full((nk, nv_pad), -1e6, dtype=np.float64)
    eps_c = np.full((nk, nc_pad), +1e6, dtype=np.float64)
    eps_v[:, :n_val] = np.array([[0.10, 0.05], [0.10, 0.05]])
    eps_c[:, :n_cond] = np.array([[0.05, 0.25], [0.10, 0.30]])  # k=0: c=0,v=0 -> -0.05; c=0,v=1 -> 0.0

    X0 = init_bse_subspace(
        eps_c, eps_v, n_eig=3, n_cond=n_cond, n_val=n_val,
        n_random=0, mesh=mesh, sharding=NamedSharding(mesh, P(None, "x", "y", None)),
    )
    X0_h = np.asarray(gather_to_host(X0))
    # Padded entries must stay strictly zero.
    assert np.max(np.abs(X0_h[:, n_cond:, :, :])) == 0.0
    assert np.max(np.abs(X0_h[:, :, n_val:, :])) == 0.0
    # Row 0 MUST select the lowest live transition (c=0, v=0, k=0, dE = -0.05 Ry)!
    assert np.isclose(np.abs(X0_h[0, 0, 0, 0]), 1.0, atol=1e-14)
    # Row 1 and Row 2 MUST select the two dE = 0.0 transitions ((0, 1, 0) and (0, 0, 1))!
    selected = {tuple(np.unravel_index(int(np.argmax(np.abs(X0_h[r]))), (nc_pad, nv_pad, nk))) for r in range(3)}
    assert selected == {(0, 0, 0), (0, 1, 0), (0, 0, 1)}


# ---------------------------------------------------------------------------
# 7. Surgical B: chol_qr fallback uses jax.vmap (zero lax.map / AllGather loop)
# ---------------------------------------------------------------------------

def test_surgical_b_chol_qr_fallback_vmap_and_hlo_zero_allgather():
    """batched_chol_qr2 fallback uses vmap: <1e-13 accuracy and zero AllGather/while loop on batch shard."""
    from distrib_la import batched_chol_qr2, batched_hermitian_subspace_eigh

    mesh = _mesh(2)
    rng = np.random.default_rng(505)
    nb, m, k = 8, 24, 6
    # Half well-conditioned, half nearly rank-deficient (condition number ~1e12 -> triggers QR fallback!).
    A_np = rng.standard_normal((nb, m, k)) + 1j * rng.standard_normal((nb, m, k))
    for b in range(nb // 2, nb):
        A_np[b, :, 1] = A_np[b, :, 0] + 1e-11 * A_np[b, :, 1]

    sh_b = NamedSharding(mesh, P(("x", "y"), None, None))
    A_sh = device_put_process_local(A_np, sh_b)

    # Check return_r=False and return_r=True accuracy.
    Q_only = batched_chol_qr2(A_sh, return_r=False)
    Q_both, R_both = batched_chol_qr2(A_sh, return_r=True)
    Q_only_h = np.asarray(gather_to_host(Q_only))
    Q_both_h = np.asarray(gather_to_host(Q_both))
    R_both_h = np.asarray(gather_to_host(R_both))
    for b in range(nb):
        np.testing.assert_allclose(Q_only_h[b].conj().T @ Q_only_h[b], np.eye(k), atol=1e-12)
        np.testing.assert_allclose(Q_both_h[b].conj().T @ Q_both_h[b], np.eye(k), atol=1e-12)
        np.testing.assert_allclose(Q_both_h[b] @ R_both_h[b], A_np[b], rtol=1e-11, atol=1e-11)

    # Verify lowered HLO on batch-sharded P(('x','y'), None, None) emits ZERO all-gather and ZERO while!
    hlo = jax.jit(lambda x: batched_chol_qr2(x, return_r=False)).lower(A_sh).compile().as_text()
    assert "all-gather(" not in hlo and "all-gather-start(" not in hlo, "GSPMD AllGather loop leaked!"
    assert "while(" not in hlo, "sequential lax.map while loop leaked into batched_chol_qr2!"

    # Also check batched_hermitian_subspace_eigh fallback (triggers when ell < n and subspace doesn't converge).
    H_np = rng.standard_normal((nb, m, m)) + 1j * rng.standard_normal((nb, m, m))
    H_np = 0.5 * (H_np + np.swapaxes(H_np.conj(), -1, -2))
    H_sh = device_put_process_local(H_np, sh_b)
    evals, evecs = batched_hermitian_subspace_eigh(H_sh, k, oversample=2, max_iter=1)
    evals_h = np.asarray(gather_to_host(evals))
    evecs_h = np.asarray(gather_to_host(evecs))
    for b in range(nb):
        np.testing.assert_allclose(evecs_h[b].conj().T @ evecs_h[b], np.eye(k), atol=1e-12)
        ref_e = np.linalg.eigvalsh(H_np[b])[::-1][:k]
        np.testing.assert_allclose(evals_h[b], ref_e, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 8. P6: Non-TDA Cholesky-direct PD check & bse_sp_davidson bucketing
# ---------------------------------------------------------------------------

def test_nontda_cholesky_direct_pd_skips_upfront_eigh_and_refuses_bad(monkeypatch):
    """solve_nontda_definite_pencil certifies PD via Cholesky without calling _min_max_eigval_jax."""
    from bse import bse_nontda as bn
    from tests import bse_full_oracle as orc

    calls = [0]
    orig = bn._min_max_eigval_jax

    def counted(M):
        calls[0] += 1
        return orig(M)

    monkeypatch.setattr(bn, "_min_max_eigval_jax", counted)

    # Well-conditioned PD pencil: 0 calls to _min_max_eigval_jax!
    p = orc.dominant_pencil(n=24)
    om, Z = bn.solve_nontda_definite_pencil(p["A"], p["B"], 6)
    assert calls[0] == 0, f"expected 0 upfront eigh calls on PD pencil, got {calls[0]}"
    np.testing.assert_allclose(om, p["ref"]["omega"][:6] if "ref" in p else orc.reference_roots(p["A"], p["B"])["omega"][:6],
                               rtol=1e-12, atol=1e-12)

    # Indefinite pencil: fallback triggers and raises exact ValueError with 'min eig'.
    p_ind = orc.indefinite_pencil(n=24)
    with pytest.raises(ValueError, match=r"NOT positive definite.*min eig"):
        bn.solve_nontda_definite_pencil(p_ind["A"], p_ind["B"], 6)
    assert calls[0] == 1

    # Marginally singular PD pencil (lam_min / lam_max < pd_rtol): fallback catches and refuses!
    p_marg = orc.near_singular_pencil(n=24, eps=1e-13)
    with pytest.raises(ValueError, match=r"NOT positive definite.*min eig"):
        bn.solve_nontda_definite_pencil(p_marg["A"], p_marg["B"], 6, pd_rtol=1e-10)
    assert calls[0] == 2


def test_sp_davidson_power_of_two_width_bucketing():
    """sp_davidson only traces power-of-two batch widths (<= ceil(log2(2*nb))+1) on 2x2 mesh."""
    from solvers import bse_sp_davidson as spd
    from tests import bse_full_oracle as orc

    mesh = _mesh(2)
    p = orc.dominant_pencil(n=64)
    ref = orc.reference_roots(p["A"], p["B"])
    nb = 8  # nb2 = 16 -> allowed buckets strictly {1, 2, 4, 8, 16}
    win = (4, 4, 4)
    diag = np.real(np.diag(p["A"]))
    X0 = np.zeros((nb, 64), dtype=np.complex128)
    low = np.argsort(diag)[:nb]
    X0[np.arange(nb), low] = 1.0
    X0 = X0.reshape((nb,) + win)

    rep = NamedSharding(mesh, P())
    Ad = device_put_process_local(p["A"], rep)
    Bd = device_put_process_local(p["B"], rep)
    Dd = device_put_process_local(diag.reshape(win), NamedSharding(mesh, P("x", "y", None)))
    X0d = device_put_process_local(X0, NamedSharding(mesh, P(None, "x", "y", None)))

    traced_widths = set()

    def counted_pair(data, X, s):
        traced_widths.add(int(X.shape[0]))
        flat = X.reshape(X.shape[0], -1)
        return (flat @ data[0].T + s[:, None] * (jnp.conj(flat) @ data[1].T)).reshape(X.shape)

    divide = spd.sp_diagonal_precond(epsilon_shift=1e-3)
    spd._KERNELS.clear()
    omega, _, _, info = spd.sp_davidson(
        counted_pair, X0d, data=(Ad, Bd, Dd), n_converge=4,
        precondition=lambda d, RX, RY, om: divide(d[2], RX, RY, om),
        tol=1e-8, max_iter=200, verbose=False,
    )
    assert info["status"] == spd.CONVERGED
    assert traced_widths <= {1, 2, 4, 8, 16}, f"non-power-of-two width traced: {sorted(traced_widths)}"
    np.testing.assert_allclose(omega[:4], ref["omega"][:4], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 9. P6 + P0 #11: bse_densify hoisted _split_pad cache, on-device position & SVD
# ---------------------------------------------------------------------------

def test_bse_densify_split_pad_cache_and_on_device_position_and_svd():
    """_split_pad_kernel is LRU-cached; _position_in_fine_states & _on_grid_state_metrics_jit stay on device."""
    from bse import bse_densify as BD

    mesh = _mesh(2)
    BD._split_pad_kernel.cache_clear()
    k1 = BD._split_pad_kernel(mesh, 2, 3, 4, 4, 8)
    k2 = BD._split_pad_kernel(mesh, 2, 3, 4, 4, 8)
    assert k1 is k2
    assert BD._split_pad_kernel.cache_info().hits >= 1

    rng = np.random.default_rng(606)
    psi = rng.standard_normal((2, 5, 1, 6)) + 1j * rng.standard_normal((2, 5, 1, 6))
    enk = rng.standard_normal((2, 5))
    psi_d = device_put_process_local(psi, NamedSharding(mesh, P(None, None, None, None)))
    enk_d = device_put_process_local(enk, NamedSharding(mesh, P()))
    pvx, pvy, pcx, pcy, ev, ec = k1(psi_d, enk_d)
    assert tuple(pvx.shape) == (2, 4, 1, 8) and tuple(pcx.shape) == (2, 4, 1, 8)
    assert np.all(np.asarray(gather_to_host(ev))[:, 2:] == -BD.PAD_EPS_GUARD_RY)
    assert np.all(np.asarray(gather_to_host(ec))[:, 3:] == +BD.PAD_EPS_GUARD_RY)

    # _position_in_fine_states(newton_on_device=True) receives jax.Array phi without host round-trip.
    nq, nb, nv = 6, 6, 3
    v_win = rng.standard_normal((3, nq, nb, nb)) + 1j * rng.standard_normal((3, nq, nb, nb))
    v_win = 0.5 * (v_win + np.conj(np.swapaxes(v_win, -1, -2)))
    A_f = rng.standard_normal((nq, nb, nb)) + 1j * rng.standard_normal((nq, nb, nb))
    f_win = 0.5 * (A_f + np.conj(np.swapaxes(A_f, -1, -2))) + np.diag(np.linspace(-2.0, 2.0, nb))[None]

    seen_jax_array = [False]

    def newton_dev(phi):
        seen_jax_array[0] = isinstance(phi, jax.Array)
        return 0.5 * phi + 0.1

    r_dev, e_dev, off_dev, s_dev = BD._position_in_fine_states(
        v_win, f_win, nv, newton_dev, rule="mask", gap_ry=0.05, newton_on_device=True)
    r_ref, e_ref, off_ref, s_ref = BD._position_in_fine_states(
        v_win, f_win, nv, lambda x: 0.5 * x + 0.1, rule="mask", gap_ry=0.05, newton_on_device=False)
    assert seen_jax_array[0], "newton_on_device=True must pass jax.Array phi directly!"
    np.testing.assert_allclose(r_dev, r_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(e_dev, e_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(off_dev, off_ref, rtol=1e-14, atol=1e-14)
    assert abs(s_dev - s_ref) < 1e-13

    # Batched on-device SVD in _on_grid_state_metrics_jit matches per-k np.linalg.svd.
    n_sh, nb_fit, rank, nb_fi = 5, 10, 12, 4
    C = rng.standard_normal((n_sh, nb_fit, rank)) + 1j * rng.standard_normal((n_sh, nb_fit, rank))
    U = rng.standard_normal((n_sh, rank, nb_fi)) + 1j * rng.standard_normal((n_sh, rank, nb_fi))
    e_fh = np.tile(np.linspace(-1.0, 3.0, nb_fit), (n_sh, 1)) + 0.01 * rng.standard_normal((n_sh, nb_fit))
    rmask = BD._window_row_mask(e_fh, 2, nb_fi)
    W_got, sdev_got, def_got = BD._on_grid_state_metrics_jit(
        jnp.asarray(C), jnp.asarray(U), jnp.asarray(C), jnp.asarray(rmask), has_state_c=False)
    W_ref = np.einsum("nma,nai->nmi", np.conj(C), U)
    sig_ref = np.concatenate([np.linalg.svd(W_ref[i, rmask[i]], compute_uv=False) for i in range(n_sh)])
    np.testing.assert_allclose(np.asarray(W_got), W_ref, rtol=1e-14, atol=1e-14)
    assert abs(float(sdev_got) - float(np.max(np.abs(sig_ref - 1.0)))) < 1e-13


# ---------------------------------------------------------------------------
# 10. P0 #12: bse_qp_rotation 2D-sharded star residuals, S/Sz & column slice
# ---------------------------------------------------------------------------

def test_bse_qp_rotation_sharded_star_residuals_and_column_slice():
    """2D-sharded star_relation_residuals, _source_band_matrices_sharded & _slice_cols_kernel match NumPy."""
    from bse import bse_qp_rotation as QR

    mesh = _mesh(2)
    rng = np.random.default_rng(707)
    nk, nb, nbp, mu = 4, 6, 8, 8
    parent = np.array([0, 0, 2, 2], dtype=np.int64)
    anti = np.array([False, True, False, True], dtype=bool)

    # Construct a star-covariant (nk, nb, nb) unitary stack padded to nbp.
    U_base = np.zeros((nk, nb, nb), dtype=np.complex128)
    for k in (0, 2):
        q, _ = np.linalg.qr(rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb)))
        U_base[k] = q
    U_base[1] = np.conj(U_base[0]) + 1e-5 * rng.standard_normal((nb, nb))
    U_base[3] = np.conj(U_base[2])
    U_pad = np.zeros((nk, nbp, nbp), dtype=np.complex128)
    U_pad[:, :nb, :nb] = U_base

    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    U_sh = device_put_process_local(U_pad, sh_face)

    # 1. Sharded star_relation_residuals matches host NumPy to <1e-14.
    res_sh, oth_sh = QR.star_relation_residuals(U_sh, parent, anti, mesh_xy=mesh)
    res_ref, oth_ref = QR.star_relation_residuals(U_base, parent, anti)
    np.testing.assert_allclose(res_sh, res_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(oth_sh, oth_ref, rtol=1e-14, atol=1e-14)

    # 2. Sharded column slice extracts exact (nk, nb, ncols) without gathering (nk, nb, nb).
    cols = np.array([1, 3, 5], dtype=np.int32)
    sliced = np.asarray(gather_to_host(QR._slice_cols_kernel(mesh, nbp)(
        U_sh, device_put_process_local(cols, NamedSharding(mesh, P())))))[:, :nb, :]
    np.testing.assert_allclose(sliced, U_base[:, :, cols], rtol=1e-14, atol=1e-14)

    # 3. Sharded _source_band_matrices_sharded matches replicated reference for ns=1 and ns=2.
    sh_psi = NamedSharding(mesh, P(None, None, None, "x"))
    for ns in (1, 2):
        pv = rng.standard_normal((nk, 3, ns, mu)) + 1j * rng.standard_normal((nk, 3, ns, mu))
        pc = rng.standard_normal((nk, 3, ns, mu)) + 1j * rng.standard_normal((nk, 3, ns, mu))
        S_sh, Sz_sh = QR._source_band_matrices_sharded(
            device_put_process_local(pv, sh_psi),
            device_put_process_local(pc, sh_psi),
            mesh_xy=mesh,
        )
        psi = np.concatenate([pv, pc], axis=1)
        sig = np.array([1.0, -1.0]) if ns == 2 else np.array([1.0])
        S_ref = np.einsum("kmsu,knsu->kmn", psi.conj(), psi)
        Sz_ref = np.einsum("kmsu,s,knsu->kmn", psi.conj(), sig, psi)
        np.testing.assert_allclose(np.asarray(gather_to_host(S_sh))[:, :nb, :nb], S_ref, atol=1e-13)
        np.testing.assert_allclose(np.asarray(gather_to_host(Sz_sh))[:, :nb, :nb], Sz_ref, atol=1e-13)
        r_sh, o_sh = QR.star_relation_residuals(S_sh, parent, anti, mesh_xy=mesh)
        r_ref, o_ref = QR.star_relation_residuals(S_ref, parent, anti)
        np.testing.assert_allclose(r_sh, r_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(o_sh, o_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 11. P3 & P4: payload_w_r zero-sync float64 fast path & CUDA active_devsize wiring
# ---------------------------------------------------------------------------

def test_payload_w_r_static_real_zero_sync_and_cuda_active_devsize(monkeypatch):
    """w_r_static_real=True produces float64 W_R with 0 gather_to_host syncs; CUDA uses devsize."""
    import ffi.fft as _fft
    from bse import bse_davidson_helpers as H
    from bse import bse_stack_matvec as SM
    from distrib_la import active_subspace as AS

    mesh = _mesh(2)
    rng = np.random.default_rng(808)
    # Build real W_R -> FFT to Hermitian-symmetric W_q.
    W_R_true = rng.standard_normal((4, 4, 2, 2, 2))
    W_q_np = np.fft.fftn(W_R_true, axes=(2, 3, 4), norm="ortho").astype(np.complex128)
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    W_q_dev = device_put_process_local(W_q_np, sh_w)

    # Guard gather_to_host inside bse_stack_matvec so any host sync fails immediately.
    def _forbid_sync(*a, **kw):
        raise AssertionError("gather_to_host must NOT be called on w_r_static_real=True path!")

    monkeypatch.setattr(SM, "maybe_real_w_r", _forbid_sync)
    sh = SM.make_bse_shardings(mesh)
    data = {"W_q": W_q_dev, "W_R": None, "w_r_static_real": True, "nkx": 2, "nky": 2, "nkz": 2}
    with _fft.xla_reference():
        w_r = H.payload_w_r(data, mesh, sh, include_W=True)
    assert w_r.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(gather_to_host(w_r)), W_R_true, rtol=1e-13, atol=1e-13)

    # active_subspace CUDA devsize wiring (must not KeyError on BATCHED_EIGH_ROUTE).
    assert AS.NATIVE_HANDLERS["CUDA"] == "devsize"
    assert AS.NATIVE_HANDLERS["ROCM"] == "devsize"
    from types import SimpleNamespace
    monkeypatch.setattr(AS, "probe_target", lambda target, key: SimpleNamespace(ok=True, reason=""))
    cuda_leg = SimpleNamespace(key="CUDA", vendor="nvidia")
    fields = AS.native_fields(cuda_leg)
    assert fields["handlers"] == "devsize"
    assert fields["leg_key"] == "CUDA"


# ---------------------------------------------------------------------------
# 12. P5 & P3 C++ invariants: kconv_outer planner, cuFFTDx ruling, CMake, rtc_build
# ---------------------------------------------------------------------------

def test_cpp_kconv_planner_cufftdx_ruling_and_cmake_wiring():
    """Verify C++ kconv_outer planner math (Si 4^3 bt=1,3,16,28), cuFFTDx ruling, CMake & rtc_build."""
    kconv_cc = (REPO / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text(encoding="utf-8")
    kbox_cuh = (REPO / "src/ffi/cpp/cufft/kbox_stage.cuh").read_text(encoding="utf-8")
    rtc_cc = (REPO / "src/ffi/cpp/common/rtc_build.cc").read_text(encoding="utf-8")
    cmake = (REPO / "src/ffi/cpp/CMakeLists.txt").read_text(encoding="utf-8")

    # cuFFTDx-only CUDA FFT ruling & register-resident 3D FFTs + TR=32 + fused x-axis.
    assert "cufftdx::Thread" in kconv_cc
    assert "plan_decode_grid" in kconv_cc
    assert "conv3_fused_x" in kbox_cuh
    assert "conv3_fused_x" in kconv_cc
    assert "read_version_file_cached" in rtc_cc
    assert "rtc-meta" in rtc_cc
    assert "active_subspace/active_devsize.cc" in cmake
    assert "active_dev_src.h" in cmake

    # Extract and run the exact C++ plan_decode_grid logic on Si 4^3 (mx=my=552, nb=1, sm_count=108).
    idx0 = kconv_cc.index("struct DecodePlan")
    idx1 = kconv_cc.index("// Lr ([bl,]", idx0)
    planner_src = kconv_cc[idx0:idx1]
    harness = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
""" + planner_src + r"""
int main() {
    // Si 4^3 A100-40GB: mx=552, my=552, nb=1, K=64, sm_count=108, l2=40MB, V_R float64 (8B), TR=32 (2 blk/SM)
    const long long mx = 552, my = 552, nb = 1, nk = 64, nc = 8, na = 1;
    const long long nyb = (my + 7) / 8;         // 69
    const long long nxb = (mx + 7) / 8;         // 69
    const long long items = nyb * nb;           // 69
    const long long work_units = nxb;           // 69 (is_reg_mode = true)
    const long long slots_resident = 108 * 2;   // 216
    const long long slot_bytes = nk * nc * 8 * 16;
    const long long u_bytes = nk * nc * nb * my * 16;
    const long long l2_bytes = 40LL * 1024 * 1024;
    const long long v_unit_bytes = 8LL * 8 * nk * 8;   // 8x8 tile of float64 V_R
    const long long a_tile_bytes = nk * nc * 8 * 16;
    for (int bt : {1, 3, 16, 28}) {
        int bt_reg = (bt >= 4) ? 4 : ((bt >= 2) ? 2 : 1);
        auto pl = plan_decode_grid(items, work_units, bt, slots_resident, slot_bytes, u_bytes,
                                   l2_bytes, nb, nyb, v_unit_bytes, a_tile_bytes, na, bt_reg, true);
        long long total_blocks = items * pl.ngrp * pl.t_groups;
        long long waves = (total_blocks + slots_resident - 1) / slots_resident;
        double sm_eff = double(total_blocks) / double(waves * slots_resident);
        printf("bt=%d ngrp=%lld t_groups=%lld n_chunks=%lld grid=%lld sm_eff=%.4f\n",
               bt, pl.ngrp, pl.t_groups, pl.n_chunks, total_blocks, sm_eff);
        if (pl.n_chunks != 1) return 2;
        if (bt >= 3 && sm_eff < 0.90) return 3;
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "test_plan.cc")
        bin_path = os.path.join(td, "test_plan")
        pathlib.Path(src_path).write_text(harness, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wshadow", src_path, "-o", bin_path],
            check=True,
        )
        out = subprocess.check_output([bin_path], text=True)
        assert "bt=16" in out and "n_chunks=1" in out
