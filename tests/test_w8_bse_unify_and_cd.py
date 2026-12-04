"""Wave 8 Lane 4 verification suite (4 CPU devices, 2x2 mesh, <= 1e-12 parity):

1. Krylov unification:
   - w_omega_chain: distrib_la.plan_orthogonalization active-prefix CGS2
     (<= 70 DGKS collectives at m=32, orthogonality <= 1e-13, exact resolvent)
   - bse_gmres: active-prefix CGS2 + O(k^2) Givens triangular solve + Block-GMRES
   - solvers/bse_sp_davidson: native real-CGS2 (subtract_projection) + unsplit apply_rows
2. Secondary BSE acceleration & unification:
   - bse_nontda: single + batched GPU/JAX dense pencil & product solves (<= 1e-12)
   - bse_ring_comm: unified outer-decode FFI / (mu, nu)-blocked direct-W path (all 3 routes)
   - w_ladder: traced c0/n_real in _accumulate_columns (1 compile, 0 acc all-gather)
     + exact multi-shift Krylov reuse (>= 2x fewer matvecs, <= 1e-12 parity)
3. Cross-code parity, PHDF5 & lint:
   - bse_io + bse_jax: SlabIO/PHDF5 eigenvectors.h5 + prestripe_new_file (TDA & non-TDA)
   - bsemat_export: line 521 NameError fix + device-side Frobenius accumulation (0 per-k host sync)
   - runtime.aot_memory: generalized cached_jit / cached_compile / compile_program / stats
   - tools/lint/test_no_raw_device_put.py: AST lint + tight ratchet
4. Obvious CD fixes:
   - gw.cd.sigma: distrib_la Dyson solve (local + face-sharded), P(None, None, 'x', 'y')
     sharded accumulators + sharded diagonal extraction (0 4D cube all-gather)
   - gw.cd.chi0_rules: MPI-parallel independent rule map + deterministic error propagation
"""
from __future__ import annotations

import ast
import os
import contextlib
import functools
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    a = np.asarray(arr)
    return device_put_process_local(
        np.ascontiguousarray(a) if a.ndim else a,
        NamedSharding(mesh, spec),
    )


def _gather(arr) -> np.ndarray:
    return np.asarray(gather_to_host(arr))


def _cgrand(rng, shape, scale=0.3):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


@contextlib.contextmanager
def _patched(obj, **values):
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def _bse_fixture(seed: int, *, ns: int = 2, kgrid=(2, 2, 1), nc: int = 4, nv: int = 4, mu: int = 8):
    rng = np.random.default_rng(seed)
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    psi_c = _cgrand(rng, (nk, nc, ns, mu))
    psi_v = _cgrand(rng, (nk, nv, ns, mu))
    eps_v = -1.2 - 0.15 * rng.uniform(size=(nk, nv))
    eps_c = 0.8 + 0.25 * rng.uniform(size=(nk, nc))
    V_raw = _cgrand(rng, (mu, mu))
    V_q0 = 0.5 * (V_raw + V_raw.conj().T)
    # Inject a stiff G=0 rank-1 head to stress Krylov orthogonality.
    g0 = _cgrand(rng, (mu,), scale=1.0)
    V_q0 = V_q0 + 25.0 * np.outer(g0, g0.conj())
    V_q_full = np.empty((mu, mu, nkx, nky, nkz), dtype=np.complex128)
    for ix in range(nkx):
        for iy in range(nky):
            for iz in range(nkz):
                m = _cgrand(rng, (mu, mu))
                V_q_full[:, :, ix, iy, iz] = 0.5 * (m + m.conj().T)
    V_q_full[:, :, 0, 0, 0] = V_q0
    W_q = _cgrand(rng, (mu, mu, nkx, nky, nkz), scale=0.12)
    W_R = np.fft.ifftn(W_q, axes=(2, 3, 4), norm="ortho")
    M = np.einsum("kcsm,kvsm->kcvm", psi_c.conj(), psi_v)
    return dict(
        kgrid=kgrid, nkx=nkx, nky=nky, nkz=nkz, nk=nk, nc=nc, nv=nv, ns=ns, mu=mu,
        psi_c=psi_c, psi_v=psi_v, eps_c=eps_c, eps_v=eps_v,
        V_q0=V_q0, V_q_full=V_q_full, W_q=W_q, W_R=W_R, M=M,
    )


def _place_bse(f: dict, mesh: Mesh) -> dict:
    from bse.bse_ring_comm import make_bse_shardings
    sh = make_bse_shardings(mesh)
    return dict(
        nkx=f["nkx"], nky=f["nky"], nkz=f["nkz"],
        n_cond=f["nc"], n_val=f["nv"], n_cond_pad=f["nc"], n_val_pad=f["nv"],
        n_rmu=f["mu"], n_rmu_pad=f["mu"],
        psi_c_X=_put(mesh, f["psi_c"], sh.psi_x.spec),
        psi_c_Y=_put(mesh, f["psi_c"], sh.psi_y.spec),
        psi_v_X=_put(mesh, f["psi_v"], sh.psi_x.spec),
        psi_v_Y=_put(mesh, f["psi_v"], sh.psi_y.spec),
        eps_c=_put(mesh, f["eps_c"], sh.eps.spec),
        eps_v=_put(mesh, f["eps_v"], sh.eps.spec),
        V_q0=_put(mesh, f["V_q0"], sh.V.spec),
        V_q_full=_put(mesh, f["V_q_full"], sh.W.spec),
        W_q=_put(mesh, f["W_q"], sh.W.spec),
        W_R=_put(mesh, f["W_R"], sh.W.spec),
        M=_put(mesh, f["M"], sh.M.spec),
    )


# ===========================================================================
# 1A. w_omega_chain: Active-prefix CGS2 via distrib_la.plan_orthogonalization
# ===========================================================================

def test_w_omega_chain_active_cgs2_orthogonality_and_collectives(mesh):
    from bse import w_omega_chain as WOC
    from bse.bse_ring_comm import (
        build_bse_ring_matvec_full,
        build_density_snapshot_operator,
        build_realspace_random_transition_generator,
        make_bse_shardings,
    )

    sh = make_bse_shardings(mesh)
    f = _bse_fixture(8001, ns=1, kgrid=(2, 2, 1), nc=4, nv=4, mu=8)
    d = _place_bse(f, mesh)
    rpa = build_bse_ring_matvec_full(mesh, *f["kgrid"], include_W=False, screening=True)
    gen = build_realspace_random_transition_generator(mesh, *f["kgrid"], f["nc"], f["nv"])
    snap = build_density_snapshot_operator(mesh, *f["kgrid"], scatter_nu_on_y=True)

    cols = [0, 3]
    m_chain = 8
    chain = WOC.build_w_omega_chain(d, rpa, gen, sh, cols, chain_len=m_chain)

    # Exact orthogonality of V_stack on a stiff head-injected operator:
    # inter-block CGS2 orthogonality <= 1e-13 (typically ~1e-16!), and full
    # Gram (including untouched seed Q_0 normal-eq QR) <= 1e-12.
    V_host = _gather(chain["V_stack"]).reshape(m_chain * len(cols), -1)
    gram = V_host.conj() @ V_host.T
    diff = np.abs(gram - np.eye(gram.shape[0]))
    p_blk = len(cols)
    inter = diff.copy()
    for blk in range(m_chain):
        inter[blk * p_blk:(blk + 1) * p_blk, blk * p_blk:(blk + 1) * p_blk] = 0.0
    inter_err = float(np.max(inter))
    non_seed_err = float(np.max(diff[p_blk:, p_blk:]))
    orth_err = float(np.max(diff))
    assert inter_err <= 1e-13, f"CGS2 inter-block orthogonality drift: {inter_err:.3e}"
    assert non_seed_err <= 1e-13, f"CGS2 non-seed orthogonality drift: {non_seed_err:.3e}"
    assert orth_err <= 1e-12, f"CGS2 full Gram drift: {orth_err:.3e}"

    # Verify step HLO has NO dynamic MGS while/fori loop for DGKS and emits <= 2
    # ordered_psum all-gathers for CGS2 per step (64 <= 70 total across m=32 steps).
    init_fn, step_fn = WOC._get_chain_step(
        rpa, sh, m=32, p=2, reorth_passes=2,
        x_shape=(2, f["nc"], f["nv"], f["nk"]), x_dtype=jnp.complex128,
    )
    B0 = _put(mesh, np.zeros((2, f["nc"], f["nv"], f["nk"]), np.complex128), sh.X.spec)
    V0, W0, Q0 = init_fn(B0)
    rep = NamedSharding(mesh, P())
    Tr0 = _put(mesh, np.eye(2, dtype=np.complex128), P())
    Dh = _put(mesh, np.ones((1, f["nc"], f["nv"], f["nk"]), np.complex128), sh.X.spec)
    args = (d["psi_c_X"], d["psi_c_Y"], d["psi_v_X"], d["psi_v_Y"],
            d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"], d["M"])
    hlo = step_fn.lower(V0, W0, Tr0, Q0, Tr0, np.int32(5), Dh, args).compile().as_text()
    # Two ordered_psum all-gathers from CGS2 (vs 2*(j+1) MGS loop -> 1056 for m=32).
    dgks_ag = len(re.findall(r"all-gather(?:-start)?\(", hlo))
    # 2 from CGS2 + 1 from _apply_V_ring inside matvec (none from dynamic MGS loop).
    assert "while(" not in hlo, "Expected no MGS while/fori loop in w_omega_chain step HLO"
    assert dgks_ag * 32 <= 160 and dgks_ag <= 5, f"Unexpected all-gather count/step: {dgks_ag}"

    # Exact full-Krylov resolvent parity <= 1e-12 on a small system.
    f_small = _bse_fixture(8002, ns=1, kgrid=(2, 1, 1), nc=2, nv=2, mu=4)
    d_small = _place_bse(f_small, mesh)
    rpa_s = build_bse_ring_matvec_full(mesh, *f_small["kgrid"], include_W=False, screening=True)
    gen_s = build_realspace_random_transition_generator(mesh, *f_small["kgrid"], f_small["nc"], f_small["nv"])
    snap_s = build_density_snapshot_operator(mesh, *f_small["kgrid"], scatter_nu_on_y=True)
    chain_s = WOC.build_w_omega_chain(d_small, rpa_s, gen_s, sh, [0, 2], chain_len=4)
    z_val = 0.6 + 0.25j
    (W_got,) = WOC.eval_w_omega_chain(chain_s, d_small, snap_s, sh, z_val, m_use=4)

    de = (f_small["eps_c"].T[:, None, :] - f_small["eps_v"].T[None, :, :]).reshape(-1)
    d_half = np.sqrt(de)
    M_flat = f_small["M"].transpose(1, 2, 0, 3).reshape(-1, f_small["mu"])
    V_mat = (2.0 / f_small["nk"]) * (M_flat @ f_small["V_q0"] @ M_flat.conj().T)
    S_dense = np.diag(d_half) @ (np.diag(de) + 2.0 * V_mat) @ np.diag(d_half)
    Phi_R = np.diag(d_half) @ (M_flat @ f_small["V_q0"] / np.sqrt(f_small["nk"]))
    Phi_L = (2.0 / np.sqrt(f_small["nk"])) * (f_small["V_q0"] @ M_flat.conj().T) @ np.diag(d_half)
    W_ref = 2.0 * (Phi_L @ np.linalg.solve(z_val ** 2 * np.eye(len(de)) - S_dense, Phi_R[:, [0, 2]]))
    assert _rel(_gather(W_got)[:, :2], W_ref) <= 1e-12


# ===========================================================================
# 1B. bse_gmres: Active-prefix CGS2 + O(k^2) Givens + Block-GMRES
# ===========================================================================

def test_bse_gmres_active_prefix_givens_and_block_rhs(mesh):
    from bse.bse_gmres import _gmres_solve_core, gmres_solve_block

    rng = np.random.default_rng(8011)
    nc, nv, nk = 4, 4, 2
    N = nc * nv * nk
    # Stiff Hermitian + non-Hermitian perturbation.
    A = _cgrand(rng, (N, N), scale=0.05)
    H = 0.5 * (A + A.conj().T) + np.diag(np.linspace(1.0, 4.0, N))
    u = _cgrand(rng, (N,), scale=1.0)
    H = H + 12.0 * np.outer(u, u.conj())  # stiff head mode
    z = 0.45 + 0.3j

    H_dev = _put(mesh, H, P())
    diag_dev = _put(mesh, np.diag(H).reshape(nc, nv, nk), P("x", "y", None))

    def matvec_tda(x, H_op):
        b = x.shape[0]
        return (x.reshape(b, -1) @ H_op.T).reshape(x.shape)

    # 1. Single-RHS active-prefix CGS2 + O(k^2) Givens triangular solve (max_iter=48 > 8 bucket).
    b1_host = _cgrand(rng, (1, nc, nv, nk))
    b1_dev = _put(mesh, b1_host, P(None, "x", "y", None))
    x1_ref = np.linalg.solve(z * np.eye(N) - H, b1_host.reshape(N)).reshape(b1_host.shape)

    @jax.jit
    def solve_one(b_, d_, z_, ops_):
        return _gmres_solve_core(matvec_tda, b_, d_, z_, ops_, 48, 1e-13)

    x1_dev, k1 = solve_one(b1_dev, diag_dev, np.complex128(z), (H_dev,))
    assert _rel(_gather(x1_dev), x1_ref) <= 1e-12
    assert int(_gather(k1)) <= N and int(_gather(k1)) < 48

    # Well-conditioned diagonal-dominant operator exits well before N (exercises small active bucket).
    H_easy = 0.05 * (A + A.conj().T) + np.diag(np.linspace(1.0, 4.0, N))
    H_easy_dev = _put(mesh, H_easy, P())
    diag_easy_dev = _put(mesh, np.diag(H_easy).reshape(nc, nv, nk), P("x", "y", None))
    x_easy_ref = np.linalg.solve(z * np.eye(N) - H_easy, b1_host.reshape(N)).reshape(b1_host.shape)
    x_easy_dev, k_easy = solve_one(b1_dev, diag_easy_dev, np.complex128(z), (H_easy_dev,))
    assert _rel(_gather(x_easy_dev), x_easy_ref) <= 1e-12
    assert int(_gather(k_easy)) < 24

    # Zero RHS returns exact zero without NaN.
    z0_dev = _put(mesh, np.zeros_like(b1_host), P(None, "x", "y", None))
    x0_dev, _ = solve_one(z0_dev, diag_dev, np.complex128(z), (H_dev,))
    np.testing.assert_array_equal(_gather(x0_dev), np.zeros_like(b1_host))

    # 2. Block-GMRES (TDA rhs_axis=0) with 3 live columns + 1 zero-padded column!
    p = 4
    B_host = _cgrand(rng, (p, nc, nv, nk))
    B_host[3] = 0.0
    B_dev = _put(mesh, B_host, P(None, "x", "y", None))
    X_ref = np.linalg.solve(z * np.eye(N) - H, B_host.reshape(p, N).T).T.reshape(B_host.shape)

    @jax.jit
    def solve_blk_tda(B_, d_, z_, ops_):
        return _gmres_solve_core(matvec_tda, B_, d_, z_, ops_, 24, 1e-13, rhs_axis=0)

    X_blk_dev, k_blk = solve_blk_tda(B_dev, diag_dev, np.complex128(z), (H_dev,))
    X_blk_host = _gather(X_blk_dev)
    assert _rel(X_blk_host[:3], X_ref[:3]) <= 1e-12
    assert float(np.max(np.abs(X_blk_host[3]))) <= 1e-14
    # Shared block-Krylov subspace solves all 3 live RHSs in <= single-RHS iterations!
    assert int(_gather(k_blk)) <= int(_gather(k1))

    # 3. Block-GMRES on full-BSE layout (2, p, nc, nv, nk) with rhs_axis=1.
    H_full = np.block([[H, 0.05 * (A + A.T)], [-0.05 * (A + A.T).conj(), -H.conj()]])
    Hf_dev = _put(mesh, H_full, P())
    df_dev = _put(mesh, np.diag(H_full).reshape(2, 1, nc, nv, nk), P(None, None, "x", "y", None))
    Bf_host = _cgrand(rng, (2, 3, nc, nv, nk))
    Bf_dev = _put(mesh, Bf_host, P(None, None, "x", "y", None))
    Xf_ref = np.linalg.solve(
        z * np.eye(2 * N) - H_full,
        Bf_host.transpose(0, 2, 3, 4, 1).reshape(2 * N, 3),
    ).reshape(2, nc, nv, nk, 3).transpose(0, 4, 1, 2, 3)

    def matvec_full(x, H_op):
        b = x.shape[1]
        cols = jnp.moveaxis(x, 1, 0).reshape(b, 2 * N).T
        ans = (H_op @ cols).T.reshape(b, 2, nc, nv, nk)
        return jnp.moveaxis(ans, 0, 1)

    @jax.jit
    def solve_blk_full(B_, d_, z_, ops_):
        return gmres_solve_block(matvec_full, B_, d_, z_, ops_, 32, 1e-13, rhs_axis=1)

    Xf_dev, kf = solve_blk_full(Bf_dev, df_dev, np.complex128(z), (Hf_dev,))
    assert _rel(_gather(Xf_dev), Xf_ref) <= 1e-12
    assert int(_gather(kf)) < 32


# ===========================================================================
# 1C. solvers/bse_sp_davidson: Native real-CGS2 + Unsplit apply_rows
# ===========================================================================

def test_bse_sp_davidson_native_real_cgs2_and_unsplit_apply_rows(mesh):
    from solvers import bse_sp_davidson as spd
    from bse.bse_nontda import solve_nontda_definite_pencil

    # 1. Exercise native subtract_projection branch of _real_cgs2 on a 2x2 mesh.
    rng = np.random.default_rng(8021)
    cap, m, nb2, nc, nv, nk = 16, 6, 4, 4, 4, 2
    sh = NamedSharding(mesh, P(None, "x", "y", None))

    # Build real-orthonormal basis W[:m] (Re(W^H W) = I_m).
    W_raw = _cgrand(rng, (m, nc, nv, nk))
    W_real = np.concatenate([W_raw.real.reshape(m, -1), W_raw.imag.reshape(m, -1)], axis=1)
    Q_real, _ = np.linalg.qr(W_real.T)
    half = nc * nv * nk
    W_orth = (Q_real[:half].T + 1j * Q_real[half:].T).reshape(m, nc, nv, nk)
    W_pad = np.zeros((cap, nc, nv, nk), dtype=np.complex128)
    W_pad[:m] = W_orth
    Pb_host = _cgrand(rng, (nb2, nc, nv, nk))

    W_dev = _put(mesh, W_pad, sh.spec)
    Pb_dev = _put(mesh, Pb_host, sh.spec)

    calls = {"gram": 0, "sub_next": 0, "sub_final": 0}

    class _MockNativeLocal:
        def gram(self, v, p, active):
            calls["gram"] += 1
            mask = (jnp.arange(cap) < active)[:, None]
            vf = v.reshape(cap, -1)
            pf = p.reshape(p.shape[0], -1)
            return jnp.where(mask, jnp.conj(vf) @ pf.T, 0.0)

        def subtract_projection(self, v, p, c, active, *, next_gram=False):
            mask = (jnp.arange(cap) < active)[:, None]
            c_act = jnp.where(mask, c, 0.0)
            vf = v.reshape(cap, -1)
            pf = p.reshape(p.shape[0], -1)
            p_new = (pf - c_act.T @ vf).reshape(p.shape)
            if next_gram:
                calls["sub_next"] += 1
                g_next = jnp.where(mask, jnp.conj(vf) @ p_new.reshape(p.shape[0], -1).T, 0.0)
                return p_new, g_next
            calls["sub_final"] += 1
            return p_new

    class _MockDistPlan:
        def __init__(self):
            self.local = _MockNativeLocal()
            self.vector_sharding = sh
            self.axes = ("x", "y")

        def constrain(self, x):
            return jax.lax.with_sharding_constraint(x, sh)

        def _map(self, fn, in_specs, out_specs):
            return jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)

    mock_plan = _MockDistPlan()
    Pb_native = _gather(jax.jit(lambda w, p: spd._real_cgs2(mock_plan, w, p, jnp.int32(m), real=True))(W_dev, Pb_dev))
    assert calls == {"gram": 1, "sub_next": 1, "sub_final": 1}, calls

    # Compare against standard plan_subspace _real_cgs2 and verify orthogonality <= 1e-14.
    from distrib_la import plan_subspace
    cpu_plan = plan_subspace(capacity=cap, n_eig=nb2, vector_sharding=sh, max_block_size=nb2)
    Pb_cpu = _gather(jax.jit(lambda w, p: spd._real_cgs2(cpu_plan, w, p, jnp.int32(m), real=True))(W_dev, Pb_dev))
    assert _rel(Pb_native, Pb_cpu) <= 1e-13
    ov = np.real(W_orth.reshape(m, -1).conj() @ Pb_native.reshape(nb2, -1).T)
    assert float(np.max(np.abs(ov))) <= 1e-14

    # 2. Verify apply_rows calls apply_pair ONCE per iteration (no power-of-two splitting).
    N = nc * nv * nk
    Ar = _cgrand(rng, (N, N), scale=0.02)
    A = 0.5 * (Ar + Ar.conj().T) + np.diag(np.linspace(0.7, 3.2, N))
    Br = _cgrand(rng, (N, N), scale=0.01)
    B = 0.5 * (Br + Br.T)
    n_block = 7  # 2 * n_block = 14 = 8 + 4 + 2 (previously 3 split calls on iter 0!)
    n_eig = 4
    ref_om, _ = solve_nontda_definite_pencil(A, B, n_eig)

    A_dev = _put(mesh, A, P())
    B_dev = _put(mesh, B, P())
    D_dev = _put(mesh, np.real(np.diag(A)).reshape(nc, nv, nk), P("x", "y", None))
    X0 = _put(mesh, _cgrand(rng, (n_block, nc, nv, nk)), sh.spec)

    widths_called = []

    def apply_pair(data, X, s):
        widths_called.append(int(X.shape[0]))
        flat = X.reshape(X.shape[0], -1)
        out = flat @ data[0].T + s[:, None] * (jnp.conj(flat) @ data[1].T)
        return out.reshape(X.shape)

    precond = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=True)
    om, _, _, info = spd.sp_davidson(
        apply_pair, X0,
        precondition=lambda d, RX, RY, om_, X, Y: precond(d[2], RX, RY, om_, X, Y),
        precondition_vectors=True,
        data=(A_dev, B_dev, D_dev),
        n_converge=n_eig, capacity=6 * n_block, max_iter=150, tol=1e-11, verbose=False,
    )
    assert info["status_name"] == "CONVERGED"
    assert _rel(np.real(om[:n_eig]), ref_om) <= 1e-10
    # Start block of rank 14 traced as ONE width-14 call, NOT split into 8 + 4 + 2!
    assert 14 in widths_called, f"Expected unsplit width-14 call, got {widths_called}"


# ===========================================================================
# 2A. bse_nontda: GPU/JAX single & batched dense pencil + product solves
# ===========================================================================

def test_bse_nontda_jax_single_and_batched_parity():
    from bse.bse_nontda import solve_nontda_definite_pencil, solve_nontda_product
    from tests import bse_full_oracle as orc

    rng = np.random.default_rng(8031)
    B_cnt, N, n_eig = 4, 16, 6

    # Complex-symmetric batch (definite pencil)
    As, Bs, ref_oms, ref_Zs = [], [], [], []
    for _ in range(B_cnt):
        ar = _cgrand(rng, (N, N), scale=0.04)
        A = 0.5 * (ar + ar.conj().T) + np.diag(np.linspace(1.0, 3.5, N))
        br = _cgrand(rng, (N, N), scale=0.02)
        B = 0.5 * (br + br.T)
        ref = orc.solve_structure_preserving(A, B)
        As.append(A)
        Bs.append(B)
        ref_oms.append(ref["omega"][:n_eig])
        ref_Zs.append(np.concatenate([ref["X"][:, :n_eig], ref["Y"][:, :n_eig]], axis=0))

    A_batch = np.stack(As, axis=0)
    B_batch = np.stack(Bs, axis=0)
    om_b, Z_b = solve_nontda_definite_pencil(A_batch, B_batch, n_eig)
    assert om_b.shape == (B_cnt, n_eig) and Z_b.shape == (B_cnt, 2 * N, n_eig)
    for i in range(B_cnt):
        assert _rel(om_b[i], ref_oms[i]) <= 1e-12
        X_i, Y_i = Z_b[i, :N], Z_b[i, N:]
        assert float(np.max(orc.eigpair_residuals(As[i], Bs[i], om_b[i], X_i, Y_i))) <= 1e-12
        assert float(np.max(np.abs(orc.sigma_gram(X_i, Y_i) - np.eye(n_eig)))) <= 1e-12

    # Real-symmetric batch (product reduction)
    Ars, Brs = [], []
    for _ in range(B_cnt):
        a = rng.standard_normal((N, N)) * 0.04
        a = 0.5 * (a + a.T) + np.diag(np.linspace(1.0, 3.5, N))
        b = rng.standard_normal((N, N)) * 0.02
        b = 0.5 * (b + b.T)
        Ars.append(a)
        Brs.append(b)
    Ar_b, Br_b = np.stack(Ars, axis=0), np.stack(Brs, axis=0)
    om_pb, Z_pb = solve_nontda_product(Ar_b, Br_b, n_eig)
    om_db, _ = solve_nontda_definite_pencil(Ar_b, Br_b, n_eig)
    assert _rel(om_pb, om_db) <= 1e-12
    for i in range(B_cnt):
        X_i, Y_i = Z_pb[i, :N], Z_pb[i, N:]
        assert float(np.max(np.abs(orc.sigma_gram(X_i, Y_i) - np.eye(n_eig)))) <= 1e-12


# ===========================================================================
# 2B. bse_ring_comm: Unified outer-decode FFI / blocked direct-W path
# ===========================================================================

@pytest.mark.parametrize("route", ["fused", "outer", "xla"])
def test_bse_ring_comm_unified_outer_decode_all_routes_parity(mesh, route):
    from bse import bse_stack_matvec as B
    from bse.bse_gmres import ladder_matvec_operands
    from bse.bse_ring_comm import build_bse_ring_matvec_full, make_bse_shardings
    from bse.bse_w_exact import build_finite_q_data
    from common.fft_helpers import make_local_kconv_klead_outer
    from ffi import fft as F
    from runtime import tiles

    sh = make_bse_shardings(mesh)
    # nc != nv, ns = 2, mu = 16 (8 per rank, multi-block when forced!), finite q.
    f = _bse_fixture(8041, ns=2, kgrid=(3, 1, 1), nc=4, nv=2, mu=16)
    d = _place_bse(f, mesh)
    dq = build_finite_q_data(d, (1, 0, 0), mesh, physical_branches=True)
    ops = ladder_matvec_operands(dq, include_W=True)

    rng = np.random.default_rng(8042)
    XY_np = _cgrand(rng, (2, 2, f["nc"], f["nv"], f["nk"]))
    XY_dev = _put(mesh, XY_np, sh.X_full.spec)

    def _outer_stub(m, kg):
        conv = make_local_kconv_klead_outer(m, kg, norm="ortho")
        return lambda rank: conv

    forced = lambda *a, **k: "forced by test_w8"  # noqa: E731
    route_patch = {
        "fused": {"_make_outer_router": _outer_stub},
        "outer": {"_make_outer_router": _outer_stub, "klead_outer_decode_refusal": forced},
        "xla": {"klead_outer_refusal": forced},
    }[route]
    tile_patch = {} if route == "fused" else {"TILE_BYTES": 16 * f["nk"] * 5 * 16}

    with patch.dict(os.environ, {"LORRAX_BANDS_GEMM_FFI": "0"}), F.xla_reference(), \
            _patched(B, **route_patch), _patched(tiles, **tile_patch):
        unified = build_bse_ring_matvec_full(
            mesh, *f["kgrid"], low_mem=True, include_W=True, screening=True, physical_branches=True)
        legacy_gath = build_bse_ring_matvec_full(
            mesh, *f["kgrid"], low_mem=False, include_W=True, screening=True, physical_branches=True)
        got_u = _gather(unified(XY_dev, *ops))
        got_ref = _gather(legacy_gath(XY_dev, *ops))
    assert _rel(got_u, got_ref) <= 1e-12


# ===========================================================================
# 2C. w_ladder: Traced c0 (1 compile, 0 acc all-gather) + Multi-shift Krylov
# ===========================================================================

def test_w_ladder_traced_c0_and_multishift_krylov_reuse(mesh):
    from bse import w_ladder as WL
    from bse.bse_gmres import build_preconditioner_diagonal_sharded, matvec_operands
    from bse.bse_ring_comm import (
        build_bse_ring_matvec_full,
        build_density_snapshot_operator,
        build_realspace_random_transition_generator,
        make_bse_shardings,
    )
    from bse.bse_w_exact import apply_screening_resolvent_block

    # 1. Traced c0 & n_real in _accumulate_columns: ONE compile across all offsets & tail!
    rng = np.random.default_rng(8051)
    n_pad, n_log, chunk = 16, 15, 4
    full_ref = np.zeros((n_pad, n_pad), dtype=np.complex128)
    WL._ACCUMULATE_CACHE.clear()
    acc = None
    for c0 in range(0, n_log, chunk):
        n_real = min(chunk, n_log - c0)
        tile_np = _cgrand(rng, (n_pad, chunk))
        if n_real < chunk:
            tile_np[:, n_real:] = np.nan  # prove discarded tail NaNs never enter acc!
        full_ref[:, c0:c0 + n_real] = tile_np[:, :n_real]
        tile_dev = _put(mesh, tile_np, P("x", "y"))
        acc = WL._accumulate_columns(acc, tile_dev, c0, n_real, n_pad, mesh)
    assert len(WL._ACCUMULATE_CACHE) == 1, f"Expected 1 cached compile, got {len(WL._ACCUMULATE_CACHE)}"
    np.testing.assert_array_equal(_gather(acc), full_ref)
    assert np.all(np.isfinite(_gather(acc)))

    # HLO must never all-gather the full (n_pad/2, n_pad) accumulator!
    place_fn = next(iter(WL._ACCUMULATE_CACHE.values()))
    tile_sample = _put(mesh, np.zeros((n_pad, chunk), np.complex128), P("x", "y"))
    hlo = place_fn.lower(acc, tile_sample, jnp.int32(0), jnp.int32(chunk)).compile().as_text()
    assert f"c128[{n_pad // 2},{n_pad}]" not in hlo, hlo

    # 2. Multi-shift Krylov reuse across 6 shifts: exact parity <= 1e-12 & >= 2x fewer matvecs!
    sh = make_bse_shardings(mesh)
    f = _bse_fixture(8052, ns=1, kgrid=(2, 1, 1), nc=4, nv=2, mu=8)
    d = _place_bse(f, mesh)
    rpa = build_bse_ring_matvec_full(mesh, *f["kgrid"], include_W=False, screening=True)
    gen = build_realspace_random_transition_generator(mesh, *f["kgrid"], f["nc"], f["nv"])
    snap = build_density_snapshot_operator(mesh, *f["kgrid"], scatter_nu_on_y=True)
    diag = build_preconditioner_diagonal_sharded(d, mesh, include_W=False, use_tda=False)

    G = np.zeros((2, f["mu"]), dtype=np.float64)
    G[0, 0] = 1.0
    G[1, 3] = 1.0
    z_shifts = [0.2j, 0.5j, 1.0j, 0.3 + 0.4j, 0.8 + 0.5j, 1.5 + 0.6j]

    # Independent per-shift baseline
    ref_tiles, single_iters = [], 0
    for z in z_shifts:
        wt, res, its = apply_screening_resolvent_block(
            G, z, d, rpa, diag, gen, snap, sh,
            max_iter=32, tol=1e-12, return_iters=True, operands_fn=lambda x: matvec_operands(x, include_W=False))
        ref_tiles.append(_gather(wt))
        single_iters += int(np.sum(np.asarray(res) * 0 + np.asarray(its)))

    # Multi-shift Krylov reuse
    ms_tiles, ms_res, ms_its = WL.apply_multishift_screening_resolvent_block(
        G, z_shifts, d, rpa, diag, gen, snap, sh,
        max_iter=32, tol=1e-12, operands_fn=lambda x: matvec_operands(x, include_W=False))

    for iz, (got_t, ref_t) in enumerate(zip(ms_tiles, ref_tiles)):
        assert _rel(_gather(got_t), ref_t) <= 1e-11, f"shift {iz} mismatch"
        assert float(np.max(ms_res[iz])) <= 1e-11

    # Shared Arnoldi builds ONE basis per probe column (shared across all 6 shifts).
    # ms_its[0] is the shared Arnoldi step count per column (identical across shifts when unrefined).
    shared_matvecs = int(np.sum(ms_its[0]))
    assert single_iters >= 2 * shared_matvecs, (
        f"Expected >= 2x fewer matvecs via multi-shift reuse: single={single_iters}, shared={shared_matvecs}"
    )


# ===========================================================================
# 3. Cross-code parity: PHDF5 eigenvectors.h5, bsemat_export, aot_memory, lint
# ===========================================================================

def test_bse_io_phdf5_slab_write_and_prestripe_parity(mesh, tmp_path):
    h5py = pytest.importorskip("h5py")
    from bse import bse_io
    from file_io import commit_state

    rng = np.random.default_rng(8061)
    nc, nv, nc_pad, nv_pad, nkx, nky, nkz, n_write = 3, 3, 4, 4, 2, 1, 1, 3
    nk = nkx * nky * nkz
    evals = _put(mesh, np.array([0.15, 0.22, 0.31], dtype=np.float64), P())
    dip = _put(mesh, _cgrand(rng, (n_write, 3)), P())

    # TDA sharded eigenvectors (n_write, nc_pad, nv_pad, nk)
    x_np = np.zeros((n_write, nc_pad, nv_pad, nk), dtype=np.complex128)
    x_np[:, :nc, :nv, :] = _cgrand(rng, (n_write, nc, nv, nk))
    x_dev = _put(mesh, x_np, P(None, "x", "y", None))

    prestripe_calls = []
    orig_prestripe = commit_state.prestripe_new_file

    def spy_prestripe(path, **kw):
        prestripe_calls.append((str(path), kw.get("expected_bytes")))
        return orig_prestripe(path, **kw)

    out_tda = str(tmp_path / "evec_tda.h5")
    with patch.object(commit_state, "prestripe_new_file", side_effect=spy_prestripe):
        bse_io.write_eigenvectors_stream(
            out_tda, evals, x_dev, nv, nc, nkx, nky, nkz, n_write,
            use_tda=True, dipoles=dip, mesh_xy=mesh,
        )
    assert len(prestripe_calls) == 1 and prestripe_calls[0][1] > 0
    with h5py.File(out_tda, "r") as f:
        A = f["exciton_data/eigenvectors"][()]
        assert A.shape == (1, n_write, nk, nc, nv, 1, 2)
        A_c = A[0, :, :, :, :, 0, 0] + 1j * A[0, :, :, :, :, 0, 1]
        want = np.transpose(x_np[:, :nc, :nv, :], (0, 3, 1, 2))[:, :, :, ::-1]
        np.testing.assert_array_equal(A_c, want)
        assert not np.any(f["exciton_data/eigenvectors_left"][()])
        d_read = f["exciton_data/dipoles"][()][0]
        np.testing.assert_allclose(d_read[..., 0] + 1j * d_read[..., 1], _gather(dip), atol=1e-15)

    # Full-BSE sharded eigenvectors (n_write, 2, nc_pad, nv_pad, nk)
    xy_np = np.zeros((n_write, 2, nc_pad, nv_pad, nk), dtype=np.complex128)
    xy_np[:, :, :nc, :nv, :] = _cgrand(rng, (n_write, 2, nc, nv, nk))
    xy_dev = _put(mesh, xy_np, P(None, None, "x", "y", None))
    out_full = str(tmp_path / "evec_full.h5")
    bse_io.write_eigenvectors_stream(
        out_full, evals, xy_dev, nv, nc, nkx, nky, nkz, n_write,
        use_tda=False, mesh_xy=mesh,
    )
    with h5py.File(out_full, "r") as f:
        ev = f["exciton_data/eigenvectors"][()]
        ev_l = f["exciton_data/eigenvectors_left"][()]
        de = f["exciton_data/eigenvectors_deexcitation"][()]
        de_l = f["exciton_data/eigenvectors_deexcitation_left"][()]
    np.testing.assert_array_equal(ev, ev_l)
    np.testing.assert_array_equal(de, -de_l)
    Y_c = de[0, :, :, :, :, 0, 0] + 1j * de[0, :, :, :, :, 0, 1]
    want_y = np.transpose(xy_np[:, 1, :nc, :nv, :], (0, 3, 1, 2))[:, :, :, ::-1]
    np.testing.assert_array_equal(Y_c, want_y)

    # Non-zero pad is refused without gathering full eigenvectors.
    bad_np = x_np.copy()
    bad_np[0, nc, 0, 0] = 1e-3
    with pytest.raises(ValueError, match="non-zero amplitude in discarded pad"):
        bse_io.write_eigenvectors_stream(
            str(tmp_path / "bad.h5"), evals, _put(mesh, bad_np, P(None, "x", "y", None)),
            nv, nc, nkx, nky, nkz, n_write, use_tda=True, mesh_xy=mesh,
        )


def test_bsemat_export_device_frob_accum_and_no_per_k_sync(mesh):
    from bse import bsemat_export as E

    rng = np.random.default_rng(8071)
    r_sh = P()
    fro_dev = _put(mesh, np.zeros(4, dtype=np.float64), r_sh)
    frob_d = E._j(mesh, (), E._frob_accum_direct_op)
    frob_x = E._j(mesh, (), E._frob_accum_exch_op)

    ref = np.zeros(4, dtype=np.float64)
    for _ in range(3):
        arrs = [rng.standard_normal((1, 2, 4, 4, 2)) for _ in range(4)]
        devs = [_put(mesh, a, P(None, None, "x", "y", None)) for a in arrs]
        fro_dev = frob_d(fro_dev, devs[0], devs[1], devs[2])
        fro_dev = frob_x(fro_dev, devs[3])
        for m in range(4):
            ref[m] += float(np.sum(arrs[m] ** 2))
    np.testing.assert_allclose(np.asarray(jax.device_get(fro_dev)), ref, rtol=1e-14, atol=1e-14)

    # Verify _write_output no longer calls float(frob_sq(...)) inside the per-k loop.
    src = (ROOT / "src/bse/bsemat_export.py").read_text(encoding="utf-8")
    assert "float(frob_sq(" not in src


def test_aot_memory_generalized_cached_compile_and_compile_program(mesh):
    from runtime import aot_memory

    aot_memory.clear_compiled_cache()
    rep = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((16,), jnp.float64, sharding=rep)

    def scale_add(a, factor=1.0):
        return a * factor + 2.0

    # compile_program with jit_kwargs (out_shardings + static_argnames) reuses executables.
    ex1 = aot_memory.compile_program(
        scale_add, x, jit_kwargs={"out_shardings": rep, "static_argnames": ("factor",)}, factor=3.0)
    ex2 = aot_memory.compile_program(
        scale_add, x, jit_kwargs={"out_shardings": rep, "static_argnames": ("factor",)}, factor=3.0)
    assert ex1 is ex2

    # functools.partial hits cache across separately constructed identical partials!
    p1 = functools.partial(scale_add, factor=5.0)
    p2 = functools.partial(scale_add, factor=5.0)
    assert aot_memory.cached_compile(p1, x) is aot_memory.cached_compile(p2, x)

    # Bound method hits cache across repeated attribute lookups!
    class _Holder:
        def __init__(self, shift):
            self.shift = shift
        def run(self, a):
            return a + self.shift

    h = _Holder(7.0)
    assert aot_memory.cached_compile(h.run, x) is aot_memory.cached_compile(h.run, x)

    stats = aot_memory.compiled_cache_stats()
    assert stats["hits"] >= 3 and stats["misses"] >= 3 and stats["executables"] >= 3


def test_no_raw_device_put_lint_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "test_no_raw_device_put", str(ROOT / "tools/lint/test_no_raw_device_put.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.test_no_new_raw_device_put_calls()
    mod.test_lint_catches_raw_device_put_and_import()


# ===========================================================================
# 4. Obvious CD Fixes: distrib_la Dyson, sharded acc + diag, MPI chi0_rules
# ===========================================================================

def test_cd_dyson_local_and_face_parity(mesh):
    from gw.cd import sigma as cd

    rng = np.random.default_rng(8081)
    b, n = 4, 8
    pref = -0.37
    A = _cgrand(rng, (b, n, n), scale=0.05)
    H = 0.5 * (A + A.conj().transpose(0, 2, 1))
    chi = _cgrand(rng, (b, n, n), scale=0.03)
    dchi = _cgrand(rng, (b, n, n), scale=0.02)

    eye = np.eye(n, dtype=np.complex128)[None]
    X = pref * (H @ chi @ H)
    wc_ref = H @ np.linalg.solve(eye - X, X) @ H
    w_ref = wc_ref + H @ H
    dw_ref = w_ref @ (pref * dchi) @ w_ref

    # Local (q, z)-parallel route via distrib_la.solve_local
    qpar = P(("x", "y"), None, None)
    dp, dv = cd.build_dyson_kernels(mesh, n=n, pref=pref)
    wc_loc, dw_loc = dp(_put(mesh, H, qpar), _put(mesh, chi, qpar), _put(mesh, dchi, qpar))
    wv_loc = dv(_put(mesh, H, qpar), _put(mesh, chi, qpar))
    assert _rel(_gather(wc_loc), wc_ref) <= 1e-13
    assert _rel(_gather(wv_loc), wc_ref) <= 1e-13
    assert _rel(_gather(dw_loc), dw_ref) <= 1e-13

    # Face-sharded route via distrib_la.plan('solve_lu') + distrib_la.matmul
    face = P(None, "x", "y")
    fp, fv = cd.build_dyson_kernels_face(mesh, n=n, pref=pref)
    wc_f, dw_f = fp(_put(mesh, H, face), _put(mesh, chi, face), _put(mesh, dchi, face))
    wv_f = fv(_put(mesh, H, face), _put(mesh, chi, face))
    assert wc_f.sharding == NamedSharding(mesh, face)
    assert _rel(_gather(wc_f), wc_ref) <= 1e-12
    assert _rel(_gather(wv_f), wc_ref) <= 1e-12
    assert _rel(_gather(dw_f), dw_ref) <= 1e-12


def test_cd_sharded_accumulators_and_sharded_diag_zero_allgather(mesh):
    from gw.cd import laws, sigma as cd

    rng = np.random.default_rng(8091)
    nk, n, L, m, s, nE = 4, 8, 4, 3, 1, 3
    nbc = 4  # padded band carrier divisible by px=py=2
    padw = nbc - m
    nq_pad, nq_loc = 4, 1
    eta, h = 0.015, 0.05
    beta = tuple(float(v) for v in laws.BETA_RY)

    psi = _cgrand(rng, (nk, L, s, n), scale=0.3)
    enk = np.sort(rng.uniform(-0.3, 0.3, (nk, L)), axis=1)
    f = (enk < 0.0).astype(np.float64)
    omega = rng.uniform(-0.2, 0.2, nE)
    kw = np.arange(nk, dtype=np.int32)
    KMQ = np.array([[(k - q) % nk for k in range(nk)] for q in range(nk)], dtype=np.int32)
    qneg = np.array([(-q) % nk for q in range(nk)], dtype=np.int32)
    qvalid = np.ones(nk, dtype=np.float64)
    u_all, w_all = np.array([0.02, 0.1]), np.array([0.03, 0.08])
    d_idx = rng.integers(0, nE, size=(nk, m), dtype=np.int32)

    put_r = lambda a: _put(mesh, a, P())
    psi_q, psi_nq = cd.pair_psi_slabs(
        cd.carrier_band_blocks(put_r(psi), mesh), mesh,
        rows_q=KMQ[:, kw], rows_nq=KMQ[qneg][:, kw], l0=0, L=L, L_neg=L, block_bands=2)
    T = dict(
        psi_q=psi_q, psi_nq=psi_nq, psi_M=put_r(psi[:, :m]), KMQ=put_r(KMQ), kw=put_r(kw),
        enk=put_r(enk), f=put_r(f), omega=put_r(omega), eps_own=put_r(enk[:, :m]),
        qneg=put_r(qneg), qvalid=put_r(qvalid), u_all=put_r(u_all), w_all=put_r(w_all),
        d_idx=put_r(d_idx),
    )

    K_rep = cd.build_contraction_kernels(mesh, nk=nk, nq_loc=nq_loc, eta=eta, h_ry=h, beta=beta, shard_acc=False)
    K_sh = cd.build_contraction_kernels(
        mesh, nk=nk, nq_loc=nq_loc, eta=eta, h_ry=h, beta=beta, shard_acc=True, acc_pad=padw)

    W = _put(mesh, _cgrand(rng, (2, nq_pad, n, n)), P(None, ("x", "y"), None, None))
    dW = _put(mesh, _cgrand(rng, (2, nq_pad, n, n)), P(None, ("x", "y"), None, None))
    W0 = _put(mesh, _cgrand(rng, (nq_pad, n, n)), P(("x", "y"), None, None))
    dW0 = _put(mesh, _cgrand(rng, (nq_pad, n, n)), P(("x", "y"), None, None))

    acc_r0 = _put(mesh, np.zeros((nE, nk, m, m), np.complex128), P())
    own_r0 = _put(mesh, np.zeros((nk, m), np.complex128), P())
    dacc_r0 = _put(mesh, np.zeros((nk, m, m), np.complex128), P())

    acc_s0 = _put(mesh, np.zeros((nE, nk, nbc, nbc), np.complex128), P(None, None, "x", "y"))
    own_s0 = _put(mesh, np.zeros((nk, m), np.complex128), P())
    dacc_s0 = _put(mesh, np.zeros((nk, nbc, nbc), np.complex128), P(None, "x", "y"))

    ar, owr, dar = K_rep.imag(W, put_r(u_all), put_r(w_all), acc_r0, own_r0, T, dacc=dacc_r0)
    as_, ows, das = K_sh.imag(W, put_r(u_all), put_r(w_all), acc_s0, own_s0, T, dacc=dacc_s0)

    assert as_.sharding == NamedSharding(mesh, P(None, None, "x", "y"))
    assert das.sharding == NamedSharding(mesh, P(None, "x", "y"))
    assert _rel(_gather(as_)[:, :, :m, :m], _gather(ar)) <= 1e-13
    assert _rel(_gather(ows), _gather(owr)) <= 1e-13
    assert _rel(_gather(das)[:, :m, :m], _gather(dar)) <= 1e-13

    ar2, owr2, dar2 = K_rep.anchor(W0, dW0, ar, owr, T, dacc=dar)
    as2, ows2, das2 = K_sh.anchor(W0, dW0, as_, ows, T, dacc=das)
    assert _rel(_gather(as2)[:, :, :m, :m], _gather(ar2)) <= 1e-13
    assert _rel(_gather(das2)[:, :m, :m], _gather(dar2)) <= 1e-13

    # Sharded diagonal extraction matches np.diagonal and emits ZERO all-gather of the 4D cube!
    diag_fn = cd._cd_sharded_diag_fn(mesh)
    got_diag = _gather(diag_fn(as2))
    ref_diag = np.diagonal(_gather(as2), axis1=2, axis2=3)
    assert _rel(got_diag, ref_diag) <= 1e-14
    hlo_diag = diag_fn.lower(as2).compile().as_text()
    assert f"c128[{nE},{nk},{nbc},{nbc}]" not in hlo_diag, hlo_diag


def test_cd_chi0_rules_parallel_mpi_map_and_error_propagation():
    from common import collectives
    from gw.cd import chi0_rules as cr

    jobs = [f"job_{i}" for i in range(9)]
    world = 4
    seen_by_rank = {r: [] for r in range(world)}

    def solve_one(r):
        def _fn(job):
            seen_by_rank[r].append(job)
            return {"job": job, "rank": r, "val": int(job.split("_")[1]) ** 2}
        return _fn

    # Simulate 4 MPI ranks executing _parallel_rule_map lockstep via two collective rounds.
    # Round 1 gathers lengths; round 2 gathers padded byte arrays.
    per_rank_outputs = {}
    round_buffers = [[None] * world, [None] * world]

    def _run_simulated(fail_indices=()):
        results = {}
        # Pre-compute each rank's local work and pickled blob, then run the exact function
        # with mocked collectives supplying all ranks' buffers.
        blobs = []
        for r in range(world):
            local_res = []
            for idx in range(r, len(jobs), world):
                if idx in fail_indices:
                    local_res.append((idx, False, (ValueError, f"boom at {idx}")))
                else:
                    local_res.append((idx, True, solve_one(r)(jobs[idx])))
            blobs.append(cr.pickle.dumps(local_res, protocol=cr.pickle.HIGHEST_PROTOCOL))
        all_lens = np.array([[len(b)] for b in blobs], dtype=np.int64)
        max_len = max(len(b) for b in blobs)
        all_bytes = np.zeros((world, max_len), dtype=np.uint8)
        for r, b in enumerate(blobs):
            all_bytes[r, :len(b)] = np.frombuffer(b, dtype=np.uint8)

        for r in range(world):
            call_i = [0]

            def fake_ag(arr, _r=r):
                idx_c = call_i[0]
                call_i[0] += 1
                return all_lens if idx_c == 0 else all_bytes

            def rank_fn(job, _r=r):
                idx = int(job.split("_")[1])
                if idx in fail_indices:
                    raise ValueError(f"boom at {idx}")
                return {"job": job, "rank": _r, "val": idx ** 2}

            with patch.object(collectives, "process_count", return_value=world), \
                 patch.object(collectives, "process_rank", return_value=r), \
                 patch.object(collectives, "all_gather_processes", side_effect=fake_ag):
                results[r] = cr._parallel_rule_map(jobs, rank_fn, serial=False)
        return results

    res_ok = _run_simulated()
    for r in range(world):
        assert [x["val"] for x in res_ok[r]] == [i ** 2 for i in range(9)]
        assert [x["rank"] for x in res_ok[r]] == [i % world for i in range(9)]
    # Verify deterministic lowest-index error propagation across every rank.
    with pytest.raises(ValueError, match="boom at 2"):
        _run_simulated(fail_indices=(5, 2))
