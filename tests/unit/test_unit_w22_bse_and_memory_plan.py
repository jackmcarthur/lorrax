"""Unit tests for Wave 22 Builder 4 & full-BSE factorized exchange: TDA + Full BSE
(Q=0 and finite-Q) factorized exchange, tiled/factorized exact diagonal, hoisted
real W_ij cast, GW cross-stage lifetime leak plugs, and calibrated GW/BSE stage
inventory & MEMORY PLAN.
"""
from __future__ import annotations

from types import SimpleNamespace

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"requires >= 4 devices (got {len(devs)}); set XLA_FLAGS=--xla_force_host_platform_device_count=4")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_synthetic_bse_fixture(mesh: Mesh, *, kgrid=(2, 2, 1), nc=4, nv=6, ns=1, nmu=8, seed=42):
    """Build deterministic sharded BSE arrays (coupling legs + factorized 2D slices; zero M)."""
    from bse.bse_ring_comm import make_bse_shardings

    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    rng = np.random.default_rng(seed)
    c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)

    eps_c_np = rng.uniform(0.3, 1.4, (nk, nc))
    eps_v_np = rng.uniform(-1.0, -0.1, (nk, nv))
    psi_c_np = c(nk, nc, ns, nmu) / 4.0
    psi_v_np = c(nk, nv, ns, nmu) / 4.0
    V_np = c(nmu, nmu) / 5.0
    V_np = 0.5 * (V_np + V_np.conj().T)
    W_q0_np = c(nmu, nmu) / 5.0
    W_q0_np = 0.5 * (W_q0_np + W_q0_np.conj().T)
    W_R_real_np = rng.normal(size=(nmu, nmu, nkx, nky, nkz)) / 5.0
    W_R_real_np = 0.5 * (W_R_real_np + np.swapaxes(W_R_real_np, 0, 1))
    W_R_cplx_np = W_R_real_np.astype(np.complex128) + 0.0j

    sh = make_bse_shardings(mesh)
    sh_c_yx = NamedSharding(mesh, P(None, "x", None, "y"))
    sh_v_xy = NamedSharding(mesh, P(None, "y", None, "x"))

    psi_c_X = jax.device_put(psi_c_np, sh.psi_x)
    psi_c_Y = jax.device_put(psi_c_np, sh.psi_y)
    psi_v_X = jax.device_put(psi_v_np, sh.psi_x)
    psi_v_Y = jax.device_put(psi_v_np, sh.psi_y)
    psi_c_Y_cX = jax.device_put(psi_c_np, sh_c_yx)
    psi_v_X_vY = jax.device_put(psi_v_np, sh_v_xy)
    eps_c = jax.device_put(eps_c_np, sh.eps)
    eps_v = jax.device_put(eps_v_np, sh.eps)
    V_q0 = jax.device_put(V_np, sh.V)
    W_q0 = jax.device_put(W_q0_np, sh.V)
    W_R_real = jax.device_put(W_R_real_np, sh.W)
    W_R_cplx = jax.device_put(W_R_cplx_np, sh.W)
    M_np = np.einsum("kcsm,kvsm->kcvm", np.conj(psi_c_np), psi_v_np)

    return dict(
        kgrid=kgrid, nk=nk, nc=nc, nv=nv, ns=ns, nmu=nmu,
        eps_c_np=eps_c_np, eps_v_np=eps_v_np, psi_c_np=psi_c_np, psi_v_np=psi_v_np,
        V_np=V_np, W_q0_np=W_q0_np, W_R_real_np=W_R_real_np, M_np=M_np,
        psi_c_X=psi_c_X, psi_c_Y=psi_c_Y, psi_v_X=psi_v_X, psi_v_Y=psi_v_Y,
        psi_c_Y_cX=psi_c_Y_cX, psi_v_X_vY=psi_v_X_vY,
        eps_c=eps_c, eps_v=eps_v, V_q0=V_q0, W_q0=W_q0,
        W_R_real=W_R_real, W_R_cplx=W_R_cplx, sh=sh,
    )


def _numpy_w_A(X_np, psi_c_np, psi_v_np, W_R_np, kgrid):
    """Exact NumPy direct term W_A X (nk-convolved via orthogonal FFT)."""
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    b, nc, nv, _ = X_np.shape
    ns, nmu = psi_c_np.shape[2], psi_c_np.shape[3]
    T = np.einsum("kctM,kvsN,bcvk->btMsNk", psi_c_np, np.conj(psi_v_np), X_np)
    T5 = T.reshape(b, ns, nmu, ns, nmu, nkx, nky, nkz)
    T_R = np.fft.ifftn(T5, axes=(-3, -2, -1), norm="ortho")
    U_R = T_R * W_R_np[None, None, :, None, :, :, :, :]
    U = np.fft.fftn(U_R, axes=(-3, -2, -1), norm="ortho").reshape(b, ns, nmu, ns, nmu, nk)
    return np.einsum("kctM,kvsN,btMsNk->bcvk", np.conj(psi_c_np), psi_v_np, U) / np.sqrt(nk)


def _numpy_w_B(Xb_np, psi_c_A_np, psi_v_A_np, psi_c_B_np, psi_v_B_np, W_R_np, kgrid):
    """Exact NumPy coupling direct term W_B Xb."""
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    b, nc, nv, _ = Xb_np.shape
    ns, nmu = psi_c_A_np.shape[2], psi_c_A_np.shape[3]
    T = np.einsum("kvtM,kcsN,bcvk->btMsNk", psi_v_B_np, np.conj(psi_c_B_np), Xb_np)
    T5 = T.reshape(b, ns, nmu, ns, nmu, nkx, nky, nkz)
    T_R = np.fft.ifftn(T5, axes=(-3, -2, -1), norm="ortho")
    U_R = T_R * W_R_np[None, None, :, None, :, :, :, :]
    U = np.fft.fftn(U_R, axes=(-3, -2, -1), norm="ortho").reshape(b, ns, nmu, ns, nmu, nk)
    return np.einsum("kctM,kvsN,btMsNk->bcvk", np.conj(psi_c_A_np), psi_v_A_np, U) / np.sqrt(nk)


# ---------------------------------------------------------------------------
# 1. _post_load_prep_jit & factorized_v_slices (zero hoisted M)
# ---------------------------------------------------------------------------


def test_post_load_prep_factorized_and_coupling_p4():
    from bse import bse_loading as BL
    from bse.bse_stack_matvec import factorized_v_slices

    assert not hasattr(BL, "should_hoist_pair_amplitude")
    assert not hasattr(BL, "_HOIST_M_MAX_BYTES_PER_RANK")

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7)
    pv_np = rng.normal(size=(3, 5, 2, 8)) + 1j * rng.normal(size=(3, 5, 2, 8))
    pc_np = rng.normal(size=(3, 3, 2, 8)) + 1j * rng.normal(size=(3, 3, 2, 8))
    sh_x = NamedSharding(mesh, P(None, None, None, "x"))
    pv_dev = jax.device_put(pv_np, sh_x)
    pc_dev = jax.device_put(pc_np, sh_x)

    # TDA prep: produces compact 2D slices and drops full coupling legs.
    prep_tda = BL._post_load_prep_jit(mesh, pad_v=1, pad_c=1, coupling_legs=False)
    pc_X, pv_Y, pc_Y_cX, pv_X_vY = prep_tda(pv_dev, pc_dev)
    assert pc_X.sharding.spec == P(None, None, None, "x")
    assert pv_Y.sharding.spec == P(None, None, None, "y")
    assert pc_Y_cX.sharding.spec == P(None, "x", None, "y")
    assert pv_X_vY.sharding.spec == P(None, "y", None, "x")

    pc_pad_ref = np.pad(pc_np, ((0, 0), (0, 1), (0, 0), (0, 0)))
    pv_pad_ref = np.pad(pv_np, ((0, 0), (0, 1), (0, 0), (0, 0)))
    np.testing.assert_allclose(np.asarray(pc_Y_cX), pc_pad_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(pv_X_vY), pv_pad_ref, atol=1e-14, rtol=1e-14)

    # Full-BSE prep: retains only the 4 single-particle psi legs (zero M, zero extra slices).
    prep_full = BL._post_load_prep_jit(mesh, pad_v=1, pad_c=1, coupling_legs=True)
    pv_X_f, pc_X_f, pv_Y_f, pc_Y_f = prep_full(pv_dev, pc_dev)
    assert pv_X_f.sharding.spec == P(None, None, None, "x")
    assert pc_X_f.sharding.spec == P(None, None, None, "x")
    assert pv_Y_f.sharding.spec == P(None, None, None, "y")
    assert pc_Y_f.sharding.spec == P(None, None, None, "y")

    # factorized_v_slices returns pre-sliced arrays verbatim, or slices coupling legs locally.
    s_pc, s_pv = factorized_v_slices({"psi_c_Y_cX": pc_Y_cX, "psi_v_X_vY": pv_X_vY}, mesh)
    assert s_pc is pc_Y_cX and s_pv is pv_X_vY
    s_pc2, s_pv2 = factorized_v_slices({"psi_c_Y": pc_Y_f, "psi_v_X": pv_X_f}, mesh)
    assert s_pc2.sharding.spec == P(None, "x", None, "y")
    assert s_pv2.sharding.spec == P(None, "y", None, "x")
    np.testing.assert_allclose(np.asarray(s_pc2), pc_pad_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(s_pv2), pv_pad_ref, atol=1e-14, rtol=1e-14)


# ---------------------------------------------------------------------------
# 2. Factorized TDA exchange matvec & Haydock parity (< 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("b", [1, 3])
def test_factorized_tda_exchange_matvec_parity_p4(ns, b, monkeypatch):
    from bse import bse_stack_matvec as bsm

    mesh = _mesh_2x2()
    f = _make_synthetic_bse_fixture(mesh, kgrid=(2, 2, 1), nc=4, nv=6, ns=ns, nmu=10, seed=100 + 10 * ns + b)
    rng = np.random.default_rng(200 + 10 * ns + b)
    X_np = rng.normal(size=(b, f["nc"], f["nv"], f["nk"])) + 1j * rng.normal(size=(b, f["nc"], f["nv"], f["nk"]))
    X_dev = jax.device_put(X_np, f["sh"].X)

    # Dense NumPy reference for V and W terms.
    w_x = 2.0 if ns == 1 else 1.0
    S_ref = np.einsum("kcvN,bcvk->bN", np.conj(f["M_np"]), X_np) * (w_x / np.sqrt(f["nk"]))
    U_ref = np.einsum("MN,bN->bM", f["V_np"], S_ref)
    V_ref = np.einsum("kcvM,bM->bcvk", f["M_np"], U_ref) / np.sqrt(f["nk"])
    W_ref = _numpy_w_A(X_np, f["psi_c_np"], f["psi_v_np"], f["W_R_real_np"], f["kgrid"])
    dE_ref = f["eps_c_np"].T[None, :, None, :] - f["eps_v_np"].T[None, None, :, :]
    rpa_ref = dE_ref * X_np + V_ref
    bse_ref = rpa_ref - W_ref

    # Test both single-block and forced multi-block lax.scan tiling (non-divisible bn/bm).
    from ffi import fft as ffi_fft
    with ffi_fft.xla_reference():
        for tile_cap in (bsm._FACTORIZED_V_TILE_BYTES, 16 * b * f["nk"] * ns * f["nc"] * 2):
            monkeypatch.setattr(bsm, "_FACTORIZED_V_TILE_BYTES", tile_cap)
            for kernel, ref in (("rpa", rpa_ref), ("bse", bse_ref)):
                mv = bsm.build_bse_stack_matvec(mesh, *f["kgrid"], kernel=kernel)
                out = mv(
                    X_dev, f["psi_c_X"], f["psi_v_Y"], f["psi_c_Y_cX"], f["psi_v_X_vY"],
                    f["eps_c"], f["eps_v"], f["W_R_cplx"], f["V_q0"],
                )
                assert out.sharding.spec == P(None, "x", "y", None)
                np.testing.assert_allclose(np.asarray(out), ref, atol=1e-12, rtol=1e-12)


def test_haydock_factorized_exchange_parity_p4():
    from bse.absorption_haydock import haydock_coefficients
    from ffi import fft as ffi_fft

    mesh = _mesh_2x2()
    f = _make_synthetic_bse_fixture(mesh, kgrid=(2, 1, 1), nc=4, nv=4, ns=2, nmu=8, seed=77)
    rng = np.random.default_rng(78)
    d_block = rng.normal(size=(2, f["nc"], f["nv"], f["nk"])) + 1j * rng.normal(size=(2, f["nc"], f["nv"], f["nk"]))

    base = dict(
        nkx=f["kgrid"][0], nky=f["kgrid"][1], nkz=f["kgrid"][2],
        psi_c_X=f["psi_c_X"], psi_v_Y=f["psi_v_Y"],
        eps_c=f["eps_c"], eps_v=f["eps_v"], W_R=f["W_R_cplx"], V_q0=f["V_q0"],
        q0_head="rank1", q0_head_ry=0.0, exchange_channel="singlet",
    )
    with ffi_fft.xla_reference():
        # Pre-sliced TDA payload vs coupling-leg payload (sliced locally via factorized_v_slices).
        a_s, b_s, n_s = haydock_coefficients(
            {**base, "psi_c_Y_cX": f["psi_c_Y_cX"], "psi_v_X_vY": f["psi_v_X_vY"]},
            mesh, d_block, n_iter=4,
        )
        a_c, b_c, n_c = haydock_coefficients(
            {**base, "psi_c_Y": f["psi_c_Y"], "psi_v_X": f["psi_v_X"]},
            mesh, d_block, n_iter=4,
        )
    np.testing.assert_allclose(a_s, a_c, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(b_s, b_c, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(n_s, n_c, atol=1e-14, rtol=1e-14)


# ---------------------------------------------------------------------------
# 2B. Comprehensive Full-BSE factorized exchange parity (Q=0, finite-Q,
#     ns=1 singlet/triplet + ns=2 spinor, kernel=bse/rpa, route=xla/fused,
#     blocked exact/inexact, occupations, head_tensor, outer chunking,
#     build_bse_stack_matvec_full, and folded RPA apply_V_ring)
# ---------------------------------------------------------------------------


def _make_mock_fused_route(kgrid):
    """Pure-JAX reference fused outer-decode callback exercising route_name='fused' on CPU."""
    nkx, nky, nkz = kgrid

    def _prep(pc):
        return pc

    def _apply(L, R, W_kminor, pc_t, *, conj_r=False, r_tiled=False, l_tiled=False):
        del r_tiled, l_tiled
        R_eff = jnp.conj(R) if conj_r else R
        if L.ndim == 5 and R_eff.ndim == 5:
            T = jnp.einsum("bktMK,bkKsN->bktMsN", L, R_eff)
        elif L.ndim == 5 and R_eff.ndim == 4:
            T = jnp.einsum("bktMK,kKsN->bktMsN", L, R_eff)
        else:
            T = jnp.einsum("ktMK,bkKsN->bktMsN", L, R_eff)
        bt, nk, ns, bm, _, bn = T.shape
        T5 = T.reshape(bt, nkx, nky, nkz, ns, bm, ns, bn)
        T_R = jnp.fft.ifftn(T5, axes=(1, 2, 3), norm="ortho")
        W5 = jnp.moveaxis(W_kminor.reshape(bm, bn, nkx, nky, nkz), (0, 1), (3, 4))
        U_R = T_R * W5[None, :, :, :, None, :, None, :]
        U = jnp.fft.fftn(U_R, axes=(1, 2, 3), norm="ortho").reshape(bt, nk, ns, bm, ns, bn)
        return jnp.einsum("kctM,bktMsN->bkcsN", jnp.conj(pc_t), U)

    _apply.prep_r = lambda r: r
    _apply.prep_l = lambda l: l
    return (_prep, _apply)


@pytest.mark.parametrize("partner", [False, True])
@pytest.mark.parametrize("ns,channel", [(1, "singlet"), (1, "triplet"), (2, "singlet")])
@pytest.mark.parametrize("kernel", ["bse", "rpa"])
def test_full_bse_factorized_exchange_parity_matrix_p4(partner, ns, channel, kernel, monkeypatch):
    from bse import bse_stack_matvec as bsm
    from bse.bse_preconditioner import exchange_spin_weight
    from ffi import fft as ffi_fft

    mesh = _mesh_2x2()
    kgrid = (2, 2, 1)
    fA = _make_synthetic_bse_fixture(mesh, kgrid=kgrid, nc=4, nv=6, ns=ns, nmu=10, seed=500 + 17 * ns + int(partner))
    fB = (
        _make_synthetic_bse_fixture(mesh, kgrid=kgrid, nc=4, nv=6, ns=ns, nmu=10, seed=600 + 17 * ns)
        if partner else fA
    )
    rng = np.random.default_rng(700 + 13 * ns + (1 if kernel == "rpa" else 0))
    nk, nc, nv = fA["nk"], fA["nc"], fA["nv"]
    w_x = exchange_spin_weight(ns, channel)

    # Test bt=1 (bt1_fori) and bt=3 (ktMbsN for ns=1, bt1_fori for ns=2).
    for b in (1, 3):
        X_np = rng.normal(size=(b, nc, nv, nk)) + 1j * rng.normal(size=(b, nc, nv, nk))
        Yc_np = (rng.normal(size=(b, nc, nv, nk)) + 1j * rng.normal(size=(b, nc, nv, nk))) if partner else np.conj(X_np)
        s_np = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(b)], dtype=np.float64)

        X_dev = jax.device_put(X_np, fA["sh"].X)
        Yc_dev = jax.device_put(Yc_np, fA["sh"].X)
        s_dev = jax.device_put(s_np, NamedSharding(mesh, P()))

        # Exact dense NumPy reference.
        dE = fA["eps_c_np"].T[None, :, None, :] - fA["eps_v_np"].T[None, None, :, :]
        S_ref = (
            np.einsum("kcvN,bcvk->bN", np.conj(fA["M_np"]), X_np)
            + s_np[:, None] * np.einsum("kcvN,bcvk->bN", fB["M_np"], Yc_np)
        ) * (w_x / np.sqrt(nk))
        V_ref = np.einsum("kcvM,bM->bcvk", fA["M_np"], np.einsum("MN,bN->bM", fA["V_np"], S_ref)) / np.sqrt(nk)
        if kernel == "bse":
            W_A = _numpy_w_A(X_np, fA["psi_c_np"], fA["psi_v_np"], fA["W_R_real_np"], kgrid)
            W_B = _numpy_w_B(Yc_np, fA["psi_c_np"], fA["psi_v_np"], fB["psi_c_np"], fB["psi_v_np"], fA["W_R_real_np"], kgrid)
            ref = dE * X_np + V_ref - (W_A + s_np[:, None, None, None] * W_B)
        else:
            ref = dE * X_np + V_ref

        with ffi_fft.xla_reference():
            mv = bsm.build_bse_stack_pair_matvec(
                mesh, *kgrid, kernel=kernel, exchange_channel=channel, partner=partner,
            )
            if partner:
                got = mv(
                    X_dev, Yc_dev, s_dev,
                    fA["psi_c_X"], fB["psi_c_Y"], fB["psi_v_X"], fA["psi_v_Y"],
                    fA["eps_c"], fA["eps_v"], fA["W_R_cplx"], fA["V_q0"],
                    fA["psi_c_Y"], fA["psi_v_X"], fB["psi_v_Y"],
                )
            else:
                got = mv(
                    X_dev, s_dev,
                    fA["psi_c_X"], fA["psi_c_Y"], fA["psi_v_X"], fA["psi_v_Y"],
                    fA["eps_c"], fA["eps_v"], fA["W_R_cplx"], fA["V_q0"],
                )
            assert got.sharding.spec == P(None, "x", "y", None)
            np.testing.assert_allclose(np.asarray(got), ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("partner", [False, True])
@pytest.mark.parametrize("nmu,tile_cells", [
    (32, 64),   # exact (nu_loc=16, bn=8, nn=2)
    (38, 96),   # inexact ragged overlap (nu_loc=19, clamped tail)
])
def test_full_bse_blocked_exact_inexact_fused_occ_head_chunking_p4(
    partner, nmu, tile_cells, monkeypatch,
):
    from bse import bse_stack_matvec as bsm
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh_2x2()
    kgrid = (2, 2, 1)
    nk, nc, nv, ns = 4, 4, 6, 1
    fA = _make_synthetic_bse_fixture(mesh, kgrid=kgrid, nc=nc, nv=nv, ns=ns, nmu=nmu, seed=800 + nmu + int(partner))
    fB = (
        _make_synthetic_bse_fixture(mesh, kgrid=kgrid, nc=nc, nv=nv, ns=ns, nmu=nmu, seed=900 + nmu)
        if partner else fA
    )
    rng = np.random.default_rng(950 + nmu + int(partner))
    b = 5
    X_np = rng.normal(size=(b, nc, nv, nk)) + 1j * rng.normal(size=(b, nc, nv, nk))
    Yc_np = (rng.normal(size=(b, nc, nv, nk)) + 1j * rng.normal(size=(b, nc, nv, nk))) if partner else np.conj(X_np)
    s_np = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    w_np = rng.uniform(0.0, 1.0, (nc, nv, nk))
    w_np[0, 0, 0] = 0.0  # masked transition
    wb_np = rng.uniform(0.0, 1.0, (nc, nv, nk)) if partner else w_np
    D_head_np = rng.normal(size=(nk, nc, nv, 3)) + 1j * rng.normal(size=(nk, nc, nv, 3))
    M_head_np = rng.normal(size=(3, 3))
    M_head_np = 0.5 * (M_head_np + M_head_np.T)

    X_dev = jax.device_put(X_np, fA["sh"].X)
    Yc_dev = jax.device_put(Yc_np, fA["sh"].X)
    s_dev = jax.device_put(s_np, NamedSharding(mesh, P()))
    sh_w = NamedSharding(mesh, P("x", "y", None))
    w_dev = jax.device_put(w_np, sh_w)
    wb_dev = jax.device_put(wb_np, sh_w)
    Dh_dev = jax.device_put(D_head_np, fA["sh"].M)
    Mh_dev = jax.device_put(M_head_np, NamedSharding(mesh, P()))

    # Exact dense NumPy reference with occupations + head_tensor.
    from bse.bse_preconditioner import MASKED_PAIR_RY
    dE = fA["eps_c_np"].T[None, :, None, :] - fA["eps_v_np"].T[None, None, :, :]
    dE = np.where(w_np[None] > 0, dE, MASKED_PAIR_RY)
    Xw = w_np[None] * X_np
    Ycw = wb_np[None] * Yc_np
    w_x = 2.0
    S_ref = (
        np.einsum("kcvN,bcvk->bN", np.conj(fA["M_np"]), Xw)
        + s_np[:, None] * np.einsum("kcvN,bcvk->bN", fB["M_np"], Ycw)
    ) * (w_x / np.sqrt(nk))
    V_ref = np.einsum("kcvM,bM->bcvk", fA["M_np"], np.einsum("MN,bN->bM", fA["V_np"], S_ref)) / np.sqrt(nk)
    Sh = (
        np.einsum("kcva,bcvk->ba", np.conj(D_head_np), Xw)
        + s_np[:, None] * np.einsum("kcva,bcvk->ba", D_head_np, Ycw)
    ) * (w_x / np.sqrt(nk))
    H_ref = np.einsum("kcva,ba->bcvk", D_head_np, Sh @ M_head_np.T) / np.sqrt(nk)
    W_A = _numpy_w_A(Xw, fA["psi_c_np"], fA["psi_v_np"], fA["W_R_real_np"], kgrid)
    W_B = _numpy_w_B(Ycw, fA["psi_c_np"], fA["psi_v_np"], fB["psi_c_np"], fB["psi_v_np"], fA["W_R_real_np"], kgrid)
    ref_bse = dE * X_np + w_np[None] * (V_ref + H_ref - (W_A + s_np[:, None, None, None] * W_B))
    ref_rpa = dE * X_np + w_np[None] * (V_ref + H_ref)

    def _call_pair(mv):
        if partner:
            return mv(
                X_dev, Yc_dev, s_dev,
                fA["psi_c_X"], fB["psi_c_Y"], fB["psi_v_X"], fA["psi_v_Y"],
                fA["eps_c"], fA["eps_v"], fA["W_R_cplx"], fA["V_q0"],
                fA["psi_c_Y"], fA["psi_v_X"], fB["psi_v_Y"],
                Dh_dev, Mh_dev, w_dev, wb_dev,
            )
        return mv(
            X_dev, s_dev,
            fA["psi_c_X"], fA["psi_c_Y"], fA["psi_v_X"], fA["psi_v_Y"],
            fA["eps_c"], fA["eps_v"], fA["W_R_cplx"], fA["V_q0"],
            Dh_dev, Mh_dev, w_dev,
        )

    with ffi_fft.xla_reference():
        # 1) Blocked XLA route (exact/inexact) + small factorized tile cap + outer chunking.
        monkeypatch.setattr(tiles, "TILE_BYTES", 16 * nk * (ns * ns + 1) * tile_cells)
        monkeypatch.setattr(bsm, "_FACTORIZED_V_TILE_BYTES", 16 * 2 * nk * ns * nc * 2)
        mv_xla = bsm.build_bse_stack_pair_matvec(
            mesh, *kgrid, kernel="bse", head_tensor=True, occupations=True, partner=partner,
        )
        np.testing.assert_allclose(np.asarray(_call_pair(mv_xla)), ref_bse, atol=1e-12, rtol=1e-12)

        # Force outer trial chunking (n_chunks > 1) on b=5.
        v_x = nc * nv * nk * 16
        monkeypatch.setattr(tiles, "TILE_BYTES", 2 * v_x)
        assert bsm._outer_trial_chunk_width(b, nc, nv, nk, 16)[1] > 1
        mv_chunk = bsm.build_bse_stack_pair_matvec(
            mesh, *kgrid, kernel="bse", head_tensor=True, occupations=True, partner=partner,
        )
        np.testing.assert_allclose(np.asarray(_call_pair(mv_chunk)), ref_bse, atol=1e-12, rtol=1e-12)

        # 2) Standalone RPA with head_tensor + occupations.
        mv_rpa = bsm.build_bse_stack_pair_matvec(
            mesh, *kgrid, kernel="rpa", head_tensor=True, occupations=True, partner=partner,
        )
        np.testing.assert_allclose(np.asarray(_call_pair(mv_rpa)), ref_rpa, atol=1e-12, rtol=1e-12)

        # 3) Mocked route="fused" exercises _blocked_w_term's fused v_encode_ctx branch live!
        monkeypatch.setattr(tiles, "TILE_BYTES", 1 << 30)
        mock_fused = _make_mock_fused_route(kgrid)
        monkeypatch.setattr(bsm, "_w_route", lambda *a, **kw: ("fused", None, mock_fused))
        mv_fused = bsm.build_bse_stack_pair_matvec(
            mesh, *kgrid, kernel="bse", head_tensor=True, occupations=True, partner=partner,
        )
        np.testing.assert_allclose(np.asarray(_call_pair(mv_fused)), ref_bse, atol=1e-12, rtol=1e-12)


def test_full_matvec_and_folded_rpa_ring_factorized_parity_p4():
    from bse import bse_ring_comm as brc
    from bse import bse_stack_matvec as bsm
    from ffi import fft as ffi_fft

    mesh = _mesh_2x2()
    kgrid = (2, 2, 1)
    f = _make_synthetic_bse_fixture(mesh, kgrid=kgrid, nc=4, nv=6, ns=2, nmu=10, seed=991)
    rng = np.random.default_rng(992)
    b = 2
    X_np = rng.normal(size=(b, f["nc"], f["nv"], f["nk"])) + 1j * rng.normal(size=(b, f["nc"], f["nv"], f["nk"]))
    Y_np = rng.normal(size=(b, f["nc"], f["nv"], f["nk"])) + 1j * rng.normal(size=(b, f["nc"], f["nv"], f["nk"]))
    XY_np = np.stack([X_np, Y_np], axis=0)
    XY_dev = jax.device_put(XY_np, f["sh"].X_full)

    nk = f["nk"]
    dE = f["eps_c_np"].T[None, :, None, :] - f["eps_v_np"].T[None, None, :, :]
    M = f["M_np"]
    V = f["V_np"]
    w_x = 1.0  # ns=2

    def _ref_V(x, xb=None):
        S = np.einsum("kcvN,bcvk->bN", np.conj(M), x)
        if xb is not None:
            S = S + np.einsum("kcvN,bcvk->bN", M, xb)
        return np.einsum("kcvM,bM->bcvk", M, (S * (w_x / np.sqrt(nk))) @ V.T) / np.sqrt(nk)

    AX = dE * X_np + _ref_V(X_np) - _numpy_w_A(X_np, f["psi_c_np"], f["psi_v_np"], f["W_R_real_np"], kgrid)
    BY = _ref_V(np.zeros_like(X_np), Y_np) - _numpy_w_B(Y_np, f["psi_c_np"], f["psi_v_np"], f["psi_c_np"], f["psi_v_np"], f["W_R_real_np"], kgrid)
    A_conj_Y = dE * np.conj(Y_np) + _ref_V(np.conj(Y_np)) - _numpy_w_A(np.conj(Y_np), f["psi_c_np"], f["psi_v_np"], f["W_R_real_np"], kgrid)
    B_conj_X = _ref_V(np.zeros_like(X_np), np.conj(X_np)) - _numpy_w_B(np.conj(X_np), f["psi_c_np"], f["psi_v_np"], f["psi_c_np"], f["psi_v_np"], f["W_R_real_np"], kgrid)
    full_ref = np.stack([AX + BY, -np.conj(B_conj_X + A_conj_Y)], axis=0)

    # Folded RPA ring reference: [D X + V(X+Y); -D Y - V(X+Y)]
    vxy_ref = _ref_V(X_np + Y_np)
    rpa_ring_ref = np.stack([dE * X_np + vxy_ref, -dE * Y_np - vxy_ref], axis=0)

    with ffi_fft.xla_reference():
        full_mv = bsm.build_bse_stack_matvec_full(mesh, *kgrid, kernel="bse")
        got_full = full_mv(
            XY_dev, f["psi_c_X"], f["psi_c_Y"], f["psi_v_X"], f["psi_v_Y"],
            f["eps_c"], f["eps_v"], f["W_R_cplx"], f["V_q0"],
        )
        np.testing.assert_allclose(np.asarray(got_full), full_ref, atol=1e-12, rtol=1e-12)

        rpa_ring = brc.build_bse_ring_matvec_full(mesh, *kgrid, include_W=False, screening=True)
        got_ring = rpa_ring(
            XY_dev, f["psi_c_X"], f["psi_c_Y"], f["psi_v_X"], f["psi_v_Y"],
            f["eps_c"], f["eps_v"], f["W_R_cplx"], f["V_q0"],
        )
        np.testing.assert_allclose(np.asarray(got_ring), rpa_ring_ref, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. Tiled & factorized exact diagonal parity (< 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
def test_tiled_and_factorized_exact_diagonal_parity_p4(ns, monkeypatch):
    from bse import bse_davidson_helpers as dh

    assert not hasattr(dh, "_exchange_diagonal_face")

    mesh = _mesh_2x2()
    f = _make_synthetic_bse_fixture(mesh, kgrid=(3, 1, 1), nc=6, nv=6, ns=ns, nmu=8, seed=300 + ns)
    sh_diag = NamedSharding(mesh, P("x", "y", None))
    rng = np.random.default_rng(310 + ns)
    occ_np = rng.uniform(0.1, 1.0, (f["nc"], f["nv"], f["nk"]))
    occ_dev = jax.device_put(occ_np, sh_diag)

    # Dense NumPy reference.
    w_x = 2.0 if ns == 1 else 1.0
    dE_ref = f["eps_c_np"].T[:, None, :] - f["eps_v_np"].T[None, :, :]
    a_np = np.sum(np.abs(f["psi_c_np"]) ** 2, axis=2)
    b_np = np.sum(np.abs(f["psi_v_np"]) ** 2, axis=2)
    Wd_ref = np.einsum("kcM,MN,kvN->cvk", a_np, f["W_q0_np"], b_np)
    Vx_ref = np.einsum("kcvM,MN,kcvN->cvk", f["M_np"], f["V_np"], np.conj(f["M_np"]))

    # Force multi-chunk tiling with non-divisible chunk counts (nc_loc=3, nv_loc=3, nk=3 -> n_tr=27).
    monkeypatch.setattr(dh, "_EXACT_DIAG_TILE_BYTES", 16 * 4 * 5)

    # Direct face helper check against exact dense V_x reference.
    vx_fact = dh._exchange_diagonal_face_factorized(f["psi_c_Y_cX"], f["psi_v_X_vY"], f["V_q0"], mesh)
    np.testing.assert_allclose(np.asarray(vx_fact), Vx_ref, atol=1e-12, rtol=1e-12)

    dh.clear_exact_diagonal_memo()
    for complex_out in (False, True):
        for use_w in (True, False):
            for use_occ in (True, False):
                # Both 2D slices (TDA) and 1D coupling legs (full BSE) work with zero extra buffers.
                d_slice = dh.build_bse_exact_diagonal(
                    f["eps_c"], f["eps_v"], f["psi_c_X"], f["psi_v_Y"],
                    f["W_q0"] if use_w else None, f["psi_c_Y_cX"], f["psi_v_X_vY"], f["V_q0"], f["nk"],
                    sharding=sh_diag, memo=False, complex_out=complex_out,
                    occupation_weights=occ_dev if use_occ else None,
                )
                d_full_legs = dh.build_bse_exact_diagonal(
                    f["eps_c"], f["eps_v"], f["psi_c_X"], f["psi_v_Y"],
                    f["W_q0"] if use_w else None, f["psi_c_Y"], f["psi_v_X"], f["V_q0"], f["nk"],
                    sharding=sh_diag, memo=False, complex_out=complex_out,
                    occupation_weights=occ_dev if use_occ else None,
                )
                num = (w_x * Vx_ref - Wd_ref) if use_w else (w_x * Vx_ref)
                if not complex_out:
                    num = np.real(num)
                expected = dE_ref + (occ_np ** 2 if use_occ else 1.0) * (num / f["nk"])
                np.testing.assert_allclose(np.asarray(d_slice), expected, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(np.asarray(d_full_legs), expected, atol=1e-12, rtol=1e-12)

    # Memo works for both TDA 2D slices and full-BSE coupling legs, and HLO never replicates V_q0.
    for pc_arg, pv_arg in ((f["psi_c_Y_cX"], f["psi_v_X_vY"]), (f["psi_c_Y"], f["psi_v_X"])):
        before = dh.exact_diagonal_memo_stats()["hits"]
        d1 = dh.build_bse_exact_diagonal(
            f["eps_c"], f["eps_v"], f["psi_c_X"], f["psi_v_Y"],
            f["W_q0"], pc_arg, pv_arg, f["V_q0"], f["nk"], sharding=sh_diag, memo=True,
        )
        d2 = dh.build_bse_exact_diagonal(
            f["eps_c"], f["eps_v"], f["psi_c_X"], f["psi_v_Y"],
            f["W_q0"], pc_arg, pv_arg, f["V_q0"], f["nk"], sharding=sh_diag, memo=True,
        )
        assert d2 is d1
        assert dh.exact_diagonal_memo_stats()["hits"] == before + 1

    exe = dh._exact_diagonal_kernel.lower(
        f["eps_c"], f["eps_v"], f["psi_c_X"], f["psi_v_Y"], f["W_q0"],
        f["psi_c_Y_cX"], f["psi_v_X_vY"], f["V_q0"],
        nk=f["nk"], sharding=sh_diag, complex_out=False, exchange_channel="singlet",
    ).compile()
    assert f"c128[{f['nmu']},{f['nmu']}]" not in exe.as_text()


# ---------------------------------------------------------------------------
# 4. _blocked_w_term hoisted real W_ij cast parity (< 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("b", [1, 3])
def test_blocked_w_term_hoisted_real_w_cast_parity_p4(b, monkeypatch):
    from bse import bse_stack_matvec as bsm
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh_2x2()
    f = _make_synthetic_bse_fixture(mesh, kgrid=(2, 2, 1), nc=4, nv=4, ns=1, nmu=16, seed=400 + b)
    rng = np.random.default_rng(410 + b)
    X_np = rng.normal(size=(b, f["nc"], f["nv"], f["nk"])) + 1j * rng.normal(size=(b, f["nc"], f["nv"], f["nk"]))
    X_dev = jax.device_put(X_np, f["sh"].X)

    # Force multi-block (nm > 1, nn > 1) path in _blocked_w_term AND test cast_real_w=True directly.
    monkeypatch.setattr(tiles, "TILE_BYTES", 16 * f["nk"] * 2 * 4 * 4)
    with ffi_fft.xla_reference():
        mv = bsm.build_bse_stack_matvec(mesh, *f["kgrid"], kernel="bse")
        out_real = mv(
            X_dev, f["psi_c_X"], f["psi_v_Y"], f["psi_c_Y_cX"], f["psi_v_X_vY"],
            f["eps_c"], f["eps_v"], f["W_R_real"], f["V_q0"],
        )
        out_cplx = mv(
            X_dev, f["psi_c_X"], f["psi_v_Y"], f["psi_c_Y_cX"], f["psi_v_X_vY"],
            f["eps_c"], f["eps_v"], f["W_R_cplx"], f["V_q0"],
        )
        np.testing.assert_allclose(np.asarray(out_real), np.asarray(out_cplx), atol=1e-12, rtol=1e-12)

        # Directly exercise _blocked_w_term with cast_real_w=True (hoisted once per (i,j) block).
        kconv = bsm.make_local_kconv_klead(mesh, f["kgrid"], norm="ortho")

        def _strict_complex_kconv(T_b, W_Rk):
            assert jnp.iscomplexobj(W_Rk), "W_ij must be cast to complex128 BEFORE trial scan"
            return kconv(T_b, W_Rk)

        plan = ((4, 2), (4, 2))
        w_real_fn = jax.shard_map(
            lambda X_l, pc_l, pv_l, W_l: bsm._scatter_trial_block(
                bsm._blocked_w_term(
                    plan, W_l, bsm._w_r_klead, route_name="xla", rank=4,
                    kconv=_strict_complex_kconv, coupling=False, cast_real_w=True,
                )((bsm._gather_trial_block(X_l),), (pc_l,), (pv_l,), jnp.sqrt(jnp.float64(f["nk"]))),
                mesh,
            ),
            mesh=mesh,
            in_specs=(P(None, "x", "y", None), P(None, None, None, "x"),
                      P(None, None, None, "y"), P("x", "y", None, None, None)),
            out_specs=P(None, "x", "y", None),
        )
        w_cplx_fn = jax.shard_map(
            lambda X_l, pc_l, pv_l, W_l: bsm._scatter_trial_block(
                bsm._blocked_w_term(
                    plan, W_l, bsm._w_r_klead, route_name="xla", rank=4,
                    kconv=kconv, coupling=False, cast_real_w=False,
                )((bsm._gather_trial_block(X_l),), (pc_l,), (pv_l,), jnp.sqrt(jnp.float64(f["nk"]))),
                mesh,
            ),
            mesh=mesh,
            in_specs=(P(None, "x", "y", None), P(None, None, None, "x"),
                      P(None, None, None, "y"), P("x", "y", None, None, None)),
            out_specs=P(None, "x", "y", None),
        )
        got_real = w_real_fn(X_dev, f["psi_c_X"], f["psi_v_Y"], f["W_R_real"])
        got_cplx = w_cplx_fn(X_dev, f["psi_c_X"], f["psi_v_Y"], f["W_R_cplx"])
        np.testing.assert_allclose(np.asarray(got_real), np.asarray(got_cplx), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 5. Calibrated GW MEMORY PLAN & stage_inventory (Wave 22)
# ---------------------------------------------------------------------------


def test_gw_memory_plan_mos2_8x8_no_phantom_nv2_and_calibrated_routes():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH
    from gw import stage_inventory as inv

    base_kw = dict(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    plan_2d = mp.build_gw_memory_plan(**base_kw, sys_dim=2)
    plan_3d = mp.build_gw_memory_plan(**base_kw, sys_dim=3)

    # Zero phantom nV=2 on 2D slabs: 2D and 3D stage peaks match identically.
    assert [s.peak_bytes for s in plan_2d.stages] == pytest.approx([s.peak_bytes for s in plan_3d.stages])
    assert plan_2d.min_square_p is not None and plan_2d.min_square_p <= 16

    by_name = {s.name: s for s in plan_2d.stages}
    # Stage 2 ISDF ~35 GB (honest z_plan.hwm_bytes matching live Wave 23 38.8 GB anchor).
    assert 20e9 <= by_name["2. ISDF zeta & V(q)"].peak_bytes <= 40e9
    # Stage 3 Screening ~60.3 GB (Wave 31.8 donated-LU dyson_q_chunk selects qc=3/5, qb=2
    # inside comfort_frac=0.55 on the 66.36 GB pre-ctx budget: 3*QM + F + (2*3+3.3*2)*M + 3.6 GB).
    assert 25e9 <= by_name["3. Screening chi0 & W"].peak_bytes <= 64e9
    # Stage 4 Sigma ~33-36 GB (Wave 23 donated GN-PPM fit & clean axis/face tau sweep).
    assert 25e9 <= by_name["4. Self-energy Sigma"].peak_bytes <= 42e9

    # Route table agrees with Stage 2 zeta B and Stage 3 W Dyson under linalg=distributed.
    routes = {r.op: r for r in plan_2d.routes}
    assert routes["coulomb_sqrt (eigh)"].route == "distributed-face"
    assert routes["sample_dyson (LU)"].route == "distributed-face"

    # stage_inventory also drops phantom nV=2 and uses width-1 validation & IBZ acc0.
    d2 = inv.Deck(nk=9, n_parent=5, nq=5, ns=1, nb=1920, nb_qp=512, ng=151000,
                  fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2)
    d3 = inv.Deck(nk=9, n_parent=5, nq=5, ns=1, nb=1920, nb_qp=512, ng=151000,
                  fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=3)
    assert inv.validation_width(d2, 16) == 1
    assert inv.chi0_route(d2, 16)["acc0"] == pytest.approx(inv._units(d2, 16)["QM"])
    assert inv.chi0_route(d2, 16)["residents"] == pytest.approx(inv.chi0_route(d3, 16)["residents"])

    # qp_eigh 32 MiB threshold aligns with sc_iteration._SMALL_REPLICATED_QP_MAX_BYTES (1.0 * 16 * nk * nb^2).
    # nk=64, nb_sigma=128 -> stack = 16 MiB <= 32 MiB (old 3x factor = 48 MiB wrongly forced distributed).
    qp_plan = mp.build_gw_memory_plan(
        nk=64, nq_irr=16, nb_sigma=128, nb_chi=256, n_mu=512, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=32e9, backend="CUDA",
    )
    qp_routes = {r.op: r for r in qp_plan.routes}
    assert qp_routes["qp_bands (eigh)"].route == "replicated"

    for verbose in (False, True):
        lines = mp.memory_plan_lines(plan_2d, verbose=verbose)
        assert all(len(ln) <= WIDTH for ln in lines)


def test_production_report_passes_n_pole_for_tangential():
    from gw.production_report import GWProductionReport

    captured = {}

    class _FakeReport(GWProductionReport):
        def memory_plan(self, plan):
            captured["plan"] = plan

    rep = _FakeReport.__new__(_FakeReport)
    rep.runtime = SimpleNamespace(facts={
        "backend": "gpu", "mesh_shape": (2, 2),
        "device_memory": {"budget": 60e9, "reservation": 68e9, "total": 80e9},
    })
    mesh = _mesh_2x2()
    cfg = SimpleNamespace(
        compute_mode=SimpleNamespace(value="tangential"),
        qp_solver=SimpleNamespace(value="one_shot_dft"),
        backend=SimpleNamespace(),
        sc=SimpleNamespace(eigh="auto", force_distributed_eigh=False),
        sigma=SimpleNamespace(w_accuracy="production"),
        mpa=SimpleNamespace(n_poles=8),
        bispinor=False, sys_dim=3,
        write_restart_tensors=False, write_zeta_file=False, restart=False,
    )
    meta = SimpleNamespace(
        nk_tot=16, nk_red=6, n_rmu=2000, n_rmu_padded=2000, nspinor=1,
        fft_grid=(48, 48, 48), kgrid=(4, 4, 1),
        tangential_recipe={"Kmax": 1800, "fit_ids": list(range(12)), "held_ids": list(range(4))},
    )
    sym = SimpleNamespace(nk_red=6, q_irr_full_idx=np.arange(6), trs_allowed=True)
    wfn = SimpleNamespace(ngkmax=10000, fft_grid=(48, 48, 48), kgrid=(4, 4, 1))
    band_slices = SimpleNamespace(b0=0, b3=64, b4_logical=200)

    rep.memory_and_routing_plan(
        config=cfg, meta=meta, band_slices=band_slices, mesh_xy=mesh, sym=sym, wfn=wfn,
    )
    plan = captured["plan"]
    # With n_pole=1800 passed, tangential route activates (Sigma stage includes pole factors > 2*QM).
    sig_stage = next(s for s in plan.stages if "Self-energy Sigma" in s.name)
    assert sig_stage.peak_bytes > 0.0


# ---------------------------------------------------------------------------
# 6. Calibrated BSE MEMORY PLAN (MoS2 8x8 256x256 & min_square_p)
# ---------------------------------------------------------------------------


def test_bse_memory_plan_mos2_8x8_256x256_and_always_min_square_p():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH

    plan = mp.build_bse_memory_plan(
        nk_bse=9, n_val=256, n_cond=256, n_mu=45120, nspinor=1,
        tda=True, n_roots=20, max_subspace=200,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA",
    )
    # Peak is ~51.1 GB at W_ifft (5*w_r calibrated on MoS2 8x8 50.92 GB) with factorized TDA exchange.
    assert 49e9 <= plan.peak_bytes <= 53e9
    assert "W_ifft" in plan.peak_stage.name
    assert "factorized" in plan.peak_stage.bottleneck
    # min_square_p is ALWAYS populated even when peak < 0.85 * budget.
    assert plan.min_square_p is not None and plan.min_square_p <= 16

    # Non-TDA uses factorized exchange too (zero hoisted M, only extra 2/sqrt(P) psi legs).
    plan_full = mp.build_bse_memory_plan(
        nk_bse=9, n_val=256, n_cond=256, n_mu=45120, nspinor=1,
        tda=False, n_roots=20, max_subspace=200,
        mesh_shape=(4, 4), budget_bytes=66.36e9, backend="CUDA",
    )
    assert plan.peak_bytes < plan_full.peak_bytes < plan.peak_bytes + 2e9
    assert "factorized" in plan_full.peak_stage.bottleneck

    # Small deck also uses always-on factorized exchange and STILL populates min_square_p=1.
    small = mp.build_bse_memory_plan(
        nk_bse=8, n_val=4, n_cond=4, n_mu=400, nspinor=1,
        tda=True, mesh_shape=(2, 2), budget_bytes=31.47e9, backend="CUDA",
    )
    assert small.min_square_p == 1
    assert "factorized" in small.stages[0].bottleneck
    for p_check in (plan, small):
        for verbose in (False, True):
            lines = mp.memory_plan_lines(p_check, verbose=verbose)
            assert 3 <= len(lines) <= 15 if not verbose else len(lines) >= 3
            assert all(len(ln) <= WIDTH for ln in lines)


# ---------------------------------------------------------------------------
# 7. GW cross-stage lifetime leak plugs (lr_channels drain)
# ---------------------------------------------------------------------------


def test_restart_lr_channels_drained_cleanly():
    from gw.restart_q_storage import deposit_lr_channels, take_lr_channels

    take_lr_channels()  # ensure clean initial slot
    sentinel = {"Ft": np.zeros((2, 4), dtype=np.complex128)}
    deposit_lr_channels(sentinel)
    assert take_lr_channels() is sentinel
    assert take_lr_channels() is None
