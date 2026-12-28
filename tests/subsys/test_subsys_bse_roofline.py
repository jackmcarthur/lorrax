"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_bse_roofline.py``.

Covers: test_subsys_bse_roofline.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_bse_roofline.py
# ==========================================================================
import ast
import gc
import importlib
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tests import _wave_fixtures as wf
from tests._wave_fixtures import _cpu_disable_bands_gemm_ffi, mesh2x2  # noqa: F401

jax.config.update("jax_enable_x64", True)
REPO = pathlib.Path(__file__).resolve().parents[2]


def _bse_fixture(seed: int, *, ns: int = 1, kgrid=(2, 2, 1), nc: int = 4, nv: int = 4, mu: int = 8):
    rng = np.random.default_rng(seed)
    nk = int(np.prod(kgrid))
    pc = wf.cgrand(rng, nk, nc, ns, mu) * 0.25
    pv = wf.cgrand(rng, nk, nv, ns, mu) * 0.25
    ec = np.tile(np.linspace(0.6, 1.8, nc), (nk, 1)) + 0.03 * rng.random((nk, nc))
    ev = np.tile(np.linspace(-1.2, -0.3, nv), (nk, 1)) - 0.03 * rng.random((nk, nv))
    Vr = wf.cgrand(rng, mu, mu) * 0.1
    V0 = 0.5 * (Vr + Vr.conj().T)
    V_full = wf.cgrand(rng, mu, mu, *kgrid) * 0.1
    V_full[:, :, 0, 0, 0] = V0
    Wr = wf.cgrand(rng, mu, mu, *kgrid) * 0.08
    W_R = np.empty_like(Wr)
    for ix in range(kgrid[0]):
        for iy in range(kgrid[1]):
            for iz in range(kgrid[2]):
                W_R[:, :, ix, iy, iz] = 0.5 * (Wr[:, :, ix, iy, iz] + Wr[:, :, (-ix) % kgrid[0], (-iy) % kgrid[1], (-iz) % kgrid[2]].conj().T)
    M = np.einsum("kcsm,kvsm->kcvm", pc.conj(), pv)
    return dict(nk=nk, kgrid=kgrid, nc=nc, nv=nv, ns=ns, mu=mu, psi_c=pc, psi_v=pv, eps_c=ec, eps_v=ev, V_q0=V0, V_q_full=V_full, W_R=W_R, M=M)


def _place_bse(f: dict, mesh: Mesh) -> dict:
    return dict(
        nkx=f["kgrid"][0], nky=f["kgrid"][1], nkz=f["kgrid"][2],
        n_cond=f["nc"], n_val=f["nv"], n_cond_pad=f["nc"], n_val_pad=f["nv"],
        psi_c_X=wf.put(f["psi_c"], mesh, P(None, None, None, "x")),
        psi_c_Y=wf.put(f["psi_c"], mesh, P(None, None, None, "y")),
        psi_v_X=wf.put(f["psi_v"], mesh, P(None, None, None, "x")),
        psi_v_Y=wf.put(f["psi_v"], mesh, P(None, None, None, "y")),
        psi_c_Y_cX=wf.put(f["psi_c"], mesh, P(None, "x", None, "y")),
        psi_v_X_vY=wf.put(f["psi_v"], mesh, P(None, "y", None, "x")),
        eps_c=wf.put_rep(f["eps_c"], mesh), eps_v=wf.put_rep(f["eps_v"], mesh),
        W_R=wf.put(f["W_R"], mesh, P("x", "y", None, None, None)),
        V_q0=wf.put(f["V_q0"], mesh, P("x", "y")),
        V_q_full=wf.put(f["V_q_full"], mesh, P("x", "y", None, None, None)),
    )


def _w_ref_A(X, pc, pv, W_R, kgrid):
    nk, _, ns, mu = pc.shape
    T = np.einsum("kctM,kvsN,bcvk->bMNtsk", pc, pv.conj(), X).reshape(X.shape[0], mu, mu, ns, ns, *kgrid)
    U = np.fft.fftn(np.fft.ifftn(T, axes=(5, 6, 7), norm="ortho") * W_R[None, :, :, None, None], axes=(5, 6, 7), norm="ortho").reshape(X.shape[0], mu, mu, ns, ns, nk)
    return np.einsum("kctM,kvsN,bMNtsk->bcvk", pc.conj(), pv, U) / np.sqrt(nk)


def _w_ref_B(Xb, pc, pv, W_R, kgrid):
    nk, _, ns, mu = pc.shape
    T = np.einsum("kvtM,kcsN,bcvk->bMNtsk", pv, pc.conj(), Xb).reshape(Xb.shape[0], mu, mu, ns, ns, *kgrid)
    U = np.fft.fftn(np.fft.ifftn(T, axes=(5, 6, 7), norm="ortho") * W_R[None, :, :, None, None], axes=(5, 6, 7), norm="ortho").reshape(Xb.shape[0], mu, mu, ns, ns, nk)
    return np.einsum("kctM,kvsN,bMNtsk->bcvk", pc.conj(), pv, U) / np.sqrt(nk)


# ---------------------------------------------------------------------------
# 1. bse_stack_matvec: Exchange, Occ, Real W_R, Sharded D_head, Haydock, Applier
# ---------------------------------------------------------------------------

def test_bse_stack_matvec_exchange_occ_real_wr_d_head_haydock_and_applier(mesh2x2, monkeypatch):
    from bse import bse_davidson_helpers as H, bse_stack_matvec as B
    from bse.absorption_common import build_dipole_vector_bse, exciton_dipole_projections, exciton_dipoles_distributed
    from bse.absorption_haydock import _haydock_program_cached, haydock_program
    from bse.bse_preconditioner import exchange_spin_weight
    from bse.bse_ring_comm import make_bse_shardings
    from common.fft_helpers import make_local_kconv_klead_outer
    from distrib_la import active_subspace as AS
    from ffi import fft as F
    from runtime import tiles

    sh = make_bse_shardings(mesh2x2)
    rng = np.random.default_rng(7001)

    # 1. Factored exchange + occupations parity (ns=1 & ns=2, RPA, BSE, pair)
    for ns in (1, 2):
        f = _bse_fixture(101 + ns, ns=ns)
        d = _place_bse(f, mesh2x2)
        X_np = wf.cgrand(rng, 3, f["nc"], f["nv"], f["nk"])
        X_dev = wf.put(X_np, mesh2x2, sh.X.spec)
        w_np = rng.uniform(0.4, 1.0, (f["nc"], f["nv"], f["nk"]))
        w_dev = wf.put(w_np, mesh2x2, P("x", "y", None))
        wx = exchange_spin_weight(ns, "singlet")
        de = f["eps_c"].T[None, :, None, :] - f["eps_v"].T[None, None, :, :]
        def _ref_V(x, xb=None, s=None):
            S = np.einsum("kcvN,bcvk->bN", f["M"].conj(), x) + (0.0 if xb is None else s[:, None] * np.einsum("kcvN,bcvk->bN", f["M"], xb))
            return np.einsum("kcvM,bM->bcvk", f["M"], (S * (wx / np.sqrt(f["nk"]))) @ f["V_q0"].T) / np.sqrt(f["nk"])
        ops_tda = (d["psi_c_X"], d["psi_v_Y"], d["psi_c_Y_cX"], d["psi_v_X_vY"], d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"])
        ops_pair = (d["psi_c_X"], d["psi_c_Y"], d["psi_v_X"], d["psi_v_Y"], d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"])
        with F.xla_reference():
            np.testing.assert_allclose(wf.gather(B.build_bse_stack_matvec(mesh2x2, *f["kgrid"], kernel="rpa")(X_dev, *ops_tda)), de * X_np + _ref_V(X_np), atol=1e-12, rtol=1e-12)
            Xw = w_np[None] * X_np
            np.testing.assert_allclose(wf.gather(B.build_bse_stack_matvec(mesh2x2, *f["kgrid"], kernel="bse", occupations=True)(X_dev, *ops_tda, w_dev)), de * X_np + w_np[None] * (_ref_V(Xw) - _w_ref_A(Xw, f["psi_c"], f["psi_v"], f["W_R"], f["kgrid"])), atol=1e-12, rtol=1e-12)
            s_np = np.array([1.0, -1.0, 1.0], np.complex128)
            np.testing.assert_allclose(wf.gather(B.build_bse_stack_pair_matvec(mesh2x2, *f["kgrid"], kernel="bse", occupations=True)(X_dev, wf.put_rep(s_np, mesh2x2), *ops_pair, w_dev)), de * X_np + w_np[None] * (_ref_V(Xw, Xw.conj(), s_np) - (_w_ref_A(Xw, f["psi_c"], f["psi_v"], f["W_R"], f["kgrid"]) + s_np[:, None, None, None] * _w_ref_B(Xw.conj(), f["psi_c"], f["psi_v"], f["W_R"], f["kgrid"]))), atol=1e-12, rtol=1e-12)

    # 2. Real float64 W_R auto-detection + inverted multi-block parity across fused/outer/xla routes
    kg = (3, 2, 1); nk, nc, nv, ns, mu = 6, 4, 2, 2, 24
    pc, pv, X3 = wf.cgrand(rng, nk, nc, ns, mu), wf.cgrand(rng, nk, nv, ns, mu), wf.cgrand(rng, 3, nc, nv, nk)
    W_real = rng.standard_normal((mu, mu) + kg) * 0.25
    W_c = W_real + 1j * (1e-15 * rng.standard_normal(W_real.shape))
    W_c_dev = wf.put(W_c, mesh2x2, P("x", "y", None, None, None))
    assert B.maybe_real_w_r(W_c_dev, mesh2x2).dtype == jnp.float64
    assert B.maybe_real_w_r(wf.put(W_real + 0.2j * W_real, mesh2x2, P("x", "y", None, None, None)), mesh2x2).dtype == jnp.complex128
    ec_z, ev_z, v_z = wf.put_rep(np.zeros((nk, nc)), mesh2x2), wf.put_rep(np.zeros((nk, nv)), mesh2x2), wf.put(np.zeros((mu, mu), np.complex128), mesh2x2, P("x", "y"))
    ops_w_tda = (wf.put(pc, mesh2x2, P(None, None, None, "x")), wf.put(pv, mesh2x2, P(None, None, None, "y")), wf.put(pc, mesh2x2, P(None, "x", None, "y")), wf.put(pv, mesh2x2, P(None, "y", None, "x")), ec_z, ev_z, W_c_dev, v_z)
    ops_w_pair = (wf.put(pc, mesh2x2, P(None, None, None, "x")), wf.put(pc, mesh2x2, P(None, None, None, "y")), wf.put(pv, mesh2x2, P(None, None, None, "x")), wf.put(pv, mesh2x2, P(None, None, None, "y")), ec_z, ev_z, W_c_dev, v_z)
    X3_d = wf.put(X3, mesh2x2, P(None, "x", "y", None))
    ref_tda = -_w_ref_A(X3, pc, pv, W_c, kg)
    forced = lambda *a, **k: "forced"
    outer_stub = lambda m, k_: (lambda _r, _c=make_local_kconv_klead_outer(m, k_, norm="ortho"): _c)
    for route, rpatch, tpatch, mpatch in (
        ("fused", {"_make_outer_router": outer_stub}, {}, {"_HANDLER_ELEMENTS": 800}),
        ("xla", {"klead_outer_refusal": forced}, {"TILE_BYTES": 16 * nk * 5 * 64}, {}),
    ):
        with F.xla_reference(), wf.patched(B, **rpatch, **mpatch), wf.patched(tiles, **tpatch):
            mv = B.build_bse_stack_matvec(mesh2x2, *kg, kernel="bse")
            assert wf.rel_err(wf.gather(mv(X3_d, *ops_w_tda)), ref_tda) <= 1e-13
            if route == "fused":
                W_f64 = wf.put(W_real, mesh2x2, P("x", "y", None, None, None))
                s_np = np.array([1.0, -1.0, 1.0], np.complex128)
                gp = B.build_bse_stack_pair_matvec(mesh2x2, *kg, kernel="bse")(X3_d, wf.put_rep(s_np, mesh2x2), *(ops_w_pair[:6] + (W_f64,) + ops_w_pair[7:]))
                assert wf.rel_err(wf.gather(gp), -(_w_ref_A(X3, pc, pv, W_real, kg) + s_np[:, None, None, None] * _w_ref_B(X3.conj(), pc, pv, W_real, kg))) <= 1e-13

    # 3. Sharded D_head parity & HLO + w_r_static_real zero-sync + CUDA active_devsize
    f4 = _bse_fixture(7020, ns=2, kgrid=(2, 2, 1), nc=4, nv=4, mu=8)
    d4 = _place_bse(f4, mesh2x2)
    X4 = wf.cgrand(rng, 3, 4, 4, 4); D_h = wf.cgrand(rng, 4, 4, 4, 3) * 0.1
    Mh = rng.standard_normal((3, 3)); Mh = Mh @ Mh.T + 0.3 * np.eye(3)
    ops4 = (d4["psi_c_X"], d4["psi_v_Y"], d4["psi_c_Y_cX"], d4["psi_v_X_vY"], wf.put_rep(np.zeros((4, 4)), mesh2x2), wf.put_rep(np.zeros((4, 4)), mesh2x2), d4["W_R"], wf.put(np.zeros((8, 8), np.complex128), mesh2x2, P("x", "y")))
    D_sh, D_rep, M_dev, X4_d = wf.put(D_h, mesh2x2, P(None, "x", "y", None)), wf.put_rep(D_h, mesh2x2), wf.put_rep(Mh, mesh2x2), wf.put(X4, mesh2x2, P(None, "x", "y", None))
    wx2 = exchange_spin_weight(2, "singlet")
    ref_h = np.einsum("kcva,ba->bcvk", D_h, (np.einsum("kcva,bcvk->ba", D_h.conj(), X4) * (wx2 / 2.0)) @ Mh.T) / 2.0
    with F.xla_reference():
        rpa_h = B.build_bse_stack_matvec(mesh2x2, 2, 2, 1, kernel="rpa", head_tensor=True)
        assert wf.rel_err(wf.gather(rpa_h(X4_d, *ops4, D_sh, M_dev)), ref_h) <= 1e-13
        assert wf.rel_err(wf.gather(rpa_h(X4_d, *ops4, D_rep, M_dev)), ref_h) <= 1e-13
        hlo_h = rpa_h.lower(X4_d, *ops4, D_sh, M_dev).compile().as_text()
        entry_ln = next(ln for ln in hlo_h.splitlines() if "ENTRY " in ln)
        assert "[4,2,2,3]" in entry_ln and "[4,4,4,3]" not in entry_ln and "all-reduce(" in hlo_h and "c128[3,3]" in hlo_h
    W_rt = rng.standard_normal((4, 4, 2, 2, 2))
    W_qt = wf.put(np.fft.fftn(W_rt, axes=(2, 3, 4), norm="ortho").astype(np.complex128), mesh2x2, P("x", "y", None, None, None))
    with wf.patched(B, maybe_real_w_r=lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected sync"))), F.xla_reference():
        wr_fast = H.payload_w_r({"W_q": W_qt, "W_R": None, "w_r_static_real": True, "nkx": 2, "nky": 2, "nkz": 2}, mesh2x2, sh, include_W=True)
    assert wr_fast.dtype == jnp.float64 and wf.rel_err(wf.gather(wr_fast), W_rt) <= 1e-13
    assert AS.NATIVE_HANDLERS["CUDA"] == "devsize" and AS.NATIVE_HANDLERS["ROCM"] == "devsize"
    with wf.patched(AS, probe_target=lambda t, k: SimpleNamespace(ok=True, reason="")):
        assert AS.native_fields(SimpleNamespace(key="CUDA", vendor="nvidia"))["handlers"] == "devsize"

    # 4. Haydock LRU cache + single-trial zero-scan fast path + dipole micro-JITs + _BseApplier weakref
    _haydock_program_cached.cache_clear()
    with F.xla_reference():
        p1 = haydock_program(mesh2x2, (2, 1, 1), n_iter=10, exchange_channel="singlet")
        assert p1 is haydock_program(mesh2x2, (2, 1, 1), n_iter=10, exchange_channel="singlet")
        assert p1 is not haydock_program(mesh2x2, (2, 1, 1), n_iter=10, exchange_channel="triplet")
        f1 = _bse_fixture(314, ns=1, kgrid=(2, 1, 1), nc=4, nv=4, mu=4)
        d1 = _place_bse(f1, mesh2x2)
        mv1 = B.build_bse_stack_matvec(mesh2x2, 2, 1, 1)
        jpr = jax.make_jaxpr(mv1)(wf.put(wf.cgrand(rng, 1, 4, 4, 2), mesh2x2, sh.X.spec), d1["psi_c_X"], d1["psi_v_Y"], d1["psi_c_Y_cX"], d1["psi_v_X_vY"], d1["eps_c"], d1["eps_v"], d1["W_R"], d1["V_q0"])
        assert not any(eq.primitive.name == "scan" for eq in jpr.jaxpr.eqns)
    da = wf.cgrand(rng, 3, 8, 4, 4); da_d = wf.put(da, mesh2x2, P(None, None, "x", "y"))
    db0 = build_dipole_vector_bse(da_d, n_cond_pad=4, n_val_pad=4)
    np.testing.assert_allclose(wf.gather(db0), da.transpose(0, 2, 3, 1), atol=1e-14)
    assert build_dipole_vector_bse(da_d, n_cond_pad=6, n_val_pad=6).shape == (3, 6, 6, 8)
    A_e = wf.cgrand(rng, 5, 1, 4, 4, 8); XY_e = wf.cgrand(rng, 4, 2, 4, 4, 8)
    np.testing.assert_allclose(exciton_dipoles_distributed(wf.put(A_e, mesh2x2, P(None, None, "x", "y", None)), db0, n_states=3), exciton_dipole_projections(A_e[:3, 0], wf.gather(db0)), atol=1e-13)
    np.testing.assert_allclose(exciton_dipoles_distributed(wf.put(XY_e, mesh2x2, P(None, None, "x", "y", None)), db0, n_states=4), exciton_dipole_projections(XY_e[:, 0], wf.gather(db0), Y=XY_e[:, 1]), atol=1e-13)
    ap = B._BseApplier(lambda w: w, mesh2x2, w_arg_idx=0)
    w_rc = wf.put(np.ones((4, 4, 2, 2, 2), np.complex128), mesh2x2, P("x", "y", None, None, None))
    with wf.patched(B, _agreed_w_room_limit=lambda _b: 1 << 20):
        o1 = ap(w_rc); assert o1.dtype == jnp.float64 and ap(w_rc) is o1
        del w_rc, o1; gc.collect(); assert ap._cached_w_eff is None
        w_cp = wf.put(np.ones((4, 4, 2, 2, 2), np.complex128) * (1 + 0.5j), mesh2x2, P("x", "y", None, None, None))
        assert ap(w_cp) is w_cp and ap(w_cp) is w_cp
    # Room-exhausted guard: skips allocating a second float64 copy when agreed room is 0.
    ap0 = B._BseApplier(lambda w: w, mesh2x2, w_arg_idx=0)
    w_rc0 = wf.put(np.ones((4, 4, 2, 2, 2), np.complex128), mesh2x2, P("x", "y", None, None, None))
    with wf.patched(B, _agreed_w_room_limit=lambda _b: 0):
        assert ap0(w_rc0) is w_rc0


# ---------------------------------------------------------------------------
# 2. bse_ring_comm + bse_w_exact: Physical RPA, Snapshot, Unified Outer, Finite-q
# ---------------------------------------------------------------------------

def test_bse_ring_comm_physical_rpa_snapshot_unified_outer_and_finite_q(mesh2x2):
    from bse import bse_stack_matvec as B, bse_w_exact as WE
    from bse.bse_gmres import ladder_matvec_operands
    from bse.bse_preconditioner import exchange_spin_weight
    from bse.bse_ring_comm import build_bse_ring_matvec_full, build_density_snapshot_operator, make_bse_shardings
    from common.fft_helpers import make_local_kconv_klead_outer
    from ffi import fft as F
    from runtime import tiles

    sh = make_bse_shardings(mesh2x2)
    f = _bse_fixture(303, ns=2, kgrid=(2, 2, 1), nc=4, nv=4, mu=8)
    d = _place_bse(f, mesh2x2)
    rng = np.random.default_rng(404)
    X_np, Y_np = wf.cgrand(rng, 2, f["nc"], f["nv"], f["nk"]), wf.cgrand(rng, 2, f["nc"], f["nv"], f["nk"])
    XY_dev = wf.put(np.stack([X_np, Y_np], 0), mesh2x2, sh.X_full.spec)
    wx = exchange_spin_weight(2, "singlet")

    # 1. Folded RPA + density snapshot (plain & scatter)
    rpa = build_bse_ring_matvec_full(mesh2x2, *f["kgrid"], include_W=False, screening=True)
    got_rpa = wf.gather(rpa(XY_dev, d["psi_c_X"], d["psi_c_Y"], d["psi_v_X"], d["psi_v_Y"], d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"]))
    de = f["eps_c"].T[None, :, None, :] - f["eps_v"].T[None, None, :, :]
    V_xy = np.einsum("kcvM,bM->bcvk", f["M"], (np.einsum("kcvN,bcvk->bN", f["M"].conj(), X_np + Y_np) * (wx / np.sqrt(f["nk"]))) @ f["V_q0"].T) / np.sqrt(f["nk"])
    np.testing.assert_allclose(got_rpa, np.stack([de * X_np + V_xy, -de * Y_np - V_xy], 0), atol=1e-12)
    D_ref = (np.einsum("kcvN,bcvk->bN", f["M"].conj(), X_np) * (wx / np.sqrt(f["nk"]))) @ f["V_q0"].T
    X_dev = wf.put(X_np, mesh2x2, sh.X.spec)
    np.testing.assert_allclose(wf.gather(build_density_snapshot_operator(mesh2x2, *f["kgrid"], scatter_nu_on_y=False)(X_dev, d["psi_c_Y"], d["psi_v_Y"], d["V_q0"])), D_ref, atol=1e-12)
    np.testing.assert_allclose(wf.gather(build_density_snapshot_operator(mesh2x2, *f["kgrid"], scatter_nu_on_y=True)(X_dev, d["psi_c_Y"], d["psi_v_Y"], d["V_q0"])), D_ref.T, atol=1e-12)

    # 2. Physical-branch finite-q across fused/outer/xla routes on nc!=nv, mu=16
    f2 = _bse_fixture(8041, ns=2, kgrid=(3, 1, 1), nc=4, nv=2, mu=16)
    d2 = _place_bse(f2, mesh2x2)
    dq2 = WE.build_finite_q_data(d2, (1, 0, 0), mesh2x2, physical_branches=True)
    XY2 = wf.put(wf.cgrand(rng, 2, 2, f2["nc"], f2["nv"], f2["nk"]), mesh2x2, sh.X_full.spec)
    ops_w2 = ladder_matvec_operands(dq2, include_W=True)
    forced = lambda *a, **k: "forced"
    outer_stub = lambda m, k_: (lambda _r, _c=make_local_kconv_klead_outer(m, k_, norm="ortho"): _c)
    with patch.dict(os.environ, {"LORRAX_BANDS_GEMM_FFI": "0"}), F.xla_reference():
        ref_u = wf.gather(build_bse_ring_matvec_full(mesh2x2, *f2["kgrid"], low_mem=False, include_W=True, screening=True, physical_branches=True)(XY2, *ops_w2))
        for route, rpatch, tpatch in (
            ("fused", {"_make_outer_router": outer_stub}, {}),
            ("xla", {"klead_outer_refusal": forced}, {"TILE_BYTES": 16 * f2["nk"] * 5 * 16}),
        ):
            with wf.patched(B, **rpatch), wf.patched(tiles, **tpatch):
                got_u = wf.gather(build_bse_ring_matvec_full(mesh2x2, *f2["kgrid"], low_mem=True, include_W=True, screening=True, physical_branches=True)(XY2, *ops_w2))
            assert wf.rel_err(got_u, ref_u) <= 1e-12

    # 3. Fused build_finite_q_data physical + folded across 4 q-points + cache reuse
    WE._finite_q_physical_fn.cache_clear(); WE._finite_q_folded_fn.cache_clear()
    for q in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)):
        dqp = WE.build_finite_q_data(d, q, mesh2x2, physical_branches=True)
        idx_p = WE._roll_k_index((-q[0], -q[1], -q[2]), *f["kgrid"])
        np.testing.assert_allclose(wf.gather(dqp["V_q0"]), f["V_q_full"][:, :, q[0], q[1], q[2]], atol=1e-14)
        assert "M" not in dqp and "M_A" not in dqp
        if q == (0, 0, 0):
            assert dqp["psi_c_X"] is d["psi_c_X"] and dqp["psi_v_A_X"] is d["psi_v_X"]
        np.testing.assert_allclose(wf.gather(dqp["psi_c_X"]), f["psi_c"][idx_p], atol=1e-14)
        np.testing.assert_allclose(wf.gather(dqp["psi_v_A_X"]), f["psi_v"][idx_p], atol=1e-14)
        dqf = WE.build_finite_q_data(d, q, mesh2x2, physical_branches=False)
        idx_f = WE._roll_k_index(q, *f["kgrid"])
        assert "M" not in dqf
        np.testing.assert_allclose(wf.gather(dqf["psi_c_X"]), f["psi_c"][idx_f].conj(), atol=1e-14)
        np.testing.assert_allclose(wf.gather(dqf["psi_v_X"]), f["psi_v"].conj(), atol=1e-14)
    # q=(0,0,0) takes the zero-copy Gamma alias; the 3 shifted q-points hit the cached program (1 miss + 2 hits).
    assert WE._finite_q_physical_fn.cache_info().hits >= 2 and WE._finite_q_folded_fn.cache_info().hits >= 3


# ---------------------------------------------------------------------------
# 3. Davidson, Auto plan_key, Exact Diag, Occupations & Wave 12 Unified Warm-Start
# ---------------------------------------------------------------------------

def test_bse_davidson_two_tier_auto_plan_exact_diag_occ_and_w12_warm_start(mesh2x2, monkeypatch):
    from bse import bse_davidson_helpers as H, bse_preconditioner as BP
    from bse.bse_solve import solve_bse_sharded
    from ffi import fft as F
    with F.xla_reference():
        from bse import exciton_bands as exb
    from solvers.davidson_fixed import CONVERGED, _tail_block_width, plan_davidson

    dav = importlib.import_module("solvers.davidson")
    rng = np.random.default_rng(101)

    # 1. davidson_fixed Ritz restarts + 2-tier active block widths
    assert [_tail_block_width(w) for w in (28, 16, 12, 4, 1)] == [4, 4, 2, 1, 1]
    N_d = 64
    Ad = rng.standard_normal((N_d, N_d)) + 1j * rng.standard_normal((N_d, N_d))
    Hd = 0.02 * (Ad + Ad.conj().T) + np.diag(np.linspace(0.5, 4.0, N_d))
    ref_w = np.linalg.eigvalsh(Hd)
    H_dev, diag_dev = wf.put_rep(Hd, mesh2x2), wf.put(np.real(np.diag(Hd)).reshape(4, 4, 4), mesh2x2, P("x", "y", None))
    X0_d = wf.put(wf.cgrand(rng, 6, 4, 4, 4), mesh2x2, P(None, "x", "y", None))
    vals, vecs = dav.davidson(
        lambda d_, V: (V.reshape(V.shape[0], -1) @ d_[0].T).reshape(V.shape),
        n_eig=6, n_converge=4,
        precond_fn=lambda d_, R, lam, _X: R / jnp.where(jnp.abs(d_[1][None] - lam[:, None, None, None] + 1e-3) < 1e-12, 1e-12, d_[1][None] - lam[:, None, None, None] + 1e-3),
        X0=X0_d, data=(H_dev, diag_dev), m_max=18, max_iter=150, tol=1e-10, lock_converged=True, verbose=False,
    )
    assert dav.LAST_RUN["status"] == CONVERGED and dav.LAST_RUN["restarts"] >= 1
    np.testing.assert_allclose(vals[:4], ref_w[:4], rtol=1e-10, atol=1e-10)
    traced_w = set()
    pl_2t = plan_davidson(lambda h_, X: (traced_w.add(int(X.shape[0])), X @ h_.T)[1], lambda h_, R, e, _X: R / jnp.where(jnp.abs(jnp.real(jnp.diag(h_))[None] - e[:, None]) > 0.1, jnp.real(jnp.diag(h_))[None] - e[:, None], 0.1), n_eig=12, capacity=60, vector_shape=(N_d,), lock_converged=True, n_converge=6)
    v2t, _, i2t = pl_2t.solve(jnp.asarray(Hd), jnp.eye(12, N_d, dtype=jnp.complex128), jnp.float64(1e-10), jnp.int32(80), jnp.int32(20))
    assert int(i2t.status) == CONVERGED and len(traced_w) <= 2 and traced_w <= {12, 2}
    np.testing.assert_allclose(np.asarray(v2t)[:6], ref_w[:6], rtol=1e-10, atol=1e-10)

    # 2. Exact diagonal real vs complex, folded occupation weights, occupation_start_block & Surgical A (<= 0 live)
    f = _bse_fixture(303, ns=2, kgrid=(2, 2, 1), nc=4, nv=4, mu=8)
    d = _place_bse(f, mesh2x2)
    dsh = NamedSharding(mesh2x2, P("x", "y", None))
    W0_d = wf.put(0.5 * (f["W_R"][:, :, 0, 0, 0] + f["W_R"][:, :, 0, 0, 0].conj().T), mesh2x2, P("x", "y"))
    d_r = H.build_bse_exact_diagonal(d["eps_c"], d["eps_v"], d["psi_c_X"], d["psi_v_Y"], W0_d, d["psi_c_Y_cX"], d["psi_v_X_vY"], d["V_q0"], f["nk"], sharding=dsh, memo=False, complex_out=False)
    d_c = H.build_bse_exact_diagonal(d["eps_c"], d["eps_v"], d["psi_c_X"], d["psi_v_Y"], W0_d, d["psi_c_Y_cX"], d["psi_v_X_vY"], d["V_q0"], f["nk"], sharding=dsh, memo=False, complex_out=True)
    np.testing.assert_allclose(wf.gather(d_r), np.real(wf.gather(d_c)), rtol=1e-13, atol=1e-13)
    assert H.bse_diagonal_precond(d["eps_c"], d["eps_v"], sharding=dsh, diag_H=d_r, olsen=True).apply.func is H.bse_diagonal_precond(d["eps_c"], d["eps_v"], sharding=dsh, diag_H=d_r, olsen=True).apply.func
    w_occ = np.full((4, 4, 4), 0.75); w_occ[0, 3, :] = 0.0; w_occ[1, 3, 0] = 0.0
    w_d = wf.put(w_occ, mesh2x2, P("x", "y", None))
    d_fold = H.build_bse_exact_diagonal(d["eps_c"], d["eps_v"], d["psi_c_X"], d["psi_v_Y"], W0_d, d["psi_c_Y_cX"], d["psi_v_X_vY"], d["V_q0"], f["nk"], sharding=dsh, memo=False, occupation_weights=w_d)
    d_ref = H.occupation_diagonal(d_r, d["eps_c"], d["eps_v"], w_d, sharding=dsh)
    np.testing.assert_allclose(wf.gather(d_fold), wf.gather(d_ref), rtol=1e-14, atol=1e-14)
    assert np.all(wf.gather(d_fold)[w_occ == 0.0] == BP.MASKED_PAIR_RY)
    Xo = wf.gather(H.occupation_start_block(f["eps_c"], f["eps_v"], w_occ, n_rows=6, n_cond=4, n_val=4, mesh=mesh2x2, sharding=NamedSharding(mesh2x2, P(None, "x", "y", None))))
    assert np.max(np.abs(Xo[:, w_occ == 0.0])) == 0.0 and np.allclose(Xo.reshape(6, -1) @ Xo.reshape(6, -1).conj().T, np.eye(6), atol=1e-12)
    ec_neg = np.full((2, 4), 1e6); ev_neg = np.full((2, 4), -1e6)
    ev_neg[:, :2] = [[0.10, 0.05], [0.10, 0.05]]; ec_neg[:, :2] = [[0.05, 0.25], [0.10, 0.30]]
    Xn = wf.gather(H.init_bse_subspace(ec_neg, ev_neg, n_eig=3, n_cond=2, n_val=2, n_random=0, mesh=mesh2x2, sharding=NamedSharding(mesh2x2, P(None, "x", "y", None))))
    assert np.isclose(np.abs(Xn[0, 0, 0, 0]), 1.0, atol=1e-14) and {tuple(np.unravel_index(int(np.argmax(np.abs(Xn[r]))), (4, 4, 2))) for r in range(3)} == {(0, 0, 0), (0, 1, 0), (0, 0, 1)}

    # 3. Auto structural plan_key reuse + Wave 12 unified solve_bse_sharded warm-start (replacing _solve_tda_bse_warm!)
    assert not hasattr(exb, "_solve_tda_bse_warm"), "_solve_tda_bse_warm must be retired into solve_bse_sharded"
    m1 = wf.mesh_1x1()
    f1 = _bse_fixture(202, ns=1, kgrid=(2, 1, 1), nc=4, nv=4, mu=4)
    d1 = _place_bse(f1, m1)
    d1["W_q"] = None; d1["W_R"] = None; d1["coupling_legs"] = False; d1["exchange_channel"] = "singlet"
    dav._PLANS.clear(); dav.TRACE_COUNTS.clear()
    with F.xla_reference():
        w1, _, _ = solve_bse_sharded(d1, m1, n_eig=2, include_W=False, davidson_tol_Ry=1e-5, max_iter=30, davidson_margin=2, davidson_precond="bare", davidson_plan_key=None)
        np1, tr1 = len(dav._PLANS), sum(dav.TRACE_COUNTS.values())
        w2, _, _ = solve_bse_sharded(d1, m1, n_eig=2, include_W=False, davidson_tol_Ry=1e-5, max_iter=30, davidson_margin=2, davidson_precond="bare", davidson_plan_key=None)
        assert len(dav._PLANS) == np1 and sum(dav.TRACE_COUNTS.values()) == tr1 and np.allclose(w1, w2, rtol=1e-14)
        w3, _, _ = solve_bse_sharded(d1, m1, n_eig=2, include_W=False, davidson_tol_Ry=1e-5, max_iter=30, davidson_margin=2, davidson_precond="bare", davidson_plan_key=False)
        np.testing.assert_allclose(w1, w3, rtol=1e-14)

        # Unified warm-start: davidson_margin=None, margin_lock_default=10.0, m_max_use_n_solve=True, X0_transform, return_raw_eigenvectors
        dav_calls, real_dav = [], dav.davidson
        monkeypatch.setattr(dav, "davidson", lambda *a, **kw: (dav_calls.append(dict(kw)), real_dav(*a, **kw))[1])
        seen_x0 = []
        evs_w, raw_v, it_w = solve_bse_sharded(
            d1, m1, n_eig=4, include_W=False, davidson_tol_Ry=1e-6, max_iter=60,
            davidson_precond="bare", davidson_margin=None, davidson_margin_lock_default=10.0,
            davidson_m_max_use_n_solve=True, return_raw_eigenvectors=True,
            davidson_plan_key="w12_warm", davidson_n_random_init=2,
            X0_transform=lambda x0, ns_: (seen_x0.append((x0.shape, ns_)), x0)[1],
        )
        assert len(dav_calls) == 1 and dav_calls[0]["n_eig"] == 8 and dav_calls[0]["n_converge"] == 4
        assert dav_calls[0]["m_max"] == min(dav.DEFAULT_M_MAX_FACTOR * 8, 4 * 4 * 2)
        assert dav_calls[0]["margin_lock"] == pytest.approx(10.0)
        assert seen_x0 == [((8, 4, 4, 2), 8)] and raw_v.shape == (8, 4, 4, 2) and np.all(np.isfinite(np.asarray(evs_w)))
        # X0_override warm-starts to convergence in 1 iteration!
        evs_ov, _, it_ov = solve_bse_sharded(
            d1, m1, n_eig=4, include_W=False, davidson_tol_Ry=1e-6, max_iter=60,
            davidson_precond="bare", davidson_margin=None, davidson_margin_lock_default=10.0,
            davidson_m_max_use_n_solve=True, return_raw_eigenvectors=True,
            davidson_plan_key="w12_warm", X0_override=raw_v,
        )
        assert it_ov <= 2 and np.allclose(np.asarray(evs_ov), np.asarray(evs_w), atol=1e-6)
        # _band_solver caps default davidson_margin to min(8, max(4, n_eig))
        cap_d = {}
        monkeypatch.setattr(exb, "build_path_solver_davidson", lambda *a, **kw: (cap_d.update(kw["davidson"]), lambda *x, **y: None)[1])
        for ne, want_m in ((2, 4), (4, 4), (6, 6), (12, 8)):
            exb._band_solver(SimpleNamespace(n_eig=ne, max_iter=None, davidson_tol_mev=0.01, cert_grade="reference", exchange_channel="singlet", full_bse=False, no_plot=True, davidson_precond="exact", davidson_olsen=False, davidson_eps_shift=None, davidson_margin=8, davidson_margin_tol_mev=None, davidson_m_max=None, deck_named=frozenset()), m1, 2, 2, 2, 4, 4, 4, 4, None)
            assert cap_d["davidson_margin"] == want_m
    dav._PLANS.clear()


# ---------------------------------------------------------------------------
# 4. Non-TDA, Structure-Preserving Davidson, Cholesky PD & Surgical B chol_qr
# ---------------------------------------------------------------------------

def test_bse_nontda_sp_davidson_cholesky_pd_bucketing_and_chol_qr(mesh2x2, monkeypatch):
    from bse import bse_nontda as bn
    from distrib_la import batched_chol_qr2, batched_hermitian_subspace_eigh, plan_subspace
    from solvers import bse_sp_davidson as spd
    from tests import bse_full_oracle as orc

    rng = np.random.default_rng(202)
    sh_vec = NamedSharding(mesh2x2, P(None, "x", "y", None))

    # 1. Cholesky-direct PD check skips the upfront extremal eigenproblem & refuses indefinite/marginal,
    #    on the host SciPy route (2N <= _DENSE_CPU_N2_MAX) and on the device route alike
    import scipy.linalg as sla
    eigh_calls, orig_mm, orig_ev = [0], bn._min_max_eigval_jax, sla.eigvalsh
    p_dom = orc.dominant_pencil(n=24)
    for n2_max, owner, name, orig in ((bn._DENSE_CPU_N2_MAX, sla, "eigvalsh", orig_ev), (0, bn, "_min_max_eigval_jax", orig_mm)):
        with monkeypatch.context() as mp:
            mp.setattr(bn, "_DENSE_CPU_N2_MAX", n2_max)
            mp.setattr(owner, name, lambda M, _f=orig, **kw: (eigh_calls.__setitem__(0, eigh_calls[0] + 1), _f(M, **kw))[1])
            eigh_calls[0] = 0
            om_p, _ = bn.solve_nontda_definite_pencil(p_dom["A"], p_dom["B"], 6)
            assert eigh_calls[0] == 0 and np.allclose(om_p, orc.reference_roots(p_dom["A"], p_dom["B"])["omega"][:6], rtol=1e-12)
            eigh_calls[0] = 0
            with pytest.raises(ValueError, match=r"NOT positive definite.*min eig"):
                bn.solve_nontda_definite_pencil(orc.indefinite_pencil(n=24)["A"], orc.indefinite_pencil(n=24)["B"], 6)
            with pytest.raises(ValueError, match=r"NOT positive definite.*min eig"):
                bn.solve_nontda_definite_pencil(orc.near_singular_pencil(n=24, eps=1e-13)["A"], orc.near_singular_pencil(n=24, eps=1e-13)["B"], 6, pd_rtol=1e-10)
            assert eigh_calls[0] == 2

    # 2. Batched complex definite pencil & real product + w_q_reciprocity + _eye_chunk
    As, Bs, Ars, Brs = [], [], [], []
    for _ in range(3):
        a = wf.cgrand(rng, 16, 16) * 0.04; A = 0.5 * (a + a.conj().T) + np.diag(np.linspace(1., 3.5, 16))
        b = wf.cgrand(rng, 16, 16) * 0.02; B = 0.5 * (b + b.T)
        As.append(A); Bs.append(B)
        ar = rng.standard_normal((16, 16)) * 0.04; ar = 0.5 * (ar + ar.T) + np.diag(np.linspace(1., 3.5, 16))
        br = rng.standard_normal((16, 16)) * 0.02; br = 0.5 * (br + br.T)
        Ars.append(ar); Brs.append(br)
    om_b, Z_b = bn.solve_nontda_definite_pencil(np.stack(As), np.stack(Bs), 5)
    for i in range(3):
        assert float(np.max(orc.eigpair_residuals(As[i], Bs[i], om_b[i], Z_b[i, :16], Z_b[i, 16:]))) <= 1e-12
        assert float(np.max(np.abs(orc.sigma_gram(Z_b[i, :16], Z_b[i, 16:]) - np.eye(5)))) <= 1e-12
    om_pr, Z_pr = bn.solve_nontda_product(np.stack(Ars), np.stack(Brs), 5)
    assert wf.rel_err(om_pr, bn.solve_nontda_definite_pencil(np.stack(Ars), np.stack(Brs), 5)[0]) <= 1e-12
    with pytest.raises(ValueError, match=r"\(A-B\) not positive definite"):
        bn.solve_nontda_product(Ars[0], Ars[0] + 0.5 * np.eye(16), 3)
    W_rec = wf.cgrand(rng, 4, 4, 3, 2, 2)
    W_mq = np.roll(np.flip(W_rec, axis=(2, 3, 4)), shift=(1, 1, 1), axis=(2, 3, 4))
    assert abs(bn.w_q_reciprocity(wf.put(W_rec, mesh2x2, P("x", "y", None, None, None))) - float(np.max(np.abs(W_rec - np.conj(W_mq))) / np.max(np.abs(W_rec)))) < 1e-14
    np.testing.assert_array_equal(bn._eye_chunk(5, 7, 24, 2, 3, 4), np.eye(24, dtype=np.complex128).reshape(24, 2, 3, 4)[5:12])

    # 3. sp_davidson: paired Olsen + unpaired + _projected_step(compute_rotation=False) + native real-CGS2 + pow2 bucketing
    p64 = orc.dominant_pencil(n=64); ref64 = orc.reference_roots(p64["A"], p64["B"])
    diag64 = np.real(np.diag(p64["A"]))
    X0_sp = np.zeros((8, 64), np.complex128); X0_sp[np.arange(8), np.argsort(diag64)[:8]] = 1.0
    A64, B64, D64, X064 = wf.put_rep(p64["A"], mesh2x2), wf.put_rep(p64["B"], mesh2x2), wf.put(diag64.reshape(4, 4, 4), mesh2x2, P("x", "y", None)), wf.put(X0_sp.reshape(8, 4, 4, 4), mesh2x2, sh_vec.spec)
    tw_sp = set()
    def _pair_64(d_, X, s):
        tw_sp.add(int(X.shape[0]))
        fl = X.reshape(X.shape[0], -1)
        return (fl @ d_[0].T + s[:, None] * (jnp.conj(fl) @ d_[1].T)).reshape(X.shape)
    div_o = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=True)
    spd._KERNELS.clear()
    om_sp, _, _, inf_sp = spd.sp_davidson(_pair_64, X064, data=(A64, B64, D64), n_converge=4, precondition=lambda d_, RX, RY, om, X, Y: div_o(d_[2], RX, RY, om, X, Y), precondition_vectors=True, tol=1e-8, max_iter=200, verbose=False)
    assert inf_sp["status"] == spd.CONVERGED and tw_sp <= {1, 2, 4, 8, 16} and np.allclose(om_sp[:4], ref64["omega"][:4], rtol=1e-9)
    # Unpaired K + _projected_step(compute_rotation=False) + native real-CGS2
    N48 = 48
    A48 = 0.02 * (wf.cgrand(rng, N48, N48) + wf.cgrand(rng, N48, N48).conj().T); A48 = 0.5 * (A48 + A48.conj().T) + np.diag(np.linspace(0.6, 3.0, N48))
    B48 = 0.01 * wf.cgrand(rng, N48, N48); B48 = 0.5 * (B48 + B48.T)
    ref48, _ = bn.solve_nontda_definite_pencil(A48, B48, 3)
    K48 = wf.put_rep(np.block([[A48, B48], [B48.conj(), A48.conj()]]), mesh2x2)
    D48 = wf.put(np.real(np.diag(A48)).reshape(4, 4, 3), mesh2x2, P("x", "y", None))
    X48 = wf.put(wf.cgrand(rng, 5, 4, 4, 3), mesh2x2, sh_vec.spec)
    div_u = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=False)
    om_u, _, _, inf_u = spd.sp_davidson(lambda d_, Z: (Z.reshape(Z.shape[0], -1) @ d_[0].T).reshape(Z.shape), X48, paired=False, precondition=lambda d_, RX, RY, om: div_u((d_[1], d_[1]), RX, RY, om), data=(K48, D48), n_converge=3, capacity=60, max_iter=200, tol=1e-9, verbose=False)
    assert inf_u["status"] == spd.CONVERGED and np.allclose(np.real(om_u[:3]), ref48, rtol=1e-8)
    Mr = np.real(A48[:12, :12]); Mr = 0.5 * (Mr + Mr.T) + 2.0 * np.eye(12); Sr = rng.standard_normal((12, 12)); Sr = 0.5 * (Sr - Sr.T)
    pf_t, pf_f = spd._projected_step(Mr, Sr, 4, 24, solve_indefinite=False, compute_rotation=True), spd._projected_step(Mr, Sr, 4, 24, solve_indefinite=False, compute_rotation=False)
    assert np.array_equal(pf_t[0], pf_f[0]) and np.all(pf_f[3] == 0.0) and int(pf_f[4][3]) == 0
    # Native real-CGS2 branch parity
    cap, m_c = 16, 6
    Wr = wf.cgrand(rng, m_c, 4, 4, 2)
    Qr, _ = np.linalg.qr(np.concatenate([Wr.real.reshape(m_c, -1), Wr.imag.reshape(m_c, -1)], 1).T)
    Wo = (Qr[:32].T + 1j * Qr[32:].T).reshape(m_c, 4, 4, 2)
    Wp = np.zeros((cap, 4, 4, 2), np.complex128); Wp[:m_c] = Wo; Pb = wf.cgrand(rng, 4, 4, 4, 2)
    Wpd, Pbd = wf.put(Wp, mesh2x2, sh_vec.spec), wf.put(Pb, mesh2x2, sh_vec.spec)
    c_calls = {"g": 0, "sn": 0, "sf": 0}
    class _ML:
        def gram(self, v, p, act): c_calls["g"] += 1; return jnp.where((jnp.arange(cap) < act)[:, None], jnp.conj(v.reshape(cap, -1)) @ p.reshape(p.shape[0], -1).T, 0.0)
        def subtract_projection(self, v, p, c, act, *, next_gram=False):
            pn = (p.reshape(p.shape[0], -1) - jnp.where((jnp.arange(cap) < act)[:, None], c, 0.0).T @ v.reshape(cap, -1)).reshape(p.shape)
            if next_gram: c_calls["sn"] += 1; return pn, jnp.where((jnp.arange(cap) < act)[:, None], jnp.conj(v.reshape(cap, -1)) @ pn.reshape(p.shape[0], -1).T, 0.0)
            c_calls["sf"] += 1; return pn
    mp = SimpleNamespace(local=_ML(), vector_sharding=sh_vec, axes=("x", "y"), constrain=lambda x: jax.lax.with_sharding_constraint(x, sh_vec), _map=lambda fn, i, o: jax.shard_map(fn, mesh=mesh2x2, in_specs=i, out_specs=o, check_vma=False))
    pn_nat = wf.gather(jax.jit(lambda w, p: spd._real_cgs2(mp, w, p, jnp.int32(m_c), real=True))(Wpd, Pbd))
    pn_cpu = wf.gather(jax.jit(lambda w, p: spd._real_cgs2(plan_subspace(capacity=cap, n_eig=4, vector_sharding=sh_vec, max_block_size=4), w, p, jnp.int32(m_c), real=True))(Wpd, Pbd))
    assert c_calls == {"g": 1, "sn": 1, "sf": 1} and wf.rel_err(pn_nat, pn_cpu) <= 1e-13 and np.max(np.abs(np.real(Wo.reshape(m_c, -1).conj() @ pn_nat.reshape(4, -1).T))) <= 1e-14

    # 4. Surgical B: batched_chol_qr2 fallback uses vmap (0 AllGather / 0 while HLO) + batched_hermitian_subspace_eigh
    A_qr = wf.cgrand(rng, 8, 24, 6)
    for b in range(4, 8): A_qr[b, :, 1] = A_qr[b, :, 0] + 1e-11 * A_qr[b, :, 1]
    A_sh = wf.put(A_qr, mesh2x2, P(("x", "y"), None, None))
    Qo, (Qb, Rb) = batched_chol_qr2(A_sh, return_r=False), batched_chol_qr2(A_sh, return_r=True)
    Qbh, Rbh = wf.gather(Qb), wf.gather(Rb)
    for b in range(8):
        np.testing.assert_allclose(Qbh[b].conj().T @ Qbh[b], np.eye(6), atol=1e-12)
        np.testing.assert_allclose(Qbh[b] @ Rbh[b], A_qr[b], rtol=1e-11, atol=1e-11)
    hlo_qr = jax.jit(lambda x: batched_chol_qr2(x, return_r=False)).lower(A_sh).compile().as_text()
    assert "all-gather(" not in hlo_qr and "all-gather-start(" not in hlo_qr and "while(" not in hlo_qr
    H_s = wf.cgrand(rng, 8, 24, 24); H_s = 0.5 * (H_s + np.swapaxes(H_s.conj(), -1, -2))
    es, vs = batched_hermitian_subspace_eigh(wf.put(H_s, mesh2x2, P(("x", "y"), None, None)), 6, oversample=2, max_iter=1)
    for b in range(8):
        np.testing.assert_allclose(wf.gather(es)[b], np.linalg.eigvalsh(H_s[b])[::-1][:6], rtol=1e-10)


# ---------------------------------------------------------------------------
# 5. GMRES, w_omega_chain, w_ladder, head_correction & head_resolvent
# ---------------------------------------------------------------------------

def test_bse_gmres_w_omega_chain_w_ladder_and_head_resolvent(mesh2x2):
    from bse import bse_gmres as BG, bse_loading as BL, head_resolvent as HR, w_ladder as WL, w_omega_chain as WOC
    from bse.bse_ring_comm import build_bse_ring_matvec_full, build_density_snapshot_operator, build_realspace_random_transition_generator, make_bse_shardings
    from bse.bse_w_exact import apply_screening_resolvent_block
    from ffi import fft as F
    from gw import head_correction as HC
    from gw.photon_layout import PhotonBasisLayout, add_photon_q0_low_rank

    assert not hasattr(WL, "refuse_chain_path"), "Wave 12 dead shim refuse_chain_path must be deleted"
    rng = np.random.default_rng(8011)
    sh = make_bse_shardings(mesh2x2)

    # 1. no_w_operand + ensure_W_R donated IFFT cache + GMRES (single, deflated, zero, TDA & full-BSE block)
    assert BL.no_w_operand(mesh2x2).shape == (2, 2, 1, 1, 1)
    W_i = wf.cgrand(rng, 8, 8, 2, 2, 2); sh_w = P("x", "y", None, None, None)
    with F.xla_reference():
        db = {"W_q": wf.put(W_i, mesh2x2, sh_w)}; BG.ensure_W_R(db, True, mesh2x2, consume_W_q=False)
        BG._compiled_donated_w_ifft.cache_clear()
        do1 = {"W_q": wf.put(W_i, mesh2x2, sh_w)}; BG.ensure_W_R(do1, True, mesh2x2, consume_W_q=True)
        do2 = {"W_q": wf.put(W_i, mesh2x2, sh_w)}; BG.ensure_W_R(do2, True, mesh2x2, consume_W_q=True)
        assert BG._compiled_donated_w_ifft.cache_info().hits >= 1 and wf.rel_err(wf.gather(do2["W_R"]), wf.gather(db["W_R"])) <= 1e-13

    nc, nv, nk = 4, 4, 2; N = nc * nv * nk
    A = wf.cgrand(rng, N, N) * 0.05; u = wf.cgrand(rng, N)
    H = 0.5 * (A + A.conj().T) + np.diag(np.linspace(1., 4., N)) + 12.0 * np.outer(u, u.conj())
    z = 0.45 + 0.3j; Hd, dd = wf.put_rep(H, mesh2x2), wf.put(np.diag(H).reshape(nc, nv, nk), mesh2x2, P("x", "y", None))
    mv_tda = lambda x, ho: (x.reshape(x.shape[0], -1) @ ho.T).reshape(x.shape)
    b1 = wf.cgrand(rng, 1, nc, nv, nk); b1d = wf.put(b1, mesh2x2, P(None, "x", "y", None))
    defl, _ = BG.harvest_spectral_deflation(mv_tda, dd, z, (Hd,), b1d, n_arnoldi=6, rank=2)
    x1, k1 = jax.jit(lambda b_, d_, z_, ops_, df: BG._gmres_solve_core(mv_tda, b_, d_, z_, ops_, 48, 1e-12, deflation=df))(b1d, dd, np.complex128(z), (Hd,), defl)
    assert wf.rel_err(wf.gather(x1), np.linalg.solve(z * np.eye(N) - H, b1.reshape(N)).reshape(b1.shape)) <= 1e-11 and int(wf.gather(k1)) < 48
    x0, _ = jax.jit(lambda b_, d_, z_, ops_: BG._gmres_solve_core(mv_tda, b_, d_, z_, ops_, 24, 1e-12))(wf.put(np.zeros_like(b1), mesh2x2, P(None, "x", "y", None)), dd, np.complex128(z), (Hd,))
    assert np.all(wf.gather(x0) == 0.0)
    B4 = wf.cgrand(rng, 4, nc, nv, nk); B4[3] = 0.0
    Xb, _ = jax.jit(lambda b_, d_, z_, ops_: BG._gmres_solve_core(mv_tda, b_, d_, z_, ops_, 24, 1e-13, rhs_axis=0))(wf.put(B4, mesh2x2, P(None, "x", "y", None)), dd, np.complex128(z), (Hd,))
    assert wf.rel_err(wf.gather(Xb)[:3], np.linalg.solve(z * np.eye(N) - H, B4.reshape(4, N).T).T.reshape(B4.shape)[:3]) <= 1e-12 and np.max(np.abs(wf.gather(Xb)[3])) <= 1e-14
    Hf = np.block([[H, 0.05 * (A + A.T)], [-0.05 * (A + A.T).conj(), -H.conj()]])
    Bf = wf.cgrand(rng, 2, 3, nc, nv, nk)
    Xf, _ = jax.jit(lambda b_, d_, z_, ops_: BG.gmres_solve_block(lambda x, ho: jnp.moveaxis((ho @ jnp.moveaxis(x, 1, 0).reshape(x.shape[1], 2 * N).T).T.reshape(x.shape[1], 2, nc, nv, nk), 0, 1), b_, d_, z_, ops_, 32, 1e-13, rhs_axis=1))(wf.put(Bf, mesh2x2, P(None, None, "x", "y", None)), wf.put(np.diag(Hf).reshape(2, 1, nc, nv, nk), mesh2x2, P(None, None, "x", "y", None)), np.complex128(z), (wf.put_rep(Hf, mesh2x2),))
    assert wf.rel_err(wf.gather(Xf), np.linalg.solve(z * np.eye(2 * N) - Hf, Bf.transpose(0, 2, 3, 4, 1).reshape(2 * N, 3)).reshape(2, nc, nv, nk, 3).transpose(0, 4, 1, 2, 3)) <= 1e-12

    # 2. w_omega_chain active-prefix CGS2 + zero-while step HLO + exact dense resolvent & eval sweep cache
    fs = _bse_fixture(8002, ns=1, kgrid=(2, 1, 1), nc=2, nv=2, mu=4); ds = _place_bse(fs, mesh2x2)
    rpa_s = build_bse_ring_matvec_full(mesh2x2, *fs["kgrid"], include_W=False, screening=True)
    gen_s = build_realspace_random_transition_generator(mesh2x2, *fs["kgrid"], 2, 2)
    snap_s = build_density_snapshot_operator(mesh2x2, *fs["kgrid"], scatter_nu_on_y=True)
    ch_s = WOC.build_w_omega_chain(ds, rpa_s, gen_s, sh, [0, 2], chain_len=4)
    Vh = wf.gather(ch_s["V_stack"]).reshape(8, -1); assert np.max(np.abs(Vh.conj() @ Vh.T - np.eye(8))) <= 1e-12
    WOC._eval_chain_s_fn.cache_clear()
    (Wg,) = WOC.eval_w_omega_chain(ch_s, ds, snap_s, sh, 0.6 + 0.25j, m_use=4)
    de_s = (fs["eps_c"].T[:, None, :] - fs["eps_v"].T[None, :, :]).reshape(-1); dh_s = np.sqrt(de_s)
    Mf = fs["M"].transpose(1, 2, 0, 3).reshape(-1, 4)
    Sd = np.diag(dh_s) @ (np.diag(de_s) + 2.0 * (2.0 / 2) * (Mf @ fs["V_q0"] @ Mf.conj().T)) @ np.diag(dh_s)
    PhiR, PhiL = np.diag(dh_s) @ (Mf @ fs["V_q0"] / np.sqrt(2)), (2.0 / np.sqrt(2)) * (fs["V_q0"] @ Mf.conj().T) @ np.diag(dh_s)
    assert wf.rel_err(wf.gather(Wg)[:, :2], 2.0 * (PhiL @ np.linalg.solve((0.6 + 0.25j) ** 2 * np.eye(8) - Sd, PhiR[:, [0, 2]]))) <= 1e-11
    for m_u in (1, 2, 3): WOC.eval_w_omega_chain(ch_s, ds, snap_s, sh, 0.6 + 0.25j, m_use=m_u)
    assert WOC._eval_chain_s_fn.cache_info().hits >= 3
    init_c, step_c = WOC._get_chain_step(rpa_s, sh, m=16, p=2, reorth_passes=2, x_shape=(2, 2, 2, 2), x_dtype=jnp.complex128)
    V0c, W0c, Q0c = init_c(wf.put(np.zeros((2, 2, 2, 2), np.complex128), mesh2x2, sh.X.spec))
    Tr0 = wf.put_rep(np.eye(2, dtype=np.complex128), mesh2x2)
    hlo_st = step_c.lower(V0c, W0c, Tr0, Q0c, Tr0, np.int32(3), wf.put(np.ones((1, 2, 2, 2), np.complex128), mesh2x2, sh.X.spec), (ds["psi_c_X"], ds["psi_c_Y"], ds["psi_v_X"], ds["psi_v_Y"], ds["eps_c"], ds["eps_v"], ds["W_R"], ds["V_q0"])).compile().as_text()
    assert "while(" not in hlo_st

    # 3. w_ladder: dyson_close <= 2 ppermutes, traced c0 1 compile & 0 acc all-gather, multi-shift Krylov >= 2x matvec cut
    T_d, V_d = wf.cgrand(rng, 8, 8) * 0.05, wf.cgrand(rng, 8, 8) * 0.2; V_d = 0.5 * (V_d + V_d.conj().T)
    Td, Vd = wf.put(T_d, mesh2x2, P("x", "y")), wf.put(V_d, mesh2x2, P("x", "y"))
    call_dc = WL._dyson_close_program(mesh2x2, SimpleNamespace(batched=lambda a, b: jax.vmap(jnp.linalg.solve)(a, b)), 8)
    exe_dc = call_dc.lower(Td, Vd).compile()
    assert len(re.findall(r"collective-permute(?:-start)?\(", exe_dc.as_text())) <= 2
    assert wf.rel_err(wf.gather(call_dc.finish((Td, Vd), exe_dc(Td, Vd))), V_d @ np.linalg.solve((np.eye(8) - T_d).T, T_d.T).T) <= 1e-12
    WL._ACCUMULATE_CACHE.clear(); acc_c, ref_c = None, np.zeros((16, 16), np.complex128)
    for c0 in range(0, 15, 4):
        nr = min(4, 15 - c0); ti = wf.cgrand(rng, 16, 4)
        if nr < 4: ti[:, nr:] = np.nan
        ref_c[:, c0:c0 + nr] = ti[:, :nr]
        acc_c = WL._accumulate_columns(acc_c, wf.put(ti, mesh2x2, P("x", "y")), c0, nr, 16, mesh2x2)
    assert len(WL._ACCUMULATE_CACHE) == 1 and np.array_equal(wf.gather(acc_c), ref_c)
    assert "c128[8,16]" not in next(iter(WL._ACCUMULATE_CACHE.values())).lower(acc_c, wf.put(np.zeros((16, 4), np.complex128), mesh2x2, P("x", "y")), jnp.int32(0), jnp.int32(4)).compile().as_text()
    fl = _bse_fixture(8052, ns=1, kgrid=(2, 1, 1), nc=4, nv=2, mu=8)
    g0_s = wf.cgrand(rng, 8); fl["V_q0"] = fl["V_q0"] + 25.0 * np.outer(g0_s, g0_s.conj())
    dl = _place_bse(fl, mesh2x2)
    rpa_l = build_bse_ring_matvec_full(mesh2x2, *fl["kgrid"], include_W=False, screening=True)
    gen_l, snap_l = build_realspace_random_transition_generator(mesh2x2, *fl["kgrid"], 4, 2), build_density_snapshot_operator(mesh2x2, *fl["kgrid"], scatter_nu_on_y=True)
    diag_l = BG.build_preconditioner_diagonal_sharded(dl, mesh2x2, include_W=False, use_tda=False)
    G_m = np.zeros((2, 8)); G_m[0, 0] = 1.0; G_m[1, 3] = 1.0; zs = [0.2j, 0.5j, 1.0j, 0.3 + 0.4j, 0.8 + 0.5j, 1.5 + 0.6j]
    op_fn = lambda x: BG.matvec_operands(x, include_W=False)
    ref_ms, s_it = [], 0
    for z_ in zs:
        wt, _, its = apply_screening_resolvent_block(G_m, z_, dl, rpa_l, diag_l, gen_l, snap_l, sh, max_iter=32, tol=1e-12, return_iters=True, operands_fn=op_fn)
        ref_ms.append(wf.gather(wt)); s_it += int(np.sum(its))
    ms_t, ms_r, ms_i = WL.apply_multishift_screening_resolvent_block(G_m, zs, dl, rpa_l, diag_l, gen_l, snap_l, sh, max_iter=32, tol=1e-12, operands_fn=op_fn)
    assert all(wf.rel_err(wf.gather(g), r) <= 1e-11 for g, r in zip(ms_t, ref_ms)) and s_it >= 2 * int(np.sum(ms_i[0]))

    # 4. head_correction (photon fold/3-pass, rank-1 donated, HeadSigmaDiag) & head_resolvent
    Sd_p, Y_p, Wg_p, Z_p, vol = wf.cgrand(rng, 2, 2, 4, 4), wf.cgrand(rng, 2, 4, 8), wf.cgrand(rng, 8, 8), wf.cgrand(rng, 2, 8, 4), 312.5
    YWy, _ = HC.small_head_wing_halves_sharded(wf.put(Y_p, mesh2x2, P(None, None, "x")), wf.put(Wg_p, mesh2x2, P("x", "y")), wf.put(Z_p, mesh2x2, P(None, "y", None)), mesh_xy=mesh2x2)
    Sf_ref = Sd_p + np.einsum("aAm,mn,bnB->abAB", Y_p, Wg_p, Z_p) / vol; Sf_ref = 0.5 * (Sf_ref + np.swapaxes(Sf_ref, 0, 1))
    np.testing.assert_allclose(wf.gather(HC._fold_photon_q0_from_yw(wf.put_rep(Sd_p, mesh2x2), YWy, wf.put(Z_p, mesh2x2, P(None, "y", None)), vol, mesh_xy=mesh2x2)), Sf_ref, rtol=1e-13)
    lay_p = PhotonBasisLayout.from_centroid_extents(2, 2, mesh2x2); Np = lay_p.packed_extent
    lb = [wf.put(wf.cgrand(rng, 4, Np), mesh2x2, P(None, "x")) for _ in range(3)]
    rb = [wf.put(wf.cgrand(rng, 4, Np), mesh2x2, P(None, "y")) for _ in range(3)]
    moms = wf.cgrand(rng, 3, 3, 4, 4)
    W9 = wf.put(np.zeros((1, Np, Np), np.complex128), mesh2x2, P(None, "x", "y")); W3 = wf.put(np.zeros((1, Np, Np), np.complex128), mesh2x2, P(None, "x", "y"))
    for ui in range(3):
        rus = [jax.lax.with_sharding_constraint(jnp.einsum("AB,Bj->Aj", wf.put_rep(moms[ui, vi], mesh2x2), rb[vi]) / vol, NamedSharding(mesh2x2, P(None, "y"))) for vi in range(3)]
        for ruv in rus:
            i9 = HC._photon_q0_factor_orbit(lb[ui], ruv, layout=lay_p, plans=(), mesh_xy=mesh2x2)
            W9 = add_photon_q0_low_rank(W9, lay_p, mesh2x2, left_rows_X=i9[0], right_rows_Y=i9[1])
        i3 = HC._photon_q0_factor_orbit(lb[ui], rus[0] + rus[1] + rus[2], layout=lay_p, plans=(), mesh_xy=mesh2x2)
        W3 = add_photon_q0_low_rank(W3, lay_p, mesh2x2, left_rows_X=i3[0], right_rows_Y=i3[1])
    np.testing.assert_allclose(wf.gather(W3), wf.gather(W9), rtol=1e-13)
    V_h, Wq_h, g0_h = wf.cgrand(rng, 8, 8), wf.cgrand(rng, 8, 8, 2, 2, 1), wf.cgrand(rng, 8)
    Vnd, Wnd = HC.apply_q0_head_rank1_sharded(wf.put(V_h, mesh2x2, P("x", "y")), wf.put(Wq_h, mesh2x2, P("x", "y", None, None, None)), wf.put(g0_h, mesh2x2, P("x")), wf.put(g0_h, mesh2x2, P("y")), 123.4 + 0j, np.array([56.7 + 0j]), vol, donate=True)
    np.testing.assert_allclose(wf.gather(Vnd), V_h + (123.4 / vol) * np.outer(g0_h.conj(), g0_h), rtol=1e-14)
    enk_h = rng.uniform(-1., 1., (3, 4))
    hsd = HC.HeadSigmaDiag.build(omega_grid_ry=np.linspace(-2., 2., 5), enk_ry=enk_h, efermi_ry=0.0, occupations=(enk_h < 0.0).astype(float), poles_ry=np.array([0.8 - 0.1j, 1.5 - 0.2j]), residues_ry=np.array([2.5, -1.2]), cell_volume=vol, nk_tot=3)
    _, dv_h = hsd.on_shell(enk_h + 0.15)
    np.testing.assert_allclose(dv_h, (hsd.on_shell(enk_h + 0.15 + 1e-6)[0] - hsd.on_shell(enk_h + 0.15 - 1e-6)[0]) / 2e-6, rtol=1e-7, atol=1e-9)
    d_hr, b_hr = wf.cgrand(rng, 3, 4, 4, 3), wf.cgrand(rng, 2, 3, 4, 4, 3)
    np.testing.assert_allclose(wf.gather(HR.project_head_response(wf.put(d_hr, mesh2x2, P(None, "x", "y", None)), wf.put(b_hr, mesh2x2, P(None, None, "x", "y", None)), pref=0.25, physical_branches=True)), 0.25 * (np.einsum("icvk,jcvk->ij", d_hr.conj(), b_hr[0]) - np.einsum("icvk,jcvk->ij", d_hr, b_hr[1])), rtol=1e-13)


# ---------------------------------------------------------------------------
# 6. bse_densify, bse_qp_rotation, exchange_path, bsemat_export & vq_interp
# ---------------------------------------------------------------------------

def test_bse_densify_qp_rotation_exchange_path_bsemat_and_vq_hermitize(mesh2x2):
    from bse import bse_densify as BD, bse_qp_rotation as QR, bsemat_export as BE, exchange_path as EP, vq_interp as VQ
    from common.ws_images import pair_ws_images
    from ffi import fft as F
    from runtime import tiles

    assert not hasattr(BD, "_dipole_on_grid_identity"), "Wave 12 dead helper _dipole_on_grid_identity must be deleted"
    rng = np.random.default_rng(7051)

    # 1. bse_densify: ppermute hermitize, _add_rank_lr cache, densify_w_srlr(output='R') == IFFT(output='k'), _split_pad, on-device position & SVD
    V_np = wf.cgrand(rng, 8, 8); V_dev = wf.put(V_np, mesh2x2, P("x", "y"))
    hm = BD._sjit(BD._hermitize_xy_op, NamedSharding(mesh2x2, P("x", "y")), ("mesh_xy",))
    assert "collective-permute" in hm.lower(V_dev, mesh_xy=mesh2x2).compile().as_text() and "all-gather" not in hm.lower(V_dev, mesh_xy=mesh2x2).compile().as_text()
    np.testing.assert_allclose(wf.gather(hm(V_dev, mesh_xy=mesh2x2)), 0.5 * (V_np + V_np.conj().T), atol=1e-14)
    W_np, A_np, Dm_np = wf.cgrand(rng, 8, 8, 2, 2, 1), wf.cgrand(rng, 4, 2, 8), wf.cgrand(rng, 4, 2, 2)
    BD._add_rank_lr_fn.cache_clear()
    W_s = BD._add_rank_lr(wf.put(W_np, mesh2x2, P("x", "y", None, None, None)), wf.put(A_np, mesh2x2, P(None, None, ("x", "y"))), Dm_np, mesh2x2, -1.0)
    assert wf.rel_err(wf.gather(BD._add_rank_lr(W_s, wf.put(A_np, mesh2x2, P(None, None, ("x", "y"))), Dm_np, mesh2x2, +1.0)), W_np) <= 1e-13 and BD._add_rank_lr_fn.cache_info().hits >= 1
    for coarse, fine, dim, gh in (((3, 3, 1), (5, 5, 1), 2, True), ((2, 2, 2), (3, 3, 3), 3, False)):
        n_mu, n_L = 12, (3 if dim == 2 else 1)
        nk_c, nk_f = int(np.prod(coarse)), int(np.prod(fine))
        lat = np.array([[6., 0., 0.], [-3., 5.196, 0.], [0., 0., 20.]]) if dim == 2 else np.array([[0., 5., 5.], [5., 0., 5.], [5., 5., 0.]])
        bvec, pos = 2.0 * np.pi * np.linalg.inv(lat).T, rng.random((n_mu, 3))
        emb = pair_ws_images(coarse, lat, pos, dim)
        Wc = wf.cgrand(rng, n_mu, n_mu, *coarse) * 0.4
        Ac, Dc, Af, Df = wf.cgrand(rng, nk_c, n_L, n_mu) * 0.3, wf.cgrand(rng, nk_c, n_L, n_L) * 0.3, wf.cgrand(rng, nk_f, n_L, n_mu) * 0.3, wf.cgrand(rng, nk_f, n_L, n_L) * 0.3
        g0 = wf.cgrand(rng, n_mu) * 0.5; vol = float(abs(np.linalg.det(lat)))
        gh_r = (wf.put(g0, mesh2x2, P("x")), wf.put(g0, mesh2x2, P("y")), 2.75, vol) if gh else None
        gh_k = (wf.put(g0, mesh2x2, P("x")), wf.put(g0, mesh2x2, P("y")), 2.75, vol, pos, bvec) if gh else None
        spec = P("x", "y", None, None, None)
        with F.xla_reference(), wf.patched(tiles, TILE_BYTES=2 * 16 * nk_f * 6):
            WR_g = BD.densify_w_srlr(wf.put(Wc, mesh2x2, spec), wf.put(Ac, mesh2x2, P(None, None, ("x", "y"))), Dc, wf.put(Af, mesh2x2, P(None, None, ("x", "y"))), Df, mesh_xy=mesh2x2, w_spec=spec, fine_grid=fine, embedding=emb, output="R", gamma_head=gh_r)
            Wk_g = BD.densify_w_srlr(wf.put(Wc, mesh2x2, spec), wf.put(Ac, mesh2x2, P(None, None, ("x", "y"))), Dc, wf.put(Af, mesh2x2, P(None, None, ("x", "y"))), Df, mesh_xy=mesh2x2, w_spec=spec, fine_grid=fine, embedding=emb, output="k", gamma_head=gh_k)
            assert wf.rel_err(wf.gather(WR_g), np.fft.ifftn(wf.gather(Wk_g), axes=(2, 3, 4), norm="ortho")) <= 1e-13
            assert wf.rel_err(wf.gather(BD._w_q0_from_w_r_fn(mesh2x2)(WR_g)), wf.gather(Wk_g)[:, :, 0, 0, 0]) <= 1e-13
    BD.make_w_densifier.cache_clear()
    emb2 = pair_ws_images((2, 2, 1), np.diag([6., 6., 12.]), rng.random((8, 3)), 2)
    assert BD.make_w_densifier(mesh2x2, P("x", "y", None, None, None), (3, 3, 1), output="R", embedding=emb2) is BD.make_w_densifier(mesh2x2, P("x", "y", None, None, None), (3, 3, 1), output="R", embedding=dict(emb2))
    BD._split_pad_kernel.cache_clear()
    sp_k = BD._split_pad_kernel(mesh2x2, 2, 3, 4, 4, 8)
    assert sp_k is BD._split_pad_kernel(mesh2x2, 2, 3, 4, 4, 8)
    pvx, _, pcx, _, ev_p, ec_p = sp_k(wf.put_rep(wf.cgrand(rng, 2, 5, 1, 6), mesh2x2), wf.put_rep(rng.standard_normal((2, 5)), mesh2x2))
    assert pvx.shape == (2, 4, 1, 8) and np.all(wf.gather(ev_p)[:, 2:] == -BD.PAD_EPS_GUARD_RY) and np.all(wf.gather(ec_p)[:, 3:] == BD.PAD_EPS_GUARD_RY)
    f_w = wf.cgrand(rng, 6, 6, 6) * 0.4; f_w = 0.5 * (f_w + f_w.conj().swapaxes(-1, -2)) + np.diag(np.linspace(-2., 2., 6))[None]
    v_w = wf.cgrand(rng, 3, 6, 6, 6) * 0.5; v_w = 0.5 * (v_w + v_w.conj().swapaxes(-1, -2))
    seen_j = [False]
    rd_, ed_, od_, sd_ = BD._position_in_fine_states(v_w, f_w, 3, lambda phi: (seen_j.__setitem__(0, isinstance(phi, jax.Array)), 0.5 * phi + 0.1)[1], rule="mask", gap_ry=0.05, newton_on_device=True)
    rr_, er_, or_, sr_ = BD._position_in_fine_states(v_w, f_w, 3, lambda x: 0.5 * x + 0.1, rule="mask", gap_ry=0.05, newton_on_device=False)
    assert seen_j[0] and wf.rel_err(rd_, rr_) <= 1e-13 and abs(sd_ - sr_) < 1e-13
    g_of = lambda w: 0.5 + 0.5 / (1.0 + np.exp(0.2 * w))
    vw_g, fl_g = BD._velocity_from_weighted(v_w, f_w, g_of, where="t")
    we, ue = np.linalg.eigh(f_w); ginv = np.einsum("qij,qj,qkj->qik", ue, 1.0 / g_of(we), ue.conj())
    assert wf.rel_err(vw_g, np.einsum("qij,aqjk,qkl->aqil", ginv, v_w, ginv)) <= 1e-13 and BD._qp_window_mixing(f_w, 3)[0] >= 0.0
    C_m, U_m = wf.cgrand(rng, 5, 10, 12), wf.cgrand(rng, 5, 12, 4)
    rm = BD._window_row_mask(np.tile(np.linspace(-1., 3., 10), (5, 1)), 2, 4)
    Wm_g, sdev_g, _ = BD._on_grid_state_metrics_jit(jnp.asarray(C_m), jnp.asarray(U_m), jnp.asarray(C_m), jnp.asarray(rm), has_state_c=False)
    Wm_r = np.einsum("nma,nai->nmi", C_m.conj(), U_m)
    assert wf.rel_err(np.asarray(Wm_g), Wm_r) <= 1e-13 and abs(float(sdev_g) - float(np.max(np.abs(np.concatenate([np.linalg.svd(Wm_r[i, rm[i]], compute_uv=False) for i in range(5)]) - 1.0)))) < 1e-13

    # 2. bse_qp_rotation: 2D-sharded star_relation_residuals, _slice_cols_kernel, _source_band_matrices_sharded & qp_window_dipoles cache
    par, anti = np.array([0, 0, 2, 2], np.int64), np.array([False, True, False, True])
    Ub = np.zeros((4, 6, 6), np.complex128)
    for k in (0, 2): Ub[k] = np.linalg.qr(wf.cgrand(rng, 6, 6))[0]
    Ub[1] = np.conj(Ub[0]) + 1e-5 * rng.standard_normal((6, 6)); Ub[3] = np.conj(Ub[2])
    Up = np.zeros((4, 8, 8), np.complex128); Up[:, :6, :6] = Ub
    Ush = wf.put(Up, mesh2x2, P(None, "x", "y"))
    np.testing.assert_allclose(QR.star_relation_residuals(Ush, par, anti, mesh_xy=mesh2x2)[0], QR.star_relation_residuals(Ub, par, anti)[0], rtol=1e-14)
    cols = np.array([1, 3, 5], np.int32)
    np.testing.assert_allclose(wf.gather(QR._slice_cols_kernel(mesh2x2, 8)(Ush, wf.put_rep(cols, mesh2x2)))[:, :6, :], Ub[:, :, cols], rtol=1e-14)
    pv_q, pc_q = wf.cgrand(rng, 4, 3, 2, 8), wf.cgrand(rng, 4, 3, 2, 8)
    Ss, Szs = QR._source_band_matrices_sharded(wf.put(pv_q, mesh2x2, P(None, None, None, "x")), wf.put(pc_q, mesh2x2, P(None, None, None, "x")), mesh_xy=mesh2x2)
    psi_q = np.concatenate([pv_q, pc_q], 1)
    np.testing.assert_allclose(wf.gather(Ss)[:, :6, :6], np.einsum("kmsu,knsu->kmn", psi_q.conj(), psi_q), atol=1e-13)
    np.testing.assert_allclose(wf.gather(Szs)[:, :6, :6], np.einsum("kmsu,s,knsu->kmn", psi_q.conj(), np.array([1., -1.]), psi_q), atol=1e-13)
    um = np.stack([np.linalg.qr(wf.cgrand(rng, 4, 4))[0] for _ in range(2)]); eqp = np.tile(np.linspace(-2., 2.5, 4), (2, 1))
    qp_d = dict(band_range=(0, 4), n_occ=2, n_val=2, n_cond=2, U_val=um[:, :, :2], U_cond=um[:, :, 2:], eps_v=eqp[:, :2], eps_c=eqp[:, 2:])
    vd_q, ded_q = wf.put(wf.cgrand(rng, 3, 2, 4, 4), mesh2x2, P(None, None, "x", "y")), wf.put(eqp[:, :, None] - eqp[:, None, :], mesh2x2, P(None, "x", "y"))
    QR._compiled_qp_dipole_program.cache_clear()
    g1, _ = QR.qp_window_dipoles(vd_q, ded_q, qp_d, mesh_xy=mesh2x2, output_shape=(2, 2))
    g2, _ = QR.qp_window_dipoles(vd_q, ded_q, qp_d, mesh_xy=mesh2x2, output_shape=(2, 2))
    assert QR._compiled_qp_dipole_program.cache_info().hits >= 1 and np.allclose(wf.gather(g1), wf.gather(g2), rtol=1e-14)

    # 3. exchange_path, bsemat_export & vq_interp ppermute hermitize + device frob accum
    V_on = wf.cgrand(rng, 8, 8, 2, 2, 1)
    assert "collective-permute" in EP._hermitize_xy_fn(mesh2x2).lower(V_dev).compile().as_text() and "all-gather" not in EP._hermitize_xy_fn(mesh2x2).lower(V_dev).compile().as_text()
    V_st, M_st, _, nev = EP.exchange_tiles(np.array([[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.]]), route="ongrid", mesh_xy=mesh2x2, V_q0=V_dev, V_ongrid=wf.put(V_on, mesh2x2, P("x", "y", None, None, None)), kgrid_vq=(2, 2, 1), n_rmu=8, n_rmu_pad=8, cert_idx=(1,))
    assert M_st is None and nev == 2 and wf.rel_err(wf.gather(V_st)[0], 0.5 * (V_np + V_np.conj().T)) <= 1e-13
    V_e = wf.cgrand(rng, 8, 8, 5); Ve_d = wf.put(V_e, mesh2x2, P("x", "y", None))
    tk_h = BE._j(mesh2x2, ("x", "y"), BE._take_q_herm_op, ("mesh_xy",))
    assert "collective-permute" in tk_h.lower(Ve_d, 2, mesh_xy=mesh2x2).compile().as_text() and "all-gather" not in tk_h.lower(Ve_d, 2, mesh_xy=mesh2x2).compile().as_text()
    fro = wf.put_rep(np.zeros(4), mesh2x2); fd_op, fx_op = BE._j(mesh2x2, (), BE._frob_accum_direct_op), BE._j(mesh2x2, (), BE._frob_accum_exch_op)
    a4 = [rng.standard_normal((1, 2, 4, 4, 2)) for _ in range(4)]; d4_ = [wf.put(a, mesh2x2, P(None, None, "x", "y", None)) for a in a4]
    fro = fx_op(fd_op(fro, d4_[0], d4_[1], d4_[2]), d4_[3])
    np.testing.assert_allclose(np.asarray(jax.device_get(fro)), [float(np.sum(a ** 2)) for a in a4], rtol=1e-14)
    C_vq = wf.put(wf.cgrand(rng, 4, 8, 8), mesh2x2, P(None, "x", "y")); hvq = VQ._hermitize_face3_fn(mesh2x2)
    assert "collective-permute" in hvq.lower(C_vq).compile().as_text() and "all-gather" not in hvq.lower(C_vq).compile().as_text()
    assert VQ._concat_axis0_fn(NamedSharding(mesh2x2, P(None, "x", "y"))) is VQ._concat_axis0_fn(NamedSharding(mesh2x2, P(None, "x", "y")))


# ---------------------------------------------------------------------------
# 7. Absorption, Vectorized NOEH, bse_io, On-Grid Torus, Unfold & Wave 12 wfn Threading
# ---------------------------------------------------------------------------

def test_bse_absorption_noeh_bse_io_torus_unfold_and_w12_wfn_threading(mesh2x2, tmp_path, monkeypatch):
    from bse import absorption_common as ac, bse_head, bse_io, bse_loading, bse_w_exact as we, bse_window
    from bse.bse_stack_matvec import build_bse_stack_matvec
    from common import collectives
    from common.units import RYD_TO_EV
    from ffi import fft as F
    with F.xla_reference():
        from bse import exciton_bands as exb
    from file_io import commit_state as cs, restart_bundle as rb
    from symmetry_maps import unfold_wavefunction_local
    import wfn_loader

    rng = np.random.default_rng(314)

    # 1. Vectorized transition spectrum + Kramers-Kronig + cached _noeh_block_program + bit-exact _fortran_e16_8_bytes
    d_np = wf.cgrand(rng, 3, 8, 4, 4); de_np = rng.uniform(0.5, 6.0, (8, 4, 4)); de_np[0, 0, 0] = np.inf
    om = np.linspace(0., 8., 128); eta = 0.15
    live = np.isfinite(de_np).reshape(-1); de_f = np.where(live, de_np.reshape(-1), 0.0)
    w_all = np.where(live[None], np.vstack([(np.abs(d_np) ** 2).reshape(3, -1), np.ones((1, de_f.size))]), 0.0)
    for br in ("lorentzian", "gaussian"):
        got_s = wf.gather(ac._transition_spectrum_program(mesh2x2, br)(wf.put(d_np, mesh2x2, P(None, None, "x", "y")), wf.put(de_np, mesh2x2, P(None, "x", "y")), wf.put_rep(om, mesh2x2), jnp.asarray(eta)))
        diff = om[:, None] - de_f[None, :]
        kern = ((eta / np.pi) / (diff * diff + eta * eta)) if br == "lorentzian" else (np.exp(-0.5 * (diff / eta) ** 2) / (eta * np.sqrt(2.0 * np.pi)))
        np.testing.assert_allclose(got_s, kern @ w_all.T, rtol=1e-13, atol=1e-13)
    eps2 = np.exp(-0.5 * ((om - 3.5) / 0.4) ** 2); dw = np.gradient(om)
    ref_kk = np.array([1.0 + (2.0 / np.pi) * np.sum(dw[np.arange(128) != i] * np.where(np.abs(om[np.arange(128) != i] ** 2 - om[i] ** 2) > 1e-12, om[np.arange(128) != i] * eps2[np.arange(128) != i] / np.where(np.abs(om[np.arange(128) != i] ** 2 - om[i] ** 2) > 1e-12, om[np.arange(128) != i] ** 2 - om[i] ** 2, 1.0), 0.0)) for i in range(128)])
    np.testing.assert_allclose(ac.kramers_kronig_eps1(om, eps2), ref_kk, rtol=1e-14)

    edges = np.array([0.0, -0.0, 1.0, -1.0, 0.999999999, 9.99999999e97, 1e-99, -1e-100, 1e-308, 1e99, 1e100, np.nan, np.inf, -np.inf])
    all_v = np.concatenate([edges, rng.uniform(-10., 10., 2000) * (10.0 ** rng.integers(-110, 110, 2000).astype(float))])
    assert [bytes(r).decode("ascii") for r in ac._fortran_e16_8_bytes(all_v)] == [ac.fortran_e(v, 16, 8) for v in all_v]
    ec_n, ev_n = rng.uniform(1., 6., (8, 4)), rng.uniform(-5., -0.1, (8, 4))
    d_n = wf.cgrand(rng, 3, 8, 4, 4); d_n[0, 0, 0, 0] = 0.0; d_n[1, 0, 1, 1] = -0.0 - 1e-102j
    d_nj = wf.put(d_n, mesh2x2, P(None, None, "x", "y"))
    gcalls, orig_g = [], collectives.gather_to_host
    (tmp_path / "noeh").mkdir(exist_ok=True)
    with patch.object(collectives, "gather_to_host", side_effect=lambda x: (gcalls.append(x.shape), orig_g(x))[1]):
        p_noeh = ac.write_bgw_eigenvalues_noeh(tmp_path / "noeh", ec_n, ev_n, d_nj, n_spin=1, n_spinor=2, vol_supercell=250.5)
    assert len(gcalls) == 1 and len(p_noeh) == 3
    assert pathlib.Path(p_noeh[0]).read_text("ascii") == "\n".join(ac.bgw_noeh_lines(ec_n, ev_n, wf.gather(ac.project_dipoles(d_nj, np.eye(3)))[0], n_spin=1, n_spinor=2, vol_supercell=250.5)) + "\n"

    # 2. bse_io PHDF5 write + prestripe + bse_window delegation + pad refusal
    ev_io = wf.put_rep(np.array([0.15, 0.22, 0.31]), mesh2x2); dip_io = wf.put_rep(wf.cgrand(rng, 3, 3), mesh2x2)
    x_io = np.zeros((3, 4, 4, 2), np.complex128); x_io[:, :3, :3, :] = wf.cgrand(rng, 3, 3, 3, 2)
    ps_c, orig_ps = [], cs.prestripe_new_file
    with patch.object(cs, "prestripe_new_file", side_effect=lambda p, **kw: (ps_c.append(kw.get("expected_bytes")), orig_ps(p, **kw))[1]):
        bse_window.write_eigenvectors_stream(str(tmp_path / "ev_tda.h5"), ev_io, wf.put(x_io, mesh2x2, P(None, "x", "y", None)), 3, 3, 2, 1, 1, 3, use_tda=True, dipoles=dip_io, mesh_xy=mesh2x2)
    assert len(ps_c) == 1 and ps_c[0] > 0
    with h5py.File(tmp_path / "ev_tda.h5", "r") as hf:
        A_h = hf["exciton_data/eigenvectors"][()]
        np.testing.assert_array_equal(A_h[0, :, :, :, :, 0, 0] + 1j * A_h[0, :, :, :, :, 0, 1], np.transpose(x_io[:, :3, :3, :], (0, 3, 1, 2))[:, :, :, ::-1])
    xy_io = np.zeros((3, 2, 4, 4, 2), np.complex128); xy_io[:, :, :3, :3, :] = wf.cgrand(rng, 3, 2, 3, 3, 2)
    bse_io.write_eigenvectors_stream(str(tmp_path / "ev_full.h5"), ev_io, wf.put(xy_io, mesh2x2, P(None, None, "x", "y", None)), 3, 3, 2, 1, 1, 3, use_tda=False, mesh_xy=mesh2x2)
    with h5py.File(tmp_path / "ev_full.h5", "r") as hf:
        np.testing.assert_array_equal(hf["exciton_data/eigenvectors"][()], hf["exciton_data/eigenvectors_left"][()])
        np.testing.assert_array_equal(hf["exciton_data/eigenvectors_deexcitation"][()], -hf["exciton_data/eigenvectors_deexcitation_left"][()])
    bad_x = x_io.copy(); bad_x[0, 3, 0, 0] = 1e-3
    with pytest.raises(ValueError, match="non-zero amplitude in discarded pad"):
        bse_io.write_eigenvectors_stream(str(tmp_path / "bad.h5"), ev_io, wf.put(bad_x, mesh2x2, P(None, "x", "y", None)), 3, 3, 2, 1, 1, 3, use_tda=True, mesh_xy=mesh2x2)

    # 3. On-grid Q+k torus bypass + gauge invariance <= 1e-12 eV + mpl prewarm + unfold/read_metadata/0-D commit_state
    Q_on = np.array([[0., 0., 0.], [0.5, 0., 0.], [-0.5 + 1e-10, 0.5, 0.5 - 1e-10]])
    torus = exb._ongrid_q_torus_map(Q_on, 2, 2, 2, tol=1e-8)
    assert torus is not None and torus.shape == (3, 8) and exb._ongrid_q_torus_map(np.vstack([Q_on, [[0.25, 0., 0.]]]), 2, 2, 2) is None
    m1 = wf.mesh_1x1()
    ft = _bse_fixture(123, ns=2, kgrid=(2, 2, 2), nc=2, nv=2, mu=4)
    dt = _place_bse(ft, m1); dt["q0_head_ry"] = 0.0
    cX, cY, ecQ, pf = exb._build_ongrid_q_stacks(dt, torus, m1, full_bse=True)
    assert pf is not None and cX.shape == (3, 8, 2, 2, 4)
    ph_rot = np.exp(1j * rng.uniform(0., 2 * np.pi, (8, 2, 1, 1)))
    dt_r = dict(dt, psi_c_X=wf.put(ft["psi_c"] * ph_rot, m1, P(None, None, None, "x")), psi_c_Y=wf.put(ft["psi_c"] * ph_rot, m1, P(None, None, None, "y")))
    cXr, cYr, ecQr, _ = exb._build_ongrid_q_stacks(dt_r, torus, m1, full_bse=False)
    with F.xla_reference():
        mv_t = build_bse_stack_matvec(m1, 2, 2, 2, kernel="bse", exchange_channel="singlet")
        eye_t = wf.put(np.eye(32, dtype=np.complex128).reshape(32, 2, 2, 8), m1, P(None, "x", "y", None))
        for iq in range(3):
            ev1 = np.linalg.eigvalsh(np.asarray(mv_t(eye_t, cX[iq], dt["psi_v_Y"], wf.put(np.asarray(cY[iq]), m1, P(None, "x", None, "y")), dt["psi_v_X_vY"], ecQ[iq], dt["eps_v"], dt["W_R"], dt["V_q0"])).reshape(32, 32).T) * RYD_TO_EV
            ev2 = np.linalg.eigvalsh(np.asarray(mv_t(eye_t, cXr[iq], dt["psi_v_Y"], wf.put(np.asarray(cYr[iq]), m1, P(None, "x", None, "y")), dt["psi_v_X_vY"], ecQr[iq], dt["eps_v"], dt["W_R"], dt["V_q0"])).reshape(32, 32).T) * RYD_TO_EV
            assert float(np.max(np.abs(ev1 - ev2))) <= 1e-12
    assert "fig.tight_layout()" not in (REPO / "src/bse/exciton_bands.py").read_text("utf-8")
    exb._MPL_STATE.update(thread=None, plt=None, err=None); exb._start_mpl_preimport()
    assert exb._get_pyplot() is not None and exb._MPL_STATE["err"] is None
    # P6: _unfold_face_program cache + single-open read_metadata + 0-D ndarray JSON roundtrip
    rb._unfold_face_program.cache_clear()
    psi_p = wf.cgrand(rng, 2, 3, 2, 4); irr_i, sym_i = np.array([0, 1, 0, 1], np.int32), np.array([0, 0, 1, 1], np.int32)
    ki_p, lp_p, Lt_p = np.array([[0., 0., 0.], [0.5, 0., 0.]]), np.array([[0, 1, 2, 3], [3, 2, 1, 0]], np.int32), np.zeros((2, 4, 3)); Lt_p[1, :, 0] = 1.0
    sa_p = np.broadcast_to(np.eye(2, dtype=np.complex128), (4, 2, 2)).copy()
    uf = rb._unfold_face_program(m1, psi_p.shape, str(psi_p.dtype), 1)
    assert uf is rb._unfold_face_program(m1, psi_p.shape, str(psi_p.dtype), 1)
    np.testing.assert_allclose(np.asarray(uf(wf.put(psi_p, m1, P(None, None, None, "x")), *(wf.put_rep(x, m1) for x in (irr_i, sym_i, ki_p, lp_p, Lt_p, sa_p)))), np.asarray(unfold_wavefunction_local(psi_p, irr_idx=irr_i, sym_idx=sym_i, k_irr_frac=ki_p, local_perm=lp_p, L_table=Lt_p, spin_action_full=sa_p, n_sym_spatial=1, spin_axis=2, mu_axis=3, mesh_axis=None)), atol=1e-14)
    def _wmin(p, mode="cohsex"):
        with h5py.File(p, "w") as hf:
            hf.create_dataset("restart_format_version", data=np.int64(3)); hf.attrs["gw_compute_mode"] = mode; hf.attrs["centroids_charge_md5"] = "abc"
            hf.create_dataset("enk_full", data=np.array([[-0.5, 0.5]])); hf.create_dataset("kgrid", data=np.array([1, 1, 1], np.int64))
            hf.create_dataset("psi_parent_k_rows", data=np.array([0], np.int64)); hf.create_dataset("band_window", data=np.array([0, 0, 1, 2, 2], np.int64))
            hf.create_dataset("band_window_carrier", data=np.array([0, 0, 1, 2, 2], np.int64)); hf.create_dataset("band_window_split", data=np.array([2, 2], np.int64))
            hf.create_dataset("band_window_schema", data=np.int64(rb.BAND_WINDOW_SCHEMA_VERSION)); hf.create_dataset("n_rmu_logical", data=np.int64(2))
            hf.create_dataset("psi_parent_y", data=np.ones((1, 2, 1, 2), np.complex128)); hf.create_dataset("vhead", data=np.complex128(31.25 + 0j))
            hf.create_dataset("whead", data=np.array([18.0 + 0j])); hf.create_dataset("G0_mu_nu", data=np.array([1.0, 0.5], np.complex128))
            if mode != "mpa": hf.create_dataset("W0_qmunu", data=np.ones((1, 2, 2), np.complex128)).attrs["W0_ready"] = True
    h5_ok, h5_mpa = tmp_path / "r.h5", tmp_path / "m.h5"; _wmin(h5_ok, "cohsex"); _wmin(h5_mpa, "mpa")
    meta = rb.read_metadata(str(h5_ok))
    m_rt = cs._decode_payload(json.loads(json.dumps(cs._encode_payload(meta))))
    assert m_rt["bare_head"].shape == () and complex(m_rt["bare_head"]) == 31.25 + 0j
    seen_kw, opens, orig_op = {}, [], rb.open_h5_settled
    monkeypatch.setattr(rb, "open_h5_settled", lambda p, mode="r", **kw: (opens.append(p), orig_op(p, mode, **kw))[1])
    monkeypatch.setattr(rb, "read_bse_payload", lambda *a, **kw: (seen_kw.update(kw), (wf.put(np.ones((1, 1, 1, 2), np.complex128), m1, P(None, None, None, "x")), wf.put(np.ones((1, 1, 1, 2), np.complex128), m1, P(None, None, None, "x")), wf.put(np.eye(2, dtype=np.complex128), m1, P("x", "y")), wf.put(np.ones((2, 2, 1, 1, 1), np.complex128), m1, P("x", "y", None, None, None)), None))[1])
    sentinel = object()
    bse_loading.load_bse_data_from_restart_sharded(str(h5_ok), n_val=1, n_cond=1, mesh_xy=m1, n_occ=1, cell_volume=20.0, inject_head=False, sym=sentinel)
    assert len(opens) == 1 and seen_kw["sym"] is sentinel and seen_kw["header"]["gw_compute_mode"] == "cohsex"
    opens.clear()
    with pytest.raises(ValueError, match="GATE bse_mpa_w0"):
        bse_loading.load_bse_data_from_restart_sharded(str(h5_mpa), n_val=1, n_cond=1, mesh_xy=m1, n_occ=1, cell_volume=20.0)
    assert len(opens) == 1

    # 4. Wave 12 Part 1: wfn threading prevents ANY extra WfnLoader(path) reopens across BSE helpers!
    forbid_wfn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("WfnLoader must NOT be reopened when wfn= is passed!"))
    monkeypatch.setattr(wfn_loader, "WfnLoader", forbid_wfn)
    wfn_stub = SimpleNamespace(
        nelec=4, nspin=1, nspinor=1, nbands=8, cell_volume=120.0,
        avec=np.diag([4.0, 5.0, 6.0]), alat=1.0, bvec=np.eye(3), blat=1.0,
        energies=np.array([[[-1.0, -0.5, 0.5, 1.0]]]), kpoints=np.zeros((1, 3)),
        path=None, symmetry=lambda: "SYM_SENTINEL",
    )
    assert bse_window.resolve_n_occ(np.array([[-1., -0.5, 0.5, 1.]]), input_file="unused.in", wfn=wfn_stub) == 4
    vh_r, wh_r, vol_r, _src = bse_head._resolve_head_params("unused.in", 10.0, 5.0, cell_volume=None, wfn=wfn_stub)
    assert vh_r == 10.0 and wh_r == 5.0 and vol_r == 120.0
    dirs, lbls = ac.polarization_directions((1.0, 0.0, 0.0), "unused_wfn.h5", wfn=wfn_stub)
    assert dirs.shape == (1, 3) and np.allclose(dirs[0], [1.0, 0.0, 0.0]) and len(lbls) == 1
    assert we._symmetry_tables("unused.in", wfn=wfn_stub) == "SYM_SENTINEL"
    assert isinstance(ac._deck_wfn_fingerprint("unused_wfn.h5", wfn=wfn_stub), str)


# ---------------------------------------------------------------------------
# 8. C++ kconv_outer_cuda_ffi.cc Unified TR=64 Swizzle, Planner & CMake Invariants
# ---------------------------------------------------------------------------

def test_cpp_kconv_outer_unified_swizzle_plan_decode_grid_and_cmake(tmp_path):
    kconv_cc = (REPO / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text("utf-8")
    kbox_cuh = (REPO / "src/ffi/cpp/cufft/kbox_stage.cuh").read_text("utf-8")
    rtc_cc = (REPO / "src/ffi/cpp/common/rtc_build.cc").read_text("utf-8")
    cmake = (REPO / "src/ffi/cpp/CMakeLists.txt").read_text("utf-8")

    # cuFFTDx ruling, unified TR=64 kernel, RTC metadata cache, CUDA active_devsize wiring
    for tok in ("cufftdx::Thread", "kDecodeSrc", "plan_decode_grid", "butterfly_stage", "decode_bank_dual", "cp_async_cg16", "static_assert(v_swiz_valid()", "conv3_fused_x"):
        assert tok in kconv_cc
    assert "kDecodeRegSrc" not in kconv_cc and "pick4_v(" not in kconv_cc and "pick8_v(" not in kconv_cc
    assert "conv3_fused_x" in kbox_cuh and "read_version_file_cached" in rtc_cc and "rtc-meta" in rtc_cc
    assert "active_subspace/active_devsize.cc" in cmake and "active_dev_src.h" in cmake
    assert 2 * 64 * 65 * 16 + 64 * 64 * 8 + 16 <= 166_912

    # Exhaustive 0-bank-conflict check for VRS=NK XOR swizzle across all 34 pow2 shapes (8 < NK <= 64)
    checked = 0
    for nx in (1, 2, 4, 8):
        for ny in (1, 2, 4, 8):
            for nz in (1, 2, 4, 8):
                nk = nx * ny * nz
                if not (8 < nk <= 64):
                    continue
                checked += 1
                lx, ly, lz = nx.bit_length() - 1, ny.bit_length() - 1, nz.bit_length() - 1
                e_reg = max(nx, ny, nz); log_s = nk.bit_length() - 1 - (e_reg.bit_length() - 1)
                zb, yb, xb = list(range(lz)), list(range(lz, lz + ly)), list(range(lz + ly, lz + ly + lx))
                bseq = (yb + xb + zb) if lz >= ly else (xb + yb + zb)
                lane, reg = bseq[:log_s], bseq[log_s:]
                for want in (zb, yb, xb):
                    ws = set(want)
                    for li, ri in zip([i for i, b in enumerate(lane) if b in ws], [i for i, b in enumerate(reg) if b not in ws]):
                        lane[li], reg[ri] = reg[ri], lane[li]
                assert 0 in lane
                ml4 = [b for b in range(4) if b not in lane]
                bpw, slane = 32 // (1 << log_s), 1 << log_s
                for w in range(64 // bpw):
                    for e in range(e_reg):
                        banks = set()
                        for lid in range(32):
                            j, sl = w * bpw + (lid >> log_s), lid & (slane - 1)
                            lk = sum(((sl >> p) & 1) << bp for p, bp in enumerate(lane))
                            rk = sum(((e >> p) & 1) << bp for p, bp in enumerate(reg))
                            sw = sum(((j >> i) & 1) << bp for i, bp in enumerate(ml4))
                            banks.add((j * nk + (lk ^ sw ^ rk)) % 16)
                        assert len(banks) == 16
    assert checked == 34

    if shutil.which("g++") is not None:
        m1 = re.search(r"(static bool is_pow2_le8.*?static int select_reg_mode.*?\n\})", kconv_cc, re.S)
        m2 = re.search(r"(struct DecodePlan \{.*?static DecodePlan plan_decode_grid.*?\n\})", kconv_cc, re.S)
        assert m1 and m2
        cc, exe = tmp_path / "test_plan.cc", tmp_path / "test_plan"
        cc.write_text("#include <algorithm>\n#include <cassert>\n#include <cstdint>\n" + m1.group(1) + "\n" + m2.group(1) + r"""
int main() {
    assert(select_reg_mode(1,1,1)==1 && select_reg_mode(2,2,2)==1 && select_reg_mode(4,4,4)==2 && select_reg_mode(8,4,2)==2 && select_reg_mode(3,3,3)==0 && select_reg_mode(8,8,2)==0);
    auto p16 = plan_decode_grid(32, 32, 16, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(p16.ngrp == 1 && p16.t_groups >= 2 && p16.n_chunks >= 1);
    auto pna2 = plan_decode_grid(64, 32, 16, 108, 64*1*64*16, 64*4*256*256*16, 40LL<<20, 2, 32, 64*64*8, 64*8*8*16, 2, 2, true);
    assert(pna2.ngrp == 1 && (16 + pna2.t_groups - 1) / pna2.t_groups == 2);
    auto phay = plan_decode_grid(32, 32, 3, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(phay.ngrp == 1 && phay.t_groups == 3);
    auto p1 = plan_decode_grid(32, 32, 1, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(p1.ngrp >= 2 && p1.t_groups == 1);
    return 0;
}
""", encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cc), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
