"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_qsgw_metals_runtime.py``.

Covers: test_subsys_qsgw_metals_runtime, test_w13_sys_overlap, test_w16_log_format.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_qsgw_metals_runtime.py
# ==========================================================================
import ast
import concurrent.futures
import contextlib
import dataclasses
import gc
import importlib
import importlib.util
import itertools
import json
import os
import sys
import threading
import time
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh1x1, mesh2x2  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

REPO_ROOT = Path(__file__).resolve().parents[2]
NA_WFN_PATH = REPO_ROOT / "tests" / "hsuite" / "fixture_na" / "WFN.h5"
MiB = 1 << 20


class _FakeKvClient:
    def __init__(self):
        self._cond, self._kv, self._cnt = threading.Condition(), {}, {}

    def key_value_set_bytes(self, key: str, value: bytes):
        with self._cond:
            self._kv[str(key)] = bytes(value); self._cond.notify_all()

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        dl = time.monotonic() + max(0.001, timeout_ms / 1000.0)
        with self._cond:
            while key not in self._kv:
                rem = dl - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(key)
                self._cond.wait(timeout=rem)
            return self._kv[key]

    def key_value_increment(self, key: str, delta: int) -> int:
        with self._cond:
            v = self._cnt.get(key, 0) + int(delta); self._cnt[key] = v; return v

    def key_value_dir_get_bytes(self, prefix: str):
        p = str(prefix).rstrip("/") + "/"
        with self._cond:
            return [(k, v) for k, v in self._kv.items() if k.startswith(p)]


def _rand_herm(rng, nk, nb, scale=0.2):
    a = wf.cgrand(rng, nk, nb, nb)
    h = 0.5 * (a + np.swapaxes(np.conj(a), -1, -2)) * scale
    diag = np.linspace(-1.2, 1.5, nb)[None] + 0.05 * np.arange(nk)[:, None]
    return (h + np.eye(nb)[None] * diag[:, :, None]).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. AOT Reuse, Head Scaling, QSGW Head Rotation/Wings, Bispinor TT & Bank Prewarm
# ---------------------------------------------------------------------------

def test_aot_memory_result_check_qsgw_head_v_q_bispinor_and_prewarm(mesh2x2):
    from common import collectives
    from common.gpu_utils import device_budget_bytes
    from distrib_la import _result_check as rc, checked_program, nonnegative, plan as dla_plan, workspace
    from gw import cohsex_sigma, qsgw_head as qh, response_bank as rb, v_q_bispinor as vqb
    from runtime import aot_memory

    rep = NamedSharding(mesh2x2, P())
    x_s = jax.ShapeDtypeStruct((16,), jnp.float64, sharding=rep)
    jf = jax.jit(lambda a: a * 2.0 + 1.0)
    ex1 = aot_memory.cached_compile(jf, x_s)
    assert ex1 is aot_memory.cached_compile(jf, x_s)
    p1 = aot_memory.compiled_price(jf, x_s, ranks=4, face=False, source="t")
    assert p1.xla.fixed >= 0 and aot_memory.native_fft_workspace_bytes(ex1.as_text()) == 0
    pf = lambda a: a + 3.0
    assert aot_memory.cached_compile(pf, x_s) is aot_memory.cached_compile(pf, x_s)
    calls, orig = [], collectives.all_gather_processes
    with patch.object(collectives, "all_gather_processes", side_effect=lambda a: (calls.append(np.asarray(a).shape) or orig(a))):
        assert aot_memory.agreed_chunks(12, -34, 56) == (12, -34, 56) and len(calls) == (1 if jax.process_count() > 1 else 0)

    # checked_program + _result_check._WORDS + workspace/nonnegative caches
    add1 = partial(checked_program, mesh=mesh2x2, in_shardings=(rep,), out_shardings=rep)(lambda a: a + 1.0)
    xd = wf.put_rep(np.arange(8, dtype=np.float64), mesh2x2)
    assert add1.compiled(xd)[0] is add1.compiled(xd)[0] and add1.lower(xd) is add1.lower(xd)
    np.testing.assert_allclose(wf.gather(add1(xd)), np.arange(8, dtype=np.float64) + 1.0)
    rc._WORDS.clear()
    fd, t1 = wf.put_rep(np.array(False), mesh2x2), wf.put_rep(np.zeros((1, 1, 2)), mesh2x2)
    assert not rc._read_status(fd, (t1,), ((64, np.complex128),)) and not rc._read_status(fd, (t1,), ((128, np.complex128),)) and list(rc._WORDS) == [1]
    from lxkit import leg_for_platform, memory as lx_mem
    assert workspace.provider_contexts(SimpleNamespace(backend="native")).fixed == 0.0
    assert workspace.provider_contexts(SimpleNamespace(backend="cusolvermp")).fixed == (0.0 if jax.default_backend() == "cpu" else pytest.approx(3.6e9))
    with patch.object(lx_mem, "_leg", return_value=leg_for_platform("CUDA")):
        assert workspace.provider_contexts(SimpleNamespace(backend="cusolvermp")).fixed == pytest.approx(3.6e9)
    dev0 = jax.local_devices()[0]
    assert workspace._local_gemm_compiled(((2, 16, 16), (2, 16, 16)), np.complex128, dev0) == workspace._local_gemm_compiled(((2, 16, 16), (2, 16, 16)), np.complex128, dev0)
    dum = jax.jit(lambda a: a @ a.T); s8 = jax.ShapeDtypeStruct((8, 8), jnp.float64, sharding=rep)
    assert nonnegative._cached_executable(dum, (s8,), "d") == nonnegative._cached_executable(dum, (s8,), "d")

    # qsgw_head rotation, ring wings (classes=0 & classes=2 anti), static intraband body & helpers (0 all-gather)
    rng = np.random.default_rng(7)
    nk, nb, mu = 2, 8, 12
    v_np, u_np = wf.cgrand(rng, 3, nk, nb, nb), wf.cgrand(rng, nk, nb, nb)
    vd, ud = wf.put(v_np, mesh2x2, P(None, None, "x", "y")), wf.put(u_np, mesh2x2, P(None, "x", "y"))
    assert "all-gather" not in qh._rotation_kernel(mesh2x2).lower(vd, ud).as_text()
    np.testing.assert_allclose(wf.gather(qh.rotate_velocity_to_qp(vd, ud, mesh=mesh2x2)), np.einsum("kmi,akmn,knj->akij", np.conj(u_np), v_np, u_np), atol=1e-12)
    u_r = wf.cgrand(rng, nk, nb, 4)
    np.testing.assert_allclose(wf.gather(qh.rotate_velocity_to_qp(wf.put(v_np[:1], mesh2x2, P(None, None, "x", "y")), wf.put(u_r, mesh2x2, P(None, "x", "y")), mesh=mesh2x2)), np.einsum("kmi,akmn,knj->akij", np.conj(u_r), v_np[:1], u_r), atol=1e-12)
    e_np = np.sort(rng.uniform(-1.5, 1.5, (nk, nb)), 1); e_np[:, 4:] += 0.5
    f_np = np.zeros((nk, nb)); f_np[:, :4] = 1.0; om_np = np.array([0.4j, 0.2 + 0.5j, -0.2 - 0.5j])
    bra, ket = wf.cgrand(rng, nk, 2, mu, nb), wf.cgrand(rng, nk, 2, mu, nb); pref = 1.0
    dE, fdf = e_np[:, :, None] - e_np[:, None, :], f_np[:, None, :] - f_np[:, :, None]; tr = dE != 0.0
    W_ = np.where(tr[None], -0.5 * pref * fdf[None] / np.where(tr[None], dE[None] * (om_np[:, None, None, None] - dE[None]), 1.0), 0.0)
    Y_ref = np.einsum("akij,wkij,ksmi,ksmj->wam", np.conj(v_np), W_, np.conj(bra), ket)
    Z_ref = np.einsum("bkij,wkij,ksmi,ksmj->wmb", v_np, W_, bra, np.conj(ket))
    kw_args = (vd, wf.put(bra, mesh2x2, P(None, None, "x", "y")), wf.put(ket, mesh2x2, P(None, None, "x", "y")), wf.put(bra.transpose(0, 3, 1, 2), mesh2x2, P(None, "x", None, "y")), wf.put(ket.transpose(0, 3, 1, 2), mesh2x2, P(None, "x", None, "y")), wf.put(e_np, mesh2x2, P(None, None)), wf.put(f_np, mesh2x2, P(None, None)), wf.put(np.zeros((nk, nb)), mesh2x2, P(None, None)), wf.put(om_np, mesh2x2, P(None)), wf.put_rep(np.float64(pref), mesh2x2), wf.put_rep(np.float64(0.), mesh2x2), wf.put_rep(np.float64(0.), mesh2x2))
    kf_w = qh._head_wing_kernel_face(mesh2x2, nb_logical=nb, include_surface=False, mu_block=2, layout="face", classes=0, anti=False)
    assert "all-gather" not in kf_w.lower(*kw_args).as_text()
    Yg, Zg = kf_w(*kw_args)
    np.testing.assert_allclose(wf.gather(Yg), Y_ref, atol=1e-11); np.testing.assert_allclose(wf.gather(Zg), Z_ref, atol=1e-11)
    # static intraband body (without & with classes + empty)
    w0 = rng.uniform(0., 1., (nk, 1, nb)); k0 = qh._static_intraband_body_kernel(mesh2x2, "face", False, (1, nb - 1))
    a0 = (kw_args[1], kw_args[3], wf.put_rep(w0, mesh2x2), wf.put_rep(np.zeros((1, 1), np.int32), mesh2x2), wf.put_rep(np.float64(-0.35), mesh2x2))
    assert "all-gather" not in k0.lower(*a0).as_text()
    dens = np.sum(np.abs(bra) ** 2, 1)
    np.testing.assert_allclose(wf.gather(k0(*a0)), (-0.35 * np.einsum("kmn,kn,kvn->mv", dens[:, :, 1:nb - 1], w0[:, 0, 1:nb - 1], dens[:, :, 1:nb - 1]))[None], atol=1e-12)
    assert qh._moveaxis_01_kernel(mesh2x2) is qh._moveaxis_01_kernel(mesh2x2) and qh._slice_head_row_kernel(mesh2x2) is qh._slice_head_row_kernel(mesh2x2)

    # v_q_bispinor caches + cohsex_sigma _slice_replicate_sigma_kernel + response_bank prewarm
    ar_d = wf.put(wf.cgrand(rng, 2, 8, 8), mesh2x2, P(None, "x", "y"))
    assert vqb._reader_carrier(ar_d, (8, 8), (8, 8), mesh2x2) is ar_d
    vqb._TT_PROJECTOR_CACHE.clear()
    gvecs = np.broadcast_to(np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.int32)[None], (2, 3, 4)).copy()
    q2 = np.array([[0., 0., 0.], [0.25, 0., 0.]])
    b11 = vqb._make_per_q_v_builder_for_tile(mu_L=1, nu_L=1, bvec=np.eye(3) * 0.5, cell_volume=100., sys_dim=3, vcoul_cutoff_ry=None)
    b12 = vqb._make_per_q_v_builder_for_tile(mu_L=1, nu_L=2, bvec=np.eye(3) * 0.5, cell_volume=100., sys_dim=3, vcoul_cutoff_ry=None)
    assert b11(q2, gvecs).shape == (2, 4) and b12(q2, gvecs).shape == (2, 4) and len(vqb._TT_PROJECTOR_CACHE) == 1
    assert cohsex_sigma._slice_band_sigma_kernel(mesh2x2, 3, False) is cohsex_sigma._slice_band_sigma_kernel(mesh2x2, 3, False)
    rb._prewarm_response_imports(); rb._wait_response_imports()
    assert "minimax.response_rules" in sys.modules and "gw.response_pencil" in sys.modules
    device_budget_bytes()
    led = SimpleNamespace(live_stages=(), room_bytes_per_rank=lambda _: 1 << 30, preview=lambda **_: {"device_budget_status": "PASS"})
    calls2 = []
    with patch.object(collectives, "all_gather_processes", side_effect=lambda a: (calls2.append(np.asarray(a).shape) or orig(a))):
        sz, fx, _, _ = rb.response_group_size(SimpleNamespace(tangential_capacity=led), mesh2x2, n_samples=4, carry_per_sample=1024, stream_workspace=2048, selection=(512, 1024))
    assert sz == 4 and fx == 2048 and len(calls2) == (2 if jax.process_count() > 1 else 0)
    if calls2:
        assert calls2[0] == (4,)


# ---------------------------------------------------------------------------
# 2. Byte-Driven Routing, Local-Batch Response/Reduction, QP Fast-Path, QC Tables & Pruning
# ---------------------------------------------------------------------------

def test_byte_driven_routing_local_batch_qp_fastpath_qc_tables_and_pruning(mesh2x2, monkeypatch):
    import distrib_la, file_io, minimax, runtime
    from common.report_blocks import WIDTH, heading
    from distrib_la import Plan
    from gw import gflat_memory_model as gmm, head_correction, production_report as pr, response_bank as rb
    from gw.tangential_execution import face_eigh, face_matmul
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b
    from gw.tangential_reduction import reduce_tangential_pencil
    from lxkit import memory
    pm = importlib.import_module("distrib_la.plan")
    resolver = importlib.import_module("distrib_la.resolve")
    od = importlib.import_module("distrib_la._one_device")

    # 1. Pure analytic byte-driven routing (CUDA/ROCM/cpu, zero probe compiles)
    pm.reset_routing_decisions()
    for dead in ("_measured_cache_get", "_measured_cache_put", "_library_bytes", "_incumbent"):
        assert not hasattr(pm, dead)
    with monkeypatch.context() as mp:
        mp.setattr(pm, "_executable", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probe compile")))
        mp.setattr(pm, "compiled_bytes", lambda *a, **k: (_ for _ in ()).throw(AssertionError("compiled_bytes")))
        mp.setattr(pm, "workspace_bytes_per_rank", lambda *a, **k: 0)
        for plat, prov in (("CUDA", "cusolvermp"), ("ROCM", "elpa"), ("cpu", "scalapack")):
            mp.setattr(pm, "mesh_platform", lambda _m, p=plat: p)
            mp.setattr(pm, "resolve_eigh_capacity", lambda *a, pv=prov, **k: (pv, None))
            pm._STACK_CLASSES.clear(); pm._STACK_ROUTES.clear()
            ed = pm.ROUTE_BACKEND_BATCHED
            assert pm.plan("eigh", mesh2x2, backend="auto", n=2048, budget_bytes=32 << 30, batched_route="auto").stack_route((8, 2048, 2048), np.complex128).route == pm.ROUTE_BATCH_RESHARD
            assert pm.plan("eigh", mesh2x2, backend="auto", n=6144, budget_bytes=32 << 30, batched_route="auto").stack_route((1, 6144, 6144), np.float64).route == pm.ROUTE_BATCH_RESHARD
            assert pm.plan("eigh", mesh2x2, backend="auto", n=6144, budget_bytes=32 << 30, batched_route="auto").stack_route((1, 6144, 6144), np.complex128).route == ed
            assert pm.plan("eigh", mesh2x2, backend="auto", n=12000, budget_bytes=10 << 30, batched_route="auto").stack_route((4, 12000, 12000), np.complex128).route == ed

    # 2. gflat_memory_model budget-invariant tiles above ceiling, decoupled Stage-0/1 & no orbit splitting
    m_gf = SimpleNamespace(nk_tot=64, nspinor=2, n_rmu=1104, n_rmu_padded=1104, fft_grid=(36, 36, 36))
    kw_gf = dict(meta=m_gf, mesh_xy=mesh2x2, n_q_selected=10, ngkmax=4000, psi_ngkmax=2000, fit_nb=200, n_col=400, n_s=36, n_parent=10, orbit_width=12, factor_on_face=True)
    ps = [gmm.plan_zeta_route_g(budget_gb=gb, **kw_gf) for gb in (28.0, 31.58, 40.0, 80.0)]
    assert (ps[2].b, ps[2].n_batch, ps[2].r_sub, ps[2].c_out, ps[2].n_blk, ps[2].g_tile) == (ps[3].b, ps[3].n_batch, ps[3].r_sub, ps[3].c_out, ps[3].n_blk, ps[3].g_tile)
    assert all(p.b >= 48 and p.n_batch == 1 for p in ps) and ps[0].c_out <= ps[1].c_out <= ps[2].c_out
    assert gmm.plan_zeta_route_g(budget_gb=28.0, **{**kw_gf, "orbit_width": 48}).b >= 192
    # 148-atom scaling check (N=3264, N_mu=20016, orbit_width=6, P=16, 80 GB A100): <= 53 batches, <= 55 GB
    mesh4x4 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    m_148 = SimpleNamespace(nk_tot=12, nspinor=2, n_rmu=19998, n_rmu_padded=20016, fft_grid=(128, 128, 250))
    p_148 = gmm.plan_zeta_route_g(meta=m_148, mesh_xy=mesh4x4, n_q_selected=7, ngkmax=229376, psi_ngkmax=114688, fit_nb=3264, n_col=128, n_s=128, n_parent=7, orbit_width=6, budget_gb=80.0, factor_on_face=True)
    p_148_eq = gmm.plan_zeta_route_g(meta=m_148, mesh_xy=mesh4x4, n_q_selected=7, ngkmax=229376, psi_ngkmax=114688, fit_nb=3264, n_col=128, n_s=128, n_parent=7, orbit_width=6, budget_gb=80.0, factor_on_face=True, equal_windows=True)
    assert p_148.n_batch <= 53 and p_148.hwm_bytes <= 55e9 and p_148.c_out >= 3
    assert p_148_eq.n_batch < p_148.n_batch and p_148_eq.hwm_bytes <= 55e9

    # 3. response_bank local-batch Dyson/slope/moments (zero all-gather) + tangential_reduction zero face_matmul
    rng = np.random.default_rng(17)
    with monkeypatch.context() as mp:
        mp.setattr(resolver, "mesh_platform", lambda _m: "ROCM")
        mp.setattr(od, "mesh_platform", lambda _m: "ROCM")
        memory.set_budget(128 << 20, linalg="distributed"); pm.reset_routing_decisions()
        led = SimpleNamespace(live_stages=(), cap=64 << 20, at_phase=lambda: None)
        led.room_bytes_per_rank = lambda concurrent_with=(): led.cap
        h = np.broadcast_to(np.diag(1.0 + 0.1 * np.arange(8)), (3, 8, 8)).astype(np.complex128).copy()
        chi, dchi = wf.cgrand(rng, 3, 8, 8) * 0.04, wf.cgrand(rng, 3, 8, 8) * 0.03
        H, C, D = (wf.put(a, mesh2x2, P(None, "x", "y")) for a in (h, chi, dchi))
        built = rb._response_programs(mesh2x2, 8, "distributed", "auto", 0.25, False, None)
        dys, mom, _ = built.bind(led); slp = built.bind_slope(led)
        p_d = dys.value.resolve(H, C); ex_d = p_d.lower(H, C).compile()
        assert isinstance(p_d, rb._LocalDysonVariant) and "all-gather" not in ex_d.as_text() and "all-to-all" in ex_d.as_text()
        wc_g = p_d.finish((H, C), ex_d(H, C)); x_ = 0.25 * (h @ chi @ h); wc_r = h @ np.linalg.solve(np.eye(8)[None] - x_, x_) @ h
        np.testing.assert_allclose(wf.gather(wc_g), wc_r, rtol=1e-12, atol=1e-13)
        p_s = slp.resolve(H, wc_g, D); ex_s = p_s.lower(H, wc_g, D).compile()
        assert "all-gather" not in ex_s.as_text()
        np.testing.assert_allclose(wf.gather(p_s.finish((H, wc_g, D), ex_s(H, wc_g, D))), (wc_r + h @ h) @ (0.25 * dchi) @ (wc_r + h @ h), rtol=1e-12, atol=1e-13)
        led.cap = 0; assert not isinstance(mom.resolve(H, C, D), rb._LocalDysonVariant)

    # Even tangential reduction zero face_matmul
    a_ev = wf.cgrand(rng, 3, 24, 24)
    g_ev = 0.5 * (np.einsum("bik,bjk->bij", a_ev, a_ev.conj()) + np.einsum("bik,bjk->bij", a_ev, a_ev.conj()).conj().transpose(0, 2, 1)) + 0.5 * np.eye(24)[None]
    h_ev = np.einsum("bik,k,bjk->bij", a_ev, np.linspace(0.5, 4., 24), a_ev.conj()) + np.eye(24)[None]; h_ev = 0.5 * (h_ev + h_ev.conj().transpose(0, 2, 1))
    o_ev = wf.cgrand(rng, 3, 12, 24); act_ev = np.ones((3, 24), bool)
    mm_cnt = [0]; mmo = face_matmul(mesh2x2)
    ep24 = face_eigh(mesh2x2, 24, room=1 << 30, backend="auto")
    got_ev = reduce_tangential_pencil(tuple(wf.put(m_, mesh2x2, P(None, "x", "y")) for m_ in (g_ev, h_ev, o_ev)), wf.put_rep(act_ev, mesh2x2), eigh=ep24.batched, matmul=lambda *a, **k: (mm_cnt.__setitem__(0, mm_cnt[0] + 1) or mmo(*a, **k)), gates=shared_real_pole_gates_v1_r3b, keep_budget=8, matrix_sharding=NamedSharding(mesh2x2, P(None, "x", "y")), carrier=8)
    assert mm_cnt[0] == 0

    # 4. gw_jax host LAPACK fast path + QC tables + pruning checks
    if "gw.gw_jax" in sys.modules:
        gw_jax = sys.modules["gw.gw_jax"]
    else:
        with patch.object(runtime, "initialize_communicator_stack", return_value=SimpleNamespace(mesh=mesh2x2, facts={})):
            gw_jax = importlib.import_module("gw.gw_jax")
    kin, sig = _rand_herm(rng, 8, 16), _rand_herm(rng, 8, 16)
    cfg_d = SimpleNamespace(sc=SimpleNamespace(eigh="distributed"), debug=SimpleNamespace(write_wfn_h5=False))
    with patch("gw.sc_iteration.qp_eigh", side_effect=AssertionError("must use host LAPACK for nb<=128")):
        Eg, Ug, _ = gw_jax._diagonalize_qp_hamiltonian(band_slices=None, config=cfg_d, input_dir="", kin_ion=wf.put_rep(kin, mesh2x2), mesh_xy=mesh2x2, print0=lambda *a, **k: None, qp_solver=None, sigma_total=wf.put(sig, mesh2x2, P(None, "x", "y")), wfn=SimpleNamespace(kgrid=(2, 2, 2), kpoints=np.zeros((8, 3))), sc_result=None, stages=SimpleNamespace(result=lambda _: None))
    np.testing.assert_allclose(Eg, np.linalg.eigvalsh(0.5 * ((kin + sig) + (kin + sig).conj().transpose(0, 2, 1))), rtol=1e-13, atol=1e-13)
    l_si, r_si = pr.memory_budget_table_lines(nk=64, nq_irr=10, nb_sigma=16, nb_chi=200, n_mu=1104, nspinor=2, mesh_shape=(2, 2), budget_bytes=31.58 * (1 << 30), linalg="distributed", platform="CUDA", ngkmax=4000)
    l_10k, r_10k = pr.memory_budget_table_lines(nk=64, nq_irr=16, nb_sigma=512, nb_chi=10000, n_mu=12000, nspinor=2, mesh_shape=(4, 4), budget_bytes=31.58 * (1 << 30), linalg="distributed", platform="ROCM", ngkmax=20000)
    assert all(len(ln) <= WIDTH for ln in l_si + l_10k) and all(r["route"] in ("local-batch", "replicated") for r in r_si) and all(r["route"] == "distributed-face" for r in r_10k)
    assert not (REPO_ROOT / "src/file_io/host_tile_store.py").exists() and callable(file_io.read_bgw_vcoul) and hasattr(head_correction, "_fold_photon_q0_from_yw") and not hasattr(head_correction, "_fold_photon_q0_response")
    assert hasattr(minimax, "serve") and not hasattr(minimax, "response_bank_rule")


# ---------------------------------------------------------------------------
# 3. Multi-Node Compile Cache, Readiness Stamp, Budget Forwarding, Scan/Diag/MiniBZ & Sync Guards
# ---------------------------------------------------------------------------

def test_multinode_cache_readiness_stamp_budget_forwarding_and_sync_guards(mesh2x2, tmp_path):
    import distrib_la
    from common import gpu_utils, jax_compile_cache as cache, timing
    from ffi import fft as fft_mod
    from gw import downfold, epsmat_export, gw_init, qsgw_density, v_q_g_flat
    from vcoul import build_v_head_miniBZ_fn_3d

    # 1. Shared vs node-local writer election + warm hit skips MLIR + divergence warning + malloc_trim hysteresis
    sh_dir = tmp_path / "sh"; sh_dir.mkdir(); cl = _FakeKvClient()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        res_sh = [f.result(timeout=15) for f in [pool.submit(cache._detect_cache_writer, sh_dir, r, 8, cl) for r in range(8)]]
    assert res_sh[0] == (True, False) and all(x == (False, False) for x in res_sh[1:]) and not list(sh_dir.iterdir())
    ndirs = [tmp_path / f"n{i}" for i in range(3)]
    for d in ndirs:
        d.mkdir()
    cl2 = _FakeKvClient()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        res_nl = [f.result(timeout=15) for f in [pool.submit(cache._detect_cache_writer, ndirs[r // 4], r, 12, cl2) for r in range(12)]]
    assert [r for r, (w, _) in enumerate(res_nl) if w] == [0, 4, 8] and all(nl for _, nl in res_nl)

    # Cross-rank hit divergence warning
    cl3, em = _FakeKvClient(), []
    sts = []
    for r, (c_, h_) in enumerate([(0, 12), (12, 0), (12, 0), (12, 0)]):
        st = cache._CacheState(); st.n_proc = 4; st.proc_idx = r; st.enabled = st.node_local = True; st.is_cache_writer = (r == 0); st._compile_client = cl3; st.compiles = c_; st.hits = h_; sts.append(st)
    for r in range(1, 4):
        with patch.object(cache, "_STATE", sts[r]):
            cache._check_cross_rank_hit_divergence("sx", sts[r].compiles, sts[r].hits, emit=em.append)
    with patch.object(cache, "_STATE", sts[0]):
        ev = cache._check_cross_rank_hit_divergence("sx", 0, 12, emit=em.append)
    assert ev is not None and ev["hits_min"] == 0 and ev["hits_max"] == 12 and any("WARNING cross-rank" in m for m in em)

    # GPU malloc_trim hysteresis
    st_t, info_m, trim_m = cache._CacheState(), Mock(return_value=SimpleNamespace(fordblks=256 * MiB)), Mock(return_value=1)
    rt_m = SimpleNamespace(_MALLOC_TUNE=dict(applied=True, trim_mb=128))
    GPU = SimpleNamespace(platform="cuda")
    with patch.object(cache, "_STATE", st_t), patch.dict(sys.modules, runtime=rt_m), patch.object(cache, "_cpu_compile_rss", side_effect=[500 * MiB, 800 * MiB, 520 * MiB, 520 * MiB, 560 * MiB]), patch.object(cache, "_cpu_malloc_functions", return_value=(info_m, trim_m)):
        cache._cpu_compile_heap(GPU); cache._cpu_compile_heap(GPU, after=True)
        cache._cpu_compile_heap(GPU); cache._cpu_compile_heap(GPU, after=True)
    assert trim_m.call_count == 1 and info_m.call_count == 1

    # 2. Startup ordering + kconv readiness stamp caching/invalidation
    rt_src = (REPO_ROOT / "src/runtime/__init__.py").read_text()
    init_fn = next(n for n in ast.parse(rt_src).body if isinstance(n, ast.FunctionDef) and n.name == "initialize_communicator_stack")
    c_ln = [n.lineno for n in ast.walk(init_fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "ensure_jax_compile_cache"]
    e_ln = [n.lineno for n in ast.walk(init_fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_enforce_required_ffi"]
    assert min(c_ln) < min(e_ln)
    cdir = str(tmp_path / "cubin"); os.makedirs(cdir, exist_ok=True)
    fmesh = SimpleNamespace(devices=np.array([SimpleNamespace(process_index=0, device_kind="NVIDIA A100")]))
    base_p = {"schema": 1, "sm_arch": "8.0", "mathdx_version": "0.2.1|a", "nvrtc_version": "12.4", "liblorrax_ffi_sha256": "a" * 64}
    pbox = [dict(base_p)]; p_m = Mock(return_value=SimpleNamespace(block_until_ready=lambda: None))
    with patch.object(fft_mod, "mathdx_root", return_value="/f"), patch.object(fft_mod, "cubin_cache_dir", return_value=cdir), patch.object(fft_mod, "_kconv_ready_stamp_payload", side_effect=lambda _: pbox[0]), patch.object(fft_mod, "_probe_kconv_jit", p_m), patch.object(jax, "default_device", lambda _: contextlib.nullcontext()):
        fft_mod._probe_kconv_compile(fmesh); fft_mod._probe_kconv_compile(fmesh); assert p_m.call_count == 1
        pbox[0] = {**base_p, "sm_arch": "9.0"}; fft_mod._probe_kconv_compile(fmesh); assert p_m.call_count == 2

    # 3. Eigh budget_bytes forwarding + symmetrise_density scan + epsmat _block_finish + downfold _diag_max_of + miniBZ cache + _flush_zeta_files_if_disk
    rec_p = []
    fake_p = SimpleNamespace(batch_in_sharding=None, batched=lambda H: (jnp.zeros(H.shape[:2]), jnp.broadcast_to(jnp.eye(H.shape[-1], dtype=H.dtype), H.shape)))
    with patch.object(gpu_utils, "shared_device_room", return_value=123456789) as rm, patch.object(distrib_la, "plan", side_effect=lambda op, m, **kw: (rec_p.append((op, kw)) or fake_p)):
        qsgw_density.distributed_eigh_bands(wf.put(np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)), mesh2x2, P(None, "x", "y")), mesh=mesh2x2)
        epsmat_export.eigh_plan(mesh2x2, 16)
        downfold.pool_gram_spectrum(wf.put(np.eye(4, dtype=np.complex128), mesh2x2, P("x", "y")), mesh2x2, mu_logical=4)
    assert rm.call_count == 3 and all(kw["budget_bytes"] == 123456789 for _, kw in rec_p)
    rng = np.random.default_rng(77)
    rho = rng.standard_normal((6, 8, 5)); sp = np.stack([rng.permutation(240) for _ in range(12)]).astype(np.int32)
    np.testing.assert_allclose(np.asarray(qsgw_density.symmetrise_density(jnp.asarray(rho), jnp.asarray(sp))), np.mean(rho.ravel()[sp], 0).reshape(6, 8, 5), rtol=1e-14)
    mat8 = wf.cgrand(rng, 8, 8) - 5.0
    assert abs(float(wf.gather(downfold._diag_max_of(mesh2x2)(wf.put(mat8, mesh2x2, P("x", "y"))))) - float(np.max(np.real(np.diagonal(mat8))))) <= 1e-14
    t1 = wf.cgrand(rng, 1, 8, 8); vv = rng.uniform(0.1, 3., 8); w0b, wa0 = wf.cgrand(rng, 8), wf.cgrand(rng, 8); hd = np.complex128(0.4 - 0.2j)
    blk, dg = epsmat_export._block_finish(mesh2x2, 8, True)(wf.put(t1, mesh2x2, P(None, "x", "y")), wf.put_rep(vv, mesh2x2), wf.put_rep(np.int32(6), mesh2x2), wf.put_rep(hd, mesh2x2), wf.put_rep(w0b, mesh2x2), wf.put_rep(wa0, mesh2x2))
    assert abs(wf.gather(dg)[0] - hd) <= 1e-14
    # miniBZ head cache parity & centrosymmetry
    bvec = np.array([[1.1, 0.15, -0.05], [0.05, 0.95, 0.2], [-0.1, 0.08, 1.25]])
    Kb = np.array([[0.25, -0.1, 0.3], [0., 0.5, -0.25], [-0.35, 0.2, 0.15]]); Kt = np.vstack([Kb, -Kb, Kb[:1]])
    v_q_g_flat._MINIBZ_DQ_HALF_CACHE.clear(); v_q_g_flat._V_HEAD_FN_CACHE.clear()
    cfn = v_q_g_flat._cached_v_head_miniBZ_fn_3d((4, 4, 4), bvec, 180.5, sys_dim=3)
    gv = cfn(Kt); rv = build_v_head_miniBZ_fn_3d((4, 4, 4), bvec, 180.5)(Kt)
    assert float(np.max(np.abs(gv - rv) / np.abs(rv))) <= 1e-13 and np.array_equal(gv[:3], gv[3:6]) and gv[6] == gv[0]
    with patch("vcoul.build_miniBZ_dq_cart", side_effect=AssertionError("cache miss")):
        assert v_q_g_flat._cached_v_head_miniBZ_fn_3d((4, 4, 4), bvec, 180.5, sys_dim=3) is cfn
    # _flush_zeta_files_if_disk skips os.sync & in-memory zeta
    dz = tmp_path / "zeta_q.h5"; dz.write_bytes(b"x")
    with patch.object(os, "sync", side_effect=AssertionError("os.sync forbidden")), patch.object(os, "fsync") as fm, patch.object(gw_init, "barrier") as bm:
        gw_init._flush_zeta_files_if_disk(SimpleNamespace(contract_v=lambda *a, **k: None), SimpleNamespace(bispinor=False))
        assert fm.call_count == 0 and bm.call_count == 0
        gw_init._flush_zeta_files_if_disk(str(dz), SimpleNamespace(bispinor=False))
        assert fm.call_count == 1 and bm.call_count == 1
    assert "os.sync(" not in (REPO_ROOT / "src/gw/gw_init.py").read_text()
    # stage_sync default False
    saved_ss = timing._STAGE_SYNC
    try:
        timing._STAGE_SYNC = None
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LORRAX_STAGE_SYNC", None); assert timing.stage_sync() is False
        timing._STAGE_SYNC = None
        with patch.dict(os.environ, {"LORRAX_STAGE_SYNC": "1"}):
            assert timing.stage_sync() is True
    finally:
        timing._STAGE_SYNC = saved_ss


# ---------------------------------------------------------------------------
# 4. Metals: Vectorized Tetrahedron, Deep-Pair Gate, Rank-0 E_F, Single-Pass Drude & Static Head
# ---------------------------------------------------------------------------

def test_metals_tetrahedron_deep_pair_gate_efermi_and_single_pass_drude(mesh2x2, monkeypatch):
    import common.collectives as collectives
    from gw import efermi, fermi_surface as fs, qsgw_head as qh
    from gw.degen_average import TOL_DEGENERACY_RY
    from symmetry_maps import lattice_grid_point_group
    from vcoul import CoulombGeometry, minibz_coulomb_moment
    from wfn_loader import WfnLoader

    # 1. Tetrahedron degenerate corners, coplanar PH symmetry, 3D/2D cache hit
    for e4, mu in (((0., 0.2, 0.7, 1.), 0.1), ((0., 0.5, 0.5, 1.), 0.5), ((0., 0., 0., 1.), 0.4), ((0.5, 0.5, 0.5, 0.5), 0.5)):
        g = fs._tetra_delta_vertex_weights(e4, mu)
        np.testing.assert_allclose(fs._tetra_delta_vertex_weights([-x for x in e4], -mu), g, atol=1e-15)
        for p in ((1, 0, 2, 3), (3, 2, 1, 0)):
            np.testing.assert_allclose(fs._tetra_delta_vertex_weights([e4[i] for i in p], mu), g[list(p)], atol=1e-15)
    np.testing.assert_allclose(fs._tetra_delta_vertex_weights([0., 0., 0., 1.], 0.), [1 / 12, 1 / 12, 1 / 12, 0.], atol=1e-15)
    np.testing.assert_array_equal(fs._tetra_delta_vertex_weights([0., 0., 0., 1.], 0.), fs._tetra_delta_vertex_weights([0., 0., 0., -1.], 0.))
    fs.clear_tetrahedron_geometry_cache()
    kg = (6, 6, 6); ax = [np.arange(6) / 6.0] * 3
    crys = (np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) + 0.5) % 1.0 - 0.5
    sym3 = lattice_grid_point_group(2 * np.pi * np.eye(3), kg)
    e_tb = np.sum(np.cos(2 * np.pi * crys), 1)[:, None]
    w1 = fs.tetrahedron_delta_weights(e_tb, crys, kg, 0.0, symmetry_matrices=sym3)
    w2 = fs.tetrahedron_delta_weights(-e_tb, crys, kg, 0.0, symmetry_matrices=sym3)
    np.testing.assert_allclose(w1, w2, atol=1e-14)
    assert fs.tetrahedron_geometry_cache_info()["hits"] == 1

    # 2. Deep-pair gate + Na fixture sum rules + Newton-bisection E_F 3x memo + 0-ULP multirank broadcast
    kT = 0.02; e8 = np.array([[-30 * kT, -30 * kT + 1e-4, 30 * kT, 30 * kT + 1e-4, -7 * kT, -7 * kT + 1.4e-5, -1e-3, 1e-3]])
    f8 = np.asarray(efermi.fd_occupations(e8, 0.0, kT)); fdf = f8[:, None, :] - f8[:, :, None]; dE = e8[:, :, None] - e8[:, None, :]
    rng = np.random.default_rng(7); v8 = wf.cgrand(rng, 3, 1, 8, 8); v8 = 0.5 * (v8 + np.conj(np.swapaxes(v8, -1, -2)))
    dg8 = np.real(np.diagonal(v8, axis1=-2, axis2=-1)); w8 = np.zeros((1, 8)); w8[0, 6:8] = [1.2, 0.8]
    pg = np.asarray(fs.intraband_pair_fraction(jnp.asarray(v8), jnp.asarray(dE), jnp.asarray(dg8), jnp.asarray(dg8), jnp.asarray(w8), jnp.asarray(w8), 0.02 * np.eye(3), TOL_DEGENERACY_RY, f_diff=jnp.asarray(fdf)))
    pu = np.asarray(fs.intraband_pair_fraction(jnp.asarray(v8), jnp.asarray(dE), jnp.asarray(dg8), jnp.asarray(dg8), jnp.asarray(w8), jnp.asarray(w8), 0.02 * np.eye(3), TOL_DEGENERACY_RY, f_diff=jnp.asarray(fdf), f_diff_tol=0.0))
    assert pu[0, 0, 1] > 0.99 and pg[0, 0, 1] == 0.0 and pg[0, 2, 3] == 0.0 and pg[0, 4, 5] == pu[0, 4, 5] > 0.99

    wfn = WfnLoader(str(NA_WFN_PATH)); sym = wfn.symmetry()
    e_full = np.asarray(wfn.energies[0], float)[sym.irr_idx_k]; nk = e_full.shape[0]
    w_full = np.full(nk, 1.0 / nk); cap = float(wfn.occupation_state_capacity)
    efermi.clear_smearing_cache()
    s1 = efermi.OccupationState.solve_smearing(e_full, w_full, float(wfn.num_electrons), 0.01, family="fd", state_capacity=cap)
    s2 = efermi.OccupationState.solve_smearing(e_full, w_full, float(wfn.num_electrons), 0.01, family="fd", state_capacity=cap)
    assert efermi.smearing_cache_info()["hits"] == 1 and s1.mu_ry == s2.mu_ry and s1.occ_hash == s2.occ_hash
    efermi.assert_fixed_n(s1, w_full, state_capacity=cap, atol=1e-12)
    # 0-ULP multirank broadcast under +2 ULP drift
    efermi.clear_smearing_cache()
    E0 = np.sort(rng.uniform(-1., 1., (16, 10)), 1); E1 = np.nextafter(np.nextafter(E0, np.inf), np.inf); w16 = np.full(16, 1 / 16)
    kv, rank = {}, [0]
    with monkeypatch.context() as mp:
        mp.setattr(collectives, "process_count", lambda: 2)
        mp.setattr(collectives, "rank0_read", lambda path, *, stage, read: (kv.setdefault((path, stage), read()) if rank[0] == 0 else kv[(path, stage)]))
        rank[0] = 0; b0 = efermi.OccupationState.solve_smearing(E0, w16, 9.3, 0.015, state_capacity=2.0, family="fd")
        rank[0] = 1; b1 = efermi.OccupationState.solve_smearing(E1, w16, 9.3, 0.015, state_capacity=2.0, family="fd")
    assert np.float64(b0.mu_ry).tobytes() == np.float64(b1.mu_ry).tobytes() and b0.occ_hash == b1.occ_hash

    # 3. Single-pass Drude + minibz moment cache + fused static metal head (face & axis)
    qh.clear_minibz_moment_cache()
    v4 = wf.cgrand(rng, 3, 4, 4, 4); v4 = 0.5 * (v4 + np.conj(np.swapaxes(v4, -1, -2)))
    v4_sh = wf.put(v4, mesh2x2, P(None, None, "x", "y"))
    e4_ = np.array([[0., 0., 0.01, 0.012], [0.02, 0.02, 0.03, 0.035], [-0.01, -0.01, 0., 0.004], [0.05, 0.05, 0.06, 0.061]])
    f4_ = 1.0 / (1.0 + np.exp((e4_ - 0.015) / 0.02)); surf4 = np.full((4, 4), 0.5)
    bvec4 = 2.0 * np.pi / 7.5 * np.eye(3)
    sp1 = qh.metal_pair_split(v4_sh, mesh=mesh2x2, bvec_cart=bvec4, kgrid=(2, 2, 1), is_2d=False, energies_kn_ry=e4_, nb_logical=4)
    sp2 = qh.metal_pair_split(v4_sh, mesh=mesh2x2, bvec_cart=bvec4, kgrid=(2, 2, 1), is_2d=False, energies_kn_ry=e4_, nb_logical=4)
    assert qh.minibz_moment_cache_info()["hits"] == 1 and np.array_equal(sp1.moment, sp2.moment)
    om3 = np.array([0j, 0.25j, 1.1j])
    S_ref = qh.head_s_tensor_sharded(v4_sh, e4_, f4_, om3, mesh=mesh2x2, nb_logical=4, cell_volume=100., nk_tot=4, nspin=1, nspinor=1, surface_weight_kn=surf4, pair_split=sp1)
    dc, od_ = [0], qh.head_drude_tensor_sharded
    with monkeypatch.context() as mp:
        mp.setattr(qh, "head_drude_tensor_sharded", lambda *a, **k: (dc.__setitem__(0, dc[0] + 1) or od_(*a, **k)))
        dm, atoms_ref, sm = qh.metal_intraband_model(v4_sh, surf4, e4_, mesh=mesh2x2, nb_logical=4, cell_volume=100., nk_tot=4, nspin=1, nspinor=1, bvec_cart=bvec4, kgrid=(2, 2, 1))
        S_re = qh.head_s_tensor_sharded(v4_sh, e4_, f4_, om3, mesh=mesh2x2, nb_logical=4, cell_volume=100., nk_tot=4, nspin=1, nspinor=1, surface_weight_kn=surf4, pair_split=sm, drude_tensor=dm)
    assert dc[0] == 1 and np.allclose(np.asarray(S_re), np.asarray(S_ref), rtol=1e-14, atol=1e-14)

    # 3b. Unitary-gauge invariance of MetalPairSplit, Drude, S(omega), and FermiSurfaceIntraband
    # under random complex unitary rotations inside degenerate multiplets (including one straddling
    # the 2x2 band-shard boundary between band 2 and band 3 on nb=6, nx=3).
    e6 = np.array([
        [-0.05, 0.0, 0.0, 0.0, 0.04, 0.09],
        [-0.04, -0.04, 0.01, 0.01, 0.06, 0.06],
    ], dtype=np.float64)
    f6 = 1.0 / (1.0 + np.exp((e6 - 0.01) / 0.02))
    surf6 = np.array([[0.1, 0.4, 0.4, 0.4, 0.2, 0.0], [0.2, 0.2, 0.5, 0.5, 0.1, 0.1]], dtype=np.float64)
    v6 = wf.cgrand(rng, 3, 2, 6, 6); v6 = 0.5 * (v6 + np.conj(np.swapaxes(v6, -1, -2)))
    v6_rot = v6.copy()
    for k in range(2):
        U = np.eye(6, dtype=np.complex128)
        for grp in ([1, 2, 3] if k == 0 else [0, 1], *([] if k == 0 else [[2, 3], [4, 5]])):
            Z = rng.standard_normal((len(grp), len(grp))) + 1j * rng.standard_normal((len(grp), len(grp)))
            Qmat, _ = np.linalg.qr(Z)
            U[np.ix_(grp, grp)] = Qmat
        v6_rot[:, k] = np.einsum("mi,amn,nj->aij", U.conj(), v6[:, k], U)
    v6_sh = wf.put(v6, mesh2x2, P(None, None, "x", "y"))
    v6r_sh = wf.put(v6_rot, mesh2x2, P(None, None, "x", "y"))
    d6_a, at6_a, sp6_a = qh.metal_intraband_model(
        v6_sh, surf6, e6, mesh=mesh2x2, nb_logical=6, cell_volume=100., nk_tot=2,
        nspin=1, nspinor=1, bvec_cart=bvec4, kgrid=(2, 2, 1))
    d6_b, at6_b, sp6_b = qh.metal_intraband_model(
        v6r_sh, surf6, e6, mesh=mesh2x2, nb_logical=6, cell_volume=100., nk_tot=2,
        nspin=1, nspinor=1, bvec_cart=bvec4, kgrid=(2, 2, 1))
    S6_a = qh.head_s_tensor_sharded(
        v6_sh, e6, f6, om3, mesh=mesh2x2, nb_logical=6, cell_volume=100., nk_tot=2,
        nspin=1, nspinor=1, surface_weight_kn=surf6, pair_split=sp6_a, drude_tensor=d6_a)
    S6_b = qh.head_s_tensor_sharded(
        v6r_sh, e6, f6, om3, mesh=mesh2x2, nb_logical=6, cell_volume=100., nk_tot=2,
        nspin=1, nspinor=1, surface_weight_kn=surf6, pair_split=sp6_b, drude_tensor=d6_b)
    assert np.allclose(d6_a, d6_b, rtol=1e-13, atol=1e-13)
    assert np.allclose(at6_a.physical_drude, at6_b.physical_drude, rtol=1e-13, atol=1e-13)
    assert np.allclose(np.asarray(S6_a), np.asarray(S6_b), rtol=1e-13, atol=1e-13)
    assert np.allclose(sp6_a.diag_host, sp6_b.diag_host, rtol=1e-13, atol=1e-13)
    assert np.allclose(sp6_a.var_host, sp6_b.var_host, rtol=1e-13, atol=1e-13)
    assert at6_a.moment_error < 1e-13 and at6_b.moment_error < 1e-13


# ---------------------------------------------------------------------------
# 5. QSGW Zero-Recompile: 4->2 Eigensolve Reuse, Fixed-Shape Anderson, SC Hold Padding & _check_sigma_stage
# ---------------------------------------------------------------------------

def test_qsgw_eigensolve_reuse_anderson_fixed_shape_sc_hold_and_fused_sanity(mesh2x2, monkeypatch):
    from common import sanity
    from common.units import RYD_TO_EV
    from file_io import tangential_store
    from gw import qsgw_density, response_bank, sc_iteration, sigma_box_plan, tangential_local, w_isdf
    from mixing import acceleration

    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    rng = np.random.default_rng(20261204)
    nk, nb = 4, 8

    # 1. 2-D sharded carry + 4->2 Hamiltonian eigensolve reuse
    e_dft = np.linspace(-1.5, 1.8, nb)[None] + 0.07 * np.arange(nk)[:, None]
    H0 = sc_iteration._diag_hamiltonian_on_device(e_dft, mesh2x2)
    assert H0.sharding == face_sh and sc_iteration._exact_real_diag_check(H0)[0] is True
    H_tgt = wf.put(_rand_herm(rng, nk, nb, 0.15), mesh2x2, P(None, "x", "y"))
    part = sc_iteration.BandPartition.all_protected(nb)
    inps = SimpleNamespace(mesh_xy=mesh2x2, meta=SimpleNamespace(nelec=4), config=SimpleNamespace(sc=SimpleNamespace(eigh="native", dump_dir=None), density_self_consistent=False), kstar=None, kin_ion_dft=H0, input_dir="/tmp/w9_u", fixed_quadrature_session={}, print_fn=lambda *a, **k: None, record_fn=None, initial_state_role="dft_seed", band_slices=SimpleNamespace(sigma=slice(0, nb)))
    real_eigh, real_prn = qsgw_density.distributed_eigh_bands, sc_iteration._protected_residual_norms
    per_map, cur_cnt, in_rn = [], [0], [False]
    def c_eigh(H_, *a, **k):
        if not in_rn[0]:
            cur_cnt[0] += 1
        return real_eigh(H_, *a, **k)
    def t_prn(*a, **k):
        in_rn[0] = True
        try:
            return real_prn(*a, **k)
        finally:
            in_rn[0] = False
    def fake_map(st_in, inp):
        is_d, de = sc_iteration._exact_real_diag_check(st_in.H_qp_dft)
        if st_in.iteration == 0 and is_d:
            Ein, Uin = de, wf.put(np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb)), mesh2x2, P(None, "x", "y"))
        else:
            Ed, Uin = sc_iteration._sc_eigh_bands(st_in.H_qp_dft, kind="native", mesh_xy=mesh2x2, config=inp.config)
            Ein = np.asarray(Ed, float)
        Hout = sc_iteration._band_sharded_add(0.45 * st_in.H_qp_dft, 0.55 * H_tgt, mesh2x2)
        return sc_iteration.SCState(H_qp_dft=Hout, iteration=st_in.iteration + 1, partition=part, outputs=sc_iteration.SCOutputs(sigma_result=SimpleNamespace(sigma_c_at_dft_diag_ev=None), sigma_basis_U=Uin, tail_scissor_fit=None, screening=SimpleNamespace()), input_eigvals_ry=Ein)
    def w_snap(inp, st_out, E_new, *, output_eigensystem=None, **kw):
        per_map.append(cur_cnt[0]); cur_cnt[0] = 0
        assert output_eigensystem is not None and np.array_equal(E_new, np.asarray(output_eigensystem[0], float) * RYD_TO_EV)
    sc_iteration._KSHARD_EIGH_CACHE.clear()
    try:
        with patch.object(qsgw_density, "distributed_eigh_bands", side_effect=c_eigh), patch.object(sc_iteration, "gw_iteration_map", side_effect=fake_map), patch.object(sc_iteration, "_protected_residual_norms", side_effect=t_prn), patch.object(sc_iteration, "_write_sc_eqp_snapshot", side_effect=w_snap), patch.object(sc_iteration, "_sc_edge_ambiguity", return_value=(0, "")), patch.object(sc_iteration, "_record_sc_verdict", lambda *a, **k: None), patch.object(sc_iteration, "_sc_run", return_value=SimpleNamespace(map=lambda _: SimpleNamespace())), patch.object(sc_iteration, "_sc_checkpoint_identity", return_value={"id": "t"}), patch.object(sc_iteration, "_seed_sha256", return_value="sha"), patch("file_io.sigma_checkpoint.write_sigma_checkpoint", return_value=(0, 0.0)):
            _, ev_k = sc_iteration._kshard_eigh_kernels(mesh2x2)
            st_f, rms_h = sc_iteration._run_anderson(sc_iteration.SCState(H_qp_dft=H0, iteration=0, partition=part), inps, max_iter=3, tol_ev=1e-14, history_depth=4, eigvalsh_kshard=ev_k, print_fn=lambda *_: None, dump_dir=None)
    finally:
        sc_iteration._KSHARD_EIGH_CACHE.clear()
    assert per_map == [1, 2, 2, 2] and st_f.H_qp_dft.sharding == face_sh and len(rms_h) == 4

    # 2. Fixed-shape Anderson JIT: 1 compile across 8 iters, resume parity & 0 all-gather of H
    acceleration._ANDERSON_STEP_CACHE.clear(); acceleration._ANDERSON_NORM_CACHE.clear()
    x0_d, tgt_d = wf.put(_rand_herm(rng, nk, nb, 0.25), mesh2x2, P(None, "x", "y")), wf.put(_rand_herm(rng, nk, nb, 0.25), mesh2x2, P(None, "x", "y"))
    rates = np.linspace(0.3, 1.4, nb * nb).reshape(nb, nb); rates_d = wf.put(0.5 * (rates + rates.T)[None].repeat(nk, 0), mesh2x2, P(None, "x", "y"))
    step_k = acceleration._get_anderson_step_kernel(4, (nk, nb, nb), np.complex128, face_sh, has_metric=False)
    res_fn = lambda x: rates_d * (tgt_d - x) + 0.02 * (tgt_d - x) * jnp.abs(tgt_d - x)
    saved = [None]
    def on_ev(st):
        if len(st.res) == 4:
            saved[0] = acceleration.AndersonState(X=wf.put(wf.gather(st.X), mesh2x2, P(None, None, "x", "y")), F=wf.put(wf.gather(st.F), mesh2x2, P(None, None, "x", "y")), head=int(st.head), filled=int(st.filled), x=wf.put(wf.gather(st.x), mesh2x2, P(None, "x", "y")), f=wf.put(wf.gather(st.f), mesh2x2, P(None, "x", "y")), best=None if st.best is None else (wf.put(wf.gather(st.best[0]), mesh2x2, P(None, "x", "y")), wf.put(wf.gather(st.best[1]), mesh2x2, P(None, "x", "y"))), res=tuple(st.res), fallback=bool(st.fallback))
    with patch.object(acceleration, "_get_anderson_step_kernel", return_value=step_k):
        full_a = acceleration.anderson_nojit(res_fn, x0_d, m=4, maxit=6, tol=0.0, entry_sharding=face_sh, on_eval=on_ev)
        assert step_k._cache_size() == 1
        res_a = acceleration.anderson_nojit(res_fn, x0_d, m=4, maxit=6, tol=0.0, entry_sharding=face_sh, resume=lambda: saved[0])
    np.testing.assert_allclose(wf.gather(res_a.x), wf.gather(full_a.x), rtol=1e-13, atol=1e-13)
    # Zero all-gather of matrix in Anderson HLO
    stk_sh = NamedSharding(mesh2x2, P(None, None, "x", "y"))
    hlo_a = acceleration._get_anderson_step_kernel(4, (nk, 16, 16), np.complex128, face_sh, has_metric=True, donate=False).lower(jnp.zeros((4, nk, 16, 16), jnp.complex128, device=stk_sh), jnp.zeros((4, nk, 16, 16), jnp.complex128, device=stk_sh), jnp.zeros((nk, 16, 16), jnp.complex128, device=face_sh), jnp.zeros((nk, 16, 16), jnp.complex128, device=face_sh), jnp.zeros((nk, 16, 16), jnp.complex128, device=face_sh), jnp.zeros((nk, 16, 16), jnp.complex128, device=face_sh), jnp.ones((nk, 16, 16), jnp.float64, device=face_sh), np.int32(0), np.int32(2), np.bool_(False), np.float64(1.0)).compile().as_text()
    assert not any("all-gather(" in ln and f"c128[{nk}," in ln for ln in hlo_a.splitlines())

    # 3. Pre-seeded tangential_k_capacity, matsubara_rule hold pad (+4 eV), density band floor margin
    sc_s = {}; m_sc = SimpleNamespace(tangential_k_capacity=sc_s.setdefault("k", {}), _tangential_carrier_history=sc_s.setdefault("c", {}))
    assert [tangential_store._k_extent(m_sc, {"sector": None}, km, record=True) for km in (40, 42, 41)] == [44, 44, 44]
    mc, hs = [], {}
    with patch("minimax.matsubara_response_rule", side_effect=lambda beta, bw, nu, *, rel_tol: (mc.append(float(bw)) or {"t": np.linspace(0.05, beta - 0.05, 8), "weights": np.ones((len(nu), 8))})):
        for bw in (2.0, 2.1, 2.2):
            enk_m = np.linspace(0.2 - 0.5 * bw, 0.2 + 0.5 * bw, 6)[None]
            w_isdf.matsubara_rule(SimpleNamespace(enk=enk_m, slices=SimpleNamespace(cond=slice(0, 6))), SimpleNamespace(smearing_family="fd", smearing_width_ry=0.05, mu_ry=0.2, f_kn=np.exp(-np.logaddexp(0., 20. * (enk_m - 0.2)))), (0,), rel_tol=1e-5, hold_session=hs)
    assert len(mc) == 1 and mc[0] == pytest.approx(2.0 + 4.0 / RYD_TO_EV, rel=1e-12)
    fl, prev = [], 0
    for nl in (10, 12, 13):
        occ = np.zeros((4, 32)); occ[:, :nl] = 1.0
        prev = qsgw_density.sc_density_active_band_floor(occ, np.full(4, 0.25), 2.0, nb_max=32, previous_floor=prev); fl.append(prev)
    assert fl == [14, 14, 14]

    # 4. Fused _check_sigma_stage catches NaN/Inf in sigma_xc in 1 host sync
    sx = np.broadcast_to(-1.0 * np.eye(nb, dtype=np.complex128), (nk, nb, nb)).copy()
    vh = np.broadcast_to(0.5 * np.eye(nb, dtype=np.complex128), (nk, nb, nb)).copy()
    sxc_bad = sx.copy(); sxc_bad[2, 3, 5] = np.nan
    syncs, real_dg = [0], jax.device_get
    monkeypatch.delenv("LORRAX_SANITY", raising=False); monkeypatch.delenv("LORRAX_ALLOW_NONFINITE_RESULT", raising=False)
    with patch.object(jax, "device_get", side_effect=lambda x: (syncs.__setitem__(0, syncs[0] + 1) or real_dg(x))):
        sc_iteration._check_sigma_stage(SimpleNamespace(sigma_x_kij_ry=wf.put(sx, mesh2x2, P(None, "x", "y")), v_h_kij_ry=wf.put(vh, mesh2x2, P(None, "x", "y")), sigma_xc_kij_ry=wf.put(sx + 0.1 * vh, mesh2x2, P(None, "x", "y"))), print_fn=lambda *_: None)
        assert syncs[0] == 1
        syncs[0] = 0
        with pytest.raises(sanity.NonFiniteResultError, match="Σ_xc"):
            sc_iteration._check_sigma_stage(SimpleNamespace(sigma_x_kij_ry=wf.put(sx, mesh2x2, P(None, "x", "y")), v_h_kij_ry=wf.put(vh, mesh2x2, P(None, "x", "y")), sigma_xc_kij_ry=wf.put(sxc_bad, mesh2x2, P(None, "x", "y"))), print_fn=lambda *_: None)
        assert syncs[0] == 1


# ---------------------------------------------------------------------------
# 6. Wave 12 Part 1 Unit Tests: runtime.chain & compile_ahead_once
# ---------------------------------------------------------------------------

def test_w12_runtime_chain_and_compile_ahead_once(monkeypatch):
    from common import jax_compile_cache as jcc
    from runtime import chain

    # 1. parse_chain_args: --stages + shared -i, per-stage --stage, unknown refusal
    plan1 = chain.parse_chain_args(["-i", "deck.in", "--stages", "kin_ion,dipole,gw,bse"])
    assert plan1 == [("kin_ion", ["-i", "deck.in"]), ("dipole", ["-i", "deck.in"]), ("gw", ["-i", "deck.in"]), ("bse", ["-i", "deck.in"])]
    plan2 = chain.parse_chain_args(["--stage", "gw:-i a.in", "--stage", "bse:-i b.in --n_eig 10"])
    assert plan2 == [("gw", ["-i", "a.in"]), ("bse", ["-i", "b.in", "--n_eig", "10"])]
    with pytest.raises(ValueError, match="Unknown chain stage"):
        chain.parse_chain_args(["--stages", "bogus"])

    # 2. run_chain initializes runtime ONCE, runs stages in order with gc.collect() between, stops on nonzero rc
    inits, ran, gcs = [0], [], [0]
    monkeypatch.setattr(chain, "initialize_communicator_stack", lambda **_kw: inits.__setitem__(0, inits[0] + 1))
    monkeypatch.setattr(gc, "collect", lambda: gcs.__setitem__(0, gcs[0] + 1))
    rc_ok = chain.run_chain([("kin_ion", ["-i", "d.in"]), ("gw", ["-i", "d.in"]), ("bse", ["-i", "d.in"])], init_runtime=True, stage_runner=lambda name, argv: (ran.append((name, argv)) or 0), log_fn=lambda *_: None)
    assert rc_ok == 0 and inits[0] == 1 and gcs[0] == 2 and [r[0] for r in ran] == ["kin_ion", "gw", "bse"]

    ran2 = []
    rc_fail = chain.run_chain([("kin_ion", []), ("gw", []), ("bse", [])], init_runtime=False, stage_runner=lambda name, argv: (ran2.append(name), 7 if name == "gw" else 0)[1], log_fn=lambda *_: None)
    assert rc_fail == 7 and ran2 == ["kin_ion", "gw"]

    # 3. compile_ahead_once deduplicates identical (program, arg_signatures)
    fn = jax.jit(lambda x: x + 2.0)
    arg = jax.ShapeDtypeStruct((8,), jnp.float64)
    jcc._STATE._ahead_once.clear()
    calls, real_ca = [], jcc.compile_ahead
    monkeypatch.setattr(jcc, "compile_ahead", lambda prog, *a: (calls.append(1) or real_ca(prog, *a)))
    f1 = jcc.compile_ahead_once(fn, arg)
    f2 = jcc.compile_ahead_once(fn, jax.ShapeDtypeStruct((8,), jnp.float64))
    f3 = jcc.compile_ahead_once(fn, jax.ShapeDtypeStruct((16,), jnp.float64))
    assert f1 is f2 and f3 is not f1 and len(calls) == 2
    assert f1.result() is not None and f3.result() is not None


# ---------------------------------------------------------------------------
# 7. QSGW / v_q_bispinor / sc_iteration / qsgw_head / aot_memory W7-W8 Parity
# ---------------------------------------------------------------------------

def test_w7_w8_qsgw_hermitize_sc_little_groups_head_wing_and_aot_compile_program(mesh2x2, monkeypatch):
    from file_io import qp_wfn
    from gw import qsgw_head as QH, qsgw_utils as QU, sc_iteration as SI, v_q_bispinor as VB
    from runtime import aot_memory, tiles

    rng = np.random.default_rng(7041)
    nw, nk, nb = 5, 3, 8

    # 1. qsgw_utils._qsgw_build_kernel & _qsgw_on_shell_kernel zero-allgather ppermute
    sig_w, sig_x, pair = wf.cgrand(rng, nw, nk, nb, nb), wf.cgrand(rng, nk, nb, nb), wf.cgrand(rng, 2, nk, nb, nb)
    ilo = rng.integers(0, nw - 1, size=(nk, nb), dtype=np.int32)
    ihi = ilo + 1
    wlo = rng.uniform(0.0, 1.0, size=(nk, nb)).astype(np.complex128)
    whi = 1.0 - wlo
    sw_d, sx_d, pr_d = wf.put(sig_w, mesh2x2, P(None, None, "x", "y")), wf.put(sig_x, mesh2x2, P(None, "x", "y")), wf.put(pair, mesh2x2, P(None, None, "x", "y"))
    ilo_d, ihi_d, wlo_d, whi_d = (wf.put_rep(x, mesh2x2) for x in (ilo, ihi, wlo, whi))
    kg = QU._qsgw_build_kernel(mesh2x2, replicated_output=False)
    A_ref = np.array([[wlo[k, m] * sig_w[ilo[k, m], k, m, :] + whi[k, m] * sig_w[ihi[k, m], k, m, :] for m in range(nb)] for k in range(nk)])
    B_ref = np.stack([np.stack([wlo[k, n] * sig_w[ilo[k, n], k, :, n] + whi[k, n] * sig_w[ihi[k, n], k, :, n] for n in range(nb)], axis=-1) for k in range(nk)])
    M_g = 0.5 * (A_ref + B_ref) + sig_x
    assert wf.rel_err(wf.gather(kg(sw_d, sx_d, ilo_d, ihi_d, wlo_d, whi_d)), 0.5 * (M_g + M_g.conj().swapaxes(-1, -2))) <= 1e-13
    hg = kg.lower(sw_d, sx_d, ilo_d, ihi_d, wlo_d, whi_d).compile().as_text()
    assert "collective-permute" in hg and "all-gather" not in hg
    kos = QU._qsgw_on_shell_kernel(mesh2x2, replicated_output=False)
    M_os = 0.5 * (pair[0] + pair[1]) + sig_x
    assert wf.rel_err(wf.gather(kos(pr_d, sx_d)), 0.5 * (M_os + M_os.conj().swapaxes(-1, -2))) <= 1e-13
    hos = kos.lower(pr_d, sx_d).compile().as_text()
    assert "collective-permute" in hos and "all-gather" not in hos

    # 2. v_q_bispinor._cartesian_tt_results zero-allgather ppermute
    nq, n_mu = 2, 8
    raw_t = {k: (0.5 * (a + a.conj().swapaxes(-1, -2)) if k[0] == k[1] else a) for k in VB.UNIQUE_TILES[1:] for a in (wf.cgrand(rng, nq, n_mu, n_mu),)}
    q_mat, _ = np.linalg.qr(wf.cgrand(rng, 3, 3))
    res_in = [(wf.put(raw_t[k], mesh2x2, P(None, "x", "y")), None) for k in VB.UNIQUE_TILES[1:]]
    full_t = {(a, b): (raw_t[(a, b)] if a <= b else raw_t[(b, a)].conj().swapaxes(-1, -2)) for a in (1, 2, 3) for b in (1, 2, 3)}
    for (vg, _), (i, j) in zip(VB._cartesian_tt_results(res_in, q_mat), VB.UNIQUE_TILES[1:]):
        assert wf.rel_err(wf.gather(vg), sum(np.conj(q_mat[a - 1, i - 1]) * q_mat[b - 1, j - 1] * full_t[(a, b)] for a in (1, 2, 3) for b in (1, 2, 3))) <= 1e-13
    htt = VB._cartesian_tt_rotate_kernel(tuple(r[0].sharding for r in res_in)).lower(wf.put_rep(q_mat.astype(np.complex128), mesh2x2), *(r[0] for r in res_in)).compile().as_text()
    assert "collective-permute" in htt and "all-gather" not in htt

    # 3. sc_iteration._project_on_little_groups batched GPU parity (unitary + antiunitary, multi-chunk)
    nk6, nb8 = 6, 8
    rand_u = lambda: np.linalg.qr(wf.cgrand(rng, nb8, nb8))[0]
    reps = {0: [(0, np.eye(nb8, dtype=np.complex128), False)], 1: [(0, np.eye(nb8, dtype=np.complex128), False), (1, rand_u(), True)], 2: [(j, rand_u(), bool(j % 2)) for j in range(4)], 3: [(j, rand_u(), bool(j >= 3)) for j in range(6)]}
    parents, sym_idx = np.array([0, 1, 2, 3, 2, 1], np.int32), np.array([0, 1, 5, 2, 6, 4], np.int32)
    H_loop = wf.cgrand(rng, nk6, nb8, nb8); H_loop = 0.5 * (H_loop + H_loop.conj().swapaxes(-1, -2))
    monkeypatch.setattr(qp_wfn, "little_group_band_representations", lambda *a, **k: reps)
    inp = SimpleNamespace(sym=SimpleNamespace(sym_matrices=np.zeros((4, 3, 3)), irr_idx_k=parents, sym_idx_k=sym_idx), band_slices=SimpleNamespace(sigma_range=(0, nb8)), wfn=None, mesh_xy=None)
    ref_out, ref_mv = H_loop.copy(), 0.0
    for i, (p, cf) in enumerate(zip(parents.tolist(), (sym_idx >= 4).tolist())):
        grp = reps[p]
        if len(grp) > 1:
            tot = sum((np.conj((np.conj(D) if cf else D).conj().T @ H_loop[i] @ (np.conj(D) if cf else D)) if anti else (np.conj(D) if cf else D).conj().T @ H_loop[i] @ (np.conj(D) if cf else D)) for _, D, anti in grp) / len(grp)
            ref_out[i] = tot; ref_mv = max(ref_mv, float(np.max(np.abs(tot - H_loop[i]))))
    for tb in (tiles.TILE_BYTES, 3 * 16 * nb8 * nb8 * 4):
        monkeypatch.setattr(tiles, "TILE_BYTES", tb)
        go, gm = SI._project_on_little_groups(inp, H_loop, ks=None)
        assert wf.rel_err(go, ref_out) <= 1e-13 and abs(gm - ref_mv) <= 1e-13 * max(ref_mv, 1.0)

    # 4. qsgw_head._head_wing_kernel_face(classes=3, anti=True) hoisted _weighted_stack parity
    nv_h, nk_h, ns_h, nb_h, nb_l, mu_h, no_h = 3, 2, 2, 6, 5, 8, 5
    vh = wf.cgrand(rng, nv_h, nk_h, nb_h, nb_h) * 0.4
    b_mun, k_mun = wf.cgrand(rng, nk_h, ns_h, mu_h, nb_h) * 0.3, wf.cgrand(rng, nk_h, ns_h, mu_h, nb_h) * 0.3
    b_nmu, k_nmu = wf.cgrand(rng, nk_h, nb_h, ns_h, mu_h) * 0.3, wf.cgrand(rng, nk_h, nb_h, ns_h, mu_h) * 0.3
    en_h = np.sort(rng.uniform(-2.0, 2.0, (nk_h, nb_h)), 1); occ_h = np.where(np.arange(nb_h)[None] < 3, 1.0, 0.0)
    om_h = np.array([0.0, 0.3, 0.8, 1.5, 2.4]); cu_h, ca_h = rng.uniform(0.1, 1.0, (3, nk_h)), rng.uniform(0.1, 1.0, (3, nk_h))
    kf_c = QH._head_wing_kernel_face(mesh2x2, nb_logical=nb_l, include_surface=False, mu_block=2, layout="face", classes=3, anti=True)
    Yc, Zc = kf_c(wf.put(vh, mesh2x2, P(None, None, "x", "y")), wf.put(b_mun, mesh2x2, P(None, None, "x", "y")), wf.put(k_mun, mesh2x2, P(None, None, "x", "y")), wf.put(b_nmu, mesh2x2, P(None, "x", None, "y")), wf.put(k_nmu, mesh2x2, P(None, "x", None, "y")), wf.put_rep(en_h, mesh2x2), wf.put_rep(occ_h, mesh2x2), wf.put_rep(np.zeros((nk_h, nb_h)), mesh2x2), wf.put_rep(om_h, mesh2x2), wf.put_rep(np.float64(0.75), mesh2x2), wf.put_rep(np.float64(0.0), mesh2x2), wf.put_rep(np.float64(0.12), mesh2x2), wf.put_rep(cu_h, mesh2x2), wf.put_rep(ca_h, mesh2x2))
    assert wf.gather(Yc).shape == (no_h, 3, nv_h, mu_h) and wf.gather(Zc).shape == (no_h, 3, mu_h, nv_h) and np.all(np.isfinite(wf.gather(Yc)))

    # 5. aot_memory.compile_program, functools.partial & bound-method cache keys
    aot_memory.clear_compiled_cache()
    rep = NamedSharding(mesh2x2, P())
    xs = jax.ShapeDtypeStruct((16,), jnp.float64, sharding=rep)
    scale_add = lambda a, factor=1.0: a * factor + 2.0
    assert aot_memory.compile_program(scale_add, xs, jit_kwargs={"out_shardings": rep, "static_argnames": ("factor",)}, factor=3.0) is aot_memory.compile_program(scale_add, xs, jit_kwargs={"out_shardings": rep, "static_argnames": ("factor",)}, factor=3.0)
    assert aot_memory.cached_compile(partial(scale_add, factor=5.0), xs) is aot_memory.cached_compile(partial(scale_add, factor=5.0), xs)
    class _H:
        def __init__(self, s): self.s = s
        def run(self, a): return a + self.s
    h_obj = _H(7.0)
    assert aot_memory.cached_compile(h_obj.run, xs) is aot_memory.cached_compile(h_obj.run, xs)
    st = aot_memory.compiled_cache_stats()
    assert st["hits"] >= 3 and st["misses"] >= 3 and st["executables"] >= 3


# ==========================================================================
# Source: tests/test_w13_sys_overlap.py
# ==========================================================================
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[2]
HSUITE = ROOT / "tests" / "hsuite"


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _put(arr, mesh: Mesh, spec: P):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def test_cuda_lhs_jit_top_and_nested():
    """CUDA-only LHS activates on top-level/lowered multi-GPU CUDA and compiles cleanly when nested."""
    import distrib_la._panel_matmul as pm
    from distrib_la import cuda_lhs_compiler_options, cuda_lhs_jit, gemm_plan
    from isdf import galerkin, zeta_mubatch

    mesh2 = _mesh_2x2()
    mesh1 = _mesh_1x1()

    # 1. Platform & mesh-size gating: CUDA px>1 ONLY; never ROCm, CPU, or 1x1.
    with patch.object(pm, "mesh_platform", return_value="CUDA"):
        assert cuda_lhs_compiler_options(mesh2) == {
            "xla_gpu_enable_latency_hiding_scheduler": True
        }
        assert cuda_lhs_compiler_options(mesh1) is None
    for plat in ("ROCm", "cpu"):
        with patch.object(pm, "mesh_platform", return_value=plat):
            assert cuda_lhs_compiler_options(mesh2) is None

    rng = np.random.default_rng(1301)
    q, m, k, n = 2, 8, 8, 8
    A_np = rng.standard_normal((q, m, k)) + 1j * rng.standard_normal((q, m, k))
    B_np = rng.standard_normal((q, k, n)) + 1j * rng.standard_normal((q, k, n))
    C_np = rng.standard_normal((q, m, n)) + 1j * rng.standard_normal((q, m, n))
    A = _put(A_np, mesh2, P(None, "x", "y"))
    B = _put(B_np, mesh2, P(None, "x", "y"))
    C = _put(C_np, mesh2, P(None, "x", "y"))
    ref_ab = A_np @ B_np
    ref_abc = ref_ab + C_np

    # 2. Construct plans/kernels under simulated CUDA 2x2 mesh to verify
    #    _CudaLhsJit creation & exact compiler_options, while dropping CUDA-only
    #    options before CPU execution so we exercise the real XLA CPU runtime.
    recorded_opts = []
    real_jit = jax.jit

    def _recording_jit(fn, *args, **kwargs):
        recorded_opts.append(kwargs.get("compiler_options"))
        clean_kwargs = dict(kwargs)
        clean_kwargs.pop("compiler_options", None)
        return real_jit(fn, *args, **clean_kwargs)

    with patch.object(pm, "mesh_platform", return_value="CUDA"), \
            patch.object(pm.jax, "jit", side_effect=_recording_jit):
        plan = gemm_plan(mesh2, m=m, k=k, n=n, nq=q, dtype=np.complex128,
                         alpha=1.0, beta=0.0, layout="face")
        plan_b1 = gemm_plan(mesh2, m=m, k=k, n=n, nq=q, dtype=np.complex128,
                            alpha=1.0, beta=1.0, layout="face")
        galerkin._panel_matmul_kernel.cache_clear()
        pm_k = galerkin._panel_matmul_kernel(mesh2, "N", "N")
        zeta_mubatch._kernel_cache.clear()
        step_fn = zeta_mubatch._face_step_kernel(
            mesh2, Q=2, g_tile=4, with_v=True, inverse=True,
            direct_face=True, need_zt=True, room_hint=1 << 26)

    assert isinstance(plan._fn_no_c, pm._CudaLhsJit)
    assert isinstance(plan._fn_with_c, pm._CudaLhsJit)
    assert isinstance(plan_b1._fn_with_c, pm._CudaLhsJit)
    assert plan._fn_no_c.compiler_options == {
        "xla_gpu_enable_latency_hiding_scheduler": True
    }
    assert isinstance(pm_k, pm._CudaLhsJit)
    assert isinstance(step_fn, pm._CudaLhsJit)
    assert {"xla_gpu_enable_latency_hiding_scheduler": True} in recorded_opts

    try:
        # 2a. matmul_plan (_panel_plan): top-level, .lower(), nested jax.jit, jax.eval_shape
        out_top = np.asarray(plan(A, B))
        np.testing.assert_allclose(out_top, ref_ab, rtol=1e-13, atol=1e-13)

        out_c = np.asarray(plan_b1(A, B, C))
        np.testing.assert_allclose(out_c, ref_abc, rtol=1e-13, atol=1e-13)

        lowered_exec = plan._fn_no_c.lower(A, B).compile()
        np.testing.assert_allclose(np.asarray(lowered_exec(A, B)), ref_ab, rtol=1e-13, atol=1e-13)

        @jax.jit
        def _nested_plan(x, y):
            return plan(x, y)

        np.testing.assert_allclose(np.asarray(_nested_plan(A, B)), ref_ab, rtol=1e-13, atol=1e-13)

        shp = jax.eval_shape(plan._fn_no_c, A, B)
        assert shp.shape == (q, m, n) and shp.dtype == jnp.complex128

        # 2b. galerkin._panel_matmul_kernel: top-level + nested
        np.testing.assert_allclose(np.asarray(pm_k(A, B)), ref_ab, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda x, y: pm_k(x, y))(A, B)),
            ref_ab, rtol=1e-13, atol=1e-13)

        # 2c. zeta_mubatch._face_step_kernel: top-level, .lower(), jax.eval_shape, nested
        F_arr = _put(rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8)),
                     mesh2, P(None, "x", "y"))
        Z_arr = _put(rng.standard_normal((2, 8, 4)) + 1j * rng.standard_normal((2, 8, 4)),
                     mesh2, P(None, "x", "y"))
        v_arr = _put(np.ones((2, 4), dtype=np.complex128), mesh2, P())
        ngk_arr = _put(np.array([4, 4], dtype=np.int32), mesh2, P())
        sl_arr = _put(np.zeros((2, 1), dtype=np.int32), mesh2, P())
        t_arr = _put(np.int32(0), mesh2, P())
        V0 = _put(np.zeros((2, 8, 8), dtype=np.complex128), mesh2, P(None, "x", "y"))
        S0 = _put(np.zeros((2, 8, 1), dtype=np.complex128), mesh2, P(None, ("x", "y"), None))

        eval_out = jax.eval_shape(step_fn, F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0)
        assert len(eval_out) == 3 and eval_out[0].shape == (2, 8, 8)
        comp = step_fn.lower(F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0).compile()
        V_out, S_out, zt_out = comp(F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0)
        assert V_out.shape == (2, 8, 8) and zt_out.shape == (2, 8, 4)

        @jax.jit
        def _nested_step(F_, Z_, v_, ngk_, sl_, t_, V_, S_):
            return step_fn(F_, Z_, v_, ngk_, sl_, t_, V_, S_)

        V_n, _, zt_n = _nested_step(
            F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr,
            _put(np.zeros((2, 8, 8), dtype=np.complex128), mesh2, P(None, "x", "y")),
            _put(np.zeros((2, 8, 1), dtype=np.complex128), mesh2, P(None, ("x", "y"), None)))
        np.testing.assert_allclose(np.asarray(V_n), np.asarray(V_out), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(zt_n), np.asarray(zt_out), rtol=1e-13, atol=1e-13)
    finally:
        galerkin._panel_matmul_kernel.cache_clear()
        zeta_mubatch._kernel_cache.clear()

    # 3. Direct JAX nested-compiler_options proof: raw nested jit with a real
    #    compiler option fails with ValueError, while _CudaLhsJit succeeds both
    #    at top-level and nested inside jax.jit / jax.eval_shape!
    real_opt = {"xla_embed_ir_in_executable": False}
    raw_with_opt = jax.jit(lambda x: x * 2.0, compiler_options=real_opt)
    with pytest.raises(ValueError, match="compiler_options"):
        jax.jit(lambda x: raw_with_opt(x))(jnp.ones((4,)))
    wrapped = pm._CudaLhsJit(lambda x: x * 2.0, real_opt, {})
    np.testing.assert_allclose(np.asarray(wrapped(jnp.ones((4,)))), np.full((4,), 2.0))
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda x: wrapped(x))(jnp.ones((4,)))),
        np.full((4,), 2.0))
    assert jax.eval_shape(wrapped, jax.ShapeDtypeStruct((4,), jnp.float64)).shape == (4,)

    # 4. On ROCm: cuda_lhs_jit returns plain jax.jit (never _CudaLhsJit).
    with patch.object(pm, "mesh_platform", return_value="ROCm"):
        rocm_fn = cuda_lhs_jit(mesh2, lambda x: x + 1)
        assert not isinstance(rocm_fn, pm._CudaLhsJit)


def test_zeta_mubatch_write_dispatched_before_next_read():
    """ZetaG._contract_v_face dispatches write_slab(t) before staging read_tile(t+1)."""
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import PaddedAxis

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1302)
    Q, mu, n_G, g_tile, b = 2, 8, 12, 4, 8
    q_axis = PaddedAxis(logical=Q, carrier=4, divisor=4, name="q")
    g_axis = PaddedAxis(logical=n_G, carrier=n_G, divisor=g_tile, name="g")
    store = ZStore(mesh=mesh2, q_axis=q_axis, mu_pad=mu, g_axis=g_axis, b=b,
                   placement="host")
    Z_full = rng.standard_normal((Q, mu, n_G)) + 1j * rng.standard_normal((Q, mu, n_G))
    store.write_batch(0, _put(Z_full, mesh2, P(None, ("x", "y"), None)))

    F_np = rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    F_dev = _put(F_np, mesh2, P(None, "x", "y"))
    ngk = np.array([10, 12], dtype=np.int32)
    gvecs = np.zeros((Q, 3, n_G), dtype=np.int32)
    zeta = ZetaG(
        store, mesh=mesh2, L_q=F_dev, lu_piv=None, solver_kind="inverse",
        batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=ngk, gvec_components=gvecs, path="/tmp/unused_zeta.h5")

    events = []
    written_tiles = {}
    orig_read = store.read_tile

    def _tracked_read(t):
        events.append(("read", int(t)))
        return orig_read(t)

    class _MockZetaIO:
        retained_previous_write_inputs = 3

        def write_device_scratch(self, name, value):
            return 0

        def write_slab(self, name, arr, *, offset=(0, 0, 0)):
            g0 = int(offset[2])
            events.append(("write", g0 // g_tile))
            written_tiles[g0] = np.asarray(arr).copy()

        def sync_writes(self):
            events.append(("sync", -1))

    v_tab = rng.standard_normal((Q, n_G)) + 1j * rng.standard_normal((Q, n_G))
    keep = np.array([[0], [1]], dtype=np.int32)
    store.read_tile = _tracked_read
    try:
        V_out = np.asarray(zeta.contract_v(v_tab, keep=keep, zeta_io=_MockZetaIO()))
    finally:
        store.read_tile = orig_read

    # Every tile t's write must enter the async lane BEFORE tile t+1 is staged.
    assert events == [
        ("read", 0), ("write", 0),
        ("read", 1), ("write", 1),
        ("read", 2), ("write", 2),
    ]

    # Exact mathematical parity of V and written zeta_q_G.
    zeta_ref = np.einsum("qmn,qng->qmg", F_np, Z_full)
    for q_i in range(Q):
        zeta_ref[q_i, :, ngk[q_i]:] = 0.0
    V_ref = np.einsum("qmg,qg,qng->qmn", np.conj(zeta_ref), v_tab, zeta_ref)
    np.testing.assert_allclose(V_out, V_ref, rtol=1e-13, atol=1e-13)
    zeta_written = np.concatenate([written_tiles[t * g_tile] for t in range(3)], axis=2)
    np.testing.assert_allclose(zeta_written, zeta_ref, rtol=1e-13, atol=1e-13)


def test_parallel_transport_diagonal_and_lm2_parity():
    """link_connection (lm2=dag(lp2[km2])) and link_covariant_derivative_diagonal match general paths to ~1e-14."""
    from functools import partial
    from common.parallel_transport import (
        build_neighbor_table,
        link_connection,
        link_covariant_derivative,
        link_covariant_derivative_diagonal,
        link_stencil,
        make_distributed_band_matmul,
    )
    from file_io import parallel_transport as pt

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1303)
    nb = 8
    bm_ref = make_distributed_band_matmul(mesh2, n_batch_axes=1)
    bm_fast, bm_fast_adj = pt._pt_face_matmuls(mesh2, nb)
    dag_fn = partial(pt._sharded_dagger, mesh=mesh2)

    def _random_unitary_links(nd, nk):
        out = np.empty((nd, nk, nb, nb), dtype=np.complex128)
        for d in range(nd):
            for k in range(nk):
                a = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
                skew = 0.1 * (a - a.conj().T)
                out[d, k] = np.linalg.solve(np.eye(nb) - skew, np.eye(nb) + skew)
        return out

    # Case 1: 5x3x1 (order-4 on x, order-2 on y, COLLAPSED position operator on z!)
    grid = (5, 3, 1)
    nk = 15
    bvec = np.diag([1.1, 1.3, 0.7])
    coords = np.stack(
        np.meshgrid(np.arange(5), np.arange(3), np.arange(1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    stencil = link_stencil(grid, bvec)
    assert stencil.axis_rules == (4, 2, 0)
    plus = build_neighbor_table(coords, grid, stencil.steps)
    links_np = _random_unitary_links(stencil.ndir, nk)
    pos_np = np.zeros((3, nk, nb, nb), dtype=np.complex128)
    z_raw = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    pos_np[2] = 0.5 * (z_raw + np.swapaxes(z_raw.conj(), -1, -2))
    en_np = rng.standard_normal((nk, nb))

    links_s = _put(links_np, mesh2, P(None, None, "x", "y"))
    pos_s = _put(pos_np, mesh2, P(None, None, "x", "y"))
    H_s = pt._diagonal_hamiltonian_fn(mesh2, jnp.complex128)(jnp.asarray(en_np))

    # Connection parity (explicit lm2 reference vs algebraic lm2=dag(lp2[km2]) + panel_matmul + ppermute)
    A_fast = np.asarray(link_connection(
        links_s, plus, stencil, band_matmul=bm_fast,
        collapsed_position=pos_s, dagger_fn=dag_fn))
    A_ref = np.asarray(link_connection(
        links_s, plus, stencil, band_matmul=bm_ref, collapsed_position=pos_s))
    np.testing.assert_allclose(A_fast, A_ref, rtol=1e-13, atol=1e-13)

    # Diagonal covariant derivative parity on BOTH stencil axes (order-4 & order-2) AND collapsed axis
    D_ref = np.asarray(link_covariant_derivative(
        H_s, links_s, plus, stencil, band_matmul=bm_ref, collapsed_position=pos_s))
    D_fast = np.asarray(link_covariant_derivative_diagonal(
        jnp.asarray(en_np), links_s, plus, stencil, mesh=mesh2,
        band_matmul=bm_fast, band_matmul_adj=bm_fast_adj,
        collapsed_position=pos_s, dagger_fn=dag_fn))
    np.testing.assert_allclose(D_fast, D_ref, rtol=1e-13, atol=1e-13)

    # Verify collapsed axis matches exact -i Z_mn (E_n - E_m)
    D_z_analytic = (-1.0j) * pos_np[2] * (en_np[:, None, :] - en_np[:, :, None])
    np.testing.assert_allclose(D_fast[2], D_z_analytic, rtol=1e-13, atol=1e-13)

    # Verify _link_center_tile scales on 148-atom P=16 geometry instead of falling back to hold=False
    fake_mesh16 = SimpleNamespace(size=16, axis_names=("x", "y"), shape={"x": 4, "y": 4})
    t_small, hold_small = pt._link_center_tile(
        fake_mesh16, nbands=3400, nspinor=2, file_nspinor=2,
        ngkmax=18000, n_dir=3, n_centers=9, budget_bytes=None)
    t_gpu, hold_gpu = pt._link_center_tile(
        fake_mesh16, nbands=3400, nspinor=2, file_nspinor=2,
        ngkmax=18000, n_dir=3, n_centers=9, budget_bytes=40.0 * (1 << 30))
    assert (t_small, hold_small) == (1, False)
    assert hold_gpu is True and t_gpu >= 5


def test_parallel_transport_zero_readbacks_and_parity(tmp_path):
    """End-to-end PT on H2- slab skips all 3 readbacks (links, position, velocity) with bit-exact H5 parity."""
    h2_wfn = HSUITE / "fixture" / "WFN.h5"
    if not h2_wfn.is_file():
        pytest.skip("H2- fixture WFN.h5 not present")

    from common.parallel_transport import band_storage_extent, wfn_fingerprint
    from distrib_la import ROUTE_BATCH_RESHARD
    from file_io import parallel_transport as pt
    from file_io.slab_io import SlabIO
    from wfn_loader import WfnLoader

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1304)

    class _DummyReport:
        def heading(self, *_a, **_k):
            pass

        def emit(self, *_a, **_k):
            pass

    with WfnLoader(h2_wfn, mesh=mesh2) as wfn:
        sym = wfn.symmetry()
        nb = int(wfn.nbands)
        nb_pad = band_storage_extent(mesh2, nb)
        nk = int(sym.nk_tot)

        # Synthetic Hermitian velocity & collapsed position on the exact padded layout.
        v_raw = rng.standard_normal((nk, 3, nb, nb)) + 1j * rng.standard_normal((nk, 3, nb, nb))
        v_np = np.zeros((nk, 3, nb_pad, nb_pad), dtype=np.complex128)
        v_np[:, :, :nb, :nb] = 0.5 * (v_raw + np.swapaxes(v_raw.conj(), -1, -2))
        z_raw = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
        pos_np = np.zeros((nk, 3, nb_pad, nb_pad), dtype=np.complex128)
        pos_np[:, 2, :nb, :nb] = 0.5 * (z_raw + np.swapaxes(z_raw.conj(), -1, -2))

        v_dev = _put(v_np, mesh2, P(None, None, "x", "y"))
        pos_dev = _put(pos_np, mesh2, P(None, None, "x", "y"))
        fp = wfn_fingerprint(wfn)
        centers = np.array([np.nan, np.nan, 0.5], dtype=np.float64)

        # 1. Optimized fast path: zero readbacks of links_ibz, collapsed_position_reduced, velocity_dft_cart.
        fast_path = tmp_path / "pt_fast.h5"
        read_datasets = []
        open_modes = []
        orig_read = SlabIO.read_slab
        orig_init = SlabIO.__init__

        def _count_init(self, path, mode="r", *a, **kw):
            if str(path) == str(fast_path):
                open_modes.append(str(mode))
            return orig_init(self, path, mode=mode, *a, **kw)

        def _count_read(self, name, *a, **kw):
            if str(getattr(self, "path", "")) == str(fast_path):
                read_datasets.append(str(name))
            return orig_read(self, name, *a, **kw)

        with patch.object(SlabIO, "__init__", _count_init), \
                patch.object(SlabIO, "read_slab", _count_read):
            kept_pos = pt.initialize_parallel_transport_artifact(
                fast_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                effective_nspinor=int(wfn.nspinor), bispinor=False,
                velocity_dft_kmajor=v_dev, wfn_path=str(h2_wfn),
                wfn_fingerprint=fp, vnl_included=True, rcond=1.0e-10,
                collapsed_position_kmajor=pos_dev,
                collapsed_axis_centers=centers,
                return_position_dir_major=True)
            assert kept_pos is not None
            pt.complete_parallel_transport(
                fast_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                bispinor=False, batched_route=ROUTE_BATCH_RESHARD,
                eigh_backend="auto", rcond=1.0e-10, velocity_only=False,
                atol=5e-4, rtol=5e-3, report=_DummyReport(),
                preloaded_velocity_kmajor=v_dev,
                preloaded_collapsed_position=kept_pos)

        # ZERO readbacks of any dataset from pt_fast.h5, and ZERO mode='r' reopens!
        assert read_datasets == [], f"unexpected PT readbacks: {read_datasets}"
        assert "r" not in open_modes, f"unexpected mode='r' reopen: {open_modes}"
        assert open_modes == ["w", "a", "a"], f"expected [init w, links+conn a, val a], got {open_modes}"

        # 2. Reference disk-readback path (no preloads, forced links readback).
        ref_path = tmp_path / "pt_ref.h5"
        pt.initialize_parallel_transport_artifact(
            ref_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
            effective_nspinor=int(wfn.nspinor), bispinor=False,
            velocity_dft_kmajor=v_dev, wfn_path=str(h2_wfn),
            wfn_fingerprint=fp, vnl_included=True, rcond=1.0e-10,
            collapsed_position_kmajor=pos_dev,
            collapsed_axis_centers=centers)
        with patch("common.gpu_utils.device_budget_bytes", return_value=1.0):
            pt.write_parallel_transport_artifact(
                ref_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                bispinor=False, batched_route=ROUTE_BATCH_RESHARD,
                eigh_backend="auto", rcond=1.0e-10)
        pt.validate_parallel_transport_artifact(
            ref_path, mesh=mesh2, kgrid=wfn.kgrid,
            bvec_cart=np.asarray(wfn.bvec) * float(wfn.blat),
            nbands=nb, atol=5e-4, rtol=5e-3)

    # 3. Full HDF5 dataset & attribute parity between zero-readback fast path and disk-readback ref.
    with h5py.File(fast_path, "r") as ff, h5py.File(ref_path, "r") as fr:
        fast_ds, ref_ds = [], []
        ff.visititems(lambda n, o: fast_ds.append(n) if isinstance(o, h5py.Dataset) else None)
        fr.visititems(lambda n, o: ref_ds.append(n) if isinstance(o, h5py.Dataset) else None)
        assert sorted(fast_ds) == sorted(ref_ds)
        for name in sorted(ref_ds):
            a, b = ff[name][...], fr[name][...]
            assert a.shape == b.shape, (name, a.shape, b.shape)
            if a.size and np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
                scale = float(np.nanmax(np.abs(b))) if np.any(np.isfinite(b)) else 1.0
                scale = scale or 1.0
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * scale, equal_nan=True, err_msg=name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=name)


# ==========================================================================
# Source: tests/test_w16_log_format.py
# ==========================================================================
import types
from unittest.mock import patch

import numpy as np
import pytest

from common import report_blocks as blocks
from common import timing
from common.production_report import ProductionReport, _legacy_message


class JaxRuntimeError(RuntimeError):
    """Stand-in matching JAX's exception class name for Frontier 6092108."""


def test_hyphenated_and_dotted_gate_ids():
    # Live Frontier 6092108 regression: hyphenated GATE id must not truncate at '-'.
    err = JaxRuntimeError(
        "INVALID_ARGUMENT: GATE rocsolver-eigh-workspace: "
        "explicit result has 88946432 B, want 88944640"
    )
    msg = blocks.message_from_exception(err)
    assert msg.kind == "ERROR"
    assert msg.id == "rocsolver-eigh-workspace"
    assert msg.text == "explicit result has 88946432 B, want 88944640"
    rendered = blocks.message_lines(msg)
    assert rendered[0] == (
        "ERROR    explicit result has 88946432 B, want 88944640            "
        "[rocsolver-eigh-workspace]"
    )
    assert all(len(ln) <= blocks.WIDTH for ln in rendered)

    # Dotted, uppercase-hyphenated, and trailing-period forms.
    for raw, want_id, want_text in (
        ("GATE EM-VERTEX-VNL-SETUP: missing projector", "EM-VERTEX-VNL-SETUP", "missing projector"),
        ("GATE foo.bar-v2_1: bad shape; got: 4; want: 8; fix: resize", "foo.bar-v2_1", "bad shape"),
        ("Refused by GATE rocsolver-mapped.", "rocsolver-mapped", ""),
    ):
        m = blocks.message_from_exception(ValueError(raw))
        assert m.id == want_id
        if want_text:
            assert m.text == want_text

    # _legacy_message (warnings.warn / legacy_print path).
    wmsg, quiet = _legacy_message(
        "RuntimeWarning: GATE rocsolver-eigh-workspace: explicit result has 88946432 B"
    )
    assert not quiet and wmsg.id == "rocsolver-eigh-workspace"
    assert wmsg.text == "explicit result has 88946432 B"


def test_exception_in_stage_keeps_out_file_pure_and_streams_exc_to_stdout(tmp_path, capsys):
    from runtime.run_session import RunSession

    runtime = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / "gwjax.out"
    with pytest.raises(JaxRuntimeError):
        with RunSession(runtime, "gw", ProductionReport, str(out), stages=(),
                        driver="gw", purpose="GW quasiparticles"):
            with timing.manual_stage(2, 4, "Screening", name="gw_jax.screening"):
                raise JaxRuntimeError(
                    "INVALID_ARGUMENT: GATE rocsolver-eigh-workspace: "
                    "explicit result has 88946432 B, want 88944640"
                )
    out_lines = out.read_text().splitlines()
    # Permanent .out stays pure QE/BGW/VASP style: zero internal [stage ...] [EXC] lines.
    assert not any("[stage " in ln or "[EXC]" in ln for ln in out_lines)
    assert any(
        ln == "ERROR    explicit result has 88946432 B, want 88944640            [rocsolver-eigh-workspace]"
        for ln in out_lines
    )
    assert out_lines[-1].startswith("LORRAX gw ERROR ")
    assert all(len(ln) <= blocks.WIDTH for ln in out_lines if str(tmp_path) not in ln)
    # Live rank stdout still receives the [EXC] line for harness/teardown diagnostics.
    stdout_txt = capsys.readouterr().out
    assert "[stage " in stdout_txt and "[EXC] JaxRuntimeError:" in stdout_txt


def test_gw_timing_table_default_clean_physics_vs_verbose_breakdown(tmp_path):
    from gw.production_report import GWProductionReport, chi_rule_detail_row, chi_rules_header

    def rec(name, path, inclusive, peak_self=None):
        p_ranks = None if peak_self is None else [peak_self, peak_self * 0.9]
        return {
            "name": name, "path": path, "depth": len(path) - 1, "count": 1,
            "inclusive": float(inclusive), "exclusive": float(inclusive),
            "peak": peak_self, "peak_self": peak_self, "peak_ranks": p_ranks,
            "peak_self_ranks": p_ranks, "host": 4e9, "host_rise": 0,
            "host_ranks": [4e9, 3.5e9], "host_rise_ranks": None,
        }

    records = [
        rec("gw_jax.runtime_stack.mesh", ("gw_jax.runtime_stack.mesh",), 1.5, 1e9),
        rec("gw_jax.imports", ("gw_jax.imports",), 1.0, 1e9),
        rec("gw_jax.startup", ("gw_jax.startup",), 0.5, 1e9),
        rec("gw_jax.isdf", ("gw_jax.isdf",), 20.0, 2e9),
        rec("gw_jax.zeta_fit_chunked", ("gw_jax.isdf", "gw_jax.zeta_fit_chunked"), 14.0, 18e9),
        rec("gw_jax.V_q_compute", ("gw_jax.isdf", "gw_jax.V_q_compute"), 5.0, 10e9),
        rec("gw_jax.screening", ("gw_jax.screening",), 40.0, 3e9),
        rec("spole.bank_setup", ("gw_jax.screening", "spole.bank_setup"), 1.0, 4e9),
        rec("spole.bank", ("gw_jax.screening", "spole.bank"), 22.0, 6e9),
        rec("bank.dispatch.sample_dyson", ("gw_jax.screening", "spole.bank", "bank.dispatch.sample_dyson"), 19.0, 25e9),
        rec("spole.moments", ("gw_jax.screening", "spole.moments"), 4.0, 12e9),
        rec("spole.constructor", ("gw_jax.screening", "spole.constructor"), 8.0, 20e9),
        rec("spole.screening_finalize", ("gw_jax.screening", "spole.screening_finalize"), 3.0, 5e9),
        rec("gw_jax.static_head", ("gw_jax.screening", "gw_jax.static_head"), 1.0, 4e9),
        rec("gw_jax.sigma", ("gw_jax.sigma",), 30.0, 4e9),
        rec("sigma.rule_plan", ("gw_jax.sigma", "sigma.rule_plan"), 2.0, 4e9),
        rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 24.0, 35e9),
        rec("sigma.census", ("gw_jax.sigma", "sigma.census"), 1.0, 4e9),
        rec("gw_jax.kin_ion_load", ("gw_jax.kin_ion_load",), 1.0, 2e9),
        rec("gw_jax.qp_eigh", ("gw_jax.qp_eigh",), 5.0, 6e9),
        rec("gw_jax.output", ("gw_jax.output",), 1.0, 2e9),
    ]
    runtime = types.SimpleNamespace(process_index=0, facts={})

    def render_timings(debug: bool) -> str:
        out = tmp_path / f"t_{int(debug)}.out"
        rep = GWProductionReport(str(out), runtime=runtime, debug=debug, stdout=lambda *a: None)
        with patch("lxkit.memory.run", return_value={"budget": 60e9}):
            rep.timings(records, wall=100.0)
        rep.close()
        return out.read_text()

    default_txt, verbose_txt = render_timings(False), render_timings(True)

    # Default TIMING: crisp physics stages only, zero internal sub-timer jargon.
    for expected in (
        "  setup ", "  ISDF basis and Coulomb metric ", "    zeta ", "    V(q) ",
        "  Screening ", "    Dyson / W ", "    tangential model ", "    head / wing ",
        "  Self-energy ", "  QP eigensolve ", "  total run ",
        "35.00 GB in Self-energy",
    ):
        assert expected in default_txt, f"missing {expected!r} in:\n{default_txt}"
    for plumbing in (
        "spole bank_setup", "spole other", "bank other", "spole constructor",
        "Sigma census", "Sigma rule plan", "runtime bring-up", "other driver work",
    ):
        assert plumbing not in default_txt
    assert all(len(ln) <= blocks.WIDTH for ln in default_txt.splitlines())

    # Verbose TIMING: retains full developer sub-timers.
    for detailed in ("spole bank_setup", "bank dispatch.sample_dyson", "bank other",
                     "spole constructor", "Sigma census", "runtime bring-up"):
        assert detailed in verbose_txt

    # chi0 rules table fits <= 92 cols even with Gauss-Legendre under stage indent (6 + 15).
    line_row = chi_rule_detail_row(
        {"kind": "line", "varpi_ry": 0.05, "freq_max_ry": 1.5, "points": 12,
         "nodes": 8, "sweeps": 1, "target": 1e-6}
    )
    assert 6 + 15 + len(chi_rules_header()) <= blocks.WIDTH
    assert 6 + 15 + len(line_row) <= blocks.WIDTH


def test_bse_htransform_dipole_smoke_and_width(tmp_path):
    """Smoke/import + <= 92-column format checks for bse, htransform, and dipole."""
    import importlib
    import runtime as rt_mod
    from bandstructure.production_report import HTransformProductionReport
    from bse.report_lines import bse_results_lines
    from common.preprocessing_output import PreprocessingProductionReport, dipole_result_rows

    rt_stub = types.SimpleNamespace(
        process_index=0, mesh=None,
        facts={"process_count": 1, "n_devices": 1, "n_local_devices": 1, "backend": "cpu"},
    )
    with patch.object(rt_mod, "initialize_communicator_stack", return_value=rt_stub):
        htransform = importlib.import_module("bandstructure.htransform")
        bse_jax = importlib.import_module("bse.bse_jax")
        dipole_mod = importlib.import_module("psp.get_dipole_mtxels")

    # 1. BSE: settings_rows + results table stay <= 92 cols; schema defaults preserved.
    p = bse_jax._settings_parser()
    assert p.get_default("solver") == "davidson"
    assert p.get_default("davidson_precond") == "exact"
    assert p.get_default("tda") is True and p.get_default("bse") is True
    args = p.parse_args([])
    args.kernel_name, args.kernel_label = "singlet", "D + 2 V - W"
    bse_lines = (
        blocks.settings_lines(bse_jax.settings_rows(args, source=lambda *_: "default"))
        + bse_results_lines(
            np.linspace(1.5, 4.0, 25),
            gap=(2.2, 1, "QP"),
            dipoles=np.ones((25, 3), dtype=np.complex128),
            n_k=8,
            eigenvectors="eigenvectors.h5, 10 states with <0|r|S>",
            roots_file="eigenvalues_b1.dat .. _b3.dat",
            trim=True,
        )
    )
    assert all(len(ln) <= blocks.WIDTH for ln in bse_lines)

    # 2. htransform: report output stays <= 92 cols.
    ht_out = tmp_path / "ht.out"
    ht_rep = HTransformProductionReport(str(ht_out), runtime=rt_stub, debug=False, stdout=lambda *a: None)
    ht_rep.begin(input_file=str(tmp_path / "in"), output_file=str(tmp_path / "b.dat"),
                 energy_source="the WFN's eigenvalues")
    ht_rep.devices(mesh_role="basis axes X x Y")
    ht_rep.results(
        result={"band_start": 0, "nb_keep": 4, "nb_fit": 6,
                "energies_sorted": np.linspace(-0.2, 0.3, 12).reshape(3, 4)},
        enk_sigma_ry=np.linspace(-0.2, 0.4, 18).reshape(6, 3),
        n_val=2, energy_source="the WFN's eigenvalues", written="bandstructure.dat",
    )
    ht_rep.timings([], wall=2.0)
    ht_rep.finish(wall=2.0)
    assert all(len(ln) <= blocks.WIDTH for ln in ht_out.read_text().splitlines()
               if str(tmp_path) not in ln)
    assert callable(htransform.write_bands_to_file)

    # 3. dipole: hyphenated GATE id in _note_parallel_transport_dropped + <= 92-col report.
    d_args = types.SimpleNamespace(parallel_transport_gamma_only=False)
    dipole_mod._note_parallel_transport_dropped(
        d_args, "GATE pt-collapsed-axis-cut: density too large. Fix: shift origin."
    )
    assert d_args.parallel_transport_dropped == "pt-collapsed-axis-cut"
    dip_out = tmp_path / "dipole.out"
    dip_rep = PreprocessingProductionReport(str(dip_out), runtime=rt_stub, debug=False,
                                            stdout=lambda *a: None, driver="dipole",
                                            purpose="dipole and velocity preprocessing")
    dip_rep.begin(input_file=str(tmp_path / "in"))
    dip_rep.devices(mesh_role="band-matrix axes X x Y")
    dip_rep.settings((
        blocks.Setting("velocity", "p + i[V_NL, r]", "default",
                       "q = 0 Cartesian velocity i[H, r] stored in dipole.h5"),
        blocks.Setting("--vnl-mode", "analytic", "default", "analytic derivative of V_NL"),
    ))
    dip_rep.results(dipole_result_rows(
        out_name="dipole.h5", bands="1-20", nk=8,
        velocity="p + i[V_NL, r] = i[H, r]; analytic V_NL derivative",
        vnl="j-resolved, from QE <spinorbit>",
    ))
    dip_rep.timings([("q=0 velocity", 1.5, 4e9)], wall=2.0)
    dip_rep.finish(wall=2.0)
    assert all(len(ln) <= blocks.WIDTH for ln in dip_out.read_text().splitlines()
               if str(tmp_path) not in ln)
