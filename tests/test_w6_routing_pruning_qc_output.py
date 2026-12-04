"""Wave 6 Lane C verification suite: Memo §1 byte-driven routing, W/QP collective
elimination, QC-style output tables, approved pruning, and runtime-to-CLI AST lint.

Runs cleanly on CPU with 4 virtual devices:
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" pytest tests/test_w6_routing_pruning_qc_output.py
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _place(mesh, arr, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(arr, NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


# ---------------------------------------------------------------------------
# 1. Memo §1.1: Analytic byte-driven routing across CUDA, ROCm, and CPU
# ---------------------------------------------------------------------------

def test_analytic_byte_driven_routing_cuda_rocm_cpu_no_hardcoded_sizes(mesh, monkeypatch):
    """Single pure byte-driven rule across CUDA/ROCm/CPU, zero probe compiles, zero disk JSON cache."""
    pm = importlib.import_module("distrib_la.plan")
    pm.reset_routing_decisions()

    # Verify dead disk-JSON cache & throwaway library probe helpers are gone.
    for dead_name in ("_measured_cache_get", "_measured_cache_put", "_library_bytes",
                      "_incumbent", "_agreed", "_valid_costs", "_payload_digest"):
        assert not hasattr(pm, dead_name), f"dead cache/probe helper still present: {dead_name}"

    # Verify ZERO throwaway XLA compiles in _stack_bytes and Plan.mesh_bytes.
    monkeypatch.setattr(pm, "_executable", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("throwaway XLA compile must not run in analytic byte pricing")))
    monkeypatch.setattr(pm, "compiled_bytes", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("compiled_bytes must not run in analytic byte pricing")))

    for platform, provider in (("CUDA", "cusolvermp"), ("ROCM", "elpa"), ("cpu", "scalapack")):
        monkeypatch.setattr(pm, "mesh_platform", lambda _m, p=platform: p)
        monkeypatch.setattr(pm, "resolve_eigh_capacity", lambda *_a, prov=provider, **_k: (prov, None))
        # Avoid vendor library probe on CPU mock for cusolvermp workspace query
        monkeypatch.setattr(pm, "workspace_bytes_per_rank", lambda *_a, **_k: 0)
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()

        room_32g = 32 << 30
        # Full batch (nb >= P=4): stays local-batch whenever workspace fits room.
        pol_2k = pm.plan("eigh", mesh, backend="auto", n=2048, budget_bytes=room_32g, batched_route="auto")
        r_full = pol_2k.stack_route((8, 2048, 2048), np.complex128)
        assert r_full.route == pm.ROUTE_BATCH_RESHARD
        assert r_full.program_bytes <= room_32g

        # Single-matrix (nb=1 < P=4): switches by pure byte threshold (SINGLE_MATRIX_DISTRIBUTE_BYTES = 3 GiB),
        # so float64 crosses at larger n than complex128 without any hardcoded 4096!
        expected_dist = pm.ROUTE_BACKEND_BATCHED if provider == "scalapack" else pm.ROUTE_SCAN
        pol_4k = pm.plan("eigh", mesh, backend="auto", n=4096, budget_bytes=room_32g, batched_route="auto")
        assert pol_4k.stack_route((1, 4096, 4096), np.complex128).route == pm.ROUTE_BATCH_RESHARD
        pol_6k = pm.plan("eigh", mesh, backend="auto", n=6144, budget_bytes=room_32g, batched_route="auto")
        assert pol_6k.stack_route((1, 6144, 6144), np.float64).route == pm.ROUTE_BATCH_RESHARD
        assert pol_6k.stack_route((1, 6144, 6144), np.complex128).route == expected_dist

        # 10k-band overflow (n=12000, complex128 -> local single matrix ~18.4 GiB > 10 GiB room):
        # MUST transition cleanly to distributed whole-mesh provider!
        room_10g = 10 << 30
        pol_12k = pm.plan("eigh", mesh, backend="auto", n=12000, budget_bytes=room_10g, batched_route="auto")
        r_12k = pol_12k.stack_route((4, 12000, 12000), np.complex128)
        assert r_12k.route == expected_dist
        assert r_12k.program_bytes < room_10g


# ---------------------------------------------------------------------------
# 2. Memo §1.2: gflat_memory_model strict TILE_BYTES invariance & no orbit splitting
# ---------------------------------------------------------------------------

def test_gflat_strict_tile_bytes_invariance_and_no_orbit_splitting(mesh):
    from gw.gflat_memory_model import plan_zeta_route_g

    meta = SimpleNamespace(nk_tot=64, nspinor=2, n_rmu=1104, n_rmu_padded=1104, fft_grid=(36, 36, 36))
    kw = dict(
        meta=meta, mesh_xy=mesh, n_q_selected=10, ngkmax=4000, psi_ngkmax=2000,
        fit_nb=200, n_col=400, n_s=36, n_parent=10, orbit_width=12, factor_on_face=True,
    )
    plans = [plan_zeta_route_g(budget_gb=gb, **kw) for gb in (28.0, 31.58, 40.0, 80.0)]
    geoms = [(p.b, p.n_batch, p.r_sub, p.c_out, p.n_blk, p.g_tile) for p in plans]
    assert len(set(geoms)) == 1, f"expected budget-invariant tile geometry, got {geoms}"
    assert plans[0].b >= int(mesh.size) * 12

    # Whole orbits NEVER split even at the maximum crystallographic orbit width c_orb = 48.
    kw_orb48 = dict(kw, orbit_width=48)
    p48 = plan_zeta_route_g(budget_gb=28.0, **kw_orb48)
    assert p48.b >= int(mesh.size) * 48

    # Tight budget steps g_tile / batch down cleanly rather than blowing up.
    p_tight = plan_zeta_route_g(budget_gb=3.0, **kw)
    assert p_tight.g_tile <= plans[0].g_tile


# ---------------------------------------------------------------------------
# 3. Response bank local-batch Dyson/slope/moments/coulomb (ZERO AllGather, <= 1e-12)
# ---------------------------------------------------------------------------

def test_response_bank_distributed_local_batch_zero_allgather_and_fallback(mesh, monkeypatch):
    from lxkit import memory
    rb = importlib.import_module("gw.response_bank")
    resolver = importlib.import_module("distrib_la.resolve")
    od = importlib.import_module("distrib_la._one_device")
    pm = importlib.import_module("distrib_la.plan")

    monkeypatch.setattr(resolver, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(od, "mesh_platform", lambda _m: "ROCM")
    memory.set_budget(128 << 20, linalg="distributed")
    pm.reset_routing_decisions()

    class Ledger:
        live_stages = ()
        cap = 64 << 20
        def at_phase(self):
            pass
        def room_bytes_per_rank(self, concurrent_with=()):
            return self.cap

    ledger = Ledger()
    n, q, pref = 8, 3, 0.25
    rng = np.random.default_rng(17)
    h = np.broadcast_to(np.diag(1.0 + 0.1 * np.arange(n)), (q, n, n)).astype(np.complex128).copy()
    chi = (rng.standard_normal((q, n, n)) + 1j * rng.standard_normal((q, n, n))) * 0.04
    dchi = (rng.standard_normal((q, n, n)) + 1j * rng.standard_normal((q, n, n))) * 0.03
    face = NamedSharding(mesh, P(None, "x", "y"))
    H, C, D = (_place(mesh, a, P(None, "x", "y")) for a in (h, chi, dchi))

    built = rb._response_programs(mesh, n, "distributed", "auto", pref, False, None)
    dyson, moments, lu = built.bind(ledger)
    slope = built.bind_slope(ledger)
    assert lu is None and not isinstance(moments, rb._Decided)

    # Dyson value: local-batch variant, ZERO all-gather in HLO, <= 1e-12 parity.
    prog = dyson.value.resolve(H, C)
    assert isinstance(prog, rb._LocalDysonVariant)
    assert prog.lu.backend == "one_device"
    exe = prog.lower(H, C).compile()
    assert "all-gather" not in exe.as_text()
    assert "all-to-all" in exe.as_text()
    wc_got = prog.finish((H, C), exe(H, C))
    x = pref * (h @ chi @ h)
    wc_ref = h @ np.linalg.solve(np.eye(n)[None] - x, x) @ h
    np.testing.assert_allclose(_gather(wc_got), wc_ref, rtol=1e-12, atol=1e-13)

    # Slope: local-batch variant, ZERO all-gather in HLO, <= 1e-12 parity.
    s_prog = slope.resolve(H, wc_got, D)
    assert isinstance(s_prog, rb._LocalDysonVariant)
    s_exe = s_prog.lower(H, wc_got, D).compile()
    assert "all-gather" not in s_exe.as_text()
    sl_got = s_prog.finish((H, wc_got, D), s_exe(H, wc_got, D))
    w_full = wc_ref + h @ h
    sl_ref = w_full @ (pref * dchi) @ w_full
    np.testing.assert_allclose(_gather(sl_got), sl_ref, rtol=1e-12, atol=1e-13)

    # Charge moments: local-batch when room fits, face fallback when room=0.
    m_prog = moments.resolve(H, C, D)
    assert isinstance(m_prog, rb._LocalDysonVariant)
    m_exe = m_prog.lower(H, C, D).compile()
    assert "all-gather" not in m_exe.as_text()
    m1_g, m3_g = m_prog.finish((H, C, D), m_exe(H, C, D))
    b0, b1 = h @ chi @ h, h @ dchi @ h
    np.testing.assert_allclose(_gather(m1_g), 0.5 * (h @ b0 @ h), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(_gather(m3_g), 0.5 * (h @ (b1 + b0 @ b0) @ h), rtol=1e-12, atol=1e-13)

    ledger.cap = 0
    assert not isinstance(moments.resolve(H, C, D), rb._LocalDysonVariant)

    # Coulomb sqrt under distributed + positive room -> _LocalCoulombProgram + eigh_plan=one_device.
    rb._coulomb_algebra_cached.cache_clear()
    k_room = rb._coulomb_algebra(mesh, n, n - 2, "distributed", 10 << 30)
    assert isinstance(k_room, rb._LocalCoulombProgram)
    assert k_room.eigh_plan.backend == "one_device"

    # Strict diagnostics gate defaults False on production configs and True when debug flag set.
    assert not rb._bank_strict_diagnostics(SimpleNamespace(debug=SimpleNamespace(sigma_freq_debug_output=False)))
    assert rb._bank_strict_diagnostics(SimpleNamespace(debug=SimpleNamespace(sigma_freq_debug_output=True)))


# ---------------------------------------------------------------------------
# 4. Tangential reduction local-batch (ZERO face_matmul, <= 1e-12 parity)
# ---------------------------------------------------------------------------

def test_tangential_reduction_even_and_ordered_local_batch_zero_summa(mesh):
    import distrib_la
    from gw.tangential_execution import face_eigh, face_matmul
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1, shared_real_pole_gates_v1_r3b
    from gw.tangential_reduction import reduce_ordered_tangential_pencil, reduce_tangential_pencil

    rng = np.random.default_rng(2026)
    b, n, half, n_inf = 3, 12, 8, 4
    finite = 2 * half
    side = finite + 2 * n_inf

    # Even pencil
    a_ev = rng.standard_normal((b, side, side)) + 1j * rng.standard_normal((b, side, side))
    g_ev = np.einsum("bik,bjk->bij", a_ev, a_ev.conj()) + 0.5 * np.eye(side)[None]
    h_ev = np.einsum("bik,k,bjk->bij", a_ev, np.linspace(0.5, 4.0, side), a_ev.conj()) + np.eye(side)[None]
    g_ev = 0.5 * (g_ev + g_ev.conj().transpose(0, 2, 1))
    h_ev = 0.5 * (h_ev + h_ev.conj().transpose(0, 2, 1))
    o_ev = rng.standard_normal((b, n, side)) + 1j * rng.standard_normal((b, n, side))
    act_ev = np.ones((b, side), dtype=bool)

    mm_loc = lambda x, y, transa="N", transb="N": jnp.matmul(
        jnp.conj(jnp.swapaxes(x, -1, -2)) if transa == "C" else x,
        jnp.conj(jnp.swapaxes(y, -1, -2)) if transb == "C" else y)
    eigh_loc = lambda x, cut=None: distrib_la.eigh_local(x)

    ref_ev = reduce_tangential_pencil(
        (jnp.asarray(g_ev), jnp.asarray(h_ev), jnp.asarray(o_ev)),
        jnp.asarray(act_ev), eigh=eigh_loc, matmul=mm_loc,
        gates=shared_real_pole_gates_v1_r3b, keep_budget=8, carrier=8,
    )

    face = NamedSharding(mesh, P(None, "x", "y"))
    ep = face_eigh(mesh, side, room=1 << 30, backend="auto")
    mm_calls = [0]
    mm_orig = face_matmul(mesh)

    def counting_mm(*a, **k):
        mm_calls[0] += 1
        return mm_orig(*a, **k)

    got_ev = reduce_tangential_pencil(
        (_place(mesh, g_ev, P(None, "x", "y")),
         _place(mesh, h_ev, P(None, "x", "y")),
         _place(mesh, o_ev, P(None, "x", "y"))),
        _place(mesh, act_ev, P()), eigh=ep.batched, matmul=counting_mm,
        gates=shared_real_pole_gates_v1_r3b, keep_budget=8, matrix_sharding=face, carrier=8,
    )
    assert mm_calls[0] == 0, f"expected 0 face_matmul calls in even local-batch, got {mm_calls[0]}"
    np.testing.assert_allclose(np.asarray(got_ev[0][1]), np.asarray(ref_ev[0][1]), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(got_ev[0][2]), np.asarray(ref_ev[0][2]))
    b_g, b_r = _gather(got_ev[0][0]), np.asarray(ref_ev[0][0])
    p_g, p_r = np.asarray(got_ev[0][1]), np.asarray(ref_ev[0][1])
    a_g = np.asarray(got_ev[0][2])
    for row in range(b):
        w_g = (b_g[row][:, a_g[row]] / (-3.0 - p_g[row, a_g[row]])[None, :]) @ b_g[row][:, a_g[row]].conj().T
        w_r = (b_r[row][:, a_g[row]] / (-3.0 - p_r[row, a_g[row]])[None, :]) @ b_r[row][:, a_g[row]].conj().T
        np.testing.assert_allclose(w_g, w_r, rtol=1e-12, atol=1e-12)

    # Ordered pencil with retain_span=True and tile-interleaved layout (p=2).
    poles_true = np.linspace(0.8, 3.2, 6)
    b_true = (rng.standard_normal((b, n, 6)) + 1j * rng.standard_normal((b, n, 6))) * 0.4
    z_orig = np.linspace(0.2, 1.5, half) + 0.6j
    z_all = np.concatenate([z_orig, -z_orig])
    m_vec = np.concatenate([poles_true, -poles_true])
    V_cols = np.zeros((b, 12, side), dtype=np.complex128)
    O_cols = np.zeros((b, n, side), dtype=np.complex128)
    for row in range(b):
        q_dir = rng.standard_normal((12, half)) + 1j * rng.standard_normal((12, half))
        for j in range(half):
            V_cols[row, :, j] = q_dir[:, j] / (z_orig[j] - m_vec)
            V_cols[row, :, half + j] = q_dir[:, j] / (-z_orig[j] - m_vec)
        q_inf = rng.standard_normal((12, n_inf)) + 1j * rng.standard_normal((12, n_inf))
        V_cols[row, :, finite:finite + n_inf] = q_inf
        V_cols[row, :, finite + n_inf:] = q_inf * m_vec[:, None]
        O_cols[row] = np.concatenate([b_true[row], b_true[row]], axis=-1) @ V_cols[row]
    G_p = np.einsum("bki,k,bkj->bij", V_cols.conj(), 1.0 / m_vec, V_cols)
    H_p = np.einsum("bki,bkj->bij", V_cols.conj(), V_cols)
    G_p = 0.5 * (G_p + G_p.conj().transpose(0, 2, 1))
    H_p = 0.5 * (H_p + H_p.conj().transpose(0, 2, 1))
    pts_p = np.broadcast_to(z_all[None, :], (b, finite)).copy()
    act_p = np.ones((b, side), dtype=bool)

    def _interleave(arr, sizes, p, axis):
        ax = axis % arr.ndim
        pre, post = arr.shape[:ax], arr.shape[ax + 1:]
        edges = np.concatenate(([0], np.cumsum(sizes)))
        parts = [np.take(arr, range(edges[i], edges[i + 1]), axis=ax).reshape(*pre, p, sizes[i] // p, *post)
                 for i in range(len(sizes))]
        return np.concatenate(parts, axis=ax + 1).reshape(*pre, sum(sizes), *post)

    sizes4 = (half, half, n_inf, n_inf)
    G_i = _interleave(_interleave(G_p, sizes4, 2, -2), sizes4, 2, -1)
    H_i = _interleave(_interleave(H_p, sizes4, 2, -2), sizes4, 2, -1)
    O_i = _interleave(O_cols, sizes4, 2, -1)
    pts_i = _interleave(pts_p, (half, half), 2, -1)
    act_i = _interleave(act_p, sizes4, 2, -1)

    ref_ord = reduce_ordered_tangential_pencil(
        (jnp.asarray(G_p), jnp.asarray(H_p), jnp.asarray(O_cols), jnp.asarray(pts_p)),
        jnp.asarray(act_p), eigh=eigh_loc, matmul=mm_loc,
        gates=shared_real_pole_gates_ordered_v1, keep_budget=8, retain_span=True, carrier=8,
    )
    mm_calls[0] = 0
    got_ord = reduce_ordered_tangential_pencil(
        (_place(mesh, G_i, P(None, "x", "y")), _place(mesh, H_i, P(None, "x", "y")),
         _place(mesh, O_i, P(None, "x", "y")), _place(mesh, pts_i, P())),
        _place(mesh, act_i, P()), eigh=ep.batched, matmul=counting_mm,
        gates=shared_real_pole_gates_ordered_v1, keep_budget=8, retain_span=True,
        matrix_sharding=face, carrier=8,
    )
    assert mm_calls[0] == 0
    np.testing.assert_allclose(np.asarray(got_ord[1][1]), np.asarray(ref_ord[1][1]), rtol=1e-12, atol=1e-12)
    coeff_g = _gather(got_ord[3])
    c_g = _gather(got_ord[1][0])
    for row in range(b):
        np.testing.assert_allclose(O_i[row] @ coeff_g[row], c_g[row, :, :coeff_g.shape[-1]], rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. gw_jax QP fast-path under linalg=distributed (ZERO AllReduce)
# ---------------------------------------------------------------------------

def test_gw_jax_qp_host_fast_path_under_distributed_and_audit_override(mesh):
    import sys
    import runtime
    from distrib_la import Plan

    fake_stack = SimpleNamespace(mesh=mesh, facts={})
    if "gw.gw_jax" in sys.modules:
        gw_jax = sys.modules["gw.gw_jax"]
    else:
        with patch.object(runtime, "initialize_communicator_stack", return_value=fake_stack):
            gw_jax = importlib.import_module("gw.gw_jax")
    _diagonalize_qp_hamiltonian = gw_jax._diagonalize_qp_hamiltonian

    Plan.reset_routing_decisions()
    nk, nb = 8, 16
    rng = np.random.default_rng(99)
    kin = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    sig = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    kin = 0.5 * (kin + kin.conj().transpose(0, 2, 1))
    sig = 0.5 * (sig + sig.conj().transpose(0, 2, 1))

    kin_rep = _place(mesh, kin, P())
    sig_rep = _place(mesh, sig, P())
    wfn = SimpleNamespace(kgrid=(2, 2, 2), kpoints=np.zeros((nk, 3)))
    stages = SimpleNamespace(result=lambda _s: None)
    cfg_dist = SimpleNamespace(
        sc=SimpleNamespace(eigh="distributed"),
        debug=SimpleNamespace(write_wfn_h5=False),
    )

    # Under linalg=distributed (sc.eigh='distributed'), nb=16 MUST use host LAPACK
    # for BOTH replicated and 2D-sharded P(None,'x','y') sigma_total (wiping out
    # 1,867 AllReduce collectives!).
    sig_sharded = _place(mesh, sig, P(None, "x", "y"))
    for sig_in in (sig_rep, sig_sharded):
        Plan.reset_routing_decisions()
        with patch("gw.sc_iteration.qp_eigh", side_effect=AssertionError("must not call distributed qp_eigh for nb<=128")):
            E_got, U_got, _ = _diagonalize_qp_hamiltonian(
                band_slices=None, config=cfg_dist, input_dir="", kin_ion=kin_rep,
                mesh_xy=mesh, print0=lambda *a, **k: None, qp_solver=None,
                sigma_total=sig_in, wfn=wfn, sc_result=None, stages=stages,
            )
        assert isinstance(E_got, np.ndarray) and isinstance(U_got, np.ndarray)
        H_ref = 0.5 * ((kin + sig) + (kin + sig).conj().transpose(0, 2, 1))
        E_ref, _ = np.linalg.eigh(H_ref)
        np.testing.assert_allclose(E_got, E_ref, rtol=1e-13, atol=1e-13)
        resid = np.max(np.abs(np.einsum("kij,kjm->kim", H_ref, U_got) - U_got * E_got[:, None, :]))
        assert resid < 1e-12
        assert any(d.stage == "gw_jax.qp_bands" and d.route == "replicated" for d in Plan.routing_decisions())

    # Explicit audit override (force_distributed_eigh=True) MUST delegate to qp_eigh.
    cfg_force = SimpleNamespace(
        sc=SimpleNamespace(eigh="distributed", force_distributed_eigh=True),
        debug=SimpleNamespace(write_wfn_h5=False),
    )
    called = []
    def fake_qp_eigh(H, **_k):
        called.append(H.shape)
        return E_ref, U_got

    with patch("gw.sc_iteration.qp_eigh", side_effect=fake_qp_eigh):
        _diagonalize_qp_hamiltonian(
            band_slices=None, config=cfg_force, input_dir="", kin_ion=kin_rep,
            mesh_xy=mesh, print0=lambda *a, **k: None, qp_solver=None,
            sigma_total=sig_rep, wfn=wfn, sc_result=None, stages=stages,
        )
    assert called == [(nk, nb, nb)]


# ---------------------------------------------------------------------------
# 6. Quantum-chemistry-style MEMORY & ROUTING PLAN & ROUTING SUMMARY tables
# ---------------------------------------------------------------------------

def test_qc_style_memory_and_routing_tables_width_and_content():
    from common.report_blocks import WIDTH, heading
    from distrib_la import Plan
    from gw.production_report import memory_budget_table_lines, routing_decisions_table_lines

    # Standard Spinor-Si run: all dense ops local-batch / replicated.
    lines_si, routes_si = memory_budget_table_lines(
        nk=64, nq_irr=10, nb_sigma=16, nb_chi=200, n_mu=1104, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=31.58 * (1 << 30), linalg="distributed",
        platform="CUDA", ngkmax=4000,
    )
    text_si = "\n".join(heading("Memory & routing plan") + lines_si)
    for ln in lines_si:
        assert len(ln) <= WIDTH, f"line exceeds {WIDTH} cols ({len(ln)}): {ln!r}"
    assert "peak bottleneck" in text_si
    assert "O(1)" in text_si and "O(sqrt(P))" in text_si
    assert all(r["route"] in ("local-batch", "replicated") for r in routes_si)

    # 10k-band overflow: all dense ops transition cleanly to distributed-face.
    lines_10k, routes_10k = memory_budget_table_lines(
        nk=64, nq_irr=16, nb_sigma=512, nb_chi=10000, n_mu=12000, nspinor=2,
        mesh_shape=(4, 4), budget_bytes=31.58 * (1 << 30), linalg="distributed",
        platform="ROCM", ngkmax=20000,
    )
    for ln in lines_10k:
        assert len(ln) <= WIDTH, f"line exceeds {WIDTH} cols ({len(ln)}): {ln!r}"
    assert all(r["route"] == "distributed-face" for r in routes_10k)

    # Realized routing summary table formatting.
    Plan.reset_routing_decisions()
    Plan.record_routing_decision(
        stage="bank.dispatch.sample_dyson", op="value", shape="(10, 1104, 1104) complex128",
        workspace_bytes=725 << 20, room_bytes=30 << 30, route="local-batch",
        reason="ws 725.0 MiB <= room 30720.0 MiB", platform="CUDA",
    )
    Plan.record_routing_decision(
        stage="gw_jax.qp_bands", op="qp_eigh", shape="(64, 16, 16) complex128",
        workspace_bytes=1 << 20, room_bytes=None, route="replicated",
        reason="nb=16 <= 128 host LAPACK", platform="CUDA",
    )
    summary_lines = routing_decisions_table_lines(Plan.routing_decisions())
    assert len(summary_lines) == 4  # header + rule + 2 rows
    for ln in summary_lines:
        assert len(ln) <= WIDTH, f"summary line exceeds {WIDTH} cols ({len(ln)}): {ln!r}"


# ---------------------------------------------------------------------------
# 7. Approved pruning & runtime-to-CLI import AST lint
# ---------------------------------------------------------------------------

def test_approved_pruning_removed_dead_modules_and_preserves_live_apis():
    import ast
    import minimax
    import file_io
    from gw import head_correction

    for dead_rel in (
        "src/file_io/host_tile_store.py",
        "src/file_io/read_bgw_vcoul.py",
        "services/minimax/src/minimax/frequency_fit.py",
        "services/minimax/src/minimax/sector.py",
        "services/minimax/src/minimax/analytic_laplace.py",
        "services/minimax/src/minimax/analytic_sine.py",
    ):
        assert not (REPO / dead_rel).exists(), f"dead file still exists: {dead_rel}"

    # Dead minimax exports removed.
    for sym in ("response_bank_rule", "positive_reciprocal", "odd_reciprocal",
                "fit_damped_reciprocal", "DampedReciprocalFit"):
        assert not hasattr(minimax, sym), f"dead minimax symbol still exported: {sym}"

    # Active crossing, non-crossing, and imaginary-axis minimax APIs remain intact and executable.
    for live_sym in ("serve", "response_laplace_rule", "response_group_rules",
                     "response_imaginary_rule", "analytic_box_rule",
                     "analytic_line_box_rule", "damped_line_rule",
                     "matsubara_response_rule", "augment_odd_laplace"):
        assert hasattr(minimax, live_sym), f"active minimax symbol missing: {live_sym}"
    q_nc = minimax.serve(family="noncrossing", target="inverse", range_value=50.0, error_bound=1e-6, n_max=32)
    assert q_nc.nodes.size > 0 and q_nc.max_error <= 1e-6
    r_lap = minimax.response_laplace_rule(1.0, 20.0, np.array([0.0 + 0.5j, 0.2 + 0.8j]), rel_tol=1e-6)
    assert r_lap["t"].size > 0
    r_im = minimax.response_imaginary_rule(0.1, 10.0, np.array([0.5 + 0.5j, 1.5 + 0.5j]), rel_tol=1e-6)
    assert r_im["t"].size > 0
    r_box = minimax.analytic_box_rule((-2.0, 2.0, 0.5, 0.5), 1e-5)
    assert r_box.times.size > 0 and r_box.sup_error <= 1e-5
    r_line = minimax.analytic_line_box_rule((-2.0, 2.0, 0.5, 0.5), 1e-5)
    assert r_line.times.size > 0 and r_line.sup_error <= 1e-5
    r_damp = minimax.damped_line_rule(10.0, 0.5, rel_tol=1e-5)
    assert r_damp["t"].size > 0

    # Active file_io re-export from vcoul service remains intact.
    assert callable(file_io.read_bgw_vcoul)
    assert callable(file_io.fill_v_grid_for_q)

    # Superseded _fold_photon_q0_response removed, _fold_photon_q0_from_yw intact.
    assert not hasattr(head_correction, "_fold_photon_q0_response")
    assert hasattr(head_correction, "_fold_photon_q0_from_yw")

    # Legacy fh_interp re-exports removed from bandstructure.htransform (AST check avoids
    # triggering CLI driver initialize_communicator_stack on host-FFI-free CPU test runs).
    ht_src = (REPO / "src/bandstructure/htransform.py").read_text(encoding="utf-8")
    ht_tree = ast.parse(ht_src)
    ht_names = set()
    for node in ast.walk(ht_tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                ht_names.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ht_names.add(node.name)
    for legacy in ("f_transform_eigs", "outer_r_shell_mask",
                   "resolve_local_vbm_index", "select_active_eigenpairs",
                   "validate_centroid_subset_idx"):
        assert legacy not in ht_names, f"legacy re-export still in htransform.py: {legacy}"

    # Runtime-to-CLI AST lint passes cleanly.
    spec = importlib.util.spec_from_file_location(
        "test_runtime_cli_imports", REPO / "tools/lint/test_runtime_cli_imports.py")
    lint_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint_mod)
    lint_mod.test_no_runtime_to_cli_imports()
    lint_mod.test_scanner_catches_banned_and_top_level_cli_imports()
