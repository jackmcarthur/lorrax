"""Unit tests for R2-B1 deliverables (HL-PPM P0-1/P0-2/P1-1, screening P0-3, strangler split).

Covers:
  1. [P0-1] Jitted sharded allocators for ``R_res_4d`` / ``Wst_res_3d`` / ``V_core_acc``
     and tightened ``tools/lint/test_no_replicated_nb2.py`` catching eager host-Python
     ``with_sharding_constraint(jnp.zeros(...))`` including ``mu_pad`` extents.
  2. [P0-2] Constant XLA compile count across variable ``ngk_per_q`` in live-zeta
     ``ZetaG.materialize_1q_zeta`` and ``build_hl_ppm_poles``, with ``<= 1e-14`` parity
     against exact per-q reference and disk-like constant-width readers.
  3. [P0-3] ``_on_probe_q`` exception unwind in ``compute_screening_host_staged`` deletes
     live GPU arrays (``W0_q``, ``V_c``) and propagates the original exception without
     ``UnboundLocalError``.
  4. [P1-1] Single upfront tier decision for HL-PPM pole stores (1 ``host_bytes_per_process``
     probe + 1 ``all_gather_processes`` barrier, zero mixed host/disk split under
     ``MemAvailable`` drift) AND hoisted per-q metadata H2D in host-streamed zeta mode
     (``O(1)`` vs ``O(n_tiles^2)`` H2D calls per q-point with bit-exact parity).
  5. Strangler consolidation parity: ``gw._screening_plan`` / ``gw._screening_io``
     re-exports, monkeypatch seams, pooled ``ScreeningSlabSession``, and
     ``Prefetched1QSlabReader`` bit-exactness.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

NS = types.SimpleNamespace
REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need 4 CPU devices, found {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_synthetic_hl_problem(
    mesh: Mesh,
    *,
    ngk_per_q: list[int],
    mu_pad: int = 16,
    g_tile: int = 8,
    seed: int = 202612,
):
    """Build a small self-consistent multi-q synthetic HL-PPM system with variable ngk_per_q."""
    from common.collectives import device_put_process_local
    from gw.compute_vcoul import compute_v_q_per_G
    from symmetry_maps.unfold_load import QirrOperator

    rng = np.random.default_rng(seed)
    nq = len(ngk_per_q)
    max_ngk = max(ngk_per_q)
    n_tiles_store = (max_ngk + g_tile - 1) // g_tile
    ng_store_pad = n_tiles_store * g_tile
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    a = 10.0
    avec = a * np.eye(3, dtype=np.float64)
    bvec = (2.0 * np.pi / a) * np.eye(3, dtype=np.float64)
    bdot = bvec @ bvec.T
    vol = float(abs(np.linalg.det(avec)))

    # Distinct integer G-vectors sorted by |G|^2 so every q's sphere has unique valid vectors.
    g_all = []
    for gx in range(-3, 4):
        for gy in range(-3, 4):
            for gz in range(-3, 4):
                g_all.append((gx, gy, gz))
    g_all.sort(key=lambda g: (g[0] ** 2 + g[1] ** 2 + g[2] ** 2, g))
    g_pool = np.asarray(g_all[:max_ngk], dtype=np.int32)
    assert g_pool.shape == (max_ngk, 3)

    gvec_components = np.zeros((nq, 3, max_ngk), dtype=np.int32)
    for iq, ng_q in enumerate(ngk_per_q):
        gvec_components[iq, :, :ng_q] = g_pool[:ng_q].T

    # Simple kgrid (nq, 1, 1) with integer kvecs [0, 1, ..., nq - 1]
    kgrid = (nq, 1, 1)
    kvecs_ints = np.zeros((nq, 3), dtype=np.int32)
    kvecs_ints[:, 0] = np.arange(nq, dtype=np.int32)
    q_fracs = kvecs_ints.astype(np.float64) / np.asarray(kgrid, dtype=np.float64)[None, :]

    # Random Z_tiles (nq, mu_pad, ng_store_pad) and identity B factor (rank_truncate).
    Z_store_np = (
        rng.standard_normal((nq, mu_pad, ng_store_pad))
        + 1j * rng.standard_normal((nq, mu_pad, ng_store_pad))
    ) / np.sqrt(mu_pad)
    # Build SPD V_q and negative-definite Wc0_q = V_q @ chi_mu @ V_q from exact Z[:, :, :ng_q].
    V_all = np.zeros((nq, mu_pad, mu_pad), dtype=np.complex128)
    W0_all = np.zeros((nq, mu_pad, mu_pad), dtype=np.complex128)
    ecut_ry = 50.0
    for iq, ng_q in enumerate(ngk_per_q):
        gv_q = g_pool[:ng_q]
        vq = compute_v_q_per_G(
            q_fracs[iq : iq + 1], gv_q.T[None],
            bvec=bvec, cell_volume=vol, sys_dim=3, vcoul_cutoff_ry=ecut_ry, bdot=bdot,
        )[0]
        Z_q = Z_store_np[iq, :, :ng_q]  # (mu_pad, ng_q)
        V_q = (Z_q * vq[None, :]) @ Z_q.conj().T + 0.05 * np.eye(mu_pad)
        V_q = 0.5 * (V_q + V_q.conj().T)
        # Small negative-definite chi^mu so epsinv - I is physical and non-trivial.
        H_rand = rng.standard_normal((mu_pad, mu_pad)) + 1j * rng.standard_normal((mu_pad, mu_pad))
        chi_mu = -0.02 * (H_rand @ H_rand.conj().T) / mu_pad
        Wc0_q = V_q @ chi_mu @ V_q
        Wc0_q = 0.5 * (Wc0_q + Wc0_q.conj().T)
        V_all[iq] = V_q
        W0_all[iq] = V_q + Wc0_q

    fft_grid = (16, 16, 16)
    rho_box = np.zeros(fft_grid, dtype=np.complex128)
    rho_box[0, 0, 0] = 8.0
    rho_box[1, 0, 0] = rho_box[-1, 0, 0] = 1.2
    rho_box[0, 1, 0] = rho_box[0, -1, 0] = 0.8

    V_op = QirrOperator.whole_zone(device_put_process_local(V_all, face_sh))
    W0_op = QirrOperator.whole_zone(device_put_process_local(W0_all, face_sh))
    rho_dev = device_put_process_local(rho_box, rep)

    wfn = NS(avec=avec, bvec=bvec, blat=1.0, cell_volume=vol, num_electrons=8.0, ecutwfc_ry=ecut_ry)
    sym = NS(trs_allowed=False, kvecs_asints=kvecs_ints)
    meta = NS(
        kgrid=kgrid, nk_tot=nq, n_rmu=mu_pad, cell_volume=vol, sys_dim=3,
        fft_grid=fft_grid, mu_active_mask=np.ones(mu_pad, dtype=bool),
        mu_solve_extent=mu_pad, mu_basis=None,
    )
    from gw.gw_config import ComputeMode
    cfg = NS(
        do_screened=True, sys_dim=3, compute_mode=ComputeMode.HL_PPM,
        ppm=NS(omega_p=20.0, invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=ecut_ry, screened_coulomb_cutoff=None, mc_average_vcoul_body=False),
    )

    _mu_pad_store = int(mu_pad)

    class _FakeZStore:
        Q = nq
        mu_pad = _mu_pad_store
        n_tiles = n_tiles_store
        _read_layout = "q"

        def __init__(self, gt: int):
            self.g_tile = gt

        def read_tile(self, t: int, q_idx: int = 0):
            sl = Z_store_np[q_idx : q_idx + 1, :, t * self.g_tile : (t + 1) * self.g_tile]
            return device_put_process_local(sl, mush_sh)

        def close(self):
            pass

    from isdf.zeta_mubatch import ZetaG
    B_id = np.broadcast_to(np.eye(mu_pad, dtype=np.complex128)[None], (nq, mu_pad, mu_pad)).copy()
    live_zeta = ZetaG(
        _FakeZStore(g_tile),
        mesh=mesh,
        L_q=device_put_process_local(B_id, face_sh),
        lu_piv=None,
        solver_kind="rank_truncate",
        batched_route="face",
        n_rmu_solve=mu_pad,
        n_rmu=mu_pad,
        mu_basis=None,
        ngk_per_q=np.asarray(ngk_per_q, dtype=np.int32),
        gvec_components=gvec_components,
        path="/tmp/dummy_r2_b1.h5",
    )

    class _FakeDiskZetaLoader:
        """Disk-like constant-width reader matching zeta_q.h5 semantics."""

        n_q_on_disk = nq

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def ngk_valid(self, q):
            return np.asarray([ngk_per_q[int(i)] for i in q], dtype=np.int32)

        def gvecs(self, q):
            out = np.zeros((len(q), max_ngk, 3), dtype=np.int32)
            for idx, qi in enumerate(q):
                n_i = ngk_per_q[int(qi)]
                out[idx, :n_i] = g_pool[:n_i]
            return out

        def read_zeta_G_slab(self, q_offset: int, q_count: int, mu_offset: int, mu_count: int, mesh):
            qi = int(q_offset)
            arr = np.zeros((1, mu_count, max_ngk), dtype=np.complex128)
            n_i = ngk_per_q[qi]
            arr[0, :, :n_i] = Z_store_np[qi, mu_offset : mu_offset + mu_count, :n_i]
            return device_put_process_local(arr, mush_sh)

    return NS(
        V_op=V_op, W0_op=W0_op, rho_dev=rho_dev, V_all=V_all, W0_all=W0_all,
        Z_store_np=Z_store_np, g_pool=g_pool, q_fracs=q_fracs, bvec=bvec, vol=vol,
        wfn=wfn, sym=sym, meta=meta, cfg=cfg,
        live_zeta=live_zeta, disk_zeta=_FakeDiskZetaLoader(),
    )


# ---------------------------------------------------------------------------
# 1. [P0-1] Jitted sharded allocators + tightened nb2 lint
# ---------------------------------------------------------------------------


def test_r2_p0_1_jitted_sharded_allocators_and_tightened_lint(tmp_path):
    """Verify P0-1 jitted sharded allocators in hl_ppm and tightened eager-wsc lint."""
    from gw.hl_ppm import (
        _get_zero_hl_resident_outputs_program,
        _get_zero_v_core_1q_program,
    )

    mesh = _mesh_2x2()
    K, n_q, mu_pad = 6, 3, 16

    v_core = _get_zero_v_core_1q_program(mesh, mu_pad)()
    assert v_core.shape == (1, mu_pad, mu_pad)
    assert v_core.dtype == jnp.complex128
    assert v_core.sharding.spec == P(None, "x", "y")
    assert len(v_core.addressable_shards) == 4
    for sh in v_core.addressable_shards:
        assert sh.data.shape == (1, mu_pad // 2, mu_pad // 2)
    assert float(np.max(np.abs(np.asarray(jax.device_get(v_core))))) == 0.0
    v_core.delete()

    R_res, Wst_res = _get_zero_hl_resident_outputs_program(mesh, K, n_q, mu_pad)()
    assert R_res.shape == (K, n_q, mu_pad, mu_pad)
    assert Wst_res.shape == (n_q, mu_pad, mu_pad)
    assert R_res.sharding.spec == P(None, None, "x", "y")
    assert Wst_res.sharding.spec == P(None, "x", "y")
    for sh in R_res.addressable_shards:
        assert sh.data.shape == (K, n_q, mu_pad // 2, mu_pad // 2)
    for sh in Wst_res.addressable_shards:
        assert sh.data.shape == (n_q, mu_pad // 2, mu_pad // 2)
    assert float(np.max(np.abs(np.asarray(jax.device_get(R_res))))) == 0.0
    assert float(np.max(np.abs(np.asarray(jax.device_get(Wst_res))))) == 0.0
    R_res.delete()
    Wst_res.delete()

    # Verify tightened AST lint catches eager host-Python with_sharding_constraint(jnp.zeros(...))
    # including mu_pad, passes traced @jax.jit / @partial(jax.jit, out_shardings=...), and
    # reports zero hits on src/gw/hl_ppm.py.
    sys.path.insert(0, str(REPO_ROOT / "tools" / "lint"))
    try:
        import test_no_replicated_nb2 as nb2_lint
    finally:
        sys.path.remove(str(REPO_ROOT / "tools" / "lint"))

    assert nb2_lint._replicated_nb2_hits(REPO_ROOT / "src" / "gw" / "hl_ppm.py", root=REPO_ROOT) == []

    eager_bad = tmp_path / "eager_wsc.py"
    eager_bad.write_text(
        "import jax\n"
        "import jax.numpy as jnp\n"
        "from jax.sharding import NamedSharding, PartitionSpec as P\n"
        "def f(mesh, K, n_q, mu_pad):\n"
        "    sh = NamedSharding(mesh, P(None, None, 'x', 'y'))\n"
        "    return jax.lax.with_sharding_constraint(jnp.zeros((K, n_q, mu_pad, mu_pad)), sh)\n",
        encoding="utf-8",
    )
    hits = nb2_lint._replicated_nb2_hits(eager_bad, root=tmp_path)
    assert len(hits) == 1 and "c:unsharded-alloc" in hits[0]


# ---------------------------------------------------------------------------
# 2. [P0-2] Constant compile count across variable ngk_per_q + exact parity
# ---------------------------------------------------------------------------


def test_r2_p0_2_live_zeta_constant_compile_count_and_exact_parity():
    """Variable ngk_per_q compiles hl_1q_zeta_zero, hl_1q_zeta_upd, and pad_filter ONCE (O(1))
    and matches disk-like constant-width zeta to <= 1e-14."""
    from common.collectives import gather_to_host
    from gw.hl_ppm import _get_pad_filter_zeta_program, build_hl_ppm_poles
    from isdf.zstore import _kernel_cache, _mesh_id

    mesh = _mesh_2x2()
    # 5 distinct ngk_per_q spanning 2..4 tiles with different tail remainders (5, 1, 6, 1, 5 mod 8).
    ngk_list = [29, 25, 22, 17, 13]
    fx = _make_synthetic_hl_problem(mesh, ngk_per_q=ngk_list, mu_pad=16, g_tile=8)

    mid = _mesh_id(mesh)
    # Clear only our mesh's hl_1q_zeta_* entries and pad_filter cache to count compiles cleanly.
    for k in [k for k in list(_kernel_cache) if isinstance(k, tuple) and k and str(k[0]).startswith("hl_1q_zeta_") and k[1] == mid]:
        _kernel_cache.pop(k, None)
    _get_pad_filter_zeta_program.cache_clear()

    # Direct ZetaG.materialize_1q_zeta check across all 5 variable-ngk q-points.
    max_ngk = max(ngk_list)
    for iq, ng_q in enumerate(ngk_list):
        z_dev = fx.live_zeta.materialize_1q_zeta(iq, to_host=False)
        assert z_dev.shape == (1, 16, max_ngk)
        z_np = np.asarray(gather_to_host(z_dev))[0]
        np.testing.assert_allclose(z_np[:, :ng_q], fx.Z_store_np[iq, :, :ng_q], rtol=0.0, atol=1e-14)
        np.testing.assert_array_equal(z_np[:, ng_q:], 0.0)
        z_dev.delete()

    zero_keys = [k for k in _kernel_cache if isinstance(k, tuple) and k[:2] == ("hl_1q_zeta_zero", mid)]
    upd_keys = [k for k in _kernel_cache if isinstance(k, tuple) and k[:2] == ("hl_1q_zeta_upd", mid)]
    tile_keys = [k for k in _kernel_cache if isinstance(k, tuple) and k[:2] == ("hl_1q_zeta_tile", mid)]
    assert len(zero_keys) == 1, f"Expected 1 hl_1q_zeta_zero entry, got {zero_keys}"
    assert len(upd_keys) == 1, f"Expected 1 hl_1q_zeta_upd entry, got {upd_keys}"
    assert len(tile_keys) == 1, f"Expected 1 hl_1q_zeta_tile entry, got {tile_keys}"
    assert _kernel_cache[zero_keys[0]]._cache_size() == 1
    assert _kernel_cache[upd_keys[0]]._cache_size() == 1
    assert _kernel_cache[tile_keys[0]]._cache_size() == 1

    # End-to-end build_hl_ppm_poles: live ZetaG vs disk-like constant-width reader.
    _get_pad_filter_zeta_program.cache_clear()
    ppm_live = build_hl_ppm_poles(
        V_q=fx.V_op, W_static_q=fx.W0_op, zeta_source=fx.live_zeta,
        wfn=fx.wfn, sym=fx.sym, meta=fx.meta, config=fx.cfg, mesh_xy=mesh,
        rho_G_box=fx.rho_dev, n_poles=6, g_tile_size=8, print_fn=lambda *a, **k: None,
    )
    # _get_pad_filter_zeta_program compiled ONCE across all 5 distinct ngk_per_q!
    max_ng_pad = ((max_ngk + 8 - 1) // 8) * 8
    pad_prog = _get_pad_filter_zeta_program(mesh, max_ng_pad)
    assert pad_prog._cache_size() == 1, f"Expected 1 compile for pad_filter, got {pad_prog._cache_size()}"

    # Compare against disk-like constant-width reader -> bit-exact <= 1e-14 parity!
    import gw.hl_ppm as hl_mod
    orig_open = hl_mod._open_hl_zeta_reader
    try:
        hl_mod._open_hl_zeta_reader = lambda src, *, meta, mesh_xy: (src, False)
        ppm_disk = build_hl_ppm_poles(
            V_q=fx.V_op, W_static_q=fx.W0_op, zeta_source=fx.disk_zeta,
            wfn=fx.wfn, sym=fx.sym, meta=fx.meta, config=fx.cfg, mesh_xy=mesh,
            rho_G_box=fx.rho_dev, n_poles=6, g_tile_size=8, print_fn=lambda *a, **k: None,
        )
    finally:
        hl_mod._open_hl_zeta_reader = orig_open

    R_live = np.asarray(gather_to_host(ppm_live.shared_B_poles))
    R_disk = np.asarray(gather_to_host(ppm_disk.shared_B_poles))
    Wst_live = np.asarray(gather_to_host(ppm_live.shared_W_static_q))
    Wst_disk = np.asarray(gather_to_host(ppm_disk.shared_W_static_q))
    assert float(np.max(np.abs(R_live - R_disk))) <= 1e-14
    assert float(np.max(np.abs(Wst_live - Wst_disk))) <= 1e-14

    # Single-tile sub-width edge case (0 < max_ngk < g_tile) also compiles once!
    fx_small = _make_synthetic_hl_problem(mesh, ngk_per_q=[6, 4, 3], mu_pad=16, g_tile=8, seed=99)
    for k in [k for k in list(_kernel_cache) if isinstance(k, tuple) and k[:2] == ("hl_1q_zeta_slice", mid)]:
        _kernel_cache.pop(k, None)
    for iq, ng_q in enumerate([6, 4, 3]):
        zs = fx_small.live_zeta.materialize_1q_zeta(iq, to_host=False)
        assert zs.shape == (1, 16, 6)
        zs_np = np.asarray(gather_to_host(zs))[0]
        np.testing.assert_allclose(zs_np[:, :ng_q], fx_small.Z_store_np[iq, :, :ng_q], rtol=0.0, atol=1e-14)
        np.testing.assert_array_equal(zs_np[:, ng_q:], 0.0)
        zs.delete()
    slice_keys = [k for k in _kernel_cache if isinstance(k, tuple) and k[:2] == ("hl_1q_zeta_slice", mid)]
    assert len(slice_keys) == 1 and _kernel_cache[slice_keys[0]]._cache_size() == 1
    fx.live_zeta.close()
    fx_small.live_zeta.close()


# ---------------------------------------------------------------------------
# 3. [P0-3] _on_probe_q error unwind cleans up without UnboundLocalError
# ---------------------------------------------------------------------------


def test_r2_p0_3_on_probe_q_error_unwind_no_unbound_local_and_frees_gpu(monkeypatch):
    """If an error occurs in _on_probe_q before o_q/b_q/g_q/anti_q are assigned,
    the original error propagates (never UnboundLocalError) and W0_q/V_c are deleted."""
    from common import collectives, sanity
    from gw import screening
    from gw.gw_config import ComputeMode
    from gw.screening import ScreeningHostStagingPlan, ScreeningRequest, compute_screening_host_staged
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 2, 8
    V_np = np.broadcast_to(np.eye(mu, dtype=np.complex128)[None], (nq, mu, mu)).copy()
    W0_np = V_np.copy()
    V_spill = collectives.spill_to_q_host(collectives.device_put_process_local(V_np, face_sh), delete=True)
    W0_spill = collectives.spill_to_q_host(collectives.device_put_process_local(W0_np, face_sh), delete=True)
    V_op = QirrOperator.whole_zone(V_spill)
    W0_op = QirrOperator.whole_zone(W0_spill)

    tracked_v_passed: list[jax.Array] = []
    tracked_w0_q: list[jax.Array] = []

    # Stub static step, probe chi0, probe quadrature, and solve_w so _on_probe_q runs with live GPU arrays.
    monkeypatch.setattr(
        screening, "_compute_static_w_host_staged",
        lambda *a, **k: (W0_op, None),
    )
    monkeypatch.setattr(
        screening, "_build_probe_quadrature",
        lambda *a, **k: (NS(tau=np.array([0.1]), node_count=1), True, False),
    )
    monkeypatch.setattr(
        screening, "_build_chi0_for_role",
        lambda *a, **k: (
            collectives.spill_to_q_host(collectives.device_put_process_local(V_np, face_sh), delete=True),
            False,
        ),
    )
    monkeypatch.setattr("gw.v_q_g_flat.q_wedge", lambda *a, **k: None)
    monkeypatch.setattr(sanity, "sanity_enabled", lambda: True)

    orig_slice = collectives.slice_host_spill

    def _tracking_slice(spill, q0, q1):
        arr = orig_slice(spill, q0, q1)
        if spill is W0_spill:
            tracked_w0_q.append(arr)
        return arr

    monkeypatch.setattr(collectives, "slice_host_spill", _tracking_slice)

    # Inject an exception inside sanity.finite_stats_program (runs AFTER W0_q & V_c are allocated,
    # BEFORE o_q/b_q/g_q/anti_q are assigned!).
    def _boom_finite(*a, **k):
        raise RuntimeError("INJECTED_PROBE_FINITE_BOOM")

    monkeypatch.setattr(sanity, "finite_stats_program", _boom_finite)

    def _fake_solve_w(V_in, chi_in, meta, mesh_xy, *, on_q_solved, **kw):
        W_probe_q = collectives.device_put_process_local(V_np[:1], face_sh)
        V_passed = collectives.device_put_process_local(V_np[:1], face_sh)
        tracked_v_passed.append(V_passed)
        try:
            on_q_solved(0, W_probe_q, V_passed)
        finally:
            if not W_probe_q.is_deleted():
                W_probe_q.delete()

    monkeypatch.setattr("gw.w_isdf.solve_w", _fake_solve_w)

    cfg = NS(
        compute_mode=ComputeMode.GN_PPM,
        ppm=NS(omega_p=1.0, fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=10.0, screened_coulomb_cutoff=None),
        minimax_config=NS(target_error=1e-4),
        write_restart_tensors=False,
        restart=False,
    )
    meta = NS(kgrid=(2, 1, 1), nk_tot=nq, n_rmu=mu, mu_active_mask=None)
    sym = NS(trs_allowed=True)
    plan = ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=False, reason="test_p0_3",
        resident_peak_bytes=0.0, staged_peak_bytes=0.0, dyson_t2_bytes=0.0,
        budget_bytes=0.0, host_bytes=0.0,
    )
    reqs = [
        ScreeningRequest(omega_ry=0.0 + 0.0j, role="static"),
        ScreeningRequest(omega_ry=1.0j, role="probe"),
    ]

    with pytest.raises(RuntimeError, match="INJECTED_PROBE_FINITE_BOOM"):
        compute_screening_host_staged(
            NS(), V_op, reqs, quad=NS(node_count=1), e_ref=0.0, sym=sym,
            centroid_indices=None, config=cfg, meta=meta, mesh_xy=mesh,
            host_plan=plan, print_fn=lambda *a, **k: None,
        )

    assert len(tracked_v_passed) == 1 and tracked_v_passed[0].is_deleted()
    assert len(tracked_w0_q) == 1 and tracked_w0_q[0].is_deleted()


# ---------------------------------------------------------------------------
# 4. [P1-1] Single upfront pole tier decision + hoisted host-zeta metadata H2D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first_picks_disk", [False, True])
def test_r2_p1_1_hl_ppm_single_upfront_tier_decision_zero_mixed_split(
    monkeypatch, tmp_path, first_picks_disk,
):
    """HL-PPM resolves the spill tier ONCE upfront (1 MemAvailable probe + 1 collective
    barrier), preventing mixed host/disk split even if MemAvailable drifts mid-allocation."""
    from common import collectives, gpu_utils
    from gw.hl_ppm import build_hl_ppm_poles

    mesh = _mesh_2x2()
    fx = _make_synthetic_hl_problem(mesh, ngk_per_q=[12, 10], mu_pad=16, g_tile=8, seed=42)
    fx.meta.tmp_dir = str(tmp_path)

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "auto")
    monkeypatch.setenv("LORRAX_TIER_PIN", "auto")
    # Make mesh appear non-CPU inside allocate_q_spill_output so auto-tier probes MemAvailable.
    monkeypatch.setattr("distrib_la.mesh_is_cpu", lambda _m: False)

    hb_calls: list[float] = []
    ag_calls: list[int] = []

    def _drifting_host_bytes(frac=0.75):
        idx = len(hb_calls)
        # First call picks host (huge) or disk (tiny); subsequent calls flip the opposite way!
        if idx == 0:
            val = 1.0 if first_picks_disk else float(1 << 46)
        else:
            val = float(1 << 46) if first_picks_disk else 1.0
        hb_calls.append(val)
        return val

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _drifting_host_bytes)
    monkeypatch.setattr(collectives, "process_count", lambda: 4)

    def _spy_all_gather(x):
        arr = np.asarray(x)
        if arr.dtype == np.int8:
            ag_calls.append(int(arr.item()))
        return np.broadcast_to(arr, (4,) + arr.shape).copy()

    monkeypatch.setattr(collectives, "all_gather_processes", _spy_all_gather)

    K = 8
    ppm = build_hl_ppm_poles(
        V_q=fx.V_op, W_static_q=fx.W0_op, zeta_source=fx.live_zeta,
        wfn=fx.wfn, sym=fx.sym, meta=fx.meta, config=fx.cfg, mesh_xy=mesh,
        rho_G_box=fx.rho_dev, n_poles=K, g_tile_size=8, force_stage_poles=True,
        room_bytes=(1 << 30), print_fn=lambda *a, **k: None,
    )
    try:
        assert len(hb_calls) == 1, f"Expected 1 host_bytes_per_process call, got {len(hb_calls)}"
        assert len(ag_calls) == 1, f"Expected 1 all_gather_processes barrier, got {len(ag_calls)}"
        assert len(ppm.shared_B_poles) == K
        tiers = [collectives.is_disk_spill(sp) for sp in ppm.shared_B_poles] + [
            collectives.is_disk_spill(ppm.shared_W_static_q)
        ]
        assert all(t is first_picks_disk for t in tiers), f"Mixed host/disk tier split: {tiers}"
    finally:
        for sp in ppm.shared_B_poles:
            collectives.release_host_spill(sp)
        collectives.release_host_spill(ppm.shared_W_static_q)
        fx.live_zeta.close()


def test_r2_p1_1_host_zeta_hoisted_metadata_h2d_and_tail_parity(monkeypatch):
    """Host-streamed zeta stages gvecs/qG/v/live ONCE per q-point (not O(n_tiles^2))
    and matches device-resident zeta to < 1e-13 including hybrid core+tail V_core."""
    from common.collectives import device_put_process_local, gather_to_host
    import gw.hl_ppm as hl_mod
    from gw.hl_ppm import _HostZeta1Q, default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.epsmat_export import eigh_plan

    mesh = _mesh_2x2()
    fx = _make_synthetic_hl_problem(mesh, ngk_per_q=[24], mu_pad=16, g_tile=8, seed=123)
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    face = NamedSharding(mesh, P(None, "x", "y"))

    ng_act = 24
    B_G = 4  # 6 tiles -> 6*7/2 = 21 tile pairs; old code did 4 * 21 = 84 tiny H2D calls per batch!
    gvecs_q = fx.g_pool[:ng_act]
    v_q = compute_v_q_per_G(
        fx.q_fracs[:1], gvecs_q.T[None],
        bvec=fx.bvec, cell_volume=fx.vol, sys_dim=3, vcoul_cutoff_ry=50.0,
        bdot=(fx.bvec @ fx.bvec.T),
    )[0]
    w_nodes = default_hl_pole_nodes_ry(8.0, fx.vol, n_poles=6)
    eigh_op = eigh_plan(mesh, 16)
    mask = np.ones(16, dtype=bool)
    V_1q = device_put_process_local(fx.V_all[:1], face)
    Wc0_1q = device_put_process_local(fx.W0_all[:1] - fx.V_all[:1], face)
    Z_dev = device_put_process_local(fx.Z_store_np[:1, :, :ng_act], mush)

    # Device-resident reference (with hybrid tail enabled to exercise V_core too!).
    R_dev, Wst_dev, pw_dev, st_dev = project_hl_ppm_1q_tiled(
        V_1q=V_1q, Wc0_1q=Wc0_1q, zeta_1q=Z_dev,
        gvecs_q=gvecs_q, q_frac=fx.q_fracs[0], bvec=fx.bvec, v_q=v_q,
        rho_G_box=fx.rho_dev, cell_volume=fx.vol, w_nodes_ry=w_nodes,
        mesh_xy=mesh, eigh_op=eigh_op, mu_active_mask=mask,
        g_tile_size=B_G, pole_batch_size=3, ng_pad_total=ng_act,
        tail_pole_omega_ry=15.0,
    )

    # Build _HostZeta1Q matching Z_dev shard-for-shard.
    host_shards = {
        sh.device: np.ascontiguousarray(np.asarray(jax.device_get(sh.data))[0].T)
        for sh in Z_dev.addressable_shards
    }
    Z_host = _HostZeta1Q(host_shards, mu_pad=16, ng_pad=ng_act, mesh_xy=mesh)

    # Count device_put_process_local calls on metadata arrays (shape starting with ng_act or B_G).
    meta_puts: list[tuple] = []
    orig_dput = hl_mod.device_put_process_local

    def _spy_dput(arr, sh):
        arr_np = np.asarray(arr)
        if arr_np.ndim >= 1 and arr_np.shape[0] in (ng_act, B_G):
            meta_puts.append((arr_np.shape, str(arr_np.dtype)))
        return orig_dput(arr, sh)

    monkeypatch.setattr(hl_mod, "device_put_process_local", _spy_dput)
    try:
        R_host, Wst_host, pw_host, st_host = project_hl_ppm_1q_tiled(
            V_1q=V_1q, Wc0_1q=Wc0_1q, zeta_1q=Z_host,
            gvecs_q=gvecs_q, q_frac=fx.q_fracs[0], bvec=fx.bvec, v_q=v_q,
            rho_G_box=fx.rho_dev, cell_volume=fx.vol, w_nodes_ry=w_nodes,
            mesh_xy=mesh, eigh_op=eigh_op, mu_active_mask=mask,
            g_tile_size=B_G, pole_batch_size=3, ng_pad_total=ng_act,
            tail_pole_omega_ry=15.0,
        )
    finally:
        Z_host.close()

    # Exactly 4 full-q metadata puts (gvecs, qG, v, live) — ZERO per-tile B_G puts!
    assert len(meta_puts) == 4, f"Expected 4 full-q H2D puts, got {len(meta_puts)}: {meta_puts}"
    assert all(sh[0] == ng_act for sh, _ in meta_puts)

    np.testing.assert_allclose(gather_to_host(R_host), gather_to_host(R_dev), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(Wst_host), gather_to_host(Wst_dev), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pw_host, pw_dev, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(st_host, st_dev)
    fx.live_zeta.close()


# ---------------------------------------------------------------------------
# 5. Strangler consolidation: _screening_plan / _screening_io parity & re-exports
# ---------------------------------------------------------------------------


def test_r2_strangler_reexports_monkeypatch_seams_and_slab_reader(monkeypatch, tmp_path):
    """Verify all gw.screening re-exports, monkeypatch seams, and Prefetched1QSlabReader."""
    import h5py
    from common.collectives import gather_to_host
    from file_io.slab_io import SlabIO
    from gw import _screening_io, _screening_plan, screening

    # 1. All public + tested internal re-exports resolve identically on gw.screening.
    expected_plan_syms = (
        "ScreeningHostStagingPlan",
        "_SCALAR_HOST_STAGING_MODES",
        "_supports_host_staged_screening",
        "_screening_host_bytes",
        "tangential_resident_peak_bytes",
        "tangential_coulomb_roots_resident_peak",
        "tangential_stage4_ritz_1q_ws",
        "_estimate_resident_peak",
        "_should_host_stage",
        "screening_host_staging_plan",
        "_wfns_face_bytes_per_rank",
        "_resident_host_spill_bytes_per_rank",
        "screening_host_staging_plan_for_run",
        "should_vacate_psi_faces_for_class2",
        "psi_face_bytes_per_rank",
        "vacate_psi_faces_for_class2",
        "driver_persists_w0",
    )
    for sym_name in expected_plan_syms:
        assert getattr(screening, sym_name) is getattr(_screening_plan, sym_name), sym_name

    expected_io_syms = (
        "release_screening_spills",
        "_unfold_1q_packed_row",
        "_slice_or_unfold_q_host",
        "_q_conj_pair_stats_1q",
        "_q_conjugate_pair_stats_host_staged",
        "_probe_antihermitian_1q_stats",
        "_merge_covariance_reports",
        "_disk_v_restart_allowed",
        "_DiskVSpec",
        "_probe_disk_v",
        "_DirectW0Spec",
        "_resolve_direct_w0_spec",
        "_probe_1q_d2h_overlap_allowed",
        "_submit_probe_1q_pole_writes",
        "_dyson_la_route_label",
    )
    for sym_name in expected_io_syms:
        assert getattr(screening, sym_name) is getattr(_screening_io, sym_name), sym_name

    # 2. Monkeypatching gw.screening._wfns_face_bytes_per_rank intercepts plan_for_run.
    mesh = _mesh_2x2()
    seen_f: list[bool] = []
    monkeypatch.setattr(
        screening, "_wfns_face_bytes_per_rank",
        lambda *a, **k: (seen_f.append(True), 1.23e9)[1],
    )
    from gw.gw_config import ComputeMode
    cfg = NS(
        write_restart_tensors=False, restart=False, bispinor=False,
        screening=NS(diagrams="w_rpa", source="compute"),
    )
    meta = NS(n_rmu=16, nk_tot=2, nb_sigma=4, nspinor=1)
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(2))
    screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh, V_q=NS(shape=(2, 16, 16)), sym=sym, budget_bytes=20e9,
    )
    assert seen_f == [True]

    # 3. ScreeningSlabSession pools SlabIO handles per path and Prefetched1QSlabReader reads bit-exact.
    h5_path = tmp_path / "r2_slab_test.h5"
    rng = np.random.default_rng(7)
    nq, mu_log, mu_pad = 4, 6, 8
    arr_v = rng.standard_normal((nq, mu_log, mu_log)) + 1j * rng.standard_normal((nq, mu_log, mu_log))
    arr_w = rng.standard_normal((nq, mu_log, mu_log)) + 1j * rng.standard_normal((nq, mu_log, mu_log))
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=arr_v)
        f.create_dataset("W0_qmunu", data=arr_w)

    opened_sios: list[str] = []
    orig_open_ro = _screening_io.ScreeningSlabSession.open_ro_sio

    with _screening_io.ScreeningSlabSession(mesh, force_posix_io=False) as sess:
        sio1 = sess.open_ro_sio(str(h5_path))
        sio2 = sess.open_ro_sio(str(h5_path))
        assert sio1 is sio2  # pooled single SlabIO handle per path!
        assert isinstance(sio1, SlabIO)
        opened_sios.append(str(h5_path))

        pf_v = sess.open_prefetch(str(h5_path), "V_qmunu", n_can=mu_pad, dtype=np.complex128, host_avail_bytes=None)
        pf_w = sess.open_prefetch(str(h5_path), "W0_qmunu", n_can=mu_pad, dtype=np.complex128, host_avail_bytes=None)
        rev_rows = np.array([3, 1, 2, 0], dtype=np.int64)
        rd_v = _screening_io.Prefetched1QSlabReader(
            pf_v, n_can=mu_pad, mu_logical=mu_log,
            row_fn=lambda q: int(rev_rows[q]), nq=nq, prefetch_next=True,
        )
        rd_w = _screening_io.Prefetched1QSlabReader(
            pf_w, n_can=mu_pad, mu_logical=mu_log,
            row_fn=lambda q: int(q), nq=nq, prefetch_next=False,
        )
        for q in range(nq):
            got_v = np.asarray(gather_to_host(rd_v(q)))[0]
            got_w = np.asarray(gather_to_host(rd_w(q)))[0]
            np.testing.assert_array_equal(got_v[:mu_log, :mu_log], arr_v[rev_rows[q]])
            np.testing.assert_array_equal(got_v[mu_log:, :], 0.0)
            np.testing.assert_array_equal(got_w[:mu_log, :mu_log], arr_w[q])
            np.testing.assert_array_equal(got_w[:, mu_log:], 0.0)
    assert orig_open_ro is not None and len(opened_sios) == 1
