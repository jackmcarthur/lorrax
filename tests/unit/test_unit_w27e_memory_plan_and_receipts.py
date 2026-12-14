"""Wave 27E Builder 2 unit tests on P=4 CPU:
1. `build_gw_memory_plan` & `stage_inventory` on 80 Ry 8x8 MoS2 (N_mu=86,910, N_b=20,032,
   L_prot=1,216, Q=5, P=16, B=63.4 GB): eliminates all 5 stale Q*M cliffs (s1_bytes, C_q,
   V_q, Coulomb validate, Sigma_x / GN-PPM fit).
2. Threaded `gw_init._host_spill_per_parent_finite_stats` bit-identical parity across
   small & multi-threaded buffers, complex128/complex64/float64, NaN/Inf/overflow/subnormal.
3. `ppm_sigma._InvalidStaticSubtileSource` reusable ping-pong staging buffers + 2-strip
   double-buffered H2D + threaded `np.copyto` parity (< 1e-12 vs resident).
4. Layout receipts (`_format_isdf_layout_receipt`, `_dyson_la_route_label`, `cohsex_sigma`,
   `ppm_sigma` `invalid_static`), `w_isdf._run_minimax_chi` exception cleanup, and
   `gw_jax` `release_stage_caches()` teardown wiring.
5. `screening.py` P0-1/P0-2 caller safety (`_submit_probe_1q_pole_writes` pinned-burst
   serialization, writable `preallocate=True` zero-copy `tail_cpu_apply`, `consume=True`).
"""
from __future__ import annotations

import contextlib
import dataclasses
import inspect
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft

    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok_conv, _ = ffi_loader.probe_target("lorrax_mklfft_gw_conv", "cpu")
            ok_flat, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not (ok_conv and ok_flat)
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P1-2: Stale MEMORY PLAN & stage_inventory formulas fixed on 80 Ry P=16
# ---------------------------------------------------------------------------


def test_w27e_1_memory_plan_and_stage_inventory_80ry_mos2_no_qm_cliffs():
    from common.memory_plan import build_gw_memory_plan, memory_plan_lines
    from common.report_blocks import WIDTH
    from gw.stage_inventory import Deck, stage_prices, vq_1q_route

    # Exact 80 Ry 8x8 MoS2 geometry (N_mu=86,910, N_b=20,032, L_prot=1,216, Q=5, P=16, B=63.4 GB).
    budget = 63.4e9
    deck_gn = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=86910, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False, ng_zeta=130000,
    )
    plan_gn = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, ng_zeta=130000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=True, include_hartree=True, self_consistent=False,
        write_zeta_file=False,
    )
    by_stage = {s.name: s for s in plan_gn.stages}
    prices = stage_prices(deck_gn, 16, budget=budget, platform="CUDA", linalg="distributed")

    # Formula 1: s1_bytes excludes host-staged QM (~17.4 GB instead of 55.2 GB).
    assert by_stage["1. Resident psi & V(q)"].peak_bytes < 20.0e9
    assert "host-staged" in by_stage["1. Resident psi & V(q)"].bottleneck

    # Formula 2: C_q host-stream peak is F + cct_ws (~32.5 GB), NOT F + QM + cct_ws (70.3 GB).
    cct_b = dict(prices["zeta C = (psi psi)(psi psi)^H"])["only"].bytes()
    assert cct_b < 40.0e9, f"stale C_q cliff: {cct_b / 1e9:.2f} GB"

    # Formula 3: Coulomb validate runs 1-q Gamma (F + 1*M ~25 GB), NOT QM + F + 3*M (77.8 GB).
    val_b = dict(prices["Coulomb all-q validation"])["only"].bytes()
    assert val_b < 30.0e9, f"stale Coulomb validate cliff: {val_b / 1e9:.2f} GB"

    # Formula 5: vq_1q_route with return_host_spill=True removes stale max(QM+F, ...) = 55.2 GB floor.
    vq_host_b, vq_is_1q = vq_1q_route(deck_gn, 16, budget=budget, platform="CUDA", return_host_spill=True)
    vq_res_b, vq_is_1q_r = vq_1q_route(deck_gn, 16, budget=budget, platform="CUDA", return_host_spill=False)
    assert vq_is_1q and vq_is_1q_r
    assert vq_host_b < 50.0e9, f"stale V_q QM+F floor: {vq_host_b / 1e9:.2f} GB"
    assert vq_res_b >= 46.0e9  # tangential / resident restore retains QM + 1x F floor (~46.5 GB)
    assert vq_res_b - vq_host_b >= 15.0e9

    # Stage 2 (ISDF) as a whole fits cleanly <= 63.4 GB at P=16 (no 70-78 GB OVER BUDGET!).
    assert by_stage["2. ISDF zeta & V(q)"].peak_bytes <= budget

    # Formula 4: early Sigma_x & GN-PPM fit stream 2D sub-tiles (< 50 GB, NOT 58-63 GB).
    sig_x_b = dict(prices["Sigma exchange"])["only"].bytes()
    fit_b = dict(prices["GN-PPM fit"])["only"].bytes()
    assert sig_x_b < 50.0e9, f"stale Sigma_x QM cliff: {sig_x_b / 1e9:.2f} GB"
    assert fit_b < 50.0e9, f"stale GN-PPM fit cliff: {fit_b / 1e9:.2f} GB"
    assert by_stage["4. Self-energy Sigma"].peak_bytes <= budget

    # chi0 and W slice to IBZ also fit cleanly at P=16.
    assert dict(prices["chi0"])["only"].bytes() <= budget
    assert dict(prices["W slice to IBZ"])["only"].bytes() < 20.0e9

    # Formatting remains strictly <= 92 columns.
    for verbose in (False, True):
        assert all(len(ln) <= WIDTH for ln in memory_plan_lines(plan_gn, verbose=verbose))

    # Bare exchange (x_only) on the exact same 80 Ry 86,910-site deck fits ALL stages at P=16!
    plan_x = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, ng_zeta=130000,
        compute_mode="x_only", sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=False, include_hartree=False, self_consistent=False,
        write_zeta_file=False,
    )
    assert plan_x.min_square_p == 16
    assert plan_x.peak_bytes <= budget

    # 73k 80 Ry GN-PPM fits ALL 5 stages cleanly at P=16.
    plan_73k = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, ng_zeta=130000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=True, include_hartree=True, self_consistent=False,
        write_zeta_file=False,
    )
    assert plan_73k.min_square_p == 16
    assert plan_73k.peak_bytes <= budget


# ---------------------------------------------------------------------------
# 2. P1-1: Threaded coulomb.validate host scan bit-identical parity
# ---------------------------------------------------------------------------


def _ref_finite_stats(values) -> np.ndarray:
    nq = int(values.shape[0])
    out = np.zeros((3, nq), dtype=np.float64)
    for q in range(nq):
        slot = values.q_shards[q]
        if slot is None:
            continue
        for buf in slot.values():
            arr = np.asarray(buf)
            if not arr.size:
                continue
            if np.iscomplexobj(arr):
                fin = np.isfinite(arr.real) & np.isfinite(arr.imag)
                nan = np.isnan(arr.real) | np.isnan(arr.imag)
            else:
                fin = np.isfinite(arr)
                nan = np.isnan(arr)
            out[0, q] += float(np.count_nonzero(~fin))
            out[1, q] += float(np.count_nonzero(nan))
            if np.any(fin):
                m_val = float(np.max(np.abs(arr[fin])))
                if m_val > out[2, q]:
                    out[2, q] = m_val
    return out


def test_w27e_2_threaded_coulomb_validate_bit_identical_and_edge_cases():
    from common.collectives import QHostSpill
    from gw.gw_init import _finite_max_abs_slice, _host_spill_per_parent_finite_stats

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    devs = list(mesh.local_devices)
    rng = np.random.default_rng(27051)

    # A) Multi-threaded >= 4 MiB complex128 QHostSpill with 4 q-slots covering:
    #    q=0: clean finite random (512x512 c128 = 4 MiB per shard x 4 shards = 16 MiB)
    #    q=1: mixed NaN, +Inf, -Inf, complex mixed (fin + j*Inf, NaN + j*fin)
    #    q=2: overflow (1e200 + 1e200j where re^2+im^2 overflows) & subnormal (1e-200 + 2e-200j)
    #    q=3: all non-finite entries -> max_abs must be exactly 0.0
    mu_loc = 512
    q_shards = []
    # q=0: clean finite
    q_shards.append({
        d: (rng.normal(size=(1, mu_loc, mu_loc)) + 1j * rng.normal(size=(1, mu_loc, mu_loc))).astype(np.complex128)
        for d in devs
    })
    # q=1: mixed NaN / Inf edge cases
    s1 = {}
    for i, d in enumerate(devs):
        a = (rng.normal(size=(1, mu_loc, mu_loc)) + 1j * rng.normal(size=(1, mu_loc, mu_loc))).astype(np.complex128)
        a[0, 3, 7] = complex(np.nan, 2.0)
        a[0, 11, 13] = complex(1.0, np.nan)
        a[0, 17, 19] = complex(np.inf, 0.5)
        a[0, 23, 29] = complex(-np.inf, np.nan)
        a[0, 31, 37] = complex(3.0, -np.inf)
        a[0, 100, 200] = complex(42.5 + i, -17.25)
        s1[d] = a
    q_shards.append(s1)
    # q=2: overflow + subnormal
    s2 = {}
    for i, d in enumerate(devs):
        if i == 0:
            a = np.full((1, mu_loc, mu_loc), complex(1e-200, 2e-200), dtype=np.complex128)
        elif i == 1:
            a = np.full((1, mu_loc, mu_loc), complex(1e-210, -3e-210), dtype=np.complex128)
            a[0, 5, 6] = complex(1.5e200, -2.5e200)  # re^2 + im^2 overflows float64!
        else:
            a = np.full((1, mu_loc, mu_loc), complex(1.0, 1.0), dtype=np.complex128)
        s2[d] = a
    q_shards.append(s2)
    # q=3: all non-finite
    q_shards.append({
        d: np.full((1, 8, 8), complex(np.nan, np.inf), dtype=np.complex128)
        for d in devs
    })

    spill = QHostSpill(shape=(4, 2 * mu_loc, 2 * mu_loc), dtype=np.dtype(np.complex128), sharding=sh, q_shards=q_shards)
    got = _host_spill_per_parent_finite_stats(spill)
    ref = _ref_finite_stats(spill)
    np.testing.assert_array_equal(got, ref)
    assert got[0, 0] == 0.0 and got[1, 0] == 0.0
    assert got[0, 1] == 5.0 * len(devs) and got[1, 1] == 3.0 * len(devs)
    assert got[0, 2] == 0.0 and got[1, 2] == 0.0
    assert got[2, 2] == abs(complex(1.5e200, -2.5e200))
    assert got[2, 3] == 0.0 and got[0, 3] == 64.0 * len(devs)

    # B) Pure subnormal slice (re^2 + im^2 underflows to 0.0 everywhere) -> exact nonzero max_abs.
    sub_arr = np.full((1, 16, 16), complex(3e-200, 4e-200), dtype=np.complex128)
    nb, nn, ma = _finite_max_abs_slice(sub_arr)
    assert (nb, nn) == (0, 0)
    assert ma == float(np.max(np.abs(sub_arr))) and ma > 0.0

    # C) Real float64 + complex64 edge cases (including non-contiguous view).
    r_arr = rng.normal(size=(32, 32)).astype(np.float64)
    r_arr[2, 3] = np.nan
    r_arr[4, 5] = -np.inf
    r_view = r_arr[:, ::2]  # non-contiguous
    assert not r_view.flags.c_contiguous
    nb_r, nn_r, ma_r = _finite_max_abs_slice(r_view)
    fin_r = np.isfinite(r_view)
    assert nb_r == int(np.count_nonzero(~fin_r))
    assert nn_r == int(np.count_nonzero(np.isnan(r_view)))
    assert ma_r == float(np.max(np.abs(r_view[fin_r])))

    c64 = (rng.normal(size=(1, 64, 64)) + 1j * rng.normal(size=(1, 64, 64))).astype(np.complex64)
    c64[0, 1, 2] = np.complex64(1e25 + 2e25j)  # overflows float32 square!
    nb_c, nn_c, ma_c = _finite_max_abs_slice(c64)
    assert (nb_c, nn_c) == (0, 0)
    assert ma_c == float(np.max(np.abs(c64)))


# ---------------------------------------------------------------------------
# 3. P1-1: _InvalidStaticSubtileSource reusable buffers + 2-strip double-buffer
# ---------------------------------------------------------------------------


def test_w27e_3_invalid_static_subtile_source_double_buffer_and_reuse(monkeypatch):
    from common import collectives
    from gw import ppm_sigma

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(27053)

    nq, n_mu = 3, 24
    fallback = 1.75
    om_np = rng.uniform(0.1, 3.0, size=(nq, n_mu, n_mu)).astype(np.float64)
    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    val_np = rng.random(size=(nq, n_mu, n_mu)) > 0.35
    # Make q=1 completely valid (n_invalid_q[1] == 0) to verify active-q skipping.
    val_np[1, :, :] = True
    # Zero out a few omega lanes to verify om_abs > 1e-14 guard.
    om_np[0, 0, :4] = 0.0
    n_invalid_q = np.array([
        int(np.count_nonzero((om_np[q] > 1e-14) & (~val_np[q]))) for q in range(nq)
    ], dtype=np.int64)
    assert n_invalid_q[0] > 0 and n_invalid_q[1] == 0 and n_invalid_q[2] > 0

    om_dev = jax.device_put(om_np, sh)
    b_dev = jax.device_put(b_np, sh)
    val_dev = jax.device_put(val_np, sh)

    # Exact resident reference via _ppm_1q_reconstruct_invalid_static.
    ref_full = np.asarray(
        ppm_sigma._ppm_1q_reconstruct_invalid_static(
            om_dev, b_dev.copy(), val_dev, jnp.asarray(fallback, dtype=jnp.float64)
        )
    )

    om_spill = collectives.spill_to_q_host(om_dev, delete=True)
    b_spill = collectives.spill_to_q_host(b_dev, delete=True)
    val_spill = collectives.spill_to_q_host(val_dev, delete=True)

    # Force small strip cap (so each sub-tile splits into multiple strips -> exercises
    # 2-strip double-buffering & ping-pong slots 0/1) AND lower threaded copy threshold.
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", 2 * 25 * 2 * 6)  # strip_cap = 25*12 -> 2 rows/strip
    monkeypatch.setattr(ppm_sigma, "_INVALID_STATIC_THREAD_COPY_MIN_BYTES", 1)

    src = ppm_sigma._InvalidStaticSubtileSource(
        om_spill, b_spill, val_spill,
        n_invalid_q=n_invalid_q, fallback_omega=fallback, mesh_xy=mesh,
    )
    assert src.active_q_indices == (0, 2)

    # Read a 2D non-contiguous sub-tile covering [rs:rs+S_mu, cs:cs+S_nu] on each local (12, 12) shard.
    rs, s_mu, cs, s_nu = 2, 7, 3, 6
    sub1 = src.read_subtile_3d(rs, s_mu, cs, s_nu, sh)
    # Reusable ping-pong staging slots (0 and 1) must be populated on first non-contiguous read.
    assert len(src._stage_bufs) > 0
    saved_ids = {k: tuple(id(x) for x in v) for k, v in src._stage_bufs.items()}

    # Second read of same/smaller sub-tile reuses the EXACT same staging arrays (zero realloc!).
    sub2 = src.read_subtile_3d(rs + 1, s_mu - 1, cs, s_nu, sh)
    for k, ids in saved_ids.items():
        assert tuple(id(x) for x in src._stage_bufs[k]) == ids

    # Check exact shard-by-shard parity < 1e-12 against resident reference.
    for shard in sub1.addressable_shards:
        got_s = np.asarray(shard.data)
        ix = shard.index[1].start // s_mu
        iy = shard.index[2].start // s_nu
        r0 = ix * (n_mu // 2) + rs
        c0 = iy * (n_mu // 2) + cs
        exp_s = ref_full[:, r0:r0 + s_mu, c0:c0 + s_nu]
        np.testing.assert_allclose(got_s, exp_s, rtol=0.0, atol=1e-13)
    for shard in sub2.addressable_shards:
        got_s = np.asarray(shard.data)
        ix = shard.index[1].start // (s_mu - 1)
        iy = shard.index[2].start // s_nu
        r0 = ix * (n_mu // 2) + (rs + 1)
        c0 = iy * (n_mu // 2) + cs
        exp_s = ref_full[:, r0:r0 + (s_mu - 1), c0:c0 + s_nu]
        np.testing.assert_allclose(got_s, exp_s, rtol=0.0, atol=1e-13)

    # Also test read_1q_3d for both active (q=0) and skipped (q=1) q-points.
    w_q0 = np.asarray(src.read_1q_3d(0, sh))
    w_q1 = np.asarray(src.read_1q_3d(1, sh))
    np.testing.assert_allclose(w_q0, ref_full[0:1], rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(w_q1, np.zeros_like(w_q1))

    # Release staging clears buffers cleanly.
    src.release_staging()
    assert len(src._stage_bufs) == 0


# ---------------------------------------------------------------------------
# 4. P1-3: Layout receipts, exception leaks & release_stage_caches() wiring
# ---------------------------------------------------------------------------


def test_w27e_4a_isdf_and_dyson_layout_receipts_distinguish_route_c(monkeypatch):
    import distrib_la
    from gw.gw_jax import _format_isdf_layout_receipt
    from gw.screening import _dyson_la_route_label

    mesh = _mesh2x2()
    fake_isdf = NS(V_qmunu=NS(values=np.zeros((2, 4, 4))))
    meta = NS(n_rmu=8, n_rmu_padded=8)

    saved_decisions = list(distrib_la.routing_decisions())
    try:
        # A) _format_isdf_layout_receipt reads RoutingDecision.route (not nonexistent .batched_route).
        distrib_la.reset_routing_decisions()
        distrib_la.record_routing_decision(
            stage="distrib_la.eigh", op="eigh", shape="(2, 8, 8) complex128",
            workspace_bytes=1024, room_bytes=1 << 30,
            route="local-batch", reason="Route C fits", platform="CUDA",
        )
        r_loc = _format_isdf_layout_receipt(fake_isdf, [{"name": "zeta_fit.tier1"}])
        assert "eigh batched local-batch" in r_loc, f"got: {r_loc!r}"
        assert "dist-face" not in r_loc

        distrib_la.reset_routing_decisions()
        distrib_la.record_routing_decision(
            stage="distrib_la.eigh", op="eigh", shape="(5, 86912, 86912) complex128",
            workspace_bytes=10 << 30, room_bytes=40 << 30,
            route="distributed-face", reason="exceeds room", platform="CUDA",
        )
        r_dist = _format_isdf_layout_receipt(
            fake_isdf, [{"name": "zeta_fit.mubatch.host_stage0"}, {"name": "cplus.1q_eigh"}, {"name": "v_q.1q"}],
        )
        assert "eigh 1-q host dist-face" in r_dist, f"got: {r_dist!r}"

        # B) _dyson_la_route_label honors recorded RoutingDecision.route for solve_lu.
        distrib_la.reset_routing_decisions()
        distrib_la.record_routing_decision(
            stage="distrib_la.solve_lu", op="solve_lu", shape="(4, 8, 8) complex128",
            workspace_bytes=1024, room_bytes=1 << 30,
            route="local-batch", reason="Route C", platform="CUDA",
        )
        assert _dyson_la_route_label("distributed", meta, 4, mesh, host_staged_tier=2) == "local-batch"

        distrib_la.reset_routing_decisions()
        distrib_la.record_routing_decision(
            stage="distrib_la.solve_lu", op="solve_lu", shape="(5, 86912, 86912) complex128",
            workspace_bytes=10 << 30, room_bytes=30 << 30,
            route="distributed-face", reason="cusolvermp", platform="CUDA",
        )
        assert _dyson_la_route_label("auto", meta, 5, mesh, host_staged_tier=2) == "dist-face"

        # C) Ahead of solve_w (no RoutingDecision yet): Route C (batch_reshard) -> local-batch,
        #    while distributed provider -> dist-face.
        distrib_la.reset_routing_decisions()
        import gw.w_dyson as w_dyson_mod
        monkeypatch.setattr(w_dyson_mod, "_dyson_route_plan", lambda *a, **k: ("distributed", 1 << 30, 1))
        assert _dyson_la_route_label(
            "distributed", meta, 4, mesh, batched_route="batch_reshard",
        ) == "local-batch"
        monkeypatch.setattr(distrib_la, "resolve_backend", lambda *a, **k: "cusolvermp")
        assert _dyson_la_route_label(
            "distributed", meta, 4, mesh, batched_route="auto",
        ) == "dist-face"
        monkeypatch.setattr(distrib_la, "resolve_backend", lambda *a, **k: "one_device")
        assert _dyson_la_route_label(
            "distributed", meta, 4, mesh, batched_route="auto",
        ) == "local-batch"
    finally:
        distrib_la.reset_routing_decisions()
        for dec in saved_decisions:
            distrib_la.record_routing_decision(
                stage=dec.stage, op=dec.op, shape=dec.shape,
                workspace_bytes=dec.workspace_bytes, room_bytes=dec.room_bytes,
                route=dec.route, reason=dec.reason, platform=dec.platform,
            )


def test_w27e_4b_cohsex_and_invalid_static_emit_layout_receipts(monkeypatch):
    from common import collectives
    from gw import cohsex_sigma, ppm_sigma, production_report
    from tests.unit.test_unit_w24_host_staged_screening import _build_symmetric_crystal_pair

    mesh = _mesh2x2()
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=27054, nb_full=8, nb_sig=4, n_occ=3)
    ibz = pair["ibz"]
    wfns, meta, V_op = ibz["wfns"], ibz["meta"], ibz["V_q"]
    sh = NamedSharding(mesh, P(None, "x", "y"))

    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        production_report,
        "log_stage_row",
        lambda label, value, **kw: logged.append((str(label), str(value))),
    )

    # A) Resident Sigma_x emits a terse resident layout receipt.
    cohsex_sigma.compute_sigma_x(wfns, V_op, meta, mesh)
    assert any(lbl == "layout" and "Sigma_x:" in val and "resident" in val for lbl, val in logged), logged

    # B) Host-staged Sigma_x (2D sub-tile) emits a terse host-spill layout receipt.
    logged.clear()
    v_host = collectives.spill_to_q_host(V_op.values, delete=False)
    V_op_host = dataclasses.replace(V_op, values=v_host)
    cohsex_sigma.compute_sigma_x(wfns, V_op_host, meta, mesh, _force_subtile_2d=(2, 2))
    assert any(
        lbl == "layout" and "Sigma_x:" in val and "2x2 sub-tiles" in val and "host-spill" in val
        for lbl, val in logged
    ), logged

    # C) invalid_static host-streamed emits a terse invalid_static layout receipt.
    logged.clear()
    nq, n_mu = int(V_op.values.shape[0]), int(V_op.values.shape[1])
    om_spill = collectives.spill_to_q_host(
        jax.device_put(np.ones((nq, n_mu, n_mu), dtype=np.float64), sh), delete=True,
    )
    b_spill = collectives.spill_to_q_host(
        jax.device_put(np.asarray(V_op.values, dtype=np.complex128), sh), delete=True,
    )
    val_spill = collectives.spill_to_q_host(
        jax.device_put(np.zeros((nq, n_mu, n_mu), dtype=bool), sh), delete=True,
    )
    src = ppm_sigma._InvalidStaticSubtileSource(
        om_spill, b_spill, val_spill,
        n_invalid_q=np.full((nq,), n_mu * n_mu, dtype=np.int64),
        fallback_omega=1.0, mesh_xy=mesh,
    )
    q_wedge_tpl = dataclasses.replace(V_op, values=None, load=None)
    ppm_sigma._compute_invalid_static_sigma(
        wfns, src, None, meta, mesh, q_wedge=q_wedge_tpl,
        coulomb_hole=True, already_masked=True, sum_layout=None, _force_subtile_2d=(2, 2),
    )
    src.release_staging()
    assert any(
        lbl == "layout" and "invalid_static:" in val and "2x2 sub-tiles" in val and "host-spill" in val
        for lbl, val in logged
    ), logged


def test_w27e_4c_release_stage_caches_wired_and_chi_subtile_exception_cleanup(monkeypatch):
    import gw.gw_jax as gw_jax_mod
    import gw.w_isdf as w_isdf_mod
    from common import collectives
    from tests.unit.test_unit_w24_host_staged_screening import _build_symmetric_crystal_pair

    # A) Verify release_stage_caches() is wired at major stage boundaries in gw_jax.
    for fn_name in ("_prepare_isdf_carriers", "_persist_screening", "_run_oneshot_sigma"):
        assert "release_stage_caches()" in inspect.getsource(getattr(gw_jax_mod, fn_name))
    assert gw_jax_mod.release_stage_caches is runtime.release_stage_caches

    # Verify release_stage_caches actually invokes registered hooks cleanly.
    hit = []
    hook_name = "_w27e_test_hook"
    runtime.register_stage_cache_hook(hook_name, lambda: hit.append(True))
    try:
        invoked = runtime.release_stage_caches()
        assert hook_name in invoked and hit == [True]
    finally:
        runtime._REGISTERED_STAGE_CACHE_HOOKS.pop(hook_name, None)

    # B) Verify _run_minimax_chi releases QHostSpill hosts AND deletes GPU accs on mid-subtile error.
    mesh = _mesh2x2()
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=27055, nb_full=8, nb_sig=4, n_occ=3)
    ibz = pair["ibz"]
    wfns, meta = ibz["wfns"], ibz["meta"]
    quad = NS(
        tau=np.array([0.25, 0.75], dtype=np.float64),
        alpha=np.array([0.5, 0.5], dtype=np.float64),
    )

    created_hosts: list = []
    orig_alloc = collectives.allocate_q_host_spill

    def _track_alloc(*a, **kw):
        sp = orig_alloc(*a, **kw)
        created_hosts.append(sp)
        return sp

    call_n = [0]
    orig_write = collectives.write_q_host_subtile

    def _boom_on_second(*a, **kw):
        call_n[0] += 1
        if call_n[0] == 2:
            raise RuntimeError("injected mid-subtile failure")
        return orig_write(*a, **kw)

    monkeypatch.setattr(collectives, "allocate_q_host_spill", _track_alloc)
    monkeypatch.setattr(collectives, "write_q_host_subtile", _boom_on_second)
    with pytest.raises(RuntimeError, match="injected mid-subtile failure"):
        w_isdf_mod.compute_chi0(
            wfns, quad, meta, mesh,
            return_host_spill=True, _force_chi_subtile_2d=(2, 2),
        )
    assert len(created_hosts) == 1
    assert all(slot is None for slot in created_hosts[0].q_shards)

    # Resident accs path: exception mid-subtile deletes live GPU accumulators.
    created_accs: list = []
    orig_z_fn = w_isdf_mod._get_chi_resident_zeros_fn

    def _track_zeros(*a, **kw):
        fn = orig_z_fn(*a, **kw)

        def _wrapped():
            arr = fn()
            created_accs.append(arr)
            return arr

        return _wrapped

    upd_calls = [0]
    orig_upd_fn = w_isdf_mod._get_chi_subtile_resident_updater

    def _boom_upd(*a, **kw):
        fn = orig_upd_fn(*a, **kw)

        def _wrapped(*ua, **ukw):
            upd_calls[0] += 1
            if upd_calls[0] == 2:
                raise RuntimeError("injected resident subtile failure")
            return fn(*ua, **ukw)

        return _wrapped

    monkeypatch.setattr(w_isdf_mod, "_get_chi_resident_zeros_fn", _track_zeros)
    monkeypatch.setattr(w_isdf_mod, "_get_chi_subtile_resident_updater", _boom_upd)
    with pytest.raises(RuntimeError, match="injected resident subtile failure"):
        w_isdf_mod.compute_chi0(
            wfns, quad, meta, mesh,
            return_host_spill=False, _force_chi_subtile_2d=(2, 2),
        )
    assert len(created_accs) == 1
    assert created_accs[0].is_deleted()


# ---------------------------------------------------------------------------
# 5. P0-1 / P0-2: screening.py & minimax_screening.py caller safety
# ---------------------------------------------------------------------------


def test_w27e_5_gn_ppm_1q_d2h_serializes_above_pinned_burst_and_writable_tail_apply(monkeypatch):
    from common import collectives
    from gw.minimax_screening import finalize_host_staged_gn_ppm_fit
    from gw.screening import _submit_probe_1q_pole_writes

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_mu = 2, 16

    class _RecordingWriter:
        def __init__(self):
            self.calls: list[dict] = []

        def submit(self, spill, q0, arr, *, delete=True, overlap=True, flush_prior=True):
            self.calls.append(dict(
                spill=spill, q0=q0, dtype=np.dtype(arr.dtype),
                delete=delete, overlap=overlap, flush_prior=flush_prior,
            ))

    om_sp = collectives.allocate_q_host_spill((nq, n_mu, n_mu), np.float64, sh, preallocate=True)
    b_sp = collectives.allocate_q_host_spill((nq, n_mu, n_mu), np.complex128, sh, preallocate=True)
    v_sp = collectives.allocate_q_host_spill((nq, n_mu, n_mu), bool, sh, preallocate=True)
    a_sp = collectives.allocate_q_host_spill((nq, n_mu, n_mu), np.complex128, sh, preallocate=True)

    o_q = jax.device_put(np.ones((1, n_mu, n_mu), dtype=np.float64), sh)
    b_q = jax.device_put(np.ones((1, n_mu, n_mu), dtype=np.complex128), sh)
    g_q = jax.device_put(np.ones((1, n_mu, n_mu), dtype=bool), sh)
    anti_q = jax.device_put(np.ones((1, n_mu, n_mu), dtype=np.complex128), sh)

    # Local shard bytes:
    # - TRS (ordered=False): (o_q + b_q + g_q) = (8*8) * (8 + 16 + 1) = 1600 B.
    # - Broken-TRS (ordered=True): includes anti_q (+16 B/elem) = (8*8) * (8 + 16 + 1 + 16) = 2624 B.
    shard_sum_trs = 64 * 25
    shard_sum_ordered = 64 * 41

    # A) Strictly below ordered threshold -> keeps overlap=True, flush_prior=False for (Omega, B, valid).
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", shard_sum_ordered + 1)
    w_small = _RecordingWriter()
    _submit_probe_1q_pole_writes(
        w_small, 0,
        Omega_host=om_sp, B_host=b_sp, valid_host=v_sp, a_odd_host=a_sp,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=anti_q, ordered=True,
    )
    assert len(w_small.calls) == 4
    assert w_small.calls[0]["overlap"] is False and w_small.calls[0]["flush_prior"] is False
    assert all(c["overlap"] is True and c["flush_prior"] is False for c in w_small.calls[1:])

    # A2) Between TRS and ordered thresholds -> ordered=False overlaps, ordered=True serializes (anti_q counted!).
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", shard_sum_trs + 1)
    w_trs = _RecordingWriter()
    _submit_probe_1q_pole_writes(
        w_trs, 0,
        Omega_host=om_sp, B_host=b_sp, valid_host=v_sp, a_odd_host=None,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=None, ordered=False,
    )
    assert len(w_trs.calls) == 3
    assert all(c["overlap"] is True and c["flush_prior"] is False for c in w_trs.calls)

    w_ord_ser = _RecordingWriter()
    _submit_probe_1q_pole_writes(
        w_ord_ser, 0,
        Omega_host=om_sp, B_host=b_sp, valid_host=v_sp, a_odd_host=a_sp,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=anti_q, ordered=True,
    )
    assert len(w_ord_ser.calls) == 4
    assert all(c["overlap"] is False and c["flush_prior"] is True for c in w_ord_ser.calls)

    # B) At or above ordered threshold -> serializes ALL submits (overlap=False, flush_prior=True).
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", shard_sum_ordered)
    w_big = _RecordingWriter()
    _submit_probe_1q_pole_writes(
        w_big, 0,
        Omega_host=om_sp, B_host=b_sp, valid_host=v_sp, a_odd_host=a_sp,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=anti_q, ordered=True,
    )
    assert len(w_big.calls) == 4
    assert all(c["overlap"] is False and c["flush_prior"] is True for c in w_big.calls)

    # C) Writable preallocated QHostSpill in tail_cpu_apply mutates in place (zero copy!),
    #    while read-only buffers defensively copy and still produce identical results.
    nq_t, mu_t = 1, 64  # 4096 modes -> tail budget = 4096 // 1000 = 4 modes
    rng = np.random.default_rng(27055)
    om_vals = rng.uniform(0.5, 2.0, size=(nq_t, mu_t, mu_t)).astype(np.float64)
    # Inject 1 extreme low outlier (< 0.001x median) within budget so tail_cpu_apply triggers.
    om_vals[0, 0, 0] = 1e-6
    b_vals = (rng.normal(size=(nq_t, mu_t, mu_t)) + 1j * rng.normal(size=(nq_t, mu_t, mu_t))).astype(np.complex128)
    val_vals = np.ones((nq_t, mu_t, mu_t), dtype=bool)

    def _fill_prealloc(writable: bool):
        om_h = collectives.allocate_q_host_spill((nq_t, mu_t, mu_t), np.float64, sh, preallocate=True)
        b_h = collectives.allocate_q_host_spill((nq_t, mu_t, mu_t), np.complex128, sh, preallocate=True)
        v_h = collectives.allocate_q_host_spill((nq_t, mu_t, mu_t), bool, sh, preallocate=True)
        for s_om, s_b, s_v in zip(
            jax.device_put(om_vals, sh).addressable_shards,
            jax.device_put(b_vals, sh).addressable_shards,
            jax.device_put(val_vals, sh).addressable_shards,
        ):
            dev = s_om.device
            om_h.q_shards[0][dev][:] = np.asarray(s_om.data)
            b_h.q_shards[0][dev][:] = np.asarray(s_b.data)
            v_h.q_shards[0][dev][:] = np.asarray(s_v.data)
            if not writable:
                om_h.q_shards[0][dev].setflags(write=False)
                b_h.q_shards[0][dev].setflags(write=False)
        return om_h, b_h, v_h

    om_w, b_w, v_w = _fill_prealloc(writable=True)
    orig_om_ids = {d: id(arr) for d, arr in om_w.q_shards[0].items()}
    orig_b_ids = {d: id(arr) for d, arr in b_w.q_shards[0].items()}
    om_w2, b_w2, _, st_w = finalize_host_staged_gn_ppm_fit(
        om_w, b_w, v_w, z_probe=1j, fallback_omega=1.0,
        n_valid=mu_t * mu_t, omega_min_raw=float(om_vals.min()),
        omega_max_raw=float(om_vals.max()), coarsen_extreme_tails=True,
        ordered=False, q_neg_index=np.array([0], dtype=np.int32), xy_mesh=mesh,
    )
    assert st_w["n_tail_low"] >= 1
    # Zero-copy in-place update on writable buffers!
    assert {d: id(arr) for d, arr in om_w2.q_shards[0].items()} == orig_om_ids
    assert {d: id(arr) for d, arr in b_w2.q_shards[0].items()} == orig_b_ids

    om_r, b_r, v_r = _fill_prealloc(writable=False)
    om_r2, b_r2, _, st_r = finalize_host_staged_gn_ppm_fit(
        om_r, b_r, v_r, z_probe=1j, fallback_omega=1.0,
        n_valid=mu_t * mu_t, omega_min_raw=float(om_vals.min()),
        omega_max_raw=float(om_vals.max()), coarsen_extreme_tails=True,
        ordered=False, q_neg_index=np.array([0], dtype=np.int32), xy_mesh=mesh,
    )
    assert st_r["n_tail_low"] == st_w["n_tail_low"]
    for d in om_w2.q_shards[0]:
        np.testing.assert_array_equal(om_w2.q_shards[0][d], om_r2.q_shards[0][d])
        np.testing.assert_array_equal(b_w2.q_shards[0][d], b_r2.q_shards[0][d])

    # D) Verify screening.py restores spilled roles with consume=True.
    import gw.screening as scr_mod
    src_cs = inspect.getsource(scr_mod.compute_screening)
    assert "restore_from_host(val.values, consume=True)" in src_cs
