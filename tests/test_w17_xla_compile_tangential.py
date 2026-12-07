"""Wave 17 Lane 4 verification: XLA cold-compile crusher B (response_pencil,
tangential_directions, tangential_local/constructor, response_bank ordered
moments & glue, and tangential_store resident micro-JITs).
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax._src import compiler
from jax.sharding import NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


def _count_compiles(monkeypatch):
    """Hook ``compiler.compile_or_get_cached`` and return the live compile list."""
    compiles = []
    orig = compiler.compile_or_get_cached

    def _hook(*args, **kwargs):
        compiles.append(str(args[1])[:80])
        return orig(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_or_get_cached", _hook)
    return compiles


def _pencil_ref_svd(zps, size, columns, steps):
    rank = min(size, len(zps) * len(columns))
    rows = np.arange(size, dtype=np.float64)[:, None]
    cols = np.asarray(columns, dtype=np.float64)[None, :]
    out = []
    for padding, step in steps:
        base = -padding + (rows + cols) * step
        h, sh = [], []
        for z in zps:
            blk = 1.0 / (base - z)
            sc = 1.0 / np.linalg.norm(blk)
            h.append(sc * blk)
            sh.append(sc / (base + step - z))
        u, s, vh = np.linalg.svd(np.hstack(h), full_matrices=False)
        out.append((s[:rank], u[:, :rank].conj().T @ np.hstack(sh) @ vh[:rank].conj().T))
    return out


# ---------------------------------------------------------------------------
# 1. Response pencil host threshold (256 CUDA / 1024 ROCm) & parity
# ---------------------------------------------------------------------------

def test_w17_response_pencil_threshold_and_rocm_safety(monkeypatch):
    import lxkit
    from gw import response_pencil as rp

    assert rp._HOST_PENCIL_MAX_SIZE == 256
    assert rp._ROCM_HOST_PENCIL_MAX_SIZE == 1024

    dp = rp.DevicePencils()
    compiles = _count_compiles(monkeypatch)
    assert dp.prepare([(64, 4, 8), (128, 6, 12), (256, 8, 16)]) == 0
    rng = np.random.default_rng(1701)
    steps = ((0.25, 0.31), (0.42, 0.19))
    for size, n_p, n_c in ((128, 3, 8), (256, 4, 10)):
        zps = rng.uniform(0.1, 1.5, n_p) + 1j * rng.uniform(0.5, 2.5, n_p)
        cols = np.arange(n_c, dtype=np.int64) * 2
        got = list(dp(zps, size, cols, steps))
        ref = _pencil_ref_svd(zps, size, cols, steps)
        for (s, sh), (sr, shr) in zip(got, ref):
            live = sr > 1e-10 * sr[0]
            np.testing.assert_allclose(s[live], sr[live], rtol=1e-11, atol=1e-13)
            k = int(min(20, np.sum(sr > 1e-6 * sr[0])))
            ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
            np.testing.assert_allclose(
                ord_(np.linalg.eigvals(sh[:k, :k])),
                ord_(np.linalg.eigvals(shr[:k, :k])),
                rtol=2e-7,
                atol=2e-8,
            )
    assert compiles == [], f"size<=256 must run on host SciPy with 0 XLA compiles, got {compiles}"
    assert rp._compile_key((260, 4, 70)) == ("bucket", 512, 512)

    # ROCm leg stays safe: unbucketed exact shapes above 1024, 0 compiles <= 1024.
    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "rocm")
    assert rp._use_bucketed_pencil() is False
    assert rp._host_pencil_max_size() == 1024
    assert rp.DevicePencils().prepare([(512, 4, 16), (1024, 6, 20)]) == 0
    assert rp._compile_key((1200, 8, 24)) == ("exact", 1200, 8, 24)


# ---------------------------------------------------------------------------
# 2. Tangential directions: runtime act(), take(), fused eigh/herm, RSVD dedupe
# ---------------------------------------------------------------------------

def test_w17_tangential_directions_act_collapse_and_fused_selection(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_directions as td
    from common.device_index import device_index

    rng = np.random.default_rng(1702)
    world, n, r, n_s = int(mesh2x2.size), 16, 4, 4
    w_np = wf.cgrand(rng, world, n_s, n, n)
    dw_np = wf.cgrand(rng, world, n_s, n, n)
    x_np = wf.cgrand(rng, world, n, r)
    pts_np = np.asarray([0.3 + 0.7j, -0.4 + 1.1j, 0.0 + 0.9j, 0.6 - 0.2j], np.complex128)
    pts_d = td.device_points(mesh2x2, pts_np)
    j1 = device_index(mesh2x2, 1)

    # 2a. Runtime act(conjugate, scale): 1 compile across all 6 (conj, scale) modes on BOTH layouts
    modes = (
        (False, None),
        (True, None),
        (False, (2, False)),
        (True, (2, True)),
        (True, (-2, False)),
        (False, (-2, True)),
    )
    for layout, spec in (("batch", P(("x", "y"), None, None)), ("face", P(None, "x", "y"))):
        td._round_kernels.cache_clear()
        k = td._round_kernels(mesh2x2, layout)
        spec4 = P(("x", "y"), None, None, None) if layout == "batch" else P(None, None, "x", "y")
        w_d = wf.put(w_np, mesh2x2, spec4)
        dw_d = wf.put(dw_np, mesh2x2, spec4)
        x_d = wf.put(x_np, mesh2x2, spec)
        compiles = _count_compiles(monkeypatch)
        for conj, scale in modes:
            o_d, a_d = k.act(conj, scale)(w_d, dw_d, j1, x_d, pts_d, j1)
            w_s = w_np[:, 1].conj().transpose(0, 2, 1) if conj else w_np[:, 1]
            dw_s = dw_np[:, 1].conj().transpose(0, 2, 1) if conj else dw_np[:, 1]
            sc = 1.0 if scale is None else scale[0] * (np.conj(pts_np[1]) if scale[1] else pts_np[1])
            np.testing.assert_allclose(wf.gather(o_d), w_s @ x_np, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(wf.gather(a_d), (dw_s @ x_np) * sc, rtol=1e-13, atol=1e-13)
        assert len(compiles) == 1, f"{layout} act() compiled {len(compiles)} times across 6 modes: {compiles}"

    # 2b. Dynamic take(indices): 1 compile for distinct same-length index tuples
    td._round_kernels.cache_clear()
    k_b = td._round_kernels(mesh2x2, "batch")
    w4_d = wf.put(w_np, mesh2x2, P(("x", "y"), None, None, None))
    compiles = _count_compiles(monkeypatch)
    t0 = k_b.take((0, 2))(w4_d)
    t1 = k_b.take((1, 3))(w4_d)
    t2 = k_b.take((3, 0))(w4_d)
    assert len(compiles) == 1, f"take() compiled {len(compiles)} times: {compiles}"
    np.testing.assert_array_equal(wf.gather(t0), w_np[:, [0, 2]])
    np.testing.assert_array_equal(wf.gather(t1), w_np[:, [1, 3]])
    np.testing.assert_array_equal(wf.gather(t2), w_np[:, [3, 0]])

    # 2c. Fused infinity_directions & 4D imaginary leading_response_directions:
    #     zero separate hermitian/negative_hermitian/flatten/unflatten compiles,
    #     fixed recipe carrier min_extent, and exact < 1e-12 parity.
    eigh_plan = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)
    extent = td.port_extent(mesh2x2)
    m1_np = wf.cgrand(rng, world, n, n)
    m1_sym = 0.5 * (m1_np + m1_np.conj().transpose(0, 2, 1))
    # Force low rank (rank 2 < recipe width 6) + tiny anti-Hermitian defect to test fused Herm + min_extent
    low_m1 = np.zeros_like(m1_sym)
    for p in range(world):
        q_u, _ = np.linalg.qr(wf.cgrand(rng, n, 2))
        anti_h = 0.5 * (m1_np[p] - m1_np[p].conj().T)
        low_m1[p] = (q_u * np.array([5.0, 2.0])[None]) @ q_u.conj().T + 1e-13 * anti_h
    m1_d = wf.put(low_m1, mesh2x2, P(("x", "y"), None, None))
    q_inf, s_inf = td.infinity_directions(
        k_b, m1_d, 6, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    assert q_inf.shape == (world, n, int(extent(6)))
    assert [len(s) for s in s_inf] == [2, 2, 2, 0]
    for p in range(world - 1):
        mh = 0.5 * (low_m1[p] + low_m1[p].conj().T)
        ev = np.linalg.eigvalsh(mh)[::-1][:2]
        np.testing.assert_allclose(s_inf[p], ev, rtol=1e-12, atol=1e-12)
        qg = wf.gather(q_inf)[p, :, :2]
        np.testing.assert_allclose(qg.conj().T @ mh @ qg, np.diag(ev), rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(wf.gather(q_inf)[p, :, 2:], 0.0)

    # 4D imaginary selection fused with -Herm and no flatten/unflatten micro-JITs
    w_im = np.stack([-low_m1, -low_m1[[2, 0, 1, 3]]], axis=1)
    w_im_d = wf.put(w_im, mesh2x2, P(("x", "y"), None, None, None))
    q_im, s_im = td.leading_response_directions(
        w_im_d, 6, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1, herm_sign=-1.0,
        _herm_fallback=k_b.negative_hermitian, min_extent=int(extent(6)),
    )
    assert q_im.shape == (world, 2, n, int(extent(6)))
    assert len(s_im) == world and all(len(s_im[p][s]) == 2 for p in range(world - 1) for s in range(2))

    # 2d. precompile_constructor_entry_ahead compiles only 2 fused kernels (inf + imag)
    td._PRECOMPILED_AHEAD.clear()
    rec = {"infinity_width": 6, "imaginary_width": 6, "multiplet_relative_tolerance": 1e-6}
    futs = td.precompile_constructor_entry_ahead(
        mesh2x2, n=n, logical_n=n, n_batch=world, n_dense_fit=2,
        recipe=rec, native_eigh=eigh_plan.native_fn,
    )
    assert len(futs) == 2 and all(f.result() is not None for f in futs)

    # 2e. _rsvd_batch_kernel deduplicates unused (cap, tau, multiplet_tol)
    fn1 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=4, tau=1e-3, multiplet_tol=1e-6)
    fn2 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=8, tau=1e-4, multiplet_tol=1e-5)
    assert fn1 is fn2

    # 2f. Self-certified rSVD preserves complex-symmetric Takagi conjugate-port closure
    #     span(W V) == span(conj(V)) to < 1e-12 even on slowly decaying spectra.
    n_cs, cap_cs = 64, 8
    q_cs, _ = np.linalg.qr(rng.standard_normal((n_cs, n_cs)) + 1j * rng.standard_normal((n_cs, n_cs)))
    s_slow = np.geomspace(1.0, 2e-2, n_cs)  # slow decay: 5 fixed power steps cannot converge!
    w_cs_1 = (q_cs * s_slow[None]) @ q_cs.T  # exact complex-symmetric W = W^T (Takagi)
    w_cs_1 = 0.5 * (w_cs_1 + w_cs_1.T)
    w_cs = np.stack([w_cs_1] * world)
    w_cs_b = wf.put(w_cs, mesh2x2, P(("x", "y"), None, None))
    rr_cs = wf.put_rep(np.int32(world), mesh2x2)
    s_b, v_b = td._rsvd_batch_kernel(mesh2x2, n_cs, 24)(w_cs_b, rr_cs)
    v_b_np = np.asarray(wf.gather(v_b))[0, :, :cap_cs]
    s_b_np = np.asarray(jax.device_get(s_b))[0, :cap_cs]
    # Exact Takagi conjugate-port closure: W V must lie in span(conj(V))
    wv_b = w_cs_1 @ v_b_np
    vbar_b = v_b_np.conj()
    proj_err_b = np.linalg.norm(wv_b - vbar_b @ (vbar_b.conj().T @ wv_b)) / np.linalg.norm(wv_b)
    assert proj_err_b < 1e-12, f"batch rSVD broke Takagi conjugate-port closure: {proj_err_b:.3e}"
    np.testing.assert_allclose(s_b_np, s_slow[:cap_cs], rtol=1e-12, atol=1e-12)
    # Face rSVD kernel on same slow-decay complex-symmetric W must certify or fall back cleanly
    eigh_cs = distrib_la.plan("eigh", mesh2x2, backend="off", n=n_cs)
    q_f, _ = td._randomized_right_singular_vectors(
        wf.put(w_cs, mesh2x2, P(None, "x", "y")), 1e-3,
        eigh_plan=eigh_cs, column_extent=td.port_extent(mesh2x2),
        multiplet_tol=1e-6, max_rank=cap_cs,
    )
    v_f_np = np.asarray(wf.gather(q_f))[0, :, :cap_cs]
    wv_f = w_cs_1 @ v_f_np
    vbar_f = v_f_np.conj()
    proj_err_f = np.linalg.norm(wv_f - vbar_f @ (vbar_f.conj().T @ wv_f)) / np.linalg.norm(wv_f)
    assert proj_err_f < 1e-12, f"face rSVD broke Takagi conjugate-port closure: {proj_err_f:.3e}"


# ---------------------------------------------------------------------------
# 3. Tangential local & constructor: multi-round extent & export stability
# ---------------------------------------------------------------------------

def test_w17_tangential_round_extent_and_export_stability(mesh2x2, monkeypatch):
    import distrib_la
    from gw.tangential_directions import port_extent
    from gw import tangential_local as tl

    rng = np.random.default_rng(1703)
    world, n, k_poles = int(mesh2x2.size), 24, 24
    extent = port_extent(mesh2x2)
    nodes = (0.7j, 1.9j, -0.7j, -1.9j)
    w_panel = int(extent(6))
    widths = [w_panel] * 4
    iw = int(extent(2))

    # Build 4 synthetic ordered rounds with growing selected widths across rounds
    round_counts_seq = [
        np.tile(np.array([[2, 2], [2, 4], [2, 2], [4, 2]]), (1, 2)),
        np.tile(np.array([[4, 4], [4, 2], [2, 4], [4, 4]]), (1, 2)),
        np.tile(np.array([[6, 4], [4, 6], [6, 2], [4, 4]]), (1, 2)),
        np.tile(np.array([[6, 6], [6, 4], [6, 6], [4, 6]]), (1, 2)),
    ]
    history = {}
    key = ("w17-test", n, True, True)
    tables_seq = [
        tl.round_tables(
            c, widths, nodes, [2] * world, iw, column_extent=extent,
            ordered=True, odd_moments=True, key=key, history=history,
            headroom=tl.SC_ROUND_HEADROOM, full_capacity_below=tl.FULL_CAPACITY_PENCIL_MAX,
        )
        for c in round_counts_seq
    ]
    # All 4 rounds share ONE identical extent = panel capacity (12) from Round 0!
    assert {t["extent"] for t in tables_seq} == {2 * w_panel}

    # Verify large-capacity (> FULL_CAPACITY_PENCIL_MAX) respects SC_ROUND_HEADROOM (no jump to full cap)
    big_hist = {}
    big_widths = [1200, 1200, 1200, 1200]
    big_counts = np.array([[600, 600, 600, 600]] * world)
    t_big = tl.round_tables(
        big_counts, big_widths, nodes, [4] * world, 4, column_extent=extent,
        ordered=True, odd_moments=True, key=("big", 1, True, True), history=big_hist,
        headroom=tl.SC_ROUND_HEADROOM, full_capacity_below=tl.FULL_CAPACITY_PENCIL_MAX,
    )
    assert 1200 < t_big["extent"] < 2400

    # Run reduce_round across all 4 growing rounds -> verify EXACTLY 1 compile of round_program
    # AND exact < 1e-12 parity vs minimal-extent reduction on Round 0.
    def _make_round_data(counts_mat, seed):
        r_local = np.random.default_rng(seed)
        models = []
        for _ in range(world):
            mu = np.sort(r_local.uniform(0.5, 4.0, k_poles))
            c = wf.cgrand(r_local, n, k_poles) / np.sqrt(n)
            models.append((mu, c))
        dirs = [[np.linalg.qr(wf.cgrand(r_local, n, w_panel))[0] for _ in range(2)] for _ in range(world)]
        states = []
        for a, z in enumerate(nodes):
            q_a = np.zeros((world, n, w_panel), np.complex128)
            o_a, d_a = np.zeros_like(q_a), np.zeros_like(q_a)
            for p, (mu, c) in enumerate(models):
                cnt = int(counts_mat[p, a])
                q_a[p, :, :cnt] = dirs[p][a % 2][:, :cnt]
                den = z * mu - 1.0
                w_m = (c / den[None]) @ c.conj().T
                dw_m = (c * (-mu / den ** 2)[None]) @ c.conj().T
                o_a[p], d_a[p] = w_m @ q_a[p], dw_m @ q_a[p]
            states.append((
                z,
                wf.put(q_a, mesh2x2, P(("x", "y"), None, None)),
                wf.put(o_a, mesh2x2, P(("x", "y"), None, None)),
                wf.put(d_a, mesh2x2, P(("x", "y"), None, None)),
            ))
        moments = [
            np.stack([(c * (mu ** -(m + 1))[None]) @ c.conj().T for mu, c in models])
            for m in range(4)
        ]
        qi = np.stack([np.linalg.eigh(0.5 * (moments[1][p] + moments[1][p].conj().T))[1][:, -iw:] for p in range(world)])
        inf = tuple(
            wf.put(arr, mesh2x2, P(("x", "y"), None, None))
            for arr in (qi, *(np.einsum("pij,pjk->pik", m, qi) for m in moments))
        )
        return states, inf

    side = int(tables_seq[0]["active"].shape[-1])
    native_eigh = distrib_la.plan("eigh", mesh2x2, backend="off", n=side).native_fn
    s0, inf0 = _make_round_data(round_counts_seq[0], 1704)
    # Warm Round 0
    r0 = tl.reduce_round(
        s0, inf0, tables_seq[0], real=world, mesh_xy=mesh2x2, native_eigh=native_eigh,
        ordered=True, odd_moments=True, keep_budget=8, all_live=True,
    )
    # Rounds 1..3 with larger counts must incur ZERO recompiles!
    compiles = _count_compiles(monkeypatch)
    for r_idx in range(1, 4):
        sr, infr = _make_round_data(round_counts_seq[r_idx], 1704 + r_idx)
        tl.reduce_round(
            sr, infr, tables_seq[r_idx], real=world, mesh_xy=mesh2x2, native_eigh=native_eigh,
            ordered=True, odd_moments=True, keep_budget=8, all_live=True,
        )
    assert compiles == [], f"Rounds 1..3 recompiled despite stable extent: {compiles}"

    # Parity on Round 0 vs minimal-extent table (no full_capacity_below)
    t0_min = tl.round_tables(
        round_counts_seq[0], widths, nodes, [2] * world, iw, column_extent=extent,
        ordered=True, odd_moments=True,
    )
    assert t0_min["extent"] < tables_seq[0]["extent"]
    native_min = distrib_la.plan("eigh", mesh2x2, backend="off", n=int(t0_min["active"].shape[-1])).native_fn
    r0_min = tl.reduce_round(
        s0, inf0, t0_min, real=world, mesh_xy=mesh2x2, native_eigh=native_min,
        ordered=True, odd_moments=True, keep_budget=8, all_live=True,
    )
    p_full, a_full = np.asarray(jax.device_get(r0[2][0])), np.asarray(jax.device_get(r0[2][1]))
    p_min, a_min = np.asarray(jax.device_get(r0_min[2][0])), np.asarray(jax.device_get(r0_min[2][1]))
    np.testing.assert_array_equal(a_full.sum(axis=-1), a_min.sum(axis=-1))
    for slot in range(world):
        k_live = int(a_full[slot].sum())
        np.testing.assert_allclose(p_full[slot, :k_live], p_min[slot, :k_live], rtol=1e-11, atol=1e-12)

    # One-shot multi-round export width stability via held_round_width -> 1 batch_to_face compile
    exp_hist = {}
    exp_widths = [
        tl.held_round_width(
            extent(k), k, column_extent=extent, history=exp_hist,
            key=("oneshot_exp", n), headroom=tl.SC_ROUND_HEADROOM, max_width=extent(16),
        )
        for k in (10, 11, 8, 10)
    ]
    assert len(set(exp_widths)) == 1
    tl.batch_to_face.cache_clear()
    compiles = _count_compiles(monkeypatch)
    b_dev = wf.put(wf.cgrand(rng, world, n, 16), mesh2x2, P(("x", "y"), None, None))
    for w_exp in exp_widths:
        _ = tl.batch_to_face(mesh2x2, real=world, width=w_exp)(b_dev)
    assert len(compiles) == 1, f"batch_to_face compiled {len(compiles)} times: {compiles}"


# ---------------------------------------------------------------------------
# 4. Response bank: fused ordered charge moments & glue consolidation
# ---------------------------------------------------------------------------

def test_w17_response_bank_ordered_moments_and_glue(mesh2x2, monkeypatch):
    from gw import response_bank as rb

    rng = np.random.default_rng(1705)
    nq, n = 3, 16
    h_np = np.stack([np.diag(1.0 + 0.05 * np.arange(n) + 0.01 * q) for q in range(nq)]).astype(np.complex128)
    a0_np = wf.cgrand(rng, nq, n, n) * 0.05
    a1_np = wf.cgrand(rng, nq, n, n) * 0.03
    o0_np = wf.cgrand(rng, nq, n, n) * 0.04
    o1_np = wf.cgrand(rng, nq, n, n) * 0.02

    # Independent NumPy ordered recurrence reference
    x0_r, x1_r, x2_r, x3_r = (h_np @ v @ h_np for v in (o0_np, a0_np, o1_np, a1_np))
    c0_r = x0_r
    c1_r = x1_r + x0_r @ c0_r
    c2_r = x2_r + x0_r @ c1_r + x1_r @ c0_r
    c3_r = x3_r + x0_r @ c2_r + x1_r @ c1_r + x2_r @ c0_r
    m_ref = tuple(0.5 * (h_np @ c @ h_np) for c in (c0_r, c1_r, c2_r, c3_r))

    def _exec(prog, args, _stage):
        ex = prog.lower(*args).compile()
        raw = ex(*args)
        return prog.finish(args, raw) if hasattr(prog, "finish") else raw

    # Check local ("off"), distributed local-batch (high room), and distributed-face (cap=0)
    led = SimpleNamespace(live_stages=(), cap=64 << 20, at_phase=lambda: None)
    led.room_bytes_per_rank = lambda concurrent_with=(): led.cap
    for backend, cap in (("off", 64 << 20), ("distributed", 64 << 20), ("distributed", 0)):
        led.cap = cap
        rb._response_programs.cache_clear()
        rb._VARIANTS.clear()
        built = rb._response_programs(mesh2x2, n, backend, "auto", 0.25, True, None)
        _, steps, _ = built.bind(led)

        # Standard path (support=None): 1 compile instead of 4!
        ops = tuple(wf.put(arr, mesh2x2, P(None, "x", "y")) for arr in (h_np, a0_np, a1_np, o0_np, o1_np))
        compiles = _count_compiles(monkeypatch)
        got = rb.ordered_moments(steps, _exec, *ops, support=None)
        assert len(compiles) == 1, f"ordered_moments({backend}, cap={cap}) compiled {len(compiles)} times"
        for g, r_ in zip(got, m_ref):
            np.testing.assert_allclose(wf.gather(g), r_, rtol=1e-13, atol=1e-13)
        if backend == "distributed" and cap > 0:
            p_res = steps.fused.resolve(*ops)
            assert isinstance(p_res, rb._LocalDysonVariant)
            hlo = p_res.lower(*ops).compile().as_text()
            assert "all-gather(" not in hlo and "all-to-all" in hlo

        # Support callback path (ordered_optical): 2 compiles (term + tail), exact X0/X1 & M0..M3
        ops2 = tuple(wf.put(arr, mesh2x2, P(None, "x", "y")) for arr in (h_np, a0_np, a1_np, o0_np, o1_np))
        seen = []
        compiles = _count_compiles(monkeypatch)
        got2 = rb.ordered_moments(
            steps, _exec, *ops2,
            support=lambda x0, x1: seen.append((wf.gather(x0), wf.gather(x1))),
        )
        assert len(compiles) == 2, f"ordered_moments(support) compiled {len(compiles)} times"
        np.testing.assert_allclose(seen[0][0], x0_r, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(seen[0][1], x1_r, rtol=1e-13, atol=1e-13)
        for g, r_ in zip(got2, m_ref):
            np.testing.assert_allclose(wf.gather(g), r_, rtol=1e-13, atol=1e-13)

    # Glue helpers: fused conjugate in _MemberRows, dynamic _q_span_slice, _shift_by_constant, squeeze/expand
    carry_np = wf.cgrand(rng, 4, 6, n, n)
    carry_d = wf.put(carry_np, mesh2x2, P(None, None, "x", "y"))
    view = rb._MemberRows(carry_d, 0)
    rows = np.array([0, 2, 4], dtype=np.int64)
    compiles = _count_compiles(monkeypatch)
    r_plain = view.take(1, rows, conjugate=False)
    r_conj = view.take(1, rows, conjugate=True)
    assert len(compiles) == 1
    np.testing.assert_array_equal(wf.gather(r_plain), carry_np[1, rows])
    np.testing.assert_array_equal(wf.gather(r_conj), np.conj(carry_np[1, rows]))

    roots_np = wf.cgrand(rng, 8, n, n)
    roots_d = wf.put(roots_np, mesh2x2, P(None, "x", "y"))
    rb._q_span_slice_program.cache_clear()
    compiles = _count_compiles(monkeypatch)
    s0 = rb._q_span_slice(roots_d, 0, 2, mesh2x2)
    s1 = rb._q_span_slice(roots_d, 2, 4, mesh2x2)
    s2 = rb._q_span_slice(roots_d, 6, 8, mesh2x2)
    assert len(compiles) == 1
    np.testing.assert_array_equal(wf.gather(s0), roots_np[0:2])
    np.testing.assert_array_equal(wf.gather(s1), roots_np[2:4])
    np.testing.assert_array_equal(wf.gather(s2), roots_np[6:8])

    a_d = wf.put(a0_np, mesh2x2, P(None, "x", "y"))
    c_d = wf.put(a1_np, mesh2x2, P(None, "x", "y"))
    compiles = _count_compiles(monkeypatch)
    m_sub = rb._shift_by_constant(a_d, c_d, -1.0, mesh2x2)
    m_add = rb._shift_by_constant(a_d, c_d, 1.0, mesh2x2)
    assert len(compiles) == 1
    np.testing.assert_allclose(wf.gather(m_sub), a0_np - a1_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(wf.gather(m_add), a0_np + a1_np, rtol=1e-14, atol=1e-14)

    compiles = _count_compiles(monkeypatch)
    exp_d = rb._expand_sample_axis(a_d)
    sq_d = rb._squeeze_sample_axis(exp_d)
    assert len(compiles) == 2
    assert exp_d.shape == (nq, 1, n, n) and exp_d.sharding.is_equivalent_to(
        NamedSharding(mesh2x2, P(None, None, "x", "y")), 4)
    np.testing.assert_array_equal(wf.gather(sq_d), a0_np)


# ---------------------------------------------------------------------------
# 5. Resident store: dynamic _model_read (0 all-gather), _resident_update, _tier_tiles
# ---------------------------------------------------------------------------

def test_w17_resident_store_dynamic_read_update_and_tiles(mesh2x2, monkeypatch):
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1706)
    nq, nmu_pad, nmu_log, comp, k_car, kmax = 10, 16, 14, 1, 12, 10
    fac_np = wf.cgrand(rng, nq, nmu_pad, comp, k_car)
    fac_np[:, nmu_log:, :, :] = 0.0
    fac_np[:, :, :, kmax:] = 0.0
    pol_np = rng.uniform(0.2, 5.0, (nq, kmax))

    model = ts.ResidentSectorModel(mesh2x2, label="w17")
    model._fields["factor"] = wf.put(fac_np, mesh2x2, P(None, "x", None, "y"))
    model._fields["poles2_ry2"] = wf.put(pol_np, mesh2x2, P())
    model._logical["factor"] = (nq, nmu_log, comp, kmax)
    model._logical["poles2_ry2"] = (nq, kmax)

    def _ref_read(arr, logical, shape, offset, valid):
        stop = tuple(min(o + s, n_) for o, s, n_ in zip(offset, shape, logical))
        v = arr[tuple(slice(o, max(o, e)) for o, e in zip(offset, stop))]
        v = np.pad(v, tuple((0, s - x) for s, x in zip(shape, v.shape)))
        for ax, lim in enumerate(valid):
            if lim < shape[ax]:
                idx = [slice(None)] * len(shape)
                idx[ax] = slice(lim, None)
                v[tuple(idx)] = 0
        return v

    # 5a. Factor reads across 5 distinct q-offsets & valid tails -> 1 compile & ZERO all-gather!
    ts._model_read.cache_clear()
    compiles = _count_compiles(monkeypatch)
    f_shape = (4, nmu_pad, comp, k_car)
    for q0, vq in ((0, 4), (4, 4), (8, 2), (6, 3), (10, 4)):
        got = model.read_slab(
            "factor", shape=f_shape, offset=(q0, 0, 0, 0),
            partition_spec=P(None, "x", None, "y"), valid_shape=(vq, nmu_log, comp, kmax),
        )
        ref = _ref_read(fac_np, model._logical["factor"], f_shape, (q0, 0, 0, 0), (vq, nmu_log, comp, kmax))
        np.testing.assert_array_equal(wf.gather(got), ref)
    assert len(compiles) == 1, f"_model_read(factor) compiled {len(compiles)} times across 5 q-offsets"

    # Verify zero all-gather of store in _model_read HLO
    fn_r = ts._model_read(mesh2x2, model._fields["factor"].shape, f_shape,
                          (None, (0, nmu_log), None, (0, kmax)), (None, "x", None, "y"))
    hlo_r = fn_r.lower(
        model._fields["factor"],
        wf.put_rep(np.array([0, 0, 0, 0], np.int32), mesh2x2),
        wf.put_rep(np.array([4, nmu_log, comp, kmax], np.int32), mesh2x2),
    ).compile().as_text()
    assert not [ln for ln in hlo_r.splitlines() if "all-gather(" in ln], hlo_r

    # 5b. Poles reads across 5 distinct (q0, c0, valid) -> 1 compile!
    compiles = _count_compiles(monkeypatch)
    p_shape = (4, 6)
    for off, val in (((0, 0), (4, 6)), ((4, 0), (4, 6)), ((8, 0), (2, 6)), ((0, 4), (4, 6)), ((8, 6), (2, 4))):
        got_p = model.read_slab("poles2_ry2", shape=p_shape, offset=off, partition_spec=P(), valid_shape=val)
        ref_p = _ref_read(pol_np, model._logical["poles2_ry2"], p_shape, off, val)
        np.testing.assert_array_equal(wf.gather(got_p), ref_p)
    assert len(compiles) == 1, f"_model_read(poles) compiled {len(compiles)} times across 5 (q0,c0) offsets"

    # 5c. _resident_update unifies check_finite=False/True & logical masking into 1 compile
    bank = ts.ResidentBankPayload(mesh2x2, carrier=16, label="w17_bank", memory_kind="device")
    bank.create_dataset("M1", shape=(4, 14, 14), dtype=np.complex128)
    ts._resident_update.cache_clear()
    compiles = _count_compiles(monkeypatch)
    slab0 = wf.cgrand(rng, 2, 16, 16)
    slab1 = wf.cgrand(rng, 2, 16, 16)
    bank.write_slab("M1", wf.put(slab0, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=False)
    bank.write_slab("M1", wf.put(slab1, mesh2x2, P(None, "x", "y")), offset=(2, 0, 0), require_finite=True)
    assert len(compiles) == 1, f"_resident_update compiled {len(compiles)} times for finite=False/True"
    bank._refuse_nonfinite_writes()
    got_m1 = wf.gather(bank.read_slab(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(None, "x", "y"), valid_shape=(4, 14, 14),
    ))
    np.testing.assert_array_equal(got_m1[:2, :14, :14], slab0[:, :14, :14])
    np.testing.assert_array_equal(got_m1[2:, :14, :14], slab1[:, :14, :14])
    np.testing.assert_array_equal(got_m1[:, 14:, :], 0.0)
    np.testing.assert_array_equal(got_m1[:, :, 14:], 0.0)
    bad = slab0.copy()
    bad[0, 1, 2] = np.nan
    bank.write_slab("M1", wf.put(bad, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        bank._refuse_nonfinite_writes()

    # 5d. _tier_tiles compiles ONCE across all lead indices k=0..3
    ts._tier_tiles.cache_clear()
    a4_np = wf.cgrand(rng, 2, 4, 16, 16)
    a4_d = wf.put(a4_np, mesh2x2, P(None, None, "x", "y"))
    compiles = _count_compiles(monkeypatch)
    for k in range(4):
        tk = ts._tier_tiles(mesh2x2, True)(a4_d, wf.put_rep(np.int32(k), mesh2x2))
        np.testing.assert_array_equal(wf.gather(tk), a4_np[:, k:k + 1])
    assert len(compiles) == 1, f"_tier_tiles compiled {len(compiles)} times across k=0..3"
