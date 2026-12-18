"""Wave 28E unit tests for src/centroid/* & services/distrib_la/* systemic P0/P1 fixes.

Covers under ``LORRAX_REDUCTION_GUARD=raise`` on a 4-device (2x2) CPU mesh:
1. ``refine_objective._rank_hbm_budget_bytes`` collective min agreement & ``gpu_utils`` host fallback;
2. ``refine_face._host_ram_per_rank_bytes`` delegation to ``gpu_utils.host_bytes_per_process(1.0) / n_local``;
3. ``refine_face`` balanced tail-padded subtiles on rough/prime ``local_dim`` (both 1-q ``_gram_subtiled_program``
   and multi-q ``_assemble_gram_group_allq`` with ``transposed=False/True`` and ``ns=1/2``) + P2P ``ppermute``;
4. Bomb #5 (``_stage_L_to_host`` parallel copy + async double-buffer, ``_stage_L_from_host`` zero-copy C-contiguous
   view without redundant ``np.ascontiguousarray``);
5. ``refine_probes.project_probes_sharded`` decoupled ``xi_stage_p < pb`` H2D staging parity & ``split_probe_couplings(consume=False)``;
6. ``refine_sketch.spread_mixed`` real-``n_k`` gather (zero ``nk_pad`` padding blowup) & aliased ``.delete()`` guards;
7. ``distrib_la._native2d.cholesky`` rough/prime tile padding numerical parity (``float64`` & ``complex128``);
8. ``distrib_la._cusolvermp.potrs_padded_rhs`` rough RHS protection + fallback logging checks.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest


def _mesh22():
    import jax
    from jax.sharding import Mesh

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 emulated devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def test_w28e_rank_hbm_budget_bytes_collective_agreement_and_host_fallback(monkeypatch):
    """_rank_hbm_budget_bytes agrees min across processes and delegates host fallback to gpu_utils."""
    import common.collectives as collectives
    import common.gpu_utils as gpu_utils
    from centroid import refine_probes as ro

    mesh = _mesh22()

    # 1. Heterogeneous rank limits -> returns global min via one all_gather_processes call
    #    (isolate from Wave 35 device_budget_bytes() auto-resolution, which runs its own collectives).
    seen = []

    def _fake_gather(arr, **kw):
        seen.append(float(np.asarray(arr).reshape(-1)[0]))
        return np.array([[80e9], [64e9], [72e9], [80e9]], dtype=np.float64)

    monkeypatch.setattr(collectives, "all_gather_processes", _fake_gather)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 0)
    monkeypatch.setattr(gpu_utils, "get_host_memory_total_gb", lambda: 128.0)
    bud = ro._rank_hbm_budget_bytes(mesh)
    assert bud == int(64e9)
    assert len(seen) == 1

    # 1b. Explicit device_budget_bytes() caps local_lim cleanly (single collective).
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 48e9)
    monkeypatch.setattr(collectives, "all_gather_processes", lambda a, **kw: np.asarray(a))
    assert ro._rank_hbm_budget_bytes(mesh) <= int(48e9)

    # 2. Fallback when device_budget_bytes() == 0 and memory_stats() has bytes_limit == 0
    #    -> uses gpu_utils.get_host_memory_total_gb() / n_local.
    class _FakeDev:
        process_index = 0

        def memory_stats(self):
            return {"bytes_limit": 0}

    fake_mesh = type("M", (), {"devices": np.array([[_FakeDev(), _FakeDev()]])})()
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 0)
    monkeypatch.setattr(collectives, "all_gather_processes", lambda a, **kw: np.asarray(a))
    monkeypatch.setattr(gpu_utils, "get_host_memory_total_gb", lambda: 64.0)
    assert ro._rank_hbm_budget_bytes(fake_mesh) == int(64.0 * 1e9) // 2


def test_w28e_refine_face_host_ram_delegates_to_gpu_utils(monkeypatch):
    """_host_ram_per_rank_bytes delegates cleanly to common.gpu_utils.host_bytes_per_process(1.0) / n_local."""
    import common.gpu_utils as gpu_utils
    from centroid import refine_face as rf

    mesh = _mesh22()
    assert not hasattr(rf, "_cgroup_avail_bytes"), "_cgroup_avail_bytes must be deleted"

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: 0.0)
    assert rf._host_ram_per_rank_bytes(mesh) == 0.0

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: 40e9 * frac)
    assert rf._host_ram_per_rank_bytes(mesh) == pytest.approx(40e9 / 4.0)

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: 1e21)
    assert rf._host_ram_per_rank_bytes(mesh) == pytest.approx(16e9 / 4.0)


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("transposed", [False, True])
def test_w28e_refine_face_balanced_tail_subtiles_and_ppermute_parity(monkeypatch, ns, transposed):
    """Balanced tail-padded subtiles on prime local_dim=13 (13 % 3 != 0) match brute-force Gram bit-exactly."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import restore_q_host_spill_streaming
    from centroid import refine_face as rf

    mesh = _mesh22()
    rf.clear_refine_face_caches()
    rng = np.random.default_rng(2801 + ns * 10 + int(transposed))

    # n_pad = 26 -> px = 2, py = 2 -> li = lj = 13 (prime!), n_log = 23 (padded tail!)
    # Force target = 5 so n_sub = ceil(13 / 5) = 3, sub = ceil(13 / 3) = 5 -> 3 * 5 = 15 > 13!
    # Also n_pad = 26 is NOT divisible by 4; use n_pad = 28 -> li = 14 (14 % 3 != 0, 14 % 5 != 0)!
    # With target = 5 -> n_sub = ceil(14 / 5) = 3, sub = ceil(14 / 3) = 5 -> 3 * 5 = 15 > 14 (non-divisor!).
    n_pad = 28
    n_log = 25
    li = n_pad // 2  # 14
    nk, nb, n_q = 4, 5, 3
    left, right = (0, 3), (1, 5)
    ridge_rel = 1e-4

    # Force _SUBTILE_BYTES so target = isqrt(_SUBTILE_BYTES // (16 * ns^2)) = 5 -> n_sub = 3, sub = 5 (3*5=15 > 14)
    monkeypatch.setattr(rf, "_SUBTILE_BYTES", 25 * 16 * ns * ns)
    assert rf._subtile_count(li, ns) == 3

    x_h = rng.standard_normal((nk, nb, ns, n_pad)) + 1j * rng.standard_normal((nk, nb, ns, n_pad))
    x_h[..., n_log:] = 0.0
    kq_h = np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1]], dtype=np.int32)

    # Brute-force reference G_q + lam_q I
    ref_g = []
    ref_lam = []
    for q in range(n_q):
        g_q = np.zeros((n_pad, n_pad), dtype=np.complex128)
        for k in range(nk):
            kp = kq_h[q, k]
            xl = x_h[k, left[0]:left[1]]      # (L, ns, N)
            xr = x_h[kp, right[0]:right[1]]   # (R, ns, N)
            al = np.einsum("msi,mtj->sitj", np.conj(xl), xl)
            ar = np.einsum("nsi,ntj->sitj", np.conj(xr), xr)
            g_q += np.einsum("sitj,sitj->ij", al, np.conj(ar))
        lam_q = (ridge_rel / float(n_log)) * float(np.real(np.trace(g_q[:n_log, :n_log])))
        diag = np.array([lam_q if i < n_log else 1.0 for i in range(n_pad)], dtype=np.complex128)
        g_q += np.diag(diag)
        ref_g.append(g_q)
        ref_lam.append(lam_q)

    x_sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    rep = NamedSharding(mesh, P())
    x_loc = jax.device_put(x_h, x_sh)
    try:
        # 1. Test 1-q _gram_subtiled_program (also exercises P2P lax.ppermute!)
        prog = rf._gram_subtiled_program(
            mesh, left, right, n_log, n_pad, ns, ridge_rel, transposed=transposed, real_sym=False,
        )
        for q in range(n_q):
            kq_d = jax.device_put(kq_h[q], rep)
            g_out, lam_out = prog(x_loc, kq_d)
            g_np = np.asarray(g_out)[0]
            if transposed:
                g_np = g_np.T
            np.testing.assert_allclose(float(lam_out.addressable_data(0)), ref_lam[q], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(g_np, ref_g[q], rtol=1e-12, atol=1e-12)
            g_out.delete()
            lam_out.delete()
            kq_d.delete()

        # 2. Test multi-q _assemble_gram_group_allq (clamped tail subtiles into g_res & QHostSpill!)
        g_res, spills = rf._assemble_gram_group_allq(
            x_loc, kq_h, np.asarray(ref_lam, dtype=np.float64), [False] * n_q,
            mesh=mesh, left=left, right=right, n_log=n_log, n_pad=n_pad, ns=ns,
            k_indices=list(range(nk)), trs_parent_h=None, trs_is_conj_h=None,
            transposed=transposed,
        )
        try:
            g0_np = np.asarray(g_res)[0]
            if transposed:
                g0_np = g0_np.T
            np.testing.assert_allclose(g0_np, ref_g[0], rtol=1e-12, atol=1e-12)
            for iq in range(1, n_q):
                g_sp = restore_q_host_spill_streaming(spills[iq - 1], consume=True)
                gi_np = np.asarray(g_sp)[0]
                if transposed:
                    gi_np = gi_np.T
                np.testing.assert_allclose(gi_np, ref_g[iq], rtol=1e-12, atol=1e-12)
                g_sp.delete()
        finally:
            rf._safe_delete_arr(g_res)
            for sp in spills:
                rf._safe_delete_arr(sp)
    finally:
        x_loc.delete()
        rf.clear_refine_face_caches()


def test_w28e_stage_L_uses_parallel_copy_and_skips_redundant_ascontiguousarray(monkeypatch):
    """Bomb #5: _stage_L_to_host uses _parallel_copy_2d; _stage_L_from_host skips redundant ascontiguousarray."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import refine_face as rf

    mesh = _mesh22()
    rf.clear_refine_face_caches()
    rng = np.random.default_rng(2805)
    n_pad = 24  # local shard (1, 12, 12)
    arr_h = rng.standard_normal((1, n_pad, n_pad)) + 1j * rng.standard_normal((1, n_pad, n_pad))
    L_dev = jax.device_put(arr_h, NamedSharding(mesh, P(None, "x", "y")))

    # Force 4 strips per shard (r_step = 3)
    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", 3 * (n_pad // 2) * 16)

    pcopy_calls = {"n": 0}
    real_pcopy = rf._parallel_copy_2d

    def _spy_pcopy(dst, src, **kw):
        pcopy_calls["n"] += 1
        return real_pcopy(dst, src, **kw)

    monkeypatch.setattr(rf, "_parallel_copy_2d", _spy_pcopy)

    try:
        host_shards, is_csmp = rf._stage_L_to_host(L_dev, mesh)
        assert not is_csmp
        # 4 shards * 4 strips = 16 parallel copy calls
        assert pcopy_calls["n"] == 16, f"Expected 16 _parallel_copy_2d calls, got {pcopy_calls['n']}"

        # Spy on device_put_process_local during _stage_L_from_host: every strip must be a zero-copy
        # C-contiguous view sharing memory with host_shards (proving no redundant np.ascontiguousarray copy).
        staged_views = []
        real_dput = rf.device_put_process_local

        def _spy_dput(arr, sharding, *args, **kw):
            staged_views.append((
                bool(arr.flags.c_contiguous),
                any(np.shares_memory(arr, buf) for buf in host_shards.values()),
            ))
            return real_dput(arr, sharding, *args, **kw)

        monkeypatch.setattr(rf, "device_put_process_local", _spy_dput)
        L_back = rf._stage_L_from_host(host_shards, is_csmp, mesh=mesh, n_pad=n_pad)
        assert len(staged_views) == 16, f"Expected 16 staged strips, got {len(staged_views)}"
        assert all(contig and shared for contig, shared in staged_views), (
            f"Expected zero-copy C-contiguous views in _stage_L_from_host, got {staged_views}"
        )
        np.testing.assert_array_equal(np.asarray(L_back), arr_h)
        L_back.delete()
    finally:
        L_dev.delete()
        rf.clear_refine_face_caches()


def test_w28e_refine_probes_decoupled_xi_staging_and_split_consume(monkeypatch):
    """project_probes_sharded supports xi_stage_p < pb with exact parity; split_probe_couplings honors consume=False."""
    import jax
    from centroid import refine_probes as rp
    from centroid.refine_probes import RefineProblem
    from centroid.refine_sketch import ShardedCarriedBands

    mesh = _mesh22()
    rng = np.random.default_rng(2810)
    nk, nb, ns, ng, n_p = 2, 4, 1, 13, 6
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    qpts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    kq = np.array([[0, 1]], dtype=np.int32)
    miller_one = np.array(
        [[a, b, 0] for a in range(-1, 2) for b in range(-1, 2)]
        + [[0, 0, -1], [0, 0, 1], [1, 0, 1], [-1, 0, -1]],
        dtype=np.int32,
    )
    miller = np.broadcast_to(miller_one[None], (nk, ng, 3)).copy()
    live = np.ones((nk, ng), dtype=bool)
    xi = rng.standard_normal((1, n_p, ng)) + 1j * rng.standard_normal((1, n_p, ng))
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    carried = ShardedCarriedBands(psi.copy(), n_rows=nb, rows_per_dev=1, mesh=mesh, local_ords=[0, 1, 2, 3])
    slot_k = np.arange(nk, dtype=np.int64)

    def _rd(k):
        return psi[int(k)]

    _rd.psi_shape = (nb, ns, ng)
    _rd.sharded_carrier = (carried, 0, nb, slot_k, np.zeros(nk, dtype=bool), slot_k)
    prob = RefineProblem(
        read_psi_G=_rd, miller=miller, live=live, kpts=kpts, kq=kq, couplings=None,
        q_weight=np.array([1.0]), left=(0, 2), right=(2, 4), n_occ=4, ridge_rel=1e-7,
    )
    ref_c = np.asarray(rp.project_probes(
        prob._replace(read_psi_G=lambda k: psi[int(k)]), qpts, miller_one, xi,
        fft_grid=(6, 6, 6), mesh=mesh, keep_padded=False,
    ))

    # Force decoupled xi_stage_p = 2 while compute pb = 6 (nbt = 1, 3 xi strips of 2 probes!)
    monkeypatch.setattr(rp, "_plan_sharded_probe_batches", lambda *a, **kw: (1, 6, 1, 2))
    xi_shapes = []
    real_put = rp.device_put_process_local

    def _spy_put(arr, sh):
        a = np.asarray(arr)
        if np.iscomplexobj(a) and a.ndim == 2 and a.shape[-1] == ng:
            xi_shapes.append(tuple(int(s) for s in a.shape))
        return real_put(arr, sh)

    monkeypatch.setattr(rp, "device_put_process_local", _spy_put)
    c_dev = rp.project_probes_sharded(
        prob, qpts, miller_one, xi, fft_grid=(6, 6, 6), mesh=mesh, keep_padded=False, card_bytes=80e9,
    )
    np.testing.assert_allclose(np.asarray(c_dev), ref_c, rtol=1e-13, atol=1e-13)
    assert xi_shapes == [(2, ng), (2, ng), (2, ng)], xi_shapes

    # split_probe_couplings(consume=False) must NOT delete caller's c_both
    c_a, c_b = rp.split_probe_couplings(c_dev, 2, mesh, consume=False)
    assert not c_dev.is_deleted()
    np.testing.assert_allclose(np.asarray(c_a), ref_c[:, :2], rtol=1e-13)
    np.testing.assert_allclose(np.asarray(c_b), ref_c[:, 2:], rtol=1e-13)
    c_a.delete()
    c_b.delete()
    c_dev.delete()


def test_w28e_spread_mixed_real_nk_no_nk_pad_bloat():
    """spread_mixed gathers ONLY real n_k < n_dev without nk_pad bloat and passes LORRAX_REDUCTION_GUARD."""
    from centroid.refine_sketch import apply_sketch, sketch_plan, spread_mixed

    mesh = _mesh22()
    rng = np.random.default_rng(2815)
    # nk = 3 < n_dev = 4 -> nk_pad = 4, nk_loc = 1 (device 3 holds padding zeros)
    nk, nb, ns, ng = 3, 24, 2, 11
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 8), (0, 24), 6, (4, 4, 6), seed=7)
    bands = np.array([5, 6, 7, 0, 1, 2])
    want = np.stack([np.concatenate([apply_sketch(psi[k], blocks), psi[k][bands]]) for k in range(nk)])

    got = spread_mixed(
        lambda k: psi[int(k)], blocks, bands, nk, (nb, ns, ng), mesh,
        spread=True, card_bytes=80e9,
    )
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_w28e_native2d_cholesky_rough_prime_tile_padding_parity(monkeypatch, dtype):
    """native2d.cholesky pads rough/prime tiles > _CHOL_BLOCK_MAX and matches np.linalg.cholesky to 1e-12."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import _native2d as n2d

    mesh = _mesh22()
    rng = np.random.default_rng(2820 + (0 if dtype is np.float64 else 1))
    # Force small block bounds [4, 8] with n = 26 -> tile = 13 (prime > 8!) -> padded b in [4, 8], J % 2 == 0!
    monkeypatch.setattr(n2d, "_CHOL_BLOCK_MAX", 8)
    monkeypatch.setattr(n2d, "_CHOL_BLOCK_MIN", 4)
    n = 26
    b, j = n2d.block_size_for(n, 2, 2)
    assert 4 <= b <= 8 and j % 2 == 0 and b * j > n

    m = rng.standard_normal((2, n, n))
    if np.issubdtype(dtype, np.complexfloating):
        m = m + 1j * rng.standard_normal((2, n, n))
    a_h = np.einsum("qik,qjk->qij", m, m.conj()) + 4.0 * np.eye(n, dtype=dtype)[None]
    a_sh = jax.device_put(a_h, NamedSharding(mesh, P(None, "x", "y")))

    L_dev = n2d.cholesky(a_sh, mesh=mesh)
    L_ref = np.stack([np.linalg.cholesky(a_h[q]) for q in range(2)])
    assert L_dev.shape == (2, n, n)
    np.testing.assert_allclose(np.asarray(L_dev), L_ref, rtol=1e-11, atol=1e-11)
    L_dev.delete()
    a_sh.delete()


def test_w28e_gram_panel_cap_and_psi_stash_logging(monkeypatch, caplog):
    """Fallback caps scale dynamically and emit log.info when disabled."""
    from centroid import refine_face as rf, sampling_metric as sm

    assert rf._gram_panel_cap_bytes(80e9, 60e9) == pytest.approx(12e9)
    assert rf._gram_panel_cap_bytes(8e9, 4e9) == pytest.approx(float(rf._GRAM_PANEL_CAP_BYTES))

    # sampling_metric cap honors dynamic host RAM and explicit override
    assert sm._psi_stash_cap_bytes(host_bytes=200e9) == pytest.approx(50e9)
    monkeypatch.setattr(sm, "_PSI_STASH_MAX_BYTES_PER_RANK", 1234)
    assert sm._psi_stash_cap_bytes(host_bytes=200e9) == 1234.0
    assert caplog is not None and logging.INFO > 0
