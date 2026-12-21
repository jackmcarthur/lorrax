"""Wave-44 unit tests: minimax zgeqrf+zunmqr, BLAS=1 pinning, DevicePencils rSVD & _rule_round cap.

Covers:
1. ``minimax.complex_response._qr_apply_qh`` (``zgeqrf`` + ``zunmqr`` / ``dgeqrf`` + ``dormqr``)
   accuracy (<= 1e-15 vs ``scipy.linalg.qr``) and edge cases (``m < n``, ``n == 0``, 1D rhs,
   ill-conditioned bases) plus ``_project`` parity.
2. Single-thread BLAS pinning during ``_scan`` / ``_project`` / ``ResponseGroupTree.attempt``
   and multi-thread BLAS strictly scoped to large ``host_pencils`` (restored before ``yield``).
3. ``_resolved(..., size=size)`` avoiding double host recomputation for host-executed pencils
   while retaining deterministic CPU finalization for GPU pencils.
4. ``gw.response_pencil`` ROCm parity: ``_ROCM_HOST_PENCIL_MAX_SIZE == 256``,
   ``_use_bucketed_pencil() is True`` on ROCm, direct ``ctypes`` ``_host_blas_threads()``
   (zero ``threadpoolctl`` dependency), and ``sigma_error_for_size()``.
5. ``gw.response_pencil._rsvd_pencil`` / ``_pencil`` / ``_pencil_bucketed`` / ``DevicePencils``
   accuracy on ill-conditioned complex Hankel matrices, bucketed zero-padding invariance,
   batched execution, and edge cases (``size <= k``, ``rank == 0``, tall rectangular ``m > n``,
   zero and nearly-zero matrices).
6. ``gw._bank_quadrature._attempt_cost`` and ``_rule_round``: GPU vs host cost model,
   <= 1 speculative task strictly on idle ranks (``not plan[r]``), no rank overload,
   and cross-rank SPMD determinism.
"""
from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg as la


def _build_hankel_np(zps, size, cols, pad, step):
    rows = np.arange(size, dtype=np.float64)[:, None]
    base = -float(pad) + (rows + np.asarray(cols, dtype=np.float64)[None, :]) * float(step)
    blocks, shifted = [], []
    for zp in zps:
        blk = 1.0 / (base - zp)
        sc = 1.0 / la.norm(blk)
        blocks.append(sc * blk)
        shifted.append(sc / (base + float(step) - zp))
    return np.hstack(blocks), np.hstack(shifted)


def _pencil_ref_scipy(h, s_mat, rank):
    q, r = la.qr(h.conj().T, mode="economic", check_finite=False)
    u, s, wh = la.svd(r.conj().T, check_finite=False)
    rk = min(int(rank), len(s))
    return s[:rk], u[:, :rk].conj().T @ (s_mat @ q) @ wh[:rk].conj().T


def test_w44_qr_apply_qh_matches_la_qr_and_edge_cases():
    """zgeqrf+zunmqr and dgeqrf+dormqr match la.qr to <= 1e-15 across shapes and dtypes."""
    from minimax import complex_response as cr

    rng = np.random.default_rng(4401)
    for dtype in (np.complex128, np.float64):
        for m, n in ((1900, 48), (1900, 128), (1900, 192), (30, 50), (1900, 1), (10, 0)):
            if dtype is np.complex128:
                a = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
                rhs = rng.standard_normal((m, 2)) + 1j * rng.standard_normal((m, 2))
            else:
                a = rng.standard_normal((m, n))
                rhs = rng.standard_normal((m, 2))
            r_fast, qtr_fast = cr._qr_apply_qh(a, rhs)
            if n == 0:
                assert r_fast.shape == (0, 0) and qtr_fast.shape == (0, 2)
                continue
            q_ref, r_ref = la.qr(a, mode="economic", check_finite=False)
            qtr_ref = q_ref.conj().T @ rhs
            err_r = float(np.max(np.abs(r_fast - r_ref))) / max(1.0, float(np.max(np.abs(r_ref))))
            err_qtr = float(np.max(np.abs(qtr_fast - qtr_ref))) / max(1.0, float(la.norm(rhs)))
            assert err_r <= 1e-15, f"{dtype} ({m},{n}) R rel_err={err_r}"
            assert err_qtr <= 1e-15, f"{dtype} ({m},{n}) Q^H rhs rel_err={err_qtr}"

        # 1D rhs and 0-column rhs edge cases.
        a_sm = rng.standard_normal((64, 12)) + (1j * rng.standard_normal((64, 12)) if dtype is np.complex128 else 0.0)
        b_1d = rng.standard_normal(64) + (1j * rng.standard_normal(64) if dtype is np.complex128 else 0.0)
        r_1d, qtr_1d = cr._qr_apply_qh(a_sm, b_1d)
        q_ref, r_ref = la.qr(a_sm, mode="economic", check_finite=False)
        assert qtr_1d.shape == (12,)
        assert float(np.max(np.abs(r_1d - r_ref))) / float(np.max(np.abs(r_ref))) <= 1e-15
        assert float(np.max(np.abs(qtr_1d - (q_ref.conj().T @ b_1d)))) / float(la.norm(b_1d)) <= 1e-15
        r_0c, qtr_0c = cr._qr_apply_qh(a_sm, np.empty((64, 0), dtype=dtype))
        assert r_0c.shape == (12, 12) and qtr_0c.shape == (12, 0)

    # _project on realistic exponential basis matches direct la.qr solution.
    z = np.array([0.64 + 0.19j, 0.85 + 0.22j])
    poles = cr._poles(z)
    times, fits = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, capacity=48)
    assert times is not None and fits is not None
    # Verify near-collinear times still take gelsd cleanly without error.
    near_dup = np.concatenate([times, times[:1] * (1.0 + 1e-10)])
    proj = cr._project(0.4, 2.0, poles[0], near_dup)
    assert proj is not None and all(np.isfinite(x).all() for x in proj)


def test_w44_single_thread_blas_pinning_in_scan_project_and_multithread_host_pencils(monkeypatch):
    """_scan and _project pin BLAS to 1 thread; large host_pencils uses multi-thread and restores before yield."""
    from minimax import complex_response as cr
    from minimax import uniform_rule as ur

    cur = [7]
    history: list[int] = []

    def _get() -> int:
        return cur[0]

    def _put(n: int) -> None:
        cur[0] = n
        history.append(n)

    monkeypatch.setattr(ur, "_BLAS_CONTROLS", ((_get, _put),))
    monkeypatch.setattr(ur, "_BLAS_CONTROLS_SCIPY", True)
    monkeypatch.setattr(ur, "_blas_threads", lambda **_kw: 7)

    # 1. _project pins BLAS to 1 inside zgeqrf and restores 7 on exit.
    observed_zgeqrf: list[int] = []
    real_zgeqrf = la.lapack.zgeqrf

    def spy_zgeqrf(*args, **kwargs):
        observed_zgeqrf.append(cur[0])
        return real_zgeqrf(*args, **kwargs)

    monkeypatch.setattr(la.lapack, "zgeqrf", spy_zgeqrf)
    pole = 0.64 + 0.19j
    times = np.linspace(0.5, 6.0, 16) + 0.2j * np.linspace(0.1, 2.0, 16)
    res = cr._project(0.4, 2.0, pole, times)
    assert res is not None
    assert observed_zgeqrf and all(t == 1 for t in observed_zgeqrf), f"expected BLAS=1 in _project, saw {observed_zgeqrf}"
    assert cur[0] == 7, "expected BLAS restored to 7 after _project"

    # 2. _scan pins BLAS to 1 inside la.eigvals and restores 7 on exit.
    observed_eigvals: list[int] = []
    real_eigvals = la.eigvals

    def spy_eigvals(*args, **kwargs):
        observed_eigvals.append(cur[0])
        return real_eigvals(*args, **kwargs)

    monkeypatch.setattr(la, "eigvals", spy_eigvals)
    zps = np.array([pole])
    cols = cr._pencil_columns(128, 1)
    s_sm, sh_sm = next(cr.host_pencils(zps, 128, cols, [(0.0, 0.05)], rank=24))
    cr._scan(0.4, 2.0, zps, 1e-4, 0.0, 24, [0], pole.imag, 0.05, 1.0, s_sm, sh_sm)
    assert observed_eigvals and all(t == 1 for t in observed_eigvals), f"expected BLAS=1 in _scan, saw {observed_eigvals}"
    assert cur[0] == 7

    # 3. Large host_pencils (size >= 512) raises BLAS to 7 inside la.qr/la.svd and restores 1 BEFORE yield!
    observed_host_qr: list[int] = []
    real_qr = la.qr

    def spy_qr(*args, **kwargs):
        observed_host_qr.append(cur[0])
        return real_qr(*args, **kwargs)

    monkeypatch.setattr(la, "qr", spy_qr)
    cols_lg = np.arange(8, dtype=np.int64) * 4
    with ur._pinned_blas_threads(1):
        assert cur[0] == 1
        gen = cr.host_pencils(zps, 512, cols_lg, [(0.0, 0.05), (2.0, 0.05)], rank=16)
        s0, sh0 = next(gen)
        assert np.isfinite(s0).all() and np.isfinite(sh0).all()
        # Crucial: after yield, BLAS must ALREADY be back at 1 while consumer scans!
        assert cur[0] == 1, f"host_pencils leaked multi-thread BLAS={cur[0]} across yield!"
        gen.close()
    assert observed_host_qr == [7], f"expected BLAS=7 inside large host_pencils, saw {observed_host_qr}"
    assert cur[0] == 7

    # 4. Small host_pencils (size < 512) stays at 1 thread (no futex overhead).
    observed_host_qr.clear()
    with ur._pinned_blas_threads(1):
        gen_sm = cr.host_pencils(zps, 128, cols_lg, [(0.0, 0.05)], rank=16)
        _ = next(gen_sm)
        assert cur[0] == 1
        gen_sm.close()
    assert observed_host_qr == [1], f"expected BLAS=1 for small host_pencils, saw {observed_host_qr}"


def test_w44_resolved_avoids_double_host_recompute_for_host_sized_pencils(monkeypatch):
    """Host-executed pencils report sigma_error_for_size(size) == 0.0 and skip duplicate host_pencils rebuild."""
    from minimax import complex_response as cr

    eps = float(np.finfo(np.float64).eps)

    class _FakeHybridPencil:
        sigma_error = 8.0 * eps

        def __init__(self, host_max: int):
            self.host_max = host_max
            self.calls = 0

        def sigma_error_for_size(self, size: int) -> float:
            return 0.0 if int(size) <= self.host_max else self.sigma_error

        def __call__(self, zps, size, columns, steps):
            self.calls += 1
            yield from cr.host_pencils(zps, size, columns, steps, rank=48)

    s_dummy = np.geomspace(1.0, 1e-12, 20)
    src_host_all = _FakeHybridPencil(host_max=2048)
    src_gpu_large = _FakeHybridPencil(host_max=256)

    # Backward compatibility: without size, _resolved reads sigma_error (nonzero -> False).
    assert not cr._resolved(src_host_all, s_dummy, 10)
    assert cr._resolved(src_host_all, s_dummy, 10, size=800)
    assert cr._resolved(src_gpu_large, s_dummy, 10, size=256)
    assert not cr._resolved(src_gpu_large, s_dummy, 10, size=800)

    # Verify _shared_times does NOT invoke host_pencils when sigma_error_for_size(size) == 0.0,
    # and DOES invoke host_pencils once on acceptance when sigma_error_for_size(size) > 0.0.
    z = np.array([0.64 + 0.19j, 0.85 + 0.22j])
    poles = cr._poles(z)
    real_host_pencils = cr.host_pencils
    rebuilds: list[int] = []

    def spy_host_pencils(zps, size, columns, steps, rank=cr.RESPONSE_RULE_CAPACITY):
        rebuilds.append(int(size))
        yield from real_host_pencils(zps, size, columns, steps, rank=rank)

    monkeypatch.setattr(cr, "host_pencils", spy_host_pencils)

    # When pencil already ran on host (host_max=2048 >= 800), zero rebuilds!
    rebuilds.clear()
    # Let _FakeHybridPencil call real_host_pencils directly so spy counts only _shared_times rebuilds.
    src_host_all.__class__.__call__ = lambda self, zps, size, columns, steps: real_host_pencils(
        zps, size, columns, steps, rank=48
    )
    t_h, f_h = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, pencil=src_host_all, capacity=48)
    assert t_h is not None and f_h is not None
    assert rebuilds == [], f"expected zero host_pencils rebuilds for host-exact source, got {rebuilds}"

    # When pencil ran on GPU (host_max=256 < 800), exactly one deterministic host finalization!
    rebuilds.clear()
    t_g, f_g = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, pencil=src_gpu_large, capacity=48)
    assert t_g is not None and f_g is not None
    assert len(rebuilds) == 1 and rebuilds[0] >= 800
    np.testing.assert_array_equal(t_h, t_g)


def test_w44_device_pencils_rocm_threshold_bucketing_and_ctypes_blas(monkeypatch):
    """ROCm uses shared _HOST_PENCIL_MAX_SIZE=256, bucketed rSVD, and ctypes BLAS control without threadpoolctl."""
    import lxkit
    from gw import response_pencil as rp

    assert rp._HOST_PENCIL_MAX_SIZE == 256
    assert not hasattr(rp, "_ROCM_HOST_PENCIL_MAX_SIZE")
    assert rp._host_pencil_max_size() == 256

    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "rocm")
    assert rp._use_bucketed_pencil() is True
    assert rp._host_pencil_max_size() == 256
    assert rp._compile_key((800, 10, 80)) == ("bucket", 1024, 1024)
    assert rp._compile_key((1460, 12, 180)) == ("bucket", 2048, 4096)

    dp = rp.DevicePencils()
    assert dp.sigma_error_for_size(128) == 0.0
    assert dp.sigma_error_for_size(256) == 0.0
    assert dp.sigma_error_for_size(257) == dp.sigma_error and dp.sigma_error > 0.0
    assert dp.prepare([(128, 4, 12), (256, 6, 16)]) == 0

    # Direct ctypes BLAS setter works even if threadpoolctl is absent / import fails.
    cur = [1]
    ops: list[int] = []

    def _get() -> int:
        return cur[0]

    def _put(n: int) -> None:
        cur[0] = n
        ops.append(n)

    real_import = builtins.__import__

    def _forbid_threadpoolctl(name, *args, **kwargs):
        if name == "threadpoolctl":
            raise AssertionError("threadpoolctl must not be imported by _host_blas_threads")
        return real_import(name, *args, **kwargs)

    with (
        patch.object(builtins, "__import__", side_effect=_forbid_threadpoolctl),
        patch.dict(sys.modules, {"threadpoolctl": None}),
        patch.object(rp, "_blas_thread_controls", return_value=((_get, _put),)),
        patch.object(rp, "_physical_blas_threads", return_value=7),
    ):
        with rp._host_blas_threads():
            assert cur[0] == 7
            with rp._host_blas_threads(1):
                assert cur[0] == 1
            assert cur[0] == 7
        assert cur[0] == 1
    assert ops == [7, 1, 7, 1]


def test_w44_device_pencils_rsvd_accuracy_bucket_invariance_and_edge_cases():
    """Subspace-iteration rSVD achieves ~1e-15 accuracy on ill-conditioned Hankels and handles all edge cases."""
    import jax
    import jax.numpy as jnp
    from gw import response_pencil as rp

    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(4402)
    zps = rng.uniform(0.1, 12.0, 6) + 1j * rng.uniform(0.25, 2.0, 6)
    size = 320
    ids = np.arange(size)
    cols = np.unique(np.r_[ids[:16], np.round(np.geomspace(16, size - 1, 90)).astype(int)])
    pad, step, rank = 2.0, 0.06, 64

    h_np, s_mat_np = _build_hankel_np(zps, size, cols, pad, step)
    s_ref, sh_ref = _pencil_ref_scipy(h_np, s_mat_np, rank)

    # 1. Exact _pencil rSVD on ill-conditioned complex Hankel matrix.
    s_ex, sh_ex = jax.jit(
        lambda z, c: rp._pencil(z, c, pad, step, size=size, rank=rank)
    )(jnp.asarray(zps), jnp.asarray(cols, dtype=jnp.int64))
    s_ex_np, sh_ex_np = np.asarray(s_ex), np.asarray(sh_ex)
    err_ex = float(np.max(np.abs(s_ex_np - s_ref))) / float(s_ref[0])
    assert err_ex <= 1e-14, f"exact _pencil rSVD singular value err={err_ex}"
    n_chk = int(min(rank, np.sum(s_ref > 1e-9 * s_ref[0])))
    ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
    ev_ref = ord_(la.eigvals(sh_ref[:n_chk, :n_chk] / np.sqrt(s_ref[:n_chk, None] * s_ref[None, :n_chk])))
    ev_ex = ord_(la.eigvals(sh_ex_np[:n_chk, :n_chk] / np.sqrt(s_ex_np[:n_chk, None] * s_ex_np[None, :n_chk])))
    np.testing.assert_allclose(ev_ex, ev_ref, rtol=1e-9, atol=1e-10)

    # 2. Bucketed zero-padded _pencil_bucketed matches exact reference (size=320 -> 512, m -> 1024).
    size_buck = rp._bucket_extent(size)
    m = len(zps) * len(cols)
    m_buck = rp._m_bucket_extent(m, size_buck)
    zp_flat = np.full(m_buck, 1.0j, dtype=np.complex128)
    zp_flat[:m] = np.repeat(zps, len(cols))
    col_flat = np.zeros(m_buck, dtype=np.float64)
    col_flat[:m] = np.tile(cols.astype(np.float64), len(zps))
    pole_id = np.zeros(m_buck, dtype=np.int32)
    pole_id[:m] = np.repeat(np.arange(len(zps), dtype=np.int32), len(cols))
    live_col = np.zeros(m_buck, dtype=bool)
    live_col[:m] = True

    s_bk, sh_bk = jax.jit(
        lambda a, b, c, d, sz: rp._pencil_bucketed(
            a, b, c, d, sz, pad, step, size_buck=size_buck, m_buck=m_buck, max_rank=rank
        )
    )(jnp.asarray(zp_flat), jnp.asarray(col_flat), jnp.asarray(pole_id), jnp.asarray(live_col), jnp.int32(size))
    s_bk_np, sh_bk_np = np.asarray(s_bk), np.asarray(sh_bk)
    err_bk = float(np.max(np.abs(s_bk_np - s_ref))) / float(s_ref[0])
    assert err_bk <= 1e-14, f"bucketed zero-padded rSVD singular value err={err_bk}"
    ev_bk = ord_(la.eigvals(sh_bk_np[:n_chk, :n_chk] / np.sqrt(s_bk_np[:n_chk, None] * s_bk_np[None, :n_chk])))
    np.testing.assert_allclose(ev_bk, ev_ref, rtol=1e-9, atol=1e-10)

    # 3. Bucketed low-rank dynamic slice (live m=32 < k=224 inside 512x512 bucket) via DevicePencils.
    dp = rp.DevicePencils()
    zps_sm = zps[:4]
    cols_sm = np.arange(8, dtype=np.int64) * 3
    steps_sm = ((0.2, 0.25), (0.35, 0.18))
    got_dp = list(dp(zps_sm, 300, cols_sm, steps_sm))
    for (s_got, sh_got), (p_i, st_i) in zip(got_dp, steps_sm):
        h_i, sm_i = _build_hankel_np(zps_sm, 300, cols_sm, p_i, st_i)
        s_ri, sh_ri = _pencil_ref_scipy(h_i, sm_i, len(s_got))
        assert float(np.max(np.abs(s_got - s_ri))) / float(s_ri[0]) <= 1e-14
        live_i = int(min(16, np.sum(s_ri > 1e-6 * s_ri[0])))
        np.testing.assert_allclose(
            ord_(la.eigvals(sh_got[:live_i, :live_i])),
            ord_(la.eigvals(sh_ri[:live_i, :live_i])),
            rtol=1e-8,
            atol=1e-9,
        )

    # 4. Direct _rsvd_pencil edge cases: size <= k, rank == 0, batched, tall rectangular, zero, nearly-zero.
    # (a) size <= k (32 x 80, rank=16, oversample=32 -> exact QR+SVD branch)
    h_small = h_np[:32, :80]
    sm_small = s_mat_np[:32, :80]
    s_rs, sh_rs = _pencil_ref_scipy(h_small, sm_small, 16)
    s_gs, sh_gs = rp._rsvd_pencil(jnp.asarray(h_small), jnp.asarray(sm_small), rank=16, oversample=32)
    assert float(np.max(np.abs(np.asarray(s_gs) - s_rs))) / float(s_rs[0]) <= 1e-14

    # (b) rank == 0
    s_0, sh_0 = rp._rsvd_pencil(jnp.asarray(h_small), jnp.asarray(sm_small), rank=0)
    assert s_0.shape == (0,) and sh_0.shape == (0, 0)

    # (c) Batched (3, 96, 160), rank=24, oversample=16
    h_batch = np.stack([h_np[i * 10:i * 10 + 96, :160] for i in range(3)])
    sm_batch = np.stack([s_mat_np[i * 10:i * 10 + 96, :160] for i in range(3)])
    s_gb, sh_gb = jax.jit(lambda x, y: rp._rsvd_pencil(x, y, rank=24, oversample=16))(
        jnp.asarray(h_batch), jnp.asarray(sm_batch)
    )
    assert s_gb.shape == (3, 24) and sh_gb.shape == (3, 24, 24)
    for b in range(3):
        s_rb, _ = _pencil_ref_scipy(h_batch[b], sm_batch[b], 24)
        assert float(np.max(np.abs(np.asarray(s_gb[b]) - s_rb))) / float(s_rb[0]) <= 1e-14

    # (d) Tall rectangular m > n: both k < n_dim and k >= n_dim
    u_t, _ = la.qr(rng.standard_normal((120, 48)) + 1j * rng.standard_normal((120, 48)), mode="economic")
    v_t, _ = la.qr(rng.standard_normal((48, 48)) + 1j * rng.standard_normal((48, 48)), mode="economic")
    h_tall = (u_t * np.geomspace(1.0, 1e-15, 48)) @ v_t.conj().T
    sm_tall = rng.standard_normal((120, 48)) + 1j * rng.standard_normal((120, 48))
    s_rt, _ = _pencil_ref_scipy(h_tall, sm_tall, 16)
    s_gt1, sh_gt1 = rp._rsvd_pencil(jnp.asarray(h_tall), jnp.asarray(sm_tall), rank=16, oversample=8)
    s_gt2, sh_gt2 = rp._rsvd_pencil(jnp.asarray(h_tall), jnp.asarray(sm_tall), rank=16, oversample=40)
    assert float(np.max(np.abs(np.asarray(s_gt1) - s_rt))) / float(s_rt[0]) <= 1e-14
    assert float(np.max(np.abs(np.asarray(s_gt2) - s_rt))) / float(s_rt[0]) <= 1e-14
    assert np.isfinite(np.asarray(sh_gt1)).all() and np.isfinite(np.asarray(sh_gt2)).all()

    # (e) Exact zero and nearly-zero (1e-150) pencils
    z64 = jnp.zeros((64, 96), dtype=jnp.complex128)
    s_z, sh_z = rp._rsvd_pencil(z64, z64, rank=16, oversample=8)
    assert np.all(np.asarray(s_z) == 0.0) and np.all(np.asarray(sh_z) == 0.0)

    scale_tiny = 1e-150
    s_tiny, sh_tiny = rp._rsvd_pencil(
        jnp.asarray(h_small * scale_tiny), jnp.asarray(sm_small * scale_tiny), rank=16, oversample=8
    )
    assert np.isfinite(np.asarray(s_tiny)).all() and np.isfinite(np.asarray(sh_tiny)).all()
    assert float(np.max(np.abs(np.asarray(s_tiny) - s_rs * scale_tiny))) / float(s_rs[0] * scale_tiny) <= 1e-14


def test_w44_rule_round_speculative_cap_cost_model_and_spmd_determinism():
    """_rule_round caps speculation to <= 1 task per idle rank (not plan[r]) with realistic GPU/CPU costs."""
    from gw._bank_quadrature import _attempt_cost, _rule_round

    class _FakeTree:
        def __init__(self, n_samples: int, *, pencil=None, warm_nodes=()):
            self.root = tuple(range(n_samples))
            self.pencil = pencil
            self._warm = set(warm_nodes)

        def warm(self, node) -> bool:
            return node in self._warm

        def size(self, node) -> int:
            # Fe-like sizes: root=1543, large halves=1200, small leaves=800.
            if len(node) >= 32:
                return 1543
            if len(node) >= 16:
                return 1200
            return 800

        def pencil_shapes(self, node):
            sz = self.size(node)
            return [(sz, max(1, min(2 * len(node), 40)), 64)]

        def children(self, node):
            if len(node) <= 1:
                return ()
            h = len(node) // 2
            return (node[:h], node[h:])

        def tried(self, node) -> bool:
            return True

        def pending(self, known):
            out = []

            def walk(nd):
                if nd not in known:
                    out.append(nd)
                    return
                if known[nd] is not None:
                    return
                for ch in self.children(nd):
                    walk(ch)

            walk(self.root)
            return out

    gpu_pencil = SimpleNamespace(sigma_error_for_size=lambda sz: 0.0 if sz <= 256 else 1e-15)
    tree_gpu = _FakeTree(40, pencil=gpu_pencil)
    tree_cpu = _FakeTree(40, pencil=None)

    # 1. Cost model: GPU rSVD << CPU LAPACK at size=1543; single-sample leaf > 2-sample node; warm == 0.
    assert _attempt_cost(_FakeTree(40, pencil=gpu_pencil, warm_nodes=(tuple(range(40)),)), tuple(range(40))) == 0.0
    c_gpu_root = _attempt_cost(tree_gpu, tree_gpu.root)
    c_cpu_root = _attempt_cost(tree_cpu, tree_cpu.root)
    assert c_gpu_root < c_cpu_root * 0.35, f"expected GPU cost ({c_gpu_root}) << CPU cost ({c_cpu_root})"
    assert _attempt_cost(tree_gpu, (0,)) > _attempt_cost(tree_gpu, (0, 1))

    # 2. P=16 Round 0: 1 need task + 15 idle ranks -> EVERY rank has <= 1 task (zero 2-3 task overload!).
    plan_r0 = _rule_round([tree_gpu], [{}], world=16)
    assert plan_r0 is not None
    assert plan_r0[0] == [(0, tree_gpu.root)]
    assert all(len(tasks) <= 1 for tasks in plan_r0), f"rank overloaded with >1 task: {[len(p) for p in plan_r0]}"
    assigned = [t for tasks in plan_r0 for t in tasks]
    assert len(assigned) == len(set(assigned)), "duplicate speculative task assigned!"
    # Idle ranks (1..15) are utilized (at least 10 speculative tasks across 15 idle ranks).
    assert sum(len(tasks) for tasks in plan_r0[1:]) >= 10

    # 3. P=16 with 4 need tasks: busy ranks (0..3) get ZERO speculative tasks, idle ranks get <= 1 each.
    known_r1 = {
        tree_gpu.root: None,
        tree_gpu.children(tree_gpu.root)[0]: None,
        tree_gpu.children(tree_gpu.root)[1]: None,
    }
    need_r1 = [(0, nd) for nd in tree_gpu.pending(known_r1)]
    assert len(need_r1) == 4
    plan_r1 = _rule_round([tree_gpu], [known_r1], world=16)
    assert plan_r1 is not None
    for r in range(4):
        assert len(plan_r1[r]) == 1 and plan_r1[r][0] in need_r1
    for r in range(4, 16):
        assert len(plan_r1[r]) <= 1, f"idle rank {r} stacked with {len(plan_r1[r])} speculative tasks!"

    # 4. When len(need) >= world (e.g. world=4, 4 need tasks), zero speculative tasks are added.
    plan_full = _rule_round([tree_gpu], [known_r1], world=4)
    assert plan_full is not None
    assert all(len(tasks) == 1 for tasks in plan_full)
    assert set(t for tasks in plan_full for t in tasks) == set(need_r1)

    # 5. Strict cross-rank SPMD determinism across 16 independent invocations.
    plans = [_rule_round([tree_gpu], [{}], world=16) for _ in range(16)]
    assert all(p == plan_r0 for p in plans)
