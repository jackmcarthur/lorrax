"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_isdf_kmeans.py``.

Covers: test_subsys_isdf_kmeans, test_w12_bfgs_fold, test_w12_multigpu_oom.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_isdf_kmeans.py
# ==========================================================================
import re
from types import SimpleNamespace
from unittest.mock import patch

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh1x1, mesh2x2  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


def _assert_has_chol_qr2(hlo: str, lowered_hlo: str | None = None) -> None:
    low = hlo.lower()
    assert "potrf" in low or "cholesky(" in low
    src = (lowered_hlo.lower() if lowered_hlo else "") + "\n" + low
    assert "trsm" in src or "triangular-solve" in src or "triangular_solve" in src


def _d4h_8():
    R_list = []
    for sx in (1, -1):
        for sy in (1, -1):
            R_list.append(np.diag([sx, sy, 1]))
            R_list.append(np.array([[0, sx, 0], [sy, 0, 0], [0, 0, 1]]))
    R = np.stack(R_list).astype(np.int64)
    Rinv = np.stack([np.rint(np.linalg.inv(m)).astype(np.int64) for m in R_list])
    return R, Rinv, np.zeros((len(R_list), 3), dtype=np.float64)


def _nonsym_c4_8():
    c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    inv_z = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.int64)
    R_list, tau_list, cur = [], [], np.eye(3, dtype=np.int64)
    for k in range(4):
        R_list.append(cur.copy()); tau_list.append(np.array([0.0, 0.0, (k * 0.25) % 1.0]))
        R_list.append((inv_z @ cur).copy()); tau_list.append(np.array([0.5, 0.5, ((-k) * 0.25) % 1.0]))
        cur = c4 @ cur
    R = np.stack(R_list)
    return R, np.stack([np.rint(np.linalg.inv(m)).astype(np.int64) for m in R_list]), np.stack(tau_list)


# ---------------------------------------------------------------------------
# 1. CholQR2, Gram right-SVD, Hermitian subspace eigh, top_block_eigh & distributed CholQR2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("complex_dtype", [False, True])
def test_batched_chol_qr2_accuracy_and_fallbacks(complex_dtype):
    from distrib_la import batched_chol_qr2
    rng = np.random.default_rng(101 if complex_dtype else 102)
    m, n, dt = 48, 12, (np.complex128 if complex_dtype else np.float64)
    mats = np.stack([
        wf.make_mat_with_svals(rng, m, n, np.geomspace(10.0, 1.0, n), dtype=dt),
        wf.make_mat_with_svals(rng, m, n, np.geomspace(1e5, 1.0, n), dtype=dt),
        np.zeros((m, n), dtype=dt),
        wf.make_mat_with_svals(rng, m, n, np.geomspace(1e11, 1.0, n), dtype=dt),
        wf.make_mat_with_svals(rng, m, n, np.array([5., 4., 3., 2., 1.] + [0.] * (n - 5)), dtype=dt),
        wf.make_mat_with_svals(rng, m, n, np.geomspace(1e14, 1.0, n), dtype=dt),
    ], axis=0)
    qr_both = jax.jit(lambda x: batched_chol_qr2(x, return_r=True))
    qr_q = jax.jit(lambda x: batched_chol_qr2(x, return_r=False))
    Q_np, R_np = map(np.asarray, qr_both(jnp.asarray(mats)))
    np.testing.assert_allclose(np.asarray(qr_q(jnp.asarray(mats))), Q_np, rtol=1e-14, atol=1e-14)
    for qi, ri, ai in zip(Q_np, R_np, mats):
        assert np.all(np.isfinite(qi)) and np.all(np.isfinite(ri))
        assert float(np.max(np.abs(qi.conj().T @ qi - np.eye(n)))) < 1e-13
        assert float(np.linalg.norm(qi @ ri - ai)) / max(float(np.linalg.norm(ai)), 1.0) < 1e-13
        assert float(np.max(np.abs(np.tril(ri, -1)))) < 1e-14
    q4, r4 = jax.jit(batched_chol_qr2)(jnp.asarray(mats[:4].reshape(2, 2, m, n)))
    np.testing.assert_allclose(np.asarray(q4) @ np.asarray(r4), mats[:4].reshape(2, 2, m, n), rtol=1e-12, atol=1e-12)
    qw, rw = jax.jit(batched_chol_qr2)(jnp.asarray(mats[0, :6, :]))
    np.testing.assert_allclose(np.asarray(qw) @ np.asarray(rw), mats[0, :6, :], rtol=1e-13, atol=1e-13)
    low = qr_q.lower(jnp.asarray(mats[:2]))
    _assert_has_chol_qr2(low.compile().as_text(), low.as_text())


def test_batched_gram_svd_subspace_eigh_and_top_block_eigh(mesh2x2, monkeypatch):
    import distrib_la
    import gw.tangential_directions as td
    from bandstructure.fh_interp import TOP_BLOCK_TOL, top_block_eigh

    world, rng = int(mesh2x2.size), np.random.default_rng(202)
    # batched_gram_right_svd
    Y_np = wf.cgrand(rng, 5, 64, 16)
    s_np, vr_np = map(np.asarray, jax.jit(distrib_la.batched_gram_right_svd)(jnp.asarray(Y_np)))
    for b in range(5):
        _, s_ref, _ = np.linalg.svd(Y_np[b], full_matrices=False)
        np.testing.assert_allclose(s_np[b], s_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(vr_np[b].conj().T @ vr_np[b], np.eye(16), atol=1e-13)

    # _rsvd_batch_kernel (rank-deficient + synthetic row + zero gesvd HLO)
    w_small = np.stack([wf.make_mat_with_svals(rng, 24, 24, np.concatenate([np.linspace(5., 1., 4), np.zeros(20)])) for _ in range(world)])
    w_s_dev = wf.put(w_small, mesh2x2, P(("x", "y"), None, None))
    real_s = wf.put_rep(np.int32(world - 1), mesh2x2)
    low_rsvd = td._rsvd_batch_kernel(mesh2x2, 24, 10).lower(w_s_dev, real_s)
    exe_rsvd = low_rsvd.compile()
    s_h, v_h = np.asarray(jax.device_get(exe_rsvd(w_s_dev, real_s)[0])), wf.gather(exe_rsvd(w_s_dev, real_s)[1])
    for b in range(world - 1):
        np.testing.assert_allclose(s_h[b, :4], np.linalg.svd(w_small[b], compute_uv=False)[:4], rtol=1e-12, atol=1e-13)
    assert np.all(s_h[-1] == 0.0) and np.all(v_h[-1] == 0.0)
    _assert_has_chol_qr2(exe_rsvd.as_text(), low_rsvd.as_text())
    assert "gesvd" not in exe_rsvd.as_text().lower()

    # _randomized_right_singular_vectors with 3-fold boundary multiplet
    n, cap = 128, 12
    mats = []
    for b in range(world):
        s = np.geomspace(10.0, 1e-6, n)
        if b == 0:
            s[cap - 2:cap + 1] = s[cap - 2]
        mats.append(wf.make_mat_with_svals(rng, n, n, s))
    w_dev = wf.put(np.stack(mats), mesh2x2, P(("x", "y"), None, None))
    eigh_plan, extent = distrib_la.plan("eigh", mesh2x2, n=n, budget_bytes=1 << 30), td.port_extent(mesh2x2)
    q_ref, s_ref = distrib_la.right_singular_vectors(w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6, real_rows=world - 1, max_rank=cap)
    q_got, s_got = td._randomized_right_singular_vectors(w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6, real_rows=world - 1, max_rank=cap)
    assert len(s_got[0]) == cap + 1 and len(s_got[-1]) == 0
    for i in range(world - 1):
        r = len(s_got[i])
        np.testing.assert_allclose(s_got[i], s_ref[i], rtol=1e-11, atol=1e-12)
        p_g = wf.gather(q_got)[i, :, :r] @ wf.gather(q_got)[i, :, :r].conj().T
        p_r = wf.gather(q_ref)[i, :, :r] @ wf.gather(q_ref)[i, :, :r].conj().T
        assert np.linalg.norm(p_g - p_r) / np.sqrt(r) < 1e-10

    # batched_hermitian_subspace_eigh + leading_response_directions (3D & 4D + indefinite fallback)
    assert td._SUBSPACE_EIGH_MIN_N == 512
    monkeypatch.setattr(td, "_SUBSPACE_EIGH_MIN_N", 64)
    width = 10
    def _herm(eigs):
        q, _ = np.linalg.qr(wf.cgrand(rng, n, n))
        m = (q * eigs[None, :]) @ q.conj().T
        return 0.5 * (m + m.conj().T)
    e0 = np.geomspace(20.0, 1e-7, n); e0[width - 2:width + 1] = e0[width - 2]
    e1 = np.zeros(n); e1[:5] = [12.0, 7.0, 3.0, 1.5, 0.4]
    stack3 = np.stack([_herm(e) for e in (e0, e1, np.geomspace(15.0, 1e-6, n), np.zeros(n))])
    vals_sub, vecs_sub, ok_sub = jax.jit(lambda a: distrib_la.batched_hermitian_subspace_eigh(a, width, return_converged=True, fallback_to_eigh=True))(jnp.asarray(stack3))
    assert np.all(np.asarray(ok_sub))
    for i in range(4):
        np.testing.assert_allclose(np.asarray(vals_sub[i]), np.linalg.eigvalsh(stack3[i])[::-1][:width], rtol=1e-12, atol=1e-12)
    e_ind = np.concatenate([[-50.0, -30.0], np.geomspace(10.0, 0.1, width), -np.geomspace(5.0, 0.01, n - width - 2)])
    a_ind = _herm(e_ind)[None]
    w_fb, _ = jax.jit(lambda a: distrib_la.batched_hermitian_subspace_eigh(a, width, fallback_to_eigh=True))(jnp.asarray(a_ind))
    np.testing.assert_allclose(np.asarray(w_fb[0]), np.linalg.eigvalsh(a_ind[0])[::-1][:width], rtol=1e-13, atol=1e-13)
    assert not bool(np.asarray(jax.jit(lambda a: distrib_la.batched_hermitian_subspace_eigh(a, width, fallback_to_eigh=False, return_converged=True))(jnp.asarray(a_ind))[2])[0])

    a3_dev = wf.put(stack3, mesh2x2, P(("x", "y"), None, None))
    q_got3, s_got3 = td.leading_response_directions(a3_dev, width, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6, real_rows=world - 1)
    assert [len(s) for s in s_got3] == [width + 1, 5, width, 0]
    a4_dev = wf.put(np.stack([stack3, stack3[[2, 0, 1, 3]]], axis=1), mesh2x2, P(("x", "y"), None, None, None))
    q_got4, s_got4 = td.leading_response_directions(a4_dev, width, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6, real_rows=world - 1)
    assert q_got4.shape[:2] == (world, 2) and len(s_got4[0]) == 2
    low_lead = td._leading_subspace_batch_kernel(mesh2x2, n, width, width + 32, float(n * np.finfo(np.float64).eps), 1e-6).lower(a3_dev, real_s, wf.put_rep(np.float64(0.0), mesh2x2))
    hlo_lead = low_lead.compile().as_text()
    _assert_has_chol_qr2(hlo_lead, low_lead.as_text())
    assert f"c128[{n},{n}]" not in re.findall(r"custom-call.*(?:eigh|heev|syev).*c128\[\d+,\d+\]", hlo_lead)

    # fh_interp.top_block_eigh parity + CholQR2 HLO
    bs, nf, n_fit, b = 3, 40, 8, 16
    k_list = []
    for k in range(bs):
        qk, _ = np.linalg.qr(wf.cgrand(rng, nf, nf))
        ek = np.zeros(nf)
        ek[:n_fit] = -np.linspace(3.0 + 0.2 * k, 0.4, n_fit)
        if k == 2:
            ek[n_fit:b] = -np.linspace(0.35, 0.05, b - n_fit)
        mk = (qk * ek[None, :]) @ qk.conj().T
        k_list.append(0.5 * (mk + mk.conj().T))
    K_np = np.stack(k_list)
    X0_np = wf.cgrand(rng, bs, nf, b)
    low_tb = jax.jit(lambda K, X0: top_block_eigh(K, X0, (0, 6))).lower(jnp.asarray(K_np), jnp.asarray(X0_np))
    exe_tb = low_tb.compile()
    lam, V, _, res = exe_tb(jnp.asarray(K_np), jnp.asarray(X0_np))
    assert float(res) <= TOP_BLOCK_TOL
    np.testing.assert_allclose(np.asarray(lam)[:, :6], np.linalg.eigvalsh(K_np)[:, :6], atol=1e-12)
    hlo_tb = exe_tb.as_text()
    assert "geqr" not in hlo_tb.lower()
    assert not re.search(rf"c128\[{bs},{nf},{nf}\].*negate\(", hlo_tb)


def test_distributed_chol_qr2_subspace_plans_and_fallback_spy(mesh2x2):
    from distrib_la import distributed_chol_qr2
    from distrib_la.subspace import CpuSubspacePlan, DistributedSubspacePlan, XlaSubspacePlan

    rng = np.random.default_rng(505)
    sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    for width, vec_shape in ((6, (8, 8)), (8, (4, 4))):
        n_glob = int(np.prod(vec_shape))
        local = XlaSubspacePlan(capacity=width * 2, n_eig=width, max_block_size=width)
        dist = DistributedSubspacePlan(local=local, vector_sharding=sh)
        ref = CpuSubspacePlan(capacity=width * 2, n_eig=width, max_block_size=width)
        for kappa, svals in ((10., np.geomspace(10., 1., width)), (1e5, np.geomspace(1e5, 1., width)),
                             (1e11, np.geomspace(1e11, 1., width)), (None, np.array([5., 3., 1.] + [0.] * (width - 3)))):
            rows_flat = wf.make_mat_with_svals(rng, n_glob, width, svals).T
            rows_np = rows_flat.reshape((width,) + vec_shape)
            q_d, r_d = jax.jit(dist.qr)(wf.put(rows_np, mesh2x2, P(None, "x", "y")))
            q_np, r_np = wf.gather(q_d).reshape(width, n_glob), np.asarray(jax.device_get(r_d))
            assert float(np.max(np.abs(q_np.conj() @ q_np.T - np.eye(width)))) < 1e-13
            assert float(np.linalg.norm(q_np.T @ r_np - rows_flat.T)) / max(float(np.linalg.norm(rows_flat)), 1.0) < 1e-13
            assert float(np.max(np.abs(np.tril(r_np, -1)))) < 1e-14
            if kappa is not None:
                q_ref = np.asarray(ref.qr(jnp.asarray(rows_np))[0]).reshape(width, n_glob)
                assert float(np.linalg.norm(q_np.T @ q_np.conj() - q_ref.T @ q_ref.conj())) < max(1e-13, 100.0 * kappa * np.finfo(np.float64).eps)

    # Spy verifies fast path skips fallback_qr and rank-deficient invokes it
    width = 4
    def _spy(rows_dev):
        return jax.jit(jax.shard_map(
            lambda rl: distributed_chol_qr2(rl, ("x", "y"), fallback_qr=lambda x: (jnp.full_like(x, -7.0), jnp.full((width, width), -7.0, dtype=x.dtype))),
            mesh=mesh2x2, in_specs=(P(None, "x", "y"),), out_specs=(P(None, "x", "y"), P()), check_vma=False))(rows_dev)
    r_good = wf.make_mat_with_svals(rng, 64, width, np.geomspace(5., 1., width)).T.reshape(width, 8, 8)
    r_bad = wf.make_mat_with_svals(rng, 64, width, np.array([5., 1., 0., 0.])).T.reshape(width, 8, 8)
    assert not np.allclose(wf.gather(_spy(wf.put(r_good, mesh2x2, P(None, "x", "y")))[0]), -7.0)
    qf, rf = _spy(wf.put(r_bad, mesh2x2, P(None, "x", "y")))
    assert np.allclose(wf.gather(qf), -7.0) and np.allclose(np.asarray(jax.device_get(rf)), -7.0)


# ---------------------------------------------------------------------------
# 2. ISDF zeta_mubatch batched cyl_k + hoisted multi-block unfold + HLO
# ---------------------------------------------------------------------------

def test_zeta_mubatch_batched_cyl_k_parity_hoist_and_hlo(mesh2x2):
    from ffi.fft import xla_reference
    from isdf.zeta_mubatch import make_route_g_kernel
    from runtime.padding import padded_axis

    P_, kgrid, fft_grid, ns, nb, c, Q, n_col, n_s, n_g = int(mesh2x2.size), (2, 2, 2), (4, 4, 4), 2, 7, 2, 4, 5, 4, 6
    nk, n_src, n_sym_rows, ngk_pad, b = 8, 3, 4, 4 * P_, c * P_
    rng = np.random.default_rng(606)
    psi_bar_np = wf.cgrand(rng, n_src, nb, ns, ngk_pad)
    w_l_np, w_r_np = rng.uniform(0.4, 1.5, (nb,)), rng.uniform(0.2, 1.3, (nb,))
    kvecs_np = np.array([[0., 0., 0.], [0.5, 0., 0.], [0.5, 0.5, 0.]])
    g3_np = rng.integers(-1, 2, (n_src, ngk_pad, 3), dtype=np.int32)
    xmu_np, live_np = rng.uniform(0., 1., (b, 3)), np.array([1.] * (b - 1) + [0.])
    irr_np = np.array([0, 1, 2, 0, 1, 2, 1, 2], np.int32)
    sym_np = np.array([0, 1, 2, 3, 2, 1, 3, 0], np.int32)
    anti_np = np.array([False, False, True, True, False, True, False, True])
    U_np = np.stack([np.linalg.qr(wf.cgrand(rng, ns, ns))[0] for _ in range(nk)])
    ngk_c = ngk_pad - 2
    pslot_np = rng.integers(0, ngk_pad + 1, (nk, ngk_c), np.int32)
    phase_np = np.exp(1j * rng.uniform(-np.pi, np.pi, (nk, ngk_c)))
    kch_np = rng.uniform(-0.5, 0.5, (nk, 3))
    ci_np = rng.integers(0, ngk_c + 1, (nk, n_col, n_s), np.int32); ci_np[:, -1, -1] = ngk_c
    cax_np = np.arange(4, dtype=np.int32)
    lperm_np = np.array([[np.roll(np.arange(c, dtype=np.int32), (pr + sr) % c) for sr in range(n_sym_rows)] for pr in range(P_)])
    lL_np = rng.integers(-1, 2, (P_, n_sym_rows, c, 3), np.int32)
    zc_np, za_np, zflat_np = np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32), rng.integers(0, 16, (Q, n_g), np.int32)

    args = (
        wf.put(psi_bar_np, mesh2x2, P(None, None, None, ("x", "y"))),
        wf.put_rep(w_l_np, mesh2x2), wf.put_rep(w_r_np, mesh2x2), wf.put_rep(kvecs_np, mesh2x2),
        wf.put(g3_np, mesh2x2, P(None, ("x", "y"), None)), wf.put_rep(xmu_np, mesh2x2), wf.put_rep(live_np, mesh2x2),
        (wf.put_rep(ci_np, mesh2x2), wf.put_rep(cax_np, mesh2x2)),
        (wf.put_rep(zc_np, mesh2x2), wf.put_rep(za_np, mesh2x2), wf.put_rep(zflat_np, mesh2x2)),
        tuple(wf.put_rep(x, mesh2x2) for x in (irr_np, sym_np, anti_np, U_np, pslot_np, phase_np, kch_np)),
        (wf.put(lperm_np, mesh2x2, P(("x", "y"))), wf.put(lL_np, mesh2x2, P(("x", "y")))),
    )
    base_kw = dict(
        mesh=mesh2x2, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=np.arange(Q, dtype=np.int32), q_axis=padded_axis(Q, P_, name="w6 test q"),
        q_neg=np.array([0, 2, 1, 3, 5, 4, 7, 6], np.int32), qvec_frac=kch_np[:Q],
        n_col=n_col, n_s=n_s, plane_from_col=np.arange(16, dtype=np.int32) % n_col,
        n_pg=2, axis=0, n_src=n_src, vertices=(0,), n_pc=2,
    )
    with xla_reference():
        ref_out = wf.gather(make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=1)(*args)[0])
        for cfg in (dict(c_out=c, n_blk=1, k_chunk=None), dict(c_out=c, n_blk=1, k_chunk=3),
                    dict(c_out=c, n_blk=2, k_chunk=None), dict(c_out=c, n_blk=2, k_chunk=3),
                    dict(c_out=1, n_blk=2, k_chunk=None), dict(c_out=1, n_blk=2, k_chunk=3, nb_chunk=3)):
            np.testing.assert_allclose(wf.gather(make_route_g_kernel(**base_kw, **cfg)(*args)[0]), ref_out, rtol=1e-13, atol=1e-13)
        hlo_b = make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=None, stop_at="planes").lower(*args).compile().as_text()
        hlo_s = make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=1, stop_at="planes").lower(*args).compile().as_text()
        assert len(re.findall(r"\swhile\(", hlo_b)) < len(re.findall(r"\swhile\(", hlo_s))
        hlo_h = make_route_g_kernel(**base_kw, c_out=c, n_blk=2, k_chunk=None, stop_at="planes").lower(*args).compile().as_text()
        block_whiles = [ln for ln in hlo_h.splitlines() if " while(" in ln and f"c128[{nk},{ns},{2 * c},{ns},{n_col},{n_s}]" in ln]
        assert len(block_whiles) == 1 and f"c128[{n_src},{ns},{2 * c},{ns},{ngk_pad + 1}]" not in block_whiles[0]


# ---------------------------------------------------------------------------
# 3. symmetry_maps O(N) & device-scan optimizations
# ---------------------------------------------------------------------------

def test_symmetry_maps_orbit_polar_residual_and_atomic_ckdtree():
    from symmetry_maps import SymMaps, orbit_syms
    rng = np.random.default_rng(101)
    pts_np = rng.random((50, 3))
    Rinv_np = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], np.int64)
    tau_np = np.array([0.25, 0.5, 0.125])
    for wrap in (False, True):
        ref = (pts_np @ Rinv_np.T + tau_np) % 1.0 if wrap else (pts_np @ Rinv_np.T + tau_np)
        np.testing.assert_allclose(orbit_syms.r_action_forward_one(pts_np, Rinv_np, tau_np, wrap=wrap), ref, atol=1e-15)
        np.testing.assert_allclose(np.asarray(orbit_syms.r_action_forward_one(jnp.asarray(pts_np), jnp.asarray(Rinv_np), jnp.asarray(tau_np), wrap=wrap)), ref, atol=1e-15)
    jp = jax.make_jaxpr(lambda p, r, t: orbit_syms.r_action_forward_one(p, r, t, wrap=False))(jnp.asarray(pts_np), jnp.asarray(Rinv_np), jnp.asarray(tau_np))
    assert "dot_general" not in [eq.primitive.name for eq in jp.jaxpr.eqns]

    # project_polar_fft_field: device scan matches host + no perm cache
    assert not hasattr(orbit_syms, "_DEVICE_PULLBACKS") and not hasattr(orbit_syms, "_device_pullback")
    rot = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], np.int64)
    spatial = np.asarray([m for _ in range(4) for m in (np.eye(3, dtype=np.int64), rot, rot @ rot)])
    trans = np.asarray([[0., 0., j / 4.0] for j in range(4) for _ in range(3)]) * (2.0 * np.pi)
    A = np.array([[1., 0., 0.], [-0.5, np.sqrt(3) / 2, 0.], [0., 0., 2.]]).T
    R_sp = np.stack([A @ np.linalg.inv(S) @ np.linalg.inv(A) for S in spatial])
    R_all = np.concatenate([R_sp, -R_sp], axis=0)
    sym = SimpleNamespace(sym_matrices=spatial, translations=trans, active_symmetry_rows=np.arange(2 * len(spatial), dtype=np.int32),
                          cartesian_action=lambda rows, axial=False, time_odd=True: R_all[np.asarray(rows)])
    for cplx in (False, True):
        f_np = wf.cgrand(rng, 3, 6, 6, 4) if cplx else rng.standard_normal((3, 6, 6, 4))
        hr, dr = orbit_syms.project_polar_fft_field(f_np, sym), orbit_syms.project_polar_fft_field(jnp.asarray(f_np), sym)
        np.testing.assert_allclose(np.asarray(dr.field), hr.field, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dr.relative_movement, hr.relative_movement, rtol=1e-13, atol=1e-13)
    hlo_p = orbit_syms._device_group_average((6, 6, 4)).lower(
        jnp.zeros((3, 144), np.complex128), jnp.zeros((24, 3, 3), np.int32), jnp.zeros((24, 3), np.int32),
        jnp.zeros((24,), bool), jnp.zeros((24, 3, 3), np.float64)).as_text()
    assert "while(" in hlo_p or "scan" in hlo_p.lower()

    # _min_image_residual packed int64 parity
    rng_r = np.random.default_rng(303)
    cent = rng_r.random((80, 3)); cent[5] = cent[2] + [1e-9, -1e-9, 0.0]
    imgs = np.concatenate([cent[:30] + rng_r.uniform(-1e-8, 1e-8, (30, 3)), (cent[30:50] + [1., -1., 0.]) % 1.0, rng_r.random((25, 3))])
    d = imgs[:, None, :] - cent[None, :, :]; d -= np.rint(d)
    np.testing.assert_allclose(orbit_syms._min_image_residual(imgs, cent), np.sqrt((d * d).sum(-1)).min(1), rtol=1e-13, atol=1e-14)

    # validate_atomic_symmetries cKDTree parity
    R, Rinv, tau = _nonsym_c4_8()
    coords, types = [], []
    for pos, sp in zip(([0., 0., 0.], [0.13, 0.27, 0.08], [0.9999999, 0.5, 0.12]), (1, 2, 1)):
        for p in ((np.asarray(pos)[None] @ Rinv.transpose(0, 2, 1) + tau) % 1.0).reshape(-1, 3):
            if not any(np.max(np.abs((p - q) - np.round(p - q))) < 1e-5 for q, t in zip(coords, types) if t == sp):
                coords.append(p); types.append(sp)
    ac, at = np.asarray(coords), np.asarray(types, np.int32)
    sm = SymMaps.__new__(SymMaps)
    assert sm.validate_atomic_symmetries(SimpleNamespace(atom_crys=ac, atom_types=at, ntran=len(R), sym_matrices=R, translations=tau * 2 * np.pi), tol=1e-6) == []
    bad = ac.copy(); bad[3] = (bad[3] + [0.07, 0., 0.]) % 1.0
    assert len(sm.validate_atomic_symmetries(SimpleNamespace(atom_crys=bad, atom_types=at, ntran=len(R), sym_matrices=R, translations=tau * 2 * np.pi), tol=1e-6)) > 0


def test_symmetry_maps_ibz_unfold_lorentz_evidence_and_directed_edges(mesh1x1):
    from lxkit import placement_cache_stats
    from symmetry_maps import maps as sym_maps, orbit_syms
    from symmetry_maps.density_symmetry_check import _TRSEvidence, _periodic_max_delta, _plan_two_component_evidence, _theta_overlap
    from symmetry_maps.directed_edges import directed_edge_orbit_table

    R, Rinv, tau = _d4h_8()
    Smk = np.concatenate([R, -R], axis=0)
    kg = np.array([6, 6, 4], np.int64)
    full = np.stack([a.ravel() for a in np.meshgrid(np.arange(6), np.arange(6), np.arange(4), indexing="ij")], axis=1)
    irr_idx, sym_idx, irr_out = sym_maps.find_irreducible_bz_points(full, Smk)
    for iq in range(full.shape[0]):
        np.testing.assert_array_equal((Smk[sym_idx[iq]] @ irr_out[irr_idx[iq]]) % kg, full[iq])
    # Duplicate tie-breaking
    irr_dup = np.concatenate([irr_out, irr_out[:3]], axis=0)
    ii2, si2, _ = sym_maps.find_irreducible_bz_points(full, Smk, irr_kgrid_int=irr_dup)
    assert ii2.shape == irr_idx.shape and si2.shape == sym_idx.shape

    # unfold_isdf_one_leg cached & tracer-safe
    Rn, Rninv, taun = _nonsym_c4_8()
    Smkn = np.concatenate([Rn, -Rn], axis=0)
    qfull = np.stack([a.ravel() for a in np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")], axis=1)
    iq_irr, iq_sym, q_irr = sym_maps.find_irreducible_bz_points(qfull, Smkn)
    q_irr_f = sym_maps.bgw_integer_q_to_fractional(q_irr, np.array([2, 2, 2]))
    from symmetry_maps import unfold_orbits_on_lattice
    c_idx, _ = unfold_orbits_on_lattice(np.array([[0, 0, 0]], dtype=np.int64), (4, 4, 4), Rninv, taun)
    p_sp, L_sp = orbit_syms.centroid_source_map_and_wrap(c_idx, Rn, taun * 2 * np.pi, np.array([4, 4, 4]))
    p_all, L_all = np.concatenate([p_sp, p_sp]), np.concatenate([L_sp, L_sp])
    sym_ns = SimpleNamespace(sym_matrices=Rn, sym_mats_k=Smkn, translations=taun * 2 * np.pi, kvecs_asints=qfull, q_irr_kgrid_int=q_irr, irr_idx_q=iq_irr)
    rng = np.random.default_rng(505)
    z_np = wf.cgrand(rng, len(q_irr), len(c_idx))
    z_dev = wf.put(z_np, mesh1x1, P(None, "x"))
    src_g = np.zeros((len(q_irr), 3), np.int32)
    ref = np.empty((len(qfull), len(c_idx)), np.complex128)
    for iq in range(len(qfull)):
        s, p = int(iq_sym[iq]), int(iq_irr[iq])
        ph_t = sym_maps.tau_phase_row(Rn[s % len(Rn)], taun[s % len(Rn)] * 2 * np.pi, q_irr_f[p][None])
        val = (1.0 if ph_t is None else ph_t[0]) * np.exp(-2j * np.pi * (L_all[s] @ q_irr_f[p])) * z_np[p, p_all[s]]
        ref[iq] = np.conj(val) if s >= len(Rn) else val
    b0 = placement_cache_stats()["hits"]
    o1 = sym_maps.unfold_isdf_one_leg(z_dev, sym=sym_ns, sym_idx=iq_sym, sym_perm=p_all, L_table=L_all, q_irr_frac=q_irr_f, kgrid=np.array([2, 2, 2]), mesh_xy=mesh1x1, component_action="scalar", source_gvec_components=src_g)
    o2 = sym_maps.unfold_isdf_one_leg(z_dev, sym=sym_ns, sym_idx=iq_sym, sym_perm=p_all, L_table=L_all, q_irr_frac=q_irr_f, kgrid=np.array([2, 2, 2]), mesh_xy=mesh1x1, component_action="scalar", source_gvec_components=src_g)
    assert placement_cache_stats()["hits"] > b0
    np.testing.assert_allclose(np.asarray(o1), ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(o2), ref, rtol=1e-13, atol=1e-13)
    o_jit = jax.jit(lambda z: sym_maps.unfold_isdf_one_leg(z, sym=sym_ns, sym_idx=iq_sym, sym_perm=p_all, L_table=L_all, q_irr_frac=q_irr_f, kgrid=np.array([2, 2, 2]), mesh_xy=mesh1x1, component_action="scalar", source_gvec_components=src_g))(z_dev)
    np.testing.assert_allclose(np.asarray(o_jit), ref, rtol=1e-13, atol=1e-13)

    # mix_lorentz_blocks eager + jitted
    act = np.zeros((4, 4, 4)); act[:, 0, 0] = 1.0; act[:, 1:, 1:] = rng.standard_normal((4, 3, 3))
    s_l = SimpleNamespace(lorentz_action=lambda rows: act[rows])
    bl_h = {(a, b): wf.cgrand(rng, 4, 6, 6) for a in (1, 2, 3) for b in (1, 2, 3)}
    bl_h[(0, 0)] = wf.cgrand(rng, 4, 6, 6)
    bl = {k: wf.put(v, mesh1x1, P(None, "x", "y")) for k, v in bl_h.items()}
    got_l = sym_maps.mix_lorentz_blocks(bl, sym=s_l, sym_idx=np.arange(4, dtype=np.int32), mesh_xy=mesh1x1, keys=[(3, 1), (1, 2), (0, 0), (0, 2), (2, 3)])
    assert list(got_l) == [(3, 1), (1, 2), (0, 0), (2, 3)]
    for a, b in got_l:
        r_l = sum((act[:, a, c] * act[:, b, d])[:, None, None] * bl_h[(c, d)] for (c, d) in bl_h if (a == 0) == (c == 0) and (b == 0) == (d == 0))
        np.testing.assert_allclose(np.asarray(got_l[(a, b)]), r_l, rtol=1e-13, atol=1e-13)

    # density_symmetry_check evidence + _theta_overlap
    kpts = np.array([[0., 0., 0.], [0.5, 0., 0.], [0.25, 0., 0.], [0.75, 0., 0.], [0.125, 0.25, 0.], [0.25, 0.875, 0.], [0.1, 0.3, 0.2]])
    wts = np.array([0.05, 0.1, 0.2, 0.2, 0.15, 0.15, 0.15])
    ev_got = _plan_two_component_evidence(kpts, R, wts, max_k=0, tol=1e-7)
    assert any(e.kind == "trim" for e in ev_got) and any(e.kind == "raw-pair" for e in ev_got) and any(e.kind == "spatial-pair" for e in ev_got)
    all_g = np.unique(rng.integers(-12, 13, (400, 3), dtype=np.int64), axis=0)
    sg, tg = all_g[:200], np.unique(np.concatenate([-all_g[:100] - np.array([1, 1, 0]), all_g[-60:]]), axis=0)
    src_w, dst_w = wf.cgrand(rng, 4, 2, len(sg)), wf.cgrand(rng, 4, 2, len(tg))
    lut = {tuple(int(v) for v in g): i for i, g in enumerate(tg)}
    ref_ov = np.zeros((4, 4), np.complex128)
    for ig, g in enumerate(sg):
        jg = lut.get(tuple(int(v) for v in (-g - np.array([1, 1, 0]))))
        if jg is not None:
            ref_ov += np.outer(np.conj(dst_w[:, 0, jg]), np.conj(src_w[:, 1, ig])) - np.outer(np.conj(dst_w[:, 1, jg]), np.conj(src_w[:, 0, ig]))
    np.testing.assert_allclose(_theta_overlap(src_w, sg, np.array([0.25, 0.5, 0.]), dst_w, tg, np.array([0.75, 0.5, 0.])), ref_ov, rtol=1e-13, atol=1e-13)

    # directed_edge_orbit_table refusal + forward/adjoint branches
    k4 = np.array([4, 4, 2], np.int64)
    f4 = np.stack([a.ravel() for a in np.meshgrid(np.arange(4), np.arange(4), np.arange(2), indexing="ij")], axis=1)
    ii4, si4, io4 = sym_maps.find_irreducible_bz_points(f4, Smk)
    sids = (io4[:, 0] * 8 + io4[:, 1] * 2 + io4[:, 2]).astype(np.int32)
    with pytest.raises(ValueError, match="PT-EDGE-INCOMPLETE"):
        directed_edge_orbit_table(kgrid=k4, kgrid_shift=np.zeros(3), sym_mats_k=Smk, irr_idx_k=ii4, sym_idx_k=si4, source_full_ids=sids, source_steps=np.eye(3, dtype=np.int32), n_sym_spatial=len(R))
    eye_m = np.stack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)])
    tbl = directed_edge_orbit_table(kgrid=k4, kgrid_shift=np.zeros(3), sym_mats_k=eye_m, irr_idx_k=np.arange(32, dtype=np.int32), sym_idx_k=np.zeros(32, dtype=np.int32), source_full_ids=np.arange(32, dtype=np.int32), source_steps=np.eye(3, dtype=np.int32), n_sym_spatial=1)
    assert np.any(tbl["reverse"]) and np.any(~tbl["reverse"])


# ---------------------------------------------------------------------------
# 4. centroid.kmeans_isdf & centroid.sketch_select
# ---------------------------------------------------------------------------

def test_kmeans_isdf_fused_notie_orbit_kpp_and_2x2_parity(mesh1x1, mesh2x2):
    from centroid import kmeans_isdf as km
    from symmetry_maps import orbit_syms

    R_np, Rinv_np, tau_np = _nonsym_c4_8()
    R, Rinv, tau = jnp.asarray(R_np, np.int32), jnp.asarray(Rinv_np, np.int32), jnp.asarray(tau_np, np.float64)
    rng = np.random.default_rng(808)
    positions, reps = jnp.asarray(rng.random((96, 3))), jnp.asarray(rng.random((6, 3))).at[0].set([0., 0., 0.]).at[1].set([0.5, 0.5, 0.25])
    rho = jnp.asarray(rng.uniform(0.1, 2.0, (96,)))
    avec = np.array([[5.0, 0.0, 0.0], [1.5, 4.8, 0.0], [0.5, 0.8, 6.0]])
    metric = jnp.asarray(avec @ avec.T)
    offsets = km.static_offsets(km.build_min_image_offsets(np.asarray(metric)))

    # Independent NumPy reference for orbit nearest-neighbor & tie-averaged fold-back update
    pos_np, reps_np, rho_np, g_np = np.asarray(positions), np.asarray(reps), np.asarray(rho), np.asarray(metric)
    offs_np = np.asarray(offsets, dtype=np.float64)
    img_np = np.einsum("sab,cb->sca", Rinv_np, reps_np) + tau_np[:, None, :]          # (S, C, 3) (wrap=False)
    d0 = pos_np[:, None, None, :] - img_np[None, :, :, :]
    d0 = d0 - np.round(d0)
    cand_d = d0[..., None, :] + offs_np[None, None, None, :, :]                       # (P, S, C, O, 3)
    cand_d2 = np.einsum("pscoi,ij,pscoj->psco", cand_d, g_np, cand_d)
    best_o = np.argmin(cand_d2, axis=-1)
    d2_psc = np.take_along_axis(cand_d2, best_o[..., None], axis=-1)[..., 0]          # (P, S, C)
    del_psc = np.take_along_axis(cand_d, best_o[..., None, None], axis=-2)[..., 0, :]
    d2_pc = np.min(d2_psc, axis=1)
    lbl_r = np.argmin(d2_pc, axis=1).astype(np.int32)
    d2_r = d2_pc[np.arange(len(pos_np)), lbl_r]
    p_ref = np.zeros((6, 4), dtype=np.float64)
    for pi in range(len(pos_np)):
        ci = int(lbl_r[pi])
        tied = d2_psc[pi, :, ci] <= d2_r[pi] + 1e-10
        d_rep = np.einsum("sab,sb->sa", R_np[tied], del_psc[pi, tied, ci]).mean(axis=0)
        p_ref[ci, :3] += rho_np[pi] * d_rep
        p_ref[ci, 3] += rho_np[pi]
    lbl_g, d2_g = km._assign_labels_orbit_nearest(positions, reps, metric, 6, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)
    np.testing.assert_array_equal(np.asarray(lbl_g), lbl_r)
    np.testing.assert_allclose(np.asarray(d2_g), d2_r, rtol=1e-14, atol=1e-14)
    p_got = km._orbit_local_update_packed_fused(positions, reps, rho, lbl_g, d2_g, 6, metric, offsets, R, Rinv, tau)
    np.testing.assert_allclose(np.asarray(p_got), p_ref, rtol=1e-13, atol=1e-13)
    canon, _ = km._orbit_finalize_update(reps, p_got[:, :3], p_got[:, 3], metric, offsets, Rinv, tau)
    ref_canon = orbit_syms.canonicalize_orbit((reps + jnp.where(p_got[:, 3:4] > 0, p_got[:, :3] / jnp.maximum(p_got[:, 3:4], 1e-10), 0.0)) % 1.0, Rinv, tau)
    np.testing.assert_allclose(np.asarray(canon), np.asarray(ref_canon), atol=1e-15)
    assert "dot_general" not in str(jax.make_jaxpr(lambda p, r, w, l, d, m, Rm, Rim, t: km._orbit_local_update_packed_fused(p, r, w, l, d, 6, m, offsets, Rm, Rim, t))(positions, reps, rho, lbl_g, d2_g, metric, R, Rinv, tau))
    hlo_2 = km._assign_labels_orbit_nearest.lower(positions, reps, metric, 6, c_block=4, offsets=offsets, Rinv=Rinv[:2], tau=tau[:2]).as_text()
    hlo_8 = km._assign_labels_orbit_nearest.lower(positions, reps, metric, 6, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau).as_text()
    assert abs(len(hlo_8.splitlines()) - len(hlo_2.splitlines())) < 15

    # Orbit-reduced k-means++ + canonical cache reuse + 2x2 vs 1x1 parity
    Rd, Rdinv, taud = _d4h_8()
    km._GRID_ORBIT_CANONICAL_CACHE.clear()
    c1 = km.grid_orbit_canonical((6, 6, 4), Rdinv, taud, R=Rd)
    assert not c1.flags.writeable and km.grid_orbit_canonical((6, 6, 4), Rdinv, taud) is c1
    rho_g = (1.0 + (c1 % 7) * 0.3).reshape(6, 6, 4)
    fidx, ow = km.grid_orbit_representatives(rho_g, Rdinv, taud, R=Rd)
    np.testing.assert_allclose(ow.sum(), rho_g.sum(), rtol=1e-14)
    seen = {}
    orig_kpp = km.kmeans_pp_init
    with patch.object(km, "kmeans_pp_init", side_effect=lambda *a, **k: (seen.update(n_logical=k.get("n_logical"), pos_len=int(a[0].shape[0])) or orig_kpp(*a, **k))):
        lbl, cents, _, _ = km.weighted_kmeans_jax(np.diag([5., 5., 7.]), rho_g, N_c=4, max_steps=10, tolerance=1e-8, seed=42, mesh=mesh1x1, mesh_axis=("x", "y"), init_method="kpp", R=Rd, Rinv=Rdinv, tau=taud, return_labels=False, orbit_init=True)
    assert lbl is None and seen["n_logical"] == fidx.size and seen["pos_len"] == fidx.size and cents.shape == (4, 3)

    _, c4, s4, mv4 = km.weighted_kmeans_jax(np.diag([5., 5., 8.]), rho_g, 4, max_steps=15, tolerance=1e-8, seed=19, R=Rd, Rinv=Rdinv, tau=taud, mesh=mesh2x2, mesh_axis=("x", "y"))
    _, c1m, s1, mv1 = km.weighted_kmeans_jax(np.diag([5., 5., 8.]), rho_g, 4, max_steps=15, tolerance=1e-8, seed=19, R=Rd, Rinv=Rdinv, tau=taud, mesh=mesh1x1, mesh_axis=("x", "y"))
    assert s4 == s1 and np.allclose(c4, c1m, atol=1e-12) and np.allclose(float(mv4), float(mv1), atol=1e-13)


def test_sketch_select_tiled_cholesky_and_while_loop_early_exit(mesh1x1, mesh2x2):
    from centroid import sketch_select as ss
    from tests.unit.test_unit_centroid_selection import _numpy_group_order, _orbits, _select

    rng = np.random.default_rng(909)
    sizes = [1, 1, 2, 2, 4, 4, 8, 8, 8, 8]
    gid = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes); rng.shuffle(gid)
    budget = 26
    r = ss.sketch_rows_default(budget)
    Y = wf.cgrand(rng, r, int(gid.size))
    piv_ref = _numpy_group_order(Y.conj().T @ Y, gid, budget)
    piv_g, rank_g, _, d_tk, *_ = _select(mesh1x1, Y, gid, len(sizes), budget, n_slots=1, gamma=1.0)
    assert rank_g == len(piv_ref) and np.array_equal(piv_g, piv_ref) and np.all(np.isfinite(d_tk))
    piv_m, rank_m, df_m, *_ = _select(mesh1x1, Y, gid, len(sizes), budget, n_slots=4, gamma=0.75)
    assert piv_m.size <= budget and piv_m.size == np.unique(piv_m).size and rank_m > 0 and np.all(np.isfinite(df_m))

    # Tiled BLAS-3 Cholesky 2x2 vs 1x1 parity + byte-bounded widths
    M, b2 = 64, 36
    r2 = ss.sketch_rows_default(b2)
    assert 1 <= ss._deflate_chunk(r2, 40) <= 40 and 1 <= ss._cholesky_panel_width(40, 4) <= 40
    Y2 = wf.cgrand(rng, r2, M); gid2, ng2 = _orbits(rng, M)
    o4, o1 = _select(mesh2x2, Y2, gid2, ng2, b2, n_slots=12, gamma=0.7), _select(mesh1x1, Y2, gid2, ng2, b2, n_slots=12, gamma=0.7)
    assert np.array_equal(o4[0], o1[0]) and o4[1] == o1[1]
    np.testing.assert_allclose(o4[2], o1[2], rtol=0, atol=1e-10 * o1[7])


# ==========================================================================
# Source: tests/test_w12_bfgs_fold.py
# ==========================================================================
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

import tests.unit.test_unit_centroid_refine as _ref


def _mesh(shape):
    world = int(np.prod(shape))
    if len(jax.devices("cpu")) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    return Mesh(np.asarray(jax.devices("cpu")[:world]).reshape(shape), ("x", "y"))


def _make_sym_problem(couplings, *, qs=None, weights=None, left=None, right=None, n_occ=None,
                      with_sym=True, with_energies=True, read_counter=None):
    from centroid.refine_objective import RefineProblem
    s = _ref._system()
    qs = list(range(len(s.kpts))) if qs is None else list(qs)
    left = _ref.LEFT if left is None else left
    right = _ref.RIGHT if right is None else right
    n_occ = _ref.N_OCC if n_occ is None else n_occ
    W, w = _ref._group()
    R = np.rint(np.linalg.inv(W.astype(np.float64))).astype(np.int64)
    sym_group = (R, W, w, _ref.AVEC) if with_sym else None
    energies = s.energies[:, :right[1]] if with_energies else None

    def reader(k):
        if read_counter is not None:
            read_counter.append(int(k))
        return s.psi[int(k)]

    return RefineProblem(
        read_psi_G=reader,
        miller=s.miller, live=s.live, kpts=s.kpts,
        kq=s.kq[qs], couplings=couplings,
        q_weight=np.ones(len(qs)) if weights is None else np.asarray(weights, np.float64),
        left=left, right=right, n_occ=n_occ, ridge_rel=_ref.RIDGE,
        sym_group=sym_group, energies=energies,
    )


def _closed_fine_rows():
    scale = _ref.FINE[0] // _ref.BOX[0]
    reps = [tuple(int(x) * scale + d for x, d in zip(rep, (0, 0, 7))) for rep in _ref.REPS_BOX]
    rows, orbit_id = _ref._orbits(reps, _ref.FINE)
    return rows, orbit_id


# ── 1. ES NUFFT forward, grad, custom_vjp, Bloch pullback, and exact-node endpoint guard ──────────────────────────
def test_es_nufft_value_grad_and_bloch_pullback_parity():
    from centroid import es_nufft as en

    rng = np.random.default_rng(1201)
    bounds = (3, 2, 4)
    g_int = np.array([
        [gx, gy, gz]
        for gx in range(-bounds[0], bounds[0] + 1)
        for gy in range(-bounds[1], bounds[1] + 1)
        for gz in range(-bounds[2], bounds[2] + 1)
    ], dtype=np.int32)
    keep = rng.permutation(len(g_int))[:41]
    g_int = g_int[keep]
    nc, m = 5, 19
    coeffs = rng.standard_normal((nc, len(g_int))) + 1j * rng.standard_normal((nc, len(g_int)))
    # Include exact integer-grid points (0, 0.5, 0.25) to stress the |z| == 1 endpoint guard
    pts = rng.random((m, 3))
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [0.5, 0.25, 0.0]
    bar = rng.standard_normal((nc, m)) + 1j * rng.standard_normal((nc, m))
    kvec = np.array([0.25, -0.5, 0.125], dtype=np.float64)

    # Exact reference
    ph = np.exp(2j * np.pi * (g_int @ pts.T))
    val_ref = coeffs @ ph
    dval_ref = np.stack([
        coeffs @ ((2j * np.pi) * g_int[:, d:d + 1] * ph) for d in range(3)
    ], axis=0)
    grad_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dval_ref))

    u_grid = en.prepare_sparse(coeffs, g_int, bounds, w=8, sigma=2.0)
    val = np.asarray(en.eval_nufft(u_grid, jnp.asarray(pts), w=8, sigma=2.0))
    val2, dval2 = en.eval_and_grad_nufft(u_grid, jnp.asarray(pts), w=8, sigma=2.0)
    grad_pull = np.asarray(en.pull_nufft(u_grid, jnp.asarray(pts), jnp.asarray(bar), w=8, sigma=2.0))

    assert np.all(np.isfinite(val)) and np.all(np.isfinite(grad_pull))
    np.testing.assert_allclose(val, val_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(val2), val_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(dval2), dval_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(grad_pull, grad_ref, rtol=1e-11, atol=1e-11)

    # JAX custom_vjp parity: loss(p) = Re sum conj(bar) * eval_nufft(u, p)
    loss = lambda p: jnp.real(jnp.sum(jnp.conj(jnp.asarray(bar)) * en.eval_nufft(u_grid, p, w=8, sigma=2.0)))
    grad_vjp = np.asarray(jax.grad(loss)(jnp.asarray(pts)))
    np.testing.assert_allclose(grad_vjp, grad_ref, rtol=1e-11, atol=1e-11)

    # Bloch wrapper parity
    ek = np.exp(2j * np.pi * (pts @ kvec))
    bloch_ref = val_ref * ek[None, :]
    dbloch_ref = np.stack([
        (coeffs @ ((2j * np.pi) * (g_int[:, d:d + 1] + kvec[d]) * ph)) * ek[None, :]
        for d in range(3)
    ], axis=0)
    bgrad_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dbloch_ref))
    bval = np.asarray(en.eval_bloch_nufft(u_grid, jnp.asarray(kvec), jnp.asarray(pts), w=8, sigma=2.0))
    bgrad = np.asarray(en.pull_bloch_nufft(
        u_grid, jnp.asarray(kvec), jnp.asarray(pts), jnp.asarray(bar), x_val=jnp.asarray(bval), w=8, sigma=2.0))
    np.testing.assert_allclose(bval, bloch_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bgrad, bgrad_ref, rtol=1e-11, atol=1e-11)

    # Dense prepare_box parity
    box = (9, 7, 11)
    f_box = np.zeros((nc,) + box, dtype=np.complex128)
    for j, (gx, gy, gz) in enumerate(g_int):
        f_box[:, gx % box[0], gy % box[1], gz % box[2]] = coeffs[:, j]
    u_box = en.prepare_box(f_box, box, w=8, sigma=2.0, mode_bounds=bounds)
    val_box = np.asarray(en.eval_nufft(u_box, jnp.asarray(pts), w=8, sigma=2.0))
    np.testing.assert_allclose(val_box, val_ref, rtol=1e-12, atol=1e-12)

    # U_b default parameters (w=9, sigma=1.5, beta=12*pi): < 1e-12 rel val, < 1e-11 rel grad (FP64 sweet spot)
    u_box9 = en.prepare_box(f_box, box, w=9, sigma=1.5, mode_bounds=bounds)
    bval9 = np.asarray(en.eval_bloch_nufft(u_box9, jnp.asarray(kvec), jnp.asarray(pts), w=9, sigma=1.5))
    bgrad9 = np.asarray(en.pull_bloch_nufft(
        u_box9, jnp.asarray(kvec), jnp.asarray(pts), jnp.asarray(bar), x_val=jnp.asarray(bval9), w=9, sigma=1.5))
    v_scale = float(np.max(np.abs(bloch_ref)))
    g_scale = float(np.max(np.abs(bgrad_ref)))
    assert float(np.max(np.abs(bval9 - bloch_ref))) < 1e-12 * v_scale
    assert float(np.max(np.abs(bgrad9 - bgrad_ref))) < 1e-11 * g_scale

    # Derivative endpoint guard: rational fine-lattice point with |z| = 1 - 1e-11 must have finite, accurate grad
    n_os = u_box9.shape[0]
    pts_ep = pts.copy()
    pts_ep[0, 0] = (0.5 + 1e-11) / n_os   # lands right on |z| ~ 1 - 2e-11 for odd w=9
    bloch_ep_ref = np.einsum("bg,gm->bm", coeffs, np.exp(2j * np.pi * (g_int + kvec) @ pts_ep.T))
    bgrad_ep_ref = np.zeros_like(pts_ep)
    for d in range(3):
        df = np.einsum("bg,g,gm->bm", coeffs, 2j * np.pi * (g_int[:, d] + kvec[d]),
                       np.exp(2j * np.pi * (g_int + kvec) @ pts_ep.T))
        bgrad_ep_ref[:, d] = np.real(np.sum(np.conj(bar) * df, axis=0))
    bval_ep = np.asarray(en.eval_bloch_nufft(u_box9, jnp.asarray(kvec), jnp.asarray(pts_ep), w=9, sigma=1.5))
    bgrad_ep = np.asarray(en.pull_bloch_nufft(
        u_box9, jnp.asarray(kvec), jnp.asarray(pts_ep), jnp.asarray(bar), x_val=jnp.asarray(bval_ep), w=9, sigma=1.5))
    assert np.all(np.isfinite(bgrad_ep))
    assert float(np.max(np.abs(bval_ep - bloch_ep_ref))) < 1e-12 * float(np.max(np.abs(bloch_ep_ref)))
    assert float(np.max(np.abs(bgrad_ep - bgrad_ep_ref))) < 1e-10 * float(np.max(np.abs(bgrad_ep_ref)))


# ── 2. Full-BZ parity: shard_mode ('q'/'k'), stream_k, U_b (w=9), kconv, dispatch policy, 1-dev vs 4-dev ───────
def test_objective_full_bz_nufft_and_sharding_modes_parity():
    from centroid import refine_descent as rd
    from centroid import refine_objective as ro
    from centroid.refine_objective import value_and_grad
    one, four = _mesh((1, 1)), _mesh((2, 2))
    probe_miller, xi = _ref.complete_probes()
    c_exact = _ref.brute_couplings(xi, probe_miller)
    prob = _make_sym_problem(c_exact, with_sym=False)
    rows = _ref._general_rows(n_points=18, seed=7)
    lat = np.asarray(_ref.FINE, dtype=np.float64)

    assert ro._UB_W_DEFAULT == 9
    assert not hasattr(ro, "_should_use_nufft_psi")

    ref_q1 = value_and_grad(prob, rows, _ref.FINE, mesh=one, shard_mode="q", stream_k=False,
                            use_ub=False, use_kconv=False)
    want = _ref.referee(rows / lat)
    np.testing.assert_allclose([ref_q1.value, ref_q1.j_v, ref_q1.j_x], want, rtol=1e-10)
    grad_fd = _ref.referee_grad(rows / lat)
    assert np.linalg.norm(ref_q1.grad - grad_fd) < 1e-7 * np.linalg.norm(grad_fd)

    # Test every full-BZ execution mode (q/k sharding, stream_k, U_b w=9, and Mode 1+2 kconv) vs 1-dev reference
    configs = [
        (one, "q", True, False, False),
        (four, "q", False, False, False),
        (four, "k", False, False, False),
        (four, "k", True, False, False),
        (four, "q", False, True, False),
        (four, "k", False, True, False),
        (four, "q", False, False, True),
        (four, "q", False, True, True),
        (four, "k", False, False, True),
        (four, "k", False, True, True),
    ]
    g_scale = float(np.abs(ref_q1.grad).max())
    for mesh, sm, sk, ub, kc in configs:
        got = value_and_grad(prob, rows, _ref.FINE, mesh=mesh, shard_mode=sm, stream_k=sk,
                             use_ub=ub, use_kconv=kc)
        tol_v = 1e-11 if ub else 1e-12
        tol_g = 1e-10 if ub else 1e-12
        assert abs(got.value - ref_q1.value) < tol_v * max(1.0, abs(ref_q1.value)), (mesh, sm, sk, ub, kc)
        assert abs(got.j_v - ref_q1.j_v) < tol_v * max(1.0, abs(ref_q1.j_v))
        assert abs(got.j_x - ref_q1.j_x) < tol_v * max(1.0, abs(ref_q1.j_x))
        np.testing.assert_allclose(got.grad, ref_q1.grad, rtol=tol_g, atol=tol_g * g_scale)

    # Wave 20 dispatch policies: _should_use_kconv + _choose_shard_mode (CrI3 3x3, Si 4^3, CrI3 4x4/8x8)
    bud_40, bud_80 = int(35.2e9), int(70.4e9)
    dummy_kg = ((3, 3, 1), None, None, None)
    # CrI3 3x3 80 Ry (nk=9, nq=9, P=4, ns=2, n_u=3, m_pad=2240, full-BZ): NEVER fires auto, and HBM gate rejects True!
    assert not ro._should_use_kconv(dummy_kg, 9, 9, 12, 3, 2, 2240, False, True, False, False, False, bud_80,
                                    use_kconv="auto", n_dev=4)
    assert not ro._should_use_kconv(dummy_kg, 9, 9, 12, 3, 2, 2240, False, False, False, False, False, bud_80,
                                    use_kconv="auto", n_dev=4)
    assert not ro._should_use_kconv(dummy_kg, 9, 9, 12, 3, 2, 2240, False, True, False, False, False, bud_80,
                                    use_kconv=True, n_dev=4)
    # Small full-BZ with shard_k=True: auto is ALWAYS False, explicit True works when it fits HBM
    assert not ro._should_use_kconv(dummy_kg, 64, 64, 64, 2, 1, 64, False, True, False, False, False, bud_40,
                                    use_kconv="auto", n_dev=4)
    assert ro._should_use_kconv(dummy_kg, 64, 64, 64, 2, 1, 64, False, True, False, False, False, bud_40,
                                use_kconv=True, n_dev=4)
    # Full-BZ not shard_k: fires auto iff nq_loc >= 12 * ns (e.g. nq=48, P=4 -> nq_loc=12 >= 12*1, < 12*2)
    assert ro._should_use_kconv(dummy_kg, 48, 64, 64, 2, 1, 128, False, False, False, False, False, bud_40,
                                use_kconv="auto", n_dev=4)
    assert not ro._should_use_kconv(dummy_kg, 48, 64, 64, 2, 2, 128, False, False, False, False, False, bud_40,
                                    use_kconv="auto", n_dev=4)
    # IBZ auto: fires iff nk >= 16 and n_q >= 4 (Si 4^3, CrI3 4x4, CrI3 8x8 -> True; nk=9 -> False)
    assert ro._should_use_kconv(dummy_kg, 8, 64, 64, 3, 1, 640, False, False, True, True, True, bud_40,
                                use_kconv="auto", n_dev=4, nk_par=8)
    assert ro._should_use_kconv(dummy_kg, 16, 16, 16, 2, 2, 1024, False, False, True, True, True, bud_40,
                                use_kconv="auto", n_dev=4, nk_par=6)
    assert not ro._should_use_kconv(dummy_kg, 9, 9, 12, 2, 2, 256, False, False, True, True, True, bud_40,
                                    use_kconv="auto", n_dev=4, nk_par=5)
    # _choose_shard_mode: full-BZ always uses 'k' when psi_bytes exceeds threshold (including nk=9 CrI3 3x3)
    assert ro._choose_shard_mode("auto", 4, 9, 9, 22 << 30, bud_80, ng=76533) == "k"
    assert ro._choose_shard_mode("auto", 4, 8, 8, 22 << 30, bud_80, ng=76533) == "k"
    assert ro._choose_shard_mode("k", 1, 9, 9, 1 << 20, bud_80, ng=76533) == "q"

    # Unified GPU-resident L-BFGS matches across shard_mode='q'/'k', use_kconv, use_ub, and compat alias
    W_id = np.eye(3, dtype=np.int64)[None]
    t_id = np.zeros((1, 3), dtype=np.float64)
    r_q, jv_q, jx_q = rd.refine_points_device(
        prob, rows, _ref.FINE, W_id, t_id, _ref.AVEC, mesh=four, fine_lattice=_ref.FINE,
        max_iters=3, stop=(2, 1e-6), accept_cap=True, shard_mode="q", ibz=False, use_ub=False, use_kconv=False)
    r_k, jv_k, jx_k = ro.refine_points_device_accelerated(
        prob, rows, _ref.FINE, W_id, t_id, _ref.AVEC, mesh=four, fine_lattice=_ref.FINE,
        max_iters=3, stop=(2, 1e-6), accept_cap=True, shard_mode="k", ibz=False, use_ub=False, use_kconv=False)
    r_kc_ub, jv_kc_ub, jx_kc_ub = rd.refine_points_device(
        prob, rows, _ref.FINE, W_id, t_id, _ref.AVEC, mesh=four, fine_lattice=_ref.FINE,
        max_iters=3, stop=(2, 1e-6), accept_cap=True, shard_mode="k", ibz=False, use_ub=True, use_kconv=True)
    assert abs(r_k.value - r_q.value) < 1e-12
    assert abs(jv_k - jv_q) < 1e-12 and abs(jx_k - jx_q) < 1e-12
    np.testing.assert_array_equal(r_k.rows, r_q.rows)
    assert abs(r_kc_ub.value - r_q.value) < 1e-10
    assert abs(jv_kc_ub - jv_q) < 1e-10 and abs(jx_kc_ub - jx_q) < 1e-10
    np.testing.assert_array_equal(r_kc_ub.rows, r_q.rows)

    # Mode-1 prewarm q_sel match: non-ROCm passes q_sel != None so MathDx prewarms bit-16 variant
    import ffi.fft as _ff
    seen_qsel: list = []
    orig_mk = _ff.make_fused_conv_kparent

    def _spy_mk(*a, **kw):
        seen_qsel.append(kw.get("q_sel"))
        return orig_mk(*a, **kw)

    ro._KCONV_CACHE.clear()
    with patch.object(_ff, "make_fused_conv_kparent", side_effect=_spy_mk):
        ro._kconv_plan_cached(prob, None, four, ro._window_plan(prob.left, prob.right, prob.n_occ), 1, 32, 4, False, False)
    assert seen_qsel and all(qs is not None for qs in seen_qsel), f"expected q_sel prewarm, got {seen_qsel}"
    ro._KCONV_CACHE.clear()


def test_sampling_metric_disjoint_segments_zero_redundant_ifft_and_stash(monkeypatch):
    """Multi-segment build_feature_metric_diagonal IFFTs each band ONCE and preserves retain_psi_out stash."""
    import gw.qsgw_density as qd
    from wfn_loader import IBZRows, WfnLoader
    from centroid import refine_objective as ro
    from centroid.sampling_metric import build_feature_metric_diagonal

    four = _mesh((2, 2))
    wfn_path = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"
    wfn = WfnLoader(str(wfn_path))
    wfn.adopt_mesh(four)
    sym = wfn.symmetry()

    calls: list[tuple[int, int]] = []
    orig_rho = qd.rho_from_wfns

    def _spy_rho(psi_g, occ, *a, **kw):
        occ_np = np.asarray(occ, dtype=np.float64)
        assert np.all(occ_np == 1.0), "segment-aligned chunks must have zero masked-out 0-weight bands!"
        calls.append((int(occ_np.shape[0]), int(occ_np.shape[1])))
        return orig_rho(psi_g, occ, *a, **kw)

    monkeypatch.setattr(qd, "rho_from_wfns", _spy_rho)
    stash: dict = {}
    diag, (rho_l, rho_r) = build_feature_metric_diagonal(
        wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=four,
        verbose=False, return_densities=True, density_windows=((0, 5), (0, 7)),
        retain_psi_out=stash,
    )
    # 3 disjoint segments [0,3), [3,5), [5,7) -> total bands transformed per k == 7 (NOT 3*7=21!)
    n_parents = int(len(stash["parents"]))
    total_k_bands = sum(k * b for k, b in calls)
    assert total_k_bands == n_parents * 7, f"redundant IFFTs detected: {calls} (n_parents={n_parents})"
    assert sorted({b for _, b in calls}) == [2, 3]

    # Exact parity against separate single-window calls
    monkeypatch.undo()
    diag_ref = build_feature_metric_diagonal(wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=four, verbose=False)
    _, (rho_l_ref, _) = build_feature_metric_diagonal(
        wfn, sym, (0, 5), (0, 5), gamma_mode="charge", dist_mesh=four, verbose=False, return_densities=True)
    _, (rho_r_ref, _) = build_feature_metric_diagonal(
        wfn, sym, (0, 7), (0, 7), gamma_mode="charge", dist_mesh=four, verbose=False, return_densities=True)
    np.testing.assert_allclose(diag, diag_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rho_l, rho_l_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rho_r, rho_r_ref, rtol=1e-13, atol=1e-13)

    # Verify retain_psi_out stash resharding ('full', 'ng', 'k') across non-uniform segment widths (3, 2, 2)
    ref_psi = np.asarray(wfn.load(bands=(0, 7), k=IBZRows(tuple(int(p) for p in stash["parents"]))))[:, :7]
    for kind in ("full", "ng", "k"):
        stash_copy = dict(stash, shards={k: [a.copy() for a in v] for k, v in stash["shards"].items()})
        res = ro._reshard_stash_to_local_host(stash_copy, 0, 7, four, kind)
        if kind == "full":
            np.testing.assert_array_equal(res, ref_psi)
        elif kind == "ng":
            arr_ng, g_lo, g_hi = res
            np.testing.assert_array_equal(arr_ng, ref_psi[:, :, :, g_lo:g_hi])
        else:
            for ki, arr_k in res.items():
                np.testing.assert_array_equal(arr_k, ref_psi[ki])


# ── 3. Wave 12 Closure #1: nl == nocc (L == O) merged bl + bo exact parity vs general 3-slot & referee ────────────
def test_w12_nl_eq_nocc_merged_bl_bo_exact_parity():
    from centroid import refine_objective as ro
    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    # Window with L == O == (0, 4), R == (0, 7), n_occ == 4
    left_lo, right_lo, n_occ = (0, 4), (0, 7), 4
    plan_merged = ro._window_plan(left_lo, right_lo, n_occ)
    assert plan_merged.n_u == 2
    assert plan_merged.idx_l == 0 and plan_merged.idx_o == 0 and plan_merged.idx_r == 1

    # Verify L == R and L == R == O deduplication too
    plan_lr = ro._window_plan((0, 7), (0, 7), 4)
    assert plan_lr.n_u == 2 and plan_lr.idx_l == 0 and plan_lr.idx_r == 0 and plan_lr.idx_o == 1
    plan_all = ro._window_plan((0, 4), (0, 4), 4)
    assert plan_all.n_u == 1 and plan_all.idx_l == 0 and plan_all.idx_r == 0 and plan_all.idx_o == 0

    # Build physical probe couplings for L=(0,4), R=(0,7) (slice of exact grid pair densities)
    n_k = len(s.kpts)
    probe_miller, xi = _ref.complete_probes()
    c_lo = _ref.brute_couplings(xi, probe_miller)[:, :, :, :4, :]
    n_p, n_l, n_r = c_lo.shape[1], c_lo.shape[3], c_lo.shape[4]

    # Build an explicit UNMERGED 3-slot plan for the exact same windows to compare merged vs unmerged directly
    plan_unmerged = ro._WindowPlan(
        left=left_lo, right=right_lo, occ=(0, 4), no=4,
        n_u=3, idx_l=0, idx_r=1, idx_o=2,
        segs=((0, 4, (0, 1, 2)), (4, 7, (1,))),
    )

    rows, _ = _closed_fine_rows()
    prob_full = _make_sym_problem(c_lo, left=left_lo, right=right_lo, n_occ=n_occ, with_sym=False)
    prob_ibz = _make_sym_problem(c_lo, left=left_lo, right=right_lo, n_occ=n_occ, with_sym=True)

    # Merged 2-slot execution (full-BZ 1-dev, full-BZ 4-dev, IBZ 1-dev, IBZ 4-dev)
    res_m1 = ro.value_and_grad(prob_full, rows, _ref.FINE, mesh=one, ibz=False)
    res_m4 = ro.value_and_grad(prob_full, rows, _ref.FINE, mesh=four, ibz=False)
    res_ibz1 = ro.value_and_grad(prob_ibz, rows, _ref.FINE, mesh=one, ibz=True)
    res_ibz4 = ro.value_and_grad(prob_ibz, rows, _ref.FINE, mesh=four, ibz=True)

    # Unmerged 3-slot execution via the same compiled mesh program
    psi_pack, g_bounds, (nb, ns, _) = ro._resident(prob_full, one)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob_full, one)
    rep = NamedSharding(one, jax.sharding.PartitionSpec())
    prog_unmerged = ro._program_full(
        one, n_k, n_k, plan_unmerged, _ref.RIDGE, g_bounds, "q", False, nb, ns)
    u_out = prog_unmerged(
        ro.device_put_process_local(np.asarray(rows, np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_pack, kq_d, kinv_d, c_kf_d, w_d,
    )
    u_j, u_jv, u_jx, u_grad = (np.asarray(o.addressable_data(0)) for o in u_out)

    g_scale = float(np.abs(u_grad).max())
    # Merged 2-slot full-BZ & IBZ match unmerged 3-slot to machine precision
    for res in (res_m1, res_m4):
        assert abs(res.value - float(u_j)) < 1e-13 * max(1.0, abs(float(u_j)))
        assert abs(res.j_v - float(u_jv)) < 1e-13 * max(1.0, abs(float(u_jv)))
        assert abs(res.j_x - float(u_jx)) < 1e-13 * max(1.0, abs(float(u_jx)))
        np.testing.assert_allclose(res.grad, u_grad, rtol=1e-12, atol=1e-12 * g_scale)
    for res in (res_ibz1, res_ibz4):
        assert abs(res.value - float(u_j)) < 1e-12 * max(1.0, abs(float(u_j)))
        assert abs(res.j_v - float(u_jv)) < 1e-12 * max(1.0, abs(float(u_jv)))
        assert abs(res.j_x - float(u_jx)) < 1e-12 * max(1.0, abs(float(u_jx)))
        np.testing.assert_allclose(res.grad, u_grad, rtol=1e-8, atol=1e-8 * g_scale)
    # Well-conditioned check (ridge=1e-4) confirms merged 2-slot IBZ matches full-BZ to < 1e-13!
    r_wc_full = ro.value_and_grad(prob_full._replace(ridge_rel=1e-4), rows, _ref.FINE, mesh=one, ibz=False)
    r_wc_ibz = ro.value_and_grad(prob_ibz._replace(ridge_rel=1e-4), rows, _ref.FINE, mesh=one, ibz=True)
    assert abs(r_wc_ibz.value - r_wc_full.value) < 1e-14 * max(1.0, abs(r_wc_full.value))
    np.testing.assert_allclose(
        r_wc_ibz.grad, r_wc_full.grad, rtol=1e-13, atol=1e-13 * float(np.abs(r_wc_full.grad).max()))

    # Fourth-order finite difference verification for nl == nocc (general well-separated points -> < 1e-9 FD!)
    rows_fd = _ref._general_rows(n_points=12, seed=19)
    res_fd = ro.value_and_grad(prob_full, rows_fd, _ref.FINE, mesh=one, ibz=False)
    lat = np.asarray(_ref.FINE, dtype=np.float64)
    h = 1e-4
    def _eval_u(u):
        x = np.stack([_ref._fourier(s.psi[i, :, 0], s.miller[i], s.kpts[i], u) for i in range(n_k)])
        nv = dv = nx = dx = 0.0
        occ = np.tile(np.arange(n_r) < n_occ, n_k * n_l)
        for iq in range(n_k):
            cm = c_lo[iq].reshape(n_p, -1).T
            v = cm @ cm.conj().T
            c_mat = (np.conj(x[:, :n_l, None, :]) * x[s.kq[iq]][:, None, :n_r, :]).reshape(-1, len(u)).T
            g = c_mat @ c_mat.conj().T
            lam = _ref.RIDGE * np.trace(g).real / len(u)
            pi = c_mat.conj().T @ np.linalg.solve(g + lam * np.eye(len(u)), c_mat)
            r = np.eye(len(v)) - pi
            nv, dv = nv + np.trace(r @ v).real, dv + np.trace(v).real
            nx += np.trace((r @ v @ r.conj().T)[np.ix_(occ, occ)]).real
            dx += np.trace(v[np.ix_(occ, occ)]).real
        return 0.5 * (nv / dv + nx / dx)

    u0 = rows_fd / lat
    assert abs(res_fd.value - _eval_u(u0)) < 1e-11
    for pt_i in (0, 5):
        for d in range(3):
            vals = []
            for step in (-2, -1, 1, 2):
                up = u0.copy()
                up[pt_i, d] += step * h
                vals.append(_eval_u(up))
            g_fd = (vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * h)
            assert abs(res_fd.grad[pt_i, d] - g_fd) < 1e-7 * max(1.0, abs(g_fd))


# ── 4. IBZ k-table + Fix #5 pre-screen + Closure #2 hoist/stacked fold + star=True + orbit_grad ──────────────────
def test_ibz_k_table_prescreen_hoist_orbit_grad_and_stars():
    from centroid import refine_objective as ro
    from centroid.refine_descent import reduced_basis
    from symmetry_maps import lattice_orbit_structure, require_invariant_lattice

    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    probe_miller, xi = _ref.complete_probes()
    c_exact = _ref.brute_couplings(xi, probe_miller)
    prob = _make_sym_problem(c_exact, with_sym=True, with_energies=True)

    # 4a. IBZ reduction finds nk_ibz < nk on C4v crystal
    tbl = ro.build_ibz_k_table(prob, time_reversal=False, tol=1e-10)
    assert tbl is not None and tbl.nk_ibz < tbl.nk

    # 4b. Wave 11 Fix #5 pre-screen fast reject: break symmetry on the lowest band and spy on full copy
    class _SpyArray:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.complex128)
            self.shape = self._arr.shape
            self.full_copied = False

        def __getitem__(self, key):
            return self._arr[key]

        def __array__(self, dtype=None, copy=None):
            self.full_copied = True
            return np.asarray(self._arr, dtype=dtype)

    # Break symmetry on an actual non-parent child k (k_to_ibz maps child -> parent != child)
    child_ks = [ik for ik in range(len(s.kpts)) if int(tbl.parent_k[tbl.k_to_ibz[ik]]) != ik]
    assert child_ks, "expected at least one IBZ child k-point"
    k_child = child_ks[0]
    psi_broken = s.psi.copy()
    psi_broken[k_child, 1, :, :] *= -1.0  # break spatial symmetry at child k while preserving energies
    psi_broken[k_child, 1, 0, 0] += 0.35
    psi_broken[k_child, 1] /= np.linalg.norm(psi_broken[k_child, 1])
    spy = _SpyArray(psi_broken)
    prob_broken = _make_sym_problem(c_exact, with_sym=True, with_energies=True)
    # Build table using spy psi_array -> must reject k_child -> parent on pre-screen
    tbl_broken = ro.build_ibz_k_table(prob_broken, time_reversal=False, tol=1e-10, psi_array=spy)
    assert tbl_broken is None or tbl_broken.nk_ibz > tbl.nk_ibz
    # Verify breaking EVERY non-Gamma k on the pre-screen band (band 0) rejects cleanly without full __array__ copy
    psi_all_broken = s.psi.copy()
    rng_b = np.random.default_rng(999)
    for ik in range(1, len(s.kpts)):
        psi_all_broken[ik, 0] += 0.5 * rng_b.standard_normal(psi_all_broken[ik, 0].shape)
        psi_all_broken[ik, 0] /= np.linalg.norm(psi_all_broken[ik, 0])
    spy_all = _SpyArray(psi_all_broken)
    assert ro.build_ibz_k_table(prob_broken, time_reversal=False, tol=1e-10, psi_array=spy_all) is None
    assert not spy_all.full_copied, "Fix #5 pre-screen must reject broken symmetry without copying all bands!"

    # 4c. IBZ vs full-BZ exact parity (unconstrained grad, 1-dev & 4-dev parent-sharded Grams, stream_k, U_b w=9, kconv)
    rows_closed, _ = _closed_fine_rows()
    full_ref = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=False, use_ub=False, use_kconv=False)
    g_scale = float(np.abs(full_ref.grad).max())
    for mesh, sk, ub in ((one, False, False), (four, False, False), (one, True, False), (four, False, True)):
        got = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=mesh, ibz=True, stream_k=sk,
                                use_ub=ub, use_kconv=False)
        tol_v = 1e-11
        tol_g = 1e-10 if ub else 1e-11
        assert abs(got.value - full_ref.value) < tol_v * full_ref.value
        np.testing.assert_allclose(got.grad, full_ref.grad, rtol=tol_g, atol=tol_g * g_scale)

    # 4d. Wave 12 Closure #2: non-hoisted IBZ matches hoisted IBZ (< 1e-13)
    plan = ro._window_plan(prob.left, prob.right, prob.n_occ)
    g_bounds = ro._g_bounds_from_miller(prob.miller, prob.live)
    psi_ibz, meta_dev = ro._ibz_psi_resident(prob, tbl, one, g_bounds)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob, one)
    c_rot_d = ro._ibz_c_rotated(prob, tbl, c_kf_d, kq_d, one)
    perms = ro._ibz_perms_dev(tbl, rows_closed / np.asarray(_ref.FINE, np.float64), one)
    rep = NamedSharding(one, jax.sharding.PartitionSpec())
    prog_no_hoist = ro._program_ibz(
        one, plan, _ref.RIDGE, g_bounds, False, False, False, False, 7, 1)
    out_nh = prog_no_hoist(
        ro.device_put_process_local(rows_closed.astype(np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d,
    )
    nh_j, _, _, nh_g = (np.asarray(o.addressable_data(0)) for o in out_nh)
    ibz_hoist_ref = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, stream_k=False,
                                      use_ub=False, use_kconv=False)
    assert abs(float(nh_j) - ibz_hoist_ref.value) < 1e-14 * max(1.0, abs(ibz_hoist_ref.value))
    np.testing.assert_allclose(nh_g, ibz_hoist_ref.grad, rtol=1e-13, atol=1e-13 * g_scale)
    np.testing.assert_allclose(nh_g, full_ref.grad, rtol=1e-11, atol=1e-11 * g_scale)

    # 4e. orbit_grad=True projected gradient parity with full-BZ pull(grad)
    W, w_tau = _ref._group()
    orbit_id, rep_idx, _, projector = lattice_orbit_structure(rows_closed, _ref.FINE, W, w_tau)
    A, t_lat = require_invariant_lattice(_ref.FINE, W, w_tau)
    m_arr = np.asarray(_ref.FINE, np.int64)
    images = (np.einsum("sab,ob->soa", A, rows_closed[rep_idx]) + t_lat[:, None, :]) % m_arr
    op = np.argmax(np.all(images[:, orbit_id, :] == rows_closed[None], axis=-1), axis=0)
    basis = reduced_basis(projector, _ref.AVEC)
    active = np.any(basis != 0.0, axis=1)

    def pull_reduced(grad):
        g_rep = np.zeros(active.shape)
        np.add.at(g_rep, orbit_id, np.einsum("iba,ib->ia", W[op], grad))
        return np.einsum("oab,oa->ob", basis, g_rep)[active]

    og_res = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, orbit_grad=True)
    og_stream = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, orbit_grad=True, stream_k=True)
    og_kc = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=four, ibz=True, orbit_grad=True,
                              use_ub=False, use_kconv=True)
    og_kc_ub = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=four, ibz=True, orbit_grad=True,
                                 use_ub=True, use_kconv=True)
    p_ref = pull_reduced(full_ref.grad)
    np.testing.assert_allclose(pull_reduced(og_res.grad), p_ref, rtol=1e-12, atol=1e-12 * np.abs(p_ref).max())
    np.testing.assert_allclose(pull_reduced(og_stream.grad), p_ref, rtol=1e-12, atol=1e-12 * np.abs(p_ref).max())
    assert abs(og_kc.value - full_ref.value) < 1e-11 * full_ref.value
    np.testing.assert_allclose(pull_reduced(og_kc.grad), p_ref, rtol=1e-11, atol=1e-11 * np.abs(p_ref).max())
    assert abs(og_kc_ub.value - full_ref.value) < 1e-11 * full_ref.value
    np.testing.assert_allclose(pull_reduced(og_kc_ub.grad), p_ref, rtol=1e-10, atol=1e-10 * np.abs(p_ref).max())

    # 4f. Star-reduced q with IBZ matches full-BZ full-q (< 1e-10)
    reps, mult = _ref._stars()
    prob_star = _make_sym_problem(_ref.brute_couplings(xi[reps], probe_miller, reps),
                                  qs=reps, weights=mult, with_sym=True, with_energies=True)
    star_ibz = ro.value_and_grad(prob_star, rows_closed, _ref.FINE, mesh=four, ibz=True)
    assert abs(star_ibz.value - full_ref.value) < 1e-10 * full_ref.value

    # 4g. Non-closed points automatically fall back to full-BZ cleanly
    rows_open = _ref._general_rows(n_points=16, seed=13)
    fb_ibz = ro.value_and_grad(prob, rows_open, _ref.FINE, mesh=one, ibz=True)
    fb_full = ro.value_and_grad(prob, rows_open, _ref.FINE, mesh=one, ibz=False)
    assert abs(fb_ibz.value - fb_full.value) < 1e-14
    np.testing.assert_allclose(fb_ibz.grad, fb_full.grad, rtol=1e-14, atol=1e-14)


# ── 5. Wave 12 Closure #3: batched _solve_adjoint + transpose-free Grams & _apply_gram_bars ──────────────────────
def test_w12_solve_adjoint_batched_and_transpose_free_grams():
    from centroid import refine_objective as ro
    rng = np.random.default_rng(505)
    m, p = 14, 5
    a_r = rng.standard_normal((m, 30)) + 1j * rng.standard_normal((m, 30))
    a_o = rng.standard_normal((m, 12)) + 1j * rng.standard_normal((m, 12))
    g = a_r @ a_r.conj().T
    gd = a_o @ a_o.conj().T
    bm = rng.standard_normal((m, p)) + 1j * rng.standard_normal((m, p))
    bdm = rng.standard_normal((m, p)) + 1j * rng.standard_normal((m, p))
    wv, wx, ridge = -0.37, -0.61, 1e-9

    cap_v, cap_x, q, qd, bb, bdb = ro._solve_adjoint(
        jnp.asarray(g), jnp.asarray(gd), jnp.asarray(bm), jnp.asarray(bdm), wv, wx, ridge)

    # Naive textbook reference
    lam = ridge * np.trace(g).real / m
    gi = np.linalg.inv(g + lam * np.eye(m))
    a_ref = gi @ bm
    cv_ref = float(np.real(np.trace(bm.conj().T @ a_ref)))
    ga_ref = gd @ a_ref
    cx_ref = float(2 * np.real(np.trace(a_ref.conj().T @ bdm)) - np.real(np.trace(a_ref.conj().T @ ga_ref)))
    z_ref = gi @ (bdm - ga_ref)
    aa_ref = a_ref @ a_ref.conj().T
    za_ref = z_ref @ a_ref.conj().T
    q0_ref = -wv * aa_ref - wx * (za_ref + za_ref.conj().T)
    q_ref = q0_ref + (ridge / m) * np.trace(q0_ref).real * np.eye(m)
    qd_ref = -wx * aa_ref
    bb_ref = 2.0 * (wv * a_ref + wx * z_ref)
    bdb_ref = 2.0 * wx * a_ref

    np.testing.assert_allclose(float(cap_v), cv_ref, rtol=1e-13)
    np.testing.assert_allclose(float(cap_x), cx_ref, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(q), q_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(qd), qd_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(bb), bb_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(bdb), bdb_ref, rtol=1e-12, atol=1e-12)

    # Transpose-free _gram_windows_stack and _apply_gram_bars across all window shapes (including uncovered band 0)
    nb, ns = 9, 2
    x_k = rng.standard_normal((nb, ns, m)) + 1j * rng.standard_normal((nb, ns, m))
    f_ref = np.transpose(x_k, (1, 2, 0)).reshape(ns * m, nb)
    for left, right, n_occ in (((0, 4), (0, 9), 4), ((0, 9), (0, 9), 4), ((0, 4), (0, 4), 4), ((1, 5), (2, 8), 4)):
        plan = ro._window_plan(left, right, n_occ)
        g_stack = np.asarray(ro._gram_windows_stack(jnp.asarray(x_k), plan))
        assert g_stack.shape == (plan.n_u, ns * m, ns * m)
        fl, fr = f_ref[:, left[0]:left[1]], f_ref[:, right[0]:right[1]]
        fo = f_ref[:, right[0]:min(max(n_occ, right[0]), right[1])]
        np.testing.assert_allclose(g_stack[plan.idx_l], fl @ fl.conj().T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(g_stack[plan.idx_r], fr @ fr.conj().T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(g_stack[plan.idx_o], fo @ fo.conj().T, rtol=1e-13, atol=1e-13)

        # Random Hermitian bars
        raw = rng.standard_normal((plan.n_u, ns * m, ns * m)) + 1j * rng.standard_normal((plan.n_u, ns * m, ns * m))
        bars = (0.5 * (raw + np.conj(np.transpose(raw, (0, 2, 1))))).reshape(plan.n_u, ns, m, ns, m)
        got_bx = np.asarray(ro._apply_gram_bars(jnp.asarray(bars), jnp.asarray(x_k), plan))
        # Reference via explicit _flat
        ref_bx = np.zeros_like(x_k)
        for lo, hi, slots in plan.segs:
            tot = sum(bars[s_i] for s_i in slots).reshape(ns * m, ns * m)
            bf = 2.0 * (tot @ f_ref[:, lo:hi])
            ref_bx[lo:hi] += np.transpose(bf.reshape(ns, m, hi - lo), (2, 0, 1))
        np.testing.assert_allclose(got_bx, ref_bx, rtol=1e-13, atol=1e-13)


# ── 6. Wave 11 Fix #4: 1-slot cached device c_psi in value_and_grad & project_probes (< 1e-12 parity) ───────────
def test_w11_fix4_cached_c_psi_and_probe_draw():
    from centroid import refine_objective as ro
    from centroid import refine_probes as rp

    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    probe_miller, _ = _ref.complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(_ref.BOX)).T, _ref.BOX)
    sqrt_v = np.sqrt(np.stack(s.vq)[:, flat])

    reads: list[int] = []
    prob = _make_sym_problem(None, with_sym=True, read_counter=reads)

    # Cold project_probes draws seed=0 -> populates 1-slot _PROBE_C_CACHE & _RESIDENT_K and matches brute (< 1e-12)
    xi0 = rp.draw_probes(sqrt_v, n_random=5, n_det=1, seed=0)
    c0_four = rp.project_probes(prob, s.kpts, probe_miller, xi0, fft_grid=_ref.BOX, mesh=four)
    want0 = _ref.brute_couplings(xi0, probe_miller)
    np.testing.assert_allclose(np.asarray(c0_four), want0, atol=1e-11 * np.abs(want0).max())
    assert len(rp._PROBE_C_CACHE) == 1

    # Warm project_probes with a DIFFERENT seed=1 -> ZERO additional read_psi_G calls!
    reads.clear()
    xi1 = rp.draw_probes(sqrt_v, n_random=5, n_det=1, seed=1)
    c1_four = rp.project_probes(prob, s.kpts, probe_miller, xi1, fft_grid=_ref.BOX, mesh=four)
    want1 = _ref.brute_couplings(xi1, probe_miller)
    np.testing.assert_allclose(np.asarray(c1_four), want1, atol=1e-11 * np.abs(want1).max())
    assert not reads, f"warm project_probes re-read psi from host: {reads}"

    # Full-BZ value_and_grad on 4 devices reuses warm _RESIDENT_K into _RESIDENT -> ZERO host reads!
    prob_c = prob._replace(couplings=c0_four)
    rows, _ = _closed_fine_rows()
    reads.clear()
    v4 = ro.value_and_grad(prob_c, rows, _ref.FINE, mesh=four, shard_mode="q", ibz=False)
    assert not reads, f"full-BZ value_and_grad failed to reuse warm _RESIDENT_K: {reads}"
    assert len(ro._RESIDENT) == 1

    # Warm value_and_grad (even with stream_k=True!) -> ZERO additional read_psi_G calls & exact parity!
    reads.clear()
    v4_stream = ro.value_and_grad(prob_c, rows, _ref.FINE, mesh=four, shard_mode="q", stream_k=True, ibz=False)
    assert not reads, f"warm value_and_grad re-read psi from host: {reads}"
    assert abs(v4_stream.value - v4.value) < 1e-14
    np.testing.assert_allclose(v4_stream.grad, v4.grad, rtol=1e-11, atol=1e-11 * np.abs(v4.grad).max())

    # IBZ value_and_grad populates 1-slot _IBZ_PSI_CACHE, then warm call does ZERO reads and matches full-BZ!
    v4_ibz = ro.value_and_grad(prob_c, rows, _ref.FINE, mesh=four, ibz=True)
    assert len(ro._IBZ_PSI_CACHE) == 1
    assert abs(v4_ibz.value - v4.value) < 1e-11
    np.testing.assert_allclose(v4_ibz.grad, v4.grad, rtol=1e-10, atol=1e-10 * np.abs(v4.grad).max())
    reads.clear()
    v4_ibz2 = ro.value_and_grad(prob_c, rows, _ref.FINE, mesh=four, ibz=True)
    assert not reads, f"warm IBZ value_and_grad re-read psi from host: {reads}"
    np.testing.assert_allclose(v4_ibz2.grad, v4_ibz.grad, rtol=1e-14, atol=1e-14 * np.abs(v4.grad).max())

    # Switching mesh (4-dev -> 1-dev) preserves 1-slot bound AND < 1e-14 multi-device parity!
    v1 = ro.value_and_grad(prob_c, rows, _ref.FINE, mesh=one, shard_mode="q", ibz=False)
    assert len(ro._RESIDENT) == 1
    assert abs(v1.value - v4.value) < 1e-14
    np.testing.assert_allclose(v1.grad, v4.grad, rtol=1e-13, atol=1e-13 * np.abs(v4.grad).max())

    # Calling project_probes on `one` now reuses `_RESIDENT` directly -> ZERO read_psi_G calls!
    reads.clear()
    c0_one = rp.project_probes(prob, s.kpts, probe_miller, xi0, fft_grid=_ref.BOX, mesh=one)
    assert not reads, f"project_probes failed to reuse warm _RESIDENT psi: {reads}"
    assert len(rp._PROBE_C_CACHE) == 1
    np.testing.assert_allclose(np.asarray(c0_one), want0, atol=1e-11 * np.abs(want0).max())


# ── 7. Task 3: Off-box lattice-centroid port across BSE & HTransform ──────────────────────────────────────────────
def test_w12_task3_off_box_lattice_bse_and_galerkin(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from bse.bse_densify import w_tile_centroid_frac
    from bse.vq_interp import read_zeta_fit_provenance
    from file_io.centroids import rows_to_frac, write_centroid_file
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    from file_io.wfn_basis import centroid_table_md5
    from isdf.galerkin import (
        GalerkinBasisMismatch, fit_galerkin_basis, read_galerkin_basis, write_galerkin_basis,
    )
    from lxkit import memory
    from symmetry_maps import SymMaps

    mesh = _mesh((2, 2))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid = (8, 6, 10)
    fine = (483840, 483840, 483840)
    rng = np.random.default_rng(20261205)

    # 7a. bse_densify.w_tile_centroid_frac reads off-box lattice table & authenticates receipt
    off_rows = rng.integers(1, fine[0], size=(12, 3), dtype=np.int64)
    cent_path = str(tmp_path / "centroids_fine.txt")
    write_centroid_file(cent_path, off_rows, fine, grid, header="test off-box fine centroids")
    restart_path = str(tmp_path / "restart.h5")
    with h5py.File(restart_path, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(off_rows, fine, grid)
    wfn_stub = SimpleNamespace(fft_grid=grid)
    got_frac = w_tile_centroid_frac(wfn_stub, cent_path, None, len(off_rows), restart_file=restart_path)
    np.testing.assert_allclose(got_frac, rows_to_frac(off_rows, fine), rtol=0.0, atol=1e-15)

    # Wrong receipt still refuses by GATE w_pair_centroids
    bad_restart = str(tmp_path / "bad_restart.h5")
    with h5py.File(bad_restart, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(off_rows % np.array(grid), grid, grid)
    with pytest.raises(ValueError, match="GATE w_pair_centroids"):
        w_tile_centroid_frac(wfn_stub, cent_path, None, len(off_rows), restart_file=bad_restart)

    # 7b. bse.vq_interp.read_zeta_fit_provenance reads off-box zeta_q.h5 provenance cleanly
    zeta_path = str(tmp_path / "zeta_offbox.h5")
    hdr = IsdfHeader.build(
        r_mu_fft_idx=off_rows, fft_grid=grid, lattice=fine,
        density="charge", vertex_mu_L=len(off_rows),
        fit_provenance='{"charge_zeta_solve": "rank_truncate", "zeta_rcond": "1e-6"}',
    )
    write_isdf_header(zeta_path, hdr, mode="w")
    prov = read_zeta_fit_provenance(zeta_path)
    assert prov is not None and prov["charge_zeta_solve"] == "rank_truncate"

    # 7c. isdf.galerkin.{fit,write,read}_galerkin_basis on off-box lattice (2x2 mesh!)
    import distrib_la
    from distrib_la import nonnegative as _dla_nn
    _orig_plan = distrib_la.plan

    def _cpu_native_plan(op, mesh_arg, **kw):
        be = "off" if op == "eigh" else "native2d"
        return _orig_plan(op, mesh_arg, **dict(kw, backend=be))

    monkeypatch.setattr(distrib_la, "plan", _cpu_native_plan)
    monkeypatch.setattr(_dla_nn, "plan", _cpu_native_plan)

    nk, nb, ns = 2, 4, 1
    miller = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-1, 2), np.arange(-1, 2), indexing="ij"), -1)
    miller = miller.reshape(-1, 3)
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    # Orthonormal plane-wave states at each k so nodal Gram is well-conditioned
    coef = np.zeros((nk, nb, ns, ng), dtype=np.complex128)
    for ik in range(nk):
        raw = rng.standard_normal((ng, nb)) + 1j * rng.standard_normal((ng, nb))
        q_mat, _ = np.linalg.qr(raw)
        coef[ik, :, 0, :] = q_mat.T
    # Choose 16 distinct off-box rows (trivial symmetry -> every row is its own orbit)
    off_nodes = rng.integers(1, fine[0], size=(16, 3), dtype=np.int64)
    box_nodes = np.stack(np.unravel_index(np.arange(16) * 19, grid), axis=-1).astype(np.int64)

    avec = np.diag([6.0, 6.0, 6.0])
    cells_full = np.broadcast_to(cells, (nk, ng)).copy()

    def _sel_rows(arr, k_req):
        if isinstance(k_req, str):
            return arr.copy()
        return arr[np.asarray(k_req, dtype=np.int64)]

    wfn_gal = SimpleNamespace(
        path=None,
        nbands=nb, nkpts=nk, nspinor=ns, ngkmax=ng, nelec=2, fft_grid=grid,
        avec=avec, alat=1.0, kgrid=np.array([2, 1, 1]),
        kpoints=kvec, energies=np.arange(nk * nb, dtype=np.float64).reshape(nk, nb),
        box_index=lambda *, k: _sel_rows(cells_full, k),
        box_index_dev=lambda *, k, mesh=mesh, sharding=None, cache=True: jax.make_array_from_callback(
            _sel_rows(cells_full, k).shape,
            NamedSharding(mesh, sharding if sharding is not None else jax.sharding.PartitionSpec()),
            lambda index, _a=_sel_rows(cells_full, k): _a[index]),
        kvecs=lambda *, k: _sel_rows(kvec, k),
        load=lambda *, bands, k, sharding, **kw: jax.make_array_from_callback(
            (_sel_rows(coef, k).shape[0], bands[1] - bands[0], ns, ng), NamedSharding(mesh, sharding),
            lambda index, _a=_sel_rows(coef, k)[:, bands[0]:bands[1]]: _a[index]),
    )
    sym = SymMaps(SimpleNamespace(
        trs_holds=False, ntran=1, kgrid=np.array([2, 1, 1]), nkpts=nk,
        kpoints=kvec, sym_matrices=np.eye(3, dtype=np.int64)[None], shift=np.zeros(3)))
    meta = SimpleNamespace(
        nspinor=ns, nk_tot=nk, fft_grid=grid, kgrid=(2, 1, 1), sys_dim=3,
        b_id_4_user=nb, memory_per_device_gb=0.1,
    )

    basis_off = fit_galerkin_basis(
        wfn_gal, sym, meta, off_nodes, mesh, (0, nb),
        centroid_lattice=fine, band_chunk_size=4,
    )
    kept_idx = np.asarray(basis_off.node_indices, dtype=np.int64)
    np.testing.assert_allclose(basis_off.basis_at_nodes.node_frac, rows_to_frac(kept_idx, fine), atol=1e-15)
    np.testing.assert_allclose(basis_off.basis_at_nodes.target_frac, rows_to_frac(off_nodes, fine), atol=1e-15)
    assert basis_off.basis_at_nodes.targets_are_nodes == (len(kept_idx) == len(off_nodes))

    # Write & read back round-trip on off-box lattice
    basis_h5 = str(tmp_path / "galerkin_offbox.h5")
    write_galerkin_basis(
        basis_h5, basis_off, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes,
        bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
        centroid_lattice=fine, node_lattice=fine,
    )
    basis_read = read_galerkin_basis(
        basis_h5, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes, node_indices=off_nodes,
        band_range=(0, nb), bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
        centroid_lattice=fine, node_lattice=fine,
    )
    np.testing.assert_allclose(basis_read.basis_at_nodes.node_frac, basis_off.basis_at_nodes.node_frac, atol=1e-15)
    np.testing.assert_allclose(np.asarray(basis_read.ctilde), np.asarray(basis_off.ctilde), atol=1e-14)

    # Reading the off-box basis with a different lattice (e.g. box) MUST raise GalerkinBasisMismatch
    with pytest.raises(GalerkinBasisMismatch):
        read_galerkin_basis(
            basis_h5, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes, node_indices=off_nodes,
            band_range=(0, nb), bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
            centroid_lattice=grid, node_lattice=grid,
        )

    # Mixed case: box nodes on fft_grid, off-box target centroids on FINE
    basis_mixed = fit_galerkin_basis(
        wfn_gal, sym, meta, off_nodes, mesh, (0, nb),
        node_indices=box_nodes, centroid_lattice=fine, node_lattice=grid, band_chunk_size=4,
    )
    assert not basis_mixed.basis_at_nodes.targets_are_nodes
    np.testing.assert_allclose(
        basis_mixed.basis_at_nodes.node_frac,
        rows_to_frac(np.asarray(basis_mixed.node_indices), grid), atol=1e-15)
    np.testing.assert_allclose(basis_mixed.basis_at_nodes.target_frac, rows_to_frac(off_nodes, fine), atol=1e-15)

    # 7d. Verify fh_interp and restart_bundle no longer call refuse_lattice_rows
    root = Path(__file__).resolve().parents[2]
    assert "refuse_lattice_rows" not in (root / "src/bandstructure/fh_interp.py").read_text()
    assert "refuse_lattice_rows" not in (root / "src/file_io/restart_bundle.py").read_text()


# ── 8. Wave 13 Roofline Strike: HLO zero-shuffle invariants, dense gauge path, & exact GN Hessian referee ───────
def test_w13_roofline_hlo_invariants(monkeypatch):
    import re
    from centroid import es_nufft as en
    from centroid import refine_objective as ro

    four = _mesh((2, 2))
    rep = NamedSharding(four, jax.sharding.PartitionSpec())
    probe_miller, xi = _ref.complete_probes()
    c_lo = _ref.brute_couplings(xi, probe_miller)[:, :, :, :4, :]
    rows, _ = _closed_fine_rows()
    prob = _make_sym_problem(c_lo, left=(0, 4), right=(0, 7), n_occ=4, with_sym=True, with_energies=True)
    plan = ro._window_plan(prob.left, prob.right, prob.n_occ)
    g_bounds = ro._g_bounds_from_miller(prob.miller, prob.live)

    # 8a. HLO invariant: es_nufft.pull_bloch_nufft emits ZERO 4D stencil transposes (contract-C-first float64 pullback)
    u_grid = jnp.ones((24, 24, 24, 14), dtype=jnp.complex128)
    pts = jnp.asarray(rows / np.asarray(_ref.FINE, np.float64))
    bar = jnp.ones((14, len(rows)), dtype=jnp.complex128)
    kvec = jnp.array([0.25, 0.25, 0.0])
    hlo_pull = jax.jit(lambda g, k, p, b: en.pull_bloch_nufft(g, k, p, b, x_val=b)).lower(
        u_grid, kvec, pts, bar).compile().as_text()
    assert not re.search(r"c128\[\d+,\d+,\d+,\d+\]\{[^}]*\}\s+transpose\(", hlo_pull), (
        "es_nufft.pull_bloch_nufft must have ZERO 4D stencil HLO transposes!")

    # 8b. HLO invariant: _program_ibz emits ZERO 4D (M, L, ns, P) transposes inside _q_forward / _b_adjoint
    tbl = ro._get_ibz_table(prob, 1e-10)
    psi_ibz, meta_dev = ro._ibz_psi_resident(prob, tbl, four, g_bounds)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob, four)
    c_rot_d = ro._ibz_c_rotated(prob, tbl, c_kf_d, kq_d, four)
    perms = ro._ibz_perms_dev(tbl, rows / np.asarray(_ref.FINE, np.float64), four)
    prog_ibz = ro._program_ibz(four, plan, _ref.RIDGE, g_bounds, False, True, True, True, 7, 1)
    hlo_ibz = prog_ibz.lower(
        ro.device_put_process_local(rows.astype(np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d,
    ).compile().as_text()
    assert not re.search(r"c128\[\d+,\d+,\d+,\d+\]\{[^}]*\}\s+transpose\(", hlo_ibz), (
        "_program_ibz must have ZERO 4D transposes in _q_forward/_b_adjoint!")

    # 8c. _rotate_c_to_ibz_gauge dense fallback matches sparse fast-path (w==1 & w>1) to < 1e-14
    monkeypatch.setattr(ro, "_pack_u_blocks_sparse", lambda *a, **kw: None)
    c_rot_dense = ro._rotate_c_to_ibz_gauge(c_kf_d, kq_d, tbl, prob.left, prob.right, four)
    np.testing.assert_allclose(np.asarray(c_rot_dense), np.asarray(c_rot_d), rtol=1e-14, atol=1e-14)
    monkeypatch.undo()


# ==========================================================================
# Source: tests/test_w12_multigpu_oom.py
# ==========================================================================
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P


ROOT = Path(__file__).resolve().parents[2]


def _make_2x2_mesh(*, explicit: bool = False) -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    arr = np.array(devs[:4]).reshape(2, 2)
    if explicit:
        return Mesh(arr, ("x", "y"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    return Mesh(arr, ("x", "y"))


# ---------------------------------------------------------------------------
# 1. PR #30 active_gemm C_in != C_out ABI & cusolvermp cap-agreement cache
# ---------------------------------------------------------------------------

def test_pr30_active_gemm_abi_and_dmma_lds128():
    """Verify active_gemm_device_ffi.cc and active_gemm_kernel.h agree 100% on PR #30 16-arg ABI."""
    hdr = (ROOT / "src/ffi/cpp/active_gemm/active_gemm_kernel.h").read_text()
    ffi = (ROOT / "src/ffi/cpp/active_gemm/active_gemm_device_ffi.cc").read_text()

    # PR #30 unaliased C_in vs C_out: every kernel family takes (..., const T* C_in, T* C, ...)
    for fn_name in ("lrx_active_gemm", "lrx_active_gemm_mfma", "lrx_active_gemm_dmma"):
        m = re.search(rf"void\s+{fn_name}\s*\((.*?)\)", hdr, re.S)
        assert m is not None, f"missing {fn_name} in active_gemm_kernel.h"
        params = [p.strip() for p in m.group(1).split(",") if p.strip()]
        assert len(params) == 16, f"{fn_name}: expected 16 PR #30 args, got {len(params)}: {params}"
        assert "C_in" in params[6] and "const" in params[6], f"{fn_name} arg 6 must be const C_in"
        assert params[7].endswith("C") and "const" not in params[7], f"{fn_name} arg 7 must be mutable C"

    # Entry macro forwards all 16 args in matching order
    macro = re.search(r"#define\s+LRX_ACTIVE_GEMM_ENTRY_LB\((.*?)\).*?BODY\((.*?)\)", hdr, re.S)
    assert macro is not None
    fwd_args = [a.strip() for a in macro.group(2).split(",") if a.strip()]
    assert len(fwd_args) == 16, f"LRX_ACTIVE_GEMM_ENTRY_LB forwards {len(fwd_args)} args, want 16"
    assert fwd_args[6] == "C_in" and fwd_args[7] == "C"

    # FFI handler binds C_in as a separate Arg and forwards exact 16-arg launch tuple (&C_in, &C, ..., &read_c)
    args_m = re.search(r"void\*\s+args\[\]\s*=\s*\{(.*?)\};", ffi, re.S)
    assert args_m is not None
    launch_args = [a.strip() for a in args_m.group(1).split(",") if a.strip()]
    assert len(launch_args) == 16, f"launch args[] has {len(launch_args)} entries, want 16"
    assert launch_args[6] == "&C_in" and launch_args[7] == "&C" and launch_args[15] == "&read_c"
    assert "const void* C_in = c_in ? c_in->untyped_data() : C;" in ffi
    assert "int read_c = (c_in && (beta_re != 0.0 || beta_im != 0.0)) ? 1 : 0;" in ffi
    assert "-DLRX_DMMA_STAGES=" in ffi

    # Wave 12 DMMA improvements: non-volatile register-only lrx_dmma + LDS.128 (double2) on As and Bs
    dmma_fn = re.search(r"void\s+lrx_dmma\s*\([^\n]*\)\s*\{(.*?)\n\}", hdr, re.S)
    assert dmma_fn is not None
    assert "asm(" in dmma_fn.group(1) and "asm volatile" not in dmma_fn.group(1)
    k4_block = hdr[hdr.index("lrx_dmma_k4_aos"):hdr.index("lrx_dmma_k4_aos") + 2500]
    assert k4_block.count("reinterpret_cast<const double2*>") >= 2


def test_cusolvermp_batched_solve_lu_caches_cap_agreement():
    """Verify BatchedSolveLuImpl/Getrs/Potrs agree cap collectively via mp_plan_cache.h."""
    src = (ROOT / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc").read_text()
    hdr = (ROOT / "src/ffi/cpp/cusolvermp/mp_plan_cache.h").read_text()
    assert "uint64_t agreed_cap_epoch = 0;" in src
    assert "uint64_t agreed_cap = 0;" in src
    assert "rhs_chunk_cap_and_epoch(n, nrhs, &cap, &cap_epoch);" in hdr
    assert "agree_rhs_cap(" in hdr and "agree_rhs_cap(" in src
    assert "agreed_cap_epoch == cap_epoch" in hdr
    assert "agreed_cap = cap;" in hdr
    assert "agreed_cap_epoch = cap_epoch;" in hdr
    assert 'extern "C" int lrx_lu_getrs_room(' in src
    assert "++lu::room_epoch;" in src


# ---------------------------------------------------------------------------
# 2. Native hardware collectives (0 transient bytes, no all-to-all emulation)
# ---------------------------------------------------------------------------

def test_lxkit_ordered_psum_zero_dummy_allreduce_and_64mib_default():
    """ordered_psum uses native all-reduce with 0 transient bytes and <=1e-12 parity on 4 devices."""
    from lxkit.collectives import DEFAULT_SLAB_BYTES, ordered_psum, ordered_transient_bytes

    assert DEFAULT_SLAB_BYTES == 64 << 20
    assert ordered_transient_bytes() == 0

    mesh = _make_2x2_mesh(explicit=True)
    mesh_1x4 = Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ("x", "y"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    rng = np.random.default_rng(123)

    raw_c = rng.standard_normal((2, 2, 53)) + 1j * rng.standard_normal((2, 2, 53))
    arr_c = jax.device_put(raw_c, NamedSharding(mesh, P("x", "y")))
    raw_1x4 = raw_c.reshape(1, 4, 53)
    arr_1x4 = jax.device_put(raw_1x4, NamedSharding(mesh_1x4, P("x", "y")))

    @jax.jit
    def full_sum(a):
        return jax.shard_map(
            lambda x: ordered_psum(x, ("x", "y"), slab_bytes=128),
            mesh=mesh, in_specs=P("x", "y"), out_specs=P(), check_vma=True,
        )(a)

    @jax.jit
    def partial_sum(a):
        return jax.shard_map(
            lambda x: ordered_psum(x, "y", slab_bytes=128),
            mesh=mesh_1x4, in_specs=P("x", "y"), out_specs=P("x"), check_vma=True,
        )(a)

    hlo_full = full_sum.lower(arr_c).as_text("hlo")
    hlo_part = partial_sum.lower(arr_1x4).as_text("hlo")
    assert "all-to-all(" not in hlo_full and "all-to-all(" not in hlo_part
    assert "all-reduce(" in hlo_full and "all-reduce(" in hlo_part

    got_full = np.asarray(full_sum(arr_c))[0, 0]
    want_full = raw_c.reshape(4, 53).sum(axis=0)
    assert np.allclose(got_full, want_full, rtol=1e-12, atol=1e-12)

    got_part = np.asarray(partial_sum(arr_1x4))[0, 0]
    want_part = raw_1x4[0].sum(axis=0)
    assert np.allclose(got_part, want_part, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Task 2.2: zeta_mubatch x-local orbit batches & zero-'x'-all_to_all gather
# ---------------------------------------------------------------------------

def test_zeta_mubatch_x_local_eliminates_x_all_to_all_exact_parity():
    """x-local orbit assignment eliminates 2x 'x' all-to-all in _face_slots_to_packed bit-for-bit."""
    from isdf.zeta_mubatch import (
        ZStore,
        _face_slots_to_packed,
        _is_x_local_pfs,
        best_owner_orbit_batches,
        owner_orbit_batches,
    )
    from runtime.padding import padded_axis

    mesh = _make_2x2_mesh(explicit=False)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    P_ = px * py

    # Build a 2x2 x-shard-contained orbit layout with unequal orbit sizes and per-x-shard pads.
    mu_x = 16
    mu_pad = px * mu_x
    perm = np.broadcast_to(np.arange(mu_pad), (3, mu_pad)).copy()
    active = np.zeros(mu_pad, dtype=bool)
    # x-shard 0 orbits: sizes (4, 3, 2, 1, 2) = 12 active, 4 pads
    # x-shard 1 orbits: sizes (6, 3, 2, 2) = 13 active, 3 pads
    shard_orbits = [(4, 3, 2, 1, 2), (6, 3, 2, 2)]
    for rx, sizes in enumerate(shard_orbits):
        cur = rx * mu_x
        for sz in sizes:
            grp = np.arange(cur, cur + sz)
            active[grp] = True
            perm[1, grp] = np.roll(grp, 1)
            perm[2, grp] = np.roll(grp, -1)
            cur += sz

    plan = SimpleNamespace(
        mesh_xy=mesh,
        n_centroid_packed=mu_pad,
        sym_idx=np.array([0, 1, 2]),
        sym_perm=perm,
        L_table=np.arange(9 * mu_pad).reshape(3, mu_pad, 3),
        layout=SimpleNamespace(axis=SimpleNamespace(active_mask=active)),
    )

    # Verify best_owner_orbit_batches matches exhaustive search over c_target and keeps x-locality.
    for cap in (6, 9, 13):
        best = None
        for c in range(cap, 0, -1):
            cand = owner_orbit_batches(plan, mu_pad, P_, c_target=c)
            if best is not None and cand.c > cap:
                continue
            cost = cand.n_batch * (cand.c + 1)
            if best is None or cost < best[0]:
                best = (cost, cand)
        got = best_owner_orbit_batches(plan, mu_pad, P_, c_max=cap)
        exp = best[1]
        assert (got.c, got.n_batch) == (exp.c, exp.n_batch)
        assert got.mu.tobytes() == exp.mu.tobytes()
        assert got.slot_of_packed.tobytes() == exp.slot_of_packed.tobytes()
        # Every active centroid in x-shard rx must be owned by a rank in row rx.
        for mu_i in np.flatnonzero(active):
            slot = int(got.slot_of_packed[mu_i])
            owner = (slot // got.c) % P_
            assert owner // py == int(mu_i) // mu_x

    # End-to-end host ZStore face-layout read parity vs general 2x 'x' all_to_all.
    mb = best_owner_orbit_batches(plan, mu_pad, P_, c_max=7)
    Q, g_tile, n_Gt = 3, 8, 2
    q_ax = padded_axis(Q, P_, name="q")
    g_ax = padded_axis(n_Gt * g_tile, g_tile, name="g")
    store = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=mu_pad, g_axis=g_ax, b=mb.b,
        placement="host", packed_from_slot=mb.slot_of_packed, n_batch=mb.n_batch,
    )
    store._read_layout = "face"
    slots = mb.n_batch * mb.b
    assert _is_x_local_pfs(store._face_host_pfs, px, slots)

    rng = np.random.default_rng(77)
    # Write synthetic batches with distinct values per (q, mu, g).
    ref_full = np.zeros((Q, mu_pad, n_Gt * g_tile), dtype=np.complex128)
    for beta in range(mb.n_batch):
        batch_data = rng.standard_normal((Q, mb.b, n_Gt * g_tile)) + 1j * rng.standard_normal((Q, mb.b, n_Gt * g_tile))
        for j, mu_i in enumerate(mb.mu[beta]):
            if mu_i >= 0:
                ref_full[:, int(mu_i), :] = batch_data[:, j, :]
        rows_dev = jax.device_put(batch_data, NamedSharding(mesh, P(None, ("x", "y"), None)))
        store.write_batch(beta, rows_dev)

    # Check HLO of x_local=True has ZERO all-to-all vs x_local=False having 2 all-to-alls.
    face_in = jax.ShapeDtypeStruct((Q, slots, g_tile), jnp.complex128, sharding=NamedSharding(mesh, P(None, "x", "y")))
    pfs_in = jax.ShapeDtypeStruct((mu_pad,), jnp.int32, sharding=NamedSharding(mesh, P()))
    hlo_local = _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, x_local=True).lower(face_in, pfs_in).as_text("hlo")
    hlo_a2a = _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, x_local=False).lower(face_in, pfs_in).as_text("hlo")
    assert "all-to-all(" not in hlo_local
    assert hlo_a2a.count("all-to-all(") >= 2

    # Check numerical parity of ZStore.read_tile (x_local=True) against exact reference.
    for t in range(n_Gt):
        got_t = np.asarray(store.read_tile(t))
        want_t = ref_full[:, :, t * g_tile:(t + 1) * g_tile]
        assert got_t.tobytes() == want_t.tobytes()
    store.close()


# ---------------------------------------------------------------------------
# 4. Task 2.3: 2D SUMMA latency-hiding scheduler option on CUDA
# ---------------------------------------------------------------------------

def test_panel_matmul_enables_latency_hiding_scheduler_on_cuda(monkeypatch):
    """_interleaved_kernel enables xla_gpu_enable_latency_hiding_scheduler on multi-panel CUDA only."""
    import distrib_la._panel_matmul as pm

    mesh = _make_2x2_mesh(explicit=False)
    captured = []
    real_jit = pm.jax.jit

    def spy_jit(fn, *args, **kwargs):
        captured.append(kwargs.get("compiler_options"))
        return real_jit(fn, *args, **{k: v for k, v in kwargs.items() if k != "compiler_options"})

    monkeypatch.setattr(pm.jax, "jit", spy_jit)

    # CUDA + p>1 + n_panel>1 -> enables latency hiding scheduler by default
    pm._interleaved_kernel.cache_clear()
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
    pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4)
    assert captured[-1] == {"xla_gpu_enable_latency_hiding_scheduler": True}

    # Explicit compiler_options overrides default (passed as hashable tuple of pairs)
    pm._interleaved_kernel.cache_clear()
    pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4, compiler_options=())
    assert captured[-1] == {}

    # ROCm and CPU leave compiler_options None (no RCCL async-collective deadlock)
    for plat in ("ROCM", "CPU"):
        pm._interleaved_kernel.cache_clear()
        monkeypatch.setattr(pm, "mesh_platform", lambda _m, _p=plat: _p)
        pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4)
        assert captured[-1] is None
    pm._interleaved_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 5. Task 3.1 + 148-atom live regression fix: gflat_memory_model
# ---------------------------------------------------------------------------

def test_gflat_band_chunk_cap_and_148atom_gtile_recovery():
    """Verify ISDF Fix I1 band_chunk cap at N=9,092 and 148-atom P=16 g_tile recovery."""
    from gw.gflat_memory_model import plan_zeta_route_g, route_g_load_band_chunk
    from runtime.tiles import TILE_BYTES

    # Small deck keeps band_chunk == nb (zero-copy single-chunk path).
    assert route_g_load_band_chunk(n_p=8, nb=128, ns=2, psi_ngkmax=4000, n_ranks=16) == 128

    # 9,092-band 148-atom deck caps band_chunk so chunk + g_chunk <= TILE_BYTES (and <= 2*TILE_BYTES).
    bc_9k = route_g_load_band_chunk(n_p=1, nb=9092, ns=2, psi_ngkmax=250_000, n_ranks=16)
    assert 512 <= bc_9k <= 1200
    assert bc_9k % 16 == 0
    staging_bytes = 2 * 1 * bc_9k * 2 * (250_000 / 16) * 16
    assert staging_bytes <= 2 * TILE_BYTES

    # 148-atom SOC P=16 live regression check: g_tile must stay >= 3000 (not crushed to 544 / 131 tiles!).
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    meta148 = SimpleNamespace(nk_tot=12, nspinor=2, n_rmu=20016, n_rmu_padded=20016, fft_grid=(64, 64, 144))
    plan148 = plan_zeta_route_g(
        meta=meta148, mesh_xy=mesh16, n_q_selected=7, ngkmax=70960,
        psi_ngkmax=120_000, fit_nb=600, n_col=2800, n_s=90,
        n_parent=7, orbit_width=6, factor_on_face=True, budget_gb=36.0,
    )
    assert plan148.g_tile >= 3000, f"g_tile regressed to {plan148.g_tile}"
    assert -(-70960 // plan148.g_tile) <= 24
    assert plan148.band_chunk < 600 and plan148.band_chunk % 16 == 0


# ---------------------------------------------------------------------------
# 6. Task 3.2: ISDF Fix I2 _SpilledParentPsiG trigger/roundtrip + ZStore host RAM guard
# ---------------------------------------------------------------------------

def test_isdf_fix_i2_parent_psi_spill_and_zstore_host_ram_guard():
    """Verify spill trigger at N=9,092 P=16, bit-exact spill/restore, and 0.8*MemAvailable guard."""
    from common.psi_G_store import ParentPsiG
    from gw.gw_init import (
        check_zstore_host_ram,
        should_spill_parent_psi_during_cct,
        spill_parent_psi_g,
    )

    # N=9,092, P=16, 40 GB budget: psi_G=18 GB + CCT/factor=12 GB + faces=4 GB = 34 GB > 30 GB (0.75*40)
    assert should_spill_parent_psi_during_cct(18e9, 12e9, 4e9, 40e9) is True
    # Small deck well under 75% does NOT spill
    assert should_spill_parent_psi_during_cct(1e9, 2e9, 0.5e9, 40e9) is False

    # Spill/restore bit-exact round trip on 4-device mesh:
    # on CPU backend HostSpill is a zero-copy pass-through; on accelerators it deletes psi_dev.
    from common import collectives as _coll
    mesh = _make_2x2_mesh(explicit=False)
    rng = np.random.default_rng(99)
    raw = rng.standard_normal((2, 8, 2, 16)) + 1j * rng.standard_normal((2, 8, 2, 16))
    psi_dev = jax.device_put(raw, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    parent = ParentPsiG(psi_dev, None, np.zeros((2, 16), np.int32), np.zeros((2, 3)), (0, 8), None)

    spilled_cpu = spill_parent_psi_g(parent)
    assert not psi_dev.is_deleted()
    restored_cpu = spilled_cpu.restore()
    assert np.asarray(restored_cpu.psi_G).tobytes() == raw.tobytes()
    assert restored_cpu.band_range == (0, 8)

    orig_is_cpu = _coll._is_cpu_array
    try:
        _coll._is_cpu_array = lambda _a: False
        psi_dev_gpu = jax.device_put(raw, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
        parent_gpu = ParentPsiG(psi_dev_gpu, None, np.zeros((2, 16), np.int32), np.zeros((2, 3)), (0, 8), None)
        spilled = spill_parent_psi_g(parent_gpu)
        assert psi_dev_gpu.is_deleted()
        restored = spilled.restore()
        assert np.asarray(restored.psi_G).tobytes() == raw.tobytes()
        assert restored.band_range == (0, 8)
    finally:
        _coll._is_cpu_array = orig_is_cpu

    # Host RAM guard at 0.8 * MemAvailable
    warn_hi, msg_hi = check_zstore_host_ram(45e9, avail_bytes_per_rank=50e9)
    assert warn_hi is True and msg_hi is not None and "0.8" in msg_hi or "80%" in msg_hi
    warn_lo, msg_lo = check_zstore_host_ram(30e9, avail_bytes_per_rank=50e9)
    assert warn_lo is False and msg_lo is None


# ---------------------------------------------------------------------------
# 7. Task 3.3: Dipole Fix D2 IBZ-k streaming parity + CLI flags
# ---------------------------------------------------------------------------

def test_dipole_fix_d2_streaming_parity_and_flags(tmp_path, monkeypatch):
    """Verify IBZ-k streamed dipole.h5 matches monolithic write (<1e-13) and CLI caps work."""
    import runtime
    mesh = _make_2x2_mesh(explicit=False)
    monkeypatch.setattr(
        runtime, "initialize_communicator_stack",
        lambda *a, **kw: SimpleNamespace(mesh=mesh),
    )
    from file_io.dipole import DipoleSlabWriter, write_dipole
    from psp.get_dipole_mtxels import (
        _contiguous_k_runs,
        _parallel_transport_outer_bands,
        dipole_ibz_k_tile,
        parse_args,
        should_stream_dipole_k,
        unfold_ibz_k_slice_polar_matrix,
    )
    from symmetry_maps import unfold_file_wedge_polar_matrix

    # Trigger and peak bound at N=9,092, P=16, ngk=250k, nk_ibz=8, nk_full=64, budget=40 GB
    assert should_stream_dipole_k(8, 64, 9092, 2, 250_000, 16, 40e9) is True
    tile_9k = dipole_ibz_k_tile(8, 9092, 2, 250_000, 16, 40e9, max_star_size=8)
    assert tile_9k == 1
    peak_9k = (9092 * 2 * 250_000 * 16 + (1 + 8) * 3 * 9092 * 9092 * 16) / 16
    assert peak_9k <= 16 * (1 << 30)
    # Small deck does NOT trigger streaming
    assert should_stream_dipole_k(4, 16, 64, 2, 2000, 4, 40e9) is False

    # Synthetic symmetry-reduced k-grid with 3 IBZ k-points, non-contiguous stars, and TRS ops.
    nk_red, nk_tot, nb = 3, 7, 6
    # Full-BZ stars deliberately interleaved: IBZ 0 -> [0, 3], IBZ 1 -> [1, 4, 6], IBZ 2 -> [2, 5]
    irr_idx_k = np.array([0, 1, 2, 0, 1, 2, 1], dtype=np.int32)
    # n_sym_spatial = 2 (ops 0,1 unitary; ops 2,3 antiunitary TRS)
    sym_idx_k = np.array([0, 0, 1, 2, 1, 3, 2], dtype=np.int32)
    rot_table = np.array([
        np.eye(3),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        -np.eye(3),
        np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    ], dtype=np.float64)
    sym = SimpleNamespace(
        nk_red=nk_red,
        nk_tot=nk_tot,
        irr_idx_k=irr_idx_k,
        sym_idx_k=sym_idx_k,
        sym_mats_k=np.zeros((4, 3, 3), dtype=np.float64),
        cartesian_action=lambda rows, axial=False, time_odd=True: rot_table[np.asarray(rows, dtype=np.int64)],
    )

    rng = np.random.default_rng(202612)
    # Padded band extent (8 >= nb=6) sharded P(None, None, 'x', 'y')
    nb_pad = 8
    raw_ibz = rng.standard_normal((nk_red, 3, nb_pad, nb_pad)) + 1j * rng.standard_normal((nk_red, 3, nb_pad, nb_pad))
    raw_ibz_dev = jax.device_put(raw_ibz, NamedSharding(mesh, P(None, None, "x", "y")))

    energies = rng.standard_normal((nk_tot, nb))
    attrs = {"nbands": nb, "nk": nk_tot, "skip_vnl": False, "note": "test"}

    # Monolithic reference write
    ref_h5 = tmp_path / "dipole_ref.h5"
    vel_ref = unfold_file_wedge_polar_matrix(sym, raw_ibz_dev)
    write_dipole(ref_h5, vel_ref, energies, mesh=mesh, attrs=attrs)

    # Streamed IBZ k-tile (tile=1) write
    stream_h5 = tmp_path / "dipole_stream.h5"
    with DipoleSlabWriter(stream_h5, nk=nk_tot, nb=nb, mesh=mesh) as writer:
        for k0 in range(nk_red):
            full_rows, unfolded = unfold_ibz_k_slice_polar_matrix(sym, raw_ibz_dev[k0:k0 + 1], [k0])
            for s0, s1, dst_k0 in _contiguous_k_runs(full_rows):
                writer.write_k_slab(unfolded[s0:s1], k_offset=dst_k0, sync=True)
        writer.finalize(energies, attrs=attrs)

    with h5py.File(ref_h5, "r") as f_ref, h5py.File(stream_h5, "r") as f_st:
        diff = np.max(np.abs(f_ref["dipole_cart"][:] - f_st["dipole_cart"][:]))
        assert diff < 1e-13, f"streamed dipole_cart diff={diff}"
        np.testing.assert_array_equal(f_ref["band_energies"][:], f_st["band_energies"][:])
        assert dict(f_ref.attrs) == dict(f_st.attrs)

    # Optional --dipole-band-rows writes leading rows matching full matrix
    rows_h5 = tmp_path / "dipole_rows.h5"
    write_dipole(rows_h5, vel_ref, energies, mesh=mesh, attrs=attrs, nb_rows=3)
    with h5py.File(ref_h5, "r") as f_ref, h5py.File(rows_h5, "r") as f_row:
        assert f_row["dipole_cart"].shape == (3, nk_tot, 3, nb)
        assert int(f_row.attrs["dipole_band_rows"]) == 3
        np.testing.assert_allclose(f_row["dipole_cart"][:], f_ref["dipole_cart"][:, :, :3, :], atol=1e-15)

    # CLI flags: --dipole-band-rows and protected-band --parallel-transport-bands
    parser, args = parse_args([
        "-i", "dummy.in", "--dipole-band-rows", "128",
        "--parallel-transport-out", str(tmp_path / "pt.h5"),
        "--parallel-transport-bands", "256",
    ])
    assert args.dipole_band_rows == 128
    wfn_stub = SimpleNamespace(nbands=9092, kgrid=np.array([4, 4, 4]))
    nb_eff, head_nb = _parallel_transport_outer_bands(args, wfn_stub, 9092, parser)
    assert (nb_eff, head_nb) == (9092, 9092)
    assert args.parallel_transport_sweep_bands == 256
    assert args.parallel_transport_head_bands == 256


# ---------------------------------------------------------------------------
# 8. Task 3.4: na_sc sharded sigma_xc_qsgw_kij_ev collective SlabIO write
# ---------------------------------------------------------------------------

def test_na_sc_write_qsgw_sigma_cube_sharded_slabio(tmp_path):
    """write_qsgw_sigma_cube writes P(None,'x','y')-sharded sigma_xc_qsgw_kij_ev via SlabIO."""
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
    )
    from file_io.sigma_output import append_qsgw_datasets_h5
    from gw.qsgw_utils import RYD_TO_EV, write_qsgw_sigma_cube

    mesh = _make_2x2_mesh(explicit=False)
    nk_full, nk_irr, nb, nb_pad = 4, 2, 6, 8
    irr_idx = np.array([0, 1, 0, 1], dtype=np.int32)
    sym_idx = np.array([0, 0, 1, 2], dtype=np.int32)  # n_sym_spatial=2: k=2 unitary, k=3 TRS

    rng = np.random.default_rng(31415)
    base_irr = rng.standard_normal((nk_irr, nb, nb)) + 1j * rng.standard_normal((nk_irr, nb, nb))
    # Build star-consistent full-BZ cube (k=0,2 share star 0; k=1,3 share star 1 with TRS conj)
    full_ry = np.zeros((nk_full, nb, nb), dtype=np.complex128)
    full_ry[0] = base_irr[0]
    full_ry[2] = base_irr[0]
    full_ry[1] = base_irr[1]
    full_ry[3] = np.conj(base_irr[1])

    padded_ry = np.zeros((nk_full, nb_pad, nb_pad), dtype=np.complex128)
    padded_ry[:, :nb, :nb] = full_ry
    sharded_ry = jax.device_put(padded_ry, NamedSharding(mesh, P(None, "x", "y")))

    def _seed_sigma_h5(path: Path):
        with h5py.File(path, "w") as h5:
            ds = h5.create_dataset("sigma_sx_kij_ev", data=np.zeros((nk_irr, nb, nb), dtype=np.complex128))
            ds.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
            ds.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
            ds.attrs[N_SYM_SPATIAL_ATTR] = 2
            h5.create_dataset(IRR_IDX_DATASET, data=irr_idx)
            h5.create_dataset(SYM_IDX_DATASET, data=sym_idx)

    ref_path = tmp_path / "sigma_ref.h5"
    sh_path = tmp_path / "sigma_sharded.h5"
    _seed_sigma_h5(ref_path)
    _seed_sigma_h5(sh_path)

    append_qsgw_datasets_h5(ref_path, {"sigma_xc_qsgw_kij_ev": RYD_TO_EV * full_ry})
    cfg = SimpleNamespace(write_qsgw_datasets=True)
    wrote = write_qsgw_sigma_cube(str(sh_path), sharded_ry, config=cfg, print_fn=None)
    assert wrote is True

    with h5py.File(ref_path, "r") as f_ref, h5py.File(sh_path, "r") as f_sh:
        assert "sigma_xc_qsgw_kij_ev" in f_sh
        assert f_sh["sigma_xc_qsgw_kij_ev"].shape == (nk_irr, nb, nb)
        np.testing.assert_allclose(
            f_sh["sigma_xc_qsgw_kij_ev"][:], f_ref["sigma_xc_qsgw_kij_ev"][:], atol=1e-13
        )
        assert f_sh["sigma_xc_qsgw_kij_ev"].attrs[K_STORAGE_ATTR] == K_STORAGE_IBZ
