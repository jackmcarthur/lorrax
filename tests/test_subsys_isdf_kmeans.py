"""Consolidated ISDF zeta_mubatch, CholQR2/subspace SVD, symmetry_maps, kmeans & sketch_select suite.

Absorbs ``test_w6_zeta_and_cholqr``, ``test_w10_sym_kmeans``, and the kmeans/sketch
regression tests from ``test_w8_exb_htrans_prep`` (100% behavioral/parity coverage).
"""
from __future__ import annotations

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
    assert td._SUBSPACE_EIGH_MIN_N >= 4096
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
    low_lead = td._leading_subspace_batch_kernel(mesh2x2, n, width, width + 32, float(n * np.finfo(np.float64).eps), 1e-6).lower(a3_dev, real_s)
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

    lbl_r, d2_r, tm = km.assign_labels_orbit_chunked(positions, reps, metric, 6, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)
    lbl_g, d2_g = km._assign_labels_orbit_nearest(positions, reps, metric, 6, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)
    np.testing.assert_array_equal(np.asarray(lbl_g), np.asarray(lbl_r))
    np.testing.assert_allclose(np.asarray(d2_g), np.asarray(d2_r), rtol=1e-14, atol=1e-14)
    p_ref = km._orbit_local_update_packed(positions, reps, rho, lbl_r, tm, 6, metric, offsets, R, Rinv, tau)
    p_got = km._orbit_local_update_packed_fused(positions, reps, rho, lbl_g, d2_g, 6, metric, offsets, R, Rinv, tau)
    np.testing.assert_allclose(np.asarray(p_got), np.asarray(p_ref), rtol=1e-13, atol=1e-13)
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
    from tests.test_centroid_sketch_select_cpu import _numpy_group_order, _orbits, _select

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
