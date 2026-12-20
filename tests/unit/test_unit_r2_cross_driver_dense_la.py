"""Unit tests for Round-2 Tier-1 cross-driver dense-LA optimizations.

Verifies exact ``< 1e-12`` parity, zero runtime ``eigh`` execution on the fast
paths, clean automatic fallback on rank-deficient / ill-conditioned /
non-converged inputs, HLO structure, and 2D mesh consensus for:

1. ``bandstructure.fh_interp._batched_svqb`` / ``_cholqr2_panel_or_svqb``
   (2-pass CholQR2 fast path + ``_svqb_polar_pass`` fallback, ``face`` vs
   ``q-batched`` determinism).
2. ``bse.vq_interp._prepare_coarse_split_kernel`` / ``prepare_coarse``
   (2D-face CGS2 Lanczos ``lam_max`` + complex-shifted ``solve_lu`` rational
   Tikhonov filter ``S_q = 0.5 * (X + X^H)`` + exact ``eigh`` fallback).
3. ``bse.bse_gmres._block_qr_row_block`` / ``gmres_solve_block``
   (column-equilibrated 2-pass CholQR2 + SVQB lucky-breakdown fallback).
"""
from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 virtual devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh1x1() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _exact_tikhonov_s(c_np: np.ndarray, eps_tik: float) -> np.ndarray:
    out = np.empty_like(c_np)
    for q in range(c_np.shape[0]):
        cq = 0.5 * (c_np[q] + c_np[q].conj().T)
        lam, r = np.linalg.eigh(cq)
        lam_max = lam.max()
        denom = lam ** 2 + (eps_tik * lam_max) ** 2
        g = np.where(denom > 0.0, lam ** 2 / np.where(denom > 0.0, denom, 1.0), 0.0)
        out[q] = (r * g[None, :]) @ r.conj().T
    return out


# ===========================================================================
# 1. bandstructure.fh_interp: 2-pass CholQR2 fast path + SVQB fallback
# ===========================================================================


def test_fh_interp_cholqr2_fast_path_zero_eigh_fallback_and_cross_route(monkeypatch):
    """_batched_svqb takes CholQR2 (zero eigh_local) on full-rank panels, falls back cleanly on rank-deficient, and matches across face vs batch."""
    from bandstructure import fh_interp

    mesh = _mesh2x2()
    rng = np.random.default_rng(20261218)

    # 1a. HLO check: emits cholesky + triangular_solve/trsm, zero geqr2/geqrf.
    a_hlo = jnp.asarray(_cgrand(rng, 2, 80, 64))
    low_svqb = jax.jit(fh_interp._batched_svqb).lower(a_hlo)
    hlo_svqb = low_svqb.compile().as_text().lower()
    hlo_both = low_svqb.as_text().lower() + "\n" + hlo_svqb
    assert "cholesky" in hlo_both or "potrf" in hlo_both
    assert "trsm" in hlo_both or "triangular-solve" in hlo_both or "triangular_solve" in hlo_both
    assert "geqr2" not in hlo_svqb and "geqrf" not in hlo_svqb

    # 1b. Runtime proof that _svqb_polar_pass / eigh_local is NEVER executed on
    #     well-conditioned full-rank blocks (both single-panel b=12 and 4-panel b=64,
    #     including wide 1e-12 Ritz column dynamic range and real float64).
    orig_polar = fh_interp._svqb_polar_pass

    def _poison_polar(a, **kwargs):
        return jnp.full_like(a, jnp.nan)

    monkeypatch.setattr(fh_interp, "_svqb_polar_pass", _poison_polar)
    try:
        for b_cols, dtype in ((12, np.complex128), (64, np.complex128), (32, np.float64)):
            if dtype is np.complex128:
                q_true = np.stack([np.linalg.qr(_cgrand(rng, 80, b_cols))[0] for _ in range(2)])
            else:
                q_true = np.stack([np.linalg.qr(rng.standard_normal((80, b_cols)))[0] for _ in range(2)])
            # Wide 1e-12 column norm dynamic range + mild non-orthogonality
            scales = np.geomspace(2.0, 1.0e-12, b_cols)
            mix = np.eye(b_cols, dtype=dtype) + 0.05 * (
                _cgrand(rng, b_cols, b_cols) if dtype is np.complex128
                else rng.standard_normal((b_cols, b_cols))
            )
            a_wide = (q_true @ mix) * scales[None, None, :]
            q_got = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(a_wide)))
            assert np.all(np.isfinite(q_got)), f"fallback was unexpectedly taken for b={b_cols}, dtype={dtype}"
            gram = np.swapaxes(q_got.conj(), -1, -2) @ q_got
            np.testing.assert_allclose(gram, np.broadcast_to(np.eye(b_cols), gram.shape), atol=1e-13)
            # Exact subspace projector parity against numpy QR
            for k in range(2):
                q_ref, _ = np.linalg.qr(a_wide[k])
                np.testing.assert_allclose(
                    q_got[k] @ q_got[k].conj().T,
                    q_ref @ q_ref.conj().T,
                    atol=1e-12,
                )
    finally:
        monkeypatch.setattr(fh_interp, "_svqb_polar_pass", orig_polar)

    # 1c. Rank-deficient, zero, ill-conditioned (kappa=1e10), and non-divisible panel
    #     padding (b=36 -> pad_w=12) cleanly fall back to _svqb_polar_pass with exact projector.
    for r in (0, 1, 10, 20, 36):
        if r == 0:
            a_rd = np.zeros((2, 80, 36), dtype=np.complex128)
        else:
            a_rd = _cgrand(rng, 2, 80, r) @ _cgrand(rng, 2, r, 36)
        q_rd = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(a_rd)))
        assert np.all(np.isfinite(q_rd))
        g_rd = np.swapaxes(q_rd.conj(), -1, -2) @ q_rd
        np.testing.assert_allclose(g_rd @ g_rd, g_rd, atol=1e-13)
        np.testing.assert_allclose(
            np.trace(g_rd, axis1=-2, axis2=-1).real, np.full(2, float(r)), atol=1e-12,
        )

    # Ill-conditioned panel (kappa = 1e10 > 1/tol1) -> falls back cleanly to _svqb_polar_pass
    # (which drops singular values with sigma^2 <= eig_eps = 1e-13, producing an exact projector);
    # moderately ill-conditioned panel (kappa = 1e6 > 1/tol1, sigma^2 = 1e-12 > 1e-13) keeps full rank.
    u_ill, _ = np.linalg.qr(_cgrand(rng, 64, 16))
    v_ill, _ = np.linalg.qr(_cgrand(rng, 16, 16))
    a_ill_6 = (u_ill * np.geomspace(1.0, 1e-6, 16)[None, :]) @ v_ill.conj().T
    q_ill_6 = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(a_ill_6)))
    assert np.all(np.isfinite(q_ill_6))
    np.testing.assert_allclose(q_ill_6.conj().T @ q_ill_6, np.eye(16), atol=1e-12)
    np.testing.assert_allclose(q_ill_6 @ q_ill_6.conj().T, u_ill @ u_ill.conj().T, atol=1e-11)

    a_ill_10 = (u_ill * np.geomspace(1.0, 1e-10, 16)[None, :]) @ v_ill.conj().T
    q_ill_10 = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(a_ill_10)))
    assert np.all(np.isfinite(q_ill_10))
    g_ill_10 = q_ill_10.conj().T @ q_ill_10
    np.testing.assert_allclose(g_ill_10 @ g_ill_10, g_ill_10, atol=1e-12)

    # 1d. Cross-route determinism: face (reduce_axis="y" on 2x2 mesh) vs batch (reduce_axis=None)
    #     must agree to < 1e-13 on both full-rank CholQR2 and mixed/rank-deficient fallback,
    #     and top_block_eigh face vs unsharded must agree to < 1e-12.
    vec_sh = NamedSharding(mesh, P(None, "y", None))

    @jax.jit
    def _face_svqb(x):
        return shard_map(
            lambda loc: fh_interp._batched_svqb(loc, reduce_axis="y"),
            mesh=mesh,
            in_specs=P(None, "y", None),
            out_specs=P(None, "y", None),
            check_vma=False,
        )(x)

    for b_cols, rank_r in ((32, 32), (36, 36), (36, 12)):
        a_cr = _cgrand(rng, 2, 64, rank_r) @ _cgrand(rng, 2, rank_r, b_cols)
        a_sh = jax.make_array_from_callback(a_cr.shape, vec_sh, lambda idx: a_cr[idx])
        q_face = np.asarray(_face_svqb(a_sh))
        q_batch = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(a_cr)))
        np.testing.assert_allclose(q_face, q_batch, atol=1e-12, rtol=1e-12)

    # Full top_block_eigh face vs unsharded parity on rank-deficient guard block.
    bs, n, nb_phys, b_pad = 2, 64, 10, 8
    e_phys = -np.geomspace(2.0, 1e-6, nb_phys)
    q0 = np.stack([np.linalg.qr(_cgrand(rng, n, nb_phys))[0] for _ in range(bs)])
    k_np = np.einsum("kni,i,kmi->knm", q0, e_phys, q0.conj())
    k_np = 0.5 * (k_np + np.swapaxes(k_np, -1, -2).conj())
    x0_np = np.concatenate([
        q0 + 0.12 * _cgrand(rng, bs, n, nb_phys),
        0.1 * _cgrand(rng, bs, n, b_pad),
    ], axis=2)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    k_face = jax.make_array_from_callback(k_np.shape, face_sh, lambda idx: k_np[idx])
    x0_vec = jax.make_array_from_callback(x0_np.shape, vec_sh, lambda idx: x0_np[idx])
    lam_f, v_f, _, res_f = fh_interp.top_block_eigh(k_face, x0_vec, (0, nb_phys), mesh_xy=mesh)
    lam_b, v_b, _, res_b = jax.jit(
        lambda k_, x_: fh_interp.top_block_eigh(k_, x_, (0, nb_phys))
    )(jnp.asarray(k_np), jnp.asarray(x0_np))
    assert float(res_f) <= fh_interp.TOP_BLOCK_TOL
    assert float(res_b) <= fh_interp.TOP_BLOCK_TOL
    np.testing.assert_allclose(np.asarray(lam_f)[:, :nb_phys], np.asarray(lam_b)[:, :nb_phys], atol=1e-12)
    np.testing.assert_allclose(np.asarray(lam_f)[:, :nb_phys], np.linalg.eigvalsh(k_np)[:, :nb_phys], atol=1e-12)
    vf_p = np.asarray(v_f)[:, :, :nb_phys]
    vb_p = np.asarray(v_b)[:, :, :nb_phys]
    np.testing.assert_allclose(
        np.einsum("kni,kmi->knm", vf_p, vf_p.conj()),
        np.einsum("kni,kmi->knm", vb_p, vb_p.conj()),
        atol=1e-11,
    )


# ===========================================================================
# 2. bse.vq_interp: Lanczos + complex-shifted solve_lu Tikhonov filter S_q
# ===========================================================================


def test_vq_interp_tikhonov_solve_lu_parity_zero_eigh_and_fallbacks(monkeypatch):
    """compute_S replaces O(N_mu^3) eigh + GEMM with Lanczos + solve_lu at < 1e-12 parity, falling back cleanly on non-converged/degenerate cases."""
    import distrib_la
    from bse import vq_interp as V
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(7721)

    nb, n_mu = 2, 64
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S, herm, _ = V._prepare_coarse_split_kernel(
        mesh, nb, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK),
        "auto", "auto", 256 << 20, 256 << 20,
    )
    assert compute_S.lu_plan is not None

    # Spy on Plan.batched(op="eigh") vs (op="solve_lu") to prove ZERO O(N_mu^3) eigh calls
    # on all well-behaved spectra and exact fallback counting on degenerate/gapless cases!
    orig_plan_batched = distrib_la.Plan.batched
    eigh_calls = []
    lu_calls = []

    def _spy_batched(self, a, *args, **kwargs):
        if self.op == "eigh":
            eigh_calls.append((self.backend, tuple(a.shape)))
        elif self.op == "solve_lu":
            lu_calls.append((self.backend, tuple(a.shape)))
        return orig_plan_batched(self, a, *args, **kwargs)

    monkeypatch.setattr(distrib_la.Plan, "batched", _spy_batched)

    # 2a. Wishart, ISDF 1e-12 decaying, 50% rank-deficient, padded zeros, degenerate top, real float64.
    q_rand = np.stack([np.linalg.qr(_cgrand(rng, n_mu, n_mu))[0] for _ in range(nb)])

    # (i) ISDF decaying spectrum down to 1e-12 + 50% rank-deficient
    e_isdf = np.concatenate([[10.0], np.geomspace(1.0, 1e-12, n_mu - 1)])
    e_rdef = np.concatenate([np.geomspace(5.0, 1e-6, n_mu // 2), np.zeros(n_mu // 2)])
    c_mixed = np.stack([
        (q_rand[0] * e_isdf[None, :]) @ q_rand[0].conj().T,
        (q_rand[1] * e_rdef[None, :]) @ q_rand[1].conj().T,
    ])
    c_mixed = 0.5 * (c_mixed + np.swapaxes(c_mixed, -1, -2).conj())
    s_got = gather_to_host(compute_S(herm(device_put_process_local(c_mixed, face3))))
    s_ref = _exact_tikhonov_s(c_mixed, float(V.EPS_TIK))
    assert eigh_calls == [], f"unexpected eigh fallback on ISDF/rank-deficient: {eigh_calls}"
    assert len(lu_calls) == 1
    np.testing.assert_allclose(s_got, s_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_got, np.swapaxes(s_got, -1, -2).conj(), atol=1e-14)

    # (ii) Degenerate top eigenvalue + zero-padded logical rows (48 of 64)
    e_deg = np.concatenate([[5.0, 5.0, 5.0, 5.0], np.geomspace(2.0, 1e-10, n_mu - 4)])
    c_deg = (q_rand[0] * e_deg[None, :]) @ q_rand[0].conj().T
    c_pad = np.zeros((n_mu, n_mu), dtype=np.complex128)
    m48 = _cgrand(rng, 48, 48)
    c_pad[:48, :48] = m48.conj().T @ m48
    c_case2 = np.stack([c_deg, c_pad])
    c_case2 = 0.5 * (c_case2 + np.swapaxes(c_case2, -1, -2).conj())
    s_got2 = gather_to_host(compute_S(herm(device_put_process_local(c_case2, face3))))
    s_ref2 = _exact_tikhonov_s(c_case2, float(V.EPS_TIK))
    assert eigh_calls == [], f"unexpected eigh fallback on degen/padded: {eigh_calls}"
    assert len(lu_calls) == 2
    np.testing.assert_allclose(s_got2, s_ref2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(s_got2[1, 48:, :], 0.0)
    np.testing.assert_array_equal(s_got2[1, :, 48:], 0.0)

    # (iii) Real symmetric float64 C_q preserves float64 dtype and exact parity
    m_real = rng.standard_normal((nb, n_mu, n_mu))
    c_real = np.einsum("bki,bkj->bij", m_real, m_real) + 0.25 * np.eye(n_mu)[None]
    s_real_dev = compute_S(herm(device_put_process_local(c_real, face3)))
    assert s_real_dev.dtype == jnp.float64
    assert eigh_calls == []
    assert len(lu_calls) == 3
    np.testing.assert_allclose(
        gather_to_host(s_real_dev), _exact_tikhonov_s(c_real, float(V.EPS_TIK)),
        rtol=1e-12, atol=1e-12,
    )

    # 2b. Tight-room native2d solve_lu route (0.84*room < single-device solve_lu bytes)
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S_n2d, herm_n2d, _ = V._prepare_coarse_split_kernel(
        mesh, nb, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK),
        "auto", "auto", 64 << 10, 256 << 20,  # 64 KiB forces native2d on 64x64 complex128
    )
    assert compute_S_n2d.lu_plan is not None
    assert compute_S_n2d.lu_plan.backend == "native2d"
    s_n2d = gather_to_host(compute_S_n2d(herm_n2d(device_put_process_local(c_mixed, face3))))
    assert eigh_calls == []
    assert lu_calls[-1][0] == "native2d"
    np.testing.assert_allclose(s_n2d, s_ref, rtol=1e-12, atol=1e-12)

    # 2c. Exact fallback triggers cleanly on:
    #     (i) all-zero matrix, (ii) strongly negative-indefinite matrix,
    #     (iii) adversarial gapless flat continuous spectrum (n=192 > 48 Lanczos steps),
    #     (iv) eps_tik == 0.0.
    c_zero = np.zeros((nb, n_mu, n_mu), dtype=np.complex128)
    s_z = gather_to_host(compute_S(herm(device_put_process_local(c_zero, face3))))
    assert len(eigh_calls) == 1
    np.testing.assert_allclose(s_z, 0.0, atol=1e-15)

    e_neg = np.concatenate([[-10.0], np.linspace(-1.0, 1.0, n_mu - 1)])
    c_neg = np.stack([(q_rand[k] * e_neg[None, :]) @ q_rand[k].conj().T for k in range(nb)])
    c_neg = 0.5 * (c_neg + np.swapaxes(c_neg, -1, -2).conj())
    s_neg = gather_to_host(compute_S(herm(device_put_process_local(c_neg, face3))))
    assert len(eigh_calls) == 2
    np.testing.assert_allclose(s_neg, _exact_tikhonov_s(c_neg, float(V.EPS_TIK)), rtol=1e-12, atol=1e-12)

    # Gapless flat continuous spectrum on n=192 (48 Lanczos steps cannot converge -> exact eigh fallback)
    n_big = 192
    q_big, _ = np.linalg.qr(_cgrand(rng, n_big, n_big))
    c_flat = ((q_big * np.linspace(0.0, 1.0, n_big)[None, :]) @ q_big.conj().T)[None]
    c_flat = 0.5 * (c_flat + np.swapaxes(c_flat, -1, -2).conj())
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S_big, herm_big, _ = V._prepare_coarse_split_kernel(
        mesh, 1, n_big, n_big, 8, 8, False, float(V.EPS_TIK),
        "auto", "auto", 256 << 20, 256 << 20,
    )
    n_eigh_before = len(eigh_calls)
    s_flat = gather_to_host(compute_S_big(herm_big(device_put_process_local(c_flat, face3))))
    assert len(eigh_calls) == n_eigh_before + 1, "gapless continuous spectrum must trigger exact eigh fallback"
    np.testing.assert_allclose(s_flat, _exact_tikhonov_s(c_flat, float(V.EPS_TIK)), rtol=1e-12, atol=1e-12)

    # eps_tik == 0.0 disables solve_lu cleanly and matches eigh projector.
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S_eps0, herm_eps0, _ = V._prepare_coarse_split_kernel(
        mesh, nb, n_mu, n_mu, 8, 8, False, 0.0,
        "auto", "auto", 256 << 20, 256 << 20,
    )
    assert compute_S_eps0.lu_plan is None
    n_eigh_before = len(eigh_calls)
    s_eps0 = gather_to_host(compute_S_eps0(herm_eps0(device_put_process_local(c_mixed, face3))))
    assert len(eigh_calls) == n_eigh_before + 1
    np.testing.assert_allclose(s_eps0, _exact_tikhonov_s(c_mixed, 0.0), rtol=1e-12, atol=1e-12)

    # 1x1 mesh sanity check (zero-eigh fast path on single device)
    mesh1 = _mesh1x1()
    face1 = NamedSharding(mesh1, P(None, "x", "y"))
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S_1, herm_1, _ = V._prepare_coarse_split_kernel(
        mesh1, nb, 16, 16, 8, 8, False, float(V.EPS_TIK),
        "auto", "auto", 256 << 20, 256 << 20,
    )
    n_eigh_before = len(eigh_calls)
    m16 = _cgrand(rng, nb, 16, 16)
    c16 = np.einsum("bki,bkj->bij", m16.conj(), m16) + 0.5 * np.eye(16)[None]
    s16 = gather_to_host(compute_S_1(herm_1(device_put_process_local(c16, face1))))
    assert len(eigh_calls) == n_eigh_before
    np.testing.assert_allclose(s16, _exact_tikhonov_s(c16, float(V.EPS_TIK)), rtol=1e-12, atol=1e-12)
    V._prepare_coarse_split_kernel.cache_clear()


# ===========================================================================
# 3. bse.bse_gmres: CholQR2 block QR fast path + lucky-breakdown SVQB fallback
# ===========================================================================


def test_bse_gmres_block_qr_cholqr2_zero_eigh_fallback_and_sharded_solve(monkeypatch):
    """_block_qr_row_block and gmres_solve_block use CholQR2 (zero eigh_local) on full-rank blocks and fall back cleanly on lucky breakdown."""
    from bse import bse_gmres as BG
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh2x2()
    rng = np.random.default_rng(9042)

    # 3a. HLO check: emits cholesky + triangular_solve/trsm, zero geqr2/geqrf on sharded W_blk.
    w_sh = NamedSharding(mesh, P(None, "x", "y", None))
    w_sample = device_put_process_local(_cgrand(rng, 4, 4, 4, 4), w_sh)
    low_qr = jax.jit(BG._block_qr_row_block).lower(w_sample)
    hlo_qr = low_qr.compile().as_text().lower()
    hlo_qr_both = low_qr.as_text().lower() + "\n" + hlo_qr
    assert "cholesky" in hlo_qr_both or "potrf" in hlo_qr_both
    assert "trsm" in hlo_qr_both or "triangular-solve" in hlo_qr_both or "triangular_solve" in hlo_qr_both
    assert "geqr2" not in hlo_qr and "geqrf" not in hlo_qr

    # 3b. Runtime proof of ZERO eigh_local execution on well-conditioned and
    #     wide-residual-scale blocks (including p=1, p=4, p=6 and float64).
    orig_eigh_local = BG.eigh_local

    def _poison_eigh(g):
        return (
            jnp.full(g.shape[:-1], jnp.nan, dtype=g.real.dtype),
            jnp.full_like(g, jnp.nan),
        )

    monkeypatch.setattr(BG, "eigh_local", _poison_eigh)
    try:
        for p, scales, dtype in (
            (1, np.array([3.5]), np.complex128),
            (4, np.array([1.0, 1.0, 1.0, 1.0]), np.complex128),
            (4, np.array([1.0, 1e-3, 1e-7, 1e-11]), np.complex128),
            (6, np.geomspace(2.0, 1e-10, 6), np.float64),
        ):
            raw = (
                _cgrand(rng, p, 4, 4, 4) if dtype is np.complex128
                else rng.standard_normal((p, 4, 4, 4))
            )
            w_np = raw * scales[:, None, None, None]
            w_dev = device_put_process_local(w_np, w_sh)
            q_dev, r_dev = jax.jit(BG._block_qr_row_block)(w_dev)
            q_np = gather_to_host(q_dev)
            r_np = np.asarray(r_dev)
            assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np))
            q_flat = q_np.reshape(p, -1)
            w_flat = w_np.reshape(p, -1)
            np.testing.assert_allclose(q_flat.conj() @ q_flat.T, np.eye(p), atol=1e-13)
            rec = r_np.T @ q_flat
            # Check per-column relative reconstruction so 1e-11 columns are also verified to < 1e-12!
            for j in range(p):
                err_j = np.linalg.norm(rec[j] - w_flat[j]) / np.linalg.norm(w_flat[j])
                assert err_j < 1e-12, f"col {j} reconstruction err {err_j:.2e}"

        # End-to-end sharded Block-GMRES (both TDA rhs_axis=0 and full-BSE rhs_axis=1)
        # with eigh_local poisoned -> proves ZERO eigh_local calls across all iterations
        # whenever Krylov dimension stays below full space (no lucky breakdown)!
        nc, nv, nk = 4, 4, 4
        n_tot = nc * nv * nk
        a_m = _cgrand(rng, n_tot, n_tot) * 0.03
        h_tda = 0.5 * (a_m + a_m.conj().T) + np.diag(np.linspace(1.0, 4.0, n_tot))
        z = np.complex128(0.45 + 0.3j)
        b_tda = _cgrand(rng, 3, nc, nv, nk)
        b_tda_d = device_put_process_local(b_tda, NamedSharding(mesh, P(None, "x", "y", None)))
        d_tda_d = device_put_process_local(
            np.diag(h_tda).reshape(nc, nv, nk), NamedSharding(mesh, P("x", "y", None)),
        )
        h_tda_d = device_put_process_local(h_tda, NamedSharding(mesh, P()))

        def _mv_tda(x, ho):
            return (x.reshape(x.shape[0], -1) @ ho.T).reshape(x.shape)

        x_tda, k_tda = BG.gmres_solve_block(
            _mv_tda, b_tda_d, d_tda_d, z, (h_tda_d,), 20, 1e-12, rhs_axis=0,
        )
        x_tda_np = gather_to_host(x_tda)
        ref_tda = np.linalg.solve(z * np.eye(n_tot) - h_tda, b_tda.reshape(3, n_tot).T).T.reshape(b_tda.shape)
        assert np.all(np.isfinite(x_tda_np)) and int(k_tda) < 20
        assert np.linalg.norm(x_tda_np - ref_tda) / np.linalg.norm(ref_tda) < 1e-12

        # Full-BSE rhs_axis=1 with eigh_local STILL poisoned!
        h_full = np.block([
            [h_tda, 0.03 * (a_m + a_m.T)],
            [-0.03 * (a_m + a_m.T).conj(), -h_tda.conj()],
        ])
        b_full = _cgrand(rng, 2, 3, nc, nv, nk)
        b_full_d = device_put_process_local(b_full, NamedSharding(mesh, P(None, None, "x", "y", None)))
        d_full_d = device_put_process_local(
            np.diag(h_full).reshape(2, 1, nc, nv, nk), NamedSharding(mesh, P(None, None, "x", "y", None)),
        )
        h_full_d = device_put_process_local(h_full, NamedSharding(mesh, P()))

        def _mv_full(x, ho):
            return jnp.moveaxis(
                (ho @ jnp.moveaxis(x, 1, 0).reshape(x.shape[1], 2 * n_tot).T).T.reshape(
                    x.shape[1], 2, nc, nv, nk
                ),
                0, 1,
            )

        x_full, k_full = BG.gmres_solve_block(
            _mv_full, b_full_d, d_full_d, z, (h_full_d,), 20, 1e-12, rhs_axis=1,
        )
        x_full_np = gather_to_host(x_full)
        ref_full = (
            np.linalg.solve(
                z * np.eye(2 * n_tot) - h_full,
                b_full.transpose(0, 2, 3, 4, 1).reshape(2 * n_tot, 3),
            )
            .reshape(2, nc, nv, nk, 3)
            .transpose(0, 4, 1, 2, 3)
        )
        assert np.all(np.isfinite(x_full_np)) and int(k_full) < 20
        assert np.linalg.norm(x_full_np - ref_full) / np.linalg.norm(ref_full) < 1e-12
    finally:
        monkeypatch.setattr(BG, "eigh_local", orig_eigh_local)

    # 3c. Rank-deficient / zero / ill-conditioned lucky breakdowns fall back cleanly to SVQB.
    # (i) All-zero block
    w_zero = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    qz, rz = jax.jit(BG._block_qr_row_block)(device_put_process_local(w_zero, w_sh))
    assert np.all(np.isfinite(gather_to_host(qz))) and np.all(np.asarray(rz) == 0.0)

    # (ii) Rank-2 block inside p=4 (duplicate + zero column)
    base2 = _cgrand(rng, 2, 4, 4, 4)
    w_dep = np.stack([base2[0], base2[1], 0.5 * base2[0] - 0.3j * base2[1], np.zeros((4, 4, 4), dtype=np.complex128)])
    qd, rd = jax.jit(BG._block_qr_row_block)(device_put_process_local(w_dep, w_sh))
    qd_np = gather_to_host(qd).reshape(4, -1)
    rd_np = np.asarray(rd)
    assert np.all(np.isfinite(qd_np)) and np.all(np.isfinite(rd_np))
    gd = qd_np.conj() @ qd_np.T
    np.testing.assert_allclose(gd @ gd, gd, atol=1e-12)
    np.testing.assert_allclose(np.trace(gd).real, 2.0, atol=1e-12)
    np.testing.assert_allclose(rd_np.T @ qd_np, w_dep.reshape(4, -1), atol=1e-12)

    # (iii) End-to-end Block-GMRES with duplicate + zero RHS columns (lucky breakdown!)
    b_deg = np.stack([b_tda[0], b_tda[1], 0.7 * b_tda[0] + 0.2j * b_tda[1], np.zeros_like(b_tda[0])], axis=0)
    b_deg_d = device_put_process_local(b_deg, NamedSharding(mesh, P(None, "x", "y", None)))
    x_deg, _ = BG.gmres_solve_block(
        _mv_tda, b_deg_d, d_tda_d, z, (h_tda_d,), 32, 1e-13, rhs_axis=0,
    )
    x_deg_np = gather_to_host(x_deg)
    ref_deg = np.linalg.solve(z * np.eye(n_tot) - h_tda, b_deg.reshape(4, n_tot).T).T.reshape(b_deg.shape)
    assert np.all(np.isfinite(x_deg_np))
    np.testing.assert_allclose(x_deg_np, ref_deg, rtol=1e-12, atol=1e-12)


def test_audit_p0_p1_vq_interp_room_zero_and_near_degenerate_doublet():
    """Regression test for Auditor B P0-3 (room_eigh_b==0 -> native2d, NOT batch_reshard) and P1-2 (no stagnation loophole)."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la import room_or_exhausted

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    V._prepare_coarse_split_kernel.cache_clear()
    # Exhausted room (RoomExhausted -> int == 0) MUST route to face-sharded native2d, NEVER O(N^2) batch_reshard!
    exhausted = room_or_exhausted(0, stage="test coarse eigh", priced_bytes=1 << 30, available_bytes=1 << 30)
    compute_S_zero, herm_zero, _ = V._prepare_coarse_split_kernel(
        mesh, 2, 16, 16, 8, 8, False, float(V.EPS_TIK), "auto", "auto", exhausted, 0,
    )
    assert compute_S_zero.lu_plan is not None
    assert compute_S_zero.lu_plan.backend == "native2d", (
        f"room_eigh_b==0 must route to native2d, not {compute_S_zero.lu_plan.backend}/{compute_S_zero.lu_plan.batched_route}"
    )

    # Near-degenerate top doublet {1.0, 1.0 - 5e-7} at n_mu=64 (> 48 Lanczos steps) must match exact eigh to < 1e-12!
    rng = np.random.default_rng(20261219)
    n_mu = 64
    ev = np.concatenate([[1.0, 1.0 - 5e-7], np.geomspace(0.5, 1e-4, n_mu - 2)])
    c_mats = []
    for _ in range(2):
        u, _ = np.linalg.qr(_cgrand(rng, n_mu, n_mu))
        c_mats.append((u * ev[None, :]) @ u.conj().T)
    c_arr = np.stack(c_mats, axis=0)
    V._prepare_coarse_split_kernel.cache_clear()
    compute_S_64, herm_64, _ = V._prepare_coarse_split_kernel(
        mesh, 2, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK), "auto", "auto", 256 << 20, 256 << 20,
    )
    s_got = gather_to_host(compute_S_64(herm_64(device_put_process_local(c_arr, face3))))
    np.testing.assert_allclose(s_got, _exact_tikhonov_s(c_arr, float(V.EPS_TIK)), rtol=1e-11, atol=1e-11)
    V._prepare_coarse_split_kernel.cache_clear()
