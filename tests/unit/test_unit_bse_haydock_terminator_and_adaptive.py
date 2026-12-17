"""CPU unit tests for Haydock-Nex square-root terminator and adaptive convergence stopping."""
from __future__ import annotations

import logging

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from bse import absorption_haydock as ah
from bse.absorption_common import RYD2EV


def _exact_spectrum_from_eigh(H: np.ndarray, d_block: np.ndarray, omegas_Ry: np.ndarray, eta_Ry: float,
                              V_cell: float = 100.0, n_k: int = 1, n_spin: int = 1, n_spinor: int = 1) -> np.ndarray:
    evals, evecs = np.linalg.eigh(H)
    z = omegas_Ry + 1j * eta_Ry
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    out = np.zeros((omegas_Ry.size, d_block.shape[0]), dtype=np.float64)
    for a in range(d_block.shape[0]):
        w = np.abs(evecs.conj().T @ d_block[a]) ** 2
        g = np.sum(w[None, :] / (z[:, None] - evals[None, :]), axis=1)
        out[:, a] = -pref * g.imag / np.pi
    return out


def test_haydock_sqrt_terminator_branch_causality_and_asymptotics():
    """Verify exact fixed-point, upper-half-plane branch sign, semicircle limit, and 1/z asymptotics."""
    a_inf, b_inf = 0.65, 0.28
    omegas = np.linspace(-25.0, 25.0, 4001)

    for eta in (1e-5, 1e-3, 1e-2, 0.1):
        z = omegas + 1j * eta
        t = ah.haydock_sqrt_terminator(z, a_inf, b_inf)
        assert np.all(np.isfinite(t))
        # Exact continued-fraction fixed point: t(z) = b^2 / (z - a - t(z))
        rhs = (b_inf ** 2) / (z - a_inf - t)
        np.testing.assert_allclose(t, rhs, rtol=1e-13, atol=1e-14)
        # Strict causal branch sign everywhere (both omega < a_inf and omega > a_inf)
        assert float(np.max(t.imag)) < 0.0
        # Resulting terminated resolvent g(z) = 1 / (z - a - t(z)) is also strictly causal
        g = 1.0 / (z - a_inf - t)
        assert float(np.max(g.imag)) < 0.0

    # Real-axis limit (eta = 0+): exact Wigner semicircle on [a - 2b, a + 2b], zero Im outside
    x_in = np.linspace(-1.99 * b_inf, 1.99 * b_inf, 201)
    t_in = ah.haydock_sqrt_terminator(a_inf + x_in + 0.0j, a_inf, b_inf)
    expected_im = -0.5 * np.sqrt(4.0 * b_inf ** 2 - x_in ** 2)
    np.testing.assert_allclose(t_in.imag, expected_im, rtol=1e-14, atol=1e-14)
    x_out = np.concatenate([np.linspace(-10.0, -2.01 * b_inf, 50), np.linspace(2.01 * b_inf, 10.0, 50)])
    t_out = ah.haydock_sqrt_terminator(a_inf + x_out + 0.0j, a_inf, b_inf)
    np.testing.assert_allclose(t_out.imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(t_out, (b_inf ** 2) / (x_out - t_out), rtol=1e-13, atol=1e-14)

    # Large-|z| asymptotics: t(z) -> b^2 / z without catastrophic cancellation on +/- real and imag axes
    z_far = np.array([1e7 + 1e-4j, -1e7 + 1e-4j, 1e7j], dtype=np.complex128)
    t_far = ah.haydock_sqrt_terminator(z_far, a_inf, b_inf)
    np.testing.assert_allclose(t_far, (b_inf ** 2) / z_far, rtol=1e-5, atol=0.0)
    assert np.all(t_far.imag <= 0.0)

    # Degenerate inputs cleanly return zeros
    z_small = omegas[:10] + 0.01j
    for bad_a, bad_b in ((a_inf, 0.0), (a_inf, -0.5), (np.nan, b_inf), (a_inf, np.nan), (a_inf, np.inf)):
        np.testing.assert_array_equal(ah.haydock_sqrt_terminator(z_small, bad_a, bad_b), 0.0)


def test_haydock_terminator_reduces_gibbs_oscillations_on_continuum():
    """Square-root terminator sharply damps finite-step Gibbs ringing on 1D & 2D BSE continua at sharp eta."""
    # 1. 1D tight-binding continuum with bound exciton below band edge (N=1200, sharp eta = 3 meV)
    N = 1200
    a0, t_hop = 0.60, 0.25
    H1 = np.diag(np.full(N, a0)) - t_hop * (np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1))
    H1[0, 0] = 0.25
    H1[0, 1] = H1[1, 0] = -0.35
    H1[1, 1] = 0.50
    d1 = np.zeros((1, N), dtype=np.complex128)
    d1[0, 0], d1[0, 1], d1[0, 2] = 0.8, 0.5, 0.2

    H1_j = jnp.asarray(H1, dtype=jnp.complex128)
    d1_j = jnp.asarray(d1)

    def _mv1(x):
        return x @ H1_j.T

    a_ref, b_ref, n_ref = ah.haydock_recursion_block(_mv1, d1_j, 400, progress_stride=0)
    a_40, b_40, n_40 = ah.haydock_recursion_block(_mv1, d1_j, 40, progress_stride=0)

    omegas_Ry = np.linspace(0.0, 1.25, 1600)
    eta_Ry = 0.003 / RYD2EV  # 3 meV sharp broadening
    ref_thermo = ah.absorption_from_haydock(
        omegas_Ry, eta_Ry, np.asarray(a_ref), np.asarray(b_ref), np.asarray(n_ref),
        100.0, 1, 1, 1, terminator=True,
    )
    spec_zero = ah.absorption_from_haydock(
        omegas_Ry, eta_Ry, np.asarray(a_40), np.asarray(b_40), np.asarray(n_40),
        100.0, 1, 1, 1, terminator=False,
    )
    spec_term, tinfo = ah.absorption_from_haydock(
        omegas_Ry, eta_Ry, np.asarray(a_40), np.asarray(b_40), np.asarray(n_40),
        100.0, 1, 1, 1, terminator=True, return_terminator_info=True,
    )
    assert tinfo["requested"] is True and tinfo["applied"] == [True]
    np.testing.assert_allclose(tinfo["a_inf_Ry"][0], a0, atol=1e-2)
    np.testing.assert_allclose(tinfo["b_inf_Ry"][0], t_hop, atol=1e-2)
    assert float(np.min(spec_term)) >= 0.0

    err_zero = np.linalg.norm(spec_zero - ref_thermo) / np.linalg.norm(ref_thermo)
    err_term = np.linalg.norm(spec_term - ref_thermo) / np.linalg.norm(ref_thermo)
    assert err_zero > 1.0, f"expected strong Gibbs ringing without terminator, got {err_zero:.3e}"
    assert err_term < 1e-4, f"expected sharp Gibbs damping with terminator, got {err_term:.3e}"
    assert err_term < 1e-3 * err_zero

    # 2. Dense 2D synthetic BSE continuum (36x36 k-grid + attractive exciton kernel, eta = 5 meV)
    nk1 = 36
    kx = np.linspace(0.0, 2.0 * np.pi, nk1, endpoint=False)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    eps_j = jnp.asarray((0.30 + 0.15 * (2.0 - np.cos(KX) - np.cos(KY))).ravel(), dtype=jnp.float64)
    u = np.exp(-0.5 * ((KX - np.pi) ** 2 + (KY - np.pi) ** 2)).ravel()
    u_j = jnp.asarray((u / np.linalg.norm(u)).astype(np.complex128))
    d2 = jnp.asarray((0.5 + 0.3 * np.cos(KX) + 0.2 * np.cos(KY)).ravel()[None, :].astype(np.complex128))

    def _mv2(x):
        proj = jnp.einsum("j,bj->b", u_j.conj(), x)
        return x * eps_j[None, :] - 0.12 * proj[:, None] * u_j[None, :]

    a_bref, b_bref, n_bref = ah.haydock_recursion_block(_mv2, d2, 400, progress_stride=0)
    a_b40, b_b40, n_b40 = ah.haydock_recursion_block(_mv2, d2, 40, progress_stride=0)
    om2 = np.linspace(0.0, 1.05, 1200)
    eta5 = 0.005 / RYD2EV
    ref2 = ah.absorption_from_haydock(
        om2, eta5, np.asarray(a_bref), np.asarray(b_bref), np.asarray(n_bref),
        100.0, nk1 * nk1, 1, 1, terminator=False,
    )
    s2_zero = ah.absorption_from_haydock(
        om2, eta5, np.asarray(a_b40), np.asarray(b_b40), np.asarray(n_b40),
        100.0, nk1 * nk1, 1, 1, terminator=False,
    )
    s2_term = ah.absorption_from_haydock(
        om2, eta5, np.asarray(a_b40), np.asarray(b_b40), np.asarray(n_b40),
        100.0, nk1 * nk1, 1, 1, terminator=True,
    )
    assert float(np.min(s2_term)) >= 0.0
    e2_zero = np.linalg.norm(s2_zero - ref2) / np.linalg.norm(ref2)
    e2_term = np.linalg.norm(s2_term - ref2) / np.linalg.norm(ref2)
    assert e2_term < 0.5 * e2_zero, f"expected >=2x Gibbs reduction on 2D BSE, got term={e2_term:.3e} vs zero={e2_zero:.3e}"


def test_haydock_exact_breakdown_disables_terminator_and_matches_dense_diag():
    """Tiny matrices with Krylov breakdown (early OR final-step) skip terminator and match eigh bit-for-bit."""
    rng = np.random.default_rng(10123)

    # Case A: 4x4 Hermitian matrix run for n_iter = 20 (>= MIN_STEPS=12) -> breaks down at step 3
    # Include a 3-pol block: pol 0 generic, pol 1 exact zero dipole, pol 2 eigenstate (breaks at step 0)
    M4 = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    H4 = 0.5 * (M4 + M4.conj().T) + 2.0 * np.eye(4)
    ev4, ec4 = np.linalg.eigh(H4)
    d4 = np.stack([
        rng.standard_normal(4) + 1j * rng.standard_normal(4),
        np.zeros(4, dtype=np.complex128),
        1.5 * ec4[:, 0],
    ], axis=0)
    H4_j = jnp.asarray(H4)
    a4, b4, n4 = ah.haydock_recursion_block(lambda x: x @ H4_j.T, jnp.asarray(d4), 20, progress_stride=0)
    a4_np, b4_np, n4_np = np.asarray(a4), np.asarray(b4), np.asarray(n4)

    omegas = np.linspace(0.0, 5.0, 300)
    eta = 0.02
    eps_term, info4 = ah.absorption_from_haydock(
        omegas, eta, a4_np, b4_np, n4_np, 100.0, 1, 1, 1, terminator=True, return_terminator_info=True,
    )
    eps_zero = ah.absorption_from_haydock(
        omegas, eta, a4_np, b4_np, n4_np, 100.0, 1, 1, 1, terminator=False,
    )
    exact4 = _exact_spectrum_from_eigh(H4, d4, omegas, eta)
    assert info4["applied"] == [False, False, False]
    np.testing.assert_array_equal(eps_term, eps_zero)
    np.testing.assert_allclose(eps_term, exact4, rtol=1e-12, atol=1e-12)

    # Case B: 14x14 diagonal matrix run for EXACTLY n_iter = 14 (>= MIN_STEPS=12) -> final-step breakdown!
    H14 = np.diag(np.linspace(0.2, 1.5, 14)).astype(np.complex128)
    d14 = np.ones((1, 14), dtype=np.complex128)
    H14_j = jnp.asarray(H14)
    a14, b14, n14 = ah.haydock_recursion_block(lambda x: x @ H14_j.T, jnp.asarray(d14), 14, progress_stride=0)
    eps14_term, info14 = ah.absorption_from_haydock(
        omegas, eta, np.asarray(a14), np.asarray(b14), np.asarray(n14),
        100.0, 1, 1, 1, terminator=True, return_terminator_info=True,
    )
    eps14_zero = ah.absorption_from_haydock(
        omegas, eta, np.asarray(a14), np.asarray(b14), np.asarray(n14),
        100.0, 1, 1, 1, terminator=False,
    )
    exact14 = _exact_spectrum_from_eigh(H14, d14, omegas, eta)
    assert info14["applied"] == [False]
    np.testing.assert_array_equal(eps14_term, eps14_zero)
    np.testing.assert_allclose(eps14_term, exact14, rtol=1e-11, atol=1e-11)


def test_haydock_adaptive_early_stop_cap_and_zero_recompilation(caplog):
    """Adaptive chunked recursion stops early on convergence, respects max_iter cap, and compiles ONCE."""
    # Build a 400-state continuum+exciton Hamiltonian so 200 steps don't break down.
    N = 400
    a0, t_hop = 0.55, 0.20
    H = np.diag(np.full(N, a0)) - t_hop * (np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1))
    H[0, 0] = 0.20
    H[0, 1] = H[1, 0] = -0.28
    H_j = jnp.asarray(H, dtype=jnp.complex128)
    d_block = np.zeros((2, N), dtype=np.complex128)
    d_block[0, 0], d_block[0, 1], d_block[0, 2] = 0.8, 0.4, 0.2
    d_block[1, 3], d_block[1, 4] = 0.6, 0.5
    d_j = jnp.asarray(d_block)

    # (a) Early stopping with moderate broadening (eta = 0.08 eV) and trace-count assertion (= 1 compile!)
    traces_a = {"count": 0}

    def _mv_a(x):
        traces_a["count"] += 1
        return x @ H_j.T

    omegas_Ry = np.linspace(0.0, 1.2, 600)
    eta_mod_Ry = 0.08 / RYD2EV
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="lorrax.bse.haydock"):
        a_ad, b_ad, n_ad, info_ad = ah.haydock_recursion_adaptive(
            _mv_a, d_j, max_iter=200, omegas_Ry=omegas_Ry, eta_Ry=eta_mod_Ry,
            tol=1e-3, chunk_size=20, terminator=True, min_consecutive=2,
        )
    assert info_ad["converged"] is True
    assert info_ad["reason"] == "converged"
    assert 60 <= info_ad["steps_done"] < 200
    assert a_ad.shape == (2, info_ad["steps_done"])
    assert b_ad.shape == (2, info_ad["steps_done"])
    assert info_ad["n_chunks"] >= 3
    assert info_ad["max_rel_diff"] <= 1e-3
    assert traces_a["count"] == 1, f"expected 1 JAX trace across {info_ad['n_chunks']} chunks, got {traces_a['count']}"
    assert any("converged in" in r.message and "/200 steps" in r.message for r in caplog.records)

    # Compare early-stopped spectrum against full 200-step reference
    a_200, b_200, n_200 = ah.haydock_recursion_block(_mv_a, d_j, 200, progress_stride=0)
    spec_ad = ah.absorption_from_haydock(omegas_Ry, eta_mod_Ry, a_ad, b_ad, n_ad, 100.0, 1, 1, 1, terminator=True)
    spec_200 = ah.absorption_from_haydock(
        omegas_Ry, eta_mod_Ry, np.asarray(a_200), np.asarray(b_200), np.asarray(n_200),
        100.0, 1, 1, 1, terminator=True,
    )
    rel_vs_200 = np.max(np.abs(spec_ad - spec_200)) / np.max(np.abs(spec_200))
    assert rel_vs_200 < 2e-3

    # (b) Max-iter cap WITH a partial final chunk (max_iter = 50, chunk = 20 -> chunks 20, 20, 10)
    #     Use sharp eta = 1 meV and tight tol = 1e-12 with terminator=False so cap is guaranteed hit.
    traces_b = {"count": 0}

    def _mv_b(x):
        traces_b["count"] += 1
        return x @ H_j.T

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="lorrax.bse.haydock"):
        a_cap, b_cap, n_cap, info_cap = ah.haydock_recursion_adaptive(
            _mv_b, d_j, max_iter=50, omegas_Ry=omegas_Ry, eta_Ry=0.001 / RYD2EV,
            tol=1e-12, chunk_size=20, terminator=False, min_consecutive=2,
        )
    assert info_cap["converged"] is False
    assert info_cap["reason"] == "max_iter"
    assert info_cap["steps_done"] == 50
    assert info_cap["n_chunks"] == 3
    assert a_cap.shape == (2, 50) and b_cap.shape == (2, 50)
    assert traces_b["count"] == 1, f"partial final chunk triggered recompile: traces={traces_b['count']}"
    assert any("reached max_iter 50" in r.message and "increase number_iterations" in r.message for r in caplog.records)

    # Bit-exact parity between chunked adaptive (20+20+10) and single-scan fixed 50 steps!
    a_fix50, b_fix50, n_fix50 = ah.haydock_recursion_block(lambda x: x @ H_j.T, d_j, 50, progress_stride=0)
    np.testing.assert_allclose(a_cap, np.asarray(a_fix50), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(b_cap, np.asarray(b_fix50), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(n_cap, np.asarray(n_fix50), rtol=0.0, atol=1e-14)

    # (c) Exact breakdown early stop in adaptive mode (4-state matrix, max_iter = 200 -> stops at chunk 1)
    H_tiny = jnp.diag(jnp.asarray([0.2, 0.5, 0.8, 1.1], dtype=jnp.complex128))
    d_tiny = jnp.asarray([[1.0, 0.5, 0.25, 0.125]], dtype=jnp.complex128)
    a_bk, b_bk, n_bk, info_bk = ah.haydock_recursion_adaptive(
        lambda x: x @ H_tiny.T, d_tiny, max_iter=200, omegas_Ry=omegas_Ry, eta_Ry=eta_mod_Ry,
        tol=1e-3, chunk_size=20, terminator=True,
    )
    assert info_bk["converged"] is True
    assert info_bk["reason"] == "breakdown"
    assert info_bk["steps_done"] == 20
    assert info_bk["n_chunks"] == 1

    # (d) NaN-safety: NaN in matvec must NEVER satisfy convergence predicate
    a_nan, b_nan, _n_nan, info_nan = ah.haydock_recursion_adaptive(
        lambda x: x * jnp.nan, d_tiny, max_iter=60, omegas_Ry=omegas_Ry, eta_Ry=eta_mod_Ry,
        tol=1e-3, chunk_size=20, terminator=True,
    )
    assert info_nan["converged"] is False
    assert info_nan["reason"] == "nonfinite"
    assert not np.all(np.isfinite(a_nan)) or not np.all(np.isfinite(b_nan))


def test_haydock_deck_keys_h5_metadata_and_distributed_adaptive(tmp_path):
    """Verify [expert] haydock_terminator/haydock_tol deck wiring, H5 metadata, and P4 chunked parity."""
    from bse import bse_jax
    from common.collectives import device_put_process_local
    from ffi import fft as ffi_fft
    from gw.gw_config import BSE_DECK_KEYS

    # 1. Deck key registration & TOML [expert] parsing
    assert {"haydock_terminator", "haydock_tol"} <= set(BSE_DECK_KEYS)
    assert {"haydock_terminator", "haydock_tol"} <= set(bse_jax.BSE_KEYS)

    (tmp_path / "interp_points.dat").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "dipole.h5").write_bytes(b"stub")

    deck_def = tmp_path / "def.in"
    deck_def.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\nhaydock = true\n',
        encoding="utf-8",
    )
    _, args_def = bse_jax.parse_args(["-i", str(deck_def)])
    hay_def = bse_jax._haydock_settings(args_def)
    assert hay_def["terminator"] is True
    assert hay_def["tol"] == pytest.approx(1e-3)

    deck_opt = tmp_path / "opt.in"
    deck_opt.write_text(
        deck_def.read_text(encoding="utf-8")
        + '[expert]\nhaydock_terminator = false\nhaydock_tol = 2.5e-4\n',
        encoding="utf-8",
    )
    _, args_opt = bse_jax.parse_args(["-i", str(deck_opt)])
    hay_opt = bse_jax._haydock_settings(args_opt)
    assert hay_opt["terminator"] is False
    assert hay_opt["tol"] == pytest.approx(2.5e-4)

    deck_bad = tmp_path / "bad_tol.in"
    deck_bad.write_text(
        deck_def.read_text(encoding="utf-8") + '[expert]\nhaydock_tol = -1e-3\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", str(deck_bad)])

    # 2. H5 terminator metadata (both terminator=True and terminator=False)
    n_iter_m = 20
    alphas_m = np.full((2, n_iter_m), 0.5, dtype=np.float64)
    betas_m = np.full((2, n_iter_m), 0.2, dtype=np.float64)
    norms_m = np.array([1.0, 0.0], dtype=np.float64)
    d_alpha = np.full((3, 1, 2, 2), 0.1 + 0.0j)
    de_cv = np.full((1, 2, 2), 0.5)

    for use_term, expect_label in ((True, "haydock_nex_sqrt"), (False, "off")):
        pref = tmp_path / f"hay_{int(use_term)}"
        ah.write_haydock_outputs(
            out_prefix=str(pref), directions=np.eye(3)[:2], labels=("b1", "b2"),
            alphas=alphas_m, betas=betas_m, norms=norms_m, d_alpha=d_alpha, de_cv=de_cv,
            V_cell=100.0, nk=1, eta_eV=0.05, n_spin=1, n_spinor=1,
            omega_min_eV=0.0, omega_max_eV=15.0, n_omega=61, no_eps1=True,
            n_iter=n_iter_m, terminator=use_term,
        )
        with h5py.File(str(pref.with_suffix(".h5")), "r") as f:
            assert f.attrs["terminator"] == expect_label
            assert bool(f.attrs["haydock_terminator"]) is use_term
            applied = np.asarray(f.attrs["terminator_applied"], dtype=bool)
            assert applied.tolist() == ([True, False] if use_term else [False, False])

    # 3. Distributed P=4 haydock_coefficients adaptive vs fixed parity + single-chunk-cache reuse
    devs = jax.devices()
    if len(devs) >= 4:
        mesh = Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    else:
        mesh = Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    rng = np.random.default_rng(9101)
    kgrid = (2, 1, 1)
    nk, nc, nv, ns, nmu = 2, 4, 4, 1, 8
    psi_c = (rng.standard_normal((nk, nc, ns, nmu)) + 1j * rng.standard_normal((nk, nc, ns, nmu))) * 0.1
    psi_v = (rng.standard_normal((nk, nv, ns, nmu)) + 1j * rng.standard_normal((nk, nv, ns, nmu))) * 0.1
    eps_c = np.sort(rng.uniform(0.3, 0.9, size=(nk, nc)), axis=1)
    eps_v = np.sort(rng.uniform(-0.6, -0.1, size=(nk, nv)), axis=1)
    W_r = rng.standard_normal((nmu, nmu) + kgrid)
    W_r = 0.05 * (W_r + W_r.transpose(1, 0, 2, 3, 4))
    V0 = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
    V0 = 0.02 * (V0 + V0.conj().T)
    d_blk = rng.standard_normal((2, nc, nv, nk)) + 1j * rng.standard_normal((2, nc, nv, nk))

    data = {
        "nkx": kgrid[0], "nky": kgrid[1], "nkz": kgrid[2],
        "psi_c_X": device_put_process_local(psi_c, NamedSharding(mesh, P(None, None, None, "x"))),
        "psi_v_Y": device_put_process_local(psi_v, NamedSharding(mesh, P(None, None, None, "y"))),
        "psi_c_Y_cX": device_put_process_local(psi_c, NamedSharding(mesh, P(None, "x", None, "y"))),
        "psi_v_X_vY": device_put_process_local(psi_v, NamedSharding(mesh, P(None, "y", None, "x"))),
        "eps_c": device_put_process_local(eps_c, NamedSharding(mesh, P())),
        "eps_v": device_put_process_local(eps_v, NamedSharding(mesh, P())),
        "W_R": device_put_process_local(W_r, NamedSharding(mesh, P("x", "y", None, None, None))),
        "V_q0": device_put_process_local(V0, NamedSharding(mesh, P("x", "y"))),
        "q0_head": "rank1", "q0_head_ry": 0.0, "exchange_channel": "singlet",
    }
    omegas_Ry = np.linspace(0.0, 2.0, 120)
    with ffi_fft.xla_reference():
        ah._haydock_chunk_program_cached.cache_clear()
        # Adaptive run with chunk_size=4, max_iter=10 -> chunks (4, 4, 2) on one cached chunk program
        a_ad, b_ad, n_ad, info_d = ah.haydock_coefficients(
            data, mesh, d_blk, n_iter=10,
            omegas_Ry=omegas_Ry, eta_Ry=0.001, tol=1e-12, chunk_size=4,
            terminator=True, return_info=True,
        )
        assert ah._haydock_chunk_program_cached.cache_info().misses == 1
        # Fixed backward-compatible 4-arg call with the same step count
        a_fx, b_fx, n_fx = ah.haydock_coefficients(data, mesh, d_blk, info_d["steps_done"])
        # Explicit tol=0.0 disables adaptive early stopping while honoring return_info=True
        a_tol0, b_tol0, n_tol0, info_tol0 = ah.haydock_coefficients(
            data, mesh, d_blk, n_iter=6,
            omegas_Ry=omegas_Ry, eta_Ry=0.05, tol=0.0, return_info=True,
        )
    assert info_d["steps_done"] == 10 and info_d["n_chunks"] == 3
    np.testing.assert_allclose(a_ad, a_fx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b_ad, b_fx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(n_ad, n_fx, rtol=1e-13, atol=1e-13)
    assert info_tol0["reason"] == "fixed" and info_tol0["steps_done"] == 6
    assert a_tol0.shape == (2, 6) and b_tol0.shape == (2, 6) and n_tol0.shape == (2,)
