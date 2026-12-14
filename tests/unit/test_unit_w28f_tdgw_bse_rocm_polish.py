"""Wave 28F unit regression suite: TDGW hot-loop, ROCm LU/eigh, core BSE/bandstructure, and NUFFT JIT polish.

Covers all Wave 28F Builder F-B deliverables:
1. ROCm ``distrib_la.local_lu`` ``info != 0`` NaN poisoning of ``xt``.
2. ``bse_ring_comm`` non-TDA multi-tile (forced ``nm=2, nn=2`` on 2x2 mesh) VMA safety & parity.
3. ``absorption_haydock`` zero-dipole & Krylov breakdown (``b_next == 0``) finite truncation + writer gate.
4. ``absorption_common`` blocked Gaussian broadening parity + memory-bounded chunking + KK symmetry.
5. ``bse_window`` ``--eqp`` multi-process ``NamedSharding(mesh_xy, P())`` preservation & pad guard.
6. ``bse_davidson_helpers`` / ``bse_loading`` ``w_r_static_real`` reciprocity gate rejecting non-real ``W_R``.
7. ``vq_interp`` ``sys_dim in ("0", "1")`` ``GATE vq_refit_sys_dim`` refusal & ``P=64, 256`` ``q_chunk_work`` cap.
8. ``centroid.es_nufft.prepare_sparse`` fused JIT parity vs NumPy reference & single-compile caching.
9. TDGW hot-loop polish: ``make_step_growth`` 1-compile across backtracks, refresh ``pops`` gating,
   ``T_base[iq]`` one-shot caching in ``make_snapshot_evaluator``, ``publish_window_source`` host-staged
   poles gate & one-shot ``psi_mun`` materialization, and pure-NumPy ``tdagw.collision`` helpers.
"""
from __future__ import annotations

import dataclasses
import inspect
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need >= 4 JAX host devices, got {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ===========================================================================
# 1. ROCm local_lu info != 0 NaN poisoning
# ===========================================================================


def test_w28f_1_rocm_local_lu_info_nonzero_poisons_xt(monkeypatch):
    from distrib_la import local_lu

    rng = np.random.default_rng(2801)
    n, k = 3, 2
    A_np = np.stack([
        rng.standard_normal((n, n)) + 4.0 * np.eye(n),
        np.zeros((n, n)),  # singular second slice
    ])
    B_np = rng.standard_normal((2, n, k))
    X0_ref = np.linalg.solve(A_np[0], B_np[0])

    def _fake_ffi_call(_target, _out_types, **_kw):
        def _run(a_t, b_t, **_attrs):
            # Native handler returns solution transposed (..., k, n) and info (...,)
            xt = jnp.stack([jnp.asarray(X0_ref.T), jnp.ones((k, n), dtype=b_t.dtype)], axis=0)
            info = jnp.asarray([0, 2], dtype=jnp.int32)
            ws = jnp.zeros((1,), dtype=jnp.uint8)
            return a_t, xt, info, ws
        return _run

    monkeypatch.setattr(local_lu, "_require_target", lambda _target: None)
    monkeypatch.setattr(local_lu, "_workspace_result", lambda a, b, _m: jax.ShapeDtypeStruct((1,), jnp.uint8))
    monkeypatch.setattr(jax.ffi, "ffi_call", _fake_ffi_call)

    row = SimpleNamespace(target="fake_rocsolver_lu")
    out = local_lu._native_solve(row, jnp.asarray(A_np), jnp.asarray(B_np))
    out_np = np.asarray(out)
    np.testing.assert_allclose(out_np[0], X0_ref, rtol=1e-13, atol=1e-13)
    assert np.all(np.isnan(out_np[1])), f"singular batch slice must be all NaN, got {out_np[1]}"


# ===========================================================================
# 2. bse_ring_comm non-TDA multi-tile (nm=2, nn=2) VMA tracing & parity
# ===========================================================================


def test_w28f_2_bse_ring_comm_nontda_multitile_vma_and_parity(monkeypatch):
    from bse import bse_ring_comm, bse_stack_matvec
    from ffi.fft import xla_reference

    mesh = _mesh2x2()
    sh = bse_ring_comm.make_bse_shardings(mesh)
    rng = np.random.default_rng(2802)

    nkx, nky, nkz = 2, 1, 1
    nk = nkx * nky * nkz
    nc, nv, ns, n_mu = 4, 4, 1, 8  # local mu_loc = 4, nu_loc = 4 -> divisible by 2
    n_trials = 2

    psi_c = _rand_c128(rng, (nk, nc, ns, n_mu))
    psi_v = _rand_c128(rng, (nk, nv, ns, n_mu))
    psi_c_A = _rand_c128(rng, (nk, nc, ns, n_mu))
    psi_v_A = _rand_c128(rng, (nk, nv, ns, n_mu))
    W_R = _rand_c128(rng, (n_mu, n_mu, nkx, nky, nkz))
    eps_c = rng.uniform(1.0, 2.0, size=(nk, nc))
    eps_v = rng.uniform(-1.0, 0.0, size=(nk, nv))
    V_q = _rand_c128(rng, (n_mu, n_mu))
    V_q = 0.5 * (V_q + V_q.conj().T)
    X_full = _rand_c128(rng, (2, n_trials, nc, nv, nk))

    sh_psi_x = NamedSharding(mesh, P(None, None, None, "x"))
    sh_psi_y = NamedSharding(mesh, P(None, None, None, "y"))
    sh_rep = NamedSharding(mesh, P())
    sh_xf = NamedSharding(mesh, P(None, None, "x", "y", None))
    M_r = np.einsum("kcsm,kvsm->kcvm", psi_c.conj(), psi_v)
    M_a = np.einsum("kvsm,kcsm->kcvm", psi_v_A.conj(), psi_c_A)

    payload = {
        "psi_c_X": jax.device_put(psi_c, sh_psi_x),
        "psi_c_Y": jax.device_put(psi_c, sh_psi_y),
        "psi_v_X": jax.device_put(psi_v, sh_psi_x),
        "psi_v_Y": jax.device_put(psi_v, sh_psi_y),
        "psi_c_A_X": jax.device_put(psi_c_A, sh_psi_x),
        "psi_c_A_Y": jax.device_put(psi_c_A, sh_psi_y),
        "psi_v_A_X": jax.device_put(psi_v_A, sh_psi_x),
        "psi_v_A_Y": jax.device_put(psi_v_A, sh_psi_y),
        "M": jax.device_put(M_r, sh.M),
        "M_A": jax.device_put(M_a, sh.M),
        "eps_c": jax.device_put(eps_c, sh_rep),
        "eps_v": jax.device_put(eps_v, sh_rep),
        "eps_c_A": jax.device_put(eps_c, sh_rep),
        "eps_v_A": jax.device_put(eps_v, sh_rep),
        "V_q0": jax.device_put(V_q, sh.V),
        "W_R": jax.device_put(W_R, sh.W),
    }
    X_dev = jax.device_put(X_full, sh_xf)

    with xla_reference():
        # Reference: whole tile (nm=1, nn=1)
        monkeypatch.setattr(
            bse_stack_matvec, "plan_w_blocks",
            lambda _route, *, mu_loc, nu_loc, **_k: ((mu_loc, 1), (nu_loc, 1)),
        )
        mv_whole = bse_ring_comm.build_bse_ring_matvec_full(
            mesh, nkx, nky, nkz, low_mem=True, include_W=True,
            screening=True, physical_branches=True,
        )
        out_whole = np.asarray(mv_whole(X_dev, payload))

        # Multi-tile: forced nm=2, nn=2 (exercises mark_varying on A_r0, A_a0, z_b)
        monkeypatch.setattr(
            bse_stack_matvec, "plan_w_blocks",
            lambda _route, *, mu_loc, nu_loc, **_k: ((mu_loc // 2, 2), (nu_loc // 2, 2)),
        )
        mv_tiled = bse_ring_comm.build_bse_ring_matvec_full(
            mesh, nkx, nky, nkz, low_mem=True, include_W=True,
            screening=True, physical_branches=True,
        )
        out_tiled = np.asarray(mv_tiled(X_dev, payload))

    assert np.all(np.isfinite(out_tiled))
    np.testing.assert_allclose(out_tiled, out_whole, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 3. absorption_haydock zero-dipole & Krylov breakdown + finiteness gate
# ===========================================================================


def test_w28f_3_haydock_zero_dipole_breakdown_and_gate(tmp_path):
    from bse import absorption_haydock as ah

    # Eigenmode Hamiltonian H = diag(0.5, 1.5, 2.5, 3.5) on shape (c=2, v=2, k=1)
    h_diag = jnp.asarray([0.5, 1.5, 2.5, 3.5], dtype=jnp.float64).reshape(1, 2, 2, 1)

    def _mv(x):
        return h_diag * x

    # Block of 2 polarizations:
    # pol 0 = exact zero dipole (e.g. z-pol in 2D monolayer)
    # pol 1 = exact eigenvector of H (1D invariant subspace -> b_next == 0 at iter 0!)
    d0 = np.zeros((2, 2, 1), dtype=np.complex128)
    d1 = np.zeros((2, 2, 1), dtype=np.complex128)
    d1[0, 0, 0] = 2.0  # eigenvalue 0.5, norm = 2.0
    d_block = jnp.asarray(np.stack([d0, d1], axis=0))

    alphas, betas, norms = ah.haydock_recursion_block(_mv, d_block, n_iter=10)
    alphas_np, betas_np, norms_np = np.asarray(alphas), np.asarray(betas), np.asarray(norms)
    assert np.all(np.isfinite(alphas_np))
    assert np.all(np.isfinite(betas_np))
    assert norms_np[0] == 0.0
    np.testing.assert_allclose(norms_np[1], 2.0, atol=1e-14)
    np.testing.assert_allclose(alphas_np[1, 0], 0.5, atol=1e-14)
    assert betas_np[1, 0] == 0.0

    omegas = np.linspace(0.0, 2.0, 50)
    eta = 0.05
    V_cell, n_k, n_spin, n_spinor = 100.0, 1, 1, 1
    eps2 = ah.absorption_from_haydock(
        omegas, eta, alphas_np, betas_np, norms_np, V_cell, n_k, n_spin, n_spinor,
    )
    assert np.all(np.isfinite(eps2))
    np.testing.assert_array_equal(eps2[:, 0], 0.0)
    # Analytic Lorentzian for pol 1: -pref * |d|^2 * Im[1 / (w + i*eta - 0.5)] / pi
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    expected_pol1 = -pref * 4.0 * (1.0 / (omegas + 1j * eta - 0.5)).imag / np.pi
    np.testing.assert_allclose(eps2[:, 1], expected_pol1, rtol=1e-13, atol=1e-13)

    # Finiteness gate before writing outputs
    bad_alphas = alphas_np.copy()
    bad_alphas[1, 0] = np.nan
    d_alpha = np.zeros((3, 1, 2, 2), dtype=np.complex128)
    de_cv = np.full((1, 2, 2), 0.5, dtype=np.float64)
    with pytest.raises(ValueError, match="GATE haydock_nonfinite_spectrum"):
        ah.write_haydock_outputs(
            out_prefix=str(tmp_path / "bad_haydock"),
            directions=np.eye(3)[:2],
            labels=["x", "y"],
            alphas=bad_alphas,
            betas=betas_np,
            norms=norms_np,
            d_alpha=d_alpha,
            de_cv=de_cv,
            V_cell=V_cell,
            nk=n_k,
            eta_eV=eta * 13.605693,
            n_spin=n_spin,
            n_spinor=n_spinor,
            omega_min_eV=0.0,
            omega_max_eV=20.0,
            n_omega=50,
            no_eps1=True,
            n_iter=10,
        )


# ===========================================================================
# 4. absorption_common blocked Gaussian broadening & KK negative-omega guard
# ===========================================================================


def test_w28f_4_absorption_common_blocked_gaussian_and_kk(monkeypatch):
    from bse import absorption_common as ac

    rng = np.random.default_rng(2804)
    omegas = np.linspace(0.0, 5.0, 41)
    centers = rng.uniform(0.5, 4.5, size=29)
    weights = rng.uniform(0.1, 2.0, size=(29, 3))
    eta = 0.12

    # Analytic exact reference
    diff = (omegas[:, None] - centers[None, :]) / eta
    kern = np.exp(-0.5 * diff * diff) / (eta * np.sqrt(2.0 * np.pi))
    ref = kern @ weights

    # Force small multi-block chunking via LORENTZ_BLOCK_ELEMENTS
    monkeypatch.setattr(ac, "LORENTZ_BLOCK_ELEMENTS", 120)
    got = ac.broaden(omegas, centers, weights, eta, kind="gaussian")
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    # Kramers-Kronig with symmetric negative + positive omega (w2[j] == w2[i] for j != i)
    w_sym = np.linspace(-2.0, 2.0, 41)
    eps2_sym = np.exp(-((w_sym - 1.0) / 0.2) ** 2)
    eps1_sym = ac.kramers_kronig_eps1(w_sym, eps2_sym)
    assert np.all(np.isfinite(eps1_sym))


# ===========================================================================
# 5. bse_window --eqp NamedSharding(mesh_xy, P()) preservation & pad guard
# ===========================================================================


def test_w28f_5_bse_window_eqp_mesh_sharding_and_pad_guard():
    from bse import bse_window as bw

    mesh = _mesh2x2()
    nk, nb = 3, 6
    enk_qp = np.tile(np.linspace(-2.0, 3.0, nb), (nk, 1))
    eps_v, eps_c, n_occ_eff = bw.apply_eqp_and_reslice_bands(
        restart_file="unused.h5",
        eqp_file="unused.dat",
        input_file=None,
        n_occ=3,
        n_val=3,
        n_cond=3,
        grid_x=2,
        grid_y=2,
        degeneracy_mode="off",
        enk_qp=enk_qp,
        mesh_xy=mesh,
    )
    assert n_occ_eff == 3
    assert eps_v.shape == (nk, 4) and eps_c.shape == (nk, 4)
    assert isinstance(eps_v.sharding, NamedSharding) and eps_v.sharding.mesh == mesh
    assert eps_v.sharding.spec == P()
    assert isinstance(eps_c.sharding, NamedSharding) and eps_c.sharding.spec == P()

    # Valid valence pad guard passes
    bw.require_valence_pad_guard({"eps_v": eps_v, "n_val": 3, "n_val_pad": 4})

    # Zeroed pad slot must be refused
    bad_v_np = np.asarray(eps_v).copy()
    bad_v_np[:, 3] = 0.0
    bad_v = jax.device_put(bad_v_np, NamedSharding(mesh, P()))
    with pytest.raises(ValueError, match="unguarded valence pad"):
        bw.require_valence_pad_guard({"eps_v": bad_v, "n_val": 3, "n_val_pad": 4})


# ===========================================================================
# 6. bse_davidson_helpers w_r_static_real reciprocity check
# ===========================================================================


def test_w28f_6_w_r_static_real_reciprocity_rejects_complex_wr():
    from bse.bse_davidson_helpers import payload_w_r, w_q_is_real_in_r
    from bse.bse_ring_comm import make_bse_shardings
    from ffi.fft import xla_reference

    mesh = _mesh2x2()
    sh = make_bse_shardings(mesh)
    rng = np.random.default_rng(2806)
    nkx, nky, nkz, n_mu = 2, 2, 1, 4

    with xla_reference():
        # Case A: true real W_R -> reciprocal W_q -> w_q_is_real_in_r == True -> real W_R
        wr_real = rng.standard_normal((n_mu, n_mu, nkx, nky, nkz))
        wq_recip = np.fft.fftn(wr_real, axes=(2, 3, 4))
        wq_recip_dev = jax.device_put(wq_recip, sh.W)
        assert w_q_is_real_in_r(wq_recip_dev, mesh) is True
        data_real = {"W_q": wq_recip_dev, "w_r_static_real": True}
        W_R_out_real = payload_w_r(data_real, mesh, sh)
        assert not jnp.iscomplexobj(W_R_out_real)

        # Case B: complex W_R (broken TRS) -> non-reciprocal W_q -> must stay complex even if flag True!
        wr_cplx = wr_real + 0.3j * rng.standard_normal((n_mu, n_mu, nkx, nky, nkz))
        wq_nonrecip = np.fft.fftn(wr_cplx, axes=(2, 3, 4))
        wq_nonrecip_dev = jax.device_put(wq_nonrecip, sh.W)
        assert w_q_is_real_in_r(wq_nonrecip_dev, mesh) is False
        data_cplx = {"W_q": wq_nonrecip_dev, "w_r_static_real": True}
        W_R_out_cplx = payload_w_r(data_cplx, mesh, sh)
        assert jnp.iscomplexobj(W_R_out_cplx)
        assert float(np.max(np.abs(np.asarray(W_R_out_cplx).imag))) > 0.1


# ===========================================================================
# 7. vq_interp sys_dim=0,1 gate refusal & q_chunk_work at P=64, 256
# ===========================================================================


def test_w28f_7_vq_interp_sys_dim_gate_and_q_chunk_cap():
    from bse import vq_interp as vqi

    dummy_zx = {"kgrid": (2, 2, 1), "bvec": np.eye(3), "celvol": 100.0}
    for bad_dim in ("0", "1", "4"):
        with pytest.raises(ValueError, match="GATE vq_refit_sys_dim"):
            vqi.make_v_on_set(dummy_zx, {"sys_dim": bad_dim})

    # 2D slab accepted cleanly
    fn_2d = vqi.make_v_on_set(dummy_zx, {"sys_dim": "2"})
    assert callable(fn_2d)

    # q_chunk_work at P=64 and P=256 respects the 5 GB per-rank cap (never floors at ndev!)
    for ndev in (64, 256):
        n_mu, gpad = 86_912, 724_500
        q_chunk = vqi._prepare_coarse_q_chunk_work(
            q_chunk=ndev, nq_work=ndev, n_mu=n_mu, gpad=gpad,
            ndev=ndev, room_bytes=10_000_000_000,  # 0.5 * room = 5 GB cap
        )
        per_q_rank = (2 * n_mu * gpad * 16 + 4 * n_mu * n_mu * 16) // ndev
        assert q_chunk == 1 or q_chunk * per_q_rank <= 5_000_000_000
        assert q_chunk < ndev


# ===========================================================================
# 8. es_nufft.prepare_sparse JIT parity vs NumPy reference & single-compile
# ===========================================================================


def test_w28f_8_es_nufft_prepare_sparse_jit_parity_and_caching():
    from centroid import es_nufft

    rng = np.random.default_rng(2808)
    bounds = (2, 2, 1)
    n1, n2, n3 = es_nufft.oversampled_grid(bounds, w=6, sigma=2.0)
    g_pts = np.array(
        [[gx, gy, gz] for gx in range(-2, 3) for gy in range(-2, 3) for gz in range(-1, 2)],
        dtype=np.int32,
    )
    n_g = g_pts.shape[0]
    coeffs = _rand_c128(rng, (3, n_g))

    # Independent pure-NumPy reference
    b = es_nufft.default_beta(6, 2.0)
    inv0 = 1.0 / es_nufft.es_hat_1d(np.arange(-2, 3), n1, w=6, beta=b)
    inv1 = 1.0 / es_nufft.es_hat_1d(np.arange(-2, 3), n2, w=6, beta=b)
    inv2 = 1.0 / es_nufft.es_hat_1d(np.arange(-1, 2), n3, w=6, beta=b)
    deconv = inv0[g_pts[:, 0] + 2] * inv1[g_pts[:, 1] + 2] * inv2[g_pts[:, 2] + 1]
    box = np.zeros((3, n1, n2, n3), dtype=np.complex128)
    for ig, (gx, gy, gz) in enumerate(g_pts):
        box[:, gx % n1, gy % n2, gz % n3] += coeffs[:, ig] * deconv[ig]
    ref = np.transpose(np.fft.ifftn(box, axes=(1, 2, 3)) * (n1 * n2 * n3), (1, 2, 3, 0))

    es_nufft._prepare_sparse_jit.cache_clear()
    out1 = np.asarray(es_nufft.prepare_sparse(coeffs, g_pts, bounds, w=6, sigma=2.0))
    info1 = es_nufft._prepare_sparse_jit.cache_info()
    out2 = np.asarray(es_nufft.prepare_sparse(coeffs * 2.0, g_pts, bounds, w=6, sigma=2.0))
    info2 = es_nufft._prepare_sparse_jit.cache_info()

    np.testing.assert_allclose(out1, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out2, 2.0 * ref, rtol=1e-12, atol=1e-12)
    assert info1.misses == 1 and info2.misses == 1 and info2.hits >= 1


# ===========================================================================
# 9. TDGW hot-loop fixes (1-compile probe, T_base cache, pops gate, psi_mun, NumPy)
# ===========================================================================


def test_w28f_9a_tdgw_make_step_growth_compiles_once_across_backtracks(tmp_path):
    from tdagw import propagate as tp
    from tdagw import stages, tdgw_io
    from tdagw.td_config import parse_td_deck
    from tests.tdagw import _validation_systems as vs

    mesh = _mesh2x2()
    tl = vs.two_level()
    header = vs.write_header(str(tmp_path / "hdr"), tl)
    nb = int(tl["e_ev"].shape[1])
    raw = {
        "control": {
            "calc_type": "IP",
            "timesteps": {"t0": 0, "tf": 100.0, "dt_measure": 50.0, "ntcheck": 5},
            "ivp": {"rtol": 1e-10, "atol": 1e-14},
            "files": {"outdir": str(tmp_path / "out"), "load_header_from": str(header)},
        },
        "system": {
            "ibndmin": 1, "ibndmax": nb, "ivbm": int(tl["n_val"]),
            "geometry": "slab", "depopulation": 0.005, "dephasing": 0.02,
        },
        "measurements": {"types": ["density_matrix"]},
        "lorrax": {
            "method": "magnus2", "dt": 10.0, "n_corr": 1, "intraband": False,
            "trials": [vs.circular_trial(1.0e8, 2.0, sign=+1)],
        },
    }
    deck = parse_td_deck(raw, source=str(tmp_path))
    sysd = stages.load_system(deck, mesh)
    base_model = stages.build_self_energy(deck, sysd, mesh)

    trace_count = [0]
    orig_apply = base_model.apply

    def _counting_apply(ops, rho, params):
        trace_count[0] += 1
        return orig_apply(ops, rho, params)

    model = base_model._replace(apply=_counting_apply)
    cfg = tp.PropagatorConfig(
        method="magnus2", t0=0.0, tf=10.0, dt_measure=1.0, dt=0.2,
        n_corr=1, atol=1e-12, rtol=1e-10, max_step=1.0, chunk=4, remainder=False,
    )

    probe = tp.make_step_growth(cfg, sysd.ops, model, mesh, t0=0.0, n_steps=6)
    results = [probe(h) for h in (0.2, 0.1, 0.05, 0.025)]
    assert len(results) == 4
    for g, norms in results:
        assert np.isfinite(g) and np.all(np.isfinite(norms))
    # Compiled ONCE at first call; subsequent 3 backtracks hit the cached XLA executable (0 new traces!)
    t_after_4 = trace_count[0]
    probe(0.0125)
    assert trace_count[0] == t_after_4, (
        f"expected zero new traces on backtrack, grew {t_after_4} -> {trace_count[0]}"
    )


def test_w28f_9b_tdgw_t_base_cached_once_and_numpy_collision(monkeypatch):
    from tdagw import collision as col
    from tdagw import snapshot_runtime as sr

    mesh = _mesh2x2()
    # A) Pure NumPy collision helpers never bounce to JAX
    A_np = np.array([[1.0 + 0.0j, 0.2j], [-0.2j, 2.0 + 0.0j]])
    assert isinstance(col.dagger(A_np), np.ndarray)
    assert isinstance(col.hermitian_part(A_np), np.ndarray)
    pair_cond = np.stack([A_np, A_np * 0.5], axis=0)
    pair_val = np.stack([A_np * 0.25, A_np * 0.1], axis=0)
    gamma, inj, m_h = col.branch_operators(pair_cond, pair_val)
    assert isinstance(gamma, np.ndarray) and isinstance(inj, np.ndarray) and isinstance(m_h, np.ndarray)

    # B) T_base[iq] vertices(iq) cached ONCE at make_snapshot_evaluator setup
    vertex_calls = []
    nk, nb = 2, 2
    T0 = np.zeros((nk, nb, nb, 1), dtype=np.complex128)
    prepared = {
        "nk": nk,
        "nb": nb,
        "nb_chi": nb,
        "nb_sigma": nb,
        "mesh": mesh,
        "energy": np.tile(np.array([-0.5, 0.5]), (nk, 1)),
        "occupations": np.tile(np.array([1.0, 0.0]), (nk, 1)),
        "spin_weight": 2.0,
        "kmq": [np.arange(nk, dtype=np.int32) for _ in range(nk)],
        "q_negative": np.arange(nk, dtype=np.int32),
        "vertices": lambda iq: (vertex_calls.append(iq) or (T0, {"iq": iq})),
    }
    monkeypatch.setattr(sr.SS, "make_projected_sampler", lambda *_a, **_k: (lambda *_x: jnp.zeros((1, 1))))
    monkeypatch.setattr(sr.SS, "screen_snapshot", lambda *_a, **_k: {
        "correlation": (np.array([1.0]), np.zeros((1, 1, 1), complex)),
        "lesser": (np.array([1.0]), np.zeros((1, 1, 1), complex)),
        "receipt": {
            "fit_order": 1,
            "bubble_check_error": 0.0,
            "screening_check_error": 0.0,
            "noise_check_error": 0.0,
        },
    })
    from tdagw import snapshot_collision as sc
    monkeypatch.setattr(sr.kr, "evaluate", lambda *_a, **_k: np.zeros((1, 1), complex))
    monkeypatch.setattr(sc, "q_sigma_operators", lambda *_a, **_k: {
        k: np.zeros((nk, nb, nb), complex) for k in ("gamma", "injection", "m_h", "static")
    })

    ev, _cache = sr.make_snapshot_evaluator(
        prepared,
        {"b_lo": 0, "n_active": nb, "screening": "frozen", "eta_ry": 0.05, "adiabatic_ry": 0.05},
    )
    # Wave 31.5 High #4: no unbounded all-q vertex cache is materialized at setup.
    assert vertex_calls == [], f"expected zero eager setup vertex cache calls, got {vertex_calls}"
    basis = {
        "U": np.tile(np.eye(nb, dtype=np.complex128), (nk, 1, 1)),
        "e": prepared["energy"],
        "rho": np.tile(np.diag([1.0, 0.0]).astype(np.complex128), (nk, 1, 1)),
    }
    ev(basis, equilibrium=True)
    assert vertex_calls == [0, 1], f"expected 1-q streamed vertex calls on eq eval, got {vertex_calls}"
    ev(basis, equilibrium=False)
    assert vertex_calls == [0, 1, 0, 1], f"expected 1-q streamed vertex calls per eval, got {vertex_calls}"


def test_w28f_9c_ppm_window_source_gates_host_staged_poles_and_caches_psi_mun():
    from gw import ppm_pipeline as pp

    mesh = _mesh2x2()
    # A) publish_window_source refuses host_staged poles with explicit GATE when an observer is open
    with pp.observe_window_sigma_source():
        with pytest.raises(ValueError, match="GATE window_source_host_staged_poles"):
            pp.publish_window_source(poles=SimpleNamespace(host_staged=True))

    # B) ensure_window_source_psi_mun materializes psi_mun ONCE when absent on green_parent
    @dataclasses.dataclass
    class _Carrier:
        psi_nmu: object
        psi_mun: object = None

    @dataclasses.dataclass
    class _Wfns:
        green_parent: object
        mesh_xy: object

    rng = np.random.default_rng(2809)
    psi_nmu_np = _rand_c128(rng, (2, 4, 1, 4))
    psi_nmu_dev = jax.device_put(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    wfns = _Wfns(green_parent=_Carrier(psi_nmu=psi_nmu_dev, psi_mun=None), mesh_xy=mesh)

    wfns_1 = pp.ensure_window_source_psi_mun(wfns)
    assert wfns_1.green_parent.psi_mun is not None
    assert wfns_1.green_parent.psi_mun.shape == (2, 1, 4, 4)
    # Second call returns the exact cached wfns object with zero recomputation
    assert pp.ensure_window_source_psi_mun(wfns_1) is wfns_1


def test_w28f_9d_tdgw_refresh_gates_pops_before_d2h_and_guards_elapsed_fs():
    from tdagw import dynsig, snapshot_runtime as sr

    # Verify both refresh closures short-circuit on due_every & policy.df <= 0 BEFORE D2H pops()
    src_sr = inspect.getsource(sr.snapshot_collision)
    idx_gate_sr = src_sr.index("if not due_every and policy.df <= 0.0:")
    idx_pops_sr = src_sr.index("gather_to_host(pops(rho))", idx_gate_sr)
    assert idx_gate_sr < idx_pops_sr
    assert "if elapsed > 0.0 else np.zeros_like(d_trace).tolist()" in src_sr

    src_ds = inspect.getsource(dynsig.window_collision)
    idx_gate_ds = src_ds.index("if not due_every and policy.df <= 0.0:")
    idx_pops_ds = src_ds.index("populations(rho)", idx_gate_ds)
    assert idx_gate_ds < idx_pops_ds
    assert "if elapsed_fs > 0.0 else np.zeros_like(d_trace).tolist()" in src_ds
