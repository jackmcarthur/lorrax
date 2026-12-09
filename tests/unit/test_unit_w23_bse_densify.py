"""Unit tests for Wave 23 Builder B:
1. Direct float64 W_R accumulation in densify_w_srlr(output='R', real_output=True) + payload_w_r compression.
2. coupling_legs & auto-factorized TDA exchange (M=None) in bse_densify + 256 MiB/rank threshold.
3. resolve_isdf_basis accepting self-contained N_mu_S child centroid tables (subset-CUR & overlap).
4. Lifting GATE srlr_downfold when downfolded bundle carries valid W0_lr matching N_mu_S.
5. _estimate_bse_n_mu reading n_rmu_logical from restart HDF5 & 5*w_r / densified f64 MEMORY PLAN.
6. Route 'xla' hoisted R_j parity in _blocked_w_term.
"""
from __future__ import annotations

from types import SimpleNamespace

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires >= 4 devices (got {len(devs)}); "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_real_in_r_lr_terms(rng, grid: tuple[int, int, int], n_L: int, n_mu: int):
    """Build (A, D) in flat-FFT q order whose A^H D A satisfies f(-q) = conj(f(q)) (real in R)."""
    nx, ny, nz = grid
    nk = nx * ny * nz
    A = np.zeros((nk, n_L, n_mu), dtype=np.complex128)
    D = np.zeros((nk, n_L, n_L), dtype=np.complex128)
    visited = set()
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                q_idx = (ix * ny + iy) * nz + iz
                if q_idx in visited:
                    continue
                mq_idx = (((-ix) % nx) * ny + ((-iy) % ny)) * nz + ((-iz) % nz)
                if mq_idx == q_idx:
                    A[q_idx] = rng.standard_normal((n_L, n_mu)) * 0.25
                    d_r = rng.standard_normal((n_L, n_L)) * 0.25
                    D[q_idx] = 0.5 * (d_r + d_r.T)
                    visited.add(q_idx)
                else:
                    a_q = (rng.standard_normal((n_L, n_mu)) + 1j * rng.standard_normal((n_L, n_mu))) * 0.2
                    d_q = (rng.standard_normal((n_L, n_L)) + 1j * rng.standard_normal((n_L, n_L))) * 0.2
                    d_q = 0.5 * (d_q + d_q.conj().T)
                    A[q_idx] = a_q
                    A[mq_idx] = np.conj(a_q)
                    D[q_idx] = d_q
                    D[mq_idx] = np.conj(d_q)
                    visited.add(q_idx)
                    visited.add(mq_idx)
    return A, D


# ---------------------------------------------------------------------------
# 1. Direct float64 W_R densification + non-real fallback + payload_w_r
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "coarse,fine,dim,with_gamma",
    [
        ((3, 3, 1), (5, 5, 1), 2, True),
        ((2, 2, 2), (3, 3, 3), 3, False),
        ((2, 2, 1), (2, 2, 1), 2, True),
    ],
)
def test_densify_w_srlr_direct_float64_parity_p4(coarse, fine, dim, with_gamma, monkeypatch):
    from bse import bse_densify as BD
    from bse.bse_stack_matvec import maybe_real_w_r
    from common.collectives import device_put_process_local, gather_to_host
    from common.ws_images import pair_ws_images
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh_2x2()
    rng = np.random.default_rng(2301 + dim * 10 + int(with_gamma) + fine[0])
    n_mu = 12
    n_L = 3 if dim == 2 else 1
    nk_f = int(np.prod(fine))
    lat = (
        np.array([[6.0, 0.0, 0.0], [-3.0, 5.196, 0.0], [0.0, 0.0, 20.0]])
        if dim == 2
        else np.array([[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]])
    )
    pos = rng.random((n_mu, 3))
    emb = None if coarse == fine else pair_ws_images(coarse, lat, pos, dim)

    # Real-in-R coarse W -> W_q via ortho FFT.
    Wr_c = rng.standard_normal((n_mu, n_mu) + coarse) * 0.4
    Wc = np.fft.fftn(Wr_c, axes=(2, 3, 4), norm="ortho").astype(np.complex128)
    Ac, Dc = _make_real_in_r_lr_terms(rng, coarse, n_L, n_mu)
    Af, Df = _make_real_in_r_lr_terms(rng, fine, n_L, n_mu)
    # Real g0 with optional global phase (conj(g0_x) * g0_y is strictly real).
    g0 = (rng.standard_normal(n_mu) * 0.5).astype(np.complex128) * np.exp(0.37j)
    vol = float(abs(np.linalg.det(lat)))

    spec = P("x", "y", None, None, None)
    sh_w = NamedSharding(mesh, spec)
    sh_a = NamedSharding(mesh, P(None, None, ("x", "y")))
    gh = (
        (
            device_put_process_local(g0, NamedSharding(mesh, P("x"))),
            device_put_process_local(g0, NamedSharding(mesh, P("y"))),
            2.75,
            vol,
        )
        if with_gamma
        else None
    )

    # Force multi-tile scan on both densifier and _add_rank_lr_r_fn.
    monkeypatch.setattr(tiles, "TILE_BYTES", 2 * 16 * nk_f * 6)
    BD.make_w_densifier.cache_clear()
    BD._add_rank_lr_r_fn.cache_clear()
    BD._add_gamma_head_to_r_fn.cache_clear()

    with ffi_fft.xla_reference():
        W_f64 = BD.densify_w_srlr(
            device_put_process_local(Wc, sh_w),
            device_put_process_local(Ac, sh_a), Dc,
            device_put_process_local(Af, sh_a), Df,
            mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
            output="R", gamma_head=gh, real_output=True,
        )
        W_c128 = BD.densify_w_srlr(
            device_put_process_local(Wc, sh_w),
            device_put_process_local(Ac, sh_a), Dc,
            device_put_process_local(Af, sh_a), Df,
            mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
            output="R", gamma_head=gh, real_output=False,
        )
        W_ref = maybe_real_w_r(W_c128, mesh)
        assert W_f64.dtype == jnp.float64
        assert W_ref.dtype == jnp.float64
        np.testing.assert_allclose(
            np.asarray(gather_to_host(W_f64)),
            np.asarray(gather_to_host(W_ref)),
            atol=1e-12, rtol=1e-12,
        )
        # _w_q0_from_w_r_fn works cleanly on float64 W_R_fine.
        q0_f64 = BD._w_q0_from_w_r_fn(mesh)(W_f64)
        q0_c128 = BD._w_q0_from_w_r_fn(mesh)(W_c128)
        assert q0_f64.dtype == jnp.float64
        np.testing.assert_allclose(
            np.asarray(gather_to_host(q0_f64)),
            np.asarray(gather_to_host(q0_c128)).real,
            atol=1e-12, rtol=1e-12,
        )


def test_densify_w_srlr_nonreal_fallback_and_validation_p4():
    from bse import bse_densify as BD
    from common.collectives import device_put_process_local, gather_to_host
    from common.ws_images import pair_ws_images
    from ffi import fft as ffi_fft

    mesh = _mesh_2x2()
    rng = np.random.default_rng(2310)
    coarse, fine, n_mu, n_L = (2, 2, 1), (3, 3, 1), 8, 2
    lat = np.array([[6.0, 0.0, 0.0], [-3.0, 5.196, 0.0], [0.0, 0.0, 20.0]])
    pos = rng.random((n_mu, 3))
    emb = pair_ws_images(coarse, lat, pos, 2)
    spec = P("x", "y", None, None, None)

    # Validation: real_output=True refuses output='k'.
    with pytest.raises(ValueError, match="real_output=True requires output='R'"):
        BD.make_w_densifier(mesh, spec, fine, output="k", embedding=emb, real_output=True)

    # Non-real W_R: real_output=True detects max|Im|/max|Re| >= 1e-10 and falls back to complex128.
    Wr_c = rng.standard_normal((n_mu, n_mu) + coarse) + 0.3j * rng.standard_normal((n_mu, n_mu) + coarse)
    Wc = np.fft.fftn(Wr_c, axes=(2, 3, 4), norm="ortho").astype(np.complex128)
    Ac, Dc = _make_real_in_r_lr_terms(rng, coarse, n_L, n_mu)
    Af, Df = _make_real_in_r_lr_terms(rng, fine, n_L, n_mu)
    sh_w = NamedSharding(mesh, spec)
    sh_a = NamedSharding(mesh, P(None, None, ("x", "y")))

    with ffi_fft.xla_reference():
        with pytest.raises(ValueError, match="real_output=True requires output='R'"):
            BD.densify_w_srlr(
                device_put_process_local(Wc, sh_w),
                device_put_process_local(Ac, sh_a), Dc,
                device_put_process_local(Af, sh_a), Df,
                mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
                output="k", real_output=True,
            )
        W_fb = BD.densify_w_srlr(
            device_put_process_local(Wc, sh_w),
            device_put_process_local(Ac, sh_a), Dc,
            device_put_process_local(Af, sh_a), Df,
            mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
            output="R", real_output=True,
        )
        W_c128 = BD.densify_w_srlr(
            device_put_process_local(Wc, sh_w),
            device_put_process_local(Ac, sh_a), Dc,
            device_put_process_local(Af, sh_a), Df,
            mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
            output="R", real_output=False,
        )
        assert W_fb.dtype == jnp.complex128
        np.testing.assert_allclose(
            np.asarray(gather_to_host(W_fb)),
            np.asarray(gather_to_host(W_c128)),
            atol=1e-12, rtol=1e-12,
        )


def test_payload_w_r_compresses_legacy_complex_w_r_p4():
    from bse.bse_davidson_helpers import payload_w_r
    from bse.bse_ring_comm import make_bse_shardings
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh_2x2()
    sh = make_bse_shardings(mesh)
    rng = np.random.default_rng(2315)
    W_real = rng.standard_normal((4, 4, 2, 2, 1))
    W_legacy = device_put_process_local((W_real + 1e-15j * rng.standard_normal(W_real.shape)), sh.W)
    data = {"W_R": W_legacy, "W_q": None}
    out = payload_w_r(data, mesh, sh, include_W=True)
    assert out.dtype == jnp.float64
    assert data["W_R"].dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(gather_to_host(out)), W_real, atol=1e-13)

    # Genuinely complex W_R stays complex128.
    W_cplx = device_put_process_local(W_real + 0.25j * W_real, sh.W)
    data_c = {"W_R": W_cplx, "W_q": None}
    out_c = payload_w_r(data_c, mesh, sh, include_W=True)
    assert out_c.dtype == jnp.complex128


# ---------------------------------------------------------------------------
# 2. coupling_legs=False & M=None in bse_densify + 256 MiB threshold
# ---------------------------------------------------------------------------


def test_should_hoist_256mib_threshold_and_densify_m_none_parity_p4(monkeypatch):
    from bse import bse_densify as BD
    from bse import bse_loading as BL
    from bse import bse_stack_matvec as bsm
    from bse.absorption_haydock import haydock_coefficients
    from bse.bse_davidson_helpers import build_bse_exact_diagonal
    from bse.bse_ring_comm import make_bse_shardings
    from bse.bse_solve import solve_bse_sharded
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft

    mesh = _mesh_2x2()
    monkeypatch.delenv("LORRAX_BSE_FACTORIZED_EXCHANGE", raising=False)
    assert BL._HOIST_M_MAX_BYTES_PER_RANK == (256 << 20)
    # Exact 256 MiB boundary: 16 * 16 * 64 * 64 * 1024 / 4 = 256.0 MiB <= 256 MiB -> hoist M.
    assert BL.should_hoist_pair_amplitude(16, 64, 64, 1024, mesh) is True
    # Just above 256 MiB: 16 * 16 * 64 * 64 * 1028 / 4 = 257.0 MiB > 256 MiB -> factorized (M=None).
    assert BL.should_hoist_pair_amplitude(16, 64, 64, 1028, mesh) is False
    # coupling_legs=True always hoists M.
    assert BL.should_hoist_pair_amplitude(16, 64, 64, 1028, mesh, coupling_legs=True) is True

    # Test _interpolate_bse_data_to_grid(..., coupling_legs=False) with auto M=None vs with_M=True.
    rng = np.random.default_rng(2320)
    coarse_grid, fine_grid = (2, 1, 1), (2, 2, 1)
    nk_f = 4
    nv, nc, ns, n_rmu = 4, 4, 1, 8
    sh = make_bse_shardings(mesh)

    # Synthetic fine htransform outputs (psi, enk) on fine_grid.
    psi_fi_np = (rng.standard_normal((nk_f, nv + nc, ns, n_rmu))
                 + 1j * rng.standard_normal((nk_f, nv + nc, ns, n_rmu))) * 0.25
    enk_fi_np = np.concatenate(
        [np.sort(rng.uniform(-0.9, -0.2, (nk_f, nv)), axis=1),
         np.sort(rng.uniform(0.3, 1.1, (nk_f, nc)), axis=1)],
        axis=1,
    )
    V_np = rng.standard_normal((n_rmu, n_rmu)) + 1j * rng.standard_normal((n_rmu, n_rmu))
    V_np = 0.08 * (V_np + V_np.conj().T)
    W_R_np = rng.standard_normal((n_rmu, n_rmu) + fine_grid) * 0.05
    W_R_np = 0.5 * (W_R_np + np.swapaxes(W_R_np, 0, 1))
    W_q0_np = np.sum(W_R_np, axis=(2, 3, 4)) / np.sqrt(nk_f)

    # Patch external htransform/basis plumbing so _interpolate_bse_data_to_grid exercises
    # its real _split_pad_kernel + should_hoist_pair_amplitude + output bundle assembly.
    from bandstructure import bse_setup as ht_bs
    from bandstructure import fh_interp as ht_fh
    from bse import bse_window as bw
    from bse import exciton_bands as exb
    from file_io import qp_wfn
    from gw import gw_config

    fake_wfn = SimpleNamespace(fft_grid=(8, 8, 8))
    fake_sym = SimpleNamespace(unfolded_kpts=np.zeros((2, 3)))
    fake_meta = SimpleNamespace(sys_dim=2)
    fake_basis = SimpleNamespace(
        ctilde=np.zeros((2, nv + nc + 4, 4)),
        basis_at_nodes=np.zeros((4, n_rmu)),
        band_range=(0, nv + nc + 4),
    )
    fake_bundle = SimpleNamespace(
        psi_rmu_Y=device_put_process_local(psi_fi_np, NamedSharding(mesh, P(None, None, None, "y"))),
        enk_full=device_put_process_local(enk_fi_np, NamedSharding(mesh, P())),
    )

    monkeypatch.setattr(gw_config, "read_lorrax_input", lambda *a, **k: {"nval": nv, "ncond": nc + 4, "head_minibz_average": False})
    monkeypatch.setattr(gw_config, "resolve_distrib_la_batched_route", lambda *a, **k: "auto")
    monkeypatch.setattr(gw_config, "resolve_band_request", lambda *a, **k: None)
    monkeypatch.setattr(bw, "_parse_wfn_path", lambda *a, **k: "WFN.h5")
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)
    monkeypatch.setattr(exb, "resolve_isdf_basis", lambda *a, **k: ("child.txt", None))
    monkeypatch.setattr(ht_fh, "initialize_wfns", lambda *a, **k: (fake_wfn, fake_sym, fake_meta, mesh, fake_basis, np.zeros((2, nv + nc + 4))))
    monkeypatch.setattr(ht_bs, "compute_wfns_fi", lambda *a, **k: fake_bundle)

    base_data = {
        "nkx": coarse_grid[0], "nky": coarse_grid[1], "nkz": coarse_grid[2],
        "n_val": nv, "n_cond": nc, "n_val_pad": nv, "n_cond_pad": nc,
        "n_rmu": n_rmu, "n_rmu_pad": n_rmu,
        "V_q0": device_put_process_local(V_np, sh.V),
        "V_q_full": None,
        "W_q": None,
        "w_loaded": False,
        "q0_head": "rank1", "q0_head_ry": 0.0,
        "exchange_channel": "singlet",
    }

    # Build factorized (M=None) fine bundle via LORRAX_BSE_FACTORIZED_EXCHANGE=1.
    monkeypatch.setenv("LORRAX_BSE_FACTORIZED_EXCHANGE", "1")
    out_fact = BD._interpolate_bse_data_to_grid(
        dict(base_data), fine_grid, "rst.h5", "deck.in", mesh,
        coupling_legs=False, wfn=fake_wfn, sym=fake_sym,
    )
    assert out_fact["M"] is None
    assert out_fact["psi_v_X"] is None and out_fact["psi_c_Y"] is None
    assert out_fact["psi_c_Y_cX"].sharding.spec == P(None, "x", None, "y")
    assert out_fact["psi_v_X_vY"].sharding.spec == P(None, "y", None, "x")

    # Build hoisted-M fine bundle via LORRAX_BSE_FACTORIZED_EXCHANGE=0.
    monkeypatch.setenv("LORRAX_BSE_FACTORIZED_EXCHANGE", "0")
    out_hoist = BD._interpolate_bse_data_to_grid(
        dict(base_data), fine_grid, "rst.h5", "deck.in", mesh,
        coupling_legs=False, wfn=fake_wfn, sym=fake_sym,
    )
    assert out_hoist["M"] is not None
    assert out_hoist["psi_v_X"] is None and out_hoist["psi_c_Y"] is None
    assert out_hoist["psi_c_Y_cX"] is None and out_hoist["psi_v_X_vY"] is None

    # Attach real float64 W_R + _W_q0_for_precond and verify full parity on
    # matvec, exact_diag, Davidson, and Haydock (< 1e-12).
    W_R_dev = device_put_process_local(W_R_np, sh.W)
    W_q0_dev = device_put_process_local(W_q0_np, sh.V)
    for d in (out_fact, out_hoist):
        d["W_R"] = W_R_dev
        d["_W_q0_for_precond"] = W_q0_dev

    X_np = rng.standard_normal((2, nc, nv, nk_f)) + 1j * rng.standard_normal((2, nc, nv, nk_f))
    X_dev = device_put_process_local(X_np, sh.X)
    sh_diag = NamedSharding(mesh, P("x", "y", None))

    with ffi_fft.xla_reference():
        # 1) Stack matvec parity
        mv_h = bsm.build_bse_stack_matvec(mesh, *fine_grid, kernel="bse", factorized_v=False)
        mv_f = bsm.build_bse_stack_matvec(mesh, *fine_grid, kernel="bse", factorized_v=True)
        y_h = mv_h(X_dev, out_hoist["psi_c_X"], None, None, out_hoist["psi_v_Y"],
                   out_hoist["eps_c"], out_hoist["eps_v"], W_R_dev, out_hoist["V_q0"], out_hoist["M"])
        y_f = mv_f(X_dev, out_fact["psi_c_X"], None, None, out_fact["psi_v_Y"],
                   out_fact["eps_c"], out_fact["eps_v"], W_R_dev, out_fact["V_q0"],
                   (out_fact["psi_c_Y_cX"], out_fact["psi_v_X_vY"]))
        np.testing.assert_allclose(np.asarray(gather_to_host(y_f)), np.asarray(gather_to_host(y_h)), atol=1e-12, rtol=1e-12)

        # 2) Exact diagonal parity
        diag_h = build_bse_exact_diagonal(
            out_hoist["eps_c"], out_hoist["eps_v"], out_hoist["psi_c_X"], out_hoist["psi_v_Y"],
            W_q0_dev, out_hoist["M"], out_hoist["V_q0"], nk_f, sharding=sh_diag, memo=False,
        )
        diag_f = build_bse_exact_diagonal(
            out_fact["eps_c"], out_fact["eps_v"], out_fact["psi_c_X"], out_fact["psi_v_Y"],
            W_q0_dev, None, out_fact["V_q0"], nk_f, sharding=sh_diag, memo=False,
            psi_c_Y_cX=out_fact["psi_c_Y_cX"], psi_v_X_vY=out_fact["psi_v_X_vY"],
        )
        np.testing.assert_allclose(np.asarray(gather_to_host(diag_f)), np.asarray(gather_to_host(diag_h)), atol=1e-12, rtol=1e-12)

        # 3) Haydock parity at P = 4
        d_blk = rng.standard_normal((2, nc, nv, nk_f)) + 1j * rng.standard_normal((2, nc, nv, nk_f))
        a_h, b_h, n_h = haydock_coefficients(out_hoist, mesh, d_blk, n_iter=4)
        a_f, b_f, n_f = haydock_coefficients(out_fact, mesh, d_blk, n_iter=4)
        np.testing.assert_allclose(a_f, a_h, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(b_f, b_h, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(n_f, n_h, atol=1e-13, rtol=1e-13)

        # 4) Davidson eigensolve parity via solve_bse_sharded (1x1 mesh avoids
        #    GATE cpu_davidson_threads on low-core hosts while exercising the full
        #    _interpolate_bse_data_to_grid -> solve_bse_sharded M=None pipeline).
        m1 = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
        sh1 = make_bse_shardings(m1)
        fake_bundle_1 = SimpleNamespace(
            psi_rmu_Y=device_put_process_local(psi_fi_np, NamedSharding(m1, P(None, None, None, "y"))),
            enk_full=device_put_process_local(enk_fi_np, NamedSharding(m1, P())),
        )
        monkeypatch.setattr(ht_fh, "initialize_wfns", lambda *a, **k: (fake_wfn, fake_sym, fake_meta, m1, fake_basis, np.zeros((2, nv + nc + 4))))
        monkeypatch.setattr(ht_bs, "compute_wfns_fi", lambda *a, **k: fake_bundle_1)
        base_1 = dict(base_data, V_q0=device_put_process_local(V_np, sh1.V))
        monkeypatch.setenv("LORRAX_BSE_FACTORIZED_EXCHANGE", "1")
        out_f1 = BD._interpolate_bse_data_to_grid(
            dict(base_1), fine_grid, "rst.h5", "deck.in", m1,
            coupling_legs=False, wfn=fake_wfn, sym=fake_sym,
        )
        monkeypatch.setenv("LORRAX_BSE_FACTORIZED_EXCHANGE", "0")
        out_h1 = BD._interpolate_bse_data_to_grid(
            dict(base_1), fine_grid, "rst.h5", "deck.in", m1,
            coupling_legs=False, wfn=fake_wfn, sym=fake_sym,
        )
        assert out_f1["M"] is None and out_h1["M"] is not None
        W_R_1 = device_put_process_local(W_R_np, sh1.W)
        W_q0_1 = device_put_process_local(W_q0_np, sh1.V)
        for d1 in (out_f1, out_h1):
            d1["W_R"] = W_R_1
            d1["_W_q0_for_precond"] = W_q0_1
        eigs_h, _, _ = solve_bse_sharded(
            out_h1, m1, n_eig=4, include_W=True, davidson_precond="exact",
            davidson_tol_Ry=1e-12, max_iter=80, keep_W_R=True,
        )
        eigs_f, _, _ = solve_bse_sharded(
            out_f1, m1, n_eig=4, include_W=True, davidson_precond="exact",
            davidson_tol_Ry=1e-12, max_iter=80, keep_W_R=True,
        )
        np.testing.assert_allclose(np.asarray(eigs_f), np.asarray(eigs_h), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. resolve_isdf_basis on self-contained child tables & legacy subset-CUR
# ---------------------------------------------------------------------------


def test_resolve_isdf_basis_child_tables_overlap_and_legacy(tmp_path):
    from bse.exciton_bands import resolve_isdf_basis
    from file_io.centroids import write_centroid_file
    from file_io.wfn_basis import centroid_table_md5

    box = (12, 10, 8)
    rng = np.random.default_rng(2330)
    # 30 unique parent rows on box.
    all_pts = np.stack(np.meshgrid(np.arange(box[0]), np.arange(box[1]), np.arange(box[2]), indexing="ij"), -1).reshape(-1, 3)
    perm = rng.permutation(len(all_pts))
    parent_rows = all_pts[perm[:30]]
    fresh_rows = all_pts[perm[30:38]]
    wrong_rows = all_pts[perm[38:46]]
    keep = np.array([2, 7, 11, 15, 19, 21, 25, 29], dtype=np.int64)
    subset_rows = parent_rows[keep]

    parent_txt = str(tmp_path / "centroids_parent_30.txt")
    fresh_txt = str(tmp_path / "centroids_frac_8_downfold.txt")
    wrong_txt = str(tmp_path / "centroids_wrong_8.txt")
    subset_txt = str(tmp_path / "centroids_subset_8.txt")
    write_centroid_file(parent_txt, parent_rows, box, box, header="parent")
    write_centroid_file(fresh_txt, fresh_rows, box, box, header="fresh")
    write_centroid_file(wrong_txt, wrong_rows, box, box, header="wrong")
    write_centroid_file(subset_txt, subset_rows, box, box, header="subset")
    deck_in = str(tmp_path / "bse.in")

    # (a) Fresh-centroid overlap downfold (no keep_idx): deck points to child table.
    h5_ov = tmp_path / "overlap.h5"
    with h5py.File(h5_ov, "w") as fh:
        fh.attrs["centroids_charge_md5"] = centroid_table_md5(fresh_rows, box, box)
        g = fh.create_group("downfold_provenance")
        g.attrs["mode"] = "overlap"
        g.attrs["parent_mu"] = 30
        g.attrs["mu_small"] = 8
        g.attrs["centroids_file"] = fresh_txt
    p1, k1 = resolve_isdf_basis(str(h5_ov), {"centroids_file": fresh_txt}, deck_in, n_rmu_bundle=8, fft_grid=box)
    assert p1 == fresh_txt and k1 is None

    # (b) Overlap downfold where deck still names parent table -> resolves prov["centroids_file"].
    p2, k2 = resolve_isdf_basis(str(h5_ov), {"centroids_file": parent_txt}, deck_in, n_rmu_bundle=8, fft_grid=box)
    assert p2 == fresh_txt and k2 is None

    # (c) Overlap downfold where deck names a WRONG 8-row table (bad md5) -> skipped, resolves prov["centroids_file"].
    p3, k3 = resolve_isdf_basis(str(h5_ov), {"centroids_file": wrong_txt}, deck_in, n_rmu_bundle=8, fft_grid=box)
    assert p3 == fresh_txt and k3 is None

    # (d) Overlap downfold with empty keep_idx and no readable child table -> raises SystemExit.
    h5_missing = tmp_path / "overlap_missing.h5"
    with h5py.File(h5_missing, "w") as fh:
        g = fh.create_group("downfold_provenance")
        g.attrs["mode"] = "overlap"
        g.attrs["parent_mu"] = 30
        g.attrs["centroids_file"] = str(tmp_path / "gone.txt")
        g["keep_idx"] = np.zeros((0,), dtype=np.int64)
    with pytest.raises(SystemExit, match="mode=overlap"):
        resolve_isdf_basis(str(h5_missing), {"centroids_file": "absent.txt"}, deck_in, n_rmu_bundle=8, fft_grid=box)

    # (e) Legacy subset-CUR bundle (no child table, only parent + keep_idx) -> returns (parent, keep_idx).
    h5_cur = tmp_path / "legacy_cur.h5"
    with h5py.File(h5_cur, "w") as fh:
        fh.attrs["centroids_charge_md5"] = centroid_table_md5(subset_rows, box, box)
        g = fh.create_group("downfold_provenance")
        g.attrs["mode"] = "subset_cur"
        g.attrs["parent_mu"] = 30
        g.attrs["parent_centroids_file"] = parent_txt
        g["keep_idx"] = keep
    p4, k4 = resolve_isdf_basis(str(h5_cur), {"centroids_file": "absent.txt"}, deck_in, n_rmu_bundle=8, fft_grid=box)
    assert p4 == parent_txt and np.array_equal(k4, keep)

    # (f) Subset-CUR bundle when deck supplies matching N_mu_S child table -> returns (subset_txt, None).
    p5, k5 = resolve_isdf_basis(str(h5_cur), {"centroids_file": subset_txt}, deck_in, n_rmu_bundle=8, fft_grid=box)
    assert p5 == subset_txt and k5 is None


# ---------------------------------------------------------------------------
# 4. GATE srlr_downfold lifted when W0_lr matches N_mu_S, preserved if absent
# ---------------------------------------------------------------------------


def test_srlr_downfold_gate_lifted_with_matching_w0_lr_and_preserved_without_p4(tmp_path, monkeypatch):
    from bse import bse_densify as BD
    from gw import head_correction
    from gw import lr_channels as LC

    mesh = _mesh_2x2()
    n_rmu = 8
    n_rmu_pad = 8
    coarse = (2, 2, 1)
    fine = (4, 4, 1)
    nk = 4
    n_L = 3
    q_int = np.stack(np.meshgrid(np.arange(2), np.arange(2), np.arange(1), indexing="ij"), -1).reshape(-1, 3)
    q_frac = q_int / np.array(coarse, dtype=np.float64)
    gvec = np.zeros((nk, n_L, 3), dtype=np.int32)
    gvec[:, :, 2] = np.array([-1, 0, 1], dtype=np.int32)[None, :]
    lat = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 20.0]])
    bvec = 2.0 * np.pi * np.linalg.inv(lat).T
    rng = np.random.default_rng(2340)

    fake_wfn = SimpleNamespace(
        avec=lat, bvec=bvec, cell_volume=float(abs(np.linalg.det(lat))),
        alat=1.0, blat=1.0, kgrid=np.array(coarse),
    )
    fake_sym = SimpleNamespace(kvecs_asints=q_int)
    fake_meta = SimpleNamespace(sys_dim=2)
    r_mu = rng.random((n_rmu, 3))

    def _write_bundle(path, *, downfolded: bool, w0_lr_nmu: int | None):
        with h5py.File(path, "w") as fh:
            fh.create_dataset("n_rmu_logical", data=np.int64(n_rmu))
            fh.create_dataset("W0_qmunu", data=np.zeros((nk, n_rmu, n_rmu), dtype=np.complex128))
            if downfolded:
                g = fh.create_group("downfold_provenance")
                g.attrs["mode"] = "overlap"
                g.attrs["parent_mu"] = 24
                g.attrs["mu_small"] = n_rmu
            if w0_lr_nmu is not None:
                lg = fh.create_group("W0_lr")
                lg.attrs["n_z"] = 1
                lg.attrs["sys_dim"] = 2
                lg.attrs["head_kernel"] = "slab_analytic"
                lg.create_dataset("Ft", data=np.zeros((nk, n_L, w0_lr_nmu), dtype=np.complex128))
                lg.create_dataset("P", data=np.zeros((nk, n_L, n_L), dtype=np.complex128))
                lg.create_dataset("gvec", data=gvec)
                lg.create_dataset("v", data=np.ones((nk, n_L), dtype=np.float64))
                lg.create_dataset("q_frac", data=q_frac)

    # (a) Downfolded bundle WITHOUT W0_lr -> raises GATE srlr_downfold.
    b_no_lr = str(tmp_path / "downfold_no_lr.h5")
    _write_bundle(b_no_lr, downfolded=True, w0_lr_nmu=None)
    with pytest.raises(ValueError, match="GATE srlr_downfold"):
        BD._srlr_terms(
            b_no_lr, fake_wfn, fake_sym, fake_meta, {},
            coarse_grid=coarse, fine_grid=fine, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
            mesh_xy=mesh, input_file="deck.in", centroid_frac=r_mu,
        )

    # (b) Downfolded bundle WITH mismatched W0_lr (parent mu=24 != n_rmu=8) -> raises GATE srlr_downfold.
    b_bad_lr = str(tmp_path / "downfold_bad_lr.h5")
    _write_bundle(b_bad_lr, downfolded=True, w0_lr_nmu=24)
    with pytest.raises(ValueError, match="GATE srlr_downfold"):
        BD._srlr_terms(
            b_bad_lr, fake_wfn, fake_sym, fake_meta, {},
            coarse_grid=coarse, fine_grid=fine, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
            mesh_xy=mesh, input_file="deck.in", centroid_frac=r_mu,
        )

    # (c) Native bundle WITHOUT W0_lr -> preserves GATE srlr_restart_channels.
    b_native = str(tmp_path / "native_no_lr.h5")
    _write_bundle(b_native, downfolded=False, w0_lr_nmu=None)
    with pytest.raises(ValueError, match="GATE srlr_restart_channels"):
        BD._srlr_terms(
            b_native, fake_wfn, fake_sym, fake_meta, {},
            coarse_grid=coarse, fine_grid=fine, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
            mesh_xy=mesh, input_file="deck.in", centroid_frac=r_mu,
        )

    # (d) Downfolded bundle WITH valid W0_lr matching N_mu_S=8 -> PASSES gate and produces (A_c, D_c, A_f, D_f)!
    b_ok = str(tmp_path / "downfold_ok_lr.h5")
    _write_bundle(b_ok, downfolded=True, w0_lr_nmu=n_rmu)
    monkeypatch.setattr(
        head_correction, "resolve_head_S_cart",
        lambda *a, **k: (np.eye(3, dtype=np.float64), "test"),
    )
    # Minimal stub for LC.fit_model / model_P / _monomials so test exercises the full
    # _srlr_terms gate, W0_lr unfold, and device staging end-to-end.
    monkeypatch.setattr(
        LC, "fit_model",
        lambda qc, local, Pf, **k: (
            {
                "cF": np.zeros((1, local.shape[1], local.shape[-1]), dtype=np.complex128),
                "r_mu": np.asarray(k["r_mu"], dtype=np.float64),
                "dim": 2,
                "deg": 0,
                "r_fit": float(k["r_fit"]),
            },
            {
                "n_fit": 3,
                "deg_F": 0,
                "relres_F": 0.0,
                "deg_P": 1,
                "deg_P_dir": (0, 0),
                "relres_P": 0.0,
                "S_fit": np.eye(2, dtype=np.float64),
            },
        ),
    )
    monkeypatch.setattr(
        LC, "model_P",
        lambda m0, qcs: np.zeros((len(qcs), n_L, n_L), dtype=np.complex128),
    )
    monkeypatch.setattr(
        LC, "_monomials",
        lambda qxy, deg, r_fit: np.ones((len(qxy), 1), dtype=np.float64),
    )
    A_c, D_c, A_f, D_f = BD._srlr_terms(
        b_ok, fake_wfn, fake_sym, fake_meta, {},
        coarse_grid=coarse, fine_grid=fine, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
        mesh_xy=mesh, input_file="deck.in", centroid_frac=r_mu,
        downfolded=True,
    )
    assert A_c.shape == (nk, n_L, n_rmu_pad)
    assert D_c.shape == (nk, n_L, n_L)
    assert A_f.shape == (int(np.prod(fine)), n_L, n_rmu_pad)
    assert D_f.shape == (int(np.prod(fine)), n_L, n_L)


# ---------------------------------------------------------------------------
# 5. _estimate_bse_n_mu & build_bse_memory_plan 5*w_r + densified f64
# ---------------------------------------------------------------------------


def test_estimate_bse_n_mu_reads_restart_h5_first_and_memory_plan_calibration(tmp_path):
    from bse.bse_jax import _estimate_bse_n_mu
    from common import memory_plan as mp
    from common.report_blocks import WIDTH

    # Parent centroid file has 10,000 rows, but downfolded restart HDF5 has n_rmu_logical = 4096.
    cent_path = tmp_path / "centroids_parent_10000.txt"
    cent_path.write_text("# comment\n" + "0.0 0.0 0.0\n" * 10000, encoding="utf-8")
    rst_path = tmp_path / "restart_downfold.h5"
    with h5py.File(rst_path, "w") as fh:
        fh.create_dataset("n_rmu_logical", data=np.int64(4096))

    args = SimpleNamespace(input=str(tmp_path / "bse.in"), n_val=8, n_cond=8)
    params = {"centroids_file": str(cent_path)}
    assert _estimate_bse_n_mu(params, args, restart_file=str(rst_path)) == 4096
    # Without a restart file, falls back cleanly to counting rows in centroids_file.
    assert _estimate_bse_n_mu(params, args, restart_file=str(tmp_path / "missing.h5")) == 10000

    # Non-densified MoS2 8x8 256x256 P=16: 5*w_r calibration -> ~51.1 GB (verified 50.92 GB).
    p_native = mp.build_bse_memory_plan(
        nk_bse=9, n_val=256, n_cond=256, n_mu=45120, nspinor=1,
        tda=True, n_roots=20, max_subspace=200,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", linalg="distributed",
    )
    assert 50.5e9 <= p_native.peak_bytes <= 51.8e9
    assert p_native.stages[0].name == "1. Inputs & W_ifft"

    # Densified kgrid_fine (3x3x1 -> 20x20x1, N_mu_S=4096, P=16): direct float64 W_R (1*w_r_fine = 3.36 GB).
    p_dens = mp.build_bse_memory_plan(
        nk_bse=400, nk_coarse=9, densified=True, n_val=16, n_cond=16, n_mu=4096, nspinor=1,
        tda=True, n_roots=20, max_subspace=200,
        mesh_shape=(4, 4), budget_bytes=66.36e9, backend="CUDA",
    )
    p_nondens = mp.build_bse_memory_plan(
        nk_bse=400, n_val=16, n_cond=16, n_mu=4096, nspinor=1,
        tda=True, n_roots=20, max_subspace=200,
        mesh_shape=(4, 4), budget_bytes=66.36e9, backend="CUDA",
    )
    assert p_dens.stages[0].name == "1. Inputs & W_densify"
    assert "W_R(f64)" in p_dens.stages[0].bottleneck
    # Densified stage-1 peak (~5 GB) is dramatically below non-densified 5*w_r (~18 GB).
    assert p_dens.stages[0].peak_bytes < 0.45 * p_nondens.stages[0].peak_bytes
    for pl in (p_native, p_dens):
        lines = mp.memory_plan_lines(pl, verbose=False)
        assert all(len(ln) <= WIDTH for ln in lines)


# ---------------------------------------------------------------------------
# 6. Route 'xla' hoisted R_j parity in _blocked_w_term (< 1e-14)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("b", [1, 4])
def test_xla_route_hoisted_r_parity_p4(ns, b, monkeypatch):
    from bse import bse_stack_matvec as bsm
    from bse.bse_ring_comm import make_bse_shardings
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh_2x2()
    sh = make_bse_shardings(mesh)
    kgrid = (2, 2, 1)
    nk, nc, nv, nmu = 4, 4, 6, 16
    rng = np.random.default_rng(2360 + 10 * ns + b)
    pc = (rng.standard_normal((nk, nc, ns, nmu)) + 1j * rng.standard_normal((nk, nc, ns, nmu))) * 0.25
    pv = (rng.standard_normal((nk, nv, ns, nmu)) + 1j * rng.standard_normal((nk, nv, ns, nmu))) * 0.25
    X = (rng.standard_normal((b, nc, nv, nk)) + 1j * rng.standard_normal((b, nc, nv, nk))) * 0.25
    W_R = rng.standard_normal((nmu, nmu) + kgrid) * 0.2

    # Dense NumPy reference for W_A term.
    T = np.einsum("kctm,kvsn,bcvk->bktmsn", pc, pv.conj(), X).reshape(b, *kgrid, ns, nmu, ns, nmu)
    Tf = np.fft.ifftn(T, axes=(1, 2, 3), norm="ortho")
    W_ref = np.moveaxis(W_R, (0, 1), (3, 4))[None, :, :, :, None, :, None, :]
    U = np.fft.fftn(Tf * W_ref, axes=(1, 2, 3), norm="ortho").reshape(b, nk, ns, nmu, ns, nmu)
    WX_ref = np.einsum("kctm,kvsn,bktmsn->bcvk", pc.conj(), pv, U) / np.sqrt(nk)

    # Force route='xla' with nm > 1 blocks while keeping 3*per_trial <= TILE_BYTES.
    monkeypatch.setattr(bsm, "klead_outer_refusal", lambda *a, **k: "forced_xla_test")
    monkeypatch.setattr(tiles, "TILE_BYTES", 16 * nk * (ns * ns + 1) * 4 * 4)

    with ffi_fft.xla_reference():
        w_term = bsm.make_w_term(mesh, *kgrid)
        got = w_term(
            device_put_process_local(X, sh.X),
            device_put_process_local(pc, sh.psi_x),
            device_put_process_local(pv, sh.psi_y),
            device_put_process_local(W_R, sh.W),
        )
    np.testing.assert_allclose(np.asarray(gather_to_host(got)), WX_ref, atol=1e-14, rtol=1e-13)


# ---------------------------------------------------------------------------
# 7. Downfolded fine-grid Galerkin decoupling & semicore manifold isolation
# ---------------------------------------------------------------------------


def test_htransform_nodes_decouple_nodes_ignores_small_downfold_centroid_cap(tmp_path, monkeypatch):
    """decouple_nodes=True sizes Galerkin nodes against the FFT grid, not the small child centroids."""
    from bandstructure import fh_interp as fh

    captured = {}

    def _fake_budget(**kw):
        captured.update(kw)
        return SimpleNamespace(
            n_nodes=40, floor=10.0, weyl_floor=10.0, material_fraction=0.5,
        )

    def _fake_kmeans(_wfn, _rho, n_nodes, _mesh_xy=None, **_kw):
        return np.zeros((int(n_nodes), 3), dtype=np.int32)

    monkeypatch.setattr(fh, "htransform_node_budget", _fake_budget)
    monkeypatch.setattr(fh, "_orbit_kmeans_from_density", _fake_kmeans)

    fake_wfn = SimpleNamespace(
        nspinor=1,
        nelec=8,
        nbands=20,
        energies=np.linspace(-2.0, 4.0, 20, dtype=np.float64)[None, :],
        kpoints=np.zeros((1, 3), dtype=np.float64),
        nat=4,
        cell_volume=500.0,
        fft_grid=(8, 8, 8),
    )
    small_centroids = np.arange(36, dtype=np.int32).reshape(12, 3) % 8
    basis_p = str(tmp_path / "galerkin.h5")

    # Coupled (default): max_nodes is clamped to len(centroids) == 12, returning centroids directly.
    out_coupled = fh.htransform_nodes(
        fake_wfn, small_centroids, (4, 16), wfn_path=str(tmp_path / "WFN.h5"),
        basis_path=basis_p, log_fn=lambda *_a, **_k: None,
        rho_window=np.ones((8, 8, 8), dtype=np.float64),
        decouple_nodes=False,
    )
    assert captured["max_nodes"] == 12
    assert out_coupled.shape == (12, 3)

    # Decoupled (downfolded BSE): max_nodes opens to prod(fft_grid) == 512 and runs fresh selection.
    captured.clear()
    out_decoupled = fh.htransform_nodes(
        fake_wfn, small_centroids, (4, 16), wfn_path=str(tmp_path / "WFN.h5"),
        basis_path=basis_p, log_fn=lambda *_a, **_k: None,
        rho_window=np.ones((8, 8, 8), dtype=np.float64),
        decouple_nodes=True,
    )
    assert captured["max_nodes"] == 512
    assert out_decoupled.shape == (40, 3)


def test_find_gapped_lower_manifold_split_isolates_semicore_for_bse_densify():
    """Verified >= 2 eV deep semicore gap isolates the upper valence manifold cleanly."""
    from isdf.galerkin import find_gapped_lower_manifold_split

    # 8 semicore bands around -35 eV, a >20 eV gap, then 16 upper valence bands [-6, 0] eV.
    e_sc = np.linspace(-36.0, -34.0, 8)
    e_val = np.linspace(-6.0, 0.0, 16)
    e_cond = np.linspace(2.0, 6.0, 8)
    energies_ev = np.concatenate([e_sc, e_val, e_cond])[None, :]
    # Convert eV to Ry (find_gapped_lower_manifold_split expects Ry from WfnLoader.energies).
    ry_to_ev = 13.605693122994
    energies_ry = np.repeat(energies_ev / ry_to_ev, 3, axis=0)
    occs = np.zeros_like(energies_ry)
    occs[:, :24] = 2.0

    # Requesting 12 valence bands (requested_b_min = 24 - 12 = 12) should split cleanly at b=8.
    split = find_gapped_lower_manifold_split(
        energies_ry, requested_b_min=12, nelec=24, occs=occs,
    )
    assert split.isolated is True
    assert int(split.b_split) == 8
    assert float(split.global_gap_ev) > 20.0


def test_coefficients_by_q_handles_indivisible_band_count_p4():
    """_coefficients_by_q pads cleanly to q-sharded layout even when nb is not divisible by py."""
    from bse import bse_densify as BD
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh_2x2()
    rng = np.random.default_rng(2399)
    # Odd nb=7 (not divisible by py=2) mirrors primitive MoS2 semicore-isolated 5v+2c window.
    arr = rng.standard_normal((10, 12, 7)) + 1j * rng.standard_normal((10, 12, 7))
    coeffs = device_put_process_local(arr, NamedSharding(mesh, P(None, "x", None)))
    out = BD._coefficients_by_q(coeffs, carrier=12, mesh_xy=mesh)
    assert out.shape == (12, 12, 7)
    got = np.asarray(gather_to_host(out))
    np.testing.assert_allclose(got[:10], arr, atol=1e-14)
    np.testing.assert_allclose(got[10:], 0.0, atol=1e-14)
