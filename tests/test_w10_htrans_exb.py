"""Wave 10 Lane 2 tests: HTransform & Exciton Bands GPU/NCCL/Correctness/10k-Band De-Replication.

Covers every Phase 10 Lane 2 deliverable:
1. Hybrid full-rank orthonormal warm-start seed + periodic |dQ| <= 0.15 + overlap >= 0.85
   + davidson_n_random_init=5 + zero symmetry-sector trapping on a negative-gap H2--like TDA problem.
2. Q-local single-shard_map pipeline in ``fh_interp`` and ``bse_setup``: bit-exact parity (<1e-13)
   and ZERO cross-rank ``all-reduce`` / ``all-gather`` inside ``top_block_eigh`` & ``newton_inv`` while loops.
3. Galerkin basis caching path resolution (``galerkin_basis_cache_path``), collision safety, and
   ``basis_path="auto"`` wiring in ``exciton_bands`` and ``vq_interp``.
4. Gated ``active_R`` on-device fusion vs host spill parity (<1e-14) + small-grid IFFT fast path (<1e-14).
5. Rank-0 daemon ``matplotlib`` pre-import + ``--no-plot`` CLI flag.
6. Persistent ``node_pair_table`` WS disk cache + ``admit_node_route`` >4x analytic fast path +
   chunked ``pair_ws_embed`` parity (<1e-15).
7. ``vq_interp`` fused ``shard_map`` ``prepare_coarse`` parity, batched ``_refit_batched_z_kernel``
   parity, ``bse_io`` fused pad/BGW kernels, and 10k-band de-replication (``fh_interp`` 2D SUMMA
   + distributed receipt + SlabIO ``resolve_qp_hamiltonian_state``; ``orbital.path_orbital_moments``
   2D-sharded 1-component streaming).
"""
from __future__ import annotations

import inspect
import os
import re
from types import SimpleNamespace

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
        pytest.skip("requires 4 virtual CPU devices (--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _put(arr, sharding):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), sharding)


def _host(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _while_body_collectives(hlo_text: str) -> list[str]:
    """Return any ``all-reduce`` / ``all-gather`` lines inside HLO while-body/cond computations."""
    bad = []
    in_while_fn = False
    for line in hlo_text.splitlines():
        s = line.strip()
        if s.startswith("%") and s.endswith("{"):
            in_while_fn = any(tok in s for tok in ("body", "cond", "while"))
            continue
        if s == "}":
            in_while_fn = False
            continue
        if in_while_fn and ("all-reduce(" in s or "all-gather(" in s or "all-reduce-start(" in s):
            bad.append(s)
    return bad


# ---------------------------------------------------------------------------
# 1. P0 #1 — Hybrid warm-start seed, gates & H2--like negative-gap no-trapping
# ---------------------------------------------------------------------------
def test_w10_hybrid_warm_start_orthonormality_gates_and_h2minus_no_trapping():
    from ffi.fft import xla_reference

    mesh = _mesh_1x1()
    with xla_reference():
        from bse import exciton_bands as exb

        # Default davidson_n_random_init restored to 5 (matching bse_solve.py).
        sig = inspect.signature(exb._solve_tda_bse_warm)
        assert sig.parameters["davidson_n_random_init"].default == 5
        assert exb.WARM_START_MAX_DQ == pytest.approx(0.15)
        assert exb.WARM_START_MIN_OVERLAP == pytest.approx(0.85)

        rng = np.random.default_rng(1001)
        nk, nc, nv, ns, nmu = 4, 2, 2, 2, 12
        n_eig, n_solve = 2, 10
        bse_sh = NamedSharding(mesh, P(None, "x", "y", None))
        c_sh = NamedSharding(mesh, P(None, None, None, "x"))

        # Build unit-norm orthonormal conduction states per k.
        c_prev_np = np.zeros((nk, nc, ns, nmu), dtype=np.complex128)
        for k in range(nk):
            q, _ = np.linalg.qr(
                rng.standard_normal((ns * nmu, nc))
                + 1j * rng.standard_normal((ns * nmu, nc)))
            c_prev_np[k] = q.T.reshape(nc, ns, nmu)

        # Build orthonormal X0_cold (10 vectors) and deliberately make A_prev[:4]
        # IDENTICAL to X0_cold[:4] so naive projection of X0_cold[:6] would lose rank!
        dim = nc * nv * nk
        q_all, _ = np.linalg.qr(
            rng.standard_normal((dim, n_solve))
            + 1j * rng.standard_normal((dim, n_solve)))
        X0_cold_np = q_all.T.reshape(n_solve, nc, nv, nk)
        A_prev_np = X0_cold_np.copy()

        kern = exb._transport_warm_subspace_kernel(
            mesh, nc, nc, n_eig=n_eig, n_solve=n_solve, n_random=5, out_sharding=bse_sh)

        # (a) High overlap (identical states -> overlap = 1.0 >= 0.85): hybrid seed must be
        #     strictly orthonormal (full rank!) even when A_prev[:4] == X0_cold[:4].
        X_hyb = _host(kern(
            _put(A_prev_np, bse_sh), _put(c_prev_np, c_sh),
            _put(c_prev_np, c_sh), _put(X0_cold_np, bse_sh)))
        assert X_hyb.shape == X0_cold_np.shape
        M = X_hyb.reshape(n_solve, -1)
        gram = M.conj() @ M.T
        np.testing.assert_allclose(gram, np.eye(n_solve), atol=1e-13)
        # First n_warm = min(n_eig+2, n_solve - max(4, n_solve//2)) = 4 rows preserved.
        np.testing.assert_allclose(X_hyb[:4], A_prev_np[:4], atol=1e-13)

        # (b) Intermediate overlap ~0.72 (above old 0.6, below new 0.85): MUST fall back to X0_cold!
        c_orth_np = np.zeros_like(c_prev_np)
        for k in range(nk):
            raw = (rng.standard_normal((ns * nmu, nc))
                   + 1j * rng.standard_normal((ns * nmu, nc)))
            p = c_prev_np[k].reshape(nc, -1).T
            raw = raw - p @ (p.conj().T @ raw)
            q, _ = np.linalg.qr(raw)
            c_orth_np[k] = q.T.reshape(nc, ns, nmu)
        theta = np.arccos(0.72)
        c_mid_np = np.cos(theta) * c_prev_np + np.sin(theta) * c_orth_np
        X_mid = _host(kern(
            _put(A_prev_np, bse_sh), _put(c_mid_np, c_sh),
            _put(c_prev_np, c_sh), _put(X0_cold_np, bse_sh)))
        np.testing.assert_allclose(X_mid, X0_cold_np, atol=1e-14)

        # (c) Synthetic H2--like negative-gap, 2-sector symmetry-switching TDA problem on
        #     G(0,0,0) -> X(0.4,0,0) -> M(0.4,0.4,0) (|dQ|=0.4 > 0.15) AND dense smooth path
        #     (|dQ|=0.05 <= 0.15) with a sector crossing!
        kgrid = (2, 2, 1)
        nk2, nc2, nv2, ns2, nmu2 = 4, 2, 2, 1, 8
        nQ = 4
        # Two decoupled sectors in (c, v): sector 0 (c=0, v=0) vs sector 1 (c=1, v=1)
        # via diagonal W=0, V=0? Add small nonzero V & W that respect sector decoupling
        # (even/odd centroids) so sector trapping WOULD occur if seed had 0 overlap with sector 1!
        pc_path = np.zeros((nQ, nk2, nc2, ns2, nmu2), dtype=np.complex128)
        pv = np.zeros((nk2, nv2, ns2, nmu2), dtype=np.complex128)
        for k in range(nk2):
            # Sector 0 lives on centroids 0..3, Sector 1 on centroids 4..7
            pc_path[:, k, 0, 0, :4] = 0.5
            pc_path[:, k, 1, 0, 4:] = 0.5
            pv[k, 0, 0, :4] = 0.5
            pv[k, 1, 0, 4:] = 0.5
        # Negative head-shifted gap: at Q0 sector 0 is lowest (-0.12 Ry), at Q1..Q3 sector 1 drops to -0.18 Ry!
        ec_path = np.zeros((nQ, nk2, nc2), dtype=np.float64)
        ec_path[0, :, 0] = -0.10
        ec_path[0, :, 1] = +0.05
        ec_path[1:, :, 0] = -0.04
        ec_path[1:, :, 1] = -0.16
        ev = np.full((nk2, nv2), 0.02, dtype=np.float64)  # ec - ev < 0 (negative TDA root!)
        V_path = np.zeros((nQ, nmu2, nmu2), dtype=np.complex128)
        for iq in range(nQ):
            # Block-diagonal exchange preserving the two symmetry sectors
            V_path[iq, :4, :4] = 0.01 * np.eye(4)
            V_path[iq, 4:, 4:] = 0.01 * np.eye(4)
        W_R = np.zeros((nmu2, nmu2) + kgrid, dtype=np.complex128)
        W_R[:4, :4, 0, 0, 0] = 0.02 * np.eye(4)
        W_R[4:, 4:, 0, 0, 0] = 0.02 * np.eye(4)
        W_q0 = np.fft.fftn(W_R, axes=(2, 3, 4), norm="ortho")[:, :, 0, 0, 0]

        put = lambda a, spec: _put(a, NamedSharding(mesh, spec))
        operands = (
            put(pc_path, P(None, None, None, None, "x")),
            put(pc_path, P(None, None, None, None, "y")),
            put(ec_path, P()),
            put(V_path, P(None, "x", "y")),
            put(pv, P(None, None, None, "x")),
            put(pv, P(None, None, None, "y")),
            put(ev, P()),
            put(W_R, P("x", "y", None, None, None)),
        )
        # Coarse path (|dQ|=0.4 > 0.15) AND dense smooth path (|dQ|=0.05 <= 0.15)
        for qpath in (
            np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.4, 0.0], [0.0, 0.4, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.10, 0.0, 0.0], [0.15, 0.0, 0.0]]),
        ):
            s_cold = exb.build_path_solver_davidson(
                mesh, *kgrid, nc2, nv2, nc2, nv2, n_eig=1, max_iter=80,
                tol_mev=1e-4, W_q0=W_q0, warm_start=False, Qpath=qpath)
            s_warm = exb.build_path_solver_davidson(
                mesh, *kgrid, nc2, nv2, nc2, nv2, n_eig=1, max_iter=80,
                tol_mev=1e-4, W_q0=W_q0, warm_start=True, Qpath=qpath)
            ev_cold = _host(s_cold(*operands)[0]) * exb.RY2EV
            ev_warm = _host(s_warm(*operands)[0]) * exb.RY2EV
            np.testing.assert_allclose(ev_warm, ev_cold, atol=1e-9)
            # Confirm negative ground-state root was actually found (not trapped in excited sector!)
            assert float(ev_warm[1, 0]) < float(ev_warm[0, 0]) - 0.5


# ---------------------------------------------------------------------------
# 2. P0 #2 & P1 #4 — Q-local shard_map in fh_interp + zero loop collectives + active_R fusion
# ---------------------------------------------------------------------------
def test_w10_htransform_q_local_shard_map_zero_loop_collectives_and_parity():
    from bandstructure import fh_interp
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rng = np.random.default_rng(202610)
    kgrid = (2, 2, 2)
    nk, states, nb_keep, rank = 8, 6, 4, 24
    # Build orthonormal C_k (nk, states, rank)
    C_list = []
    for _ in range(nk):
        M = rng.standard_normal((rank, states)) + 1j * rng.standard_normal((rank, states))
        C_list.append(np.linalg.qr(M)[0].T)
    C_np = np.stack(C_list, axis=0)
    # Well-separated bands so active [0, 4) vs guard [4, 6) is unambiguous
    E_np = (np.linspace(-2.0, -0.3, states)[:, None]
            + 0.04 * rng.standard_normal((states, nk)))
    E_np = np.sort(E_np, axis=0)

    coeff_x = NamedSharding(mesh, P(None, None, "x"))
    rep = NamedSharding(mesh, P())
    c_dev = _put(C_np, coeff_x)
    e_dev = _put(E_np, rep)

    # (a) Small-grid IFFT fast path (<1e-14 vs numpy ifftn) & gated active_R on-device vs host-spill
    fH_dev, params_dev, f_eps_dev, act_dev = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh, active_band_range=(0, nb_keep),
        keep_active_on_device=True)
    assert isinstance(act_dev, jax.Array)
    fH_spl, params_spl, f_eps_spl, act_spl = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh, active_band_range=(0, nb_keep),
        keep_active_on_device=False)
    assert not isinstance(act_spl, jax.Array)
    from common.collectives import restore_from_host
    act_spl_restored = restore_from_host(act_spl)
    np.testing.assert_allclose(_host(fH_dev), _host(fH_spl), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(_host(act_dev), _host(act_spl_restored), atol=1e-14, rtol=1e-14)
    assert params_dev == params_spl

    # Direct numpy ifftn reference check on fH_R and active_R
    f_np = _host(f_eps_dev).T
    fH_k_ref = np.einsum("kim,ki,kin->kmn", C_np, f_np, np.conj(C_np))
    fH_R_ref = np.fft.ifftn(
        fH_k_ref.reshape(kgrid + (rank, rank)), axes=(0, 1, 2), norm="backward"
    ).reshape(nk, rank, rank)
    np.testing.assert_allclose(_host(fH_dev), fH_R_ref, atol=1e-13, rtol=1e-13)

    # (b) HLO verification: ZERO all-reduce / all-gather inside while loops for q-local shard_map!
    node_frac = rng.random((rank, 3))
    lat = np.eye(3) * 8.0
    B_at_mu = NodalInterp(
        _put(np.zeros((nk, states, rank), dtype=np.complex128),
             NamedSharding(mesh, P(None, None, ("x", "y")))),
        node_frac, lat, 3, 1)
    ws_table = fh_interp.node_pair_table(B_at_mu, kgrid, mesh)
    ws_code = ws_table["code"]
    nq_pad = 8
    k_batch = _put(rng.random((nq_pad, 3)) - 0.5, rep)
    valid_m = _put(np.array([True] * 6 + [False] * 2), rep)
    cols = _put(fh_interp.start_columns(rank, states), rep)
    fp_dev = _put(np.array(params_dev, dtype=np.float64), rep)

    # Plain fused q-batched kernel HLO
    k_plain = fh_interp._kpath_batch_kernel(
        mesh, "q-batched", kgrid, ws_table, states, nb_keep,
        use_active=False, active_on_device=False, n_qp_corrected=nb_keep,
        return_coeffs=True)
    exe_plain = k_plain.lower(k_batch, fH_dev, ws_code, c_dev, cols, fp_dev, valid_m).compile()
    hlo_plain = exe_plain.as_text()
    assert _while_body_collectives(hlo_plain) == [], _while_body_collectives(hlo_plain)
    assert "cholesky" not in hlo_plain.lower()

    # Fused active_R-on-device q-batched kernel HLO
    k_act = fh_interp._kpath_batch_kernel(
        mesh, "q-batched", kgrid, ws_table, states, nb_keep,
        use_active=True, active_on_device=True, n_qp_corrected=nb_keep,
        return_coeffs=True)
    exe_act = k_act.lower(k_batch, fH_dev, act_dev, ws_code, c_dev, cols, fp_dev, valid_m).compile()
    hlo_act = exe_act.as_text()
    assert _while_body_collectives(hlo_act) == [], _while_body_collectives(hlo_act)

    # (c) End-to-end h_transform parity: active on-device fused vs face route vs spilled!
    kpath_frac = jnp.asarray(rng.random((6, 3)) - 0.5)
    x_path = np.linspace(0.0, 1.0, 6)
    kpath_data = (kpath_frac, x_path, np.array([0, 5]), ["G", "X"], [0])
    meta = SimpleNamespace(nkx=2, nky=2, nkz=2)
    wfn = SimpleNamespace(nelec=2, efermi=-1.0)

    res_fused = fh_interp.h_transform(
        meta, c_dev, e_dev, wfn, kpath_data, lambda *a, **k: None, mesh,
        band_start=0, n_return_bands=nb_keep, return_coeffs=True, B_at_mu=B_at_mu)
    # Compare against spilled 2-pass by forcing keep_active_on_device=False via direct kernel run
    k_spilled = fh_interp._kpath_batch_kernel(
        mesh, "q-batched", kgrid, ws_table, states, nb_keep,
        use_active=True, active_on_device=False, n_qp_corrected=nb_keep,
        return_coeffs=True)
    k_pad_np = (np.asarray(kpath_frac) + 0.5) % 1.0 - 0.5
    k_pad_dev = _put(np.pad(k_pad_np, ((0, 2), (0, 0))), rep)
    v_p1, vec_p1, _, _ = k_spilled(k_pad_dev, fH_dev, ws_code, c_dev, cols)
    act_fn = fh_interp._active_kpath_kernel(
        mesh, "q-batched", ws_table, nb_keep, states, nb_keep, True)
    act_res = act_fn(k_pad_dev, v_p1, vec_p1, act_dev, ws_code)
    post_fn = fh_interp._post_kpath_kernel(mesh, states, nb_keep, True, True)
    e_spilled, inv_sp, diag_sp, _ = post_fn(
        (act_res[0],), (act_res[1:-1],), (act_res[-1],), fp_dev, 6)
    e_fused_abs = _host(res_fused["energies_sorted"]) + res_fused["energy_reference_ry"]
    np.testing.assert_allclose(e_fused_abs, _host(e_spilled), atol=1e-13, rtol=1e-13)
    assert float(_host(inv_sp)) <= fh_interp.NEWTON_RESIDUAL_MAX


# ---------------------------------------------------------------------------
# 3. P0 #2 — bse_setup q-local shard_map parity & zero loop collectives
# ---------------------------------------------------------------------------
def test_w10_bse_setup_q_local_shard_map_zero_loop_collectives_and_parity():
    from bandstructure import bse_setup
    from ffi.fft import xla_reference
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rep = NamedSharding(mesh, P())
    coeff_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    rng = np.random.default_rng(303)
    nk, nb, rank, logical = 1, 5, 16, 12
    target = rng.standard_normal((nk, nb, logical)) + 1j * rng.standard_normal((nk, nb, logical))
    coeff = _put(np.eye(rank, dtype=np.complex128)[None, :nb], coeff_sh)
    basis = NodalInterp(
        coeff, np.zeros((rank, 3)), np.eye(3) * 5.0, 3, 1,
        target=_put(target, coeff_sh), target_frac=np.zeros((logical, 3)))
    enk = _put(np.arange(-3.0, 2.0, dtype=np.float64)[:, None], rep)
    q_list = rng.random((8, 3)) - 0.5

    with xla_reference():
        out_q = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            q_list=q_list, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True, use_low_mem_eigh=False)
        out_face = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            q_list=q_list, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True, use_low_mem_eigh=True)
        # Also verify uniform fine-grid WS-FFT path parity
        out_grid_q = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            kgrid_fine=(2, 2, 2), band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True, use_low_mem_eigh=False)
        out_grid_f = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            kgrid_fine=(2, 2, 2), band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True, use_low_mem_eigh=True)

    np.testing.assert_allclose(_host(out_q.enk_full), _host(out_face.enk_full), atol=1e-13)
    np.testing.assert_allclose(_host(out_q.psi_rmu_Y), _host(out_face.psi_rmu_Y), atol=1e-12)
    np.testing.assert_allclose(_host(out_grid_q.enk_full), _host(out_grid_f.enk_full), atol=1e-13)
    np.testing.assert_allclose(_host(out_grid_q.psi_rmu_Y), _host(out_grid_f.psi_rmu_Y), atol=1e-12)

    # Verify compiled q-batched executables in _COMPILED_CACHE have ZERO while-loop collectives
    from bandstructure import fh_interp
    checked_bse_hlo = 0
    for ckey, (exe, _bytes) in fh_interp._COMPILED_CACHE.items():
        if (isinstance(ckey, tuple) and len(ckey) >= 1 and isinstance(ckey[0], tuple)
                and len(ckey[0]) == 2 and ckey[0][1] == "q-batched"
                and isinstance(ckey[0][0], tuple)
                and ckey[0][0][0] in ("bse_setup_chunk", "bse_setup_grid_chunk")):
            hlo = exe.as_text()
            assert _while_body_collectives(hlo) == [], _while_body_collectives(hlo)
            assert "cholesky" not in hlo.lower()
            checked_bse_hlo += 1
    assert checked_bse_hlo >= 2


# ---------------------------------------------------------------------------
# 4. P0 #3 — Galerkin basis caching path resolution & collision safety
# ---------------------------------------------------------------------------
def test_w10_galerkin_basis_cache_path_keying_and_invalidation(tmp_path):
    from bandstructure.fh_interp import GALERKIN_BASIS_FILE, galerkin_basis_cache_path

    # Fresh writable dir -> galerkin_dft.h5
    p1 = galerkin_basis_cache_path(str(tmp_path), (0, 20))
    assert p1 == str(tmp_path / GALERKIN_BASIS_FILE)

    # Write a stub galerkin_dft.h5 with band_range = [0, 24] (4 guard bands)
    with h5py.File(p1, "w") as f:
        f.create_dataset("galerkin_band_range", data=np.array([0, 24], dtype=np.int32))

    # Matching band range [0, 24] reuses galerkin_dft.h5
    assert galerkin_basis_cache_path(str(tmp_path), (0, 24)) == p1
    # Different band range [0, 20] avoids clobbering and keys by band range
    p_other = galerkin_basis_cache_path(str(tmp_path), (0, 20))
    assert p_other == str(tmp_path / "galerkin_dft_b0-20.h5")

    # Downfold subset keys distinctly & deterministically
    p_df1 = galerkin_basis_cache_path(str(tmp_path), (0, 20), centroid_subset_idx=[0, 2, 5])
    p_df2 = galerkin_basis_cache_path(str(tmp_path), (0, 20), centroid_subset_idx=[0, 2, 5])
    p_df3 = galerkin_basis_cache_path(str(tmp_path), (0, 20), centroid_subset_idx=[0, 3, 5])
    assert p_df1 == p_df2 and p_df1 != p_df3
    assert "_df" in os.path.basename(p_df1)

    # Read-only directory with no matching cache returns None
    ro_dir = tmp_path / "ro_input"
    ro_dir.mkdir()
    os.chmod(ro_dir, 0o555)
    try:
        if not os.access(ro_dir, os.W_OK):
            assert galerkin_basis_cache_path(str(ro_dir), (0, 20)) is None
    finally:
        os.chmod(ro_dir, 0o755)

    # Confirm both exciton_bands.py and vq_interp.py wire basis_path="auto"
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in ("src/bse/exciton_bands.py", "src/bse/vq_interp.py"):
        text = open(os.path.join(repo, rel), encoding="utf-8").read()
        assert 'basis_path="auto"' in text


# ---------------------------------------------------------------------------
# 5. P1 #6 — Persistent WS disk cache + admit_node_route analytic fast path
# ---------------------------------------------------------------------------
def test_w10_ws_disk_cache_and_admit_node_route_analytic_fast_path(tmp_path, monkeypatch):
    from bandstructure import fh_interp
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rng = np.random.default_rng(77)
    nk, rank, t_car = 8, 16, 20
    c_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    B = NodalInterp(
        _put(np.zeros((nk, 4, rank), dtype=np.complex128), c_sh),
        rng.random((rank, 3)), np.eye(3) * 7.5, 3, 1,
        target=_put(np.zeros((nk, 4, t_car), dtype=np.complex128), c_sh),
        target_frac=rng.random((t_car, 3)))

    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(tmp_path))
    fh_interp._NODE_TABLES.clear()
    tab1 = fh_interp.node_pair_table(B, (2, 2, 2), mesh)
    ws_files = list((tmp_path / "ws_code_tables").glob("ws_*.npz"))
    assert len(ws_files) == 1

    # Second call with cleared RAM cache MUST hit disk cache without calling pair_ws_local_codes!
    fh_interp._NODE_TABLES.clear()
    monkeypatch.setattr(
        fh_interp, "pair_ws_local_codes",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should have hit WS disk cache")))
    tab2 = fh_interp.node_pair_table(B, (2, 2, 2), mesh)
    np.testing.assert_array_equal(_host(tab1["code"]), _host(tab2["code"]))
    np.testing.assert_array_equal(_host(tab1["target_code"]), _host(tab2["target_code"]))
    np.testing.assert_array_equal(tab1["weights"], tab2["weights"])
    np.testing.assert_array_equal(tab1["img"], tab2["img"])
    np.testing.assert_array_equal(tab1["valid"], tab2["valid"])

    # Analytic fast path in admit_node_route (>4x headroom skips compile_and_price / agreed_chunk!)
    from runtime import aot_memory
    cp_calls = []
    orig_cp = fh_interp.compile_and_price
    monkeypatch.setattr(
        fh_interp, "compile_and_price",
        lambda *a, **k: (cp_calls.append(1), orig_cp(*a, **k))[1])
    monkeypatch.setattr(
        aot_memory, "agreed_chunk",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("agreed_chunk should be skipped")))
    rep = NamedSharding(mesh, P())
    x = _put(np.ones((4,), dtype=np.float64), rep)

    def _prog(_route):
        @jax.jit
        def _f(v):
            return v * 2.0
        return _f

    route, fn = fh_interp.admit_node_route(
        "test_analytic_fast", _prog, (x,), rank=16, mesh_xy=mesh,
        cache_key=("test_analytic_fast_key", 1), analytic_bytes=1024.0)
    assert route == "q-batched"
    assert len(cp_calls) == 0
    assert hasattr(fn, "out_info")
    np.testing.assert_allclose(_host(fn(x)), np.full((4,), 2.0))
    # Repeat call hits _COMPILED_CACHE directly (exact same executable object)
    route2, fn2 = fh_interp.admit_node_route(
        "test_analytic_fast", _prog, (x,), rank=16, mesh_xy=mesh,
        cache_key=("test_analytic_fast_key", 1), analytic_bytes=1024.0)
    assert route2 == "q-batched" and fn2 is fn


# ---------------------------------------------------------------------------
# 6. P2 #7 — Chunked pair_ws_embed scatter exact parity (<1e-15)
# ---------------------------------------------------------------------------
def test_w10_batched_pair_ws_embed_parity(monkeypatch):
    from common import ws_images
    from runtime import tiles

    rng = np.random.default_rng(555)
    for kgrid, fine_grid, sys_dim, tile_cap in (
        ((2, 2, 2), (4, 4, 4), 3, 64 * 1024 * 1024),   # single-chunk fast path
        ((3, 3, 3), (6, 6, 6), 3, 16 * 1024),            # forced multi-chunk path
        ((4, 4, 1), (8, 8, 1), 2, 8 * 1024),             # 2D slab multi-chunk
    ):
        m, n = 11, 13
        n_c = int(np.prod(kgrid))
        lat = np.array([[6.0, 0.5, 0.0], [0.0, 5.5, 0.0], [0.0, 0.0, 12.0]])
        pos_a = rng.random((m, 3))
        pos_b = rng.random((n, 3))
        images_full = ws_images.pair_ws_images(
            kgrid, lat, np.concatenate([pos_a, pos_b], axis=0), sys_dim)
        # Rectangular block: pos = pos_a, pos_b = pos_b using full candidate table
        images = dict(images_full, pos=pos_a)
        W_R = rng.standard_normal((m, n) + kgrid) + 1j * rng.standard_normal((m, n) + kgrid)
        W_flat = W_R.reshape(m, n, n_c)

        # Brute-force exact reference (one class at a time in NumPy)
        ref = np.zeros((m, n) + fine_grid, dtype=np.complex128)
        r_diff = pos_a[:, None, :] - pos_b[None, :, :]
        img = np.asarray(images["img"])
        val = np.asarray(images["valid"])
        metric = lat @ lat.T
        tol_b2 = float(images["tol"])
        for c in range(n_c):
            d = img[c][None, None, :, :] + r_diff[:, :, None, :]
            d2 = np.einsum("ijka,ab,ijkb->ijk", d, metric, d)
            d2 = np.where(val[c][None, None, :], d2, np.inf)
            dmin = np.min(d2, axis=2, keepdims=True)
            tie = (d2 <= dmin + tol_b2) & val[c][None, None, :]
            wt = tie / np.maximum(np.sum(tie, axis=2, keepdims=True), 1.0)
            for k in range(img.shape[1]):
                if not val[c, k]:
                    continue
                ix, iy, iz = (int(img[c, k, a]) % fine_grid[a] for a in range(3))
                ref[:, :, ix, iy, iz] += W_flat[:, :, c] * wt[:, :, k]

        monkeypatch.setattr(tiles, "TILE_BYTES", tile_cap)
        got = np.asarray(ws_images.pair_ws_embed(
            jnp.asarray(W_R), images, fine_grid, pos_b=pos_b))
        np.testing.assert_allclose(got, ref, atol=1e-14, rtol=1e-14)


# ---------------------------------------------------------------------------
# 7. P2 #7 — vq_interp fused shard_map, batched refit Z, and bse_io pair kernels
# ---------------------------------------------------------------------------
def test_w10_vq_interp_and_bse_io_fused_parity():
    from bse import bse_io, vq_interp

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(909)

    # (a) _refit_batched_z_kernel parity vs loop over _refit_chunk_kernels
    b_q, nk, nb, n_band, ns, n_mu, rank, r_car = 3, 4, 5, 3, 2, 8, 12, 16
    basis_chunk = jnp.asarray(
        rng.standard_normal((rank, ns * r_car)) + 1j * rng.standard_normal((rank, ns * r_car)))
    psi_n = jnp.asarray(
        rng.standard_normal((nk, n_band, ns * r_car))
        + 1j * rng.standard_normal((nk, n_band, ns * r_car)))
    c_m_stack = jnp.asarray(
        rng.standard_normal((b_q, nk, rank, nb)) + 1j * rng.standard_normal((b_q, nk, rank, nb)))
    X4_stack = jnp.asarray(
        rng.standard_normal((b_q, nk, nb, n_band, n_mu))
        + 1j * rng.standard_normal((b_q, nk, nb, n_band, n_mu)))

    psi_m_fn, z_part_fn = vq_interp._refit_chunk_kernels(nk, nb, ns, n_mu, rank, n_band, r_car)
    ref_ht = jnp.stack([
        z_part_fn(psi_m_fn(c_m_stack[j], basis_chunk), psi_n, X4_stack[j])
        for j in range(b_q)], axis=0)
    got_ht = vq_interp._refit_batched_z_kernel(
        nk, nb, ns, n_mu, rank, n_band, r_car, stored=False)(
        c_m_stack, basis_chunk, psi_n, X4_stack)
    np.testing.assert_allclose(np.asarray(got_ht), np.asarray(ref_ht), atol=1e-13, rtol=1e-13)

    psi_stored = jnp.asarray(
        rng.standard_normal((nk, nb, ns, r_car)) + 1j * rng.standard_normal((nk, nb, ns, r_car)))
    kqs_stack = jnp.asarray(rng.integers(0, nk, size=(b_q, nk), dtype=np.int32))
    ref_st = jnp.stack([
        z_part_fn(psi_stored[kqs_stack[j]], psi_n, X4_stack[j])
        for j in range(b_q)], axis=0)
    got_st = vq_interp._refit_batched_z_kernel(
        nk, nb, ns, n_mu, rank, n_band, r_car, stored=True)(
        kqs_stack, psi_stored, psi_n, X4_stack)
    np.testing.assert_allclose(np.asarray(got_st), np.asarray(ref_st), atol=1e-13, rtol=1e-13)

    # (b) bse_io fused _pad_max_pair_fn and _bgw_slab_pair_fn + _mesh_key cache reuse
    bse_sh = NamedSharding(mesh2, P(None, "x", "y", None))
    X_np = rng.standard_normal((3, 6, 6, 4)) + 1j * rng.standard_normal((3, 6, 6, 4))
    Y_np = rng.standard_normal((3, 6, 6, 4)) + 1j * rng.standard_normal((3, 6, 6, 4))
    X_d, Y_d = _put(X_np, bse_sh), _put(Y_np, bse_sh)
    bx, by = _host(bse_io._pad_max_pair_fn(mesh2, 4, 4)(X_d, Y_d))
    np.testing.assert_allclose(bx, float(_host(bse_io._pad_max_fn(mesh2, 4, 4)(X_d))), atol=1e-15)
    np.testing.assert_allclose(by, float(_host(bse_io._pad_max_fn(mesh2, 4, 4)(Y_d))), atol=1e-15)
    yp, yn = bse_io._bgw_slab_pair_fn(mesh2, 4, 6)(Y_d)
    np.testing.assert_array_equal(_host(yp), _host(bse_io._bgw_slab_fn(mesh2, 4, 6, negate=False)(Y_d)))
    np.testing.assert_array_equal(_host(yn), _host(bse_io._bgw_slab_fn(mesh2, 4, 6, negate=True)(Y_d)))
    mesh2_clone = Mesh(mesh2.devices, mesh2.axis_names)
    assert bse_io._bgw_slab_pair_fn(mesh2_clone, 4, 6) is bse_io._bgw_slab_pair_fn(mesh2, 4, 6)

    # (c) vq_interp.prepare_coarse fused q-local shard_map parity (2x2 vs 1x1 reference)
    mesh1 = _mesh_1x1()
    nq_c, n_mu_c, ngk_c = 4, 8, 5
    qfr = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]])
    gmill = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int32).T
    millers_all = np.broadcast_to(gmill[None], (nq_c, 3, ngk_c)).copy()
    zg_np = (rng.standard_normal((nq_c, n_mu_c, ngk_c))
             + 1j * rng.standard_normal((nq_c, n_mu_c, ngk_c)))
    # Positive-definite Hermitian overlap C_q per q
    A_c = (rng.standard_normal((nq_c, n_mu_c, n_mu_c))
           + 1j * rng.standard_normal((nq_c, n_mu_c, n_mu_c))) / np.sqrt(n_mu_c)
    C_np = np.einsum("qik,qjk->qij", A_c, A_c.conj()) + 0.1 * np.eye(n_mu_c)[None]

    class _MockZG:
        def read_q_slab(self, q0, count, *, sharding):
            return _put(zg_np[q0:q0 + count], sharding)

    lat_s = np.diag([6.0, 6.0, 20.0])
    bvec_s = 2.0 * np.pi * np.linalg.inv(lat_s).T
    zx_stub = {
        "nq": nq_c, "n_mu": n_mu_c, "n_mu_logical": n_mu_c, "ngkmax": ngk_c,
        "ngk": np.full((nq_c,), ngk_c, dtype=np.int32),
        "qfr": qfr, "bvec": bvec_s, "celvol": float(np.linalg.det(lat_s)),
        "L_z": 20.0, "zeta_cutoff": 2.0,
        "gvec": millers_all, "rmu_frac": rng.random((n_mu_c, 3)),
        "ZG": _MockZG(),
    }
    C_2 = _put(C_np, NamedSharding(mesh2, P(None, "x", "y")))
    C_1 = _put(C_np, NamedSharding(mesh1, P(None, "x", "y")))
    p2 = vq_interp.prepare_coarse(
        zx_stub, C_2, mesh2, alpha=0.35, eps_tik=1e-4, q_chunk=4,
        distrib_la_batched_route="auto", keep_host_mirrors=True)
    p1 = vq_interp.prepare_coarse(
        zx_stub, C_1, mesh1, alpha=0.35, eps_tik=1e-4, q_chunk=4,
        distrib_la_batched_route="auto", keep_host_mirrors=True)
    np.testing.assert_allclose(p2["S"], p1["S"], atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(_host(p2["V_SRc"]), _host(p1["V_SRc"]), atol=1e-13, rtol=1e-13)
    F2 = np.concatenate([p2["Fch"][k] for k in sorted(p2["Fch"])], axis=2)
    F1 = np.concatenate([p1["Fch"][k] for k in sorted(p1["Fch"])], axis=2)
    np.testing.assert_allclose(F2, F1, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 8. P0 #11 & P0 #13 — 10k-band de-replication (fh_interp 2D SUMMA/SlabIO & orbital streaming)
# ---------------------------------------------------------------------------
def test_w10_10k_band_dereplication_fh_interp_and_orbital(tmp_path, monkeypatch):
    from bandstructure import fh_interp, orbital
    from file_io import qp_wfn
    from isdf.galerkin import NodalInterp
    from symmetry_maps import unfold_file_wedge_polar_matrix

    mesh2 = _mesh_2x2()
    mesh1 = _mesh_1x1()
    rng = np.random.default_rng(10000)

    # (a) build_fH_R 2D SUMMA + distributed receipt vs 1D path (with active_band_range AND backmap!)
    kgrid = (2, 2, 2)
    nk, nb, rank, t_car = 8, 6, 16, 12
    C_list, T_list = [], []
    for _ in range(nk):
        M = rng.standard_normal((rank, nb)) + 1j * rng.standard_normal((rank, nb))
        C_list.append(np.linalg.qr(M)[0].T)
        T_list.append(rng.standard_normal((nb, t_car)) + 1j * rng.standard_normal((nb, t_car)))
    C_np = np.stack(C_list, axis=0)
    T_np = np.stack(T_list, axis=0)
    E_np = np.sort(np.linspace(-2.0, -0.2, nb)[:, None] + 0.03 * rng.standard_normal((nb, nk)), axis=0)

    coeff_x = NamedSharding(mesh2, P(None, None, "x"))
    rep2 = NamedSharding(mesh2, P())
    c_dev = _put(C_np, coeff_x)
    t_dev = _put(T_np, coeff_x)
    e_dev = _put(E_np, rep2)

    fH_1d, p1, fe1, act_1d = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh2, active_band_range=(0, 4),
        keep_active_on_device=True, use_2d_summa=False)
    fH_2d, p2, fe2, act_2d = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh2, active_band_range=(0, 4),
        keep_active_on_device=True, use_2d_summa=True)
    assert p1 == p2
    np.testing.assert_allclose(_host(fH_2d), _host(fH_1d), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(_host(act_2d), _host(act_1d), atol=1e-13, rtol=1e-13)

    fH_bm1, _, _, _, L_1d = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh2, backmap=t_dev, use_2d_summa=False)
    fH_bm2, _, _, _, L_2d = fh_interp.build_fH_R(
        c_dev, e_dev, kgrid, mesh2, backmap=t_dev, use_2d_summa=True)
    np.testing.assert_allclose(_host(fH_bm2), _host(fH_bm1), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(_host(L_2d), _host(L_1d), atol=1e-13, rtol=1e-13)

    # (b) resolve_qp_hamiltonian_state SlabIO P(None,'x','y') + 2D panel_matmul parity
    nb_qp = 4
    U_np = np.zeros((nk, nb_qp, nb_qp), dtype=np.complex128)
    for k in range(nk):
        M = rng.standard_normal((nb_qp, nb_qp)) + 1j * rng.standard_normal((nb_qp, nb_qp))
        U_np[k] = np.linalg.qr(M)[0]
    E_qp_np = E_np[:nb_qp].T + 0.05
    kpts_crys = np.stack(
        np.meshgrid(np.arange(2) / 2, np.arange(2) / 2, np.arange(2) / 2, indexing="ij"),
        axis=-1).reshape(-1, 3)

    rot_h5 = tmp_path / "qp_wfn_rotations.h5"
    with h5py.File(rot_h5, "w") as h5:
        h5.create_dataset("U_mnk", data=U_np)
        h5.create_dataset("E_qp_nk_rydberg", data=E_qp_np)
        h5.create_dataset("band_range", data=np.array([0, nb_qp], dtype=np.int64))
        h5.create_dataset("kpoints_crys", data=kpts_crys)
        h5.create_dataset("kgrid", data=np.array(kgrid, dtype=np.int64))
        h5.create_dataset("kirr_to_kfull", data=np.arange(nk, dtype=np.int64))

    wfn_stub = SimpleNamespace(nelec=2)
    sym_stub = SimpleNamespace(unfolded_kpts=kpts_crys)
    meta_stub = SimpleNamespace(kgrid=kgrid)
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)
    monkeypatch.setattr(qp_wfn, "authenticate_qp_rotations_source_wfn", lambda *a, **k: None)
    nodes2 = NodalInterp(
        _put(C_np, NamedSharding(mesh2, P(None, None, ("x", "y")))),
        rng.random((rank, 3)), np.eye(3) * 6.0, 3, 1,
        target=_put(T_np, NamedSharding(mesh2, P(None, None, ("x", "y")))),
        target_frac=rng.random((t_car, 3)))
    nodes1 = NodalInterp(
        _put(C_np, NamedSharding(mesh1, P())),
        nodes2.node_frac, nodes2.lattice_bohr, 3, 1,
        target=_put(T_np, NamedSharding(mesh1, P())),
        target_frac=nodes2.target_frac)
    logs2 = []
    c_qp2, e_qp2, cr2, n_qp2 = fh_interp.resolve_qp_hamiltonian_state(
        basis=SimpleNamespace(ctilde=c_dev, band_range=(0, nb)),
        enk_sigma=e_dev, sym=sym_stub, meta=meta_stub, wfn=wfn_stub,
        wfn_path="WFN.h5", qp_rotations_file=str(rot_h5),
        log_fn=logs2.append, nodes=nodes2)
    c_qp1, e_qp1, cr1, n_qp1 = fh_interp.resolve_qp_hamiltonian_state(
        basis=SimpleNamespace(ctilde=_put(C_np, NamedSharding(mesh1, P())), band_range=(0, nb)),
        enk_sigma=_put(E_np, NamedSharding(mesh1, P())),
        sym=sym_stub, meta=meta_stub, wfn=wfn_stub,
        wfn_path="WFN.h5", qp_rotations_file=str(rot_h5), nodes=nodes1)
    assert any("SlabIO" in line for line in logs2)
    assert cr2 == cr1
    np.testing.assert_allclose(_host(c_qp2), _host(c_qp1), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(_host(e_qp2), _host(e_qp1), atol=1e-14)
    np.testing.assert_allclose(_host(n_qp2.nodal), _host(n_qp1.nodal), atol=1e-13)
    np.testing.assert_allclose(_host(n_qp2.target), _host(n_qp1.target), atol=1e-13)

    # Non-unitary U_mnk must be refused on-device!
    bad_h5 = tmp_path / "bad_rot.h5"
    with h5py.File(bad_h5, "w") as h5:
        U_bad = U_np.copy()
        U_bad[0, 0, 0] += 0.25
        h5.create_dataset("U_mnk", data=U_bad)
        h5.create_dataset("E_qp_nk_rydberg", data=E_qp_np)
        h5.create_dataset("band_range", data=np.array([0, nb_qp], dtype=np.int64))
        h5.create_dataset("kpoints_crys", data=kpts_crys)
        h5.create_dataset("kgrid", data=np.array(kgrid, dtype=np.int64))
        h5.create_dataset("kirr_to_kfull", data=np.arange(nk, dtype=np.int64))
    with pytest.raises(ValueError, match="not unitary"):
        fh_interp.resolve_qp_hamiltonian_state(
            basis=SimpleNamespace(ctilde=c_dev, band_range=(0, nb)),
            enk_sigma=e_dev, sym=sym_stub, meta=meta_stub, wfn=wfn_stub,
            wfn_path="WFN.h5", qp_rotations_file=str(bad_h5))

    # (c) orbital.path_orbital_moments 2D-sharded 1-component streaming parity (with TRS!)
    nk_red = 3
    nb_orb = 6
    parents = np.zeros((nk_red, 3, nb_orb, nb_orb), dtype=np.complex128)
    for ik in range(nk_red):
        for a in range(3):
            A = rng.standard_normal((nb_orb, nb_orb)) + 1j * rng.standard_normal((nb_orb, nb_orb))
            parents[ik, a] = 0.5 * (A + A.conj().T)
    R0 = np.eye(3)
    R1 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # C4z
    R2 = -np.diag([1.0, -1.0, 1.0])  # TRS + mirror
    sym_orb = SimpleNamespace(
        nk_red=nk_red, nk_tot=nk,
        sym_mats_k=np.zeros((4, 3, 3), dtype=np.float64),
        irr_idx_k=np.array([0, 1, 1, 2, 0, 1, 2, 2], dtype=np.int32),
        sym_idx_k=np.array([0, 0, 1, 0, 2, 2, 1, 2], dtype=np.int32),
        cartesian_action=lambda rows, axial, time_odd: np.stack([R0, R1, R2])[np.asarray(rows)],
    )
    nq_p = 4
    kpath_p = rng.random((nq_p, 3)) - 0.5
    path_c_np = rng.standard_normal((nq_p, rank, nb_orb)) + 1j * rng.standard_normal((nq_p, rank, nb_orb))
    path_c = _put(path_c_np, NamedSharding(mesh2, P(("x", "y"), None, None)))
    e_path = np.sort(rng.uniform(-1.0, 1.0, (nq_p, nb_orb)), axis=1)
    B_orb = NodalInterp(
        _put(np.zeros((nk, nb_orb, rank), dtype=np.complex128),
             NamedSharding(mesh2, P(None, None, ("x", "y")))),
        rng.random((rank, 3)), np.eye(3) * 6.0, 3, 1)

    got_mom = orbital.path_orbital_moments(
        parents, sym_orb, slice(0, nb_orb), c_dev, path_c, kpath_p, kgrid,
        mesh2, e_path, 1e-6, B_at_mu=B_orb)
    # Independent reference using full-BZ unfold_file_wedge_polar_matrix
    from psp.orbital_response import orbital_moments
    vel_ref = _put(
        np.moveaxis(unfold_file_wedge_polar_matrix(sym_orb, parents), 1, 0), rep2)
    vp_ref = _host(orbital.interpolate_band_operator(
        vel_ref, c_dev, path_c, kpath_p, kgrid, mesh2, B_at_mu=B_orb))[:nq_p]
    ref_mom = np.asarray(orbital_moments(vp_ref, e_path, deps_tol_ry=1e-6)[0])
    np.testing.assert_allclose(got_mom, ref_mom, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 9. P1 #5 — exciton_bands --no-plot CLI flag + daemon matplotlib pre-import
# ---------------------------------------------------------------------------
def test_w10_exciton_bands_no_plot_flag_and_mpl_preimport():
    from ffi.fft import xla_reference

    with xla_reference():
        from bse import exciton_bands as exb

        ap = exb.build_parser()
        assert ap.parse_args(["-i", "cohsex.in"]).no_plot is False
        assert ap.parse_args(["-i", "cohsex.in", "--no-plot"]).no_plot is True

        exb._start_mpl_preimport()
        plt = exb._get_pyplot()
        assert hasattr(plt, "subplots")
        import matplotlib
        assert matplotlib.get_backend().lower() == "agg"
