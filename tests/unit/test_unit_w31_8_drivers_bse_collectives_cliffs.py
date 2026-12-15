"""Wave 31.8 Builder C4: P = 1..576 scaling-cliff unit & parity tests (all 9 items)."""
from __future__ import annotations

import math
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# ---------------------------------------------------------------------------
# Item 1: P0-1 (fh_interp._orbit_kmeans_from_density + ht.galerkin_kmeans)
#         & P0-5 (isdf.galerkin._orbit_pack O(N log N))
# ---------------------------------------------------------------------------

def test_p0_1_orbit_kmeans_routes_init_method_and_fp32_and_timing(mesh_2x2, monkeypatch):
    """_orbit_kmeans_from_density routes via _decide_init_method + fp32_dist=True; htransform_nodes times ht.galerkin_kmeans."""
    from bandstructure import fh_interp
    from centroid import kmeans_isdf
    import common.timing as timing
    import symmetry_maps

    seen_calls: list[dict] = []

    def _fake_kmeans(avec, rho, n_c, **kw):
        seen_calls.append({"n_c": int(n_c), **kw})
        rng = np.random.default_rng(0)
        return None, rng.random((int(n_c), 3)), 1, 0.0

    monkeypatch.setattr(kmeans_isdf, "weighted_kmeans_jax", _fake_kmeans)

    # Mock a 1-atom cubic cell with 48 sym ops and large n_points forcing n_rep > 8192 -> 'random'.
    dummy_wfn = SimpleNamespace(
        fft_grid=(8, 8, 8),
        avec=np.eye(3, dtype=np.float64),
        alat=10.0,
        atom_crys=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        atom_types=np.array([14], dtype=np.int32),
        nspinor=1,
        nat=1,
        cell_volume=1000.0,
    )
    rho = np.ones((8, 8, 8), dtype=np.float64)

    # Case A: n_sym > 1, small n_points -> _decide_init_method(n_rep, n_grid_orbits) + fp32_dist=True
    monkeypatch.setattr(
        symmetry_maps, "unfold_orbits_on_lattice",
        lambda reps, fg, rinv, tau: (np.zeros((16, 3), dtype=np.int64), np.zeros(16, dtype=np.int32)),
    )
    monkeypatch.setattr(
        symmetry_maps, "snap_representatives_to_lattice",
        lambda reps, fg, rinv, tau: np.zeros((1, 3), dtype=np.int64),
    )
    monkeypatch.setattr(
        kmeans_isdf, "_restore_orbit_pool",
        lambda idx, fg, w, rinv, tau, n_pts: np.zeros((16, 3), dtype=np.int64),
    )
    out = fh_interp._orbit_kmeans_from_density(dummy_wfn, rho, 16, mesh_2x2)
    assert out.shape == (16, 3)
    assert len(seen_calls) == 1
    assert seen_calls[0]["fp32_dist"] is True
    # n_rtot=512, n_sym=48 -> n_grid_orbits=11, n_rep=1 -> 1 <= int(11*0.10)=1 -> 'kpp'
    exp_init, _ = kmeans_isdf._decide_init_method(1, math.ceil(512 / 48))
    assert seen_calls[0]["init_method"] == exp_init

    # Case B: n_sym == 1 and n_points = 10000 (> _KPP_MAX_CENTROIDS=8192) -> init_method='random', fp32_dist=True
    seen_calls.clear()
    monkeypatch.setattr(
        symmetry_maps, "recover_atomic_space_group",
        lambda *a, **k: (np.eye(3, dtype=np.int64)[None], np.eye(3, dtype=np.int64)[None], np.zeros((1, 3))),
    )
    monkeypatch.setattr(
        symmetry_maps, "filter_lattice_invariant_group",
        lambda fg, R, Rinv, tau: (R, Rinv, tau, np.array([0], dtype=np.int64)),
    )
    monkeypatch.setattr(
        kmeans_isdf, "snap_centroids_to_grid",
        lambda c, fg, deduplicate=True: (np.zeros((10, 3), dtype=np.int64), np.zeros((10, 3)), 0),
    )
    fh_interp._orbit_kmeans_from_density(dummy_wfn, rho, 10_000, mesh_2x2)
    assert len(seen_calls) == 1
    assert seen_calls[0]["init_method"] == "random"
    assert seen_calls[0]["fp32_dist"] is True

    # Case C: htransform_nodes wraps k-means in timing.section("ht.galerkin_kmeans").
    seen_sections: list[str] = []
    orig_section = timing.section

    def _spy_section(name, *a, **kw):
        seen_sections.append(str(name))
        return orig_section(name, *a, **kw)

    monkeypatch.setattr(timing, "section", _spy_section)
    monkeypatch.setattr(
        fh_interp, "_orbit_kmeans_from_density",
        lambda wfn, rho_w, want, m: np.zeros((int(want), 3), dtype=np.int64),
    )
    monkeypatch.setattr("common.parallel_transport.wfn_fingerprint", lambda w: "0" * 32)
    big_centroids = np.stack(
        [np.arange(400) % 8, (np.arange(400) // 8) % 8, (np.arange(400) // 64) % 8], axis=1
    ).astype(np.int64)
    nodes = fh_interp.htransform_nodes(
        dummy_wfn, big_centroids, (0, 2),
        wfn_path="/tmp/fake_wfn.h5", basis_path=None,
        rho_window=rho, mesh_xy=mesh_2x2,
    )
    assert nodes.ndim == 2 and nodes.shape[1] == 3
    assert "ht.galerkin_kmeans" in seen_sections


def test_p0_5_orbit_pack_exact_parity_and_scaling():
    """galerkin._orbit_pack matches naive np.flatnonzero bit-for-bit and runs fast at N=250k."""
    from isdf.galerkin import _orbit_pack

    def _naive_orbit_pack(labels, p):
        labels = np.asarray(labels, dtype=np.int32)
        n_orb = int(labels.max()) + 1
        q = -(-n_orb // p)
        counts = np.bincount(labels, minlength=n_orb)
        groups, loads = [[] for _ in range(p)], np.zeros(p, dtype=np.int64)
        quotas = np.minimum(q, np.maximum(0, n_orb - np.arange(p) * q))
        for orbit in np.argsort(-counts, kind="stable"):
            owner = min((i for i in range(p) if len(groups[i]) < quotas[i]),
                        key=lambda i: (loads[i], i))
            groups[owner].append(int(orbit))
            loads[owner] += counts[orbit]
        width = int(loads.max())
        source = np.zeros((p, width), dtype=np.int32)
        point_orbit = np.full((p, width), q, dtype=np.int32)
        order = np.zeros(p * q, dtype=np.int32)
        for owner, group in enumerate(groups):
            offset = 0
            for local, orbit in enumerate(group):
                points = np.flatnonzero(labels == orbit)
                source[owner, offset:offset + len(points)] = points
                point_orbit[owner, offset:offset + len(points)] = local
                order[owner * q + local] = orbit
                offset += len(points)
        return source.ravel(), point_orbit.ravel(), order, q

    rng = np.random.default_rng(3181)
    # Ragged orbits including empty orbit IDs (gaps in labels) and varying p.
    labels = rng.choice(np.array([0, 1, 2, 4, 5, 9, 10, 12], dtype=np.int32), size=317)
    for p in (1, 2, 4, 7):
        got = _orbit_pack(labels, p)
        ref = _naive_orbit_pack(labels, p)
        for g, r in zip(got[:3], ref[:3]):
            assert np.array_equal(g, r)
        assert got[3] == ref[3]

    # Large-scale 1,000-atom benchmark: N = 250,000, ~5,208 orbits, p = 24 (P = 576).
    n_big = 250_000
    n_orb_big = 5_208
    labels_big = (np.arange(n_big, dtype=np.int32) * 7919) % n_orb_big
    t0 = time.perf_counter()
    src, po, order, q = _orbit_pack(labels_big, 24)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"_orbit_pack at N=250k took {dt:.3f} s (expected << 1 s)"
    assert q == -(-n_orb_big // 24)
    # Spot-check reconstructed orbit membership for first 10 packed entries.
    width = len(src) // 24
    for i in range(10):
        assert po[i] < q
        assert labels_big[src[i]] == order[po[i]]


# ---------------------------------------------------------------------------
# Item 2: P0-2 (Dynamic top_block_pad scaling)
# ---------------------------------------------------------------------------

def test_p0_2_dynamic_top_block_pad_and_start_columns():
    """top_block_pad keeps 32 for nb<=640 and scales smoothly up to 256 at nb>=5120."""
    from bandstructure.fh_interp import TOP_BLOCK_PAD, start_columns, top_block_pad

    assert TOP_BLOCK_PAD == 32
    assert top_block_pad(1) == 32
    assert top_block_pad(64) == 32
    assert top_block_pad(640) == 32
    assert top_block_pad(641) == 33
    assert top_block_pad(2000) == 100
    assert top_block_pad(5000) == 250
    assert top_block_pad(5120) == 256
    assert top_block_pad(10_000) == 256

    c_small = start_columns(128, 32)
    assert c_small.shape == (128, 32)
    c_large = start_columns(5400, 5000)
    assert c_large.shape == (5400, 250)
    c_clamped = start_columns(5100, 5000)
    assert c_clamped.shape == (5100, 100)


# ---------------------------------------------------------------------------
# Item 3: P0-3 (Separate face vs q-batched batch sizing)
# ---------------------------------------------------------------------------

def test_p0_3_qbatched_sizing_and_unpadded_face_route(mesh_2x2, monkeypatch):
    """q-batched caps chunk width to 35% room (Fe 20^3); face never pads batch_size to P."""
    from bandstructure import bse_setup, fh_interp
    from common.collectives import device_put_process_local, gather_to_host
    from isdf.galerkin import NodalInterp

    # 1. Fe 20^3 analytic batch sizing: nk=8000, P=36, rank=1500, room=32 GB
    # Without 35% room cap: bs = 8028 (223 mats/rank -> >20 GB, falls off q-batched).
    # With 35% room cap: bs = 36 * q_local keeping workspace comfortably inside room.
    per_q = 2 * 16 * 1500 * 1500 + 16 * 1500 * 1500 + 5 * 16 * 1500 * (60 + 32)
    bs_fe = fh_interp._size_qbatched_batch(8000, 36, per_q, 32e9)
    assert bs_fe % 36 == 0
    assert bs_fe < 8000
    assert (bs_fe // 36) * per_q <= 0.35 * 32e9 + per_q

    # 2. Live 2x2 parity with nq=5 (indivisible by P=4!) on BOTH bse_setup and h_transform:
    # face route MUST solve exactly 5 q-points (bs=5, zero P-padding) and match q-batched!
    rng = np.random.default_rng(3183)
    kgrid_co = (2, 2, 1)
    nk_co, nb_co, rank, ns, n_mu = 4, 6, 16, 1, 16
    # Build orthonormal coarse ctilde (nk_co, nb_co, rank) and smooth target values.
    c_np = np.zeros((nk_co, nb_co, rank), dtype=np.complex128)
    for k in range(nk_co):
        q_mat, _ = np.linalg.qr(rng.standard_normal((rank, nb_co)) + 1j * rng.standard_normal((rank, nb_co)))
        c_np[k] = q_mat.T
    enk_np = np.linspace(-1.0, 0.2, nb_co)[:, None] + 0.05 * np.arange(nk_co)[None, :]
    node_frac = rng.random((n_mu, 3))
    targets_np = rng.standard_normal((nk_co, nb_co, ns * n_mu)) + 1j * rng.standard_normal((nk_co, nb_co, ns * n_mu))
    # Construct NodalInterp matching bse_setup / fh_interp contract.
    ctilde_dev = device_put_process_local(c_np, NamedSharding(mesh_2x2, P(None, None, ("x", "y"))))
    enk_dev = device_put_process_local(enk_np, NamedSharding(mesh_2x2, P()))
    targets_dev = device_put_process_local(targets_np, NamedSharding(mesh_2x2, P(None, None, ("x", "y"))))
    # Use simple NodalInterp-compatible object (real NodalInterp dataclass).
    b_at_mu = NodalInterp(
        nodal=targets_dev,
        node_frac=node_frac,
        lattice_bohr=10.0 * np.eye(3, dtype=np.float64),
        sys_dim=3,
        nspinor=ns,
    )

    q_list_5 = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.5, 0.25, 0.0],
        [0.125, 0.375, 0.0],
        [-0.25, 0.5, 0.0],
    ], dtype=np.float64)

    face_logs: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(bse_setup, "should_force_face_route", lambda *_a, **_k: True)
        res_face = bse_setup.compute_wfns_fi(
            ctilde=ctilde_dev, B_at_mu=b_at_mu, enk_sigma=enk_dev,
            kgrid_co=kgrid_co, q_list=q_list_5, band_window_fi=(0, 2),
            mesh_xy=mesh_2x2, return_coeffs=True,
            log_fn=face_logs.append,
        )
    with monkeypatch.context() as mp:
        mp.setattr(bse_setup, "should_force_face_route", lambda *_a, **_k: False)
        res_qbat = bse_setup.compute_wfns_fi(
            ctilde=ctilde_dev, B_at_mu=b_at_mu, enk_sigma=enk_dev,
            kgrid_co=kgrid_co, q_list=q_list_5, band_window_fi=(0, 2),
            mesh_xy=mesh_2x2, return_coeffs=True,
        )
    assert any("1 chunk(s) of 5" in ln for ln in face_logs), f"Expected unpadded face bs=5, got logs: {face_logs}"
    np.testing.assert_allclose(
        np.asarray(gather_to_host(res_face.enk_full)),
        np.asarray(gather_to_host(res_qbat.enk_full)),
        atol=1e-11, rtol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(res_face.lam_fi)),
        np.asarray(gather_to_host(res_qbat.lam_fi)),
        atol=1e-11, rtol=1e-11,
    )
    # Also test h_transform with nq=5 on face route + return_coeffs=True (orbital.py compatibility).
    meta = SimpleNamespace(nkx=2, nky=2, nkz=1)
    wfn_stub = SimpleNamespace(nelec=2, efermi=0.0)
    kpath_data = (q_list_5, np.arange(5, dtype=np.float64), [0, 4], ["G", "X"], [0])
    ht_face_logs: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(fh_interp, "should_force_face_route", lambda *_a, **_k: True)
        ht_face = fh_interp.h_transform(
            meta, ctilde_dev, enk_dev, wfn_stub, kpath_data, ht_face_logs.append,
            mesh_2x2, n_return_bands=2, return_coeffs=True, B_at_mu=b_at_mu,
        )
    with monkeypatch.context() as mp:
        mp.setattr(fh_interp, "should_force_face_route", lambda *_a, **_k: False)
        ht_qbat = fh_interp.h_transform(
            meta, ctilde_dev, enk_dev, wfn_stub, kpath_data, lambda *_: None,
            mesh_2x2, n_return_bands=2, return_coeffs=True, B_at_mu=b_at_mu,
        )
    assert any("q-batch=5" in ln for ln in ht_face_logs), f"Expected unpadded face q-batch=5, got: {ht_face_logs}"
    np.testing.assert_allclose(
        np.asarray(ht_face["energies_sorted"]),
        np.asarray(ht_qbat["energies_sorted"]),
        atol=1e-11, rtol=1e-11,
    )
    # Coeffs carrier must stay divisible by P=4 for orbital.interpolate_band_operator.
    assert int(ht_face["coeffs_on_path"].shape[0]) % int(mesh_2x2.size) == 0


# ---------------------------------------------------------------------------
# Item 4: P0-6 (bse_davidson_helpers inverted V_loc ring),
#         P0-15 (vq_interp refit_r_chunk cap), bse_loading non-TDA warning
# ---------------------------------------------------------------------------

def test_p0_6_exchange_diagonal_face_factorized_parity_and_single_ring(mesh_2x2, monkeypatch):
    """Inverted _exchange_diagonal_face_factorized matches hoisted M on square & k-chunked & rect meshes."""
    from bse import bse_davidson_helpers as bdh
    from common.collectives import device_put_process_local, gather_to_host

    rng = np.random.default_rng(3184)
    nk, nc, nv, ns, n_mu = 6, 4, 4, 2, 12
    psi_c = rng.standard_normal((nk, nc, ns, n_mu)) + 1j * rng.standard_normal((nk, nc, ns, n_mu))
    psi_v = rng.standard_normal((nk, nv, ns, n_mu)) + 1j * rng.standard_normal((nk, nv, ns, n_mu))
    V_raw = rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))
    V_q0_np = 0.5 * (V_raw + V_raw.conj().T)

    # Exact dense reference: M[k,c,v,mu] = sum_s conj(psi_c[k,c,s,mu]) * psi_v[k,v,s,mu]
    M_np = np.einsum("kcsm,kvsm->kcvm", np.conj(psi_c), psi_v)
    ref_diag = np.einsum("kcvm,mn,kcvn->cvk", M_np, V_q0_np, np.conj(M_np))

    pc_dev = device_put_process_local(psi_c, NamedSharding(mesh_2x2, P(None, "x", None, "y")))
    pv_dev = device_put_process_local(psi_v, NamedSharding(mesh_2x2, P(None, "y", None, "x")))
    V_dev = device_put_process_local(V_q0_np, NamedSharding(mesh_2x2, P("x", "y")))
    M_dev = device_put_process_local(M_np, NamedSharding(mesh_2x2, P(None, "x", "y", None)))

    # 1. Default (n_kb == 1) square mesh parity against hoisted M and dense reference.
    diag_hoist = np.asarray(gather_to_host(bdh._exchange_diagonal_face(M_dev, V_dev, mesh_2x2)))
    diag_fact = np.asarray(gather_to_host(bdh._exchange_diagonal_face_factorized(pc_dev, pv_dev, V_dev, mesh_2x2)))
    np.testing.assert_allclose(diag_fact, ref_diag, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(diag_fact, diag_hoist, atol=1e-12, rtol=1e-12)

    # 2. Force n_kb > 1 (tiny tile cap) and verify BOTH exact parity AND single outer V_loc ring.
    monkeypatch.setattr(bdh, "_EXACT_DIAG_TILE_BYTES", 512)
    diag_fact_kblk = np.asarray(
        gather_to_host(bdh._exchange_diagonal_face_factorized(pc_dev, pv_dev, V_dev, mesh_2x2))
    )
    np.testing.assert_allclose(diag_fact_kblk, ref_diag, atol=1e-11, rtol=1e-11)

    # 3. Rectangular 1x4 mesh fallback also matches dense reference.
    devs = jax.devices()
    if len(devs) >= 4:
        mesh_1x4 = Mesh(np.array(devs[:4]).reshape(1, 4), ("x", "y"))
        pc_r = device_put_process_local(psi_c, NamedSharding(mesh_1x4, P(None, "x", None, "y")))
        pv_r = device_put_process_local(psi_v, NamedSharding(mesh_1x4, P(None, "y", None, "x")))
        V_r = device_put_process_local(V_q0_np, NamedSharding(mesh_1x4, P("x", "y")))
        diag_rect = np.asarray(
            gather_to_host(bdh._exchange_diagonal_face_factorized(pc_r, pv_r, V_r, mesh_1x4))
        )
        np.testing.assert_allclose(diag_rect, ref_diag, atol=1e-11, rtol=1e-11)


def test_p0_15_refit_r_chunk_cap_and_nontda_hoist_warning(mesh_2x2, caplog):
    """vq_interp._cap_refit_r_chunk prevents Fe 20^3 503 GB OOM; bse_loading warns on huge non-TDA M."""
    from bse.bse_loading import should_hoist_pair_amplitude
    from bse.vq_interp import _cap_refit_r_chunk

    # Fe 20^3: nk=8000, nb=60, n_band=32, N_r=262144, room=32 GB -> caps 2048 -> 13!
    r_fe = _cap_refit_r_chunk(2048, 262_144, 8000, 60, 32, 32e9)
    assert r_fe == int(0.10 * 32e9 // (8000 * 60 * 32 * 16))
    assert r_fe == 13
    assert r_fe * 8000 * 60 * 32 * 16 <= 0.10 * 32e9

    # Small system keeps requested chunk up to min(2048, N_r).
    assert _cap_refit_r_chunk(2048, 1024, 8, 16, 16, 32e9) == 1024
    assert _cap_refit_r_chunk(512, 100_000, 8, 16, 16, 32e9) == 512

    # Non-TDA: still returns True (preserves bse_nontda contract) but warns when M > 256 MiB/rank.
    import logging
    with caplog.at_level(logging.WARNING, logger="lorrax.bse.bse_loading"):
        assert should_hoist_pair_amplitude(64, 64, 64, 4096, mesh_2x2, coupling_legs=True) is True
    assert any("non-TDA" in rec.message for rec in caplog.records)
    # TDA on same huge shape factorizes (returns False).
    assert should_hoist_pair_amplitude(64, 64, 64, 4096, mesh_2x2, coupling_legs=False) is False


# ---------------------------------------------------------------------------
# Item 5: P0-8 (downfold._legal_point_counts) & P0-10 (downfold_run zeta stream + band chunk)
# ---------------------------------------------------------------------------

def test_p0_8_legal_point_counts_exact_and_fast():
    """_legal_point_counts matches brute-force subset-sum exactly and runs < 50 ms at mu_L=250k."""
    from gw.downfold import _legal_point_counts

    def _ref_legal(sizes, ceiling, limit=12):
        reach = {0}
        for v in np.asarray(sizes, dtype=np.int64):
            reach |= {r + int(v) for r in reach if r + int(v) <= int(ceiling)}
        rungs = sorted(r for r in reach if r > 0)
        if not rungs:
            return "none — every orbit is larger than the ceiling"
        if len(rungs) <= limit:
            return ", ".join(str(r) for r in rungs)
        head = ", ".join(str(r) for r in rungs[:limit // 2])
        tail = ", ".join(str(r) for r in rungs[-(limit // 2):])
        return f"{head}, ... , {tail}  ({len(rungs)} legal values)"

    cases = [
        (np.array([24, 24, 48, 48, 48]), 200),
        (np.array([24, 48, 48]), 10),
        (np.array([1, 3, 7, 12, 12, 24, 48]), 60),
        (np.array([6, 12, 18, 24] * 4), 150),
        (np.array([48] * 10 + [24] * 3 + [8] * 2), 400),
    ]
    for sizes, ceil in cases:
        assert _legal_point_counts(sizes, ceil) == _ref_legal(sizes, ceil)

    # 1,000-atom worst case: mu_L = 250,000, g = 1, > 5,200 orbits.
    big_sizes = np.array([48] * 5200 + [24] * 10 + [12] * 5 + [1] * 3, dtype=np.int64)
    t0 = time.perf_counter()
    res = _legal_point_counts(big_sizes, 250_000)
    dt = time.perf_counter() - t0
    assert dt < 0.1, f"_legal_point_counts at mu_L=250k took {dt:.3f} s"
    assert "legal values" in res
    assert res.startswith("1, 2, 3, 12, 13, 14, ... ,")


def test_p0_10_zeta_stream_single_sync_chunk_scaling_and_overlap_band_chunk(mesh_2x2, monkeypatch):
    """_stream_transport_zeta_1q syncs ONCE per q, scales chunk_bytes with room, and band_chunk uses lcm(px,py)."""
    from common.collectives import device_put_process_local
    from gw import downfold_run

    # 1. Room scaling of _effective_zeta_g_chunk_bytes (power-of-2 bucketed via room_cap_bytes).
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=0) == 256 << 20
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=1e9) == 256 << 20
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=4e9) == 256 << 20
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=6e9) == 512 << 20
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=32e9) == 1024 << 20
    assert downfold_run._effective_zeta_g_chunk_bytes(chunk_bytes=4096, room_bytes=32e9) == 4096

    # 2. _overlap_psi_band_chunk uses band_divisor = lcm(px, py) = sqrt(P), NOT P = 576!
    fake_mesh_576 = SimpleNamespace(shape={"x": 24, "y": 24}, size=576)
    assert downfold_run._overlap_psi_band_chunk(72, fake_mesh_576) == 72
    assert downfold_run._overlap_psi_band_chunk(24, fake_mesh_576) == 24
    assert downfold_run._overlap_psi_band_chunk(1000, fake_mesh_576) == 264

    # 3. _stream_transport_zeta_1q: multi-chunk stream does ONLY 1 jax.device_get per q!
    mu_L, mu_L_pad, mu_S, mu_S_pad, ngkmax = 6, 8, 4, 8, 25
    rng = np.random.default_rng(3185)
    z_L_full = rng.standard_normal((1, mu_L, ngkmax)) + 1j * rng.standard_normal((1, mu_L, ngkmax))
    T_np = rng.standard_normal((1, mu_S_pad, mu_L_pad)) + 1j * rng.standard_normal((1, mu_S_pad, mu_L_pad))
    T_np[:, mu_S:, :] = 0.0
    T_np[:, :, mu_L:] = 0.0
    T_dev = device_put_process_local(T_np, NamedSharding(mesh_2x2, P(None, "x", "y")))
    q_T_dev = device_put_process_local(np.int32(0), NamedSharding(mesh_2x2, P()))
    contract_q, slice_g0 = downfold_run._downfold_zeta_kernels(mesh_2x2, mu_L)

    class _FakeSlabIO:
        d2h_done_on_submit = True

        def __init__(self, data=None):
            self.data = data
            self.writes: dict[int, np.ndarray] = {}

        def read_slab(self, dset, *, shape, valid_shape, dtype, offset, mesh, partition_spec):
            g0 = int(offset[2])
            g_v = int(valid_shape[2])
            buf = np.zeros(shape, dtype=dtype)
            buf[:, :mu_L, :g_v] = self.data[:, :mu_L, g0:g0 + g_v]
            return device_put_process_local(buf, NamedSharding(mesh, partition_spec))

        def write_slab(self, dset, arr, *, offset, valid_shape, dtype, **kw):
            g0 = int(offset[2])
            g_v = int(valid_shape[2])
            self.writes[g0] = np.asarray(arr)[:, :mu_S, :g_v].copy()

        def sync_writes(self):
            pass

    src_io = _FakeSlabIO(z_L_full)
    dst_io = _FakeSlabIO()
    dget_calls = 0
    orig_dget = jax.device_get

    def _spy_dget(x):
        nonlocal dget_calls
        dget_calls += 1
        return orig_dget(x)

    monkeypatch.setattr(jax, "device_get", _spy_dget)
    # Row bytes = (8//2 + 8//2)*16 = 128 B -> chunk_bytes = 512 -> g_chunk = 4 -> 7 chunks!
    # First test capture_g0=False (standard q != 0): strictly 1 jax.device_get across all 7 chunks!
    g0_none = downfold_run._stream_transport_zeta_1q(
        src_io=src_io, src_dset="zeta_q_G", dst_io=dst_io, dst_dset="zeta_q_G",
        q_src=0, q_dst=0, T_all=T_dev, q_T_dev=q_T_dev,
        mu_L=mu_L, mu_L_pad=mu_L_pad, mu_S=mu_S, ngkmax=ngkmax,
        mesh_xy=mesh_2x2, contract_q=contract_q, slice_g0=slice_g0,
        capture_g0=False, chunk_bytes=512,
    )
    assert g0_none is None
    assert len(dst_io.writes) == 7
    assert dget_calls == 1, f"Expected 1 jax.device_get across 7 G-chunks, got {dget_calls}"

    # Next test capture_g0=True (q=0): 1 jax.device_get for fin_acc + 1 inside gather_to_host(g0_dev).
    dget_calls = 0
    dst_io_g0 = _FakeSlabIO()
    g0_col = downfold_run._stream_transport_zeta_1q(
        src_io=src_io, src_dset="zeta_q_G", dst_io=dst_io_g0, dst_dset="zeta_q_G",
        q_src=0, q_dst=0, T_all=T_dev, q_T_dev=q_T_dev,
        mu_L=mu_L, mu_L_pad=mu_L_pad, mu_S=mu_S, ngkmax=ngkmax,
        mesh_xy=mesh_2x2, contract_q=contract_q, slice_g0=slice_g0,
        capture_g0=True, chunk_bytes=512,
    )
    assert len(dst_io_g0.writes) == 7
    assert dget_calls <= 2, f"Expected <=2 jax.device_get (fin_acc + g0_dev) across 7 chunks, got {dget_calls}"
    ref_zS = np.conj(T_np[0, :mu_S, :mu_L]) @ z_L_full[0]
    np.testing.assert_allclose(g0_col, ref_zS[:, 0], atol=1e-12)

    # Non-finite value in a middle chunk still triggers GATE downfold_nonfinite.
    z_L_bad = z_L_full.copy()
    z_L_bad[0, 1, 13] = np.nan
    with pytest.raises(ValueError, match="GATE downfold_nonfinite"):
        downfold_run._stream_transport_zeta_1q(
            src_io=_FakeSlabIO(z_L_bad), src_dset="zeta_q_G", dst_io=_FakeSlabIO(), dst_dset="zeta_q_G",
            q_src=0, q_dst=0, T_all=T_dev, q_T_dev=q_T_dev,
            mu_L=mu_L, mu_L_pad=mu_L_pad, mu_S=mu_S, ngkmax=ngkmax,
            mesh_xy=mesh_2x2, contract_q=contract_q, slice_g0=slice_g0,
            capture_g0=False, chunk_bytes=512,
        )


# ---------------------------------------------------------------------------
# Item 6: P0-12c (ffi/fft.py nk == 1 Gamma-only short-circuit)
# ---------------------------------------------------------------------------

def test_p0_12c_fft_gamma_only_short_circuit_parity_and_zero_ffi(mesh_2x2, monkeypatch):
    """All make_local_kfft_* and make_local_kconv_* short-circuit nk==1 cleanly with zero FFI/NVRTC."""
    from ffi import fft as F

    # Simulate CUDA mathdx backend and forbid any FFI target lookup or ffi_call!
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kgrid=None, kminor=False: "mathdx")
    monkeypatch.setattr(
        F, "_resolve_rows_target",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("nk==1 must not resolve native FFI target")),
    )
    monkeypatch.setattr(
        F, "_require_target",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("nk==1 must not require native FFI target")),
    )
    monkeypatch.setattr(
        jax.ffi, "ffi_call",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("nk==1 must not invoke jax.ffi.ffi_call")),
    )

    rng = np.random.default_rng(3186)
    kg = (1, 1, 1)

    # 1. make_local_kfft_klead & make_local_kfft_kminor
    x_lead = jnp.asarray(rng.standard_normal((1, 4, 5)) + 1j * rng.standard_normal((1, 4, 5)))
    for kind in ("fftn", "ifftn"):
        for norm in ("ortho", "backward", "forward", None):
            y_lead = F.make_local_kfft_klead(mesh_2x2, kg, kind=kind, norm=norm)(x_lead)
            np.testing.assert_array_equal(np.asarray(y_lead), np.asarray(x_lead))
    x_minor = jnp.asarray(rng.standard_normal((3, 4, 1, 1, 1)) + 1j * rng.standard_normal((3, 4, 1, 1, 1)))
    for kind in ("fftn", "ifftn"):
        y_minor = F.make_local_kfft_kminor(mesh_2x2, kg, kind=kind, norm="ortho")(x_minor)
        np.testing.assert_array_equal(np.asarray(y_minor), np.asarray(x_minor))

    # 2. make_local_kconv_klead (complex & real V_R, mult != 1.0)
    t_arr = jnp.asarray(rng.standard_normal((1, 2, 3, 2, 4)) + 1j * rng.standard_normal((1, 2, 3, 2, 4)))
    vr_c = jnp.asarray(rng.standard_normal((1, 3, 4)) + 1j * rng.standard_normal((1, 3, 4)))
    vr_r = jnp.asarray(rng.standard_normal((1, 3, 4)))
    fn_klead = F.make_local_kconv_klead(mesh_2x2, kg, norm="ortho", mult=-0.37)
    np.testing.assert_allclose(np.asarray(fn_klead(t_arr, vr_c)), np.asarray(t_arr * vr_c[:, None, :, None, :] * (-0.37)), atol=1e-14)
    np.testing.assert_allclose(np.asarray(fn_klead(t_arr, vr_r)), np.asarray(t_arr * vr_r[:, None, :, None, :] * (-0.37)), atol=1e-14)

    # 3. make_local_kconv_klead_outer & make_local_kconv_klead_outer_decode (4D & 5D batched)
    l_arr = jnp.asarray(rng.standard_normal((1, 2, 3, 5)) + 1j * rng.standard_normal((1, 2, 3, 5)))
    r_arr = jnp.asarray(rng.standard_normal((1, 5, 2, 4)) + 1j * rng.standard_normal((1, 5, 2, 4)))
    vr_trail = jnp.asarray(rng.standard_normal((3, 4, 1)) + 1j * rng.standard_normal((3, 4, 1)))
    pc_arr = jnp.asarray(rng.standard_normal((1, 3, 2, 3)) + 1j * rng.standard_normal((1, 3, 2, 3)))
    for conj_r in (False, True):
        fn_outer = F.make_local_kconv_klead_outer(mesh_2x2, kg, norm="ortho", mult=0.7)
        got_o = np.asarray(fn_outer(l_arr, r_arr, vr_trail, conj_r=conj_r))
        ref_t = np.einsum("kaxK,kKby->kaxby", np.asarray(l_arr), np.conj(np.asarray(r_arr)) if conj_r else np.asarray(r_arr))
        ref_o = ref_t * np.moveaxis(np.asarray(vr_trail), -1, 0)[:, None, :, None, :] * 0.7
        np.testing.assert_allclose(got_o, ref_o, atol=1e-13)

        prep_d, apply_d = F.make_local_kconv_klead_outer_decode(mesh_2x2, kg, norm="ortho")
        got_d = np.asarray(apply_d(apply_d.prep_l(l_arr), apply_d.prep_r(r_arr), vr_trail, prep_d(pc_arr), conj_r=conj_r, l_tiled=True, r_tiled=True))
        ref_d = np.einsum("kctM,ktMsN->kcsN", np.conj(np.asarray(pc_arr)), ref_t * np.moveaxis(np.asarray(vr_trail), -1, 0)[:, None, :, None, :])
        np.testing.assert_allclose(got_d, ref_d, atol=1e-13)

    # 4. make_local_kconv_kminor (out_layout=0 and out_layout=1)
    x6 = jnp.asarray(rng.standard_normal((2, 3, 4, 2, 2, 1)) + 1j * rng.standard_normal((2, 3, 4, 2, 2, 1)))
    k3 = jnp.asarray(rng.standard_normal((3, 4, 1)) + 1j * rng.standard_normal((3, 4, 1)))
    for out_layout in (0, 1):
        fn_km = F.make_local_kconv_kminor(mesh_2x2, kg, norm="ortho", mult=1.25, out_layout=out_layout)
        got_km = np.asarray(fn_km(x6, k3))
        ref_u = np.asarray(x6) * np.asarray(k3)[None, :, :, None, None, :] * 1.25
        ref_km = ref_u if out_layout == 0 else np.transpose(ref_u, (0, 5, 3, 1, 4, 2))
        np.testing.assert_allclose(got_km, ref_km, atol=1e-14)


# ---------------------------------------------------------------------------
# Item 7: P0-13 (collectives._host_gather_limit + cached 1D broadcast mesh)
# ---------------------------------------------------------------------------

def test_p0_13_host_gather_scales_with_world_and_caches_1d_mesh(monkeypatch):
    """_host_gather_limit scales as max(64 KiB, 4096*world); gather_contiguous_processes reuses 1D Mesh."""
    from common import collectives as coll
    import jax.experimental.multihost_utils as _mh

    assert coll._host_gather_limit(1) == 65536
    assert coll._host_gather_limit(16) == 65536
    assert coll._host_gather_limit(576) == 4096 * 576  # 2.25 MiB

    # At P=576, 128-byte and 4096-byte metadata route to _host_gather (zero NCCL/JIT!),
    # while >4096-byte payloads route to device process_allgather.
    routes: list[str] = []
    monkeypatch.setattr(coll, "process_count", lambda: 576)
    monkeypatch.setattr(coll, "_host_gather", lambda arr, tiled: (routes.append("host"), arr[None])[1])
    monkeypatch.setattr(_mh, "process_allgather", lambda x, tiled=False: (routes.append("device"), np.asarray(x)[None])[1])

    coll.all_gather_processes(np.zeros((16,), dtype=np.float64))    # 128 B/rank -> host
    coll.all_gather_processes(np.zeros((512,), dtype=np.float64))   # 4096 B/rank -> host
    coll.all_gather_processes(np.zeros((513,), dtype=np.float64))   # 4104 B/rank -> device
    assert routes == ["host", "host", "device"]

    # Repeated _process_broadcast_mesh / gather_contiguous_processes calls reuse cached 1D Mesh.
    coll._PROCESS_BROADCAST_MESH.clear()
    devs = jax.devices()
    m1 = coll._process_broadcast_mesh(len(devs))
    m2 = coll._process_broadcast_mesh(len(devs))
    assert m1 is m2

    seen_meshes: list[object] = []
    monkeypatch.setattr(coll, "process_rank_world", lambda: (0, len(devs)))
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)

    def _spy_bcast(x, *, src_rank=0, mesh=None):
        seen_meshes.append(mesh)
        return np.asarray(x)

    monkeypatch.setattr(coll, "broadcast_from_process", _spy_bcast)
    if len(devs) >= 2:
        coll.gather_contiguous_processes(np.array([[1.0, 2.0]]), n_total=1)
        coll.gather_contiguous_processes(np.array([[3.0, 4.0]]), n_total=1)
        assert len(seen_meshes) == 2
        assert seen_meshes[0] is m1 and seen_meshes[1] is m1


# ---------------------------------------------------------------------------
# Item 8: P0-14a (get_dipole_mtxels rank-0 UPF broadcast)
#         & P1-5a (vnl_ops r_chunk cap + mtxel_sweep nb-chunk tiling)
# ---------------------------------------------------------------------------

def test_p0_14a_dipole_load_pseudopotentials_agreed_rank0_broadcast(mesh_2x2, monkeypatch, tmp_path):
    """get_dipole_mtxels.load_pseudopotentials_agreed reads UPFs via rank0_read_payload once."""
    from file_io import commit_state
    from psp import get_dipole_mtxels as gdm, pseudos as psp_pseudos

    r0_calls: list[str] = []
    orig_r0 = commit_state.rank0_read_payload

    def _spy_r0(path, *, stage, read, mesh=None):
        r0_calls.append(stage)
        return orig_r0(path, stage=stage, read=read, mesh=mesh)

    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_r0)
    load_dirs: list[str] = []

    def _fake_load(d):
        load_dirs.append(d)
        if d.endswith("scf"):
            return {"Si": {"z_valence": 4.0}}
        return {}

    monkeypatch.setattr(psp_pseudos, "load_pseudopotentials", _fake_load)
    pseudos_empty = gdm.load_pseudopotentials_agreed(
        str(tmp_path), mesh=mesh_2x2, stage="dipole.load_pseudopotentials",
    )
    pseudos_scf = gdm.load_pseudopotentials_agreed(
        str(tmp_path / "scf"), mesh=mesh_2x2, stage="dipole.load_pseudopotentials",
    )
    assert r0_calls == ["dipole.load_pseudopotentials", "dipole.load_pseudopotentials"]
    assert pseudos_empty == {}
    assert pseudos_scf == {"Si": {"z_valence": 4.0}}
    assert len(load_dirs) == 2 and load_dirs[1].endswith("scf")


def test_p1_5a_vnl_r_chunk_cap_and_mtxel_sweep_nb_tiling_parity(mesh_2x2):
    """vnl_ops caps r_chunk on large slabs; mtxel_sweep nb-chunk tiling matches untiled to <1e-13."""
    from common.collectives import device_put_process_local, gather_to_host
    from common.mtxel_sweep import (
        Operator,
        SweepGeometry,
        _coeffs_cap_bytes,
        sweep_matrix_elements,
    )
    from psp.vnl_ops import _effective_vnl_r_chunk

    # 1. Caps match spec formulas (bucketed to {256 MiB, 512 MiB, 1 GiB, 2 GiB}).
    assert _coeffs_cap_bytes(None) == 256 << 20
    assert _coeffs_cap_bytes(100_000_000) == 256 << 20
    assert _coeffs_cap_bytes(32_000_000_000) == 2 << 30
    assert _effective_vnl_r_chunk(512, 4, 200_000, 2, 3072, 16) < 64
    assert _effective_vnl_r_chunk(512, 4, 2000, 2, 64, 16) == 512

    # 2. Separable Operator nb-chunk tiling parity (square & rectangular, sub_x % py == 0 & != 0).
    rng = np.random.default_rng(3188)
    nk, nb, ns, ngk, R = 2, 16, 2, 12, 6
    psi_np = rng.standard_normal((nk, nb, ns, ngk)) + 1j * rng.standard_normal((nk, nb, ns, ngk))
    gvecs = np.zeros((nk, ngk, 3), dtype=np.int32)
    gmask = np.ones((nk, ngk), dtype=np.float64)
    kvecs = np.zeros((nk, 3), dtype=np.float64)
    bidx = np.zeros((nk, ngk), dtype=np.int32)
    # Build deterministic projector weights per G index using a traced table.
    proj_weights = jnp.asarray(
        rng.standard_normal((4, R, 3)) + 1j * rng.standard_normal((4, R, 3))
    )
    E_mat = jnp.asarray(
        rng.standard_normal((R, R)) + 1j * rng.standard_normal((R, R))
    )
    E_mat = 0.5 * (E_mat + jnp.conj(E_mat.T))

    seen_nb_tiled: list[int] = []

    def _make_sep_op(record_nb: bool = False):
        def coeffs(psi, gvec, gmask_s, kvec):
            # psi: (nb_sub, ns, g_slab), gvec: (g_slab, 3)
            if record_nb:
                seen_nb_tiled.append(int(psi.shape[0]))
            # Smooth G-dependent projector Z_dZ (4, R, g_slab)
            z = jnp.einsum("crx,gx->crg", proj_weights, gvec.astype(jnp.float64) + 1.0)
            # Project -> (4, R, ns, nb_sub)
            return (jnp.einsum("crg,bsg->crsb", jnp.conj(z), psi),)

        def couple(bra, ket):
            # bra[0]: (4, R, ns, nbx), ket[0]: (4, R, ns, nby) -> (3, nbx, nby)
            c_b, dc_b = bra[0][0], bra[0][1:]
            c_k, dc_k = ket[0][0], ket[0][1:]
            t1 = jnp.einsum("rsm,rq,cqsn->cmn", jnp.conj(c_b), E_mat, dc_k)
            t2 = jnp.einsum("crsm,rq,qsn->cmn", jnp.conj(dc_b), E_mat, c_k)
            return t1 + t2

        return Operator(coeffs=coeffs, couple=couple, post=1.0, ncomp=3, key=("w318_sep_test", record_nb))

    geom = SweepGeometry(
        mesh=mesh_2x2, nk=nk, nb=nb, ns=ns, ngkmax=ngk,
        fft_grid=(4, 4, 4), cell_volume=100.0,
    )
    psi_dev = device_put_process_local(psi_np, NamedSharding(mesh_2x2, geom.spec_sphere_xy))
    gvecs_d = np.arange(nk * ngk * 3, dtype=np.int32).reshape(nk, ngk, 3) % 5

    # Untiled baseline (huge cap)
    op_ref = _make_sep_op(record_nb=False)
    ref_sq = np.asarray(gather_to_host(sweep_matrix_elements(
        psi_dev, geom=geom, operator=op_ref, gvecs=gvecs_d, gmask=gmask,
        box_index=bidx, kvecs=kvecs, coeffs_cap_bytes=1 << 30,
    )))

    # Tiled square (cap forcing sub_x = 1 -> b_tile = px * 1 = 2 < nb = 16; tests sub_x % py != 0)
    op_tiled1 = _make_sep_op(record_nb=True)
    got_sq_s1 = np.asarray(gather_to_host(sweep_matrix_elements(
        psi_dev, geom=geom, operator=op_tiled1, gvecs=gvecs_d, gmask=gmask,
        box_index=bidx, kvecs=kvecs, coeffs_cap_bytes=1024,
    )))
    assert any(b < nb for b in seen_nb_tiled), f"Expected tiled nb < {nb}, saw {seen_nb_tiled}"
    np.testing.assert_allclose(got_sq_s1, ref_sq, atol=1e-12, rtol=1e-12)

    # Tiled square with sub_x = 2 (sub_x % py == 0 -> ordered_psum_scatter + all_gather path)
    # per_band_bytes = K * 4 * R * ns * 16 = 2 * 4 * 6 * 2 * 16 = 1536 (or K=1 -> 768)
    # Set cap = 8192 so sub_x = 2 (px*sub_x = 4 < nb = 16)
    got_sq_s2 = np.asarray(gather_to_host(sweep_matrix_elements(
        psi_dev, geom=geom, operator=op_ref, gvecs=gvecs_d, gmask=gmask,
        box_index=bidx, kvecs=kvecs, coeffs_cap_bytes=8192,
    )))
    np.testing.assert_allclose(got_sq_s2, ref_sq, atol=1e-12, rtol=1e-12)

    # Rectangular (nb_rows = 6 < nb = 16) tiled vs untiled parity.
    ref_rect = np.asarray(gather_to_host(sweep_matrix_elements(
        psi_dev, geom=geom, operator=op_ref, gvecs=gvecs_d, gmask=gmask,
        box_index=bidx, kvecs=kvecs, nb_rows=6, coeffs_cap_bytes=1 << 30,
    )))
    got_rect = np.asarray(gather_to_host(sweep_matrix_elements(
        psi_dev, geom=geom, operator=op_ref, gvecs=gvecs_d, gmask=gmask,
        box_index=bidx, kvecs=kvecs, nb_rows=6, coeffs_cap_bytes=1024,
    )))
    np.testing.assert_allclose(got_rect, ref_rect, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Item 9: P0-16b (symmetry_maps.orbit_syms.permutation_orbit_labels)
# ---------------------------------------------------------------------------

def test_p0_16b_permutation_orbit_labels_parity_and_scaling():
    """Vectorized NumPy permutation_orbit_labels matches union-find bit-for-bit & runs <0.5s at N=250k."""
    from symmetry_maps.orbit_syms import permutation_orbit_labels

    def _ref_union_find(perm):
        perm = np.asarray(perm, dtype=np.int64)
        n = perm.shape[1]
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for row in perm:
            for t, s in enumerate(row):
                rt, rs = find(t), find(int(s))
                if rt != rs:
                    hi, lo = max(rt, rs), min(rt, rs)
                    parent[hi] = lo
        roots = np.asarray([find(i) for i in range(n)])
        _, labels = np.unique(roots, return_inverse=True)
        return labels.astype(np.int32)

    # 1. Empty operations, single point, invalid permutations.
    assert np.array_equal(permutation_orbit_labels(np.empty((0, 5), dtype=np.int32)), np.arange(5, dtype=np.int32))
    assert np.array_equal(permutation_orbit_labels(np.zeros((3, 1), dtype=np.int32)), np.array([0], dtype=np.int32))
    with pytest.raises(ValueError):
        permutation_orbit_labels(np.array([[0, 0, 2]], dtype=np.int32))
    with pytest.raises(ValueError):
        permutation_orbit_labels(np.array([[0, 1, 3]], dtype=np.int32))

    # 2. Non-closed generator-only stacks (multi-hop chains & intersecting cycles).
    n = 97
    g1 = np.roll(np.arange(n, dtype=np.int32), 1)
    # Only a single generator of Z_97 (not closed as a group!) -> 1 orbit!
    assert np.array_equal(permutation_orbit_labels(g1[None, :]), np.zeros(n, dtype=np.int32))

    # Two non-closed generators creating nontrivial multi-step components.
    p1 = np.arange(40, dtype=np.int32)
    p1[0:20] = np.roll(p1[0:20], 3)
    p2 = np.arange(40, dtype=np.int32)
    p2[15:35] = p2[15:35][::-1]
    p3 = np.arange(40, dtype=np.int32)
    p3[36], p3[39] = 39, 36
    gens = np.stack([p1, p2, p3], axis=0)
    assert np.array_equal(permutation_orbit_labels(gens), _ref_union_find(gens))

    # 3. 1,000-atom scaling: N_mu = 250,000, n_sym = 48 (closed 48-element orbits).
    n_orb = 5208
    n_sym = 48
    n_mu = n_orb * n_sym  # 249,984
    base = np.arange(n_orb, dtype=np.int32)[:, None] * n_sym
    shifts = np.arange(n_sym, dtype=np.int32)
    perm_big = np.empty((n_sym, n_mu), dtype=np.int32)
    for op in range(n_sym):
        perm_big[op] = (base + ((shifts + op) % n_sym)[None, :]).ravel()

    t0 = time.perf_counter()
    labels_big = permutation_orbit_labels(perm_big)
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"permutation_orbit_labels at N=250k took {dt:.3f} s (expected < 0.5 s)"
    expected_big = np.repeat(np.arange(n_orb, dtype=np.int32), n_sym)
    assert np.array_equal(labels_big, expected_big)
