"""Unit tests for Wave 32A shared engines consolidation (W32-4)."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import pytest


@pytest.fixture(scope="module")
def mesh2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_sym(kgrid=(3, 2, 2), shift=(0.0, 0.0, 0.0), with_inversion=True):
    from symmetry_maps import SymMaps

    nx, ny, nz = kgrid
    kx = (np.arange(nx) + shift[0]) / nx
    ky = (np.arange(ny) + shift[1]) / ny
    kz = (np.arange(nz) + shift[2]) / nz
    grid_pts = np.stack(np.meshgrid(kx, ky, kz, indexing="ij"), axis=-1).reshape(-1, 3) % 1.0
    mats = [np.eye(3, dtype=np.int32)]
    if with_inversion:
        mats.append(-np.eye(3, dtype=np.int32))
    mats = np.stack(mats, axis=0)
    # Build reduced k-list via inversion equivalence
    kept = []
    for pt in grid_pts:
        if any(np.allclose(((pt @ m.T) - k + 0.5) % 1.0 - 0.5, 0.0, atol=1e-9)
               for k in kept for m in mats):
            continue
        kept.append(pt)
    kpts_ibz = np.asarray(kept, dtype=np.float64)
    wfn = SimpleNamespace(
        kgrid=np.asarray(kgrid, dtype=np.int32),
        shift=np.asarray(shift, dtype=np.float64),
        kpoints=kpts_ibz,
        nkpts=int(kpts_ibz.shape[0]),
        ntran=int(mats.shape[0]),
        sym_matrices=mats,
        translations=np.zeros((mats.shape[0], 3), dtype=np.float64),
        avec=np.eye(3, dtype=np.float64),
        bvec=np.eye(3, dtype=np.float64),
        atom_crys=np.zeros((0, 3), dtype=np.float64),
        atom_types=np.zeros((0,), dtype=np.int32),
        trs_holds=True,
    )
    return SymMaps(wfn)


# ── 1. Unified Sigma SubTile2D planner ────────────────────────────────────────

def test_choose_sigma_subtile_plan_alias_and_analytical_parity():
    from gw import ppm_tau_kernel as ptk, stage_inventory as inv
    from gw.mpa import sigma as mpa_sigma

    assert mpa_sigma.choose_sigma_pole_slabs is ptk.choose_sigma_subtile_plan
    deck = inv.Deck(
        nk=64, n_parent=12, nq=12, ns=1, nb=256, nb_qp=64, ng=2000,
        fft=(32, 32, 32), nmu=4096, kgrid=(4, 4, 4),
    )
    budget = 12e9
    res_stage = inv.sigma_subtile_2d_route(
        deck, 4, base_no_poles=2e9, pole_store=18e9, budget=budget,
        platform="CUDA", mesh_shape=(2, 2), static=False,
    )
    assert res_stage is not None
    assert res_stage["subtile_2d"][0] >= 1 and res_stage["subtile_2d"][1] >= 1
    # Static mode works cleanly and CPU guard returns None
    res_static = inv.sigma_subtile_2d_route(
        deck, 4, base_no_poles=2e9, pole_store=18e9, budget=budget,
        platform="CUDA", mesh_shape=(2, 2), static=True,
    )
    assert res_static is not None and res_static["poles_sub"] > 0.0
    assert inv.sigma_subtile_2d_route(
        deck, 4, base_no_poles=2e9, pole_store=18e9, budget=budget,
        platform="CPU", mesh_shape=(2, 2),
    ) is None


# ── 2. Unified Tangential LG Realizer parity ──────────────────────────────────

def test_tangential_lg_realizer_traced_vs_closed_and_window_parity(mesh2x2, monkeypatch):
    from common.collectives import device_put_process_local
    from gw import qgrid_symmetry
    from gw.mpa import sigma_tangential as st

    monkeypatch.setattr(qgrid_symmetry, "tangential_operator_realizer",
                        lambda *a, **k: SimpleNamespace(is_identity=False))

    m = 8
    # 2 ops: identity (0) and inversion (1) with a 2-cycle centroid permutation
    perm_inv = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    packed_perm = np.stack([np.arange(m, dtype=np.int32), perm_inv], axis=0)
    local_x = np.stack([np.arange(m, dtype=np.int32) % 4, perm_inv % 4], axis=0)
    local_y = local_x.copy()
    wraps = np.zeros((2, m, 3), dtype=np.int32)
    wraps[1, :, 0] = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=m))
    # qids: q=0 (Gamma, stabilized by inversion, fixed under -q) and q=1 (non-fixed)
    header = {
        "grid": [4, 1, 1],
        "q_irr_full_idx": [0, 1],
        "qirr": {"n_sym_spatial": 2},
        "operations": {
            "rotation": [np.eye(3, dtype=int).tolist(), (-np.eye(3, dtype=int)).tolist()],
            "authorized_rows": [0, 1],
        },
    }
    tables = {
        "certificates": {
            "x": {"is_local": True, "local_perm": local_x},
            "y": {"is_local": True, "local_perm": local_y},
        },
        "policy": SimpleNamespace(trs_measured=True, kgrid=(4, 1, 1)),
        "packed_perm": packed_perm,
        "wraps": wraps,
    }
    rng = np.random.default_rng(7)
    plus_np = rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m))
    part_np = rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m))
    sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    plus_d = device_put_process_local(plus_np, sh)
    part_d = device_put_process_local(part_np, sh)

    r_closed = st._build_tangential_lg_realizer(meta, header, (0, 2), mesh_xy=mesh2x2, tables=tables, traced_tables=False)
    r_traced = st._build_tangential_lg_realizer(meta, header, (0, 2), mesh_xy=mesh2x2, tables=tables, traced_tables=True)
    lg_dev = tuple(device_put_process_local(a, NamedSharding(mesh2x2, sp))
                   for a, sp in zip(r_traced.lg_tables_host, r_traced.lg_tables_specs))
    w_c, wt_c = r_closed(plus_d, part_d)
    w_t, wt_t = r_traced(plus_d, part_d, lg_dev)
    np.testing.assert_allclose(np.asarray(w_c), np.asarray(w_t), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(wt_c), np.asarray(wt_t), rtol=1e-13, atol=1e-13)

    # 1D row window & 2D sub-tile window realizers match exact slices of full panel
    r_1d = st._tangential_row_realizer(meta, header, (0, 2), R=2, mesh_xy=mesh2x2, tables=tables, traced_tables=True)
    lg_1d = tuple(device_put_process_local(a, NamedSharding(mesh2x2, sp))
                  for a, sp in zip(r_1d.lg_tables_host, r_1d.lg_tables_specs))
    # First 2 local rows on each x-rank: global rows [0,1] (rx=0) and [4,5] (rx=1)
    plus_1d = device_put_process_local(np.concatenate([plus_np[:, 0:2, :], plus_np[:, 4:6, :]], axis=1), sh)
    part_1d = device_put_process_local(np.concatenate([part_np[:, 0:2, :], part_np[:, 4:6, :]], axis=1), sh)
    w_1d, wt_1d = r_1d(plus_1d, part_1d, jnp.int32(0), jnp.int32(0), jnp.int32(2), lg_1d)
    ref_1d = np.concatenate([np.asarray(w_t)[:, 0:2, :], np.asarray(w_t)[:, 4:6, :]], axis=1)
    np.testing.assert_allclose(np.asarray(w_1d), ref_1d, rtol=1e-13, atol=1e-13)

    r_2d = st._tangential_subtile_realizer(meta, header, (0, 2), R=2, S_nu=2, mesh_xy=mesh2x2, tables=tables, traced_tables=True)
    lg_2d = tuple(device_put_process_local(a, NamedSharding(mesh2x2, sp))
                  for a, sp in zip(r_2d.lg_tables_host, r_2d.lg_tables_specs))
    plus_2d = device_put_process_local(
        np.concatenate([
            np.concatenate([plus_np[:, 0:2, 0:2], plus_np[:, 0:2, 4:6]], axis=2),
            np.concatenate([plus_np[:, 4:6, 0:2], plus_np[:, 4:6, 4:6]], axis=2),
        ], axis=1), sh)
    part_2d = device_put_process_local(
        np.concatenate([
            np.concatenate([part_np[:, 0:2, 0:2], part_np[:, 0:2, 4:6]], axis=2),
            np.concatenate([part_np[:, 4:6, 0:2], part_np[:, 4:6, 4:6]], axis=2),
        ], axis=1), sh)
    w_2d, _ = r_2d(plus_2d, part_2d, jnp.int32(0), jnp.int32(0), jnp.int32(2),
                   jnp.int32(0), jnp.int32(0), jnp.int32(2), lg_2d)
    ref_2d = np.concatenate([
        np.concatenate([np.asarray(w_t)[:, 0:2, 0:2], np.asarray(w_t)[:, 0:2, 4:6]], axis=2),
        np.concatenate([np.asarray(w_t)[:, 4:6, 0:2], np.asarray(w_t)[:, 4:6, 4:6]], axis=2),
    ], axis=1)
    np.testing.assert_allclose(np.asarray(w_2d), ref_2d, rtol=1e-13, atol=1e-13)


# ── 3. Bandstructure _chunk_eval shared engine ───────────────────────────────

def test_bandstructure_chunk_eval_engine(mesh2x2):
    from bandstructure import _chunk_eval as ce, fh_interp

    assert fh_interp._size_qbatched_batch is ce.size_qbatched_batch
    assert fh_interp.should_force_face_route is ce.should_force_face_route
    assert ce.should_force_face_route(9.1e9, 10e9) is True
    assert ce.should_force_face_route(8.9e9, 10e9) is False
    assert ce.should_force_face_route(1.0, 10e9, use_low_mem_eigh=True) is True
    assert ce.size_qbatched_batch(20, 4, 1000, 10000) == 12
    assert ce.size_face_batch(5, 100, 10000) == 5  # never padded to P
    assert ce.size_face_batch(50, 1000, 10000, max_batch=10) == 3

    rep = NamedSharding(mesh2x2, P())
    q_np = np.arange(15, dtype=np.float64).reshape(5, 3)
    bs, n_pad, q_dev, nq_p, vmask = ce.prepare_q_carrier(q_np, 5, 4, rep, include_valid_mask=True)
    assert (bs, n_pad, nq_p) == (4, 3, 8)
    assert np.array_equal(np.asarray(vmask), [True] * 5 + [False] * 3)

    calls = []
    def _admit(bs_c, _car, *, force_face_only, compile_only_face):
        calls.append((bs_c, force_face_only, compile_only_face))
        return "face", f"exe_{bs_c}"

    logs = []
    route, exe, cur_bs, _ = ce.admit_chunk_route_with_face_resize(
        bs_qbat=8, bs_face=3, force_face=False,
        prep_q_fn=lambda b: f"car_{b}", admit_fn=_admit, log_fn=logs.append, resize_note="test",
    )
    assert (route, exe, cur_bs) == ("face", "exe_3", 3)
    assert calls == [(8, False, False), (3, True, True)]
    assert any("8 -> 3" in msg for msg in logs)

    seen, top_logged = [], []
    stats = ce.run_chunked_eval(
        6, 2, lambda i: (seen.append(i) or jnp.int32(i), jnp.int32(3), jnp.float64(1e-12)),
        nq=5, progress_title="t", progress_item="q", progress_enabled=False,
        sync_mode="pipeline1", log_fn=lambda _: None, top_block_label="lbl",
        top_block_nfit=4, log_top_block_fn=lambda *a: top_logged.append(a),
    )
    assert seen == [0, 2, 4] and len(stats) == 3 and len(top_logged) == 1


# ── 4. SymMaps O(1) kminq_column & expand_q_grid_only ────────────────────────

@pytest.mark.parametrize("identity_mode", [False, True])
def test_symmaps_kminq_column_and_expand_q_grid_only(identity_mode):
    from common.kq_mapping import kminq_idx_for_iq
    from gw.cd import sigma as cd_sigma
    from gw import gw_jax
    from symmetry_maps import SymMaps

    sym = _make_sym(kgrid=(3, 2, 2), shift=(0.0, 0.0, 0.0), with_inversion=True)
    if identity_mode:
        sym._q_map_identity = True
        sym._q_map_reduced_integer_coords = sym.kvecs_asints[sym.kirr_fullids].copy()
    n_red = int(sym.nk_red)
    # 1) O(1) kminq_column must NOT materialize kq_map or kqfull_map
    red_cols = [sym.kminq_column(iq, reduced=True) for iq in range(n_red)]
    full_cols = [sym.kminq_column(iq, reduced=False) for iq in range(sym.nk_tot)]
    helper_cols = [kminq_idx_for_iq(sym, iq) for iq in range(n_red)]
    assert "kq_map" not in sym.__dict__
    assert "kqfull_map" not in sym.__dict__

    # 2) expand_q_grid_only & trivial_view keep kq_map lazy and preserve k-symmetry
    exp = sym.expand_q_grid_only()
    tv = sym.trivial_view()
    assert "kq_map" not in exp.__dict__ and "kqfull_map" not in exp.__dict__
    assert "kq_map" not in tv.__dict__ and "kqfull_map" not in tv.__dict__
    assert int(exp.nk_red) == int(sym.nk_red)
    assert np.array_equal(exp.q_irr_full_idx, np.arange(sym.nk_tot, dtype=np.int32))
    assert np.array_equal(exp.kminq_column(2, reduced=True), full_cols[2])
    assert np.array_equal(tv.kminq_column(2, reduced=True), full_cols[2])

    # 3) Exact parity against materialized kq_map / kqfull_map
    kq_ref = np.asarray(sym.kq_map, dtype=np.int32)
    kqfull_ref = np.asarray(sym.kqfull_map, dtype=np.int32)
    for iq, col in enumerate(red_cols):
        np.testing.assert_array_equal(col, kq_ref[:, iq])
        np.testing.assert_array_equal(helper_cols[iq], kq_ref[:, iq])
    for iq, col in enumerate(full_cols):
        np.testing.assert_array_equal(col, kqfull_ref[:, iq])

    # 4) _UniformKMQ parity with SymMaps.kminq_uniform_rows
    kmq = cd_sigma._UniformKMQ(12, (3, 2, 2))
    np.testing.assert_array_equal(kmq.kminq_idx_for_iq(5), SymMaps.kminq_uniform_rows((3, 2, 2), 5))

    # 5) Duck-typed SimpleNamespace fallback in gw_jax._expand_q_grid_only
    mock_sym = SimpleNamespace(
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
        nk_tot=4, kvecs_asints=np.zeros((4, 3), dtype=np.int32),
        kqfull_map=np.arange(16, dtype=np.int32).reshape(4, 4),
    )
    mock_exp = gw_jax._expand_q_grid_only(mock_sym)
    assert np.array_equal(mock_exp.kq_map, mock_sym.kqfull_map)


# ── 5. Shared tangential helpers & memory_plan htransform pricing ────────────

def test_tangential_shared_helpers_and_memory_plan_htransform():
    from common import memory_plan as mp
    from gw import tangential_constructor as tc, tangential_sectors as ts

    assert ts._contiguous_q_spans is tc._contiguous_q_spans
    assert ts._round_face_factor is tc._round_face_factor
    assert ts._require_all_parents_placed is tc._require_all_parents_placed
    assert tc._contiguous_q_spans([3, 4, 7, 8, 9, 0], 5) == ((3, 5, (0, 1)), (7, 10, (2, 3, 4)))

    ht = mp.build_htransform_memory_plan(
        nk_coarse=8, nb_fit=16, nspinor=1, n_nodes=64, nk_target=64, fft_points=4096,
        n_mu_out=64, mesh_shape=(2, 2), budget_bytes=16e9, backend="CUDA",
        kgrid_coarse=(2, 2, 2), kgrid_fine=(4, 4, 4),
    )
    bse = mp.build_bse_memory_plan(
        nk_bse=64, n_val=4, n_cond=4, n_mu=64, nspinor=1, mesh_shape=(2, 2),
        budget_bytes=16e9, backend="CUDA", densified=True, nk_coarse=8,
        kgrid_coarse=(2, 2, 2), kgrid_fine=(4, 4, 4),
    )
    ex = mp.build_exciton_bands_memory_plan(
        nk_bse=64, nk_coarse=8, n_val=4, n_cond=4, n_mu=64, nspinor=1, n_q_path=5,
        mesh_shape=(2, 2), budget_bytes=16e9, backend="CUDA",
    )
    assert ht.peak_bytes > 0 and bse.peak_bytes > 0 and ex.peak_bytes > 0
