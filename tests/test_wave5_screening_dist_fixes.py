"""P4 GPU / multi-device regression tests for Wave 5 Worker 2 screening & distrib_la fixes.

Covers:
1. P0-2: TRS/even ``reduce_tangential_pencil`` ``keep_budget`` / ``carrier`` column slice
   (local & face parity < 1e-12, shrunk post-Gram width, full Gram spectrum & Weyl floor,
   ``store_pole_rows`` padding when export carrier > kept width).
2. P0-3 & P0-6: CUDA ``ONE_DEVICE_BY_ROOM`` enabled for ``_coulomb_algebra`` (``distributed``)
   and ``Plan("solve_lu", backend="distributed", budget_bytes=room)`` without wasted compiles,
   plus tight-room / large-N (10k-band) automatic ``cusolvermp`` fallback, and
   ``_bank_residence`` enabled on ``linalg="distributed"``.
3. P0-4: One-shot ``_scalar_model_residence`` eligibility, tight-budget fallback, and
   non-leaking replacement via ``release_resident_model``.
4. P0-8: Chunked cuBLAS ZGEMM ``contour_block_accumulate_local`` parity across ragged
   ``n_out``, ``sets``, partial ``terms``/``outputs``, nonzero ``m0``/``n0``/``valid``.
5. P0-9 & P0-10: ``round_program`` / ``round_checks`` ``all_live=True`` zero-``cond`` HLO
   & parity, batched ``_reciprocity_census_batch``, local-shard ``plane_wave_screening``
   diagonal ops, and zero-SciPy ``minimax`` scalar capacity constants.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import runtime  # noqa: F401 — must initialize before JAX

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh():
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _place(mesh, arr, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(arr, NamedSharding(mesh, spec))


# ---------------------------------------------------------------------------
# 1. P0-2: TRS/even reduce_tangential_pencil keep_budget / carrier slice
# ---------------------------------------------------------------------------
def _make_even_pencil(rng, b, n, side, rank_true):
    """Build an exact PSD Stieltjes pencil G = X^H X, H = X^H T X, O = B_ex X."""
    lam = np.linspace(0.4, 8.0, rank_true)
    # Random tall factor X of shape [b, rank_true, side] and exact output B_ex [b, n, rank_true]
    s_decay = np.geomspace(1.0, 1e-3, side)
    x = (rng.normal(size=(b, rank_true, side)) + 1j * rng.normal(size=(b, rank_true, side)))
    x = x * s_decay[None, None, :]
    b_ex = rng.normal(size=(b, n, rank_true)) + 1j * rng.normal(size=(b, n, rank_true))
    g = np.einsum("bki,bkj->bij", x.conj(), x)
    g = 0.5 * (g + np.conj(np.swapaxes(g, -1, -2)))
    h = np.einsum("bki,k,bkj->bij", x.conj(), lam, x)
    h = 0.5 * (h + np.conj(np.swapaxes(h, -1, -2)))
    o = np.einsum("bnk,bkj->bnj", b_ex, x)
    return g, h, o


def test_even_reduce_tangential_pencil_keep_budget_slice_local_and_face(mesh):
    from gw.tangential_execution import face_eigh, face_matmul, face_ritz_carrier
    from gw.tangential_gates import retained_moment_identity, sort_tangential_columns
    from gw.tangential_local import _mm, store_pole_rows
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import reduce_tangential_pencil
    import distrib_la

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    b, n, side, budget = 2, 16 * max(px, py), 32 * max(px, py), 12
    native_eigh = distrib_la.plan("eigh", mesh, n=side, backend="off").native_fn
    rng = np.random.default_rng(20261204)
    g_np, h_np, o_np = _make_even_pencil(rng, b, n, side, rank_true=budget + 6)
    active_np = np.ones((b, side), dtype=bool)
    active_np[:, -2:] = False
    g_np[:, -2:, :] = 0.0
    g_np[:, :, -2:] = 0.0
    h_np[:, -2:, :] = 0.0
    h_np[:, :, -2:] = 0.0
    o_np[:, :, -2:] = 0.0

    # Local reference (unsliced, keep_budget=side -> width == side) vs sliced (keep_budget=budget).
    g_j, h_j, o_j, act_j = map(jnp.asarray, (g_np, h_np, o_np, active_np))
    eigh_loc = lambda a, cut=None: native_eigh(a)

    # Compute independent unsliced reference by running with keep_budget=budget on full side:
    # slice the exact same keep mask manually (top `budget` eigenvalues of equilibrated G).
    model_s, diag_s, coeff_s = reduce_tangential_pencil(
        (g_j, h_j, o_j), act_j, eigh=eigh_loc, matmul=_mm, gates=gates, keep_budget=budget)
    b_s, poles_s, a_s = model_s
    assert b_s.shape == (b, n, budget)
    assert poles_s.shape == (b, budget)
    assert a_s.shape == (b, budget)
    assert coeff_s.shape == (b, side, budget)
    assert diag_s["gram_spectrum_relative"].shape == (b, side)
    assert bool(jnp.all(diag_s["gram_valid"]))
    assert bool(jnp.all(diag_s["retained_metric_positive"]))
    assert bool(jnp.all(diag_s["ritz_eigh_finite"]))

    # Compare against independent NumPy full-side Ritz reduction on the exact same top-`budget` cut.
    b_s_np, poles_s_np, a_s_np = map(np.asarray, (b_s, poles_s, a_s))
    coeff_s_np = np.asarray(coeff_s)
    for row in range(b):
        d = np.real(np.diag(g_np[row]))
        sc = np.where(active_np[row], 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
        ge = sc[:, None] * g_np[row] * sc[None, :]
        he = sc[:, None] * h_np[row] * sc[None, :]
        oe = o_np[row] * sc[None, :]
        ev, u = np.linalg.eigh(0.5 * (ge + ge.conj().T))
        k_mask = (ev > gates["normalized_gram_keep"]["threshold"] * ev[-1]) & (
            np.arange(side) >= side - budget)
        z = u[:, k_mask] / np.sqrt(ev[k_mask])[None, :]
        t = z.conj().T @ he @ z
        p_ref, rot_ref = np.linalg.eigh(0.5 * (t + t.conj().T))
        b_ref = oe @ (z @ rot_ref)
        p_got = poles_s_np[row][a_s_np[row]]
        b_got = b_s_np[row][:, a_s_np[row]]
        np.testing.assert_allclose(p_got, p_ref, rtol=1e-11, atol=1e-12)
        for s_test in (-1.0, -4.5, 0.2 + 0.7j):
            w_got = (b_got * (1.0 / (s_test - p_got))[None, :]) @ b_got.conj().T
            w_ref = (b_ref * (1.0 / (s_test - p_ref))[None, :]) @ b_ref.conj().T
            np.testing.assert_allclose(w_got, w_ref, rtol=1e-11, atol=1e-12)
        # Check physical coefficient identity b == O_orig @ Y and Y^H G_orig Y == I_active.
        y_act = coeff_s_np[row][:, a_s_np[row]]
        np.testing.assert_allclose(o_np[row] @ y_act, b_got, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(y_act.conj().T @ g_np[row] @ y_act,
                                   np.eye(int(a_s_np[row].sum())), rtol=1e-11, atol=1e-11)

    # Check retained_moment_identity on shrunk coefficients [b, side, width].
    ret = retained_moment_identity((g_j, h_j, o_j), coeff_s, model_s, 4, matmul=_mm)
    for key in ("M1", "M3"):
        assert float(jnp.max(ret[key])) < 1e-11

    # Face-sharded route with carrier = face_ritz_carrier(mesh, budget) < side.
    carrier = face_ritz_carrier(mesh, budget)
    assert carrier < side
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    ep = face_eigh(mesh, side, room=1 << 30, backend="auto")
    mm_face = face_matmul(mesh)
    model_f, diag_f, coeff_f = reduce_tangential_pencil(
        (_place(mesh, g_np, P(None, "x", "y")),
         _place(mesh, h_np, P(None, "x", "y")),
         _place(mesh, o_np, P(None, "x", "y"))),
        _place(mesh, active_np, P()),
        eigh=ep.batched, matmul=mm_face, gates=gates,
        keep_budget=budget, matrix_sharding=face, carrier=carrier,
    )
    assert model_f[0].shape == (b, n, carrier)
    assert coeff_f.shape == (b, side, carrier)
    model_f_sorted, _ = sort_tangential_columns(model_f, matrix_sharding=face)
    model_s_sorted, _ = sort_tangential_columns(model_s)
    poles_f_np = np.asarray(jax.device_get(model_f_sorted[1]))
    act_f_np = np.asarray(jax.device_get(model_f_sorted[2]))
    b_f_np = _gather(model_f_sorted[0])
    for row in range(b):
        k_cnt = int(act_f_np[row].sum())
        assert k_cnt == int(a_s_np[row].sum())
        np.testing.assert_allclose(poles_f_np[row, :k_cnt], np.asarray(model_s_sorted[1])[row, :k_cnt],
                                   rtol=1e-11, atol=1e-12)
        w_f = (b_f_np[row, :, :k_cnt] * (1.0 / (-2.0 - poles_f_np[row, :k_cnt]))[None, :]) @ b_f_np[row, :, :k_cnt].conj().T
        b_s_act = np.asarray(model_s_sorted[0])[row, :, :k_cnt]
        p_s_act = np.asarray(model_s_sorted[1])[row, :k_cnt]
        w_s = (b_s_act * (1.0 / (-2.0 - p_s_act))[None, :]) @ b_s_act.conj().T
        np.testing.assert_allclose(w_f, w_s, rtol=1e-11, atol=1e-12)

    # store_pole_rows when export carrier k > poles.shape[1] (e.g. column_extent(budget) > budget).
    p_small = _place(mesh, np.array([[2.0, 5.0, 1.0], [3.0, 1.0, 1.0]]), P())
    a_small = _place(mesh, np.array([[True, True, False], [True, False, False]]), P())
    out_p, out_c = store_pole_rows(mesh, ((2, 6),), 6, (1, 0))((p_small,), (a_small,))
    out_p_np = np.asarray(jax.device_get(out_p))
    out_c_np = np.asarray(jax.device_get(out_c))
    assert out_p_np.shape == (2, 6)
    np.testing.assert_array_equal(out_p_np[0], [3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(out_p_np[1], [2.0, 5.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(out_c_np, [1, 2])


# ---------------------------------------------------------------------------
# 2. P0-3 & P0-6: CUDA ONE_DEVICE_BY_ROOM (coulomb_sqrt & solve_lu) + fallback
# ---------------------------------------------------------------------------
def test_cuda_one_device_by_room_admit_and_cusolvermp_fallback(mesh, monkeypatch):
    import distrib_la
    od = importlib.import_module("distrib_la._one_device")
    plan_mod = importlib.import_module("distrib_la.plan")
    from distrib_la.resolve import mesh_platform
    from gw import response_bank as rb

    if mesh_platform(mesh) != "CUDA":
        pytest.skip("CUDA ONE_DEVICE_BY_ROOM test requires CUDA mesh")

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 32 * max(px, py)
    nb = 8
    rng = np.random.default_rng(303)

    # 2a. Large room: solve_lu resolves to one_device AND admits 1 round WITHOUT compiling cusolvermp.
    prog_calls = []
    orig_prog = plan_mod._program_bytes
    monkeypatch.setattr(plan_mod, "_program_bytes",
                        lambda *a, **kw: (prog_calls.append(a), orig_prog(*a, **kw))[1])

    lu_big = distrib_la.plan("solve_lu", mesh, backend="distributed", n=n,
                             batched_route="auto", budget_bytes=10 << 30)
    assert lu_big.backend == "one_device"
    a_np = rng.normal(size=(nb, n, n)) + 1j * rng.normal(size=(nb, n, n)) + 8.0 * np.eye(n)[None]
    b_np = rng.normal(size=(nb, n, n)) + 1j * rng.normal(size=(nb, n, n))
    a_sh = _place(mesh, a_np, P(None, "x", "y"))
    b_sh = _place(mesh, b_np, P(None, "x", "y"))
    dec = lu_big.decision(a_sh, b_sh)
    assert dec == ("one_device", "backend_batched", 1)
    assert prog_calls == [], f"Room-admitted one_device must not run probe compiles, got {len(prog_calls)}"
    x_got = _gather(lu_big.batched(a_sh, b_sh))
    x_ref = np.stack([np.linalg.solve(a_np[q], b_np[q]) for q in range(nb)])
    np.testing.assert_allclose(x_got, x_ref, rtol=1e-11, atol=1e-11)

    # 2b. Large-N (10k-band safe): one_device_bytes(solve_lu, 12000) > 10 GiB -> cusolvermp directly!
    lu_12k = distrib_la.plan("solve_lu", mesh, backend="distributed", n=12000,
                             batched_route="auto", budget_bytes=10 << 30)
    assert lu_12k.backend == "cusolvermp"

    # 2c. Tight room near the boundary: Guard 1b picks one_device (room == one_device_bytes(n)),
    #     actual compiled one_device + local_lu_workspace > room -> falls back to 0 (cusolvermp)!
    monkeypatch.setattr(plan_mod, "_program_bytes", orig_prog)
    tight_room = od.one_device_bytes("solve_lu", n)
    lu_tight = distrib_la.plan("solve_lu", mesh, backend="distributed", n=n,
                               batched_route="auto", budget_bytes=tight_room)
    assert lu_tight.backend == "one_device"
    dec_tight = lu_tight.decision(a_sh, b_sh)
    assert dec_tight[0] == "one_device"
    # Even if tight room either fits in multi-round or falls back to cusolvermp (rounds=0),
    # solving MUST succeed accurately without OOM.
    x_tight = _gather(lu_tight.batched(_place(mesh, a_np, P(None, "x", "y")),
                                       _place(mesh, b_np, P(None, "x", "y"))))
    np.testing.assert_allclose(x_tight, x_ref, rtol=1e-11, atol=1e-11)

    # Force compiled bytes > tight_room via monkeypatch to explicitly prove rounds == 0 fallback!
    plan_mod._MEASURED.clear()
    monkeypatch.setattr(plan_mod, "_program_bytes", lambda *a, **kw: tight_room + (1 << 20))
    dec_fb = lu_tight.decision(a_sh, b_sh)
    assert dec_fb == ("one_device", "backend_batched", 0)
    plan_mod._MEASURED.clear()
    monkeypatch.setattr(plan_mod, "_program_bytes", orig_prog)

    # 2d. _coulomb_algebra on layout="distributed": with room -> one_device; with room=None -> cusolvermp.
    logical = n - 2
    idx = np.arange(logical, dtype=np.float64)
    u = np.exp(2j * np.pi * idx[:, None] * idx[None, :] / logical) / np.sqrt(logical)
    eigs = np.linspace(0.5, 3.0, logical)
    v_mats = np.zeros((nb, n, n), dtype=np.complex128)
    h_exp = np.zeros((nb, n, n), dtype=np.complex128)
    for q in range(nb):
        lam = eigs * (1.0 + 0.05 * q)
        v_mats[q, :logical, :logical] = (u * lam) @ u.conj().T
        h_exp[q, :logical, :logical] = (u * np.sqrt(lam)) @ u.conj().T

    k_room = rb._coulomb_algebra(mesh, n, logical, "distributed", 10 << 30)
    assert k_room.eigh_plan.backend == "one_device"
    v_dev = _place(mesh, v_mats, P(None, "x", "y"))
    h_got, hi_got, neg, ranks = k_room(v_dev)
    np.testing.assert_allclose(_gather(h_got), h_exp, rtol=1e-10, atol=1e-10)
    assert not bool(jax.device_get(neg))
    np.testing.assert_array_equal(np.asarray(jax.device_get(ranks)), [logical] * nb)

    k_none = rb._coulomb_algebra(mesh, n, logical, "distributed", None)
    assert k_none.eigh_plan.backend == "cusolvermp"


# ---------------------------------------------------------------------------
# 3. P0-4 & P0-6: _bank_residence on distributed & _scalar_model_residence
# ---------------------------------------------------------------------------
def test_bank_residence_distributed_and_oneshot_scalar_model_residence(mesh, monkeypatch, tmp_path):
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io.tangential_store import ResidentSectorModel
    from gw import tangential_constructor as tc, tangential_screening as ts
    from gw.tangential_recipe import CapacityLedger, ROLE_CODES
    from runtime.padding import padded_mu_extent

    logical = 12
    indices = np.zeros((logical, 3), np.int32)
    indices[:, 0] = np.arange(logical)
    layout = build_square_grouped_shard_layout([0] * logical, (int(mesh.shape["x"]), int(mesh.shape["y"])))
    basis = PackedCentroidBasis(mesh, layout, indices, int(padded_mu_extent(logical, mesh)))
    meta = SimpleNamespace(
        nkx=4, nky=1, nkz=1, nk_tot=4, nspinor=2, nspinor_wfnfile=2, nspin=1,
        n_rmu=logical, n_rmu_padded=basis.n_packed, mu_basis=basis,
        fft_grid=(8, 1, 1), cell_volume=64.0,
        tangential_recipe=dict(
            version="wave5-test-v1",
            role_codes=dict(ROLE_CODES),
            z_ry=np.asarray([0.5j, 1.0j, 0.2 + 0.3j, 1.5j], dtype=np.complex128),
            role=np.asarray([ROLE_CODES["imaginary"], ROLE_CODES["imaginary"],
                             ROLE_CODES["line"], ROLE_CODES["held_imaginary"]], dtype=np.int8),
            distinct_id=np.arange(4, dtype=np.int64),
            held=np.asarray([False, False, False, True], dtype=bool),
            support_pair=np.zeros((4, 2), dtype=np.int64),
            fit_ids=np.asarray([0, 1, 2], dtype=np.int64),
            held_ids=np.asarray([3], dtype=np.int64),
            imaginary_width=4, infinity_width=4, line_direction_cap=4,
            pole_budget=8, multiplet_relative_tolerance=1e-6,
        ),
    )
    ledger = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=8 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    sym = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(4, dtype=np.int64))
    cfg_dist = SimpleNamespace(
        backend=SimpleNamespace(linalg="distributed"),
        debug=SimpleNamespace(write_w=False),
    )

    # Stub constructor_route to return unchanged "face" regardless of upstream -> must stay device-resident!
    monkeypatch.setattr(tc, "constructor_route", lambda *a, **kw: ("face", {}, None, 0, ()))
    resident, receipt = ts._bank_residence(meta, cfg_dist, mesh_xy=mesh, sym=sym,
                                           root=tmp_path, label="dist_test", photon=None)
    assert resident is not None
    assert receipt["residence"] == "device"
    resident.release()

    # If write_w=True, still returns file tier (None).
    cfg_write = SimpleNamespace(backend=SimpleNamespace(linalg="distributed"),
                                debug=SimpleNamespace(write_w=True))
    res_w, rec_w = ts._bank_residence(meta, cfg_write, mesh_xy=mesh, sym=sym,
                                      root=tmp_path, label="dist_write_w", photon=None)
    assert res_w is None and rec_w["residence"] == "file"

    # _scalar_model_residence: admits device-resident model AND releases prior model on repeat call.
    ident = dict(iteration_id="oneshot_0")
    ts.release_resident_model()
    m1, r1 = ts._scalar_model_residence(meta, 4, 8, mesh_xy=mesh, root=tmp_path, identity=ident)
    assert isinstance(m1, ResidentSectorModel) and r1["residence"] == "device"
    assert len(ts._RESIDENT_MODEL) == 1
    m2, r2 = ts._scalar_model_residence(meta, 4, 8, mesh_xy=mesh, root=tmp_path, identity=ident)
    assert isinstance(m2, ResidentSectorModel) and len(ts._RESIDENT_MODEL) == 1
    assert ts._RESIDENT_MODEL[0] is m2
    ts.release_resident_model()
    assert len(ts._RESIDENT_MODEL) == 0

    # Tight budget -> _scalar_model_residence falls back cleanly to file (None).
    tiny_ledger = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=128)
    tiny_ledger.live_stages = ()
    meta.tangential_capacity = tiny_ledger
    m_tiny, r_tiny = ts._scalar_model_residence(meta, 4, 8, mesh_xy=mesh, root=tmp_path, identity=ident)
    assert m_tiny is None and r_tiny["residence"] != "device"


# ---------------------------------------------------------------------------
# 4. P0-8: contour_block_accumulate_local ZGEMM parity & padding preservation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_out,n_groups,sets,live_t,live_o,out_block", [
    (1, 3, 1, 2, 1, None),
    (3, 4, 2, 5, 2, None),
    (17, 6, 2, 9, 13, None),
    (16, 8, 2, 16, 16, 4),
    (10, 4, 1, 0, 10, None),
    (10, 4, 1, 4, 0, None),
])
def test_contour_block_accumulate_local_zgemm_parity(n_out, n_groups, sets, live_t, live_o, out_block):
    from gw.contour_accumulator import contour_block_accumulate_local

    rng = np.random.default_rng(404 + n_out * 17 + sets * 3 + live_t)
    n_terms = n_groups * sets
    q, M, N, bm, bn = 3, 11, 9, 6, 5
    m0, n0 = 3, 2
    valid = np.array([4, 3], dtype=np.int32)

    acc0 = rng.normal(size=(n_out, q, M, N)) + 1j * rng.normal(size=(n_out, q, M, N))
    # Populate ALL contribution rows (including unused terms >= live_t) with nonzero values!
    contrib = rng.normal(size=(n_terms, q, bm, bn)) + 1j * rng.normal(size=(n_terms, q, bm, bn))
    proj = rng.normal(size=(n_terms, n_out)) + 1j * rng.normal(size=(n_terms, n_out))

    fn = jax.jit(lambda a, c, p, v, t, o: contour_block_accumulate_local(
        a, c, p, v, m0=m0, n0=n0, sets=sets, terms=t, outputs=o, out_block=out_block))
    got = np.asarray(fn(jnp.asarray(acc0), jnp.asarray(contrib), jnp.asarray(proj),
                        jnp.asarray(valid), jnp.int32(live_t), jnp.int32(live_o)))

    # Independent NumPy reference: groups = ceil(live_t / sets), only [0:live_o] outputs, [0:valid] elems.
    live_groups = (live_t + sets - 1) // sets
    used_terms = live_groups * sets
    ref = acc0.copy()
    if used_terms > 0 and live_o > 0:
        upd = np.einsum("to,tqmn->oqmn", proj[:used_terms, :live_o],
                        contrib[:used_terms, :, :valid[0], :valid[1]])
        ref[:live_o, :, m0:m0 + valid[0], n0:n0 + valid[1]] += upd

    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    # Untouched outputs and padding elements MUST be bit-exact.
    if live_o < n_out:
        np.testing.assert_array_equal(got[live_o:], acc0[live_o:])
    np.testing.assert_array_equal(got[:, :, :m0, :], acc0[:, :, :m0, :])
    np.testing.assert_array_equal(got[:, :, m0 + valid[0]:, :], acc0[:, :, m0 + valid[0]:, :])
    np.testing.assert_array_equal(got[:, :, :, :n0], acc0[:, :, :, :n0])
    np.testing.assert_array_equal(got[:, :, :, n0 + valid[1]:], acc0[:, :, :, n0 + valid[1]:])


# ---------------------------------------------------------------------------
# 5. P0-9 & P0-10: all_live HLO/parity, batched reciprocity, plane-wave diag,
#                  and zero-SciPy minimax constants
# ---------------------------------------------------------------------------
def test_minimax_constants_import_without_scipy():
    root = Path(__file__).parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "services" / "minimax" / "src"))
    code = (
        "import sys, minimax; "
        "vals = (minimax.RESPONSE_RULE_CAPACITY, minimax.RESPONSE_NODE_CAPACITY, minimax.RESPONSE_MAX_KAPPA); "
        "assert vals == (192, 384, 5000.0), vals; "
        "assert 'scipy' not in sys.modules, 'scipy loaded eagerly!'; "
        "assert 'minimax.response_rules' not in sys.modules, 'response_rules loaded eagerly!'; "
        "print('OK', vals)"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                         text=True, capture_output=True, timeout=30)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "OK (192, 384, 5000.0)" in res.stdout


def test_batched_reciprocity_census_and_plane_wave_local_diag(mesh):
    from gw import plane_wave_screening as pws, response_bank as rb

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 8 * max(px, py)
    nq = 6
    rng = np.random.default_rng(505)
    vals = rng.normal(size=(nq, n, n)) + 1j * rng.normal(size=(nq, n, n))
    vals[0] = 0.5 * (vals[0] + vals[0].T)
    vals[3] = 0.5 * (vals[3] + vals[3].T) + 1e-4 * rng.normal(size=(n, n))
    v_dev = _place(mesh, vals, P(None, "x", "y"))

    # Meta with kgrid (2, 2, 2): q_full = 0, 1, 2, 3, ... (all 2*i % 2 == 0 are TRIM).
    meta = SimpleNamespace(nkx=2, nky=2, nkz=2)
    qids = np.arange(nq, dtype=np.int64)
    trim = [0, 3]
    rec_batch, rec_ref = {}, {}
    rb._reciprocity_census_batch(rec_batch, v_dev, trim, qids, 0, 1.25, mesh)
    rb._resolve_reciprocity(rec_batch)
    for iq in trim:
        rb._reciprocity_census(rec_ref, rb._parent_row(v_dev, iq, mesh),
                               np.asarray([1.25j]), int(qids[iq]), iq, meta)
    rb._resolve_reciprocity(rec_ref)
    assert len(rec_batch["reciprocity_real_supports"]) == len(trim)
    for got_r, ref_r in zip(rec_batch["reciprocity_real_supports"], rec_ref["reciprocity_real_supports"]):
        assert got_r["q_parent"] == ref_r["q_parent"]
        assert got_r["q_full"] == ref_r["q_full"]
        assert got_r["u_ry"] == ref_r["u_ry"]
        np.testing.assert_allclose(got_r["defect"], ref_r["defect"], rtol=1e-14, atol=1e-15)

    # plane_wave_screening._diag_embed and _minus_diag local shard_map parity + no replicated eye.
    v_diag = rng.uniform(0.1, 2.0, size=(nq, n)).astype(np.complex128)
    emb = pws._diag_embed(mesh)(v_diag)
    emb_ref = v_diag[:, :, None] * np.eye(n, dtype=np.complex128)[None]
    np.testing.assert_allclose(_gather(emb), emb_ref, rtol=0, atol=0)

    nz = 3
    w_np = rng.normal(size=(nz, nq, n, n)) + 1j * rng.normal(size=(nz, nq, n, n))
    w_dev = _place(mesh, w_np, P(None, None, "x", "y"))
    head_np = rng.normal(size=(nz,)) + 1j * rng.normal(size=(nz,))
    for ig, hd in ((None, None), (0, head_np), (2, head_np)):
        got_wc = _gather(pws._minus_diag(mesh)(w_dev, v_diag, ig, hd))
        ref_wc = w_np - v_diag[None, :, :, None] * np.eye(n, dtype=np.complex128)[None, None]
        if ig is not None:
            ref_wc[:, ig, 0, 0] = hd
        np.testing.assert_allclose(got_wc, ref_wc, rtol=1e-14, atol=1e-14)


def test_round_program_all_live_zero_cond_hlo_and_parity(mesh):
    import distrib_la
    from gw.tangential_local import BATCH, round_program

    world = int(mesh.size)
    n, f_cols, r_inf, budget = 16, 12, 4, 8
    side = f_cols + r_inf
    native_eigh = distrib_la.plan("eigh", mesh, n=side, backend="off").native_fn
    rng = np.random.default_rng(606)

    # Build a synthetic valid batch of world parents.
    pts_np = np.broadcast_to(-np.geomspace(0.25, 9.0, f_cols).astype(np.complex128), (world, f_cols)).copy()
    act_np = np.ones((world, side), dtype=bool)
    live_np = np.ones((world,), dtype=bool)
    # Build exact Stieltjes Q, O, D, M1, M3 from positive poles lam_k > 0.
    n_poles = 6
    lam = np.linspace(0.5, 5.0, n_poles)
    q_np = np.zeros((world, n, f_cols), np.complex128)
    o_np = np.zeros((world, n, f_cols), np.complex128)
    d_np = np.zeros((world, n, f_cols), np.complex128)
    qi_np = np.zeros((world, n, r_inf), np.complex128)
    m1_np = np.zeros((world, n, r_inf), np.complex128)
    m3_np = np.zeros((world, n, r_inf), np.complex128)
    for w_i in range(world):
        b_mat = rng.normal(size=(n, n_poles)) + 1j * rng.normal(size=(n, n_poles))
        q_w = rng.normal(size=(n, f_cols)) + 1j * rng.normal(size=(n, f_cols))
        q_w /= np.linalg.norm(q_w, axis=0, keepdims=True)
        q_np[w_i] = q_w
        for j in range(f_cols):
            s = pts_np[w_i, j]
            w_s = (b_mat * (1.0 / (s - lam))[None, :]) @ b_mat.conj().T
            dw_s = (b_mat * (-1.0 / (s - lam) ** 2)[None, :]) @ b_mat.conj().T
            o_np[w_i, :, j] = w_s @ q_w[:, j]
            d_np[w_i, :, j] = dw_s @ q_w[:, j]
        qi_w, _ = np.linalg.qr(rng.normal(size=(n, r_inf)) + 1j * rng.normal(size=(n, r_inf)))
        qi_np[w_i] = qi_w
        m1_np[w_i] = 0.5 * (b_mat @ b_mat.conj().T) @ qi_w
        m3_np[w_i] = 0.5 * ((b_mat * lam[None, :]) @ b_mat.conj().T) @ qi_w

    args = (
        _place(mesh, live_np, P(BATCH)),
        _place(mesh, pts_np, P(BATCH)),
        _place(mesh, act_np, P(BATCH)),
        _place(mesh, q_np, P(BATCH)),
        _place(mesh, o_np, P(BATCH)),
        _place(mesh, d_np, P(BATCH)),
        (_place(mesh, qi_np, P(BATCH)), _place(mesh, m1_np, P(BATCH)), _place(mesh, m3_np, P(BATCH))),
    )
    prog_live = round_program(mesh, native_eigh, False, False, budget, False, None, budget, True)
    prog_cond = round_program(mesh, native_eigh, False, False, budget, False, None, budget, False)
    hlo_live = prog_live.lower(*args).compile().as_text()
    hlo_cond = prog_cond.lower(*args).compile().as_text()
    assert hlo_live.count("conditional(") < hlo_cond.count("conditional("), (
        "all_live=True round_program must omit outer lax.cond")
    res_live = prog_live(*args)
    res_cond = prog_cond(*args)
    # Poles and active masks must match bit-for-bit / machine precision.
    np.testing.assert_allclose(np.asarray(jax.device_get(res_live[2][0])),
                               np.asarray(jax.device_get(res_cond[2][0])), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(jax.device_get(res_live[2][1])),
                                  np.asarray(jax.device_get(res_cond[2][1])))
