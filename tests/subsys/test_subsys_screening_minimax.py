"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_screening_minimax.py``.

Covers: test_subsys_screening_minimax, test_w16_single_q_and_tile2d, test_w17_xla_compile_tangential, test_w18_lane4_compile_crusher.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_screening_minimax.py
# ==========================================================================
import ast
import configparser
import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh1x1, mesh2x2  # noqa: F401

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pencil_ref(zps, size, cols, steps):
    out = []
    rank = min(192, size, len(zps) * len(cols))
    for pad, step in steps:
        base = -pad + (np.arange(size)[:, None] + cols[None, :]) * step
        h, sh = [], []
        for z in zps:
            blk = 1.0 / (base - z)
            sc = 1.0 / np.linalg.norm(blk)
            h.append(sc * blk)
            sh.append(sc / (base + step - z))
        u, s, vh = np.linalg.svd(np.hstack(h), full_matrices=False)
        out.append((s[:rank], u[:, :rank].conj().T @ np.hstack(sh) @ vh[:rank].conj().T))
    return out


def _ref_little_group(plus_h, partner_h, *, qids, qfrac, rots, perm, wraps, active, kgrid, nsp):
    grid = np.asarray(kgrid, np.int64)
    denom = int(np.lcm.reduce(grid))
    scaled = np.stack(np.unravel_index(qids, tuple(grid)), 1) * (denom // grid)[None]
    w_r, wt_r = np.zeros_like(plus_h), np.zeros_like(partner_h)
    for p, pt in enumerate(scaled):
        rows = active[np.all((rots[active] @ pt - pt) % denom == 0, axis=1)]
        sc = 1.0 / float(rows.size)
        for s in map(int, rows):
            anti, pr = s >= nsp, perm[s]
            ph = np.exp(2j * np.pi * (wraps[s] @ qfrac[p]))
            gw = (partner_h if anti else plus_h)[p][np.ix_(pr, pr)]
            gwt = (plus_h if anti else partner_h)[p][np.ix_(pr, pr)]
            w_r[p] += sc * ((np.conj(ph)[:, None] * gw * ph[None]) if anti else (ph[:, None] * gw * np.conj(ph)[None]))
            wt_r[p] += sc * ((ph[:, None] * gwt * np.conj(ph)[None]) if anti else (np.conj(ph)[:, None] * gwt * ph[None]))
    return w_r, wt_r


def _make_even_pencil(rng, b, n, side, rank_true):
    lam = np.linspace(0.4, 8.0, rank_true)
    x = wf.cgrand(rng, b, rank_true, side) * np.geomspace(1.0, 1e-3, side)[None, None, :]
    b_ex = wf.cgrand(rng, b, n, rank_true)
    g = np.einsum("bki,bkj->bij", x.conj(), x)
    g = 0.5 * (g + np.conj(np.swapaxes(g, -1, -2)))
    h = np.einsum("bki,k,bkj->bij", x.conj(), lam, x)
    h = 0.5 * (h + np.conj(np.swapaxes(h, -1, -2)))
    return g, h, np.einsum("bnk,bkj->bnj", b_ex, x)


# ---------------------------------------------------------------------------
# 1. Response Pencils, Coulomb Stats/Algebra, Stream Skip & Reciprocity
# ---------------------------------------------------------------------------

def test_response_pencils_buckets_coulomb_stats_algebra_and_reciprocity(mesh2x2, monkeypatch):
    from jax._src import compiler
    from common.gpu_utils import device_budget_bytes
    from gw import plane_wave_screening as pws, response_bank as rb
    from gw.gw_init import _canonical_coulomb_stats, _canonical_coulomb_stats_program
    from gw import isdf_fitting
    from gw.response_pencil import DevicePencils, _HOST_PENCIL_MAX_SIZE, _bucket_extent, _use_bucketed_pencil
    from gw.tangential_directions import _SUBSPACE_EIGH_MIN_N
    from gw import w_isdf
    from lxkit import memory
    from symmetry_maps import QirrOperator, QirrTables
    import inspect

    # W18/W36 tuned constants & power-of-2 buckets
    assert _SUBSPACE_EIGH_MIN_N == 1024
    assert "len(_CHARGE_KCONV) >= 4" in inspect.getsource(w_isdf._charge_window_kconv)
    assert _HOST_PENCIL_MAX_SIZE == 256
    assert (_bucket_extent(200), _bucket_extent(400), _bucket_extent(800), _bucket_extent(1460), _bucket_extent(2000)) == (256, 512, 1024, 2048, 2048)

    # DevicePencils host SciPy zero-compile (<=64) + bucketed device path (>64) + SVD parity
    dp = DevicePencils()
    compiles = []
    orig_c = compiler.compile_or_get_cached
    monkeypatch.setattr(compiler, "compile_or_get_cached", lambda *a, **kw: (compiles.append(a[1]), orig_c(*a, **kw))[1])
    assert dp.prepare([(32, 2, 6), (64, 4, 8)]) == 0
    rng = np.random.default_rng(2026)
    steps = ((0.25, 0.31), (0.42, 0.19))
    for size, n_p, n_c in ((64, 2, 6),):
        zps = rng.uniform(0.1, 1.5, n_p) + 1j * rng.uniform(0.5, 2.5, n_p)
        cols = np.arange(n_c, dtype=np.int64) * 2
        got, ref = list(dp(zps, size, cols, steps)), _pencil_ref(zps, size, cols, steps)
        for (s, sh), (sr, shr) in zip(got, ref):
            live = sr > 1e-10 * sr[0]
            np.testing.assert_allclose(s[live], sr[live], rtol=1e-11, atol=1e-13)
            k = int(min(20, np.sum(sr > 1e-6 * sr[0])))
            ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
            np.testing.assert_allclose(ord_(np.linalg.eigvals(sh[:k, :k])), ord_(np.linalg.eigvals(shr[:k, :k])), rtol=2e-7, atol=2e-8)
    assert not compiles
    monkeypatch.setattr(compiler, "compile_or_get_cached", orig_c)
    # Device path for size > 64 (e.g. 260) matches host SciPy reference
    zps_d = rng.uniform(0.1, 1.5, 4) + 1j * rng.uniform(0.5, 2.5, 4)
    cols_d = np.arange(70, dtype=np.int64) * 2
    for (s, sh), (sr, shr) in zip(list(dp(zps_d, 260, cols_d, steps)), _pencil_ref(zps_d, 260, cols_d, steps)):
        live = sr > 1e-10 * sr[0]
        np.testing.assert_allclose(s[live], sr[live], rtol=1e-10, atol=1e-12)
        k = int(min(20, np.sum(sr > 1e-6 * sr[0])))
        ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
        np.testing.assert_allclose(ord_(np.linalg.eigvals(sh[:k, :k])), ord_(np.linalg.eigvals(shr[:k, :k])), rtol=2e-7, atol=2e-8)
    if _use_bucketed_pencil():
        assert dp.prepare([(1100, 12, 100), (1200, 10, 120), (1460, 8, 180), (1050, 16, 90)]) == 1

    # _canonical_coulomb_stats single compile + gamma checks
    device_budget_bytes()
    n, nq = 16, 12
    parents = np.zeros((4, n, n), np.complex128)
    for p in range(4):
        a = wf.cgrand(rng, 12, 12)
        parents[p, :12, :12] = a @ a.conj().T
    parents[0] = parents[0].real
    perm = np.tile(np.arange(n, dtype=np.int32), (4, 1)); perm[1, :12] = np.roll(np.arange(12), 3); perm[3] = perm[1]
    wraps = np.zeros((4, n, 3), np.int64); wraps[1, :12] = rng.integers(-1, 2, (12, 3)); wraps[3] = wraps[1]
    irr, sym = np.zeros(nq, np.int32), np.zeros(nq, np.int32); irr[1:4] = np.arange(1, 4)
    for r in range(1, nq // 2 + 1):
        if r >= 4:
            irr[r], sym[r] = 1 + r % 3, 1
        irr[nq - r], sym[nq - r] = irr[r], sym[r] + 2
    qpts = rng.uniform(-0.5, 0.5, (4, 3)); qpts[0] = 0.0
    op = QirrOperator.from_tables(wf.put(parents, mesh2x2, P(None, "x", "y")), QirrTables(irr, sym, qpts, perm, wraps, 2))
    _canonical_coulomb_stats_program.cache_clear()
    totals, pair, gamma, trace, herm = _canonical_coulomb_stats(op, (nq, 1, 1), return_gamma_checks=True)
    assert _canonical_coulomb_stats_program.cache_info().currsize == 1
    g0 = wf.gather(gamma)
    np.testing.assert_allclose(trace, float(np.trace(g0).real), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(herm[0], float(np.max(np.abs(g0 - g0.conj().T))), rtol=1e-13, atol=1e-15)
    assert totals[:2] == (0, 0) and pair[1] > 0.0

    # Dead constant-sentinel pad-diagonal helpers remain pruned from gw.isdf_fitting
    assert not hasattr(isdf_fitting, "_add_pad_diagonal_program")
    assert not hasattr(isdf_fitting, "add_pad_diagonal_sharded")

    # _coulomb_algebra local batch reshard & _quantize_room
    assert rb._quantize_room(20 * (1 << 30) + 12345) == rb._quantize_room(20 * (1 << 30) + 999999)
    assert rb._quantize_room(1024) == 1024 and rb._quantize_room(None) is None
    logical, nq5 = n - 3, int(mesh2x2.size) + 1
    idx = np.arange(logical, dtype=np.float64)
    u = np.exp(2j * np.pi * idx[:, None] * idx[None, :] / logical) / np.sqrt(logical)
    eigs = np.linspace(0.25, 3.0, logical); eigs[:3] = 0.0
    mats, exp_h, exp_hi, exp_r = [], [], [], []
    for q in range(nq5):
        lam = eigs * (1.0 + 0.1 * q)
        v = np.zeros((n, n), np.complex128); v[:logical, :logical] = (u * lam) @ u.conj().T; mats.append(v)
        h = np.zeros((n, n), np.complex128); h[:logical, :logical] = (u * np.sqrt(lam)) @ u.conj().T; exp_h.append(h)
        inv = np.where(lam > 0, 1.0 / np.sqrt(np.where(lam > 0, lam, 1.0)), 0.0)
        hi = np.zeros((n, n), np.complex128); hi[:logical, :logical] = (u * inv) @ u.conj().T; exp_hi.append(hi)
        exp_r.append(int(np.sum(lam > 0)))
    v_dev = wf.put(np.stack(mats), mesh2x2, P(None, "x", "y"))
    k1 = rb._coulomb_algebra(mesh2x2, n, logical, "local", 20 * (1 << 30) + 111)
    assert k1 is rb._coulomb_algebra(mesh2x2, n, logical, "local", 20 * (1 << 30) + 99999)
    h, hi, neg, ranks = k1.finish((v_dev,), rb._compiled(k1, (v_dev,))(v_dev))
    np.testing.assert_allclose(wf.gather(h), np.stack(exp_h), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(wf.gather(hi), np.stack(exp_hi), rtol=1e-9, atol=1e-9)
    assert not bool(jax.device_get(neg)) and np.array_equal(np.asarray(jax.device_get(ranks)), exp_r)

    # _reciprocity_census_batch + plane_wave_screening _diag_embed / _minus_diag + _resolve_stream_program skip
    vals = wf.cgrand(rng, 6, n, n)
    vals[0] = 0.5 * (vals[0] + vals[0].T); vals[3] = 0.5 * (vals[3] + vals[3].T) + 1e-4 * rng.standard_normal((n, n))
    vd = wf.put(vals, mesh2x2, P(None, "x", "y"))
    qids = np.arange(6, dtype=np.int64)
    rb_b, rb_r = {}, {}
    rb._reciprocity_census_batch(rb_b, vd, [0, 3], qids, 0, 1.25, mesh2x2); rb._resolve_reciprocity(rb_b)
    for iq in (0, 3):
        rb._reciprocity_census(rb_r, rb._parent_row(vd, iq, mesh2x2), np.asarray([1.25j]), int(qids[iq]), iq, SimpleNamespace(nkx=2, nky=2, nkz=2))
    rb._resolve_reciprocity(rb_r)
    for gr, rr in zip(rb_b["reciprocity_real_supports"], rb_r["reciprocity_real_supports"]):
        np.testing.assert_allclose(gr["defect"], rr["defect"], rtol=1e-14, atol=1e-15)
    v_diag = rng.uniform(0.1, 2.0, (6, n)).astype(np.complex128)
    np.testing.assert_allclose(wf.gather(pws._diag_embed(mesh2x2)(v_diag)), v_diag[:, :, None] * np.eye(n)[None], rtol=0, atol=0)
    w_np = wf.cgrand(rng, 3, 6, n, n); hd_np = wf.cgrand(rng, 3)
    for ig, hd in ((None, None), (0, hd_np), (2, hd_np)):
        ref_wc = w_np - v_diag[None, :, :, None] * np.eye(n)[None, None]
        if ig is not None:
            ref_wc[:, ig, 0, 0] = hd
        np.testing.assert_allclose(wf.gather(pws._minus_diag(mesh2x2)(wf.put(w_np, mesh2x2, P(None, None, "x", "y")), v_diag, ig, hd)), ref_wc, rtol=1e-14, atol=1e-14)
    built = []
    class _FakeExe:
        as_text = lambda self: ""
        memory_analysis = lambda self: SimpleNamespace(temp_size_in_bytes=64, output_size_in_bytes=64, alias_size_in_bytes=0, argument_size_in_bytes=0)
    monkeypatch.setattr(rb, "_program_compiled", lambda k, a, ahead=False: _FakeExe())
    monkeypatch.setattr(memory, "room", lambda **_kw: 1 << 30)
    st = dict(mesh=mesh2x2, build=lambda lay: (built.append(lay) or f"k:{lay}"), native=0, axis_min_bytes=10 << 30, force=None, variants={}, last_layout=None)
    assert rb._resolve_stream_program(st, ()) == "k:face" and built == ["face"]


# ---------------------------------------------------------------------------
# 2. Tangential Reduction, Reciprocity, Face Diagonal, Act-Pair, Head Fold, All-Live, Residence
# ---------------------------------------------------------------------------

def test_tangential_reduction_reciprocity_act_pair_round_and_bank_residence(mesh2x2, monkeypatch, tmp_path):
    import distrib_la
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io.tangential_store import ResidentBankPayload, ResidentSectorModel, _refuse_invalid
    from gw import tangential_constructor as tc, tangential_screening as ts
    from gw.head_correction import fold_cartesian_head_wings_sharded
    from gw.tangential_directions import _randomized_right_singular_vectors, _round_kernels, _rsvd_batch_kernel, device_index, port_extent
    from gw.tangential_execution import face_eigh, face_matmul, face_ritz_carrier
    from gw.tangential_gates import retained_moment_identity, sort_tangential_columns, tangential_reciprocity
    from gw.tangential_head import _factored_gamma_head_fold, _realized_gamma_body
    from gw.tangential_local import BATCH, _mm, batch_to_face, face_rows, round_program, store_pole_rows
    from gw.tangential_recipe import CapacityLedger, ROLE_CODES, shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import _face_diagonal_real, gram_rounding_floor, reduce_tangential_pencil
    from runtime.padding import padded_mu_extent
    from symmetry_maps import project_little_group_operator

    world, rng = int(mesh2x2.size), np.random.default_rng(802)
    face, rep = NamedSharding(mesh2x2, P(None, "x", "y")), NamedSharding(mesh2x2, P())
    n, side, budget = 32, 64, 12

    # 1. _face_diagonal_real + gram_rounding_floor + tangential_reciprocity (zero matrix all-gather)
    a = wf.cgrand(rng, 2, n, n); sym_r = 0.5 * (a + np.swapaxes(a, -1, -2)); val = sym_r.copy(); val[1] += 1e-3 * rng.standard_normal((n, n))
    a_h = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    ad, vd, rd = wf.put(a_h, mesh2x2, P(None, "x", "y")), wf.put(val, mesh2x2, P(None, "x", "y")), wf.put(sym_r, mesh2x2, P(None, "x", "y"))
    np.testing.assert_allclose(np.asarray(jax.device_get(_face_diagonal_real(ad, face))), np.real(np.diagonal(a_h, axis1=-2, axis2=-1)), rtol=1e-14, atol=1e-14)
    assert not [ln for ln in jax.jit(lambda x: _face_diagonal_real(x, face)).lower(ad).compile().as_text().splitlines() if "all-gather(" in ln and "c128[" in ln]
    got_rec = tangential_reciprocity(vd, rd, gates=gates)
    for row in range(2):
        np.testing.assert_allclose(float(jax.device_get(got_rec["model_relative"][row])), np.linalg.norm(val[row] - val[row].T) / np.linalg.norm(val[row]), rtol=1e-12, atol=1e-14)
    hlo_rec = jax.jit(lambda x, y: tangential_reciprocity(x, y, gates=gates, mesh=mesh2x2)).lower(vd, rd).compile().as_text()
    assert "collective-permute(" in hlo_rec and not [ln for ln in hlo_rec.splitlines() if "all-gather(" in ln and "c128[" in ln]
    sc_d, on_d = wf.put_rep(rng.uniform(0.5, 2.0, (2, n)), mesh2x2), wf.put_rep(rng.uniform(0.1, 3.0, (2, n)), mesh2x2)
    rd_d = dict(points=wf.put_rep(rng.standard_normal((2, n - 4)) + 1j * rng.uniform(0.2, 2.0, (2, n - 4)), mesh2x2),
                derivative_norm=wf.put_rep(rng.uniform(0.1, 3.0, (2, n - 4)), mesh2x2), rows=64)
    np.testing.assert_allclose(np.asarray(jax.device_get(gram_rounding_floor(sc_d, rd_d, on_d, finite=n - 4, matrix_sharding=face))),
                               np.asarray(jax.device_get(gram_rounding_floor(sc_d, rd_d, on_d, finite=n - 4, matrix_sharding=None))), rtol=1e-13, atol=1e-14)

    # 2. act_pair parity + batch_to_face slice + ResidentBankPayload finite check
    k_b = _round_kernels(mesh2x2, "batch")
    w_d, dw_d, x_d = (wf.put(wf.cgrand(rng, world, 16, c), mesh2x2, P(("x", "y"), None, None)) for c in (16, 16, 4))
    pts_d, j0 = wf.put_rep(np.asarray([0.3 + 0.7j], np.complex128), mesh2x2), device_index(mesh2x2, 0)
    for ordered in (False, True):
        o0, a0, o1, a1 = k_b.act_pair(ordered)(w_d, dw_d, j0, x_d, pts_d, j0)
        ro0, ra0 = k_b.act(False, (2, False) if ordered else None)(w_d, dw_d, j0, x_d, pts_d, j0)
        ro1, ra1 = k_b.act(True, (2, True) if ordered else None)(w_d, dw_d, j0, ro0, pts_d, j0)
        for g_, r_ in zip((o0, a0, o1, a1), (ro0, ra0, ro1, ra1)):
            np.testing.assert_allclose(wf.gather(g_), wf.gather(r_), rtol=1e-14, atol=1e-14)
    arr_d = wf.put(wf.cgrand(rng, world, 16, 24), mesh2x2, P(("x", "y"), None, None))
    np.testing.assert_array_equal(wf.gather(batch_to_face(mesh2x2, real=3, width=8)(arr_d)),
                                  wf.gather(face_rows(mesh2x2, (0, 1, 2), 8)(batch_to_face(mesh2x2)(arr_d))))
    bank = ResidentBankPayload(mesh2x2, carrier=16, label="subsys", memory_kind="device")
    bank.create_dataset("M1", shape=(2, 14, 14), dtype=np.complex128)
    gv = wf.cgrand(rng, 2, 16, 16)
    bank.write_slab("M1", wf.put(gv, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=True)
    bank._refuse_nonfinite_writes()
    rb_ = wf.gather(bank.read_slab("M1", shape=(2, 16, 16), offset=(0, 0, 0), dtype=np.complex128, partition_spec=P(None, "x", "y"), valid_shape=(2, 14, 14)))
    np.testing.assert_array_equal(rb_[:, :14, :14], gv[:, :14, :14])
    bv = gv.copy(); bv[0, 1, 1] = np.nan
    bank.write_slab("M1", wf.put(bv, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        bank._refuse_nonfinite_writes()
    _refuse_invalid([wf.put_rep(np.bool_(True), mesh2x2), True])
    with pytest.raises(ValueError):
        _refuse_invalid([wf.put_rep(np.bool_(True), mesh2x2), wf.put_rep(np.bool_(False), mesh2x2)])

    # 3. _factored_gamma_head_fold parity vs materialized fold (ordered/unordered x sym/nosym)
    n_mu, k_rank, vol = 16, 12, 137.5
    b_d = wf.put(wf.cgrand(rng, 1, n_mu, k_rank), mesh2x2, P(None, "x", "y"))
    v_np = wf.cgrand(rng, n_mu, n_mu); v_np = 0.5 * (v_np + v_np.conj().T)
    v_d = wf.put(v_np, mesh2x2, P("x", "y"))
    pol_d, cnt_d = wf.put_rep(np.sort(rng.uniform(0.3, 4.0, (1, k_rank))), mesh2x2), wf.put_rep(np.asarray([k_rank - 2], np.int64), mesh2x2)
    y_d, z_d = wf.put(wf.cgrand(rng, 3, 3, n_mu), mesh2x2, P(None, None, "x")), wf.put(wf.cgrand(rng, 3, n_mu, 3), mesh2x2, P(None, "y", None))
    nodes_np = np.asarray([0.2 + 0.3j, 0.5j, -0.3 + 0.7j], np.complex128)
    p0 = np.arange(n_mu, dtype=np.int32); p1 = np.roll(p0, n_mu // 2)
    for ordered, has_sym in ((False, True), (True, False)):
        sp = np.stack([p0, p1, p0, p1]) if has_sym else np.stack([p0, p0])
        rots = np.stack([np.eye(3, dtype=int), -np.eye(3, dtype=int), -np.eye(3, dtype=int), np.eye(3, dtype=int)]) if has_sym else np.stack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
        act = np.asarray([0, 1, 2, 3] if has_sym else [0], np.int32)
        nsp = 2 if has_sym else 1
        realize = lambda pl, pt: project_little_group_operator(pl, transposed_partner=pt, q_full_idx=np.asarray([0], np.int32), q_irr_frac=np.zeros((1, 3)), sym_mats_k=rots, sym_perm=sp, L_table=np.zeros((2 * nsp, n_mu, 3), np.int32), active_symmetry_rows=act, kgrid=(2, 2, 2), n_sym_spatial=nsp, mesh=mesh2x2)
        ev = _realized_gamma_body(mesh2x2, realize, ("off", distrib_la.ROUTE_BATCH_RESHARD), ordered=ordered)
        ref_f = np.stack([np.asarray(jax.device_get(fold_cartesian_head_wings_sharded(jnp.zeros((3, 3), jnp.complex128), y_d[i], ev(jnp.asarray(nodes_np[i], jnp.complex128), b_d, pol_d, cnt_d, v_d[None])[0], z_d[i], vol, mesh_xy=mesh2x2))) for i in range(3)])
        got_f = np.asarray(jax.device_get(_factored_gamma_head_fold(mesh2x2, ordered=ordered, has_sym=has_sym)(jnp.asarray(nodes_np), y_d, z_d, v_d, b_d, pol_d, cnt_d, jnp.asarray(sp[act]), jnp.asarray(act >= nsp), jnp.asarray(vol))))
        assert wf.rel_err(got_f, ref_f) < 1e-13

    # 4. _randomized_right_singular_vectors face layout + 3-fold multiplet closure
    n_sv, cap = 96, 10
    mats_sv = []
    for b in range(2):
        s = np.geomspace(10.0, 1e-6, n_sv)
        if b == 0:
            s[cap - 2:cap + 1] = s[cap - 2]
        mats_sv.append(wf.make_mat_with_svals(rng, n_sv, n_sv, s))
    w_sv = wf.put(np.stack(mats_sv), mesh2x2, P(None, "x", "y"))
    ep_sv, ext_sv = distrib_la.plan("eigh", mesh2x2, n=n_sv, budget_bytes=1 << 30), port_extent(mesh2x2)
    q_r, s_r = distrib_la.right_singular_vectors(w_sv, 1e-3, eigh_plan=ep_sv, column_extent=ext_sv, multiplet_tol=1e-6, max_rank=cap)
    q_g, s_g = _randomized_right_singular_vectors(w_sv, 1e-3, eigh_plan=ep_sv, column_extent=ext_sv, multiplet_tol=1e-6, max_rank=cap)
    assert len(s_g[0]) == cap + 1 and len(s_r[0]) == cap + 1
    np.testing.assert_allclose(s_g[0], s_r[0], rtol=1e-9, atol=1e-12)

    # 5. reduce_tangential_pencil keep_budget / carrier slice (local & face) + retained_moment_identity + store_pole_rows
    g_np, h_np, o_np = _make_even_pencil(rng, 2, n, side, rank_true=budget + 6)
    act_np = np.ones((2, side), bool); act_np[:, -2:] = False
    for m_ in (g_np, h_np):
        m_[:, -2:, :] = 0.0; m_[:, :, -2:] = 0.0
    o_np[:, :, -2:] = 0.0
    nat_e = distrib_la.plan("eigh", mesh2x2, n=side, backend="off").native_fn
    model_s, diag_s, coeff_s = reduce_tangential_pencil(tuple(map(jnp.asarray, (g_np, h_np, o_np))), jnp.asarray(act_np), eigh=lambda m_, cut=None: nat_e(m_), matmul=_mm, gates=gates, keep_budget=budget)
    assert model_s[0].shape == (2, n, budget) and bool(jnp.all(diag_s["gram_valid"]))
    sel = jnp.broadcast_to((jnp.arange(side)[:, None] == jnp.arange(side - 4, side)[None, :]), (2, side, 4)).astype(jnp.complex128)
    rm_slice = retained_moment_identity(tuple(map(jnp.asarray, (g_np, h_np, o_np))), coeff_s, model_s, 4, matmul=_mm)
    rm_mat = retained_moment_identity(tuple(map(jnp.asarray, (g_np, h_np, o_np))), coeff_s, model_s, sel, matmul=_mm)
    for k_ in ("M1", "M3"):
        assert float(jnp.max(rm_slice[k_])) < 1e-11
        np.testing.assert_allclose(np.asarray(rm_slice[k_]), np.asarray(rm_mat[k_]), rtol=1e-13, atol=1e-14)
    carrier = face_ritz_carrier(mesh2x2, budget)
    model_f, _, _ = reduce_tangential_pencil(tuple(wf.put(m_, mesh2x2, P(None, "x", "y")) for m_ in (g_np, h_np, o_np)), wf.put_rep(act_np, mesh2x2), eigh=face_eigh(mesh2x2, side, room=1 << 30, backend="auto").batched, matmul=face_matmul(mesh2x2), gates=gates, keep_budget=budget, matrix_sharding=face, carrier=carrier)
    ms_f, _ = sort_tangential_columns(model_f, matrix_sharding=face)
    ms_s, _ = sort_tangential_columns(model_s)
    k0 = int(np.asarray(jax.device_get(ms_f[2]))[0].sum())
    np.testing.assert_allclose(np.asarray(jax.device_get(ms_f[1]))[0, :k0], np.asarray(ms_s[1])[0, :k0], rtol=1e-11, atol=1e-12)
    op_, oc_ = store_pole_rows(mesh2x2, ((2, 6),), 6, (1, 0))((wf.put_rep(np.array([[2., 5., 1.], [3., 1., 1.]]), mesh2x2),), (wf.put_rep(np.array([[True, True, False], [True, False, False]]), mesh2x2),))
    np.testing.assert_array_equal(np.asarray(jax.device_get(oc_)), [1, 2])

    # 6. round_program all_live=True zero outer cond HLO & parity
    nf, f_c, r_i, b_r = 16, 12, 4, 8
    nat_r = distrib_la.plan("eigh", mesh2x2, n=f_c + r_i, backend="off").native_fn
    pts_r = np.broadcast_to(-np.geomspace(0.25, 9.0, f_c).astype(np.complex128), (world, f_c)).copy()
    lam = np.linspace(0.5, 5.0, 6)
    q_r, o_r, d_r, qi_r, m1_r, m3_r = (np.zeros((world, nf, k), np.complex128) for k in (f_c, f_c, f_c, r_i, r_i, r_i))
    for wi in range(world):
        bm = wf.cgrand(rng, nf, 6); qw = wf.cgrand(rng, nf, f_c); qw /= np.linalg.norm(qw, axis=0, keepdims=True); q_r[wi] = qw
        for j in range(f_c):
            s = pts_r[wi, j]
            o_r[wi, :, j] = ((bm * (1.0 / (s - lam))[None]) @ bm.conj().T) @ qw[:, j]
            d_r[wi, :, j] = ((bm * (-1.0 / (s - lam) ** 2)[None]) @ bm.conj().T) @ qw[:, j]
        qi_r[wi], _ = np.linalg.qr(wf.cgrand(rng, nf, r_i))
        m1_r[wi], m3_r[wi] = 0.5 * (bm @ bm.conj().T) @ qi_r[wi], 0.5 * ((bm * lam[None]) @ bm.conj().T) @ qi_r[wi]
    r_args = (wf.put(np.ones(world, bool), mesh2x2, P(BATCH)), wf.put(pts_r, mesh2x2, P(BATCH)), wf.put(np.ones((world, f_c + r_i), bool), mesh2x2, P(BATCH)),
              wf.put(q_r, mesh2x2, P(BATCH)), wf.put(o_r, mesh2x2, P(BATCH)), wf.put(d_r, mesh2x2, P(BATCH)),
              tuple(wf.put(a_, mesh2x2, P(BATCH)) for a_ in (qi_r, m1_r, m3_r)))
    pl, pc = round_program(mesh2x2, nat_r, False, False, b_r, False, None, b_r, all_live=True), round_program(mesh2x2, nat_r, False, False, b_r, False, None, b_r, all_live=False)
    assert pl.lower(*r_args).compile().as_text().count("conditional(") < pc.lower(*r_args).compile().as_text().count("conditional(")
    np.testing.assert_allclose(np.asarray(jax.device_get(pl(*r_args)[2][0])), np.asarray(jax.device_get(pc(*r_args)[2][0])), rtol=1e-13, atol=1e-14)

    # 7. _bank_residence (face spills to host; local stays on device) & _scalar_model_residence
    logical = 12
    idx_c = np.zeros((logical, 3), np.int32); idx_c[:, 0] = np.arange(logical)
    basis = PackedCentroidBasis(mesh2x2, build_square_grouped_shard_layout([0] * logical, (2, 2)), idx_c, int(padded_mu_extent(logical, mesh2x2)), (16, 4, 4))
    meta_r = SimpleNamespace(nkx=4, nky=1, nkz=1, nk_tot=4, nspinor=2, nspinor_wfnfile=2, nspin=1, n_rmu=logical, n_rmu_padded=basis.n_packed, mu_basis=basis, fft_grid=(8, 1, 1), cell_volume=64.0,
                             tangential_recipe=dict(version="w5", role_codes=dict(ROLE_CODES), z_ry=np.asarray([0.5j, 1j, 0.2 + 0.3j, 1.5j]), role=np.asarray([ROLE_CODES["imaginary"], ROLE_CODES["imaginary"], ROLE_CODES["line"], ROLE_CODES["held_imaginary"]], np.int8), distinct_id=np.arange(4, dtype=np.int64), held=np.asarray([False, False, False, True]), support_pair=np.zeros((4, 2), np.int64), fit_ids=np.arange(3, dtype=np.int64), held_ids=np.asarray([3], np.int64), imaginary_width=4, infinity_width=4, line_direction_cap=4, pole_budget=8, multiplet_relative_tolerance=1e-6))
    led = CapacityLedger(meta_r, mesh_xy=mesh2x2, device_budget_bytes=8 << 30); led.live_stages = (); meta_r.tangential_capacity = led
    sym_r2 = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(4, dtype=np.int64))
    monkeypatch.setattr(tc, "constructor_route", lambda *a, **kw: ("face", {}, None, 0, ()))
    res_f, rec_f = ts._bank_residence(meta_r, SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=False)), mesh_xy=mesh2x2, sym=sym_r2, root=tmp_path, label="f", photon=None)
    assert res_f is not None and rec_f["residence"] in ("host", "rank_file"); res_f.release()
    monkeypatch.setattr(tc, "constructor_route", lambda *a, **kw: ("local", {}, None, 0, ()))
    res_d, rec_d = ts._bank_residence(meta_r, SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=False)), mesh_xy=mesh2x2, sym=sym_r2, root=tmp_path, label="d", photon=None)
    assert res_d is not None and rec_d["residence"] == "device"; res_d.release()
    res_w, rec_w = ts._bank_residence(meta_r, SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=True)), mesh_xy=mesh2x2, sym=sym_r2, root=tmp_path, label="w", photon=None)
    assert res_w is None and rec_w["residence"] == "file"
    ts.release_resident_model()
    m1, r1 = ts._scalar_model_residence(meta_r, 4, 8, mesh_xy=mesh2x2, root=tmp_path, identity={"iteration_id": "0"})
    m2, _ = ts._scalar_model_residence(meta_r, 4, 8, mesh_xy=mesh2x2, root=tmp_path, identity={"iteration_id": "0"})
    assert isinstance(m1, ResidentSectorModel) and r1["residence"] == "device" and ts._RESIDENT_MODEL == [m2]
    ts.release_resident_model(); assert not ts._RESIDENT_MODEL
    tiny = CapacityLedger(meta_r, mesh_xy=mesh2x2, device_budget_bytes=128); tiny.live_stages = (); meta_r.tangential_capacity = tiny
    assert ts._scalar_model_residence(meta_r, 4, 8, mesh_xy=mesh2x2, root=tmp_path, identity={"iteration_id": "0"})[0] is None


# ---------------------------------------------------------------------------
# 3. Symmetry Projection, lr_channels, Ladder Head Fit/Streaming, CD-GW & Sector Sigma
# ---------------------------------------------------------------------------

def test_little_group_projection_fixed_q_lr_channels_ladder_cd_and_sector_sigma(mesh2x2, tmp_path, monkeypatch):
    from common import gpu_utils
    from gw import lr_channels as LC, screening_bse as sb, restart_q_storage, w_isdf
    from gw.cd import sigma as cd
    from gw.ladder_head_fit import fit_ladder_head_actions
    from gw.ladder_tangential import _first_sample_checks, _relative_difference
    from gw.mpa.sector_sigma import _merge_components, _placer, _set_q_rows, _zeros
    from gw.qgrid_symmetry import tangential_operator_realizer
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    from runtime import aot_memory
    from symmetry_maps import build_qgrid_trs_policy, project_little_group_operator, qgrid_trs, trs_project_self_negative_q_rows

    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda *_a, **_kw: 1 << 30)

    rng = np.random.default_rng(700)
    # 1. project_little_group_operator (local/nonlocal, TRS/non-TRS, c64, fast cache & compact HLO)
    grid, nsp, m = (4, 4, 4), 2, 16
    eye = np.eye(3, dtype=np.int32)
    rots = np.stack([eye, -eye, -eye, eye])
    id_p = np.arange(m, dtype=np.int32)
    L_inv = rng.integers(-1, 2, (m, 3), dtype=np.int32); L_z = np.zeros((m, 3), np.int32)
    L_tab = np.stack([L_z, L_inv, L_z, L_inv])
    for is_loc, trs_m, np_ in ((True, True, 3), (False, True, 3), (True, False, 18), (False, False, 3)):
        inv_p = np.array([i ^ 1 for i in range(m)], np.int32) if is_loc else np.roll(id_p, m // 2).astype(np.int32)
        sp = np.stack([id_p, inv_p, id_p, inv_p])
        qids = np.array([0, 32, 16], np.int32) if np_ == 3 else np.arange(np_, dtype=np.int32)
        qfr = np.stack(np.unravel_index(qids, grid), 1) / np.asarray(grid, float)[None]
        act = np.array([0, 1, 2, 3] if trs_m else [0, 1, 3], np.int32)
        ph, pth = wf.cgrand(rng, len(qids), m, m), wf.cgrand(rng, len(qids), m, m)
        pl, ptl = wf.put(ph, mesh2x2, P(None, "x", "y")), wf.put(pth, mesh2x2, P(None, "x", "y"))
        gw, gwt = project_little_group_operator(pl, transposed_partner=ptl, q_full_idx=qids, q_irr_frac=qfr, sym_mats_k=rots, sym_perm=sp, L_table=L_tab, active_symmetry_rows=act, kgrid=grid, n_sym_spatial=nsp, mesh=mesh2x2)
        rw, rwt = _ref_little_group(ph, pth, qids=qids, qfrac=qfr, rots=rots, perm=sp, wraps=L_tab, active=act, kgrid=grid, nsp=nsp)
        np.testing.assert_allclose(wf.gather(gw), rw, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(wf.gather(gwt), rwt, rtol=1e-13, atol=1e-13)
        if is_loc and np_ == 3:
            gw32, _ = project_little_group_operator(wf.put(ph.astype(np.complex64), mesh2x2, P(None, "x", "y")), transposed_partner=wf.put(pth.astype(np.complex64), mesh2x2, P(None, "x", "y")), q_full_idx=qids, q_irr_frac=qfr, sym_mats_k=rots, sym_perm=sp, L_table=L_tab, active_symmetry_rows=act, kgrid=grid, n_sym_spatial=nsp, mesh=mesh2x2)
            assert gw32.dtype == jnp.complex64 and wf.rel_err(wf.gather(gw32), rw.astype(np.complex64)) < 1e-5
        if is_loc and np_ == 18:
            ax_id = SimpleNamespace(pack_permutations_host=lambda a, require_local=False: np.asarray(a, np.int32), pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, np.int32))
            meta_lg = SimpleNamespace(mu_basis=SimpleNamespace(mesh_xy=mesh2x2, n_logical=m, n_packed=m, active_mask=np.ones(m, bool), layout=SimpleNamespace(axis=ax_id)))
            hdr = dict(recipe=dict(operator_realization=shared_real_pole_v1_r3b["operator_realization"]), representation="scalar-ordered-ph", nspinor=2, q_order="canonical-full-flat", q_shift=np.zeros(3), grid=grid, n_mu_logical=m, n_q_irr=len(qids), q_irr_full_idx=qids, qirr=dict(n_sym_spatial=nsp, irr_idx_q=np.zeros(64, np.int32), sym_idx_q=np.zeros(64, np.int32), q_irr_frac=qfr, sym_perm=sp, L_table=L_tab), operations=dict(rows=np.arange(4, dtype=np.int32), antiunitary=np.arange(4) >= 2, rotation=rots, authorized_rows=act, typing_source="t"))
            rz = tangential_operator_realizer(meta_lg, hdr, q_full_idx=qids, mesh_xy=mesh2x2)
            np.testing.assert_allclose(wf.gather(rz(pl, ptl)[0]), rw, rtol=1e-13, atol=1e-13)
            proj = list(qgrid_trs._LITTLE_GROUP_FAST_CACHE.values())[-1][1]
            assert len(proj.lower(pl, ptl).as_text().splitlines()) < 700

    # 2. QgridTrsPolicy.project_fixed_q
    qids4 = np.array([0, 1, 32], np.int32)
    pol_t = build_qgrid_trs_policy(trs_measured=True, irr_idx_q=np.arange(64, dtype=np.int32), sym_idx_q=np.zeros(64, np.int32), q_irr_full_idx=np.arange(64, dtype=np.int32), kgrid=grid, n_sym_spatial=1, context="t")
    pol_f = build_qgrid_trs_policy(trs_measured=False, irr_idx_q=np.arange(64, dtype=np.int32), sym_idx_q=np.zeros(64, np.int32), q_irr_full_idx=np.arange(64, dtype=np.int32), kgrid=grid, n_sym_spatial=1, context="f")
    oph = wf.cgrand(rng, 3, 8, 8); opd = wf.put(oph, mesh2x2, P(None, "x", "y"))
    exp_o = oph.copy(); exp_o[[0, 2]] = np.real(oph[[0, 2]])
    out_t, rem_t = pol_t.project_fixed_q(opd, qids4)
    np.testing.assert_allclose(wf.gather(out_t), exp_o, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(wf.gather(trs_project_self_negative_q_rows(opd, qids4, kgrid=grid)), exp_o, rtol=1e-14, atol=1e-14)
    assert rem_t == pytest.approx(np.max(np.abs(oph[[0, 2]] - np.conj(oph[[0, 2]]))) / np.max(np.abs(oph)), rel=1e-13)
    assert pol_f.project_fixed_q(opd, qids4)[1] is None

    # 3. lr_channels 3 cached executables (0 repeat compiles) & parity
    nq, nl, log_ = 3, 2, 12
    F_ = 0.02 * wf.cgrand(rng, nq, nl, log_); X_ = 0.02 * wf.cgrand(rng, nq, log_, log_)
    chi_ = -X_ @ X_.conj().transpose(0, 2, 1)
    v_ = np.array([[0.0, 0.2], [0.1, 0.3], [0.4, 0.05]])
    V_ = 0.5 * np.eye(log_)[None] + np.einsum("qam,qa,qan->qmn", F_.conj(), v_, F_)
    W_ = np.linalg.solve(np.eye(log_)[None] - V_ @ chi_, V_)
    G_r = F_ + (F_ @ chi_) @ W_; Q_r = G_r @ (chi_ @ F_.conj().transpose(0, 2, 1))
    A_r = np.eye(nl)[None] + Q_r * v_[:, None, :]
    exp_Ft, exp_P = np.linalg.solve(A_r, G_r), np.linalg.solve(A_r, Q_r)
    exp_P = 0.5 * (exp_P + exp_P.conj().transpose(0, 2, 1))
    fdev, cdev, wdev = wf.put(F_, mesh2x2, P(None, None, ("x", "y"))), wf.put(chi_, mesh2x2, P(None, "x", "y")), wf.put(W_, mesh2x2, P(None, "x", "y"))
    q3 = np.array([[0., 0., 0.], [0.2, 0., 0.], [-0.2, 0., 0.]])
    monkeypatch.setattr(LC, "read_channel_rows", lambda *a, **kw: (fdev, SimpleNamespace(v=v_, gvec=np.zeros((nq, nl, 3), np.int32)), 0, "point", log_))
    monkeypatch.setattr(w_isdf, "_w_solve_pref_scalar", lambda meta: 1.0)
    cap_lr = {}; monkeypatch.setattr(restart_q_storage, "deposit_lr_channels", lambda p: cap_lr.update(p))
    (tmp_path / "tmp").mkdir(exist_ok=True); (tmp_path / "tmp" / "zeta_q.h5").touch()
    LC._LR_COMPILED.clear()
    cfg_l = SimpleNamespace(input_dir=str(tmp_path), head=SimpleNamespace(mc_average_vcoul_body=False))
    meta_l = SimpleNamespace(sys_dim=3, mu_basis=None, kgrid=(3, 1, 1))
    LC.finish(LC.begin(cdev, config=cfg_l, meta=meta_l, sym=None, centroid_indices=None, wedge=({"q_irr_frac": q3},), mesh_xy=mesh2x2), wdev)
    assert len(LC._LR_COMPILED) == 3
    np.testing.assert_allclose(wf.gather(cap_lr["Ft"]), exp_Ft, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(cap_lr["P"], exp_P, rtol=3e-14, atol=3e-14)
    k_before = set(LC._LR_COMPILED)
    LC.finish(LC.begin(cdev, config=cfg_l, meta=meta_l, sym=None, centroid_indices=None, wedge=({"q_irr_frac": q3},), mesh_xy=mesh2x2), wdev)
    assert set(LC._LR_COMPILED) == k_before

    # 4. ladder_tangential checks + ladder_head_fit (2 batched callbacks)
    wc_ = wf.put(wf.cgrand(rng, 2, 8, 8), mesh2x2, P(None, "x", "y"))
    got_ck = np.asarray(jax.device_get(_first_sample_checks(mesh2x2)(wc_, wc_ + 1e-8, wf.put(np.zeros((2, 8, 8), np.complex128), mesh2x2, P(None, "x", "y")), wf.put(np.full((2, 8, 8), 2.0 + 0j), mesh2x2, P(None, "x", "y")), wf.put(np.full((2, 8, 8), 1e-9 + 0j), mesh2x2, P(None, "x", "y")), wf.put(np.full((2, 8, 8), 0.5 + 0j), mesh2x2, P(None, "x", "y")))))
    assert got_ck[0] == pytest.approx(float(jax.device_get(_relative_difference(mesh2x2)(wc_, wc_ + 1e-8))), rel=1e-14) and got_ck[1] == 0.0
    om, res = np.array([0.07, 0.23, 0.9, 2.7]), np.array([0.03, 0.17, 0.8, 0.3])
    bsizes = []
    def ev_h(z):
        bsizes.append(len(z)); s = z[:, None] ** 2
        return dict(z=z, Wc=np.sum(2 * om * res / (s - om ** 2), 1), dWc_ds=-np.sum(2 * om * res / (s - om ** 2) ** 2, 1), vc0=12.0, M1=np.sum(om * res), M3=np.sum(om ** 3 * res))
    rec_h = dict(eta_ev=0.25, bank_rule_tolerance=1e-8, direction_cutoff=1e-3, accuracy="production", fit_ids=[0, 1, 2], held_ids=[3, 4], z_ry=[0.3 + 0.15j, 0.8 + 0.15j, 1.5 + 0.15j, 0.55 + 0.15j, 0.4j], distinct_id=[0, 1, 2, 3, 4])
    assert fit_ladder_head_actions(ev_h, rec_h, [0j, 0.4 + 0.2j, 1j, 2 + 0.2j], gap=0.12, mesh=mesh2x2)[0]["completion"] is True and len(bsizes) == 2

    # 5. CD-GW cached kernels, donated Dyson, empty knot chunk skip & repeat bit-exact
    assert len(cd.cd_accumulator_code_digest()) == 64
    dp1, dv1 = cd.build_dyson_kernels(mesh2x2, n=8, pref=-0.5)
    assert dp1 is cd.build_dyson_kernels(mesh2x2, n=8, pref=-0.5)[0]
    assert cd.qz_flat_programs(mesh2x2, nq_irr=4, n=8) is cd.qz_flat_programs(mesh2x2, nq_irr=4, n=8)
    assert cd.cd_to_qpar_program(mesh2x2, 2) is cd.cd_to_qpar_program(mesh2x2, 2)
    A_d = wf.cgrand(rng, 4, 8, 8); H_d = 0.05 * (A_d + A_d.conj().transpose(0, 2, 1))
    ch_d, dch_d = 0.02 * wf.cgrand(rng, 4, 8, 8), 0.01 * wf.cgrand(rng, 4, 8, 8)
    sp_b = P(("x", "y"), None, None)
    wc_g, dw_g = dp1(wf.put(H_d, mesh2x2, sp_b), wf.put(ch_d, mesh2x2, sp_b), wf.put(dch_d, mesh2x2, sp_b))
    wv_g = dv1(wf.put(H_d, mesh2x2, sp_b), wf.put(ch_d, mesh2x2, sp_b))
    X_d = -0.5 * (H_d @ ch_d @ H_d); eye8 = np.eye(8)[None]
    wc_r = H_d @ (X_d @ np.linalg.solve(eye8 - X_d, np.broadcast_to(eye8, X_d.shape))) @ H_d
    np.testing.assert_allclose(wf.gather(wc_g), wc_r, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(wf.gather(wv_g), wc_r, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(wf.gather(dw_g), (wc_r + H_d @ H_d) @ (-0.5 * dch_d) @ (wc_r + H_d @ H_d), rtol=1e-13, atol=1e-13)
    # End-to-end CD-GW empty chunk skip + repeat parity
    g22, nk4, nb8, nc8 = (2, 2, 1), 4, 8, 8
    enk = np.sort(rng.uniform(-0.4, 0.5, (nk4, nb8)), 1); enk[:, 4:] += 0.35
    occ = (np.arange(nb8)[None] < 4).astype(float) * np.ones((nk4, 1))
    kq = np.array([[np.ravel_multi_index(tuple((np.array(np.unravel_index(k, g22)) - np.array(np.unravel_index(q, g22))) % g22), g22) for k in range(nk4)] for q in range(nk4)])
    sym_c = SimpleNamespace(q_irr_full_idx=np.arange(nk4), kq_map=kq.T, irr_idx_k=np.arange(nk4), sym_idx_k=np.zeros(nk4, int), sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk4)
    meta_c = SimpleNamespace(kgrid=g22, nkx=2, nky=2, nkz=1, nk_tot=nk4, nspin=1, nspinor_wfnfile=1, b_id_4_chi_user=nb8, mu_basis=SimpleNamespace(n_packed=nc8, n_logical=nc8, pack_operator=None))
    wfns_c = SimpleNamespace(enk=wf.put_rep(enk, mesh2x2), occ=wf.put_rep(occ, mesh2x2), slices=SimpleNamespace(sigma=slice(2, 6), sigma_sum=slice(0, nb8), full=slice(0, nb8), b0=0, b4_logical=nb8), psi_nmu=wf.put(wf.cgrand(rng, nk4, nb8, 1, nc8) / 4, mesh2x2, P(None, "x", None, "y")), green_parent=None)
    B_c = wf.cgrand(rng, nk4, nc8, nc8) / 40; A2 = wf.cgrand(rng, nk4, nc8, nc8) / 6
    Vq_c = np.einsum("qij,qkj->qik", A2, A2.conj()) + 0.3 * np.eye(nc8)[None]
    monkeypatch.setattr(cd, "bank_chi0", lambda w_, m_, ms_, z_ry, **kw: (lambda pts: wf.put(ms_, B_c[None] / (np.asarray(pts, np.complex128).ravel()[:, None, None, None] - 0.9) - np.conj(np.swapaxes(B_c, 1, 2))[None] / (np.asarray(pts, np.complex128).ravel()[:, None, None, None] + 0.9), P(None, None, "x", "y")) if False else wf.put(B_c[None] / (np.asarray(pts, np.complex128).ravel()[:, None, None, None] - 0.9) - np.conj(np.swapaxes(B_c, 1, 2))[None] / (np.asarray(pts, np.complex128).ravel()[:, None, None, None] + 0.9), ms_, P(None, None, "x", "y")), dict(source="test", points=int(np.asarray(z_ry).size), windows=len(kw.get("windows") or []), rule_groups=[dict(sampled_error=0.0)], rule_nodes=0, rule_tolerance=float(kw["rule_tolerance"]), band_windows=None)))
    d_calls, orig_bd = [], cd.build_dyson_kernels
    monkeypatch.setattr(cd, "build_dyson_kernels", lambda m_, *, n, pref: (lambda *a: (d_calls.append(1) or orig_bd(m_, n=n, pref=pref)[0](*a)), orig_bd(m_, n=n, pref=pref)[1]))
    hdl = dict(V_q=wf.put(Vq_c, mesh2x2, P(None, "x", "y")), imaginary_nodes=6, knot_step_ev=1.5, residue_reach_ev=25.0, knot_chunk=1, band_tile=0)
    r1 = cd.compute_sigma_c_cd_omega_grid(wfns_c, hdl, meta_c, mesh2x2, sym=sym_c, config=None, omega_grid_ry=np.linspace(-0.2, 0.2, 3), efermi_ry=float(0.5 * (enk[:, 3].max() + enk[:, 4].min())), regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=None)
    assert len(d_calls) < 15
    c_before = (len(cd._CONTRACTION_KERNELS), len(cd._DYSON_KERNELS), len(cd._QZ_FLAT_PROGRAMS), len(cd._TO_QPAR_PROGRAMS), cd._cd_jit.cache_info().currsize)
    r2 = cd.compute_sigma_c_cd_omega_grid(wfns_c, hdl, meta_c, mesh2x2, sym=sym_c, config=None, omega_grid_ry=np.linspace(-0.2, 0.2, 3), efermi_ry=float(0.5 * (enk[:, 3].max() + enk[:, 4].min())), regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=None)
    assert (len(cd._CONTRACTION_KERNELS), len(cd._DYSON_KERNELS), len(cd._QZ_FLAT_PROGRAMS), len(cd._TO_QPAR_PROGRAMS), cd._cd_jit.cache_info().currsize) == c_before
    np.testing.assert_allclose(wf.gather(r2.sigma_c_kij), wf.gather(r1.sigma_c_kij), rtol=0, atol=0)

    # 6. sector_sigma named jits + zero jit(lambda) AST guard across 8 owned files
    z4 = _zeros(mesh2x2, (4, 8, 8))()
    np.testing.assert_array_equal(wf.gather(_set_q_rows(mesh2x2)(z4, wf.put(np.ones((2, 8, 8), np.complex128), mesh2x2, P(None, "x", "y")), jnp.int32(1)))[1:3], np.ones((2, 8, 8)))
    rh = wf.cgrand(rng, 2, 4, 3, 6); mg = _merge_components(mesh2x2, rh.shape)(wf.put(rh, mesh2x2, P(None, "x", None, "y")))
    np.testing.assert_array_equal(wf.gather(_placer(mesh2x2, P(None, "x", None))(mg)), rh.reshape(2, 12, 6))
    for rel in ("services/symmetry_maps/src/symmetry_maps/qgrid_trs.py", "src/gw/qgrid_symmetry.py", "src/gw/cd/sigma.py", "src/gw/ladder_tangential.py", "src/gw/ladder_head_fit.py", "src/gw/lr_channels.py", "src/gw/screening_bse.py", "src/gw/mpa/sector_sigma.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(), filename=rel)
        cached_ids = {
            id(sub)
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and any(
                (isinstance(d, ast.Name) and d.id in {"lru_cache", "cache"})
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in {"lru_cache", "cache"})
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in {"lru_cache", "cache"})
                for d in fn.decorator_list
            )
            for sub in ast.walk(fn)
        }
        for node in ast.walk(tree):
            if id(node) in cached_ids:
                continue
            assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "jit" and node.args and isinstance(node.args[0], ast.Lambda)), rel


# ---------------------------------------------------------------------------
# 4. ZStore Gamma-Only, Dipole Parent Window, Contour ZGEMM, Node Poly & Spole Moments
# ---------------------------------------------------------------------------

def test_zstore_gamma_dipole_window_contour_zgemm_node_poly_and_spole_moments(mesh2x2, tmp_path, monkeypatch):
    from common import gpu_utils
    from ffi import fft as F
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import read_dipole_parent_window
    from gw.contour_accumulator import contour_block_accumulate_local
    from gw.qsgw_head import head_storage_extent
    from gw.w_isdf import _get_chi_fractional_contour_kernel_face
    from isdf import zeta_mubatch as zmb
    from gw import centroid_k_unfold as cku
    from lxkit import memory
    from runtime.padding import padded_axis

    world, px, py = int(mesh2x2.size), int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"])
    rng = np.random.default_rng(202)

    # 1. ZStore Gamma-only Q=1 < P face read (host & disk)
    q, mu, g_tile = 1, world * 4, py * 4
    n_g, slots, live_mu = g_tile * 2 - 1, 2 * world * 4, world * 4 - 2
    pfs = np.full(mu, -1, np.int32); pfs[:live_mu] = (2 * np.arange(live_mu, dtype=np.int32) + 1) % slots
    raw = np.zeros((q, mu, g_tile * 2), np.complex128); raw[:, :live_mu, :n_g] = wf.cgrand(rng, q, live_mu, n_g)
    src = np.zeros((q, slots, g_tile * 2), np.complex128); src[:, pfs[:live_mu], :] = raw[:, :live_mu, :]
    fac = wf.put(np.broadcast_to((1.0 / 3.0) * np.eye(mu, dtype=np.complex128), (q, mu, mu)).copy(), mesh2x2, P(None, "x", "y"))
    v_tab = rng.uniform(0.5, 2.0, (q, n_g)).astype(np.complex128)
    keep = np.asarray([[0, n_g - 1]], np.int32)
    memory.set_budget(1 << 32)
    for plc in ("host", "disk"):
        sc_p = tmp_path / f"zs_{plc}.h5"
        st = zmb.ZStore(mesh=mesh2x2, q_axis=padded_axis(q, world, name="gq"), mu_pad=mu, g_axis=padded_axis(n_g, g_tile, name="gG"), b=mu, n_batch=2, packed_from_slot=pfs, placement=plc, scratch_path=str(sc_p) if plc == "disk" else None)
        for beta in range(2):
            st.write_batch(beta, wf.put(src[:, beta * mu:(beta + 1) * mu, :], mesh2x2, P(None, ("x", "y"), None)))
        zeta = zmb.ZetaG(st, mesh=mesh2x2, L_q=fac, lu_piv=None, solver_kind="rank_truncate", batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None, ngk_per_q=np.asarray([n_g], np.int32), gvec_components=np.zeros((q, 3, n_g), np.int32), path=str(sc_p))
        _, _, tsh, _ = zmb._read_programs(st)
        assert st._read_layout == "face" and tsh.sharding.spec == P(None, "x", "y") and zmb._local_bytes(tsh) == (q * mu * g_tile * 16) // world
        with patch.object(gpu_utils, "shared_device_room", return_value=1 << 30):
            V_out = zeta.contract_v(v_tab, keep=keep)
        ez = raw[:, :, :n_g] / 9.0
        np.testing.assert_allclose(wf.gather(V_out), np.einsum("qmg,qg,qng->qmn", ez.conj(), v_tab, ez), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(wf.gather(zeta.shell), ez[:, :, [0, n_g - 1]], rtol=1e-12, atol=1e-13)
        st.close()

    # 2. read_dipole_parent_window sharded carrier tile
    nk, nb, b0, b1 = 6, 13, 2, 11
    car = head_storage_extent(mesh2x2, b1 - b0)
    raw_d = wf.cgrand(rng, 3, nk, nb, nb)
    dp_p = tmp_path / "dip.h5"
    with h5py.File(dp_p, "w") as f:
        f.attrs.update(format_version=2, band_min=0, band_max=nb, nbands=nb, nk=nk, basis="dft", prov_wfn_sha256="w3")
        f["dipole_cart"] = raw_d; f["band_energies"] = np.zeros((nk, nb)); set_commit_state(f, True)
    for prows in (np.asarray([4, 1, 5, 0], np.int64), np.arange(nk, dtype=np.int64)):
        ref = read_dipole_parent_window(str(dp_p), prows, b0, b1, nk_full=nk, mesh=mesh2x2)
        sh = read_dipole_parent_window(str(dp_p), prows, b0, b1, nk_full=nk, mesh=mesh2x2, carrier=car)
        assert sh.sharding.spec == P(None, None, "x", "y") and sh.shape == (3, len(prows), car, car)
        np.testing.assert_array_equal(wf.gather(sh)[:, :, :b1 - b0, :b1 - b0], np.moveaxis(ref, 1, 0))

    # 3. contour_block_accumulate_local ZGEMM parity & bit-exact padding
    for n_out, ng, sets, lt, lo, ob in ((1, 3, 1, 2, 1, None), (17, 6, 2, 9, 13, None), (16, 8, 2, 16, 16, 4), (10, 4, 1, 0, 10, None), (10, 4, 1, 4, 0, None)):
        nt, m0, n0, valid = ng * sets, 3, 2, np.array([4, 3], np.int32)
        acc0, ct, pr = wf.cgrand(rng, n_out, 3, 11, 9), wf.cgrand(rng, nt, 3, 6, 5), wf.cgrand(rng, nt, n_out)
        got = np.asarray(jax.jit(lambda a, c, p, v, t, o: contour_block_accumulate_local(a, c, p, v, m0=m0, n0=n0, sets=sets, terms=t, outputs=o, out_block=ob))(jnp.asarray(acc0), jnp.asarray(ct), jnp.asarray(pr), jnp.asarray(valid), jnp.int32(lt), jnp.int32(lo)))
        used = ((lt + sets - 1) // sets) * sets
        ref = acc0.copy()
        if used > 0 and lo > 0:
            ref[:lo, :, m0:m0 + 4, n0:n0 + 3] += np.einsum("to,tqmn->oqmn", pr[:used, :lo], ct[:used, :, :4, :3])
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
        if lo < n_out:
            np.testing.assert_array_equal(got[lo:], acc0[lo:])

    # 4. w_isdf direct node_poly frequency & moment reuse (0 recompiles)
    n_mu = 4 * max(px, py)
    psi_mun = wf.put(wf.cgrand(rng, 2, 1, n_mu, 4), mesh2x2, P(None, None, "x", "y"))
    psi_nmu = wf.put(wf.cgrand(rng, 2, 4, 1, n_mu), mesh2x2, P(None, "x", None, "y"))
    enk = np.asarray([[-1.2, -0.5, 0.8, 1.7], [-1.0, -0.3, 0.9, 2.0]])
    f_np = np.asarray([[1., 1., 0., 0.], [1., 1., 0., 0.]]); u_np = 1.0 - f_np
    enk_d, f_d, u_d = (wf.put(a, mesh2x2, P(None, None)) for a in (enk, f_np, u_np))
    z_c = lambda: wf.put(np.zeros((2, 1, n_mu, n_mu), np.complex128), mesh2x2, P(None, None, "x", "y"))
    with F.xla_reference():
        kp = _get_chi_fractional_contour_kernel_face(mesh2x2, (2, 1, 1), 2, (2, 4, n_mu, 1), layout="face", selected_q=(0,), pair_mode="direct", bank_carry=True, ordered=False, node_poly=True)
        kl = _get_chi_fractional_contour_kernel_face(mesh2x2, (2, 1, 1), 2, (2, 4, n_mu, 1), layout="face", selected_q=(0,), pair_mode="direct", bank_carry=True, ordered=False, node_poly=False)
        tf = wf.put(np.asarray([0.2 + 0.1j, 0.5 + 0.2j, 0., 0.]), mesh2x2, P(None))
        wf_ = np.zeros((2, 2, 4), np.complex128); wf_[:, :, :2] = wf.cgrand(rng, 2, 2, 2)
        pu = np.zeros((2, 4, 4), np.complex128); pu[:, 0, :] = 1.0
        np.testing.assert_allclose(wf.gather(kp(tf, wf.put_rep(wf_, mesh2x2), psi_mun, psi_nmu, enk_d, f_d, u_d, wf.put_rep(np.asarray([-0.3, 0.8]), mesh2x2), wf.put_rep(pu, mesh2x2), z_c())),
                                   wf.gather(kl(tf, wf.put_rep(wf_, mesh2x2), psi_mun, psi_nmu, enk_d, f_d, u_d, wf.put_rep(np.asarray([-0.3, 0.8]), mesh2x2), z_c())), rtol=1e-13, atol=1e-14)
        c_sz = kp._cache_size()
        e0 = 0.25; erel = enk - e0; pm = np.zeros((2, 4, 4), np.complex128); fs, us = np.zeros((4, 2, 4), np.complex128), np.zeros((4, 2, 4), np.complex128)
        for i, (a_, b_) in enumerate(((1, 0), (0, 1), (2, 1), (0, 3))):
            pm[0, a_, i] = 1.0; pm[1, b_, i] = -1j; fs[i] = f_np * (erel ** a_); us[i] = -1j * u_np * (erel ** b_)
        wm = np.zeros((2, 2, 4), np.complex128); wm[0, 0] = [1., -1., 0.5, -0.5]; wm[1, 0] = [-1., 1., -0.5, 0.5]
        tm = wf.put(np.zeros(4, np.complex128), mesh2x2, P(None))
        got_m = kp(tm, wf.put_rep(wm, mesh2x2), psi_mun, psi_nmu, enk_d, f_d, u_d, wf.put_rep(np.asarray([e0, e0]), mesh2x2), wf.put_rep(pm, mesh2x2), z_c())
        assert kp._cache_size() == c_sz
        np.testing.assert_allclose(wf.gather(got_m), wf.gather(kl(tm, wf.put_rep(wm, mesh2x2), psi_mun, psi_nmu, enk_d, wf.put(fs, mesh2x2, P(None, None)), wf.put(us, mesh2x2, P(None, None)), wf.put_rep(np.asarray([e0, e0]), mesh2x2), z_c())), rtol=1e-13, atol=1e-14)

    # 5. spole moments lax.scan & q_store identity + best_owner_orbit_batches parity
    pf, pu2 = wf.cgrand(rng, 8, 6, 4), wf.cgrand(rng, 8, 8, 4)
    w_f = rng.standard_normal((4, 8, 6))
    Gf_ref = np.stack([np.einsum("knm,kn,knl->kml", pf, w_f[a], np.conj(pf)) for a in range(4)])
    _, Gf_scan = jax.lax.scan(lambda _, wa: (None, jnp.einsum("knm,kn,knl->kml", jnp.asarray(pf), wa, jnp.conj(jnp.asarray(pf)))), None, jnp.asarray(w_f))
    assert float(np.max(np.abs(np.asarray(Gf_scan) - Gf_ref))) < 1e-14
    neg_q = np.array([((-x) % 2) * 4 + ((-y) % 2) * 2 + ((-z) % 2) for x in range(2) for y in range(2) for z in range(2)])
    Vq_s = wf.cgrand(rng, 8, 4, 4); vR = np.fft.ifftn(Vq_s.reshape(2, 2, 2, 4, 4), axes=(0, 1, 2))
    assert np.max(np.abs(np.fft.fftn(2.0 * np.real(vR), axes=(0, 1, 2)).reshape(8, 4, 4) - (Vq_s + np.conj(Vq_s[neg_q])))) < 1e-13
    assert np.max(np.abs(np.fft.fftn(-2.0j * np.imag(vR), axes=(0, 1, 2)).reshape(8, 4, 4) - (np.conj(Vq_s[neg_q]) - Vq_s))) < 1e-13
    for trial in range(4):
        sizes = rng.integers(1, 20, 24).astype(np.int64)
        packing = ([np.arange(int(s), dtype=np.int64) for s in sizes], sizes, np.argsort(-sizes, kind="stable"))
        monkeypatch.setattr(cku, "_unfold_orbit_packing", lambda _p, _pk=packing: _pk)
        from isdf import route_g as _route_g
        monkeypatch.setattr(_route_g, "owner_orbit_batches", lambda _p, _m, _nr, *, c_target: int(c_target))
        zmb._BEST_ORBIT_BATCHES_CACHE.clear()
        got_c = zmb.best_owner_orbit_batches(SimpleNamespace(trial=trial), mu_pad=int(sizes.sum()), n_ranks=4, c_max=int(sizes.sum()))
        best_cost = min(-(-len(cku._partition_orbit_bins(packing, 1, c)[1]) // 4) * (cku._partition_orbit_bins(packing, 1, c)[2] + 1) for c in range(int(sizes.sum()), 0, -1))
        _, lg, wg = cku._partition_orbit_bins(packing, 1, got_c)
        assert -(-len(lg) // 4) * (wg + 1) == best_cost


# ---------------------------------------------------------------------------
# 5. Minimax Zero-SciPy Constants & Algorithmic Accuracy
# ---------------------------------------------------------------------------

def test_minimax_zero_scipy_constants_and_algorithmic_accuracy():
    import minimax
    from minimax.analytic_box import analytic_box_rule
    from minimax.complex_response import response_group_rules
    from minimax.levelled import certify_noncrossing, noncrossing_levelled
    from minimax.matsubara_rules import matsubara_response_rule
    from minimax.odd_laplace import augment_odd_laplace
    from minimax.solver import solve_noncrossing_imag
    from minimax.uniform_rule import boundary_samples, rule_roundoff_amplification

    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "services" / "minimax" / "src"))
    code = "import sys, minimax; v=(minimax.RESPONSE_RULE_CAPACITY, minimax.RESPONSE_NODE_CAPACITY, minimax.RESPONSE_MAX_KAPPA); assert v==(192,384,5000.0) and 'scipy' not in sys.modules and 'minimax.response_rules' not in sys.modules"
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=30)
    assert res.returncode == 0, res.stderr

    for R, eps in ((50.0, 1e-8), (200.0, 1e-10), (10000.0, 1e-12)):
        tau, w, _, err = noncrossing_levelled(R, eps)
        lo, up = certify_noncrossing(tau, w, R)
        assert err <= eps and up <= eps and lo > 0.0 and (up / lo - 1.0 < 1e-2 or up - lo < 1e-13)
    for box in ((-10.0, 2.0, 0.5, 1.5), (1.0, 50.0, 0.5, 2.0)):
        rule = analytic_box_rule(box, 1e-7)
        pts = boundary_samples(rule.box, rule.theta_deg, float(np.max(np.abs(rule.times))), 1e-7)
        amp_ref = rule_roundoff_amplification(rule.times, rule.weights, pts, np.abs(pts) if rule.relative else float(np.min(pts.imag)))
        assert rule.sup_error <= 1e-7 and rule.roundoff_amplification is not None and abs(rule.roundoff_amplification - amp_ref) / max(1.0, amp_ref) < 1e-2
    groups = response_group_rules(1.0, 30.0, np.array([0.2 + 0.3j, 1.5 + 0.3j, 4.0 + 0.5j]), rel_tol=1e-8)
    assert groups and all(float(np.max(g["sampled_error"])) <= 1e-8 for g in groups)
    ti, wi, ei = solve_noncrossing_imag(10, 50.0, 2.0)
    assert ei < 1e-4 and ti.size == wi.size == 10
    tb, _, _, _ = noncrossing_levelled(200.0, 1e-8)
    to, _, nex, eo = augment_odd_laplace(tb, 1.0, 200.0, 2.0, tolerance=1e-7)
    assert eo <= 1e-7 and to.size == tb.size + nex
    cert = matsubara_response_rule(10.0, 20.0, list(range(8)), rel_tol=1e-7)["certificate"]
    assert cert["status"] == "PASS" and max(cert["even_error"] + cert["odd_error"]) <= 1e-7
    assert hasattr(minimax, "serve") and hasattr(minimax, "Quadrature")


# ---------------------------------------------------------------------------
# 6. 10k-Band De-Replication, 2D Sharding Ops, Restart/QP-WFN I/O & Degen Avg
# ---------------------------------------------------------------------------

def test_degen_average_occ_kn_galerkin_2d_sharding_and_restart_io(mesh2x2, mesh1x1, tmp_path, monkeypatch):
    import file_io.restart_bundle as rb
    from file_io.kin_ion import IRR_IDX_DATASET, K_STORAGE_ATTR, K_STORAGE_IBZ, K_STORAGE_VERSION, K_STORAGE_VERSION_ATTR, N_SYM_SPATIAL_ATTR, SYM_IDX_DATASET
    from file_io.qp_wfn import write_qp_rotations_h5
    from file_io.sigma_output import _assert_direct_field_sum, sigma_star_spread_stats
    from gw.cohsex_sigma import _build_occ_kn, _occ_diag_full, build_Gij
    from gw.degen_average import average_within_degenerate_sets
    from gw.downfold import build_transfer
    from gw.dynamic_sigma import add_head_sigma_diag
    from gw.qsgw_density import rotate_band_matrix
    from gw.qsgw_head import head_band_block
    from gw.sc_iteration import _rotate_to_dft_basis, qp_hamiltonian_sum
    from gw.sc_state_identity import assign_qp_identity, assign_qp_identity_from_overlaps, sharded_tracked_overlaps, slice_tracked_columns_sharded
    from gw.sigma_x_bispinor import transverse_exchange_occupations
    from isdf.galerkin import NodalInterp, _physical_gram_kernel, _regularize_normal_kernel

    rng = np.random.default_rng(999)
    # 1. degen_average
    e = np.array([[0., 1e-7, 1., 2., 2.0 + 2e-7, 2.0 + 4e-7, 5.], [1.] * 7, list(range(7))], float)
    vals = wf.cgrand(rng, 5, 3, 7)
    got_d = average_within_degenerate_sets(vals, e, tol_ry=1e-6)
    np.testing.assert_allclose(got_d[:, 0, 0], got_d[:, 0, 1], atol=1e-15)
    np.testing.assert_allclose(got_d[:, 0, 3], vals[:, 0, 3:6].mean(-1), atol=1e-15)
    assert np.array_equal(got_d[:, 2, :], vals[:, 2, :]) and average_within_degenerate_sets(np.zeros((2, 0)), np.zeros((2, 0))).shape == (2, 0)

    # 2. _build_occ_kn parity with build_Gij & transverse_exchange_occupations
    meta_o = SimpleNamespace(nk_tot=4, nb_sigma=10, nelec=4, nspin=1, nspinor=1, transverse_exchange_skip_bands=2)
    sl_o = SimpleNamespace(b0=0, nb_sigma=10)
    f_kn = np.zeros((4, 10)); f_kn[:, :3] = 1.0; f_kn[:, 3:5] = 0.5
    for occ_st in (None, SimpleNamespace(f_kn=f_kn, n_electrons=8.0)):
        o2, g3 = _build_occ_kn(meta_o, mesh1x1, occ_st), build_Gij(meta_o, mesh1x1, occ_st)
        np.testing.assert_array_equal(np.asarray(_occ_diag_full(o2, 10, 14)), np.asarray(_occ_diag_full(g3, 10, 14)))
        np.testing.assert_array_equal(np.asarray(_occ_diag_full(transverse_exchange_occupations(o2, meta_o, sl_o), 10, 14)),
                                      np.asarray(_occ_diag_full(transverse_exchange_occupations(g3, meta_o, sl_o), 10, 14)))

    # 3. galerkin NodalInterp fast key + sharded diag kernels
    nf_g = rng.random((64, 3)); ni = NodalInterp(jnp.ones((2, 4, 8), jnp.complex128), nf_g, np.eye(3) * 10., sys_dim=3, nspinor=1)
    ch_g, aux_g = ni.tree_flatten(); assert not isinstance(aux_g[0], tuple)
    ni2 = NodalInterp.tree_unflatten(aux_g, ch_g); assert aux_g == ni2.tree_flatten()[1] and np.array_equal(ni2.node_frac, nf_g)
    A_s = rng.standard_normal((8, 8)); A_s = 0.5 * (A_s + A_s.T)
    r_reg = A_s + np.diag(np.where(np.arange(8) < 6, 1e-14 * np.trace(A_s) / 6, 1.0))
    np.testing.assert_allclose(wf.gather(_regularize_normal_kernel(mesh2x2, 6)(wf.put(A_s, mesh2x2, P("x", "y")))), r_reg, atol=1e-14)
    G_s = wf.cgrand(rng, 3, 8, 8)
    np.testing.assert_allclose(wf.gather(_physical_gram_kernel(mesh2x2, 5)(wf.put(G_s, mesh2x2, P(None, "x", "y")))), np.conj(G_s) + np.diag((np.arange(8) >= 5).astype(np.complex128))[None], atol=1e-15)

    # 4. sigma_star_spread_stats (3D & 4D) & _assert_direct_field_sum
    base = wf.cgrand(rng, 3, 8, 8)
    full = np.stack([base[0], np.conj(base[0]) + 1e-4, base[1], np.conj(base[1]) - 3e-5j, base[2], np.conj(base[2])])
    rk, ci, sk = np.array([0, 2, 4], np.int32), np.array([0, 0, 1, 1, 2, 2], np.int32), np.array([0, 4, 0, 5, 0, 6], np.int32)
    r3, s3 = sigma_star_spread_stats(full, rk, ci, sk, 4), sigma_star_spread_stats(wf.put(full, mesh2x2, P(None, "x", "y")), rk, ci, sk, 4)
    for k_ in ("raw_ev", "diag_ev", "frobenius_ev", "trace_ev"):
        assert abs(s3[k_] - r3[k_]) < 1e-13
    full4 = np.stack([full, np.swapaxes(full, -1, -2)])
    r4, s4 = sigma_star_spread_stats(full4, rk, ci, sk, 4, k_axis=1, on_shell_pair=True), sigma_star_spread_stats(wf.put(full4, mesh2x2, P(None, None, "x", "y")), rk, ci, sk, 4, k_axis=1, on_shell_pair=True)
    for k_ in ("raw_ev", "diag_ev", "frobenius_ev", "trace_ev"):
        assert abs(s4[k_] - r4[k_]) < 1e-13
    vsc, htr = wf.cgrand(rng, 6, 8, 8), wf.cgrand(rng, 6, 8, 8)
    _assert_direct_field_sum(wf.put(vsc + htr, mesh2x2, P(None, "x", "y")), wf.put(vsc, mesh2x2, P(None, "x", "y")), wf.put(htr, mesh2x2, P(None, "x", "y")), where="t")
    with pytest.raises(ValueError, match="aggregate Hdir"):
        _assert_direct_field_sum(wf.put(vsc + htr + 0.01, mesh2x2, P(None, "x", "y")), wf.put(vsc, mesh2x2, P(None, "x", "y")), wf.put(htr, mesh2x2, P(None, "x", "y")), where="t")

    # 5. 2D sharded GW/SC ops (rotate_band_matrix, sc_state_identity, head_band_block, build_transfer, add_head_sigma_diag)
    nk, nb = 3, 8
    U_h, U2_h, A_h = np.zeros((nk, nb, nb), np.complex128), np.zeros((nk, nb, nb), np.complex128), np.zeros((nk, nb, nb), np.complex128)
    for k in range(nk):
        U_h[k], _ = np.linalg.qr(wf.cgrand(rng, nb, nb))
        m_ = wf.cgrand(rng, nb, nb); A_h[k] = 0.5 * (m_ + m_.conj().T)
        q2, _ = np.linalg.qr(np.eye(nb) + 0.05 * wf.cgrand(rng, nb, nb)); U2_h[k] = U_h[k][:, rng.permutation(nb)] @ q2
    A_s, U_s, U2_s = (wf.put(x, mesh2x2, P(None, "x", "y")) for x in (A_h, U_h, U2_h))
    np.testing.assert_allclose(wf.gather(rotate_band_matrix(A_s, U_s, mesh=mesh2x2, to_qp=True)), np.einsum("kmi,kmn,knj->kij", U_h.conj(), A_h, U_h), atol=1e-13)
    ref_dft = np.einsum("kim,kmn,kjn->kij", U_h, A_h, U_h.conj())
    np.testing.assert_allclose(wf.gather(rotate_band_matrix(A_s, U_s, mesh=mesh2x2, to_qp=False)), ref_dft, atol=1e-13)
    np.testing.assert_allclose(wf.gather(_rotate_to_dft_basis(A_s, U_s, mesh=mesh2x2, replicated=False)), ref_dft, atol=1e-13)
    np.testing.assert_allclose(wf.gather(qp_hamiltonian_sum(A_s, A_s, mesh2x2)), 2.0 * A_h, atol=1e-14)
    mask = np.zeros((nk, nb), bool); mask[:, [1, 3, 6]] = True; cols = np.flatnonzero(np.any(mask, 0))
    ir, wr = assign_qp_identity(U_h, U2_h, np.ones((nk, nb), bool), priority_mask=mask)
    ish, wsh = assign_qp_identity_from_overlaps(sharded_tracked_overlaps(slice_tracked_columns_sharded(U_s, cols, mesh=mesh2x2, nb=nb), U2_s, cols, mesh=mesh2x2, nb=nb), cols, mask)
    assert np.array_equal(ish[mask], ir[mask]) and np.max(np.abs(wsh[mask] - wr[mask])) < 1e-14
    body, head = jnp.asarray(wf.cgrand(rng, 2, nk, nb, nb)), wf.cgrand(rng, 2, nk, nb)
    ref_s = np.asarray(body).copy(); ref_s[:, :, np.arange(nb), np.arange(nb)] += head
    np.testing.assert_allclose(np.asarray(add_head_sigma_diag(body, head)), ref_s, atol=1e-15)
    blk = wf.gather(head_band_block(A_s, nb_head=5, mesh=mesh2x2, nb_outer=8))
    np.testing.assert_allclose(blk[:, :5, :5], A_h[:, :5, :5], atol=1e-15); assert np.max(np.abs(blk[:, 5:, :])) == 0.0
    S_ss = np.stack([x @ x.conj().T + 0.5 * np.eye(6) for x in wf.cgrand(rng, 2, 6, 6)]); S_cr = wf.cgrand(rng, 2, 6, 8)
    with patch("common.gpu_utils.shared_device_room", return_value=1 << 30):
        Tx, Ty, _, _ = build_transfer(wf.put(S_ss, mesh2x2, P(None, "x", "y")), wf.put(S_cr, mesh2x2, P(None, "x", "y")), mesh2x2, rcond=1e-4, announce=False)
    Tref = np.stack([np.linalg.solve(S_ss[q], S_cr[q]) for q in range(2)])
    np.testing.assert_allclose(wf.gather(Tx), Tref, atol=1e-12); np.testing.assert_allclose(wf.gather(Ty), Tref, atol=1e-12)

    # 6. restart_bundle metadata/kin_ion diag/_read_bse_psi_pair + write_qp_rotations_h5 SlabIO roundtrip
    rot_p, kin_p, qp_p = tmp_path / "rot.h5", tmp_path / "kin.h5", tmp_path / "qp_rot.h5"
    with h5py.File(rot_p, "w") as f:
        f["U_mnk"] = wf.cgrand(rng, 4, 6, 6); f["E_qp_nk_rydberg"] = rng.standard_normal((4, 6))
        f["band_range"] = np.array([2, 8], np.int32); f["kpoints_crys"] = rng.standard_normal((4, 3)); f["kgrid"] = np.array([2, 2, 1], np.int32); f["kirr_to_kfull"] = np.array([0, 2], np.int32)
    assert rb.read_qp_rotations_metadata(str(rot_p))["U_shape"] == (4, 6, 6)
    with h5py.File(kin_p, "w") as f:
        ds = f.create_dataset("kin_ion", data=wf.cgrand(rng, 3, 18, 18))
        ds.attrs.update({K_STORAGE_ATTR: K_STORAGE_IBZ, K_STORAGE_VERSION_ATTR: K_STORAGE_VERSION, N_SYM_SPATIAL_ATTR: 4})
        f[IRR_IDX_DATASET] = np.array([0, 0, 1, 1, 2, 2], np.int32); f[SYM_IDX_DATASET] = np.array([0, 4, 0, 5, 0, 6], np.int32)
    rows_k = np.array([0, 3, 5], np.int64)
    np.testing.assert_allclose(rb.read_kin_ion_diagonal(str(kin_p), band_start=3, band_stop=16, rows=rows_k, tile=5),
                               np.diagonal(rb.read_kin_ion_full_bz(str(kin_p))[rows_k, 3:16, 3:16], axis1=1, axis2=2), atol=1e-15)
    fpsi = wf.cgrand(rng, 2, 12, 1, 8); r_calls = []
    monkeypatch.setattr(rb, "read_wavefunctions", lambda fn, inf, m, *, bands=None, family="charge": (r_calls.append(tuple(np.asarray(bands, int).tolist())) or wf.put(fpsi[:, bands], m, P(None, None, None, "x"))))
    vb, cb = rb._read_bse_psi_pair("d.h5", "in", mesh2x2, np.array([2, 3, 4]), np.array([5, 6, 7, 8]))
    assert r_calls == [(2, 3, 4, 5, 6, 7, 8)] and np.array_equal(wf.gather(vb), fpsi[:, 2:5]) and np.array_equal(wf.gather(cb), fpsi[:, 5:9])
    U4 = np.stack([np.linalg.qr(wf.cgrand(rng, 6, 6))[0] for _ in range(4)]); E4 = np.sort(rng.standard_normal((4, 6)), 1)
    kp4 = np.array([[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.], [0.5, 0.5, 0.]])
    wstub = SimpleNamespace(path=None, kpoints=kp4, kgrid=(2, 2, 1), shift=(0., 0., 0.), nelec=2, nbands=6, nkpts=4, nspin=1, nspinor=1, energies=(E4 * 2.)[None], bvec=np.eye(3), avec=np.eye(3))
    write_qp_rotations_h5(str(qp_p), U_mnk=wf.put(U4, mesh2x2, P(None, "x", "y")), E_qp_nk=E4, band_start=0, band_stop=6, kpoints_crys=kp4, nkx=2, nky=2, nkz=1, kpoints_reduced=kp4, kirr_to_kfull=np.arange(4, dtype=np.int32), k_storage="full", source_wfn=wstub, mesh=mesh2x2)
    art = rb.read_qp_rotations_artifact(str(qp_p))
    assert np.max(np.abs(art["U_mnk"] - U4)) < 1e-15 and np.max(np.abs(art["E_qp_nk_rydberg"] - 2. * E4)) < 1e-15


# ---------------------------------------------------------------------------
# 7. Wave 12 Part 1 Unit Tests: head_channel.extract_V_body_sharded & gw_config Retired Tables
# ---------------------------------------------------------------------------

def test_w12_head_channel_inlined_extract_v_body_and_gw_config_retired_tables(mesh2x2):
    from gw import gw_config, head_channel

    # 1. gw.experimental package is retired; extract_V_body_sharded lives in gw.head_channel
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("gw.experimental.head_wing_schur")

    rng = np.random.default_rng(1205)
    nq, n_mu = 3, 16
    V_h = wf.cgrand(rng, nq, n_mu, n_mu)
    g0_h = wf.cgrand(rng, nq, n_mu)
    vh_h = rng.uniform(0.2, 3.0, nq).astype(np.complex128)
    got = head_channel.extract_V_body_sharded(
        wf.put(V_h, mesh2x2, P(None, "x", "y")),
        wf.put(g0_h, mesh2x2, P(None, "x")),
        wf.put(g0_h, mesh2x2, P(None, "y")),
        wf.put_rep(vh_h, mesh2x2),
        mesh_xy=mesh2x2,
    )
    ref = V_h - vh_h[:, None, None] * np.conj(g0_h)[:, :, None] * g0_h[:, None, :]
    assert got.sharding.spec == P(None, "x", "y")
    np.testing.assert_allclose(wf.gather(got), ref, rtol=1e-14, atol=1e-14)

    # 2. Declarative retired-key tables preserve exact error messages & warnings
    def _sec(kv: dict[str, str]):
        cp = configparser.ConfigParser()
        cp.read_dict({"gw": kv})
        return cp["gw"]

    with pytest.raises(ValueError, match="GATE htransform_qrcp_retired"):
        gw_config._report_early_retired_keys(_sec({"htransform_rank_multiplier": "2"}))
    with pytest.raises(ValueError, match="GATE metal_occupations_fermi_dirac"):
        gw_config._report_early_retired_keys(_sec({"occ_smearing_family": "mp"}))
    with pytest.raises(ValueError, match="hartree_source"):
        gw_config._report_early_retired_keys(_sec({"hartree_source": "isdf"}))
    with pytest.raises(ValueError, match="linear algebra routing .* is now automatic"):
        gw_config._report_remaining_retired_keys(1, "t.in", [], [], _sec({"distributed_lu": "true"}), 0)
    with pytest.raises(ValueError, match="kij_stream was REMOVED"):
        gw_config._report_remaining_retired_keys(1, "t.in", [], [], _sec({"sigma_omega_accumulation": "kij_stream"}), 0)
    with pytest.warns(DeprecationWarning, match="chunk_size"):
        ret = gw_config._report_early_retired_keys(_sec({"chunk_size": "8"}))
    assert any(k == "chunk_size" for k, _ in ret)


# ---------------------------------------------------------------------------
# 7B. Contour-Deformation Dyson, Sharded Accumulators/Diag, MPI chi0_rules & Downfold Zeta
# ---------------------------------------------------------------------------

def test_cd_dyson_sharded_accum_diag_mpi_rules_and_downfold_zeta(mesh2x2):
    from common import collectives
    from gw import downfold_run as DR
    from gw.cd import chi0_rules as cr, laws, sigma as cd

    rng = np.random.default_rng(8081)
    # 1. CD Dyson local & face parity
    b, n, pref = 4, 8, -0.37
    A = wf.cgrand(rng, b, n, n) * 0.05; H = 0.5 * (A + A.conj().transpose(0, 2, 1))
    chi, dchi = wf.cgrand(rng, b, n, n) * 0.03, wf.cgrand(rng, b, n, n) * 0.02
    eye = np.eye(n, dtype=np.complex128)[None]; X = pref * (H @ chi @ H)
    wc_ref = H @ np.linalg.solve(eye - X, X) @ H; w_ref = wc_ref + H @ H; dw_ref = w_ref @ (pref * dchi) @ w_ref
    qpar, face = P(("x", "y"), None, None), P(None, "x", "y")
    dp, dv = cd.build_dyson_kernels(mesh2x2, n=n, pref=pref)
    wc_l, dw_l = dp(wf.put(H, mesh2x2, qpar), wf.put(chi, mesh2x2, qpar), wf.put(dchi, mesh2x2, qpar))
    assert wf.rel_err(wf.gather(wc_l), wc_ref) <= 1e-13 and wf.rel_err(wf.gather(dw_l), dw_ref) <= 1e-13
    assert wf.rel_err(wf.gather(dv(wf.put(H, mesh2x2, qpar), wf.put(chi, mesh2x2, qpar))), wc_ref) <= 1e-13
    fp, fv = cd.build_dyson_kernels_face(mesh2x2, n=n, pref=pref)
    wc_f, dw_f = fp(wf.put(H, mesh2x2, face), wf.put(chi, mesh2x2, face), wf.put(dchi, mesh2x2, face))
    assert wc_f.sharding == NamedSharding(mesh2x2, face) and wf.rel_err(wf.gather(wc_f), wc_ref) <= 1e-12 and wf.rel_err(wf.gather(dw_f), dw_ref) <= 1e-12
    assert wf.rel_err(wf.gather(fv(wf.put(H, mesh2x2, face), wf.put(chi, mesh2x2, face))), wc_ref) <= 1e-12

    # 2. CD sharded accumulators + zero-allgather sharded diagonal
    nk, L, m, s, nE, nbc = 4, 4, 3, 1, 3, 4
    padw, nq_pad, nq_loc, eta, h_ry = nbc - m, 4, 1, 0.015, 0.05
    beta = tuple(float(v) for v in laws.BETA_RY)
    psi = wf.cgrand(rng, nk, L, s, n) * 0.3; enk = np.sort(rng.uniform(-0.3, 0.3, (nk, L)), 1); f_occ = (enk < 0.0).astype(float)
    omega, kw = rng.uniform(-0.2, 0.2, nE), np.arange(nk, dtype=np.int32)
    KMQ = np.array([[(k - q) % nk for k in range(nk)] for q in range(nk)], np.int32)
    qneg, qvalid = np.array([(-q) % nk for q in range(nk)], np.int32), np.ones(nk)
    u_all, w_all, d_idx = np.array([0.02, 0.1]), np.array([0.03, 0.08]), rng.integers(0, nE, (nk, m), np.int32)
    pr = lambda a: wf.put_rep(a, mesh2x2)
    pq, pnq = cd.pair_psi_slabs(cd.carrier_band_blocks(pr(psi), mesh2x2), mesh2x2, rows_q=KMQ[:, kw], rows_nq=KMQ[qneg][:, kw], l0=0, L=L, L_neg=L, block_bands=2)
    T_d = dict(psi_q=pq, psi_nq=pnq, psi_M=pr(psi[:, :m]), KMQ=pr(KMQ), kw=pr(kw), enk=pr(enk), f=pr(f_occ), omega=pr(omega), eps_own=pr(enk[:, :m]), qneg=pr(qneg), qvalid=pr(qvalid), u_all=pr(u_all), w_all=pr(w_all), d_idx=pr(d_idx))
    Kr = cd.build_contraction_kernels(mesh2x2, nk=nk, nq_loc=nq_loc, eta=eta, h_ry=h_ry, beta=beta, shard_acc=False)
    Ks = cd.build_contraction_kernels(mesh2x2, nk=nk, nq_loc=nq_loc, eta=eta, h_ry=h_ry, beta=beta, shard_acc=True, acc_pad=padw)
    W_d = wf.put(wf.cgrand(rng, 2, nq_pad, n, n), mesh2x2, P(None, ("x", "y"), None, None))
    W0_d, dW0_d = wf.put(wf.cgrand(rng, nq_pad, n, n), mesh2x2, P(("x", "y"), None, None)), wf.put(wf.cgrand(rng, nq_pad, n, n), mesh2x2, P(("x", "y"), None, None))
    ar, owr, dar = Kr.imag(W_d, pr(u_all), pr(w_all), pr(np.zeros((nE, nk, m, m), np.complex128)), pr(np.zeros((nk, m), np.complex128)), T_d, dacc=pr(np.zeros((nk, m, m), np.complex128)))
    as_, ows, das = Ks.imag(W_d, pr(u_all), pr(w_all), wf.put(np.zeros((nE, nk, nbc, nbc), np.complex128), mesh2x2, P(None, None, "x", "y")), pr(np.zeros((nk, m), np.complex128)), T_d, dacc=wf.put(np.zeros((nk, nbc, nbc), np.complex128), mesh2x2, P(None, "x", "y")))
    assert as_.sharding == NamedSharding(mesh2x2, P(None, None, "x", "y")) and wf.rel_err(wf.gather(as_)[:, :, :m, :m], wf.gather(ar)) <= 1e-13 and wf.rel_err(wf.gather(das)[:, :m, :m], wf.gather(dar)) <= 1e-13
    ar2, _, dar2 = Kr.anchor(W0_d, dW0_d, ar, owr, T_d, dacc=dar); as2, _, das2 = Ks.anchor(W0_d, dW0_d, as_, ows, T_d, dacc=das)
    assert wf.rel_err(wf.gather(as2)[:, :, :m, :m], wf.gather(ar2)) <= 1e-13 and wf.rel_err(wf.gather(das2)[:, :m, :m], wf.gather(dar2)) <= 1e-13
    dfn = cd._cd_sharded_diag_fn(mesh2x2)
    assert wf.rel_err(wf.gather(dfn(as2)), np.diagonal(wf.gather(as2), axis1=2, axis2=3)) <= 1e-14 and f"c128[{nE},{nk},{nbc},{nbc}]" not in dfn.lower(as2).compile().as_text()

    # 3. chi0_rules._parallel_rule_map MPI distribution & lowest-index error propagation
    jobs, world = [f"job_{i}" for i in range(9)], 4
    def _sim(fail=()):
        blobs = [cr.pickle.dumps([(idx, False, (ValueError, f"boom at {idx}")) if idx in fail else (idx, True, {"job": jobs[idx], "rank": r, "val": idx ** 2}) for idx in range(r, len(jobs), world)], protocol=cr.pickle.HIGHEST_PROTOCOL) for r in range(world)]
        lens = np.array([[len(b)] for b in blobs], np.int64); ab = np.zeros((world, max(len(b) for b in blobs)), np.uint8)
        for r, b_ in enumerate(blobs): ab[r, :len(b_)] = np.frombuffer(b_, np.uint8)
        res = {}
        for r in range(world):
            ci = [0]
            def _ag(_a, _c=ci): i = _c[0]; _c[0] += 1; return lens if i == 0 else ab
            def _rfn(j, _r=r):
                idx = int(j.split("_")[1])
                if idx in fail: raise ValueError(f"boom at {idx}")
                return {"job": j, "rank": _r, "val": idx ** 2}
            with patch.object(collectives, "process_count", return_value=world), patch.object(collectives, "process_rank", return_value=r), patch.object(collectives, "all_gather_processes", side_effect=_ag):
                res[r] = cr._parallel_rule_map(jobs, _rfn, serial=False)
        return res
    ok = _sim()
    assert all([x["val"] for x in ok[r]] == [i ** 2 for i in range(9)] for r in range(world))
    with pytest.raises(ValueError, match="boom at 2"):
        _sim(fail=(5, 2))

    # 4. downfold_run._downfold_zeta_kernels zero-allgather on-device contraction
    nq_d, mS, mSp, mLf, mLp, ngk_d = 3, 5, 6, 7, 8, 11
    T_np, zL_np = wf.cgrand(rng, nq_d, mSp, mLp), wf.cgrand(rng, nq_d, mLp, ngk_d)
    T_np[:, mS:, :] = 0.0; zL_np[:, mLf:, :] = 0.0
    T_dev = wf.put(T_np, mesh2x2, P(None, "x", "y"))
    cq, sg0 = DR._downfold_zeta_kernels(mesh2x2, mLf)
    for q in range(nq_d):
        zS = cq(T_dev, pr(np.int32(q)), wf.put(zL_np[q:q + 1], mesh2x2, P(None, "y", None)))
        ref_z = np.conj(T_np[q, :mS, :mLf]) @ zL_np[q, :mLf]
        assert wf.rel_err(wf.gather(zS)[0, :mS], ref_z) <= 1e-13 and wf.rel_err(wf.gather(sg0(zS))[:mS], ref_z[:, 0]) <= 1e-13
    assert "all-gather" not in cq.lower(T_dev, pr(np.int32(0)), wf.put(zL_np[:1], mesh2x2, P(None, "y", None))).compile().as_text()


# ---------------------------------------------------------------------------
# 8. CUDA-Only ONE_DEVICE_BY_ROOM Test (skipped cleanly on CPU)
# ---------------------------------------------------------------------------

def test_cuda_one_device_by_room_admit_and_cusolvermp_fallback(mesh2x2, monkeypatch):
    import distrib_la
    from distrib_la.resolve import mesh_platform
    from gw import response_bank as rb

    if mesh_platform(mesh2x2) != "CUDA":
        pytest.skip("requires CUDA mesh")
    od = importlib.import_module("distrib_la._one_device")
    plan_mod = importlib.import_module("distrib_la.plan")
    n, nb = 32 * max(int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"])), 8
    rng = np.random.default_rng(303)
    prog_calls, orig_p = [], plan_mod._program_bytes
    monkeypatch.setattr(plan_mod, "_program_bytes", lambda *a, **kw: (prog_calls.append(a), orig_p(*a, **kw))[1])
    lu_big = distrib_la.plan("solve_lu", mesh2x2, backend="distributed", n=n, batched_route="auto", budget_bytes=10 << 30)
    assert lu_big.backend == "one_device"
    a_np = wf.cgrand(rng, nb, n, n) + 8.0 * np.eye(n)[None]; b_np = wf.cgrand(rng, nb, n, n)
    a_sh, b_sh = wf.put(a_np, mesh2x2, P(None, "x", "y")), wf.put(b_np, mesh2x2, P(None, "x", "y"))
    assert lu_big.decision(a_sh, b_sh) == ("one_device", "backend_batched", 1) and prog_calls == []
    np.testing.assert_allclose(wf.gather(lu_big.batched(a_sh, b_sh)), np.stack([np.linalg.solve(a_np[q], b_np[q]) for q in range(nb)]), rtol=1e-11, atol=1e-11)
    assert distrib_la.plan("solve_lu", mesh2x2, backend="distributed", n=12000, batched_route="auto", budget_bytes=10 << 30).backend == "cusolvermp"
    tight = od.one_device_bytes("solve_lu", n)
    lu_t = distrib_la.plan("solve_lu", mesh2x2, backend="distributed", n=n, batched_route="auto", budget_bytes=tight)
    plan_mod._MEASURED.clear(); monkeypatch.setattr(plan_mod, "_program_bytes", lambda *a, **kw: tight + (1 << 20))
    assert lu_t.decision(a_sh, b_sh) == ("one_device", "backend_batched", 0)
    plan_mod._MEASURED.clear(); monkeypatch.setattr(plan_mod, "_program_bytes", orig_p)
    assert rb._coulomb_algebra(mesh2x2, n, n - 2, "distributed", 10 << 30).eigh_plan.backend == "one_device"
    assert rb._coulomb_algebra(mesh2x2, n, n - 2, "distributed", None).eigh_plan.backend == "cusolvermp"


# ==========================================================================
# Source: tests/test_w16_single_q_and_tile2d.py
# ==========================================================================
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]


def _make_mesh(px: int, py: int) -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= px * py, f"need {px * py} cpu devices, have {len(devs)}"
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


def _run_p4_control(tag: str) -> None:
    """Execute a 2x2 CPU-mesh control in-process if >=4 devices exist, else in a subprocess."""
    if len(jax.devices("cpu")) >= 4:
        _P4_CONTROLS[tag]()
        return
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        XLA_FLAGS="--xla_force_host_platform_device_count=4",
        OPENBLAS_NUM_THREADS="1",
    )
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--p4", tag],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert res.returncode == 0, res.stdout + res.stderr


# ============================================================================
# Task 1: Batched _build_local_coulomb (no jax.vmap around eigh_local)
# ============================================================================

def test_local_coulomb_no_vmap_around_eigh_local():
    """Verify response_bank.py never wraps eigh_local in jax.vmap (ROCm arena contract)."""
    src = (ROOT / "src" / "gw" / "response_bank.py").read_text()
    tree = ast.parse(src)
    vmap_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "vmap":
            vmap_lines.append(node.lineno)
        elif isinstance(node, ast.Name) and node.id == "vmap":
            vmap_lines.append(node.lineno)
    assert not vmap_lines, f"unexpected vmap in response_bank.py at lines {vmap_lines}"


def _reference_coulomb_roots(v_arr: np.ndarray, n_logical: int):
    tol = float(n_logical * np.finfo(np.float64).eps)
    hs, his, ranks, neg = [], [], [], False
    for v in v_arr:
        lam, vec = np.linalg.eigh(v)
        scale = float(np.max(np.abs(lam)))
        sup = lam > tol * scale
        root = np.sqrt(np.where(sup, lam, 0.0))
        inv = np.where(sup, 1.0 / np.where(sup, root, 1.0), 0.0)
        vh = vec.conj().T
        hs.append((vec * root[None, :]) @ vh)
        his.append((vec * inv[None, :]) @ vh)
        ranks.append(int(np.sum(sup)))
        neg = neg or bool(np.any(lam < -tol * scale))
    return np.asarray(hs), np.asarray(his), np.asarray(ranks, np.int64), neg


def _make_hermitian_stack(nb: int, n_packed: int, n_logical: int, *, seed: int, negative: bool = False):
    rng = np.random.default_rng(seed)
    mats = np.zeros((nb, n_packed, n_packed), dtype=np.complex128)
    for b in range(nb):
        g = rng.normal(size=(n_logical, n_logical)) + 1j * rng.normal(size=(n_logical, n_logical))
        q, _ = np.linalg.qr(g)
        lam = np.linspace(0.15, 2.5, n_logical) * (1.0 + 0.1 * b)
        lam[: max(1, n_logical // 4)] = 0.0
        if negative and b == nb - 1:
            lam[0] = -0.05
        mats[b, :n_logical, :n_logical] = (q * lam[None, :]) @ q.conj().T
    return mats


def _check_local_coulomb(mesh: Mesh, n_packed: int, n_logical: int, batches: tuple[int, ...]):
    from gw.response_bank import _coulomb_algebra

    face = NamedSharding(mesh, P(None, "x", "y"))
    prog = _coulomb_algebra(mesh, n_packed, n_logical, "local", room=1 << 30)
    for nb in batches:
        for neg in (False, True):
            v_np = _make_hermitian_stack(nb, n_packed, n_logical, seed=100 + nb + int(neg), negative=neg)
            h_ref, hi_ref, r_ref, neg_ref = _reference_coulomb_roots(v_np, n_logical)
            v_dev = jax.device_put(v_np, face)
            h_got, hi_got, neg_got, r_got = prog(v_dev)
            np.testing.assert_allclose(np.asarray(h_got), h_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(np.asarray(hi_got), hi_ref, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(np.asarray(r_got), r_ref)
            assert bool(neg_got) is neg_ref


def test_local_coulomb_batched_parity_p1():
    _check_local_coulomb(_make_mesh(1, 1), n_packed=16, n_logical=13, batches=(1, 5))


def _p4_local_coulomb():
    _check_local_coulomb(_make_mesh(2, 2), n_packed=16, n_logical=13, batches=(3, 4, 7, 8))


def test_local_coulomb_batched_parity_p4():
    _run_p4_control("local_coulomb")


# ============================================================================
# Task 2: 1-round local-batch & q-chunked distributed Dyson
# ============================================================================

def _make_dyson_pair(nq: int, n_ext: int, n_log: int, *, seed: int):
    rng = np.random.default_rng(seed)
    v = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    chi = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        a = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        v[q, :n_log, :n_log] = (a @ a.conj().T) / (4.0 * n_log) + 0.2 * np.eye(n_log)
        c = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        chi[q, :n_log, :n_log] = -(c @ c.conj().T) / (8.0 * n_log) + 0.02j * (c - c.conj().T) / n_log
        # Put non-zero garbage in padded tail to verify logical masking matches too.
        if n_log < n_ext:
            v[q, n_log:, n_log:] = 7.0 + 3.0j
            chi[q, n_log:, n_log:] = -5.0 + 2.0j
    return v, chi


def _reference_dyson(v: np.ndarray, chi: np.ndarray, n_log: int, pref: complex) -> np.ndarray:
    nq, n_ext, _ = v.shape
    out = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    eye = np.eye(n_log, dtype=np.complex128)
    for q in range(nq):
        vq = v[q, :n_log, :n_log]
        cq = pref * chi[q, :n_log, :n_log]
        out[q, :n_log, :n_log] = np.linalg.solve(eye - vq @ cq, vq)
    return out


def _check_w_isdf_dyson(mesh: Mesh, qs: tuple[int, ...], n_ext: int, n_log: int):
    from distrib_la import resolve as _resolve
    from gw.w_isdf import _get_w_solve_fn

    # On CPU hosts without ScaLAPACK built, route 'distributed' solve_lu to the
    # pure-JAX 2D distributed native2d LU solver (same distributed face contract).
    orig_dist = _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")]
    _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = "native2d"
    try:
        face = NamedSharding(mesh, P(None, "x", "y"))
        pref = 0.35 + 0.0j
        pref_j = jnp.asarray(pref, dtype=jnp.complex128)
        for nq in qs:
            v_np, chi_np = _make_dyson_pair(nq, n_ext, n_log, seed=200 + nq)
            w_ref = _reference_dyson(v_np, chi_np, n_log, pref)
            v_dev = jax.device_put(v_np, face)

            # 1. mode="local" (1-round staging when nq > P)
            fn_loc = _get_w_solve_fn(mesh, nq, n_ext, n_log, mode="local")
            w_loc = fn_loc(v_dev, jax.device_put(chi_np.copy(), face), pref_j)
            np.testing.assert_allclose(np.asarray(w_loc), w_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(np.asarray(v_dev), v_np)

            # 2. mode="distributed" full-batch vs q_chunk=1, 2, 3
            chunks = sorted({nq, 1, min(2, nq), min(3, nq)})
            w_full = None
            for qc in chunks:
                fn_dist = _get_w_solve_fn(
                    mesh, nq, n_ext, n_log, mode="distributed",
                    distrib_la_batched_route="auto", q_chunk=qc,
                )
                w_d = fn_dist(v_dev, jax.device_put(chi_np.copy(), face), pref_j)
                w_d_np = np.asarray(w_d)
                np.testing.assert_allclose(w_d_np, w_ref, rtol=1e-13, atol=1e-13)
                if qc == nq:
                    w_full = w_d_np
                elif w_full is not None:
                    np.testing.assert_allclose(w_d_np, w_full, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(np.asarray(v_dev), v_np)
    finally:
        _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = orig_dist


def test_w_isdf_local_1round_and_qchunk_parity_p1():
    _check_w_isdf_dyson(_make_mesh(1, 1), qs=(1, 5, 7), n_ext=16, n_log=13)


def _p4_dyson_parity():
    from distrib_la import plan as la_plan, resolve as _resolve
    from gw.response_bank import _response_programs

    mesh = _make_mesh(2, 2)
    _check_w_isdf_dyson(mesh, qs=(3, 4, 7, 8), n_ext=16, n_log=12)

    orig_dist = _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")]
    _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = "native2d"
    try:
        # Also test response_bank 1-round local-batch (Q > P) and q-chunked distributed-face Dyson.
        face = NamedSharding(mesh, P(None, "x", "y"))
        n, nb, pref = 12, 7, 0.25
        rng = np.random.default_rng(314)
        h_np = np.zeros((nb, n, n), dtype=np.complex128)
        chi_np = np.zeros((nb, n, n), dtype=np.complex128)
        dchi_np = np.zeros((nb, n, n), dtype=np.complex128)
        for q in range(nb):
            a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            h_np[q] = (a @ a.conj().T) / (6.0 * n) + 0.3 * np.eye(n)
            c = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            chi_np[q] = -(c @ c.conj().T) / (10.0 * n) + 0.01j * (c - c.conj().T) / n
            dchi_np[q] = 0.2 * chi_np[q]

        x_ref = pref * (h_np @ chi_np @ h_np)
        wc_ref = h_np @ np.linalg.solve(np.eye(n)[None] - x_ref, x_ref) @ h_np
        w_ref = wc_ref + h_np @ h_np
        dw_ref = w_ref @ (pref * dchi_np) @ w_ref

        # Local 1-round staged (Q=7 > P=4) for value, pair:face, slope
        built_off = _response_programs(mesh, n, "off", "auto", pref, False, None)
        dyson_off, _, _ = built_off.bind(None)
        h_dev = jax.device_put(h_np, face)
        wc_loc = dyson_off.value(h_dev, jax.device_put(chi_np.copy(), face))
        np.testing.assert_allclose(np.asarray(wc_loc), wc_ref, rtol=1e-13, atol=1e-13)
        held_h = dyson_off.place(h_dev)
        wc_p, dw_p = dyson_off.pair("face")(held_h, jax.device_put(chi_np.copy(), face), jax.device_put(dchi_np.copy(), face))
        np.testing.assert_allclose(np.asarray(wc_p), wc_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(dw_p), dw_ref, rtol=1e-13, atol=1e-13)

        # Distributed-face q-chunked (forced q_chunk=1, 2, 3) vs unchunked
        built_dist = _response_programs(mesh, n, "distributed", "auto", pref, False, None)
        lu = la_plan("solve_lu", mesh, backend="distributed", n=n, batched_route="auto")
        for qc in (1, 2, 3, nb):
            prog = built_dist.program_for("value", lu.batched, q_chunk=qc if qc < nb else None)
            wc_d = prog(h_dev, jax.device_put(chi_np.copy(), face))
            np.testing.assert_allclose(np.asarray(wc_d), wc_ref, rtol=1e-13, atol=1e-13)
    finally:
        _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = orig_dist


def test_w_isdf_and_response_bank_dyson_parity_p4():
    _run_p4_control("dyson_parity")


def test_dyson_pricing_and_stage_inventory_memory_reductions():
    """Verify 1-round local Dyson, q-chunked distributed Dyson, and 1D-row tangential Sigma pricing."""
    from lxkit import memory
    from gw.w_isdf import dyson_q_chunk, dyson_route_prices
    from gw.stage_inventory import Deck, stage_prices

    # Fix A: CrI3 8k P4 (Q=19, nmu=7680, P=4) drops from ~29.5 GB (17*n2) to ~18.2 GB (5*n2).
    n, q, p = 7680, 19, 4
    n2 = 16.0 * n * n
    loc, _ = dyson_route_prices(n, q, p, memory.Term())
    old_local = 3 * q * n2 / p + (3 * -(-q // p) + 2) * n2
    assert loc.bytes() == pytest.approx(3 * q * n2 / p + 5 * n2)
    assert old_local / 1e9 > 29.0
    assert loc.bytes() / 1e9 < 19.0

    # Fix B: 500-at P36 (n=60012, Q=5, P=36) automatically chooses q_chunk=1, slashing LU faces.
    qc_500 = dyson_q_chunk(60012, 5, 36, budget=63.4e9, contexts=5.58e9)
    assert qc_500 == 1
    _, dist_full = dyson_route_prices(60012, 5, 36, memory.Term(5.58e9))
    _, dist_q1 = dyson_route_prices(60012, 5, 36, memory.Term(5.58e9), q_chunk=qc_500)
    assert dist_full.operands.at(36) / 1e9 > 35.0
    assert (dist_q1.operands.at(36) - 2 * 5 * (16.0 * 60012**2 / 36)) / 1e9 < 7.0

    # Priority 2: 500-at P36 tangential Sigma tau sweep uses bounded synthesis panel + row pass (no 86.5 GB OOM!).
    deck_500 = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=2000, nb_qp=200,
        ng=100000, fft=(96, 96, 96), nmu=60012, kgrid=(2, 2, 2), n_pole=3000,
    )
    prices = stage_prices(deck_500, 36)
    tan_price = dict(prices["Sigma tau sweep (tangential)"])["only"]
    assert "synthesis panel" in tan_price.xla.source and "row pass" in tan_price.xla.source
    assert tan_price.xla.at(36) / 1e9 < 20.0


# ============================================================================
# Task 3: 1D mu-row tangential W(tau) + realize_pair synthesis parity
# ============================================================================

def _build_symmetric_fixture(mesh: Mesh, *, include_non_trivial_lg: bool = True, trs_measured: bool = True):
    """Build a multi-orbit 2x2x1 k-grid tangential fixture with non-trivial stabilizers & wraps."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = 16
    L, nl = m // px, m // py
    grid = (2, 2, 1)

    # Spatial rotations: E (identity) and C2z (in-plane 180 deg rotation: (-kx, -ky, kz)).
    # On 2x2x1 grid every point has 2q in Z^3 (fixed-q TRS), AND C2z fixes every q!
    # Also include 4-fold C4z when testing larger stabilizers: (kx, ky, kz) -> (-ky, kx, kz),
    # which fixes Gamma=(0,0,0) and M=(1/2,1/2,0) and swaps X=(1/2,0,0) <-> Y=(0,1/2,0).
    rot_e = np.eye(3, dtype=np.int32)
    rot_c2 = np.diag([-1, -1, 1]).astype(np.int32)
    rot_c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
    rot_c4i = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32)
    if include_non_trivial_lg:
        spatial_rots = np.stack([rot_e, rot_c2, rot_c4, rot_c4i], axis=0)
    else:
        spatial_rots = np.stack([rot_e], axis=0)
    nsp = int(spatial_rots.shape[0])
    # Full canonical table: unitary first half [0..nsp-1], antiunitary second half (-R) [nsp..2*nsp-1].
    rotations = np.concatenate([spatial_rots, -spatial_rots], axis=0)

    # Build shard-local 4-element orbits inside each shard!
    # On P=1 (L=16): orbits of size 4: [0..3], [4..7], [8..11], [12..15].
    # On P=4 (px=2, L=8): orbits of size 4 inside each shard: [0..3], [4..7] on shard 0; [8..11], [12..15] on shard 1.
    perm = np.zeros((2 * nsp, m), dtype=np.int32)
    wraps = np.zeros((2 * nsp, m, 3), dtype=np.int32)
    for op in range(2 * nsp):
        s_sp = op % nsp
        for base in range(0, m, 4):
            if s_sp == 0:  # identity
                cycle = [0, 1, 2, 3]
            elif s_sp == 1:  # C2z: (0<->2, 1<->3)
                cycle = [2, 3, 0, 1]
            elif s_sp == 2:  # C4z: (0->1->2->3->0)
                cycle = [1, 2, 3, 0]
            else:  # C4z^-1: (0->3->2->1->0)
                cycle = [3, 0, 1, 2]
            for off, dst in enumerate(cycle):
                perm[op, base + off] = base + dst
                if op > 0:
                    wraps[op, base + off] = np.array(
                        [(op + base // 4 + off) % 3 - 1, (op - off) % 3 - 1, 0], dtype=np.int32
                    )
    # Identity row must have zero wraps.
    wraps[0] = 0

    # 3 IBZ q-points on 2x2x1: q=0 (0,0,0), q=1 (0,1/2,0), q=3 (1/2,1/2,0).
    # Unfold map on 4 full-BZ q points: q=0->parent 0 (E), q=1->parent 1 (E),
    # q=2 (1/2,0,0)->parent 1 (C4z if nontrivial else E), q=3->parent 2 (E).
    if include_non_trivial_lg:
        q_irr_full = np.array([0, 1, 3], dtype=np.int32)
        irr_idx_q = np.array([0, 1, 1, 2], dtype=np.int32)
        sym_idx_q = np.array([0, 0, 2, 0], dtype=np.int32)
        auth_rows = np.arange(2 * nsp if trs_measured else nsp, dtype=np.int32)
    else:
        q_irr_full = np.array([0, 1, 2, 3], dtype=np.int32)
        irr_idx_q = np.array([0, 1, 2, 3], dtype=np.int32)
        sym_idx_q = np.array([0, 0, 0, 0], dtype=np.int32)
        auth_rows = np.array([0], dtype=np.int32)

    q_irr_frac = np.stack(np.unravel_index(q_irr_full, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
    nq = int(q_irr_full.size)
    kmax = 8

    canon_rows = np.arange(2 * nsp, dtype=np.int32)
    header = {
        "representation": "scalar-trs-even-s" if trs_measured else "scalar-ordered-ph",
        "grid": list(grid),
        "q_order": "canonical-full-flat",
        "q_shift": [0.0, 0.0, 0.0],
        "q_irr_full_idx": q_irr_full.tolist(),
        "n_q_irr": nq,
        "n_q_full": 4,
        "n_mu_logical": m,
        "nspinor": 1,
        "Kmax": kmax,
        "K": [kmax] * nq,
        "trs_measured": bool(trs_measured),
        "trs_policy": {"trs_measured": bool(trs_measured), "unfold_sym_idx": sym_idx_q.tolist()},
        "recipe": {"operator_realization": "little-group-reynolds-v1"},
        "qirr": {
            "irr_idx_q": irr_idx_q.tolist(),
            "sym_idx_q": sym_idx_q.tolist(),
            "q_irr_frac": q_irr_frac.tolist(),
            "n_sym_spatial": nsp,
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
        "operations": {
            "rows": canon_rows.tolist(),
            "antiunitary": (canon_rows >= nsp).tolist(),
            "typing_source": "synthetic-test-fixture",
            "rotation": rotations.tolist(),
            "authorized_rows": auth_rows.tolist(),
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
    }

    from symmetry_maps.maps import certify_endpoint_locality
    certs = {
        ax: certify_endpoint_locality(perm, mesh=mesh, mesh_axis=ax)
        for ax in ("x", "y")
    }
    policy = SimpleNamespace(
        trs_measured=bool(trs_measured),
        kgrid=grid,
        unfold_sym_idx=sym_idx_q,
    )
    tables = dict(
        parent_span=(0, nq),
        rows=np.arange(4, dtype=np.int32),
        parent_rows=irr_idx_q,
        sym_rows=sym_idx_q,
        policy=policy,
        q_frac=q_irr_frac,
        packed_perm=perm,
        wraps=wraps,
        certificates=certs,
        n_sym_spatial=nsp,
    )
    identity_axis = SimpleNamespace(
        pack_permutations_host=lambda p, require_local=False: np.asarray(p, dtype=np.int32),
        pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, dtype=np.int32),
    )
    meta = SimpleNamespace(
        nkx=2, nky=2, nkz=1, nk_tot=4, n_rmu=m, nspinor=1,
        mu_basis=SimpleNamespace(
            n_packed=m, n_logical=m, mesh_xy=mesh,
            active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=identity_axis),
        ),
    )
    return meta, header, tables


def _check_tangential_row_synthesis_parity(mesh: Mesh):
    from distrib_la import gemm_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.subtile_stream import plan_windows
    from symmetry_maps import project_little_group_operator

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    for include_lg, trs_flag in ((True, True), (True, False), (False, True), (False, False)):
        meta, header, tables = _build_symmetric_fixture(
            mesh, include_non_trivial_lg=include_lg, trs_measured=trs_flag)
        nq = int(header["n_q_irr"])
        m = int(meta.mu_basis.n_packed)
        L = m // px
        kmax = int(header["Kmax"])

        # Verify orbit cuts detect every 4-element orbit boundary inside each shard.
        cuts = mpa_sigma._tangential_lg_cuts(meta, header, (0, nq), mesh_xy=mesh, tables=tables)
        if include_lg:
            assert cuts == tuple(range(4, L, 4)), f"expected 4-row orbit cuts, got {cuts}"
        else:
            assert cuts == tuple(range(1, L)), f"expected unit cuts, got {cuts}"

        rng = np.random.default_rng(700 + int(include_lg) * 10 + int(trs_flag))
        b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
        poles_np = (0.5 + np.arange(nq)[:, None] * 0.2 + np.arange(kmax)[None, :] * 0.15) ** 2
        intervals_np = np.array([[0, kmax], [1, kmax - 1], [0, kmax - 2], [2, kmax]][:nq], dtype=np.int32)
        e_ref_b, t_node = 0.17, 0.35 + 0.11j

        # Reference full-face synthesis + project_little_group_operator (exact production path).
        grid = tuple(header["grid"])
        qids = np.asarray(header["q_irr_full_idx"])
        qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
        face_sh = NamedSharding(mesh, P(None, "x", "y"))

        # Pick overlapping windows (e.g. R=4 on L=8 -> 2 passes; plus test R=4 on L=16 -> 4 passes).
        R, windows = plan_windows(L, 16 * m, lambda: cuts, tile_bytes=4 * 16 * m)
        assert len(windows) > 1 and R < L

        row_realize = mpa_sigma._tangential_row_realizer(
            meta, header, (0, nq), mesh_xy=mesh, R=R, tables=tables)

        for layout in ("axis", "face"):
            specs = mpa_sigma._tangential_factor_specs(layout)
            b_x = jax.device_put(b_np, NamedSharding(mesh, specs[0]))
            b_y = jax.device_put(b_np, NamedSharding(mesh, specs[1]))
            poles_d = jax.device_put(poles_np, NamedSharding(mesh, P()))
            iv_d = jax.device_put(intervals_np, NamedSharding(mesh, P()))

            gemm_full = gemm_plan(mesh, m=m, k=kmax, n=m, nq=nq, dtype=np.complex128,
                                  layout=layout, enable_active_range=True, warmup=False)
            plus_full, tr_full = mpa_sigma.synthesize_tangential_parents(
                b_x, b_y, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                gemm=gemm_full, layout=layout, active_range=True)
            if include_lg or trs_flag:
                w_ref, wt_ref = project_little_group_operator(
                    plus_full, transposed_partner=tr_full, q_full_idx=qids, q_irr_frac=qfrac,
                    sym_mats_k=np.asarray(header["operations"]["rotation"]),
                    sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
                    L_table=np.asarray(tables["wraps"], dtype=np.int32),
                    active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
                    kgrid=grid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
                    mesh=mesh, active_mask=meta.mu_basis.active_mask,
                    fixed_q_trs=bool(trs_flag))
            else:
                w_ref, wt_ref = plus_full, tr_full
            w_ref_np, wt_ref_np = np.asarray(w_ref), np.asarray(wt_ref)

            # Row-pass synthesis + row_realize across every window (s, lo, hi).
            gemm_row = gemm_plan(mesh, m=px * R, k=kmax, n=m, nq=nq, dtype=np.complex128,
                                 layout=layout, enable_active_range=True, warmup=False)
            w_rec = np.zeros_like(w_ref_np)
            wt_rec = np.zeros_like(wt_ref_np)
            for s, lo, hi in windows:
                s_i, lo_i, hi_i = jnp.int32(s), jnp.int32(lo), jnp.int32(hi)
                raw_p, raw_t = mpa_sigma.synthesize_tangential_slab(
                    b_x, b_y, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                    gemm=gemm_row, rs=s_i, S_mu=R, layout=layout, active_range=True)
                wp, wtp = row_realize(raw_p, raw_t, s_i, lo_i, hi_i)
                wp_np, wtp_np = np.asarray(wp), np.asarray(wtp)
                # Dead rows outside [lo, hi) must be exact zero on every X shard.
                for x_rank in range(px):
                    shard_w = wp_np[:, x_rank * R : (x_rank + 1) * R, :]
                    shard_wt = wtp_np[:, x_rank * R : (x_rank + 1) * R, :]
                    if lo > 0:
                        np.testing.assert_array_equal(shard_w[:, :lo, :], 0.0)
                        np.testing.assert_array_equal(shard_wt[:, :lo, :], 0.0)
                    if hi < R:
                        np.testing.assert_array_equal(shard_w[:, hi:, :], 0.0)
                        np.testing.assert_array_equal(shard_wt[:, hi:, :], 0.0)
                    dst_lo, dst_hi = x_rank * L + s + lo, x_rank * L + s + hi
                    w_rec[:, dst_lo:dst_hi, :] = shard_w[:, lo:hi, :]
                    wt_rec[:, dst_lo:dst_hi, :] = shard_wt[:, lo:hi, :]

            np.testing.assert_allclose(w_rec, w_ref_np, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(wt_rec, wt_ref_np, rtol=1e-13, atol=1e-13)
            assert w_ref.sharding.is_equivalent_to(face_sh, 3)


def test_tangential_row_synthesis_and_realizer_parity_p1():
    _check_tangential_row_synthesis_parity(_make_mesh(1, 1))


def _p4_tangential_row_synthesis():
    _check_tangential_row_synthesis_parity(_make_mesh(2, 2))


def test_tangential_row_synthesis_and_realizer_parity_p4():
    _run_p4_control("tangential_row_synth")


def _check_tangential_row_sigma_end_to_end(mesh: Mesh):
    """Full Sigma(tau) contraction: fused 1D row synthesis vs full-face SynthesisTau (<1e-13)."""
    import warnings
    from distrib_la import gemm_plan
    from ffi.fft import xla_reference
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.subtile_stream import green_operand_program
    from symmetry_maps import QirrOperator, SymMaps, device_load_tables, project_little_group_operator

    meta, header, tables = _build_symmetric_fixture(mesh, include_non_trivial_lg=True, trs_measured=True)
    nq, m, kmax = int(header["n_q_irr"]), int(meta.mu_basis.n_packed), int(header["Kmax"])
    px = int(mesh.shape["x"])
    nb, nb_sig, ns = 4, 4, 1
    kgrid = (2, 2, 1)
    fft_grid = (4, 4, 2)
    kf = np.stack(np.unravel_index(np.arange(4), kgrid), axis=1) / np.asarray(kgrid, np.float64)[None, :]
    wfn_stub = SimpleNamespace(
        trs_holds=False,
        ntran=1,
        kgrid=np.asarray(kgrid, np.int32),
        nkpts=int(kf.shape[0]),
        kpoints=kf,
        sym_matrices=np.eye(3, dtype=np.int64)[None],
        shift=np.zeros(3, np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(m), fft_grid), axis=1).astype(np.int32)
    k_unfold_plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh, nspinor=ns, parent_k_frac=kf)
    n_kpar = int(k_unfold_plan.n_parent)

    rng = np.random.default_rng(909 + px)
    psi_l = (rng.normal(size=(n_kpar, ns, m, nb)) + 1j * rng.normal(size=(n_kpar, ns, m, nb))) / 3.0
    psi_r = np.transpose(psi_l, (0, 3, 1, 2)).copy()
    psi_pl = np.transpose(psi_l, (0, 3, 1, 2)).copy()
    psi_pr = np.transpose(psi_l, (0, 1, 2, 3)).copy()
    e_a = rng.uniform(-0.8, 0.8, size=(n_kpar, nb))
    mask_a = np.ones((n_kpar, nb), dtype=bool)
    b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
    poles_np = (0.6 + np.arange(nq)[:, None] * 0.2 + np.arange(kmax)[None, :] * 0.1) ** 2
    intervals_np = np.array([[0, kmax], [1, kmax - 1], [0, kmax - 2]], dtype=np.int32)

    q_wedge = QirrOperator(
        values=None,
        irr_idx=np.asarray(header["qirr"]["irr_idx_q"], np.int32),
        sym_idx=np.asarray(header["qirr"]["sym_idx_q"], np.int32),
        sym_perm=np.asarray(tables["packed_perm"], np.int32),
        L_table=np.asarray(tables["wraps"], np.int32),
        q_irr_frac=np.asarray(header["qirr"]["q_irr_frac"], np.float64),
        n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
        full_rows=np.asarray(header["q_irr_full_idx"], np.int32),
        trs_rule="pair_transpose",
    )
    w_load = device_load_tables(q_wedge.load_tables(mesh), mesh)
    specs = mpa_sigma._tangential_factor_specs("axis")
    b_x = jax.device_put(b_np, NamedSharding(mesh, specs[0]))
    b_y = jax.device_put(b_np, NamedSharding(mesh, specs[1]))
    poles_d = jax.device_put(poles_np, NamedSharding(mesh, P()))
    iv_d = jax.device_put(intervals_np, NamedSharding(mesh, P()))

    grid = tuple(header["grid"])
    qids = np.asarray(header["q_irr_full_idx"])
    qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
    gemm_full = gemm_plan(mesh, m=m, k=kmax, n=m, nq=nq, dtype=np.complex128,
                          layout="axis", enable_active_range=True, warmup=False)

    def full_w_kernel(factors_by_panel, poles_by_panel, intervals, load, e_ref, t_node):
        plus, tr = mpa_sigma.synthesize_tangential_parents(
            *factors_by_panel[0], poles_by_panel[0], intervals, e_ref, t_node,
            mesh_xy=mesh, gemm=gemm_full, layout="axis", active_range=True)
        w, wt = project_little_group_operator(
            plus, transposed_partner=tr, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=np.asarray(header["operations"]["rotation"]),
            sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
            L_table=np.asarray(tables["wraps"], dtype=np.int32),
            active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
            kgrid=grid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
            mesh=mesh, active_mask=meta.mu_basis.active_mask, fixed_q_trs=True)
        return w, wt, load

    face_kwargs = dict(
        layout="face",
        face_shape=(n_kpar, nb, m, ns),
        face_band_extent=nb_sig,
        energy_windows=False,
        k_unfold_plan=k_unfold_plan,
    )
    sigma_axis = SimpleNamespace(carrier=nb_sig)
    placed = green_operand_program(mesh, "axis")(
        jax.device_put(psi_l, NamedSharding(mesh, P(None, None, "x", "y"))),
        jax.device_put(psi_r, NamedSharding(mesh, P(None, "x", None, "y"))),
        jax.device_put(psi_pl, NamedSharding(mesh, P(None, "x", None, "y"))),
        jax.device_put(psi_pr, NamedSharding(mesh, P(None, None, "x", "y"))),
    )
    e_d = jax.device_put(e_a, NamedSharding(mesh, P()))
    m_d = jax.device_put(mask_a, NamedSharding(mesh, P()))
    e_ref_a, e_ref_b, t_node = jnp.float64(0.1), jnp.float64(0.2), jnp.complex128(0.4 + 0.08j)

    with xla_reference():
        for brackets in (None, ((0, 2), (2, 4))):
            spec = SimpleNamespace(
                sigma_axis=sigma_axis, brackets=brackets, bracketed=brackets is not None,
                face_kwargs=face_kwargs, k_unfold_plan=k_unfold_plan, defer_finish=False,
            )
            syn_full = mpa_sigma.WSynthesis(
                full_w_kernel,
                lambda _sp, iv: (((b_x, b_y),), (poles_d,), iv, w_load),
                lambda: (((b_x, b_y),), (poles_d,)),
                lambda _r=None: None,
                0, ("test-full", px, brackets),
            )
            syn_full.q_wedge = q_wedge
            syn_full._subtile_synth = None

            syn_row = mpa_sigma.WSynthesis(
                full_w_kernel,
                lambda _sp, iv: (((b_x, b_y),), (poles_d,), iv, w_load),
                lambda: (((b_x, b_y),), (poles_d,)),
                lambda _r=None: None,
                0, ("test-row", px, brackets),
            )
            syn_row.q_wedge = q_wedge
            syn_row._subtile_synth = dict(
                header=header, layout="axis", width=kmax, n_chunks=1, chunked=False,
                panels=(dict(span=(0, nq), count=nq, tables=tables),),
                weights_fn=mpa_sigma._tangential_weights, nq=nq, m=m,
                factor_specs=specs,
            )
            slab_plan = mpa_sigma.choose_sigma_pole_slabs(
                mesh_xy=mesh, kgrid=kgrid, k_unfold_plan=k_unfold_plan, q_wedge=q_wedge,
                face_shape=(n_kpar, nb, m, ns), face_band_extent=nb_sig,
                n_q_pole=nq, n_p_batch=1, is_tangential_synth=True,
                _force_subtile_2d=(2, 1),
            )
            assert slab_plan is not None and slab_plan.n_row_slabs == 2 and slab_plan.n_col_slabs == 1

            tau_full = mpa_sigma._build_scalar_synthesis_tau(spec, syn_full, placed, "axis", meta, mesh)
            tau_row = mpa_sigma._build_scalar_synthesis_tau(
                spec, syn_row, placed, "axis", meta, mesh, slab_plan=slab_plan,
            )
            assert tau_full._row_spatial_for is None
            assert tau_row._row_spatial_for is not None

            args_f = tau_full.window_arguments(placed[0], placed[2], e_d, m_d, e_ref_a, e_ref_b, "cond", iv_d)
            out_full = np.asarray(tau_full.window_kernel("cond")(*args_f, t_node, jnp.int32(1)))
            from gw.subtile_stream import window_rows as _win_rows
            xn_spec = P(None, "x", None, None)
            xr_spec = P(None, None, None, "x")
            cs_0 = int(slab_plan.col_starts[0])
            clo_0, chi_0 = (int(v) for v in slab_plan.col_spans[0])
            out_row = np.zeros_like(out_full)
            for b_idx in range(slab_plan.n_row_slabs):
                rs_b = int(slab_plan.row_starts[b_idx])
                rlo_b, rhi_b = (int(v) for v in slab_plan.row_spans[b_idx])
                xn_b = _win_rows(placed[0], mesh, jnp.int32(rs_b), slab_plan.S_rows, axis=1, spec=xn_spec)
                xr_b = _win_rows(placed[2], mesh, jnp.int32(rs_b), slab_plan.S_rows, axis=3, spec=xr_spec)
                col_spec_b = jax.device_put(np.asarray([cs_0, clo_0, chi_0, rs_b, rlo_b, rhi_b], dtype=np.int32), NamedSharding(mesh, P()))
                slab_win_b = jax.device_put(slab_plan.row_windows[b_idx], NamedSharding(mesh, P()))
                args_r = tau_row.window_arguments(
                    xn_b, xr_b, e_d, m_d, e_ref_a, e_ref_b, "cond", iv_d,
                    slab_windows=slab_win_b, col_spec=col_spec_b,
                )
                out_row += np.asarray(tau_row.window_kernel("cond")(*args_r, t_node, jnp.int32(1)))
            np.testing.assert_allclose(out_row, out_full, rtol=1e-13, atol=1e-13)


def test_tangential_row_sigma_end_to_end_parity_p1():
    _check_tangential_row_sigma_end_to_end(_make_mesh(1, 1))


def _p4_tangential_row_sigma_e2e():
    _check_tangential_row_sigma_end_to_end(_make_mesh(2, 2))


def test_tangential_row_sigma_end_to_end_parity_p4():
    _run_p4_control("tangential_row_sigma_e2e")


# ============================================================================
# Task 4: Shared SubTile2DGrid / build_subtile_2d_grid / select_subtile_2d_grid
# ============================================================================

def test_subtile_2d_grid_build_and_selector():
    from gw.subtile_stream import (
        SubTile2DGrid,
        build_subtile_2d_grid,
        plan_windows,
        select_subtile_2d_grid,
    )

    col_cuts_called = False

    def _col_cuts():
        nonlocal col_cuts_called
        col_cuts_called = True
        return (4, 8, 12)

    # Case 1: 1x1 target returns None and never consults col_cuts.
    assert build_subtile_2d_grid(
        16, 16, target_row_slabs=1, target_col_slabs=1,
        row_cuts=(4, 8, 12), col_cuts=_col_cuts,
        row_plan_fn=lambda s_cols, cuts_fn: plan_windows(16, 16 * s_cols, cuts_fn, tile_bytes=16 * 16 * 16),
    ) is None
    assert not col_cuts_called

    # Case 2: 1D row slabs (2x1) split rows without consulting col_cuts.
    g_1d = build_subtile_2d_grid(
        16, 16, target_row_slabs=2, target_col_slabs=1,
        row_cuts=(4, 8, 12), col_cuts=_col_cuts,
        row_plan_fn=lambda s_cols, cuts_fn: plan_windows(16, 16 * s_cols, cuts_fn, tile_bytes=4 * 16 * 16),
    )
    assert isinstance(g_1d, SubTile2DGrid)
    assert (g_1d.n_row_slabs, g_1d.n_col_slabs) == (2, 1)
    assert g_1d.col_starts == (0,) and g_1d.S_cols == 16
    assert not col_cuts_called

    # Case 3: select_subtile_2d_grid orders by (n_row * n_col, abs(n_row - n_col), n_col, n_row).
    visited: list[tuple[int, int]] = []

    def _need(s_mu: int, s_nu: int) -> float:
        visited.append((s_mu, s_nu))
        return float(s_mu * s_nu)

    sel = select_subtile_2d_grid(16, 16, need_bytes_fn=_need, room_bytes=100.0, safety=0.90)
    # 2x1 gives 8*16=128 > 90; 3x1 gives 6*16=96 > 90; area 4 fits (64 <= 90)
    # and balanced (2, 2) precedes unbalanced (4, 1) under abs(n_row - n_col).
    assert sel == (2, 2, 8, 8)


def test_subtile_2d_grid_nonuniform_orbits_and_parity():
    from gw.subtile_stream import (
        SubTile2DGrid,
        build_subtile_2d_grid,
        plan_windows,
        select_subtile_2d_grid,
    )

    rng = np.random.default_rng(4242)
    mu_loc, nu_loc, na, nb = 13, 14, 5, 6
    row_cuts = (4, 9)           # non-uniform orbit spans: 4, 5, 4 -> R = 5
    col_cuts = (3, 7, 10)       # non-uniform orbit spans: 3, 4, 3, 4 -> S_cols = 4

    L_mat = rng.normal(size=(na, mu_loc)) + 1j * rng.normal(size=(na, mu_loc))
    A_mat = rng.normal(size=(mu_loc, nu_loc)) + 1j * rng.normal(size=(mu_loc, nu_loc))
    R_mat = rng.normal(size=(nu_loc, nb)) + 1j * rng.normal(size=(nu_loc, nb))
    ref = L_mat @ A_mat @ R_mat

    grid = select_subtile_2d_grid(
        mu_loc, nu_loc,
        need_bytes_fn=lambda sm, sn: float(sm * sn * 16),
        room_bytes=float(6 * 7 * 16),
        safety=0.90,
        max_row_slabs=len(row_cuts) + 1,
        max_col_slabs=len(col_cuts) + 1,
        build_fn=lambda nr, nc: build_subtile_2d_grid(
            mu_loc, nu_loc, target_row_slabs=nr, target_col_slabs=nc,
            row_cuts=row_cuts, col_cuts=col_cuts,
            row_plan_fn=lambda s_cols, cf: plan_windows(mu_loc, 16 * s_cols, cf, tile_bytes=5 * s_cols * 16),
        ),
        verify_need_fn=lambda g: float(g.S_rows * g.S_cols * 16),
    )
    assert isinstance(grid, SubTile2DGrid)
    assert grid.n_row_slabs >= 2 and grid.n_col_slabs >= 2

    acc = np.zeros((na, nb), dtype=np.complex128)
    for c_idx in range(grid.n_col_slabs):
        cs = grid.col_starts[c_idx]
        clo, chi = grid.col_spans[c_idx]
        cmask = (np.arange(grid.S_cols) >= clo) & (np.arange(grid.S_cols) < chi)
        for b_idx in range(grid.n_row_slabs):
            rs = grid.row_starts[b_idx]
            for s_full, _s_rel, lo, hi in grid.row_windows[b_idx]:
                if hi <= lo:
                    continue
                rmask = (np.arange(grid.R) >= lo) & (np.arange(grid.R) < hi)
                l_sl = L_mat[:, s_full:s_full + grid.R]
                a_sl = A_mat[s_full:s_full + grid.R, cs:cs + grid.S_cols]
                r_sl = R_mat[cs:cs + grid.S_cols, :]
                a_live = np.where(rmask[:, None] & cmask[None, :], a_sl, 0.0)
                acc = acc + (l_sl @ a_live) @ r_sl
    np.testing.assert_allclose(acc, ref, rtol=1e-13, atol=1e-13)


_P4_CONTROLS = {
    "local_coulomb": _p4_local_coulomb,
    "dyson_parity": _p4_dyson_parity,
    "tangential_row_synth": _p4_tangential_row_synthesis,
    "tangential_row_sigma_e2e": _p4_tangential_row_sigma_e2e,
}


# ==========================================================================
# Source: tests/test_w17_xla_compile_tangential.py
# ==========================================================================
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax._src import compiler
from jax.sharding import NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


def _count_compiles(monkeypatch):
    """Hook ``compiler.compile_or_get_cached`` and return the live compile list."""
    compiles = []
    orig = compiler.compile_or_get_cached

    def _hook(*args, **kwargs):
        compiles.append(str(args[1])[:80])
        return orig(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_or_get_cached", _hook)
    return compiles


def _pencil_ref_svd(zps, size, columns, steps):
    rank = min(size, len(zps) * len(columns))
    rows = np.arange(size, dtype=np.float64)[:, None]
    cols = np.asarray(columns, dtype=np.float64)[None, :]
    out = []
    for padding, step in steps:
        base = -padding + (rows + cols) * step
        h, sh = [], []
        for z in zps:
            blk = 1.0 / (base - z)
            sc = 1.0 / np.linalg.norm(blk)
            h.append(sc * blk)
            sh.append(sc / (base + step - z))
        u, s, vh = np.linalg.svd(np.hstack(h), full_matrices=False)
        out.append((s[:rank], u[:, :rank].conj().T @ np.hstack(sh) @ vh[:rank].conj().T))
    return out


# ---------------------------------------------------------------------------
# 1. Response pencil host threshold (256 CUDA / 1024 ROCm) & parity
# ---------------------------------------------------------------------------

def test_w17_response_pencil_threshold_and_rocm_safety(monkeypatch):
    import lxkit
    from gw import response_pencil as rp

    assert rp._HOST_PENCIL_MAX_SIZE == 256
    assert rp._host_pencil_max_size() == 256

    dp = rp.DevicePencils()
    compiles = _count_compiles(monkeypatch)
    assert dp.prepare([(64, 4, 8), (128, 6, 12), (256, 8, 16)]) == 0
    rng = np.random.default_rng(1701)
    steps = ((0.25, 0.31), (0.42, 0.19))
    for size, n_p, n_c in ((128, 3, 8), (256, 4, 10)):
        zps = rng.uniform(0.1, 1.5, n_p) + 1j * rng.uniform(0.5, 2.5, n_p)
        cols = np.arange(n_c, dtype=np.int64) * 2
        got = list(dp(zps, size, cols, steps))
        ref = _pencil_ref_svd(zps, size, cols, steps)
        for (s, sh), (sr, shr) in zip(got, ref):
            live = sr > 1e-10 * sr[0]
            np.testing.assert_allclose(s[live], sr[live], rtol=1e-11, atol=1e-13)
            k = int(min(20, np.sum(sr > 1e-6 * sr[0])))
            ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
            np.testing.assert_allclose(
                ord_(np.linalg.eigvals(sh[:k, :k])),
                ord_(np.linalg.eigvals(shr[:k, :k])),
                rtol=2e-7,
                atol=2e-8,
            )
    assert compiles == [], f"size<=256 must run on host SciPy with 0 XLA compiles, got {compiles}"
    assert rp._compile_key((260, 4, 70)) == ("bucket", 512, 512)

    # W44: ROCm leg uses bucketed rank-k rSVD above 256 (matching CUDA), 0 compiles <= 256.
    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "rocm")
    assert rp._use_bucketed_pencil() is True
    assert rp._host_pencil_max_size() == 256
    assert rp.DevicePencils().prepare([(128, 4, 16), (256, 6, 20)]) == 0
    assert rp._compile_key((1200, 8, 24)) == ("bucket", 2048, 2048)


# ---------------------------------------------------------------------------
# 2. Tangential directions: runtime act(), take(), fused eigh/herm, RSVD dedupe
# ---------------------------------------------------------------------------

def test_w17_tangential_directions_act_collapse_and_fused_selection(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_directions as td
    from common.device_index import device_index

    rng = np.random.default_rng(1702)
    world, n, r, n_s = int(mesh2x2.size), 16, 4, 4
    w_np = wf.cgrand(rng, world, n_s, n, n)
    dw_np = wf.cgrand(rng, world, n_s, n, n)
    x_np = wf.cgrand(rng, world, n, r)
    pts_np = np.asarray([0.3 + 0.7j, -0.4 + 1.1j, 0.0 + 0.9j, 0.6 - 0.2j], np.complex128)
    pts_d = td.device_points(mesh2x2, pts_np)
    j1 = device_index(mesh2x2, 1)

    # 2a. Runtime act(conjugate, scale): 1 compile across all 6 (conj, scale) modes on BOTH layouts
    modes = (
        (False, None),
        (True, None),
        (False, (2, False)),
        (True, (2, True)),
        (True, (-2, False)),
        (False, (-2, True)),
    )
    for layout, spec in (("batch", P(("x", "y"), None, None)), ("face", P(None, "x", "y"))):
        td._round_kernels.cache_clear()
        k = td._round_kernels(mesh2x2, layout)
        spec4 = P(("x", "y"), None, None, None) if layout == "batch" else P(None, None, "x", "y")
        w_d = wf.put(w_np, mesh2x2, spec4)
        dw_d = wf.put(dw_np, mesh2x2, spec4)
        x_d = wf.put(x_np, mesh2x2, spec)
        compiles = _count_compiles(monkeypatch)
        for conj, scale in modes:
            o_d, a_d = k.act(conj, scale)(w_d, dw_d, j1, x_d, pts_d, j1)
            w_s = w_np[:, 1].conj().transpose(0, 2, 1) if conj else w_np[:, 1]
            dw_s = dw_np[:, 1].conj().transpose(0, 2, 1) if conj else dw_np[:, 1]
            sc = 1.0 if scale is None else scale[0] * (np.conj(pts_np[1]) if scale[1] else pts_np[1])
            np.testing.assert_allclose(wf.gather(o_d), w_s @ x_np, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(wf.gather(a_d), (dw_s @ x_np) * sc, rtol=1e-13, atol=1e-13)
        assert len(compiles) == 1, f"{layout} act() compiled {len(compiles)} times across 6 modes: {compiles}"

    # 2b. Dynamic take(indices): 1 compile for distinct same-length index tuples
    td._round_kernels.cache_clear()
    k_b = td._round_kernels(mesh2x2, "batch")
    w4_d = wf.put(w_np, mesh2x2, P(("x", "y"), None, None, None))
    compiles = _count_compiles(monkeypatch)
    t0 = k_b.take((0, 2))(w4_d)
    t1 = k_b.take((1, 3))(w4_d)
    t2 = k_b.take((3, 0))(w4_d)
    assert len(compiles) == 1, f"take() compiled {len(compiles)} times: {compiles}"
    np.testing.assert_array_equal(wf.gather(t0), w_np[:, [0, 2]])
    np.testing.assert_array_equal(wf.gather(t1), w_np[:, [1, 3]])
    np.testing.assert_array_equal(wf.gather(t2), w_np[:, [3, 0]])

    # 2c. Fused infinity_directions & 4D imaginary leading_response_directions:
    #     zero separate hermitian/negative_hermitian/flatten/unflatten compiles,
    #     fixed recipe carrier min_extent, and exact < 1e-12 parity.
    eigh_plan = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)
    extent = td.port_extent(mesh2x2)
    m1_np = wf.cgrand(rng, world, n, n)
    m1_sym = 0.5 * (m1_np + m1_np.conj().transpose(0, 2, 1))
    # Force low rank (rank 2 < recipe width 6) + tiny anti-Hermitian defect to test fused Herm + min_extent
    low_m1 = np.zeros_like(m1_sym)
    for p in range(world):
        q_u, _ = np.linalg.qr(wf.cgrand(rng, n, 2))
        anti_h = 0.5 * (m1_np[p] - m1_np[p].conj().T)
        low_m1[p] = (q_u * np.array([5.0, 2.0])[None]) @ q_u.conj().T + 1e-13 * anti_h
    m1_d = wf.put(low_m1, mesh2x2, P(("x", "y"), None, None))
    q_inf, s_inf = td.infinity_directions(
        k_b, m1_d, 6, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    assert q_inf.shape == (world, n, int(extent(6)))
    assert [len(s) for s in s_inf] == [2, 2, 2, 0]
    for p in range(world - 1):
        mh = 0.5 * (low_m1[p] + low_m1[p].conj().T)
        ev = np.linalg.eigvalsh(mh)[::-1][:2]
        np.testing.assert_allclose(s_inf[p], ev, rtol=1e-12, atol=1e-12)
        qg = wf.gather(q_inf)[p, :, :2]
        np.testing.assert_allclose(qg.conj().T @ mh @ qg, np.diag(ev), rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(wf.gather(q_inf)[p, :, 2:], 0.0)

    # 4D imaginary selection fused with -Herm and no flatten/unflatten micro-JITs
    w_im = np.stack([-low_m1, -low_m1[[2, 0, 1, 3]]], axis=1)
    w_im_d = wf.put(w_im, mesh2x2, P(("x", "y"), None, None, None))
    q_im, s_im = td.leading_response_directions(
        w_im_d, 6, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1, herm_sign=-1.0,
        _herm_fallback=k_b.negative_hermitian, min_extent=int(extent(6)),
    )
    assert q_im.shape == (world, 2, n, int(extent(6)))
    assert len(s_im) == world and all(len(s_im[p][s]) == 2 for p in range(world - 1) for s in range(2))

    # 2d. precompile_constructor_entry_ahead compiles only 2 fused kernels (inf + imag)
    td._PRECOMPILED_AHEAD.clear()
    rec = {"infinity_width": 6, "imaginary_width": 6, "multiplet_relative_tolerance": 1e-6}
    futs = td.precompile_constructor_entry_ahead(
        mesh2x2, n=n, logical_n=n, n_batch=world, n_dense_fit=2,
        recipe=rec, native_eigh=eigh_plan.native_fn,
    )
    assert len(futs) == 2 and all(f.result() is not None for f in futs)

    # 2e. _rsvd_batch_kernel deduplicates multiplet_tol and specializes on (k_cert, cert_floor(tau))
    fn1 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=4, tau=1e-3, multiplet_tol=1e-6)
    fn2 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=4, tau=1e-3, multiplet_tol=1e-5)
    fn3 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=8, tau=1e-3, multiplet_tol=1e-5)
    fn4 = td._rsvd_batch_kernel(mesh2x2, 32, 12, cap=4, tau=1e-4, multiplet_tol=1e-5)
    assert fn1 is fn2 and fn3 is not fn1 and fn4 is not fn1

    # 2f. Self-certified rSVD preserves complex-symmetric Takagi conjugate-port closure
    #     span(W V) == span(conj(V)) to < 1e-12 even on slowly decaying spectra.
    n_cs, cap_cs = 64, 8
    q_cs, _ = np.linalg.qr(rng.standard_normal((n_cs, n_cs)) + 1j * rng.standard_normal((n_cs, n_cs)))
    s_slow = np.geomspace(1.0, 2e-2, n_cs)  # slow decay: 5 fixed power steps cannot converge!
    w_cs_1 = (q_cs * s_slow[None]) @ q_cs.T  # exact complex-symmetric W = W^T (Takagi)
    w_cs_1 = 0.5 * (w_cs_1 + w_cs_1.T)
    w_cs = np.stack([w_cs_1] * world)
    w_cs_b = wf.put(w_cs, mesh2x2, P(("x", "y"), None, None))
    rr_cs = wf.put_rep(np.int32(world), mesh2x2)
    s_b, v_b = td._rsvd_batch_kernel(mesh2x2, n_cs, 24)(w_cs_b, rr_cs)
    v_b_np = np.asarray(wf.gather(v_b))[0, :, :cap_cs]
    s_b_np = np.asarray(jax.device_get(s_b))[0, :cap_cs]
    # Exact Takagi conjugate-port closure: W V must lie in span(conj(V))
    wv_b = w_cs_1 @ v_b_np
    vbar_b = v_b_np.conj()
    proj_err_b = np.linalg.norm(wv_b - vbar_b @ (vbar_b.conj().T @ wv_b)) / np.linalg.norm(wv_b)
    assert proj_err_b < 1e-12, f"batch rSVD broke Takagi conjugate-port closure: {proj_err_b:.3e}"
    np.testing.assert_allclose(s_b_np, s_slow[:cap_cs], rtol=1e-12, atol=1e-12)
    # Face rSVD kernel on same slow-decay complex-symmetric W must certify or fall back cleanly
    eigh_cs = distrib_la.plan("eigh", mesh2x2, backend="off", n=n_cs)
    q_f, _ = td._randomized_right_singular_vectors(
        wf.put(w_cs, mesh2x2, P(None, "x", "y")), 1e-3,
        eigh_plan=eigh_cs, column_extent=td.port_extent(mesh2x2),
        multiplet_tol=1e-6, max_rank=cap_cs,
    )
    v_f_np = np.asarray(wf.gather(q_f))[0, :, :cap_cs]
    wv_f = w_cs_1 @ v_f_np
    vbar_f = v_f_np.conj()
    proj_err_f = np.linalg.norm(wv_f - vbar_f @ (vbar_f.conj().T @ wv_f)) / np.linalg.norm(wv_f)
    assert proj_err_f < 1e-12, f"face rSVD broke Takagi conjugate-port closure: {proj_err_f:.3e}"


# ---------------------------------------------------------------------------
# 3. Tangential local & constructor: multi-round extent & export stability
# ---------------------------------------------------------------------------

def test_w17_tangential_round_extent_and_export_stability(mesh2x2, monkeypatch):
    import distrib_la
    from gw.tangential_directions import port_extent
    from gw import tangential_local as tl

    rng = np.random.default_rng(1703)
    world, n, k_poles = int(mesh2x2.size), 24, 24
    extent = port_extent(mesh2x2)
    nodes = (0.7j, 1.9j, -0.7j, -1.9j)
    w_panel = int(extent(6))
    widths = [w_panel] * 4
    iw = int(extent(2))

    # Build 4 synthetic ordered rounds with growing selected widths across rounds
    round_counts_seq = [
        np.tile(np.array([[2, 2], [2, 4], [2, 2], [4, 2]]), (1, 2)),
        np.tile(np.array([[4, 4], [4, 2], [2, 4], [4, 4]]), (1, 2)),
        np.tile(np.array([[6, 4], [4, 6], [6, 2], [4, 4]]), (1, 2)),
        np.tile(np.array([[6, 6], [6, 4], [6, 6], [4, 6]]), (1, 2)),
    ]
    history = {}
    key = ("w17-test", n, True, True)
    tables_seq = [
        tl.round_tables(
            c, widths, nodes, [2] * world, iw, column_extent=extent,
            ordered=True, odd_moments=True, key=key, history=history,
            headroom=tl.SC_ROUND_HEADROOM, full_capacity_below=tl.FULL_CAPACITY_PENCIL_MAX,
        )
        for c in round_counts_seq
    ]
    # All 4 rounds share ONE identical extent = panel capacity (12) from Round 0!
    assert {t["extent"] for t in tables_seq} == {2 * w_panel}

    # Verify large-capacity (> FULL_CAPACITY_PENCIL_MAX) respects SC_ROUND_HEADROOM (no jump to full cap)
    big_hist = {}
    big_widths = [1200, 1200, 1200, 1200]
    big_counts = np.array([[600, 600, 600, 600]] * world)
    t_big = tl.round_tables(
        big_counts, big_widths, nodes, [4] * world, 4, column_extent=extent,
        ordered=True, odd_moments=True, key=("big", 1, True, True), history=big_hist,
        headroom=tl.SC_ROUND_HEADROOM, full_capacity_below=tl.FULL_CAPACITY_PENCIL_MAX,
    )
    assert 1200 < t_big["extent"] < 2400

    # Run reduce_round across all 4 growing rounds -> verify EXACTLY 1 compile of round_program
    # AND exact < 1e-12 parity vs minimal-extent reduction on Round 0.
    def _make_round_data(counts_mat, seed):
        r_local = np.random.default_rng(seed)
        models = []
        for _ in range(world):
            mu = np.sort(r_local.uniform(0.5, 4.0, k_poles))
            c = wf.cgrand(r_local, n, k_poles) / np.sqrt(n)
            models.append((mu, c))
        dirs = [[np.linalg.qr(wf.cgrand(r_local, n, w_panel))[0] for _ in range(2)] for _ in range(world)]
        states = []
        for a, z in enumerate(nodes):
            q_a = np.zeros((world, n, w_panel), np.complex128)
            o_a, d_a = np.zeros_like(q_a), np.zeros_like(q_a)
            for p, (mu, c) in enumerate(models):
                cnt = int(counts_mat[p, a])
                q_a[p, :, :cnt] = dirs[p][a % 2][:, :cnt]
                den = z * mu - 1.0
                w_m = (c / den[None]) @ c.conj().T
                dw_m = (c * (-mu / den ** 2)[None]) @ c.conj().T
                o_a[p], d_a[p] = w_m @ q_a[p], dw_m @ q_a[p]
            states.append((
                z,
                wf.put(q_a, mesh2x2, P(("x", "y"), None, None)),
                wf.put(o_a, mesh2x2, P(("x", "y"), None, None)),
                wf.put(d_a, mesh2x2, P(("x", "y"), None, None)),
            ))
        moments = [
            np.stack([(c * (mu ** -(m + 1))[None]) @ c.conj().T for mu, c in models])
            for m in range(4)
        ]
        qi = np.stack([np.linalg.eigh(0.5 * (moments[1][p] + moments[1][p].conj().T))[1][:, -iw:] for p in range(world)])
        inf = tuple(
            wf.put(arr, mesh2x2, P(("x", "y"), None, None))
            for arr in (qi, *(np.einsum("pij,pjk->pik", m, qi) for m in moments))
        )
        return states, inf

    side = int(tables_seq[0]["active"].shape[-1])
    native_eigh = distrib_la.plan("eigh", mesh2x2, backend="off", n=side).native_fn
    s0, inf0 = _make_round_data(round_counts_seq[0], 1704)
    # Warm Round 0
    r0 = tl.reduce_round(
        s0, inf0, tables_seq[0], real=world, mesh_xy=mesh2x2, native_eigh=native_eigh,
        ordered=True, odd_moments=True, keep_budget=8, all_live=True,
    )
    # Rounds 1..3 with larger counts must incur ZERO recompiles!
    compiles = _count_compiles(monkeypatch)
    for r_idx in range(1, 4):
        sr, infr = _make_round_data(round_counts_seq[r_idx], 1704 + r_idx)
        tl.reduce_round(
            sr, infr, tables_seq[r_idx], real=world, mesh_xy=mesh2x2, native_eigh=native_eigh,
            ordered=True, odd_moments=True, keep_budget=8, all_live=True,
        )
    assert compiles == [], f"Rounds 1..3 recompiled despite stable extent: {compiles}"

    # Parity on Round 0 vs minimal-extent table (no full_capacity_below)
    t0_min = tl.round_tables(
        round_counts_seq[0], widths, nodes, [2] * world, iw, column_extent=extent,
        ordered=True, odd_moments=True,
    )
    assert t0_min["extent"] < tables_seq[0]["extent"]
    native_min = distrib_la.plan("eigh", mesh2x2, backend="off", n=int(t0_min["active"].shape[-1])).native_fn
    r0_min = tl.reduce_round(
        s0, inf0, t0_min, real=world, mesh_xy=mesh2x2, native_eigh=native_min,
        ordered=True, odd_moments=True, keep_budget=8, all_live=True,
    )
    p_full, a_full = np.asarray(jax.device_get(r0[2][0])), np.asarray(jax.device_get(r0[2][1]))
    p_min, a_min = np.asarray(jax.device_get(r0_min[2][0])), np.asarray(jax.device_get(r0_min[2][1]))
    np.testing.assert_array_equal(a_full.sum(axis=-1), a_min.sum(axis=-1))
    for slot in range(world):
        k_live = int(a_full[slot].sum())
        np.testing.assert_allclose(p_full[slot, :k_live], p_min[slot, :k_live], rtol=1e-11, atol=1e-12)

    # One-shot multi-round export width stability via held_round_width -> 1 batch_to_face compile
    exp_hist = {}
    exp_widths = [
        tl.held_round_width(
            extent(k), k, column_extent=extent, history=exp_hist,
            key=("oneshot_exp", n), headroom=tl.SC_ROUND_HEADROOM, max_width=extent(16),
        )
        for k in (10, 11, 8, 10)
    ]
    assert len(set(exp_widths)) == 1
    tl.batch_to_face.cache_clear()
    compiles = _count_compiles(monkeypatch)
    b_dev = wf.put(wf.cgrand(rng, world, n, 16), mesh2x2, P(("x", "y"), None, None))
    for w_exp in exp_widths:
        _ = tl.batch_to_face(mesh2x2, real=world, width=w_exp)(b_dev)
    assert len(compiles) == 1, f"batch_to_face compiled {len(compiles)} times: {compiles}"


# ---------------------------------------------------------------------------
# 4. Response bank: fused ordered charge moments & glue consolidation
# ---------------------------------------------------------------------------

def test_w17_response_bank_ordered_moments_and_glue(mesh2x2, monkeypatch):
    from gw import response_bank as rb

    rng = np.random.default_rng(1705)
    nq, n = 3, 16
    h_np = np.stack([np.diag(1.0 + 0.05 * np.arange(n) + 0.01 * q) for q in range(nq)]).astype(np.complex128)
    a0_np = wf.cgrand(rng, nq, n, n) * 0.05
    a1_np = wf.cgrand(rng, nq, n, n) * 0.03
    o0_np = wf.cgrand(rng, nq, n, n) * 0.04
    o1_np = wf.cgrand(rng, nq, n, n) * 0.02

    # Independent NumPy ordered recurrence reference
    x0_r, x1_r, x2_r, x3_r = (h_np @ v @ h_np for v in (o0_np, a0_np, o1_np, a1_np))
    c0_r = x0_r
    c1_r = x1_r + x0_r @ c0_r
    c2_r = x2_r + x0_r @ c1_r + x1_r @ c0_r
    c3_r = x3_r + x0_r @ c2_r + x1_r @ c1_r + x2_r @ c0_r
    m_ref = tuple(0.5 * (h_np @ c @ h_np) for c in (c0_r, c1_r, c2_r, c3_r))

    def _exec(prog, args, _stage):
        ex = prog.lower(*args).compile()
        raw = ex(*args)
        return prog.finish(args, raw) if hasattr(prog, "finish") else raw

    # Check local ("off"), distributed local-batch (high room), and distributed-face (cap=0)
    led = SimpleNamespace(live_stages=(), cap=64 << 20, at_phase=lambda: None)
    led.room_bytes_per_rank = lambda concurrent_with=(): led.cap
    for backend, cap in (("off", 64 << 20), ("distributed", 64 << 20), ("distributed", 0)):
        led.cap = cap
        rb._response_programs.cache_clear()
        rb._VARIANTS.clear()
        built = rb._response_programs(mesh2x2, n, backend, "auto", 0.25, True, None)
        _, steps, _ = built.bind(led)

        # Standard path (support=None): 1 compile instead of 4!
        ops = tuple(wf.put(arr, mesh2x2, P(None, "x", "y")) for arr in (h_np, a0_np, a1_np, o0_np, o1_np))
        compiles = _count_compiles(monkeypatch)
        got = rb.ordered_moments(steps, _exec, *ops, support=None)
        assert len(compiles) == 1, f"ordered_moments({backend}, cap={cap}) compiled {len(compiles)} times"
        for g, r_ in zip(got, m_ref):
            np.testing.assert_allclose(wf.gather(g), r_, rtol=1e-13, atol=1e-13)
        if backend == "distributed" and cap > 0:
            p_res = steps.fused.resolve(*ops)
            assert isinstance(p_res, rb._LocalDysonVariant)
            hlo = p_res.lower(*ops).compile().as_text()
            assert "all-gather(" not in hlo and "all-to-all" in hlo

        # Support callback path (ordered_optical): 2 compiles (term + tail), exact X0/X1 & M0..M3
        ops2 = tuple(wf.put(arr, mesh2x2, P(None, "x", "y")) for arr in (h_np, a0_np, a1_np, o0_np, o1_np))
        seen = []
        compiles = _count_compiles(monkeypatch)
        got2 = rb.ordered_moments(
            steps, _exec, *ops2,
            support=lambda x0, x1: seen.append((wf.gather(x0), wf.gather(x1))),
        )
        assert len(compiles) == 2, f"ordered_moments(support) compiled {len(compiles)} times"
        np.testing.assert_allclose(seen[0][0], x0_r, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(seen[0][1], x1_r, rtol=1e-13, atol=1e-13)
        for g, r_ in zip(got2, m_ref):
            np.testing.assert_allclose(wf.gather(g), r_, rtol=1e-13, atol=1e-13)

    # Glue helpers: fused conjugate in _MemberRows, dynamic _q_span_slice, _shift_by_constant, squeeze/expand
    carry_np = wf.cgrand(rng, 4, 6, n, n)
    carry_d = wf.put(carry_np, mesh2x2, P(None, None, "x", "y"))
    view = rb._MemberRows(carry_d, 0)
    rows = np.array([0, 2, 4], dtype=np.int64)
    compiles = _count_compiles(monkeypatch)
    r_plain = view.take(1, rows, conjugate=False)
    r_conj = view.take(1, rows, conjugate=True)
    assert len(compiles) == 1
    np.testing.assert_array_equal(wf.gather(r_plain), carry_np[1, rows])
    np.testing.assert_array_equal(wf.gather(r_conj), np.conj(carry_np[1, rows]))

    roots_np = wf.cgrand(rng, 8, n, n)
    roots_d = wf.put(roots_np, mesh2x2, P(None, "x", "y"))
    rb._q_span_slice_program.cache_clear()
    compiles = _count_compiles(monkeypatch)
    s0 = rb._q_span_slice(roots_d, 0, 2, mesh2x2)
    s1 = rb._q_span_slice(roots_d, 2, 4, mesh2x2)
    s2 = rb._q_span_slice(roots_d, 6, 8, mesh2x2)
    assert len(compiles) == 1
    np.testing.assert_array_equal(wf.gather(s0), roots_np[0:2])
    np.testing.assert_array_equal(wf.gather(s1), roots_np[2:4])
    np.testing.assert_array_equal(wf.gather(s2), roots_np[6:8])

    a_d = wf.put(a0_np, mesh2x2, P(None, "x", "y"))
    c_d = wf.put(a1_np, mesh2x2, P(None, "x", "y"))
    compiles = _count_compiles(monkeypatch)
    m_sub = rb._shift_by_constant(a_d, c_d, -1.0, mesh2x2)
    m_add = rb._shift_by_constant(a_d, c_d, 1.0, mesh2x2)
    assert len(compiles) == 1
    np.testing.assert_allclose(wf.gather(m_sub), a0_np - a1_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(wf.gather(m_add), a0_np + a1_np, rtol=1e-14, atol=1e-14)

    compiles = _count_compiles(monkeypatch)
    exp_d = rb._expand_sample_axis(a_d)
    sq_d = rb._squeeze_sample_axis(exp_d)
    assert len(compiles) == 2
    assert exp_d.shape == (nq, 1, n, n) and exp_d.sharding.is_equivalent_to(
        NamedSharding(mesh2x2, P(None, None, "x", "y")), 4)
    np.testing.assert_array_equal(wf.gather(sq_d), a0_np)


# ---------------------------------------------------------------------------
# 5. Resident store: dynamic _model_read (0 all-gather), _resident_update, _tier_tiles
# ---------------------------------------------------------------------------

def test_w17_resident_store_dynamic_read_update_and_tiles(mesh2x2, monkeypatch):
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1706)
    nq, nmu_pad, nmu_log, comp, k_car, kmax = 10, 16, 14, 1, 12, 10
    fac_np = wf.cgrand(rng, nq, nmu_pad, comp, k_car)
    fac_np[:, nmu_log:, :, :] = 0.0
    fac_np[:, :, :, kmax:] = 0.0
    pol_np = rng.uniform(0.2, 5.0, (nq, kmax))

    model = ts.ResidentSectorModel(mesh2x2, label="w17")
    model._fields["factor"] = wf.put(fac_np, mesh2x2, P(None, "x", None, "y"))
    model._fields["poles2_ry2"] = wf.put(pol_np, mesh2x2, P())
    model._logical["factor"] = (nq, nmu_log, comp, kmax)
    model._logical["poles2_ry2"] = (nq, kmax)

    def _ref_read(arr, logical, shape, offset, valid):
        stop = tuple(min(o + s, n_) for o, s, n_ in zip(offset, shape, logical))
        v = arr[tuple(slice(o, max(o, e)) for o, e in zip(offset, stop))]
        v = np.pad(v, tuple((0, s - x) for s, x in zip(shape, v.shape)))
        for ax, lim in enumerate(valid):
            if lim < shape[ax]:
                idx = [slice(None)] * len(shape)
                idx[ax] = slice(lim, None)
                v[tuple(idx)] = 0
        return v

    # 5a. Factor reads across 5 distinct q-offsets & valid tails -> 1 compile & ZERO all-gather!
    ts._model_read.cache_clear()
    compiles = _count_compiles(monkeypatch)
    f_shape = (4, nmu_pad, comp, k_car)
    for q0, vq in ((0, 4), (4, 4), (8, 2), (6, 3), (10, 4)):
        got = model.read_slab(
            "factor", shape=f_shape, offset=(q0, 0, 0, 0),
            partition_spec=P(None, "x", None, "y"), valid_shape=(vq, nmu_log, comp, kmax),
        )
        ref = _ref_read(fac_np, model._logical["factor"], f_shape, (q0, 0, 0, 0), (vq, nmu_log, comp, kmax))
        np.testing.assert_array_equal(wf.gather(got), ref)
    assert len(compiles) == 1, f"_model_read(factor) compiled {len(compiles)} times across 5 q-offsets"

    # Verify zero all-gather of store in _model_read HLO
    fn_r = ts._model_read(mesh2x2, model._fields["factor"].shape, f_shape,
                          (None, (0, nmu_log), None, (0, kmax)), (None, "x", None, "y"))
    hlo_r = fn_r.lower(
        model._fields["factor"],
        wf.put_rep(np.array([0, 0, 0, 0], np.int32), mesh2x2),
        wf.put_rep(np.array([4, nmu_log, comp, kmax], np.int32), mesh2x2),
    ).compile().as_text()
    assert not [ln for ln in hlo_r.splitlines() if "all-gather(" in ln], hlo_r

    # 5b. Poles reads across 5 distinct (q0, c0, valid) -> 1 compile!
    compiles = _count_compiles(monkeypatch)
    p_shape = (4, 6)
    for off, val in (((0, 0), (4, 6)), ((4, 0), (4, 6)), ((8, 0), (2, 6)), ((0, 4), (4, 6)), ((8, 6), (2, 4))):
        got_p = model.read_slab("poles2_ry2", shape=p_shape, offset=off, partition_spec=P(), valid_shape=val)
        ref_p = _ref_read(pol_np, model._logical["poles2_ry2"], p_shape, off, val)
        np.testing.assert_array_equal(wf.gather(got_p), ref_p)
    assert len(compiles) == 1, f"_model_read(poles) compiled {len(compiles)} times across 5 (q0,c0) offsets"

    # 5c. _resident_update unifies check_finite=False/True & logical masking into 1 compile
    bank = ts.ResidentBankPayload(mesh2x2, carrier=16, label="w17_bank", memory_kind="device")
    bank.create_dataset("M1", shape=(4, 14, 14), dtype=np.complex128)
    ts._resident_update.cache_clear()
    compiles = _count_compiles(monkeypatch)
    slab0 = wf.cgrand(rng, 2, 16, 16)
    slab1 = wf.cgrand(rng, 2, 16, 16)
    bank.write_slab("M1", wf.put(slab0, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=False)
    bank.write_slab("M1", wf.put(slab1, mesh2x2, P(None, "x", "y")), offset=(2, 0, 0), require_finite=True)
    assert len(compiles) == 1, f"_resident_update compiled {len(compiles)} times for finite=False/True"
    bank._refuse_nonfinite_writes()
    got_m1 = wf.gather(bank.read_slab(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(None, "x", "y"), valid_shape=(4, 14, 14),
    ))
    np.testing.assert_array_equal(got_m1[:2, :14, :14], slab0[:, :14, :14])
    np.testing.assert_array_equal(got_m1[2:, :14, :14], slab1[:, :14, :14])
    np.testing.assert_array_equal(got_m1[:, 14:, :], 0.0)
    np.testing.assert_array_equal(got_m1[:, :, 14:], 0.0)
    bad = slab0.copy()
    bad[0, 1, 2] = np.nan
    bank.write_slab("M1", wf.put(bad, mesh2x2, P(None, "x", "y")), offset=(0, 0, 0), require_finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        bank._refuse_nonfinite_writes()

    # 5d. _tier_tiles compiles ONCE across all lead indices k=0..3
    ts._tier_tiles.cache_clear()
    a4_np = wf.cgrand(rng, 2, 4, 16, 16)
    a4_d = wf.put(a4_np, mesh2x2, P(None, None, "x", "y"))
    compiles = _count_compiles(monkeypatch)
    for k in range(4):
        tk = ts._tier_tiles(mesh2x2, True)(a4_d, wf.put_rep(np.int32(k), mesh2x2))
        np.testing.assert_array_equal(wf.gather(tk), a4_np[:, k:k + 1])
    assert len(compiles) == 1, f"_tier_tiles compiled {len(compiles)} times across k=0..3"


# ==========================================================================
# Source: tests/test_w18_lane4_compile_crusher.py
# ==========================================================================
from types import SimpleNamespace
import h5py
import numpy as np
import pytest

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
from jax._src import compiler as _jax_compiler
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2():
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _count_compiles__w18_lane4_compile_crusher(monkeypatch):
    """Record every cold XLA compile inside the test scope."""
    hits = []
    orig = _jax_compiler.compile_or_get_cached

    def spy(*args, **kwargs):
        hits.append(len(hits))
        return orig(*args, **kwargs)

    monkeypatch.setattr(_jax_compiler, "compile_or_get_cached", spy)
    return hits


def _make_non_identity_basis(mesh, *, same_extent: bool):
    """Build a non-identity PackedCentroidBasis with n_packed == n_canonical or >."""
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout

    if same_extent:
        # 16 logical centroids in 4 orbits of 4 on 2 shards -> n_packed = n_canonical = 16,
        # with a non-identity permutation (orbit labels reversed).
        groups = np.array([3, 2, 1, 0] * 4, dtype=np.int32)
        layout = build_square_grouped_shard_layout(groups, (2, 2))
        assert layout.axis.n_padded == 16
        idx = np.stack([np.arange(16, dtype=np.int32),
                        np.zeros(16, dtype=np.int32),
                        np.zeros(16, dtype=np.int32)], axis=1)
        basis = PackedCentroidBasis(
            mesh_xy=mesh, layout=layout, canonical_indices=idx,
            n_canonical=16, lattice=(16, 1, 1))
        assert not basis.is_identity and basis.n_packed == basis.n_canonical == 16
        return basis

    # 12 logical centroids in 3 orbits of 4 on 2 shards -> each shard holds 2 orbits (8 slots),
    # so n_packed = 16 > n_canonical = 12 (exactly like Na: 96 > 56).
    groups = np.array([0, 1, 2] * 4, dtype=np.int32)
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    assert layout.axis.n_padded == 16
    idx = np.stack([np.arange(12, dtype=np.int32),
                    np.zeros(12, dtype=np.int32),
                    np.zeros(12, dtype=np.int32)], axis=1)
    basis = PackedCentroidBasis(
        mesh_xy=mesh, layout=layout, canonical_indices=idx,
        n_canonical=12, lattice=(12, 1, 1))
    assert not basis.is_identity and basis.n_packed == 16 and basis.n_canonical == 12
    return basis


# ---------------------------------------------------------------------------
# 1. src/file_io/_slab_io_ffi.py
# ---------------------------------------------------------------------------

def test_slab_io_ffi_deferred_replicated_writes_and_whole_reads(mesh2x2, tmp_path, monkeypatch):
    """Replicated writes/reads via _FfiBackend compile 0 XLA programs and preserve exact data & finite gates."""
    from file_io import _slab_io_ffi as ffi_io
    from file_io.commit_state import COMMIT_STATE, set_commit_state

    path = str(tmp_path / "ffi_repl.h5")

    # Mock the native FFI handle using a real h5py file for dataset creation & read_whole.
    with h5py.File(path, "w") as h5:
        h5.create_dataset(COMMIT_STATE, data=np.zeros((1,), dtype=np.int32))
        set_commit_state(h5, False)

    ds_store: dict[str, tuple[tuple[int, ...], np.dtype]] = {}

    class _MockLoader:
        def has_phdf5_metadata_api(self, _platform=None):
            return True

        def phdf5_ensure_dataset(self, _fh, name, shape, dtype_name):
            dt = np.dtype(dtype_name)
            with h5py.File(path, "a") as h5:
                if name not in h5:
                    h5.create_dataset(name, shape=shape, dtype=dt)
            ds_store[name] = (tuple(int(s) for s in shape), dt)
            return len(ds_store)

        def phdf5_read_whole(self, _fh, name, *, shape, dtype_name, platform=None):
            with h5py.File(path, "r") as h5:
                return np.asarray(h5[name][...], dtype=np.dtype(dtype_name))

        def phdf5_dataset_geometry(self, _fh, name, *, platform=None):
            with h5py.File(path, "r") as h5:
                ds = h5[name]
                return tuple(int(s) for s in ds.shape), str(ds.dtype.name)

    def _forbid(*_a, **_kw):
        raise AssertionError("replicated write/read must NOT dispatch PHDF5 XLA compile")

    monkeypatch.setattr(ffi_io, "_compiled_write", _forbid)
    monkeypatch.setattr(ffi_io, "_get_read_sm", _forbid)
    monkeypatch.setattr(ffi_io, "_get_destinations", _forbid)

    be = ffi_io._FfiBackend.__new__(ffi_io._FfiBackend)
    be._loader = _MockLoader()
    be._open_file = lambda *a, **k: 1
    be._close_file = lambda *a, **k: None
    be._timing_enabled = False
    be.path = path
    be.mesh = mesh2x2
    be.mode = "w"
    be.fh = 1
    be._owner_token = None
    be._ds_ids = {}
    be._geom_init()
    be._deferred_attrs = []
    be._deferred_ds_attrs = []
    be._deferred_slab_writes = []
    be._deferred_slab_bytes = 0
    be._deferred_slab_names = set()
    be._phdf5_written_names = set()
    be._dispatcher = ffi_io._LaneSlot()
    be._queued_bytes = 0
    be._writes_submitted = 0
    be._writes_agreed = 0
    be._platform = lambda: "cpu"

    rng = np.random.default_rng(1801)
    poles_np = rng.uniform(0.5, 5.0, size=(4, 12))
    enk_np = rng.normal(size=(8, 6))
    rep = NamedSharding(mesh2x2, P())
    enk_dev = jax.device_put(enk_np, rep)

    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    # 1) Host numpy partial writes + replicated jax.Array write -> 0 compiles
    be.create_dataset("poles2_ry2", shape=(4, 12), dtype=np.float64)
    be.write_slab("poles2_ry2", poles_np[:2], offset=(0, 0), require_finite=True)
    be.write_slab("poles2_ry2", poles_np[2:], offset=(2, 0), require_finite=True)
    be.write_slab("enk_full", enk_dev, require_finite=True)

    # 2) Read-after-write overlay BEFORE close -> 0 compiles, exact match
    got_whole = be.read_whole("poles2_ry2")
    np.testing.assert_array_equal(got_whole, poles_np)
    got_slice_np = be.read_slab("poles2_ry2", shape=(2, 16), offset=(1, 0),
                                valid_shape=(2, 12), partition_spec=P(), as_numpy=True)
    assert isinstance(got_slice_np, np.ndarray)
    np.testing.assert_array_equal(got_slice_np[:, :12], poles_np[1:3])
    np.testing.assert_array_equal(got_slice_np[:, 12:], 0.0)
    got_enk_dev = be.read_slab("enk_full", shape=(8, 6), offset=(0, 0), partition_spec=P())
    np.testing.assert_array_equal(np.asarray(got_enk_dev), enk_np)
    assert len(compiles) == 0, f"expected 0 compiles, got {len(compiles)}"

    # 3) Close publishes deferred slabs and sets COMMIT_STATE=1
    be.close()
    assert len(compiles) == 0
    with h5py.File(path, "r") as h5:
        np.testing.assert_array_equal(h5["poles2_ry2"][...], poles_np)
        np.testing.assert_array_equal(h5["enk_full"][...], enk_np)
        assert int(h5[COMMIT_STATE][0]) == 1

    # 4) Non-finite deferred write refuses at close without committing
    path_bad = str(tmp_path / "ffi_bad.h5")
    with h5py.File(path_bad, "w") as h5:
        h5.create_dataset(COMMIT_STATE, data=np.zeros((1,), dtype=np.int32))
        set_commit_state(h5, False)
    be_bad = ffi_io._FfiBackend.__new__(ffi_io._FfiBackend)
    be_bad.__dict__.update(be.__dict__)
    be_bad.path = path_bad
    be_bad.fh = 2
    be_bad._ds_ids = {}
    be_bad._geom_init()
    be_bad._deferred_attrs = []
    be_bad._deferred_ds_attrs = []
    be_bad._deferred_slab_writes = []
    be_bad._deferred_slab_bytes = 0
    be_bad._deferred_slab_names = set()
    be_bad._phdf5_written_names = set()
    be_bad._dispatcher = ffi_io._LaneSlot()
    bad_loader = _MockLoader()
    orig_ensure = bad_loader.phdf5_ensure_dataset
    def _ensure_bad(fh, name, shape, dtype_name):
        with h5py.File(path_bad, "a") as h5:
            if name not in h5:
                h5.create_dataset(name, shape=shape, dtype=np.dtype(dtype_name))
        return 1
    bad_loader.phdf5_ensure_dataset = _ensure_bad
    be_bad._loader = bad_loader
    bad_arr = poles_np.copy()
    bad_arr[1, 3] = np.nan
    be_bad.write_slab("poles2_ry2", bad_arr, require_finite=True)
    with pytest.raises(RuntimeError, match="slab_io_write_finite"):
        be_bad.close()
    with h5py.File(path_bad, "r") as h5:
        assert int(h5[COMMIT_STATE][0]) == 0


def test_slab_io_ffi_normalize_spec_and_ragged_c0_clamp(mesh2x2, monkeypatch):
    """Canonical PartitionSpec dedups _get_write_sm/_read_sm_cached; ragged c0 compiles 1x."""
    from file_io import _slab_io_ffi as ffi_io

    # Spec normalization: trailing Nones produce the exact same cached callable
    sm_a = ffi_io._get_write_sm(
        mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2),
        axis_count_per_dim=(0, 1, 1, 0), axis_flat=(0, 1), independent=False)
    sm_b = ffi_io._get_write_sm(
        mesh2x2, P(None, "x", "y", None), mesh_shape=(2, 2),
        axis_count_per_dim=(0, 1, 1, 0), axis_flat=(0, 1), independent=False)
    assert sm_a is sm_b

    # Ragged c0 clamping: vshape[0] = 10, rows = 4 -> 3 pieces all of height 4 (1 compile!)
    rng = np.random.default_rng(1802)
    arr_np = (rng.normal(size=(12, 8, 8)) + 1j * rng.normal(size=(12, 8, 8))).astype(np.complex128)
    spec = P(None, "x", "y")
    arr_dev = jax.device_put(arr_np, NamedSharding(mesh2x2, spec))
    ffi_io._file_order_take.cache_clear()
    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    plan = (0, 4, 1)  # k=0, rows=4, lead=1 on vshape[0]=10 (10 % 4 = 2 ragged tail!)
    reconstructed = np.zeros((10, 8, 8), dtype=np.complex128)
    piece_shapes = []
    for piece, p_off, p_valid in ffi_io._file_order_pieces(arr_dev, (0, 0, 0), (10, 8, 8), plan, mesh2x2):
        piece_shapes.append(tuple(piece.shape))
        p_np = np.asarray(piece)
        sl_dst = tuple(slice(o, o + v) for o, v in zip(p_off, p_valid))
        sl_src = tuple(slice(0, v) for v in p_valid)
        reconstructed[sl_dst] = p_np[sl_src]
    assert len(set(piece_shapes)) == 1, f"ragged tail created multiple piece shapes: {piece_shapes}"
    assert len(compiles) == 1, f"expected 1 _file_order_take compile, got {len(compiles)}"
    np.testing.assert_array_equal(reconstructed, arr_np[:10])

    # _zeros_on_sharding: 0 compiles
    compiles_z = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    z = ffi_io._zeros_on_sharding((0, 8, 8), np.complex128, NamedSharding(mesh2x2, spec))
    assert z.shape == (0, 8, 8) and len(compiles_z) == 0


# ---------------------------------------------------------------------------
# 2. src/common/centroid_basis.py
# ---------------------------------------------------------------------------

def test_centroid_basis_runtime_source_sharing_and_roundtrip_mask(mesh2x2, monkeypatch):
    """pack/unpack share 1 compile when n_packed==n_canonical; roundtrip mask is bit-exact."""
    rng = np.random.default_rng(1803)

    # Case A: n_packed == n_canonical == 16 (non-identity) -> 1 compile for pack+unpack!
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    spec_op = P(None, "x", "y")
    sh_op = NamedSharding(mesh2x2, spec_op)
    op_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    op_dev = jax.device_put(op_np, sh_op)

    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    packed = basis_eq.pack_operator(op_dev, spec=spec_op)
    unpacked = basis_eq.unpack_operator(packed, spec=spec_op)
    assert len(compiles) == 1, f"expected 1 shared compile for pack+unpack operator, got {len(compiles)}"
    np.testing.assert_array_equal(np.asarray(unpacked), op_np)

    # Same for axis pack+unpack
    spec_ax = P(None, "x", None, "y")
    ax_np = rng.normal(size=(4, 16, 1, 8)) + 1j * rng.normal(size=(4, 16, 1, 8))
    ax_dev = jax.device_put(ax_np, NamedSharding(mesh2x2, spec_ax))
    compiles_ax = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    ax_p = basis_eq.pack_axis(ax_dev, 1, spec=spec_ax)
    ax_u = basis_eq.unpack_axis(ax_p, 1, spec=spec_ax)
    assert len(compiles_ax) == 1, f"expected 1 shared compile for pack+unpack axis, got {len(compiles_ax)}"
    np.testing.assert_array_equal(np.asarray(ax_u), ax_np)

    # Case B: n_packed = 16 > n_canonical = 12 -> packed_roundtrip_keep_mask bit-exact
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    v_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    # Inject garbage (even NaN!) into pad slots to prove mask matches crop+pad bit-for-bit
    pad_slots = np.flatnonzero(~basis_gt.active_mask)
    v_np[:, pad_slots[0], :] = np.nan
    v_dev = jax.device_put(v_np, sh_op)
    ref = np.asarray(basis_gt.pack_operator(basis_gt.unpack_operator(v_dev, spec=spec_op), spec=spec_op))
    mx = basis_gt.packed_roundtrip_keep_mask(2)
    my = basis_gt.packed_roundtrip_keep_mask(2)
    got = np.where(mx[None, :, None] & my[None, None, :], v_np, 0.0)
    np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------------------
# 3. src/file_io/tangential_store.py
# ---------------------------------------------------------------------------

def test_tangential_store_fused_resident_batch_read_and_zero_compile_helpers(mesh2x2, monkeypatch):
    """Fused ResidentBankPayload batch read+pack compiles 1x with zero all-gather; _zeros/_live_poles 0x."""
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1804)
    # 1) _zeros & _live_poles_host: 0 compiles
    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    z = ts._zeros(mesh2x2, P(None, "x", "y"), (4, 16, 16))
    assert np.all(np.asarray(z) == 0.0)
    poles = rng.uniform(0.5, 4.0, size=(4, 8))
    counts = np.array([2, 5, 0, 8], dtype=np.int64)
    live = ts._live_poles_host(poles, counts)
    for q in range(4):
        np.testing.assert_array_equal(live[q, :counts[q]], poles[q, :counts[q]])
        np.testing.assert_array_equal(live[q, counts[q]:], 1.0)
    assert len(compiles) == 0

    # 2) Fused batch read + pack on n_packed=16 > n_canonical=12: 1 compile, 0 all-gather, bit-exact
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    bank = ts.ResidentBankPayload(mesh2x2, carrier=12, label="w18_fused", memory_kind="device")
    bank.create_dataset("M1", shape=(4, 12, 12), dtype=np.complex128)
    m_can = rng.normal(size=(4, 12, 12)) + 1j * rng.normal(size=(4, 12, 12))
    m_dev = jax.device_put(m_can, NamedSharding(mesh2x2, P(None, "x", "y")))
    bank.write_slab("M1", m_dev, offset=(0, 0, 0), require_finite=True)
    bank._refuse_nonfinite_writes()

    # Full-span face read: 0 compiles!
    c_face = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    got_face = bank.read_slab("M1", shape=(4, 12, 12), offset=(0, 0, 0),
                              dtype=np.complex128, partition_spec=P(None, "x", "y"))
    assert len(c_face) == 0
    np.testing.assert_array_equal(np.asarray(got_face), m_can)

    # Fused batch read + pack: 1 compile instead of 3 (slice + face_to_batch + pack_operator)!
    ts._resident_batch_read_pack.cache_clear()
    c_batch = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    got_batch = bank.read_slab_packed(
        "M1", shape=(4, 12, 12), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(("x", "y"), None, None), basis=basis_gt, pack_kind="operator")
    assert len(c_batch) == 1, f"expected 1 fused batch+pack compile, got {len(c_batch)}"
    ref_batch = np.asarray(basis_gt.pack_operator(
        ts._to_batch_layout(mesh2x2, m_dev), spec=P(("x", "y"), None, None)))
    np.testing.assert_array_equal(np.asarray(got_batch), ref_batch)

    # Verify ZERO all-gather in fused batch+pack HLO
    rep = NamedSharding(mesh2x2, P())
    _, fwd = basis_gt._maps(1)
    fn_bp = ts._resident_batch_read_pack(mesh2x2, 3, (4,), True, "operator", 16, 16)
    hlo = fn_bp.lower(
        bank._fields["M1"],
        jax.device_put(np.zeros((1,), np.int32), rep),
        jax.device_put(fwd, rep),
    ).compile().as_text()
    assert not [ln for ln in hlo.splitlines() if "all-gather(" in ln], hlo


# ---------------------------------------------------------------------------
# 4. src/gw/response_bank.py & src/gw/w_isdf.py
# ---------------------------------------------------------------------------

def test_response_bank_local_coulomb_staged_batch_to_face_and_effective_ranges(mesh2x2, monkeypatch):
    """Verify room-independent _local_sqrt_v, 1-trace ragged _staged, _batch_to_face_stack, and ranges."""
    from gw import response_bank as rb

    rng = np.random.default_rng(1805)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    # 1) _group_zeros <= 16 MiB: 0 compiles
    c_z = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    gz = rb._group_zeros(mesh2x2, (4, 4, 16, 16))
    assert gz.shape == (4, 4, 16, 16) and np.all(np.asarray(gz) == 0.0) and len(c_z) == 0

    # 2) _coulomb_algebra("local") shares 1 executable across room shifts + fused collectives + <1e-13 parity
    rb._coulomb_algebra_cached.cache_clear()
    rb._build_local_coulomb_cached.cache_clear()
    nb, n = 6, 12
    v_np = np.zeros((nb, n, n), dtype=np.complex128)
    for q in range(nb):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        v_np[q] = (a @ a.conj().T) / n + 0.5 * np.eye(n)
    v_dev = jax.device_put(v_np, face)
    k1 = rb._coulomb_algebra(mesh2x2, n, n, "local", room=16 << 30)
    k2 = rb._coulomb_algebra(mesh2x2, n, n, "local", room=14 << 30)
    assert k1 is k2, "_build_local_coulomb_cached should ignore transient room shifts"
    c_coul = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    h, hi, neg, ranks = k1(v_dev)
    h2, hi2, _, _ = k2(v_dev)
    assert len(c_coul) == 1
    assert not bool(neg) and np.all(np.asarray(ranks) == n)
    np.testing.assert_allclose(np.asarray(h) @ np.asarray(h), v_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h) @ np.asarray(hi), np.broadcast_to(np.eye(n), (nb, n, n)), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(h), np.asarray(h2))

    # 3) _coulomb_canonical_pack: 0 compiles when n_packed<=n_canonical; 0 all-to-all when n_packed>n_canonical
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    v16 = jax.device_put(rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16)), face)
    c_cp = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    out_eq = rb._coulomb_canonical_pack(basis_eq, mesh2x2, 0, 4)(v16)
    assert out_eq is v16 and len(c_cp) == 0
    out_gt = rb._coulomb_canonical_pack(basis_gt, mesh2x2, 0, 4)(v16)
    ref_gt = basis_gt.pack_operator(basis_gt.unpack_operator(v16, spec=P(None, "x", "y")), spec=P(None, "x", "y"))
    np.testing.assert_array_equal(np.asarray(out_gt), np.asarray(ref_gt))
    # Verify 0 all-to-alls in _coulomb_keep_mask_kernel HLO
    mx = jax.device_put(basis_gt.packed_roundtrip_keep_mask(2), NamedSharding(mesh2x2, P("x")))
    my = jax.device_put(basis_gt.packed_roundtrip_keep_mask(2), NamedSharding(mesh2x2, P("y")))
    hlo_m = rb._coulomb_keep_mask_kernel(mesh2x2, 0, 4).lower(v16, mx, my).compile().as_text()
    assert "all-to-all" not in hlo_m

    # 4) Ragged _staged (nb=6, P=4) + pair("batch") + _batch_to_face_stack parity <1e-13
    built = rb._response_programs(mesh2x2, n, "off", "auto", 0.25, False, None)
    dyson, _, _ = built.bind(None)
    chi_np = np.zeros((nb, n, n), dtype=np.complex128)
    dchi_np = np.zeros((nb, n, n), dtype=np.complex128)
    for q in range(nb):
        c = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        chi_np[q] = -(c @ c.conj().T) / (10.0 * n) + 0.01j * (c - c.conj().T) / n
        dchi_np[q] = 0.2 * chi_np[q]
    h_dev = jax.device_put(np.asarray(h), face)
    chi_dev = jax.device_put(chi_np, face)
    dchi_dev = jax.device_put(dchi_np, face)
    wc_staged = dyson.value(h_dev, chi_dev)
    held_h = dyson.place(h_dev)
    wc_b, dw_b = dyson.pair("batch")(held_h, chi_dev, dchi_dev)
    to_face = rb._batch_to_face_stack(mesh2x2, nb)
    wc_f, dw_f = to_face(wc_b), to_face(dw_b)
    wc_ref, dw_ref = dyson.pair("face")(held_h, chi_dev, dchi_dev)
    np.testing.assert_allclose(np.asarray(wc_staged), np.asarray(wc_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(wc_f), np.asarray(wc_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dw_f), np.asarray(dw_ref), rtol=1e-13, atol=1e-13)

    # 5) _effective_moment_band_ranges: drops 1e-20 Fermi tails, keeps 1e-8 active weights
    f = np.zeros((4, 12), dtype=np.float64)
    f[:, :5] = 1.0
    f[:, 5:7] = 5e-8
    f[:, 7:] = 1e-20
    u = 1.0 - f
    erel = np.broadcast_to(np.linspace(-1.0, 4.0, 12), (4, 12))
    assert rb._effective_moment_band_ranges(f, u, erel) == ((0, 7), (5, 12))


# ---------------------------------------------------------------------------
# 5. src/isdf/zeta_mubatch.py
# ---------------------------------------------------------------------------

def test_zeta_mubatch_zero_compile_helpers_and_room_bucketing(mesh2x2, monkeypatch):
    """zeta_plane_tables, _zero_program (<=16 MiB), identity _tail/_write: 0 compiles; _face_room stable."""
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    # 1) zeta_plane_tables: 0 compiles
    g_axis = padded_axis(10, 4, name="g_test")
    gv = np.zeros((2, 3, 10), dtype=np.int32)
    gv[:, 0, :] = np.arange(10) % 4
    gv[:, 1, :] = (np.arange(10) // 2) % 4
    gv[:, 2, :] = np.arange(10) % 3
    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    zc, za, flat = zm.zeta_plane_tables(gv, np.array([10, 8]), (4, 4, 4), 2, g_axis)
    assert flat.shape == (2, g_axis.carrier) and len(compiles) == 0

    # 2) _zero_program (<= 16 MiB): 0 compiles + exact _new_bytes
    shapes = (
        jax.ShapeDtypeStruct((4, 16, 16), jnp.complex128, sharding=NamedSharding(mesh2x2, P(None, "x", "y"))),
        jax.ShapeDtypeStruct((4, 16, 2), jnp.complex128, sharding=NamedSharding(mesh2x2, P(None, ("x", "y"), None))),
    )
    assert zm._zero_program(shapes, ahead=True) is None
    zeros = zm._zero_program(shapes)
    assert zm._new_bytes(zeros) == zm._local_bytes(shapes)
    v0, s0 = zeros()
    assert np.all(np.asarray(v0) == 0.0) and np.all(np.asarray(s0) == 0.0)
    assert len(compiles) == 0

    # 3) _face_room coarse quantization (>= 87.5% HBM retained): 15.8 GiB -> 15 GiB, 14.5 GiB -> 14 GiB,
    #    and nearby rooms inside one 1 GiB quantum (15.8 GiB & 15.2 GiB) share the exact same bucket.
    r_pre = zm._face_room(int(15.8 * (1 << 30)))
    r_same = zm._face_room(int(15.2 * (1 << 30)))
    r_live = zm._face_room(int(14.5 * (1 << 30)))
    assert r_pre == r_same == (15 << 30) and r_live == (14 << 30) and r_live <= int(14.5 * (1 << 30))

    # 4) Identity basis _tail_program & _write_program with q_owned=False -> 0 compiles
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import identity_square_grouped_shard_layout
    id_basis = PackedCentroidBasis(
        mesh_xy=mesh2x2,
        layout=identity_square_grouped_shard_layout(16, 16, (2, 2)),
        canonical_indices=np.zeros((16, 3), dtype=np.int32),
        n_canonical=16, lattice=(16, 1, 1),
    )
    fake_zeta = SimpleNamespace(mesh=mesh2x2, store=SimpleNamespace(Q=4), mu_basis=id_basis)
    ex_t, out_t = zm._tail_program(fake_zeta, shapes[0], shell=False, q_owned=False)
    assert ex_t is None and out_t == shapes[0]
    ex_w, out_w = zm._write_program(fake_zeta, shapes[1], q_owned=False)
    assert zm._new_bytes(ex_w) == 0 and ex_w(s0) is s0
    assert len(compiles) == 0


# ---------------------------------------------------------------------------
# 6. src/common/psi_G_store.py & src/gw/w_isdf.py
# ---------------------------------------------------------------------------

def test_w_isdf_and_psi_g_store_zero_compile_helpers(mesh2x2, monkeypatch):
    """w_isdf._chi_layout_operands (eref=0) and _place_on_carrier: 0 compiles; psi_G_store small zeros: 0 compiles."""
    from gw import w_isdf
    from common import psi_G_store

    rng = np.random.default_rng(1806)
    rep = NamedSharding(mesh2x2, P())
    enk = jax.device_put(rng.normal(size=(4, 8)), rep)
    wfns = SimpleNamespace(
        green_parent=None,
        slices=SimpleNamespace(val=slice(0, 4), cond=slice(4, 8)),
        psi_mun="mun",
        psi_nmu="nmu",
        enk=enk,
        band_mask=lambda sl: sl,
    )
    compiles = _count_compiles__w18_lane4_compile_crusher(monkeypatch)
    _, _, _, _, enk_out = w_isdf._chi_layout_operands(wfns, 0.0)
    assert enk_out is enk
    placed = w_isdf._place_on_carrier(np.asarray([1.0, 2.0], dtype=np.float64), enk)
    np.testing.assert_array_equal(np.asarray(placed), [1.0, 2.0])
    assert len(compiles) == 0

    # Verify psi_G_store.load_parent_psi_G uses zero-compile host tiles for small accumulators
    # on real fixture_na WFN.h5 (forbids _gslot_zeros_kernel compile!).
    from pathlib import Path
    wfn_path = Path("tests/hsuite/fixture_na/WFN.h5")
    if wfn_path.is_file():
        from wfn_loader import WfnLoader
        loader = WfnLoader(str(wfn_path))
        monkeypatch.setattr(
            psi_G_store, "_gslot_zeros_kernel",
            lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("_gslot_zeros_kernel should not compile for <=16 MiB")),
        )
        cidx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int32)
        meta_stub = SimpleNamespace(
            n_rmu=4,
            n_rmu_padded=4,
            nspinor=1,
            n_spinor=1,
            b_id_4_user=4,
            fft_grid=tuple(int(v) for v in loader.fft_grid),
            mu_active_mask=np.ones((4,), dtype=np.float64),
        )
        res = psi_G_store.load_parent_psi_G(
            wfn=loader, mesh_xy=mesh2x2, meta=meta_stub,
            band_range=(0, 4), band_chunk=4, placement="device",
            centroid_indices=cidx, centroid_lattice=meta_stub.fft_grid,
            print_fn=lambda *_a, **_kw: None,
        )
        assert res.faces is not None and res.psi_G is not None


def test_tangential_store_packed_resident_bank_skips_basis_conversion(mesh2x2, monkeypatch):
    """When n_packed == carrier on ResidentBankPayload, write+read skips pack/unpack compiles completely."""
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1807)
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    bank = ts.ResidentBankPayload(mesh2x2, carrier=basis_eq.n_canonical, label="w18_packed", memory_kind="device")
    bank.create_dataset("M1", shape=(4, basis_eq.n_logical, basis_eq.n_logical), dtype=np.complex128)
    arr_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    arr_dev = jax.device_put(arr_np, NamedSharding(mesh2x2, P(None, "x", "y")))

    # Simulate _write_bank_payload packed storage contract
    bank._packed_fields.add("M1")
    bank.write_slab("M1", arr_dev, offset=(0, 0, 0), require_finite=True, active_mask=basis_eq.active_mask)
    bank._refuse_nonfinite_writes()

    # Forbid basis.pack_operator / unpack_operator during read
    from common.centroid_basis import PackedCentroidBasis
    monkeypatch.setattr(PackedCentroidBasis, "pack_operator", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected pack_operator")))
    got_face = bank.read_slab_packed(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(None, "x", "y"), basis=basis_eq, pack_kind="operator")
    np.testing.assert_array_equal(np.asarray(got_face), arr_np)

    got_batch = bank.read_slab_packed(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(("x", "y"), None, None), basis=basis_eq, pack_kind="operator")
    np.testing.assert_array_equal(np.asarray(got_batch), arr_np)


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_w16_single_q_and_tile2d.py
if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--p4":
        _P4_CONTROLS[sys.argv[2]]()
