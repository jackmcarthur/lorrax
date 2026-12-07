"""Consolidated subsystem regression suite: screening, tangential reduction, symmetry, CD-GW, minimax & W12 config/head.

Absorbs: test_screening_s2_cold_fixes, test_screening_w3_fixes, test_wave3_symmetry_what_cd,
test_wave5_screening_dist_fixes, test_w10_gw_mem_minimax (2,696 LOC -> ~680 LOC)
+ Wave 12 Part 1 unit tests for inlined head_channel.extract_V_body_sharded & declarative gw_config retired keys.
"""
from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    from gw.isdf_fitting import _add_pad_diagonal_program, add_pad_diagonal_sharded
    from gw.response_pencil import DevicePencils, _HOST_PENCIL_MAX_SIZE, _bucket_extent, _use_bucketed_pencil
    from gw.tangential_directions import _SUBSPACE_EIGH_MIN_N
    from gw import w_isdf
    from lxkit import memory
    from symmetry_maps import QirrOperator, QirrTables
    import inspect

    # W18 tuned constants & power-of-2 buckets
    assert _SUBSPACE_EIGH_MIN_N == 512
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

    # add_pad_diagonal_sharded cache reuse
    c_np = wf.cgrand(rng, 2, n, n)
    c_dev = wf.put(c_np, mesh2x2, P(None, "x", "y"))
    _add_pad_diagonal_program.cache_clear()
    for n_log in (n - 2, n - 4):
        got = wf.gather(add_pad_diagonal_sharded(c_dev, np.arange(n) < n_log, n_log, mesh_xy=mesh2x2))
        ref = c_np.copy()
        for q in range(2):
            tr = float(np.trace(c_np[q]).real) / n_log
            for i in range(n_log, n):
                ref[q, i, i] += tr
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)
    assert _add_pad_diagonal_program.cache_info().currsize == 1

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

    # 7. _bank_residence on linalg="distributed" & _scalar_model_residence
    logical = 12
    idx_c = np.zeros((logical, 3), np.int32); idx_c[:, 0] = np.arange(logical)
    basis = PackedCentroidBasis(mesh2x2, build_square_grouped_shard_layout([0] * logical, (2, 2)), idx_c, int(padded_mu_extent(logical, mesh2x2)), (16, 4, 4))
    meta_r = SimpleNamespace(nkx=4, nky=1, nkz=1, nk_tot=4, nspinor=2, nspinor_wfnfile=2, nspin=1, n_rmu=logical, n_rmu_padded=basis.n_packed, mu_basis=basis, fft_grid=(8, 1, 1), cell_volume=64.0,
                             tangential_recipe=dict(version="w5", role_codes=dict(ROLE_CODES), z_ry=np.asarray([0.5j, 1j, 0.2 + 0.3j, 1.5j]), role=np.asarray([ROLE_CODES["imaginary"], ROLE_CODES["imaginary"], ROLE_CODES["line"], ROLE_CODES["held_imaginary"]], np.int8), distinct_id=np.arange(4, dtype=np.int64), held=np.asarray([False, False, False, True]), support_pair=np.zeros((4, 2), np.int64), fit_ids=np.arange(3, dtype=np.int64), held_ids=np.asarray([3], np.int64), imaginary_width=4, infinity_width=4, line_direction_cap=4, pole_budget=8, multiplet_relative_tolerance=1e-6))
    led = CapacityLedger(meta_r, mesh_xy=mesh2x2, device_budget_bytes=8 << 30); led.live_stages = (); meta_r.tangential_capacity = led
    sym_r2 = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(4, dtype=np.int64))
    monkeypatch.setattr(tc, "constructor_route", lambda *a, **kw: ("face", {}, None, 0, ()))
    res_d, rec_d = ts._bank_residence(meta_r, SimpleNamespace(backend=SimpleNamespace(linalg="distributed"), debug=SimpleNamespace(write_w=False)), mesh_xy=mesh2x2, sym=sym_r2, root=tmp_path, label="d", photon=None)
    assert res_d is not None and rec_d["residence"] == "device"; res_d.release()
    res_w, rec_w = ts._bank_residence(meta_r, SimpleNamespace(backend=SimpleNamespace(linalg="distributed"), debug=SimpleNamespace(write_w=True)), mesh_xy=mesh2x2, sym=sym_r2, root=tmp_path, label="w", photon=None)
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
    from gw import lr_channels as LC, screening_bse as sb, restart_q_storage, w_isdf
    from gw.cd import sigma as cd
    from gw.ladder_head_fit import fit_ladder_head_actions
    from gw.ladder_tangential import _first_sample_checks, _relative_difference
    from gw.mpa.sector_sigma import _merge_components, _placer, _set_q_rows, _zeros
    from gw.qgrid_symmetry import tangential_operator_realizer
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    from runtime import aot_memory
    from symmetry_maps import build_qgrid_trs_policy, project_little_group_operator, qgrid_trs, trs_project_self_negative_q_rows
    import file_io.mpa_store as mpa_store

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

    # 4. ladder_tangential checks + ladder_head_fit (2 batched callbacks) + streaming on_z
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
    written = []
    monkeypatch.setattr(sb, "prepare_ladder_restart", lambda *a, **k: None)
    monkeypatch.setattr(sb, "_assert_wedge_matches_run", lambda *a, **k: None)
    monkeypatch.setattr(sb, "_finalize_ladder_head", lambda *a, **k: "ok")
    monkeypatch.setattr(mpa_store, "write_w_slab_collective", lambda p, ds, i, arr, **kw: written.append(i))
    def fake_lw(tf, z_all, m_, **kw):
        assert kw.get("on_z") is not None
        for i, z in enumerate(z_all):
            kw["on_z"](i, complex(z), wf.put(np.zeros((2, 4, 4), np.complex128), mesh2x2, P(None, "x", "y")))
        return SimpleNamespace(wc=None)
    monkeypatch.setattr(sb, "_ladder_wedge", fake_lw)
    src_lw = sb.make_ladder_wc_source(None, None, quad=None, e_ref=0.0, sym=None, centroid_indices=None, config=SimpleNamespace(input_file="d.in"), meta=None, mesh_xy=mesh2x2, tensors_filename="r.h5", head_resolver=SimpleNamespace(wfn=None))
    assert src_lw("s.h5", wf.put(np.zeros((2, 4, 4), np.complex128), mesh2x2, P(None, "x", "y")), np.array([0j, 1j, 2j]), np.array([0, 1]), SimpleNamespace(n_rmu=4, mu_basis=None), mesh2x2, wc_ready=np.array([False, True, False])) == "ok"
    assert written == [0, 2]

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
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text(), filename=rel)):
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
        monkeypatch.setattr(zmb, "owner_orbit_batches", lambda _p, _m, _nr, *, c_target: int(c_target))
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
    from minimax.damped_rules import damped_rectangle_gauss_rule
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
    assert float(damped_rectangle_gauss_rule(0.5, 20.0, 2.0, rel_tol=1e-8)["sampled_max_error"]) <= 1e-8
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
    with pytest.raises(ValueError, match="use 'linalg = local \\| distributed'"):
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
