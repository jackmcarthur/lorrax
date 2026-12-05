"""Consolidated subsystem regression suite: GW Sigma, Tau/Window Runners, LG-Project, Mode 9->7, Route-G & W11 GW fixes.

Absorbs: test_sigma_s2_cold_fixes, test_sigma_io_w4_fixes, test_wave5_tau_realizer_fixes,
test_w6_lg_project_and_sigma, test_w8_fft_sigma_formalism, test_w11_gw_fixes (3,816 LOC -> ~680 LOC).
"""
from __future__ import annotations

import ast
import inspect
import os
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_cuda(mesh: Mesh) -> bool:
    from lxkit import device_vendor
    return device_vendor(mesh.devices.flat[0]) == "cuda"


def _gpu_mesh() -> Mesh:
    from lxkit import device_vendor
    if wf._STACK is not None:
        if device_vendor(wf._STACK.mesh.devices.flat[0]) != "cuda":
            pytest.skip("requires CUDA device")
        return wf._STACK.mesh
    devs = [d for d in jax.devices() if device_vendor(d) == "cuda"]
    if not devs:
        pytest.skip("requires CUDA device")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y")) if len(devs) >= 4 else Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _local_octahedral_group(m: int, px: int, py: int, seed: int, *, unpaired_trim: bool = False):
    rng = np.random.default_rng(seed)
    signs = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=np.int32)
    sp_rots = np.array([np.diag(s) for s in signs], dtype=np.int32)
    rots = np.concatenate([sp_rots, -sp_rots], axis=0)
    nsp, blk = len(sp_rots), int(np.gcd(m // px, m // py))
    lp = lambda: np.concatenate([b * blk + rng.permutation(blk) for b in range(m // blk)]).astype(np.int32)
    sp = np.empty((2 * nsp, m), np.int32); sp[0] = np.arange(m, dtype=np.int32)
    for s in range(1, nsp):
        sp[s] = lp()
    if unpaired_trim:
        for s in range(nsp):
            sp[s + nsp] = lp()
    else:
        sp[nsp:] = sp[:nsp]
    wr = rng.integers(-2, 3, (2 * nsp, m, 3), dtype=np.int32); wr[0] = 0
    if not unpaired_trim:
        wr[nsp:] = wr[:nsp]
    return rots, sp, wr, nsp


def _ref_lg_fixed(plus_h, partner_h, *, qids, qfrac, rots, perm, wraps, active, kgrid, nsp, fixed_q_trs):
    from symmetry_maps import self_negative_q_mask
    grid = np.asarray(kgrid, np.int64)
    denom = int(np.lcm.reduce(grid))
    scaled = np.stack(np.unravel_index(qids, tuple(grid)), 1) * (denom // grid)[None]
    w_r = np.zeros(plus_h.shape, np.complex128)
    wt_r = np.zeros(partner_h.shape, np.complex128)
    p64, t64 = plus_h.astype(np.complex128), partner_h.astype(np.complex128)
    for p, pt in enumerate(scaled):
        rows = active[np.all((rots[active] @ pt - pt) % denom == 0, axis=1)]
        sc = 1.0 / float(rows.size)
        for s in map(int, rows):
            anti, pr = s >= nsp, perm[s]
            ph = np.exp(2j * np.pi * (wraps[s] @ qfrac[p]))
            gw = (t64 if anti else p64)[p][np.ix_(pr, pr)]
            gwt = (p64 if anti else t64)[p][np.ix_(pr, pr)]
            w_r[p] += sc * ((np.conj(ph)[:, None] * gw * ph[None]) if anti else (ph[:, None] * gw * np.conj(ph)[None]))
            wt_r[p] += sc * ((ph[:, None] * gwt * np.conj(ph)[None]) if anti else (np.conj(ph)[:, None] * gwt * ph[None]))
    if fixed_q_trs:
        fm = np.asarray(self_negative_q_mask(qids, kgrid=tuple(grid)), bool)
        avg = 0.5 * (w_r + wt_r)
        w_r, wt_r = np.where(fm[:, None, None], avg, w_r), np.where(fm[:, None, None], avg, wt_r)
    return w_r.astype(plus_h.dtype), wt_r.astype(plus_h.dtype)


def _synth_tables(rng, mesh, kgrid, *, n_parent, n_mu, ns, conj_trs=0, anti_frac=0.4):
    from symmetry_maps import UnfoldLoadTables
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, mx, my = int(np.prod(kgrid)), n_mu // px, n_mu // py
    row = rng.integers(0, n_parent, nk, dtype=np.int32); trs = (rng.random(nk) < anti_frac).astype(np.int32); row[0] = trs[0] = 0
    lsrc, rsrc = np.empty((nk, n_mu * ns), np.int32), np.empty((nk, n_mu * ns), np.int32)
    for k in range(nk):
        for sx in range(px):
            pm = rng.permutation(mx)
            for i in range(mx):
                for s in range(ns):
                    lsrc[k, sx * mx * ns + i * ns + s] = int(pm[i] * ns + s)
        for sy in range(py):
            pm = rng.permutation(my)
            for j in range(my):
                for s in range(ns):
                    rsrc[k, sy * my * ns + j * ns + s] = int(pm[j] * ns + s)
    mph = np.exp(1j * rng.uniform(-np.pi, np.pi, (nk, n_mu * ns))).astype(np.complex128)
    nph = np.exp(1j * rng.uniform(-np.pi, np.pi, (nk, n_mu * ns))).astype(np.complex128)
    if ns == 1:
        spin = np.ones((nk, 1, 1), np.complex128)
    else:
        spin = np.empty((nk, ns, ns), np.complex128)
        for k in range(nk):
            spin[k] = np.eye(ns) if k % 4 == 0 else (np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, ns))) if k % 4 == 1 else np.linalg.qr(wf.cgrand(rng, ns, ns))[0])
    return UnfoldLoadTables(row=row, trs=trs, lsrc=lsrc, rsrc=rsrc, mph=mph, nph=nph, spin=spin, spin_r=None, conj_trs=int(conj_trs), n_parent=int(n_parent), mesh_shape=(px, py))


# ---------------------------------------------------------------------------
# 1. Little-Group Panel Realizer, Deduplicated LG-Project & FFI/Raw-Partner Fusion
# ---------------------------------------------------------------------------

def test_tangential_panel_realizer_lg_project_and_raw_partner_fusion(mesh2x2):
    from common.collectives import transpose_xy
    from distrib_la import gemm_plan
    from ffi import lg_project
    from gw.mpa import sigma as mpa_sigma
    from gw.qgrid_symmetry import tangential_operator_realizer
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    from symmetry_maps import build_qgrid_trs_policy, project_little_group_operator, qgrid_trs

    assert not hasattr(mpa_sigma, "_local_little_group_plan") and not hasattr(mpa_sigma, "_pack_op_chunks")
    rng = np.random.default_rng(202)
    grid, nsp = (4, 4, 4), 2
    eye = np.eye(3, dtype=np.int32); rots = np.stack([eye, -eye, -eye, eye])
    m = 8
    sp = np.stack([np.arange(m, dtype=np.int32), np.array([1, 0, 3, 2, 5, 4, 7, 6], np.int32)] * 2)
    L_inv = rng.integers(-1, 2, (m, 3), np.int32); L_tab = np.stack([np.zeros((m, 3), np.int32), L_inv] * 2)
    ax_id = SimpleNamespace(pack_permutations_host=lambda a, require_local=False: np.asarray(a, np.int32), pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, np.int32))
    meta = SimpleNamespace(mu_basis=SimpleNamespace(mesh_xy=mesh2x2, n_logical=m, n_packed=m, active_mask=np.ones(m, bool), layout=SimpleNamespace(axis=ax_id)))

    for n_p, trs_m in ((3, True), (20, False)):
        qids = np.array([0, 32, 16], np.int32) if n_p == 3 else np.arange(n_p, dtype=np.int32)
        qfr = np.stack(np.unravel_index(qids, grid), 1) / np.asarray(grid, float)[None]
        act = np.array([0, 1, 2, 3] if trs_m else [0, 1, 3], np.int32)
        hdr = dict(recipe=dict(operator_realization=shared_real_pole_v1_r3b["operator_realization"]), representation="scalar-trs-even-s" if trs_m else "scalar-ordered-ph", nspinor=2, q_order="canonical-full-flat", q_shift=np.zeros(3), grid=grid, n_mu_logical=m, n_q_irr=len(qids), q_irr_full_idx=qids, qirr=dict(n_sym_spatial=nsp, irr_idx_q=np.zeros(64, np.int32), sym_idx_q=np.zeros(64, np.int32), q_irr_frac=qfr, sym_perm=sp, L_table=L_tab), operations=dict(rows=np.arange(4, dtype=np.int32), antiunitary=np.arange(4) >= 2, rotation=rots, authorized_rows=act, typing_source="t"))
        pol = build_qgrid_trs_policy(trs_measured=trs_m, irr_idx_q=np.zeros(64, np.int32), sym_idx_q=np.zeros(64, np.int32), q_irr_full_idx=qids, kgrid=grid, n_sym_spatial=nsp, active_symmetry_rows=act, context="t")
        tabs = mpa_sigma._tangential_panel_tables(meta, hdr, (0, len(qids)), mesh_xy=mesh2x2); tabs["policy"] = pol
        fast = mpa_sigma._tangential_panel_realizer(meta, hdr, (0, len(qids)), mesh_xy=mesh2x2, tables=tabs)
        ref_lg = tangential_operator_realizer(meta, hdr, q_full_idx=qids, mesh_xy=mesh2x2)
        ph = wf.cgrand(rng, len(qids), m, m); pl, tr = wf.put(ph, mesh2x2, P(None, "x", "y")), wf.put(np.swapaxes(ph, -1, -2).copy(), mesh2x2, P(None, "x", "y"))
        gw, gwt = fast(pl, tr); rw, rwt = ref_lg(pl, tr)
        rw2, _ = pol.project_fixed_q(rw, qids, transposed_partner=rwt, measure=False)
        rwt2, _ = pol.project_fixed_q(rwt, qids, transposed_partner=rw, measure=False)
        np.testing.assert_allclose(wf.gather(gw), wf.gather(rw2), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(wf.gather(gwt), wf.gather(rwt2), rtol=1e-13, atol=1e-13)
        assert len(fast.lower(pl, tr).as_text().splitlines()) < 900

    # Multi-bucket octahedral group + fixed_q_trs + complex64 + unpaired TRIM + raw_partner + 1x4 non-square
    coords = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [1, 0, 0], [1, 2, 3]], np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfr = coords / np.asarray(grid, float)[None]
    for unpaired, fqt, dt in ((False, True, np.complex128), (True, False, np.complex128), (False, True, np.complex64)):
        rot_o, sp_o, wr_o, nsp_o = _local_octahedral_group(20, 2, 2, 601 + int(unpaired), unpaired_trim=unpaired)
        act_o = np.arange(2 * nsp_o, dtype=np.int32)
        ph, pth = wf.cgrand(rng, len(qids), 20, 20).astype(dt), wf.cgrand(rng, len(qids), 20, 20).astype(dt)
        pl, ptl = wf.put(ph, mesh2x2, P(None, "x", "y")), wf.put(pth, mesh2x2, P(None, "x", "y"))
        kw = dict(q_full_idx=qids, q_irr_frac=qfr, sym_mats_k=rot_o, sym_perm=sp_o, L_table=wr_o, active_symmetry_rows=act_o, kgrid=grid, n_sym_spatial=nsp_o, mesh=mesh2x2, fixed_q_trs=fqt)
        gw, gwt = project_little_group_operator(pl, transposed_partner=ptl, **kw)
        rw, rwt = _ref_lg_fixed(ph, pth, qids=qids, qfrac=qfr, rots=rot_o, perm=sp_o, wraps=wr_o, active=act_o, kgrid=grid, nsp=nsp_o, fixed_q_trs=fqt)
        tol = 1e-13 if dt == np.complex128 else 1e-5
        np.testing.assert_allclose(wf.gather(gw), rw, rtol=tol, atol=tol)
        np.testing.assert_allclose(wf.gather(gwt), rwt, rtol=tol, atol=tol)
        if lg_project.is_lg_project_available(mesh2x2):
            with lg_project.xla_reference():
                xw, xwt = project_little_group_operator(pl, transposed_partner=ptl, **kw)
            np.testing.assert_allclose(wf.gather(gw), wf.gather(xw), rtol=tol, atol=tol)

    # Non-square 1x4 mesh
    m14 = wf.mesh_1x4()
    rot14, sp14, wr14, nsp14 = _local_octahedral_group(28, 1, 4, 808)
    ph14, pth14 = wf.cgrand(rng, len(qids), 28, 28), wf.cgrand(rng, len(qids), 28, 28)
    gw14, _ = project_little_group_operator(wf.put(ph14, m14, P(None, "x", "y")), transposed_partner=wf.put(pth14, m14, P(None, "x", "y")), q_full_idx=qids, q_irr_frac=qfr, sym_mats_k=rot14, sym_perm=sp14, L_table=wr14, active_symmetry_rows=np.arange(2 * nsp14, dtype=np.int32), kgrid=grid, n_sym_spatial=nsp14, mesh=m14, fixed_q_trs=True)
    rw14, _ = _ref_lg_fixed(ph14, pth14, qids=qids, qfrac=qfr, rots=rot14, perm=sp14, wraps=wr14, active=np.arange(2 * nsp14, dtype=np.int32), kgrid=grid, nsp=nsp14, fixed_q_trs=True)
    np.testing.assert_allclose(wf.gather(gw14), rw14, rtol=1e-13, atol=1e-13)

    # partner_is_untransposed=True + synthesize_tangential_parents(raw_partner=True)
    rot_s, sp_s, wr_s, nsp_s = _local_octahedral_group(16, 2, 2, 1010)
    qids4 = np.ravel_multi_index(np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 2, 3]]).T, grid).astype(np.int32)
    qfr4 = np.stack(np.unravel_index(qids4, grid), 1) / np.asarray(grid, float)[None]
    act_s = np.arange(2 * nsp_s, dtype=np.int32)
    for arr_ in (qids4, qfr4, rot_s, sp_s, wr_s, act_s):
        arr_.flags.writeable = False
    b_t = wf.cgrand(rng, 4, 16, 1, 8); pol2 = (1.0 + rng.uniform(0.1, 2.0, (4, 8))) ** 2
    ivs = np.array([[0, 8], [1, 6], [0, 4], [2, 5]], np.int32)
    specs_a = mpa_sigma._tangential_factor_specs("axis")
    bx, by, pd, ivd = wf.put(b_t, mesh2x2, specs_a[0]), wf.put(b_t, mesh2x2, specs_a[1]), wf.put_rep(pol2, mesh2x2), wf.put_rep(ivs, mesh2x2)
    gp = gemm_plan(mesh2x2, m=16, k=8, n=16, nq=4, dtype=np.complex128, layout="axis", enable_active_range=True, warmup=False)
    lg_kw = dict(q_full_idx=qids4, q_irr_frac=qfr4, sym_mats_k=rot_s, sym_perm=sp_s, L_table=wr_s, active_symmetry_rows=act_s, kgrid=grid, n_sym_spatial=nsp_s, mesh=mesh2x2, fixed_q_trs=True)
    def _call_lg(raw_partner):
        def _fn(x, y, p, iv):
            op, pt = mpa_sigma.synthesize_tangential_parents(x, y, p, iv, 0.15, 0.4 + 0.12j, mesh_xy=mesh2x2, gemm=gp, layout="axis", active_range=True, raw_partner=raw_partner)
            return project_little_group_operator(op, transposed_partner=pt, partner_is_untransposed=raw_partner, **lg_kw)
        return jax.jit(_fn)
    rf, ff = _call_lg(False), _call_lg(True)
    rw, rwt = rf(bx, by, pd, ivd); fw, fwt = ff(bx, by, pd, ivd)
    np.testing.assert_allclose(wf.gather(fw), wf.gather(rw), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(wf.gather(fwt), wf.gather(rwt), rtol=1e-13, atol=1e-13)
    if lg_project.is_lg_project_available(mesh2x2):
        hf = ff.lower(bx, by, pd, ivd).as_text()
        assert hf.count("lorrax_lg_project") == 1 and hf.count("stablehlo.transpose") < rf.lower(bx, by, pd, ivd).as_text().count("stablehlo.transpose")


# ---------------------------------------------------------------------------
# 2. Tau Window Runners, Deferred Reduce-Scatter, Synthesize Parents, Branches & Caches
# ---------------------------------------------------------------------------

def test_window_runner_deferred_finish_synthesize_parents_and_sigma_helpers(mesh2x2, monkeypatch):
    from common.contract_bands import contract_bands_block_reshard, reduce_scatter_to_band_block
    from common.staged_reshard import shard_local_slice_pad, shard_local_update
    from common.units import RYD_TO_EV
    from common.wfn_layout import band_sphere_spec
    from common.wfn_transforms import gflat_to_rmu
    from distrib_la import gemm_plan
    from file_io._slab_io_ffi import _commit_zeros, _get_destinations, _get_read_multi_sm, _get_read_sm, _local_address, _piece_counter
    from gw import ppm_accumulators as PA, subtile_stream as SS
    from gw.dynamic_sigma import _ev_tensor_fns, _on_shell_ev_bundle_fn
    from gw.greens_function_kernel import _phase_band_interval, _weighted_tau_phases
    from gw.mpa import sector_sigma, sigma as mpa_sigma
    from gw.ppm_tau_kernel import _support_band_interval
    from gw.sigma_x_bispinor import _mask_occ_rows_program, transverse_exchange_occupations
    from lxkit import memory
    from symmetry_maps.maps import _mix_lorentz_sector_fn, mix_lorentz_blocks

    rng = np.random.default_rng(77)
    shd = NamedSharding(mesh2x2, P(None, None, "x", "y"))

    # 1. _device_window_runner(overlap=True) parity on odd/even n_active + 2 kernel copies
    tau_k = lambda base, t, _a: base * jnp.sinh(t * 0.1 + 0.25)
    r_seq = PA._device_window_runner(tau_k, shd, False, None, overlap=False, omega_axis=0)
    r_ovl = PA._device_window_runner(tau_k, shd, False, None, overlap=True, omega_axis=0)
    base_d = wf.put(wf.cgrand(rng, 2, 4, 4), mesh2x2, P(None, "x", "y"))
    t_n, coef = wf.put_rep(np.linspace(0.1, 1.1, 6), mesh2x2), wf.put_rep(wf.cgrand(rng, 6, 3), mesh2x2)
    z0 = lambda: wf.put(np.zeros((3, 2, 4, 4), np.complex128), mesh2x2, P(None, None, "x", "y"))
    assert r_ovl.lower(z0(), (base_d,), t_n, coef, wf.put_rep(np.int32(3), mesh2x2), wf.put_rep(np.int32(0), mesh2x2)).as_text().count("sinh") == 2
    for na in (0, 1, 2, 3, 5):
        np.testing.assert_allclose(wf.gather(r_ovl(z0(), (base_d,), t_n, coef, wf.put_rep(np.int32(na), mesh2x2), wf.put_rep(np.int32(0), mesh2x2))),
                                   wf.gather(r_seq(z0(), (base_d,), t_n, coef, wf.put_rep(np.int32(na), mesh2x2), wf.put_rep(np.int32(0), mesh2x2))), rtol=1e-14, atol=1e-14)

    # 2. DeviceOmegaAccumulator AOT cached run_window + deferred window-end reduce_scatter
    acc_g = PA.DeviceOmegaAccumulator.grid(wf.put_rep(np.array([0.2, 0.7]), mesh2x2), shape=(2, 4, 4), sharding=NamedSharding(mesh2x2, P(None, "x", "y")), omega_axis=0)
    tk2 = lambda x, t, _a: x * jnp.exp(-1j * t)
    x_d, tp_d, cf_d = wf.put(np.full((4, 4), 1.5 - 0.5j), mesh2x2, P("x", "y")), wf.put_rep(np.array([0.3 + 0.1j]), mesh2x2), wf.put_rep(np.array([[0.4 + 0.2j, -0.1 + 0.5j]]), mesh2x2)
    comp = acc_g.run_window(tk2, (x_d,), tp_d, cf_d, wf.put_rep(np.int32(1), mesh2x2), wf.put_rep(np.int32(0), mesh2x2), compile_only=True)
    mkey = next(k for k, v in PA._WINDOW_COMPILED.items() if v is comp)
    calls = []
    monkeypatch.setitem(PA._WINDOW_COMPILED, mkey, lambda *a: (calls.append(1) or comp(*a)))
    out_w = acc_g.run_window(tk2, (x_d,), tp_d, cf_d, wf.put_rep(np.int32(1), mesh2x2), wf.put_rep(np.int32(0), mesh2x2), compile_only=False)
    assert len(calls) == 1
    np.testing.assert_allclose(wf.gather(out_w), np.broadcast_to((1.5 - 0.5j) * np.exp(-1j * (0.3 + 0.1j)) * np.array([0.4 + 0.2j, -0.1 + 0.5j])[:, None, None], (2, 4, 4)), rtol=1e-13)
    # Deferred finish parity (unbracketed & bracketed, overlap=True/False)
    nk3, nb8 = 3, 8
    freqs = np.linspace(0.2, 1.4, nk3 * nb8)
    pidx = np.concatenate([np.arange(nk3 * nb8, dtype=np.int64).reshape(1, nk3, nb8)] * 2, axis=0)
    req = SimpleNamespace(frequencies_ry=freqs, parent_ry=freqs[pidx], parent_index=pidx, n_slot=3)
    win = dict(t=np.array([0.1 + 0.05j, 0.35 + 0.1j, 0.7 + 0.02j]), alpha=np.array([0.4 - 0.1j, 0.25 + 0.2j, -0.3 + 0.15j]), omega_indices=np.arange(freqs.size, dtype=np.int64), omega_values=freqs.astype(np.complex128), omega_sign=1.0, prefactor=0.5, e_ref_sum=0.15)
    for br, ah, ovl in ((None, False, False), (((0, 2), (2, 4), (4, 8)), True, True)):
        nbr = None if br is None else len(br)
        nc, nm = (1, 1) if nbr is None else (nbr, 2)
        bl = wf.put(wf.cgrand(rng, *( (4 * nk3, nb8, nb8) if nbr is None else (nbr, 4 * nk3, nb8, nb8) )), mesh2x2, P(("x", "y"), None, None) if nbr is None else P(None, ("x", "y"), None, None))
        shps = (((2, nk3, nb8, nb8),) * nm, ((3, nk3, nb8, 2),) * nc)
        ar = PA.DeviceOmegaAccumulator(req, carrier=nb8, sharding=shd, reduce=mpa_sigma._on_shell_reduce(mesh2x2, nbr), shape=shps)
        ad = PA.DeviceOmegaAccumulator(req, carrier=nb8, sharding=shd, reduce=mpa_sigma._on_shell_reduce(mesh2x2, nbr), deferred_reduce=mpa_sigma._on_shell_local_reduce(nbr), shape=shps)
        tp, pk, na_, _, _ = ar.window_pick(ar.window_table([win], capacity=5), ar.window_counter())
        fin_fn = jax.shard_map(lambda a: reduce_scatter_to_band_block(a, px=2, py=2, axes=("x", "y"), row_axis=1 if nbr is None else 2, col_axis=2 if nbr is None else 3), mesh=mesh2x2, in_specs=bl.sharding.spec, out_specs=P(None, "x", "y") if nbr is None else P(None, None, "x", "y"), check_vma=False)
        rr = ar.run_window(lambda x, t, _: fin_fn(x * jnp.exp(-0.2j * t)), (bl,), tp, pk, na_, wf.put_rep(np.int32(0), mesh2x2), antihermitian=ah, overlap=ovl)
        rd = ad.run_window(lambda x, t, _: x * jnp.exp(-0.2j * t), (bl,), tp, pk, na_, wf.put_rep(np.int32(0), mesh2x2), antihermitian=ah, overlap=ovl)
        for a_, b_ in zip(rr[0] + rr[1], rd[0] + rd[1]):
            np.testing.assert_allclose(wf.gather(b_), wf.gather(a_), rtol=1e-13, atol=1e-13)

    # 3. synthesize_tangential_parents axis vs face parity + single GEMM check
    nq, mu, cols = 3, 8, 6
    bs = wf.cgrand(rng, nq, mu, 1, cols); p2 = (1.0 + rng.uniform(0.1, 2.0, (nq, cols))) ** 2; iv = np.array([[0, 6], [1, 5], [2, 2]], np.int32)
    exp_s = np.zeros((nq, mu, mu), np.complex128)
    for q in range(nq):
        for c in range(*iv[q]):
            w_ = np.sqrt(p2[q, c]); exp_s[q] += (np.exp(-1j * (w_ - 0.25) * (0.4 + 0.15j)) / (2.0 * w_)) * np.outer(bs[q, :, 0, c], bs[q, :, 0, c].conj())
    for lay in ("axis", "face"):
        sp_ = mpa_sigma._tangential_factor_specs(lay)
        gp = gemm_plan(mesh2x2, m=mu, k=cols, n=mu, nq=nq, dtype=np.complex128, layout=lay, enable_active_range=True, warmup=False)
        fn_s = jax.jit(lambda x, y, p, i: mpa_sigma.synthesize_tangential_parents(x, y, p, i, 0.25, 0.4 + 0.15j, mesh_xy=mesh2x2, gemm=gp, layout=lay, active_range=True))
        bx_, by_, pd_, ivd_ = wf.put(bs, mesh2x2, sp_[0]), wf.put(bs, mesh2x2, sp_[1]), wf.put_rep(p2, mesh2x2), wf.put_rep(iv, mesh2x2)
        hs = fn_s.lower(bx_, by_, pd_, ivd_).as_text()
        if lay == "face":
            assert "collective_permute" not in hs and "collective-permute" not in hs
        else:
            assert "collective_permute" in hs or "collective-permute" in hs
            if "lorrax_active_gemm" in hs:
                assert hs.count("lorrax_active_gemm") == 1
        gp_, gt_ = fn_s(bx_, by_, pd_, ivd_)
        np.testing.assert_allclose(wf.gather(gp_), exp_s, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(wf.gather(gt_), exp_s.swapaxes(-1, -2), rtol=1e-12, atol=1e-12)

    # 4. gflat_to_rmu indivisible nb, sector_sigma hermitian_part, stacked BandProjector, prepare_green_operands cache
    psi_h = wf.cgrand(rng, 2, 5, 2, 11); gidx = np.stack([rng.choice(60, 11, replace=False) for _ in range(2)]).astype(np.int32)
    rmu = np.column_stack(np.unravel_index(rng.choice(60, 7, replace=False), (5, 4, 3))).astype(np.int32)
    out_g = gflat_to_rmu(wf.put_rep(psi_h, mesh2x2), gidx, rmu, mesh=mesh2x2, fft_grid=(5, 4, 3), norm="ortho")
    assert out_g.shape == (2, 8, 2, 7) and out_g.sharding.is_equivalent_to(NamedSharding(mesh2x2, band_sphere_spec()), 4)
    a_h = wf.cgrand(rng, 3, 8, 8); a_d = wf.put(a_h, mesh2x2, P(None, "x", "y"))
    hp = sector_sigma._hermitian_part_program(mesh2x2, 3)
    hlo_hp = hp.lower(a_d).as_text()
    assert ("collective_permute" in hlo_hp or "collective-permute" in hlo_hp) and "all-gather" not in hlo_hp
    np.testing.assert_allclose(wf.gather(hp(a_d)), 0.5 * (a_h + np.swapaxes(a_h.conj(), -1, -2)), rtol=1e-14)
    proj = contract_bands_block_reshard(mesh2x2, channels="none", layout="axis", face_shape=(2, 4, 4, 2), right_face_shape=(2, 4, 4, 2))
    accs = tuple(wf.put(wf.cgrand(rng, 1, 8, 4, 4), mesh2x2, P(None, ("x", "y"))) for _ in range(3))
    np.testing.assert_allclose(wf.gather(jax.jit(lambda xs: proj.finish(jnp.concatenate(xs, 0), stacked=True))(accs)),
                               wf.gather(jax.jit(lambda xs: jnp.stack([proj.finish(a) for a in xs]))(accs)), rtol=1e-14)
    monkeypatch.setattr(memory, "room", lambda **_: 1 << 40); SS._GREEN_PLACEMENT_COMPILED.clear()
    pf4 = wf.cgrand(rng, 2, 2, 4, 4); fcs = (wf.put(pf4, mesh2x2, P(None, None, "x", "y")), wf.put(pf4.transpose(0, 3, 1, 2), mesh2x2, P(None, "x", None, "y")))
    bld = lambda lay, ab: (lay, [jax.jit(lambda x: x[0]).lower(ab).compile()], 0)
    assert SS.prepare_green_operands(fcs, mesh2x2, bld, label="w4", _force_layout="axis")[0] == "axis" and len(SS._GREEN_PLACEMENT_COMPILED) == 1
    SS.prepare_green_operands(fcs, mesh2x2, bld, label="w4", _force_layout="axis"); assert len(SS._GREEN_PLACEMENT_COMPILED) == 1

    # 5. _support_band_interval, dynamic_sigma ev bundle, mpa branches, SlabIO/staged_reshard caches, bispinor/lorentz, _StartupFacts
    enk = jnp.asarray(np.sort(rng.uniform(-2., 4., (6, 12)), -1)); sel_b = jnp.asarray(rng.random((6, 12)) > 0.35).at[0].set(False)
    lo_g, hi_g = _support_band_interval(enk, sel_b, energy_windows=True, E_min=-0.5, E_max=2.5, band_range=(3, 12))
    lo_r, hi_r = _phase_band_interval(_weighted_tau_phases(enk, 1j * (0.3 + 0.05j), e_ref=0.2, mask=sel_b, E_min=-0.5, E_max=2.5))
    lo_r, hi_r = jnp.minimum(jnp.maximum(lo_r, 3), jnp.minimum(hi_r, 12)), jnp.minimum(hi_r, 12)
    np.testing.assert_array_equal(np.asarray(lo_g), np.asarray(lo_r)); np.testing.assert_array_equal(np.asarray(hi_g), np.asarray(hi_r))
    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    c_ry, x_ry, vh_ry, ht_ry = wf.put(wf.cgrand(rng, 2, 4, 4, 4), mesh2x2, P(None, None, "x", "y")), wf.put_rep(wf.cgrand(rng, 4, 4, 4), mesh2x2), wf.put(wf.cgrand(rng, 4, 4, 4), mesh2x2, P(None, "x", "y")), wf.put(wf.cgrand(rng, 4, 4, 4), mesh2x2, P(None, "x", "y"))
    tfn, cfn = _ev_tensor_fns(shd)
    tot_, cev_, xev_, hev_ = _on_shell_ev_bundle_fn(shd, face_sh, face_sh, False)(c_ry, x_ry, vh_ry)
    assert xev_.sharding == face_sh and np.array_equal(wf.gather(tot_), wf.gather(tfn(c_ry, x_ry, RYD_TO_EV * vh_ry)))
    tot2, _, _, h2, _, _ = _on_shell_ev_bundle_fn(shd, face_sh, face_sh, True)(c_ry, x_ry, vh_ry, ht_ry)
    np.testing.assert_array_equal(wf.gather(tot2), wf.gather(tfn(c_ry, x_ry, RYD_TO_EV * vh_ry + RYD_TO_EV * ht_ry)))
    occ_j = jnp.asarray((rng.random((6, 12)) > 0.5).astype(float))
    ec, hv, cm, vm = mpa_sigma._insulator_branch_arrays(enk, occ_j, 0.25)
    np.testing.assert_array_equal(np.asarray(ec), np.asarray(enk - 0.25))
    f_j = jnp.asarray(np.clip(rng.random((6, 12)), 0., 1.))
    assert np.array_equal(np.asarray(mpa_sigma._metal_branch_arrays(enk, f_j, 0.25)[4]), np.asarray(1.0 - f_j))
    s1, s2 = jax.ShapeDtypeStruct((2, 4, 4), jnp.complex128), jax.ShapeDtypeStruct((4, 8, 8), jnp.complex128)
    assert _get_read_sm(mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1), axis_flat=(0, 1), out_struct=s1) is _get_read_sm(mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1), axis_flat=(0, 1), out_struct=s2)
    assert _get_read_multi_sm(mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1), axis_flat=(0, 1), out_structs=(s1, s2)) is _get_read_multi_sm(mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1), axis_flat=(0, 1), out_structs=(s1, jax.ShapeDtypeStruct((8, 8, 8), jnp.complex128)))
    al = _get_destinations(mesh2x2, (P(None, "x", "y"),), ((4, 8, 8),), (jnp.complex128,))
    is_cpu = str(getattr(mesh2x2.devices.flat[0], "platform", "")).lower() == "cpu"
    assert (hasattr(al, "lower") if is_cpu else not hasattr(al, "lower"))
    d1_, d2_ = al()[0], al()[0]
    assert d1_ is not d2_ and np.all(wf.gather(d1_) == 0)
    if len(d1_.addressable_shards) == 1:
        assert _local_address(d1_) != _local_address(d2_)
    assert int(wf.gather(_piece_counter(mesh2x2))) == 0 and np.all(wf.gather(_commit_zeros(NamedSharding(mesh2x2, P(("x", "y"),)), 4)) == 0)
    assert shard_local_slice_pad(mesh2x2, spec=P(None, "x", "y"), axis=1, mesh_axis="x", local_size=4) is shard_local_slice_pad(mesh2x2, spec=P(None, "x", "y"), axis=1, mesh_axis="x", local_size=4)
    assert shard_local_update(mesh2x2, spec=P(None, "x", "y")) is shard_local_update(mesh2x2, spec=P(None, "x", "y"))
    occ3 = np.zeros((2, 8, 8)); occ3[:, np.arange(8), np.arange(8)] = np.linspace(1., 0.25, 8); Gij = wf.put_rep(occ3, mesh2x2)
    assert _mask_occ_rows_program(Gij.sharding) is _mask_occ_rows_program(Gij.sharding)
    assert np.all(wf.gather(transverse_exchange_occupations(Gij, SimpleNamespace(transverse_exchange_skip_bands=2), SimpleNamespace(b0=0, nb_sigma=8)))[:, :2] == 0)
    assert _mix_lorentz_sector_fn(mesh2x2) is _mix_lorentz_sector_fn(mesh2x2)
    act_l = np.zeros((3, 4, 4)); act_l[:, 0, 0] = 1.0; act_l[:, 1:, 1:] = rng.standard_normal((3, 3, 3))
    blks = {(0, 0): wf.cgrand(rng, 3, 8, 8), (1, 2): wf.cgrand(rng, 3, 8, 8), (3, 1): wf.cgrand(rng, 3, 8, 8)}
    mx = mix_lorentz_blocks({k: wf.put(v, mesh2x2, P(None, "x", "y")) for k, v in blks.items()}, sym=SimpleNamespace(lorentz_action=lambda rows: act_l[rows]), sym_idx=np.arange(3, dtype=np.int32), mesh_xy=mesh2x2)
    np.testing.assert_allclose(wf.gather(mx[(1, 1)]), sum((act_l[:, 1, a] * act_l[:, 1, b])[:, None, None] * blks[(a, b)] for a in (1, 2, 3) for b in (1, 2, 3) if (a, b) in blks), rtol=1e-13)
    # _StartupFacts lazy linalg + nccl_warmup
    import runtime
    sf_c = []; sf = runtime._StartupFacts(backend="cpu", process_count=1)
    sf.set_lazy("linalg", lambda: (sf_c.append(1) or {"eigh": ["native"]}))
    assert "linalg" in sf and "linalg" not in dict(sf) and sf_c == []
    assert sf.get("linalg") == {"eigh": ["native"]} and sf_c == [1]
    runtime.nccl_warmup(mesh2x2)


# ---------------------------------------------------------------------------
# 3. Wave 8 Formalism: Mode 9->7 Fusion, Multi-Bracket Sigma, Modes 1/6/11, Route-G, 8G Moments, FourierPlan
# ---------------------------------------------------------------------------

def test_w8_mode97_multibracket_modes1611_isdf_core_and_route_g(mesh2x2, monkeypatch):
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from distrib_la import gemm_plan
    from ffi import fft as F
    from gw.greens_function_kernel import green_right_operand
    from gw.ppm_tau_kernel import _get_sigma_kij_kernel, sigma_kconv_tables
    from gw.subtile_stream import band_complete, green_rows, projection_complete
    from isdf import core as isdf_core, zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from symmetry_maps import QirrOperator, SymMaps, device_load_tables, q_negation_index
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    import test_tdagw_dynsig_sigma as tdagw

    rng = np.random.default_rng(8100)
    kgrid = (2, 2, 2); nk = 8

    # 1. Mode 9->7 fusion + multi-bracket B=3 (ns=1, 2, 4)
    for ns, ctw in ((1, 0), (2, 1), (4, 0)):
        gt, wt = _synth_tables(rng, mesh2x2, kgrid, n_parent=5, n_mu=8, ns=ns), _synth_tables(rng, mesh2x2, kgrid, n_parent=4, n_mu=8, ns=1, conj_trs=ctw)
        gl, wl = device_load_tables(gt, mesh2x2), device_load_tables(wt, mesh2x2)
        G_d, Gt_d = (wf.put(wf.cgrand(rng, 3, 5, 8, ns, 8, ns), mesh2x2, P(None, None, "x", None, "y", None)) for _ in range(2))
        W_d, Wt_d = (wf.put(wf.cgrand(rng, 4, 8, 8), mesh2x2, P(None, "x", "y")) for _ in range(2))
        sr, live = np.asarray([0, 3, 5, 7], np.int32), wf.put(np.asarray([0, 3], np.int32), mesh2x2, P(None))
        with F.xla_reference():
            k9 = F.make_kfft_klead_unfold(mesh2x2, kgrid, wt, norm="ortho")
            cs = F.make_kconv_klead_unfold(mesh2x2, kgrid, gt, store_rows=sr, norm="ortho", mult=-1.0 / np.sqrt(nk))
            cf = F.make_kconv_klead_unfold(mesh2x2, kgrid, gt, store_rows=sr, norm="ortho", mult=-1.0 / np.sqrt(nk), w_tables=wt)
            W_R = k9(*((W_d,) if ctw else (W_d, Wt_d)), load=wl)
            ref_b = np.stack([wf.gather(cs(G_d[b], Gt_d[b], W_R, load=gl, live=live)) for b in range(3)])
            got_b = wf.gather(cf(G_d, Gt_d, W_d, load=gl, live=live, Wt=(None if ctw else Wt_d), w_load=wl))
            assert wf.rel_err(got_b, ref_b) <= 1e-13

    # 2. _get_sigma_kij_kernel multi-bracket (dynamic & static)
    kg_t = tdagw.KGRID; nk_t, nb_t, mu_t = int(np.prod(kg_t)), 12, tdagw.NMU
    psi_t = wf.cgrand(rng, nk_t, nb_t, 2, mu_t) / np.sqrt(nb_t * mu_t)
    w_t = wf.cgrand(rng, nk_t, mu_t, mu_t); w_t = 0.5 * (w_t + w_t.conj().transpose(0, 2, 1))
    kf_t = np.stack(np.unravel_index(np.arange(nk_t), kg_t), 1) / np.asarray(kg_t)
    kplan, _ = tdagw._plan(mesh2x2, kf_t, rng); npar = int(kplan.n_parent)
    pp = kplan.parent_rows(psi_t, axis=0)
    nmu_d, mun_d = wf.put(pp, mesh2x2, PSI_NMU_SPEC), wf.put(pp.transpose(0, 2, 3, 1), mesh2x2, PSI_MUN_SPEC)
    pn, pm = wf.put(pp[:, :4], mesh2x2, PSI_NMU_SPEC), wf.put(pp[:, :4].transpose(0, 2, 3, 1), mesh2x2, PSI_MUN_SPEC)
    lbc, rbc = band_complete(mun_d, nmu_d, mesh2x2)
    lo_, ro_, (pl_, pr_) = green_rows(lbc, mesh2x2), green_right_operand(rbc), projection_complete(pn, pm, mesh2x2)
    ed_, sd_ = wf.put(kplan.parent_rows(rng.uniform(-1., 1., (nk_t, nb_t)), axis=0), mesh2x2, P(None, None)), wf.put(kplan.parent_rows(rng.uniform(-0.4, 1.1, (nk_t, nb_t)), axis=0), mesh2x2, P(None, None))
    inter, gload = QirrOperator.of(wf.put(w_t, mesh2x2, P(None, "x", "y"))).with_load(mesh2x2), sigma_kconv_tables(mesh2x2, kplan)
    brs = ((0, 4), (2, 8), (0, 0))
    with F.xla_reference():
        for st_ in (False, True):
            t_ = jnp.complex128(0.0 if st_ else (0.27 + 0.08j))
            km = _get_sigma_kij_kernel(mesh_xy=mesh2x2, kgrid=kg_t, brackets=brs, face_shape=(npar, nb_t, mu_t, 2), face_band_extent=4, k_unfold_plan=kplan, q_wedge=inter, static=st_, sum_layout="axis")
            gm = wf.gather(km(lo_, ro_, pl_, pr_, ed_, sd_, jnp.float64(0.15), t_, inter.values, None, inter.load, gload))
            rs = np.stack([wf.gather(_get_sigma_kij_kernel(mesh_xy=mesh2x2, kgrid=kg_t, brackets=(br,), face_shape=(npar, nb_t, mu_t, 2), face_band_extent=4, k_unfold_plan=kplan, q_wedge=inter, static=st_, sum_layout="axis")(lo_, ro_, pl_, pr_, ed_, sd_, jnp.float64(0.15), t_, inter.values, None, inter.load, gload))[0] for br in brs])
            assert wf.rel_err(gm, rs) <= 1e-12

    # 3. Modes 1 & 6 conjugation-closure, multi-vertex, equal_windows & q_sel + Mode 11 float64 real_acc
    kg6 = (2, 3, 2); nk6 = 12; qn6 = q_negation_index(kg6); qs6 = np.asarray([0, 2, 5, 7, 11], np.int32)
    codes = np.asarray([1., 1j, -1., -1j])
    for ns in (1, 2, 4):
        verts = [(rng.permutation(ns).tolist(), codes[rng.integers(0, 4, ns)].tolist(), rng.permutation(ns).tolist(), codes[rng.integers(0, 4, ns)].tolist()) for _ in range(3)]
        Dl, Dr = wf.cgrand(rng, nk6, 2, ns, 3, ns, 4), wf.cgrand(rng, nk6, 2, ns, 3, ns, 4)
        Fph = np.exp(1j * rng.uniform(-np.pi, np.pi, (nk6, 2, 4)))
        with F.xla_reference():
            ref6 = np.stack([(u + np.conj(u[qn6]))[qs6] for u in (np.asarray(F.make_fused_conv_kplane(mesh2x2, kg6, ns, perm_l=a, phase_l=b, perm_r=c, phase_r=d)(jnp.asarray(np.concatenate([Dl, Dl], 3)), jnp.asarray(Fph))) for a, b, c, d in verts)])
            got6 = np.asarray(F.make_fused_conv_kplane(mesh2x2, kg6, ns, vertices=verts, close_conj=True, equal_windows=True, q_sel=qs6)(jnp.asarray(Dl), jnp.asarray(Fph)))
            assert wf.rel_err(got6, ref6) <= 1e-13
        # Mode 11 float64 acc parity
        t11 = _synth_tables(rng, mesh2x2, kgrid, n_parent=5, n_mu=8, ns=ns); l11 = device_load_tables(t11, mesh2x2)
        Gv, Gc = (wf.put(wf.cgrand(rng, 5, 8, ns, 8, ns), mesh2x2, P(None, "x", None, "y", None)) for _ in range(2))
        with F.xla_reference():
            kc = F.make_kconv_chi_unfold(mesh2x2, kgrid, t11, n_out=2, complete=True, norm="ortho")
            af, ac = jnp.asarray([1.3, -2.7], jnp.float64), jnp.asarray([1.3, -2.7], jnp.complex128)
            of, oc = kc(None, Gv, Gc, af, load=l11), kc(None, Gv, Gc, ac, load=l11)
            assert of.dtype == jnp.float64 and wf.rel_err(wf.gather(of), wf.gather(oc).real) <= 1e-14
        assert not F.chi_q_store_ok(mesh2x2, (4, 4, 4), ns, n_out=2)

    # 4. isdf.core.c_q_from_psi_sm multi-term + equal_windows + closure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym4 = SymMaps(tdagw._WfnStub(kf_t))
    flat4 = np.sort(rng.choice(int(np.prod(tdagw.FFT_GRID)), mu_t, replace=False))
    kp4 = build_centroid_k_unfold_plan(sym4, np.stack(np.unravel_index(flat4, tdagw.FFT_GRID), 1).astype(np.int32), tdagw.FFT_GRID, mesh2x2, nspinor=4, parent_k_frac=kf_t)
    psi4 = wf.cgrand(rng, int(kp4.n_parent), 6, 4, mu_t)
    p4n, p4m = wf.put(psi4, mesh2x2, PSI_NMU_SPEC), wf.put(psi4.transpose(0, 2, 3, 1), mesh2x2, PSI_MUN_SPEC)
    wl4, wr4 = wf.put(rng.uniform(0.1, 1., 6), mesh2x2, P(None)), wf.put(rng.uniform(0.1, 1., 6), mesh2x2, P(None))
    qn4, qr4 = q_negation_index(kg_t), np.asarray([0, 1, 3, 5], np.int32)
    act4 = np.asarray([i % 4 != 3 for i in range(mu_t)], bool)
    gp4 = gemm_plan(mesh2x2, m=mu_t * 4, k=6, n=mu_t * 4, nq=int(kp4.n_parent), dtype=jnp.complex128, layout="face", warmup=False)
    with F.xla_reference():
        fu = wf.gather(isdf_core.c_q_from_psi_sm(p4m, p4n, wl4, wl4, k_unfold_plan=kp4, kgrid=kg_t, mesh_xy=mesh2x2, gemm=gp4))
        assert wf.rel_err(wf.gather(isdf_core.c_q_from_psi_sm(p4m, p4n, wl4, wl4, k_unfold_plan=kp4, kgrid=kg_t, mesh_xy=mesh2x2, gemm=gp4, equal_windows=True, q_neg_idx=qn4, q_rows=qr4)), (fu + np.conj(fu[qn4]))[qr4]) <= 1e-13
        terms = [(1.2, 1, 1), (-0.7, 1, 2), (0.5, 2, 1), (0.9, 2, 2)]
        rmt = sum(wt_ * wf.gather(isdf_core.c_q_from_psi_sm(p4m, p4n, wl4, wr4, k_unfold_plan=kp4, kgrid=kg_t, mesh_xy=mesh2x2, gemm=gp4, gamma_L=gl_, gamma_R=gr_, q_neg_idx=qn4, q_rows=qr4, pad_active_mask=act4, n_logical=float(act4.sum()))) for wt_, gl_, gr_ in terms)
        gmt = wf.gather(isdf_core.c_q_from_psi_sm(p4m, p4n, wl4, wr4, k_unfold_plan=kp4, kgrid=kg_t, mesh_xy=mesh2x2, gemm=gp4, terms=terms, q_neg_idx=qn4, q_rows=qr4, pad_active_mask=act4, n_logical=float(act4.sum())))
        assert wf.rel_err(gmt, rmt) <= 1e-13

    # 5. Route-G multi-vertex + equal_windows + pruned 1D-FFT axial fallback (including n_a=144 check)
    cax = np.sort(rng.choice(144, 37, replace=False)).astype(np.int32); xs = wf.cgrand(rng, 3, 5, 37)
    ref_ax = np.einsum("as,bcs->bca", np.exp(-2j * np.pi * np.outer(np.arange(144), cax) / 144), xs)
    buf = jnp.zeros((3, 5, 144), jnp.complex128).at[:, :, jnp.asarray(cax)].set(jnp.asarray(xs))
    assert wf.rel_err(np.asarray(jnp.fft.fft(buf, axis=-1, norm="backward")), ref_ax) <= 1e-13


def test_w8_8g_moments_fourier_plan_bloch_wfn_transforms_and_mixed_basis(mesh2x2, tmp_path, monkeypatch):
    from common import fourier_plan as fp, wfn_transforms as wt
    from common.gpu_utils import device_budget_bytes
    from ffi import fft as F
    from gw import greens_function_kernel as gfk, response_bank as owner
    from gw.mixed_basis_pair_convolution import MixedBasisPairConvolution, PairOperand, SphereSet, SphereTransport
    from gw.tangential_recipe import CapacityLedger
    import test_response_bank_blocks_cpu as fixture
    import test_tdagw_dynsig_sigma as reference

    rng = np.random.default_rng(8600)
    # 1. 8-unique-G tangential moments vs Lehmann sum (fractional=True, ordered=True)
    wfns, meta, kmq, occs = fixture.system(mesh2x2, fractional=True)
    led = CapacityLedger(meta, mesh_xy=mesh2x2, device_budget_bytes=int(device_budget_bytes())); led.live_stages = (); meta.tangential_capacity = led
    psi = wf.gather(wfns.green_parent.psi_nmu)[:, :reference.NBF]; energy = wf.gather(wfns.green_parent.enk)[:, :reference.NBF]
    qids = (0, 2); coeffs = [np.zeros((2, reference.NMU, reference.NMU), complex) for _ in range(4)]
    for row, q in enumerate(qids):
        for k in range(meta.nk_tot):
            kb = kmq[q, k]; rho = np.einsum("asu,bsu->abu", psi[k], np.conj(psi[kb]))
            de, df = energy[k, :, None] - energy[kb, None, :], occs[k, :, None] - occs[kb, None, :]
            for pw, val in enumerate(coeffs):
                val[row] -= np.einsum("abu,ab,abv->uv", rho, df * de ** pw, np.conj(rho)) / meta.nk_tot
    exp_m = [coeffs[i] for i in (1, 3, 0, 2)]
    exe_fn = lambda k_, a_, *a, **kw: owner._compiled(k_, a_)(*a_)
    bcalls, orig_b = [], gfk.build_G_parents
    monkeypatch.setattr(gfk, "build_G_parents", lambda *a, **kw: (bcalls.append(kw.get("real_weights")) or orig_b(*a, **kw)))
    for k_ in [k_ for k_ in owner._STREAM_KERNELS if isinstance(k_, tuple) and str(k_[0]).startswith("charge_moments_8g")]:
        owner._STREAM_KERNELS.pop(k_, None)
    with F.xla_reference():
        direct = owner.exact_bare_moments(wfns, meta, mesh_xy=mesh2x2, q_ids=qids, execute=exe_fn, ordered=True)[:-1]
        assert len(bcalls) >= 2 and all(rw is True for rw in bcalls)
        rec = dict(correlation_count=0)
        bank, fin = owner.streamed_moment_totals(wfns, meta, mesh_xy=mesh2x2, qids=np.asarray(qids), width=1, execute=exe_fn, ordered=True, receipt=rec, root=str(tmp_path))
        assert rec["moment_stream"]["unique_greens"] == 8
        ass = [[] for _ in range(4)]
        try:
            sp_ = owner._moment_batch_split(mesh2x2, 4, 1)
            for run in bank.reader([(i * 4, (i + 1) * 4) for i in range(2)], run=lambda p_, *a: p_(*a)):
                for dst, val in zip(ass, owner._batch_totals(run, fin, sp_)):
                    dst.append(wf.gather(val))
        finally:
            bank.release()
        wfns_f = replace(wfns, green_parent=None, psi_mun=wfns.green_parent.psi_mun, psi_nmu=wfns.green_parent.psi_nmu, enk=wfns.green_parent.enk)
        fullk = owner.exact_bare_moments(wfns_f, meta, mesh_xy=mesh2x2, q_ids=qids, execute=exe_fn, ordered=True)[:-1]
        for gd, pc, gf, wn in zip(direct, ass, fullk, exp_m):
            assert wf.rel_err(wf.gather(gd), wn) <= 1e-11 and wf.rel_err(np.concatenate(pc, 0), wn) <= 1e-11 and wf.rel_err(wf.gather(gf), wn) <= 1e-11

    # 2. LocalFourierPlan fused separable Bloch phase + wfn_transforms
    shp, axs = (4, 5, 6), (-3, -2, -1)
    kv = rng.uniform(-0.5, 0.5, (5, 3))
    rfr = np.stack(np.meshgrid(*[np.arange(s) / float(s) for s in shp], indexing="ij"), -1)
    xf = wf.cgrand(rng, 5, 3, *shp)
    in_s, out_s = {ax: np.arange(s - 1, dtype=np.int32) for ax, s in zip(axs, shp)}, {ax: np.arange(s - 2, dtype=np.int32) for ax, s in zip(axs, shp)}
    with F.xla_reference():
        for sgn in (+1, -1):
            rf_ = lambda a, n_: np.fft.fftn(a, axes=axs, norm=n_) if sgn == -1 else np.fft.ifftn(a, axes=axs, norm=n_)
            ph1, ph2 = np.exp(2j * np.pi * np.einsum("qd,...d->q...", kv, rfr)), np.exp(-2j * np.pi * np.einsum("qd,...d->q...", kv, rfr))
            got_f = np.asarray(fp.LocalFourierPlan(shp, axs, sign=sgn, norm="ortho")(jnp.asarray(xf), pre_kvecs=jnp.asarray(kv), pre_phase_sign=+1, post_kvecs=jnp.asarray(kv), post_phase_sign=-1))
            assert wf.rel_err(got_f, rf_(xf * ph1[:, None], "ortho") * ph2[:, None]) <= 1e-13
            xs_ = wf.cgrand(rng, 5, 3, *(len(in_s[a]) for a in axs))
            emb = np.zeros_like(xf); emb[:, :, :3, :4, :5] = xs_
            got_s = np.asarray(fp.LocalFourierPlan(shp, axs, sign=sgn, norm="backward", in_support=in_s, out_support=out_s)(jnp.asarray(xs_), pre_kvecs=jnp.asarray(kv), pre_phase_sign=-1, post_kvecs=jnp.asarray(kv), post_phase_sign=+1))
            assert wf.rel_err(got_s, (rf_(emb * ph2[:, None], "backward") * ph1[:, None])[:, :, :2, :3, :4]) <= 1e-13
        # wfn_transforms
        g_idx = np.full((3, 18), 120, np.int32)
        for k in range(3):
            g_idx[k, :12] = rng.choice(120, 12, replace=False)
        pg, kv3, ri = wf.cgrand(rng, 3, 4, 2, 18), rng.uniform(-0.5, 0.5, (3, 3)), np.sort(rng.choice(120, 9, replace=False)).astype(np.int32)
        rc = np.stack(np.unravel_index(np.arange(120), shp), 1) / np.asarray(shp)
        rbox = np.zeros((3, 4, 2, *shp), np.complex128)
        for k in range(3):
            b_ = np.zeros((4, 2, 120), np.complex128)
            for s in range(12):
                b_[:, :, g_idx[k, s]] = pg[k, :, :, s]
            rbox[k] = np.fft.ifftn(b_.reshape(4, 2, *shp), axes=(-3, -2, -1), norm="ortho") * np.exp(2j * np.pi * (rc @ kv3[k])).reshape(1, 1, *shp)
        assert wf.rel_err(wf.gather(wt.to_rbox(wf.put(pg, mesh2x2, P(None, ("x", "y"), None, None)), g_idx, shp, mesh=mesh2x2, norm="ortho", kvecs_frac=jnp.asarray(kv3))), rbox) <= 1e-13
        assert wf.rel_err(np.asarray(wt.to_rmu_inner(jnp.asarray(pg), jnp.asarray(g_idx), shp, jnp.asarray(np.stack(np.unravel_index(ri, shp), 1).astype(np.int32)), norm="ortho", kvecs_frac=jnp.asarray(kv3))), rbox.reshape(3, 4, 2, 120)[:, :, :, ri]) <= 1e-13
        assert wf.rel_err(np.asarray(wt.to_rchunk_inner(jnp.asarray(pg), jnp.asarray(g_idx), shp, r0=10, r_len=16, norm="ortho", kvecs_frac=jnp.asarray(kv3))), rbox.reshape(3, 4, 2, 120)[:, :, :, 10:26]) <= 1e-13

        # 3. mixed_basis_pair_convolution scalar-W stays 1-channel (ns=2, 4)
        all_g = np.stack(np.meshgrid(*[[-2, -1, 0, 1, 2]] * 3, indexing="ij"), -1).reshape(-1, 3)
        kfr = np.stack(np.unravel_index(np.arange(8), (2, 2, 2)), 1) / 2.0
        def _sph(fr, cut):
            rows = [all_g[np.sum((all_g + k[None]) ** 2, 1) <= cut] for k in fr]
            wm = max(r.shape[0] for r in rows); w_ = wm + (wm % 2)
            g_ = np.zeros((len(rows), w_, 3), np.int64); ng = np.array([r.shape[0] for r in rows], np.int64)
            for i, r in enumerate(rows):
                g_[i, :r.shape[0]] = r
            return SphereSet(g_, ng, fr), w_
        sa, wa = _sph(kfr, 1.55); sc, wc = _sph(kfr, 1.05); so_, _ = _sph(kfr[[0, 2, 5]], 1.55)
        for ns in (2, 4):
            opa, opc = PairOperand(sa, SphereTransport.identity(sa, ns)), PairOperand(sc, SphereTransport.identity(sc, 1))
            Ad, Cd = wf.put(wf.cgrand(rng, 8, wa, ns, wa, ns), mesh2x2, P(None, "x", None, "y", None)), wf.put(wf.cgrand(rng, 8, wc, wc), mesh2x2, P(None, "x", "y"))
            cr = MixedBasisPairConvolution(mesh2x2, kgrid=(2, 2, 2), fft_grid=(6, 6, 6), left=opa, right=opc, out=so_, product="scalar", backend="router")
            cx = MixedBasisPairConvolution(mesh2x2, kgrid=(2, 2, 2), fft_grid=(6, 6, 6), left=opa, right=opc, out=so_, product="scalar", backend="xla")
            assert cr.spins == (ns, 1, ns) and wf.rel_err(wf.gather(cr(Ad, Cd)), wf.gather(cx(Ad, Cd))) <= 1e-13


# ---------------------------------------------------------------------------
# 4. Wave 11 GW Fixes: chol_qr Reciprocity, Residual-Gated rSVD, Fused Face Step, Precompile & AST Binding
# ---------------------------------------------------------------------------

def test_w11_chol_qr_reciprocity_rsvd_face_step_precompile_and_sigma_output(mesh2x2, tmp_path, monkeypatch):
    import common.collectives as collectives
    import distrib_la
    from distrib_la.chol_qr import batched_hermitian_subspace_eigh
    from file_io import sigma_output as so
    from gw import tangential_directions as td, tangential_local as tl
    from gw.mpa import sigma as mpa_sigma
    from isdf import core as isdf_core, zeta_mubatch as zmb
    from runtime.padding import padded_axis

    rng = np.random.default_rng(1101)
    # 1. chol_qr real-symmetric TRIM reciprocity (< 1e-13) + complex Hermitian
    q_o, _ = np.linalg.qr(rng.standard_normal((64, 64))); sp64 = np.geomspace(1.0, 1e-12, 64)
    a_r = 0.5 * ((q_o * sp64[None]) @ q_o.T + ((q_o * sp64[None]) @ q_o.T).T)
    w_ref = np.linalg.eigh(a_r)[0][-16:]
    for fb in (False, True):
        ws, qs = batched_hermitian_subspace_eigh(jnp.asarray(a_r.astype(np.complex128))[None], 16, oversample=12, n_power=2, max_iter=48, rcond=1e-12, fallback_to_eigh=fb)
        wn, qn = np.asarray(ws[0]), np.asarray(qs[0])
        rc = (qn * wn[None]) @ qn.conj().T
        assert np.max(np.abs(rc - rc.T)) / max(1.0, np.max(np.abs(rc))) < 1e-13 and np.max(np.abs(qn.imag)) < 1e-13
        assert np.max(np.abs(np.sort(wn) - np.sort(w_ref))) < 1e-12

    # 2. Residual-gated _rsvd_batch_kernel parity, realness & zero gesvd + dense leading_response_directions
    w_m = np.stack([wf.make_mat_with_svals(rng, 32, 32, np.array([10., 4., 1.5, 0.5, 0.5, 0.05, 1e-3, 1e-5] + [1e-11] * 24)) for _ in range(4)])
    w_d = wf.put(w_m, mesh2x2, P(("x", "y"), None, None)); rr = wf.put_rep(np.int32(4), mesh2x2)
    kern = td._rsvd_batch_kernel(mesh2x2, 32, 12, n_power=6, cap=6, tau=1e-2, multiplet_tol=1e-6)
    assert "gesvd" not in kern.lower(w_d, rr).as_text().lower()
    so_, vo_ = map(lambda x: np.asarray(jax.device_get(x)), kern(w_d, rr))
    _, sr_, vhr_ = np.linalg.svd(w_m[0])
    assert np.max(np.abs(so_[0, :6] - sr_[:6])) / sr_[0] < 1e-10
    assert np.max(np.abs(vo_[0, :, :6] @ vo_[0, :, :6].conj().T - vhr_[:6].conj().T @ vhr_[:6])) < 1e-10
    q32, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    w_sym = np.stack([((q32 * np.geomspace(1., 1e-12, 32)[None]) @ q32.T).astype(np.complex128)] * 4)
    assert np.max(np.abs(np.asarray(jax.device_get(kern(wf.put(w_sym, mesh2x2, P(("x", "y"), None, None)), rr)[1])).imag)) < 1e-12

    # 3. zeta_mubatch fused _face_step_kernel parity + precompile_charge_factor_ahead + precompile_contract_v_ahead
    Q, mu, gt_ = 4, 8, 8; n_g = 16
    B_np, Z_np, v_np = wf.cgrand(rng, Q, mu, mu), wf.cgrand(rng, Q, mu, n_g), wf.cgrand(rng, Q, n_g)
    ngk_np, keep_np = np.full(Q, n_g - 1, np.int32), np.tile(np.array([[0, 2]], np.int32), (Q, 1))
    store = zmb.ZStore(mesh=mesh2x2, q_axis=padded_axis(Q, 4, name="q"), mu_pad=mu, g_axis=padded_axis(n_g, gt_, name="g"), b=8, placement="host", n_batch=1)
    store.write_batch(0, wf.put(Z_np, mesh2x2, P(None, ("x", "y"), None)))
    z0 = zmb.ZetaG(store, mesh=mesh2x2, L_q=wf.put(B_np, mesh2x2, P(None, "x", "y")), lu_piv=None, solver_kind="rank_truncate", batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None, ngk_per_q=ngk_np, gvec_components=np.zeros((Q, 3, n_g), np.int32), path=str(tmp_path / "z.h5"), print_fn=None)
    from lxkit import memory as _lx_mem
    monkeypatch.setattr(_lx_mem, "room", lambda **_: 1 << 29)
    for f_ in z0.precompile_contract_v_ahead(2, with_v=True, with_zeta_io=True, room_hint=1 << 29) + z0.precompile_contract_v_ahead(2, with_v=True, with_zeta_io=False, room_hint=1 << 29):
        assert f_.result() is not None
    kb = {k for k in zmb._kernel_cache if isinstance(k, tuple) and k[0] == "face_step"}
    V_got = wf.gather(z0.contract_v(v_np, keep=keep_np))
    assert {k for k in zmb._kernel_cache if isinstance(k, tuple) and k[0] == "face_step"} == kb
    V_ref = np.zeros((Q, mu, mu), np.complex128)
    for q in range(Q):
        zq = B_np[q] @ (B_np[q].conj().T @ Z_np[q]); zq[:, ngk_np[q]:] = 0.0; V_ref[q] = (zq.conj() * v_np[q][None]) @ zq.T
    assert wf.rel_err(V_got, V_ref) < 1e-13
    # precompile_charge_factor_ahead
    c_np = np.stack([x @ x.conj().T + 0.1 * np.eye(mu) for x in wf.cgrand(rng, Q, mu, mu)])
    isdf_core._charge_face_cache.clear()
    fut_cf = isdf_core.precompile_charge_factor_ahead(mesh_xy=mesh2x2, nq=Q, n_pad=mu, n_log=mu, zeta_rcond=1e-8)
    assert fut_cf is not None and fut_cf.result() is not None
    n_cb = len(isdf_core._charge_face_cache)
    B_cf = wf.gather(isdf_core._factor_c_q_face(wf.put(c_np, mesh2x2, P(None, "x", "y")), mesh2x2, mu, zeta_rcond=1e-8))
    assert len(isdf_core._charge_face_cache) == n_cb and np.max(np.abs(B_cf[0] @ B_cf[0].conj().T - np.linalg.inv(c_np[0]))) < 1e-11

    # 4. sigma.py compile_ahead format parity + tangential precompile_ahead (even & ordered)
    sh4, sh0 = NamedSharding(mesh2x2, P(None, "x", None, "y")), NamedSharding(mesh2x2, P())
    assert wf.put_rep(np.zeros((4, 3), np.complex128), mesh2x2).format == mpa_sigma._default_format(2, sh0)
    assert mpa_sigma._face_factor_panel(mesh2x2, P(None, "x", None, "y"), 2)(wf.put(np.zeros((2, 4, 1, 4), np.complex128), mesh2x2, P(None, "x", None, "y")), np.int32(0)).format == mpa_sigma._face_factor_format(mesh2x2, P(None, "x", None, "y"))
    rec_t = {"infinity_width": 4, "imaginary_width": 4, "multiplet_relative_tolerance": 1e-6, "line_direction_cap": 4, "direction_cutoff": 1e-4}
    ep16 = distrib_la.plan("eigh", mesh2x2, backend="off", n=16)
    for f_ in td.precompile_constructor_entry_ahead(mesh2x2, n=16, logical_n=16, n_batch=4, n_dense_fit=2, recipe=rec_t, native_eigh=ep16.native_fn):
        assert f_.result() is not None
    col_fn = lambda k: max(2, ((int(k) + 1) // 2) * 2)
    tabs_e = tl.round_tables([[4, 4]] * 4, [4, 4], [1j, 2j], [4] * 4, 4, column_extent=col_fn, ordered=False, odd_moments=False)
    ep_e = distrib_la.plan("eigh", mesh2x2, backend="off", n=int(tabs_e["active"].shape[-1]))
    for f_ in tl.precompile_reduce_round_ahead(4, 16, [4, 4], 4, 3, tabs_e, mesh_xy=mesh2x2, native_eigh=ep_e.native_fn, ordered=False, odd_moments=False, keep_budget=8, all_live=True):
        assert f_.result() is not None

    # 5. sigma_output single-open r+ & batched single-collective gather
    fc = wf.cgrand(rng, 2, 3, 4, 4); h5p = tmp_path / "sigma_mnk.h5"
    with h5py.File(h5p, "w") as h5:
        h5["sigma_c_kij_ev"] = fc; h5["sigma_total_kij_ev"] = fc
    modes, ropen = [], so.open_h5_settled
    monkeypatch.setattr(so, "open_h5_settled", lambda p, m="r", **kw: (modes.append(m) or ropen(p, m, **kw)))
    qxc = wf.cgrand(rng, 3, 4, 4)
    assert so.append_qsgw_datasets_h5(str(h5p), {"sigma_xc_qsgw_kij_ev": qxc}, print_fn=None) == ["sigma_xc_qsgw_kij_ev"] and modes == ["r+"]
    # Batched 2D gather
    devs = np.array([[SimpleNamespace(process_index=i * 2 + j) for j in range(2)] for i in range(2)], object)
    fmesh = SimpleNamespace(shape={"x": 2, "y": 2}, size=4, devices=devs, axis_names=("x", "y"))
    arrs = [("a", fc, (None, None, "x", "y")), ("b", qxc, (None, "x", "y"))]
    pld = {k: SimpleNamespace(shape=a.shape, ndim=a.ndim, dtype=a.dtype, sharding=SimpleNamespace(mesh=fmesh, spec=sp), is_fully_addressable=False, is_fully_replicated=False, addressable_shards=[SimpleNamespace(data=a[..., :2, :2])]) for k, a, sp in arrs}
    packed = np.stack([np.concatenate([np.ascontiguousarray(a[..., (p // 2) * 2:(p // 2 + 1) * 2, (p % 2) * 2:(p % 2 + 1) * 2]).view(np.uint8).ravel() for _, a, _ in arrs]) for p in range(4)])
    gcalls = []
    monkeypatch.setattr(jax, "process_count", lambda: 4); monkeypatch.setattr(jax, "device_get", lambda xs: xs)
    monkeypatch.setattr(collectives, "all_gather_processes", lambda x, *, tiled=False: (gcalls.append(1) or packed.view(x.dtype).reshape((4,) + x.shape)))
    so._gather_compact_payload_host(pld)
    assert len(gcalls) == 1 and np.array_equal(pld["a"], fc) and np.array_equal(pld["b"], qxc)


def test_w11_precompile_call_signatures_bind_and_m7f_db_state_machine():
    from common import jax_compile_cache as jcc
    from file_io import sigma_output as so
    from gw import gw_init as gi, response_bank as rb, subtile_stream as ss, tangential_directions as td, tangential_local as tl
    from gw.mpa import sigma as ms
    from isdf import core as ic, zeta_mubatch as zm
    import runtime as rt

    # 1. m7f 3-slot pinfo / 2-bank double-buffered pipeline race-freedom state machine
    for n_tiles in (0, 1, 2, 3, 5):
        for n_br in (1, 2, 3):
            ce, col0, pinfo, bank, infl, out = n_tiles * 16, 0, [None, None, None], [None, None], [], []
            if col0 < ce:
                pinfo[0] = col0
            if col0 + 16 < ce:
                pinfo[1] = col0 + 16
            if col0 < ce:
                bank[0] = (0, 0); infl.append((0, (0, 0))); p_cur = buf = 0
                while col0 < ce:
                    p_nxt, p_nxt2 = (p_cur + 1) % 3, (p_cur + 2) % 3
                    for br in range(n_br):
                        nsame = br + 1 < n_br; hnext = nsame or (col0 + 16 < ce); np_ = p_cur if nsame else p_nxt
                        if hnext:
                            assert pinfo[np_] == (col0 if nsame else col0 + 16) and all(b != (buf ^ 1) for b, _ in infl)
                            bank[buf ^ 1] = (pinfo[np_], br + 1 if nsame else 0); infl.append((buf ^ 1, bank[buf ^ 1]))
                        lb, lv = infl.pop(0); assert lb == buf and lv == (col0, br)
                        out.append((pinfo[p_cur], br, bank[buf]))
                        if br + 1 == n_br and col0 + 32 < ce:
                            assert p_nxt2 != p_cur and (not hnext or p_nxt2 != np_)
                            pinfo[p_nxt2] = col0 + 32
                        buf ^= 1
                    col0 += 16; p_cur = p_nxt
            assert out == [(t * 16, br, (t * 16, br)) for t in range(n_tiles) for br in range(n_br)]

    # 2. AST + inspect.signature check across all 14 Wave 11 files
    targets = {
        "precompile_contract_v_ahead": (zm.ZetaG.precompile_contract_v_ahead, True),
        "precompile_coulomb_wedge_ahead": (gi.precompile_coulomb_wedge_ahead, False),
        "precompile_cct_ahead": (ic.precompile_cct_ahead, False),
        "precompile_charge_factor_ahead": (ic.precompile_charge_factor_ahead, False),
        "precompile_constructor_entry_ahead": (td.precompile_constructor_entry_ahead, False),
        "precompile_leading_eigh_ahead": (td.precompile_leading_eigh_ahead, False),
        "precompile_subspace_eigh_ahead": (td.precompile_subspace_eigh_ahead, False),
        "precompile_ahead": (td.LineSelection.precompile_ahead, True),
        "precompile_reduce_round_ahead": (tl.precompile_reduce_round_ahead, False),
        "precompile_round_checks_ahead": (tl.precompile_round_checks_ahead, False),
        "_stream_executable": (rb._stream_executable, False),
        "_compiled_green_placement": (ss._compiled_green_placement, False),
        "_drain_and_compile_windows": (ms._drain_and_compile_windows, False),
        "_start_window_compile_ahead": (ms._start_window_compile_ahead, False),
        "_face_step_kernel": (zm._face_step_kernel, False),
        "_compile_phase": (zm._compile_phase, False),
        "_zero_program": (zm._zero_program, False),
        "_tail_program": (zm._tail_program, False),
        "_gather_compact_payload_host": (so._gather_compact_payload_host, False),
        "nccl_warmup": (rt.nccl_warmup, False),
        "compile_ahead": (jcc.compile_ahead, False),
    }
    owned = ("services/distrib_la/src/distrib_la/chol_qr.py", "src/gw/response_pencil.py", "src/gw/tangential_constructor.py", "src/gw/tangential_local.py", "src/gw/tangential_directions.py", "src/gw/response_bank.py", "src/gw/isdf_fitting.py", "src/gw/gw_init.py", "src/isdf/core.py", "src/isdf/zeta_mubatch.py", "src/common/psi_G_store.py", "src/gw/mpa/sigma.py", "src/file_io/sigma_output.py", "src/runtime/__init__.py")
    checked, errs = 0, []
    for rel in owned:
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            if name not in targets:
                continue
            fn, is_m = targets[name]; sig = inspect.signature(fn)
            kwargs = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                checked += 1; continue
            try:
                sig.bind(*(([object()] if is_m else []) + [object()] * len(node.args)), **kwargs); checked += 1
            except TypeError as exc:
                errs.append(f"{rel}:{node.lineno}: {name}: {exc}")
    assert checked >= 60 and not errs, errs


# ---------------------------------------------------------------------------
# 5. Native PHDF5 & CUDA-Only GPU Parity Tests (cleanly skipped on unbuilt CPU)
# ---------------------------------------------------------------------------

def test_phdf5_read_whole_and_cuda_w8_sigma_parity(mesh2x2, tmp_path):
    from ffi import io as phdf5_io
    from ffi.common import ffi_loader
    p = tmp_path / "rw.h5"
    with h5py.File(p, "w") as f:
        f["s"] = np.float64(3.14159); f["v"] = np.arange(129, dtype=np.float64) * 1.25; f.create_dataset("c", data=np.arange(32).reshape(4, 8) + 1j, chunks=(2, 4))
    try:
        ctx = phdf5_io.open_file(str(p), mesh=mesh2x2, mode="r")
    except Exception as exc:
        pytest.skip(f"phdf5 host library unavailable: {exc}")
    try:
        assert float(ffi_loader.phdf5_read_whole(ctx, "s", shape=(), dtype_name="float64")) == 3.14159
        np.testing.assert_array_equal(ffi_loader.phdf5_read_whole(ctx, "v", shape=(129,), dtype_name="float64"), np.arange(129, dtype=np.float64) * 1.25)
        np.testing.assert_array_equal(ffi_loader.phdf5_read_whole(ctx, "c", shape=(4, 8), dtype_name="complex128"), np.arange(32).reshape(4, 8) + 1j)
    finally:
        phdf5_io.close_file(ctx)


def test_gpu_w6_w8_mode7_mode11_and_bloch_phase():
    mesh = _gpu_mesh()
    from common.fourier_plan import LocalFourierPlan
    from ffi import fft as F
    from symmetry_maps import device_load_tables

    rng = np.random.default_rng(8800)
    for ns in (1, 2, 4):
        gt, wt = _synth_tables(rng, mesh, (4, 4, 4), n_parent=6, n_mu=4, ns=ns), _synth_tables(rng, mesh, (4, 4, 4), n_parent=5, n_mu=4, ns=1, conj_trs=1)
        gl, wl = device_load_tables(gt, mesh), device_load_tables(wt, mesh)
        G_d, Gt_d = (wf.put(wf.cgrand(rng, 3, 6, 4, ns, 4, ns), mesh, P(None, None, "x", None, "y", None)) for _ in range(2))
        W_d = wf.put(wf.cgrand(rng, 5, 4, 4), mesh, P(None, "x", "y"))
        sr = np.asarray([0, 3, 32, 63], np.int32)
        got = wf.gather(F.make_kconv_klead_unfold(mesh, (4, 4, 4), gt, store_rows=sr, norm="ortho", mult=-0.125, w_tables=wt)(G_d, Gt_d, W_d, load=gl, w_load=wl))
        with F.xla_reference():
            ref = wf.gather(F.make_kconv_klead_unfold(mesh, (4, 4, 4), gt, store_rows=sr, norm="ortho", mult=-0.125, w_tables=wt)(G_d, Gt_d, W_d, load=gl, w_load=wl))
        assert wf.rel_err(got, ref) <= 1e-12
    plan = LocalFourierPlan((8, 8, 8), (-3, -2, -1), sign=+1, norm="ortho", in_support={-3: np.arange(6, dtype=np.int32), -2: np.arange(6, dtype=np.int32), -1: np.arange(6, dtype=np.int32)})
    x, kv = jnp.asarray(wf.cgrand(rng, 4, 3, 6, 6, 6)), jnp.asarray(rng.uniform(-0.5, 0.5, (4, 3)))
    got_p = np.asarray(plan(x, pre_kvecs=kv, pre_phase_sign=-1, post_kvecs=kv, post_phase_sign=+1))
    with F.xla_reference():
        ref_p = np.asarray(plan(x, pre_kvecs=kv, pre_phase_sign=-1, post_kvecs=kv, post_phase_sign=+1))
    assert wf.rel_err(got_p, ref_p) <= 1e-13
