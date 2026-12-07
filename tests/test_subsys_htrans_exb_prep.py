"""Consolidated HTransform, Exciton Bands, VNL, Dipole, Parallel Transport & PSP Prep Suite.

Absorbs 100% of unique behavioral, numerical, HLO, and I/O-count assertions from:
  - test_htransform_w4_fixes.py
  - test_w8_exb_htrans_prep.py
  - test_w10_htrans_exb.py
  - test_w10_vnl_overhaul.py
  - test_w11_ht_dipole_kinion.py
Plus Wave 12 Part 1 unit tests for psp.dft_scalars, retirement of psp.get_DFT_mtxels /
psp.finite_q_head_interp / solvers.pseudobands / symmetry_maps._compat / kin_ion_io.get_kin_ion_k,
and GATE pseudobands_v1_retired in psp.run_nscf.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from scipy.special import spherical_jn

import _wave_fixtures as wf
from _wave_fixtures import _cpu_disable_bands_gemm_ffi, mesh2x2  # noqa: F401

jax.config.update("jax_enable_x64", True)
ROOT = pathlib.Path(__file__).resolve().parents[1]
HSUITE = ROOT / "tests" / "hsuite"


def _while_body_collectives(hlo_text: str) -> list[str]:
    bad, in_w = [], False
    for line in hlo_text.splitlines():
        s = line.strip()
        if s.startswith("%") and s.endswith("{"):
            in_w = any(t in s for t in ("body", "cond", "while"))
        elif s == "}":
            in_w = False
        elif in_w and ("all-reduce(" in s or "all-gather(" in s or "all-reduce-start(" in s):
            bad.append(s)
    return bad


def _make_vnl_setup(*, nspinor: int = 1, soc: bool = False, n_atoms: int = 3, hermitian: bool = True, seed: int = 42, mixed_kinds: bool = False):
    from psp import vnl_ops

    rng = np.random.default_rng(seed)
    q_max, n_q = 12.0, 2401
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)
    B = np.array([[0.95, 0.12, -0.05], [0.08, 1.05, 0.04], [-0.03, 0.06, 0.90]])
    vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(B)))
    taus = rng.uniform(0.05, 0.95, (n_atoms, 3))
    channels, Gr, Gpr, Gppr, rbi, rl, rm, rtau, blocks = [], [], [], [], [], [], [], [], []

    def _add(l_v, alphas, Ef):
        bs = sum(g.shape[0] for g in Gr)
        Gr.append(np.stack([np.exp(-a * q * q) for a in alphas]))
        Gpr.append(np.stack([-2.0 * a * q * np.exp(-a * q * q) for a in alphas]))
        Gppr.append(np.stack([(4.0 * a * a * q * q - 2.0 * a) * np.exp(-a * q * q) for a in alphas]))
        ms = 2 * l_v + 1; Rch = len(alphas) * ms
        channels.append(vnl_ops.ChannelMeta(l=l_v, nbeta=len(alphas), msize=ms, R=Rch, tau=taus.copy(), E=np.asarray(Ef, np.complex128), beta_table_start=bs, natoms=n_atoms))
        for ia in range(n_atoms):
            rs = len(rbi)
            for ib in range(len(alphas)):
                for m in range(ms):
                    rbi.append(bs + ib); rl.append(l_v); rm.append(m); rtau.append(taus[ia])
            blocks.append((rs, rs + Rch, len(channels) - 1))

    # l=0
    E0 = np.zeros((2, 2, 2, 2), np.complex128)
    if nspinor == 1 or mixed_kinds:
        D0 = np.diag([1.3, -0.8]) if (nspinor == 2 or not mixed_kinds) else np.array([[1.3, 0.25], [0.25, -0.8]])
        E0[0, 0] = E0[1, 1] = D0
    else:
        M = wf.cgrand(rng, 4, 4); M = 0.5 * (M + M.conj().T) if hermitian else M
        for s1 in range(2):
            for s2 in range(2): E0[s1, s2] = M[2 * s1:2 * s1 + 2, 2 * s2:2 * s2 + 2]
    _add(0, [0.18, 0.35], E0)
    # l=1
    E1 = np.zeros((2, 2, 6, 6), np.complex128)
    if nspinor == 1 or mixed_kinds:
        Db = np.array([[0.9, 0.3], [0.3, -0.5]])
        for ib in range(2):
            for jb in range(2):
                for m in range(3): E1[0, 0, ib * 3 + m, jb * 3 + m] = E1[1, 1, ib * 3 + m, jb * 3 + m] = Db[ib, jb]
        if not hermitian: E1[0, 0, 0, 3] += 0.4j
    else:
        for ib in range(2):
            M = wf.cgrand(rng, 6, 6); M = 0.5 * (M + M.conj().T) if hermitian else M
            for s1 in range(2):
                for s2 in range(2): E1[s1, s2, ib * 3:(ib + 1) * 3, ib * 3:(ib + 1) * 3] = M[3 * s1:3 * s1 + 3, 3 * s2:3 * s2 + 3]
    _add(1, [0.22, 0.42], E1)
    # l=2
    E2 = np.zeros((2, 2, 10, 10), np.complex128)
    if nspinor == 1:
        for ib, d_ in enumerate([0.7, -0.4]):
            for m in range(5): E2[0, 0, ib * 5 + m, ib * 5 + m] = E2[1, 1, ib * 5 + m, ib * 5 + m] = d_
    else:
        M = wf.cgrand(rng, 20, 20); M = 0.5 * (M + M.conj().T) if hermitian else M
        for s1 in range(2):
            for s2 in range(2): E2[s1, s2] = M[10 * s1:10 * (s1 + 1), 10 * s2:10 * (s2 + 1)]
    _add(2, [0.28, 0.50], E2)

    setup = vnl_ops.VNLSetup(
        channels=channels, dq=dq, n_q=n_q, q_max=q_max,
        G_table=jnp.asarray(np.vstack(Gr)), Gp_table=jnp.asarray(np.vstack(Gpr)), Gpp_table=jnp.asarray(np.vstack(Gppr)),
        prefactor=float(4.0 * np.pi / np.sqrt(vol)), B=B, cell_volume=vol, total_R=sum(c.R * c.natoms for c in channels),
        nspinor=nspinor, soc=soc, E_super=None, E_compact=None, l_max=2,
        row_beta_idx=jnp.asarray(rbi, jnp.int32), row_l=jnp.asarray(rl, jnp.int32),
        row_m=jnp.asarray(rm, jnp.int32), row_tau=jnp.asarray(rtau), coupled_row_blocks=tuple(blocks),
    )
    setup.E_compact = vnl_ops.compact_vnl_coupling(setup)
    return setup


# ---------------------------------------------------------------------------
# 1. HTransform, fh_interp, bse_setup, SVQB, WS-FFT, Galerkin Cache & 10k-Band
# ---------------------------------------------------------------------------

def test_htransform_svqb_ws_fft_q_local_parseval_and_galerkin_cache(mesh2x2, tmp_path, monkeypatch):
    from bandstructure import bse_setup, fh_interp
    from bandstructure.production_report import HTransformProductionReport
    from common import ws_images
    from common.collectives import restore_from_host
    from ffi.fft import xla_reference
    from file_io import qp_wfn
    from file_io.slab_io import SlabIO
    from isdf.galerkin import GalerkinBasis, NodalInterp, galerkin_rank_record, read_galerkin_basis, write_galerkin_basis
    from runtime import aot_memory, tiles

    rng = np.random.default_rng(77)

    # 1. Zero jax.jit(lambda) AST check + traced (a,n,shift) single compile reuse
    for rel in ("src/bandstructure/htransform.py", "src/bandstructure/fh_interp.py", "src/bandstructure/bse_setup.py", "src/bandstructure/orbital.py", "src/bse/exciton_bands.py"):
        tree = ast.parse((ROOT / rel).read_text("utf-8"))
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Attribute) and n.func.attr == "jit") or (isinstance(n.func, ast.Name) and n.func.id == "jit")) and n.args and isinstance(n.args[0], ast.Lambda)]
    x_f = jnp.asarray(np.linspace(-2.5, 0.8, 32))
    for i, (a, n, sh) in enumerate([(1.2, 3.0, 1.0), (2.4, 3.0, 1.5), (0.7, 2.5, 0.9)]):
        fx, dfx = fh_interp.fun(a, n, sh, x_f), fh_interp.dfun(a, n, sh, x_f)
        rec, res = bse_setup._newton_inv_real(jnp.asarray([a, n, sh]), fx)
        assert float(res) <= 1e-12 and np.allclose(np.asarray(rec), np.asarray(x_f), atol=1e-11)
        if i == 0: c0 = (fh_interp._fun_jit._cache_size(), fh_interp._dfun_jit._cache_size(), bse_setup._newton_inv_real._cache_size())
        else: assert (fh_interp._fun_jit._cache_size(), fh_interp._dfun_jit._cache_size(), bse_setup._newton_inv_real._cache_size()) == c0

    # 2. H6 Null-safe 2-pass panel SVQB + top_block_eigh (rank-deficient, zero shoulder, 1e-12 range, zero geqr2 HLO)
    for r in (0, 1, 10, 36):
        A = np.zeros((2, 80, 36), np.complex128) if r == 0 else (wf.cgrand(rng, 2, 80, r) @ wf.cgrand(rng, 2, r, 36))
        Q = np.asarray(jax.jit(fh_interp._batched_svqb)(jnp.asarray(A)))
        G = np.swapaxes(Q.conj(), -1, -2) @ Q
        assert np.all(np.isfinite(Q)) and np.allclose(G @ G, G, atol=1e-13) and np.allclose(np.trace(G, axis1=-2, axis2=-1).real, np.full(2, float(r)), atol=1e-12)
    for e_phys in (-np.geomspace(1.5, 1e-4, 16), -np.concatenate([np.geomspace(1.5, 1e-5, 15), [0.0]]), -np.geomspace(1.5, 1e-12, 16)):
        Q0 = np.stack([np.linalg.qr(wf.cgrand(rng, 64, len(e_phys)))[0] for _ in range(3)])
        Kp = np.einsum("kni,i,kmi->knm", Q0, e_phys, Q0.conj()); Kp = 0.5 * (Kp + Kp.conj().swapaxes(-1, -2))
        X0p = np.concatenate([Q0 + 0.1 * wf.cgrand(rng, 3, 64, len(e_phys)), wf.cgrand(rng, 3, 64, 24 - len(e_phys)) * 0.1], 2)
        exe_tb = jax.jit(lambda k, x0: fh_interp.top_block_eigh(k, x0, (0, 12))).lower(jnp.asarray(Kp), jnp.asarray(X0p)).compile()
        hlo_tb = exe_tb.as_text().lower()
        assert "geqr2" not in hlo_tb and "geqrf" not in hlo_tb
        lam, V, _, res = exe_tb(jnp.asarray(Kp), jnp.asarray(X0p))
        assert float(res) <= fh_interp.TOP_BLOCK_TOL and np.allclose(np.asarray(lam)[:, :12], np.linalg.eigvalsh(Kp)[:, :12], atol=1e-12)

    # 3. WS-box-pruned 3D FFT (non-commensurate, shifted, alias wrap) + chunked pair_ws_embed
    lat = np.array([[6., 0., 0.], [-3., 5.2, 0.], [0.4, 0.3, 8.5]])
    for kg_c, fg, shf in (((3, 3, 1), (5, 5, 1), (0., 0., 0.)), ((4, 4, 1), (3, 3, 1), (0.17, -0.29, 0.)), ((3, 3, 2), (2, 4, 3), (-0.41, 0.19, 0.5))):
        im = ws_images.pair_ws_images(kg_c, lat, rng.random((6, 3)), 2 if kg_c[2] == 1 else 3)
        tb = ws_images.pair_ws_code_table(im); cd = jnp.asarray(ws_images.pair_ws_code(tb))
        XR = jnp.asarray(wf.cgrand(rng, tb["img"].shape[0], 6, 6))
        ref_w = np.asarray(ws_images.pair_ws_code_fourier(XR, tb, bse_setup.uniform_kgrid_frac(fg, shf), code=cd))
        got_w = np.asarray(ws_images.pair_ws_code_fourier_grid(XR, tb, fg, shf, code=cd))
        assert wf.rel_err(got_w, ref_w) <= 1e-12
    # Multi-chunk pair_ws_embed parity
    pa, pb = rng.random((9, 3)), rng.random((11, 3))
    im_e = dict(ws_images.pair_ws_images((2, 2, 2), np.diag([6., 5.5, 12.]), np.vstack([pa, pb]), 3), pos=pa)
    WR_e = wf.cgrand(rng, 9, 11, 2, 2, 2)
    with wf.patched(tiles, TILE_BYTES=8192):
        e_chunk = np.asarray(ws_images.pair_ws_embed(jnp.asarray(WR_e), im_e, (4, 4, 4), pos_b=pb))
    e_single = np.asarray(ws_images.pair_ws_embed(jnp.asarray(WR_e), im_e, (4, 4, 4), pos_b=pb))
    np.testing.assert_allclose(e_chunk, e_single, atol=1e-14)

    # 4. build_fH_R (Parseval, active_R on-device vs spilled, 2D SUMMA, backmap), hermitize_face, H3/H4 fused node_fourier & packed tail (0 int all-reduce, 0 while collectives)
    kgrid = (2, 2, 2); nk, nb, nb_keep, rank, t_car = 8, 6, 4, 16, 12
    C_np = np.stack([np.linalg.qr(wf.cgrand(rng, rank, nb))[0].T for _ in range(nk)])
    T_np = wf.cgrand(rng, nk, nb, t_car)
    E_np = np.sort(np.linspace(-2.0, -0.3, nb)[:, None] + 0.03 * rng.standard_normal((nb, nk)), axis=0)
    c_dev, t_dev, e_dev = wf.put(C_np, mesh2x2, P(None, None, "x")), wf.put(T_np, mesh2x2, P(None, None, "x")), wf.put_rep(E_np, mesh2x2)
    logs_p = []
    fH_d, params, f_eps, act_d = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh2x2, active_band_range=(0, nb_keep), keep_active_on_device=True, log_fn=logs_p.append)
    fH_s, _, _, act_s = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh2x2, active_band_range=(0, nb_keep), keep_active_on_device=False)
    fH_2d, _, _, act_2d = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh2x2, active_band_range=(0, nb_keep), keep_active_on_device=True, use_2d_summa=True)
    assert any("Parseval" in s for s in logs_p) and isinstance(act_d, jax.Array) and not isinstance(act_s, jax.Array)
    np.testing.assert_allclose(wf.gather(fH_d), wf.gather(fH_s), atol=1e-14)
    np.testing.assert_allclose(wf.gather(fH_2d), wf.gather(fH_d), atol=1e-13)
    np.testing.assert_allclose(wf.gather(act_d), wf.gather(restore_from_host(act_s)), atol=1e-14)
    np.testing.assert_allclose(wf.gather(act_2d), wf.gather(act_d), atol=1e-13)
    _, _, _, _, L1 = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh2x2, backmap=t_dev, use_2d_summa=False)
    _, _, _, _, L2 = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh2x2, backmap=t_dev, use_2d_summa=True)
    np.testing.assert_allclose(wf.gather(L2), wf.gather(L1), atol=1e-13)
    # hermitize_face zero all-gather + WS disk cache + admit_node_route analytic fast path + H3/H4 fused node_fourier & packed tail
    X_f = wf.put(wf.cgrand(rng, 2, rank, rank), mesh2x2, P(None, "x", "y"))
    h_ex = jax.jit(lambda x: fh_interp.hermitize_face(x, mesh2x2), out_shardings=NamedSharding(mesh2x2, P(None, "x", "y"))).lower(X_f).compile()
    assert "collective-permute" in h_ex.as_text() and "all-gather(" not in h_ex.as_text()
    B_n = NodalInterp(None, rng.random((rank, 3)), np.eye(3) * 8.0, 3, 1, rank_carrier=rank, n_targets=rank)
    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(tmp_path)); fh_interp._NODE_TABLES.clear()
    wt1 = fh_interp.node_pair_table(B_n, kgrid, mesh2x2)
    assert len(list((tmp_path / "ws_code_tables").glob("ws_*.npz"))) == 1
    fh_interp._NODE_TABLES.clear()
    with wf.patched(fh_interp, pair_ws_local_codes=lambda *a, **k: (_ for _ in ()).throw(AssertionError("missed WS disk cache"))):
        wt2 = fh_interp.node_pair_table(B_n, kgrid, mesh2x2)
    np.testing.assert_array_equal(wf.gather(wt1["code"]), wf.gather(wt2["code"]))
    # H3 stacked 2-component node_fourier + H4 zero int all-reduce & zero while-loop collectives
    q4 = wf.put_rep(rng.random((4, 3)) - 0.5, mesh2x2)
    mp_f = jax.jit(lambda q_, a_, b_, c_: fh_interp.node_fourier(q_, jnp.stack((a_, b_), 1), c_, wt1, mesh2x2, route="q-batched", hermitian=False))(q4, fH_d, act_d, wt1["code"])
    np.testing.assert_allclose(wf.gather(mp_f[:, 0]), wf.gather(jax.jit(lambda q_, a_, c_: fh_interp.node_fourier(q_, a_, c_, wt1, mesh2x2, route="q-batched", hermitian=False))(q4, fH_d, wt1["code"])), atol=1e-14)
    cols = wf.put_rep(fh_interp.start_columns(rank, nb), mesh2x2); fpd = wf.put_rep(np.array(params), mesh2x2); val4 = wf.put_rep(np.ones(4, bool), mesh2x2)
    k_act = fh_interp._kpath_batch_kernel(mesh2x2, "q-batched", kgrid, wt1, nb, nb_keep, use_active=True, active_on_device=True, n_qp_corrected=nb_keep, return_coeffs=False)
    exe_a = k_act.lower(q4, fH_d, act_d, wt1["code"], c_dev, cols, fpd, val4).compile()
    hlo_a = exe_a.as_text()
    assert _while_body_collectives(hlo_a) == [] and not [ln for ln in hlo_a.splitlines() if "all-reduce(" in ln and re.search(r"\b[us](32|64)\b", ln)]
    # admit_node_route analytic fast path skips agreed_chunk
    with wf.patched(aot_memory, agreed_chunk=lambda *a, **k: (_ for _ in ()).throw(AssertionError("skip"))):
        rt, fn_r = fh_interp.admit_node_route("an_fast", lambda _: jax.jit(lambda v: v * 2.0), (wf.put_rep(np.ones(4), mesh2x2),), rank=16, mesh_xy=mesh2x2, cache_key=("an_k", 1), analytic_bytes=1024.0)
        assert rt == "q-batched" and fh_interp.admit_node_route("an_fast", lambda _: jax.jit(lambda v: v * 2.0), (wf.put_rep(np.ones(4), mesh2x2),), rank=16, mesh_xy=mesh2x2, cache_key=("an_k", 1), analytic_bytes=1024.0)[1] is fn_r

    # 5. bse_setup uniform non-commensurate shifted grid == explicit q_list & q-batched vs face + zero loop collectives
    c_sh = NamedSharding(mesh2x2, P(None, None, ("x", "y")))
    c1 = wf.put(np.eye(rank, dtype=np.complex128)[None, :5], mesh2x2, c_sh.spec)
    b1 = NodalInterp(c1, np.zeros((rank, 3)), np.eye(3) * 5.0, 3, 1, target=wf.put(wf.cgrand(rng, 1, 5, 12), mesh2x2, c_sh.spec), target_frac=np.zeros((12, 3)))
    e1 = wf.put_rep(np.arange(-3.0, 2.0)[:, None], mesh2x2); q_ex = bse_setup.uniform_kgrid_frac((2, 2, 2), (0.1, -0.2, 0.0))
    with xla_reference():
        og = bse_setup.compute_wfns_fi(ctilde=c1, B_at_mu=b1, enk_sigma=e1, kgrid_co=(1, 1, 1), kgrid_fine=(2, 2, 2), kgrid_shift=(0.1, -0.2, 0.0), band_window_fi=(0, 3), mesh_xy=mesh2x2, batch_size=8, return_coeffs=True)
        oe = bse_setup.compute_wfns_fi(ctilde=c1, B_at_mu=b1, enk_sigma=e1, kgrid_co=(1, 1, 1), q_list=q_ex, band_window_fi=(0, 3), mesh_xy=mesh2x2, batch_size=4, return_coeffs=True, use_low_mem_eigh=True)
    np.testing.assert_allclose(wf.gather(og.enk_full), wf.gather(oe.enk_full), atol=1e-12)

    # 6. H1/H2 lean read_galerkin_basis + galerkin_basis_cache_path + resolve_qp_hamiltonian_state SlabIO + H5 report timings
    assert fh_interp.galerkin_basis_cache_path(str(tmp_path), (0, 20)) == str(tmp_path / fh_interp.GALERKIN_BASIS_FILE)
    n_idx, c_idx = np.column_stack([np.arange(8), np.zeros(8), np.zeros(8)]).astype(np.int64), np.column_stack([np.arange(12), np.zeros(12), np.zeros(12)]).astype(np.int64)
    wfn_g = SimpleNamespace(energies=np.zeros((1, 4, 4)), kpoints=np.zeros((4, 3)), nelec=2, nspinor=1, nbands=4, avec=np.eye(3), alat=10.0, path=None)
    meta_g = SimpleNamespace(nk_tot=4, nspinor=1, fft_grid=(8, 8, 8), kgrid=(2, 2, 1), sys_dim=3)
    bi = GalerkinBasis(ctilde=wf.put(wf.cgrand(rng, 4, 4, 8), mesh2x2, c_sh.spec), basis_at_nodes=NodalInterp(wf.put(wf.cgrand(rng, 4, 4, 8), mesh2x2, c_sh.spec), n_idx / 8.0, np.eye(3) * 10.0, 3, 1, target=wf.put(wf.cgrand(rng, 4, 4, 12), mesh2x2, c_sh.spec), target_frac=c_idx / 8.0), rank_physical=8, band_range=(0, 4), node_indices=tuple(map(tuple, n_idx.tolist())), loewdin=wf.put(wf.cgrand(rng, 4, 4, 4), mesh2x2, P(None, "x", "y")), node_weights=(1.0,) * 8, metric_eps=1e-3, refit_rcond=1e-3, n_orbits=2, fit_seconds=0.1)
    gh5 = tmp_path / "galerkin_dft.h5"
    write_galerkin_basis(gh5, bi, wfn=wfn_g, meta=meta_g, centroid_indices=c_idx, bispinor=False, refit_rcond=1e-3, mesh_xy=mesh2x2)
    slabs, orig_rs = [], SlabIO.read_slab
    with patch.object(SlabIO, "read_slab", lambda self, name, *a, **kw: (slabs.append(name), orig_rs(self, name, *a, **kw))[1]):
        bl = read_galerkin_basis(gh5, wfn=wfn_g, meta=meta_g, centroid_indices=c_idx, node_indices=n_idx, band_range=(0, 4), bispinor=False, refit_rcond=1e-3, mesh_xy=mesh2x2, need_backmap=False, ctilde_spec=P(None, None, "x"))
    assert slabs == ["galerkin_ctilde"] and bl.loewdin is None and bl.basis_at_nodes.nodal is None and fh_interp.compact_galerkin_state(bl.ctilde, mesh2x2, log_fn=lambda *_: None) is bl.ctilde
    # resolve_qp_hamiltonian_state SlabIO & non-unitary refusal
    U_qp = np.stack([np.linalg.qr(wf.cgrand(rng, 4, 4))[0] for _ in range(nk)])
    kp_c = np.stack(np.meshgrid(np.arange(2) / 2, np.arange(2) / 2, np.arange(2) / 2, indexing="ij"), -1).reshape(-1, 3)
    rh5 = tmp_path / "qp_rot.h5"
    with h5py.File(rh5, "w") as hf:
        hf["U_mnk"] = U_qp; hf["E_qp_nk_rydberg"] = E_np[:4].T + 0.05; hf["band_range"] = np.array([0, 4], np.int64)
        hf["kpoints_crys"] = kp_c; hf["kgrid"] = np.array(kgrid, np.int64); hf["kirr_to_kfull"] = np.arange(nk, dtype=np.int64)
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)
    monkeypatch.setattr(qp_wfn, "authenticate_qp_rotations_source_wfn", lambda *a, **k: None)
    m1 = wf.mesh_1x1()
    cq2, eq2, _ = fh_interp.resolve_qp_hamiltonian_state(basis=SimpleNamespace(ctilde=c_dev, band_range=(0, nb)), enk_sigma=e_dev, sym=SimpleNamespace(unfolded_kpts=kp_c), meta=SimpleNamespace(kgrid=kgrid), wfn=SimpleNamespace(nelec=2), wfn_path="WFN.h5", qp_rotations_file=str(rh5))
    cq1, eq1, _ = fh_interp.resolve_qp_hamiltonian_state(basis=SimpleNamespace(ctilde=wf.put_rep(C_np, m1), band_range=(0, nb)), enk_sigma=wf.put_rep(E_np, m1), sym=SimpleNamespace(unfolded_kpts=kp_c), meta=SimpleNamespace(kgrid=kgrid), wfn=SimpleNamespace(nelec=2), wfn_path="WFN.h5", qp_rotations_file=str(rh5))
    np.testing.assert_allclose(wf.gather(cq2), wf.gather(cq1), atol=1e-13)
    with h5py.File(rh5, "a") as hf: hf["U_mnk"][0, 0, 0] += 0.25
    with pytest.raises(ValueError, match="not unitary"):
        fh_interp.resolve_qp_hamiltonian_state(basis=SimpleNamespace(ctilde=c_dev, band_range=(0, nb)), enk_sigma=e_dev, sym=SimpleNamespace(unfolded_kpts=kp_c), meta=SimpleNamespace(kgrid=kgrid), wfn=SimpleNamespace(nelec=2), wfn_path="WFN.h5", qp_rotations_file=str(rh5))
    # H5 timing table
    buf = []
    rep_h = HTransformProductionReport.__new__(HTransformProductionReport)
    recs = [{"name": n_, "inclusive": v_} for n_, v_ in [("ht.ws_code_table", 0.15), ("ht.kpath_prep", 0.12), ("ht.kpath_loop", 0.50)]]
    with patch("common.production_report.ProductionReport.timings", lambda self, st, wall: buf.extend(st)):
        rep_h.timings(recs, wall=0.77)
    by_label = {r[0]: r[1] for r in buf}
    assert by_label["Wigner-Seitz pair table"] == pytest.approx(0.15) and by_label["k-path setup & Fourier transform"] == pytest.approx(0.12)


# ---------------------------------------------------------------------------
# 2. Orbital, vq_interp, bse_io & Exciton Bands Dedup / Warm-Start / Gate Stats
# ---------------------------------------------------------------------------

def test_orbital_vq_interp_bse_io_and_exciton_bands_warm_start(mesh2x2, monkeypatch):
    from bandstructure import fh_interp, orbital
    from bse import bse_io, vq_interp
    import common.wfn_transforms as wt
    from ffi.fft import xla_reference
    with xla_reference():
        from bse import exciton_bands as exb
    import gw.v_q_g_flat as vgf
    import isdf.core as isdf_core
    import isdf.galerkin as isdf_gal
    from psp.orbital_response import orbital_moments
    from symmetry_maps import unfold_file_wedge_polar_matrix

    rng = np.random.default_rng(55)

    # 1. orbital: Pauli, character mask, operator_diagonals, totals cache, batched path + grid_moments + path_orbital_moments streaming
    psi_s = wf.cgrand(rng, 5, 2, 17)
    np.testing.assert_array_equal(np.asarray(orbital._apply_spin(jnp.asarray(psi_s), None, None, None)), np.einsum("ast,ntg->nsga", orbital.PAULI, psi_s))
    assert orbital._character_table([(0, "Fe", "3d", 2), (1, "O", "2p", 1)], ["Fe:d", "p"]).dtype == np.float64
    ops_d = wf.cgrand(rng, 3, 4, 12, 12)
    np.testing.assert_allclose(wf.gather(orbital.operator_diagonals(wf.put(ops_d, mesh2x2, P(None, None, "x", "y")), 10, mesh2x2)), np.diagonal(ops_d, axis1=2, axis2=3)[:, :, :10].real, atol=1e-15)
    # 1-component streaming path_orbital_moments parity with TRS
    kgrid = (2, 2, 1); nk, nb, rank = 4, 4, 12
    C_o = np.stack([np.linalg.qr(wf.cgrand(rng, rank, nb))[0].T for _ in range(nk)])
    c_dev = wf.put(C_o, mesh2x2, P(None, None, "x"))
    B_o = isdf_gal.NodalInterp(wf.put(np.zeros((nk, nb, rank), np.complex128), mesh2x2, P(None, None, ("x", "y"))), rng.random((rank, 3)), np.diag([5., 5., 10.]), 3, 1)
    par_o = np.stack([[0.5 * (a + a.conj().T) for a in (wf.cgrand(rng, nb, nb) for _ in range(3))] for _ in range(2)])
    R_l = np.stack([np.eye(3), np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), -np.diag([1., -1., 1.])])
    sym_o = SimpleNamespace(nk_red=2, nk_tot=nk, sym_mats_k=np.zeros((3, 3, 3)), irr_idx_k=np.array([0, 1, 1, 0], np.int32), sym_idx_k=np.array([0, 0, 1, 2], np.int32), cartesian_action=lambda rows, axial, time_odd: R_l[np.asarray(rows)])
    kp_o, pc_o, ep_o = rng.random((4, 3)) - 0.5, wf.put(wf.cgrand(rng, 4, rank, nb), mesh2x2, P(("x", "y"), None, None)), np.sort(rng.uniform(-1., 1., (4, nb)), 1)
    got_m = orbital.path_orbital_moments(par_o, sym_o, slice(0, nb), c_dev, pc_o, kp_o, kgrid, mesh2x2, ep_o, 1e-6, B_at_mu=B_o)
    vp_r = wf.gather(orbital.interpolate_band_operator(wf.put_rep(np.moveaxis(unfold_file_wedge_polar_matrix(sym_o, par_o), 1, 0), mesh2x2), c_dev, pc_o, kp_o, kgrid, mesh2x2, B_at_mu=B_o))[:4]
    np.testing.assert_allclose(got_m, np.asarray(orbital_moments(vp_r, ep_o, deps_tol_ry=1e-6)[0]), atol=1e-12)

    # 2. vq_interp: build_cq O(Nk log Nk) FFT parity, refit_vq_batch 1x sweep, _refit_batched_z_kernel, prepare_coarse, bse_io pair kernels
    kg_c = np.array([3, 2, 1], np.int64); nq_c = 6
    coords = np.stack(np.meshgrid(np.arange(3), np.arange(2), [0], indexing="ij"), -1).reshape(-1, 3)[rng.permutation(nq_c)]
    qfr = coords / kg_c[None] + np.array([0.17, -0.23, 0.0])[None]
    psi_c = wf.cgrand(rng, nq_c, 5, 2, 12)
    Rall = np.array([[rx, ry, rz] for rx in range(3) for ry in range(2) for rz in range(1)])
    EqR = np.exp(2j * np.pi * (qfr @ (((Rall + kg_c // 2) % kg_c) - kg_c // 2).T))
    PR = np.einsum("kR,kavmb->Ravmb", EqR, np.einsum("kmna,knbr->karmb", psi_c.conj().transpose(0, 3, 1, 2), psi_c))
    ref_cq = np.einsum("qr,rvm->qmv", EqR.conj() / nq_c, np.einsum("ravmb,ravmb->rvm", PR.conj(), PR))
    with xla_reference():
        got_cq = wf.gather(vq_interp.build_cq({"nk": nq_c, "nq": nq_c, "nb": 5, "ns": 2, "n_mu": 12, "kgrid": kg_c, "qfr": qfr, "psi": wf.put(psi_c, mesh2x2, P(None, None, None, ("x", "y")))}, mesh2x2))
    assert wf.rel_err(got_cq, ref_cq) <= 1e-13
    # _refit_batched_z_kernel + bse_io pair kernels
    bc, pn, cm, X4 = jnp.asarray(wf.cgrand(rng, 12, 32)), jnp.asarray(wf.cgrand(rng, 4, 3, 32)), jnp.asarray(wf.cgrand(rng, 3, 4, 12, 5)), jnp.asarray(wf.cgrand(rng, 3, 4, 5, 3, 8))
    pm_f, zp_f = vq_interp._refit_chunk_kernels(4, 5, 2, 8, 12, 3, 16)
    np.testing.assert_allclose(np.asarray(vq_interp._refit_batched_z_kernel(4, 5, 2, 8, 12, 3, 16, stored=False)(cm, bc, pn, X4)), np.asarray(jnp.stack([zp_f(pm_f(cm[j], bc), pn, X4[j]) for j in range(3)])), atol=1e-13)
    X_i, Y_i = wf.put(wf.cgrand(rng, 3, 6, 6, 4), mesh2x2, P(None, "x", "y", None)), wf.put(wf.cgrand(rng, 3, 6, 6, 4), mesh2x2, P(None, "x", "y", None))
    bx_, by_ = wf.gather(bse_io._pad_max_pair_fn(mesh2x2, 4, 4)(X_i, Y_i))
    assert np.isclose(bx_, float(wf.gather(bse_io._pad_max_fn(mesh2x2, 4, 4)(X_i)))) and bse_io._bgw_slab_pair_fn(Mesh(mesh2x2.devices, mesh2x2.axis_names), 4, 6) is bse_io._bgw_slab_pair_fn(mesh2x2, 4, 6)

    # 3. exciton_bands: gate_stats, _take_rows, build_pair_stacks, (Q+k) & star-Q dedup, --no-plot, hybrid warm-start H2- negative-gap no-trapping
    A_g, B_g = wf.cgrand(rng, 6, 4, 2, 8), wf.cgrand(rng, 6, 4, 2, 8)
    eA = np.sort(rng.standard_normal((6, 4)), 1); eB = eA + 0.002 * rng.standard_normal((6, 4))
    _, _, G_g = exb._gate_stats_on_device(wf.put_rep(eA, mesh2x2), wf.put_rep(eB, mesh2x2), wf.put(A_g, mesh2x2, P(None, None, None, "x")), wf.put(B_g, mesh2x2, P(None, None, None, "x")), 4, mesh2x2)
    An, Bn = A_g / np.sqrt(np.sum(np.abs(A_g) ** 2, (2, 3), keepdims=True)), B_g / np.sqrt(np.sum(np.abs(B_g) ** 2, (2, 3), keepdims=True))
    np.testing.assert_allclose(wf.gather(G_g), np.einsum("kasm,kbsm->kab", An.conj(), Bn), atol=1e-13)
    ps5 = wf.cgrand(rng, 3, 6, 4, 2, 8); cX5, cY5, _ = exb._take_rows([0, 1, 2, 1], wf.put(ps5, mesh2x2, P(None, None, None, None, "x")), wf.put(ps5, mesh2x2, P(None, None, None, None, "y")), wf.put_rep(rng.standard_normal((3, 6, 4)), mesh2x2), None)
    assert cX5.sharding.is_equivalent_to(NamedSharding(mesh2x2, P(None, None, None, None, "x")), 5) and np.array_equal(wf.gather(cX5), ps5[[0, 1, 2, 1]])
    k_f2 = np.stack(np.meshgrid(np.arange(2) / 2, np.arange(2) / 2, [0.], indexing="ij"), -1).reshape(-1, 3)
    qu, inv = exb._dedup_path_q_list(np.array([[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.], [1., 0., 0.]]), k_f2)
    assert qu.shape == (4, 3)
    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.int64); eye3 = np.eye(3, dtype=np.int64)
    sym_sq = SimpleNamespace(sym_mats_k=np.stack([eye3, rot90, -eye3, -rot90]), active_symmetry_rows=np.arange(4))
    u_sq, inv_sq = exb.dedup_star_qpath(np.array([[0., 0., 0.], [0.25, 0., 0.], [0., 0.25, 0.], [-0.25, 0., 0.], [0.25, 0.25, 0.]]), sym=sym_sq, kgrids=[(4, 4, 1)])
    assert list(u_sq) == [0, 1, 4] and inv_sq[1] == inv_sq[2] == inv_sq[3]
    assert exb.build_parser().parse_args(["-i", "d.in", "--no-plot"]).no_plot is True
    assert exb.WARM_START_MAX_DQ == pytest.approx(0.15) and exb.WARM_START_MIN_OVERLAP == pytest.approx(0.85)
    # Hybrid warm-start: full-rank orthonormality, overlap<0.85 fallback, negative-gap 2-sector no-trapping
    m1 = wf.mesh_1x1(); bsh1 = NamedSharding(m1, P(None, "x", "y", None))
    c_p = np.stack([np.linalg.qr(wf.cgrand(rng, 24, 2))[0].T.reshape(2, 2, 12) for _ in range(4)])
    X0c = np.linalg.qr(wf.cgrand(rng, 16, 10))[0].T.reshape(10, 2, 2, 4)
    tk = exb._transport_warm_subspace_kernel(m1, 2, 2, n_eig=2, n_solve=10, n_random=5, out_sharding=bsh1)
    Xh = wf.gather(tk(wf.put(X0c, m1, bsh1.spec), wf.put(c_p, m1, P(None, None, None, "x")), wf.put(c_p, m1, P(None, None, None, "x")), wf.put(X0c, m1, bsh1.spec)))
    np.testing.assert_allclose(Xh.reshape(10, -1).conj() @ Xh.reshape(10, -1).T, np.eye(10), atol=1e-13)
    # 2-sector negative-gap TDA crossing
    pc_p, pv_p = np.zeros((4, 4, 2, 1, 8), np.complex128), np.zeros((4, 2, 1, 8), np.complex128)
    pc_p[:, :, 0, 0, :4] = 0.5; pc_p[:, :, 1, 0, 4:] = 0.5; pv_p[:, 0, 0, :4] = 0.5; pv_p[:, 1, 0, 4:] = 0.5
    ec_p = np.zeros((4, 4, 2)); ec_p[0, :, 0] = -0.10; ec_p[0, :, 1] = 0.05; ec_p[1:, :, 0] = -0.04; ec_p[1:, :, 1] = -0.16
    ev_p = np.full((4, 2), 0.02); V_p = np.broadcast_to(0.01 * np.eye(8, dtype=np.complex128), (4, 8, 8)).copy()
    WR_p = np.zeros((8, 8, 2, 2, 1), np.complex128); WR_p[:, :, 0, 0, 0] = 0.02 * np.eye(8)
    Wq0_p = np.fft.fftn(WR_p, axes=(2, 3, 4), norm="ortho")[:, :, 0, 0, 0]
    ops_h = (wf.put(pc_p, m1, P(None, None, None, None, "x")), wf.put(pc_p, m1, P(None, None, None, None, "y")), wf.put_rep(ec_p, m1), wf.put(V_p, m1, P(None, "x", "y")), wf.put(pv_p, m1, P(None, None, None, "x")), wf.put(pv_p, m1, P(None, None, None, "y")), wf.put_rep(ev_p, m1), wf.put(WR_p, m1, P("x", "y", None, None, None)))
    qp_s = np.array([[0., 0., 0.], [0.05, 0., 0.], [0.10, 0., 0.], [0.15, 0., 0.]])
    with xla_reference():
        ev_c = wf.gather(exb.build_path_solver_davidson(m1, 2, 2, 1, 2, 2, 2, 2, n_eig=1, max_iter=80, tol_mev=1e-4, W_q0=Wq0_p, warm_start=False, Qpath=qp_s)(*ops_h)[0]) * exb.RY2EV
        ev_w = wf.gather(exb.build_path_solver_davidson(m1, 2, 2, 1, 2, 2, 2, 2, n_eig=1, max_iter=80, tol_mev=1e-4, W_q0=Wq0_p, warm_start=True, Qpath=qp_s)(*ops_h)[0]) * exb.RY2EV
    np.testing.assert_allclose(ev_w, ev_c, atol=1e-9)
    assert float(ev_w[1, 0]) < float(ev_w[0, 0]) - 0.5


# ---------------------------------------------------------------------------
# 3. VNL Overhaul, Solid Harmonics, Radial/Cubic Tables, Sweep & Dense H
# ---------------------------------------------------------------------------

def test_vnl_overhaul_eigts_solid_harmonics_sweep_radial_ionic_and_dense_h(mesh2x2):
    import distrib_la
    from common.bispinor_init import HALFALPHA
    from common.collectives import single_device_mesh
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from common.mtxel_sweep import Operator, SweepGeometry, _step_bytes, dipole_operator, sweep_matrix_elements, uniform_gauge_operator, vnl_operator, vnl_velocity_operator
    from ffi.fft import xla_reference
    from psp import dft_operators, vnl_ops
    from psp.ionic_gspace import _interp_uniform_cubic_1d, build_fft_G_data, build_ionic_and_core
    from psp.pseudos import load_pseudopotentials
    from psp.radial.radial_jax import interp_uniform_jax, spherical_hankel_table_jax, spherical_hankel_table_multi_l_jax, spherical_jn_jax
    from psp.radial.solid_harmonics import all_solid_harmonics, all_solid_harmonics_and_grad
    from psp.radial_tables import build_all_tables
    from psp.species import extract_species
    from wfn_loader import WfnLoader

    rng = np.random.default_rng(101)

    # 1. 1D eigts1/2/3 (in-bounds & OOB fallback) + JVP + analytic solid harmonics & grad (l<=3)
    s1 = _make_vnl_setup(nspinor=1, n_atoms=4, seed=101)
    kv, dk = jnp.asarray([0.17, -0.29, 0.41]), jnp.asarray([0.3, -0.7, 0.5])
    G_in = jnp.asarray(rng.integers(-6, 7, (32, 3)), jnp.int32)
    G_oob = jnp.concatenate([G_in, jnp.asarray([[500, -400, 300]], jnp.int32)])
    for Gi in (G_in, G_oob):
        p1, dp1 = jax.jvp(lambda k: vnl_ops._atom_phase_factors(k, Gi, Gi.astype(jnp.float64) + k[None], s1.atom_tau, s1.eigts_x, s1.eigts_y, s1.eigts_z, eigts_half=s1.eigts_half), (kv,), (dk,))
        p2, dp2 = jax.jvp(lambda k: jnp.exp(-2j * jnp.pi * ((Gi.astype(jnp.float64) + k[None]) @ s1.atom_tau.T)).T, (kv,), (dk,))
        np.testing.assert_allclose(np.asarray(p1), np.asarray(p2), atol=1e-14)
        np.testing.assert_allclose(np.asarray(dp1), np.asarray(dp2), atol=1e-13)
    K_sp = jnp.asarray(np.vstack([[[0., 0., 0.], [1.5, 0., 0.], [0., -2.3, 0.], [0., 0., 0.7]], rng.normal(size=(16, 3))]))
    for lm in (0, 1, 2, 3):
        Sa, dSa = all_solid_harmonics_and_grad(K_sp, l_max=lm)
        np.testing.assert_allclose(np.asarray(Sa), np.asarray(all_solid_harmonics(K_sp, l_max=lm)), atol=1e-14)
        for a in range(3):
            _, dSj = jax.jvp(lambda x: all_solid_harmonics(x, l_max=lm), (K_sp,), (jnp.zeros_like(K_sp).at[:, a].set(1.0),))
            np.testing.assert_allclose(np.asarray(dSa[a]), np.asarray(dSj), atol=1e-14)

    # 2. dZ_phase cancellation + CompactVNLCoupling fast paths (mixed/non-Hermitian/rns/between-G-carriers)
    for ns_, mx_, hm_ in ((1, False, True), (2, True, True), (2, False, False)):
        st = _make_vnl_setup(nspinor=ns_, soc=(ns_ == 2), n_atoms=3, hermitian=hm_, mixed_kinds=mx_, seed=401 + ns_)
        assert st.E_super is None
        Ed = vnl_ops.build_dense_E_super(st); Ec = st.E_compact
        assert Ec.is_hermitian == hm_
        kd_n = vnl_ops.build_vnl_kdata_traced(kv, G_in, st, compute_dZ=True, include_phase_deriv=False)
        kd_y = vnl_ops.build_vnl_kdata_traced(kv, G_in, st, compute_dZ=True, include_phase_deriv=True)
        psi_v = jnp.asarray(wf.cgrand(rng, 6, ns_, 32))
        cd = vnl_ops.projector_coefficients_stacked(psi_v, kd_n.Z_dZ)
        np.testing.assert_allclose(np.asarray(vnl_ops.apply_projector_coupling(cd, Ec)), np.asarray(vnl_ops.apply_projector_coupling(cd, Ed)), atol=1e-13)
        np.testing.assert_allclose(np.asarray(jnp.swapaxes(vnl_ops.apply_projector_coupling_rns(jnp.swapaxes(cd, -1, -2), Ec), -1, -2)), np.asarray(vnl_ops.apply_projector_coupling(cd, Ed)), atol=1e-13)
        np.testing.assert_allclose(np.asarray(vnl_ops.vnl_velocity_matrix(psi_v, kd_n.Z, kd_n.dZ, Ec)), np.asarray(vnl_ops.vnl_velocity_matrix(psi_v, kd_y.Z, kd_y.dZ, Ed)), atol=1e-13)
        np.testing.assert_allclose(np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi_v, kd_n.Z, kd_n.dZ, Ec)), np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi_v, kd_y.Z, kd_y.dZ, Ed)), atol=1e-13)
    # Hoisted _apply_vnl_derivatives_between_g_carriers (order 0 & 2)
    s2 = _make_vnl_setup(nspinor=2, soc=True, n_atoms=2, mixed_kinds=True, seed=650)
    Gt = jnp.asarray(rng.integers(-3, 4, (28, 3)), jnp.int32)
    ms, mt = jnp.ones(32).at[-2:].set(0.0), jnp.ones(28).at[-2:].set(0.0)
    ps2 = jnp.asarray(wf.cgrand(rng, 4, 2, 32) * np.asarray(ms)[None, None])
    r2 = vnl_ops._apply_vnl_derivatives_between_g_carriers(ps2, G_in, Gt, kv, s2, ms, mt, derivative_order=2, projector_row_chunk=12, g_chunk=16)
    Zs, dZs, _ = vnl_ops._projector_derivatives_cartesian_rows(kv, G_in, s2, s2.row_beta_idx, s2.row_l, s2.row_m, s2.row_tau, ms, jnp.ones(s2.total_R), derivative_order=2)
    Zt, dZt, _ = vnl_ops._projector_derivatives_cartesian_rows(kv, Gt, s2, s2.row_beta_idx, s2.row_l, s2.row_m, s2.row_tau, mt, jnp.ones(s2.total_R), derivative_order=2)
    E2d = vnl_ops.build_dense_E_super(s2)
    d0 = jnp.einsum("stij,jtn->isn", E2d, jnp.einsum("rg,nsg->rsn", Zs.conj(), ps2))
    d1 = jnp.einsum("stij,ajtn->aisn", E2d, jnp.einsum("arg,nsg->arsn", dZs.conj(), ps2))
    np.testing.assert_allclose(np.asarray(r2.gamma_cart_ket), np.asarray(jnp.einsum("arg,rsn->ansg", dZt, d0) + jnp.einsum("rg,arsn->ansg", Zt, d1)), atol=1e-13)

    # 3. 2D mtxel_sweep (VNL + dipole + single-p-sweep + uniform_gauge_operator separable) + _step_bytes + stacked finite-q overlap
    nk_s, nb_s, ng_s = 2, 8, 20
    kvs = rng.uniform(-0.3, 0.3, (nk_s, 3)); gvs = rng.integers(-3, 4, (nk_s, ng_s, 3)).astype(np.int32)
    gm = np.ones((nk_s, ng_s)); gm[:, -2:] = 0.0
    psi_2 = wf.cgrand(rng, nk_s, nb_s, 2, ng_s) * gm[:, None, None]
    geom2 = SweepGeometry(mesh=mesh2x2, fft_grid=(8, 8, 8), ngkmax=ng_s, nb=nb_s, ns=2, nk=nk_s, cell_volume=s2.cell_volume)
    p2_sh = wf.put(psi_2, mesh2x2, P(None, ("x", "y"), None, None))
    Hv, Vv, Vd = sweep_matrix_elements(p2_sh, geom=geom2, operator=(vnl_operator(geom2, s2), vnl_velocity_operator(geom2, vnl_setup=s2), dipole_operator(geom2, bvec=s2.B, blat=1.0, vnl_setup=s2)), gvecs=gvs, gmask=gm, box_index=None, kvecs=kvs)
    assert Vd.sharding == NamedSharding(mesh2x2, P(None, None, "x", "y"))
    kd0 = vnl_ops.build_vnl_kdata_traced(jnp.asarray(kvs[0]), jnp.asarray(gvs[0]), s2, compute_dZ=True)
    np.testing.assert_allclose(wf.gather(Vv)[0], np.asarray(vnl_ops.vnl_velocity_matrix(jnp.asarray(psi_2[0]), kd0.Z * gm[0][None], kd0.dZ * gm[0][None, None], s2.E_compact)), atol=1e-13)
    # Separable uniform_gauge_operator (ns=4)
    psi_4 = wf.cgrand(rng, nk_s, nb_s, 4, ng_s) * gm[:, None, None]
    geom4 = SweepGeometry(mesh=mesh2x2, fft_grid=(8, 8, 8), ngkmax=ng_s, nb=nb_s, ns=4, nk=nk_s, cell_volume=s2.cell_volume)
    op_ug = uniform_gauge_operator(geom4, bvec=s2.B, blat=1.0, vnl_setup=s2, include_contact=False, kinetic_balance_lift="raw")
    assert op_ug.coeffs is not None and op_ug.apply is None
    got_ug = wf.gather(sweep_matrix_elements(wf.put(psi_4, mesh2x2, P(None, ("x", "y"), None, None)), geom=geom4, operator=op_ug, gvecs=gvs, gmask=gm, box_index=None, kvecs=kvs))
    al0 = jnp.stack([gamma_apply(jnp.asarray(psi_4[0]), *gamma_perm_phase(m), axis=1) for m in (1, 2, 3)])
    np.testing.assert_allclose(got_ug[0], np.asarray(jnp.einsum("msg,ansg->amn", jnp.conj(jnp.asarray(psi_4[0])), al0)) + HALFALPHA * np.asarray(vnl_ops.vnl_velocity_matrix(jnp.asarray(psi_4[0, :, :2]), kd0.Z * gm[0][None], kd0.dZ * gm[0][None, None], s2.E_compact)), atol=1e-13)
    # _step_bytes separable op fix + _batched_cell_overlap_indexed parity
    geom_b = SweepGeometry(mesh=mesh2x2, fft_grid=(16, 16, 16), ngkmax=200, nb=120, ns=2, nk=16, cell_volume=100.0)
    op_g = Operator(apply=None, apply_g=lambda *a: a[0], coeffs=None, couple=None, consts=(), ncomp=3)
    op_sp = Operator(apply=None, apply_g=None, coeffs=lambda *a: a[0], couple=lambda *a: a[0], consts=(), ncomp=3)
    assert _step_bytes(geom_b, (op_g, op_sp))[1] - _step_bytes(geom_b, (op_g,))[1] == pytest.approx(0.75 * 120 ** 2 * 16, rel=1e-12)
    with xla_reference():
        from psp.get_dipole_mtxels import _batched_cell_overlap_indexed, _cell_overlap_with_lookup, _q0_dipole_ops
    assert _q0_dipole_ops(geom2, wfn=SimpleNamespace(bvec=s2.B, blat=1.0), vnl_setup=s2, hubbard_setup=None, skip_vnl=False, want_kinetic=True)[0] == "split_p_nl"
    pv_q, pc_q, vk_v, vk_c = jnp.asarray(wf.cgrand(rng, 4, 3, 4, 18)), jnp.asarray(wf.cgrand(rng, 4, 4, 4, 18)), jnp.asarray(wf.cgrand(rng, 4, 3, 3, 4, 18)), jnp.asarray(wf.cgrand(rng, 4, 3, 4, 4, 18))
    ikb, ikmq, mpb, mskb = rng.integers(0, 4, 5, np.int32), rng.integers(0, 4, 5, np.int32), rng.integers(0, 18, (5, 18), np.int32), rng.random((5, 18)) > 0.2
    rb, vb, ab = _batched_cell_overlap_indexed(pc_q, pv_q, vk_v, vk_c, jnp.asarray(ikb), jnp.asarray(ikmq), jnp.asarray(mpb), jnp.asarray(mskb), selected_dirac_current=True)
    r0, v0, a0 = _cell_overlap_with_lookup(pc_q[ikmq[0]], pv_q[ikb[0]], vk_v[ikb[0]], vk_c[ikmq[0]], jnp.asarray(mpb[0]), jnp.asarray(mskb[0]), selected_dirac_current=True)
    np.testing.assert_allclose(np.asarray(rb[0]), np.asarray(r0), atol=1e-13)
    np.testing.assert_allclose(np.asarray(ab[0]), np.asarray(a0), atol=1e-13)

    # 4. Closed-form j_0..j_5, multi-l Hankel, cubic radial tables + ionic_gspace K2 accuracy on real UPF + run_dense_h sharded assembly
    xj = jnp.asarray(np.concatenate([[0., 1e-9, 1e-4, 0.25, 1.0], np.geomspace(5., 300., 20)]))
    for l in range(6): np.testing.assert_allclose(np.asarray(spherical_jn_jax(l, xj)), spherical_jn(l, np.asarray(xj)), rtol=1e-13, atol=1e-14)
    r_g, q_g = jnp.linspace(0., 6., 101), jnp.linspace(0., 10., 41); w_g = jnp.ones_like(r_g) * 0.06
    ml = spherical_hankel_table_multi_l_jax((0, 1), r_g, (jnp.exp(-0.5 * r_g ** 2)[None], (r_g * jnp.exp(-0.4 * r_g ** 2))[None]), q_g, w_g)
    np.testing.assert_allclose(np.asarray(ml[1][0]), np.asarray(spherical_hankel_table_jax(1, r_g, r_g * jnp.exp(-0.4 * r_g ** 2), q_g, w_g)), atol=1e-14)
    if (HSUITE / "fixture_na" / "WFN.h5").is_file():
        ps_na = load_pseudopotentials(str(HSUITE / "fixture_na"))
        sp_na = extract_species(ps_na)
        t_min = build_all_tables(sp_na, q_max=10.0, n_q=501, include_vloc=False, derivatives=False, return_device=True)
        assert t_min["vloc"] is None and t_min["deriv_tables"] is None
        with WfnLoader(HSUITE / "fixture_na" / "WFN.h5") as wfn_na:
            fg = tuple(int(v) for v in wfn_na.fft_grid)
            _, gn = build_fft_G_data(fg, np.asarray(wfn_na.bvec), float(wfn_na.blat))
            qm = max(float(np.max(gn)) * 1.01, float(np.max(gn)) + 1e-2)
            v_new, rho_new, _ = build_ionic_and_core(wfn_na, ps_na, fg, truncation_2d=False, need_core=True)
            v_ref, rho_ref, _ = build_ionic_and_core(wfn_na, ps_na, fg, truncation_2d=False, n_q=max(4000, int(np.ceil(qm / 5e-4)) + 1), need_core=True)
            v_nc, rn, rgn = build_ionic_and_core(wfn_na, ps_na, fg, truncation_2d=False, need_core=False)
            assert rn is None and rgn is None and np.array_equal(np.asarray(v_nc), np.asarray(v_new))
            v_sc = max(float(np.max(np.abs(np.asarray(v_ref)))), 1.0)
            assert float(np.max(np.abs(np.asarray(v_new) - np.asarray(v_ref)))) / v_sc <= 1e-12 and float(np.max(np.abs(np.asarray(rho_new) - np.asarray(rho_ref)))) <= 1e-12
    # setup_H_k compact_vnl default + dense_matrix_k_sharded + run_dense_h distributed solve_k
    crys = SimpleNamespace(bvec=s1.B, blat=1.0, bdot=s1.B @ s1.B.T, ecutwfc=5.0, fft_grid=(8, 8, 8), nspinor=1)
    V_s = jnp.asarray(rng.normal(size=(8, 8, 8)))
    with xla_reference():
        from psp.run_dense_h import padded_ngkmax_for_mesh, resolve_dense_h_eigh, solve_k
    Hp = dft_operators.setup_H_k_from_kvec(np.array([0.05, 0.12, -0.08]), V_s, s1, crys, None)
    assert Hp.vnl_E is s1.E_compact
    ngp = padded_ngkmax_for_mesh(Hp.nG, 1, mesh2x2)
    Hk = dft_operators.setup_H_k_from_kvec(np.array([0.05, 0.12, -0.08]), V_s, s1, crys, None, ngkmax=ngp)
    Href, _ = dft_operators.dense_matrix_k(Hk.T_diag, Hk.V_scf, Hk.Gx, Hk.Gy, Hk.Gz, Hk.vnl_Z, Hk.vnl_E, Hk.mask, nspinor=1)
    Hsh, _ = dft_operators.dense_matrix_k_sharded(Hk.T_diag, Hk.V_scf, Hk.Gx, Hk.Gy, Hk.Gz, Hk.vnl_Z, Hk.vnl_E, Hk.mask, nspinor=1, mesh=mesh2x2, col_chunk=7)
    assert Hsh.sharding == NamedSharding(mesh2x2, P("x", "y")) and wf.rel_err(wf.gather(Hsh), np.asarray(Href)) <= 1e-13
    assert not resolve_dense_h_eigh(mesh2x2, Hp.nG, 1, eigh_backend="off")[1]
    gf = np.stack([np.asarray(Hk.Gx[:Hk.nG]), np.asarray(Hk.Gy[:Hk.nG]), np.asarray(Hk.Gz[:Hk.nG])], -1)
    el, cl, _, _ = solve_k(Hk, gf, 1, distrib_la.plan("eigh", single_device_mesh(), backend="off"), min(6, Hk.nG), distributed=False)
    ed, cd_, _, _ = solve_k(Hk, gf, 1, distrib_la.plan("eigh", mesh2x2, backend="auto"), min(6, Hk.nG), mesh=mesh2x2, distributed=True)
    np.testing.assert_allclose(ed, el, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Parallel Transport (D1-D6), Sharded chi_from_dipole, kin_ion Lazy & K1 Git
# ---------------------------------------------------------------------------

def test_parallel_transport_chi_from_dipole_kin_ion_lazy_and_git_head(mesh2x2, tmp_path):
    from common.chi_from_dipole import compute_S_omega, compute_S_omega_cv, read_dipole_h5
    from common.parallel_transport import build_g_table_index, build_g_wrap_lookup, lookup_g_wrap_indexed, make_cross_k_overlap, wfn_fingerprint
    from common.wfn_transforms import band_sphere_spec
    from distrib_la import ROUTE_BATCH_RESHARD
    from ffi.fft import xla_reference
    from file_io import commit_state as cs, parallel_transport as pt
    from file_io.dipole import delta_e_block, delta_e_sharded
    from file_io.slab_io import SlabIO
    from wfn_loader import WfnLoader

    rng = np.random.default_rng(1104)

    # 1. Vectorized 64-bit G-wrap lookup + fused _tile_overlap_scan_fn parity
    gn, gc_ = rng.integers(-12, 13, (200, 3), np.int32), rng.integers(-12, 13, (200, 3), np.int32)
    wrap = np.array([1, -1, 0], np.int32)
    rf = {tuple(map(int, r)): i for i, r in enumerate(gn[:180])}
    ri = np.array([rf.get(tuple(map(int, r)), 0) for r in gc_[:150] + wrap] + [0] * 50, np.int32)
    rv = np.array([tuple(map(int, r)) in rf for r in gc_[:150] + wrap] + [False] * 50)
    gi, gv = build_g_wrap_lookup(gn, gc_, wrap, ngk_neighbor=180, ngk_center=150)
    ti, tv = lookup_g_wrap_indexed(build_g_table_index(gn, 180), gc_, wrap, ngk_center=150)
    assert np.array_equal(gi, ri) and np.array_equal(gv, rv) and np.array_equal(ti, ri) and np.array_equal(tv, rv)
    # _tile_overlap_scan_fn at nb=40
    ct = wf.put(wf.cgrand(rng, 4, 40, 2, 32), mesh2x2, band_sphere_spec())
    nt = wf.put(wf.cgrand(rng, 5, 40, 2, 32), mesh2x2, band_sphere_spec())
    ni, gix, gvx = rng.integers(0, 5, (4, 3), np.int32), rng.integers(0, 32, (4, 3, 32), np.int32), rng.random((4, 3, 32)) > 0.2
    sc_out = wf.gather(pt._tile_overlap_scan_fn(mesh2x2)(ct, nt, wf.put_rep(np.arange(4, dtype=np.int32), mesh2x2), wf.put_rep(ni, mesh2x2), wf.put_rep(gix, mesh2x2), wf.put_rep(gvx, mesh2x2)))
    cx_f, ov_k = make_cross_k_overlap(mesh2x2); rk = pt._sphere_row_kernel(mesh2x2)
    ref_e = np.stack([wf.gather(ov_k(cx_f(rk(ct, np.int32(ci))), rk(nt, np.int32(ni[ci, di])), gix[ci, di], gvx[ci, di])) for ci in range(4) for di in range(3)])
    np.testing.assert_allclose(sc_out, ref_e, atol=1e-13)

    # 2. D1-D4 parallel_transport link stage read/write counts & parity on H2- fixture
    h2_wfn = HSUITE / "fixture" / "WFN.h5"
    if h2_wfn.is_file():
        with WfnLoader(h2_wfn, mesh=mesh2x2) as wfn:
            sym = wfn.symmetry(); nb = int(wfn.nbands)
            plan_polar, _, _ = pt._require_service_apis()
            polar = plan_polar(mesh2x2, n=pt.band_storage_extent(mesh2x2, nb), backend="auto", rcond=1e-10, batched_route=ROUTE_BATCH_RESHARD)
            nrk = int(np.asarray(sym.kirr_fullids).size) if pt.link_symmetry_reduction_applies(sym, tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)), wfn=wfn) else int(sym.nk_tot)
            def _run_pt(tag, ov=None):
                rds, wrs = [], []
                out = tmp_path / f"pt_{tag}.h5"
                with SlabIO(str(out), mode="w", mesh=mesh2x2): pass
                orig_l, orig_w, orig_p = wfn.load, SlabIO.write_slab, pt._link_center_tile
                wfn.load = lambda *a, **kw: (rds.append(kw.get("k")), orig_l(*a, **kw))[1]
                SlabIO.write_slab = lambda self, ds, *a, **kw: (wrs.append(ds) if ds == pt.LINKS_DATASET else None, orig_w(self, ds, *a, **kw))[1]
                if ov is not None: pt._link_center_tile = lambda *a, **kw: ov
                try: pt._write_link_stage(str(out), wfn=wfn, sym=sym, mesh=mesh2x2, nbands=nb, bispinor=False, polar_plan=polar)
                finally: wfn.load, SlabIO.write_slab, pt._link_center_tile = orig_l, orig_w, orig_p
                return out, len(rds), len(wrs)
            p_pk, r_pk, w_pk = _run_pt("pk", (1, False))
            p_fx, r_fx, w_fx = _run_pt("fx")
            assert r_fx == 2 and w_fx == 1 and w_pk == nrk
            with h5py.File(p_pk, "r") as fa, h5py.File(p_fx, "r") as fb:
                np.testing.assert_allclose(fb[pt.LINKS_DATASET][...], fa[pt.LINKS_DATASET][...], atol=1e-13)

    # 3. D5-D6: 4D P2P dagger (0 all-gather), cached validation stats + entrywise, DEBUG-gated block metrics, transported_frame, wfn_fingerprint cache
    A4 = wf.cgrand(rng, 3, 6, 8, 8); A4s = wf.put(A4, mesh2x2, P(None, None, "x", "y"))
    dag_e = pt._sharded_dagger_kernel(mesh2x2, 4, 8).lower(A4s).compile()
    assert "collective-permute" in dag_e.as_text() and "all-gather(" not in dag_e.as_text()
    np.testing.assert_allclose(wf.gather(dag_e(A4s)), np.swapaxes(A4.conj(), -1, -2), atol=0)
    ex4 = A4 + 0.02 * wf.cgrand(rng, 3, 6, 8, 8); en6 = np.tile(np.linspace(-2., 2.5, 8), (6, 1)); oc6 = np.tile([1., 1., 1., 0.5, 0., 0., 0., 0.], (6, 1))
    s_f = [np.asarray(x) for x in pt._sharded_velocity_validation_stats(A4s, wf.put(ex4, mesh2x2, P(None, None, "x", "y")), en6, oc6, mesh=mesh2x2, include_entrywise=True, atol=1e-4, rtol=1e-2)]
    ref_e = pt._velocity_error_metrics(A4, ex4, atol=1e-4, rtol=1e-2)
    assert len(s_f) == 11 and float(s_f[6]) == pytest.approx(ref_e["max_abs"], rel=1e-13) and bool(s_f[10]) == bool(ref_e["passed"])
    # transported_frame 2x2 vs 1x1
    nk12 = 12; fwd12 = np.zeros((nk12, 3), np.int32)
    for i in range(2):
        for j in range(2):
            for k in range(3):
                idx = (i * 2 + j) * 3 + k; fwd12[idx] = [(((i + 1) % 2) * 2 + j) * 3 + k, (i * 2 + ((j + 1) % 2)) * 3 + k, (i * 2 + j) * 3 + ((k + 1) % 3)]
    links = np.stack([np.linalg.solve(np.eye(8) - 0.12 * (a - a.conj().T), np.eye(8) + 0.12 * (a - a.conj().T)) for a in (wf.cgrand(rng, 8, 8) for _ in range(nk12))])
    m1 = wf.mesh_1x1()
    U1, df1 = pt.transported_frame(wf.put(links, m1, P(None, "x", "y")), fwd12, direction=2, extent=3, mesh=m1, band_matmul=pt.make_distributed_band_matmul(m1, n_batch_axes=1))
    U2, df2 = pt.transported_frame(wf.put(links, mesh2x2, P(None, "x", "y")), fwd12, direction=2, extent=3, mesh=mesh2x2, band_matmul=pt.make_distributed_band_matmul(mesh2x2, n_batch_axes=1))
    assert U2.sharding == NamedSharding(mesh2x2, P(None, "x", "y")) and np.allclose(wf.gather(U2), wf.gather(U1), rtol=1e-12)
    # DEBUG-gated _block_scoped_metrics
    grid3 = (3, 3, 3); bv3 = np.eye(3) * (2 * np.pi / 6); c3 = np.stack(np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij"), -1).reshape(-1, 3)
    st3 = pt.link_stencil(grid3, bv3); fw3 = pt.build_neighbor_table(c3, grid3, st3.steps)
    h5d = tmp_path / "pt_dbg.h5"
    with SlabIO(str(h5d), mode="w", mesh=mesh2x2): pass
    bsm_c, orig_bsm, prev_lv = [], pt._block_scoped_metrics, pt.log.level
    try:
        with patch.object(pt, "_block_scoped_metrics", lambda *a, **k: (bsm_c.append(1), orig_bsm(*a, **k))[1]):
            pt.log.setLevel(logging.INFO)
            pt.complete_velocity_validation(h5d, mesh=mesh2x2, kgrid=grid3, bvec_cart=bv3, energies_full=np.tile([-1., -0.5, 0.5, 1.], (27, 1)), occupations_full=np.tile([1., 1., 0., 0.], (27, 1)), velocity_exact_cart=wf.put(np.zeros((3, 27, 4, 4), np.complex128), mesh2x2, P(None, None, "x", "y")), links_full=wf.put(np.broadcast_to(np.eye(4, dtype=np.complex128), (st3.ndir, 27, 4, 4)), mesh2x2, P(None, None, "x", "y")), forward_neighbors=fw3, atol=1e-6, rtol=1e-3, scope_blocks=(2, 4))
            assert not bsm_c
            pt.log.setLevel(logging.DEBUG)
            pt.complete_velocity_validation(h5d, mesh=mesh2x2, kgrid=grid3, bvec_cart=bv3, energies_full=np.tile([-1., -0.5, 0.5, 1.], (27, 1)), occupations_full=np.tile([1., 1., 0., 0.], (27, 1)), velocity_exact_cart=wf.put(np.zeros((3, 27, 4, 4), np.complex128), mesh2x2, P(None, None, "x", "y")), links_full=wf.put(np.broadcast_to(np.eye(4, dtype=np.complex128), (st3.ndir, 27, 4, 4)), mesh2x2, P(None, None, "x", "y")), forward_neighbors=fw3, atol=1e-6, rtol=1e-3, scope_blocks=(2, 4))
            assert len(bsm_c) == 1
    finally:
        pt.log.setLevel(prev_lv)

    # 4. Sharded dipole & chi_from_dipole (2D band_energies + CV pairs, zero 3D deltaE materialization)
    nk_d, nb_d, ne_d = 2, 10, 4
    vd = wf.cgrand(rng, 3, nk_d, nb_d, nb_d); vd = vd + vd.swapaxes(-1, -2).conj()
    en_d = np.stack([np.linspace(-3., 4., nb_d) + 0.05 * k for k in range(nk_d)]); fnk = np.zeros((nk_d, nb_d)); fnk[:, :ne_d] = 1.0
    dp_h5 = tmp_path / "dipole.h5"
    with h5py.File(dp_h5, "w") as hf:
        hf.attrs.update(format_version=2, band_min=0, band_max=nb_d, nbands=nb_d, nk=nk_d, basis="dft")
        hf["dipole_cart"] = vd; hf["band_energies"] = en_d; cs.set_commit_state(hf, True)
    with h5py.File(dp_h5, "r") as hf:
        np.testing.assert_allclose(delta_e_block(hf, row_slice=(ne_d, nb_d), col_slice=(0, ne_d)), en_d[:, ne_d:, None] - en_d[:, None, :ne_d], atol=1e-15)
    assert delta_e_sharded(dp_h5, mesh=mesh2x2).sharding == NamedSharding(mesh2x2, P(None, "x", "y"))
    om_v = jnp.asarray([0.15 + 0.02j, 1.2 + 0.05j])
    vr, der = read_dipole_h5(str(dp_h5)); S_ref = np.asarray(compute_S_omega(vr, der, jnp.asarray(fnk), 25., nk_d, 1, 2, om_v, eta=0.01))
    vs2, e2d = read_dipole_h5(str(dp_h5), mesh=mesh2x2, energies_only=True)
    np.testing.assert_allclose(np.asarray(compute_S_omega(vs2, e2d, fnk, 25., nk_d, 1, 2, om_v, eta=0.01)), S_ref, rtol=1e-13)
    vcv, (ec2, ev2) = read_dipole_h5(str(dp_h5), mesh=mesh2x2, nelec=ne_d, energies_only=True)
    np.testing.assert_allclose(np.asarray(compute_S_omega_cv(vcv, (ec2, ev2), 25., nk_d, 1, 2, om_v, eta=0.01)), S_ref, rtol=1e-13)

    # 5. file_io.kin_ion lazy startup (0 jax/h5py/slab_io) + K1 fork-free _read_git_head_short
    proc = subprocess.run([sys.executable, "-c", f"import importlib.util, sys; s=importlib.util.spec_from_file_location('ki', {str(ROOT / 'src/file_io/kin_ion.py')!r}); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert m.K_STORAGE_IBZ=='ibz' and 'jax' not in sys.modules and 'h5py' not in sys.modules and 'file_io.slab_io' not in sys.modules"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    with xla_reference():
        from gw.kin_ion_io import _generator_commit, _read_git_head_short
    exp_sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short=9", "HEAD"], text=True).strip()
    with patch("subprocess.run", side_effect=AssertionError("must not fork git")):
        assert _generator_commit() == exp_sha
    sha_a = "abcdef0123456789abcdef0123456789abcdef01"
    r_pk = tmp_path / "repo_pk"; (r_pk / ".git").mkdir(parents=True)
    (r_pk / ".git/HEAD").write_text("ref: refs/heads/rel\n"); (r_pk / ".git/packed-refs").write_text(f"{sha_a} refs/heads/rel\n")
    r_nh = tmp_path / "repo_nh"; (r_nh / ".git").mkdir(parents=True)
    r_bf = tmp_path / "repo_bf"; r_bf.mkdir(); (r_bf / ".git").write_text("not-a-gitdir-pointer\n")
    assert _read_git_head_short(str(r_pk)) == sha_a[:9] and _read_git_head_short(str(r_nh)) == "unknown:missing-head" and _read_git_head_short(str(r_bf)) == "unknown:not-a-git-checkout"


# ---------------------------------------------------------------------------
# 5. Wave 12 Part 1: psp.dft_scalars, Retired Modules & GATE pseudobands_v1_retired
# ---------------------------------------------------------------------------

def test_w12_dft_scalars_and_retired_modules_and_pseudobands_gate():
    from gw import kin_ion_io
    from psp import dft_scalars, run_nscf
    import solvers

    # 1. Retired modules & dead helpers must be cleanly gone from this tree
    for rel in ("src/psp/get_DFT_mtxels.py", "src/psp/finite_q_head_interp.py", "src/solvers/pseudobands.py", "services/symmetry_maps/src/symmetry_maps/_compat.py", "src/gw/experimental/head_wing_schur.py"):
        assert not (ROOT / rel).exists(), f"Retired file still present: {rel}"
    assert not hasattr(kin_ion_io, "get_kin_ion_k")
    assert not hasattr(solvers, "pseudobands") and "ritz_pseudobands" not in getattr(solvers, "__all__", ())

    # 2. psp.dft_scalars mathematical parity & zero UPF/xsdata imports
    src = (ROOT / "src/psp/dft_scalars.py").read_text("utf-8")
    assert "xsdata" not in src and "load_pseudopotentials" not in src
    assert dft_scalars.spin_degeneracy_factor(SimpleNamespace(occupation_state_capacity=2)) == 2.0
    assert dft_scalars.spin_degeneracy_factor(SimpleNamespace(occupation_state_capacity=1)) == 1.0
    sc = dft_scalars.local_potential_scalars(125.0, 1000)
    assert float(sc.scale) == pytest.approx(np.sqrt(8.0)) and float(sc.deltaV) == pytest.approx(0.125)
    assert float(sc.fft_norm) == pytest.approx(np.sqrt(1000.0)) and float(sc.post) == pytest.approx(1.0 / np.sqrt(125.0))
    G = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., -1.]]); k = np.array([0.25, -0.5, 0.0]); bdot = np.diag([2., 3., 4.])
    T_got = np.asarray(dft_scalars.kinetic_diagonal(G, k, bdot, g_mask=np.array([1., 1., 0.])))
    T_ref = np.einsum("gi,ij,gj->g", G + k[None], bdot, G + k[None]) * np.array([1., 1., 0.])
    np.testing.assert_allclose(T_got, T_ref, atol=1e-14)
    # build_hartree_potential charge check & Poisson zero-mean sanity
    grid = (4, 4, 4); vol = 64.0
    rho = jnp.full(grid, 2.0 / vol) + 0.01 * jnp.cos(2 * np.pi * jnp.arange(4)[:, None, None] / 4.0)
    wfn_h = SimpleNamespace(cell_volume=vol, bdot=np.eye(3) * (2 * np.pi / 4.0) ** 2, bvec=np.eye(3), blat=2 * np.pi / 4.0, ntran=1, sym_matrices=None, translations=None)
    vh = dft_scalars.build_hartree_potential(rho, wfn_h, truncation_2d=False, expected_electrons=2.0, print_fn=lambda *_: None)
    assert vh.shape == grid and abs(float(jnp.mean(vh))) < 1e-13
    with pytest.raises(ValueError, match="Valence density normalisation is off"):
        dft_scalars.build_hartree_potential(rho, wfn_h, truncation_2d=False, expected_electrons=5.0, print_fn=lambda *_: None)

    # 3. psp.run_nscf refuses pb_version != 2 with GATE pseudobands_v1_retired
    src_nscf = (ROOT / "src/psp/run_nscf.py").read_text("utf-8")
    assert "GATE pseudobands_v1_retired" in src_nscf and "solvers.pseudobands " not in src_nscf
    assert "pb_version" in inspect.signature(run_nscf.run_nscf).parameters
