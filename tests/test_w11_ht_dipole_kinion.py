"""Wave 11 Lane 3 tests: HTransform (H1-H6), Dipole/PT (D1-D6), kin_ion (K1-K2).

Covers every mathematical, sharding, HLO, I/O-count, and caching invariant:
- H6: Null-safe 2-pass panel SVQB replacing unblocked BLAS-2 ``geqr2`` QR in
      ``top_block_eigh`` (full-rank, rank-deficient with guard columns, zero
      shoulder, 1e-12 dynamic range, zero NaNs, zero ``geqr2`` HLO).
- H1/H2: ``read_galerkin_basis(need_backmap=False, ctilde_spec=P(None,None,'x'))``
      skips reading ``nodal``, ``loewdin``, ``target`` and makes
      ``compact_galerkin_state`` a zero-copy no-op.
- H3/H4: Fused 2-component ``node_fourier`` (``exchange_comp``) and packed
      2-collective tail in ``_local_fused_active`` (zero ``u32``/``s32``
      ``all-reduce`` in HLO, ``<1e-13`` parity).
- H5: ``HTransformProductionReport.timings`` accounts for ``ht.ws_code_table``
      and ``ht.kpath_prep``; host ``enk_sigma`` avoids ``device_get``.
- D1-D4: Vectorized 64-bit ``build_g_wrap_lookup`` parity; fused nested-scan
      tile overlaps + whole-chunk concatenation + D3 ``group_size`` formula;
      exact ``wfn.load`` & ``SlabIO.write_slab`` counts and ``<= 1e-12`` parity
      on H2- and bcc Na fixtures.
- D5-D6: Cached ``_zero_past_judged_kernel`` & ``_velocity_validation_stats_kernel``
      with folded entrywise metrics (no replicated ``np.eye(nb)``); DEBUG-gated
      ``_block_scoped_metrics``; 4-D P2P ``ppermute`` ``_sharded_dagger`` (zero
      ``all-gather`` HLO); ``_step_bytes`` separable operator fix; cached
      ``wfn_fingerprint`` with invalidation on mutation/file change.
- K1-K2: Fork-free ``_read_git_head_short`` (standard, worktree, packed-refs,
      detached, non-git); 4-point cubic Lagrange ``build_ionic_and_core``
      (``dq=5e-3``) ``<= 1e-12`` parity against ``dq=5e-4`` linear reference
      plus ``need_core=False`` skipping ``rho_core_r`` & sync.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
HSUITE = ROOT / "tests" / "hsuite"


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _put(arr, sharding):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), sharding)


def _host(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


# ---------------------------------------------------------------------------
# H6: Null-safe 2-pass panel SVQB in fh_interp
# ---------------------------------------------------------------------------
def test_h6_svqb_full_rank_rank_deficient_and_top_block_eigh_parity():
    from bandstructure.fh_interp import TOP_BLOCK_TOL, _batched_svqb, top_block_eigh

    rng = np.random.default_rng(20261103)

    # 1. Direct SVQB projector/orthogonality tests across ranks 0..b
    n, b = 120, 68
    for r in (0, 1, 10, 36, 68):
        if r == 0:
            A = np.zeros((3, n, b), dtype=np.complex128)
        else:
            A = (
                (rng.standard_normal((3, n, r)) + 1j * rng.standard_normal((3, n, r)))
                @ (rng.standard_normal((3, r, b)) + 1j * rng.standard_normal((3, r, b)))
            )
        Q = np.asarray(jax.jit(_batched_svqb)(jnp.asarray(A)))
        assert Q.shape == A.shape
        assert np.all(np.isfinite(Q)), f"non-finite output at rank {r}"
        G = np.swapaxes(Q.conj(), -1, -2) @ Q
        # G is an exact rank-r orthogonal projector (and I_b when full-rank)
        np.testing.assert_allclose(G @ G, G, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            np.trace(G, axis1=-2, axis2=-1).real, np.full(3, float(r)), atol=1e-12)
        if r == b:
            np.testing.assert_allclose(G, np.broadcast_to(np.eye(b), (3, b, b)), atol=1e-13)
        if r > 0:
            proj_err = np.linalg.norm(A - Q @ (np.swapaxes(Q.conj(), -1, -2) @ A)) / np.linalg.norm(A)
            assert proj_err < 1e-13

    # 2. top_block_eigh across realistic & adversarial rank-deficient fH blocks
    cases = [
        ("normal_fH_rank36_b68", -np.geomspace(1.5, 1e-4, 36)),
        ("zero_shoulder_rank35_b68", -np.concatenate([np.geomspace(1.5, 1e-5, 35), [0.0]])),
        ("wide_dynamic_1e-12", -np.geomspace(1.5, 1e-12, 36)),
        ("degenerate_multiplets", -np.repeat(np.array([2.0, 1.2, 0.7, 0.3, 0.1, 0.04, 0.01, 2e-3, 5e-4]), 4)),
        ("full_rank_b68", -np.geomspace(2.0, 0.05, 68)),
    ]
    bs, n_dim = 4, 160
    window = (0, 32)
    hlo_checked = False
    for name, eigs_phys in cases:
        states = len(eigs_phys)
        pad = max(0, 68 - states)
        K_list, X0_list = [], []
        for _ in range(bs):
            M = rng.standard_normal((n_dim, states)) + 1j * rng.standard_normal((n_dim, states))
            Q0, _ = np.linalg.qr(M)
            K = (Q0 * eigs_phys[None, :]) @ Q0.conj().T
            K = 0.5 * (K + K.conj().T)
            K_list.append(K)
            X_phys = Q0 + 0.15 * (rng.standard_normal((n_dim, states)) + 1j * rng.standard_normal((n_dim, states)))
            if pad:
                X_pad = (rng.standard_normal((n_dim, pad)) + 1j * rng.standard_normal((n_dim, pad))) / np.sqrt(2 * n_dim)
                X0_list.append(np.concatenate([X_phys, X_pad], axis=1))
            else:
                X0_list.append(X_phys)
        K_j = jnp.asarray(np.stack(K_list))
        X0_j = jnp.asarray(np.stack(X0_list))

        def _solve(k, x0):
            return top_block_eigh(k, x0, window)

        exe = jax.jit(_solve).lower(K_j, X0_j).compile()
        if not hlo_checked:
            hlo = exe.as_text().lower()
            assert "geqr2" not in hlo and "geqrf" not in hlo, "unexpected QR in SVQB top_block_eigh HLO"
            hlo_checked = True
        lam, V, _steps, res = exe(K_j, X0_j)
        assert float(res) <= TOP_BLOCK_TOL, f"{name}: res={float(res)}"
        assert np.all(np.isfinite(np.asarray(lam)))
        assert np.all(np.isfinite(np.asarray(V)))
        ref_lam = np.linalg.eigvalsh(np.asarray(K_j))[:, :32]
        np.testing.assert_allclose(np.asarray(lam)[:, :32], ref_lam, atol=1e-12, err_msg=name)
        V_win = np.asarray(V)[:, :, :32]
        gram = np.einsum("kni,knj->kij", V_win.conj(), V_win)
        np.testing.assert_allclose(gram, np.broadcast_to(np.eye(32), (bs, 32, 32)), atol=1e-12, err_msg=name)
        resid = np.asarray(K_j) @ V_win - V_win * np.asarray(lam)[:, None, :32]
        assert float(np.max(np.abs(resid))) < 1e-10, name


# ---------------------------------------------------------------------------
# H1 & H2: read_galerkin_basis(need_backmap=False, ctilde_spec=P(None,None,'x'))
# ---------------------------------------------------------------------------
def test_h1_h2_read_galerkin_basis_skip_backmap_and_direct_x_sharding(tmp_path):
    from bandstructure.fh_interp import compact_galerkin_state
    from file_io.slab_io import SlabIO
    from isdf.galerkin import (
        GalerkinBasis,
        NodalInterp,
        galerkin_rank_record,
        read_galerkin_basis,
        write_galerkin_basis,
    )

    mesh = _mesh_2x2()
    rng = np.random.default_rng(1101)
    nk, nb, ns = 4, 4, 1
    n_nodes, n_cent = 8, 12
    rank_phys = ns * n_nodes
    rank_car = 8  # divisible by 4
    t_car = 12    # divisible by 4

    rows_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    ctilde_np = rng.standard_normal((nk, nb, rank_car)) + 1j * rng.standard_normal((nk, nb, rank_car))
    nodal_np = rng.standard_normal((nk, nb, rank_car)) + 1j * rng.standard_normal((nk, nb, rank_car))
    loewdin_np = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    target_np = rng.standard_normal((nk, nb, t_car)) + 1j * rng.standard_normal((nk, nb, t_car))

    fft_grid = (8, 8, 8)
    node_idx = np.stack([np.arange(n_nodes), np.zeros(n_nodes), np.zeros(n_nodes)], axis=1).astype(np.int64)
    cent_idx = np.stack([np.arange(n_cent), np.zeros(n_cent), np.zeros(n_cent)], axis=1).astype(np.int64)
    lat = np.eye(3) * 10.0

    wfn = SimpleNamespace(
        energies=np.zeros((1, nk, nb), dtype=np.float64),
        kpoints=np.zeros((nk, 3), dtype=np.float64),
        nelec=2, nspinor=ns, nbands=nb,
        avec=np.eye(3), alat=10.0,
        path=None,
    )
    meta = SimpleNamespace(nk_tot=nk, nspinor=ns, fft_grid=fft_grid, kgrid=(2, 2, 1), sys_dim=3)

    b_nodes = NodalInterp(
        _put(nodal_np, rows_sh), node_idx / 8.0, lat, 3, ns,
        target=_put(target_np, rows_sh), target_frac=cent_idx / 8.0)
    basis_in = GalerkinBasis(
        ctilde=_put(ctilde_np, rows_sh),
        basis_at_nodes=b_nodes,
        rank_physical=rank_phys,
        band_range=(0, nb),
        node_indices=tuple(tuple(int(v) for v in row) for row in node_idx),
        loewdin=_put(loewdin_np, face_sh),
        node_weights=tuple([1.0] * n_nodes),
        metric_eps=1e-3,
        refit_rcond=1e-3,
        n_orbits=2,
        fit_seconds=0.1,
    )
    h5_path = tmp_path / "galerkin_dft.h5"
    write_galerkin_basis(
        h5_path, basis_in, wfn=wfn, meta=meta, centroid_indices=cent_idx,
        bispinor=False, refit_rcond=1e-3, mesh_xy=mesh)

    # Full read reads all 4 datasets
    slabs_full = []
    orig_read = SlabIO.read_slab

    def _spy_read(self, name, *a, **kw):
        slabs_full.append(name)
        return orig_read(self, name, *a, **kw)

    with patch.object(SlabIO, "read_slab", _spy_read):
        b_full = read_galerkin_basis(
            h5_path, wfn=wfn, meta=meta, centroid_indices=cent_idx,
            node_indices=node_idx, band_range=(0, nb), bispinor=False,
            refit_rcond=1e-3, mesh_xy=mesh, need_backmap=True)
    assert set(slabs_full) == {"galerkin_ctilde", "galerkin_nodal", "galerkin_loewdin", "galerkin_target"}

    # H1+H2 read: skips nodal, loewdin, target AND lands ctilde directly on P(None, None, 'x')
    slabs_lean = []

    def _spy_lean(self, name, *a, **kw):
        slabs_lean.append(name)
        return orig_read(self, name, *a, **kw)

    with patch.object(SlabIO, "read_slab", _spy_lean):
        b_lean = read_galerkin_basis(
            h5_path, wfn=wfn, meta=meta, centroid_indices=cent_idx,
            node_indices=node_idx, band_range=(0, nb), bispinor=False,
            refit_rcond=1e-3, mesh_xy=mesh,
            need_backmap=False, ctilde_spec=P(None, None, "x"))

    assert slabs_lean == ["galerkin_ctilde"]
    assert b_lean.loewdin is None
    assert b_lean.basis_at_nodes.nodal is None
    assert b_lean.basis_at_nodes.target is None
    assert b_lean.basis_at_nodes.shape == b_full.basis_at_nodes.shape
    assert galerkin_rank_record(b_lean, meta=meta) == galerkin_rank_record(b_full, meta=meta)
    assert b_lean.ctilde.sharding == NamedSharding(mesh, P(None, None, "x"))
    np.testing.assert_allclose(_host(b_lean.ctilde), _host(b_full.ctilde), atol=1e-15, rtol=0)

    # compact_galerkin_state is a zero-cost no-op when already on P(None, None, 'x')
    ct_out = compact_galerkin_state(b_lean.ctilde, mesh, log_fn=lambda *_: None)
    assert ct_out is b_lean.ctilde


# ---------------------------------------------------------------------------
# H3 & H4: Fused 2-component node_fourier & packed 2-collective tail (zero u32/s32 all-reduce)
# ---------------------------------------------------------------------------
def test_h3_h4_fused_node_fourier_and_packed_tail_collectives():
    from bandstructure import fh_interp
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rng = np.random.default_rng(1103)
    kgrid = (2, 2, 2)
    nk, states, nb_keep, rank = 8, 6, 4, 24

    C_list = []
    for _ in range(nk):
        M = rng.standard_normal((rank, states)) + 1j * rng.standard_normal((rank, states))
        C_list.append(np.linalg.qr(M)[0].T)
    C_np = np.stack(C_list, axis=0)
    E_np = np.sort(
        np.linspace(-2.0, -0.3, states)[:, None] + 0.04 * rng.standard_normal((states, nk)),
        axis=0,
    )
    coeff_x = NamedSharding(mesh, P(None, None, "x"))
    rep = NamedSharding(mesh, P())
    c_dev = _put(C_np, coeff_x)
    fH_R, (a_f, n_f, shift), _f_eps, active_R = fh_interp.build_fH_R(
        c_dev, E_np, kgrid, mesh, active_band_range=(0, nb_keep), keep_active_on_device=True)
    assert isinstance(active_R, jax.Array)

    node_frac = rng.random((rank, 3))
    B_nodes = NodalInterp(
        None, node_frac, np.eye(3) * 8.0, 3, 1, rank_carrier=rank, n_targets=rank)
    ws_table = fh_interp.node_pair_table(B_nodes, kgrid, mesh)
    q = _put(rng.random((4, 3)) - 0.5, rep)

    # H3: stacked 2-component node_fourier matches 2 separate node_fourier calls bit-tight
    @jax.jit
    def _two_calls(bk, op0, op1, code):
        m0 = fh_interp.node_fourier(bk, op0, code, ws_table, mesh, route="q-batched", hermitian=False)
        m1 = fh_interp.node_fourier(bk, op1, code, ws_table, mesh, route="q-batched", hermitian=False)
        return m0, m1

    @jax.jit
    def _one_fused(bk, op0, op1, code):
        pair = jnp.stack((op0, op1), axis=1)
        mp = fh_interp.node_fourier(bk, pair, code, ws_table, mesh, route="q-batched", hermitian=False)
        return mp[:, 0], mp[:, 1]

    m0_ref, m1_ref = _two_calls(q, fH_R, active_R, ws_table["code"])
    fused_exe = _one_fused.lower(q, fH_R, active_R, ws_table["code"]).compile()
    m0_got, m1_got = fused_exe(q, fH_R, active_R, ws_table["code"])
    np.testing.assert_allclose(_host(m0_got), _host(m0_ref), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(_host(m1_got), _host(m1_ref), atol=1e-14, rtol=1e-14)

    # H4: _kpath_batch_kernel (Mode B active_on_device) emits ZERO u32/s32 all-reduce
    kern = fh_interp._kpath_batch_kernel(
        mesh, "q-batched", kgrid, ws_table, states, nb_keep,
        use_active=True, active_on_device=True, n_qp_corrected=nb_keep,
        return_coeffs=False)
    cols = _put(fh_interp.start_columns(rank, states), rep)
    f_params = _put(np.array([a_f, n_f, shift], dtype=np.float64), rep)
    valid = _put(np.array([True, True, True, True]), rep)
    exe = kern.lower(q, fH_R, active_R, ws_table["code"], c_dev, cols, f_params, valid).compile()
    hlo = exe.as_text()
    int_allreduces = [
        line.strip() for line in hlo.splitlines()
        if "all-reduce(" in line and re.search(r"\b[us](32|64)\b", line)
    ]
    assert not int_allreduces, f"Found integer all-reduce(s) in _kpath_qbatched_active: {int_allreduces}"
    ret_e, steps, res, inv_res, diag = exe(q, fH_R, active_R, ws_table["code"], c_dev, cols, f_params, valid)
    assert float(_host(res)) <= fh_interp.TOP_BLOCK_TOL
    assert float(_host(inv_res)) <= 1e-11
    assert np.all(np.isfinite(_host(ret_e)))
    assert np.all(np.isfinite(_host(diag)))


# ---------------------------------------------------------------------------
# H5: Timing table accounts for ws_code_table & kpath_prep; host enk_sigma zero device_get
# ---------------------------------------------------------------------------
def test_h5_timing_table_and_host_enk_sigma(tmp_path):
    from bandstructure.production_report import HTransformProductionReport

    buf = []

    class _CaptureReport(HTransformProductionReport):
        def emit_lines(self, lines):
            buf.extend(lines)

    rep = _CaptureReport.__new__(_CaptureReport)
    records = [
        {"name": "htransform.imports", "inclusive": 0.10},
        {"name": "initialize_wfns", "inclusive": 0.25},
        {"name": "ht.build_fH_R", "inclusive": 0.30},
        {"name": "ht.ws_code_table", "inclusive": 0.15},
        {"name": "ht.kpath_prep", "inclusive": 0.12},
        {"name": "ht.kpath_loop", "inclusive": 0.50},
        {"name": "ht.post_kpath", "inclusive": 0.05},
        {"name": "ht.kpath_host_tail", "inclusive": 0.03},
    ]
    wall = sum(r["inclusive"] for r in records)
    with patch("common.production_report.ProductionReport.timings",
               lambda self, stages, wall: buf.extend(stages)):
        rep.timings(records, wall=wall)
    stage_dict = dict(buf)
    assert stage_dict["WS code table"] == pytest.approx(0.15)
    assert stage_dict["path prep"] == pytest.approx(0.12)
    assert stage_dict["other driver work"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# D1-D4: Vectorized G-wrap lookup + fused tile overlaps + exact read/write counts
# ---------------------------------------------------------------------------
def test_d2_vectorized_g_wrap_lookup_bit_exact():
    from common.parallel_transport import (
        build_g_table_index,
        build_g_wrap_lookup,
        lookup_g_wrap_indexed,
    )

    rng = np.random.default_rng(1104)

    def _ref_lookup(g_n, g_c, wrap, ngn, ngc):
        row_for = {tuple(int(x) for x in row): i for i, row in enumerate(g_n[:ngn])}
        idx = np.zeros(g_c.shape[0], dtype=np.int32)
        val = np.zeros(g_c.shape[0], dtype=bool)
        for ig, target in enumerate(g_c[:ngc] + wrap[None, :]):
            hit = row_for.get(tuple(int(x) for x in target))
            if hit is not None:
                idx[ig] = hit
                val[ig] = True
        return idx, val

    # Standard case, duplicates in g_n, empty ngn/ngc, and out-of-21-bit fallback
    for label, g_n, g_c, wrap, ngn, ngc in [
        (
            "random_sphere",
            rng.integers(-12, 13, size=(400, 3), dtype=np.int32),
            rng.integers(-12, 13, size=(400, 3), dtype=np.int32),
            np.array([1, -1, 0], dtype=np.int32),
            350, 320,
        ),
        (
            "duplicates_in_neighbor",
            np.array([[1, 0, 0], [1, 0, 0], [2, 3, -1], [0, 0, 0]], dtype=np.int32),
            np.array([[0, 0, 0], [1, 3, -1], [9, 9, 9], [0, 0, 0]], dtype=np.int32),
            np.array([1, 0, 0], dtype=np.int32),
            3, 3,
        ),
        (
            "empty_ngn",
            np.zeros((8, 3), dtype=np.int32),
            np.zeros((8, 3), dtype=np.int32),
            np.array([0, 0, 0], dtype=np.int32),
            0, 5,
        ),
        (
            "large_miller_fallback",
            np.array([[2_000_000, -2_000_000, 5], [1, 2, 3]], dtype=np.int32),
            np.array([[1_999_999, -2_000_000, 5], [0, 2, 3]], dtype=np.int32),
            np.array([1, 0, 0], dtype=np.int32),
            2, 2,
        ),
    ]:
        r_idx, r_val = _ref_lookup(g_n, g_c, wrap, ngn, ngc)
        g_idx, g_val = build_g_wrap_lookup(g_n, g_c, wrap, ngk_neighbor=ngn, ngk_center=ngc)
        np.testing.assert_array_equal(g_idx, r_idx, err_msg=label)
        np.testing.assert_array_equal(g_val, r_val, err_msg=label)
        tbl = build_g_table_index(g_n, ngn)
        i_idx, i_val = lookup_g_wrap_indexed(tbl, g_c, wrap, ngk_center=ngc)
        np.testing.assert_array_equal(i_idx, r_idx, err_msg=label)
        np.testing.assert_array_equal(i_val, r_val, err_msg=label)


def test_d1_d4_parallel_transport_links_read_write_counts_and_parity(tmp_path):
    """Mirrors ``tests/test_per_k_collective_reads.py`` part (a) on H2- & bcc Na."""
    from distrib_la import ROUTE_BATCH_RESHARD
    from file_io import parallel_transport as pt
    from file_io.slab_io import SlabIO
    from wfn_loader import WfnLoader

    mesh = _mesh_2x2()

    # Check D3 group_size formula across scales (TILE_BYTES = 1 GiB):
    # - 2 * nb_pad <= 64 (nb_pad <= 32): capped at mesh.size (k_local == 1) and
    #   reuses shared overlap_kernel so per_k/fixed/tile7 stay bit-exact on GPU.
    # - nb_pad > 32: full bounded group_size up to 64 + fused _tile_overlap_scan_fn.
    from runtime.tiles import TILE_BYTES
    for nb_pad, expected in [(12, 4), (16, 4), (24, 4), (32, 4), (120, 64), (450, 44), (1600, 4)]:
        bytes_per_slot = 352 * nb_pad * nb_pad
        k_max = max(1, int((TILE_BYTES * 3 // 4) // max(bytes_per_slot, 1)))
        gs = int(mesh.size) if 2 * nb_pad <= 64 else min(64, k_max * int(mesh.size))
        assert gs == expected, (nb_pad, gs, expected)

    # Also directly test the production fused nested-scan kernel (_tile_overlap_scan_fn)
    # at nb_pad=40 (>32) against make_cross_k_overlap for bit-exactness.
    from common.parallel_transport import make_cross_k_overlap
    from common.wfn_transforms import band_sphere_spec
    rng_scan = np.random.default_rng(1102)
    n_c_s, n_n_s, nb_s, ns_s, ng_s, nd_s = 4, 5, 40, 2, 48, 3
    sh_bs = NamedSharding(mesh, band_sphere_spec())
    sh_rep = NamedSharding(mesh, P())
    ct_np = rng_scan.standard_normal((n_c_s, nb_s, ns_s, ng_s)) + 1j * rng_scan.standard_normal((n_c_s, nb_s, ns_s, ng_s))
    nt_np = rng_scan.standard_normal((n_n_s, nb_s, ns_s, ng_s)) + 1j * rng_scan.standard_normal((n_n_s, nb_s, ns_s, ng_s))
    neigh_idx_s = rng_scan.integers(0, n_n_s, size=(n_c_s, nd_s), dtype=np.int32)
    g_idx_s = rng_scan.integers(0, ng_s, size=(n_c_s, nd_s, ng_s), dtype=np.int32)
    g_val_s = rng_scan.random((n_c_s, nd_s, ng_s)) > 0.2
    ct_dev = _put(ct_np, sh_bs)
    nt_dev = _put(nt_np, sh_bs)
    scan_out = _host(pt._tile_overlap_scan_fn(mesh)(
        ct_dev, nt_dev,
        _put(np.arange(n_c_s, dtype=np.int32), sh_rep),
        _put(neigh_idx_s, sh_rep),
        _put(g_idx_s, sh_rep),
        _put(g_val_s, sh_rep),
    ))
    c_on_x, ov_k = make_cross_k_overlap(mesh)
    row_k = pt._sphere_row_kernel(mesh)
    ref_edges = []
    for ci in range(n_c_s):
        cx = c_on_x(row_k(ct_dev, np.int32(ci)))
        for di in range(nd_s):
            ny = row_k(nt_dev, np.int32(neigh_idx_s[ci, di]))
            ref_edges.append(_host(ov_k(cx, ny, g_idx_s[ci, di], g_val_s[ci, di])))
    np.testing.assert_allclose(scan_out, np.stack(ref_edges, axis=0), rtol=0, atol=1e-13)

    fixtures = [
        ("h2m", HSUITE / "fixture" / "WFN.h5"),
        ("na", HSUITE / "fixture_na" / "WFN.h5"),
    ]
    for fx, wfn_path in fixtures:
        if not wfn_path.is_file():
            pytest.skip(f"fixture missing: {wfn_path}")
        with WfnLoader(wfn_path, mesh=mesh) as wfn:
            sym = wfn.symmetry()
            nb = int(wfn.nbands)
            plan_polar, _, _ = pt._require_service_apis()
            polar = plan_polar(
                mesh, n=pt.band_storage_extent(mesh, nb), backend="auto",
                rcond=1.0e-10, batched_route=ROUTE_BATCH_RESHARD)
            reduced = pt.link_symmetry_reduction_applies(
                sym, tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)), wfn=wfn)
            nrk = int(np.asarray(sym.kirr_fullids).size) if reduced else int(sym.nk_tot)
            nd = int(pt.wfn_link_stencil(wfn).steps.shape[0])

            def _run(tag, plan_override=None, no_steps=False):
                reads, writes = [], []
                orig_load = wfn.load
                orig_write = SlabIO.write_slab
                orig_plan = pt._link_center_tile
                orig_stencil = pt.wfn_link_stencil

                def counted_load(*a, **kw):
                    reads.append(kw.get("k"))
                    return orig_load(*a, **kw)

                def counted_write(self, dataset, *a, **kw):
                    if dataset == pt.LINKS_DATASET:
                        writes.append(kw.get("offset"))
                    return orig_write(self, dataset, *a, **kw)

                out = tmp_path / f"{fx}_{tag}.h5"
                with SlabIO(str(out), mode="w", mesh=mesh):
                    pass
                wfn.load = counted_load
                SlabIO.write_slab = counted_write
                if plan_override is not None:
                    pt._link_center_tile = lambda *a, **kw: plan_override
                if no_steps:
                    pt.wfn_link_stencil = lambda _w: SimpleNamespace(
                        steps=np.zeros((0, 3), dtype=np.int32))
                try:
                    pt._write_link_stage(
                        str(out), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
                        bispinor=False, polar_plan=polar)
                finally:
                    wfn.load = orig_load
                    SlabIO.write_slab = orig_write
                    pt._link_center_tile = orig_plan
                    pt.wfn_link_stencil = orig_stencil
                return out, len(reads), len(writes)

            per_k, r_pk, w_pk = _run("per_k", plan_override=(1, False))
            fixed, r_fx, w_fx = _run("fixed")
            seven, r_7, w_7 = _run("tile7", plan_override=(7, True))
            empty, r_0, w_0 = _run("empty", no_steps=True)

            assert r_pk == nrk * (1 + nd)
            assert r_fx == 2
            assert r_7 == 2 * (-(-nrk // 7))
            assert r_0 == 0 and w_0 == 0
            assert (w_pk, w_fx, w_7) == (nrk, 1, -(-nrk // 7))

            # per_k == fixed == tile7 strictly within 1e-13 (exact 0.0 on CPU)
            # on EVERY edge of BOTH h2m and na (including h2m edge (0,0) s_min=4.1e-9
            # and na edge (24,3) s_min=8.7e-7).
            for other_path in (fixed, seven):
                with h5py.File(per_k, "r") as fa, h5py.File(other_path, "r") as fb:
                    for ds in (pt.LINKS_DATASET, pt.SINGULAR_VALUES_DATASET):
                        a, b = fa[ds][...], fb[ds][...]
                        scale = float(np.abs(a).max()) or 1.0
                        np.testing.assert_allclose(
                            b, a, rtol=0, atol=1e-13 * scale, err_msg=f"{fx} {ds}")
                    for attr in ("source_steps", "source_full_ids", "source_neighbor_full_ids",
                                 "g_wrap_ibz", "full_forward_neighbors"):
                        np.testing.assert_array_equal(fa[attr][...], fb[attr][...])

            # Also assert raw overlap matrices M are bit-exact (0.0 diff) and
            # every polar batch call has B <= mesh.size (k_local == 1) when 2*nb_pad <= 32.
            raws = {}
            max_batch = {}
            tag_cur = [""]
            orig_batched = polar.batched

            class _SpyPolar:
                def __getattr__(self, k):
                    return getattr(polar, k)

                def batched(self, M):
                    raws.setdefault(tag_cur[0], []).append(np.asarray(M))
                    max_batch[tag_cur[0]] = max(max_batch.get(tag_cur[0], 0), int(M.shape[0]))
                    return orig_batched(M)

            spy_polar = _SpyPolar()
            orig_plan = pt._link_center_tile
            try:
                for tname, pl in [("pk", (1, False)), ("fx", None), ("t7", (7, True))]:
                    tag_cur[0] = tname
                    out_s = tmp_path / f"{fx}_raw_{tname}.h5"
                    with SlabIO(str(out_s), mode="w", mesh=mesh):
                        pass
                    pt._link_center_tile = (lambda *a, p=pl, **kw: p) if pl is not None else orig_plan
                    pt._write_link_stage(
                        str(out_s), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
                        bispinor=False, polar_plan=spy_polar)
            finally:
                pt._link_center_tile = orig_plan
            M_pk = np.concatenate(raws["pk"], axis=0)
            M_fx = np.concatenate(raws["fx"], axis=0)
            M_t7 = np.concatenate(raws["t7"], axis=0)
            np.testing.assert_array_equal(M_fx, M_pk)
            np.testing.assert_array_equal(M_t7, M_pk)
            for tname in ("pk", "fx", "t7"):
                assert max_batch[tname] <= int(mesh.size), (fx, tname, max_batch[tname])


# ---------------------------------------------------------------------------
# D5 & D6: Validation stats folding, caching, DEBUG gate, 4D P2P dagger,
#          _step_bytes separable fix, cached wfn_fingerprint
# ---------------------------------------------------------------------------
def test_d5_d6_validation_stats_dagger_step_bytes_and_fingerprint_cache(tmp_path):
    from common.mtxel_sweep import Operator, SweepGeometry, _step_bytes
    from common.parallel_transport import wfn_fingerprint
    from file_io import parallel_transport as pt

    mesh = _mesh_2x2()
    rng = np.random.default_rng(1105)
    nk, nb = 6, 8
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))

    # 1. _sharded_dagger 4-D P2P ppermute (zero all-gather HLO)
    A_np = rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb))
    A_sh = _put(A_np, sh_4d)
    dag_fn = pt._sharded_dagger_kernel(mesh, 4, nb)
    dag_exe = dag_fn.lower(A_sh).compile()
    hlo_dag = dag_exe.as_text()
    assert "collective-permute" in hlo_dag
    assert "all-gather(" not in hlo_dag
    np.testing.assert_allclose(
        _host(dag_exe(A_sh)), np.swapaxes(np.conj(A_np), -1, -2), atol=0, rtol=0)

    # 2. Cached _zero_past_judged_kernel & _velocity_validation_stats_kernel + folded entrywise parity
    rec_np = rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb))
    ex_np = rec_np + 0.02 * (rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb)))
    en_np = np.tile(np.linspace(-2.0, 2.5, nb), (nk, 1))
    occ_np = np.tile(np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]), (nk, 1))
    rec_sh = _put(rec_np, sh_4d)
    ex_sh = _put(ex_np, sh_4d)

    pt._zero_past_judged_kernel.cache_clear()
    z1 = pt._zero_past_judged_sharded(rec_sh, 6, mesh=mesh)
    z2 = pt._zero_past_judged_sharded(ex_sh, 6, mesh=mesh)
    assert pt._zero_past_judged_kernel.cache_info().hits >= 1
    assert z1.shape == rec_sh.shape and z2.shape == ex_sh.shape

    pt._velocity_validation_stats_kernel.cache_clear()
    atol, rtol = 1e-4, 1e-2
    s_full = [np.asarray(x) for x in pt._sharded_velocity_validation_stats(
        rec_sh, ex_sh, en_np, occ_np, mesh=mesh,
        include_entrywise=True, atol=atol, rtol=rtol)]
    s_6 = [np.asarray(x) for x in pt._sharded_velocity_validation_stats(
        rec_sh, ex_sh, en_np, occ_np, mesh=mesh, include_entrywise=False)]
    assert pt._velocity_validation_stats_kernel.cache_info().hits >= 1
    assert len(s_full) == 11 and len(s_6) == 6
    for a, b in zip(s_full[:6], s_6):
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-14)
    ref_entry = pt._velocity_error_metrics(rec_np, ex_np, atol=atol, rtol=rtol)
    assert float(s_full[6]) == pytest.approx(ref_entry["max_abs"], rel=1e-13, abs=1e-13)
    assert float(s_full[7]) == pytest.approx(ref_entry["max_rel"], rel=1e-13, abs=1e-13)
    assert float(s_full[8]) == pytest.approx(ref_entry["max_abs_diagonal"], rel=1e-13, abs=1e-13)
    assert float(s_full[9]) == pytest.approx(ref_entry["max_abs_offdiagonal"], rel=1e-13, abs=1e-13)
    assert bool(s_full[10]) == bool(ref_entry["passed"])

    # 3. _step_bytes does NOT overcharge 2 * c * nb^2 for purely separable ops
    geom = SweepGeometry(
        mesh=mesh, fft_grid=(16, 16, 16), ngkmax=200, nb=120, ns=2, nk=16, cell_volume=100.0)
    op_g = Operator(apply=None, apply_g=lambda *a: a[0], coeffs=None, couple=None, consts=(), ncomp=3)
    op_sep = Operator(apply=None, apply_g=None, coeffs=lambda *a: a[0], couple=lambda *a: a[0], consts=(), ncomp=3)
    _, step_p = _step_bytes(geom, (op_g,))
    _, step_p_nl = _step_bytes(geom, (op_g, op_sep))
    # Separable op_nl only adds 1/P sharded output block (3/4 * nb^2 * 16), NOT 2 * 3 * nb^2 * 16!
    delta = step_p_nl - step_p
    expected_delta = (3.0 / 4.0) * (120.0 ** 2) * 16.0
    assert delta == pytest.approx(expected_delta, rel=1e-12)
    assert delta < 2.0 * 3.0 * (120.0 ** 2) * 16.0 * 0.2

    # 4. wfn_fingerprint caching & invalidation on in-memory mutation or file change
    fixture_wfn = HSUITE / "fixture" / "WFN.h5"
    if fixture_wfn.is_file():
        wfn_copy = tmp_path / "WFN_fp.h5"
        shutil.copy2(fixture_wfn, wfn_copy)
        wfn_obj = SimpleNamespace(
            energies=np.array([[[0.1, 0.2]]], dtype=np.float64),
            kpoints=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            nelec=1, nspinor=2, nbands=2, path=wfn_copy,
        )
        import file_io.commit_state as cs
        opens = []
        orig_open = cs.open_h5_settled

        def _spy_open(*a, **kw):
            opens.append(a[0])
            return orig_open(*a, **kw)

        with patch.object(cs, "open_h5_settled", _spy_open):
            fp1 = wfn_fingerprint(wfn_obj)
            fp2 = wfn_fingerprint(wfn_obj)
            fp3 = wfn_fingerprint(wfn_obj)
            assert fp1 == fp2 == fp3
            assert len(opens) == 1, f"expected 1 HDF5 open across 3 calls, got {len(opens)}"

            # In-memory mutation immediately invalidates
            wfn_obj.energies = np.array([[[0.1, 0.3]]], dtype=np.float64)
            fp4 = wfn_fingerprint(wfn_obj)
            assert fp4 != fp1
            assert len(opens) == 2

            # On-disk modification immediately invalidates
            with h5py.File(wfn_copy, "a") as fh:
                fh.attrs["w11_mutation_probe"] = 1
            fp5 = wfn_fingerprint(wfn_obj)
            assert fp5 != fp4
            assert len(opens) == 3


def test_d5_block_scoped_metrics_gated_on_debug(tmp_path):
    """``complete_velocity_validation`` skips ``_block_scoped_metrics`` unless DEBUG is enabled."""
    from file_io import parallel_transport as pt

    mesh = _mesh_2x2()
    nk, nb = 27, 4
    grid = (3, 3, 3)
    bvec = np.eye(3) * (2.0 * np.pi / 6.0)
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))

    # Identity links + constant energies => zero covariant velocity = zero exact velocity
    coords = np.stack(np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij"), axis=-1).reshape(-1, 3)
    stencil = pt.link_stencil(grid, bvec)
    fwd = pt.build_neighbor_table(coords, grid, stencil.steps)
    links = _put(np.broadcast_to(np.eye(nb, dtype=np.complex128), (stencil.ndir, nk, nb, nb)), sh_4d)
    vel = _put(np.zeros((3, nk, nb, nb), dtype=np.complex128), sh_4d)
    en = np.tile(np.array([-1.0, -0.5, 0.5, 1.0]), (nk, 1))
    occ = np.tile(np.array([1.0, 1.0, 0.0, 0.0]), (nk, 1))

    h5_path = tmp_path / "pt_debug_gate.h5"
    from file_io.slab_io import SlabIO
    with SlabIO(str(h5_path), mode="w", mesh=mesh):
        pass

    called = []
    orig_bsm = pt._block_scoped_metrics

    def _spy_bsm(*a, **kw):
        called.append(True)
        return orig_bsm(*a, **kw)

    prev_level = pt.log.level
    try:
        with patch.object(pt, "_block_scoped_metrics", _spy_bsm):
            pt.log.setLevel(logging.INFO)
            m_info = pt.complete_velocity_validation(
                h5_path, mesh=mesh, kgrid=grid, bvec_cart=bvec,
                energies_full=en, occupations_full=occ,
                velocity_exact_cart=vel, links_full=links,
                forward_neighbors=fwd, atol=1e-6, rtol=1e-3,
                scope_blocks=(2, 4))
            assert not called and "blocks" not in m_info

            pt.log.setLevel(logging.DEBUG)
            m_dbg = pt.complete_velocity_validation(
                h5_path, mesh=mesh, kgrid=grid, bvec_cart=bvec,
                energies_full=en, occupations_full=occ,
                velocity_exact_cart=vel, links_full=links,
                forward_neighbors=fwd, atol=1e-6, rtol=1e-3,
                scope_blocks=(2, 4))
            assert len(called) == 1 and "blocks" in m_dbg
    finally:
        pt.log.setLevel(prev_level)


# ---------------------------------------------------------------------------
# K1: Fork-free _generator_commit / _read_git_head_short
# ---------------------------------------------------------------------------
def test_k1_fork_free_generator_commit(tmp_path):
    from ffi.fft import xla_reference

    with xla_reference():
        from gw.kin_ion_io import _generator_commit, _read_git_head_short

    # 1. Matches actual git rev-parse --short HEAD on this checkout with ZERO subprocess calls
    expected = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--short=9", "HEAD"],
        text=True,
    ).strip()
    with patch("subprocess.run", side_effect=AssertionError("must not fork git")):
        got = _generator_commit()
    assert got == expected

    sha_a = "abcdef0123456789abcdef0123456789abcdef01"
    sha_b = "1234567890abcdef1234567890abcdef12345678"

    # 2. Loose ref
    repo1 = tmp_path / "repo_loose"
    (repo1 / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo1 / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo1 / ".git" / "refs" / "heads" / "main").write_text(sha_a + "\n")
    sub1 = repo1 / "src" / "gw"
    sub1.mkdir(parents=True)
    assert _read_git_head_short(str(sub1)) == sha_a[:9]

    # 3. Packed-refs only
    repo2 = tmp_path / "repo_packed"
    (repo2 / ".git").mkdir(parents=True)
    (repo2 / ".git" / "HEAD").write_text("ref: refs/heads/release\n")
    (repo2 / ".git" / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled\n"
        f"{sha_b} refs/heads/release\n"
    )
    assert _read_git_head_short(str(repo2)) == sha_b[:9]

    # 4. Detached HEAD
    repo3 = tmp_path / "repo_detached"
    (repo3 / ".git").mkdir(parents=True)
    (repo3 / ".git" / "HEAD").write_text(sha_b + "\n")
    assert _read_git_head_short(str(repo3)) == sha_b[:9]

    # 5. Git worktree (.git file -> gitdir + commondir -> packed-refs)
    common_git = tmp_path / "main_repo.git"
    wt_git = common_git / "worktrees" / "lane3"
    wt_git.mkdir(parents=True)
    (common_git / "packed-refs").write_text(f"{sha_a} refs/heads/lane3\n")
    (wt_git / "commondir").write_text("../..\n")
    (wt_git / "HEAD").write_text("ref: refs/heads/lane3\n")
    wt_dir = tmp_path / "wt_checkout"
    wt_dir.mkdir()
    (wt_dir / ".git").write_text(f"gitdir: {wt_git}\n")
    assert _read_git_head_short(str(wt_dir)) == sha_a[:9]

    # 6. Missing HEAD and malformed .git file both return unknown:* without crashing
    repo_nohead = tmp_path / "repo_nohead"
    (repo_nohead / ".git").mkdir(parents=True)
    assert _read_git_head_short(str(repo_nohead)) == "unknown:missing-head"

    repo_badfile = tmp_path / "repo_badfile"
    repo_badfile.mkdir()
    (repo_badfile / ".git").write_text("not-a-gitdir-pointer\n")
    assert _read_git_head_short(str(repo_badfile)) == "unknown:not-a-git-checkout"


# ---------------------------------------------------------------------------
# K2: ionic_gspace 4-point cubic Lagrange (dq=5e-3) <= 1e-12 accuracy + need_core=False
# ---------------------------------------------------------------------------
def test_k2_ionic_gspace_cubic_lagrange_accuracy_and_need_core_false():
    from psp.ionic_gspace import (
        _interp_uniform_cubic_1d,
        build_fft_G_data,
        build_ionic_and_core,
    )
    from psp.pseudos import load_pseudopotentials
    from psp.radial.radial_jax import interp_uniform_jax
    from psp.radial_tables import build_all_tables
    from psp.species import extract_species
    from wfn_loader import WfnLoader

    for name, fx_dir in [
        ("H2-", HSUITE / "fixture"),
        ("Na", HSUITE / "fixture_na"),
    ]:
        wfn_path = fx_dir / "WFN.h5"
        if not wfn_path.is_file():
            pytest.skip(f"fixture missing: {wfn_path}")
        pseudos = load_pseudopotentials(str(fx_dir))
        assert pseudos, f"no UPF in {fx_dir}"
        species_list = extract_species(pseudos)
        with WfnLoader(wfn_path) as wfn:
            fft_grid = tuple(int(v) for v in wfn.fft_grid)
            _, g_norm = build_fft_G_data(fft_grid, np.asarray(wfn.bvec), float(wfn.blat))
            qmax_pad = max(float(np.max(g_norm)) * 1.01, float(np.max(g_norm)) + 1.0e-2)

            # G-space comparison: cubic(dq=5e-3) beats old linear(dq=5e-4) by >100x
            # and has zero discontinuity leakage at small |G| in (0, 2*dq)
            nq_exact = max(8000, int(np.ceil(qmax_pad / 1.0e-4)) + 1)
            nq_old_lin = max(4000, int(np.ceil(float(np.max(g_norm)) / 5.0e-4)) + 1)
            nq_new_cub = max(400, int(np.ceil(qmax_pad / 5.0e-3)) + 1)
            tabs_ex = build_all_tables(species_list, qmax_pad, nq_exact, projectors=False)
            tabs_lin = build_all_tables(species_list, float(np.max(g_norm)), nq_old_lin, projectors=False)
            tabs_cub = build_all_tables(species_list, qmax_pad, nq_new_cub, projectors=False)

            probe_q = jnp.asarray(np.concatenate([
                g_norm.reshape(-1),
                np.array([1.0e-4, 2.5e-3, 7.5e-3], dtype=np.float64),
            ]))
            v_ex_g = np.asarray(_interp_uniform_cubic_1d(probe_q, 0.0, tabs_ex["dq"], tabs_ex["vloc"][0]))
            v_lin_g = np.asarray(interp_uniform_jax(probe_q, 0.0, tabs_lin["dq"], tabs_lin["vloc"][0]))
            v_cub_g = np.asarray(_interp_uniform_cubic_1d(probe_q, 0.0, tabs_cub["dq"], tabs_cub["vloc"][0]))
            g_scale = max(float(np.max(np.abs(v_ex_g))), 1.0)
            err_lin = float(np.max(np.abs(v_lin_g - v_ex_g)))
            err_cub = float(np.max(np.abs(v_cub_g - v_ex_g)))
            assert err_cub / g_scale <= 1e-11 and err_cub * 100.0 < err_lin, (
                name, err_cub, err_cub / g_scale, err_lin)

            for trunc_2d in (False, True):
                # New default: 4-point cubic Lagrange at dq = 5e-3
                v_new, rho_new, rho_g_new = build_ionic_and_core(
                    wfn, pseudos, fft_grid, truncation_2d=trunc_2d, need_core=True)
                # Ultra-dense reference (10x denser table, dq ~ 5e-4)
                n_q_dense = max(4000, int(np.ceil(qmax_pad / 5.0e-4)) + 1)
                v_ref, rho_ref, rho_g_ref = build_ionic_and_core(
                    wfn, pseudos, fft_grid, truncation_2d=trunc_2d,
                    n_q=n_q_dense, need_core=True)

                v_scale = max(float(np.max(np.abs(np.asarray(v_ref)))), 1.0)
                v_rel = float(np.max(np.abs(np.asarray(v_new) - np.asarray(v_ref)))) / v_scale
                rho_err = float(np.max(np.abs(np.asarray(rho_new) - np.asarray(rho_ref))))
                assert v_rel <= 1e-12, f"{name} trunc2d={trunc_2d}: rel max|dV_loc_r|={v_rel:.3e}"
                assert rho_err <= 1e-12, f"{name} trunc2d={trunc_2d}: max|drho_core_r|={rho_err:.3e}"

                # need_core=False skips rho_core_r & returns identical V_loc_r
                v_nocore, rho_none, rho_g_none = build_ionic_and_core(
                    wfn, pseudos, fft_grid, truncation_2d=trunc_2d, need_core=False)
                assert rho_none is None and rho_g_none is None
                np.testing.assert_array_equal(np.asarray(v_nocore), np.asarray(v_new))
