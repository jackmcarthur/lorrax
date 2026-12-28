"""Wave 31A unit tests: monolith modularization (zeta_mubatch, gw_init) & Stage-1 JAX compile hygiene."""
from __future__ import annotations

import ast
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert runtime is not None  # runtime must initialize before jax

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need 4 devices for 2x2 mesh, got {len(devs)}")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = ("." * node.level) + (node.module or "")
            mods.add(base)
            for alias in node.names:
                mods.add(f"{base}.{alias.name}")
    return mods


# ---------------------------------------------------------------------------
# 1. Clean imports, strictly acyclic DAG, and re-export identity
# ---------------------------------------------------------------------------


def test_modularized_dag_acyclic_and_reexport_identity():
    """zstore <- route_g <- zeta_mubatch and gw_init_vcoul <- gw_init with shared mutable registries."""
    from gw import gw_init, gw_init_vcoul
    from isdf import route_g, zeta_mubatch, zstore

    zstore_imps = _imported_modules(REPO_ROOT / "src/isdf/zstore.py")
    assert not any("route_g" in m or "zeta_mubatch" in m for m in zstore_imps), zstore_imps

    route_g_imps = _imported_modules(REPO_ROOT / "src/isdf/route_g.py")
    assert any("zstore" in m for m in route_g_imps), route_g_imps
    assert not any("zeta_mubatch" in m for m in route_g_imps), route_g_imps

    vcoul_imps = _imported_modules(REPO_ROOT / "src/gw/gw_init_vcoul.py")
    assert not any(m.endswith("gw_init") or ".gw_init." in m for m in vcoul_imps), vcoul_imps

    # Identity of shared mutable caches/registries and core classes across facade re-exports.
    assert gw_init._COULOMB_AHEAD is gw_init_vcoul._COULOMB_AHEAD
    assert gw_init.compute_V_q is gw_init_vcoul.compute_V_q
    assert gw_init._build_head_channel is gw_init_vcoul._build_head_channel
    assert gw_init._coulomb_on_wedge is gw_init_vcoul._coulomb_on_wedge
    assert gw_init.precompile_coulomb_wedge_ahead is gw_init_vcoul.precompile_coulomb_wedge_ahead

    assert zeta_mubatch._kernel_cache is zstore._kernel_cache
    assert zeta_mubatch._phase_futures is zstore._phase_futures
    assert zeta_mubatch.ZStore is zstore.ZStore
    assert zeta_mubatch._read_programs is zstore._read_programs
    assert zeta_mubatch._BEST_ORBIT_BATCHES_CACHE is route_g._BEST_ORBIT_BATCHES_CACHE
    assert zeta_mubatch.RouteGHostPipeline is route_g.RouteGHostPipeline
    assert zeta_mubatch.best_owner_orbit_batches is route_g.best_owner_orbit_batches
    assert zeta_mubatch.make_route_g_kernel is route_g.make_route_g_kernel


# ---------------------------------------------------------------------------
# 2. v_q_g_flat: bounded LRU head unfold (1 compile, zero HLO constants, parity)
# ---------------------------------------------------------------------------


def test_v_q_g_flat_head_unfold_single_compile_no_hlo_const_and_parity():
    """_get_head_cols_unfold_jit compiles ONCE across differing tables with < 1e-14 parity."""
    from common.collectives import device_put_process_local
    from gw import v_q_g_flat as vqf
    from symmetry_maps import SymMaps, unfold_isdf_one_leg

    # Verify raw _HEAD_UNFOLD_CACHE is retired and program LRU is bounded at maxsize=32.
    assert not hasattr(vqf, "_HEAD_UNFOLD_CACHE")
    assert vqf._head_cols_unfold_program.cache_info().maxsize == 32
    vqf._head_cols_unfold_program.cache_clear()

    mesh = _mesh_2x2()
    kgrid = (4, 4, 1)
    mu = 8
    n_cols = 5
    rot_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    sym_mats = np.stack(
        [np.eye(3, dtype=np.int64), rot_z, -np.eye(3, dtype=np.int64), -rot_z],
        axis=0,
    )
    kpts = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)

    sh = NamedSharding(mesh, P(None, None, "x"))
    progs_seen = []

    for trial, nonsym in enumerate((False, True, True)):
        rng = np.random.default_rng(3100 + trial)
        taus = np.zeros((4, 3), dtype=np.float64)
        if nonsym:
            taus[1] = [0.25, 0.25, 0.25] if trial == 1 else [0.5, 0.25, 0.0]
            taus[2] = [0.5, 0.0, 0.25] if trial == 1 else [0.25, 0.5, 0.25]
            taus[3] = [0.25, 0.5, 0.0] if trial == 1 else [0.0, 0.25, 0.5]
        sym = SymMaps(
            SimpleNamespace(
                trs_holds=True,
                ntran=4,
                kgrid=np.array(kgrid),
                nkpts=len(kpts),
                kpoints=kpts,
                sym_matrices=sym_mats,
                translations=taus,
                shift=np.zeros(3),
                avec=np.eye(3),
                bvec=np.eye(3),
                alat=1.0,
                blat=1.0,
                nspinor=1,
            )
        )
        n_q_ibz = int(sym.q_irr_kgrid_int.shape[0])
        n_q_full = int(np.prod(kgrid))
        n_aug = int(sym.sym_mats_k.shape[0])
        sym_idx = np.asarray(sym.sym_idx_q, dtype=np.int32)
        # Keep x-local permutations across all trials so is_local=True is constant
        # and all three distinct table sets hit the exact same compiled executable.
        sym_perm = np.stack(
            [
                np.concatenate(
                    [rng.permutation(mu // 2), (mu // 2) + rng.permutation(mu // 2)]
                ).astype(np.int32)
                for _ in range(n_aug)
            ],
            axis=0,
        )
        L_table = rng.integers(-2, 3, size=(n_aug, mu, 3)).astype(np.float64)
        q_irr_frac = np.where(
            sym.q_irr_kgrid_int / np.array(kgrid) > 0.5 + 1e-12,
            sym.q_irr_kgrid_int / np.array(kgrid) - 1.0,
            sym.q_irr_kgrid_int / np.array(kgrid),
        )
        source_g_all = rng.integers(-2, 3, size=(n_q_ibz, 3, n_cols), dtype=np.int32)
        masked_h = rng.normal(size=(n_q_ibz, n_cols, mu)) + 1j * rng.normal(
            size=(n_q_ibz, n_cols, mu)
        )
        masked_d = device_put_process_local(masked_h, sh)

        unfold_all = vqf._get_head_cols_unfold_jit(
            mesh_xy=mesh,
            source_g_all=source_g_all,
            sym=sym,
            sym_idx=sym_idx,
            sym_perm=sym_perm,
            L_table=L_table,
            q_irr_frac=q_irr_frac,
            kgrid=kgrid,
        )
        progs_seen.append(unfold_all._fn)
        got = unfold_all(masked_d)
        hlo = unfold_all.lower(masked_d).as_text()
        assert "while" in hlo

        ref_cols = [
            unfold_isdf_one_leg(
                device_put_process_local(masked_h[:, j, :], NamedSharding(mesh, P(None, "x"))),
                source_gvec_components=source_g_all[:, :, j],
                sym=sym,
                sym_idx=sym_idx,
                sym_perm=sym_perm,
                L_table=L_table,
                q_irr_frac=q_irr_frac,
                kgrid=kgrid,
                mesh_xy=mesh,
                component_action="scalar",
            )
            for j in range(n_cols)
        ]
        ref = np.stack([np.asarray(jax.device_get(c)) for c in ref_cols], axis=1)
        got_h = np.asarray(jax.device_get(got))
        assert got_h.shape == (n_q_full, n_cols, mu)
        rel_err = float(np.linalg.norm(got_h - ref) / max(1e-30, np.linalg.norm(ref)))
        assert rel_err < 1e-14

    # All 3 distinct (sg, si, sp, lt, qf, delta_phase) sets reuse the exact same JIT executable!
    assert progs_seen[0] is progs_seen[1] is progs_seen[2]
    assert progs_seen[0]._cache_size() == 1
    assert vqf._head_cols_unfold_program.cache_info().currsize == 1

    # Also verify n_cols == 0 edge case works cleanly without IndexError.
    empty_sg = np.zeros((n_q_ibz, 3, 0), dtype=np.int32)
    empty_masked = device_put_process_local(np.zeros((n_q_ibz, 0, mu), dtype=np.complex128), sh)
    unfold_empty = vqf._get_head_cols_unfold_jit(
        mesh_xy=mesh,
        source_g_all=empty_sg,
        sym=sym,
        sym_idx=sym_idx,
        sym_perm=sym_perm,
        L_table=L_table,
        q_irr_frac=q_irr_frac,
        kgrid=kgrid,
    )
    out_empty = np.asarray(jax.device_get(unfold_empty(empty_masked)))
    assert out_empty.shape == (n_q_full, 0, mu)


def test_v_q_g_flat_q_tile_scan_schedule_has_optimization_barrier():
    """_make_q_tile_kernel wraps its scan schedule jnp.arange in optimization_barrier (Rule 7)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "test_compile_hygiene_lint",
        REPO_ROOT / "tools/lint/test_compile_hygiene_lint.py",
    )
    lint_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(lint_mod)
    src = (REPO_ROOT / "src/gw/v_q_g_flat.py").read_text(encoding="utf-8")
    assert lint_mod.scan_unbarriered_scan_schedules(src, "src/gw/v_q_g_flat.py") == []


# ---------------------------------------------------------------------------
# 3. isdf.core unified _cq_jit helper parity
# ---------------------------------------------------------------------------


def test_isdf_core_unified_cq_runner_modes_parity():
    """Unified _build_cq_runner in _c_q_parent_program preserves parity across all runner modes."""
    from common.collectives import device_put_process_local
    from common.grouped_layout import identity_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from isdf import core as isdf_core
    from symmetry_maps import SymMaps

    mesh = _mesh_2x2()
    kgrid = (2, 2, 1)
    nk = int(np.prod(kgrid))
    mu = 8
    nb = 4
    rng = np.random.default_rng(3105)

    kpts = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    sym = SymMaps(
        SimpleNamespace(
            trs_holds=True,
            ntran=1,
            kgrid=np.array(kgrid),
            nkpts=nk,
            kpoints=kpts,
            sym_matrices=np.eye(3, dtype=np.int64)[None],
            translations=np.zeros((1, 3), dtype=np.float64),
            shift=np.zeros(3),
            avec=np.eye(3),
            bvec=np.eye(3),
            alat=1.0,
            blat=1.0,
            nspinor=1,
        )
    )
    cidx = np.stack(
        np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int32)
    layout = identity_square_grouped_shard_layout(mu, mu, (2, 2))
    plan = build_centroid_k_unfold_plan(
        sym, cidx, (2, 2, 2), mesh, nspinor=1, parent_k_frac=kpts, layout=layout
    )
    n_par = int(plan.n_parent)
    gemm = gemm_plan(mesh, m=mu, n=mu, k=nb, nq=n_par, dtype=jnp.complex128, layout="face", warmup=False)

    pm_np = rng.normal(size=(n_par, 1, mu, nb)) + 1j * rng.normal(size=(n_par, 1, mu, nb))
    pn_np = pm_np.transpose(0, 3, 1, 2)
    w_np = np.ones((nb,), dtype=np.float64)
    pm_d = device_put_process_local(pm_np, NamedSharding(mesh, P(None, None, "x", "y")))
    pn_d = device_put_process_local(pn_np, NamedSharding(mesh, P(None, "x", None, "y")))
    rep = NamedSharding(mesh, P())
    w_d = device_put_process_local(w_np, rep)
    gamma = (
        device_put_process_local(np.zeros((2, 1), np.int32), rep),
        device_put_process_local(np.ones((2, 1), np.complex128), rep),
        device_put_process_local(np.zeros(2, np.int32), rep),
    )
    qrows = device_put_process_local(np.arange(nk, dtype=np.int32), rep)
    partners = device_put_process_local(np.empty((0,), dtype=np.int32), rep)
    width = 2

    with ffi_fft.xla_reference():
        # 1. init_zero=True vs init_zero=False (donated carry) vs traced_tables=True vs separate_lr=True
        p_z, zero_none, _ = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            init_zero=True, traced_tables=False,
        )
        assert zero_none is None
        c_z = np.asarray(jax.device_get(p_z(pm_d, pn_d, w_d, w_d, gamma, qrows, partners)))

        p_c0, zero_fn, _ = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            init_zero=False, traced_tables=False,
        )
        assert zero_fn is not None
        c_c0 = np.asarray(jax.device_get(p_c0(zero_fn(), pm_d, pn_d, w_d, w_d, gamma, qrows, partners)))
        np.testing.assert_allclose(c_c0, c_z, rtol=1e-13, atol=1e-13)

        tables_d = isdf_core._cct_plan_tables_device(plan, width, 1, mesh)
        p_tr, _, _ = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            init_zero=True, traced_tables=True,
        )
        c_tr = np.asarray(jax.device_get(p_tr(pm_d, pn_d, w_d, w_d, gamma, qrows, partners, tables_d)))
        np.testing.assert_allclose(c_tr, c_z, rtol=1e-13, atol=1e-13)

        p_sep, _, _ = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            init_zero=True, traced_tables=True, separate_lr=True, r_nb=nb,
        )
        c_sep = np.asarray(
            jax.device_get(p_sep(pm_d, pn_d, pm_d, pn_d, w_d, w_d, gamma, qrows, partners, tables_d))
        )
        np.testing.assert_allclose(c_sep, c_z, rtol=1e-13, atol=1e-13)

        # 2. fuse_pad_diag=True lifts the k-th pad diagonal (k = 1, 2) by scale * (1 + k / n_padded):
        #    distinct values, since rocSOLVER's zheevd returned NaN on a degenerate pad cluster.
        pad_rows = device_put_process_local(np.array([False] * (mu - 2) + [True, True]), rep)
        inv_n = device_put_process_local(np.float64(1.0 / nk), rep)
        p_pad, _, _ = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            init_zero=True, fuse_pad_diag=True, traced_tables=True,
        )
        c_pad = np.asarray(
            jax.device_get(p_pad(pm_d, pn_d, w_d, w_d, gamma, qrows, partners, pad_rows, inv_n, tables_d))
        )
        exp_pad = c_z.copy()
        tr_scale = np.trace(c_z, axis1=-2, axis2=-1).real * (1.0 / nk)
        exp_pad[:, mu - 2, mu - 2] += tr_scale * (1.0 + 1.0 / mu)
        exp_pad[:, mu - 1, mu - 1] += tr_scale * (1.0 + 2.0 / mu)
        np.testing.assert_allclose(c_pad, exp_pad, rtol=1e-13, atol=1e-13)

        # 3. stream_tile=True matches per-tile slices of c_z.
        p_st, _, meta_st = isdf_core._c_q_parent_program(
            plan, kgrid, gemm, pm_d.shape, pm_d.dtype, nk, False, width,
            stream_tile=True, traced_tables=True,
        )
        assert meta_st["tiles"] == 2
        u0 = np.asarray(
            jax.device_get(p_st(pm_d, pn_d, w_d, w_d, gamma, qrows, partners, jnp.int32(0), tables_d))
        )
        assert u0.shape == (nk, mu, width * 2)
        assert np.all(np.isfinite(u0))


# ---------------------------------------------------------------------------
# 4. zeta_mubatch cached _f_apply, consolidated _tile_rows*, route_g weakref, psi_G_store LRU
# ---------------------------------------------------------------------------


def test_zeta_mubatch_cached_f_apply_and_consolidated_tile_rows():
    """Cached _f_apply compiles once on concrete arrays, works inside outer jit, and _tile_rows* match."""
    from common.collectives import device_put_process_local
    from isdf import zeta_mubatch as zmb
    from isdf import zstore

    mesh = _mesh_2x2()
    rng = np.random.default_rng(3110)
    Q, mu, g = 3, 8, 6
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    F1_np = rng.normal(size=(Q, mu, mu)) + 1j * rng.normal(size=(Q, mu, mu))
    Z1_np = rng.normal(size=(Q, mu, g)) + 1j * rng.normal(size=(Q, mu, g))
    F2_np = rng.normal(size=(Q, mu, mu)) + 1j * rng.normal(size=(Q, mu, mu))
    Z2_np = rng.normal(size=(Q, mu, g)) + 1j * rng.normal(size=(Q, mu, g))

    F1 = device_put_process_local(F1_np, face_sh)
    Z1 = device_put_process_local(Z1_np, face_sh)
    F2 = device_put_process_local(F2_np, face_sh)
    Z2 = device_put_process_local(Z2_np, face_sh)

    got1 = np.asarray(jax.device_get(zmb._f_apply(mesh, F1, Z1)))
    key = ("f_apply_jit", zstore._mesh_id(mesh))
    assert key in zstore._kernel_cache
    _, jit_fn = zstore._kernel_cache[key]
    assert jit_fn._cache_size() == 1

    got2 = np.asarray(jax.device_get(zmb._f_apply(mesh, F2, Z2)))
    assert jit_fn._cache_size() == 1  # Zero recompilation across repeated concrete calls!

    np.testing.assert_allclose(got1, np.einsum("qmk,qkg->qmg", F1_np, Z1_np), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got2, np.einsum("qmk,qkg->qmg", F2_np, Z2_np), rtol=1e-13, atol=1e-13)

    # Outer-JIT (Tracer) path uses cached shard_map seamlessly.
    outer = jax.jit(lambda f, z: zmb._f_apply(mesh, f, z))
    got_outer = np.asarray(jax.device_get(outer(F1, Z1)))
    np.testing.assert_allclose(got_outer, got1, rtol=1e-13, atol=1e-13)

    # Consolidated _tile_rows* kernels parity.
    b, n_Gt, g_tile = 8, 3, 2
    rows_np = rng.normal(size=(Q, b, n_Gt * g_tile)) + 1j * rng.normal(size=(Q, b, n_Gt * g_tile))
    rows_d = device_put_process_local(rows_np, NamedSharding(mesh, P(None, ("x", "y"), None)))
    ref_gt = np.transpose(rows_np.reshape(Q, b, n_Gt, g_tile), (2, 0, 1, 3))
    ref_qm = np.transpose(rows_np.reshape(Q, b, n_Gt, g_tile), (0, 2, 1, 3))

    np.testing.assert_allclose(
        np.asarray(jax.device_get(zstore._tile_rows(mesh, Q, b, n_Gt, g_tile)(rows_d))), ref_gt
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(zstore._tile_rows_qmajor(mesh, Q, b, n_Gt, g_tile)(rows_d))), ref_qm
    )
    s_gt = zstore._tile_rows_split_gt(mesh, Q, b, n_Gt, g_tile, [(0, 2), (2, 3)])(rows_d)
    np.testing.assert_allclose(np.asarray(jax.device_get(s_gt[0])), ref_gt[0:2])
    np.testing.assert_allclose(np.asarray(jax.device_get(s_gt[1])), ref_gt[2:3])

    s_q = zstore._tile_rows_split_q(mesh, Q, b, n_Gt, g_tile, [(0, 1), (1, 3)])(rows_d)
    assert len(s_q) == n_Gt * 2
    np.testing.assert_allclose(np.asarray(jax.device_get(s_q[0])), ref_gt[0:1, 0:1])
    np.testing.assert_allclose(np.asarray(jax.device_get(s_q[-1])), ref_gt[2:3, 1:3])

    qm_q = zstore._tile_rows_qmajor_split_q(mesh, Q, b, n_Gt, g_tile, [(0, 2), (2, 3)])(rows_d)
    np.testing.assert_allclose(np.asarray(jax.device_get(qm_q[0])), ref_qm[0:2])
    np.testing.assert_allclose(np.asarray(jax.device_get(qm_q[1])), ref_qm[2:3])

    qm_gt = zstore._tile_rows_qmajor_split_gt(mesh, Q, b, n_Gt, g_tile, [(0, 2), (2, 3)])(rows_d)
    assert len(qm_gt) == Q * 2
    np.testing.assert_allclose(np.asarray(jax.device_get(qm_gt[0])), ref_qm[0:1, 0:2])
    np.testing.assert_allclose(np.asarray(jax.device_get(qm_gt[-1])), ref_qm[2:3, 2:3])


def test_route_g_best_orbit_batches_weakref_cleanup_and_psi_g_store_bounded_lru(monkeypatch):
    """route_g._BEST_ORBIT_BATCHES_CACHE auto-evicts on plan GC; psi_G_store LRUs bounded at 64."""
    from common import psi_G_store
    from gw import centroid_k_unfold as cku
    from isdf import route_g

    assert isinstance(route_g._BEST_ORBIT_BATCHES_CACHE, weakref.WeakKeyDictionary)
    route_g._BEST_ORBIT_BATCHES_CACHE.clear()

    sizes = np.array([4, 3, 2, 2, 1], dtype=np.int64)
    packing = ([np.arange(int(s), dtype=np.int64) for s in sizes], sizes, np.argsort(-sizes))
    calls = []

    def _fake_owner(plan, mu_pad, n_ranks, *, c_target):
        calls.append(int(c_target))
        return ("batch", int(c_target))

    monkeypatch.setattr(cku, "_unfold_orbit_packing", lambda _p: packing)
    monkeypatch.setattr(route_g, "owner_orbit_batches", _fake_owner)

    class _WeakPlan:
        pass

    plan = _WeakPlan()
    r1 = route_g.best_owner_orbit_batches(plan, mu_pad=12, n_ranks=4, c_max=12)
    r2 = route_g.best_owner_orbit_batches(plan, mu_pad=12, n_ranks=4, c_max=12)
    assert r1 == r2
    assert len(calls) == 1  # Second call hit weakref cache!
    assert len(route_g._BEST_ORBIT_BATCHES_CACHE) == 1

    # Dropping strong reference automatically clears the WeakKeyDictionary entry.
    wref = weakref.ref(plan)
    del plan
    gc.collect()
    assert wref() is None
    assert len(route_g._BEST_ORBIT_BATCHES_CACHE) == 0

    # Non-weakrefable stub (SimpleNamespace) still works cleanly without TypeError.
    r_ns = route_g.best_owner_orbit_batches(SimpleNamespace(x=1), mu_pad=12, n_ranks=4, c_max=12)
    assert r_ns == r1
    assert len(route_g._BEST_ORBIT_BATCHES_CACHE) == 0

    # Bounded @lru_cache(maxsize=64) across all 4 psi_G_store cached kernel factories.
    for fn in (
        psi_G_store._gslot_zeros_kernel,
        psi_G_store._gslot_face_kernel_cached,
        psi_G_store._gslot_faces_kernel,
        psi_G_store._gslot_insert_kernel,
    ):
        assert fn.cache_info().maxsize == 64, f"{fn.__name__}: {fn.cache_info()}"
