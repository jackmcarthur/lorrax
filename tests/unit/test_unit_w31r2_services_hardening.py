"""Wave 31.5 Builder R2: Behavioral hardening tests for all 7 standalone services.

Covers every blocker and high finding fixed across:
1. ``distrib_la``: ELPA rocblas handle count + affinity-aligned threads,
   operand-derived leg routing (local_eigh/local_lu/local_svd/subspace),
   1x1/explicit cusolvermp Cholesky guards, local_batch pytree out_specs.
2. ``symmetry_maps``: _star_stats in-trace constants, orbit_syms NamedSharding
   staging + pinned out_shardings, int64 flat-index gather + right_logical_extent
   forwarding, qirr_store hyperslab staging + full padding + COMMIT_STATE,
   density_symmetry_check qe_schema cache key + no-evidence inconclusive,
   qe_schema explicit-schema parent anchor, qgrid_trs NaN propagation.
3. ``wfn_loader``: metallic varying ifmax(k) vbm/cbm/efermi + empty ifmax,
   read_wfn_provenance COMMIT_STATE guard, _phdf5_build non-full-world band
   shardings when nb_logical % world != 0.
4. ``zeta_loader``: probe_zeta_file COMMIT_STATE check, zeta_is_done before
   dataset shape access, G_flat ngkmax_zeta None refusal, _resolve_mu bounds,
   non-contiguous q read with sharded q-axis, no common.collectives import.
5. ``vcoul``: chunked bare_coulomb_sphere_mask/indices parity + n_q==0,
   Slab2D/Box0D extra_chi parity/refusal, resolvent_head Slab2D subclass,
   Bulk3D empty S_carts and epshead=None refusal, v_qG_table/head_slot_table
   q_irr_frac shape validation.
6. ``minimax``: crossing_grids / noncrossing_imag_grids N_lo > N_max / N_max < 1,
   uniform_rule /proc/self/maps surrogateescape + (deleted) + OSError guard,
   analytic_box eps and sign-definite relative=True validation.
7. ``lxkit``: _elf_dynamic <64-byte guard, locate_library cross-leg env pins,
   native_closure_identity per-leg re-verification updating verified & identity.
8. ``services/*/pyproject.toml``: no ghost testpaths, norecursedirs for bench/.
"""
from __future__ import annotations

import ast
import io
import math
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO = Path(__file__).resolve().parents[2]
FIXTURE_NA_WFN = REPO / "tests" / "hsuite" / "fixture_na" / "WFN.h5"


# =========================================================================
# 1. distrib_la
# =========================================================================

def test_distrib_la_elpa_rocblas_bytes_and_threads(monkeypatch):
    import os
    from distrib_la import _elpa

    side, p = 4096, 2
    back, stedc, other = _elpa.rocblas_regions(side, p, np.complex128)
    # 2*T + 1 handles total: 1 back + 1 stedc + (2*max(1, T) - 1) other.
    for t in (0, 1, 4, 7):
        expected = back + stedc + (2 * max(1, t) - 1) * other
        assert _elpa.rocblas_bytes(side, p, np.complex128, threads=t) == expected
    # Exact check for T=7: 15 handles (back + stedc + 13*other)
    assert _elpa.rocblas_bytes(side, p, np.complex128, threads=7) == back + stedc + 13 * other

    # elpa_threads() aligns with C++ affinity_threads(): min(OMP_NUM_THREADS, affinity)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(6)))
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    assert _elpa.elpa_threads() == 6
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")
    assert _elpa.elpa_threads() == 3
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert _elpa.elpa_threads() == 6

    def _no_aff(_pid):
        raise OSError("unavailable")

    monkeypatch.setattr(os, "sched_getaffinity", _no_aff)
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    assert _elpa.elpa_threads() == 5


def test_distrib_la_operand_derived_leg_key_local_kernels(monkeypatch, cpu_mesh_2x2):
    from distrib_la import local_eigh, local_lu, local_svd, subspace

    fake_rocm_dev = SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")
    # Process-global jax.devices() claims ROCm, while concrete operands live on CPU!
    monkeypatch.setattr(jax, "devices", lambda *a, **k: [fake_rocm_dev])
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_rocm_dev])

    # Concrete CPU array placed on CPU mesh -> must derive "cpu", NOT "ROCM"
    cpu_sh = NamedSharding(cpu_mesh_2x2, P())
    rng = np.random.default_rng(315)
    raw = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    H_np = 0.5 * (raw + raw.conj().T)
    H_cpu = jax.device_put(jnp.asarray(H_np), cpu_sh)

    # 1a. local_eigh: must NOT route concrete CPU complex matrix through ROCm reflector
    def _boom_reflect(*_a, **_k):
        raise AssertionError("ROCm reflector must not run on a CPU operand")

    monkeypatch.setattr(local_eigh, "_reflected_eigh", _boom_reflect)
    w, v = local_eigh.eigh_local(H_cpu)
    np.testing.assert_allclose(np.asarray(w), np.linalg.eigvalsh(H_np), atol=1e-13)
    assert np.allclose(np.asarray(v.conj().T @ v), np.eye(6), atol=1e-13)

    # 1b. local_lu: even with ROCm min_span_bytes lowered to 1, CPU operand stays on native solve
    orig_row = local_lu.LOCAL_LU_ROUTE["ROCM"]
    monkeypatch.setitem(
        local_lu.LOCAL_LU_ROUTE, "ROCM", orig_row._replace(min_span_bytes=1)
    )
    monkeypatch.setattr(
        local_lu, "_native_solve",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("ROCm LU must not run on CPU operand")),
    )
    A_np = rng.normal(size=(6, 6)) + 5.0 * np.eye(6)
    b_np = rng.normal(size=(6, 2))
    A_cpu = jax.device_put(jnp.asarray(A_np), cpu_sh)
    b_cpu = jax.device_put(jnp.asarray(b_np), cpu_sh)
    x_cpu = local_lu.solve_local(A_cpu, b_cpu)
    np.testing.assert_allclose(np.asarray(x_cpu), np.linalg.solve(A_np, b_np), atol=1e-13)

    # 1c. local_svd: CPU operand must bypass ROCm QR-SVD branch
    orig_lax_svd = jax.lax.linalg.svd
    monkeypatch.setattr(
        jax.lax.linalg, "svd",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("ROCm QR-SVD must not run on CPU operand"))
        if "algorithm" in k else orig_lax_svd(*a, **k),
    )
    u, s, vh = local_svd.svd_local(A_cpu)
    np.testing.assert_allclose(np.asarray(s), np.linalg.svd(A_np, compute_uv=False), atol=1e-13)
    x_ls, _, _, _ = local_svd.lstsq_local(A_cpu, b_cpu)
    np.testing.assert_allclose(np.asarray(x_ls), np.linalg.lstsq(A_np, b_np, rcond=None)[0], atol=1e-12)

    # Traced input falls back cleanly to jax.devices()[0] ("ROCM")
    assert local_eigh._resolve_leg_key(None) == "ROCM"
    assert local_lu._resolve_leg_key(None) == "ROCM"
    assert local_svd._resolve_leg_key(None) == "ROCM"

    # 1d. subspace: passes mesh_platform(vector_sharding.mesh) -> "cpu" -> "host" (CpuSubspacePlan)
    vec_sh = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    plan = subspace.plan_subspace(capacity=8, n_eig=2, vector_sharding=vec_sh)
    assert isinstance(plan.local, subspace.CpuSubspacePlan)
    ortho = subspace.plan_orthogonalization(capacity=8, max_block_size=2, vector_sharding=vec_sh)
    assert ortho.backend == "jax_collectives"


def test_distrib_la_cholesky_face_guards(monkeypatch):
    from distrib_la import _cholesky_face as cf
    from distrib_la import loader

    def _fake_mesh(px: int, py: int, platform: str):
        kind = {"CUDA": "NVIDIA A100-SXM4-80GB", "ROCM": "AMD Instinct MI250X", "cpu": "cpu"}[platform]
        plat = "cpu" if platform == "cpu" else "gpu"
        devs = np.array([SimpleNamespace(platform=plat, device_kind=kind) for _ in range(px * py)]).reshape(px, py)
        return SimpleNamespace(shape={"x": px, "y": py}, devices=devs, axis_names=("x", "y"))

    m1_cuda = _fake_mesh(1, 1, "CUDA")
    m2_cuda = _fake_mesh(2, 2, "CUDA")
    m12_cuda = _fake_mesh(1, 2, "CUDA")
    m2_cpu = _fake_mesh(2, 2, "cpu")

    monkeypatch.setattr(cf, "has_target", lambda *_a, **_k: True)
    monkeypatch.setattr(loader, "probe_target", lambda *_a, **_k: (True, "ok"))

    # 1x1 CUDA mesh must NEVER route to cusolvermp under auto (contradicts resolve.py:601)
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    assert cf.resolve_cholesky_face_backend(m1_cuda, "auto") == "native2d"
    with pytest.raises(ValueError, match="px == py >= 2"):
        cf.resolve_cholesky_face_backend(m1_cuda, "cusolvermp")

    # Non-CUDA mesh refused on explicit cusolvermp
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    with pytest.raises(ValueError, match="CUDA mesh"):
        cf.resolve_cholesky_face_backend(m2_cpu, "cusolvermp")

    # Non-square CUDA mesh refused
    with pytest.raises(ValueError, match="square true-2D mesh"):
        cf.resolve_cholesky_face_backend(m12_cuda, "cusolvermp")

    # Process count mismatch refused on explicit cusolvermp
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    with pytest.raises(ValueError, match="one JAX process per mesh device"):
        cf.resolve_cholesky_face_backend(m2_cuda, "cusolvermp")

    # Missing target refused on explicit cusolvermp
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(loader, "probe_target", lambda *_a, **_k: (False, "missing .so"))
    with pytest.raises(RuntimeError, match="not usable"):
        cf.resolve_cholesky_face_backend(m2_cuda, "cusolvermp")

    # Valid 2x2 CUDA mesh with 4 processes and targets present -> cusolvermp
    monkeypatch.setattr(loader, "probe_target", lambda *_a, **_k: (True, "ok"))
    assert cf.resolve_cholesky_face_backend(m2_cuda, "auto") == "cusolvermp"
    assert cf.resolve_cholesky_face_backend(m2_cuda, "cusolvermp") == "cusolvermp"


def test_distrib_la_local_batch_mixed_rank_pytree_out_specs(cpu_mesh_2x2):
    from distrib_la._batch_reshard import local_batch

    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rng = np.random.default_rng(77)

    # Test both exact-divisible (B=4) and ragged (B=3) batches where kernel
    # returns a (2D w, 3D z) pytree — previously crashed with hardcoded _batch_spec(3).
    run = local_batch(lambda a: jnp.linalg.eigh(a), cpu_mesh_2x2, out_layout="batch")
    for B in (4, 3):
        raw = rng.normal(size=(B, 4, 4)) + 1j * rng.normal(size=(B, 4, 4))
        H = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
        H_dev = jax.device_put(jnp.asarray(H), face)
        w, z = run(H_dev)
        assert w.shape == (4, 4)
        assert z.shape == (4, 4, 4)
        assert w.sharding.is_equivalent_to(NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)), w.ndim)
        assert z.sharding.is_equivalent_to(NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None)), z.ndim)
        for q in range(B):
            w_ref, z_ref = np.linalg.eigh(H[q])
            np.testing.assert_allclose(np.asarray(w[q]), w_ref, atol=1e-13)
            np.testing.assert_allclose(
                np.asarray(z[q]) @ np.diag(np.asarray(w[q])) @ np.asarray(z[q]).conj().T,
                H[q], atol=1e-12,
            )
        if B == 3:
            np.testing.assert_array_equal(np.asarray(w[3]), np.zeros(4))
            np.testing.assert_array_equal(np.asarray(z[3]), np.zeros((4, 4)))


# =========================================================================
# 2. symmetry_maps
# =========================================================================

def test_symmetry_maps_star_stats_sharded_and_in_trace(cpu_mesh_2x2):
    from symmetry_maps import maps

    rng = np.random.default_rng(91)
    # 4 k-points forming two stars: (0, 2 with conj) and (1, 3 without conj)
    a0 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    a1 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    A_np = np.stack([a0, a1, np.conj(a0) + 1e-4, a1 - 2e-4], axis=0)
    members = np.array([2, 3], dtype=np.int32)
    refs = np.array([0, 1], dtype=np.int32)
    conj = np.array([True, False], dtype=bool)

    worst_np, scale_np = maps._star_stats(A_np, members, refs, conj)
    sh = NamedSharding(cpu_mesh_2x2, P(None, None, None))
    A_dev = jax.device_put(jnp.asarray(A_np), sh)
    worst_j, scale_j = maps._star_stats(A_dev, members, refs, conj)
    np.testing.assert_allclose(worst_j, worst_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(scale_j, scale_np, rtol=1e-14, atol=1e-14)

    # Also verify no outer-jit tracer leakage into _STAR_JIT_CACHE
    maps._STAR_JIT_CACHE.clear()
    worst_j2, scale_j2 = maps._star_stats(A_dev, members, refs, conj)
    np.testing.assert_allclose(worst_j2, worst_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(scale_j2, scale_np, rtol=1e-14, atol=1e-14)


def test_symmetry_maps_orbit_syms_named_sharding_staging(monkeypatch, cpu_mesh_2x2):
    import lxkit
    from symmetry_maps import orbit_syms

    # Simple cubic C2z group (identity + 180-deg rotation about z)
    sym_mats = np.array([
        np.eye(3, dtype=np.int32),
        np.diag([-1, -1, 1]).astype(np.int32),
    ])
    taus = np.zeros((2, 3), dtype=np.float64)
    rot_all = np.concatenate([sym_mats.astype(np.float64), -sym_mats.astype(np.float64)], axis=0)
    sym = SimpleNamespace(
        sym_matrices=sym_mats,
        translations=taus,
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        cartesian_action=lambda rows, axial=False, time_odd=True: rot_all[np.asarray(rows, dtype=np.int32)],
        fft_grid_pullback=lambda rows, grid, validate=True: orbit_syms.fft_grid_pullback_cached(
            sym_mats[rows % 2], taus[rows % 2], grid, validate=validate
        ),
    )

    calls: list[NamedSharding] = []
    orig_put = lxkit.device_put_process_local

    def _spy_put(arr, sharding, **kw):
        calls.append(sharding)
        return orig_put(arr, sharding, **kw)

    monkeypatch.setattr(lxkit, "device_put_process_local", _spy_put)

    rep = NamedSharding(cpu_mesh_2x2, P())
    rng = np.random.default_rng(123)

    # 2a. project_polar_fft_field on NamedSharding JAX array
    polar_np = rng.normal(size=(3, 4, 4, 4)) + 1j * rng.normal(size=(3, 4, 4, 4))
    ref_polar = orbit_syms.project_polar_fft_field(polar_np, sym)
    polar_dev = jax.device_put(jnp.asarray(polar_np), rep)
    got_polar = orbit_syms.project_polar_fft_field(polar_dev, sym)
    assert len(calls) >= 4
    assert all(isinstance(s, NamedSharding) and s.mesh == cpu_mesh_2x2 for s in calls)
    assert isinstance(got_polar.field.sharding, NamedSharding)
    assert got_polar.field.sharding.mesh == cpu_mesh_2x2
    np.testing.assert_allclose(np.asarray(got_polar.field), ref_polar.field, atol=1e-13)

    # 2b. symmetrize_scalar_fft_field on NamedSharding JAX array
    calls.clear()
    scalar_np = rng.normal(size=(4, 4, 4)) + 1j * rng.normal(size=(4, 4, 4))
    ref_scalar = orbit_syms.symmetrize_scalar_fft_field(scalar_np, sym)
    scalar_dev = jax.device_put(jnp.asarray(scalar_np), rep)
    got_scalar = orbit_syms.symmetrize_scalar_fft_field(scalar_dev, sym)
    assert len(calls) >= 2
    assert isinstance(got_scalar.sharding, NamedSharding)
    assert got_scalar.sharding.mesh == cpu_mesh_2x2
    np.testing.assert_allclose(np.asarray(got_scalar), ref_scalar, atol=1e-13)


def test_symmetry_maps_int64_flat_gather_and_right_logical_extent(cpu_mesh_2x2):
    from symmetry_maps import maps, unfold_load

    # 1. Verify int64 flat index cast in _permute_operator_axes_local jaxpr
    op = jnp.zeros((2, 4, 4), dtype=jnp.complex128)
    lmap = jnp.zeros((2, 8), dtype=jnp.int32)
    rmap = jnp.zeros((2, 8), dtype=jnp.int32)
    jaxpr = jax.make_jaxpr(
        lambda o, l, r: maps._permute_isdf_operator_axes_local(
            o, l, r, mesh_x=1, mesh_y=1,
            left_local_source_map=l, right_local_source_map=r,
            left_start=0, right_start=0,
        )
    )(op, lmap, rmap)
    txt = str(jaxpr)
    assert "convert_element_type[new_dtype=int64" in txt

    # 2. Verify int64 flat index cast in apply_unfold_load_tables_local jaxpr
    t = unfold_load.UnfoldLoadTables(
        row=jnp.zeros((2,), dtype=jnp.int32),
        trs=jnp.zeros((2,), dtype=jnp.int32),
        lsrc=jnp.zeros((2, 4), dtype=jnp.int32),
        rsrc=jnp.zeros((2, 4), dtype=jnp.int32),
        mph=jnp.ones((2, 4), dtype=jnp.complex128),
        nph=jnp.ones((2, 4), dtype=jnp.complex128),
        spin=jnp.ones((2, 1, 1), dtype=jnp.complex128),
        n_parent=2,
        mesh_shape=(1, 1),
        conj_trs=1,
        spin_r=jnp.ones((2, 1, 1), dtype=jnp.complex128),
    )
    spin_h = np.ones((2, 1, 1), dtype=np.complex128)
    jaxpr_ul = jax.make_jaxpr(
        lambda g, gt: unfold_load.apply_unfold_load_tables_local(g, gt, t, spin_h)
    )(op, op)
    assert "convert_element_type[new_dtype=int64" in str(jaxpr_ul)

    # 3. right_logical_extent forwarded when right_sym_perm is None:
    # n_mu=4 padded (2 logical, 2 padded), mesh 2x2 -> local_mu=2.
    # Valid perm preserves [0, 2) and [2, 4); non-zero garbage in padded right cols must be zeroed!
    n_mu = 4
    logical_mu = 2
    sym_perm_good = np.array([[0, 1, 2, 3], [1, 0, 2, 3]], dtype=np.int32)
    L_table = np.zeros((2, n_mu, 3), dtype=np.int32)
    irr_idx = np.array([0, 0], dtype=np.int32)
    sym_idx = np.array([0, 1], dtype=np.int32)
    k_irr = np.zeros((1, 3), dtype=np.float64)
    spin_act = np.ones((2, 1, 1), dtype=np.complex128)

    parent = np.ones((1, n_mu, 1, n_mu, 1), dtype=np.complex128) * 7.0
    # Put non-zero garbage in padded right-axis slots [:, :, :, 2:, :]
    parent[:, :, :, logical_mu:, :] = 999.0
    parent_dev = jax.device_put(
        jnp.asarray(parent), NamedSharding(cpu_mesh_2x2, P(None, "x", None, "y", None))
    )
    out = maps.unfold_spin_centroid_operator(
        parent_dev,
        irr_idx=irr_idx,
        sym_idx=sym_idx,
        sym_perm=sym_perm_good,
        L_table=L_table,
        k_irr_frac=k_irr,
        spin_action_full=spin_act,
        mesh_xy=cpu_mesh_2x2,
        n_sym_spatial=2,
        logical_centroid_extent=logical_mu,
    )
    out_np = np.asarray(out)
    # Both left AND right padded tails must be strictly zeroed!
    np.testing.assert_array_equal(out_np[:, logical_mu:, :, :, :], 0.0)
    np.testing.assert_array_equal(out_np[:, :, :, logical_mu:, :], 0.0)
    np.testing.assert_allclose(out_np[:, :logical_mu, :, :logical_mu, :], 7.0)

    # unfold_load_tables also forwards logical_centroid_extent to right axis when right_sym_perm is None
    tab = unfold_load.unfold_load_tables(
        irr_idx=irr_idx,
        sym_idx=sym_idx,
        sym_perm=sym_perm_good,
        L_table=L_table,
        k_irr_frac=k_irr,
        spin_action_full=spin_act,
        mesh_xy=cpu_mesh_2x2,
        n_sym_spatial=2,
        logical_centroid_extent=logical_mu,
        trs_rule="conj",
    )
    # Right padded slots must be masked to -1!
    assert np.all(tab.lsrc[:, logical_mu:] == -1)
    assert np.all(tab.rsrc[:, logical_mu:] == -1)


def test_symmetry_maps_qirr_store_commit_padding_and_hyperslab(tmp_path, cpu_mesh_2x2):
    from symmetry_maps import qirr_store

    # 2 q-points (1 IBZ, 2 full-BZ via op 1), 2 logical centroids, padded to 4 on 2x2 mesh
    tables_ibz = qirr_store.QirrTables(
        irr_idx_q=np.array([0, 0], dtype=np.int32),
        sym_idx_q=np.array([0, 1], dtype=np.int32),
        sym_perm=np.array([[0, 1], [1, 0]], dtype=np.int32),
        L_table=np.zeros((2, 2, 3), dtype=np.int32),
        q_irr_frac=np.zeros((1, 3), dtype=np.float64),
        n_sym_spatial=2,
    )
    verdict = qirr_store.CentroidClosureVerdict(
        closed=True, tol=1e-5, n_sym=2, n_centroids=2,
        worst_residual=0.0, worst_op=0, violating_ops=(),
        residual_by_op=(0.0, 0.0), centroid_hash="c0", metric="frac",
    )
    V_ibz = np.array([[[1.0 + 0j, 2.0 + 1j], [2.0 - 1j, 5.0 + 0j]]], dtype=np.complex128)
    p_ibz = tmp_path / "qirr_ibz.h5"
    qirr_store.write_qirr_tensor(
        p_ibz, "V_qmunu", V_ibz, tables=tables_ibz,
        closure_verdict=verdict, data_ready=True,
    )

    # 1. COMMIT_STATE == 0 must refuse; COMMIT_STATE == 1 must pass
    with h5py.File(p_ibz, "a") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        qirr_store.read_tensor(p_ibz, "V_qmunu", unfold=False)
    with h5py.File(p_ibz, "a") as f:
        f["lorrax_io_committed"][0] = 1

    # 2. Per-rank (x, y) hyperslab read (no monolithic ds[()]) + unfold with n_mu_padded=4
    slice_args: list = []
    orig_getitem = h5py.Dataset.__getitem__

    def _spy_getitem(self, args):
        if self.name.endswith("/V_qmunu"):
            slice_args.append(args)
        return orig_getitem(self, args)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(h5py.Dataset, "__getitem__", _spy_getitem)
        full_dev, hdr = qirr_store.read_tensor(
            p_ibz, "V_qmunu", mesh_xy=cpu_mesh_2x2, unfold=True, n_mu_padded=4,
        )
    assert hdr.q_storage == "ibz"
    assert full_dev.shape == (2, 4, 4)
    assert isinstance(full_dev.sharding, NamedSharding)
    assert full_dev.sharding == NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    # Must NOT have done a monolithic ds[()] read!
    assert slice_args and all(args != () for args in slice_args)
    full_np = np.asarray(full_dev)
    np.testing.assert_allclose(full_np[0, :2, :2], V_ibz[0])
    np.testing.assert_allclose(full_np[1, :2, :2], V_ibz[0][np.ix_([1, 0], [1, 0])])
    np.testing.assert_array_equal(full_np[:, 2:, :], 0.0)
    np.testing.assert_array_equal(full_np[:, :, 2:], 0.0)

    # 3. shape_says == "full" with n_mu_padded must pad BEFORE returning!
    tables_full = qirr_store.QirrTables(
        irr_idx_q=np.array([0, 1], dtype=np.int32),
        sym_idx_q=np.array([0, 0], dtype=np.int32),
        sym_perm=np.array([[0, 1]], dtype=np.int32),
        L_table=np.zeros((1, 2, 3), dtype=np.int32),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        n_sym_spatial=1,
    )
    V_full = np.stack([V_ibz[0], 2.0 * V_ibz[0]], axis=0)
    p_full = tmp_path / "qirr_full.h5"
    qirr_store.write_qirr_tensor(
        p_full, "V_qmunu", V_full, tables=tables_full,
        closure_verdict=verdict, data_ready=True,
    )
    padded_host, hdr_f = qirr_store.read_tensor(p_full, "V_qmunu", n_mu_padded=4)
    assert hdr_f.q_storage == "full"
    assert padded_host.shape == (2, 4, 4)
    np.testing.assert_allclose(padded_host[:, :2, :2], V_full)
    np.testing.assert_array_equal(padded_host[:, 2:, :], 0.0)
    np.testing.assert_array_equal(padded_host[:, :, 2:], 0.0)

    # Also test sharded full read with mesh_xy + n_mu_padded=4
    padded_dev, _ = qirr_store.read_tensor(
        p_full, "V_qmunu", mesh_xy=cpu_mesh_2x2, n_mu_padded=4,
    )
    assert padded_dev.shape == (2, 4, 4)
    assert padded_dev.sharding == NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    np.testing.assert_allclose(np.asarray(padded_dev), padded_host)


def test_symmetry_maps_density_check_qe_schema_and_nan_covariance(tmp_path, monkeypatch):
    from symmetry_maps import density_symmetry_check as dsc
    from symmetry_maps import qe_schema, qgrid_trs

    # 1. _cache_key includes resolved qe_schema identity
    wfn_p = tmp_path / "WFN.h5"
    wfn_p.write_bytes(b"stub")
    b1 = SimpleNamespace(schema_path=str(tmp_path / "a" / "data-file-schema.xml"), schema_sha256="aaa")
    b2 = SimpleNamespace(schema_path=str(tmp_path / "b" / "data-file-schema.xml"), schema_sha256="bbb")
    l1 = SimpleNamespace(path=str(wfn_p), nspin=1, nspinor=2, _mesh=None,
                         _qe_schema_request=None, qe_symmetry_binding=None,
                         resolve_qe_symmetry=lambda: b1)
    l2 = SimpleNamespace(path=str(wfn_p), nspin=1, nspinor=2, _mesh=None,
                         _qe_schema_request=None, qe_symmetry_binding=None,
                         resolve_qe_symmetry=lambda: b2)
    assert dsc._cache_key(l1, 4, 1e-6, 12) != dsc._cache_key(l2, 4, 1e-6, 12)

    # 2. _check_two_component_trs with empty evidence => basis="no-evidence" and conclusive=False
    monkeypatch.setattr(dsc, "_plan_two_component_evidence", lambda *a, **k: [])
    monkeypatch.setattr(dsc, "_warm_theta_gemm", lambda _stop: None)
    loader_empty = SimpleNamespace(
        path=str(wfn_p),
        _mesh=None,
        kpoints=np.array([[0.123, 0.234, 0.345]], dtype=np.float64),
        kweights=np.array([1.0], dtype=np.float64),
        physical_density_band_stop=2,
        nbands=4,
        physical_density_occupations=lambda **_k: np.array([[1.0, 1.0, 0.0, 0.0]]),
        ntran=1,
        sym_matrices=np.eye(3, dtype=np.int64)[None],
        num_electrons=2.0,
        fft_grid=(4, 4, 4),
    )
    rep = dsc._check_two_component_trs(loader_empty, tol_trs=1e-6, max_k=12, nocc=2)
    assert rep.trs_basis == "no-evidence"
    assert rep.conclusive is False
    with pytest.raises(RuntimeError, match="INCONCLUSIVE"):
        dsc._enforce_policy(rep, "strict", announce=False)

    # 3. qe_schema.resolve_qe_symmetry_binding adds Path(best.schema_path).parent to anchors
    seen_anchors: list[tuple] = []
    orig_discover = qe_schema.discover_qe_schema_paths

    def _spy_discover(*anchors):
        seen_anchors.append(anchors)
        return orig_discover(*anchors)

    schema_dir = tmp_path / "external_qe" / "nscf" / "pwscf.save"
    schema_dir.mkdir(parents=True)
    schema_file = schema_dir / "data-file-schema.xml"
    schema_file.write_text("<qes/>", encoding="utf-8")
    fake_receipt = SimpleNamespace(schema_path=str(schema_file), scf_absolute_magnetization=0.0)
    fake_binding = qe_schema.QESymmetryBinding(
        schema_path=str(schema_file),
        schema_sha256="deadbeef",
        antiunitary=np.array([False]),
        qe_permitted_pure_time_reversal=True,
        equivalent_schema_paths=(),
        scf_absolute_magnetization=0.0,
        spinorbit=True,
        assume_isolated="none",
    )
    monkeypatch.setattr(qe_schema, "discover_qe_schema_paths", _spy_discover)
    monkeypatch.setattr(qe_schema, "read_qe_symmetry_receipt", lambda _p: fake_receipt)
    monkeypatch.setattr(qe_schema, "bind_qe_symmetry_receipt", lambda _w, _r: fake_binding)
    monkeypatch.setattr(qe_schema, "scf_absolute_magnetization", lambda _rs, _cands: 0.0)

    sel, _ = qe_schema.resolve_qe_symmetry_binding(
        SimpleNamespace(), wfn_path=tmp_path / "other" / "WFN.h5", schema=schema_file,
    )
    assert sel is not None
    assert seen_anchors and Path(schema_file).parent in seen_anchors[-1]

    # 4. qgrid_trs.little_group_covariance_residual must propagate NaN (never mask as -1.0!)
    V_nan = np.array([[[1.0, np.nan], [0.0, 1.0]]], dtype=np.complex128)
    cov = qgrid_trs.little_group_covariance_residual(
        V_nan,
        q_irr_frac=np.zeros((1, 3), dtype=np.float64),
        q_irr_full_idx=np.array([0], dtype=np.int32),
        kgrid=(2, 2, 2),
        sym_mats_k=np.array([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
        sym_perm=np.array([[0, 1], [1, 0]], dtype=np.int32),
        L_table=np.zeros((2, 2, 3), dtype=np.int32),
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        n_sym_spatial=2,
    )
    assert math.isnan(cov["max_abs"])
    assert math.isnan(cov["max_rel"])


# =========================================================================
# 3. wfn_loader
# =========================================================================

def test_wfn_loader_metallic_vbm_cbm_provenance_commit_and_phdf5_padding(tmp_path, cpu_mesh_2x2):
    from wfn_loader import WfnLoader, read_wfn_provenance
    from wfn_loader.loader import _occupation_summary

    # Copy real fixture_na WFN.h5 and mutate energies/ifmax/occs to a metal with varying ifmax(k)
    wfn_copy = tmp_path / "WFN_metal.h5"
    shutil.copy2(FIXTURE_NA_WFN, wfn_copy)

    with h5py.File(wfn_copy, "r+") as f:
        el = f["mf_header/kpoints/el"][()]       # (nspin, nk, nb)
        nspin, nk, nb = el.shape
        assert nk >= 2 and nb >= 4
        new_el = np.zeros_like(el)
        new_occ = np.zeros_like(el)
        new_ifmax = np.full((nspin, nk), 2, dtype=np.int32)
        # k=0: 2 occupied bands (-5.0, -1.0), unoccupied starts at +3.0, +8.0, ...
        new_el[0, 0, :4] = [-5.0, -1.0, 3.0, 8.0]
        for b in range(4, nb):
            new_el[0, 0, b] = 8.0 + float(b)
        new_occ[0, 0, :2] = 1.0
        # k=1: 3 occupied bands (-5.0, -2.0, -0.5), unoccupied starts at +4.0, ...
        new_ifmax[0, 1] = 3
        new_el[0, 1, :4] = [-5.0, -2.0, -0.5, 4.0]
        for b in range(4, nb):
            new_el[0, 1, b] = 9.0 + float(b)
        new_occ[0, 1, :3] = 1.0
        for ik in range(2, nk):
            new_el[0, ik, :4] = [-5.0, -1.5, 3.5, 8.5]
            for b in range(4, nb):
                new_el[0, ik, b] = 10.0 + float(b)
            new_occ[0, ik, :2] = 1.0
        f["mf_header/kpoints/el"][...] = new_el
        f["mf_header/kpoints/occ"][...] = new_occ
        f["mf_header/kpoints/ifmax"][...] = new_ifmax

    with WfnLoader(wfn_copy, backend="eager") as wfn:
        # True occupied max is -0.5 (k=1, b=2), NOT +3.0 (unoccupied k=0, b=2)!
        assert wfn.vbm == pytest.approx(-0.5)
        # True unoccupied min is +3.0 (k=0, b=2), NOT +4.0!
        assert wfn.cbm == pytest.approx(3.0)
        assert wfn.efermi == pytest.approx(0.5 * (-0.5 + 3.0))

    # Empty ifmax must take max_{s,k} sum(occs > 0.5), NOT just occs[0, 0]
    mf_empty_ifmax = SimpleNamespace(
        nspin=1, nspinor=1, nkpts=2, nbands=5,
        ifmax=np.empty((0, 0), dtype=np.int32),
        occs=np.array([[[1.0, 1.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0, 1.0, 0.0]]], dtype=np.float64),
        kweights=np.array([0.5, 0.5], dtype=np.float64),
    )
    summary = _occupation_summary(mf_empty_ifmax)
    assert summary.nelec == 4

    # read_wfn_provenance must enforce assert_committed when lorrax_io_committed != 1
    with h5py.File(wfn_copy, "a") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        read_wfn_provenance(str(wfn_copy))
    with h5py.File(wfn_copy, "a") as f:
        f["lorrax_io_committed"][0] = 1
    prov = read_wfn_provenance(str(wfn_copy))
    assert prov.nbands == nb

    # _phdf5_build on non-full-world band shardings when nb_logical % world != 0
    # Use a tiny in-memory fake SlabIO reading directly from wfn_copy so this runs without .so!
    class _FakeSlabIO:
        def __init__(self, path: Path, mesh: Mesh):
            self._path = path
            self._mesh = mesh

        def read_slabs(self, ds_name, *, shape, offsets, valid_shapes,
                       partition_spec, window_axis, dtype):
            nb_read, ns, ngkmax, two = (int(v) for v in shape)
            n_win = int(offsets.shape[0])
            buf = np.zeros((nb_read, ns, n_win, ngkmax, two), dtype=dtype)
            with h5py.File(self._path, "r") as fh:
                ds = fh[ds_name]
                for w_idx in range(n_win):
                    b0, s0, g0, c0 = (int(v) for v in offsets[w_idx])
                    vb, vs, vg, vc = (int(v) for v in valid_shapes[w_idx])
                    if vb > 0 and vg > 0:
                        buf[:vb, :vs, w_idx, :vg, :vc] = ds[b0:b0 + vb, s0:s0 + vs, g0:g0 + vg, c0:c0 + vc]
            out_spec = P(partition_spec[0], partition_spec[1], None, partition_spec[2], partition_spec[3])
            return jax.device_put(jnp.asarray(buf), NamedSharding(self._mesh, out_spec))

        def close(self):
            pass

    with WfnLoader(wfn_copy, mesh=cpu_mesh_2x2, backend="eager") as wfn_eager:
        ref_3_rep = np.asarray(wfn_eager.load(bands=(0, 3), k="ibz", sharding=P(None, None, None, None)))
        ref_6_x = np.asarray(wfn_eager.load(bands=(0, 6), k="ibz", sharding=P(None, "x", None, None)))

    with WfnLoader(wfn_copy, mesh=cpu_mesh_2x2, backend="phdf5") as wfn_p:
        wfn_p._contig_probed = True
        wfn_p._contig_handle = None
        wfn_p._slab_io = _FakeSlabIO(wfn_copy, cpu_mesh_2x2)

        # p_band = 1, world = 4, nb = 3 (3 % 4 != 0)
        psi_3 = wfn_p.load(bands=(0, 3), k="ibz", sharding=P(None, None, None, None))
        assert psi_3.shape == ref_3_rep.shape
        assert psi_3.sharding == NamedSharding(cpu_mesh_2x2, P(None, None, None, None))
        np.testing.assert_array_equal(np.asarray(psi_3), ref_3_rep)

        # p_band = 2, world = 4, nb = 6 (6 % 4 != 0)
        psi_6 = wfn_p.load(bands=(0, 6), k="ibz", sharding=P(None, "x", None, None))
        assert psi_6.shape == ref_6_x.shape
        assert psi_6.sharding == NamedSharding(cpu_mesh_2x2, P(None, "x", None, None))
        np.testing.assert_array_equal(np.asarray(psi_6), ref_6_x)


# =========================================================================
# 4. zeta_loader
# =========================================================================

def test_zeta_loader_commit_init_mu_bounds_and_noncontig_q(tmp_path, cpu_mesh_2x2):
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    from file_io.mf_header import read_mf_header_from_file
    from zeta_loader import ZetaLoader, probe_zeta_file

    with h5py.File(FIXTURE_NA_WFN, "r") as f:
        mf = read_mf_header_from_file(f)

    def _copy_mf(dst_h5):
        with h5py.File(FIXTURE_NA_WFN, "r") as src:
            src.copy("mf_header", dst_h5)

    # 1. probe_zeta_file checks COMMIT_STATE
    p_uncomm = tmp_path / "zeta_uncomm.h5"
    with h5py.File(p_uncomm, "w") as f:
        f.create_dataset("zeta_q_G", data=np.zeros((2, 4, 3), dtype=np.complex128))
        f.create_dataset("lorrax_io_committed", data=np.array([0], dtype=np.int32))
    pr_bad = probe_zeta_file(p_uncomm)
    assert pr_bad.exists is True and pr_bad.readable is False
    assert "GATE io_global_commit" in (pr_bad.error or "")

    with h5py.File(p_uncomm, "r+") as f:
        f["lorrax_io_committed"][0] = 1
    pr_ok = probe_zeta_file(p_uncomm)
    assert pr_ok.exists is True and pr_ok.readable is True and pr_ok.dataset_name == "zeta_q_G"

    # 2. ZetaLoader.__init__ checks zeta_is_done BEFORE accessing f[ds_n].shape (no KeyError!)
    rmu_idx = np.column_stack([np.arange(4), np.zeros(4), np.zeros(4)]).astype(np.int32)
    p_undone = tmp_path / "zeta_undone.h5"
    with h5py.File(p_undone, "w") as f:
        _copy_mf(f)
    hdr_undone = IsdfHeader.build(
        r_mu_fft_idx=rmu_idx,
        fft_grid=tuple(int(v) for v in mf.fft_grid),
        density="charge",
        vertex_mu_L=4,
        zeta_layout="G_flat",
        zeta_is_done=False,
        gvec_components=np.zeros((2, 3, 3), dtype=np.int32),
        ngk_per_q=np.full(2, 3, dtype=np.int32),
        zeta_cutoff_ry=10.0,
    )
    write_isdf_header(p_undone, hdr_undone)
    # Deliberately omit zeta_q_G dataset!
    with pytest.raises(ValueError, match="zeta_is_done=False"):
        ZetaLoader(p_undone, mesh=None)

    # 3. ZetaLoader.__init__ refuses ngkmax_zeta is None for G_flat
    p_no_ngk = tmp_path / "zeta_no_ngk.h5"
    with h5py.File(p_no_ngk, "w") as f:
        _copy_mf(f)
    hdr_no_ngk = IsdfHeader.build(
        r_mu_fft_idx=rmu_idx,
        fft_grid=tuple(int(v) for v in mf.fft_grid),
        density="charge",
        vertex_mu_L=4,
        zeta_layout="G_flat",
        zeta_is_done=True,
        gvec_components=np.zeros((2, 3, 3), dtype=np.int32),
        ngk_per_q=np.full(2, 3, dtype=np.int32),
        zeta_cutoff_ry=10.0,
    )
    write_isdf_header(p_no_ngk, hdr_no_ngk)
    with h5py.File(p_no_ngk, "r+") as f:
        del f["isdf_header/gvec_components"]
        f.create_dataset("zeta_q_G", data=np.zeros((2, 4, 3), dtype=np.complex128))
    with pytest.raises(ValueError, match="ngkmax_zeta is None"):
        ZetaLoader(p_no_ngk, mesh=None)

    # 4. Valid G_flat file: _resolve_mu bounds + non-contiguous q read with sharded q-axis
    p_good = tmp_path / "zeta_good.h5"
    nq_disk, nmu_disk, ngkmax = 8, 4, 3
    rng = np.random.default_rng(404)
    z_data = rng.normal(size=(nq_disk, nmu_disk, ngkmax)) + 1j * rng.normal(size=(nq_disk, nmu_disk, ngkmax))
    with h5py.File(p_good, "w") as f:
        _copy_mf(f)
    hdr_good = IsdfHeader.build(
        r_mu_fft_idx=rmu_idx,
        fft_grid=tuple(int(v) for v in mf.fft_grid),
        density="charge",
        vertex_mu_L=nmu_disk,
        zeta_layout="G_flat",
        zeta_is_done=True,
        gvec_components=np.zeros((nq_disk, 3, ngkmax), dtype=np.int32),
        ngk_per_q=np.full(nq_disk, ngkmax, dtype=np.int32),
        zeta_cutoff_ry=10.0,
    )
    write_isdf_header(p_good, hdr_good)
    with h5py.File(p_good, "r+") as f:
        f.create_dataset("zeta_q_G", data=z_data)

    with ZetaLoader(p_good, mesh=None) as zl:
        assert zl._resolve_mu(None) == (0, nmu_disk)
        assert zl._resolve_mu((1, 3)) == (1, 3)
        assert zl._resolve_mu(slice(1, 3)) == (1, 3)
        for bad_mu in ((0, 0), (-1, 2), (3, 1), (0, nmu_disk + 1), slice(0, nmu_disk + 1)):
            with pytest.raises(ValueError, match="0 <= mu_lo < mu_hi"):
                zl._resolve_mu(bad_mu)

        # Non-contiguous q read with axis-0 sharded P('x', 'y', None) on 2x2 mesh:
        # Must read each 1-row slab with P(None, 'y', None) (never 1 % Px != 0!),
        # concatenate, and reshard to P('x', 'y', None).
        seen_specs: list[P] = []

        class _FakeZetaSlabIO:
            def read_slab(self, ds_name, *, shape, dtype, offset, mesh, partition_spec):
                assert ds_name == "zeta_q_G"
                seen_specs.append(partition_spec)
                # Enforce the real SlabIO divisibility invariant that previously crashed!
                if partition_spec[0] is not None:
                    px = int(mesh.shape[partition_spec[0]])
                    assert int(shape[0]) % px == 0, f"1 % Px crash: shape={shape}, spec={partition_spec}"
                q0, m0, g0 = offset
                dq, dm, dg = shape
                arr = z_data[q0:q0 + dq, m0:m0 + dm, g0:g0 + dg].astype(dtype)
                return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, partition_spec))

            def close(self):
                pass

        zl._mesh = cpu_mesh_2x2
        zl._slab_io = _FakeZetaSlabIO()
        q_idx = np.array([0, 2, 5, 7], dtype=np.int32)
        out = zl._read_g_flat_disk(
            q_indices=q_idx, mu_lo=0, mu_count=nmu_disk,
            partition_spec=P("x", "y", None),
        )
        assert seen_specs and all(s == P(None, "y", None) for s in seen_specs)
        assert out.sharding == NamedSharding(cpu_mesh_2x2, P("x", "y", None))
        np.testing.assert_array_equal(np.asarray(out), z_data[q_idx])

    # 5. Zero upward import of common.collectives in zeta_loader/loader.py
    src = (REPO / "services/zeta_loader/src/zeta_loader/loader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("common.collectives")


# =========================================================================
# 5. vcoul
# =========================================================================

def test_vcoul_sphere_chunked_parity_empty_and_kernel_contracts():
    from vcoul import (
        Box0D, Bulk3D, CoulombGeometry, Slab2D,
        bare_coulomb_sphere_indices, bare_coulomb_sphere_mask,
        fft_box_miller, head_slot_table, scalar_resolvent_head, v_qG_table,
    )

    # 1. Chunked bare_coulomb_sphere_mask & indices exact parity + n_q == 0
    bvec = np.array([[0.8, 0.1, 0.0], [0.0, 0.9, 0.05], [0.02, 0.0, 0.7]], dtype=np.float64)
    fft_grid = (8, 8, 8)
    rng = np.random.default_rng(505)
    q_frac = rng.uniform(-0.5, 0.5, size=(25, 3))
    cutoff = 6.0

    G_frac, _ = fft_box_miller(fft_grid)
    qG_ref = (q_frac[:, None, :] + G_frac[None, :, :]) @ bvec
    mask_ref = np.sum(qG_ref * qG_ref, axis=-1) <= cutoff

    mask_got, G_int = bare_coulomb_sphere_mask(fft_grid, bvec, q_frac, cutoff, q_chunk_size=3)
    np.testing.assert_array_equal(mask_got, mask_ref)

    idx_got = bare_coulomb_sphere_indices(fft_grid, bvec, q_frac, cutoff, q_chunk_size=4)
    np.testing.assert_array_equal(idx_got["G_int"], G_int)
    np.testing.assert_array_equal(idx_got["ngk_per_q"], mask_ref.sum(axis=1).astype(np.int32))
    assert idx_got["ngkmax"] == int(mask_ref.sum(axis=1).max())
    for q in range(len(q_frac)):
        np.testing.assert_array_equal(idx_got["idx_per_q"][q], np.nonzero(mask_ref[q])[0].astype(np.int32))

    # Empty n_q == 0
    empty_q = np.empty((0, 3), dtype=np.float64)
    m0, g0 = bare_coulomb_sphere_mask(fft_grid, bvec, empty_q, cutoff)
    assert m0.shape == (0, 8 * 8 * 8) and g0.shape == (8 * 8 * 8, 3)
    i0 = bare_coulomb_sphere_indices(fft_grid, bvec, empty_q, cutoff)
    assert i0["ngkmax"] == 0 and i0["idx_per_q"] == [] and i0["ngk_per_q"].shape == (0,)

    # 2. Slab2D & Box0D extra_chi parity/refusal
    a_slab = 6.0
    c_slab = 20.0
    avec_2d = np.diag([a_slab, a_slab, c_slab])
    bvec_2d = 2.0 * np.pi * np.linalg.inv(avec_2d).T
    geom_2d = CoulombGeometry(
        bvec=bvec_2d, cell_volume=float(a_slab * a_slab * c_slab),
        bdot=bvec_2d @ bvec_2d.T, fft_grid=(8, 8, 8),
    )
    with pytest.raises(ValueError, match="GATE slab_q0_metallic_unsupported"):
        Slab2D().q0_average(
            geom_2d, (2, 2, 1),
            S_cart=np.zeros((3, 3), dtype=np.complex128),
            extra_chi=lambda q: np.zeros(len(q)),
        )
    vc0_0d, wc0_0d = Box0D().q0_average(
        geom_2d, (1, 1, 1), extra_chi=lambda q: np.zeros(len(q)),
    )
    assert np.isfinite(complex(vc0_0d)) and complex(vc0_0d) == complex(wc0_0d)

    # 3. resolvent_head.scalar_resolvent_head accepts Slab2D subclass
    class _SubSlab(Slab2D):
        pass

    response = {
        "Xi": np.zeros((1, 3, 3), dtype=np.complex128),
        "dXi_ds": np.zeros((1, 3, 3), dtype=np.complex128),
        "moments": {"M1": np.zeros((3, 3)), "M3": np.zeros((3, 3))},
    }
    res_base = scalar_resolvent_head(Slab2D(), geom_2d, (2, 2, 1), response)
    res_sub = scalar_resolvent_head(_SubSlab(), geom_2d, (2, 2, 1), response)
    np.testing.assert_allclose(res_sub["vc0"], res_base["vc0"], rtol=1e-14, atol=1e-14)

    # 4. Bulk3D: empty S_carts=[] and epshead=None refusal
    geom_3d = CoulombGeometry(
        bvec=np.eye(3, dtype=np.float64), cell_volume=(2.0 * np.pi) ** 3,
        bdot=np.eye(3), fft_grid=(4, 4, 4),
    )
    with pytest.raises(ValueError, match="GATE bulk_q0_head_source"):
        Bulk3D().q0_average(
            geom_3d, (2, 2, 2), S_cart=None, epshead=None, static_kappa2=None,
            nsamples=64, method="uniform", qmc_reps=1,
        )
    vc0_b, wc_list = Bulk3D().q0_average_screened(
        geom_3d, (2, 2, 2), S_carts=[], nsamples=64, method="uniform", qmc_reps=1,
    )
    assert np.isfinite(complex(vc0_b)) and wc_list == []

    # 5. v_qG_table & head_slot_table validate q_irr_frac.shape[0] == n_q
    gvecs = np.zeros((2, 3, 4), dtype=np.float64)
    q_mismatch = np.zeros((3, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="q_irr_frac has 3 rows"):
        v_qG_table(Bulk3D(), q_mismatch, gvecs, geometry=geom_3d)
    with pytest.raises(ValueError, match="q_irr_frac has 3 rows"):
        head_slot_table(Bulk3D(), q_mismatch, gvecs, geometry=geom_3d)


# =========================================================================
# 6. minimax
# =========================================================================

def test_minimax_solver_clamping_maps_hardening_and_analytic_box_validation(monkeypatch):
    import builtins
    import ctypes
    from minimax import analytic_box, solver, uniform_rule

    # 1. crossing_grids and noncrossing_imag_grids: N_max < 1 refused; N_lo/N_start > N_max never UnboundLocalError
    with pytest.raises(ValueError, match="N_max must be >= 1"):
        solver.crossing_grids(10.0, 1e-4, lambda x: x, lambda _e: 5.0, N_max=0)
    with pytest.raises(ValueError, match="N_max must be >= 1"):
        solver.noncrossing_imag_grids(10.0, 0.5, 1e-4, N_start=2, N_max=0)

    seen_cr: list[int] = []
    monkeypatch.setattr(
        solver, "solve_crossing",
        lambda N, *_a, **_k: (seen_cr.append(N) or np.ones(N), np.ones(N), 1.0),
    )
    tau, w, N_out, err = solver.crossing_grids(
        1000.0, 1e-8, lambda x: x, lambda _e: 5.0, N_max=4,
    )
    assert N_out == 4 and seen_cr == [4] and tau.shape == (4,) and err == 1.0

    seen_nc: list[int] = []
    monkeypatch.setattr(
        solver, "solve_noncrossing_imag",
        lambda N, *_a, **_k: (seen_nc.append(N) or np.ones(N), np.ones(N), 1.0),
    )
    t, w2, N_out2, err2 = solver.noncrossing_imag_grids(
        10.0, 0.5, 1e-8, N_start=12, N_max=3,
    )
    assert N_out2 == 3 and seen_nc == [3] and t.shape == (3,) and err2 == 1.0

    # 2. uniform_rule._openblas_controls: surrogateescape + skip (deleted) + catch OSError from CDLL
    fake_maps = (
        "7f0000-7f1000 r-xp 00000000 00:00 1 /tmp/nonascii_\udcff_openblas.so\n"
        "7f1000-7f2000 r-xp 00000000 00:00 2 /tmp/libopenblas.so.0 (deleted)\n"
        "7f2000-7f3000 r-xp 00000000 00:00 3 /tmp/missing_openblas.so\n"
    )
    orig_open = builtins.open
    cdll_calls: list[str] = []

    def _fake_open(path, *a, **kw):
        if str(path) == "/proc/self/maps":
            assert kw.get("encoding") == "utf-8" and kw.get("errors") == "surrogateescape"
            return io.StringIO(fake_maps)
        return orig_open(path, *a, **kw)

    def _fake_cdll(path, *a, **kw):
        cdll_calls.append(path)
        raise OSError("cannot open shared object")

    monkeypatch.setattr(uniform_rule, "_BLAS_CONTROLS", None)
    monkeypatch.setattr(uniform_rule, "_BLAS_CONTROLS_SCIPY", False)
    monkeypatch.setattr(builtins, "open", _fake_open)
    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    controls = uniform_rule._openblas_controls()
    assert controls == ()
    # "(deleted)" path must be skipped; the two non-deleted paths attempted and safely caught
    assert all("(deleted)" not in p for p in cdll_calls)
    assert len(cdll_calls) == 2

    # 3. analytic_box_rule & _weights: validate 0 < eps < 1 and sign-definiteness for relative=True
    for bad_eps in (0.0, -1e-4, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="0 < eps < 1"):
            analytic_box.analytic_box_rule((1.0, 2.0, 0.1, 0.2), bad_eps)
    for bad_box in ((-1.0, 2.0, 0.1, 0.2), (0.0, 2.0, 0.1, 0.2), (-2.0, 0.0, 0.1, 0.2)):
        with pytest.raises(ValueError, match="sign-definite"):
            analytic_box.analytic_box_rule(bad_box, 1e-3, relative=True)
        with pytest.raises(ValueError, match="sign-definite"):
            analytic_box._weights(bad_box, np.array([1.0 + 0j]), 1e-3, True)


# =========================================================================
# 7. lxkit
# =========================================================================

def test_lxkit_elf_dynamic_short_locate_library_and_per_leg_reverify(tmp_path, monkeypatch):
    import hashlib
    from lxkit import native_provider as npv

    # 1. _elf_dynamic on 0-byte and <64-byte files returns {} without mmap ValueError
    empty = tmp_path / "empty.so"
    empty.write_bytes(b"")
    short = tmp_path / "short.so"
    short.write_bytes(b"\x7fELF\x02\x01" + b"\x00" * 10)
    assert npv._elf_dynamic(empty) == {}
    assert npv._elf_dynamic(short) == {}

    # 2. locate_library ignores stale missing env pins for unrelated platforms,
    #    but still refuses a missing env pin for the requested platform.
    cpu_so = tmp_path / "liblorrax_ffi_host.so"
    cpu_so.write_bytes(b"fake-host-so")
    specs = {
        "CUDA": {"env": "LORRAX_FFI_SO", "so_name": "liblorrax_ffi.so", "build_hint": "cuda"},
        "ROCM": {"env": "LORRAX_FFI_ROCM_SO", "so_name": "liblorrax_ffi_rocm.so", "build_hint": "rocm"},
        "cpu": {"env": "LORRAX_FFI_HOST_SO", "so_name": "liblorrax_ffi_host.so", "build_hint": "cpu"},
    }
    candidates = {"cpu": [cpu_so], "CUDA": [], "ROCM": []}
    # Unrelated stale CUDA & ROCM env pins must NOT break cpu lookup!
    found = npv.locate_library(
        "cpu", specs=specs, candidates=candidates, expected_abi=14,
        environ={"LORRAX_FFI_SO": str(tmp_path / "missing_cuda.so"),
                 "LORRAX_FFI_ROCM_SO": str(tmp_path / "missing_rocm.so")},
    )
    assert found == cpu_so.resolve()
    # Requested platform's own missing env pin MUST still refuse!
    with pytest.raises(npv.LibraryUnusable, match="LORRAX_FFI_HOST_SO"):
        npv.locate_library(
            "cpu", specs=specs, candidates=candidates, expected_abi=14,
            environ={"LORRAX_FFI_HOST_SO": str(tmp_path / "missing_host.so")},
        )

    # 3. Per-leg reverification in native_closure_identity updates enf.verified & enf.identity
    #    and re-verifies a 2nd leg enforced AFTER the 1st leg already triggered reverification!
    monkeypatch.setattr(npv, "_ENFORCED", {})
    monkeypatch.setattr(npv, "_PLATFORM_LEG", {})
    monkeypatch.setattr(npv, "_REVERIFIED", [False])
    monkeypatch.setattr(npv, "_DLOPEN_ORDER", [])

    leg1 = tmp_path / "leg1.so"
    leg1.write_bytes(b"leg1-bytes")
    leg2 = tmp_path / "leg2.so"
    leg2.write_bytes(b"leg2-bytes")
    lib_a = tmp_path / "dir_rec" / "libfoo.so.1"
    lib_a.parent.mkdir()
    lib_a.write_bytes(b"foo-payload")
    lib_a_alt = tmp_path / "dir_alt" / "libfoo.so.1"
    lib_a_alt.parent.mkdir()
    lib_a_alt.write_bytes(b"foo-payload")  # same SHA-256, different path!
    sha_foo = hashlib.sha256(b"foo-payload").hexdigest()

    fam_foo = npv.library_family("libfoo.so.1")
    entry_attest = npv.ClosureEntry(
        soname="libfoo.so.1", path=lib_a.resolve(),
        sha256=sha_foo, bytes=lib_a.stat().st_size, mtime_ns=None,
        role="attest", family=fam_foo, version="",
    )
    rec1 = npv.ClosureRecord(
        origin=tmp_path / "leg1.closure.json", platform="CUDA", leg=leg1.resolve(),
        leg_sha256=hashlib.sha256(b"leg1-bytes").hexdigest(),
        entries=(), digest="d1",
    )
    rec2 = npv.ClosureRecord(
        origin=tmp_path / "leg2.closure.json", platform="cpu", leg=leg2.resolve(),
        leg_sha256=hashlib.sha256(b"leg2-bytes").hexdigest(),
        entries=(entry_attest,), digest="d2",
    )
    live_maps: dict[Path, str] = {Path("/lib/x86_64-linux-gnu/libc.so.6"): "libc.so.6"}
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: dict(live_maps))

    # Enforce leg 1 and call native_closure_identity -> marks leg 1 reverified AND _REVERIFIED[0]=True
    enf1 = npv._enforce(rec1, npv.LibraryUnusable, "")
    npv._ENFORCED[rec1.leg] = enf1
    npv._PLATFORM_LEG["CUDA"] = rec1.leg
    npv.native_closure_identity("CUDA")
    assert enf1.reverified is True and npv._REVERIFIED[0] is True

    # Now enforce leg 2 BEFORE libfoo.so.1 is mapped -> enf2.verified is empty, enf2.reverified is False
    enf2 = npv._enforce(rec2, npv.LibraryUnusable, "")
    npv._ENFORCED[rec2.leg] = enf2
    npv._PLATFORM_LEG["cpu"] = rec2.leg
    id_before = enf2.identity
    assert fam_foo not in enf2.verified
    assert enf2.reverified is False

    # Late-map libfoo.so.1 at alternate path with identical SHA-256
    live_maps[lib_a_alt.resolve()] = "libfoo.so.1"
    id_after = npv.native_closure_identity("cpu")
    assert enf2.reverified is True
    assert fam_foo in enf2.verified
    assert enf2.verified[fam_foo][0] == lib_a_alt.resolve()
    assert enf2.identity == id_after
    assert id_after != id_before  # identity recomputed to reflect late-mapped path!


# =========================================================================
# 8. services/*/pyproject.toml hygiene
# =========================================================================

def test_service_pyprojects_have_no_ghost_testpaths_and_ignore_bench():
    services_dir = REPO / "services"
    for svc in sorted(p for p in services_dir.iterdir() if p.is_dir()):
        pyproject = svc / "pyproject.toml"
        assert pyproject.is_file()
        doc = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        ini = doc.get("tool", {}).get("pytest", {}).get("ini_options", {})
        if not (svc / "tests").is_dir():
            assert "testpaths" not in ini, f"{svc.name}/pyproject.toml still declares ghost testpaths"
            assert "markers" not in ini, f"{svc.name}/pyproject.toml still declares ghost markers"
        if (svc / "bench").is_dir():
            assert "bench" in ini.get("norecursedirs", ()), (
                f"{svc.name}/pyproject.toml must exclude bench/ via norecursedirs"
            )
