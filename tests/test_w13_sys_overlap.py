"""Wave 13 Lane B tests: nested-JIT SUMMA LHS, async zeta_q flush order, and parallel_transport roofline."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[1]
HSUITE = ROOT / "tests" / "hsuite"


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _put(arr, mesh: Mesh, spec: P):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def test_cuda_lhs_jit_top_and_nested():
    """CUDA-only LHS activates on top-level/lowered multi-GPU CUDA and compiles cleanly when nested."""
    import distrib_la._panel_matmul as pm
    from distrib_la import cuda_lhs_compiler_options, cuda_lhs_jit, gemm_plan
    from isdf import galerkin, zeta_mubatch

    mesh2 = _mesh_2x2()
    mesh1 = _mesh_1x1()

    # 1. Platform & mesh-size gating: CUDA px>1 ONLY; never ROCm, CPU, or 1x1.
    with patch.object(pm, "mesh_platform", return_value="CUDA"):
        assert cuda_lhs_compiler_options(mesh2) == {
            "xla_gpu_enable_latency_hiding_scheduler": True
        }
        assert cuda_lhs_compiler_options(mesh1) is None
    for plat in ("ROCm", "cpu"):
        with patch.object(pm, "mesh_platform", return_value=plat):
            assert cuda_lhs_compiler_options(mesh2) is None

    rng = np.random.default_rng(1301)
    q, m, k, n = 2, 8, 8, 8
    A_np = rng.standard_normal((q, m, k)) + 1j * rng.standard_normal((q, m, k))
    B_np = rng.standard_normal((q, k, n)) + 1j * rng.standard_normal((q, k, n))
    C_np = rng.standard_normal((q, m, n)) + 1j * rng.standard_normal((q, m, n))
    A = _put(A_np, mesh2, P(None, "x", "y"))
    B = _put(B_np, mesh2, P(None, "x", "y"))
    C = _put(C_np, mesh2, P(None, "x", "y"))
    ref_ab = A_np @ B_np
    ref_abc = ref_ab + C_np

    # 2. Construct plans/kernels under simulated CUDA 2x2 mesh to verify
    #    _CudaLhsJit creation & exact compiler_options, while dropping CUDA-only
    #    options before CPU execution so we exercise the real XLA CPU runtime.
    recorded_opts = []
    real_jit = jax.jit

    def _recording_jit(fn, *args, **kwargs):
        recorded_opts.append(kwargs.get("compiler_options"))
        clean_kwargs = dict(kwargs)
        clean_kwargs.pop("compiler_options", None)
        return real_jit(fn, *args, **clean_kwargs)

    with patch.object(pm, "mesh_platform", return_value="CUDA"), \
            patch.object(pm.jax, "jit", side_effect=_recording_jit):
        plan = gemm_plan(mesh2, m=m, k=k, n=n, nq=q, dtype=np.complex128,
                         alpha=1.0, beta=0.0, layout="face")
        plan_b1 = gemm_plan(mesh2, m=m, k=k, n=n, nq=q, dtype=np.complex128,
                            alpha=1.0, beta=1.0, layout="face")
        galerkin._panel_matmul_kernel.cache_clear()
        pm_k = galerkin._panel_matmul_kernel(mesh2, "N", "N")
        zeta_mubatch._kernel_cache.clear()
        step_fn = zeta_mubatch._face_step_kernel(
            mesh2, Q=2, g_tile=4, with_v=True, inverse=True,
            direct_face=True, need_zt=True, room_hint=1 << 26)

    assert isinstance(plan._fn_no_c, pm._CudaLhsJit)
    assert isinstance(plan._fn_with_c, pm._CudaLhsJit)
    assert isinstance(plan_b1._fn_with_c, pm._CudaLhsJit)
    assert plan._fn_no_c.compiler_options == {
        "xla_gpu_enable_latency_hiding_scheduler": True
    }
    assert isinstance(pm_k, pm._CudaLhsJit)
    assert isinstance(step_fn, pm._CudaLhsJit)
    assert {"xla_gpu_enable_latency_hiding_scheduler": True} in recorded_opts

    try:
        # 2a. matmul_plan (_panel_plan): top-level, .lower(), nested jax.jit, jax.eval_shape
        out_top = np.asarray(plan(A, B))
        np.testing.assert_allclose(out_top, ref_ab, rtol=1e-13, atol=1e-13)

        out_c = np.asarray(plan_b1(A, B, C))
        np.testing.assert_allclose(out_c, ref_abc, rtol=1e-13, atol=1e-13)

        lowered_exec = plan._fn_no_c.lower(A, B).compile()
        np.testing.assert_allclose(np.asarray(lowered_exec(A, B)), ref_ab, rtol=1e-13, atol=1e-13)

        @jax.jit
        def _nested_plan(x, y):
            return plan(x, y)

        np.testing.assert_allclose(np.asarray(_nested_plan(A, B)), ref_ab, rtol=1e-13, atol=1e-13)

        shp = jax.eval_shape(plan._fn_no_c, A, B)
        assert shp.shape == (q, m, n) and shp.dtype == jnp.complex128

        # 2b. galerkin._panel_matmul_kernel: top-level + nested
        np.testing.assert_allclose(np.asarray(pm_k(A, B)), ref_ab, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda x, y: pm_k(x, y))(A, B)),
            ref_ab, rtol=1e-13, atol=1e-13)

        # 2c. zeta_mubatch._face_step_kernel: top-level, .lower(), jax.eval_shape, nested
        F_arr = _put(rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8)),
                     mesh2, P(None, "x", "y"))
        Z_arr = _put(rng.standard_normal((2, 8, 4)) + 1j * rng.standard_normal((2, 8, 4)),
                     mesh2, P(None, "x", "y"))
        v_arr = _put(np.ones((2, 4), dtype=np.complex128), mesh2, P())
        ngk_arr = _put(np.array([4, 4], dtype=np.int32), mesh2, P())
        sl_arr = _put(np.zeros((2, 1), dtype=np.int32), mesh2, P())
        t_arr = _put(np.int32(0), mesh2, P())
        V0 = _put(np.zeros((2, 8, 8), dtype=np.complex128), mesh2, P(None, "x", "y"))
        S0 = _put(np.zeros((2, 8, 1), dtype=np.complex128), mesh2, P(None, ("x", "y"), None))

        eval_out = jax.eval_shape(step_fn, F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0)
        assert len(eval_out) == 3 and eval_out[0].shape == (2, 8, 8)
        comp = step_fn.lower(F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0).compile()
        V_out, S_out, zt_out = comp(F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr, V0, S0)
        assert V_out.shape == (2, 8, 8) and zt_out.shape == (2, 8, 4)

        @jax.jit
        def _nested_step(F_, Z_, v_, ngk_, sl_, t_, V_, S_):
            return step_fn(F_, Z_, v_, ngk_, sl_, t_, V_, S_)

        V_n, _, zt_n = _nested_step(
            F_arr, Z_arr, v_arr, ngk_arr, sl_arr, t_arr,
            _put(np.zeros((2, 8, 8), dtype=np.complex128), mesh2, P(None, "x", "y")),
            _put(np.zeros((2, 8, 1), dtype=np.complex128), mesh2, P(None, ("x", "y"), None)))
        np.testing.assert_allclose(np.asarray(V_n), np.asarray(V_out), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(zt_n), np.asarray(zt_out), rtol=1e-13, atol=1e-13)
    finally:
        galerkin._panel_matmul_kernel.cache_clear()
        zeta_mubatch._kernel_cache.clear()

    # 3. Direct JAX nested-compiler_options proof: raw nested jit with a real
    #    compiler option fails with ValueError, while _CudaLhsJit succeeds both
    #    at top-level and nested inside jax.jit / jax.eval_shape!
    real_opt = {"xla_embed_ir_in_executable": False}
    raw_with_opt = jax.jit(lambda x: x * 2.0, compiler_options=real_opt)
    with pytest.raises(ValueError, match="compiler_options"):
        jax.jit(lambda x: raw_with_opt(x))(jnp.ones((4,)))
    wrapped = pm._CudaLhsJit(lambda x: x * 2.0, real_opt, {})
    np.testing.assert_allclose(np.asarray(wrapped(jnp.ones((4,)))), np.full((4,), 2.0))
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda x: wrapped(x))(jnp.ones((4,)))),
        np.full((4,), 2.0))
    assert jax.eval_shape(wrapped, jax.ShapeDtypeStruct((4,), jnp.float64)).shape == (4,)

    # 4. On ROCm: cuda_lhs_jit returns plain jax.jit (never _CudaLhsJit).
    with patch.object(pm, "mesh_platform", return_value="ROCm"):
        rocm_fn = cuda_lhs_jit(mesh2, lambda x: x + 1)
        assert not isinstance(rocm_fn, pm._CudaLhsJit)


def test_zeta_mubatch_write_dispatched_before_next_read():
    """ZetaG._contract_v_face dispatches write_slab(t) before staging read_tile(t+1)."""
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import PaddedAxis

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1302)
    Q, mu, n_G, g_tile, b = 2, 8, 12, 4, 8
    q_axis = PaddedAxis(logical=Q, carrier=4, divisor=4, name="q")
    g_axis = PaddedAxis(logical=n_G, carrier=n_G, divisor=g_tile, name="g")
    store = ZStore(mesh=mesh2, q_axis=q_axis, mu_pad=mu, g_axis=g_axis, b=b,
                   placement="host")
    Z_full = rng.standard_normal((Q, mu, n_G)) + 1j * rng.standard_normal((Q, mu, n_G))
    store.write_batch(0, _put(Z_full, mesh2, P(None, ("x", "y"), None)))

    F_np = rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    F_dev = _put(F_np, mesh2, P(None, "x", "y"))
    ngk = np.array([10, 12], dtype=np.int32)
    gvecs = np.zeros((Q, 3, n_G), dtype=np.int32)
    zeta = ZetaG(
        store, mesh=mesh2, L_q=F_dev, lu_piv=None, solver_kind="inverse",
        batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=ngk, gvec_components=gvecs, path="/tmp/unused_zeta.h5")

    events = []
    written_tiles = {}
    orig_read = store.read_tile

    def _tracked_read(t):
        events.append(("read", int(t)))
        return orig_read(t)

    class _MockZetaIO:
        retained_previous_write_inputs = 3

        def write_device_scratch(self, name, value):
            return 0

        def write_slab(self, name, arr, *, offset=(0, 0, 0)):
            g0 = int(offset[2])
            events.append(("write", g0 // g_tile))
            written_tiles[g0] = np.asarray(arr).copy()

        def sync_writes(self):
            events.append(("sync", -1))

    v_tab = rng.standard_normal((Q, n_G)) + 1j * rng.standard_normal((Q, n_G))
    keep = np.array([[0], [1]], dtype=np.int32)
    store.read_tile = _tracked_read
    try:
        V_out = np.asarray(zeta.contract_v(v_tab, keep=keep, zeta_io=_MockZetaIO()))
    finally:
        store.read_tile = orig_read

    # Every tile t's write must enter the async lane BEFORE tile t+1 is staged.
    assert events == [
        ("read", 0), ("write", 0),
        ("read", 1), ("write", 1),
        ("read", 2), ("write", 2),
    ]

    # Exact mathematical parity of V and written zeta_q_G.
    zeta_ref = np.einsum("qmn,qng->qmg", F_np, Z_full)
    for q_i in range(Q):
        zeta_ref[q_i, :, ngk[q_i]:] = 0.0
    V_ref = np.einsum("qmg,qg,qng->qmn", np.conj(zeta_ref), v_tab, zeta_ref)
    np.testing.assert_allclose(V_out, V_ref, rtol=1e-13, atol=1e-13)
    zeta_written = np.concatenate([written_tiles[t * g_tile] for t in range(3)], axis=2)
    np.testing.assert_allclose(zeta_written, zeta_ref, rtol=1e-13, atol=1e-13)


def test_parallel_transport_diagonal_and_lm2_parity():
    """link_connection (lm2=dag(lp2[km2])) and link_covariant_derivative_diagonal match general paths to ~1e-14."""
    from functools import partial
    from common.parallel_transport import (
        build_neighbor_table,
        link_connection,
        link_covariant_derivative,
        link_covariant_derivative_diagonal,
        link_stencil,
        make_distributed_band_matmul,
    )
    from file_io import parallel_transport as pt

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1303)
    nb = 8
    bm_ref = make_distributed_band_matmul(mesh2, n_batch_axes=1)
    bm_fast, bm_fast_adj = pt._pt_face_matmuls(mesh2, nb)
    dag_fn = partial(pt._sharded_dagger, mesh=mesh2)

    def _random_unitary_links(nd, nk):
        out = np.empty((nd, nk, nb, nb), dtype=np.complex128)
        for d in range(nd):
            for k in range(nk):
                a = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
                skew = 0.1 * (a - a.conj().T)
                out[d, k] = np.linalg.solve(np.eye(nb) - skew, np.eye(nb) + skew)
        return out

    # Case 1: 5x3x1 (order-4 on x, order-2 on y, COLLAPSED position operator on z!)
    grid = (5, 3, 1)
    nk = 15
    bvec = np.diag([1.1, 1.3, 0.7])
    coords = np.stack(
        np.meshgrid(np.arange(5), np.arange(3), np.arange(1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    stencil = link_stencil(grid, bvec)
    assert stencil.axis_rules == (4, 2, 0)
    plus = build_neighbor_table(coords, grid, stencil.steps)
    links_np = _random_unitary_links(stencil.ndir, nk)
    pos_np = np.zeros((3, nk, nb, nb), dtype=np.complex128)
    z_raw = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    pos_np[2] = 0.5 * (z_raw + np.swapaxes(z_raw.conj(), -1, -2))
    en_np = rng.standard_normal((nk, nb))

    links_s = _put(links_np, mesh2, P(None, None, "x", "y"))
    pos_s = _put(pos_np, mesh2, P(None, None, "x", "y"))
    H_s = pt._diagonal_hamiltonian_fn(mesh2, jnp.complex128)(jnp.asarray(en_np))

    # Connection parity (explicit lm2 reference vs algebraic lm2=dag(lp2[km2]) + panel_matmul + ppermute)
    A_fast = np.asarray(link_connection(
        links_s, plus, stencil, band_matmul=bm_fast,
        collapsed_position=pos_s, dagger_fn=dag_fn))
    A_ref = np.asarray(link_connection(
        links_s, plus, stencil, band_matmul=bm_ref, collapsed_position=pos_s))
    np.testing.assert_allclose(A_fast, A_ref, rtol=1e-13, atol=1e-13)

    # Diagonal covariant derivative parity on BOTH stencil axes (order-4 & order-2) AND collapsed axis
    D_ref = np.asarray(link_covariant_derivative(
        H_s, links_s, plus, stencil, band_matmul=bm_ref, collapsed_position=pos_s))
    D_fast = np.asarray(link_covariant_derivative_diagonal(
        jnp.asarray(en_np), links_s, plus, stencil, mesh=mesh2,
        band_matmul=bm_fast, band_matmul_adj=bm_fast_adj,
        collapsed_position=pos_s, dagger_fn=dag_fn))
    np.testing.assert_allclose(D_fast, D_ref, rtol=1e-13, atol=1e-13)

    # Verify collapsed axis matches exact -i Z_mn (E_n - E_m)
    D_z_analytic = (-1.0j) * pos_np[2] * (en_np[:, None, :] - en_np[:, :, None])
    np.testing.assert_allclose(D_fast[2], D_z_analytic, rtol=1e-13, atol=1e-13)

    # Verify _link_center_tile scales on 148-atom P=16 geometry instead of falling back to hold=False
    fake_mesh16 = SimpleNamespace(size=16, axis_names=("x", "y"), shape={"x": 4, "y": 4})
    t_small, hold_small = pt._link_center_tile(
        fake_mesh16, nbands=3400, nspinor=2, file_nspinor=2,
        ngkmax=18000, n_dir=3, n_centers=9, budget_bytes=None)
    t_gpu, hold_gpu = pt._link_center_tile(
        fake_mesh16, nbands=3400, nspinor=2, file_nspinor=2,
        ngkmax=18000, n_dir=3, n_centers=9, budget_bytes=40.0 * (1 << 30))
    assert (t_small, hold_small) == (1, False)
    assert hold_gpu is True and t_gpu >= 5


def test_parallel_transport_zero_readbacks_and_parity(tmp_path):
    """End-to-end PT on H2- slab skips all 3 readbacks (links, position, velocity) with bit-exact H5 parity."""
    h2_wfn = HSUITE / "fixture" / "WFN.h5"
    if not h2_wfn.is_file():
        pytest.skip("H2- fixture WFN.h5 not present")

    from common.parallel_transport import band_storage_extent, wfn_fingerprint
    from distrib_la import ROUTE_BATCH_RESHARD
    from file_io import parallel_transport as pt
    from file_io.slab_io import SlabIO
    from wfn_loader import WfnLoader

    mesh2 = _mesh_2x2()
    rng = np.random.default_rng(1304)

    class _DummyReport:
        def heading(self, *_a, **_k):
            pass

        def emit(self, *_a, **_k):
            pass

    with WfnLoader(h2_wfn, mesh=mesh2) as wfn:
        sym = wfn.symmetry()
        nb = int(wfn.nbands)
        nb_pad = band_storage_extent(mesh2, nb)
        nk = int(sym.nk_tot)

        # Synthetic Hermitian velocity & collapsed position on the exact padded layout.
        v_raw = rng.standard_normal((nk, 3, nb, nb)) + 1j * rng.standard_normal((nk, 3, nb, nb))
        v_np = np.zeros((nk, 3, nb_pad, nb_pad), dtype=np.complex128)
        v_np[:, :, :nb, :nb] = 0.5 * (v_raw + np.swapaxes(v_raw.conj(), -1, -2))
        z_raw = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
        pos_np = np.zeros((nk, 3, nb_pad, nb_pad), dtype=np.complex128)
        pos_np[:, 2, :nb, :nb] = 0.5 * (z_raw + np.swapaxes(z_raw.conj(), -1, -2))

        v_dev = _put(v_np, mesh2, P(None, None, "x", "y"))
        pos_dev = _put(pos_np, mesh2, P(None, None, "x", "y"))
        fp = wfn_fingerprint(wfn)
        centers = np.array([np.nan, np.nan, 0.5], dtype=np.float64)

        # 1. Optimized fast path: zero readbacks of links_ibz, collapsed_position_reduced, velocity_dft_cart.
        fast_path = tmp_path / "pt_fast.h5"
        read_datasets = []
        open_modes = []
        orig_read = SlabIO.read_slab
        orig_init = SlabIO.__init__

        def _count_init(self, path, mode="r", *a, **kw):
            if str(path) == str(fast_path):
                open_modes.append(str(mode))
            return orig_init(self, path, mode=mode, *a, **kw)

        def _count_read(self, name, *a, **kw):
            if str(getattr(self, "path", "")) == str(fast_path):
                read_datasets.append(str(name))
            return orig_read(self, name, *a, **kw)

        with patch.object(SlabIO, "__init__", _count_init), \
                patch.object(SlabIO, "read_slab", _count_read):
            kept_pos = pt.initialize_parallel_transport_artifact(
                fast_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                effective_nspinor=int(wfn.nspinor), bispinor=False,
                velocity_dft_kmajor=v_dev, wfn_path=str(h2_wfn),
                wfn_fingerprint=fp, vnl_included=True, rcond=1.0e-10,
                collapsed_position_kmajor=pos_dev,
                collapsed_axis_centers=centers,
                return_position_dir_major=True)
            assert kept_pos is not None
            pt.complete_parallel_transport(
                fast_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                bispinor=False, batched_route=ROUTE_BATCH_RESHARD,
                eigh_backend="auto", rcond=1.0e-10, velocity_only=False,
                atol=5e-4, rtol=5e-3, report=_DummyReport(),
                preloaded_velocity_kmajor=v_dev,
                preloaded_collapsed_position=kept_pos)

        # ZERO readbacks of any dataset from pt_fast.h5, and ZERO mode='r' reopens!
        assert read_datasets == [], f"unexpected PT readbacks: {read_datasets}"
        assert "r" not in open_modes, f"unexpected mode='r' reopen: {open_modes}"
        assert open_modes == ["w", "a", "a"], f"expected [init w, links+conn a, val a], got {open_modes}"

        # 2. Reference disk-readback path (no preloads, forced links readback).
        ref_path = tmp_path / "pt_ref.h5"
        pt.initialize_parallel_transport_artifact(
            ref_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
            effective_nspinor=int(wfn.nspinor), bispinor=False,
            velocity_dft_kmajor=v_dev, wfn_path=str(h2_wfn),
            wfn_fingerprint=fp, vnl_included=True, rcond=1.0e-10,
            collapsed_position_kmajor=pos_dev,
            collapsed_axis_centers=centers)
        with patch("common.gpu_utils.device_budget_bytes", return_value=1.0):
            pt.write_parallel_transport_artifact(
                ref_path, wfn=wfn, sym=sym, mesh=mesh2, nbands=nb,
                bispinor=False, batched_route=ROUTE_BATCH_RESHARD,
                eigh_backend="auto", rcond=1.0e-10)
        pt.validate_parallel_transport_artifact(
            ref_path, mesh=mesh2, kgrid=wfn.kgrid,
            bvec_cart=np.asarray(wfn.bvec) * float(wfn.blat),
            nbands=nb, atol=5e-4, rtol=5e-3)

    # 3. Full HDF5 dataset & attribute parity between zero-readback fast path and disk-readback ref.
    with h5py.File(fast_path, "r") as ff, h5py.File(ref_path, "r") as fr:
        fast_ds, ref_ds = [], []
        ff.visititems(lambda n, o: fast_ds.append(n) if isinstance(o, h5py.Dataset) else None)
        fr.visititems(lambda n, o: ref_ds.append(n) if isinstance(o, h5py.Dataset) else None)
        assert sorted(fast_ds) == sorted(ref_ds)
        for name in sorted(ref_ds):
            a, b = ff[name][...], fr[name][...]
            assert a.shape == b.shape, (name, a.shape, b.shape)
            if a.size and np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
                scale = float(np.nanmax(np.abs(b))) if np.any(np.isfinite(b)) else 1.0
                scale = scale or 1.0
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * scale, equal_nan=True, err_msg=name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=name)
