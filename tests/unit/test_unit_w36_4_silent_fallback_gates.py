"""Wave 36.4 unit tests: fail-closed silent-fallback gates (F1-P0-1..4 & F1-P1-1..4).

Covers all seven silent-fallback closures without requiring a live GPU:
1. ``PsiGStore._sphere_tx`` precomputation + propagation into ``to_rchunk_inner``
   across ``_rchunk_kernel``, ``_rows_fullr_kernel``, and ``_bandchunk_fullr_kernel``,
   plus ``GATE wfn_unpruned_traced_fft`` in ``to_rchunk_inner`` / ``to_rmu_inner``.
2. ``ffi.lg_project.probe_lg_project`` & ``require_lg_project``, plus
   ``GATE lg_project_ffi_unavailable`` in ``symmetry_maps.qgrid_trs`` and
   ``gw.mpa.sigma_tangential`` (including ``all_id=True`` and pre-``can_fuse_raw_partner``).
3. ``MixedBasisPairConvolution(backend=None)`` refusing silent ``RuntimeError -> "xla"``
   while preserving explicit ``backend="xla"`` and ``ffi.fft.xla_reference()``.
4. ``distrib_la.resolve_cholesky_face_backend`` raising
   ``GATE cholesky_face_cusolvermp_unavailable`` on 2D square CUDA meshes while
   keeping explicit ``requested="native2d"`` untouched.
5. ``isdf.route_g._route_g_stage0_step_kernel`` enforcing
   ``GATE route_g_stage0_fft_fallback`` on production ``>= 32^3`` grids.
6. ``common.mtxel_sweep.sweep_matrix_elements`` raising
   ``GATE mtxel_sweep_unpruned_fft`` when a band-layout operator lacks a
   ``SphereBoxPlan`` on a ``>= 32^3`` grid.
7. ``GATE `` re-raise + one-shot fallback warnings in ``isdf.core._charge_factor_room_plan``
   and ``distrib_la.plan._measured_rounds``.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


def _fake_mesh(px: int, py: int, platform: str):
    kind = {
        "CUDA": "NVIDIA A100-SXM4-80GB",
        "ROCM": "AMD Instinct MI250X",
        "cpu": "cpu",
    }[platform]
    plat = "cpu" if platform == "cpu" else "gpu"
    devs = np.array(
        [SimpleNamespace(platform=plat, device_kind=kind) for _ in range(px * py)]
    ).reshape(px, py)
    return SimpleNamespace(shape={"x": px, "y": py}, devices=devs, axis_names=("x", "y"))


# ---------------------------------------------------------------------------
# 1. PsiGStore._sphere_tx propagation & GATE wfn_unpruned_traced_fft
# ---------------------------------------------------------------------------

def test_psi_g_store_sphere_tx_passed_to_rchunk_inner(cpu_mesh_2x2, monkeypatch):
    """PsiGStore builds a tight SphereBoxPlan and forwards (sphere_tx, mesh) to all 3 kernels."""
    from common.collectives import device_put_process_local
    from common.psi_G_store import PsiGStore
    from common import wfn_transforms as wt

    fft_grid = (8, 8, 8)
    ny, nz = fft_grid[1], fft_grid[2]
    # Sparse 2x2x2 corner in an 8x8x8 box -> bbox_shape == (2, 2, 2), strictly pruned.
    coords = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    flat = np.array([gx * ny * nz + gy * nz + gz for gx, gy, gz in coords], dtype=np.int32)
    g_idx_np = np.stack([flat, flat], axis=0)  # (nk=2, ngkmax=4)

    class _FakeLoader:
        nkpts = 2
        ngkmax = 4
        nbands = 4

        def box_index(self, *, k="full_bz"):
            return g_idx_np

        def box_index_dev(self, *, k="full_bz", mesh=None):
            return device_put_process_local(g_idx_np, NamedSharding(mesh, P(None, None)))

        def kvecs(self, *, k="full_bz"):
            return np.zeros((2, 3), dtype=np.float64)

        def load(self, *, bands, k="full_bz", sharding=None, bispinor=False, bispinor_lift=None):
            b0, b1 = bands
            arr = np.ones((2, b1 - b0, 1, 4), dtype=np.complex128)
            return device_put_process_local(arr, NamedSharding(cpu_mesh_2x2, sharding))

    meta = SimpleNamespace(
        nk_tot=2, nspinor=1, fft_grid=fft_grid,
        n_rtot=int(np.prod(fft_grid)), b_id_4=4, b_id_4_user=4,
    )
    store = PsiGStore(
        loader=_FakeLoader(), mesh_xy=cpu_mesh_2x2,
        band_chunk_ranges=((0, 4),), meta=meta,
    )
    try:
        assert store._sphere_tx is not None
        assert not store._sphere_tx.is_full
        assert store._sphere_tx.bbox_shape == (2, 2, 2)

        seen_calls: list[tuple] = []
        orig_to_rchunk_inner = wt.to_rchunk_inner

        def _spy_to_rchunk_inner(*args, **kwargs):
            seen_calls.append((kwargs.get("sphere_tx"), kwargs.get("mesh")))
            return orig_to_rchunk_inner(*args, **kwargs)

        monkeypatch.setattr(wt, "to_rchunk_inner", _spy_to_rchunk_inner)

        # (a) _rchunk_kernel via iter_rchunk_bandwise
        chunks = list(store.iter_rchunk_bandwise(
            0, 16, product_r_spec=P(None, None, None, ("y", "x")),
        ))
        assert len(chunks) == 1

        # (b) _rows_fullr_kernel
        rows, row_k, _ = store.gather_state_rows([0, 1, 2, 3], band_start=0, band_count=4)
        store._rows_fullr_kernel(int(rows.shape[0]), 1)(
            rows, row_k, store.g_index, store.kvecs_frac,
        )

        # (c) _bandchunk_fullr_kernel
        bc0 = device_put_process_local(np.int32(0), NamedSharding(cpu_mesh_2x2, P()))
        store._bandchunk_fullr_kernel(1)(store.g_index, store.kvecs_frac, bc0)

        assert len(seen_calls) == 3, f"expected 3 traced to_rchunk_inner calls, got {len(seen_calls)}"
        for sphere_arg, mesh_arg in seen_calls:
            assert sphere_arg == store._sphere_tx
            assert mesh_arg is cpu_mesh_2x2
    finally:
        store.close()


def test_wfn_transforms_gate_unpruned_traced_fft():
    """Traced g_index without SphereBoxPlan fails closed on >=32^3 grids; tiny grids & escapes pass."""
    from common.sphere_fft import SphereBoxPlan
    from common.wfn_transforms import to_rchunk_inner, to_rmu_inner

    psi_sds = jax.ShapeDtypeStruct((1, 1, 1, 4), jnp.complex128)
    g_sds = jax.ShapeDtypeStruct((1, 4), jnp.int32)
    r_mu_sds = jax.ShapeDtypeStruct((3, 3), jnp.int32)
    prod_grid = (32, 32, 32)
    tiny_grid = (8, 8, 8)

    with pytest.raises(RuntimeError, match="GATE wfn_unpruned_traced_fft"):
        jax.eval_shape(lambda p, g: to_rchunk_inner(p, g, prod_grid, 0, 16), psi_sds, g_sds)

    with pytest.raises(RuntimeError, match="GATE wfn_unpruned_traced_fft"):
        jax.eval_shape(lambda p, g, rm: to_rmu_inner(p, g, prod_grid, rm), psi_sds, g_sds, r_mu_sds)

    # Explicit precomputed SphereBoxPlan succeeds on >= 32^3.
    plan = SphereBoxPlan.from_box_index(np.array([[0, 1, 32, 1024]], dtype=np.int32), prod_grid)
    assert plan is not None and not plan.is_full
    out_rc = jax.eval_shape(
        lambda p, g: to_rchunk_inner(p, g, prod_grid, 0, 16, sphere_tx=plan), psi_sds, g_sds,
    )
    assert out_rc.shape == (1, 1, 1, 16)
    out_rm = jax.eval_shape(
        lambda p, g, rm: to_rmu_inner(p, g, prod_grid, rm, sphere_tx=plan),
        psi_sds, g_sds, r_mu_sds,
    )
    assert out_rm.shape == (1, 1, 1, 3)

    # Explicit allow_unpruned_fallback=True escape succeeds on >= 32^3.
    out_esc = jax.eval_shape(
        lambda p, g: to_rchunk_inner(p, g, prod_grid, 0, 16, allow_unpruned_fallback=True),
        psi_sds, g_sds,
    )
    assert out_esc.shape == (1, 1, 1, 16)

    # Tiny < 32^3 grids remain permitted without a precomputed plan.
    out_tiny_rc = jax.eval_shape(
        lambda p, g: to_rchunk_inner(p, g, tiny_grid, 0, 16), psi_sds, g_sds,
    )
    out_tiny_rm = jax.eval_shape(
        lambda p, g, rm: to_rmu_inner(p, g, tiny_grid, rm), psi_sds, g_sds, r_mu_sds,
    )
    assert out_tiny_rc.shape == (1, 1, 1, 16)
    assert out_tiny_rm.shape == (1, 1, 1, 3)


# ---------------------------------------------------------------------------
# 2. lg_project probe/require + qgrid_trs + sigma_tangential gates
# ---------------------------------------------------------------------------

def test_lg_project_probe_and_require_gates(cpu_mesh_2x2, monkeypatch, caplog):
    """probe_lg_project preserves reason; require_lg_project gates CUDA/ROCm and warns once on CPU."""
    from ffi import lg_project as lg_ffi
    from ffi.common import ffi_loader

    cuda_mesh = _fake_mesh(2, 2, "CUDA")
    rocm_mesh = _fake_mesh(2, 2, "ROCM")

    monkeypatch.setattr(lg_ffi, "_PROBE_CACHE", {})
    monkeypatch.setattr(lg_ffi, "_WARNED_CPU_FALLBACK", set())
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (False, "missing liblorrax_ffi.so"))

    assert lg_ffi.probe_lg_project(cuda_mesh) == (False, "missing liblorrax_ffi.so")
    with pytest.raises(RuntimeError, match=r"GATE lg_project_ffi_unavailable: missing liblorrax_ffi\.so"):
        lg_ffi.require_lg_project(cuda_mesh)
    with pytest.raises(RuntimeError, match=r"GATE lg_project_ffi_unavailable: missing liblorrax_ffi\.so"):
        lg_ffi.require_lg_project(rocm_mesh)

    # xla_reference() returns (False, "xla_reference") and never raises.
    with lg_ffi.xla_reference():
        assert lg_ffi.probe_lg_project(cuda_mesh) == (False, "xla_reference")
        assert lg_ffi.require_lg_project(cuda_mesh) is False

    # CPU emits a one-shot warning and returns False.
    with caplog.at_level(logging.WARNING, logger=lg_ffi.log.name):
        assert lg_ffi.require_lg_project(cpu_mesh_2x2) is False
        assert lg_ffi.require_lg_project(cpu_mesh_2x2) is False
    cpu_warns = [r for r in caplog.records if "lorrax_lg_project FFI unavailable" in r.getMessage()]
    assert len(cpu_warns) == 1

    # Usable FFI returns (True, "ok") / True.
    monkeypatch.setattr(lg_ffi, "_PROBE_CACHE", {})
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (True, "ok"))
    assert lg_ffi.probe_lg_project(cuda_mesh) == (True, "ok")
    assert lg_ffi.require_lg_project(cuda_mesh) is True


def test_qgrid_trs_and_sigma_tangential_lg_project_gpu_gates(cpu_mesh_2x2, monkeypatch, caplog):
    """qgrid_trs and sigma_tangential (incl. all_id=True & synthesis setup) refuse silent GPU XLA fallback."""
    from common.collectives import device_put_process_local
    from ffi import lg_project as lg_ffi
    from ffi.common import ffi_loader
    from gw import qgrid_symmetry
    from gw.mpa import sigma_tangential as st
    from symmetry_maps import qgrid_trs

    m = 8
    rot_id = np.eye(3, dtype=np.int64)
    rot_z = np.diag([1, 1, -1]).astype(np.int64)
    rots = np.stack([rot_id, rot_z, -rot_id, -rot_z], axis=0)
    p_id = np.arange(m, dtype=np.int32)
    p_sw = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    sym_perm = np.stack([p_id, p_sw, p_id, p_sw], axis=0)
    L_tab = np.zeros((4, m, 3), dtype=np.int32)
    qids = np.array([0, 1], dtype=np.int32)
    qfrac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    act = np.array([0, 1, 2, 3], dtype=np.int32)

    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rng = np.random.default_rng(3640)
    op_d = device_put_process_local(rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m)), face)
    pt_d = device_put_process_local(rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m)), face)

    monkeypatch.setattr(lg_ffi, "_PROBE_CACHE", {})
    monkeypatch.setattr(lg_ffi, "_WARNED_CPU_FALLBACK", set())
    monkeypatch.setattr(qgrid_trs, "_LITTLE_GROUP_PROJECTORS", {})
    monkeypatch.setattr(qgrid_trs, "_LITTLE_GROUP_FAST_CACHE", {})
    monkeypatch.setattr(qgrid_trs, "_WARNED_LG_CPU_FALLBACK", set())
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (False, "missing cuda lg_project .so"))
    monkeypatch.setattr(lg_ffi, "_mesh_platform", lambda _m: "CUDA")

    # (a) qgrid_trs: GPU without FFI raises GATE; xla_reference succeeds without poisoning cache.
    with lg_ffi.xla_reference():
        w_ref, _ = qgrid_trs.project_little_group_operator(
            op_d, transposed_partner=pt_d, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rots, sym_perm=sym_perm, L_table=L_tab,
            active_symmetry_rows=act, kgrid=(2, 1, 1), n_sym_spatial=2, mesh=cpu_mesh_2x2,
        )
        assert w_ref.shape == (2, m, m)

    with pytest.raises(RuntimeError, match=r"GATE lg_project_ffi_unavailable.*missing cuda lg_project \.so"):
        qgrid_trs.project_little_group_operator(
            op_d, transposed_partner=pt_d, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rots, sym_perm=sym_perm, L_table=L_tab,
            active_symmetry_rows=act, kgrid=(2, 1, 1), n_sym_spatial=2, mesh=cpu_mesh_2x2,
        )

    # CPU emits a one-shot warning and succeeds.
    monkeypatch.setattr(lg_ffi, "_mesh_platform", lambda _m: "cpu")
    with caplog.at_level(logging.WARNING, logger=qgrid_trs._LOG.name):
        w_cpu, _ = qgrid_trs.project_little_group_operator(
            op_d, transposed_partner=pt_d, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rots, sym_perm=sym_perm, L_table=L_tab,
            active_symmetry_rows=act, kgrid=(2, 1, 1), n_sym_spatial=2, mesh=cpu_mesh_2x2,
        )
        assert w_cpu.shape == (2, m, m)
    assert any("lorrax_lg_project FFI unavailable" in r.getMessage() for r in caplog.records)

    # (b) sigma_tangential._build_tangential_lg_realizer with all_id=True + has_fixed=True on GPU.
    monkeypatch.setattr(lg_ffi, "_PROBE_CACHE", {})
    monkeypatch.setattr(lg_ffi, "_mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(qgrid_symmetry, "tangential_operator_realizer",
                        lambda *a, **k: SimpleNamespace(is_identity=False))
    st._CLOSED_LG_REALIZER_CACHE.clear()
    st._compiled_traced_lg_kernel.cache_clear()

    id_rots = np.stack([rot_id, -rot_id], axis=0)
    id_perm = np.stack([p_id, p_id], axis=0)
    local_id = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
    id_local = np.stack([local_id, local_id], axis=0)
    id_wraps = np.zeros((2, m, 3), dtype=np.int32)
    header_id = {
        "grid": (2, 1, 1),
        "q_irr_full_idx": np.array([0], dtype=np.int32),
        "n_q_irr": 1,
        "Kmax": 4,
        "representation": "scalar-trs-even-s",
        "qirr": {"n_sym_spatial": 1, "sym_perm": id_perm, "L_table": id_wraps},
        "operations": {"rotation": id_rots, "authorized_rows": np.array([0], dtype=np.int32)},
    }
    tables_id = {
        "policy": SimpleNamespace(trs_measured=True, kgrid=(2, 1, 1)),
        "packed_perm": id_perm,
        "wraps": id_wraps,
        "certificates": {
            "x": {"is_local": True, "local_perm": id_local},
            "y": {"is_local": True, "local_perm": id_local},
        },
    }
    meta_id = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=m))

    with pytest.raises(RuntimeError, match="GATE lg_project_ffi_unavailable"):
        st._build_tangential_lg_realizer(
            meta_id, header_id, (0, 1), mesh_xy=cpu_mesh_2x2, tables=tables_id,
            partner_is_untransposed=False, traced_tables=True,
        )

    with lg_ffi.xla_reference():
        r_ref = st._build_tangential_lg_realizer(
            meta_id, header_id, (0, 1), mesh_xy=cpu_mesh_2x2, tables=tables_id,
            partner_is_untransposed=False, traced_tables=True,
        )
        assert not r_ref.uses_ffi

    # (c) _tangential_w_synthesis hits require_lg_project BEFORE can_fuse_raw_partner.
    monkeypatch.setattr(
        st, "_tangential_q_wedge",
        lambda *_a, **_k: (None, (None, None), np.zeros(1, dtype=np.int32)),
    )
    with pytest.raises(RuntimeError, match="GATE lg_project_ffi_unavailable"):
        st._tangential_w_synthesis(
            io=None, meta=meta_id, header=header_id, frequencies=None,
            schedule={"parent_capacity": 1, "column_capacity": 4},
            mesh_xy=cpu_mesh_2x2, layout="local",
        )

    st._CLOSED_LG_REALIZER_CACHE.clear()
    st._compiled_traced_lg_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 3. MixedBasisPairConvolution refuses silent RuntimeError -> "xla"
# ---------------------------------------------------------------------------

def test_mixed_basis_pair_convolution_refuses_silent_runtime_error_fallback(cpu_mesh_2x2, monkeypatch):
    """backend=None propagates kconv_backend RuntimeError; explicit backend='xla' & xla_reference work."""
    from common import fft_helpers
    from ffi import fft as F
    from gw.mixed_basis_pair_convolution import (
        MixedBasisPairConvolution,
        PairOperand,
        SphereSet,
        SphereTransport,
    )

    all_g = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    kfr = np.stack(np.unravel_index(np.arange(8), (2, 2, 2)), axis=1) / 2.0

    def _sph(fr, cut):
        rows = [all_g[np.sum((all_g + k[None]) ** 2, axis=1) <= cut] for k in fr]
        wm = max(r.shape[0] for r in rows)
        w = wm + ((-wm) % int(cpu_mesh_2x2.size))
        g_ = np.zeros((len(rows), w, 3), dtype=np.int64)
        ng = np.array([r.shape[0] for r in rows], dtype=np.int64)
        for i, r in enumerate(rows):
            g_[i, :r.shape[0]] = r
        return SphereSet(g_, ng, fr)

    sa = _sph(kfr, 1.05)
    sc = _sph(kfr, 1.05)
    so = _sph(kfr[[0]], 1.05)
    opa = PairOperand(sa, SphereTransport.identity(sa, 1))
    opc = PairOperand(sc, SphereTransport.identity(sc, 1))

    def _boom(_mesh, *_a, **_k):
        raise RuntimeError("GATE kconv-target: missing liblorrax_ffi.so")

    monkeypatch.setattr(fft_helpers, "kconv_backend", _boom)

    with pytest.raises(RuntimeError, match="GATE kconv-target"):
        MixedBasisPairConvolution(
            cpu_mesh_2x2, kgrid=(2, 2, 2), fft_grid=(6, 6, 6),
            left=opa, right=opc, out=so, product="scalar", backend=None,
        )

    # Explicit backend="xla" remains functional even when kconv_backend fails.
    cx = MixedBasisPairConvolution(
        cpu_mesh_2x2, kgrid=(2, 2, 2), fft_grid=(6, 6, 6),
        left=opa, right=opc, out=so, product="scalar", backend="xla",
    )
    assert cx.backend == "xla"

    # Under ffi.fft.xla_reference(), real kconv_backend returns "xla" -> backend="xla".
    monkeypatch.setattr(fft_helpers, "kconv_backend", F.kconv_backend)
    with F.xla_reference():
        cref = MixedBasisPairConvolution(
            cpu_mesh_2x2, kgrid=(2, 2, 2), fft_grid=(6, 6, 6),
            left=opa, right=opc, out=so, product="scalar", backend=None,
        )
        assert cref.backend == "xla"


# ---------------------------------------------------------------------------
# 4. distrib_la._cholesky_face GATE cholesky_face_cusolvermp_unavailable
# ---------------------------------------------------------------------------

def test_cholesky_face_auto_refuses_silent_native2d_fallback_on_cuda(monkeypatch):
    """auto/distributed on 2D square CUDA mesh raises GATE when potrf/potrs unusable; native2d stays allowed."""
    from distrib_la import _cholesky_face as cf
    from distrib_la import loader

    m2_cuda = _fake_mesh(2, 2, "CUDA")
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(loader, "probe_target", lambda *_a, **_k: (False, "libcusolverMp missing"))

    for req in ("auto", "distributed"):
        with pytest.raises(
            RuntimeError,
            match=r"GATE cholesky_face_cusolvermp_unavailable.*libcusolverMp missing",
        ):
            cf.resolve_cholesky_face_backend(m2_cuda, req)

    # Explicit native2d remains untouched for tests/diagnostics.
    assert cf.resolve_cholesky_face_backend(m2_cuda, "native2d") == "native2d"

    # When both targets are usable -> cusolvermp.
    monkeypatch.setattr(loader, "probe_target", lambda *_a, **_k: (True, "ok"))
    assert cf.resolve_cholesky_face_backend(m2_cuda, "auto") == "cusolvermp"
    assert cf.resolve_cholesky_face_backend(m2_cuda, "distributed") == "cusolvermp"


# ---------------------------------------------------------------------------
# 5. route_g._route_g_stage0_step_kernel GATE route_g_stage0_fft_fallback
# ---------------------------------------------------------------------------

def test_route_g_stage0_step_kernel_gate_fft_fallback(cpu_mesh_2x2):
    """_route_g_stage0_step_kernel refuses use_psi_face=False on >= 32^3 without explicit opt-in."""
    from isdf.route_g import _route_g_stage0_step_kernel

    with pytest.raises(RuntimeError, match="GATE route_g_stage0_fft_fallback"):
        _route_g_stage0_step_kernel(
            cpu_mesh_2x2, (32, 32, 32), width=2, both=True, use_psi_face=False,
        )

    # Explicit diagnostic escape succeeds, and does not poison subsequent gated calls.
    fn_esc = _route_g_stage0_step_kernel(
        cpu_mesh_2x2, (32, 32, 32), width=2, both=True,
        use_psi_face=False, allow_stage0_fft_fallback=True,
    )
    assert callable(fn_esc)

    with pytest.raises(RuntimeError, match="GATE route_g_stage0_fft_fallback"):
        _route_g_stage0_step_kernel(
            cpu_mesh_2x2, (32, 32, 32), width=2, both=True, use_psi_face=False,
        )

    # Tiny < 32^3 grid remains allowed.
    fn_tiny = _route_g_stage0_step_kernel(
        cpu_mesh_2x2, (8, 8, 8), width=2, both=True, use_psi_face=False,
    )
    assert callable(fn_tiny)


# ---------------------------------------------------------------------------
# 6. mtxel_sweep GATE mtxel_sweep_unpruned_fft
# ---------------------------------------------------------------------------

def test_mtxel_sweep_gate_unpruned_fft_on_prod_grid(cpu_mesh_2x2, monkeypatch):
    """sweep_matrix_elements raises GATE mtxel_sweep_unpruned_fft when band op lacks SphereBoxPlan on >=32^3."""
    from common.collectives import device_put_process_local
    from common.mtxel_sweep import Operator, SweepGeometry, sweep_matrix_elements
    from common.sphere_fft import SphereBoxPlan
    from common.wfn_layout import band_sphere_spec

    geom_prod = SweepGeometry(
        mesh=cpu_mesh_2x2, fft_grid=(32, 32, 32), ngkmax=4, nb=4, ns=1, nk=1, cell_volume=100.0,
    )
    psi = device_put_process_local(
        np.ones((1, 4, 1, 4), dtype=np.complex128),
        NamedSharding(cpu_mesh_2x2, band_sphere_spec()),
    )
    gvecs = np.zeros((1, 4, 3), dtype=np.int32)
    gmask = np.ones((1, 4), dtype=np.float64)
    bidx = np.arange(4, dtype=np.int32).reshape(1, 4)
    kvecs = np.zeros((1, 3), dtype=np.float64)

    band_op = Operator(
        apply=lambda psi_n, gv, gm, bi, kv: psi_n,
        key=("unit_w36_4_band_op",),
    )
    diag_op = Operator(
        diag_g=lambda gv, gm, kv: jnp.ones_like(gm),
        key=("unit_w36_4_diag_op",),
    )

    monkeypatch.setattr(SphereBoxPlan, "from_box_index", classmethod(lambda cls, *a, **k: None))
    monkeypatch.setattr(SphereBoxPlan, "from_gvecs_3d", classmethod(lambda cls, *a, **k: None))

    with pytest.raises(RuntimeError, match="GATE mtxel_sweep_unpruned_fft"):
        sweep_matrix_elements(
            psi, geom=geom_prod, operator=band_op,
            gvecs=gvecs, gmask=gmask, box_index=bidx, kvecs=kvecs,
        )

    # Non-band (diagonal-in-G) operator does not transform and never triggers the gate.
    out_diag = sweep_matrix_elements(
        psi, geom=geom_prod, operator=diag_op,
        gvecs=gvecs, gmask=gmask, box_index=bidx, kvecs=kvecs,
    )
    assert out_diag.shape == (1, 4, 4)

    # Synthetic tiny grid (< 32^3) with band operator does not trigger the gate.
    geom_tiny = SweepGeometry(
        mesh=cpu_mesh_2x2, fft_grid=(8, 8, 8), ngkmax=4, nb=4, ns=1, nk=1, cell_volume=100.0,
    )
    out_tiny = sweep_matrix_elements(
        psi, geom=geom_tiny, operator=band_op,
        gvecs=gvecs, gmask=gmask, box_index=bidx, kvecs=kvecs,
    )
    assert out_tiny.shape == (1, 4, 4)


# ---------------------------------------------------------------------------
# 7. GATE re-raise + one-shot warning in isdf/core.py & distrib_la/plan.py
# ---------------------------------------------------------------------------

def test_isdf_core_and_distrib_la_plan_reraise_gate_and_warn_once(cpu_mesh_2x2, monkeypatch, caplog):
    """Both catch sites re-raise GATE errors and log a one-shot warning on genuine fallback."""
    import importlib
    import distrib_la
    from common import gpu_utils
    dla_plan = importlib.import_module("distrib_la.plan")
    from isdf import core as isdf_core
    from lxkit import gate as lx_gate

    # (a) isdf.core._charge_factor_room_plan
    monkeypatch.setattr(isdf_core, "_WARNED_CHARGE_FACTOR_PROBE_FALLBACK", set())
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _stage: 16 << 30)

    def _raise_gate(*_a, **_k):
        raise RuntimeError("GATE fatal_route_check: must propagate")

    monkeypatch.setattr(distrib_la, "decide_route", _raise_gate)
    with pytest.raises(RuntimeError, match="GATE fatal_route_check"):
        isdf_core._charge_factor_room_plan(cpu_mesh_2x2, (4, 16, 16), np.complex128)

    def _raise_benign(*_a, **_k):
        raise ValueError("probe metadata unavailable")

    monkeypatch.setattr(distrib_la, "decide_route", _raise_benign)
    with caplog.at_level(logging.WARNING, logger=isdf_core.log.name):
        _, _, prefer_1 = isdf_core._charge_factor_room_plan(cpu_mesh_2x2, (4, 16, 16), np.complex128)
        _, _, prefer_2 = isdf_core._charge_factor_room_plan(cpu_mesh_2x2, (4, 16, 16), np.complex128)
    assert prefer_1 is False and prefer_2 is False
    isdf_warns = [
        r for r in caplog.records
        if "ValueError" in r.getMessage() and "probe metadata unavailable" in r.getMessage()
    ]
    assert len(isdf_warns) == 1

    # (b) distrib_la.plan._measured_rounds (both prefer_speed & fallback sites)
    monkeypatch.setattr(lx_gate, "_ANNOUNCED", set())
    room = 1 << 20  # 1 MiB
    A_stub = np.zeros((4, 8, 8), dtype=np.complex128)
    monkeypatch.setattr(
        dla_plan, "decide_route",
        lambda *_a, **_k: SimpleNamespace(local_batch=False, workspace_bytes=0, rounds=2),
    )

    # Site 1 (prefer_speed=True, fits single matrix)
    monkeypatch.setattr(dla_plan, "_speed_prefers_distributed", lambda *_a, **_k: (True, 1.0, 2.0))
    monkeypatch.setattr(dla_plan, "analytic_op_bytes", lambda *_a, **_k: 1024)

    p_gate1 = SimpleNamespace(
        op="eigh", mesh=cpu_mesh_2x2, budget_bytes=room, requested_batched_route="auto",
        _library_plan=lambda: (_ for _ in ()).throw(RuntimeError("GATE dist_lib_site1: missing")),
    )
    with pytest.raises(RuntimeError, match="GATE dist_lib_site1"):
        dla_plan._measured_rounds(p_gate1, A_stub, ())

    p_warn1 = SimpleNamespace(
        op="eigh", mesh=cpu_mesh_2x2, budget_bytes=room, requested_batched_route="auto",
        _library_plan=lambda: (_ for _ in ()).throw(RuntimeError("transient site1 fallback")),
    )
    with caplog.at_level(logging.WARNING, logger=dla_plan._LOG.name):
        assert dla_plan._measured_rounds(p_warn1, A_stub, ()) == 2
        assert dla_plan._measured_rounds(p_warn1, A_stub, ()) == 2
    site1_warns = [
        r for r in caplog.records
        if "RuntimeError" in r.getMessage() and "transient site1 fallback" in r.getMessage()
    ]
    assert len(site1_warns) == 1

    # Site 2 (prefer_speed=False, exceeds room -> library fallback)
    monkeypatch.setattr(dla_plan, "_speed_prefers_distributed", lambda *_a, **_k: (False, 2.0, 1.0))
    monkeypatch.setattr(dla_plan, "analytic_op_bytes", lambda *_a, **_k: room * 4)

    p_gate2 = SimpleNamespace(
        op="eigh", mesh=cpu_mesh_2x2, budget_bytes=room, requested_batched_route="auto",
        _library_plan=lambda: (_ for _ in ()).throw(RuntimeError("GATE dist_lib_site2: missing")),
    )
    with pytest.raises(RuntimeError, match="GATE dist_lib_site2"):
        dla_plan._measured_rounds(p_gate2, A_stub, ())

    p_warn2 = SimpleNamespace(
        op="eigh", mesh=cpu_mesh_2x2, budget_bytes=room, requested_batched_route="auto",
        _library_plan=lambda: (_ for _ in ()).throw(ValueError("unsupported site2 grid")),
    )
    with caplog.at_level(logging.WARNING, logger=dla_plan._LOG.name):
        assert dla_plan._measured_rounds(p_warn2, A_stub, ()) is None
        assert dla_plan._measured_rounds(p_warn2, A_stub, ()) is None
    site2_warns = [
        r for r in caplog.records
        if "ValueError" in r.getMessage() and "unsupported site2 grid" in r.getMessage()
    ]
    assert len(site2_warns) == 1
