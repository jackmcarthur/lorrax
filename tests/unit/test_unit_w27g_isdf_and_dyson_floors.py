"""Wave 27G unit tests: ISDF 1-pass Tier-3, ZStore prestriping & g_tile cap,
multi-axis _lead_as_is_plan, w_isdf panel_cap fix, and CUDA eigh d_A_col pricing.

Run on 4-device CPU with reduction guard:
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" \
        LORRAX_REDUCTION_GUARD=raise .venv/bin/pytest -q \
        tests/unit/test_unit_w27g_isdf_and_dyson_floors.py
"""
from __future__ import annotations

import contextlib
import itertools
from dataclasses import replace
from types import SimpleNamespace

# Import runtime BEFORE numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft

    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not ok
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) == 4, f"Expected 4 CPU devices, got {len(devs)}"
    return Mesh(np.array(devs).reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------------------
# 1. Tier-3 host_passes n_r_passes == 1 (Z-before-B) & M==1 exact parity
# ---------------------------------------------------------------------------


def test_plan_zeta_route_g_80ry_selects_single_pass_and_disk_gtile_cap():
    """80 Ry 86k deck (psi=72.6 GB, B_host=37.8 GB, host_budget=103.3 GB):
    - Tier-2 rejected solely because psi + B_host > 0.85 * host_budget.
    - Tier-3 Z-before-B sets b_host_bytes=0, fits full psi_r_extra in 1 pass
      (n_r_passes == 1, 0 ZStore reads, 0 ZStore re-writes).
    - Disk-placed ZStore caps g_tile so mu_pad * g_tile * 16 / P <= 256 MiB
      (and actual n_batch * b * g_tile * 16 / P <= 256 MiB).
    """
    from gw.gflat_memory_model import _ZSTORE_DISK_READ_RETAIN_BYTES, plan_zeta_route_g

    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    meta_86k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=86912, n_rmu_padded=86912, fft_grid=(160, 160, 160),
    )
    # psi_bytes = 5 * 20032 * 1 * ceil(725000/16) * 16 = 72.62 GB
    # c_fac_bytes = 5 * 86912^2 * 16 / 16 = 37.77 GB
    # host_budget = 103.3 GB (0.85 * 103.3 = 87.8 GB < 72.62 + 37.77 = 110.4 GB)
    p = plan_zeta_route_g(
        meta=meta_86k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=725_000,
        psi_ngkmax=725_000,
        fit_nb=20032,
        fit_nb_left=1216,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 86912 / 16.0,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=103.3e9,
        backend="CUDA",
    )
    assert p.source == "host_passes"
    assert p.b_host_staged is True
    assert p.b_host_bytes == 0.0
    assert p.n_r_passes == 1
    assert p.r_pass_bands == 20032 - 1216
    assert p.psi_host_bytes <= 103.3e9
    # Peak host RAM during Z-before-B is max(psi_host + staging, c_fac_bytes).
    c_fac = 5.0 * (86912.0 ** 2)
    staging = min(float(1 << 30), 0.10 * 103.3e9)
    expected_eff_host = max(0.0, 103.3e9 - max(p.psi_host_bytes + staging, c_fac))
    assert p.host_budget_bytes == pytest.approx(expected_eff_host, rel=1e-12)

    # Disk ZStore g_tile cap: both mu_pad and n_batch * b read slabs stay <= 256 MiB/rank.
    assert p.placement == "disk"
    assert p.g_tile >= 1
    assert p.g_tile % 16 == 0
    assert 86912 * p.g_tile * 16 // 16 <= _ZSTORE_DISK_READ_RETAIN_BYTES
    assert (p.n_batch * p.b) * p.g_tile * 16 // 16 <= _ZSTORE_DISK_READ_RETAIN_BYTES

    # When host_budget is too small to hold psi(G) in 1 pass, planner still splits M >= 2.
    p_split = plan_zeta_route_g(
        meta=meta_86k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=725_000,
        psi_ngkmax=725_000,
        fit_nb=20032,
        fit_nb_left=1216,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 86912 / 16.0,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=51.2e9,
        backend="CUDA",
    )
    assert p_split.source == "host_passes"
    assert p_split.n_r_passes >= 2
    assert p_split.placement == "disk"
    assert (p_split.n_batch * p_split.b) * p_split.g_tile * 16 // 16 <= _ZSTORE_DISK_READ_RETAIN_BYTES

    # Symmetric equal_windows=True also selects n_r_passes == 1 when psi_bytes fits Z-before-B.
    p_sym1 = plan_zeta_route_g(
        meta=meta_86k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=725_000,
        psi_ngkmax=725_000,
        fit_nb=20032,
        fit_nb_left=20032,
        equal_windows=True,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 86912 / 16.0,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=103.3e9,
        backend="CUDA",
    )
    assert p_sym1.source == "host_passes"
    assert p_sym1.n_r_passes == 1
    assert p_sym1.r_pass_bands == 20032

    # Host-placed ZStore is NOT capped by the disk read-retain cap (same 73k deck
    # switches from disk-capped <= 256 MiB to uncapped host > 256 MiB when host RAM grows).
    meta_73k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=73216, n_rmu_padded=73216, fft_grid=(160, 160, 128),
    )
    f_73k = 2.0 * 16.0 * 5 * 20032 * 73216 / 16.0
    p_73k_host = plan_zeta_route_g(
        meta=meta_73k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=200_000,
        psi_ngkmax=200_000,
        fit_nb=20032,
        fit_nb_left=1216,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=f_73k,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=120.0e9,
        backend="CUDA",
    )
    p_73k_disk = plan_zeta_route_g(
        meta=meta_73k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=200_000,
        psi_ngkmax=200_000,
        fit_nb=20032,
        fit_nb_left=1216,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=f_73k,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=51.2e9,
        backend="CUDA",
    )
    assert p_73k_host.placement == "host"
    assert 73216 * p_73k_host.g_tile > _ZSTORE_DISK_READ_RETAIN_BYTES
    assert p_73k_disk.placement == "disk"
    assert (p_73k_disk.n_batch * p_73k_disk.b) * p_73k_disk.g_tile <= _ZSTORE_DISK_READ_RETAIN_BYTES
    assert p_73k_disk.g_tile < p_73k_host.g_tile


def test_plan_zeta_route_g_disk_gtile_preserves_p_divisibility_when_max_g_read_lt_p(monkeypatch):
    """Disk-ZStore g_tile cap MUST stay strictly divisible by P_ (and py) even when
    max_g_read < P_ (never falling back to g_step=1)."""
    from gw import gflat_memory_model as gmm

    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    meta_86k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=86912, n_rmu_padded=86912, fft_grid=(160, 160, 160),
    )
    # per_g_read >= 86912 * 16 / 16 = 86912 B -> 5 * 86912 forces 0 < max_g_read <= 5 < P_=16,
    # and 1024 forces max_g_read == 0 < P_=16.  Both MUST clamp to g_tile == P_ == 16.
    for retain_bytes in (5 * 86912, 1024):
        monkeypatch.setattr(gmm, "_ZSTORE_DISK_READ_RETAIN_BYTES", retain_bytes)
        p = gmm.plan_zeta_route_g(
            meta=meta_86k,
            mesh_xy=mesh16,
            n_q_selected=5,
            ngkmax=725_000,
            psi_ngkmax=725_000,
            fit_nb=20032,
            fit_nb_left=1216,
            n_col=2500,
            n_s=110,
            budget_gb=63.4,
            psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 86912 / 16.0,
            n_parent=5,
            orbit_width=4,
            factor_on_face=True,
            host_budget_bytes=103.3e9,
            backend="CUDA",
        )
        assert p.placement == "disk"
        assert p.g_tile == 16
        assert p.g_tile % 16 == 0
        assert p.g_tile % 4 == 0


def test_resolve_tier3_r_splits_allows_m1():
    from gw.isdf_fitting import _resolve_tier3_r_splits

    assert _resolve_tier3_r_splits(4, 12, 1, b_read_start=0, chunk_w=4) == [(4, 12)]
    assert _resolve_tier3_r_splits(4, 5, 1, b_read_start=0, chunk_w=4) == [(4, 5)]
    assert _resolve_tier3_r_splits(4, 5, 2, b_read_start=0, chunk_w=4) == [(4, 4), (4, 5)]
    assert _resolve_tier3_r_splits(4, 12, 2, b_read_start=0, chunk_w=4) == [(4, 8), (8, 12)]


def test_stream_parent_psi_and_zstores_m1_matches_m2_and_resident(tmp_path):
    """Tier-3 M==1 matches M==2 and Tier-1 resident to < 1e-13 on both
    asymmetric (host & disk ZStore) and symmetric windows with zero ZStore reads
    during M==1 write.
    """
    from common.collectives import device_put_process_local
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.isdf_fitting import (
        ZetaChannel,
        _fit_mubatch,
        stream_parent_psi_and_zstores,
    )
    from symmetry_maps import q_negation_index
    from tests.unit.test_unit_w24_route_g_streaming import (
        _build_periodic_route_g_fixture,
        _read_all_zstore_tiles,
    )

    mesh = _mesh2x2()
    q_neg = q_negation_index((2, 2, 1))

    # --- Asymmetric L != R ---
    fx = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=12, nb_l=4, with_sym=True, kgrid=(2, 2, 1), seed=27701
    )
    Q = int(fx.q_sel_ibz.shape[0])
    ngk = int(fx.wfn.ngkmax)
    plan_t1 = plan_zeta_route_g(
        meta=fx.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=12, fit_nb_left=4, n_col=16, n_s=4, budget_gb=4.0,
        n_parent=fx.wfn.nkpts, factor_on_face=True, host_budget_bytes=4e9,
        backend="CUDA", force_source="resident",
    )
    p_ref = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="device", k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    w_l = np.zeros(12, dtype=np.float64); w_l[:4] = 1.0
    w_r = np.ones(12, dtype=np.float64)
    dummy_L = device_put_process_local(
        np.zeros((Q, fx.meta.n_rmu_padded, fx.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    ch0 = ZetaChannel(0, dummy_L, None, "rank_truncate", False, str(tmp_path / "res.h5"))
    zetas_t1, _, _ = _fit_mubatch(
        wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_t1, parent_psi=p_ref._replace(faces=None),
        band_range_full=(0, 12), bispinor=False, bispinor_lift=None,
        k_unfold_plan=fx.k_unfold_plan, weight_l_face=w_l, weight_r_face=w_r,
        channels=[ch0], vertex_terms=(current_fit_terms(0, None),),
        distrib_la_batched_route="auto", n_rmu_solve=fx.meta.n_rmu,
        q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx.q_frac_ibz,
        sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
        mu_basis=fx.basis, gvec_components=fx.gvec_comp_ibz,
        scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
    )
    z_res = _read_all_zstore_tiles(zetas_t1[0].store)
    zetas_t1[0].close()

    base_t3 = plan_zeta_route_g(
        meta=fx.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=12, fit_nb_left=4, n_col=16, n_s=4, budget_gb=4.0,
        n_parent=fx.wfn.nkpts, factor_on_face=True, host_budget_bytes=4e9,
        backend="CUDA", force_source="host_passes",
    )
    plan_m2 = replace(base_t3, band_chunk=4, n_r_passes=2)
    plan_m1 = replace(base_t3, band_chunk=4, n_r_passes=1)

    m2_dir = tmp_path / "m2"
    m2_dir.mkdir()
    res_m2 = stream_parent_psi_and_zstores(
        wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_m2, k_unfold_plan=fx.k_unfold_plan,
        band_range_read=(0, 12), band_range_left=(0, 4), band_range_right=(0, 12),
        vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
        q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx.q_frac_ibz,
        sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
        gvec_components=fx.gvec_comp_ibz, scratch_dir=str(m2_dir),
        k_domain="ibz", zstore_placement="disk", print_fn=lambda *_a: None,
    )
    assert res_m2.n_passes == 2
    assert res_m2.zstores[0].bytes_read > 0  # M=2 pass 1 reads back & accumulates
    m2_bytes_written = res_m2.zstores[0].bytes_written
    res_m2.zstores[0]._read_layout = "face"
    z_m2 = _read_all_zstore_tiles(res_m2.zstores[0])
    res_m2.zstores[0].close()

    for placement in ("host", "disk"):
        sub = tmp_path / f"m1_{placement}"
        sub.mkdir()
        res_m1 = stream_parent_psi_and_zstores(
            wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
            plan=plan_m1, k_unfold_plan=fx.k_unfold_plan,
            band_range_read=(0, 12), band_range_left=(0, 4), band_range_right=(0, 12),
            vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
            q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=None, q_frac=fx.q_frac_ibz,
            sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
            gvec_components=fx.gvec_comp_ibz, scratch_dir=str(sub),
            k_domain="ibz", zstore_placement=placement, print_fn=lambda *_a: None,
        )
        assert res_m1.n_passes == 1
        # Zero ZStore reads & exactly 1x write (half of M=2's 2x write volume).
        assert res_m1.zstores[0].bytes_read == 0
        assert res_m1.zstores[0].bytes_written * 2 == m2_bytes_written
        res_m1.zstores[0]._read_layout = "face"
        z_m1 = _read_all_zstore_tiles(res_m1.zstores[0])
        res_m1.zstores[0].close()
        np.testing.assert_allclose(z_m1, z_res, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(z_m1, z_m2, rtol=1e-13, atol=1e-13)

    # --- Symmetric L == R with M == 1 ---
    fx_s = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=8, nb_l=8, with_sym=True, kgrid=(2, 2, 1), seed=27702
    )
    Qs = int(fx_s.q_sel_ibz.shape[0])
    ngks = int(fx_s.wfn.ngkmax)
    p_s1 = plan_zeta_route_g(
        meta=fx_s.meta, mesh_xy=mesh, n_q_selected=Qs, ngkmax=ngks, psi_ngkmax=ngks,
        fit_nb=8, fit_nb_left=8, equal_windows=True, n_col=16, n_s=4,
        budget_gb=4.0, n_parent=fx_s.wfn.nkpts, factor_on_face=True,
        host_budget_bytes=4e9, backend="CUDA", force_source="resident",
    )
    ps_ref = load_parent_psi_G(
        wfn=fx_s.wfn, mesh_xy=mesh, meta=fx_s.meta, band_range=(0, 8), band_chunk=4,
        centroid_indices=fx_s.cidx, placement="device", k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    w_s = np.ones(8, dtype=np.float64)
    dummy_Ls = device_put_process_local(
        np.zeros((Qs, fx_s.meta.n_rmu_padded, fx_s.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    chs = ZetaChannel(0, dummy_Ls, None, "rank_truncate", False, str(tmp_path / "sym_res.h5"))
    zs_t1, _, _ = _fit_mubatch(
        wfn=fx_s.wfn, meta=fx_s.meta, centroid_indices=fx_s.cidx, mesh_xy=mesh,
        plan=p_s1, parent_psi=ps_ref._replace(faces=None),
        band_range_full=(0, 8), bispinor=False, bispinor_lift=None,
        k_unfold_plan=fx_s.k_unfold_plan, weight_l_face=w_s, weight_r_face=w_s,
        channels=[chs], vertex_terms=(current_fit_terms(0, None),),
        distrib_la_batched_route="auto", n_rmu_solve=fx_s.meta.n_rmu,
        q_irr_full_idx=fx_s.q_sel_ibz, q_neg_idx=None, q_frac=fx_s.q_frac_ibz,
        sphere_idx=fx_s.sphere_idx_ibz, ngk_per_q=fx_s.ngk_per_q_ibz,
        mu_basis=fx_s.basis, gvec_components=fx_s.gvec_comp_ibz,
        scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
    )
    z_sym_ref = _read_all_zstore_tiles(zs_t1[0].store)
    zs_t1[0].close()

    p_sym_m1 = replace(
        plan_zeta_route_g(
            meta=fx_s.meta, mesh_xy=mesh, n_q_selected=Qs, ngkmax=ngks, psi_ngkmax=ngks,
            fit_nb=8, fit_nb_left=8, equal_windows=True, n_col=16, n_s=4,
            budget_gb=4.0, n_parent=fx_s.wfn.nkpts, factor_on_face=True,
            host_budget_bytes=4e9, backend="CUDA", force_source="host_passes",
        ),
        band_chunk=4,
        n_r_passes=1,
    )
    sub_s = tmp_path / "sym_m1"
    sub_s.mkdir()
    res_s1 = stream_parent_psi_and_zstores(
        wfn=fx_s.wfn, meta=fx_s.meta, centroid_indices=fx_s.cidx, mesh_xy=mesh,
        plan=p_sym_m1, k_unfold_plan=fx_s.k_unfold_plan,
        band_range_read=(0, 8), band_range_left=(0, 8), band_range_right=(0, 8),
        vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
        q_irr_full_idx=fx_s.q_sel_ibz, q_neg_idx=None, q_frac=fx_s.q_frac_ibz,
        sphere_idx=fx_s.sphere_idx_ibz, ngk_per_q=fx_s.ngk_per_q_ibz,
        gvec_components=fx_s.gvec_comp_ibz, scratch_dir=str(sub_s),
        k_domain="ibz", zstore_placement="disk", print_fn=lambda *_a: None,
    )
    assert res_s1.n_passes == 1
    assert res_s1.zstores[0].bytes_read == 0
    res_s1.zstores[0]._read_layout = "face"
    z_sym_m1 = _read_all_zstore_tiles(res_s1.zstores[0])
    res_s1.zstores[0].close()
    np.testing.assert_allclose(z_sym_m1, z_sym_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. ZStore passes exact expected_bytes to SlabIO(mode='w')
# ---------------------------------------------------------------------------


def test_zstore_disk_passes_exact_expected_bytes_to_slab_io(tmp_path, monkeypatch):
    from file_io import _slab_io_ffi as sff
    from file_io import slab_io as slab_io_mod
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    recorded = []
    real_slab_io = slab_io_mod.SlabIO

    def spy_slab_io(path, *, mode, mesh=None, expected_bytes=None):
        recorded.append((path, mode, expected_bytes))
        return real_slab_io(path, mode=mode, mesh=mesh, expected_bytes=expected_bytes)

    monkeypatch.setattr(slab_io_mod, "SlabIO", spy_slab_io)

    Q, mu_pad, ngkmax, b, g_tile = 5, 24, 30, 8, 12
    q_axis = padded_axis(Q, 4, name="q")
    g_axis = padded_axis(ngkmax, g_tile, name="g")
    scratch = tmp_path / "zstore_expected.h5"

    st = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="disk", disk_backend="phdf5", scratch_path=str(scratch),
    )
    try:
        want_bytes = st.n_Gt * st.Q * st.n_batch * st.b * st.g_tile * 16
        assert len(recorded) == 1
        assert recorded[0] == (str(scratch), "w", want_bytes)
        assert st._io.expected_bytes == want_bytes
    finally:
        st.close()

    # Verify size_aware_stripe_policy awards 64 OSTs x 4 MiB for 80 Ry ZStore (~5.0 TB).
    zstore_80ry_bytes = 237 * 5 * 87232 * 3072 * 16
    s_count, s_unit = sff.size_aware_stripe_policy(16, expected_bytes=zstore_80ry_bytes)
    assert s_count == 64
    assert s_unit == 4 << 20


# ---------------------------------------------------------------------------
# 3. Multi-axis _lead_as_is_plan packing & bit-exact roundtrip (incl. ragged)
# ---------------------------------------------------------------------------


def test_multi_axis_lead_as_is_plan_packing_and_roundtrip():
    from common.collectives import device_put_process_local, gather_to_host
    from file_io import _slab_io_ffi as sff

    # Preserve _file_order_plan.__defaults__ invariant!
    assert sff._file_order_plan.__defaults__ == (
        sff._FILE_ORDER_PIECE_BYTES,
        sff._FILE_ORDER_MIN_RUN,
    )

    # Exact 80 Ry ZStore shape (140, 5, 1776, 5184) on P=16 with spec P(None, None, ('x','y'), None):
    # per_single = (1776/16) * 5184 * 16 = 8.78 MiB ->
    #   read (256 MiB cap): steps=(5, 5) => 28 calls x 219.5 MiB (5x reduction from 140 x 43.9 MiB!)
    #   write (64 MiB cap): steps=(1, 5) => 140 calls x 43.9 MiB (<= 64 MiB retained staging!)
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16, axis_names=("x", "y"))
    z_shape = (140, 5, 1776, 5184)
    z_ds = (140, 5, 86912, 5184)
    z_spec = P(None, None, ("x", "y"), None)

    r_plan = sff._file_order_read_plan(z_shape, z_shape, z_spec, 16, mesh16, z_ds)
    w_plan = sff._write_route(z_shape, z_shape, z_spec, 16, mesh16, z_ds)
    assert r_plan == ("lead_as_is", 2, (5, 5))
    assert w_plan == ("lead_as_is", 2, (1, 5))

    # 3 leading axes (10, 4, 3, 16, 4): packs innermost axes until budget fills.
    src3 = (None, None, None, ("x", "y"), None)
    # per_single = (16/4) * 4 * 16 = 256 B; budget = 256 * 24 = 6144 -> steps = (2, 4, 3)
    p3 = sff._lead_as_is_plan(
        (10, 4, 3, 16, 4), (10, 4, 3, 16, 4), src3, 16, 4, ("x", "y"), budget=6144
    )
    assert p3 == ("lead_as_is", 3, (2, 4, 3))

    # Partial inner cut stops packing coarser axes.
    p3_partial = sff._lead_as_is_plan(
        (10, 4, 3, 16, 4), (10, 4, 3, 16, 4), src3, 16, 4, ("x", "y"), budget=256 * 7
    )
    assert p3_partial == ("lead_as_is", 3, (1, 2, 3))

    # Bit-exact 2x2 CPU roundtrip across non-ragged, ragged, offset, and 3-axis leading cases.
    mesh = _mesh2x2()
    rng = np.random.default_rng(27703)
    cases = [
        ("4d_nonragged_tail_clamp", (10, 5, 16, 8), (10, 5, 16, 8), (0, 0, 0, 0),
         P(None, None, ("x", "y"), None), ("lead_as_is", 2, (3, 5))),
        ("4d_all_dims_ragged_offset", (10, 6, 16, 8), (9, 5, 13, 7), (2, 1, 4, 1),
         P(None, None, ("x", "y"), None), ("lead_as_is", 2, (4, 5))),
        ("5d_3_leading_ragged", (7, 5, 3, 12, 6), (7, 4, 3, 11, 5), (0, 0, 0, 0, 0),
         P(None, None, None, ("x", "y"), None), ("lead_as_is", 3, (1, 2, 3))),
        ("3d_legacy_scalar_lead", (5, 16, 10), (5, 13, 9), (0, 0, 0),
         P(None, ("x", "y"), None), ("lead_as_is", 1, 2)),
    ]
    for label, shape, vshape, off, spec, plan in cases:
        j_axis = plan[1]
        steps = sff._lead_as_is_steps(j_axis, vshape, plan[2])
        ref = np.zeros(shape, dtype=np.complex128)
        v_sl = tuple(slice(0, v) for v in vshape)
        ref[v_sl] = _rand_c128(rng, vshape)
        poison = ref.copy()
        mask = np.ones(shape, dtype=bool)
        mask[v_sl] = False
        poison[mask] = -999.0 + 444.0j

        A_dev = device_put_process_local(poison, NamedSharding(mesh, spec))
        ds_shape = tuple(o + v + 2 for o, v in zip(off, vshape))
        disk = np.zeros(ds_shape, dtype=np.complex128)
        n_pieces = 0
        for piece, p_off, p_valid in sff._lead_as_is_pieces(A_dev, off, vshape, plan, mesh):
            n_pieces += 1
            p_h = np.asarray(gather_to_host(piece))
            dst_sl = tuple(slice(o, o + v) for o, v in zip(p_off, p_valid))
            src_sl = tuple(slice(0, v) for v in p_valid)
            disk[dst_sl] = p_h[src_sl]

        expected_pieces = int(np.prod([-(-vshape[a] // steps[a]) for a in range(j_axis)]))
        assert n_pieces == expected_pieces, f"{label}: piece count mismatch"
        disk_sl = tuple(slice(o, o + v) for o, v in zip(off, vshape))
        np.testing.assert_array_equal(disk[disk_sl], ref[v_sl], err_msg=f"write mismatch: {label}")

        # Inverse read + _lead_as_is_insert roundtrip
        sched = sff._piece_schedule(j_axis, vshape, steps, shape[j_axis], clamp_k=False)
        ins = sff._lead_as_is_insert(mesh, shape, jnp.complex128, j_axis, spec, sched)
        dst = device_put_process_local(np.zeros(shape, dtype=np.complex128), NamedSharding(mesh, spec))
        counter = sff._piece_counter(mesh)
        piece_shape = steps + shape[j_axis:]
        for idx in itertools.product(*(range(0, vshape[a], steps[a]) for a in range(j_axis))):
            idx_eff = tuple(min(i, vshape[a] - steps[a]) for a, i in enumerate(idx))
            p_off = tuple(off[a] + idx_eff[a] for a in range(j_axis)) + off[j_axis:]
            p_valid = steps + vshape[j_axis:]
            p_buf = np.zeros(piece_shape, dtype=np.complex128)
            p_dst = tuple(slice(0, v) for v in p_valid)
            p_src = tuple(slice(o, o + v) for o, v in zip(p_off, p_valid))
            p_buf[p_dst] = disk[p_src]
            dst, counter = ins(dst, device_put_process_local(p_buf, NamedSharding(mesh, spec)), counter)
        np.testing.assert_array_equal(
            np.asarray(gather_to_host(dst)), ref, err_msg=f"read mismatch: {label}"
        )


# ---------------------------------------------------------------------------
# 4. w_isdf.py panel_cap fix (<= 256 MiB, NOT tile_bytes)
# ---------------------------------------------------------------------------


def test_w_isdf_panel_cap_capped_at_256mib_and_dyson_exact(monkeypatch):
    import distrib_la
    from common.collectives import device_put_process_local, gather_to_host
    from gw import w_isdf

    mesh = _mesh2x2()

    # 4a. Trace _prepare_ab and _ab_1q_donate on a large matrix where tile_bytes = 400 MB > 256 MiB
    #     (zero allocation via jax.eval_shape) and assert panel_bytes == 256 MiB (NEVER tile_bytes!).
    captured_large: list[int] = []
    real_panel_matmul = distrib_la.panel_matmul
    real_plan = distrib_la.plan

    def spy_panel_matmul_noop(a, b, *, mesh, panel_bytes, **kw):
        captured_large.append(int(panel_bytes))
        return a

    def plan_native2d_for_cpu(op, mesh_xy, *, backend="auto", **kw):
        eff = "native2d" if backend == "distributed" else backend
        return real_plan(op, mesh_xy, backend=eff, **kw)

    monkeypatch.setattr(distrib_la, "panel_matmul", spy_panel_matmul_noop)
    monkeypatch.setattr(distrib_la, "plan", plan_native2d_for_cpu)
    w_isdf._w_solve_cache.clear()
    try:
        n_big = 10_000  # px=py=2 => tile_bytes = 16 * 5000 * 5000 = 400_000_000 B (> 256 MiB)
        solve_big = w_isdf._get_w_solve_fn(
            mesh, nq=2, n_rmu=n_big, n_rmu_logical=n_big, mode="distributed",
        )
        cells = {
            name: cell.cell_contents
            for name, cell in zip(solve_big.__code__.co_freevars, solve_big.__closure__ or ())
        }
        nat = NamedSharding(mesh, P(None, "x", "y"))
        rep = NamedSharding(mesh, P())
        V2 = jax.ShapeDtypeStruct((2, n_big, n_big), jnp.complex128, sharding=nat)
        V1 = jax.ShapeDtypeStruct((1, n_big, n_big), jnp.complex128, sharding=nat)
        pref_s = jax.ShapeDtypeStruct((), jnp.float64, sharding=rep)

        jax.eval_shape(cells["_prepare_ab"], V2, V2, pref_s)
        jax.eval_shape(cells["_ab_1q_donate"], V1, V1, pref_s)
        assert len(captured_large) == 2
        assert all(pb == (256 << 20) for pb in captured_large), f"Got panel_bytes={captured_large}"
        assert all(pb < 16 * (n_big // 2) ** 2 for pb in captured_large)
    finally:
        w_isdf._w_solve_cache.clear()
        monkeypatch.setattr(distrib_la, "panel_matmul", real_panel_matmul)
        monkeypatch.setattr(distrib_la, "plan", real_plan)

    # 4b. Live 2x2 numerical Dyson parity with real panel_matmul & panel_cap <= 256 MiB.
    captured_small: list[int] = []

    def spy_panel_matmul_real(a, b, *, mesh, panel_bytes, **kw):
        captured_small.append(int(panel_bytes))
        return real_panel_matmul(a, b, mesh=mesh, panel_bytes=panel_bytes, **kw)

    monkeypatch.setattr(distrib_la, "panel_matmul", spy_panel_matmul_real)
    monkeypatch.setattr(distrib_la, "plan", plan_native2d_for_cpu)
    w_isdf._w_solve_cache.clear()
    try:
        rng = np.random.default_rng(27704)
        nq, n = 2, 8
        V_np = _rand_c128(rng, (nq, n, n)) * 0.1
        V_np = 0.5 * (V_np + V_np.conj().transpose(0, 2, 1))
        chi_np = _rand_c128(rng, (nq, n, n)) * 0.1
        chi_np = 0.5 * (chi_np + chi_np.conj().transpose(0, 2, 1))
        pref = 2.0
        nat = NamedSharding(mesh, P(None, "x", "y"))
        V_dev = device_put_process_local(V_np, nat)
        chi_dev = device_put_process_local(chi_np, nat)
        solve_fn = w_isdf._get_w_solve_fn(
            mesh, nq=nq, n_rmu=n, n_rmu_logical=n, mode="distributed",
        )
        W_got = np.asarray(gather_to_host(solve_fn(V_dev, chi_dev, jnp.float64(pref))))
        eye = np.eye(n, dtype=np.complex128)[None, :, :]
        W_ref = np.linalg.solve(eye - pref * (V_np @ chi_np), V_np)
        np.testing.assert_allclose(W_got, W_ref, rtol=1e-12, atol=1e-12)
        assert captured_small and all(1 <= pb <= (256 << 20) for pb in captured_small)
    finally:
        w_isdf._w_solve_cache.clear()
        monkeypatch.setattr(distrib_la, "plan", real_plan)


# ---------------------------------------------------------------------------
# 5. Honest CUDA cusolverMp distributed eigh +1*M d_A_col workspace pricing
# ---------------------------------------------------------------------------


def test_cusolvermp_distributed_eigh_workspace_includes_d_a_col_tile(monkeypatch):
    from distrib_la import _cusolvermp, workspace
    from distrib_la.plan import Plan

    mesh4 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    monkeypatch.setattr(workspace, "mesh_platform", lambda _mesh: "CUDA")
    monkeypatch.setattr(_cusolvermp, "get_or_init_context", lambda _mesh: 42)
    vendor_ws = 123_456_789
    monkeypatch.setattr(
        workspace, "_vendor_query",
        lambda ctx, op, sizes, dt: (vendor_ws if ctx else 999_000, 1024),
    )

    n = 86912
    px = py = 4
    side, _blk = _cusolvermp.solve_layout(n, px)
    expected_d_a_col_c128 = (side // px) * (side // py) * 16
    expected_d_a_col_f64 = (side // px) * (side // py) * 8
    assert expected_d_a_col_c128 >= 7_550_000_000  # >= 7.55 GB/rank at 80 Ry 86k

    # Distributed cusolverMp Plan (both rank-2 and rank-3 batched shapes) includes d_A_col.
    mp_plan = Plan(
        op="eigh", mesh=mesh4, requested="distributed", backend="cusolvermp",
        in_sharding=None, batch_in_sharding=None,
        n=n, requested_batched_route="auto",
    )
    for shape in ((n, n), (5, n, n)):
        det_c = workspace._workspace_details(mp_plan, "eigh", (shape,), np.complex128)
        assert det_c["native_device_bytes"] == vendor_ws
        assert det_c["dynamic_xla_scratch_bytes"] == expected_d_a_col_c128
        assert det_c["device_bytes"] == vendor_ws + expected_d_a_col_c128
        assert workspace.workspace_bytes_per_rank(mp_plan, "eigh", (shape,), np.complex128) == (
            vendor_ws + expected_d_a_col_c128
        )

        det_r = workspace._workspace_details(mp_plan, "eigh", (shape,), np.float64)
        assert det_r["dynamic_xla_scratch_bytes"] == expected_d_a_col_f64
        assert det_r["device_bytes"] == vendor_ws + expected_d_a_col_f64

    # Local cusolverDn / one_device / ROUTE_BATCH_RESHARD does NOT add d_A_col.
    local_plan = Plan(
        op="eigh", mesh=mesh4, requested="distributed", backend="one_device",
        in_sharding=None, batch_in_sharding=None,
        n=n, requested_batched_route="auto",
    )
    det_loc = workspace._workspace_details(local_plan, "eigh", ((n, n),), np.complex128)
    assert det_loc["local"] is True
    assert det_loc["dynamic_xla_scratch_bytes"] == 0
    assert det_loc["device_bytes"] == 999_000


def test_cct_parent_program_records_requested_width_distinct_from_realized_orbit_width():
    """Regression: when requested width < max symmetry orbit width, meta preserves requested_width."""
    import jax.numpy as jnp
    from distrib_la import gemm_plan
    from isdf.core import _c_q_parent_program, _cct_plan_host_tables

    mesh = _mesh2x2()

    class _OrbitExceedsCapPlan:
        def __init__(self):
            self.mesh_xy = mesh
            self.n_full = 1
            self.spin_action_full = np.ones((1, 1, 1), dtype=np.complex128)
            self.L_table = np.zeros((1, 1), dtype=np.int32)
            self.centroid_local_perm = np.arange(8, dtype=np.int32).reshape(1, 8)
            self.irr_idx = np.zeros((1,), dtype=np.int32)
            self.sym_idx = np.zeros((1,), dtype=np.int32)
            self.k_parent_frac = np.zeros((1, 3), dtype=np.float64)
            self.n_sym_spatial = 1
            self.fft_grid = (2, 2, 1)

        def cct_column_tiles(self, w: int):
            # Request w <= 2 yields 2 tiles of realized width 4; request w >= 4 collapses to 1 tile of width 4.
            if int(w) <= 2:
                tiles = np.zeros((2, 2, 4), dtype=np.int32)
                perms = np.zeros((2, 1, 2, 4), dtype=np.int32)
                wraps = np.zeros((2, 1, 2, 4, 3), dtype=np.int32)
                return tiles, perms, wraps
            tiles = np.zeros((1, 2, 4), dtype=np.int32)
            perms = np.zeros((1, 1, 2, 4), dtype=np.int32)
            wraps = np.zeros((1, 1, 2, 4, 3), dtype=np.int32)
            return tiles, perms, wraps

        def cct_column_shape(self, w: int):
            t, _, _ = self.cct_column_tiles(w)
            return int(t.shape[0]), int(t.shape[2])

    plan = _OrbitExceedsCapPlan()
    gemm = gemm_plan(mesh, m=8, n=8, k=4, nq=1, dtype=jnp.complex128, layout="face", warmup=False)
    for stream_tile, init_zero in ((True, False), (False, True), (False, False)):
        _, _, meta = _c_q_parent_program(
            plan, (1, 1, 1), gemm, (1, 1, 8, 4), jnp.complex128, 1, False, 2,
            init_zero=init_zero, traced_tables=True, stream_tile=stream_tile,
        )
        assert meta["tiles"] == 2
        assert meta["width"] == 4
        assert meta["requested_width"] == 2
        mu_req = _cct_plan_host_tables(plan, meta["requested_width"], 1)[0]
        mu_bad = _cct_plan_host_tables(plan, meta["width"], 1)[0]
        assert mu_req.shape[0] == meta["tiles"] == 2
        assert mu_bad.shape[0] == 1  # old buggy path passed meta["width"] and broke indexing!
