"""Wave 36 regression tests for Tier-3 zero-FFT Stage-0 face reuse & memory_plan room=0 silence.

Guards against the 19x Tier-3 Stage-0 regression observed live on Perlmutter
MoS2 8x8 80 Ry (60,000 off-grid refined centroids) where ``_Tier3ChannelRunner``
left ``use_psi_face=False`` and forced ``_eval_xb_via_sphere_fft`` to execute
O(nb * n_batch) oversampled 3D ES-NUFFTs despite ``load_parent_psi_G`` already
holding live centroid faces in ``PSI_NMU_ACC_SPEC`` (``accs_y``).
"""
from __future__ import annotations

import os

os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false",
)

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(f"needs 4 devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def test_gather_xb_acc_yx_matches_nmu_across_offsets_and_spinors():
    """``_gather_xb_chunk_from_face(face_layout='acc_yx')`` matches ``'nmu'`` to < 1e-14."""
    from isdf.route_g import _gather_xb_chunk_from_face

    mesh = _mesh2x2()
    rng = np.random.default_rng(3601)
    n_src, nb_face, ns_face, mu_pad = 3, 12, 4, 16
    b_dim, width, n_pc = 8, 4, 2
    full_face = (
        rng.standard_normal((n_src, nb_face, ns_face, mu_pad))
        + 1j * rng.standard_normal((n_src, nb_face, ns_face, mu_pad))
    ).astype(np.complex128)

    nmu_sh = NamedSharding(mesh, P(None, "x", None, "y"))
    acc_sh = NamedSharding(mesh, P(None, None, None, ("y", "x")))
    rep_sh = NamedSharding(mesh, P())

    face_nmu = jax.make_array_from_callback(full_face.shape, nmu_sh, lambda idx: full_face[idx])
    face_acc = jax.make_array_from_callback(full_face.shape, acc_sh, lambda idx: full_face[idx])

    slots_np = np.array([15, 0, 7, -1, 11, 4, -1, 3], dtype=np.int32)
    live_np = (slots_np >= 0).astype(np.float64)
    slots_d = jax.device_put(slots_np, rep_sh)
    live_d = jax.device_put(live_np, rep_sh)

    for ns_out, z_small in ((4, False), (4, True), (2, False)):
        for p0_val, b0_val, fb0_val in ((0, 0, 0), (1, 2, 4), (0, 2, 8)):
            @partial(
                shard_map,
                mesh=mesh,
                in_specs=(P(None, "x", None, "y"), P(), P(), P(), P(), P()),
                out_specs=P(),
                check_vma=False,
            )
            def _run_nmu(f, sl, lv, p0, b0, fb0):
                return _gather_xb_chunk_from_face(
                    f, sl, lv, p0, b0, width,
                    n_pc=n_pc, ns=ns_out, px=2, py=2,
                    zero_small_spinors=z_small, band_offset=fb0,
                    face_layout="nmu",
                )

            @partial(
                shard_map,
                mesh=mesh,
                in_specs=(P(None, None, None, ("y", "x")), P(), P(), P(), P(), P()),
                out_specs=P(),
                check_vma=False,
            )
            def _run_acc(f, sl, lv, p0, b0, fb0):
                return _gather_xb_chunk_from_face(
                    f, sl, lv, p0, b0, width,
                    n_pc=n_pc, ns=ns_out, px=2, py=2,
                    zero_small_spinors=z_small, band_offset=fb0,
                    face_layout="acc_yx",
                )

            p0_d = jax.device_put(np.int32(p0_val), rep_sh)
            b0_d = jax.device_put(np.int32(b0_val), rep_sh)
            fb0_d = jax.device_put(np.int32(fb0_val), rep_sh)
            out_nmu = np.asarray(_run_nmu(face_nmu, slots_d, live_d, p0_d, b0_d, fb0_d))
            out_acc = np.asarray(_run_acc(face_acc, slots_d, live_d, p0_d, b0_d, fb0_d))
            np.testing.assert_allclose(out_acc, out_nmu, rtol=1e-14, atol=1e-14)
            # Also verify exact direct NumPy slice ground truth (including out-of-range b_glob guard).
            exp = np.zeros((n_pc, width, ns_out, b_dim), dtype=np.complex128)
            for bi in range(width):
                bg = b0_val + fb0_val + bi
                if 0 <= bg < nb_face:
                    for mi in range(b_dim):
                        if slots_np[mi] >= 0:
                            exp[:, bi, :, mi] = full_face[p0_val:p0_val + n_pc, bg, :ns_out, slots_np[mi]]
            if z_small and ns_out == 4:
                exp[:, :, 2:, :] = 0.0
            np.testing.assert_allclose(out_acc, exp, rtol=1e-14, atol=1e-14)


def test_tier3_stream_never_calls_stage0_sphere_fft_and_matches_tier1_offgrid(tmp_path, monkeypatch):
    """Tier-3 asymmetric & symmetric (host_passes & device_passes) reuse live faces with 0 Stage-0 FFTs.

    Tests BOTH on-grid and off-grid refined centroids (``lattice = 2 * fft_grid``),
    poisoning ``route_g._eval_xb_via_sphere_fft`` so any regression back to Stage-0
    3D FFT / ES-NUFFT recomputation fails immediately.
    """
    from common.centroid_basis import PackedCentroidBasis
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.isdf_fitting import _fit_mubatch, ZetaChannel, stream_parent_psi_and_zstores
    from ffi import fft as ffi_fft
    from isdf import route_g
    from symmetry_maps import q_negation_index
    from tests.unit.test_unit_w24_route_g_streaming import (
        _build_periodic_route_g_fixture,
        _read_all_zstore_tiles,
    )

    mesh = _mesh2x2()
    fx = _build_periodic_route_g_fixture(mesh, ns=1, nb_tot=12, nb_l=4, with_sym=True, seed=3602)

    # Upgrade centroids to a symmetry-closed refined off-grid lattice (2x fft_grid, fractional shifts)
    # matching the MoS2 8x8 60k Coulomb-refined centroid regime where Stage-0 NUFFT exploded 19x.
    fine_lat = tuple(2 * v for v in fx.meta.fft_grid)
    lat_arr = np.asarray(fine_lat, dtype=np.int64)
    sym_mats = np.asarray(fx.sym.sym_mats_k, dtype=np.int64)
    cent_set = set()
    for pt in (2 * fx.cidx + np.array([1, 0, 1], dtype=np.int32)):
        for s in range(int(sym_mats.shape[0])):
            img = (sym_mats[s] @ pt.astype(np.int64)) % lat_arr
            cent_set.add(tuple(int(v) for v in img))
    cidx_off = np.asarray(sorted(cent_set), dtype=np.int32)
    basis_off = PackedCentroidBasis.build(cidx_off, fx.sym, fine_lat, mesh)
    k_plan_off = build_centroid_k_unfold_plan(
        fx.sym, cidx_off, fine_lat, mesh, nspinor=1,
        parent_k_frac=fx.k_ibz, layout=basis_off.layout,
    )
    meta_off = SimpleNamespace(
        **{**fx.meta.__dict__, "mu_basis": basis_off, "n_rmu": int(cidx_off.shape[0]), "n_rmu_padded": int(basis_off.n_packed)}
    )

    q_neg = q_negation_index(meta_off.kgrid)
    ngk = int(fx.wfn.ngkmax)
    p_ref = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=meta_off, band_range=(0, 12), band_chunk=4,
        centroid_indices=cidx_off, placement="device", k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    psi_nmu_ref = p_ref.faces[0]

    # Poison _eval_xb_via_sphere_fft: EVERY Tier-1/Tier-3 execution below MUST use face gather!
    def _boom(*_a, **_kw):
        raise AssertionError("Tier-3 Stage-0 MUST reuse live face accumulators, never _eval_xb_via_sphere_fft!")

    monkeypatch.setattr(route_g, "_eval_xb_via_sphere_fft", _boom)

    with ffi_fft.xla_reference():
        # Reference Tier-1 asymmetric (L=[0,4), R=[0,12)) and symmetric (L=R=[0,8)).
        plan_t1 = plan_zeta_route_g(
            meta=meta_off, mesh_xy=mesh, n_q_selected=int(fx.q_sel_ibz.shape[0]),
            ngkmax=ngk, psi_ngkmax=ngk, fit_nb=12, fit_nb_left=4, n_col=16, n_s=4,
            budget_gb=4.0, n_parent=fx.wfn.nkpts, factor_on_face=True,
            host_budget_bytes=4e9, backend="cpu", force_source="resident",
        )
        ch0 = ZetaChannel(0, None, None, "cholesky", False, "")

        wl_asym = np.array([1.0] * 4 + [0.0] * 8, dtype=np.float64)
        wr_asym = np.ones(12, dtype=np.float64)
        psi_g_copy = jax.device_put(np.asarray(p_ref.psi_G), p_ref.psi_G.sharding)
        z_asym_map, _, _ = _fit_mubatch(
            wfn=fx.wfn, meta=meta_off, centroid_indices=cidx_off, mesh_xy=mesh,
            plan=plan_t1, parent_psi=p_ref._replace(psi_G=psi_g_copy, faces=None),
            band_range_full=(0, 12), bispinor=False, bispinor_lift=None,
            k_unfold_plan=k_plan_off, weight_l_face=wl_asym, weight_r_face=wr_asym,
            channels=[ch0], vertex_terms=(current_fit_terms(0, None),),
            distrib_la_batched_route="auto", n_rmu_solve=meta_off.n_rmu,
            q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx.q_frac_ibz,
            sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
            mu_basis=basis_off, gvec_components=fx.gvec_comp_ibz,
            scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
            psi_nmu_parent=psi_nmu_ref,
        )
        z_ref_asym = _read_all_zstore_tiles(z_asym_map[0].store)
        z_asym_map[0].close()

        wl_sym = np.array([1.0] * 8 + [0.0] * 4, dtype=np.float64)
        z_sym_map, _, _ = _fit_mubatch(
            wfn=fx.wfn, meta=meta_off, centroid_indices=cidx_off, mesh_xy=mesh,
            plan=plan_t1, parent_psi=p_ref._replace(faces=None),
            band_range_full=(0, 12), bispinor=False, bispinor_lift=None,
            k_unfold_plan=k_plan_off, weight_l_face=wl_sym, weight_r_face=wl_sym,
            channels=[ch0], vertex_terms=(current_fit_terms(0, None),),
            distrib_la_batched_route="auto", n_rmu_solve=meta_off.n_rmu,
            q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=None, q_frac=fx.q_frac_ibz,
            sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
            mu_basis=basis_off, gvec_components=fx.gvec_comp_ibz,
            scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
            psi_nmu_parent=psi_nmu_ref,
        )
        z_ref_sym = _read_all_zstore_tiles(z_sym_map[0].store)
        z_sym_map[0].close()

        # Tier-3 off-grid: asymmetric host_passes + device_passes, symmetric host_passes + device_passes.
        for tag, src_mode, sym_mode in (
            ("asym_host_offgrid", "host_passes", False),
            ("asym_dev_offgrid", "device_passes", False),
            ("sym_host_offgrid", "host_passes", True),
            ("sym_dev_offgrid", "device_passes", True),
        ):
            p_t3 = plan_zeta_route_g(
                meta=meta_off, mesh_xy=mesh, n_q_selected=int(fx.q_sel_ibz.shape[0]),
                ngkmax=ngk, psi_ngkmax=ngk,
                fit_nb=(8 if sym_mode else 12), fit_nb_left=(8 if sym_mode else 4),
                n_col=16, n_s=4, budget_gb=4.0, n_parent=fx.wfn.nkpts,
                factor_on_face=True, host_budget_bytes=4e9,
                backend=("cpu" if src_mode == "device_passes" else "CUDA"),
                force_source=src_mode,
            )
            p_t3 = replace(p_t3, band_chunk=4, n_r_passes=2)
            sub = tmp_path / tag
            sub.mkdir()
            res = stream_parent_psi_and_zstores(
                wfn=fx.wfn, meta=meta_off, centroid_indices=cidx_off, mesh_xy=mesh,
                plan=p_t3, k_unfold_plan=k_plan_off,
                band_range_read=(0, 12),
                band_range_left=(0, 8 if sym_mode else 4),
                band_range_right=(0, 8 if sym_mode else 12),
                vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
                q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=None, q_frac=fx.q_frac_ibz,
                sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
                gvec_components=fx.gvec_comp_ibz, scratch_dir=str(sub),
                k_domain="ibz", zstore_placement="host",
                single_face=True,
                print_fn=lambda *_a: None,
            )
            res.zstores[0]._read_layout = "face"
            z_t3 = _read_all_zstore_tiles(res.zstores[0])
            res.zstores[0].close()
            z_exp = z_ref_sym if sym_mode else z_ref_asym
            np.testing.assert_allclose(
                z_t3, z_exp, rtol=1e-13, atol=1e-13,
                err_msg=f"{tag}: Tier-3 off-grid face-reuse mismatch vs Tier-1",
            )


def test_memory_plan_hypothetical_p1_probe_no_room_zero_warning(monkeypatch):
    """Offline hypothetical-P probe where hartree_res > budget must not emit room=0 warnings."""
    from common.memory_plan import _evaluate_gw_stage_model
    from gw.stage_inventory import Deck
    from lxkit import memory as lx_mem

    warned: list[str] = []
    monkeypatch.setattr(lx_mem, "_ROOM_CAP_ZERO_WARNED", set())
    monkeypatch.setattr(lx_mem, "_say", lambda msg: warned.append(str(msg)))

    deck = Deck(
        nk=1, n_parent=1, nq=1, ns=1,
        nb=20_032, nb_qp=450, ng=724_454,
        fft=(288, 288, 180), nmu=60_000, kgrid=(1, 1, 1),
        ng_zeta=500_000, nb_zeta_left=450,
    )
    _evaluate_gw_stage_model(
        deck=deck, mesh_shape=(1, 1), budget_bytes=66e9,
        linalg="auto", backend="CUDA", include_hartree=True,
        self_consistent=False, restart=False, build_inventory=True,
    )
    assert not any("room_cap_bytes" in m for m in warned), f"unexpected room=0 warning: {warned}"


def test_route_g_stage0_fft_fallback_gate_and_production_callers_wire_use_psi_face():
    """Fail-closed GATE refuses silent Stage-0 FFT fallback on production grids (>= 32^3),
    and every production RouteGHostPipeline call in src/ explicitly passes use_psi_face."""
    import ast
    from pathlib import Path
    from isdf.route_g import RouteGHostPipeline

    mesh = _mesh2x2()
    with pytest.raises(RuntimeError, match="GATE route_g_stage0_fft_fallback"):
        RouteGHostPipeline(
            mesh=mesh, fft_grid=(64, 64, 64), ns=1, b=4, n_src=1, n_pc=1,
            ngk_l=16, nb_l_tot=8, planes_ex=lambda *a: a,
            use_psi_face=False,
        )

    # AST check: every production RouteGHostPipeline(...) call in src/ explicitly passes use_psi_face=.
    root = Path(__file__).resolve().parents[2]
    src_file = root / "src" / "gw" / "isdf_fitting.py"
    tree = ast.parse(src_file.read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "RouteGHostPipeline":
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                calls.append((node.lineno, kw_names))
    assert len(calls) >= 3, f"expected >= 3 RouteGHostPipeline call sites in isdf_fitting.py, got {calls}"
    for lineno, kw_names in calls:
        assert "use_psi_face" in kw_names, (
            f"src/gw/isdf_fitting.py:{lineno}: RouteGHostPipeline call missing explicit use_psi_face="
        )
