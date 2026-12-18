"""Wave 29 unit tests: minimax zero-SciPy speedup, head_dft parent-only S_direct & rank-0 IO,
gwjax.out timing table breakout, and crisp <= 92-col [minimax]/[head_dft] logging."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import types
import warnings
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import report_blocks as blocks


def _mesh_2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _parse_top_level_timing_rows(txt: str) -> tuple[list[tuple[str, float]], float]:
    """Parse top-level (2-space indented) timing rows and ``total run`` from TIMING text."""
    rows: list[tuple[str, float]] = []
    total_run = None
    in_timing = False
    for ln in txt.splitlines():
        if ln.strip() == "TIMING":
            in_timing = True
            continue
        if not in_timing:
            continue
        if ln.startswith("  total run "):
            m = re.search(r"(\d+\.\d+)\s+100\.00%", ln)
            if m:
                total_run = float(m.group(1))
            break
        if ln.startswith("  ") and not ln.startswith("    ") and not ln.startswith("  -"):
            m = re.match(r"^  (.+?)\s{2,}(\d+\.\d+)\s+\d+\.\d+%", ln)
            if m:
                rows.append((m.group(1).strip(), float(m.group(2))))
    assert total_run is not None, f"total run not found in:\n{txt}"
    return rows, total_run


# ---------------------------------------------------------------------------
# 1. minimax zero-SciPy import, < 1e-13 parity, and RuntimeWarning hygiene
# ---------------------------------------------------------------------------

def test_minimax_levelled_and_serve_zero_scipy_and_exact_parity():
    repo_root = Path(__file__).resolve().parents[2]
    src_root = str(repo_root / "src")
    mm_src = str(repo_root / "services" / "minimax" / "src")
    lx_src = str(repo_root / "services" / "lxkit" / "src")
    dl_src = str(repo_root / "services" / "distrib_la" / "src")
    code = (
        "import sys, types; "
        f"sys.path[:0] = [{src_root!r}, {mm_src!r}, {lx_src!r}, {dl_src!r}]; "
        "import numpy as np, minimax; "
        "from minimax import levelled, uniform_rule; "
        "t, w, n, err = levelled.noncrossing_levelled(124.5, 1e-6); "
        "q = minimax.serve(family='noncrossing', target='inverse', "
        "range_value=124.5, error_bound=1e-6, n_max=64); "
        "_ = uniform_rule._openblas_controls(); "
        "rule = minimax.response_laplace_rule(0.119, 14.82, np.asarray([1j * 1.42]), "
        "rel_tol=1e-6, ordered=True, reference_ry=0.119); "
        "from gw.minimax_screening import solve_laplace_minimax_interval, build_imag_probe_response_rule; "
        "q_stat = solve_laplace_minimax_interval(0.119, 14.82, target_error=1e-6, max_nodes=64); "
        "q_imag = build_imag_probe_response_rule(q_stat, 1.42, types.SimpleNamespace(target_error=1e-6), with_odd_kernel=True); "
        "assert 'scipy' not in sys.modules, [k for k in sys.modules if k.startswith('scipy')]; "
        "assert n == q.node_count and err <= 1e-6 and q.max_error <= 1e-6; "
        "assert 'scipy-unloaded' in q.provenance.generation_backend; "
        "assert rule['certificate']['status'] == 'PASS' and q_imag.max_error <= 1e-6; "
        "print(f'OK n={n} imag={q_imag.node_count} err={err:.3e} k0={q.kappa0:.4g}')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
    )
    assert "OK n=" in res.stdout

    # Numerical exactness across R = 10..2500 against scipy.linalg.solve_triangular reference
    from scipy.linalg import solve_triangular
    from ffi import _services
    _services.ensure_on_path()
    import minimax
    from minimax import levelled

    cases = [
        (10.0, 1e-5), (40.0, 1e-6), (124.5, 1e-6),
        (500.0, 1e-6), (1000.0, 1e-7), (2500.0, 1e-7),
    ]
    for R, eps in cases:
        t_np, w_np, n_np, err_np = levelled.noncrossing_levelled(R, eps)
        lo, hi = levelled.certify_noncrossing(t_np, w_np, R)
        assert hi <= eps and lo > 0.0 and abs(hi - err_np) < 1e-14
        with patch.object(
            levelled, "_solve_upper_triangular",
            lambda r_mat, rhs: solve_triangular(r_mat, rhs, lower=False, check_finite=False),
        ):
            t_ref, w_ref, n_ref, err_ref = levelled.noncrossing_levelled(R, eps)
        assert n_np == n_ref
        np.testing.assert_allclose(t_np, t_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(w_np, w_ref, rtol=1e-13, atol=1e-14)
        assert abs(err_np - err_ref) < 1e-13

    # _announce_solved: zero RuntimeWarning when met, RuntimeWarning when missed!
    minimax.reset_announcements()
    with warnings.catch_warnings(record=True) as w_met:
        warnings.simplefilter("always", RuntimeWarning)
        q_ok = minimax.serve(
            family="noncrossing", target="inverse",
            range_value=124.5, error_bound=1e-6, n_max=64,
        )
    assert q_ok.max_error <= 1e-6
    assert [w for w in w_met if issubclass(w.category, RuntimeWarning)] == []

    minimax.reset_announcements()
    with pytest.warns(RuntimeWarning, match="MISSED its target"):
        q_miss = minimax.serve(
            family="noncrossing", target="inverse",
            range_value=1000.0, error_bound=1e-8, n_max=2,
        )
    assert q_miss.max_error > 1e-8


# ---------------------------------------------------------------------------
# 2. head_dft parent-only S_direct star rotation, shared slices & rank-0 IO
# ---------------------------------------------------------------------------

def _make_symmetry_fixture():
    """3 parents -> 12 full-BZ k-points with non-symmetric C3/C4 rotations + antiunitary/TRS ops."""
    n_parent, nk_full, nss = 3, 12, 4
    th = 2.0 * np.pi / 3.0
    c3 = np.array([
        [np.cos(th), -np.sin(th), 0.0],
        [np.sin(th), np.cos(th), 0.0],
        [0.0, 0.0, 1.0],
    ])
    c4 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mir = np.diag([1.0, -1.0, 1.0])
    R_spatial = [np.eye(3), c3, c4, mir]
    R_all = np.stack(R_spatial + [-R for R in R_spatial], axis=0)  # polar time-odd
    irr = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
    sidx = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 5, 6], dtype=np.int32)
    kirr = np.array([0, 1, 2], dtype=np.int32)
    sym = types.SimpleNamespace(
        nk_red=n_parent,
        nk_tot=nk_full,
        kirr_fullids=kirr,
        irr_idx_k=irr,
        sym_idx_k=sidx,
        sym_mats_k=np.zeros((2 * nss, 3, 3), dtype=np.int32),
        n_sym_spatial=nss,
        cartesian_action=lambda rows, axial, time_odd: R_all[np.asarray(rows, dtype=np.int64)],
    )
    return sym, irr, sidx, nss, R_all, kirr


def test_head_dft_parent_only_s_direct_and_wings_star_parity(tmp_path):
    from common.collectives import device_put_process_local, gather_to_host
    from common.wfn_layout import psi_specs
    from file_io.dipole import (
        DIPOLE_BAND_ROWS_ATTR,
        DIPOLE_DATASET,
        DIPOLE_FORMAT_ATTR,
        DIPOLE_FORMAT_VERSION,
    )
    from gw import qsgw_head as QH
    from gw.centroid_k_unfold import OperationClasses

    mesh = _mesh_2x2()
    sym, irr, sidx, nss, R_all, kirr = _make_symmetry_fixture()
    n_parent, nk_full = int(sym.nk_red), int(sym.nk_tot)
    nb, nb_occ, nb_rows, mu = 12, 3, 6, 8
    carrier = QH.head_storage_extent(mesh, nb)
    row_carrier = 6
    rng = np.random.default_rng(2901)

    # General complex Hermitian SOC velocity on parents (guarantees S_p != S_p^T!)
    raw = rng.normal(size=(3, n_parent, nb, nb)) + 1j * rng.normal(size=(3, n_parent, nb, nb))
    v_p_log = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    v_p_sq = np.pad(v_p_log, ((0, 0), (0, 0), (0, carrier - nb), (0, carrier - nb)))
    v_p_rc = np.pad(
        v_p_log[:, :, :nb_rows, :],
        ((0, 0), (0, 0), (0, row_carrier - nb_rows), (0, carrier - nb)),
    )

    # Full-BZ unfolded velocity reference
    anti = sidx >= nss
    R_k = R_all[sidx]
    v_full_sq = np.empty((3, nk_full, carrier, carrier), dtype=np.complex128)
    for k in range(nk_full):
        pk = np.conj(v_p_sq[:, irr[k]]) if anti[k] else v_p_sq[:, irr[k]]
        v_full_sq[:, k] = np.einsum("ab,bmc->amc", R_k[k], pk)
    v_full_rc = v_full_sq[:, :, :row_carrier, :]

    e_p = np.sort(rng.uniform(-2.0, 2.0, (n_parent, nb)), axis=1)
    e_p[:, nb_occ:] += 0.65
    f_p = np.zeros((n_parent, nb), dtype=np.float64)
    f_p[:, :nb_occ] = 1.0
    e_full = e_p[irr]
    f_full = f_p[irr]
    e_p_c = np.pad(e_p, ((0, 0), (0, carrier - nb)))
    f_p_c = np.pad(f_p, ((0, 0), (0, carrier - nb)))
    e_full_c = np.pad(e_full, ((0, 0), (0, carrier - nb)))
    f_full_c = np.pad(f_full, ((0, 0), (0, carrier - nb)))

    omegas = np.array([0.0 + 0.0j, 0.5j, 0.3 + 0.2j, -0.4 + 0.1j], dtype=np.complex128)
    v_sh = NamedSharding(mesh, P(None, None, "x", "y"))

    # (a) Parent-only S_direct with star_sym vs full-nk reference (square & rectangular)
    for label, vp_arr, vf_arr, nr in (
        ("square", v_p_sq, v_full_sq, nb),
        ("rect", v_p_rc, v_full_rc, nb_rows),
    ):
        S_ref = QH.head_s_tensor_sharded(
            device_put_process_local(vf_arr, v_sh), e_full_c, f_full_c, omegas,
            mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk_full,
            nspin=1, nspinor=2, eta_ry=0.03, nb_rows_logical=nr,
        )
        S_par, sliced_v = QH.head_s_tensor_sharded(
            device_put_process_local(vp_arr, v_sh), e_p_c, f_p_c, omegas,
            mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk_full,
            nspin=1, nspinor=2, eta_ry=0.03, nb_rows_logical=nr,
            star_sym=sym, return_sliced_v=True,
        )
        assert sliced_v is not None, f"expected dual_rect sliced_v for {label}"
        np.testing.assert_allclose(
            np.asarray(S_par), np.asarray(S_ref), rtol=1e-13, atol=1e-13,
            err_msg=f"parent-only star S_direct mismatch ({label})",
        )

    # (b) Parents-only axis-layout wings reusing pre_sliced_v (ZERO krows gather & ZERO psi_ou_slicer)
    psi_p = (rng.normal(size=(n_parent, carrier, 2, mu))
             + 1j * rng.normal(size=(n_parent, carrier, 2, mu))).astype(np.complex128)
    nmu_spec, _ = psi_specs("axis")
    psi_p_nmu = device_put_process_local(psi_p, NamedSharding(mesh, nmu_spec))

    ops, class_of_row = np.unique(sidx, return_inverse=True)
    counts = np.zeros((ops.size, n_parent), dtype=np.float64)
    np.add.at(counts, (class_of_row, irr), 1.0)
    local_perm = np.broadcast_to(np.arange(mu // 2, dtype=np.int32)[None, :], (ops.size, mu // 2)).copy()
    op_classes = OperationClasses(
        ops=ops.astype(np.int32), antiunitary=(ops >= nss),
        counts=counts, class_of_row=class_of_row.astype(np.int32),
        local_perm=local_perm, parent_rows=kirr,
    )
    plan_stub = types.SimpleNamespace(
        sym=sym, irr_idx=irr, sym_idx=sidx,
        operation_classes=lambda: op_classes,
    )
    carrier_stub = types.SimpleNamespace(
        layout="axis", psi_mun=None, psi_nmu=psi_p_nmu,
        enk=jnp.asarray(e_p_c), occ=jnp.asarray(f_p_c), plan=plan_stub,
    )
    wfns_parent = types.SimpleNamespace(
        layout="axis", psi_mun=None, psi_nmu=None, green_parent=carrier_stub,
        enk=jnp.asarray(e_full_c), occ=jnp.asarray(f_full_c), slices=None,
    )

    v_full_d = device_put_process_local(v_full_sq, v_sh)
    v_par_d = device_put_process_local(v_p_sq, v_sh)
    Y_ref, Z_ref = QH.head_wings_sharded(
        v_full_d, wfns_parent, e_full_c, f_full_c, omegas,
        mesh=mesh, nb_logical=nb, nk_tot=nk_full, nspin=1, nspinor=2, eta_ry=0.03,
    )
    S_p, sliced_v = QH.head_s_tensor_sharded(
        v_par_d, e_p_c, f_p_c, omegas,
        mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk_full,
        nspin=1, nspinor=2, eta_ry=0.03, star_sym=sym, return_sliced_v=True,
    )
    with patch.object(QH, "_v_window_pair_slicer_krows", side_effect=AssertionError("must not gather krows")), \
            patch.object(QH, "_psi_ou_slicer", side_effect=AssertionError("axis layout must not call _psi_ou_slicer")):
        Y_fast, Z_fast = QH.head_wings_sharded(
            v_par_d, wfns_parent, e_p_c, f_p_c, omegas,
            mesh=mesh, nb_logical=nb, nk_tot=nk_full, nspin=1, nspinor=2, eta_ry=0.03,
            v_is_parent_indexed=True, pre_sliced_v=sliced_v,
        )
    np.testing.assert_allclose(gather_to_host(Y_fast), gather_to_host(Y_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(Z_fast), gather_to_host(Z_ref), rtol=1e-13, atol=1e-13)

    # (c) End-to-end build_dft_head_response: ZERO unfold, ZERO WFN re-fingerprint, 1 metadata open!
    dip_path = tmp_path / "dipole.h5"
    with h5py.File(dip_path, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.attrs[DIPOLE_BAND_ROWS_ATTR] = nb
        f.create_dataset(DIPOLE_DATASET, data=v_full_sq[:, :, :nb, :nb])
        f.create_dataset("band_energies", data=e_full)

    wfn_stub = types.SimpleNamespace(
        symmetry=lambda: sym, nspin=1, nspinor=2, kgrid=(3, 2, 2),
    )
    meta_stub = types.SimpleNamespace(
        b_id_0=0, b_id_4_chi_user=nb, nk_tot=nk_full, cell_volume=100.0,
        nspinor_wfnfile=2, nelec=nb_occ, nb_sigma=nb,
    )
    cfg_stub = types.SimpleNamespace(
        head=types.SimpleNamespace(dense_file="", wcoul0_eta=0.03),
    )

    def _fake_prov(*_a, meta_out=None, wfn_fingerprint_binding=None, **_kw):
        assert wfn_fingerprint_binding == "SENTINEL_BINDING"
        if meta_out is not None:
            meta_out["dipole_shape"] = (3, nk_full, nb, nb)
            meta_out["stored_band_rows"] = nb
            meta_out["stored_bands"] = nb
        return True

    frozen: dict = {}
    with patch("file_io.restart_bundle.check_dipole_provenance", side_effect=_fake_prov), \
            patch("file_io.restart_bundle.read_dipole_metadata", side_effect=AssertionError("redundant metadata open")), \
            patch.object(QH, "head_dipole_operator_stamps", return_value={}), \
            patch.object(QH, "_unfold_dipole_parent_tiles_kernel", side_effect=AssertionError("must not unfold")):
        resp1 = QH.build_dft_head_response(
            wfns_parent, omegas, input_dir=str(tmp_path), mesh=mesh,
            wfn=wfn_stub, meta=meta_stub, config=cfg_stub,
            wfn_fingerprint_binding="SENTINEL_BINDING", frozen_parts=frozen,
        )
        # Second call reuses frozen parent-only velocity_cart cleanly
        resp2 = QH.build_dft_head_response(
            wfns_parent, omegas[:2], input_dir=str(tmp_path), mesh=mesh,
            wfn=wfn_stub, meta=meta_stub, config=cfg_stub,
            wfn_fingerprint_binding="SENTINEL_BINDING", frozen_parts=frozen,
        )
    np.testing.assert_allclose(np.asarray(resp1.S_direct), np.asarray(S_p), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(resp1.Y_x), gather_to_host(Y_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(resp1.Z_y), gather_to_host(Z_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(resp2.S_direct), np.asarray(S_p[:2]), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. _prepare_oneshot_response Stage-2 opening order & wfn_fingerprint_binding
# ---------------------------------------------------------------------------

def test_prepare_oneshot_response_opens_stage2_after_minimax_and_head_dft(tmp_path, monkeypatch):
    from common import timing
    from gw import gw_jax, production_report as gw_pr, qsgw_head, sc_iteration, screening
    from gw.gw_config import ComputeMode, QPSolver, ScreeningDiagrams

    mesh = _mesh_2x2()
    events: list[str] = []
    seen_binding: list[object] = []
    emitted_head_lines: list[str] = []

    class _FakeStages:
        one_shot = True
        current = None

        def open(self, idx, title, *, name):
            events.append(f"stages_open:{idx}:{name}")
            self.current = name

    def _close_sess(*, error=None):
        events.append(f"restart_close:{None if error is None else type(error).__name__}")
        return True

    isdf_stub = types.SimpleNamespace(
        close_restart_sessions=_close_sess,
        head_channel=None,
        wfn_fingerprint_binding="WFN_BINDING_W29",
    )
    monkeypatch.setattr(
        screening, "screening_host_staging_plan_for_run",
        lambda *_a, **_kw: types.SimpleNamespace(mode="resident", disk_backed_v=False),
    )
    monkeypatch.setattr(
        gw_jax, "build_static_quadrature",
        lambda *_a, **_kw: (
            events.append("minimax_quad"),
            (types.SimpleNamespace(
                node_count=9, tau=np.ones(9), x_min=0.12, x_max=14.8,
                max_error=6.2e-7, provenance="runtime-uncertified", kappa0=1.0,
            ), 0.0),
        )[1],
    )
    monkeypatch.setattr(gw_jax, "folds_scalar_head", lambda *_a: True)
    monkeypatch.setattr(
        sc_iteration, "_sc_head_frequency_plan",
        lambda *_a, **_kw: ([], None, np.array([0.0 + 0.0j, 0.0 + 1.4j])),
    )

    def _spy_head(*_a, wfn_fingerprint_binding=None, **_kw):
        events.append("head_dft")
        seen_binding.append(wfn_fingerprint_binding)
        s0 = np.diag([-0.152, -0.152, -0.016]).astype(np.complex128)
        return types.SimpleNamespace(
            omegas=(0.0j, 1.4j),
            S_direct=np.stack([s0, s0 * 0.5], axis=0),
            drude_tensor=None,
        )

    monkeypatch.setattr(qsgw_head, "build_dft_head_response", _spy_head)
    orig_emit_head = gw_pr.emit_head_dft_summary

    def _capture_head(*a, **kw):
        ln = orig_emit_head(*a, **kw)
        emitted_head_lines.append(ln)
        return ln

    monkeypatch.setattr(gw_pr, "emit_head_dft_summary", _capture_head)
    monkeypatch.setattr(gw_pr, "log_chi_rules", lambda *_a, **_kw: None)

    cfg = types.SimpleNamespace(
        bispinor=False,
        minimax_config=types.SimpleNamespace(target_error=1e-6),
        screening=types.SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA, source="compute"),
        mpa=types.SimpleNamespace(fit_reuse_file=None),
        system=types.SimpleNamespace(sys_dim=2),
        head=types.SimpleNamespace(dense_file=""),
    )
    meta = types.SimpleNamespace(b_id_0=0, b_id_4_chi_user=1264, nelec=288)
    stages = _FakeStages()
    timing.reset()
    gw_jax._prepare_oneshot_response(
        config=cfg, do_screened=True, input_dir=str(tmp_path),
        material_class="semiconductor", mesh_xy=mesh, meta=meta,
        mode=ComputeMode.GN_PPM, print0=lambda *_a: None,
        qp_solver=QPSolver.ONE_SHOT_DFT, wfn=None, wfns=None, wfns_sigma=None,
        stages=stages,
        host_staging_inputs=dict(
            V_q=None, bispinor_v_q_path=None, head_resolver=None,
            isdf=isdf_stub, sym=None, tensors_filename=str(tmp_path / "t.h5"),
            wfns_screening=None, wfns_transverse=None,
        ),
    )
    assert events == [
        "minimax_quad",
        "head_dft",
        "restart_close:None",
        "stages_open:2:gw_jax.screening",
    ]
    assert seen_binding == ["WFN_BINDING_W29"]
    assert len(emitted_head_lines) == 1
    assert emitted_head_lines[0].startswith("[head_dft]")
    assert len(emitted_head_lines[0]) <= blocks.WIDTH
    recs = timing.records()
    mm_paths = [tuple(r["path"]) for r in recs if r["name"] == "gw_jax.minimax_quadrature"]
    hd_paths = [tuple(r["path"]) for r in recs if r["name"] == "gw.head_dft"]
    assert mm_paths == [("gw_jax.minimax_quadrature",)]
    assert hd_paths == [("gw.head_dft",)]

    # Also check metal path emits ONE crisp [head_dft] line (no duplicate INFO / milestone!)
    emitted_head_lines.clear()
    monkeypatch.setattr(qsgw_head, "metal_head_summary", lambda *_a, **_kw: "metal verbose detail")
    def _spy_head_metal(*_a, **_kw):
        return types.SimpleNamespace(
            omegas=(0.0j, 1.4j),
            S_direct=np.zeros((2, 3, 3), dtype=np.complex128),
            drude_tensor=np.diag([0.085, 0.085, 0.0]).astype(np.complex128),
        )
    monkeypatch.setattr(qsgw_head, "build_dft_head_response", _spy_head_metal)
    gw_jax._prepare_oneshot_response(
        config=cfg, do_screened=True, input_dir=str(tmp_path),
        material_class="metal", mesh_xy=mesh, meta=meta,
        mode=ComputeMode.GN_PPM, print0=lambda *_a: None,
        qp_solver=QPSolver.ONE_SHOT_DFT, wfn=None, wfns=None, wfns_sigma=None,
        occupation_state=types.SimpleNamespace(mu_ry=0.1, smearing_family="fd", occ_hash="abc"),
        stages=_FakeStages(),
        host_staging_inputs=dict(
            V_q=None, bispinor_v_q_path=None, head_resolver=None,
            isdf=isdf_stub, sym=None, tensors_filename=str(tmp_path / "t.h5"),
            wfns_screening=None, wfns_transverse=None,
        ),
    )
    assert len(emitted_head_lines) == 1
    assert emitted_head_lines[0].startswith("[head_dft]") and "Drude=" in emitted_head_lines[0]
    assert len(emitted_head_lines[0]) <= blocks.WIDTH


# ---------------------------------------------------------------------------
# 4. production_report timing table breakout (default & verbose, peer & nested)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nested_legacy", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
def test_production_report_timing_breakout_default_and_verbose(tmp_path, nested_legacy, verbose):
    from gw.production_report import GWProductionReport

    def rec(name, path, inclusive, peak_self=4e9):
        return {
            "name": name, "path": path, "depth": len(path) - 1, "count": 1,
            "inclusive": float(inclusive), "exclusive": float(inclusive),
            "peak": peak_self, "peak_self": peak_self,
            "peak_ranks": [peak_self, peak_self * 0.9],
            "peak_self_ranks": [peak_self, peak_self * 0.9],
            "host": 4e9, "host_rise": 0, "host_ranks": [4e9, 3.8e9],
            "host_rise_ranks": None,
        }

    if nested_legacy:
        scr_wall = 20.0 + 1.5 + 2.5
        mm_path = ("gw_jax.screening", "gw_jax.minimax_quadrature")
        hd_path = ("gw_jax.screening", "gw.head_dft")
    else:
        scr_wall = 20.0
        mm_path = ("gw_jax.minimax_quadrature",)
        hd_path = ("gw.head_dft",)

    recs = [
        rec("gw_jax.isdf", ("gw_jax.isdf",), 10.0, 8e9),
        rec("gw_jax.zeta_fit_chunked", ("gw_jax.isdf", "gw_jax.zeta_fit_chunked"), 7.0, 8e9),
        rec("gw_jax.V_q_compute", ("gw_jax.isdf", "gw_jax.V_q_compute"), 3.0, 6e9),
        rec("gw_jax.minimax_quadrature", mm_path, 1.5, 2e9),
        rec("gw.head_dft", hd_path, 2.5, 5e9),
        rec("gw_jax.screening", ("gw_jax.screening",), scr_wall, 3e9),
        rec("chi.exec", ("gw_jax.screening", "chi.exec"), 8.0, 10e9),
        rec("W.exec", ("gw_jax.screening", "W.exec"), 10.0, 14e9),
        rec("gw_jax.static_head", ("gw_jax.screening", "gw_jax.static_head"), 1.0, 4e9),
        rec("gw_jax.sigma", ("gw_jax.sigma",), 15.0, 12e9),
        rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 3.0, 6e9),
        rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 12.0, 12e9),
    ]
    wall = 10.0 + 1.5 + 2.5 + 20.0 + 15.0  # 49.0 s
    cfg = types.SimpleNamespace(compute_mode=types.SimpleNamespace(value="gn_ppm"))
    runtime_stub = types.SimpleNamespace(process_index=0, facts={})
    out = tmp_path / f"brk_n{int(nested_legacy)}_v{int(verbose)}.out"
    rep = GWProductionReport(str(out), runtime=runtime_stub, debug=verbose, stdout=lambda *a: None)
    with patch("lxkit.memory.run", return_value={"budget": 60e9}):
        rep.timings(recs, wall=wall, config=cfg)
    rep.close()
    txt = out.read_text()
    lines = txt.splitlines()

    assert all(len(ln) <= blocks.WIDTH for ln in lines), (
        "Lines exceed 92 cols:\n" + "\n".join(ln for ln in lines if len(ln) > blocks.WIDTH)
    )
    top_rows, total_run = _parse_top_level_timing_rows(txt)
    assert abs(total_run - wall) <= 0.05
    assert abs(sum(s for _, s in top_rows) - wall) <= 0.05
    top_map = dict(top_rows)
    assert abs(top_map["Quadrature & q->0 head"] - 4.0) <= 0.05, txt
    assert abs(top_map["Screening"] - 20.0) <= 0.05, txt
    assert "    minimax tau-quadrature " in txt
    assert "    DFT head & wings (q->0) " in txt
    if not verbose:
        # chi0 must be pure 8.00 s (NOT 8.00 + 1.50 = 9.50 s!)
        assert re.search(r"polarizability chi0 \(GN-PPM\)\s+8\.00\b", txt), txt
        # post-Dyson static_head stays 1.00 s under Screening (NOT 1.00 + 2.50 = 3.50 s!)
        assert re.search(r"head-wing corrections\s+1\.00\b", txt), txt
    else:
        # screening support must be 20 - 8 - 10 - 1 = 1.00 s (NOT 3.50 s!)
        assert re.search(r"screening support\s+1\.00\b", txt), txt


# ---------------------------------------------------------------------------
# 5. Crisp <= 92-col [minimax] and [head_dft] summary formatting & dedup
# ---------------------------------------------------------------------------

def test_terse_minimax_and_head_dft_summary_lines_width_and_dedup():
    from gw import quadrature_log
    from gw.head_correction import (
        HeadSample,
        StaticHeadTerms,
        format_head_sample_diagnostics,
        format_static_head_diagnostics,
    )
    from gw.production_report import (
        emit_minimax_summary,
        format_head_dft_summary,
        format_minimax_summary,
        log_chi_rules,
    )

    samples = [
        {"kind": "static", "x_min": 0.119, "x_max": 14.82, "nodes": 9,
         "error": 6.17e-7, "target": 1e-6, "kappa0": 1.0},
        {"kind": "static", "x_min": 1e-4, "x_max": 120.0, "nodes": 32,
         "error": 9.8e-9, "target": 1e-8, "kappa0": 1.002},
        {"kind": "imag", "omega_ry": 1.42, "x_min": 0.119, "x_max": 14.82, "nodes": 18,
         "error": 1.8e-7, "target": 1e-6, "source": "analytic"},
        {"kind": "imag", "omega_ry": 1.42, "x_min": 0.119, "x_max": 14.82, "nodes": 22,
         "error": 1.8e-7, "target": 1e-6, "source": "minimax", "odd_error": 2.1e-7},
        {"kind": "real", "omega_ry": 200.0, "x_min": 0.12, "x_max": 14.8, "nodes": 6,
         "error": 3.1e-7, "target": 1e-6},
        {"kind": "line", "varpi_ry": 0.05, "freq_max_ry": 1.5, "points": 12,
         "nodes": 8, "sweeps": 2, "target": 1e-6, "kappa0": 1.12},
        {"kind": "direct", "omega_ry": 0.25, "varpi_ry": 0.05},
    ]
    for row in samples:
        line = format_minimax_summary(row, elapsed_s=0.05)
        assert line.startswith("[minimax] "), line
        assert len(line) <= blocks.WIDTH, f"too wide ({len(line)}): {line}"
    s_line = format_minimax_summary(samples[0], elapsed_s=0.05)
    assert "N=9" in s_line and "k0=1.00" in s_line and "0.05" in s_line

    # Deduplication between emit_minimax_summary and log_chi_rules (emitted at DEBUG)
    quadrature_log.reset()
    emitted_records: list[str] = []

    class _Cap(logging.Handler):
        def emit(self, rec):
            msg = rec.getMessage()
            if msg.startswith("[minimax] "):
                emitted_records.append(msg)

    rep_log = logging.getLogger("lorrax.gw.production_report")
    prev_lvl = rep_log.level
    rep_log.setLevel(logging.DEBUG)
    h = _Cap()
    rep_log.addHandler(h)
    try:
        emit_minimax_summary(samples[2], elapsed_s=0.04)
        quadrature_log.record_minimax(
            "imag",
            types.SimpleNamespace(
                x_min=0.119, x_max=14.82, node_count=18, max_error=1.8e-7,
                provenance="analytic response_laplace_rule",
            ),
            target=1e-6, omega_ry=1.42,
        )
        log_chi_rules()
    finally:
        rep_log.removeHandler(h)
        rep_log.setLevel(prev_lvl)
    assert len(emitted_records) == 1, f"expected 1 deduplicated line, got {emitted_records}"

    # [head_dft] formatting for insulator, dense, metal, skipped, and bare mock
    cfg_2d = types.SimpleNamespace(
        system=types.SimpleNamespace(sys_dim=2),
        head=types.SimpleNamespace(dense_file=""),
    )
    cfg_dense = types.SimpleNamespace(
        system=types.SimpleNamespace(sys_dim=3),
        head=types.SimpleNamespace(dense_file="/very/long/path/to/dipole_dense_12x12x12_soc.h5"),
    )
    meta = types.SimpleNamespace(b_id_0=0, b_id_4_chi_user=1264, nelec=288)
    s0 = np.diag([-0.152, -0.152, -0.016]).astype(np.complex128)
    resp_ins = types.SimpleNamespace(omegas=(0.0j, 1.4j), S_direct=np.stack([s0, s0 * 0.5]), drude_tensor=None)
    resp_met = types.SimpleNamespace(
        omegas=(0.0j, 1.4j), S_direct=np.stack([s0, s0 * 0.5]),
        drude_tensor=np.diag([0.085, 0.085, 0.0]).astype(np.complex128),
    )
    for line in (
        format_head_dft_summary(resp_ins, config=cfg_2d, meta=meta, elapsed_s=0.82),
        format_head_dft_summary(resp_ins, config=cfg_dense, meta=meta, elapsed_s=1.15),
        format_head_dft_summary(resp_met, config=cfg_2d, meta=meta, elapsed_s=0.91,
                                occupation_state=types.SimpleNamespace(mu_ry=0.1)),
        format_head_dft_summary(None, skipped_source="/tmp/very_long_certified_mpa_fit_reuse_file_name.h5"),
        format_head_dft_summary(types.SimpleNamespace(), config=cfg_2d, meta=types.SimpleNamespace(), elapsed_s=0.1),
    ):
        assert line.startswith("[head_dft] "), line
        assert len(line) <= blocks.WIDTH, f"too wide ({len(line)}): {line}"

    # Crisp head_correction diagnostics (<= 92 cols, single line, no 72-col dashed box)
    hs = HeadSample(omega=0.0j, vc0=12.34 + 0j, wcoul0=3.21 + 0j, source="full_head")
    hs_txt = format_head_sample_diagnostics(hs)
    assert "\n" not in hs_txt and len(hs_txt) <= blocks.WIDTH and "---" not in hs_txt
    st = StaticHeadTerms(
        vc0=12.34 + 0j, wcoul0=3.21 + 0j, wc_head_0=-9.13 + 0j, source="full_head",
        sigma_x_diag=np.array([[-0.2, 0.0]]), sigma_sx_diag=np.array([[-0.05, 0.0]]),
        sigma_sx_minus_x_diag=np.array([[0.15, 0.0]]), sigma_coh_diag=np.array([[-0.08, -0.08]]),
    )
    st_txt = format_static_head_diagnostics(st)
    assert "\n" not in st_txt and len(st_txt) <= blocks.WIDTH and "---" not in st_txt


def test_check_dipole_provenance_and_metadata_use_rank0_read_payload(tmp_path):
    """Verify check_dipole_provenance & read_dipole_metadata route through rank0_read_payload."""
    from file_io import restart_bundle as rb
    from file_io.dipole import (
        DIPOLE_DATASET,
        DIPOLE_FORMAT_ATTR,
        DIPOLE_FORMAT_VERSION,
    )

    p = tmp_path / "dipole_prov_rank0.h5"
    with h5py.File(p, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.create_dataset(DIPOLE_DATASET, data=np.zeros((3, 2, 4, 6), dtype=np.complex128))

    stages_seen: list[str] = []
    orig_r0 = rb.rank0_read_payload

    def _spy_r0(path, *, stage, read, mesh=None):
        stages_seen.append(str(stage))
        return orig_r0(path, stage=stage, read=read, mesh=mesh)

    with patch.object(rb, "rank0_read_payload", side_effect=_spy_r0):
        meta = rb.read_dipole_metadata(str(p))
        assert meta["stored_band_rows"] == 4 and meta["stored_bands"] == 6
        meta_out: dict = {}
        ok = rb.check_dipole_provenance(
            str(p), wfn=types.SimpleNamespace(nspinor=1),
            nval=2, ncond=4, nband=6, print_fn=lambda *_a: None,
            meta_out=meta_out,
        )
    # Missing prov_wfn_sha256 returns False, yet still routed through rank0_read_payload and populated shape!
    assert ok is False
    assert meta_out["dipole_shape"] == (3, 2, 4, 6)
    assert meta_out["stored_band_rows"] == 4 and meta_out["stored_bands"] == 6
    assert "restart.read_dipole_metadata" in stages_seen
    assert "restart.check_dipole_provenance" in stages_seen

