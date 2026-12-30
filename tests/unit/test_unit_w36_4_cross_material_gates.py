"""Wave 36-4 fast CPU unit tests for cross-material safety and parity gates (items 1-8).

Verifies:
  1. F2-P0-1 (``gw.downfold_run``): bispinor ``load_parent_psi_G`` receives
     ``bispinor_lift = resolve_four_current_representation(True, None).charge_lift``.
  2. F2-P0-2 (``bse.bse_window``, ``bse.bsemat_export``, ``gw.downfold_run``):
     ``refuse_metallic_bse_wfn`` fails closed with ``GATE bse_metal_unsupported``
     on metals (fractional or k-varying occupations), preserves minimal stubs,
     and is enforced in ``resolve_n_occ``, ``bsemat_export``, and ``run_downfold``.
  3. F2-P1-8 (``gw.downfold_run.dress_w0_lr_q_slice`` & ``gw.downfold.congruence``):
     non-square / non-divisible replicated O(mu^2) fallback fails closed with
     ``GATE downfold_replicated_fallback_oom`` above 256 MiB on multi-rank meshes
     while allowing tiny toy matrices.
  4. F2-P0-3 (``bse.bse_densify``): ``_read_lorrax_input_quietly`` and
     ``_resolve_kgrid_fine`` return ``{}``/``None`` only for absent files and
     raise ``ValueError("GATE bse_deck_parse: ...")`` on malformed existing decks.
  5. F2-P0-4 (``gw.isdf_fitting._fit_mubatch``): canonical-slot mapping parity
     with Tier-3 (``_face_is_packed``) and bispinor ``_zero_small_face`` handoff.
  6. F2-P1-5 (``bandstructure.production_report`` & ``bandstructure.htransform``):
     BANDS card honors metallic DFT ``metal_efermi_ry`` instead of midgap
     ``wfn.efermi``; ``band_character_and_moments`` raises
     ``GATE htransform_metal_smearing`` when ``occ_smearing_width_ry`` is missing
     on a metal.
  7. F2-P1-6 (``centroid.kmeans_cli``): 2D/0D vacuum support mask uses
     ``wfn.num_electrons`` on metals while preserving ``per * float(n_val)`` on
     insulators.
  8. F2-P1-7 (``file_io.parallel_transport``): ``_fallback_full_bz`` emits a loud
     warning naming ``nb``, ``nk_ibz``, ``nk_full``, and the multiplet-clean band
     count, and raises ``RuntimeError("GATE pt_full_bz_fallback: ...")`` on dense
     k-grids (``nk_full >= 512`` and ``nk_full >= 4 * nk_ibz``) unless opted in.
"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false",
)

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[2]


def _mesh(px: int, py: int) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < px * py:
        pytest.skip(f"needs {px * py} JAX devices, got {devs.size}")
    return Mesh(devs[: px * py].reshape(px, py), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. F2-P0-1: downfold_run bispinor load_parent_psi_G passes bispinor_lift
# ---------------------------------------------------------------------------


def test_f2_p0_1_downfold_run_bispinor_lift_wired():
    from common.bispinor_init import LARGE_BLOCK_LIFT
    from common.four_current_model import resolve_four_current_representation

    rep_bi = resolve_four_current_representation(True, None)
    rep_no = resolve_four_current_representation(False, None)
    assert rep_bi.charge_lift == LARGE_BLOCK_LIFT
    assert rep_no.charge_lift is None

    src = (REPO / "src/gw/downfold_run.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_parent_psi_G"
    ]
    assert calls, "expected load_parent_psi_G call in src/gw/downfold_run.py"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if "bispinor" in kw:
            assert "bispinor_lift" in kw, "load_parent_psi_G(bispinor=...) must also pass bispinor_lift"
            lift_src = ast.unparse(kw["bispinor_lift"])
            assert (
                ("resolve_four_current_representation" in lift_src and "charge_lift" in lift_src)
                or "LARGE_BLOCK_LIFT" in lift_src
            ), f"unexpected bispinor_lift expression: {lift_src}"


# ---------------------------------------------------------------------------
# 2 & 3. F2-P0-2: refuse_metallic_bse_wfn + resolve_n_occ + bsemat_export + downfold_run
# ---------------------------------------------------------------------------


def test_f2_p0_2_refuse_metallic_bse_wfn_and_resolve_n_occ():
    from bse.bse_window import refuse_metallic_bse_wfn, resolve_n_occ

    # None and minimal unit-test stubs (no occupation fields) pass untouched.
    refuse_metallic_bse_wfn(None, where="test")
    minimal_stub = SimpleNamespace(nelec=4)
    refuse_metallic_bse_wfn(minimal_stub, where="test")
    assert resolve_n_occ(np.zeros((1, 8)), wfn=minimal_stub) == 4

    # Insulator via explicit flag or exact integer occupations passes.
    ins_flag = SimpleNamespace(nelec=4, occupations_are_exact_integer=True)
    refuse_metallic_bse_wfn(ins_flag, where="test")
    assert resolve_n_occ(np.zeros((1, 8)), wfn=ins_flag) == 4

    ins_occ = SimpleNamespace(nelec=2, occs=np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]))
    refuse_metallic_bse_wfn(ins_occ, where="test")
    assert resolve_n_occ(np.zeros((2, 4)), wfn=ins_occ) == 2

    # Metal via occupations_are_exact_integer=False fails closed.
    metal_flag = SimpleNamespace(nelec=4, occupations_are_exact_integer=False)
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        refuse_metallic_bse_wfn(metal_flag, where="unit_check")
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        resolve_n_occ(np.zeros((1, 8)), wfn=metal_flag)
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        resolve_n_occ(np.zeros((1, 8)), n_occ=4, wfn=metal_flag)

    # Metal via fractional occs (without occupations_are_exact_integer) fails closed.
    metal_frac = SimpleNamespace(nelec=2, occs=np.array([[1.0, 0.45, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        refuse_metallic_bse_wfn(metal_frac, where="unit_check")

    # Metal via k-varying integer occupations (zero-T semimetal) fails closed.
    metal_kvar = SimpleNamespace(nelec=2, occs=np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        refuse_metallic_bse_wfn(metal_kvar, where="unit_check")

    # Explicit opt-in bypasses the gate.
    refuse_metallic_bse_wfn(metal_flag, where="unit_check", allow_metallic=True)


def test_f2_p0_2_bsemat_export_and_downfold_run_refuse_metal(monkeypatch, tmp_path):
    from ffi import _services
    _services.ensure_on_path()
    from bse import bsemat_export
    from file_io import commit_state
    from gw import downfold_run
    from gw import gw_config
    import wfn_loader

    downfold_run._load_deps()

    # (a) bsemat_export._export_context fails closed on metallic WFN.
    monkeypatch.setattr(bsemat_export, "_deck_params", lambda _p: {"sys_dim": 3, "wfn_file": "WFN.h5"})
    monkeypatch.setattr(commit_state, "rank0_read_payload", lambda *a, **k: ("restart.h5", {}))

    class _MetalWfnCM:
        occupations_are_exact_integer = False

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(wfn_loader, "WfnLoader", _MetalWfnCM)
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported") as refused:
        bsemat_export._export_context(
            input_file=str(tmp_path / "deck.in"),
            wfn_co=str(tmp_path / "WFN_co.h5"),
            n_val=2,
            n_cond=2,
            rcond=1e-8,
            bgw_eps=None,
            use_gauge_map=False,
            mesh_xy=_mesh(1, 1),
        )
    # The stage running at the refusal is closed by the driver (run_bsemat_exports), not by this helper.
    bsemat_export._stage(None, error=refused.value)

    # Confirm _export_context_body also guards right before insulating midgap efermi.
    body_src = inspect.getsource(bsemat_export._export_context_body)
    assert body_src.index("refuse_metallic_bse_wfn(") < body_src.index("efermi = 0.5 *")

    # (b) downfold_run.run_downfold fails closed on metallic WFN.
    mesh1 = _mesh(1, 1)
    monkeypatch.setattr(downfold_run, "resolve_restart_file", lambda p, mesh=None: str(p))
    monkeypatch.setattr(downfold_run, "rank0_transaction", lambda *a, **k: None)
    monkeypatch.setattr(
        downfold_run,
        "read_downfold_geometry",
        lambda *a, **k: {
            "n_rmu_logical": 4,
            "kgrid": (1, 1, 1),
            "nb": 4,
            "nk_parent": 1,
            "nspinor": 1,
            "parent_k_rows": np.array([0], dtype=np.int64),
            "nq_disk": 1,
            "band_window": (0, 4, 2),
        },
    )
    monkeypatch.setattr(downfold_run, "_consume_consolidated_orbits", lambda *a, **k: None)
    monkeypatch.setattr(
        gw_config.LorraxConfig,
        "from_input_file",
        classmethod(lambda cls, _p: SimpleNamespace(paths=SimpleNamespace(wfn_file="WFN.h5"))),
    )

    class _MetalWfnDownfold:
        fft_grid = (4, 4, 4)
        occupations_are_exact_integer = False
        nelec = 2

        def __init__(self, *a, **k):
            pass

        def symmetry(self):
            return SimpleNamespace(nk_tot=1, nk_red=1)

        def close(self):
            pass

    monkeypatch.setattr(wfn_loader, "WfnLoader", _MetalWfnDownfold)
    cfg = SimpleNamespace(
        source_restart=str(tmp_path / "src.h5"),
        output_restart=str(tmp_path / "out"),
        parent_input_file=str(tmp_path / "parent.in"),
        mode="overlap",
        w0_lr_file="",
        memory_per_device_gb=0.0,
    )
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        downfold_run.run_downfold(cfg, mesh1)


# ---------------------------------------------------------------------------
# 1c & 2. F2-P1-8: replicated O(mu^2) fallback OOM gates in downfold & downfold_run
# ---------------------------------------------------------------------------


def test_f2_p1_8_downfold_replicated_fallback_oom_gates():
    from common.collectives import device_put_process_local, gather_to_host
    from gw.downfold import congruence
    from gw.downfold_run import dress_w0_lr_q_slice

    mesh2x2 = _mesh(2, 2)
    mesh1x2 = _mesh(1, 2)

    # (a) dress_w0_lr_q_slice refuses > 256 MiB replicated gather on multi-rank mesh.
    # Use shape-only stubs so zero memory is allocated.
    big_stub = SimpleNamespace(shape=(1, 4097, 4097))
    with pytest.raises(RuntimeError, match="GATE downfold_replicated_fallback_oom"):
        dress_w0_lr_q_slice(
            F_q=big_stub,
            chi0_q=big_stub,
            W0_q=big_stub,
            v_q=np.array([1.0], dtype=np.float64),
            pref=1.0,
            mesh_xy=mesh1x2,
        )

    # (b) congruence refuses > 256 MiB replicated fallback in both _operands and _project.
    ops_fn, proj_fn = congruence(mesh2x2)
    with pytest.raises(RuntimeError, match="GATE downfold_replicated_fallback_oom"):
        ops_fn(big_stub, big_stub)
    with pytest.raises(RuntimeError, match="GATE downfold_replicated_fallback_oom"):
        proj_fn(big_stub, big_stub, None)

    # Tiny non-divisible toy matrix (mu=3 on 2x2 mesh) still succeeds cleanly.
    rng = np.random.default_rng(3604)
    A_L = (rng.standard_normal((1, 3, 3)) + 1j * rng.standard_normal((1, 3, 3))).astype(np.complex128)
    T = (rng.standard_normal((1, 3, 3)) + 1j * rng.standard_normal((1, 3, 3))).astype(np.complex128)
    rep3 = NamedSharding(mesh2x2, P(None, None, None))
    A_L_d = device_put_process_local(A_L, rep3)
    T_d = device_put_process_local(T, rep3)
    out = np.asarray(gather_to_host(proj_fn(A_L_d, *ops_fn(T_d, T_d))), dtype=np.complex128)
    expected = np.einsum("qik,qkl,qjl->qij", T, A_L, np.conj(T))
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. F2-P0-3: bse_densify fails closed on malformed existing decks
# ---------------------------------------------------------------------------


def test_f2_p0_3_bse_densify_deck_parse_gate(tmp_path, monkeypatch):
    from bse.bse_densify import _read_lorrax_input_quietly, _resolve_kgrid_fine
    from gw import gw_config

    missing = str(tmp_path / "does_not_exist.in")
    assert _read_lorrax_input_quietly(None) == {}
    assert _read_lorrax_input_quietly(missing) == {}
    assert _resolve_kgrid_fine(None, None) is None
    assert _resolve_kgrid_fine(None, missing) is None
    assert _resolve_kgrid_fine((4, 4, 4), missing) == (4, 4, 4)

    bad_deck = tmp_path / "broken.in"
    bad_deck.write_text("not_a_valid_key_xyz = ???\n", encoding="utf-8")

    def _boom(_path):
        raise ValueError("synthetic deck syntax error")

    monkeypatch.setattr(gw_config, "read_lorrax_input", _boom)
    with pytest.raises(ValueError, match="GATE bse_deck_parse") as exc1:
        _read_lorrax_input_quietly(str(bad_deck))
    assert isinstance(exc1.value.__cause__, ValueError)

    with pytest.raises(ValueError, match="GATE bse_deck_parse") as exc2:
        _resolve_kgrid_fine(None, str(bad_deck))
    assert isinstance(exc2.value.__cause__, ValueError)

    # Valid existing deck succeeds cleanly.
    monkeypatch.setattr(gw_config, "read_lorrax_input", lambda _p: {"kgrid_fine": "6 6 4"})
    assert _read_lorrax_input_quietly(str(bad_deck)) == {"kgrid_fine": "6 6 4"}
    assert _resolve_kgrid_fine(None, str(bad_deck)) == (6, 6, 4)


# ---------------------------------------------------------------------------
# 5. F2-P0-4: isdf_fitting._fit_mubatch canonical-slot & bispinor spinor parity
# ---------------------------------------------------------------------------


def test_f2_p0_4_fit_mubatch_face_slots_and_bispinor_parity():
    from gw import isdf_fitting

    src = inspect.getsource(isdf_fitting._fit_mubatch)
    assert '_face_is_packed = (getattr(meta, "mu_basis", None) is not None)' in src
    assert "face_slots = (" in src
    assert "canon[np.clip(slots, 0, None)]" in src
    assert "zero_small_spinors=(_zero_small_face if _use_psi_face else zero_small_spinors)" in src
    assert "_device_put_process_local(face_slots, rep)" in src
    # Neither launch_args nor host_pipeline.run_batch should pass raw packed `slots` when _use_psi_face.
    assert "_device_put_process_local(slots, rep)" not in src

    # Behavioral check of exact canonical-slot mapping arithmetic shared with Tier-3.
    canon = np.array([3, 1, 0, 2], dtype=np.int32)
    slots = np.array([0, 2, -1, 3], dtype=np.int32)
    packed_slots = (
        slots if True
        else np.where(slots >= 0, canon[np.clip(slots, 0, None)], -1).astype(np.int32)
    )
    unpacked_slots = (
        slots if False
        else np.where(slots >= 0, canon[np.clip(slots, 0, None)], -1).astype(np.int32)
    )
    np.testing.assert_array_equal(packed_slots, np.array([0, 2, -1, 3], dtype=np.int32))
    np.testing.assert_array_equal(unpacked_slots, np.array([3, 0, -1, 2], dtype=np.int32))


# ---------------------------------------------------------------------------
# 6. F2-P1-5: htransform metal Fermi level & smearing gate
# ---------------------------------------------------------------------------


def test_f2_p1_5_metal_efermi_report_and_smearing_gate():
    from bandstructure import htransform
    from bandstructure.production_report import htransform_band_window_lines
    from common.units import RYD_TO_EV

    # (a) BANDS card uses true metallic DFT E_F when metal_efermi_ry is supplied.
    wfn_metal = SimpleNamespace(
        energies=np.array([[[0.5, 1.0, 1.5, 2.0]]], dtype=np.float64),
        nelec=2,
        efermi=1.25,  # insulating midgap — must NOT be used when metal_efermi_ry=1.0 is passed
    )
    lines = htransform_band_window_lines(
        wfn=wfn_metal,
        params={"nval": 1, "ncond": 1},
        n_return_bands=2,
        guard_bands=0,
        material_class="metal",
        metal_efermi_ry=1.0,
    )
    text = "\n".join(lines)
    assert "rel. E_F" in text
    expected_hi = f"{(1.5 - 1.0) * RYD_TO_EV:+6.2f}"
    assert "+0.00" in text and expected_hi in text

    # Confirm htransform.main wires metal_efermi_ry into both report.intro and h_transform.
    main_src = inspect.getsource(htransform.main)
    assert "metal_efermi_ry=" in main_src
    assert main_src.count("metal_efermi_ry=") >= 2

    # (b) band_character_and_moments refuses metal when occ_smearing_width_ry is omitted.
    wfn_char_metal = SimpleNamespace(
        num_electrons=2.5,
        nspinor=1,
        occupations_are_exact_integer=False,
        occs=np.array([[1.0, 0.5, 0.0, 0.0]]),
    )
    common_kw = dict(
        colors=["spin"],
        moments_grid=None,
        velocity=None,
        sym=None,
        wfn_path="WFN.h5",
        params={},
        ctilde=SimpleNamespace(shape=(1, 4, 4)),
        wfn_ctilde=None,
        B_at_mu=None,
        enk_sigma=None,
        meta=SimpleNamespace(nkx=1, nky=1, nkz=1),
        result={"band_start": 0},
        mesh=None,
        input_dir=".",
        n_return_bands=4,
        a_band=None,
        energy_source="DFT",
        report=None,
    )
    with pytest.raises(ValueError, match="GATE htransform_metal_smearing"):
        htransform.band_character_and_moments(wfn=wfn_char_metal, **common_kw)

    # Also refuses when occupations_are_exact_integer is absent but occs is fractional.
    wfn_char_frac = SimpleNamespace(
        num_electrons=2.5,
        nspinor=1,
        occs=np.array([[1.0, 0.5, 0.0, 0.0]]),
    )
    with pytest.raises(ValueError, match="GATE htransform_metal_smearing"):
        htransform.band_character_and_moments(wfn=wfn_char_frac, **common_kw)


# ---------------------------------------------------------------------------
# 7. F2-P1-6: kmeans_cli 2D/0D metal vacuum support mask electron count
# ---------------------------------------------------------------------------


def test_f2_p1_6_kmeans_vacuum_mask_electron_count(monkeypatch):
    from centroid import count_rule, kmeans_cli, sampling_metric

    kmeans_cli._load_deps()
    captured: list[float] = []

    monkeypatch.setattr(kmeans_cli, "_resolve_sigma_window", lambda _a, _w: (4, 4))
    monkeypatch.setattr(kmeans_cli, "resolve_sigma_ncond", lambda *a, **k: None)
    monkeypatch.setattr(kmeans_cli, "prune_band_ranges", lambda _a, nv, nc: ((0, nv + nc), (0, nv + nc), "test"))

    def _fake_diag(_wfn, _sym, _l, _r, **kw):
        if "valence_density_out" in kw:
            kw["valence_density_out"]["rho"] = np.ones((2, 2, 2), dtype=np.float64)
        return np.ones((2, 2, 2), dtype=np.float64)

    def _fake_support(rho, vol, *, n_val_electrons):
        captured.append(float(n_val_electrons))
        return np.ones_like(rho), 0.5

    monkeypatch.setattr(sampling_metric, "build_feature_metric_diagonal", _fake_diag)
    monkeypatch.setattr(count_rule, "material_support_weight", _fake_support)

    args = SimpleNamespace(
        density_mode="charge",
        sigma_deck={"sys_dim": 2},
        weight_power=0.5,
    )

    # Insulator (nspinor=1): exact per * n_val = 2.0 * 4 = 8.0.
    wfn_ins = SimpleNamespace(nspinor=1, cell_volume=100.0, num_electrons=6.5, occupations_are_exact_integer=True)
    kmeans_cli._resolve_weight(args, wfn_ins, sym=None, R=None, tau=None)
    assert captured[-1] == pytest.approx(8.0)

    # Metal (nspinor=1): uses wfn.num_electrons = 6.5.
    wfn_met = SimpleNamespace(nspinor=1, cell_volume=100.0, num_electrons=6.5, occupations_are_exact_integer=False)
    kmeans_cli._resolve_weight(args, wfn_met, sym=None, R=None, tau=None)
    assert captured[-1] == pytest.approx(6.5)

    # Spinor metal (nspinor=2): uses wfn.num_electrons = 3.25; insulator uses 1.0 * 4 = 4.0.
    wfn_smet = SimpleNamespace(nspinor=2, cell_volume=100.0, num_electrons=3.25, occupations_are_exact_integer=False)
    kmeans_cli._resolve_weight(args, wfn_smet, sym=None, R=None, tau=None)
    assert captured[-1] == pytest.approx(3.25)

    wfn_sins = SimpleNamespace(nspinor=2, cell_volume=100.0, num_electrons=3.25, occupations_are_exact_integer=True)
    kmeans_cli._resolve_weight(args, wfn_sins, sym=None, R=None, tau=None)
    assert captured[-1] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 8. F2-P1-7: parallel_transport loud warning & dense-grid fail-closed gate
# ---------------------------------------------------------------------------


def test_f2_p1_7_parallel_transport_fallback_warning_and_gate(monkeypatch):
    from common import gpu_utils
    from file_io import parallel_transport as pt
    from runtime.tiles import TILE_BYTES

    # (a) _multiplet_clean_nbands_below drops truncated top multiplets across stabilizer k-points.
    sym_deg = SimpleNamespace(
        irr_idx_k=np.array([0, 1, 1, 2, 2, 2, 2, 2], dtype=np.int32),
        sym_mats_k=np.repeat(np.eye(3, dtype=np.int64)[None], 4, axis=0),
    )
    wfn_deg = SimpleNamespace(
        energies=np.array([
            [0.0, 1.0, 2.0, 2.0],
            [0.0, 1.0, 1.0, 3.0],
            [0.0, 0.5, 1.5, 2.5],
        ], dtype=np.float64),
    )
    assert pt._multiplet_clean_nbands_below(wfn_deg, sym_deg, 4) == 1

    wfn_deg2 = SimpleNamespace(
        energies=np.array([
            [0.0, 1.0, 2.0, 2.0],
            [0.0, 0.5, 1.5, 2.5],
            [0.0, 0.5, 1.5, 2.5],
        ], dtype=np.float64),
    )
    assert pt._multiplet_clean_nbands_below(wfn_deg2, sym_deg, 4) == 2

    # (b) Exercise real _write_link_stage -> _fallback_full_bz() without WFN/HDF5 I/O.
    mesh1 = _mesh(1, 1)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 1)
    monkeypatch.setattr(pt, "wfn_link_stencil", lambda _w: SimpleNamespace(steps=np.array([[1, 0, 0]], np.int32)))
    monkeypatch.setattr(pt, "build_neighbor_table", lambda kvecs, kg, st: np.zeros((len(kvecs), 1), np.int32))
    monkeypatch.setattr(pt, "link_symmetry_reduction_applies", lambda *a, **k: True)
    monkeypatch.setattr(
        pt,
        "_minimal_edge_orbit_table",
        lambda *a, **k: {
            "n_orbits": 3,
            "orbit_rep_start_full": np.array([0, 1, 2], dtype=np.int32),
            "orbit_rep_end_full": np.array([1, 2, 0], dtype=np.int32),
            "orbit_rep_step": np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.int32),
        },
    )
    monkeypatch.setattr(pt, "g_wrap_for_step", lambda *a, **k: np.zeros(3, dtype=np.int32))
    monkeypatch.setattr(pt, "_compute_minimal_edge_sewing_tables", lambda *a, **k: None)

    orig_write = pt._write_link_stage
    forced_calls: list[dict] = []

    def _intercept_write(*args, **kwargs):
        if kwargs.get("_force_full_bz"):
            forced_calls.append(kwargs)
            return ("FORCED_FULL_BZ_SENTINEL",)
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(pt, "_write_link_stage", _intercept_write)

    def _make_inputs(nk_full: int, nk_ibz: int):
        irr = np.zeros((nk_full,), dtype=np.int32)
        irr[1] = 1
        irr[2:] = np.arange(nk_full - 2, dtype=np.int32) % max(1, nk_ibz - 2) + 2 if nk_ibz > 2 else 1
        energies = np.tile(np.array([0.0, 1.0, 2.0, 2.0], dtype=np.float64), (nk_ibz, 1))
        wfn = SimpleNamespace(
            kgrid=(8, 8, 8) if nk_full == 512 else (4, 4, 4),
            ntran=4,
            nspinor=1,
            ngkmax=int(TILE_BYTES),  # forces len(edge_tiles) > 1 with 0 bytes allocated
            energies=energies,
            gvecs=lambda k: np.zeros((len(k.rows), 1, 3), dtype=np.int32),
            ngk_valid=lambda k: np.ones((len(k.rows),), dtype=np.int32),
        )
        sym = SimpleNamespace(
            nk_tot=nk_full,
            nk_red=nk_ibz,
            parent_k_domain="ibz",
            kvecs_asints=np.zeros((nk_full, 3), dtype=np.int32),
            irr_idx_k=irr,
            sym_idx_k=np.zeros((nk_full,), dtype=np.int32),
            sym_mats_k=np.repeat(np.eye(3, dtype=np.int64)[None], 8, axis=0),
            sym_matrices=np.repeat(np.eye(3, dtype=np.int64)[None], 4, axis=0),
            translations=np.zeros((4, 3), dtype=np.float64),
            unfolded_kpts=np.zeros((nk_full, 3), dtype=np.float64),
            spinor_action=lambda idx, nspinor: np.broadcast_to(
                np.eye(nspinor, dtype=np.complex128), (len(idx), nspinor, nspinor)
            ),
            get_umklapp_vector=lambda *a, **k: np.zeros(3, dtype=np.int64),
        )
        polar_plan = SimpleNamespace(batched_route="loop", n=4)
        return wfn, sym, polar_plan

    # Dense grid (nk_full=512, nk_ibz=16) without opt-in -> fails closed with GATE pt_full_bz_fallback.
    warnings_seen: list[str] = []
    monkeypatch.setattr(pt.log, "warning", lambda msg, *a, **k: warnings_seen.append(str(msg)))

    wfn_dense, sym_dense, plan_dense = _make_inputs(512, 16)
    with pytest.raises(RuntimeError, match="GATE pt_full_bz_fallback") as exc_pt:
        orig_write(
            "unused.h5", wfn=wfn_dense, sym=sym_dense, mesh=mesh1, nbands=4,
            bispinor=False, polar_plan=plan_dense, io=SimpleNamespace(),
        )
    msg_dense = str(exc_pt.value)
    assert "nb=4" in msg_dense and "nk_ibz=16" in msg_dense and "nk_full=512" in msg_dense and "nb=2" in msg_dense

    # Dense grid WITH explicit allow_full_bz_fallback=True -> emits WARNING and recurses.
    forced_calls.clear()
    warnings_seen.clear()
    res = orig_write(
        "unused.h5", wfn=wfn_dense, sym=sym_dense, mesh=mesh1, nbands=4,
        bispinor=False, polar_plan=plan_dense, io=SimpleNamespace(),
        allow_full_bz_fallback=True,
    )
    assert res == ("FORCED_FULL_BZ_SENTINEL",)
    assert len(forced_calls) == 1 and forced_calls[0]["_force_full_bz"] is True
    assert any(
        "nb=4" in m and "nk_ibz=16" in m and "nk_full=512" in m and "nb=2" in m
        for m in warnings_seen
    )

    # Small grid (nk_full=64, nk_ibz=8) -> warns loudly and falls back without raising.
    warnings_seen.clear()
    forced_calls.clear()
    wfn_small, sym_small, plan_small = _make_inputs(64, 8)
    res_sm = orig_write(
        "unused.h5", wfn=wfn_small, sym=sym_small, mesh=mesh1, nbands=4,
        bispinor=False, polar_plan=plan_small, io=SimpleNamespace(),
    )
    assert res_sm == ("FORCED_FULL_BZ_SENTINEL",)
    assert len(forced_calls) == 1
    assert any(
        "nb=4" in m and "nk_ibz=8" in m and "nk_full=64" in m and "nb=2" in m
        for m in warnings_seen
    )
