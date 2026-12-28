"""Wave 36.5 Echo Closer EC2 pure-CPU unit tests for material, I/O, and PSP gates.

Covers all 7 surgical closure items:
1. ``gw.head_correction.build_S_cart_omega`` metallic WFN refusal (E3-P0-1).
2. ``bse.bse_window.resolve_n_occ``, ``bse.bse_jax``, ``bse.exciton_bands``,
   and ``bse.bse_io.write_eigenvectors_stream`` metallic, deck-parse,
   ``rank0_read_payload``, ``_DipWfnLoader(mesh=...)``, rank-0 ``lorrax_version()``,
   and multi-rank serial-fallback OOM guards (E3-P0-2, E1-P0-2, E2-P1-10, E1-P1-8).
3. ``gw.production_report.band_window_lines`` true metallic QE ``E_F`` vs
   labeled ``midgap`` fallback (E3-P1-3).
4. ``gw.ppm_pipeline._compute_analytic_head_diag`` metallic ``occupation_state``
   support and refusal without occupations (E3-P1-4).
5. ``gw.downfold_run.reconstruct_w0_lr_sidecar`` metallic WFN refusal (E3-P1-5).
6. ``psp.get_dipole_mtxels`` (``bispinor_lift`` propagation, finite-q metal gate,
   ``sym.sym_matrices`` count, invalid ``nband`` gate), ``psp.radial.build_projectors_qe``
   3D ``alphaZ`` failure gate, ``psp.orbital_magnetization`` & ``psp.run_sternheimer``
   metallic WFN gates (E1/E3 P0+P1).
7. ``file_io.bgw_epsmat.midgap_ry`` metallic WFN refusal (E3-P1-8).
"""
from __future__ import annotations

import contextlib
import inspect
import logging
from types import SimpleNamespace as NS

import runtime  # noqa: F401
import h5py
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. gw.head_correction.build_S_cart_omega (E3-P0-1)
# ---------------------------------------------------------------------------


def test_head_build_s_cart_omega_refuses_metal_wfn():
    """build_S_cart_omega must fail closed on metallic WFNs before reading dipole.h5."""
    from gw.head_correction import build_S_cart_omega

    metal_wfn = NS(occupations_are_exact_integer=False, nelec=4)
    with pytest.raises(ValueError, match="GATE head_s_tensor_metal_unsupported"):
        build_S_cart_omega(
            metal_wfn,
            NS(nk_tot=1),
            NS(nb_sigma=4),
            {},
            "unused_dipole.h5",
            0.0,
        )

    insul_wfn = NS(occupations_are_exact_integer=True, nelec=4)
    with pytest.raises(ValueError, match=r"params\['_mesh'\]"):
        build_S_cart_omega(
            insul_wfn,
            NS(nk_tot=1),
            NS(nb_sigma=4),
            {},
            "unused_dipole.h5",
            0.0,
        )


# ---------------------------------------------------------------------------
# 2a. bse.bse_window.resolve_n_occ (E3-P0-2)
# ---------------------------------------------------------------------------


def test_resolve_n_occ_refuses_metal_wfn_even_with_explicit_n_occ(tmp_path, monkeypatch):
    """resolve_n_occ checks refuse_metallic_bse_wfn before returning explicit n_occ."""
    import wfn_loader
    from bse.bse_window import resolve_n_occ

    enk = np.array([[-1.0, -0.5, 0.5, 1.0]], dtype=np.float64)

    # Case A: explicit wfn + explicit n_occ -> refuses metallic WFN.
    metal_wfn = NS(occupations_are_exact_integer=False, nelec=2)
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        resolve_n_occ(enk, n_occ=2, wfn=metal_wfn)

    # Case B: wfn=None, input_file points to an existing WFN path on disk -> refuses metal.
    dummy_wfn = tmp_path / "WFN_metal.h5"
    dummy_wfn.write_bytes(b"placeholder")
    deck = tmp_path / "cohsex.in"
    deck.write_text(f"[cohsex]\nwfn_file = {dummy_wfn.name}\n", encoding="utf-8")

    class _FakeMetalLoader:
        def __init__(self, path, mesh=None):
            self.path = path
            self.occupations_are_exact_integer = False
            self.nelec = 2

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeMetalLoader)
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        resolve_n_occ(enk, n_occ=2, input_file=str(deck))

    # Case C: insulating WFN on disk with explicit n_occ -> returns explicit n_occ.
    class _FakeInsulLoader(_FakeMetalLoader):
        def __init__(self, path, mesh=None):
            super().__init__(path, mesh=mesh)
            self.occupations_are_exact_integer = True
            self.nelec = 3

    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeInsulLoader)
    assert resolve_n_occ(enk, n_occ=2, input_file=str(deck)) == 2

    # Case D: mock tests with non-existent dummy WFN path or non-existent deck stay clean.
    deck_missing_wfn = tmp_path / "missing_wfn.in"
    deck_missing_wfn.write_text("[cohsex]\nwfn_file = does_not_exist.h5\n", encoding="utf-8")
    assert resolve_n_occ(enk, n_occ=2, input_file=str(deck_missing_wfn)) == 2
    assert resolve_n_occ(enk, n_occ=2, input_file=str(tmp_path / "absent.in")) == 2


# ---------------------------------------------------------------------------
# 2b. bse.bse_jax metallic gate & deck_params re-raise (E3-P0-2, E2-P1-10)
# ---------------------------------------------------------------------------


def test_bse_jax_report_environment_body_refuses_metal_and_reraises_deck_errors(
    tmp_path, monkeypatch, caplog,
):
    """bse_jax refuses metallic WFNs and stops swallowing DeckError/GATE parse failures."""
    from bse import bse_jax
    from bse.bse_deck import DeckError

    closed = []

    class _FakeWfn:
        def __init__(self, path, mesh=None, *, is_metal=True):
            self.path = path
            self.mesh = mesh
            self.occupations_are_exact_integer = not is_metal

        def symmetry(self):
            return NS(nk_red=1, nk_tot=1)

        def close(self):
            closed.append(self.path)

    monkeypatch.setattr(bse_jax, "RUNTIME", NS(mesh=None))
    monkeypatch.setattr(bse_jax, "_wfn_path_from_deck", lambda _p: "/fake/WFN.h5")

    args = NS(input=str(tmp_path / "bse.in"))
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        bse_jax._report_environment_body(
            NS(), args, np, None, None,
            lambda path, mesh=None: _FakeWfn(path, mesh=mesh, is_metal=True),
        )
    assert closed == ["/fake/WFN.h5"]

    # Existing deck on disk with invalid key must raise DeckError, never swallow into {}.
    bad_deck = tmp_path / "bad_bse.in"
    bad_deck.write_text("[cohsex]\nunknown_ec2_key = 1\n", encoding="utf-8")
    closed.clear()
    with pytest.raises(DeckError):
        bse_jax._report_environment_body(
            NS(), NS(input=str(bad_deck)), np, None, None,
            lambda path, mesh=None: _FakeWfn(path, mesh=mesh, is_metal=False),
        )
    assert closed == ["/fake/WFN.h5"]

    # _bse_stages re-raises DeckError and GATE errors, warns on missing file fallback.
    monkeypatch.setattr(
        bse_jax, "deck_params",
        lambda _p: (_ for _ in ()).throw(DeckError("bad deck key")),
    )
    with pytest.raises(DeckError, match="bad deck key"):
        bse_jax._bse_stages(NS(input=str(bad_deck), tda=True))

    monkeypatch.setattr(
        bse_jax, "deck_params",
        lambda _p: (_ for _ in ()).throw(RuntimeError("GATE deck_gate_test: boom")),
    )
    with pytest.raises(RuntimeError, match="GATE deck_gate_test"):
        bse_jax._bse_stages(NS(input=str(bad_deck), tda=True))

    monkeypatch.setattr(
        bse_jax, "deck_params",
        lambda _p: (_ for _ in ()).throw(FileNotFoundError("no such deck")),
    )
    with caplog.at_level(logging.WARNING, logger="bse.bse_jax"):
        stages = bse_jax._bse_stages(NS(input=str(tmp_path / "missing.in"), tda=True))
    assert stages[0][0] == "read inputs & assemble matvec"
    assert any("using empty deck defaults" in rec.message for rec in caplog.records)

    # strict_existing re-raises even non-ValueError failures when input file exists on disk.
    monkeypatch.setattr(
        bse_jax, "deck_params",
        lambda _p: (_ for _ in ()).throw(OSError("corrupt existing deck")),
    )
    with pytest.raises(OSError, match="corrupt existing deck"):
        bse_jax._read_deck_params_or_empty(
            str(bad_deck), where="test", strict_existing=True,
        )


# ---------------------------------------------------------------------------
# 2c. bse.exciton_bands gates, mesh, rank0_read_payload, rank-0 version log
# ---------------------------------------------------------------------------


def test_exciton_bands_metal_gate_mesh_rank0_probes_and_cert_version(tmp_path, monkeypatch):
    """exciton_bands refuses metals, passes mesh to _DipWfnLoader, uses rank0_read_payload,
    and guards lorrax_version() on rank 0."""
    import wfn_loader
    from bse import bse_io, bse_window, exciton_bands as exb
    from file_io import commit_state, dipole as dipole_mod, isdf_header, mf_header

    # 1. _enter_exb_wfn refuses metallic WFN and closes via ExitStack.
    exited = []

    class _MetalCtx:
        occupations_are_exact_integer = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            exited.append(True)
            return False

    ht_stub = NS(setup_wfn_and_sym=lambda path, mesh_xy=None: (_MetalCtx(), NS()))
    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        with contextlib.ExitStack() as stack:
            exb._enter_exb_wfn(stack, ht_stub, "WFN.h5", mesh_xy=NS())
    assert exited == [True]

    # 2. build_head_dipole_operand passes mesh=mesh_xy to _DipWfnLoader.
    sentinel_mesh = NS(tag="mesh_xy_sentinel")
    seen_loads = []

    class _StopAfterAuth(Exception):
        pass

    class _CapWfnLoader:
        def __init__(self, path, mesh=None):
            seen_loads.append((path, mesh))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bse_io, "resolve_n_occ", lambda *_a, **_kw: 2)
    monkeypatch.setattr(bse_window, "_parse_wfn_path", lambda _p: "/fake/WFN.h5")
    monkeypatch.setattr(wfn_loader, "WfnLoader", _CapWfnLoader)
    monkeypatch.setattr(
        dipole_mod, "authenticate_dipole_h5",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterAuth()),
    )
    with pytest.raises(_StopAfterAuth):
        exb.build_head_dipole_operand(
            NS(dipole="/fake/dipole.h5", input="/fake/deck.in"),
            nk=4, nc_pad=2, nv_pad=2, n_val=2, n_cond=2,
            mesh_xy=sentinel_mesh,
        )
    assert seen_loads == [("/fake/WFN.h5", sentinel_mesh)]

    # 3. resolve_isdf_basis routes HDF5 receipt & WFN fft_grid probes via rank0_read_payload.
    cent_f = tmp_path / "centroids.txt"
    cent_f.write_text("# lattice 4 4 4\n0 0 0\n1 0 0\n", encoding="utf-8")
    from file_io.centroids import read_centroid_table
    from file_io.wfn_basis import centroid_table_md5
    _, idx_n, lat_n, _ = read_centroid_table(str(cent_f), (4, 4, 4))
    good_md5 = centroid_table_md5(idx_n, lat_n, (4, 4, 4))

    r_h5 = tmp_path / "restart.h5"
    with h5py.File(r_h5, "w") as fh:
        fh.attrs["centroids_charge_md5"] = good_md5
    wfn_dummy = tmp_path / "WFN.h5"
    wfn_dummy.write_bytes(b"placeholder")

    recorded_stages = []

    def _spy_rank0_read(path, *, stage, read, mesh=None):
        recorded_stages.append(stage)
        return read()

    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_rank0_read)
    monkeypatch.setattr(mf_header, "read_mf_header", lambda _p: NS(fft_grid=(4, 4, 4)))
    out_path, keep_idx = exb.resolve_isdf_basis(
        str(r_h5),
        {"centroids_file": str(cent_f), "wfn_file": str(wfn_dummy)},
        str(tmp_path / "bse.in"),
        n_rmu_bundle=2,
        fft_grid=None,
    )
    assert out_path == str(cent_f)
    assert keep_idx is None
    assert "exciton_bands.resolve_isdf_basis.receipt" in recorded_stages
    assert "exciton_bands.resolve_isdf_basis.wfn_fft_grid" in recorded_stages

    # 4. require_zeta_for_interp routes V_qmunu IBZ check through rank0_read_payload.
    recorded_stages.clear()
    monkeypatch.setattr(
        isdf_header, "read_zeta_storage_metadata",
        lambda _p: {"kgrid": (2, 2, 1), "complete": True, "layout": "G_flat", "n_q": 2},
    )

    def _non_rank0_rank0_read(path, *, stage, read, mesh=None):
        recorded_stages.append(stage)
        # Simulate rank 1: return broadcast True without ever touching disk.
        return True

    monkeypatch.setattr(commit_state, "rank0_read_payload", _non_rank0_rank0_read)
    zeta_out = exb.require_zeta_for_interp(str(tmp_path / "nonexistent_restart.h5"), "interp", (2, 2, 1))
    assert zeta_out.endswith(("zeta.h5", "zeta_q.h5"))
    assert "exciton_bands.restart.ibz_v_ok" in recorded_stages

    # 5. _log_cert_stamp skips lorrax_version() on non-zero rank and calls it on rank 0.
    logs = []
    args_cert = NS(cert_grade="reference", refit_window="bse", out_prefix="exb")
    exb._load_deps()
    monkeypatch.setattr(exb, "jax", NS(process_index=lambda: 1))
    monkeypatch.setattr(
        exb, "lorrax_version",
        lambda: (_ for _ in ()).throw(AssertionError("lorrax_version called on rank 1")),
    )
    exb._log_cert_stamp(args_cert, [(0, (0, 0, 0), 0.1)], 0.1, log=logs.append)
    assert logs == []

    monkeypatch.setattr(exb, "jax", NS(process_index=lambda: 0))
    monkeypatch.setattr(exb, "lorrax_version", lambda: "test-ver-ec2")
    exb._log_cert_stamp(args_cert, [(0, (0, 0, 0), 0.1)], 0.1, log=logs.append)
    assert len(logs) == 1 and "LORRAX test-ver-ec2" in logs[0]


# ---------------------------------------------------------------------------
# 2d. bse.bse_io.write_eigenvectors_stream serial fallback OOM guard (E1-P0-2)
# ---------------------------------------------------------------------------


def test_bse_io_write_eigenvectors_stream_serial_fallback_oom_guard(monkeypatch, caplog):
    """Multi-rank serial fallback refuses > 256 MiB/state and warns on smaller states."""
    from bse import bse_io

    monkeypatch.setattr(bse_io, "_can_use_slab_io", lambda _e, _m: (False, None))
    monkeypatch.setattr(bse_io, "process_count", lambda: 4)

    # TDA: 16 * 1024 * 128 * 129 = 270,532,608 > 256 MiB -> RuntimeError GATE.
    with pytest.raises(RuntimeError, match="GATE bse_eigenvectors_serial_fallback_oom"):
        bse_io.write_eigenvectors_stream(
            "eigs.h5", np.zeros(1), np.zeros((1, 1, 1, 1)),
            n_val=129, n_cond=128, nkx=16, nky=16, nkz=4, n_write=1, use_tda=True,
        )

    # Full BSE (2x factor): 16 * 1024 * 128 * 65 * 2 = 272,629,760 > 256 MiB -> RuntimeError GATE.
    with pytest.raises(RuntimeError, match="GATE bse_eigenvectors_serial_fallback_oom"):
        bse_io.write_eigenvectors_stream(
            "eigs.h5", np.zeros(1), np.zeros((1, 2, 1, 1, 1)),
            n_val=65, n_cond=128, nkx=16, nky=16, nkz=4, n_write=1, use_tda=False,
        )

    # Small state (<= 256 MiB): logs warning and delegates to serial writer.
    called = []
    monkeypatch.setattr(
        bse_io, "_write_eigenvectors_serial",
        lambda *a, **kw: called.append(a[0]) or "serial_ok",
    )
    with caplog.at_level(logging.WARNING, logger="bse.bse_io"):
        res = bse_io.write_eigenvectors_stream(
            "eigs_small.h5", np.zeros(1), np.zeros((1, 2, 2, 2)),
            n_val=2, n_cond=2, nkx=2, nky=2, nkz=1, n_write=1, use_tda=True,
        )
    assert res == "serial_ok"
    assert called == ["eigs_small.h5"]
    assert any("falling back to serial rank-0 gather" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. gw.production_report.band_window_lines metallic E_F (E3-P1-3)
# ---------------------------------------------------------------------------


def test_production_report_band_window_lines_metal_efermi(tmp_path):
    """Metal BANDS card resolves QE DFT E_F (Ry -> eV) and labels fallback 'midgap'."""
    from common.units import RYD_TO_EV
    from gw.production_report import band_window_lines

    xml_path = tmp_path / "data-file-schema.xml"
    # QE fermi_energy is in Hartree: 0.5 Ha = 1.0 Ry = 13.605698 eV.
    xml_path.write_text(
        "<qes><output><band_structure><fermi_energy>0.5</fermi_energy>"
        "</band_structure></output></qes>",
        encoding="utf-8",
    )
    bs = NS(b0=0, b1=0, b2=2, b3=4, b4=4, b4_logical=4, b4_chi=4, b4_sigma=4)
    # Bands at [0.0, 1.0, 2.0, 3.0] Ry: relative to E_F = 1.0 Ry, occupied [0, 2) spans [-13.61, +0.00] eV.
    energies = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float64)

    wfn_with_xml = NS(
        energies=energies,
        efermi=0.0,  # deliberately bogus midgap to prove QE E_F is used instead
        resolve_qe_symmetry=lambda: NS(schema_path=str(xml_path)),
    )
    lines_ef = band_window_lines(bs, ((0, 4), (0, 4)), wfn=wfn_with_xml, material_class="metal")
    text_ef = "\n".join(lines_ef)
    assert "rel. E_F" in text_ef
    assert f"{-1.0 * RYD_TO_EV:+.2f}" in text_ef

    # Without QE schema, fall back to wfn.efermi explicitly labeled 'midgap'.
    wfn_no_xml = NS(
        energies=energies,
        efermi=0.25,
        resolve_qe_symmetry=lambda: None,
    )
    lines_mg = band_window_lines(bs, ((0, 4), (0, 4)), wfn=wfn_no_xml, material_class="metal")
    text_mg = "\n".join(lines_mg)
    assert "rel. midgap" in text_mg
    assert "rel. E_F" not in text_mg


# ---------------------------------------------------------------------------
# 4. gw.ppm_pipeline._compute_analytic_head_diag metallic occupations (E3-P1-4)
# ---------------------------------------------------------------------------


def test_ppm_pipeline_analytic_head_diag_metal_gate_and_occupation_state(monkeypatch):
    """_compute_analytic_head_diag requires occupation_state on metals and threads mu_ry/f_kn."""
    from gw import ppm_pipeline as pp

    enk_sigma = np.array([[-0.2, 0.1, 0.4, 0.9], [-0.1, 0.2, 0.5, 1.0]], dtype=np.float64)
    monkeypatch.setattr(pp, "get_enk_bandrange", lambda *_a, **_kw: (enk_sigma, None))

    head_gn = NS(R_h=0.05, omega_h=0.8)
    config = NS(omega_grid_ry=np.array([-0.5, 0.0, 0.5], dtype=np.float64))
    band_slices = NS(sigma_range=(0, 4))
    meta = NS(nspinor=1, cell_volume=100.0, nk_tot=2, nb_sigma=4, nelec=2)
    metal_wfn = NS(occupations_are_exact_integer=False, efermi=0.0)

    # Without occupation_state on metallic WFN -> refuse.
    with pytest.raises(ValueError, match="GATE ppm_head_metal_needs_occupations"):
        pp._compute_analytic_head_diag(
            head_gn, config=config, band_slices=band_slices,
            wfn=metal_wfn, sym=NS(), meta=meta, print_fn=lambda *_a, **_k: None,
            iteration_head=None, occupation_state=None,
        )

    # With occupation_state -> uses mu_ry and f_kn (sliced to sigma band count).
    f_kn_wide = np.array(
        [[1.0, 0.65, 0.15, 0.0, 0.0, 0.0],
         [1.0, 0.35, 0.05, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    occ_state = NS(mu_ry=0.42, f_kn=f_kn_wide)
    head_diag = pp._compute_analytic_head_diag(
        head_gn, config=config, band_slices=band_slices,
        wfn=metal_wfn, sym=NS(), meta=meta, print_fn=lambda *_a, **_k: None,
        iteration_head=None, occupation_state=occ_state,
    )
    assert head_diag.efermi_ry == pytest.approx(0.42)
    assert np.allclose(head_diag.occupations, f_kn_wide[:, :4])

    # Confirm compute_ppm_sigma_pipeline threads occupation_state into _compute_analytic_head_diag.
    src = inspect.getsource(pp.compute_ppm_sigma_pipeline)
    assert "occupation_state=occupation_state" in src


# ---------------------------------------------------------------------------
# 5. gw.downfold_run.reconstruct_w0_lr_sidecar metallic gate (E3-P1-5)
# ---------------------------------------------------------------------------


def test_downfold_reconstruct_w0_lr_refuses_metal_wfn(monkeypatch):
    """reconstruct_w0_lr_sidecar refuses metallic WFN right after opening and closes handle."""
    import wfn_loader
    from gw import downfold_run as dr, gw_config
    from runtime import padding

    closed = []

    class _MetalWfn:
        def __init__(self, path, mesh=None):
            self.path = path
            self.occupations_are_exact_integer = False

        def close(self):
            closed.append(self.path)

    dr._load_deps()
    monkeypatch.setattr(dr, "resolve_restart_file", lambda p, mesh=None: p)
    monkeypatch.setattr(
        dr, "read_downfold_geometry",
        lambda _src, mesh=None: {
            "n_rmu_logical": 4,
            "kgrid": (1, 1, 1),
            "nb": 4,
            "nspinor": 1,
            "parent_k_rows": np.array([0], dtype=np.int64),
            "v_q_storage": "full",
            "nq_disk": 1,
        },
    )
    monkeypatch.setattr(dr, "read_interaction_orbits", lambda *_a, **_kw: None)
    monkeypatch.setattr(padding, "padded_mu_extent", lambda n, _m: n)
    monkeypatch.setattr(
        gw_config.LorraxConfig, "from_input_file",
        classmethod(lambda cls, _p: NS(
            paths=NS(wfn_file="/fake/metal_WFN.h5"),
            sys_dim=3,
            screening=NS(w_band_tail=False),
        )),
    )
    monkeypatch.setattr(wfn_loader, "WfnLoader", _MetalWfn)

    with pytest.raises(ValueError, match="GATE bse_metal_unsupported"):
        dr.reconstruct_w0_lr_sidecar("parent.h5", "parent.in", "out_lr.h5", mesh_xy=None)
    assert closed == ["/fake/metal_WFN.h5"]


# ---------------------------------------------------------------------------
# 6. PSP gates: get_dipole_mtxels, build_projectors_qe, orbital_magnetization, run_sternheimer
# ---------------------------------------------------------------------------


def test_dipole_bispinor_lift_propagated_to_all_three_wfn_loads(monkeypatch):
    """stream_q0_dipole_to_h5, _run_capped_pt_velocity, and _run_analytic_q0_stage pass bispinor_lift."""
    from common import gpu_utils
    from psp import get_dipole_mtxels as gd

    gd._load_deps()
    assert gd._resolve_dipole_bispinor_lift(True, None) == "raw"
    assert gd._resolve_dipole_bispinor_lift(False, None) is None
    assert gd._resolve_dipole_bispinor_lift(True, "large") == "large"

    class _StopAtLoad(Exception):
        pass

    recorded = []

    class _CapWfn:
        ngkmax = 4
        cell_volume = 100.0

        def load(self, *, bands, k, sharding, bispinor=False, bispinor_lift=None):
            recorded.append((bispinor, bispinor_lift))
            raise _StopAtLoad()

    class _DummyWriter:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    gtab = NS(kvecs=np.zeros((1, 3), dtype=np.float64), gvecs=np.zeros((1, 4, 3)), mask=np.ones((1, 4)))
    sym = NS(nk_tot=1)
    meta = NS(nspinor=4, fft_grid=(4, 4, 4))
    mesh = NS(size=1)

    monkeypatch.setattr(gd, "_load_deps", lambda: None)
    monkeypatch.setattr(gd, "_dipole_wedge_spec", lambda _w, _s: ("ibz", None, None))
    monkeypatch.setattr(gd, "DipoleSlabWriter", _DummyWriter)
    monkeypatch.setattr(gd, "band_sphere_spec", lambda: None)
    monkeypatch.setattr(gd, "padded_gvectors", lambda _w, k=None: gtab)
    monkeypatch.setattr(gd, "should_stream_dipole_k", lambda *a, **kw: False)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 1e9)

    # Site 1: stream_q0_dipole_to_h5
    recorded.clear()
    with pytest.raises(_StopAtLoad):
        gd.stream_q0_dipole_to_h5(
            "out.h5", wfn=_CapWfn(), sym=sym, meta=meta, mesh=mesh,
            nb=2, bispinor=True, vnl_setup=None, hubbard_setup=None, skip_vnl=True,
            gtab_file=gtab, band_energies=np.zeros((1, 2)), attrs={}, k_tile=1,
        )
    assert recorded == [(True, "raw")]

    # Site 2: _run_capped_pt_velocity
    recorded.clear()
    with pytest.raises(_StopAtLoad):
        gd._run_capped_pt_velocity(
            NS(skip_vnl=True, parallel_transport_rcond=1e-12),
            wfn=_CapWfn(), sym=sym, meta=meta, mesh=mesh,
            pt_sweep_bands=2, bispinor=True, vnl_setup=None,
            hubbard_setup=None, hubbard_stamp=None, wfn_path="WFN.h5",
            gtab_file=gtab,
        )
    assert recorded == [(True, "raw")]

    # Site 3: _run_analytic_q0_stage (monolithic branch)
    recorded.clear()
    with pytest.raises(_StopAtLoad):
        gd._run_analytic_q0_stage(
            NS(parallel_transport_out=None, with_finite_q=False, skip_vnl=True),
            out_path="out.h5", wfn=_CapWfn(), sym=sym, meta=meta, mesh=mesh,
            nb=2, head_nbands=2, dipole_nb_rows=2,
            pt_sweep_bands=2, pt_head_bands=2, bispinor=True,
            vnl_setup=None, hubbard_setup=None, hubbard_stamp=None,
            wfn_path="WFN.h5", band_energies=np.zeros((1, 2)),
            dipole_attrs={}, params={}, pt_capture=None,
        )
    assert recorded == [(True, "raw")]


def test_dipole_compute_finite_q_metal_gate_and_sym_matrices_count(monkeypatch):
    """compute_finite_q_mtxels refuses metals and sizes symmetry tables from sym.sym_matrices."""
    import jax.numpy as jnp
    from psp import get_dipole_mtxels as gd

    gd._load_deps()
    monkeypatch.setattr(gd, "_load_deps", lambda: None)

    # 1. Metallic WFN refusal.
    metal_wfn = NS(occupations_are_exact_integer=False, nelec=2)
    with pytest.raises(ValueError, match="GATE dipole_finite_q_metal_unsupported"):
        gd.compute_finite_q_mtxels(
            metal_wfn, NS(nk_tot=1), NS(nspinor=1), None, None,
            nb=4, bispinor=False, iq_list=[0], nv_block=1, nc_block=1,
        )

    # 2. Star-wedge branch uses sym.sym_matrices.shape[0] (2), NOT wfn.ntran (48).
    class _StopAfterSpinor(Exception):
        pass

    seen_spinor_len = []
    nk, nb, ns, ng = 2, 2, 1, 4
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    gvecs = np.zeros((ng, 3), dtype=np.int32)
    gtab_w = NS(
        kvecs=kpts[:1],
        gvecs=[gvecs],
        ngk=[ng],
        at=lambda i: (gvecs, np.ones(ng, dtype=np.float64)),
    )

    class _FakeWfn:
        occupations_are_exact_integer = True
        kpoints = kpts
        bvec = np.eye(3, dtype=np.float64)
        blat = 1.0
        nelec = 1
        ntran = 48  # deliberately larger than filtered sym.sym_matrices (2)

        def load_process_local(self, *, bands, k, bispinor=False, bispinor_lift=None):
            return jnp.ones((1, bands[1] - bands[0], ns, ng), dtype=jnp.complex128)

    def _capture_spinor_action(indices, *, nspinor=1):
        seen_spinor_len.append(len(indices))
        raise _StopAfterSpinor()

    sym = NS(
        nk_tot=nk,
        nk_red=1,
        unfolded_kpts=kpts,
        irr_idx_k=np.array([0, 0], dtype=np.int32),
        sym_idx_k=np.array([0, 1], dtype=np.int32),
        sym_matrices=np.stack([np.eye(3, dtype=np.int32)] * 2, axis=0),
        sym_mats_k=np.stack([np.eye(3, dtype=np.int64)] * 4, axis=0),
        translations=np.zeros((2, 3), dtype=np.float64),
        kq_map=np.array([[0], [1]], dtype=np.int32),
        spinor_action=_capture_spinor_action,
    )
    monkeypatch.setattr(
        gd, "_dipole_wedge_spec",
        lambda _w, _s: ("ibz", NS(take=np.array([0, 0])), np.array([0], dtype=np.int32)),
    )
    monkeypatch.setattr(gd, "padded_gvectors", lambda _w, k=None: gtab_w)
    monkeypatch.setattr(gd, "finite_q_k_tile", lambda *_a, **_kw: 1)

    with pytest.raises(_StopAfterSpinor):
        gd.compute_finite_q_mtxels(
            _FakeWfn(), sym, NS(nspinor=ns), None, None,
            nb=nb, bispinor=False, iq_list=[0], nv_block=1, nc_block=1,
        )
    assert seen_spinor_len == [4]  # 2 * sym.sym_matrices.shape[0], not 2 * 48


def test_dipole_main_refuses_invalid_nband(tmp_path, monkeypatch):
    """get_dipole_mtxels.main raises GATE dipole_nband_invalid on non-integer nband."""
    from gw.gw_config import _DECK_NAMED_KEYS, LorraxConfig
    from psp import get_dipole_mtxels as gd

    gd._load_deps()

    @contextlib.contextmanager
    def _fake_session(_report_path):
        yield NS(
            report=NS(begin=lambda **_kw: None, devices=lambda **_kw: None),
            debug=lambda *_a, **_kw: None,
        )

    class _FakeWfn:
        nbands = 8
        nelec = 4

        def symmetry(self):
            return NS(nk_tot=1)

        def close(self):
            pass

    args = NS(
        input=str(tmp_path / "cohsex.in"),
        out=str(tmp_path / "dipole.h5"),
        report_file=None,
        with_finite_q=False,
        skip_vnl=True,
    )
    monkeypatch.setattr(gd, "parse_args", lambda _argv: (None, args))
    monkeypatch.setattr(gd, "_open_session", _fake_session)
    monkeypatch.setattr(
        gd, "read_cohsex_input",
        lambda _p: {
            _DECK_NAMED_KEYS: {"number_bands_protected", "number_bands"},
            "wfn_file": "WFN.h5",
            "nband": "not_an_int",
        },
    )
    monkeypatch.setattr(gd, "WfnLoader", lambda _p, mesh=None: _FakeWfn())
    monkeypatch.setattr(gd, "RUNTIME", NS(mesh=None))
    monkeypatch.setattr(
        LorraxConfig, "from_input_file",
        classmethod(lambda cls, *_a, **_kw: NS(with_band_request=lambda _w: NS(nval=2, ncond=2))),
    )

    with pytest.raises(ValueError, match="GATE dipole_nband_invalid"):
        gd.main(["-i", str(tmp_path / "cohsex.in")])


def test_build_ionic_and_core_3d_alphaz_failure_raises_gate(monkeypatch):
    """3D alphaZ computation errors in build_ionic_and_core must not be swallowed."""
    from psp import ionic_gspace as ig, radial_tables as rtab
    from psp.species import SpeciesData

    r = np.linspace(0.01, 2.0, 16)
    rab = np.full_like(r, r[1] - r[0])
    sp = SpeciesData(
        element="Si", z_valence=4.0, z_atomic=14,
        r=r, rab=rab, vloc_r=-4.0 / r, rho_core_r=np.zeros_like(r), has_nlcc=False,
        n_proj=0, beta_r=np.zeros((0, len(r))), proj_l=np.zeros(0, dtype=np.int32),
        dij=np.zeros((0, 0)), kkbeta=len(r),
    )
    wfn = NS(
        cell_volume=100.0,
        bvec=np.eye(3, dtype=np.float64),
        blat=1.0,
        atom_types=np.array([14], dtype=np.int32),
        atom_crys=np.zeros((1, 3), dtype=np.float64),
    )
    orig_scheme = rtab.qe_vloc_radial_scheme
    calls = {"n": 0}

    def _fail_on_alphaz(_r, _rab):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise ValueError("synthetic radial error")
        return orig_scheme(_r, _rab)

    monkeypatch.setattr(rtab, "qe_vloc_radial_scheme", _fail_on_alphaz)
    with pytest.raises(RuntimeError, match="GATE vloc_alphaz_failed: synthetic radial error"):
        ig.build_ionic_and_core(
            wfn, {}, (4, 4, 4), truncation_2d=False, need_core=False, species_list=[sp],
        )


def test_orbital_magnetization_and_run_sternheimer_refuse_metal_wfn(tmp_path, monkeypatch):
    """orbital_magnetization.main and run_sternheimer refuse metallic WFNs immediately."""
    import runtime as rt_mod
    from psp import orbital_magnetization as om, run_sternheimer as rs

    om_closed = []

    class _MetalOmWfn:
        def __init__(self, path, mesh=None):
            self.path = path
            self.occupations_are_exact_integer = False

        def close(self):
            om_closed.append(self.path)

    monkeypatch.setattr(rt_mod, "initialize_communicator_stack", lambda: NS(mesh=None))
    monkeypatch.setattr(om, "WfnLoader", _MetalOmWfn)
    with pytest.raises(ValueError, match="GATE orbital_magnetization_metal_unsupported"):
        om.main(["--wfn", str(tmp_path / "WFN_metal.h5")])
    assert len(om_closed) == 1

    rs_closed = []

    class _MetalRsWfn:
        def __init__(self, path):
            self.path = path
            self.occupations_are_exact_integer = False

        def close(self):
            rs_closed.append(self.path)

    monkeypatch.setattr(rs, "WfnLoader", _MetalRsWfn)
    with pytest.raises(ValueError, match="GATE run_sternheimer_metal_unsupported"):
        rs.run_sternheimer(str(tmp_path / "WFN_metal.h5"), str(tmp_path), verbose=False)
    assert len(rs_closed) == 1


# ---------------------------------------------------------------------------
# 7. file_io.bgw_epsmat.midgap_ry metallic gate (E3-P1-8)
# ---------------------------------------------------------------------------


def test_bgw_epsmat_midgap_ry_refuses_metal_and_allows_insulator(tmp_path):
    """midgap_ry rejects fractional or k-varying-ifmax metallic WFNs and accepts insulators."""
    from file_io.bgw_epsmat import midgap_ry

    def _write_wfn(name, *, el, ifmax, occ=None):
        path = tmp_path / name
        with h5py.File(path, "w") as f:
            kp = f.create_group("mf_header/kpoints")
            kp["el"] = np.asarray(el, dtype=np.float64)
            kp["ifmax"] = np.asarray(ifmax, dtype=np.int32)
            if occ is not None:
                kp["occ"] = np.asarray(occ, dtype=np.float64)
        return str(path)

    el_2k = np.array([[[-1.0, -0.2, 0.6, 1.4], [-0.8, 0.0, 0.8, 1.6]]])

    # 1. Fractional occupations -> metal refusal.
    metal_frac = _write_wfn(
        "metal_frac.h5",
        el=el_2k,
        ifmax=[[2, 2]],
        occ=[[[1.0, 0.6, 0.4, 0.0], [1.0, 0.5, 0.5, 0.0]]],
    )
    with pytest.raises(ValueError, match="GATE bgw_epsmat_midgap_metal"):
        midgap_ry(metal_frac, nband=4)

    # 2. Integer occupations with k-varying ifmax (zero-T semimetal) -> metal refusal.
    metal_semi = _write_wfn(
        "metal_semi.h5",
        el=el_2k,
        ifmax=[[1, 2]],
        occ=[[[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]],
    )
    with pytest.raises(ValueError, match="GATE bgw_epsmat_midgap_metal"):
        midgap_ry(metal_semi, nband=4)

    # 3. Insulator with explicit occ -> exact midgap: VBM=0.0, CBM=0.6 => 0.3 Ry.
    insul = _write_wfn(
        "insul.h5",
        el=el_2k,
        ifmax=[[2, 2]],
        occ=[[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]],
    )
    assert midgap_ry(insul, nband=4) == pytest.approx(0.3)

    # 4. Legacy minimal fixture without mf_header/kpoints/occ -> still works.
    legacy = _write_wfn("legacy.h5", el=el_2k, ifmax=[[2, 2]], occ=None)
    assert midgap_ry(legacy, nband=4) == pytest.approx(0.3)
