"""Regression tests for LORRAX 1.0 CLI cleanup, exports, peak-gather, kgrid_fine, and 5 error rewrites."""
from __future__ import annotations

import json
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest


def _fake_runtime(process_count: int = 1):
    return NS(
        process_index=0,
        process_count=process_count,
        n_devices=process_count,
        mesh=NS(shape={"x": 1, "y": 1}, size=1, axis_names=("x", "y")),
        facts={
            "process_count": process_count,
            "n_nodes": 1,
            "n_devices": process_count,
            "n_local_devices": 1,
            "device_kind": "CPU",
            "backend": "cpu",
            "elapsed": {"total": 0.05},
        },
    )


# ---------------------------------------------------------------------------
# 1. epsmat_cli & bsemat_cli RunSession / ProductionReport + no stray JSON
# ---------------------------------------------------------------------------

def test_epsmat_cli_print_schema_and_run_session_no_stray_json(tmp_path, monkeypatch, capsys):
    from common import collectives, timing
    from gw import epsmat_cli, epsmat_export

    # --print-schema writes cleanly via print() (no logger prefixing)
    assert epsmat_cli.main(["--print-schema"]) == 0
    schema_out = capsys.readouterr().out
    assert "[epsmat]" in schema_out
    assert "mode" in schema_out and "source_restart" in schema_out and "rcond" in schema_out
    assert "INFO" not in schema_out and "gw.epsmat_cli" not in schema_out

    out_dir = tmp_path / "eps_out"
    out_dir.mkdir()
    parent_in = tmp_path / "lorrax.in"
    parent_in.write_text("[system]\ncoulomb_truncation = 'none'\n", encoding="utf-8")
    src_dir = tmp_path / "gw_run"
    src_dir.mkdir()
    deck = tmp_path / "epsmat.in"
    deck.write_text(
        f"[epsmat]\nmode = export\nsource_restart = {src_dir}\n"
        f"parent_input_file = {parent_in}\noutput_dir = {out_dir}\n",
        encoding="utf-8",
    )

    rt = _fake_runtime(process_count=1)
    monkeypatch.setattr(epsmat_cli, "RUNTIME", rt)
    monkeypatch.setattr(epsmat_cli, "_ensure_runtime", lambda: rt)
    monkeypatch.setattr(collectives, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(
        collectives, "rank0_transaction",
        lambda path, *, stage, write, **kw: write(),
    )

    eps0_path = out_dir / "eps0mat.h5"

    def _fake_export(cfg, mesh):
        with timing.section("open_source"):
            pass
        eps0_path.write_bytes(b"H5")
        return {
            "eps0mat": {
                "path": str(eps0_path),
                "ecuts": 10.0,
                "q": [{"projection_err": 1.2e-12}],
            }
        }

    monkeypatch.setattr(epsmat_export, "run_epsmat_export", _fake_export)

    # Default run: ProductionReport written, NO stray .json sidecar
    assert epsmat_cli.main(["-i", str(deck)]) == 0
    rep = out_dir / "epsmat.out"
    assert rep.is_file()
    txt = rep.read_text(encoding="utf-8")
    assert "LORRAX epsmat" in txt
    assert "RESOURCES" in txt
    assert "PARAMETERS" in txt
    assert "RESULTS" in txt
    assert "TIMING" in txt
    assert "OUTPUT FILES AND INPUTS" in txt
    assert "LORRAX epsmat COMPLETED" in txt
    assert list(out_dir.glob("*.json")) == []

    # Explicit --summary flag writes requested JSON receipt
    summary = out_dir / "receipt.json"
    assert epsmat_cli.main(["-i", str(deck), "--summary", str(summary)]) == 0
    assert summary.is_file()
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["mode"] == "export"
    assert "eps0mat" in payload["result"]


def test_bsemat_cli_run_session_and_no_stray_json(tmp_path, monkeypatch):
    from bse import bse_ring_comm, bsemat_cli, bsemat_export
    from common import collectives

    deck = tmp_path / "gw.in"
    deck.write_text(
        "[cohsex]\nsys_dim = 3\nnumber_val_bands = 2\nnumber_cond_bands = 2\n",
        encoding="utf-8",
    )
    wfn_co = tmp_path / "WFN_co.h5"
    wfn_co.write_bytes(b"WFN")
    out_h5 = tmp_path / "out" / "bsemat.h5"
    out_h5.parent.mkdir()

    rt = _fake_runtime(process_count=1)
    monkeypatch.setattr(bsemat_cli, "RUNTIME", rt)
    monkeypatch.setattr(bsemat_cli, "_ensure_runtime", lambda: rt)
    monkeypatch.setattr(bse_ring_comm, "create_mesh_2d", lambda: rt.mesh)
    monkeypatch.setattr(collectives, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(
        collectives, "rank0_transaction",
        lambda path, *, stage, write, **kw: write(),
    )

    def _fake_bsemat_exports(**kw):
        out_h5.write_bytes(b"BSEMAT")
        return [{
            "out_path": str(out_h5),
            "wall_total_s": 1.2,
            "wall_rows_s": 0.8,
            "peak_device_bytes": 512 * 1024 * 1024,
            "stages": {"output": {"rows": 0.8, "write": 0.2}},
        }]

    monkeypatch.setattr(bsemat_export, "run_bsemat_exports", _fake_bsemat_exports)

    # Default run: writes bsemat.out report, NO stray bsemat.json sidecar
    assert bsemat_cli.main(["-i", str(deck), "--wfn-co", str(wfn_co), "-o", str(out_h5)]) == 0
    rep = out_h5.parent / "bsemat.out"
    assert rep.is_file()
    txt = rep.read_text(encoding="utf-8")
    assert "LORRAX bsemat" in txt
    assert "RESOURCES" in txt
    assert "PARAMETERS" in txt
    assert "RESULTS" in txt
    assert "TIMING" in txt
    assert "OUTPUT FILES AND INPUTS" in txt
    assert "LORRAX bsemat COMPLETED" in txt
    assert list(out_h5.parent.glob("*.json")) == []

    # Explicit --summary writes the requested JSON summary
    summary = out_h5.parent / "bsemat_summary.json"
    assert bsemat_cli.main([
        "-i", str(deck), "--wfn-co", str(wfn_co), "-o", str(out_h5), "--summary", str(summary),
    ]) == 0
    assert summary.is_file()
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["out_path"] == str(out_h5)
    assert "startup" in data["stages"]


# ---------------------------------------------------------------------------
# 2. kmeans_cli peak gather / interp-points banner & htransform bands.out
# ---------------------------------------------------------------------------

def test_kmeans_cli_help_banner_and_run_complete_peak_gather(tmp_path, monkeypatch):
    from centroid import kmeans_cli
    from common import collectives, timing
    from common.preprocessing_output import ScientificProductionReport, StageSequence
    from runtime.run_session import RunSession

    help_text = kmeans_cli.build_parser().format_help()
    assert "interp_points.out" in help_text
    assert "kmeans.out" not in help_text

    # Verify _report_and_write_selection finishes via run.complete() -> timing.gather_peaks()
    monkeypatch.chdir(tmp_path)
    out_file = tmp_path / "interp_points.dat"
    wfn_path = tmp_path / "WFN.h5"
    wfn_path.write_bytes(b"WFN")

    rt = _fake_runtime(process_count=4)
    gather_calls: list[str] = []
    barrier_calls: list[str] = []
    monkeypatch.setattr(timing, "gather_peaks", lambda *a, **k: gather_calls.append("gathered"))
    monkeypatch.setattr(collectives, "barrier", lambda name, *a, **k: barrier_calls.append(name))
    monkeypatch.setattr(kmeans_cli, "_publish_selection", lambda path, sel, header: out_file.write_text("# hdr\n0 0 0\n"))
    monkeypatch.setattr(kmeans_cli, "_build_selection_header", lambda *a, **k: ("# hdr", None, (0, 2), (0, 4), "win", None))
    monkeypatch.setattr(kmeans_cli, "process_rank", lambda: 0)
    monkeypatch.setattr(kmeans_cli, "kmeans_results_lines", lambda **kw: ["RESULTS", "  points   1"])

    args = NS(
        output=str(out_file),
        out_suffix="",
        density_mode="scalar",
        refine="none",
        plot=False,
        input=None,
        stage_specs=[],
    )
    sel = NS(
        wfn=NS(nelec=4),
        snapped=np.zeros((1, 3)),
        n_unique=1,
        pool=4,
        prune_rank=1,
        unpicked=0,
        weight=np.ones((2, 2, 2)),
        M_cand=8,
        orbit_aware=True,
        n_sym=2,
        fft_grid=(2, 2, 2),
        N_c=1,
        lattice=(2, 2, 2),
        band_sink=False,
        counted=None,
        refine=None,
        weight_band_ranges=((0, 2), (0, 4)),
        start="pool",
    )

    rep_path = tmp_path / "interp_points.out"
    with RunSession(
        rt, "interp_points", ScientificProductionReport, str(rep_path),
        stages=(), driver="interp-points", purpose="ISDF interpolation-point selection",
    ) as run, StageSequence(1) as stages:
        run.report.begin()
        rc = kmeans_cli._report_and_write_selection(args, run, stages, run.report, str(wfn_path), 0.0, sel)
    assert rc == 0
    assert gather_calls == ["gathered"]
    assert "interp_points.report_written" in barrier_calls
    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "LORRAX interp-points" in rep_txt
    assert "LORRAX interp-points COMPLETED" in rep_txt


def test_htransform_default_bands_out_and_bands_banner(tmp_path, monkeypatch):
    from bandstructure import htransform

    ns_default = htransform.build_parser().parse_args(["-i", "lorrax.in"])
    assert ns_default.report_file == "bands.out"

    ns_custom = htransform.build_parser().parse_args(["-i", "lorrax.in", "--report-file", "htransform.out"])
    assert ns_custom.report_file == "htransform.out"

    rt = _fake_runtime(process_count=1)
    monkeypatch.setattr(htransform, "RUNTIME", rt)
    monkeypatch.setattr(htransform, "_ensure_runtime", lambda: (htransform._load_deps(), rt)[1])
    out_log = tmp_path / "bands.out"
    with htransform._open_session(str(out_log)) as run:
        run.report.begin(input_file="lorrax.in", output_file="bandstructure.dat", energy_source="DFT")
        run.report.finish(wall=0.1)
    txt = out_log.read_text(encoding="utf-8")
    assert "LORRAX bands" in txt
    assert "LORRAX bands COMPLETED" in txt


# ---------------------------------------------------------------------------
# 3. Fail fast on kgrid_fine < kgrid (bse_loading & bse_setup)
# ---------------------------------------------------------------------------

def test_kgrid_fine_smaller_than_coarse_fails_fast_in_bse_loading_and_bse_setup(tmp_path, monkeypatch):
    from bandstructure import bse_setup
    from bse import bse_loading
    from common import collectives
    import cli

    # Helper checks valid and invalid grids
    bse_loading._validate_kgrid_fine_ge_coarse(None, (4, 4, 4))
    bse_loading._validate_kgrid_fine_ge_coarse((4, 4, 4), (4, 4, 4))
    bse_loading._validate_kgrid_fine_ge_coarse((8, 6, 4), (4, 4, 4))

    with pytest.raises(ValueError) as ei:
        bse_loading._validate_kgrid_fine_ge_coarse((2, 4, 3), (4, 4, 4))
    msg = str(ei.value)
    assert "kx (2 < 4)" in msg and "kz (3 < 4)" in msg
    assert "lorrax.in" in msg and "kgrid_fine" in msg
    formatted = cli._format_user_error(ei.value)
    assert formatted.startswith("Error: ") and "\n  Fix: " in formatted

    # bse_loading.load_bse_data_from_restart_sharded fails BEFORE payload read or H-transform
    fake_header = {
        "energies": np.zeros((16, 8), dtype=np.float64),
        "grid": (4, 4, 1),
        "centroid_count": 4,
        "screened_ready": True,
        "head_vector": None,
        "logical_band_count": 8,
    }
    monkeypatch.setattr(collectives, "_require_addressable", lambda m, origin="": m)
    monkeypatch.setattr(bse_loading, "padded_mu_extent", lambda n, m: n)
    monkeypatch.setattr(bse_loading, "resolve_n_occ", lambda *a, **k: 4)
    monkeypatch.setattr(bse_loading, "require_band_counts", lambda nv, nc, *a, **k: (2, 2))
    import file_io.commit_state as cs
    import file_io.restart_bundle as rb
    monkeypatch.setattr(cs, "rank0_read_payload", lambda *a, **k: fake_header)
    monkeypatch.setattr(
        rb, "read_bse_payload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before reading payload")),
    )
    monkeypatch.setattr(
        bse_loading, "_interpolate_bse_data_to_grid",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before htransform densify")),
    )

    with pytest.raises(ValueError, match=r"ky \(2 < 4\).*kgrid_fine.*lorrax\.in"):
        bse_loading.load_bse_data_from_restart_sharded(
            str(tmp_path / "restart.h5"),
            n_val=2,
            n_cond=2,
            mesh_xy=NS(shape={"x": 1, "y": 1}, size=1),
            kgrid_fine=(4, 2, 1),
            need_W=False,
        )

    # bse_setup.compute_wfns_fi fails BEFORE build_fH_R
    monkeypatch.setattr(
        bse_setup, "build_fH_R",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before build_fH_R")),
    )
    ctilde = np.zeros((16, 6, 4), dtype=np.complex128)
    b_at_mu = NS(shape=(4, 1, 4), ibz_unfold=None, target_values=np.zeros((1, 1, 4)))
    enk = np.zeros((6, 16), dtype=np.float64)
    with pytest.raises(ValueError, match=r"kx \(2 < 4\).*kgrid_fine.*lorrax\.in"):
        bse_setup.compute_wfns_fi(
            ctilde=ctilde,
            B_at_mu=b_at_mu,
            enk_sigma=enk,
            kgrid_co=(4, 4, 1),
            kgrid_fine=(2, 4, 1),
            band_window_fi=(0, 4),
            mesh_xy=NS(shape={"x": 1, "y": 1}, size=1),
        )


# ---------------------------------------------------------------------------
# 4. Five rewritten concise, actionable 1.0 error messages
# ---------------------------------------------------------------------------

def test_error_1_nonsquare_gpu_count(monkeypatch):
    import jax
    from bse import bse_ring_comm
    from common import collectives

    three_devs = [NS(id=i, process_index=0) for i in range(3)]
    monkeypatch.setattr(jax, "devices", lambda: three_devs)
    monkeypatch.setattr(jax, "process_count", lambda: 3)
    monkeypatch.setattr(collectives, "process_count", lambda: 3)
    saved_cache = dict(collectives._CANONICAL_MESHES)
    collectives._CANONICAL_MESHES.clear()
    try:
        with pytest.raises(RuntimeError) as e1:
            collectives.resolve_mesh(axis_names=("x", "y"))
        m1 = str(e1.value)
        assert "square number of ranks/GPUs" in m1
        assert "world_size=3" in m1
        assert "-n 1" in m1 and "-n 4" in m1
        assert "docs/architecture/decisions.md" not in m1
        assert "MPI_COMM_WORLD" not in m1
    finally:
        collectives._CANONICAL_MESHES.clear()
        collectives._CANONICAL_MESHES.update(saved_cache)

    with pytest.raises(RuntimeError) as e2:
        bse_ring_comm.create_mesh_2d(three_devs)
    m2 = str(e2.value)
    assert "square number of ranks/GPUs" in m2 and "world_size=3" in m2 and "-n 4" in m2
    assert "docs/architecture/decisions.md" not in m2

    with pytest.raises(ValueError) as e3:
        bse_ring_comm.create_mesh_xy(1, 1, three_devs)
    m3 = str(e3.value)
    assert "world_size=3" in m3 and "-n 4" in m3
    assert "MPI_Comm_split" not in m3


def test_error_2_band_extrapolation_concise():
    from gw import band_extrapolation as be

    with pytest.raises(be.BandExtrapolationRefused) as e1:
        be.require_extrapolation_band_floor(n_occ=8, nb_logical=12)
    m1 = str(e1.value)
    assert "number_bands" in m1 and "16" in m1
    assert "band_extrapolation = false" in m1
    assert "lorrax.in" in m1
    assert len(m1.splitlines()) <= 2
    for retired in ("number_bands_sigma", "number_bands_chi", "use_band_extrapolation", "merge ruling"):
        assert retired not in m1

    # Collapsed cutoffs (4 bands, n_occ=2: 70% and 85% fractions both round to 3 -> (3, 3, 4))
    enk = np.array([[0.0, 1.0, 2.0, 3.0]])
    with pytest.raises(be.BandExtrapolationRefused) as e2:
        be.plan_band_brackets(
            enabled=True,
            enk_ry=enk,
            n_occ=2,
            nb_logical=4,
            nb_padded=4,
            bracket_scheme="total_fractions",
        )
    m2 = str(e2.value)
    assert "number_bands" in m2 and "band_extrapolation = false" in m2
    for retired in ("number_bands_sigma", "number_bands_chi", "use_band_extrapolation"):
        assert retired not in m2


def test_error_3_band_degeneracy_canonical_1_0_keys():
    from common import band_degeneracy as bd

    # 8 bands: valence [0..3], conduction [4,5] degenerate pair, [6,7] separated
    enk = np.array([[0.0, 0.2, 0.4, 0.6, 1.0, 1.0, 1.4, 1.8]])
    with pytest.raises(bd.BandWindowDegeneracyError) as e1:
        bd.resolve_band_window(enk, n_occ=4, n_val=2, n_cond=1, mode="strict", where="bse")
    m1 = str(e1.value)
    assert "nval = 2" in m1 and "ncond = 2" in m1
    assert "number_bands = 6" in m1
    assert "bands = [3, 6]" in m1
    assert "lorrax.in" in m1
    for retired in (
        "number_val_bands_fine", "number_cond_bands_fine",
        "number_bands_chi", "number_bands_sigma", "number_bands_protected", "nband",
    ):
        assert retired not in m1

    with pytest.raises(bd.BandWindowDegeneracyError) as e2:
        bd.check_band_window(enk, 2, 5, mode="strict", where="gw")
    m2 = str(e2.value)
    assert "number_bands = 6" in m2 and "bands = [3, 6]" in m2 and "lorrax.in" in m2


def test_error_4_missing_upf_element_symbols():
    from psp.operator_checks import validate_operator_inputs

    wfn_mos2 = NS(atom_types=np.array([42, 16, 16], dtype=int))

    # Empty pseudos dict: reports both S (Z=16) and Mo (Z=42)
    with pytest.raises(RuntimeError) as e1:
        validate_operator_inputs({}, wfn_mos2, sys_dim=2, caller="onebody")
    m1 = str(e1.value)
    assert "Mo (Z=42)" in m1 and "S (Z=16)" in m1
    assert "[system] pseudo_dir" in m1 and "lorrax.in" in m1

    # Partial pseudos: missing Mo (Z=42), S loaded
    with pytest.raises(RuntimeError) as e2:
        validate_operator_inputs({"S": object()}, wfn_mos2, sys_dim=2, caller="onebody")
    m2 = str(e2.value)
    assert "Mo (Z=42)" in m2 and "loaded: S (Z=16)" in m2
    assert "[system] pseudo_dir" in m2 and "lorrax.in" in m2


def test_error_5_missing_data_file_schema_xml():
    from common.production_report import _legacy_message
    from symmetry_maps import SymMaps

    # Minimal 2x1x1 kgrid with only k=(0.25, 0, 0) stored and identity op:
    # - With trs_allowed=True: emits RuntimeWarning (and stays classified as symmetry_schema_missing)
    # - With trs_allowed=False: raises ValueError stating where LORRAX searched and qe_save fix
    eye = np.eye(3, dtype=np.int32)[None, :, :]
    zero_t = np.zeros((1, 3), dtype=np.float64)

    wfn_warn = NS(
        ntran=1,
        sym_matrices=eye,
        translations=zero_t,
        kpoints=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        kgrid=np.array([2, 1, 1], dtype=np.int32),
        shift=np.zeros(3, dtype=np.float64),
        nkpts=2,
        nspinor=1,
        bvec=np.eye(3, dtype=np.float64),
        avec=np.eye(3, dtype=np.float64),
        atom_types=np.array([14], dtype=np.int32),
        atom_crys=np.zeros((1, 3), dtype=np.float64),
        trs_holds=True,
        qe_symmetry_binding=None,
        qe_symmetry_diagnostic="no nearby data-file-schema.xml found",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SymMaps(wfn_warn)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    w_msg = str(caught[0].message)
    assert "no authenticated QE data-file-schema.xml" in w_msg
    assert "searched beside WFN.h5" in w_msg
    assert "lorrax qe2wfn" in w_msg
    assert "copy data-file-schema.xml" in w_msg
    # ProductionReport warning classifier still maps it to symmetry_schema_missing
    parsed_msg, _ = _legacy_message(f"RuntimeWarning: {w_msg}")
    assert parsed_msg.id == "symmetry_schema_missing"

    wfn_err = NS(
        **{
            **wfn_warn.__dict__,
            "kpoints": np.array([[0.25, 0.0, 0.0]]),
            "kgrid": np.array([4, 1, 1], dtype=np.int32),
            "nkpts": 1,
            "trs_holds": False,
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError) as ei:
            SymMaps(wfn_err)
    err_msg = str(ei.value)
    assert "searched beside WFN.h5" in err_msg
    assert "lorrax qe2wfn" in err_msg
    assert "copy data-file-schema.xml" in err_msg
    assert "data-file-schema.xml" in err_msg
