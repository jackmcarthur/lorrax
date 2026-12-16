"""Unit tests for Wave 4B: gw_jax inline do_preprocessing, RESTART CHECKLIST, and 1.0 paths."""
from __future__ import annotations

from dataclasses import replace as _dc_replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


def _make_stub_wfn_and_sym(nbands: int = 8, nelec: int = 4, nk: int = 4, nk_ibz: int = 2):
    wfn = SimpleNamespace(
        nbands=nbands,
        nelec=nelec,
        kgrid=(2, 2, 1),
        fft_grid=(8, 8, 8),
        ecutwfc=20.0,
        nspinor=1,
        occs=np.concatenate([np.ones(nelec), np.zeros(nbands - nelec)])[None, None, :],
        energies=np.linspace(-1.0, 1.0, nk * nbands).reshape(1, nk, nbands),
    )
    sym = SimpleNamespace(
        nk_red=nk_ibz,
        nk_tot=nk,
        trs_allowed=True,
        q_irr_full_idx=np.arange(nk_ibz, dtype=np.int32),
    )
    return wfn, sym


class _CaptureReport:
    def __init__(self, path: str = "gw.out"):
        self.path = path
        self.lines: list[str] = []

    def emit_lines(self, lines) -> None:
        self.lines.extend(str(ln) for ln in lines)


def _write_committed_onebody(path: Path, *, groups=("kin_ion", "dipole"), nb: int = 8, nk: int = 4) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([1], dtype=np.int32))
        f.attrs["onebody_components"] = ",".join(groups)
        if "kin_ion" in groups:
            g = f.create_group("kin_ion")
            ds = g.create_dataset("kin_ion", data=np.zeros((nk, nb, nb), dtype=np.complex128))
            ds.attrs["nb"] = nb
            g.attrs["complete"] = 1
        if "dipole" in groups:
            g = f.create_group("dipole")
            g.create_dataset("dipole_cart", data=np.zeros((3, nk, nb, nb), dtype=np.complex128))
            g.attrs["complete"] = 1
        if "parallel_transport" in groups:
            g = f.create_group("parallel_transport")
            g.create_dataset("links_ibz", data=np.zeros((2, 3, nb, nb), dtype=np.complex128))
            g.create_dataset("complete", data=np.int32(1))
            g.create_dataset("connection_complete", data=np.int32(1))
            g.create_dataset("band_stop", data=np.int32(nb))
        if "hall" in groups:
            g = f.create_group("hall")
            g.create_dataset("sigma_H_cart", data=np.zeros((3, 3), dtype=np.float64))
            g.create_dataset("complete", data=np.int32(1))


def _write_committed_interactions(
    path: Path, *, nq: int = 2, n_mu: int = 4, w0_ready: bool = True, v_scr_ready: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([1], dtype=np.int32))
        v = f.create_dataset("V_qmunu", data=np.zeros((nq, n_mu, n_mu), dtype=np.complex128))
        v.attrs["V_ready"] = True
        if v_scr_ready:
            f.create_dataset("V_qmunu_scr", data=np.zeros((nq, n_mu, n_mu), dtype=np.complex128))
            f.attrs["V_scr_ready"] = True
        w = f.create_dataset("W0_qmunu", data=np.zeros((nq, n_mu, n_mu), dtype=np.complex128))
        w.attrs["W0_ready"] = bool(w0_ready)


def test_do_preprocessing_runs_missing_artifacts_then_reuses_and_supports_4c(tmp_path, monkeypatch):
    """restart = do_preprocessing generates missing interp_points.dat + onebody.h5, then reuses them."""
    import centroid.kmeans_cli as kmeans_cli
    import gw.gw_jax as gw_jax
    import psp.get_onebody_mtxels as onebody_mod
    from gw.gw_config import LorraxConfig

    toml = tmp_path / "lorrax.toml"
    toml.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        'frequency_dependence = "tangential"\n'
        'restart = "do_preprocessing"\n'
        "number_bands = 8\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(toml), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.do_preprocessing is True
    assert "centroids_file" not in cfg.raw_input_keys

    # Confirm require_deck_keys omits centroids_file under do_preprocessing
    gw_jax._load_deps()
    req_keys = ("number_bands", "band_request") if cfg.do_preprocessing else (
        "number_bands", "band_request", "centroids_file")
    gw_jax.require_deck_keys(cfg.raw_input_keys, *req_keys)

    wfn, sym = _make_stub_wfn_and_sym()
    calls = {"interp": [], "onebody": []}

    def _fake_interp(*, input_file, output_dir, wfn=None, mesh=None, density_mode="scalar", **kw):
        calls["interp"].append(density_mode)
        fname = "interp_points_current.dat" if density_mode == "current" else "interp_points.dat"
        out = Path(output_dir) / fname
        out.write_text("# test points\n0 0 0\n4 0 0\n", encoding="utf-8")
        return {
            "path": str(out),
            "n_points": 2,
            "refined": True,
            "j_start": 1.0,
            "j_end": 0.4,
            "elapsed_s": 0.1,
        }

    def _fake_onebody(*, out_path, components=None, with_hall=False, **kw):
        comps = tuple(components or ())
        calls["onebody"].append((comps, bool(with_hall)))
        _write_committed_onebody(Path(out_path), groups=comps + (("hall",) if with_hall else ()))
        return SimpleNamespace(out_path=str(out_path), components_written=comps, elapsed_s=0.2)

    monkeypatch.setattr(kmeans_cli, "run_interp_points_in_process", _fake_interp)
    monkeypatch.setattr(onebody_mod, "run_onebody_in_process", _fake_onebody)

    # First run: both missing -> generated & wired into config.paths;
    # no separate PREPROCESSING CHECKLIST table — folded into RESTART CHECKLIST!
    rep1 = _CaptureReport()
    cfg1 = gw_jax._run_do_preprocessing_if_needed(
        cfg, wfn, sym, "insulator", None, rep1, lambda *_: None,
    )
    assert calls["interp"] == ["scalar"]
    assert len(calls["onebody"]) == 1
    assert set(calls["onebody"][0][0]) == {"kin_ion", "dipole"}
    assert calls["onebody"][0][1] is False
    assert Path(cfg1.paths.centroids_file).name == "interp_points.dat"
    assert Path(cfg1.paths.onebody_file).name == "onebody.h5"
    assert rep1.lines == []
    pre1 = getattr(rep1, "_preprocessing_checks", ())
    assert [c.label for c in pre1] == ["Interpolation points", "One-body operators"]
    assert all(c.action.value == "built" for c in pre1)
    assert all("k-means + Coulomb refine" not in c.detail for c in pre1)

    # Second run: both already present -> zero builder calls, folded summary shows reuse!
    rep2 = _CaptureReport()
    cfg2 = gw_jax._run_do_preprocessing_if_needed(
        cfg1, wfn, sym, "insulator", None, rep2, lambda *_: None,
    )
    assert calls["interp"] == ["scalar"]
    assert len(calls["onebody"]) == 1
    assert rep2.lines == []
    pre2 = getattr(rep2, "_preprocessing_checks", ())
    assert [c.label for c in pre2] == ["Interpolation points", "One-body operators"]
    assert all(c.action.value == "reuse" for c in pre2)
    assert cfg2.paths.onebody_file == cfg1.paths.onebody_file

    # Folded into ONE RESTART CHECKLIST table when _probe_and_report_restart_plan runs
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    _, _ = gw_jax._probe_and_report_restart_plan(
        cfg2, wfn=wfn, sym=sym, meta=SimpleNamespace(n_rmu=2),
        band_slices=SimpleNamespace(), centroid_basis=SimpleNamespace(),
        tensors_filename=str(tmp_dir / "interactions.h5"), tmp_dir=str(tmp_dir),
        mesh_xy=None, report=rep2,
    )
    text_combined = "\n".join(rep2.lines)
    assert "RESTART CHECKLIST (MODE = DO_PREPROCESSING)" in text_combined
    assert "PREPROCESSING CHECKLIST" not in text_combined
    assert "Interpolation points" in text_combined
    assert "One-body operators" in text_combined
    assert "write_zeta=false" not in text_combined

    # 4c bispinor run: detects missing current points & builds Hall with onebody
    cfg_4c = _dc_replace(cfg1, bispinor=True)
    # Remove onebody.h5 so onebody runs with with_hall=True
    (tmp_path / "onebody.h5").unlink()
    rep3 = _CaptureReport()
    cfg3 = gw_jax._run_do_preprocessing_if_needed(
        cfg_4c, wfn, sym, "insulator", None, rep3, lambda *_: None,
    )
    assert calls["interp"] == ["scalar", "current"]
    assert calls["onebody"][-1][1] is True
    assert Path(cfg3.paths.centroids_file_current).name == "interp_points_current.dat"


def test_resolve_onebody_paths_prefers_onebody_and_falls_back_to_legacy(tmp_path):
    """_resolve_onebody_paths_for_run prefers onebody.h5 over legacy files unless explicitly overridden."""
    import gw.gw_jax as gw_jax
    from gw.gw_config import LorraxConfig

    toml = tmp_path / "lorrax.toml"
    toml.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        'frequency_dependence = "cohsex"\n'
        "number_bands = 8\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(toml), resolve_hardware=False, print_fn=lambda *_: None)

    # Without onebody.h5: legacy kin_ion.h5 path preserved
    (tmp_path / "kin_ion.h5").write_bytes(b"")
    cfg_leg = gw_jax._resolve_onebody_paths_for_run(cfg, None)
    assert Path(cfg_leg.paths.kin_ion_file).name == "kin_ion.h5"

    # With committed onebody.h5 (/kin_ion + /parallel_transport): resolves to onebody.h5!
    _write_committed_onebody(
        tmp_path / "onebody.h5", groups=("kin_ion", "dipole", "parallel_transport"),
    )
    cfg_ob = gw_jax._resolve_onebody_paths_for_run(cfg, None)
    assert Path(cfg_ob.paths.kin_ion_file).name == "onebody.h5"
    assert Path(cfg_ob.paths.parallel_transport_file).name == "onebody.h5"
    assert Path(cfg_ob.paths.onebody_file).name == "onebody.h5"


def test_probe_and_report_restart_plan_auto_strict_and_zeta_backfill(tmp_path):
    """RESTART CHECKLIST resolves auto/on/off cleanly and reconciles write_zeta + x_only backfill."""
    import gw.gw_jax as gw_jax
    from gw.gw_config import LorraxConfig
    from gw.restart_state import PlannedAction, RestartMode

    wfn, sym = _make_stub_wfn_and_sym()
    meta = SimpleNamespace(n_rmu=4)
    band_slices = SimpleNamespace()
    centroid_basis = SimpleNamespace()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    bundle = tmp_dir / "interactions.h5"

    def _cfg_with(body: str) -> LorraxConfig:
        p = tmp_path / "lorrax.toml"
        p.write_text(
            "[system]\n"
            'wfn_file = "WFN.h5"\n'
            'coulomb_truncation = "3d"\n'
            "\n[gw]\n"
            "number_bands = 8\n"
            "nval = 2\n"
            "ncond = 2\n"
            f"{body}\n",
            encoding="utf-8",
        )
        return LorraxConfig.from_input_file(str(p), resolve_hardware=False, print_fn=lambda *_: None)

    # 1. restart = false -> silent checklist, stays False
    rep_off = _CaptureReport()
    c_off, p_off = gw_jax._probe_and_report_restart_plan(
        _cfg_with('frequency_dependence = "cohsex"\nrestart = false'),
        wfn=wfn, sym=sym, meta=meta, band_slices=band_slices,
        centroid_basis=centroid_basis, tensors_filename=str(bundle),
        tmp_dir=str(tmp_dir), mesh_xy=None, report=rep_off,
    )
    assert p_off.mode is RestartMode.OFF
    assert c_off.restart is False
    assert rep_off.lines == []

    # 2. restart = auto with missing interactions.h5 -> emits checklist, resolves restart=False (no fatal!)
    rep_auto_miss = _CaptureReport()
    c_am, p_am = gw_jax._probe_and_report_restart_plan(
        _cfg_with('frequency_dependence = "cohsex"\nrestart = "auto"'),
        wfn=wfn, sym=sym, meta=meta, band_slices=band_slices,
        centroid_basis=centroid_basis, tensors_filename=str(bundle),
        tmp_dir=str(tmp_dir), mesh_xy=None, report=rep_auto_miss,
    )
    assert p_am.mode is RestartMode.AUTO
    assert p_am.reuse_isdf_tensors is False
    assert c_am.restart is False
    assert any("RESTART CHECKLIST (MODE = AUTO)" in ln for ln in rep_auto_miss.lines)

    # 3. restart = true with missing interactions.h5 -> emits checklist and refuses upfront!
    rep_strict_miss = _CaptureReport()
    with pytest.raises(RuntimeError, match="GATE restart_preflight"):
        gw_jax._probe_and_report_restart_plan(
            _cfg_with('frequency_dependence = "cohsex"\nrestart = true'),
            wfn=wfn, sym=sym, meta=meta, band_slices=band_slices,
            centroid_basis=centroid_basis, tensors_filename=str(bundle),
            tmp_dir=str(tmp_dir), mesh_xy=None, report=rep_strict_miss,
        )
    assert any("RESTART CHECKLIST (MODE = ON)" in ln for ln in rep_strict_miss.lines)

    # 4. Write committed tmp/interactions.h5 -> restart = auto resolves restart=True!
    _write_committed_interactions(bundle, w0_ready=True)
    rep_auto_hit = _CaptureReport()
    c_ah, p_ah = gw_jax._probe_and_report_restart_plan(
        _cfg_with('frequency_dependence = "cohsex"\nrestart = "auto"'),
        wfn=wfn, sym=sym, meta=meta, band_slices=band_slices,
        centroid_basis=centroid_basis, tensors_filename=str(bundle),
        tmp_dir=str(tmp_dir), mesh_xy=None, report=rep_auto_hit,
    )
    assert p_ah.reuse_isdf_tensors is True
    assert c_ah.restart is True
    assert any("V_q 2/2 q ready" in ln for ln in rep_auto_hit.lines)
    assert any("W0_q 2/2 q ready" in ln for ln in rep_auto_hit.lines)

    # 5. restart = true, write_zeta = true, frequency_dependence = x_only -> plans zeta backfill cleanly!
    rep_bf = _CaptureReport()
    c_bf, p_bf = gw_jax._probe_and_report_restart_plan(
        _cfg_with('frequency_dependence = "x_only"\nrestart = true\nwrite_zeta = true'),
        wfn=wfn, sym=sym, meta=meta, band_slices=band_slices,
        centroid_basis=centroid_basis, tensors_filename=str(bundle),
        tmp_dir=str(tmp_dir), mesh_xy=None, report=rep_bf,
    )
    assert c_bf.restart is True
    assert p_bf.reuse_isdf_tensors is True
    assert p_bf.need_backfill_zeta_channels == (0,)
    z_chk = next(c for c in p_bf.checks if c.key == "zeta")
    assert z_chk.action is PlannedAction.BACKFILL
    assert any("will backfill" in ln for ln in rep_bf.lines)


def test_published_artifacts_group_check_and_report_file_rows_1_0(tmp_path):
    """_published_artifacts checks /qp_rotations inside sigma_mnk.h5 and _report_file_rows uses 1.0 paths."""
    import gw.gw_jax as gw_jax
    from gw.gw_config import LorraxConfig

    sig = tmp_path / "sigma_mnk.h5"
    with h5py.File(sig, "w") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([1], dtype=np.int32))

    # Committed sigma_mnk.h5 passes 3-tuple check, but FAILS 4-tuple /qp_rotations check until group exists
    assert gw_jax._published_artifacts((("Sigma", str(sig), True),)) is True
    assert gw_jax._published_artifacts((("SC QP rotations", str(sig), True, "qp_rotations"),)) is False

    with h5py.File(sig, "a") as f:
        f.create_group("qp_rotations")
    assert gw_jax._published_artifacts((("SC QP rotations", str(sig), True, "qp_rotations"),)) is True

    # _report_file_rows shows canonical 1.0 paths and labels
    toml = tmp_path / "lorrax.toml"
    toml.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        'frequency_dependence = "cohsex"\n'
        "number_bands = 8\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(toml), resolve_hardware=False, print_fn=lambda *_: None)
    _write_committed_onebody(tmp_path / "onebody.h5")
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    bundle = tmp_dir / "interactions.h5"
    bundle.write_bytes(b"")
    zeta = tmp_dir / "zeta.h5"
    zeta.write_bytes(b"")
    cfg = _dc_replace(
        cfg,
        paths=_dc_replace(
            cfg.paths,
            onebody_file=str(tmp_path / "onebody.h5"),
            kin_ion_file=str(tmp_path / "onebody.h5"),
        ),
    )
    rows = gw_jax._report_file_rows(
        SimpleNamespace(input=str(toml)),
        cfg,
        str(tmp_path),
        _CaptureReport(str(tmp_path / "gw.out")),
        str(sig),
        str(bundle),
    )
    from gw.production_report import QP_ROTATIONS_FILE_ROLE
    by_role = {role: (status, path) for role, status, path in rows}
    assert "ISDF interp. points" in by_role
    assert by_role["ISDF interactions (V, W0)"] == ("written", str(bundle))
    assert by_role["ISDF zeta basis"] == ("written", str(zeta))
    assert by_role["long-wave dipoles"] == ("read", str(tmp_path / "onebody.h5"))
    assert by_role[f"{QP_ROTATIONS_FILE_ROLE} (/qp_rotations)"][1].endswith("sigma_mnk.h5")
