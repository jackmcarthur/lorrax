"""Unit tests for confirmed w31.5 preprocessing, onebody_file, kmeans_cli, downfold, and paths fixes (Bugs #4, #6, #8, #9, #12)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace as _dc_replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io.commit_state import set_commit_state


def _make_wfn(
    *,
    nbands: int = 12,
    nelec: int = 4,
    nk: int = 4,
    nspin: int = 1,
    nspinor: int = 1,
    metallic: bool = False,
    lda_plus_u: bool = False,
):
    if metallic:
        occs = np.full((nspin, nk, nbands), 0.5, dtype=np.float64)
        occs[..., nelec + 2:] = 0.0
    else:
        occ_row = np.concatenate([np.ones(nelec), np.zeros(nbands - nelec)])
        occs = np.broadcast_to(occ_row[None, None, :], (nspin, nk, nbands)).copy()
    return SimpleNamespace(
        nbands=nbands,
        nelec=nelec,
        nspin=nspin,
        nspinor=nspinor,
        kgrid=(2, 2, 1),
        fft_grid=(8, 8, 8),
        ecutwfc=20.0,
        bvec=np.eye(3, dtype=np.float64),
        blat=1.0,
        occs=occs,
        occupations_are_exact_integer=(not metallic),
        lda_plus_u=lda_plus_u,
        energies=np.linspace(-1.0, 1.0, nspin * nk * nbands).reshape(nspin, nk, nbands),
    )


def _make_sym(nk: int = 4, nk_ibz: int = 2):
    return SimpleNamespace(
        nk_red=nk_ibz,
        nk_ibz=nk_ibz,
        nk_tot=nk,
        trs_allowed=True,
        q_irr_full_idx=np.arange(nk_ibz, dtype=np.int32),
    )


def _write_onebody(path: Path, *, groups=("kin_ion", "dipole"), nb: int = 12, nk: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        set_commit_state(h5, True)
        h5.attrs["onebody_components"] = ",".join(groups)
        if "kin_ion" in groups:
            g = h5.create_group("kin_ion")
            ds = g.create_dataset("kin_ion", data=np.zeros((nk, nb, nb), dtype=np.complex128))
            ds.attrs["nb"] = nb
            g.attrs["complete"] = 1
        if "dipole" in groups:
            g = h5.create_group("dipole")
            g.create_dataset("dipole_cart", data=np.zeros((3, nk, nb, nb), dtype=np.complex128))
            g.attrs["format_version"] = 2
            g.attrs["complete"] = 1
        if "parallel_transport" in groups:
            g = h5.create_group("parallel_transport")
            g.create_dataset("links_ibz", data=np.zeros((2, 3, nb, nb), dtype=np.complex128))
            g.create_dataset("complete", data=np.int32(1))
            g.create_dataset("connection_complete", data=np.int32(1))
            g.create_dataset("band_stop", data=np.int32(nb))
        if "hall" in groups:
            g = h5.create_group("hall")
            g.create_dataset("sigma_H_cart", data=np.zeros((3, 3), dtype=np.float64))
            g.create_dataset("complete", data=np.int32(1))


def _make_cfg(
    tmp_path: Path,
    *,
    compute_mode="tangential",
    qp_solver="one_shot_dft",
    bispinor: bool = False,
    head_correction: str = "full",
    wcoul0_source: str = "s_tensor",
    head_update: str = "parallel_transport",
    onebody_file: str = "",
    dipole_file: str = "",
    hubbard_input: str = "",
    restart="do_preprocessing",
    scr_cut=None,
):
    from gw.restart_state import RestartMode, parse_restart_mode

    mode, do_p = parse_restart_mode(restart)
    return SimpleNamespace(
        input_dir=str(tmp_path),
        input_file=str(tmp_path / "lorrax.in"),
        sys_dim=3,
        restart=(mode is RestartMode.ON),
        restart_mode=mode,
        do_preprocessing=do_p,
        bispinor=bispinor,
        nval=2,
        ncond=2,
        nband=12,
        number_bands=12,
        compute_mode=compute_mode,
        qp_solver=qp_solver,
        write_restart_tensors=True,
        write_zeta_file=False,
        hubbard_input=hubbard_input,
        hubbard_occupations=(hubbard_input if hubbard_input else ""),
        head=SimpleNamespace(
            correction=head_correction,
            head_correction=head_correction,
            wcoul0_source=wcoul0_source,
            vhead=None,
            whead_0freq=None,
            bare_coulomb_cutoff=20.0,
            screened_coulomb_cutoff=scr_cut,
        ),
        screening=SimpleNamespace(source="compute"),
        sc=SimpleNamespace(max_iter=6, head_update=head_update),
        debug=SimpleNamespace(
            write_poles=False,
            write_wfn_h5=False,
            write_qsgw_datasets=False,
            sigma_omega_grid_debug=False,
        ),
        paths=SimpleNamespace(
            wfn_file=str(tmp_path / "WFN.h5"),
            centroids_file=str(tmp_path / "interp_points.dat"),
            centroids_file_current=str(tmp_path / "interp_points_current.dat"),
            kin_ion_file=str(tmp_path / "kin_ion.h5"),
            parallel_transport_file=str(tmp_path / "parallel_transport.h5"),
            static_gauge_hall_file="",
            onebody_file=onebody_file,
            dipole_file=dipole_file,
            sigma_omega_h5_file=str(tmp_path / "sigma_mnk.h5"),
        ),
    )


# ==========================================================================
# Bug #4: Partial onebody.h5 rebuild must pass ALL required components
# ==========================================================================


def test_bug4_partial_onebody_rebuild_passes_all_required_components(tmp_path, monkeypatch):
    """Rebuilding a missing onebody group passes ALL required groups so existing groups are never wiped."""
    import gw.gw_jax as gw_jax
    import psp.get_onebody_mtxels as onebody_mod
    from gw.gw_config import LorraxConfig
    from gw.restart_state import probe_preprocessing_state

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        'frequency_dependence = "tangential"\n'
        'restart = "do_preprocessing"\n'
        "number_bands = 12\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    (tmp_path / "interp_points.dat").write_text("# pts\n0 0 0\n1 0 0\n", encoding="utf-8")
    # Partial onebody.h5: /kin_ion is committed, /dipole is MISSING
    ob_path = tmp_path / "onebody.h5"
    _write_onebody(ob_path, groups=("kin_ion",), nb=12)

    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    wfn, sym = _make_wfn(), _make_sym()

    plan = probe_preprocessing_state(cfg, wfn=wfn, sym=sym, material_class="insulator")
    assert plan.need_onebody_groups == ("dipole",)
    assert plan.required_onebody_groups == ("kin_ion", "dipole")

    seen: list[dict] = []

    def _fake_run_onebody(*, out_path, components=None, with_hall=False, **kw):
        comps = tuple(components or ())
        seen.append({"out_path": str(out_path), "components": comps, "with_hall": bool(with_hall)})
        # Simulate real writer's mode="w" overwrite: only requested components survive on disk!
        _write_onebody(Path(out_path), groups=comps, nb=12)
        return SimpleNamespace(out_path=str(out_path), components_written=comps, elapsed_s=0.1)

    monkeypatch.setattr(onebody_mod, "run_onebody_in_process", _fake_run_onebody)
    cfg_after = gw_jax._run_do_preprocessing_if_needed(
        cfg, wfn, sym, "insulator", None, None, lambda *_: None,
    )
    assert len(seen) == 1
    assert seen[0]["components"] == ("kin_ion", "dipole")
    assert seen[0]["with_hall"] is False
    assert seen[0]["out_path"] == str(ob_path)
    # Verify /kin_ion survived the mode="w" rebuild alongside /dipole
    with h5py.File(ob_path, "r") as h5:
        assert "kin_ion" in h5 and "dipole" in h5
    assert cfg_after.paths.onebody_file == str(ob_path)


# ==========================================================================
# Bug #6: [gw] onebody_file respected across probe, dipole loaders, deck_doctor
# ==========================================================================


def test_bug6_onebody_file_respected_in_probe_and_do_preprocessing(tmp_path, monkeypatch):
    """probe_preprocessing_state and _run_do_preprocessing_if_needed honor custom [gw] onebody_file."""
    import gw.gw_jax as gw_jax
    import psp.get_onebody_mtxels as onebody_mod
    from gw.gw_config import LorraxConfig
    from gw.restart_state import probe_preprocessing_state

    custom_dir = tmp_path / "custom_ob"
    custom_ob = custom_dir / "my_operators.h5"
    _write_onebody(custom_ob, groups=("kin_ion", "dipole"), nb=12)
    (tmp_path / "interp_points.dat").write_text("# pts\n0 0 0\n1 0 0\n", encoding="utf-8")

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        'frequency_dependence = "tangential"\n'
        'restart = "do_preprocessing"\n'
        'onebody_file = "custom_ob/my_operators.h5"\n'
        "number_bands = 12\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    wfn, sym = _make_wfn(), _make_sym()

    plan = probe_preprocessing_state(cfg, wfn=wfn, sym=sym, material_class="insulator")
    assert plan.need_onebody_groups == ()
    assert plan.resolved_onebody_path == str(custom_ob)

    # When custom onebody_file is missing (even if default onebody.h5 exists), rebuild targets custom_ob!
    custom_ob.unlink()
    _write_onebody(tmp_path / "onebody.h5", groups=("kin_ion", "dipole"), nb=12)
    plan_miss = probe_preprocessing_state(cfg, wfn=wfn, sym=sym, material_class="insulator")
    assert plan_miss.need_onebody_groups == ("kin_ion", "dipole")
    assert plan_miss.resolved_onebody_path == str(custom_ob)

    captured = {}

    def _fake_ob(*, out_path, components=None, with_hall=False, **kw):
        captured["out_path"] = str(out_path)
        captured["components"] = tuple(components or ())
        _write_onebody(Path(out_path), groups=captured["components"], nb=12)
        return SimpleNamespace(out_path=str(out_path), components_written=captured["components"], elapsed_s=0.1)

    monkeypatch.setattr(onebody_mod, "run_onebody_in_process", _fake_ob)
    gw_jax._run_do_preprocessing_if_needed(cfg, wfn, sym, "insulator", None, None, lambda *_: None)
    assert captured["out_path"] == str(custom_ob)


def test_bug6_dipole_helpers_and_deck_doctor_forward_onebody_file(tmp_path, monkeypatch):
    """qsgw_head, head_correction, ladder_head_fit, and deck_doctor all forward [gw] onebody_file."""
    import file_io.onebody as onebody_io
    from gw import head_correction, qsgw_head
    from lxkit.deck_doctor import required_input_paths

    custom_ob = tmp_path / "alt" / "custom_onebody.h5"
    _write_onebody(custom_ob, groups=("kin_ion", "dipole", "parallel_transport"), nb=12)

    cfg = _make_cfg(tmp_path, onebody_file=str(custom_ob), qp_solver="self_consistent")
    wfn, sym = _make_wfn(), _make_sym()
    meta = SimpleNamespace(b_id_0=0, b_id_4_chi_user=12, nk_tot=4)

    # 1. qsgw_head._explicit_dipole_or_onebody_path + head_source + load_dft_dipole_head
    assert qsgw_head._explicit_dipole_or_onebody_path(cfg) == str(custom_ob)
    cfg_both = _make_cfg(tmp_path, onebody_file=str(custom_ob), dipole_file=str(tmp_path / "dip_override.h5"))
    assert qsgw_head._explicit_dipole_or_onebody_path(cfg_both) == str(tmp_path / "dip_override.h5")

    src = qsgw_head.head_source(cfg, wfn=wfn, meta=meta, input_dir=str(tmp_path), mesh=None)
    assert src.velocity_path == str(custom_ob)

    seen_load_dip = []
    monkeypatch.setattr(
        qsgw_head,
        "read_authenticated_dipole_velocity",
        lambda path, **kw: (seen_load_dip.append(path) or np.zeros((3, 4, 12, 12))),
    )
    qsgw_head.load_dft_dipole_head(str(tmp_path), mesh=None, wfn=wfn, meta=meta, config=cfg)
    assert seen_load_dip == [str(custom_ob)]

    # 2. head_correction.HeadResolver._params carries onebody_file; resolve_head_sample & resolve_head_S_cart forward it
    seen_res = []
    orig_resolve = onebody_io.resolve_onebody_path

    def _spy_resolve(run_dir, explicit_path=None, **kw):
        seen_res.append((str(run_dir), explicit_path, kw.get("component")))
        return orig_resolve(run_dir, explicit_path, **kw)

    monkeypatch.setattr(onebody_io, "resolve_onebody_path", _spy_resolve)

    # resolve_head_sample: pass custom onebody_file in params; stop cleanly when build_S_cart_omega runs
    seen_s_path = []
    monkeypatch.setattr(
        head_correction,
        "build_S_cart_omega",
        lambda _wfn, _sym, _meta, _params, dpath, _w, **kw: (
            seen_s_path.append(dpath) or np.eye(3, dtype=np.complex128)
        ),
    )
    monkeypatch.setattr(
        head_correction,
        "compute_q0_averages",
        lambda *a, **kw: (1.0 + 0j, 0.5 + 0j),
    )
    head_correction.resolve_head_sample(
        {"wcoul0_source": "s_tensor", "onebody_file": str(custom_ob)},
        str(tmp_path), wfn, sym, meta, lambda *_: None, 0.0,
    )
    assert seen_s_path[-1] == str(custom_ob)

    # resolve_head_S_cart forwards onebody_file too
    S_out, _ = head_correction.resolve_head_S_cart(
        None,
        input_file=str(tmp_path / "lorrax.in"),
        wfn=wfn, sym=sym, meta=meta,
        params={"onebody_file": str(custom_ob)},
        print_fn=lambda *_: None,
    )
    assert S_out is not None
    assert seen_s_path[-1] == str(custom_ob)
    assert any(exp == str(custom_ob) and comp == "dipole" for _, exp, comp in seen_res)

    # HeadResolver._params propagates onebody_file from config.paths
    cfg_hr = _make_cfg(tmp_path, onebody_file=str(custom_ob))
    cfg_hr.bispinor_gw = "bare_transverse"
    cfg_hr.do_screened = True
    cfg_hr.head.wcoul0_eta = 0.0
    cfg_hr.head.whead_imfreq = None
    cfg_hr.head.head_minibz_average = False
    hr = head_correction.HeadResolver(cfg_hr, str(tmp_path), wfn, sym, meta, lambda *_: None)
    assert hr._params["onebody_file"] == str(custom_ob)

    # ladder_head_fit.build_ladder_head_fit forwards onebody_file into resolve_onebody_path
    import bse.w_ladder as w_ladder_mod
    from gw import ladder_head_fit

    class _StopAfterLadderDipole(Exception):
        pass

    ladder_dip = []

    def _spy_prepare_ladder(*a, head_dipole_path=None, **kw):
        ladder_dip.append(head_dipole_path)
        raise _StopAfterLadderDipole()

    monkeypatch.setattr(w_ladder_mod, "prepare_ladder_head", _spy_prepare_ladder)
    meta_lad = SimpleNamespace(b_id_0=0, b_id_4_chi_user=12, nk_tot=4, nelec=4, cell_volume=10.0, nspinor_wfnfile=1)
    with pytest.raises(_StopAfterLadderDipole):
        ladder_head_fit.build_ladder_head_fit(
            str(tmp_path / "tmp" / "interactions.h5"),
            cfg_hr, meta_lad, None, hr, identity="test", wfn=wfn,
        )
    assert ladder_dip == [str(custom_ob)]

    # 3. deck_doctor.required_input_paths respects onebody_file, onebody.h5, and interp_points.dat
    deck = tmp_path / "lorrax.in"
    rows_custom = {r.role: r.path for r in required_input_paths(cfg, deck, n_rmu=8)}
    assert rows_custom["mean-field Hamiltonian"] == custom_ob.resolve()
    assert rows_custom["long-wave dipoles"] == custom_ob.resolve()
    assert rows_custom["parallel transport"] == custom_ob.resolve()

    # Canonical onebody.h5 + interp_points.dat beside deck when onebody_file is empty
    canon_ob = tmp_path / "onebody.h5"
    canon_ip = tmp_path / "interp_points.dat"
    canon_ob.write_bytes(b"")
    canon_ip.write_text("0 0 0\n", encoding="utf-8")
    cfg_canon = _make_cfg(tmp_path, onebody_file="", qp_solver="self_consistent")
    cfg_canon.paths.centroids_file = str(tmp_path / "centroids_frac.txt")
    rows_canon = {r.role: r.path for r in required_input_paths(cfg_canon, deck, n_rmu=8)}
    assert rows_canon["ISDF centroids"] == canon_ip.resolve()
    assert rows_canon["mean-field Hamiltonian"] == canon_ob.resolve()
    assert rows_canon["long-wave dipoles"] == canon_ob.resolve()
    assert rows_canon["parallel transport"] == canon_ob.resolve()


# ==========================================================================
# Bug #8: V_scr_ready default False, gating predicates, and 0D onebody deck
# ==========================================================================


def test_bug8_v_scr_ready_defaults_false_in_probe_restart_state(tmp_path):
    """V_qmunu_scr without root V_scr_ready=True must NOT satisfy split screened_coulomb_cutoff."""
    from gw.restart_state import probe_restart_state

    tdir = tmp_path / "tmp"
    tdir.mkdir()
    bundle = tdir / "interactions.h5"
    with h5py.File(bundle, "w") as h5:
        set_commit_state(h5, True)
        dv = h5.create_dataset("V_qmunu", data=np.zeros((2, 4, 4), dtype=np.complex128))
        dv.attrs["V_ready"] = True
        # V_qmunu_scr dataset exists, but root V_scr_ready attr is MISSING (interrupted write!)
        h5.create_dataset("V_qmunu_scr", data=np.zeros((2, 4, 4), dtype=np.complex128))

    cfg = _make_cfg(tmp_path, restart=True, compute_mode="tangential", scr_cut=10.0)
    wfn, sym = _make_wfn(), _make_sym()
    meta = SimpleNamespace(n_rmu=4)

    plan_bad = probe_restart_state(
        cfg, wfn=wfn, sym=sym, meta=meta, band_slices=None,
        centroid_basis=None, tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_bad.reuse_isdf_tensors is False
    assert any("V_qmunu_scr" in err for err in plan_bad.fatal_errors)

    # Once root V_scr_ready = True is committed, restart=true succeeds cleanly
    with h5py.File(bundle, "a") as h5:
        h5.attrs["V_scr_ready"] = True
    plan_ok = probe_restart_state(
        cfg, wfn=wfn, sym=sym, meta=meta, band_slices=None,
        centroid_basis=None, tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_ok.reuse_isdf_tensors is True
    assert plan_ok.fatal_errors == ()


def test_bug8_preprocessing_gating_x_only_dft_velocity_metal_dftu_and_hall(tmp_path):
    """Verify exact need_dipole, need_pt, and need_hall gates in probe_preprocessing_state."""
    from gw.gw_config import ComputeMode
    from gw.restart_state import probe_preprocessing_state

    sym = _make_sym()
    wfn_ins = _make_wfn(metallic=False, lda_plus_u=False)
    wfn_metal = _make_wfn(metallic=True, lda_plus_u=False)
    wfn_dftu = _make_wfn(metallic=False, lda_plus_u=True)

    # 1. HF x_only does NOT require dipole (nor PT, nor Hall)
    cfg_hf = _make_cfg(tmp_path, compute_mode=ComputeMode.X_ONLY, qp_solver="self_consistent", bispinor=True)
    p_hf = probe_preprocessing_state(cfg_hf, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert p_hf.required_onebody_groups == ("kin_ion",)
    assert p_hf.need_onebody_groups == ("kin_ion",)

    # 2. QSGW with head_update="dft_velocity" does NOT require parallel_transport
    cfg_dv = _make_cfg(tmp_path, compute_mode=ComputeMode.TANGENTIAL, qp_solver="self_consistent", head_update="dft_velocity")
    p_dv = probe_preprocessing_state(cfg_dv, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert p_dv.required_onebody_groups == ("kin_ion", "dipole")

    # 3. QSGW with head_update="parallel_transport" DOES require parallel_transport
    cfg_pt = _make_cfg(tmp_path, compute_mode=ComputeMode.TANGENTIAL, qp_solver="self_consistent", head_update="parallel_transport")
    p_pt = probe_preprocessing_state(cfg_pt, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert p_pt.required_onebody_groups == ("kin_ion", "dipole", "parallel_transport")

    # 4. Bispinor metal does NOT force hall
    cfg_4c = _make_cfg(tmp_path, compute_mode=ComputeMode.TANGENTIAL, bispinor=True)
    p_met = probe_preprocessing_state(cfg_4c, wfn=wfn_metal, sym=sym, material_class="metal")
    assert "hall" not in p_met.required_onebody_groups
    assert p_met.required_onebody_groups == ("kin_ion", "dipole")

    # 5. Bispinor DFT+U (via wfn.lda_plus_u OR config.hubbard_input) does NOT force hall
    p_u1 = probe_preprocessing_state(cfg_4c, wfn=wfn_dftu, sym=sym, material_class="insulator")
    assert "hall" not in p_u1.required_onebody_groups
    cfg_4c_u = _make_cfg(tmp_path, compute_mode=ComputeMode.TANGENTIAL, bispinor=True, hubbard_input="scf.in")
    p_u2 = probe_preprocessing_state(cfg_4c_u, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert "hall" not in p_u2.required_onebody_groups

    # 6. Bispinor insulator without Hubbard DOES include hall, and reuses committed /hall
    p_hall_miss = probe_preprocessing_state(cfg_4c, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert p_hall_miss.required_onebody_groups == ("kin_ion", "dipole", "hall")
    assert "hall" in p_hall_miss.need_onebody_groups

    _write_onebody(tmp_path / "onebody.h5", groups=("kin_ion", "dipole", "hall"), nb=12)
    p_hall_hit = probe_preprocessing_state(cfg_4c, wfn=wfn_ins, sym=sym, material_class="insulator")
    assert p_hall_hit.required_onebody_groups == ("kin_ion", "dipole", "hall")
    assert p_hall_hit.need_onebody_groups == ()


def test_bug8_get_onebody_mtxels_passes_allow_0d_true(tmp_path, monkeypatch):
    """run_onebody_in_process reads the input deck with allow_0d=True for 0D molecular boxes."""
    import psp.get_onebody_mtxels as ob_mod

    ob_mod._load_deps()
    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "0d"\n'
        "\n[gw]\n"
        "number_bands = 8\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )

    seen_calls = []
    orig_reader = ob_mod.read_cohsex_input

    class _StopAfterRead(Exception):
        pass

    def _spy_reader(path, **kw):
        seen_calls.append((path, dict(kw)))
        params = orig_reader(path, **kw)
        assert int(params["sys_dim"]) == 0
        raise _StopAfterRead()

    monkeypatch.setattr(ob_mod, "read_cohsex_input", _spy_reader)
    with pytest.raises(_StopAfterRead):
        ob_mod.run_onebody_in_process(
            input_file=str(deck),
            out_path=str(tmp_path / "onebody.h5"),
            mesh=SimpleNamespace(),
            components=("kin_ion",),
        )
    assert len(seen_calls) == 1
    assert seen_calls[0][1].get("allow_0d") is True


# ==========================================================================
# Bug #9: kmeans_cli.main resolves [interp_points] before validate_mode_policy & report_path
# ==========================================================================


def test_bug9_kmeans_cli_resolves_deck_before_report_path_and_validates_values(tmp_path, monkeypatch):
    """kmeans_cli.main uses [interp_points] density_mode='current' for interp_points_current.out and rejects invalid tokens."""
    from centroid import kmeans_cli

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        "number_bands = 16\n"
        "nval = 4\n"
        "ncond = 4\n"
        "\n[interp_points]\n"
        'density_mode = "current"\n'
        'refine = "coulomb"\n'
        "n_points = 64\n",
        encoding="utf-8",
    )

    captured = {}

    class _DummyRunSession:
        def __init__(self, runtime, name, report_cls, report_path, **kw):
            captured["report_path"] = report_path
            captured["stages"] = kw.get("stages")

        def __enter__(self):
            return SimpleNamespace(report=SimpleNamespace())

        def __exit__(self, *exc):
            return False

    @contextmanager
    def _dummy_stage_seq(total):
        captured["stage_total"] = total
        yield SimpleNamespace()

    def _fake_select_and_report(args, run, stages, *, resolved_deck=None):
        captured["density_mode"] = args.density_mode
        captured["refine"] = args.refine
        captured["n_centroids"] = args.n_centroids
        captured["resolved_deck"] = resolved_deck
        return "ok"

    monkeypatch.setattr(kmeans_cli, "_ensure_runtime", kmeans_cli._load_deps)
    monkeypatch.setattr(kmeans_cli, "RUNTIME", SimpleNamespace())
    monkeypatch.setattr(kmeans_cli, "RunSession", _DummyRunSession)
    monkeypatch.setattr(kmeans_cli, "_select_and_report", _fake_select_and_report)
    import common.preprocessing_output as po
    monkeypatch.setattr(po, "StageSequence", _dummy_stage_seq)

    # Passing --sketch-rows 128 proves _resolve_deck sets n_centroids=64 BEFORE validate_mode_policy
    # (validate_mode_policy refuses --sketch-rows > 0 when n_centroids == 'auto').
    out = kmeans_cli.main(["-i", str(deck), "--sketch-rows", "128"])
    assert out == "ok"
    assert Path(captured["report_path"]).name == "interp_points_current.out"
    assert captured["density_mode"] == "current"
    assert captured["refine"] == "coulomb"
    assert captured["n_centroids"] == 64
    assert kmeans_cli.REFINE_STAGE in captured["stages"]
    assert captured["resolved_deck"] is not None

    # Invalid refine or density_mode in [interp_points] raises ValueError explicitly
    bad_refine = tmp_path / "bad_refine.in"
    bad_refine.write_text(
        "[system]\ncoulomb_truncation = '3d'\n"
        "[gw]\nncond = 4\n"
        "[interp_points]\nrefine = 'bogus'\n",
        encoding="utf-8",
    )
    parser = kmeans_cli.build_parser()
    a_bad_r = parser.parse_args(["-i", str(bad_refine)])
    with pytest.raises(ValueError, match="GATE (toml_invalid_value|interp_points_invalid_refine)"):
        kmeans_cli._resolve_deck(a_bad_r)

    bad_dm = tmp_path / "bad_dm.in"
    bad_dm.write_text(
        "[system]\ncoulomb_truncation = '3d'\n"
        "[gw]\nncond = 4\n"
        "[interp_points]\ndensity_mode = 'bogus'\n",
        encoding="utf-8",
    )
    a_bad_d = parser.parse_args(["-i", str(bad_dm)])
    with pytest.raises(ValueError, match="GATE (toml_invalid_value|interp_points_invalid_density_mode)"):
        kmeans_cli._resolve_deck(a_bad_d)


# ==========================================================================
# Bug #12: downfold_run stages lorrax.in; file_io.paths rank-0 broadcast + zero JAX import
# ==========================================================================


def test_bug12_downfold_stages_lorrax_in_for_toml_parent(tmp_path):
    """stage_bse_deck stages canonical lorrax.in (not lorrax.toml) for TOML parent decks."""
    from gw.downfold import BandWindow
    from gw.downfold_run import stage_bse_deck

    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    (parent_dir / "WFN.h5").write_bytes(b"")
    parent_deck = parent_dir / "lorrax.in"
    parent_deck.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "3d"\n'
        "\n[gw]\n"
        "number_bands = 16\n"
        "nval = 4\n"
        "ncond = 4\n"
        "\n[bse]\n"
        "nval = 2\n"
        "ncond = 2\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "child"
    child_cent = out_dir / "tmp" / "interp_points_downfold.dat"
    child_cent.parent.mkdir(parents=True)
    child_cent.write_text("# pts\n0 0 0\n", encoding="utf-8")

    staged = stage_bse_deck(
        str(parent_deck),
        str(out_dir),
        str(child_cent),
        window=BandWindow(left=(2, 6), right=(2, 6)),
        n_occ=4,
    )
    assert Path(staged).name == "lorrax.in"
    assert (out_dir / "lorrax.in").is_file()
    assert not (out_dir / "lorrax.toml").exists()


def test_bug12_file_io_paths_no_jax_import_and_rank0_broadcast_when_distributed(tmp_path, monkeypatch):
    """file_io.paths never imports jax on module load/single-process, and routes P>1 probes via rank0_read."""
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    probe_code = (
        "import sys; "
        "import file_io.paths as p; "
        "assert 'jax' not in sys.modules; "
        f"p.resolve_interactions_path({str(tmp_path)!r}); "
        f"p.resolve_zeta_path({str(tmp_path)!r}); "
        f"p.resolve_v_bispinor_path({str(tmp_path)!r}); "
        f"p.resolve_interp_points_path({str(tmp_path)!r}); "
        f"p.resolve_qp_rotations_path({str(tmp_path)!r}); "
        "assert 'jax' not in sys.modules; "
        "print('NO_JAX_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", probe_code], env=env, text=True)
    assert "NO_JAX_OK" in out

    # Multi-rank (jax.process_count() > 1): read-side resolvers go through common.collectives.rank0_read
    import common.collectives as coll
    import file_io.paths as paths_mod

    tdir = tmp_path / "tmp"
    tdir.mkdir()
    (tdir / "isdf_tensors_64.h5").write_bytes(b"")
    (tdir / "zeta_q.h5").write_bytes(b"")
    (tdir / "v_q_bispinor.h5").write_bytes(b"")
    (tmp_path / "centroids_frac_64.txt").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "qp_wfn_rotations.h5").write_bytes(b"")

    stages_called: list[str] = []

    def _fake_rank0_read(path, *, stage, read):
        stages_called.append(stage)
        # Round-trip through JSON list just like real rank0_read
        res = read()
        return [res[0], list(res[1]) if res[1] is not None else None]

    fake_jax = SimpleNamespace(process_count=lambda: 4)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setattr(coll, "rank0_read", _fake_rank0_read)

    assert Path(paths_mod.resolve_interactions_path(tdir)).name == "isdf_tensors_64.h5"
    assert Path(paths_mod.resolve_zeta_path(tdir)).name == "zeta_q.h5"
    assert Path(paths_mod.resolve_v_bispinor_path(tdir)).name == "v_q_bispinor.h5"
    assert Path(paths_mod.resolve_interp_points_path(tmp_path)).name == "centroids_frac_64.txt"
    assert Path(paths_mod.resolve_qp_rotations_path(tmp_path)).name == "qp_wfn_rotations.h5"

    assert stages_called == [
        "paths.resolve_interactions",
        "paths.resolve_zeta",
        "paths.resolve_v_bispinor",
        "paths.resolve_interp_points",
        "paths.resolve_qp_rotations",
    ]

    # for_write=True skips rank0_read completely
    stages_called.clear()
    assert Path(paths_mod.resolve_interactions_path(tdir, for_write=True)).name == "interactions.h5"
    assert Path(paths_mod.resolve_zeta_path(tdir, for_write=True)).name == "zeta.h5"
    assert Path(paths_mod.resolve_v_bispinor_path(tdir, for_write=True)).name == "v_bispinor.h5"
    assert Path(paths_mod.resolve_interp_points_path(tmp_path, for_write=True)).name == "interp_points.dat"
    assert stages_called == []


def test_input_preflight_reads_dipole_format_version_from_onebody_group(tmp_path):
    """Canonical onebody.h5 stores dipole format_version=2 on /dipole (not root /); preflight must read grp.attrs."""
    import h5py
    from common.input_preflight import InputFileSpec, validate_input_files
    from file_io.dipole import DIPOLE_FORMAT_ATTR, DIPOLE_FORMAT_VERSION

    # 1. Canonical onebody.h5: /dipole has format_version=2, root / has only onebody_format_version=1.
    ob_path = tmp_path / "onebody.h5"
    with h5py.File(ob_path, "w") as h5:
        h5.attrs["onebody_format_version"] = 1
        h5.attrs["wfn_fingerprint"] = "deadbeef" * 8
        grp = h5.create_group("dipole")
        grp.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        grp.attrs["prov_wfn_sha256"] = "deadbeef" * 8
        grp.create_dataset("dipole_cart", data=np.zeros((3, 4, 8, 8), dtype=np.complex128))

    rows = validate_input_files(
        [
            InputFileSpec(
                role="dipoles",
                path=str(ob_path),
                kind="dipole",
                expected_wfn_fingerprint="deadbeef" * 8,
                min_bands=8,
            )
        ],
        collective=False,
    )
    assert len(rows) == 1
    assert "WFN ok" in rows[0].details

    # 2. Legacy v1 dipole.h5 (no format_version stamp) is still refused.
    old_dip = tmp_path / "dipole_v1.h5"
    with h5py.File(old_dip, "w") as h5:
        h5.create_dataset("dipole_cart", data=np.zeros((3, 4, 8, 8), dtype=np.complex128))
    with pytest.raises(ValueError, match="GATE dipole_format_version"):
        validate_input_files(
            [InputFileSpec(role="dipoles", path=str(old_dip), kind="dipole")],
            collective=False,
        )
