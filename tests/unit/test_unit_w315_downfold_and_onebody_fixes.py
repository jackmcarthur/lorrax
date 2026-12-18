"""Regression tests for LORRAX 1.0 release fixes:

1. ``lorrax downfold`` canonical ``tmp/interactions.h5`` discovery in
   ``downfold_report._resolve_restart_file_host``, 1.0 ``lorrax.in`` /
   ``lorrax bse`` staging & hints, unset ``output_restart`` defaulting,
   ``lr_channels.begin`` canonical ``zeta.h5`` / ``interactions.h5`` resolution,
   and ``common.input_preflight`` 1.0 hints.
2. Zero silent data loss in ``do_preprocessing`` and direct
   ``psp.get_onebody_mtxels.run_onebody_in_process`` partial ``onebody.h5``
   upgrades (e.g. preserving ``/kin_ion`` and ``/dipole`` when adding
   ``/parallel_transport``).
3. Canonical ``tmp/screening/`` and ``tmp/sc_seed/`` write paths with
   transparent legacy ``tmp/mpa/`` and ``sc_seed/`` read fallbacks, dead MPA
   string scrubbing, and ``K POINTS`` verbose gating in ``gw_jax``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"


def _write_committed_onebody(
    path: Path,
    *,
    groups=("kin_ion", "dipole"),
    nb: int = 8,
    nk: int = 4,
    wfn_fp: str | None = None,
    pt_complete: int = 1,
) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("lorrax_io_committed", data=np.array([1], dtype=np.int32))
        f.attrs["onebody_components"] = ",".join(groups)
        if wfn_fp is not None:
            f.attrs["wfn_fingerprint"] = wfn_fp
        if "kin_ion" in groups:
            g = f.create_group("kin_ion")
            ds = g.create_dataset("kin_ion", data=np.ones((nk, nb, nb), dtype=np.complex128))
            ds.attrs["nb"] = nb
            g.attrs["complete"] = 1
        if "dipole" in groups:
            g = f.create_group("dipole")
            g.create_dataset("dipole_cart", data=2.0 * np.ones((3, nk, nb, nb), dtype=np.complex128))
            g.attrs["complete"] = 1
        if "parallel_transport" in groups:
            g = f.create_group("parallel_transport")
            g.create_dataset("links_ibz", data=np.zeros((2, 3, nb, nb), dtype=np.complex128))
            g.create_dataset("complete", data=np.int32(pt_complete))
            g.create_dataset("connection_complete", data=np.int32(pt_complete))
            g.create_dataset("band_stop", data=np.int32(nb))
        if "hall" in groups:
            g = f.create_group("hall")
            g.create_dataset("sigma_H_cart", data=np.zeros((3, 3), dtype=np.float64))
            g.create_dataset("complete", data=np.int32(1))


def _make_stub_wfn_and_sym(nbands: int = 8, nelec: int = 4, nk: int = 4, nk_ibz: int = 2):
    wfn = SimpleNamespace(
        nbands=nbands,
        nelec=nelec,
        kgrid=(2, 2, 1),
        shift=(0.0, 0.0, 0.0),
        kpoints=np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]],
            dtype=np.float64,
        ),
        kweights=np.full(nk, 1.0 / nk, dtype=np.float64),
        fft_grid=(8, 8, 8),
        ecutwfc=20.0,
        nspinor=1,
        nspin=1,
        cell_volume=100.0,
        occs=np.concatenate([np.ones(nelec), np.zeros(nbands - nelec)])[None, None, :],
        energies=np.linspace(-1.0, 1.0, nk * nbands).reshape(1, nk, nbands),
    )
    sym = SimpleNamespace(
        nk_red=nk_ibz,
        nk_tot=nk,
        n_sym=2,
        Rinv_grid=np.stack([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)], axis=0),
        translations=np.zeros((2, 3), dtype=np.float64),
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        trs_allowed=True,
        has_inversion=True,
        k_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        k_irr_weights=np.array([0.25, 0.75], dtype=np.float64),
        k_full_frac=wfn.kpoints,
        q_irr_full_idx=np.arange(nk_ibz, dtype=np.int32),
        irr_idx_k=np.array([0, 1, 1, 1], dtype=np.int32),
        sym_idx_k=np.array([0, 0, 1, 1], dtype=np.int32),
    )
    return wfn, sym


# ============================================================================
# 1. Critical Bug #1: downfold tmp/interactions.h5, lr_channels, & 1.0 staging
# ============================================================================


def test_downfold_host_resolver_prefers_interactions_and_falls_back_to_legacy(tmp_path):
    """_resolve_restart_file_host resolves tmp/interactions.h5 first with legacy fallback."""
    from gw.downfold_report import _resolve_restart_file_host, run_dir_of
    from gw.downfold_run import resolve_restart_file

    # Legacy-only directory -> transparent fallback to tmp/isdf_tensors_*.h5
    d_leg = tmp_path / "gw_legacy"
    (d_leg / "tmp").mkdir(parents=True)
    leg = d_leg / "tmp" / "isdf_tensors_24.h5"
    leg.write_bytes(b"legacy")
    assert _resolve_restart_file_host(str(d_leg)) == str(leg.resolve())
    assert run_dir_of(str(leg)) == str(d_leg.resolve())

    # Canonical tmp/interactions.h5 added -> preferred over legacy!
    canon = d_leg / "tmp" / "interactions.h5"
    canon.write_bytes(b"canon")
    assert _resolve_restart_file_host(str(d_leg)) == str(canon.resolve())
    assert _resolve_restart_file_host(str(d_leg / "tmp")) == str(canon.resolve())
    assert run_dir_of(str(canon)) == str(d_leg.resolve())

    # Multiple legacy bundles without canonical -> ambiguity refusal
    d_amb = tmp_path / "gw_ambig"
    (d_amb / "tmp").mkdir(parents=True)
    (d_amb / "tmp" / "isdf_tensors_16.h5").write_bytes(b"a")
    (d_amb / "tmp" / "isdf_tensors_32.h5").write_bytes(b"b")
    with pytest.raises(ValueError, match="GATE downfold_bundle_ambiguous"):
        _resolve_restart_file_host(str(d_amb))

    # Empty directory -> accurate 1.0 hint (NO retired write_restart_tensors = true!)
    d_empty = tmp_path / "gw_empty"
    d_empty.mkdir()
    for fn in (_resolve_restart_file_host, resolve_restart_file):
        with pytest.raises(FileNotFoundError) as exc_info:
            fn(str(d_empty))
        msg = str(exc_info.value)
        assert "GATE downfold_bundle_missing" in msg
        assert "interactions.h5" in msg
        assert "lorrax gw" in msg
        assert "write_restart_tensors = true" not in msg


def test_downfold_report_and_stage_bse_deck_1_0_strings_and_output_default(tmp_path):
    """DOWNFOLD_STAGES unnumbered, stage_bse_deck writes lorrax.in for TOML parents, report uses lorrax bse."""
    from common.input_preflight import _REMEDIES
    from gw.downfold_report import DOWNFOLD_STAGES, DownfoldProductionReport
    from gw.downfold_run import stage_bse_deck

    # 1. No redundant "1. " prefixes in DOWNFOLD_STAGES
    import re
    for title, _tag in DOWNFOLD_STAGES:
        assert not re.match(r"^\d+\.\s", title), f"unexpected numbered prefix in {title!r}"

    # 2. stage_bse_deck writes lorrax.in for TOML parents (both lorrax.in and legacy lorrax.toml)
    for parent_name in ("lorrax.in", "lorrax.toml"):
        p_dir = tmp_path / f"parent_{parent_name.replace('.', '_')}"
        p_dir.mkdir()
        (p_dir / "WFN.h5").write_bytes(b"stub")
        parent_deck = p_dir / parent_name
        parent_deck.write_text(
            '[system]\nwfn_file = "WFN.h5"\ncoulomb_truncation = "none"\n'
            '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
            'number_bands = 16\nnval = 2\nncond = 2\n'
            '[bse]\nnval = 2\nncond = 2\n',
            encoding="utf-8",
        )
        out_dir = tmp_path / f"child_{parent_name.replace('.', '_')}"
        cent_small = out_dir / "tmp" / "interp_points_small.dat"
        cent_small.parent.mkdir(parents=True)
        cent_small.write_text("0 0 0\n", encoding="utf-8")

        staged = stage_bse_deck(str(parent_deck), str(out_dir), str(cent_small))
        assert os.path.basename(staged) == "lorrax.in"
        assert Path(staged).is_file()

    # Legacy INI parent still stages bse.in for backward compatibility
    ini_dir = tmp_path / "parent_ini"
    ini_dir.mkdir()
    ini_deck = ini_dir / "gw.in"
    ini_deck.write_text("[cohsex]\nwfn_file = WFN.h5\n", encoding="utf-8")
    out_ini = tmp_path / "child_ini"
    staged_ini = stage_bse_deck(str(ini_deck), str(out_ini), str(out_ini / "c.dat"))
    assert os.path.basename(staged_ini) == "bse.in"

    # 3. DownfoldProductionReport emits lorrax.in and `lorrax bse` (never python -m bse.bse_jax)
    rep_path = tmp_path / "downfold.out"
    rep = DownfoldProductionReport(str(rep_path), runtime=None, debug=False, stdout=lambda *a, **k: None)
    cfg_stub = SimpleNamespace(
        mode="overlap",
        plan="auto",
        band_range_left=(2, 6),
        band_range_right=(2, 6),
        bse_val_bands=None,
        bse_cond_bands=None,
        window_spelling="band_range=2:6",
        mu_small=16,
        downfold_rcond=1e-8,
        downfold_tolerance_mev=1.0,
        w0_lr_file="",
        report_residual=False,
        residual_refuse_above=None,
        write_bse_deck=True,
        centroids_file_small="",
        parent_centroids_file="",
        downfold_select_tol=None,
        memory_per_device_gb=0.0,
    )
    res_stub = SimpleNamespace(
        source_file=str(tmp_path / "gw" / "tmp" / "interactions.h5"),
        output_file=str(tmp_path / "downfold" / "tmp" / "interactions.h5"),
        mu_large=64,
        mu_small=16,
        n_q=4,
        nk_tot=8,
        q_storage="ibz",
        rank_per_q=np.array([16, 16, 16, 16]),
        kappa_per_q=np.array([10.0, 10.0, 10.0, 10.0]),
        window_left=(2, 6),
        window_right=(2, 6),
        n_occ=4,
        wrote_w0_lr=True,
        wrote_head_wings=True,
        eps_w={},
        bse_deck_file=str(tmp_path / "downfold" / "lorrax.in"),
    )
    rep.input_parameters(cfg_stub)
    rep.downfold_results(cfg_stub, res_stub)
    rep.close()
    txt = rep_path.read_text(encoding="utf-8")
    assert "yes (stage lorrax.in)" in txt
    assert "lorrax bse" in txt
    assert "python -u -m bse.bse_jax" not in txt
    assert "lorrax-bse" not in txt

    # 4. input_preflight _REMEDIES has zero stale lorrax.toml references
    for key, hint in _REMEDIES.items():
        assert "lorrax.toml" not in hint, f"stale lorrax.toml in _REMEDIES[{key!r}]: {hint}"


def test_downfold_run_defaults_unset_output_restart_to_downfold_subdir(tmp_path, monkeypatch):
    """When cfg.output_restart is unset/empty, downfold_run.run_downfold defaults to <base>/downfold."""
    from gw import downfold_run as dr

    dr._load_deps()
    parent_dir = tmp_path / "gw_run"
    (parent_dir / "tmp").mkdir(parents=True)
    bundle = parent_dir / "tmp" / "interactions.h5"
    bundle.write_bytes(b"")
    deck_p = parent_dir / "lorrax.in"
    deck_p.write_text("", encoding="utf-8")

    created_dirs: list[str] = []

    class _StopAfterMkdir(RuntimeError):
        pass

    def _spy_rank0_tx(path, *, stage, write, **kw):
        if stage == "downfold.mkdir":
            created_dirs.append(os.path.abspath(path))
            raise _StopAfterMkdir(path)
        return write()

    monkeypatch.setattr(dr, "rank0_read_payload", lambda _p, *, stage, read, mesh=None: read())
    monkeypatch.setattr(dr, "rank0_transaction", _spy_rank0_tx)

    cfg = SimpleNamespace(
        source_restart=str(parent_dir),
        output_restart=None,
        input_path=str(deck_p),
        mode="auto",
        memory_per_device_gb=0.0,
    )
    with pytest.raises(_StopAfterMkdir):
        dr.run_downfold(cfg, mesh_xy=SimpleNamespace(size=1))

    assert created_dirs == [os.path.abspath(str(parent_dir / "downfold" / "tmp"))]


def test_lr_channels_begin_resolves_canonical_interactions_and_zeta(tmp_path, monkeypatch, caplog):
    """lr_channels.begin resolves canonical tmp/interactions.h5 & tmp/zeta.h5 with legacy fallbacks."""
    import file_io.restart_bundle as rb
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    canon_inter = tmp_dir / "interactions.h5"
    canon_inter.write_bytes(b"canon")
    canon_zeta = tmp_dir / "zeta.h5"
    canon_zeta.write_bytes(b"zeta")

    seen: dict[str, list[str]] = {"bare_paths": [], "zeta_paths": []}

    def _spy_read_bare(path, *, mesh=None):
        seen["bare_paths"].append(os.path.abspath(str(path)))
        return None

    def _spy_agreed_exists(path, *, is_file=False, mesh=None, **kw):
        seen["zeta_paths"].append(os.path.abspath(str(path)))
        return False

    import file_io.commit_state as cs
    monkeypatch.setattr(rb, "read_bare_lr_channels", _spy_read_bare)
    monkeypatch.setattr(cs, "agreed_path_exists", _spy_agreed_exists)

    cfg = SimpleNamespace(
        input_dir=str(tmp_path),
        restart=True,
        write_restart_tensors=True,
        head=SimpleNamespace(mc_average_vcoul_body=False),
    )
    meta = SimpleNamespace(sys_dim=2, n_rmu=8, kgrid=(2, 1, 1), fft_grid=(4, 4, 4), mu_basis=None)

    with RQS.capture_scope(), caplog.at_level(logging.WARNING, logger="gw.lr_channels"):
        got = LC.begin(
            np.zeros((2, 8, 8), dtype=np.complex128),
            config=cfg, meta=meta, sym=None, centroid_indices=None, wedge=None, mesh_xy=None,
        )
    assert got is None
    assert seen["bare_paths"] == [str(canon_inter.resolve())]
    assert seen["zeta_paths"] == [str(canon_zeta.resolve())]
    # Warning message uses 1.0 file names, not retired write_restart_tensors = true
    assert any("W0_lr long-range channels skipped" in r.message for r in caplog.records)
    for r in caplog.records:
        msg_obj = getattr(r, "lorrax_message", None)
        if msg_obj is not None:
            assert "write_restart_tensors = true" not in str(getattr(msg_obj, "fix", ""))

    # Removing canonical files falls back transparently to legacy tmp/isdf_tensors_8.h5 + tmp/zeta_q.h5
    canon_inter.unlink()
    canon_zeta.unlink()
    leg_inter = tmp_dir / "isdf_tensors_8.h5"
    leg_inter.write_bytes(b"leg")
    leg_zeta = tmp_dir / "zeta_q.h5"
    leg_zeta.write_bytes(b"leg_zeta")
    seen["bare_paths"].clear()
    seen["zeta_paths"].clear()

    with RQS.capture_scope():
        LC.begin(
            np.zeros((2, 8, 8), dtype=np.complex128),
            config=cfg, meta=meta, sym=None, centroid_indices=None, wedge=None, mesh_xy=None,
        )
    assert seen["bare_paths"] == [str(leg_inter.resolve())]
    assert seen["zeta_paths"] == [str(leg_zeta.resolve())]


# ============================================================================
# 2. Critical Bug #2: Partial onebody.h5 upgrade preserves existing groups
# ============================================================================


def test_do_preprocessing_qsgw_upgrade_preserves_existing_onebody_groups(tmp_path, monkeypatch):
    """Upgrading G0W0 -> QSGW with restart='do_preprocessing' preserves /kin_ion and /dipole."""
    import gw.gw_jax as gw_jax
    import psp.get_onebody_mtxels as onebody_mod
    from gw.gw_config import LorraxConfig
    from gw.restart_state import probe_preprocessing_state

    (tmp_path / "interp_points.dat").write_text("0 0 0\n4 0 0\n", encoding="utf-8")
    ob_path = tmp_path / "onebody.h5"
    _write_committed_onebody(ob_path, groups=("kin_ion", "dipole"), nb=8, nk=4)

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        '[system]\n'
        'wfn_file = "WFN.h5"\n'
        'coulomb_truncation = "none"\n'
        '\n[gw]\n'
        'calculation = "qsgw"\n'
        'frequency_dependence = "tangential"\n'
        'restart = "do_preprocessing"\n'
        'number_bands = 8\n'
        'nval = 2\n'
        'ncond = 2\n',
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    wfn, sym = _make_stub_wfn_and_sym()

    pre_plan = probe_preprocessing_state(cfg.with_band_request(wfn, lambda *a, **k: None), wfn=wfn, sym=sym)
    assert pre_plan.need_onebody_groups == ("parallel_transport",)
    assert pre_plan.existing_onebody_groups == ("kin_ion", "dipole")

    seen_calls: list[tuple[tuple[str, ...], bool]] = []

    def _truncating_mode_w_builder(*, out_path, components=None, with_hall=False, **kw):
        """Simulates a mode='w' writer: if caller passed only ('parallel_transport',),
        /kin_ion and /dipole would be silently destroyed!"""
        comps = tuple(components or ())
        seen_calls.append((comps, bool(with_hall)))
        _write_committed_onebody(Path(out_path), groups=comps, nb=8, nk=4)
        return SimpleNamespace(out_path=str(out_path), components_written=comps, elapsed_s=0.1)

    monkeypatch.setattr(onebody_mod, "run_onebody_in_process", _truncating_mode_w_builder)

    rep = SimpleNamespace(path="gw.out", lines=[])
    cfg_out = gw_jax._run_do_preprocessing_if_needed(
        cfg, wfn, sym, "insulator", None, rep, lambda *_: None,
    )
    assert len(seen_calls) == 1
    assert set(seen_calls[0][0]) == {"kin_ion", "dipole", "parallel_transport"}
    assert Path(cfg_out.paths.onebody_file) == ob_path
    with h5py.File(ob_path, "r") as h5:
        assert "kin_ion" in h5 and "kin_ion" in h5["kin_ion"]
        assert "dipole" in h5 and "dipole_cart" in h5["dipole"]
        assert "parallel_transport" in h5 and "links_ibz" in h5["parallel_transport"]


def test_run_onebody_in_process_direct_partial_append_and_overlapping_rebuild(tmp_path):
    """Direct run_onebody_in_process(..., components=('parallel_transport',)) preserves /kin_ion & /dipole."""
    if not (_FIXTURE_NA / "WFN.h5").is_file():
        pytest.skip("fixture_na not available")

    import jax
    from jax.sharding import Mesh
    from psp.get_onebody_mtxels import run_onebody_in_process

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 emulated CPU JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        f'wfn_file = "{(_FIXTURE_NA / "WFN.h5").resolve()}"\n'
        'coulomb_truncation = "none"\n'
        "\n[gw]\n"
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        "number_bands = 8\n"
        "nval = 5\n"
        "ncond = 3\n",
        encoding="utf-8",
    )
    ob_path = tmp_path / "onebody.h5"

    # Step 1: initial build with /kin_ion and /dipole only
    r1 = run_onebody_in_process(
        input_file=str(deck),
        out_path=str(ob_path),
        mesh=mesh,
        components=("kin_ion", "dipole"),
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert set(r1.components_written) == {"kin_ion", "dipole"}
    with h5py.File(ob_path, "r") as h5:
        kin_ref = np.array(h5["kin_ion/kin_ion"][:])
        dip_ref = np.array(h5["dipole/dipole_cart"][:])
        assert int(h5.attrs["nb_kin"]) == 8
        assert int(h5.attrs["nb_head"]) == 8

    # Step 2: direct disjoint append of ONLY /parallel_transport (uses SlabIO mode="a")
    r2 = run_onebody_in_process(
        input_file=str(deck),
        out_path=str(ob_path),
        mesh=mesh,
        components=("parallel_transport",),
        pt_bands=8,
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert "parallel_transport" in r2.components_written
    with h5py.File(ob_path, "r") as h5:
        assert int(h5["lorrax_io_committed"][0]) == 1
        assert set(str(h5.attrs["onebody_components"]).split(",")) == {
            "kin_ion", "dipole", "parallel_transport",
        }
        assert int(h5.attrs["nb_kin"]) == 8
        assert int(h5.attrs["nb_head"]) == 8
        assert int(h5.attrs["nb_pt"]) == 8
        # Existing /kin_ion and /dipole preserved BIT-IDENTICALLY (never truncated!)
        np.testing.assert_array_equal(h5["kin_ion/kin_ion"][:], kin_ref)
        np.testing.assert_array_equal(h5["dipole/dipole_cart"][:], dip_ref)
        assert "parallel_transport" in h5
        assert int(h5["parallel_transport/connection_complete"][()]) == 1

    from file_io.onebody import probe_onebody_components
    probed = probe_onebody_components(ob_path, mesh=mesh)
    assert probed["kin_ion"]["complete"] is True
    assert probed["dipole"]["complete"] is True
    assert probed["parallel_transport"]["complete"] is True

    # Step 3: overlapping rebuild (e.g. incomplete /parallel_transport marked complete=0):
    # mode="w" MUST promote valid untouched /kin_ion and /dipole so they are NEVER lost!
    with h5py.File(ob_path, "a") as h5:
        if "complete" in h5["parallel_transport"]:
            del h5["parallel_transport/complete"]
        h5["parallel_transport"].create_dataset("complete", data=np.int32(0))
        h5["parallel_transport"].attrs["complete"] = np.int32(0)
        if "connection_complete" in h5["parallel_transport"]:
            del h5["parallel_transport/connection_complete"]
        h5["parallel_transport"].create_dataset("connection_complete", data=np.int32(0))

    r3 = run_onebody_in_process(
        input_file=str(deck),
        out_path=str(ob_path),
        mesh=mesh,
        components=("parallel_transport",),
        pt_bands=8,
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert set(r3.components_written) == {"kin_ion", "dipole", "parallel_transport"}
    with h5py.File(ob_path, "r") as h5:
        assert int(h5["lorrax_io_committed"][0]) == 1
        assert set(str(h5.attrs["onebody_components"]).split(",")) == {
            "kin_ion", "dipole", "parallel_transport",
        }
        np.testing.assert_allclose(h5["kin_ion/kin_ion"][:], kin_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(h5["dipole/dipole_cart"][:], dip_ref, rtol=0, atol=1e-12)
        assert int(h5["parallel_transport/connection_complete"][()]) == 1


# ============================================================================
# 3. tmp/screening/, tmp/sc_seed/, legacy read fallbacks, MPA scrub, K POINTS
# ============================================================================


def test_screening_and_sc_seed_canonical_paths_and_legacy_read_fallbacks(tmp_path):
    """New writes target tmp/screening & tmp/sc_seed; resume reads fall back to tmp/mpa & sc_seed."""
    from file_io.commit_state import set_commit_state
    from gw import sc_iteration as sc
    from gw.restart_state import (
        PlannedAction,
        probe_restart_state,
        resolve_sc_seed_dir,
        resolve_screening_dir,
    )

    tdir = tmp_path / "tmp"
    tdir.mkdir()

    # 1. Fresh write targets are ALWAYS canonical tmp/screening and tmp/sc_seed
    assert resolve_screening_dir(tdir, for_write=True) == str(tdir / "screening")
    assert resolve_sc_seed_dir(tmp_path, for_write=True) == str(tdir / "sc_seed")

    # 2. Legacy-only tmp/mpa/ and sc_seed/ -> read fallback picks them up cleanly
    leg_mpa = tdir / "mpa" / "oneshot_tangential"
    leg_mpa.mkdir(parents=True)
    (leg_mpa / "model.h5").write_bytes(b"old_model")
    assert resolve_screening_dir(tdir, for_write=False) == str(tdir / "mpa")
    # Even when legacy exists, for_write=True still targets tmp/screening!
    assert resolve_screening_dir(tdir, for_write=True) == str(tdir / "screening")

    leg_seed = tmp_path / "sc_seed"
    leg_seed.mkdir()
    (leg_seed / "sigma_mnk.h5").write_bytes(b"old_seed")
    with h5py.File(leg_seed / "sc_checkpoint.h5", "w") as h5:
        h5.create_dataset("res", data=np.zeros((3,), dtype=np.float64))
    assert resolve_sc_seed_dir(tmp_path, for_write=False) == str(leg_seed)
    assert resolve_sc_seed_dir(tmp_path, for_write=True) == str(tdir / "sc_seed")

    # Verify probe_restart_state detects legacy tmp/mpa & sc_seed on resume
    bundle = tdir / "interactions.h5"
    with h5py.File(bundle, "w") as h5:
        set_commit_state(h5, True)
        ds_v = h5.create_dataset("V_qmunu", data=np.zeros((2, 4, 4), dtype=np.complex128))
        ds_v.attrs["V_ready"] = True
        ds_w = h5.create_dataset("W0_qmunu", data=np.zeros((2, 4, 4), dtype=np.complex128))
        ds_w.attrs["W0_ready"] = True

    def _cfg(qp_solver="one_shot_dft", restart="auto"):
        return SimpleNamespace(
            input_dir=str(tmp_path),
            restart=(restart is True),
            restart_mode=restart,
            do_preprocessing=False,
            bispinor=False,
            compute_mode="tangential",
            qp_solver=qp_solver,
            write_restart_tensors=True,
            write_zeta_file=False,
            head=SimpleNamespace(bare_coulomb_cutoff=20.0, screened_coulomb_cutoff=None),
            sc=SimpleNamespace(max_iter=10),
            debug=SimpleNamespace(
                write_poles=False, write_wfn_h5=False, write_qsgw_datasets=False,
                sigma_omega_grid_debug=False,
            ),
            paths=SimpleNamespace(sigma_omega_h5_file=str(tmp_path / "sigma_mnk.h5")),
        )

    wfn, sym = _make_stub_wfn_and_sym()
    meta = SimpleNamespace(n_rmu=4)

    plan_leg_os = probe_restart_state(
        _cfg("one_shot_dft", "auto"), wfn=wfn, sym=sym, meta=meta,
        band_slices=None, centroid_basis=None,
        tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_leg_os.reuse_tangential_model == "committed"

    plan_leg_sc = probe_restart_state(
        _cfg("self_consistent", "auto"), wfn=wfn, sym=sym, meta=meta,
        band_slices=None, centroid_basis=None,
        tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_leg_sc.resume_sc_checkpoint == (str(leg_seed / "sigma_mnk.h5"), 2)

    # 3. Canonical tmp/screening/ and tmp/sc_seed/ populated -> preferred over legacy!
    canon_tang = tdir / "screening" / "oneshot_tangential"
    canon_tang.mkdir(parents=True)
    (canon_tang / "bank_receipt.json").write_text("{}", encoding="utf-8")
    assert resolve_screening_dir(tdir, for_write=False) == str(tdir / "screening")

    plan_canon_os = probe_restart_state(
        _cfg("one_shot_dft", "auto"), wfn=wfn, sym=sym, meta=meta,
        band_slices=None, centroid_basis=None,
        tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_canon_os.reuse_tangential_model == "bank_resume"
    t_chk = next(c for c in plan_canon_os.checks if c.key == "screening.tangential")
    assert t_chk.action is PlannedAction.RESUME
    assert "screening" in str(t_chk.path)

    canon_seed = tdir / "sc_seed"
    canon_seed.mkdir()
    (canon_seed / "sigma_mnk.h5").write_bytes(b"canon_seed")
    with h5py.File(canon_seed / "sc_checkpoint.h5", "w") as h5:
        h5.create_dataset("res", data=np.zeros((5,), dtype=np.float64))
    assert resolve_sc_seed_dir(tmp_path, for_write=False) == str(canon_seed)

    plan_canon_sc = probe_restart_state(
        _cfg("self_consistent", "auto"), wfn=wfn, sym=sym, meta=meta,
        band_slices=None, centroid_basis=None,
        tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_canon_sc.resume_sc_checkpoint == (str(canon_seed / "sigma_mnk.h5"), 4)

    # 4. retire_sc_checkpoint cleans BOTH canonical tmp/sc_seed/ and legacy sc_seed/
    sc.retire_sc_checkpoint(str(tmp_path))
    assert not (canon_seed / "sc_checkpoint.h5").exists()
    assert not (leg_seed / "sc_checkpoint.h5").exists()


def test_dead_mpa_strings_scrubbed_and_kpoints_gated_behind_verbose(tmp_path, monkeypatch):
    """Dead MPA wording is gone from gw_jax/production_report, and K POINTS requires verbose."""
    import gw.gw_jax as gw_jax
    from gw.gw_config import LorraxConfig
    from gw.production_report import (
        GWProductionReport,
        format_head_dft_summary,
        parameter_rows,
        tr_odd_sigma_lines,
    )

    # 1. Dead MPA strings scrubbed
    assert "MPA" not in (gw_jax.build_parser().description or "")

    deck = tmp_path / "lorrax.in"
    deck.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        'number_bands = 8\nnval = 2\nncond = 2\n',
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    p_names = [r.name for r in parameter_rows(cfg, compact=False)]
    assert "head rational poles" in p_names
    assert all("MPA" not in n for n in p_names)

    head_skip = format_head_dft_summary(None, skipped_source="model.h5")
    assert "tangential head" in head_skip and "MPA" not in head_skip

    odd_lines = "\n".join(tr_odd_sigma_lines(np.array([1e-3, 2e-3]), is_pole_route=True))
    assert "tangential ordered residue" in odd_lines and "MPA" not in odd_lines

    # 2. K POINTS table in gw_jax._report_sampling_and_bands is gated behind verbose
    wfn, sym = _make_stub_wfn_and_sym()
    centroids = SimpleNamespace(
        n_rmu=8,
        lattice=(8, 8, 8),
        path=str(tmp_path / "interp_points.dat"),
        closure=SimpleNamespace(
            closed=True, is_closed=True, n_sym=2, n_violating=0, n_centroids=8,
            n_orbits=4, max_error=0.0,
        ),
    )
    band_slices = SimpleNamespace(
        sigma_range=(2, 6),
        b0=2, b1=4, b2=4, b3=6, b4=8, b_chi_max=8,
        nb_sigma=4, nb_chi=8,
        val_range=(2, 4), cond_range=(4, 6),
    )
    meta = SimpleNamespace(nb_sigma=4, nspinor=1, n_rmu=8)
    mode = SimpleNamespace(is_dynamic=False, value="cohsex")
    mesh_xy = SimpleNamespace(devices=np.empty((1, 1), dtype=object), size=1)

    gw_jax._load_deps()
    monkeypatch.setattr(gw_jax, "get_enk_bandrange", lambda *a, **k: (np.zeros((4, 4)), None))
    monkeypatch.setattr(gw_jax, "zeta_fit_band_ranges", lambda *a, **k: ((2, 6), (0, 8)))

    # Non-verbose: WAVEFUNCTIONS summary, SYMMETRY, and K POINTS (capped at 20 rows) are all shown!
    out_quiet = tmp_path / "gw_quiet.out"
    rep_quiet = GWProductionReport(str(out_quiet), runtime=None, debug=False, stdout=lambda *a, **k: None)
    monkeypatch.setattr(rep_quiet, "auxiliary_files", lambda *a, **k: None)
    monkeypatch.setattr(rep_quiet, "bands", lambda *a, **k: None)
    monkeypatch.setattr(rep_quiet, "memory_and_routing_plan", lambda *a, **k: None)
    # Ensure runtime debug flag is off for quiet check
    monkeypatch.setattr(rep_quiet, "_verbose", lambda: False)
    cfg_quiet = SimpleNamespace(
        verbose=False,
        screening=SimpleNamespace(diagrams="w_rpa"),
        compute_mode=mode,
        sys_dim=3,
        bispinor=False,
        paths=SimpleNamespace(wfn_file=str(tmp_path / "WFN.h5")),
    )
    gw_jax._report_sampling_and_bands(
        band_slices, centroids, cfg_quiet, "insulator", mesh_xy, meta, mode,
        rep_quiet, sym, wfn, 8,
    )
    rep_quiet.close()
    txt_quiet = out_quiet.read_text(encoding="utf-8")
    assert "WAVEFUNCTIONS" in txt_quiet
    assert "SYMMETRY" in txt_quiet
    assert "K POINTS" in txt_quiet
    assert txt_quiet.index("SYMMETRY") < txt_quiet.index("K POINTS")

    # Verbose: K POINTS table IS emitted!
    out_verb = tmp_path / "gw_verbose.out"
    rep_verb = GWProductionReport(str(out_verb), runtime=None, debug=True, stdout=lambda *a, **k: None)
    monkeypatch.setattr(rep_verb, "auxiliary_files", lambda *a, **k: None)
    monkeypatch.setattr(rep_verb, "bands", lambda *a, **k: None)
    monkeypatch.setattr(rep_verb, "memory_and_routing_plan", lambda *a, **k: None)
    cfg_verb = SimpleNamespace(
        verbose=True,
        screening=SimpleNamespace(diagrams="w_rpa"),
        compute_mode=mode,
        sys_dim=3,
        bispinor=False,
        paths=SimpleNamespace(wfn_file=str(tmp_path / "WFN.h5")),
    )
    gw_jax._report_sampling_and_bands(
        band_slices, centroids, cfg_verb, "insulator", mesh_xy, meta, mode,
        rep_verb, sym, wfn, 8,
    )
    rep_verb.close()
    txt_verb = out_verb.read_text(encoding="utf-8")
    assert "WAVEFUNCTIONS" in txt_verb
    assert "SYMMETRY" in txt_verb
    assert "K POINTS" in txt_verb


def test_write_cct_tile_to_q_host_spill_agrees_across_asymmetric_ranks(monkeypatch):
    """Multi-rank CCT host-stream must agree globally across all py columns on odd mu_S (e.g. 453)."""
    import common.collectives as coll
    import isdf.core as isdf_core

    # Simulate py=2, nl=4 (mu_S=7 padded to 8 -> yi=0 has 4 valid cols, yi=1 has 3 valid + 1 pad=-1).
    mu_tiles_beta = np.array([[0, 1, 2, 3], [4, 5, 6, -1]], dtype=np.int32)
    nl = 4
    nq, ml, width = 2, 3, 4

    subtile_calls: list[int] = []
    slice_calls: list[tuple[int, int]] = []

    def _spy_write_subtile(*_a, **kw):
        subtile_calls.append(int(kw["chi"]))

    def _spy_slice_1q(data, q_t):
        slice_calls.append((int(q_t), int(data.shape[2])))
        return data[q_t : q_t + 1]

    monkeypatch.setattr(coll, "write_q_host_subtile", _spy_write_subtile)
    monkeypatch.setattr(coll, "_is_cpu_array", lambda _u: False)
    monkeypatch.setattr(coll, "is_disk_spill", lambda _c: False)
    monkeypatch.setattr(coll, "_dynamic_slice_1q", _spy_slice_1q)

    # Run rank 0 (sees only yi=0) and rank 1 (sees only yi=1) independently as in multi-process GPU.
    for rank_yi, expected_valid in ((0, 4), (1, 3)):
        dev = f"gpu_{rank_yi}"
        dev_coords = {dev: (0, rank_yi)}
        data = np.arange(nq * ml * width, dtype=np.complex128).reshape(nq, ml, width) + 100 * rank_yi
        u = SimpleNamespace(
            shape=(nq, ml, width * 2),
            addressable_shards=[SimpleNamespace(device=dev, data=data)],
        )
        q_shards = {q: {dev: np.zeros((1, ml, nl), dtype=np.complex128)} for q in range(nq)}
        C_host = SimpleNamespace(
            dtype=np.complex128,
            q_shards=q_shards,
            get_slot_host=lambda q_idx, agree=False, _qs=q_shards: _qs[q_idx],
        )
        isdf_core._write_cct_tile_to_q_host_spill(
            C_host, u, mu_tiles_beta, dev_coords, nl, delete=False,
        )
        # Neither rank took the divergent write_q_host_subtile path!
        assert subtile_calls == []
        # Valid columns copied identically; padding slot on yi=1 remains 0.
        for q in range(nq):
            np.testing.assert_array_equal(
                C_host.q_shards[q][dev][0, :, :expected_valid],
                data[q, :, :expected_valid],
            )
            if expected_valid < nl:
                np.testing.assert_array_equal(C_host.q_shards[q][dev][0, :, expected_valid:], 0.0)

    # Both ranks executed the exact same full-width _dynamic_slice_1q calls (q=0,1 with width=4).
    assert slice_calls == [(0, width), (1, width), (0, width), (1, width)]


def test_slab_io_replace_inode_refuses_append_and_contig_resume_preserves_state(tmp_path):
    """P0 regression: mode='a' contig resume must never unlink existing staging HDF5 files."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from file_io._slab_io_ffi import _replace_inode_for_write
    from file_io.slab_io import SlabIO

    # 1. _replace_inode_for_write strictly refuses mode != "w" without touching the file.
    sentinel = tmp_path / "keep_me.h5"
    sentinel.write_bytes(b"sentinel-bytes")
    with pytest.raises(RuntimeError, match="only mode='w'"):
        _replace_inode_for_write(str(sentinel), mode="a")
    assert sentinel.is_file() and sentinel.read_bytes() == b"sentinel-bytes"

    # 2. Full SlabIO contig-write -> resume -> write_slab -> stamp_dataset_attrs round-trip
    #    (exact pattern used by lorrax downfold staging downfold/tmp/interactions.h5).
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 emulated CPU JAX devices")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    sh_xy = NamedSharding(mesh, P(None, "x", "y"))
    h5_path = tmp_path / "interactions_downfold.h5"

    with SlabIO(str(h5_path), mode="w", mesh=mesh) as io:
        io.write_attr("n_rmu_logical", np.int64(4))
        io.create_dataset("V_qmunu", shape=(2, 4, 4), dtype=np.complex128)
        io.create_dataset("enk_full", shape=(6,), dtype=np.float64)
        io.write_slab("enk_full", np.arange(6, dtype=np.float64), offset=(0,))
        # Simulate downfold contig phase: suspend backend, write dataset on host, then resume.
        io._suspend_backend_for_contig()
        with h5py.File(h5_path, "a") as h5:
            h5.create_dataset("W0_lr_bare", data=np.ones((2, 4, 4), dtype=np.complex128))
        slab = jax.device_put(jnp.arange(16, dtype=jnp.complex128).reshape(1, 4, 4), sh_xy)
        io.write_slab("V_qmunu", slab, offset=(0, 0, 0), valid_shape=(1, 4, 4))
        io.write_slab("V_qmunu", slab * 2.0, offset=(1, 0, 0), valid_shape=(1, 4, 4))
        io.stamp_dataset_attrs("enk_full", {"verified": True})
        io.stamp_dataset_attrs("V_qmunu", {"V_ready": True})

    with h5py.File(h5_path, "r") as h5:
        assert int(h5["lorrax_io_committed"][0]) == 1
        assert int(h5["n_rmu_logical"][()]) == 4
        np.testing.assert_array_equal(h5["enk_full"][:], np.arange(6, dtype=np.float64))
        assert bool(h5["enk_full"].attrs["verified"]) is True
        assert bool(h5["V_qmunu"].attrs["V_ready"]) is True
        np.testing.assert_array_equal(h5["W0_lr_bare"][:], np.ones((2, 4, 4), dtype=np.complex128))
        np.testing.assert_array_equal(h5["V_qmunu"][0], np.arange(16, dtype=np.complex128).reshape(4, 4))
        np.testing.assert_array_equal(h5["V_qmunu"][1], 2.0 * np.arange(16, dtype=np.complex128).reshape(4, 4))


def test_downfold_stage_bse_deck_wires_parent_onebody_dipoles(tmp_path):
    """stage_bse_deck must discover parent onebody.h5 and wire [gw] onebody_file + [bse] dipoles."""
    from file_io.commit_state import set_commit_state
    from gw.downfold_run import stage_bse_deck

    with h5py.File(tmp_path / "onebody.h5", "w") as h5:
        set_commit_state(h5, True)
        h5.create_group("dipole").create_dataset("dipole_cart", data=np.zeros((1, 1, 1, 3)))
    (tmp_path / "WFN.h5").write_bytes(b"")
    (tmp_path / "eqp1.dat").write_bytes(b"")
    deck = tmp_path / "lorrax.in"
    deck.write_text(
        '[system]\ncoulomb_truncation = "slab"\nkgrid = [6, 6, 1]\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        "number_bands = 60\nnval = 6\nncond = 12\n"
        "[bse]\nnval = 4\nncond = 4\nnumber_cond_bands_coarse = 12\n"
        "kgrid_fine = [12, 12, 1]\nnumber_eigenvalues = 16\n",
        encoding="utf-8",
    )
    out = stage_bse_deck(str(deck), str(tmp_path / "downfold"), str(tmp_path / "downfold" / "pts.dat"))
    txt = Path(out).read_text(encoding="utf-8")
    assert f'onebody_file = "{(tmp_path / "onebody.h5").resolve()}"' in txt
    assert f'dipoles = "{(tmp_path / "onebody.h5").resolve()}"' in txt
    assert f'eqp_corrections = "{(tmp_path / "eqp1.dat").resolve()}"' in txt
    assert "number_cond_bands_coarse = 12" in txt

    # Regression guard: downfold_run must serialize zeta_fit_provenance dicts with json.dumps (not str())
    df_src = (Path(__file__).resolve().parents[2] / "src" / "gw" / "downfold_run.py").read_text(encoding="utf-8")
    assert 'str(_zfit_meta["zeta_fit_provenance"])' not in df_src


def test_read_coarse_interactions_respects_downfolded_populated_band_range(monkeypatch):
    """read_coarse_interactions must read only psi_populated_band_range_rel on downfolded bundles."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import file_io.restart_bundle as rb

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 emulated CPU JAX devices")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))

    seen_bands = []

    def _fake_meta(_fn):
        return {
            "logical_band_count": 600,
            "psi_populated_band_range_rel": (20, 34),
            "energies": np.arange(36 * 600, dtype=np.float64).reshape(36, 600),
            "band_window": np.array([0, 12, 26, 48, 600], dtype=np.int64),
            "grid": np.array([6, 6, 1], dtype=np.int64),
            "centroid_count": 4,
            "screened_ready": False,
        }

    def _fake_read_wfns(_fn, _inp, _mesh, *, bands):
        seen_bands.append(np.asarray(bands, dtype=np.int64))
        sh = NamedSharding(_mesh, P(None, None, None, ("x", "y")))
        return jax.device_put(np.zeros((36, len(bands), 2, 4), dtype=np.complex128), sh)

    monkeypatch.setattr(rb, "read_metadata", _fake_meta)
    monkeypatch.setattr(rb, "read_wavefunctions", _fake_read_wfns)
    out = rb.read_coarse_interactions("fake.h5", "lorrax.in", mesh, include_interactions=False)
    assert len(seen_bands) == 1
    np.testing.assert_array_equal(seen_bands[0], np.arange(20, 34, dtype=np.int64))
    assert out["psi"].shape == (36, 14, 2, 4)
    assert out["enk"].shape == (36, 14)
    np.testing.assert_array_equal(out["band_window"], np.array([20, 20, 26, 34, 34], dtype=np.int64))




