"""Wave 36.6 sanity checks: hsuite deck templates, symmetric H5_UNCOMPARED
comparison for embedded /qp_rotations/*, and examples/**/lorrax.in validation.

Pure-CPU, zero-GPU regression guard for Bug #3 (retired 1.0 deck keys in
``tests/hsuite/chain.py`` and ``examples/**/lorrax.in``, plus symmetric
``H5_UNCOMPARED`` filtering for ``:qp_rotations/`` in ``chain.compare``).
"""
from __future__ import annotations

import configparser
from pathlib import Path

import h5py
import numpy as np

from bse import bse_deck
from common import deck_toml
from gw.gw_config import LorraxConfig, read_lorrax_input
from runtime import renames
from tests.hsuite import chain

REPO = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO / "examples"


def _strip_kpoints(text: str) -> str:
    return text.split("K_POINTS", 1)[0]


def _validate_gw_and_bse_deck(deck_path: Path) -> None:
    params = read_lorrax_input(str(deck_path))
    assert isinstance(params, dict) and params
    cfg = LorraxConfig.from_input_file(
        str(deck_path), resolve_hardware=False, print_fn=lambda *_: None,
    )
    assert cfg is not None
    bse_params, named = bse_deck.deck_params(str(deck_path))
    bse_deck.refuse_retired_keys(bse_params, named)
    bse_deck.refuse_retired_solver(bse_params, named)
    bse_deck.check_fine_grid_keys(bse_params, named)
    bse_deck.eqp_file(bse_params, named, str(deck_path))


# ---------------------------------------------------------------------------
# (a) Every deck template and stage CLI in tests/hsuite/chain.py
# ---------------------------------------------------------------------------

def test_hsuite_chain_decks_have_no_retired_keys_or_values(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "interp_points.dat").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    na_dir = run / chain.NA_DIR
    na_dir.mkdir()
    (na_dir / "centroids_frac_56.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")

    chain.write_decks(run)
    chain.write_na_deck(na_dir)

    deck_files = sorted(list(run.glob("*.in")) + list(na_dir.glob("*.in")))
    expected_names = {
        "gnppm.in",
        "excited.in",
        "htransform.in",
        "excited_full.in",
        *chain.BSE_FULL_DECKS.keys(),
        *chain.RESTART_DECKS.keys(),
        "na.in",
    }
    assert {p.name for p in deck_files} == expected_names

    for deck_path in deck_files:
        cp = configparser.ConfigParser()
        cp.read_string(_strip_kpoints(deck_path.read_text(encoding="utf-8")))
        assert "cohsex" in cp, f"{deck_path.name} missing [cohsex] section"
        sec = cp["cohsex"]
        renames.refuse_old_deck_keys("gw", sec)
        renames.refuse_old_deck_values("gw", dict(sec.items()))
        _validate_gw_and_bse_deck(deck_path)


def test_hsuite_chain_stage_cli_flags_have_no_retired_flags():
    for name, module, argv in chain.STAGES:
        bad = renames.old_cli_flags(list(argv), program=module)
        assert not bad, f"stage {name} ({module}) passes retired CLI flags: {bad}"


# ---------------------------------------------------------------------------
# (b) chain.compare() symmetric H5_UNCOMPARED filtering for :qp_rotations/
# ---------------------------------------------------------------------------

def test_hsuite_compare_ignores_qp_rotations_across_gw_references():
    assert ":qp_rotations/" in chain.H5_UNCOMPARED
    assert "_w.h5:line_charge_" in chain.H5_UNCOMPARED

    gw_sigma_stages = (
        ("gnppm", "gnppm_sigma.h5"),
        ("sp_export", "spx_sigma.h5"),
        ("bisp_bt", "bbt_sigma.h5"),
        ("bisp_sc", "bsc_sigma.h5"),
        ("na_sc", "na_sigma.h5"),
    )
    for stage, sigma_h5 in gw_sigma_stages:
        ref = chain._load(stage)
        assert ref is not None, f"missing stored reference for {stage}"
        got = {k: np.array(v, copy=True) for k, v in ref.items()}
        # Simulate LORRAX 1.0 embedded /qp_rotations/* datasets appended to <prefix>_sigma.h5
        got[f"{sigma_h5}:qp_rotations/U_mnk"] = np.eye(5, dtype=np.complex128)[None, :, :]
        got[f"{sigma_h5}:qp_rotations/E_qp_nk_hartree"] = np.zeros((1, 5), dtype=np.float64)
        got[f"{sigma_h5}:qp_rotations/E_qp_nk_rydberg"] = np.zeros((1, 5), dtype=np.float64)
        got[f"{sigma_h5}:qp_rotations/band_range"] = np.array([0, 5], dtype=np.int32)
        got[f"{sigma_h5}:qp_rotations/sc_seed_policy/active_mask"] = np.ones(5, dtype=np.int64)
        if stage == "sp_export":
            got["tmp/mpa/oneshot_w.h5:line_charge_099"] = np.zeros((9, 9, 8, 2), dtype=np.complex128)
        assert chain.compare(stage, got, ref) == []


def test_hsuite_compare_symmetric_filtering_still_catches_real_drift_and_extras(tmp_path):
    # Write a real HDF5 file containing root sigma datasets + /qp_rotations/* subgroup
    sigma_file = tmp_path / "gnppm_sigma.h5"
    evals = np.array([[0.0, 1.5, 3.0]], dtype=np.float64)
    hartree = np.diag([1.0, 2.0, 3.0]).astype(np.complex128)[None, :, :]
    with h5py.File(sigma_file, "w") as h5:
        h5.create_dataset("sigma_eval_rel_ev", data=evals)
        h5.create_dataset("hartree_kij_ev", data=hartree)
        h5.create_dataset("lorrax_io_committed", data=np.array([1], dtype=np.int32))
        qpg = h5.create_group("qp_rotations")
        qpg.create_dataset("U_mnk", data=np.eye(3, dtype=np.complex128)[None, :, :])
        qpg.create_dataset("E_qp_nk_rydberg", data=evals / 13.605693122994)
        sc_grp = qpg.create_group("sc_seed_policy")
        sc_grp.create_dataset("band_mask", data=np.array([1, 1, 1], dtype=np.int64))

    got = chain.captured(tmp_path, "gnppm", {"h5": ["gnppm_sigma.h5"]})
    assert "gnppm_sigma.h5:qp_rotations/U_mnk" in got
    assert "gnppm_sigma.h5:qp_rotations/sc_seed_policy/band_mask" in got

    ref = {
        "gnppm_sigma.h5:sigma_eval_rel_ev": evals.copy(),
        "gnppm_sigma.h5:hartree_kij_ev": hartree.copy(),
        "gnppm_sigma.h5:lorrax_io_committed": np.array([1], dtype=np.int32),
    }
    # 1. Extra :qp_rotations/* in got, absent in ref -> clean pass
    assert chain.compare("gnppm", got, ref) == []

    # 2. Symmetric: :qp_rotations/* in ref (different shape/value or absent in got) -> clean pass
    ref_with_qprot = dict(ref)
    ref_with_qprot["gnppm_sigma.h5:qp_rotations/U_mnk"] = np.zeros((2, 3, 3), dtype=np.complex128)
    ref_with_qprot["gnppm_sigma.h5:qp_rotations/legacy_only"] = np.array([42], dtype=np.int64)
    assert chain.compare("gnppm", got, ref_with_qprot) == []

    # 3. Real drift in a compared sigma dataset -> caught
    drifted = {k: np.array(v, copy=True) for k, v in got.items()}
    drifted["gnppm_sigma.h5:hartree_kij_ev"][0, 0, 0] += 0.05
    drift_probs = chain.compare("gnppm", drifted, ref)
    assert any("hartree_kij_ev" in p and "|diff|" in p for p in drift_probs), drift_probs

    # 4. Missing required compared dataset -> caught
    missing_ds = {k: v for k, v in got.items() if k != "gnppm_sigma.h5:hartree_kij_ev"}
    miss_probs = chain.compare("gnppm", missing_ds, ref)
    assert any("hartree_kij_ev missing" in p for p in miss_probs), miss_probs

    # 5. Unexpected new top-level dataset (and near-miss without ':qp_rotations/') -> caught
    extra = dict(got)
    extra["gnppm_sigma.h5:unexpected_new_ds"] = np.array([1.0])
    extra["gnppm_sigma.h5:qp_rotations_extra"] = np.array([2.0])
    extra_probs = chain.compare("gnppm", extra, ref)
    assert any("unexpected_new_ds not in the reference" in p for p in extra_probs), extra_probs
    assert any("qp_rotations_extra not in the reference" in p for p in extra_probs), extra_probs


# ---------------------------------------------------------------------------
# (c) Every examples/**/lorrax.in deck parses cleanly without retired keys
# ---------------------------------------------------------------------------

def test_examples_lorrax_in_decks_parse_cleanly_without_retired_keys():
    decks = sorted(
        set(EXAMPLES_DIR.rglob("lorrax.in")) | set(EXAMPLES_DIR.rglob("*.toml"))
    )
    assert len(decks) >= 6, f"expected >= 6 example decks under {EXAMPLES_DIR}, got {decks}"

    rel_paths = {p.relative_to(REPO).as_posix() for p in decks}
    assert (
        "examples/MoS2_SOC_2026/3-bse/3-lorrax_fully_rel/3-exciton-bands/lorrax.in"
        in rel_paths
    )
    assert "examples/Si_soc/lorrax/lorrax.in" in rel_paths

    extractors = (
        ("epsmat", deck_toml.extract_epsmat_toml),
        ("bsemat", deck_toml.extract_bsemat_toml),
        ("downfold", deck_toml.extract_downfold_toml),
        ("nscf", deck_toml.extract_nscf_toml),
        ("qe2wfn", deck_toml.extract_qe2wfn_toml),
    )

    for deck_path in decks:
        assert deck_toml.is_toml_deck(str(deck_path)), f"{deck_path} is not recognized as a TOML deck"
        raw = deck_toml.load_toml_deck(str(deck_path))
        sec, meta = deck_toml.flatten_gw_bse_toml(
            raw, path=str(deck_path), discover_centroids=False,
        )
        assert meta["toml_source"] is True
        renames.refuse_old_deck_keys("gw", sec)
        renames.refuse_old_deck_values("gw", dict(sec.items()))
        _validate_gw_and_bse_deck(deck_path)
        for tbl_name, extractor in extractors:
            if tbl_name in raw:
                out = extractor(str(deck_path))
                assert isinstance(out, dict)
