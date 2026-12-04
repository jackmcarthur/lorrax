"""The count rule for charge ISDF centroids (``centroid.count_rule``) and its
block in ``kmeans.out`` (``centroid.production_output.count_rule_lines``).

Pure arithmetic and formatting: no wavefunction file, no device.  The numbers
pinned here are the ones the placement letter prints (Si 16/52: 269 points at
5 meV) and the ones of monolayer CrI3 with 1040 bands.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import centroid
from centroid.count_rule import (
    AUTO_COUNT, BUFFER, GAMMA, TOLERANCES, UNREFINED, count_argument,
    count_rule, count_rule_for_windows, outer_shell_electrons, semicore_bands)
from centroid.production_output import (
    below_count_rule, centroid_budget, count_rule_lines, kmeans_settings_rows,
    pool_rank_warning, validate_mode_policy)

SI = dict(L=16, B=52, n_occ=8, n_atoms=2, n_semicore=0)
CRI3_Z = [24, 24] + [53] * 6


def test_silicon_is_the_letters_number():
    rule = count_rule(**SI)
    assert rule.floor == pytest.approx(168.9, abs=0.1)
    assert rule.skin == pytest.approx(0.2777, abs=1e-4)
    assert rule.residual == pytest.approx(1.425e-5, rel=1e-3)
    assert (rule.refined, rule.unrefined) == (269, 445)
    assert rule.refined == round(BUFFER * GAMMA * rule.floor)
    assert rule.unrefined == round(UNREFINED * BUFFER * GAMMA * rule.floor)
    assert rule.outside_tested() == ()


def test_tolerances_order_the_count():
    counts = [count_rule(**SI, tolerance_mev=t).refined for t in (10, 5, 1)]
    assert counts == sorted(counts) and len(set(counts)) == 3
    assert set(TOLERANCES) == {1, 5, 10}
    with pytest.raises(ValueError, match="not one of"):
        count_rule(**SI, tolerance_mev=2)


def test_semicore_count_from_the_atoms():
    # electrons minus the atoms' outer-shell electrons
    assert semicore_bands(8, [14, 14])[0] == 0                    # Si
    assert semicore_bands(26, [11, 35])[0] == 18                  # Na 2s2p + Br 3d
    assert semicore_bands(48, [28, 28, 8, 8])[0] == 32            # Ni 3s3p3d, twice
    n_sc, species = semicore_bands(130, CRI3_Z)                   # Cr 3s3p3d + I 4d
    assert n_sc == 86 and species == ((24, 2, 1), (53, 6, 7))
    assert semicore_bands(6, [14, 14])[0] == 0                    # never negative
    assert [outer_shell_electrons(z) for z in (1, 14, 24, 28, 46, 53)] == [1, 4, 1, 2, 0, 7]
    with pytest.raises(ValueError, match="--semicore-bands"):
        outer_shell_electrons(92)


def test_rule_is_extensive():
    # m copies of a cell: m times the windows, the atoms and the semicore
    # bands give m times the count (the floor of a refolded supercell is m
    # times the primitive floor).
    base = count_rule(L=26, B=60, n_occ=26, n_atoms=2, n_semicore=18)
    for m in (2, 4, 8):
        big = count_rule(L=26 * m, B=60 * m, n_occ=26 * m, n_atoms=2 * m,
                         n_semicore=18 * m)
        assert big.floor == pytest.approx(m * base.floor, rel=1e-12)


def test_scalar_file_counts_each_band_twice():
    spinor, _ = count_rule_for_windows(
        left=(0, 16), right=(0, 52), nspinor=2, n_occ_bands=8,
        n_electrons=8.0, atomic_numbers=[14, 14])
    scalar, _ = count_rule_for_windows(
        left=(0, 8), right=(0, 26), nspinor=1, n_occ_bands=4,
        n_electrons=8.0, atomic_numbers=[14, 14])
    assert scalar == spinor
    given, species = count_rule_for_windows(
        left=(0, 48), right=(0, 72), nspinor=2, n_occ_bands=48,
        n_electrons=float("nan"), atomic_numbers=[28, 28, 8, 8],
        n_semicore=16)
    assert species is None and given.n_semicore == 16


def test_log_block_of_cri3():
    rule, species = count_rule_for_windows(
        left=(0, 140), right=(0, 1040), nspinor=2, n_occ_bands=130,
        n_electrons=130.0, atomic_numbers=CRI3_Z)
    assert (rule.refined, rule.unrefined) == (3084, 5089)
    budget = centroid_budget(left=(0, 140), right=(0, 1040), nspinor=2)
    lines = count_rule_lines(rule, species=species, written=3072, refined=True,
                             budget=budget)
    text = "\n".join(lines)
    assert "POINT COUNT RULE" in text
    assert "N_sc = 86 = 130 electrons - 44 outer-shell (2 Cr x 1 + 6 I x 7)" in text
    assert "J_v = 1.16e-6 (B/N_occ)^1.34 = 1.88e-5 at 5 meV RMS on Sigma_x" in text
    assert "3084 refined (1.10 x 1.45 x floor); 5089 unrefined (x 1.65)" in text
    assert "10 meV: 2736 refined" in text and "1 meV: 3930 refined" in text
    assert "3072 written, refined: 1.00 x predicted" in text
    assert "outside the tested range: L = 140 (8 to 72), B = 1040 (40 to 380)" in text
    assert "4 S = 7197" in text
    assert max(len(line) for line in lines) <= 100
    # an unrefined set at the refined count is short of its own prediction
    short = "\n".join(count_rule_lines(rule, species=species, written=3072,
                                       refined=False))
    assert "unrefined: 0.60 x predicted (below the rule)" in short
    assert "safe budget" not in short


def test_log_block_states_how_the_count_was_set():
    rule, species = count_rule_for_windows(
        left=(0, 16), right=(0, 52), nspinor=2, n_occ_bands=8,
        n_electrons=8.0, atomic_numbers=[14, 14], tolerance_mev=1,
        n_semicore=0)
    text = "\n".join(count_rule_lines(rule, species=species, written=360,
                                      refined=True, auto=True))
    assert "N_sc = 0 (--semicore-bands)" in text
    assert "at 1 meV RMS on Sigma_x" in text
    assert "360 written, refined: 1.00 x predicted (n_centroids = auto)" in text
    assert "extrapolated" not in text


def test_rank_message_is_graded_by_the_rule():
    # A run at the rule's count that the point budget stopped: the message
    # gives the rule's count beside the 4 S bound and is not a warning.
    rule = count_rule(**SI)
    budget = centroid_budget(left=(0, 16), right=(0, 52), nspinor=2)
    text = pool_rank_warning(pool=804, written=268, unpicked=1.68e5,
                             budget=budget, rule=rule, refined=True)
    assert ("The count rule gives 269 refined points for 5 meV RMS Sigma_x "
            "(written/predicted = 1.00); the bound for unrefined points is "
            "4 S = 489.") in text
    assert not below_count_rule(written=268, rule=rule, refined=True)
    assert not below_count_rule(written=246, rule=rule, refined=True)   # inside the buffer
    assert below_count_rule(written=240, rule=rule, refined=True)
    assert below_count_rule(written=268, rule=rule, refined=False)      # an unrefined set of that size
    # without a rule (current mode) the 4 S sentence stays as it was
    old = pool_rank_warning(pool=804, written=268, unpicked=1.68e5, budget=budget)
    assert "N_mu ~ 4 S = 489 (written/budget = 0.55)" in old
    assert pool_rank_warning(pool=804, written=268, unpicked=0.5, budget=budget, rule=rule) is None


def test_count_argument():
    assert count_argument("auto") == AUTO_COUNT == count_argument("AUTO")
    assert count_argument("64") == 64
    for bad in ("0", "-3", "many"):
        with pytest.raises(argparse.ArgumentTypeError):
            count_argument(bad)


def _command_line(*argv):
    """``python -m centroid.kmeans_cli`` as a user starts it: the parser is
    built, and bad arguments are answered, before the runtime exists."""
    src = str(Path(centroid.__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [src] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    return subprocess.run(
        [sys.executable, "-m", "centroid.kmeans_cli", *argv], env=env,
        capture_output=True, text=True, timeout=300)


def test_command_line_starts():
    # The parser must not need a name the module imports after the runtime.
    shown = _command_line("--help")
    assert shown.returncode == 0, shown.stderr[-2000:]
    assert "'auto'" in shown.stdout and "--tolerance" in shown.stdout
    assert "--semicore-bands" in shown.stdout and "--refine" in shown.stdout
    bad = _command_line("0")
    assert bad.returncode == 2 and "n_centroids must be positive" in bad.stderr
    worse = _command_line("auto", "--tolerance", "2")
    assert worse.returncode == 2 and "--tolerance" in worse.stderr


def _args(**over):
    base = dict(n_centroids=AUTO_COUNT, oversample=3.0, density_mode="scalar",
                seed=0, fit_window=None, input="gw.in", no_symmetries=False,
                weight_power=5.0 / 6.0, sketch_rows=0, sketch_block=0,
                sketch_gamma=0.7, tolerance=5, semicore_bands=None)
    base.update(over)
    return SimpleNamespace(**base)


def test_auto_count_policy_and_settings():
    validate_mode_policy(_args())
    with pytest.raises(ValueError, match="charge count rule"):
        validate_mode_policy(_args(density_mode="current"))
    with pytest.raises(ValueError, match="--sketch-rows"):
        validate_mode_policy(_args(sketch_rows=512))
    with pytest.raises(ValueError, match="--semicore-bands"):
        validate_mode_policy(_args(semicore_bands=-1))
    rows = {r.key: r for r in kmeans_settings_rows(
        _args(tolerance=1, semicore_bands=8), source=lambda *flags: "cli")}
    assert rows["n_centroids"].value == "auto"
    assert "1 meV" in rows["n_centroids"].effect
    assert rows["tolerance"].value == "1 meV"
    assert rows["semicore_bands"].value == "8"
    fixed = {r.key: r for r in kmeans_settings_rows(
        _args(n_centroids=64), source=lambda *flags: "default")}
    assert fixed["n_centroids"].value == "64"
    assert "192 k-means candidates" in fixed["oversample"].effect
