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
    for bad in (0.5, 10.5, 20):
        with pytest.raises(ValueError, match="outside 1 to 10 meV"):
            count_rule(**SI, tolerance_mev=bad)


def test_any_tolerance_from_1_to_10_meV():
    """--tolerance takes any value from 1 to 10 meV through one formula, J_v = J5 (eps/5)^1.73 (B/N_occ)^1.34:
    the 5 meV fit exactly, the earlier 10 and 1 meV fits within 3 % in N (Si), monotone; the parser refuses a
    number outside the span or a word."""
    import numpy as np
    from centroid.count_rule import residual_coefficients, tolerance_argument
    import argparse
    assert residual_coefficients(5) == (1.16e-6, 1.34)
    for t, (j0, p) in ((10, (3.10e-6, 1.43)), (1, (9.4e-8, 1.34))):       # the per-tolerance fits it replaces
        old = 0.5 * (count_rule(**SI, tolerance_mev=5).volume ** (1 / 3)
                     + count_rule(**SI, tolerance_mev=5).skin * np.log(1.855e-4 / (j0 * (52 / 8) ** p))) ** 3
        assert abs(count_rule(**SI, tolerance_mev=t).floor / old - 1) < 0.03
    grid = np.exp(np.linspace(np.log(1.0), np.log(10.0), 91))
    counts = [count_rule(**SI, tolerance_mev=t).floor for t in grid]
    assert all(a >= b for a, b in zip(counts, counts[1:]))          # looser tolerance, fewer points
    for t in (5.0,):
        lo = count_rule(**SI, tolerance_mev=t * (1 - 1e-7)).floor
        hi = count_rule(**SI, tolerance_mev=t * (1 + 1e-7)).floor
        assert abs(lo - hi) < 1e-3 * hi                                # continuous at a calibrated row
    assert tolerance_argument("2.5") == 2.5 and tolerance_argument("10") == 10.0
    for bad in ("0.9", "11", "five"):
        with pytest.raises(argparse.ArgumentTypeError):
            tolerance_argument(bad)


def test_semicore_count_from_the_atoms():
    # electrons minus the atoms' outer-shell electrons
    assert semicore_bands(8, [14, 14])[0] == 0                    # Si
    assert semicore_bands(26, [11, 35])[0] == 18                  # Na 2s2p + Br 3d
    assert semicore_bands(48, [28, 28, 8, 8])[0] == 32            # Ni 3s3p3d, twice
    n_sc, species = semicore_bands(130, CRI3_Z)                   # Cr 3s3p3d + I 4d
    assert n_sc == 86 and species == ((24, 2, 1), (53, 6, 7))
    assert semicore_bands(6, [14, 14])[0] == 0                    # never negative
    assert [outer_shell_electrons(z) for z in (1, 14, 24, 28, 46, 53)] == [1, 4, 1, 2, 0, 7]
    # every atom to Z = 118 has a count (uranium in UO2 no longer refuses the selection); beyond, a refusal
    assert [outer_shell_electrons(z) for z in (87, 92, 113, 118)] == [1, 2, 3, 8]
    assert semicore_bands(14, [92, 8, 8]) == (0, ((92, 1, 2), (8, 2, 6)))
    for bad in (0, 119):
        with pytest.raises(ValueError, match="no outer-shell count"):
            outer_shell_electrons(bad)


def test_residual_capped_at_the_tested_top():
    """Production right windows reach B/N_occ of 100 and more, beyond the fitted 47; the residual map would then
    exceed the tested 1e-3 (at B/N_occ = 1e4 and 10 meV it exceeds 1, a count of zero).  The count uses at most
    1e-3, so it errs high, and the out-of-range list says so."""
    from centroid.count_rule import J_V_MAX
    wide = count_rule(L=16, B=10000, n_occ=8, n_atoms=2, n_semicore=0, tolerance_mev=10)
    assert wide.residual == J_V_MAX and wide.refined > count_rule(**SI, tolerance_mev=10).refined
    assert any("capped at 1e-03" in item for item in wide.outside_tested())
    assert count_rule(**SI).outside_tested() == ()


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
    assert "10 meV: 2727 refined" in text and "1 meV: 4030 refined" in text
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
    text = "\n".join(count_rule_lines(rule, species=species, written=370,
                                      refined=True, auto=True))
    assert "N_sc = 0 (--semicore-bands)" in text
    assert "at 1 meV RMS on Sigma_x" in text
    assert "370 written, refined: 1.00 x predicted (n_centroids = auto)" in text
    assert "J_v = 8.80e-07 (1e-05 to 0.001; used)" in text      # 1 meV in Si lies below the tested residuals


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
    assert "--start {auto,density,pool}" in shown.stdout and "--starts" in shown.stdout
    bad = _command_line("0")
    assert bad.returncode == 2 and "n_centroids must be positive" in bad.stderr
    worse = _command_line("auto", "--tolerance", "20")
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


# ── the count from the two window densities ──────────────────────────────

def _slab(nz, inside_cells, left_bands, bound_bands, free_density, volume):
    """A slab along z in a cell with vacuum: the left window fills the slab,
    the right window holds bound bands in the slab and a uniform background."""
    import numpy as np
    inside = np.arange(nz) < inside_cells
    dv = volume / nz
    rho_left = inside * (left_bands / (inside.sum() * dv))
    rho_right = inside * (bound_bands / (inside.sum() * dv)) + free_density
    return rho_left, rho_right, float(rho_right.sum() * dv)


def test_uniform_densities_give_the_old_volume_term():
    import numpy as np
    from centroid.count_rule import phase_space_floor
    L, B, volume = 16.0, 52.0, 270.0            # Si: exact floors 95 / 130 / 178 / 233
    space = phase_space_floor(np.ones(1000), np.ones(1000), volume,
                              left_bands=L, right_bands=B, n_atoms=2,
                              residuals=(1e-3, 1e-4, 1e-5, 1e-6))
    sharp = 0.5 * (L ** (1 / 3) + B ** (1 / 3)) ** 3
    assert space.edge == pytest.approx(sharp, rel=1e-9)
    assert space.material_fraction == pytest.approx(1.0)
    assert space.right_material == pytest.approx(B)
    for got, exact in zip(space.floors, (94.9, 130.3, 178.1, 232.8)):
        assert got == pytest.approx(exact, rel=0.07)
    assert list(space.floors) == sorted(space.floors)


def test_vacuum_bands_cost_nothing():
    from centroid.count_rule import count_rule, phase_space_floor
    floors, edges = [], []
    for nz, volume in ((300, 3000.0), (600, 6000.0)):      # the vacuum doubled
        rho_l, rho_r, B = _slab(nz, 100, 34.0, 60.0, 0.03, volume)
        space = phase_space_floor(rho_l, rho_r, volume, left_bands=34.0,
                                  right_bands=B, n_atoms=3,
                                  residuals=(1e-3, 1e-4, 1e-5))
        floors.append(space.floors)
        edges.append(count_rule(L=34, B=B, n_occ=26, n_atoms=3,
                                n_semicore=0).volume / 2)
        assert space.right_material == pytest.approx(90.0, rel=1e-6)
    for a, b in zip(*floors):
        assert b == pytest.approx(a, rel=1e-6)      # same count with twice the vacuum
    assert edges[1] > 1.3 * edges[0]                # the band-count edge grows with B


def test_rule_from_densities_and_its_block():
    rho_l, rho_r, B = _slab(600, 100, 34.0, 60.0, 0.03, 6000.0)
    rule, species = count_rule_for_windows(
        left=(0, 34), right=(0, int(round(B))), nspinor=2, n_occ_bands=26,
        n_electrons=26.0, atomic_numbers=[42, 16, 16],
        densities=(rho_l, rho_r), cell_volume=6000.0)
    plain, _ = count_rule_for_windows(
        left=(0, 34), right=(0, int(round(B))), nspinor=2, n_occ_bands=26,
        n_electrons=26.0, atomic_numbers=[42, 16, 16])
    assert rule.residual == plain.residual and plain.edge is None
    assert rule.floor < plain.floor                 # vacuum bands no longer counted
    assert rule.material_fraction == pytest.approx(1 / 6, rel=1e-6)
    assert rule.right_material == pytest.approx(90.0, rel=1e-6)
    assert rule.refined == round(BUFFER * GAMMA * rule.floor)
    assert [t for t, _, _ in rule.others] == [10, 1]
    text = "\n".join(count_rule_lines(rule, species=species,
                                      written=rule.refined, refined=True, auto=True))
    assert "left window in 16.7 % of the cell; 90 of 240 right-window bands inside it" in text
    assert max(len(line) for line in text.splitlines()) <= 100
    assert f"N_floor(J_v) = {rule.floor:.0f}, phase-space count of the window densities" in text
    assert "with B -> 90, N_sc = 13" in text
    assert "volume " not in text and "semicore " not in text
    assert "own levels of the kept shells (Mo) converge later" in text
    assert "bands within 10 eV of the gap" in " ".join(text.split())
    tight, _ = count_rule_for_windows(
        left=(0, 34), right=(0, int(round(B))), nspinor=2, n_occ_bands=26,
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=1,
        densities=(rho_l, rho_r), cell_volume=6000.0)
    assert tight.residual < 1e-5 and tight.floor > rule.floor
    block = count_rule_lines(tight, species=species, written=tight.refined,
                             refined=True)
    assert any(line.lstrip().startswith("hard shells") for line in block)


def test_start_and_starts_policy():
    validate_mode_policy(_args(start="density", refine="coulomb", starts=3))
    validate_mode_policy(_args(start="auto", refine="coulomb", starts=2))
    with pytest.raises(ValueError, match="--start density"):
        validate_mode_policy(_args(n_centroids=64, start="density",
                                   density_mode="current", no_symmetries=False))
    with pytest.raises(ValueError, match="--starts"):
        validate_mode_policy(_args(starts=2))                  # no refinement
    with pytest.raises(ValueError, match="--starts"):
        validate_mode_policy(_args(start="pool", refine="coulomb", starts=2))
    rows = {r.key: r for r in kmeans_settings_rows(
        _args(n_centroids=64, refine="coulomb"), source=lambda *flags: "default")}
    assert rows["start"].value == "density"
    assert "not used" in rows["oversample"].effect
    rows = {r.key: r for r in kmeans_settings_rows(
        _args(n_centroids=64), source=lambda *flags: "default")}
    assert rows["start"].value == "pool"
