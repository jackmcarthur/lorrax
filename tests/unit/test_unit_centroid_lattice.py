"""Consolidated LORRAX test suite: ``tests/unit/test_unit_centroid_lattice.py``.

Covers: test_centroid_count_rule, test_centroid_file_lattice, test_centroid_lattice_readers_cpu, test_isdf_header_lattice, test_gw_lattice_rows_cpu.
"""

# ==========================================================================
# Source: tests/test_centroid_count_rule.py
# ==========================================================================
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


# ==========================================================================
# Source: tests/test_centroid_file_lattice.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest

from file_io.centroids import (
    load_centroid_basis, load_centroids, read_centroid_header,
    read_centroid_table, refuse_lattice_rows,
    rows_to_frac, write_centroid_file)

BOX = (12, 10, 18)
FINE = (483840, 483840, 483840)
HEADER = ("LORRAX ISDF centroid coordinates (fractional crystal units)\n"
          "pair-density windows left=(0, 6), right=(0, 40)")


def _distinct_rows(lattice, n, seed):
    rng = np.random.default_rng(seed)
    flat = rng.choice(int(np.prod(lattice, dtype=np.int64)), size=n,
                      replace=False)
    return np.stack(np.unravel_index(flat, lattice), axis=1).astype(np.int64)


def test_box_file_keeps_bytes_and_reading(tmp_path):
    rows = _distinct_rows(BOX, 40, 1)
    old, new = str(tmp_path / "old.txt"), str(tmp_path / "new.txt")
    # The writer every box file was made with (centroid.kmeans_cli before the
    # lattice line), spelled out here as the reference.
    np.savetxt(old, rows / np.asarray(BOX, np.float64), header=HEADER,
               fmt="%.6f", delimiter=" ", comments="# ")
    write_centroid_file(new, rows, BOX, BOX, header=HEADER)
    assert open(new, "rb").read() == open(old, "rb").read()

    frac, got, lattice, n = read_centroid_table(old, BOX)
    assert lattice == BOX and n == 40 and np.array_equal(got, rows)
    assert np.array_equal(frac, np.loadtxt(old, ndmin=2))
    assert read_centroid_header(old) == (((0, 6), (0, 40)), None)
    box_frac, box_rows, box_n = load_centroids(old, BOX)
    assert np.array_equal(box_rows, rows) and box_n == 40
    assert np.array_equal(box_frac, frac)


def test_lattice_file_is_exact_and_refused_as_box_cells(tmp_path):
    from symmetry_maps import SymMaps
    rows = _distinct_rows(FINE, 60, 2)
    path = str(tmp_path / "fine.txt")
    write_centroid_file(path, rows, FINE, BOX, header=HEADER)
    frac, got, lattice, n = read_centroid_table(path, BOX)
    assert lattice == FINE and n == 60 and np.array_equal(got, rows)
    assert np.array_equal(frac, rows_to_frac(rows, FINE))
    assert read_centroid_header(path) == (((0, 6), (0, 40)), FINE)

    # A reader from before the lattice line fails on the first row; it does
    # not round the points onto box cells.
    with pytest.raises(ValueError):
        np.loadtxt(path, ndmin=2)
    with pytest.raises(ValueError, match="GATE centroid_lattice_unported"):
        load_centroids(path, BOX)
    refuse_lattice_rows(BOX, BOX, "a box consumer")

    # The same points written on two lattices are the same positions; a
    # lattice line that names the FFT box reads as box cells.
    cells = _distinct_rows(BOX, 30, 3)
    scale = np.asarray(FINE) // np.asarray(BOX)
    assert np.array_equal(np.asarray(BOX) * scale, FINE)
    assert np.array_equal(rows_to_frac(cells * scale, FINE),
                          rows_to_frac(cells, BOX))
    declared = str(tmp_path / "declared_box.txt")
    lines = ["# centroid lattice: %d %d %d" % BOX] + [
        "%d/%d %d/%d %d/%d" % (r[0], BOX[0], r[1], BOX[1], r[2], BOX[2])
        for r in cells]
    open(declared, "w").write("\n".join(lines) + "\n")
    assert np.array_equal(load_centroids(declared, BOX)[1], cells)

    # The bundle carries the lattice; closure is measured on it.
    nk = 4
    kpoints = np.zeros((nk, 3))
    kpoints[:, 0] = np.arange(nk) / nk
    sym = SymMaps(SimpleNamespace(
        trs_holds=False, ntran=1, kgrid=np.asarray((nk, 1, 1)), nkpts=nk,
        kpoints=kpoints, sym_matrices=np.eye(3, dtype=np.int64)[None],
        shift=np.zeros(3)))
    basis = load_centroid_basis(path, BOX, sym=sym)
    assert basis.lattice == FINE and basis.orbit_closed
    assert np.array_equal(basis.centroid_indices, rows)


@pytest.mark.parametrize("text, gate", [
    ("# centroid lattice: 24 20\n1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 0\n1/24 1/20 0/1\n", "centroid_lattice_header"),
    ("# Centroid lattice = 24 20 36\n1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 36\n# centroid lattice: 24 20 36\n"
     "1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 36\n1/24 1/20 1/18\n", "centroid_lattice_rows"),
    ("# centroid lattice: 24 20 36\n1/24 20/20 1/36\n", "centroid_lattice_rows"),
    # fractional rows under a lattice line (the prototype's spelling)
    ("# centroid lattice: 24 20 36\n0.041666666667 0.05 0.027777777778\n",
     "centroid_lattice_rows"),
    ("# centroid lattice: 24 20 36\n1/24 1/20 1/36\n5/24 0/20 7/36\n"
     "1/24 1/20 1/36\n", "centroid_rows_duplicate"),
])
def test_malformed_lattice_file_is_refused_by_name(tmp_path, text, gate):
    path = str(tmp_path / "bad.txt")
    open(path, "w").write(text)
    with pytest.raises(ValueError, match=f"GATE {gate}: got: .*want: .*why: .*fix: "):
        read_centroid_table(path, BOX)
    if gate == "centroid_rows_duplicate":
        with pytest.raises(ValueError, match="GATE centroid_rows_duplicate"):
            write_centroid_file(path, np.array([[1, 1, 1], [1, 1, 1]]),
                                (24, 20, 36), BOX, header=HEADER)


# ==========================================================================
# Source: tests/test_centroid_lattice_readers_cpu.py
# ==========================================================================
from types import SimpleNamespace
import os
import warnings

import h5py
import numpy as np
import pytest

from file_io.centroids import (count_centroid_rows, read_centroid_table,
                               rows_to_frac, write_centroid_file)
from file_io.wfn_basis import centroid_table_md5

SCALE = 2
HEADER__centroid_lattice_readers = "LORRAX ISDF centroid coordinates (fractional crystal units)"


def _distinct_rows__centroid_lattice_readers(box, n, seed):
    rng = np.random.default_rng(seed)
    flat = rng.choice(int(np.prod(box)), size=n, replace=False)
    return np.stack(np.unravel_index(flat, box), axis=1).astype(np.int64)


def _tables(tmp_path, rows, box):
    """The same points as a table of box cells and on the doubled lattice."""
    fine = tuple(SCALE * int(n) for n in box)
    a, b = str(tmp_path / "c_box.txt"), str(tmp_path / "c_fine.txt")
    write_centroid_file(a, rows, box, box, header=HEADER__centroid_lattice_readers)
    write_centroid_file(b, rows * SCALE, fine, box, header=HEADER__centroid_lattice_readers)
    return (("box", a, rows, tuple(box)), ("fine", b, rows * SCALE, fine))


def _stamped(path, rows, lattice, box, **datasets):
    with h5py.File(path, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(rows, lattice, box)
        for name, value in datasets.items():
            f[name] = value
    return str(path)


def test_tile_positions_tables_and_stamps_agree_on_a_doubled_lattice(tmp_path):
    from bse.bse_densify import w_tile_centroid_frac
    from gw import downfold_run

    box = (12, 10, 18)
    rows = _distinct_rows__centroid_lattice_readers(box, 40, 5)
    keep = np.array([7, 3, 31, 0, 12])
    wfn = SimpleNamespace(fft_grid=box)
    got = {}
    for name, path, r, lattice in _tables(tmp_path, rows, box):
        assert count_centroid_rows(path) == 40
        # W-tile positions (densifier, head phase, srlr rows): the parent tile
        # and a downfolded tile, each checked against its own receipt.
        full = _stamped(tmp_path / f"{name}.h5", r, lattice, box)
        child = _stamped(tmp_path / f"{name}_child.h5", r[keep], lattice, box)
        got[name] = (w_tile_centroid_frac(wfn, path, None, 40, restart_file=full),
                     w_tile_centroid_frac(wfn, path, keep, 5, restart_file=child))

        # The downfold's kept table: the parent's lattice, the digest of rows
        # and lattice stamped on the child bundle.
        out_dir = tmp_path / name
        out_dir.mkdir()
        out_file = str(out_dir / "restart.h5")
        h5py.File(out_file, "w").close()
        kept_path, parent_path = downfold_run._write_centroid_subset(
            None, keep, out_file, path, box, print_fn=None)
        assert parent_path == os.path.abspath(path)
        _, kept_rows, kept_lattice, _ = read_centroid_table(kept_path, box)
        assert kept_lattice == lattice and np.array_equal(kept_rows, r[keep])
        with h5py.File(out_file, "r") as f:
            assert f.attrs["centroids_charge_md5"] == centroid_table_md5(
                r[keep], lattice, box)
        got[name] += (rows_to_frac(kept_rows, kept_lattice),)

        # The downfold's parent-table search matches a table by its row
        # count, in either spelling.
        bundle = tmp_path / f"{name}_bundle"
        bundle.mkdir()
        beside = str(bundle / "centroids_frac_40_parent.txt")
        open(beside, "w").write(open(path).read())
        found, grid = downfold_run.resolve_parent_centroids(
            SimpleNamespace(parent_centroids_file=""), str(bundle / "restart.h5"),
            40, {}, str(bundle), print_fn=None)
        assert (found, grid) == (beside, None)

    # One set of points: (2n)/(2N) == n/N exactly in IEEE division.
    for a, b in zip(got["box"], got["fine"]):
        assert np.array_equal(a, b)
    assert np.array_equal(got["box"][0], rows / np.asarray(box, np.float64))

    # One row table on two lattices has two identities.
    fine_path = _tables(tmp_path, rows, box)[1][1]
    with pytest.raises(ValueError, match="GATE w_pair_centroids"):
        w_tile_centroid_frac(wfn, fine_path, None, 40,
                             restart_file=str(tmp_path / "box.h5"))
    # Without an FFT grid the downfold cannot write a lattice table's kept
    # rows (the writer must tell the lattice from the box): it says so.
    assert downfold_run._write_centroid_subset(
        None, keep, str(tmp_path / "box" / "restart.h5"), fine_path, None,
        print_fn=None) == ("", os.path.abspath(fine_path))


def test_zeta_readers_without_rows_open_on_the_table_lattice(tmp_path):
    """What the epsmat export and the V(Q) payload pass as the ζ file's
    centroid lattice: a box table (no line, or a line naming the box) reads
    as box cells, the doubled table as its lattice; a ζ fitted on the doubled
    table opens with it and is refused with the box table, by name."""
    from file_io.isdf_header import refuse_isdf_lattice, table_lattice
    box = (12, 10, 18)
    rows = _distinct_rows__centroid_lattice_readers(box, 20, 7)
    (_, box_path, _, _), (_, fine_path, _, fine) = _tables(tmp_path, rows, box)
    declared = tmp_path / "declared_box.txt"
    declared.write_text("# centroid lattice: 12 10 18\n" + "".join(
        "%d/12 %d/10 %d/18\n" % tuple(r) for r in rows))
    assert table_lattice(box_path, box) is None and table_lattice(declared, box) is None
    assert table_lattice(fine_path, box) == fine
    refuse_isdf_lattice(fine, table_lattice(fine_path, box), "ζ of the doubled table")
    with pytest.raises(ValueError, match="GATE isdf_centroid_lattice"):
        refuse_isdf_lattice(fine, table_lattice(box_path, box), "ζ read with the box table")


def test_exciton_bands_finds_a_downfold_parent_table_on_a_lattice(tmp_path):
    from tests._wave_fixtures import import_exciton_bands
    resolve_isdf_basis = import_exciton_bands().resolve_isdf_basis
    box = (12, 10, 18)
    rows = _distinct_rows__centroid_lattice_readers(box, 40, 6)
    keep = np.array([7, 3, 31, 0, 12])
    for name, path, r, lattice in _tables(tmp_path, rows, box):
        provenance = _stamped(tmp_path / f"{name}_prov.h5", r[keep], lattice, box)
        with h5py.File(provenance, "a") as f:
            g = f.create_group("downfold_provenance")
            g.attrs["parent_mu"] = 40
            g.attrs["parent_centroids_file"] = path
            g["keep_idx"] = keep
        table, kept = resolve_isdf_basis(
            provenance, {"centroids_file": "absent.txt"}, str(tmp_path / "bse.in"),
            n_rmu_bundle=5)
        assert table == path and np.array_equal(kept, keep)


def test_bse_parent_unfold_is_bitwise_on_a_doubled_lattice(tmp_path, monkeypatch):
    """``restart_bundle.unfold_parent_faces`` on the same points written twice.

    The WFN, the deck and the band window are stubs; the centroid reader, the
    digest, the orbit packing, the typed k-unfold plan and the sharded unfold
    are the production ones, on four CPU devices.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from symmetry_maps import SymMaps
    import file_io.qp_wfn
    import wfn_loader
    from common.centroid_basis import PackedCentroidBasis
    from file_io import restart_bundle
    from file_io.centroids import load_centroid_basis
    from gw import gw_config, gw_init
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))

    # 4x1x1 k grid, {E, I} with inversion about tau/2 (as test_gw_lattice_rows_cpu).
    box, tau = (4, 6, 8), np.array([0.5, 0.0, 0.5])
    grid = np.asarray([4, 1, 1])
    coords = np.indices(tuple(grid)).reshape(3, -1).T
    reps = np.asarray(sorted({min(tuple(k), tuple((-k) % grid)) for k in coords}))
    kfull = coords / grid
    system = SimpleNamespace(
        kgrid=grid, shift=np.zeros(3), kpoints=reps / grid, nkpts=len(reps), ntran=2,
        sym_matrices=np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
        translations=2.0 * np.pi * np.stack([np.zeros(3), tau]), trs_holds=True,
        avec=np.eye(3), bvec=np.eye(3), nspinor=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(system)
    rng = np.random.default_rng(11)
    seed = np.stack([rng.integers(0, n, 7) for n in box], axis=1)
    images = (-seed + np.rint(np.asarray(box) * tau).astype(np.int64)) % np.asarray(box)
    cells = np.unique(np.concatenate([seed, images]), axis=0).astype(np.int64)

    wfn = SimpleNamespace(
        fft_grid=box, symmetry=lambda: sym,
        kvecs=lambda *, k: system.kpoints if k == "ibz" else kfull)
    paths = SimpleNamespace(wfn_file="WFN.h5", centroids_file=None, centroids_file_current=None)
    cfg = SimpleNamespace(paths=paths, with_band_request=lambda *a: cfg)
    monkeypatch.setattr(gw_config.LorraxConfig, "from_input_file",
                        classmethod(lambda cls, *a, **k: cfg))
    monkeypatch.setattr(wfn_loader, "WfnLoader", lambda *a, **k: wfn)
    monkeypatch.setattr(file_io.qp_wfn, "authenticate_restart_qp_state_source_for_wfn",
                        lambda **k: None)
    monkeypatch.setattr(gw_init, "prepare_band_metadata", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(restart_bundle, "assert_restart_window_matches", lambda *a, **k: None)
    monkeypatch.setattr(restart_bundle, "_require_current", lambda f: None)

    with jax.default_device(cpu[0]):
        tables = _tables(tmp_path, cells, box)
        basis = load_centroid_basis(tables[0][1], box, sym=sym)
        assert basis.orbit_closed
        packed = PackedCentroidBasis.build(basis.centroid_indices, sym, box, mesh)
        plan = build_centroid_k_unfold_plan(
            sym, basis.centroid_indices, box, mesh, nspinor=1,
            parent_k_frac=system.kpoints, layout=packed.layout)
        parents = np.asarray(plan.parent_full_rows)
        shape = (len(parents), 3, 1, int(packed.n_canonical))
        face = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        face[..., basis.n_rmu:] = 0.0
        out = {}
        for name, path, r, lattice in tables:
            paths.centroids_file = path
            restart = _stamped(tmp_path / f"{name}_restart.h5", r, lattice, box,
                               psi_parent_k_rows=parents)
            a = jax.device_put(face, NamedSharding(mesh, P(None, None, None, "x")))
            got, = restart_bundle.unfold_parent_faces((a,), restart, "deck.in", mesh)
            out[name] = np.asarray(got)
            # The other table's digest is another basis.
            other = tables[1 - [t[0] for t in tables].index(name)]
            paths.centroids_file = other[1]
            with pytest.raises(ValueError, match="centroid content does not match"):
                restart_bundle.unfold_parent_faces((a,), restart, "deck.in", mesh)
    assert out["box"].shape == (4,) + shape[1:]
    assert np.array_equal(out["box"], out["fine"])
    assert np.array_equal(out["box"][parents], face)        # parents are kept as read


def test_bsemat_gauge_map_on_box_cells_and_on_a_doubled_lattice(tmp_path, monkeypatch):
    """``bsemat_export.gauge_map`` recovers a known window unitary either way.

    LORRAX's ψ is the file's window states at the centroids rotated by a
    block-diagonal (valence, conduction) unitary per k; the file's states are
    sampled by GW's face kernel at rows / lattice.  The same points on the box
    and on the doubled lattice give the same unitary to rounding.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import wfn_loader
    from bse.bsemat_export import gauge_map
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid = (8, 6, 10)
    nk, nbf, ns, n_mu, nv, nc = 2, 12, 1, 20, 2, 2
    rng = np.random.default_rng(20261205)
    miller = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-2, 3),
                                  np.arange(-1, 2), indexing="ij"), -1).reshape(-1, 3)
    miller = miller[rng.permutation(len(miller))[:40]]
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0., 0., 0.], [.5, 0., 0.]])
    coef = rng.normal(size=(nk, nbf, ns, ng)) + 1j * rng.normal(size=(nk, nbf, ns, ng))
    el = np.sort(rng.normal(size=(nk, nbf)), axis=1)
    wfn_co = str(tmp_path / "WFN_co.h5")
    with h5py.File(wfn_co, "w") as f:
        f["mf_header/kpoints/el"] = el[None]

    class Loader:
        nbands, nkpts, nspinor, ngkmax = nbf, nk, ns, ng

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def ngk_valid(self, *, k):
            return np.full(nk, ng)

        def gvecs(self, *, k):
            return np.broadcast_to(miller, (nk, ng, 3)).copy()

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kvec

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng), NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    monkeypatch.setattr(wfn_loader, "WfnLoader", Loader)
    box_rows = _distinct_rows__centroid_lattice_readers(grid, n_mu, 9)
    u = rng.normal(size=(nk, nbf, nbf)) + 1j * rng.normal(size=(nk, nbf, nbf))
    U_true = np.zeros((nk, nv + nc, nv + nc), complex)
    for lo, hi in ((0, nv), (nv, nv + nc)):
        U_true[:, lo:hi, lo:hi] = np.linalg.qr(u[:, lo:hi, lo:hi])[0]
    bands_abs = np.arange(4, 4 + nv + nc)
    frac = box_rows / np.asarray(grid, np.float64)
    phase = np.exp(2j * np.pi * np.einsum("kgd,md->kgm", kvec[:, None, :] + miller[None], frac))
    file_win = np.einsum("kbsg,kgm->kbsm", coef[:, bands_abs], phase)
    psi_lx = np.einsum("kmsr,kmn->knsr", file_win, U_true) / np.sqrt(np.prod(grid))
    with jax.default_device(cpu[0]):
        psi = jax.device_put(psi_lx, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
        got = {}
        for name, rows, lattice in (("box", box_rows, grid),
                                    ("fine", box_rows * SCALE, tuple(SCALE * n for n in grid))):
            U, fig = gauge_map(psi, wfn_co=wfn_co, k_rows=np.arange(nk), bands_abs=bands_abs,
                               centroid_rows=rows, centroid_lattice=lattice, fft_grid=grid,
                               nv=nv, enk_win=el[:, bands_abs], mesh_xy=mesh)
            got[name] = np.asarray(U)[:, :nv + nc, :nv + nc]
            assert fig["lsq_residual_max"] < 1e-10, fig
    np.testing.assert_allclose(got["box"], U_true, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got["fine"], got["box"], rtol=0, atol=1e-12)


def _pin_in_process_solves(monkeypatch):
    """Pin the fit's ``distributed`` solves to routes one process can run.

    On a CPU mesh ``distributed`` is ScaLAPACK, which needs one JAX process per
    mesh device (and the host FFI library); this test's mesh is four virtual
    devices in one process.  ``solve_lu`` (the metric's nonnegative fit) takes
    ``native2d`` and ``eigh`` (the Loewdin step) takes ``auto``; neither
    changes what the doubled-lattice comparison compares.
    """
    import distrib_la
    import distrib_la.nonnegative as nonnegative

    def pinned(plan):
        def pick(op, mesh, **kw):
            if kw.get("backend") == "distributed":
                kw["backend"] = "native2d" if op == "solve_lu" else "auto"
            return plan(op, mesh, **kw)
        return pick

    monkeypatch.setattr(distrib_la, "plan", pinned(distrib_la.plan))
    monkeypatch.setattr(nonnegative, "plan", pinned(nonnegative.plan))


def test_htransform_basis_and_bands_on_a_doubled_lattice(monkeypatch):
    """The nodal htransform fit and its interpolated bands, box vs doubled.

    ``isdf.galerkin.fit_galerkin_basis`` samples the fitted window with GW's
    face kernel at rows / lattice; ``bse_setup.compute_wfns_fi`` interpolates
    off the coarse grid.  The centroids as the nodes, and box k-means-style
    nodes with the centroids as back-map targets: the same points on the box
    and on the doubled lattice give bitwise positions and the same basis and
    bands to rounding.  The basis artifact's digest keeps a box set's
    identity and separates the doubled one.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding
    from bandstructure.bse_setup import compute_wfns_fi
    from ffi.fft import xla_reference
    from isdf import galerkin
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)
    _pin_in_process_solves(monkeypatch)

    grid, kgrid, nb, ns = (6, 6, 6), (2, 2, 2), 8, 1
    fine_grid = tuple(SCALE * n for n in grid)
    nk = int(np.prod(kgrid))
    kfull = np.indices(kgrid).reshape(3, -1).T / np.asarray(kgrid, np.float64)
    rng = np.random.default_rng(20261206)
    cube = np.stack(np.meshgrid(*(np.arange(-2, 3),) * 3, indexing="ij"), -1).reshape(-1, 3)
    miller = cube[np.sum(cube ** 2, axis=1) <= 5]
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    coef = rng.normal(size=(nk, nb, ns, ng)) + 1j * rng.normal(size=(nk, nb, ns, ng))
    energies = np.sort(rng.normal(size=(nk, nb)), axis=1)

    class Loader:
        nbands, nspinor, ngkmax = nb, ns, ng
        avec, alat = np.eye(3), 8.0

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kfull

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng), NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    sym = SimpleNamespace(sym_matrices=np.asarray([np.eye(3, dtype=int), -np.eye(3, dtype=int)]),
                          translations=np.zeros((2, 3)))
    meta = SimpleNamespace(nspinor=ns, mu_basis=None, fft_grid=grid, nk_tot=nk,
                           kgrid=kgrid, sys_dim=3, b_id_4_user=nb)

    def closed(n, seed):
        seeds = _distinct_rows__centroid_lattice_readers(grid, n, seed)
        return np.unique(np.concatenate([seeds, (-seeds) % np.asarray(grid)]), axis=0)

    centroids, nodes = closed(14, 1), closed(12, 2)
    q = rng.random((5, 3)) - 0.5

    # The basis artifact's digest: a box set keeps the identity it had before
    # the lattice existed; the doubled lattice is another set of rows.
    import hashlib
    old = hashlib.sha256(np.asarray(centroids.shape, "<i8").tobytes()
                         + np.ascontiguousarray(centroids, "<i8").tobytes()).hexdigest()
    assert galerkin._basis_digest(centroids, grid, grid)[1] == old
    assert galerkin._basis_digest(centroids * SCALE, fine_grid, grid)[1] != old

    with jax.default_device(cpu[0]):
        # The nodal samples: integer residues (2Gn mod 2N)/2N == (Gn mod N)/N
        # and (2n)/(2N) == n/N, so the face kernel's phases, hence the
        # samples, are bitwise the same.
        sample = lambda rows, lattice: np.asarray(galerkin._sample(
            Loader(), meta, rows, lattice, False, mesh, (0, nb), 64))
        assert np.array_equal(sample(centroids, grid),
                              sample(centroids * SCALE, fine_grid))

    got = {}
    with jax.default_device(cpu[0]):
        for name, rows, lattice in (("box", centroids, grid),
                                    ("fine", centroids * SCALE, fine_grid)):
            for case, extra in (("centroid nodes", {}),
                                ("box nodes", dict(node_indices=nodes, node_lattice=grid))):
                basis = galerkin.fit_galerkin_basis(
                    Loader(), sym, meta, rows, mesh, (0, nb),
                    centroid_lattice=lattice, **extra)
                interp = basis.basis_at_nodes
                with xla_reference():
                    bands = compute_wfns_fi(
                        ctilde=basis.ctilde, B_at_mu=interp, enk_sigma=energies.T,
                        kgrid_co=kgrid, q_list=q, band_window_fi=(0, nb - 2),
                        mesh_xy=mesh)
                got[name, case] = dict(
                    ctilde=np.asarray(basis.ctilde), nodal=np.asarray(interp.nodal),
                    target=None if interp.target is None else np.asarray(interp.target),
                    node_frac=interp.node_frac, target_frac=interp.target_frac,
                    weights=np.asarray(basis.node_weights),
                    energies=np.asarray(bands.enk_full),
                    psi=np.asarray(bands.psi_rmu_Y))
    for case in ("centroid nodes", "box nodes"):
        a, b = got["box", case], got["fine", case]
        assert (a["target"] is None) == (case == "centroid nodes")
        for key in ("node_frac", "target_frac"):          # n/N == 2n/2N exactly
            assert np.array_equal(a[key], b[key]), (case, key)
        for key in ("ctilde", "nodal", "target", "weights", "psi"):
            if a[key] is not None:
                scale = max(np.abs(a[key]).max(), 1.0)
                assert np.abs(a[key] - b[key]).max() <= 1e-10 * scale, (case, key)
        assert np.abs(a["energies"] - b["energies"]).max() <= 1e-10, case


# ==========================================================================
# Source: tests/test_isdf_header_lattice.py
# ==========================================================================
import hashlib

import h5py
import numpy as np
import pytest

from file_io.isdf_header import (
    IsdfHeader, off_box_lattice, require_centroid_rows, write_isdf_header)
from file_io.restart_bundle import read_isdf_header
from file_io.wfn_basis import centroid_table_md5
from zeta_loader import probe_zeta_file

BOX__isdf_header_lattice = (12, 10, 18)
FINE__isdf_header_lattice = (483840, 483840, 483840)


def test_header_records_an_off_box_lattice_and_readers_check_it(tmp_path):
    rng = np.random.default_rng(4)
    cells = rng.integers(0, BOX__isdf_header_lattice, size=(9, 3)).astype(np.int32)
    rows = rng.integers(0, 483840, size=(9, 3)).astype(np.int32)
    box, fine = str(tmp_path / "box.h5"), str(tmp_path / "fine.h5")
    assert off_box_lattice(BOX__isdf_header_lattice, BOX__isdf_header_lattice) is None and off_box_lattice(FINE__isdf_header_lattice, BOX__isdf_header_lattice) == FINE__isdf_header_lattice
    write_isdf_header(box, IsdfHeader.build(
        r_mu_fft_idx=cells, fft_grid=BOX__isdf_header_lattice, lattice=BOX__isdf_header_lattice, density='scalar',
        vertex_mu_L=0), mode='w')
    write_isdf_header(fine, IsdfHeader.build(
        r_mu_fft_idx=rows, fft_grid=BOX__isdf_header_lattice, lattice=FINE__isdf_header_lattice, density='scalar',
        vertex_mu_L=0), mode='w')

    # Box cells: the datasets of the format before the attribute, nothing more.
    with h5py.File(box, "r") as f:
        group = f["isdf_header/centroids"]
        assert not group.attrs.keys()
        assert np.array_equal(group["r_mu_fft_idx"][:], cells)
        assert np.array_equal(group["r_mu_crystal"][:],
                              cells.astype(np.float64) / np.asarray(BOX__isdf_header_lattice, np.float64))
    assert read_isdf_header(box).centroid_lattice is None
    assert probe_zeta_file(box).centroid_lattice is None

    with h5py.File(fine, "r") as f:
        attr = f["isdf_header/centroids"].attrs["centroid_lattice"]
        assert attr.dtype == np.int64 and tuple(attr) == FINE__isdf_header_lattice
    header = read_isdf_header(fine, centroid_lattice=FINE__isdf_header_lattice)
    assert header.centroid_lattice == FINE__isdf_header_lattice
    assert np.array_equal(header.r_mu_fft_idx, rows)
    assert np.array_equal(header.r_mu_crystal, rows / np.asarray(FINE__isdf_header_lattice, np.float64))
    assert probe_zeta_file(fine).centroid_lattice == FINE__isdf_header_lattice

    refusal = "GATE isdf_centroid_lattice: got: .*want: .*why: .*fix: "
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(fine)                       # a reader of box cells
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(box, centroid_lattice=FINE__isdf_header_lattice)
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(fine, centroid_lattice=(24, 20, 36))

    # The check of a header group against a run's rows: the set it was made
    # with passes; one row one step away, or the same integers read as box
    # cells, is refused.
    moved = rows.copy()
    moved[0, 2] += 1
    with h5py.File(fine, "r") as f:
        require_centroid_rows(f["isdf_header"], rows, FINE__isdf_header_lattice, BOX__isdf_header_lattice)
        for other, lattice in ((moved, FINE__isdf_header_lattice), (rows, BOX__isdf_header_lattice)):
            with pytest.raises(ValueError, match=refusal):
                require_centroid_rows(f["isdf_header"], other, lattice, BOX__isdf_header_lattice)
    with h5py.File(box, "r") as f:
        require_centroid_rows(f["isdf_header"], cells, BOX__isdf_header_lattice, BOX__isdf_header_lattice)


def test_centroid_digest_is_mains_on_the_box_and_names_any_other_lattice():
    """The restart and receipt stamp: on the box the MD5 of the int64 C-order
    rows (every stamp written before the lattice); on another lattice the same
    bytes followed by the three int64 extents."""
    rows = np.random.default_rng(5).integers(0, 10, size=(7, 3)).astype(np.int32)
    flat = np.ascontiguousarray(rows.astype(np.int64)).tobytes()
    assert centroid_table_md5(rows, BOX__isdf_header_lattice, BOX__isdf_header_lattice) == hashlib.md5(flat).hexdigest()
    off = centroid_table_md5(rows, FINE__isdf_header_lattice, BOX__isdf_header_lattice)
    assert off == hashlib.md5(flat + np.asarray(FINE__isdf_header_lattice, np.int64).tobytes()).hexdigest()
    # The same integers on two lattices are two point sets.
    assert len({centroid_table_md5(rows, BOX__isdf_header_lattice, BOX__isdf_header_lattice), off,
                centroid_table_md5(rows, (24, 20, 36), BOX__isdf_header_lattice)}) == 3


# ==========================================================================
# Source: tests/test_gw_lattice_rows_cpu.py
# ==========================================================================
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

BOX__gw_lattice_rows = (4, 6, 8)
REFINE = 3                       # lattice (12, 18, 24): every box cell is a row
TAU = np.array([0.5, 0.0, 0.5])  # inversion about tau/2: r -> -r + tau


def _system():
    """WFN-shaped stub: 4x1x1 k grid, {E, I} with a fractional translation."""
    grid = np.asarray([4, 1, 1])
    coords = np.indices(tuple(grid)).reshape(3, -1).T
    reps = np.asarray(sorted({min(tuple(k), tuple((-k) % grid)) for k in coords}))
    matrices = np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
    return SimpleNamespace(
        kgrid=grid, shift=np.zeros(3), kpoints=reps / grid, nkpts=len(reps),
        ntran=2, sym_matrices=matrices,
        translations=2.0 * np.pi * np.stack([np.zeros(3), TAU]),
        trs_holds=True, avec=np.eye(3), bvec=np.eye(3), nspinor=1)


def _spheres(kfrac, cutoff=1.7):
    """Plane-wave spheres ``|k + G|^2 <= cutoff`` (unit metric), padded."""
    cube = np.stack(np.meshgrid(*(np.arange(-1, 2),) * 3, indexing="ij"), -1).reshape(-1, 3)
    sets = [cube[np.sum((k[None, :] + cube) ** 2, axis=1) <= cutoff] for k in kfrac]
    width = max(len(s) for s in sets)
    gvecs = np.zeros((len(sets), width, 3), np.int64)
    for i, s in enumerate(sets):
        gvecs[i, :len(s)] = s
    return gvecs, np.asarray([len(s) for s in sets]), width


def test_same_points_on_box_and_lattice_give_the_same_gw_tables_and_samples():
    import jax
    from jax.sharding import Mesh
    from symmetry_maps import SymMaps
    from common.centroid_basis import PackedCentroidBasis
    from common.gvec_fft_box import build_sphere_box_index
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.isdf_fitting import route_g_sample_operands
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    from isdf.zeta_mubatch import typed_child_G_tables

    jax.config.update("jax_enable_x64", True)
    if len(jax.devices()) < 4:
        pytest.skip("requires four virtual CPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    wfn = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn)

    # An orbit-closed set of box cells and the same points on the lattice.
    box = np.asarray(BOX__gw_lattice_rows)
    rng = np.random.default_rng(7)
    reps = np.stack([rng.integers(0, n, 9) for n in BOX__gw_lattice_rows], axis=1)
    images = (-reps + np.rint(box * TAU).astype(np.int64)) % box
    cells = np.unique(np.concatenate([reps, images]), axis=0).astype(np.int32)
    lattice = tuple(int(n) * REFINE for n in BOX__gw_lattice_rows)
    rows = cells * REFINE

    kfull = np.stack(np.unravel_index(np.arange(4), (4, 1, 1)), 1) / np.asarray((4, 1, 1))
    gpar, ngk_par, w_par = _spheres(wfn.kpoints)
    gch, ngk_ch, _ = _spheres(kfull)
    sphere_par = build_sphere_box_index(gpar, BOX__gw_lattice_rows, w_par, ngk_valid=ngk_par)

    got = {}
    for name, r, grid in (("box", cells, BOX__gw_lattice_rows), ("lattice", rows, lattice)):
        basis = PackedCentroidBasis.build(r, sym, grid, mesh)
        plan = build_centroid_k_unfold_plan(sym, r, grid, mesh, nspinor=1,
                                            parent_k_frac=wfn.kpoints, layout=basis.layout)
        wedge = resolve_qgrid_symmetry_tables(sym=sym, centroid_indices=r,
                                              lattice=grid, context="unit test")
        assert basis.lattice == grid and tuple(plan.lattice) == grid
        typed = typed_child_G_tables(plan, fft_grid=BOX__gw_lattice_rows, lattice=plan.lattice,
                                     sphere_par=sphere_par, gvec_child=gch,
                                     ngk_child=ngk_ch, k_child=kfull)
        g3, x = route_g_sample_operands(sphere_par, BOX__gw_lattice_rows, r, plan.lattice)
        got[name] = dict(
            packed=np.asarray(basis.layout.axis.packed_to_canonical),
            perm=plan.sym_perm, wraps=plan.L_table, use_ibz=wedge.use_ibz,
            q_tables=wedge.tables(), typed=typed, g3=g3, x=x)
    a, b = got["box"], got["lattice"]
    assert a["use_ibz"] and b["use_ibz"]
    for key in ("packed", "perm", "wraps"):
        assert np.array_equal(a[key], b[key]), key
    for u, v in zip(a["q_tables"], b["q_tables"]):
        assert np.array_equal(u, v)
    for u, v in zip(a["typed"], b["typed"]):
        assert np.array_equal(u, v)                     # same snapped translation
    assert np.array_equal(a["x"], b["x"])               # n/N == 3n/3N exactly

    # Route-G samples: box residues at box cells, Miller indices on the lattice.
    live = np.arange(w_par)[None, :] < ngk_par[:, None]
    assert np.array_equal(b["g3"][live], gpar[live]) and not np.any(b["g3"][~live])
    phase = lambda g3, x: np.exp(2j * np.pi * np.einsum(
        "kgd,md->kgm", wfn.kpoints[:, None, :] + g3, x))
    assert np.max(np.abs(phase(a["g3"], a["x"]) - phase(b["g3"], b["x"]))[live]) < 1e-12

    # A row that is no box cell: the operands are the stored G and rows / M.
    off = np.asarray([[1, 2, 5]])
    g3, x = route_g_sample_operands(sphere_par, BOX__gw_lattice_rows, off, lattice)
    assert np.array_equal(x, off / np.asarray(lattice, np.float64))
    assert np.array_equal(g3[live], gpar[live])
    # A slot on the Nyquist plane (G_x = +2 of n_x = 4) has two Miller indices
    # that agree only at box cells: refused off the box, kept on it.
    nyquist = build_sphere_box_index(np.array([[[2, 0, 0]]]), BOX__gw_lattice_rows, 1, ngk_valid=[1])
    route_g_sample_operands(nyquist, BOX__gw_lattice_rows, cells, BOX__gw_lattice_rows)
    with pytest.raises(ValueError, match="GATE centroid_lattice_nyquist"):
        route_g_sample_operands(nyquist, BOX__gw_lattice_rows, rows, lattice)
