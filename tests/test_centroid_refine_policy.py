"""Host-side policy of the Coulomb refinement (no device): when it runs, occupations, translations, the descent.

``refine_stage.refine_policy`` decides ``--refine auto`` before the selection is spent: the refinement runs on the
charge channel of a scalar or spinor GW input file whose Coulomb settings it reproduces, for an insulator on the
full uniform k grid, when ``device_bytes_estimate`` fits in 85 % of a card; otherwise ``auto`` writes the pool
selection with the reason, and ``--refine coulomb`` refuses by name.  ``occupied_count`` takes an occupation within
``OCC_TOL`` (1e-6) of 0 or 1 as empty or filled, as GW's insulator test does; ``exact_translations`` snaps a
translation the space-group finder accepted (within 1e-6 of a small fraction) to that fraction, because the point
lattice needs translations to a hundredth of a step (2e-8 at 484000 points).  ``refine_points`` treats a trial step
that would merge two points as a step to refuse, not a run to stop.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from centroid import refine_stage
from centroid.refine_stage import (OCC_TOL, device_bytes_estimate, exact_translations, occupied_count,
                                   refine_policy)


def test_occupations_within_gw_tolerance_count_as_filled():
    occ = np.zeros((4, 8))
    occ[:, :3] = 1.0 - 3e-9                     # a smeared insulator's edge, insulating for GW
    occ[:, 3:] = 2e-10
    assert occupied_count(occ) == 3
    occ[1, 2] = 1.0 - 10 * OCC_TOL              # a partly filled band at one k: a metal
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        occupied_count(occ)


def test_translations_snapped_to_exact_fractions():
    tau = np.array([[0.5 + 5e-8, 1 / 3 + 3e-7, 0.123456], [0.25, 0.0, 0.75 - 2e-6]])
    got = exact_translations(tau)
    assert got[0, 0] == 0.5 and got[0, 1] == 1 / 3 and got[1, 0] == 0.25 and got[1, 1] == 0.0
    assert got[0, 2] == 0.123456 and got[1, 2] == 0.75 - 2e-6      # not a small fraction / too far: unchanged
    assert np.array_equal(exact_translations(got), got)


def test_memory_estimate_against_the_measured_cases():
    """NiO, 4224 points on 2 x 2 x 2 k: 36.4 GB measured per card; CrI3 144/1018 on 3 x 3 x 1 at the predicted
    2185 points fits an 80 GB card; Si on a 20 x 20 x 20 grid does not, at any useful count."""
    nio = device_bytes_estimate(n_k=8, n_band=606, n_s=2, n_g=3000, n_points=4224, n_q=8, n_probes=16,
                                n_left=64, n_right=606, n_dev=4)
    assert 30e9 < nio < 60e9
    cri3 = device_bytes_estimate(n_k=9, n_band=1018, n_s=2, n_g=76500, n_points=2185, n_q=9, n_probes=16,
                                 n_left=144, n_right=1018, n_dev=4)
    assert cri3 < 0.85 * 80e9
    si = device_bytes_estimate(n_k=8000, n_band=52, n_s=2, n_g=300, n_points=270, n_q=8000, n_probes=16,
                               n_left=16, n_right=52, n_dev=4)
    assert si > 80e9


def _args(**over):
    base = dict(density_mode="scalar", refine_probes=16, refine_iterations=60)
    base.update(over)
    return SimpleNamespace(**base)


def _wfn():
    return SimpleNamespace(occs=np.repeat([[1.0] * 4 + [0.0] * 8], 8, axis=0), kgrid=(2, 2, 2), shift=(0, 0, 0),
                           kvecs=lambda k: np.array(list(np.ndindex(2, 2, 2))) / 2.0, nspinor=2, ngkmax=500)


def test_auto_decides_and_coulomb_refuses(monkeypatch):
    mesh = SimpleNamespace(devices=np.zeros(4))
    windows, box, group = ((0, 8), (0, 12)), (24, 24, 24), (None, None)
    call = lambda args, deck, n=100, strict=False: refine_policy(args, _wfn(), deck, windows, box, group, n, mesh,
                                                                  strict=strict)
    ok, why = call(_args(density_mode="current"), {"sys_dim": 3})
    assert not ok and "current" in why
    ok, why = call(_args(), None)
    assert not ok and "-i" in why
    ok, why = call(_args(), {"sys_dim": 3, "bispinor": True})
    assert not ok and "bispinor" in why
    with pytest.raises(ValueError, match="GATE refine_bispinor"):
        call(_args(), {"sys_dim": 3, "bispinor": "true"}, strict=True)
    # the static conditions pass (stubbed: they need the Coulomb service); memory decides
    monkeypatch.setattr(refine_stage, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    assert call(_args(), {"sys_dim": 3}) == (True, None)
    ok, why = call(_args(), {"sys_dim": 3}, n=200000)
    assert not ok and "GB per card" in why
    with pytest.raises(ValueError, match="GATE refine_memory"):
        call(_args(), {"sys_dim": 3}, n=200000, strict=True)
    # a refusal of the static conditions becomes the reason under auto, and stays a refusal under coulomb
    def smeared(*a, **k):
        raise ValueError("GATE refine_occupations: got: k-point 0 with occupations [0.5]; want: x; why: y; fix: z")
    monkeypatch.setattr(refine_stage, "preflight", smeared)
    ok, why = call(_args(), {"sys_dim": 3})
    assert not ok and why.startswith("refine_occupations: got: k-point 0")
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        call(_args(), {"sys_dim": 3}, strict=True)


def test_a_step_that_merges_points_is_refused_not_fatal():
    """Two points pulled together (J = their squared distance): every trial that would put them on one lattice row
    is refused by the line search; the descent ends with two distinct rows and a lower J."""
    from centroid.refine_descent import refine_points
    box, fine = (8, 8, 8), (64, 64, 64)
    rows = np.array([[1, 1, 1], [5, 5, 5]])
    ident = np.eye(3, dtype=np.int64)[None]

    def pull(r, lattice):
        u = r / np.asarray(lattice, dtype=np.float64)
        d = u[0] - u[1]
        return float(d @ d) + 1e-3, np.stack([2 * d, -2 * d])

    res = refine_points(pull, rows, box, ident, np.zeros((1, 3)), np.eye(3) * 6.0, fine_lattice=fine,
                        max_iters=60, stop=(5, 0.03), accept_cap=True)
    assert len(np.unique(res.rows, axis=0)) == 2 and res.value < res.value_start


def test_auto_count_grows_until_the_tolerances_residual():
    """``n_centroids auto`` with the refinement: a set whose refined J_v already meets the tolerance's J_v (within
    the slack) is kept; a set 6 times short grows, each step within GROW_STEP, until its J_v meets it or the rounds
    run out (cells with deep kept shells were 1.05 to 1.74 times short of the count)."""
    from centroid.refine_stage import GROW_ROUNDS, GROW_SLACK, GROW_STEP, grow_to_tolerance
    rule = SimpleNamespace(residual=1e-5, L=16.0, B=52.0, n_atoms=2, tolerance_mev=5.0)
    dens = {"left": np.ones((12, 12, 12)), "right": np.ones((12, 12, 12))}
    wfn = SimpleNamespace(cell_volume=270.0)
    rows = []
    row = lambda label, text: rows.append((label, text))
    assert grow_to_tolerance(None, rule, dens, wfn, None, {"j_v_end": 1.1e-5}, 272, row,
                             place=None, refine=None) is None
    assert rows[-1][0] == "count check" and rows[-1][1].endswith("kept")
    placed = []

    def place(n):
        placed.append(n)
        return np.zeros((n, 3), dtype=np.int64), n

    def refine(rows_in):                       # J_v falls as N^-6 (an exponential tail seen locally)
        n = len(rows_in)
        return SimpleNamespace(rows=rows_in, lattice=(1, 1, 1), receipt={"j_v_end": 6e-5 * (272 / n) ** 6})

    got = grow_to_tolerance(None, rule, dens, wfn, None, {"j_v_end": 6e-5}, 272, row, place=place, refine=refine)
    assert got.receipt["grown_from"] == 272 and 1 <= got.receipt["rounds"] <= GROW_ROUNDS
    steps = [b / a for a, b in zip([272] + placed[:-1], placed)]
    assert all(GROW_STEP[0] - 0.01 <= s <= GROW_STEP[1] + 0.01 for s in steps)
    assert got.receipt["j_v_end"] <= GROW_SLACK * rule.residual


def test_growth_hands_every_start_to_the_refinement():
    """A growth round passes what ``place`` returns to ``refine`` unchanged, so a caller that places several seeds
    has all of them refined at the grown count (a round that kept seed 0 alone wrote CsAu at 8.0 meV where the
    lowest J of three seeds gave 2.4 meV)."""
    from centroid.refine_stage import grow_to_tolerance
    rule = SimpleNamespace(residual=1e-5, L=16.0, B=52.0, n_atoms=2, tolerance_mev=5.0)
    dens = {"left": np.ones((12, 12, 12)), "right": np.ones((12, 12, 12))}
    wfn = SimpleNamespace(cell_volume=270.0)
    seen = []

    def place(n):
        return [np.full((n, 3), seed, dtype=np.int64) for seed in (0, 1, 2)], n

    def refine(starts):                        # seed 1 is the deepest minimum
        seen.append(len(starts))
        j_v = {0: 4e-5, 1: 8e-6, 2: 2e-5}
        best = min(starts, key=lambda rows: j_v[int(rows[0, 0])])
        return SimpleNamespace(rows=best, lattice=(1, 1, 1), receipt={"j_v_end": j_v[int(best[0, 0])]})

    got = grow_to_tolerance(None, rule, dens, wfn, None, {"j_v_end": 6e-5}, 272, lambda *a: None,
                            place=place, refine=refine)
    assert seen == [3] and int(got.rows[0, 0]) == 1 and got.receipt["rounds"] == 1


def test_deep_shell_cells_get_three_starts():
    """The density start of a cell that keeps deep shells is placed from three seeds by default; NiO and Si keep
    one (their sets did not depend on the seed)."""
    from centroid.count_rule import deep_shell_cell as _deep_shell_cell
    rule = SimpleNamespace(n_semicore=16.0)
    assert _deep_shell_cell((rule, ((55, 1, 1), (79, 1, 1))))                     # CsAu, Cs 5s5p and Au 5s5p kept
    assert not _deep_shell_cell((rule, ((28, 2, 2), (8, 2, 6))))                  # NiO: semicore, no atom from Rb on
    assert not _deep_shell_cell((SimpleNamespace(n_semicore=0.0), ((42, 1, 6), (16, 2, 6))))
    assert not _deep_shell_cell(None) and not _deep_shell_cell((rule, ()))
