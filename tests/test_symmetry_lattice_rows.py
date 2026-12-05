"""Exact row action of space groups on a lattice (``symmetry_maps.lattice_rows``).

The reference is independent of the service's arithmetic: every image is
enumerated in exact fractions (``fractions.Fraction``), for ten crystals whose
groups are recovered from their atoms.  Host NumPy only, no device.
"""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from symmetry_maps import (
    FINE_LATTICE_EXTENT, centroid_source_map_and_wrap, fine_lattice, invariant_lattice,
    lattice_integer_action, lattice_orbit_structure, permutation_orbit_labels,
    recover_atomic_space_group, require_invariant_lattice, rows_on_lattice,
    snap_representatives_to_lattice, unfold_orbits_on_lattice,
    verify_centroid_orbit_closure)
from symmetry_maps.lattice_rows import rows_of_cells

_HEX = [[1, 0, 0], [-.5, np.sqrt(.75), 0], [0, 0, 1.63]]
_T, _U = 1/3, 2/3
#: name -> (lattice vectors (rows), fractional atoms, species, a box the group preserves)
CRYSTALS = {
    "Si": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]],
           [[0, 0, 0], [.25, .25, .25]], [0, 0], (24, 24, 24)),
    "Si shifted origin": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]],
                          [[.1, 0, 0], [.35, .25, .25]], [0, 0], (20, 20, 20)),
    "NiO short cell": ([[2, 1, 1], [1, 2, 1], [1, 1, 2]],
                       [[0, 0, 0], [.5, .5, .5], [.25, .25, .25], [.75, .75, .75]],
                       [0, 1, 2, 2], (12, 12, 12)),
    "hcp": (_HEX, [[_T, _U, .25], [_U, _T, .75]], [0, 0], (12, 12, 20)),
    "wurtzite": (_HEX, [[_T, _U, 0], [_U, _T, .5], [_T, _U, .375], [_U, _T, .875]],
                 [0, 0, 1, 1], (12, 12, 16)),
    "graphite": (_HEX, [[0, 0, .25], [0, 0, .75], [_T, _U, .25], [_U, _T, .75]],
                 [0, 0, 0, 0], (12, 12, 24)),
    "hBN": (_HEX, [[_T, _U, .25], [_U, _T, .25], [_U, _T, .75], [_T, _U, .75]],
            [0, 1, 0, 1], (12, 12, 24)),
    "monoclinic P2_1": ([[1, 0, 0], [0, 1.3, 0], [-.4, 0, 1.7]],
                        [[.125, 0, .1875], [.875, .5, .8125],
                         [.3, .1, .45], [.7, .6, .55]], [0, 0, 1, 1], (10, 16, 14)),
    "orthorhombic": ([[1, 0, 0], [0, 1.2, 0], [0, 0, 1.5]],
                     [[0, 0, 0], [.5, .5, .5]], [0, 1], (10, 12, 16)),
    "tetragonal P4_1": ([[1, 0, 0], [0, 1, 0], [0, 0, 1.4]],
                        [[.2, .1, 0], [.9, .2, .25], [.8, .9, .5], [.1, .8, .75],
                         [.3, .4, .125], [.6, .3, .375], [.7, .6, .625], [.4, .7, .875]],
                        [0, 0, 0, 0, 1, 1, 1, 1], (20, 20, 16)),
}
#: Operations each crystal must give (so that no case passes on the identity alone).
N_OPS = {"Si": 48, "Si shifted origin": 48, "NiO short cell": 12, "hcp": 24,
         "wurtzite": 12, "graphite": 24, "hBN": 24, "monoclinic P2_1": 2,
         "orthorhombic": 8, "tetragonal P4_1": 4}


def _group(name):
    avec, atoms, species, box = CRYSTALS[name]
    R, Rinv, tau = recover_atomic_space_group(
        np.array(avec, float), np.array(atoms, float), np.array(species))
    assert len(R) == N_OPS[name], (name, len(R))
    return R, Rinv, tau, box


def _exact_image(row, lattice, rot, shift):
    """``Rinv r + tau (mod 1)`` in fractions; ``None`` if it is off the lattice."""
    out = []
    for a in range(3):
        value = sum(int(rot[a][b]) * Fraction(int(row[b]), int(lattice[b]))
                    for b in range(3)) + shift[a]
        scaled = (value % 1) * int(lattice[a])
        if scaled.denominator != 1:
            return None
        out.append(int(scaled))
    return tuple(out)


def _exact_tau(tau):
    exact = [[Fraction(float(v)).limit_denominator(240) for v in row] for row in tau]
    assert np.max(np.abs(np.array(exact, float) - tau)) < 1e-9
    return exact


@pytest.mark.parametrize("name", list(CRYSTALS))
def test_fine_lattice_holds_every_invariant_box(name):
    """``fine_lattice`` (the lattice of refined points): the 483840 lattice wherever the FFT box divides it, so refined
    files of such boxes come out as before; for extents 483840 does not hold (250 beside 80, 81, 125, 243 x 250 x
    256) a lattice that contains the box, is mapped onto itself by every operation and stays below 2^21 per axis,
    with a step no coarser than about a third of the default; a box the group does not map onto itself refuses."""
    R, Rinv, tau, box = _group(name)
    assert fine_lattice(box, Rinv, tau) == invariant_lattice(tau)
    rng = np.random.default_rng(11)
    n_tested = 0
    for cand in ((80, 80, 250), (250, 250, 250), (81, 81, 81), (125, 125, 250), (243, 250, 256), (72, 72, 245),
                 (100, 100, 100), (500, 500, 500), (100, 100, 500), (84, 84, 1000)):
        if not lattice_integer_action(cand, Rinv, tau)[2].all():
            if int(np.lcm.reduce(np.array(cand))) > (1 << 21) - 1:
                with pytest.raises(ValueError, match="GATE centroid_lattice_invariance"):
                    fine_lattice(cand, Rinv, tau)
            continue
        lat = fine_lattice(cand, Rinv, tau)
        assert all(m % n == 0 for m, n in zip(lat, cand)), (cand, lat)
        assert lattice_integer_action(lat, Rinv, tau)[2].all(), (cand, lat)
        assert max(lat) < (1 << 21) and min(lat) >= FINE_LATTICE_EXTENT // 3, (cand, lat)
        rows = np.column_stack([rng.integers(0, n, 5) for n in cand])
        back = rows_on_lattice(rows, cand, lat)
        assert np.array_equal(rows_on_lattice(back, lat, cand), rows)
        n_tested += 1
    assert n_tested >= 1


@pytest.mark.parametrize("name", list(CRYSTALS))
def test_row_action_and_unfold_match_exact_fractions(name):
    R, Rinv, tau, box = _group(name)
    exact_tau = _exact_tau(tau)
    rng = np.random.default_rng(len(name))
    fine = invariant_lattice(tau)
    assert fine == (FINE_LATTICE_EXTENT,) * 3
    lattices = [box, tuple(2 * n for n in box), fine, (7, 9, 11), (box[0], box[1], 7)]
    n_invariant = 0
    for lattice in lattices:
        rows = np.column_stack([rng.integers(0, m, 6) for m in lattice])
        rows = np.concatenate([rows, np.eye(3, dtype=np.int64), [[0, 0, 0]]])
        A, t, ok = lattice_integer_action(lattice, Rinv, tau)
        for s in range(len(Rinv)):
            want = [_exact_image(row, lattice, Rinv[s], exact_tau[s]) for row in rows]
            # the lattice is invariant under s iff the unit rows and the origin stay on it
            assert bool(ok[s]) == all(image is not None for image in want[-4:])
            if ok[s]:
                got = (rows @ A[s].T + t[s]) % np.array(lattice)
                assert [tuple(map(int, image)) for image in got] == want
        if not ok.all():
            with pytest.raises(ValueError, match="GATE centroid_lattice_invariance"):
                unfold_orbits_on_lattice(rows, lattice, Rinv, tau)
            continue
        n_invariant += 1
        # Orbits: the transitive closure in fractions against the unfold.
        unfolded, orbit_id = unfold_orbits_on_lattice(rows, lattice, Rinv, tau)
        assert unfolded.dtype == np.int64 and orbit_id.dtype == np.int32
        orbits = {}
        for row in rows:
            orbit = frozenset(_exact_image(row, lattice, Rinv[s], exact_tau[s])
                              for s in range(len(Rinv)))
            orbits[min(orbit)] = orbit
        got_rows = [tuple(map(int, row)) for row in unfolded]
        assert len(set(got_rows)) == len(got_rows) == sum(map(len, orbits.values()))
        for label, smallest in enumerate(sorted(orbits)):
            assert {got_rows[i] for i in np.flatnonzero(orbit_id == label)} == orbits[smallest]
        # first occurrence, operation-major: the identity is operation 0
        assert got_rows[:len(set(map(tuple, rows.tolist())))] == list(dict.fromkeys(
            tuple(map(int, row)) for row in rows))
        # The structure read back from the closed set, and the float verifier's opinion.
        oid, rep, stabilizer, projector = lattice_orbit_structure(unfolded, lattice, Rinv, tau)
        assert np.array_equal(oid, orbit_id)
        assert [got_rows[i] for i in rep] == sorted(orbits)
        sizes = np.bincount(oid)
        assert np.array_equal(stabilizer.sum(axis=1) * sizes, np.full(len(rep), len(Rinv)))
        np.testing.assert_allclose(np.einsum("oab,obc->oac", projector, projector),
                                   projector, atol=1e-12)
        assert verify_centroid_orbit_closure(
            unfolded / np.array(lattice), R, tau=tau).closed
    assert n_invariant >= 3          # the box, its double and the fine lattice


@pytest.mark.parametrize("name", list(CRYSTALS))
def test_source_map_is_the_same_on_the_box_and_on_finer_lattices(name):
    R, Rinv, tau, box = _group(name)
    exact_tau = _exact_tau(tau)
    rng = np.random.default_rng(7 + len(name))
    reps = np.column_stack([rng.integers(0, m, 5) for m in box])
    reps = np.concatenate([reps, [[0, 0, 0]]])             # a special position too
    rows, orbit_id = unfold_orbits_on_lattice(reps, box, Rinv, tau)
    rows = rows[rng.permutation(len(rows))]                # tables must not need an order
    perm, wrap = centroid_source_map_and_wrap(rows, R, 2*np.pi*tau, box)
    assert perm.dtype == np.int32 and wrap.dtype == np.int8

    # Reference in fractions: y = mtrx (x - tau) = x_alpha + L.
    where = {tuple(map(int, row)): i for i, row in enumerate(rows)}
    for s in range(len(R)):
        for mu, row in enumerate(rows):
            y = [sum(int(R[s][a][b]) * (Fraction(int(row[b]), box[b]) - exact_tau[s][b])
                     for b in range(3)) for a in range(3)]
            cell = tuple(int((v % 1) * box[a]) for a, v in enumerate(y))
            assert perm[s, mu] == where[cell]
            assert wrap[s, mu].tolist() == [int(v // 1) for v in y]

    # The same points on a multiple of the box and on the fine lattice: the
    # search answers where the cell table answered, with the same tables.
    structure = lattice_orbit_structure(rows, box, Rinv, tau)
    for lattice in (tuple(3 * n for n in box), invariant_lattice(tau)):
        finer = rows_on_lattice(rows, box, lattice)
        assert np.array_equal(rows_on_lattice(finer, lattice, box), rows)
        perm_f, wrap_f = centroid_source_map_and_wrap(finer, R, 2*np.pi*tau, lattice)
        assert np.array_equal(perm_f, perm) and np.array_equal(wrap_f, wrap)
        for ours, theirs in zip(lattice_orbit_structure(finer, lattice, Rinv, tau),
                                structure):
            assert np.array_equal(ours, theirs)
    # one partition, from the group action table and from the rows
    labels = permutation_orbit_labels(perm)
    assert len(set(zip(labels.tolist(), structure[0].tolist()))) == labels.max() + 1

    # The two tables of the one lookup, with repeated rows and absent cells.
    keys = rng.integers(0, 500, 300)
    cells = rng.integers(0, 600, (4, 250))
    table = rows_of_cells(cells, keys, 600, dense=True)
    assert np.array_equal(table, rows_of_cells(cells, keys, 600, dense=False))
    assert (table < 0).any() and np.array_equal(keys[table[table >= 0]], cells[table >= 0])


def test_closure_negative_controls_and_refusals():
    R, Rinv, tau, box = _group("Si")
    rows, orbit_id = unfold_orbits_on_lattice([[1, 2, 5], [0, 0, 0], [3, 3, 7]], box, Rinv, tau)
    moved = rows.copy()
    moved[5, 2] = (moved[5, 2] + 1) % box[2]
    for broken in (np.delete(rows, 5, axis=0), moved):       # row removed, row moved a step
        with pytest.raises(RuntimeError, match="orbit closure failed"):
            centroid_source_map_and_wrap(broken, R, 2*np.pi*tau, box)
        with pytest.raises(ValueError, match="GATE centroid_orbit_closure"):
            lattice_orbit_structure(broken, box, Rinv, tau)
        assert not verify_centroid_orbit_closure(broken / np.array(box), R, tau=tau).closed
    with pytest.raises(ValueError, match="GATE centroid_orbit_closure.*same point"):
        lattice_orbit_structure(np.concatenate([rows, rows[:1]]), box, Rinv, tau)

    # A box the group does not preserve (36 x 36 x 40: section 5.2 of the report), and
    # a translation off the lattice (quarter translations on an odd box).
    for lattice in ((36, 36, 40), (9, 9, 9)):
        assert not lattice_integer_action(lattice, Rinv, tau)[2].all()
        with pytest.raises(ValueError, match="GATE centroid_lattice_invariance.*fix:"):
            require_invariant_lattice(lattice, Rinv, tau)
    assert int(lattice_integer_action((36, 36, 40), Rinv, tau)[2].sum()) == 4
    with pytest.raises(ValueError, match="GATE centroid_lattice_range"):
        require_invariant_lattice((1 << 21,) * 3, Rinv, tau)
    with pytest.raises(ValueError, match="GATE centroid_lattice_range"):
        rows_on_lattice([[(1 << 40) - 1, 1, 1]], (1 << 40, 2, 2), (1 << 41, 2, 2))
    with pytest.raises(ValueError, match="GATE centroid_lattice_rows"):
        unfold_orbits_on_lattice([[0, 0, 24]], box, Rinv, tau)
    with pytest.raises(ValueError, match="GATE centroid_lattice_rows"):
        centroid_source_map_and_wrap(rows + [0, 0, 24], R, 2*np.pi*tau, box)
    with pytest.raises(ValueError, match="GATE centroid_lattice_rescale"):
        rows_on_lattice(rows, box, (36, 36, 36))
    with pytest.raises(ValueError, match="GATE centroid_orbit_merge"):
        unfold_orbits_on_lattice(rows[orbit_id == orbit_id[0]][:2], box, Rinv, tau,
                                 require_distinct=True)
    with pytest.raises(ValueError, match="GATE centroid_lattice_translations"):
        invariant_lattice(np.array([[.3 / FINE_LATTICE_EXTENT, 0, 0]]))
    # the largest lattice a flat int64 key holds still unfolds exactly
    top = ((1 << 21) - 1,) * 3
    corner = unfold_orbits_on_lattice([[top[0] - 1, 5, 0]], top, Rinv[:1], tau[:1])[0]
    assert corner.tolist() == [[top[0] - 1, 5, 0]]


def test_moved_representatives_give_a_closed_set_with_the_same_orbits():
    """The round trip the refinement stage makes: closed set -> representatives and
    site symmetry -> constrained move -> rows on the fine lattice -> closed set."""
    for name in ("Si", "hBN", "wurtzite"):
        R, Rinv, tau, box = _group(name)
        rng = np.random.default_rng(3)
        reps = np.column_stack([rng.integers(0, m, 8) for m in box])
        special = np.array([[0, 0, 0], [3, 3, 3], [box[0]//3, 2*box[1]//3, 1],
                            [2, 2, 5], [0, 0, 7]]) % np.array(box)
        rows, _ = unfold_orbits_on_lattice(np.concatenate([reps, special]), box, Rinv, tau)
        orbit_id, rep, stabilizer, projector = lattice_orbit_structure(rows, box, Rinv, tau)
        sizes = np.bincount(orbit_id)
        assert sizes.min() < len(Rinv) and sizes.max() == len(Rinv)   # special and general

        fine = invariant_lattice(tau)
        start = rows[rep] / np.array(box)
        still = snap_representatives_to_lattice(start, fine, Rinv, tau, stabilizer=stabilizer)
        assert np.array_equal(still, rows_on_lattice(rows[rep], box, fine))   # no move, no change

        delta = rng.normal(scale=3e-3, size=start.shape)
        target = start + np.einsum("oab,ob->oa", projector, delta)
        new_reps = snap_representatives_to_lattice(target, fine, Rinv, tau, stabilizer=stabilizer)
        assert np.max(np.abs(new_reps / fine[0] - target % 1.0)) < 3 / fine[0]
        new_rows, new_id = unfold_orbits_on_lattice(new_reps, fine, Rinv, tau,
                                                    require_distinct=True)
        # the same number of points, orbit by orbit; closed; nothing left on the box
        new_structure = lattice_orbit_structure(new_rows, fine, Rinv, tau)
        assert sorted(np.bincount(new_id).tolist()) == sorted(sizes.tolist())
        assert len(new_rows) == len(rows)
        assert sorted(new_structure[2].sum(axis=1).tolist()) == sorted(
            stabilizer.sum(axis=1).tolist())
        assert verify_centroid_orbit_closure(new_rows / np.array(fine), R, tau=tau).closed
        centroid_source_map_and_wrap(new_rows, R, 2*np.pi*tau, fine)

        # A special position pushed off its element is refused, not unfolded into more points.
        o = int(np.argmin(sizes))
        off = start.copy()
        off[o] += np.array([1.1e-3, 2.3e-3, 3.1e-3])
        with pytest.raises(ValueError, match="GATE centroid_special_position"):
            snap_representatives_to_lattice(off, fine, Rinv, tau, stabilizer=stabilizer)
        # A general position aimed at a special one keeps its own site symmetry: the row
        # steps off the element (at most two steps) instead of collapsing the orbit.
        g = int(np.argmax(sizes))
        aimed = snap_representatives_to_lattice(start[[o]], fine, Rinv, tau,
                                                stabilizer=stabilizer[[g]])
        step = (aimed - still[[o]] + fine[0] // 2) % fine[0] - fine[0] // 2
        assert 0 < np.abs(step).max() <= 2
        assert len(unfold_orbits_on_lattice(aimed, fine, Rinv, tau)[0]) == len(Rinv)
