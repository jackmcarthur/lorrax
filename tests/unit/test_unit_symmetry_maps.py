"""Consolidated LORRAX test suite: ``tests/unit/test_unit_symmetry_maps.py``.

Covers: test_symmetry_lattice_rows, test_symmetry_lazy_q_maps, test_symmetry_pullback_cache, test_star_wedge_kpoints_cpu, test_orbit_owner_planner, test_pc_prefix_projection.
"""

# ==========================================================================
# Source: tests/test_symmetry_lattice_rows.py
# ==========================================================================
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


# ==========================================================================
# Source: tests/test_symmetry_lazy_q_maps.py
# ==========================================================================
from types import SimpleNamespace
import warnings

import numpy as np
from ffi import _services
_services.ensure_on_path()
from symmetry_maps import SymMaps


def _system(identity):
    grid = np.asarray([4,3,2])
    coords = np.indices(tuple(grid)).reshape(3,-1).T
    if identity:
        shift = np.asarray([.5,.5,0.])
        coords = coords[np.random.default_rng(412).permutation(len(coords))]
        matrices = np.eye(3,dtype=np.int32)[None]
    else:
        shift = np.zeros(3)
        representatives = {min(tuple(k),tuple((-k)%grid)) for k in coords}
        coords = np.asarray(sorted(representatives))
        matrices = np.asarray([np.eye(3,dtype=np.int32),-np.eye(3,dtype=np.int32)])
    return SimpleNamespace(kgrid=grid,shift=shift,kpoints=(coords+shift)/grid,
        nkpts=len(coords),ntran=len(matrices),sym_matrices=matrices,
        translations=np.zeros((len(matrices),3)),trs_holds=True,
        avec=np.eye(3),bvec=np.eye(3),nspinor=1)


def _literal_map(full,qpoints):
    output = np.empty((len(full),len(qpoints)),dtype=np.int32)
    for i,k in enumerate(full):
        for j,q in enumerate(qpoints):
            delta = full-(k-q)
            delta -= np.rint(delta)
            distance = np.sum(np.abs(delta),axis=1)
            hit = np.flatnonzero(distance<1e-7)
            assert len(hit)==1
            output[i,j]=hit[0]
    return output


def test_lazy_q_tables_match_literal_and_preserve_view_mutation():
    for identity in (True,False):
        wfn = _system(identity)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            sym = SymMaps(wfn)
        assert bool(sym._q_map_identity)==identity
        lazy = ('kq_map','kqfull_map','all_unfolded_qpt_ids')
        assert all(name not in vars(sym) for name in lazy)
        assert sym.all_unfolded_qpts.ndim==2
        full = np.asarray(sym.unfolded_kpts)
        q_reduced = (
            np.mod(wfn.kpoints - wfn.shift / wfn.kgrid, 1.0)
            if identity else wfn.kpoints
        )
        expected_reduced = _literal_map(full,q_reduced)
        expected_full = _literal_map(full,sym.kvecs_asints/wfn.kgrid if identity else full)
        reduced = sym.kq_map
        np.testing.assert_array_equal(reduced,expected_reduced)
        assert reduced is sym.kq_map
        assert 'kqfull_map' not in vars(sym) and 'all_unfolded_qpt_ids' not in vars(sym)
        full_map = sym.kqfull_map
        np.testing.assert_array_equal(full_map,expected_full)
        assert full_map is sym.kqfull_map
        assert not np.shares_memory(reduced,full_map)
        assert 'all_unfolded_qpt_ids' not in vars(sym)
        pairs = sym.kvecs_asints[:,None,:]-sym.kvecs_asints[None,:,:]
        vectors = np.unique(pairs.reshape(-1,3),axis=0)
        lookup = {tuple(q):i for i,q in enumerate(vectors)}
        expected_labels = np.asarray([[lookup[tuple(q)] for q in row] for row in pairs],np.int32)
        np.testing.assert_array_equal(sym.all_unfolded_qpts,vectors)
        np.testing.assert_array_equal(sym.all_unfolded_qpt_ids,expected_labels)
        assert sym.all_unfolded_qpt_ids is sym.all_unfolded_qpt_ids

        # Build a fresh view before touching lazy arrays: it must retain the
        # historical shallow full/pair shares and independent reduced copy.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            parent = SymMaps(wfn)
        view = parent.trivial_view()
        assert view.kqfull_map is parent.kqfull_map
        assert view.all_unfolded_qpt_ids is parent.all_unfolded_qpt_ids
        assert view.all_unfolded_qpts is parent.all_unfolded_qpts
        np.testing.assert_array_equal(view.kq_map,parent.kqfull_map)
        assert not np.shares_memory(view.kq_map,parent.kqfull_map)
        old = int(parent.kqfull_map[0,0])
        view.kq_map[0,0]=-5
        assert parent.kqfull_map[0,0]==old
        view.kqfull_map[0,0]=-7
        assert parent.kqfull_map[0,0]==-7
        parent.kqfull_map[0,0]=old
        replacement = np.asarray([[92]],dtype=np.int32)
        view.kqfull_map=replacement
        assert view.kqfull_map is replacement and parent.kqfull_map.shape==expected_full.shape
        for name in lazy:
            setattr(sym,name,replacement)
            assert getattr(sym,name) is replacement

        # Old eager arrays represented construction-time geometry even when
        # a caller subsequently edited the writable coordinate metadata.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            frozen = SymMaps(wfn)
        old_full = frozen.unfolded_kpts.copy()
        old_coords = frozen.kvecs_asints.copy()
        qpoints = (
            np.mod(wfn.kpoints - wfn.shift / wfn.kgrid, 1.0)
            if identity else wfn.kpoints.copy()
        )
        frozen.unfolded_kpts[:] = 0
        frozen.kvecs_asints[:] = 0
        wfn.kpoints[:] = 0
        np.testing.assert_array_equal(frozen.kq_map,_literal_map(old_full,qpoints))
        np.testing.assert_array_equal(frozen.kqfull_map,
            _literal_map(old_full,old_coords/wfn.kgrid if identity else old_full))
        np.testing.assert_array_equal(frozen.all_unfolded_qpt_ids,expected_labels)


# ==========================================================================
# Source: tests/test_symmetry_pullback_cache.py
# ==========================================================================
import itertools
import weakref

import numpy as np
from ffi import _services
_services.ensure_on_path()
from symmetry_maps import SymMaps
from symmetry_maps.orbit_syms import _fft_grid_pullback_memo


def _typed_rows():
    rotation = np.asarray([[0,-1,0],[1,-1,0],[0,0,1]], dtype=np.int64)
    powers = (np.eye(3, dtype=np.int64), rotation, rotation@rotation)
    matrices = np.asarray([m for _ in range(4) for m in powers])
    translations = np.asarray([[0.,0.,j/4] for j in range(4) for _ in powers])*2*np.pi
    sym = SymMaps.__new__(SymMaps)
    sym.sym_matrices = matrices
    sym.sym_mats_k = np.concatenate((matrices,-matrices))
    sym.translations = translations
    return sym


def test_one_pass_pullback_is_exact_read_only_and_not_retained():
    sym = _typed_rows()
    grid = np.asarray([8,8,12])
    refs = []
    _fft_grid_pullback_memo.cache_clear()
    try:
        for row in range(12):
            table = sym.fft_grid_pullback(np.asarray([row]), grid, cache=False)
            expected = np.empty(int(np.prod(grid)), dtype=np.int32)
            shift = np.rint(sym.translations[row]/(2*np.pi)*grid).astype(np.int64)
            # Independent inverse action at each output grid point:
            # r_old = S*(r_new-tau), on this commensurate integer grid.
            for flat,new in enumerate(itertools.product(*(range(int(n)) for n in grid))):
                old = (sym.sym_matrices[row]@(np.asarray(new)-shift))%grid
                expected[flat] = np.ravel_multi_index(old, tuple(grid))
            np.testing.assert_array_equal(table[0], expected)
            assert not table.flags.writeable
            refs.append(weakref.ref(table))
            del table
        assert _fft_grid_pullback_memo.cache_info().currsize==0
        assert all(ref() is None for ref in refs)
        first = sym.fft_grid_pullback(np.asarray([0]), grid)
        assert first is sym.fft_grid_pullback(np.asarray([0]), grid)
        before = _fft_grid_pullback_memo.cache_info()
        transient = sym.fft_grid_pullback(np.asarray([0]), grid, cache=False)
        assert transient is not first
        np.testing.assert_array_equal(transient, first)
        assert not transient.flags.writeable
        assert _fft_grid_pullback_memo.cache_info()==before
        # Antiunitary rows use the same spatial pullback for a scalar field.
        np.testing.assert_array_equal(
            sym.fft_grid_pullback(np.asarray([12]), grid, cache=False), first)
    finally:
        _fft_grid_pullback_memo.cache_clear()


# ==========================================================================
# Source: tests/test_star_wedge_kpoints_cpu.py
# ==========================================================================
import os

import h5py
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(HERE, "hsuite", "fixture_na")


def _images_match(sym, stored, take):
    """Is every full-BZ k the image of its stored parent k (mod G)?"""
    full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    mats = np.asarray(sym.sym_mats_k, dtype=np.float64)
    rows = np.asarray(sym.sym_idx_k)
    mapped = np.einsum("kij,kj->ki", mats[rows], stored[np.asarray(take)])
    d = mapped - full
    return bool(np.all(np.abs(d - np.rint(d)) < 1e-8))


def test_star_wedge_kpoints(tmp_path):
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps
    from wfn_loader import WfnLoader
    from file_io.kin_ion import (
        KPOINTS_FULL_DATASET, KPOINTS_STORED_DATASET, queue_star_kpoints,
        star_wedge_kpoints)
    from file_io.restart_bundle import check_kpoints_against_run

    wfn = WfnLoader(os.path.join(FIXTURE, "WFN.h5"))
    sym = wfn.symmetry()
    stored, full = star_wedge_kpoints(sym)
    take, sidx, nss = symmetry_maps.star_wedge_tables(sym)
    assert stored.shape == (int(np.max(take)) + 1, 3) == (4, 3)
    assert full.shape == (int(sym.nk_tot), 3)
    # The stored list is the WFN's own k (mod G), in star order.
    labels, _ = symmetry_maps.star_wedge_rows(sym)
    d = stored - np.asarray(wfn.kpoints)[labels]
    assert np.max(np.abs(d - np.rint(d))) < 1e-12
    assert _images_match(sym, stored, take)
    assert not _images_match(sym, stored[::-1], take)

    class _IO:
        def __init__(self):
            self.queued = {}

        def write_attr(self, name, value):
            self.queued[name] = np.asarray(value)

    io = _IO()
    queue_star_kpoints(io, (stored, full), n_rows=4, nk_full=full.shape[0],
                       where="test")
    assert set(io.queued) == {KPOINTS_STORED_DATASET, KPOINTS_FULL_DATASET}
    with pytest.raises(ValueError, match="do not match"):
        queue_star_kpoints(io, (stored[:3], full), n_rows=4,
                           nk_full=full.shape[0], where="test")
    with pytest.raises(ValueError, match="without their k lists"):
        queue_star_kpoints(io, None, n_rows=4, nk_full=full.shape[0],
                           where="test")

    path = tmp_path / "star.h5"
    with h5py.File(path, "w") as f:
        for name, value in io.queued.items():
            f[name] = value
    notes = []
    assert check_kpoints_against_run(str(path), wfn.kvecs(), print_fn=notes.append)
    kirr_fullids = np.asarray(sym.kirr_fullids)
    assert check_kpoints_against_run(str(path), np.asarray(wfn.kpoints) + 1.0,
                                     rows=kirr_fullids, print_fn=notes.append)
    shifted = wfn.kvecs().copy()
    shifted[5] += 0.25
    with pytest.raises(ValueError, match="GATE k_list_mismatch"):
        check_kpoints_against_run(str(path), shifted, print_fn=notes.append)
    with pytest.raises(ValueError, match="GATE k_list_mismatch"):
        check_kpoints_against_run(str(path), wfn.kvecs()[:-1], print_fn=notes.append)
    assert notes == []
    # A file written before the lists existed is read unchecked, with a NOTE.
    assert not check_kpoints_against_run(
        os.path.join(FIXTURE, "kin_ion.h5"), wfn.kvecs(), print_fn=notes.append)
    assert len(notes) == 1 and "NOTE" in notes[0]


# ==========================================================================
# Source: tests/test_orbit_owner_planner.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np

from isdf.zeta_mubatch import best_owner_orbit_batches, owner_orbit_batches


def test_owner_search_preserves_exhaustive_tables_and_closed_orbits():
    for sizes in ((1, 1, 1, 2, 3, 5, 8), (6, 6, 6, 1, 2, 3), (12, 12, 4, 3, 2, 1)):
        logical, mu = sum(sizes), sum(sizes) + 7
        perm = np.broadcast_to(np.arange(mu), (3, mu)).copy()
        start = 0
        for size in sizes:
            group = np.arange(start, start + size)
            perm[1, group], perm[2, group] = np.roll(group, 1), np.roll(group, -1)
            start += size
        plan = SimpleNamespace(
            n_centroid_packed=mu, sym_idx=np.array([0, 1, 2]), sym_perm=perm,
            L_table=np.arange(9 * mu).reshape(3, mu, 3),
            layout=SimpleNamespace(axis=SimpleNamespace(active_mask=np.arange(mu) < logical)))
        for ranks in (4, 64, 144):
            for cap in (1, 7, 13, 29):
                best = None
                for c in range(cap, 0, -1):
                    candidate = owner_orbit_batches(plan, mu, ranks, c_target=c)
                    if best is not None and candidate.c > cap:
                        continue
                    cost = candidate.n_batch * (candidate.c + 1)
                    if best is None or cost < best[0]:
                        best = cost, candidate
                got = best_owner_orbit_batches(plan, mu, ranks, c_max=cap)
                expected = best[1]
                assert (got.c, got.n_batch) == (expected.c, expected.n_batch)
                for name in ('mu', 'left_perm', 'left_L', 'slot_of_packed'):
                    a, b = getattr(got, name), getattr(expected, name)
                    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                # An independent transport invariant: every active centroid
                # appears once, and every mapped source stays in its owner bin.
                assert sorted(got.mu[got.mu >= 0]) == list(range(logical))
                for batch in range(got.n_batch):
                    for owner in range(ranks):
                        local = got.mu[batch, owner * got.c:(owner + 1) * got.c]
                        live = local >= 0
                        for row in range(3):
                            source = local[got.left_perm[batch, owner, row, live]]
                            np.testing.assert_array_equal(source, perm[row, local[live]])
                            np.testing.assert_array_equal(
                                got.left_L[batch, owner, row, live], plan.L_table[row, local[live]])


# ==========================================================================
# Source: tests/test_pc_prefix_projection.py
# ==========================================================================
import numpy as np


def test_complex_factor_prefix_matches_numpy_with_ragged_tail_and_holes():
    import jax
    import jax.numpy as jnp
    from common.pivoted_cholesky import _prefix_factor_projection

    kernel = jax.jit(_prefix_factor_projection)
    rng = np.random.default_rng(46171)
    worst_scaled_error = 0.
    for budget, columns in (
        (0, (0,)),
        (5, (0, 1, 5)),
        (1153, (0, 1, 1023, 1024, 1025, 1152, 1153)),
        (3500, (0, 1023, 1024, 1025, 2048, 2049, 3072, 3073, 3499, 3500)),
    ):
        factor = rng.normal(size=(19, budget)) + 1j*rng.normal(size=(19, budget))
        pivot = rng.normal(size=budget) + 1j*rng.normal(size=budget)
        factor[:, 7::11] = 0  # Dependent columns can occur before later pivots.
        factor_j, pivot_j = jnp.asarray(factor), jnp.asarray(pivot)
        for j in columns:
            expected = factor[:, :j] @ np.conj(pivot[:j])
            actual = np.asarray(kernel(factor_j, pivot_j, jnp.int32(j)))
            scale = max(1., float(np.max(np.abs(expected), initial=0)))
            worst_scaled_error = max(
                worst_scaled_error, float(np.max(np.abs(actual-expected), initial=0))/scale)
            np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14*scale)
        np.testing.assert_array_equal(np.asarray(factor_j), factor)
        np.testing.assert_array_equal(np.asarray(pivot_j), pivot)
    print(f'prefix projection normalized maximum error: {worst_scaled_error:.3e}')


def test_umklapp_vector_1ulp_boundary_no_truncation():
    """get_umklapp_vector must round (not truncate) at the 1-ULP BZ boundary."""
    from symmetry_maps import SymMaps

    wfn = _system(identity=False)
    sym = SymMaps(wfn)
    # Time-reversal branch (sym_idx >= len(sym_matrices)):
    # q_full = (-I) @ (-1 + 1e-15, 0, 0) = (1 - 1e-15, 0, 0).
    # Truncating (q_inzone - q_full) = (0.0 - (1.0 - 1e-15)) = -0.9999999999999999
    # via .astype(np.int32) previously returned 0 instead of -1!
    wfn_boundary = SimpleNamespace(kpoints=np.array([[-1.0 + 1.0e-15, 0.0, 0.0]], dtype=np.float64))
    sym_krep = -np.eye(3, dtype=np.float64)
    g_trs = sym.get_umklapp_vector(
        wfn_boundary, nk=None, sym_idx=len(sym.sym_matrices), kbar_idx=0, sym_krep=sym_krep)
    np.testing.assert_array_equal(g_trs, np.array([-1, 0, 0], dtype=np.int32))
    # Also verify consistency when nk selects Gamma (0, 0, 0) on the unfolded grid.
    nk_gamma = int(np.argmin(np.linalg.norm(sym.unfolded_kpts, axis=1)))
    g_trs_nk = sym.get_umklapp_vector(
        wfn_boundary, nk=nk_gamma, sym_idx=len(sym.sym_matrices), kbar_idx=0, sym_krep=sym_krep)
    np.testing.assert_array_equal(g_trs_nk, np.array([-1, 0, 0], dtype=np.int32))


def test_spinor_rotations_clips_q0_overshoot_no_nan(monkeypatch):
    """get_spinor_rotations must clip 1-ULP |q0| > 1 overshoot without injecting NaN."""
    from symmetry_maps import SymMaps
    from symmetry_maps import maps as sym_maps_mod

    wfn = SimpleNamespace(nspinor=2)
    sym_mats_cart = np.asarray([np.eye(3, dtype=np.float64), -np.eye(3, dtype=np.float64)])
    orig_sqrt = sym_maps_mod.np.sqrt

    def _overshoot_sqrt(val):
        res = orig_sqrt(val)
        # Inject a 2-ULP overshoot on 1 + trace(R_cart) = 4 -> q0 = 1.0 + 2e-16
        if np.ndim(val) == 0 and np.isclose(float(val), 4.0, rtol=0.0, atol=1e-12):
            return 2.0 * (1.0 + 2.0e-16)
        return res

    monkeypatch.setattr(sym_maps_mod.np, "sqrt", _overshoot_sqrt)
    U = SymMaps.get_spinor_rotations(wfn, sym_mats_cart)
    assert U.shape == (2, 2, 2)
    assert np.isfinite(U).all()
    for isym in range(2):
        np.testing.assert_allclose(U[isym] @ U[isym].conj().T, np.eye(2), atol=1e-14)


def test_nosym_scrambled_kpoints_canonicalized_to_c_order():
    """Scrambled nosym (ntran == 1) WFNs must canonicalize to C-order k-points."""
    from symmetry_maps import SymMaps
    from symmetry_maps.maps import q_negation_index

    grid = np.asarray([3, 2, 4])
    n_tot = int(np.prod(grid))
    c_ints = np.indices(tuple(grid)).reshape(3, -1).T
    perm = np.random.default_rng(2026).permutation(n_tot)
    scrambled_ints = c_ints[perm]
    wfn = SimpleNamespace(
        kgrid=grid,
        shift=np.zeros(3),
        kpoints=scrambled_ints / grid,
        nkpts=n_tot,
        ntran=1,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3)),
        trs_holds=True,
        avec=np.eye(3),
        bvec=np.eye(3),
        nspinor=1,
    )
    sym = SymMaps(wfn)
    # Canonical unfolded grid is strictly C-order (ix*nky + iy)*nkz + iz.
    np.testing.assert_array_equal(sym.kvecs_asints, c_ints)
    np.testing.assert_allclose(sym.unfolded_kpts, c_ints / grid, atol=1e-14)
    # irr_idx_k maps canonical full-BZ index -> stored WFN row, inverse of kirr_fullids.
    np.testing.assert_allclose(wfn.kpoints[sym.irr_idx_k], sym.unfolded_kpts, atol=1e-14)
    np.testing.assert_array_equal(sym.irr_idx_k[sym.kirr_fullids], np.arange(n_tot))
    np.testing.assert_array_equal(sym.kirr_fullids[sym.irr_idx_k], np.arange(n_tot))
    # q -> -q and k + q maps remain exact on the canonical C-order grid.
    q_neg = q_negation_index(grid)
    for iq in range(n_tot):
        q_sum = sym.unfolded_kpts[iq] + sym.unfolded_kpts[q_neg[iq]]
        np.testing.assert_allclose(q_sum - np.rint(q_sum), 0.0, atol=1e-13)
    # kq_map columns follow stored wfn.kpoints order; kqfull_map columns follow canonical C-order.
    kq_red = sym.kq_map
    kq_full = sym.kqfull_map
    for iq in (0, 5, n_tot - 1):
        for ik in range(n_tot):
            diff_red = sym.unfolded_kpts[ik] - wfn.kpoints[iq] - sym.unfolded_kpts[kq_red[ik, iq]]
            np.testing.assert_allclose(diff_red - np.rint(diff_red), 0.0, atol=1e-13)
            diff_full = sym.unfolded_kpts[ik] - sym.unfolded_kpts[iq] - sym.unfolded_kpts[kq_full[ik, iq]]
            np.testing.assert_allclose(diff_full - np.rint(diff_full), 0.0, atol=1e-13)
    np.testing.assert_array_equal(kq_red, kq_full[:, sym.kirr_fullids])
