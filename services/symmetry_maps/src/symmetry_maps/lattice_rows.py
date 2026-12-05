"""Exact space-group action on integer rows of a lattice of points.

A lattice ``(M1, M2, M3)`` is the set of points ``r = (n1/M1, n2/M2, n3/M3)``
in crystal coordinates; a *row* is the integer triple ``n`` with
``0 <= n_a < M_a``.  The wavefunction FFT box is the lattice
``lattice == fft_grid``; a centroid lattice finer than any box (for example
``483840^3``) is the same object with larger extents.  Everything here is
host NumPy in ``int64``: no device, no float rounding in an image, no
process state.

The action
----------
The forward Seitz action of the service, ``r' = Rinv[s] r + tau[s] (mod 1)``
(``recover_atomic_space_group`` returns ``Rinv`` and ``tau``; a WFN stores
``mtrx = inv(Rinv)`` and ``tnp = 2 pi tau``), reads on rows

    n'_a = ( sum_b A[s, a, b] n_b + t[s, a] )  mod M_a,
    A[s, a, b] = M_a Rinv[s, a, b] / M_b,      t[s, a] = M_a tau[s, a].

Operation ``s`` maps the lattice onto itself exactly when every ``A[s, a, b]``
and every ``t[s, a]`` is an integer.  :func:`lattice_integer_action` is the
one test of that in the service, for the FFT box
(:func:`symmetry_maps.fft_grid_pullback_perm`) and for a centroid lattice
alike.  On an invariant lattice every image is an integer row, so orbits
close and degeneracies are exact by construction.
"""
from __future__ import annotations

import itertools

import numpy as np

#: Largest distance of ``M_a tau_a`` from an integer, in lattice steps, for a
#: fractional translation to count as on the lattice.  Translations recovered
#: from atom positions typed to nine digits leave ``M tau`` 5e-4 of a step
#: from an integer on a 483840 lattice and are the same operation; a
#: translation that is off the lattice is at least ``1/12`` of a step away
#: for the crystallographic denominators.
LATTICE_TAU_STEP_TOL = 1.0e-2

#: Cell-count bound of a lattice: the flat cell key
#: ``n1 M2 M3 + n2 M3 + n3`` must stay an exact ``int64`` (a uniform lattice
#: of up to ``2^21 - 1`` points per axis).
LATTICE_CELLS_MAX = (1 << 63) - 1

#: Default extent of :func:`invariant_lattice`: ``2^9 3^3 5 7``, a multiple
#: of every FFT extent QE picks up to 96 and of the denominators 2, 3, 4, 6
#: of crystallographic translations; one step is about 1e-5 Angstrom.
FINE_LATTICE_EXTENT = 483840


def _cell_count(lat) -> int:
    """``M1 M2 M3`` as a Python int (no overflow)."""
    return int(lat[0]) * int(lat[1]) * int(lat[2])


def _checked_lattice(lattice) -> np.ndarray:
    """``lattice`` as ``(3,) int64``, refusing one a flat cell key cannot hold."""
    lat = np.asarray(lattice)
    if (lat.dtype.kind not in "iu" or lat.size != 3 or int(lat.min()) < 1
            or int(lat.max()) > (1 << 21) - 1
            or _cell_count(lat.reshape(3)) > LATTICE_CELLS_MAX):
        raise ValueError(
            f"GATE centroid_lattice_range: got: lattice {np.asarray(lattice).tolist()!r}; "
            "want: three integer extents 1 <= M_a <= 2097151 with M1*M2*M3 < 2^63; why: "
            "rows are looked up by the flat cell key n1*M2*M3 + n2*M3 + n3 and moved by "
            "products of extents, which must be exact int64; fix: a lattice of at most "
            "2097151 points per axis (the "
            f"default fine lattice has {FINE_LATTICE_EXTENT}).")
    return lat.reshape(3).astype(np.int64)


def _checked_rows(rows, lat: np.ndarray, who: str) -> np.ndarray:
    """``rows`` as ``(n, 3) int64``, refusing rows that are not cells of ``lat``."""
    arr = np.asarray(rows)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.dtype.kind not in "iu":
        raise ValueError(
            f"{who}: rows must be an integer (n, 3) table; got shape "
            f"{arr.shape}, dtype {arr.dtype}")
    arr = arr.astype(np.int64)
    bad = np.flatnonzero(np.any((arr < 0) | (arr >= lat[None, :]), axis=1))
    if bad.size:
        raise ValueError(
            f"GATE centroid_lattice_rows: got: row {int(bad[0])} = "
            f"{arr[bad[0]].tolist()} ({bad.size} such rows) in {who}; want: "
            f"0 <= n_a < M_a on the lattice {lat.tolist()}; why: a row outside "
            "the lattice is a row of another lattice read with the wrong "
            "extents; fix: pass the lattice the rows were written on (the "
            "centroid file's header, LoadedCentroids.lattice).")
    return arr


def flat_cell_key(rows: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Flat C-order cell key ``n1 M2 M3 + n2 M3 + n3`` of rows ``(..., 3)``.

    ``int64``; increasing in the lexicographic order of the row, so the
    smallest key of an orbit is its lexicographically smallest row.
    """
    return (rows[..., 0] * (lat[1] * lat[2]) + rows[..., 1] * lat[2]
            + rows[..., 2])


def rows_of_cells(cell_keys, row_keys, n_cells: int, *,
                  dense: bool | None = None) -> np.ndarray:
    """Row index of each queried cell, ``-1`` where no row sits on the cell.

    Parameters
    ----------
    cell_keys : int64, any shape
        Flat keys (:func:`flat_cell_key`) of the queried cells.
    row_keys : (n,) int64
        Flat keys of the rows.  Where two rows share a cell the larger row
        index answers.
    n_cells : int
        ``M1 M2 M3``.
    dense : bool, optional
        Force the cell table (True) or the sorted search (False).  Both give
        the same answer; the default takes the table when the lattice has at
        most eight cells per query (every cell of a 1e6 box under 4.8e6
        queries: 0.06 s against 1.9 s for the search) and the search
        otherwise (a ``483840^3`` lattice has 1e17 cells, 8 bytes each).

    Returns
    -------
    int64, shape of ``cell_keys``
    """
    cell_keys = np.asarray(cell_keys, dtype=np.int64)
    row_keys = np.asarray(row_keys, dtype=np.int64)
    if dense is None:
        dense = n_cells <= 8 * max(cell_keys.size, row_keys.size)
    if dense:
        table = -np.ones(int(n_cells), dtype=np.int64)
        table[row_keys] = np.arange(row_keys.size, dtype=np.int64)
        return table[cell_keys]
    if not row_keys.size:
        return -np.ones(cell_keys.shape, dtype=np.int64)
    order = np.argsort(row_keys, kind="stable")
    sorted_keys = row_keys[order]
    slot = np.clip(np.searchsorted(sorted_keys, cell_keys, side="right") - 1,
                   0, None)
    return np.where(sorted_keys[slot] == cell_keys, order[slot], -1)


def _action_parts(lat: np.ndarray, Rinv, tau):
    """``(A, t, rotation_ok, tau_residual)`` of the row action on ``lat``.

    ``A (n_sym, 3, 3) int64 = floor(M_a Rinv[s,a,b] / M_b)``,
    ``t (n_sym, 3) int64 = rint(M_a tau[s,a])``,
    ``rotation_ok (n_sym,) bool`` (the ratio is an integer: exact test),
    ``tau_residual (n_sym, 3) float64 = |M_a tau[s,a] - t[s,a]|`` in lattice
    steps.  The caller chooses the step tolerance.
    """
    rot = np.asarray(Rinv)
    rot_int = np.rint(rot).astype(np.int64)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or np.any(rot != rot_int):
        raise ValueError(
            "lattice action: Rinv must be integer (n_sym, 3, 3) rotations in "
            f"crystal coordinates; got shape {rot.shape}, dtype {rot.dtype}")
    shift = np.asarray(tau, dtype=np.float64)
    if shift.shape != (rot.shape[0], 3):
        raise ValueError(
            "lattice action: tau must be (n_sym, 3) fractional translations, "
            f"one row per rotation; got {shift.shape} for {rot.shape[0]} rotations")
    numerator = lat[None, :, None] * rot_int
    rotation_ok = ~np.any(numerator % lat[None, None, :], axis=(1, 2))
    steps = shift * lat[None, :]
    t = np.rint(steps).astype(np.int64)
    return numerator // lat[None, None, :], t, rotation_ok, np.abs(steps - t)


def lattice_integer_action(lattice, Rinv, tau, *,
                           tau_step_tol: float = LATTICE_TAU_STEP_TOL):
    """Integer row action of every operation, and whether it exists.

    The row action of ``r' = Rinv[s] r + tau[s] (mod 1)`` on the lattice
    ``(M1, M2, M3)`` is ``n' = (A[s] @ n + t[s]) mod M`` with
    ``A[s,a,b] = M_a Rinv[s,a,b] / M_b`` and ``t[s,a] = M_a tau[s,a]``.

    Parameters
    ----------
    lattice : (3,) int
        Extents ``M_a``; ``fft_grid`` for the FFT box.
    Rinv : (n_sym, 3, 3) int
        Forward real-space rotations in crystal coordinates.
    tau : (n_sym, 3) float
        Fractional translations (units of the lattice vectors).
    tau_step_tol : float
        Largest ``|M_a tau_a - integer|`` in lattice steps that still counts
        as on the lattice (:data:`LATTICE_TAU_STEP_TOL`).

    Returns
    -------
    A : (n_sym, 3, 3) int64
    t : (n_sym, 3) int64
    ok : (n_sym,) bool
        ``ok[s]`` is False when operation ``s`` does not map the lattice
        onto itself; ``A[s]``, ``t[s]`` are then meaningless.  This is the
        predicate for "the box / lattice is invariant under the group":
        ``ok.all()``.
    """
    A, t, rotation_ok, residual = _action_parts(
        _checked_lattice(lattice), Rinv, tau)
    return A, t, rotation_ok & np.all(residual <= tau_step_tol, axis=1)


def require_invariant_lattice(lattice, Rinv, tau, *,
                              tau_step_tol: float = LATTICE_TAU_STEP_TOL):
    """:func:`lattice_integer_action` for a lattice that must be invariant.

    Returns ``(A, t)``; refuses ``GATE centroid_lattice_invariance`` naming
    the first operation that does not map the lattice onto itself.
    """
    lat = _checked_lattice(lattice)
    A, t, ok = lattice_integer_action(lat, Rinv, tau, tau_step_tol=tau_step_tol)
    if not ok.all():
        s = int(np.flatnonzero(~ok)[0])
        raise ValueError(
            f"GATE centroid_lattice_invariance: got: lattice {lat.tolist()}, which "
            f"{int(np.sum(~ok))} of the {ok.size} spatial operations do not map onto "
            f"itself (first: operation {s}, Rinv = {np.asarray(Rinv)[s].tolist()}, "
            f"tau = {np.asarray(tau, dtype=np.float64)[s].tolist()}); want: "
            "M_a Rinv[a,b] / M_b and M_a tau_a integer for every operation; why: the "
            "image of a lattice point is otherwise not a lattice point, so a set of "
            "rows cannot be closed under the group; fix: a uniform lattice M x M x M "
            "with M a multiple of the translations' denominators "
            "(symmetry_maps.invariant_lattice).")
    return A, t


def invariant_lattice(tau, *, extent: int = FINE_LATTICE_EXTENT):
    """A uniform lattice ``M x M x M`` that every operation maps onto itself.

    A uniform lattice satisfies the rotation condition of
    :func:`lattice_integer_action` for every crystal (``A = Rinv``), so only
    the translations constrain it: ``M = k * extent`` for the smallest
    ``k <= 64`` with every ``M tau[s, a]`` an integer within
    :data:`LATTICE_TAU_STEP_TOL` steps.

    Parameters
    ----------
    tau : (n_sym, 3) float
        Fractional translations of the group.
    extent : int
        Base extent; the default :data:`FINE_LATTICE_EXTENT` is the fine
        lattice refined positions are stored on, an FFT extent gives a
        symmetric box of about the FFT box's size.

    Returns
    -------
    (M, M, M) : tuple of int
    """
    shift = np.asarray(tau, dtype=np.float64).reshape(-1, 3)
    for M in range(int(extent), 64 * int(extent) + 1, int(extent)):
        if M ** 3 > LATTICE_CELLS_MAX:
            break
        steps = shift * M
        if np.all(np.abs(steps - np.rint(steps)) <= LATTICE_TAU_STEP_TOL):
            return (M, M, M)
    raise ValueError(
        "GATE centroid_lattice_translations: got: fractional translations that no "
        f"multiple (up to 64, below 2^21 points) of {int(extent)} points per axis "
        "puts on a lattice; "
        "want: rational translations with small denominators; why: an operation "
        "whose translation is not a lattice step does not map the lattice onto "
        "itself; fix: shift the origin of the cell so the translations are "
        "rational, or select without symmetry (--no-symmetries).")


def fine_lattice(fft_grid, Rinv, tau, *, extent: int = FINE_LATTICE_EXTENT):
    """The lattice refined points are stored on: invariant under the group and containing the FFT box.

    Three forms, the first that exists:

    1. :func:`invariant_lattice` ``(tau, extent)`` when every FFT extent divides its ``M`` (every box of extents
       ``2^a 3^b 5 7`` up to 96 with the default extent); this is the lattice of every refined file written before
       2026-12-05, so those files come out the same;
    2. the uniform lattice ``j k L``, ``L`` = lcm of the three FFT extents, ``k`` the nearest integer to
       ``extent / L`` (at least 1) and ``j`` the multiple :func:`invariant_lattice` needs for the translations (an
       FFT extent of 250 next to 80 gives ``L = 2000``, ``M = 484000``);
    3. when no such ``M`` stays below ``2^21``: the scaled box ``(c n_1, c n_2, c n_3)`` with ``c = ceil(extent /
       max n_a)``; it is invariant exactly when the FFT box is, which the selection on the box already needs.

    Parameters
    ----------
    fft_grid : (3,) int
        Extents ``n_a`` of the FFT box the selection lives on.
    Rinv, tau : (n_sym, 3, 3) int, (n_sym, 3) float
        The group, ``r' = Rinv r + tau``.
    extent : int
        Target points per axis (one step of about 1e-5 Angstrom at the default).

    Returns
    -------
    (M1, M2, M3) : tuple of int, with every ``M_a`` a multiple of ``n_a``.

    Refuses ``GATE centroid_lattice_invariance`` (form 3 on a box the group does not map onto itself).
    """
    box = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    bound = (1 << 21) - 1

    def contains_box(lat):
        return all(int(m) % int(n) == 0 for m, n in zip(lat, box))

    try:
        lat = invariant_lattice(tau, extent=int(extent))
        if contains_box(lat) and max(lat) <= bound:
            return lat
    except ValueError:
        pass
    L = int(np.lcm.reduce(box))
    if L <= bound:
        k = max(1, int(round(int(extent) / L)))
        while k * L > bound and k > 1:
            k -= 1
        try:
            lat = invariant_lattice(tau, extent=k * L)
            if contains_box(lat) and max(lat) <= bound:
                return lat
        except ValueError:
            pass
    c = -(-int(extent) // int(box.max()))
    while c > 1 and c * int(box.max()) > bound:
        c -= 1
    lat = tuple(int(c * n) for n in box)
    require_invariant_lattice(lat, Rinv, tau)
    return lat


def _images(rows: np.ndarray, lat: np.ndarray, A: np.ndarray, t: np.ndarray):
    """``(n_sym, n, 3) int64`` images ``(A[s] @ rows[i] + t[s]) mod M``."""
    return (np.einsum("sab,ib->sia", A, rows) + t[:, None, :]) % lat


def unfold_orbits_on_lattice(rep_rows, lattice, Rinv, tau, *,
                             require_distinct: bool = False):
    """Every distinct image of every representative row: complete orbits.

    ``rows = { (A[s] @ n + t[s]) mod M : s, n in rep_rows }`` in exact
    integers, so the result is closed under the group bit for bit.

    Parameters
    ----------
    rep_rows : (n_rep, 3) int
        Representative rows on ``lattice``.
    lattice, Rinv, tau
        As :func:`lattice_integer_action`; the lattice must be invariant.
    require_distinct : bool
        Refuse ``GATE centroid_orbit_merge`` when two representatives lie
        in one orbit (a moved representative ran into another orbit).
        Otherwise that orbit is emitted once.

    Returns
    -------
    rows : (n, 3) int64
        In order of first occurrence over (operation, representative),
        operation-major.
    orbit_id : (n,) int32
        Dense label of each row's orbit, ordered by the orbit's
        lexicographically smallest row.
    """
    lat = _checked_lattice(lattice)
    A, t = require_invariant_lattice(lat, Rinv, tau)
    reps = _checked_rows(rep_rows, lat, "unfold_orbits_on_lattice")
    keys = flat_cell_key(_images(reps, lat, A, t), lat)        # (n_sym, n_rep)
    canonical = keys.min(axis=0)                               # (n_rep,)
    if require_distinct:
        uniq, first, count = np.unique(
            canonical, return_index=True, return_counts=True)
        if uniq.size < canonical.size:
            o = int(np.flatnonzero(count > 1)[0])
            pair = np.flatnonzero(canonical == uniq[o])[:2]
            raise ValueError(
                f"GATE centroid_orbit_merge: got: representatives {int(pair[0])} and "
                f"{int(pair[1])} (rows {reps[pair[0]].tolist()} and "
                f"{reps[pair[1]].tolist()} on {lat.tolist()}) in the same orbit; want: "
                "one representative per orbit; why: the unfolded set would have fewer "
                "points than the set the representatives came from; fix: reject the "
                "move that brought the two together, or pass require_distinct=False "
                "to emit the orbit once.")
    flat = keys.reshape(-1)
    _, first = np.unique(flat, return_index=True)
    keep = np.sort(first)
    rows = np.stack(np.unravel_index(flat[keep], tuple(int(v) for v in lat)),
                    axis=1).astype(np.int64)
    canonical_of = np.broadcast_to(canonical[None, :], keys.shape).reshape(-1)
    _, orbit_id = np.unique(canonical_of[keep], return_inverse=True)
    return rows, orbit_id.astype(np.int32)


def lattice_orbit_structure(rows, lattice, Rinv, tau):
    """Orbits, representatives and site symmetry of an orbit-closed row set.

    Parameters
    ----------
    rows : (n, 3) int
        Distinct rows on ``lattice``, closed under the group.
    lattice, Rinv, tau
        As :func:`lattice_integer_action`; the lattice must be invariant.

    Returns
    -------
    orbit_id : (n,) int32
        Dense label of each row's orbit, ordered by the orbit's
        lexicographically smallest row (as :func:`unfold_orbits_on_lattice`).
    rep_index : (n_orbit,) int64
        ``rows[rep_index[o]]`` is the representative of orbit ``o``: its
        lexicographically smallest row.
    stabilizer : (n_orbit, n_sym) bool
        Operations that fix the representative exactly (its site-symmetry
        group); ``stabilizer[o].sum() * size_o == n_sym``.
    free_projector : (n_orbit, 3, 3) float64
        ``P_o = mean_{s in stabilizer[o]} Rinv[s]``, crystal coordinates:
        the projector onto displacements that keep the site symmetry
        (``P_o d = d``).  Identity at a general position, zero at a point
        fixed in all three directions.  ``r_rep + P_o @ delta`` is the
        constrained move of a representative.

    Raises
    ------
    ValueError
        ``GATE centroid_orbit_closure`` when a row is repeated or an image
        of a row is not in the set.
    """
    lat = _checked_lattice(lattice)
    A, t = require_invariant_lattice(lat, Rinv, tau)
    pts = _checked_rows(rows, lat, "lattice_orbit_structure")
    keys = flat_cell_key(pts, lat)
    image_keys = flat_cell_key(_images(pts, lat, A, t), lat)   # (n_sym, n)
    image_row = rows_of_cells(image_keys, keys, _cell_count(lat))  # (n_sym, n)
    missing = image_row < 0
    order = np.argsort(keys, kind="stable")
    repeated = np.flatnonzero(keys[order][1:] == keys[order][:-1])
    if repeated.size or missing.any():
        if repeated.size:
            got = (f"rows {int(order[repeated[0]])} and "
                   f"{int(order[repeated[0] + 1])} are the same point "
                   f"{pts[order[repeated[0]]].tolist()}")
        else:
            s, i = (int(v) for v in np.argwhere(missing)[0])
            image = np.unravel_index(image_keys[s, i], tuple(int(v) for v in lat))
            got = (f"operation {s} maps row {i} = {pts[i].tolist()} to "
                   f"{[int(v) for v in image]}, which is not in the set "
                   f"({int(missing.sum())} of {missing.size} images missing)")
        raise ValueError(
            f"GATE centroid_orbit_closure: got: {got}, on the lattice {lat.tolist()}; "
            "want: distinct rows closed under every operation; why: orbits, "
            "representatives and site symmetry are defined for a closed set only; "
            "fix: unfold the representatives with "
            "symmetry_maps.unfold_orbits_on_lattice, with the group the set was "
            "selected under (recover_atomic_space_group for the selector's files).")
    canonical, orbit_id = np.unique(image_keys.min(axis=0), return_inverse=True)
    rep_index = rows_of_cells(canonical, keys, _cell_count(lat))
    stabilizer = (image_row[:, rep_index] == rep_index[None, :]).T
    free_projector = (np.einsum("os,sab->oab", stabilizer.astype(np.float64),
                                np.asarray(Rinv, dtype=np.float64))
                      / stabilizer.sum(axis=1)[:, None, None])
    return (orbit_id.astype(np.int32), rep_index.astype(np.int64), stabilizer,
            free_projector)


#: Rows searched around the rounded position for one the site symmetry fixes:
#: two steps per axis, nearest first.
_NEIGHBOURS = np.array(sorted(itertools.product(range(-2, 3), repeat=3),
                              key=lambda d: (d[0]**2 + d[1]**2 + d[2]**2, d)),
                       dtype=np.int64)


def snap_representatives_to_lattice(rep_frac, lattice, Rinv, tau, *,
                                    stabilizer=None) -> np.ndarray:
    """Fractional representative positions to rows that keep their site symmetry.

    Parameters
    ----------
    rep_frac : (n_rep, 3) float
        Positions in crystal coordinates (any periodic image).
    lattice, Rinv, tau
        As :func:`lattice_integer_action`; the lattice must be invariant.
    stabilizer : (n_rep, n_sym) bool, optional
        The site-symmetry group each row must have, as
        :func:`lattice_orbit_structure` returns it.  ``None``: every
        position is rounded to its nearest row.

    Returns
    -------
    rep_rows : (n_rep, 3) int64
        For each representative the row nearest to ``rep_frac`` (distance in
        lattice steps, within two steps per axis) that EXACTLY the flagged
        operations map to itself: ``(A[s] @ n + t[s]) mod M == n`` iff
        ``stabilizer[i, s]``.  Its orbit therefore has exactly
        ``n_sym / stabilizer[i].sum()`` points: a position that rounds onto
        a symmetry element it does not belong to (a general position onto a
        mirror plane) steps off it, one that left its element is refused.

    Raises
    ------
    ValueError
        ``GATE centroid_special_position`` when no such row is within reach:
        the position was moved off its symmetry element.
    """
    lat = _checked_lattice(lattice)
    A, t = require_invariant_lattice(lat, Rinv, tau)
    target = np.asarray(rep_frac, dtype=np.float64) * lat[None, :]
    if target.ndim != 2 or target.shape[1] != 3:
        raise ValueError(
            "snap_representatives_to_lattice: rep_frac must be (n_rep, 3); "
            f"got {np.asarray(rep_frac).shape}")
    base = np.rint(target).astype(np.int64)
    if stabilizer is None:
        return base % lat
    stab = np.asarray(stabilizer, dtype=bool)
    if stab.shape != (base.shape[0], A.shape[0]):
        raise ValueError(
            "snap_representatives_to_lattice: stabilizer must be (n_rep, n_sym) "
            f"= {(base.shape[0], A.shape[0])}; got {stab.shape}")
    out = base % lat
    fixed = np.all(_images(out, lat, A, t) == out[None], axis=2).T     # (n_rep, n_sym)
    for i in np.flatnonzero(np.any(fixed != stab, axis=1)):
        cand = base[i][None, :] + _NEIGHBOURS                           # (125, 3)
        fixed_by = np.all(_images(cand % lat, lat, A, t) == (cand % lat)[None],
                          axis=2)                                       # (n_sym, 125)
        exact = np.flatnonzero(np.all(fixed_by == stab[i][:, None], axis=0))
        if not exact.size:
            raise ValueError(
                f"GATE centroid_special_position: got: representative {int(i)} at "
                f"{np.asarray(rep_frac, dtype=np.float64)[i].tolist()}, with no row of "
                f"the lattice {lat.tolist()} within two steps whose site-symmetry "
                f"group is exactly its {int(stab[i].sum())} flagged operations; want: a "
                "position on the symmetry element of that group; why: off the "
                "element the orbit has more points than the orbit it replaces; fix: "
                "move the representative by free_projector @ delta "
                "(symmetry_maps.lattice_orbit_structure), or pass the stabilizer of "
                "the position it now has.")
        distance = np.sum((cand[exact] - target[i][None, :])**2, axis=1)
        out[i] = cand[exact[np.argmin(distance)]] % lat
    return out


def rows_on_lattice(rows, lattice, new_lattice) -> np.ndarray:
    """The same points as rows of another lattice: ``n'_a = n_a M'_a / M_a``.

    ``rows (n, 3)`` int on ``lattice``; returns ``(n, 3) int64`` on
    ``new_lattice``.  Exact; refuses ``GATE centroid_lattice_rescale`` when a
    point is not a point of the new lattice.
    """
    lat = _checked_lattice(lattice)
    new = _checked_lattice(new_lattice)
    pts = _checked_rows(rows, lat, "rows_on_lattice")
    numerator = pts * new[None, :]
    bad = np.flatnonzero(np.any(numerator % lat[None, :], axis=1))
    if bad.size:
        raise ValueError(
            f"GATE centroid_lattice_rescale: got: row {int(bad[0])} = "
            f"{pts[bad[0]].tolist()} of the lattice {lat.tolist()} ({bad.size} such "
            f"rows), which is not a point of {new.tolist()}; want: n_a M'_a / M_a "
            "integer; why: moving a point to the nearest row would break orbit "
            "closure; fix: a new lattice whose extents are multiples of the old "
            "ones.")
    return numerator // lat[None, :]
