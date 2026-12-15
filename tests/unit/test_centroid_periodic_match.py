"""Closure of real-space centroid sets under the IBZ point operations."""

import numpy as np


def test_periodic_match_and_cache():
    from centroid.refine_objective import match_point_permutations

    # Periodic inversion exchanges neighbours on opposite faces. The
    # points near 0.25 share a search cell but have distinct partners.
    x = np.array([-2.e-8, 2.e-8, .25 + 1.e-8, .25 + 3.e-8, .75 - 1.e-8, .75 - 3.e-8])
    pts = np.column_stack((x, x * 0, x * 0))
    ops = np.array([np.eye(3), -np.eye(3)])
    shifts = np.zeros((2, 3))
    want = np.array([np.arange(6), [1, 0, 4, 5, 2, 3]])
    got, ok = match_point_permutations(pts, ops, shifts)
    assert ok
    np.testing.assert_array_equal(got, want)
    again, ok = match_point_permutations(pts, ops, shifts, cached_perm=got)
    assert ok and again is got
    for bad in (np.full_like(got, 6), np.zeros_like(got)):
        rebuilt, ok = match_point_permutations(pts, ops, shifts, cached_perm=bad)
        assert ok
        np.testing.assert_array_equal(rebuilt, want)


def test_periodic_match_radius_and_failures():
    from centroid.refine_objective import match_point_permutations

    p = np.zeros((1, 3))
    eye = np.eye(3)[None]
    cached = np.zeros((1, 1), dtype=int)
    tol = 2.0**-20
    for cache in (None, cached):
        # A translation wraps across the boundary into the last cell.
        _, ok = match_point_permutations(p, eye, [[tol / 2, 0, 0]], tol, cache)
        assert ok
        for shift in ([tol, 0, 0], [.75 * tol, .75 * tol, 0], [np.nan, 0, 0]):
            assert match_point_permutations(p, eye, [shift], tol, cache) == (None, False)
    for points in ([[0, 0, 0], [1, 0, 0]], [[np.inf, 0, 0]], [[0, 1]]):
        assert match_point_permutations(points, eye, p) == (None, False)
    duplicate = [[0, 0, 0], [1, 0, 0]]
    assert match_point_permutations(duplicate, eye, p, tol, np.array([[0, 1]])) == (None, False)
    for bad in (0, np.nan, np.inf, -1):
        assert match_point_permutations(p, eye, p, bad) == (None, False)
