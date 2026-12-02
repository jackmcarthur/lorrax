"""Orbits of ISDF candidate points on a centroid lattice that is not the FFT box (PROTOTYPE).

On the FFT box the selector snaps Lloyd's representatives to box cells, unfolds them and refills the pool with
free box orbits (``kmeans_cli._snap_and_unfold``).  That needs every operation to map the box onto itself and
couples the candidate positions to the box.  Here the candidates live on a centroid lattice ``(M1, M2, M3)``
(``common.centroid_lattice``) chosen for the crystal:

* the lattice is tested by the integer condition ``M_a Rinv[a,b] / M_b`` and ``M_a tau_a`` integer for every
  operation (any uniform ``M x M x M`` passes the first for every crystal);
* a representative within ``tol`` of a symmetry element is moved onto it (mean of its near images, iterated:
  the orthogonal projection onto the fixed set of its site-symmetry group), so its images coincide exactly
  instead of nearly;
* the projected point is put on the lattice; if rounding left it off the element, the nearest lattice point
  that every site-symmetry operation fixes exactly (integer test) replaces it;
* every image is then generated in integer arithmetic: the set is closed bit for bit.

No FFT-box quantity is read.
"""
from __future__ import annotations

import itertools

import numpy as np

from common.log import get_logger

log = get_logger(__name__)


def lattice_action(lattice, Rinv, tau):
    """Integer action of every operation on lattice rows: ``idx' = idx @ A[s].T + t[s]  (mod M)``.

    Returns ``(A (n_sym, 3, 3) int64, t (n_sym, 3) int64, ok (n_sym,) bool)``; ``ok[s]`` is False when
    operation ``s`` does not map the lattice onto itself (non-integer ``M_a Rinv[a,b] / M_b`` or ``M_a tau_a``).

    The rotation ratio is an exact integer test.  The translation is tested in lattice steps with
    ``TAU_STEP_TOL`` (1e-2 of a step, the tolerance ``symmetry_maps`` applies to centroid rows): atom
    positions typed to nine digits give ``M tau`` a residue of 1e-4 steps on a 5e5 lattice, which is the
    same operation, while an irrational translation is uniformly far from every lattice point.
    """
    lat = np.asarray(lattice, dtype=np.float64)
    a = lat[None, :, None] * np.asarray(Rinv, dtype=np.float64) / lat[None, None, :]
    t = lat[None, :] * np.asarray(tau, dtype=np.float64)
    ok = (np.all(np.abs(a - np.rint(a)) < 1e-9, axis=(1, 2))
          & np.all(np.abs(t - np.rint(t)) < TAU_STEP_TOL, axis=1))
    return np.rint(a).astype(np.int64), np.rint(t).astype(np.int64), ok


def fft_grid_invariant(fft_grid, Rinv, tau) -> bool:
    """Whether every operation maps the FFT box onto itself (the integer test, not a rounded bijection)."""
    return bool(np.all(lattice_action(fft_grid, Rinv, tau)[2]))


#: Largest residue of ``M tau`` (in lattice steps) for a translation to count as on the lattice.
TAU_STEP_TOL = 1.0e-2


def _min_image(d, metric, offsets):
    """Minimum-image displacement (fractional) and its length, through the selector's own routine
    (:func:`centroid.kmeans_isdf._min_image_delta`); ``offsets`` is its static offset tuple."""
    from .kmeans_isdf import _min_image_delta
    disp = np.asarray(_min_image_delta(np.asarray(d, dtype=np.float64), metric, offsets))
    return disp, np.sqrt(np.einsum("...i,ij,...j->...", disp, metric, disp))


def _project(rep, Rinv, tau, metric, offsets, tol):
    """Move ``rep`` onto the symmetry element within ``tol``; returns (point, site-symmetry mask)."""
    p = np.array(rep, dtype=np.float64)
    for _ in range(16):
        img = p @ np.transpose(Rinv, (0, 2, 1)) + tau
        disp, dist = _min_image(img - p[None, :], metric, offsets)
        shift = disp[dist < tol].mean(axis=0)
        p = p + shift
        if float(np.sqrt(shift @ metric @ shift)) < 1e-13:
            break
    img = p @ np.transpose(Rinv, (0, 2, 1)) + tau
    _, dist = _min_image(img - p[None, :], metric, offsets)
    return p, dist < 1e-9


def unfold_on_lattice(reps_frac, lattice, Rinv, tau, avec, tol):
    """Lloyd representatives -> candidate rows on the centroid lattice, in complete exact orbits.

    ``avec`` rows are the lattice vectors and ``tol`` the merge distance, in the same length unit.
    Returns ``(rows (n, 3) int64, orbit_id (n,) int32, info)``.
    """
    from .kmeans_isdf import build_min_image_offsets, static_offsets
    lat = np.asarray(lattice, dtype=np.int64)
    Rinv = np.asarray(Rinv, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    act, shift, ok = lattice_action(lat, Rinv, tau)
    if not np.all(ok):
        s = int(np.flatnonzero(~ok)[0])
        raise ValueError(
            f"GATE centroid_lattice_invariance: got: centroid lattice {lat.tolist()}, which "
            f"{int(np.sum(~ok))} of the {len(ok)} spatial operations do not map onto itself (first: operation "
            f"{s}, Rinv = {np.rint(Rinv[s]).astype(int).tolist()}, tau = {tau[s].tolist()}); want: "
            "M_a Rinv[a,b] / M_b and M_a tau_a integer for every operation; why: the image of a lattice "
            "point is otherwise not a lattice point, so the set cannot be closed in integers; fix: a "
            "uniform lattice M x M x M with M a multiple of the denominators of the fractional "
            "translations (--centroid-lattice auto).")
    metric = np.asarray(avec, dtype=np.float64) @ np.asarray(avec, dtype=np.float64).T
    offsets = static_offsets(build_min_image_offsets(metric))
    neighbours = np.array(list(itertools.product(range(-2, 3), repeat=3)), dtype=np.int64)
    seen: set = set()
    rows, oid = [], []
    n_special = n_repaired = n_dropped = n_duplicate = 0
    for rep in np.asarray(reps_frac, dtype=np.float64):
        p, stab = _project(rep, Rinv, tau, metric, offsets, tol)
        idx = np.rint(p * lat).astype(np.int64) % lat
        fixed = lambda x: bool(np.all((x @ np.transpose(act[stab], (0, 2, 1)) + shift[stab]) % lat == x % lat))
        if int(stab.sum()) > 1:
            n_special += 1
            if not fixed(idx):
                cand = (idx[None, :] + neighbours) % lat
                good = [c for c in cand if fixed(c)]
                if not good:
                    n_dropped += 1
                    continue
                d = (np.asarray(good, dtype=np.float64) / lat) - p[None, :]
                _, dist = _min_image(d, metric, offsets)
                idx = np.asarray(good[int(np.argmin(dist))], dtype=np.int64)
                n_repaired += 1
        img = (idx @ np.transpose(act, (0, 2, 1)) + shift) % lat          # (n_sym, 3), exact
        orbit = np.unique(img, axis=0)
        key = tuple(int(v) for v in orbit[0])                              # lexicographic minimum
        if key in seen:
            n_duplicate += 1
            continue
        seen.add(key)
        rows.append(orbit)
        oid.append(np.full(len(orbit), len(oid), dtype=np.int32))
    if not rows:
        raise ValueError("unfold_on_lattice: no candidate orbit survived")
    info = dict(n_orbits=len(rows), n_special=n_special, n_repaired=n_repaired, n_dropped=n_dropped,
                n_duplicate=n_duplicate)
    return np.concatenate(rows), np.concatenate(oid), info


def auto_lattice(tau, extent: int = 483840):
    """A uniform lattice ``M x M x M`` every operation maps onto itself: the default extent
    (2^9 3^3 5 7, about 1e-6 of a lattice vector) times whatever the fractional translations still need."""
    tau = np.asarray(tau, dtype=np.float64)
    m = int(extent)
    for mult in range(1, 65):
        t = m * mult * tau
        if np.all(np.abs(t - np.rint(t)) < TAU_STEP_TOL):
            return (m * mult,) * 3
    raise ValueError(
        "GATE centroid_lattice_translations: got: fractional translations that no multiple up to 64 of "
        f"{m} puts on a lattice; want: rational translations; why: an operation whose translation is not "
        "a lattice vector does not map the centroid lattice onto itself; fix: pass --no-symmetries, or "
        "shift the origin so the translations are rational.")
