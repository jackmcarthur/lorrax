"""Sparse-G → dense-FFT-box: the padded G-axis, and the gather onto it.

This module owns TWO things that must not drift apart:

1. **The padded representation.**  Both ψ (WFN.h5 ``wfns``) and ζ
   (``zeta_q.h5`` ``zeta_q_G`` + ``isdf_header/gvec_components``) carry a
   per-k / per-q G-list of *different* logical length ``ngk`` on a
   *fixed* axis of width ``ngkmax``.  Coefficients in the pad slots are
   zero; G-vectors in the pad slots hold the **pad sentinel**, the Miller
   index sitting in the FFT box's Nyquist-corner cell
   ``(nx//2, ny//2, nz//2)``, read off the ``fftfreq`` tables.
   :func:`fft_box_pad_sentinel` is the single definition of that value;
   :func:`pad_gvecs_to_sentinel` is the single routine that builds the
   table, and it REFUSES a G-list that would make the sentinel ambiguous
   (see below).

   ζ produces the table from a cutoff sphere
   (:func:`common.coulomb_sphere.compute_per_q_bare_coulomb_components`);
   ψ produces it from the ragged on-disk ``wfns/gvecs``
   (:meth:`wfn_loader.WfnLoader.gvecs`).  Both call the routines
   here, so the two on-disk layouts converge on ONE in-memory form.

   *Why a sentinel and not zero.*  Zero pad rows are the Miller index
   ``(0,0,0)`` — the physical Γ component, which every G-sphere contains.
   A consumer that forgets the ``ngk`` mask therefore does not crash, it
   silently adds ``ngkmax − ngk`` extra copies of ψ(Γ) (see
   ``gw.kin_ion_io.get_kin_ion_k``, inside H₀'s ~500 eV cancellation).
   The sentinel cell is one no physical G of a PADDED row occupies, so
   the same mistake becomes *detectable*: within any row that has pad,
   "this row is the sentinel" ⇔ "this row is pad".  That equivalence is
   what :func:`pad_gvecs_to_sentinel` enforces — it is a checked
   precondition, not an assumption, and the check is scoped per row
   because that is exactly the scope in which the equivalence is used
   (a row with ``ngk == ngkmax`` has no pad to be confused with, and
   MEASURED, that is precisely where a ζ sphere does reach the corner).
   MEASURED on the ψ side: across all five WFN fixtures under ``tests/``,
   for both ``k='ibz'`` and ``k='full_bz'``, ZERO physical G lands on the
   sentinel cell in ANY row, padded or not — max ``|G|`` per axis runs
   ``(8, 8, 27)`` against a corner at ``(15, 15, 60)``, and similar.

2. **The sphere index.**  For each k-point and each coefficient slot ``g``,
   the flat FFT-box cell that G occupies (``n_rtot + g`` on a pad slot).
   Box order is computed from it; there is no dense box-sized table.  Device-side gathers and FFTs belong to
   :mod:`common.wfn_transforms`; this module owns only their host-built index
   and padded-G representation.

Public API
----------
``fft_box_pad_sentinel``      — the pad Miller index + its flat-FFT slot.
``pad_mask``                  — ``(nk, ngkmax)`` bool, True on physical G.
``pad_gvecs_to_sentinel``     — build/validate the padded G table.
``refuse_padded_gvecs_without_mask``
                              — the consumer-side detector for a padded
                                list that lost its mask.
``build_sphere_box_index``    — the per-k sphere → flat box cell list.
``negate_box_cells``          — flat FFT-box cell index of ``-G`` for each cell.

Everything here is pure numpy: the pad sentinel, padded-table build and
inverse index are host-side facts about an FFT grid.  A host-side producer
(``coulomb_sphere``) therefore does not acquire an accelerator dependency by
asking what the pad row is.  (The ``common`` package's own ``__init__`` still
pulls jax, so ``import common.gvec_fft_box`` does too — this is about the
module's dependency, not the package's.)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


__all__ = [
    "fft_box_pad_sentinel",
    "pad_mask",
    "pad_gvecs_to_sentinel",
    "build_sphere_box_index",
    "negate_box_cells",
    "has_nyquist_cells",
    "gvec_inversion_partner",
]


# ===========================================================================
#  The padded representation
# ===========================================================================

def fft_box_pad_sentinel(
    fft_grid: tuple[int, int, int],
) -> tuple[np.ndarray, int]:
    """The pad slot for ``fft_grid``: its Miller index and its flat slot.

    Returns ``(components, flat_index)``:

    ``components`` : ``(3,)`` int32
        Miller index of the FFT box's Nyquist corner, taken from the
        ``fftfreq`` tables — i.e. ``(-nx/2, -ny/2, -nz/2)`` for even
        extents and ``((nx-1)/2, …)`` for odd ones.  Reading it off
        ``fftfreq`` (rather than writing ``-nx//2``) is what makes a
        consumer that recomputes ``G`` from ``flat_index`` land on the
        same triple, for even AND odd extents.
    ``flat_index`` : int
        ``(nx//2)·ny·nz + (ny//2)·nz + (nz//2)`` — the C-order flat
        position of that cell in an ``(nx, ny, nz)`` fftfreq-ordered box.
        Always in bounds, which is why a gather at a pad slot is safe
        even before the coefficients are zeroed.

    This is the ONE definition.  ``isdf_header``'s documented
    ``(-nx/2, -ny/2, -nz/2)``, ``coulomb_sphere``'s ``sphere_idx_padded``
    fill, ``WfnLoader.gvecs``'s pad rows and ``kin_ion_io``'s
    unmasked-pad refusal all resolve through here.
    """
    nx, ny, nz = (int(v) for v in fft_grid)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"fft_box_pad_sentinel: bad fft_grid {fft_grid!r}")
    components = np.array(
        [int(np.rint(np.fft.fftfreq(nx)[nx // 2] * nx)),
         int(np.rint(np.fft.fftfreq(ny)[ny // 2] * ny)),
         int(np.rint(np.fft.fftfreq(nz)[nz // 2] * nz))],
        dtype=np.int32)
    flat = (nx // 2) * ny * nz + (ny // 2) * nz + (nz // 2)
    return components, int(flat)


def pad_mask(ngk_valid, ngkmax: int) -> np.ndarray:
    """``(nk, ngkmax)`` bool — True on the physical G of each row.

    The one expression for "which slots are real"; every consumer that
    needs a 1/0 weight builds it from this (``psp.dft_operators``'s
    ``PaddedGVectors.mask`` is ``pad_mask(...).astype(float64)``).
    """
    ngk = np.asarray(ngk_valid, dtype=np.int64).reshape(-1)
    return np.arange(int(ngkmax), dtype=np.int64)[None, :] < ngk[:, None]


def _refuse_sentinel_collision(
    gvecs_padded: np.ndarray,
    ngk_valid: np.ndarray,
    fft_grid: tuple[int, int, int],
    *,
    where: str,
) -> None:
    """Refuse if a PHYSICAL G shares the pad sentinel's FFT-box cell.

    The padded representation says "sentinel row ⇔ pad slot".  That
    biconditional has one failure mode: a G-sphere large enough to reach
    the box's Nyquist corner.  Then the sentinel is also a real G, and
    every consumer that identifies pad by the row value (``isdf_header``'s
    documented pad marker, ``kin_ion_io``'s refusal, any future
    pad-then-scatter-everything g_index build) either drops a physical
    coefficient or double-counts it.  Refuse instead of trusting.

    Tested on the FFT-box CELL, not on Miller-triple equality: cell
    equality is the weaker premise (``+nx/2`` and ``-nx/2`` are different
    Miller indices but the same cell), so passing this check also licenses
    the cheaper pad-then-scatter build, whose pad rows WOULD win the
    sentinel cell on a ``g``-max scatter.

    Scoped PER ROW, and this is load-bearing rather than lenient: the
    biconditional is a statement about one row's own slots, so it can
    only be violated by a row that has BOTH a pad slot AND a physical G
    at the corner.  A row with ``ngk == ngkmax`` has no pad slot, so its
    corner G is unambiguous.  That case is not hypothetical — it is the
    normal shape of a ζ sphere set: the corner is the hardest G to admit,
    so the q whose sphere contains it is (weakly) the LARGEST sphere,
    i.e. the one that defines ``ngkmax`` and is therefore unpadded.
    MEASURED on the ``(6,6,8)`` / cutoff 8.0 ζ fixture in
    ``tests/test_compute_all_V_q_g_flat.py``: ngk = [280, 282, 282, 288],
    and the only q admitting the corner is the ngk=288 row.  A global
    check would refuse that file for an ambiguity it does not have.
    """
    ngk = np.asarray(ngk_valid, dtype=np.int64).reshape(-1)
    ngkmax = int(gvecs_padded.shape[1])
    padded_rows = ngk < ngkmax
    if not bool(padded_rows.any()):
        return                       # nothing is padded — nothing to confuse
    grid = [int(v) for v in fft_grid]
    g = np.asarray(gvecs_padded, dtype=np.int32)
    # Cell equality axis by axis rather than via a flat index: the whole
    # test is separable, and this keeps the temporaries at one
    # ``(nk, ngkmax)`` int32 at a time instead of a full int64
    # ``(nk, ngkmax, 3)`` (35 MB vs 210 MB at a 144-k / 20000-G deck).
    hit = pad_mask(ngk, ngkmax) & padded_rows[:, None]
    for ax in range(3):
        hit &= (g[..., ax] % np.int32(grid[ax])) == np.int32(grid[ax] // 2)
        if not bool(hit.any()):
            return
    k_bad = np.unique(np.nonzero(hit)[0])
    comps, _ = fft_box_pad_sentinel(fft_grid)
    raise ValueError(
        f"{where}: {int(hit.sum())} PHYSICAL G-vector(s) in PADDED rows k="
        f"{k_bad[:8].tolist()}{'…' if k_bad.size > 8 else ''} wrap to the "
        f"pad sentinel's FFT-box cell "
        f"{tuple(int(v) // 2 for v in fft_grid)} (Miller "
        f"{tuple(int(v) for v in comps)}) on grid "
        f"{tuple(int(v) for v in fft_grid)}.  The ngkmax-padded G layout "
        f"marks pad slots with exactly that cell, so 'this row is the "
        f"sentinel' would no longer mean 'this row is pad' and every "
        f"consumer that reads the pad marker (isdf_header/gvec_components, "
        f"gw.kin_ion_io's unmasked-pad refusal) becomes unsound.  This "
        f"means the G-sphere reaches the FFT box's Nyquist corner: either "
        f"the cutoff that built it is too large for this FFT grid, or the "
        f"FFT grid is too small for the cutoff.  Enlarge the grid.")


def pad_gvecs_to_sentinel(
    gvecs_per_k,
    fft_grid: tuple[int, int, int],
    *,
    ngkmax: int | None = None,
    ngk_valid=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the shared ``(nk, ngkmax, 3)`` sentinel-padded G table.

    THE single producer of the padded representation.  ζ calls it from
    ``common.coulomb_sphere`` on per-q cutoff spheres; ψ calls it from
    ``wfn_loader.WfnLoader.gvecs`` on the ragged on-disk
    ``wfns/gvecs``.  Both get the same in-memory object, so everything
    downstream (``build_sphere_box_index``, ``pad_mask``,
    ``psp.dft_operators.padded_gvectors``) is written once.

    Parameters
    ----------
    gvecs_per_k
        Either a length-``nk`` sequence of ragged ``(ngk[k], 3)`` int
        arrays, or an already-rectangular ``(nk, ngkmax, 3)`` int array
        whose rows ``[k, ngk_valid[k]:]`` are pad of ANY value (they are
        overwritten).  ``ngk_valid`` is required for the rectangular
        form — a rectangular table does not carry its own extents, and
        guessing them from the pad value is exactly the circularity this
        module exists to remove.
    fft_grid
        ``(nx, ny, nz)``.
    ngkmax
        Width of the padded axis.  Defaults to ``max_k ngk[k]``; pass the
        file's own ``ngkmax`` when it may exceed that (BGW's header
        ``ngkmax`` is a max over the FILE's k, which for a subset request
        is larger than the subset's max).
    ngk_valid
        ``(nk,)`` logical extents.  Derived from the ragged shapes when
        ``gvecs_per_k`` is a sequence.

    Returns
    -------
    ``(gvecs_padded (nk, ngkmax, 3) int32, ngk_valid (nk,) int32)``

    Raises
    ------
    ValueError
        If some ``ngk[k] > ngkmax``, or if a physical G collides with the
        pad sentinel (see :func:`_refuse_sentinel_collision`).
    """
    sentinel, _ = fft_box_pad_sentinel(fft_grid)

    rect = (isinstance(gvecs_per_k, np.ndarray) and gvecs_per_k.ndim == 3)
    if rect:
        if ngk_valid is None:
            raise ValueError(
                "pad_gvecs_to_sentinel: a rectangular (nk, ngkmax, 3) "
                "gvecs table carries no logical extents; pass "
                "ngk_valid=... (e.g. WfnLoader.ngk_valid(k=...)).  "
                "Inferring the extents from the pad value would make the "
                "pad marker define itself.")
        src = np.asarray(gvecs_per_k, dtype=np.int32)
        ngk = np.asarray(ngk_valid, dtype=np.int32).reshape(-1)
        nk = int(src.shape[0])
        width = int(ngkmax) if ngkmax is not None else int(src.shape[1])
    else:
        rows = [np.asarray(g, dtype=np.int32).reshape(-1, 3)
                for g in gvecs_per_k]
        nk = len(rows)
        ngk = (np.asarray(ngk_valid, dtype=np.int32).reshape(-1)
               if ngk_valid is not None
               else np.asarray([r.shape[0] for r in rows], dtype=np.int32))
        width = int(ngkmax) if ngkmax is not None else (
            int(ngk.max()) if nk else 0)

    if nk != int(ngk.shape[0]):
        raise ValueError(
            f"pad_gvecs_to_sentinel: {nk} k-rows but ngk_valid has "
            f"{int(ngk.shape[0])} entries")
    if nk and int(ngk.max()) > width:
        bad = int(np.argmax(ngk))
        raise ValueError(
            f"pad_gvecs_to_sentinel: k={bad} has ngk={int(ngk[bad])} > "
            f"ngkmax={width}")

    out = np.empty((nk, width, 3), dtype=np.int32)
    out[...] = sentinel[None, None, :]
    if rect:
        keep = pad_mask(ngk, min(width, int(src.shape[1])))
        out[:, :keep.shape[1]][keep] = src[:, :keep.shape[1]][keep]
    else:
        for j, r in enumerate(rows):
            out[j, :int(ngk[j])] = r[:int(ngk[j])]

    _refuse_sentinel_collision(out, ngk, fft_grid,
                               where="pad_gvecs_to_sentinel")
    return out, ngk.astype(np.int32, copy=False)


# ===========================================================================
#  The gather index
# ===========================================================================

def box_cells_to_miller(cells, fft_grid, *, xp=np):
    """Inverse of :func:`build_sphere_box_index` on live slots.

    ``cells`` ``(...)`` int: flat C-order FFT-box cells of sphere slots, a
    value ``>= n_rtot`` on a pad slot.  Returns ``(miller (..., 3) int32,
    live (...) bool)``: the signed Miller index ``G`` of every live slot
    (``(0, 0, 0)`` on a pad slot) in the ``fftfreq`` convention, a box
    component ``c`` in ``[0, n)`` meaning ``c - n`` when ``2c >= n``.  A
    wavefunction sphere never reaches the Nyquist component, so this is the
    ``G`` the file stored.  ``xp`` is ``numpy`` (host tables) or
    ``jax.numpy`` (inside a kernel, on the replicated sphere index).
    """
    nx, ny, nz = (int(v) for v in fft_grid)
    live = cells < nx * ny * nz
    c = xp.where(live, cells, 0)
    comp = xp.stack([c // (ny * nz), (c // nz) % ny, c % nz], axis=-1)
    box = xp.asarray((nx, ny, nz), dtype=comp.dtype)
    return xp.where(2 * comp >= box, comp - box, comp).astype(xp.int32), live


def negate_box_cells(
    cells: np.ndarray,
    fft_grid: tuple[int, int, int],
) -> np.ndarray:
    """Flat C-order FFT-box index of ``-G mod fft_grid`` for each flat cell in ``cells``.

    Preserves the shape of ``cells``, returns ``int32``, and handles empty arrays cleanly.
    """
    nx, ny, nz = (int(v) for v in fft_grid)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"negate_box_cells: bad fft_grid {fft_grid!r}")
    c = np.asarray(cells, dtype=np.int64)
    if c.size == 0:
        return np.empty(c.shape, dtype=np.int32)
    cx = c // (ny * nz)
    rem = c % (ny * nz)
    cy = rem // nz
    cz = rem % nz
    return ((((-cx) % nx) * ny + ((-cy) % ny)) * nz + ((-cz) % nz)).astype(np.int32)


def _checked_fft_grid(grid, who: str) -> tuple[int, int, int]:
    arr = np.asarray(grid)
    if arr.dtype.kind not in "iu" or arr.size != 3:
        raise ValueError(f"{who}: bad fft_grid {grid!r}")
    nx, ny, nz = (int(v) for v in arr.reshape(3))
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"{who}: bad fft_grid {grid!r}")
    return nx, ny, nz


def has_nyquist_cells(g_int, grid) -> bool:
    """True iff any live G-vector or FFT-box cell lies on an even-axis Nyquist plane.

    Accepts either integer Miller triples ``(..., 3)`` (checking
    ``2 * (g_a % N_a) == N_a``) or 1D flat C-order FFT-box cell indices
    ``(n_G,)`` (ignoring out-of-box pad cells ``< 0`` or ``>= nx * ny * nz``).
    """
    nx, ny, nz = _checked_fft_grid(grid, "has_nyquist_cells")
    if (nx % 2 != 0) and (ny % 2 != 0) and (nz % 2 != 0):
        return False
    arr = np.asarray(g_int)
    if arr.size == 0:
        return False
    if arr.ndim == 1:
        n_r = nx * ny * nz
        c = arr.astype(np.int64, copy=False)
        c = c[(c >= 0) & (c < n_r)]
        if c.size == 0:
            return False
        cx = c // (ny * nz)
        rem = c % (ny * nz)
        cy = rem // nz
        cz = rem % nz
        return bool(
            (nx % 2 == 0 and np.any(cx == nx // 2))
            or (ny % 2 == 0 and np.any(cy == ny // 2))
            or (nz % 2 == 0 and np.any(cz == nz // 2))
        )
    if arr.shape[-1] != 3:
        raise ValueError(
            f"has_nyquist_cells: expected 1D flat cells or (..., 3) Miller triples; "
            f"got shape {arr.shape}."
        )
    g = arr.astype(np.int64, copy=False).reshape(-1, 3)
    return bool(
        (nx % 2 == 0 and np.any((g[:, 0] % nx) == nx // 2))
        or (ny % 2 == 0 and np.any((g[:, 1] % ny) == ny // 2))
        or (nz % 2 == 0 and np.any((g[:, 2] % nz) == nz // 2))
    )


def gvec_inversion_partner(
    g_int,
    grid,
    *,
    require_complete: bool = False,
    shift=None,
) -> np.ndarray:
    """Return ``int32`` index array pairing each G-vector with ``-G`` (or ``-G - shift``).

    Accepts either:

    * ``(n_G, 3)`` integer Miller triples: ``partner[i]`` satisfies exact Miller
      equality ``g_int[partner[i]] == -g_int[i]`` (or ``-g_int[i] - shift`` when
      ``shift`` is given), or ``-1`` if unpaired.
    * ``(n_G,)`` 1D flat C-order FFT-box cell indices: ``partner[i]`` pairs each
      in-box cell ``0 <= c < nx * ny * nz`` with ``-c mod grid`` (or
      ``(-c - shift) mod grid``), or ``-1`` if out of bounds or unpaired.

    Parameters
    ----------
    g_int : ``(n_G, 3)`` or ``(n_G,)`` integer array_like
        Miller triples or flat FFT-box cell indices.
    grid : ``(3,)`` int
        FFT box extents ``(nx, ny, nz)``.
    require_complete : bool, default False
        If True, raise ``ValueError`` if any entry has no partner.
    shift : ``(3,)`` int, optional
        Optional integer shift ``s`` for ``G -> -G - s`` pairing (e.g. ``2q`` at
        time-reversal-invariant ``q = -q``).

    Returns
    -------
    partner : ``(n_G,)`` ``int32``
        Index of the inversion partner for each slot, or ``-1`` when unpaired
        (and ``require_complete=False``).
    """
    nx, ny, nz = _checked_fft_grid(grid, "gvec_inversion_partner")
    arr = np.asarray(g_int)
    if arr.dtype.kind not in "iu":
        raise ValueError(
            f"gvec_inversion_partner: g_int must be an integer array; got dtype {arr.dtype}."
        )
    if shift is None:
        sh = np.zeros(3, dtype=np.int64)
    else:
        sh_arr = np.asarray(shift)
        if sh_arr.dtype.kind not in "iu" or sh_arr.size != 3:
            raise ValueError(
                f"gvec_inversion_partner: shift must be three integers; got {shift!r}."
            )
        sh = sh_arr.reshape(3).astype(np.int64)

    if arr.ndim == 1:
        n_g = int(arr.shape[0])
        if n_g == 0:
            return np.empty(0, dtype=np.int32)
        n_r = nx * ny * nz
        c = arr.astype(np.int64, copy=False)
        valid = (c >= 0) & (c < n_r)
        partner = np.full(n_g, -1, dtype=np.int32)
        live_idx = np.flatnonzero(valid)
        if live_idx.size > 0:
            c_live = c[live_idx]
            if shift is None:
                neg_c = negate_box_cells(c_live, (nx, ny, nz)).astype(np.int64)
            else:
                cx = c_live // (ny * nz)
                rem = c_live % (ny * nz)
                cy = rem // nz
                cz = rem % nz
                neg_c = (
                    (((-cx - sh[0]) % nx) * ny + ((-cy - sh[1]) % ny)) * nz
                    + ((-cz - sh[2]) % nz)
                )
            order = np.argsort(c_live)
            c_sorted = c_live[order]
            pos = np.searchsorted(c_sorted, neg_c)
            pos_c = np.minimum(pos, c_sorted.size - 1)
            matched = (pos < c_sorted.size) & (c_sorted[pos_c] == neg_c)
            partner[live_idx[matched]] = live_idx[order[pos_c[matched]]].astype(np.int32)
    elif arr.ndim == 2 and arr.shape[1] == 3:
        n_g = int(arr.shape[0])
        if n_g == 0:
            return np.empty(0, dtype=np.int32)
        g = arr.astype(np.int64, copy=False)
        neg_g = -g - sh[None, :]
        span = max(int(np.max(np.abs(g))), int(np.max(np.abs(neg_g)))) + 1
        base = 2 * span + 1
        if base <= 2_000_000:
            key = ((g[:, 0] + span) * base + (g[:, 1] + span)) * base + (g[:, 2] + span)
            back = ((neg_g[:, 0] + span) * base + (neg_g[:, 1] + span)) * base + (neg_g[:, 2] + span)
            order = np.argsort(key)
            key_s = key[order]
            pos = np.searchsorted(key_s, back)
            pos_c = np.minimum(pos, n_g - 1)
            matched = (pos < n_g) & (key_s[pos_c] == back)
            partner = np.where(matched, order[pos_c], -1).astype(np.int32)
        else:
            lookup = {
                (int(row[0]), int(row[1]), int(row[2])): idx
                for idx, row in enumerate(g)
            }
            partner = np.array(
                [lookup.get((int(row[0]), int(row[1]), int(row[2])), -1) for row in neg_g],
                dtype=np.int32,
            )
    else:
        raise ValueError(
            f"gvec_inversion_partner: g_int must have shape (n_G, 3) or (n_G,); "
            f"got {arr.shape}."
        )

    if require_complete:
        missing = np.flatnonzero(partner < 0)
        if missing.size > 0:
            first = int(missing[0])
            raise ValueError(
                f"gvec_inversion_partner: {int(missing.size)}/{partner.size} G-vector(s) "
                f"lack an inversion partner on grid {(nx, ny, nz)} "
                f"(first unpaired index {first}: {arr[first].tolist()})."
            )
    return np.ascontiguousarray(partner, dtype=np.int32)


def refuse_residue_overflow(fft_grid, lattice, who: str) -> None:
    """Refuse a lattice whose residues ``G_a r_a`` leave int32.

    ``|G_a| <= n_a // 2`` on the FFT box ``n`` and ``r_a < M_a``, so the
    products of :func:`lattice_phase_tile` are exact when
    ``(n_a // 2) M_a < 2³¹`` on every axis.
    """
    worst = max((int(n) // 2) * int(m) for n, m in zip(fft_grid, lattice))
    if worst >= 2**31:
        raise ValueError(
            f"GATE centroid_lattice_int32: got: {who} with the centroid "
            f"lattice {tuple(int(m) for m in lattice)} on the FFT box "
            f"{tuple(int(n) for n in fft_grid)} (largest residue product "
            f"{worst}); want: (n_a // 2) * M_a < 2**31 on every axis; why: "
            "the phase residues G_a r_a are formed in int32 and would wrap; "
            "fix: place the centroids on a coarser invariant lattice.")


def refuse_nyquist_slots(cells, fft_grid, who: str) -> None:
    """Refuse a live sphere slot on the Nyquist plane of an even box axis.

    :func:`box_cells_to_miller` reads a slot at ``c_a = n_a / 2`` as
    ``G_a = -n_a / 2``; the two Miller indices give the same phase at box
    cells only.  A caller that evaluates the sphere at points off the box
    calls this first.  ``cells`` as in :func:`box_cells_to_miller` (numpy).
    """
    box = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    flat = np.asarray(cells, dtype=np.int64)
    flat = flat[flat < int(np.prod(box))]
    comp = np.stack([flat // (box[1] * box[2]), (flat // box[2]) % box[1],
                     flat % box[2]], axis=-1)
    if np.any(2 * comp == box[None, :]):
        raise ValueError(
            f"GATE centroid_lattice_nyquist: got: a live plane-wave slot at "
            f"G_a = n_a/2 of the FFT box {tuple(box.tolist())} ({who}); want: "
            f"every |G_a| < n_a/2; why: such a slot has two Miller indices "
            f"(+-n_a/2) that agree only at box cells, and the centroid rows lie "
            f"off the box; fix: a larger FFT box, or a centroid file of FFT-box "
            f"points.")


def build_sphere_box_index(
    gvecs_per_k: Sequence[np.ndarray] | np.ndarray,
    fft_grid: tuple[int, int, int],
    ngkmax: int,
    *,
    ngk_valid=None,
) -> np.ndarray:
    """Precompute ``sphere_index[k, g]``: the flat FFT-box cell of each G.

    THE one ψ(G)↔box table (loader tables 2026-09-23).  For each k and each
    sphere slot ``g < ngk[k]`` the entry is the C-order flat cell
    ``((Gx % nx)·ny + Gy % ny)·nz + Gz % nz``.  Pad slots ``g ≥ ngk[k]``
    hold the DISTINCT out-of-box value ``n_rtot + g``, so a scatter with
    ``mode='drop'`` ignores them while every index stays unique, and a
    gather with ``mode='fill'`` returns zero there.  Box order is computed
    from this list (scatter into the box, gather out of it); no
    ``(nk, nx, ny, nz)`` table exists.  Cost ``nk·ngkmax·4`` bytes — the
    sphere's share of the box (VI3 12×12: 83 MB against the retired
    dense table's 0.80 GB).

    Parameters
    ----------
    gvecs_per_k : ``(nk, ngkmax, 3)`` int array (preferred) …
        …the shared padded representation, straight from
        :func:`pad_gvecs_to_sentinel` / ``WfnLoader.gvecs``.  ``ngk_valid``
        is then REQUIRED.  A length-``nk`` sequence of ragged
        ``(ngk[k], 3)`` arrays is also accepted (extents come from the
        shapes).
    fft_grid : (nx, ny, nz)
    ngkmax : int
        Width of the returned table (the ψ(G) axis it indexes).
    ngk_valid : ``(nk,)`` int, keyword-only
        Logical extent per k.  Required for the rectangular form.

    Returns
    -------
    sphere_index : ``(nk, ngkmax)`` int32

    Notes
    -----
    The pad mask is applied here, not at the consumer: a pad row carries the
    FFT-box pad sentinel G, whose cell a physical G never occupies
    (:func:`pad_gvecs_to_sentinel` refuses a table where one does), but the
    out-of-box value makes the slot inert without relying on that.
    """
    nx, ny, nz = (int(v) for v in fft_grid)
    n_rtot = nx * ny * nz
    grid = np.asarray((nx, ny, nz), dtype=np.int64)

    if isinstance(gvecs_per_k, np.ndarray) and gvecs_per_k.ndim == 3:
        gvecs = np.asarray(gvecs_per_k, dtype=np.int64)
        if ngk_valid is None:
            raise ValueError(
                "build_sphere_box_index: a rectangular (nk, ngkmax, 3) "
                "gvecs table needs ngk_valid=... — its pad rows carry the "
                "FFT-box pad sentinel, not a physical G.")
        ngk = np.asarray(ngk_valid, dtype=np.int64).reshape(-1)
    else:
        rows = [np.asarray(g, dtype=np.int64).reshape(-1, 3)
                for g in gvecs_per_k]
        ngk = np.asarray([r.shape[0] for r in rows], dtype=np.int64)
        width = int(ngk.max()) if len(rows) else 0
        gvecs = np.zeros((len(rows), width, 3), dtype=np.int64)
        for k, r in enumerate(rows):
            gvecs[k, :r.shape[0]] = r

    nk, width = int(gvecs.shape[0]), int(gvecs.shape[1])
    if nk != int(ngk.shape[0]):
        raise ValueError(
            f"build_sphere_box_index: {nk} k-rows but ngk_valid has "
            f"{int(ngk.shape[0])} entries")
    if nk and int(ngk.max()) > int(ngkmax):
        bad = int(np.argmax(ngk))
        raise ValueError(
            f"k={bad}: ngk={int(ngk[bad])} > ngkmax={int(ngkmax)}")
    if n_rtot + int(ngkmax) >= 2**31:
        raise ValueError(
            f"build_sphere_box_index: n_rtot + ngkmax = {n_rtot + int(ngkmax)} "
            "overflows the int32 table")

    out = np.broadcast_to(
        n_rtot + np.arange(int(ngkmax), dtype=np.int64)[None, :],
        (nk, int(ngkmax))).copy()
    if nk == 0 or width == 0:
        return out.astype(np.int32)
    w = min(width, int(ngkmax))
    wrapped = gvecs[:, :w] % grid[None, None, :]
    flat = (wrapped[..., 0] * ny + wrapped[..., 1]) * nz + wrapped[..., 2]
    valid = pad_mask(ngk, w)
    out[:, :w] = np.where(valid, flat, out[:, :w])
    return out.astype(np.int32)
