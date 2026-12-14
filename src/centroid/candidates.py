"""Candidate-pool plumbing of the centroid prune: WFN faces, k batches, emission, refusals.

The prune itself is :mod:`centroid.sketch_select` (orbit-blocked QRCP on a
Khatri-Rao sketch of the q=0 pair Gram; ``docs/theory/centroid-selection.md``).
This module owns what it needs around that selection:

- :func:`load_candidate_faces`: one k batch's WFN faces at the candidate
  points through the shared sampler, in the sketch's flattened-mesh layout
  (``common.wfn_transforms.load_centroids_band_chunked(faces='cand')``);
- :func:`candidate_k_schedule`: the fixed-tile full-BZ k batches and weights;
- :func:`emit_complete_groups`: point pivots back to whole orbits;
- :func:`refuse_unless_select_certified`: the host-side refusal of an
  uncertifiable selection, shared with ``gw.downfold``'s pivoted-Cholesky
  basis selection;
- :func:`check_pair_space_window`: the band-window guard.

Shapes:

    psi_l, psi_r   (nk, nb, ns, M_pad) complex  P(None, None, None, ('y','x'))
    piv            (n,)                int32    point pivots, whole orbits
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from jax.sharding import Mesh
from typing import TYPE_CHECKING, NamedTuple

from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

# ``WfnLoader`` and ``SymMaps`` are annotations only (SMALL_ISSUES row 38):
# importing them at module scope would make every consumer of the refusal
# depend on h5py.
if TYPE_CHECKING:                                                   # pragma: no cover
    from wfn_loader import WfnLoader
    from symmetry_maps import SymMaps
from common import timing
from common.gpu_utils import minimum_process_budget_gb
from common.log import get_logger

log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# The select's INFO, read on the host
# ═══════════════════════════════════════════════════════════════════════

def refuse_unless_select_certified(
    piv,
    rank: int,
    psd_info,
    *,
    n_keep: int,
    M: int,
    M_pad: int | None = None,
    orbit_id=None,
    d0max: float,
    tol_rel: float | None = None,
) -> None:
    """Raise unless the select delivered a set it is safe to write.

    A jitted kernel cannot raise, so it REPORTS and this REFUSES — the same
    division of labour LAPACK's ``pstrf`` makes with its ``INFO`` code, and
    the reason assessment R7 says to borrow ``distrib_la``'s refusal
    discipline rather than its dispatch.  Each condition below used to be a
    silent wrong answer that passed every downstream shape check; the
    measured before-behaviour is in the block comment above
    :func:`common.pivoted_cholesky.pivoted_cholesky_select`.  It serves both
    selectors that pivot on a residual diagonal: the centroid sketch
    (:mod:`centroid.sketch_select`, PSD by construction) and ``gw.downfold``'s
    pivoted Cholesky.

    **WHAT REFUSES AND WHAT REPORTS (2026-08-22).**  Three things are
    structurally unsafe and refuse: a non-PSD Gram (1), a pool that ran out
    of candidates (2), and a pivot outside the candidate range (3).  A pool
    that is merely numerically FLAT (2b) does not refuse: the delivered set
    is well defined, the arithmetic is safe (the ``pivot_val`` clamp removed
    the Inf/NaN blow-up that made 2026-08-07's refusal necessary), and rank
    is measured ANTI-correlated with BerkeleyGW agreement on the deck where
    it matters — the refusal blocked the most accurate configuration on
    record while passing one 20-56x worse.  It reports, loudly, with the
    downstream cost named.  ``docs/architecture/rank_truncation_policy.md`` §7
    owns this.

    It is a free function, and public, for one reason: every one of these
    refusals needs a constructible-FALSE twin, and building one through
    :func:`centroid.sketch_select.prune_candidates_by_sketch` would mean
    standing up a WFN and a symmetry table to test an arithmetic contract.  The tests
    hand it real kernel output.

    Parameters
    ----------
    piv, rank, psd_info
        Straight off the kernel — the pivot list, its hard-contract rank
        and the ``(d_min_raw, at_row, at_step)`` triple.  A bare float is
        also accepted for ``psd_info``, in which case the refusal cannot
        name the pivot.
    n_keep
        What was asked for.  Orbits in orbit mode, points otherwise.
    M, M_pad
        Logical candidate count and the zero-padded extent the sharded
        select actually ran on.  ``M_pad=None`` means "unpadded".
    orbit_id
        ``(M,)`` int or ``None``.  Read only to count available orbits and
        to name the unit in the message.
    d0max
        ``max(diag G)`` — the scale the noise floor is relative to.
    tol_rel
        The stopping tolerance the kernel ran with; ``None`` means
        ``sqrt(eps)``.  Must match, or the floor quoted in the refusal
        would not be the one the kernel stopped on.
    """
    piv_np = np.asarray(piv)
    M_pad = int(M if M_pad is None else M_pad)
    tol = (float(np.sqrt(np.finfo(np.float64).eps)) if tol_rel is None
           else float(tol_rel))
    floor = tol * float(d0max)
    rank_i = int(rank)
    if isinstance(psd_info, (tuple, list)):
        d_min = float(psd_info[0])
        at_row, at_step = int(psd_info[1]), int(psd_info[2])
    else:
        d_min, at_row, at_step = float(psd_info), -1, -1

    # (1) NOT POSITIVE SEMIDEFINITE.  The Schur update keeps a clamp for the
    # recurrence's own safety, but the detector now reads the value BEFORE
    # it, so the clamp no longer destroys the signal.  ``pstrf`` reports
    # this as INFO = the order of the leading minor that failed; the
    # equivalent here is the STEP it failed on and the candidate ROW that
    # carried it, and both are named rather than left to be re-derived.
    if not np.isfinite(d_min) or not np.isfinite(float(d0max)):
        raise RuntimeError(
            f"pivoted-Cholesky REFUSES: non-finite Schur diagonal or Gram scale "
            f"(d_min={d_min!r}, d0max={d0max!r})."
        )
    if d_min < -floor:
        where = (f"candidate row {at_row} at step "
                 f"{'the initial diagonal' if at_step < 0 else at_step}"
                 if at_row >= 0 else "an unrecorded row")
        raise RuntimeError(
            f"pivoted-Cholesky REFUSES: the Gram is not positive "
            f"semidefinite.  The residual Schur diagonal reached "
            f"{d_min:.6e} on {where} — past the noise floor -{floor:.6e} "
            f"(= -{tol:.3e}·max diag G = -{tol:.3e}·{float(d0max):.6e}), "
            f"i.e. by {abs(d_min) / max(floor, 1e-300):.3g}x the floor.  A "
            f"PSD matrix cannot do that in any arithmetic.  Until "
            f"2026-08-07 a ``jnp.maximum(..., 0.0)`` on the update absorbed "
            f"exactly this signal and the kernel reported a clean rank with "
            f"every pivot distinct, L entirely finite and min(d_final) "
            f"exactly 0.0 — measured on a Gram indefinite by one part in a "
            f"thousand.  The q=0 Gram is a sum of outer products and should "
            f"be PSD by construction, so this says the ASSEMBLY is wrong (a "
            f"conjugation, a k-weight, a band window), not that the "
            f"selection needs loosening.")

    # (2) THE POOL RAN OUT.  ``piv == -1`` now means exactly one thing — no
    # active candidate remained — and that is structural: there is no set of
    # the requested size in existence, so nothing can be delivered.
    unit = "orbits" if orbit_id is not None else "points"
    n_avail = (int(np.unique(np.asarray(orbit_id)).size)
               if orbit_id is not None else int(M))
    n_sel = int((piv_np >= 0).sum())
    if n_sel < int(n_keep):
        raise RuntimeError(
            f"pivoted-Cholesky REFUSES: asked for {int(n_keep)} {unit}, "
            f"delivered {n_sel}.\n"
            f"  cause : the select ran out of ACTIVE candidates — there was "
            f"nothing left to pick.  The pool holds {n_avail} {unit}; raise "
            f"--oversample for a richer one, or lower N.  (If that count "
            f"looks sufficient, a -1 sentinel survived the kernel's own "
            f"contract, which is a defect in the kernel, not in the deck.)\n"
            f"  effect: piv[{n_sel}:] is the -1 sentinel, so there is no set "
            f"of {int(n_keep)} {unit} to return.\n"
            f"Before 2026-08-07 this ran to k_keep regardless.  Past the "
            f"numerical rank the divisor clamped to sqrt(eps) and the "
            f"factor blew up geometrically to Inf and then NaN (MEASURED: "
            f"first non-finite column twelve iterations past a true rank of "
            f"10), after which argmax over NaN handed back the first "
            f"unpicked indices IN ARRAY ORDER — real candidate indices, so "
            f"the pad guard did not fire and nothing downstream noticed.  "
            f"In orbit mode the same exhaustion stayed finite and returned "
            f"index 0 repeated once per missing orbit.")

    # (2b) THE POOL IS NUMERICALLY FLAT — a different fact, and NOT an error.
    #
    # WHY THIS STOPPED BEING A REFUSAL (2026-08-22).  Rebuilding the shipped
    # Si 960-point anchor set's own documented recipe died here with "asked
    # for 960 points, certified 799", and that set scores sigTOT MAE
    # 0.644 meV — the best BerkeleyGW agreement on record for the deck —
    # while the orbit-mode arm the SAME gate passes at 960 is 20-56x worse.
    # So the refusal blocked the most accurate configuration measured and
    # waved through a much worse one, purely because orbit mode counts the
    # rank in ORBITS.  Retained rank is not basis quality, in either
    # direction (TASTE rule 12; ladder_rung1_notes R19.1).
    #
    # AND IT IS NOW SAFE TO DELIVER, which it was not on 2026-08-07.  The
    # refusal landed together with the ``pivot_val`` clamp, and it is the
    # CLAMP that removed the Inf/NaN blow-up quoted above: past the rank
    # ``take`` is false, ``newcol`` is exactly zero and ``d`` is unchanged,
    # so no divisor can run away.  The selection continues by the same
    # deterministic rule (largest frozen residual, ties to the lowest index)
    # and ``rank`` still counts only certified directions.
    #
    # docs/architecture/rank_truncation_policy.md §7 owns this ruling.
    if rank_i < int(n_keep):
        note = (
            f"pivoted-Cholesky: asked for {int(n_keep)} {unit}, DELIVERED "
            f"{n_sel}, but only {rank_i} of them add an independent "
            f"direction.\n"
            f"  what   : {n_avail} {unit} were available and the residual "
            f"Schur diagonal fell to the noise floor {floor:.3e} after "
            f"{rank_i} of them — the pool is numerically RANK-DEFICIENT, "
            f"not short.  The remaining {int(n_keep) - rank_i} were picked "
            f"by the same deterministic rule (largest frozen residual, ties "
            f"to the lowest index) and are QUADRATURE points, not certified "
            f"directions.\n"
            f"  effect : the zeta back-solve will truncate about "
            f"{int(n_keep) - rank_i} modes per q.  That is expected of an "
            f"over-complete interpolation set and is NOT by itself a defect "
            f"— on the Si anchor deck the 960-point set with ~160 dependent "
            f"points scores sigTOT MAE 0.644 meV, the best on record, while "
            f"the rank-clean orbit-mode arm at the same N is 20-56x worse.\n"
            f"  NOT the fix on this deck: widening the prune window "
            f"(a wider left leg in --fit-window) changes sigTOT by "
            f"<2x here and never recovers the orbit-mode loss.  If you want "
            f"a rank-clean set, LOWER N to {rank_i}.")
        for line in note.splitlines():
            log.info("  [select certificate] " + line)

    # (3) PAD ROWS AND SENTINELS.  HARD GUARD, not a comment: an
    # out-of-range index would silently index past the candidate list (or
    # wrap from the end) and the centroid set would be quietly wrong — the
    # rc=0-with-garbage class.  UNCONDITIONAL since 2026-08-07; it used to
    # run only under ``if n_pad``, which is exactly the branch that cannot
    # see a -1 sentinel on an unpadded problem.
    bad = piv_np[(piv_np >= int(M)) | (piv_np < 0)]
    if bad.size:
        raise RuntimeError(
            f"pivoted-Cholesky REFUSES: {bad.size} pivot(s) {bad[:8]} lie "
            f"outside the candidate range [0,{int(M)}) (M_pad={M_pad}).  "
            f"Either the active mask that makes pad rows unpickable did not "
            f"hold, or a stopping sentinel survived the rank contract "
            f"above.  Refusing to emit a centroid set built from either.")


# ═══════════════════════════════════════════════════════════════════════
# Emission and guards
# ═══════════════════════════════════════════════════════════════════════

def emit_complete_groups(cand_idx, dense_group_id, piv):
    """Map point pivots back to an exactly complete-group coordinate set.

    Returns ``(keep_idx, in_kept, order, piv_used)``: the kept candidate
    rows, their mask, the admitted groups in admission order and the
    non-sentinel pivots.  Refuses a partial group.
    """
    cand_idx = np.asarray(cand_idx)
    dense_group_id = np.asarray(dense_group_id, dtype=np.int32)
    piv_used = np.asarray(piv, dtype=np.int32)
    piv_used = piv_used[piv_used >= 0]
    picked_groups = dense_group_id[piv_used]
    order = picked_groups[np.sort(np.unique(
        picked_groups, return_index=True)[1])]
    in_kept = np.isin(dense_group_id, order)
    sizes = np.bincount(dense_group_id)
    pivot_counts = np.bincount(picked_groups, minlength=sizes.size)
    if not np.array_equal(pivot_counts[order], sizes[order]):
        raise RuntimeError(
            "the orbit-blocked select returned a partial group; "
            "the point-budget admission contract is broken")
    keep_idx = cand_idx[in_kept]
    if int(keep_idx.shape[0]) != int(piv_used.size):
        raise RuntimeError(
            "group-block pivot/emission count mismatch: "
            f"pivoted {piv_used.size} point rows but emitted "
            f"{keep_idx.shape[0]}")
    return keep_idx, in_kept, order, piv_used


def unpicked_over_floor(d_final, d0max, tol_rel) -> float:
    """Largest never-picked residual over the select's floor tol·max d0."""
    d_final = np.asarray(d_final)
    if not np.all(np.isfinite(d_final)) or not np.isfinite(float(d0max)):
        raise RuntimeError(
            f"pivoted-Cholesky REFUSES: non-finite unpicked residual or Gram scale "
            f"(d0max={d0max!r})."
        )
    tol = (float(np.sqrt(np.finfo(d_final.dtype).eps)) if tol_rel is None
           else float(tol_rel))
    return float(np.max(d_final, initial=0.0)) / (tol * float(d0max))


def check_pair_space_window(wfn: "WfnLoader", max_band: int) -> None:
    """Refuse a band window past half the plane-wave basis.

    For centroid pruning to be meaningful, the pair-product space must be
    significantly smaller than the full plane-wave basis; once we include
    > 50 % of the available PW degrees of freedom, the candidate-vs-grid
    distinction blurs and the user should be pruning the real-space grid
    directly.
    """
    ngk_max = int(np.max(wfn.ngk)) if hasattr(wfn, 'ngk') else None
    nspinor = int(wfn.nspinor)
    if ngk_max is not None:
        npw_basis = ngk_max * nspinor  # size of the plane-wave basis per k
        if max_band > 0.5 * npw_basis:
            raise ValueError(
                f"Requested band window touches band {max_band}, which "
                f"exceeds 50 % of the plane-wave basis size "
                f"({0.5 * npw_basis:.0f} = 0.5 · ngk_max · nspinor = "
                f"0.5 · {ngk_max} · {nspinor}). Centroid pruning is "
                f"ill-posed in this regime — prune on the full real-space "
                f"grid directly instead."
            )


# ═══════════════════════════════════════════════════════════════════════
# Candidate faces and k batches
# ═══════════════════════════════════════════════════════════════════════

def left_band_slice(left, right):
    """``(lo, hi)`` of a left window inside the right one, else None.

    The default feature pair (occupied + Σ conduction on the left, every
    band on the right) is nested.  Its left face is then the rows
    ``[lo, hi)`` of the right face: one load serves both windows.
    """
    l0, l1 = int(left[0]), int(left[1])
    r0, r1 = int(right[0]), int(right[1])
    if l0 < r0 or l1 > r1:
        return None
    return l0 - r0, l1 - r0


def candidate_band_carrier(width: int, mesh_xy: Mesh, band_chunk_size: int) -> int:
    """Band rows the shared sampler's accumulator holds for one window.

    The accumulator rounds a window of ``width`` bands up to whole transfer
    tiles of ``min(width, band_chunk_size)`` bands padded to the mesh size.
    """
    from runtime.padding import padded_axis
    tile = padded_axis(min(width, max(1, int(band_chunk_size))), int(mesh_xy.size),
                       name="candidate WFN band tile").carrier
    return padded_axis(width, tile, name="candidate WFN band accumulator").carrier


def candidate_k_schedule(wfn, sym, k_weights, per_k: float):
    """The fixed-tile full-BZ k batches of the candidate sketch.

    Parameters
    ----------
    wfn, sym
        The open loader and its ``SymMaps``.
    k_weights : (nk_tot,) float or None
        Normalized nonnegative full-BZ weights; ``None`` is uniform.
    per_k : float
        Per-rank bytes of one k row of the batch's WFN faces.

    Returns
    -------
    ``(rows, weights, nk, nk_full, k_batch, n_chunks)``: the positive-weight
    full-BZ rows in batch order and their weights, their count, the full-BZ
    count, the rows per batch (the most whose faces fit
    :data:`runtime.tiles.TILE_BYTES`) and the batch count.  Several batches
    hold whole symmetry stars, so the loader reads each raw parent once per
    band tile; one batch keeps the canonical full-BZ order.
    """
    from runtime.tiles import tile_units
    nk_full = int(sym.nk_tot)
    weights = (np.full(nk_full, 1.0/nk_full) if k_weights is None
               else np.asarray(k_weights, dtype=np.float64))
    if (weights.shape != (nk_full,) or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, rtol=1e-12, atol=1e-14)):
        raise ValueError("the candidate sketch needs normalized nonnegative full-BZ k weights")
    selected_rows = np.flatnonzero(weights > 0)
    weights = weights[selected_rows]
    nk = int(selected_rows.size)
    k_limit = tile_units(per_k, nk)
    n_chunks = -(-nk // k_limit)
    k_batch = -(-nk // n_chunks)
    if n_chunks > 1:
        # Whole stars per batch: the loader reads a raw parent once per band
        # tile of the batch that holds its children.
        w_full = np.zeros(nk_full, dtype=np.float64)
        w_full[selected_rows] = weights
        selected_rows = np.concatenate([
            children for _, children in wfn.full_k_parent_groups(selected_rows)
        ]).astype(np.int64)
        weights = w_full[selected_rows]
    return selected_rows, weights, nk, nk_full, k_batch, n_chunks


class StarWedgeSketchPlan(NamedTuple):
    """Star-wedge schedule and candidate permutation tables for ``q=0`` sketching.

    When the candidate pool is orbit-closed under the spatial symmetry rows
    used by ``sym.sym_idx_k``, the full-BZ ``q=0`` pair Gram is identically

        G_{q=0}[a, a'] = sum_{p in star_wedge} sum_{k in star(p)}
                             w_k C_{s(k)}[ G_p[alpha_{s0(k)}(a), alpha_{s0(k)}(a')] ],

    for both the charge channel (``ns=1, 2, 4``) and the stacked transverse
    current channel (``ns=4``, since ``R_cart`` is orthogonal and ``(-1)^2 = 1``
    under TRS).  Only the ``n_parents`` star-wedge parent faces are loaded,
    3D-IFFT'd, and GEMM-sketched; every star member is accumulated from its
    parent's sketch via ``sym_perm`` and optional antiunitary conjugation.
    """
    parent_full_rows: np.ndarray     # (n_parents,) int64: identity full-BZ row of each active parent
    parent_wfn_rows: np.ndarray      # (n_parents,) int32: canonical raw WFN parent IDs (PRNG stream)
    sym_perm: np.ndarray             # (n_sym_used, M) int32: compact spatial candidate source maps
    is_identity_perm: bool           # True when every used spatial op acts as identity (e.g. TRS-only)
    star_len: np.ndarray             # (n_parents,) int32: active star size per parent
    star_perm_slot: np.ndarray       # (n_parents, max_star) int32: index into ``sym_perm``
    star_is_trs: np.ndarray          # (n_parents, max_star) bool: antiunitary conjugation flag
    star_sqrt_w: np.ndarray          # (n_parents, max_star) float64: sqrt(w_k), 0 on padded slots
    star_k_ids: np.ndarray           # (n_parents, max_star) int32: full-BZ k row (canonical PRNG key)
    star_k_pos: np.ndarray           # (n_parents, max_star) int32: index in positive-weight full-BZ order
    n_parents: int
    nk: int
    nk_full: int
    k_batch: int
    n_chunks: int


def candidate_star_wedge_plan(
    wfn,
    sym,
    cand_idx,
    k_weights,
    per_k: float,
) -> StarWedgeSketchPlan | None:
    """Build a star-wedge ``q=0`` sketch plan when symmetry reduction is exact.

    Returns ``None`` (signalling exact full-BZ fallback) whenever ``sym`` is
    absent, carries a trivial full-BZ view, yields no reduction
    (``n_parents >= nk``), lacks an identity full-BZ representative per parent,
    or ``cand_idx`` is not exactly orbit-closed under the active spatial ops.
    """
    if sym is None or getattr(sym, "parent_k_domain", None) == "full_bz":
        return None
    from runtime.tiles import tile_units
    from symmetry_maps import (
        centroid_source_map_and_wrap,
        star_tables_of,
        star_wedge_rows,
    )

    nk_full = int(sym.nk_tot)
    weights = (np.full(nk_full, 1.0 / nk_full) if k_weights is None
               else np.asarray(k_weights, dtype=np.float64))
    if (weights.shape != (nk_full,) or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, rtol=1e-12, atol=1e-14)):
        raise ValueError("the candidate sketch needs normalized nonnegative full-BZ k weights")

    selected_rows = np.flatnonzero(weights > 0)
    nk = int(selected_rows.size)
    if nk <= 1:
        return None
    pos_of_full = np.full(nk_full, -1, dtype=np.int32)
    pos_of_full[selected_rows] = np.arange(nk, dtype=np.int32)

    wfn_rows, irr_idx_wedge = star_wedge_rows(sym)
    irr_idx_k, sym_idx_k, n_sym_spatial = star_tables_of(sym)
    if n_sym_spatial < 1:
        return None

    # Active stars: those with at least one positive-weight member.
    active_wfn_rows: list[int] = []
    active_members: list[np.ndarray] = []
    for slot, raw_p in enumerate(wfn_rows):
        members = selected_rows[irr_idx_wedge[selected_rows] == slot]
        if members.size > 0:
            active_wfn_rows.append(int(raw_p))
            active_members.append(members)

    n_parents = len(active_wfn_rows)
    if n_parents == 0 or n_parents >= nk:
        return None

    sym_mats = np.asarray(sym.sym_matrices[:n_sym_spatial], dtype=np.int64)
    translations = np.asarray(sym.translations[:n_sym_spatial], dtype=np.float64)
    tau_frac = translations / (2.0 * np.pi)
    eye3 = np.eye(3, dtype=np.int64)
    id_candidates = [
        s for s in range(n_sym_spatial)
        if np.array_equal(sym_mats[s], eye3) and np.all(np.abs(tau_frac[s]) <= 1e-12)
    ]
    if not id_candidates:
        return None
    id_op = int(id_candidates[0])

    # Exact identity full-BZ row for each active parent so load_candidate_faces
    # reads and 3D-IFFTs each raw parent directly with zero unfolding overhead.
    kirr_fullids = getattr(sym, "kirr_fullids", None)
    parent_full_rows = np.empty(n_parents, dtype=np.int64)
    for i, p in enumerate(active_wfn_rows):
        k_rep = -1
        if kirr_fullids is not None and 0 <= p < len(kirr_fullids):
            cand_k = int(kirr_fullids[p])
            if (0 <= cand_k < nk_full
                    and int(irr_idx_k[cand_k]) == p
                    and int(sym_idx_k[cand_k]) == id_op):
                k_rep = cand_k
        if k_rep < 0:
            hits = np.flatnonzero((irr_idx_k == p) & (sym_idx_k == id_op))
            if hits.size == 0:
                return None
            k_rep = int(hits[0])
        parent_full_rows[i] = k_rep

    cand_np = np.asarray(cand_idx, dtype=np.int64)
    if cand_np.ndim != 2 or cand_np.shape[1] != 3 or cand_np.shape[0] == 0:
        return None
    M = int(cand_np.shape[0])
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    grid_arr = np.asarray(fft_grid, dtype=np.int64)
    if (np.any(cand_np < 0) or np.any(cand_np >= grid_arr[None, :])):
        return None

    used_sym_all = np.unique(sym_idx_k[selected_rows])
    used_spatial = np.unique(used_sym_all % n_sym_spatial)

    if used_spatial.size == 1 and int(used_spatial[0]) == id_op:
        sym_perm_compact = np.arange(M, dtype=np.int32)[None, :]
        spatial_to_slot = {id_op: 0}
        is_identity_perm = True
    else:
        # Require distinct candidate cells, grid-commensurate translations, and
        # exact orbit closure under every active spatial operation.
        flat_keys = (cand_np[:, 0] * grid_arr[1] + cand_np[:, 1]) * grid_arr[2] + cand_np[:, 2]
        if np.unique(flat_keys).size != M:
            return None
        tau_steps = tau_frac[used_spatial] * grid_arr[None, :].astype(np.float64)
        if np.max(np.abs(tau_steps - np.rint(tau_steps))) > 1e-6:
            return None
        try:
            sym_perm_all, _ = centroid_source_map_and_wrap(
                cand_np, sym_mats, translations, fft_grid,
                validate=True, extend_trs=False, required_rows=used_spatial)
        except (ValueError, RuntimeError):
            return None
        # Certify exact fractional coordinate match (catches anisotropic grids
        # where an integer rotation does not map the grid onto itself).
        r_frac = cand_np.astype(np.float64) / grid_arr[None, :].astype(np.float64)
        for s in used_spatial:
            s_i = int(s)
            y = np.einsum("ij,mj->mi", sym_mats[s_i].astype(np.float64), r_frac - tau_frac[s_i][None, :])
            diff = y - r_frac[sym_perm_all[s_i]]
            if float(np.max(np.abs(diff - np.rint(diff)))) > 1e-9:
                return None
        sym_perm_compact = np.ascontiguousarray(sym_perm_all[used_spatial], dtype=np.int32)
        spatial_to_slot = {int(s): idx for idx, s in enumerate(used_spatial)}
        is_identity_perm = bool(np.array_equal(
            sym_perm_compact, np.broadcast_to(np.arange(M, dtype=np.int32), sym_perm_compact.shape)))

    max_star = max(int(m.size) for m in active_members)
    star_len = np.empty(n_parents, dtype=np.int32)
    star_perm_slot = np.zeros((n_parents, max_star), dtype=np.int32)
    star_is_trs = np.zeros((n_parents, max_star), dtype=bool)
    star_sqrt_w = np.zeros((n_parents, max_star), dtype=np.float64)
    star_k_ids = np.zeros((n_parents, max_star), dtype=np.int32)
    star_k_pos = np.zeros((n_parents, max_star), dtype=np.int32)
    for i, members in enumerate(active_members):
        m_len = int(members.size)
        star_len[i] = m_len
        for j, k_full in enumerate(members):
            k_i = int(k_full)
            s_row = int(sym_idx_k[k_i])
            star_perm_slot[i, j] = spatial_to_slot[s_row % n_sym_spatial]
            star_is_trs[i, j] = (s_row >= n_sym_spatial)
            star_sqrt_w[i, j] = float(np.sqrt(weights[k_i]))
            star_k_ids[i, j] = k_i
            star_k_pos[i, j] = int(pos_of_full[k_i])

    k_limit = tile_units(per_k, n_parents)
    n_chunks = -(-n_parents // k_limit)
    k_batch = -(-n_parents // n_chunks)
    return StarWedgeSketchPlan(
        parent_full_rows=parent_full_rows,
        parent_wfn_rows=np.asarray(active_wfn_rows, dtype=np.int32),
        sym_perm=sym_perm_compact,
        is_identity_perm=is_identity_perm,
        star_len=star_len,
        star_perm_slot=star_perm_slot,
        star_is_trs=star_is_trs,
        star_sqrt_w=star_sqrt_w,
        star_k_ids=star_k_ids,
        star_k_pos=star_k_pos,
        n_parents=n_parents,
        nk=nk,
        nk_full=nk_full,
        k_batch=k_batch,
        n_chunks=n_chunks,
    )


def load_candidate_faces(
    wfn: "WfnLoader",
    sym: "SymMaps",
    cand_idx,
    mesh_xy: Mesh,
    *,
    left_range: tuple[int, int],
    right_range: tuple[int, int],
    bispinor: bool,
    band_norms,
    band_chunk_size: int,
    memory_per_device_gb: float | None,
    full_k_rows,
    verbose: bool,
):
    """One k batch's candidate WFN faces through the shared sampler.

    ``common.wfn_transforms.load_centroids_band_chunked(faces='cand')`` on a
    ``Meta`` for the windows: every rank holds its own candidate columns
    with every band.  The pseudoband clamp ``ψ /= max(norm, 1)`` is applied
    when ``band_norms`` is given.  A left window inside the right one is not
    loaded again: it is the right face's band rows ``left_slice``.
    ``full_k_rows`` are the batch's full-BZ rows (from
    :func:`candidate_k_schedule`), read as one k tile.

    Returns
    -------
    ``(meta, left_slice, psi_l, psi_r)``: ``psi_* (nk, nb, ns, M_pad)`` at
    ``P(None, None, None, ('y','x'))``; ``psi_l`` is ``None`` when
    ``left_slice`` is not.
    """
    from common.meta import Meta
    from common.wfn_transforms import load_centroids_band_chunked
    max_band = max(left_range[1], right_range[1])
    # Meta.nval is physical occupancy, not the width of the left feature
    # window.  Explicit windows may cross the occupied boundary.
    occupied = min(int(wfn.nelec), int(max_band))
    M = int(cand_idx.shape[0])
    cand_idx = jnp.asarray(cand_idx, dtype=jnp.int64)
    meta = Meta.from_system(
        wfn, sym,
        nval=occupied, ncond=int(max_band) - occupied,
        nband=max_band,
        n_rmu=M,
        bispinor=bispinor,
    )
    # The loader sizes its FFT scan from ``meta.memory_per_device_gb``; with
    # no pinned budget it takes the run's device budget.
    if memory_per_device_gb is None or memory_per_device_gb <= 0:
        from common.gpu_utils import device_budget_bytes
        memory_per_device_gb = device_budget_bytes() / 1e9
    meta.memory_per_device_gb = minimum_process_budget_gb(memory_per_device_gb)
    # The k batch, the single batch included, is one k tile: the loader's
    # union read takes each raw parent of the batch once per band tile, so
    # the collective WFN reads number the band tiles of the batch.  Streaming
    # one raw parent per read (k tile 1) multiplied them by the batch's parent
    # count (a 64-k nosym WFN: 832 reads instead of 13), each with its own
    # drain of the async read lane, and on a slow CFS stalled the build.
    full_k_rows = tuple(int(k) for k in full_k_rows)
    if not full_k_rows:
        raise ValueError("load_candidate_faces: the k batch has no full-BZ rows")
    k_tile = len(full_k_rows)

    def norms(window):
        if band_norms is None:
            return None
        values = np.asarray(band_norms, dtype=np.float64)
        if values.shape[0] < max_band:
            raise ValueError(f"band_norms has {values.shape[0]} entries but "
                             f"the left/right windows touch band {max_band}")
        return jnp.asarray(np.maximum(values[window[0]:window[1]], 1.0))

    if verbose:
        log.debug(f"[candidates] faces via load_wfns: nk_tot={sym.nk_tot}, "
                  f"left={left_range}, right={right_range}, M={M}, "
                  f"norms={'on' if band_norms is not None else 'off'}, "
                  f"budget={meta.memory_per_device_gb:g} GB/device, "
                  f"band chunk={band_chunk_size}, transfer_k_tile={k_tile}")

    # A bispinor candidate set samples the current channel: its carrier is
    # the current lift (common.four_current_model).
    from common.four_current_model import resolve_four_current_representation
    lift = resolve_four_current_representation(bispinor, None).current_lift

    def load(window):
        face = load_centroids_band_chunked(
            wfn, sym, meta, cand_idx, bispinor, mesh_xy, window,
            band_chunk_size=band_chunk_size, k_chunk_size=k_tile,
            full_k_rows=full_k_rows, faces="cand", bispinor_lift=lift)
        scale = norms(window)
        if scale is not None:
            face = face / scale[None, :, None, None]
        return face.block_until_ready()

    left_slice = left_band_slice(left_range, right_range)
    with timing.section("left.load"):
        first = load(right_range if left_slice is not None else left_range)
    if left_slice is not None:
        return meta, left_slice, None, first
    with timing.section("right.load"):
        psi_r = load(right_range)
    return meta, None, first, psi_r


__all__ = [
    "StarWedgeSketchPlan",
    "candidate_band_carrier",
    "candidate_k_schedule",
    "candidate_star_wedge_plan",
    "check_pair_space_window",
    "emit_complete_groups",
    "left_band_slice",
    "load_candidate_faces",
    "refuse_unless_select_certified",
    "unpicked_over_floor",
]
