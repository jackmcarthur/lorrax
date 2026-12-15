"""Downfold: compress V and W from a large ISDF centroid basis to a small one.

WHAT THIS IS
------------
A production GW run fits a LARGE ISDF basis over a wide band window (μ_L
centroids, sized for Σ over hundreds of bands).  A BSE consumer only needs a
few dozen bands and wants the same physics in a SMALL basis (μ_S).  This
module compresses ``V_q[μν]`` and ``W_q[μν]`` from the first to the second so
that the physical observable

    𝒲[a,b] = ∫dr dr' conj(ρ_a(r)) W(r,r') ρ_b(r'),   ρ_a = conj(ψ_m) ψ_n

is preserved on the retained band window.  The theory, the excavation and
every design ruling behind it are in ``DOWNFOLD_DESIGN.md``; the measured
rank ceiling that sizes μ_S is in ``DOWNFOLD_RANK_PROBE.md``.  What follows
is the short version, because the algebra is what the code has to get right.

THE ALGEBRA, IN FOUR LINES
--------------------------
Write ``X^L[μ, a]`` for the ISDF coefficient matrix over the fit window,
``a = (m, n, k)``, and ``X^S`` for the same thing on the small centroid set.
Minimising ``‖(X^S)† W^S X^S − (X^L)† W^L X^L‖_F`` over ``W^S`` gives

    S_SS W^S S_SS = S_cross W^L S_cross†        (the normal equations)
    W^S = T W^L T† ,   T = S_SS⁻¹ S_cross       (a CONGRUENCE)

with the three **pair-density Grams over the fit window**

    S_SS    = X^S (X^S)†      (μ_S, μ_S)
    S_cross = X^S (X^L)†      (μ_S, μ_L)
    S_LL    = X^L (X^L)†      (μ_L, μ_L)

All three are what :func:`isdf.core.c_q_downfold` already computes — that
kernel IS the pair-density Gram at centroids over whatever band window its ψ
operands were sliced to, and it is rectangular-capable, so feeding it ψ at
the small centroids on its X legs and ψ at the large centroids on its Y legs
returns ``S_cross`` directly.  There is no new kernel here and no second ζ
fit; the whole module is operand assembly plus one solve plus one congruence.

WHY THE SMALL SET IS A SUBSET (CUR), NOT A ROTATION
---------------------------------------------------
The Frobenius-optimal rank-μ_S compression is the natural-auxiliary-function
rotation of Backhouse et al., JCTC (2025) §2.1 — diagonalise S_LL, keep the
top μ_S eigenvectors.  It is strictly better by Eckart–Young and it is
**inadmissible here**, because the rotated coefficients
``(U†X^L)[σ,a] = Σ_ν conj(U[ν,σ]) conj(ψ_m(r_ν)) ψ_n(r_ν)`` DO NOT FACTORISE
into a product of two single-band quantities.  Every LORRAX kernel downstream
contracts the two legs separately — Σ's ``G_μν`` build
(``gw/greens_function_kernel.py``), the BSE's ``_encode_T_A``
(``bse/bse_stack_matvec.py``), the exchange ``M`` matrix
(the since-deleted ``bse/bse_serial.py``) — so a rotated basis would need a dense rank-3
coefficient tensor, which is precisely the storage ISDF exists to avoid.

So the small set is a SUBSET of the large one, chosen by pivoted Cholesky
against the retained window (the interpolative decomposition of Lu & Ying,
JCP 302, 329 (2015) §2; Hu, Lin & Yang, JCTC 13, 5420 (2017) §3.2).  Then
``S_cross = S_LL[keep, :]``, ``S_SS = S_LL[keep, keep]``, and the new
ψ-at-centroids are a literal column slice of the ones already on disk.
**Do not "improve" this into a rotation.**  The separable-coefficient
contract is worth more than the Eckart–Young gap.

THE TWO TOLERANCES ARE NOT THE SAME KNOB — READ THIS BEFORE TOUCHING μ_S
-----------------------------------------------------------------------
``select_tol`` (pivoted Cholesky's stopping tolerance, on a residual Schur
diagonal) and ``rcond`` (the truncation of S_SS, on an EIGENVALUE) both look
like "a tolerance" and produce ranks that differ by about 3×.  Measured on
si_bse_debug's 20-band window at pool 3000 (``DOWNFOLD_RANK_PROBE.md`` §7):

    tolerance     PC selection rank     eigenvalue truncation rank
    1e-6                588                       195
    √ε ≈ 1.49e-8       1146                       603
    1e-10              1614                      1140

A user who sets both to 1e-6 is handed 588 selected points of which ~195
carry an eigenvalue above 1e-6 of the largest; the other two thirds are
truncated away by the solve that consumes them.  **μ_S is therefore
validated against the EIGENVALUE rank of the window's Gram, not against
pivoted Cholesky's certificate.**  The certificate is still the first gate —
it is cheap and it catches the gross case — but it is a NECESSARY condition,
not a sufficient one.  :func:`select_cur_centroids` refuses on the
eigenvalue rank and reports both numbers side by side, labelled differently.

The measured ceiling at a 20-band window is ~190 directions on two
chemically different decks (si 196, hBN 185), stable to 2 % as the candidate
pool grows 9–12×, and flat in q (si spread 189–195 over 64 q).  At rcond
1e-6 that is a real ceiling; at 1e-8 and below the "rank" keeps climbing
with the size of the pool and is not a ceiling at all.  Hence the documented
default ``rcond = 1.1e-6``.

CONDITIONING
------------
``S_SS`` is a pair-density Gram over a NARROW window; it is numerically
singular and the rank-truncated Hermitian route is the NORMAL path, not the
exception.  No ridge is applied and no pseudo-inverse is substituted
silently — that would be indistinguishable from a correct projection
downstream.  The truncation criterion is ``common.rank_criterion``'s: a CAP
on how much the pseudo-inverse may amplify round-off, not a search for a gap
(these spectra are smooth and have none).  The R19 anchor travels with every
report: retaining 41 % more rank once moved a 2.2 eV gap by 5000 eV.

THE ERROR BAR THE CODE PRINTS ON EVERY RUN
------------------------------------------
Substituting the solution back gives ``𝒲_S = Π 𝒲 Π`` with Π the orthogonal
projector onto ``row(X^S)``, so the residual is orthogonal to the fit and
Pythagoras holds.  That turns "is the downfold accurate?" into a number
computable from μ×μ traces alone, with no reference calculation and without
ever forming the N×N observable:

    ε_W(q) = sqrt(1 − ‖𝒲_S‖²/‖𝒲‖²),
    ‖𝒲‖²   = tr(W^L S_LL (W^L)† S_LL),
    ‖𝒲_S‖² = tr(W^S S_SS (W^S)† S_SS).

:func:`epsilon_w` is that identity.  Its cost is two GEMMs at μ_L per q — the
same cost class as the congruence itself — and it is worth it.

SHARDING
--------
One plan for every process grid (``docs/downfold.md``, "The distributed
plan"); one device is its P = 1 case.  Every stacked object is at
``P(None,'x','y')`` with q the flat leading axis.  Three sequential regions,
no nesting: the Gram (one ``shard_map``, ``isdf.core.c_q_downfold``, streaming
its local columns in fixed tiles), the selection on the q = 0 face (the
spectrum through ``distrib_la``, the row-sharded pivoted Cholesky), and D3-D5
streamed over q in fixed tiles (:func:`stream_transfer`: a replicated
``S_SS`` per tile, one ``eigh_local`` per q, the rank-local solve, the
congruence through ``common.contract_bands``).  Every congruence output is
sharding-pinned: leaving an ``UΣU†``-shaped einsum's output free once emitted
an all-reduce of the FULL cube where pinning it emitted two all-gathers of
cube/p (``SIGMA_SCALING.md`` §7).  The tiles come from
``runtime.tiles.TILE_BYTES`` and the shapes, never from free memory.

The asymmetric Σ-serving window (which the probe measures at ~2× μ_S, not
the order of magnitude the design feared) and the ``refit`` mode are later
stages.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common import rank_criterion
from common.log import get_logger

log = get_logger(__name__)

from common import spectral_closure

__all__ = [
    "BandWindow",
    "SelectionReport",
    "StarStability",
    "pair_density_gram",
    "pair_density_gram_parent",
    "negate_q_index",
    "select_cur_centroids",
    "centroid_orbit_id",
    "star_stability",
    "orbit_complete_keep",
    "child_unfold_tables",
    "slice_psi_to_centroids",
    "slice_psi_chunk_y",
    "pool_gram_spectrum",
    "build_transfer",
    "record_kept_rank",
    "congruence",
    "transfer_q_tile",
    "q_slab_programs",
    "announce_ranks",
    "stream_transfer",
    "resident_bytes_per_rank",
    "describe_price",
    "transform_head_vector",
    "transform_lr_q_slice",
    "transform_head_wings",
    "verify_wing_fold_identity",
    "observable_norm2",
    "epsilon_w",
    "R19_ANCHOR",
    "AUTO_HAZARD",
    "describe_auto_hazard",
    "DEFAULT_RCOND",
]


#: The documented default for ``downfold_rcond`` — matches GW ISDF
#: (``ZETA_RCOND_DEFAULT = 1e-8``).  The older 1.1e-6 cut over-truncated narrow
#: BSE windows (2.087 eV BSE error on Si) and induced rank jumps across q that
#: degraded Wigner-Seitz ``srlr`` interpolation.
DEFAULT_RCOND = 1e-8

#: Printed beside every margin, because the margin is only meaningful next to
#: a case where loosening the cut destroyed the answer.
R19_ANCHOR = "R19 anchor: +41% retained rank moved a 2.2 eV gap by 5000 eV"

#: THE HAZARD ``mu_small = auto`` CARRIES, in one sentence, stated once so
#: that the driver, the end-of-run summary, ``docs/downfold.md`` and the test
#: that guards them cannot drift apart.  Measured 2026-08-10 on the standard
#: si pipeline walk and written down in ``PIPELINE_HEALTH.md``; the mechanism
#: is in ``DOWNFOLD_S1.md`` §3(c) and the rank probe.  ``auto`` is the
#: EIGENVALUE-RANK CEILING — a statement about how many directions the parent
#: can still represent — and rank completeness at that ceiling does not imply
#: accuracy in any observable unless the parent was over-complete for the
#: window, which nothing in this driver measures.
AUTO_HAZARD = (
    "auto sizes by rank, not by observable accuracy; on a non-redundant "
    "parent this has produced eV-scale errors with epsilon_W silent — "
    "validate against the parent with a direct comparison before trusting "
    "any downfolded result")

#: The banner.  Wide and ugly on purpose: this has to survive being scrolled
#: past in a job log.
_BANG_TITLE = ("!!  WARNING — mu_small = auto SIZED THIS RUN BY RANK, "
               "NOT BY ACCURACY  !!")
_BANG = "  " + "!" * len(_BANG_TITLE)


def describe_auto_hazard(mu_S: int, rcond: float) -> str:
    """The loud block ``mu_small = auto`` prints at SELECTION time.

    Not a refusal — ``auto`` remains an explicit user choice and this driver
    does not overrule explicit choices.  It is the warning that was missing
    when the standard pipeline walk followed the tree's own guidance end to
    end and got a 2.087 eV error in the lowest BSE eigenvalue with nothing
    anywhere refusing and ``eps_W`` reading about one per cent.

    Fires ONLY on ``auto``.  An explicit integer ``mu_small`` prints none of
    this: the user who typed a number has already made the sizing decision
    this block exists to interrupt, and a warning that fires on every run is
    a warning nobody reads.  ``tests/test_downfold.py`` holds both arms.
    """
    return "\n".join([
        _BANG,
        "  " + _BANG_TITLE,
        _BANG,
        f"  [downfold/select] mu_small = auto -> {mu_S}: the number of "
        f"independent pair-density",
        f"      directions the retained window holds at rcond={rcond:g}.  "
        f"That is the CEILING",
        "      the parent can still represent, and the largest value this "
        "driver accepts.  It",
        "      is NOT a recommendation, and it is NOT a statement about the "
        "accuracy of",
        "      anything you will compute from the bundle this run is about "
        "to write.",
        "  [downfold/select] THE MEASURED HAZARD, verbatim:",
        f"      {AUTO_HAZARD}.",
        "  [downfold/select] THE MEASUREMENT (PIPELINE_HEALTH.md, "
        "2026-08-10, si_bse_debug",
        "      4x4x4, a 936-centroid parent on a 0:20 window, following this "
        "tree's own",
        "      documented guidance end to end): auto -> 189 at rcond=1.1e-6 "
        "moved the lowest",
        "      BSE eigenvalue from the parent's 2.3449 eV to 0.2579 eV — "
        "WRONG BY 2.087 eV —",
        "      while eps_W read 1.33e-2 and NOTHING refused.  Tightening to "
        "rcond=1e-8 (auto",
        "      -> 624, a compression of only 1.5x) still left 1.08 eV of "
        "error.  Rank",
        "      completeness at the eigenvalue ceiling implies observable "
        "accuracy only on a",
        "      parent that is OVER-COMPLETE for your window; whether yours "
        "is, this driver",
        "      does not measure and cannot tell you.",
        "  [downfold/select] eps_W IS A TRIPWIRE, NOT AN ACCURACY GATE.  It "
        "reported about one",
        "      per cent in the row that was wrong by 2 eV.  The honest "
        "accuracy instrument is",
        "      the observable comparison against the parent, and auto never "
        "consults it.",
        "  [downfold/select] THERE IS NO ACCURACY-SIZED MODE IN THIS DRIVER "
        "TODAY.  The planned",
        "      one — state a meV bar and let the driver size mu_S by "
        "sweeping it against the",
        "      parent observable — is the stage-4 target-accuracy item on "
        "the downfold",
        "      roadmap and IS NOT BUILT.  Until it lands, auto is where a "
        "sweep STARTS and",
        "      never where it ends, and the comparison this run prints at "
        "the end is the only",
        "      accuracy evidence there is.  Production BSE work wants better "
        "than 1 meV.",
        _BANG,
    ])


# ---------------------------------------------------------------------------
# the fit window
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BandWindow:
    """The pair-density fit window, as two half-open band ranges.

    ``left`` is the window of the CONJUGATED leg of the pair density
    ``ρ_{mn} = conj(ψ_m) ψ_n`` (m), ``right`` is the window of the plain leg
    (n).  Same convention as the centroid prune's
    ``band_range_left`` / ``band_range_right``; the ``(n_val,
    n_cond)`` spelling means ``left = (0, n_val)``, ``right = (n_val, n_val +
    n_cond)``.

    THE LEG MAPPING INTO ``c_q_downfold``, AND THE SIGN OF q IT FIXES.
    ``S[μ,ν] = Σ_{mnk} X[μ,a] conj(X[ν,a])`` with
    ``X[μ, (mnk)] = conj(ψ_m(k, r_μ)) ψ_n(k+q, r_μ)`` factorises as

        S[q][μ,ν] = Σ_k A_m(k)[μ,ν] · B_n(k+q)[μ,ν]

    with the ``left`` (m) window in the factor evaluated at **k** and the
    ``right`` (n) window in the factor evaluated at **k+q**.  The kernel
    forms its ``l`` factor at ``k`` and its ``r`` factor at ``k+q``, so
    ``left`` goes on the **l** legs and ``right`` on the **r** legs.

    **AND THEN THE q AXIS IS REVERSED, BECAUSE THE KERNEL RETURNS S(−q).**
    That is the defect this function shipped with from 2026-08-09
    (``0dd61f20``) to 2026-08-11, and it is a labelling error, not an
    algebra one: the leg mapping above is right, ``c_q_downfold`` is
    right for ITS OWN caller (the ISDF fit, self-consistent in that
    labelling and untouched here), and the downfold is the caller that has
    to agree with something else — the RESTART TENSORS' q axis, because it
    multiplies this Gram's transfer into ``V_qmunu[q]``.  Nobody checked
    the two against each other.

    Consequence: ``T`` was the transfer belonging to ``−q`` — that is,
    ``conj(T)`` — applied to the tensor at ``+q``, at every q with
    ``−q ≢ q``, which on a 4×4×4 grid is 56 of 64.  MEASURED on
    ``si_bse_debug`` (μ_L = 480, μ_S = 168, ``downfold_rcond = 1.1e-6``):
    the shipped child is reproduced on ALL 64 q by ``conj(T) V Tᵀ`` to
    **7.5e-05** (``W0``: 1.7e-04), its wedge-composition covariance is
    **1.170e+00** (``W0``: 1.241e+00), and the same chain with the q axis
    corrected measures **3.7e-08** (``W0``: 3.0e-08).  The 8 q with
    ``−q ≡ q`` — the 3 stars ``q_irr`` (0,0,0), (0,0,½), (0,½,½) — were
    the only ones intact, and that signature is what named the mechanism:
    it tracks ``−q ≡ q`` and not the umklapp wrap count, which is what a
    missing-unfold-phase would have tracked.

    WHY IT SURVIVED A SUITE THAT HAS A "MATCHES THE DEFINITION" CELL: the
    dense reference in ``tests/test_downfold.py`` was written from the same
    hand and carried the same q-sign, so the two agreed.  The cell that
    cannot be written that way is the closed form,
    ``test_the_gram_is_labelled_by_PLUS_q_analytically``.
    See ``tests/known_failures/2026-08-11-downfold-gram-q-sign.md``.
    """

    left: tuple[int, int]
    right: tuple[int, int]

    @property
    def symmetric(self) -> bool:
        return tuple(self.left) == tuple(self.right)

    @property
    def n_bands_max(self) -> int:
        return max(int(self.left[1]), int(self.right[1]))

    def validate(self, n_bands: int) -> None:
        for tag, (b0, b1) in (("left", self.left), ("right", self.right)):
            if not (0 <= int(b0) < int(b1)):
                raise ValueError(
                    f"downfold: band_range_{tag}=({b0}, {b1}) is not a "
                    f"non-empty half-open range 0 <= b0 < b1.")
            if int(b1) > int(n_bands):
                raise ValueError(
                    f"downfold: band_range_{tag}=({b0}, {b1}) runs past the "
                    f"restart's band extent nb={n_bands}.  The window is an "
                    f"ABSOLUTE band index range into the stored wavefunctions / energies, "
                    f"not an offset — a window outside the file's extent "
                    f"makes ψ-at-centroids identically zero and every "
                    f"relative threshold downstream meaningless.")

    def describe(self) -> str:
        if self.symmetric:
            return (f"[{self.left[0]}, {self.left[1]}) symmetric "
                    f"({self.left[1] - self.left[0]} bands)")
        return (f"left [{self.left[0]}, {self.left[1]}) x right "
                f"[{self.right[0]}, {self.right[1]}) ASYMMETRIC")


# ---------------------------------------------------------------------------
# D1 — the Grams
# ---------------------------------------------------------------------------

def pair_density_gram(psi_X, psi_Y, window: BandWindow, *, kgrid, mesh_xy):
    """``S[q, μ_X, μ_Y]`` — the pair-density Gram over ``window``.

    Parameters
    ----------
    psi_X
        ``(nk, μ_X, nb, ns)`` at ``P(None,'x',None,None)`` — the CONJUGATED
        ψ at the centroid set that indexes the Gram's ROW axis (the
        ``psi_rmuT_X`` the restart loader returns).
    psi_Y
        ``(nk, nb, ns, μ_Y)`` at ``P(None,None,None,'y')`` — the plain ψ at
        the centroid set that indexes the COLUMN axis (``psi_rmu_Y``).
    window
        The fit window.  Its band axis is replicated on both operands, so
        slicing it is free.

    Returns ``(nq, μ_X, μ_Y)`` at ``P(None,'x','y')``.

    Feed the same centroid set on both sides for ``S_LL`` / ``S_SS``, and
    the SMALL set on X with the LARGE set on Y for ``S_cross`` — the kernel
    is rectangular-capable (its ``n_col == n_rmu`` docstring line is a
    statement about its one existing caller, not a constraint), so the cross
    Gram comes out at the right sharding with no reshard and no sharded
    fancy-indexing.
    """
    from isdf.core import c_q_downfold

    (bl0, bl1), (br0, br1) = window.left, window.right
    grid = tuple(int(v) for v in kgrid)
    # left (m) window -> the kernel's r legs; right (n) window -> its l legs.
    # This mapping is correct and is NOT what was wrong; see the docstring.
    # ...AND THE q AXIS IS REVERSED, WHICH IS THE WHOLE FIX.  Measured against
    # the closed form and against a dense double loop on an ASYMMETRIC window
    # (the only shape that can see it): ``c_q_downfold`` returns S(-q).  Its
    # own caller, the ISDF fit, is self-consistent in that labelling; the
    # downfold is the caller that must agree with the RESTART TENSORS' q
    # axis, because it multiplies this Gram's transfer into V_qmunu[q].  The
    # relabel is applied to each column tile inside the kernel (``q_order``),
    # so no relabelled full-size copy of the Gram is ever made.
    return c_q_downfold(
        psi_X[:, :, br0:br1, :], psi_Y[:, br0:br1, :, :],
        psi_X[:, :, bl0:bl1, :], psi_Y[:, bl0:bl1, :, :],
        kgrid=grid, mesh_xy=mesh_xy, q_order=negate_q_index(grid))


def pair_density_gram_parent(
    psi_left_mun,
    psi_right_nmu,
    window: BandWindow,
    *,
    left_plan,
    right_plan=None,
    kgrid,
    mesh_xy,
    q_rows=None,
    band_offset: int = 0,
):
    """Exact ``+q`` pair-density Gram ``S_AB(q)`` from raw-parent wavefunctions.

    Computes ``(len(q_rows), mu_left_packed, mu_right_packed)`` at ``P(None, 'x', 'y')``
    directly on raw-parent faces via rectangular Mode-1 :func:`isdf.core.c_q_from_psi_sm`
    (CUDA ``lorrax_mathdx_kconv_parent``, ROCm ``lorrax_kdft_kconv_parent``, CPU ``fftw``),
    never unfolding wavefunctions to the full BZ.
    """
    from isdf.core import c_q_from_psi_sm

    grid = tuple(int(v) for v in kgrid)
    nb_pad = int(psi_left_mun.shape[3])
    off = int(band_offset)
    (bl0, bl1), (br0, br1) = window.left, window.right
    w_right = np.zeros((nb_pad,), dtype=np.float64)
    w_left = np.zeros((nb_pad,), dtype=np.float64)
    r0, r1 = int(br0) - off, int(br1) - off
    l0, l1 = int(bl0) - off, int(bl1) - off
    if not (0 <= r0 < r1 <= nb_pad and 0 <= l0 < l1 <= nb_pad):
        raise ValueError(
            f"pair_density_gram_parent: shifted window left={(l0, l1)}, "
            f"right={(r0, r1)} out of band slice extent {nb_pad} (band_offset={off})")
    w_right[r0:r1] = 1.0
    w_left[l0:l1] = 1.0
    # Matches pair_density_gram's exact +q labelling: l leg carries window.right,
    # r leg carries window.left, and q_order=negate_q_index(grid) evaluates at -q.
    return c_q_from_psi_sm(
        psi_left_mun,
        psi_right_nmu_parent=psi_right_nmu,
        weight_l=w_right,
        weight_r=w_left,
        k_unfold_plan=left_plan,
        right_plan=right_plan,
        kgrid=grid,
        mesh_xy=mesh_xy,
        q_rows=q_rows,
        q_order=negate_q_index(grid),
        equal_windows=window.symmetric,
    )


def negate_q_index(kgrid) -> np.ndarray:
    """``idx[q]`` = the flat index of ``-q`` on the C-order (kx,ky,kz) grid.

    A pure relabel, so it is exact and works for any window; ``conj`` happens
    to coincide with it on a SYMMETRIC window (``S(-q) = conj(S(q))``) and
    does not in general, which is why the relabel is what ships.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import q_negation_index
    return q_negation_index(kgrid)


# ---------------------------------------------------------------------------
# D2 — centroid selection, and the rank refusal that is the point of it
# ---------------------------------------------------------------------------

@dataclass
class SelectionReport:
    """Everything a run should say about which centroids it kept, and why."""

    mu_large: int
    mu_small: int
    rcond: float
    select_tol: float
    #: #{λ of the POOL Gram > rcond·λ_max} — the honest ceiling.  This is
    #: the number μ_S is validated against.
    eigen_rank_pool: int
    #: pivoted Cholesky's certificate.  Necessary, NOT sufficient; runs
    #: about 3x the eigenvalue rank at the same nominal tolerance.
    select_rank: int
    #: #{λ of S_SS[keep,keep] > rcond·λ_max} — what the transfer solve
    #: retains at q=0.  ``None`` until the solve has measured it
    #: (:func:`record_kept_rank`).
    eigen_rank_kept: int | None
    pool_report: rank_criterion.RankReport | None = None
    kept_report: rank_criterion.RankReport | None = None
    requested_auto: bool = False
    #: Orbit-closure verdict on the DELIVERED set, or ``None`` when no
    #: ``sym_perm`` was supplied — in which case closure is UNMEASURED, which
    #: is an absence and not a pass.
    star: "StarStability | None" = None
    #: What the user asked for, IN POINTS, before the orbit floor.  Equal to
    #: ``mu_small`` on the point-granularity path and ``>=`` it in orbit mode.
    mu_small_requested: int = 0
    #: Whole orbits realized, or ``None`` on the point-granularity path.
    n_orbits_kept: int | None = None
    #: Orbits the parent set holds in total.
    n_orbits_pool: int | None = None
    #: The parent's orbit census, ascending by label.
    orbit_sizes: tuple[int, ...] | None = None
    #: Orbits the select CERTIFIED before the residual hit the noise floor.
    #: In orbit mode this is what ``select_rank`` counts, and it is NOT
    #: comparable to any point count — see :meth:`describe`.
    orbit_rank: int | None = None

    @property
    def orbit_mode(self) -> bool:
        return self.n_orbits_kept is not None

    def kept_line(self, indent="  ") -> str:
        """The point-granularity certificate on the realized set."""
        got = ("measured by the transfer solve (below)"
               if self.eigen_rank_kept is None else
               f"{self.eigen_rank_kept} of {self.mu_small} POINTS")
        return (f"{indent}[downfold/select]   EIGENVALUE rank of the KEPT "
                f"block S_SS[keep,keep] at q=0: {got}   <- the "
                f"point-granularity certificate, taken on the REALIZED set")

    @property
    def floored_by(self) -> int:
        """Points the user budgeted that the realized basis does not spend."""
        return int(self.mu_small_requested) - int(self.mu_small)

    def describe(self, indent="  ") -> str:
        if self.orbit_mode:
            head = (
                f"{indent}[downfold/select] CUR selection from the parent "
                f"set, IN WHOLE SYMMETRY ORBITS: mu_L={self.mu_large} -> "
                f"mu_S requested {self.mu_small_requested} points -> REALIZED "
                f"{self.mu_small} ({self.n_orbits_kept} of "
                f"{self.n_orbits_pool} orbits)")
        else:
            head = (f"{indent}[downfold/select] CUR selection from the parent "
                    f"set: mu_L={self.mu_large} -> mu_S={self.mu_small}")
        lines = [
            head + ("  (mu_small = auto: sized by the certified eigenvalue "
                    "RANK, not by observable accuracy — see the warning "
                    "above)" if self.requested_auto else ""),
            f"{indent}[downfold/select] TWO DIFFERENT RANKS, and they are "
            f"not the same knob:",
            f"{indent}[downfold/select]   EIGENVALUE rank of the pool Gram "
            f"at rcond={self.rcond:g}: {self.eigen_rank_pool} POINTS   "
            f"<- this is what mu_S is validated against",
            f"{indent}[downfold/select]   pivoted-Cholesky SELECTION "
            f"certificate at tol={self.select_tol:g}: {self.select_rank}"
            + ((f" ORBITS   <- NOT a point count.  In orbit mode the greedy "
                f"deflates the Schur complement by ONE direction per orbit "
                f"while retiring all its members, so this counts orbits and "
                f"is not comparable to mu_S={self.mu_small} points.  The "
                f"comparable number is the line below "
                f"(a point-granularity rank is reported "
                f"because this confusion already shipped once)")
               if self.orbit_mode else
               (f" POINTS   <- necessary, NOT sufficient (~3x the eigenvalue "
                f"rank at the same nominal tolerance; RANK_PROBE §7)")),
            self.kept_line(indent),
        ]
        if self.orbit_mode:
            lines.append(
                f"{indent}[downfold/select] the floor left "
                f"{self.floored_by} of the {self.mu_small_requested} "
                f"budgeted points unspent; the realized set is orbit-closed, "
                f"so the child is wedge-storable.")
        if self.pool_report is not None:
            lines.append(f"{indent}[downfold/select] pool spectrum:")
            lines.append(self.pool_report.describe(indent=indent + "  "))
        return "\n".join(lines)


def _eigen_rank(ev: np.ndarray, rcond: float, *, label: str
                ) -> rank_criterion.RankReport:
    """Ascending Hermitian spectrum ``ev`` → a :class:`RankReport`.

    ``common.rank_criterion`` verbatim: the criterion is a cap on how much
    the pseudo-inverse amplifies round-off, the margin is the rank inflation
    from loosening the cap by four decades, and the R19 anchor rides beside
    it.  Nothing here looks for a gap; these spectra do not have one.
    """
    ev = np.asarray(ev, dtype=np.float64).ravel()
    return rank_criterion.rank_report(
        ev, rcond, label=label, quantity="eigenvalues", n_rows=int(ev.size))


def _resolve_eigh_policy(
    linalg: str | None,
    batched_route: str,
    *,
    eigh_face_ok: bool,
    room_label: str,
) -> tuple[str, str, int | None]:
    """Map ``linalg`` (or legacy ``batched_route``) to ``distrib_la.plan('eigh', ...)`` args."""
    from common.gpu_utils import shared_device_room

    if linalg is not None and str(linalg).strip() != "":
        lin = str(linalg).strip().lower()
        if lin not in ("auto", "local", "distributed"):
            raise ValueError(
                f"GATE downfold_linalg: got: linalg={linalg!r}; "
                "want: 'auto', 'local', or 'distributed'; "
                "why: unknown linalg policy cannot select an eigensolver route; "
                "fix: pass linalg='auto', 'local', or 'distributed'."
            )
        if lin == "distributed":
            return ("distributed" if eigh_face_ok else "off"), "auto", None
        if lin == "local":
            return "off", ("batch_reshard" if eigh_face_ok else "auto"), None
        return (
            ("auto" if eigh_face_ok else "off"),
            "auto",
            (shared_device_room(room_label) if eigh_face_ok else None),
        )

    route_norm = str(batched_route).strip().lower()
    force_dist = (route_norm == "face")
    plan_route = "auto" if force_dist else route_norm
    plan_backend = (
        "distributed" if (force_dist and eigh_face_ok)
        else ("auto" if eigh_face_ok else "off")
    )
    plan_room = (
        None if force_dist
        else (shared_device_room(room_label) if eigh_face_ok else None)
    )
    return plan_backend, plan_route, plan_room


def _host_close_keep_mask(
    ev: np.ndarray,
    keep: np.ndarray,
    *,
    rtol: float = spectral_closure.DEFAULT_RTOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host NumPy mirror of :func:`spectral_closure.close_keep_mask` (``drop_block``)."""
    mag = np.abs(np.asarray(ev, dtype=np.float64))
    keep_arr = np.asarray(keep, dtype=bool)
    n = int(mag.shape[-1])
    order = np.argsort(-mag, axis=-1, kind="stable")
    mag_s = np.take_along_axis(mag, order, axis=-1)
    keep_s = np.take_along_axis(keep_arr, order, axis=-1)
    sc_pre = np.sum(keep_s, axis=-1, dtype=np.int64)
    if n < 2:
        return keep_arr.copy(), sc_pre, sc_pre.copy()

    hi = mag_s[..., :-1]
    lo = mag_s[..., 1:]
    scale = np.maximum(hi, lo)
    linked = (scale > 0.0) & ((hi - lo) <= float(rtol) * scale)
    pos = np.arange(n - 1)
    chain = linked | (pos >= sc_pre[..., None])
    racc = np.logical_and.accumulate(chain[..., ::-1], axis=-1)[..., ::-1]
    ones = np.ones(keep_s.shape[:-1] + (1,), dtype=bool)
    in_block = np.concatenate([racc, ones], axis=-1)
    straddled = (
        in_block
        & (np.arange(n) < sc_pre[..., None])
        & (sc_pre < n)[..., None]
    )
    keep_s_out = keep_s & ~straddled
    inv = np.argsort(order, axis=-1, kind="stable")
    keep_out = np.take_along_axis(keep_s_out, inv, axis=-1)
    sc_post = np.sum(keep_out, axis=-1, dtype=np.int64)
    return keep_out, sc_pre, sc_post


def pool_gram_spectrum(
    S_q0,
    mesh_xy,
    mu_logical: int,
    *,
    linalg: str | None = None,
    batched_route: str = "auto",
) -> np.ndarray:
    """Ascending eigenvalues of the logical block of the q = 0 pool Gram.

    Parameters
    ----------
    S_q0 : (M_pad, M_pad) complex128 at ``P('x','y')``
        The q = 0 pair-density Gram of the parent set, zero-padded past
        ``mu_logical`` rows and columns.
    mu_logical : int
        The parent's logical centroid count μ_L.
    linalg : str or None, optional
        Dense LA routing override (``'auto'``, ``'local'``, ``'distributed'``).
        When ``None``, falls back to ``batched_route``.
    batched_route : str, optional
        Legacy route selector (``'auto'`` or ``'face'``), ignored when ``linalg`` is set.

    Returns
    -------
    (μ_L,) float64, the same array on every process.

    The solve is ``distrib_la``'s planned ``eigh`` on the face (the default
    stack route: the one matrix whole on one rank, eigenvalues replicated),
    so the μ_L² Gram never reaches a host.  A zero pad row is an exact zero
    row, which the service deflates to an exact zero eigenvalue; the
    ``M_pad − μ_L`` eigenvalues of smallest magnitude are those and are
    dropped, so the spectrum is the logical block's.
    """
    from common.collectives import gather_to_host
    from distrib_la import plan as linalg_plan

    M = int(S_q0.shape[-1])
    n_pad = M - int(mu_logical)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    eigh_face_ok = (px == py and M % px == 0)
    plan_backend, plan_route, plan_room = _resolve_eigh_policy(
        linalg, batched_route, eigh_face_ok=eigh_face_ok,
        room_label="downfold pool Gram eigh",
    )
    stack = _face_stack_of(mesh_xy)(S_q0)
    w, v_unused = linalg_plan(
        "eigh", mesh_xy, backend=plan_backend, n=M,
        batched_route=plan_route,
        budget_bytes=plan_room,
    ).batched(stack)
    ev = np.asarray(gather_to_host(w), dtype=np.float64).reshape(-1)[:M]
    for tmp in (stack, w, v_unused):
        if tmp is not S_q0 and isinstance(tmp, jax.Array) and not tmp.is_deleted():
            tmp.delete()
    if not np.all(np.isfinite(ev)):
        n_bad = int(np.sum(~np.isfinite(ev)))
        raise ValueError(
            f"GATE downfold_nonfinite: got: {n_bad}/{ev.size} non-finite eigenvalues "
            "from pool_gram_spectrum (distrib_la eigh); want: all finite float64 eigenvalues; "
            "why: NaN/Inf in the pool Gram spectrum corrupts rank selection and downstream transfers; "
            "fix: verify parent wavefunctions and Gram inputs are finite."
        )
    if n_pad:
        live = np.sort(np.argsort(np.abs(ev), kind="stable")[n_pad:])
        ev = ev[live]
    return ev


@lru_cache(maxsize=None)
def _face_stack_of(mesh_xy):
    """``A (n, n) at P('x','y') -> A[None] at P(None,'x','y')``, one program per mesh."""
    @partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))
    def _stack(a):
        return a[None]

    return _stack


@lru_cache(maxsize=None)
def _diag_max_of(mesh_xy):
    """``max Re diag(A)`` of a face, replicated — sharded extraction without matrix gather."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if px == py:
        def _local_max(a_loc):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            loc = jnp.where(
                ix == iy,
                jnp.max(jnp.real(jnp.diagonal(a_loc))),
                jnp.asarray(-jnp.inf, dtype=jnp.float64),
            )
            return jax.lax.pmax(loc, ("x", "y"))
    else:
        def _local_max(a_loc):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            nr, nc = a_loc.shape
            r = ix * nr + jnp.arange(nr, dtype=jnp.int32)[:, None]
            c = iy * nc + jnp.arange(nc, dtype=jnp.int32)[None, :]
            diag_vals = jnp.where(
                r == c, jnp.real(a_loc), jnp.asarray(-jnp.inf, dtype=jnp.float64))
            return jax.lax.pmax(jnp.max(diag_vals), ("x", "y"))

    smap = jax.shard_map(
        _local_max, mesh=mesh_xy, in_specs=P("x", "y"), out_specs=P(),
        check_vma=False)
    return jax.jit(
        smap, in_shardings=NamedSharding(mesh_xy, P("x", "y")),
        out_shardings=NamedSharding(mesh_xy, P()))


# ---------------------------------------------------------------------------
# QUANTISING A USER-FACING COUNT: THE RULE IS FLOOR, AND IT IS THE ONLY RULE
# ---------------------------------------------------------------------------
#
# ``mu_small`` is the user's statement of how many centroids they are willing
# to carry, IN POINTS.  Symmetry-legal sizes are the sizes of unions of whole
# orbits, so a request generically falls between two rungs of a ladder, and the
# owner's ruling of 2026-08-10 is that the realized set is the largest rung
# that DOES NOT EXCEED the request:
#
#     "everything the user has input on they should be specifying in units of
#      points, and we should be choosing the quantity of orbits that comes
#      closest to that number of points without exceeding it."
#
# So the selection UNDERSHOOTS, always, and says so loudly.
#
# THE TWO-RULE FAMILY, because this is the thing a reader will get wrong.  The
# fleet quantises two different kinds of user-facing number and they are not
# the same rule, though both are now floors in the sense that matters:
#
#   KEPT-SET quantities FLOOR.  ``mu_small`` here, ``N_c`` in the centroid
#   generator, and the rank ceiling in ``common/spectral_closure`` — which
#   DROPS a straddled degenerate block whole rather than widening past it
#   (owner ruling, 2026-08-10).  You may not spend more than the user
#   budgeted, and you may not keep a symmetry-arbitrary slice of a degenerate
#   block, so both move DOWN to a legal boundary.  These compose: the orbit
#   floor is stated against the ceiling AS RESOLVED, so
#   ``realized <= requested <= ceiling`` regardless of how that cut settled.
#
#   BAND WINDOWS keep WHOLE MULTIPLETS.  ``common/band_degeneracy`` is not a
#   budget at all — a window that slices a degenerate manifold makes the run
#   wrong rather than expensive, so the rule there is closure, not thrift:
#   ``strict`` is the default.
#
# Do not re-introduce a "these two go opposite ways, on purpose" paragraph
# here.  There was one, contrasting this floor with a snap-OUTWARD ceiling, and
# it was falsified within the hour by the ruling that flipped the ceiling.
#
# WHAT THE FLOOR REPLACED, because the contrast worth keeping is with the
# retired design and not with a sibling guard.  ``select_cur_centroids`` used
# to pick POINTS and then repair the result by orbit COMPLETION — rounding the
# kept set OUTWARD to whole orbits.  On ``si_bse_debug`` that took μ_S from 185
# to 480, the entire parent basis, i.e. not downfolding at all, and then
# refused because 480 is over the ceiling.  Flooring cannot reach that state by
# construction, so the ceiling refusal can only ever fire on the number the
# user typed.
#
# The band-degeneracy rule ("never set ``snap`` to make a gate pass") is the
# constraint this must not violate, and it does not: the
# floor loosens no criterion.  It spends less.


def centroid_orbit_id(sym_perm) -> np.ndarray:
    """Orbit labels for the parent's centroids: ``(n_rmu,)`` int32.

    The orbits are the connected components of the action of ``sym_perm``'s
    rows on the centroid index set — the same table :func:`star_stability`
    takes, read as a graph instead of as a predicate.  Two centroids carry the
    same label iff some op maps one to the other, so a set of centroids is
    orbit-closed exactly when it is a union of label classes, which is the
    property the centroid sketch select's whole-orbit mode delivers by
    construction.

    Labels are CONTIGUOUS from 0 and ordered by first appearance, so
    ``np.bincount`` of the result is the orbit census.  The conversion itself
    is owned by the ``symmetry_maps`` service.
    """
    # The symmetry service owns action-table -> orbit identity.  Keep this
    # public spelling as the downfold compatibility surface, but do not carry
    # a second union-find implementation in a physics driver.
    from symmetry_maps import permutation_orbit_labels

    try:
        return permutation_orbit_labels(sym_perm)
    except ValueError as exc:
        raise ValueError(f"downfold.centroid_orbit_id: {exc}") from exc


def _orbit_census_line(sizes: np.ndarray) -> str:
    """``2 x 24 + 9 x 48 = 480`` — the census, in the row's own spelling."""
    vals, counts = np.unique(np.asarray(sizes), return_counts=True)
    terms = " + ".join(f"{int(c)} x {int(v)}" for v, c in zip(vals, counts))
    return f"{int(sizes.size)} orbits: {terms} = {int(np.sum(sizes))}"


def _legal_point_counts(sizes: np.ndarray, ceiling: int,
                        limit: int = 12) -> str:
    """The rungs of the ladder at or below ``ceiling``, as a string.

    Every size ``sum(subset of sizes)`` that is ≤ ``ceiling``.  Exact by
    GCD-reduced binary-splitting subset-sum bitset over the DISTINCT orbit
    sizes with their multiplicities (O(d · log(max_c) · ceiling / (64·gcd)),
    < 1 ms even at μ_L = 250,000).
    """
    import math

    arr = np.asarray(sizes, dtype=np.int64).ravel()
    ceil_i = int(ceiling)
    pos = arr[(arr > 0) & (arr <= ceil_i)]
    if ceil_i <= 0 or pos.size == 0:
        return "none — every orbit is larger than the ceiling"
    vals, counts = np.unique(pos, return_counts=True)
    total_sum = int(np.sum(vals * counts))
    cap = min(ceil_i, total_sum)
    g = int(math.gcd(*(int(v) for v in vals)))
    cap_g = cap // g
    mask = (1 << (cap_g + 1)) - 1
    bits = 1
    for v, c in zip(vals, counts):
        vg = int(v) // g
        rem = min(int(c), cap_g // vg)
        step = 1
        while rem > 0:
            take = min(step, rem)
            bits |= bits << (take * vg)
            bits &= mask
            rem -= take
            step <<= 1
    pos_bits = bits & ~1
    n_rungs = pos_bits.bit_count()
    if n_rungs == 0:
        return "none — every orbit is larger than the ceiling"
    lim = int(limit)
    if n_rungs <= lim:
        rungs = []
        cur = pos_bits
        while cur:
            lsb = cur & -cur
            rungs.append((lsb.bit_length() - 1) * g)
            cur ^= lsb
        return ", ".join(str(r) for r in rungs)
    k = lim // 2
    head_vals = []
    cur = pos_bits
    while cur and len(head_vals) < k:
        lsb = cur & -cur
        head_vals.append((lsb.bit_length() - 1) * g)
        cur ^= lsb
    tail_vals = []
    cur = pos_bits
    while cur and len(tail_vals) < k:
        hi_bit = cur.bit_length() - 1
        tail_vals.append(hi_bit * g)
        cur ^= 1 << hi_bit
    tail_vals.reverse()
    head = ", ".join(str(r) for r in head_vals)
    tail = ", ".join(str(r) for r in tail_vals)
    return f"{head}, ... , {tail}  ({n_rungs} legal values)"


def _floor_selection_to_orbits(
    piv_np, rank, psd_host, *, mu_S, orbit_id, orbit_sizes, k_req, mu_L,
    M_pad, ceiling, d0max, tol, print_fn,
):
    """THE FLOOR.  Take orbits in pivot order while the POINT total fits.

    ``piv_np`` is the orbit-mode kernel's pivot list — one representative per
    picked orbit, in the order the greedy chose them — and ``rank`` is how many
    of those the residual actually certified.  The realized set is the union of
    the orbits of the longest PREFIX whose point total is ``<= mu_S``.

    A PREFIX AND NOT A KNAPSACK, and the reason is the certificate rather than
    convenience.  The pivot order is a quality ranking produced by deflating
    the Schur complement in that order; skipping orbit *k* to fit a smaller
    orbit *k+1* would use a residual computed under the assumption that *k*
    was taken.  The owner's ruling asks for "the quantity of orbits that comes
    closest to that number of points without exceeding it" — a COUNT, taken in
    the order the selection ranks them — and the prefix totals are strictly
    increasing, so the largest admissible count is the answer to both readings.

    Returns ``(keep_idx, realized, requested, n_orbits_kept, orbit_rank)``.
    """
    from centroid.candidates import refuse_unless_select_certified

    rank_i = int(rank)
    if rank_i < 1:
        raise ValueError(
            f"downfold: the orbit-mode selection certified NO orbit at "
            f"select_tol={tol:g}: the residual Schur diagonal was at or below "
            f"the noise floor {tol * float(d0max):.3e} before the first pivot. "
            f"The q=0 pair-density Gram is numerically flat, which is a "
            f"statement about the band window rather than about mu_small.")
    n_usable = min(int(k_req), rank_i)
    if rank_i < int(k_req):
        log.info(
            f"  [downfold/select] NOTE: the orbit-mode select certified "
            f"{rank_i} of the {int(k_req)} orbits the point budget could have "
            f"held — past that the residual Schur diagonal is at the noise "
            f"floor, so the remaining orbits add no independent direction.  "
            f"The floor below runs over the {rank_i} certified ones.")

    picked = np.asarray(piv_np[:n_usable], dtype=np.int64)
    sizes_in_order = np.asarray(orbit_sizes)[np.asarray(orbit_id)[picked]]
    cum = np.cumsum(sizes_in_order)
    k_fit = int(np.searchsorted(cum, int(mu_S), side="right"))
    if k_fit < 1:
        raise ValueError(
            f"downfold: REFUSING mu_small={mu_S}.  Selection runs in whole "
            f"symmetry orbits, and the orbit the pivot order ranks FIRST "
            f"holds {int(sizes_in_order[0])} centroids — more than the "
            f"{mu_S} points budgeted, so the largest union of whole orbits "
            f"that fits the budget is empty.  The parent set is "
            f"{_orbit_census_line(np.asarray(orbit_sizes))}; the legal point "
            f"counts at or below the ceiling {ceiling} are: "
            f"{_legal_point_counts(np.asarray(orbit_sizes), ceiling)}.  Raise "
            f"mu_small to at least {int(sizes_in_order[0])}.")

    # THE CERTIFICATE, ON THE PREFIX ACTUALLY DELIVERED.  Same refusal the
    # centroid generator raises on the same kernel output; ``n_keep`` here is
    # in ORBITS because that is what the kernel counted, and the POINT-side
    # validation is the ceiling check below it.
    refuse_unless_select_certified(
        picked[:k_fit], rank_i, psd_host, n_keep=k_fit, M=mu_L, M_pad=M_pad,
        orbit_id=np.asarray(orbit_id), d0max=float(d0max), tol_rel=tol)

    keep_orbits = np.asarray(orbit_id)[picked[:k_fit]]
    keep_idx = np.sort(np.flatnonzero(
        np.isin(np.asarray(orbit_id), keep_orbits)).astype(np.int64))
    realized = int(keep_idx.size)
    if realized != int(cum[k_fit - 1]):              # pragma: no cover
        raise AssertionError(
            f"downfold: the orbit floor planned {int(cum[k_fit - 1])} points "
            f"and the union of those orbits holds {realized} — the orbit "
            f"labels and the census disagree.")

    # THE POINT-GRANULARITY VALIDATION, at the REALIZED count.  It cannot fail
    # by construction (realized <= requested <= ceiling) and it is asserted
    # anyway, because "cannot fail by construction" is what the previous
    # design believed about completion's cost before it was measured.
    if realized > int(ceiling):                      # pragma: no cover
        raise AssertionError(
            f"downfold: the orbit floor realized {realized} points against a "
            f"rank ceiling of {ceiling}.  A floor cannot exceed its budget "
            f"and the budget was already validated against the ceiling.")

    sizes_kept = sizes_in_order[:k_fit]
    nxt = ("" if k_fit >= n_usable else
           (f"  The next orbit in the pivot order holds "
            f"{int(sizes_in_order[k_fit])}, and {realized} + "
            f"{int(sizes_in_order[k_fit])} = "
            f"{realized + int(sizes_in_order[k_fit])} would exceed "
            f"{mu_S}."))
    log.info("\n".join([
        f"  *** [downfold/select] ORBIT-FLOORED: mu_S requested {mu_S} "
        f"points -> REALIZED {realized} ({k_fit} orbits: "
        + "+".join(str(int(v)) for v in sizes_kept) + ") ***",
        f"  [downfold/select] mu_small is a request in POINTS and the "
        f"realized basis is the largest union of WHOLE symmetry orbits that "
        f"does not exceed it — {mu_S - realized} of the "
        f"{mu_S} points you budgeted were not spent." + nxt,
        f"  [downfold/select] parent census: "
        f"{_orbit_census_line(np.asarray(orbit_sizes))}.  Legal point counts "
        f"at or below the ceiling {ceiling}: "
        f"{_legal_point_counts(np.asarray(orbit_sizes), ceiling)}.",
        f"  [downfold/select] the floor SPENDS LESS; it never rounds up.  "
        f"mu_small is a BUDGET and may not be overrun, and the floor is "
        f"taken against the ceiling AS RESOLVED two steps above, so "
        f"realized <= requested <= ceiling however that cut settles.  The "
        f"design this replaced rounded the selection OUTWARD to whole orbits "
        f"and took mu_S from 185 to 480 on si_bse_debug — the whole parent "
        f"basis — and then refused.",
    ]))
    return keep_idx, realized, int(mu_S), int(k_fit), rank_i


@lru_cache(maxsize=16)
def _face_to_row_sharded_program(mesh_xy, select_axis):
    """Convert 2D ``(M_pad, M_pad)`` at ``P('x', 'y')`` to ``P(select_axis, None)`` via ``all_to_all('y')``."""
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    out_sh = NamedSharding(mesh_xy, P(select_axis, None))
    if select_axis == ("x", "y") and py > 1:
        def _local(s_loc):
            return jax.lax.all_to_all(s_loc, "y", split_axis=0, concat_axis=1, tiled=True)

        sm = shard_map(
            _local, mesh=mesh_xy,
            in_specs=P("x", "y"),
            out_specs=P(("x", "y"), None),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=out_sh)

    def _pass(s):
        return s

    return jax.jit(_pass, out_shardings=out_sh)


def select_cur_centroids(
    S_q0, mu_small, *, rcond: float, select_tol: float | None,
    mesh_xy, mu_large_logical: int, print_fn=print, sym_perm=None,
    validate_ceiling: bool | None = None, linalg: str | None = None,
):
    """Pick μ_S of the parent's centroids against the retained window.

    ``S_q0`` is the q = 0 slice of the pair-density Gram over the fit
    window, ``(μ_L_pad, μ_L_pad)``, sharded ``P('x','y')``.  The q = 0 slice
    is the right selection Gram and the whole selection story: the probe's
    §9a.1 measured the retained rank over all 64 q of si_bse_debug at
    189/193/195 (min/median/max) against 194 at q = 0, and over all 18 q of
    hBN at 182/193/195 against 182 — three and seven per cent spreads, with
    q = 0 the MINIMUM on hBN.  μ_S does not need sizing by a worst q.

    ``mu_small`` may be the string ``"auto"``, meaning "μ_S = the rank
    certified at ``rcond``".  That is a CEILING, not a recommendation: it is
    sized by rank and says nothing about the accuracy of any observable, and
    on a parent that is not over-complete for the window it has produced
    eV-scale BSE errors with ``eps_W`` silent (``PIPELINE_HEALTH.md``,
    2026-08-10).  ``auto`` therefore prints :func:`describe_auto_hazard`
    loudly at selection time; an explicit integer prints nothing.

    REFUSES, loudly and before any of the expensive stages, when the
    requested μ_S exceeds the eigenvalue rank the window actually holds.
    That refusal is not a failure mode, it is the intended behaviour: it is
    the ``docs/theory/isdf-exchange-accuracy.md`` rule ("the ISDF basis must
    be SELECTED against the band window actually consumed") applied on
    purpose instead of by accident, and the accident cost 2.8 eV.

    ``sym_perm`` is the parent's ``(n_sym, n_rmu)`` centroid source map.  When
    it is given the selection runs in ORBIT MODE WITH A FLOOR, which is the
    owner's ruling of 2026-08-10 and the reason this function no longer
    completes outward:

        "everything the user has input on they should be specifying in units
         of points, and we should be choosing the quantity of orbits that
         comes closest to that number of points without exceeding it."

    So ``mu_small`` stays a request in POINTS — the interface does not change —
    and what is delivered is the largest union of WHOLE ORBITS whose point
    total does not exceed it.  The pivot loop picks one representative per
    orbit and retires that orbit's whole membership
    (the centroid sketch select's whole-orbit mode), so the delivered set
    is orbit-closed by construction, no completion is needed, no re-
    certification is forced and the ceiling refusal can only fire on the number
    the user typed.  Both numbers are printed, loudly, on every run.

    Why closure is worth quantising for: at q = 0 the selection Gram commutes
    with the whole group, so an orbit's members are exactly degenerate and a
    point-granularity pivot order's tie-break between them is arbitrary.  A
    half-orbit makes the child unstorable on the q wedge and, if written
    anyway, read back as a permutation of the WRONG centroids.  Leaving
    ``sym_perm`` ``None`` keeps the historical point-granularity behaviour and
    says nothing about closure, which is an ABSENCE, not a pass.

    THE DIRECTION IS ALWAYS INWARD — see the block above this function.  The
    floor is stated against the ceiling AS RESOLVED, so it is independent of
    how ``common/spectral_closure`` settles a cut that straddles a degenerate
    block, and ``realized <= requested <= ceiling`` holds either way.

    Returns ``(keep_idx, SelectionReport)`` with ``keep_idx`` a sorted
    ``int64`` array of parent centroid indices.  **``len(keep_idx)`` is the
    authority on μ_S, not the number the caller passed** — the orbit floor
    moves it, the same way a band-window resolver moves the counts.
    """
    from centroid import distribution as dist
    from centroid.candidates import refuse_unless_select_certified
    from common.pivoted_cholesky import make_sharded_pivoted_cholesky_select
    from common.collectives import gather_to_host

    if not (0.0 < float(rcond) < 1.0):
        raise ValueError(
            f"downfold_rcond must lie in (0, 1) — it is a RELATIVE threshold "
            f"on lambda/lambda_max, i.e. the reciprocal of the amplification "
            f"cap the truncated pseudo-inverse is allowed to reach.  Got "
            f"{rcond!r}.")

    tol = (float(np.sqrt(np.finfo(np.float64).eps)) if select_tol is None
           else float(select_tol))
    mu_L = int(mu_large_logical)

    # ---- 1. THE CEILING.  Eigenvalue rank of the pool Gram at rcond. ----
    # Only diagonalise the full (mu_L, mu_L) pool Gram when ``mu_small == 'auto'``
    # or ``validate_ceiling`` is explicitly enabled (avoids an O(N_L^3) eigh on
    # 45k x 45k parents when an explicit integer mu_small is requested).
    requested_auto = isinstance(mu_small, str) and str(mu_small).strip().lower() == "auto"
    do_ceiling = True if (requested_auto or validate_ceiling is None) else bool(validate_ceiling)
    if do_ceiling:
        _pool_ev = pool_gram_spectrum(S_q0, mesh_xy, mu_L, linalg=linalg)
        pool_rep = _eigen_rank(_pool_ev, rcond, label="downfold pool Gram (q=0)")
        ceiling = int(pool_rep.rank_criterion)
        ceiling, _sc_pool = spectral_closure.resolve_spectral_cut(
            _pool_ev, ceiling, where="downfold pool Gram (q=0) rank ceiling",
            rcond=float(rcond), log=print_fn)
        if not _sc_pool["fired"]:
            log.info(spectral_closure.describe_clean(
                _sc_pool, where="downfold pool Gram (q=0) rank ceiling"))
    else:
        pool_rep = None
        ceiling = mu_L

    if requested_auto:
        mu_S = ceiling
        # LOUD, at selection time, before the expensive stages — because the
        # thing this warns about is invisible everywhere downstream.  Fires
        # only here; an explicit integer mu_small prints none of it.
        log.info(describe_auto_hazard(mu_S, float(rcond)))
    else:
        mu_S = int(mu_small)

    if mu_S < 1:
        raise ValueError(f"downfold: mu_small={mu_S} must be at least 1.")
    if mu_S > mu_L:
        raise ValueError(
            f"downfold: mu_small={mu_S} exceeds the parent basis "
            f"mu_L={mu_L}.  A downfold selects a SUBSET of the parent's "
            f"centroids (mode='cur'); it cannot invent new ones.  Either "
            f"lower mu_small or run the parent GW at a larger centroid set.")
    if mu_S > ceiling:
        raise ValueError(
            f"downfold: REFUSING mu_small={mu_S}.  The retained band window "
            f"holds only {ceiling} numerically independent pair-density "
            f"directions at downfold_rcond={rcond:g} — measured, on this "
            f"deck, from the eigenvalue spectrum of the q=0 pair-density "
            f"Gram over the {mu_L}-point parent set.  Asking for {mu_S} is "
            f"asking for {mu_S - ceiling} directions that are not there: "
            f"S_SS would be rank-deficient by that much and the truncated "
            f"pseudo-inverse would discard them, so the '{mu_S}-centroid "
            f"basis' would be a fiction.\n"
            f"  THREE HONEST FIXES, in order of preference:\n"
            f"   (1) set mu_small = {ceiling} (or mu_small = auto, which "
            f"does exactly that) — but note that {ceiling} is a RANK "
            f"ceiling, not an accuracy answer: it is the most this parent "
            f"can represent, and whether it is enough for your observable "
            f"is a question only a comparison against the parent can "
            f"settle;\n"
            f"   (2) widen the retained band window — the ceiling scales as "
            f"roughly nb^0.8 (RANK_PROBE §8), so it is the WINDOW that sets "
            f"it, not the number of centroids;\n"
            f"   (3) loosen downfold_rcond — and read RANK_PROBE §5 first, "
            f"because the rank moves by a factor of twelve across "
            f"1e-4..1e-10 and buying mu_S=500 on a 20-band window means "
            f"keeping directions at lambda/lambda_max = 3.5e-8.  "
            f"{R19_ANCHOR}.\n"
            f"  Do NOT reach for a ridge or a looser pivoted-Cholesky "
            f"tolerance: the selection certificate runs about 3x the "
            f"eigenvalue rank at the same nominal number, so it will happily "
            f"hand you {mu_S} points that the solve then truncates away.")

    # ---- 2. THE SELECTION.  Pivoted Cholesky, with its own refusal. -----
    select_axis = dist.require_axes(mesh_xy, dist.MESH_AXES,
                                    "downfold.select_cur_centroids")
    n_dev = dist.n_shards(mesh_xy, select_axis)
    M_pad = int(S_q0.shape[-1])
    from runtime.padding import authenticate_padded_axis
    authenticate_padded_axis(
        mu_L, M_pad, n_dev, name="downfold parent-centroid carrier")
    n_pad = M_pad - mu_L

    G_rows = _face_to_row_sharded_program(mesh_xy, select_axis)(S_q0)
    # Pads are zero and a Gram diagonal is non-negative, so the face's max is
    # the logical block's.
    d0max = float(np.asarray(gather_to_host(_diag_max_of(mesh_xy)(S_q0))))

    # ---- 2a. ORBIT MODE, WHEN THE PARENT'S SOURCE MAP IS AVAILABLE ------
    # The kernel has had this all along; the downfold used to pass ``None``
    # here and repair the damage afterwards.  ``n_keep`` in orbit mode counts
    # ORBITS, and the number of orbits that can possibly fit inside a POINT
    # budget is bounded by taking them smallest-first — so that bound is what
    # is requested from the kernel, and the delivered prefix is then truncated
    # to the budget below.  Requesting more would make the kernel's own
    # "asked for N, certified M" refusal fire on a number no user typed.
    orbit_id = orbit_sizes = None
    n_orbits_avail = None
    if sym_perm is not None:
        orbit_id = centroid_orbit_id(np.asarray(sym_perm)[:, :mu_L])
        orbit_sizes = np.bincount(orbit_id).astype(np.int64)
        n_orbits_avail = int(orbit_sizes.size)
        k_cap = int(np.searchsorted(
            np.cumsum(np.sort(orbit_sizes)), mu_S, side="right"))
        if k_cap < 1:
            raise ValueError(
                f"downfold: REFUSING mu_small={mu_S}.  The parent's centroid "
                f"set is {_orbit_census_line(orbit_sizes)}, and its SMALLEST "
                f"symmetry orbit holds {int(orbit_sizes.min())} centroids — "
                f"more than the {mu_S} points you asked for.  Selection runs "
                f"in whole orbits so that the child is storable on the q "
                f"wedge, so there is no legal set this small.  The legal "
                f"point counts at or below the ceiling {ceiling} are: "
                f"{_legal_point_counts(orbit_sizes, ceiling)}.")
        k_req = min(k_cap, n_orbits_avail)
    else:
        k_req = mu_S

    select_step = make_sharded_pivoted_cholesky_select(
        mesh_xy, M_pad, k_req, mesh_axis=select_axis, tol_rel=tol)
    active_init = None
    if n_pad:
        from common.collectives import device_put_process_local
        _act = np.ones((M_pad,), dtype=bool)
        _act[mu_L:] = False
        active_init = device_put_process_local(
            _act, NamedSharding(mesh_xy, P(select_axis)))
    orbit_id_jax = None
    if orbit_id is not None:
        from common.collectives import device_put_process_local
        # Pads get an orbit id no real candidate holds, so the orbit-kill
        # mask can never reach them — belt and braces on the active mask, and
        # the same idiom ``prune_candidates_by_pivoted_cholesky`` uses.
        _oid = np.asarray(orbit_id, dtype=np.int32)
        if n_pad:
            _oid = np.concatenate([_oid, np.full((n_pad,), -1, np.int32)])
        orbit_id_jax = device_put_process_local(
            _oid, NamedSharding(mesh_xy, P(select_axis)))
    piv, _L, rank, _d_final, _d_taken, _trR, psd_info = select_step(
        G_rows, orbit_id_jax, active_init)
    if G_rows is not S_q0 and isinstance(G_rows, jax.Array) and not G_rows.is_deleted():
        G_rows.delete()
    for _tmp in (active_init, orbit_id_jax, _L, _d_final, _d_taken, _trR):
        if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
            _tmp.delete()
    piv_h, rank_h, psd_h = jax.device_get((piv, rank, psd_info))
    piv_np = np.asarray(piv_h)
    rank = int(np.asarray(rank_h))
    psd_host = (float(np.asarray(psd_h[0])), int(np.asarray(psd_h[1])),
                int(np.asarray(psd_h[2])))

    if orbit_id is None:
        # POINT GRANULARITY — the historical path, taken when no source map
        # reached this function.  Closure is UNMEASURED, which is an absence.
        # The SAME refusal ``prune_candidates_by_pivoted_cholesky`` raises, on
        # the same kernel output.  A jitted kernel cannot raise, so it reports
        # and this refuses — LAPACK ``pstrf``'s division of labour.
        refuse_unless_select_certified(
            piv_np, int(rank), psd_host, n_keep=mu_S, M=mu_L, M_pad=M_pad,
            orbit_id=None, d0max=d0max, tol_rel=tol)
        keep_idx = np.sort(piv_np.astype(np.int64))
        mu_S_requested = mu_S
        n_orbits_kept = None
        orbit_rank = None
    else:
        keep_idx, mu_S, mu_S_requested, n_orbits_kept, orbit_rank = (
            _floor_selection_to_orbits(
                piv_np, int(rank), psd_host, mu_S=mu_S, orbit_id=orbit_id,
                orbit_sizes=orbit_sizes, k_req=k_req, mu_L=mu_L, M_pad=M_pad,
                ceiling=ceiling, d0max=d0max, tol=tol, print_fn=print_fn))

    # ---- 2b. THE CLOSURE VERDICT, MEASURED AND NOT ASSUMED. -------------
    # Orbit mode delivers a union of orbits by construction, so this is a
    # cheap re-derivation of a guaranteed property — which is exactly why it
    # is taken: the guarantee lives in another module's loop, and "the kernel
    # promises it" is the shape of claim this project measures instead of
    # inheriting.  On the point-granularity path it stays ``None``, which is
    # an ABSENCE and not a pass.
    star = None
    if sym_perm is not None:
        star = star_stability(keep_idx, sym_perm)
        log.info(star.describe())
        if not star.closed:                           # belt and braces
            raise ValueError(
                "downfold: the orbit-mode selection came back NOT "
                "orbit-closed.  Either sym_perm is not a group action on the "
                "parent's centroid table, or the orbit labels and the kernel "
                "disagree about which points share an orbit — the delivered "
                "set is the union of the picked pivots' whole orbit classes, "
                "so this cannot happen when both are about the same table.\n"
                + star.describe(indent="  "))

    # ---- 3. What the SOLVE will actually retain, at q = 0. --------------
    # AT POINT GRANULARITY, on the REALIZED set — the number that matters is
    # what the solve retains from the centroids actually carried.  In orbit
    # mode this is the only rank in this report that is comparable to μ_S:
    # ``select_rank`` counts ORBITS there, and ``point_granularity_rank``
    # exists in this tree because that confusion already shipped once (a gate
    # passed at "42 of 42 directions certified" on a file holding 1908
    # points, and the ζ back-solve then truncated ~450 modes per q).
    # S_SS[keep, keep] at q = 0 IS the transfer solve's first matrix, so the
    # solve measures it (:func:`record_kept_rank`) and nothing gathers it here.
    rep = SelectionReport(
        mu_large=mu_L, mu_small=mu_S, rcond=float(rcond), select_tol=tol,
        eigen_rank_pool=ceiling, select_rank=int(rank),
        eigen_rank_kept=None,
        pool_report=pool_rep, kept_report=None,
        requested_auto=requested_auto, star=star,
        mu_small_requested=int(mu_S_requested),
        n_orbits_kept=n_orbits_kept, n_orbits_pool=n_orbits_avail,
        orbit_sizes=(None if orbit_sizes is None
                     else tuple(int(v) for v in orbit_sizes)),
        orbit_rank=orbit_rank)
    return keep_idx, rep


# ---------------------------------------------------------------------------
# D2b — THE COVARIANCE CONDITION: can the CHILD be stored on the q wedge?
# ---------------------------------------------------------------------------
#
# THE ARGUMENT, ONCE, BECAUSE EVERYTHING BELOW IS ITS EXECUTABLE FORM.
#
# ``symmetry_maps.unfold_isdf_operator`` expands a wedge tensor as
#
#     A_full[q, μ', ν'] = exp(2πi q_irr · (L_{s,μ'} − L_{s,ν'}))
#                         · A_ibz[i(q), α_s(μ'), α_s(ν')]
#
# with ``i = irr_idx[q]``, ``s = sym_idx[q]``.  Write that as a congruence by
# the MONOMIAL matrix
#
#     U_s[μ', μ] = exp(2πi q_irr · L_{s,μ'}) · δ(μ, α_s(μ'))
#
# so that ``A_full[q] = U_s A_ibz[i] U_s†`` — a permutation with a unit-modulus
# diagonal, hence unitary, and the unfold is exactly a change of basis.
#
# THE DOWNFOLD IS q-DIAGONAL.  ``T[q] = S_SS[q]⁻¹ S_cross[q]`` uses no other q,
# and the congruence ``A_S[q] = T[q] A_L[q] T[q]†`` is per-q.  So a downfold
# restricted to the wedge produces, at every wedge q, THE SAME MATRIX the
# full-BZ downfold produces at that q.  Nothing about symmetry is needed for
# that; it is the reason the wedge run is a restriction and not an
# approximation, and it is what makes ζ-on-the-wedge transport (downfold_run)
# a slice rather than an unfold.
#
# WHERE SYMMETRY *IS* NEEDED is the CHILD's own storage.  Reading the child
# back applies the child's tables, ``A_S,full[q] = U^S_s A_S,ibz[i] U^S_s†``,
# and that reproduces the full-BZ downfold iff
#
#     T[q] = U^S_s · T[i(q)] · (U^L_s)†                    (COVARIANCE)
#
# Both Grams inherit the parent's covariance (``S_LL,full[q] = U^L_s
# S_LL,ibz[i] U^L_s†`` — it is a two-point object in the centroid basis at q,
# the same class as V and W), and ``S_cross = S_LL[keep, :]``,
# ``S_SS = S_LL[keep, keep]``.  Restricting rows to ``keep`` commutes with
# ``U^L_s`` — which is the ONLY step that is not automatic — precisely when
#
#     α_s(keep) = keep  for every op s                     (ORBIT CLOSURE)
#
# because ``U^L_s`` sources row μ' from row α_s(μ'): if some α_s(μ') for
# μ' ∈ keep lands outside keep, the small basis at q is a DIFFERENT subset of
# the parent than the small basis at i(q), there is no ``U^S_s``, and the
# child has no unfold tables to be read with.
#
# SO IT IS ONE CONDITION, ON ONE OBJECT: the kept centroid set must be
# orbit-closed under the SAME permutation the parent's wedge storage already
# rests on.  :func:`star_stability` measures it, :func:`orbit_complete_keep`
# repairs it, :func:`child_unfold_tables` builds the ``U^S`` the repair makes
# available.  MEASURED, 2026-08-10, and it does NOT hold as it stands: a
# generic ``mu_S`` cuts through an orbit, so a downfold is NOT wedge-storable
# by default, and this is the seam that says so instead of the child being
# written and read back as a permutation of the wrong centroids.
#
# HOW BADLY IT FAILS WAS ALSO MEASURED, AND THE FIRST ANSWER WAS WRONG.  This
# block used to add that "the pivoted-Cholesky pivot order fills orbits
# greedily but stops at exactly ``mu_S``", inferred from a synthetic 8-orbit ×
# 6 group where 7 of 46 admissible ``mu_S`` came back closed (≈15 %).  That
# consolation is REFUTED on a production centroid set — ``si_bse_debug``,
# μ_L = 480, 96 ops (48 spatial + TRS), ``downfold_rcond = 1.1e-6``, ceiling
# 185, every admissible ``mu_S`` closure-tested against the parent's own
# stored ``sym_perm`` with the shipping pivot order:
#
#     real-deck orbit-closure rate = 0 of 185 = 0.0000
#
# Not one.  At the production selection ``mu_small = auto → μ_S = 185``, 94 of
# the 96 ops violate and completion adds 295 centroids — μ_S 185 → 480, THE
# ENTIRE PARENT BASIS, which is the same thing as not downfolding at all.
# Over the open ``mu_S`` the inflation runs min 35, median 323, max 387.  The
# 480-point set is 11 orbits (two of 24, nine of 48), so the only closed sizes
# under the ceiling are the seven multiples of 24 and the pivot order lands on
# none of them.  The synthetic held only because q = 0 gives every member of
# an orbit the same Schur diagonal and the tie-break was index order; on a
# real Gram the tie-break interleaves the orbits instead, and by μ_S = 185 the
# kept set already touches all eleven.  Numbers and evidence paths:
# ``tests/known_failures/2026-08-10-downfold-qirr-star-stability.md``.
#
# AND THAT IS WHY COMPLETION IS NO LONGER ON THE SELECTION PATH.  The owner
# ruled on 2026-08-10: the user states ``mu_small`` in POINTS and the selection
# realizes the largest union of whole orbits that does not EXCEED it.  Picking
# orbits instead of repairing points makes closure structural — the selection
# does not go wrong, so there is nothing to complete — and it turns the 185 →
# 480 blow-up above into 185 → 168, a set the ceiling admits by construction.
# :func:`orbit_complete_keep` and :func:`star_stability` remain, the first as an
# offline instrument for a set that came from somewhere else and the second as
# the verdict :func:`select_cur_centroids` still takes on what it delivered.


@dataclass(frozen=True)
class StarStability:
    """Is ``keep_idx`` orbit-closed — i.e. is the child wedge-storable?

    ``closed`` is the verdict.  The rest is what a refusal or a report wants
    and would otherwise recompute: which ops break it, how far outside the
    kept set their images land, and how many centroids orbit completion
    would have to add.  A bool cannot distinguish "one op, one stray
    centroid" from "no orbit is complete", and those want different fixes.
    """

    closed: bool
    n_sym: int
    n_keep: int
    #: op indices s with ``α_s(keep) ⊄ keep``, ascending.
    violating_ops: tuple[int, ...]
    #: parent centroid indices that orbit completion would add.
    missing: np.ndarray
    #: ``len(keep) + len(missing)`` — μ_S after completion.
    n_keep_closed: int

    def describe(self, indent="  ") -> str:
        head = (f"{indent}[downfold/star] kept centroid set is "
                f"{'ORBIT-CLOSED' if self.closed else 'NOT orbit-closed'} "
                f"under {self.n_sym} ops ({self.n_keep} centroids)")
        if self.closed:
            return head + " — the child is wedge-storable."
        return "\n".join([
            head + f" — {len(self.violating_ops)}/{self.n_sym} ops send a "
            f"kept centroid outside the kept set.",
            f"{indent}[downfold/star] the child therefore has NO unfold "
            f"tables: at a full-BZ q the small basis would be a different "
            f"subset of the parent than at its wedge parent q, so a wedge "
            f"child would read back as a permutation of the WRONG "
            f"centroids — silently, because the shapes agree.",
            f"{indent}[downfold/star] orbit completion would add "
            f"{int(self.missing.size)} centroids (mu_S "
            f"{self.n_keep} -> {self.n_keep_closed}).  READ THAT NUMBER; do "
            f"not assume it is small.  This line used to promise the cost "
            f"was 'the tail of the one orbit mu_S stopped inside, not a "
            f"factor of the group order' — that was inferred from a "
            f"synthetic (7 of 46 mu_S closed) and is REFUTED on a "
            f"production centroid set: si_bse_debug, mu_L=480, 96 ops, "
            f"ceiling 185, 2026-08-10 — 0 of 185 admissible mu_S closed, "
            f"94/96 ops violating at mu_S=185, and completion there took "
            f"mu_S 185 -> 480, the ENTIRE parent basis.  The synthetic held "
            f"only because q=0 gives an orbit one Schur diagonal and the "
            f"tie-break was index order; on a real Gram the pivot order "
            f"interleaves the orbits.  See tests/known_failures/"
            f"2026-08-10-downfold-qirr-star-stability.md.",
        ])


def star_stability(keep_idx, sym_perm) -> StarStability:
    """MEASURE the covariance condition.  Never assume it.

    ``sym_perm`` is the parent's ``(n_sym, n_rmu)`` centroid source map —
    the same table its wedge tensors were stored against.  Rows beyond the
    spatial half (the TRS-augmented ones) duplicate the first half and are
    included as given, because the condition is about the SET of images and
    a duplicate row cannot change it.

    Cheap: a gather and a set comparison per op, on μ-sized integers.
    """
    keep = np.unique(np.asarray(keep_idx, dtype=np.int64))
    perm = np.asarray(sym_perm, dtype=np.int64)
    if np.any(perm < 0):
        raise ValueError("downfold requires every centroid action; unavailable rows are unsupported")
    if perm.ndim != 2:
        raise ValueError(
            f"downfold.star_stability: sym_perm must be (n_sym, n_rmu); got "
            f"shape {perm.shape}.")
    if keep.size and int(keep.max()) >= int(perm.shape[1]):
        raise ValueError(
            f"downfold.star_stability: keep_idx reaches "
            f"{int(keep.max())} but sym_perm describes only "
            f"{int(perm.shape[1])} centroids.  The selection and the "
            f"permutation are not about the same centroid table.")
    kset = set(int(v) for v in keep)
    bad, missing = [], set()
    for s in range(int(perm.shape[0])):
        img = set(int(v) for v in perm[s, keep])
        if img != kset:
            bad.append(s)
            missing |= (img - kset)
    miss = np.array(sorted(missing), dtype=np.int64)
    return StarStability(
        closed=not bad, n_sym=int(perm.shape[0]), n_keep=int(keep.size),
        violating_ops=tuple(bad), missing=miss,
        n_keep_closed=int(keep.size + miss.size))


def orbit_complete_keep(keep_idx, sym_perm) -> np.ndarray:
    """The smallest orbit-CLOSED superset of ``keep_idx``.

    Repeated image-taking to a fixed point — the orbit closure of the kept
    set under the group the rows of ``sym_perm`` generate.  Adding centroids
    is the only admissible repair: DROPPING the offenders instead would
    shrink the retained subspace below what the selection certified, which
    is the one thing the rank refusal exists to prevent.

    THIS CHANGES μ_S, and the caller must treat the returned length as the
    authority rather than the number the user typed — the same
    window-authority pattern as ``build_conduction_stacks``.  THE INCREASE IS
    NOT IN PRACTICE SMALL: this docstring used to say it was "the tail of a
    single orbit, because the pivot order fills orbits greedily", and that
    was measured false on ``si_bse_debug`` — completion there takes μ_S from
    185 to 480, the whole parent basis (see the block above).  The only bound
    that survives is the trivial one, μ_L, so a caller that wires this in
    must re-take the rank certificate and the ``auto`` ceiling on the
    completed set rather than assuming the selection it started from is
    still the operative one.

    **NOT ON THE SELECTION PATH ANY MORE.**  :func:`select_cur_centroids`
    picks whole orbits and FLOORS to the user's point budget (owner ruling,
    2026-08-10), so the set it delivers is closed and there is nothing to
    complete.  This stays for the offline case — a keep set that arrived from
    somewhere else, an archaeology question about an existing child — and for
    the cells that measure what completion would have cost.
    """
    perm = np.asarray(sym_perm, dtype=np.int64)
    if np.any(perm < 0):
        raise ValueError("downfold requires every centroid action; unavailable rows are unsupported")
    cur = set(int(v) for v in np.asarray(keep_idx, dtype=np.int64))
    while True:
        idx = np.fromiter(cur, dtype=np.int64, count=len(cur))
        nxt = set(cur)
        for s in range(int(perm.shape[0])):
            nxt |= set(int(v) for v in perm[s, idx])
        if nxt == cur:
            return np.array(sorted(cur), dtype=np.int64)
        cur = nxt


def child_unfold_tables(keep_idx, sym_perm, L_table):
    """The CHILD's ``(sym_perm, L_table)`` — ``U^S`` from ``U^L``.

    ``child_perm[s, j] = position in keep of α_s(keep[j])`` and
    ``child_L[s, j] = L_table[s, keep[j]]``, which is the statement
    ``keep[α^S_s(j)] = α_s(keep[j])`` — the child's monomial is the parent's
    restricted to the kept rows, with the SAME lattice wraps, so the phase
    the child's unfold applies is the phase the parent's would have applied
    to those centroids.  Deriving the wraps any other way would be a second
    answer to a question the parent already answered.

    REFUSES on a set that is not orbit-closed, by name, because that is the
    condition under which ``position in keep`` has no value to return.
    """
    keep = np.unique(np.asarray(keep_idx, dtype=np.int64))
    perm = np.asarray(sym_perm, dtype=np.int64)
    L = np.asarray(L_table)
    stab = star_stability(keep, perm)
    if not stab.closed:
        raise ValueError(
            "downfold.child_unfold_tables: REFUSING — " + stab.describe(
                indent="").replace("\n", "\n  "))
    pos = np.full(int(perm.shape[1]), -1, dtype=np.int64)
    pos[keep] = np.arange(keep.size, dtype=np.int64)
    child_perm = pos[perm[:, keep]]
    if int(child_perm.min()) < 0:                       # pragma: no cover
        raise AssertionError(
            "downfold.child_unfold_tables: an image escaped the kept set "
            "after star_stability certified closure.")
    return child_perm, L[:, keep]


@lru_cache(maxsize=None)
def _slice_centroids_program(mesh_xy, axis: int, spec: P, pad_to: int):
    """Cached sharded-axis gather for :func:`slice_psi_to_centroids`."""
    from common.staged_reshard import permute_sharded_axis
    out_sh = NamedSharding(mesh_xy, spec)

    @partial(jax.jit, out_shardings=out_sh)
    def _select(a, indices):
        return permute_sharded_axis(a, axis, indices, mesh_xy, spec, pad_to=pad_to)

    return _select


def slice_psi_to_centroids(psi_X, psi_Y, keep_idx, mu_small_pad, mesh_xy):
    """``(ψ^S_X, ψ^S_Y)`` — the small basis's coefficients, by column slice.

    "Wavefunction coefficients redefined on a smaller centroid set" costs a
    slice, and that is the whole reason the CUR route is worth its
    Eckart–Young gap.  The extent is zero-padded to ``mu_small_pad`` (the
    device-count-legal μ extent) exactly as the ISDF fit's ``n_rmu_padded``
    contract does: a ZERO ψ row contributes a zero pair density, hence a
    zero row and column of every Gram, hence a zero eigenvalue that the
    truncation drops — the pad is inert, not merely harmless.
    """
    keep = np.asarray(keep_idx, dtype=np.int32)
    n_keep = int(keep.shape[0])
    pad = int(mu_small_pad) - n_keep
    if pad < 0:
        raise ValueError(
            f"downfold: mu_small_pad={mu_small_pad} is below the kept count "
            f"{n_keep}; the pad must round UP.  A device-grid round-DOWN "
            f"would make the retained subspace depend on the mesh, which is "
            f"the defect rank_criterion.RankReport.violations() reports.")

    def _select(a, axis, name, spec):
        # Append one zero to each owned mu block. It supplies inert output
        # padding even when the parent's physical mu count already tiles.
        local = int(a.shape[axis]) // int(mesh_xy.shape[name])
        indices = np.pad((keep // local) * (local + 1) + keep % local,
                         (0, pad), constant_values=local)
        return _slice_centroids_program(mesh_xy, axis, spec, local + 1)(
            a, jnp.asarray(indices, dtype=jnp.int32))

    return (_select(psi_X, 1, "x", P(None, "x", None, None)),
            _select(psi_Y, 3, "y", P(None, None, None, "y")))


def slice_psi_chunk_y(psi_nmu_chunk, keep_idx, mu_small_pad: int, mesh_xy):
    """Slice a 2D face ``(nk_p, nb_c, ns, mu_L_pad)`` at ``P(None, 'x', None, 'y')`` along ``mu``."""
    keep = np.asarray(keep_idx, dtype=np.int32)
    n_keep = int(keep.shape[0])
    pad = int(mu_small_pad) - n_keep
    if pad < 0:
        raise ValueError(
            f"downfold: mu_small_pad={mu_small_pad} is below kept count {n_keep}")
    local = int(psi_nmu_chunk.shape[3]) // int(mesh_xy.shape["y"])
    indices = np.pad(
        (keep // local) * (local + 1) + keep % local,
        (0, pad),
        constant_values=local,
    )
    from common.collectives import device_put_process_local
    idx_dev = device_put_process_local(
        np.asarray(indices, dtype=np.int32), NamedSharding(mesh_xy, P()))
    return _slice_centroids_program(
        mesh_xy, 3, P(None, "x", None, "y"), local + 1)(psi_nmu_chunk, idx_dev)


# ---------------------------------------------------------------------------
# D3 — the transfer solve
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _distributed_transfer_kernel(mesh_xy, axes):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    ax_x, ax_y = axes
    face = NamedSharding(mesh_xy, P(None, ax_x, ax_y))

    @cuda_lhs_jit(mesh_xy, out_shardings=face)
    def _apply(V, w_inv, cross):
        y = panel_matmul(V, cross, mesh=mesh_xy, panel_bytes=TILE_BYTES, transa="C")
        return panel_matmul(V, y, mesh=mesh_xy, panel_bytes=TILE_BYTES, weights=w_inv)

    return _apply


@lru_cache(maxsize=8)
def _replicated_transfer_kernel(mesh_xy):
    rep = NamedSharding(mesh_xy, P(None, None, None))

    @partial(jax.jit, out_shardings=rep)
    def _apply(V, w_inv, cross):
        y = jnp.einsum("qij,qik->qjk", jnp.conj(V), cross, optimize=True)
        return jnp.einsum("qij,qj,qjk->qik", V, w_inv, y, optimize=True)

    return _apply


def build_transfer(S_SS, S_cross, mesh_xy, *, rcond: float,
                   axes=("x", "y"), print_fn=print, announce: bool = True,
                   batched_route: str = "auto", linalg: str | None = None):
    """``T = S_SS⁺ S_cross`` on one q tile — the rank-truncated transfer.

    Unified onto ``distrib_la.plan("eigh", ...)`` and 2-D ``panel_matmul``
    wrapped in ``cuda_lhs_jit`` so ``T`` remains strictly 2-D sharded at
    ``P(None,'x','y')`` (O(1/P) per rank, zero O(sqrt(P)) 1-D resharding).
    Passing ``linalg='distributed'`` (or legacy ``batched_route='face'``)
    forces whole-mesh distributed eigensolves; ``linalg='local'`` routes
    through ``backend='off'`` + ``batched_route='batch_reshard'``.  Returns
    ``(T_xy, T_xy, per_q_reports, ev)`` to preserve the legacy 4-tuple caller
    contract with zero duplicate buffer.
    """
    import os
    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la import ensure_sharding, plan as linalg_plan

    ax_x, ax_y = axes
    if not (0.0 < float(rcond) < 1.0):
        raise ValueError(
            f"downfold_rcond must lie in (0, 1); got {rcond!r}.")

    px, py = int(mesh_xy.shape[ax_x]), int(mesh_xy.shape[ax_y])
    n_mu_s, n_mu_l = int(S_SS.shape[-1]), int(S_cross.shape[-1])
    eigh_face_ok = (ax_x == "x" and ax_y == "y" and px == py and n_mu_s % px == 0)
    face_ok = (eigh_face_ok and n_mu_l % py == 0)
    face = NamedSharding(mesh_xy, P(None, ax_x, ax_y))
    rep3 = NamedSharding(mesh_xy, P(None, None, None))
    gram = ensure_sharding(S_SS, face if eigh_face_ok else rep3)
    plan_backend, plan_route, plan_room = _resolve_eigh_policy(
        linalg, batched_route, eigh_face_ok=eigh_face_ok,
        room_label="downfold S_SS eigh",
    )
    w, V = linalg_plan(
        "eigh", mesh_xy, backend=plan_backend, n=n_mu_s,
        batched_route=plan_route,
        budget_bytes=plan_room,
    ).batched(gram)
    ev = np.asarray(gather_to_host(w), dtype=np.float64)
    if isinstance(w, jax.Array) and not w.is_deleted():
        w.delete()
    if not np.all(np.isfinite(ev)):
        if V is not S_SS and isinstance(V, jax.Array) and not V.is_deleted():
            V.delete()
        n_bad = int(np.sum(~np.isfinite(ev)))
        raise ValueError(
            f"GATE downfold_nonfinite: got: {n_bad}/{ev.size} non-finite eigenvalues "
            "from build_transfer S_SS eigh (distrib_la); want: all finite float64 eigenvalues; "
            "why: NaN/Inf eigenvalues would silently poison the rank-truncated transfer T_q; "
            "fix: verify S_SS inputs and solver stability (try linalg = local or check WFN)."
        )
    reports = [rank_criterion.rank_report(
        ev[q], rcond, label=f"downfold S_SS q={q}", quantity="eigenvalues",
        n_rows=n_mu_s) for q in range(int(ev.shape[0]))]
    if announce:
        announce_ranks(reports, rcond, n_mu_s, print_fn, ev=ev)

    # Host-side spectral closure & conditioning from already-gathered ev (a few KB),
    # eliminating 7+ eager GPU ops and a second D2H sync per q.
    lmax_h = np.max(ev, axis=-1)
    keep0 = ev > (float(rcond) * lmax_h[..., None])
    keep_h, sc_pre, sc_post = _host_close_keep_mask(
        ev, keep0, rtol=spectral_closure.DEFAULT_RTOL,
    )
    ranks = sc_post
    if int(ranks.min()) == 0:
        if V is not S_SS and isinstance(V, jax.Array) and not V.is_deleted():
            V.delete()
        raise ValueError(
            f"zeta_projection: rcond={rcond:g} retained ZERO directions at "
            f"some q — either the threshold is above λ_max (lower rcond), or "
            f"the spectral-closure guard dropped a degenerate block that "
            f"reached λ_max, which leaves nothing above the cut.")
    lminkeep_h = np.min(np.where(keep_h, ev, np.inf), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = lmax_h / lminkeep_h
    _slack = float(np.max(
        (1.0 + spectral_closure.DEFAULT_RTOL) ** np.maximum(sc_post - sc_pre, 0)))
    cap = (1.0 / float(rcond)) * _slack * (1.0 + 1e-9)
    worst_k = float(np.max(kappa)) if kappa.size else float("nan")
    if not np.isfinite(worst_k) or worst_k > cap:
        if V is not S_SS and isinstance(V, jax.Array) and not V.is_deleted():
            V.delete()
        raise ValueError(
            f"zeta_projection: achieved amplification "
            f"{worst_k:.3e} exceeds the cap "
            f"{1.0/float(rcond):.3e} the rcond={rcond:g} truncation was "
            f"supposed to enforce (closure slack {_slack:.6f}) — the retained "
            f"set is not the one the criterion selected.")
    _bound_q = ranks < n_mu_s
    if bool(np.any(_bound_q)):
        _w_dropped = np.max(np.where(_bound_q, n_mu_s - ranks, 0))
        rank_criterion.certify_numbers(
            kappa_eff=float(np.max(np.where(_bound_q, kappa, -np.inf))),
            n_dropped=int(_w_dropped), n_total=n_mu_s,
            discarded_weight=0.0,
            kappa_certified=rank_criterion.KAPPA_CERTIFIED_GRAM,
            quantity="eigenvalues of G_S",
            site="zeta_projection rank-truncated transfer",
            mode=os.environ.get(rank_criterion.POLICY_MODE_ENV),
            cause=(f"the small ζ basis is over-complete on the G-sphere: "
                   f"μ_S={n_mu_s} with a retained rank as low as "
                   f"{int(ranks.min())}, and the retained block runs down to "
                   f"the rcond={rcond:g} cut."),
            fix=("lower μ_S (the small basis is smaller than it looks), or "
                 "raise rcond back onto the certified plateau."),
            log=lambda *a, **k: None)
    w_inv_h = np.where(keep_h, 1.0 / np.where(keep_h, ev, 1.0), 0.0).astype(np.float64)
    w_inv = device_put_process_local(w_inv_h, NamedSharding(mesh_xy, P(None, None)))
    if face_ok:
        T_xy = _distributed_transfer_kernel(mesh_xy, axes)(
            ensure_sharding(V, face), w_inv, ensure_sharding(S_cross, face))
    else:
        T_xy = _replicated_transfer_kernel(mesh_xy)(
            ensure_sharding(V, rep3), w_inv, ensure_sharding(S_cross, rep3))
    w_inv.delete()
    if V is not S_SS and isinstance(V, jax.Array) and not V.is_deleted():
        V.delete()
    return T_xy, T_xy, reports, ev


def record_kept_rank(sel, report) -> None:
    """Fill ``sel``'s kept-block certificate from the solve's q = 0 report.

    ``S_SS[keep, keep]`` at q = 0 is the first matrix the transfer solve
    factors, so its rank at ``downfold_rcond`` is read off the solve instead
    of being gathered and solved a second time at selection.
    """
    sel.kept_report = report
    sel.eigen_rank_kept = int(report.rank_criterion)


def announce_ranks(reports, rcond, mu_s_pad, print_fn, *, ev=None) -> None:
    ranks = np.array([r.rank_criterion for r in reports], dtype=np.int64)
    kap = np.array([r.kappa_eff if r.kappa_eff is not None else np.nan
                    for r in reports])
    marg = np.array([r.overcomplete_margin for r in reports])
    log.info(
        f"  [downfold/solve] rank-truncated transfer at "
        f"rcond={rcond:g}: retained rank of S_SS per q "
        f"min/median/max = {ranks.min()}/{int(np.median(ranks))}/"
        f"{ranks.max()} of mu_S_padded={mu_s_pad} over {len(reports)} q.")
    log.info(
        f"  [downfold/solve] achieved amplification kappa_eff max "
        f"{np.nanmax(kap):.3e} against the cap 1/rcond="
        f"{1.0 / float(rcond):.3e}; overcomplete margin (loosen rcond by "
        f"1e-4) max +{100.0 * np.max(marg):.1f}%.  {R19_ANCHOR} — a LARGE "
        f"margin means the cut is load-bearing and rcond must NOT be "
        f"loosened on this run.")
    viol = {q: r.violations() for q, r in enumerate(reports) if r.violations()}
    if viol:
        for q, vs in list(viol.items())[:4]:
            for v in vs:
                log.info(f"  [downfold/solve]   ** VIOLATION q={q}: {v}")

    # The closure verdict, RESTATED HERE.  ``build_transfer`` suppresses
    # ``least_squares_transfer``'s own log line and prints this report
    # instead, so without this the guard would fire inside the solve and the
    # downfold's authoritative report would say nothing about it — which is
    # precisely the "one seam only whispered" failure ``band_degeneracy``
    # names in its own ``check_band_window`` docstring.  The solve is where
    # the snap is APPLIED; this is where the downfold admits it happened.
    if ev is None:
        return
    infos = [spectral_closure.cluster_at_cut(ev[q], int(ranks[q]))
             for q in range(len(reports))]
    fired = [q for q, i in enumerate(infos) if i["fired"]]
    if fired:
        worst = max(fired,
                    key=lambda q: abs(infos[q]["n_keep_closed"]
                                      - infos[q]["n_keep"]))
        w = infos[worst]
        log.info(
            f"  *** [downfold/solve] SPECTRAL CLOSURE: the rank cut falls "
            f"inside a degenerate block of S_SS on {len(fired)} of "
            f"{len(reports)} q.  Worst q={worst}: rank {w['n_keep']} -> "
            f"{w['n_keep_closed']}, block of {len(w['members'])} eigenvalues "
            f"spanning {w['span_rel']:.3e} relative.  A cut through a "
            f"degenerate block makes the retained span a round-off-chosen "
            f"slice of an eigenspace, so W_S projects onto a different "
            f"subspace at q than at Sq (``common/spectral_closure`` drops "
            f"the block). ***")
    else:
        log.info(
            f"  [downfold/solve] spectral closure: the cut falls in a gap on "
            f"all {len(reports)} q at rtol {spectral_closure.DEFAULT_RTOL:.1e} "
            f"(min relative gap over q "
            f"{min(i['gap_rel'] for i in infos):.3e}; noise floor eps/rcond = "
            f"{spectral_closure.degeneracy_noise_rtol(rcond):.2e}) — no "
            f"degenerate block is cut.")


# ---------------------------------------------------------------------------
# D4 — the congruence, and the vector that rides along with it
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _face_congruence_kernel(mesh_xy, axes):
    """2-D ``A_S = T A_L T†`` via ``panel_matmul`` wrapped in ``cuda_lhs_jit``."""
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    ax_x, ax_y = axes
    face = NamedSharding(mesh_xy, P(None, ax_x, ax_y))

    @cuda_lhs_jit(mesh_xy, out_shardings=face)
    def _apply(A_L, T_xy):
        tmp = panel_matmul(A_L, T_xy, mesh=mesh_xy, panel_bytes=TILE_BYTES, transb="C")
        return panel_matmul(T_xy, tmp, mesh=mesh_xy, panel_bytes=TILE_BYTES)

    return _apply


@lru_cache(maxsize=8)
def _replicated_congruence_kernel(mesh_xy):
    rep = NamedSharding(mesh_xy, P(None, None, None))

    @partial(jax.jit, out_shardings=rep)
    def _apply(A_L, T_xy):
        tmp = jnp.einsum("qkl,qjl->qkj", A_L, jnp.conj(T_xy), optimize=True)
        return jnp.einsum("qik,qkj->qij", T_xy, tmp, optimize=True)

    return _apply


@lru_cache(maxsize=None)
def congruence(mesh_xy, *, axes=("x", "y")):
    """``(operands, project)``: ``A_S = T A_L T†`` for every linear object.

    Contracts 2-D ``T_xy`` (``P(None,'x','y')``) directly with ``panel_matmul``
    under ``cuda_lhs_jit`` (O(1/P) per rank, zero O(sqrt(P)) 1-D resharding)
    on square divisible meshes, with a small replicated einsum fallback on
    non-divisible or non-square meshes.
    """
    from distrib_la import ensure_sharding
    ax_x, ax_y = axes
    px, py = int(mesh_xy.shape[ax_x]), int(mesh_xy.shape[ax_y])
    face = NamedSharding(mesh_xy, P(None, ax_x, ax_y))
    rep3 = NamedSharding(mesh_xy, P(None, None, None))
    face_project = _face_congruence_kernel(mesh_xy, tuple(axes))
    rep_project = _replicated_congruence_kernel(mesh_xy)

    def _operands(a, b):
        if (ax_x == "x" and ax_y == "y" and px == py
                and int(a.shape[-2]) % px == 0 and int(a.shape[-1]) % py == 0):
            return (ensure_sharding(a, face),)
        return (ensure_sharding(a, rep3), None)

    def _project(A_L, *ops):
        if len(ops) == 1:
            return face_project(ensure_sharding(A_L, face), ops[0])
        return rep_project(ensure_sharding(A_L, rep3), ops[0])

    return _operands, _project


@lru_cache(maxsize=16)
def _transform_head_vector_program(mesh_xy, axes=("x", "y")):
    """Cached JIT for 2-D sharded ``g0_S = conj(T[q]) @ g0_L`` (zero all-gather)."""
    from jax import shard_map
    from common.collectives import to_transpose_partner

    ax_x, ax_y = axes
    px = int(mesh_xy.shape[ax_x])
    t_sh = NamedSharding(mesh_xy, P(None, ax_x, ax_y))
    g_sh = NamedSharding(mesh_xy, P(ax_y))
    q_sh = NamedSharding(mesh_xy, P())

    def _local(t_stack, g_loc, q_idx):
        from lxkit import ordered_psum
        t_loc = jax.lax.dynamic_slice_in_dim(t_stack, q_idx, 1, axis=0)[0]
        part = jnp.einsum("mn,n->m", jnp.conj(t_loc), g_loc)
        out_x = ordered_psum(part, ax_y)
        return to_transpose_partner(out_x, px)

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, ax_x, ax_y), P(ax_y), P()),
        out_specs=P(ax_y),
        check_vma=False,
    )

    @partial(jax.jit, out_shardings=g_sh)
    def _apply(T_x, g0_L, q_idx):
        T_c = jax.lax.with_sharding_constraint(T_x, t_sh)
        g_c = jax.lax.with_sharding_constraint(g0_L, g_sh)
        q_c = jax.lax.with_sharding_constraint(q_idx, q_sh)
        return sm(T_c, g_c, q_c)

    return _apply


@lru_cache(maxsize=16)
def _transform_head_vector_replicated_program(mesh_xy, axes=("x", "y"), shard_out: bool = False):
    """Cached JIT fallback for ``g0_S = conj(T[q]) @ g0_L`` on non-divisible/non-square meshes."""
    _, ax_y = axes
    rep3 = NamedSharding(mesh_xy, P(None, None, None))
    rep1 = NamedSharding(mesh_xy, P(None))
    out_sh = NamedSharding(mesh_xy, P(ax_y) if shard_out else P(None))

    @partial(jax.jit, out_shardings=out_sh)
    def _apply(T_x, g0_L, q_idx):
        T_c = jax.lax.with_sharding_constraint(T_x, rep3)
        g_c = jax.lax.with_sharding_constraint(g0_L, rep1)
        T_q = jax.lax.dynamic_slice_in_dim(T_c, q_idx, 1, axis=0)[0]
        return jnp.einsum("mn,n->m", jnp.conj(T_q), g_c, optimize=True)

    return _apply


def transform_head_vector(g0_L, T_x, q_index: int, mesh_xy, *,
                          axes=("x", "y")):
    """``g0_S = conj(T[q]) · g0_L`` keeping ``T[q]`` 2-D sharded ``P(x, y)`` (zero all-gather)."""
    from common.collectives import device_put_process_local

    ax_x, ax_y = axes
    px, py = int(mesh_xy.shape[ax_x]), int(mesh_xy.shape[ax_y])
    if isinstance(q_index, jax.core.Tracer):
        q_arg = jnp.asarray(q_index, dtype=jnp.int32)
    else:
        nq = int(T_x.shape[0])
        qi = int(q_index)
        if qi < 0:
            qi += nq
        if not (0 <= qi < nq):
            raise IndexError(f"transform_head_vector: q_index={q_index} out of [0, {nq})")
        q_arg = device_put_process_local(np.int32(qi), NamedSharding(mesh_xy, P()))
    if (ax_x == "x" and ax_y == "y" and px == py
            and int(T_x.shape[1]) % px == 0 and int(T_x.shape[2]) % py == 0):
        return _transform_head_vector_program(mesh_xy, tuple(axes))(T_x, g0_L, q_arg)
    shard_out = (int(T_x.shape[1]) % py == 0)
    return _transform_head_vector_replicated_program(
        mesh_xy, tuple(axes), shard_out=shard_out
    )(T_x, g0_L, q_arg)


@lru_cache(maxsize=16)
def _transform_lr_q_program(mesh_xy):
    """Cached 2D sharded ``Ft_S = Ft_L @ T_q^H`` returning ``P(None, None, ('x', 'y'))``."""
    from jax import shard_map

    py = int(mesh_xy.shape["y"])

    def _local(ft_l_y, t_xy):
        from lxkit import ordered_psum
        # ft_l_y: (1, n_L, mu_L / py), t_xy: (1, mu_S / px, mu_L / py)
        part = jnp.einsum("qal,qsl->qas", ft_l_y, jnp.conj(t_xy))
        ft_s_x = ordered_psum(part, "y")  # (1, n_L, mu_S / px), replicated along y
        sub = int(ft_s_x.shape[2]) // py
        return jax.lax.dynamic_slice_in_dim(
            ft_s_x, jax.lax.axis_index("y") * sub, sub, axis=2)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, None, "y"), P(None, "x", "y")),
        out_specs=P(None, None, ("x", "y")),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, None, ("x", "y"))))


def transform_lr_q_slice(Ft_L_q, T_q, mesh_xy):
    """Transport 1-q ``W0_lr/Ft`` row: ``Ft_S_q = Ft_L_q @ T_q^H`` (zero all-gather)."""
    py = int(mesh_xy.shape["y"])
    px = int(mesh_xy.shape["x"])
    mu_s = int(T_q.shape[1])
    mu_l = int(T_q.shape[2])
    if mu_s % (px * py) == 0 and mu_l % py == 0:
        from distrib_la import ensure_sharding
        ft_y = ensure_sharding(Ft_L_q, NamedSharding(mesh_xy, P(None, None, "y")))
        t_xy = ensure_sharding(T_q, NamedSharding(mesh_xy, P(None, "x", "y")))
        return _transform_lr_q_program(mesh_xy)(ft_y, t_xy)
    out = jnp.einsum("qal,qsl->qas", Ft_L_q, jnp.conj(T_q), optimize=True)
    return jax.lax.with_sharding_constraint(
        out, NamedSharding(mesh_xy, P(None, None, ("x", "y") if mu_s % (px * py) == 0 else None)))


@lru_cache(maxsize=16)
def _wing_gram_and_rhs_program(mesh_xy):
    """Build ``M_SS = T_0 T_0^H``, ``y_L = L_L T_0^H``, ``y_R = T_0 R_L`` fully 2D sharded."""
    from jax import shard_map
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES

    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _rhs_local(t_xy, l_y, r_y):
        from lxkit import ordered_psum
        # t_xy: (1, mu_S/px, mu_L/py), l_y: (3, mu_L/py), r_y: (mu_L/py, 3)
        t0 = t_xy[0]
        yl_x = ordered_psum(jnp.einsum("al,sl->as", l_y, jnp.conj(t0)), "y")
        yr_x = ordered_psum(jnp.einsum("sl,la->sa", t0, r_y), "y")
        return yl_x, yr_x

    rhs_sm = shard_map(
        _rhs_local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(None, "y"), P("y", None)),
        out_specs=(P(None, "x"), P("x", None)),
        check_vma=False,
    )

    @cuda_lhs_jit(mesh_xy, out_shardings=(face, NamedSharding(mesh_xy, P(None, "x")), NamedSharding(mesh_xy, P("x", None))))
    def _apply(T_0, L_y, R_y):
        M_SS = panel_matmul(T_0, T_0, mesh=mesh_xy, panel_bytes=TILE_BYTES, transb="C")
        y_L, y_R = rhs_sm(T_0, L_y, R_y)
        return M_SS, y_L, y_R

    return _apply


@lru_cache(maxsize=16)
def _wing_apply_pinv_program(mesh_xy):
    """Apply ``M_SS^+ = V diag(w_inv) V^H`` to ``y_L (3, mu_S)`` and ``y_R (mu_S, 3)`` on device."""
    from jax import shard_map

    def _local(v_xy, w_inv, yl_x, yr_x):
        from lxkit import ordered_psum
        # v_xy: (1, mu_S/px, mu_S/py), yl_x: (3, mu_S/px), yr_x: (mu_S/px, 3)
        v0 = v_xy[0]
        # proj_L: (3, mu_S/py) = yl @ V; proj_R: (mu_S/py, 3) = V^H @ yr
        k_lo = jax.lax.axis_index("y") * int(v0.shape[1])
        w_loc = jax.lax.dynamic_slice_in_dim(w_inv[0], k_lo, int(v0.shape[1]), axis=0)
        pL = ordered_psum(jnp.einsum("as,sk->ak", yl_x, v0), "x") * w_loc[None, :]
        pR = ordered_psum(jnp.einsum("sk,sa->ka", jnp.conj(v0), yr_x), "x") * w_loc[:, None]
        out_L = ordered_psum(jnp.einsum("ak,sk->as", pL, jnp.conj(v0)), "y")
        out_R = ordered_psum(jnp.einsum("sk,ka->sa", v0, pR), "y")
        return out_L, out_R

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(), P(None, "x"), P("x", None)),
        out_specs=(P(None, "x"), P("x", None)),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=(NamedSharding(mesh_xy, P(None, "x")), NamedSharding(mesh_xy, P("x", None))))


@lru_cache(maxsize=16)
def _wing_fold_3x3_program(mesh_xy):
    """Cached 2-D sharded ``F = L @ W(0) @ R`` returning replicated ``(3, 3)`` (zero matrix gather)."""
    from jax import shard_map

    def _local(l_x, w_xy, r_y):
        from lxkit import ordered_psum
        w0 = w_xy[0]
        part = jnp.einsum("ai,ij,jb->ab", l_x, w0, r_y)
        return ordered_psum(part, ("x", "y"))

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x"), P(None, "x", "y"), P("y", None)),
        out_specs=P(),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P()))


def _eval_wing_fold_3x3(L, W_0, R, *, mesh_xy=None) -> np.ndarray:
    """Evaluate ``L @ W_0 @ R`` for host arrays or 2-D sharded ``(1, mu_pad, mu_pad)`` faces."""
    from common.collectives import device_put_process_local, gather_to_host

    L_h = np.asarray(gather_to_host(L) if isinstance(L, jax.Array) else L, dtype=np.complex128)
    R_h = np.asarray(gather_to_host(R) if isinstance(R, jax.Array) else R, dtype=np.complex128)
    mu_log = int(L_h.shape[-1])
    if (mesh_xy is not None and isinstance(W_0, jax.Array) and W_0.ndim == 3
            and int(W_0.shape[0]) == 1):
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        mu_pad = int(W_0.shape[-1])
        if px == py and mu_pad % px == 0 and int(W_0.shape[1]) == mu_pad and mu_log <= mu_pad:
            from distrib_la import ensure_sharding
            L_pad = np.zeros((int(L_h.shape[0]), mu_pad), dtype=np.complex128)
            R_pad = np.zeros((mu_pad, int(R_h.shape[-1])), dtype=np.complex128)
            L_pad[:, :mu_log] = L_h
            R_pad[:mu_log, :] = R_h[:mu_log, :]
            L_dev = device_put_process_local(L_pad, NamedSharding(mesh_xy, P(None, "x")))
            R_dev = device_put_process_local(R_pad, NamedSharding(mesh_xy, P("y", None)))
            W_face = ensure_sharding(W_0, NamedSharding(mesh_xy, P(None, "x", "y")))
            F_dev = _wing_fold_3x3_program(mesh_xy)(L_dev, W_face, R_dev)
            F_h = np.asarray(gather_to_host(F_dev), dtype=np.complex128)
            L_dev.delete()
            R_dev.delete()
            F_dev.delete()
            return F_h
    W_h = np.asarray(gather_to_host(W_0) if isinstance(W_0, jax.Array) else W_0, dtype=np.complex128)
    if W_h.ndim == 3 and int(W_h.shape[0]) == 1:
        W_h = W_h[0]
    W_blk = W_h[:mu_log, :mu_log]
    return L_h @ W_blk @ R_h[:mu_log, :]


def verify_wing_fold_identity(
    L_S,
    R_S,
    W_S_0,
    L_L,
    R_L,
    W_L_0,
    *,
    tol: float = 1e-10,
    mesh_xy=None,
) -> float:
    """Verify the Schur head-fold identity ``L_S W_S(0) R_S == L_L W_L(0) R_L``.

    Refuses with ``GATE downfold_wing_fold_mismatch`` on any NaN/Inf entry or
    relative Frobenius discrepancy exceeding ``tol``.  Returns the measured
    relative Frobenius discrepancy.
    """
    F_S = _eval_wing_fold_3x3(L_S, W_S_0, R_S, mesh_xy=mesh_xy)
    F_L = _eval_wing_fold_3x3(L_L, W_L_0, R_L, mesh_xy=mesh_xy)
    if not (np.all(np.isfinite(F_S)) and np.all(np.isfinite(F_L))):
        raise ValueError(
            "GATE downfold_wing_fold_mismatch: got: non-finite entry in Schur head fold "
            "(L_S W_S(0) R_S or L_L W_L(0) R_L); want: finite folded 3x3 head tensors; "
            "why: NaN/Inf in transported head wings or W0(0) corrupts q->0 head screening; "
            "fix: check parent head_wing_L/R, W0(0), and transfer conditioning."
        )
    diff = float(np.linalg.norm(F_S - F_L))
    denom = float(np.linalg.norm(F_L))
    rel = (diff / denom) if denom > 0.0 else diff
    if not np.isfinite(rel) or rel > float(tol):
        raise ValueError(
            f"GATE downfold_wing_fold_mismatch: got: ||L_S W_S(0) R_S - L_L W_L(0) R_L||_F "
            f"/ ||L_L W_L(0) R_L||_F = {rel:.3e} (abs={diff:.3e}, ref={denom:.3e}); "
            f"want: <= {float(tol):.3e}; "
            "why: covariant head-wing transport failed to preserve the q=0 Schur head fold; "
            "fix: check downfold_rcond / mu_small conditioning or parent head_wing_L/R."
        )
    return rel


def transform_head_wings(
    head_wing_L,
    head_wing_R,
    T_0,
    mesh_xy,
    *,
    mu_L_logical: int,
    mu_S_logical: int,
    rcond: float = 1e-12,
    batched_route: str = "auto",
    linalg: str | None = None,
    W_S_0=None,
    W_L_0=None,
    fold_tol: float = 1e-10,
):
    """Covariant ``q = 0`` head-wing transport ``L_S = L_L @ T_0^+``, ``R_S = (T_0^+)^H @ R_L``.

    Because ``head_wing_L`` / ``head_wing_R`` live in the sampling (``X``) basis
    satisfying ``L_L = L_S @ T_0`` and ``R_L = T_0^H @ R_S``, applying the
    right pseudo-inverse ``T_0^+ = T_0^H (T_0 T_0^H)^+`` preserves BOTH
    Hermiticity (``R_S == L_S^H``) AND the Schur head fold
    ``L_S W_S(Γ) R_S == L_L W_L(Γ) R_L`` identically (``fold_gate < 1e-12``).
    """
    from common.collectives import (
        broadcast_from_process,
        device_put_process_local,
        gather_to_host,
        process_rank,
    )
    from distrib_la import ensure_sharding, plan as linalg_plan

    mu_s_pad = int(T_0.shape[1])
    mu_l_pad = int(T_0.shape[2])
    mu_l_log = int(mu_L_logical)
    mu_s_log = int(mu_S_logical)
    L_arr = np.zeros((3, mu_l_pad), dtype=np.complex128)
    R_arr = np.zeros((mu_l_pad, 3), dtype=np.complex128)
    L_arr[:, :mu_l_log] = np.asarray(head_wing_L, dtype=np.complex128)[:, :mu_l_log]
    R_arr[:mu_l_log, :] = np.asarray(head_wing_R, dtype=np.complex128)[:mu_l_log, :]

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    if px == py and mu_s_pad % px == 0 and mu_l_pad % py == 0:
        L_dev = device_put_process_local(L_arr, NamedSharding(mesh_xy, P(None, "y")))
        R_dev = device_put_process_local(R_arr, NamedSharding(mesh_xy, P("y", None)))
        M_SS, y_L, y_R = _wing_gram_and_rhs_program(mesh_xy)(
            ensure_sharding(T_0, face), L_dev, R_dev)
        L_dev.delete()
        R_dev.delete()
        plan_backend, plan_route, plan_room = _resolve_eigh_policy(
            linalg, batched_route, eigh_face_ok=True,
            room_label="downfold head_wings eigh",
        )
        w, V = linalg_plan(
            "eigh", mesh_xy, backend=plan_backend, n=mu_s_pad,
            batched_route=plan_route,
            budget_bytes=plan_room,
        ).batched(M_SS)
        M_SS.delete()
        ev_w = np.asarray(gather_to_host(w), dtype=np.float64)
        if isinstance(w, jax.Array) and not w.is_deleted():
            w.delete()
        if not np.all(np.isfinite(ev_w)):
            for _tmp in (V, y_L, y_R):
                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                    _tmp.delete()
            raise ValueError(
                "GATE downfold_nonfinite: got: non-finite eigenvalues in transform_head_wings "
                "M_SS = T_0 T_0^H eigh; want: all finite float64 eigenvalues; "
                "why: NaN/Inf eigenvalues would corrupt covariant head-wing transport; "
                "fix: check S_SS/T_0 conditioning and parent inputs."
            )
        lam_max_h = np.max(ev_w, axis=-1, keepdims=True)
        keep_h = ev_w > (float(rcond) * lam_max_h)
        w_inv_h = np.where(keep_h, 1.0 / np.where(keep_h, ev_w, 1.0), 0.0).astype(np.float64)
        w_inv = device_put_process_local(w_inv_h, NamedSharding(mesh_xy, P()))
        L_S_dev, R_S_dev = _wing_apply_pinv_program(mesh_xy)(
            ensure_sharding(V, face), w_inv, y_L, y_R)
        for _tmp in (V, w_inv, y_L, y_R):
            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                _tmp.delete()
        L_S = np.asarray(gather_to_host(L_S_dev), dtype=np.complex128)[:, :mu_s_log]
        L_S_dev.delete()
        if np.allclose(R_arr[:mu_l_log], L_arr[:, :mu_l_log].conj().T, rtol=1e-13, atol=1e-15):
            R_S_dev.delete()
            R_S = L_S.conj().T.copy()
        else:
            R_S = np.asarray(gather_to_host(R_S_dev), dtype=np.complex128)[:mu_s_log, :]
            R_S_dev.delete()
    else:
        T_h = np.asarray(gather_to_host(T_0), dtype=np.complex128)[0, :mu_s_log, :mu_l_log]
        if not np.all(np.isfinite(T_h)):
            raise ValueError(
                "GATE downfold_nonfinite: got: non-finite entry in T_0 during transform_head_wings; "
                "want: finite transfer matrix T_0; "
                "why: NaN/Inf corrupts covariant head-wing transport; "
                "fix: check S_SS conditioning and parent inputs."
            )
        if process_rank() == 0:
            # Match distributed eigh(T T^H) threshold w > rcond * lam_max <=> sigma > sqrt(rcond) * sigma_max.
            T_pinv = np.linalg.pinv(T_h, rcond=float(np.sqrt(float(rcond))))
            L_S = np.ascontiguousarray(L_arr[:, :mu_l_log] @ T_pinv, dtype=np.complex128)
            R_S = np.ascontiguousarray(T_pinv.conj().T @ R_arr[:mu_l_log, :], dtype=np.complex128)
        else:
            L_S = np.zeros((3, mu_s_log), dtype=np.complex128)
            R_S = np.zeros((mu_s_log, 3), dtype=np.complex128)
        L_S = np.asarray(broadcast_from_process(L_S, src_rank=0, mesh=mesh_xy), dtype=np.complex128)
        R_S = np.asarray(broadcast_from_process(R_S, src_rank=0, mesh=mesh_xy), dtype=np.complex128)

    if W_S_0 is not None and W_L_0 is not None:
        verify_wing_fold_identity(
            L_S, R_S, W_S_0,
            L_arr[:, :mu_l_log], R_arr[:mu_l_log, :], W_L_0,
            tol=fold_tol, mesh_xy=mesh_xy,
        )
    return L_S, R_S


# ---------------------------------------------------------------------------
# D5 — the Pythagorean residual: the error bar the driver prints every run
# ---------------------------------------------------------------------------

def observable_norm2(A, S, mesh_xy, *, axes=("x", "y")):
    """``tr(A S A† S)`` per q — the observable's squared Frobenius norm.

    Uses 2D SUMMA :func:`distrib_la.panel_matmul` wrapped in ``cuda_lhs_jit`` on
    square divisible meshes (O(1/P) per rank, zero O(N_L^2/sqrt(P)) gathers).
    """
    ax_x, ax_y = axes
    px, py = int(mesh_xy.shape[ax_x]), int(mesh_xy.shape[ax_y])
    n = int(A.shape[-1])
    if ax_x == "x" and ax_y == "y" and px == py and n % px == 0:
        from distrib_la import ensure_sharding
        face = NamedSharding(mesh_xy, P(None, "x", "y"))
        return _face_norm2_of(mesh_xy)(ensure_sharding(A, face), ensure_sharding(S, face))
    return _norm2_of(mesh_xy, tuple(axes))(A, S)


@lru_cache(maxsize=None)
def _face_norm2_of(mesh_xy):
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES
    rep = NamedSharding(mesh_xy, P(None))

    @cuda_lhs_jit(mesh_xy, out_shardings=rep)
    def _norm2(A_, S_):
        AS = panel_matmul(A_, S_, mesh=mesh_xy, panel_bytes=TILE_BYTES)
        SA = panel_matmul(S_, A_, mesh=mesh_xy, panel_bytes=TILE_BYTES)
        return jnp.real(jnp.sum(AS * jnp.conj(SA), axis=(1, 2)))

    return _norm2


@lru_cache(maxsize=None)
def _norm2_of(mesh_xy, axes):
    ax_x, ax_y = axes
    munu = NamedSharding(mesh_xy, P(None, ax_x, ax_y))
    rep = NamedSharding(mesh_xy, P(None))

    @partial(jax.jit, out_shardings=rep)
    def _norm2(A_, S_):
        AS = jax.lax.with_sharding_constraint(
            jnp.einsum("qij,qjk->qik", A_, S_, optimize=True), munu)
        SA = jax.lax.with_sharding_constraint(
            jnp.einsum("qij,qjk->qik", S_, A_, optimize=True), munu)
        return jnp.real(jnp.sum(AS * jnp.conj(SA), axis=(1, 2)))

    return _norm2


def epsilon_w(W_L, S_LL, W_S, S_SS, mesh_xy, *, axes=("x", "y")):
    """``ε_W(q) = sqrt(1 − ‖𝒲_S‖²/‖𝒲‖²)`` — the per-run error bar.

    Substituting the solution into the fit gives ``𝒲_S = Π 𝒲 Π`` with Π the
    orthogonal projector onto ``row(X^S)``, so the residual is orthogonal to
    the fit and Pythagoras holds exactly:
    ``‖𝒲 − 𝒲_S‖² = ‖𝒲‖² − ‖𝒲_S‖²``.  That is what makes this a number the
    code can print on every run with no reference calculation.

    THE RIDGE IS WHAT BREAKS IT.  Add a ridge to ``S_SS`` and the fit stops
    being an orthogonal projection, Pythagoras fails, and this diagnostic
    silently becomes meaningless — which is the executable form of the
    argument for why no ridge is applied anywhere on this path.

    At q = 0 the head divergence contaminates both norms identically, so
    ``ε_W`` stays meaningful there; the ABSOLUTE norms at q = 0 are
    head-dominated and should not be compared across q.

    Returns ``(eps_w, norm2_L, norm2_S)``, all ``(nq,)`` host arrays.
    """
    n2_L_dev = observable_norm2(W_L, S_LL, mesh_xy, axes=axes)
    n2_S_dev = observable_norm2(W_S, S_SS, mesh_xy, axes=axes)
    n2_L_h, n2_S_h = jax.device_get((n2_L_dev, n2_S_dev))
    n2_L = np.asarray(n2_L_h)
    n2_S = np.asarray(n2_S_h)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n2_L > 0.0, n2_S / np.where(n2_L > 0.0, n2_L, 1.0),
                         np.nan)
    eps = np.sqrt(np.maximum(0.0, 1.0 - ratio))
    return eps, n2_L, n2_S


# ---------------------------------------------------------------------------
# D3–D5 streamed over q — the distributed plan's q loop
# ---------------------------------------------------------------------------

def _transfer_per_q_bytes(mu_L_pad, mu_S_pad, mesh_xy, *, residual: bool) -> float:
    """Per-rank bytes per q in flight during 2-D D3–D5 transfer + congruence."""
    P_ = int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"])
    L2, LS, S2 = (float(mu_L_pad) ** 2, float(mu_S_pad) * float(mu_L_pad),
                  float(mu_S_pad) ** 2)
    return 16.0 * ((2 + 3 * int(bool(residual))) * L2 + 4.0 * LS + 5.0 * S2) / P_


def transfer_q_tile(n_q, mu_L_pad, mu_S_pad, mesh_xy, *, residual: bool):
    """``(width, starts)`` of the q stream, from the 2-D O(1/P) shapes alone."""
    from runtime.tiles import tile_plan
    return tile_plan(_transfer_per_q_bytes(mu_L_pad, mu_S_pad, mesh_xy, residual=residual),
                     int(n_q))


@lru_cache(maxsize=None)
def q_slab_programs(mesh_xy, width):
    """``(take, put)`` of ``width`` q rows of a ``P(None,'x','y')`` stack.

    q is the flat leading axis and is not sharded, so both are rank-local;
    ``put`` donates the stack it writes into.
    """
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=face)
    def _take(a, q0):
        return jax.lax.dynamic_slice_in_dim(a, q0, width, axis=0)

    @partial(jax.jit, out_shardings=face, donate_argnums=0)
    def _put(a, t, q0):
        return jax.lax.dynamic_update_slice_in_dim(a, t, q0, axis=0)

    return _take, _put


@lru_cache(maxsize=None)
def _zeros_of(mesh_xy, shape):
    @partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))
    def _zeros():
        return jnp.zeros(shape, jnp.complex128)

    return _zeros


def stream_transfer(S_LL, S_SS, S_cross, tensors, mesh_xy, *, rcond: float,
                    g0_L=None, residual_names=("W0_qmunu", "V_qmunu"),
                    print_fn=print, linalg: str | None = None):
    """D3–D5 over q in fixed tiles: the transfer, the congruence, ε_W.

    Every stage after the Gram is q-DIAGONAL — ``T[q]`` is built from
    ``S_SS[q]`` and ``S_cross[q]`` alone and the congruence is per q — so q
    runs in tiles of :func:`transfer_q_tile`, and each tile is the whole chain
    on ``(width, ·, ·)`` slices of the resident stacks:

        T[q]   = S_SS[q]⁺ S_cross[q]                      (rank-truncated)
        A_S[q] = T[q] A_L[q] T[q]†        for every linear object A
        ε_W(q) = sqrt(1 − tr(W_S S_SS W_S† S_SS) / tr(W_L S_LL W_L† S_LL))

    A tile holding every q is the unstreamed chain; the stream changes which
    q are in flight, never the arithmetic on any one of them.

    Parameters
    ----------
    S_LL : (n_q, μ_L, μ_L) complex128 at ``P(None,'x','y')``, or ``None``
        The parent Gram; ``None`` skips the residual.
    S_SS : (n_q, μ_S, μ_S) at ``P(None,'x','y')``
    S_cross : (n_q, μ_S, μ_L) at ``P(None,'x','y')``
    tensors : dict of name -> (n_q, μ_L, μ_L) at ``P(None,'x','y')``
        The parent's linear objects (V, W0 and any ``_nohead`` twins).
    g0_L : (μ_L,) complex128 or None
        The q = 0 head vector, transported with ``conj(T[q=0])``.

    Returns
    -------
    dict with ``small`` (name -> (n_q, μ_S, μ_S) at ``P(None,'x','y')``),
    ``T`` ((n_q, μ_S, μ_L) at ``P(None,'x','y')``, for ζ), ``reports``
    (one ``RankReport`` per q), ``ev`` ((n_q, μ_S) host), ``eps`` and
    ``norms`` (per name in ``residual_names``, (n_q,) host), ``g0_S``,
    ``width`` and ``n_tiles``.
    """
    n_q, mu_S = int(S_SS.shape[0]), int(S_SS.shape[-1])
    mu_L = int(S_cross.shape[-1])
    width, starts = transfer_q_tile(n_q, mu_L, mu_S, mesh_xy,
                                    residual=S_LL is not None)
    take, put = q_slab_programs(mesh_xy, width)
    operands, project = congruence(mesh_xy)

    small = {name: _zeros_of(mesh_xy, (n_q, mu_S, mu_S))() for name in tensors}
    T = _zeros_of(mesh_xy, (n_q, mu_S, mu_L))()
    reports = [None] * n_q
    ev = np.zeros((n_q, mu_S), dtype=np.float64)
    names = [n for n in residual_names if n in tensors and S_LL is not None]
    eps = {n: np.full(n_q, np.nan) for n in names}
    n2 = {n: (np.full(n_q, np.nan), np.full(n_q, np.nan)) for n in names}
    g0_S = None

    pending_norms = []
    for q0 in starts:
        q0j = jnp.int32(q0)
        S_SS_t = take(S_SS, q0j)
        T_x, T_y, rep_t, ev_t = build_transfer(
            S_SS_t, take(S_cross, q0j), mesh_xy, rcond=rcond,
            print_fn=print_fn, announce=False, linalg=linalg)
        ops = operands(T_x, T_y)
        S_LL_t = take(S_LL, q0j) if names else None
        for name, A in tensors.items():
            A_t = take(A, q0j)
            A_S = project(A_t, *ops)
            if name in names:
                pending_norms.append((
                    name, q0,
                    observable_norm2(A_t, S_LL_t, mesh_xy),
                    observable_norm2(A_S, S_SS_t, mesh_xy),
                ))
            del A_t
            small[name] = put(small[name], A_S, q0j)
        T = put(T, T_x, q0j)
        if q0 == 0 and g0_L is not None:
            g0_S = transform_head_vector(g0_L, T_x, 0, mesh_xy)
        reports[q0:q0 + width] = rep_t
        ev[q0:q0 + width] = ev_t
        del T_x, T_y, ops, S_SS_t, S_LL_t
    # One batched end-of-loop device_get for all per-tile residual norms.
    if pending_norms:
        pulled = jax.device_get([(nL_d, nS_d) for _, _, nL_d, nS_d in pending_norms])
        for (name, q0, _, _), (nL_h, nS_h) in zip(pending_norms, pulled):
            nL = np.asarray(nL_h)
            nS = np.asarray(nS_h)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(nL > 0.0, nS / np.where(nL > 0.0, nL, 1.0), np.nan)
            e = np.sqrt(np.maximum(0.0, 1.0 - ratio))
            eps[name][q0:q0 + width] = e
            n2[name][0][q0:q0 + width] = nL
            n2[name][1][q0:q0 + width] = nS
    return {"small": small, "T": T, "reports": reports, "ev": ev,
            "eps": eps, "norms": n2, "g0_S": g0_S,
            "width": width, "n_tiles": len(starts)}


def resident_bytes_per_rank(*, nk, nb, ns, n_q, mu_L_pad, mu_S_pad,
                            n_tensors, mesh_xy, residual: bool):
    """The plan's per-rank memory price, as ``[(label, bytes), ...]``.

    Every stack is at ``P(None,'x','y')`` (``1/P``); the ψ faces carry one
    centroid axis on one mesh axis (``1/p``).  The two streamed rows are each
    bounded by one fixed tile (:data:`runtime.tiles.TILE_BYTES`) per step;
    the pool spectrum is held only during the selection, on whole-matrix
    ranks (the eigh stack route: the matrix plus 8·n² of solver scratch).
    """
    from runtime.tiles import TILE_BYTES
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    P_, p_ = px * py, max(px, py)
    c = 16.0
    L2, LS, S2 = (float(mu_L_pad) ** 2, float(mu_S_pad) * float(mu_L_pad),
                  float(mu_S_pad) ** 2)
    width, _ = transfer_q_tile(n_q, mu_L_pad, mu_S_pad, mesh_xy,
                               residual=residual)
    per_q = _transfer_per_q_bytes(mu_L_pad, mu_S_pad, mesh_xy, residual=residual)
    return [
        ("parent psi faces (nk, nb, ns, mu_L)/p, X and Y",
         2 * c * nk * nb * ns * mu_L_pad / p_),
        (f"parent tensors x{n_tensors} (n_q, mu_L, mu_L)/P",
         n_tensors * c * n_q * L2 / P_),
        ("S_LL (n_q, mu_L, mu_L)/P", c * n_q * L2 / P_ if residual else 0.0),
        ("S_cross + T store (n_q, mu_S, mu_L)/P", 2 * c * n_q * LS / P_),
        (f"S_SS + child tensors x{n_tensors} (n_q, mu_S, mu_S)/P",
         (1 + n_tensors) * c * n_q * S2 / P_),
        ("child psi faces (nk, nb, ns, mu_S)/p", 2 * c * nk * nb * ns * mu_S_pad / p_),
        ("streamed Gram column tile (<= TILE_BYTES)", float(TILE_BYTES)),
        (f"streamed q tile ({width} q)", width * per_q),
        ("pool spectrum, selection only (9 mu_L^2 on one rank)", 9 * c * L2),
    ]


def describe_price(rows, indent="  ") -> str:
    """The price table the driver prints, in GB per rank."""
    lines = [f"{indent}[downfold/price] per-rank memory of the distributed "
             f"plan (GB):"]
    lines += [f"{indent}[downfold/price]   {b / 1e9:8.2f}  {label}"
              for label, b in rows]
    lines.append(f"{indent}[downfold/price]   {sum(b for _, b in rows) / 1e9:8.2f}"
                 f"  total (the selection-only row and the streamed rows are "
                 f"never all live at once, so this is an upper bound)")
    return "\n".join(lines)
