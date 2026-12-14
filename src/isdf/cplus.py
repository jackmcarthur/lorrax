"""Charge ISDF conditioning, the one seam: C_q⁺ by rank truncation.

``factor`` turns the logical, Hermitian-PSD C_q stack ``(nq, n, n)`` into B
with ``B Bᴴ = C⁺`` (keep ``λ > rcond·λ_max``, the cut closed over degenerate
multiplets and certified against the Gram ceiling), with the cut's per-q
figures, which ``report`` prints on the host after the program; ``apply`` is
``ζ = C⁺Z = B(BᴴZ)``.  Every charge producer calls these -- the μ-batch
fit (``isdf.zeta_mubatch``), the dense refit (``solve_zeta_charge_dense``) and
the per-q factor stacks of ``isdf.core`` -- and the Coulomb-metric whitener
``V⁺ = B Bᴴ`` of the BerkeleyGW ε⁻¹ export (``gw.epsmat_export``), so a
different conditioning procedure replaces this file and nothing else.
Callers own the logical extent (``runtime.padding.solve_at_logical``), or
zero the pads so the face's checked eigh deflates them below the cut
(``isdf.core._factor_c_q_face``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from common import rank_criterion
from common.log import get_logger
from distrib_la import checked_local_eigh

log = get_logger(__name__)


def apply(B, Z):
    """ζ = C⁺Z = B(BᴴZ) for the factor ``B`` of :func:`factor`."""
    return B @ (jnp.conj(jnp.swapaxes(B, -1, -2)) @ Z)


def _default_local_eigh(a):
    """Zero-row-deflated, GPU-Jacobi-retried Hermitian eigensolve for 2D or batched stacks."""
    a_h = 0.5 * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
    if a_h.ndim == 3:
        return checked_local_eigh(a_h)
    n = int(a_h.shape[-1])
    batch = a_h.shape[:-2]
    w, v = checked_local_eigh(a_h.reshape((-1, n, n)))
    return w.reshape(batch + (n,)), v.reshape(batch + (n, n))


def factor(C_log, *, rcond: float, rank_log: bool, n_log: int,
           where: str = "zeta rank_truncate", eigh=_default_local_eigh):
    """``(B, figures)``: B with B Bᴴ = C⁺ for a logical C_q stack, and the
    cut's per-q figures, which the caller hands to :func:`report` on the host
    after the program; see the module docstring.  ``where`` names the
    caller's matrix in every notice. ``eigh`` is the whole-tile local eigh,
    or the face's checked distributed eigh (``isdf.core._factor_c_q_face``,
    whose zeroed pads deflate below the cut)."""
    # WHY THIS FEATURE EXISTS: the charge CCT near-singularizes when
    # n_μ over-completes the pair-density rank (κ~1e13); plain
    # Cholesky then amplifies ULP/mesh/nband roundoff into O(1) V_q
    # errors that GN-PPM magnifies to tens of eV.  Rank-truncation
    # DROPS eigenvalues < zeta_rcond·λ_max (the near-null
    # directions) → a conditioned, mesh-invariant ζ = C⁺Z.
    lam, V = eigh(C_log)             # Hermitian-PSD (the face's deflated pads come first)
    return factor_from_eigh(lam, V, rcond=rcond, rank_log=rank_log, where=where)


def factor_from_eigh(lam, V, *, rcond: float, rank_log: bool,
                     where: str = "zeta rank_truncate"):
    """The cut of :func:`factor` on eigenpairs already solved: ``(B, figures)``.

    ``lam`` ``(nq, n)`` ascending and ``V`` ``(nq, n, n)`` (eigenvectors as
    columns), e.g. from ``distrib_la``'s face eigensolve, where ``V`` sits at
    ``P(None,'x','y')``: ``B = V·diag(λ^(−1/2))`` over the kept modes is a
    column scaling, so ``B`` keeps ``V``'s layout and no rank holds an
    ``n × n`` whole.  Exact-zero eigenvalues (zero pad rows) fall below any
    cut.
    """
    from isdf.core import _certify_the_cut, _close_the_cut
    lam_max = jnp.max(lam, axis=-1, keepdims=True)   # (nqb,1) largest λ per q
    keep = lam > (rcond * lam_max)       # near-null cut
    # …and the near-null cut is not allowed to stop mid-multiplet.  THIS
    # IS THE SEAM the 6×6×6 saga's §6 conjectured about
    # (tests/known_failures/2026-08-10-ibz-cascade-vs-full-bz-sigma-\
    # 6x6x6.md): C_q commutes with the point group when the centroid set
    # is orbit-closed and the band window degeneracy-closed, so a
    # symmetry maps each C_q eigenspace onto itself and mixes a degenerate
    # block's members freely.  Cut between blocks and ζ's retained span is
    # invariant, so C_{Sq} = P C_q P† survives the truncation; cut THROUGH
    # a block and the span is a round-off-chosen slice that differs
    # between q and Sq, and the k-star identity fails for W and Σ_x alike.
    # That deck turned out to be covariant by luck — 0 of 16 q-stars
    # carried a non-constant n_keep, MEASURED after the fact, enforced by
    # nothing.  This is the enforcement.
    keep, figures = _close_the_cut(lam, keep, where=where)
    # …and a cut that lands in a gap can still be a cut nobody has
    # certified.  THE GATE: when the criterion BINDS, the achieved
    # amplification must not exceed the ceiling any measurement supports
    # for a PSD overlap Gram (1e8 — R19's rcond ladder and the Si 4×4×4
    # 1776-centroid run, both in ``common/rank_criterion``).  Until
    # 2026-08-22 the ``rank_log`` block below announced exactly these
    # numbers and gated on neither.
    figures.update(_certify_the_cut(
        lam, keep, kappa_certified=rank_criterion.KAPPA_CERTIFIED_GRAM))
    # B = V·diag(1/√λ_kept) ⇒ B Bᴴ = Σ_{keep} vᵢvᵢᴴ/λᵢ = C⁺.
    # Double-``where`` keeps rsqrt off the dropped (tiny/≤0) modes.
    inv_sqrt = jnp.where(
        keep, jax.lax.rsqrt(jnp.where(keep, lam, 1.0)), 0.0)
    # OBSERVABILITY: the retained-mode count IS the conditioning
    # signal for this route — it is what tells you whether n_μ has
    # over-completed the pair-density rank (κ blow-up) and by how
    # much.  It leaves the program as figures; :func:`report` prints it.
    # ``n_keep`` per q + the spectral span λ_max/λ_min(kept).
    # Mandatory conditioning receipt; there is no silence knob.
    #
    # THE CRITERION, stated: ``keep`` above is NOT a search for a
    # gap in λ — a real ISDF charge spectrum is smooth and has
    # none.  It is a CAP on how much C⁺ may amplify round-off:
    # κ_eff = λ_max/λ_min(kept) ≤ 1/zeta_rcond by construction.
    # ``common/rank_criterion`` carries the derivation, the three
    # standard alternatives (discrepancy principle / L-curve /
    # GCV) and the measurement that refutes each of them here.
    #
    # The three extra fields below are the ones a run needs in
    # order to be auditable without a sweep:
    #   kappa/q     achieved amplification — the invariant
    #   ldrop_hi/q  the LARGEST discarded λ, i.e. the top of the
    #               discarded band (paired with lam_min_kept it
    #               gives the whole cut, and shows there is no
    #               plateau at the cut — there never is)
    #   margin/q    fractional rank inflation from loosening
    #               rcond by 1e-4.  §R19 measured +41 % of rank
    #               costing 5000 eV, so a LARGE margin means the
    #               basis is over-complete and rcond must NOT be
    #               loosened on this run.
    if rank_log:
        lam_keep_min = jnp.min(
            jnp.where(keep, lam, jnp.inf), axis=-1)
        n_keep = jnp.sum(keep, axis=-1)
        lam_drop_hi = jnp.max(
            jnp.where(keep, -jnp.inf, lam), axis=-1)
        n_loose = jnp.sum(lam > (rcond * 1e-4 * lam_max), axis=-1)
        margin = (n_loose - n_keep) / jnp.maximum(n_keep, 1)
        figures["rank"] = (n_keep, lam_max[..., 0], lam_keep_min, lam_max[..., 0] / lam_keep_min,
                           lam_drop_hi, jnp.min(lam, axis=-1), margin)
    B = V * inv_sqrt[..., None, :].astype(V.dtype)
    figures["finite"] = (
        jnp.all(jnp.isfinite(lam), axis=-1)
        & jnp.all(jnp.isfinite(V), axis=(-2, -1))
        & jnp.all(jnp.isfinite(B), axis=(-2, -1))
    )
    return B, figures


def report(figures, *, rcond: float, n_log: int,
           where: str = "zeta rank_truncate") -> None:
    """Print a :func:`factor` program's notices and conditioning receipt on the host, and record its findings."""
    from isdf.core import _report_the_cut
    from common.host_read import host_tree
    # Replicated figures in ONE device-to-host read; otherwise each leaf from its own copy.
    replicated = all(getattr(a, "is_fully_replicated", False) for a in jax.tree.leaves(figures)
                     if isinstance(a, jax.Array))
    figures = host_tree(figures) if replicated else jax.tree.map(_host, figures)
    if "finite" in figures and not bool(np.all(np.asarray(figures["finite"], dtype=bool))):
        bad_q = np.flatnonzero(~np.asarray(figures["finite"], dtype=bool).reshape(-1)).tolist()
        raise ValueError(
            f"GATE isdf_cplus_finite: [{where}] got non-finite eigenpairs or C+ factor "
            f"at q indices {bad_q} (n_log={n_log}); want finite eigenvalues and eigenvectors"
        )
    _report_the_cut(figures, where=where,
                    kappa_certified=rank_criterion.KAPPA_CERTIFIED_GRAM, rcond=rcond)
    if "rank" in figures:
        k, mx, mn, kp, dh, lo, mg = figures["rank"]
        # Per-q conditioning arrays are verbose-only; the main log prints the
        # concise 1-line ``zeta rank`` summary via :func:`take_rank`.
        log.debug(f"[{where}] n_log={n_log} rcond={rcond:.1e} "
                  f"n_keep/q={k} lam_max/q={mx} lam_min_kept/q={mn} "
                  f"kappa/q={kp} ldrop_hi/q={dh} lam_min/q={lo} "
                  f"margin/q={mg}")
        keep = np.asarray(k).reshape(-1)
        if keep.size:
            _LAST_RANK[:] = [dict(where=str(where), n_log=int(n_log), rcond=float(rcond),
                                  kept_min=int(keep.min()), kept_max=int(keep.max()))]


#: The last :func:`report`'s kept rank, until :func:`take_rank` reads it.
_LAST_RANK: list = []


def take_rank() -> dict | None:
    """The kept rank of the last :func:`report` (``where``, ``n_log``, ``rcond``,
    ``kept_min`` / ``kept_max`` over q), cleared on read; None when no report
    carried a rank since the last read."""
    return _LAST_RANK.pop() if _LAST_RANK else None


def rank_text(rank: dict) -> str:
    """The ``zeta rank`` row: ``6 of 6 kept per q (rcond 1e-08)``."""
    lo, hi = int(rank["kept_min"]), int(rank["kept_max"])
    kept = str(lo) if lo == hi else f"{lo}-{hi}"
    return f"{kept} of {int(rank['n_log'])} kept per q (rcond {float(rank['rcond']):.0e})"


def _host(a):
    """A program output as NumPy; a replicated one is read from this process's own copy."""
    if getattr(a, "is_fully_replicated", False):
        return np.asarray(a.addressable_data(0))
    return np.asarray(jax.device_get(a))
