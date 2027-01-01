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
from common.log import get_logger, message as log_message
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


def _pad_eigenmode_exclude(lam, V, *, pad_mask=None, n_logical: int | None = None,
                           exclude=None):
    """Identify the eigenmode mask ``exclude`` matching padded centroid slots.

    Returns a boolean array of shape ``lam.shape`` (``True`` on non-physical pad
    modes), or ``None`` when no pad modes exist.  Uses eigenvector pad-subspace
    weight ``w_pad[..., j] = sum_{i in pad} |V[..., i, j]|^2`` so physical
    near-null modes (including tiny negative roundoff eigenvalues) are NEVER
    confused with deflated zero pad modes, and interleaved ``PackedCentroidBasis``
    pads are handled identically to suffix pads across GPU, ``QHostSpill``, and
    ``QDiskSpill``.
    """
    n = int(lam.shape[-1])
    if exclude is not None:
        return jnp.broadcast_to(jnp.asarray(exclude, dtype=bool), lam.shape)
    pad_m = None
    if pad_mask is not None:
        if not isinstance(pad_mask, jax.core.Tracer):
            pm_np = np.asarray(pad_mask, dtype=bool)
            if pm_np.ndim != 1 or int(pm_np.shape[0]) != n:
                raise ValueError(
                    f"cplus.factor_from_eigh: pad_mask has shape {pm_np.shape}, want ({n},)"
                )
            if not bool(pm_np.any()):
                return None
            pad_m = jnp.asarray(pm_np, dtype=bool)
        else:
            pad_m = jnp.asarray(pad_mask, dtype=bool)
            if pad_m.ndim != 1 or int(pad_m.shape[0]) != n:
                raise ValueError(
                    f"cplus.factor_from_eigh: pad_mask has shape {pad_m.shape}, want ({n},)"
                )
    elif n_logical is not None:
        n_log_i = int(n_logical)
        if n_log_i < 0 or n_log_i > n:
            raise ValueError(
                f"cplus.factor_from_eigh: n_logical={n_log_i} outside [0, {n}]"
            )
        if n_log_i >= n:
            return None
        pad_m = jnp.arange(n) >= n_log_i
    else:
        return None
    w_pad = jnp.sum(
        jnp.where(pad_m[:, None], jnp.abs(V) ** 2, 0.0),
        axis=-2,
    )
    n_pad = jnp.sum(pad_m.astype(jnp.int32))
    order = jnp.argsort(-w_pad, axis=-1).astype(jnp.int32)
    n_ord = int(order.shape[-1])
    flat_b = int(np.prod(order.shape[:-1])) if order.ndim > 1 else 1
    b_idx = jnp.arange(flat_b, dtype=jnp.int32)[:, None]
    # O(n) scatter avoids jnp.argsort(order), which triggers XLA 0.9.1 ROCm
    # permutation_sort_simplifier HLO verification crash (s32[] vs s64[]).
    rank_pos = (
        jnp.zeros((flat_b, n_ord), dtype=jnp.int32)
        .at[b_idx, order.reshape(flat_b, n_ord)]
        .set(jnp.arange(n_ord, dtype=jnp.int32)[None, :])
        .reshape(order.shape)
    )
    return rank_pos < n_pad


def ratio_and_number(cut: float) -> tuple[float, int]:
    """``(rcond, number)`` of a cut.  Below 1 it is the least eigenvalue kept over the largest one.  From 1 on (deck key
    ``zeta_rank``) it is how many functions are kept, those of the largest eigenvalues, none below the default ratio."""
    from gw.gw_config import ZETA_RCOND_DEFAULT
    return (float(cut), 0) if cut < 1.0 else (ZETA_RCOND_DEFAULT, int(cut))


def factor(C_log, *, rcond: float, rank_log: bool, n_log: int,
           where: str = "zeta rank_truncate", eigh=_default_local_eigh,
           pad_mask=None):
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
    return factor_from_eigh(
        lam, V, rcond=rcond, rank_log=rank_log, where=where,
        pad_mask=pad_mask, n_logical=(None if pad_mask is not None else n_log),
    )


def factor_from_eigh(lam, V, *, rcond: float, rank_log: bool,
                     where: str = "zeta rank_truncate",
                     pad_mask=None, n_logical: int | None = None,
                     exclude=None):
    """The cut of :func:`factor` on eigenpairs already solved: ``(B, figures)``.

    ``lam`` ``(nq, n)`` ascending and ``V`` ``(nq, n, n)`` (eigenvectors as
    columns), e.g. from ``distrib_la``'s face eigensolve, where ``V`` sits at
    ``P(None,'x','y')``: ``B = V·diag(λ^(−1/2))`` over the kept modes is a
    column scaling, so ``B`` keeps ``V``'s layout and no rank holds an
    ``n × n`` whole.  When ``pad_mask``, ``n_logical < n``, or ``exclude`` is
    supplied, non-physical pad modes are excluded from the cut, multiplet
    closure, certification, and rank-log statistics so padded carriers match
    the unpadded physical Gram identically across GPU, ``QHostSpill``, and
    ``QDiskSpill``.
    """
    from isdf.core import _certify_the_cut, _close_the_cut
    rcond, number = ratio_and_number(rcond)
    excl = _pad_eigenmode_exclude(
        lam, V, pad_mask=pad_mask, n_logical=n_logical, exclude=exclude,
    )
    if excl is not None:
        phys = ~excl
        lam_max = jnp.max(jnp.where(phys, lam, -jnp.inf), axis=-1, keepdims=True)
        lam_max = jnp.where(jnp.isfinite(lam_max), lam_max, 0.0)
        keep = phys & (lam > (rcond * lam_max))       # near-null cut on physical modes only
    else:
        phys = None
        lam_max = jnp.max(lam, axis=-1, keepdims=True)   # (nqb,1) largest λ per q
        keep = lam > (rcond * lam_max)       # near-null cut
    if number:                               # ``lam`` ascends: counted from the largest
        keep = keep & (jnp.cumsum(keep[..., ::-1], axis=-1)[..., ::-1] <= number)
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
    keep, figures = _close_the_cut(lam, keep, where=where, exclude=excl)
    # …and a cut that lands in a gap can still be a cut nobody has
    # certified.  THE GATE: when the criterion BINDS, the achieved
    # amplification must not exceed the ceiling any measurement supports
    # for a PSD overlap Gram (1e8 — R19's rcond ladder and the Si 4×4×4
    # 1776-centroid run, both in ``common/rank_criterion``).  Until
    # 2026-08-22 the ``rank_log`` block below announced exactly these
    # numbers and gated on neither.
    figures.update(_certify_the_cut(
        lam, keep, kappa_certified=rank_criterion.KAPPA_CERTIFIED_GRAM,
        exclude=excl))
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
        if excl is not None:
            lam_drop_hi = jnp.max(
                jnp.where(phys & (~keep), lam, -jnp.inf), axis=-1)
            lam_min_phys = jnp.min(
                jnp.where(phys, lam, jnp.inf), axis=-1)
            n_loose = jnp.sum(
                phys & (lam > (rcond * 1e-4 * lam_max)), axis=-1)
        else:
            lam_drop_hi = jnp.max(
                jnp.where(keep, -jnp.inf, lam), axis=-1)
            lam_min_phys = jnp.min(lam, axis=-1)
            n_loose = jnp.sum(lam > (rcond * 1e-4 * lam_max), axis=-1)
        margin = (n_loose - n_keep) / jnp.maximum(n_keep, 1)
        figures["rank"] = (n_keep, lam_max[..., 0], lam_keep_min, lam_max[..., 0] / lam_keep_min,
                           lam_drop_hi, lam_min_phys, margin)
    B = V * inv_sqrt[..., None, :].astype(V.dtype)
    if pad_mask is not None:
        row_live = ~jnp.asarray(pad_mask, dtype=bool)
        B = jnp.where(row_live[:, None], B, jnp.zeros((), dtype=B.dtype))
    elif n_logical is not None and int(n_logical) < int(V.shape[-2]):
        row_live = jnp.arange(int(V.shape[-2])) < int(n_logical)
        B = jnp.where(row_live[:, None], B, jnp.zeros((), dtype=B.dtype))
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
    ratio, number = ratio_and_number(rcond)
    _report_the_cut(figures, where=where,
                    kappa_certified=rank_criterion.KAPPA_CERTIFIED_GRAM, rcond=ratio)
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
            if keep.min() < number:
                log.warning(
                    f"[{where}] zeta_rank = {number}, but only {int(keep.min())} functions are kept at one q: the others lie "
                    f"below {ratio:.0e} of the largest eigenvalue, or share one with the next. Energies of runs with other "
                    "numbers do not compare.",
                    extra=log_message("zeta_rank_not_reached", found=("functions kept", f"{int(keep.min())}"),
                                      needs=f"{number} at every q", fix="a smaller zeta_rank in all runs"))


#: The last :func:`report`'s kept rank, until :func:`take_rank` reads it.
_LAST_RANK: list = []


def take_rank() -> dict | None:
    """The kept rank of the last :func:`report` (``where``, ``n_log``, ``rcond``,
    ``kept_min`` / ``kept_max`` over q), cleared on read; None when no report
    carried a rank since the last read."""
    return _LAST_RANK.pop() if _LAST_RANK else None


def rank_text(rank: dict) -> str:
    """The ``zeta rank`` row: ``6 of 6 kept per q (rcond 1e-08)``, or ``(zeta_rank 6)``."""
    lo, hi = int(rank["kept_min"]), int(rank["kept_max"])
    kept = str(lo) if lo == hi else f"{lo}-{hi}"
    ratio, number = ratio_and_number(rank["rcond"])
    return f"{kept} of {int(rank['n_log'])} kept per q (" + (f"zeta_rank {number})" if number else f"rcond {ratio:.0e})")


def _host(a):
    """A program output as NumPy; a replicated one is read from this process's own copy."""
    if getattr(a, "is_fully_replicated", False):
        return np.asarray(a.addressable_data(0))
    return np.asarray(jax.device_get(a))
