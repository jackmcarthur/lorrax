"""Self-consistent QSGW iteration map.

A single ``state → state`` step :func:`gw_iteration_map` and a small
Python-loop driver :func:`run_self_consistency` that wraps it.  The
state is :class:`SCState` carrying ``H_qp_dft_mnk`` in the **original
DFT basis** (so the iteration carry has a fixed coordinate system;
Anderson mixing composes meaningfully).  Every iteration:

1. Diagonalize ``H_qp_dft`` → ``(E_qp, U_qp)`` where
   ``U_qp[k, m, n] = ⟨DFT_m | QP_n⟩``.
2. Rotate the **original** DFT wfn bundle to the new QP basis via
   :func:`wavefunction_bundle.rotate_wavefunctions` (no cumulative
   U-product, no drift).
3. Recompute χ₀ → W → Σ_xc with the rotated wfns
   (:func:`sigma_dispatch.compute_sigma_xc`, mode-orthogonal).
4. Rotate ``(V_H + Σ_xc)`` back to the DFT basis and form
   ``H_qp_dft = kin_ion_dft + (V_H + Σ_xc)_dft``.

The iteration map is a pure function: ``state → state``.  The body has
no closure capture of mutable bundles; it composes trivially with
Anderson mixing or future ``jax.lax.scan`` migration.

Active / inactive partition
---------------------------
The carry ``H_qp_dft`` is sized ``(nk, nb_active, nb_active)`` where
the **active subspace** is ``band_slices.sigma = [b0, b3)`` — the bands
``kin_ion.h5`` was generated for and the bands :mod:`cohsex_sigma` /
:mod:`ppm_pipeline` compute Σ for.  Bands above ``b3`` keep their DFT
ψ throughout SC iteration.  Iteration 1 also keeps their DFT energies
exactly; later iterations apply the current conduction scissor to the
logical sum-band tail ``[b3, b4_user)`` before rebuilding χ₀ and Σ.
Mesh-padding slots ``[b4_user, b4)`` remain untouched.

Robustness assumptions for the active-space partition:

- **Insulator with sorted DFT bands**: robust.  ψ rotation within the
  active subspace preserves orthonormality with the inactive bands
  (block-diagonal U on nb_full).
- **Active block aligned with kin_ion file**: validated by the shape
  match ``kin_ion.shape[1:] == (nb_sigma, nb_sigma)`` at iteration
  init time.
- **Metallic occupations and band-window policy** follow the current-state
  rules in ``docs/self_consistency.md``; DFT band identity is not sorted
  eigenvalue position.
- **Carry over multiple iterations**: ``U_qp`` is recomputed from the
  carry each iteration, so there's no accumulated U-product drift.

"""

from __future__ import annotations

import functools as _functools
import itertools as _itertools
import logging
import os
import time
import weakref as _weakref
from dataclasses import dataclass, replace
from typing import Callable, NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import timing
from common.log import get_logger, message, record

log = get_logger(__name__)

from . import sc_report
from lxkit import ordered_sum
from common.collectives import device_put_process_local
from distrib_la import mesh_key
from common.units import RYD_TO_EV
from .band_partition import (
    BandPartition)
from .efermi import (OCCUPATION_CLAMP_TOL_DEFAULT
                     as _OCCUPATION_CLAMP_TOL_DEFAULT, OccupationState)
from .gw_config import ComputeMode, HeadCorrection, sigma_classification_window_ev
from .scissor import (ScissorFit, apply_conduction_scissor_to_tail,
                      classify_scissor_bands, fit_scissor)
from .sigma_dispatch import (
    SIGMA_KSET_FULL_BZ, SIGMA_KSET_STAR_WEDGE, SigmaResult,
    compute_sigma_xc, sigma_result_on_kset)
from .wavefunction_bundle import (
    BandSlices, Wavefunctions, rotate_wavefunctions)


# ---------------------------------------------------------------------------
# Convergence: max|dE| over the NON-SCISSORED bands
# ---------------------------------------------------------------------------

#: A state moving more than this at the last map is named in the
#: non-convergence block (owner 2026-09-29); fixed, not a deck key.
NONCONVERGENCE_LARGE_MOVE_EV = 20.0e-3

@dataclass(frozen=True)
class ConvergenceVerdict:
    """One convergence decision, with the numbers it was made from.

    ``max_abs_ev`` IS THE TEST; the two RMS figures are reported only.
    They travel together, and print together, because they are different
    tests and the looser one has historically been the one on screen: an
    RMS can sit comfortably under a cutoff that a single band is far
    above.
    """

    converged: bool
    max_abs_ev: float        # L-inf over the non-scissored bands -- THE test
    rms_protected_ev: float  # RMS over the same set   -- reported only
    rms_all_ev: float        # RMS over ALL active bands -- the legacy number
    n_protected: int
    n_total: int
    worst_k: int
    worst_band: int
    cutoff_ev: float
    #: The stall rule fired (label-free residual flat over 12 maps).
    #: Always paired with converged=False.
    stalled: bool = False
    #: States within the Sigma(E)/Sigma(0) jump of a sampled-grid edge
    #: (``qsgw_utils.sigma_grid_edge_ambiguity``): there the map is
    #: discontinuous and the fixed point reached depends on the path.
    edge_ambiguous: int = 0
    edge_ambiguous_detail: str = ""
    #: Median |dE| over ALL active states (every k, every band, scissored
    #: included) -- the non-convergence block's headline number.
    median_abs_all_ev: float = float("nan")
    #: 0-based active columns where some k-state of the criterion set moved
    #: by more than :data:`NONCONVERGENCE_LARGE_MOVE_EV`; and by at least
    #: ``cutoff_ev``, i.e. failed the test.
    bands_over_large_move: tuple[int, ...] = ()
    bands_over_cutoff: tuple[int, ...] = ()

    def nonconvergence_lines(self, *, band_offset: int,
                             n_maps: int) -> tuple[str, ...]:
        """The block printed when the SC budget ends without convergence.

        Bands are 1-based DFT band indices (``band_offset`` = first active
        band, 0-based); k is not listed.  The band lists cover the criterion
        set only, so every band named under the cutoff is one that keeps
        the run from converging.
        """
        def bands(cols):
            mask = np.zeros(self.n_total, dtype=bool)
            mask[list(cols)] = True
            return _band_ranges(mask, band_offset=band_offset)
        return (
            f"  SC NOT CONVERGED: last map of {n_maps} GW map calls",
            f"    median |dE| over all states = "
            f"{self.median_abs_all_ev * 1e3:.4f} meV",
            f"    non-scissored bands with a state moving > "
            f"{NONCONVERGENCE_LARGE_MOVE_EV * 1e3:.0f} meV: "
            f"{bands(self.bands_over_large_move)}",
            f"    non-scissored bands with a state moving >= sc_tol_ev = "
            f"{self.cutoff_ev * 1e3:.4g} meV: {bands(self.bands_over_cutoff)}",
        )

    def summary(self) -> str:
        """The log line.  Says which number is the test and which is not."""
        return (
            f"max|dE| = {self.max_abs_ev:.6f} eV over {self.n_protected} "
            f"non-scissored bands (CRITERION, cutoff {self.cutoff_ev:.6f} eV; "
            f"worst k={self.worst_k} band={self.worst_band}) | "
            f"RMS_nonscissored = {self.rms_protected_ev:.6f} eV, "
            f"RMS_all({self.n_total}) = {self.rms_all_ev:.6f} eV "
            f"(diagnostics, NOT the criterion) | "
            f"{'CONVERGED' if self.converged else ('STALLED at floor, not converged' if self.stalled else 'not converged')}"
            + (f" | fixed point NOT UNIQUE: {self.edge_ambiguous} state(s) within "
               f"the Sigma(E)/Sigma(0) jump of a Sigma-grid edge "
               f"({self.edge_ambiguous_detail})" if self.edge_ambiguous else ""))


@dataclass(frozen=True)
class SCMapGain:
    """Adjacent-map response of on-shell correlation Sigma to input E.

    The gain is the ratio of the two L-infinity changes over the current
    map's non-scissored set.  ``worst_k``/``worst_band`` locate the state
    attaining the numerator.  This is an output-only diagnostic: no SC
    decision, damping, or refusal reads it (TASTE 59).
    """

    gain: float
    max_dsigma_mev: float
    max_de_mev: float
    worst_k: int
    worst_band: int
    worst_de_mev: float

    def summary(self) -> str:
        """Return the stable one-line SC log spelling."""
        return (
            "SC map gain: max |dSigma_on-shell| / max |dE_in| = "
            f"{self.gain:.6g} (worst k={self.worst_k} "
            f"band={self.worst_band}: dSigma={self.max_dsigma_mev:.6f} meV "
            f"/ dE={self.worst_de_mev:.6f} meV)")

    def stamp(self) -> str:
        """Return the machine-readable eqp-iteration comment."""
        return (
            f"sc_map_gain={self.gain:.12e}; "
            f"max_abs_dSigma_on_shell_mev={self.max_dsigma_mev:.12e}; "
            f"max_abs_dE_in_mev={self.max_de_mev:.12e}; "
            f"worst_k={self.worst_k}; worst_band_1based={self.worst_band}; "
            f"worst_state_abs_dE_in_mev={self.worst_de_mev:.12e}")


def measure_sc_map_gain(
    e_input_ev: np.ndarray,
    sigma_on_shell_ev: np.ndarray,
    previous_e_input_ev: np.ndarray,
    previous_sigma_on_shell_ev: np.ndarray,
    non_scissored_mask: np.ndarray,
    *,
    band_offset: int = 0,
) -> SCMapGain:
    """Measure the adjacent SC-map gain on host arrays.

    Parameters
    ----------
    e_input_ev, previous_e_input_ev
        ``(nk, nb)`` map-input eigenvalues in eV.
    sigma_on_shell_ev, previous_sigma_on_shell_ev
        ``(nk, nb)`` complex correlation self-energy evaluated by the two
        consecutive maps, in eV.  The SC driver passes its retained
        ``SigmaResult.sigma_c_at_dft_diag_ev`` tables, matching the
        2026-09-03 SCDIAG/METALSC definition.
    non_scissored_mask
        ``(nb,)`` bool, the current map's ``protected | in_range`` set.
    band_offset
        Zero-based offset of the active Sigma window in the WFN band table.

    Returns
    -------
    SCMapGain
        Output-only gain and its numerator-owning state.  A zero input
        motion yields ``nan`` rather than manufacturing contraction.
    """
    e_now = np.asarray(e_input_ev, dtype=np.float64)
    e_prev = np.asarray(previous_e_input_ev, dtype=np.float64)
    sigma_now = np.asarray(sigma_on_shell_ev, dtype=np.complex128)
    sigma_prev = np.asarray(
        previous_sigma_on_shell_ev, dtype=np.complex128)
    if not (e_now.shape == e_prev.shape == sigma_now.shape
            == sigma_prev.shape):
        raise ValueError(
            "measure_sc_map_gain: consecutive E/Sigma tables must have the "
            f"same (k, band) shape; got E={e_now.shape}/{e_prev.shape}, "
            f"Sigma={sigma_now.shape}/{sigma_prev.shape}.")
    mask = np.asarray(non_scissored_mask, dtype=bool)
    if mask.shape not in ((e_now.shape[1],), e_now.shape):
        raise ValueError(
            "measure_sc_map_gain: non_scissored_mask has shape "
            f"{mask.shape}, expected ({e_now.shape[1]},) or {e_now.shape}.")
    mask = np.broadcast_to(mask, e_now.shape)
    if not mask.any():
        raise ValueError("measure_sc_map_gain: the non-scissored set is empty; "
                         "the map gain is undefined.")
    de = np.abs(e_now - e_prev)
    dsigma = np.abs(sigma_now - sigma_prev)
    max_de_ev = float(np.max(de[mask]))
    worst_k, worst_column = np.unravel_index(
        int(np.argmax(np.where(mask, dsigma, -np.inf))), dsigma.shape)
    worst_band = int(band_offset + worst_column + 1)
    max_dsigma_ev = float(dsigma[worst_k, worst_column])
    gain = (max_dsigma_ev / max_de_ev
            if max_de_ev > 0.0 else float("nan"))
    return SCMapGain(
        gain=gain,
        max_dsigma_mev=max_dsigma_ev * 1.0e3,
        max_de_mev=max_de_ev * 1.0e3,
        worst_k=worst_k,
        worst_band=worst_band,
        worst_de_mev=float(de[worst_k, worst_column]) * 1.0e3,
    )


@dataclass(frozen=True)
class FixedSigmaEVSCResult:
    """Converged fixed-Sigma eigenvalue-self-consistent QP ladder.

    ``U_dft_to_qp`` uses the driver-wide column convention
    ``U[k,m,n] = <DFT_m|QP_n>``.  It is retained on the two-dimensional
    band mesh; only the much smaller energy ladder is brought to the host.
    """

    energies_ry: np.ndarray
    U_dft_to_qp: jax.Array
    iterations: int
    residual_ev: float


def protected_band_convergence(
    e_new_ev: np.ndarray,
    e_prev_ev: np.ndarray,
    protected_mask: np.ndarray,
    in_range_mask: np.ndarray,
    cutoff_ev: float,
) -> ConvergenceVerdict:
    """Has every NON-SCISSORED band moved by less than ``cutoff_ev``?

    ``e_*_ev`` are ``(nk, nb_active)`` eV indexed by map-0 QP identity: the
    SC caller puts each identity's input and output at the same sorted
    column, unaveraged.
    The test set is the current per-k ``protected_mask | in_range_mask``: full
    protected diagonals plus the unprotected in-range diagonals.

    WHY SCISSORED BANDS ARE EXCLUDED.  Their energies are alpha*E_DFT +
    beta with the coefficients refitted each iteration FROM the in-range
    corrections, so including them re-counts in-range drift through the
    fit rather than measuring anything new.

    THE TEST IS L-INFINITY, NOT RMS.  "All these bands change by less than
    the cutoff" is a statement about the WORST band.  The RMS figures come
    back in the verdict for reporting and are never compared to the cutoff.
    """
    e_new = np.asarray(e_new_ev, dtype=np.float64)
    e_prev = np.asarray(e_prev_ev, dtype=np.float64)
    if e_new.shape != e_prev.shape:
        raise ValueError(
            f"protected_band_convergence: energy shapes disagree, "
            f"{e_new.shape} vs {e_prev.shape}.")
    prot = np.asarray(protected_mask, dtype=bool)
    inr = np.asarray(in_range_mask, dtype=bool)
    for name, m in (("protected_mask", prot), ("in_range_mask", inr)):
        if m.shape not in ((e_new.shape[1],), e_new.shape):
            raise ValueError(
                f"protected_band_convergence: {name} has shape {m.shape}; "
                f"expected ({e_new.shape[1]},) or {e_new.shape}.")
    mask = np.broadcast_to(prot | inr, e_new.shape)
    delta = np.abs(e_new - e_prev)
    rms_all = float(np.sqrt(np.mean(delta ** 2)))
    n_protected = int(np.any(mask, axis=0).sum())
    if not mask.any():
        raise ValueError(
            "protected_band_convergence: the band partition leaves ZERO "
            "non-scissored bands; widen sigma_omega_min_ev / "
            "sigma_omega_max_ev so some active band lies on the Sigma grid.")
    d_prot = delta[mask]
    max_abs = float(d_prot.max())
    rms_prot = float(np.sqrt(np.mean(d_prot ** 2)))
    worst_k, worst_band = np.unravel_index(
        int(np.argmax(np.where(mask, delta, -np.inf))), delta.shape)
    moved = np.where(mask, delta, 0.0)
    return ConvergenceVerdict(
        converged=bool(max_abs < float(cutoff_ev)),
        max_abs_ev=max_abs,
        rms_protected_ev=rms_prot,
        rms_all_ev=rms_all,
        n_protected=n_protected,
        n_total=int(e_new.shape[1]),
        worst_k=int(worst_k),
        worst_band=worst_band,
        cutoff_ev=float(cutoff_ev),
        median_abs_all_ev=float(np.nanmedian(delta)),
        bands_over_large_move=tuple(int(b) for b in np.flatnonzero(
            np.any(moved > NONCONVERGENCE_LARGE_MOVE_EV, axis=0))),
        bands_over_cutoff=tuple(int(b) for b in np.flatnonzero(
            np.any(moved >= float(cutoff_ev), axis=0))),
    )


class _Converged(Exception):
    """Internal: stop the accelerated solve (criterion met, or stalled).

    The solver loop has no convergence callback, and the criterion is an
    L-infinity norm on EIGENVALUES (eV) rather than anything the solver
    can express, so it is signalled out of ``residual_fn``.  Carries the
    state so the caller need not reconstruct it.
    """

    def __init__(self, state: "SCState", verdict: ConvergenceVerdict):
        super().__init__(verdict.summary())
        self.state = state
        self.verdict = verdict


# ---------------------------------------------------------------------------
# State + inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SCInputs:
    """Quantities held constant across self-consistent iterations.

    The wfn bundle here is the **original DFT bundle** — the iteration
    map rotates copies of it on demand and never mutates it.

    ``partition`` is ``BandPartition.all_protected(nb_active)``: every
    identity of the QP window keeps its full QSGW Sigma (owner rule
    2026-09-22), so the cold DFT seed starts from it and map 0 confirms it.

    ``e_dft_active_kn_ry`` and ``valence_mask_active_kn`` feed the
    sum-band tail fit; they are constant across iterations
    (DFT band identities + occupation labels don't move).
    """

    wfns_dft: Wavefunctions
    V_q: jax.Array
    kin_ion_dft: jax.Array
    # ``gw.head_channel.HeadChannel`` or None.  Carried per-iteration because
    # every SC iteration re-solves W from the SAME V_q, so the Coulomb
    # placement has to travel with it or iteration 2 would quietly revert to
    # the default placement while iteration 1 used the deck's.
    head_channel: object
    quad: object             # static minimax quadrature for χ₀
    e_ref: float
    static_head_terms: object | None
    head_resolver: object
    # Driver-owned screening seam.  The ordinary driver passes the canonical
    # producer; a certified-fit harness passes its already-resolved reuse
    # provider.  Keeping the callable explicit makes the SC loop use the same
    # source owner as the one-shot stage instead of importing a second path.
    screening_model_fn: Callable
    config: object
    meta: object
    mesh_xy: Mesh
    sym: object
    wfn: object              # WFNReader (for vbm/efermi anchor + paths)
    centroid_indices: object  # ISDF centroid set — IBZ resolve for the static W
    band_slices: BandSlices
    input_dir: str
    partition: BandPartition
    e_dft_active_kn_ry: jax.Array      # (nk, nb_active) DFT energies for the tail fit
    valence_mask_active_kn: jax.Array  # (nk, nb_active) bool — tail fit val/cond split
    material_class: str
    #: IBZ ⇄ full-BZ map for BAND-INDEX quantities.  ``None`` ⇒ the loop
    #: runs entirely on the full BZ, which is what every result before
    #: 2026-08-04 did and what the one-shot equivalence gate pins.  When
    #: given, H / E / U / the carried state and retained Sigma tables live
    #: on the star wedge.  Sigma is temporarily built on the full BZ — it
    #: comes from an FFT over the k-grid — then crosses the map's one output
    #: seam (decisions.md, TRS veto scope).
    kstar: object | None = None
    wfns_transverse: Wavefunctions | None = None
    bispinor_v_q_path: str | None = None
    mu_bases: tuple | None = None
    photon_g0_vectors: tuple | None = None
    #: Validated, device-resident nearest-neighbour links + exact DFT
    #: velocity.  None preserves the historical fixed-DFT head path exactly.
    parallel_transport: object | None = None
    #: Immutable DFT S/Y/Z response used by ``head_correction=full`` when
    #: ``sc_head_update=off``.  Built once on the shared screening plan, not
    #: rebuilt in every map call; the resident W still supplies the one fold.
    fixed_dft_head_response: object | None = None
    #: One-entry source-resolution cache for certified-fit reuse.  It is
    #: populated at map 0 only after the exact JAX-built entry occupation
    #: state exists; later maps read the path as immutable grid provenance.
    screening_seed_cache: dict | None = None
    #: Run-local dynamic-Sigma quadrature receipts.  None for one-shot and
    #: one-map SC diagnostics; a multi-map SC run fills these on map 0 and
    #: reuses the exact node arrays thereafter.  A window that escapes its
    #: padded certificate, or a new window name, gets its rule rebuilt and
    #: the rebuild is counted in the planner receipt (2026-09-03).
    fixed_quadrature_session: dict | None = None
    #: Opaque artifact-provenance receipts resolved once by gw_init.  MPA
    #: screening validates both on every map; the SC loop must not reopen or
    #: independently fingerprint the source WFN/zeta artifacts.
    wfn_fingerprint_binding: object | None = None
    charge_zeta_identity: dict | None = None
    hl_zeta_source: object | None = None
    V_q_scr: object | None = None
    tensors_filename: str | None = None
    #: Origin of the initial Hamiltonian carry.  This labels snapshot
    #: provenance and tells map 0 whether the supplied partition was already
    #: classified from that carry; every map still solves its own occupations.
    initial_state_role: str = "dft_seed"
    #: The deck's ``sc_initial_qp_rotations_file``, resolved; an
    #: authenticated ``sc_checkpoint.h5`` beside it resumes the loop (§8).
    initial_seed_path: str | None = None
    #: The deck's ``sc_initial_qp_wfn_file``, resolved (cross-geometry QP
    #: seeding; when fingerprints differ, ``initial_state_role`` is
    #: ``"external_qp_geometry_transfer"`` and sibling checkpoints are skipped).
    initial_seed_wfn_path: str | None = None
    print_fn: Callable = print
    # Selected ladder/iteration/verdict lines go to the driver's production
    # record.  Component chatter remains on ``print_fn`` and can still be
    # sunk when ``debug=false``.
    record_fn: Callable | None = None


def _freeze_core_block_to_dft(H, e_dft_kn_ry, n_frozen):
    """Hold bands ``[0, n_frozen)`` at the DFT Hamiltonian block.

    In the DFT basis that block is ``diag(E_DFT)`` with no coupling to the
    other bands, so the frozen states keep their DFT energies and orbitals
    exactly.  Only the logical ``[:n_frozen]`` energies are read; padded
    carrier columns are untouched.
    """
    nb = H.shape[-1]
    idx = jnp.arange(nb)
    frozen = idx < int(n_frozen)
    either = frozen[:, None] | frozen[None, :]
    H = jnp.where(either[None], jnp.zeros((), H.dtype), H)
    e = jnp.asarray(e_dft_kn_ry)[:, :int(n_frozen)].astype(H.dtype)
    diag = jnp.diagonal(H, axis1=-2, axis2=-1).at[:, :int(n_frozen)].set(e)
    return H.at[:, idx, idx].set(diag)


@jax.jit
def _pin_semicore_block_to_dft(H, e_dft_kn_ry, pin_kn):
    """``sc_semicore = dft``: the coarse block of H is the DFT block.

    ``pin_kn`` names DFT labels (the fixed basis H is carried in), so the pin
    is on the projector P_S onto the DFT semicore orbitals and is untouched
    by the QP rotation: H_ss' = delta_ss' E_DFT_s; every protected-semicore
    element H_ps is kept (mixing).  Elementwise, so it keeps H's sharding.
    """
    both = pin_kn[:, :, None] & pin_kn[:, None, :]
    eye = jnp.eye(H.shape[-1], dtype=bool)[None]
    dft = jnp.where(eye, e_dft_kn_ry.astype(H.dtype)[:, :, None],
                    jnp.zeros((), H.dtype))
    return jnp.where(both, dft, H)


@dataclass(frozen=True)
class SCMapScreeningArtifacts:
    """Screening artifacts owned by one completed QSGW map evaluation.

    These three values belong to the same map evaluation, and the static
    terms are the exact ones passed to that map's Sigma build.  Under FULL,
    the head and terms are folded through this map's exact static/probe W
    role table.  Keeping the artifacts together prevents a restart writer from
    pairing a final head with a seed/previous W.  Only the static W is
    retained; probe-frequency W is not restart-owned and must not survive
    the map.

    ``static_w`` stays in its producer's two-dimensional mesh sharding.  The
    driver persists it once, immediately after the solver accepts this map,
    then drops it before the post-SC artifact builds.
    """

    static_w: object | None
    iteration_head: object | None
    static_head_terms: object | None
    #: This map's tangential model handle (``W_by_role["tangential"]``);
    #: the accepted final map's is evaluated at omega = 0 for ``W0_qmunu``.
    tangential: object | None = None
    #: ``(qsgw_head.QPVelocity, U, E_QP, nb_logical)`` of this map's head,
    #: the operands of ``dipole_qsgw.h5`` (``qsgw_head.write_qsgw_dipole``);
    #: ``None`` on a run with no velocity head.
    qsgw_velocity: tuple | None = None
    #: For SC ``screening_diagrams = w_bse``: this map's RPA static rung
    #: (compact IBZ ``QirrOperator``) and its static RPA head, persisted once
    #: as ``W0_qmunu``/``whead`` (stamped ``w_rpa``) after convergence.
    rpa_static_w: object | None = None
    rpa_static_head: object | None = None
    #: For SC ``screening_diagrams = w_bse`` under ``cohsex`` / ``gn_ppm``:
    #: this map's ladder ``W(0)``, persisted beside ``W0_qmunu`` as
    #: ``W0_ladder_qmunu``/``whead_ladder`` after convergence.
    ladder_static_w: object | None = None


@dataclass(frozen=True)
class SCExactHartree:
    """Caller-owned direct field rebuilt from one SC map's orbitals.

    Every retained matrix is on the loop's k-set in the original DFT basis.
    Keeping the scalar and transverse pieces separate preserves
    ``sigma_mnk.h5``'s decomposition; :attr:`total` is the only combination
    that enters the Hamiltonian.
    """

    scalar_dft: jax.Array
    transverse_dft: jax.Array | None
    efermi_ry: float

    @property
    def total(self):
        if self.transverse_dft is None:
            return self.scalar_dft
        return self.scalar_dft + self.transverse_dft


@_functools.partial(jax.jit, donate_argnums=(0,))
def _add_exact_scalar_hartree(base, scalar):
    """Add a caller-owned scalar direct field into a dead matrix buffer."""
    return base + scalar


@_functools.partial(jax.jit, donate_argnums=(0,))
def _add_exact_four_current_hartree(base, scalar, transverse):
    """Fuse V_H + H_T into ``base`` without materialising their sum."""
    return base + scalar + transverse


@dataclass(frozen=True)
class SCOutputs:
    """Output-only records captured from one map call.

    Purely for the final output writers (``run_sc_driver``'s finalize,
    ``dump_sigma_omega_h5_final``, ``dump_qp_wfn_artifacts``, the per-map
    snapshot); nothing here feeds the next fixed-point evaluation.

    ``sigma_result``, ``sigma_basis_U`` and ``exact_hartree_dft`` are all on
    the LOOP's k-set and must agree.  Σ is built on the full BZ because its
    k-grid FFT needs every point; the map's one output seam selects every
    retained table together.  ``sigma_basis_U`` is the DFT→QP unitary that
    DEFINED the basis ``sigma_result`` was computed in (the eigh of the
    *previous* carry) — the writer must rotate Σ back to DFT with THIS U,
    not the converged U of the final carry: the two agree only at
    convergence, and using the converged U mis-rotates Σ_x/V_H whenever the
    loop stops before the fixed point (maximally so at max_iter=1, where the
    correct U is the identity).
    """

    sigma_result: SigmaResult
    sigma_basis_U: jax.Array     # (nk_loop, nb, nb) ⟨DFT_m|QP_n⟩
    tail_scissor_fit: ScissorFit | None
    screening: SCMapScreeningArtifacts
    exact_hartree_dft: SCExactHartree | None = None
    identity: dict | None = None  # map-0 overlap readout; never fed to F(H)


@dataclass(frozen=True)
class SCDriverResult:
    """Final, basis-labelled products returned to :mod:`gw.gw_jax`."""

    sigma_result_dft: SigmaResult
    sigma_total_dft: jax.Array
    qp_energies_ry: np.ndarray  # accepted map's output = eqp0/eqp1.dat, loop k set
    rms_history_ev: list[float]
    rotations_written: bool
    static_head_terms_dft: object | None
    head_sigma_diag_dft_w_kn_ry: object | None


@dataclass(frozen=True)
class SCState:
    """State carried across self-consistent iterations.

    K-SET INVARIANT (with ``SCInputs.kstar``): ``H_qp_dft`` and every
    k-indexed object in ``outputs`` are on the LOOP's k-set — the star wedge
    when a non-identity map is given (see :class:`SCOutputs`).

    The primary iteration carry is ``H_qp_dft``.  When metallic occupations
    are enabled, ``occupation_state`` is the ONE per-iteration
    ``gw.efermi.OccupationState`` (padded parallel-transport head window,
    fixed-N μ, family, width, hash) plus its derived tetrahedron
    Fermi-surface table: iteration i's first-half consumers read the values
    produced only at the END of iteration i-1.  They are deliberately not
    installed in the wavefunction bundle: on a metallic WFN
    the state is threaded explicitly into screening (build_mpa_fit) and
    Sigma (compute_sigma_xc); insulating decks pass None and keep the
    historical occupations bit-exactly.

    ``outputs`` (an ``SCOutputs`` record) is purely for the final output
    writers; it does not feed the next iteration.  Its ``sigma_basis_U``
    is the DFT→QP unitary that DEFINED the basis ``sigma_result`` was
    computed in (the eigh of the *previous* carry) — the writer must
    rotate Σ back to DFT with THIS U, not the converged U of the final
    carry: the two agree only at convergence, and using the converged U
    mis-rotates Σ_x/V_H whenever the loop stops before the fixed point
    (maximally so at max_iter=1, where the correct U is the identity).
    """

    H_qp_dft: jax.Array              # (nk, nb_active, nb_active) Ry, DFT basis
    iteration: int
    # The previous map's structural band decision.  Re-anchoring still uses
    # this map's spectrum and Fermi level; this one-bit memory supplies only
    # the Schmitt deadband at the moving window edge.
    partition: BandPartition | None = None
    # DIAGNOSTIC continuity only (mu-drift log): the map ENTRY-solves its
    # own occupation state from the spectrum of the H it is handed, so
    # correctness never depends on these two fields — F(H) is a self-map
    # of H alone, which is what rCROP's trial/accept trajectory assumes.
    occupation_state: OccupationState | None = None  # full-BZ, padded PT head manifold
    head_surface_weight_kn: jax.Array | None = None  # Nk * tetrahedron delta(E-mu)
    outputs: SCOutputs | None = None
    convergence_verdict: ConvergenceVerdict | None = None
    # The previous map's quasiparticle weights Z_n = 1/(1 - dReSigma_nn/dw)
    # at each identity's own energy, (nk_loop, nb_active) in DFT-identity
    # order: the sum-band tail's fit weights (owner 2026-09-24) and the
    # quasiparticle set of the Sigma support (gw.qp_support).  Sigma of a
    # map exists only after its tail feeds chi0/W, so the weights ride the
    # carry one map behind, like ``partition``; None (map 0) is unit weight.
    tail_z_kn: np.ndarray | None = None
    # eigvalsh(F(H_in)) of the map this state closes, loop k-set, eV: the
    # spectrum its eqp snapshot wrote.  Set on the returned final state only;
    # the run's eqp0.dat/eqp1.dat are this array (``_write_sc_result_eqp``).
    map_output_ev: np.ndarray | None = None
    # Eigenvalues (nk_loop, nb_active) in Ry of this map's INPUT Hamiltonian
    # H_qp_dft, recorded by ``gw_iteration_map`` from its single eigensolve so
    # ``_run_anderson`` / ``run_self_consistency`` reuse them instead of
    # re-diagonalizing the exact same Hermitian H a second time.
    input_eigvals_ry: np.ndarray | None = None
    # Optional precomputed ``(E_qp_ry, U_qp)`` for ``H_qp_dft`` handed INTO
    # ``gw_iteration_map`` when the caller already diagonalized ``H_qp_dft``;
    # never retained on ``state_out``.
    input_eigensystem: tuple | None = None


def _sc_output_tables_on_loop_kset(
    sigma_result: SigmaResult,
    delta_h_qp_full,
    delta_h_qp_unextrap_full,
    sigma_basis_U_full,
    exact_hartree_full: SCExactHartree | None,
    static_head_full,
    kstar,
) -> tuple[
        SigmaResult, jax.Array, SCExactHartree | None, jax.Array,
        jax.Array | None, object | None]:
    """Assemble retained SC outputs at the map's sole k-set seam.

    ``compute_sigma_xc`` and density-SC Hartree construction necessarily run
    on the full BZ.  Nothing beyond this function may select an individual
    retained Sigma table: the complete :class:`SigmaResult`, its defining
    DFT→QP rotation, the paired exact-Hartree components and the static head
    terms Sigma was built with move to the loop k-set together.  The two
    Hamiltonian updates are formed before this call and selected first: that
    preserves the incumbent arithmetic order (form the full-BZ sum, then take
    its loop rows) bit for bit.
    """
    if kstar.is_identity:
        delta_h_qp = delta_h_qp_full
        delta_h_qp_unextrap = delta_h_qp_unextrap_full
        sigma_loop = sigma_result_on_kset(
            sigma_result, kset=SIGMA_KSET_FULL_BZ, nk=kstar.nk_full)
        U_loop = sigma_basis_U_full
        exact_loop = exact_hartree_full
        static_head_loop = static_head_full
    else:
        # Keep these two takes ahead of the retained-table takes.  The update
        # is the numerical product of the map; selecting its already-formed
        # full-BZ sum is the established, trajectory-pinned operation.
        delta_h_qp = kstar.select(delta_h_qp_full)
        delta_h_qp_unextrap = (
            kstar.select(delta_h_qp_unextrap_full)
            if delta_h_qp_unextrap_full is not None else None)
        sigma_loop = sigma_result_on_kset(
            sigma_result, kset=SIGMA_KSET_STAR_WEDGE, nk=kstar.nk_irr,
            select_rows=kstar.select)
        U_loop = kstar.select(sigma_basis_U_full)
        exact_loop = (
            None if exact_hartree_full is None else
            replace(
                exact_hartree_full,
                scalar_dft=kstar.select(exact_hartree_full.scalar_dft),
                transverse_dft=(
                    kstar.select(exact_hartree_full.transverse_dft)
                    if exact_hartree_full.transverse_dft is not None
                    else None),
            )
        )
        # A (nb,) head diagonal holds for every k; (nk, nb) ones are selected.
        static_head_loop = None if static_head_full is None else replace(
            static_head_full, **{
                name: kstar.select(getattr(static_head_full, name))
                for name in ("sigma_x_diag", "sigma_sx_diag",
                             "sigma_sx_minus_x_diag", "sigma_coh_diag")
                if np.ndim(getattr(static_head_full, name)) == 2})

    if int(np.shape(U_loop)[0]) != int(kstar.nk_irr):
        raise ValueError(
            "SC output seam: Sigma-basis rotation has "
            f"{np.shape(U_loop)[0]} rows, expected {kstar.nk_irr} on the "
            "loop k-set")
    if exact_loop is not None:
        expected_bands = tuple(int(n) for n in np.shape(delta_h_qp)[-2:])
        for name in ("scalar_dft", "transverse_dft"):
            value = getattr(exact_loop, name)
            if value is None:
                continue
            if int(np.shape(value)[0]) != int(kstar.nk_irr):
                raise ValueError(
                    f"SC output seam: exact Hartree {name} has "
                    f"{np.shape(value)[0]} rows, expected {kstar.nk_irr}")
            if tuple(int(n) for n in np.shape(value)[-2:]) != expected_bands:
                raise ValueError(
                    f"SC output seam: exact Hartree {name} has band matrix "
                    f"{np.shape(value)[-2:]}, expected logical SC matrix "
                    f"{expected_bands}")
    return (
        sigma_loop, U_loop, exact_loop, delta_h_qp,
        delta_h_qp_unextrap, static_head_loop)


# ---------------------------------------------------------------------------
# Initial state from DFT
# ---------------------------------------------------------------------------

def _carry_sharding(nb: int, mesh: Mesh) -> NamedSharding:
    """2-D band-sharded ``P(None, 'x', 'y')`` carry layout when divisible, else replicated."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if int(nb) % px == 0 and int(nb) % py == 0:
        return NamedSharding(mesh, _band_rotation_spec())
    return NamedSharding(mesh, P(None, None, None))


_DIAG_HAMILTONIAN_CACHE: dict = {}


def _sc_mesh_key(mesh: Mesh) -> tuple:
    """Stable hashable cache key for ``mesh`` (never ``id(mesh)``)."""
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import mesh_key
    return mesh_key(mesh)


def _diag_hamiltonian_on_device(enk_ry: np.ndarray, mesh: Mesh) -> jax.Array:
    """Build ``diag(enk_ry)`` directly on device at :func:`_carry_sharding`.

    Avoids materializing a dense ``(nk, nb, nb)`` complex128 host matrix
    (230 GB at ``nk=144, nb=10000``) while placing the initial SC carry directly
    at ``P(None, 'x', 'y')`` when divisible.
    """
    enk_np = np.ascontiguousarray(enk_ry, dtype=np.float64)
    nb = int(enk_np.shape[1])
    out_sh = _carry_sharding(nb, mesh)
    rep2 = NamedSharding(mesh, P(None, None))
    key = (mesh_key(mesh), nb, out_sh.spec)
    fn = _DIAG_HAMILTONIAN_CACHE.get(key)
    if fn is None:
        if len(_DIAG_HAMILTONIAN_CACHE) >= 32:
            _DIAG_HAMILTONIAN_CACHE.clear()

        @jax.jit(out_shardings=out_sh)
        def fn(e_kn):
            idx = jnp.arange(nb)
            mask = (idx[:, None] == idx[None, :])[None, :, :]
            return jnp.where(mask, e_kn.astype(jnp.complex128)[:, :, None],
                             jnp.zeros((), dtype=jnp.complex128))

        _DIAG_HAMILTONIAN_CACHE[key] = fn
    return fn(device_put_process_local(enk_np, rep2))


def make_initial_state_from_dft(inputs: SCInputs) -> SCState:
    """``H_qp_dft^(0) = diag(E_DFT)`` on the active subspace.

    Iteration 1's ``eigh`` of a diagonal matrix returns ``(E_DFT, U=I)``
    so the first Σ-pipeline call uses the unrotated DFT wfns and "one
    iteration of QSGW" reduces exactly to one-shot G0W0 at E=E_DFT.
    """
    from common.wfn_transforms import get_enk_bandrange
    enk_dft, _ = get_enk_bandrange(
        inputs.wfn, inputs.sym,
        inputs.band_slices.sigma_range, inputs.band_slices.sigma_range,
        nspinor=inputs.meta.nspinor)
    enk_dft_ry = np.asarray(enk_dft, dtype=np.float64)
    # The carried state lives on whatever k-set the loop runs on.  With a
    # k-star map that is the IBZ, so energies are selected here ONCE rather than
    # every iteration; diag(E_DFT) is star-consistent by construction, so
    # the selection is exact and the iteration-0 shortcut below (which
    # requires H0 to be exactly diagonal) still fires.
    ks = getattr(inputs, "kstar", None)
    if ks is not None and not ks.is_identity:
        enk_dft_ry = np.asarray(ks.select(enk_dft_ry), dtype=np.float64)
    H0_dev = _diag_hamiltonian_on_device(enk_dft_ry, inputs.mesh_xy)
    occ_state, head_surface_weight_kn = _solve_head_occupations(
        inputs, inputs.wfns_dft.enk)
    if occ_state is not None:
        log.info(
            "  SC head occupations: initialized fixed-N "
            f"{occ_state.smearing_family} state at "
            f"mu={occ_state.mu_ry * RYD_TO_EV:.8f} eV "
            f"[occ_hash {occ_state.occ_hash}]")
        if inputs.material_class == "metal":
            # Metal-run startup gate: re-solving on the WFN's OWN stored
            # eigenvalue/weight table must reproduce its stored occupations,
            # or the smearing family/width does not match the deck that made
            # the WFN.  The family is the declared one -- Fermi-Dirac on every
            # metal (owner ruling 2026-09-17), which QE's 'fd' matches at
            # occ_smearing_width_ry = degauss (kBT) -- and
            # ``config.occ_broadening_ry`` is the deck's ONE width.
            from .efermi import (OccupationState as _OS,
                                 assert_wfn_occupation_consistency)
            from psp.dft_scalars import spin_degeneracy_factor
            w_ibz = np.asarray(inputs.wfn.kweights, dtype=np.float64)
            w_ibz = w_ibz / w_ibz.sum()
            capacity = float(spin_degeneracy_factor(inputs.wfn))
            check_state = _OS.solve_smearing(
                np.asarray(inputs.wfn.energies[0], dtype=np.float64),
                w_ibz,
                float(inputs.wfn.num_electrons),
                inputs.config.occ_broadening_ry,
                family=_declared_smearing_family(inputs.config),
                state_capacity=capacity,
                clamp_tol=float(inputs.config.occupation_clamp_tol))
            deviation = assert_wfn_occupation_consistency(
                check_state, np.asarray(inputs.wfn.occs[0]), w_ibz,
                state_capacity=capacity,
                num_electrons=float(inputs.wfn.num_electrons))
            log.debug(
                "  SC head occupations: WFN consistency max|Δf| = "
                f"{deviation:.3e}, mu_check = "
                f"{check_state.mu_ry * RYD_TO_EV:.8f} eV (wfn.efermi "
                f"{inputs.wfn.efermi * RYD_TO_EV:.6f} eV is the midgap "
                "convention, reported not asserted)")
    return SCState(
        H_qp_dft=H0_dev,
        iteration=0,
        partition=inputs.partition,
        occupation_state=occ_state,
        head_surface_weight_kn=head_surface_weight_kn,
    )


@jax.jit
def _project_lg_chunk_jit(H_active, D_chunk, k_idx, anti_chunk):
    """Batched GPU little-group projection chunk: ``sum_l A_l(H_active[k_idx[l]])``."""
    HD = jnp.einsum("lab,lbc->lac", H_active[k_idx], D_chunk)
    terms = jnp.einsum("lai,lac->lic", jnp.conj(D_chunk), HD)
    terms = jnp.where(anti_chunk[:, None, None], jnp.conj(terms), terms)
    return jnp.zeros_like(H_active).at[k_idx].add(terms)


def _project_on_little_groups(inputs, H_loop, ks):
    """``H`` at each kept k averaged over that k's little group; ``(H, max |ΔH|)`` in Ry.

    ``H ← |G_k|⁻¹ Σ_L A_L(H)`` with ``A_L(H) = Dᴴ H D`` for a unitary and
    ``conj(Dᴴ H D)`` for an antiunitary row, ``D`` the band representation of
    ``L`` on the Σ window (``file_io.qp_wfn.little_group_band_representations``,
    from the raw parent).  A kept row that is its parent's image under an
    antiunitary operation reads the conjugate representations.  A k whose
    little group is the identity is unchanged.
    """
    from file_io.qp_wfn import little_group_band_representations
    from runtime import tiles
    sym = inputs.sym
    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    if ks is not None and not ks.is_identity:
        rows, parents = np.asarray(ks.rows), np.asarray(ks.labels)
    else:
        rows = np.arange(H_loop.shape[0])
        parents = np.asarray(sym.irr_idx_k, dtype=np.int32)[rows]
    frame = np.asarray(sym.sym_idx_k, dtype=np.int32)[rows] >= n_spatial
    b0, b1 = (int(v) for v in inputs.band_slices.sigma_range)
    out = H_loop.copy()
    # Every distinct parent at once: identity-only groups need no read, the
    # rest are read in tiles (one collective read per tile, not per parent).
    reps = little_group_band_representations(
        inputs.wfn, mesh=inputs.mesh_xy, parents=parents.tolist(),
        band_start=b0, band_stop=b1)
    active = []
    for i, (p, conj_frame) in enumerate(zip(parents.tolist(), frame.tolist())):
        group = reps[p]
        if len(group) > 1:
            active.append((i, group, conj_frame))
    if not active:
        return out, 0.0

    active_idx = np.asarray([i for i, _, _ in active], dtype=np.int32)
    group_sizes = np.asarray([len(g) for _, g, _ in active], dtype=np.float64)
    total_ops = int(np.sum(group_sizes))
    nb = int(H_loop.shape[-1])
    chunk_ops = tiles.tile_units(3 * 16 * max(nb * nb, 1), total_ops, floor=1)
    dev = jax.local_devices()[0]
    H_act = jnp.asarray(np.asarray(H_loop[active_idx], dtype=np.complex128), device=dev)
    totals = jnp.zeros_like(H_act)

    # Stream flattened (D, k_idx, anti) ops in byte-bounded batches through batched GPU einsum.
    D_buf, k_buf, a_buf = [], [], []

    def _flush():
        nonlocal totals
        if not D_buf:
            return
        D_dev = jnp.asarray(np.stack(D_buf, axis=0), dtype=jnp.complex128, device=dev)
        k_dev = jnp.asarray(np.asarray(k_buf, dtype=np.int32), device=dev)
        a_dev = jnp.asarray(np.asarray(a_buf, dtype=bool), device=dev)
        totals = totals + _project_lg_chunk_jit(H_act, D_dev, k_dev, a_dev)
        D_buf.clear()
        k_buf.clear()
        a_buf.clear()

    for idx_a, (_, group, conj_frame) in enumerate(active):
        for _, D, antiunitary in group:
            D_buf.append(np.conj(D) if conj_frame else D)
            k_buf.append(idx_a)
            a_buf.append(bool(antiunitary))
            if len(D_buf) >= chunk_ops:
                _flush()
    _flush()

    inv_sizes = jnp.asarray(1.0 / group_sizes, dtype=jnp.float64, device=dev)[:, None, None]
    proj = totals * inv_sizes
    moved = float(jnp.max(jnp.abs(proj - H_act)))
    out[active_idx] = np.asarray(proj, dtype=out.dtype)
    return out, moved


def _pad_index_array(idx: np.ndarray, ng_pad: int) -> np.ndarray:
    """Pad 1-D G-index vector with ``-1`` sentinels to ``ng_pad``."""
    arr = np.asarray(idx, dtype=np.int32).reshape(-1)
    if arr.size > int(ng_pad):
        raise ValueError(
            f"G-index length {arr.size} exceeds padded extent ng_pad={ng_pad}.")
    if arr.size == int(ng_pad):
        return np.ascontiguousarray(arr, dtype=np.int32)
    out = np.full(int(ng_pad), -1, dtype=np.int32)
    out[:arr.size] = arr
    return out


@_functools.lru_cache(maxsize=32)
def _gather_and_alltoall_2d_kernel(
    mesh: Mesh,
    ng_pad: int,
    nspinor: int,
    do_conj: bool,
):
    """Gather common G-vectors locally and transpose to ``P(None, 'x', 'y')``.

    Transforms ``(1, nb_pad, ns, ngkmax)`` at ``P(None, ('x', 'y'), None, None)``
    into ``(1, nb_pad, ns * ng_pad)`` at ``P(None, 'x', 'y')`` with ``-1`` pad
    slots mapped to exact zeros and optional conjugation folded in-register.
    """
    from jax import shard_map

    py = int(mesh.shape["y"])
    ng_p = int(ng_pad)
    ns = int(nspinor)
    ng_sub = ng_p // py
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(psi_loc, idx_pad):
        m_loc = int(psi_loc.shape[1])
        ng_oob = jnp.int32(psi_loc.shape[3])
        idx_safe = jnp.where(idx_pad >= 0, idx_pad, ng_oob)
        gathered = jnp.take(
            psi_loc, idx_safe, axis=3, mode="fill", fill_value=0,
        ).astype(jnp.complex128)
        if do_conj:
            gathered = jnp.conj(gathered)
        if py == 1:
            return gathered.reshape((1, m_loc, ns * ng_p))
        x = gathered.reshape((1, m_loc, ns, py, ng_sub))
        if ns > 1:
            x = jnp.transpose(x, (0, 1, 3, 2, 4))
        x = x.reshape((1, m_loc, py * ns * ng_sub))
        from lxkit import all_to_all as lx_all_to_all
        return lx_all_to_all(
            x, axis_name="y", split_axis=2, concat_axis=1, tiled=True,
        )

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, ("x", "y"), None, None), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


def _slice_lead_square(arr, *, nb: int):
    return arr[:, :nb, :nb]


def _slice_carry_2d(arr, nb: int, mesh: Mesh, out_sh: NamedSharding):
    """Slice padded ``(nk, nb_pad, nb_pad)`` to ``(nk, nb, nb)`` at ``out_sh`` (0 all-gather)."""
    from common.host_spill import safe_delete
    from distrib_la import on_face

    nb_i = int(nb)
    if (int(arr.shape[1]) == nb_i and int(arr.shape[2]) == nb_i
            and getattr(arr, "sharding", None) == out_sh):
        return arr
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if tuple(out_sh.spec) == (None, "x", "y") and (px > 1 or py > 1):
        if nb_i % px != 0 or nb_i % py != 0:
            raise ValueError(
                f"_slice_carry_2d: nb={nb_i} must be divisible by "
                f"(px, py)=({px}, {py}) for P(None, 'x', 'y') carry layout."
            )
        from common.staged_reshard import permute_sharded_axis
        idx = np.arange(nb_i, dtype=np.int32)
        spec = P(None, "x", "y")
        idx_dev = None
        mid = None
        try:
            if isinstance(arr, jax.core.Tracer):
                src_map = jnp.asarray(idx, dtype=jnp.int32)
            else:
                idx_dev = device_put_process_local(idx, NamedSharding(mesh, P()))
                src_map = idx_dev
            mid = permute_sharded_axis(arr, axis=1, source_map=src_map, mesh=mesh, spec=spec)
            return permute_sharded_axis(mid, axis=2, source_map=src_map, mesh=mesh, spec=spec)
        finally:
            safe_delete(mid, idx_dev)
    return on_face(_slice_lead_square, out_sh, arr, nb=nb_i)


def _face_max_abs_diff(a, b):
    return jnp.max(jnp.abs(a - b))


def _pad_host_face_to_device(arr_host: np.ndarray, target_side: int, mesh: Mesh) -> jax.Array:
    """Place ``(nk, m, n)`` host array into ``(nk, target_side, target_side)`` on ``P(None, 'x', 'y')``."""
    from common.collectives import put_local_device_shards

    arr_np = np.asarray(arr_host, dtype=np.complex128)
    nk, nb_r, nb_c = (int(s) for s in arr_np.shape)
    t_side = int(target_side)
    if nb_r > t_side or nb_c > t_side:
        raise ValueError(
            f"_pad_host_face_to_device: source ({nb_r}, {nb_c}) exceeds target_side={t_side}"
        )
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    if nb_r == t_side and nb_c == t_side:
        return device_put_process_local(arr_np, face_sh)
    idx_map = face_sh.devices_indices_map((nk, t_side, t_side))
    local_shards = []
    for dev in face_sh.addressable_devices:
        _, sr, sc = idx_map[dev]
        r0, r1, _ = sr.indices(t_side)
        c0, c1, _ = sc.indices(t_side)
        tile = np.zeros((nk, r1 - r0, c1 - c0), dtype=np.complex128)
        rm = max(0, min(nb_r - r0, r1 - r0))
        cm = max(0, min(nb_c - c0, c1 - c0))
        if rm > 0 and cm > 0:
            tile[:, :rm, :cm] = arr_np[:, r0:r0 + rm, c0:c0 + cm]
        local_shards.append((dev, tile))
    return put_local_device_shards((nk, t_side, t_side), face_sh, local_shards)


def project_hamiltonian_on_little_groups_2d(
    wfn,
    H_pad_stack: jax.Array,
    ks,
    *,
    band_start: int,
    band_stop: int,
    nb_pad: int,
    mesh: Mesh,
    panel_bytes: int,
) -> tuple[jax.Array, float]:
    """Symmetrize ``H_pad_stack`` over each kept k-point's little group on ``P(None, 'x', 'y')``.

    Derives spatial-operation count, IBZ parents, and antiunitary frame flags
    from ``wfn.symmetry()`` (never a possibly-trivial ``inputs.sym``).  Skips
    immediately with zero reads and ``moved = 0.0`` when every kept k-point has
    a trivial little group.
    """
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import hermitian_part_checked, on_face, panel_matmul
    from common import q_store
    from common.host_spill import safe_delete
    from file_io.qp_wfn import (
        ORPHAN_GAUGE_UNITARITY_TOL,
        _fill_unitary_pad_diag_kernel,
        _stored_g_order,
        _unitarity_check_2d_kernel,
    )
    from runtime.padding import padded_axis
    from wfn_loader import IBZRows

    zeros_sharded = getattr(q_store, "zeros_sharded", q_store._zeros_sharded)
    nk_loop = int(H_pad_stack.shape[0])
    nb_new = int(band_stop) - int(band_start)
    nb_p = int(nb_pad)
    file_sym = wfn.symmetry()
    n_spatial = int(np.asarray(file_sym.sym_matrices).shape[0])
    rows = (
        np.asarray(ks.rows, dtype=np.int32)
        if (ks is not None and not ks.is_identity)
        else np.arange(nk_loop, dtype=np.int32)
    )
    parents = np.asarray(file_sym.irr_idx_k, dtype=np.int32)[rows]
    frame = np.asarray(file_sym.sym_idx_k, dtype=np.int32)[rows] >= n_spatial

    unique_parents = list(dict.fromkeys(int(p) for p in parents.tolist()))
    groups = {p: [int(r) for r in wfn.little_group_rows(p)] for p in unique_parents}
    nontrivial_parents = [p for p in unique_parents if len(groups[p]) > 1]
    if not nontrivial_parents:
        return H_pad_stack, 0.0

    parent_to_iks: dict[int, list[int]] = {p: [] for p in nontrivial_parents}
    for ik, p in enumerate(parents.tolist()):
        if p in parent_to_iks:
            parent_to_iks[p].append(ik)

    wfn.adopt_mesh(mesh)
    py = int(mesh.shape["y"])
    ns = int(wfn.nspinor)
    ngk_by_parent = {
        p: int(wfn.ngk_valid(k=IBZRows((p,)), cache=False)[0])
        for p in nontrivial_parents
    }
    ng_lg_pad = int(padded_axis(max(ngk_by_parent.values()), py, name="sc_lg_proj.ng").carrier)

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    wfn_spec = P(None, ("x", "y"), None, None)
    gather_conj = _gather_and_alltoall_2d_kernel(mesh, ng_lg_pad, ns, True)
    gather_plain = _gather_and_alltoall_2d_kernel(mesh, ng_lg_pad, ns, False)
    fill_pad = _fill_unitary_pad_diag_kernel(mesh, nb_new, nb_p)
    check_u = _unitarity_check_2d_kernel(mesh, nb_p, int(panel_bytes))

    worst_moved = 0.0
    out_stack = H_pad_stack

    def _build_rep_d(psi_p, g_parent, idx_p_dev, ngk_p: int, p: int, row: int):
        child = idx_c_dev = a_2d = b_2d = d_raw = d_1k = d_fin = d_err = None
        try:
            child, g_child = wfn.unfold_parent_by_row(psi_p, parent=p, row=row)
            perm = _stored_g_order(
                g_parent, np.asarray(g_child[:ngk_p], dtype=np.int32), ngk_p, row=p,
            )
            idx_c_dev = device_put_process_local(
                _pad_index_array(perm[:ngk_p], ng_lg_pad), rep_sh,
            )
            a_2d = gather_conj(psi_p, idx_p_dev)
            b_2d = gather_plain(child, idx_c_dev)
            safe_delete(idx_c_dev, child)
            idx_c_dev = child = None

            d_raw = panel_matmul(
                a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes),
                transa="N", transb="T",
            )
            safe_delete(a_2d, b_2d)
            a_2d = b_2d = None

            d_1k = fill_pad(d_raw)
            if d_1k is not d_raw:
                safe_delete(d_raw)
            d_raw = None

            d_fin, d_err = check_u(d_1k)
            fin_ok = bool(jax.device_get(d_fin))
            err_val = float(jax.device_get(d_err))
            safe_delete(d_fin, d_err)
            d_fin = d_err = None
            if not (fin_ok and err_val <= ORPHAN_GAUGE_UNITARITY_TOL):
                raise ValueError(
                    "GATE little_group_band_representation: parent "
                    f"{p}, operation row {row}: the overlap of bands "
                    f"[{band_start},{band_stop}) with their image is not unitary "
                    f"(max|DᴴD − 1| = {err_val:.2e} > {ORPHAN_GAUGE_UNITARITY_TOL:.0e}): "
                    "the band window cuts a multiplet."
                )
            res = d_1k
            d_1k = None
            return res
        finally:
            safe_delete(child, idx_c_dev, a_2d, b_2d, d_raw, d_1k, d_fin, d_err)

    try:
        for p in nontrivial_parents:
            ngk_p = ngk_by_parent[p]
            g_parent = np.asarray(
                wfn.gvecs(k=IBZRows((p,)), cache=False)[0, :ngk_p], dtype=np.int32,
            )
            iks = parent_to_iks[p]
            group_rows = groups[p]
            psi_p = idx_p_dev = inv_size = None
            proj_raw = proj_h = fin_h = asym_h = moved_dev = None
            h_orig_by_ik: dict[int, jax.Array | None] = {}
            acc_by_ik: dict[int, jax.Array | None] = {}
            try:
                psi_p = wfn.load(
                    bands=(int(band_start), int(band_stop)),
                    k=IBZRows((p,)),
                    sharding=wfn_spec,
                    bispinor=False,
                )
                idx_p_dev = device_put_process_local(
                    _pad_index_array(np.arange(ngk_p, dtype=np.int32), ng_lg_pad), rep_sh,
                )
                h_orig_by_ik = {
                    ik: q_store.slice_q_span(out_stack, ik, 1, mesh) for ik in iks
                }
                acc_by_ik = {
                    ik: zeros_sharded((1, nb_p, nb_p), np.complex128, face_sh) for ik in iks
                }
                for row in group_rows:
                    d_1k = _build_rep_d(psi_p, g_parent, idx_p_dev, ngk_p, p, row)
                    d_conj = None
                    antiunitary = int(row) >= n_spatial
                    try:
                        for ik in iks:
                            if bool(frame[ik]):
                                if d_conj is None:
                                    d_conj = on_face(jnp.conj, face_sh, d_1k)
                                d_use = d_conj
                            else:
                                d_use = d_1k
                            hd = panel_matmul(
                                h_orig_by_ik[ik], d_use, mesh=mesh,
                                panel_bytes=int(panel_bytes),
                            )
                            try:
                                term = panel_matmul(
                                    d_use, hd, mesh=mesh,
                                    panel_bytes=int(panel_bytes), transa="C",
                                )
                            finally:
                                safe_delete(hd)
                            if antiunitary:
                                term_c = on_face(jnp.conj, face_sh, term)
                                safe_delete(term)
                                term = term_c
                            old_acc = acc_by_ik[ik]
                            acc_by_ik[ik] = on_face(jnp.add, face_sh, old_acc, term)
                            safe_delete(old_acc, term)
                    finally:
                        safe_delete(d_conj, d_1k)

                safe_delete(psi_p, idx_p_dev)
                psi_p = idx_p_dev = None
                inv_size = device_put_process_local(
                    np.float64(1.0 / float(len(group_rows))), rep_sh,
                )
                for ik in iks:
                    proj_raw = on_face(jnp.multiply, face_sh, acc_by_ik[ik], inv_size)
                    safe_delete(acc_by_ik[ik])
                    acc_by_ik[ik] = None
                    proj_h, fin_h, asym_h = hermitian_part_checked(proj_raw, mesh=mesh)
                    if proj_h is not proj_raw:
                        safe_delete(proj_raw)
                    proj_raw = None
                    fin_ok = bool(jax.device_get(fin_h))
                    safe_delete(fin_h, asym_h)
                    fin_h = asym_h = None
                    moved_dev = on_face(_face_max_abs_diff, rep_sh, proj_h, h_orig_by_ik[ik])
                    moved_val = float(jax.device_get(moved_dev))
                    safe_delete(moved_dev, h_orig_by_ik[ik])
                    moved_dev = None
                    h_orig_by_ik[ik] = None
                    if not (fin_ok and np.isfinite(moved_val)):
                        raise ValueError(
                            "GATE sc_little_group_projection_nonfinite: non-finite Hamiltonian "
                            "encountered during 2D little-group symmetrization.\n"
                            f"  got:  ik={ik} (parent={p}), finite={fin_ok}, max|dH|={moved_val}\n"
                            "  want: finite projected Hamiltonian and finite max|dH|\n"
                            "  why:  a NaN/Inf in H_pad_stack or its projection would silently "
                            "bypass max(0.0, nan) == 0.0 and poison the SC seed.\n"
                            "  fix:  inspect the seed Hamiltonian and WFN.h5 for non-finite values."
                        )
                    worst_moved = max(worst_moved, moved_val)
                    out_stack = q_store.update_q_span(out_stack, proj_h, ik, mesh)
                    safe_delete(proj_h)
                    proj_h = None
            finally:
                safe_delete(
                    psi_p, idx_p_dev, inv_size,
                    proj_raw, proj_h, fin_h, asym_h, moved_dev,
                    *h_orig_by_ik.values(), *acc_by_ik.values(),
                )
    except BaseException:
        if out_stack is not H_pad_stack:
            safe_delete(out_stack)
        raise

    return out_stack, worst_moved


def _finalize_seeded_sc_state(
    inputs: SCInputs,
    H_pad_stack: jax.Array,
    *,
    nb: int,
    nb_pad: int,
    ks,
    precomputed_eu: tuple[np.ndarray, np.ndarray] | None = None,
) -> SCState:
    """Diagonalize/classify a 2D-sharded seed Hamiltonian and slice to carry sharding.

    Consumes ``H_pad_stack`` (deleted on completion or error unless returned directly
    as ``H_carry``).  Shared by :func:`make_initial_state_from_qp_rotations` and
    :mod:`gw.sc_seed_transfer`.
    """
    from common.host_spill import safe_delete
    from .qsgw_density import _eigh_pad_sentinel_kernel

    mesh = inputs.mesh_xy
    nb_i, nb_p = int(nb), int(nb_pad)
    nk_loop = int(H_pad_stack.shape[0])
    h_for_eigh = e_pad_dev = u_pad_dev = H_carry = None
    try:
        if precomputed_eu is not None:
            E_loop, u_for_part = precomputed_eu
            E_loop = np.asarray(E_loop, dtype=np.float64)
        else:
            if nb_i < nb_p:
                h_for_eigh = _eigh_pad_sentinel_kernel(mesh, nb_i, donate=False)(H_pad_stack)
                h_eigh_arg = h_for_eigh
            else:
                h_eigh_arg = H_pad_stack
            eigh_kind = _resolve_sc_eigh(
                nb_p, mesh, inputs.config, print_fn=inputs.print_fn, nk=nk_loop,
            )
            e_pad_dev, u_pad_dev = _sc_eigh_bands(
                h_eigh_arg, kind=eigh_kind, mesh_xy=mesh, config=inputs.config,
            )
            safe_delete(h_for_eigh)
            h_for_eigh = None
            E_loop = np.asarray(jax.device_get(e_pad_dev), dtype=np.float64)[:, :nb_i]
            safe_delete(e_pad_dev)
            e_pad_dev = None
            u_for_part = u_pad_dev

        E_full = (
            E_loop if (ks is None or ks.is_identity)
            else np.asarray(ks.broadcast(E_loop), dtype=np.float64)
        )
        seed_enk = jnp.asarray(inputs.wfns_dft.enk).at[
            :, inputs.band_slices.sigma].set(
                jnp.asarray(E_full, dtype=inputs.wfns_dft.enk.dtype))
        occ_state, head_surface_weight_kn = _solve_head_occupations(inputs, seed_enk)
        seed_mu_ry = (
            float(occ_state.mu_ry) if occ_state is not None
            else float(_midgap_efermi(jnp.asarray(E_full), int(inputs.meta.nelec)))
        )
        partition, _, _, _ = _classify_sc_partition(
            E_loop, u_for_part, occ_state, previous_partition=None, iteration=0,
            inputs=inputs, current_mu_ry=seed_mu_ry,
        )
        safe_delete(u_pad_dev)
        u_pad_dev = None

        carry_sh = _carry_sharding(nb_i, mesh)
        H_carry = _slice_carry_2d(H_pad_stack, nb_i, mesh, carry_sh)
        if H_carry is not H_pad_stack:
            safe_delete(H_pad_stack)
        H_pad_stack = None

        state = SCState(
            H_qp_dft=H_carry,
            iteration=0,
            partition=partition,
            occupation_state=occ_state,
            head_surface_weight_kn=head_surface_weight_kn,
        )
        H_carry = None
        return state
    except BaseException:
        safe_delete(h_for_eigh, e_pad_dev, u_pad_dev, H_carry, H_pad_stack)
        raise


def make_initial_state_from_qp_rotations(
    inputs: SCInputs,
    artifact_path: str,
) -> SCState:
    """Seed an SC run from a compact QP eigensystem in the DFT basis.

    The active Hamiltonian ``U diag(E) U^H`` is imported, symmetrized over each
    kept k-point's little group on the 2-D sharded ``P(None, 'x', 'y')`` face,
    and finalized through :func:`_finalize_seeded_sc_state`.  The selected
    mean-field WFN, pristine kinetic/ionic operator, current occupation solve,
    sum-band-tail refit, fixed quadrature session and Anderson history remain
    owned by this run, unless a checkpoint beside the seed continues another
    one (:func:`_read_sc_checkpoint`).
    """
    from common.host_spill import safe_delete
    from file_io.qp_wfn import (
        _admit_qp_rotation_panel_bytes,
        authenticate_qp_rotations_source_wfn,
    )
    from file_io.restart_bundle import (
        read_qp_rotations_artifact, validate_qp_rotations_frame)
    from runtime.padding import padded_axis

    artifact = read_qp_rotations_artifact(artifact_path)
    authenticate_qp_rotations_source_wfn(
        artifact, inputs.wfn, artifact_path=artifact_path,
        wfn_fingerprint_binding=inputs.wfn_fingerprint_binding)
    U_full, E_full, artifact_range = validate_qp_rotations_frame(
        artifact,
        kgrid=tuple(int(x) for x in inputs.wfn.kgrid),
        kpoints_crys=np.asarray(inputs.sym.unfolded_kpts, dtype=np.float64),
        artifact_path=artifact_path,
    )
    expected_range = tuple(int(x) for x in inputs.band_slices.sigma_range)
    if artifact_range != expected_range:
        raise ValueError(
            "SC QP seed band range differs from this run: "
            f"artifact={artifact_range}, run={expected_range}.")
    seed_policy = artifact.get("sc_seed_policy")
    if seed_policy is not None and (
            seed_policy["active_scissor"] is not None
            or not np.all(seed_policy["protected_mask"])
            or not np.all(seed_policy["in_range_mask"])):
        raise ValueError(
            f"SC QP seed {artifact_path} carries an active-window scissor or "
            "a partial band partition. Both were retired: every QP-window "
            "identity keeps its full Sigma (owner rule 2026-09-22) and "
            "nothing reads a seeded law. Seed from a run written after that "
            "rule.")

    ks = getattr(inputs, "kstar", None)
    if ks is not None and not ks.is_identity:
        U_loop = np.asarray(ks.select(U_full), dtype=np.complex128)
        E_loop = np.asarray(ks.select(E_full), dtype=np.float64)
    else:
        U_loop = U_full
        E_loop = E_full
    H_loop = np.einsum(
        "kmn,kn,kln->kml", U_loop, E_loop, np.conj(U_loop), optimize=True)

    mesh = inputs.mesh_xy
    b0, b1 = expected_range
    nb = b1 - b0
    p_dev = int(mesh.shape["x"]) * int(mesh.shape["y"])
    nb_pad = int(padded_axis(nb, p_dev, name="sc_seed.nb").carrier)
    pb = _admit_qp_rotation_panel_bytes(
        mesh,
        u_bytes_per_rank=float(nb_pad * nb_pad * 16) / float(max(1, p_dev)),
        slab_bytes_per_rank=min(
            float(256 << 20),
            float(nb_pad * int(inputs.wfn.nspinor) * int(inputs.wfn.ngkmax) * 16)
            / float(max(1, p_dev)),
        ),
    )

    H_pad_stack = _pad_host_face_to_device(H_loop, nb_pad, mesh)
    try:
        H_pad_stack, moved = project_hamiltonian_on_little_groups_2d(
            inputs.wfn, H_pad_stack, ks,
            band_start=b0, band_stop=b1, nb_pad=nb_pad,
            mesh=mesh, panel_bytes=pb,
        )
        if not np.isfinite(moved):
            raise ValueError(
                "GATE sc_little_group_projection_nonfinite: non-finite max|dH|="
                f"{moved} returned from 2D little-group symmetrization."
            )
    except BaseException:
        safe_delete(H_pad_stack)
        raise

    state = _finalize_seeded_sc_state(
        inputs, H_pad_stack, nb=nb, nb_pad=nb_pad, ks=ks,
        precomputed_eu=(None if moved > 0.0 else (E_loop, U_loop)),
    )
    _record_sc(
        inputs,
        "  SC initial Hamiltonian: external compact QP seed "
        f"{artifact_path}; authenticated original DFT basis; "
        "seed-only U diag(E) U^H, averaged over each k's little group "
        f"(max |ΔH| {moved * RYD_TO_EV:.3e} eV). The quadrature plan and Anderson "
        "history are this run's unless an SC resume line follows.")
    sc_report.emit_row("SC seed", f"external QP seed {artifact_path} "
                                  f"(max |dH| {moved * RYD_TO_EV:.3e} eV from its symmetrization)")
    return state


def _declared_smearing_family(config):
    """The deck's declared occupation-smearing family, or None.

    ONE SOURCE. The one-shot owner reads exactly this field
    (``gw.gw_jax._oneshot_mpa_occupation_state``).  It is ``"fd"`` on every
    metal: the parser resolves it from ``occ_smearing_width_ry`` and
    ``gw_config.validate_material_inputs`` refuses any other family on a
    metal (owner ruling 2026-09-17).  Every metal occupation solve in the SC
    map -- the entry state, the WFN startup gate, the density rebuild and the
    certified-fit replay -- reads it here rather than naming a family.
    """
    family = getattr(config, "occ_smearing_family", None)
    return None if family is None else str(family).strip().lower()


def _solve_occupation_state(
    inputs: SCInputs,
    energies_kn_ry,
) -> OccupationState | None:
    """Solve the canonical per-iteration fixed-N occupation state.

    Metals use the declared Fermi-Dirac family; broadened insulators without
    a declared family retain MP1.

    The state's ``f_kn`` is full-BZ because the parallel-transport velocity
    and head contraction are full-BZ, padded to the PT storage width; padding
    is explicit and inert (exact zeros move neither the count nor the hash's
    meaning) and the solver sees exactly ``nb_logical`` physical bands.  A
    zero width returns ``None`` so the historical step-occupation path is
    bit-for-bit untouched.

    This is split from :func:`_solve_head_occupations` so a caller that
    needs only the fixed-N state does not also build an unused tetrahedron
    surface table.  There is one implementation of the chemical-potential
    policy.
    """
    # ``occ_broadening`` is the head DIAL (0 means the historical insulating
    # path).  A declared MPA metal still needs the fixed-N state when the
    # head is off: chi, Sigma and the Fermi reference consume it.  The
    # physical WIDTH is the single ``config.occ_broadening_ry`` value.
    width_ev = float(inputs.config.screening.occ_broadening_ev)
    pt = getattr(inputs, "parallel_transport", None)
    metal = inputs.material_class == "metal"
    if not metal and (width_ev == 0.0 or pt is None):
        return None

    energies = jnp.asarray(energies_kn_ry, dtype=jnp.float64)
    if energies.ndim != 2:
        raise ValueError(
            f"QSGW head occupation energies must be (nk,nb), got {energies.shape}.")
    if pt is None:
        # No velocity source: the current DFT/QP energy ladder is the
        # canonical body carrier, padded to the mesh past the logical top
        # (``BandSlices.b4_logical``).  Solve the logical bands only and give
        # the padding exact zeros, as the one-shot owner does with
        # ``logical_nband``.  MP1's tail clamp used to zero the padding rows
        # by accident; exact Fermi-Dirac (every metal, owner ruling
        # 2026-09-17) leaves them tiny but nonzero, which the Sigma head's
        # occupation provenance (``legacy_square_mesh_occupation_digests``)
        # correctly refuses.
        slices = inputs.band_slices
        nb_logical = int(slices.b4_logical) - int(slices.b0)
        nb_storage = int(energies.shape[1])
    else:
        nb_logical = int(pt.nb_logical)
        # The velocity is the one large dataset BOTH head modes carry; the
        # finite links are absent under sc_head_update = dft_velocity.  They
        # are written with identical shape, so the storage width is unchanged.
        nb_storage = int(pt.velocity_dft_cart.shape[-1])
    if not (0 < nb_logical <= nb_storage <= int(energies.shape[1])):
        raise ValueError(
            "QSGW head occupation manifold must satisfy 0 < logical <= "
            f"storage <= energy bands; got {nb_logical}, {nb_storage}, "
            f"{energies.shape[1]}.")

    from .efermi import assert_fixed_n, solve_smearing_occupations

    nk = int(energies.shape[0])
    kweights = np.full(nk, 1.0 / float(nk), dtype=np.float64)
    # WfnLoader owns this value.  Importing the full pseudopotential CLI only
    # to read the same attribute pulled XML parser dependencies into the SC
    # map and obscured that this is immutable WFN provenance.
    capacity = float(inputs.wfn.occupation_state_capacity)
    target_electrons = float(inputs.wfn.num_electrons)
    width_ry = inputs.config.occ_broadening_ry
    # An insulator declares no family; its smeared-head dial is a broadening
    # quadrature, not an occupation family, and keeps the historical MP1.
    # A metal always declares Fermi-Dirac (owner ruling 2026-09-17) and is
    # never given the MP1 fallback.
    family = _declared_smearing_family(inputs.config)
    if family is None:
        if metal:
            raise ValueError(
                "GATE metal_occupations_fermi_dirac: the SC map was handed a "
                "metal with no declared occupation family; want 'fd' from "
                "occ_smearing_width_ry (gw_config.validate_material_inputs); "
                "why: a metal is never solved with the MP1 fallback.")
        family = "mp1"
    # The energy-only conduction tail is an empty scissor subspace.
    # Only the active ladder contributes to the fixed-N thermal solve.
    nb_thermal = (min(nb_logical, int(inputs.band_slices.sigma.stop))
                  if metal else nb_logical)
    mu_ry, occ_logical = solve_smearing_occupations(
        energies[:, :nb_thermal],
        kweights,
        target_electrons,
        width_ry,
        family=family,
        state_capacity=capacity,
        clamp_tol=float(inputs.config.occupation_clamp_tol),
    )
    occ_kn = jnp.pad(
        occ_logical,
        ((0, 0), (0, nb_storage - nb_thermal)),
        mode="constant",
        constant_values=0.0,
    )
    occ_state = OccupationState(
        f_kn=occ_kn,
        mu_ry=float(mu_ry),
        smearing_family=family,
        smearing_width_ry=float(width_ry),
        n_electrons=target_electrons,
    )
    # The pad bands are exact zeros, so the padded table satisfies the same
    # fixed-N invariant the logical solve does.
    assert_fixed_n(occ_state, kweights, state_capacity=capacity)
    return occ_state


def _assert_empty_scissor_tail(energies, occupation_state, start, stop):
    """Require the fixed-empty conduction tail to remain FD-saturated.

    The tail contributes exactly zero electrons; its energies still enter G
    and response denominators.  Moving it into the fractional manifold is
    outside this approximation and must not silently promote protected bands.
    """
    if (occupation_state is None or occupation_state.smearing_family != "fd"
            or start >= stop):
        return
    from .scissor import FRACTIONAL_TOL
    tail = np.asarray(energies, dtype=np.float64)[:, start:stop]
    lower = float(occupation_state.mu_ry) + float(
        occupation_state.smearing_width_ry) * np.log(
            (1.0 - FRACTIONAL_TOL) / FRACTIONAL_TOL)
    if not np.all(np.isfinite(tail)) or float(np.min(tail)) < lower:
        raise ValueError(
            "GATE sc_empty_tail: scissored conduction states enter the "
            "fractional-occupation manifold; enlarge the explicit QP space "
            "in a new calculation. Protected identities are not promoted.")


def _fixed_dft_head_occupation_state(inputs: SCInputs) -> OccupationState | None:
    """The DFT fixed-N state of a metal's frozen head (``sc_head_update=off``).

    The frozen head is the DFT response, so it takes the fixed-N state of the
    DFT spectrum from the one occupation solver, never the bundle's step by
    band index.  ``None`` on an insulator.
    """
    if inputs.material_class != "metal":
        return None
    return _solve_occupation_state(inputs, inputs.wfns_dft.enk)


def _solve_head_occupations(
    inputs: SCInputs,
    energies_kn_ry,
) -> tuple[OccupationState | None, jax.Array | None]:
    """Solve the iteration occupation state and its head surface weights."""
    occ_state = _solve_occupation_state(inputs, energies_kn_ry)
    if occ_state is None:
        return None, None

    energies = jnp.asarray(energies_kn_ry, dtype=jnp.float64)
    pt = inputs.parallel_transport
    if pt is None:
        # A head-off MPA metal still needs the occupation state for chi,
        # Sigma and its fixed-N Fermi reference.  It has no velocity carrier
        # and therefore no Drude surface table to construct.
        return occ_state, None
    nb_logical = int(pt.nb_logical)
    if inputs.material_class == "metal":
        nb_logical = min(nb_logical, int(inputs.band_slices.sigma.stop))
    nb_storage = int(pt.velocity_dft_cart.shape[-1])
    mu_ry = float(occ_state.mu_ry)
    # The Drude weight is a Fermi-surface integral, not a coarse-grid
    # sampling of the occupation derivative (on sodium 8^3 the latter moves
    # the plasma frequency from 6.09 to 7.68 eV).  One owner builds the
    # star-covariant tetrahedron table for every metallic head route.
    from .fermi_surface import metal_head_surface_weights
    from .qsgw_head import _head_bvec

    surface_kn = jnp.asarray(metal_head_surface_weights(
        np.asarray(energies[:, :nb_logical], dtype=np.float64), mu_ry,
        sym=inputs.sym, kgrid=inputs.wfn.kgrid,
        bvec_cart=_head_bvec(inputs.wfn), nb_storage=nb_storage),
        dtype=jnp.float64)
    return occ_state, surface_kn


def _assert_index_mask_matches_classes(inputs: SCInputs, classes) -> None:
    """Refuse if the step mask and the three-way rule disagree.

    On a deck with STEP occupations the two are the same statement: with no
    band crossing E_F, "below the lowest crossing band" degenerates to
    "fully occupied", which is the ``arange(nb) < meta.nelec`` cut that
    ``run_sc_driver`` freezes into ``valence_mask_active_kn``.  Saying so as
    a refusal rather than a comment is what keeps the insulating path
    byte-identical as the metal path grows: if the two ever part, the
    insulating scissor has silently changed class on some band, and that is
    exactly the failure this whole change is about.
    """
    nb = int(inputs.e_dft_active_kn_ry.shape[1])
    want = np.arange(nb) < int(inputs.meta.nelec)
    got = np.arange(nb) < int(classes.valence_stop)
    if int(classes.n_crossing) or not np.array_equal(want, got):
        raise ValueError(
            "SC scissor: a step-occupation ('fixed' family) deck must "
            "reproduce the frozen index mask exactly, but the three-way "
            f"classification gives {classes.summary()} against "
            f"meta.nelec = {int(inputs.meta.nelec)} over {nb} active bands.")


# ---------------------------------------------------------------------------
# Iteration map
# ---------------------------------------------------------------------------

def _make_kshard_eigh(mesh_xy: Mesh, *, eigvalsh_only: bool,
                      u_spec: P | None = None):
    """Return the SC's per-k eigensolver on ``mesh_xy``.

    ``E`` returns replicated ascending, and ``U`` (unless
    ``eigvalsh_only``) at ``u_spec`` — ``None`` replicates it for the host
    writers, ``qsgw_density.band_rotation_spec()`` keeps it on the 2-D band
    grid.  The k batch goes through ``distrib_la``'s ``batch_reshard`` route
    (``qsgw_density.distributed_eigh_bands`` with the distributed backend
    off): two ``all_to_all`` stage whole matrices over the mesh, each device
    solves ``nk / P`` of them, and the eigenvalues come back through one
    all-gather.  No device assembles the whole ``(nk, nb, nb)`` stack of
    ``H`` whatever layout it arrives in; ``nk`` need not divide the mesh and
    an indivisible ``nb`` is padded with an inert sentinel and sliced back.

    The eigenvalues are the eigenvalues of the band-grid staged solve, so
    they can differ from a solve of the unpadded tile in the last ulp.  The
    replication of ``E`` is the route's enforced output contract (its
    ``shard_map`` returns it through ``all_gather`` at ``P()``), which the
    host readers rely on.
    """
    from .qsgw_density import band_rotation_spec, distributed_eigh_bands

    placement = (None if u_spec == band_rotation_spec() else NamedSharding(
        mesh_xy, P(None, None, None) if u_spec is None else u_spec))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ndev = px * py

    def _f(H):
        nk_cur = int(H.shape[0])
        nb_cur = int(H.shape[1])
        underfilled = ndev >= 64 and nk_cur < max(1, ndev // 4)
        E = U = None
        if underfilled:
            try:
                E, U = distributed_eigh_bands(
                    H, mesh=mesh_xy, distrib_la_backend="distributed",
                    distrib_la_batched_route="auto",
                    eigenvalues_only=eigvalsh_only)
            except (RuntimeError, ValueError) as exc:
                if "GATE " in str(exc):
                    raise
                E = U = None
        if E is None:
            E, U = distributed_eigh_bands(
                H, mesh=mesh_xy, distrib_la_backend="off",
                distrib_la_batched_route="batch_reshard",
                eigenvalues_only=eigvalsh_only)
        if eigvalsh_only:
            return E
        if placement is None:
            return E, U
        # When u_spec is None and the full (nk, nb, nb) rotation stack is large (>256 MiB),
        # keep U sharded on the 2-D band face instead of replicating it across every rank.
        if (
            u_spec is None
            and ndev > 1
            and nb_cur % px == 0
            and nb_cur % py == 0
            and nk_cur * nb_cur * nb_cur * int(np.dtype(U.dtype).itemsize) > (256 << 20)
        ):
            return E, U
        return E, _place(U, mesh_xy, u_spec)
    return _f


# Kernel cache.  The eigh is keyed by ``(mesh, u_spec)`` because ``u_spec``
# changes its output sharding and therefore its lowering; the eigvalsh has
# no U and is cached on its own key so a second U layout does not retrace
# it.  Re-used across all SC iterations, so the JIT cost is paid once.
_KSHARD_EIGH_CACHE: dict[tuple, object] = {}


def _kshard_eigh_kernels(mesh_xy: Mesh, u_spec: P | None = None) -> tuple:
    mk = mesh_key(mesh_xy)
    key = (mk, u_spec)
    eigh = _KSHARD_EIGH_CACHE.get(key)
    if eigh is None:
        eigh = _make_kshard_eigh(mesh_xy, eigvalsh_only=False, u_spec=u_spec)
        _KSHARD_EIGH_CACHE[key] = eigh
    ev_key = (mk, "eigvalsh")
    eigvalsh = _KSHARD_EIGH_CACHE.get(ev_key)
    if eigvalsh is None:
        eigvalsh = _make_kshard_eigh(mesh_xy, eigvalsh_only=True)
        _KSHARD_EIGH_CACHE[ev_key] = eigvalsh
    return eigh, eigvalsh


def _midgap_efermi(E: jax.Array, n_occ: int) -> jax.Array:
    """Fixed-band-cut midgap E_F from ascending eigenvalues.

    One spelling, two callers (:func:`_diagonalize_and_get_efermi` and
    :func:`gw_iteration_map`), because which EIGH ran and which E_F rule
    applies are now independent decisions and the rule must not be
    duplicated inside one of the eigh branches.

    Valid for an insulator with a fixed occupied count; the general
    answer, and the one the IBZ needs, is
    :func:`gw.efermi.fermi_level_step` with star weights.
    """
    vbm = jnp.max(E[:, :n_occ])
    cbm = jnp.where(n_occ < E.shape[1], jnp.min(E[:, n_occ:]), vbm)
    return 0.5 * (vbm + cbm)


def _diagonalize_and_get_efermi(
    H: jax.Array, n_occ: int, mesh_xy: Mesh, u_spec: P | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Hermitise + eigh + midgap E_F.  Returns (E, U, efermi_ry).

    Per-k eighs are briefly k-sharded over the device mesh so each
    device only does ``nk / mesh_size`` of them.  The midgap reduction
    runs on the gathered E (small, replicated).

    ``u_spec`` is where U lands; ``None`` replicates it.  Pass
    ``qsgw_density.band_rotation_spec()`` when the CALLER's consumers are
    the device-side rotations, and leave it ``None`` when they are host
    writers — see the two call sites.
    """
    eigh_kshard, _ = _kshard_eigh_kernels(mesh_xy, u_spec)
    E, U = eigh_kshard(H)
    return E, U, _midgap_efermi(E, n_occ)


# The one-device band-tile threshold is owned by ``gw.qsgw_density``
# (``BAND_TILE_BUDGET_FRACTION``, with its derivation); the density scan's
# U-replication route asks the same question and must agree.


def _resolve_sc_eigh(nb: int, mesh_xy: Mesh, config, *, print_fn, nk: int = 1) -> str:
    """``"native"`` or ``"distributed"`` for this iteration's eigh.

    A LAYOUT decision and nothing else.  It used to be a side effect of
    ``density_self_consistent`` — a physics knob that was then off by
    default for scalar QSGW —
    so the only eigh that keeps no whole ``(nb, nb)`` tile on one rank
    was unreachable on the default path.  ``config.sc.eigh`` selects it
    now; the E_F rule stays where it was, with ``density_self_consistent``.

    ``"native"`` is still distributed over the k batch, but the staging
    and local eigh now belong to ``distrib_la``'s ``batch_reshard`` route.
    ``"auto"`` picks a one-tile-distributed backend only when both hold:

    * the mesh has more than one device — on one device "distributed" is
      the same tile with an FFI call around it;
    * one tile exceeds ``qsgw_density.BAND_TILE_BUDGET_FRACTION`` of the
      per-device budget, with the distributed eigh priced beside the
      replicated H and U (``lxkit.memory.admit``, which prints
      the route);

    and then only if the distributed backend actually resolves on this
    mesh.  ``resolve_backend`` is the probe: it raises at RESOLVE time
    naming the failed guard (platform, uncompiled handler, mesh geometry,
    divisibility), so ``auto`` degrades to native with the reason printed
    rather than failing inside the eigh.  An explicit request is not
    probed — it must raise.

    Divisibility is not a condition. ``distributed_eigh_bands`` pads both
    band axes with a large diagonal sentinel and slices back by count, so it
    returns the logical extent at any ``nb``. Zero padding would not do: pad
    eigenvalues at 0.0 sort into the middle of a Ry spectrum and move band
    order, ``_midgap_efermi`` and the occupations.

    The backend probe is asked about ``round_up(nb, pad_div)`` — the
    extent the eigh actually runs at — not about ``nb``.  Probing ``nb``
    would trip ``resolve.py``'s own divisibility guard and degrade every
    indivisible window to native, i.e. reinstate the lifted refusal by
    accident.
    """
    from lxkit import memory

    site = f"SC eigh {int(nk)} x {int(nb)}^2"
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import padded_axis

    ndev = int(mesh_xy.size)
    if ndev <= 1:
        return "native"
    # ``distributed_eigh_bands`` pads to this and slices BACK by count, so
    # an indivisible nb is no longer a reason to refuse or to degrade — it
    # is just a pad.  The backend probe below must therefore be asked about
    # the extent the eigh actually runs at, not about nb.
    nb_solve = padded_axis(
        nb, mesh_xy, name="SC eigensolver band carrier",
        spec=band_sphere_spec(), axis=1).carrier

    from .qsgw_density import BAND_TILE_BUDGET_FRACTION

    def probe():
        from ffi import _services
        _services.ensure_on_path()
        from distrib_la import resolve_backend
        resolve_backend("eigh", "distributed", mesh_xy, n=nb_solve)

    if ndev >= 64 and int(nk) < max(1, ndev // 4):
        try:
            probe()
            return "distributed"
        except (RuntimeError, ValueError) as exc:
            if "GATE " in str(exc):
                raise
            print_fn(
                f"  [sc_iteration] {site}: underfilled batch_reshard guard "
                f"(nk={int(nk)} < {max(1, ndev // 4)} on P={ndev}) could not resolve "
                f"distributed eigh ({type(exc).__name__}: {exc}); falling back to budget admission."
            )

    c128 = 16.0
    budget_b = float(getattr(getattr(config, "memory", None),
                             "per_device_gb", 0.0)) * 1e9
    # The native batch is admitted while one tile stays under the band-tile
    # fraction of the budget; the distributed eigh (input, vectors and
    # workspace faces) is priced beside the replicated H and U it runs with.
    return memory.admit(site, (
        ("native", memory.priced(float(nb) * float(nb) * c128, "native eigh tile", term="operands"),
         BAND_TILE_BUDGET_FRACTION * budget_b if budget_b > 0 else float("inf")),
        ("distributed", memory.Price(
            operands=memory.Term(spread=3.0 * c128 * nb_solve * nb_solve,
                                 source="eigh input, vectors and workspace faces"),
            outside=memory.contexts(), ranks=ndev),
         budget_b - 2.0 * c128 * int(nk) * nb * nb / float(max(1, ndev)))),
        0, probe=probe)


def _sc_eigh_bands(H: jax.Array, *, kind: str, mesh_xy: Mesh, config,
                   eigenvalues_only: bool = False):
    """One repeated-eigh entry point for SC-QSGW and fixed-Sigma evSC.

    ``distrib_la`` owns both routes.  A large tile uses its explicitly
    distributed backend; a fit-size stack uses its ``batch_reshard`` route,
    which stages k over the mesh and runs native tiles concurrently.  Both
    return eigenvectors as columns at ``P(None,'x','y')`` and share the
    logical-band padding/slicing seam in :mod:`gw.qsgw_density`.
    """
    from .qsgw_density import distributed_eigh_bands

    if kind == "distributed":
        return distributed_eigh_bands(
            H, mesh=mesh_xy, distrib_la_backend="distributed",
            distrib_la_batched_route="auto",
            eigenvalues_only=bool(eigenvalues_only))
    if kind == "native":
        ndev = int(mesh_xy.size)
        if ndev >= 64 and int(H.shape[0]) < max(1, ndev // 4):
            try:
                return distributed_eigh_bands(
                    H, mesh=mesh_xy, distrib_la_backend="distributed",
                    distrib_la_batched_route="auto",
                    eigenvalues_only=bool(eigenvalues_only))
            except (RuntimeError, ValueError) as exc:
                if "GATE " in str(exc):
                    raise
        return distributed_eigh_bands(
            H, mesh=mesh_xy, distrib_la_backend="off",
            distrib_la_batched_route="batch_reshard",
            eigenvalues_only=bool(eigenvalues_only))
    raise ValueError(
        f"_sc_eigh_bands: kind must be 'native' or 'distributed', got "
        f"{kind!r}.")


_SMALL_REPLICATED_QP_MAX_BYTES = 32 * 1024 * 1024
_SMALL_REPLICATED_QP_MAX_NB = 128


def _is_small_band_stack(arr) -> bool:
    """True for any ``(nk, nb, nb)`` stack cheap enough to solve on host LAPACK."""
    shape = getattr(arr, "shape", None)
    if shape is None or len(shape) != 3 or int(shape[1]) != int(shape[2]):
        return False
    nk, nb = int(shape[0]), int(shape[1])
    if nb > _SMALL_REPLICATED_QP_MAX_NB:
        return False
    return nk * nb * nb * int(np.dtype(arr.dtype).itemsize) <= _SMALL_REPLICATED_QP_MAX_BYTES


def _is_small_replicated_band_stack(arr) -> bool:
    """True for a replicated/host ``(nk, nb, nb)`` stack cheap enough to solve on host."""
    if not _is_small_band_stack(arr):
        return False
    if not isinstance(arr, jax.Array):
        return True
    sharding = getattr(arr, "sharding", None)
    if sharding is None or getattr(sharding, "is_fully_replicated", False):
        return True
    spec = getattr(sharding, "spec", None)
    return spec is not None and all(p is None for p in spec)


def _replicated_to_host(arr) -> np.ndarray:
    """Fetch a replicated ``jax.Array`` (or host array) locally with zero collectives."""
    if isinstance(arr, jax.Array):
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            return np.asarray(shards[0].data)
    return np.asarray(arr)


def qp_eigh(H: jax.Array, *, mesh_xy: Mesh, config, print_fn):
    """``(E, U)`` of a QP Hamiltonian stack through :func:`_sc_eigh_bands`.

    The one-shot and fixed-point QP solves diagonalise ``H = kin_ion + Σ``
    through the same entry point as every SC map (so SC map 0 and the one-shot share
    their eigensolver): ``H`` is hermitised on the band grid, the k batch is
    staged over the mesh (or each tile distributed, per
    :func:`_resolve_sc_eigh`), ``E`` returns replicated and ``U`` is
    replicated for the host writers -- 16 nk nb^2 B per device, the TASTE 1
    Σ-window figure the kin_ion loader states.  Small stacks (``nb <= 128`` and
    ``<= 32 MiB``) solve on host with ``np.linalg.eigh`` on rank 0 ONLY and
    broadcast ``(E_host, U_host)`` via :func:`broadcast_from_process` so
    degenerate multiplets have bit-identical gauge on every rank.
    """
    from distrib_la import VENDOR_DISTRIBUTED_BACKENDS
    from lxkit import memory as _lx_mem
    sc_cfg = getattr(config, "sc", None)
    requested = str(getattr(sc_cfg, "eigh", "auto")).strip().lower()
    force_dist = bool(
        getattr(sc_cfg, "force_distributed_eigh", False)
        or requested in VENDOR_DISTRIBUTED_BACKENDS
        or (_lx_mem.force_distributed_la() and int(mesh_xy.size) > 1)
    )
    if not force_dist and _is_small_band_stack(H):
        from common.collectives import agree_io_error, broadcast_from_process, gather_to_host
        nk, nb = int(H.shape[0]), int(H.shape[1])
        is_rank0 = (int(jax.process_index()) == 0)
        if _is_small_replicated_band_stack(H):
            H_local = _replicated_to_host(H) if is_rank0 else None
        else:
            H_all = gather_to_host(H)
            H_local = H_all if is_rank0 else None
        err = None
        if is_rank0:
            try:
                H_host = np.asarray(H_local, dtype=np.complex128)
                H_host = 0.5 * (H_host + np.swapaxes(np.conj(H_host), -1, -2))
                E_r0, U_r0 = np.linalg.eigh(H_host)
                E_host = np.ascontiguousarray(E_r0, dtype=np.float64)
                U_host = np.ascontiguousarray(U_r0, dtype=np.complex128)
            except BaseException as exc:  # noqa: BLE001
                err = exc
                E_host = np.zeros((nk, nb), dtype=np.float64)
                U_host = np.zeros((nk, nb, nb), dtype=np.complex128)
        else:
            E_host = np.zeros((nk, nb), dtype=np.float64)
            U_host = np.zeros((nk, nb, nb), dtype=np.complex128)
        agree_io_error(err, path="H_qp", stage="sc_iteration.qp_eigh")
        E_host = np.asarray(
            broadcast_from_process(E_host, src_rank=0, mesh=mesh_xy),
            dtype=np.float64,
        )
        U_host = np.asarray(
            broadcast_from_process(U_host, src_rank=0, mesh=mesh_xy),
            dtype=np.complex128,
        )
        return E_host, U_host
    kind = _resolve_sc_eigh(int(H.shape[1]), mesh_xy, config, print_fn=print_fn,
                            nk=int(H.shape[0]))
    E, U = _sc_eigh_bands(H, kind=kind, mesh_xy=mesh_xy, config=config)
    nb = int(H.shape[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    can_shard = (nb % px == 0 and nb % py == 0)
    return E, _place(U, mesh_xy, _band_rotation_spec() if can_shard else None)


def qp_hamiltonian_sum(kin_ion, sigma_total, mesh_xy):
    """``S = kin_ion + Σ_total`` in one program, kept 2-D band-sharded when divisible."""
    return _band_sharded_add(kin_ion, sigma_total, mesh_xy)


def _is_sharded_array(arr) -> bool:
    """True when ``arr`` has at least one non-None sharding partition axis."""
    sh = getattr(arr, "sharding", None)
    spec = getattr(sh, "spec", None)
    return spec is not None and any(p is not None for p in spec)


def _guard_replicated_band_gather(
    arr,
    mesh_xy,
    *,
    where: str,
    limit_bytes: int = 256 << 20,
) -> None:
    """Refuse unsharded host gather of large ``O(nk * nb^2)`` tensors on ``mesh.size > 1``."""
    if not isinstance(arr, jax.Array):
        return
    eff_mesh = mesh_xy
    if eff_mesh is None:
        eff_mesh = getattr(getattr(arr, "sharding", None), "mesh", None)
    mesh_size = int(getattr(eff_mesh, "size", 1) or 1)
    if mesh_size <= 1:
        return
    nbytes = int(arr.nbytes)
    if nbytes > int(limit_bytes):
        raise RuntimeError(
            f"GATE sc_replicated_u_fallback_oom: {where} attempted an unsharded "
            f"replicated host gather of {nbytes / (1 << 20):.1f} MiB "
            f"(shape={tuple(int(s) for s in arr.shape)}, dtype={arr.dtype}, "
            f"limit={int(limit_bytes) / (1 << 20):.1f} MiB, mesh.size={mesh_size}); "
            "why: materializing a full (nk, nb, nb) eigenvector matrix on every rank "
            "causes O(P) host OOM at production band counts; "
            "fix: keep U 2D band-sharded P(None, 'x', 'y') (pad nb to mesh divisor "
            "and pass keep_sharded=True)."
        )


def _band_rotation_spec() -> P:
    """``gw.qsgw_density.band_rotation_spec()``, resolved lazily.

    Reused rather than re-spelled — a second literal ``P(None,'x','y')``
    in this file would be exactly the drift that spec is a function to
    avoid, and a spec that disagreed would not raise, it would insert a
    silent reshard between the eigh and every ψ rotation.  Lazy because
    every other reference to ``gw.qsgw_density`` in this module is too:
    its import graph adds the FFT and matrix-element helpers, which most
    importers of ``sc_iteration`` do not need.
    """
    from gw.qsgw_density import band_rotation_spec
    return band_rotation_spec()


def _place(x, mesh: Mesh, spec: P | None = None) -> jax.Array:
    """``x`` as a global array on ``mesh`` at ``spec`` (default replicated).

    Three input kinds reach the U consumers and each needs a different
    route; a single ``jnp.asarray`` is wrong for two of them.

    * an already-correctly-placed ``jax.Array`` — ``jax.device_put`` onto
      the same sharding is a no-op, so the default SC path pays nothing;
    * a ``jax.Array`` at another mesh layout, which is what
      ``qsgw_density.distributed_eigh_bands`` and
      ``_make_kshard_eigh(u_spec=...)`` both emit — ``device_put`` reshards
      it on the device.  ``jnp.asarray`` would leave it where it was and
      ``np.asarray`` raises "Fetching value for jax.Array that spans
      non-addressable (non process local) devices" at P>1 (measured,
      job 7889419);
    * a HOST array, which is what the k-star broadcast produces on a
      reduced k-set — ``device_put_process_local``, because plain
      ``jnp.asarray`` builds a SINGLE-DEVICE array (an operand-sharding
      error against the mesh-sharded operands at P>1) and plain
      ``jax.device_put`` fires JAX's hidden replica ``assert_equal``
      all-gather (common.collectives header).

    ``spec=None`` means replicated, which is still what the ω-grid and
    eqp writers want.  The U consumers ask for
    ``qsgw_density.band_rotation_spec`` instead — see
    :func:`_rotate_to_dft_basis`.
    """
    nd = int(np.ndim(x))
    sh = NamedSharding(mesh, P(*([None] * nd)) if spec is None else spec)
    if isinstance(x, jax.Array) and getattr(x, "sharding", None) == sh:
        return x
    return device_put_process_local(x, sh)


_SIGMA_OMEGA_ROTATE_CACHE: dict[
    tuple[int, tuple[int, ...], bool, bool, bool], Callable] = {}


def _rotate_sigma_omega_cube(
    sigma_c_omega_ry: jax.Array,
    U_dft_to_qp: jax.Array,
    *,
    mesh: Mesh,
    to_qp: bool,
    donate: bool = False,
) -> jax.Array:
    """Rotate every frequency row of a correlation-operator cube.

    ``to_qp=True`` computes ``U^dagger Sigma_DFT(omega) U``;
    ``to_qp=False`` computes ``U Sigma_QP(omega) U^dagger``.  The frequency
    axis is scanned instead of joining one giant contraction, so the
    transient rotation holds one ``(nk, nb, nb)`` row.  A band-sharded input
    stays ``P(None,None,'x','y')`` throughout and a replicated input stays
    replicated.  No path gathers a sharded full cube to a device or host.

    This one helper serves both fixed-Sigma eigenvalue iteration and the
    final QP-to-DFT output rotation.  Keeping both directions here pins the
    index convention and the bounded-memory schedule in one place.

    ``donate=True`` rotates the cube in place, one frequency row per
    dispatch into the input's own buffer, and deletes the input: the
    caller must not read it again.  Input and output are then one cube
    instead of two (the scan's stacked output is a second cube; a donated
    ``fori_loop`` carry still compiles a cube-sized copy, measured).  Rows
    are rotated by the same per-row contraction as the scan, so the result
    is bitwise the same.
    """
    from .qsgw_utils import is_band_sharded_sigma_omega

    shape = tuple(int(v) for v in sigma_c_omega_ry.shape)
    sharded = is_band_sharded_sigma_omega(sigma_c_omega_ry)
    key = (mesh_key(mesh), shape, bool(to_qp), bool(sharded), bool(donate))
    fn = _SIGMA_OMEGA_ROTATE_CACHE.get(key)
    if fn is None:
        from .qsgw_density import rotate_band_matrix

        cube_spec = (P(None, None, "x", "y") if sharded
                     else P(None, None, None, None))
        row_spec = (_band_rotation_spec() if sharded
                    else P(None, None, None))
        cube_sh = NamedSharding(mesh, cube_spec)
        row_sh = NamedSharding(mesh, row_spec)
        rotation_sh = NamedSharding(mesh, _band_rotation_spec())

        @jax.jit
        def _kernel(cube, U):
            cube = jax.lax.with_sharding_constraint(cube, cube_sh)
            U = jax.lax.with_sharding_constraint(U, rotation_sh)

            def _one(_carry, sigma_kij):
                rotated = rotate_band_matrix(
                    sigma_kij, U, mesh=mesh, to_qp=bool(to_qp))
                rotated = jax.lax.with_sharding_constraint(
                    rotated, row_sh)
                return None, rotated

            _, out = jax.lax.scan(_one, None, cube, unroll=1)
            return jax.lax.with_sharding_constraint(out, cube_sh)

        @_functools.partial(jax.jit, donate_argnums=(0,))
        def _row_in_place(cube, U, i):
            U = jax.lax.with_sharding_constraint(U, rotation_sh)
            rotated = rotate_band_matrix(
                jax.lax.dynamic_index_in_dim(cube, i, axis=0, keepdims=False),
                U, mesh=mesh, to_qp=bool(to_qp))
            rotated = jax.lax.with_sharding_constraint(rotated, row_sh)
            return jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_index_in_dim(cube, rotated, i, axis=0),
                cube_sh)

        def _in_place(cube, U):
            for i in range(shape[0]):
                cube = _row_in_place(cube, U, np.int32(i))
            return cube

        fn = _in_place if donate else _kernel
        _SIGMA_OMEGA_ROTATE_CACHE[key] = fn
    return fn(sigma_c_omega_ry, U_dft_to_qp)


def _sigma_c_at_dft_diag_from_dft_cube(
    sigma_c_omega_dft_ry: jax.Array,
    sigma_result: SigmaResult,
    *,
    mesh: Mesh,
    print_fn: Callable = print,
) -> np.ndarray:
    """Interpolate the DFT-basis cube diagonal at the DFT energies.

    ``sigma_result.sigma_c_at_dft_diag_ev`` was formed before the SC
    finalize, from the diagonal of the QP-basis cube.  A diagonal cannot be
    similarity-transformed by itself.  After the full cube has undergone the
    one sanctioned QP-to-DFT rotation, extract its much smaller diagonal and
    repeat the canonical output interpolation on the already-recorded omega
    axis and DFT evaluation points.  The full cube is never gathered to host.

    Parameters
    ----------
    sigma_c_omega_dft_ry
        ``(n_omega, n_k, n_band, n_band)`` correlation operator in the DFT
        output basis.  It may be band-sharded.
    sigma_result
        Last-map result carrying the omega grid and DFT-relative evaluation
        energies used by the original interpolation.
    mesh
        Device mesh that owns the cube.

    Returns
    -------
    np.ndarray
        ``(n_k, n_band)`` complex correlation diagonal at ``E_DFT``, in eV
        and in the DFT output basis.
    """
    from .qsgw_utils import interp_sigma_diag_along_omega

    if (sigma_result.omega_grid_ev is None
            or sigma_result.omega_dft_rel_ev is None):
        raise ValueError(
            "a dynamic SC output cube needs its omega grid and DFT-relative "
            "evaluation energies to rebuild Sigma_c(E_DFT)")
    return interp_sigma_diag_along_omega(
        sigma_c_omega_dft_ry, mesh,
        np.asarray(sigma_result.omega_grid_ev, dtype=np.float64),
        np.asarray(sigma_result.omega_dft_rel_ev, dtype=np.float64),
        band_axis=sigma_result.sigma_band_axis, scale=RYD_TO_EV,
        context="DFT-basis Sigma_c at E_DFT after SC finalize",
        print_fn=print_fn,
    )


@_functools.partial(jax.jit, static_argnames=("mesh", "to_qp"))
def _rotate_fixed_matrix(A: jax.Array, U_dft_to_qp: jax.Array, *,
                         mesh: Mesh, to_qp: bool) -> jax.Array:
    """Shared distributed matrix basis change, kept two-axis sharded."""
    from .qsgw_density import rotate_band_matrix

    out = rotate_band_matrix(
        A, U_dft_to_qp, mesh=mesh, to_qp=bool(to_qp))
    return jax.lax.with_sharding_constraint(
        out, NamedSharding(mesh, _band_rotation_spec()))


@_functools.partial(jax.jit, static_argnames=("mesh", "replicated"))
def _rotate_to_dft_basis(O_qp: jax.Array, U: jax.Array, *,
                         mesh: Mesh, replicated: bool = False) -> jax.Array:
    """``O_DFT[m, n] = Σ_pq U[m, p] · O_QP[p, q] · U[n, q]^*`` per k.

    Two calls into ``qsgw_density.rotate_band_matrix``, i.e. the SAME
    primitive ``rotate_bands`` uses, applied once per index.  U STAYS AT
    ``band_rotation_spec`` — no rank holds a full (nb, nb) of it, and
    the (nk, nb, nb) intermediate is sharded too.

    By default (``replicated=False``) the output stays 2-D sharded at
    ``band_rotation_spec`` (``P(None, 'x', 'y')``) whenever both band axes
    divide the mesh, keeping ``delta_h`` and ``H_qp_dft`` distributed end-to-end
    across the SC loop and Anderson mixer (unblocking ``nb = 10,000`` band SC).
    Pass ``replicated=True`` only at the terminal post-SC host-writer seam.
    """
    from gw.qsgw_density import rotate_band_matrix

    out = rotate_band_matrix(O_qp, U, mesh=mesh, to_qp=False)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    can_shard = (not replicated
                 and int(O_qp.shape[-2]) % px == 0
                 and int(O_qp.shape[-1]) % py == 0)
    spec = _band_rotation_spec() if can_shard else P(None, None, None)
    return jax.lax.with_sharding_constraint(out, NamedSharding(mesh, spec))


_BAND_BINARY_CACHE: dict = {}


def _cached_band_op(key, builder, out_sh: NamedSharding):
    """Cached ``jax.jit`` band-carry helper pinned to ``out_sh``."""
    fn = _BAND_BINARY_CACHE.get(key)
    if fn is None:
        if len(_BAND_BINARY_CACHE) >= 32:
            _BAND_BINARY_CACHE.clear()
        fn = jax.jit(builder(), out_shardings=out_sh)
        _BAND_BINARY_CACHE[key] = fn
    return fn


def _band_sharded_add(a: jax.Array, b: jax.Array, mesh: Mesh) -> jax.Array:
    """``a + b`` pinned to :func:`_carry_sharding` (zero all-gather on 2-D carry)."""
    nb = int(a.shape[-1])
    out_sh = _carry_sharding(nb, mesh)
    return _cached_band_op(("add", mesh_key(mesh), nb, out_sh.spec), lambda: (lambda x, y: x + y), out_sh)(a, b)


def _band_sharded_sub_to_entry(
    H_out: jax.Array, H_in: jax.Array, nb: int, nb_pad: int, entry_sh: NamedSharding,
) -> jax.Array:
    """``pad(H_out - H_in)`` directly at ``entry_sh`` (zero gather, zero raw device_put)."""
    pad = int(nb_pad) - int(nb)
    fn = _cached_band_op(
        ("sub_entry", mesh_key(entry_sh.mesh), int(nb), int(nb_pad), entry_sh.spec),
        lambda: ((lambda a, b: a - b) if pad == 0
                 else (lambda a, b: jnp.pad(a - b, ((0, 0), (0, pad), (0, pad))))),
        entry_sh)
    return fn(H_out, H_in)


def _to_entry_sharded(A: jax.Array, nb: int, nb_pad: int, entry_sh: NamedSharding) -> jax.Array:
    """Place/pad carry ``A`` onto ``entry_sh`` without raw ``jax.device_put``."""
    pad = int(nb_pad) - int(nb)
    if pad == 0 and isinstance(A, jax.Array) and getattr(A, "sharding", None) == entry_sh:
        return A
    fn = _cached_band_op(
        ("to_entry", mesh_key(entry_sh.mesh), int(nb), int(nb_pad), entry_sh.spec),
        lambda: ((lambda x: x) if pad == 0
                 else (lambda x: jnp.pad(x, ((0, 0), (0, pad), (0, pad))))),
        entry_sh)
    return fn(A)


_EXACT_DIAG_CHECK_CACHE: dict = {}


def _exact_real_diag_check(H: jax.Array) -> tuple[bool, np.ndarray]:
    """On-device bitwise check that ``H`` is real-diagonal, returning ``(ok, diag_real)``.

    Replaces ``np.asarray(state.H_qp_dft)`` on iteration 0 so a 2-D sharded
    ``P(None, 'x', 'y')`` carry never pulls ``(nk, nb, nb)`` to host or trips
    multi-process non-addressable device errors.
    """
    if not isinstance(H, jax.Array):
        H_np = np.asarray(H)
        nb = int(H_np.shape[1])
        diag = np.diagonal(H_np, axis1=1, axis2=2)
        ok = (not np.any(H_np - diag[:, :, None] * np.eye(nb)[None])
              and not np.any(diag.imag != 0)
              and bool(np.all(np.isfinite(diag.real))))
        return bool(ok), np.ascontiguousarray(diag.real, dtype=np.float64)
    sh = getattr(H, "sharding", None)
    sh_key = (mesh_key(sh.mesh), sh.spec) if isinstance(sh, NamedSharding) else sh
    key = (tuple(int(s) for s in H.shape), str(H.dtype), sh_key)
    fn = _EXACT_DIAG_CHECK_CACHE.get(key)
    if fn is None:
        if len(_EXACT_DIAG_CHECK_CACHE) >= 32:
            _EXACT_DIAG_CHECK_CACHE.clear()
        nb = int(H.shape[1])

        @jax.jit
        def fn(h):
            diag = jnp.diagonal(h, axis1=1, axis2=2)
            idx = jnp.arange(nb)
            off_nz = jnp.any((idx[None, :, None] != idx[None, None, :]) & (h != 0))
            diag_im_nz = jnp.any(jnp.imag(diag) != 0)
            diag_bad = jnp.any(~jnp.isfinite(jnp.real(diag)))
            return ~(off_nz | diag_im_nz | diag_bad), jnp.real(diag)

        _EXACT_DIAG_CHECK_CACHE[key] = fn
    ok_dev, diag_dev = fn(H)
    ok_host, diag_host = jax.device_get((ok_dev, diag_dev))
    return bool(ok_host), np.ascontiguousarray(diag_host, dtype=np.float64)


# ---------------------------------------------------------------------------
# Density self-consistency: rebuild V_H from the CURRENT orbitals
# ---------------------------------------------------------------------------
#
# ON BY DEFAULT for every QSGW deck (``config.density_self_consistent``;
# config resolution promotes an omitted key, 2026-09-23).  With it off this
# module is byte-identical to the fixed-density driver, which is what keeps
# tests/test_invariance_gates.py::test_sc_iteration1_equals_one_shot
# meaningful.

_PSI_G_CACHE: dict = {}
_PSI_G_TOKEN_SEQ = _itertools.count(1)


def clear_psi_g_cache() -> None:
    """Release all cached DFT ``psi(G)`` / ``box_index`` device buffers."""
    _PSI_G_CACHE.clear()


def _psi_g_identity_token(obj):
    """Return ``(token, weakref_or_none)`` preventing CPython ``id()`` ABA reuse."""
    try:
        ref = _weakref.ref(obj)
        return ("wref", id(obj)), ref
    except TypeError:
        tok = getattr(obj, "_psi_g_cache_token", None)
        if tok is None:
            tok = next(_PSI_G_TOKEN_SEQ)
            try:
                setattr(obj, "_psi_g_cache_token", tok)
            except (AttributeError, TypeError):
                return None, None
        return ("tok", tok), None


@_functools.lru_cache(maxsize=None)
def _hartree_density_embed_kernel(mesh_xy: Mesh, nb_full: int):
    """Place blockdiag(active U, inactive I) directly on the full XY mesh.

    The canonical embedding helper builds an eye before its final sharding
    constraint. Keep that work inside one cached JIT so the O(nb_full²)
    eye and the sharded output share one compiled placement boundary;
    there is no Python-eager eye array between them.
    """
    from .wavefunction_bundle import _face_embed_active_U

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    can_xy = (int(nb_full) % px == 0 and int(nb_full) % py == 0)
    out_sh = NamedSharding(mesh_xy, P(None, 'x', 'y') if can_xy else P(None, None, None))

    @jax.jit(out_shardings=out_sh)
    def kernel(active):
        return _face_embed_active_U(
            active, nb_full=nb_full, a_lo=0, mesh_xy=mesh_xy)

    return kernel


def _dft_psi_sphere(inputs):
    """DFT ψ(G) on the SC k-set over global ``band_slices.sigma_range`` ``[b0, b3)``,
    loaded ONCE at ``band_sphere_spec`` (never read wider and sliced, which
    replicates the band axis; never reconstructed from ``(0, nb_sigma)``).
    """
    from common.wfn_layout import band_sphere_spec

    b_lo, b_hi = inputs.band_slices.sigma_range
    nb_sigma = int(inputs.kin_ion_dft.shape[1])
    if (b_hi - b_lo) != nb_sigma:
        raise ValueError(
            f"_dft_psi_sphere: band_slices.sigma_range={(b_lo, b_hi)} spans "
            f"{b_hi - b_lo} bands but the SC carry is {nb_sigma} wide.  These "
            f"describe the same active subspace and a mismatch means one of "
            f"them is b0-relative where the other is global.")
    # Key on the GLOBAL RANGE, not on its width: two windows of equal
    # extent at different b0 are different ψ and must not share a cache
    # entry.
    from common.four_current_model import resolve_four_current_representation
    representation = resolve_four_current_representation(
        bool(inputs.config.bispinor), inputs.config.bispinor_gw)
    carrier_bispinor = bool(representation.current_bispinor)
    carrier_lift = representation.current_lift
    # Key with weakref / monotonic token (never raw id(wfn) alone, avoiding
    # CPython address-reuse ABA hazards across loaders/meshes in one process).
    wfn_tok, wfn_ref = _psi_g_identity_token(inputs.wfn)
    mesh_tok, mesh_ref = _psi_g_identity_token(inputs.mesh_xy)
    key = (
        None if (wfn_tok is None or mesh_tok is None) else (
            wfn_tok, mesh_tok, b_lo, b_hi,
            carrier_bispinor, carrier_lift, inputs.sym.parent_k_domain)
    )
    hit = None
    if key is not None:
        entry = _PSI_G_CACHE.get(key)
        if entry is not None:
            e_wref, e_mref, e_val = entry
            wfn_ok = (e_wref is None) or (e_wref() is inputs.wfn)
            mesh_ok = (e_mref is None) or (e_mref() is inputs.mesh_xy)
            live_ok = not (isinstance(e_val[0], jax.Array) and e_val[0].is_deleted())
            if wfn_ok and mesh_ok and live_ok:
                hit = e_val
            else:
                _PSI_G_CACHE.pop(key, None)
    if hit is None:
        # ONE-TIME ROW.  The section is entered every iteration but only
        # the first does work, so ``vh.psi_load``'s count is the iteration
        # count and its total is the single WFN.h5 read.  It exists so
        # that read shows as its own row instead of as unexplained SELF
        # time on ``vh.rebuild``.
        with timing.section("vh.psi_load"):
            spec = band_sphere_spec()
            psi = inputs.wfn.load(
                bands=(b_lo, b_hi), k=inputs.sym.parent_k_domain, sharding=spec,
                bispinor=carrier_bispinor,
                bispinor_lift=carrier_lift)
            # Use the loader's canonical resident index.  rho_from_wfns and
            # mtxel_sweep both accept a jax.Array and then their jnp.asarray
            # calls are identity operations.  Caching the host table here
            # made each SC map independently stage the same replicated
            # nk*Ngrid*i32 buffer.
            bidx = inputs.wfn.box_index_dev(
                k=inputs.sym.parent_k_domain, mesh=inputs.mesh_xy)
        hit = (psi, bidx)
        if key is not None:
            _PSI_G_CACHE[key] = (wfn_ref, mesh_ref, hit)
            if wfn_ref is not None:
                _weakref.finalize(inputs.wfn, _PSI_G_CACHE.pop, key, None)
            if mesh_ref is not None:
                _weakref.finalize(inputs.mesh_xy, _PSI_G_CACHE.pop, key, None)
    return hit


def _kstar(inputs):
    """The loop's k-star map; identity when symmetry is not in use.

    Returning an identity map rather than ``None`` is what lets
    ``gw_iteration_map`` be written ONCE: ``select``/``broadcast`` are
    no-ops on it, so the full-BZ path is the same code, not a branch.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import KStarMap
    ks = getattr(inputs, "kstar", None)
    if ks is not None:
        return ks
    return KStarMap.identity(int(inputs.kin_ion_dft.shape[0]))


# The electrons the SC density may leave out of a band cut are budgeted
# once, ``gw.qsgw_density.DENSITY_TAIL_ELECTRON_TOL``: the window cut
# below and the occupied cut inside ``rho_from_wfns`` share it.


def _density_window_occupations(occ, kweights, nb_window: int,
                                f_spin: float):
    """The QP-window occupations the density uses, after refusing a tail.

    WHY THE WINDOW IS ENOUGH.  ``rho = f_spin sum_k w_k sum_n f_nk
    |psi~_nk|^2`` with ``psi~ = psi . blockdiag(U_qp, 1)``.  ``U_qp`` mixes
    only inside ``[b0, b3)`` (``b0 = 0``, :func:`run_sc_driver`), so every
    band at or above ``b3`` is its own unrotated DFT state and enters only
    through its own weight ``f_nk``.  Leaving those bands out moves rho by
    ``f_spin sum_k w_k sum_{n>=b3} f_nk |psi_nk|^2``, whose integral of
    ``|.|`` is at most ``D = f_spin sum_k w_k sum_{n>=b3} |f_nk|``
    electrons (each ``|psi|^2`` integrates to one and the star average is an
    average).  The Dirac current carries the same per-state weights and
    ``|J| <= rho`` state by state (J = j/c), so D bounds it too.  ``D == 0``
    makes the cut exact, not approximate; the check is on D itself.

    ``occ`` is the rotated bundle's table on the density's k rows: tiny and
    replicated ``P(None, None)`` (``rotate_wavefunctions``), so the slice
    below cannot re-replicate anything.  Returns ``(occ_window, D)``.
    """
    from gw.qsgw_density import (DENSITY_TAIL_ELECTRON_TOL,
                                 density_tail_electrons)

    nb_window = int(nb_window)
    if int(occ.shape[1]) < nb_window:
        raise ValueError(
            f"SC density occupations have {int(occ.shape[1])} bands, fewer "
            f"than the {nb_window}-band QP window")
    dropped = float(density_tail_electrons(occ, kweights, f_spin)[nb_window])
    if not np.isfinite(dropped) or dropped > DENSITY_TAIL_ELECTRON_TOL:
        raise ValueError(
            "GATE sc_density_band_cut: bands at or above the QP window "
            f"[0, {nb_window}) carry {dropped:.3e} electrons per cell "
            f"(budget {DENSITY_TAIL_ELECTRON_TOL:.0e}).  The density is "
            "built from the QP window only, because the QP rotation mixes "
            "nothing above it; an occupied state there would be silently "
            "dropped.  Widen the QP window (ncond) in a new calculation.")
    return occ[:, :nb_window], dropped


# Timed under ``vh.rebuild`` (children: ``vh.psi_load``, ``vh.rho``,
# ``vh.poisson``, optional ``vh.transverse_field``, ``mtxel.sweep``).
@timing.timed("vh.rebuild")
def rebuild_hartree_dft_basis(inputs, U_qp, occupations_full,
                              efermi_ry: float) -> SCExactHartree:
    """Exact direct Hartree in the DFT basis from iteration-i orbitals.

    The cycle this closes::

        H_i --eigh--> E, U_qp --+--> psi_qp = rotate(psi_dft, U_qp)
                                +--> occ = f(E);  rho_i = sum_n f|psi_qp|^2
                                +--> V_H[rho_i],  W_i,  Sigma_i
        H_{i+1} = T + V_loc + V_NL + V_H[rho_i] + Sigma[psi_i, W_i]

    V_H and Sigma are built from the SAME iteration-i orbitals and both
    land in H_{i+1}, so the fixed point is rho = rho[psi(H)] with H
    containing V_H[rho].  ``kin_ion_dft`` stays pristine T+V_loc+V_NL, so
    V_H arrives only through ``delta_h`` and cannot double-count.

    RETURNED IN THE DFT BASIS, AND CONTRACTED THERE.  The density scan applies
    ``U_qp`` without materialising the full rotated wavefunction; matrix
    elements use the unrotated DFT orbitals because H is assembled around a
    pristine DFT-basis ``kin_ion_dft``.

    No mixing: straight rho_out feedback, by owner ruling (2026-08-04).
    """
    from gw.efermi import occupied_band_count
    from gw.qsgw_density import rho_from_wfns
    from common.four_current_model import resolve_four_current_representation
    from psp.dft_scalars import spin_degeneracy_factor
    from psp.dft_scalars import build_hartree_potential
    from file_io.qe_save_reader import dft_sys_dim
    from common.mtxel_sweep import (SweepGeometry,
                                    four_current_potential_operator,
                                    local_potential_operator,
                                    sweep_matrix_elements)
    from psp.dft_operators import padded_gvectors

    # ONE resident ψ(G) serves the density AND the sweep: the QP window
    # [b0, b3), read by the loader directly at its band-sharded carrier.
    # Nothing below slices its band axis (_dft_psi_sphere says why).
    psi_G, bidx = _dft_psi_sphere(inputs)
    nk = int(psi_G.shape[0])
    nb_logical = int(inputs.band_slices.nb_sigma)
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import authenticate_axis, padded_axis, strip_axis
    band_axis = padded_axis(
        nb_logical, inputs.mesh_xy, name='SC Hartree band sphere',
        spec=band_sphere_spec(), axis=1)
    authenticate_axis(psi_G, band_axis, axis=1,
                      where='SC exact Hartree band sphere')
    # The rotated bundle carries its face-mesh pad; rho_from_wfns owns the
    # further zero-occupation pad to the sphere carrier before its scan.
    bundle_shape = tuple(inputs.wfns_dft.enk.shape)
    if tuple(np.shape(occupations_full)) != bundle_shape:
        raise ValueError(
            'SC exact Hartree occupations must match the rotated bundle '
            f'{bundle_shape}; '
            f'got {np.shape(occupations_full)}')
    from centroid.sampling_metric import full_k_quadrature_weights
    kweights = (full_k_quadrature_weights(inputs.wfn, inputs.wfn.symmetry())
                if inputs.sym.parent_k_domain == "full_bz" else
                np.asarray(inputs.wfn.kweights, dtype=np.float64))
    kweights = kweights / kweights.sum()
    rows = jnp.asarray(inputs.sym.kirr_fullids, dtype=jnp.int32)
    U_qp = jnp.take(U_qp, rows, axis=0)
    occ = jnp.take(jnp.asarray(occupations_full), rows, axis=0)
    if int(U_qp.shape[1]) != nb_logical or int(U_qp.shape[2]) != nb_logical:
        raise ValueError(
            f'SC exact Hartree active rotation must be {nb_logical} square; '
            f'got {U_qp.shape[-2:]}')
    f_spin = spin_degeneracy_factor(inputs.wfn)
    occ, dropped = _density_window_occupations(
        occ, kweights, nb_logical, f_spin)
    U_density = _hartree_density_embed_kernel(
        inputs.mesh_xy, band_axis.carrier)(U_qp)
    log.debug(
        f'    V_H rebuild: current-map occupations on the QP window '
        f'[0, {nb_logical}) (tail above it: {dropped:.1e} e), '
        f'mu={float(efermi_ry) * RYD_TO_EV:.8f} eV')

    grid = tuple(int(v) for v in inputs.wfn.fft_grid)
    representation = resolve_four_current_representation(
        bool(inputs.config.bispinor), inputs.config.bispinor_gw)
    include_current = bool(representation.current_bispinor)
    # psi_G is on the current carrier (_dft_psi_sphere); the charge is its
    # leading Pauli block psi_L (docs/theory/bispinor-gw.md#carrier).
    charge_ns = (int(inputs.wfn.nspinor) if include_current
                 else int(psi_G.shape[2]))
    # One density-scan shape per SC run: the rotated band count only grows
    # with SC hold margin (max(4, ceil(10% * live))), so minor map-to-map QP
    # occupation-tail shifts never change the compiled density scan shape.
    from .qsgw_density import sc_density_active_band_floor
    session = getattr(inputs, "fixed_quadrature_session", None)
    rotated_floor = 0
    if session is not None:
        rotated_floor = session["density_active_bands"] = sc_density_active_band_floor(
            np.asarray(occ), np.asarray(kweights), f_spin,
            nb_max=nb_logical,
            previous_floor=int(session.get("density_active_bands", 0)))
    fields = rho_from_wfns(
        psi_G, occ, kweights, U=U_density, mesh=inputs.mesh_xy,
        min_active_bands=rotated_floor,
        box_index=bidx, fft_grid=grid,
        cell_volume=float(inputs.wfn.cell_volume),
        spin_degeneracy=f_spin,
        include_dirac_current=include_current,
        charge_nspinor=charge_ns, sym=inputs.sym,
        memory_budget_bytes=float(getattr(getattr(inputs.config, "memory", None),
                                          "per_device_gb", 0.0)) * 1e9)
    rho_r = fields[0] if include_current else fields
    expected_electrons = f_spin * occupied_band_count(occ, kweights)
    with timing.section("vh.poisson"):
        V_H_r = build_hartree_potential(
            rho_r, inputs.wfn,
            truncation_2d=(dft_sys_dim(
                inputs.wfn, fallback=inputs.config.sys_dim) == 2),
            expected_electrons=expected_electrons,
            already_symmetrized=True)

    V_T_r = None
    if include_current:
        from ffi import _services
        _services.ensure_on_path()
        from psp.dft_operators import transverse_potential_from_current
        from vcoul import COULOMB_GAUGE_TT_SIGN

        current_projected = jnp.asarray(fields[1:], dtype=jnp.float64)
        if log.isEnabledFor(logging.DEBUG):
            ngrid = int(np.prod(grid))
            current_g0 = jnp.sum(current_projected, axis=(-3, -2, -1)) / np.sqrt(ngrid)
            j0_norm, j_norm = (float(v) for v in jax.device_get((
                jnp.linalg.norm(current_g0), jnp.linalg.norm(current_projected))))
            current_scale = max(j_norm, np.finfo(np.float64).tiny)
            log.debug(
                "    SC projected Dirac-current G=0 diagnostic (J=j/c): "
                f"||J0||={j0_norm:.6e}, ||J||={current_scale:.6e}, "
                f"ratio={j0_norm / current_scale:.6e}; "
                "periodic TT sets G=0 to zero")
        with timing.section("vh.transverse_field"):
            V_T_r = transverse_potential_from_current(
                current_projected,
                jnp.asarray(inputs.wfn.bdot, dtype=jnp.float64),
                jnp.asarray(inputs.wfn.bvec, dtype=jnp.float64),
                float(inputs.wfn.blat),
                bool(getattr(inputs.config, "sys_dim", 3) == 2),
                tt_metric_sign=float(COULOMB_GAUGE_TT_SIGN),
                transverse_hartree=bool(getattr(
                    inputs.config, "bispinor_transverse_hartree", True)))

    gtab = padded_gvectors(inputs.wfn, k=inputs.sym.parent_k_domain)
    # Both branches sweep the resident sphere itself: the four-current
    # operator reads the charge from the leading charge_ns components.
    geom_matrix = SweepGeometry(
        mesh=inputs.mesh_xy, fft_grid=grid,
        ngkmax=int(psi_G.shape[3]), nb=nb_logical,
        ns=int(psi_G.shape[2]), nk=nk,
        cell_volume=float(inputs.wfn.cell_volume))
    authenticate_axis(psi_G, geom_matrix.band_axis, axis=1,
                      where='SC exact Hartree matrix band sphere')
    op = (four_current_potential_operator(geom_matrix, V_H_r, V_T_r, charge_nspinor=charge_ns)
          if V_T_r is not None else local_potential_operator(geom_matrix, V_H_r))
    H_raw = sweep_matrix_elements(
        psi_G, operator=op, geom=geom_matrix,
        gvecs=gtab.gvecs, gmask=gtab.mask, box_index=bidx, kvecs=gtab.kvecs)
    H_scalar, H_transverse = ((H_raw[:, 0], H_raw[:, 1]) if V_T_r is not None else (H_raw, None))
    del H_raw
    from symmetry_maps import unfold_file_wedge_band_operator

    def _finish_hartree(panel, name):
        panel = unfold_file_wedge_band_operator(inputs.sym, panel, trs_rule="conj")
        for axis in (-2, -1):
            authenticate_axis(panel, geom_matrix.band_axis, axis=axis,
                              where=f'SC exact Hartree {name}')
        return strip_axis(strip_axis(panel, geom_matrix.band_axis, axis=-2),
                          geom_matrix.band_axis, axis=-1)

    H_scalar = _finish_hartree(H_scalar, 'scalar')
    if H_transverse is not None:
        H_transverse = _finish_hartree(H_transverse, 'transverse')
    return SCExactHartree(
        scalar_dft=H_scalar,
        transverse_dft=H_transverse,
        efermi_ry=float(efermi_ry))


def _residency_census(named) -> None:
    """One line per named array: global bytes, bytes addressable HERE, spec.

    The SC loop's (nk, nb, nb)-class objects are what decide how many bands
    a rank can hold, and a replicated one is invisible in any aggregate
    number — every rank simply has its own full copy.  Reading the bytes
    off ``addressable_shards`` is the only way to tell "sharded" from
    "sharded in the docstring": a ``device_put`` that silently fell back to
    replicated reports the global size here.

    Printed once per run (iteration 0), so it costs one host round trip of
    metadata and no device work.
    """
    log.debug("    SC residency census (global / addressable here):")
    for name, a in named:
        if a is None:
            continue
        try:
            local = sum(sh.data.nbytes for sh in a.addressable_shards)
            spec = getattr(getattr(a, "sharding", None), "spec", "?")
        except AttributeError:
            local, spec = int(np.asarray(a).nbytes), "host"
        log.debug(
            f"      {name:22s} {tuple(a.shape)!s:18s} "
            f"{a.nbytes / 2**20:10.3f} / {local / 2**20:9.3f} MiB  "
            f"1/{a.nbytes / max(local, 1):<4.0f} {spec}")


_SIGMA_STAGE_STATS_CACHE: dict = {}


def _sigma_stage_stats_program(sx, vh, sxc):
    """Single fused ``@jax.jit`` reduction for :func:`_check_sigma_stage`.

    Computes all finite/NaN/max-abs statistics for ``Σ_x``, ``V_H``, and
    ``Σ_xc`` plus sign and physical-range statistics for the ``Σ_x`` diagonal
    in ONE device program and ONE 14-scalar host read (replacing 4 sequential
    host syncs and closing the ``Σ_c`` / ``Σ_xc`` NaN/Inf hole).
    """
    def _arr_key(a):
        sh = getattr(a, "sharding", None)
        sh_k = (mesh_key(sh.mesh), sh.spec) if isinstance(sh, NamedSharding) else sh
        return (tuple(int(s) for s in a.shape), str(a.dtype), sh_k)

    key = (_arr_key(sx), _arr_key(vh), _arr_key(sxc))
    fn = _SIGMA_STAGE_STATS_CACHE.get(key)
    if fn is not None:
        return fn
    if len(_SIGMA_STAGE_STATS_CACHE) >= 32:
        _SIGMA_STAGE_STATS_CACHE.clear()

    def _finite_triple(arr):
        if int(arr.size) == 0:
            z = jnp.float64(0.0)
            return z, z, z
        if jnp.iscomplexobj(arr):
            re, im = jnp.real(arr), jnp.imag(arr)
            finite = jnp.isfinite(re) & jnp.isfinite(im)
            isnan = jnp.isnan(re) | jnp.isnan(im)
        else:
            finite = jnp.isfinite(arr)
            isnan = jnp.isnan(arr)
        mag = jnp.where(finite, jnp.abs(arr), 0.0)
        return (
            jnp.sum(~finite).astype(jnp.float64),
            jnp.sum(isnan).astype(jnp.float64),
            jnp.max(mag).astype(jnp.float64),
        )

    @jax.jit
    def fn(sigma_x, v_h, sigma_xc):
        sx_bad, sx_nan, sx_max = _finite_triple(sigma_x)
        vh_bad, vh_nan, vh_max = _finite_triple(v_h)
        sxc_bad, sxc_nan, sxc_max = _finite_triple(sigma_xc)
        sig_x_diag_ev = jnp.real(jnp.diagonal(sigma_x, axis1=1, axis2=2)) * RYD_TO_EV
        if int(sig_x_diag_ev.size) == 0:
            z = jnp.float64(0.0)
            diag_n_pos = diag_min = diag_max = diag_n_oor = diag_n_nf = z
        else:
            diag_n_pos = jnp.sum(sig_x_diag_ev > 0.0).astype(jnp.float64)
            diag_min = jnp.min(sig_x_diag_ev).astype(jnp.float64)
            diag_max = jnp.max(sig_x_diag_ev).astype(jnp.float64)
            diag_n_oor = jnp.sum((sig_x_diag_ev < -200.0) | (sig_x_diag_ev > 0.0)).astype(jnp.float64)
            diag_n_nf = jnp.sum(~jnp.isfinite(sig_x_diag_ev)).astype(jnp.float64)
        return jnp.stack([
            sx_bad, sx_nan, sx_max,
            vh_bad, vh_nan, vh_max,
            sxc_bad, sxc_nan, sxc_max,
            diag_n_pos, diag_min, diag_max, diag_n_oor, diag_n_nf,
        ])

    _SIGMA_STAGE_STATS_CACHE[key] = fn
    return fn


def _check_sigma_stage(sigma_result: SigmaResult, *, print_fn) -> None:
    """The Σ stage gates, once per SC iteration, in ONE fused host sync.

    Collapses the four sequential device reductions (``Σ_x`` finite, ``V_H``
    finite, ``Σ_x`` diagonal negative sign, ``Σ_x`` diagonal in ``[-200, 0]``
    eV) plus an explicit NaN/Inf check on ``sigma_xc_kij_ry`` (catching NaN/Inf
    confined to ``Σ_c``) into ONE cached fused ``@jax.jit`` reduction and ONE
    14-scalar ``jax.device_get`` host read.

    A non-finite ``sigma_xc_kij_ry`` is always refused with
    :class:`common.sanity.NonFiniteResultError` (unless
    ``LORRAX_ALLOW_NONFINITE_RESULT=1`` is set), preventing a NaN ``Σ_c`` from
    burning the remaining ``max_iter`` budget.  Message spellings remain
    identical to ``common.sanity`` / ``gw_jax``.
    """
    from common import sanity

    sx = sigma_result.sigma_x_kij_ry
    vh = sigma_result.v_h_kij_ry
    sxc = sigma_result.sigma_xc_kij_ry

    any_jax = any(
        isinstance(a, jax.Array) or hasattr(a, "addressable_shards")
        for a in (sx, vh, sxc)
    )
    if any_jax:
        sx_j = sx if isinstance(sx, jax.Array) else jnp.asarray(sx)
        vh_j = vh if isinstance(vh, jax.Array) else jnp.asarray(vh)
        sxc_j = sxc if isinstance(sxc, jax.Array) else jnp.asarray(sxc)
        stats = _sigma_stage_stats_program(sx_j, vh_j, sxc_j)(sx_j, vh_j, sxc_j)
        vals = np.asarray(jax.device_get(stats), dtype=np.float64)
        (
            sx_bad, sx_nan, sx_max,
            vh_bad, vh_nan, vh_max,
            sxc_bad, sxc_nan, sxc_max,
            diag_n_pos, diag_min, diag_max, diag_n_oor, diag_n_nf,
        ) = (float(v) for v in vals)
        sx_size, vh_size, sxc_size = int(sx_j.size), int(vh_j.size), int(sxc_j.size)
        diag_size = int(sx_j.shape[0]) * int(min(sx_j.shape[1], sx_j.shape[2]))
    else:
        def _host_triple(a):
            arr = np.asarray(a)
            if arr.size == 0:
                return 0.0, 0.0, 0.0, 0
            fin = np.isfinite(arr.real) & (
                np.isfinite(arr.imag) if np.iscomplexobj(arr) else True)
            nan = np.isnan(arr.real) | (
                np.isnan(arr.imag) if np.iscomplexobj(arr) else False)
            nbad = int(np.count_nonzero(~fin))
            mabs = float(np.abs(arr[fin]).max()) if nbad < arr.size else 0.0
            return float(nbad), float(np.count_nonzero(nan)), mabs, int(arr.size)

        sx_bad, sx_nan, sx_max, sx_size = _host_triple(sx)
        vh_bad, vh_nan, vh_max, vh_size = _host_triple(vh)
        sxc_bad, sxc_nan, sxc_max, sxc_size = _host_triple(sxc)
        diag = np.real(np.diagonal(np.asarray(sx), axis1=1, axis2=2)) * RYD_TO_EV
        diag_size = int(diag.size)
        if diag_size == 0:
            diag_n_pos = diag_min = diag_max = diag_n_oor = diag_n_nf = 0.0
        else:
            diag_n_pos = float(np.count_nonzero(diag > 0.0))
            diag_min = float(np.min(diag))
            diag_max = float(np.max(diag))
            diag_n_oor = float(np.count_nonzero((diag < -200.0) | (diag > 0.0)))
            diag_n_nf = float(np.count_nonzero(~np.isfinite(diag)))

    # Explicit NaN/Inf gate on sigma_xc_kij_ry (always enforced; refuses unless
    # LORRAX_ALLOW_NONFINITE_RESULT=1 is explicitly set, matching refuse_nonfinite).
    if int(sxc_bad) > 0 and sxc_size > 0:
        msg = (
            f"Σ_xc contains {int(sxc_bad)} non-finite entries of {sxc_size} "
            f"({int(sxc_nan)} NaN, {int(sxc_bad) - int(sxc_nan)} Inf); largest "
            f"finite magnitude {sxc_max:.6e}.  This object is a RESULT, so the "
            f"run is refused rather than continuing the SC loop with NaN/Inf."
        )
        allow_env = os.environ.get("LORRAX_ALLOW_NONFINITE_RESULT", "").strip().lower()
        if allow_env in ("1", "true", "yes", "on"):
            sanity.warn(
                msg + "  Continuing anyway: LORRAX_ALLOW_NONFINITE_RESULT is set.",
                print_fn=print_fn,
            )
        else:
            text = f"  *** LORRAX SANITY FAILURE: {msg} ***"
            try:
                print_fn(text)
            except Exception:
                print(text, flush=True)
            raise sanity.NonFiniteResultError(
                msg + "  Set LORRAX_ALLOW_NONFINITE_RESULT=1 to continue for forensics."
            )

    if not sanity.sanity_enabled():
        return

    sanity.report_finite_stats(
        "Σ_x", (int(sx_bad), int(sx_nan), float(sx_max), sx_size), print_fn=print_fn)
    sanity.report_finite_stats(
        "V_H", (int(vh_bad), int(vh_nan), float(vh_max), vh_size), print_fn=print_fn)
    if diag_size > 0:
        if int(diag_n_pos):
            sanity.warn(
                f"Σ_x diagonal (eV): {int(diag_n_pos)} of {diag_size} entries are not "
                f"negative (worst {diag_max:.6f}).  This quantity is negative by "
                f"construction — suspect a sign, conjugation or band-index slip.",
                print_fn=print_fn,
            )
        if int(diag_n_nf):
            sanity.warn(
                f"Σ_x diagonal (eV) contains {int(diag_n_nf)} non-finite entries.",
                print_fn=print_fn,
            )
        elif int(diag_n_oor):
            sanity.warn(
                f"Σ_x diagonal (eV): {int(diag_n_oor)} of {diag_size} entries outside the physical "
                f"window [-200, 0] eV (observed range [{diag_min:.4f}, {diag_max:.4f}] eV).",
                print_fn=print_fn,
            )


def _report_extrapolation_eqp_shift(
    H_extrap, H_unextrap, *, mesh_xy, n_occ, iteration) -> None:
    """Diagonalize both Σ's H and report the correction AT THE EQP LEVEL.

    WHY A SECOND DIAGONALIZATION IS WORTH ITS COST.  The extrapolation report
    in ``gw.ppm_pipeline`` states the correction to Σ_c on the band diagonal.
    That is not the same number as the correction to E_nk, and the difference
    is not a detail: Σ's off-diagonals move too, so the eigenvalue shift is
    the diagonal shift PLUS the eigenvector response, and near a small gap the
    second term is not small.  The quantity an operator acts on is the eqp
    level, so the eqp level is what gets reported beside its un-extrapolated
    twin.

    TWO DIAGONALIZATIONS, NOT FOUR.  Both are ``eigvalsh`` — eigenvalues only,
    no eigenvectors, because nothing here feeds back into the iteration.  The
    rejected alternative is diagonalizing each of the three band brackets and
    extrapolating the EIGENVALUES, which is four diagonalizations AND is
    wrong: eigenvalues are not linear in the matrix, so an extrapolated
    spectrum is the spectrum of no Hamiltonian (see
    ``band_extrapolation.extrapolation_weights``).

    THE H's HERE ARE THE FULL QSGW H's (every QP-window identity keeps its
    full Sigma), so the two arms differ in exactly ONE thing, the band-sum
    tail in Σ_c.
    """
    _, eigvalsh = _kshard_eigh_kernels(mesh_xy, _band_rotation_spec())
    e_ext = np.asarray(eigvalsh(H_extrap), dtype=np.float64) * RYD_TO_EV
    e_n3 = np.asarray(eigvalsh(H_unextrap), dtype=np.float64) * RYD_TO_EV
    d = e_ext - e_n3
    nb = e_ext.shape[1]
    n_occ = max(0, min(int(n_occ), nb))

    lines = [
        f"    -- band-extrapolation effect on E_nk, iteration "
        f"{iteration} (two eigvalsh: extrapolated vs N3) --",
    ]
    if n_occ and n_occ < nb:
        # eigvalsh returns ASCENDING eigenvalues, so the band cut at n_occ is
        # the VBM/CBM split on both arms by construction.
        vbm_e, cbm_e = e_ext[:, n_occ - 1].max(), e_ext[:, n_occ].min()
        vbm_3, cbm_3 = e_n3[:, n_occ - 1].max(), e_n3[:, n_occ].min()
        lines += [
            f"       VBM   S(N3) = {vbm_3:+11.6f}  ->  S_inf = "
            f"{vbm_e:+11.6f} eV   ({vbm_e - vbm_3:+.6f})",
            f"       CBM   S(N3) = {cbm_3:+11.6f}  ->  S_inf = "
            f"{cbm_e:+11.6f} eV   ({cbm_e - cbm_3:+.6f})",
            f"       gap   S(N3) = {cbm_3 - vbm_3:+11.6f}  ->  S_inf = "
            f"{cbm_e - vbm_e:+11.6f} eV   "
            f"({(cbm_e - vbm_e) - (cbm_3 - vbm_3):+.6f})",
        ]
    lines.append(
        f"       over all (k, band): mean {d.mean():+.6f}  "
        f"RMS {float(np.sqrt(np.mean(d ** 2))):.6f}  "
        f"max |dE| {float(np.max(np.abs(d))):.6f} eV")
    # THE SIGN IS THE DIAGNOSTIC.  The 1/N law was measured to decay FASTER
    # than the data over the sampled window, so the fit projects more
    # remaining tail than exists and lands BELOW the truth on every state
    # (module docstring, 2026-08-16).  A correction that is not one-signed
    # here is therefore a statement about this deck, and worth seeing.
    frac_neg = float(np.mean(d < 0.0))
    lines.append(
        f"       {100 * frac_neg:.1f} % of states moved DOWN.  The 1/N form "
        f"is known to undershoot one-signed against a measured S(508); a "
        f"MIXED sign here means this deck's three points are not in the "
        f"regime the form was calibrated on.")
    log.info("\n".join(lines))


def resolve_map_tangential_recipe(
    config, wfns, meta, *, mesh_xy, sym, wfn, energy_ev, states_mask, frame_mu_ev,
    occupation_state, support_session=None, print_fn=print,
):
    """Bind tangential census and resolve recipe (shared by one-shot and SC map)."""
    from centroid.sampling_metric import full_k_quadrature_weights
    from .qp_support import requested_reads_ev, screening_transfer_reads_ev
    from .tangential_recipe import (
        SUPPORT_READ_PAD_EV, bind_tangential_census, resolve_tangential_recipe)

    census_inputs = dict(
        trs_allowed=sym.trs_allowed,
        state_capacity=wfn.occupation_state_capacity,
        kweights=full_k_quadrature_weights(wfn, wfn.symmetry()),
    )
    bind_tangential_census(wfns, meta, occupation_state=occupation_state, **census_inputs)
    support_reads_ev = frame_mu_ev + requested_reads_ev(
        energy_ev, states_mask, config.sigma.omega_step_ev, pad_ev=SUPPORT_READ_PAD_EV)
    required_reads_ev = screening_transfer_reads_ev(
        config.sigma, energy_ev, states_mask, frame_mu_ev)
    kwargs = {} if support_session is None else dict(support_session=support_session)
    meta.tangential_recipe = resolve_tangential_recipe(
        config, wfns, meta, mesh_xy=mesh_xy, print_fn=print_fn,
        support_reads_ev=support_reads_ev, required_reads_ev=required_reads_ev,
        occupation_state=occupation_state, **kwargs)
    return meta.tangential_recipe, census_inputs, support_reads_ev, required_reads_ev


def invoke_screening_model(
    producer, mode, wfns, V_q, *, quad, e_ref, sym, centroid_indices, config, meta,
    mesh_xy, run_dir, label, head_resolver, head_channel, wfn, mpa_plan,
    iteration_head_response, occupation_state, material_class,
    wfn_fingerprint_binding=None, charge_zeta_identity=None, tensors_filename=None,
    print_fn=print, **extra,
):
    """Single screening-model invocation seam shared by one-shot and SC maps."""
    kw = dict(
        quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
        config=config, meta=meta, mesh_xy=mesh_xy, run_dir=run_dir, label=label,
        head_resolver=head_resolver, head_channel=head_channel, wfn=wfn,
        mpa_plan=mpa_plan, iteration_head_response=iteration_head_response,
        occupation_state=occupation_state, material_class=material_class,
        print_fn=print_fn,
    )
    if wfn_fingerprint_binding is not None:
        kw["wfn_fingerprint_binding"] = wfn_fingerprint_binding
    if charge_zeta_identity is not None:
        kw["charge_zeta_identity"] = charge_zeta_identity
    if tensors_filename is not None:
        kw["tensors_filename"] = tensors_filename
    kw.update(extra)
    return producer(mode, wfns, V_q, **kw)


def finalize_screening_head(
    head_response, W_by_role, *, config, wfn, meta, mesh_xy, requests, mode,
    on_reuse_msg: str | None = None,
):
    """Finalize or unpack head samples after screening (shared by one-shot and SC)."""
    del on_reuse_msg
    if mode.is_pole_route:
        final_head = W_by_role.get("iteration_head")
        if final_head is None:
            raise RuntimeError("tangential screening returned no finalized head samples")
        return final_head
    from .qsgw_head import finalize_iteration_head_samples
    from common import collectives as _coll

    folded_head_terms = (
        W_by_role.get("_folded_head_terms") if isinstance(W_by_role, dict) else None
    )
    if (requests
            and isinstance(folded_head_terms, dict)
            and all(
                req.role in folded_head_terms and folded_head_terms[req.role] is not None
                for req in requests
            )):
        final_head = finalize_iteration_head_samples(
            head_response, wfn=wfn, meta=meta, config=config, mesh=mesh_xy,
            requests=requests, W_by_role=None, folded_head_terms=folded_head_terms)
        log.debug("    head: consumed eagerly-folded q-linear wings from screening W_body(Gamma) "
                  "before the mini-BZ average (0 B Gamma host retention)")
        return final_head

    temp_arrays = []
    head_body = None
    if requests:
        gamma_rows = (
            W_by_role.get("_gamma_rows") if isinstance(W_by_role, dict) else None
        )
        needs_stage = bool(gamma_rows) or any(
            _coll.is_host_spill(getattr(W_by_role.get(req.role), "values", W_by_role.get(req.role)))
            for req in requests
            if isinstance(W_by_role, dict) and req.role in W_by_role
        )
        if needs_stage:
            head_body = {}
            for req in requests:
                if gamma_rows and req.role in gamma_rows and gamma_rows[req.role] is not None:
                    g_row = gamma_rows[req.role]
                    if _coll.is_host_spill(g_row):
                        arr_1q = _coll.slice_host_spill(g_row, 0, 1)
                        temp_arrays.append(arr_1q)
                        head_body[req.role] = arr_1q
                    else:
                        head_body[req.role] = g_row
                elif isinstance(W_by_role, dict) and req.role in W_by_role:
                    w_val = W_by_role[req.role]
                    inner = getattr(w_val, "values", w_val)
                    if _coll.is_host_spill(inner):
                        arr_1q = _coll.slice_host_spill(inner, 0, 1)
                        temp_arrays.append(arr_1q)
                        head_body[req.role] = arr_1q
                    else:
                        head_body[req.role] = w_val
        else:
            head_body = W_by_role
    try:
        final_head = finalize_iteration_head_samples(
            head_response, wfn=wfn, meta=meta, config=config, mesh=mesh_xy,
            requests=requests, W_by_role=head_body)
    finally:
        for arr in temp_arrays:
            _coll.release_host_spill(arr)
    if head_body:
        log.debug("    head: folded q-linear wings through screened W_body(Gamma) "
                  "before the mini-BZ average")
    return final_head


def persist_static_w0_artifact(
    mode, W_by_role, V_q, *, tensors_filename, head_resolver, config, meta, mesh_xy,
    sym, centroid_indices, material_class=None, iteration_head=None, head_source=None,
    photon_response=None, head_response=None, head_wings=None, static_solve_inputs=None,
    host_staging_plan=None,
    stamp_route: bool = False,
    print_fn=print,
) -> bool:
    """Persist static W(0) + head on the canonical q set (shared by one-shot and SC)."""
    from .gw_output import persist_w0_and_head
    from .screening import restart_static_w

    rs_kw = dict(
        config=config, meta=meta, mesh_xy=mesh_xy, material_class=material_class,
        head_source=(head_resolver if head_source is None else head_source),
        tensors_filename=tensors_filename,
        print_fn=print_fn,
    )
    if host_staging_plan is not None:
        rs_kw["host_staging_plan"] = host_staging_plan
    if static_solve_inputs is not None:
        rs_kw["static_solve_inputs"] = static_solve_inputs
    W_static = restart_static_w(mode, W_by_role, V_q, **rs_kw)
    if W_static is None:
        return False
    if head_wings is None and head_response is not None:
        from .qsgw_head import static_head_wings_host
        head_wings = static_head_wings_host(head_response, mesh_xy)
    pw_kw = dict(
        tensors_filename=tensors_filename, head_resolver=head_resolver,
        config=config, meta=meta, mesh_xy=mesh_xy, sym=sym,
        centroid_indices=centroid_indices, static_head_only=mode.is_pole_route,
        print_fn=print_fn,
    )
    if iteration_head is not None:
        pw_kw["iteration_head"] = iteration_head
    if photon_response is not None:
        pw_kw["photon_response"] = photon_response
    if head_wings is not None:
        pw_kw["head_wings"] = head_wings
    if isinstance(W_by_role, dict) and bool(W_by_role.get("_w0_flushed_to_disk", False)):
        pw_kw["w0_already_written"] = True
        if "_w0_direct_elapsed_s" in W_by_role:
            pw_kw["direct_w0_elapsed_s"] = float(W_by_role["_w0_direct_elapsed_s"])
    if stamp_route:
        pw_kw["stamp_route"] = True
    with timing.section("gw_jax.persist_w0"):
        return bool(persist_w0_and_head(W_static, **pw_kw))


def write_qp_rotations_artifact(
    path, *, U_mnk, E_qp_ry, band_start, band_stop, sym, wfn, kgrid, k_storage,
    print_fn=print, mesh=None, **extra,
) -> None:
    """Shared ``write_qp_rotations_h5`` invocation for one-shot and SC."""
    from ffi import _services as _svc
    from file_io.qp_wfn import write_qp_rotations_h5
    _svc.ensure_on_path()
    import symmetry_maps as _sm
    write_qp_rotations_h5(
        path,
        U_mnk=U_mnk,
        E_qp_nk=np.asarray(E_qp_ry) * 0.5,             # Ry -> Hartree
        band_start=band_start, band_stop=band_stop,
        kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
        nkx=int(kgrid[0]), nky=int(kgrid[1]), nkz=int(kgrid[2]),
        kpoints_reduced=np.asarray(wfn.kpoints, dtype=np.float64),
        kirr_to_kfull=np.asarray(wfn.symmetry().kirr_fullids, dtype=np.int32),
        k_storage=str(k_storage),
        star_tables=_sm.star_tables_of(wfn.symmetry()),
        source_wfn=wfn,
        print_fn=print_fn,
        mesh=mesh,
        **extra,
    )


def _sc_head_frequency_plan(
        config, quad, *, material_class, mesh_xy=None,
        tangential_recipe=None, include_static_g0: bool = True):
    """Single frequency plan for one-shot/SC body W and every head provenance arm."""
    del quad, mesh_xy
    from .screening import screening_requests_for

    requests = screening_requests_for(config.compute_mode, config)
    if config.compute_mode.is_pole_route:
        if tangential_recipe is None:
            raise ValueError("GATE tangential_sc_plan: current-map recipe is missing")
        if getattr(config, "head", None) is not None and config.head.correction is not HeadCorrection.OFF:
            from .tangential_head import tangential_head_plan
            from .qsgw_head import head_quadrature_omegas
            plan = tangential_head_plan(config, tangential_recipe,
                                        material_class=material_class)
            points = list(map(complex, plan)) + list(head_quadrature_omegas(config))
            if include_static_g0 and bool(config.do_G0) and 0j not in points:
                points.append(0j)
            return requests, plan, points
        ids = np.asarray(tangential_recipe['distinct_id'])
        held = np.asarray(tangential_recipe['held'])
        z = np.asarray(tangential_recipe['z_ry'])
        _, first = np.unique(ids[~held], return_index=True)
        head_omegas = [complex(value) for value in z[~held][np.sort(first)]]
        if include_static_g0 and bool(config.do_G0) and 0j not in head_omegas:
            head_omegas.append(0j)
        return requests, None, head_omegas
    head_omegas = ([complex(req.omega_ry) for req in requests]
                   if requests else ([0.0 + 0.0j] if include_static_g0 else []))
    return requests, None, head_omegas


from .efermi import sigma_frame_mu_ev  # noqa: E402  (shared with the one-shot)


class SCSupport(NamedTuple):
    """One map's sampled Sigma(omega) support (``_sc_sampled_support``)."""
    sampled: np.ndarray        # the grid this map started from, eV
    grown: np.ndarray          # the grid this map samples, eV
    energy: np.ndarray         # E_in - mu per identity, eV
    requested: np.ndarray      # the requested set R (gw.qp_support)
    event: str                 # one-shot | plan | hold | extend
    envelope: tuple | None     # R's envelope since the last plan, eV
    no_qp: np.ndarray          # requested identities dropped for Z outside (0, 1]
    semicore: np.ndarray | None = None   # semicore identities (read on the patch)
    patch: tuple | None = None           # the held automatic patches ((lo, hi, eta), ...), eV
    patch_event: str = ""                # plan | hold | extend
    joined: np.ndarray | None = None     # coarse-window samples + the near grid: what Sigma samples
    windows: tuple = ()                  # this map's coarse windows (lo, hi, eta, user), eV


def _sc_coarse_identities(inputs, shape):
    """Coarse (semicore) identities on the loop k-set, a ``shape`` bool mask.

    Every state whose DFT energy lies below the coarse floor
    (``band_partition.semicore_floor``: the minimum energy of the lowest
    requested valence band, or a >= 4 eV gap under number_bands_protected;
    kept on ``meta.coarse_class``).
    Fixed for the run.  The MPA/tangential Sigma reads the patch on every
    route, scalar or sector (``qp_support.semicore_patch_route``).
    """
    from .qp_support import coarse_identities
    cut = getattr(getattr(inputs, "meta", None), "coarse_class", None)
    if cut is None or not cut.n_coarse:
        return np.zeros(shape, dtype=bool)
    ks = _kstar(inputs)
    e_ry = (inputs.e_dft_active_kn_ry if ks.is_identity
            else ks.select(inputs.e_dft_active_kn_ry))
    return np.broadcast_to(
        coarse_identities(cut, e_ry, inputs.config.compute_mode), shape)


def _sc_sampled_support(inputs, partition, energies_loop, mu_ev, active_n=None,
                        z_in_kn=None):
    """This map's sampled Sigma(omega) support (``gw.qp_support``), an
    :class:`SCSupport`, or None for a static Sigma (no grid, no fallback).
    Pure; the caller logs it and writes the session.

    * ``plan`` (map 0) and ``one-shot``: the deck request joined with every
      requested state's E_in +/- 2 eV, so SC map 0 is the one-shot;
    * ``hold`` (every later map): unchanged while every requested read support
      [E - dE, E + dE] (``qp_support.read_halfwidth_ev``) lies inside;
    * ``extend``: otherwise only the crossed edge grows, to E +/- 2 eV (the
      plan's pad around that state).

    ``z_in_kn`` is the previous map's Z per identity: a requested state with
    Z outside (0, 1] has no quasiparticle and cannot move the support.
    """
    if not inputs.config.compute_mode.is_dynamic:
        return None
    from .qp_support import (hold_support_ev, plan_support_ev, quasiparticle_mask,
                             requested_states)

    sigma = inputs.config.sigma
    session = inputs.fixed_quadrature_session
    requested = np.asarray(inputs.config.omega_grid_ev, dtype=np.float64)
    plan = None if session is None else session.get("window_plan")
    sampled_grid = (requested if plan is None else
                    np.asarray(session["omega_grid_ev"], dtype=np.float64))
    support_partition = _partition_on_loop(partition, inputs)
    required_kn = np.broadcast_to(np.asarray(
        support_partition.protected_mask | support_partition.in_range_mask,
        dtype=bool), energies_loop.shape)
    energy_relative_ev = energies_loop - mu_ev
    # THE COARSE (SEMICORE) CLASS reads its own patch (gw.qp_support); every
    # other QP-matrix identity is protected at the deck eta, on the near grid.
    semicore = _sc_coarse_identities(inputs, energies_loop.shape)
    # Owner 2026-09-24: the requested states are the protected identities the
    # W model treats as active (``active_n``: tangential_recipe.active_band_mask
    # on the fixed DFT ladder), never frozen core; owner 2026-09-27: only
    # quasiparticles move the support.
    everyone = requested_states(sigma, inputs.config.sc.frozen_core_bands,
                                energy_relative_ev, required_kn, active_n)
    # Coarse leaves R; every other identity keeps main's W-active rule.
    everyone = everyone & ~semicore
    quasiparticle = (None if z_in_kn is None else
                     quasiparticle_mask(np.broadcast_to(z_in_kn, energies_loop.shape)))
    if quasiparticle is not None and session is not None:
        # The quasiparticle classification is taken once, at the first map that
        # has a Z, and held for the loop like the partition.  A window-top state
        # whose Z sits at 1 otherwise enters and leaves R map to map; its reads
        # (E_in +/- 5 eV) then move every W line site placed over R by up to
        # 0.2 eV, each move re-plans the line, and the re-plan kicks that same
        # state: Fe 4^3 ncond = 8 ran a period-4 cycle at 0.19 eV and never
        # converged; with the class held it converges in 14 maps
        # (runs/Fe/04_*/160_sc_rootcause_20261111 r1, r9, r15).
        held_qp = session.get("quasiparticle_requested")
        if held_qp is None or np.shape(held_qp) != quasiparticle.shape:
            session["quasiparticle_requested"] = np.array(quasiparticle, dtype=bool)
        else:
            quasiparticle = np.asarray(held_qp, dtype=bool)
    states = everyone if quasiparticle is None else everyone & quasiparticle
    no_qp = everyone & ~states
    if plan is None:
        event = "one-shot" if session is None else "plan"
        grid, envelope = plan_support_ev(sigma, requested, energy_relative_ev, states)
    else:
        grid, envelope, event = hold_support_ev(
            sigma, requested, sampled_grid, session.get("support_envelope_ev"),
            energy_relative_ev, states)
    from .qp_support import coarse_windows_plan
    held = (None if plan is None or session is None
            else session.get("semicore_patches_ev"))
    patch, patch_event, windows = coarse_windows_plan(
        sigma, energy_relative_ev, semicore, float(grid[0]), held)
    from .qp_support import joined_grid_ev
    return SCSupport(sampled_grid, grid, energy_relative_ev, states, event,
                     envelope, no_qp, semicore, patch, patch_event,
                     joined_grid_ev(grid, windows), windows)


def _record_sc_window_plan(inputs, iteration, support):
    """One log record per map for the SC window plan (``_sc_sampled_support``).

    ``plan``/``one-shot``: one line per requested state outside the requested
    grid.  ``hold``: the tightest read support.  ``extend``: one line per state
    whose read support crossed an edge, with the new edge and the run's
    extension count (``support_extensions`` of the session).  Every map: one
    line per requested state without a quasiparticle that lies off the grid.
    """
    from .qp_support import SUPPORT_PAD_EV, read_halfwidth_ev

    sampled_grid, grown_grid, e, req, event = support[:5]
    e = np.asarray(e, dtype=np.float64)
    req = np.asarray(req, dtype=bool)
    b0 = int(inputs.band_slices.b0)

    def state(k, n):
        return f"band={b0 + int(n) + 1}, k={int(k)}, E-mu={float(e[k, n]):+.6f} eV"

    grids = (f"[{sampled_grid[0]:+.6f}, {sampled_grid[-1]:+.6f}] -> "
             f"[{grown_grid[0]:+.6f}, {grown_grid[-1]:+.6f}] eV")
    off_grid = np.asarray(support.no_qp, dtype=bool) & (
        (e < grown_grid[0]) | (e > grown_grid[-1]))
    for k, n in zip(*np.nonzero(off_grid)):
        _record_sc(inputs, f"SC window no-quasiparticle (map {iteration}): {state(k, n)}; "
                   "Z outside (0, 1] at the previous map, off the grid; it does not "
                   "move the support and reads the out-of-grid rule")
    if event in ("plan", "one-shot"):
        outside = req & ((e < sampled_grid[0]) | (e > sampled_grid[-1]))
        for k, n in zip(*np.nonzero(outside)):
            _record_sc(inputs, f"SC sampled-support growth: {state(k, n)}, "
                       f"pad={SUPPORT_PAD_EV:.6f} eV; sampled {grids}")
        if outside.any():
            _sc_run().change(iteration, "grid",
                             f"Sigma grid grown to [{grown_grid[0]:+.2f}, {grown_grid[-1]:+.2f}] "
                             f"eV for {int(outside.sum())} states")
        return
    if not req.any():
        _record_sc(inputs, f"SC window {event} (map {iteration}): no requested state; grid {grids}")
        return
    masked_lo = np.where(req, e, np.inf)
    masked_hi = np.where(req, e, -np.inf)
    lo_kn = np.unravel_index(int(np.argmin(masked_lo)), e.shape)
    hi_kn = np.unravel_index(int(np.argmax(masked_hi)), e.shape)
    half = read_halfwidth_ev()
    if event == "hold":
        slack_lo = float(e[lo_kn]) - half - float(grown_grid[0])
        slack_hi = float(grown_grid[-1]) - float(e[hi_kn]) - half
        edge, where = ((slack_lo, state(*lo_kn)) if slack_lo <= slack_hi
                       else (slack_hi, state(*hi_kn)))
        _record_sc(inputs, f"SC window hold (map {iteration}): grid "
                   f"[{grown_grid[0]:+.6f}, {grown_grid[-1]:+.6f}] eV held; "
                   f"tightest read support {where}, {edge:.4f} eV inside its edge")
        return
    session = inputs.fixed_quadrature_session or {}
    count = int(session.get("support_extensions", 0))
    crossed = req & ((e - half < sampled_grid[0]) | (e + half > sampled_grid[-1]))
    for k, n in zip(*np.nonzero(crossed)):
        side = "upper" if e[k, n] + half > sampled_grid[-1] else "lower"
        _record_sc(inputs, f"SC window extension (map {iteration}): {state(k, n)}; "
                   f"read support [{e[k, n] - half:+.6f}, {e[k, n] + half:+.6f}] eV "
                   f"crosses the {side} edge; pad {SUPPORT_PAD_EV:.2f} eV; grid {grids}; "
                   f"extension {count} of this run")
    if crossed.any():
        _sc_run().change(iteration, "grid",
                         f"Sigma grid extended to [{grown_grid[0]:+.2f}, {grown_grid[-1]:+.2f}] "
                         f"eV for {int(crossed.sum())} states")


def _record_semicore_z(inputs, iteration, z_kn, semicore_kn):
    """One receipt per map: semicore Z on the patch (exact on-shell dSigma/domega;
    the +-0.5 eV stencil under sigma_omega_grid_debug).

    Owner question 2026-09-28: is the semicore Z pathological as eta_semi
    shrinks?
    """
    z = np.asarray(z_kn, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(semicore_kn, bool), z.shape)
    if not mask.any():
        return
    zs = z[mask]
    bad = mask & ~((z > 0.0) & (z <= 1.0))
    bands = sorted(set((np.nonzero(bad)[1] + 1).tolist()))
    label = ("+-0.5 eV stencil" if bool(inputs.config.debug.sigma_omega_grid_debug)
             else "exact dSigma/domega")
    line = (f"    SC semicore Z (map {iteration}, patch, {label}): n={zs.size} "
            f"min={zs.min():+.4f} median={np.median(zs):+.4f} max={zs.max():+.4f}; "
            f"outside (0, 1]: {int(bad.sum())} (k,state)"
            + (f" in bands {bands}" if bands else ""))
    _record_sc(inputs, line)


def _sc_active_identities(inputs, occupation_state=None):
    """Per DFT identity of the QP window: does the W model treat it as
    active (``tangential_recipe.active_band_mask`` on the DFT ladder about
    the metallic fixed-N chemical potential or insulating midgap Fermi level)?"""
    from .tangential_recipe import active_band_mask
    mu_ry = (
        float(occupation_state.mu_ry)
        if (getattr(inputs, "material_class", None) == "metal" and occupation_state is not None)
        else float(inputs.wfn.efermi)
    )
    return active_band_mask(np.asarray(inputs.e_dft_active_kn_ry, dtype=np.float64), mu_ry)


def _release_sc_outputs_screening(outputs, *, v_q=None) -> None:
    """Release previous iteration's ``static_w`` and clear ``restart_q_storage`` before iter k."""
    from common import collectives as _coll
    from .restart_q_storage import take_lr_channels, take_pre_unfold

    if outputs is not None:
        scr = getattr(outputs, "screening", None)
        sw = getattr(scr, "static_w", None) if scr is not None else None
        sw_val = getattr(sw, "values", sw)
        v_val = getattr(v_q, "values", v_q)
        if sw_val is not None and sw_val is not v_val:
            if _coll.is_host_spill(sw_val):
                _coll.release_host_spill(sw_val)
            elif (isinstance(sw_val, jax.Array)
                  and not isinstance(sw_val, jax.core.Tracer)
                  and not sw_val.is_deleted()):
                sw_val.delete()
    take_pre_unfold("W0_qmunu")
    take_lr_channels()


def _release_wfns_faces_if_unaliased(wfns, *protected_wfns) -> None:
    """Release owned face arrays on ``wfns`` (skipping any array aliased to ``protected_wfns``)."""
    if wfns is None:
        return
    protected_ids: set[int] = set()
    for prot in protected_wfns:
        if prot is None:
            continue
        for obj in (prot, getattr(prot, "green_parent", None)):
            if obj is None:
                continue
            for attr in ("psi_nmu", "psi_mun", "green_left", "green_right"):
                arr = getattr(obj, attr, None)
                if arr is not None:
                    protected_ids.add(id(arr))
    for obj in (wfns, getattr(wfns, "green_parent", None)):
        if obj is None:
            continue
        for attr in ("psi_nmu", "psi_mun", "green_left", "green_right"):
            arr = getattr(obj, attr, None)
            if (arr is not None
                    and id(arr) not in protected_ids
                    and isinstance(arr, jax.Array)
                    and not isinstance(arr, jax.core.Tracer)
                    and not arr.is_deleted()):
                arr.delete()


def _release_gamma_rows_from_w(W_by_role) -> None:
    """Release ``_gamma_rows`` spills and drop ``_folded_head_terms`` immediately after head fold."""
    if not isinstance(W_by_role, dict):
        return
    from common import collectives as _coll
    _sc_gamma_rows = W_by_role.pop("_gamma_rows", None)
    if isinstance(_sc_gamma_rows, dict):
        for _g_row in _sc_gamma_rows.values():
            if _coll.is_host_spill(_g_row):
                _coll.release_host_spill(_g_row)
        _sc_gamma_rows.clear()
    W_by_role.pop("_folded_head_terms", None)


def _fit_sum_band_tail(fit_kwargs, fit_mask_kn, sigma0_kn, z_kn=None):
    """Owner ruling 2026-09-24: the sum-band tail law averages only states
    that consume Sigma(E_nk).  A state off the sampled grid this map
    (``sigma0_kn``, the uncovered set of ``qsgw_utils.omega_coverage`` on the
    grid build_qsgw_sigma_xc uses; it reads the edge or omega = 0) is
    excluded, so its energy cannot move the tail: on Fe 4^3 three such states
    set a 14.9 meV tail shift (CLAIMS 2703).

    Each sample is weighted by min(Z, 1/Z) (``z_kn``, the carried weights of
    the previous map), 0 for Z <= 0: a state riding a satellite or pole has
    small weight and cannot drag the tail, and the weight is continuous in
    d Re Sigma/d omega, so the tail law has no jump where a Z crosses 1.  ``z_kn=None`` (map 0) is
    unit weight, bit for bit the plain mean.  The upper bound is read on the
    build grid (``snap_outward``, 1e-4 cells): a flat-Sigma state sits at
    Z = 1 to within its round-off, and an exact ``z <= 1`` let
    round-off drop it and move the tail law (Fe 4^3 SC: n = 76 vs 75).

    No qualifying conduction state: no tail law (E_DFT), said in the log.
    Never a previous map's law: the map reads only its carry
    (tests/test_sc_sigma_retention.py).  Returns ``(fit or None,
    n_excluded, note)``.
    """
    sigma0_kn = np.asarray(sigma0_kn, dtype=bool)
    n_excluded = int(np.count_nonzero(fit_mask_kn & sigma0_kn))
    mask = fit_mask_kn & ~sigma0_kn
    weights = None
    if z_kn is not None:
        # CONTINUOUS weights (STACK/TAIL 2026-09-29): w = min(Z, 1/Z) for Z > 0,
        # 0 otherwise.  With s = d Re Sigma/d omega, Z = 1/(1 - s): w = Z for
        # s <= 0, 1 - s for 0 < s < 1, 0 for s >= 1, continuous in s (the hard
        # cut at Z = 1 dropped a state whose Z crossed 1 by round-off and
        # made the tail law, hence the SC map, discontinuous in H: on Na 8^3
        # the fit set flipped 5 -> 4 -> 1 states between maps).
        z = np.asarray(z_kn, dtype=np.float64)
        positive = np.isfinite(z) & (z > 0.0)
        mask = mask & positive
        zs = np.where(positive, z, 1.0)
        weights = np.where(positive, np.minimum(zs, 1.0 / zs), 1.0)
    fit = fit_scissor(fit_mask_kn=mask, state_weights_kn=weights,
                      conduction_rigid_mean=True, **fit_kwargs)
    if int(fit.n_fit_c) > 0:
        return fit, n_excluded, ""
    return None, n_excluded, (
        "no conduction state consumes Sigma(E); no tail law, tail at E_DFT")


def _state_partition(state: SCState, inputs: SCInputs) -> BandPartition:
    """Current partition, with compatibility for synthetic bare states."""
    return state.partition if state.partition is not None else inputs.partition


def _partition_on_loop(partition, inputs):
    """Select full-BZ identity masks onto the carry's k rows."""
    if np.ndim(partition.protected_mask) == 1:
        return partition
    ks = _kstar(inputs)
    if ks.is_identity:
        return partition
    return BandPartition(
        protected_mask=ks.select(partition.protected_mask),
        in_range_mask=ks.select(partition.in_range_mask))


def _classify_sc_partition(
    E_qp_ry,
    U_qp,
    occupation_state,
    *,
    previous_partition,
    iteration: int,
    inputs: SCInputs,
    current_mu_ry: float | None = None,
) -> tuple[BandPartition, np.ndarray, np.ndarray, float]:
    """Assign DFT identities and resolve the one SC partition policy.

    The external-Hamiltonian seed calls this before the accelerator
    constructs its metric. Map 0 then reuses that current decision; the
    diagonal DFT seed classifies at map 0. Every QP-window identity is
    protected (owner rule 2026-09-22).
    """
    from common.collectives import gather_to_host
    from .sc_state_identity import (
        assign_qp_identity,
        assign_qp_identity_from_overlaps,
        sharded_tracked_overlaps,
    )

    ks = _kstar(inputs)
    e_current_loop = np.asarray(E_qp_ry) * RYD_TO_EV
    nb_identity = e_current_loop.shape[1]
    # The reference is the DFT basis itself (U = I): its overlaps are |U|^2.
    # Keep sharded P(None, 'x', 'y') U_qp on device and gather only bounded
    # float64 overlap chunks (never gather_to_host(U_qp): 256 GB/rank at 4k x 2k).
    mesh_xy = getattr(inputs, "mesh_xy", None)
    if isinstance(U_qp, jax.Array) and mesh_xy is not None and _is_sharded_array(U_qp):
        cols_all = np.arange(nb_identity, dtype=np.int32)
        mask_all = np.ones(nb_identity, dtype=bool)
        nk_loop = int(e_current_loop.shape[0])
        k_chunk = max(1, min(nk_loop, (128 << 20) // max(1, nb_identity * nb_identity * 8)))
        if k_chunk >= nk_loop:
            ov_loop = sharded_tracked_overlaps(
                None, U_qp, cols_all, mesh=mesh_xy, nb=nb_identity)
            indices_loop, _ = assign_qp_identity_from_overlaps(ov_loop, cols_all, mask_all)
        else:
            indices_loop = np.empty((nk_loop, nb_identity), dtype=int)
            for k0 in range(0, nk_loop, k_chunk):
                k1 = min(k0 + k_chunk, nk_loop)
                ov_ch = sharded_tracked_overlaps(
                    None, U_qp, cols_all, mesh=mesh_xy, nb=nb_identity,
                    k_slice=(k0, k1))
                idx_ch, _ = assign_qp_identity_from_overlaps(ov_ch, cols_all, mask_all)
                indices_loop[k0:k1] = idx_ch
    else:
        _guard_replicated_band_gather(U_qp, mesh_xy, where="_classify_sc_partition")
        u_host = np.asarray(gather_to_host(U_qp) if isinstance(U_qp, jax.Array) else U_qp)
        indices_loop, _ = assign_qp_identity(
            None, u_host[:, :nb_identity, :nb_identity], np.ones(nb_identity, dtype=bool))
    energies_loop = np.take_along_axis(e_current_loop, indices_loop, axis=1)
    if occupation_state is not None:
        mu_ry = float(occupation_state.mu_ry)
    elif current_mu_ry is not None:
        mu_ry = float(current_mu_ry)
        if not np.isfinite(mu_ry):
            raise ValueError("SC partition chemical potential must be finite")
    else:
        # Preserve the cold DFT-seed convention.  An external seed passes its
        # current midgap explicitly because the source WFN's DFT midgap need
        # not lie in the seeded spectrum's gap.
        mu_ry = float(inputs.wfn.efermi)
    mu_ev = mu_ry * RYD_TO_EV

    seed_partition_current = (
        int(iteration) == 0
        and getattr(inputs, "initial_state_role", "dft_seed")
        in ("external_qp_seed", "external_qp_geometry_transfer")
        and previous_partition is not None)
    frozen_partition = (
        previous_partition is not None
        and (int(iteration) > 0 or seed_partition_current))
    if frozen_partition:
        partition = _partition_on_loop(previous_partition, inputs)
        origin = ("external seed classification" if seed_partition_current
                  else "map 0")
        _record_sc(
            inputs,
            f"  SC map {int(iteration)} (identity, mu-anchored) partition: "
            f"FROZEN from {origin}; protected at all k="
            f"{_band_ranges(partition.protected_mask, band_offset=int(inputs.band_slices.b0))}, "
            f"in_range={_band_ranges(partition.in_range_mask, band_offset=int(inputs.band_slices.b0))}; "
            "no band enters or leaves the set for the rest of the loop.")
    else:
        # Owner rule 2026-09-22: every band of the QP window keeps its full
        # QSGW Sigma; an energy outside the omega grid evaluates Sigma_mn at
        # omega = 0 (qsgw_utils.build_qsgw_sigma_xc). No band is scissored
        # for leaving the grid, so there is nothing to classify.
        ones = np.ones(energies_loop.shape, dtype=bool)
        partition = BandPartition(protected_mask=jnp.asarray(ones), in_range_mask=jnp.asarray(ones))
        _record_sc(
            inputs,
            f"  SC map {int(iteration)} (identity, mu-anchored) partition: all "
            f"{energies_loop.shape[1]} QP-window identities protected; "
            f"sigma_out_of_grid={inputs.config.sigma.out_of_grid}"
            + (" (the grid grows over every non-frozen identity)."
               if inputs.config.sigma.out_of_grid == "cover" else
               f"; energies outside [{sigma_classification_window_ev(inputs.config.sigma)[0]:+.2f}, "
               f"{sigma_classification_window_ev(inputs.config.sigma)[1]:+.2f}] eV plus the SC pad read "
               + ("the nearest grid edge." if inputs.config.sigma.out_of_grid == "clamp"
                  else "Sigma(omega=0).")))
    if not ks.is_identity:
        partition = BandPartition(
            protected_mask=ks.broadcast(partition.protected_mask),
            in_range_mask=ks.broadcast(partition.in_range_mask))
    return partition, indices_loop, energies_loop, mu_ev


#: One SC map's named stages (label, outermost timing row). The per-map line
#: reports each one's seconds in this map, the rule plan net of the refit
#: nested in it, and the remainder against the map's wall.
_SC_MAP_STAGES = (
    ("W response", "sc.w_response"),
    ("Sigma rule refit", "sigma.rule_refit"),
    ("Sigma rule plan", "sigma.rule_plan"),
    ("Sigma tau sweep", "sigma.tau_sweep"),
    ("Sigma exchange", "sigma.exchange"),
    ("Sigma Hartree", "sigma.hartree"),
)


def _sc_stage_seconds() -> dict:
    """Accumulated inclusive seconds of every ``_SC_MAP_STAGES`` row so far."""
    totals = dict.fromkeys((name for _, name in _SC_MAP_STAGES), 0.0)
    for row in timing.records():
        name = row["name"]
        if name in totals and name not in row["path"][:-1]:
            totals[name] += float(row["inclusive"])
    return totals


def _record_sc_map_stages(inputs, iteration, started, before) -> None:
    """One line per SC map whose stages sum to its wall (``other`` is the rest)."""
    wall = time.perf_counter() - started
    after = _sc_stage_seconds()
    delta = {name: after[name] - before[name] for name in after}
    delta["sigma.rule_plan"] -= delta["sigma.rule_refit"]
    parts = [(label, delta[name]) for label, name in _SC_MAP_STAGES]
    _record_sc(
        inputs, f"    SC map {int(iteration)} stages (s): "
        + " | ".join(f"{label} {seconds:.1f}" for label, seconds in parts)
        + f" | other {wall - sum(seconds for _, seconds in parts):.1f}"
        + f" | wall {wall:.1f}")
    facts = _sc_run().map(int(iteration))
    facts.wall_s = float(wall)
    facts.stage_s = {label: float(seconds) for label, seconds in parts}
    from common.jax_compile_cache import compile_receipt
    compile_receipt(f"SC map {int(iteration)}",
                    emit=lambda line: _record_sc(inputs, f"  [compile-cache] {line}"))


def _begin_sc_map_row(state, inputs) -> None:
    """The main log's ``SC map N`` row, at the map's start: its input and
    what every map rebuilds from it (read from the deck; nothing computed)."""
    call = int(state.iteration)
    role = (getattr(inputs, "initial_state_role", "dft_seed") if call == 0
            else "accepted_input_map")
    rebuilt = ["W", "Sigma"]
    if bool(getattr(inputs.config, "density_self_consistent", False)):
        rebuilt.append("V_H")
    if str(getattr(getattr(inputs.config, "sc", None), "head_update", "off")) != "off":
        rebuilt.append("the q->0 head")
    facts = _sc_run().map(call)
    facts.input = sc_report.input_label(role)
    facts.rebuilt = tuple(rebuilt)
    sc_report.emit_row(f"SC map {call}", sc_report.map_begin_value(facts))


def gw_iteration_map(state: SCState, inputs: SCInputs) -> SCState:
    _map_started, _map_stages_before = time.perf_counter(), _sc_stage_seconds()
    _begin_sc_map_row(state, inputs)
    map0_dft_table = None
    """One self-consistent QSGW step in the DFT basis.

    Pure function — no side effects on ``inputs.wfns_dft``.  The current
    eigensystem, occupations and chemical potential are recomputed on every
    call.  The carried state is ``H_qp_dft`` plus the map-0 band partition:
    its protected identities and in-range mask remain frozen after
    initialization while their current energies and sorted columns continue
    to move.

    Screening is mode-orthogonal: each iteration asks
    :func:`gw.screening.compute_screening_model` for the configured Σ
    scheme's screening representation and hands the resulting
    ``{role → W_q}`` dict to
    :func:`gw.sigma_dispatch.compute_sigma_xc`.  No ``compute_chi0``
    call lives here directly — adding a new Σ scheme that wants extra
    W frequencies is purely a screening + compute_sigma_xc change.
    """
    # The previous map's device-resident tangential model has had its last
    # reader; release it before the rotation and the Hartree rebuild, which
    # no capacity planner prices it against.
    from .tangential_screening import release_resident_model
    release_resident_model()
    n_occ = int(inputs.meta.nelec)
    E_qp_ry = U_qp = None
    if state.iteration == 0:
        # Bitwise-exact bypass for diag(E_DFT): avoids LAPACK ~1 ulp roundtrip,
        # arbitrary degenerate-subspace gauge, and band reordering so SC iter 1
        # matches one-shot G0W0 bit-exactly.
        is_exact_diag, E_np = _exact_real_diag_check(state.H_qp_dft)
        nb = int(state.H_qp_dft.shape[1])
        if is_exact_diag:
            e_dft_full = np.asarray(inputs.e_dft_active_kn_ry, dtype=np.float64)
            ks0 = _kstar(inputs)
            if np.array_equal(E_np, e_dft_full if ks0.is_identity
                              else np.asarray(ks0.select(e_dft_full))):
                map0_dft_table = e_dft_full
            vbm = E_np[:, :n_occ].max()
            cbm = E_np[:, n_occ:].min() if n_occ < nb else vbm
            efermi_ry = 0.5 * (vbm + cbm)
            rep2 = NamedSharding(inputs.mesh_xy, P(None, None))
            # Place U at band_rotation_spec (process-local, zero replica assert_equal).
            E_qp_ry = device_put_process_local(E_np, rep2)
            from runtime.padding import pad_square, padded_axis
            rotation_spec = _band_rotation_spec()
            rotation_axis = padded_axis(
                nb, inputs.mesh_xy, name="SC initial band rotation",
                specs=((rotation_spec, 1), (rotation_spec, 2)))
            U_qp = device_put_process_local(
                pad_square(np.broadcast_to(
                    np.eye(nb, dtype=np.complex128), tuple(state.H_qp_dft.shape)),
                    rotation_axis, pad_diagonal=1.0),
                NamedSharding(inputs.mesh_xy, rotation_spec))
            # Match distributed_eigh_bands' logical return seam while
            # preserving an exact identity in degenerate DFT subspaces.
            U_qp = U_qp[:, :nb, :nb]
    if E_qp_ry is None:
        if state.input_eigensystem is not None:
            E_qp_ry, U_qp = state.input_eigensystem
        else:
            nb_carry = int(state.H_qp_dft.shape[1])
            eigh_kind = _resolve_sc_eigh(
                nb_carry, inputs.mesh_xy, inputs.config,
                print_fn=inputs.print_fn, nk=int(state.H_qp_dft.shape[0]))
            # ``<= 1``, NOT ``== 0``.  Iteration 0 reaches this block only when
            # the carry is not exactly diagonal, which the canonical
            # ``make_initial_state_from_dft`` never produces — so an
            # ``== 0`` guard printed nothing on any real run (job 7890020,
            # every arm).  Iteration 1 is the first that actually runs an
            # eigh; both are allowed so a non-canonical initial carry still
            # reports.
            if state.iteration <= 1:
                log.debug(
                    f"    SC eigh: {eigh_kind} (nb={nb_carry}, one (nb, nb) tile "
                    f"= {nb_carry * nb_carry * 16 / 2**20:.2f} MiB, auto route)")
            E_qp_ry, U_qp = _sc_eigh_bands(
                state.H_qp_dft, kind=eigh_kind, mesh_xy=inputs.mesh_xy,
                config=inputs.config)

        if inputs.material_class == "metal":
            # The full current ladder below owns the fixed-N FD solve.  A
            # preliminary zero-temperature solve can refuse an admissible
            # partially filled multiplet before that solver is reached.
            efermi_ry = None
        elif bool(getattr(inputs.config, "density_self_consistent", False)):
            from gw.efermi import fermi_level_step

            from .scissor import k_star_weights
            # THE SECOND REDUCTION OVER k IN THIS LOOP, and it needs the
            # same star weights the scissor does: the electron count is
            # Σ_k w_k Σ_n f_nk, so on the IBZ each star must carry its
            # multiplicity.  ``1/nk`` here would count the 6 doubled stars
            # of mos2_4x4 once each and put E_F in the wrong place.
            # ``fermi_level_step`` wants weights summing to 1 over its own
            # k-set (efermi.py:50-53), hence the divide by nk_full.
            w_k = k_star_weights(_kstar(inputs))
            efermi_ry = fermi_level_step(
                E_qp_ry, w_k / float(w_k.sum()), float(n_occ))
        else:
            efermi_ry = _midgap_efermi(E_qp_ry, n_occ)

    # Rotate the active subspace of the DFT bundle to this iteration's QP
    # basis.  Bands outside ``slices.sigma`` always keep their DFT ψ.  From
    # iteration 2 onward, logical conduction-sum bands above b3 receive the
    # current active-space conduction scissor in ENERGY only; iteration 1
    # keeps the historical DFT ladder exactly, preserving the one-shot gate.
    # THE ONE PLACE THE TWO k-SETS MEET.  H, E and U live on the IBZ; the
    # bundle, W and Σ live on the full BZ because Σ is an FFT over the
    # k-grid and needs the whole grid.  ``broadcast`` is an index gather
    # plus a conjugation on time-reversed members -- a band index is
    # symmetry-inert, so no umklapp phase or centroid permutation enters
    # (see symmetry_maps.maps, above star_select).
    # The broadcast is a device gather and keeps the operand's sharding
    # (``symmetry_maps``, ``_row_out_sharding``), so U_full arrives
    # at ``band_rotation_spec`` — what ``rotate_bands`` and
    # ``rotate_wavefunctions`` want. Identity assignment below reads only
    # the loop-k rotation; this full-BZ operand stays band-sharded.
    ks = _kstar(inputs)
    U_full = U_qp if ks.is_identity else ks.broadcast(U_qp)
    E_full = E_qp_ry if ks.is_identity else ks.broadcast(E_qp_ry)
    if map0_dft_table is not None and not ks.is_identity:
        # The DFT table, not the star broadcast of it, whose time-reversed
        # rows differ from their own DFT values by up to 2e-14 Ry
        # (gnppm_debug; owner 2026-09-24).  A seeded map 0 keeps its seed.
        E_full = device_put_process_local(
            map0_dft_table.astype(E_full.dtype), E_full.sharding)

    # ENTRY-SOLVED metallic occupations: one MP1 state per map CALL, from
    # the spectrum of the H actually being mapped.  This makes the
    # iteration a genuine self-map F(H) = Sigma[H, occ(H)] — the contract
    # the SC driver's header states ("gw_iteration_map reads
    # state.iteration and state.H_qp_dft and nothing else") and the one
    # rCROP's trial/accept trajectory requires: every F(H) evaluation,
    # trial or accepted, gets occupations consistent with ITS H by
    # construction.  The previous flow solved this same quantity at
    # END-of-iteration and carried it into the NEXT call — a
    # one-generation lag (audit A5) that was exact only on the
    # mixing=1 linear trajectory, which is why rCROP was refused on
    # metallic decks.  At a fixed point H* = F(H*) the two rules
    # coincide, so the converged answer is unchanged.  Insulating decks
    # (occ_broadening = 0) return (None, None): bit-identical path.
    #
    # Solve before classifying the active bands for the tail fit.  The
    # energy-only conduction tail has fixed zero occupation (owner ruling
    # 2026-09-20), so its later scissor cannot change the electron count or
    # mu.  The scissored ladder must still satisfy the empty-tail assumption
    # before any physical consumer runs; no protected identity is promoted.
    # Replicated, like the bundle's own enk (``rotate_wavefunctions``
    # constrains it to ``P(None, None)`` right after the same update), so
    # the host-side MP1 solve cannot meet an array that spans
    # non-addressable devices.
    enk_entry = jax.lax.with_sharding_constraint(
        jnp.asarray(inputs.wfns_dft.enk).at[
            :, inputs.band_slices.sigma].set(
                jnp.asarray(E_full, dtype=inputs.wfns_dft.enk.dtype)),
        NamedSharding(inputs.mesh_xy, P(None, None)))
    entry_occ_state, entry_surface_weight_kn = _solve_head_occupations(
        inputs, enk_entry)
    if inputs.material_class == "metal" and entry_occ_state is not None:
        efermi_ry = float(entry_occ_state.mu_ry)

    # ------------------------------------------------------------------
    # RE-ANCHOR THE WINDOW ON THIS ITERATION'S FERMI LEVEL.
    #
    # The Sigma grid is built as mu +- the deck's half-width and the MPA
    # branches measure every state energy from the SAME mu
    # (``mpa.sigma._branches``: energy = enk - occupation_state.mu_ry, with
    # a hard refusal if the two disagree).  The band partition -- which
    # bands are trusted on that grid and which are handed to the scissor --
    # therefore has to be rebuilt against the same pair, or it answers a
    # question about a grid the run no longer has.
    #
    # It used to be built ONCE, before the loop, from the DFT spectrum and
    # the DFT mu.  Measured on the signed +-5 eV sodium deck, mu moves
    # +1.352 eV in ONE map (E_F(DFT) = +1.646762 -> E_F(F(H)) = +2.998851),
    # which left 2 of 24 bands in range, put 10 protected bands OUTSIDE the
    # grid, and gave the scissor fit zero qualifying samples so it returned
    # the identity and those bands took no correction at all.
    #
    # On the first map the spectrum IS the DFT spectrum and mu IS the DFT
    # mu. Later maps follow reference identities through sorted crossings.
    # ------------------------------------------------------------------
    # ONE CLASSIFICATION, THEN FROZEN (owner ruling 2026-09-19): the
    # identity set is decided on map 0 and every later map carries it
    # unchanged.  ``partition`` from SCState is the map-0 decision.
    (partition, indices_loop, energies_loop,
     _mu_ev) = _classify_sc_partition(
        E_qp_ry, U_qp, entry_occ_state,
        previous_partition=state.partition, iteration=int(state.iteration),
        inputs=inputs)

    mpa_mode = inputs.config.compute_mode.is_pole_route
    # THE THREE-WAY SCISSOR CLASSIFICATION, once per map call.  Valence is
    # everything below the lowest Fermi-crossing band, conduction everything
    # above the highest, and the crossing bands enter NEITHER fit (owner
    # ruling 2026-08-16; the damage the old occupied-index mask did on
    # sodium is quantified in gw/scissor.py's header and claim 0212).
    # ``None`` on an insulating deck: the caller keeps the index mask, which
    # IS this rule when nothing crosses.
    scissor_classes = None
    if entry_occ_state is not None:
        scissor_classes = classify_scissor_bands(entry_occ_state.f_kn)
        if str(entry_occ_state.smearing_family) == "fixed":
            _assert_index_mask_matches_classes(inputs, scissor_classes)
        scissor_classes = replace(scissor_classes, current_indices_kn=indices_loop)
        log.info(
            f"    SC scissor classes: {scissor_classes.summary()}")

    # THE OFF-GRID SET OF THIS MAP, decided once: the grid the Sigma build
    # below uses and qsgw_utils.omega_coverage, the classification
    # build_qsgw_sigma_xc reads (sigma_eval_omega).  The tail law excludes it.
    from .qsgw_utils import omega_coverage
    # SC_SEMICORE = DFT (owner 2026-09-29).  The coarse class is a set of DFT
    # labels (fixed at map 0); the QP column assign_qp_identity maps to a
    # label reads Sigma at that label's E_DFT, so its end of every H_ps is
    # Sigma_ps(E_DFT_s) and its held coarse windows never follow it.
    semicore_pin, energies_read_loop, E_read_full = None, energies_loop, E_full
    if inputs.config.sc.semicore == "dft":
        semicore_pin = np.array(_sc_coarse_identities(inputs, energies_loop.shape))
    if semicore_pin is not None and not semicore_pin.any():
        # no coarse class (PPM/static Sigma, an nval or number_bands_protected
        # that covers every occupied band): nothing to pin, on every route
        if int(state.iteration) == 0:
            _record_sc(inputs, "    SC semicore = dft: no coarse (semicore) class in this "
                               "run; nothing to pin")
        semicore_pin = None
    if semicore_pin is not None:
        e_dft_loop_ry = np.asarray(
            inputs.e_dft_active_kn_ry if ks.is_identity
            else ks.select(inputs.e_dft_active_kn_ry), dtype=np.float64)
        energies_read_loop = np.where(
            semicore_pin, e_dft_loop_ry * RYD_TO_EV, energies_loop)
        read_ry = np.array(E_qp_ry, dtype=np.float64)
        rows, labels = np.nonzero(semicore_pin)
        read_ry[rows, indices_loop[rows, labels]] = e_dft_loop_ry[rows, labels]
        E_read = device_put_process_local(
            read_ry.astype(E_qp_ry.dtype), E_qp_ry.sharding)
        E_read_full = E_read if ks.is_identity else ks.broadcast(E_read)
    frame_mu_ev = sigma_frame_mu_ev(
        inputs.config, inputs.wfn, E_full, efermi_ry,
        entry_occ_state if inputs.material_class == "metal" else None)
    sc_support = (None if not inputs.config.compute_mode.is_dynamic else
                  _sc_sampled_support(
                      inputs, partition, energies_read_loop, frame_mu_ev,
                      _sc_active_identities(
                          inputs,
                          occupation_state=(entry_occ_state if inputs.material_class == "metal" else None),
                      ),
                      state.tail_z_kn))
    sigma0_kn = (np.zeros(energies_loop.shape, dtype=bool) if sc_support is None
                 else ~omega_coverage(sc_support.joined, sc_support.energy)[0])

    # ENERGY-ONLY SCISSOR FOR THE SUM-BAND TAIL.  No new iteration state:
    # the fit is derived from the current carry's eigenspectrum and the
    # immutable active DFT ladder.  The logical stop is b4_user, not padded
    # b4; apply_conduction_scissor_to_tail copies padding bit-for-bit.  The
    # optional ladder is consumed by rotate_wavefunctions, which remains the
    # single owner of occupation rebuilding after an energy change.
    enk_base = None
    tail_fit = None
    tail_start = int(inputs.band_slices.sigma.stop)
    logical_stop = (
        int(inputs.meta.b_id_4_user) - int(inputs.band_slices.b0))
    if logical_stop > tail_start:
        from .scissor import k_star_weights

        e_dft_fit = inputs.e_dft_active_kn_ry
        valence_fit = inputs.valence_mask_active_kn
        if not ks.is_identity:
            e_dft_fit = ks.select(e_dft_fit)
            valence_fit = ks.select(valence_fit)
        e_dft_fit_ev = np.asarray(e_dft_fit, dtype=np.float64) * RYD_TO_EV
        fit_partition = _partition_on_loop(partition, inputs)
        fit_mask_kn = np.broadcast_to(np.asarray(
            fit_partition.protected_mask | fit_partition.in_range_mask,
            dtype=bool), e_dft_fit_ev.shape)
        # THE THREE-WAY CLASSIFICATION matters here: the tail law that gets
        # applied is the CONDUCTION one, and under the old index mask a
        # Fermi-crossing band above the occupied cut (sodium's band 10 of
        # nval = 10) was a conduction sample.
        valence_kn = np.asarray(valence_fit, dtype=bool)
        if scissor_classes is not None:
            valence_kn, crossing_kn = scissor_classes.masks(e_dft_fit_ev.shape)
            fit_mask_kn = fit_mask_kn & ~crossing_kn
        # The SUM-BAND tail (bands beyond the Sigma window) keeps its
        # per-map refit: freezing it moved the Si b80/c504 QSGW gap by 22 meV
        # at map 6 (si_p4_replay4 vs attempt 3), a closure change on
        # semiconductors that nothing here justifies.  It is not part of the
        # rotated QP subspace; its update is one rigid scissor, the mean
        # correction of every trusted conduction state in the window (owner
        # 2026-09-23; the lowest-multiplet law put CrI3's tail on one
        # localized Cr-d band, +7.0 eV against the window mean +3.5 eV).
        tail_fit, n_sigma0_excluded, tail_note = _fit_sum_band_tail(dict(
            E_dft_kn_ev=e_dft_fit_ev,
            E_qp_kn_ev=energies_loop,
            valence_mask_kn=valence_kn,
            k_weights=k_star_weights(ks),
        ), fit_mask_kn, sigma0_kn, state.tail_z_kn)
        if tail_note:
            _record_sc(inputs, f"    SC sum-band tail: {tail_note}")
    if tail_fit is not None:
        enk_base_ev = apply_conduction_scissor_to_tail(
            np.asarray(inputs.wfns_dft.enk, dtype=np.float64) * RYD_TO_EV,
            tail_fit,
            tail_start=tail_start,
            logical_stop=logical_stop,
        )
        enk_base = device_put_process_local(
            enk_base_ev / RYD_TO_EV,
            NamedSharding(inputs.mesh_xy, P(None, None)))
        # _record_sc, not print_fn: the production log drops print_fn, and
        # this law feeds chi0/W and the Sigma band sum every map.
        _record_sc(
            inputs,
            f"    SC sum-band tail: scissored [{tail_start}, "
            f"{logical_stop}) with conduction "
            f"alpha={tail_fit.alpha_c:+.4f}, "
            f"beta={tail_fit.beta_c_ev:+.4f} eV "
            f"(n={tail_fit.n_fit_c}, w={tail_fit.w_fit_c:.0f}, "
            f"conduction mean; "
            f"{n_sigma0_excluded} off-grid state(s) excluded; "
            + ("unit weights" if state.tail_z_kn is None else "Z-weighted") + ")")

    # Same-run metal threading: the ENTRY-solved state feeds chi, the head
    # and Sigma — one mu per map call, from this call's spectrum.
    metal_occ_state = (entry_occ_state
                       if inputs.material_class == "metal" else None)

    # ONE OCCUPATION OWNER PER MAP CALL.  On a metal both rotated bundles (and
    # their parent carriers) carry the entry-solved state as ``occ``, so no
    # consumer of either bundle can read a step occupation by band index or
    # at a midgap reference.  A step through a degenerate multiplet at E_F
    # splits it in Sigma and breaks inversion times time reversal of the
    # next map (SCMETAL 2026-09-17).  Insulators keep the midgap step.
    bundle_efermi = None if metal_occ_state is not None else float(efermi_ry)
    bundle_occupations = (None if metal_occ_state is None
                          else metal_occ_state.f_kn)
    _assert_empty_scissor_tail(
        enk_entry if enk_base is None else enk_base_ev / RYD_TO_EV,
        metal_occ_state, tail_start, logical_stop)
    wfns_qp = rotate_wavefunctions(
        inputs.wfns_dft, U_full,
        enk_active_new=E_full, enk_base=enk_base,
        efermi=bundle_efermi,
        mesh_xy=inputs.mesh_xy,
        active_slice=inputs.band_slices.sigma,
        occupations=bundle_occupations,
    )

    wfns_transverse_qp = None
    if inputs.wfns_transverse is not None:
        wfns_transverse_qp = rotate_wavefunctions(
            inputs.wfns_transverse, U_full,
            enk_active_new=E_full, enk_base=enk_base, efermi=bundle_efermi,
            mesh_xy=inputs.mesh_xy, active_slice=inputs.band_slices.sigma,
            occupations=bundle_occupations)

    # (``entry_occ_state`` was solved above, before the tail scissor that
    # feeds ``enk_base`` — see the block after ``E_full``.)

    # LIVE DENSITY SELF-CONSISTENCY (scalar opt-in, bispinor required).
    # V_H[rho_i] from THIS iteration's orbitals, alongside Sigma_i and from
    # the same U_qp, both feeding
    # H_{i+1}.  Off by default for scalar QSGW, so the one-shot equivalence
    # gate holds; bispinor QSGW config resolution enables the live path.
    exact_hartree_dft = None
    if bool(getattr(inputs.config, "density_self_consistent", False)):
        from common.production_report import emit_milestone as _emit_ms
        _t_vh = time.perf_counter()
        # The density owner selects raw-parent U/E, averages the fields
        # by typed actions, and unfolds only the completed band matrices.
        with timing.section("vh.rebuild"):
            exact_hartree_dft = rebuild_hartree_dft_basis(
                inputs, U_full, wfns_qp.occ,
                (float(entry_occ_state.mu_ry) if entry_occ_state is not None
                 else float(efermi_ry)))
        from common import sanity as _sanity
        _sanity.check_finite(
            "V_H[SC] scalar", exact_hartree_dft.scalar_dft,
            print_fn=inputs.print_fn)
        if exact_hartree_dft.transverse_dft is not None:
            _sanity.check_finite(
                "H_T[SC] transverse", exact_hartree_dft.transverse_dft,
                print_fn=inputs.print_fn)
        _vh_kind = ("V_H(rho_QP) + H_T(J_QP)"
                    if exact_hartree_dft.transverse_dft is not None else "V_H(rho_QP)")
        log.info(
            f"    density-SC: rebuilt exact scalar"
            f"{' + transverse' if exact_hartree_dft.transverse_dft is not None else ''} "
            f"Hartree from iteration {state.iteration} orbitals "
            f"(E_F = {exact_hartree_dft.efermi_ry:.6f} Ry)")
        _emit_ms(
            f"Rebuilt exact {_vh_kind} (SC map {int(state.iteration)})",
            elapsed_s=time.perf_counter() - _t_vh,
            details=(("E_F", f"{exact_hartree_dft.efermi_ry * RYD_TO_EV:.5f} eV; finite PASS"),),
        )
        _sc_run().map(int(state.iteration)).vh_rebuilt = True

    # Bind SC Matsubara bandwidth hold session (+4 eV pad, gw.w_isdf.matsubara_rule)
    # whenever max_iter > 1 (fixed_quadrature_session is not None); one-shot keeps None.
    sess = inputs.fixed_quadrature_session
    _sess_slot = lambda k: (None if sess is None else sess.setdefault(k, {}))
    inputs.meta.matsubara_rule_session = _sess_slot("matsubara")

    if inputs.config.sigma.w_model == "tangential":
        from .tangential_recipe import bind_tangential_sc_identity
        resolve_map_tangential_recipe(
            inputs.config, wfns_qp, inputs.meta, mesh_xy=inputs.mesh_xy,
            sym=inputs.sym, wfn=inputs.wfn,
            energy_ev=(sc_support.energy if ks.is_identity else ks.broadcast(sc_support.energy)),
            states_mask=(sc_support.requested if ks.is_identity else ks.broadcast(sc_support.requested)),
            frame_mu_ev=frame_mu_ev, occupation_state=entry_occ_state,
            support_session=_sess_slot("tangential_supports"),
            print_fn=inputs.print_fn)
        _record_tangential_replans(inputs, int(state.iteration),
                                    inputs.meta.tangential_recipe)
        bind_tangential_sc_identity(
            inputs.meta, state, occupation_state=entry_occ_state,
            print_fn=inputs.print_fn)
        inputs.meta.tangential_response_rules = _sess_slot("chi")
        inputs.meta.tangential_k_capacity = _sess_slot("tangential_k_capacity")
        inputs.meta.tangential_rank_capacity = _sess_slot("tangential_rank_capacity")
        if sess is not None:
            inputs.meta._tangential_carrier_history = _sess_slot("tangential_carriers")

    from .gw_config import (folds_scalar_head,
                            uses_direct_bispinor_tangential_head)
    if uses_direct_bispinor_tangential_head(inputs.config):
        sigma = inputs.band_slices.sigma
        # A metal's head reads the entry-solved FD state; an insulator's reads
        # the bundle's step occupations (``metal_occ_state`` is None).
        metal = inputs.material_class == "metal"
        if (sigma.start != 0 or (metal and entry_occ_state is None)
                or U_full.shape != (wfns_qp.enk.shape[0], sigma.stop, sigma.stop)
                or not bool(jnp.array_equal(wfns_qp.enk[:, sigma], E_full))
                or (metal and not bool(jnp.array_equal(wfns_qp.occ, entry_occ_state.f_kn)))):
            raise ValueError("GATE photon_direct_map_state: Γ E, f, and U "
                             "must be the same map-entry QP state")
        log.debug(f"    direct photon Γ map state: iteration={state.iteration}, "
                        f"active=[{inputs.band_slices.b0},{inputs.band_slices.b3}), "
                        "occupations="
                        + (entry_occ_state.occ_hash if metal else "insulating step")
                        + "; inactive velocity rotation=identity")

    from .restart_state import RestartMode as _SCRestartMode, resolve_screening_dir as _resolve_sc_scr_dir
    _sc_rmode = getattr(
        inputs.config, "restart_mode",
        _SCRestartMode.ON if getattr(inputs.config, "restart", False) else _SCRestartMode.OFF,
    )
    _sc_want_reuse = bool(getattr(inputs.config, "restart", False)) or _sc_rmode in (
        _SCRestartMode.ON, _SCRestartMode.AUTO, _SCRestartMode.DO_PREPROCESSING,
    )
    _sc_screening_dir = _resolve_sc_scr_dir(
        os.path.join(inputs.input_dir, "tmp"),
        for_write=(not _sc_want_reuse),
        mesh=inputs.mesh_xy,
    )

    def _screening(mpa_plan, iteration_head_response, *, producer=None,
                   quad_override=None, e_ref_override=None, V_q_override=None,
                   **extra_kw):
        """Call the driver-owned producer/reuse provider at one map seam."""
        extra_t = (dict(
            wfns_transverse=wfns_transverse_qp,
            bispinor_v_q_path=inputs.bispinor_v_q_path,
            mu_bases=inputs.mu_bases,
            photon_g0_vectors=inputs.photon_g0_vectors,
            photon_head_cache=inputs.screening_seed_cache,
            photon_head_state=(
                (U_full, None, None, photon_velocity)
                if inputs.config.sc.head_update in ("dft_velocity", "parallel_transport")
                else (None, inputs.wfns_dft, _fixed_dft_head_occupation_state(inputs), None)),
        ) if inputs.config.sigma.w_model == "tangential" and wfns_transverse_qp is not None else {})
        extra_t.update(extra_kw)
        with timing.section("sc.w_response", announce=True, label="SC W response"):
            return invoke_screening_model(
                inputs.screening_model_fn if producer is None else producer,
                inputs.config.compute_mode, wfns_qp,
                inputs.V_q if V_q_override is None else V_q_override,
                quad=inputs.quad if quad_override is None else quad_override,
                e_ref=inputs.e_ref if e_ref_override is None else e_ref_override,
                sym=inputs.sym,
                centroid_indices=inputs.centroid_indices, config=inputs.config,
                meta=inputs.meta, mesh_xy=inputs.mesh_xy,
                run_dir=_sc_screening_dir,
                label=f"sc_{state.iteration:04d}",
                head_resolver=inputs.head_resolver,
                head_channel=getattr(inputs, 'head_channel', None),
                wfn=inputs.wfn,
                wfn_fingerprint_binding=inputs.wfn_fingerprint_binding,
                charge_zeta_identity=inputs.charge_zeta_identity,
                tensors_filename=inputs.tensors_filename,
                mpa_plan=mpa_plan,
                iteration_head_response=iteration_head_response,
                occupation_state=metal_occ_state,
                material_class=inputs.material_class,
                print_fn=inputs.print_fn, **extra_t)

    # Per-mode screening plan.  The q->0 head uses this exact frequency/role
    # table so a Schur-folded probe can never drift from the body W it folds.
    requests, mpa_plan, head_omegas = _sc_head_frequency_plan(
        inputs.config, inputs.quad,
        mesh_xy=inputs.mesh_xy, material_class=inputs.material_class,
        tangential_recipe=getattr(inputs.meta, 'tangential_recipe', None))

    from .gw_config import ScreeningDiagrams, coerce_screening_diagrams
    _sc_diagrams = coerce_screening_diagrams(
        getattr(inputs.config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    is_w_bse = (_sc_diagrams is ScreeningDiagrams.W_BSE)
    if is_w_bse and (entry_occ_state is not None or metal_occ_state is not None
                     or inputs.material_class == "metal"):
        raise ValueError(
            "GATE w_bse_insulators_only: self-consistent screening_diagrams = w_bse "
            "requires an insulating integer-occupied spectrum on every SC map.")

    # Per-iteration QSGW q->0 head.  The opt-in map is stationary even for
    # accelerators that evaluate one carry repeatedly: at iteration zero
    # DeltaH=0 and U=I, so this reconstructs the DFT head through the same
    # prevalidated path used thereafter.  Saved A/v and the carried H build
    # the direct tensor.  The already-resident, already-rotated centroid
    # wavefunctions build q-linear wings; they are not reloaded here.
    iteration_head = None
    iteration_head_response = None
    iteration_static_head_terms = inputs.static_head_terms
    head_occ_kn = None
    qsgw_velocity = None
    ladder_live_state = None
    # The four-current bank's velocity on this map (parallel_transport):
    # this map's qp_velocity; None reads the dipole velocity (dft_velocity).
    photon_velocity = None
    pt = getattr(inputs, "parallel_transport", None)
    fixed_dft_full_head = (not is_w_bse and (
        inputs.fixed_dft_head_response is not None or
        (pt is None and inputs.config.sigma.w_model == "tangential"
         and folds_scalar_head(inputs.config))))
    if pt is not None or fixed_dft_full_head or (
            is_w_bse and inputs.config.head.correction is HeadCorrection.FULL):
        from .head_correction import compute_static_head_terms_from_sample
    if pt is not None:
        from .qsgw_head import (
            InterbandCommutatorHeadData,
            assemble_delta_head_manifold,
            build_iteration_head_response,
            qp_velocity,
        )

        nb_storage = int(pt.velocity_dft_cart.shape[-1])
        if int(wfns_qp.enk.shape[1]) < nb_storage:
            raise ValueError(
                "parallel-transport head storage has "
                f"{nb_storage} padded bands, but the SC wavefunction bundle "
                f"has only {wfns_qp.enk.shape[1]}.")
        # ``sc_head_update = dft_velocity`` carries no links, so DeltaH
        # has no consumer: skip its assembly rather than building an
        # O(nk*nb_storage^2) manifold and finite-link derivative for a term
        # that is then dropped.  Everything below this point is shared.
        forward_links = pt.forward_links
        delta_head = None
        if forward_links is not None:
            delta_active, tail_diagonal = _head_delta_h_parts(
                inputs, state, ks, wfns_qp, nb_storage)
            delta_head = assemble_delta_head_manifold(
                delta_active, tail_diagonal, nb_storage=nb_storage,
                mesh=inputs.mesh_xy, nb_logical=int(pt.nb_logical),
                nb_links=int(getattr(pt, "nb_links", 0) or pt.nb_logical))
        head_velocity_dft = pt.velocity_dft_cart
        if isinstance(pt, InterbandCommutatorHeadData):
            head_velocity_dft = _interband_commutator_head_velocity(
                inputs, state, ks, wfns_qp, U_full, pt, nb_storage)

        head_occ_kn = wfns_qp.occ[:, :nb_storage]
        head_efermi_ry = float(efermi_ry)
        head_surface_weight_kn = None
        if entry_occ_state is not None:
            # Entry-solved THIS call from wfns_qp.enk, so the shapes are
            # right by construction; the invariant worth pinning is that
            # the head consumes the SAME mu the entry solve produced —
            # exact equality, not a tolerance (the rewiring regression
            # this guards is a consumer drifting back to a carried or
            # midgap reference).
            head_occ_kn = entry_occ_state.f_kn
            head_efermi_ry = float(entry_occ_state.mu_ry)
            assert head_efermi_ry == float(entry_occ_state.mu_ry)
            head_surface_weight_kn = entry_surface_weight_kn

        # THE SC VELOCITY: v_DFT + this map's Sigma term, one owner.  The
        # head below and dipole_qsgw.h5 (written from the accepted map) both
        # read U^H v U of this object.
        velocity = qp_velocity(
            head_velocity_dft, head_occ_kn, mesh=inputs.mesh_xy,
            nb_logical=int(pt.nb_logical), delta_h_dft=delta_head,
            forward_links=forward_links,
            forward_neighbors=pt.forward_neighbors,
            kgrid=tuple(int(n) for n in inputs.wfn.kgrid),
            bvec_cart=pt.reciprocal_lattice_cart,
            collapsed_position=getattr(pt, "collapsed_position", None),
            nb_links=int(getattr(pt, "nb_links", 0) or pt.nb_logical),
            link_error=(float(pt.validation["link_relative_error"])
                        if forward_links is not None else None),
            velocity_base_cart=(pt.velocity_dft_cart
                                if isinstance(pt, InterbandCommutatorHeadData)
                                else None),
            link_unserved=getattr(pt, "link_unserved", None))
        # The dipole write reads only v and its label: the Sigma term and
        # v_DFT are not carried past this map's head.
        qsgw_velocity = (replace(velocity, base=None,
                                 correction=None),
                         U_full, wfns_qp.enk[:, :nb_storage],
                         int(pt.nb_logical))
    if pt is not None and is_w_bse:
        # Self-consistent W_BSE builds its own micro-reducible Gamma ladder head
        # from this map's rotated QP velocity and QP energies; only the static
        # z = 0 RPA direct response is built here (to fold with this map's static
        # RPA rung W0_rpa for the internal q=0 diagonal head).
        from .qsgw_head import rotate_velocity_active_to_qp
        v_qp_ladder = rotate_velocity_active_to_qp(
            velocity.dft_cart, U_full, mesh=inputs.mesh_xy)
        rpa_static_direct_head = None
        if inputs.config.head.correction is HeadCorrection.FULL:
            rpa_static_direct_head = build_iteration_head_response(
                velocity,
                U_full,
                wfns_qp.enk[:, :nb_storage],
                head_occ_kn,
                np.asarray([0.0j], dtype=np.complex128),
                surface_weight_qp_kn=None,
                mesh=inputs.mesh_xy,
                kgrid=tuple(int(n) for n in inputs.wfn.kgrid),
                bvec_cart=pt.reciprocal_lattice_cart,
                nb_logical=int(pt.nb_logical),
                sigma_energies_ry=np.asarray(E_full, dtype=np.float64),
                efermi_ry=head_efermi_ry,
                wfn=inputs.wfn,
                meta=inputs.meta,
                config=inputs.config,
                wfns_qp=wfns_qp,
                eta_ry=None,
                velocity_kinetic_cart=getattr(pt, "velocity_kinetic_cart", None),
            )
            _record_head_block(
                inputs, int(state.iteration), rpa_static_direct_head,
                np.asarray(jax.device_get(wfns_qp.enk[:, :nb_storage])))
        velocity_kind = (
            "QSGW finite-link covariant velocity" if forward_links is not None
            else "QSGW interband-commutator velocity"
            if isinstance(pt, InterbandCommutatorHeadData)
            else "QP-rotated DFT p-matrix velocity")
        _record_sc(
            inputs,
            f"    SC head: micro-reducible BSE ladder Gamma head on "
            f"{velocity.label} (nb={pt.nb_logical})")
        _sc_run().map(int(state.iteration)).head_summary = (
            f"BSE ladder micro-reducible head ({velocity_kind}, nb={pt.nb_logical})")
        ladder_live_state = dict(
            rpa_static_direct_head=rpa_static_direct_head,
            v_qp=v_qp_ladder,
            velocity_label=velocity.label,
            wfn=inputs.wfn,
            is_sc=True,
        )
    elif is_w_bse:
        if inputs.config.head.correction is HeadCorrection.FULL:
            raise ValueError(
                "GATE w_bse_sc_head_requires_velocity: self-consistent "
                "screening_diagrams = w_bse with head_correction = full "
                "requires a QP velocity source (sc_head_update = "
                "parallel_transport, interband_commutator, or dft_velocity).")
        ladder_live_state = dict(
            rpa_static_direct_head=None,
            v_qp=None,
            velocity_label=None,
            wfn=inputs.wfn,
            is_sc=True,
        )
    elif pt is not None and uses_direct_bispinor_tangential_head(inputs.config):
        # The four-current bank builds the direct Gamma head from U^H v U of
        # this velocity (response_bank.compute_photon_bank); here only the
        # per-map head block is formed from it.
        from .qsgw_head import head_velocity_terms
        photon_velocity = velocity.dft_cart
        _record_sc(inputs, f"    SC head: four-current direct Gamma head on "
                           f"{velocity.label} (nb={pt.nb_logical})")
        _record_head_block(inputs, int(state.iteration), head_velocity_terms(
            velocity, U_full, wfns_qp.enk[:, :nb_storage], head_occ_kn,
            surface_weight_qp_kn=head_surface_weight_kn, mesh=inputs.mesh_xy,
            kgrid=tuple(int(n) for n in inputs.wfn.kgrid),
            bvec_cart=pt.reciprocal_lattice_cart,
            nb_logical=int(pt.nb_logical), wfn=inputs.wfn, meta=inputs.meta,
            velocity_kinetic_cart=getattr(pt, "velocity_kinetic_cart", None)),
            np.asarray(jax.device_get(wfns_qp.enk[:, :nb_storage])))
    elif pt is not None:
        iteration_head_response = build_iteration_head_response(
            velocity,
            U_full,
            wfns_qp.enk[:, :nb_storage],
            head_occ_kn,
            np.asarray(head_omegas, dtype=np.complex128),
            surface_weight_qp_kn=head_surface_weight_kn,
            mesh=inputs.mesh_xy,
            kgrid=tuple(int(n) for n in inputs.wfn.kgrid),
            bvec_cart=pt.reciprocal_lattice_cart,
            nb_logical=int(pt.nb_logical),
            sigma_energies_ry=np.asarray(E_full, dtype=np.float64),
            efermi_ry=head_efermi_ry,
            wfn=inputs.wfn,
            meta=inputs.meta,
            config=inputs.config,
            # Y and Z are built directly from the two centroid-sharded
            # wavefunction copies.  Their band-pair tiles are distributed
            # over the full Px*Py mesh and frequency-blocked in each ring.
            wfns_qp=wfns_qp,
            eta_ry=(0.0 if mpa_mode else None),
            velocity_kinetic_cart=getattr(pt, "velocity_kinetic_cart", None),
        )
        velocity_kind = (
            "QSGW finite-link covariant velocity" if forward_links is not None
            else "QSGW interband-commutator velocity"
            if isinstance(pt, InterbandCommutatorHeadData)
            else "QP-rotated DFT p-matrix velocity")
        _record_sc(
            inputs,
            f"    SC head: {velocity_kind} + current-basis wings "
            "from saved parallel transport/current centroid bundle "
            f"(nb={pt.nb_logical}, samples={len(head_omegas)})")
        if (entry_occ_state is not None
                and iteration_head_response.drude_tensor is not None):
            from .qsgw_head import metal_head_summary
            _ms_sc = metal_head_summary(iteration_head_response, entry_occ_state)
            _record_sc(inputs, "    SC " + _ms_sc)
            _sc_run().map(int(state.iteration)).head_summary = f"{velocity_kind}; {_ms_sc}"
        else:
            _sc_run().map(int(state.iteration)).head_summary = (
                f"{velocity_kind} (nb={pt.nb_logical}, {len(head_omegas)} samples)"
            )
        _record_head_block(inputs, int(state.iteration),
                           iteration_head_response,
                           np.asarray(jax.device_get(wfns_qp.enk[:, :nb_storage])))

    elif fixed_dft_full_head:
        # ``sc_head_update=off`` freezes the DFT direct response, not the
        # fold.  Reuse the immutable DFT S/Y/Z on this iteration's exact
        # frequency plan, then fold it once through this iteration's W.
        # Only the small 3x3/vector response is retained; body W remains 2-D
        # sharded as before.
        iteration_head_response = inputs.fixed_dft_head_response
        if (iteration_head_response is None or
                (inputs.config.sigma.w_model == "tangential"
                 and tuple(iteration_head_response.omegas) != tuple(head_omegas))):
            from .qsgw_head import build_dft_head_response, metal_head_summary
            dft_head_state = _fixed_dft_head_occupation_state(inputs)
            # The tangential head grid follows this map's energy span, so
            # the response is rebuilt on it; its frequency-free part (dipole
            # velocity, Fermi-surface table, Drude atoms, static head) is a
            # function of the DFT state only and is held across maps.
            seed_cache = inputs.screening_seed_cache
            iteration_head_response = build_dft_head_response(
                inputs.wfns_dft, np.asarray(head_omegas, dtype=np.complex128),
                input_dir=inputs.input_dir, mesh=inputs.mesh_xy, wfn=inputs.wfn,
                meta=inputs.meta, config=inputs.config,
                wfn_fingerprint_binding=inputs.wfn_fingerprint_binding,
                occupation_state=dft_head_state,
                frozen_parts=(None if seed_cache is None else
                              seed_cache.setdefault("dft_head_frozen_parts", {})))
            if dft_head_state is not None:
                _record_sc(inputs, "    SC " + metal_head_summary(
                    iteration_head_response, dft_head_state))
        # The frozen response is the DFT direct response; its Sigma-side
        # ladder (energies, occupations, reference) is the DFT one, a step by
        # band index.  On a metal every head consumer (the static terms here,
        # the dynamic head of MPA and finalized samples) must see THIS map's
        # ladder and its one occupation state instead.  The GN/HL-PPM head is
        # band-diagonal in this map's basis too, so it takes this map's ladder
        # on an insulator as well; its omega reference is then the PPM body's
        # own (ppm_pipeline passes sigma_omega.efermi_ry).  CrI3 16x16 SC
        # evaluated the head at DFT energies ~4-7 eV off the QP ones (audit
        # 2026-09-23 item 5).  The MPA insulator head is unchanged here.
        if metal_occ_state is not None or not mpa_mode:
            nb_sigma_head = int(inputs.meta.nb_sigma)
            iteration_head_response = replace(
                iteration_head_response,
                sigma_energies_ry=np.asarray(
                    wfns_qp.enk[:, :nb_sigma_head], dtype=np.float64),
                sigma_occupations=np.asarray(
                    wfns_qp.occ[:, :nb_sigma_head], dtype=np.float64),
                efermi_ry=(float(metal_occ_state.mu_ry)
                           if metal_occ_state is not None
                           else iteration_head_response.efermi_ry))
        # The static head is diagonal in THIS map's band basis, so its
        # occupations are this map's bundle table (the entry state on a
        # metal), never the frozen DFT response's step by band index.
        head_occ_kn = np.asarray(wfns_qp.occ, dtype=np.float64)
        if tuple(iteration_head_response.omegas) != tuple(head_omegas):
            raise ValueError(
                "fixed DFT head response does not match the current "
                "screening frequency plan")
        log.info(
            "    SC head: fixed DFT direct response plus matching wings "
            "on the current screening frequency plan; local fields fold "
            "once through this iteration's W (sc_head_update=off)")
        _sc_run().map(int(state.iteration)).head_summary = (
            f"fixed DFT direct response ({len(head_omegas)} samples; sc_head_update=off)"
        )


    # Per-mode screening: solve W at every frequency the Sigma scheme needs.
    # XLA cache hits on iteration ≥ 2 (same shapes, new values).
    # The pre-plan reuse call already returned this map's complete fit mapping.
    # A live producer runs here, after the current head response exists.
    from common import collectives as _coll
    from .ppm_pipeline import release_la_workspace
    from .restart_q_storage import take_lr_channels, take_pre_unfold
    from .screening import (
        _wfns_face_bytes_per_rank,
        driver_persists_w0,
        release_screening_spills,
        screening_host_staging_plan_for_run,
        vacate_psi_faces_for_class2,
    )
    import contextlib as _contextlib

    _keep_ladder_static_w = (
        is_w_bse
        and not inputs.config.compute_mode.is_pole_route
        and bool(getattr(inputs.config, "write_restart_tensors", True))
    )
    _keep_static_w = (
        _keep_ladder_static_w
        or (
            not inputs.config.compute_mode.is_pole_route
            and driver_persists_w0(inputs.config.compute_mode, inputs.config)
            and bool(getattr(inputs.config, "write_restart_tensors", True))
        )
    )
    _cache = inputs.screening_seed_cache
    _cached_v_host = _cache.get("_v_q_host") if _cache is not None else None
    _live_v = _cached_v_host if _cached_v_host is not None else inputs.V_q
    _v_for_sigma = _live_v
    _owned_temp_v_host = None
    _dft_f_bytes = (
        _wfns_face_bytes_per_rank(inputs.wfns_dft, inputs.meta, inputs.mesh_xy, sym=inputs.sym)
        if (inputs.wfns_dft is not None and inputs.wfns_dft is not wfns_qp)
        else 0.0
    )
    # Clear any leftover pre-unfold W0 / W0_lr from a prior map BEFORE running
    # this iteration's chi0 + W0 Dyson solve (prevents +1*QM pinning across maps).
    take_pre_unfold("W0_qmunu")
    take_lr_channels()

    W_by_role = None
    _handed_off = False
    _sc_host_plan = None
    _sc_screen_extra = {}
    _v_for_screen = _live_v
    try:
        if is_w_bse:
            _sc_screen_extra["ladder_live_state"] = ladder_live_state
            # Refresh the static minimax quadrature when this map's spectrum
            # moved off the DFT seed so the static RPA rung W0_rpa[G_n] stays
            # certified for map n's actual gap and conduction-tail span.
            if int(state.iteration) > 0 or inputs.initial_state_role != "dft_seed":
                from .minimax_screening import build_static_quadrature
                _q_map, _eref_map = build_static_quadrature(
                    wfns_qp, inputs.config.minimax_config,
                    print_fn=lambda *_a, **_k: None)
                _sc_screen_extra["quad_override"] = _q_map
                _sc_screen_extra["e_ref_override"] = _eref_map
        if (not is_w_bse
                and inputs.config.compute_mode in (
                    ComputeMode.GN_PPM, ComputeMode.HL_PPM, ComputeMode.COHSEX)):
            from file_io.restart_bundle import is_disk_v_source as _is_disk_v_src
            _live_v_raw = getattr(_live_v, "values", _live_v)
            _v_is_disk_v = _is_disk_v_src(_live_v_raw)
            _v_is_already_spill = _coll.is_host_spill(_live_v_raw) or _v_is_disk_v
            _sc_host_plan = screening_host_staging_plan_for_run(
                inputs.config.compute_mode, inputs.config, inputs.meta, inputs.mesh_xy,
                wfns=wfns_qp,
                V_q=_live_v,
                sym=inputs.sym,
                head_channel=getattr(inputs, "head_channel", None),
                iteration_head_response=iteration_head_response,
                tensors_filename=None,
                release_v=False,
                release_w0=(not _keep_static_w),
                allow_disk_backed_w0=False,
                extra_resident_f_bytes=_dft_f_bytes,
                _force_host_staged=(True if _v_is_already_spill else None),
            )
            if _sc_host_plan.mode == "host_staged":
                if _cached_v_host is None:
                    from symmetry_maps import QirrOperator
                    _v_op_in = QirrOperator.of(_live_v)
                    _v_op_is_disk = _is_disk_v_src(_v_op_in.values)
                    _already_spill = _coll.is_host_spill(_v_op_in.values)
                    if _v_op_is_disk:
                        _v_q_host = _v_op_in.values.materialize_q_host_spill()
                    else:
                        _v_q_host = _coll.ensure_q_host_spill(
                            _v_op_in.values,
                            consume=(_cache is not None and not _already_spill),
                        )
                    if _cache is None and _v_q_host is not _v_op_in.values:
                        _owned_temp_v_host = _v_q_host
                    _cached_v_host = (
                        _v_op_in if _v_q_host is _v_op_in.values
                        else replace(_v_op_in, values=_v_q_host)
                    )
                    if _cache is not None:
                        _cache["_v_q_host"] = _cached_v_host
                    if _cache is not None and not _already_spill and not _v_op_is_disk:
                        # Replace the now-deleted GPU buffer on inputs so no later site
                        # can dereference a freed V_q array.
                        object.__setattr__(inputs, "V_q", _cached_v_host)
                _v_for_screen = _cached_v_host
                _v_for_sigma = _cached_v_host
                _sc_screen_extra = dict(
                    host_staging_plan=_sc_host_plan,
                    release_v=False,
                    release_w0=(not _keep_static_w),
                )

        _sc_vacate_est_peak = (
            float(_sc_host_plan.dyson_t2_bytes if _sc_host_plan.mode == "host_staged"
                  else _sc_host_plan.resident_peak_bytes)
            if _sc_host_plan is not None else 0.0
        )
        _vacate_dft_cm = (
            vacate_psi_faces_for_class2(
                inputs.wfns_dft, inputs.mesh_xy,
                estimated_peak_with_f=_sc_vacate_est_peak,
                stage_label="SC screening+Sigma",
            )
            if (_sc_vacate_est_peak > 0.0
                and inputs.wfns_dft is not None
                and inputs.wfns_dft is not wfns_qp
                and not bool(getattr(inputs.config, "bispinor", False)))
            else _contextlib.nullcontext(False)
        )
        with _vacate_dft_cm:
            if W_by_role is None:
                W_by_role = _screening(
                    mpa_plan, iteration_head_response,
                    V_q_override=_v_for_screen, **_sc_screen_extra)

            rpa_static_w_map = None
            rpa_static_head_map = None
            if is_w_bse and isinstance(W_by_role, dict):
                try:
                    rpa_static_w_map = W_by_role.pop("_rpa_static_w", None)
                    rpa_static_head_map = W_by_role.pop("_rpa_static_head", None)
                    if not bool(getattr(inputs.config, "write_restart_tensors", True)):
                        rpa_static_w_map = None
                        rpa_static_head_map = None
                    if inputs.config.head.correction is HeadCorrection.FULL:
                        iteration_head = W_by_role.get("iteration_head")
                        if iteration_head is None:
                            raise RuntimeError(
                                "GATE w_bse_sc_missing_head: self-consistent W_BSE screening "
                                "returned no micro-reducible iteration_head")
                        if bool(inputs.config.do_G0):
                            iteration_static_head_terms = compute_static_head_terms_from_sample(
                                iteration_head.at(0.0 + 0.0j),
                                occ=np.asarray(wfns_qp.occ[:, :inputs.meta.nb_sigma]),
                                cell_volume=float(inputs.meta.cell_volume),
                                nk_tot=int(inputs.meta.nk_tot),
                            )
                    # Release temporary map velocity / static-head carriers before Sigma.
                    ladder_live_state = None
                finally:
                    _release_gamma_rows_from_w(W_by_role)
            elif iteration_head_response is not None:
                try:
                    iteration_head = finalize_screening_head(
                        iteration_head_response, W_by_role, config=inputs.config,
                        wfn=inputs.wfn, meta=inputs.meta, mesh_xy=inputs.mesh_xy,
                        requests=requests, mode=inputs.config.compute_mode)
                    if iteration_head is not None and bool(inputs.config.do_G0):
                        iteration_static_head_terms = compute_static_head_terms_from_sample(
                            iteration_head.at(0.0 + 0.0j),
                            occ=np.asarray(head_occ_kn[:, :inputs.meta.nb_sigma]),
                            cell_volume=float(inputs.meta.cell_volume),
                            nk_tot=int(inputs.meta.nk_tot),
                        )
                finally:
                    # _gamma_rows and _folded_head_terms have zero readers in compute_sigma_xc.
                    _release_gamma_rows_from_w(W_by_role)
            else:
                _release_gamma_rows_from_w(W_by_role)

            if uses_direct_bispinor_tangential_head(inputs.config) and inputs.config.do_G0:
                # The scalar static owner still supplies the *bare* CC exchange slot;
                # its one-shot DFT step mask is not this map's metallic occupation.
                from .head_correction import compute_static_head_terms
                seed = inputs.static_head_terms
                if seed is None:
                    raise ValueError("GATE photon_direct_bare_exchange: missing bare CC head")
                iteration_static_head_terms = compute_static_head_terms(
                    vc0=seed.vc0, wcoul0_static=seed.wcoul0,
                    occ=wfns_qp.occ[:, :inputs.meta.nb_sigma],
                    cell_volume=float(inputs.meta.cell_volume),
                    nk_tot=int(inputs.meta.nk_tot), source=seed.source)

            # The head enters Sigma band-diagonally, so its occupations must be one
            # value per exactly degenerate multiplet of the ladder Sigma is diagonal
            # in; otherwise this map's H breaks the little group and inversion times
            # time reversal, and the next map's screening loses reciprocity.
            if iteration_head is not None:
                from .head_correction import refuse_split_multiplet_head_occupations
                refuse_split_multiplet_head_occupations(
                    iteration_head.sigma_energies_ry, iteration_head.sigma_occupations,
                    where=f"SC map {int(state.iteration)} dynamic head")
                if head_occ_kn is not None and bool(inputs.config.do_G0):
                    nb_sigma = int(inputs.meta.nb_sigma)
                    refuse_split_multiplet_head_occupations(
                        np.asarray(wfns_qp.enk[:, :nb_sigma]),
                        np.asarray(head_occ_kn)[:, :nb_sigma],
                        where=f"SC map {int(state.iteration)} static head")

            # On a metallic WFN the finite-q body above went through
            # build_mpa_fit(occupation_state=...) — fractional contour lines and the
            # ordered-pair shifted-origin rows.  Insulating decks keep the historical
            # valence/conduction cut (occupation_state=None).

            # Σ_xc dispatch — mode-orthogonal.  ``write_sigma_omega_h5=False``
            # so intermediate SC iterations don't thrash sigma_mnk.h5; the
            # converged tensor is written once after run_self_consistency
            # returns (see ``dump_sigma_omega_h5_final``).
            # Same metal-only threading as the screening step above: Σ_x/SX
            # diag(f), Σ_c branch weights, and the metal E_F reference.
            sigma_config = inputs.config
            if sc_support is not None:
                session = inputs.fixed_quadrature_session
                expanded_grid, event = sc_support.grown, sc_support.event
                if session is not None and event == "extend":
                    session["support_extensions"] = int(
                        session.get("support_extensions", 0)) + 1
                _record_sc_window_plan(inputs, int(state.iteration), sc_support)
                if session is not None:
                    session["support_envelope_ev"] = sc_support.envelope
                    # A grid that leaves a held Sigma certificate is a box escape and
                    # rebuilds only the windows it crossed (sigma_box_plan).
                    session["omega_grid_ev"] = tuple(float(x) for x in expanded_grid)
                    session["window_plan"] = {
                        "event": event, "iteration": int(state.iteration)}
                    session["semicore_patches_ev"] = sc_support.patch
                if sc_support.windows and sc_support.patch_event != "hold":
                    _record_sc(inputs, f"    SC coarse windows ({sc_support.patch_event}, map "
                               f"{int(state.iteration)}): " + ", ".join(
                                   f"[{w[0]:+.2f}, {w[1]:+.2f}]@{w[2]:g}{' user' if w[3] else ''}"
                                   for w in sc_support.windows)
                               + f" eV around the near grid [{expanded_grid[0]:+.2f}, "
                               f"{expanded_grid[-1]:+.2f}] eV; {int(sc_support.semicore.sum())} "
                               "coarse (k,state) keep their full Sigma rows")
                    _sc_run().change(int(state.iteration), "coarse",
                                     f"{len(sc_support.windows)} coarse Sigma windows "
                                     f"({sc_support.patch_event}) for "
                                     f"{int(sc_support.semicore.sum())} semicore states")
                sigma_config = replace(
                    inputs.config, sc_omega_grid_ev=tuple(float(x) for x in sc_support.joined),
                    sc_coarse_windows_ev=tuple(sc_support.windows) or None)
            release_la_workspace(inputs.mesh_xy)
            # Self-consistent W_BSE retains the map's static RPA rung (rpa_static_w_map)
            # for final-map W0_qmunu persistence even on tangential routes where no
            # static ladder role is kept.  Do not wipe its pre-unfold wedge capture or
            # LR channels before run_sc_driver's single final persist_w0_and_head call.
            _keep_rpa_static_w = (rpa_static_w_map is not None)
            if not (_keep_static_w or _keep_rpa_static_w):
                take_pre_unfold("W0_qmunu")
                take_lr_channels()
            _consume_screening = "keep_static" if _keep_static_w else True
            try:
                sigma_result = compute_sigma_xc(
                    inputs.config.compute_mode,
                    consume_screening=_consume_screening,
                    occupation_state=metal_occ_state,
                    wfns=wfns_qp, V_q=_v_for_sigma, W_by_role=W_by_role,
                    wfns_transverse=wfns_transverse_qp,
                    bispinor_v_q_path=inputs.bispinor_v_q_path, mu_bases=inputs.mu_bases,
                    # FULL-BZ E, for the same reason as hartree_basis_rotation above:
                    # every operand compute_sigma_xc sees is on the full BZ.
                    e_qp_ev=np.asarray(E_read_full) * RYD_TO_EV,
                    static_head_terms=iteration_static_head_terms,
                    head_resolver=inputs.head_resolver,
                    quad=inputs.quad,
                    config=sigma_config, meta=inputs.meta, mesh_xy=inputs.mesh_xy,
                    sym=inputs.sym, wfn=inputs.wfn,
                    band_slices=inputs.band_slices,
                    input_dir=inputs.input_dir,
                    # The stored/gspace V_H lives in the DFT basis; this is the U that
                    # takes it into the basis ``wfns_qp`` is expressed in.
                    # FULL-BZ U: everything compute_sigma_xc touches -- wfns_qp, the
                    # resolved external V_H, every Sigma channel -- is on the full BZ.
                    # The IBZ U_qp would mismatch resolve_external_hartree's k axis
                    # (measured: einsum 'k' 10 vs 16).  Selection to the IBZ happens
                    # once, below, after this returns.
                    hartree_basis_rotation=U_full,
                    omit_v_h=exact_hartree_dft is not None,
                    iteration_head=iteration_head,
                    material_class=inputs.material_class,
                    write_sigma_omega_h5=False,
                    hl_zeta_source=inputs.hl_zeta_source,
                    V_q_scr=inputs.V_q_scr,
                    fixed_quadrature_session=inputs.fixed_quadrature_session,
                    print_fn=inputs.print_fn,
                )
            finally:
                # Release rotated QP faces BEFORE restoring inputs.wfns_dft (prevents 2*F peak).
                _release_wfns_faces_if_unaliased(
                    wfns_qp, inputs.wfns_dft, inputs.wfns_transverse)
                _release_wfns_faces_if_unaliased(
                    wfns_transverse_qp, inputs.wfns_dft, inputs.wfns_transverse)
        # The W model's held pole-column extent or CT span width grew this map (a
        # live Kmax or retained rank past it): say so, as the window plan says
        # its extensions.
        for held in (getattr(inputs.meta, "tangential_k_capacity", None),
                     getattr(inputs.meta, "tangential_rank_capacity", None)):
            for note in ({} if held is None else held).pop("_events", []):
                _record_sc(inputs, f"    SC map {int(state.iteration)}: {note}")
        if bool(sigma_result.hartree_omitted) != (exact_hartree_dft is not None):
            raise RuntimeError(
                "SigmaResult Hartree-omission receipt disagrees with the "
                "density-SC direct-field owner")
        # The map's post-Sigma assembly (rotation, scissor/partition policy,
        # star gate, identity and occupation carry) was untimed, about 3 s per
        # VI3 P100 map (survey B5). One top-level row, no re-indent.
        _assemble_t0 = time.perf_counter()
        _check_sigma_stage(sigma_result, print_fn=inputs.print_fn)

        # Form the complete full-BZ update before selecting it.  This is the
        # incumbent numerical order pinned by the SC trajectory; selecting V_H
        # and Sigma_xc separately and adding their loop rows is algebraically
        # equivalent but changes the compiled arithmetic graph.
        delta_h_qp_full = (
            sigma_result.sigma_xc_kij_ry
            if exact_hartree_dft is not None
            else sigma_result.v_h_kij_ry + sigma_result.sigma_xc_kij_ry)
        sigma_xc_unextrap_full = getattr(
            sigma_result, "sigma_xc_kij_ry_unextrap", None)
        delta_h_qp_unextrap_full = (
            None if sigma_xc_unextrap_full is None else
            sigma_xc_unextrap_full
            if exact_hartree_dft is not None else
            sigma_result.v_h_kij_ry + sigma_xc_unextrap_full)

        # THE ONE RETAINED-TABLE K-SET SEAM.  Sigma and density-SC Hartree need
        # full-BZ inputs while they are being built.  From this point onward the
        # map, every diagnostic and every SC output record sees only the loop's
        # k-set; no consumer selects one table independently.
        (sigma_result, sigma_basis_U, exact_hartree_dft, delta_h_qp,
         delta_h_qp_unextrap, iteration_static_head_terms) = (
            _sc_output_tables_on_loop_kset(
                sigma_result, delta_h_qp_full, delta_h_qp_unextrap_full,
                U_full, exact_hartree_dft, iteration_static_head_terms, ks))

        def _assemble_h_dft(dh_qp, *, freeze_core: bool = False):
            dh_dft = _rotate_to_dft_basis(dh_qp, U_qp, mesh=inputs.mesh_xy)
            if exact_hartree_dft is not None:
                sc_, tr_ = exact_hartree_dft.scalar_dft, exact_hartree_dft.transverse_dft
                dh_dft = (_add_exact_scalar_hartree(dh_dft, sc_) if tr_ is None
                          else _add_exact_four_current_hartree(dh_dft, sc_, tr_))
            H_out = _band_sharded_add(inputs.kin_ion_dft, dh_dft, inputs.mesh_xy)
            if freeze_core and n_frozen_core > 0:
                _e_frz = (inputs.e_dft_active_kn_ry if ks.is_identity
                          else ks.select(inputs.e_dft_active_kn_ry))
                H_out = _freeze_core_block_to_dft(H_out, _e_frz, n_frozen_core)
                if int(state.iteration) == 0:
                    _record_sc(inputs, f"    SC frozen core: bands 1-{n_frozen_core} "
                                       "held at their DFT block (not updated)")
            if semicore_pin is not None:
                H_out = _pin_semicore_block_to_dft(H_out, e_dft_loop_ry, semicore_pin)
                if freeze_core and int(state.iteration) == 0:
                    _record_sc(inputs, f"    SC semicore = dft: {int(semicore_pin.sum())} coarse "
                                       "(k,label) hold their DFT block; H_ps reads Sigma_ps at "
                                       "E_DFT_s (mixing kept)")
            return dh_dft, H_out

        n_frozen_core = int(inputs.config.sc.frozen_core_bands)
        delta_h_dft, H_qp_dft_full = _assemble_h_dft(delta_h_qp, freeze_core=True)
        if delta_h_qp_unextrap is not None:
            _, H_n3 = _assemble_h_dft(delta_h_qp_unextrap)
            _report_extrapolation_eqp_shift(
                H_qp_dft_full, H_n3,
                mesh_xy=inputs.mesh_xy, n_occ=n_occ,
                iteration=state.iteration)

        if state.iteration == 0:
            _residency_census(
                (("kin_ion_dft", inputs.kin_ion_dft),
                 ("H_qp_dft (carry in)", state.H_qp_dft),
                 ("U_qp", U_qp),
                 ("U_full", U_full),
                 ("sigma_xc_kij_ry", sigma_result.sigma_xc_kij_ry),
                 ("sigma_x_kij_ry", sigma_result.sigma_x_kij_ry),
                 ("v_h_kij_ry", sigma_result.v_h_kij_ry),
                 ("V_H[SC] scalar", (
                     exact_hartree_dft.scalar_dft
                     if exact_hartree_dft is not None else None)),
                 ("H_T[SC] transverse", (
                     exact_hartree_dft.transverse_dft
                     if exact_hartree_dft is not None else None)),
                 # THE ω-CUBE.  (nω, nk, nb, nb) and the largest object the
                 # loop carries; it is the one whose retention across
                 # iterations ``residual_fn`` now drops, so its measured
                 # per-rank size is the size of that saving.
                 ("sigma_c_omega_kij_ry", sigma_result.sigma_c_omega_kij_ry),
                 ("delta_h_qp", delta_h_qp),
                 ("delta_h_dft", delta_h_dft),
                 ("H_qp_dft_full", H_qp_dft_full)))
        # Every QP-window identity keeps its full Sigma (owner rule 2026-09-22),
        # so the map output is the full QSGW Hamiltonian: no band is scissored
        # and no off-diagonal is masked.
        H_qp_dft_new = H_qp_dft_full

        # The occupation state CARRIED below is the ENTRY solve consumed by this
        # call's chi/head/Sigma.  The carry remains DIAGNOSTIC continuity only (mu drift between
        # consecutive map inputs) — the next call re-solves at its own entry,
        # whatever trajectory (linear, rCROP trial/accept) handed it its H.
        if entry_occ_state is not None:
            drift = (abs(entry_occ_state.mu_ry - state.occupation_state.mu_ry)
                     if state.occupation_state is not None else float("nan"))
            log.info(
                "    SC occupations: entry-solved fixed-N "
                f"{entry_occ_state.smearing_family} state, "
                f"mu={entry_occ_state.mu_ry * RYD_TO_EV:.8f} eV, "
                f"|dmu|={drift * RYD_TO_EV:.3e} eV vs previous map input, "
                f"width={inputs.config.occ_broadening_ry:.10f} Ry, "
                f"occ_hash {entry_occ_state.occ_hash}")

        # Keep at most one complete MPA screening model on disk.  The current
        # map has now built its replacement, consumed it through Sigma, passed
        # the Sigma gates and assembled H.  Only at this point is the preceding
        # map's pair (or tangential scratch generation) safe to unlink.  The
        # newest survives convergence for restart/debugging; ordinary screening
        # modes never enter these branches.
        if mpa_mode:
            from .tangential_screening import retain_iteration_scratch
            retain_iteration_scratch(
                _sc_screening_dir,
                f"sc_{state.iteration:04d}", print_fn=inputs.print_fn)

        timing.record("sc.map_assemble", time.perf_counter() - _assemble_t0)
        state_out = SCState(
            H_qp_dft=H_qp_dft_new,
            iteration=state.iteration + 1,
            partition=partition,
            occupation_state=entry_occ_state,
            head_surface_weight_kn=entry_surface_weight_kn,
            outputs=SCOutputs(
                sigma_result=sigma_result,
                # The defining U and SigmaResult were selected together by the
                # seam above; their k axes cannot diverge in a later consumer.
                sigma_basis_U=sigma_basis_U,
                tail_scissor_fit=tail_fit,
                screening=SCMapScreeningArtifacts(
                    # Restart owns only static W.  Retaining the full role table
                    # would keep a second large probe-frequency W alive for no
                    # consumer in GN/HL-PPM.
                    static_w=(W_by_role.get("static")
                              if (_keep_static_w and not is_w_bse) else None),
                    iteration_head=iteration_head,
                    static_head_terms=iteration_static_head_terms,
                    tangential=W_by_role.get("tangential"),
                    qsgw_velocity=qsgw_velocity,
                    rpa_static_w=rpa_static_w_map,
                    rpa_static_head=rpa_static_head_map,
                    ladder_static_w=(W_by_role.get("static")
                                     if _keep_ladder_static_w else None),
                ),
                exact_hartree_dft=exact_hartree_dft,
            ),
            input_eigvals_ry=np.asarray(E_qp_ry, dtype=np.float64),
        )
        _handed_off = True
        if inputs.config.compute_mode.is_dynamic:
            # This map's Z at each identity's own input energy: the next map's
            # tail weights and quasiparticle set (gw.qp_support).  Sigma was built in the input carry's eigenbasis,
            # whose sorted columns indices_loop maps to identities.  Collective,
            # every rank.
            z_sorted = _sc_z_factors(inputs, state_out, energies_loop)
            state_out = replace(state_out, tail_z_kn=np.take_along_axis(
                np.asarray(z_sorted, dtype=np.float64), indices_loop, axis=1))
            if sc_support is not None and sc_support.windows:
                _record_semicore_z(inputs, int(state.iteration), state_out.tail_z_kn,
                                   sc_support.semicore)
        if isinstance(W_by_role, dict):
            _release_gamma_rows_from_w(W_by_role)
            if not _keep_static_w and "static" in W_by_role:
                _sw_drop = getattr(W_by_role["static"], "values", W_by_role["static"])
                if _coll.is_host_spill(_sw_drop):
                    _coll.release_host_spill(_sw_drop)
                W_by_role.pop("static", None)
    except BaseException:
        if not _handed_off:
            release_screening_spills(W_by_role, keep_static=False)
            take_pre_unfold("W0_qmunu")
            take_lr_channels()
            from .tangential_screening import release_resident_model
            release_resident_model()
            release_la_workspace(inputs.mesh_xy)
        raise
    finally:
        if _owned_temp_v_host is not None:
            _coll.release_host_spill(_owned_temp_v_host)
        _release_wfns_faces_if_unaliased(
            wfns_qp, inputs.wfns_dft, inputs.wfns_transverse)
        _release_wfns_faces_if_unaliased(
            wfns_transverse_qp, inputs.wfns_dft, inputs.wfns_transverse)
    _record_sc_map_stages(inputs, state.iteration, _map_started,
                          _map_stages_before)
    from runtime import release_stage_caches
    release_stage_caches()
    return state_out


def _refuse_empty_map_output(e_output_kn_ev: np.ndarray, *,
                             call_index: int, role: str) -> None:
    """Refuse a map-output column that is identically zero, or not a number.

    THE COLUMN THIS FILE DOCUMENTS IS ``eigvalsh(F(H_in))``.  A Hermitian
    QP Hamiltonian on a real deck has no all-zero spectrum: every band
    energy would have to be exactly 0 Ry at every k.  So an all-zero column
    is not a small answer, it is an ABSENT one — and it is indistinguishable
    on disk from a converged one.

    MEASURED 2026-08-15 on the sodium 48b one-shot metallic arms
    (`runs/Na/02_soc48b_qsgw_mpa/01_lorrax_metal_mpa/r4_np*/eqp0_iter0000.dat`,
    4 arms x 1392 rows, all four byte-identical apart from the timestamp):
    the column was written as zeros and the writer's own header diagnostic
    came out as `map_output_RMS_dE_prev_output = 2.467681671e+01 eV`, which
    is simply RMS|E_DFT| — the signature of subtracting zero.  The campaign's
    `r6_residual.py` computes `d = e_qp - prev` from exactly these files, so
    it would have read a zero residual and reported a FALSE converged from
    call 1 onward, and `r4_grid_floor.py` returned a `0.000000000e+00`
    "floor" from the same source.

    Non-finite is refused here too, and for the same reason as
    ``sanity.refuse_nonfinite``: an eqp snapshot is a shipped artifact.  The
    writer below (`eqp_bgw.write_bgw_eqp`) also refuses non-finite columns;
    this fires first so the message names the MAP CALL rather than the file.
    """
    arr = np.asarray(e_output_kn_ev, dtype=np.float64)
    where = f"SC map {int(call_index):04d} (role={role})"
    if arr.size == 0:
        raise ValueError(
            f"{where}: the map-output spectrum is EMPTY. "
            f"eqp0_iter{int(call_index):04d}.dat documents its second column "
            f"as eigvalsh(F(H_in)); there is nothing to write, and an empty "
            f"snapshot is read downstream as a zero residual.")
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(
            f"{where}: the map-output spectrum has {n_bad} non-finite "
            f"entries of {arr.size}.  Refusing to write "
            f"eqp0_iter{int(call_index):04d}.dat: a residual script reading "
            f"it cannot distinguish NaN from converged, and the exit code "
            f"will not tell you either.")
    if not np.any(arr):
        raise ValueError(
            f"{where}: the map-output spectrum is identically ZERO over all "
            f"{arr.shape} entries.  That is not a spectrum — eigvalsh of a "
            f"real QP Hamiltonian is not all-zero — so the map produced no "
            f"output and the snapshot is refused rather than written.  "
            f"MEASURED signature: the header's "
            f"map_output_RMS_dE_prev_output then comes back as RMS|E_DFT| "
            f"(24.68 eV on the sodium 48b one-shot metallic arm), and every "
            f"downstream residual reads zero, i.e. FALSE converged.")


def _record_sc_verdict(inputs, verdict):
    """Log a map's verdict and hand its max|dE| to the held W line sites,
    which move only past a tenth of the iterate's own error (tangential_recipe
    LINE_SITE_HOLD_EV)."""
    _record_sc(inputs, f"    SC convergence: {verdict.summary()}")
    if inputs.fixed_quadrature_session is not None:
        inputs.fixed_quadrature_session.setdefault(
            "tangential_supports", {})["sc_residual_ev"] = float(verdict.max_abs_ev)


def _record_tangential_replans(inputs, iteration, recipe):
    """One SC log line per held W sampling object re-planned on this map
    (``tangential_recipe``: line sites past LINE_SITE_HOLD_EV, a sector
    ceiling below twice the current span)."""
    if not recipe:
        return
    replan = (recipe.get("support_envelope") or {}).get("line_site_replan")
    if replan:
        _record_sc(inputs, f"SC W line sites re-planned (map {iteration}): {replan}")
        _sc_run().change(iteration, "w_lines", "W line sites re-planned")
    ceiling = recipe.get("sector_pole_treatment") or {}
    if ceiling.get("status") == "replanned":
        _record_sc(inputs, f"SC W treatment ceiling re-planned (map {iteration}): "
                   f"{ceiling['ceiling_ry']:.6f} Ry = 2 x current span "
                   f"{ceiling['current_response_span_ry']:.6f} Ry")
        _sc_run().change(iteration, "w_ceiling", "W pole ceiling re-planned")


def _report_sc_convergence(verdict, *, n_maps: int, one_map: bool) -> None:
    """The loop's closing table in the main log (:func:`gw.sc_report.convergence_lines`)
    and its verdict as a DEBUG receipt (``sc.verdict``); printed before the
    driver raises on a budget without convergence, so that run shows it too."""
    run = _sc_run()
    run.converged = bool(verdict.converged)
    run.verdict = sc_report.verdict_text(
        converged=bool(verdict.converged), stalled=bool(verdict.stalled),
        one_map=bool(one_map), n_maps=int(n_maps),
        max_abs_ev=float(verdict.max_abs_ev), cutoff_ev=float(verdict.cutoff_ev))
    sc_report.emit_rows(sc_report.convergence_lines(run))
    log.debug(f"SC verdict: {run.verdict}", extra=record(
        "sc.verdict", converged=run.converged, stalled=bool(verdict.stalled),
        n_maps=int(n_maps), one_map=bool(one_map), summary=verdict.summary()))


def _record_head_sigma_summary(inputs) -> None:
    """One line: whether the parallel_transport Sigma term was served.

    ``qsgw_head.qp_velocity`` serves ``D_k DeltaH`` on every map when the
    source carries links and on none when it does not (links incomplete, or
    the stencil or window-hybridization gate); the run neither refuses nor
    switches mode, so the record says which.
    """
    zeroed = (inputs.screening_seed_cache or {}).get("head_sigma_zeroed")
    if not zeroed:
        return
    reason = zeroed[max(zeroed)]
    _record_sc(
        inputs, "  SC head: parallel_transport Sigma term D_k dH "
        + (f"zeroed on all {len(zeroed)} maps ({reason})" if reason
           else f"served on all {len(zeroed)} maps"))
    if reason:
        log.warning(
            f"the q->0 head's parallel-transport Sigma term was off on all "
            f"{len(zeroed)} maps",
            extra=message("pt_head_sigma_zeroed", kind="NOTE", lines=(
                sc_report.plain_reason(reason),
                "the head velocity is U^dagger v_DFT U on every map")))


def _record_head_block(inputs, iteration, response, energies_qp_kn_ry) -> None:
    """The per-map head block: the p, V_NL and Sigma shares of the head velocity.

    Metals print each term's contribution to omega_p^2 (eV^2, the diagonal
    of the Drude tensor, Fermi-surface weights); insulators print each
    term's share (%) of the static q->0 head S_aa(0).  Then the link bound
    (``qsgw_head.link_correction_bound``) and the band gap (0.0 eV for a
    metal).
    """
    from common import RYD_TO_EV

    terms = response.velocity_terms
    if terms is None:
        return
    names, shares, bound, zeroed = terms
    metal = response.drude_tensor is not None
    if metal:
        total = 8.0 * np.pi * np.real(np.diagonal(
            np.asarray(response.drude_tensor))) * RYD_TO_EV ** 2
        values, unit = shares * total[None], "eV^2"
        what = ("omega_p^2 by term (the head's q=0-cell Drude weight; "
                "each term projected on the total velocity)")
    else:
        total = np.ones(3)
        values, unit = 100.0 * shares, "%"
        what = ("share of the q->0 head S_aa(0) by term (each term "
                "projected on the total velocity)")
    lines = [f"    SC head velocity, map {iteration}: {what}",
             f"      {'term':<10}{'x':>12}{'y':>12}{'z':>12}  [{unit}]"]
    for name, row in zip(names, values):
        lines.append(f"      {name:<10}" + "".join(f"{v + 0.0:12.4f}" for v in row))
    tot = total if metal else 100.0 * shares.sum(axis=0)
    lines.append(f"      {'total':<10}" + "".join(f"{v:12.4f}" for v in tot)
                 + (("   omega_p = " + "/".join(
                     f"{np.sqrt(max(v, 0.0)):.4f}" for v in total) + " eV")
                    if metal else ""))
    if bound is not None:
        link_error, ratio, value = bound
        lines.append(
            f"      link bound: rel_err(links) {link_error:.3e} x "
            f"|D_k dH|/|v_DFT| {ratio:.3e} = {value:.3e} (information; "
            "falls with the k grid)")
    if zeroed is not None:
        lines.append(f"      Sigma term zeroed: {zeroed}")
    if (bound is not None or zeroed is not None) and (
            inputs.screening_seed_cache is not None):
        inputs.screening_seed_cache.setdefault(
            "head_sigma_zeroed", {})[int(iteration)] = zeroed
    gap = 0.0
    if not metal:
        e = np.asarray(energies_qp_kn_ry, dtype=np.float64)
        n_occ = int(np.count_nonzero(
            np.asarray(response.sigma_occupations)[0] > 0.5))
        gap = float(np.min(e[:, n_occ]) - np.max(e[:, n_occ - 1])) * RYD_TO_EV
    lines.append(f"      band gap: {gap:.4f} eV" + (" (metal)" if metal else ""))
    if zeroed is not None:
        _record_sc(
            inputs, f"  SC head: map {iteration}: parallel_transport Sigma "
            f"term D_k dH set to 0 ({zeroed}); v = U^dagger v_DFT U")
    for line in lines:
        _record_sc(inputs, line)
    _hv_parts = [f"{name} {float(np.mean(row)):.1f}{unit}" for name, row in zip(names, values)]
    _hv_txt = ", ".join(_hv_parts)
    if bound is not None:
        _hv_txt += f"; link bound {float(bound[2]):.2e}"
    _sc_run().map(int(iteration)).head_velocity_shares = _hv_txt


def _record_sc(inputs: SCInputs, line: str) -> None:
    """One SC receipt line, verbatim, at INFO: the rank log's record of the map.

    ``tests/hsuite/chain.py`` matches several of these in the rank-0 log
    (``REQUIRED_LINES``: the coarse windows, the semicore pin, the sum-band
    tail, the head lines, the map event; the per-map compile receipt), so
    their text and level stay.  The main log shows the loop through the
    :mod:`gw.sc_report` rows instead (``_sc_run`` and its callers).
    """
    log.info(line)


def _report_sc(inputs: SCInputs, line: str) -> None:
    """One SC line the main log prints verbatim (the ``SC iteration:`` line
    the harness reads from it): the report's ``record_fn``, else INFO."""
    record_fn = getattr(inputs, "record_fn", None)
    if record_fn is not None:
        record_fn(line)
    else:
        log.info(line)


def _sc_run() -> "sc_report.SCRun":
    """The SC loop being logged (:mod:`gw.sc_report`); one is opened if a
    caller runs a map outside :func:`run_sc_driver` (a test)."""
    return sc_report.last_run() or sc_report.start_run()


def _sc_edge_ambiguity(inputs: SCInputs, state_out: SCState) -> tuple[int, str]:
    """Count this map's states that sit within a Sigma-grid edge jump.

    Handles both the default on-shell path (``zero``/``edge`` diagonals) and
    the ``sigma_omega_grid_debug`` cube path in one shared implementation.
    """
    if inputs.config.sigma.out_of_grid != "static":
        return 0, ""
    sigma = state_out.outputs.sigma_result
    from .qsgw_utils import sigma_grid_edge_ambiguity
    from .scissor import sc_padded_window_ev

    e_rel = np.asarray(sigma.e_eval_ev, dtype=np.float64) - float(sigma.efermi_dft_ev)
    window = sc_padded_window_ev(*sigma_classification_window_ev(inputs.config.sigma))
    if sigma.sigma_c_omega_kij_ry is not None:
        if sigma.omega_grid_ev is None:
            return 0, ""
        from .qsgw_utils import extract_sigma_diag_replicated, interp_along_omega
        diag = np.asarray(extract_sigma_diag_replicated(
            sigma.sigma_c_omega_kij_ry, inputs.mesh_xy), dtype=np.complex128) * RYD_TO_EV
        if sigma.sigma_band_axis is not None:
            from runtime.padding import strip_axis
            diag = np.asarray(strip_axis(diag, sigma.sigma_band_axis, axis=-1))
        omega = np.asarray(sigma.omega_grid_ev, dtype=np.float64)
        sig = np.real(diag)
        lo, hi = min(float(omega[0]), float(window[0])), max(float(omega[-1]), float(window[1]))
        use_top = np.abs(e_rel - hi) <= np.abs(e_rel - lo)
        at_zero = interp_along_omega(sig, omega, np.zeros_like(e_rel))
        at_edge = np.where(use_top, sig[-1], sig[0])
        omega_range = (float(omega[0]), float(omega[-1]))
    elif sigma.sigma_c_on_shell is not None:
        on_shell, axis = sigma.sigma_c_on_shell, sigma.sigma_band_axis
        at_zero, at_edge = (on_shell.diagonal(name, axis) * RYD_TO_EV
                            for name in ("zero", "edge"))
        omega_range = on_shell.request.omega_range_ev
    else:
        return 0, ""
    ambiguous, jump = sigma_grid_edge_ambiguity(
        at_zero, at_edge, omega_range, e_rel, growth_window_ev=window)
    ambiguous[:, :int(inputs.config.sc.frozen_core_bands)] = False
    n = int(np.count_nonzero(ambiguous))
    if not n:
        return 0, ""
    k, b = np.unravel_index(int(np.argmax(np.where(ambiguous, np.abs(jump), -1.0))),
                            jump.shape)
    return n, (f"largest jump {float(jump[k, b]):+.3f} eV at k={int(k)} sorted band "
               f"{int(b) + 1}, E-mu={float(e_rel[k, b]):+.3f} eV; grid "
               f"[{float(omega_range[0]):+.2f}, {float(omega_range[-1]):+.2f}] eV, "
               f"growth window [{window[0]:+.2f}, {window[1]:+.2f}] eV")


def _sc_z_factors(
    inputs: SCInputs,
    state_out: SCState,
    e_output_kn_ev: np.ndarray,
) -> np.ndarray:
    """Return per-state Z for the exact dynamic Sigma built by one map (on-shell or grid)."""
    sigma = state_out.outputs.sigma_result
    if sigma.sigma_c_omega_kij_ry is not None:
        if sigma.omega_grid_ev is None:
            return np.ones_like(e_output_kn_ev, dtype=np.float64)
        from .eqp_bgw import compute_z_factor_from_omega_grid
        from .qsgw_utils import interp_sigma_diag_along_omega
        omega = np.asarray(sigma.omega_grid_ev, dtype=np.float64)
        e_eval = np.asarray(sigma.e_eval_ev, dtype=np.float64)
        _, z_factor = compute_z_factor_from_omega_grid(
            sigma_c_omega_diag_ev=None, omega_rel_ev=omega,
            e_dft_rel_ev=e_eval - float(sigma.efermi_dft_ev),
            interp=lambda e_kn: interp_sigma_diag_along_omega(
                sigma.sigma_c_omega_kij_ry, inputs.mesh_xy, omega, e_kn,
                band_axis=sigma.sigma_band_axis, scale=RYD_TO_EV),
        )
        return np.asarray(z_factor, dtype=np.float64)
    if sigma.sigma_c_on_shell_diag is None:
        return np.ones_like(e_output_kn_ev, dtype=np.float64)
    from .eqp_bgw import on_shell_z_factor
    return np.asarray(on_shell_z_factor(
        sigma.sigma_c_on_shell_diag, print_fn=inputs.print_fn,
        what=f"SC map {int(state_out.iteration)}"), dtype=np.float64)


def _dump_sc_rotation(
    inputs: SCInputs,
    state_out: SCState,
    *,
    call_index: int,
) -> str | None:
    """Persist the exact DFT→QP rotation consumed by one SC map.

    ``sigma_basis_U`` is already the loop-k-set rotation paired with this
    map's Sigma result.  The dump is opt-in through ``sc_dump_dir`` and is
    small for diagnostic windows.  Every rank joins the gather and the
    post-write barrier; only rank zero writes the ``.npy`` file.
    """
    dump_dir = inputs.config.sc.dump_dir
    if not dump_dir:
        return None

    from common.collectives import gather_to_host, rank0_transaction

    rotation = gather_to_host(state_out.outputs.sigma_basis_U)
    path = os.path.join(
        dump_dir, f"rotation_iter{int(call_index):04d}.npy")

    def _write_rotation():
        os.makedirs(dump_dir, exist_ok=True)
        np.save(path, np.asarray(rotation, dtype=np.complex128))

    rank0_transaction(
        path,
        stage=f"sc.rotation.{int(call_index):04d}.write",
        write=_write_rotation,
    )
    return path


def _dump_sc_sigma_lorentz(inputs: SCInputs, state_out: SCState,
                           *, call_index: int, role: str) -> None:
    """Persist the small sector matrices with their defining QP rotation."""
    if not inputs.config.debug.sigma_lorentz_debug_output:
        return
    result = state_out.outputs.sigma_result
    if result.sigma_lorentz_skij_ry is None:
        return
    from common.collectives import gather_to_host
    from file_io.sigma_output import write_sc_sigma_lorentz_h5

    parts = np.asarray(gather_to_host(result.sigma_lorentz_skij_ry)) * RYD_TO_EV
    rotation = np.asarray(gather_to_host(state_out.outputs.sigma_basis_U))
    kpoints = np.asarray(inputs.sym.unfolded_kpts)
    if inputs.kstar is not None and not inputs.kstar.is_identity:
        kpoints = np.asarray(gather_to_host(
            inputs.kstar.select(jnp.asarray(kpoints))))
    path = os.path.join(
        inputs.input_dir, f"sigma_lorentz_iter{int(call_index):04d}.h5")
    write_sc_sigma_lorentz_h5(
        path, parts, rotation, kpoints, call_index=call_index, role=role,
        kset=result.kset, band_start_1based=int(inputs.band_slices.b0) + 1)
    _record_sc(inputs, f"  SC Lorentz matrices: {path} "
               "(CC, CT+TC, TT; input QP basis, eV)")


def _band_ranges(mask, *, band_offset: int) -> str:
    """Format bands selected at every k as compact 1-based ranges."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 2:
        mask = np.all(mask, axis=0)
    indices = np.flatnonzero(mask) + band_offset + 1
    if indices.size == 0:
        return "none"
    ranges = []
    start = previous = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value != previous + 1:
            ranges.append((start, previous))
            start = value
        previous = value
    ranges.append((start, previous))
    return ",".join(
        str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in ranges)


def _map_output_eigensystem(inputs, state_out):
    """``(E_ry, U, E_F)`` of one map's output H: its one eigensolve.

    Keeps ``U`` 2-D band-sharded ``P(None,'x','y')`` when divisible by the mesh
    so neither the identity readout (:func:`_sc_identity_for_call`) nor the warm
    seed (:func:`_write_sc_seed`) gathers full ``(nk, nb, nb)`` eigenvectors to
    host.
    """
    return final_qp_eigenstates(
        state_out, n_occ=int(inputs.meta.nelec), mesh_xy=inputs.mesh_xy,
        keep_sharded=True, config=inputs.config)


@jax.jit
def _masked_residual_mev(H_out, H_in, mask_kn):
    """``P (H_out - H_in) P`` in meV, ``P`` the per-k block of ``mask_kn``."""
    f = (H_out - H_in) * RYD_TO_EV * 1e3
    keep = mask_kn[:, :, None] & mask_kn[:, None, :]
    return jnp.where(keep, f, 0.0)


def _protected_residual_norms(H_out, H_in, mask_kn, eigvalsh_kshard):
    """``max_k ||P f_k P||_2`` and ``||P f P||_F`` in meV, ``f = F(H) - H``.

    Computed on device; only the two scalars reach the host.
    ``eigvalsh_kshard`` Hermitises ``P f P`` before it solves.
    """
    mask_arr = np.asarray(mask_kn, dtype=bool)
    sh = getattr(H_out, "sharding", None)
    if isinstance(sh, NamedSharding):
        mask_arr = device_put_process_local(
            mask_arr, NamedSharding(sh.mesh, P(None, None)))
    fp = _masked_residual_mev(H_out, H_in, mask_arr)
    spec = float(np.abs(np.asarray(eigvalsh_kshard(fp))).max())
    # k-sharded fp: the cross-rank part of the sum in rank order (placement-independent bits)
    frob = float(jnp.sqrt(ordered_sum(jnp.abs(fp) ** 2)))
    return spec, frob


def _sc_identity_for_call(inputs, state_out, e_input_ev, e_output_ev,
                          history, *, cutoff_ev, u_out):
    """Read a map's residual per QP state; retain only small host diagnostics.

    The reference is the first map OUTPUT. Its labels are the trusted DFT
    bands: at map 0 each trusted DFT band is assigned (by projector
    overlap from the DFT basis, including for a reordered warm seed) to the
    output column that carries it. Each map's INPUT is matched to those
    labels, and each input column is paired with the output column of the
    same sorted index, so a label only names a pair. Pairing input and output
    through the labels separately compared two different states when a
    hybridized state changed label (CrI3 24x24: 1.3 eV against a 6 meV
    sorted value); the sorted pair moves by at most max_k ||f_k||_2 (Weyl).
    Labels still select the trusted set: on Na (+15 eV top) the scissored
    Gamma triplet 11-13 lands below the protected doublet at sorted 9-11,
    so a sorted-band mask cut an exact multiplet (arms N1/N2, 2026-09-05).
    Every returned table is indexed by DFT band. ``u_out`` is the output's
    eigenvectors from :func:`_map_output_eigensystem`; the map's retained
    ``sigma_basis_U`` supplies its input eigenvectors. Neither eigenvectors
    nor assignments replace the Hamiltonian carry.
    """
    from common.collectives import gather_to_host
    from .sc_state_identity import (
        assign_qp_identity,
        assign_qp_identity_from_overlaps,
        sharded_tracked_overlaps,
        slice_tracked_columns_sharded,
    )

    partition = _partition_on_loop(_state_partition(state_out, inputs), inputs)
    protected = np.asarray(partition.protected_mask, dtype=bool)
    in_range = np.asarray(partition.in_range_mask, dtype=bool)
    mask = np.broadcast_to(protected | in_range, e_output_ev.shape)
    nb = e_output_ev.shape[1]
    u_in_raw = state_out.outputs.sigma_basis_U

    use_sharded = (
        isinstance(u_out, jax.Array)
        and isinstance(u_in_raw, jax.Array)
        and (_is_sharded_array(u_out) or _is_sharded_array(u_in_raw)
             or history.get("u_tracked") is not None)
    )
    if use_sharded:
        mesh_xy = inputs.mesh_xy
        if not history:
            cols_init = np.flatnonzero(np.any(mask, axis=0))
            if getattr(inputs, 'initial_state_role', 'dft_seed') in (
                    'external_qp_seed', 'external_qp_geometry_transfer'):
                ref_tracked = None
            else:
                ref_tracked = slice_tracked_columns_sharded(
                    u_in_raw, cols_init, mesh=mesh_xy, nb=nb)
            ov0 = sharded_tracked_overlaps(
                ref_tracked, u_out, cols_init, mesh=mesh_xy, nb=nb)
            slot, _ = assign_qp_identity_from_overlaps(ov0, cols_init, mask)
            labels = np.zeros(slot.shape, dtype=bool)
            labels[np.nonzero(mask)[0], slot[mask]] = True
            cols_tracked = np.flatnonzero(np.any(labels, axis=0))
            u_tracked = slice_tracked_columns_sharded(
                u_out, cols_tracked, mesh=mesh_xy, nb=nb)
            history.update(
                u=None, u_tracked=u_tracked, cols_tracked=cols_tracked,
                labels=labels, slot=slot, previous=None)
        slot = history['slot']
        found = slot >= 0
        rows = np.arange(slot.shape[0])[:, None]
        ov = sharded_tracked_overlaps(
            history['u_tracked'], u_in_raw, history['cols_tracked'],
            mesh=mesh_xy, nb=nb)
        in_index, weight = assign_qp_identity_from_overlaps(
            ov, history['cols_tracked'], history['labels'])
    else:
        mesh_xy = getattr(inputs, "mesh_xy", None)
        _guard_replicated_band_gather(u_out, mesh_xy, where="_sc_identity_for_call(u_out)")
        _guard_replicated_band_gather(u_in_raw, mesh_xy, where="_sc_identity_for_call(u_in)")
        u_out = np.asarray(gather_to_host(u_out) if isinstance(u_out, jax.Array) else u_out)
        u_in = np.asarray(gather_to_host(u_in_raw))
        u_in = u_in[:, :nb, :nb]
        u_out = u_out[:, :nb, :nb]
        if not history:
            reference_u = u_in
            if getattr(inputs, 'initial_state_role', 'dft_seed') in (
                    'external_qp_seed', 'external_qp_geometry_transfer'):
                # A warm seed may already reorder the protected DFT identities.
                # Its sorted columns cannot label the frozen partition.
                reference_u = np.broadcast_to(np.eye(nb), u_in.shape)
            # DFT band -> map-0 output column; trusted bands first.
            slot, _ = assign_qp_identity(
                reference_u, u_out, np.ones(mask.shape, dtype=bool), priority_mask=mask)
            labels = np.zeros(slot.shape, dtype=bool)
            labels[np.nonzero(mask)[0], slot[mask]] = True
            history.update(u=u_out.copy(), labels=labels, slot=slot, previous=None)
        slot = history['slot']
        found = slot >= 0
        rows = np.arange(slot.shape[0])[:, None]
        in_index, weight = assign_qp_identity(
            history['u'], u_in, np.ones(mask.shape, dtype=bool),
            priority_mask=history['labels'])
    # label-indexed (map-0 output column) -> DFT-band-indexed
    col = np.where(found, in_index[rows, np.where(found, slot, 0)], -1)
    weight = np.where(found, weight[rows, np.where(found, slot, 0)], np.nan)
    if (col[mask] < 0).any():
        raise ValueError("SC identity: a trusted DFT band has no input column")
    # THE CRITERION: each trusted label's input column against the output
    # column of the same sorted index, unaveraged.  Sorted energies do not
    # depend on the basis inside an exact multiplet, and a mean over a
    # block the map splits would hide the change of its splitting.
    in_e = np.take_along_axis(e_input_ev, np.maximum(col, 0), axis=1)
    out_e = np.take_along_axis(e_output_ev, np.maximum(col, 0), axis=1)
    verdict = protected_band_convergence(
        np.where(mask, out_e, e_output_ev), np.where(mask, in_e, e_input_ev),
        protected, in_range, cutoff_ev)
    previous = history['previous']
    motion = (np.full(out_e.shape, np.nan) if previous is None else out_e - previous)
    history['previous'] = out_e.copy()
    reassigned = np.sum(mask & (col != np.arange(nb)[None, :]), axis=1)
    worst_k = int(np.argmax(reassigned))
    info = dict(input_indices=np.where(mask, col, -1),
                input_ev=np.where(mask, in_e, np.nan),
                output_ev=np.where(mask, out_e, np.nan),
                residual_ev=np.where(mask, out_e - in_e, np.nan),
                motion_ev=np.where(mask, motion, np.nan),
                weight=np.where(mask, weight, np.nan))
    state_out = replace(state_out, outputs=replace(state_out.outputs, identity=info))
    _record_sc(inputs,
        f'SC identity: max |dE| = {verdict.max_abs_ev:.9e} eV, input and '
        f'output paired by sorted index ({int(reassigned[worst_k])} '
        f'reassignments at k={worst_k}; total={int(reassigned.sum())})')
    return verdict, state_out


def _sc_map_gain_for_call(
    inputs: SCInputs,
    state_out: SCState,
    e_input_ev: np.ndarray,
    previous: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[SCMapGain | None, tuple[np.ndarray, np.ndarray] | None]:
    """Measure one adjacent-map gain and retain its small host inputs."""
    sigma_result = getattr(state_out.outputs, "sigma_result", None)
    sigma_on_shell = getattr(
        sigma_result, "sigma_c_at_dft_diag_ev", None)
    # Static self-consistent modes have no dynamic Sigma-c table.  Preserve
    # their historical path; this diagnostic is defined for the dynamic
    # QSGW maps.
    if sigma_on_shell is None:
        return None, None
    e_now = np.asarray(e_input_ev, dtype=np.float64)
    sigma_now = np.asarray(sigma_on_shell, dtype=np.complex128)
    if e_now.shape != sigma_now.shape:
        raise ValueError(
            "SC map gain: retained E and Sigma tables must already share "
            f"the loop k-set and band window, got E={e_now.shape}, "
            f"Sigma={sigma_now.shape}")
    # Adjacent inputs pair by sorted index, as the criterion pairs a map's
    # input and output: a label pairing swaps hybridized states.
    current = (e_now.copy(), sigma_now.copy())
    if previous is None:
        return None, current
    partition = _partition_on_loop(_state_partition(state_out, inputs), inputs)
    non_scissored = (
        np.asarray(partition.protected_mask, dtype=bool)
        | np.asarray(partition.in_range_mask, dtype=bool))
    diagnostic = measure_sc_map_gain(
        current[0], current[1], previous[0], previous[1], non_scissored,
        band_offset=int(inputs.band_slices.sigma.start))
    return diagnostic, current


def _process_memory_receipt() -> str:
    """Per-map host-memory receipt for the SC loop.

    The FFI reports this process's instantaneous live context count and the
    sum of those contexts' staging capacities as ``live_ctxs`` and
    ``staging_kB``.  A sequence of samples can locate a trend but does not by
    itself identify a leak or its allocator.  ``VmLck`` cannot measure CUDA
    pinned staging — it counts mlock(2), and CUDA pinned
    ``cudaMallocHost`` memory is driver-managed and reads 0 kB even in a
    process certainly holding staging buffers (measured 2026-09-20), so it
    stays only as a separate process snapshot.  ``VmRSS``/``VmHWM`` and the
    descriptor counts are likewise process-level observations: an ``.h5``
    descriptor is not a phdf5 context, and flat descriptors beside rising RSS
    do not establish fragmentation.  The measured failure this exists for:
    map 6 of run 14c failed a 2 MiB ``cudaMallocHost`` read-staging allocation
    while RSS was 10.4 GiB of a 256 GiB node.
    """
    import os
    fields = {}
    try:
        with open("/proc/self/status", "r") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("VmLck", "VmRSS", "VmHWM", "VmSize"):
                    fields[key] = rest.strip()
        fds = os.listdir("/proc/self/fd")
        nfd = len(fds)
        # Count this process's descriptors whose resolved target names an HDF5
        # file.  This includes owners other than phdf5 and is deliberately
        # reported separately from the native registry's exact live_ctxs.
        nh5 = 0
        for fd in fds:
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                continue
            if target.endswith(".h5") or ".h5" in target:
                nh5 += 1
    except OSError:
        return "unavailable (no procfs)"
    staged = "staging=unavailable"
    try:
        from ffi.io import staging_totals
        totals = staging_totals()
        if totals is not None:
            staged = (f"live_ctxs={totals[0]} "
                      f"staging_kB={totals[1] / 1024.0:.0f}")
    except Exception as exc:  # a partial FFI build must not break the receipt
        staged = f"staging=error:{type(exc).__name__}"
    return (f"VmLck={fields.get('VmLck', '?')} VmRSS={fields.get('VmRSS', '?')} "
            f"VmHWM={fields.get('VmHWM', '?')} open_fds={nfd} open_h5={nh5} "
            f"{staged}")


def _sc_loop_to_file_wedge(inputs: SCInputs, state_out: SCState):
    """The loop k-set -> WFN file wedge, through the symmetry service."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import (
        reduce_full_bz_to_file_wedge, unfold_star_wedge_to_full_bz)

    def to_file_wedge(a):
        table = np.asarray(a)
        if state_out.outputs.sigma_result.kset == SIGMA_KSET_STAR_WEDGE:
            table = unfold_star_wedge_to_full_bz(inputs.sym, table)
        return np.asarray(
            reduce_full_bz_to_file_wedge(inputs.wfn.symmetry(), table),
            dtype=np.float64)
    return to_file_wedge


def _sc_eqp_file_rows(inputs: SCInputs, state_out: SCState, e_output_kn_ev):
    """``(k, E_DFT, E_QP)`` of an SC eqp table on the WFN file wedge, eV.

    The one conversion behind every SC eqp file: the per-map snapshots and
    the run's ``eqp0.dat``/``eqp1.dat``, so the final files are the accepted
    snapshot's rows bit for bit.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import reduce_full_bz_to_file_wedge

    def to_file_wedge(a):
        return np.asarray(
            reduce_full_bz_to_file_wedge(inputs.wfn.symmetry(), np.asarray(a)),
            dtype=np.float64)

    kpoints = to_file_wedge(
        np.asarray(inputs.sym.unfolded_kpts, dtype=np.float64))
    e_dft = to_file_wedge(
        np.asarray(inputs.e_dft_active_kn_ry, dtype=np.float64) * RYD_TO_EV)
    e_output = _sc_loop_to_file_wedge(inputs, state_out)(e_output_kn_ev)
    return kpoints, e_dft, e_output


def _write_sc_result_eqp(inputs: SCInputs, state_final: SCState, *,
                         call_index: int, eqp_paths) -> None:
    """Write an SC run's ``eqp0.dat`` and ``eqp1.dat``: the SC eigenvalues.

    Both files hold the accepted map's output, ``eigvalsh(F(H_in))`` with
    that map's tail scissor and semicore pin, which is the body of
    ``eqp0_iter{call_index:04d}.dat`` bit for bit (same rows, same writer).
    Band indices denote sorted eigenvalues, as in the snapshots.  There is
    no Z-linearization: at the fixed point the map output is the root of
    the QP equation.  Rank 0 writes; the arrays are replicated host data.
    """
    from common.collectives import process_rank
    from .eqp_bgw import write_bgw_eqp

    if process_rank() != 0:
        return
    if state_final.map_output_ev is None:
        raise RuntimeError(
            "GATE sc_result_eqp_missing_map_output: the accepted SC state "
            "carries no map-output spectrum; the SC eqp files have no source")
    kpoints, e_dft, e_qp = _sc_eqp_file_rows(
        inputs, state_final, state_final.map_output_ev)
    snapshot = f"eqp0_iter{int(call_index):04d}.dat"
    comments = (
        f"QSGW self-consistent eigenvalues: accepted SC map "
        f"{int(call_index):04d}, eigvalsh(F(H_in)) with its tail scissor and "
        f"semicore pin; body identical to {snapshot}",
        "eqp body band indices denote sorted eigenvalues; eqp0 and eqp1 are "
        "the same SC spectrum (no linearization at the fixed point)",
    )
    _t_sc_eqp = time.perf_counter()
    for path in eqp_paths:
        write_bgw_eqp(path, kpoints, e_dft, e_qp,
                      band_offset=int(inputs.band_slices.sigma.start),
                      nspin=1, comments=comments)
    _record_sc(inputs, f"  SC eqp files: {', '.join(eqp_paths)} "
               f"(= {snapshot} body)")
    _sc_run().eqp_files = tuple(str(path) for path in eqp_paths)
    from common.production_report import emit_file_written as _emit_fw
    _sc_paths = [p for p in eqp_paths if p and os.path.isfile(p)]
    if _sc_paths:
        _emit_fw(
            ", ".join(os.path.basename(p) for p in _sc_paths),
            os.path.dirname(os.path.abspath(_sc_paths[0])) + os.sep,
            size_bytes=sum(os.path.getsize(p) for p in _sc_paths),
            elapsed_s=time.perf_counter() - _t_sc_eqp,
            details=(("source", f"accepted SC map {int(call_index):04d} (sorted QP eigenvalues)"),),
        )


def _write_sc_eqp_snapshot(
    inputs: SCInputs,
    state_out: SCState,
    e_output_kn_ev: np.ndarray,
    *,
    call_index: int,
    role: str,
    rms_ev: float,
    rms2_ev: float,
    prev_output_role: str,
    verdict: ConvergenceVerdict,
    map_gain: SCMapGain | None,
    output_eigensystem,
) -> str | None:
    """Write one small BGW-shaped record of a completed SC map call.

    ``verdict`` is the convergence criterion (F(H_in) vs H_in over non-scissored
    bands); ``rms_ev``/``rms2_ev`` are all-band map-call diagnostics stamped
    with ``prev_output_role``.  Loop rows on the star wedge are unfolded to full
    BZ and reduced to the WFN file wedge via the symmetry service.
    """
    from common.collectives import process_rank
    from .eqp_bgw import write_bgw_eqp

    # Run collective empty/non-finite refusals BEFORE the rank-0 gate so every
    # rank raises together rather than deadlocking at the next collective.
    e_output = np.asarray(e_output_kn_ev, dtype=np.float64)
    _refuse_empty_map_output(e_output, call_index=call_index, role=role)
    from common import sanity
    sanity.refuse_nonfinite(
        f"SC map output E (call {int(call_index)}, role {role})", e_output,
        print_fn=inputs.print_fn,
        detail="this is the column the eqp snapshot reports as the map "
               "output, and its RMS stamp is the convergence criterion.")

    rotation_path = _dump_sc_rotation(
        inputs, state_out, call_index=call_index)
    _dump_sc_sigma_lorentz(
        inputs, state_out, call_index=call_index, role=role)

    if role != "trial" and not verdict.converged:
        _write_sc_seed(inputs, state_out, eigensystem=output_eigensystem)

    if process_rank() != 0:
        return None

    _loop_to_file_wedge = _sc_loop_to_file_wedge(inputs, state_out)
    kpoints, e_dft, e_output = _sc_eqp_file_rows(inputs, state_out, e_output)

    snapshot_partition = _partition_on_loop(
        _state_partition(state_out, inputs), inputs)
    band_offset = int(inputs.band_slices.sigma.start)
    tail_start = int(inputs.band_slices.sigma.stop)
    tail_stop = int(inputs.meta.b_id_4_user) - band_offset

    tail_fit = state_out.outputs.tail_scissor_fit
    comments = [
        f"SC map={int(call_index):04d} role={role}; columns are "
        "E_DFT reference and eigvalsh(F(H_in)) map output",
        # THE CRITERION, FIRST, AND NAMED AS SUCH.  Output against this
        # call's OWN input, over the non-scissored set: the pair the driver
        # stops on.  It is stamped max-abs-first because max-abs is the
        # test and the RMS is 2.6x smaller on a real run.
        f"map_fixedpoint_max_abs_dE_protected_ev="
        f"{float(verdict.max_abs_ev):.9e}; "
        f"map_fixedpoint_RMS_dE_protected_ev="
        f"{float(verdict.rms_protected_ev):.9e}; "
        f"n_protected={int(verdict.n_protected)} of {int(verdict.n_total)}; "
        f"cutoff_ev={float(verdict.cutoff_ev):.9e}; "
        f"converged={bool(verdict.converged)} "
        "(THIS is the convergence criterion: F(H_in) against H_in)",
        f"map_output_RMS_dE_prev_output={float(rms_ev):.9e} eV "
        f"(prev call role={prev_output_role}); "
        f"map_output_RMS_dE_two_calls={float(rms2_ev):.9e} eV; "
        "these are map-call diagnostics over ALL active bands, not "
        "accepted-iterate residuals — a trial neighbour understates them",
        "eqp body band indices denote sorted eigenvalues",
        (f"sum_band_tail=[{tail_start + band_offset + 1},"
         f"{tail_stop + band_offset}] 1-based; shared_input_tail_scissor="
         + ("none (DFT energies)" if tail_fit is None else
            f"E_QP={tail_fit.alpha_c:+.10e}*E_DFT"
            f"{tail_fit.beta_c_ev:+.10e} eV; "
            f"n={tail_fit.n_fit_c}, w={tail_fit.w_fit_c:.0f}, "
            f"rmse={tail_fit.rmse_c_ev:.10e} eV")),
    ]
    if map_gain is not None:
        comments.insert(2, map_gain.stamp())
    identity = getattr(state_out.outputs, 'identity', None)
    if identity is not None:
        tables = {key: _loop_to_file_wedge(identity[key]) for key in
                  ('input_indices', 'input_ev', 'output_ev', 'residual_ev',
                   'motion_ev', 'weight')}
        comments.append('SC_identity refers to eqp0 map output; labels are '
                        'the trusted DFT bands, matched at map 0 to the output '
                        'columns that carry them; input and output share the '
                        'sorted column; k_file_0based indexes the k block, '
                        'body columns remain ispin, iband, E_DFT, E_QP')
        protected_file = _loop_to_file_wedge(np.broadcast_to(
            np.asarray(snapshot_partition.protected_mask, bool),
            np.shape(state_out.H_qp_dft)[:2])).astype(bool)
        in_range_file = _loop_to_file_wedge(np.broadcast_to(
            np.asarray(snapshot_partition.in_range_mask, bool),
            np.shape(state_out.H_qp_dft)[:2])).astype(bool)
        for k, row in enumerate(tables['input_indices'].astype(int)):
            def mask_bands(mask):
                return ','.join(str(int(n) + band_offset + 1)
                                for n in np.flatnonzero(mask)) or 'none'
            comments.append(
                f'SC_partition k_file_0based={k} '
                f'protected_DFT_bands_1based={mask_bands(protected_file[k])} '
                f'in_range_DFT_bands_1based={mask_bands(in_range_file[k])} '
                f'scissored_DFT_bands_1based='
                f'{mask_bands(~(protected_file[k] | in_range_file[k]))}')
            # One row per label; the *_mean_ev keys keep the parsers' grammar.
            for label in np.flatnonzero(row >= 0):
                comments.append(
                    f'SC_identity k_file_0based={k} '
                    f'map0_bands_1based={label + band_offset + 1} '
                    f'input_sorted_bands_1based={row[label] + band_offset + 1} '
                    f'output_sorted_bands_1based={row[label] + band_offset + 1} '
                    f'E_input_mean_ev={tables["input_ev"][k, label]:.12e} '
                    f'E_output_mean_ev={tables["output_ev"][k, label]:.12e} '
                    f'residual_ev={tables["residual_ev"][k, label]:.12e} '
                    f'motion_ev={tables["motion_ev"][k, label]:.12e} '
                    f'projector_weight={tables["weight"][k, label]:.12e}')
    comments = tuple(comments)
    path = os.path.join(
        inputs.input_dir, f"eqp0_iter{int(call_index):04d}.dat")
    write_bgw_eqp(
        path, kpoints, e_dft, e_output,
        band_offset=band_offset, nspin=1, comments=comments,
    )

    n_occ = int(inputs.meta.nelec) - band_offset
    gap_ev = float(np.min(e_output[:, n_occ])
                   - np.max(e_output[:, n_occ - 1]))
    partition = _partition_on_loop(_state_partition(state_out, inputs), inputs)
    protected = np.asarray(partition.protected_mask, dtype=bool)
    in_range = np.asarray(partition.in_range_mask, dtype=bool)
    # Keep the established map-artifact line schema intact: the canonical
    # convergence parser keys the following verdict to this exact line.
    _record_sc(inputs, f"  SC map energies: {path}")
    if rotation_path is not None:
        _record_sc(inputs, f"  SC map rotation: {rotation_path}")
    if map_gain is not None:
        _record_sc(inputs, map_gain.summary())
    iteration_line = (
        f"    SC iteration: call={int(call_index):04d} role={role} "
        f"gap={gap_ev:.9f} eV max|dE|={float(verdict.max_abs_ev):.9e} eV "
        f"active={band_offset + 1}-{band_offset + e_output.shape[1]} "
        f"protected={_band_ranges(protected, band_offset=band_offset)} "
        f"in_range={_band_ranges(in_range, band_offset=band_offset)}")
    # The map's rows in the main log, then the harness's verbatim line.
    facts = _sc_run().map(int(call_index))
    facts.role = str(role)
    facts.max_abs_ev = float(verdict.max_abs_ev)
    facts.worst_k, facts.worst_band = int(verdict.worst_k), int(verdict.worst_band)
    facts.cutoff_ev = float(verdict.cutoff_ev)
    facts.rms_ev = float(verdict.rms_protected_ev)
    facts.n_bands = int(verdict.n_protected)
    facts.converged, facts.stalled = bool(verdict.converged), bool(verdict.stalled)
    facts.gap_ev = gap_ev
    facts.metal = str(getattr(inputs, "material_class", "")) == "metal"
    if facts.metal and state_out.occupation_state is not None:
        _mu_now = float(state_out.occupation_state.mu_ry) * RYD_TO_EV
        facts.mu_ev = _mu_now
        _prev_maps = [m for m in _sc_run().maps if m.call < int(call_index) and m.mu_ev is not None]
        if _prev_maps:
            facts.dmu_ev = _mu_now - float(_prev_maps[-1].mu_ev)
    if verdict.edge_ambiguous:
        facts.changes["edge"] = (f"fixed point not unique: {int(verdict.edge_ambiguous)} "
                                 "states at a Sigma-grid edge")
        log.warning(
            f"SC map {int(call_index)}: {int(verdict.edge_ambiguous)} state(s) lie at a Sigma-grid edge",
            extra=message("sc_grid_edge_ambiguous", kind="NOTE",
                          fix="widen sigma_omega_min_ev / sigma_omega_max_ev"),
        )
    if tail_fit is not None:
        facts.tail_scissor_summary = (
            f"beta = {float(tail_fit.beta_c_ev):+.3f} eV "
            f"(alpha = {float(tail_fit.alpha_c):.3f}, {int(tail_fit.n_fit_c)} bands, "
            f"RMSE {float(tail_fit.rmse_c_ev) * 1e3:.1f} meV)"
        )
    if map_gain is not None and np.isfinite(float(map_gain.gain)):
        facts.map_gain = float(map_gain.gain)
    sc_report.emit_rows(sc_report.map_result_rows(facts))
    sc_report.record_map(facts)
    _report_sc(inputs, iteration_line)
    memory = _process_memory_receipt()
    log.debug(f"    SC memory: {memory}",
              extra=record("sc.memory", call=int(call_index), receipt=memory))
    return path


def _write_sc_seed(inputs, state, *, eigensystem=None):
    """Publish a compact warm seed; accelerator history is deliberately absent.

    ``eigensystem`` is the map's :func:`_map_output_eigensystem` when the
    loop already holds it; the writer diagonalises otherwise.
    """
    from common.collectives import rank0_transaction
    from file_io.paths import SIGMA_MNK_FILENAME
    from file_io.qp_wfn import QP_ROTATIONS_GROUP
    from .restart_state import resolve_sc_seed_dir
    path = resolve_sc_seed_dir(inputs.input_dir, for_write=True)
    rank0_transaction(path, stage="sc_seed_directory",
                      write=lambda: os.makedirs(path, exist_ok=True))
    seed_h5 = os.path.join(path, SIGMA_MNK_FILENAME)
    dump_qp_wfn_artifacts(
        state, n_occ=int(inputs.meta.nelec), mesh_xy=inputs.mesh_xy,
        kstar=inputs.kstar, state_on_ibz=inputs.kstar is not None,
        wfn=inputs.wfn, sym=inputs.sym, band_slices=inputs.band_slices,
        kgrid=inputs.meta.kgrid, logical_band_stop=int(inputs.meta.b_id_4_user),
        output_dir=path, sigma_h5_path=seed_h5, replace_existing=True,
        qp_rotations_k_storage=inputs.config.qp_rotations_k_storage,
        write_wfn_h5=False, print_fn=inputs.print_fn,
        clamp_tol=float(inputs.config.occupation_clamp_tol),
        eigensystem=eigensystem,
        config=inputs.config)
    _record_sc(inputs, f"  SC warm seed: {seed_h5} (/{QP_ROTATIONS_GROUP}); "
               "map output, not a convergence receipt or accelerator checkpoint")


SC_CHECKPOINT = "sc_checkpoint.h5"


def _held_session(session):
    """The SC session without its fitted rules: what a checkpoint keeps.

    No quadrature rule is stored (TASTE 70).  Each held Sigma window keeps its
    certificate boxes, counters and the box its rule was built on
    (``held_rule``), from which a resumed process rebuilds that rule cold
    (``sigma_box_plan._fit_fixed_sc_rules``); the chi response plan is
    dropped and planned cold.  The omega grid, windows, supports, line sites
    and K/rank/carrier capacities stay.
    """
    def held(entry):  # a window absent since a resume still holds its box only
        fit = entry.get("fit")
        if fit is None:
            return dict(entry)
        return dict({k: v for k, v in entry.items() if k != "fit"}, held_rule=dict(
            rule_box=tuple(fit["rule_box"]), analytic_line=bool(fit.get("analytic_line")),
            node_digest=fit["node_digest"]))

    def strip(d, parent=None):
        out = {}
        for key, value in d.items():
            if key == "rules" and isinstance(value, dict):
                out[key] = {name: held(entry) for name, entry in value.items()}
            elif key == "matsubara" or (parent == "chi" and key == "frequency"):
                continue
            else:
                out[key] = strip(value, key) if isinstance(value, dict) else value
        return out
    return strip(session)


def _seed_sha256(path):
    """SHA-256 of a warm seed file, read on rank 0 and agreed by every rank."""
    import hashlib
    from common.collectives import rank0_transaction

    def digest():
        sha = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                sha.update(block)
        return sha.hexdigest()
    return rank0_transaction(path, stage="sc.seed_digest", write=digest, return_value=True)


@_functools.lru_cache(maxsize=16)
def _fit_band_carrier_fn(ndim: int, nb: int, nb_pad: int, sharding):
    pad = [(0, 0)] * (ndim - 2) + [(0, nb_pad - nb)] * 2

    def _fit(v):
        return jnp.pad(v[..., :nb, :nb], pad)

    return jax.jit(_fit, out_shardings=sharding)


def _fit_band_carrier(a, nb, nb_pad, sharding):
    """``a`` on the (nb_pad, nb_pad) band carrier of its last two axes.

    A checkpoint read on another mesh arrives padded to that mesh's divisors,
    possibly to a different extent per axis; slice to the logical ``nb`` and
    pad with zeros, which the carrier's pad zone holds anyway.
    """
    if tuple(a.shape[-2:]) == (nb_pad, nb_pad):
        return a
    return _fit_band_carrier_fn(int(a.ndim), int(nb), int(nb_pad), sharding)(a)


def retire_sc_checkpoint(input_dir):
    """Delete this run's checkpoint once its converged terminal files exist."""
    from file_io.sigma_checkpoint import discard_sigma_checkpoint
    discard_sigma_checkpoint(os.path.join(input_dir, "tmp", "sc_seed", SC_CHECKPOINT))
    discard_sigma_checkpoint(os.path.join(input_dir, "sc_seed", SC_CHECKPOINT))


def _sc_checkpoint_identity(inputs, shape, history_depth):
    """What a checkpoint must share with this run: deck, WFN, carry, depth, carrier.

    The deck digest drops comments, blank lines, the lines a leg
    rewrites (``restart``, ``sc_initial_qp_rotations_file``,
    ``sc_initial_qp_wfn_file``) and the stop
    rule (``sc_max_iter``, ``sc_tol_ev``) — in both INI and TOML ``[gw.sc]``
    spellings — which a continuation may change.
    Each line is read as the deck parser reads it (``=`` or ``:``, the key
    lower-cased, ``#`` comments dropped), so its spelling does not count.
    """
    import hashlib
    import re
    from common.parallel_transport import fingerprint_from_binding, wfn_fingerprint
    lines = []
    if inputs.config.input_file:
        with open(inputs.config.input_file) as fh:
            for raw in fh:
                line = raw.split("#", 1)[0].strip()
                pair = re.match(r"([^=:]*)[=:](.*)", line)
                key = (pair.group(1) if pair else line).strip().lower()
                if line and key not in (
                        "restart",
                        "sc_initial_qp_rotations_file",
                        "sc_initial_qp_wfn_file",
                        "sc_max_iter",
                        "sc_tol_ev",
                        "initial_qp_rotations_file",
                        "initial_qp_wfn_file",
                        "max_iter",
                        "tol_ev",
                ):
                    lines.append(f"{key}={pair.group(2).strip()}" if pair else line)
    wfn = (wfn_fingerprint(inputs.wfn) if inputs.wfn_fingerprint_binding is None
           else fingerprint_from_binding(inputs.wfn_fingerprint_binding, inputs.wfn))
    identity = dict(deck_sha256=hashlib.sha256("\n".join(lines).encode()).hexdigest(),
                    wfn=str(wfn), carry=[int(v) for v in shape],
                    history_depth=int(history_depth))
    _diag_id = getattr(getattr(inputs.config, "screening", None), "diagrams", None)
    _diag_str = str(getattr(_diag_id, "value", _diag_id or "w_rpa"))
    if _diag_str != "w_rpa":
        identity["screening_diagrams"] = _diag_str
    if inputs.config.bispinor:
        # A trajectory mapped on another four-current carrier does not continue.
        from common.four_current_model import resolve_four_current_representation
        identity["carrier"] = resolve_four_current_representation(
            True, inputs.config.bispinor_gw).charge_representation
        # Nor one mapped with other transverse terms or semicore treatment
        # (the deck digest misses an unnamed default that later changes).
        from .gw_config import bispinor_transverse_terms_stamp
        identity["transverse_terms"] = bispinor_transverse_terms_stamp(
            inputs.config)
    return identity


def _read_sc_checkpoint(state_init, inputs, history_depth, max_iter):
    """The checkpoint beside the deck's seed, if it continues this run, else None.

    Returns its path, commit and small state; the Anderson cubes are read
    later by the solver's loader (``_run_anderson``).
    """
    from file_io.sigma_checkpoint import SC_SCHEMA, read_sigma_checkpoint
    if getattr(inputs, "initial_state_role", "dft_seed") == "external_qp_geometry_transfer":
        log.info(
            "  SC resume: skipped sibling sc_checkpoint.h5 "
            "(cross-geometry transfer starts a fresh Anderson trajectory)"
        )
        return None
    if inputs.initial_seed_path is None:
        return None
    path = os.path.join(os.path.dirname(inputs.initial_seed_path), SC_CHECKPOINT)
    identity = _sc_checkpoint_identity(
        inputs, state_init.H_qp_dft.shape[:2], history_depth)
    found = read_sigma_checkpoint(
        path, identity=identity, mesh=inputs.mesh_xy, print_fn=inputs.print_fn,
        schema=SC_SCHEMA, discard=False, cubes=False)
    if found[0] is None:
        if found[1] != "absent":
            log.debug(f"  WARNING SC resume: {path} does not continue this "
                      f"run ({found[1]}; this deck digest {identity['deck_sha256'][:16]}); "
                      "new SC trajectory from the seed (remove the file to silence this)")
            log.warning(f"SC resume: {path} does not continue this run; a new SC "
                        "trajectory starts from the seed",
                        extra=message("sc_resume_mismatch",
                                      found=("checkpoint", str(found[1])),
                                      fix=f"remove {path} to silence this"))
        return None
    _, _, state, commit = found
    n = len(state["res"])
    if n > max_iter:
        raise ValueError(
            f"GATE sc_resume_budget: {path} continues at map {n}, past sc_max_iter = "
            f"{max_iter}; raise sc_max_iter to continue, or remove the file to start fresh")
    # The seed only triggers the resume; the trajectory continues from the
    # checkpoint's own map. After a budget's last map or a stall the warm seed
    # is one map newer than the checkpoint, so that map is evaluated again.
    seed = ("its own map-" f"{n - 1} seed" if state.get("seed_sha256") == _seed_sha256(
        inputs.initial_seed_path) else "a seed that is not its map output (unused)")
    _record_sc(inputs, f"  SC resume: continuing the Anderson trajectory at map {n} "
               f"from {path} beside {seed} (window {state['filled'] + 1}; Sigma rules "
               "re-fitted on their held boxes, chi rule planned cold)")
    sc_report.emit_row("SC resume", f"Anderson trajectory continues at map {n} from {path}")
    return dict(path=path, commit=commit, state=state)


def _clear_sc_eqp_snapshots(input_dir: str, *, print_fn=print) -> None:
    """Remove managed EQP and Lorentz map snapshots from an earlier run."""
    from .qsgw_utils import remove_managed

    removed = remove_managed(
        input_dir,
        r"(?:(?:eqp0|eqp1|z_factor)_iter[0-9]{4}\.dat|"
        r"sigma_lorentz_iter[0-9]{4}\.h5)\Z",
        barrier_tag="sc.eqp_snapshots.clear", print_fn=print_fn)
    if removed:
        log.debug(f"  SC map diagnostics: cleared {len(removed)} stale snapshots")


def _clear_sc_rotation_snapshots(
    dump_dir: str | None,
    *,
    print_fn=print,
) -> None:
    """Remove only rotation snapshots managed by ``sc_dump_dir``."""
    if not dump_dir:
        return
    from .qsgw_utils import remove_managed

    removed = remove_managed(
        dump_dir, r"rotation_iter[0-9]{4}\.npy\Z",
        barrier_tag="sc.rotation_snapshots.clear", print_fn=print_fn)
    if removed:
        log.debug(f"  SC map rotations: cleared {len(removed)} stale snapshots")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _eval_map_spectrum(inputs: SCInputs, state_out: SCState, H_in, eigvalsh_kshard):
    """Extract input/output eV spectra for a completed map call (reusing eighs)."""
    e_in_ev = (
        np.asarray(state_out.input_eigvals_ry, dtype=np.float64) * RYD_TO_EV
        if state_out.input_eigvals_ry is not None
        else np.asarray(eigvalsh_kshard(H_in)) * RYD_TO_EV)
    out_eig = _map_output_eigensystem(inputs, state_out)
    e_new_ev = np.asarray(out_eig[0], dtype=np.float64) * RYD_TO_EV
    return e_in_ev, out_eig, e_new_ev


def run_self_consistency(
    state_init: SCState,
    inputs: SCInputs,
    *,
    max_iter: int = 1,
    tol_ev: float = 1.0e-4,
    history_depth: int = 20,
) -> tuple[SCState, list[float]]:
    """Iterate ``gw_iteration_map`` until ``max_iter`` or RMS ΔE < ``tol_ev``.

    The iteration carry holds only ``H_qp_dft``; convergence is judged
    on the **eigenvalues** of consecutive H matrices (recomputed each
    iteration via the same k-sharded eigvalsh kernel as the main map)
    so the carry never gets out of sync with a separately-tracked E.

    The accelerator is one-evaluation Anderson type II
    (:func:`mixing.acceleration.anderson_nojit`), the only one: a plain
    fixed point 2-cycles on dense band manifolds, whose Jacobian has
    cycle-direction eigenvalues of about -3 or below.

    Parameters
    ----------
    history_depth
        Anderson history depth. 20 by default: with fewer entries than the
        map has stiff directions Anderson stalls, and the conditioning
        filter makes depth cost memory only.

    Returns
    -------
    state_final
        Last :class:`SCState` produced.
    rms_history
        RMS ΔE_n (eV) at each iteration ≥ 1; empty list when
        ``max_iter == 1`` (one-shot G0W0).
    """
    print_fn = inputs.print_fn
    # A continuation keeps the earlier processes' map files.
    resume = (_read_sc_checkpoint(state_init, inputs, history_depth, max_iter)
              if max_iter > 1 else None)
    _, eigvalsh_kshard = _kshard_eigh_kernels(inputs.mesh_xy)
    # E-history dump dir from config.sc (input key sc_dump_dir).
    _dump_dir = inputs.config.sc.dump_dir
    if resume is None:
        _clear_sc_eqp_snapshots(inputs.input_dir, print_fn=print_fn)
        _clear_sc_rotation_snapshots(_dump_dir, print_fn=print_fn)

    # One-shot fast path: no acceleration needed.
    if max_iter == 1:
        state_new = gw_iteration_map(state_init, inputs)
        e_initial_ev, out_eig, e_new_ev = _eval_map_spectrum(
            inputs, state_new, state_init.H_qp_dft, eigvalsh_kshard)
        rms = float(np.sqrt(np.mean((e_new_ev - e_initial_ev) ** 2)))
        verdict, state_new = _sc_identity_for_call(
            inputs, state_new, e_initial_ev, e_new_ev, {}, cutoff_ev=tol_ev,
            u_out=out_eig[1])
        state_new = replace(state_new, convergence_verdict=verdict,
                            map_output_ev=e_new_ev)
        _write_sc_eqp_snapshot(
            inputs, state_new, e_new_ev,
            call_index=0, role="one_shot", rms_ev=rms, rms2_ev=float("nan"),
            prev_output_role=getattr(inputs, "initial_state_role", "dft_seed"),
            verdict=verdict, map_gain=None, output_eigensystem=out_eig)
        _record_sc_verdict(inputs, verdict)
        return state_new, []

    return _run_anderson(
        state_init, inputs,
        max_iter=max_iter, tol_ev=tol_ev,
        history_depth=history_depth,
        eigvalsh_kshard=eigvalsh_kshard,
        print_fn=print_fn,
        dump_dir=_dump_dir,
        resume=resume,
    )


def _run_anderson(
    state_init: SCState, inputs: SCInputs, *,
    max_iter: int, tol_ev: float, history_depth: int,
    eigvalsh_kshard, print_fn, dump_dir, resume=None,
) -> tuple[SCState, list[float]]:
    """One-evaluation Anderson (Pulay) accelerated QSGW fixed point.

    Wraps :func:`mixing.acceleration.anderson_nojit` around the iteration
    map: ONE ``gw_iteration_map`` call per iteration, at the extrapolated
    point, and every evaluated (H, F(H) - H) pair enters the history.  This
    replaced rCROP (2026-09-24), which evaluated the map twice per iteration
    -- a probe at x + f and a real-residual re-evaluation at the optimal
    point that, for an affine map, returns exactly the residual the linear
    model already predicts (Wan & Miedlar 2024).  ``max_iter`` is the number
    of accelerated evaluations after map 0.

    The map is a pure function of H (bitwise re-evaluation, claim 2678), so
    every pair is valid secant data.  A discrete map event (a Sigma rule
    rebuild or sampled-grid growth, read from
    ``inputs.fixed_quadrature_session``) is logged but does not restart the
    history: early maps grow the grid on every call, and restarting there
    reduced the method to divergent Picard steps.

    THE STOP RULES.  CONVERGED when the criterion (max|dE| over the
    non-scissored identities, F(H) against H) is below ``tol_ev``.
    STALLED -- never reported as converged -- when the label-free residual
    max_k ||P f_k P||_2 (P = the metric block; it bounds every sorted
    eigenvalue residual by Weyl and also sees eigenvector error) has not
    improved by 10% over the last 12 evaluations.  With a converging
    accelerator the residual falls well over 10% per map (CrI3: 12 maps
    take it through five decades); a 12-map plateau is a map the
    accelerator cannot reduce further (TaAs 4^3 with its Sigma rules
    rebuilt every few maps: identical residuals at calls 8 and 9).  Both
    numbers are fixed, not deck keys, and independent of the history depth.

    RESIDENCY BUDGET.  The solver holds 2(m+1) copies of the carry (history
    plus the newest pair) and a transient window of the same size.  One copy
    is nk*nb^2*16 B: 21 MB on CrI3 8x8 (144 bands), 33 MB on VI3 12x12 (120
    bands), 9.22 GB at nk=144, nb=2000, where m = 20 is 387 GB global,
    3.9 GB per rank at P100.  Entries keep the
    carry's (nk, nb, nb) shape at ``qsgw_density.band_rotation_spec`` --
    bra band on 'x', ket band on 'y', k replicated -- stacked on a LEADING
    history axis that is never sharded.  ``nk`` is the loop's k-set.

    The accelerator's only collective is one (m+1, m+1) Gram; the update is
    an elementwise combination over the history axis.  The seam here is
    not free: ``gw_iteration_map`` needs a REPLICATED carry, so
    ``residual_fn`` gathers one (nk, nb, nb) per call and reshards the
    residual back.
    """
    from mixing.acceleration import AndersonState, anderson_nojit
    from .scissor import k_star_weights

    H0 = state_init.H_qp_dft
    nk, nb, _ = H0.shape
    # Anderson forms the Gram AFTER multiplying residuals by its metric.
    # sqrt(star size) therefore gives the same sum as the full uniform
    # k grid. A common normalization cancels from the least-squares solve;
    # keeping the full-grid weight at one preserves that arm's arithmetic.
    metric_k = np.sqrt(k_star_weights(_kstar(inputs)))[:, None, None]
    n_elem = nk * nb * nb
    mesh = inputs.mesh_xy
    log.info(
        f"  SC Anderson (one map per iteration): history_depth={history_depth}, "
        f"max_iter={max_iter}, tol={tol_ev:.1e} eV")
    # Zero-pad both band axes to a common band_rotation_spec divisor so the
    # carry stays 2-D sharded square for every nb (zero pad for divisible nb;
    # pad modes stay strictly 0.0 and are stripped before gw_iteration_map).
    from runtime.padding import padded_axis

    spec = _band_rotation_spec()
    px, py = (int(mesh.shape[a]) for a in mesh.axis_names)
    # From the SPEC, not from px and py directly.  A band axis the spec
    # replicates needs no pad at all, and ``spec_divisor`` is the single
    # place that mapping lives (``runtime.padding``); re-deriving it from
    # the mesh here is how the loader and the sweep would drift apart.
    # ONE extent for BOTH axes, so the carry stays square — the residual is
    # H_out − H_in and the re-Hermitisation below both need that.
    band_axis = padded_axis(
        nb, mesh, name="SC history band carrier",
        specs=((spec, 1), (spec, 2)))
    band_div = band_axis.divisor
    nb_pad = band_axis.carrier

    entry_sh = NamedSharding(mesh, spec)
    x0 = _to_entry_sharded(H0, nb, nb_pad, entry_sh)
    # MEASURED, not derived from the shape and the mesh.  A
    # placement that fell back to replicated would print the full
    # size here, and that is the failure mode that would make this a
    # silent no-op.
    local_b = sum(sh.data.nbytes for sh in x0.addressable_shards)
    log.debug(
        f"  SC Anderson residency: carry {tuple(H0.shape)} (nk={nk} on the "
        f"loop's k-set), n={n_elem} logical, mesh {px}x{py}; bands "
        f"{nb}→{nb_pad} (band divisor {band_div}, "
        f"+{100.0 * ((float(nb_pad) / nb) ** 2 - 1.0):.2f}% elements); entry "
        f"{x0.nbytes / 2**20:.2f} MiB global / {local_b / 2**20:.2f} MiB "
        f"addressable here; history 2x{history_depth} entries = "
        f"{2.0 * history_depth * x0.nbytes / 2**30:.4f} GiB global / "
        f"{2.0 * history_depth * local_b / 2**30:.4f} GiB here")

    # 2-D BAND-SHARDED CARRY SEAM.  When nb_pad == nb (divisible band window,
    # e.g. nb = 10,000), H, delta_h, and Anderson history stay 2-D sharded at
    # P(None, 'x', 'y') end-to-end with zero gather->reshard ping-pong.
    from .qsgw_density import _hermitise_on_band_grid

    def _to_carry_herm(A):
        # Hermitise on the 2-D band grid via transpose_xy (zero all-gather)
        # before any logical slice; when nb_pad == nb this stays P(None,'x','y').
        H_h = _hermitise_on_band_grid(A, mesh)
        return H_h if nb_pad == nb else H_h[:, :nb, :nb]

    # Build the 2-D sharded Anderson metric on device from (nk,) weights and
    # (nk, nb_pad) mask (never allocating a 3-D host array, and updating only
    # when the active mask changes -> 0 H2D copies in steady state).
    rep1 = NamedSharding(mesh, P(None))
    rep2 = NamedSharding(mesh, P(None, None))
    metric_k_1d_dev = device_put_process_local(
        np.ascontiguousarray(metric_k.reshape(int(x0.shape[0])), dtype=np.float64),
        rep1,
    )

    @jax.jit(out_shardings=entry_sh)
    def _build_metric_sharded(w_k, mask_pad_kn):
        m_f = mask_pad_kn.astype(jnp.float64)
        return w_k[:, None, None] * (m_f[:, :, None] * m_f[:, None, :])

    _metric_dev: list = [None]
    _metric_mask_prev: list = [None]

    def _refresh_metric(mask_kn: np.ndarray) -> None:
        mask_b = np.ascontiguousarray(mask_kn, dtype=bool)
        if (_metric_mask_prev[0] is not None
                and np.array_equal(mask_b, _metric_mask_prev[0])):
            return
        _metric_mask_prev[0] = mask_b.copy()
        if nb_pad == nb:
            mask_pad = mask_b
        else:
            mask_pad = np.zeros((int(x0.shape[0]), nb_pad), dtype=bool)
            mask_pad[:, :nb] = mask_b
        _metric_dev[0] = _build_metric_sharded(
            metric_k_1d_dev, device_put_process_local(mask_pad, rep2))

    # Bookkeeping for per-iteration printing + final SCOutputs capture.
    # _e_history[0] is populated lazily from call 0's reused E_in (avoiding a
    # redundant pre-loop eigvalsh(H0) on both fresh and resumed runs).
    _e_history: list[np.ndarray] = []
    _last_outputs: list = [None]
    _last_input_H: list = [None]
    _last_verdict: list[ConvergenceVerdict | None] = [None]
    _occ_state: list = [state_init.occupation_state]
    _head_surface_weight: list = [state_init.head_surface_weight_kn]
    _tail_z: list = [state_init.tail_z_kn]
    _iter_idx = [0]
    rms_history: list[float] = []
    _partition: list[BandPartition | None] = [state_init.partition]
    _gain_previous: list[tuple[np.ndarray, np.ndarray] | None] = [None]
    _identity_history = {}
    _map_event: list = [False]
    _floor_history: list[float] = []

    def _event_key():
        """Discrete map-changing state: sampled grid, rule rebuild counts."""
        sess = inputs.fixed_quadrature_session
        if sess is None:
            return None
        counts = []

        def walk(d):
            for k in sorted(d, key=repr):
                v = d[k]
                if k in ("rebuild_count", "epoch", "material_class"):
                    counts.append((k, repr(v)))
                elif isinstance(v, dict):
                    walk(v)
        walk(sess)
        return (tuple(sess.get("omega_grid_ev", ())), tuple(counts))

    def residual_fn(H_in: jnp.ndarray) -> jnp.ndarray:
        # 2-D BAND-SHARDED IN, 2-D BAND-SHARDED CARRY, 2-D BAND-SHARDED OUT
        # when nb_pad == nb (zero gather->reshard ping-pong).
        H = _to_carry_herm(H_in)
        _last_input_H[0] = H
        # DROP ITERATION i-1's SigmaResult BEFORE BUILDING ITERATION i's.
        # ``gw_iteration_map`` reads ``state.iteration`` and
        # ``state.H_qp_dft`` and nothing else, so the previous result was
        # passed in and held in this cell for the whole call for no
        # reader.  Holding two generations of its Sigma was a doubling of
        # the SC path's Sigma memory.  Only the LAST one has a
        # consumer -- ``dump_sigma_omega_h5_final`` -- and it survives:
        # this cell is refilled below and the loop exits with it.
        _release_sc_outputs_screening(_last_outputs[0], v_q=inputs.V_q)
        _last_outputs[0] = None
        state_in = SCState(
            H_qp_dft=H,
            iteration=_iter_idx[0],
            partition=_partition[0],
            occupation_state=_occ_state[0],
            head_surface_weight_kn=_head_surface_weight[0],
            tail_z_kn=_tail_z[0],
        )
        _key_before = _event_key()
        state_out = gw_iteration_map(state_in, inputs)
        _map_event[0] = (_iter_idx[0] > 0 and _event_key() != _key_before)
        if _map_event[0]:
            _record_sc(inputs, f"    SC map event at call {_iter_idx[0]}: "
                               "sampled grid or Sigma rule set changed")
        E_in, _out_eig, E_new = _eval_map_spectrum(
            inputs, state_out, H, eigvalsh_kshard)
        if not _e_history:
            _e_history.append(E_in.copy())
        _last_outputs[0] = state_out.outputs
        _partition[0] = _state_partition(state_out, inputs)
        metric_partition = _partition_on_loop(_partition[0], inputs)
        metric_mask = np.broadcast_to(np.asarray(
            metric_partition.protected_mask | metric_partition.in_range_mask,
            dtype=bool), (int(x0.shape[0]), nb))
        _refresh_metric(metric_mask)
        _occ_state[0] = state_out.occupation_state
        _head_surface_weight[0] = state_out.head_surface_weight_kn
        _tail_z[0] = state_out.tail_z_kn
        # THE CRITERION: the fixed-point residual of THIS call, output
        # against that same call's input.  Not the difference between
        # successive accepted iterates -- under Anderson the accepted
        # iterate is a mixed combination of the history, so that
        # difference can be driven small by damping while F still has no
        # fixed point.  ||F(H) - H|| makes no reference to the iteration
        # that produced H, so the accelerator cannot flatter it.
        _verdict, state_out = _sc_identity_for_call(
            inputs, state_out, E_in, E_new, _identity_history, cutoff_ev=tol_ev,
            u_out=_out_eig[1])
        _n_edge, _edge_detail = _sc_edge_ambiguity(inputs, state_out)
        if _n_edge:
            _verdict = replace(_verdict, edge_ambiguous=_n_edge,
                               edge_ambiguous_detail=_edge_detail)
            _record_sc(inputs, f"    SC grid-edge ambiguity: {_n_edge} state(s) "
                               f"within the Sigma(E)/Sigma(0) jump; {_edge_detail}")
        _last_outputs[0] = state_out.outputs
        _last_verdict[0] = _verdict
        rms = float(np.sqrt(np.mean((E_new - _e_history[-1]) ** 2)))
        rms_history.append(rms)
        _e_history.append(E_new.copy())
        rms2 = (
            float(np.sqrt(np.mean((E_new - _e_history[-3]) ** 2)))
            if len(_e_history) >= 3 else float("nan"))
        log.info(
            f"  SC map call {len(rms_history)}: "
            f"RMS ΔE_{{k,k-1}} = {rms:.6f} eV, "
            f"ΔE_{{k,k-2}} = {rms2:.6f} eV"
        )
        call_index = _iter_idx[0]

        def _role_of(idx):
            return "initial" if idx == 0 else "accepted_input_map"

        role = _role_of(call_index)
        map_gain, _gain_previous[0] = _sc_map_gain_for_call(
            inputs, state_out, E_in, _gain_previous[0])
        _write_sc_eqp_snapshot(
            inputs, state_out, E_new,
            call_index=call_index, role=role, rms_ev=rms, rms2_ev=rms2,
            # NAMING THE PREVIOUS CALL'S ROLE IS THE FIX.  ``rms`` is
            # measured against ``_e_history[-1]``, i.e. the immediately
            # preceding MAP CALL, which under the retired rCROP alternated
            # trial and accepted.  A trial step sits near its accepted neighbour by
            # construction, so this pair understates the accepted-iterate
            # residual (measured ~19x on the 2026-08-14 MPA QSGW run).  The
            # criterion is stamped beside it from ``_verdict``.
            prev_output_role=(
                getattr(inputs, "initial_state_role", "dft_seed")
                if call_index == 0 else _role_of(call_index - 1)),
            verdict=_verdict,
            map_gain=map_gain,
            output_eigensystem=_out_eig,
        )
        _out_eig = None
        _record_sc_verdict(inputs, _verdict)
        # LABEL-FREE MATRIX RESIDUAL.  The per-k spectral norm bounds every
        # sorted-eigenvalue residual (Weyl) and also sees eigenvector
        # (off-diagonal) error, so identity relabelling of hybridized pairs
        # cannot move it; Frobenius is what the accelerator's Gram
        # minimizes.  Protected block = the metric mask.
        _spec, _frob = _protected_residual_norms(
            state_out.H_qp_dft, H, metric_mask, eigvalsh_kshard)
        log.info(f"    SC matrix residual: call={call_index} "
                 f"max_k ||f_k||_2 = {_spec:.6e} meV; ||f||_F = "
                 f"{_frob:.6e} meV (protected block)"
                 + ("; FLAG: max|dE| exceeds max_k ||f_k||_2, which bounds "
                    "every sorted pair of the full block (Weyl)"
                    if _verdict.max_abs_ev * 1e3 > 1.000001 * _spec else ""),
                 extra=record("sc.matrix_residual", call=int(call_index),
                              max_k_spectral_mev=_spec, frobenius_mev=_frob))
        _sc_run().map(int(call_index)).matrix_residual_mev = _spec
        if _verdict.max_abs_ev * 1e3 > 1.000001 * _spec:
            log.warning(
                f"SC map {int(call_index)}: max|dE| ({_verdict.max_abs_ev * 1e3:.3f} meV) "
                f"exceeds matrix residual max_k ||f_k||_2 ({_spec:.3f} meV, Weyl bound)",
                extra=message("sc_weyl_bound_exceeded"),
            )
        _iter_idx[0] += 1
        if call_index > 0:
            _floor_history.append(float(_spec))
        _stall_window = 12   # maps; fixed, not a deck key (see docstring)
        _stalled = (
            not _verdict.converged
            and len(_floor_history) > _stall_window
            and min(_floor_history[-_stall_window:])
            > 0.9 * min(_floor_history[:-_stall_window]))
        if _stalled:
            _verdict = replace(_verdict, stalled=True)
            _last_verdict[0] = _verdict
            _record_sc(inputs, f"    SC STALLED at floor: max_k ||P f_k P||_2 = "
                               f"{min(_floor_history):.6e} meV has not improved by 10% in "
                               f"{_stall_window} maps; NOT converged")
            log.warning(
                f"SC loop stalled at matrix residual floor {min(_floor_history):.3e} meV "
                f"over {_stall_window} maps",
                extra=message("sc_stalled_at_floor",
                              fix="check Sigma grid edges, broadening, or Anderson history depth"),
            )
        # Every call's input is an accelerated iterate, so this is the
        # residual AT the iterate the loop would return.
        if _verdict.converged or _stalled:
            raise _Converged(
                SCState(H_qp_dft=H,
                        iteration=_iter_idx[0],
                        partition=_state_partition(state_out, inputs),
                        occupation_state=state_out.occupation_state,
                        head_surface_weight_kn=state_out.head_surface_weight_kn,
                        outputs=state_out.outputs,
                        convergence_verdict=_verdict,
                        map_output_ev=E_new),
                _verdict)
        return _band_sharded_sub_to_entry(
            state_out.H_qp_dft, H, nb, nb_pad, entry_sh)

    # The accelerator has no stopping authority (``tol=0.0``): convergence is
    # decided solely by the exact L-infinity eigenvalue test inside residual_fn
    # (Weyl bounds |dlambda| <= ||dH||_2 <= ||dH||_F; never scale by sqrt(n_elem)).

    # Fit the partition's retained block with full-grid star multiplicity.
    _init_partition = _partition_on_loop(state_init.partition, inputs)
    _fit_mask = np.broadcast_to(
        np.asarray(_init_partition.protected_mask, bool)
        | np.asarray(_init_partition.in_range_mask, bool), (int(x0.shape[0]), nb))
    # Build the 2-D sharded metric on device once; _refresh_metric skips all
    # rebuilds/transfers whenever the active identity mask is unchanged.
    _refresh_metric(_fit_mask)
    log.debug(
        "  SC Anderson metric: full-grid star-weighted Gram over the per-k "
        "non-scissored DFT identity block; 2-D sharded on device, masks "
        "refreshed only on change, scissored rows follow the map")

    # THE CHECKPOINT (docs/self_consistency.md §8): after every unconverged
    # map, the solver state and this loop's carry, so a fresh process handed
    # the warm seed beside it continues this trajectory.
    checkpoint_identity = _sc_checkpoint_identity(inputs, (nk, nb), history_depth)

    from .restart_state import resolve_sc_seed_dir as _resolve_sc_seed_dir
    _sc_seed_dir = _resolve_sc_seed_dir(inputs.input_dir, for_write=True)
    checkpoint_path = os.path.join(_sc_seed_dir, SC_CHECKPOINT)

    def _checkpoint(acc):
        import pickle
        from file_io.sigma_checkpoint import (
            SC_SCHEMA, discard_sigma_checkpoint, write_sigma_checkpoint)
        n = len(acc.res) - 1
        cubes = dict(X=acc.X, F=acc.F, x=acc.x, f=acc.f)
        if acc.best is not None:  # outside the window: its own pair
            cubes.update(x_best=acc.best[0], f_best=acc.best[1])
        identity_state = dict(_identity_history)
        u_tracked = identity_state.pop("u_tracked", None)
        if u_tracked is not None:
            cubes["u_tracked"] = u_tracked
        from file_io.paths import resolve_qp_rotations_path
        _seed_digest_path = resolve_qp_rotations_path(_sc_seed_dir)
        state = dict(
            head=int(acc.head), filled=int(acc.filled),
            res=[float(r) for r in acc.res], fallback=bool(acc.fallback),
            tail_z=_tail_z[0], identity=identity_state,
            floor=list(_floor_history), e_history=list(_e_history),
            rms=list(rms_history), gain=_gain_previous[0],
            session=_held_session(inputs.fixed_quadrature_session),
            seed_sha256=_seed_sha256(_seed_digest_path))
        try:
            nbytes, seconds = write_sigma_checkpoint(
                checkpoint_path, identity=checkpoint_identity, cubes=cubes,
                mesh=inputs.mesh_xy, schema=SC_SCHEMA, state=state)
        except (OSError, RuntimeError, TypeError, ValueError, pickle.PickleError) as exc:
            # The previous map's checkpoint must not outlive this map.
            discard_sigma_checkpoint(checkpoint_path)
            log.warning(f"SC checkpoint: map {n} not written",
                        extra=message("sc_checkpoint_write_failed",
                                      found=("write error", f"{type(exc).__name__}: {exc}"),
                                      lines=("no checkpoint is left, so a later process "
                                             "starts from the warm seed alone",)))
            return
        _record_sc(inputs, f"  SC checkpoint: map {n} written "
                   f"({nbytes / 2**20:.1f} MiB in {seconds:.1f} s) to {checkpoint_path}")

    if resume is not None:
        st, path, commit = resume["state"], resume["path"], resume["commit"]
        resume = None
        _iter_idx[0] = len(st["res"])
        _tail_z[0] = st["tail_z"]
        _identity_history.update(st["identity"])
        _floor_history[:] = st["floor"]
        _e_history[:] = st["e_history"]
        rms_history[:] = st["rms"]
        _gain_previous[0] = st["gain"]
        inputs.fixed_quadrature_session.update(st["session"])
        head, filled, res, fallback = st["head"], st["filled"], tuple(st["res"]), st["fallback"]
        st = None

        def acc_resume():
            """The solver's window, read when it asks, so no caller keeps it."""
            from file_io.sigma_checkpoint import read_checkpoint_cubes
            cubes = read_checkpoint_cubes(path, commit=commit, mesh=mesh)
            if "u_tracked" in cubes:
                _identity_history["u_tracked"] = cubes.pop("u_tracked")

            def pin(name, sharding):
                return _fit_band_carrier(cubes.pop(name), nb, nb_pad, sharding)
            stack_sh = NamedSharding(mesh, P(None, *spec))
            best = ((pin("x_best", entry_sh), pin("f_best", entry_sh))
                    if "x_best" in cubes else None)
            return AndersonState(pin("X", stack_sh), pin("F", stack_sh), head, filled,
                                 pin("x", entry_sh), pin("f", entry_sh), best, res, fallback)
    else:
        acc_resume = None
    try:
        result = anderson_nojit(
            residual_fn,
            # THE CARRY ITSELF, not a flattened copy of it.
            x0,
            m=history_depth,
            maxit=max_iter,
            tol=0.0,   # the driver's criterion decides convergence, not ||f||
            print_fn=lambda line: _record_sc(inputs, line),
            entry_sharding=entry_sh,
            metric=lambda: _metric_dev[0],
            resume=acc_resume,
            on_eval=_checkpoint,
        )
    except _Converged as stop:
        # The criterion (or the stall rule) fired inside the map.  Return the accepted
        # map INPUT that met it, NOT F(input) and not rCROP's stale internal
        # x: only this input was accepted and evaluated with the SCOutputs
        # retained for the writers.  The pad-inertness check below reads the
        # final x, which this path never reaches -- say so rather than
        # skip it silently.
        log.info(
            f"  SC {'STALLED' if stop.verdict.stalled else 'stopped by the convergence criterion'} "
            f"after {_iter_idx[0]} map calls: {stop.verdict.summary()}")
        log.debug(
            "  SC pad inertness: NOT CHECKED (early stop -- the "
            "check reads the solver's final x, not reached on this path)")
        _maybe_dump_e_history(dump_dir, _e_history, print_fn)
        return stop.state, rms_history

    log.info(
        f"  SC Anderson done: {result.iterations} iterations WITHOUT meeting "
        f"the {tol_ev:.3e} eV criterion (budget exhausted), final "
        f"‖residual‖₂ = {float(result.residual_norms[-1]):.4e} Ry -- a "
        f"DIAGNOSTIC: the solver has no stopping rule of its own")

    # INERTNESS, CHECKED — a DIFFERENT claim from the parity one at the top
    # of this function, and this pair has been measured to come apart: the
    # pad modes can be bit-for-bit 0.0 while the reduction order still moves
    # the answer by eps-scale.  Neither substitutes for the other, so the
    # cheap one runs in-line.  Two slices and a max, once per solve, and it
    # is a failure signature rather than a success marker — a nonzero here
    # means something wrote into the pad zone, which would make every
    # statement above about the pad wrong.
    if nb_pad != nb:
        pad_max = max(
            float(jnp.max(jnp.abs(result.x[:, nb:, :]))),
            float(jnp.max(jnp.abs(result.x[:, :, nb:]))))
        log.debug(
            f"  SC pad inertness: {nb_pad - nb} pad bands per axis, "
            f"max|H| over the pad zone = {pad_max:.3e} "
            f"(exactly 0.0: {pad_max == 0.0})")

    # Final state: use the last EVALUATED map input and its exact outputs.
    # ``result.x`` is a new mixed candidate that has not passed through the
    # GW map, so pairing it with ``_last_outputs`` would make the terminal
    # energy ladder and Sigma belong to different states.
    # Back to the REPLICATED carry layout: every consumer of the returned
    # state (``final_qp_eigenstates``, the h5 writers) reads it back on the
    # host.
    H_final = _last_input_H[0]
    if H_final is None or _last_verdict[0] is None:
        raise RuntimeError("SC Anderson completed without an evaluated SC map")
    state_final = SCState(
        H_qp_dft=H_final,
        iteration=_iter_idx[0],
        partition=_partition[0],
        occupation_state=_occ_state[0],
        head_surface_weight_kn=_head_surface_weight[0],
        outputs=_last_outputs[0],
        convergence_verdict=_last_verdict[0],
        map_output_ev=_e_history[-1],
    )
    _maybe_dump_e_history(dump_dir, _e_history, print_fn)
    return state_final, rms_history


def _maybe_dump_e_history(
    dump_dir: str | None,
    e_history: list[np.ndarray],
    print_fn,
) -> None:
    if not dump_dir:
        return
    from common.collectives import rank0_transaction

    out_path = os.path.join(dump_dir, "e_history_kn_ev.npy")

    def _write_e_history():
        os.makedirs(dump_dir, exist_ok=True)
        np.save(out_path, np.stack(e_history, axis=0))
        log.info(
            f"  SC dump: saved {len(e_history)} eigenvalue snapshots to "
            f"{dump_dir}/e_history_kn_ev.npy (shape (map, k, n))"
        )

    rank0_transaction(out_path, stage="sc.e_history.write", write=_write_e_history)


#: Floor below which a retained link's Löwdin-overlap singular value marks
#: its window edge as cutting a hybridized (non-separable) manifold —
#: PLAN.md D3(a).  Calibrated against the measured Na 8^3 SOC-48-band
#: collapse: a manifold the transport holonomy independently flagged
#: (``max|S-1| = 1.9906``) carried retained singular values of ``5.462e-2``
#: at band 45 and ``4.476e-8`` at band 48, against a healthy link's
#: near-unitary overlap (near 1.0).  0.5 is a first, round, principled
#: floor — half the fidelity of a clean link — not yet independently
#: calibrated against a second material or system size; PLAN.md flags this
#: exact number as needing its own calibration run.
_LINK_HYBRIDIZATION_FLOOR: float = 0.5


def _head_delta_h_parts(inputs, state, ks, wfns_qp, nb_storage):
    """This map's DeltaH on the head manifold: active block and diagonal tail.

    ``DeltaH_active = H_qp_dft - diag(E_DFT)`` on the full BZ, and the tail
    is the QP-minus-DFT diagonal of every head band (only the part past the
    active block is used).  Both head velocity corrections read these.
    """
    H_active_full = (
        state.H_qp_dft if ks.is_identity else ks.broadcast(state.H_qp_dft))
    e_dft_active = inputs.e_dft_active_kn_ry
    nb_active = int(H_active_full.shape[-1])
    h_dft_active = (
        e_dft_active[:, :, None]
        * jnp.eye(nb_active, dtype=jnp.complex128)[None, :, :])
    tail_diagonal = (wfns_qp.enk[:, :nb_storage]
                     - inputs.wfns_dft.enk[:, :nb_storage])
    return H_active_full - h_dft_active, tail_diagonal


def _interband_commutator_head_velocity(
        inputs, state, ks, wfns_qp, U_full, pt, nb_storage):
    """``sc_head_update = interband_commutator``: this map's DFT-basis velocity.

    ``v + [DeltaH, W]`` (``qsgw_head.interband_commutator_velocity``), plus
    one record line: the valence-conduction share of the correction per
    axis, the largest cross-gap mixing ``max_k ||U_VC||_F`` (the head's
    error is first order in it) and the direct DFT gap.  A closed gap
    refuses (``GATE sc_head_interband_commutator_gap``).
    """
    from .qsgw_head import interband_commutator_velocity

    n_occ = int(inputs.meta.nelec)
    delta_active, tail_diagonal = _head_delta_h_parts(
        inputs, state, ks, wfns_qp, nb_storage)
    velocity, (num, den, excluded, min_kept) = interband_commutator_velocity(
        pt.velocity_dft_cart, delta_active, tail_diagonal,
        inputs.wfns_dft.enk[:, :nb_storage],
        nb_logical=int(pt.nb_logical), n_occ=n_occ, mesh=inputs.mesh_xy,
        collapsed_position=pt.collapsed_position,
        collapsed_axes=pt.collapsed_axes,
        reciprocal_lattice_cart=pt.reciprocal_lattice_cart)
    na = int(U_full.shape[-1])
    mixing = (float(jnp.max(jnp.sqrt(jnp.sum(
        jnp.abs(U_full[:, :n_occ, n_occ:]) ** 2, axis=(1, 2)))))
        if n_occ < na else 0.0)
    if int(excluded) != 0:
        raise ValueError(
            "GATE sc_head_interband_commutator_gap: "
            f"{int(excluded)} valence-conduction DFT pairs are degenerate "
            "within gw.degen_average.TOL_DEGENERACY_RY.\n"
            f"  got:  n_occ = {n_occ}; the direct DFT gap closes at some k\n"
            "  want: E_c - E_v > 1e-6 Ry at every k of the head manifold\n"
            "  why:  W_vc = v_vc/(E_v - E_c) is the cross-gap position "
            "operator; a closed gap is a metal, which this head does not "
            "describe\n"
            "  doc:  docs/self_consistency.md, 'Interband-commutator head'")
    ratio = np.sqrt(np.asarray(num) / np.maximum(np.asarray(den), 1e-300))
    exact_axes = ",".join(f"b{a + 1}" for a in pt.collapsed_axes)
    _record_sc(
        inputs,
        "    SC head: interband commutator |[dH,W]_vc|/|v_vc| x/y/z = "
        + "/".join(f"{r:.4e}" for r in ratio)
        + f"; cross-gap mixing theta = max_k|U_VC|_F = {mixing:.3e} "
        "(periodic-axis head error O(theta), ~theta/4 in S_aa on MoS2)"
        + (f"; collapsed axis {exact_axes} exact (position operator)"
           if exact_axes else "")
        + f"; direct DFT gap {float(min_kept) * 13.6056980659:.4f} eV")
    return velocity


def _refuse_unsupported_link_stencil(kgrid, *, where: str) -> None:
    """D3(c): per-axis stencil support, checked before ANY artifact read.

    Mirrors the producer-side gate
    (``file_io.parallel_transport.write_parallel_transport_artifact``) at
    driver-entry altitude, off the SAME rule
    (``common.parallel_transport.undersampled_link_axes``, which since the
    collapsed-axis port names only two-point axes) —
    "before any allocation" (PLAN.md pipeline step 3): a deck whose links
    could never have been written is refused here, before this driver opens
    the artifact at all, rather than surfacing as a shape/refusal deep
    inside the read.  Never called for ``sc_head_update=dft_velocity``,
    which carries no stencil requirement on any axis (PLAN.md D2).
    """
    from common.parallel_transport import (MIN_STENCIL_POINTS,
                                           undersampled_link_axes)

    grid = tuple(int(n) for n in np.asarray(kgrid).reshape(3))
    bad_axes = undersampled_link_axes(grid)
    if not bad_axes:
        return
    raise ValueError(
        "GATE pt_head_stencil_unsupported: "
        f"{where} needs a derivative rule on every reduced k axis "
        "(common.parallel_transport.link_stencil_orders: fourth order at "
        f">= {MIN_STENCIL_POINTS} points, second order at 3-4, the "
        "real-space position operator on a collapsed 1-point axis).\n"
        f"  got:  kgrid={grid}, two-point axes {', '.join(bad_axes)}\n"
        "  want: >= 3 mesh points or exactly 1 on every axis\n"
        "  fix:  densify the two-point axis or collapse it; "
        "sc_head_update=dft_velocity needs no stencil at all\n"
        "  doc:  common.parallel_transport.link_stencil_orders")


def _refuse_degenerate_window_edge(
    enk_full_ry: np.ndarray, nb_logical: int, *, where: str,
    trs_measured=None, mode: str = "strict",
) -> None:
    """D3(b): independent multiplet/TRIM degeneracy check on the head window.

    "Independent" of D3(a): pure DFT energies, no link/singular-value data —
    so, unlike D3(a), it applies to BOTH metal head modes.  Reuses
    :func:`common.band_degeneracy.check_band_window`, the SAME "minimum gap
    over k across a boundary" primitive this module already applies to the
    SC active window elsewhere (``BandPartition.report_multiplet_splits`` /
    ``promoted_to_multiplets``), rather than a second notion of "clean
    boundary" for the head window specifically — CLAUDE.md: single source of
    truth; rebuilding a symmetry/degeneracy primitive is banned.

    A Kramers pair under measured TRS is EXACTLY degenerate at its TRIM k,
    which is a special case of "the tightest gap this boundary has anywhere
    in the BZ" — exactly what ``boundary_min_gaps`` already computes over
    the FULL k-mesh.  There is no separate TRIM-only code path for that
    reason: a bespoke TRIM-point enumeration would be a second, narrower
    implementation of the same min-over-k question this reuse already
    answers everywhere, including at every TRIM.  ``trs_measured`` (PLAN.md:
    "TRS is measured, never assumed") is threaded through for the message
    only, naming why a near-zero gap here is expected rather than alarming.
    """
    from common.band_degeneracy import check_band_window

    e = np.asarray(enk_full_ry, dtype=np.float64)
    nb = int(nb_logical)
    if e.ndim != 2 or e.shape[1] <= nb:
        # No bands beyond the window are on hand, so the window's own top
        # edge cannot be told apart from a clean cut (band_degeneracy's own
        # ``boundary_min_gaps`` docstring: a window cannot see the cut that
        # produced it).  An honest scope limit, not a pass — callers should
        # prefer to pass the WFN's full loaded spectrum, not an
        # already-windowed slice, for exactly this reason.
        return
    trs_note = ("TRS measured to hold" if trs_measured
                else "TRS measured NOT to hold" if trs_measured is not None
                else "TRS not measured")
    check_band_window(
        e, 0, nb, mode=mode,
        where=f"{where}, active window top edge ({trs_note}; a Kramers "
              "pair is exactly degenerate at its TRIM k under measured "
              "TRS)")


def _refuse_hybridized_window_edge(
    singular_values: np.ndarray, nb_logical: int, *, where: str,
    floor: float = _LINK_HYBRIDIZATION_FLOOR,
) -> None:
    """D3(a): refuse a window whose edge cuts a hybridized manifold.

    Reads the link overlap singular values
    ``initialize_parallel_transport_artifact`` already writes and no
    consumer read before this fix (PLAN.md D3(a) —
    ``file_io.parallel_transport.SINGULAR_VALUES_DATASET``).  "Retained"
    means WITHIN the window: with ``nb_logical`` bands kept and the array
    descending along its last axis (the dataset's own ``ordering``
    attribute), the minimum retained singular value is exactly the LAST
    kept one, ``singular_values[..., :nb_logical].min()``.

    On an outer link set (``ParallelTransportHeadData.nb_links``, links on
    more bands than the head's ``nb_logical``) the values are the outer
    link's, so this judges the OUTER edge: the outer set's k and k+b spans
    must share a well-conditioned subspace of the head's dimension.  A
    collapse confined to the ranks above it (the buffer between the head
    and the outer edge) passes.
    """
    sv = np.asarray(singular_values, dtype=np.float64)
    kept = sv[..., :int(nb_logical)]
    if kept.size == 0:
        return
    worst = float(np.min(kept))
    if worst > float(floor):
        return
    ik, idir, rank0 = (int(x) for x in np.unravel_index(
        int(np.argmin(kept)), kept.shape))
    raise ValueError(
        "GATE pt_head_window_hybridized: "
        f"{where}: the active window's retained link singular values dip "
        f"to {worst:.6e} (floor {float(floor):.3g}) — the window edge cuts "
        "a manifold the link construction cannot resolve as separable "
        "bands.\n"
        f"  got:  min retained singular value {worst:.6e} at source-k row "
        f"{ik}, link step {idir} (the artifact's source_steps row), "
        f"retained rank {rank0 + 1} of "
        f"{int(nb_logical)}\n"
        f"  want: every retained link singular value > {float(floor):.3g}\n"
        "  fix:  snap the active window outward (more bands) until the cut "
        "lands past the collapsing rank, or narrow it below that rank\n"
        "  why:  a near-zero link singular value means the Löwdin overlap "
        "between this band and its rotated k+b neighbour is far from "
        "unitary — the band mixes with a partner the window excludes, so "
        "the finite-link covariant derivative built across the cut is not "
        "the derivative of a well-defined single band\n"
        "  doc:  reports/metal_head_pt_pipelines_2026-08-23/PLAN.md, "
        "pipeline step 3(a)")


def load_head_velocity_source(
    config,
    input_dir: str,
    *,
    mesh,
    sym,
    wfn,
    meta,
    material_class,
    print_fn=print,
):
    """Resolve ``sc_head_update`` to the head's velocity source, or None.

    On a tangential metal, ``dft_velocity`` uses the authenticated dipole
    for the direct head and ``parallel_transport`` (scalar decks) the
    artifact below, so the Drude term sees ``U^dagger (v + D_k DeltaH) U``.
    Other metal velocity-head routes retain the named refusal in
    ``gw_config.validate_material_inputs``.

    The ONE place the mode string turns into an object.  Both metal modes
    read the artifact ``get_dipole_mtxels --parallel-transport`` writes;
    they differ in how much of it they need:

    ``parallel_transport``
        the whole thing — nearest-neighbour links, the exact DFT velocity,
        and the completed velocity-identity validation, all through
        ``load_parallel_transport_head``.

    ``dft_velocity``
        the exact DFT p-matrix velocity stage ONLY, through
        ``load_dft_velocity_head`` on insulators. The admitted metallic
        tangential direct head reads the same authenticated operator from
        ``dipole.h5``. Neither route has a finite-link derivative of Delta H.

    ``interband_commutator``
        the same velocity stage, authenticated to carry i[V_NL, r], through
        ``load_interband_commutator_head``; each map adds [Delta H, W]
        (``qsgw_head.interband_commutator_velocity``).  Insulators only
        (``gw_config.validate_material_inputs``).

    Returns None for ``off``, which preserves the fixed-DFT head exactly.

    THREE PREFLIGHT CHECKS run here, before the expensive per-iteration
    head machinery ever sees this source (PLAN.md pipeline step 3 /
    ``reports/metal_head_pt_pipelines_2026-08-23/PLAN.md`` D3):

    (c) per-axis stencil support — ``parallel_transport`` only, before the
        artifact is even opened;
    (b) independent multiplet/TRIM degeneracy at the active window's top
        edge — both modes, pure DFT energies; refuses;
    (a) link singular-value hybridization at the active window's top edge —
        ``parallel_transport`` only, needs the links this mode alone reads.

    (c), (a) and incomplete links do not refuse: the source then carries
    ``link_unserved`` and every map runs with ``D_k DeltaH = 0``
    (``qsgw_head.qp_velocity``).  The link error itself gates nothing.
    """
    from gw.gw_config import HEAD_UPDATES, uses_direct_bispinor_tangential_head

    mode = str(config.sc.head_update)
    if mode not in HEAD_UPDATES:
        return None
    if (uses_direct_bispinor_tangential_head(config)
            and mode != "parallel_transport"):
        # The four-current bank reads and rotates the dipole velocity itself
        # (``response_bank.compute_photon_bank``); no scalar head consumes one.
        # parallel_transport loads the links below and hands the bank the
        # map's QSGW velocity (``photon_head_state``).
        log.info(
            "  SC head: four-current direct Gamma head follows every map "
            "(sc_head_update = dft_velocity): QP-rotated dipole velocity, "
            "this map's Fermi-Dirac state, its own Ward contact")
        return None
    if not bool(config.do_G0):
        raise ValueError(
            f"sc_head_update={mode} requires do_G0=true; "
            "otherwise the rebuilt head has no consumer.")

    nb_active = int(meta.b_id_4_user)
    if not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE sc_head_needs_measured_trs: load_head_velocity_source "
            "requires SymMaps.trs_allowed; the supplied symmetry object "
            "has no verdict.")
    trs_measured = bool(sym.trs_allowed)
    _refuse_degenerate_window_edge(
        np.asarray(wfn.energies)[0], nb_active,
        where=f"sc_head_update={mode}", trs_measured=trs_measured)

    from gw.gw_config import uses_metal_direct_drude_head
    if (mode == "dft_velocity" and material_class == "metal"
            and uses_metal_direct_drude_head(config)):
        from .qsgw_head import load_dft_dipole_head
        source = load_dft_dipole_head(
            input_dir, mesh=mesh, wfn=wfn, meta=meta, config=config)
        log.info(
            "  SC head: authenticated DFT dipole velocity, rotated into "
            "this map's QP basis; live Fermi-surface Drude and static "
            "Thomas-Fermi head"
            + (", folded through intraband wings"
               if config.head.correction is HeadCorrection.FULL
               else ", direct (no wings)"))
        return source

    from file_io.commit_state import agreed_path_exists
    from file_io.onebody import resolve_onebody_path
    pt_path, _pt_group = resolve_onebody_path(
        input_dir,
        config.paths.parallel_transport_file,
        component="parallel_transport",
        legacy_name="parallel_transport.h5",
        mesh=mesh,
    )
    if mode == "dft_velocity" and not agreed_path_exists(pt_path, is_file=True, mesh=mesh):
        # No link artifact: the same velocity p + i[r, V_NL] from dipole.h5.
        from .qsgw_head import load_dft_dipole_head
        source = load_dft_dipole_head(
            input_dir, mesh=mesh, wfn=wfn, meta=meta, config=config)
        log.info(
            "  SC head: authenticated DFT dipole velocity (no "
            f"{pt_path}), rotated into each map's QP basis; no Sigma term")
        return source
    if mode == "dft_velocity":
        from .qsgw_head import load_dft_velocity_head

        source = load_dft_velocity_head(
            pt_path, mesh=mesh, wfn=wfn, meta=meta, config=config)
        log.info(
            "  SC head: loaded the exact DFT p-matrix velocity stage from "
            f"{pt_path} (nb={source.nb_logical}); no finite links, so "
            "the ΔH covariant velocity correction is OFF and the head runs "
            "on DFT velocities rotated into each iteration's QP basis "
            "(claim 0183 parks the covariant upgrade)")
        return source

    if mode == "interband_commutator":
        if not agreed_path_exists(pt_path, is_file=True, mesh=mesh):
            from .qsgw_head import load_interband_commutator_dipole_head

            source = load_interband_commutator_dipole_head(
                input_dir, mesh=mesh, wfn=wfn, meta=meta, config=config, sym=sym)
            log.info(
                "  SC head: interband commutator on the square V_NL DFT velocity "
                f"from dipole/onebody (no {pt_path}, nb={source.nb_logical}); each "
                "map adds [DeltaH, W], W_vc = v_vc/(E_v - E_c) across the gap only, "
                "with no links and no k stencil (insulators)")
            return source
        from .qsgw_head import load_interband_commutator_head

        source = load_interband_commutator_head(
            pt_path, mesh=mesh, wfn=wfn, meta=meta, config=config)
        log.info(
            "  SC head: interband commutator on the exact DFT velocity from "
            f"{pt_path} (nb={source.nb_logical}); each map adds "
            "[DeltaH, W], W_vc = v_vc/(E_v - E_c) across the gap only, "
            "with no links and no k stencil (insulators)")
        return source

    # parallel_transport stays the head for the whole run (owner
    # 2026-09-30).  Links that cannot serve D_k DeltaH (a stencil the grid
    # cannot carry, an incomplete artifact, a hybridized window edge) set it
    # to zero on every map (qsgw_head.qp_velocity); the velocity is then the
    # artifact's U^dagger v_DFT U.  No refusal, no other mode.  Complete,
    # well-defined links always serve the term: their error is a k-convergence
    # measure, logged per map and never a gate.
    from .qsgw_head import (load_dft_velocity_head,
                            load_parallel_transport_head,
                            parallel_transport_link_state)

    where = f"sc_head_update={mode}"
    unserved = None
    try:
        _refuse_unsupported_link_stencil(wfn.kgrid, where=where)
    except ValueError as exc:
        unserved = str(exc).strip().splitlines()[0]
    if unserved is None and not parallel_transport_link_state(
            pt_path, mesh=mesh)[0]:
        unserved = ("links incomplete (connection or velocity validation "
                    "not complete)")
    if unserved is not None:
        source = replace(load_dft_velocity_head(
            pt_path, mesh=mesh, wfn=wfn, meta=meta, config=config),
            link_unserved=unserved)
    else:
        source = load_parallel_transport_head(
            pt_path, mesh=mesh, sym=sym, wfn=wfn, meta=meta)
        try:
            _refuse_hybridized_window_edge(
                source.singular_values,
                source.nb_logical, where=where)
        except ValueError as exc:
            unserved = str(exc).strip().splitlines()[0]
            source = replace(source, forward_links=None,
                             forward_neighbors=None, collapsed_position=None,
                             link_unserved=unserved)
    if unserved is not None:
        log.info(
            f"  SC head: parallel_transport from {pt_path} "
            f"(nb={source.nb_logical}); its links cannot serve the Sigma "
            f"term ({unserved}), so D_k dH = 0 on every map and the head "
            "runs U^dagger v_DFT U")
        return source
    vgate = source.validation
    log.info(
        "  SC head: loaded validated parallel transport from "
        f"{pt_path} (nb={source.nb_logical}, "
        "head-response rel="
        f"{vgate['head_response_relative_frobenius']:.3e}, "
        "DFT transition overlap="
        f"{vgate['transition_overlap_real']:+.6f}"
        f"{vgate['transition_overlap_imag']:+.2e}j; "
        f"full-matrix max_abs={vgate['max_abs']:.3e} diagnostic only)")
    return source


def _rotate_head_diagonal_to_dft(
    diag, U_dft_to_qp, *, mesh, weight_dft_qp=None,
):
    """Return the DFT-basis diagonal ``sum_n |U[m,n]|^2 h_n`` of a QP-diagonal head."""
    d = _place(diag, mesh)
    weight = (jnp.real(U_dft_to_qp * jnp.conj(U_dft_to_qp))
              if weight_dft_qp is None else weight_dft_qp)
    eq = {1: "kmn,n->km", 2: "kmn,kn->km", 3: "kmn,wkn->wkm"}.get(d.ndim)
    if eq is None:
        raise ValueError(
            "head diagonal must be (nb,), (nk,nb), or (nomega,nk,nb); "
            f"got shape {tuple(d.shape)}")
    return _place(jnp.einsum(eq, weight, d), mesh)


def _rotate_static_head_terms_to_dft(
    head, U_dft_to_qp, *, mesh, weight_dft_qp,
):
    """Rotate every per-band static head contribution for final diagnostics."""
    if head is None:
        return None
    import dataclasses
    fields = ("sigma_x_diag", "sigma_sx_diag", "sigma_sx_minus_x_diag", "sigma_coh_diag")
    return dataclasses.replace(
        head,
        **{name: _rotate_head_diagonal_to_dft(
            getattr(head, name), U_dft_to_qp, mesh=mesh, weight_dft_qp=weight_dft_qp)
           for name in fields},
        source=f"{head.source}; diagonal rotated QP->DFT",
    )


def _final_head_diagonals_to_dft(
    head_terms, head_sigma_diag_w_kn_ry, U_dft_to_qp, *, mesh, pad_axis,
):
    """The debug tables' head diagonals in the DFT basis, from one |U|^2.

    The head diagonals are logical-width.  ``pad_axis`` is the band pad the
    final rotation put on ``U`` (identity-embedded, so its logical block is
    the logical U); the weight is built from that block.
    """
    from runtime.padding import strip_axis
    U = U_dft_to_qp
    if pad_axis is not None:
        U = strip_axis(strip_axis(U, pad_axis, axis=-1), pad_axis, axis=-2)
    weight = jnp.real(U * jnp.conj(U))
    head_terms_dft = _rotate_static_head_terms_to_dft(
        head_terms, U, mesh=mesh, weight_dft_qp=weight)
    head_sigma_diag_dft = (
        _rotate_head_diagonal_to_dft(
            np.asarray(head_sigma_diag_w_kn_ry), U, mesh=mesh,
            weight_dft_qp=weight)
        if head_sigma_diag_w_kn_ry is not None else None)
    return head_terms_dft, head_sigma_diag_dft


def run_sc_driver(
    wfns,
    V_q: jax.Array,
    kin_ion: jax.Array,
    *,
    V_q_hyb_sr=None,
    V_q_scr=None,
    hl_zeta_source=None,
    head_channel=None,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    photon_g0_vectors=None,
    wfn_fingerprint_binding=None,
    charge_zeta_identity=None,
    quad,
    e_ref: float,
    static_head_terms,
    head_resolver,
    screening_model_fn=None,
    config,
    meta,
    mesh_xy: Mesh,
    sym,
    wfn,
    centroid_indices,
    band_slices: BandSlices,
    input_dir: str,
    tensors_filename: str,
    enk_dft,
    material_class: str,
    print_fn: Callable = print,
    record_fn: Callable | None = None,
) -> SCDriverResult:
    """Self-consistent QSGW, driver-facing: DFT inputs in, DFT-basis Σ out.

    Wraps the whole SC machinery — band partition (protected / in-range /
    scissored, from the ω-grid window), :class:`SCInputs` assembly,
    :func:`run_self_consistency`, the post-SC artifact dumps (WFN_qp.h5 /
    qp_wfn_rotations.h5 / converged sigma_mnk.h5) — and returns exactly
    what the driver's post-Σ seam consumes:

    Returns
    -------
    sigma_result : SigmaResult
        The LAST iteration's Σ, **rotated back to the DFT basis** with
        the basis-of-record U (``state.outputs.sigma_basis_U`` — the
        unitary that defined the basis the last ``compute_sigma_xc``
        call ran in; the converged U is one iteration ahead and agrees
        only at the fixed point — worst case ``max_iter=1``, where the
        correct U is the identity, which is the case
        ``tests/test_invariance_gates.py::test_sc_iteration1_equals_one_shot``
        runs).
        ``sigma_omega_h5_path`` points at the converged single-write
        sigma_mnk.h5; ``efermi_dft_ev`` is filled for every mode — the
        dynamic finalize's OWN omega reference (the one its grid and its
        interpolation used, and the one stamped into that file) wherever
        there is one, ``wfn.efermi`` only for the static modes that never
        set it.
    sigma_total : (nk, nb, nb) Ry
        Σ_xc + V_H in the DFT basis — the eigh operand
        ``H_QP = kin_ion + sigma_total``.
    rms_history : list[float]
        RMS ΔE (eV) per iteration.
    rotations_written : bool
        True when this call wrote ``qp_wfn_rotations.h5``.  The driver's
        generic writer reads this fact instead of re-deriving the
        predicate, so it cannot overwrite the authoritative SC file.
    static_head_terms_dft : StaticHeadTerms or None
        The LAST map's exact static head terms, with their diagonal rotated
        from that map's QP basis to the DFT basis used by the final debug
        table.  Built only when that table is enabled.  Restart persistence
        is completed inside this function so its W body and head samples
        cannot be separated at the caller boundary.
    """
    import dataclasses
    from gw.gw_config import refuse_unsupported_hl_ppm

    refuse_unsupported_hl_ppm(config)

    # THE b0 == 0 ASSUMPTION, MADE EXPLICIT.  Every occupancy in this
    # module indexes the ACTIVE window with a GLOBAL band count:
    # ``val_mask_active`` below, ``n_occ`` in ``gw_iteration_map``, the
    # ``E[:, :n_occ]`` midgap in ``_diagonalize_and_get_efermi``, and the
    # ``fermi_level_step`` target in ``rebuild_hartree_dft_basis``.  All
    # four are ``meta.nelec``, which counts from band 0, while the window
    # starts at ``b0``.  They coincide only at ``b0 == 0``.  ``Meta`` fixes
    # b0=0 today; importantly, ``nval`` moves b1 and does NOT move b0.  If a
    # future caller supplies a truncated active window, these masks would
    # silently mark the wrong bands occupied and the density-SC rebuild
    # would omit the bands below b0 from ρ — an O(400 Ry) V_H error with no
    # local symptom, since ``rho_from_wfns`` checks only the electron count
    # it was handed.  Refuse instead of computing it.
    b0_sigma, b3_sigma = band_slices.sigma_range
    if int(b0_sigma) != 0:
        raise NotImplementedError(
            f"run_sc_driver: the SC active window starts at b0={int(b0_sigma)} "
            f"(sigma_range={(int(b0_sigma), int(b3_sigma))}), but every "
            f"occupancy here is meta.nelec={int(meta.nelec)} indexed into the "
            f"window, i.e. counted from band 0.  Self-consistency on a deck "
            f"with b0 != 0 needs the occupancies re-expressed relative to b0 "
            f"and the density rebuild extended to the bands below b0; neither "
            f"is implemented.  Restore an active window beginning at band 0, "
            f"or use qp_solver = one_shot_dft.  Changing nval cannot fix "
            f"this: nval moves b1, not b0.")

    e_dft_active_kn_ry = jnp.asarray(np.asarray(enk_dft, dtype=np.float64))
    nb_active = e_dft_active_kn_ry.shape[1]
    val_mask_active = jnp.broadcast_to(
        jnp.arange(nb_active) < int(meta.nelec),
        e_dft_active_kn_ry.shape)

    # Every QP-window identity keeps its full Sigma (owner rule 2026-09-22):
    # the cold seed starts all-protected and map 0 confirms it.
    partition = BandPartition.all_protected(nb_active)

    # THE k-STAR MAP.  Built UNCONDITIONALLY, because it has two
    # independent jobs and only the first is optional:
    #
    #  1. ``config.sc_on_ibz`` -- run the LOOP reduced.  Opt-in; absent,
    #     H / E / U and the carried state stay on the full BZ exactly as
    #     before.  Σ is built on the full BZ either way (it comes from an
    #     FFT over the k-grid; decisions.md 2026-08-04, TRS veto scope).
    #  2. the post-SC writers -- ``dump_qp_wfn_artifacts`` puts each one
    #     on ITS OWN k-set, and ``write_qp_wfn_h5`` wants the WFN file's
    #     IBZ whatever the loop did (qp_wfn.py:136).  On a deck whose WFN
    #     stores a reduced k-set that is a REDUCTION, not a broadcast, so
    #     the map is needed with ``sc_on_ibz`` off as well.  Omitting it
    #     there is the crash "U shape (16,128,128) inconsistent with
    #     (nk=10, nb_active=128)".
    #
    # Construction is two numpy index arrays plus a ``np.unique``.
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import KStarMap
    kstar_io = KStarMap.from_sym(sym, int(wfn.ntran))
    kstar = None
    if bool(getattr(config, "sc_on_ibz", False)):
        if kstar_io.is_identity:
            log.info("  SC: sc_on_ibz requested but every k-star is a "
                     "singleton on this deck; running on the full BZ.")
        else:
            kstar = kstar_io
            log.info(
                f"  SC: {kstar!r} — H/E/U and retained Σ on the star "
                "wedge; full BZ exists only inside each map")
            # Device gather — ``np.asarray`` here would raise "spans
            # non-addressable devices" the moment ``kin_ion`` arrives
            # sharded, and it is the same (nk, nb, nb) object as U.
            kin_ion = kstar.select(kin_ion)

    # Keep kin_ion_dft 2-D band-sharded P(None, 'x', 'y') when divisible so
    # kin_ion_dft + delta_h_dft stays 2-D sharded throughout the SC loop.
    kin_sh = _carry_sharding(nb_active, mesh_xy)
    if isinstance(kin_ion, jax.Array):
        if getattr(kin_ion, "sharding", None) != kin_sh:
            from ffi import _services
            _services.ensure_on_path()
            from distrib_la import ensure_sharding
            kin_ion = ensure_sharding(kin_ion, kin_sh)
    else:
        kin_ion = device_put_process_local(np.asarray(kin_ion), kin_sh)

    from .gw_config import ScreeningDiagrams, coerce_screening_diagrams
    _driver_diagrams = coerce_screening_diagrams(
        getattr(getattr(config, "screening", None), "diagrams", ScreeningDiagrams.W_RPA))
    if _driver_diagrams is ScreeningDiagrams.W_BSE:
        from .screening import refuse_w_bse_without_trs
        refuse_w_bse_without_trs(config, sym)
        if material_class == "metal":
            raise ValueError(
                "GATE w_bse_insulators_only: self-consistent screening_diagrams = w_bse "
                "refuses metallic systems (material_class = 'metal').")

    parallel_transport = load_head_velocity_source(
        config, input_dir, mesh=mesh_xy, sym=sym, wfn=wfn, meta=meta,
        material_class=material_class, print_fn=print_fn)
    if (_driver_diagrams is ScreeningDiagrams.W_BSE
            and config.head.correction is HeadCorrection.FULL
            and parallel_transport is None):
        raise ValueError(
            "GATE w_bse_sc_head_requires_velocity: self-consistent "
            "screening_diagrams = w_bse with head_correction = full requires "
            "a live QP velocity source (sc_head_update = parallel_transport, "
            "interband_commutator, or dft_velocity).")
    _v_hyb_sc_override = None
    try:
        from .qsgw_head import compute_hybrid_head_velocity
        if (parallel_transport is not None
                and getattr(parallel_transport, "forward_links", None) is not None):
            _v_hyb_sc, _dv_hyb_sc, _ = compute_hybrid_head_velocity(
                wfns=wfns,
                V_q_bare=V_q,
                V_q_hyb_sr=V_q_hyb_sr,
                wfn=wfn,
                sym=sym,
                meta=meta,
                mesh=mesh_xy,
                config=config,
                input_dir=input_dir,
                pt_source=parallel_transport,
                head_resolver=head_resolver,
                nb_target=int(parallel_transport.nb_logical),
                print_fn=print_fn,
            )
            del _dv_hyb_sc
            if _v_hyb_sc is not None:
                # For a hybrid starting point H^hyb = H^{loc+NL} + alpha * Sigma^x_hyb,
                # upgrading v_DFT -> v_hyb = v_DFT + D_k(alpha * Sigma^x_hyb) once here
                # ensures iteration 1 matches one-shot G0W0@hyb AND iteration t > 1 gives
                # v_hyb + D_k(H^QP - H^hyb) = v_DFT + D_k(H^QP - H^{loc+NL}) = i[H^QP, r].
                parallel_transport = dataclasses.replace(
                    parallel_transport, velocity_dft_cart=_v_hyb_sc,
                )
        elif (parallel_transport is None
                and _driver_diagrams is not ScreeningDiagrams.W_BSE
                and config.head.correction is HeadCorrection.FULL
                and config.sigma.w_model != "tangential"
                and material_class != "metal"):
            _v_hyb_sc_override, _dv_hyb_sc, _ = compute_hybrid_head_velocity(
                wfns=wfns,
                V_q_bare=V_q,
                V_q_hyb_sr=V_q_hyb_sr,
                wfn=wfn,
                sym=sym,
                meta=meta,
                mesh=mesh_xy,
                config=config,
                input_dir=input_dir,
                head_resolver=head_resolver,
                nb_target=int(meta.b_id_4_chi_user) - int(meta.b_id_0),
                print_fn=print_fn,
            )
            del _dv_hyb_sc
    finally:
        if V_q_hyb_sr is not None:
            from common.collectives import is_host_spill as _is_hs_sc, release_host_spill as _rel_hs_sc
            _vh_sc_val = getattr(V_q_hyb_sr, "values", V_q_hyb_sr)
            if _is_hs_sc(_vh_sc_val):
                _rel_hs_sc(_vh_sc_val)
            V_q_hyb_sr = None
    fixed_dft_head_response = None
    # A metal's frozen head needs its DFT fixed-N state, which the map
    # solves (``_fixed_dft_head_occupation_state``); it is built there.
    if (parallel_transport is None
            and _driver_diagrams is not ScreeningDiagrams.W_BSE
            and config.head.correction is HeadCorrection.FULL
            and config.sigma.w_model != "tangential"
            and material_class != "metal"):
        # ``sc_head_update=off`` freezes this direct DFT response.  Build it
        # once, on the same single-sourced frequency plan every map consumes,
        # then fold it through each iteration's resident W exactly once.
        from .qsgw_head import build_dft_head_response
        _, _, fixed_head_omegas = _sc_head_frequency_plan(
            config, quad, material_class=material_class,
            tangential_recipe=getattr(meta, "tangential_recipe", None))
        fixed_dft_head_response = build_dft_head_response(
            wfns, np.asarray(fixed_head_omegas, dtype=np.complex128),
            input_dir=input_dir, mesh=mesh_xy, wfn=wfn, meta=meta,
            config=config, wfn_fingerprint_binding=wfn_fingerprint_binding,
            velocity_override=_v_hyb_sc_override)
        del _v_hyb_sc_override
        log.debug(
            "  SC head: cached fixed DFT direct response and wings for "
            f"{len(fixed_head_omegas)} frequency sample(s); each map folds "
            "them once through its resident W.")

    seed_path = config.sc.initial_qp_rotations_file
    seed_wfn_path = getattr(config.sc, "initial_qp_wfn_file", None)
    if seed_path is not None:
        from file_io.commit_state import rank0_read_payload
        from file_io.paths import SIGMA_MNK_FILENAME, _note_legacy_file, resolve_qp_rotations_path

        def _resolve_seed_r0() -> tuple[str, bool]:
            _cand = resolve_qp_rotations_path(input_dir, seed_path)
            if os.path.isdir(_cand):
                _cand = resolve_qp_rotations_path(_cand)
            elif not os.path.isfile(_cand) and os.path.basename(_cand) == SIGMA_MNK_FILENAME:
                _cand = resolve_qp_rotations_path(os.path.dirname(_cand))
            if os.path.isfile(_cand):
                return _cand, False
            # Transparent read fallback between canonical tmp/sc_seed/ and legacy sc_seed/.
            canon_dir = os.path.abspath(os.path.join(input_dir, "tmp", "sc_seed"))
            legacy_dir = os.path.abspath(os.path.join(input_dir, "sc_seed"))
            cand_abs = os.path.abspath(_cand)
            if cand_abs == canon_dir or os.path.dirname(cand_abs) == canon_dir:
                alt = resolve_qp_rotations_path(legacy_dir)
                if os.path.isfile(alt):
                    return alt, True
            elif cand_abs == legacy_dir or os.path.dirname(cand_abs) == legacy_dir:
                alt = resolve_qp_rotations_path(canon_dir)
                if os.path.isfile(alt):
                    return alt, False
            return _cand, False

        seed_path, _used_legacy_seed = rank0_read_payload(
            input_dir, stage="sc.resolve_initial_seed", read=_resolve_seed_r0, mesh=mesh_xy,
        )
        if _used_legacy_seed:
            _note_legacy_file("sc_seed", "tmp/sc_seed")
    if seed_wfn_path is not None:
        from file_io.commit_state import rank0_read_payload

        def _resolve_seed_wfn_r0() -> str:
            _cand = os.fspath(seed_wfn_path)
            if not os.path.isabs(_cand):
                _cand = os.path.abspath(os.path.join(input_dir, _cand))
            return _cand

        seed_wfn_path = str(rank0_read_payload(
            input_dir, stage="sc.resolve_initial_seed_wfn",
            read=_resolve_seed_wfn_r0, mesh=mesh_xy,
        ))
    inputs = SCInputs(
        wfns_dft=wfns, V_q=V_q, kin_ion_dft=kin_ion,
        wfns_transverse=wfns_transverse, bispinor_v_q_path=bispinor_v_q_path,
        mu_bases=mu_bases,
        photon_g0_vectors=photon_g0_vectors,
        head_channel=head_channel,
        quad=quad, e_ref=e_ref,
        static_head_terms=static_head_terms,
        head_resolver=head_resolver,
        screening_model_fn=screening_model_fn,
        config=config, meta=meta, mesh_xy=mesh_xy,
        sym=sym, wfn=wfn, centroid_indices=centroid_indices,
        band_slices=band_slices, input_dir=input_dir,
        partition=partition,
        e_dft_active_kn_ry=e_dft_active_kn_ry,
        valence_mask_active_kn=val_mask_active,
        material_class=material_class,
        kstar=kstar,
        parallel_transport=parallel_transport,
        fixed_dft_head_response=fixed_dft_head_response,
        screening_seed_cache={},
        fixed_quadrature_session=(
            {} if int(config.sc.max_iter) > 1 else None),
        wfn_fingerprint_binding=wfn_fingerprint_binding,
        charge_zeta_identity=charge_zeta_identity,
        hl_zeta_source=hl_zeta_source,
        V_q_scr=V_q_scr,
        tensors_filename=tensors_filename,
        initial_state_role=(
            "external_qp_geometry_transfer"
            if (seed_path is not None and seed_wfn_path is not None)
            else ("external_qp_seed" if seed_path is not None else "dft_seed")
        ),
        initial_seed_path=seed_path,
        initial_seed_wfn_path=seed_wfn_path,
        print_fn=print_fn,
        record_fn=record_fn,
    )
    # Loop knobs from ``config.sc`` (the LORRAX_SC_* env vars are
    # deprecated overrides, applied at config construction).
    sc = config.sc
    loop = dict(mode=str(config.compute_mode.value), max_iter=int(sc.max_iter),
                tol_ev=float(sc.tol_ev), accelerator=str(sc.accelerator),
                depth=int(sc.history_depth))
    sc_report.start_run(**loop)
    log.debug("SC loop", extra=record("sc.loop", **loop))
    _kset_desc = (f"IBZ star wedge ({kstar.nk_irr}/{int(meta.nk_tot)} k)"
                  if kstar is not None else f"full BZ ({int(meta.nk_tot)} k)")
    _sc_details: list[tuple[str, str]] = [
        ("mixing", sc_report.loop_value(**loop)),
        ("states", f"k-set {_kset_desc}; frozen core {int(sc.frozen_core_bands)}, "
                   f"semicore = {sc.semicore}; V_H "
                   + ("rebuilt/map" if bool(config.density_self_consistent) else "fixed DFT")),
    ]
    if seed_path is not None:
        _warm_desc = os.path.basename(str(seed_path))
        if seed_wfn_path is not None:
            _warm_desc += f" (transfer via {os.path.basename(str(seed_wfn_path))})"
        _sc_details.append(("warm start", _warm_desc))
    from common.production_report import emit_milestone as _emit_ms
    _emit_ms("Initialized self-consistent QSGW loop", details=_sc_details)
    if seed_path is not None and seed_wfn_path is not None:
        from .sc_seed_transfer import _transfer_qp_hamiltonian_with_role
        state_init, _resolved_role = _transfer_qp_hamiltonian_with_role(
            inputs, seed_path, seed_wfn_path,
        )
        if _resolved_role != inputs.initial_state_role:
            inputs = replace(inputs, initial_state_role=_resolved_role)
    elif seed_path is not None:
        state_init = make_initial_state_from_qp_rotations(inputs, seed_path)
    else:
        state_init = make_initial_state_from_dft(inputs)
    _record_sc(
        inputs,
        f"  SC: mode={config.compute_mode.value}, max_iter={sc.max_iter}, "
        f"tol={sc.tol_ev:.1e} eV, accel={sc.accelerator}, "
        f"depth={sc.history_depth}")
    state_final = None
    screening = None
    _v_in_val = getattr(V_q, "values", V_q)
    _teardown_done = [False]

    def _teardown_sc_screening_resources() -> None:
        if _teardown_done[0]:
            return
        _teardown_done[0] = True
        from common import collectives as _coll
        from .ppm_pipeline import release_la_workspace
        from .restart_q_storage import (
            clear_bare_lr_channels,
            take_lr_channels,
            take_pre_unfold,
        )
        from .tangential_screening import (
            release_coulomb_cache,
            release_resident_model,
        )

        _scr = (
            screening if screening is not None
            else (getattr(getattr(state_final, "outputs", None), "screening", None)
                  if state_final is not None else None)
        )
        if _scr is not None:
            for _w_art in (
                getattr(_scr, "static_w", None),
                getattr(_scr, "rpa_static_w", None),
                getattr(_scr, "ladder_static_w", None),
            ):
                _sw_val = getattr(_w_art, "values", _w_art)
                if _sw_val is not None and _sw_val is not _v_in_val:
                    if _coll.is_host_spill(_sw_val):
                        _coll.release_host_spill(_sw_val)
                    elif (isinstance(_sw_val, jax.Array)
                          and not isinstance(_sw_val, jax.core.Tracer)
                          and not _sw_val.is_deleted()):
                        _sw_val.delete()
        if inputs.screening_seed_cache is not None:
            _v_cached = inputs.screening_seed_cache.pop("_v_q_host", None)
            _vc_val = getattr(_v_cached, "values", _v_cached)
            if _vc_val is not None and _coll.is_host_spill(_vc_val):
                _coll.release_host_spill(_vc_val)
        take_pre_unfold("W0_qmunu")
        take_lr_channels()
        clear_bare_lr_channels()
        release_resident_model()
        release_coulomb_cache()
        release_la_workspace(mesh_xy)

    try:
        try:
            state_final, rms_history = run_self_consistency(
                state_init, inputs,
                max_iter=sc.max_iter, tol_ev=sc.tol_ev,
                history_depth=sc.history_depth,
            )
        finally:
            clear_psi_g_cache()
        verdict = state_final.convergence_verdict
        if verdict is None:
            raise RuntimeError(
                "GATE sc_missing_convergence_verdict: the last evaluated SC map "
                "returned no fixed-point verdict")
        _record_head_sigma_summary(inputs)
        _report_sc_convergence(verdict, n_maps=max(len(rms_history), 1),
                               one_map=sc.max_iter == 1)
        if sc.max_iter == 1:
            _record_sc(
                inputs, "  SC verdict: ONE-MAP DIAGNOSTIC (convergence was not "
                f"requested); {verdict.summary()}")
        elif not verdict.converged:
            for line in verdict.nonconvergence_lines(
                    band_offset=int(inputs.band_slices.sigma.start),
                    n_maps=len(rms_history)):
                _record_sc(inputs, line)
            _record_sc(
                inputs, f"  SC verdict: NOT CONVERGED after {len(rms_history)} "
                f"GW map calls; {verdict.summary()}")
            raise RuntimeError(
                "GATE sc_fixed_point_not_converged: the SC iteration budget was "
                "exhausted without satisfying the protected-band fixed-point "
                f"criterion. {verdict.summary()} Per-map eqp0_iterNNNN.dat "
                "diagnostics were retained; no terminal "
                "QP result is reported as converged.")
        else:
            _record_sc(
                inputs, f"  SC verdict: CONVERGED after {len(rms_history)} GW "
                f"map calls; {verdict.summary()}")
        sigma_result = state_final.outputs.sigma_result
        screening = state_final.outputs.screening
        # A four-current (full_tangential) map carries its head inside the
        # accepted map's sector poles (``direct_photon_head``, rebuilt each map
        # from photon_head_state), never as iteration_head samples or static
        # head terms, so that model is the accepted final-map head.
        sector_head = (isinstance(screening.tangential, dict)
                       and screening.tangential.get("direct_photon_head") is not None)
        requires_iteration_head = not sector_head and (
            config.head.correction is HeadCorrection.FULL
            or str(config.sc.head_update) != "off")
        if requires_iteration_head and screening.iteration_head is None:
            raise RuntimeError(
                "GATE sc_final_map_requires_iteration_head: "
                "screening.iteration_head got: None; want: accepted final-map "
                "head samples for "
                f"head_correction={config.head.correction.value!r}, "
                f"sc_head_update={config.sc.head_update!r}; why: final QSGW "
                "artifacts must carry the response from the accepted map.")
        requires_static_head_terms = (
            not sector_head and bool(config.do_G0)
            and config.head.correction is not HeadCorrection.OFF)
        if requires_static_head_terms and screening.static_head_terms is None:
            raise RuntimeError(
                "GATE sc_final_map_requires_static_head_terms: "
                "screening.static_head_terms got: None; want: static Sigma-head "
                f"terms for do_G0={bool(config.do_G0)!r}, "
                f"head_correction={config.head.correction.value!r}; why: the "
                "accepted final map must supply every requested Sigma term.")
        _record_sc(
            inputs,
            f"  SC done: {len(rms_history)} GW map calls"
            + (f", final RMS ΔE = {rms_history[-1]:.4e} eV"
                if rms_history else " (one-shot)"))
        if screening.static_head_terms is not None:
            from .head_correction import format_static_head_diagnostics
            log.debug("  SC final map: " + format_static_head_diagnostics(
                screening.static_head_terms))

        # ONE FINAL-MAP RESTART WRITE.  No seed W is persisted before the loop:
        # a failed SC run therefore cannot leave W0_ready=true, and a successful
        # one writes the static W body together with the head samples produced by
        # the exact same accepted map.  ``persist_w0_and_head`` consumes the
        # matching fixed-name pre-unfold capture when IBZ storage is selected.
        # The tangential route has no static W body: its W0 is the accepted
        # final map's model evaluated at omega = 0 (``restart_static_w``), read
        # from the devices (the map's resident model) or from that map's retained
        # scratch generation.
        from .screening import driver_persists_w0
        mpa = config.compute_mode.is_pole_route
        persist_w0 = (
            driver_persists_w0(config.compute_mode, config)
            and (mpa or bool(getattr(config, "write_restart_tensors", True)))
        )
        if _driver_diagrams is ScreeningDiagrams.W_BSE:
            from .gw_output import (
                persist_ladder_w0, persist_w0_and_head,
                restart_tensor_writes_enabled, stamp_w0_route,
            )
            from file_io.commit_state import agreed_path_exists
            if (tensors_filename is not None
                    and restart_tensor_writes_enabled(config, tensors_filename)
                    and agreed_path_exists(tensors_filename, mesh=mesh_xy)):
                if screening.rpa_static_w is None:
                    raise RuntimeError(
                        "GATE persist_sc_requires_final_static_w: "
                        "screening.rpa_static_w got: None for SC w_bse; want: "
                        "accepted final-map RPA static rung W0_rpa.")
                rpa_config = dataclasses.replace(
                    config,
                    screening=dataclasses.replace(
                        config.screening, diagrams=ScreeningDiagrams.W_RPA))
                with timing.section("gw_jax.persist_w0"):
                    persist_w0_and_head(
                        screening.rpa_static_w,
                        tensors_filename=tensors_filename,
                        head_resolver=head_resolver,
                        iteration_head=screening.rpa_static_head,
                        config=rpa_config, meta=meta, mesh_xy=mesh_xy,
                        sym=sym, centroid_indices=centroid_indices,
                        static_head_only=True, print_fn=print_fn)
                stamp_w0_route(tensors_filename, config)
                if screening.ladder_static_w is not None:
                    with timing.section("gw_jax.persist_ladder_w0"):
                        persist_ladder_w0(
                            screening.ladder_static_w,
                            tensors_filename=tensors_filename,
                            head_resolver=(screening.iteration_head or head_resolver),
                            config=config, meta=meta, mesh_xy=mesh_xy,
                            sym=sym, centroid_indices=centroid_indices,
                            print_fn=print_fn)
                else:
                    from common.production_report import emit_milestone as _emit_ms_w0
                    log.info(
                        "  SC Ladder W(0) NOT stored: this route holds no static "
                        "ladder role (compute_mode = tangential); final-map RPA "
                        "W0_qmunu retained.")
                    _emit_ms_w0(
                        "Retained final-map RPA W0_qmunu (ladder W(0) not stored on tangential route)",
                        details=(("note", "tangential route holds no static ladder role; final-map RPA W0_qmunu persisted"),),
                    )
        elif persist_w0:
            final_w = screening.tangential if mpa else screening.static_w
            if final_w is None:
                raise RuntimeError(
                    "GATE persist_sc_requires_final_static_w: "
                    f"screening.{'tangential' if mpa else 'static_w'} got: "
                    "None; want: the accepted final-map static W body (its "
                    "tangential model on compute_mode = tangential); why: restart "
                    "persistence must not write head samples without their "
                    "matching W.")
            _v_q_persist = (
                inputs.screening_seed_cache.get("_v_q_host")
                if inputs.screening_seed_cache is not None else None
            )
            persist_static_w0_artifact(
                config.compute_mode,
                dict(static=screening.static_w, tangential=screening.tangential,
                     iteration_head=screening.iteration_head),
                V_q if _v_q_persist is None else _v_q_persist,
                tensors_filename=tensors_filename,
                head_resolver=head_resolver, iteration_head=screening.iteration_head,
                head_source=(screening.iteration_head or head_resolver),
                config=config, meta=meta, mesh_xy=mesh_xy, sym=sym,
                centroid_indices=centroid_indices, material_class=material_class,
                print_fn=print_fn)
        # Drop W0, _v_q_host, _SINK, tangential caches, and cuSOLVERMp workspace
        # BEFORE qsgw_dipole / WFN_qp.h5 dumps so post-SC writes run at minimal memory.
        _teardown_sc_screening_resources()
    finally:
        _teardown_sc_screening_resources()
    qsgw_dipole_path = None
    if screening.qsgw_velocity is not None and bool(config.debug.write_wfn_h5):
        from common.production_report import emit_file_written as _emit_fw
        from .qsgw_head import QSGW_DIPOLE_FILE, write_qsgw_dipole
        v_qsgw, U_qsgw, e_qsgw, nb_qsgw = screening.qsgw_velocity
        qsgw_dipole_path = os.path.join(input_dir, QSGW_DIPOLE_FILE)
        _t_dip_qsgw = time.perf_counter()
        with timing.section("sc.write_artifacts"):
            write_qsgw_dipole(
                qsgw_dipole_path, v_qsgw, U_qsgw,
                e_qsgw, nb_logical=nb_qsgw, mesh=mesh_xy, print_fn=print_fn)
        _emit_fw(
            QSGW_DIPOLE_FILE, os.path.abspath(qsgw_dipole_path),
            elapsed_s=time.perf_counter() - _t_dip_qsgw,
            dims=f"nb = {int(nb_qsgw)} (QSGW accepted-map velocity)",
        )
        del v_qsgw, U_qsgw, e_qsgw
    screening = dataclasses.replace(
        screening, static_w=None, tangential=None, qsgw_velocity=None,
        rpa_static_w=None, rpa_static_head=None, ladder_static_w=None)
    state_final = dataclasses.replace(
        state_final,
        outputs=dataclasses.replace(
            state_final.outputs,
            screening=screening,
        ),
    )

    # Post-SC dumps: write the converged sigma_mnk.h5 FIRST (mode='w'),
    # then append /qp_rotations directly inside sigma_mnk.h5 (and optionally
    # WFN_qp.h5).  Intermediate SC iterations skipped the H5 write, so this
    # is the single end-of-run write.  Writing sigma_mnk.h5 before
    # dump_qp_wfn_artifacts guarantees /qp_rotations lands inside the
    # converged sigma_mnk.h5 without ever creating a standalone
    # qp_wfn_rotations.h5 file.
    sigma_omega_h5_path = dump_sigma_omega_h5_final(
        state_final, config=config, meta=meta, mesh_xy=mesh_xy,
        input_dir=input_dir, sym=sym,
        exact_hartree_dft=state_final.outputs.exact_hartree_dft,
        sigma_basis_U=state_final.outputs.sigma_basis_U,
        print_fn=print_fn,
    )
    with timing.section("sc.write_artifacts"):
        _t_dump = time.perf_counter()
        _, _rot_p, _, _ = dump_qp_wfn_artifacts(
            state_final, n_occ=int(meta.nelec), mesh_xy=mesh_xy,
            kstar=kstar_io, state_on_ibz=kstar is not None,
            wfn=wfn, sym=sym, band_slices=band_slices, kgrid=meta.kgrid,
            logical_band_stop=int(meta.b_id_4_user),
            output_dir=input_dir,
            sigma_h5_path=sigma_omega_h5_path,
            replace_existing=(sigma_omega_h5_path is None),
            qp_rotations_k_storage=config.qp_rotations_k_storage,
            write_wfn_h5=bool(config.debug.write_wfn_h5),
            print_fn=print_fn,
            clamp_tol=float(config.occupation_clamp_tol),
            config=config,
        )
        if int(meta.rank) == 0:
            from common.production_report import emit_file_written as _emit_fw
            if _rot_p and os.path.isfile(_rot_p):
                _emit_fw(
                    "sigma_mnk.h5 (/qp_rotations)", os.path.abspath(_rot_p),
                    elapsed_s=time.perf_counter() - _t_dump,
                    dims=f"bands [{int(band_slices.b0) + 1}:{int(band_slices.b3)}] (SC accepted map)",
                )
            _wfn_qp_p = os.path.join(input_dir, "WFN_qp.h5")
            if bool(config.debug.write_wfn_h5) and os.path.isfile(_wfn_qp_p):
                _emit_fw(
                    "WFN_qp.h5", os.path.abspath(_wfn_qp_p),
                    dims=f"bands [1:{int(meta.b_id_4_user)}] (SC quasiparticle wavefunctions)",
                )
    rotations_written = True
    if qsgw_dipole_path is not None and bool(config.debug.write_wfn_h5):
        # dipole_qsgw.h5 is WFN_qp's velocity: stamp it so a GW run on
        # WFN_qp authenticates it as its dipole.h5.
        from .qsgw_head import stamp_qsgw_dipole_provenance
        stamp_qsgw_dipole_provenance(
            qsgw_dipole_path, wfn_qp_path=os.path.join(input_dir, "WFN_qp.h5"),
            config=config, wfn=wfn, meta=meta, print_fn=print_fn)
    # THE SC EIGENVALUES: the accepted map's output, as its eqp snapshot
    # wrote them.  The driver's generic writer writes no eqp pair for SC, and
    # the gap report reads this same array.
    _write_sc_result_eqp(
        inputs, state_final, call_index=max(len(rms_history) - 1, 0),
        eqp_paths=(config.paths.eqp0_file, config.paths.eqp1_file))
    qp_energies_ry = np.asarray(state_final.map_output_ev) / RYD_TO_EV

    # Rotate every QP-basis SigmaResult field back to the DFT basis.
    # The Σ matrices live in the basis of the wfn bundle the last
    # ``compute_sigma_xc`` call ran in — the basis DEFINED by
    # ``state.outputs.sigma_basis_U``.  Downstream driver code (H build +
    # eigh, writer, freq_debug) is written for DFT-basis matrices
    # (kin_ion is DFT basis throughout).
    # PLACED ONCE, FOR ALL FIVE ROTATIONS, at ``band_rotation_spec`` —
    # the layout ``_rotate_to_dft_basis`` contracts in and the layout
    # every producer of this array already emits, so on the default SC
    # path this is a no-op ``device_put``.  It is NOT dead: ``jnp.asarray``
    # alone is wrong for the HOST U the k-star broadcast leaves on a
    # reduced k-set — it builds a SINGLE-DEVICE array, which is an
    # operand-sharding error against the mesh-sharded Σ at P>1 rather
    # than a slow success — and plain ``jax.device_put`` of a host array
    # fires the hidden replica ``assert_equal`` all-gather.  ``_place``
    # routes each kind correctly; only the spec changed.
    U = state_final.outputs.sigma_basis_U
    from runtime.padding import pad_square, padded_axis, strip_axis
    static_axis = None
    if sigma_result.sigma_band_axis is None:
        spec = _band_rotation_spec()
        static_axis = padded_axis(
            int(U.shape[-1]), mesh_xy, name="static Sigma final rotation",
            specs=((spec, 1), (spec, 2)))
        if static_axis.pad:
            U = pad_square(U, static_axis, pad_diagonal=1.0)
    # An eigh-stripped logical device rotation can have uneven band axes.
    # Keep its existing placement until the Sigma receipt pads it below;
    # the logical-only contractions constrain their temporaries inside jit.
    if not (isinstance(U, jax.Array)
            and sigma_result.sigma_band_axis is not None
            and sigma_result.sigma_band_axis.pad > 0):
        U = _place(U, mesh_xy, _band_rotation_spec())
    def _rotate_final(O):
        if static_axis is not None and static_axis.pad:
            O = pad_square(O, static_axis)
        out = _rotate_to_dft_basis(O, U, mesh=mesh_xy, replicated=False)
        if static_axis is not None and static_axis.pad:
            out = strip_axis(strip_axis(out, static_axis, axis=-1),
                             static_axis, axis=-2)
        return out
    U_sigma = U
    if sigma_result.sigma_band_axis is not None:
        U_sigma = _place(
            pad_square(
                U, sigma_result.sigma_band_axis, pad_diagonal=1.0),
            mesh_xy, _band_rotation_spec())
    sigma_c_omega_dft = (
        # Donated: the QP-basis cube has no reader past this line
        # (dump_sigma_omega_h5_final wrote it above; the SC loop's cells and
        # the edge/Z diagnostics ran before this frame; the driver reads
        # only sigma_result_dft), so the two cubes are never both resident.
        _rotate_sigma_omega_cube(
            sigma_result.sigma_c_omega_kij_ry, U_sigma,
            mesh=mesh_xy, to_qp=False, donate=True)
        if sigma_result.sigma_c_omega_kij_ry is not None else None)
    sigma_c_at_dft_dft = (
        _sigma_c_at_dft_diag_from_dft_cube(
            sigma_c_omega_dft, sigma_result,
            mesh=mesh_xy, print_fn=print_fn)
        if sigma_c_omega_dft is not None else None)
    # These are diagnostics only.  Avoid an extra U-sized |U|^2 temporary and
    # five distributed contractions on the default path where no debug table
    # consumes them; when enabled, build the weight once and share it.
    static_head_terms_dft = head_sigma_diag_dft = None
    if bool(config.debug.sigma_freq_debug_output):
        static_head_terms_dft, head_sigma_diag_dft = _final_head_diagonals_to_dft(
            state_final.outputs.screening.static_head_terms,
            # The grid's head diagonal (sigma_omega_grid_debug); on shell no
            # debug table reads a DFT-basis head diagonal.
            (sigma_result.head_sigma_diag_w_kn_ry
             if sigma_result.sigma_c_omega_kij_ry is not None else None), U, mesh=mesh_xy,
            pad_axis=static_axis)
    exact_hartree_dft = state_final.outputs.exact_hartree_dft
    if exact_hartree_dft is None:
        sig_h = _rotate_final(sigma_result.v_h_kij_ry)
        v_h_scalar = _rotate_final(sigma_result.v_h_scalar_kij_ry)
        h_transverse = (
            _rotate_final(sigma_result.h_transverse_kij_ry)
            if sigma_result.h_transverse_kij_ry is not None else None)
    else:
        # Already contracted with the unrotated DFT orbitals.  Rotating this
        # through the Sigma-basis U would be a second, erroneous basis change.
        v_h_scalar = exact_hartree_dft.scalar_dft
        h_transverse = exact_hartree_dft.transverse_dft
        sig_h = exact_hartree_dft.total
    sig_x = _rotate_final(sigma_result.sigma_x_kij_ry)
    sigma_xc_dft = _rotate_final(sigma_result.sigma_xc_kij_ry)
    sigma_total = sigma_xc_dft + sig_h
    sigma_result_dft = dataclasses.replace(
        sigma_result,
        v_h_kij_ry=sig_h,
        v_h_scalar_kij_ry=v_h_scalar,
        h_transverse_kij_ry=h_transverse,
        hartree_omitted=False,
        sigma_x_kij_ry=sig_x,
        sigma_xc_kij_ry=sigma_xc_dft,
        sigma_c_omega_kij_ry=sigma_c_omega_dft,
        sigma_c_at_dft_diag_ev=sigma_c_at_dft_dft,
        sigma_sx_kij_ry=(
            _rotate_final(sigma_result.sigma_sx_kij_ry)
            if sigma_result.sigma_sx_kij_ry is not None else None),
        sigma_coh_kij_ry=(
            _rotate_final(sigma_result.sigma_coh_kij_ry)
            if sigma_result.sigma_coh_kij_ry is not None else None),
        sigma_lorentz_skij_ry=(
            jnp.stack([
                _rotate_final(sigma_result.sigma_lorentz_skij_ry[sector])
                for sector in range(3)
            ]) if sigma_result.sigma_lorentz_skij_ry is not None else None),
        # The un-extrapolated N₃ twin travels with its partner or not at all.
        # It is None on every non-extrapolating run; when it is present,
        # leaving it in the QP basis while ``sigma_xc_kij_ry`` beside it is
        # rotated is exactly the silent-basis-mismatch this seam exists to
        # prevent — and it would show up as a "band-extrapolation correction"
        # that was mostly the basis difference.
        sigma_xc_kij_ry_unextrap=(
            _rotate_final(sigma_result.sigma_xc_kij_ry_unextrap)
            if sigma_result.sigma_xc_kij_ry_unextrap is not None else None),
        # The raw Σ_c diagonals are QP-basis diagonals, which cannot be
        # rotated; SC output has no raw columns (the band-extrapolation
        # eqp report above is SC's raw-vs-tail record).
        sigma_c_omega_diag_unextrap_ry=None,
        sigma_c_at_dft_diag_unextrap_ev=None,
        # The on-shell Sigma is tied to the QP basis's band indices (no
        # rotation acts on it): the DFT-basis output carries none, and
        # sigma_diag.dat names the omitted Sigma_c(E_DFT) at write; the grid's
        # DFT-basis Sigma_c(E_DFT) (sigma_omega_grid_debug) is its own.
        sigma_c_on_shell=None,
        sigma_c_on_shell_diag=None,
        sigma_c_on_shell_diag_unextrap=None,
        sigma_omega_h5_path=sigma_omega_h5_path,
        # Preserve the dynamic finalize's own omega reference (e.g. fixed-N mu
        # on a metal); only static modes leave it None and default to wfn.efermi.
        efermi_dft_ev=(sigma_result.efermi_dft_ev
                       if sigma_result.efermi_dft_ev is not None
                       else float(wfn.efermi) * RYD_TO_EV),
    )
    # Converged, with its terminal files written: nothing is left to continue.
    retire_sc_checkpoint(input_dir)
    return SCDriverResult(
        sigma_result_dft=sigma_result_dft,
        sigma_total_dft=sigma_total,
        qp_energies_ry=qp_energies_ry,
        rms_history_ev=rms_history,
        rotations_written=rotations_written,
        static_head_terms_dft=static_head_terms_dft,
        head_sigma_diag_dft_w_kn_ry=head_sigma_diag_dft,
    )


def final_qp_eigenstates(
    state: SCState, *, n_occ: int, mesh_xy: Mesh,
    state_capacity: float | None = None,
    clamp_tol: float = _OCCUPATION_CLAMP_TOL_DEFAULT,
    keep_sharded: bool = False,
    config=None,
) -> tuple[np.ndarray, np.ndarray | jax.Array, float]:
    """Diagonalise the converged ``state.H_qp_dft`` and return the QP eigenstates.

    When ``keep_sharded=True`` and ``nb`` divides the 2-D mesh, returns ``U``
    2-D band-sharded at ``P(None, 'x', 'y')`` via :func:`_sc_eigh_bands`
    (avoiding a full ``O(nk * nb^2)`` host gather on 10k-band SC runs).
    Default ``keep_sharded=False`` returns host NumPy arrays for compatibility
    with serial host callers.
    """
    nb = int(state.H_qp_dft.shape[-1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    can_shard = (keep_sharded and nb % px == 0 and nb % py == 0)
    if can_shard:
        if config is not None:
            kind = _resolve_sc_eigh(
                nb, mesh_xy, config, print_fn=lambda *_a, **_k: None,
                nk=int(state.H_qp_dft.shape[0]))
            E_ry, U = _sc_eigh_bands(
                state.H_qp_dft, kind=kind, mesh_xy=mesh_xy, config=config)
            efermi_ry = _midgap_efermi(E_ry, n_occ)
        else:
            E_ry, U, efermi_ry = _diagonalize_and_get_efermi(
                state.H_qp_dft, n_occ, mesh_xy, u_spec=_band_rotation_spec())
        U = _place(U, mesh_xy, _band_rotation_spec())
    else:
        E_ry, U, efermi_ry = _diagonalize_and_get_efermi(
            state.H_qp_dft, n_occ, mesh_xy)
    if (state.occupation_state is not None
            and str(state.occupation_state.smearing_family) in ("mp1", "fd")):
        efermi_ry = float(state.occupation_state.mu_ry)
    from common.collectives import gather_to_host
    E_host = np.asarray(
        gather_to_host(E_ry) if isinstance(E_ry, jax.Array) else E_ry,
        dtype=np.float64)
    if can_shard:
        return E_host, U, float(efermi_ry)
    _guard_replicated_band_gather(U, mesh_xy, where="final_qp_eigenstates")
    U_host = np.asarray(
        gather_to_host(U) if isinstance(U, jax.Array) else U,
        dtype=np.complex128)
    return E_host, U_host, float(efermi_ry)


def _loop_arrays_on_full_bz(arrays, *, kstar, state_on_ibz: bool):
    """The loop's band-index arrays on full BZ, preserving 2-D band sharding."""
    if kstar is None or kstar.is_identity or not state_on_ibz:
        return [a if _is_sharded_array(a) else np.asarray(a) for a in arrays]
    return [
        kstar.broadcast(a) if _is_sharded_array(a)
        else np.asarray(kstar.broadcast(np.asarray(a)))
        for a in arrays
    ]


def dump_sigma_omega_h5_final(
    state: SCState, *,
    config,
    meta,
    mesh_xy: Mesh,
    input_dir: str,
    sym=None,
    exact_hartree_dft: SCExactHartree | None = None,
    sigma_basis_U=None,
    print_fn: Callable = print,
) -> str | None:
    """Write the converged ``sigma_mnk.h5`` once after SC convergence.

    Pulls the loop-k-set on-shell Σ_c from
    ``state.outputs.sigma_result``
    (which the iteration map captures from each
    :func:`compute_sigma_xc` call but does NOT write to disk during SC
    iterations — see the ``write_sigma_omega_h5=False`` flag in
    :func:`gw_iteration_map`).  Replaces ~30 redundant per-iteration
    writes with a single end-of-run write.

    Returns the on-disk path (or ``None`` for static modes, which hold no
    on-shell Σ_c).
    """
    sigma_result = (
        state.outputs.sigma_result if state.outputs is not None else None)
    if sigma_result is None or (sigma_result.sigma_c_omega_kij_ry is None
                                and sigma_result.sigma_c_on_shell is None):
        return None
    if exact_hartree_dft is not None:
        if sigma_basis_U is None:
            raise ValueError(
                "dump_sigma_omega_h5_final: caller-owned exact Hartree "
                "requires the DFT-to-Sigma basis rotation")
        # The dynamic cube stays in the last map's QP basis.  The live direct
        # field was contracted directly in DFT basis, so rotate its two
        # components INTO that QP basis once for this file rather than
        # mixing bases or repeating the rotation on every SC iteration.
        # Use the cube's carrier before placing uneven logical band axes.
        from runtime.padding import pad_square
        band_axis = sigma_result.sigma_band_axis
        U = sigma_basis_U
        scalar_dft = exact_hartree_dft.scalar_dft
        transverse_dft = exact_hartree_dft.transverse_dft
        if band_axis is not None:
            U = pad_square(U, band_axis, pad_diagonal=1.0)
            scalar_dft = pad_square(scalar_dft, band_axis)
            if transverse_dft is not None:
                transverse_dft = pad_square(transverse_dft, band_axis)
        U = _place(U, mesh_xy, _band_rotation_spec())
        scalar_qp = _rotate_fixed_matrix(
            scalar_dft, U, mesh=mesh_xy, to_qp=True)
        transverse_qp = (
            _rotate_fixed_matrix(
                transverse_dft, U,
                mesh=mesh_xy, to_qp=True)
            if transverse_dft is not None else None)
        total_qp = (scalar_qp if transverse_qp is None
                    else scalar_qp + transverse_qp)
        import dataclasses
        sigma_result = dataclasses.replace(
            sigma_result,
            v_h_kij_ry=total_qp,
            v_h_scalar_kij_ry=scalar_qp,
            h_transverse_kij_ry=transverse_qp,
            hartree_omitted=False)
    from .dynamic_sigma import write_sigma_omega
    from .qsgw_utils import write_qsgw_sigma_cube

    # The final cube may contain support added for a promoted multiplet.
    # Its own frequency axis, not the initial requested support, owns I/O.
    config = replace(config, sc_omega_grid_ev=tuple(
        float(x) for x in sigma_result.omega_grid_ev))

    # Sigma already crossed the map's one k-set seam with every retained
    # table.  The terminal writer stamps those star-wedge rows directly; it
    # must not select them a second time.
    star_already_selected = (
        sigma_result.kset == SIGMA_KSET_STAR_WEDGE)
    path = write_sigma_omega(
        (sigma_result.sigma_c_omega_kij_ry if sigma_result.sigma_c_omega_kij_ry is not None
         else sigma_result.sigma_c_on_shell),
        sig_x=sigma_result.sigma_x_kij_ry,
        sig_h=sigma_result.v_h_kij_ry,
        v_h_scalar=sigma_result.v_h_scalar_kij_ry,
        h_transverse=sigma_result.h_transverse_kij_ry,
        config=config, input_dir=input_dir,
        meta=meta, mesh_xy=mesh_xy,
        # THE CONVERGED CUBE'S OWN ω REFERENCE, carried on the result the
        # cube came from.  Recomputing it here would be a second opinion
        # about the axis this file writes, and on the metal path the two
        # conventions differ by a measured 2.79 eV (audit A2).
        omega_reference_ev=sigma_result.efermi_dft_ev,
        omega_reference_provenance=sigma_result.omega_reference_provenance,
        # AND THE SPECTRUM IT WAS EVALUATED AT, carried on the same result
        # for the same reason.  Under self-consistency this is the converged
        # QP spectrum, NOT E_DFT, and the file used to say nothing -- so a
        # from-disk `eqp_bgw.make_eqp_bgw` reassembly of an SC run silently
        # re-centred eqp1's linearization at E_DFT, which is a different
        # calculation.  Relative to this cube's own omega reference, one
        # subtraction, the same one the finalize made.
        # Both halves or neither: the relative spectrum is meaningless
        # without the reference it is relative to, and a half-stamped file
        # would be worse than an unstamped one -- a reader cannot tell that
        # the zero is missing.
        eval_energies_rel_ev=(
            None if (sigma_result.e_eval_ev is None
                     or sigma_result.efermi_dft_ev is None)
            else np.asarray(sigma_result.e_eval_ev, dtype=np.float64)
            - float(sigma_result.efermi_dft_ev)),
        eval_energies_provenance="self_consistent_qp",
        omega_coverage=sigma_result.omega_coverage,
        band_axis=sigma_result.sigma_band_axis,
        sym=sym, star_already_selected=star_already_selected,
        print_fn=print_fn,
    )
    log.debug(f"  Σ_c(ω) tensor: {path}")
    # THE QSGW CUBE, WRITTEN WHERE IT IS STILL IN ITS OWN BASIS.  Under
    # self-consistency ``sigma_xc_kij_ry`` is Σ_x + Σ_c^QSGW built from
    # ``wfns_qp``, i.e. the QP basis — the same basis the Σ_c(ω) cube
    # above was written in.  ``run_sc_driver`` rotates its separate output
    # copy
    # ``sigma_xc_kij_ry`` back to the DFT basis a few frames below this
    # call, and appending it AFTER that would put one DFT-basis matrix in
    # a file of QP-basis ones with matching shape, dtype and stamp.
    # Nothing downstream would notice; this seam is the reason it cannot
    # happen.  It carries the same loop k-set as the cubes above and is
    # stamped without another extraction.
    write_qsgw_sigma_cube(
        path, sigma_result.sigma_xc_kij_ry,
        config=config, star_already_selected=star_already_selected,
        print_fn=print_fn)
    return path


def dump_qp_wfn_artifacts(
    state: SCState, *,
    n_occ: int,
    mesh_xy: Mesh,
    kstar=None,                          # IBZ <-> full BZ map (KStarMap)
    state_on_ibz: bool = False,          # k-set ``state.H_qp_dft`` is on
    wfn,                                 # WFNReader (source of base coeffs + crystal)
    sym,                                 # SymMaps (full-BZ k-list + kirr_fullids)
    band_slices,
    logical_band_stop: int | None = None,
    kgrid,                               # (nkx, nky, nkz)
    output_dir: str,
    sigma_h5_path: str | None = None,
    replace_existing: bool = False,
    qp_rotations_k_storage: str = "auto",
    write_wfn_h5: bool = False,
    print_fn: Callable = print,
    clamp_tol: float = _OCCUPATION_CLAMP_TOL_DEFAULT,
    eigensystem=None,
    config=None,
) -> tuple[str | None, str, float, np.ndarray]:
    """Write canonical SC U/E into ``sigma_mnk.h5`` (``/qp_rotations``) and optionally ``WFN_qp.h5``.

    Diagonalises ``state.H_qp_dft`` once (unless ``eigensystem`` is supplied),
    forwarding ``config`` so distributed eigh is used on large ``nb``.
    Then writes and validates:
    * ``WFN_qp.h5`` (when ``write_wfn_h5``) on the **file wedge** via
      ``reduce_full_bz_to_file_wedge`` (never ``KStarMap.select``, which is the
      star wedge);
    * ``sigma_mnk.h5`` ``/qp_rotations`` (collectively when ``U`` stays
      2-D band-sharded), appending in-place when ``sigma_mnk.h5`` already
      exists unless ``replace_existing=True``.

    Returns ``(qp_wfn_path, qp_rotations_path, efermi_ry, enk_loop_ry)``.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import (
        reduce_full_bz_to_file_wedge, unfold_file_wedge_to_full_bz)

    from file_io.qp_wfn import write_qp_wfn_h5
    from file_io.restart_bundle import validate_qp_rotations_artifact

    from psp.dft_scalars import spin_degeneracy_factor
    enk_loop_ry, U_loop, efermi_ry = (
        eigensystem if eigensystem is not None else final_qp_eigenstates(
            state, n_occ=n_occ, mesh_xy=mesh_xy,
            state_capacity=float(spin_degeneracy_factor(wfn)),
            clamp_tol=float(clamp_tol), keep_sharded=True,
            config=config))
    enk_full_ry, U_full = _loop_arrays_on_full_bz(
        (enk_loop_ry, U_loop), kstar=kstar, state_on_ibz=state_on_ibz)
    u_is_sharded = isinstance(U_full, jax.Array) and _is_sharded_array(U_full)
    # Full BZ → file wedge, by name.  Keep U_wfn sharded on device when U_full is sharded.
    enk_wfn_ry = np.asarray(
        reduce_full_bz_to_file_wedge(wfn.symmetry(), np.asarray(enk_full_ry)))
    U_wfn = (reduce_full_bz_to_file_wedge(wfn.symmetry(), U_full)
             if u_is_sharded else
             np.asarray(reduce_full_bz_to_file_wedge(wfn.symmetry(), np.asarray(U_full))))
    nk_full = int(U_full.shape[0])
    nk_wfn_got, nk_wfn_want = int(U_wfn.shape[0]), int(wfn.nkpts)
    # State the two k-sets rather than letting a mismatch surface as a
    # shape error two frames down (that is how this was found: "U shape
    # (16, 128, 128) inconsistent with (nk=10, nb_active=128)").
    if (nk_wfn_got != nk_wfn_want
            or nk_full != int(sym.unfolded_kpts.shape[0])):
        raise ValueError(
            f"dump_qp_wfn_artifacts: k-set placement failed — loop nk="
            f"{int(U_loop.shape[0])} (on_ibz={state_on_ibz}) gave "
            f"WFN_qp nk={nk_wfn_got} (need wfn.nkpts={nk_wfn_want}) and "
            f"rotations nk={nk_full} (need full BZ "
            f"{int(sym.unfolded_kpts.shape[0])}); kstar={kstar!r}")
    log.debug(f"  QP dump k-sets: WFN_qp {nk_wfn_got} (file wedge), "
             f"rotations {nk_full} (full BZ), "
             f"loop {int(U_loop.shape[0])}"
             f"{' (star wedge)' if state_on_ibz else ' (full BZ)'}")
    from file_io.commit_state import agreed_path_exists
    from file_io.paths import SIGMA_MNK_FILENAME
    from file_io.qp_wfn import QP_ROTATIONS_GROUP
    qp_wfn_path = os.path.join(output_dir, "WFN_qp.h5")
    qp_rot_path = (
        str(sigma_h5_path) if sigma_h5_path
        else os.path.join(output_dir, SIGMA_MNK_FILENAME)
    )
    dft_file_ry = np.asarray(wfn.energies[0], dtype=np.float64)
    enk_full_base_ry = None
    tail_fit = (state.outputs.tail_scissor_fit
                if state.outputs is not None else None)
    if tail_fit is not None:
        if logical_band_stop is None:
            raise ValueError(
                "dump_qp_wfn_artifacts: logical_band_stop is required "
                "when the final SC map used a tail scissor.")
        enk_full_base_ry = apply_conduction_scissor_to_tail(
            dft_file_ry * RYD_TO_EV, tail_fit,
            tail_start=int(band_slices.b3),
            logical_stop=int(logical_band_stop),
        ) / RYD_TO_EV

    final_energies_full_ry = None
    final_occ_state = None
    occupations_wfn = None
    if (state.occupation_state is not None
            and str(state.occupation_state.smearing_family) in ("mp1", "fd")):
        if logical_band_stop is None:
            raise ValueError(
                "dump_qp_wfn_artifacts: a metallic final occupation solve "
                "requires logical_band_stop.")
        enk_full_base_full_ry = np.asarray(
            unfold_file_wedge_to_full_bz(
                wfn.symmetry(),
                dft_file_ry if enk_full_base_ry is None else enk_full_base_ry),
            dtype=np.float64)
        final_energies_full_ry = enk_full_base_full_ry.copy()
        final_energies_full_ry[:, int(band_slices.b0):int(band_slices.b3)] = (
            np.asarray(enk_full_ry, dtype=np.float64))
        from .efermi import assert_fixed_n, solve_smearing_occupations
        st = state.occupation_state
        nk_occ = int(final_energies_full_ry.shape[0])
        weights_full = np.full(nk_occ, 1.0 / float(nk_occ), dtype=np.float64)
        mu_final_ry, occupations_full = solve_smearing_occupations(
            final_energies_full_ry,
            weights_full,
            float(st.n_electrons),
            float(st.smearing_width_ry),
            family=str(st.smearing_family),
            state_capacity=float(spin_degeneracy_factor(wfn)),
            logical_nband=(int(band_slices.b3) if str(st.smearing_family) == "fd"
                           else int(logical_band_stop)),
            clamp_tol=float(clamp_tol),
        )
        final_occ_state = OccupationState(
            f_kn=occupations_full,
            mu_ry=float(mu_final_ry),
            smearing_family=str(st.smearing_family),
            smearing_width_ry=float(st.smearing_width_ry),
            n_electrons=float(st.n_electrons),
        )
        _assert_empty_scissor_tail(
            final_energies_full_ry, final_occ_state,
            int(band_slices.b3), int(logical_band_stop))
        assert_fixed_n(
            final_occ_state, weights_full,
            state_capacity=float(spin_degeneracy_factor(wfn)))
        occupations_wfn = np.asarray(reduce_full_bz_to_file_wedge(
            wfn.symmetry(), np.asarray(final_occ_state.f_kn)),
            dtype=np.float64)
        efermi_ry = float(final_occ_state.mu_ry)
        log.info(
            "  State occupations: fixed-N "
            f"{final_occ_state.smearing_family}, "
            f"mu={efermi_ry * RYD_TO_EV:.6f} eV, "
            f"hash={final_occ_state.occ_hash}")

    sc_seed_policy = None
    if getattr(state, "partition", None) is not None:
        mask_shape = (int(U_full.shape[0]), int(U_full.shape[-1]))
        protected_full = np.broadcast_to(
            np.asarray(state.partition.protected_mask, dtype=bool), mask_shape)
        in_range_full = np.broadcast_to(
            np.asarray(state.partition.in_range_mask, dtype=bool), mask_shape)
        # The file schema keeps the active_scissor slot; the SC loop has no
        # active-window scissor, so it is always written empty.
        sc_seed_policy = {
            "protected_mask": np.asarray(protected_full, dtype=bool),
            "in_range_mask": np.asarray(in_range_full, dtype=bool),
            "active_scissor": None,
        }

    provenance_kwargs = {}
    if config is not None and getattr(config, "qp_solver", None) is not None:
        from .gw_config import qp_solver_semantics
        _sem = qp_solver_semantics(config.qp_solver)
        provenance_kwargs = {
            "qp_solver": getattr(config.qp_solver, "value", config.qp_solver),
            "qp_energy_definition": _sem.energy_definition,
            "sigma_eval_provenance": _sem.sigma_evaluation_provenance,
        }

    from common.collectives import (
        collective_atomic_file_transaction,
        rank0_atomic_file_transaction,
        rank0_transaction,
    )
    if write_wfn_h5:
        write_qp_wfn_h5(
            qp_wfn_path, wfn=wfn,
            U_kmn=U_wfn, enk_active_qp_ry=enk_wfn_ry,
            band_start=band_slices.b0, band_stop=band_slices.b3,
            mesh=mesh_xy,
            enk_full_base_ry=enk_full_base_ry,
            occupations_kn=occupations_wfn,
            occupation_state=final_occ_state,
            **provenance_kwargs,
        )

    f_kn_host = (
        None if final_occ_state is None
        else np.asarray(jax.device_get(final_occ_state.f_kn))
    )

    def _write_qp_rotations(target_path, *, atomic_write: bool = False):
        _rot_spinor_kw = {}
        if getattr(wfn, "nspinor", None) is not None:
            _rot_spinor_kw["nspinor"] = int(wfn.nspinor)
        if config is not None and getattr(config, "bispinor", None) is not None:
            _rot_spinor_kw["bispinor"] = bool(config.bispinor)
        write_qp_rotations_artifact(
            target_path, U_mnk=U_full, E_qp_ry=enk_full_ry,
            band_start=band_slices.b0, band_stop=band_slices.b3,
            sym=sym, wfn=wfn, kgrid=kgrid, k_storage=qp_rotations_k_storage,
            print_fn=print_fn, mesh=mesh_xy if u_is_sharded else None,
            occupations_kn=f_kn_host,
            occupation_state=final_occ_state,
            enk_full_nk_ry=final_energies_full_ry,
            sc_seed_policy=sc_seed_policy,
            atomic=atomic_write,
            group=QP_ROTATIONS_GROUP,
            **_rot_spinor_kw,
            **provenance_kwargs,
        )

    def _validate_qp_rotations(target_path):
        if u_is_sharded:
            from file_io.restart_bundle import read_qp_rotations_metadata
            meta_chk = read_qp_rotations_metadata(target_path)
            if tuple(int(v) for v in meta_chk["band_range"].tolist()) != (
                    int(band_slices.b0), int(band_slices.b3)):
                raise ValueError("QP rotations metadata band_range mismatch")
            if tuple(int(v) for v in meta_chk["U_shape"][1:]) != (
                    int(U_full.shape[1]), int(U_full.shape[2])):
                raise ValueError("QP rotations U_mnk band shape mismatch")
            return
        validate_qp_rotations_artifact(
            target_path,
            U_mnk=U_full, E_qp_nk_rydberg=enk_full_ry,
            band_range=(band_slices.b0, band_slices.b3),
            kpoints_crys=sym.unfolded_kpts, kgrid=kgrid,
            enk_full_nk_ry=final_energies_full_ry,
            occupations_kn=f_kn_host,
            occupation_state=final_occ_state,
            sc_seed_policy=sc_seed_policy)

    append_existing = (
        not bool(replace_existing)
        and agreed_path_exists(qp_rot_path, is_file=True, mesh=mesh_xy)
    )
    if append_existing:
        if u_is_sharded:
            _write_qp_rotations(qp_rot_path, atomic_write=True)
            rank0_transaction(
                qp_rot_path, stage="qp_rotations_h5_validate",
                write=lambda: _validate_qp_rotations(qp_rot_path))
        else:
            def _append_and_validate():
                _write_qp_rotations(qp_rot_path, atomic_write=True)
                _validate_qp_rotations(qp_rot_path)

            rank0_transaction(
                qp_rot_path, stage="qp_rotations_h5_write",
                write=_append_and_validate)
    elif u_is_sharded:
        collective_atomic_file_transaction(
            qp_rot_path, stage="qp_rotations_h5_write",
            write=_write_qp_rotations, validate_file=_validate_qp_rotations)
    else:
        rank0_atomic_file_transaction(
            qp_rot_path, stage="qp_rotations_h5_write",
            write=_write_qp_rotations, validate_file=_validate_qp_rotations)
    if write_wfn_h5:
        log.info(f"  QP WFN:       {qp_wfn_path}")
    log.info(f"  QP rotations: {qp_rot_path} (/{QP_ROTATIONS_GROUP})")
    _ref_kind = ("fixed-N mu" if (state.occupation_state is not None
                 and str(state.occupation_state.smearing_family) in ("mp1", "fd"))
                 else "midgap")
    log.info(f"  State E_F ({_ref_kind}, eV): {efermi_ry * RYD_TO_EV:.6f}")
    return (qp_wfn_path if write_wfn_h5 else None, qp_rot_path, efermi_ry,
            enk_loop_ry)


__all__ = [
    "SCMapGain",
    "FixedSigmaEVSCResult",
    "SCInputs",
    "SCOutputs",
    "SCState",
    "gw_iteration_map",
    "load_head_velocity_source",
    "make_initial_state_from_dft",
    "make_initial_state_from_qp_rotations",
    "measure_sc_map_gain",
    "run_self_consistency",
    "run_sc_driver",
    "final_qp_eigenstates",
    "dump_qp_wfn_artifacts",
    "dump_sigma_omega_h5_final",
]
