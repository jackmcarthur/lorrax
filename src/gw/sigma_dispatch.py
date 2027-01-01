"""Mode-orthogonal Σ_xc dispatch.

A single entry point :func:`compute_sigma_xc` that the QSGW iteration
map calls regardless of compute mode (X_ONLY, COHSEX, GN_PPM, HL_PPM).
The dispatch decides which Σ kernel runs internally; the iteration map
sees one signature and one result type.

The dispatch is EXHAUSTIVE over ``gw_config.ComputeMode``: a mode with
no kernel here is refused by name, not absorbed by the last branch.
MPA has a branch below and is no longer gated at entry: its
``gw_config.UNIMPLEMENTED_MODES`` row was deleted once the metal pipeline
ran end to end.  The site-level refusals are the safety now — a metal plan
without an ``OccupationState`` is still refused by name.

Returned :class:`SigmaResult` always contains ``v_h_kij_ry``,
``sigma_x_kij_ry``, and a single ``sigma_xc_kij_ry`` representing the
total exchange-correlation contribution to ``H_QP = kin_ion + V_H +
Σ_xc``.  Dynamic-mode-only diagnostics (the on-shell Σ_c and its diagonals,
head decomposition) live as optional fields and are populated only when
the mode produces them.

Every band-indexed field comes back in the basis of the ``wfns`` bundle
this module was handed; the four field tuples beside the dataclass say
which of them a consumer sees in which basis.

The Σ kernels live under ``cohsex_sigma`` (static channels),
``ppm_pipeline`` (two-point PPM Σ_c), ``gw.mpa`` (multipole Σ_c) and
``qsgw_utils`` (the QSGW Hermitisation); this module orchestrates them
and owns the shared dynamic-Σ finalization seam
(:func:`finalize_dynamic_sigma`: head injection, the at-DFT read,
file write, QSGW build).
"""

from __future__ import annotations


from dataclasses import asdict, dataclass, replace
from functools import lru_cache, partial
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding

from common import timing
from common.log import get_logger, message

log = get_logger(__name__)

from common.collectives import device_put_process_local, device_put_process_local_cached
from common.units import RYD_TO_EV
from runtime.padding import PaddedAxis
from . import quadrature_log
from .gw_config import (
    BRACKET_SCHEME_DEFAULT, ComputeMode, SigmaChannel, coerce_compute_mode,
    band_extrapolation_is_consumable, band_tail_identity,
    mpa_sigma_runs_scalar_executor,
    mode_builds_channels, refuse_explicit_gij,
    refuse_unimplemented_compute_mode,
    packed_photon_replaces_charge_sigma, sigma_stage_modes,
    uses_dynamic_packed_photon_route, uses_static_photon_response)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

SIGMA_KSET_FULL_BZ = "full_bz"
SIGMA_KSET_STAR_WEDGE = "star_wedge"
SIGMA_KSETS = (SIGMA_KSET_FULL_BZ, SIGMA_KSET_STAR_WEDGE)


@dataclass(frozen=True)
class SigmaResult:
    """Outputs of one full Σ pipeline call.

    Always populated
    ----------------
    v_h_kij_ry           : (nk, nb, nb)   Total direct field ``V_H + H_T``.
                                          Exact G-space paths may retain the
                                          two-axis band sharding; consumers
                                          own any explicit gather.
    v_h_scalar_kij_ry    : (nk, nb, nb)   Scalar charge Hartree only
    h_transverse_kij_ry  : (nk, nb, nb)   Transverse current Hartree, or
                                          None for charge-only runs
    sigma_x_kij_ry       : (nk, nb, nb)   Bare exchange (replicated)
    sigma_xc_kij_ry      : (nk, nb, nb)   Exchange-correlation total going
                                          into ``H_QP = kin_ion + V_H + Σ_xc``.
                                          Static modes: Σ_SX + Σ_COH (with
                                          head).  Dynamic modes: Σ_x + Σ_c^QSGW.

    Static-mode-only (None in PPM)
    ------------------------------
    sigma_sx_kij_ry      : (nk, nb, nb)   Σ_SX with head
    sigma_coh_kij_ry     : (nk, nb, nb)   Σ_COH with head

    Dynamic-mode-only (None in static)
    ----------------------------------
    sigma_c_omega_kij_ry      : (nω, nk, nb, nb), sharded P(None,None,'x','y')
                                Full ω-grid Σ_c (post-head), only under
                                ``sigma_omega_grid_debug``; drives eqp1
                                Z-factor central difference there.
    sigma_c_on_shell          : ``ppm_sigma.OnShellSigma`` (post-head): the
                                QSGW pair (2, nk, nb, nb) at
                                P(None,None,'x','y') and the diagonal slots.
    sigma_c_on_shell_diag     : (4, nk, nb)  its eqp operand
                                (``eqp_bgw.ON_SHELL_*``): drives eqp0/eqp1.
    sigma_c_at_dft_diag_ev    : (nk, nb)  diag(Σ_c) at E_DFT (eV).
    omega_dft_rel_ev          : (nk, nb)  E_DFT − E_F (eV).
    e_eval_ev                 : (nk, nb)  the energies the QSGW ansatz
                                EVALUATED this Σ at — ``e_qp_ev``, i.e.
                                E_DFT for a one-shot call and the map's
                                input (converged, under self-consistency)
                                QP energies for an SC iteration.  eqp1's
                                linearization is centred here; see
                                ``eqp_bgw.assemble_eqp``.
    omega_grid_ev             : (nω,)     the sampled range's grid in eV
                                (only its extent is read: coverage).
    omega_grid_ry             : (nω,)     the same in Ry.
    head_sigma_diag_w_kn_ry   : Dynamic q→0 head diagonal, its closed form (``head_correction.HeadSigmaDiag``).
    sigma_omega_h5_path       : str       on-disk ``sigma_mnk.h5`` path.

    Basis
    -----
    Every band-indexed field is built in the basis of the ``wfns`` bundle
    ``compute_sigma_xc`` was handed.  Which basis that is, per field,
    after the object reaches a consumer: see the four tuples below.
    """

    v_h_kij_ry: jax.Array
    sigma_x_kij_ry: jax.Array
    sigma_xc_kij_ry: jax.Array
    v_h_scalar_kij_ry: jax.Array | None = None
    h_transverse_kij_ry: jax.Array | None = None
    #: Internal density-SC receipt.  When true the two V_H fields are a
    #: compact scalar-zero sentinel; the SC owner restores full matrices at
    #: both output seams.  Consumers must never infer omission from shape.
    hartree_omitted: bool = False
    sigma_sx_kij_ry: jax.Array | None = None
    sigma_coh_kij_ry: jax.Array | None = None
    #: Physical Sigma_xc split by Lorentz sector, axes
    #: (CC, CT+TC, TT, k, band, band).  Present only on bispinor routes.
    sigma_lorentz_skij_ry: jax.Array | None = None
    #: Exact final-block q=0 photon-head diagonals, already in the DFT
    #: output basis.  Axes are (term=X/SX/COH, sector=CC/CT+TC/TT, k, band).
    #: Non-full modes carry None; the debug writer supplies schema zeros.
    photon_head_sigma_diag_tskn_ry: jax.Array | None = None
    photon_head_sigma_basis: str | None = None
    #: The un-extrapolated (N₃, ordinary full-band) QSGW Σ_xc, populated only
    #: when ``use_band_extrapolation`` is driving this stage under
    #: ``sigma_freq_debug_output``.  ``sigma_xc_
    #: kij_ry`` is then the EXTRAPOLATED one and is what enters H; this twin
    #: exists so the driver can diagonalize both once per iteration and print
    #: the correction at the eqp level.  None everywhere else, which is what
    #: keeps the default path's object graph unchanged.
    sigma_xc_kij_ry_unextrap: jax.Array | None = None
    #: The RAW Σ_c: the band sum truncated at the run's N bands (the last
    #: bracket, before the spectral_shell tail), head included: its value at
    #: E_DFT (nk, nb) in eV, read exactly as ``sigma_c_at_dft_diag_ev``.
    #: Present only when the band extrapolation drives this stage; the
    #: writers put it in the raw columns, which are the
    #: BerkeleyGW-comparable numbers (BGW truncates at number_bands).
    sigma_c_omega_diag_unextrap_ry: np.ndarray | None = None
    sigma_c_at_dft_diag_unextrap_ev: np.ndarray | None = None
    sigma_c_omega_kij_ry: jax.Array | None = None
    #: The ON-SHELL Sigma_c (``gw.ppm_sigma.OnShellSigma``: the QSGW pair and
    #: the diagonal slots, head included).  Its host eqp operand (a
    #: ``(4, nk, nb)`` array, ``eqp_bgw.ON_SHELL_*``) rides beside it, and
    #: the raw (un-extrapolated) twin's when the band extrapolation drives.
    sigma_c_on_shell: object | None = None
    sigma_c_on_shell_diag: np.ndarray | None = None
    sigma_c_on_shell_diag_unextrap: np.ndarray | None = None
    sigma_band_axis: PaddedAxis | None = None
    sigma_c_at_dft_diag_ev: np.ndarray | None = None
    sigma_c_odd_at_dft_diag_ev: np.ndarray | None = None
    omega_dft_rel_ev: np.ndarray | None = None
    e_eval_ev: np.ndarray | None = None
    omega_grid_ev: np.ndarray | None = None
    omega_grid_ry: np.ndarray | None = None
    head_sigma_diag_w_kn_ry: np.ndarray | None = None
    sigma_omega_h5_path: str | None = None
    efermi_dft_ev: float | None = None
    #: Which convention ``efermi_dft_ev`` IS — "fixed-N mu" or "midgap".
    #: Carried beside the number so the end-of-SC writer stamps the same
    #: answer the finalize read with (audit A2), instead of
    #: re-deriving it from a config key one layer further from the choice.
    omega_reference_provenance: str | None = None
    #: K-point set carried by every k-indexed table in this result.  A
    #: one-shot result remains on the full BZ; the SC map changes the tag and
    #: every table together at its single output seam.
    kset: str = SIGMA_KSET_FULL_BZ
    #: :class:`gw.dynamic_sigma.OmegaCoverage` for the at-DFT read
    #: — WHICH (k, n) the ω grid actually sampled, and what was done with the
    #: rest.  Carried on the result rather than recomputed by each writer
    #: because ``sigma_c_at_dft_diag_ev`` cannot say by itself which of its
    #: cells are measurements and which are grid endpoints, and the Na
    #: semicore run shipped 41.3 % endpoints as if they were Σ.
    omega_coverage: object | None = None
    #: The three ACTUAL cumulative band counts used by the PPM tail fit.
    #: These come from the bracket planner after snapping/derivation; they are
    #: carried to the human report so it never substitutes requested counts
    #: for the calculation that ran.
    band_extrapolation_counts: tuple[int, ...] | None = None
    band_extrapolation_estimator: str | None = None
    band_extrapolation_scheme: str | None = None
    ppm_probe_hermiticity_residual: float | None = None
    ppm_odd_even_residue_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.kset not in SIGMA_KSETS:
            raise ValueError(
                f"SigmaResult: invalid kset {self.kset!r}; expected one of "
                f"{SIGMA_KSETS}")
        if self.hartree_omitted:
            if self.h_transverse_kij_ry is not None:
                raise ValueError(
                    "SigmaResult: omitted Hartree cannot carry H_T")
            if tuple(np.shape(self.v_h_kij_ry)) != ():
                raise ValueError(
                    "SigmaResult: hartree_omitted requires the compact "
                    "scalar-zero sentinel")
        if self.v_h_scalar_kij_ry is None:
            if self.h_transverse_kij_ry is not None:
                raise ValueError(
                    "SigmaResult: H_T requires an explicit scalar V_H component")
            # Compatibility for charge-only constructors: the historical
            # aggregate is exactly the scalar component in that sector.
            object.__setattr__(self, "v_h_scalar_kij_ry", self.v_h_kij_ry)


# ---------------------------------------------------------------------------
# Which basis each field is in
# ---------------------------------------------------------------------------
#
# ``compute_sigma_xc`` builds every band-indexed output in the basis of
# the ``wfns`` bundle it was handed: the current QP basis under
# self-consistency, the DFT basis for a one-shot call.  The SC driver
# owes the post-Σ seam a DFT-basis object, so its finalize
# (``sc_iteration.run_sc_driver``) rotates the matrices named in
# ``ROTATED_TO_DFT_FIELDS`` with ``O_DFT = U·O_QP·U†`` and leaves the
# rest untouched.  The on-shell Σ_c is written in its QP compute basis
# before this finalize and is not rotated (its slots carry the QP states'
# energies).  A Σ_c(ω) cube (``sigma_omega_grid_debug``) is written in its QP
# compute basis too; the returned copy is rotated for DFT-basis output
# assembly.  These four tuples record the returned object's basis
# and partition ``dataclasses.fields(SigmaResult)`` exactly
# (``tests/test_sigma_result_basis.py`` fails when they do not).

#: Band-basis matrices, rotated together or not at all.  A Σ channel
#: added to the dataclass and NOT added here comes back from the SC
#: driver in the QP basis with the right shape, dtype and sharding: no
#: shape gate, finiteness gate or SC invariance gate can see it (the
#: ``max_iter=1`` invariance gate runs at U = identity, where the two
#: bases agree by construction).
ROTATED_TO_DFT_FIELDS = (
    "v_h_kij_ry",
    "v_h_scalar_kij_ry",
    "h_transverse_kij_ry",
    "sigma_x_kij_ry",
    "sigma_xc_kij_ry",
    # Rotated one omega row at a time on device.  A band-sharded cube keeps
    # P(None,None,'x','y'); no full-cube device or host gather is permitted.
    "sigma_c_omega_kij_ry",
    # A diagonal cannot be rotated element-wise.  The finalize derives this
    # cache from the diagonal of the once-rotated cube, on the original omega
    # grid and at the DFT energies, so sigma_diag.dat cannot mix bases.
    "sigma_c_at_dft_diag_ev",
    # The un-extrapolated N₃ twin of ``sigma_xc_kij_ry``, present only when
    # the band extrapolation is driving.  It is here and not in
    # ``SIGMA_BASIS_FIELDS`` because it is the SAME KIND OF OBJECT as the
    # field above it -- a QSGW static Σ_xc matrix -- and the driver's whole
    # use for it is to build a second H in the DFT basis and diagonalize it
    # beside the first.  A twin that came back in the QP basis while its
    # partner came back rotated would report a "correction" that was mostly
    # the basis difference.
    "sigma_xc_kij_ry_unextrap",
    "sigma_sx_kij_ry",
    "sigma_coh_kij_ry",
    "sigma_lorentz_skij_ry",
)

#: Left in the Σ compute basis on purpose — do NOT rotate these.
#: These are already band DIAGONALS, on which a basis rotation does not act
#: element-wise.  ``e_eval_ev`` is the spectrum used by the QSGW ansatz in
#: the last map's QP basis; it is output provenance rather than an operator.
SIGMA_BASIS_FIELDS = (
    # The even cube and its DFT diagonal live in ROTATED_TO_DFT_FIELDS: the
    # self-consistent loop rotates the cube (sc_iteration._rotate_sigma_omega_cube)
    # and rebuilds the diagonal from it.  The odd diagonal (measured-broken-TR
    # GN decks only) is evaluated once at the DFT states and never rotated.
    "sigma_c_odd_at_dft_diag_ev",
    "head_sigma_diag_w_kn_ry",
    "e_eval_ev",
    # The raw (un-extrapolated) Σ_c diagonals.  A diagonal cannot be
    # rotated, so the SC finalize drops them: raw columns are one-shot only.
    "sigma_c_omega_diag_unextrap_ry",
    "sigma_c_at_dft_diag_unextrap_ev",
    # The on-shell Sigma and its eqp operands: frequencies tied to the
    # compute basis's band indices, so no rotation acts on them (an SC
    # finalize drops them; ``sigma_omega_grid_debug`` keeps a rotatable cube).
    "sigma_c_on_shell",
    "sigma_c_on_shell_diag",
    "sigma_c_on_shell_diag_unextrap",
)

#: Band-indexed but read from the WFN file, hence DFT basis on every
#: path: ``omega_dft_rel_ev`` is E_DFT − E_F, built from
#: ``get_enk_bandrange`` in ``dynamic_sigma.eval_sigma_c_at_dft_energies``.
#: TRAP: under self-consistency it labels bands by the DFT index while
#: ``sigma_c_at_dft_diag_ev`` is rebuilt from the DFT-basis output cube by
#: the SC finalize, so these evaluation points and that diagonal agree.
DFT_BASIS_FIELDS = (
    "omega_dft_rel_ev",
    "photon_head_sigma_diag_tskn_ry",
    # Its ``mask_kn`` is derived from ``omega_dft_rel_ev`` in the same
    # function, so it carries the same band labelling and the same trap.
    "omega_coverage",
)

#: No band index; basis-independent.
BASIS_FREE_FIELDS = (
    "omega_grid_ev",
    "omega_grid_ry",
    "sigma_omega_h5_path",
    "sigma_band_axis",
    "photon_head_sigma_basis",
    "efermi_dft_ev",
    "omega_reference_provenance",
    "kset",
    "band_extrapolation_counts",
    "band_extrapolation_estimator",
    "band_extrapolation_scheme",
    "hartree_omitted",
    "ppm_probe_hermiticity_residual",
    "ppm_odd_even_residue_ratio",
)


#: Axis carrying k for every k-indexed member of :class:`SigmaResult`.
#: This is the complete ownership table for the SC map's one selection seam;
#: a new retained Sigma table must be named here as well as in the basis
#: partition above.  ``omega_coverage`` is handled through its ``mask_kn``.
SIGMA_RESULT_K_AXES = {
    "v_h_kij_ry": 0,
    "v_h_scalar_kij_ry": 0,
    "h_transverse_kij_ry": 0,
    "sigma_x_kij_ry": 0,
    "sigma_xc_kij_ry": 0,
    "sigma_xc_kij_ry_unextrap": 0,
    "sigma_sx_kij_ry": 0,
    "sigma_coh_kij_ry": 0,
    "sigma_lorentz_skij_ry": 1,
    "photon_head_sigma_diag_tskn_ry": 2,
    "sigma_c_omega_kij_ry": 1,
    "sigma_c_on_shell": 1,
    "sigma_c_on_shell_diag": 1,
    "sigma_c_on_shell_diag_unextrap": 1,
    "sigma_c_at_dft_diag_ev": 0,
    "sigma_c_odd_at_dft_diag_ev": 0,
    "sigma_c_omega_diag_unextrap_ry": 1,
    "sigma_c_at_dft_diag_unextrap_ev": 0,
    "omega_dft_rel_ev": 0,
    "e_eval_ev": 0,
    "head_sigma_diag_w_kn_ry": 1,
    "omega_coverage": 0,
}


@lru_cache(maxsize=8)
def _concat_axis0_fn(sharding):
    def _concat(*parts):
        return jnp.concatenate(parts, axis=0)
    return jax.jit(_concat, out_shardings=sharding)


def _k_slab_out_sharding(sharding, k_axis: int):
    """Preserve ``sharding`` when axis 0 and ``k_axis`` are unsharded, else ``None``."""
    if not isinstance(sharding, NamedSharding):
        return None
    spec = tuple(sharding.spec)
    if (len(spec) == 0 or spec[0] is None) and (
        k_axis >= len(spec) or spec[k_axis] is None
    ):
        return sharding
    return None


def _moved_axis0_sharding(sharding, k_axis: int):
    """Sharding after ``moveaxis(..., k_axis, 0)`` if ``sharding`` is a ``NamedSharding``."""
    from jax.sharding import PartitionSpec as P
    if not isinstance(sharding, NamedSharding):
        return None
    spec = list(sharding.spec)
    if len(spec) <= k_axis:
        spec.extend([None] * (k_axis + 1 - len(spec)))
    ax = spec.pop(k_axis)
    spec.insert(0, ax)
    return NamedSharding(sharding.mesh, P(*spec))


@lru_cache(maxsize=32)
def _slice_select_k_slab_fn(out_sharding, k_axis: int, width: int):
    """Fused axis-0 dynamic slice + k-row gather along ``k_axis`` (1 compile across ``i0``)."""
    ax = int(k_axis)
    w = int(width)

    def _slab(value, start, rows):
        part = jax.lax.dynamic_slice_in_dim(value, start, w, axis=0)
        return jnp.take(part, rows, axis=ax)

    if out_sharding is None:
        return jax.jit(_slab)
    return jax.jit(_slab, out_shardings=out_sharding)


@lru_cache(maxsize=32)
def _slice_moveaxis_to_0_fn(out_sharding, k_axis: int, width: int):
    """Cached axis-0 dynamic slice + ``moveaxis(..., k_axis, 0)`` (1 compile across ``i0``)."""
    ax = int(k_axis)
    w = int(width)

    def _slab(value, start):
        part = jax.lax.dynamic_slice_in_dim(value, start, w, axis=0)
        return jnp.moveaxis(part, ax, 0)

    if out_sharding is None:
        return jax.jit(_slab)
    return jax.jit(_slab, out_shardings=out_sharding)


@lru_cache(maxsize=32)
def _moveaxis_from_0_fn(out_sharding, k_axis: int):
    """Cached ``moveaxis(..., 0, k_axis)`` (1 compile across slabs)."""
    ax = int(k_axis)

    def _back(part):
        return jnp.moveaxis(part, 0, ax)

    if out_sharding is None:
        return jax.jit(_back)
    return jax.jit(_back, out_shardings=out_sharding)


def sigma_result_on_kset(
    result: SigmaResult, *, kset: str, nk: int,
    select_rows: Callable | None = None,
) -> SigmaResult:
    """Return one Sigma result whose every k table is on ``kset``.

    This is the named k-set boundary shared by both driver paths.  The
    one-shot driver calls it without ``select_rows`` to certify that its
    result is on the full BZ.  The SC map calls it once with
    :meth:`symmetry_maps.KStarMap.select` to move the complete result from
    the full BZ to the loop's star wedge.  Consumers may validate the tag;
    they must not select an individual retained table again.

    Parameters
    ----------
    result
        Sigma pipeline result.  All populated k-indexed members must share
        its ``result.kset``.
    kset
        Target k-set, either ``"full_bz"`` or ``"star_wedge"``.
    nk
        Exact row count on the target k-set.
    select_rows
        Optional leading-axis full-BZ-to-star-wedge selector.  Supplying it
        is the only supported k-set transition.

    Returns
    -------
    SigmaResult
        A validated result with all populated k axes of length ``nk``.
    """
    if kset not in SIGMA_KSETS:
        raise ValueError(
            f"sigma_result_on_kset: invalid target {kset!r}; expected one "
            f"of {SIGMA_KSETS}")
    if select_rows is None:
        if result.kset != kset:
            raise ValueError(
                "sigma_result_on_kset: changing k-set requires the map "
                f"selector ({result.kset!r} -> {kset!r})")
    elif not (result.kset == SIGMA_KSET_FULL_BZ
              and kset == SIGMA_KSET_STAR_WEDGE):
        raise ValueError(
            "sigma_result_on_kset: the selector is only valid for the "
            f"full-BZ -> star-wedge seam, got {result.kset!r} -> {kset!r}")

    updates = {}
    for name, k_axis in SIGMA_RESULT_K_AXES.items():
        value = getattr(result, name)
        if value is None:
            continue
        if name == "omega_coverage":
            value = value.mask_kn
        shape = tuple(np.shape(value))
        if not shape:
            if result.hartree_omitted and name in {
                    "v_h_kij_ry", "v_h_scalar_kij_ry"}:
                continue
            raise ValueError(
                f"sigma_result_on_kset: {name} has no k axis: {shape}")
        if k_axis >= len(shape):
            raise ValueError(
                f"sigma_result_on_kset: {name} shape {shape} has no axis "
                f"{k_axis}")

        selected = value
        if select_rows is not None:
            if hasattr(value, "select_k"):
                # The closed-form head: select its E_nk and f_nk rows.
                selected = value.select_k(select_rows)
            elif k_axis and isinstance(value, jax.Array):
                # Leading-axis slabs: an eager moveaxis of the whole
                # table is a transposed copy of it, and for the Sigma(omega)
                # cube that copy set the SC run peak (Na 8^3 [-100,+150] eV:
                # a second 15.2 GB/rank cube).  Axis 0 is not the k axis,
                # so selecting k slab by slab is the same gather; each slab
                # costs at most ~1 GiB per device.
                from jax.sharding import PartitionSpec as P
                n_lead = int(shape[0])
                per_row = max(1, value.nbytes // max(1, n_lead))
                per_dev = per_row / max(1, len(value.sharding.device_set))
                step = max(1, min(n_lead, int(2**30 // max(1.0, per_dev))))
                val_sh = value.sharding
                out_sh = _k_slab_out_sharding(val_sh, k_axis)
                rep_sh = (
                    NamedSharding(val_sh.mesh, P())
                    if isinstance(val_sh, NamedSharding)
                    else val_sh
                )
                sel_self = getattr(select_rows, "__self__", None)
                sel_rows_host = (
                    getattr(sel_self, "_rows", None)
                    if getattr(select_rows, "__name__", None) == "select"
                    else None
                )
                parts = []
                if sel_rows_host is not None:
                    rows_dev = device_put_process_local_cached(
                        np.asarray(sel_rows_host, dtype=np.int32), rep_sh)
                    for i0 in range(0, n_lead, step):
                        w = min(step, n_lead - i0)
                        i0_dev = device_put_process_local_cached(np.int32(i0), rep_sh)
                        parts.append(
                            _slice_select_k_slab_fn(out_sh, k_axis, w)(value, i0_dev, rows_dev)
                        )
                else:
                    moved_sh = _moved_axis0_sharding(val_sh, k_axis)
                    back_fn = _moveaxis_from_0_fn(out_sh, k_axis)
                    for i0 in range(0, n_lead, step):
                        w = min(step, n_lead - i0)
                        i0_dev = device_put_process_local_cached(np.int32(i0), rep_sh)
                        part = _slice_moveaxis_to_0_fn(moved_sh, k_axis, w)(value, i0_dev)
                        parts.append(back_fn(select_rows(part)))
                selected = (parts[0] if len(parts) == 1 else
                            _concat_axis0_fn(parts[0].sharding)(*parts))
                del parts
            elif k_axis:
                selected = np.moveaxis(value, k_axis, 0)
                selected = select_rows(selected)
                selected = np.moveaxis(selected, 0, k_axis)
            else:
                selected = select_rows(value)
        if int(np.shape(selected)[k_axis]) != int(nk):
            raise ValueError(
                f"sigma_result_on_kset: {name} k axis has "
                f"{np.shape(selected)[k_axis]} rows on {kset}, expected {nk}")

        if name == "omega_coverage":
            mask = np.asarray(selected, dtype=bool)
            n_uncovered = int(mask.size - np.count_nonzero(mask))
            updates[name] = replace(
                result.omega_coverage,
                mask_kn=mask,
                n_uncovered=n_uncovered,
                fraction_uncovered=(n_uncovered / mask.size
                                    if mask.size else 0.0),
            )
        elif select_rows is not None:
            updates[name] = selected

    updates["kset"] = kset
    return replace(result, **updates)


def _place_band_rotation(U, mesh_xy, dtype):
    """Prepare global ``U`` for the canonical band-rotation jit.

    Device inputs retain their placement until the rotation jit constrains
    its temporaries, including uneven logical eigenvector extents. The host
    branch is not dead: on a reduced k-set the
    k-star broadcast can leave a numpy U, and plain ``jax.device_put`` of
    a host array onto a multi-process sharding fires JAX's hidden replica
    ``assert_equal`` all-gather (common.collectives header).
    """
    from .qsgw_density import band_rotation_spec

    sh = NamedSharding(mesh_xy, band_rotation_spec())
    if isinstance(U, jax.Array):
        # Logical eigenvectors can be indivisible after the eigh seam strips
        # its carrier. The rotation jit constrains its padded temporaries;
        # eager device_put cannot represent an uneven logical output shard.
        return jnp.asarray(U, dtype=dtype)
    return device_put_process_local(np.asarray(U, dtype=dtype), sh)


@partial(jax.jit, static_argnames=("mesh",))
def _rotate_v_h_to_qp(v_h_dft, U, *, mesh: Mesh):
    """``V_H^QP = U† · V_H^DFT · U`` with U kept at ``band_rotation_spec``.

    The result lands at the canonical two-axis band layout.  This keeps the
    exact G-space route distributed through its basis change; callers that
    truly need a host/replicated object own that explicit boundary.  U is
    likewise never replicated: it is the ``(nk,nb,nb)`` object that reaches
    9.2 GB/rank at nk=144/nb=2000.
    """
    from .qsgw_density import band_rotation_spec, rotate_band_matrix

    out = rotate_band_matrix(v_h_dft, U, mesh=mesh, to_qp=True)
    return jax.lax.with_sharding_constraint(
        out, NamedSharding(mesh, band_rotation_spec()))


def _compute_live_hartree(config, meta, band_slices, mesh_xy, *, wfn, sym,
                          clear_retained: bool = True):
    """Build the sole Hartree representation: exact, live, and G-space."""
    from dataclasses import replace
    from .hartree import direct_field_matrices
    from file_io.qe_save_reader import dft_sys_dim

    # The carrier (two-component charge, raw-lift current) is the direct
    # field's own (gw.hartree.direct_field_matrices).
    include_transverse = bool(config.bispinor)
    hartree_meta = (replace(meta, nspinor=4, npol=4)
                    if include_transverse and int(meta.nspinor) != 4 else meta)
    log.debug(
        "  V_H: exact FFT-grid matrix built live in G-space "
        "(ρ: one psum; Poisson: replicated; matrix elements: two-axis "
        "band sharded; star broadcast stays on device).")
    exact = direct_field_matrices(
        wfn, sym, hartree_meta,
        truncation_2d=(dft_sys_dim(wfn, fallback=config.sys_dim) == 2),
        transverse_truncation_2d=(int(config.sys_dim) == 2),
        transverse_hartree=bool(getattr(config, "bispinor_transverse_hartree", True)),
        nb=int(band_slices.b3), mesh=mesh_xy,
        include_transverse=include_transverse,
        return_sharded=True,
        clear_retained=bool(clear_retained))
    charge = exact.charge if include_transverse else exact
    window = (slice(None),
              slice(int(band_slices.b0), int(band_slices.b3)),
              slice(int(band_slices.b0), int(band_slices.b3)))
    return charge[window], (exact.transverse[window]
                            if include_transverse else None)


# ---------------------------------------------------------------------------
# Dynamic-Sigma finalization (shared by every frequency ansatz)
# ---------------------------------------------------------------------------

def _shares_buffer(cube, *others) -> bool:
    """True when ``cube`` is absent or its first local shard's device buffer
    is also one of ``others``' (a jit may forward an input unchanged)."""
    if cube is None:
        return True

    def _ptr(a):
        shards = getattr(a, "addressable_shards", None)
        return shards[0].data.unsafe_buffer_pointer() if shards else None

    mine = _ptr(cube)
    return mine is None or any(
        o is not None and (o is cube or _ptr(o) == mine) for o in others)


def finalize_dynamic_sigma(
    sigma_c_body_omega: jax.Array,
    head_sigma_diag_w_kn_ry: np.ndarray | None,
    *,
    sigma_band_axis: PaddedAxis | None,
    sig_x: jax.Array,
    sig_h: jax.Array,
    v_h_scalar: jax.Array | None = None,
    h_transverse: jax.Array | None = None,
    hartree_omitted: bool = False,
    e_qp_ev: np.ndarray,
    config,
    meta,
    mesh_xy: Mesh,
    sym,
    wfn,
    band_slices,
    input_dir: str,
    write_sigma_omega_h5: bool = True,
    band_extrapolation: dict | None = None,
    sigma_c_body_omega_unextrap: jax.Array | None = None,
    print_fn: Callable = print,
    efermi_ry=None,
    efermi_provenance=None,
    photon_head_sigma_diag_tskn_ry=None,
    photon_head_sigma_basis=None,
    sigma_lorentz_static_skij_ry=None,
    sigma_c_odd_body_omega=None,
    ppm_probe_hermiticity_residual=None,
    ppm_odd_even_residue_ratio=None,
) -> SigmaResult:
    """Finalize one dynamic Sigma ansatz without knowing its pole model.

    The ansatz supplies only its body cube and band-diagonal q->0 head.
    This seam performs the common head injection, interpolation at DFT
    energies, canonical file write and QSGW build, then returns the uniform
    :class:`SigmaResult`.  The fixed-point solve and optional scissor remain
    in :func:`gw.qsgw_utils.solve_qp`, which consumes the retained omega cube;
    there is still one owner of that energy-update policy.

    ``e_qp_ev`` — THE ENERGIES THIS SPECTRUM IS EVALUATED AT — is both the
    QSGW build's evaluation point below and, carried out on the result as
    ``e_eval_ev``, the point eqp1's linearization is centred at.  It is
    E_DFT for a one-shot call (so the eqp writers are unchanged there,
    bit-for-bit) and the map's input QP energies under self-consistency,
    which at convergence is where the QP poles are.  The at-DFT
    interpolation beside it stays at E_DFT: it is what eqp0 and the
    ``sig_c(Edft)`` diagnostics mean.
    """
    from .dynamic_sigma import (
        add_head_sigma_diag,
        eval_sigma_c_at_dft_energies,
        extract_sigma_diag_logical,
        write_sigma_omega,
    )
    from .eqp_bgw import ON_SHELL_AT_DFT
    from .qsgw_utils import build_qsgw_sigma_xc

    if v_h_scalar is None:
        if h_transverse is not None:
            raise ValueError(
                "finalize_dynamic_sigma: H_T requires scalar V_H")
        v_h_scalar = sig_h

    with timing.section("sigma.finalize_input_wait"):
        timing.stage_wait(sigma_c_body_omega, sigma_c_body_omega_unextrap, sig_x, sig_h)
    # The head add takes a grid body cube's buffer: nothing below reads a
    # headless cube (the at-DFT read, sigma_omega write, QSGW build, raw
    # columns and debug outputs all read the head-added one), so the body and
    # the total are never both resident (Na 8^3 [-100,+150] eV: 14.12 GiB
    # each).  A cube that shares a buffer with another input is not donated.
    from .ppm_sigma import is_on_shell
    donate_body = donate_unextrap = False
    if not is_on_shell(sigma_c_body_omega):
        donate_body = not _shares_buffer(
            sigma_c_body_omega, sigma_c_body_omega_unextrap, sigma_c_odd_body_omega)
        donate_unextrap = not _shares_buffer(
            sigma_c_body_omega_unextrap, sigma_c_body_omega, sigma_c_odd_body_omega)
    with timing.section("gw_jax.dynamic_sigma_finalize") as finalize_section:
        sigma_c = add_head_sigma_diag(
            sigma_c_body_omega, head_sigma_diag_w_kn_ry,
            band_axis=sigma_band_axis, donate_body=donate_body)
        del sigma_c_body_omega

        (sigma_c_at_dft_ev,
         omega_dft_rel_ev,
         efermi_dft_ev,
         omega_reference_provenance,
         omega_coverage) = eval_sigma_c_at_dft_energies(
            sigma_c,
            config=config,
            band_slices=band_slices, wfn=wfn, sym=sym, meta=meta,
            mesh_xy=mesh_xy, print_fn=print_fn,
            band_axis=sigma_band_axis,
            efermi_ry=efermi_ry,
            efermi_provenance=efermi_provenance,
        )
        on_shell = is_on_shell(sigma_c)
        on_shell_diag = (_on_shell_eqp_operand(sigma_c, sigma_band_axis)
                         if on_shell else None)
        sigma_c_odd_at_dft_ev = None
        if sigma_c_odd_body_omega is not None:
            (sigma_c_odd_at_dft_ev,
             odd_omega_dft_rel_ev,
             odd_efermi_dft_ev,
             odd_reference_provenance,
             _) = eval_sigma_c_at_dft_energies(
                sigma_c_odd_body_omega,
                config=config,
                band_slices=band_slices, wfn=wfn, sym=sym, meta=meta,
                mesh_xy=mesh_xy, print_fn=lambda *args, **kwargs: None,
                band_axis=sigma_band_axis,
                efermi_ry=efermi_ry,
                efermi_provenance=efermi_provenance,
            )
            if (not np.array_equal(odd_omega_dft_rel_ev, omega_dft_rel_ev)
                    or odd_efermi_dft_ev != efermi_dft_ev
                    or odd_reference_provenance != omega_reference_provenance):
                raise ValueError(
                    "GATE ppm_odd_sigma_reference: ordered-residue and total "
                    "Sigma_c were evaluated on different energy references")

        # Static Sigma_x is added in the QSGW kernel.  E_F here is the SAME
        # reference the at-DFT read above used — one omega reference per
        # finalize, or the two reads sample different energies.
        # Formed BEFORE the write because the write stamps it: see below.
        omega_grid_ev = np.asarray(config.omega_grid_ev, dtype=np.float64)
        e_qp_rel_ev = (
            np.asarray(e_qp_ev, dtype=np.float64) - efermi_dft_ev)

        if write_sigma_omega_h5:
            sigma_omega_h5_path = write_sigma_omega(
                sigma_c,
                sig_x=sig_x, sig_h=sig_h,
                v_h_scalar=v_h_scalar,
                h_transverse=h_transverse,
                config=config, input_dir=input_dir,
                meta=meta, mesh_xy=mesh_xy,
                omega_reference_ev=efermi_dft_ev,
                omega_reference_provenance=omega_reference_provenance,
                # THE ENERGIES THIS SPECTRUM WAS EVALUATED AT, stamped.
                # Until 2026-08-22 the file recorded the omega REFERENCE but
                # not the evaluation point, so a from-disk reassembly
                # (`eqp_bgw.make_eqp_bgw`) could not tell a one-shot cube
                # from a self-consistent one and silently reverted to the
                # at-E_DFT linearization -- which is right for one-shot and
                # a different, wrong calculation for SC.
                eval_energies_rel_ev=e_qp_rel_ev,
                # MEASURED, not assumed: the two candidates differ exactly
                # when the evaluation spectrum is not E_DFT, and that is an
                # array comparison this function can make and a downstream
                # reader cannot.
                eval_energies_provenance=(
                    "at_e_dft"
                    if np.array_equal(e_qp_rel_ev,
                                      np.asarray(omega_dft_rel_ev,
                                                 dtype=np.float64))
                    else "self_consistent_qp"),
                omega_coverage=omega_coverage,
                sym=sym, band_extrapolation=band_extrapolation,
                band_axis=sigma_band_axis,
                print_fn=print_fn,
            )
        else:
            # The field names the file this finalize wrote, so with no write
            # it is None.  A path here promises a file that does not exist:
            # qsgw_utils.write_qsgw_sigma_cube opens it "a" (h5py creates a
            # file with no omega axis and no raw operators) and
            # gw_output.write_results raises FileNotFoundError appending the
            # EQP receipt.  Only the SC path passes False today, and it
            # replaces the field afterwards with the converged write.
            sigma_omega_h5_path = None
        sigma_xc_qsgw, qsgw_diag = build_qsgw_sigma_xc(
            sigma_c, sig_x,
            omega_grid_ev, e_qp_rel_ev, mesh_xy,
            replicated_output=False,
            band_axis=sigma_band_axis,
            out_of_grid=config.sigma.out_of_grid,
        )
        log.debug(f"  QSGW: {int(qsgw_diag['n_clipped'])} clipped "
                  f"({100*qsgw_diag['frac_clipped']:.1f}%)")

        sigma_lorentz = None
        if sigma_lorentz_static_skij_ry is not None:
            # The dynamic charge sector is the residual after removing the
            # explicitly computed static current sectors.  This is an exact
            # decomposition of the very Sigma_xc matrix that drives H_QP;
            # it does not run a second Sigma consumer or reconstruct blocks
            # from output columns.
            current = jnp.asarray(
                sigma_lorentz_static_skij_ry, dtype=sigma_xc_qsgw.dtype)
            sigma_lorentz = current.at[0].set(
                sigma_xc_qsgw - current[1] - current[2])

        # ── THE SECOND QSGW MATRIX: N₃, UN-EXTRAPOLATED ─────────────────
        # Present only when the band extrapolation is driving.  By default
        # the twin is N3's diagonal slots (all the raw columns read); under
        # ``sigma_freq_debug_output`` it keeps its pair too, and its QSGW
        # matrix is built the SAME way as the one above so the two differ in
        # exactly one thing: whether Σ_c carries the extrapolated band tail.
        # Same head (the q->0 head is band-diagonal with no unoccupied sum,
        # hence bracket-independent), same energies, same read rule.  Its
        # only consumer is the driver's side-by-side eqp report; it is never
        # mixed into the carry.  A grid twin (``sigma_omega_grid_debug``) is
        # N3's band diagonal (``BandDiagonalSlots``) or, under
        # ``sigma_freq_debug_output``, its cube.
        sigma_xc_qsgw_unextrap = raw_at_dft_ev = raw_on_shell_diag = None
        raw_diag_ry = None
        if is_on_shell(sigma_c_body_omega_unextrap):
            twin = add_head_sigma_diag(
                sigma_c_body_omega_unextrap, head_sigma_diag_w_kn_ry,
                band_axis=sigma_band_axis)
            raw_on_shell_diag = _on_shell_eqp_operand(twin, sigma_band_axis)
            raw_at_dft_ev = raw_on_shell_diag[ON_SHELL_AT_DFT]
            if twin.pair is not None:
                sigma_xc_qsgw_unextrap, _ = build_qsgw_sigma_xc(
                    twin, sig_x, omega_grid_ev, e_qp_rel_ev, mesh_xy,
                    replicated_output=False,
                    band_axis=sigma_band_axis,
                    out_of_grid=config.sigma.out_of_grid)
        elif hasattr(sigma_c_body_omega_unextrap, "at_omega_slots"):
            # The default twin: N3's band diagonal (ppm_pipeline.
            # extrapolate_sigma_body).  The raw columns read the same
            # numbers as from the head-added cube below; the head is added
            # at the same element, on the host.
            from .qsgw_utils import interp_sigma_diag_along_omega
            head_logical = (None if head_sigma_diag_w_kn_ry is None else
                            np.asarray(head_sigma_diag_w_kn_ry))
            if write_sigma_omega_h5:
                raw_diag_ry = sigma_c_body_omega_unextrap.logical(
                    sigma_band_axis, host=jax.process_index() == 0)
                if raw_diag_ry is not None and head_logical is not None:
                    raw_diag_ry = raw_diag_ry + head_logical
            raw_at_dft_ev = interp_sigma_diag_along_omega(
                sigma_c_body_omega_unextrap, mesh_xy, omega_grid_ev,
                omega_dft_rel_ev, band_axis=sigma_band_axis,
                add_w_kn=head_logical, scale=RYD_TO_EV,
                context="raw Sigma_c at E_DFT (eqp0_raw/eqp1_raw)",
                print_fn=lambda *args, **kwargs: None)
        elif sigma_c_body_omega_unextrap is not None:
            sigma_c_omega_unextrap = add_head_sigma_diag(
                sigma_c_body_omega_unextrap, head_sigma_diag_w_kn_ry,
                band_axis=sigma_band_axis, donate_body=donate_unextrap)
            # The raw columns: the same diagonal read and the same E_DFT
            # interpolation that ``eval_sigma_c_at_dft_energies`` applies to
            # the extrapolated cube, so an extrapolation-off run reproduces
            # them.  Only the one-shot raw columns read the (n_omega, nk, nb)
            # raw diagonal (SIGMA_BASIS_FIELDS: an SC run drops it) and only
            # the reporting rank writes them, so it is extracted only by the
            # call that writes its cube and held on that rank alone.
            from .qsgw_utils import interp_sigma_diag_along_omega
            if write_sigma_omega_h5:
                raw_diag_ry = extract_sigma_diag_logical(
                    sigma_c_omega_unextrap, mesh_xy, band_axis=sigma_band_axis,
                    host=jax.process_index() == 0)
            raw_at_dft_ev = interp_sigma_diag_along_omega(
                sigma_c_omega_unextrap, mesh_xy, omega_grid_ev, omega_dft_rel_ev,
                band_axis=sigma_band_axis, scale=RYD_TO_EV,
                context="raw Sigma_c at E_DFT (eqp0_raw/eqp1_raw)",
                print_fn=lambda *args, **kwargs: None)
            sigma_xc_qsgw_unextrap, _ = build_qsgw_sigma_xc(
                sigma_c_omega_unextrap, sig_x,
                omega_grid_ev, e_qp_rel_ev, mesh_xy,
                replicated_output=False,
                band_axis=sigma_band_axis,
                out_of_grid=config.sigma.out_of_grid,
            )

        # Only append when this call created the base file.  SC iterations
        # pass False and append once, in the cube's own basis, at convergence.
        if write_sigma_omega_h5:
            from .qsgw_utils import write_qsgw_sigma_cube
            write_qsgw_sigma_cube(
                sigma_omega_h5_path, sigma_xc_qsgw,
                config=config, print_fn=print_fn)

        finalize_section.watch(sigma_c, sigma_xc_qsgw, sigma_xc_qsgw_unextrap)

    _band_attrs = ((band_extrapolation or {}).get("attrs") or {})
    _band_counts_raw = _band_attrs.get("band_counts")
    _band_counts = (tuple(int(v) for v in np.asarray(
        _band_counts_raw, dtype=np.int64).reshape(-1))
        if _band_counts_raw is not None else None)
    _band_estimator = _band_attrs.get("band_extrapolation_estimator")
    # Absence is the established artifact spelling for the historical
    # total-fractions scheme (band_extrapolation._bracket_h5_attrs).
    _band_scheme = (_band_attrs.get("band_extrapolation_bracket_scheme")
                    if _band_counts is not None else None)
    if _band_counts is not None and _band_scheme is None:
        _band_scheme = "total_fractions"

    return SigmaResult(
        v_h_kij_ry=sig_h,
        v_h_scalar_kij_ry=v_h_scalar,
        h_transverse_kij_ry=h_transverse,
        hartree_omitted=bool(hartree_omitted),
        sigma_x_kij_ry=sig_x,
        sigma_xc_kij_ry=sigma_xc_qsgw,
        sigma_lorentz_skij_ry=sigma_lorentz,
        sigma_xc_kij_ry_unextrap=sigma_xc_qsgw_unextrap,
        sigma_c_omega_diag_unextrap_ry=raw_diag_ry,
        sigma_c_at_dft_diag_unextrap_ev=raw_at_dft_ev,
        sigma_c_omega_kij_ry=None if on_shell else sigma_c,
        sigma_c_on_shell=sigma_c if on_shell else None,
        sigma_c_on_shell_diag=on_shell_diag,
        sigma_c_on_shell_diag_unextrap=raw_on_shell_diag,
        sigma_band_axis=sigma_band_axis,
        sigma_c_at_dft_diag_ev=sigma_c_at_dft_ev,
        sigma_c_odd_at_dft_diag_ev=sigma_c_odd_at_dft_ev,
        omega_dft_rel_ev=omega_dft_rel_ev,
        # The energies THIS call's Σ spectrum was evaluated at, kept so the
        # eqp1 writer can centre its linearization where the QP pole
        # actually is.  Absolute eV (not ω-relative) on purpose: the
        # consumer forms the relative pair with the one ω reference it also
        # forms ``e_dft_rel_ev`` with, rather than round-tripping this
        # through a second subtraction and addition.
        e_eval_ev=np.asarray(e_qp_ev, dtype=np.float64),
        omega_grid_ev=config.omega_grid_ev,
        omega_grid_ry=config.omega_grid_ry,
        head_sigma_diag_w_kn_ry=head_sigma_diag_w_kn_ry,
        sigma_omega_h5_path=sigma_omega_h5_path,
        efermi_dft_ev=efermi_dft_ev,
        omega_reference_provenance=omega_reference_provenance,
        omega_coverage=omega_coverage,
        band_extrapolation_counts=_band_counts,
        band_extrapolation_estimator=(
            str(_band_estimator) if _band_estimator is not None else None),
        band_extrapolation_scheme=(
            str(_band_scheme) if _band_scheme is not None else None),
        ppm_probe_hermiticity_residual=ppm_probe_hermiticity_residual,
        ppm_odd_even_residue_ratio=ppm_odd_even_residue_ratio,
        # The dynamic PACKED route's per-sector Gamma-cell diagnostics.
        # None for every scalar dynamic run, so the freq-debug writer's
        # columns are unchanged there; on the packed route its CC sector is
        # exactly zero because the charge head is the dynamic model's, not
        # the packed completion's (DESIGN.md section 1.3).
        photon_head_sigma_diag_tskn_ry=photon_head_sigma_diag_tskn_ry,
        photon_head_sigma_basis=photon_head_sigma_basis,
    )


def _on_shell_eqp_operand(sigma_c, band_axis):
    """The eqp assembly's on-shell operand (``eqp_bgw.ON_SHELL_*`` rows), ``(4, nk, nb)``.

    Sigma_c at E_DFT and at E_eval under the eqp readers' rule (an uncovered
    state at omega = 0) in eV, the exact dSigma_c/domega at E_eval and the
    coverage, read from the slots the sweep filled (every rank enters: the
    one diagonal read is collective).
    """
    return np.stack([
        sigma_c.diagonal("dft0", band_axis) * RYD_TO_EV,
        sigma_c.diagonal("eval0", band_axis) * RYD_TO_EV,
        sigma_c.diagonal("derivative", band_axis),
        np.asarray(sigma_c.request.covered_kn, dtype=bool).astype(np.complex128)])


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def _mpa_sigma_model_resources(W_by_role, sigma_w_model, head_correction=None):
    """Select the current tangential body and independent scalar-head resources."""
    if sigma_w_model != "tangential":
        raise ValueError(
            f"GATE tangential_required: sigma_w_model={sigma_w_model!r} is unsupported "
            "(elementwise body MPA was removed; use compute_mode = tangential or cd)."
        )
    handle = W_by_role["tangential"]
    fit_path = handle["path"]
    fit_identity, fit_digest = handle["identity"], handle["digest"]
    if handle.get("representation") == "sector-ordered-ph":
        # head_correction = full is the bank's direct sector head (no
        # local-field fold exists for the four-current bank).
        policy = getattr(head_correction, "value", head_correction)
        if (policy != "off"
                and handle.get("direct_photon_head") != "first_order_cc_ct_tc_tt"):
            raise ValueError("GATE tangential_sector_head: direct four-current Γ is absent from the sector bank")
        return fit_path, None, fit_identity, fit_digest
    if getattr(head_correction, "value", head_correction) != "off":
        head_fit_path = W_by_role.get("mpa_head")
        if (head_fit_path is None or head_fit_path.get("identity") != fit_identity
                or head_fit_path.get("body_digest") != fit_digest):
            raise ValueError("GATE tangential_head: current body-bound scalar head is missing or stale")
    else:
        head_fit_path = None
    return fit_path, head_fit_path, fit_identity, fit_digest


def _sweep_checkpoint(config, input_dir, fit_identity, fit_digest, head, lorentz_output,
                      *, e_qp_ev, body_options, band_slices, efermi_ry, request=None):
    """Path and identity of a one-shot tangential sweep checkpoint, or None.

    Only one-shots: an SC run continues at map granularity from its own
    checkpoint (``sc_seed/sc_checkpoint.h5``), and SC retention deletes
    earlier map directories.
    The identity binds the W model (its digest names its identity, the WFN
    included), the energies Σ is read at, the ω grid, every sweep option and
    the band tail (its keys, scheme and the band count of the sum over G).
    On shell (``request``) the file is its own and the identity adds the
    evaluation and the request's tables: the grid and on-shell sweeps never
    read each other's, and moved on-shell energies recompute.
    """
    from .gw_output import restart_tensor_writes_enabled
    if (fit_digest is None or lorentz_output
            or str((fit_identity or {}).get("iteration_id")) != "oneshot"):
        return None
    from pathlib import Path
    path = Path(input_dir) / "tmp" / ("sigma_checkpoint_oneshot.h5" if request is None
                                      else "sigma_checkpoint_oneshot_on_shell.h5")
    if not restart_tensor_writes_enabled(config, str(path)):
        return None
    from file_io.sigma_checkpoint import sweep_identity
    options = {k: v for k, v in body_options.items()
               if k not in ("print_fn", "occupation_state", "fixed_quadrature_session",
                            "request")}
    on_shell = {} if request is None else dict(
        evaluation="on_shell", on_shell_tables_ry=request.tables_ry,
        on_shell_parent_ry=request.parent_ry, on_shell_covered_kn=request.covered_kn,
        on_shell_names=list(request.names), on_shell_aliases=dict(request.aliases),
        on_shell_range_ev=list(request.omega_range_ev))
    from file_io.tagged_arrays import _array_sha256, build_artifact_identity
    if head is None:
        head_ckpt_id = None
    else:
        head_digest = head.get("head_digest")
        if not head_digest:
            head_digest = build_artifact_identity(
                cfg=config,
                sections=("head", "coulomb"),
                extras={
                    "head": {
                        "head_model": str(head.get("model", "")),
                        "omega_p_sha256": _array_sha256(head.get("Omega_p")),
                        "b_p_sha256": _array_sha256(head.get("B_p")),
                    },
                },
            )["digest"]
        head_ckpt_id = (
            head.get("identity"),
            head.get("body_digest"),
            str(head_digest),
            str(head.get("model", "")),
        )
    return path, sweep_identity(
        schema="sigma-sweep-checkpoint-v1", w_digest=fit_digest, w_identity=fit_identity,
        head=head_ckpt_id,
        e_qp_ev=np.asarray(e_qp_ev, np.float64), options=options,
        sigma_bands=[int(band_slices.b0), int(band_slices.b3), str(band_slices.sigma_range)],
        band_extrapolation=bool(config.sigma.band_extrapolation),
        efermi_ry=float(efermi_ry), **band_tail_identity(config), **on_shell)


def _checkpoint_arrays(values, request):
    """The arrays a sweep checkpoint stores: an on-shell value as its pair and
    slots (its request is the dispatch's), a grid cube as itself.  None when
    an on-shell value carries another request."""
    from .ppm_sigma import is_on_shell
    if request is None:
        return values
    arrays = {}
    for name, value in values.items():
        if is_on_shell(value):
            if value.request is not request:
                return None
            arrays[f"{name}_pair"], arrays[f"{name}_slots"] = value.pair, value.slots
        elif value is not None:
            return None
    return arrays


def _checkpoint_values(arrays, request, mesh_xy):
    """Inverse of :func:`_checkpoint_arrays`: the request is the live one (its
    tables are in the checkpoint identity)."""
    from .ppm_sigma import OnShellSigma
    if request is None:
        return arrays
    return {name: None if arrays.get(f"{name}_slots") is None else OnShellSigma(
                pair=arrays.get(f"{name}_pair"), slots=arrays[f"{name}_slots"],
                request=request, mesh_xy=mesh_xy)
            for name in ("body", "unextrap", "odd")}


def _validate_sigma_stage(
        Gij, config, mode, print_fn):
    """Validate the Sigma stage; see docs/theory/bispinor-gw.md#dyson."""
    refuse_unimplemented_compute_mode(mode, context="compute_sigma_xc")
    refuse_explicit_gij(Gij)
    validate_band_extrapolation(config, mode, print_fn=print_fn)


def _validate_band_checkpoints(config, mode):
    """``GATE band_extrapolation_checkpoints``, before screening.

    The checkpoints are cumulative points of the on-shell scalar MPA sweep
    (``gw.ppm_pipeline.evaluate_band_checkpoints``).  Every other route
    refuses the key by name rather than ignoring it: an ignored study key
    would report one count as several.
    """
    counts = tuple(getattr(config.sigma, "band_extrapolation_checkpoints", ()) or ())
    if not counts:
        return
    why = None
    if not bool(config.sigma.band_extrapolation):
        why = "it reads the band-extrapolation sweep; set use_band_extrapolation = true"
    elif bool(config.debug.sigma_omega_grid_debug):
        why = "it keeps on-shell band diagonals; unset sigma_omega_grid_debug"
    elif not coerce_compute_mode(mode).is_pole_route or not (
            mpa_sigma_runs_scalar_executor(config)):
        why = ("it is wired into the scalar tangential pole executor only (compute_mode = tangential, "
               f"scalar or bare_transverse); this stage is {getattr(mode, 'value', mode)}")
    elif getattr(getattr(config, "qp_solver", None), "value", "one_shot_dft") != "one_shot_dft":
        why = "it reports one-shot band diagonals; qp_solver must be one_shot_dft"
    if why is not None:
        raise ValueError(
            f"GATE band_extrapolation_checkpoints: band_extrapolation_checkpoints = "
            f"{counts} refuses: {why}.")


def validate_band_extrapolation(config, mode, *, print_fn=None):
    """Refuse unsupported explicit requests before screening; report at Sigma."""
    _validate_band_checkpoints(config, mode)
    # AUTO-DISABLED, LOUDLY: a stage with no bracketed pole sum (static, or a
    # bispinor MPA fit) keeps the full-band sum.
    scalar_mpa = mpa_sigma_runs_scalar_executor(config)
    if bool(config.sigma.band_extrapolation) and not (
            band_extrapolation_is_consumable((mode,), scalar_mpa=scalar_mpa)):
        explicit_switch = bool(getattr(
            config.sigma, "band_extrapolation_explicit", False))
        explicit_scheme = bool(getattr(
            config.sigma, "band_extrapolation_bracket_scheme_explicit",
            False))
        explicit = explicit_switch or explicit_scheme
        run_modes = sigma_stage_modes(config, fallback=mode)
        consumable = band_extrapolation_is_consumable(
            run_modes, scalar_mpa=scalar_mpa)
        ladder = " -> ".join(getattr(m, "value", str(m)) for m in run_modes)
        bracket_scheme = getattr(
            config.sigma, "band_extrapolation_bracket_scheme",
            BRACKET_SCHEME_DEFAULT)
        if explicit and not consumable:
            raise NotImplementedError(
                f"Band extrapolation was explicitly configured "
                f"(use_band_extrapolation = true; "
                f"band_extrapolation_bracket_scheme = "
                f"{bracket_scheme}), but NO "
                f"stage of this run consumes it.  This run's Σ schemes are "
                f"[{ladder}]; the "
                f"stage refusing here is compute_mode = "
                f"{getattr(mode, 'value', mode)}.  The band-convergence "
                f"extrapolation is wired into the bracketed pole-sum Σ_c "
                f"(gn_ppm / hl_ppm, scalar mpa, and the bispinor tangential "
                f"routes bispinor_gw = bare_transverse and "
                f"full_tangential), and for a static stage "
                f"this is a CORRECTNESS "
                f"guard rather than a wiring gap: the 1/N -> 0 limit point is "
                f"mode-dependent, and on a static Coulomb hole it overshoots "
                f"the exact answer by ~340 meV and gets WORSE with more bands "
                f"(MEASURED against BerkeleyGW's exact static CH: 94.9 meV MAE "
                f"at nband 60 rising to 288.2 at nband 124, against 171.3 "
                f"falling to 32.8 for GN-PPM).  A bispinor MPA fit is "
                f"not extrapolated: unvalidated.  Use "
                f"compute_mode = gn_ppm, a scalar mpa, or a bispinor "
                f"tangential route, add "
                f"a gnppm stage to the sc_stage_N_type ladder, or set "
                f"use_band_extrapolation = false.  (This deck NAMES the key; "
                f"had it been left at its default the feature would have "
                f"disabled itself here with a note instead of refusing.  A "
                f"ladder containing ANY gn_ppm / hl_ppm stage also does not "
                f"refuse — the non-consuming stages in it disable themselves and the "
                f"run continues.)")
        if print_fn is None:
            return
        if explicit:
            why = (f"this deck NAMES the key and a PPM stage in this run's "
                   f"ladder [{ladder}] will consume it — this stage is not "
                   f"that one, so it is skipped here rather than refusing "
                   f"the run")
        else:
            why = ("no deck key named it; use_band_extrapolation defaults on")
        if getattr(mode, "is_dynamic", False):
            because = (
                "MPA is dynamic, so the static Coulomb-hole measurement is "
                "NOT the reason here.  A bispinor MPA fit is unmeasured; the "
                "1/N -> 0 limit has never been measured on it, so "
                "extrapolating would be an unvalidated claim, not a "
                "correction.  The bispinor tangential routes "
                "(bare_transverse and full_tangential) run the scalar "
                "executor and ARE extrapolated")
        else:
            because = (
                "The 1/N -> 0 limit is MODE-DEPENDENT and is wrong for a "
                "static Coulomb hole: measured against BerkeleyGW's exact "
                "static CH it ANTI-converges, 94.9 -> 288.2 meV MAE as nband "
                "goes 60 -> 124, overshooting by ~340 meV, while GN-PPM "
                "improves 171.3 -> 32.8 over the same range")
        log.info(
            f"  Σc band extrapolation: AUTO-DISABLED for compute_mode = "
            f"{getattr(mode, 'value', mode)} ({why}).  {because}.  "
            f"This stage's Σ is the ordinary full-band sum.")

    # NOTHING IS REBOUND HERE: the stage kernels select their own band sum.


def _call_static_photon_sigma(
        Gij, config, hartree_basis_rotation, mesh_xy, meta, occupation_state,
        photon_response, print_fn, wfns, wfns_transverse, *, blocks=None):
    """Run ``compute_static_photon_sigma`` and unpack head/Lorentz diagnostics."""
    from .cohsex_sigma import _resolve_Gij
    from .photon_sigma import compute_static_photon_sigma
    photon_Gij = _resolve_Gij(Gij, meta, mesh_xy, occupation_state)
    kwargs = {} if blocks is None else dict(blocks=blocks)
    (sig_x, sig_sx, sig_coh,
     head_diag, sigma_diag) = compute_static_photon_sigma(
        wfns_charge=wfns, wfns_transverse=wfns_transverse,
        Gij=photon_Gij, response=photon_response, meta=meta, mesh_xy=mesh_xy,
        head_diagnostics=config.debug.sigma_freq_debug_output,
        diagnostic_basis_rotation=hartree_basis_rotation,
        diagnostic_input_basis=(
            "qp" if hartree_basis_rotation is not None else "dft"),
        print_fn=print_fn, **kwargs)
    ph_diag = head_diag.components_tskn_ry if head_diag is not None else None
    ph_basis = head_diag.output_basis if head_diag is not None else None
    return photon_Gij, sig_x, sig_sx, sig_coh, ph_diag, ph_basis, sigma_diag.components_skij_ry


def _packed_static_sigma_channels(
        Gij, builds_static_screened, config, hartree_basis_rotation, mesh_xy, meta, mode,
        occupation_state, photon_head_sigma_basis, photon_head_sigma_diag, photon_response,
        print_fn, static_head_terms, wfns, wfns_transverse):
    """Produce all static packed-photon Sigma channels and diagnostics."""
    if not builds_static_screened or mode is not ComputeMode.COHSEX:
        raise ValueError(
            "static packed-photon mode reached Sigma outside "
            "compute_mode=cohsex; "
            "the config/driver envelope should have refused this before "
            "screening allocation.")
    if photon_response is None:
        raise RuntimeError(
            "static packed-photon mode reached Sigma without the "
            "packed static photon response.  Refusing instead of "
            "falling back to charge-only screened COHSEX.")
    if static_head_terms is not None:
        raise ValueError(
            "static packed-photon mode received scalar static_head_terms. "
            "Its "
            "q->0 policy already lives in the packed four-current V/W; "
            "a scalar correction would double count the charge sector "
            "and omit coupled current wings.")
    _, sig_x, sig_sx, sig_coh, ph_diag, ph_basis, sigma_lorentz = _call_static_photon_sigma(
        Gij, config, hartree_basis_rotation, mesh_xy, meta, occupation_state,
        photon_response, print_fn, wfns, wfns_transverse)
    if ph_diag is not None:
        photon_head_sigma_diag, photon_head_sigma_basis = ph_diag, ph_basis
    return sig_x, sig_sx, sig_coh, photon_head_sigma_diag, photon_head_sigma_basis, sigma_lorentz


def _packed_dynamic_sigma_channels(
        Gij, V_q, builds_static_screened, config, hartree_basis_rotation, mesh_xy, meta,
        mode, occupation_state, photon_head_sigma_basis, photon_head_sigma_diag,
        photon_response, print_fn, static_head_terms, wfns, wfns_transverse):
    """Produce the scalar exchange and frozen packed-current Sigma channels."""
    from .cohsex_sigma import compute_sigma_x
    from .photon_sigma import PHOTON_BLOCKS_CURRENT
    if photon_response is None:
        raise RuntimeError(
            "dynamic packed-photon route reached Sigma without the "
            "packed static photon response.  Refusing instead of "
            "falling back to charge-only screened Sigma with no "
            "transverse channel at all.")
    if builds_static_screened:
        raise ValueError(
            f"dynamic packed-photon route reached Sigma with a mode "
            f"that builds static screened channels "
            f"({getattr(mode, 'value', mode)}); the packed current "
            "blocks and a static screened charge Sigma would both "
            "claim the SX/COH columns.")
    photon_Gij, cur_x, cur_sx, cur_coh, ph_diag, ph_basis, sigma_lorentz = (
        _call_static_photon_sigma(
            Gij, config, hartree_basis_rotation, mesh_xy, meta, occupation_state,
            photon_response, print_fn, wfns, wfns_transverse,
            blocks=PHOTON_BLOCKS_CURRENT))
    sig_x = compute_sigma_x(
        wfns, V_q, meta, mesh_xy,
        Gij=photon_Gij, static_head_terms=static_head_terms,
        wfns_transverse=None, bispinor_v_q_path=None, occupation_state=None,
    )
    current_correlation = (cur_sx - cur_x) + cur_coh
    sig_x = sig_x + cur_sx + cur_coh
    if print_fn is not None:
        _bare_ry, _corr_ry = jax.device_get((
            jnp.max(jnp.abs(jnp.diagonal(cur_x, axis1=-2, axis2=-1))),
            jnp.max(jnp.abs(jnp.diagonal(current_correlation, axis1=-2, axis2=-1))),
        ))
        log.debug(
            f"  packed photon current sector (static, w = 0): bare "
            f"exchange max|diag| = {float(_bare_ry) * RYD_TO_EV:.6e} eV, static "
            f"correlation max|diag| = {float(_corr_ry) * RYD_TO_EV:.6e} eV "
            "(exactly zero in the bare-transverse family, where "
            "W_TT = D_TT and W_CT = 0); both booked into sigX")
    if ph_diag is not None:
        photon_head_sigma_diag, photon_head_sigma_basis = ph_diag, ph_basis
    return sig_x, None, None, photon_head_sigma_diag, photon_head_sigma_basis, sigma_lorentz


def compute_bare_exchange_channel(
    wfns,
    V_q,
    meta,
    mesh_xy,
    *,
    config,
    mode,
    Gij=None,
    static_head_terms=None,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    occupation_state=None,
):
    """Compute bare exchange ``(sig_x, sigma_lorentz)`` (shared by Sigma and early host-staged exchange)."""
    from .cohsex_sigma import compute_sigma_x

    _bispinor_sigma = (
        wfns_transverse is not None and bispinor_v_q_path is not None)
    retain_lorentz = _bispinor_sigma and (
        not (mode.is_pole_route or mode is ComputeMode.CD)
        or config.debug.sigma_lorentz_debug_output)
    # Charge pending input work to its boundary, not to exchange.
    with timing.section("sigma.input_wait"):
        timing.stage_wait(wfns, wfns_transverse, V_q, Gij)
    with timing.section("sigma.exchange") as sec:
        sigma_x_result = compute_sigma_x(
            wfns, V_q, meta, mesh_xy,
            Gij=Gij,
            static_head_terms=static_head_terms,
            wfns_transverse=wfns_transverse,
            bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
            occupation_state=occupation_state,
            return_transverse=retain_lorentz,
        )
        sec.watch(sigma_x_result)
    sigma_lorentz = None
    if retain_lorentz:
        sig_x, sig_x_b = sigma_x_result
        sigma_lorentz = jnp.stack((
            sig_x - sig_x_b,
            jnp.zeros_like(sig_x_b),
            sig_x_b,
        ))
    else:
        sig_x = sigma_x_result
    if Gij is None:
        from common.production_report import emit_milestone
        _sx_shape = tuple(int(d) for d in np.shape(sig_x))
        _nb_s = int(getattr(meta, "nb_sigma", _sx_shape[-1] if _sx_shape else 0))
        _nk_s = _sx_shape[0] if _sx_shape else int(getattr(meta, "nk_tot", 0))
        _sx_details: list[tuple[str, str]] = [
            ("matrix", f"{_nb_s} x {_nb_s} bands on {_nk_s} k"),
        ]
        if bool(getattr(config, "bispinor", False)):
            _sb_on = bool(getattr(config, "bispinor_transverse_exchange", True))
            _sb_skip = int(getattr(config, "bispinor_transverse_exchange_skip_bands", 0) or 0)
            _sb_txt = ("active" + (f" (skip {_sb_skip} core bands)" if _sb_skip > 0 else "")
                       if _sb_on else "disabled (bispinor_transverse_exchange = false)")
            _sx_details.append(("transverse Sigma^B", _sb_txt))
        emit_milestone(
            "Computed bare exchange Sigma_x",
            elapsed_s=sec.elapsed,
            details=_sx_details,
        )
    return sig_x, sigma_lorentz


def _static_sigma_channels(
        Gij, V_q, W_by_role, bispinor_v_q_path, config, hartree_basis_rotation, mesh_xy,
        meta, mode, mu_bases, occupation_state, photon_response, print_fn,
        static_head_terms, wfns, wfns_transverse, *, precomputed_sigma_x=None):
    """Produce static Sigma channels through the existing mode owners."""
    from .cohsex_sigma import compute_cohsex_sigma
    W_static = W_by_role.get("static", V_q)
    builds_static_screened = mode_builds_channels(
        mode, SigmaChannel.SX, SigmaChannel.COH)
    photon_head_sigma_diag = None
    photon_head_sigma_basis = None
    sigma_lorentz = None
    sig_x_b = None
    sector_dynamic = (W_by_role.get("tangential", {}).get("representation")
                      == "sector-ordered-ph")
    if not sector_dynamic and packed_photon_replaces_charge_sigma(config):
        (sig_x, sig_sx, sig_coh, photon_head_sigma_diag, photon_head_sigma_basis, sigma_lorentz) = _packed_static_sigma_channels(
            Gij, builds_static_screened, config, hartree_basis_rotation, mesh_xy, meta, mode,
            occupation_state, photon_head_sigma_basis, photon_head_sigma_diag, photon_response,
            print_fn, static_head_terms, wfns, wfns_transverse)
    elif not sector_dynamic and uses_dynamic_packed_photon_route(config):
        (sig_x, sig_sx, sig_coh, photon_head_sigma_diag, photon_head_sigma_basis, sigma_lorentz) = _packed_dynamic_sigma_channels(
            Gij, V_q, builds_static_screened, config, hartree_basis_rotation, mesh_xy, meta, mode,
            occupation_state, photon_head_sigma_basis, photon_head_sigma_diag, photon_response,
            print_fn, static_head_terms, wfns, wfns_transverse)
    elif not sector_dynamic and uses_static_photon_response(config):
        raise NotImplementedError(
            f"packed four-current mode with compute_mode = "
            f"{getattr(mode, 'value', mode)} has no Sigma branch.  The "
            "packed operator serves compute_mode = cohsex (static, all "
            "sixteen blocks) and the two-point plasmon-pole pair (dynamic "
            "charge block, static current blocks).  mpa has no independent "
            "static-role W for the bare family's CC block "
            "(gw.screening.screening_requests_for returns none for it), so "
            "it is refused rather than approximated; see "
            "gw_config.PACKED_PHOTON_COMPUTE_MODES.")
    elif builds_static_screened:
        with timing.section("sigma.cohsex") as _sec_csx:
            cohsex = compute_cohsex_sigma(
                wfns, V_q, W_static, meta, mesh_xy,
                Gij=Gij,
                do_screened=True,
                static_head_terms=static_head_terms,
                compute_bare_x=True,
                wfns_transverse=wfns_transverse,
                bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
                occupation_state=occupation_state,
            )
            _sec_csx.watch(cohsex["sig_sx"], cohsex["sig_coh"])
        sig_x = cohsex["sig_x"]
        sig_sx = cohsex["sig_sx"]
        sig_coh = cohsex["sig_coh"]
        sig_x_b = cohsex["sig_x_b"]
        if Gij is None:
            from common.production_report import emit_milestone
            _csx_shape = tuple(int(d) for d in np.shape(sig_sx))
            _nb_s = int(getattr(meta, "nb_sigma", _csx_shape[-1] if _csx_shape else 0))
            _nk_s = _csx_shape[0] if _csx_shape else int(getattr(meta, "nk_tot", 0))
            emit_milestone(
                "Computed static SX + COH (COHSEX)",
                elapsed_s=_sec_csx.elapsed,
                details=(("matrix", f"{_nb_s} x {_nb_s} bands on {_nk_s} k"),),
            )
        if sig_x_b is not None:
            sigma_xc_incumbent = sig_sx + sig_coh
            sigma_lorentz = jnp.stack((
                sigma_xc_incumbent - sig_x_b,
                jnp.zeros_like(sig_x_b),
                sig_x_b,
            ))
    elif precomputed_sigma_x is not None:
        sig_x, sigma_lorentz = precomputed_sigma_x
        sig_sx = sig_coh = None
    else:
        # Pass V_q (resident, QHostSpill, or QirrOperator(values=QHostSpill))
        # directly to compute_bare_exchange_channel -> compute_sigma_x, which
        # natively streams host spills in 2D sub-tiles without restoring Q*M.
        sig_x, sigma_lorentz = compute_bare_exchange_channel(
            wfns, V_q, meta, mesh_xy,
            config=config, mode=mode, Gij=Gij,
            static_head_terms=static_head_terms,
            wfns_transverse=wfns_transverse,
            bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
            occupation_state=occupation_state,
        )
        sig_sx = sig_coh = None
    return W_static, sig_x, sig_sx, sig_coh, sigma_lorentz, photon_head_sigma_diag, photon_head_sigma_basis


def _sigma_hartree_fields(
        band_slices, config, hartree_basis_rotation, mesh_xy, meta, omit_v_h, print_fn,
        sig_x, sym, wfn, *, clear_retained: bool = True):
    """Produce the exact Hartree fields in the Sigma basis."""
    if omit_v_h:
        sig_h = jnp.asarray(0, dtype=sig_x.dtype)
        h_transverse = None
    else:
        with timing.section("sigma.hartree") as sec:
            sig_h, h_transverse = _compute_live_hartree(
                config, meta, band_slices, mesh_xy,
                wfn=wfn, sym=sym, clear_retained=clear_retained)
            sec.watch(sig_h, h_transverse)
        if hartree_basis_rotation is None:
            from common.production_report import emit_milestone
            from .hartree import take_last_hartree_stats
            _hstats = take_last_hartree_stats()
            _hdetails: list[tuple[str, str]] = []
            if _hstats:
                _chg = f"{_hstats['charge']:.2f} e"
                if _hstats.get("rel_err") is not None:
                    _chg += f" (rel err {_hstats['rel_err']:.1e})"
                _hdetails.append(("valence charge", _chg))
                _coul = ("2D slab truncation" if _hstats.get("truncation_2d")
                         else "3D periodic")
                _hdetails.append((
                    "Hartree energy",
                    f"{_hstats['hartree_energy_ry']:.2f} Ry ({_coul})",
                ))
            if bool(getattr(config, "bispinor", False)):
                _ht_txt = ("active (alpha.A)" if h_transverse is not None
                           else "disabled (scalar V_H only)")
                _hdetails.append(("transverse H_T", _ht_txt))
            emit_milestone(
                "Computed valence density and Hartree potential",
                elapsed_s=sec.elapsed,
                details=_hdetails,
            )
        if sig_h.dtype != sig_x.dtype:
            sig_h = jnp.asarray(sig_h, dtype=sig_x.dtype)
        if hartree_basis_rotation is not None:
            rotation = _place_band_rotation(
                hartree_basis_rotation, mesh_xy, sig_h.dtype)
            sig_h = _rotate_v_h_to_qp(sig_h, rotation, mesh=mesh_xy)
    v_h_scalar = sig_h
    if h_transverse is not None and hartree_basis_rotation is not None:
        h_transverse = _rotate_v_h_to_qp(
            jnp.asarray(h_transverse, dtype=sig_h.dtype),
            rotation,
            mesh=mesh_xy)
    if h_transverse is not None:
        sig_h = sig_h + h_transverse
    return sig_h, v_h_scalar, h_transverse


def _static_sigma_result(
        h_transverse, mode, omit_v_h, photon_head_sigma_basis, photon_head_sigma_diag,
        sig_coh, sig_h, sig_sx, sig_x, sigma_lorentz, v_h_scalar):
    """Produce the existing static-mode Sigma result."""
    if mode is ComputeMode.X_ONLY:
        sigma_xc, sx_out, coh_out = sig_x, sig_x, jnp.zeros_like(sig_x)
    elif mode is ComputeMode.COHSEX:
        sigma_xc, sx_out, coh_out = sig_sx + sig_coh, sig_sx, sig_coh
    else:
        return None
    return SigmaResult(
        v_h_kij_ry=sig_h,
        v_h_scalar_kij_ry=v_h_scalar,
        h_transverse_kij_ry=h_transverse,
        hartree_omitted=bool(omit_v_h),
        sigma_x_kij_ry=sig_x,
        sigma_xc_kij_ry=sigma_xc,
        sigma_sx_kij_ry=sx_out,
        sigma_coh_kij_ry=coh_out,
        sigma_lorentz_skij_ry=sigma_lorentz,
        photon_head_sigma_diag_tskn_ry=photon_head_sigma_diag,
        photon_head_sigma_basis=photon_head_sigma_basis,
    )


def _compute_mpa_sigma(
        W_by_role, band_slices, config, e_qp_ev, fixed_quadrature_session, h_transverse,
        input_dir, iteration_head, material_class, mesh_xy, meta, occupation_state,
        omit_v_h, print_fn, sig_h, sig_x, sigma_lorentz, sym, v_h_scalar, wfn, wfns,
        write_sigma_omega_h5, wfns_transverse, mu_bases):
    """Produce the tangential or contour-deformation Sigma result."""
    from .head_correction import HeadSigmaDiag
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .efermi import resolve_sigma_efermi_ry
    from .ppm_pipeline import (
        band_count_point, extrapolate_sigma_body, plan_sigma_band_brackets, release_la_workspace)
    from .ppm_windows import sigma_regularization_for_config
    sigma_w_model = getattr(config.sigma, "w_model", "tangential")
    cd_handle = W_by_role.get("cd_stream")
    # W from samples on the imaginary axis (gw.band_tail_samples): no fitted model, and Sigma_c is the
    # band-diagonal term of the band tail alone.
    w_samples = getattr(W_by_role.get("_band_tail"), "samples", None)
    if w_samples is not None and w_samples.ceiling is None:
        fit_path = head_fit_path = fit_identity = fit_digest = None
        log.debug("  Sigma frequency integration: none (samples of W on the imaginary axis)")
    elif cd_handle is not None:
        # Contour deformation (gw.cd.sigma is the body kernel below): no fitted
        # model and no body-bound head; head_correction = off is enforced at
        # parse (GATE cd_head_unimplemented).  Everything else on this seam --
        # eta, Fermi reference, branches, finalize -- is shared unchanged.
        fit_path = head_fit_path = fit_identity = fit_digest = None
        log.debug("  Sigma frequency integration: contour_deformation (gw.cd)")
    else:
        fit_path, head_fit_path, fit_identity, fit_digest = _mpa_sigma_model_resources(
            W_by_role, sigma_w_model, config.head.correction)
    _xi = sigma_regularization_for_config(config)
    log.debug(_xi.describe())
    if material_class == "metal":
        if occupation_state is None:
            raise ValueError(
                "Full-frequency Sigma on a metallic WFN (material class inferred from "
                "its occupations) requires the iteration's occupation_state "
                "(the fixed-N occupation solve); "
                "got None. The QSGW driver passes it; a direct caller "
                "must construct one from the current spectrum.")
    sigma_efermi_ry, sigma_efermi_provenance = resolve_sigma_efermi_ry(
        occupation_state=occupation_state, wfn=wfn)
    sector_handle = W_by_role.get("tangential", {})
    head = None
    if head_fit_path is None:
        if sector_handle.get("direct_photon_head") == "first_order_cc_ct_tc_tt":
            log.debug("  tangential photon Γ: first-order direct CC/CT/TC/TT included in sector poles")
        else:
            log.debug("  tangential scalar head: OFF by explicit head_correction policy")
    else:
        if not isinstance(head_fit_path, dict):
            raise TypeError(
                f"tangential scalar head must be an in-memory dict; got {type(head_fit_path).__name__}"
            )
        head = head_fit_path
        compatible_occ_hashes = ()
        if occupation_state is not None:
            from .efermi import legacy_square_mesh_occupation_digests
            compatible_occ_hashes = legacy_square_mesh_occupation_digests(
                occupation_state.f_kn, int(meta.b_id_4_user))
        from .mpa.sigma import assert_head_body_occupation_match
        head_occ_match = assert_head_body_occupation_match(
            head.get("occupation_stamps") or {}, occupation_state,
            compatible_occ_hashes=compatible_occ_hashes)
        if head_occ_match == "legacy_zero_pad":
            log.debug(
                "  MPA scalar head: occupation provenance matched an exact "
                "legacy square-mesh zero-pad encoding.")
    from .dynamic_sigma import sigma_on_shell_request
    # The windows are planned on the states' own energies; under
    # sigma_omega_grid_debug on the omega grid (and the sweep's options are
    # the grid's own: they are the checkpoint identity).
    request = None
    if bool(config.debug.sigma_omega_grid_debug):
        body_options = dict(omega_grid_ry=config.omega_grid_ry)
    else:
        request = sigma_on_shell_request(
            config, e_eval_ev=e_qp_ev, wfn=wfn, sym=sym, meta=meta,
            band_slices=band_slices, efermi_ry=sigma_efermi_ry, print_fn=print_fn)
        body_options = dict(request=request)
    body_options.update(
        efermi_ry=sigma_efermi_ry,
        occupation_state=occupation_state,
        regularization_width_ry=_xi.resolved_ry,
        edge_factor=float(config.sigma.window_edge_factor),
        quadrature_eps=float(config.sigma.quadrature_eps),
        omega_grid_step_ry=(
            float(config.sigma.omega_step_ev) / RYD_TO_EV),
        pole_batch_size=4,
        expected_screening_diagrams=config.screening.diagrams,
        fixed_quadrature_session=(
            None if fixed_quadrature_session is None else
            fixed_quadrature_session.setdefault(sigma_w_model, {})),
        material_class=material_class,
        print_fn=print_fn)
    patch = getattr(config, "sc_coarse_windows_ev", None) or None
    if patch is not None and cd_handle is None:
        # THE COARSE (SEMICORE) WINDOWS (gw.qp_support): their samples sit in
        # the grid below the near support and are evaluated at their own eta,
        # in crossing rule windows grouped by the node law (sigma_box_plan),
        # at max(sigma_quadrature_eps, qp_support.SEMICORE_EPS).  The scalar
        # body and every sector call (mpa.sector_sigma) read the same labels.
        from .qp_support import stencil_eta_uniform, window_labels
        base_eta_ev = _xi.resolved_ry * RYD_TO_EV
        grid_omega_ev = np.asarray(config.omega_grid_ev, dtype=np.float64)
        grid_eta_ev, grid_group = window_labels(grid_omega_ev, patch, base_eta_ev)
        if request is None:
            eta_ev, group = grid_eta_ev, grid_group
            e_rel_ev = np.asarray(e_qp_ev, dtype=np.float64) - sigma_efermi_ry * RYD_TO_EV
            covered = (e_rel_ev >= float(grid_omega_ev[0])) & (e_rel_ev <= float(grid_omega_ev[-1]))
            mixed = covered & ~stencil_eta_uniform(grid_omega_ev, e_rel_ev, patch, base_eta_ev)
            if mixed.any():
                log.warning(
                    f"  WARNING Sigma omega-grid Z stencil straddles a coarse/near eta jump "
                    f"for {int(np.count_nonzero(mixed))} state(s)",
                    extra=message(
                        "sigma_z_stencil_eta_jump",
                        found=("mixed-eta states", f"{int(np.count_nonzero(mixed))} state(s)"),
                    ),
                )
        else:
            omega_ev = np.asarray(request.frequencies_ry, dtype=np.float64) * RYD_TO_EV
            eta_ev, group = window_labels(omega_ev, patch, base_eta_ev)
        body_options.update(omega_eta_ry=eta_ev / RYD_TO_EV, omega_group=group,
                            group_fixed=tuple(bool(w[3]) for w in patch))
    lorentz_output = bool(config.debug.sigma_lorentz_debug_output)
    if not lorentz_output:
        sigma_lorentz = None

    plan = None
    # Every MPA pole sum brackets its Green band sum exactly as the PPM route
    # does (one executor, one plan owner, one pooled fit): the scalar body,
    # and the four-current body's CC class (mpa.sector_sigma).
    if (cd_handle is None and bool(config.sigma.band_extrapolation)
            and band_extrapolation_is_consumable(
                (ComputeMode.TANGENTIAL,), scalar_mpa=mpa_sigma_runs_scalar_executor(config))):
        plan = plan_sigma_band_brackets(
            config, wfns, meta, print_fn=print_fn,
            where="sigma_dispatch MPA plan seam",
            checkpoints_ok=sector_handle.get("representation") != "sector-ordered-ph")
        # Before the checkpoint: the bracket plan is part of the sweep's identity.
        # Under band_extrapolation_checkpoints the sweep sums the union plan
        # and keeps this plan's N1/N3 matrices (BandBracketPlan.sweep_*).
        body_options.update(band_brackets=plan.sweep_bounds, band_counts=plan.sweep_counts)
        if plan.checkpoints is not None:
            body_options.update(band_matrix_counts=plan.sweep_matrix_counts)
    # With samples of W the sweep holds the lowest poles alone, which a checkpoint's identity does not know.
    checkpoint = None if w_samples is not None else _sweep_checkpoint(
        config, input_dir, fit_identity, fit_digest, head, lorentz_output,
        e_qp_ev=e_qp_ev, body_options=body_options, band_slices=band_slices,
        efermi_ry=sigma_efermi_ry, request=request)

    def finalize(cubes, host):
        from runtime.padding import PaddedAxis
        from .head_correction import HeadSigmaDiag
        from .ppm_sigma import BandDiagonalSlots
        axis, head_diag = host["band_axis"], host["head_diag"]
        unextrap = cubes["unextrap"]
        if host.get("unextrap_diagonal_slots"):
            # The raw twin is kept as its band-diagonal slots, not a cube.
            unextrap = BandDiagonalSlots(unextrap, mesh_xy)
        return finalize_dynamic_sigma(
            cubes["body"],
            HeadSigmaDiag(**head_diag) if isinstance(head_diag, dict) else head_diag,
            sigma_band_axis=PaddedAxis(**axis) if isinstance(axis, dict) else axis,
            sig_x=sig_x, sig_h=sig_h,
            v_h_scalar=v_h_scalar, h_transverse=h_transverse,
            hartree_omitted=bool(omit_v_h),
            e_qp_ev=e_qp_ev,
            config=config, meta=meta, mesh_xy=mesh_xy,
            sym=sym, wfn=wfn, band_slices=band_slices,
            input_dir=input_dir,
            write_sigma_omega_h5=write_sigma_omega_h5,
            sigma_lorentz_static_skij_ry=sigma_lorentz,
            sigma_c_odd_body_omega=cubes["odd"],
            band_extrapolation=host["band_extrapolation"],
            sigma_c_body_omega_unextrap=unextrap,
            ppm_odd_even_residue_ratio=host["odd_even_residue_ratio"],
            print_fn=print_fn,
            efermi_ry=sigma_efermi_ry,
            efermi_provenance=sigma_efermi_provenance)

    band_tail = W_by_role.get("_band_tail")
    if checkpoint is not None and bool(getattr(config, "restart", False)):
        from file_io.sigma_checkpoint import read_sigma_checkpoint
        with timing.section("sigma.checkpoint_read", announce=True):
            restored = read_sigma_checkpoint(checkpoint[0], identity=checkpoint[1],
                                             mesh=mesh_xy, print_fn=print_fn)
        if restored[0] is not None:
            if band_tail is not None:
                band_tail.release_work()        # its Sigma_c is in the checkpoint
                from .hartree import clear_retained_psi_G
                clear_retained_psi_G()
            from .ppm_pipeline import observing_window_source, publish_window_source
            if (sigma_w_model == "tangential" and observing_window_source()
                    and sector_handle.get("representation") != "sector-ordered-ph"):
                _hd_raw = restored[1].get("head_diag") if isinstance(restored[1], dict) else None
                _hd_pub = HeadSigmaDiag(**_hd_raw) if isinstance(_hd_raw, dict) else _hd_raw
                publish_window_source(
                    member="tangential", wfns=wfns, meta=meta, config=config,
                    model=dict(W_by_role["tangential"]), head=_hd_pub, efermi_ry=sigma_efermi_ry,
                    request=request, occupation_state=occupation_state)
            return finalize(_checkpoint_values(restored[0], request, mesh_xy), restored[1])
    import time
    sweep_started = time.monotonic()
    if band_tail is not None:
        # The second stage of the tail (gw_jax._screen_with_band_tail), now that Sigma_c
        # is really swept.  It may recompute (h_sub, h_inv) from the still-live bare V_q
        # and reuse retained occupied psi_G, so bare V_q and retained_psi_G are released
        # immediately afterward (even on error) before the Sigma_c sweep.
        from .hartree import clear_retained_psi_G
        from .ppm_pipeline import _maybe_release_v_after_fit
        try:
            W_by_role.pop("_band_tail_finish")()
        finally:
            _maybe_release_v_after_fit()
            clear_retained_psi_G()
        release_la_workspace(mesh_xy)
    if sector_handle.get("representation") == "sector-ordered-ph":
        from .mpa.sector_sigma import compute_sector_sigma
        if lorentz_output:
            from .qsgw_utils import build_qsgw_sigma_xc
            e_qp_rel_ev = (np.asarray(e_qp_ev, dtype=np.float64)
                           - sigma_efermi_ry * RYD_TO_EV)
            zero_x = jnp.zeros_like(sig_x)

            def lorentz_shell(value):
                shell, _ = build_qsgw_sigma_xc(
                    value.sigma_c_kij, zero_x, config.omega_grid_ev,
                    e_qp_rel_ev, mesh_xy,
                    replicated_output=False,
                    band_axis=value.band_axis,
                    out_of_grid=config.sigma.out_of_grid)
                return shell
        else:
            lorentz_shell = None

        sector_result = compute_sector_sigma(
            sector_handle, (wfns, wfns_transverse), mu_bases, meta, mesh_xy,
            lorentz_shell=lorentz_shell,
            **body_options)
        if lorentz_output:
            body, (ct_shell, tt_shell) = sector_result
            # The finalizer assigns CC as the exact residual of the total
            # QSGW matrix after the mixed and transverse parts.
            sigma_lorentz = sigma_lorentz.at[1].add(ct_shell).at[2].add(tt_shell)
        else:
            body = sector_result
    elif w_samples is not None and not int(band_tail.receipt.get("low_poles", 0)):
        from .band_tail_samples import empty_body
        body = empty_body(wfns, request, mesh_xy, n_k=int(sym.nk_tot))
    elif w_samples is not None:
        # The excitations of W below the ceiling, one by one; the samples hold all others.
        body = compute_sigma_c_mpa_omega_grid(
            wfns, fit_path, meta, mesh_xy, sigma_w_model=sigma_w_model,
            fit_identity=fit_identity, fit_digest=fit_digest,
            pole_ceiling_ry=float(w_samples.ceiling), **body_options)
    elif cd_handle is not None:
        from .cd.sigma import compute_sigma_c_cd_omega_grid
        # The CD body takes an explicit frequency axis: the on-shell request's
        # distinct frequencies, or the deck grid under sigma_omega_grid_debug.
        # With a request it returns the SPM/MPA route's on-shell operand
        # (OnShellSigma, gw.cd.sigma.cd_on_shell_body), never an omega-grid
        # cube on the deck's grid; its derivative slot is the CD derivative
        # accumulators' exact dSigma/domega on the pair table.
        with timing.section("sigma.cd_integrate"):
            body = compute_sigma_c_cd_omega_grid(
                wfns, cd_handle, meta, mesh_xy, sym=sym, config=config, run_dir=input_dir,
                sig_x=sig_x, on_shell_request=request, **dict(body_options, omega_grid_ry=(
                    config.omega_grid_ry if request is None else request.frequencies_ry)))
    else:
        body = compute_sigma_c_mpa_omega_grid(
            wfns, fit_path, meta, mesh_xy, sigma_w_model=sigma_w_model,
            fit_identity=fit_identity, fit_digest=fit_digest,
            **body_options)
    if band_tail is not None:
        # W above number_bands: the same states, windows and band counts, so the
        # extrapolation below sees one Sigma_c.
        from .band_tail import add_band_tail_sigma
        with quadrature_log.side_sweep("band tail"):
            body = add_band_tail_sigma(
                body, band_tail, wfns, meta, mesh_xy, config=config, options=body_options,
                efermi_ry=sigma_efermi_ry)
    head_diag = None
    if head is not None:
        if iteration_head is None:
            # One occupation state per call: on a metal the head splits its
            # residues by the same fixed-N state as the body, Sigma_x and the
            # SC map-0 head (sc_iteration: the map-entry state), never by the
            # WFN table.  The WFN table put occupancy 1 on bands below nelec
            # above E_F and moved Fe 4^3 one-shot Sigma_c by up to 3.89 eV
            # against SC map 0.
            sigma_bands = wfns.slices.sigma
            head_enk = np.asarray(wfns.enk[:, sigma_bands])
            head_occ = np.asarray(
                wfns.occ if occupation_state is None
                else occupation_state.f_kn)[:, sigma_bands]
        else:
            head_enk = np.asarray(iteration_head.sigma_energies_ry)
            head_occ = np.asarray(iteration_head.sigma_occupations)
        # The head Sigma(omega) is added to the body at the body's on-shell
        # energies, so it is measured from the body's reference (as ppm_pipeline's
        # body_efermi_ry).  The SC head's census mu displaced the head poles by
        # mu - E_F: +2.99 eV at CrI3 8x8 SC map 1, and map 0 != one-shot.
        # The closed form: the finalize add and the band-extrapolation fit
        # evaluate it where they read it.
        head_diag = HeadSigmaDiag.build(
            omega_grid_ry=np.asarray(config.omega_grid_ry),
            enk_ry=head_enk,
            efermi_ry=sigma_efermi_ry,
            occupations=head_occ,
            poles_ry=head["Omega_p"], residues_ry=head["B_p"],
            cell_volume=float(meta.cell_volume), nk_tot=int(meta.nk_tot))
    from .ppm_pipeline import observing_window_source, publish_window_source
    if (sigma_w_model == "tangential" and observing_window_source()
            and sector_handle.get("representation") != "sector-ordered-ph"):
        # TD-aGW's window Sigma reads the scalar tangential Sigma stage here
        # (ppm_pipeline.observe_window_sigma_source); with no open block this
        # is one empty list test and the stage is unchanged.
        publish_window_source(
            member="tangential", wfns=wfns, meta=meta, config=config,
            model=dict(W_by_role["tangential"]), head=head_diag, efermi_ry=sigma_efermi_ry,
            request=request, occupation_state=occupation_state)
    body_omega, body_odd = body.sigma_c_kij, body.sigma_c_odd_kij
    body_unextrap = extrap_payload = None
    if plan is not None:
        # The fit reads Sigma in the body's own omega frame (sigma_efermi_ry).
        if body_odd is not None:
            body_odd = band_count_point(body_odd, len(plan.sweep_counts) - 1)
        body_omega, extrap_payload, body_unextrap = extrapolate_sigma_body(
            replace(body, efermi_ry=sigma_efermi_ry), head_diag,
            e_state_ev=e_qp_ev, plan=plan, config=config, band_slices=band_slices,
            wfn=wfn, mesh_xy=mesh_xy, print_fn=print_fn)
    # The raw twin is the N3 band diagonal (BandDiagonalSlots) unless
    # sigma_freq_debug_output keeps its cube; its slots are what is kept.
    twin_slots = hasattr(body_unextrap, "at_omega_slots")
    cubes = dict(body=body_omega, odd=body_odd,
                 unextrap=body_unextrap.values if twin_slots else body_unextrap)
    axis = body.band_axis
    host = dict(head_diag=head_diag, band_extrapolation=extrap_payload,
                unextrap_diagonal_slots=twin_slots,
                odd_even_residue_ratio=body.odd_even_residue_ratio,
                band_axis=(None if axis is None else dict(
                    name=axis.name, logical=axis.logical, carrier=axis.carrier,
                    divisor=axis.divisor)))
    if checkpoint is not None:
        from file_io.sigma_checkpoint import (
            PAYOFF, checkpoint_pays, checkpointable, write_sigma_checkpoint)
        stored = _checkpoint_arrays(cubes, request)
        # The write finishes before finalize: finalize donates the body cube
        # to the head add, so nothing may still be reading it.
        jax.block_until_ready(cubes["body"])
        sweep_seconds = time.monotonic() - sweep_started
        pays, predicted = checkpoint_pays(stored or {}, sweep_seconds)
        from common.collectives import rank0_read
        pays, sweep_seconds = rank0_read(
            "sigma.checkpoint",
            stage="sigma.checkpoint_pays",
            read=lambda: [bool(pays), float(sweep_seconds)],
        )
        named = stored is not None and checkpointable(stored)
        log.debug(f"Sigma checkpoint: {'written' if pays and named else 'skipped'} (sweep "
                 f"{sweep_seconds:.0f} s{' >= ' if pays else ' < '}{PAYOFF:g} x "
                 f"write est {predicted:.0f} s"
                 f"{'' if named else '; a value has no named sharding or its own request'})")
        if pays and named:
            from file_io.sigma_checkpoint import discard_sigma_checkpoint
            try:
                with timing.section("sigma.checkpoint_write", announce=True):
                    # The head diagonal is stored as its closed form's fields.
                    nbytes, seconds = write_sigma_checkpoint(
                        checkpoint[0], identity=checkpoint[1], cubes=stored,
                        host=dict(host, head_diag=None if head_diag is None else
                                  asdict(head_diag)),
                        mesh=mesh_xy)
                log.debug(f"Sigma checkpoint: {nbytes / 2**30:.2f} GiB of swept cubes "
                         f"written in {seconds:.1f} s to {checkpoint[0]}")
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                # A restart point never costs the sweep it protects; the
                # collective writers raise the same refusal on every rank.
                discard_sigma_checkpoint(checkpoint[0])
                log.warning(
                    f"Sigma checkpoint: write failed and {checkpoint[0]} was "
                    f"removed; finalizing without it",
                    extra=message(
                        "sigma_checkpoint_write_failed",
                        found=("write error", f"{type(exc).__name__}: {str(exc)[:300]}"),
                        lines=("the Sigma sweep result is unaffected; a restart "
                               "recomputes the sweep",)))
    return finalize(cubes, host)


def _compute_ppm_sigma(
        V_q, W_by_role, W_static, band_slices, config, e_qp_ev, fixed_quadrature_session,
        h_transverse, head_resolver, input_dir, iteration_head, mesh_xy, meta, mode,
        occupation_state, omit_v_h, photon_head_sigma_basis, photon_head_sigma_diag,
        print_fn, quad, sig_h, sig_x, sigma_lorentz, sym, v_h_scalar, wfn, wfns,
        write_sigma_omega_h5, *, consume_screening=False,
        hl_zeta_source=None, V_q_scr=None, hartree_basis_rotation=None):
    """Produce the two-point plasmon-pole Sigma result."""
    from .ppm_pipeline import compute_ppm_sigma_pipeline
    if bool(getattr(config, "restart", False)):
        log.debug("Sigma checkpoint: none on the PPM route (no W digest reaches this seam "
                 "to authenticate one); the sweep is recomputed")
    if mode.ppm_model is None:
        raise NotImplementedError(
            f"compute_sigma_xc: compute_mode = "
            f"{getattr(mode, 'value', mode)} reaches the Σ dispatch with no "
            f"Σ kernel of its own.  The static channels are handled above "
            f"(X_ONLY, COHSEX) and the dynamic branch below is the two-point "
            f"plasmon-pole pipeline, which this mode is not; it is refused "
            f"here rather than run under another ansatz's name.  A new mode "
            f"needs its own branch here, a row in "
            f"gw_config.MODE_SIGMA_CHANNELS, and a case in "
            f"gw.screening.screening_requests_for.")
    prefitted_ppm = W_by_role.get("ppm_prefitted")
    if prefitted_ppm is None and mode is not ComputeMode.HL_PPM and "probe" not in W_by_role:
        raise KeyError(
            f"compute_sigma_xc: PPM mode {mode!r} requires "
            f"W_by_role['probe'] (set by screening_requests_for).")
    ppm_outputs = compute_ppm_sigma_pipeline(
        consume_screening=consume_screening,
        wfns=wfns,
        V_q=V_q,
        W_static_q=W_static,
        W_probe_q=W_by_role.get("probe"),
        prefitted_ppm=prefitted_ppm,
        hl_zeta_source=hl_zeta_source,
        V_q_scr=V_q_scr,
        U_qp=hartree_basis_rotation,
        quad=quad,
        config=config, meta=meta, mesh_xy=mesh_xy,
        head_resolver=head_resolver,
        band_slices=band_slices, wfn=wfn, sym=sym,
        iteration_head=iteration_head,
        occupation_state=occupation_state,
        fixed_quadrature_session=(
            None if fixed_quadrature_session is None else
            fixed_quadrature_session.setdefault("ppm", {})),
        e_qp_ev=e_qp_ev,
        print_fn=print_fn,
    )
    return finalize_dynamic_sigma(
        ppm_outputs.sigma_c_body_omega,
        ppm_outputs.head_sigma_diag_w_kn_ry,
        sigma_band_axis=ppm_outputs.band_axis,
        photon_head_sigma_diag_tskn_ry=photon_head_sigma_diag,
        photon_head_sigma_basis=photon_head_sigma_basis,
        sigma_lorentz_static_skij_ry=sigma_lorentz,
        sig_x=sig_x, sig_h=sig_h,
        v_h_scalar=v_h_scalar, h_transverse=h_transverse,
        hartree_omitted=bool(omit_v_h),
        e_qp_ev=e_qp_ev,
        config=config, meta=meta, mesh_xy=mesh_xy,
        sym=sym, wfn=wfn, band_slices=band_slices,
        input_dir=input_dir,
        write_sigma_omega_h5=write_sigma_omega_h5,
        band_extrapolation=ppm_outputs.band_extrapolation,
        sigma_c_body_omega_unextrap=(
            ppm_outputs.sigma_c_body_omega_unextrap),
        ppm_probe_hermiticity_residual=(
            ppm_outputs.probe_hermiticity_residual),
        ppm_odd_even_residue_ratio=ppm_outputs.odd_even_residue_ratio,
        print_fn=print_fn,
        # Read Sigma in the frame the PPM body was built in (its current
        # midgap), not wfn.efermi -- audit 2026-09-23 item 2.
        efermi_ry=ppm_outputs.efermi_ry,
        efermi_provenance=(
            None if ppm_outputs.efermi_ry is None else "midgap"),
    )


def _spill_idle_screening_roles(
    W_by_role: dict, V_q, *, spilled_out: dict | None = None,
) -> dict:
    """Spill device-resident screening roles in ``W_by_role`` to host across Sigma_x/Hartree.

    Populates ``spilled_out`` (if given) incrementally so a ``finally:`` block
    restores already-spilled roles even if an error occurs mid-loop.  Never
    spills ``V_q`` itself.
    """
    import dataclasses
    from common import collectives

    v_arr = getattr(V_q, "values", V_q)
    spilled_roles: dict = spilled_out if spilled_out is not None else {}
    spills_by_id: dict[int, object] = {}
    for role, val in list(W_by_role.items()):
        if isinstance(val, jax.Array):
            arr = val
            is_qirr = False
        elif hasattr(val, "values") and isinstance(val.values, jax.Array):
            arr = val.values
            is_qirr = True
        else:
            continue
        if arr is v_arr or arr.is_deleted():
            continue
        arr_id = id(arr)
        spill = spills_by_id.get(arr_id)
        if spill is None:
            spill = spills_by_id[arr_id] = collectives.spill_to_host(arr)
        W_by_role[role] = (
            dataclasses.replace(val, values=spill) if is_qirr else spill
        )
        spilled_roles[role] = (is_qirr, arr_id)
    return spilled_roles


def _restore_spilled_screening_roles(W_by_role: dict, spilled_roles: dict) -> None:
    """Restore screening roles previously spilled by :func:`_spill_idle_screening_roles`."""
    if not spilled_roles:
        return
    import dataclasses
    from common import collectives

    restored_by_id: dict[int, jax.Array] = {}
    for role, (is_qirr, arr_id) in spilled_roles.items():
        if role not in W_by_role:
            continue
        val = W_by_role[role]
        spill = val.values if is_qirr else val
        if not isinstance(spill, collectives.HostSpill):
            continue
        arr = restored_by_id.get(arr_id)
        if arr is None:
            arr = restored_by_id[arr_id] = collectives.restore_from_host(spill)
        W_by_role[role] = (
            dataclasses.replace(val, values=arr) if is_qirr else arr
        )
    spilled_roles.clear()


def _should_spill_idle_w_for_sigma_x(
    *,
    consume_screening,
    builds_static_screened: bool,
    has_prefitted_ppm: bool,
    mode: ComputeMode,
    W_by_role: dict,
    V_q,
    wfns,
    mesh_xy: Mesh,
    precomputed_sigma_x=None,
    omit_v_h: bool = False,
    room_bytes: int | None = None,
    stage_plan=None,
) -> bool:
    """Decide whether idle device-resident ``W_by_role`` must spill to host across ``Sigma_x + Hartree``.

    Preserves full host spill whenever HBM is tight (``used + sx_extra > 0.85 * budget``)
    or on emulated CPU unit tests, while skipping the redundant multi-GB D2H + H2D round
    trip on Tier-1 GPU-resident decks when ``W`` + ``V_q`` + ``Sigma_x`` fits comfortably
    within ``0.85 * budget`` (or when ``LORRAX_TIER_PIN=gpu``).  Uses only process-agreed
    budget/room queries so all ranks take the identical branch.
    """
    if not (
        bool(consume_screening)
        and not builds_static_screened
        and not has_prefitted_ppm
        and mode is not ComputeMode.X_ONLY
        and mode is not ComputeMode.COHSEX
        and bool(W_by_role)
    ):
        return False
    if precomputed_sigma_x is not None and omit_v_h:
        return False
    from common.collectives import tier_pin_policy
    if tier_pin_policy() == "gpu":
        return False
    is_accel = any(
        getattr(d, "platform", "cpu") != "cpu"
        for d in getattr(mesh_xy, "local_devices", ())
    )
    if not is_accel:
        return True
    from common.gpu_utils import device_budget_bytes
    from common.stage_plan import resolve_room
    budget = float(device_budget_bytes())
    live_room = float(resolve_room("sigma.spill_w", stage_plan=stage_plan, room_bytes=room_bytes, shared=True)[0])
    if budget <= 0.0 or live_room <= 0.0:
        return True
    ranks = max(1, int(getattr(mesh_xy, "size", 1)))
    v_arr = getattr(V_q, "values", V_q)
    if isinstance(v_arr, jax.Array) and not v_arr.is_deleted() and v_arr.ndim >= 3:
        qm_v = float(v_arr.size * v_arr.dtype.itemsize) / float(ranks)
        m_v = qm_v / float(max(1, int(v_arr.shape[0])))
    else:
        qm_v = 0.0
        m_v = 0.0
    _carrier = getattr(wfns, "green_parent", None)
    _src_wf = _carrier if _carrier is not None else wfns
    _wf_layout = str(getattr(_src_wf, "layout", getattr(wfns, "layout", "face")) or "face")
    _px = max(1, int(mesh_xy.shape["x"])) if hasattr(mesh_xy, "shape") else 1
    _py = max(1, int(mesh_xy.shape["y"])) if hasattr(mesh_xy, "shape") else ranks
    f_bytes = 0.0
    _seen_f_ids: set[int] = set()
    for attr in ("psi_nmu", "psi_mun"):
        a = getattr(_src_wf, attr, None)
        if isinstance(a, jax.Array) and not a.is_deleted() and id(a) not in _seen_f_ids:
            _seen_f_ids.add(id(a))
            sh = getattr(a, "sharding", None)
            if sh is not None and hasattr(sh, "shard_shape"):
                f_bytes += float(int(np.prod(sh.shard_shape(a.shape))) * int(a.dtype.itemsize))
            else:
                div = (_px if attr == "psi_mun" else _py) if _wf_layout == "axis" else ranks
                f_bytes += float(int(a.size) * int(a.dtype.itemsize)) / float(max(1, div))
    sx_extra = max(4.0 * m_v, 1.5 * qm_v) + f_bytes + 0.5e9
    live_used = max(0.0, budget - live_room)
    return (live_used + sx_extra) > 0.85 * budget


def compute_sigma_xc(
    mode: ComputeMode,
    *,
    wfns,
    V_q: jax.Array,
    W_by_role: dict,
    e_qp_ev: np.ndarray | None,
    static_head_terms,
    head_resolver,
    quad,
    config,
    meta,
    mesh_xy: Mesh,
    sym,
    wfn,
    band_slices,
    input_dir: str,
    Gij: jax.Array | None = None,
    wfns_transverse=None,
    bispinor_v_q_path: str | None = None,
    mu_bases=None,
    photon_response=None,
    write_sigma_omega_h5: bool = True,
    hartree_basis_rotation: jax.Array | None = None,
    omit_v_h: bool = False,
    iteration_head=None,
    occupation_state=None,
    material_class: str,
    fixed_quadrature_session=None,
    print_fn: Callable = print,
    consume_screening: bool = False,
    precomputed_sigma_x: tuple | None = None,
    hl_zeta_source=None,
    V_q_scr=None,
    room_bytes: int | None = None,
    stage_plan=None,
) -> SigmaResult:
    """Produce Sigma and Hartree fields; see docs/theory/bispinor-gw.md#dyson.

    ``photon_response`` is consumed: its packed V and W are deleted once the
    static channels have read them. ``consume_screening`` additionally
    transfers fresh one-shot PPM supports after persistence/static readers;
    callers must not read those buffers afterward. V remains borrowed and
    window-source observers disable this transfer.
    """
    _validate_sigma_stage(
        Gij, config, mode, print_fn)
    _builds_static_screened = mode_builds_channels(
        mode, SigmaChannel.SX, SigmaChannel.COH)
    _has_prefitted_ppm = "ppm_prefitted" in W_by_role
    _should_spill_w = _should_spill_idle_w_for_sigma_x(
        consume_screening=consume_screening,
        builds_static_screened=_builds_static_screened,
        has_prefitted_ppm=_has_prefitted_ppm,
        mode=mode, W_by_role=W_by_role, V_q=V_q, wfns=wfns, mesh_xy=mesh_xy,
        precomputed_sigma_x=precomputed_sigma_x, omit_v_h=bool(omit_v_h),
        room_bytes=room_bytes, stage_plan=stage_plan,
    )
    _spilled_w: dict = {}
    _keep_retained_for_band_tail = bool(
        W_by_role.get("_band_tail") is not None
        and getattr(getattr(config, "sigma", None), "band_tail", False)
    )
    try:
        try:
            if _should_spill_w:
                with timing.section("sigma.spill_w"):
                    _spill_idle_screening_roles(W_by_role, V_q, spilled_out=_spilled_w)
            (W_static, sig_x, sig_sx, sig_coh, sigma_lorentz, photon_head_sigma_diag, photon_head_sigma_basis) = _static_sigma_channels(
                Gij, V_q, W_by_role, bispinor_v_q_path, config, hartree_basis_rotation, mesh_xy, meta,
                mode, mu_bases, occupation_state, photon_response, print_fn, static_head_terms, wfns,
                wfns_transverse, precomputed_sigma_x=precomputed_sigma_x)
            if photon_response is not None:
                # The packed static photon response is consumed: its static channels were its
                # last reader, so its V and W end here, before Hartree and the tau sweep (3.1 GB
                # per rank on the CrI3 6x6 bispinor at P4).  The one caller drops it on return.
                for packed in {id(a): a for a in (photon_response.V_packed,
                                                  photon_response.W_packed)}.values():
                    packed.delete()
            (sig_h, v_h_scalar, h_transverse) = _sigma_hartree_fields(
                band_slices, config, hartree_basis_rotation, mesh_xy, meta, omit_v_h, print_fn, sig_x,
                sym, wfn, clear_retained=(not _keep_retained_for_band_tail))
        finally:
            if _spilled_w:
                with timing.section("sigma.restore_w"):
                    _restore_spilled_screening_roles(W_by_role, _spilled_w)
                W_static = W_by_role.get("static", V_q)
        if mode is ComputeMode.X_ONLY or mode is ComputeMode.COHSEX:
            return _static_sigma_result(
                h_transverse, mode, omit_v_h, photon_head_sigma_basis, photon_head_sigma_diag, sig_coh,
                sig_h, sig_sx, sig_x, sigma_lorentz, v_h_scalar)
        # Dynamic modes (MPA + the PPM pair) all evaluate the QSGW Σ_c at QP
        # energies — one check above both branches, one message.
        if e_qp_ev is None:
            raise ValueError(
                f"compute_sigma_xc: dynamic mode {mode!r} requires e_qp_ev "
                "(QP energies for the QSGW Σ_c evaluation).")
        if mode.is_pole_route or mode is ComputeMode.CD:
            return _compute_mpa_sigma(
                W_by_role, band_slices, config, e_qp_ev, fixed_quadrature_session, h_transverse,
                input_dir, iteration_head, material_class, mesh_xy, meta, occupation_state, omit_v_h,
                print_fn, sig_h, sig_x, sigma_lorentz, sym, v_h_scalar, wfn, wfns,
                write_sigma_omega_h5, wfns_transverse, mu_bases)
        return _compute_ppm_sigma(
            V_q, W_by_role, W_static, band_slices, config, e_qp_ev, fixed_quadrature_session,
            h_transverse, head_resolver, input_dir, iteration_head, mesh_xy, meta, mode,
            occupation_state, omit_v_h, photon_head_sigma_basis, photon_head_sigma_diag, print_fn,
            quad, sig_h, sig_x, sigma_lorentz, sym, v_h_scalar, wfn, wfns, write_sigma_omega_h5,
            consume_screening=consume_screening,
            hl_zeta_source=hl_zeta_source,
            V_q_scr=V_q_scr,
            hartree_basis_rotation=hartree_basis_rotation)
    finally:
        if _keep_retained_for_band_tail:
            from .hartree import clear_retained_psi_G
            clear_retained_psi_G()


__all__ = [
    "SigmaResult",
    "finalize_dynamic_sigma",
    "compute_sigma_xc",
    "ROTATED_TO_DFT_FIELDS",
    "SIGMA_BASIS_FIELDS",
    "DFT_BASIS_FIELDS",
    "BASIS_FREE_FIELDS",
]
