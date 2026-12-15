"""GW driver output: banner, summary, and result serialization.

Analogous to QE's ``punch()`` / ``pw_restart_new`` — all format-specific
I/O lives here so the driver reads like a Methods section.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from common.units import RYD_TO_EV
from common.log import get_logger

log = get_logger(__name__)

# The channel-availability table (L1, jax-free) — the writers below ask it
# which Σ channels a run built instead of hand-checking mode strings.
from .gw_config import (
    ComputeMode, SigmaChannel, UNIMPLEMENTED_MODES, explain_missing_channels,
    mode_builds_channels, sigma_channels_for)
from .sigma_dispatch import SIGMA_KSET_FULL_BZ, SIGMA_KSET_STAR_WEDGE

HEAD_PERSIST_ITERATION_SEAM = "head-persist-iteration-seam-v1"


def _is_band_sharded_static(a) -> bool:
    """Whether a 3-D operator has either matrix axis partitioned."""
    spec = getattr(getattr(a, "sharding", None), "spec", None)
    if spec is None or getattr(a, "ndim", 0) != 3:
        return False
    spec = tuple(spec) + (None,) * (3 - len(tuple(spec)))
    return spec[1] is not None or spec[2] is not None

# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

@dataclass
class GWResults:
    """All quantities produced by a GW calculation, ready for serialization.

    Self-energy arrays are in **Rydberg** (the internal unit).  The writer
    converts to eV when producing human-readable files.

    Static-COHSEX components (``sig_sx``, ``sig_coh``) and bare exchange
    (``sig_x``) are always populated.  When ``use_ppm=True`` the dynamic
    correlation diagonal is in ``sigma_c_diag_at_dft_ry`` and the writer
    emits sigX/sigC columns instead of sigSX/sigCOH.

    Attributes
    ----------
    sig_sx : np.ndarray or jax.Array, (nk, nb, nb)
        Static screened-exchange Σ_SX (Ry).  In PPM mode this is still
        the static COHSEX value, retained for diagnostics/restart.
    sig_coh : np.ndarray or jax.Array, (nk, nb, nb)
        Static Coulomb-hole Σ_COH (Ry).
    sig_h : np.ndarray or jax.Array, (nk, nb, nb)
        Exact total direct contribution ``V_H + H_T`` (Ry).
    sig_h_scalar : np.ndarray or jax.Array, (nk, nb, nb)
        Source-resolved scalar charge Hartree contribution (Ry).
    h_transverse : np.ndarray, jax.Array, or None, (nk, nb, nb)
        Exact periodic transverse-current Hartree contribution (Ry), absent
        on charge-only runs.
    sig_x : np.ndarray or jax.Array, (nk, nb, nb)
        Bare exchange Σ_X (Ry).  Used as the "sigX" column in PPM mode
        and as a quality-of-fit check in COHSEX mode.
    E_qp_ry : np.ndarray, (nk, nb)
        Quasiparticle eigenvalues from diagonalisation (Rydberg); under SC
        the accepted map's output spectrum.
    U_qp : np.ndarray or None, (nk, nb, nb)
        Quasiparticle eigenvectors  U[k,m,n] = ⟨m_DFT|n_QP⟩; None under SC,
        whose rotations the SC driver writes.
    E_dft_ry : np.ndarray, (nk, nb)
        DFT reference eigenvalues (Rydberg).
    kin_ion_ry : np.ndarray, (nk, nb, nb)
        Pristine T + V_ion matrix (Ry); V_H is always separate and live.
    band_start, band_stop : int
        0-based band window [band_start, band_stop).
    use_ppm : bool
        If True, labels switch from SX/COH to X/C in output files and
        the writer pulls the correlated diagonal from
        ``sigma_c_diag_at_dft_ry``.
    self_consistent : bool
        Whether the self-energy was obtained self-consistently.
    sigma_c_diag_at_dft_ry : np.ndarray or None, (nk, nb)
        Diagonal of Σ_c interpolated at DFT energies (Ry).  Present only
        for PPM non-SC runs; the writer expands it to a band-diagonal
        matrix for the eqp0.dat ``sigC`` column.
    sigma_xc_at_dft_ev : np.ndarray or None, (nk, nb)
        Diagonal Σ_xc interpolated at DFT energies (eV).  Present only
        for G₀W₀-PPM non-self-consistent runs.
    sigma_omega_h5_path : str or None
        Path to the frequency-dependent σ(ω) HDF5 file, if written.
    tensors_filename : str or None
        Path to the ISDF restart file, for the closing status line.
    """

    sig_sx: np.ndarray
    sig_coh: np.ndarray
    sig_h: np.ndarray
    sig_x: np.ndarray
    E_qp_ry: np.ndarray
    U_qp: np.ndarray | None
    E_dft_ry: np.ndarray
    kin_ion_ry: np.ndarray
    band_start: int
    band_stop: int
    sig_h_scalar: np.ndarray | None = None
    h_transverse: np.ndarray | None = None
    # Bounded host mirrors used by rank-0 text writers when the corresponding
    # full operators remain P(None,'x','y')-sharded.  Local NumPy constructors
    # may omit them; band-sharded constructors must provide them.
    sig_sx_diag_ry: np.ndarray | None = None
    sig_coh_diag_ry: np.ndarray | None = None
    sig_h_diag_ry: np.ndarray | None = None
    sig_h_scalar_diag_ry: np.ndarray | None = None
    h_transverse_diag_ry: np.ndarray | None = None
    sig_x_diag_ry: np.ndarray | None = None
    kin_ion_diag_ry: np.ndarray | None = None
    use_ppm: bool = False
    self_consistent: bool = False
    # One-shot results are full-BZ; self-consistent results may be retained
    # on the loop's star wedge.  Every k-indexed field in this container uses
    # this same set.  Writers convert the complete set to the file wedge.
    sigma_kset: str = SIGMA_KSET_FULL_BZ
    sigma_c_diag_at_dft_ry: np.ndarray | None = None
    sigma_xc_at_dft_ev: np.ndarray | None = None
    # Output-conditioned ω-grid Σ_c diagonal (``sigma_omega_grid_debug``).
    # The live assembler derives BOTH C(E_DFT) and Z from this one curve; the
    # persisted full operator cube remains raw.  Shape (n_omega, nk,
    # nb_sigma), eV; ω is relative to the run's stamped reference.  The raw
    # twins (``_raw``) are the band sum truncated at N bands, no
    # spectral_shell tail, same conditioning (one-shot band extrapolation).
    sigma_c_omega_diag_ev: np.ndarray | None = None
    sigma_c_omega_diag_raw_ev: np.ndarray | None = None
    sigma_c_diag_at_dft_raw_ry: np.ndarray | None = None
    omega_rel_ev: np.ndarray | None = None
    #: The on-shell eqp operand (``eqp_bgw.ON_SHELL_*`` rows, (4, nk, nb),
    #: full BZ, degeneracy-averaged): the live assembler reads BOTH C(E_DFT)
    #: and Z from it.  None in static modes ⇒ Z=1.  ``_raw`` is its twin
    #: with the band sum truncated at N bands, no spectral_shell tail
    #: (``SigmaResult.sigma_c_on_shell_diag_unextrap``), present only on
    #: one-shot runs with band extrapolation on; it feeds sigma_diag.dat's
    #: sigC_raw, eqp0_raw and eqp1_raw columns.
    sigma_c_on_shell_diag: np.ndarray | None = None
    sigma_c_on_shell_diag_raw: np.ndarray | None = None
    # The energies Σ WAS EVALUATED AT this call (``SigmaResult.e_eval_ev``),
    # absolute eV, shape (nk_result, nb_sigma).  E_DFT for a one-shot run;
    # the map's input QP energies on the loop k-set under self-consistency.
    # eqp1's
    # linearization is centred here — ``eqp_bgw.compute_eqp_diag``.
    e_eval_ev: np.ndarray | None = None
    # The ω reference the Σ body was built with and the finalize read
    # at — a fixed-N μ on a metal, mid-gap on an insulator.
    # Computed once in the dynamic finalize (``dynamic_sigma``) from
    # ``meta.nelec`` (NOT from the sigma-window band count) and carried,
    # never re-derived.  Required by the eqp.dat writer in dynamic modes;
    # ``None`` in static modes.
    efermi_ev: float | None = None
    sigma_omega_h5_path: str | None = None
    tensors_filename: str | None = None
    #: Exact final-block q=0 photon-head diagonals in Ry, axes
    #: (term=X/SX/COH, sector=CC/CT+TC/TT, k, band).  ``None`` is accepted
    #: for historical constructors; the debug writer emits exact-zero columns.
    photon_head_sigma_diag_tskn_ry: np.ndarray | None = None
    photon_head_sigma_basis: str | None = None
    #: Physical Sigma_xc Lorentz split, axes (CC, CT+TC, TT, k, band), Ry.
    #: None on scalar runs, which keeps their text schema unchanged.
    sigma_lorentz_diag_skn_ry: np.ndarray | None = None
    #: Ordered-residue contribution to dynamic correlation, Ry.  Present only
    #: when the measured Global TRS verdict is broken.
    sigma_c_odd_diag_at_dft_ry: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.sigma_kset not in (
                SIGMA_KSET_FULL_BZ, SIGMA_KSET_STAR_WEDGE):
            raise ValueError(
                "GWResults.sigma_kset must be 'full_bz' or 'star_wedge'; "
                f"got {self.sigma_kset!r}")
        if self.sig_h_scalar is None:
            if self.h_transverse is not None:
                raise ValueError(
                    "GWResults: H_T requires an explicit scalar V_H component")
            # Historical charge-only callers: aggregate and scalar are the
            # same array, so no arithmetic or output byte changes.
            self.sig_h_scalar = self.sig_h
        if self.h_transverse is not None:
            if (self.sig_h_diag_ry is not None
                    and self.sig_h_scalar_diag_ry is not None
                    and self.h_transverse_diag_ry is not None):
                total = np.asarray(self.sig_h_diag_ry)
                parts = (np.asarray(self.sig_h_scalar_diag_ry)
                         + np.asarray(self.h_transverse_diag_ry))
            else:
                if any(_is_band_sharded_static(a) for a in (
                        self.sig_h, self.sig_h_scalar, self.h_transverse)):
                    raise ValueError(
                        "GWResults requires bounded Hartree diagonal mirrors "
                        "for band-sharded operators")
                # Legacy local constructors retain the full-matrix contract.
                total = np.asarray(self.sig_h)
                parts = (np.asarray(self.sig_h_scalar)
                         + np.asarray(self.h_transverse))
            if not np.array_equal(total, parts):
                raise ValueError(
                    "GWResults: sig_h must equal sig_h_scalar + "
                    "h_transverse exactly")


_RESULT_DIAGONAL_FIELDS = {
    "sig_sx": "sig_sx_diag_ry",
    "sig_coh": "sig_coh_diag_ry",
    "sig_h": "sig_h_diag_ry",
    "sig_h_scalar": "sig_h_scalar_diag_ry",
    "h_transverse": "h_transverse_diag_ry",
    "sig_x": "sig_x_diag_ry",
}


def _result_matrix_diag(results: GWResults, name: str):
    """Return a result component's host ``(nk,nb)`` diagonal only."""
    value = getattr(results, name)
    if value is None:
        return None
    cached = getattr(results, _RESULT_DIAGONAL_FIELDS[name])
    if cached is not None:
        return np.asarray(cached)
    if _is_band_sharded_static(value):
        raise ValueError(
            f"GWResults.{name} is band-sharded but its bounded diagonal "
            "mirror is missing")
    arr = np.asarray(value)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"GWResults.{name} must be (nk,nb,nb); got {arr.shape}")
    return np.diagonal(arr, axis1=1, axis2=2)


def sigma_table_to_file_wedge(
    sym, table, *, source_kset: str, k_axis: int = 0, file_sym=None,
    time_ordered_diagonal: bool = False,
) -> np.ndarray:
    """Put a tagged Sigma/result table on the WFN file wedge.

    The one-shot path supplies full-BZ tables.  The SC path supplies the
    loop's star wedge and therefore travels star wedge -> full BZ -> file
    wedge through the symmetry service.  This output-boundary conversion is
    not a second SC selection: every retained table remains on one k-set and
    is converted only while being serialized.
    """
    from symmetry_maps import (
        reduce_full_bz_to_file_wedge, unfold_star_wedge_to_full_bz)

    values = np.asarray(table)
    if k_axis:
        values = np.moveaxis(values, k_axis, 0)
    if source_kset == SIGMA_KSET_STAR_WEDGE and time_ordered_diagonal:
        # The diagonal of a time-ordered Sigma_c is EVEN under time reversal:
        # Sigma(r,r') = Sigma(r',r) gives <Tm|Sigma|Tn> = Sigma_nm, the
        # transpose, not the conjugate that Theta-commuting operators take.
        # A time-reversed row copies its parent's diagonal; conjugating it
        # flipped Im Sigma_c on every such k (gnppm_debug k = 2, 6, 7, 8;
        # owner 2026-09-24: time-ordered, Im > 0 below mu).
        #
        # One bounded tile of the omega axis at a time, unfolded and reduced
        # to the file wedge before the next: the full-BZ image of the
        # (nk, n_omega, nb) diagonal is never whole on the host (Fe 20^3:
        # 3.7 GB, three more copies live in the sum).  Rows are copied, so
        # a tile is the same elements through the same arithmetic.
        file_wedge = sym if file_sym is None else file_sym

        def on_file_wedge(tile):
            full = (np.asarray(unfold_star_wedge_to_full_bz(sym, tile.real))
                    + 1j * np.asarray(unfold_star_wedge_to_full_bz(sym, tile.imag)))
            return np.asarray(reduce_full_bz_to_file_wedge(file_wedge, full))

        if values.ndim == 3 and values.shape[1] > 1:
            per_slot = int(sym.nk_tot) * int(values.shape[2]) * 16
            step = max(1, (1 << 28) // max(1, per_slot))
            values = np.concatenate(
                [on_file_wedge(values[:, i:i + step])
                 for i in range(0, values.shape[1], step)], axis=1)
        else:
            values = on_file_wedge(values)
        return np.moveaxis(values, 0, k_axis) if k_axis else values
    elif source_kset == SIGMA_KSET_STAR_WEDGE:
        values = unfold_star_wedge_to_full_bz(sym, values)
    elif source_kset != SIGMA_KSET_FULL_BZ:
        raise ValueError(
            f"sigma_table_to_file_wedge: unknown k-set {source_kset!r}")
    values = np.asarray(reduce_full_bz_to_file_wedge(
        sym if file_sym is None else file_sym, values))
    return np.moveaxis(values, 0, k_axis) if k_axis else values


# ---------------------------------------------------------------------------
# Section / summary printers  (QE ``summary()`` pattern)
# ---------------------------------------------------------------------------


def print_section(title: str, print_fn=None):
    """Print a section divider: ---- TITLE ----"""
    log.debug("")
    log.debug("-" * 72)
    log.debug(f"  {title}")
    log.debug("-" * 72)


def print_system_summary(
    n_rmu: int,
    fft_grid: tuple[int, int, int],
    cell_volume: float,
    print_fn=print,
):
    """Print ISDF basis and grid metadata before the computation begins."""
    log.debug(f"  ISDF basis: {n_rmu} centroids")
    log.debug(
        f"  FFT grid: {fft_grid[0]}×{fft_grid[1]}×{fft_grid[2]}"
        f"   Cell volume: {cell_volume:.2f} a.u.³"
    )
    log.debug("")


# ---------------------------------------------------------------------------
# Restart persistence — the deck's write/skip decision, W0 + q→0 head scalars
# ---------------------------------------------------------------------------

def restart_tensor_writes_enabled(config, tensors_filename: str) -> bool:
    """``write_restart_tensors``: may this run persist the ISDF tensors?

    ONE decision point for a key that gates FOUR writes — the V_q / G0 /
    E_nk flush with its W0 placeholder, the ψ append, the centroid-hash
    stamp (all in ``gw_init.prepare_isdf_and_wavefunctions``) and the W0 +
    head-scalar write here.  On a bispinor run it also decides whether the
    four-current V goes to ``tmp/v_q_bispinor.h5`` or stays in the process
    (``gw.v_q_bispinor.ResidentBispinorV``).  Asking ``config.write_restart_tensors`` at
    four sites would be four chances for one of them to keep writing, and
    a restart file containing three of its five datasets is worse than no
    file at all: the ``W0_ready`` and window guards would pass on it.

    ANNOUNCED, ONCE, ON RANK 0.  Skipping the artifact is a policy the deck
    chose and it is invisible in every other way — the run simply gets
    faster and ``tmp/`` stays empty — so it says so.  Deduped on the
    filename through ``ffi.gate.announce_once``, which is also what keeps
    the four call sites to one line.

    Returns ``True`` when the writes should happen (the default, and
    today's behaviour unchanged).
    """
    if getattr(config, "write_restart_tensors", True):
        return True
    from ffi.gate import announce_once
    announce_once(
        ("write_restart_tensors", "off", tensors_filename),
        f"  [restart_write] write_restart_tensors = false — SKIPPING "
        f"{os.path.basename(tensors_filename)} entirely (V_qmunu, G0_mu_nu, "
        f"enk_full, psi_parent_y, W0_qmunu, head scalars).  Nothing in the GW "
        f"driver reads these back; a BSE run against this directory will "
        f"refuse on the missing file.",
        scope="rank0")
    return False


def _stamp_screening_diagrams_on_open_h5(f, config, *, members=None) -> None:
    """Stamp ``screening_diagrams`` onto an already-open writable HDF5 handle."""
    from file_io.restart_bundle import W_SERIES_MEMBERS

    diagrams = getattr(
        getattr(config, "screening", None), "diagrams", None)
    if diagrams is None:
        return
    label = str(getattr(diagrams, "value", diagrams))
    for name in (W_SERIES_MEMBERS if members is None else members):
        if name in f:
            f[name].attrs["screening_diagrams"] = label


def _stamp_screening_diagrams(tensors_filename: str, config, *, members=None) -> None:
    """Stamp which diagram set produced this ``W0_qmunu`` (QUALITY_PATTERNS #10).

    Data outlives the config that made it, and ``W0_qmunu`` is the most
    reused artifact this driver writes — the BSE reads it, the downfold
    driver reads it, a later restart reads it, and none of them has a
    Coulomb config of its own to check it against.  RPA and ladder-corrected
    W have identical shapes, identical flags and identical plausibility,
    so the file has to say which one it is.

    ``screening_diagrams = w_rpa`` is stamped too, not only ``w_bse``: an
    absent attr then means "written before the axis existed" rather than
    "written by the RPA path", and those are different facts.  Rank-0 h5py
    metadata write, after SlabIO has released the file — the same
    discipline, for the same reason, as the ``W0_ready`` stamp itself.

    Every member of the stored screened interaction is stamped with the same
    label (``file_io.restart_bundle.W_SERIES_MEMBERS``: the body
    ``W0_qmunu``, its q→0 head ``whead`` and the long-range channels
    ``W0_lr``), so a reader can refuse a torn file whose head and body come
    from different series (``restart_bundle.require_w0_series``).  The label
    is the series of THESE objects; the run's Sigma series is the separate
    file attribute of :func:`stamp_w0_route`.  ``members`` names the objects
    this persist wrote (default: every member present).
    """
    from file_io.commit_state import open_h5_settled
    from common.collectives import rank0_transaction

    diagrams = getattr(
        getattr(config, "screening", None), "diagrams", None)
    if diagrams is None:
        return

    def _write_stamp() -> None:
        with open_h5_settled(tensors_filename, "a") as f:
            _stamp_screening_diagrams_on_open_h5(f, config, members=members)

    rank0_transaction(
        tensors_filename, stage="restart_screening_diagrams_stamp", write=_write_stamp,
    )


def _canonicalize_capture_meta(capture):
    """Unpack only ``capture``'s host unfold tables (``sym_perm``, ``L_table``).

    Returns ``(capture_meta, mu_basis)`` with ``capture_meta.mu_basis = None``
    so ``RestartQStorage.with_capture`` never allocates a full unpacked
    ``X_ibz`` on device; the caller streams ``X_ibz`` through ``mu_basis``
    chunk-by-chunk directly into ``SlabIO``.
    """
    import dataclasses as _dc

    if capture is None or capture.mu_basis is None:
        return capture, None
    basis = capture.mu_basis
    if basis.is_identity:
        return _dc.replace(capture, mu_basis=None), None
    perm, L = basis.unpack_tables(capture.sym_perm, capture.L_table)
    n_pad = int(basis.n_canonical) - int(basis.n_logical)
    if n_pad:
        tail = np.broadcast_to(
            np.arange(basis.n_logical, basis.n_canonical, dtype=perm.dtype),
            (perm.shape[0], n_pad))
        perm = np.concatenate([perm, tail], axis=-1)
        L = np.concatenate(
            [L, np.zeros((L.shape[0], n_pad, 3), dtype=L.dtype)], axis=1)
    return _dc.replace(capture, sym_perm=perm, L_table=L, mu_basis=None), basis


def _resolve_w0_slab_layout(
    src_shape: tuple[int, ...],
    w_dtype,
    *,
    n_rmu_logical: int,
    mesh,
    mu_basis=None,
    name: str = "W0_qmunu",
    check_carrier_extent: bool = True,
):
    """Validate ``W0`` slab geometry and return ``(basis, padded_shape, shape, mu_tag, shape_attrs)``."""
    import jax
    from file_io.tagged_arrays import _mu_logical_shape, _shape_receipt_attrs
    from runtime.padding import padded_mu_axis

    src_shape_t = tuple(int(s) for s in src_shape)
    ndim = len(src_shape_t)
    basis = None if (mu_basis is None or mu_basis.is_identity) else mu_basis
    if basis is not None:
        if (ndim != 3
                or src_shape_t[1] != int(basis.n_packed)
                or src_shape_t[2] != int(basis.n_packed)):
            raise ValueError(
                f"_stream_write_w0_slab({name!r}): packed W shape {src_shape_t} "
                f"does not match basis n_packed={basis.n_packed}")
        n_can = int(basis.n_canonical)
        padded_shape = (src_shape_t[0], n_can, n_can)
    else:
        padded_shape = src_shape_t

    shape = _mu_logical_shape(
        padded_shape, (-2, -1), n_rmu_logical,
        where=f"write_w0_qmunu_to_h5 dataset {name!r}")
    mu_tag = padded_mu_axis(
        int(n_rmu_logical),
        mesh if mesh is not None else int(jax.device_count()))
    if check_carrier_extent and (
        padded_shape[-2] != int(mu_tag.carrier)
        or padded_shape[-1] != int(mu_tag.carrier)
    ):
        raise ValueError(
            f"write_w0_qmunu_to_h5 dataset {name!r}: canonical extent "
            f"{padded_shape[-2:]} disagrees with padded_mu_axis {mu_tag.carrier}")
    shape_attrs = _shape_receipt_attrs(
        padded_shape, shape,
        axis_receipts=((ndim - 2, mu_tag), (ndim - 1, mu_tag)))
    return basis, padded_shape, shape, mu_tag, shape_attrs


class DirectW0SlabWriter:
    """Stream 1-q GPU ``W0_q`` slices directly into ``SlabIO`` without ``W0_host``.

    Implements the ``AsyncQHostWriter`` protocol (``submit`` / ``flush`` /
    ``discard``) so ``w_isdf._run_1q_host_staged_dyson`` hands each solved 1-q
    device slice directly to ``SlabIO.write_slab`` (unpacking non-identity
    ``mu_basis`` on GPU in place) rather than spilling to a full ``Q * M`` host
    buffer and re-uploading it afterwards.

    Device buffer lifetime contract
    -------------------------------
    * On asynchronous ``SlabIO`` backends (``retained_previous_write_inputs > 0``),
      ``_FfiBackend._dispatch_write`` captures the submitted ``jax.Array`` in a
      background worker closure.  A submitted device slab is NEVER deleted until
      ``io.sync_writes()`` has completed.
    * When ``overlap_dyson=True``, mid-loop ``flush()`` calls (while
      ``written_count < nq``) return without blocking so ``W0_{q-1}``'s MPI-IO
      ``H5Dwrite`` overlaps with iteration ``q``'s Dyson solve; ``submit(q)``
      drains and deletes ``W0_{q-1}`` right before unpacking/submitting
      ``W0_q`` (at most one slab live in flight).
    * When ``overlap_dyson=False`` (e.g. ``disk_v`` reads ``V_qmunu`` from HDF5
      at the top of iteration ``q``, or tight GPU HBM budget), ``flush()``
      drains and deletes ``W0_{q-1}`` before iteration ``q`` begins (0 B extra
      GPU HBM peak).
    * ``discard()`` and ``__exit__`` ALWAYS drain ``io.sync_writes()`` before
      deleting any pending device buffer, preventing use-after-free on error.
    """

    def __init__(
        self,
        filename: str,
        *,
        src_shape: tuple[int, ...],
        dtype=np.complex128,
        n_rmu_logical: int,
        mesh,
        mu_basis=None,
        name: str = "W0_qmunu",
        slab_io=None,
        overlap_dyson: bool = True,
        use_posix_pwrite: bool = False,
    ) -> None:
        self._filename = str(filename)
        self._dtype = np.dtype(dtype)
        self._n_rmu_logical = int(n_rmu_logical)
        self._mesh = mesh
        self._name = str(name)
        self._nq = int(src_shape[0])
        (
            self._basis,
            self._padded_shape,
            self._shape,
            self._mu_tag,
            self._shape_attrs,
        ) = _resolve_w0_slab_layout(
            src_shape,
            self._dtype,
            n_rmu_logical=self._n_rmu_logical,
            mesh=mesh,
            mu_basis=mu_basis,
            name=self._name,
            check_carrier_extent=True,
        )
        self._external_io = slab_io
        self._owns_io = slab_io is None
        self._overlap_dyson = bool(overlap_dyson)
        self._use_posix_pwrite = bool(use_posix_pwrite)
        self._io = None
        self._t0: float = 0.0
        self._pending_slab = None
        self._pending_strips: list = []
        self._has_pending_write: bool = False
        self._written_count: int = 0
        self._logged: bool = False
        self._failed: bool = False
        self._failure_exc: BaseException | None = None
        self._write_elapsed_s: float = 0.0

    @property
    def elapsed_s(self) -> float:
        """Accumulated wall seconds spent opening, writing, draining, and closing W0."""
        return float(self._write_elapsed_s)

    @property
    def d2h_done_on_submit(self) -> bool:
        """True when ``SlabIO`` async contiguous write completes D2H before returning."""
        return bool(self._io is not None and getattr(self._io, "d2h_done_on_submit", False))

    @property
    def canonical_mu(self) -> int:
        return int(self._padded_shape[1])

    @property
    def basis(self):
        return self._basis

    @property
    def written_count(self) -> int:
        return self._written_count

    @property
    def overlap_dyson(self) -> bool:
        return self._overlap_dyson

    def __enter__(self) -> "DirectW0SlabWriter":
        import sys
        import time
        from file_io.slab_io import SlabIO

        self._t0 = time.time()
        _t_enter = time.perf_counter()
        create_attrs = (
            {**self._shape_attrs, "W0_ready": False}
            if self._name == "W0_qmunu"
            else self._shape_attrs
        )
        if self._external_io is None and self._use_posix_pwrite:
            io = SlabIO.open_contig_writer(
                self._filename,
                {self._name: (self._shape, self._dtype)},
                mesh=self._mesh,
                mode="a",
                attrs_by_name={self._name: create_attrs},
                commit_on_close=True,
            )
            self._io = io
            self._write_elapsed_s += max(0.0, time.perf_counter() - _t_enter)
            return self
        io = (
            SlabIO(self._filename, mode="a", mesh=self._mesh)
            if self._external_io is None
            else self._external_io
        )
        self._io = io
        try:
            create_kw = {"early_alloc": True} if self._use_posix_pwrite else {}
            io.create_dataset(
                self._name,
                shape=self._shape,
                dtype=self._dtype,
                attrs=create_attrs,
                **create_kw,
            )
            if self._use_posix_pwrite:
                io.prepare_contig_write((self._name,))
        except BaseException:
            self._io = None
            if self._owns_io:
                io.__exit__(*sys.exc_info())
            raise
        self._write_elapsed_s += max(0.0, time.perf_counter() - _t_enter)
        return self

    def _drain_pending_slab(self) -> None:
        import time
        import jax
        from common import timing

        if self.d2h_done_on_submit:
            if self._has_pending_write:
                self._has_pending_write = False
                _t_d = time.perf_counter()
                try:
                    with timing.section("persist_w0.write_slab_sync"):
                        self._io.flush_contig()
                finally:
                    self._write_elapsed_s += max(0.0, time.perf_counter() - _t_d)
            return

        slab = self._pending_slab
        strips = list(self._pending_strips)
        had_write = self._has_pending_write
        self._pending_slab = None
        self._pending_strips.clear()
        self._has_pending_write = False
        try:
            if had_write and self._io is not None:
                _t_d = time.perf_counter()
                try:
                    with timing.section("persist_w0.write_slab_sync"):
                        self._io.sync_writes()
                finally:
                    self._write_elapsed_s += max(0.0, time.perf_counter() - _t_d)
        finally:
            if slab is not None and isinstance(slab, jax.Array) and not slab.is_deleted():
                slab.delete()
            for st in strips:
                if isinstance(st, jax.Array) and not st.is_deleted():
                    st.delete()

    def submit(
        self,
        spill,
        q0: int,
        arr,
        *,
        delete: bool = True,
        overlap: bool = True,
        flush_prior: bool = True,
    ) -> None:
        """Stream device slice ``arr`` at leading offset ``q0`` directly into ``SlabIO``."""
        import time
        import jax
        from common import timing
        from runtime.padding import authenticate_axis

        del spill  # W0_host is intentionally untouched (0 B host spill).
        if self._io is None:
            raise RuntimeError(
                f"DirectW0SlabWriter({self._name!r}): submit called outside context manager"
            )
        if self.d2h_done_on_submit:
            if flush_prior or self._has_pending_write:
                self._drain_pending_slab()
            q_i = int(q0)
            w = int(arr.shape[0])
            slab = arr
            owns_slab = bool(delete)
            _t_sub = time.perf_counter()
            try:
                with timing.section("persist_w0.write_slab_q"):
                    if self._basis is not None:
                        slab = self._basis.unpack_operator(slab, consume=owns_slab)
                        owns_slab = True
                    if q_i == 0:
                        authenticate_axis(
                            slab, self._mu_tag, axis=-2,
                            where=f"write_w0_qmunu_to_h5 dataset {self._name!r}",
                        )
                        authenticate_axis(
                            slab, self._mu_tag, axis=-1,
                            where=f"write_w0_qmunu_to_h5 dataset {self._name!r}",
                        )
                    if w != 1:
                        raise ValueError(
                            f"DirectW0SlabWriter({self._name!r}): async contig writer requires 1-q slices, got {w}"
                        )
                    eff_overlap = bool(overlap and self._overlap_dyson)
                    self._io.write_slab(
                        self._name,
                        slab,
                        offset=(q_i, 0, 0),
                        valid_shape=(1, self._n_rmu_logical, self._n_rmu_logical),
                        async_contig=True,
                        overlap=eff_overlap,
                        delete=owns_slab,
                    )
                    self._written_count += w
                    self._has_pending_write = eff_overlap
            except BaseException as _sub_exc:
                self._failed = True
                if self._failure_exc is None:
                    self._failure_exc = _sub_exc
                if owns_slab and isinstance(slab, jax.Array) and not slab.is_deleted():
                    slab.delete()
                if delete and slab is not arr and isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
                raise
            finally:
                self._write_elapsed_s += max(0.0, time.perf_counter() - _t_sub)
            return
        # Always finish and free the previous slab BEFORE unpacking/submitting the
        # next one so at most one slab is live in flight and unpack_operator never
        # coexists with a prior pending slab on GPU.
        if flush_prior or self._pending_slab is not None or self._pending_strips or self._has_pending_write:
            self._drain_pending_slab()

        q_i = int(q0)
        w = int(arr.shape[0])
        slab = arr
        owns_slab = bool(delete)
        did_sync = False
        new_strips: list = []
        _t_sub = time.perf_counter()
        try:
            with timing.section("persist_w0.write_slab_q"):
                if self._basis is not None:
                    slab = self._basis.unpack_operator(slab, consume=owns_slab)
                    owns_slab = True
                if q_i == 0:
                    authenticate_axis(
                        slab, self._mu_tag, axis=-2,
                        where=f"write_w0_qmunu_to_h5 dataset {self._name!r}",
                    )
                    authenticate_axis(
                        slab, self._mu_tag, axis=-1,
                        where=f"write_w0_qmunu_to_h5 dataset {self._name!r}",
                    )
                if w == 1:
                    from file_io.restart_bundle import write_1q_face_sharded
                    did_sync = write_1q_face_sharded(
                        self._io, self._name, slab, self._mesh,
                        offset_q=q_i, sync=False, pending_out=new_strips,
                    )
                else:
                    self._io.write_slab(self._name, slab, offset=(q_i, 0, 0))
        except BaseException as _sub_exc:
            # NEVER call collective self._io.sync_writes() inside a 1-rank except
            # handler (MPI deadlock hazard); mark failed and let __exit__ run agreed teardown.
            self._failed = True
            if self._failure_exc is None:
                self._failure_exc = _sub_exc
            for st in new_strips:
                if isinstance(st, jax.Array) and not st.is_deleted():
                    st.delete()
            if owns_slab and isinstance(slab, jax.Array) and not slab.is_deleted():
                slab.delete()
            if delete and slab is not arr and isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()
            raise
        finally:
            self._write_elapsed_s += max(0.0, time.perf_counter() - _t_sub)

        self._written_count += w
        is_async = (not did_sync) and int(getattr(self._io, "retained_previous_write_inputs", 0)) > 0
        if is_async:
            self._has_pending_write = True
            if new_strips:
                # Strips hold the live async device inputs; source slab can be freed now.
                self._pending_strips.extend(new_strips)
                if owns_slab and isinstance(slab, jax.Array) and not slab.is_deleted():
                    slab.delete()
            else:
                self._pending_slab = slab if owns_slab else None
            if not overlap:
                self._drain_pending_slab()
        else:
            for st in new_strips:
                if isinstance(st, jax.Array) and not st.is_deleted():
                    st.delete()
            if owns_slab and isinstance(slab, jax.Array) and not slab.is_deleted():
                slab.delete()

    def flush(self, *, force: bool = False) -> None:
        """Drain pending async writes when required by overlap policy or at loop end."""
        if self._pending_slab is None and not self._pending_strips and not self._has_pending_write:
            return
        if force or (not self._overlap_dyson) or (self._written_count >= self._nq):
            self._drain_pending_slab()

    def discard(self) -> None:
        """Exception-safe teardown: drain safely unless submit already marked failed."""
        if self._failed:
            return
        self._drain_pending_slab()

    def __exit__(self, exc_type, exc, tb) -> bool:
        import time
        import jax
        from file_io.tagged_arrays import _log_restart_write

        deferred_slab = None
        deferred_strips: list = []
        try:
            if not self._failed and exc_type is None:
                self._drain_pending_slab()
            else:
                deferred_slab = self._pending_slab
                deferred_strips = list(self._pending_strips)
                self._pending_slab = None
                self._pending_strips.clear()
                self._has_pending_write = False
            if (not self._failed) and exc_type is None and self._written_count >= self._nq and not self._logged:
                self._logged = True
                _log_restart_write(
                    self._name, self._shape, self._dtype, time.time() - self._t0
                )
        finally:
            io = self._io
            self._io = None
            if io is not None:
                fail_exc = (
                    exc if exc is not None
                    else (
                        self._failure_exc if self._failure_exc is not None
                        else (
                            RuntimeError(f"DirectW0SlabWriter({self._name!r}) failed before completion")
                            if self._failed else None
                        )
                    )
                )
                if fail_exc is not None:
                    if getattr(io, "_context_error", None) is None:
                        io._context_error = fail_exc
                    _backend = getattr(io, "_backend", None)
                    if _backend is not None and getattr(_backend, "_context_error", None) is None:
                        _backend._context_error = fail_exc
                if self._owns_io:
                    _t_close = time.perf_counter()
                    try:
                        if exc_type is not None:
                            io.__exit__(exc_type, exc, tb)
                        else:
                            io.close()
                    finally:
                        self._write_elapsed_s += max(0.0, time.perf_counter() - _t_close)
            if deferred_slab is not None and isinstance(deferred_slab, jax.Array) and not deferred_slab.is_deleted():
                deferred_slab.delete()
            for st in deferred_strips:
                if isinstance(st, jax.Array) and not st.is_deleted():
                    st.delete()
        return False


def _stream_write_w0_slab(
    filename: str,
    W_src,
    *,
    n_rmu_logical: int,
    mesh,
    mu_basis=None,
    qirr=None,
    name: str = "W0_qmunu",
    chunk_bytes: int = 256 << 20,
    slab_io=None,
) -> tuple[int, ...]:
    """Collectively write ``W_src`` into ``SlabIO``, streaming unpack over q.

    Streams at most ``chunk_bytes`` per rank (minimum 1 q-slice) through
    ``mu_basis.unpack_operator`` directly into ``SlabIO.write_slab`` with
    ``offset=(q0, 0, 0)``, avoiding a full ``(nq, mu_X, mu_Y)`` unpacked
    device copy alongside live screening roles.  When ``slab_io`` is supplied,
    writes through the caller's already-open ``SlabIO`` handle (coalescing
    ``W0_qmunu``, ``W0_lr``, and head metadata into a single collective close
    and rank-0 HDF5 commit).  Returns the logical on-disk dataset ``shape``.
    """
    import time
    import jax
    from common import collectives as _coll
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import _log_restart_write
    from runtime.padding import authenticate_axis

    if W_src is None and not (qirr is not None and qirr.store_wedge):
        raise ValueError(
            "write_w0_qmunu_to_h5: no W0 array and no q-parent capture; a "
            "full-zone file needs the full-zone W0")
    if qirr is not None and qirr.store_wedge:
        if qirr.capture is None:
            raise ValueError(
                "write_w0_qmunu_to_h5: restart_q_storage resolved to 'ibz' "
                "but no pre-unfold W capture reached the writer.  W's wedge "
                "is the array the Dyson solve produced, one statement before "
                "screening unfolds it; slicing the unfolded W instead would "
                "make the stored block depend on an op-selection policy "
                "nobody froze for this purpose.")
        from .restart_q_storage import assert_capture_matches
        assert_capture_matches(
            qirr.capture, qirr.resolution,
            context="write_w0_qmunu_to_h5 preflight")
        capture_n_rmu = int(qirr.capture.n_rmu_logical)
        if capture_n_rmu != int(n_rmu_logical):
            raise ValueError(
                "write_w0_qmunu_to_h5 preflight: captured wedge declares "
                f"n_rmu_logical={capture_n_rmu}, writer was told "
                f"{int(n_rmu_logical)}; refusing before W0 mutation.")
        W_src = qirr.capture.X_ibz

    is_qirr_spill = (
        hasattr(W_src, "values")
        and hasattr(W_src, "n_full")
        and _coll.is_host_spill(W_src.values)
    )
    is_spill = _coll.is_host_spill(W_src)
    if is_qirr_spill:
        w_val = W_src.values
        if _coll.is_q_spill(w_val):
            w_dtype = np.dtype(w_val.dtype)
        elif isinstance(w_val, _coll.HostSpill):
            w_dtype = np.dtype(w_val.shards[0][1].dtype) if w_val.shards else np.dtype(np.complex128)
        else:
            w_dtype = np.dtype(w_val.dtype)
        src_shape = (int(W_src.n_full), int(w_val.shape[1]), int(w_val.shape[2]))
    elif _coll.is_q_spill(W_src):
        w_dtype = np.dtype(W_src.dtype)
        src_shape = tuple(int(s) for s in W_src.shape)
    elif isinstance(W_src, _coll.HostSpill):
        w_dtype = np.dtype(W_src.shards[0][1].dtype) if W_src.shards else np.dtype(np.complex128)
        src_shape = tuple(int(s) for s in W_src.shape)
    else:
        w_dtype = np.dtype(W_src.dtype)
        src_shape = tuple(int(s) for s in W_src.shape)

    nq = int(src_shape[0])
    basis, padded_shape, shape, mu_tag, shape_attrs = _resolve_w0_slab_layout(
        src_shape,
        w_dtype,
        n_rmu_logical=int(n_rmu_logical),
        mesh=mesh,
        mu_basis=mu_basis,
        name=name,
        check_carrier_extent=(
            (mu_basis is not None and not mu_basis.is_identity)
            or is_spill
            or is_qirr_spill
        ),
    )
    if basis is None and not is_spill and not is_qirr_spill:
        authenticate_axis(
            W_src, mu_tag, axis=-2,
            where=f"write_w0_qmunu_to_h5 dataset {name!r}")
        authenticate_axis(
            W_src, mu_tag, axis=-1,
            where=f"write_w0_qmunu_to_h5 dataset {name!r}")

    ranks = int(mesh.size) if mesh is not None else max(1, int(jax.device_count()))
    q_bytes_per_rank = (
        int(padded_shape[-2]) * int(padded_shape[-1]) * int(w_dtype.itemsize)
    ) // max(1, ranks)
    if is_spill or is_qirr_spill:
        # Strictly 1-q streaming from HostSpill / QHostSpill (<= 1*M GPU peak).
        q_chunk = 1
    else:
        q_chunk = max(1, min(nq, int(chunk_bytes) // max(1, q_bytes_per_rank))) if nq > 0 else 1

    import contextlib as _cl
    from file_io.restart_bundle import write_1q_face_sharded
    io_ctx = (
        _cl.nullcontext(slab_io)
        if slab_io is not None
        else SlabIO(filename, mode="a", mesh=mesh)
    )
    with io_ctx as io:
        _t0 = time.time()
        io.create_dataset(name, shape=shape, dtype=w_dtype, attrs=shape_attrs)
        if is_qirr_spill:
            from common import timing
            from common.progress import LoopProgress
            from symmetry_maps import unfold_isdf_operator as _unfold_op
            sym_perm_arr = np.asarray(W_src.sym_perm)
            L_tbl_arr = np.asarray(W_src.L_table)
            q_frac_arr = np.asarray(W_src.q_irr_frac, dtype=np.float64)
            id_perm = np.arange(int(W_src.values.shape[-1]))
            id_sym0 = (
                np.array_equal(sym_perm_arr[0], id_perm)
                and not np.any(L_tbl_arr[0])
            )
            prog = LoopProgress(
                nq,
                title=f"writing {name} (1-q unfold host stream)",
                item_name="q-slab",
                max_updates=min(max(1, nq), 10),
                quiet_single=True,
            )
            prog.start()
            for q_full in range(nq):
                with timing.section("persist_w0.write_slab_q"):
                    p_i = int(W_src.irr_idx[q_full])
                    sym_i = int(W_src.sym_idx[q_full])
                    v_p = _coll.slice_host_spill(W_src.values, p_i, p_i + 1)
                    row_q = v_p
                    try:
                        if not (sym_i == 0 and id_sym0):
                            row_q = _unfold_op(
                                v_p,
                                irr_idx=np.asarray([0], dtype=np.int32),
                                sym_idx=np.asarray([sym_i], dtype=np.int32),
                                sym_perm=sym_perm_arr,
                                L_table=L_tbl_arr,
                                q_irr_frac=q_frac_arr[p_i:p_i + 1],
                                mesh_xy=mesh,
                                n_sym_spatial=int(W_src.n_sym_spatial),
                                trs_rule=W_src.trs_rule,
                            )
                            if row_q is not v_p and isinstance(v_p, jax.Array) and not v_p.is_deleted():
                                v_p.delete()
                        if basis is not None:
                            row_q = basis.unpack_operator(row_q, consume=True)
                        if q_full == 0:
                            authenticate_axis(
                                row_q, mu_tag, axis=-2,
                                where=f"write_w0_qmunu_to_h5 dataset {name!r}")
                            authenticate_axis(
                                row_q, mu_tag, axis=-1,
                                where=f"write_w0_qmunu_to_h5 dataset {name!r}")
                        write_1q_face_sharded(
                            io, name, row_q, mesh,
                            offset_q=q_full, strip_bytes=int(chunk_bytes),
                        )
                    finally:
                        if row_q is not v_p and isinstance(row_q, jax.Array) and not row_q.is_deleted():
                            row_q.delete()
                        if isinstance(v_p, jax.Array) and not v_p.is_deleted():
                            v_p.delete()
                        del row_q, v_p
                prog.step()
            prog.finish()
        elif (not is_spill and basis is None and q_chunk >= nq
              and q_bytes_per_rank <= int(chunk_bytes)):
            io.write_slab(name, W_src)
        else:
            from common import timing
            from common.progress import LoopProgress
            q_starts = list(range(0, nq, q_chunk))
            n_slabs = len(q_starts)
            prog = None
            if n_slabs >= 1:
                prog = LoopProgress(
                    n_slabs,
                    title=f"writing {name} ({'1-q host stream' if is_spill else 'q-chunked'})",
                    item_name="q-slab",
                    max_updates=min(n_slabs, 10),
                    quiet_single=True,
                )
                prog.start()
            for q0 in q_starts:
                q1 = min(nq, q0 + q_chunk)
                with timing.section("persist_w0.write_slab_q"):
                    if is_spill:
                        slab = _coll.slice_host_spill(W_src, q0, q1)
                        owns_slab = True
                    else:
                        slab = W_src if (q0 == 0 and q1 == nq) else W_src[q0:q1]
                        owns_slab = isinstance(slab, jax.Array) and (q1 - q0 < nq) and (slab is not W_src)
                    try:
                        if basis is not None:
                            slab = basis.unpack_operator(slab, consume=owns_slab)
                            owns_slab = True
                        if q0 == 0 and (basis is not None or is_spill):
                            authenticate_axis(
                                slab, mu_tag, axis=-2,
                                where=f"write_w0_qmunu_to_h5 dataset {name!r}")
                            authenticate_axis(
                                slab, mu_tag, axis=-1,
                                where=f"write_w0_qmunu_to_h5 dataset {name!r}")
                        if q1 - q0 == 1:
                            write_1q_face_sharded(
                                io, name, slab, mesh,
                                offset_q=q0, strip_bytes=int(chunk_bytes),
                            )
                        else:
                            io.write_slab(name, slab, offset=(q0, 0, 0))
                            io.sync_writes()
                    finally:
                        if owns_slab and isinstance(slab, jax.Array) and not slab.is_deleted():
                            slab.delete()
                        del slab
                if prog is not None:
                    prog.step()
            if prog is not None:
                prog.finish()
        _log_restart_write(name, shape, w_dtype, time.time() - _t0)
    return tuple(int(s) for s in shape)


def _write_lr_channels_on_slab_io(
    io, *, Ft, P, gvec, v, q_frac, n_z, sys_dim, head_kernel, n_rmu_logical, mesh,
) -> None:
    """Write ``W0_lr`` form factors and metadata onto an already-open ``SlabIO`` handle."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as PS
    from file_io.tagged_arrays import LR_CHANNELS_GROUP

    expected = NamedSharding(mesh, PS(None, None, ("x", "y")))
    if (not isinstance(Ft, jax.Array) or Ft.ndim != 3
            or Ft.dtype != np.dtype(np.complex128)
            or not Ft.sharding.is_equivalent_to(expected, 3)):
        raise ValueError("LR form factors require complex128 all-rank centroid shards")
    if not 0 < int(n_rmu_logical) <= int(Ft.shape[-1]):
        raise ValueError("LR physical centroid count exceeds its device carrier")
    arrays = dict(
        P=np.asarray(P, np.complex128),
        gvec=np.asarray(gvec, np.int32),
        v=np.asarray(v, np.float64),
        q_frac=np.asarray(q_frac, np.float64),
    )
    nq, nl = map(int, Ft.shape[:2])
    shapes = dict(P=(nq, nl, nl), gvec=(nq, nl, 3), v=(nq, nl), q_frac=(nq, 3))
    if any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("LR channel metadata disagrees with its form-factor rows")
    name = f"{LR_CHANNELS_GROUP}/Ft"
    io.create_dataset(
        name, shape=tuple(Ft.shape[:-1]) + (int(n_rmu_logical),), dtype=Ft.dtype)
    io.write_slab(name, Ft)
    for key, value in arrays.items():
        io.write_attr(f"{LR_CHANNELS_GROUP}/{key}", value)
    io.stamp_dataset_attrs(LR_CHANNELS_GROUP, {
        "n_z": int(n_z),
        "sys_dim": int(sys_dim),
        "head_kernel": str(head_kernel),
        "convention": (
            "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); W0 = J + Ft^H "
            "[diag(1/v) - P]^-1 Ft (gw.lr_channels)"
        ),
    })


def _queue_qirr_on_slab_io(io, qirr, n_rmu_logical: int, *, w0_name: str = "W0_qmunu") -> None:
    """Queue ``stamp_qirr_tensor`` tables and attributes onto an open ``SlabIO`` handle."""
    import dataclasses as _dc
    import datetime
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import (
        CentroidClosureVerdict,
        QIRR_FORMAT_VERSION,
        QIRR_TABLE_SUFFIX,
        QIRR_VERSION_ATTR,
        qirr_generator_commit,
        validate_qirr_tables,
    )
    from .restart_q_storage import assert_capture_matches

    assert_capture_matches(
        qirr.capture, qirr.resolution, context="write_restart_state_to_h5")
    verdict = qirr.resolution.verdict
    if not isinstance(verdict, CentroidClosureVerdict):
        raise TypeError(
            f"stamp_qirr_tensor: closure_verdict must be a "
            f"CentroidClosureVerdict, got {type(verdict).__name__}")
    verdict.raise_if_not_closed(f"stamp_qirr_tensor({w0_name!r}) refuses q_irr storage")
    n_log = int(qirr.capture.n_rmu_logical)
    if n_log != int(n_rmu_logical):
        raise ValueError(
            f"write_restart_state_to_h5: the captured wedge declares "
            f"n_rmu_logical={n_log} but the writer was told "
            f"{int(n_rmu_logical)}.  The tables would be stripped to one "
            f"extent and the tensor clipped to the other, and the file "
            f"would describe two different centroid sets.")
    can = qirr.capture.tables().logical(n_log).canonical()
    q_storage = validate_qirr_tables(can, int(can.q_irr_frac.shape[0]), n_log)
    table_hash = can.digest()
    tgrp_name = w0_name + QIRR_TABLE_SUFFIX
    for field in _dc.fields(can):
        if field.name == "n_sym_spatial":
            continue
        io.write_attr(f"{tgrp_name}/{field.name}", getattr(can, field.name))
    io.stamp_dataset_attrs(tgrp_name, {
        "n_sym_spatial": np.int64(can.n_sym_spatial),
        "table_hash": table_hash,
    })
    io.stamp_dataset_attrs(w0_name, {
        QIRR_VERSION_ATTR: np.int64(QIRR_FORMAT_VERSION),
        "q_storage": q_storage,
        "qirr_n_q_full": np.int64(can.n_q_full),
        "qirr_n_rmu_logical": np.int64(can.n_mu),
        "qirr_table_hash": table_hash,
        "qirr_centroid_hash": verdict.centroid_hash,
        "qirr_closure_verdict": verdict.as_attr(),
        "qirr_closure_worst_residual": np.float64(verdict.worst_residual),
        "qirr_closure_tol": np.float64(verdict.tol),
        "qirr_data_ready": True,
        "qirr_generator_commit": qirr_generator_commit(),
        "qirr_written_utc": datetime.datetime.now(
            datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "qirr_writer": "symmetry_maps.qirr_store",
    })


def _validate_and_materialize_lr_channels_host(
    *, Ft, P, gvec, v, q_frac, n_z, sys_dim, head_kernel, n_rmu_logical, mesh,
) -> dict:
    """Validate and gather a small ``W0_lr`` payload to host so rank 0 can write without SlabIO."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as PS
    from common.collectives import gather_to_host

    expected = NamedSharding(mesh, PS(None, None, ("x", "y")))
    if (not isinstance(Ft, jax.Array) or Ft.ndim != 3
            or Ft.dtype != np.dtype(np.complex128)
            or not Ft.sharding.is_equivalent_to(expected, 3)):
        raise ValueError("LR form factors require complex128 all-rank centroid shards")
    n_log = int(n_rmu_logical)
    if not 0 < n_log <= int(Ft.shape[-1]):
        raise ValueError("LR physical centroid count exceeds its device carrier")
    arrays = dict(
        P=np.asarray(P, np.complex128),
        gvec=np.asarray(gvec, np.int32),
        v=np.asarray(v, np.float64),
        q_frac=np.asarray(q_frac, np.float64),
    )
    nq, nl = map(int, Ft.shape[:2])
    shapes = dict(P=(nq, nl, nl), gvec=(nq, nl, 3), v=(nq, nl), q_frac=(nq, 3))
    if any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("LR channel metadata disagrees with its form-factor rows")
    Ft_host = np.ascontiguousarray(np.asarray(gather_to_host(Ft), dtype=np.complex128)[..., :n_log])
    if not np.isfinite(Ft_host).all():
        raise RuntimeError(
            "GATE slab_io_write_finite: got: a non-finite value in 'W0_lr/Ft'; "
            "want: finite slab data"
        )
    return dict(
        Ft_host=Ft_host,
        arrays=arrays,
        n_z=int(n_z),
        sys_dim=int(sys_dim),
        head_kernel=str(head_kernel),
    )


def _write_lr_channels_on_open_h5(f, payload: dict) -> None:
    """Write ``W0_lr`` group, form factors, and metadata on an already-open serial HDF5 handle."""
    from file_io.tagged_arrays import LR_CHANNELS_GROUP

    if LR_CHANNELS_GROUP in f:
        del f[LR_CHANNELS_GROUP]
    grp = f.create_group(LR_CHANNELS_GROUP)
    grp.create_dataset("Ft", data=payload["Ft_host"])
    for key, value in payload["arrays"].items():
        grp.create_dataset(key, data=value)
    grp.attrs["n_z"] = int(payload["n_z"])
    grp.attrs["sys_dim"] = int(payload["sys_dim"])
    grp.attrs["head_kernel"] = str(payload["head_kernel"])
    grp.attrs["convention"] = (
        "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); W0 = J + Ft^H "
        "[diag(1/v) - P]^-1 Ft (gw.lr_channels)"
    )


def _stamp_w0_route_on_open_h5(f, config) -> None:
    """Stamp ``gw_compute_mode`` and ``gw_screening_diagrams`` onto an already-open HDF5 handle."""
    mode = getattr(config, "compute_mode", None)
    diagrams = getattr(getattr(config, "screening", None), "diagrams", None)
    if mode is not None:
        f.attrs["gw_compute_mode"] = str(getattr(mode, "value", mode))
        if diagrams is not None and bool(getattr(mode, "needs_screening", True)):
            f.attrs["gw_screening_diagrams"] = str(getattr(diagrams, "value", diagrams))


def stamp_w0_route(tensors_filename: str, config) -> None:
    """Stamp the GW route on the restart file: the ``gw_compute_mode`` file
    attribute, written on every route (including ``mpa``, which persists no
    W0) so the BSE can refuse a W(0) it cannot use
    (``file_io.restart_bundle.refuse_mpa_static_w``).  Rank 0, h5py metadata
    write, then a barrier, as the W0 stamps.

    Beside it, ``gw_screening_diagrams``: the series of the W this run's
    Sigma used.  It differs from ``W0_qmunu``'s own ``screening_diagrams``
    under ``w_bse``, whose stored W(0) is the RPA rung of the ladder, so a
    consumer of the file can say which W it reads and which W Sigma used
    (``file_io.restart_bundle.describe_w0_provenance``)."""
    from file_io.commit_state import agreed_path_exists, open_h5_settled
    from common.collectives import rank0_transaction
    if not restart_tensor_writes_enabled(config, tensors_filename):
        return
    mode = getattr(config, "compute_mode", None)
    if mode is None or not agreed_path_exists(tensors_filename):
        return

    def _write_route() -> None:
        with open_h5_settled(tensors_filename, "a") as f:
            _stamp_w0_route_on_open_h5(f, config)

    rank0_transaction(
        tensors_filename, stage="restart_w0_route_stamp", write=_write_route,
    )


def persist_ladder_w0(W_q, *, tensors_filename: str, head_resolver, config, meta,
                      mesh_xy, sym=None, centroid_indices=None, print_fn=print) -> bool:
    """Store the ladder W(0) of a ``w_bse`` run BESIDE its RPA rung.

    ``W_q`` is the static role Sigma consumed (``V + Wc^ladder(0)``, a wedge
    ``QirrOperator`` or a whole-zone array).  It is written as
    ``file_io.restart_bundle.LADDER_W0`` with the same layout, q storage and
    unfold tables as ``W0_qmunu`` (the same writer by name), and its q -> 0
    head scalar at omega = 0 as ``LADDER_WHEAD`` (the resolver's sample: the
    micro-reducible ladder head under ``head_correction = full``, the head-off
    sample otherwise), with ``S_cart`` when the sample has one.  Both are
    stamped ``screening_diagrams = w_bse``.  ``W0_qmunu``, ``whead`` and
    ``W0_lr`` are untouched: they stay the RPA rung the ladder reads back.

    A BSE reads this W only under ``bse_screening_diagrams = w_bse``
    (``restart_bundle.read_bse_payload``); the fine-grid interpolation refuses
    it (no ladder long-range channels are stored).  Returns ``True`` when the
    datasets were written; ``False`` under the same write policy that skips
    ``W0_qmunu`` (``write_restart_tensors = false``, or no file).
    """
    from file_io.commit_state import agreed_path_exists, open_h5_settled, set_commit_state
    from common import timing as _tmg
    from common.collectives import rank0_transaction
    from file_io.restart_bundle import LADDER_S_CART, LADDER_W0, LADDER_WHEAD
    from file_io.tagged_arrays import _stamp_qirr
    from .cohsex_sigma import interaction_operator
    from .restart_q_storage import (deposit_pre_unfold, resolve_restart_q_storage_for_run,
                                    take_pre_unfold)

    if not config.do_screened or not restart_tensor_writes_enabled(config, tensors_filename):
        return False
    if not agreed_path_exists(tensors_filename, mesh=mesh_xy):
        return False
    head = head_resolver.at(0.0 + 0.0j)       # resolved before any dataset is touched
    W_op = interaction_operator(W_q)
    resolution = resolve_restart_q_storage_for_run(
        config, sym=sym, centroid_indices=centroid_indices,
        lattice=None if centroid_indices is None else meta.mu_basis.lattice,
        print_fn=print_fn, context="ladder W0 restart tensor")
    capture = None
    if not W_op.is_whole_zone():
        # The wedge the ladder was assembled on, offered exactly as the RPA
        # static leg offers its own (gw.screening.compute_static_w).
        deposit_pre_unfold(
            LADDER_W0, W_op.values, n_rmu_logical=int(meta.n_rmu),
            q_irr_frac=W_op.q_irr_frac, irr_idx_q=W_op.irr_idx, sym_idx_q=W_op.sym_idx,
            sym_perm=W_op.sym_perm, L_table=W_op.L_table,
            n_sym_spatial=W_op.n_sym_spatial, mu_basis=getattr(meta, "mu_basis", None))
        capture = take_pre_unfold(LADDER_W0)
    capture_meta, capture_basis = _canonicalize_capture_meta(capture)
    qirr = resolution.with_capture(capture_meta)
    W_full = None
    unpack_basis = capture_basis
    if not qirr.store_wedge:
        W_full = W_op.unfold(mesh_xy)
        unpack_basis = getattr(meta, "mu_basis", None)
    import time as _time
    _t_plw = _time.perf_counter()
    with _tmg.section("persist_ladder_w0.write"):
        _stream_write_w0_slab(
            tensors_filename, W_full, n_rmu_logical=int(meta.n_rmu),
            mesh=mesh_xy, mu_basis=unpack_basis, qirr=qirr, name=LADDER_W0)
    if W_full is not None and W_full is not W_op.values:
        import jax
        if isinstance(W_full, jax.Array) and not W_full.is_deleted():
            W_full.delete()
    del W_full

    def _publish_ladder():
        with open_h5_settled(tensors_filename, "a") as f:
            set_commit_state(f, False)
            if qirr is not None and qirr.store_wedge:
                _stamp_qirr(f, qirr, int(meta.n_rmu), v_touched=False,
                            w0_placeholder=False, w0_data=True, w0_name=LADDER_W0)
            f[LADDER_W0].attrs["W0_ready"] = True
            f[LADDER_W0].attrs["screening_diagrams"] = "w_bse"
            for name in (LADDER_WHEAD, LADDER_S_CART):
                if name in f:
                    del f[name]
            ds = f.create_dataset(
                LADDER_WHEAD, data=np.asarray([head.wcoul0], dtype=np.complex128))
            ds.attrs["omega_grid"] = np.asarray([0.0], dtype=np.float64)
            ds.attrs["screening_diagrams"] = "w_bse"
            ds.attrs["head_correction"] = str(getattr(
                config.head.correction, "value", config.head.correction))
            ds.attrs["head_source"] = str(head.source)
            kind = getattr(head, "response_kind", None)
            if kind is not None:
                ds.attrs["response_kind"] = str(getattr(kind, "value", kind))
            if head.S_cart is not None:
                sd = f.create_dataset(LADDER_S_CART, data=np.asarray(
                    head.S_cart, dtype=np.complex128).reshape(3, 3))
                sd.attrs["convention"] = "cartesian_q2_coefficient"
                sd.attrs["omega_ry"] = 0.0
            set_commit_state(f, True)
    rank0_transaction(tensors_filename, stage="restart.ladder_W0_and_head", write=_publish_ladder)
    log.debug(f"  Ladder W(0) stored for the BSE: {LADDER_W0} + {LADDER_WHEAD} "
              f"(screening_diagrams = w_bse; whead[0] = {complex(head.wcoul0).real:.3f} a.u.), "
              f"beside the RPA rung W0_qmunu.")
    from common.production_report import emit_file_written
    emit_file_written(
        os.path.basename(tensors_filename),
        os.path.abspath(tensors_filename),
        verb="Updated",
        note=f"appended {LADDER_W0} + {LADDER_WHEAD} beside RPA W0_qmunu",
        elapsed_s=_time.perf_counter() - _t_plw,
        details=(("whead(0)", f"{complex(head.wcoul0).real:.3f} a.u. (screening_diagrams = w_bse)"),),
    )
    return True


def persist_w0_and_head(
    W_q,
    *,
    tensors_filename: str,
    head_resolver,
    iteration_head=None,
    config,
    meta,
    mesh_xy,
    sym=None,
    centroid_indices=None,
    static_head_only: bool = False,
    static_head_sample=None,
    photon_response=None,
    head_wings=None,
    w0_already_written: bool = False,
    direct_w0_elapsed_s: float = 0.0,
    stamp_route: bool = False,
    print_fn=print,
) -> bool:
    """Persist W0_qmunu + q=0 head scalars to the ISDF restart file.

    ``sym`` / ``centroid_indices`` are the run's symmetry tables and
    centroid set, and they are here for ONE reason: the q-storage decision.
    V's writer resolves it in ``gw_init``; this writer must reach the SAME
    answer, and the only honest way to reach it is to ask the same
    resolution point about the same centroid set.  Omitting them resolves
    ``full`` — today's bytes — which is the right answer for a caller that
    cannot say which centroid set its W was computed against.

    Downstream consumers (BSE, future Σ-builders) reload these and apply
    the rank-1 head update via ``head_correction.apply_q0_head_rank1``.
    The ``whead`` axis is length 1 for COHSEX (just static) and length 2
    for GN-PPM (static + iω_p).  ``vhead``/``whead_*`` cohsex.in overrides
    flow through automatically because ``HeadResolver`` consults the
    config's override fields first before falling back to s_tensor/epshead.

    No-op unless ``config.do_screened``, the deck asked for restart tensor
    writes (``write_restart_tensors``), and the restart file exists.  The
    file-exists arm is not redundant with the key: a ``restart = true`` run
    reuses tensors it did not write, and would otherwise re-stamp a W0 into
    a file the deck said to leave alone.

    ``static_head_only`` DECLARES that ``W_q`` is the ω = 0 W and nothing
    else, so the stored ω grid is ``{0}`` whatever the run's compute mode
    is.  It has two callers: the ``screening_diagrams = w_bse`` stage
    helper, whose first leg computes the RPA W(0) that the ladder kernel
    consumes and persists THAT — under every mode, MPA included — and the
    one-shot tangential route, whose W is a static Dyson solve at ω = 0
    (``gw.screening.restart_static_w``).  It is a NAMED OPT-IN rather
    than a relaxation of the dynamic-mode refusal below, because the two say
    different things.  The
    refusal says "this mode's W was not sampled at {0, probe}, so do not
    stamp that grid onto the file"; this flag says "the array in my hand
    was sampled at {0} and I am telling you so".  A caller that cannot
    make that statement still gets the refusal.

    ``W_q`` may be a zero-argument callable; it is called only after the
    write-policy and output-file preflight, so a producer whose static W is
    an evaluation rather than a held array (the tangential model) runs it
    only when the file is written.  A callable may return ``(W0, head)``
    (the one-shot tangential static solve): that head sample is the stored
    ω = 0 head, with the wings still from ``head_wings``.

    W0 is stored on the q parents whenever the run's q axis reduces
    (``restart_q_storage`` resolves ``ibz``): the file holds the producer's
    pre-unfold capture and its unfold tables, and nothing here forms a
    full-q W0.  BSE unfolds on load.  A file whose q axis does not reduce
    stores the whole zone, which is then the parent set.

    ``photon_response`` selects the produced screened charge block and its
    q-parent capture when the packed operator owns the whole static Sigma.
    Dynamic modes retain their existing charge body and probe-head receipt.
    This happens only after the write policy and output-file preflight.

    ``static_head_sample`` supplies an already resolved static receipt. The
    packed-photon producer uses it with ``static_head_only`` because its
    screened Gamma completion is embedded in CC: the additional screened
    scalar is zero, while the bare scalar still completes the bare GW body.

    ``head_wings`` (``qsgw_head.static_head_wings_host``) adds the ω = 0
    direct head tensor and the two ISDF wings (3 × N_μ each,
    ``file_io.write_head_wings_to_h5``), the q → 0 data a consumer needs to
    rebuild the long-wavelength block of ε⁻¹ from the stored body alone.
    Written only beside the head it produced: a run whose persisted head is
    not the one-shot direct response's fold (an iteration head, a supplied
    static receipt) passes ``None``.

    ``iteration_head`` is the QSGW map's resolved head sample set.  When it is
    present it is the sole source of the persisted head scalars; the DFT-basis
    ``head_resolver`` remains the bit-identical one-shot/default route.  A
    self-consistent run whose head is updated (or whose full local-field head
    is folded through iteration W) may not fall back to that default, and an
    iteration sample without ``S_cart`` may not be written: doing either
    would let the BSE rebuild a DFT tensor from ``dipole.h5`` beside a QSGW
    head scalar.
    """
    from file_io.commit_state import agreed_path_exists

    if not config.do_screened:
        return False
    if not restart_tensor_writes_enabled(config, tensors_filename):
        return False
    if not agreed_path_exists(tensors_filename, mesh=mesh_xy):
        return False
    import time as _time
    _t_persist_w0 = _time.perf_counter()
    produced_head = None
    _owns_w_eval = callable(W_q)
    if _owns_w_eval:
        _w_fn = W_q
        W_q = _w_fn()
        _fn_direct = getattr(_w_fn, "_direct_w0_state", None)
        if isinstance(_fn_direct, dict) and _fn_direct.get("written"):
            w0_already_written = True
        if isinstance(W_q, tuple):
            # (W0, its ω = 0 head) from one static solve: the head is stored.
            W_q, produced_head = W_q
    _owned_w_vals = (getattr(W_q, "values", W_q) if (_owns_w_eval and W_q is not None) else None)
    try:
        return _persist_w0_and_head_body(
            W_q,
            produced_head=produced_head,
            t_persist_w0=_t_persist_w0,
            tensors_filename=tensors_filename,
            head_resolver=head_resolver,
            iteration_head=iteration_head,
            config=config,
            meta=meta,
            mesh_xy=mesh_xy,
            sym=sym,
            centroid_indices=centroid_indices,
            static_head_only=static_head_only,
            static_head_sample=static_head_sample,
            photon_response=photon_response,
            head_wings=head_wings,
            w0_already_written=w0_already_written,
            direct_w0_elapsed_s=direct_w0_elapsed_s,
            stamp_route=stamp_route,
            print_fn=print_fn,
        )
    finally:
        if _owned_w_vals is not None:
            from common import collectives as _coll
            if _coll.is_host_spill(_owned_w_vals):
                _coll.release_host_spill(_owned_w_vals)


def _persist_w0_and_head_body(
    W_q,
    *,
    produced_head,
    t_persist_w0: float,
    tensors_filename: str,
    head_resolver,
    iteration_head=None,
    config,
    meta,
    mesh_xy,
    sym=None,
    centroid_indices=None,
    static_head_only: bool = False,
    static_head_sample=None,
    photon_response=None,
    head_wings=None,
    w0_already_written: bool = False,
    direct_w0_elapsed_s: float = 0.0,
    stamp_route: bool = False,
    print_fn=print,
) -> bool:
    import time as _time
    _t_persist_w0 = t_persist_w0
    _w0_q_count = None
    if W_q is not None:
        _w_val = getattr(W_q, "values", W_q)
        _w_sh = tuple(int(d) for d in (
            _w_val.shape if hasattr(_w_val, "shape") else np.shape(_w_val)
        ))
        if len(_w_sh) >= 3:
            _w0_q_count = _w_sh[0]
    # ``full_zone``: a zero-argument restore of the whole q zone, called only
    # when the file stores the full zone (no wedge).  The packed photon's
    # charge block is held on its q parents; the writer never restores it on
    # the wedge arm.
    full_zone = None
    from .gw_config import packed_photon_replaces_charge_sigma
    if (photon_response is not None
            and packed_photon_replaces_charge_sigma(config)):
        from .w_isdf import photon_charge_for_restart
        full_zone, static_head_sample = photon_charge_for_restart(photon_response, meta)
        W_q = None
        static_head_only = True
    from .gw_config import uses_full_bispinor_tangential
    if uses_full_bispinor_tangential(config) and iteration_head is None:
        # The four-current bank injects its direct Γ head (W_h - V_h at
        # each sample, response_bank's add_direct_gamma_field) into the q = 0
        # body, so the CC sector's Wc(0) in this W0 already carries it.  The
        # BSE loader adds whead once, so the stored whead is the bare head
        # v_h (geometry only; no DFT screened head enters).
        bare = head_resolver.at(0.0 + 0.0j)
        from dataclasses import replace
        static_head_sample = replace(
            bare, wcoul0=bare.vc0, S_cart=None, source="sector_body_bare_head")
        static_head_only = True
    is_sc = (
        getattr(config, "qp_solver", None) is not None
        and getattr(config.qp_solver, "value", config.qp_solver)
        == "self_consistent"
    )
    _head_correction = getattr(
        getattr(getattr(config, "head", None), "correction", None),
        "value", getattr(getattr(config, "head", None), "correction", None))
    _sc_head_update = str(getattr(getattr(config, "sc", None),
                                  "head_update", "off"))
    requires_iteration_head = (
        is_sc and _head_correction != "off"
        and (_head_correction == "full" or _sc_head_update != "off"))
    if requires_iteration_head and iteration_head is None and static_head_sample is None:
        raise ValueError(
            "GATE persist_sc_requires_iteration_head: iteration_head got: "
            f"None for head_correction={_head_correction!r}, "
            f"sc_head_update={_sc_head_update!r}; want: accepted QSGW map "
            "iteration_head samples; why: persisting self-consistent W with "
            "the DFT seed head would mix iteration provenances.")
    if static_head_sample is not None:
        if not static_head_only or abs(complex(static_head_sample.omega)) > 0.0:
            raise ValueError(
                "A supplied static head receipt requires static_head_only "
                "and omega=0; refusing before restart mutation.")
        if iteration_head is not None:
            raise ValueError("Supply either a static or an iteration head receipt, not both.")
    head_static = static_head_sample if produced_head is None else produced_head
    if iteration_head is not None:
        head_static = iteration_head.at(0.0 + 0.0j)
        if head_static.S_cart is None:
            raise ValueError(
                "GATE persist_iteration_head_requires_s_cart: "
                f"iteration_head.S_cart got: None (source="
                f"{head_static.source!r}); want: the accepted QSGW static "
                "response tensor; why: a restart must not pair iteration W "
                "with a DFT S tensor rebuilt from dipole.h5.")
    head_source = iteration_head if iteration_head is not None else head_resolver
    # Resolve the complete scalar sample set BEFORE writing W.  A missing
    # probe or unsupported dynamic grid must not leave a new W body paired
    # with stale head datasets in an otherwise valid restart file.
    from common import timing as _tmg
    if head_static is None:
        with _tmg.section("persist_w0.head_static"):
            head_static = head_source.at(0.0 + 0.0j)
    ppm_model = config.compute_mode.ppm_model
    if static_head_only:
        whead_arr = np.array([head_static.wcoul0], dtype=np.complex128)
        omega_grid = np.array([0.0], dtype=np.float64)
    elif ppm_model is not None:
        if ppm_model == "hl":
            omega_imp = complex(float(config.ppm.omega_p), 0.0)
            _omega_grid_entry = float(omega_imp.real)
        else:
            omega_imp = 1j * float(config.ppm.omega_p)
            _omega_grid_entry = float(omega_imp.imag)
        with _tmg.section("persist_w0.head_imag"):
            head_imag = head_source.at(omega_imp)
        whead_arr = np.array(
            [head_static.wcoul0, head_imag.wcoul0], dtype=np.complex128)
        omega_grid = np.array([0.0, _omega_grid_entry], dtype=np.float64)
    elif config.compute_mode.is_dynamic:
        raise NotImplementedError(
            f"persist_w0_and_head: compute_mode = "
            f"{config.compute_mode.value} builds Σ_c(ω) without a two-point "
            f"plasmon-pole probe, so the {{0, probe}} head grid this writer "
            f"stores is not its sample set.  Give the mode its own head "
            f"persistence when its Σ stage lands.")
    else:
        whead_arr = np.array([head_static.wcoul0], dtype=np.complex128)
        omega_grid = np.array([0.0], dtype=np.float64)

    from .restart_q_storage import (resolve_restart_q_storage_for_run,
                                    take_pre_unfold)
    with _tmg.section("persist_w0.resolve"):
        _qirr = resolve_restart_q_storage_for_run(
        config, sym=sym, centroid_indices=centroid_indices,
        # The lattice is read ONLY with ``centroid_indices`` (the resolver
        # short-circuits to ``full`` otherwise), and this function is
        # reachable with a minimal meta that carries no centroid basis.
            lattice=None if centroid_indices is None else meta.mu_basis.lattice,
            print_fn=print_fn, context="W0 restart tensor")
    # Prepare host metadata BEFORE opening HDF5 so W0 slabs, W0_lr channels,
    # and all rank-0 head/qirr/wings metadata coalesce into ONE SlabIO handle
    # and ONE rank-0 HDF5 commit (eliminating redundant 344 GB Lustre reopens).
    wings_payload = None
    if head_wings is not None and iteration_head is None and static_head_sample is None:
        n_mu_log = int(meta.n_rmu)
        L, R = head_wings["L"], head_wings["R"]
        mu_basis = getattr(meta, "mu_basis", None)
        if mu_basis is not None:
            # Files keep the canonical centroid order (as W0 above).
            L, R = mu_basis.unpack_host(L, axis=1), mu_basis.unpack_host(R, axis=0)
        S_direct_arr = np.asarray(head_wings["S_direct"], dtype=np.complex128).reshape(3, 3)
        L_arr = np.asarray(L, dtype=np.complex128)[:, :n_mu_log]
        R_arr = np.asarray(R, dtype=np.complex128)[:n_mu_log, :]
        if L_arr.shape != (3, n_mu_log) or R_arr.shape != (n_mu_log, 3):
            raise ValueError(
                f"GATE restart_head_wings_shape: got L {L_arr.shape}, R {R_arr.shape}; want "
                f"(3, {n_mu_log}) and ({n_mu_log}, 3); why: the wings "
                f"index the restart's logical centroids; fix: pass the ω = 0 wings")
        wings_payload = (S_direct_arr, L_arr, R_arr)

    vhead_val = np.complex128(head_static.vc0)
    whead_host = np.asarray(whead_arr, dtype=np.complex128).reshape(-1)
    omega_host = np.asarray(omega_grid, dtype=np.float64).reshape(-1)
    s_cart_host = (None if head_static.S_cart is None
                   else np.asarray(head_static.S_cart, dtype=np.complex128).reshape(3, 3))
    head_corr_attr = getattr(
        getattr(getattr(config, "head", None), "correction", None),
        "value",
        getattr(getattr(config, "head", None), "correction", None))
    resp_kind_attr = getattr(
        getattr(head_static, "response_kind", None), "value",
        getattr(head_static, "response_kind", None))
    head_src_attr = head_static.source
    diagrams_obj = getattr(getattr(config, "screening", None), "diagrams", None)
    diagrams_label = (
        None if diagrams_obj is None else str(getattr(diagrams_obj, "value", diagrams_obj))
    )

    from common import collectives as _coll
    from .cohsex_sigma import interaction_operator
    from .restart_q_storage import take_lr_channels

    W_op = None if W_q is None else interaction_operator(W_q)
    W_orig_values = None if W_op is None else W_op.values
    capture = take_pre_unfold("W0_qmunu")
    if capture is not None and W_op is not None and not W_op.is_whole_zone():
        # The captured block IS the wedge W's buffer.  A role spilled to
        # host while a later role screened was deleted and restored into a
        # new buffer, so the capture takes the live one (the same bits).
        import dataclasses as _dc
        capture = _dc.replace(capture, X_ibz=W_op.values)
    capture_meta, capture_basis = _canonicalize_capture_meta(capture)
    qirr = _qirr.with_capture(capture_meta)
    W_full = None
    unpack_basis = capture_basis
    if not w0_already_written:
        if not qirr.store_wedge:
            if W_op is None:
                W_full = full_zone()
            elif _coll.is_host_spill(W_op.values):
                if W_op.is_whole_zone():
                    W_full = W_op.values
                else:
                    # Stream 1-q unfold directly inside _stream_write_w0_slab
                    # (<= 2*M GPU peak instead of monolithic Q_ibz*M + Q_full*M OOM).
                    W_full = W_op
            else:
                W_full = W_op.unfold(mesh_xy)
            unpack_basis = getattr(meta, "mu_basis", None)
        del W_q, W_op
    else:
        del W_q, W_op, W_orig_values
    _lr = take_lr_channels()
    stamp_members = ("W0_qmunu", "whead") + (("W0_lr",) if _lr is not None else ())
    # Wave 28C: when W0_qmunu was already direct-streamed (w0_already_written=True)
    # and W0_lr/Ft is small (<= 256 MiB total; ~30-100 MB on 80 Ry 2D MoS2), write
    # W0_lr inside the single rank-0 metadata transaction instead of opening a second
    # collective 16-rank SlabIO(mode="a") handle on the multi-TB restart file.
    _LR_RANK0_INLINE_CAP = 256 * 1024 * 1024
    _lr_inline_rank0 = bool(
        w0_already_written
        and _lr is not None
        and int(getattr(_lr.get("Ft"), "nbytes", _LR_RANK0_INLINE_CAP + 1)) <= _LR_RANK0_INLINE_CAP
    )
    need_slab_io = (not w0_already_written) or (_lr is not None and not _lr_inline_rank0)

    if need_slab_io:
        if _lr is not None:
            # P0-10: match the _lr_inline_rank0=True overwrite contract — if an existing
            # restart file holds W0_lr/Ft with a mismatched shape/dtype, drop W0_lr
            # cleanly before SlabIO(mode="a") opens so create_dataset("W0_lr/Ft") never crashes.
            from file_io.commit_state import open_h5_settled, rank0_read_payload, set_commit_state
            from file_io.tagged_arrays import LR_CHANNELS_GROUP

            _ft_in = _lr.get("Ft")
            _want_lr_shape = (
                tuple(int(s) for s in _ft_in.shape[:-1]) + (int(_lr["n_rmu_logical"]),)
                if (_ft_in is not None and hasattr(_ft_in, "shape") and len(_ft_in.shape) == 3)
                else None
            )
            _want_lr_dtype = np.dtype(_ft_in.dtype) if _ft_in is not None else None

            def _check_lr_mismatch() -> bool:
                with open_h5_settled(tensors_filename, "r") as f:
                    if LR_CHANNELS_GROUP not in f:
                        return False
                    ft_path = f"{LR_CHANNELS_GROUP}/Ft"
                    if ft_path not in f:
                        return True
                    ds = f[ft_path]
                    if _want_lr_shape is not None and tuple(int(s) for s in ds.shape) != _want_lr_shape:
                        return True
                    if _want_lr_dtype is not None and np.dtype(ds.dtype) != _want_lr_dtype:
                        return True
                    return False

            if rank0_read_payload(
                tensors_filename,
                stage="persist_w0.check_lr_shape",
                read=_check_lr_mismatch,
                mesh=mesh_xy,
            ):
                from common.collectives import rank0_transaction

                def _drop_mismatched_lr() -> None:
                    with open_h5_settled(tensors_filename, "a") as f:
                        set_commit_state(f, False)
                        if LR_CHANNELS_GROUP in f:
                            del f[LR_CHANNELS_GROUP]
                        set_commit_state(f, True)

                rank0_transaction(
                    tensors_filename,
                    stage="persist_w0.reset_lr",
                    write=_drop_mismatched_lr,
                )
        from file_io.slab_io import SlabIO
        io = SlabIO(tensors_filename, mode="a", mesh=mesh_xy)
        _io_closed = False
        try:
            with _tmg.section("persist_w0.write_w0"):
                if not w0_already_written:
                    _stream_write_w0_slab(
                        tensors_filename, W_full,
                        n_rmu_logical=int(meta.n_rmu),
                        mesh=mesh_xy, mu_basis=unpack_basis, qirr=qirr,
                        name="W0_qmunu", slab_io=io)
                    if (not qirr.store_wedge and W_full is not None
                            and W_full is not W_orig_values):
                        import jax
                        if isinstance(W_full, jax.Array) and not W_full.is_deleted():
                            W_full.delete()
                    del W_full, W_orig_values
                if _lr is not None:
                    _write_lr_channels_on_slab_io(io, **_lr)
            with _tmg.section("persist_w0.write_head"):
                if qirr is not None and qirr.store_wedge:
                    _queue_qirr_on_slab_io(io, qirr, int(meta.n_rmu), w0_name="W0_qmunu")
                io.stamp_dataset_attrs("W0_qmunu", {"W0_ready": True})
                io.write_attr("vhead", vhead_val)
                io.write_attr("whead", whead_host)
                whead_attrs = {"omega_grid": omega_host}
                if head_corr_attr is not None:
                    whead_attrs["head_correction"] = str(head_corr_attr)
                if resp_kind_attr is not None:
                    whead_attrs["response_kind"] = str(resp_kind_attr)
                if head_src_attr is not None:
                    whead_attrs["head_source"] = str(head_src_attr)
                io.stamp_dataset_attrs("whead", whead_attrs)
                if s_cart_host is not None:
                    io.write_attr("S_cart_head", s_cart_host)
                    io.stamp_dataset_attrs("S_cart_head", {
                        "convention": "cartesian_q2_coefficient",
                        "omega_ry": 0.0,
                    })
                if diagrams_label is not None:
                    for _m in stamp_members:
                        io.stamp_dataset_attrs(_m, {"screening_diagrams": diagrams_label})
                if wings_payload is not None:
                    S_direct_arr, L_arr, R_arr = wings_payload
                    for wname, wdata in (("S_cart_head_direct", S_direct_arr),
                                         ("head_wing_L", L_arr), ("head_wing_R", R_arr)):
                        io.write_attr(wname, wdata)
                    io.stamp_dataset_attrs("S_cart_head_direct", {
                        "omega_ry": 0.0,
                        "convention": "cartesian_q2_coefficient_direct",
                    })
                    io.stamp_dataset_attrs("head_wing_L", {
                        "omega_ry": 0.0,
                        "convention": (
                            "chi0(0,G) = -sum_mu (q.L)_mu conj(zeta_mu(G)); q Cartesian 1/bohr; "
                            "V = Z^H diag(v/Omega) Z in Ry; S_cart_head = S_direct + L W(Gamma) R / Omega"
                        ),
                    })
                    io.stamp_dataset_attrs("head_wing_R", {
                        "omega_ry": 0.0,
                        "convention": "chi0(G,0) = -sum_mu zeta_mu(G) (R q)_mu",
                    })
                # Single collective close + single rank-0 metadata commit for W0, W0_lr, and head!
                _io_closed = True
                io.close()
        except BaseException as _exc:
            if not _io_closed:
                io.__exit__(type(_exc), _exc, _exc.__traceback__)
            raise
        if stamp_route:
            stamp_w0_route(tensors_filename, config)
    else:
        with _tmg.section("persist_w0.write_head"):
            from common.collectives import rank0_transaction
            from file_io.commit_state import open_h5_settled, set_commit_state
            from file_io.tagged_arrays import _stamp_qirr

            _lr_host_payload = (
                _validate_and_materialize_lr_channels_host(**_lr)
                if _lr_inline_rank0 else None
            )

            def _publish_w0_and_head():
                with open_h5_settled(tensors_filename, "a") as f:
                    set_commit_state(f, False)
                    if _lr_host_payload is not None:
                        _write_lr_channels_on_open_h5(f, _lr_host_payload)
                    if qirr is not None and qirr.store_wedge:
                        _stamp_qirr(f, qirr, int(meta.n_rmu), v_touched=False,
                                    w0_placeholder=False, w0_data=True, w0_name="W0_qmunu")
                    f["W0_qmunu"].attrs["W0_ready"] = True
                    if "vhead" in f:
                        del f["vhead"]
                    f.create_dataset("vhead", data=vhead_val)
                    if "whead" in f:
                        del f["whead"]
                    ds = f.create_dataset("whead", data=whead_host)
                    ds.attrs["omega_grid"] = omega_host
                    if head_corr_attr is not None:
                        ds.attrs["head_correction"] = str(head_corr_attr)
                    if resp_kind_attr is not None:
                        ds.attrs["response_kind"] = str(resp_kind_attr)
                    if head_src_attr is not None:
                        ds.attrs["head_source"] = str(head_src_attr)
                    if s_cart_host is not None:
                        if "S_cart_head" in f:
                            del f["S_cart_head"]
                        sd = f.create_dataset("S_cart_head", data=s_cart_host)
                        sd.attrs["convention"] = "cartesian_q2_coefficient"
                        sd.attrs["omega_ry"] = 0.0
                    _stamp_screening_diagrams_on_open_h5(f, config, members=stamp_members)
                    if wings_payload is not None:
                        S_direct_arr, L_arr, R_arr = wings_payload
                        for wname, wdata in (("S_cart_head_direct", S_direct_arr),
                                             ("head_wing_L", L_arr), ("head_wing_R", R_arr)):
                            if wname in f:
                                del f[wname]
                            wds = f.create_dataset(wname, data=wdata)
                            wds.attrs["omega_ry"] = 0.0
                        f["S_cart_head_direct"].attrs["convention"] = "cartesian_q2_coefficient_direct"
                        f["head_wing_L"].attrs["convention"] = (
                            "chi0(0,G) = -sum_mu (q.L)_mu conj(zeta_mu(G)); q Cartesian 1/bohr; "
                            "V = Z^H diag(v/Omega) Z in Ry; S_cart_head = S_direct + L W(Gamma) R / Omega")
                        f["head_wing_R"].attrs["convention"] = "chi0(G,0) = -sum_mu zeta_mu(G) (R q)_mu"
                    if stamp_route:
                        _stamp_w0_route_on_open_h5(f, config)
                    set_commit_state(f, True)

            rank0_transaction(tensors_filename, stage="restart.W0_and_head",
                              write=_publish_w0_and_head)
    if wings_payload is not None:
        log.debug(f"  Persisted q=0 head wings: head_wing_L/R (3 x {int(meta.n_rmu)}), "
                  f"S_cart_head_direct (docs/theory/bgw_epsmat_export.md E9)")
    log.debug(
        f"  Persisted W0_qmunu + q=0 head scalars: "
        f"vhead={head_static.vc0.real:.3f} a.u.,  "
        f"whead[ω=0]={whead_arr[0].real:.3f} a.u."
        + (f",  whead[iωp]={whead_arr[1].real:.3f} a.u." if len(whead_arr) > 1 else "")
    )
    from common.production_report import emit_file_written
    _w0_dims_parts = []
    if _w0_q_count is not None:
        _w0_dims_parts.append(
            f"W0_qmunu ({_w0_q_count} x {int(meta.n_rmu)} x {int(meta.n_rmu)})"
        )
    if _lr is not None:
        _lr_ft = _lr.get("Ft")
        if _lr_ft is not None and hasattr(_lr_ft, "shape") and len(_lr_ft.shape) == 3:
            _w0_dims_parts.append(
                f"W0_lr ({int(_lr_ft.shape[0])} x {int(_lr_ft.shape[1])} x {int(meta.n_rmu)})"
            )
    _w0_dims = ", ".join(_w0_dims_parts) if _w0_dims_parts else None
    emit_file_written(
        os.path.basename(tensors_filename),
        os.path.abspath(tensors_filename),
        verb="Updated",
        note="appended W0_qmunu, W0_lr" if _lr is not None else "appended W0_qmunu",
        elapsed_s=(_time.perf_counter() - _t_persist_w0) + max(0.0, float(direct_w0_elapsed_s)),
        dims=_w0_dims,
    )
    return True


# ---------------------------------------------------------------------------
# One-shot QP-WFN dump (SC writes its own via dump_qp_wfn_artifacts)
# ---------------------------------------------------------------------------

def write_qp_wfn_oneshot(
    U_full: np.ndarray,
    E_full: np.ndarray,
    *,
    wfn,
    band_slices,
    input_dir: str,
    qp_solver,
    mesh,
    sym=None,
    sigma_kset=None,
    print_fn=print,
):
    """One-shot ``WFN_qp.h5`` dump (drop-in BSE / restart input).  COLLECTIVE.

    Maps full-BZ (or star-wedge) ``(U_full, E_full)`` onto the source WFN's
    file wedge via ``symmetry_maps.reduce_full_bz_to_file_wedge(wfn.symmetry(), ...)``
    with explicit k-coordinate verification, so both symmetry-reduced IBZ WFNs
    and permuted nosym WFNs are written accurately.
    """
    import time as _time
    from ffi import _services as _svc
    _svc.ensure_on_path()
    import symmetry_maps as _sm
    from file_io.qp_wfn import write_qp_wfn_h5
    from .gw_config import qp_solver_semantics

    _t_wfn_qp = _time.perf_counter()
    file_sym = wfn.symmetry()
    full_sym = sym if sym is not None else file_sym

    u_in = U_full
    e_in = np.asarray(E_full, dtype=np.float64)
    if sigma_kset == SIGMA_KSET_STAR_WEDGE:
        u_in = _sm.unfold_star_wedge_to_full_bz(full_sym, u_in)
        e_in = np.asarray(_sm.unfold_star_wedge_to_full_bz(full_sym, e_in), dtype=np.float64)

    nk_in = int(u_in.shape[0])
    nk_full_file = int(file_sym.unfolded_kpts.shape[0])
    nk_wfn = int(wfn.nkpts)
    if nk_in == nk_full_file:
        if sym is not None:
            sym_kpts = np.asarray(full_sym.unfolded_kpts, dtype=np.float64)
            file_kpts = np.asarray(file_sym.unfolded_kpts, dtype=np.float64)
            if sym_kpts.shape != file_kpts.shape:
                raise ValueError(
                    f"GATE qp_wfn_oneshot_kset: run symmetry unfolded_kpts shape "
                    f"{sym_kpts.shape} disagrees with WFN symmetry {file_kpts.shape}."
                )
            dk = sym_kpts - file_kpts
            dk -= np.rint(dk)
            worst_k = float(np.max(np.abs(dk))) if dk.size else 0.0
            if worst_k > 1.0e-6:
                raise ValueError(
                    f"GATE qp_wfn_oneshot_kset: run symmetry full-BZ k-list disagrees "
                    f"with WFN symmetry full-BZ k-list (max|Delta k| = {worst_k:.3e})."
                )
        kirr = np.asarray(file_sym.kirr_fullids, dtype=np.int64)
        dk_wfn = (
            np.asarray(file_sym.unfolded_kpts, dtype=np.float64)[kirr]
            - np.asarray(wfn.kpoints, dtype=np.float64)
        )
        dk_wfn -= np.rint(dk_wfn)
        worst_wfn = float(np.max(np.abs(dk_wfn))) if dk_wfn.size else 0.0
        if worst_wfn > 1.0e-6:
            raise ValueError(
                f"GATE qp_wfn_oneshot_kset: WFN symmetry kirr_fullids does not "
                f"reproduce wfn.kpoints (max|Delta k| = {worst_wfn:.3e})."
            )
        u_wedge = _sm.reduce_full_bz_to_file_wedge(file_sym, u_in)
        e_wedge = np.asarray(
            _sm.reduce_full_bz_to_file_wedge(file_sym, e_in), dtype=np.float64,
        )
    else:
        raise ValueError(
            f"GATE qp_wfn_oneshot_kset: one-shot QP eigensystem has {nk_in} k-points "
            f"(sigma_kset={sigma_kset!r}), expected full-BZ count {nk_full_file} "
            f"for WFN file wedge ({nk_wfn} k-points)."
        )

    semantics = qp_solver_semantics(qp_solver)
    _qp_wfn_path = os.path.join(input_dir, "WFN_qp.h5")
    write_qp_wfn_h5(
        _qp_wfn_path, wfn=wfn,
        U_kmn=u_wedge,
        enk_active_qp_ry=e_wedge,
        band_start=band_slices.b0, band_stop=band_slices.b3,
        mesh=mesh,
        qp_solver=getattr(qp_solver, "value", qp_solver),
        qp_energy_definition=semantics.energy_definition,
        sigma_eval_provenance=semantics.sigma_evaluation_provenance,
    )
    from common.production_report import emit_file_written
    emit_file_written(
        "WFN_qp.h5",
        os.path.abspath(_qp_wfn_path),
        elapsed_s=_time.perf_counter() - _t_wfn_qp,
        dims=f"{nk_wfn} IBZ k, bands [{int(band_slices.b0) + 1}:{int(band_slices.b3)}]",
    )
    log.debug(f"  QP WFN (one-shot): {_qp_wfn_path}")


# ---------------------------------------------------------------------------
# Σ-decomposition frequency-debug table
# ---------------------------------------------------------------------------

def _kin_ion_diag_ry(results: "GWResults") -> np.ndarray:
    """Return ``(nk, nb)`` diagonal of ``kin_ion_ry`` without gathering a sharded full matrix."""
    if getattr(results, "kin_ion_diag_ry", None) is not None:
        return np.asarray(results.kin_ion_diag_ry)
    return np.diagonal(np.asarray(results.kin_ion_ry), axis1=1, axis2=2)


def write_freq_debug(
    results: "GWResults",
    *,
    config,
    static_head_terms,
    omega_dft_rel_ev,
    head_at_dft_ry=None,
    head_sigma_diag_w_kn_ry=None,
    omega_grid_ry=None,
    sym,
    file_sym=None,
    e_eval_ev=None,
    print_fn=print,
):
    """Optional Σ-decomposition debug table (rank-0 caller, all in eV).

    Single seam at the H-build output: dumps the diagonal pieces that
    feed the BGW-format ``eqp0`` (Σ_tot at E_DFT) and ``eqp1`` (the same
    Σ_tot − E_DFT extrapolated by the on-shell Z, the exact slope of
    dRe[Σ_c]/dω at the evaluation energies).  By construction
    ``eqp0 ≟ kin_ion + V_H + x_bare + sig_c(Edft).Re`` exactly, and
    ``eqp1 ≟ E_ref + Z·Δ(E_ref)`` with Z=1 in static modes
    (degenerate eqp1==eqp0) and E_ref = ``e_eval_ev`` — the energies Σ
    was evaluated at, E_DFT unless a self-consistent run says otherwise
    (``eqp_bgw.compute_eqp_diag``).  Head corrections are also exposed as
    their own columns: ``x_head`` (always when the head is computed)
    and either ``sig_c_head(Edft)`` (PPM, ``head_at_dft_ry``: the dynamic
    head on the on-shell ``dft0`` table) or ``sex_head/coh_head`` (static,
    screened mode).  On the omega grid (``sigma_omega_grid_debug``) the
    Σ_c columns are reads of the C(omega) curve, Z its central difference
    and the head ``head_sigma_diag_w_kn_ry`` interpolated on ``omega_grid_ry``.

    No-op unless ``config.debug.sigma_freq_debug_output`` is set.
    Physical head completion does not enable diagnostic output.
    """
    _has_photon_head = results.photon_head_sigma_basis is not None
    if not config.debug.sigma_freq_debug_output:
        return
    grid = results.sigma_c_omega_diag_ev is not None
    if results.use_ppm and not grid and results.sigma_c_on_shell_diag is None:
        # The table's Sigma columns are reads of the on-shell operand, which
        # an SC run drops (its slots carry the QP basis's band labels).
        log.debug("  sigma_freq_debug.dat: omitted: an SC run's on-shell Sigma_c has "
                 "no DFT-basis Sigma_c(E_DFT)")
        return
    from file_io import write_sigma_freq_debug_table
    from .eqp_bgw import (
        ON_SHELL_AT_DFT, ON_SHELL_AT_EVAL, compute_eqp_diag,
        compute_z_factor_from_omega_grid, on_shell_z_factor)

    use_ppm_c = results.use_ppm and (
        not grid or results.sigma_c_diag_at_dft_ry is not None)
    _e_dft_ev_full = np.asarray(results.E_dft_ry, dtype=np.float64) * RYD_TO_EV
    _kin_diag_ev = np.real(_kin_ion_diag_ry(results)) * RYD_TO_EV
    _v_h_diag_ev = np.real(
        _result_matrix_diag(results, "sig_h_scalar")) * RYD_TO_EV
    _h_transverse_diag_ev = (
        None if results.h_transverse is None else np.real(
            _result_matrix_diag(results, "h_transverse")) * RYD_TO_EV)
    _h_direct_diag_ev = (
        np.real(_result_matrix_diag(results, "sig_h")) * RYD_TO_EV
        if _h_transverse_diag_ev is None
        else _v_h_diag_ev + _h_transverse_diag_ev)
    _sig_x_diag_ev = np.real(
        _result_matrix_diag(results, "sig_x")) * RYD_TO_EV
    _nk, _nb = _e_dft_ev_full.shape
    # Static-COHSEX q→0 head: band-diagonal ``(nb,)`` shifts applied
    # in-place to Σ_x / Σ_SX / Σ_COH inside ``cohsex_sigma``.  The
    # bare-X piece (``sigma_x_diag``) is added in PPM mode too (since
    # Σ_x is static there as well), so ``x_head`` is emitted whenever
    # the head was computed.  ``sex_head`` / ``coh_head`` are
    # screened-channel pieces that only apply when ``do_screened``.
    def _broadcast_head_diag_to_kij(diag_n_ry: np.ndarray) -> np.ndarray:
        return np.broadcast_to(
            np.real(np.asarray(diag_n_ry)) * RYD_TO_EV, (_nk, _nb)
        ).astype(np.float64)

    _cols = [
        ("E_dft", _e_dft_ev_full),
        ("Edft-Ef", _e_dft_ev_full - float(results.efermi_ev or 0.0)),
        ("kin_ion", _kin_diag_ev),
        ("V_H", _v_h_diag_ev),
    ]
    if _h_transverse_diag_ev is not None:
        _cols.append(("H_T", _h_transverse_diag_ev))
    _cols.extend([
        ("Hdir", _h_direct_diag_ev),
        ("x_bare", _sig_x_diag_ev),
    ])

    # Packed coupled-photon q=0 decomposition.  The carrier was contracted in
    # ``gw.photon_sigma`` through the same band-Sigma kernel as the completed
    # packed V/W.  Axes are term=(X,SX,COH), sector=(CC,CT+TC,TT).  Historical
    # and non-full modes normalize to exact zeros so this debug table has one
    # stable schema.  In static COHSEX the incumbent final Sigma is SX+COH;
    # bare X is a quality diagnostic and adding it here would double count
    # exchange (the same rule used by the eqp columns below).
    _photon_head = results.photon_head_sigma_diag_tskn_ry
    _photon_head_metadata = None
    if _has_photon_head:
        if results.photon_head_sigma_basis != "dft":
            raise ValueError(
                "photon head Sigma diagnostics must be in "
                f"basis='dft'; got {results.photon_head_sigma_basis!r}")
        if _photon_head is None:
            raise ValueError(
                "photon head Sigma diagnostics have no components")
        _photon_head_metadata = {
            "photon_head_basis": "dft",
            "photon_head_sector_convention": (
                "final_post_dyson_lorentz_blocks"),
        }
    if _photon_head is None:
        _photon_head = np.zeros(
            (3, 3, _nk, _nb), dtype=np.complex128)
    _photon_head = np.asarray(_photon_head, dtype=np.complex128)
    if _photon_head.shape != (3, 3, _nk, _nb):
        raise ValueError(
            "photon head Sigma diagnostics must be "
            f"(3,3,{_nk},{_nb}); got {_photon_head.shape}")
    if not np.all(np.isfinite(_photon_head)):
        raise ValueError("photon head Sigma diagnostics contain non-finite values")
    _photon_head_ev = _photon_head * RYD_TO_EV
    _sector_names = ("CC", "CTTC", "TT")
    _term_names = ("x", "sex", "coh")
    _sigma_head_sector_ev = _photon_head_ev[1] + _photon_head_ev[2]
    _sigma_head_total_ev = (
        _sigma_head_sector_ev[0]
        + _sigma_head_sector_ev[1]
        + _sigma_head_sector_ev[2])
    _cols.extend([
        ("head_CC", _sigma_head_sector_ev[0]),
        ("head_CTTC", _sigma_head_sector_ev[1]),
        ("head_TT", _sigma_head_sector_ev[2]),
        ("head_total", _sigma_head_total_ev),
    ])
    for _term, _term_name in enumerate(_term_names):
        _term_sector = _photon_head_ev[_term]
        for _sector, _sector_name in enumerate(_sector_names):
            _cols.append((
                f"{_term_name}_head_{_sector_name}",
                _term_sector[_sector],
            ))
        _cols.append((
            f"{_term_name}_head_total",
            _term_sector[0] + _term_sector[1] + _term_sector[2],
        ))
    if static_head_terms is not None:
        _cols.append((
            "x_head",
            _broadcast_head_diag_to_kij(static_head_terms.sigma_x_diag),
        ))
    _sigma_c_at_eval_for_eqp = _e_eval_for_eqp = None
    if use_ppm_c and grid:
        # Compute Σ_c(E_DFT) + Z via the SAME recipe the eqp{0,1}.dat
        # writer uses, so the freq_debug sig_c(Edft) column and the
        # eqp0/eqp1 columns are bit-consistent.  PPM pipeline's own
        # interp produces a numerically slightly different value (~10
        # meV) due to a different vectorisation path.
        _e_dft_rel_ev = np.asarray(omega_dft_rel_ev, dtype=np.float64)
        _sigma_c_at_dft_for_eqp, _z_factor = (
            compute_z_factor_from_omega_grid(
                sigma_c_omega_diag_ev=np.asarray(
                    results.sigma_c_omega_diag_ev, dtype=np.complex128),
                omega_rel_ev=np.asarray(results.omega_rel_ev, dtype=np.float64),
                e_dft_rel_ev=_e_dft_rel_ev,
            ))
        _cols.append(("sig_c(Edft)", _sigma_c_at_dft_for_eqp))
        # The eqp1 linearization point, when Σ was evaluated away from
        # E_DFT.  The ``sig_c(Edft)`` column above stays at E_DFT — that is
        # what its name says — and only the eqp1 column below moves, which
        # is what keeps this table's eqp{0,1} the same math as the
        # eqp{0,1}.dat writer rather than a second opinion about it.
        if e_eval_ev is not None:
            _e_eval_ev = np.asarray(e_eval_ev, dtype=np.float64)
            _e_eval_rel_ev = _e_eval_ev - float(results.efermi_ev or 0.0)
            if not np.array_equal(_e_eval_rel_ev, _e_dft_rel_ev):
                _sigma_c_at_eval_for_eqp, _z_factor = (
                    compute_z_factor_from_omega_grid(
                        sigma_c_omega_diag_ev=np.asarray(
                            results.sigma_c_omega_diag_ev,
                            dtype=np.complex128),
                        omega_rel_ev=np.asarray(
                            results.omega_rel_ev, dtype=np.float64),
                        e_dft_rel_ev=_e_eval_rel_ev,
                    ))
                _e_eval_for_eqp = _e_eval_ev
                _cols.append(("E_eval", _e_eval_ev))
                _cols.append(("sig_c(Eeval)", _sigma_c_at_eval_for_eqp))
        # PPM analytic head interpolated at the same E_DFT − E_F used
        # for ``sig_c(Edft)`` (same ω-grid, same linear-interp recipe
        # → cancellation analyses work column-by-column).
        if head_sigma_diag_w_kn_ry is not None:
            from .qsgw_utils import interp_along_omega
            _eval_ry = (np.asarray(omega_dft_rel_ev, np.float64)
                        / RYD_TO_EV)
            _cols.append((
                "sig_c_head(Edft)",
                # ``clamp``, named: this is a DEBUG decomposition column and
                # it must use the same recipe as ``sig_c(Edft)`` beside it or
                # a column-by-column cancellation analysis stops working.
                # Its coverage is the coverage already reported at the
                # output path -- same grid, same eval energies.
                interp_along_omega(
                    head_sigma_diag_w_kn_ry,
                    omega_grid_ry,
                    _eval_ry,
                ) * RYD_TO_EV,
            ))
    elif use_ppm_c:
        # Σ_c(E_DFT) and Z from the SAME on-shell operand the eqp{0,1}.dat
        # writer reads, so this table's sig_c(Edft) and eqp0/eqp1 columns
        # are bit-consistent with those files.
        _operand = np.asarray(results.sigma_c_on_shell_diag)
        _sigma_c_at_dft_for_eqp = _operand[ON_SHELL_AT_DFT]
        _z_factor = on_shell_z_factor(_operand)
        _cols.append(("sig_c(Edft)", _sigma_c_at_dft_for_eqp))
        # The eqp1 linearization point, when Σ was evaluated away from
        # E_DFT.  The ``sig_c(Edft)`` column above stays at E_DFT — that is
        # what its name says — and only the eqp1 column below moves, which
        # is what keeps this table's eqp{0,1} the same math as the
        # eqp{0,1}.dat writer rather than a second opinion about it.
        if e_eval_ev is not None:
            _e_eval_ev = np.asarray(e_eval_ev, dtype=np.float64)
            _e_eval_rel_ev = _e_eval_ev - float(results.efermi_ev or 0.0)
            if not np.array_equal(_e_eval_rel_ev,
                                  np.asarray(omega_dft_rel_ev, dtype=np.float64)):
                _sigma_c_at_eval_for_eqp = _operand[ON_SHELL_AT_EVAL]
                _e_eval_for_eqp = _e_eval_ev
                _cols.append(("E_eval", _e_eval_ev))
                _cols.append(("sig_c(Eeval)", _sigma_c_at_eval_for_eqp))
        # The analytic head at the same E_DFT (the ``dft0`` table) as
        # ``sig_c(Edft)``, so cancellation analyses work column-by-column.
        if head_at_dft_ry is not None:
            _cols.append(("sig_c_head(Edft)", np.asarray(head_at_dft_ry) * RYD_TO_EV))
    else:
        _cols.append(
            ("sex_0", np.real(
                _result_matrix_diag(results, "sig_sx")) * RYD_TO_EV))
        _cols.append(
            ("coh_0", np.real(
                _result_matrix_diag(results, "sig_coh")) * RYD_TO_EV))
        if static_head_terms is not None and config.do_screened:
            _cols.append((
                "sex_head",
                _broadcast_head_diag_to_kij(static_head_terms.sigma_sx_diag),
            ))
            _cols.append((
                "coh_head",
                _broadcast_head_diag_to_kij(static_head_terms.sigma_coh_diag),
            ))
    # eqp0 / eqp1 — same math as the eqp{0,1}.dat writer.  In PPM
    # mode (Σ_c, Z) were already computed above for the
    # ``sig_c(Edft)`` column; in static modes the combined Σ_SX +
    # Σ_COH plays the role of Σ_c(E_DFT) and Z = 1 so eqp1 == eqp0.
    # MODE-CORRECT split, and it must match compute_eqp_diag's contract:
    # that helper forms sigma_x_diag_ev + sigma_c_at_dft_diag_ev.  Under
    # static COHSEX, Sigma = Sigma_SX + Sigma_COH and there is NO separate
    # bare-exchange term -- so handing it x_bare as sigma_x while sigma_c
    # ALREADY contains sig_sx counts exchange TWICE.  MEASURED at Gamma
    # n=1: this column read -25.316578 eV against the correct -8.184804 eV,
    # a ~17 eV error.  Same defect class as the eqp{0,1}.dat writer (fixed
    # in 2987003); this is the second site, and it is why the two disagreed.
    _sig_x_for_eqp = _sig_x_diag_ev          # PPM: bare X is correct
    if not use_ppm_c:
        _sigma_c_at_dft_for_eqp = np.real(
            _result_matrix_diag(results, "sig_coh")) * RYD_TO_EV
        _sig_x_for_eqp = np.real(
            _result_matrix_diag(results, "sig_sx")) * RYD_TO_EV
        _z_factor = None
    _eqp0_ev, _eqp1_ev = compute_eqp_diag(
        kin_ion_diag_ev=_kin_diag_ev,
        hartree_diag_ev=_h_direct_diag_ev,
        sigma_x_diag_ev=_sig_x_for_eqp,
        sigma_c_at_dft_diag_ev=np.asarray(
            _sigma_c_at_dft_for_eqp, dtype=np.complex128),
        e_dft_ev=_e_dft_ev_full,
        z_factor=_z_factor,
        sigma_c_at_eval_diag_ev=(
            None if _sigma_c_at_eval_for_eqp is None
            else np.asarray(_sigma_c_at_eval_for_eqp, dtype=np.complex128)),
        e_eval_ev=_e_eval_for_eqp,
    )
    _cols.append(("eqp0", _eqp0_ev.astype(np.float64)))
    _cols.append(("eqp1", _eqp1_ev.astype(np.float64)))
    # THE FILE WEDGE, like every other text file this module writes.  Every
    # column shares GWResults.sigma_kset; one-shot columns arrive full-BZ,
    # while SC columns arrive on the loop's star wedge.  The named boundary
    # below handles both without any consumer selecting one retained table.
    from symmetry_maps import reduce_full_bz_to_file_wedge
    _cols = [
        (name, sigma_table_to_file_wedge(
            sym, arr, source_kset=results.sigma_kset, file_sym=file_sym))
        for name, arr in _cols
    ]
    write_sigma_freq_debug_table(
        config.debug.sigma_freq_debug_file, _cols,
        kpoints_crys=np.asarray(reduce_full_bz_to_file_wedge(
            sym if file_sym is None else file_sym,
            np.asarray(sym.unfolded_kpts, dtype=np.float64))),
        metadata=_photon_head_metadata)
    log.debug(f"  Sigma freq debug: {config.debug.sigma_freq_debug_file}")


def _runnable_modes_building(*channels: SigmaChannel) -> str:
    """The deck spellings an operator could switch to, read off the table.

    "Runnable" excludes the modes that are declared but refuse to run
    (``UNIMPLEMENTED_MODES``), because this string ends up in advice: a
    message that tells an operator to try ``mpa`` today would send them
    into the entry refusal.  When a mode's Σ stage lands and its row
    leaves that dict, this advice picks it up with no edit here.
    """
    names = [m.value for m in ComputeMode
             if m not in UNIMPLEMENTED_MODES
             and all(c in sigma_channels_for(m) for c in channels)]
    return " / ".join(names)


# ---------------------------------------------------------------------------
# The QP ladders of sigma_mnk.h5's plotting appendix
# ---------------------------------------------------------------------------
# LADDERS OF ONE H₀, which is the whole reason they are worth
# plotting together: ``kin_ion + V_H`` is common to both and only
# the Σ_xc added to it changes, so the vertical distance between two
# curves IS the difference between two approximations at that (k, n) and
# nothing else.  They are eigenvalues, so unlike the Σ cubes beside them
# they are BASIS-FREE — ``eigvalsh(U†HU) == eigvalsh(H)`` — which is why
# one seam serves the one-shot and the self-consistent paths alike even
# though those two hand this function matrices in different bases.
#
# NO DIAGONAL FIXED POINT E = h₀ + ReΣ(E).  It is not basis-free, it has
# several roots per state wherever Σ_c,nn has poles near E, and plain
# mixing cannot reach a root where ReΣ' < −(1−m)/m: the value written was
# an unconverged iterate that moved by 0.79 eV between P1 and P4 on inputs
# equal to 30 µeV (HSUITE fixture).  No QP root is solved anywhere: eqp0
# reads Σ at the energies it was evaluated at and eqp1 is the linearized
# BerkeleyGW column (owner 2026-09-29).
#
# WHAT IS NOT HERE, and why it is not manufactured.  ``qp_static_cohsex_ev``
# is H₀ + Σ_SX + Σ_COH, and those two channels are built only by
# ``compute_mode = cohsex`` (``sigma_dispatch``: the dynamic branch calls
# ``compute_sigma_x``, which touches W not at all).  A PPM run could
# be made to produce SOMETHING for that name — its Σ_x + Σ_c(ω=0) is also
# a static self-energy — but that is a different operator (the retired
# ``qp_omega0_ev``), and a plot that plots one quantity under another's
# label is worse than a plot with one curve missing.  So a run
# that did not build the channels omits the dataset and says so.
#
# WHICH RUNS THOSE ARE IS NOT DECIDED HERE ANY MORE.  This writer used to
# ask ``results.use_ppm`` — a proxy that was correct for the four modes
# that existed and would have gone on being asked as more arrived.  The
# question it was really asking, "did this run build Σ_SX and Σ_COH", now
# has a table: ``gw_config.MODE_SIGMA_CHANNELS``.  Asking the table means
# a mode that builds those channels by a route nobody has written yet gets
# the dataset, and a mode that does not gets the same named omission this
# writer has always printed, without anyone editing this file.

def write_qsgw_qp_ladders(
    results: "GWResults",
    *,
    config,
    e_qp_ry,
    omega_grid_ev=None,
    sigma_c_omega=None,
    print_fn=print,
):
    """Append the QP energy ladders to ``sigma_mnk.h5`` (rank-0 caller).

    No-op unless the deck sets ``write_qsgw_datasets`` and this run wrote
    a ``sigma_mnk.h5`` at all.  Returns the dataset names written.

    ``e_qp_ry`` is the driver's own QP ladder (the eigh of
    ``½(H + H†)``, ``H = kin_ion + Σ_xc + V_H``) — passed rather than
    recomputed so the file cannot disagree with the run's full-matrix
    effective-H spectrum.  This spectrum is distinct from the fixed-state
    diagonal result in ``eqp0.dat``; it is the reference the optional
    plotting ladders are read against.
    """
    if not bool(getattr(config, "write_qsgw_datasets", False)):
        return []
    path = results.sigma_omega_h5_path
    if not path:
        log.info(
            "  write_qsgw_datasets = true, but compute_mode "
            f"{config.compute_mode.value} writes no sigma_mnk.h5 — the QP "
            "ladders have no file to go in.  Use one of the modes that "
            f"builds Σ_c(ω) ({_runnable_modes_building(SigmaChannel.C_OMEGA)})"
            " for the appendix.")
        return []
    from file_io import append_qsgw_datasets_h5
    from .qsgw_utils import is_band_sharded_sigma_omega

    def _band_sharded(a):
        spec = getattr(getattr(a, "sharding", None), "spec", None)
        if spec is None or getattr(a, "ndim", 0) != 3:
            return False
        spec = tuple(spec) + (None,) * (3 - len(tuple(spec)))
        return spec[1] is not None or spec[2] is not None

    static_band_sharded = any(_band_sharded(a) for a in (
        results.sig_h, results.sig_x, results.sig_sx, results.sig_coh,
        results.kin_ion_ry))
    kin_ion = None if static_band_sharded else np.asarray(results.kin_ion_ry)
    payload: dict[str, np.ndarray] = {}
    omitted: list[str] = []

    # ---- qp_static_cohsex_ev: H₀ + Σ_SX + Σ_COH -----------------------
    # THE TABLE ANSWERS IT.  In a run that does not build these two
    # channels ``sig_sx`` / ``sig_coh`` are the zeros ``gw_jax``
    # substitutes for the Nones, and an eigh of kin_ion + V_H alone is not
    # the static COHSEX ladder by any reading — so the question is which
    # runs build them, and that is one row of MODE_SIGMA_CHANNELS rather
    # than this writer's own reading of ``results.use_ppm``.
    if not mode_builds_channels(config.compute_mode,
                                SigmaChannel.SX, SigmaChannel.COH):
        omitted.append(
            "qp_static_cohsex_ev ("
            + explain_missing_channels(config.compute_mode,
                                       SigmaChannel.SX, SigmaChannel.COH)
            + ")")
    elif static_band_sharded and not results.use_ppm:
        # In a static run this is the driver's already-computed eigenspectrum
        # of precisely H0 + VH + Sigma_SX + Sigma_COH.  Re-diagonalizing a
        # rank-0 full gather would only reproduce it while breaking layout.
        payload["qp_static_cohsex_ev"] = (
            np.asarray(results.E_qp_ry, dtype=np.float64) * RYD_TO_EV)
    elif static_band_sharded:
        omitted.append(
            "qp_static_cohsex_ev (static Sigma matrices are band-sharded; "
            "the optional rank-0 appendix does not gather them)")
    else:
        sig_h = np.asarray(results.sig_h)
        payload["qp_static_cohsex_ev"] = _eigen_ladder_ev(
            kin_ion + sig_h + np.asarray(results.sig_sx)
            + np.asarray(results.sig_coh))

    # ---- qp_omega0_ev: H₀ + Σ_x + Σ_c(ω ≈ 0) --------------------------
    # ω₀ is the grid point nearest zero, i.e. nearest E_F, since the Σ_c
    # grid is Fermi-relative by construction (``ppm_pipeline``).  The ONE
    # ω slice is taken before the host transfer for the same reason
    # ``sigma_star_spread_stats`` takes one: the cube is (nω, nk, nb, nb)
    # and pulling all of it back to read 1/nω of it is 1.3 GB on the
    # mos2_4x4 deck for a 33 MB answer.
    #
    # AND IT IS SKIPPED ON THE BAND-SHARDED LAYOUT, because THIS caller is
    # rank-0-only (it sits in ``gw_jax``'s rank-0 output block, beside
    # ``write_freq_debug``).  A ``sigma_omega_layout = sharded`` cube is
    # tiled across every process, so the host transfer of one ω slice from
    # one rank is the "spans non-addressable devices" error, not a slow
    # success.  Gathering it here would mean a collective inside a
    # single-rank block; naming the layout costs the operator one line and
    # one rerun.
    if sigma_c_omega is None or omega_grid_ev is None:
        omitted.append("qp_omega0_ev (no Σ_c(ω) cube in this run: a static mode, or Σ_c on shell — sigma_omega_grid_debug keeps it)")
    elif is_band_sharded_sigma_omega(sigma_c_omega):
        omitted.append(
            "qp_omega0_ev (sigma_omega_layout = sharded; the optional "
            "rank-0 appendix does not gather its omega slice)")
    elif static_band_sharded:
        omitted.append(
            "qp_omega0_ev (a required operator is band-sharded; the optional "
            "rank-0 appendix does not gather it)")
    else:
        i0 = int(np.argmin(np.abs(np.asarray(omega_grid_ev))))
        sigma_c_0 = np.asarray(sigma_c_omega[i0])
        sig_h = np.asarray(results.sig_h)
        sig_x = np.asarray(results.sig_x)
        payload["qp_omega0_ev"] = _eigen_ladder_ev(
            kin_ion + sig_h + sig_x + sigma_c_0)

    if omitted:
        log.info(
            "  QP ladders: omitting " + "; ".join(sorted(omitted))
            + " — those operands are not in this run, and putting a "
            "different operator under one of those names would be worse "
            "than its absence")
    if not payload:
        return []
    # AGAINST THE RUN'S OWN LADDER, which is what makes the log line
    # readable without opening the file: each approximation is reported by
    # how far it sits from the E_qp this run actually used (the eigh of
    # kin_ion + Σ_xc + V_H, distinct from the fixed-state diagonal array
    # written to eqp0.dat).  Both sides are per-k ascending eigenvalues, so
    # the elementwise difference is positional.  Taken BEFORE the append,
    # on the full-BZ arrays,
    # because after it the ladders are one row per star.
    ref_ev = np.asarray(e_qp_ry, dtype=np.float64) * RYD_TO_EV
    deltas = {
        name: float(np.abs(arr - ref_ev).max())
        for name, arr in payload.items() if arr.shape == ref_ev.shape
    }
    written = append_qsgw_datasets_h5(
        path, payload,
        star_already_selected=(
            results.sigma_kset == SIGMA_KSET_STAR_WEDGE),
        print_fn=print_fn)
    if deltas:
        log.debug(
            "  QP ladders vs this run's E_qp (max |Δ|, eV): "
            + ", ".join(f"{n.removeprefix('qp_').removesuffix('_ev')} "
                        f"{d:.3f}" for n, d in sorted(deltas.items())))
    return written


def _eigen_ladder_ev(h_kij_ry) -> np.ndarray:
    """``eigvalsh`` of the Hermitian part, in eV.  ``(nk, nb)`` float64.

    The Hermitisation is the one ``gw_jax``'s QP eigh does, spelled the
    same way: these ladders exist to be compared against that one, so a
    different symmetrisation here would be a difference nobody asked for.
    """
    h = np.asarray(h_kij_ry)
    h = 0.5 * (h + np.conj(np.swapaxes(h, -1, -2)))
    return (np.linalg.eigvalsh(h) * RYD_TO_EV).astype(np.float64)


# ---------------------------------------------------------------------------
# H₀ sanity gate  (mean-field side of eqp0/eqp1/eqp_g0w0)
# ---------------------------------------------------------------------------

# ⟨nk|V_xc|nk⟩ for LDA/PBE pseudo-systems lives in a narrow, strictly
# negative band (measured: −25 … −5 eV for MoS₂ across the semicore,
# valence and low-conduction manifolds; QE ``vxc.dat``).  Anything outside
# this generous window means H₀ = ⟨T+V_ion+V_NL⟩ + ⟨V_H⟩ has lost its
# cancellation, NOT that the exchange-correlation physics changed.
_VXC_IMPLIED_MIN_EV = -50.0
_VXC_IMPLIED_MAX_EV = 2.0


def _warn_on_unphysical_h0(
    *,
    e_dft_ev: np.ndarray,
    kin_ion_diag_ev: np.ndarray,
    hartree_diag_ev: np.ndarray,
    print_fn=print,
) -> np.ndarray:
    """Flag a corrupted mean-field H₀ before it reaches eqp{0,1}.dat.

    ``H₀ = kin_ion + V_H`` is a *catastrophic cancellation*: for a
    pseudopotential system with semicore states both terms run to several
    hundred eV of opposite sign and their sum is only tens of eV (MoS₂:
    ⟨T+V_ion+V_NL⟩ = −502 eV, ⟨V_H⟩ = +461 eV, H₀ = −42 eV).  ``kin_ion``
    and ``V_H`` both come from exact plane-wave/FFT-grid evaluations.

    The cheap, assumption-free detector is the implied exchange-correlation
    potential ``V_xc = E_DFT − H₀``: the DFT eigenvalue identity
    ``E_DFT = ⟨T+V_ion+V_NL⟩ + ⟨V_H⟩ + ⟨V_xc⟩`` is exact, so a converged
    run must reproduce a physical ``V_xc`` band-by-band.  Returns the
    implied ``V_xc`` (nk, nb) in eV so callers can log it.

    **Called from exactly one place:** ``eqp_bgw.assemble_eqp``, on the
    arrays the V_H seam just resolved.  Both eqp entry points (this
    module's ``write_results`` and the post-hoc ``make_eqp_bgw`` CLI) go
    through that assembly, so this gate now covers both and fires once.
    """
    implied_vxc_ev = np.asarray(e_dft_ev, dtype=np.float64) - (
        np.asarray(kin_ion_diag_ev, dtype=np.float64)
        + np.asarray(hartree_diag_ev, dtype=np.float64)
    )
    if implied_vxc_ev.size == 0:
        return implied_vxc_ev
    lo, hi = float(implied_vxc_ev.min()), float(implied_vxc_ev.max())
    n_bad = int(
        np.count_nonzero(
            (implied_vxc_ev < _VXC_IMPLIED_MIN_EV)
            | (implied_vxc_ev > _VXC_IMPLIED_MAX_EV)
        )
    )
    log.debug(
        "  H0 check: implied Vxc = E_DFT - "
        "(kin_ion + V_H[exact, live G-space]) in "
        f"[{lo:.3f}, {hi:.3f}] eV over {implied_vxc_ev.size} (k,n)"
    )
    if n_bad == 0:
        return implied_vxc_ev
    k_bad, n_band_bad = np.unravel_index(
        int(np.argmax(np.abs(implied_vxc_ev))), implied_vxc_ev.shape)
    _diagnosis = (
        "H0 is fully exact here, so raising the centroid count will not help. "
        "Check that kin_ion.h5 and WFN.h5 came from this deck, including "
        "sys_dim and the occupied-band count."
    )
    # Emitted through ``common.sanity.warn`` so this failure carries the
    # ``*** LORRAX SANITY FAILURE`` grep token every other gate in the
    # tree uses, and so ``LORRAX_SANITY=strict`` stops the run here
    # rather than writing an untrustworthy eqp.  Before AD the token was
    # attached to the post-hoc CLI's own copy of this check; folding the
    # two gates into one (``eqp_bgw.assemble_eqp``) would otherwise have
    # dropped it from the CLI and never given it to the live driver.
    from common import sanity
    sanity.warn(
        "H0 = kin_ion + V_H[exact, live G-space] is UNPHYSICAL — "
        f"{n_bad} of {implied_vxc_ev.size} (k,n) have an implied Vxc outside "
        f"[{_VXC_IMPLIED_MIN_EV:.0f}, {_VXC_IMPLIED_MAX_EV:.0f}] eV "
        f"(worst: k={int(k_bad)} n={int(n_band_bad)}, "
        f"Vxc={float(implied_vxc_ev[k_bad, n_band_bad]):.3f} eV).  "
        "eqp0/eqp1/eqp_g0w0 are NOT trustworthy.  Sigma may still be fine — "
        f"the mean-field side is what failed.  {_diagnosis}  "
        "Cross-check H0 against pw2bgw's kih.dat.",
        print_fn=print_fn,
    )
    return implied_vxc_ev


# ---------------------------------------------------------------------------
# Result writer  (QE ``punch('all')`` pattern)
# ---------------------------------------------------------------------------

def _as_kband_diag(values):
    """Accept a ``(nk,nb)`` diagonal or extract it from ``(nk,nb,nb)``."""
    arr = np.asarray(values)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[1] == arr.shape[2]:
        return np.diagonal(arr, axis1=1, axis2=2)
    raise ValueError(
        "expected a (nk,nb) diagonal or (nk,nb,nb) matrix; got "
        f"{arr.shape}")


def _star_spread_of_sigma_diag(sigma_tot_kij_ev, sym):
    """Per-band star spread of Re diag Σ_tot, plus its max and n members.

    Returns ``(per_band (nb,), worst, n_members)``, all in eV, or
    ``(None, None, None)`` when no labels are supplied — "not measured"
    and "measured zero" are the two things this diagnostic must never
    confuse, so the caller then writes no header line rather than a zero.

    Takes ``sym`` and reads ``sym.irr_idx_k`` HERE — one star label per
    full-BZ k.  Grouping by it is reading the service's table, not
    reconstructing a star: no coordinates are compared, no symmetry
    operation is applied, and no tolerance appears anywhere below.  It is
    read at the point of use rather than handed down from the driver,
    which is why ``gw_jax`` holds no index table at all.

    PER BAND, AND THAT IS THE POINT.  The quantity is max−min across a
    star's members, per band, of the REAL DIAGONAL.  Reducing it to a
    single max HERE was wrong: the band SCOPE belongs to the consumer,
    not the producer.  ``tests/harness.py``'s metric has always been
    scoped to the bands its BerkeleyGW fixture covers (16 on the Si
    anchor), while this driver's sigma window is whatever the deck asks
    for (60 on the same deck) — so a producer-side max silently answered
    a wider question than the gate was asking.  Measured on that deck:

        bands[:8]  0.9796   bands[:16]  2.6111   bands[:24]  7.2668
        bands[:32] 7.5926   bands[:40] 10.0203   bands[:60] 41.3376   (meV)

    ``bands[:16] = 2.6111`` reproduces the historical figure exactly, so
    the physics was never in question; only the scope was.  Emitting the
    vector lets each consumer take the max over the bands it actually
    compares, and would have made that diagnosable by reading the file
    instead of by bisecting a band ladder.

    The max is emitted beside it because that is what a human reads at a
    glance.  Its documented blindness is unchanged: conjugating a
    Hermitian block leaves the real diagonal exactly intact, so the TRS
    class is asked in ``tests/test_star_offdiag_gate.py`` instead.
    """
    if sym is None:
        return None, None, None
    labels = np.asarray(sym.irr_idx_k)
    diag = np.real(_as_kband_diag(sigma_tot_kij_ev))
    if labels.shape[0] != diag.shape[0]:
        raise ValueError(
            f"sym.irr_idx_k has {labels.shape[0]} entries but Sigma has "
            f"{diag.shape[0]} k-rows — the star table and the self-energy "
            f"are on different k-sets.")
    per_band = np.zeros(diag.shape[1], dtype=np.float64)
    n_members = 0
    for lab in np.unique(labels):
        rows = diag[labels == lab]
        n_members += int(rows.shape[0])
        if rows.shape[0] > 1:
            per_band = np.maximum(per_band, rows.max(0) - rows.min(0))
    return per_band, float(per_band.max(initial=0.0)), n_members


def _star_spread_over_multiplets(sigma_tot_kij_ev, sym, e_dft_ry,
                                 *, tol_ry=None):
    """The same spread, but on DEGENERATE SUBSPACES instead of single bands.

    WHY THIS EXISTS, and it is not a refinement of the per-band number — it
    answers a question the per-band number CANNOT.

    Inside a degenerate multiplet the individual band index is arbitrary: the
    eigensolver may order or mix members differently at symmetry-equivalent
    k, and nothing forbids it, because any unitary mixing within the subspace
    is an equally valid eigenbasis.  So ``Re Σ_bb`` for a single ``b`` inside
    a multiplet is NOT a symmetry-invariant quantity, and comparing it across
    a star measures the eigensolver's gauge as much as the physics.  The
    TRACE over the whole multiplet is invariant under that mixing — it is the
    same subspace either way — so its spread across a star is a clean
    symmetry diagnostic where the per-band one is not.

    MEASURED on the Si production deck, 2026-08-15: **60 of 60 bands sit
    inside a multiplet** (group sizes 4, 4, 8, 8, 8, 8, 20 — the top twenty
    are one block with EXACTLY zero gaps), tolerance-insensitive from 1 meV
    down to 13.6 µeV.  So on that deck there is no band anywhere in the
    window for which the per-band spread is well defined.

    READ THIS WITH THE DECK'S BAND EDGE IN HAND.  That deck runs
    ``nband = 60`` on a 62-band WFN, and edge 60 has a min gap over k of
    **0.000000 meV** — it slices a multiplet in the ζ / Σ band sum.  Move it
    to a clean edge (40: 818 meV, 36: 157 meV) and every Σ channel's
    within-star spread goes to **exactly 0.0000**.  So the large numbers this
    function is used to interpret are a SLICED EDGE first and a band-label
    gauge second; this diagnostic separates the second from a real symmetry
    break, and ``boundary_min_gaps`` ON THE FULL MEAN FIELD is what catches
    the first.

    THE TRAP, because this function's own grouping is exposed to it:
    ``boundary_min_gaps`` returns ``+inf`` at ``b = nb`` by construction, so
    handed an already-truncated window it CANNOT see the truncation that
    produced it — on the 60-band window it calls edge 60 clean, and on the
    62-band mean field it reports 0.000000 meV.  The ``e_dft_ry`` passed here
    is the Σ window, so the TOP group of the grouping below is only as
    trustworthy as the deck's edge; it says nothing about whether that edge
    was a safe place to stop.

    The per-band metric is retained beside this one because it is what the
    historical figures and the BerkeleyGW comparison are quoted in.

    Returned per band (the multiplet's spread divided by its size) so the two
    vectors are directly comparable element by element.
    """
    if sym is None or e_dft_ry is None:
        return None
    from common.band_degeneracy import DEGENERACY_TOL_RY, boundary_min_gaps

    tol = float(DEGENERACY_TOL_RY if tol_ry is None else tol_ry)
    labels = np.asarray(sym.irr_idx_k)
    diag = np.real(_as_kband_diag(sigma_tot_kij_ev))
    e = np.asarray(e_dft_ry, dtype=np.float64)
    if e.ndim != 2 or e.shape[1] != diag.shape[1]:
        return None
    # THE SAME boundary rule the band-window safeguards use, so "clean" means
    # one thing in this tree: min over k of the gap across each boundary.
    # The sigma WINDOW, not the mean field: the outer entries come back
    # nan, and the loop below never reads them (it only ever asks about
    # interior boundaries).  Declaring it honestly is what stops this
    # grouping from silently certifying the deck's own band edge.
    gaps = boundary_min_gaps(e, is_full_spectrum=False)
    bounds, start = [], 0
    nb = diag.shape[1]
    for b in range(1, nb + 1):
        if b == nb or gaps[b] > tol:
            bounds.append((start, b))
            start = b

    out = np.zeros(nb, dtype=np.float64)
    for lab in np.unique(labels):
        rows = diag[labels == lab]
        if rows.shape[0] <= 1:
            continue
        for lo, hi in bounds:
            tr = rows[:, lo:hi].sum(axis=1)          # trace over the subspace
            out[lo:hi] = np.maximum(
                out[lo:hi], (tr.max() - tr.min()) / float(hi - lo))
    return out


def write_results(
    results: GWResults,
    sigma_diag_file: str,
    eqp0_file: str,
    eqp1_file: str,
    input_dir: str,
    kgrid: tuple[int, int, int],
    sym,
    wfn,
    print_fn=print,
    *,
    degeneracy_policy: str,
    degeneracy_tol_ry: float,
    eqp_dE_ev: float = 0.5,
    write_qp_rotations: bool = True,
    qp_rotations_k_storage: str = "auto",
    qp_solver,
):
    """Serialize all GW outputs — the unified ``punch('all')`` gateway.

    Writes (always):

    1. ``sigma_diag.dat``  — LORRAX per-(k,n) Σ-decomposition diagnostic.
    2. ``eqp0.dat``        — BGW-format zeroth-order QP energies (one-shot).
    3. ``eqp1.dat``        — BGW-format Z-linearized QP energies (Z=1 in
       static COHSEX, the exact on-shell Z in dynamic modes), centred
       on E_DFT (one-shot).  A self-consistent run's eqp pair is the SC
       spectrum, written by ``sc_iteration._write_sc_result_eqp``; this
       writer writes none for it.
    Conditional:

    4. ``qp_wfn_rotations.h5`` — QP eigenvectors for band-structure interp;
       skipped when the SC artifact owner already wrote the converged file.

    Conditional (PPM, non-SC):

    5. ``eqp_g0w0.dat``    — explicit Re/Im of (H₀ + Σ_xc(E_DFT)) for
       hand-debugging convergence.

    BGW-style degenerate-set averaging is applied **upstream** at the
    H-build seam in :mod:`gw.gw_jax`, so the writer just serializes
    whatever ``GWResults`` carries — no re-averaging here.  For a dynamic
    run it first completes the shared EQP assembly and then persists that
    assembly's exact H/X/C(E_DFT) plus its on-shell operand beside
    the raw ``sigma_mnk.h5`` operators.  A post-hoc rebuild therefore consumes
    the exact live value-and-derivative operand rather than reconstructing it.

    Parameters
    ----------
    results : GWResults
        Populated results container (self-energy arrays in Rydberg).
    sigma_diag_file, eqp0_file, eqp1_file : str
        Output paths for the three text files.
    input_dir : str
        Base directory for ancillary output files (eqp_g0w0.dat,
        qp_wfn_rotations.h5).
    kgrid : (nkx, nky, nkz)
        k-mesh dimensions.
    sym : SymMaps
        THE symmetry object, not tables taken off it.  Every k-basis
        decision here goes through the service:
        ``reduce_full_bz_to_file_wedge`` for the rows, and the SAME call on
        ``sym.unfolded_kpts`` for the coordinates that label them — the
        wedge's k-list IS the full-BZ list reduced, so it needs no accessor
        of its own and the two cannot disagree about which k they mean.

        This replaced five index/coordinate arrays (``kpoints_crys``,
        ``kpoints_irr_frac``, ``kpoints_reduced``, ``kirr_to_kfull``,
        ``k_star_labels``) that the driver unpacked and handed over.  A
        reader then had to reconstruct what the five meant and how they had
        to agree; the reduction now happens where the data is written,
        which is the only place that knows what it is writing.
    wfn : WfnLoader
        Mean-field WFN whose DFT-band basis defines ``results.U_qp``.  The
        rotations writer fingerprints it through the canonical provenance
        owner; it is not loaded again and no bispinor representation is
        constructed.
    degeneracy_policy, degeneracy_tol_ry
        The already-applied output conditioning (``"bgw_average"`` or
        ``"disabled"``) and its tolerance.  These are receipt provenance,
        not instructions: this function never applies the projection itself.
    eqp_dE_ev : float
        Central-difference spacing for the Z-factor in eqp1.dat.
    write_qp_rotations : bool
        Write ``qp_wfn_rotations.h5`` here.  Self-consistent runs that
        already wrote the converged SC rotation pass ``False`` so this
        post-Sigma eigensolve cannot overwrite the authoritative file.
    qp_solver : QPSolver or str
        Resolved solver whose method provenance is stamped on the rotations
        artifact.  Required, as on ``write_qp_wfn_oneshot`` above: a
        defaulted ``None`` here wrote an unstamped ``qp_wfn_rotations.h5``
        instead of refusing.  The one caller always passes it.
    """
    from file_io import (
        write_sigma_to_file,
        write_eqp_g0w0,
        write_qp_rotations_h5,
    )
    from .eqp_bgw import assemble_eqp

    r2e = RYD_TO_EV

    # ── Per-k Σ-decomposition diagnostic (LORRAX-native) ──────────────────
    # ``sigma_diag.dat`` is a human-eyeball dump of the diagonal Σ pieces
    # per (k, n).  Column labels switch on mode: COHSEX prints
    # sigSX/sigCOH/sigTOT/VH; PPM prints sigX/sigC/sigXC/VH (same array
    # slots, relabelled).  The driver passes the right arrays for each mode.
    if results.use_ppm:
        sx_diag_ry = _result_matrix_diag(results, "sig_x")
        corr_diag_ry = (
            np.zeros_like(sx_diag_ry) if results.sigma_c_diag_at_dft_ry is None
            else np.asarray(results.sigma_c_diag_at_dft_ry))
    else:
        sx_diag_ry = _result_matrix_diag(results, "sig_sx")
        corr_diag_ry = _result_matrix_diag(results, "sig_coh")

    sx_out = r2e * sx_diag_ry
    corr_out = r2e * corr_diag_ry
    sig_h_scalar_out = r2e * _result_matrix_diag(results, "sig_h_scalar")
    h_transverse_out = (
        None if results.h_transverse is None
        else r2e * _result_matrix_diag(results, "h_transverse"))
    sig_h_out = (
        r2e * _result_matrix_diag(results, "sig_h")
        if h_transverse_out is None
        else sig_h_scalar_out + h_transverse_out)

    # ── THE k-BASIS OF EVERY TEXT FILE THIS FUNCTION WRITES ───────────────
    # Sigma is EXTRACTED on the irreducible wedge.  One-shot results reach
    # this function on the full BZ; SC results reach it on the loop's star
    # wedge.  So every text file below is written on the WFN file wedge, one
    # block per ``wfn.kpoints`` entry.  ``sigma_table_to_file_wedge`` is the
    # sole conversion for result tables, and the full-BZ k-list is reduced by
    # the same symmetry service to label those rows.
    #
    # ``sym.unfolded_kpts`` (the full-BZ list) reaches disk unreduced for
    # ``qp_wfn_rotations.h5`` alone, which stores the full zone on purpose.  A consumer that needs the full BZ unfolds
    # through the symmetry service, as ``htransform.read_eqp_energies``
    # and ``bse_io.apply_eqp_corrections`` now do.
    from symmetry_maps import reduce_full_bz_to_file_wedge
    file_sym = wfn.symmetry()

    def _wedge(a):
        """The result's tagged k-set -> file wedge, through the service."""
        return sigma_table_to_file_wedge(
            sym, a, source_kset=results.sigma_kset, file_sym=file_sym)

    def _wedge_sigma_c(a):
        """A diagonal of the dynamic, time-ordered Sigma_c -> file wedge."""
        return sigma_table_to_file_wedge(
            sym, np.asarray(a, dtype=np.complex128),
            source_kset=results.sigma_kset, file_sym=file_sym,
            time_ordered_diagonal=True)

    def _wedge_sectors(a):
        """Apply the canonical k reduction to each Lorentz sector."""
        return np.stack([_wedge(sector) for sector in np.asarray(a)])

    # The wedge's k-list is the full-BZ list put through the SAME
    # reduction, so the coordinates and the rows cannot disagree about
    # which k they are: one selection applied twice.
    kpts_irr = np.asarray(reduce_full_bz_to_file_wedge(
        file_sym, np.asarray(sym.unfolded_kpts, dtype=np.float64)))

    # ── THE STAR SPREAD IS MEASURED HERE, BECAUSE HERE IS WHERE IT EXISTS ─
    # ``_star_spread`` (tests/harness.py) is the worst per-band
    # disagreement between members of ONE star of the real diagonal
    # Sigma_tot.  It is a real diagnostic — 2.611 meV on the production
    # anchor against 0.000 on the orbit-closed 144-point centroid set is
    # how a non-orbit-closed set was caught — and it is the reason the
    # full-BZ file existed at all.
    #
    # It CANNOT be recovered downstream from a wedge file: unfolding the
    # wedge back through the service is a gather, so every member would
    # equal its parent and the spread would read 0.000 by construction —
    # a fake green, which is worse than no check.  The information is
    # here and nowhere else, so it is measured here, on the full-BZ
    # arrays, against the service's OWN star labels (``sym.irr_idx_k``),
    # and recorded in the file's header for the consumer to read.
    #
    # PER BAND, not as one number: the band SCOPE is the consumer's
    # knowledge, not the producer's.  ``compare_to_bgw`` compares only the
    # bands its BerkeleyGW fixture covers; this driver's sigma window is
    # whatever the deck asked for.  Emitting the vector lets the consumer
    # take its own max; emitting only a producer-side max answered a wider
    # question than the gate asked and read 41.34 meV where the gate's own
    # scope reads 2.61.
    #
    # That is strictly better than what it replaced: the harness grouped
    # k into stars by matching mean-field ENERGY vectors to 2e-3 eV — a
    # fingerprint that aliases whenever two stars are degenerate, and one
    # of the sites this branch is removing.
    if results.sigma_kset == SIGMA_KSET_FULL_BZ:
        _spread_per_band, _star_spread_ev, _nstar = (
            _star_spread_of_sigma_diag(sx_out + corr_out, sym))
    else:
        # The SC map measured the complete full-BZ relation before its output
        # seam.  Re-unfolding retained star rows here would manufacture an
        # exact-zero spread, so omit the unrecoverable per-band diagnostic
        # instead of stamping a fake green.
        _spread_per_band = _star_spread_ev = _nstar = None

    # THE DEGENERACY-RESOLVED TWIN.  Measured on the SAME full-BZ Sigma and
    # the SAME star labels, but on degenerate SUBSPACES rather than single
    # bands, because a per-band Re Sigma_bb inside a multiplet is not a
    # symmetry-invariant quantity at all.  It takes the DFT ladder to know
    # where the multiplets are, and that is the array the window was sliced
    # out of.
    _spread_multiplet = (
        _star_spread_over_multiplets(
            sx_out + corr_out, sym,
            np.asarray(results.E_dft_ry, dtype=np.float64))
        if results.sigma_kset == SIGMA_KSET_FULL_BZ else None)

    # The table write is deferred until the EqpAssembly exists: that object
    # is the one owner of raw Z and its pathology mask, and sigma_diag.dat
    # must report the exact decision that eqp1.dat used.

    # ── BGW-format eqp0.dat / eqp1.dat ────────────────────────────────────
    # Single source of truth for the linearization math: ``eqp_bgw``
    # provides the on-shell Z-factor and the Newton update (on the omega
    # grid, the central-difference Z).  Static modes (COHSEX) hand in no
    # on-shell operand ⇒ Z=1 ⇒ eqp1 == eqp0, matching BGW's behavior for
    # static runs.
    #
    # ``_wedge`` and ``kpts_irr`` are the ones resolved above, for every
    # file this function writes; the eqp pair is no longer the exception.
    e_dft_ev_full = np.asarray(results.E_dft_ry, dtype=np.float64) * r2e
    e_dft_ev_irr = _wedge(e_dft_ev_full)
    kin_ion_diag_ev = np.real(_wedge(_kin_ion_diag_ry(results))) * r2e
    # ── H₀'s sole live G-space Hartree term ───────────────────────────────
    hartree_diag_ev = np.real(_wedge(sig_h_out))
    hartree_scalar_diag_ev = np.real(_wedge(sig_h_scalar_out))
    hartree_transverse_diag_ev = (
        None if h_transverse_out is None else np.real(_wedge(h_transverse_out)))
    # MODE-CORRECT exchange, not the bare one.  ``sx_out`` is already
    # resolved per mode ~50 lines up: results.sig_x under PPM (where Sigma =
    # Sigma_x + Sigma_c and bare X is right), results.sig_sx under static
    # COHSEX (where Sigma = Sigma_SX + Sigma_COH and there is no separate
    # bare term).  ``assemble_eqp`` forms sigma_x_diag_ev +
    # sigma_c_at_dft_diag_ev (eqp_bgw.py:378), so feeding it sig_x_out here
    # substituted BARE exchange for SCREENED in every static run and dropped
    # the SX-X piece: measured 6725.6 meV MAE against BGW Eqp0' on the Si
    # 4x4x4 anchor, where the correct assembly gives 142.2 meV.  Invisible to
    # the regression gate, which compares only the sigma_diag file -- and that
    # writer already uses sx_out, which is why the two disagreed by exactly
    # Sigma_SX (4.474 eV at Gamma band 1).
    sigma_x_diag_ev = np.real(_wedge(sx_out))
    # A dynamic SC run has no Sigma_c(E_DFT): its on-shell Sigma's slots
    # carry the QP basis's band labels and the SC finalize drops them, so
    # sigma_diag.dat omits sigC/sigXC (named in its header), never a NaN or
    # the zero static COH column.
    c_omitted = results.use_ppm and results.sigma_c_diag_at_dft_ry is None
    if c_omitted:
        log.debug("  sigma_diag.dat: sigC/sigXC omitted: an SC run's on-shell Sigma_c "
                 "has no DFT-basis Sigma_c(E_DFT)")

    # E_DFT relative to the run's ω reference (matches gw_jax convention).
    # ``results.efermi_ev`` is the canonical value computed once upstream
    # in ``dynamic_sigma.eval_sigma_c_at_dft_energies`` from the actual
    # number of occupied bands (``meta.nelec``).
    sigma_c_omega_diag_ev_irr = None
    e_dft_rel_ev_irr = None
    e_eval_ev_irr = e_eval_rel_ev_irr = None
    on_shell_irr = (None if results.sigma_c_on_shell_diag is None
                    else np.stack([_wedge_sigma_c(row)
                                   for row in results.sigma_c_on_shell_diag]))
    if on_shell_irr is None and (
            results.sigma_c_omega_diag_ev is not None and results.omega_rel_ev is not None):
        sigma_c_omega_diag_ev_irr = np.asarray(
            results.sigma_c_omega_diag_ev, dtype=np.complex128
        ).transpose(1, 0, 2)
        # k axis is 1 on the omega cube; reduce on axis 0 and put it back.
        sigma_c_omega_diag_ev_irr = _wedge_sigma_c(
            sigma_c_omega_diag_ev_irr).transpose(1, 0, 2)
    if on_shell_irr is not None or sigma_c_omega_diag_ev_irr is not None:
        if results.efermi_ev is None:
            raise ValueError(
                "write_results: results.efermi_ev required for PPM Z-factor; "
                "fill GWResults.efermi_ev from ppm_outputs.efermi_dft_ev.")
        e_dft_rel_ev_irr = e_dft_ev_irr - float(results.efermi_ev)
        # WHERE eqp1 IS LINEARIZED.  Same k subset, same band window and —
        # load-bearing — the SAME single ω reference as the line above, so
        # the two centres are positions on one axis and not two
        # conventions.  Equal to E_DFT on every one-shot path (that IS
        # where a one-shot Σ is evaluated), which the assembly detects and
        # takes the historical single-interpolation branch for.
        # ``_wedge`` and NOT the deleted ``irr_idx`` gather.  This is the
        # eqp1 linearisation centre (origin/main bf6072cd), and it is a
        # full-BZ (nk, nb) array like ``e_dft_ev_full`` two blocks up — so
        # it takes the SAME reduction, which is the whole point of this
        # commit: one named selection, applied everywhere, never an index
        # table held by the writer.
        if results.e_eval_ev is not None:
            e_eval_ev_irr = _wedge(
                np.asarray(results.e_eval_ev, dtype=np.float64))
            if e_eval_ev_irr.shape != e_dft_ev_irr.shape:
                raise ValueError(
                    "write_results: GWResults.e_eval_ev has IBZ shape "
                    f"{e_eval_ev_irr.shape} against E_DFT {e_dft_ev_irr.shape} "
                    "— the energies Sigma was evaluated at must be on the "
                    "driver's tagged result k-set and the sigma band window.")
            e_eval_rel_ev_irr = e_eval_ev_irr - float(results.efermi_ev)

    # Assemble FIRST.  This object is the one producer of the exact H/X,
    # C(E_DFT) and Z that live output used.  A dynamic call supplies no
    # independent C(E_DFT): both it and Z come from the on-shell operand.
    assembly = assemble_eqp(
        kpoints_irr_frac=kpts_irr,
        band_offset=results.band_start,
        e_dft_ev=e_dft_ev_irr,
        kin_ion_diag_ev=kin_ion_diag_ev,
        hartree_diag_ev=hartree_diag_ev,
        hartree_scalar_diag_ev=hartree_scalar_diag_ev,
        hartree_transverse_diag_ev=hartree_transverse_diag_ev,
        sigma_x_diag_ev=sigma_x_diag_ev,
        # An SC dynamic run's assembly (no on-shell operand) only runs the
        # mean-field gate: its eqp pair is the SC spectrum, written elsewhere.
        sigma_c_at_dft_diag_ev=(
            None if (sigma_c_omega_diag_ev_irr is not None or on_shell_irr is not None)
            else (_wedge_sigma_c(corr_out) if results.use_ppm else _wedge(corr_out))),
        sigma_c_omega_diag_ev=sigma_c_omega_diag_ev_irr,
        sigma_c_on_shell=on_shell_irr,
        omega_rel_ev=(None if sigma_c_omega_diag_ev_irr is None else results.omega_rel_ev),
        e_dft_rel_ev=e_dft_rel_ev_irr,
        e_eval_ev=e_eval_ev_irr,
        e_eval_rel_ev=e_eval_rel_ev_irr,
        dE_ev=eqp_dE_ev,
        nspin=1,
        print_fn=print_fn,
    )

    # ── THE RAW (NO BAND TAIL) TWIN ───────────────────────────────────────
    # One-shot runs with band extrapolation carry the raw on-shell operand
    # from the same Σ evaluation (the band sum at N, before the tail fit).
    # The SAME assembler on the SAME operands, so sigma_diag.dat's
    # eqp0_raw/eqp1_raw columns equal an extrapolation-off run's
    # eqp0.dat/eqp1.dat.  The eqp files themselves carry the tail.
    raw_assembly = None
    sigma_c_raw_kn_ev = None
    if results.sigma_c_on_shell_diag_raw is not None and on_shell_irr is not None:
        from .eqp_bgw import ON_SHELL_AT_DFT
        raw_irr = np.stack([_wedge_sigma_c(row)
                            for row in results.sigma_c_on_shell_diag_raw])
        raw_assembly = assemble_eqp(
            kpoints_irr_frac=kpts_irr,
            band_offset=results.band_start,
            e_dft_ev=e_dft_ev_irr,
            kin_ion_diag_ev=kin_ion_diag_ev,
            hartree_diag_ev=hartree_diag_ev,
            hartree_scalar_diag_ev=hartree_scalar_diag_ev,
            hartree_transverse_diag_ev=hartree_transverse_diag_ev,
            sigma_x_diag_ev=sigma_x_diag_ev,
            sigma_c_on_shell=raw_irr,
            e_dft_rel_ev=e_dft_rel_ev_irr,
            e_eval_ev=e_eval_ev_irr,
            e_eval_rel_ev=e_eval_rel_ev_irr,
            nspin=1,
            print_fn=lambda *args, **kwargs: None,
        )
        sigma_c_raw_kn_ev = raw_irr[ON_SHELL_AT_DFT]
    elif (results.sigma_c_omega_diag_raw_ev is not None
            and sigma_c_omega_diag_ev_irr is not None):
        raw_omega_irr = _wedge_sigma_c(np.asarray(
            results.sigma_c_omega_diag_raw_ev, dtype=np.complex128
        ).transpose(1, 0, 2)).transpose(1, 0, 2)
        raw_assembly = assemble_eqp(
            kpoints_irr_frac=kpts_irr,
            band_offset=results.band_start,
            e_dft_ev=e_dft_ev_irr,
            kin_ion_diag_ev=kin_ion_diag_ev,
            hartree_diag_ev=hartree_diag_ev,
            hartree_scalar_diag_ev=hartree_scalar_diag_ev,
            hartree_transverse_diag_ev=hartree_transverse_diag_ev,
            sigma_x_diag_ev=sigma_x_diag_ev,
            sigma_c_omega_diag_ev=raw_omega_irr,
            omega_rel_ev=results.omega_rel_ev,
            e_dft_rel_ev=e_dft_rel_ev_irr,
            e_eval_ev=e_eval_ev_irr,
            e_eval_rel_ev=e_eval_rel_ev_irr,
            dE_ev=eqp_dE_ev,
            nspin=1,
            print_fn=lambda *args, **kwargs: None,
        )
        sigma_c_raw_kn_ev = (
            _wedge_sigma_c(results.sigma_c_diag_at_dft_raw_ry) * r2e)

    import time as _time
    _t_txt = _time.perf_counter()
    write_sigma_to_file(
        _wedge(sx_out),
        sigma_diag_file,
        star_spread_ev=_star_spread_ev,
        star_spread_per_band_ev=_spread_per_band,
        star_spread_multiplet_ev=_spread_multiplet,
        n_star_members=_nstar,
        sigma_coh_kij_eV=(
            None if c_omitted
            else (_wedge_sigma_c(corr_out) if results.use_ppm else _wedge(corr_out))
        ),
        omitted_note=("sigC, sigXC: an SC run's on-shell Sigma_c has no DFT-basis "
                      "Sigma_c(E_DFT)" if c_omitted else None),
        hartree_kij_eV=_wedge(sig_h_out),
        energies_dft_ev=(
            r2e * _wedge(np.asarray(results.E_dft_ry, dtype=np.float64))),
        kpoints_crys=kpts_irr,
        sx_label="sigX" if results.use_ppm else "sigSX",
        corr_label="sigC" if results.use_ppm else "sigCOH",
        total_label="sigXC" if results.use_ppm else "sigTOT",
        hartree_label=(
            "Hdir" if results.h_transverse is not None else "VH"),
        # The sector columns close against sigXC; an SC run writes no sigXC
        # (c_omitted), and its per-map sectors are in sigma_lorentz_iter*.h5.
        sigma_lorentz_skn_eV=(
            None if results.sigma_lorentz_diag_skn_ry is None or c_omitted
            else r2e * _wedge_sectors(results.sigma_lorentz_diag_skn_ry)),
        sigma_c_odd_kn_eV=(
            None if results.sigma_c_odd_diag_at_dft_ry is None
            else r2e * _wedge_sigma_c(results.sigma_c_odd_diag_at_dft_ry)),
        # Z, the eqp1 stencil, only where eqp1 was linearized at E_DFT.
        z_factor_kn=(None if assembly.e_eval_ev is not None
                     else assembly.z_factor),
        z_note=("1/(1 - dRe sigC/dw) from the exact on-shell derivative at "
                "E_DFT" if assembly.sigma_c_on_shell is not None
                else "the eqp1 central difference at E_DFT"),
        sigma_c_raw_kn_eV=sigma_c_raw_kn_ev,
        eqp_raw_kn_eV=(None if raw_assembly is None else
                       (raw_assembly.eqp0_ev, raw_assembly.eqp1_ev)),
    )

    # ``sigma_mnk.h5``'s full operators intentionally remain raw: changing
    # their diagonals in place would alter QSGW/SC semantics.  Persist only
    # the completed EqpAssembly through the format owner, never a parallel set
    # of pre-assembly operand arguments.
    # SC runs carry none: their eqp pair is the SC spectrum, not this
    # fixed-DFT-state diagonal, so nothing may reassemble it from the file.
    if results.sigma_omega_h5_path is not None and not results.self_consistent:
        from file_io import append_eqp_assembly_receipt_h5
        # The receipt's k rows are resolved here, not in the format owner.
        # The assembly is on the file wedge because ``_wedge`` put it there;
        # the cube is on the star wedge, and the two differ in length
        # wherever nk_red != n_orbits (gnppm_debug: 9 and 5).  Same
        # reduction, applied to an index vector, as for ``kpts_irr`` above.
        append_eqp_assembly_receipt_h5(
            results.sigma_omega_h5_path,
            assembly=assembly,
            file_wedge_full_bz_rows=np.asarray(
                reduce_full_bz_to_file_wedge(
                    file_sym, np.arange(
                        int(np.shape(sym.unfolded_kpts)[0]),
                        dtype=np.int64))),
            degeneracy_policy=degeneracy_policy,
            degeneracy_tol_ry=degeneracy_tol_ry,
            print_fn=print_fn,
        )

    # SC runs: the eqp pair is the accepted map's spectrum, already written
    # by the SC driver; the diagonal assembly stays a sigma_diag/receipt fact.
    if not results.self_consistent:
        assembly.write(eqp0_path=eqp0_file, eqp1_path=eqp1_file)

    # ── eqp_g0w0.dat (PPM non-SC only) — explicit Re/Im of H₀+Σ_xc(E_DFT) ──
    g0w0_path = None
    if (
        not results.self_consistent
        and results.sigma_xc_at_dft_ev is not None
    ):
        # Same live G-space H0 operator used by the eqp writer.
        h0_diag = (
            np.real(_kin_ion_diag_ry(results)) * r2e
            + np.real(_result_matrix_diag(results, "sig_h")) * r2e)
        g0w0_path = os.path.join(input_dir, "eqp_g0w0.dat")
        # The wedge, like every other text file here.  Its one former
        # full-BZ consumer was the out-of-tree ``make_eqp_htformat.py``,
        # which existed to PRE-UNFOLD this file for htransform; htransform
        # now reads the wedge ``eqp1.dat`` and unfolds through the
        # symmetry service, so that converter has no job left.
        write_eqp_g0w0(
            g0w0_path,
            _wedge(results.E_dft_ry * r2e),
            _wedge(h0_diag + results.sigma_xc_at_dft_ev),
            kpoints_crys=kpts_irr,
        )
        log.debug(f"  G0W0 diag (E_DFT):     {g0w0_path}")

    from common.log import message as _log_msg
    from common.production_report import emit_file_written
    _cand_txt = (
        (sigma_diag_file,) if results.self_consistent
        else (eqp0_file, eqp1_file, g0w0_path, sigma_diag_file)
    )
    _written_txt = [p for p in _cand_txt if p and os.path.isfile(p)]
    if _written_txt:
        _txt_bytes = sum(os.path.getsize(p) for p in _written_txt)
        _txt_details: list[tuple[str, str]] = []
        if results.self_consistent:
            _txt_details.append(("note", "eqp0.dat / eqp1.dat written by SC accepted map"))
        _z = getattr(assembly, "z_factor", None)
        if _z is not None and not results.self_consistent:
            _z_arr = np.asarray(_z, dtype=np.float64)
            _zf = _z_arr[np.isfinite(_z_arr)]
            if _zf.size:
                _n_out = int(np.count_nonzero((_zf <= 0.0) | (_zf > 1.0)))
                _out_s = f" ({_n_out} outside (0, 1])" if _n_out else ""
                _txt_details.append((
                    "Z factors",
                    f"[{float(_zf.min()):.2f}, {float(_zf.max()):.2f}] "
                    f"across {_zf.size} states{_out_s}",
                ))
                if _n_out > 0:
                    log.warning(
                        f"{_n_out}/{_zf.size} states have quasiparticle Z outside (0, 1]",
                        extra=_log_msg(
                            "z_factor_outside_unit_interval", kind="NOTE",
                            found=("Z range", f"[{float(_zf.min()):.2f}, {float(_zf.max()):.2f}]"),
                        ),
                    )
        if _star_spread_ev is not None and _nstar:
            _sp_mev = float(_star_spread_ev) * 1e3
            _mp_s = ""
            if _spread_multiplet is not None and np.isfinite(float(np.max(_spread_multiplet))):
                _mp_s = f" (multiplet {float(np.max(_spread_multiplet)) * 1e3:.2f} meV)"
            _txt_details.append((
                "star spread",
                f"{_sp_mev:.2f} meV{_mp_s} across {int(_nstar)} k-stars",
            ))
        emit_file_written(
            ", ".join(os.path.basename(p) for p in _written_txt),
            os.path.abspath(input_dir) + os.sep,
            size_bytes=_txt_bytes,
            elapsed_s=_time.perf_counter() - _t_txt,
            details=_txt_details,
        )

    # ── qp_wfn_rotations.h5 — QP eigenvectors ─────────────────────────────
    if write_qp_rotations:
        _t_rot = _time.perf_counter()
        # No unstamped arm: the caller must pass the resolved solver, so a
        # rotations artifact written here always names the solver.
        from .gw_config import qp_solver_semantics
        semantics = qp_solver_semantics(qp_solver)
        provenance = {
            "qp_solver": getattr(qp_solver, "value", qp_solver),
            "qp_energy_definition": semantics.energy_definition,
            "sigma_eval_provenance": (
                semantics.sigma_evaluation_provenance),
        }
        nkx, nky, nkz = kgrid
        # The service owns the (irr_idx_k, sym_idx_k, n_sym_spatial) triple
        # — ``n_sym_spatial`` from ``sym_mats_k``, not from the WFN header,
        # which is the derivation the unfold side conjugates by.
        from ffi import _services as _svc
        _svc.ensure_on_path()
        import symmetry_maps as _sm
        rotation_U = np.asarray(results.U_qp)
        rotation_E = np.asarray(results.E_qp_ry)
        if results.sigma_kset == SIGMA_KSET_STAR_WEDGE:
            # This artifact intentionally stores the full BZ.  Expand the
            # paired E/U only at its serialization boundary; the retained SC
            # result remains on the loop k-set.
            rotation_U = np.asarray(
                _sm.unfold_star_wedge_to_full_bz(sym, rotation_U))
            rotation_E = np.asarray(
                _sm.unfold_star_wedge_to_full_bz(sym, rotation_E))
        _rot_path = os.path.join(input_dir, "qp_wfn_rotations.h5")
        write_qp_rotations_h5(
            _rot_path,
            U_mnk=rotation_U,
            E_qp_nk=rotation_E / 2.0,  # Ry → Hartree
            band_start=results.band_start,
            band_stop=results.band_stop,
            kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
            nkx=nkx, nky=nky, nkz=nkz,
            kpoints_reduced=kpts_irr,
            kirr_to_kfull=np.asarray(wfn.symmetry().kirr_fullids, dtype=np.int32),
            k_storage=str(qp_rotations_k_storage),
            star_tables=_sm.star_tables_of(wfn.symmetry()),
            source_wfn=wfn,
            print_fn=print_fn,
            **provenance,
        )
        _u_sh = " x ".join(str(int(d)) for d in np.shape(rotation_U))
        _e_sh = " x ".join(str(int(d)) for d in np.shape(rotation_E))
        emit_file_written(
            "qp_wfn_rotations.h5",
            os.path.abspath(_rot_path),
            elapsed_s=_time.perf_counter() - _t_rot,
            dims=f"U_mnk ({_u_sh}), E_qp ({_e_sh})",
        )

    # ── Status summary ────────────────────────────────────────────────────
    log.debug(f"\n  Sigma diag:   {sigma_diag_file}")
    log.debug(f"  BGW eqp0:     {eqp0_file}")
    log.debug(f"  BGW eqp1:     {eqp1_file}")
    if raw_assembly is not None:
        log.debug("  raw columns:  sigC_raw, eqp0_raw, eqp1_raw in "
                 f"{sigma_diag_file} (no band tail; BGW-comparable)")
    if results.sigma_omega_h5_path:
        log.debug(f"  Sigma(ω):     {results.sigma_omega_h5_path}")
    if results.tensors_filename:
        log.debug(f"  Restart:      {results.tensors_filename}")
    log.debug("")


def write_oneshot_sigma_lorentz(config, input_dir, sigma_result, sym, band_slices,
                                print_fn):
    """Write a bispinor one-shot's sector matrices (``sigma_lorentz_debug_output``).

    The SC maps' file format (``file_io.sigma_output.write_sc_sigma_lorentz_h5``):
    ``sigma_lorentz_skij_ev`` ``(3, nk, nb, nb)`` complex eV, sectors CC,
    CT+TC, TT, on the full BZ (``kpoints_crys`` = ``sym.unfolded_kpts``), in the
    DFT basis, so ``U_dft_to_qp_kij`` is the identity, ``call_index`` 0 and
    ``role`` ``one_shot``.  On ``bispinor_gw = bare_transverse`` the TT sector
    is Sigma^B itself.  Collective (the gather; every rank calls it), rank 0
    writes.  Off the key, on a two-component run, or on a route that forms no
    sector matrices, nothing is written.

    Returns
    -------
    str or None
        The path written, ``<input_dir>/sigma_lorentz_oneshot.h5``.
    """
    if not (config.bispinor and config.debug.sigma_lorentz_debug_output):
        return None
    parts_ry = sigma_result.sigma_lorentz_skij_ry
    if parts_ry is None:
        print_fn("  sigma_lorentz_debug_output: this route forms no sector "
                 "matrices; nothing written")
        return None
    if sigma_result.kset != SIGMA_KSET_FULL_BZ:
        raise ValueError(
            "GATE oneshot_sigma_lorentz_kset: a one-shot's sector matrices "
            f"are on the full BZ; got kset {sigma_result.kset!r}")
    from common.collectives import gather_to_host
    from file_io.sigma_output import write_sc_sigma_lorentz_h5
    import time as _time
    from common.production_report import emit_file_written
    _t_lor = _time.perf_counter()
    parts = np.asarray(gather_to_host(parts_ry)) * RYD_TO_EV
    nk, nb = int(parts.shape[1]), int(parts.shape[-1])
    rotation = np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb))
    path = os.path.join(input_dir, "sigma_lorentz_oneshot.h5")
    write_sc_sigma_lorentz_h5(
        path, parts, rotation, np.asarray(sym.unfolded_kpts), call_index=0,
        role="one_shot", kset=sigma_result.kset,
        band_start_1based=int(band_slices.b0) + 1, basis="dft")
    emit_file_written(
        "sigma_lorentz_oneshot.h5",
        os.path.abspath(path),
        elapsed_s=_time.perf_counter() - _t_lor,
        dims=f"3 sectors (CC, CT+TC, TT) x {nk} k x {nb}x{nb} bands",
    )
    return path
