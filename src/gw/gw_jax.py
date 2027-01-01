"""GWJAX — the LORRAX GW driver.

``main()`` is the physics scaffold.  Each line below is one stage call
in this file, in execution order:

    ζ, V, ψ         = prepare_isdf_and_wavefunctions(...)  # ISDF basis + bare Coulomb   (gw_init)
    quad            = build_static_quadrature(E_nk)        # minimax τ-axis, solved on
                                                           #   G's spectral range        (minimax_screening)
    {W(ω)}          = compute_screening(ψ, V, requests)    # χ₀(G(τ)) → per-q Dyson
                                                           #   solves, one W per (ω,
                                                           #   role) the Σ scheme asks   (screening)
    Σ_xc(ω), V_H    = compute_sigma_xc(ψ, V, {W})          # Σ_x ⊕ Σ_c [PPM fit +
                                                           #   4-branch τ-integration]
                                                           #   ⊕ q→0 head channel        (sigma_dispatch)
    Σ_total         = solve_qp(Σ) | run_sc_driver(...)     # update_H per qp_solver      (qsgw_utils, sc_iteration)
    E_qp, U_qp      = eigh(kin_ion + Σ_total)
	eqp0/eqp1/σ.dat = write_results(...)            # writers, debug tables       (gw_output)

Two orthogonal config axes pivot the flow: ``compute_mode`` — the
self-energy ansatz (``x_only`` / ``cohsex`` / ``gn_ppm`` / ``hl_ppm`` /
``tangential`` / ``cd``) — and ``qp_solver`` — how QP energies are extracted
from Σ (``one_shot_dft`` / ``self_consistent``).  The
self-consistent path iterates the same ``compute_sigma_xc`` dispatch;
iteration 1 reproduces the one-shot result exactly (gated by
``tests/test_invariance_gates.py::test_sc_iteration1_equals_one_shot``).

Deliberate physics absences (do not "fix" these): G(τ) is never
materialized — it exists only as ψψ*-phases inside the χ₀/Σ kernels;
the q→0 Coulomb head is a scalar channel threaded through every stage,
not a stage; W is evaluated at exactly the two frequencies {0, iω_p} a
one-pole model is determined by.  See ``docs/theory/physics.md``.
"""
from __future__ import annotations

import argparse
import contextlib


def build_parser() -> argparse.ArgumentParser:
	"""The CLI.  ABOVE the startup call so ``--help`` can reach it.

	Needs nothing but ``argparse``, which is what makes the seam below
	possible; see :mod:`runtime.cli_seam`.
	"""
	argp = argparse.ArgumentParser(
		allow_abbrev=False,
		description=(
			"LORRAX GW driver — X-only / COHSEX / GN-PPM / HL-PPM / tangential / CD "
			"self-energy, one-shot or self-consistent (see "
			"gw_config.ComputeMode / QPSolver)."))
	argp.add_argument(
		"-i",
		"--input",
		required=True,
		help="Input file",
	)
	return argp


if __name__ == "__main__":
	# Argv is answered before any runtime exists — runtime/cli_seam.py.
	from runtime.cli_seam import refuse_bad_argv
	refuse_bad_argv(build_parser())

from runtime import (
	debug_print, debug_print_enabled, initialize_communicator_stack, rank0_print,
	release_stage_caches,
)

import gc
import os
import time
import warnings
from functools import partial

from common import RYD_TO_EV
from common.log import get_logger, message
import common.timing as timing
from runtime.run_session import RunStreams
from . import quadrature_log

log = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False

if TYPE_CHECKING:
	from typing import Any
	_LAZY: Any = None
	np = jax = jnp = _LAZY
	load_kin_ion_submatrix = load_centroid_basis = _LAZY
	WfnLoader = get_enk_bandrange = _LAZY
	ComputeMode = HeadCorrection = LorraxConfig = QPSolver = _LAZY
	ScreeningDiagrams = coerce_screening_diagrams = _LAZY
	incumbent_bispinor_head_record = packed_bare_transverse_route = _LAZY
	packed_photon_replaces_charge_sigma = packed_photon_screens_current = _LAZY
	refuse_unimplemented_compute_mode = uses_dynamic_packed_photon_route = _LAZY
	folds_scalar_head = uses_direct_bispinor_tangential_head = _LAZY
	uses_full_bispinor_tangential = uses_bare_transverse_tangential = _LAZY
	uses_static_photon_response = infer_material_class = _LAZY
	resolve_mpa_sampling_alpha = resolve_optical_config = _LAZY
	require_deck_keys = validate_material_inputs = _LAZY
	prepare_isdf_and_wavefunctions = prepare_band_metadata = _LAZY
	zeta_fit_band_ranges = build_bgw_v_grid_fn = build_static_quadrature = _LAZY
	solve_oneshot_occupations = compute_screening_model = _LAZY
	driver_persists_w0 = screening_requests_for = _LAZY
	SIGMA_KSET_FULL_BZ = SIGMA_KSET_STAR_WEDGE = compute_sigma_xc = _LAZY
	sigma_result_on_kset = validate_band_extrapolation = _LAZY
	solve_qp = extract_sigma_diag_logical = average_within_degenerate_sets = _LAZY
	HeadResolver = compute_static_head_terms_from_sample = _LAZY
	format_head_sample_diagnostics = format_static_head_diagnostics = _LAZY
	EQP0_FILE_ROLE = EQP1_FILE_ROLE = QP_ROTATIONS_FILE_ROLE = _LAZY
	QP_WFN_FILE_ROLE = GWProductionReport = head_detail = _LAZY
	log_stage_row = v_q_detail = w_roles_detail = _LAZY
	GWResults = print_system_summary = write_freq_debug = _LAZY
	write_qp_wfn_oneshot = write_oneshot_sigma_lorentz = _LAZY
	write_qsgw_qp_ladders = write_results = _LAZY


def _load_deps():
	global _DEPS_LOADED
	if _DEPS_LOADED:
		return
	import numpy as np
	import jax
	import jax.numpy as jnp
	from file_io import (
	    load_kin_ion_submatrix, load_centroid_basis,
	)
	from wfn_loader import WfnLoader
	from common.wfn_transforms import get_enk_bandrange
	from .gw_config import (
		ComputeMode, HeadCorrection, LorraxConfig, QPSolver,
		ScreeningDiagrams, coerce_screening_diagrams, incumbent_bispinor_head_record,
		packed_bare_transverse_route,
		packed_photon_replaces_charge_sigma, packed_photon_screens_current,
		refuse_unimplemented_compute_mode, uses_dynamic_packed_photon_route,
		folds_scalar_head, uses_direct_bispinor_tangential_head,
		uses_full_bispinor_tangential, uses_bare_transverse_tangential,
		uses_static_photon_response,
		infer_material_class, resolve_mpa_sampling_alpha, resolve_optical_config,
		require_deck_keys, validate_material_inputs,
	)
	from .gw_init import (prepare_isdf_and_wavefunctions,
	                      prepare_band_metadata, zeta_fit_band_ranges)
	from .compute_vcoul import build_bgw_v_grid_fn
	from .minimax_screening import build_static_quadrature
	from .efermi import solve_oneshot_occupations
	from .screening import (
		compute_screening_model, driver_persists_w0, screening_requests_for,
	)
	from .sigma_dispatch import (
		SIGMA_KSET_FULL_BZ, SIGMA_KSET_STAR_WEDGE, compute_sigma_xc,
		sigma_result_on_kset, validate_band_extrapolation,
	)
	from .qsgw_utils import solve_qp
	from .dynamic_sigma import extract_sigma_diag_logical
	from .degen_average import average_within_degenerate_sets
	from .head_correction import (
		HeadResolver,
		compute_static_head_terms_from_sample,
		format_head_sample_diagnostics,
		format_static_head_diagnostics,
	)
	from .production_report import (
		EQP0_FILE_ROLE,
		EQP1_FILE_ROLE,
		QP_ROTATIONS_FILE_ROLE,
		QP_WFN_FILE_ROLE,
		GWProductionReport,
		head_detail,
		log_stage_row,
		v_q_detail,
		w_roles_detail,
	)
	from .gw_output import (
		GWResults,
		print_system_summary,
		write_freq_debug,
		write_qp_wfn_oneshot,
		write_oneshot_sigma_lorentz,
		write_qsgw_qp_ladders,
		write_results,
	)
	for _k, _v in locals().items():
		if not _k.startswith("_"):
			globals().setdefault(_k, _v)
	_DEPS_LOADED = True


def _ensure_runtime():
	global RUNTIME
	if RUNTIME is None:
		RUNTIME = initialize_communicator_stack(print_fn=debug_print)
	_load_deps()
	return RUNTIME


def __getattr__(name: str):
	if not _DEPS_LOADED and not name.startswith("__"):
		_load_deps()
		if name in globals():
			return globals()[name]
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def _stage_count(qp_solver, mode=None) -> int:
	"""How many manual stages the main log numbers: 3 for QSGW or bare-exchange
	``x_only``, and 4 (ISDF, Screening, Self-energy, QP bands) otherwise."""
	if qp_solver is QPSolver.SELF_CONSISTENT:
		return 3
	if mode is ComputeMode.X_ONLY:
		return 3
	return 4


def _manual_stage(index, total, title, *, name):
	"""One ``[index/total] title`` stage of the main log (``timing.manual_stage``),
	which is also the timing section ``name`` the TIMING table reads."""
	return timing.manual_stage(index, total, title, name=name)


class _GWStages:
	"""The main log's stages after ISDF, each opened by the helper that starts it
	and closed by the next one (or by leaving the ``with``, an exception included).

	A stage is opened only between top-level sections, so the timing stack
	stays nested; ``result`` sets the open stage's ``=>`` text.
	"""

	def __init__(self, qp_solver, mode=None):
		self.total = _stage_count(qp_solver, mode)
		self.one_shot = qp_solver is not QPSolver.SELF_CONSISTENT
		self.x_only = self.one_shot and (mode is ComputeMode.X_ONLY)
		self._stack = None
		self.current = None

	def open(self, index, title, *, name):
		self.close()
		self._stack = contextlib.ExitStack()
		self.current = self._stack.enter_context(
			_manual_stage(index, self.total, title, name=name))
		return self.current

	def result(self, text):
		if self.current is not None:
			self.current.result(text)

	def close(self, *exc_info):
		stack, self._stack, self.current = self._stack, None, None
		if stack is not None:
			stack.__exit__(*(exc_info or (None, None, None)))

	def __enter__(self):
		return self

	def __exit__(self, *exc_info):
		try:
			self.close(*exc_info)
		finally:
			from .restart_q_storage import clear_bare_lr_channels
			clear_bare_lr_channels()
		return False


def _setup_runtime(mesh_xy=None, *, print0=None) -> None:
	"""Pre-init MPI for the one parallel-HDF5 transport.

	**phdf5 ``MPI_Init_thread``**: when the slab-IO backend is the phdf5
	FFI, eagerly enter ``MPI_THREAD_MULTIPLE`` so the first collective
	``H5Fcreate`` (in ``zeta_fit_chunked``) doesn't pay the ~400 ms
	MPI_Init cost on the critical path. A bring-up failure refuses the run.

	This is what is LEFT of the old driver-local runtime setup. Everything
	else it used to do — the JAX persistent compile cache in particular —
	moved into ``runtime.initialize_communicator_stack`` at the top of this
	module. Transport selection no longer depends on parsed configuration.
	"""
	# Unconditional MPI_Init_thread bring-up for the single phdf5 transport;
	# never swallow failures (singleton MPI silently produces corrupt outputs).
	from ffi.common.ffi_loader import phdf5_init_mpi
	try:
		phdf5_init_mpi()
	except Exception as exc:
		raise RuntimeError(
			f"the phdf5 FFI's MPI bring-up ({type(exc).__name__}: {exc}) "
			f"FAILED.  Every parallel write in this run goes through that "
			f"MPI.  Usual cause: the launcher's PMI flavour does not match "
			f"the MPI library -- on Perlmutter/Shifter launch with "
			f"`srun --mpi=cray_shasta` (pmi2 and pmix both yield singleton "
			f"MPI, where every rank sees world_size==1 and independent "
			f"writes still produce a plausible file).  There is no "
			f"non-parallel writer to fall back to and that is deliberate; "
			f"see docs/architecture/slab_io.md."
		) from exc
	if print0 is not None:
		from file_io.hdf5_owner import probe as _hdf5_probe
		_hdf5_probe("startup", print_fn=print0)
	if mesh_xy is not None:
		try:
			from ffi.fft import stage_rtc_headers
			stage_rtc_headers(mesh_xy)
		except Exception as exc:  # noqa: BLE001
			log.debug("RTC header staging skipped: %s", exc)


def _compute_static_head(
		head_resolver, meta, do_screened, *,
		require_screened=True, occupation_state=None):
	"""Resolve the q→0 head sample and its exact band-diagonal Σ terms.

	Used by every mode: the bare-X head piece applies to static and
	dynamic Σ alike (the SX/COH pieces additionally apply when screened).
	"""
	head = (head_resolver.at(0.0 + 0.0j) if require_screened
	        else head_resolver.bare_vc0() if hasattr(head_resolver, "bare_vc0")
	        else head_resolver.direct_at(0.0 + 0.0j))
	log.debug(format_head_sample_diagnostics(
		head, include_screened=bool(do_screened and require_screened)))
	occ_mask = (np.arange(meta.nb_sigma, dtype=np.int32) < meta.nelec
	            if occupation_state is None else
	            np.asarray(occupation_state.f_kn)[:, :meta.nb_sigma])
	terms = compute_static_head_terms_from_sample(
		head, occ=occ_mask, cell_volume=meta.cell_volume, nk_tot=meta.nk_tot)
	log.debug(format_static_head_diagnostics(terms))
	return terms




def _open_production_report(args):
    """Produce the resolved configuration and its scientific report."""
    _ensure_runtime()
    _config_provenance = []
    def _config_print(*values, sep=" ", **kwargs):
        text = sep.join(str(value) for value in values)
        log.debug(text)
        if "[config provenance]" in text:
            _config_provenance.append(text)
    print0 = _config_print
    config = LorraxConfig.from_input_file(args.input, print_fn=print0)
    _req_keys = (
        ("number_bands", "band_request")
        if bool(getattr(config, "do_preprocessing", False))
        else ("number_bands", "band_request", "centroids_file")
    )
    require_deck_keys(config.raw_input_keys, *_req_keys)
    # The bispinor carrier travels with every output file (text headers and
    # sigma_mnk.h5); the restart bundle stamps it on its own.
    from common.four_current_model import PAULI_FOUR_CURRENT_REPRESENTATION
    from common.provenance import set_run_provenance
    # The transverse terms the deck selected (bispinor_transverse_*) and the
    # one diagnostic switch (common.bispinor_diag, refused on a
    # two-component run) are stamped beside the carrier; None drops a field.
    from common import bispinor_diag
    from .gw_config import band_tail_stamp, bispinor_transverse_terms_stamp
    bispinor_diag.refuse_on_two_component(bispinor=bool(config.bispinor))
    # Which W built Sigma, when it is not the default RPA series, and whether the bands
    # above number_bands are in it: every eqp header and sigma_mnk.h5 of such a run says
    # so (the default outputs are unchanged).
    _diagrams = config.screening.diagrams
    set_run_provenance(
        four_current_carrier=(
            PAULI_FOUR_CURRENT_REPRESENTATION if config.bispinor else None),
        bispinor_transverse_terms=bispinor_transverse_terms_stamp(config),
        bispinor_diag=bispinor_diag.active_switches(),
        screening_diagrams=(
            _diagrams.value if (config.compute_mode.needs_screening
                                and _diagrams is not ScreeningDiagrams.W_RPA)
            else None),
        band_tail=band_tail_stamp(config))
    input_dir = config.input_dir
    qp_solver = config.qp_solver     # how QP energies are extracted from Σ
    mode = config.compute_mode       # the self-energy ansatz
    report = GWProductionReport(
        config.paths.report_file, runtime=RUNTIME,
        debug=debug_print_enabled(), stdout=rank0_print)
    # The report path comes from the deck, so the report opens here and its
    # streams beside it: the handler setup every RunSession uses.
    streams = RunStreams(RUNTIME, debug=debug_print_enabled(), report=report).open()
    print0 = report.legacy_print
    timing.set_memory_sink(report.progress)
    report.begin(input_file=args.input)
    refuse_unimplemented_compute_mode(mode, context="the LORRAX GW driver")
    validate_band_extrapolation(config, mode)
    do_screened = mode.needs_screening
    return (config, input_dir, qp_solver, mode, report, streams, print0, _config_provenance, do_screened)


def _report_head_and_photon_policy(config, report):
    """Report the resolved head and photon policies."""
    direct_photon = uses_direct_bispinor_tangential_head(config)
    log.debug(
        f"  Head policy: head_correction={config.head.correction.value}; "
        f"screening_diagrams={config.screening.diagrams.value}; "
        f"direct diagnostic source={config.head.wcoul0_source}. "
        + ({
            HeadCorrection.FULL: (
                "bare Coulomb head" if config.compute_mode is ComputeMode.X_ONLY
                else "first-order direct four-current Gamma head; no "
                "local-field fold on the four-current bank" if direct_photon
                else "macroscopic W, local fields exactly once"),
            HeadCorrection.OFF: "no special Gamma-cell contribution",
        }[config.head.correction]))
    if config.bispinor:
        _bispinor_note = {
            "full_static_cohsex": (
                " (packed no-pair 4x4 static response with the Gamma-cell "
                "completion: bare <D> into V, charge S00/wing head into W, "
                "Hall CT/TC from static_gauge_hall_file when present)"
                if config.head.correction is HeadCorrection.FULL else
                " (packed no-pair 4x4 static response; DEBUG: Gamma-cell "
                "head disabled by head_correction=off)"),
        }.get(config.bispinor_gw.value, "")
        log.debug(
            f"  Bispinor GW policy: bispinor_gw={config.bispinor_gw.value}"
            f"{_bispinor_note}")
        # Photon route & head policy now render cleanly under METHOD (never leaked
        # before RESOURCES); keep only the head_correction=off warning and DEBUG trace.
        if not uses_static_photon_response(config):
            _banner, _head_record = incumbent_bispinor_head_record(config)
            if _banner:
                log.warning(
                    "Gamma-cell head disabled by head_correction=off on the "
                    "incumbent bispinor route",
                    extra=message(
                        "bispinor_head_off",
                        lines=("no scalar <v>/W_h band-diagonal head and no "
                               "transverse q=Gamma head",
                               "a k-grid convergence / debugging setting, NOT a "
                               "production calculation"),
                        fix="head_correction = full"))
            log.debug(f"  Photon head: {_head_record}")
    if (bool(getattr(getattr(config, "screening", None), "w_band_tail", False))
            and bool(getattr(config, "write_restart_tensors", True))
            and not bool(getattr(config, "write_zeta_file", False))):
        log.warning(
            "w_band_tail = true with write_zeta = false: restart runs will not be able to "
            "rebuild the band tail without tmp/zeta.h5",
            extra=message(
                "w_band_tail_restart_zeta",
                found=("write_zeta", "false while w_band_tail = true and write_restart_tensors = true"),
                needs="tmp/zeta.h5 for any later restart = true run with w_band_tail = true",
                fix="set write_zeta = true (INI: write_zeta_file = true) if you plan to restart"))


def _derive_zeta_prewarm_specs(
    mesh_xy, wfn, config, sym, *, include_plane: bool = True, include_fourier_pair: bool = True,
):
    """Derive exact route-G mode-10 plane_spec and adj_plane_fft fourier_pair at WFN open.

    CUDA-only (returns ``(None, None)`` immediately on ROCm/CPU, restart runs, or 0-D boxes).
    Matches ``isdf_fitting.fit_zeta_to_h5`` + ``zeta_mubatch.make_route_g_kernel`` keys bit-for-bit.
    """
    _load_deps()
    if bool(getattr(config, "restart", False)) or int(getattr(config, "sys_dim", 3)) == 0:
        return None, None
    from ffi import fft as ffi_fft
    if not ffi_fft.supports_zeta_prewarm(mesh_xy):
        return None, None
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    if len(fft_grid) != 3 or min(fft_grid) < 1:
        return None, None
    from common.wfn_transforms import _plane_geometry, plane_split
    axis = int(np.argmax(fft_grid))
    _, (n_b, n_c), (b_ax, c_ax) = _plane_geometry(fft_grid, axis)

    plane_spec = None
    if include_plane:
        g_idx = np.asarray(wfn.box_index(k="full_bz"), dtype=np.int32)
        n_rtot = int(np.prod(fft_grid))
        valid = g_idx < n_rtot
        _, inp = plane_split(np.where(valid, g_idx, 0), fft_grid, axis)
        occ_rows = np.zeros(n_b, dtype=bool)
        occ_rows[inp[valid] // n_c] = True
        plane_spec = (n_b, n_c, max(1, int(np.count_nonzero(occ_rows))))

    fourier_pair = None
    if include_fourier_pair and sym is not None:
        from common.fourier_plan import gemm_crossover, native_policy
        dev_kind = str(getattr(mesh_xy.devices.flat[0], "device_kind", ""))
        n_full, _, kn_max, n_sup = gemm_crossover(dev_kind)
        restrict_gemm, _ = native_policy(dev_kind)
        possible_b = (n_b in n_full) or (restrict_gemm and n_b in n_sup)
        possible_c = (n_c in n_full) or (restrict_gemm and n_c in n_sup)
        if possible_b and possible_c:
            from symmetry_maps import bgw_integer_q_to_fractional
            from vcoul import CoulombGeometry, bare_coulomb_sphere_mask
            head_cfg = getattr(config, "head", None)
            zc_cfg = getattr(head_cfg, "zeta_cutoff", None)
            zeta_cutoff_ry = float(wfn.ecutwfc) if zc_cfg is None else float(zc_cfg)
            sigma_cfg = getattr(config, "sigma", None)
            ordered = (getattr(sigma_cfg, "w_accuracy", None) == "ordered_optical")
            q_ints = sym.kvecs_asints if ordered else sym.q_irr_kgrid_int
            q_frac = bgw_integer_q_to_fractional(
                q_ints, tuple(int(v) for v in wfn.kgrid))
            bvec_f = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
            union = None
            G_int = None
            for q0 in range(0, int(q_frac.shape[0]), 8):
                mask_ch, G_int = bare_coulomb_sphere_mask(
                    fft_grid, bvec_f, q_frac[q0:q0 + 8], zeta_cutoff_ry)
                ch_any = np.any(mask_ch, axis=0)
                union = ch_any if union is None else (union | ch_any)
            if union is not None and G_int is not None and bool(np.any(union)):
                gv = G_int[union]
                nb_occ = int(np.unique(gv[:, b_ax] % n_b).size)
                nc_occ = int(np.unique(gv[:, c_ax] % n_c).size)
                has_out_sup = (nb_occ < n_b) or (nc_occ < n_c)
                supported = bool(restrict_gemm and has_out_sup)
                b_gemm = (
                    (n_b in n_sup and nb_occ * n_b <= kn_max * n_b * n_b)
                    if supported else (n_b in n_full)
                )
                c_gemm = (
                    (n_c in n_sup and nc_occ * n_c <= kn_max * n_c * n_c)
                    if supported else (n_c in n_full)
                )
                if nb_occ > 0 and nc_occ > 0 and b_gemm and c_gemm:
                    fourier_pair = (nb_occ, n_b, nc_occ, n_c)
    return plane_spec, fourier_pair


def _prewarm_zeta_fourier_pair(mesh_xy, wfn, config, sym):
    """Best-effort re-prewarm of adj_plane_fft fused pair after sym changes (e.g. non-orbit-closed)."""
    try:
        from ffi import fft as ffi_fft
        prewarm_pair = getattr(ffi_fft, "prewarm_fourier_pair", None)
        if prewarm_pair is None:
            return
        _, fourier_pair = _derive_zeta_prewarm_specs(
            mesh_xy, wfn, config, sym, include_plane=False)
        if fourier_pair is not None:
            _mesh_sz = int(
                getattr(mesh_xy, "size", 0)
                or getattr(getattr(mesh_xy, "devices", None), "size", 1)
            )
            leader = 1 if _mesh_sz > 1 else 0
            try:
                prewarm_pair(mesh_xy, *fourier_pair, has_pre_k=True, leader_rank=leader)
            except TypeError:
                prewarm_pair(mesh_xy, *fourier_pair)
    except Exception as exc:  # noqa: BLE001
        log.debug("kconv_mathdx prewarm skipped: %s", exc)


def _prewarm_gw_kgrid(mesh_xy, wfn, config, sym=None, *, include_fourier_pair: bool = True):
    """Best-effort NVRTC k-grid + zeta prewarm right after WFN open (overlaps centroid/V_q setup)."""
    _load_deps()
    try:
        import math
        from ffi import fft as ffi_fft
        prewarm_fn = getattr(ffi_fft, "prewarm_gw_kgrid", None)
        if prewarm_fn is None:
            return
        kgrid = tuple(int(v) for v in wfn.kgrid)
        ns = 4 if config.bispinor else int(wfn.nspinor)
        b3 = (int(config.number_bands_protected)
              if config.number_bands_protected is not None
              else int(wfn.nelec) + int(config.ncond or 0))
        zeta_nb = getattr(config, "zeta_nband", None)
        if zeta_nb is not None:
            b4 = int(zeta_nb)
        else:
            p_side = math.lcm(int(mesh_xy.devices.shape[0]),
                              int(mesh_xy.devices.shape[1]))
            b4 = -(-int(config.nband) // p_side) * p_side
        complete = (b3 != b4)
        # ISDF Mode 1: in-kernel qsel (bit 4) + close_conj (bit 0) when
        # left != right, or equal_windows (bit 1, ns != 4) when left == right.
        pair_variant = (1 if complete else (2 if ns != 4 else 0)) | 16
        cm = config.compute_mode
        tangential = (cm is ComputeMode.TANGENTIAL)
        write_restart = bool(getattr(config, "write_restart_tensors", True))
        # write_restart_tensors=True triggers W0-for-BSE minimax m11f + mode=3
        # even in tangential mode.
        minimax = (
            cm in (ComputeMode.COHSEX, ComputeMode.GN_PPM,
                   ComputeMode.HL_PPM, ComputeMode.CD)
            or (tangential and write_restart)
        )
        plane_spec, fourier_pair = None, None
        try:
            plane_spec, fourier_pair = _derive_zeta_prewarm_specs(
                mesh_xy, wfn, config, sym,
                include_fourier_pair=bool(include_fourier_pair),
            )
        except Exception:  # noqa: BLE001
            plane_spec, fourier_pair = None, None
        extra_kw = {}
        if plane_spec is not None:
            extra_kw["plane_spec"] = plane_spec
        if fourier_pair is not None:
            extra_kw["fourier_pair"] = fourier_pair
        if sym is not None:
            extra_kw["include_active_gemm"] = True
            extra_kw["include_lg_project"] = bool(cm.is_dynamic)
        prewarm_fn(
            mesh_xy, kgrid, ns,
            pair_variant=pair_variant,
            minimax=minimax,
            tangential=tangential,
            include_m7=bool(cm.is_dynamic),
            **extra_kw,
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("GW kgrid prewarm skipped: %s", exc)


def _expand_q_grid_only(sym):
    """Expand q-grid tables to all physical q while preserving k-space symmetry and lazy kq maps."""
    if hasattr(sym, "expand_q_grid_only"):
        return sym.expand_q_grid_only()
    from symmetry_maps import SymMaps
    return SymMaps.expand_q_grid_only(sym)


def _emit_report_lines(report, lines) -> None:
    """Emit structured checklist lines to ``report`` (or ``log.info`` when detached)."""
    if report is not None and hasattr(report, "emit_lines"):
        report.emit_lines(lines)
        return
    for ln in lines:
        log.info(ln)


def _run_do_preprocessing_if_needed(
    config, wfn, sym, material_class, mesh_xy, report, print0,
):
    """Run inline ``interp_points`` and ``onebody.h5`` generation when ``do_preprocessing`` is active."""
    if not bool(getattr(config, "do_preprocessing", False)):
        return config
    from dataclasses import replace as _dc_replace
    from common.production_report import emit_milestone
    from file_io.paths import ONEBODY_FILENAME
    from .restart_state import DiskStatus, preprocessing_summary_checks, probe_preprocessing_state

    config_probe = config.with_band_request(wfn, lambda *a, **k: None)
    pre_plan = probe_preprocessing_state(
        config_probe, wfn=wfn, sym=sym, mesh_xy=mesh_xy, material_class=material_class,
    )

    c_path = pre_plan.resolved_interp_points_charge
    cc_path = pre_plan.resolved_interp_points_current
    ob_path = pre_plan.resolved_onebody_path
    ran_any = False
    rec_c = None
    rec_cc = None
    rec_ob = None
    _need_any = bool(
        pre_plan.need_interp_points_charge
        or pre_plan.need_interp_points_current
        or pre_plan.need_onebody_groups
    )

    if _need_any:
        with timing.section("gw_jax.preprocessing"):
            if pre_plan.need_interp_points_charge:
                from centroid.kmeans_cli import run_interp_points_in_process
                rec_c = run_interp_points_in_process(
                    input_file=config.input_file,
                    output_dir=config.input_dir,
                    wfn=wfn,
                    mesh=mesh_xy,
                    density_mode="scalar",
                )
                c_path = rec_c["path"]
                ran_any = True
                emit_milestone(
                    f"Built {os.path.basename(c_path)} ({int(rec_c['n_points'])} points)",
                    elapsed_s=float(rec_c.get("elapsed_s", 0.0)),
                )

            if pre_plan.need_interp_points_current:
                from centroid.kmeans_cli import run_interp_points_in_process
                rec_cc = run_interp_points_in_process(
                    input_file=config.input_file,
                    output_dir=config.input_dir,
                    wfn=wfn,
                    mesh=mesh_xy,
                    density_mode="current",
                )
                cc_path = rec_cc["path"]
                ran_any = True
                emit_milestone(
                    f"Built {os.path.basename(cc_path)} ({int(rec_cc['n_points'])} points)",
                    elapsed_s=float(rec_cc.get("elapsed_s", 0.0)),
                )

            if pre_plan.need_onebody_groups:
                from psp.get_onebody_mtxels import run_onebody_in_process
                all_req_groups = pre_plan.required_onebody_groups or tuple(
                    c.key.split(".", 1)[1]
                    for c in pre_plan.checks
                    if c.key.startswith("onebody.") and c.disk_status is not DiskStatus.NOT_NEEDED
                )
                # Always pass the union of already-valid groups in onebody.h5 and all
                # required/missing groups so atomic SlabIO(mode="w") rebuilds (e.g.
                # upgrading a G0W0 onebody.h5 with /kin_ion+/dipole to QSGW by adding
                # /parallel_transport) never silently truncate existing groups, while
                # respecting need_hall gating (never forcing /hall on metals, DFT+U,
                # or x_only).
                _ob_order = ("kin_ion", "dipole", "parallel_transport", "hall")
                _existing_valid = set(getattr(pre_plan, "existing_onebody_groups", ()) or ())
                if not bool(config.bispinor):
                    _existing_valid.discard("hall")
                _ob_union = tuple(
                    c for c in _ob_order
                    if c in _existing_valid or c in all_req_groups or c in pre_plan.need_onebody_groups
                )
                ob_target = (
                    pre_plan.resolved_onebody_path
                    or os.path.join(config.input_dir, ONEBODY_FILENAME)
                )
                rec_ob = run_onebody_in_process(
                    config=config_probe,
                    input_file=config.input_file,
                    out_path=ob_target,
                    wfn=wfn,
                    sym=sym,
                    mesh=mesh_xy,
                    components=_ob_union,
                    with_hall=("hall" in _ob_union),
                    sys_dim=int(config.sys_dim),
                    log_fn=print0,
                )
                ob_path = rec_ob.out_path
                ran_any = True
                emit_milestone(
                    f"Built {os.path.basename(ob_path)} ({', '.join(rec_ob.components_written)})",
                    elapsed_s=float(rec_ob.elapsed_s),
                )

    if report is not None:
        report._preprocessing_checks = preprocessing_summary_checks(
            pre_plan, charge_rec=rec_c, current_rec=rec_cc, onebody_rec=rec_ob,
        )

    if ran_any:
        release_stage_caches()

    new_paths = config.paths
    updates = {}
    if c_path:
        updates["centroids_file"] = c_path
    if cc_path:
        updates["centroids_file_current"] = cc_path
    if ob_path:
        updates["onebody_file"] = ob_path
    if updates:
        new_paths = _dc_replace(new_paths, **updates)
        config = _dc_replace(config, paths=new_paths)
    return config


def _check_core_xc(config, wfn, mesh_xy, print0) -> None:
    """``GATE kin_ion_nlcc``: refuse, before any work, a one-body file that does not fit the deck's ``nlcc``."""
    from file_io import read_kin_ion_provenance
    from file_io.commit_state import agreed_path_exists, rank0_read_payload
    from file_io.kin_ion import CORE_XC_ATTR, CORE_XC_INCLUDED, CORE_XC_NOT_AVAILABLE, core_xc_mismatch
    path = config.paths.kin_ion_file
    if not (path and agreed_path_exists(path, mesh=mesh_xy)):
        return          # the start-of-run report refuses a missing file

    def elements() -> list[str]:
        from psp.pseudos import load_pseudopotentials_agreed
        from psp.scf_potential import core_charge_elements, core_xc_state
        base = getattr(config, "input_dir", None) or "."
        pseudos, _ = load_pseudopotentials_agreed(getattr(config, "_pseudo_dir", None) or base, base, mesh=mesh_xy)
        if not pseudos:
            print0("  WARNING: kin_ion is older than the key nlcc, and there are no pseudopotentials to look at: if "
                   "one of them has a core charge, the energies leave out its xc")
        state = core_xc_state(wfn, pseudos, nlcc=True, named=named, mesh=mesh_xy)
        return core_charge_elements(wfn, pseudos) if state == CORE_XC_INCLUDED else []

    stored = rank0_read_payload(
        path, stage="gw.kin_ion.core_xc",
        read=lambda: read_kin_ion_provenance(path).get(CORE_XC_ATTR),
        mesh=mesh_xy,
    )
    stored_str = stored.decode() if isinstance(stored, bytes) else stored
    named = "nlcc" in config.raw_input_keys
    wrong = core_xc_mismatch(stored_str, config.nlcc, named, elements)
    if wrong:
        raise ValueError(
            f"GATE kin_ion_nlcc: got: {path}: {wrong}; want: a file that fits nlcc = {str(config.nlcc).lower()}; why: "
            "the xc between the valence electrons and the core charge is in this file or nowhere; fix: rewrite the file "
            f"from this deck (lorrax onebody), or set nlcc = {str(not config.nlcc).lower()} to keep its energies.")
    if config.nlcc and stored_str == CORE_XC_NOT_AVAILABLE:
        print0("  WARNING: the energies leave out the xc between the valence electrons and the core charge of the "
               "pseudopotentials (nlcc), which is rebuilt for nonmagnetic PBE only")


def _resolve_onebody_paths_for_run(config, mesh_xy):
    """Resolve ``onebody.h5`` component paths (with legacy standalone fallbacks)."""
    from dataclasses import replace as _dc_replace
    from file_io.onebody import resolve_onebody_path
    from file_io.paths import ONEBODY_FILENAME

    run_dir = config.input_dir
    raw_keys = getattr(config, "raw_input_keys", frozenset()) or frozenset()
    ob_explicit = str(getattr(config.paths, "onebody_file", "") or "").strip() or None

    kin_exp = (
        config.paths.kin_ion_file if "kin_ion_file" in raw_keys else ob_explicit
    )
    kin_path, kin_grp = resolve_onebody_path(
        run_dir, kin_exp, component="kin_ion", legacy_name="kin_ion.h5", mesh=mesh_xy,
    )
    pt_exp = (
        config.paths.parallel_transport_file if "parallel_transport_file" in raw_keys else ob_explicit
    )
    pt_path, pt_grp = resolve_onebody_path(
        run_dir, pt_exp, component="parallel_transport",
        legacy_name="parallel_transport.h5", mesh=mesh_xy,
    )
    updates = {}
    if kin_path != config.paths.kin_ion_file:
        updates["kin_ion_file"] = kin_path
    if pt_path != config.paths.parallel_transport_file:
        updates["parallel_transport_file"] = pt_path
    if not ob_explicit:
        for cand_p, cand_g in ((kin_path, kin_grp), (pt_path, pt_grp)):
            if cand_g and os.path.basename(cand_p) == ONEBODY_FILENAME:
                updates["onebody_file"] = cand_p
                break
    if bool(getattr(config, "bispinor", False)):
        hall_cur = getattr(config.paths, "static_gauge_hall_file", None)
        hall_exp = (
            hall_cur if "static_gauge_hall_file" in raw_keys else ob_explicit
        )
        hall_path, hall_grp = resolve_onebody_path(
            run_dir, hall_exp, component="hall",
            legacy_name="static_gauge_hall.h5", mesh=mesh_xy,
        )
        if hall_grp and hall_path != hall_cur:
            updates["static_gauge_hall_file"] = hall_path
    if updates:
        config = _dc_replace(config, paths=_dc_replace(config.paths, **updates))
    return config


def _probe_and_report_restart_plan(
    config, *, wfn, sym, meta, band_slices, centroid_basis,
    tensors_filename, tmp_dir, mesh_xy, report,
):
    """Run the structured restart probe, emit ``RESTART CHECKLIST``, and resolve effective ``config.restart``."""
    from dataclasses import replace as _dc_replace
    from .restart_state import (
        RestartMode,
        format_restart_checklist,
        probe_restart_state,
        restart_plan_summary_json,
    )

    plan = probe_restart_state(
        config,
        wfn=wfn,
        sym=sym,
        meta=meta,
        band_slices=band_slices,
        centroid_basis=centroid_basis,
        tensors_filename=tensors_filename,
        tmp_dir=tmp_dir,
        mesh_xy=mesh_xy,
    )
    log.debug("  [restart_state] %s", restart_plan_summary_json(plan))
    pre_checks = tuple(getattr(report, "_preprocessing_checks", ()) or ()) if report is not None else ()
    if plan.mode is not RestartMode.OFF or plan.fatal_errors or pre_checks:
        _emit_report_lines(
            report,
            format_restart_checklist(
                plan,
                base_dir=config.input_dir,
                preprocessing_checks=pre_checks,
            ),
        )
    if plan.fatal_errors:
        raise RuntimeError(
            "GATE restart_preflight: " + "; ".join(plan.fatal_errors)
        )
    if plan.mode is not RestartMode.OFF:
        effective_restart = bool(plan.reuse_isdf_tensors)
        if bool(config.restart) != effective_restart:
            config = _dc_replace(config, restart=effective_restart)
    return config, plan


def _load_system_inputs(config, input_dir, mesh_xy, report, print0, _config_provenance):
    """Produce wavefunctions, symmetry, centroid basis and output paths."""
    from .start_levels import shift_levels
    _load_deps()
    wfn = WfnLoader(config.paths.wfn_file, mesh=mesh_xy)
    try:
        shift_levels(wfn, config.level_shift)
        return _init_loaded_system_inputs(
            wfn, config, input_dir, mesh_xy, report, print0, _config_provenance)
    except BaseException:
        if hasattr(wfn, "close"):
            wfn.close()
        raise


def _init_loaded_system_inputs(wfn, config, input_dir, mesh_xy, report, print0, _config_provenance):
    material_class = infer_material_class(wfn.occs)
    config = resolve_mpa_sampling_alpha(          # its SETTINGS row states it
        config, material_class, print_fn=print0)
    validate_material_inputs(config, material_class)
    log.debug(f"  Material class: {material_class} (inferred from WFN occupations)")
    sym = wfn.symmetry()
    config = resolve_optical_config(config, trs_allowed=sym.trs_allowed)
    config = _run_do_preprocessing_if_needed(
        config, wfn, sym, material_class, mesh_xy, report, print0)
    config = _resolve_onebody_paths_for_run(config, mesh_xy)
    _check_core_xc(config, wfn, mesh_xy, print0)
    # Prewarm kgrid + mode-10 plane FFT immediately; defer cuBLASDx fourier_pair
    # until after non-orbit-closed / ordered_optical sym resolution so we never
    # compile two ~10 s cuBLASDx cubins when sym changes.
    _prewarm_gw_kgrid(mesh_xy, wfn, config, sym=sym, include_fourier_pair=False)
    centroid_basis = load_centroid_basis(
        config.paths.centroids_file, wfn.fft_grid, sym=sym)
    centroid_sets = [centroid_basis]
    if config.bispinor and config.paths.centroids_file_current:
        centroid_sets.append(load_centroid_basis(
            config.paths.centroids_file_current, wfn.fft_grid, sym=sym))
    nonclosed = [basis.path for basis in centroid_sets if not basis.orbit_closed]
    if nonclosed:
        log.warning(
               "WARNING: non-orbit-closed centroid set(s): " + ", ".join(nonclosed)
               + "; using unreduced parents (n_parent = nk) and full q on the same "
               "parent route. Generate orbit-closed centroids with kmeans to restore reduction.",
               extra=message(
                   "centroids_not_orbit_closed",
                   found=("non-orbit-closed centroid set(s)", ", ".join(nonclosed)),
                   fix="generate orbit-closed centroids with python -m centroid.kmeans_cli",
               ))
        sym = sym.trivial_view()
        diagrams = coerce_screening_diagrams(config.screening.diagrams)
        if diagrams is not ScreeningDiagrams.W_RPA:
            raise ValueError(
                f"GATE resolvent_ladder_trivial_view: screening_diagrams = "
                f"{diagrams.value} with a non-orbit-closed centroid set.  The "
                f"resolvent ladder solves on the WFN's reduced q wedge, while the "
                f"centroid set forces the unreduced trivial view (every q); want an "
                f"orbit-closed centroid set; fix: regenerate the centroids with "
                f"kmeans (orbit-closed), or use screening_diagrams = w_rpa; doc: "
                f"docs/architecture/symmetry_register.md §7.")
    elif (config.sigma.w_accuracy == "ordered_optical"
          and len(sym.q_irr_full_idx) < sym.nk_tot):
        # The signed delivery gate needs measured +q and −q factors in their
        # physical frames. Expand only the q-grid tables to all physical q
        # while keeping k-space symmetry and irreducible parent k-points intact.
        log.info(f"  Ordered optical screening expands {len(sym.q_irr_full_idx)} "
                 f"irreducible q to {sym.nk_tot} physical q for the signed pole pairs "
                 f"(preserving {sym.nk_red} irreducible parent k).")
        sym = _expand_q_grid_only(sym)
    # Before any basis, bank or constructor: the w_bse ladder and HL-PPM
    # refuse an ordered store, and full_tangential a store with time
    # reversal, here, on the final symmetry verdict.
    from .screening import refuse_full_tangential_with_trs, refuse_w_bse_without_trs
    from .ppm_pipeline import refuse_hl_ppm_without_trs
    refuse_w_bse_without_trs(config, sym)
    refuse_full_tangential_with_trs(config, sym)
    refuse_hl_ppm_without_trs(config, sym)
    _prewarm_zeta_fourier_pair(mesh_xy, wfn, config, sym)
    centroid_indices = centroid_basis.centroid_indices
    n_rmu = centroid_basis.n_rmu
    tmp_dir = os.path.join(input_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    from file_io.paths import resolve_interactions_path
    from file_io.restart_bundle import refuse_tmp_on_dvs
    from .restart_state import RestartMode
    refuse_tmp_on_dvs(tmp_dir, config)
    _rmode = getattr(config, "restart_mode", RestartMode.ON if config.restart else RestartMode.OFF)
    _want_reuse = _rmode in (RestartMode.ON, RestartMode.AUTO, RestartMode.DO_PREPROCESSING)
    tensors_filename = resolve_interactions_path(
        tmp_dir, n_rmu=n_rmu, for_write=(not _want_reuse),
    )
    print_system_summary(
        n_rmu=n_rmu, fft_grid=wfn.fft_grid,
        cell_volume=wfn.cell_volume,
    )
    report.devices(config=config)
    # The deck's resolved keys, with the deck-resolution notes the parse printed.
    _q_irr_idx = getattr(sym, "q_irr_full_idx", None)
    _n_q_irr = int(len(_q_irr_idx)) if _q_irr_idx is not None else int(sym.nk_red)
    report.settings_block(
        config=config, n_mu=n_rmu, n_q_irr=_n_q_irr,
        processes=(RUNTIME if RUNTIME is not None else _ensure_runtime()).process_count,
        resolved=_config_provenance,
        tensors_file=tensors_filename)
    # The QP request (number_bands_protected) resolves against the WFN here.
    config = config.with_band_request(wfn, print0)
    return (config, wfn, material_class, sym, centroid_basis, centroid_indices, n_rmu, tmp_dir, tensors_filename)




def _report_sampling_and_bands(
        band_slices, centroid_basis, config, material_class, mesh_xy, meta, mode,
        report, sym, wfn, zeta_fit_edge, *, tensors_filename=None, tmp_dir=None):
    """Produce DFT band energies, resolve restart plan, and report the sampled system."""
    _p_x = int(mesh_xy.devices.shape[0])
    _p_y = int(mesh_xy.devices.shape[1])
    _nbs = int(meta.nb_sigma)
    if mode.is_dynamic:
        from .ppm_sigma import sigma_band_axis
        _sigma_axis = sigma_band_axis(
            _nbs, mesh_xy,
            ansatz=f"compute_mode = {getattr(mode, 'value', mode)}")
        log.debug(
            f"  Sigma omega layout: sharded; Σ_c(ω,k,m,n) stays "
            f"(m_X, n_Y)-tiled on the {_p_x}x{_p_y} mesh at "
            f"logical/carrier={_sigma_axis.logical}/{_sigma_axis.carrier} "
            f"(consumers read tiles; no full-cube replication).")
    enk_dft, _ = get_enk_bandrange(
        wfn, sym, band_slices.sigma_range, band_slices.sigma_range,
        nspinor=meta.nspinor)
    _zeta_ranges = zeta_fit_band_ranges(
        band_slices, zeta_fit_edge,
        screening_diagrams=config.screening.diagrams,
        log=lambda *args, **kwargs: None)
    report.auxiliary_files(
        config=config, wfn=wfn, sym=sym, centroids=centroid_basis,
        zeta_ranges=_zeta_ranges, band_slices=band_slices, strict=True)
    report.wavefunctions(
        config=config, wfn=wfn, sym=sym, band_slices=band_slices,
        material_class=material_class)
    report.sampling(
        wfn=wfn, sym=sym, centroids=centroid_basis,
        consequence=report.trs_consequence(
            config=config, sym=sym, material_class=material_class),
        show_grid_header=False,
        show_kpoints=True)
    report.bands(
        config=config, wfn=wfn, band_slices=band_slices,
        zeta_ranges=_zeta_ranges, centroids=centroid_basis,
        meta=meta, material_class=material_class)
    if tensors_filename is not None and tmp_dir is not None:
        config, _restart_plan = _probe_and_report_restart_plan(
            config,
            wfn=wfn,
            sym=sym,
            meta=meta,
            band_slices=band_slices,
            centroid_basis=centroid_basis,
            tensors_filename=tensors_filename,
            tmp_dir=tmp_dir,
            mesh_xy=mesh_xy,
            report=report,
        )
    report.memory_and_routing_plan(
        config=config, meta=meta, band_slices=band_slices,
        mesh_xy=mesh_xy, sym=sym, wfn=wfn)
    return (enk_dft, config)


def _close_isdf_restart_sessions(isdf, *, error: BaseException | None = None) -> bool:
    """Drain any deferred Stage-1 async restart write session on ``isdf`` (idempotent)."""
    closer = getattr(isdf, "close_restart_sessions", None)
    if callable(closer):
        return bool(closer(error=error))
    return False


def _close_hl_zeta_source(isdf, *, error: BaseException | None = None) -> None:
    """Release the ζ kept for a later stage (its last reader is done) and complete its file."""
    from .gw_init_vcoul import close_live_zeta
    hl_z = getattr(isdf, "hl_zeta_source", None)
    if hl_z is not None and callable(getattr(hl_z, "close", None)):
        if error is None and hasattr(hl_z, "finish_file"):
            hl_z.finish_file()          # a file that was asked for and cannot be written is an error
        try:
            close_live_zeta(hl_z, error=error)
        except OSError as exc:
            log.debug(f"  [hl_ppm] close live ZetaG failed: {exc}")
    if hasattr(isdf, "hl_zeta_source"):
        isdf.hl_zeta_source = None


@contextlib.contextmanager
def _managed_restart_sessions(isdf):
    """Guarantee any deferred Stage-1 async restart write session closes on exit or error."""
    err = None
    try:
        yield
    except BaseException as exc:
        err = exc
        raise
    finally:
        _close_isdf_restart_sessions(isdf, error=err)
        _close_hl_zeta_source(isdf, error=err)


def _format_isdf_layout_receipt(isdf, records) -> str:
    """Terse one-line summary of ISDF Route-G tier, eigh route, and V_q staging."""
    from common.collectives import is_host_spill
    names = {str(r.get("name", "")) for r in (records or ())}
    if any("restart_load" in n for n in names):
        return "restart load (V_q + psi faces)"
    if any("zeta_fit.tier3" in n for n in names):
        tier = "Tier-3 host-passes"
    elif any("zeta_fit.mubatch.host_stage0" in n for n in names):
        tier = "Tier-2 host-psi(G)"
    else:
        tier = "Tier-1 resident"
    eigh_host = any("cplus.1q_" in n for n in names)
    eigh_la = None
    try:
        from distrib_la import routing_decisions
        for dec in reversed(routing_decisions()):
            if getattr(dec, "op", None) == "eigh":
                rt = str(
                    getattr(dec, "route", "")
                    or getattr(dec, "batched_route", "")
                    or getattr(dec, "backend", "")
                ).strip().lower()
                if rt:
                    eigh_la = (
                        "local-batch"
                        if ("local" in rt or "batch_reshard" in rt or "one_device" in rt)
                        else "dist-face"
                    )
                break
    except Exception:
        eigh_la = None
    eigh_tag = ("1-q host" if eigh_host else "batched") + (f" {eigh_la}" if eigh_la else "")
    cq_part = " · C_q host-stream" if any("cct.host_stream" in n for n in names) else ""
    v_vals = getattr(isdf.V_qmunu, "values", isdf.V_qmunu)
    from file_io.restart_bundle import is_disk_v_source
    vq_tag = (
        "1-q disk"
        if is_disk_v_source(v_vals) else
        "1-q host"
        if (is_host_spill(v_vals) or any("v_q.1q" in n or "contract_v_1q" in n for n in names))
        else "resident"
    )
    return f"{tier}{cq_part} · eigh {eigh_tag} · V_q {vq_tag}"


def _prepare_isdf_carriers(
        band_slices, bgw_v_grid_fn, centroid_indices, config, material_class, mesh_xy, meta,
        mode, print0, qp_solver, sym, tensors_filename, tmp_dir, wfn, enk_dft, *,
        centroid_basis=None):
    """Produce the fitted ISDF operators and wavefunction views."""
    from .tangential_screening import compile_w_model_ahead
    compile_w_model_ahead(config, meta, sym, mesh_xy)
    with _manual_stage(1, _stage_count(qp_solver, mode), "ISDF basis zeta_q,mu(G) and Coulomb V_q",
                       name="gw_jax.isdf") as _stage:
        isdf = prepare_isdf_and_wavefunctions(
            cfg=config,
            wfn=wfn,
            sym=sym,
            meta=meta,
            centroid_indices=centroid_indices,
            band_slices=band_slices,
            mesh_xy=mesh_xy,
            tmp_dir=tmp_dir,
            tensors_filename=tensors_filename,
            print0=print0,
            bgw_v_grid_fn=bgw_v_grid_fn,
            defer_restart_close=True,
        )
        # V is a QirrOperator on the q wedge (its array or QHostSpill in .values) or a plain array.
        _v_val = getattr(isdf.V_qmunu, "values", isdf.V_qmunu)
        _v_shape = _v_val.shape if hasattr(_v_val, "shape") else np.shape(_v_val)
        _n_q, _n_mu = (int(v) for v in _v_shape[:2])
        _q_tag = "IBZ q" if _n_q < int(sym.nk_tot) else "q"
        from .production_report import log_stage_row
        log_stage_row("layout", _format_isdf_layout_receipt(isdf, timing.records()))
        _stage.result(f"ISDF basis zeta_q,mu(G) and V_q ready ({_n_mu} sites, {_n_q} {_q_tag})")
    try:
        V_qmunu = isdf.V_qmunu
        wfns = isdf.wf_bundle
        green_parent_carrier = getattr(isdf, 'green_parent_carrier', None)
        wfns_sigma = wfns
        wfns_screening = wfns
        oneshot_occupation_state = (
            solve_oneshot_occupations(
                config, wfn, wfns, material_class, mesh_xy=mesh_xy, print_fn=print0)
            if (qp_solver is not QPSolver.SELF_CONSISTENT
                and (mode.is_pole_route or mode is ComputeMode.CD
                     or mode is ComputeMode.X_ONLY)) else None)
        if oneshot_occupation_state is not None:
            from common.production_report import emit_milestone
            log.debug(
                f"  one-shot occupations: fixed-N {oneshot_occupation_state.smearing_family} state, "
                f"mu={oneshot_occupation_state.mu_ry * RYD_TO_EV:.8f} eV, "
                f"width={oneshot_occupation_state.smearing_width_ry:.10f} Ry, "
                f"occ_hash={oneshot_occupation_state.occ_hash}")
            if material_class == "metal":
                emit_milestone(
                    "Solved fixed-N metallic occupations",
                    details=(
                        ("chemical pot.", f"mu = {oneshot_occupation_state.mu_ry * RYD_TO_EV:.5f} eV "
                                          f"({oneshot_occupation_state.smearing_family}, "
                                          f"width {oneshot_occupation_state.smearing_width_ry * RYD_TO_EV:.4f} eV)"),
                    ),
                )
        if config.sigma.w_model == "tangential" and qp_solver is not QPSolver.SELF_CONSISTENT:
            from .sc_iteration import resolve_map_tangential_recipe
            energy, states, frame_mu_ev = _oneshot_requested(
                config, enk_dft, wfn, oneshot_occupation_state, material_class)
            _, census_inputs, support_reads_ev, required_reads_ev = resolve_map_tangential_recipe(
                config, wfns, meta, mesh_xy=mesh_xy, sym=sym, wfn=wfn,
                energy_ev=energy, states_mask=states, frame_mu_ev=frame_mu_ev,
                occupation_state=oneshot_occupation_state, print_fn=print0)
            from .ppm_pipeline import observing_window_source, publish_window_source
            if observing_window_source():
                publish_window_source(recipe_inputs=dict(
                    census_inputs, support_reads_ev=np.array(support_reads_ev, np.float64),
                    required_reads_ev=required_reads_ev))
        wfns_transverse = getattr(isdf, 'wf_bundle_transverse', None)
        if config.bispinor and wfns_transverse is None:
            raise RuntimeError(
                "bispinor = true but no transverse-centroid Wfns bundle was "
                "produced (Σ^B would be silently dropped).  Check "
                "centroids_file_current and, on restart, that the restart "
                "file carries psi_parent_y_transverse.")
        from file_io.paths import resolve_v_bispinor_path
        from .v_q_bispinor import bispinor_v_source
        # The V file, or under write_restart_tensors = false the V this process
        # holds for that path (v_q_bispinor.ResidentBispinorV).
        bispinor_v_q_path = (
            bispinor_v_source(resolve_v_bispinor_path(tmp_dir, for_write=False))
            if wfns_transverse is not None else None
        )
        from file_io.commit_state import rank0_read_payload
        if isinstance(bispinor_v_q_path, str) and not rank0_read_payload(
            bispinor_v_q_path,
            stage="gw_jax.bispinor_v.exists",
            read=lambda: os.path.exists(bispinor_v_q_path),
            mesh=mesh_xy,
        ):
            raise RuntimeError(
                f"bispinor: {bispinor_v_q_path} is missing.  The V^{{i,j}} "
                f"tile file is written by the non-restart pipeline "
                f"(compute_V_q); on restart it must still be present in "
                f"tmp/.  Rerun with restart = false to regenerate it.")
    except BaseException as _exc:
        _close_isdf_restart_sessions(isdf, error=_exc)
        raise
    release_stage_caches()
    return (V_qmunu, bispinor_v_q_path, green_parent_carrier, isdf, oneshot_occupation_state, wfns, wfns_screening, wfns_sigma, wfns_transverse)


def _prepare_oneshot_response(
        config, do_screened, input_dir, material_class, mesh_xy, meta, mode, print0,
        qp_solver, wfn, wfns, wfns_sigma, *, occupation_state=None, stages,
        host_staging_inputs=None, isdf=None):
    """Produce host-staging, quadrature and direct head-response inputs for one-shot screening.

    On a metal ``occupation_state`` is the one fixed-N state the body and
    Sigma consume; the head takes it too, with its intraband term."""
    quad, e_ref = None, None
    _isdf_ref = (
        isdf if isdf is not None else
        (host_staging_inputs.get("isdf") if host_staging_inputs is not None else None)
    )
    try:
        oneshot_host_staging = (
            _prepare_oneshot_host_staging(
                config=config, do_screened=do_screened, mesh_xy=mesh_xy,
                meta=meta, mode=mode, oneshot_occupation_state=occupation_state,
                qp_solver=qp_solver, wfns_sigma=wfns_sigma, **host_staging_inputs)
            if host_staging_inputs is not None else None
        )
        if do_screened:
            with timing.section("gw_jax.minimax_quadrature", announce=True,
                                label="minimax tau-axis") as _sec_mm:
                with warnings.catch_warnings():
                    if jax.process_index() != 0:
                        warnings.simplefilter("ignore", RuntimeWarning)
                    quad, e_ref = build_static_quadrature(
                        wfns, config.minimax_config,
                        occupation_width_ry=(
                            float(config.occ_broadening_ry)
                            if getattr(config, "occ_smearing_family", None)
                            else None),
                        print_fn=print0)
                _k0 = getattr(quad, "kappa0", None)
                quadrature_log.record_minimax(
                    "static", quad, target=config.minimax_config.target_error,
                    note=("" if _k0 is None else f"k0={float(_k0):.4g}"))
            if stages.one_shot:
                from .production_report import log_chi_rules
                log_chi_rules(elapsed_s=_sec_mm.elapsed)
        oneshot_head_response = None
        oneshot_head_requests = None
        oneshot_mpa_plan = None
        # The four-current sector bank builds its own direct CC/CT/TC/TT head
        # (``gw.photon_direct_head``) and consumes no scalar head response, as on
        # the SC route (``sc_iteration``).
        if (do_screened
                and folds_scalar_head(config)
                and config.screening.diagrams is ScreeningDiagrams.W_RPA
                # screening_source = bgw_epsmat installs BerkeleyGW's head instead
                # (gw.screening.read_imported_screening): no DFT head response.
                and config.screening.source == "compute"
                and not packed_photon_replaces_charge_sigma(config)
                and qp_solver is not QPSolver.SELF_CONSISTENT):
            from .production_report import emit_head_dft_summary
            from .qsgw_head import build_dft_head_response, compute_hybrid_head_velocity
            from .sc_iteration import _sc_head_frequency_plan
            _reqs, oneshot_mpa_plan, _head_omegas = _sc_head_frequency_plan(
                config, quad, material_class=material_class,
                tangential_recipe=getattr(meta, "tangential_recipe", None),
                include_static_g0=False)
            oneshot_head_requests = None if (mode.is_pole_route or mode is ComputeMode.CD) else _reqs
            oneshot_omegas = np.asarray(_head_omegas, dtype=np.complex128)
            if oneshot_omegas.size:
                _v_hyb_override = None
                _v_hyb_sr = getattr(_isdf_ref, "V_q_hyb_sr", None)
                try:
                    with timing.section("gw.head_hybrid_velocity"):
                        _v_hyb_override, _dv_hyb, _hyb_meta = compute_hybrid_head_velocity(
                            wfns=wfns_sigma,
                            V_q_bare=(None if host_staging_inputs is None else host_staging_inputs.get("V_q")),
                            V_q_hyb_sr=_v_hyb_sr,
                            wfn=wfn,
                            sym=(None if host_staging_inputs is None else host_staging_inputs.get("sym")),
                            meta=meta,
                            mesh=mesh_xy,
                            config=config,
                            input_dir=input_dir,
                            occupation_state=(occupation_state if material_class == "metal" else None),
                            head_resolver=(None if host_staging_inputs is None else host_staging_inputs.get("head_resolver")),
                            nb_target=int(meta.b_id_4_chi_user) - int(meta.b_id_0),
                            print_fn=print0,
                        )
                    del _dv_hyb
                finally:
                    if _v_hyb_sr is not None:
                        from common.collectives import is_host_spill as _is_hs_hyb, release_host_spill as _rel_hs_hyb
                        _vh_val = getattr(_v_hyb_sr, "values", _v_hyb_sr)
                        if _is_hs_hyb(_vh_val):
                            _rel_hs_hyb(_vh_val)
                        if hasattr(_isdf_ref, "V_q_hyb_sr"):
                            _isdf_ref.V_q_hyb_sr = None
                        del _v_hyb_sr
                with timing.section("gw.head_dft") as _sec_head:
                    oneshot_head_response = build_dft_head_response(
                        wfns_sigma, oneshot_omegas,
                        input_dir=input_dir, mesh=mesh_xy,
                        wfn=wfn, meta=meta, config=config,
                        wfn_fingerprint_binding=getattr(
                            _isdf_ref, "wfn_fingerprint_binding", None),
                        occupation_state=(occupation_state
                                          if material_class == "metal" else None),
                        velocity_override=_v_hyb_override)
                del _v_hyb_override
                if material_class == "metal":
                    from .qsgw_head import metal_head_summary
                    log.debug("  " + metal_head_summary(oneshot_head_response, occupation_state))
                emit_head_dft_summary(
                    oneshot_head_response, config=config, meta=meta, wfn=wfn,
                    elapsed_s=_sec_head.elapsed,
                    occupation_state=(occupation_state
                                      if material_class == "metal" else None))
                log.debug(
                    "  head_correction=full: built direct DFT response and "
                    "head/body wings on the chi0 transition manifold; finalizing "
                    "once against the resident W(Gamma).")
        # Drain any still-open Stage-1 async restart write session strictly before
        # Stage-2 screening, disk_backed_v/w0 readers, or SlabIO(mode='a') appends.
        _close_isdf_restart_sessions(_isdf_ref)
        if stages.one_shot and do_screened and stages.current is None:
            # Stage 2 is the pure ``gw_jax.screening`` section: chi0 -> W,
            # pole fit, post-Dyson head fold, and W persist (excluding CPU-only
            # minimax quadrature and DFT head/wing preparation above).
            stages.open(
                2,
                ("Static screened interaction W(q, 0)"
                 if mode is ComputeMode.COHSEX else "Screened interaction W(q, omega)"),
                name="gw_jax.screening",
            )
    except BaseException as _exc:
        _close_isdf_restart_sessions(_isdf_ref, error=_exc)
        raise
    return (
        quad, e_ref, oneshot_head_response, oneshot_head_requests,
        oneshot_mpa_plan, oneshot_host_staging,
    )


def _report_packed_screening(_dynamic_packed, _screens_current, mode, photon_response, report):
    """Report the resolved packed screening and Gamma completion as a clean 92-col card."""
    from common.production_report import emit_milestone
    route_desc = (
        "full_static_cohsex (4x4 coupled Dyson, 16 blocks)"
        if _screens_current else
        "bare_transverse packed (CC Dyson + bare D_TT)"
    )
    if _dynamic_packed:
        route_desc += f"; dynamic CC ({mode.value}), static current"
    log.debug(
        f"  static photon response: route={route_desc}, "
        f"approximation={photon_response.approximation}, "
        f"current_model={photon_response.current_model}, "
        f"current_contact={photon_response.current_contact}, "
        f"packed_extent={photon_response.layout.packed_extent}")
    _hc = photon_response.head_completion
    details: list[tuple[str, str]] = [("route", route_desc)]
    if _hc is None:
        details.append(("Gamma head", "disabled (head_correction = off, debug only)"))
    else:
        sig_h = ", ".join(f"{float(v):.3e}" for v in np.asarray(_hc.sigma_H).reshape(-1))
        details.extend([
            ("Gamma head", f"Hall source = {_hc.hall_source}; sigma_H = [{sig_h}] bohr^-1"),
            ("checks", f"Ward {_hc.ward_residual:.2e}, Herm {_hc.hermiticity_residual:.2e}, "
                       f"Dyson fwd {_hc.max_dyson_forward_error_bound:.2e}"),
            ("WS cubature", f"orders {_hc.cubature_receipt.orders}, "
                            f"err ratio {_hc.mixed_convergence_error_ratios[-1]:.2e}, "
                            f"bwd {_hc.max_backward_residual:.2e}"),
        ])
    emit_milestone("Certified packed 4x4 static photon screening", details=details)


class _ForcesWritten(Exception):
    """``forces_only``: the force files are complete, the run ends here."""

    def __init__(self, *, V_q=None, isdf=None):
        super().__init__()
        self.V_q = V_q
        self.isdf = isdf


def _screen_with_band_tail(screen, V_q, isdf, *, config, meta, sym, wfn, wfns, mesh_xy,
                           occupation_state):
    """The W model on the tail-weakened Coulomb matrix.

    The tail's second stage (its common poles and internal electrons) is left to the
    Sigma stage as ``_band_tail_finish``: a Sigma checkpoint already holds its result.
    """
    from .band_tail import build_band_tail, finish_band_tail, validate_band_tail
    from .ppm_pipeline import observing_window_source
    if observing_window_source():
        raise ValueError(
            "GATE w_band_tail_scope: got: a GW run TD-aGW takes its screening from; want: a GW "
            "run of its own; why: the collision term reads the pole model alone, without the "
            "tail; fix: set w_band_tail = false.")
    validate_band_tail(
        meta, sym,
        sigma_band_tail=bool(getattr(getattr(config, "sigma", None), "band_tail", False)),
    )
    if occupation_state is not None:
        # A metal: the fixed-N occupations of the W model and of Sigma, not the step table.
        import dataclasses
        from common.collectives import replicate_to_mesh
        wfns = dataclasses.replace(wfns, occ=replicate_to_mesh(
            np.asarray(occupation_state.f_kn, np.float64), mesh_xy))
    from .forces import forces_enabled, run_forces
    handoff = None
    if forces_enabled(config):
        want_handoff = not bool(getattr(config.forces, "only", False))
        rf_kw = dict(return_handoff=True, handoff_defer_frame=True) if want_handoff else {}
        res_f = run_forces(
            wfns, wfn, meta, config, sym=sym, V_q=V_q,
            zeta_source=getattr(isdf, "hl_zeta_source", None), mesh_xy=mesh_xy,
            **rf_kw,
        )
        if want_handoff and isinstance(res_f, tuple):
            _, handoff = res_f
        if config.forces.only:
            _close_hl_zeta_source(isdf)
            if V_q is not None:
                from common import collectives as _coll
                _coll.release_host_spill(getattr(V_q, "values", V_q))
            raise _ForcesWritten(V_q=V_q, isdf=isdf)
    try:
        bt_kw = {"defer_frame": True}
        if handoff is not None:
            bt_kw["prebuilt"] = handoff
        tail = build_band_tail(
            wfns, wfn, meta, config, sym=sym, V_q=V_q,
            zeta_source=getattr(isdf, "hl_zeta_source", None), mesh_xy=mesh_xy,
            zeta_done=partial(_close_hl_zeta_source, isdf), **bt_kw)        # its last reader
        handoff = None
    finally:
        if handoff is not None:
            handoff.release()
    try:
        _close_hl_zeta_source(isdf)                                     # if the tail had no use for it
        # With samples of W on the imaginary axis (gw.band_tail_samples) a W model is built only for the
        # single poles below the ceiling of the window, if there are any.
        W_by_role = {} if tail.v_screen is None else screen(V_q_scr=tail.v_screen)
        model = None if tail.v_screen is None else W_by_role["tangential"]
        W_by_role.update(_band_tail=tail, _band_tail_finish=partial(
            finish_band_tail, tail, model, wfns, meta, config, sym=sym,
            mesh_xy=mesh_xy, V_q=V_q))
    except BaseException:
        tail.release_all()
        raise
    return W_by_role


def _run_oneshot_screening(
        V_q, bispinor_v_q_path, centroid_indices, config, e_ref, green_parent_carrier,
        head_resolver, isdf, material_class, mesh_xy, meta, mode, oneshot_head_response,
        oneshot_mpa_plan, oneshot_occupation_state, print0, qp_solver, quad, report, sym,
        tensors_filename, tmp_dir, wfn, wfns_screening, wfns_transverse, *, stages,
        do_screened: bool = True, wfns_sigma=None, host_staging=None):
    """Produce the one-shot screening roles and packed response."""
    if host_staging is None:
        host_staging = _prepare_oneshot_host_staging(
            V_q=V_q, bispinor_v_q_path=bispinor_v_q_path, config=config,
            do_screened=do_screened, head_resolver=head_resolver, isdf=isdf,
            mesh_xy=mesh_xy, meta=meta, mode=mode,
            oneshot_occupation_state=oneshot_occupation_state,
            qp_solver=qp_solver, sym=sym, tensors_filename=tensors_filename,
            wfns_screening=wfns_screening, wfns_sigma=wfns_sigma,
            wfns_transverse=wfns_transverse)
    # Guard direct callers of _run_oneshot_screening (idempotent no-op if already closed).
    _close_isdf_restart_sessions(isdf)
    V_q, precomputed_sigma_x, host_staging_plan, release_v, release_w0 = host_staging[:5]
    photon_response = None
    W_by_role: dict = {}
    try:
        if qp_solver is QPSolver.SELF_CONSISTENT:
            W_by_role = {}
        else:
            from .restart_state import RestartMode, resolve_screening_dir
            from .sc_iteration import invoke_screening_model

            _rmode_scr = getattr(
                config, "restart_mode",
                RestartMode.ON if getattr(config, "restart", False) else RestartMode.OFF,
            )
            _want_scr_reuse = bool(getattr(config, "restart", False)) or _rmode_scr in (
                RestartMode.ON, RestartMode.AUTO, RestartMode.DO_PREPROCESSING,
            )
            _screening_run_dir = resolve_screening_dir(
                tmp_dir, for_write=(not _want_scr_reuse), mesh=mesh_xy,
            )

            def _screen(**extra):
                if host_staging_plan is not None and "host_staging_plan" not in extra:
                    extra["host_staging_plan"] = host_staging_plan
                if release_v and "release_v" not in extra:
                    extra["release_v"] = True
                if release_w0 and "release_w0" not in extra:
                    extra["release_w0"] = True
                return invoke_screening_model(
                    compute_screening_model, mode, wfns_screening, V_q,
                    quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
                    config=config, meta=meta, mesh_xy=mesh_xy,
                    run_dir=_screening_run_dir, wfn=wfn,
                    wfn_fingerprint_binding=isdf.wfn_fingerprint_binding,
                    charge_zeta_identity=isdf.charge_zeta_identity,
                    wfns_transverse=wfns_transverse, mu_bases=isdf.mu_bases,
                    bispinor_v_q_path=bispinor_v_q_path,
                    photon_g0_vectors=isdf.photon_g0_vectors,
                    label="oneshot", head_resolver=head_resolver,
                    head_channel=getattr(isdf, 'head_channel', None),
                    mpa_plan=oneshot_mpa_plan,
                    iteration_head_response=oneshot_head_response,
                    occupation_state=oneshot_occupation_state,
                    material_class=material_class,
                    tensors_filename=tensors_filename, print_fn=print0, **extra)

            if uses_static_photon_response(config):
                if wfns_transverse is None or bispinor_v_q_path is None:
                    raise RuntimeError(
                        "static packed-photon screening requires the transverse "
                        "wavefunction bundle and v_q_bispinor.h5; refusing a charge-only W.")
                _screens_current = packed_photon_screens_current(config)
                _dynamic_packed = uses_dynamic_packed_photon_route(config)
                _W_charge = None
                if not _screens_current or _dynamic_packed:
                    W_by_role = _screen(static_only=not _dynamic_packed)
                    if not _screens_current:
                        _W_charge = W_by_role.get("static")
                        if _W_charge is None:
                            raise RuntimeError(
                                "the packed bare-transverse route needs the incumbent "
                                "static W(omega=0) on the charge block; the screening "
                                "model returned no 'static' role.")
                from .w_isdf import compute_static_photon_response
                photon_response = compute_static_photon_response(
                    wfns_screening, wfns_transverse, quad, bispinor_v_q_path,
                    meta, mesh_xy,
                    screen_current=_screens_current, mu_bases=isdf.mu_bases,
                    W_charge=_W_charge, wfn=wfn, config=config,
                    photon_g0_vectors=isdf.photon_g0_vectors,
                    wf_binding_charge=isdf.wf_binding_charge,
                    wf_binding_transverse=isdf.wf_binding_transverse,
                    wfn_fingerprint_binding=isdf.wfn_fingerprint_binding,
                    energy_reference=e_ref,
                    print_fn=print0)
                _W_charge = None
                if not _dynamic_packed:
                    W_by_role = {}
                _report_packed_screening(_dynamic_packed, _screens_current, mode, photon_response, report)
            else:
                if bool(getattr(getattr(config, "screening", None), "w_band_tail", False)):
                    W_by_role = _screen_with_band_tail(
                        _screen, V_q, isdf, config=config, meta=meta, sym=sym, wfn=wfn,
                        wfns=wfns_screening, mesh_xy=mesh_xy,
                        occupation_state=oneshot_occupation_state)
                else:
                    W_by_role = _screen()
            # Any screening rules not yet shown (e.g. probe rules) and the stage result.
            from .production_report import log_chi_rules
            log_chi_rules()
            stages.result(_screening_result(W_by_role, V_q, config, mode))
        V_q = _finalize_oneshot_host_staging_v(
            V_q, isdf, W_by_role, release_v=release_v)
    except BaseException:
        _release_screening_spills(W_by_role)
        raise
    return (V_q, precomputed_sigma_x, W_by_role, photon_response, green_parent_carrier, wfns_screening)


def _n_q_of(V):
	"""Leading (q) extent of V: a QirrOperator on the wedge, a host spill, or a plain array."""
	if V is None:
		return 0
	val = getattr(V, "values", V)
	if hasattr(val, "shape") and len(val.shape) >= 1:
		return int(val.shape[0])
	return int(np.shape(val)[0])


def _screening_roles(W_by_role, config, mode):
	"""The screened W roles this run built, ``(role, omega_ry or None)``."""
	if "ppm_prefitted" in W_by_role:
		return [(r.role, r.omega_ry) for r in screening_requests_for(mode, config)]
	requested = [(r.role, r.omega_ry) for r in screening_requests_for(mode, config)
	             if r.role in W_by_role]
	return requested or [(str(role), None) for role, value in W_by_role.items()
	                     if not isinstance(value, (bool, type(None)))
	                     and not str(role).startswith(("iteration_", "mpa_fit", "_"))]


def _log_screening_rows(W_by_role, V_q, config, mode, sym):
	"""The Screening stage's ``W roles`` and ``q->0 head`` rows."""
	roles = _screening_roles(W_by_role, config, mode)
	if not roles:
		return
	log_stage_row("W roles", w_roles_detail(
		roles, n_q=_n_q_of(V_q), trs_allowed=bool(sym.trs_allowed)),
		stage="screening")
	log_stage_row("q->0 head", head_detail(config), stage="screening")


def _screening_result(W_by_role, V_q, config, mode):
	"""The Screening stage's ``=>`` line."""
	if not mode.needs_screening:
		return "no screened W (bare exchange)"
	if getattr(W_by_role.get("_band_tail"), "samples", None) is not None:
		return (f"W(q, i u) sampled at {len(W_by_role['_band_tail'].samples.nodes)} imaginary frequencies "
		        "with the band tail" + (" (no W model)" if "tangential" not in W_by_role else
		                                "; tangential model for the single poles below the window's ceiling"))
	if mode is ComputeMode.TANGENTIAL or "tangential" in W_by_role:
		head = " + q->0 head" if config.head.correction is HeadCorrection.FULL else ""
		return f"W(q, omega) tangential model{head} ready"
	if mode is ComputeMode.CD or "cd_stream" in W_by_role:
		return f"CD streaming W(q, z) configured on {_n_q_of(V_q)} q (evaluated in Stage 3)"
	roles = _screening_roles(W_by_role, config, mode)
	if not roles:
		return "screened response built"
	nq = _n_q_of(V_q) if V_q is not None else _n_q_of(W_by_role.get("static"))
	names = ["W(0)" if str(role) == "static" else
	         ("W(i omega_p)" if omega is None or complex(omega).real == 0.0 else "W(omega_p)")
	         if str(role) == "probe" else str(role) for role, omega in roles]
	return f"W on {nq} q: " + " and ".join(names)


def _install_oneshot_head(
        W_by_role, config, head_resolver, mesh_xy, meta, mode, oneshot_head_requests,
        oneshot_head_response, wfn):
    """Install the finalized one-shot head samples in their resolver."""
    if (oneshot_head_response is not None
            and not packed_photon_replaces_charge_sigma(config)):
        from .sc_iteration import finalize_screening_head
        final_head = finalize_screening_head(
            oneshot_head_response, W_by_role, config=config, wfn=wfn, meta=meta,
            mesh_xy=mesh_xy, requests=oneshot_head_requests, mode=mode,
            on_reuse_msg=(
                "  Tangential screening reuse: consuming the certified stored "
                "body/head; no second head fold performed."))
        if final_head is not None:
            head_resolver.install_samples(final_head.samples)


def _persist_screening(
        V_q, W_by_role, centroid_indices, config, head_resolver, mesh_xy, meta, mode,
        print0, qp_solver, sym, tensors_filename, photon_response=None,
        material_class=None, head_response=None, static_solve_inputs=None,
        host_staging_plan=None):
    """Persist the screened static body and head on the canonical q set.

    ``static_solve_inputs`` (pole routes) lets ``restart_static_w`` run the
    one static Dyson solve whose W0 and srlr channels share one χ₀(0)."""
    _load_deps()
    try:
        from .gw_output import stamp_w0_route
        _will_persist_w0_direct = bool(
            driver_persists_w0(mode, config)
            and qp_solver is not QPSolver.SELF_CONSISTENT
            and config.screening.diagrams is not ScreeningDiagrams.W_BSE
            and isinstance(W_by_role, dict)
            and bool(W_by_role.get("_w0_flushed_to_disk", False))
        )
        if not _will_persist_w0_direct:
            stamp_w0_route(tensors_filename, config)        # read by the BSE's GATE bse_mpa_w0
        if (config.screening.diagrams is ScreeningDiagrams.W_BSE
                and qp_solver is not QPSolver.SELF_CONSISTENT):
            # The stage stored the RPA rung as W0_qmunu; the ladder W(0) Sigma
            # used goes beside it, for a BSE under bse_screening_diagrams = w_bse.
            if "static" in W_by_role:
                from .gw_output import persist_ladder_w0
                with timing.section("gw_jax.persist_ladder_w0"):
                    persist_ladder_w0(
                        W_by_role["static"], tensors_filename=tensors_filename,
                        head_resolver=head_resolver, config=config, meta=meta,
                        mesh_xy=mesh_xy, sym=sym, centroid_indices=centroid_indices,
                        print_fn=print0)
            else:
                from common.production_report import emit_milestone
                log.info("  Ladder W(0) NOT stored: this route holds no static ladder role "
                         "(compute_mode = tangential); a BSE under "
                         "bse_screening_diagrams = w_bse refuses this ISDF tensor file.")
                emit_milestone(
                    "Retained RPA W0_qmunu (ladder W(0) not stored on tangential route)",
                    details=(("note", "tangential route holds no static ladder role; RPA W0_qmunu kept"),),
                )
        if (driver_persists_w0(mode, config)
                and qp_solver is not QPSolver.SELF_CONSISTENT):
            from .sc_iteration import persist_static_w0_artifact
            _persisted = persist_static_w0_artifact(
                mode, W_by_role, V_q,
                tensors_filename=tensors_filename, head_resolver=head_resolver,
                config=config, meta=meta, mesh_xy=mesh_xy, sym=sym,
                centroid_indices=centroid_indices, material_class=material_class,
                photon_response=photon_response, head_response=head_response,
                static_solve_inputs=static_solve_inputs,
                host_staging_plan=host_staging_plan,
                stamp_route=_will_persist_w0_direct, print_fn=print0)
            if _will_persist_w0_direct and not _persisted:
                stamp_w0_route(tensors_filename, config)
    finally:
        if qp_solver is not QPSolver.SELF_CONSISTENT:
            if "ppm_prefitted" in W_by_role and "static" in W_by_role:
                from common import collectives as _coll
                _w0_val = getattr(W_by_role["static"], "values", W_by_role["static"])
                if _coll.is_host_spill(_w0_val):
                    _coll.release_host_spill(_w0_val)
                W_by_role.pop("static", None)
            _gamma_rows = W_by_role.pop("_gamma_rows", None)
            if isinstance(_gamma_rows, dict):
                from common import collectives as _coll
                for _g in _gamma_rows.values():
                    if _coll.is_host_spill(_g):
                        _coll.release_host_spill(_g)
                _gamma_rows.clear()
            W_by_role.pop("_folded_head_terms", None)
            from .tangential_screening import release_coulomb_cache
            release_coulomb_cache()
            from .restart_q_storage import (
                clear_bare_lr_channels, take_lr_channels, take_pre_unfold)
            take_pre_unfold("W0_qmunu")
            take_lr_channels()
            clear_bare_lr_channels()
            from .ppm_pipeline import release_la_workspace
            release_la_workspace(mesh_xy)
            release_stage_caches()


def _prepare_static_head(config, do_screened, head_resolver, meta, mode,
                         qp_solver, occupation_state):
    """Produce the static head terms required by the selected QP solver."""
    static_head_terms = None
    if (config.do_G0
            and not packed_photon_replaces_charge_sigma(config)):
        _sc_full = (qp_solver is QPSolver.SELF_CONSISTENT
                    and do_screened
                    and folds_scalar_head(config))
        if not _sc_full:
            with timing.section("gw_jax.static_head"):
                static_head_terms = _compute_static_head(
                    head_resolver, meta, do_screened,
                    require_screened=(do_screened and not mode.is_pole_route
                                      and mode is not ComputeMode.CD
                                      and qp_solver is not QPSolver.SELF_CONSISTENT),
                    occupation_state=occupation_state)
    return (static_head_terms)


def _oneshot_requested(config, enk_dft, wfn, occupation_state, material_class):
    """The one-shot's requested states: ``(E - mu [k, band] eV, mask, mu eV)``.

    The Sigma window's identities the W model treats as active, judged in the
    frame the Sigma build measures from (``efermi.sigma_frame_mu_ev``).  One
    source for the sampled Sigma support and W's line sites
    (``qp_support.requested_reads_ev``).
    """
    import numpy as np
    from .efermi import sigma_frame_mu_ev
    from .qp_support import requested_states
    from .tangential_recipe import active_band_mask
    e_ry = np.asarray(enk_dft, dtype=np.float64)
    metal = material_class == "metal" and occupation_state is not None
    efermi_active_ry = float(occupation_state.mu_ry) if metal else float(wfn.efermi)
    mu_ev = sigma_frame_mu_ev(
        config, wfn, e_ry,
        efermi_active_ry,
        occupation_state if metal else None)
    energy = e_ry * RYD_TO_EV - mu_ev
    states = requested_states(
        config.sigma, config.sc.frozen_core_bands, energy,
        np.ones(e_ry.shape, dtype=bool), active_band_mask(e_ry, efermi_active_ry))
    return energy, states, mu_ev


def _oneshot_sampled_support(config, enk_dft, wfn, meta, occupation_state,
                             material_class):
    """The one-shot's sampled Sigma(omega) support: the first plan of
    ``gw.qp_support`` (the deck request joined with every requested state's
    E_DFT +/- 2 eV), the near grid SC map 0 plans, plus the coarse windows of
    the coarse states the requested set leaves out.

    The requested states are the Sigma window's identities the W model treats
    as active, judged in the frame the Sigma build measures from
    (``efermi.sigma_frame_mu_ev``).  Under ``cover`` an active state outside
    the requested grid reads its own Sigma(E), and a coarse state outside the
    requested set reads its own Sigma(E) on SC map 0's coarse windows
    (``qp_support.oneshot_support_ev``).
    """
    from dataclasses import replace

    from .qp_support import coarse_identities, oneshot_support_ev
    requested = np.asarray(config.omega_grid_ev, dtype=np.float64)
    energy, states, _ = _oneshot_requested(
        config, enk_dft, wfn, occupation_state, material_class)
    coarse = coarse_identities(
        getattr(meta, "coarse_class", None), enk_dft, config.compute_mode)
    grid, windows = oneshot_support_ev(config.sigma, requested, energy, states, coarse)
    if grid.size == requested.size and not windows:
        return config
    log.debug(f"  Sigma sampled support ({config.sigma.out_of_grid}, plan 0): "
             f"[{requested[0]:+.6f}, {requested[-1]:+.6f}] -> "
             f"[{grid[0]:+.6f}, {grid[-1]:+.6f}] eV, {len(windows)} coarse window(s)")
    return replace(config, sc_omega_grid_ev=tuple(float(x) for x in grid),
                   sc_coarse_windows_ev=tuple(windows) or None)


def _release_screening_spills(W_by_role) -> None:
    """Unconditionally release any host spills or owned ``DiskPoleStore`` inside ``W_by_role``."""
    from .screening import release_screening_spills
    release_screening_spills(W_by_role, keep_static=False)


def _run_oneshot_sigma(
        V_q, W_by_role, band_slices, bispinor_v_q_path, config, enk_dft, head_resolver,
        input_dir, isdf, material_class, mesh_xy, meta, mode, oneshot_occupation_state,
        photon_response, print0, qp_solver, quad, static_head_terms, sym, wfn, wfns_sigma,
        wfns_transverse, *, report=None, stages, precomputed_sigma_x=None):
    """Produce one-shot Sigma and release its consumed screening bodies."""
    _load_deps()
    gc.collect()   # drop ISDF-stage temporaries before the Σ build
    sigma_result = None
    if qp_solver is not QPSolver.SELF_CONSISTENT:
        if mode.is_dynamic:
            config = _oneshot_sampled_support(
                config, enk_dft, wfn, meta, oneshot_occupation_state,
                material_class)
        from .ppm_pipeline import observing_window_source, release_v_after_fit
        can_release_v = not observing_window_source()

        def _drop_v():
            if V_q is not None:
                from common import collectives as _coll
                _coll.release_host_spill(getattr(V_q, "values", V_q))
            if hasattr(isdf, "V_qmunu"):
                isdf.V_qmunu = None
            _vh_after = getattr(isdf, "V_q_hyb_sr", None)
            if _vh_after is not None:
                _vh_after_val = getattr(_vh_after, "values", _vh_after)
                if _coll.is_host_spill(_vh_after_val):
                    _coll.release_host_spill(_vh_after_val)
                isdf.V_q_hyb_sr = None

        v_guard = release_v_after_fit(_drop_v) if can_release_v else contextlib.nullcontext()
        _sig_idx = 2 if stages.x_only else 3
        _sig_title = ("Bare exchange self-energy Sigma_x"
                      if stages.x_only else "Self-energy Sigma = Sigma_x + Sigma_c(omega)")
        try:
            with contextlib.nullcontext(
                    stages.open(_sig_idx, _sig_title, name="gw_jax.sigma")) as _stage:
                with v_guard:
                    sigma_result = compute_sigma_xc(
                        mode,
                        consume_screening=True,
                        precomputed_sigma_x=precomputed_sigma_x,
                        wfns=wfns_sigma, V_q=V_q, W_by_role=W_by_role,
                        e_qp_ev=np.asarray(enk_dft, dtype=np.float64) * RYD_TO_EV,
                        static_head_terms=static_head_terms,
                        head_resolver=head_resolver,
                        quad=quad,
                        config=config, meta=meta, mesh_xy=mesh_xy,
                        sym=sym, wfn=wfn, band_slices=band_slices,
                        input_dir=input_dir,
                        wfns_transverse=wfns_transverse,
                        bispinor_v_q_path=bispinor_v_q_path, mu_bases=isdf.mu_bases,
                        photon_response=photon_response,
                        occupation_state=oneshot_occupation_state,
                        material_class=material_class,
                        print_fn=print0,
                        hl_zeta_source=getattr(isdf, "hl_zeta_source", None),
                        V_q_scr=getattr(isdf, "V_q_scr", None),
                    )
                if report is not None:
                    # The grid, its coverage and the band tail, under this stage.
                    report.sigma_coverage(
                        config=config, band_slices=band_slices, enk_dft_ry=enk_dft,
                        sigma_result=sigma_result)
                _stage.result(_sigma_result_text(mode, band_slices, sym))
        finally:
            precomputed_sigma_x = None
            _release_screening_spills(W_by_role)
            _close_hl_zeta_source(isdf)
            if can_release_v:
                _drop_v()
                V_q = None
        sigma_result = sigma_result_on_kset(
            sigma_result, kset=SIGMA_KSET_FULL_BZ, nk=int(meta.nk_tot))
        W_by_role = {}
        photon_response = None
        wfns_sigma = None
        wfns_transverse = None
        for _isdf_attr in (
            "wf_bundle",
            "wf_bundle_transverse",
            "green_parent_carrier",
            "sigma_parent_carrier",
            "wf_binding_charge",
            "wf_binding_transverse",
        ):
            if hasattr(isdf, _isdf_attr):
                setattr(isdf, _isdf_attr, None)
        gc.collect()
        # Extract only the (nk, nb) bare-X diagonal on device and run the
        # fused sharded Sigma sanity checks (never gather full O(nk * nb^2)).
        _sx_diag_ry = _batched_static_diags_to_host((sigma_result.sigma_x_kij_ry,), mesh_xy)[0]
        sig_x_diag = _degen_avg(np.real(_sx_diag_ry) * RYD_TO_EV, config, enk_dft)
        log.debug("  Bare Σ_X diagonal (eV), k=0: "
                  + "  ".join(f"{sig_x_diag[0, i]:.4f}" for i in range(min(8, sig_x_diag.shape[1]))))
        from .sc_iteration import _check_sigma_stage
        _check_sigma_stage(sigma_result, print_fn=print0)
        release_stage_caches()
    return (
        V_q, sigma_result, W_by_role, photon_response,
        precomputed_sigma_x, wfns_sigma, wfns_transverse)


def _degen_avg(arr, config, enk_dft, *, head: bool = False, dtype=None):
    """Average a reporting diagonal within degenerate sets when enabled."""
    if arr is None or config.no_degen_averaging:
        return arr
    val = np.asarray(arr) if dtype is None else np.asarray(arr, dtype=dtype)
    if head:
        if val.ndim == 1:
            val = np.broadcast_to(val, np.asarray(enk_dft).shape)
        if val.ndim not in (2, 3):
            raise ValueError(f"head diagnostic has unsupported shape {val.shape}")
    return average_within_degenerate_sets(
        val, energies_kn_ry=np.asarray(enk_dft, dtype=np.float64),
        tol_ry=float(config.degen_avg_tol_ry))


def _fast_host_array(arr):
    """Zero-copy for NumPy, local-shard read for replicated JAX arrays, else gather_to_host."""
    if isinstance(arr, np.ndarray):
        return arr
    sh = getattr(arr, "sharding", None)
    if getattr(sh, "is_fully_replicated", False):
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            return np.asarray(shards[0].data)
    if getattr(arr, "is_fully_addressable", True):
        return np.asarray(arr)
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _batched_static_diags_to_host(arrays, mesh_xy):
    """Extract diagonals of static (nk, nb, nb) operators with minimal host syncs.

    Replicated small stacks are fetched in one batched ``jax.device_get`` call
    instead of N sequential ``cuStreamSynchronize`` stalls; sharded or large
    stacks delegate to ``static_sigma_diag_to_host``.
    """
    from gw.qsgw_utils import static_sigma_diag_to_host

    out = [None] * len(arrays)
    replicated_idx = []
    replicated_diags = []
    for i, arr in enumerate(arrays):
        if arr is None:
            continue
        if isinstance(arr, np.ndarray):
            out[i] = np.diagonal(arr, axis1=-2, axis2=-1).copy()
            continue
        sh = getattr(arr, "sharding", None)
        if getattr(sh, "is_fully_replicated", False) and getattr(arr, "ndim", 0) >= 2:
            shards = getattr(arr, "addressable_shards", None)
            if shards:
                replicated_idx.append(i)
                replicated_diags.append(jnp.diagonal(shards[0].data, axis1=-2, axis2=-1))
                continue
        out[i] = static_sigma_diag_to_host(arr, mesh_xy)
    if replicated_diags:
        fetched = jax.device_get(tuple(replicated_diags))
        for i, diag in zip(replicated_idx, fetched):
            out[i] = np.asarray(diag)
    return out


def _sigma_result_text(mode, band_slices, sym):
	"""The Self-energy stage's ``=>`` line: what was built, on which states."""
	parts = {ComputeMode.X_ONLY: "Sigma_x", ComputeMode.COHSEX: "Sigma_x, Sigma_SX + Sigma_COH"}
	k_tag = "IBZ k" if int(sym.nk_red) < int(sym.nk_tot) else "k"
	return (f"{parts.get(mode, 'Sigma_x and Sigma_c')} computed on "
	        f"[{int(band_slices.b0) + 1}:{int(band_slices.b3)}] x {int(sym.nk_red)} {k_tag}")


def _load_kinetic_ionic_hamiltonian(band_slices, config, mesh_xy, meta, print0, wfn, *,
                                   sigma_result=None, static_head=None):
    """Produce the authenticated kinetic and ionic band matrix."""
    from file_io import validate_kin_ion_against_run
    from file_io.qe_save_reader import dft_sys_dim
    _t_kin = time.perf_counter()
    validate_kin_ion_against_run(
        config.paths.kin_ion_file,
        expected_bispinor=config.bispinor,
        sys_dim=dft_sys_dim(wfn, fallback=config.sys_dim),
        nk=meta.nk_tot,
        band_stop=band_slices.b3,
        nspinor=int(wfn.nspinor),
        kpoints_full_crys=wfn.kvecs(),
        print_fn=print0,
    )
    kin_ion = load_kin_ion_submatrix(
        config.paths.kin_ion_file, band_slices.b0, band_slices.b3,
        mesh=mesh_xy,
    )
    timing.record("gw_jax.kin_ion_load", time.perf_counter() - _t_kin)
    from .ppm_pipeline import publish_window_hf_reference
    publish_window_hf_reference(kin_ion, sigma_result, static_head, meta, band_slices)
    return (kin_ion)


def _solve_qp_stage(
        V_q, band_slices, bispinor_v_q_path, centroid_indices, config, e_ref, enk_dft,
        head_resolver, input_dir, isdf, kin_ion, material_class, mesh_xy, meta, print0,
        qp_solver, quad, report, sigma_result, static_head_terms, sym, tensors_filename,
        wfn, wfns_sigma, wfns_transverse, *, stages):
    """Produce the QP Hamiltonian and optional self-consistency results.

    ``kin_ion`` ``None`` loads it here (the mean-field load opens one-shot
    stage 4, Quasiparticle bands)."""
    if stages.one_shot:
        stages.open(3 if stages.x_only else 4,
                    "Quasiparticle Hamiltonian and bands", name="gw_jax.qp_bands")
    if kin_ion is None:
        kin_ion = _load_kinetic_ionic_hamiltonian(
            band_slices, config, mesh_xy, meta, print0, wfn,
            sigma_result=sigma_result, static_head=static_head_terms)
    sc_result = None
    rotations_written = False
    final_static_head_terms = static_head_terms
    if qp_solver is QPSolver.SELF_CONSISTENT:
        from common import collectives as _coll
        from .screening import ScreeningDiagrams, coerce_screening_diagrams
        _v_sc = getattr(V_q, "values", V_q)
        _sc_hc = getattr(isdf, "head_channel", None)
        _sc_has_hc = (
            _sc_hc is not None
            and str(getattr(_sc_hc, "mode", "off")) != "off"
        )
        _sc_diagrams = coerce_screening_diagrams(
            getattr(getattr(config, "screening", None), "diagrams", ScreeningDiagrams.W_RPA)
        )
        _sc_is_bispinor = bool(getattr(config, "bispinor", False))
        _sc_supports_v_host = (
            (
                config.compute_mode in (
                    ComputeMode.GN_PPM,
                    ComputeMode.HL_PPM,
                    ComputeMode.COHSEX,
                    ComputeMode.X_ONLY,
                )
                or (
                    config.compute_mode is ComputeMode.TANGENTIAL
                    and _sc_diagrams is ScreeningDiagrams.W_RPA
                    and not _sc_is_bispinor
                )
            )
            and coerce_screening_diagrams(
                getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA)
            ) is ScreeningDiagrams.W_RPA
            and not uses_static_photon_response(config)
            and not _sc_has_hc
            and (
                config.compute_mode is ComputeMode.X_ONLY
                or (_sc_diagrams is ScreeningDiagrams.W_RPA and not _sc_is_bispinor)
            )
        )
        if _v_sc is not None and not _sc_supports_v_host:
            V_q = _materialize_v_to_device(V_q, isdf)
        from .sc_iteration import run_sc_driver
        try:
            with contextlib.nullcontext(stages.open(
                    2, "Self-consistent QSGW", name="gw_jax.sc_driver")) as _stage:
                # The chi0 time rules built so far (the minimax tau axis), under
                # the SC banner; the end-of-run block does not repeat them.
                from .production_report import log_chi_rules
                log_chi_rules()
                sc_result = run_sc_driver(
                    wfns_sigma, V_q, kin_ion,
                    V_q_hyb_sr=getattr(isdf, "V_q_hyb_sr", None),
                    V_q_scr=getattr(isdf, "V_q_scr", None),
                    hl_zeta_source=getattr(isdf, "hl_zeta_source", None),
                    wfns_transverse=wfns_transverse,
                    bispinor_v_q_path=bispinor_v_q_path, mu_bases=isdf.mu_bases,
                    photon_g0_vectors=isdf.photon_g0_vectors,
                    head_channel=getattr(isdf, 'head_channel', None),
                    wfn_fingerprint_binding=isdf.wfn_fingerprint_binding,
                    charge_zeta_identity=isdf.charge_zeta_identity,
                    quad=quad, e_ref=e_ref,
                    static_head_terms=static_head_terms,
                    head_resolver=head_resolver,
                    screening_model_fn=compute_screening_model,
                    config=config, meta=meta, mesh_xy=mesh_xy,
                    sym=sym, wfn=wfn, centroid_indices=centroid_indices,
                    band_slices=band_slices, input_dir=input_dir,
                    tensors_filename=tensors_filename,
                    enk_dft=enk_dft, material_class=material_class,
                    print_fn=print0, record_fn=report.progress)
                _maps = list(getattr(sc_result, "rms_history_ev", ()) or ())
                from .sc_report import last_run, sc_stage_verdict
                _stage.result(sc_stage_verdict(last_run(), n_fallback=len(_maps)))
        finally:
            _close_hl_zeta_source(isdf)
            _v_after = getattr(V_q, "values", V_q)
            if _v_after is not None and _coll.is_host_spill(_v_after):
                _coll.release_host_spill(_v_after)
            if hasattr(isdf, "V_qmunu"):
                isdf.V_qmunu = None
            _vh_after = getattr(isdf, "V_q_hyb_sr", None)
            if _vh_after is not None:
                _vh_after_val = getattr(_vh_after, "values", _vh_after)
                if _coll.is_host_spill(_vh_after_val):
                    _coll.release_host_spill(_vh_after_val)
                isdf.V_q_hyb_sr = None
        stages.open(3, "Quasiparticle bands and outputs", name="gw_jax.qp_bands")
        sigma_result = sc_result.sigma_result_dft
        sigma_total = sc_result.sigma_total_dft
        rotations_written = sc_result.rotations_written
        final_static_head_terms = sc_result.static_head_terms_dft
        if sigma_result.kset == SIGMA_KSET_STAR_WEDGE:
            from ffi import _services
            _services.ensure_on_path()
            from symmetry_maps import KStarMap
            _output_kstar = KStarMap.from_sym(sym, int(wfn.ntran))
            kin_ion = _output_kstar.select(kin_ion)
            enk_dft = _output_kstar.select(enk_dft)
    else:
        with timing.section("gw_jax.solve_qp"):
            sigma_total = solve_qp(
                qp_solver, sigma_result, kin_ion,
                config=config, mesh_xy=mesh_xy, print_fn=print0)
    return (enk_dft, final_static_head_terms, kin_ion, rotations_written, sc_result, sigma_result, sigma_total)


def _sigma_output_fields(
        config, enk_dft, final_static_head_terms, mesh_xy, qp_solver, sc_result,
        sigma_result, sigma_total):
    """Produce the existing Sigma fields and degenerate-state output averages."""
    sig_h   = sigma_result.v_h_kij_ry
    sig_h_scalar = sigma_result.v_h_scalar_kij_ry
    h_transverse = sigma_result.h_transverse_kij_ry
    sig_x   = sigma_result.sigma_x_kij_ry
    sig_sx  = sigma_result.sigma_sx_kij_ry
    sig_coh = sigma_result.sigma_coh_kij_ry
    photon_head_sigma_diag_tskn_ry = (
        sigma_result.photon_head_sigma_diag_tskn_ry)
    photon_head_sigma_basis = sigma_result.photon_head_sigma_basis
    sigma_lorentz_skij_ry = sigma_result.sigma_lorentz_skij_ry
    sigma_c_odd_at_dft_ev = sigma_result.sigma_c_odd_at_dft_diag_ev
    if photon_head_sigma_diag_tskn_ry is None:
        photon_head_sigma_diag_tskn_ry = np.zeros(
            (3, 3) + tuple(np.asarray(enk_dft).shape), dtype=np.complex128)
    sigma_omega_h5_path = sigma_result.sigma_omega_h5_path
    sigma_c_at_dft_ev   = sigma_result.sigma_c_at_dft_diag_ev
    omega_dft_rel_ev    = sigma_result.omega_dft_rel_ev
    e_eval_ev           = sigma_result.e_eval_ev
    efermi_dft_ev       = sigma_result.efermi_dft_ev
    # The omega-grid debug path (sigma_omega_grid_debug): the cube, its head
    # diagonal (the DFT-basis one under SC) and the grid, for the debug tables.
    grid_debug = None
    if sigma_result.sigma_c_omega_kij_ry is not None:
        grid_debug = dict(
            sigma_c_omega=sigma_result.sigma_c_omega_kij_ry,
            head_sigma_diag_w_kn_ry=(
                sc_result.head_sigma_diag_dft_w_kn_ry
                if qp_solver is QPSolver.SELF_CONSISTENT
                else sigma_result.head_sigma_diag_w_kn_ry),
            omega_grid_ev=(
                np.asarray(sigma_result.omega_grid_ev, dtype=np.float64)
                if sigma_result.omega_grid_ev is not None else None),
            omega_grid_ry=(
                np.asarray(sigma_result.omega_grid_ry, dtype=np.float64)
                if sigma_result.omega_grid_ry is not None else None))
    # The dynamic head at E_DFT (the on-shell ``dft0`` table), for the
    # debug tables; an SC run has no DFT-basis Sigma_c(E_DFT) on shell.
    head_at_dft_ry = None
    head = sigma_result.head_sigma_diag_w_kn_ry
    if (qp_solver is not QPSolver.SELF_CONSISTENT and head is not None
            and sigma_result.sigma_c_on_shell is not None):
        request = sigma_result.sigma_c_on_shell.request
        head_at_dft_ry = head.on_shell(request.tables_ry[request.slot("dft0")])[0]
    # Average extracted reporting arrays only. Keep every full operator
    # intact for diagonalization, including the one-shot Hamiltonian.
    sigma_c_at_dft_ev = _degen_avg(sigma_c_at_dft_ev, config, enk_dft, dtype=np.complex128)
    if final_static_head_terms is not None and not config.no_degen_averaging:
        import dataclasses
        final_static_head_terms = dataclasses.replace(
            final_static_head_terms,
            sigma_x_diag=_degen_avg(final_static_head_terms.sigma_x_diag, config, enk_dft, head=True),
            sigma_sx_diag=_degen_avg(final_static_head_terms.sigma_sx_diag, config, enk_dft, head=True),
            sigma_sx_minus_x_diag=_degen_avg(final_static_head_terms.sigma_sx_minus_x_diag, config, enk_dft, head=True),
            sigma_coh_diag=_degen_avg(final_static_head_terms.sigma_coh_diag, config, enk_dft, head=True),
        )
    head_at_dft_ry = _degen_avg(head_at_dft_ry, config, enk_dft, head=True)
    if grid_debug is not None and grid_debug["head_sigma_diag_w_kn_ry"] is not None:
        grid_debug["head_sigma_diag_w_kn_ry"] = _degen_avg(
            grid_debug["head_sigma_diag_w_kn_ry"], config, enk_dft, head=True)
    photon_head_sigma_diag_tskn_ry = _degen_avg(photon_head_sigma_diag_tskn_ry, config, enk_dft)
    sig_x_diag_ry = _degen_avg(
        _batched_static_diags_to_host((sig_x,), mesh_xy)[0], config, enk_dft)
    sigma_xc_at_dft_ev = (
        sig_x_diag_ry * RYD_TO_EV
        + sigma_c_at_dft_ev
        if sigma_c_at_dft_ev is not None else None)
    if (grid_debug is not None and grid_debug["head_sigma_diag_w_kn_ry"] is not None
            and grid_debug["omega_grid_ev"] is not None and omega_dft_rel_ev is not None
            and config.debug.sigma_freq_debug_output):
        # The grid's charge-head column: its head interpolated at E_DFT.
        from .qsgw_utils import interp_along_omega
        head_at_dft_ry = interp_along_omega(
            np.asarray(grid_debug["head_sigma_diag_w_kn_ry"]),
            np.asarray(grid_debug["omega_grid_ev"]), np.asarray(omega_dft_rel_ev),
            context="charge-head Sigma_c at E_DFT",
            print_fn=lambda *args, **kwargs: None)
    return (e_eval_ev, efermi_dft_ev, final_static_head_terms, grid_debug, h_transverse, head_at_dft_ry, omega_dft_rel_ev, photon_head_sigma_basis, photon_head_sigma_diag_tskn_ry, sig_coh, sig_h, sig_h_scalar, sig_sx, sig_x, sig_x_diag_ry, sigma_c_at_dft_ev, sigma_c_odd_at_dft_ev, sigma_lorentz_skij_ry, sigma_omega_h5_path, sigma_total, sigma_xc_at_dft_ev)


def _host_eigh_broadcast_rank0(H_qp: np.ndarray, mesh_xy) -> tuple[np.ndarray, np.ndarray]:
    """Run small host ``np.linalg.eigh(H_qp)`` on rank 0 only and broadcast ``(E, U)``.

    Prevents degenerate/sign-flip eigenvector gauge divergence across ranks when
    multiple processes rotate disjoint slices of ``WFN_qp.h5``.
    """
    import numpy as np
    from common.collectives import (
        agree_io_error,
        broadcast_from_process,
        process_count,
        process_rank,
    )

    nk_h, nb_h = int(H_qp.shape[0]), int(H_qp.shape[1])
    world = process_count()
    if world <= 1:
        e_loc, u_loc = np.linalg.eigh(H_qp)
        return (
            np.ascontiguousarray(e_loc, dtype=np.float64),
            np.ascontiguousarray(u_loc, dtype=np.complex128),
        )
    err = None
    e_loc = np.zeros((nk_h, nb_h), dtype=np.float64)
    u_loc = np.zeros((nk_h, nb_h, nb_h), dtype=np.complex128)
    if process_rank() == 0:
        try:
            e_r0, u_r0 = np.linalg.eigh(H_qp)
            e_loc = np.ascontiguousarray(e_r0, dtype=np.float64)
            u_loc = np.ascontiguousarray(u_r0, dtype=np.complex128)
        except BaseException as exc:  # noqa: BLE001
            err = exc
    agree_io_error(err, path="H_qp", stage="gw_jax.host_eigh_rank0")
    e_out = broadcast_from_process(e_loc, src_rank=0, mesh=mesh_xy)
    u_out = broadcast_from_process(u_loc, src_rank=0, mesh=mesh_xy)
    return e_out, u_out


def _diagonalize_qp_hamiltonian(
        band_slices, config, input_dir, kin_ion, mesh_xy, print0, qp_solver, sigma_total, wfn,
        sc_result=None, *, stages, sym=None, sigma_kset=None):
    """Produce the QP eigensystem and initialize output timing.

    SC: the accepted map's spectrum, as the SC driver wrote it to eqp0/eqp1
    (WFN_qp and the rotations are the SC driver's too); no second,
    unpartitioned eigh of kin_ion + Sigma_final, and no U.
    """
    _load_deps()
    if sc_result is not None:
        stages.result("QP bands of the accepted map")
        return (sc_result.qp_energies_ry, None, time.perf_counter())
    from common import sanity
    from distrib_la import Plan, mesh_platform
    from gw.sc_iteration import (
        qp_eigh,
        qp_hamiltonian_sum,
    )
    from lxkit import memory as _lx_mem
    _sc_cfg = getattr(config, "sc", None)
    _force_dist_qp = bool(
        getattr(_sc_cfg, "force_distributed_eigh", False)
        or (_lx_mem.force_distributed_la() and int(mesh_xy.size) > 1)
    )
    sanity.refuse_nonfinite("kin_ion (from kin_ion.h5)", kin_ion,
                            print_fn=print0,
                            detail="kin_ion.h5 is the mean-field side of H0; "
                                   "regenerate it from THIS run's input file.")
    sanity.refuse_nonfinite(
        "Σ_total (Σ_xc + V_H)", sigma_total, print_fn=print0,
        detail="A finite, well-conditioned pole set producing a non-finite "
               "Σ is a defect in the contraction or in what was handed to "
               "it, not a convergence problem.")
    if bool(getattr(config.screening, "w_imaginary_samples", False)):
        # Sigma_c from the samples of W is band-diagonal (gw.band_tail_samples), while Sigma_x and V_H are
        # matrices: their sum is no Hamiltonian to diagonalize.  The energies are its band diagonal, those
        # of eqp0.dat; no rotation is formed, and none is written.
        E_diag = np.asarray(_batched_static_diags_to_host(
            (qp_hamiltonian_sum(kin_ion, sigma_total, mesh_xy),), mesh_xy)[0]).real
        sanity.refuse_nonfinite("E_qp (band diagonal of H_QP)", E_diag, print_fn=print0)
        log.info(
            "Sigma_c from the samples of W is band-diagonal: the quasiparticle Hamiltonian is not diagonalized",
            extra=message(
                "w_imaginary_samples_diagonal", kind="NOTE",
                found=("written", "eqp0.dat, eqp1.dat, sigma_diag.dat and the band-diagonal data of sigma_mnk.h5"),
                needs="not written: /qp_rotations, sigma_c_kij_ev and sigma_total_kij_ev of sigma_mnk.h5, WFN_qp.h5",
                fix="set w_imaginary_samples = false for a run whose rotations or matrices of Sigma are read afterwards"))
        stages.result("band-diagonal QP energies written")
        return (E_diag, None, time.perf_counter())
    with timing.section("gw_jax.qp_eigh") as _sec_eigh:
        # All one-shot and QSGW QP solves route through canonical qp_eigh
        # (rank-0 LAPACK + broadcast for small stacks, distributed face above).
        H_qp = qp_hamiltonian_sum(kin_ion, sigma_total, mesh_xy)
        E_full, U_full = qp_eigh(
            H_qp, mesh_xy=mesh_xy, config=config, print_fn=print0)
        _is_host_qp = isinstance(U_full, np.ndarray)
        _route = "replicated" if _is_host_qp else "distributed-face"
        _ws = (int(np.prod(H_qp.shape)) * int(H_qp.dtype.itemsize) * 3
               if _is_host_qp else
               int(np.prod(H_qp.shape)) * int(H_qp.dtype.itemsize) * 3 // max(1, int(mesh_xy.size)))
        _reason = (f"nb={int(H_qp.shape[-1])} <= 128 host LAPACK (rank-0 + bcast)"
                   if _is_host_qp else
                   ("auto (forced)" if _force_dist_qp else "auto (nb > 128 / sharded)"))
        Plan.record_routing_decision(
            stage="gw_jax.qp_bands", op="qp_eigh",
            shape=f"{tuple(H_qp.shape)} {H_qp.dtype}", workspace_bytes=_ws,
            room_bytes=None, route=_route, reason=_reason,
            platform=mesh_platform(mesh_xy))
        _sec_eigh.watch(E_full, U_full)
    _nk_qp = int(np.shape(E_full)[0])
    _nk_full = int(np.prod(np.asarray(wfn.kgrid).reshape(-1)[:3]))
    _nk_ibz = int(np.shape(np.asarray(wfn.kpoints))[0])
    _kset = ("full-BZ k" if _nk_qp == _nk_full else
             "IBZ k" if _nk_qp == _nk_ibz else "k")
    _nb_qp = int(np.shape(E_full)[1])
    _band_span = (f"[{int(band_slices.b0) + 1}:{int(band_slices.b3)}]"
                  if band_slices is not None else f"[1:{_nb_qp}]")
    from common.production_report import emit_milestone
    emit_milestone(
        f"Diagonalized full-matrix H(QP) on {_nk_qp} {_kset}",
        elapsed_s=_sec_eigh.elapsed,
        details=(
            ("matrix", f"{_nb_qp} x {_nb_qp} Hermitian per k (bands {_band_span})"),
        ),
    )
    stages.result("H(QP) diagonalized and outputs written")
    sanity.refuse_nonfinite(
        "E_qp (eigh of H_QP)", E_full, print_fn=print0,
        detail="LAPACK returns without complaining on a NaN-bearing matrix, "
               "so this is the last place a NaN spectrum can be stopped "
               "before eqp0/eqp1/WFN_qp.h5.")
    _t_out = time.perf_counter()
    if config.debug.write_wfn_h5:
        write_qp_wfn_oneshot(
            U_full, E_full, wfn=wfn, band_slices=band_slices,
            input_dir=input_dir, qp_solver=qp_solver, mesh=mesh_xy,
            sym=sym, sigma_kset=sigma_kset,
            print_fn=print0)
    return (E_full, U_full, _t_out)


def _sigma_diagnostic_fields(
        config, enk_dft, final_static_head_terms, h_transverse, head_at_dft_ry,
        mesh_xy, mode, photon_head_sigma_diag_tskn_ry,
        sig_coh, sig_h, sig_h_scalar, sig_sx, sigma_c_at_dft_ev,
        sigma_lorentz_skij_ry, sigma_xc_at_dft_ev, grid_debug=None, sigma_result=None,
        sigma_c_odd_at_dft_ev=None):
    """Produce the existing host diagnostic diagonals and head-sector split
    (and, under sigma_omega_grid_debug, the grid's: :func:`_grid_debug_diagonals`)."""
    sigma_c_omega_diag_ev, omega_rel_ev, sigma_c_odd_at_dft_ev = _grid_debug_diagonals(
        grid_debug, config, enk_dft, mesh_xy, sigma_result, sigma_c_odd_at_dft_ev)
    sigma_c_diag_at_dft_ry = (
        sigma_c_at_dft_ev / RYD_TO_EV
        if (mode.is_dynamic and sigma_c_at_dft_ev is not None)
        else None
    )
    head_sigma_split_skn_ry = None
    if config.bispinor and config.debug.sigma_freq_debug_output:
        head_sigma_split_skn_ry = np.asarray(
            photon_head_sigma_diag_tskn_ry[1]
            + photon_head_sigma_diag_tskn_ry[2]).copy()
        charge_head = None
        if final_static_head_terms is not None:
            if mode is ComputeMode.X_ONLY or mode.is_dynamic:
                charge_head = np.asarray(final_static_head_terms.sigma_x_diag)
            else:
                charge_head = np.asarray(
                    final_static_head_terms.sigma_sx_diag
                    + final_static_head_terms.sigma_coh_diag)
            if charge_head.ndim == 1:
                charge_head = np.broadcast_to(
                    charge_head, np.asarray(enk_dft).shape)
        if mode.is_dynamic and head_at_dft_ry is not None:
            charge_head = (head_at_dft_ry if charge_head is None
                           else charge_head + head_at_dft_ry)
        if charge_head is not None:
            head_sigma_split_skn_ry[0] += charge_head
    _zero_diag = (
        np.zeros(tuple(np.shape(enk_dft)), dtype=np.complex128)
        if (sig_sx is None or sig_coh is None) else None)
    _diag_batch = _batched_static_diags_to_host(
        (sig_sx, sig_coh, sig_h, None if sig_h_scalar is sig_h else sig_h_scalar, h_transverse),
        mesh_xy,
    )
    sig_sx_diag_ry = _zero_diag.copy() if sig_sx is None else _diag_batch[0]
    sig_coh_diag_ry = _zero_diag.copy() if sig_coh is None else _diag_batch[1]
    sig_h_diag_ry = _diag_batch[2]
    sig_h_scalar_diag_ry = sig_h_diag_ry if sig_h_scalar is sig_h else _diag_batch[3]
    h_transverse_diag_ry = None if h_transverse is None else _diag_batch[4]
    if not config.no_degen_averaging:
        (sig_sx_diag_ry, sig_coh_diag_ry, sig_h_scalar_diag_ry,
         h_transverse_diag_ry) = (
            _degen_avg(d, config, enk_dft)
            for d in (sig_sx_diag_ry, sig_coh_diag_ry,
                      sig_h_scalar_diag_ry, h_transverse_diag_ry))
        sig_h_diag_ry = (sig_h_scalar_diag_ry if h_transverse_diag_ry is None
                         else sig_h_scalar_diag_ry + h_transverse_diag_ry)
    sigma_lorentz_diag_skn_ry = None
    if sigma_lorentz_skij_ry is not None:
        sigma_lorentz_diag_skn_ry = _degen_avg(
            np.stack(_batched_static_diags_to_host(
                tuple(sigma_lorentz_skij_ry[sector] for sector in range(3)), mesh_xy)),
            config, enk_dft)
        if mode.is_dynamic and sigma_xc_at_dft_ev is not None:
            _output_total_ry = np.asarray(sigma_xc_at_dft_ev) / RYD_TO_EV
            sigma_lorentz_diag_skn_ry[0] = (
                _output_total_ry - sigma_lorentz_diag_skn_ry[1]
                - sigma_lorentz_diag_skn_ry[2])
    return (h_transverse_diag_ry, head_sigma_split_skn_ry, sig_coh_diag_ry, sig_h_diag_ry, sig_h_scalar_diag_ry, sig_sx_diag_ry, sigma_c_diag_at_dft_ry, sigma_lorentz_diag_skn_ry, omega_rel_ev, sigma_c_odd_at_dft_ev, sigma_c_omega_diag_ev)


def _grid_debug_diagonals(grid_debug, config, enk_dft, mesh_xy, sigma_result,
                          sigma_c_odd_at_dft_ev):
    """The omega-grid debug path's host diagonals (``sigma_omega_grid_debug``).

    ``(sigma_c_omega_diag_ev, omega_rel_ev, sigma_c_odd_at_dft_ev)``: the
    cube's (n_omega, nk, nb) diagonal in eV for the eqp assembly's C(omega)
    curve, its grid, and the odd diagonal averaged within degenerate sets as
    the curve is.  ``(None, None, sigma_c_odd_at_dft_ev)`` on shell.
    """
    if grid_debug is None:
        return None, None, sigma_c_odd_at_dft_ev
    # The (n_omega, nk, nb) diagonal is read only by the writers, which
    # run on the reporting rank: the other ranks keep no host copy.
    sigma_c_omega_diag_ev = extract_sigma_diag_logical(
        grid_debug["sigma_c_omega"], mesh_xy,
        band_axis=sigma_result.sigma_band_axis,
        host=jax.process_index() == 0)
    if sigma_c_omega_diag_ev is not None:
        sigma_c_omega_diag_ev = _degen_avg(sigma_c_omega_diag_ev * RYD_TO_EV, config, enk_dft)
    sigma_c_odd_at_dft_ev = _degen_avg(sigma_c_odd_at_dft_ev, config, enk_dft)
    return sigma_c_omega_diag_ev, grid_debug["omega_grid_ev"], sigma_c_odd_at_dft_ev


def _attach_raw_sigma(results, config, enk_dft, sigma_result):
    """Carry the on-shell eqp operand and its raw (no band tail) twin, averaged.

    Same degenerate-set averaging as ``_sigma_output_fields`` applies to the
    extrapolated diagonals, so the raw columns equal an extrapolation-off run's.
    """
    import dataclasses
    if sigma_result.sigma_c_omega_kij_ry is not None:
        # The omega grid (sigma_omega_grid_debug): the raw C(omega) curve and
        # its Sigma_c(E_DFT), conditioned as the main pair.
        raw_omega_ry = sigma_result.sigma_c_omega_diag_unextrap_ry
        raw_at_dft_ev = sigma_result.sigma_c_at_dft_diag_unextrap_ev
        if raw_omega_ry is None or raw_at_dft_ev is None:
            return results
        raw_omega_ev = _degen_avg(np.asarray(raw_omega_ry) * RYD_TO_EV, config, enk_dft)
        raw_at_dft_ev = _degen_avg(
            np.asarray(raw_at_dft_ev, dtype=np.complex128), config, enk_dft)
        return dataclasses.replace(
            results, sigma_c_omega_diag_raw_ev=raw_omega_ev,
            sigma_c_diag_at_dft_raw_ry=raw_at_dft_ev / RYD_TO_EV)
    return dataclasses.replace(
        results,
        sigma_c_on_shell_diag=_averaged_on_shell(
            sigma_result.sigma_c_on_shell_diag, config, enk_dft),
        sigma_c_on_shell_diag_raw=_averaged_on_shell(
            sigma_result.sigma_c_on_shell_diag_unextrap, config, enk_dft))


def _averaged_on_shell(operand, config, enk_dft):
    """An on-shell eqp operand averaged within degenerate sets (None passes through).

    Its three complex rows (``eqp_bgw.ON_SHELL_AT_DFT`` ... ``ON_SHELL_DSIGMA``)
    are averaged, so Z is formed from the averaged derivative; the coverage
    row is a per-state fact.
    """
    if operand is None or config.no_degen_averaging:
        return operand
    rows = [_degen_avg(row, config, enk_dft, dtype=np.complex128) for row in operand[:3]]
    return np.stack(rows + [operand[3]])


def _is_sharded_operator(arr) -> bool:
    sh = getattr(arr, "sharding", None)
    spec = getattr(sh, "spec", None)
    return spec is not None and any(p is not None for p in spec)


def _assemble_gw_results(
        E_full, U_full, band_slices, config, e_eval_ev, efermi_dft_ev, enk_dft,
        h_transverse, h_transverse_diag_ry, kin_ion, mode,
        photon_head_sigma_basis, photon_head_sigma_diag_tskn_ry, qp_solver, sig_coh,
        sig_coh_diag_ry, sig_h, sig_h_diag_ry, sig_h_scalar, sig_h_scalar_diag_ry, sig_sx,
        sig_sx_diag_ry, sig_x, sig_x_diag_ry, sigma_c_diag_at_dft_ry, sigma_c_odd_at_dft_ev,
        sigma_lorentz_diag_skn_ry, sigma_omega_h5_path, sigma_result,
        sigma_xc_at_dft_ev, tensors_filename, sigma_c_omega_diag_ev=None, omega_rel_ev=None,
        mesh_xy=None):
    """Produce the existing GW result record from resolved output fields."""
    _kin_mesh = (mesh_xy if mesh_xy is not None
                 else getattr(getattr(kin_ion, "sharding", None), "mesh", None))
    if _is_sharded_operator(kin_ion) and _kin_mesh is not None:
        kin_ion_diag_ry = _batched_static_diags_to_host((kin_ion,), _kin_mesh)[0]
        kin_ion_out = kin_ion
    else:
        kin_ion_out = np.asarray(_fast_host_array(kin_ion))
        kin_ion_diag_ry = np.diagonal(kin_ion_out, axis1=1, axis2=2)
    u_qp_out = (None if U_full is None else
                (U_full if _is_sharded_operator(U_full)
                 else np.asarray(_fast_host_array(U_full))))
    results = GWResults(
        sig_sx=sig_sx,
        sig_coh=sig_coh,
        sig_h=sig_h,
        sig_h_scalar=sig_h_scalar,
        h_transverse=h_transverse,
        sig_x=sig_x,
        sig_sx_diag_ry=sig_sx_diag_ry,
        sig_coh_diag_ry=sig_coh_diag_ry,
        sig_h_diag_ry=sig_h_diag_ry,
        sig_h_scalar_diag_ry=sig_h_scalar_diag_ry,
        h_transverse_diag_ry=h_transverse_diag_ry,
        sig_x_diag_ry=sig_x_diag_ry,
        kin_ion_diag_ry=kin_ion_diag_ry,
        E_qp_ry=np.asarray(_fast_host_array(E_full)),
        U_qp=u_qp_out,
        E_dft_ry=np.asarray(_fast_host_array(enk_dft)),
        kin_ion_ry=kin_ion_out,
        band_start=band_slices.b0,
        band_stop=band_slices.b3,
        use_ppm=mode.is_dynamic,
        self_consistent=qp_solver is QPSolver.SELF_CONSISTENT,
        sigma_kset=sigma_result.kset,
        sigma_c_diag_at_dft_ry=sigma_c_diag_at_dft_ry,
        sigma_c_omega_diag_ev=sigma_c_omega_diag_ev,
        omega_rel_ev=omega_rel_ev,
        sigma_xc_at_dft_ev=sigma_xc_at_dft_ev,
        e_eval_ev=e_eval_ev,
        efermi_ev=efermi_dft_ev,
        sigma_omega_h5_path=sigma_omega_h5_path,
        tensors_filename=tensors_filename,
        photon_head_sigma_diag_tskn_ry=np.asarray(
            photon_head_sigma_diag_tskn_ry),
        photon_head_sigma_basis=photon_head_sigma_basis,
        sigma_lorentz_diag_skn_ry=sigma_lorentz_diag_skn_ry,
        sigma_c_odd_diag_at_dft_ry=(
            None if sigma_c_odd_at_dft_ev is None
            else np.asarray(sigma_c_odd_at_dft_ev) / RYD_TO_EV),
    )
    return _attach_raw_sigma(results, config, enk_dft, sigma_result)


def _write_gw_results(
        _t_out, config, e_eval_ev, final_static_head_terms, grid_debug, head_at_dft_ry,
        input_dir, meta, omega_dft_rel_ev, print0, qp_solver,
        results, rotations_written, sym, wfn, *, sigma_result, band_slices,
        one_shot, mesh_xy=None):
    """Write the QP and diagnostic results on the reporting rank.

    When ``results.U_qp`` stays 2-D band-sharded on ``mesh_xy``, writes
    ``qp_wfn_rotations.h5`` collectively through ``SlabIO`` across all ranks
    before the rank-0 text writers so ``U_qp`` is never gathered to host.
    """
    _load_deps()
    _collective_rot = (
        not rotations_written
        and results.U_qp is not None
        and _is_sharded_operator(results.U_qp)
        and mesh_xy is not None
    )
    if _collective_rot:
        from ffi import _services as _svc
        from .gw_config import qp_solver_semantics
        from .sc_iteration import write_qp_rotations_artifact
        _svc.ensure_on_path()
        import symmetry_maps as _sm
        semantics = qp_solver_semantics(qp_solver)
        rotation_U = results.U_qp
        rotation_E = np.asarray(results.E_qp_ry)
        if results.sigma_kset == SIGMA_KSET_STAR_WEDGE:
            rotation_U = _sm.unfold_star_wedge_to_full_bz(sym, rotation_U)
            rotation_E = np.asarray(_sm.unfold_star_wedge_to_full_bz(sym, rotation_E))
        from file_io.paths import SIGMA_MNK_FILENAME
        from file_io.qp_wfn import QP_ROTATIONS_GROUP
        _t_rot = time.perf_counter()
        _rot_path = (
            getattr(results, "sigma_omega_h5_path", None)
            or os.path.join(input_dir, SIGMA_MNK_FILENAME)
        )
        write_qp_rotations_artifact(
            _rot_path,
            U_mnk=rotation_U, E_qp_ry=rotation_E,
            band_start=results.band_start, band_stop=results.band_stop,
            sym=sym, wfn=wfn, kgrid=meta.kgrid,
            k_storage=config.qp_rotations_k_storage,
            print_fn=print0, mesh=mesh_xy,
            qp_solver=getattr(qp_solver, "value", qp_solver),
            qp_energy_definition=semantics.energy_definition,
            sigma_eval_provenance=semantics.sigma_evaluation_provenance,
            nspinor=(int(wfn.nspinor) if getattr(wfn, "nspinor", None) is not None else None),
            bispinor=bool(config.bispinor),
            group=QP_ROTATIONS_GROUP)
        from common.production_report import emit_file_written
        _u_sh = " x ".join(str(int(d)) for d in np.shape(rotation_U))
        _e_sh = " x ".join(str(int(d)) for d in np.shape(rotation_E))
        emit_file_written(
            f"{os.path.basename(_rot_path)} (/{QP_ROTATIONS_GROUP})",
            os.path.abspath(_rot_path),
            elapsed_s=time.perf_counter() - _t_rot,
            dims=f"U_mnk ({_u_sh}), E_qp ({_e_sh})",
        )
        rotations_written = True
    from common.collectives import rank0_transaction

    def _write_rank0_outputs():
        write_freq_debug(
            results, config=config,
            static_head_terms=final_static_head_terms,
            omega_dft_rel_ev=omega_dft_rel_ev,
            head_at_dft_ry=head_at_dft_ry,
            head_sigma_diag_w_kn_ry=(None if grid_debug is None
                                     else grid_debug["head_sigma_diag_w_kn_ry"]),
            omega_grid_ry=None if grid_debug is None else grid_debug["omega_grid_ry"],
            sym=sym, file_sym=wfn.symmetry(),
            e_eval_ev=e_eval_ev,
            print_fn=print0,
        )
        write_qsgw_qp_ladders(
            results, config=config,
            e_qp_ry=results.E_qp_ry,
            omega_grid_ev=None if grid_debug is None else grid_debug["omega_grid_ev"],
            sigma_c_omega=None if grid_debug is None else grid_debug["sigma_c_omega"],
            print_fn=print0,
        )
        write_results(
            results,
            sigma_diag_file=config.paths.sigma_diag_file,
            eqp0_file=config.paths.eqp0_file,
            eqp1_file=config.paths.eqp1_file,
            input_dir=input_dir,
            kgrid=meta.kgrid,
            sym=sym,
            wfn=wfn,
            degeneracy_policy=(
                "disabled" if config.no_degen_averaging else "bgw_average"),
            degeneracy_tol_ry=float(config.degen_avg_tol_ry),
            write_qp_rotations=not rotations_written and results.U_qp is not None,
            qp_rotations_k_storage=config.qp_rotations_k_storage,
            qp_solver=qp_solver,
            bispinor=bool(config.bispinor),
            print_fn=print0,
        )
        if (one_shot and bool(getattr(config.screening, "w_imaginary_samples", False))
                and results.sigma_omega_h5_path):
            # Band-diagonal Sigma_c (gw.band_tail_samples): its matrix and that of the total Sigma leave
            # the file, after the receipt of the eqp files has read its k tables from them.
            from file_io.sigma_output import drop_sigma_matrices_h5
            _dropped = drop_sigma_matrices_h5(results.sigma_omega_h5_path)
            log.info("  %s: %s removed, Sigma_c is known on the band diagonal only",
                     os.path.basename(results.sigma_omega_h5_path), " and ".join(_dropped) or "no matrix")
        timing.record("gw_jax.output", time.perf_counter() - _t_out)

    rank0_transaction(
        input_dir, stage="gw_jax.write_results", write=_write_rank0_outputs,
    )
    if one_shot:
        write_oneshot_sigma_lorentz(
            config, input_dir, sigma_result, sym, band_slices, print0)


def _record_process_wall(_pre_main, _t_main):
    """Record the pre-main rows and return the complete process wall time."""
    if _pre_main is not None:
        _phases = RUNTIME.facts.get("elapsed", {})
        for _phase, _secs in sorted(_phases.items()):
            if _phase != "total":
                timing.record(f"gw_jax.runtime_stack.{_phase}", _secs)
        timing.record("gw_jax.imports",
                      max(_pre_main - _phases.get("total", 0.0), 0.0))
    return time.perf_counter() - _t_main + (_pre_main or 0.0)


def _close_timing(_pre_main, _t_main, meta, print0, report=None):
    """Produce the complete process wall time and timing decomposition."""
    _wall = _record_process_wall(_pre_main, _t_main)
    # Every process: the stage-memory table's max and min over ranks, plus
    # cross-rank I/O health totals before any rank-0 report writes begin.
    timing.gather_peaks()
    try:
        from file_io._rank_local_scratch import gather_io_health_stats
        _gathered_io = gather_io_health_stats()
        if report is not None and hasattr(report, "set_io_health_stats"):
            report.set_io_health_stats(_gathered_io)
    except Exception as exc:  # noqa: BLE001 — observability never kills a run
        log.debug("io health stats gather skipped: %s", exc)
    if meta.rank == 0 and debug_print_enabled():
        timing.report(print_fn=print0, title="--- Timing ---", wall=_wall)
    return (_wall)


def _report_end(report, wall) -> None:
    """Timings and warnings, the last sections of every report."""
    report.timings(timing.records(), wall=wall)
    report.warnings()


def _forces_file_rows(*, args, config, input_dir, tensors_filename, report):
    """Produce the report file table for a ``forces_only`` run (rank 0 only)."""
    from common.collectives import _rank_local_io, process_rank
    if process_rank() != 0:
        return []
    with _rank_local_io():
        rows = []
        if args is not None and getattr(args, "input", None):
            rows.append(("input deck", "read", args.input))
        paths = getattr(config, "paths", None) if config is not None else None
        if paths is not None:
            if getattr(paths, "wfn_file", None):
                rows.append(("DFT wavefunctions", "read", paths.wfn_file))
            if getattr(paths, "centroids_file", None):
                rows.append(("ISDF interp. points", "read", paths.centroids_file))
        base_dir = (
            str(input_dir)
            if input_dir
            else (str(getattr(config, "input_dir", None) or ".") if config is not None else ".")
        )
        if tensors_filename and os.path.exists(tensors_filename):
            rows.append((
                "ISDF interactions (V, W0)",
                "read" if (config is not None and getattr(config, "restart", False)) else "written",
                tensors_filename,
            ))
        forces_cfg = getattr(config, "forces", None) if config is not None else None
        rpa_path = os.path.join(base_dir, "rpa_forces.dat")
        if (forces_cfg is not None and bool(getattr(forces_cfg, "rpa", False))) or os.path.exists(rpa_path):
            rows.append((
                "RPA ground-state forces",
                "written" if os.path.exists(rpa_path) else "absent",
                rpa_path,
            ))
        has_density_cfg = bool(
            forces_cfg is not None
            and (getattr(forces_cfg, "density_file", "") or getattr(forces_cfg, "density_files", ()))
        )
        dens_path = os.path.join(base_dir, "gw_density_forces.dat")
        if has_density_cfg or os.path.exists(dens_path):
            rows.append((
                "GW carrier/exciton forces",
                "written" if os.path.exists(dens_path) else "absent",
                dens_path,
            ))
        forces_h5_path = os.path.join(base_dir, "forces.h5")
        if (
            forces_cfg is not None
            and (bool(getattr(forces_cfg, "rpa", False)) or has_density_cfg)
        ) or os.path.exists(forces_h5_path):
            rows.append((
                "Structured forces (HDF5)",
                "written" if os.path.exists(forces_h5_path) else "absent",
                forces_h5_path,
            ))
        if report is not None and getattr(report, "path", None):
            rows.append(("calculation report", "written", report.path))
        return rows


def _finish_after_forces(
    _pre_main, _t_main, meta, print0, report, *,
    args=None, config=None, input_dir=None, tensors_filename=None,
    V_q=None, isdf=None,
) -> int:
    """The end of a run with ``forces_only``."""
    if V_q is not None:
        from common import collectives as _coll
        _coll.release_host_spill(getattr(V_q, "values", V_q))
    if isdf is not None and hasattr(isdf, "V_qmunu"):
        if isdf.V_qmunu is not None and isdf.V_qmunu is not V_q:
            from common import collectives as _coll
            _coll.release_host_spill(getattr(isdf.V_qmunu, "values", isdf.V_qmunu))
        isdf.V_qmunu = None
    wall = _close_timing(_pre_main, _t_main, meta, print0, report=report)
    _report_end(report, wall)
    if args is not None or config is not None or input_dir is not None:
        _force_rows = _forces_file_rows(
            args=args, config=config, input_dir=input_dir,
            tensors_filename=tensors_filename, report=report,
        )
        report.files(_force_rows)
    report.finish(wall=wall)
    return 0


def _report_final_observables(
        E_full, band_slices, config, enk_dft, head_sigma_split_skn_ry,
        q0_certificates, report, sig_x_diag_ry, sigma_c_at_dft_ev, sigma_c_odd_at_dft_ev,
        sigma_lorentz_diag_skn_ry, sigma_result, *, sym=None, wfn=None, material_class=None):
    """Emit end-of-run quadrature summary and structured RESULTS (including
    metal, bispinor Lorentz sector, and TR-odd sub-tables)."""
    if q0_certificates:
        _q0_cert = max(q0_certificates, key=lambda item: item.final_error_ratio)
        log.debug(
            "Slab WS cert   : exact q=0 charge-head cubature; "
            f"orders={_q0_cert.orders}; nodes={_q0_cert.physical_counts}; "
            f"polygon_edges={_q0_cert.polygon_edges}; evaluations="
            f"{len(q0_certificates)}; max_final_error_ratio="
            f"{_q0_cert.final_error_ratio:.3e} (<=1 required)")
    _sc = config.qp_solver.value == "self_consistent"
    report.quadrature(self_consistent=_sc)
    # A no-op when the Self-energy stage showed it (one-shot).
    report.sigma_coverage(
        config=config, band_slices=band_slices, enk_dft_ry=enk_dft,
        sigma_result=sigma_result, final=True)
    # SC: the loop's record (read only on an SC run; see gw.sc_report.last_run).
    from .sc_report import last_run
    report.results(
        band_slices=band_slices, e_dft_ry=enk_dft, e_qp_ry=E_full,
        config=config, sym=sym, wfn=wfn, sigma_result=sigma_result,
        sc_run=last_run() if _sc else None,
        material_class=material_class,
        sigma_lorentz_diag_skn_ry=sigma_lorentz_diag_skn_ry,
        head_sigma_split_skn_ry=head_sigma_split_skn_ry,
        sigma_c_odd_at_dft_ev=sigma_c_odd_at_dft_ev,
        sig_x_diag_ry=sig_x_diag_ry,
        sigma_c_at_dft_ev=sigma_c_at_dft_ev)


def _published_artifacts(rows):
    """Refuse to call a run completed while an artifact is unpublished.

    A run that prints the completion line while an artifact is missing or
    still inside a collective write transaction is not a usable run: on
    2026-09-19 the converged Fe runs 10p/10q/10r each printed the line and
    left ``sigma_mnk.h5`` at ``lorrax_io_committed = 0``.  Rows are
    ``(label, path, required)``; a present file carrying the commit receipt
    dataset must read 1.

    Rank 0 alone opens the files and every rank receives its manifest and
    verdict (``common.collectives.rank0_read``, which is also the barrier
    after the writers' close). Each rank used to open them itself: on a
    4-node QSGW run (NiO, 600 bands, 2026-11-12) rank 9 of 16 failed this
    gate while rank 0's manifest, the only one logged, was clean, the
    concurrent-reopen race ``rank0_read`` documents.
    """
    _load_deps()
    from common.collectives import rank0_read

    def manifest():
        from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
        ok, lines = True, []
        for row in rows:
            label, path, required = row[:3]
            req_group = row[3] if len(row) > 3 else None
            if path is None:
                lines.append(f"    {label}: not requested")
                continue
            path = str(path)
            if not os.path.exists(path):
                lines.append(f"    {label}: {'MISSING' if required else 'absent'} ({path})")
                ok = ok and not required
                continue
            state = "present"
            try:
                with open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S) as h5:
                    if "lorrax_io_committed" in h5:
                        committed = int(np.asarray(h5["lorrax_io_committed"])[0])
                        state = f"committed={committed}"
                        if committed != 1:
                            ok = False
                    if req_group is not None and req_group not in h5:
                        state = f"{state}, missing /{req_group}"
                        if required:
                            ok = False
            except Exception as exc:              # unreadable is not published
                state = f"unreadable ({type(exc).__name__})"
                ok = False
            lines.append(f"    {label}: {state} ({path})")
        return {"ok": ok, "lines": lines}

    key = next((str(row[1]) for row in rows if row[1] is not None), "gw_artifacts")
    got = rank0_read(key, stage="gw.published_artifacts", read=manifest)
    log.debug("  published artifacts:")
    for line in got["lines"]:
        log.debug(line)
    return bool(got["ok"])


def _report_file_rows(args, config, input_dir, report, sigma_omega_h5_path, tensors_filename,
                      sigma_result=None):
    """Produce the report rows for consumed and generated files (rank 0 only)."""
    from common.collectives import _rank_local_io, process_rank
    if process_rank() != 0:
        return []
    with _rank_local_io():
        return _report_file_rows_rank0(
            args, config, input_dir, report, sigma_omega_h5_path, tensors_filename,
            sigma_result=sigma_result,
        )


def _report_file_rows_rank0(args, config, input_dir, report, sigma_omega_h5_path, tensors_filename,
                            sigma_result=None):
    raw_columns = getattr(
        sigma_result, "sigma_c_at_dft_diag_unextrap_ev", None) is not None
    from file_io.paths import (
        ONEBODY_FILENAME,
        SIGMA_MNK_FILENAME,
        resolve_qp_rotations_path,
        resolve_v_bispinor_path,
        resolve_zeta_path,
    )
    _ob_path = str(getattr(config.paths, "onebody_file", "") or "").strip()
    if not _ob_path and os.path.isfile(os.path.join(input_dir, ONEBODY_FILENAME)):
        _ob_path = os.path.join(input_dir, ONEBODY_FILENAME)
    _dip_path = (
        _ob_path if (_ob_path and os.path.isfile(_ob_path))
        else os.path.join(input_dir, "dipole.h5")
    )
    _rot_display = (
        sigma_omega_h5_path
        if (sigma_omega_h5_path and os.path.exists(sigma_omega_h5_path))
        else resolve_qp_rotations_path(input_dir)
    )
    _same_ob = (
        bool(config.paths.kin_ion_file)
        and bool(_dip_path)
        and os.path.realpath(str(config.paths.kin_ion_file)) == os.path.realpath(str(_dip_path))
    )
    _same_sig = (
        bool(sigma_omega_h5_path)
        and bool(_rot_display)
        and os.path.realpath(str(sigma_omega_h5_path)) == os.path.realpath(str(_rot_display))
    )
    _file_rows = [
        ("input deck", "read", args.input),
        ("DFT wavefunctions", "read", config.paths.wfn_file),
        ("ISDF interp. points", "read", config.paths.centroids_file),
    ]
    if _same_ob:
        _file_rows.append(("one-body H0 & dipoles", "read", config.paths.kin_ion_file))
    else:
        _file_rows.append(("one-body / kin_ion", "read", config.paths.kin_ion_file))
        _file_rows.append(("long-wave dipoles", "read" if os.path.exists(_dip_path) else "absent", _dip_path))
    _file_rows.extend([
        # Its raw (no band tail) columns are named under Dynamic Sigma.
        ("self-energy table" + (" (+ raw columns)" if raw_columns else ""),
         "written" if os.path.exists(
            config.paths.sigma_diag_file) else "absent",
         config.paths.sigma_diag_file),
        (EQP0_FILE_ROLE,
         "written" if os.path.exists(config.paths.eqp0_file)
         else "absent", config.paths.eqp0_file),
        (EQP1_FILE_ROLE,
         "written" if os.path.exists(
            config.paths.eqp1_file) else "absent", config.paths.eqp1_file),
        ("band-diagonal Sigma (no matrices of Sigma_c, no QP rotations)"
         if bool(getattr(config.screening, "w_imaginary_samples", False))
         else "off-diagonal Sigma & QP rotations"
         if _same_sig
         else (f"{QP_ROTATIONS_FILE_ROLE} (/qp_rotations)"
               if os.path.basename(_rot_display) == SIGMA_MNK_FILENAME else QP_ROTATIONS_FILE_ROLE),
         "written" if os.path.exists(_rot_display) else "absent",
         _rot_display),
    ])
    _in_end = 4 if _same_ob else 5
    if os.path.exists(config.paths.parallel_transport_file) and (
            os.path.realpath(str(config.paths.parallel_transport_file))
            != os.path.realpath(str(config.paths.kin_ion_file))):
        _file_rows.insert(_in_end, ("Berry curvature [A_k, Sigma_k]", "read",
                              config.paths.parallel_transport_file))
    if config.restart or (getattr(config, "write_restart_tensors", True)
                          and os.path.exists(tensors_filename)):
        _file_rows.insert(_in_end, ("ISDF interactions (V, W0)",
                              "read" if config.restart else "written", tensors_filename))
    _tmp_dir = os.path.dirname(tensors_filename)
    _zeta_h5 = resolve_zeta_path(_tmp_dir, mu_l=0, for_write=False)
    if os.path.exists(_zeta_h5):
        _file_rows.insert(_in_end, ("ISDF zeta basis",
                              "read" if (config.restart and not bool(config.write_zeta_file)) else "written",
                              _zeta_h5))
    if config.bispinor:
        for _mu_l in (1, 2, 3):
            _zt = resolve_zeta_path(_tmp_dir, mu_l=_mu_l, for_write=False)
            if os.path.exists(_zt):
                _file_rows.append((f"transverse zeta (mu_L={_mu_l})",
                                   "read" if (config.restart and not bool(config.write_zeta_file)) else "written",
                                   _zt))
        _vq_bi = resolve_v_bispinor_path(_tmp_dir, for_write=False)
        if os.path.exists(_vq_bi):
            _file_rows.append(("4-current bare Coulomb V_q",
                               "read" if config.restart else "written", _vq_bi))
        _hall_f = getattr(config.paths, "static_gauge_hall_file", None)
        if _hall_f and os.path.exists(_hall_f):
            _file_rows.insert(5, ("static gauge Hall", "read", str(_hall_f)))
    _init_rot = getattr(getattr(config, "sc", None), "initial_qp_rotations_file", None)
    if _init_rot and os.path.exists(_init_rot):
        _file_rows.insert(5, ("SC initial QP rotations", "read", str(_init_rot)))
    _hub_in = getattr(config.paths, "hubbard_input", None)
    if _hub_in and os.path.exists(_hub_in):
        _file_rows.insert(5, ("DFT+U Hubbard input", "read", str(_hub_in)))
    _hub_occ = getattr(config.paths, "hubbard_occupations", None)
    if _hub_occ and os.path.exists(_hub_occ):
        _file_rows.insert(5, ("DFT+U occupations", "read", str(_hub_occ)))
    _wfn_qp = os.path.join(input_dir, "WFN_qp.h5")
    # Shown when the file was written or explicitly requested via write_wfn_h5.
    _wfn_qp_asked = "write_wfn_h5" in (getattr(config, "raw_input_keys", ()) or ())
    if bool(config.debug.write_wfn_h5) and (os.path.exists(_wfn_qp) or _wfn_qp_asked):
        _file_rows.append((QP_WFN_FILE_ROLE,
                           "written" if os.path.exists(_wfn_qp) else "absent", _wfn_qp))
    _dip_qsgw = os.path.join(input_dir, "dipole_qsgw.h5")
    if os.path.exists(_dip_qsgw):
        _file_rows.append(("QSGW updated dipoles", "written", _dip_qsgw))
    _eqp_g0w0 = os.path.join(input_dir, "eqp_g0w0.dat")
    if os.path.exists(_eqp_g0w0):
        _file_rows.append(("G0W0 complex energies", "written", _eqp_g0w0))
    _sig_lor = os.path.join(input_dir, "sigma_lorentz_oneshot.h5")
    if os.path.exists(_sig_lor):
        _file_rows.append(("Lorentz sector Sigma", "written", _sig_lor))
    _sig_dbg = os.path.join(input_dir, "sigma_freq_debug.dat")
    if os.path.exists(_sig_dbg):
        _file_rows.append(("Sigma frequency debug", "written", _sig_dbg))
    for _cd_role, _cd_name in (
        ("CD Sigma own-energy", "cd_sigma_own_energy.npz"),
        ("CD Sigma receipt", "cd_sigma_receipt.json"),
        ("CD leak ledger", "cd_leak_ledger.csv"),
    ):
        _cd_p = os.path.join(input_dir, _cd_name)
        if os.path.exists(_cd_p):
            _file_rows.append((_cd_role, "written", _cd_p))
    for _force_role, _force_name in (
        ("RPA ground-state forces", "rpa_forces.dat"),
        ("GW carrier/exciton forces", "gw_density_forces.dat"),
        ("Structured forces (HDF5)", "forces.h5"),
    ):
        _force_p = os.path.join(input_dir, _force_name)
        if os.path.exists(_force_p):
            _file_rows.append((_force_role, "written", _force_p))
    if config.paths.centroids_file_current and (
            os.path.realpath(str(config.paths.centroids_file_current))
            != os.path.realpath(str(config.paths.centroids_file))):
        _file_rows.insert(3, (
            "current interp. points", "read", config.paths.centroids_file_current))
    if sigma_omega_h5_path and not _same_sig:
        _file_rows.append((
            "dynamic Sigma spectrum",
            "written" if os.path.exists(sigma_omega_h5_path) else "absent",
            sigma_omega_h5_path))
    _file_rows.append(("calculation report", "written", report.path))
    return (_file_rows)


def main(argv=None):
	"""Run the GW stages; see docs/dev/gw_config_contracts.md."""
	args = build_parser().parse_args(argv)
	_ensure_runtime()
	_t_main, _pre_main = time.perf_counter(), timing.process_elapsed_s()
	timing.reset()
	quadrature_log.reset()
	opened = _open_production_report(args)
	try:
		return _run_gw_stages(args, _t_main, _pre_main, opened)
	except BaseException as exc:
		# A named refusal (GATE ...) ends the run before the completion
		# report; its stage table is the only record of where the wall went.
		_report_refused_run(opened[4], _pre_main, _t_main, exc)
		raise
	finally:
		timing.set_memory_sink()
		opened[5].close()


def _report_refused_run(report, _pre_main, _t_main, exc):
	"""Print the major-stage table and name the refusal, then let it raise."""
	try:
		_wall = _record_process_wall(_pre_main, _t_main)
		if report.rank == 0 and debug_print_enabled():
			timing.report(print_fn=report.legacy_print, title="--- Timing ---",
			              wall=_wall)
		report.timings(timing.records(), wall=_wall)
		report.finish(status="ERROR", wall=_wall, error=exc)
	except Exception as rep_exc:  # noqa: BLE001 - a report failure must not mask the refusal
		log.debug("error report emission skipped: %s", rep_exc)


def _materialize_v_to_device(V_q, isdf):
    """Restore a ``DiskVStaticSource`` or host/disk ``QSpill``/``QStore`` ``V_q`` onto device once."""
    _v_cur = getattr(V_q, "values", V_q)
    if _v_cur is None:
        return V_q
    import dataclasses as _dc
    from common.q_store import wrap_q_store as _wrap_q_store
    try:
        _v_store = _wrap_q_store(_v_cur)
    except TypeError:
        return V_q
    if _v_store.is_resident:
        return V_q
    _v_dev = _v_store.materialize_device(consume=True)
    V_q = _dc.replace(V_q, values=_v_dev) if hasattr(V_q, "values") else _v_dev
    if hasattr(isdf, "V_qmunu"):
        isdf.V_qmunu = V_q
    return V_q


def _prepare_oneshot_host_staging(
    *, V_q, bispinor_v_q_path, config, do_screened, head_resolver, isdf,
    mesh_xy, meta, mode, oneshot_occupation_state, qp_solver, sym,
    tensors_filename, wfns_screening, wfns_sigma, wfns_transverse,
):
    """Resolve one-shot automatic host staging, early bare Sigma_x, and COHSEX V_q spill."""
    precomputed_sigma_x = None
    host_staging_plan = None
    release_v = False
    release_w0 = False
    try:
        if (qp_solver is not QPSolver.SELF_CONSISTENT
                and do_screened
                and not uses_static_photon_response(config)):
            from .screening import (
                _SCALAR_HOST_STAGING_MODES,
                _disk_v_restart_allowed,
                _probe_disk_v,
                screening_host_staging_plan_for_run,
            )
            host_staging_plan = screening_host_staging_plan_for_run(
                mode, config, meta, mesh_xy,
                wfns=wfns_screening, V_q=V_q, sym=sym,
                head_channel=getattr(isdf, "head_channel", None),
                tensors_filename=tensors_filename,
            )
            _mode_s = str(getattr(mode, "value", mode)).strip().lower()
            if (host_staging_plan.mode == "host_staged"
                    and _mode_s in _SCALAR_HOST_STAGING_MODES
                    and mode is not ComputeMode.COHSEX):
                from .gw_output import restart_tensor_writes_enabled
                from .ppm_pipeline import observing_window_source
                from .sigma_dispatch import compute_bare_exchange_channel
                bare_head = (
                    _compute_static_head(
                        head_resolver, meta, do_screened,
                        require_screened=False,
                        occupation_state=oneshot_occupation_state,
                    )
                    if (config.do_G0 and not packed_photon_replaces_charge_sigma(config))
                    else None
                )
                precomputed_sigma_x = compute_bare_exchange_channel(
                    wfns_sigma, V_q, meta, mesh_xy,
                    config=config, mode=mode,
                    static_head_terms=bare_head,
                    wfns_transverse=wfns_transverse,
                    bispinor_v_q_path=bispinor_v_q_path,
                    mu_bases=isdf.mu_bases,
                    occupation_state=oneshot_occupation_state,
                )
                jax.block_until_ready(
                    precomputed_sigma_x[0] if precomputed_sigma_x[1] is None
                    else precomputed_sigma_x
                )
                # Drain deferred Stage-1 async restart write session strictly BEFORE
                # probing tensors_filename (_probe_disk_v) or releasing/spilling V_q.
                _close_isdf_restart_sessions(isdf)
                release_v = not observing_window_source()
                from file_io.commit_state import rank0_read_payload
                will_persist_w0 = (
                    driver_persists_w0(mode, config)
                    and restart_tensor_writes_enabled(config, tensors_filename)
                    and bool(rank0_read_payload(
                        tensors_filename,
                        stage="gw_jax.persist_w0.exists",
                        read=lambda: os.path.exists(tensors_filename),
                        mesh=mesh_xy,
                    ))
                )
                release_w0 = not will_persist_w0
                import dataclasses as _dc
                from common import collectives as _coll
                from common.q_store import wrap_q_store as _wrap_q_store
                from file_io.restart_bundle import DiskVStaticSource as _DiskVStaticSource
                from symmetry_maps import QirrOperator as _QOp
                v_op = _QOp.of(V_q)
                v_store = _wrap_q_store(v_op.values, mesh_xy=mesh_xy)
                _v_already_disk = (v_store.tier == "disk" and not v_store.writable)
                _disk_v_spec = (
                    _probe_disk_v(tensors_filename, v_op, meta, mesh_xy)
                    if (release_v
                        and bool(getattr(host_staging_plan, "disk_backed_v", False))
                        and tensors_filename is not None
                        and _disk_v_restart_allowed(config, tensors_filename))
                    else None
                )
                _can_drop_v_for_disk = _disk_v_spec is not None
                if _can_drop_v_for_disk:
                    v_shape_in = tuple(int(s) for s in v_store.shape)
                    v_dtype_in = np.dtype(v_store.dtype)
                    v_sh_in = v_store.sharding
                    _was_spill = (not v_store.is_resident) and v_store.writable
                    if not _v_already_disk:
                        v_store.release()
                    if mode in (ComputeMode.TANGENTIAL, ComputeMode.HL_PPM):
                        if _v_already_disk:
                            V_q = v_op
                        else:
                            V_q = _dc.replace(
                                v_op,
                                values=_DiskVStaticSource(
                                    path=_disk_v_spec.path,
                                    dataset_name="V_qmunu",
                                    shape=v_shape_in,
                                    dtype=_disk_v_spec.dtype,
                                    mesh_xy=mesh_xy,
                                    mu_logical=_disk_v_spec.mu_logical,
                                    n_can=_disk_v_spec.n_can,
                                    disk_rows=tuple(int(r) for r in _disk_v_spec.parent_disk_rows),
                                    mu_basis=_disk_v_spec.basis,
                                ),
                            )
                    else:
                        V_q = (
                            v_op if (v_store.tier == "host" and v_store.writable and _coll.is_q_spill(v_op.values))
                            else _dc.replace(
                                v_op,
                                values=_coll.allocate_q_host_spill(v_shape_in, v_dtype_in, v_sh_in),
                            )
                        )
                    if hasattr(isdf, "V_qmunu"):
                        isdf.V_qmunu = None
                    log.debug(
                        f"  [screening disk_backed_v] "
                        f"{'kept lazy disk-backed V_q (0 B preload)' if _v_already_disk else ('dropped V_q (host spill)' if _was_spill else 'dropped V_q (GPU HBM directly, 0 B D2H)')}; "
                        f"Stage 2 will stream 1-q V_qmunu from {os.path.basename(tensors_filename)}"
                    )
                elif _v_already_disk:
                    V_q = (
                        v_op if mode in (ComputeMode.TANGENTIAL, ComputeMode.HL_PPM)
                        else _dc.replace(
                            v_op,
                            values=v_store.raw.materialize_q_host_spill(),
                        )
                    )
                elif v_store.is_resident:
                    V_q = _dc.replace(
                        v_op,
                        values=_coll.ensure_q_host_spill(v_store.raw, consume=bool(release_v)),
                    )
                if release_v and hasattr(isdf, "V_qmunu"):
                    isdf.V_qmunu = None
            elif (host_staging_plan.mode == "host_staged"
                  and mode is ComputeMode.COHSEX):
                # Drain deferred Stage-1 async restart write session strictly BEFORE
                # spilling/consuming canonical V_q.
                _close_isdf_restart_sessions(isdf)
                import dataclasses as _dc
                from common import collectives as _coll
                from common.q_store import wrap_q_store as _wrap_q_store
                from symmetry_maps import QirrOperator as _QOp
                v_op = _QOp.of(V_q)
                v_store = _wrap_q_store(v_op.values, mesh_xy=mesh_xy)
                if v_store.tier == "disk" and not v_store.writable:
                    V_q = _dc.replace(v_op, values=v_store.raw.materialize_q_host_spill())
                    if hasattr(isdf, "V_qmunu"):
                        isdf.V_qmunu = None
                elif v_store.is_resident:
                    V_q = _dc.replace(
                        v_op, values=_coll.ensure_q_host_spill(v_store.raw, consume=True))
                    if hasattr(isdf, "V_qmunu"):
                        isdf.V_qmunu = None
                # Leave V_q in QHostSpill (cohsex_sigma streams V_q 2D sub-tiles directly
                # without restoring full Q*M onto GPU beside W0_dev).
            else:
                # Downstream mode is not host-staged (e.g. resident PPM/COHSEX/tangential,
                # MPA, WBSE, or CD): restore a pre-staged QHostSpill/DiskV cleanly once so
                # resident screening never sees an unexpected QHostSpill or DiskVStaticSource.
                V_q = _materialize_v_to_device(V_q, isdf)
        elif (qp_solver is not QPSolver.SELF_CONSISTENT
              and do_screened
              and uses_static_photon_response(config)):
            V_q = _materialize_v_to_device(V_q, isdf)
    except BaseException as _exc:
        _close_isdf_restart_sessions(isdf, error=_exc)
        raise
    return (V_q, precomputed_sigma_x, host_staging_plan, release_v, release_w0, None)


def _finalize_oneshot_host_staging_v(V_q, isdf, W_by_role, *, release_v, **_compat):
    """Release consumed V_q after host-staged one-shot screening."""
    del _compat
    if release_v and "ppm_prefitted" in W_by_role:
        from common import collectives as _coll
        _v_val = getattr(V_q, "values", V_q)
        if _coll.is_host_spill(_v_val):
            _coll.release_host_spill(_v_val)
        if hasattr(isdf, "V_qmunu"):
            isdf.V_qmunu = None
        return None
    return V_q


@contextlib.contextmanager
def _managed_oneshot_coulomb_cache(qp_solver):
    """Guarantee ``release_coulomb_cache()`` runs after one-shot screening even on exception."""
    try:
        yield
    finally:
        from .gw_config import QPSolver as _QPSolver
        if qp_solver is not _QPSolver.SELF_CONSISTENT:
            from .tangential_screening import release_coulomb_cache
            release_coulomb_cache()


def _finalize_oneshot_screening(
        V_q, W_by_role, centroid_indices, config, e_ref, head_resolver, mesh_xy, meta, mode,
        oneshot_head_requests, oneshot_head_response, oneshot_host_staging,
        oneshot_occupation_state, photon_response, print0, qp_solver, quad, sym,
        tensors_filename, wfn, wfns_screening, *, material_class):
    """Install one-shot head and persist screening outputs with host-staging plan forwarding."""
    _oneshot_hs_plan = (
        oneshot_host_staging[2]
        if isinstance(oneshot_host_staging, tuple) and len(oneshot_host_staging) > 2
        else None
    )
    _install_oneshot_head(
        W_by_role, config, head_resolver, mesh_xy, meta, mode, oneshot_head_requests,
        oneshot_head_response, wfn)
    _persist_screening(
        V_q, W_by_role, centroid_indices, config, head_resolver, mesh_xy, meta, mode, print0,
        qp_solver, sym, tensors_filename, photon_response=photon_response,
        material_class=material_class, head_response=oneshot_head_response,
        host_staging_plan=_oneshot_hs_plan,
        static_solve_inputs=(dict(
            wfns=wfns_screening, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=centroid_indices,
            occupation_state=oneshot_occupation_state)
            if mode.is_pole_route and quad is not None else None))


def _run_oneshot_screening_and_sigma(
        V_q, band_slices, bispinor_v_q_path, centroid_indices, config, do_screened, e_ref,
        enk_dft, green_parent_carrier, head_resolver, input_dir, isdf, material_class,
        mesh_xy, meta, mode, oneshot_head_requests, oneshot_head_response,
        oneshot_host_staging, oneshot_mpa_plan, oneshot_occupation_state, print0,
        qp_solver, quad, report, stages, sym, tensors_filename, tmp_dir, wfn, wfns,
        wfns_screening, wfns_sigma, wfns_transverse):
    """Run one-shot screening and self-energy stages with full spill unwind on error."""
    W_by_role = {}
    try:
        with _managed_oneshot_coulomb_cache(qp_solver):
            (
                V_q, precomputed_sigma_x, W_by_role, photon_response,
                green_parent_carrier, wfns_screening) = _run_oneshot_screening(
                V_q, bispinor_v_q_path, centroid_indices, config, e_ref, green_parent_carrier,
                head_resolver, isdf, material_class, mesh_xy, meta, mode, oneshot_head_response,
                oneshot_mpa_plan, oneshot_occupation_state, print0, qp_solver, quad, report, sym,
                tensors_filename, tmp_dir, wfn, wfns_screening, wfns_transverse, stages=stages,
                do_screened=do_screened, wfns_sigma=wfns_sigma,
                host_staging=oneshot_host_staging)
            _finalize_oneshot_screening(
                V_q, W_by_role, centroid_indices, config, e_ref, head_resolver, mesh_xy, meta, mode,
                oneshot_head_requests, oneshot_head_response, oneshot_host_staging,
                oneshot_occupation_state, photon_response, print0, qp_solver, quad, sym,
                tensors_filename, wfn, wfns_screening, material_class=material_class)
            if W_by_role.get("_band_tail") is not None:             # its last reader was the static W
                W_by_role["_band_tail"].release_v_screen()
        del wfns, wfns_screening, oneshot_head_response, oneshot_host_staging, green_parent_carrier
        static_head_terms = _prepare_static_head(
            config, do_screened, head_resolver, meta, mode, qp_solver,
            oneshot_occupation_state)
        (
            V_q, sigma_result, W_by_role, photon_response,
            precomputed_sigma_x, wfns_sigma, wfns_transverse) = _run_oneshot_sigma(
            V_q, W_by_role, band_slices, bispinor_v_q_path, config, enk_dft, head_resolver,
            input_dir, isdf, material_class, mesh_xy, meta, mode, oneshot_occupation_state,
            photon_response, print0, qp_solver, quad, static_head_terms, sym, wfn, wfns_sigma,
            wfns_transverse, report=report, stages=stages,
            precomputed_sigma_x=precomputed_sigma_x)
        return V_q, sigma_result, static_head_terms, wfns_sigma, wfns_transverse
    except BaseException:
        _release_screening_spills(W_by_role)
        if V_q is not None:
            from common import collectives as _coll
            _coll.release_host_spill(getattr(V_q, "values", V_q))
        if hasattr(isdf, "V_qmunu"):
            isdf.V_qmunu = None
        raise


def _run_gw_stages(args, _t_main, _pre_main, opened):
	"""The GW stages from the opened report to the completion line."""
	(
	    config, input_dir, qp_solver, mode, report, _streams, print0,
	    _config_provenance, do_screened) = opened
	_report_head_and_photon_policy(config, report)
	mesh_xy = RUNTIME.mesh
	_setup_runtime(mesh_xy, print0=print0)
	(
	    config, wfn, material_class, sym, centroid_basis, centroid_indices, n_rmu, tmp_dir,
	    tensors_filename) = _load_system_inputs(
	    config, input_dir, mesh_xy, report, print0, _config_provenance)
	try:
		(
		    meta, band_slices, zeta_fit_edge) = prepare_band_metadata(
		    centroid_indices, config, mesh_xy, n_rmu, print0, sym, wfn,
		    lattice=centroid_basis.lattice)
		(
		    enk_dft, config) = _report_sampling_and_bands(
		    band_slices, centroid_basis, config, material_class, mesh_xy, meta, mode,
		    report, sym, wfn, zeta_fit_edge,
		    tensors_filename=tensors_filename, tmp_dir=tmp_dir)
		q0_certificates = []
		head_resolver = HeadResolver(
			config, input_dir, wfn, sym, meta, print0,
			q0_certificate_fn=q0_certificates.append, mesh=mesh_xy)
		bgw_v_grid_fn = build_bgw_v_grid_fn(
			config, wfn=wfn, sym=sym, input_dir=input_dir, print_fn=print0)
		timing.record("gw_jax.startup", time.perf_counter() - _t_main)
		(
		    V_q, bispinor_v_q_path, green_parent_carrier, isdf, oneshot_occupation_state, wfns,
		    wfns_screening, wfns_sigma, wfns_transverse) = _prepare_isdf_carriers(
		    band_slices, bgw_v_grid_fn, centroid_indices, config, material_class, mesh_xy, meta,
		    mode, print0, qp_solver, sym, tensors_filename, tmp_dir, wfn, enk_dft,
		    centroid_basis=centroid_basis)
		# Stages 2-4 of the main log (one-shot: Screening, Self-energy, QP bands;
		# QSGW: its driver, QP bands), each opened by the helper that starts it.
		with _managed_restart_sessions(isdf), _GWStages(qp_solver, mode=mode) as stages:
			(
			    quad, e_ref, oneshot_head_response, oneshot_head_requests, oneshot_mpa_plan,
			    oneshot_host_staging) = _prepare_oneshot_response(
			    config, do_screened, input_dir, material_class, mesh_xy, meta, mode, print0, qp_solver,
			    wfn, wfns, wfns_sigma, occupation_state=oneshot_occupation_state, stages=stages,
			    host_staging_inputs=dict(
			        V_q=V_q, bispinor_v_q_path=bispinor_v_q_path, head_resolver=head_resolver,
			        isdf=isdf, sym=sym, tensors_filename=tensors_filename,
			        wfns_screening=wfns_screening, wfns_transverse=wfns_transverse))
			(
			    V_q, sigma_result, static_head_terms, wfns_sigma,
			    wfns_transverse) = _run_oneshot_screening_and_sigma(
			    V_q, band_slices, bispinor_v_q_path, centroid_indices, config, do_screened, e_ref,
			    enk_dft, green_parent_carrier, head_resolver, input_dir, isdf, material_class,
			    mesh_xy, meta, mode, oneshot_head_requests, oneshot_head_response,
			    oneshot_host_staging, oneshot_mpa_plan, oneshot_occupation_state, print0,
			    qp_solver, quad, report, stages, sym, tensors_filename, tmp_dir, wfn, wfns,
			    wfns_screening, wfns_sigma, wfns_transverse)
			del wfns, wfns_screening, oneshot_head_response, oneshot_host_staging, green_parent_carrier
			(
			    enk_dft, final_static_head_terms, kin_ion, rotations_written, sc_result,
			    sigma_result, sigma_total) = _solve_qp_stage(
			    V_q, band_slices, bispinor_v_q_path, centroid_indices, config, e_ref, enk_dft,
			    head_resolver, input_dir, isdf, None, material_class, mesh_xy, meta, print0,
			    qp_solver, quad, report, sigma_result, static_head_terms, sym, tensors_filename, wfn,
			    wfns_sigma, wfns_transverse, stages=stages)
			(
			    e_eval_ev, efermi_dft_ev, final_static_head_terms, grid_debug, h_transverse,
			    head_at_dft_ry, omega_dft_rel_ev,
			    photon_head_sigma_basis, photon_head_sigma_diag_tskn_ry, sig_coh, sig_h, sig_h_scalar,
			    sig_sx, sig_x, sig_x_diag_ry, sigma_c_at_dft_ev, sigma_c_odd_at_dft_ev,
			    sigma_lorentz_skij_ry, sigma_omega_h5_path, sigma_total, sigma_xc_at_dft_ev) = _sigma_output_fields(
			    config, enk_dft, final_static_head_terms, mesh_xy, qp_solver, sc_result, sigma_result,
			    sigma_total)
			(
			    E_full, U_full, _t_out) = _diagonalize_qp_hamiltonian(
			    band_slices, config, input_dir, kin_ion, mesh_xy, print0, qp_solver, sigma_total, wfn,
			    sc_result, stages=stages, sym=sym,
			    sigma_kset=getattr(sigma_result, "kset", None))
			(
			    h_transverse_diag_ry, head_sigma_split_skn_ry, sig_coh_diag_ry,
			    sig_h_diag_ry, sig_h_scalar_diag_ry, sig_sx_diag_ry, sigma_c_diag_at_dft_ry,
			    sigma_lorentz_diag_skn_ry, omega_rel_ev, sigma_c_odd_at_dft_ev,
			    sigma_c_omega_diag_ev) = _sigma_diagnostic_fields(
			    config, enk_dft, final_static_head_terms, h_transverse, head_at_dft_ry,
			    mesh_xy, mode, photon_head_sigma_diag_tskn_ry, sig_coh,
			    sig_h, sig_h_scalar, sig_sx, sigma_c_at_dft_ev,
			    sigma_lorentz_skij_ry, sigma_xc_at_dft_ev, grid_debug, sigma_result,
			    sigma_c_odd_at_dft_ev)
			(
			    results) = _assemble_gw_results(
			    E_full, U_full, band_slices, config, e_eval_ev, efermi_dft_ev, enk_dft,
			    h_transverse, h_transverse_diag_ry, kin_ion, mode,
			    photon_head_sigma_basis, photon_head_sigma_diag_tskn_ry, qp_solver, sig_coh,
			    sig_coh_diag_ry, sig_h, sig_h_diag_ry, sig_h_scalar, sig_h_scalar_diag_ry, sig_sx,
			    sig_sx_diag_ry, sig_x, sig_x_diag_ry, sigma_c_diag_at_dft_ry, sigma_c_odd_at_dft_ev,
			    sigma_lorentz_diag_skn_ry, sigma_omega_h5_path, sigma_result,
			    sigma_xc_at_dft_ev, tensors_filename, sigma_c_omega_diag_ev, omega_rel_ev,
			    mesh_xy=mesh_xy)
			_write_gw_results(
			    _t_out, config, e_eval_ev, final_static_head_terms, grid_debug, head_at_dft_ry, input_dir,
			    meta, omega_dft_rel_ev, print0, qp_solver, results,
			    rotations_written, sym, wfn, sigma_result=sigma_result,
			    band_slices=band_slices, one_shot=sc_result is None,
			    mesh_xy=mesh_xy)
		(_wall) = _close_timing(_pre_main, _t_main, meta, print0, report=report)
		_report_final_observables(
		    E_full, band_slices, config, enk_dft, head_sigma_split_skn_ry,
		    q0_certificates, report, sig_x_diag_ry, sigma_c_at_dft_ev, sigma_c_odd_at_dft_ev,
		    sigma_lorentz_diag_skn_ry, sigma_result, sym=sym, wfn=wfn,
		    material_class=material_class)
		(
		    _file_rows) = _report_file_rows(
		    args, config, input_dir, report, sigma_omega_h5_path, tensors_filename,
		    sigma_result)
		_report_end(report, _wall)
		report.files(_file_rows)
		_completion_artifacts = [
		    ("Sigma matrix elements", sigma_omega_h5_path, True),
		    ("restart tensors", tensors_filename, False),
		]
		if sc_result is not None:
		    # The SC writer validates each private sibling before atomic replace.
		    # Requiring sigma_mnk.h5 + /qp_rotations in the completion manifest makes
		    # the report's terminal status the bundle receipt.
		    _completion_artifacts.append((
		        "SC QP rotations",
		        sigma_omega_h5_path or os.path.join(input_dir, "sigma_mnk.h5"),
		        True, "qp_rotations"))
		if bool(config.debug.write_wfn_h5):
		    _completion_artifacts.append((
		        "SC QP WFN" if sc_result is not None else "QP WFN (one-shot)",
		        os.path.join(input_dir, "WFN_qp.h5"), True))
		if not _published_artifacts(tuple(_completion_artifacts)):
		    raise RuntimeError(
		        "GATE gw_artifacts_unpublished: got: a required artifact is "
		        "missing or left uncommitted (manifest above); want: every "
		        "listed artifact present and committed; why: a run that prints "
		        "the completion line while a published artifact is missing or "
		        "still inside its write transaction is not a usable run")
		report.finish(wall=_wall)
		return 0
	except _ForcesWritten as _fw:
		return _finish_after_forces(
			_pre_main, _t_main, meta, print0, report,
			args=args, config=config, input_dir=input_dir,
			tensors_filename=tensors_filename, V_q=_fw.V_q, isdf=_fw.isdf,
		)
	finally:
		wfn.close()


def cli_main(argv=None) -> int:
	"""Console-script entry point: validate argv pre-runtime, run, and finalize."""
	from runtime.cli_seam import refuse_bad_argv
	from runtime import run_main_and_finalize

	refuse_bad_argv(build_parser(), argv)
	run_main_and_finalize(lambda: main(argv))
	return 0


if __name__ == "__main__":
	cli_main()
