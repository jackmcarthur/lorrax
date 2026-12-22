#!/usr/bin/env python3
"""Dipole preprocessing: the q→0 velocity matrix, ``dipole.h5``.

    ⟨mk|v_a|nk⟩ = ⟨mk|p_a + i[V_NL, r_a] (+ i[V_U, r_a])|nk⟩ = ⟨mk|i[H, r_a]|nk⟩

swept once on the WFN file wedge with the bands sharded over the mesh
(``common.mtxel_sweep.dipole_operator``), unfolded to the full BZ by the
symmetry service as a polar, time-odd vector, and written from its shards
(``file_io.dipole``).  Optional products:
the finite-q SOS blocks and the parallel-transport artifact
(``file_io.parallel_transport``).  ``--vnl-mode numeric`` is the finite-
difference validation arm of the V_NL derivative (``psp.vnl_ops``).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import math
from pathlib import Path

from runtime import debug_print, initialize_communicator_stack
from common import timing
from common.log import get_logger, message, record
from runtime.run_session import RunSession

log = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False

if TYPE_CHECKING:
	from typing import Any
	_LAZY: Any = None
	np = jax = jnp = IBZRows = WfnLoader = _LAZY
	KStarMap = apply_band_matrix_symmetry = _LAZY
	star_broadcast = star_tables_of = unfold_vector = _LAZY
	gather_k_blocks = CapturedBlock = PreprocessingProductionReport = _LAZY
	StageSequence = dipole_result_rows = kv_block_lines = parallel_transport_text = _LAZY
	emit_file_written = emit_milestone = _LAZY
	soc_setting = soc_text = spin_text = stage_row = LoopProgress = _LAZY
	GATE_RE = Setting = symmetry_inline_text = band_range = pseudopotential_file_rows = _LAZY
	SweepGeometry = dipole_operator = sweep_matrix_elements = _LAZY
	sweep_uniform_current_matrix_elements = vnl_velocity_operator = _LAZY
	WFN_FINGERPRINT_SCHEME = build_g_table_index = lookup_g_wrap_indexed = _LAZY
	wfn_fingerprint = band_sphere_spec = ALPHA_FS = _LAZY
	gamma_apply = gamma_perm_phase = Meta = _LAZY
	BispinorGWMode = LorraxConfig = coerce_bispinor_gw_mode = _LAZY
	read_cohsex_input = resolve_four_current_representation = _LAZY
	load_pseudopotentials = load_pseudopotentials_agreed = print_atomic_structure = _LAZY
	padded_gvectors = momentum_matrix_k = _LAZY
	vnl_ops = DIPOLE_BASIS_ATTR = DipoleSlabWriter = _LAZY
	band_energies_on_full_bz = band_energies_on_ibz = dipole_star_tables = _LAZY
	finite_q_payload = wfn_psi_basis = _LAZY
	write_dipole = complete_parallel_transport = publish_dft_velocity = _LAZY


def _load_deps():
	global _DEPS_LOADED
	if _DEPS_LOADED:
		return
	import numpy as np
	import jax
	import jax.numpy as jnp
	from wfn_loader import IBZRows, WfnLoader
	from symmetry_maps import (
		KStarMap, apply_band_matrix_symmetry,
		star_broadcast, star_tables_of, unfold_vector,
	)
	from common.collectives import gather_k_blocks
	from common.preprocessing_output import (
		CapturedBlock, PreprocessingProductionReport, StageSequence,
		dipole_result_rows, kv_block_lines, parallel_transport_text,
		soc_setting, soc_text, spin_text, stage_row,
	)
	from common.production_report import emit_file_written, emit_milestone
	from common.progress import LoopProgress
	from common.report_blocks import GATE_RE, Setting, symmetry_inline_text
	from common.scientific_output import band_range, pseudopotential_file_rows
	from common.mtxel_sweep import (
		SweepGeometry, dipole_operator, sweep_matrix_elements,
		sweep_uniform_current_matrix_elements, vnl_velocity_operator,
	)
	from common.parallel_transport import (
		WFN_FINGERPRINT_SCHEME, build_g_table_index, lookup_g_wrap_indexed,
		wfn_fingerprint,
	)
	from common.wfn_layout import band_sphere_spec
	from common.bispinor_init import ALPHA_FS
	from common.gamma_matrices import gamma_apply, gamma_perm_phase
	from common import Meta
	from gw.gw_config import (
		BispinorGWMode, LorraxConfig, coerce_bispinor_gw_mode,
		read_lorrax_input as read_cohsex_input,
	)
	from common.four_current_model import resolve_four_current_representation
	from psp.pseudos import (
		load_pseudopotentials,
		load_pseudopotentials_agreed,
		print_atomic_structure,
	)
	from psp.dft_operators import padded_gvectors, momentum_matrix_k
	import psp.vnl_ops as vnl_ops
	from file_io.dipole import (
		DIPOLE_BASIS_ATTR, DipoleSlabWriter, band_energies_on_full_bz,
		band_energies_on_ibz, dipole_star_tables,
		finite_q_payload, wfn_psi_basis, write_dipole,
	)
	from file_io.parallel_transport import (
		complete_parallel_transport, publish_dft_velocity,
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


def _open_session(report_path):
	_ensure_runtime()
	return RunSession(
		RUNTIME, "dipole", PreprocessingProductionReport, str(report_path),
		stages=_STAGES, driver="dipole",
		purpose="dipole and velocity preprocessing")


def _lazy_jit(*jit_args, **jit_kwargs):
	"""Defer ``jax.jit`` decoration until first call so import stays JAX-free."""
	def _decorate(fn):
		def _compile():
			_load_deps()
			compiled = _wrapped._compiled
			if compiled is None:
				compiled = jax.jit(fn, *jit_args, **jit_kwargs)
				_wrapped._compiled = compiled
			return compiled

		@functools.wraps(fn)
		def _wrapped(*args, **kwargs):
			return _compile()(*args, **kwargs)

		_wrapped._compiled = None
		_wrapped.lower = lambda *a, **kw: _compile().lower(*a, **kw)
		_wrapped.trace = lambda *a, **kw: _compile().trace(*a, **kw)
		_wrapped.clear_cache = lambda: (
			_wrapped._compiled.clear_cache() if _wrapped._compiled is not None else None
		)
		return _wrapped
	return _decorate


def __getattr__(name: str):
	if not _DEPS_LOADED and not name.startswith("__"):
		_load_deps()
		if name in globals():
			return globals()[name]
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# --------------------------
# K+G helpers
# --------------------------


def _vnl_matrix_from_psi_G(
	psi_G: jax.Array,
	Gk_crys: np.ndarray,
	kpoint_crys: np.ndarray,
	vnl_setup,
) -> jax.Array:
	"""Return <m|V_NL(k)|n> directly from G-sphere coefficients (no FFT box)."""
	kdata = vnl_ops.build_vnl_kdata_from_kvec(
		np.asarray(kpoint_crys, dtype=float),
		np.asarray(Gk_crys, dtype=int),
		vnl_setup,
		compute_dZ=False,
	)
	nspinor_E = vnl_ops.coupling_nspinor(vnl_setup)
	psi_use = psi_G[:, :nspinor_E, :] if psi_G.shape[1] > nspinor_E else psi_G
	return vnl_ops.vnl_matrix(psi_use, kdata.Z, vnl_ops.preferred_coupling(kdata))


def _dipole_wedge_spec(wfn, sym):
	"""Return ``(k_spec, star, wedge_labels)`` selecting one WFN row per star orbit."""
	if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
		return "full_bz", None, None
	_, _, nss = star_tables_of(sym)
	star = KStarMap.from_sym(sym, nss)
	rows = np.asarray(star.labels, dtype=np.int32)
	n_red = int(wfn.nkpts)
	if int(rows.size) == n_red and np.array_equal(rows, np.arange(n_red)):
		return "ibz", star, rows
	return IBZRows(tuple(int(r) for r in rows)), star, rows


def _wedge_sweep_inputs(wfn, sym):
	"""Return ``(k_spec, star, wedge_labels, gtab_wedge)`` for a star-wedge sweep."""
	k_spec, star, wedge_labels = _dipole_wedge_spec(wfn, sym)
	return k_spec, star, wedge_labels, padded_gvectors(wfn, k=k_spec)


# --------------------------
# Finite-q matrix elements for SOS chi head/wing/S/w pipeline
# --------------------------

@_lazy_jit(static_argnames=('selected_dirac_current',))
def _cell_overlap_with_lookup(c_can_m, c_n_k, vket_alpha, vbra_alpha,
                              map_arr, mask, *,
                              selected_dirac_current=False):
    """Symmetric-velocity cell overlap on G-sphere with umklapp lookup.

    All inputs in the canonical-kmq / k G-sphere layouts:
      c_can_m    : (nc, ns, nG_can)  — bra coefs on canonical k-q sphere
      c_n_k      : (nv, ns, nG_k)    — ket coefs on k sphere
      vket_alpha : (3, nv, ns, nG_k) — v applied to ket at k (kin + VNL(k))
      vbra_alpha : (3, nc, ns, nG_can) — v applied to bra at k_can_kmq
                                         (kin + VNL(k_can_kmq))
      map_arr    : (nG_k,) int32 — μ_can index for each μ_k
      mask       : (nG_k,) bool  — gate for out-of-sphere G's

    The bra is gathered along the canonical-kmq G-axis at the indices
    ``map_arr[μ_k]`` so the contracted-G-axis is the *ket's* G-sphere.

    Returns
    -------
    rho_mn   : (nc, nv) complex128
    v_mn_alp : (3, nc, nv) complex128 — symmetrized:
                 v_sym = ½(v_R + v_L)
                 v_R = ⟨bra | (kin + VNL(k))|ket⟩       — bra unchanged
                 v_L = ⟨(kin + VNL(k_can_kmq))|bra⟩† |ket⟩
    alpha_mn : (3, nc, nv) complex128 or None — exact selected
                 ⟨bra|alpha_i|ket⟩ on the same four-spinor coefficients.
    """
    # Bra aligned to ket's G-axis: (nc, ns, nG_k).
    bra_aligned = jnp.take(c_can_m, map_arr, axis=-1)
    bra_aligned = jnp.where(mask[None, None, :], bra_aligned,
                            jnp.zeros((), dtype=bra_aligned.dtype))
    vbra_aligned = jnp.take(vbra_alpha, map_arr, axis=-1)               # (3, nc, ns, nG_k)
    vbra_aligned = jnp.where(mask[None, None, None, :], vbra_aligned,
                             jnp.zeros((), dtype=vbra_aligned.dtype))

    nc, ns, nG_k = int(bra_aligned.shape[0]), int(bra_aligned.shape[1]), int(bra_aligned.shape[2])
    nv = int(c_n_k.shape[0])
    sG = ns * nG_k

    # Stack [c_n_k, vket_alpha (, alpha_kets)] so bra_aligned is read ONCE in
    # ONE contiguous ZGEMM (3 -> 2 GEMMs standard, 6 -> 2 GEMMs bispinor).
    bra_2d = jnp.conj(bra_aligned).reshape(nc, sG)
    ket_blocks = [c_n_k[None, :, :, :], vket_alpha]
    if selected_dirac_current:
        if ns != 4:
            raise ValueError(
                "selected Dirac current requires four-spinor coefficients; "
                f"got spin axis {ns}")
        alpha_kets = jnp.stack([
            gamma_apply(c_n_k, *gamma_perm_phase(mu), axis=1)
            for mu in (1, 2, 3)
        ], axis=0)
        ket_blocks.append(alpha_kets)
    ket_stacked = jnp.concatenate(ket_blocks, axis=0)                   # (K_s, nv, ns, nG_k)
    n_kstack = int(ket_stacked.shape[0])
    # GEMM 1: (nc, sG) @ (K_s * nv, sG)^T -> (nc, K_s, nv) -> (K_s, nc, nv)
    stacked_mn = jax.lax.dot_general(
        bra_2d, ket_stacked.reshape(n_kstack * nv, sG),
        (((1,), (1,)), ((), ())),
    ).reshape(nc, n_kstack, nv).transpose(1, 0, 2)
    rho_mn = stacked_mn[0]
    v_R = stacked_mn[1:4]
    alpha_mn = stacked_mn[4:7] if selected_dirac_current else None

    # GEMM 2: v_L = (3 * nc, sG) @ (nv, sG)^T -> (3, nc, nv)
    v_L = jax.lax.dot_general(
        jnp.conj(vbra_aligned).reshape(3 * nc, sG),
        c_n_k.reshape(nv, sG),
        (((1,), (1,)), ((), ())),
    ).reshape(3, nc, nv)
    v_sym = 0.5 * (v_R + v_L)
    return rho_mn, v_sym, alpha_mn


@_lazy_jit(static_argnames=('selected_dirac_current',))
def _batched_parent_finite_q_overlap(
    psi_c_w, psi_v_w, vket_v_w, vket_c_w,
    w_bra_b, w_ket_b, th_bra_b, th_ket_b,
    w_spin_b, w_alpha_b, r_ket_b, r_bra_b,
    map_b, tau_ph_b,
    *, selected_dirac_current=False,
):
    """Batched G-sphere finite-q overlaps directly from star-wedge parent WFNs."""
    def _one(wb, wk, tb, tk, ws, wa, rk, rb, ma, tp):
        pc = psi_c_w[wb]
        pv = psi_v_w[wk]
        vv = vket_v_w[wk]
        vc = vket_c_w[wb]
        pc = jnp.where(tb, jnp.conj(pc), pc)
        vc = jnp.where(tb, jnp.conj(vc), vc)
        pv = jnp.where(tk, jnp.conj(pv), pv)
        vv = jnp.where(tk, jnp.conj(vv), vv)

        bra_conj = jnp.conj(jnp.take(pc, ma, axis=-1)) * tp[None, None, :]
        vbra_conj = jnp.conj(jnp.take(vc, ma, axis=-1)) * tp[None, None, None, :]
        ket_spin = jnp.einsum("st,ntg->nsg", ws, pv)
        vket_spin = jnp.einsum("st,antg->ansg", ws, vv)

        nc, ns, nG = int(pc.shape[0]), int(pc.shape[1]), int(pc.shape[2])
        nv = int(pv.shape[0])
        sG = ns * nG

        bra_2d = bra_conj.reshape(nc, sG)
        ket_blocks = [ket_spin[None, :, :, :], vket_spin]
        if selected_dirac_current:
            if ns != 4:
                raise ValueError(
                    "selected Dirac current requires four-spinor coefficients; "
                    f"got spin axis {ns}")
            alpha_spin = jnp.einsum("ast,ntg->ansg", wa, pv)
            ket_blocks.append(alpha_spin)
        ket_stacked = jnp.concatenate(ket_blocks, axis=0)
        n_kstack = int(ket_stacked.shape[0])
        stacked_mn = jax.lax.dot_general(
            bra_2d, ket_stacked.reshape(n_kstack * nv, sG),
            (((1,), (1,)), ((), ())),
        ).reshape(nc, n_kstack, nv).transpose(1, 0, 2)
        rho_mn = stacked_mn[0]
        v_R_raw = stacked_mn[1:4]
        alpha_mn = stacked_mn[4:7] if selected_dirac_current else None

        v_L_raw = jax.lax.dot_general(
            vbra_conj.reshape(3 * nc, sG),
            ket_spin.reshape(nv, sG),
            (((1,), (1,)), ((), ())),
        ).reshape(3, nc, nv)
        v_R = jnp.einsum("oa,acv->ocv", rk, v_R_raw)
        v_L = jnp.einsum("oa,acv->ocv", rb, v_L_raw)
        v_sym = 0.5 * (v_R + v_L)
        return rho_mn, v_sym, alpha_mn

    return jax.vmap(_one)(
        w_bra_b, w_ket_b, th_bra_b, th_ket_b,
        w_spin_b, w_alpha_b, r_ket_b, r_bra_b,
        map_b, tau_ph_b,
    )


def _dirac_alpha_matrices() -> np.ndarray:
    """Explicit ``(3, 4, 4)`` Dirac ``alpha_1, alpha_2, alpha_3`` matrices."""
    _load_deps()
    mats = np.zeros((3, 4, 4), dtype=np.complex128)
    for idx, mu in enumerate((1, 2, 3)):
        perm, phase = gamma_perm_phase(mu)
        for r in range(4):
            mats[idx, r, int(perm[r])] = complex(phase[r])
    return mats


def _q0_dipole_ops(geom, *, wfn, vnl_setup, hubbard_setup, skip_vnl: bool,
                   want_kinetic: bool):
    """Build single-p-sweep operator spec for ``dipole.h5`` (+ optional ``parallel_transport``).

    When both total velocity ``v = p + v_NL (+ v_U)`` and kinetic momentum ``p``
    are requested, schedules ``(op_p, op_nl)`` instead of ``(op_p+nl, op_p)`` so
    the kinetic ``p`` GEMM + reduce-scatter executes ONCE instead of twice.
    """
    _load_deps()
    eff_vnl = None if skip_vnl else vnl_setup
    has_nl = (eff_vnl is not None) or (hubbard_setup is not None)
    if not want_kinetic:
        return ("single", (dipole_operator(
            geom, bvec=wfn.bvec, blat=wfn.blat,
            vnl_setup=eff_vnl, hubbard=hubbard_setup),))
    op_p = dipole_operator(
        geom, bvec=wfn.bvec, blat=wfn.blat, vnl_setup=None, hubbard=None)
    if not has_nl:
        return ("p_only", (op_p,))
    op_nl = vnl_velocity_operator(geom, vnl_setup=eff_vnl, hubbard=hubbard_setup)
    return ("split_p_nl", (op_p, op_nl))


def _run_q0_dipole_sweep(psi_G, *, ops_spec, geom, sym, gtab_file, wfn,
                         k_spec="ibz", star=None, nb_rows: int | None = None,
                         donate_psi: bool = False, unfold: bool = True):
    """Run ``sweep_matrix_elements`` once on the star wedge; return ``(H_v, [H_p])``."""
    mode, ops = ops_spec
    if star is None and getattr(sym, "parent_k_domain", "ibz") != "full_bz":
        _, _, nss = star_tables_of(sym)
        star = KStarMap.from_sym(sym, nss)
    raw = sweep_matrix_elements(
        psi_G, operator=ops, geom=geom,
        gvecs=gtab_file.gvecs, gmask=gtab_file.mask,
        box_index=wfn.box_index(k=k_spec),
        kvecs=np.asarray(gtab_file.kvecs),
        nb_rows=nb_rows,
        donate_psi=donate_psi)

    def _maybe_unfold(x):
        if not unfold or star is None:
            return x
        return unfold_vector(
            sym, x, wedge="ibz_star", axial=False, time_odd=True, component_axis=-3)

    if mode == "single":
        return (_maybe_unfold(raw[0]),)
    if mode == "p_only":
        h_p = _maybe_unfold(raw[0])
        return (h_p, h_p)
    h_p_w, h_nl_w = raw[0], raw[1]
    return (_maybe_unfold(h_p_w + h_nl_w), _maybe_unfold(h_p_w))


#: Hard per-GPU peak ceiling for streamed q=0 dipole construction (16 GiB).
_DIPOLE_STREAM_PEAK_CAP_BYTES = 16 * (1 << 30)


def should_stream_dipole_k(
    nk_ibz: int,
    nk_full: int,
    nb: int,
    ns: int,
    ngkmax: int,
    n_ranks: int,
    budget_bytes: float,
    *,
    want_kinetic: bool = False,
    threshold: float = 0.25,
    nb_rows: int | None = None,
) -> bool:
    """True when holding full-IBZ ``psi_G`` + full-BZ ``H_v`` exceeds ``0.25 * budget``."""
    nk_i = int(nk_ibz)
    if nk_i <= 1 or float(budget_bytes) <= 0.0:
        return False
    P_ = max(1, int(n_ranks))
    nr = int(nb) if nb_rows is None else int(nb_rows)
    psi_bytes = float(nk_i) * float(nb) * float(ns) * float(ngkmax) * 16.0 / P_
    hv_mult = 2.0 if want_kinetic else 1.0
    hv_bytes = hv_mult * float(nk_full) * 3.0 * float(nr) * float(nb) * 16.0 / P_
    return (psi_bytes + hv_bytes) > (float(threshold) * float(budget_bytes))


def dipole_ibz_k_tile(
    nk_ibz: int,
    nb: int,
    ns: int,
    ngkmax: int,
    n_ranks: int,
    budget_bytes: float,
    *,
    max_star_size: int = 1,
    peak_cap_bytes: int = _DIPOLE_STREAM_PEAK_CAP_BYTES,
    nb_rows: int | None = None,
) -> int:
    """IBZ k-points per streamed dipole tile, keeping per-GPU peak ``<= min(16 GiB, 0.25 * budget)``."""
    nk_i = max(1, int(nk_ibz))
    P_ = max(1, int(n_ranks))
    nr = int(nb) if nb_rows is None else int(nb_rows)
    psi_per_k = float(nb) * float(ns) * float(ngkmax) * 16.0 / P_
    hv_per_k = 3.0 * float(nr) * float(nb) * 16.0 / P_
    per_ibz_k = psi_per_k + (1.0 + float(max(1, int(max_star_size)))) * hv_per_k
    cap = float(peak_cap_bytes)
    if float(budget_bytes) > 0.0:
        cap = min(cap, 0.25 * float(budget_bytes))
    return max(1, min(nk_i, int(cap // max(per_ibz_k, 1.0))))


def unfold_ibz_k_slice_polar_matrix(
    sym,
    data_ibz_slice,
    ibz_indices,
    *,
    component_axis: int = -3,
    time_odd: bool = True,
):
    """Unfold one IBZ k-slice onto its full-BZ star rows, matching ``unfold_file_wedge_polar_matrix``."""
    _load_deps()
    irr, sidx, nss = star_tables_of(sym)
    ibz_arr = np.asarray(ibz_indices, dtype=np.int32).reshape(-1)
    if int(np.shape(data_ibz_slice)[0]) != int(ibz_arr.size):
        raise ValueError(
            f"unfold_ibz_k_slice_polar_matrix: data has {int(np.shape(data_ibz_slice)[0])} rows "
            f"for {int(ibz_arr.size)} IBZ indices")
    full_rows = np.flatnonzero(np.isin(irr, ibz_arr)).astype(np.int32)
    if full_rows.size == 0:
        return full_rows, None
    out = star_broadcast(
        data_ibz_slice, irr[full_rows], sidx[full_rows], nss,
        irr_labels=ibz_arr, trs_reference="ibz_slab")
    rotations = np.asarray(
        sym.cartesian_action(sidx[full_rows], axial=False, time_odd=bool(time_odd)),
        dtype=np.float64)
    unfolded = apply_band_matrix_symmetry(
        out, component_mix=rotations, component_axis=component_axis)
    return full_rows, unfolded


def _contiguous_k_runs(full_rows: np.ndarray) -> list[tuple[int, int, int]]:
    """Split sorted full-BZ indices into contiguous ``(src_lo, src_hi, dst_k0)`` runs."""
    _load_deps()
    rows = np.asarray(full_rows, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [rows.size]))
    return [(int(s), int(e), int(rows[s])) for s, e in zip(starts, stops)]


def _resolve_dipole_bispinor_lift(
    bispinor: bool, bispinor_lift: str | None = None,
) -> str | None:
    """Resolve the canonical bispinor kinetic-balance lift for dipole WFN loads."""
    if not bispinor:
        return None
    if bispinor_lift is not None:
        return bispinor_lift
    return resolve_four_current_representation(True, None).current_lift


def stream_q0_dipole_to_h5(
    out_path,
    *,
    wfn,
    sym,
    meta,
    mesh,
    nb: int,
    bispinor: bool,
    bispinor_lift: str | None = None,
    vnl_setup,
    hubbard_setup,
    skip_vnl: bool,
    gtab_file,
    band_energies: np.ndarray,
    attrs: dict,
    finite_q=None,
    nb_rows: int | None = None,
    k_tile: int | None = None,
    budget_bytes: float | None = None,
) -> int:
    """Stream q=0 velocity matrix star-wedge k-tile by k-tile directly into IBZ ``dipole.h5``.

    Loads only ``k_tile`` star-wedge wavefunctions at a time, runs ``sweep_matrix_elements``
    on that tile, writes the contiguous IBZ slab directly to ``dipole.h5`` via
    :class:`DipoleSlabWriter` (``k_storage = "ibz"``), and immediately frees each tile.
    """
    _load_deps()
    _, star, wedge_labels = _dipole_wedge_spec(wfn, sym)
    nk_full = int(sym.nk_tot)
    if star is not None:
        n_wedge = int(wedge_labels.size)
        counts = np.bincount(star.take, minlength=max(1, n_wedge))
        max_star = int(counts.max()) if counts.size else 1
    else:
        n_wedge = nk_full
        max_star = 1
    has_sym_tables = (
        star is not None
        or (hasattr(sym, "irr_idx_k") and hasattr(sym, "sym_idx_k"))
        or (getattr(sym, "parent_k_domain", "ibz") == "full_bz" and hasattr(sym, "unfolded_kpts"))
    )
    dip_star = dipole_star_tables(sym) if has_sym_tables else None
    en_arr = np.asarray(band_energies, dtype=np.float64)
    if star is not None and int(en_arr.shape[0]) == nk_full and nk_full != n_wedge:
        en_ibz = np.ascontiguousarray(en_arr[star.rows])
    else:
        en_ibz = en_arr
    if k_tile is None:
        if budget_bytes is None:
            from common.gpu_utils import device_budget_bytes
            budget_bytes = float(device_budget_bytes())
        k_tile = dipole_ibz_k_tile(
            n_wedge, nb, int(meta.nspinor), int(wfn.ngkmax),
            int(mesh.size), float(budget_bytes), max_star_size=max_star,
            nb_rows=nb_rows)
    k_tile = max(1, min(int(k_tile), max(1, n_wedge)))
    log.debug(
        f"  [dipole star-wedge k-stream] streaming {n_wedge} IBZ star-wedge k-points "
        f"({nk_full} full BZ) in tiles of {k_tile} (nb={nb}, max_star={max_star})")
    kvecs_all = np.asarray(gtab_file.kvecs)
    gtab_is_wedge = (int(kvecs_all.shape[0]) == n_wedge)
    writer_kw = {"star": dip_star} if dip_star is not None else {}
    with DipoleSlabWriter(out_path, nk=n_wedge, nb=nb, mesh=mesh,
                          nb_rows=nb_rows, **writer_kw) as writer:
        for k0 in range(0, n_wedge, k_tile):
            k1 = min(k0 + k_tile, n_wedge)
            if star is not None:
                ibz_rows = tuple(int(r) for r in wedge_labels[k0:k1])
                k_spec = IBZRows(ibz_rows)
                g_sel = slice(k0, k1) if gtab_is_wedge else wedge_labels[k0:k1]
            else:
                k_spec = list(range(k0, k1))
                g_sel = slice(k0, k1)
            eff_lift = _resolve_dipole_bispinor_lift(bool(bispinor), bispinor_lift)
            with timing.section("load_psi_sphere") as load_sec:
                psi_tile = wfn.load(
                    bands=(0, nb), k=k_spec,
                    sharding=band_sphere_spec(), bispinor=bispinor,
                    bispinor_lift=eff_lift)
                load_sec.watch(psi_tile)
            geom_tile = SweepGeometry(
                mesh=mesh, fft_grid=meta.fft_grid,
                ngkmax=int(psi_tile.shape[3]), nb=nb,
                ns=int(psi_tile.shape[2]), nk=k1 - k0,
                cell_volume=float(wfn.cell_volume))
            _, ops_tile = _q0_dipole_ops(
                geom_tile, wfn=wfn, vnl_setup=vnl_setup,
                hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                want_kinetic=False)
            with timing.section("dipole_sweep"):
                raw_tile = sweep_matrix_elements(
                    psi_tile, operator=ops_tile, geom=geom_tile,
                    gvecs=gtab_file.gvecs[g_sel],
                    gmask=gtab_file.mask[g_sel],
                    box_index=wfn.box_index(k=k_spec),
                    kvecs=kvecs_all[g_sel],
                    nb_rows=nb_rows,
                    donate_psi=True)[0]
                del psi_tile
            with timing.section("write_h5"):
                writer.write_k_slab(raw_tile, k_offset=k0, sync=True)
            del raw_tile
        with timing.section("write_h5"):
            writer.finalize(en_ibz, attrs=attrs, finite_q=finite_q)
    return k_tile


def finite_q_iq_list(requested, nk_red):
    """The finite-q q indices: ``requested``, or every stored q ``0 .. nk_red - 1``.

    The indices are reduced-BZ (stored) rows, the columns of ``sym.kq_map``;
    an index past them refuses by name (the default once ran to the full-zone
    count and raised IndexError on a symmetry-reduced WFN).
    """
    iq = list(range(int(nk_red))) if requested is None else [int(i) for i in requested]
    bad = [i for i in iq if not 0 <= i < int(nk_red)]
    if bad:
        raise ValueError(f"GATE dipole_finite_q_iq_list: got: --iq-list {bad}; want: stored q "
                         f"indices 0..{int(nk_red) - 1}; why: q runs over the WFN's stored "
                         f"(reduced-BZ) k; fix: drop them")
    return iq


def finite_q_k_tile(gtab, *, nb, nk, nspinor):
    """Full-zone k per process-local read of the finite-q preparation.

    The most k whose raw band windows (``16 · nb · ns · ngkmax`` B each, on
    this process's device) fit ``runtime.tiles.TILE_BYTES``, at least 1 and at
    most ``nk``, admitted against the device room: the tile holds that many
    windows plus one sliced k row, and when that does not fit the room the
    preparation reads one k per call (one window resident), as before
    2026-11-22.  Every process enters (``memory.room`` agrees the room).
    """
    _load_deps()
    from ffi import _services
    _services.ensure_on_path()
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime import tiles
    ngkmax = int(np.asarray(gtab.at(0)[0]).shape[0])
    per_k = 16.0 * int(nb) * int(nspinor) * ngkmax
    tile = tiles.tile_units(per_k, int(nk))
    if tile <= 1:
        return 1
    device_budget_bytes()
    routes = ((f"{tile} k per read", memory.priced((tile + 1) * per_k, "finite-q k tile: "
                                                   "raw windows + one row slice")),
              ("one k per read", memory.priced(per_k, "finite-q one k window")))
    chosen = memory.admit("dipole.finite_q_k_tile", routes, memory.room(bucketed=False))
    return tile if chosen == routes[0][0] else 1


def compute_finite_q_mtxels(
    wfn, sym, meta, vnl_setup, gtab=None,
    *,
    nb: int,
    bispinor: bool,
    iq_list: list[int],
    nv_block: int,
    nc_block: int,
    hubbard=None,
    progress_fn=None,
    diagnostic_fn=None,
    bispinor_lift: str | None = None,
    mesh=None,
):
    """Driver: produce symmetric finite-q matrix elements on G-sphere.

    ``hubbard`` (``psp.hubbard_ops.HubbardSetup``) adds dV_U/dK to both the
    ket-side and bra-side applies, through the SAME
    ``hubbard_ops.apply_hubbard_velocity_to_ket`` the q = 0 sweep uses.

    Returns numpy arrays:
      rho_cvkq[nc, nv, nk, nq] complex128  — ⟨u_{c, k-q} | u_{v, k}⟩_cell
      v_cvkq[3, nc, nv, nk, nq] complex128 — symmetric (v_R + v_L)/2 of
                                              ⟨u_{c, k-q} | v^α | u_{v, k}⟩_cell
                                              including kinetic + VNL.
      alpha_cvkq[3, nc, nv, nk, nq] complex128 or None — dimensionless
                                              ⟨u_{c,k-q}|alpha_i|u_{v,k}⟩.
      ward_residual_cvkq[nc, nv, nk, nq] complex128 or None —
          (E_c,k-q - E_v,k)_Ry rho + q_bohr^-1 · (2 alpha / alpha_fs), in Ry.
      kminq_idx[nk, nq] int32 — canonical k-q lookup.

    Direct G-sphere loads on the unique star wedge (``star_wedge_rows(sym)``)
    with zero FFT-box roundtrips — ``r_k``× fewer ``V_NL`` projector builds
    and velocity ket applies — followed by batched parent-G-sphere overlaps.
    """
    _load_deps()
    from common.kq_mapping import kminq_idx_for_iq, umklapp_G_wrap
    from psp.dft_operators import apply_kinetic_velocity_to_ket
    from symmetry_maps import bgw_signed_q_representative
    from common.collectives import gather_contiguous_processes
    from runtime.tiles import tile_units

    nk_full = int(sym.nk_tot)
    if not getattr(wfn, "occupations_are_exact_integer", True):
        raise ValueError(
            "GATE dipole_finite_q_metal_unsupported: compute_finite_q_mtxels "
            "uses an integer ifmax v/c window and is invalid on metallic WFNs."
        )
    bvec_blat_np = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    bvec_blat = jnp.asarray(bvec_blat_np, dtype=jnp.float64)
    n_occ = int(wfn.nelec)
    v_lo = max(0, n_occ - int(nv_block))
    c_lo = n_occ
    c_hi = min(n_occ + int(nc_block), int(nb))
    nv_eff = n_occ - v_lo
    nc_eff = c_hi - c_lo

    kpts_full = (np.asarray(gtab.kvecs, dtype=np.float64) if gtab is not None
                 else np.asarray(sym.unfolded_kpts, dtype=np.float64))
    energies_full_ry = (np.asarray(wfn.energies[0, :, :int(nb)],
                                   dtype=np.float64)[np.asarray(
                                       sym.irr_idx_k, dtype=np.int32)]
                        if bispinor else None)

    nq = len(iq_list)
    rho_cvkq = np.zeros((nc_eff, nv_eff, nk_full, nq), dtype=np.complex128)
    v_cvkq = np.zeros((3, nc_eff, nv_eff, nk_full, nq), dtype=np.complex128)
    alpha_cvkq = np.zeros_like(v_cvkq) if bispinor else None
    ward_residual_cvkq = np.zeros_like(rho_cvkq) if bispinor else None
    kminq_idx_kq = np.zeros((nk_full, nq), dtype=np.int32)

    qvecs_all = np.zeros((nq, 3), dtype=np.float64)
    q_cart_all = np.zeros((nq, 3), dtype=np.float64)
    G_wrap_all = np.zeros((nq, nk_full, 3), dtype=np.int32)
    for jq, iq_red in enumerate(iq_list):
        kminq_idx = kminq_idx_for_iq(sym, iq_red)
        kminq_idx_kq[:, jq] = kminq_idx
        qvec = bgw_signed_q_representative(wfn.kpoints[iq_red])
        qvecs_all[jq] = qvec
        q_cart_all[jq] = qvec @ bvec_blat_np
        G_wrap_all[jq] = np.asarray(umklapp_G_wrap(
            kpts_full, kpts_full[kminq_idx], qvec), dtype=np.int32)

    n_pairs = nq * nk_full
    if n_pairs > 0 and nv_eff > 0 and nc_eff > 0:
        nproc = int(jax.process_count())
        rank = int(jax.process_index())
        k_spec_wedge, star, wedge_labels = _dipole_wedge_spec(wfn, sym)
        gtab_wedge = padded_gvectors(wfn, k=k_spec_wedge)
        n_wedge = int(len(gtab_wedge.kvecs))
        w_per_rank = (n_wedge + nproc - 1) // nproc
        w_lo = min(rank * w_per_rank, n_wedge)
        w_hi = min(w_lo + w_per_rank, n_wedge)
        local_ws = list(range(w_lo, w_hi))

        if diagnostic_fn is not None:
            diagnostic_fn(
                f"  finite-q: applying v_kin + V_NL to {nv_eff} valence + "
                f"{nc_eff} conduction × {n_wedge} star-wedge k-points "
                f"(of {nk_full} full BZ) across {nproc} rank(s) (direct G-sphere)")

        prep_progress = LoopProgress(
            max(1, len(local_ws)),
            title="finite-q velocity preparation", item_name="star-wedge k point",
            enabled=progress_fn is not None and rank == 0)
        prep_progress.start()

        ns_req = 4 if bispinor else int(meta.nspinor)
        eff_lift = (("raw" if bispinor_lift is None else bispinor_lift)
                    if bispinor else None)
        ngkmax = int(np.asarray(gtab_wedge.at(0)[0]).shape[0])
        k_tile = finite_q_k_tile(gtab_wedge, nb=int(c_hi - v_lo),
                                 nk=max(1, w_per_rank), nspinor=ns_req)
        ns_e = vnl_ops.coupling_nspinor(vnl_setup) if vnl_setup is not None else 0
        vnl_coupling = (vnl_ops.preferred_coupling(vnl_setup)
                        if vnl_setup is not None else None)

        psi_vc_loc_list = []
        vket_vc_loc_list = []
        for t0 in range(0, len(local_ws), max(1, int(k_tile))):
            chunk_w = local_ws[t0:t0 + max(1, int(k_tile))]
            k_req = (IBZRows(tuple(int(wedge_labels[w]) for w in chunk_w))
                     if star is not None else [int(w) for w in chunk_w])
            psi_chunk = wfn.load_process_local(
                bands=(int(v_lo), int(c_hi)), k=k_req,
                bispinor=bool(bispinor), bispinor_lift=eff_lift)
            for j, w_idx in enumerate(chunk_w):
                kvec = jnp.asarray(gtab_wedge.kvecs[w_idx], dtype=jnp.float64)
                G_pad, g_mask = gtab_wedge.at(w_idx)
                Gk_int = jnp.asarray(G_pad, dtype=jnp.int32)
                gm = jnp.asarray(g_mask, dtype=jnp.float64)
                psi_vc = psi_chunk[j] * gm[None, None, :]
                psi_vc_loc_list.append(psi_vc)

                v_kin_vc = apply_kinetic_velocity_to_ket(psi_vc, Gk_int, kvec, bvec_blat)
                if vnl_setup is not None:
                    kdata = vnl_ops.build_vnl_kdata_traced(
                        kvec, Gk_int, vnl_setup, compute_dZ=True)
                    v_NL_vc = vnl_ops.apply_vnl_velocity_to_ket(
                        psi_vc[:, :ns_e], kdata.Z, kdata.dZ, vnl_coupling)
                    if v_NL_vc.shape[2] < v_kin_vc.shape[2]:
                        pad = v_kin_vc.shape[2] - v_NL_vc.shape[2]
                        v_NL_vc = jnp.concatenate([v_NL_vc, jnp.zeros(
                            v_NL_vc.shape[:2] + (pad,) + v_NL_vc.shape[3:],
                            dtype=v_NL_vc.dtype)], axis=2)
                else:
                    v_NL_vc = jnp.zeros_like(v_kin_vc)
                if hubbard is not None:
                    from psp.hubbard_ops import apply_hubbard_velocity_to_ket
                    _vu = apply_hubbard_velocity_to_ket(
                        psi_vc[:, :2], kvec, Gk_int, gm, hubbard)
                    if _vu.shape[2] < v_kin_vc.shape[2]:
                        _vu = jnp.concatenate([_vu, jnp.zeros(
                            _vu.shape[:2] + (v_kin_vc.shape[2] - _vu.shape[2],) + _vu.shape[3:],
                            dtype=_vu.dtype)], axis=2)
                    v_NL_vc = v_NL_vc + _vu
                vket_vc_loc_list.append(v_kin_vc + v_NL_vc)
                prep_progress.step()
            del psi_chunk
        prep_progress.finish()

        nvc = nv_eff + nc_eff
        if psi_vc_loc_list:
            psi_vc_loc = jnp.stack(psi_vc_loc_list, axis=0)
            vket_vc_loc = jnp.stack(vket_vc_loc_list, axis=0)
            ns_eff = int(psi_vc_loc.shape[2])
        else:
            ns_eff = ns_req
            psi_vc_loc = jnp.zeros((0, nvc, ns_eff, ngkmax), dtype=jnp.complex128)
            vket_vc_loc = jnp.zeros((0, 3, nvc, ns_eff, ngkmax), dtype=jnp.complex128)
        del psi_vc_loc_list, vket_vc_loc_list

        if nproc > 1:
            psi_vc_w = jnp.asarray(
                gather_contiguous_processes(psi_vc_loc, n_wedge, mesh=mesh))
            del psi_vc_loc
            vket_vc_w = jnp.asarray(
                gather_contiguous_processes(vket_vc_loc, n_wedge, mesh=mesh))
            del vket_vc_loc
        else:
            psi_vc_w = psi_vc_loc
            vket_vc_w = vket_vc_loc

        psi_v_w = psi_vc_w[:, :nv_eff]
        vket_v_w = vket_vc_w[:, :, :nv_eff]
        psi_c_w = psi_vc_w[:, nv_eff:]
        vket_c_w = vket_vc_w[:, :, nv_eff:]
        del psi_vc_w, vket_vc_w

        # Build compact symmetry + parent G-index tables on the star wedge.
        if star is not None:
            irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
            sidx = np.asarray(sym.sym_idx_k, dtype=np.int32)
            nss = int(np.asarray(sym.sym_matrices).shape[0])
            Smk = np.asarray(sym.sym_mats_k, dtype=np.int64)
            Smk_inv = np.rint(np.linalg.inv(Smk)).astype(np.int64)
            tnp = np.asarray(sym.translations, dtype=np.float64)
            U_all = np.asarray(
                sym.spinor_action(np.arange(2 * nss, dtype=np.int32), nspinor=ns_eff),
                dtype=np.complex128)
            R_po_all = np.asarray(
                sym.cartesian_action(
                    np.arange(2 * nss, dtype=np.int32), axial=False, time_odd=True),
                dtype=np.float64)
            Gu_all = np.empty((nk_full, 3), dtype=np.int64)
            for k in range(nk_full):
                sk = int(sidx[k])
                Gu_all[k] = sym.get_umklapp_vector(wfn, k, sk, int(irr[k]), Smk[sk])
            parent_to_w = {int(p): w for w, p in enumerate(wedge_labels)}
            k_to_w = np.asarray([parent_to_w[int(irr[k])] for k in range(nk_full)], dtype=np.int32)
        else:
            irr = np.arange(nk_full, dtype=np.int32)
            sidx = np.zeros(nk_full, dtype=np.int32)
            nss = 1
            Smk = np.eye(3, dtype=np.int64)[None, :, :]
            Smk_inv = Smk.copy()
            tnp = np.zeros((1, 3), dtype=np.float64)
            U_all = np.eye(ns_eff, dtype=np.complex128)[None, :, :]
            R_po_all = np.eye(3, dtype=np.float64)[None, :, :]
            Gu_all = np.zeros((nk_full, 3), dtype=np.int64)
            k_to_w = np.arange(nk_full, dtype=np.int32)

        gvecs_w = [np.asarray(gtab_wedge.gvecs[w], dtype=np.int32) for w in range(n_wedge)]
        ngk_w = [int(gtab_wedge.ngk[w]) for w in range(n_wedge)]
        g_indices_w = [build_g_table_index(gvecs_w[w], ngk_w[w]) for w in range(n_wedge)]

        eval_pairs = [(k, jq) for jq in range(nq) for k in range(nk_full)]
        n_eval = len(eval_pairs)
        if diagnostic_fn is not None:
            diagnostic_fn(
                f"  finite-q: evaluating {n_eval} (k, q) pairs directly from "
                f"{n_wedge} star-wedge parents")

        # Partition eval_pairs evenly across ranks and evaluate via direct IBZ-parent kernel.
        p_per_rank = (n_eval + nproc - 1) // nproc
        p_lo = min(rank * p_per_rank, n_eval)
        p_hi = min(p_lo + p_per_rank, n_eval)
        n_loc_eval = p_hi - p_lo

        bytes_per_pair = max(
            1,
            (4 * nc_eff + 4 * nv_eff) * ns_eff * ngkmax * 16
            + (8 * nc_eff * nv_eff) * 16
            + 20 * ngkmax)
        pair_bs = int(tile_units(bytes_per_pair, max(1, p_per_rank)))

        rho_eval_loc = np.zeros((p_per_rank, nc_eff, nv_eff), dtype=np.complex128)
        v_eval_loc = np.zeros((p_per_rank, 3, nc_eff, nv_eff), dtype=np.complex128)
        alpha_eval_loc = (np.zeros((p_per_rank, 3, nc_eff, nv_eff), dtype=np.complex128)
                          if bispinor else None)
        alphas_4 = _dirac_alpha_matrices() if bispinor else None
        zero3 = np.zeros(3, dtype=np.int32)

        pair_progress = LoopProgress(
            max(1, n_loc_eval),
            title="finite-q matrix elements", item_name="orbit (k, q) pair",
            enabled=progress_fn is not None and rank == 0)
        pair_progress.start()

        for h0 in range(0, n_loc_eval, pair_bs):
            h1 = min(h0 + pair_bs, n_loc_eval)
            cnt = h1 - h0
            w_bra_b = np.zeros((pair_bs,), dtype=np.int32)
            w_ket_b = np.zeros((pair_bs,), dtype=np.int32)
            th_bra_b = np.zeros((pair_bs,), dtype=bool)
            th_ket_b = np.zeros((pair_bs,), dtype=bool)
            w_spin_b = np.zeros((pair_bs, ns_eff, ns_eff), dtype=np.complex128)
            w_alpha_b = (np.zeros((pair_bs, 3, ns_eff, ns_eff), dtype=np.complex128)
                         if bispinor else np.zeros((pair_bs, 1, 1, 1), dtype=np.complex128))
            r_ket_b = np.zeros((pair_bs, 3, 3), dtype=np.float64)
            r_bra_b = np.zeros((pair_bs, 3, 3), dtype=np.float64)
            map_b = np.zeros((pair_bs, ngkmax), dtype=np.int32)
            tau_ph_b = np.zeros((pair_bs, ngkmax), dtype=np.complex128)

            for t in range(cnt):
                ik_i, jq_i = eval_pairs[p_lo + h0 + t]
                ikmq_i = int(kminq_idx_kq[ik_i, jq_i])
                wb = int(k_to_w[ikmq_i])
                wk = int(k_to_w[ik_i])
                sb = int(sidx[ikmq_i])
                sk = int(sidx[ik_i])
                w_bra_b[t] = wb
                w_ket_b[t] = wk
                th_bra_b[t] = (sb >= nss)
                th_ket_b[t] = (sk >= nss)
                w_spin_b[t] = U_all[sb].conj().T @ U_all[sk]
                if bispinor:
                    w_alpha_b[t] = np.einsum(
                        "ij,ajk,kl->ail", U_all[sb].conj().T, alphas_4, U_all[sk])
                r_ket_b[t] = R_po_all[sk]
                r_bra_b[t] = R_po_all[sb]

                g_ket_arr = gvecs_w[wk]
                ng_k = ngk_w[wk]
                G_ket = g_ket_arr[:ng_k].astype(np.int64)
                shift = -Gu_all[ik_i] + Gu_all[ikmq_i] + G_wrap_all[jq_i, ik_i].astype(np.int64)
                G_bra_tgt = (G_ket @ Smk[sk].T + shift[None, :]) @ Smk_inv[sb].T
                g_pad = np.zeros_like(g_ket_arr)
                g_pad[:ng_k] = G_bra_tgt
                gi, gv = lookup_g_wrap_indexed(g_indices_w[wb], g_pad, zero3, ngk_center=ng_k)
                map_b[t] = gi
                tb, tk = tnp[sb % nss], tnp[sk % nss]
                if np.any(np.abs(tb) > 1.0e-12) or np.any(np.abs(tk) > 1.0e-12):
                    G_bra_m = gvecs_w[wb][gi[:ng_k]].astype(np.int64)
                    arg = (G_bra_m @ Smk[sb].T) @ tb - (G_ket @ Smk[sk].T) @ tk
                    tau_ph_b[t, :ng_k] = np.where(gv[:ng_k], np.exp(1j * arg), 0.0)
                else:
                    tau_ph_b[t, :ng_k] = gv[:ng_k].astype(np.float64)

            rho_dev, v_dev, alpha_dev = _batched_parent_finite_q_overlap(
                psi_c_w, psi_v_w, vket_v_w, vket_c_w,
                jnp.asarray(w_bra_b, dtype=jnp.int32),
                jnp.asarray(w_ket_b, dtype=jnp.int32),
                jnp.asarray(th_bra_b),
                jnp.asarray(th_ket_b),
                jnp.asarray(w_spin_b, dtype=jnp.complex128),
                jnp.asarray(w_alpha_b, dtype=jnp.complex128),
                jnp.asarray(r_ket_b, dtype=jnp.float64),
                jnp.asarray(r_bra_b, dtype=jnp.float64),
                jnp.asarray(map_b, dtype=jnp.int32),
                jnp.asarray(tau_ph_b, dtype=jnp.complex128),
                selected_dirac_current=bool(bispinor),
            )
            if bispinor:
                rho_h, v_h, alpha_h = jax.device_get((rho_dev, v_dev, alpha_dev))
                alpha_eval_loc[h0:h1] = np.asarray(alpha_h)[:cnt]
            else:
                rho_h, v_h = jax.device_get((rho_dev, v_dev))
            rho_eval_loc[h0:h1] = np.asarray(rho_h)[:cnt]
            v_eval_loc[h0:h1] = np.asarray(v_h)[:cnt]
            for _ in range(cnt):
                pair_progress.step()
        del psi_v_w, vket_v_w, psi_c_w, vket_c_w
        pair_progress.finish()

        if nproc > 1:
            rho_eval = gather_contiguous_processes(rho_eval_loc, n_eval, mesh=mesh)
            v_eval = gather_contiguous_processes(v_eval_loc, n_eval, mesh=mesh)
            alpha_eval = (gather_contiguous_processes(alpha_eval_loc, n_eval, mesh=mesh)
                          if bispinor else None)
        else:
            rho_eval = rho_eval_loc[:n_eval]
            v_eval = v_eval_loc[:n_eval]
            alpha_eval = alpha_eval_loc[:n_eval] if bispinor else None

        # Scatter evaluated (k, q) pairs into full (c, v, k, q) arrays.
        for idx_e, (ik_i, jq_i) in enumerate(eval_pairs):
            rho_cvkq[:, :, ik_i, jq_i] = rho_eval[idx_e]
            v_cvkq[:, :, :, ik_i, jq_i] = v_eval[idx_e]
            if bispinor:
                alpha_cvkq[:, :, :, ik_i, jq_i] = alpha_eval[idx_e]

        if bispinor:
            for jq in range(nq):
                e_c = energies_full_ry[kminq_idx_kq[:, jq], c_lo:c_hi]    # (nk, nc)
                e_v = energies_full_ry[:, v_lo:n_occ]                     # (nk, nv)
                delta_e = e_c.T[:, None, :] - e_v.T[None, :, :]           # (nc, nv, nk)
                ward_residual_cvkq[:, :, :, jq] = (
                    delta_e * rho_cvkq[:, :, :, jq]
                    + (2.0 / ALPHA_FS) * np.einsum(
                        "a,acvk->cvk", q_cart_all[jq], alpha_cvkq[:, :, :, :, jq],
                        optimize=True))

        if diagnostic_fn is not None:
            for jq, iq_red in enumerate(iq_list):
                max_rho = float(np.max(np.abs(rho_cvkq[:, :, :, jq])))
                max_v = float(np.max(np.abs(v_cvkq[:, :, :, :, jq])))
                diagnostic_fn(
                    f"    iq={iq_red:>3d}  q_signed="
                    f"{tuple(float(v) for v in qvecs_all[jq])}  "
                    f"|rho|_∞={max_rho:.5e}  |v|_∞={max_v:.5e}")

    return (rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq,
            kminq_idx_kq, n_occ, v_lo, c_hi)

# --------------------------
# Provenance: which WFN and which band window produced this dipole.h5
# --------------------------
#
# ``dipole.h5`` is generated ONCE, out of band, and then read by every
# later GW run in the directory.  Its contents depend on (a) the WFN's
# eigenstates and (b) the deck's band window — and nothing on disk
# recorded either, so regenerating WFN.h5 (new nbnd, new NSCF, new
# k-grid) and leaving the old dipole.h5 in place produces a file of the
# right SHAPE with the wrong CONTENTS.  ``gw.head_correction`` already
# checks the band COUNT and ``nk``; neither catches that case.
#
# The fingerprint covers the in-memory eigenvalue/k-point header, the complete
# on-disk mean-field header, and bounded samples of the G vectors and fixed-
# gauge coefficients.  It is independent of the WFN's path and inode; see
# ``common.parallel_transport.wfn_fingerprint`` for the exact coverage bound.

_DIPOLE_Q0_OPERATOR_SCHEME = "lorrax.dipole_q0.exact_reduced_origin/v1"

_PROV_ATTRS = ("prov_wfn_sha256", "prov_wfn_fingerprint_scheme",
               "prov_nval", "prov_ncond", "prov_nband",
               "prov_nb_written", "prov_bispinor", "prov_skip_vnl",
               "prov_vnl_mode", "prov_wfn_file",
               "prov_nspinor", "prov_soc",
               "prov_q0_operator_scheme", "prov_hubbard")

def dipole_provenance(*, wfn, wfn_path, nval, ncond, nband,
                      nb_written, bispinor, skip_vnl, vnl_mode,
                      nspinor=None,
                      soc=None, hubbard=None) -> dict:
    """The root attributes recording what this ``dipole.h5`` was built from.

    ``hubbard`` is the DFT+U stamp from ``psp.hubbard_ops``: ``'none'`` (no
    DFT+U in the mean field), ``'skip_vnl'``, or the canonical JSON of the
    occupations hash, U/J/B per shell, formulation and projector.
    ``check_dipole_provenance`` enforces it; an absent stamp reads as
    ``'none'`` (every file written before V_U existed lacks it).

    ``nspinor`` (the WFN's spin representation) and ``soc`` (the RESOLVED
    j-resolved/j-averaged V_NL choice, ``vnl_setup.soc`` — automatic,
    measured against the wavefunctions when nothing declares it) follow
    the same ``None`` = pre-knob-caller reading.  ``prov_nspinor`` is
    enforced by ``check_dipole_provenance`` (INVARIANTS row 3:
    representation is part of the reuse contract); ``prov_soc`` stays
    record-only — the consumer could re-measure, but the stamp is the
    cheap, honest record of what THIS file was built with.
    """
    _load_deps()
    attrs = {
        "prov_wfn_sha256": wfn_fingerprint(wfn),
        "prov_wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "prov_wfn_file": str(wfn_path),
        "prov_nval": int(nval),
        "prov_ncond": int(ncond),
        "prov_nband": int(nband),
        "prov_nb_written": int(nb_written),
        "prov_bispinor": bool(bispinor),
        "prov_skip_vnl": bool(skip_vnl),
        "prov_vnl_mode": str(vnl_mode),
    }
    if hubbard is not None:
        attrs["prov_hubbard"] = str(hubbard)
    # ``analytic`` does not identify the implementation.  In
    # particular, 5036f21b replaced the old sqrt(q^2+1e-8) projector
    # regularizer and approximate l>0 origin row by exact reduced-radial
    # moments.  That reaches ordinary Gamma-point dZ and therefore the stored
    # velocity.  Fail closed across that boundary rather than calling two
    # different operator discretisations the same artifact.
    attrs["prov_q0_operator_scheme"] = _DIPOLE_Q0_OPERATOR_SCHEME
    if nspinor is not None:
        attrs["prov_nspinor"] = int(nspinor)
    if soc is not None:
        attrs["prov_soc"] = bool(soc)
    return attrs


def _note_parallel_transport_dropped(args, reason) -> None:
    """The message a dropped default parallel-transport artifact leaves where
    it happens; every rank's log keeps the full text (``GATE <id>``) at INFO.

    A WARNING when a collapsed-axis gate (``GATE pt_collapsed_axis_*``) drops
    it on a grid with more than one k; a NOTE on a Gamma-only grid
    (``args.parallel_transport_gamma_only``) and for any other reason.
    ``reason`` is the stage's refusal (its ``GATE <id>: ...`` text) or plain
    words; the id is kept on ``args`` for the RESULTS row.
    """
    _load_deps()
    text = " ".join(str(reason).split())
    gate = GATE_RE.match(text)
    ident, body = ((gate.group(1), text[gate.end():]) if gate
                   else ("parallel_transport_not_written", text))
    body, _, fix = body.partition("Fix: ")
    warn = (ident.startswith("pt_collapsed_axis")
            and not getattr(args, "parallel_transport_gamma_only", False))
    args.parallel_transport_dropped = (f"[{ident}]; see the WARNING above"
                                       if warn else ident)
    log.warning("parallel_transport.h5 not written; dipole.h5 is unaffected",
                extra=message(ident, kind=None if warn else "NOTE",
                              lines=(body.strip(),),
                              fix=fix.strip().rstrip(".") or None))


def _sidecar_line(key: str):
    """An ``emit`` that keeps a component's receipt line in the JSON sidecar."""
    def emit(line: str = "") -> None:
        log.debug(str(line), extra=record(key, text=str(line)))
    return emit


def _publish_dft_velocity(args, H_v, psi_G, *, return_collapsed_position: bool = False, **kwargs):
    """The artifact's velocity stage; returns its path (or ``(path, pos)``), or None when dropped.

    A DEFAULTED artifact whose velocity stage refuses (a deterministic
    ``ValueError`` on every rank, e.g. ``GATE pt_collapsed_axis_cut_density``)
    is dropped with the reason in the report; an explicit one refuses.
    """
    import os
    pt_path = Path(args.parallel_transport_out).resolve()
    if not getattr(args, "parallel_transport_defaulted", False):
        pos = publish_dft_velocity(
            pt_path, H_v, psi_G,
            return_collapsed_position=return_collapsed_position, **kwargs)
        return (pt_path, pos) if return_collapsed_position else pt_path
    try:
        pos = publish_dft_velocity(
            pt_path, H_v, psi_G,
            return_collapsed_position=return_collapsed_position, **kwargs)
    except ValueError as exc:
        from common.collectives import rank0_transaction
        rank0_transaction(
            pt_path,
            stage="pt_drop_velocity_cleanup",
            write=lambda: os.remove(pt_path) if pt_path.exists() else None,
        )
        _note_parallel_transport_dropped(args, exc)
        log.info(f"  Berry curvature (for [A_k, Sigma_k]): not written ({exc})")
        return (None, None) if return_collapsed_position else None
    return (pt_path, pos) if return_collapsed_position else pt_path


def _complete_parallel_transport(args, pt_path, **kwargs):
    """The link stage; a DEFAULTED artifact that cannot complete is dropped.

    An explicitly requested artifact refuses as before.  The default one
    (``args.parallel_transport_defaulted``) was written under
    ``parallel_transport.h5.partial``: on success it is renamed to
    ``parallel_transport.h5``; a ``ValueError`` of the link stage (a
    deterministic table or stencil refusal, raised on every rank) removes it,
    says why, and the dipole step continues.
    """
    import os
    from common.collectives import rank0_transaction
    if not getattr(args, "parallel_transport_defaulted", False):
        complete_parallel_transport(pt_path, **kwargs)
        return pt_path
    final = Path(str(pt_path)[:-len(".partial")])
    try:
        complete_parallel_transport(pt_path, **kwargs)
    except ValueError as exc:
        rank0_transaction(
            pt_path,
            stage="pt_drop_link_cleanup",
            write=lambda: os.remove(pt_path) if Path(pt_path).exists() else None,
        )
        _note_parallel_transport_dropped(args, exc)
        log.info(f"  Berry curvature (for [A_k, Sigma_k]): not written ({exc})")
        return None
    rank0_transaction(
        final,
        stage="pt_publish_final",
        write=lambda: os.replace(pt_path, final),
    )
    return final


def _parallel_transport_outer_bands(
    args, wfn, head_nbands, parser,
    *,
    protected_nbands: int | None = None,
    cap_to_protected: bool | None = None,
):
    """``(sweep extent, head extent)``: the outer set when links are written.

    A defaulted artifact (``args.parallel_transport_defaulted``) is dropped
    here when the k grid has no link stencil on some axis
    (``common.parallel_transport.undersampled_link_axes``).  On small decks its
    outer set defaults to ``min(WFN bands, ceil(1.25 x head))``: a buffer that
    holds the outer edge's link collapse (Fe 4^3: head 35, outer 44).  When the
    default artifact would force a monolithic bulk load of a large sum-band
    window (``cap_to_protected`` and ``head_nbands > protected_nbands``), its
    default band set is capped to ``protected_nbands`` (e.g. ``nelec + ncond``)
    so ``pt_capped = True`` and ``dipole.h5`` continues to k-stream within HBM.

    The head is the deck's band set (``head_nbands``); the links run on an
    outer set above it (``--parallel-transport-bands``, default every WFN
    band) and the velocity gate judges only the head block
    (:func:`file_io.parallel_transport.complete_velocity_validation`).
    Passing an explicit ``--parallel-transport-bands N`` with
    ``1 <= N < head_nbands`` caps parallel transport to the leading ``N``
    protected bands while keeping ``dipole.h5`` on ``head_nbands``.
    Without links the extent is the head's.
    """
    _load_deps()
    from common.parallel_transport import undersampled_link_axes
    args.parallel_transport_gamma_only = all(
        int(n) == 1 for n in np.asarray(wfn.kgrid).reshape(-1)[:3])
    if getattr(args, "parallel_transport_defaulted", False) and \
            undersampled_link_axes(wfn.kgrid):
        log.info("  Berry curvature (for [A_k, Sigma_k]): not written (the k grid "
                 f"{tuple(int(n) for n in wfn.kgrid)} has no link stencil on "
                 f"{undersampled_link_axes(wfn.kgrid)})")
        args.parallel_transport_dropped = (
            f"the k grid {tuple(int(n) for n in wfn.kgrid)} has no link "
            f"stencil on {undersampled_link_axes(wfn.kgrid)}")
        args.parallel_transport_out = None
    if (args.parallel_transport_out is None
            or args.parallel_transport_velocity_only):
        args.parallel_transport_sweep_bands = int(head_nbands)
        args.parallel_transport_head_bands = int(head_nbands)
        return int(head_nbands), int(head_nbands)
    req = int(getattr(args, "parallel_transport_bands", 0))
    eff_protected = protected_nbands
    dip_rows_req = int(getattr(args, "dipole_band_rows", 0))
    if 0 < dip_rows_req < int(head_nbands):
        eff_protected = (dip_rows_req if eff_protected is None
                         else min(int(eff_protected), dip_rows_req))
    do_cap = ((eff_protected is not None) if cap_to_protected is None
              else bool(cap_to_protected))
    if (req == 0
            and getattr(args, "parallel_transport_defaulted", False)
            and do_cap
            and eff_protected is not None
            and int(head_nbands) > int(eff_protected) >= 1):
        outer = min(int(wfn.nbands), max(int(eff_protected), 1))
        log.info(
            f"  Berry curvature (default): capping parallel_transport bands to "
            f"protected window [1, {outer}] (of {int(head_nbands)} dipole bands) "
            "so q=0 dipole streams within device HBM.")
    else:
        outer = req or min(int(wfn.nbands), -(-5 * int(head_nbands) // 4))
    if not 1 <= outer <= int(wfn.nbands):
        parser.error(
            f"--parallel-transport-bands={outer} must lie in "
            f"[1, {int(wfn.nbands)}] (the WFN's bands)")
    args.parallel_transport_sweep_bands = int(outer)
    args.parallel_transport_head_bands = min(int(head_nbands), int(outer))
    return max(int(head_nbands), int(outer)), int(head_nbands)


def _resolve_dipole_nb_written(wfn, *, ncond, nband) -> int:
    """Band extent of the ordinary q→0 matrix written by this driver.

    ``ncond`` is not otherwise an operand of the ordinary dipole sweep: the
    producer loads ``[0, nb_written)`` and evaluates the full square operator
    on that manifold.  Keep the resolution here because provenance may relax
    a literal ``ncond`` mismatch only when both decks resolve to this same
    physical matrix extent.  The optional ``finite_q`` payload is different:
    its conduction axis is literally sliced with ``ncond`` and is therefore
    handled as an explicit exception by :func:`check_dipole_provenance`.
    """
    return min(
        int(wfn.nbands),
        max(int(wfn.nelec) + int(ncond), int(nband)),
    )


def _should_cap_default_pt(
    args, *, params, wfn, sym, head_nbands: int, bispinor: bool, mesh,
) -> bool:
    """Return True when default PT should be capped to the protected window."""
    deck_mem_gb = float((params or {}).get("memory_per_device_gb") or 0.0)
    if deck_mem_gb > 0.0:
        try:
            from common.gpu_utils import resolve_device_budget_gb
            resolve_device_budget_gb(deck_mem_gb)
        except Exception:  # noqa: BLE001
            pass
    from common.gpu_utils import device_budget_bytes
    budget_est = float(device_budget_bytes())
    _, star_est, wl_est = _dipole_wedge_spec(wfn, sym)
    nw_est = int(wl_est.size) if star_est is not None else int(sym.nk_tot)
    ns_est = 4 if bispinor else int(wfn.nspinor)
    P_est = max(1, int(mesh.size))
    outer_default = min(int(wfn.nbands), -(-5 * int(head_nbands) // 4))
    psi_est = (float(nw_est) * float(outer_default) * float(ns_est)
               * float(wfn.ngkmax) * 16.0 / P_est)
    hv_est = (2.0 * float(sym.nk_tot) * 3.0 * float(outer_default)
              * float(outer_default) * 16.0 / P_est)
    return bool(
        (budget_est > 0.0 and (psi_est + hv_est) > 0.25 * budget_est)
        or (0 < int(args.dipole_band_rows) < int(head_nbands))
    )






def _prov_show(v) -> str:
    if isinstance(v, bytes):
        v = v.decode()
    return (v[:12] + "…") if isinstance(v, str) and len(v) > 13 else str(v)


# --------------------------
# Main driver
# --------------------------

#: The report's major-stage table: ``(label, timing sections...)``.
_STAGES = (
	("wavefunction & V_NL setup", "load_wfn", "vnl_setup"),
	("psi(G) sphere read", "load_psi_sphere"),
	("q=0 velocity", "dipole_sweep"),
	("Berry curvature", "parallel_transport_velocity",
	 "parallel_transport_links"),
	("Berry check", "parallel_transport_validation"),
	("finite-q matrices", "finite_q"),
	("artifact write", "write_h5"),
)

def build_parser() -> argparse.ArgumentParser:
	"""The dipole CLI.  Below the startup call: its V_NL-sign choices come
	from ``common.mtxel_sweep``, which imports jax (tests/test_cli_help_seam.py
	carries that as debt)."""
	parser = argparse.ArgumentParser(allow_abbrev=False, description="Dipole/velocity matrix elements <mk|v|nk>")
	parser.add_argument(
		"-i",
		"--input",
		required=True,
		help="Input file (INI-like) with [cohsex] block",
	)
	parser.add_argument(
		"--vnl-mode",
		choices=["analytic", "numeric"],
		default="analytic",
		help="Nonlocal velocity evaluation.  `analytic` (dZ) is the "
		     "production arm and the default.  `numeric` is the "
		     "finite-difference validation arm for the analytic path: "
		     "it is far slower and is not for production runs.",
	)
	parser.add_argument(
		"--vnl-h",
		type=float,
		default=1e-5,
		help="Finite-difference step h for --vnl-mode=numeric (in |K_cart| units)",
	)
	parser.add_argument(
		"--vnl-h-rel",
		type=float,
		default=0.0,
		help="Relative step: fraction of median |K|; used if larger than --vnl-h",
	)
	parser.add_argument(
		"--vnl-num-scheme",
		choices=["naive", "richardson"],
		default="naive",
		help="Numeric FD on V_NL: naive central or Richardson-extrapolated",
	)
	parser.add_argument(
		"--skip-vnl",
		action="store_true",
		help="Skip the i[r,V_NL] commutator term — write p̂ only. Used to "
		     "match BGW's `use_momentum` keyword for apples-to-apples "
		     "absorption comparison.",
	)
	parser.add_argument(
		"--pseudo-dir", "--pseudo_dir",
		dest="pseudo_dir",
		default=None,
		help="Directory holding the deck's *.upf files.  Default: the input "
		     "file's own directory, then ../qe/scf and ../qe/nscf.",
	)
	# There is deliberately NO --soc flag: j-resolved vs j-averaged V_NL is
	# read from QE's <spinorbit> inside build_vnl_setup (resolve_soc_mode).
	parser.add_argument(
		"-o", "--output", "--out",
		dest="out",
		type=str,
		default="dipole.h5",
		help="Output filename (default: dipole.h5)",
	)
	parser.add_argument(
		"--report-file",
		type=str,
		default=None,
		help="Human-readable calculation report (default: dipole.out beside --out)",
	)
	parser.add_argument(
		"--parallel-transport-out",
		type=str,
		default=None,
		help="SlabIO parallel-transport output.  Default: parallel_transport.h5 "
		     "beside --out whenever the k grid supports links (the SC head "
		     "then defaults to sc_head_update = parallel_transport); "
		     "--no-parallel-transport skips it.",
	)
	parser.add_argument(
		"--no-parallel-transport",
		action="store_true",
		help="Do not write the default parallel-transport artifact.",
	)
	parser.add_argument(
		"--parallel-transport-velocity-only",
		action="store_true",
		help="Write ONLY the exact DFT p-matrix velocity stage of the "
		     "--parallel-transport-out artifact (v = p + i[r,V_NL]); skip "
		     "the nearest-neighbour link stream, the fourth-order "
		     "connection and the mandatory velocity-identity validation "
		     "entirely, so this producer runs on decks whose mesh cannot "
		     "support the link stencil on every axis (a collapsed 2D slab "
		     "kgrid, or an undersampled one).  Matches the consumer "
		     "contract of sc_head_update=dft_velocity "
		     "(gw.qsgw_head.load_dft_velocity_head), which reads this same "
		     "dataset and requires neither links nor a completed "
		     "validation.  Requires --parallel-transport-out.",
	)
	parser.add_argument(
		"--dipole-band-rows",
		type=int,
		default=0,
		help="Optional cap on the leading band rows written to dipole_cart "
		     "(shape (3, nk, N, head_nbands)).  0 (default) writes the full "
		     "square (3, nk, head_nbands, head_nbands) matrix.",
	)
	parser.add_argument(
		"--parallel-transport-bands",
		type=int,
		default=0,
		help="Band set of the parallel-transport links (and of the "
		     "velocity written with them): bands 1..N.  0 (default) takes "
		     "min(WFN bands, ceil(1.25 x the deck's bands)).  Values below "
		     "the deck's bands cap parallel transport to the leading N "
		     "protected bands while keeping dipole.h5 on the full deck bands.",
	)
	parser.add_argument(
		"--parallel-transport-rcond",
		type=float,
		default=1.0e-10,
		help="Relative singular-value cutoff passed to distributed "
		     "polar_factor (default: 1e-10).",
	)
	parser.add_argument(
		"--parallel-transport-validation-atol",
		type=float,
		default=5.0e-4,
		help="Absolute tolerance of the reconstructed-vs-exact DFT velocity "
		     "diagnostic (default: 5e-4).  A warning level only.",
	)
	parser.add_argument(
		"--parallel-transport-validation-rtol",
		type=float,
		default=5.0e-3,
		help="Relative tolerance of the reconstructed-vs-exact DFT velocity "
		     "diagnostic (default: 5e-3).  Above it the dipole step warns "
		     "that the k grid is underconverged for the links; the artifact "
		     "is written either way and the SC head serves its Sigma term.",
	)
	parser.add_argument(
		"--with-finite-q",
		action="store_true",
		help="Also compute finite-q SOS matrix elements rho_mnkq + v_mnkq "
			 "for the c-v block on a list of reduced-BZ q-points.  Output "
			 "datasets are added to dipole.h5 alongside the existing q=0 "
			 "(dipole_cart, deltaE) blocks.",
	)
	parser.add_argument(
		"--static-gauge-hall-only",
		action="store_true",
		help="Run only the canonical full-BZ uniform-current sweep and print "
		     "its raw Hall pseudovector. This does not write dipole.h5 or "
		     "fabricate any other static-gauge response term.",
	)
	parser.add_argument(
		"--static-gauge-hall-out",
		type=str,
		default=None,
		help="Optional immutable SlabIO output for --static-gauge-hall-only.",
	)
	parser.add_argument(
		"--iq-list",
		type=int,
		nargs='+',
		default=None,
		help="Reduced-BZ q-indices for --with-finite-q (default: every stored q, "
		     "0..nk_red-1).",
	)
	return parser


def parse_args(argv=None):
	"""``(parser, args)`` with the flag combinations that need no deck refused."""
	parser = build_parser()
	args = parser.parse_args(argv)

	if int(args.dipole_band_rows) < 0:
		parser.error("--dipole-band-rows must be >= 0")
	if int(args.parallel_transport_bands) < 0:
		parser.error("--parallel-transport-bands must be >= 0")
	if args.static_gauge_hall_out is not None and not args.static_gauge_hall_only:
		parser.error(
			"--static-gauge-hall-out requires --static-gauge-hall-only")
	# The standard dipole step writes the parallel-transport artifact too,
	# unless another producer is selected or the operator cannot carry it;
	# a k grid without a link stencil drops it after the WFN loads
	# (_parallel_transport_outer_bands).
	args.parallel_transport_defaulted = bool(
		args.parallel_transport_out is None and not args.no_parallel_transport
		and not (args.static_gauge_hall_only
		         or args.with_finite_q or args.skip_vnl)
		and args.vnl_mode == "analytic")
	if args.parallel_transport_defaulted:
		# Written under a partial name and renamed once its links complete
		# (_complete_parallel_transport), so a failed default link stage
		# leaves no artifact for the SC default to pick up.
		args.parallel_transport_out = str(
			Path(args.out).resolve().with_name("parallel_transport.h5.partial"))
	if args.parallel_transport_velocity_only and args.parallel_transport_out is None:
		parser.error(
			"--parallel-transport-velocity-only requires "
			"--parallel-transport-out: it names the file to write the "
			"velocity-only artifact to")
	if args.static_gauge_hall_only:
		if args.vnl_mode != "analytic" or args.skip_vnl:
			parser.error(
				"--static-gauge-hall-only requires the analytic VNL operator")
		if (args.parallel_transport_out is not None
				or args.with_finite_q):
			parser.error(
				"--static-gauge-hall-only cannot be combined with another "
				"dipole/PT/finite-q producer")
	if args.parallel_transport_out is not None:
		if Path(args.parallel_transport_out).resolve() == Path(args.out).resolve():
			parser.error(
				"--parallel-transport-out and --out must name different files; "
				"the dipole writer opens --out with truncation")
		if args.vnl_mode != "analytic":
			parser.error(
				"--parallel-transport-out requires --vnl-mode=analytic: "
				"the artifact stores the exact sharded DFT velocity from "
				"the production sweep, not the gathered numeric debug arm")
		if args.skip_vnl:
			parser.error(
				"--parallel-transport-out cannot be combined with --skip-vnl: "
				"velocity_dft_cart must contain p + i[r,V_NL]")
		if not math.isfinite(args.parallel_transport_rcond) \
				or float(args.parallel_transport_rcond) <= 0.0:
			parser.error("--parallel-transport-rcond must be finite and positive")
		for name, value in (
				("--parallel-transport-validation-atol",
				 args.parallel_transport_validation_atol),
				("--parallel-transport-validation-rtol",
				 args.parallel_transport_validation_rtol),
		):
			if not math.isfinite(value) or float(value) < 0.0:
				parser.error(f"{name} must be finite and non-negative")
	return parser, args


def _report_run_facts(report, *, args, params, wfn, wfn_path, sym, meta, pseudos,
                      vnl_setup, hubbard_setup, hubbard_in, hubbard_stamp,
                      bispinor, nval, ncond, nband, nband_eff, head_nbands,
                      input_file: str | None = None) -> None:
    """Compact METHOD, INPUT FILES, WAVEFUNCTIONS, MEMORY PLAN (print-only)."""
    from common.memory_plan import build_dipole_memory_plan, device_memory_limits
    from psp.pseudos import upf_input_note

    deck_mem_gb = float((params or {}).get("memory_per_device_gb") or 0.0)
    if deck_mem_gb > 0.0:
        try:
            from common.gpu_utils import resolve_device_budget_gb
            resolve_device_budget_gb(deck_mem_gb)
        except Exception:  # noqa: BLE001
            pass

    report.environment(wfn=wfn, lines=(
        "Matrix storage : distributed band blocks on the X x Y mesh",
        "Output writer  : SlabIO collective write from the band shards",
    ))
    req_nb = (params or {}).get("nband") or (params or {}).get("number_bands")
    nb_adj = ""
    if req_nb is not None:
        req_i = int(req_nb)
        if int(head_nbands) < req_i:
            nb_adj = f"; clamped from {req_i}"
        elif int(head_nbands) > req_i:
            nb_adj = f"; widened from {req_i} to cover nelec+ncond"
    op_val = "p (V_NL omitted)" if args.skip_vnl else "p + i[V_NL, r]"
    if hubbard_setup is not None:
        op_val += f" + i[V_U, r] ({hubbard_in.card.formulation})"
    if not args.skip_vnl and str(args.vnl_mode) != "analytic":
        op_val += f" ({args.vnl_mode} FD)"
    pt_outer = getattr(args, "parallel_transport_sweep_bands", None)
    link_nb = (int(pt_outer) if pt_outer is not None else int(nband_eff))
    if args.parallel_transport_out is not None:
        berry_val = "enabled (for QSGW commutator [A_k, Sigma_k])"
        if link_nb != int(head_nbands):
            berry_val += f", link bands {band_range(0, link_nb)}"
    else:
        berry_val = "disabled"
    method_rows: list[tuple[str, str]] = [
        ("operator", op_val),
        ("bands", f"{band_range(0, head_nbands)} ({head_nbands} of {int(wfn.nbands)}{nb_adj})"),
        ("Berry curvature", berry_val),
    ]
    if args.with_finite_q:
        method_rows.append(("finite-q SOS", "enabled"))
    if getattr(args, "dipole_band_rows", 0):
        method_rows.append(("row cap", band_range(0, int(args.dipole_band_rows))))
    report.heading("Method")
    report.emit_lines(kv_block_lines(method_rows))

    from common.input_preflight import InputFileSpec, validate_input_files
    _kg = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    _nb = int(np.asarray(wfn.energies).shape[-1])
    _specs: list[InputFileSpec] = []
    if input_file:
        _specs.append(InputFileSpec("input deck", str(input_file), kind="deck", required=True))
    _specs.append(InputFileSpec(
        "wavefunctions", str(wfn_path), kind="wfn", required=True,
        note=f"{_kg[0]}x{_kg[1]}x{_kg[2]} ({int(sym.nk_red)} IBZ), {_nb} bands",
    ))
    if not args.skip_vnl:
        for _el in sorted(pseudos):
            _p_path = getattr(pseudos[_el], "_source_path", None)
            if _p_path:
                _specs.append(InputFileSpec(
                    f"UPF ({_el})", str(_p_path), kind="upf", required=True,
                    note=upf_input_note(pseudos[_el]),
                ))
    if hubbard_in is not None:
        for _hr, _hp in (("DFT+U parameters", getattr(hubbard_in, "input_path", None)),
                         ("DFT+U occupations", getattr(hubbard_in, "occupations_path", None))):
            if _hp:
                _specs.append(InputFileSpec(_hr, str(_hp), kind="generic", required=True))
    report.input_files_card(validate_input_files(
        _specs, strict=True, stage="dipole.input_preflight",
    ))

    report.electronic_structure(
        wfn=wfn, sym=sym, source_name=Path(str(wfn_path)).name,
        sys_dim=(params or {}).get("sys_dim"), bispinor=bool(bispinor),
        extra_rows=[("symmetries", symmetry_inline_text(sym))],
        include_time_reversal=False,
    )
    budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(report.runtime)
    plan = build_dipole_memory_plan(
        nk_full=int(sym.nk_tot), nk_irr=int(sym.nk_red),
        nb_head=int(head_nbands), nspinor=int(getattr(wfn, "nspinor", 1) or 1),
        ngkmax=int(getattr(wfn, "ngkmax", 0) or 0),
        bispinor=bool(bispinor),
        with_finite_q=bool(args.with_finite_q),
        with_parallel_transport=args.parallel_transport_out is not None,
        nb_pt=int(nband_eff),
        mesh_shape=mesh_shape, budget_bytes=budget_b, limit_bytes=limit_b,
        total_bytes=total_b, backend=backend,
    )
    report.memory_plan(plan)


def _parallel_transport_outcome(args, pt_path, capture):
    """The Berry curvature outcome text; the validation block goes to the JSON sidecar."""
    if capture.lines:
        log.debug("Berry curvature validation", extra=record(
            "dipole.parallel_transport.validation", lines=capture.lines))
    dropped = getattr(args, "parallel_transport_dropped", None)
    return parallel_transport_text(
        requested=args.parallel_transport_out is not None or dropped is not None,
        written=pt_path is not None, lines=capture.lines, dropped=dropped,
        velocity_only=bool(args.parallel_transport_velocity_only))


def _emit_q0_velocity_milestones(args, *, operator, sym, nk, head_nbands, vnl_setup, pt_text) -> None:
    """Emit concise Stage 1 milestones for q=0 velocity and Berry curvature."""
    vnl_s = ("omitted (--skip-vnl)" if args.skip_vnl else
             f"{int(vnl_setup.total_R)} projectors "
             f"({'SOC enabled' if bool(vnl_setup.soc) else 'SOC disabled'})")
    emit_milestone(
        f"Formed <mk|{operator}|nk> in G-space",
        details=(("shape", f"{int(sym.nk_red)} IBZ k -> {nk} full-BZ k x 3 x ({head_nbands} x {head_nbands})"),
                 ("V_NL", vnl_s)),
    )
    if pt_text is not None:
        emit_milestone(
            "Computed Berry curvature (for QSGW commutator [A_k, Sigma_k])",
            details=(("status", pt_text),),
        )


def _report_results(report, stages, *, args, out_path, pt_path=None, bands, nk,
                    nb_head=None, operator, hubbard_setup, vnl_setup, finite_q,
                    parallel_transport) -> None:
    """Close the write stage, emit file cards, then RESULTS: what dipole.h5 holds."""
    _dim_b = f"({int(nb_head)} x {int(nb_head)})" if nb_head is not None else f"bands {bands}"
    emit_file_written(
        out_path.name,
        str(out_path),
        size_bytes=out_path.stat().st_size if out_path.exists() else None,
        dims=f"{int(nk)} full-BZ k x 3 x {_dim_b}",
    )
    if pt_path is not None:
        pt_p = Path(pt_path)
        emit_file_written(
            pt_p.name,
            str(pt_p),
            size_bytes=pt_p.stat().st_size if pt_p.exists() else None,
            dims="Berry curvature (for QSGW commutator [A_k, Sigma_k])",
        )
    stages.end()
    vnl_desc = ("omitted (--skip-vnl)" if args.skip_vnl else
                f"{int(vnl_setup.total_R)} projectors "
                f"({'SOC enabled' if bool(vnl_setup.soc) else 'SOC disabled'})")
    vel_desc = (operator + ("" if hubbard_setup is None else " + i[V_U, r]")
                + ("" if (args.skip_vnl or str(args.vnl_mode) == "analytic")
                   else f"; {args.vnl_mode} FD"))
    report.results(dipole_result_rows(
        out_name=out_path.name, bands=bands, nk=nk,
        velocity=vel_desc, vnl=vnl_desc,
        finite_q=finite_q, parallel_transport=parallel_transport))


def _run_capped_pt_velocity(
    args, *, wfn, sym, meta, mesh, pt_sweep_bands, bispinor, vnl_setup,
    hubbard_setup, hubbard_stamp, wfn_path, gtab_file,
    k_spec="ibz", star=None, wedge_labels=None, bispinor_lift: str | None = None,
):
    """Run the small protected-band sweep and publish parallel-transport DFT velocity."""
    n_wedge = int(len(gtab_file.kvecs))
    eff_lift = _resolve_dipole_bispinor_lift(bool(bispinor), bispinor_lift)
    with timing.section("load_psi_sphere") as load_sec:
        psi_pt = wfn.load(
            bands=(0, pt_sweep_bands), k=k_spec,
            sharding=band_sphere_spec(), bispinor=bispinor,
            bispinor_lift=eff_lift)
        load_sec.watch(psi_pt)
    geom_pt = SweepGeometry(
        mesh=mesh, fft_grid=meta.fft_grid,
        ngkmax=int(psi_pt.shape[3]), nb=pt_sweep_bands,
        ns=int(psi_pt.shape[2]), nk=n_wedge,
        cell_volume=float(wfn.cell_volume))
    ops_pt = _q0_dipole_ops(
        geom_pt, wfn=wfn, vnl_setup=vnl_setup,
        hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
        want_kinetic=True)
    with timing.section("dipole_sweep") as _pt_sw:
        H_v_pt, H_p_pt = _run_q0_dipole_sweep(
            psi_pt, ops_spec=ops_pt, geom=geom_pt, sym=sym,
            gtab_file=gtab_file, wfn=wfn, k_spec=k_spec, star=star)
        _pt_sw.watch(H_v_pt)
    pt_path, pt_pos = _publish_dft_velocity(
        args, H_v_pt, psi_pt, wfn=wfn, sym=sym, geom=geom_pt,
        gtab_file=gtab_file, mesh=mesh, nbands=pt_sweep_bands,
        effective_nspinor=int(meta.nspinor), bispinor=bispinor,
        hubbard_provenance=hubbard_stamp, wfn_path=str(wfn_path),
        vnl_included=not args.skip_vnl,
        rcond=float(args.parallel_transport_rcond),
        emit=_sidecar_line("dipole.parallel_transport.collapsed_axis"),
        velocity_kinetic=H_p_pt,
        return_collapsed_position=True,
        k_spec=k_spec, wedge_labels=wedge_labels)
    del H_p_pt, psi_pt
    from common.gpu_utils import device_budget_bytes
    per_rank_v = float(H_v_pt.nbytes) / max(1, int(mesh.size))
    kept_v = H_v_pt if (pt_path is not None and per_rank_v <= 0.15 * float(device_budget_bytes())) else None
    del H_v_pt
    return pt_path, kept_v, pt_pos


def _run_analytic_q0_stage(
    args, *, out_path, wfn, sym, meta, mesh, nb, head_nbands, dipole_nb_rows,
    pt_sweep_bands, pt_head_bands, bispinor, vnl_setup, hubbard_setup,
    hubbard_stamp, wfn_path, band_energies, dipole_attrs, params, pt_capture,
    bispinor_lift: str | None = None,
):
    """Execute the analytic q=0 velocity stage (streamed or monolithic) + optional PT."""
    from common.gpu_utils import device_budget_bytes

    eff_lift = _resolve_dipole_bispinor_lift(bool(bispinor), bispinor_lift)
    nk = int(sym.nk_tot)
    k_spec_wedge, star, wedge_labels = _dipole_wedge_spec(wfn, sym)
    gtab_wedge = padded_gvectors(wfn, k=k_spec_wedge)
    n_wedge = int(len(gtab_wedge.kvecs))
    dip_budget = float(device_budget_bytes())
    pt_capped = (args.parallel_transport_out is not None
                 and pt_sweep_bands < head_nbands)
    can_stream = (not args.with_finite_q
                  and (args.parallel_transport_out is None or pt_capped)
                  and should_stream_dipole_k(
                      n_wedge, nk, head_nbands, int(meta.nspinor),
                      int(wfn.ngkmax), int(mesh.size),
                      dip_budget, want_kinetic=False,
                      nb_rows=dipole_nb_rows))
    pt_path = None
    pt_velocity = None
    pt_collapsed_pos = None
    velocity = None
    if can_stream:
        stream_q0_dipole_to_h5(
            out_path, wfn=wfn, sym=sym, meta=meta, mesh=mesh,
            nb=head_nbands, bispinor=bispinor, bispinor_lift=eff_lift,
            vnl_setup=vnl_setup,
            hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
            gtab_file=gtab_wedge, band_energies=band_energies,
            attrs=dipole_attrs, finite_q=None,
            nb_rows=dipole_nb_rows, budget_bytes=dip_budget)
        already_written = True
    else:
        with timing.section("load_psi_sphere") as load_sec:
            psi_G = wfn.load(bands=(0, nb), k=k_spec_wedge,
                             sharding=band_sphere_spec(), bispinor=bispinor,
                             bispinor_lift=eff_lift)
            load_sec.watch(psi_G)
        geom = SweepGeometry(mesh=mesh, fft_grid=meta.fft_grid,
                             ngkmax=int(psi_G.shape[3]), nb=nb,
                             ns=int(psi_G.shape[2]), nk=n_wedge,
                             cell_volume=float(wfn.cell_volume))
        want_pt_here = (args.parallel_transport_out is not None
                        and not pt_capped)
        ops = _q0_dipole_ops(
            geom, wfn=wfn, vnl_setup=vnl_setup,
            hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
            want_kinetic=want_pt_here)
        with timing.section("dipole_sweep") as sweep:
            H_v_w, *H_p_w = _run_q0_dipole_sweep(
                psi_G, ops_spec=ops, geom=geom, sym=sym,
                gtab_file=gtab_wedge, wfn=wfn,
                k_spec=k_spec_wedge, star=star,
                nb_rows=(None if want_pt_here else dipole_nb_rows),
                donate_psi=(not want_pt_here),
                unfold=False)
            sweep.watch(H_v_w)
        if args.parallel_transport_out is not None and not pt_capped:
            def _unfold_pt(x):
                return (x if star is None else unfold_vector(
                    sym, x, wedge="ibz_star", axial=False, time_odd=True,
                    component_axis=-3))

            H_v_pt = _unfold_pt(H_v_w)
            H_p_pt = H_v_pt if (H_p_w[0] is H_v_w) else _unfold_pt(H_p_w[0])
            del H_p_w
            pt_path, pt_collapsed_pos = _publish_dft_velocity(
                args, H_v_pt, psi_G, wfn=wfn, sym=sym, geom=geom,
                gtab_file=gtab_wedge, mesh=mesh, nbands=nb,
                effective_nspinor=int(meta.nspinor), bispinor=bispinor,
                hubbard_provenance=hubbard_stamp, wfn_path=str(wfn_path),
                vnl_included=not args.skip_vnl,
                rcond=float(args.parallel_transport_rcond),
                emit=_sidecar_line("dipole.parallel_transport.collapsed_axis"),
                velocity_kinetic=H_p_pt,
                return_collapsed_position=True,
                k_spec=k_spec_wedge, wedge_labels=wedge_labels)
            del H_p_pt
            pt_velocity = H_v_pt
            del H_v_pt
        velocity = H_v_w
        del H_v_w, psi_G
        already_written = False
    if pt_capped:
        pt_path, pt_velocity, pt_collapsed_pos = _run_capped_pt_velocity(
            args, wfn=wfn, sym=sym, meta=meta, mesh=mesh,
            pt_sweep_bands=pt_sweep_bands, bispinor=bispinor,
            bispinor_lift=eff_lift,
            vnl_setup=vnl_setup, hubbard_setup=hubbard_setup,
            hubbard_stamp=hubbard_stamp, wfn_path=wfn_path,
            gtab_file=gtab_wedge, k_spec=k_spec_wedge,
            star=star, wedge_labels=wedge_labels)
    if pt_path is not None:
        pt_path = _complete_parallel_transport(
            args, pt_path, wfn=wfn, sym=sym, mesh=mesh,
            nbands=pt_sweep_bands, bispinor=bispinor,
            batched_route="auto",
            eigh_backend="auto",
            rcond=float(args.parallel_transport_rcond),
            velocity_only=bool(args.parallel_transport_velocity_only),
            atol=float(args.parallel_transport_validation_atol),
            rtol=float(args.parallel_transport_validation_rtol),
            report=pt_capture, head_nbands=pt_head_bands,
            preloaded_velocity_kmajor=pt_velocity,
            preloaded_collapsed_position=pt_collapsed_pos)
    del pt_velocity, pt_collapsed_pos
    return velocity, pt_path, already_written


_HALL_PER_K_KERNEL_CACHE: dict[tuple, object] = {}


def _raw_hall_per_k_kernel(mesh, *, nb_logical: int):
    """Cached per-k occupied-state Berry-overlap contraction over a star wedge.

    Matches :func:`gw.qsgw_head._raw_hall_kernel` per k-point while scanning
    ``k`` in-device and issuing one ``ordered_psum`` + one host sync for the
    entire wedge instead of ``2 * n_wedge`` host syncs.
    """
    _load_deps()
    from common.collectives import mesh_key, partition_spec
    from lxkit import ordered_psum

    ax_x, ax_y = tuple(mesh.axis_names[:2])
    key = ("static_gauge_raw_hall_per_k", mesh_key(mesh), int(nb_logical))
    hit = _HALL_PER_K_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    def _local(gamma_local, e_bra, e_ket, f_bra, f_ket, deps_tol):
        nx, ny = gamma_local.shape[-2:]
        ix = jax.lax.axis_index(ax_x) * nx + jnp.arange(nx)
        iy = jax.lax.axis_index(ax_y) * ny + jnp.arange(ny)
        logical = (ix[:, None] < nb_logical) & (iy[None, :] < nb_logical)

        def _body(unsafe_acc, xs):
            g_k, eb, ek, fb, fk = xs
            dE = eb[:, None] - ek[None, :]
            separated = jnp.abs(dE) > deps_tol
            inv_dE2 = jnp.where(
                logical & separated,
                1.0 / jnp.square(jnp.where(separated, dE, 1.0)),
                0.0,
            )
            weight = fb[:, None] * inv_dE2
            gx, gy, gz = g_k[0], g_k[1], g_k[2]
            cross = jnp.stack((
                gy * jnp.conj(gz) - gz * jnp.conj(gy),
                gz * jnp.conj(gx) - gx * jnp.conj(gz),
                gx * jnp.conj(gy) - gy * jnp.conj(gx),
            ))
            cB_k = jnp.einsum("aij,ij->a", cross, weight, optimize=True)
            unsafe_k = jnp.any(
                logical
                & (~separated)
                & (jnp.abs(fb[:, None] - fk[None, :]) > 1.0e-12)
            )
            return unsafe_acc | unsafe_k, cB_k

        unsafe_any, cB_raw_k = jax.lax.scan(
            _body, jnp.bool_(False), (gamma_local, e_bra, e_ket, f_bra, f_ket),
        )
        return (
            ordered_psum(cB_raw_k, (ax_x, ax_y)),
            jax.lax.psum(unsafe_any.astype(jnp.int32), (ax_x, ax_y)),  # exact-reduce: int32 counts
        )

    sm = jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            partition_spec(None, None, ax_x, ax_y),
            partition_spec(None, ax_x),
            partition_spec(None, ax_y),
            partition_spec(None, ax_x),
            partition_spec(None, ax_y),
            partition_spec(),
        ),
        out_specs=(partition_spec(None, None), partition_spec()),
        check_vma=False,
    )
    kernel = jax.jit(sm)
    _HALL_PER_K_KERNEL_CACHE[key] = kernel
    return kernel


def _pad_gamma_per_k_kernel(pad_r: int, pad_c: int, out_sharding):
    """Cached padding helper for unaligned ``gamma_raw`` inputs."""
    _load_deps()
    from common.collectives import mesh_key

    key = (
        "pad_gamma_per_k",
        int(pad_r),
        int(pad_c),
        mesh_key(out_sharding.mesh),
        tuple(out_sharding.spec),
    )
    hit = _HALL_PER_K_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    @functools.partial(jax.jit, out_shardings=out_sharding)
    def _pad(g):
        return jnp.pad(g, ((0, 0), (0, 0), (0, int(pad_r)), (0, int(pad_c))))

    _HALL_PER_K_KERNEL_CACHE[key] = _pad
    return _pad


def _raw_hall_pseudovector_per_k_sharded(
    gamma_raw,
    energies_kn_ry,
    occupations_kn,
    *,
    mesh,
    nb_logical: int,
    cell_volume: float,
    nspin: int,
    nspinor_wfn: int,
    degeneracy_tolerance_ry: float = 1.0e-10,
):
    """Batched per-k raw Hall pseudovector over ``(n_wedge, 3, nb, nb)`` in one host sync."""
    _load_deps()
    from common.bispinor_init import HALFALPHA
    from common.collectives import device_put_process_local, named_sharding, partition_spec
    from runtime.padding import padded_axis

    if gamma_raw.ndim != 4 or int(gamma_raw.shape[1]) != 3:
        raise ValueError(
            "gamma_raw must be (nk,3,nb,nb) from "
            f"sweep_uniform_current_matrix_elements; got {gamma_raw.shape}"
        )
    if int(gamma_raw.shape[2]) != int(gamma_raw.shape[3]):
        raise ValueError("gamma_raw band matrices must be square")
    nk = int(gamma_raw.shape[0])
    nb_stored = int(gamma_raw.shape[2])
    nb_log = int(nb_logical)
    if not (0 < nb_log <= nb_stored):
        raise ValueError(
            f"need 0 < nb_logical <= stored nb={nb_stored}; got {nb_log}"
        )
    if not np.isfinite(float(cell_volume)) or float(cell_volume) <= 0.0:
        raise ValueError("cell_volume must be positive")
    if int(nspin) <= 0 or int(nspinor_wfn) <= 0:
        raise ValueError("nspin and nspinor_wfn must be positive")
    if float(degeneracy_tolerance_ry) <= 0.0:
        raise ValueError("degeneracy_tolerance_ry must be positive")
    if nk == 0:
        return np.empty((0, 3), dtype=np.float64)

    e_h = np.asarray(energies_kn_ry, dtype=np.float64)
    f_h = np.asarray(occupations_kn, dtype=np.float64)
    if e_h.shape != f_h.shape or tuple(e_h.shape) not in ((nk, nb_log), (nk, nb_stored)):
        raise ValueError(
            f"energy/occupation shapes {e_h.shape}/{f_h.shape} do not match "
            f"gamma_raw {gamma_raw.shape} (nb_logical={nb_log})"
        )

    ax_x, ax_y = tuple(mesh.axis_names[:2])
    width = padded_axis(
        nb_stored, mesh, name="QSGW head band carrier",
        specs=((partition_spec(None, None, ax_x, None), 2), (partition_spec(None, None, None, ax_y), 3)),
    ).carrier
    g_sh = named_sharding(mesh, None, None, ax_x, ax_y)
    pad_b = int(width) - nb_stored
    if isinstance(gamma_raw, np.ndarray):
        g_arr = np.asarray(gamma_raw, dtype=np.complex128)
        if pad_b > 0:
            g_arr = np.pad(g_arr, ((0, 0), (0, 0), (0, pad_b), (0, pad_b)))
        gamma_dev = device_put_process_local(np.ascontiguousarray(g_arr), g_sh)
    else:
        gamma_dev = gamma_raw.astype(jnp.complex128) if gamma_raw.dtype != jnp.complex128 else gamma_raw
        if pad_b > 0:
            if getattr(getattr(gamma_dev, "sharding", None), "mesh", None) == mesh:
                gamma_dev = _pad_gamma_per_k_kernel(pad_b, pad_b, g_sh)(gamma_dev)
            else:
                gamma_dev = device_put_process_local(
                    jnp.pad(gamma_dev, ((0, 0), (0, 0), (0, pad_b), (0, pad_b))),
                    g_sh,
                )
        elif getattr(gamma_dev, "sharding", None) != g_sh:
            gamma_dev = device_put_process_local(gamma_dev, g_sh)

    pad_e = int(width) - int(e_h.shape[1])
    if pad_e > 0:
        e_pad = np.pad(e_h, ((0, 0), (0, pad_e)))
        f_pad = np.pad(f_h, ((0, 0), (0, pad_e)))
    else:
        e_pad = np.ascontiguousarray(e_h)
        f_pad = np.ascontiguousarray(f_h)
    sh_x = named_sharding(mesh, None, ax_x)
    sh_y = named_sharding(mesh, None, ax_y)
    e_bra = device_put_process_local(e_pad, sh_x)
    e_ket = device_put_process_local(e_pad, sh_y)
    f_bra = device_put_process_local(f_pad, sh_x)
    f_ket = device_put_process_local(f_pad, sh_y)

    cB_raw_k, unsafe = _raw_hall_per_k_kernel(mesh, nb_logical=nb_log)(
        gamma_dev,
        e_bra,
        e_ket,
        f_bra,
        f_ket,
        jnp.asarray(float(degeneracy_tolerance_ry), dtype=jnp.float64),
    )
    cB_raw_k_h, unsafe_h = jax.device_get((cB_raw_k, unsafe))
    if int(np.asarray(unsafe_h)):
        raise ValueError(
            "GATE static_gauge_raw_hall_degenerate: differently occupied "
            "states are degenerate within degeneracy_tolerance_ry; the "
            "insulating occupied-state Berry SOS formula is undefined"
        )
    capacity = 2.0 / (float(nspin) * float(nspinor_wfn))
    prefactor = -capacity / (float(cell_volume) * float(HALFALPHA))
    return np.asarray(prefactor * np.imag(np.asarray(cB_raw_k_h)), dtype=np.float64)


def _reduce_star_wedge_hall(
    uniform_gauge, *, wfn, sym, nb, mesh, vnl_setup, geom_wedge, current_lift,
    star, wedge_labels,
):
    """Reduce star-wedge ``Gamma_raw`` to the canonical sealed Hall transaction."""
    from common.mtxel_sweep import _uniform_gauge_sweep_fingerprint
    from gw.qsgw_head import (
        _static_gauge_hall_transaction_from_artifact,
        static_gauge_hall_transaction,
    )

    if star is None:
        return static_gauge_hall_transaction(
            uniform_gauge, wfn=wfn, sym=sym, band_start=0,
            band_stop=nb, mesh=mesh)
    if int(wfn.nspin) != 1:
        raise ValueError(
            "static gauge Hall transaction currently requires nspin=1: "
            "Gamma_raw has no explicit spin-channel axis")
    if nb <= 0 or nb > int(wfn.nbands):
        raise ValueError(
            f"static gauge Hall band interval must satisfy 0 < stop <= WFN.nbands; got [0,{nb})")
    energies_file = np.asarray(wfn.energies[0, :, :nb], dtype=np.float64)
    occupations_file = np.asarray(wfn.occs[0, :, :nb], dtype=np.float64)
    if np.any((occupations_file != 0.0) & (occupations_file != 1.0)):
        raise ValueError(
            "static gauge Hall artifact production is insulating-only and "
            "requires exact 0/1 occupations")
    if np.any(np.asarray(wfn.occs[0, :, nb:], dtype=np.float64) != 0.0):
        raise ValueError(
            "static gauge Hall band interval omits occupied WFN states; "
            "increase band_stop")
    nk_tot = int(sym.nk_tot)
    geom_full = SweepGeometry(
        mesh=mesh, fft_grid=geom_wedge.fft_grid,
        ngkmax=int(geom_wedge.ngkmax), nb=nb, ns=int(geom_wedge.ns),
        nk=nk_tot, cell_volume=float(wfn.cell_volume))
    fingerprint_full = _uniform_gauge_sweep_fingerprint(
        wfn=wfn, vnl_setup=vnl_setup, band_start=0, band_stop=nb,
        geom=geom_full, kinetic_balance_lift=current_lift)
    energies_w = energies_file[wedge_labels]
    occupations_w = occupations_file[wedge_labels]
    gamma_w = uniform_gauge.gamma_raw
    hall_ibz = _raw_hall_pseudovector_per_k_sharded(
        gamma_w, energies_w, occupations_w,
        mesh=mesh, nb_logical=nb,
        cell_volume=float(wfn.cell_volume),
        nspin=int(wfn.nspin), nspinor_wfn=int(wfn.nspinor),
    )
    hall_by_k = unfold_vector(
        sym, hall_ibz, wedge="ibz_star",
        axial=True, time_odd=True, component_axis=-1)
    hall_vec = np.mean(hall_by_k, axis=0)
    return _static_gauge_hall_transaction_from_artifact(
        sigma_H=hall_vec,
        hamiltonian_config_operator_fingerprint=fingerprint_full,
        wfn_fingerprint=wfn_fingerprint(wfn),
        band_start=0, band_stop=nb, nk_tot=nk_tot,
        operator_stamps=(), mesh=mesh)


def _run_static_gauge_hall_only(
    args, *, report, run, wfn, wfn_path, input_path, sym, meta, nb,
    vnl_setup, bispinor_gw_mode,
) -> int:
    """Execute --static-gauge-hall-only on the star wedge, emit RESULTS + file card, and close run."""
    lift = resolve_four_current_representation(True, bispinor_gw_mode).current_lift
    k_spec_w, star_w, w_labels, gtab_w = _wedge_sweep_inputs(wfn, sym)
    psi_G = wfn.load(
        bands=(0, nb), k=k_spec_w, sharding=band_sphere_spec(),
        bispinor=True, bispinor_lift=lift)
    geom = SweepGeometry(
        mesh=RUNTIME.mesh, fft_grid=meta.fft_grid,
        ngkmax=int(psi_G.shape[3]), nb=nb, ns=int(psi_G.shape[2]),
        nk=int(len(gtab_w.kvecs)), cell_volume=float(wfn.cell_volume))
    with timing.section("static_gauge_uniform_sweep"):
        uniform_gauge = sweep_uniform_current_matrix_elements(
            psi_G, wfn=wfn, band_start=0, band_stop=nb, geom=geom,
            bvec=wfn.bvec, blat=wfn.blat, vnl_setup=vnl_setup,
            gvecs=gtab_w.gvecs, gmask=gtab_w.mask,
            box_index=wfn.box_index(k=k_spec_w),
            kvecs=np.asarray(gtab_w.kvecs),
            kinetic_balance_lift=lift)
    with timing.section("static_gauge_hall_reduce"):
        hall = _reduce_star_wedge_hall(
            uniform_gauge, wfn=wfn, sym=sym, nb=nb, mesh=RUNTIME.mesh,
            vnl_setup=vnl_setup, geom_wedge=geom,
            current_lift=lift, star=star_w, wedge_labels=w_labels)
        sigma_H = np.asarray(jax.block_until_ready(hall.sigma_H))
    if args.static_gauge_hall_out is not None:
        from file_io.static_gauge_head import (
            hall_operator_stamps, write_static_gauge_hall_artifact)
        with timing.section("static_gauge_hall_write") as _sec_h:
            write_static_gauge_hall_artifact(
                args.static_gauge_hall_out, hall, mesh_xy=RUNTIME.mesh,
                operator_stamps=hall_operator_stamps(
                    skip_vnl=False, vnl_mode="analytic",
                    kinetic_balance_lift=lift))
        hp = Path(args.static_gauge_hall_out).resolve()
        emit_file_written(
            hp.name, str(hp),
            size_bytes=hp.stat().st_size if hp.exists() else None,
            elapsed_s=getattr(_sec_h, "elapsed", None),
            dims=f"bands {band_range(hall.band_start, hall.band_stop)}, {int(hall.nk_tot)} k",
        )
    report.results((
        ("sigma_H", f"({sigma_H[0]:+.6e}, {sigma_H[1]:+.6e}, {sigma_H[2]:+.6e}) bohr^-1"),
        ("bands", f"{band_range(hall.band_start, hall.band_stop)} ({int(hall.nk_tot)} full-BZ k)"),
        ("artifact", str(args.static_gauge_hall_out or "none (printed only)")),
    ))
    log.debug(
        "STATIC_GAUGE_HALL_TRANSACTION "
        f"producer_id={hall.producer_id} "
        f"operator_fingerprint={hall.hamiltonian_config_operator_fingerprint} "
        f"bands=[{hall.band_start},{hall.band_stop}) nk_tot={hall.nk_tot} "
        f"sigma_H_raw_bohr^-1=[{sigma_H[0]:.17e},{sigma_H[1]:.17e},{sigma_H[2]:.17e}]",
        extra=record(
            "dipole.static_gauge_hall",
            producer_id=hall.producer_id,
            operator_fingerprint=hall.hamiltonian_config_operator_fingerprint,
            band_start=hall.band_start, band_stop=hall.band_stop,
            nk_tot=hall.nk_tot,
            sigma_H_raw_bohr_inv=[float(v) for v in sigma_H[:3]]))
    files = []
    if args.static_gauge_hall_out is not None:
        files.append(("static-gauge Hall", "written", args.static_gauge_hall_out))
    files.extend([
        ("wavefunctions", "read", str(wfn_path)),
        ("input deck", "read", str(input_path)),
    ])
    run.complete(stages=(
        ("uniform-current sweep", "static_gauge_uniform_sweep"),
        ("Hall reduction", "static_gauge_hall_reduce"),
        ("artifact write", "static_gauge_hall_write"),
    ), files=files)
    return 0


def main(argv=None):
	parser, args = parse_args(argv)
	input_path = Path(args.input).resolve()
	report_path = (Path(args.report_file).resolve() if args.report_file else
				   Path(args.out).resolve().with_name("dipole.out"))
	with _open_session(report_path) as run, \
				StageSequence(2 + bool(args.with_finite_q)) as stages, \
				contextlib.ExitStack() as _wfn_stack:
		report = run.report
		debug = run.debug
		report.begin(input_file=str(input_path))
		report.devices(mesh_role="band-matrix axes X x Y")
		params = read_cohsex_input(str(input_path))
		from gw.gw_config import _DECK_NAMED_KEYS, require_deck_keys
		require_deck_keys(params[_DECK_NAMED_KEYS], "band_request", "number_bands")

		# The one velocity operator, v = i[H, r] = p + i[V_NL, r] (p alone
		# under --skip-vnl), on both producer routes below.
		_arm = "p + i[V_NL, r] = i[H, r]"
		if not args.skip_vnl:
			log.debug(f"  velocity assembly: {_arm}")
		# Resolve WFN relative to input file directory as preferred
		wfn_path = Path(params.get("wfn_file", "WFN.h5"))
		if not wfn_path.is_absolute():
			wfn_path = (input_path.parent / wfn_path).resolve()

		# Open WFN and symmetry.  The mesh comes from the module-top
		# ``initialize_communicator_stack()``; pass it at construction so
		# ``backend=auto`` selects collective phdf5 immediately rather than first
		# opening an unused eager backend and switching it afterwards.
		with timing.section("load_wfn"):
			wfn = WfnLoader(str(wfn_path), mesh=RUNTIME.mesh)
			_wfn_stack.callback(wfn.close)
			sym = wfn.symmetry()

		# The same request resolver as GW and kin-ion, including the protected
		# form and its gates. Resolve before extent, finite-q blocks and stamps.
		bands = LorraxConfig.from_input_file(
			str(input_path), print_fn=lambda *_a, **_k: None,
			resolve_hardware=False).with_band_request(wfn)
		nval, ncond = int(bands.nval), int(bands.ncond)
		# Choose target band count: at least nelec+ncond, clipped to file bands; honor user nband if larger
		nband_param = params.get("nband", None)
		if nband_param is None:
			nband = max(int(wfn.nbands), int(wfn.nelec) + int(ncond))
		else:
			try:
				nband = int(nband_param)
			except (TypeError, ValueError) as exc:
				raise ValueError(
					f"GATE dipole_nband_invalid: invalid nband={nband_param!r}; "
					"expected an integer band count."
				) from exc
		four_current_bispinor = bool(params.get("bispinor", False))
		bispinor_gw_mode = coerce_bispinor_gw_mode(
			params.get("bispinor_gw", "bare_transverse"))
		if (bispinor_gw_mode is BispinorGWMode.FULL_STATIC_COHSEX
				and not four_current_bispinor):
			raise ValueError(
				f"GATE dipole_bispinor_gw_requires_bispinor: "
				f"bispinor_gw={bispinor_gw_mode.value} requires "
				"bispinor=true; the selector does not enable spatial-current "
				"channels implicitly")
		if args.static_gauge_hall_only and not four_current_bispinor:
			raise ValueError(
				"GATE dipole_static_gauge_hall_requires_bispinor: "
				"--static-gauge-hall-only requires bispinor=true so the canonical "
				"kinetic-balance four-current is present")
		# This producer owns the scalar charge/head vertex.  It is a charge
		# vertex, so a bispinor deck gets the two-spinor dipole
		# (scalar_head_bispinor = False; docs/theory/bispinor-gw.md#carrier),
		# resolved in ONE place so this stage cannot disagree with the ISDF
		# fits or Sigma.  Only --static-gauge-hall-only (a current product)
		# loads the current carrier.
		bispinor = resolve_four_current_representation(
			four_current_bispinor, bispinor_gw_mode).scalar_head_bispinor

		# Every communicator the sweep and the closing gather will use was
		# warmed by the module-top ``initialize_communicator_stack()``
		# (mandatory under impl=mpi, from the main thread).  ``RUNTIME.mesh``
		# is the run's own ('x','y') mesh and IS used below: the k-scan holds
		# ψ and ⟨mk|v|nk⟩ as globally-sharded arrays over it.

		# Ensure we load enough conduction bands for debug/output comparisons.
		# ψ is NOT loaded here — see the k sweep below.
		nband_eff, head_nbands = _parallel_transport_outer_bands(
			args, wfn, _resolve_dipole_nb_written(wfn, ncond=ncond, nband=nband),
			parser,
			protected_nbands=min(int(wfn.nbands), max(int(wfn.nelec) + int(ncond), 1)),
			cap_to_protected=_should_cap_default_pt(
				args, params=params, wfn=wfn, sym=sym,
				head_nbands=_resolve_dipole_nb_written(wfn, ncond=ncond, nband=nband),
				bispinor=bispinor, mesh=RUNTIME.mesh))
		pt_sweep_bands = int(getattr(args, "parallel_transport_sweep_bands", nband_eff))
		pt_head_bands = int(getattr(args, "parallel_transport_head_bands", head_nbands))
		dipole_nb_rows = (int(head_nbands) if int(args.dipole_band_rows) == 0
		                  else int(args.dipole_band_rows))
		if not 1 <= dipole_nb_rows <= int(head_nbands):
			raise ValueError(
				f"GATE dipole_band_rows_range: --dipole-band-rows={dipole_nb_rows} "
				f"must lie in [1, {int(head_nbands)}] (the deck's written bands)")

		log.debug("\nCreating system metadata...")
		meta = Meta.from_system(wfn, sym, nval, ncond, nband, 0, bispinor)

		log.debug("\nScanning for pseudopotential files...")
		searched = [str(args.pseudo_dir or params.get("_pseudo_dir"))] if (args.pseudo_dir or params.get("_pseudo_dir")) else [str(input_path.parent)]
		pseudos, _ = load_pseudopotentials_agreed(
			searched[0], mesh=RUNTIME.mesh, allow_fallback=False,
			stage="dipole.load_pseudopotentials")
		if not pseudos and not args.pseudo_dir:
			# Also try the QE subdirectory (common sandbox layout)
			for fallback in [str(input_path.parent / '..' / 'qe' / 'scf'),
							 str(input_path.parent / '..' / 'qe' / 'nscf')]:
				searched.append(fallback)
				pseudos, _ = load_pseudopotentials_agreed(
					fallback, mesh=RUNTIME.mesh, allow_fallback=False,
					stage="dipole.load_pseudopotentials")
				if pseudos:
					log.debug(f"Found pseudopotentials in {fallback}")
					break


		# ── PRE-FLIGHT.  THE ONE CHECK THIS DRIVER NEVER RAN. ────────────────
		# ``psp.operator_checks`` was written for exactly three callers and its
		# own module docstring names them: "before computing kin+ion, DIPOLE
		# matrix elements, or any other quantity that depends on
		# pseudopotentials".  ``gw.kin_ion_io`` and ``psp.get_DFT_mtxels`` call
		# it; this driver never did, and that omission is the whole defect
		# behind the 2026-08-09 ``kdata.dZ is None`` blocker.
		#
		# WITHOUT PSEUDOS THIS DRIVER DOES NOT REFUSE — IT PRODUCES THREE
		# DIFFERENT WRONG THINGS, one per arm, and only one of them is loud:
		#
		#   --vnl-mode analytic (DEFAULT)  ``build_vnl_setup`` returns a setup
		#       with ``channels == []``, so ``_build_vnl_kdata_core`` has no
		#       ``dZ`` block to concatenate and hands back ``dZ=None``.  Thirty
		#       seconds later ``apply_vnl_velocity_to_ket`` conjugates it:
		#       ``TypeError: conjugate requires ndarray or scalar arguments,
		#       got <class 'NoneType'>`` — a stack six frames inside a jitted
		#       einsum that names neither the deck nor the missing file.
		#   --vnl-mode numeric   finite-differences a projector set that is
		#       EMPTY, so V_NL ≡ 0.  rc=0, an h5 written, and
		#       ``prov_skip_vnl=False`` stamped on a file that has no V_NL in
		#       it.  MEASURED on si_cohsex_debug: that artifact agrees with the
		#       ``--skip-vnl`` run to 5.8e-15 — i.e. it IS the --skip-vnl run,
		#       wearing the other arm's provenance.
		#   --skip-vnl           correct, and the only arm entitled to run
		#       without pseudopotentials at all.
		#
		# So the refusal is gated on ``--skip-vnl``, not on the mode: the p̂-only
		# arm genuinely needs no projectors, and every other arm needs them or
		# it is lying in its provenance block.
		if not args.skip_vnl:
			# Imported here, not at module scope, for the same reason
			# ``get_DFT_mtxels`` does it: ``operator_checks`` runs
			# ``_services.ensure_on_path()`` at import time and this module's
			# own ``ffi`` bootstrap is further down the import block.
			from psp.operator_checks import validate_operator_inputs
			try:
				sys_dim = int(params.get("sys_dim", 3))
			except (TypeError, ValueError):
				sys_dim = 3
			try:
				validate_operator_inputs(pseudos=pseudos, wfn=wfn,
				                          sys_dim=sys_dim,
				                          caller="get_dipole_mtxels")
			except RuntimeError as exc:
				raise SystemExit(
					f"{exc}\n"
					f"  searched: {', '.join(searched)}\n"
					"  The dipole is p + i[r, V_NL]; without projectors the "
					"nonlocal half is silently zero (--vnl-mode numeric) or "
					"crashes inside the sweep with 'conjugate ... got NoneType' "
					"(--vnl-mode analytic).\n"
					"  Fix: stage the deck's *.upf next to the input file, pass "
					"--pseudo-dir DIR, or ask for p̂ only with --skip-vnl."
				) from exc

		# Build unified VNL setup once; radial tables and custom JAX JVPs stay centralized here.
		with timing.section("vnl_setup"):
			vnl_setup = vnl_ops.build_vnl_setup(
				wfn,
				sym,
				meta,
				pseudos,
				nspinor=int(wfn.nspinor),
				compute_contact=bool(args.static_gauge_hall_only),
			)
		# ── DFT+U: i[r, V_U] joins the velocity, or the run refuses ─────────
		# ``resolve_hubbard_input`` is the one owner of the rule: the QE schema
		# that authenticates this WFN declares DFT+U and the deck names no
		# Hubbard input -> refuse; the reverse -> refuse; neither -> ``None``,
		# i.e. the plain-DFT operator, executed literally as before.  --skip-vnl
		# is the announced p-only arm and omits every nonlocal commutator.
		from psp import hubbard_ops
		if args.skip_vnl:
			hubbard_in, hubbard_setup = None, None
			hubbard_stamp = "skip_vnl"
		else:
			hubbard_in = hubbard_ops.resolve_hubbard_input(
				params.get("hubbard_input", ""), params.get("hubbard_occupations", ""),
				wfn=wfn, base_dir=str(input_path.parent), caller="psp.get_dipole_mtxels")
			hubbard_setup = (None if hubbard_in is None else
			                 hubbard_ops.build_hubbard_from_input(
			                     wfn, hubbard_in, pseudos, nspinor=int(wfn.nspinor)))
			hubbard_stamp = (hubbard_ops.NO_HUBBARD if hubbard_in is None
			                 else hubbard_in.provenance)
		if hubbard_setup is not None:
			for _flag, _bad in (("--vnl-mode numeric", args.vnl_mode == "numeric"),
			                    ("--static-gauge-hall-only", args.static_gauge_hall_only)):
				if _bad:
					raise ValueError(
						f"GATE dftu_velocity_route: {_flag} has no i[r, V_U] term; "
						"a DFT+U deck runs the analytic q=0 / finite-q velocity only")
		_operator = "p (V_NL omitted)" if args.skip_vnl else "p + i[V_NL, r]"
		_report_run_facts(
			report, args=args, params=params, wfn=wfn, wfn_path=wfn_path,
			sym=sym, meta=meta, pseudos=pseudos, vnl_setup=vnl_setup,
			hubbard_setup=hubbard_setup, hubbard_in=hubbard_in,
			hubbard_stamp=hubbard_stamp, bispinor=bispinor, nval=nval,
			ncond=ncond, nband=nband, nband_eff=nband_eff,
			head_nbands=head_nbands, input_file=str(input_path))

		nk = int(sym.nk_tot)
		nb = int(nband_eff)
		if args.static_gauge_hall_only:
			return _run_static_gauge_hall_only(
				args, report=report, run=run, wfn=wfn, wfn_path=wfn_path,
				input_path=input_path, sym=sym, meta=meta, nb=nb,
				vnl_setup=vnl_setup, bispinor_gw_mode=bispinor_gw_mode)

		# Store band_energies and dipole_cart on the IBZ star wedge alongside
		# self-contained polar time-odd unfolding tables (k_storage = "ibz").
		dip_star = dipole_star_tables(sym)
		band_energies = band_energies_on_ibz(wfn, sym, head_nbands)

		def _dipole_block(i, *, gtab_w, star_w, w_labels):
			"""⟨mk|v|nk⟩ for ONE star-wedge k (``--vnl-mode=numeric`` direct G-sphere)."""
			Gk_crys, g_mask = gtab_w.at(i)
			psi_G = (wfn.load_process_local(
				bands=(0, nb),
				k=(IBZRows((int(w_labels[i]),)) if star_w is not None else [int(i)]),
				bispinor=bool(bispinor),
				bispinor_lift=("raw" if bispinor else None))[0]
				* jnp.asarray(g_mask, dtype=jnp.complex128)[None, None, :])
			p_cart = momentum_matrix_k(
				psi_G, jnp.asarray(Gk_crys, dtype=jnp.int32),
				jnp.asarray(gtab_w.kvecs[i], dtype=jnp.float64),
				jnp.asarray(wfn.bvec, dtype=jnp.float64) * float(wfn.blat))
			if args.skip_vnl:
				vNL_cart = np.zeros((3, nb, nb), dtype=np.complex128)
			else:
				vNL_cart = vnl_ops.vnl_velocity_finite_difference(
					lambda k: _vnl_matrix_from_psi_G(psi_G, Gk_crys, k, vnl_setup),
					jnp.asarray(gtab_w.kvecs[i], dtype=jnp.float64),
					np.asarray(Gk_crys, dtype=float)[np.asarray(g_mask) > 0.0],
					np.asarray(wfn.bvec, dtype=float) * float(wfn.blat),
					h=args.vnl_h, h_rel=args.vnl_h_rel,
					scheme=args.vnl_num_scheme)
			return p_cart + vNL_cart

		# ⟨mk|v|nk⟩: ONE star-wedge scan with THIS k's bands sharded over every process
		# (``common.mtxel_sweep``), then polar time-odd unfold via ``symmetry_maps``.
		stages.begin(1, "q = 0 velocity matrix", name="dipole.velocity", emit_result=False)
		pt_path = None
		pt_capture = CapturedBlock()
		out_path = Path(args.out).resolve()
		note = ('dipole_cart[3,x,y] = p_i (V_NL skipped, --skip-vnl); '
		        if args.skip_vnl
		        else f'dipole_cart[3,x,y] = {_arm}'
		             + ('' if hubbard_setup is None else ' + i[V_U, r] (prov_hubbard)')
		             + '; ')
		note += 'band_energies[k,b] = E_b(k); deltaE = E_b - E_b\' derived on read'
		dipole_attrs = {
			"nbands": int(wfn.nbands), "nk": int(sym.nk_tot),
			"skip_vnl": bool(args.skip_vnl), "note": note,
			DIPOLE_BASIS_ATTR: wfn_psi_basis(wfn_path),
			**dipole_provenance(
				wfn=wfn, wfn_path=str(wfn_path), nval=nval,
				ncond=ncond, nband=nband, nb_written=head_nbands,
				bispinor=bispinor, skip_vnl=bool(args.skip_vnl),
				vnl_mode=str(args.vnl_mode),
				nspinor=int(wfn.nspinor), soc=bool(vnl_setup.soc),
				hubbard=hubbard_stamp),
		}
		already_written, velocity = False, None
		if args.vnl_mode == "numeric":
			with timing.section("dipole_sweep"):
				_, star_num, w_labels_num, gtab_num = _wedge_sweep_inputs(wfn, sym)
				velocity = gather_k_blocks(
					int(len(gtab_num.kvecs)),
					lambda i: _dipole_block(
						i, gtab_w=gtab_num, star_w=star_num, w_labels=w_labels_num),
					item_shape=(3, nb, nb), label="dipole", owner_only=False)
		else:
			velocity, pt_path, already_written = _run_analytic_q0_stage(
				args, out_path=out_path, wfn=wfn, sym=sym, meta=meta,
				mesh=RUNTIME.mesh, nb=nb, head_nbands=head_nbands,
				dipole_nb_rows=dipole_nb_rows, pt_sweep_bands=pt_sweep_bands,
				pt_head_bands=pt_head_bands, bispinor=bispinor,
				vnl_setup=vnl_setup, hubbard_setup=hubbard_setup,
				hubbard_stamp=hubbard_stamp, wfn_path=wfn_path,
				band_energies=band_energies, dipole_attrs=dipole_attrs,
				params=params, pt_capture=pt_capture)
		pt_text = _parallel_transport_outcome(args, pt_path, pt_capture)
		_emit_q0_velocity_milestones(
			args, operator=_operator, sym=sym, nk=nk, head_nbands=head_nbands,
			vnl_setup=vnl_setup, pt_text=pt_text)

		# Optional: finite-q matrix elements for the SOS chi head/wing/S/w pipeline.
		finite_q = finite_q_text = None
		if args.with_finite_q:
			stages.begin(2, "Finite-q matrix elements", name="dipole.finite_q")
			# The stored (reduced-BZ) q: sym.kq_map has one column per stored k.
			iq_list = finite_q_iq_list(args.iq_list, int(sym.nk_red))
			with timing.section("finite_q"):
				(rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq,
				 kminq_idx_kq, n_occ_eff, v_lo, c_hi) = compute_finite_q_mtxels(
					wfn, sym, meta, vnl_setup, None,
					nb=nb,
					bispinor=bispinor,
					iq_list=iq_list,
					nv_block=int(nval),
					nc_block=int(ncond),
					hubbard=hubbard_setup,
					progress_fn=report.progress,
					diagnostic_fn=debug_print if debug else None,
					mesh=RUNTIME.mesh,
				)
			finite_q = finite_q_payload(
				rho_cvkq=rho_cvkq, v_cvkq=v_cvkq, kminq_idx=kminq_idx_kq,
				iq_list=iq_list, n_occ=n_occ_eff, v_lo=v_lo, c_hi=c_hi,
				alpha_cvkq=alpha_cvkq, ward_residual_cvkq=ward_residual_cvkq)
			del rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq, kminq_idx_kq
			finite_q_text = (f"{len(iq_list)} q points (of {int(sym.nk_red)} stored), "
			                 f"valence {band_range(v_lo, n_occ_eff)}, "
			                 f"conduction {band_range(n_occ_eff, c_hi)}")
			stages.result(("rho, v and alpha on " if bispinor else "velocity & dipole matrix elements on ")
			              + finite_q_text)

		stages.begin(stages.total, "Artifact write", name="dipole.write", emit_result=False)

		if not already_written:
			with timing.section("write_h5"):
				write_dipole(
					out_path, velocity, band_energies, mesh=RUNTIME.mesh,
					attrs=dipole_attrs, finite_q=finite_q,
					nb_rows=dipole_nb_rows, star=dip_star)
		del velocity, finite_q
		_report_results(report, stages, args=args, out_path=out_path,
		                pt_path=pt_path, bands=band_range(0, head_nbands), nk=nk,
		                nb_head=head_nbands, operator=_operator, hubbard_setup=hubbard_setup,
		                vnl_setup=vnl_setup, finite_q=finite_q_text,
		                parallel_transport=pt_text)
		file_rows = [("dipole matrices", "written", str(out_path))]
		if pt_path is not None:
			file_rows.append(("Berry curvature [A_k, Sigma_k]", "written", str(pt_path)))
		file_rows.extend([
			("wavefunctions", "read", str(wfn_path)),
			*pseudopotential_file_rows(pseudos, fallback=searched[-1] if searched else ""),
		])
		file_rows.append(("input deck", "read", str(input_path)))
		run.complete(files=file_rows)
		return 0


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_parser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


if __name__ == '__main__':
    cli_main()
