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

import argparse
import functools
import re
from pathlib import Path

# THE startup call (runtime module docstring), before any device is
# touched.  Two of its steps used to be called here by name and the rest
# were skipped.  Without ``jax.distributed`` every rank of a multi-process
# launch is its own single-process job: ``jax.process_count()`` reads 1
# everywhere, so ``collectives.local_share`` hands EVERY rank the whole
# k list and the closing ``gather_indexed_blocks`` never runs — P ranks
# each do the whole sweep and write the same file.  Without the mesh
# clique warm-up that gather dies at P>1 under impl=mpi when its
# communicator is first created from an XLA pool thread (job 7884867
# class).  The startup call does both, in the right order, above jax.
from runtime import debug_print, initialize_communicator_stack
RUNTIME = initialize_communicator_stack(print_fn=debug_print)

import numpy as np
import jax
import jax.numpy as jnp

from wfn_loader import IBZRows, WfnLoader                            # noqa: E402
from symmetry_maps import (apply_band_matrix_symmetry, star_broadcast,  # noqa: E402
                           star_tables_of, unfold_file_wedge_polar_matrix)
from common import timing
from common.collectives import gather_k_blocks
from common.preprocessing_output import (
    CapturedBlock, PreprocessingProductionReport, StageSequence,
    dipole_result_rows, parallel_transport_text, soc_setting, soc_text,
    spin_text, stage_row,
)
from common.progress import LoopProgress
from common.report_blocks import Setting
from common.scientific_output import band_range, pseudopotential_file_rows
from common.mtxel_sweep import (SweepGeometry,
                                dipole_operator,
                                sweep_matrix_elements,
                                sweep_uniform_current_matrix_elements,
                                vnl_velocity_operator)
from common.parallel_transport import (
	WFN_FINGERPRINT_SCHEME, build_g_table_index, lookup_g_wrap_indexed,
	wfn_fingerprint,
)
from common.wfn_layout import band_sphere_spec
from common.wfn_transforms import (
    iter_kpoint_fftbox_local, load_kpoint_fftbox_local,
)
from common.bispinor_init import ALPHA_FS
from common.log import get_logger, message, record
from common.gamma_matrices import gamma_apply, gamma_perm_phase
from common import Meta
from gw.gw_config import (
	BispinorGWMode, LorraxConfig, coerce_bispinor_gw_mode,
	read_lorrax_input as read_cohsex_input,
	resolve_distrib_la_batched_route,
	resolve_eigh_backend,
)
from common.four_current_model import resolve_four_current_representation
from psp.pseudos import load_pseudopotentials, print_atomic_structure
from psp.dft_operators import (padded_gvectors, gather_psi_G_from_crys,
                               momentum_matrix_k)
import psp.vnl_ops as vnl_ops
from file_io.dipole import (DIPOLE_BASIS_ATTR, DipoleSlabWriter,
                            band_energies_on_full_bz, finite_q_payload,
                            wfn_psi_basis, write_dipole)
from file_io.parallel_transport import (complete_parallel_transport,
                                        publish_dft_velocity)
from runtime.run_session import RunSession

log = get_logger(__name__)

# --------------------------
# K+G helpers
# --------------------------


def compute_p_operator_k(wfn_k: jax.Array, Gk_crys: np.ndarray, kpoint_crys: np.ndarray, bdot: np.ndarray, bvec: np.ndarray, blat: float, *, g_mask=None) -> jax.Array:
	"""Compute p-operator matrix elements per Cartesian component.

	Returns array of shape (3, nb, nb) for components x,y,z.
	p_i = sum_G (k+G)_cart[i] c*_mk(G) c_nk(G)

	``g_mask`` is 1 on the k's physical G and 0 on the ngkmax pad.  It
	is applied to ψ_G, which is enough: the sum above closes against
	conj(ψ) so a zeroed column contributes nothing.  Omitting it on a
	padded G-list does NOT crash — pad rows hold (0,0,0), which aliases
	Γ — it silently adds (ngkmax − ngk) extra copies of the Γ term.
	"""
	C_bsg = gather_psi_G_from_crys(wfn_k, Gk_crys, g_mask)
	k_crys = jnp.asarray(kpoint_crys, dtype=jnp.float64)
	G_int = jnp.asarray(Gk_crys, dtype=jnp.int32)
	B = jnp.asarray(bvec, dtype=jnp.float64) * float(blat)
	return momentum_matrix_k(C_bsg, G_int, k_crys, B)


def compute_vnl_matrix_from_setup(
	wfn_k: jax.Array,
	Gk_crys: np.ndarray,
	kpoint_crys: np.ndarray,
	vnl_setup,
	*,
	g_mask=None,
) -> jax.Array:
	"""Return <m|V_NL(k)|n> using the unified JAX VNL setup."""
	kdata = vnl_ops.build_vnl_kdata_from_kvec(
		np.asarray(kpoint_crys, dtype=float),
		np.asarray(Gk_crys, dtype=int),
		vnl_setup,
		compute_dZ=False,
	)
	# Z is finite on the pad columns (it is evaluated at K = kvec there),
	# so the mask has to reach ψ — every contraction in ``vnl_matrix``
	# runs through ψ_G at least once.
	psi_G = gather_psi_G_from_crys(wfn_k, Gk_crys, g_mask)
	# Slice to physical spinor components for bispinor wavefunctions
	nspinor_E = vnl_ops.coupling_nspinor(vnl_setup)
	if psi_G.shape[1] > nspinor_E:
		psi_G = psi_G[:, :nspinor_E, :]
	return vnl_ops.vnl_matrix(psi_G, kdata.Z, vnl_ops.preferred_coupling(kdata))


def compute_vnl_velocity_cart(
	wfn_k: jax.Array,
	Gk_crys: np.ndarray,
	kpoint_crys: np.ndarray,
	vnl_setup,
	*,
	g_mask=None,
) -> jax.Array:
	"""Return dV_NL/dK_cart using the unified JAX VNL path."""
	kdata = vnl_ops.build_vnl_kdata_from_kvec(
		np.asarray(kpoint_crys, dtype=float),
		np.asarray(Gk_crys, dtype=int),
		vnl_setup,
		compute_dZ=True,
	)
	psi_G = gather_psi_G_from_crys(wfn_k, Gk_crys, g_mask)
	# Slice to physical spinor components for bispinor wavefunctions
	nspinor_E = vnl_ops.coupling_nspinor(vnl_setup)
	if psi_G.shape[1] > nspinor_E:
		psi_G = psi_G[:, :nspinor_E, :]
	return vnl_ops.vnl_velocity_matrix(
		psi_G, kdata.Z, kdata.dZ, vnl_ops.preferred_coupling(kdata))


# --------------------------
# Finite-q matrix elements for SOS chi head/wing/S/w pipeline
# --------------------------

@functools.partial(jax.jit, static_argnames=('selected_dirac_current',))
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


@functools.partial(jax.jit, static_argnames=('selected_dirac_current',))
def _batched_cell_overlap_indexed(psi_c_all, psi_v_all, vket_v_all, vket_c_all,
                                  ik_batch, ikmq_batch, map_batch, mask_batch,
                                  *, selected_dirac_current=False):
    """Batched G-sphere cell overlaps across ``(B,)`` ``(k, q)`` pairs in one kernel."""
    def _one(ik, ikmq, map_arr, mask):
        return _cell_overlap_with_lookup(
            psi_c_all[ikmq], psi_v_all[ik],
            vket_v_all[ik], vket_c_all[ikmq],
            map_arr, mask,
            selected_dirac_current=selected_dirac_current,
        )

    return jax.vmap(_one)(ik_batch, ikmq_batch, map_batch, mask_batch)


def _q0_dipole_ops(geom, *, wfn, vnl_setup, hubbard_setup, skip_vnl: bool,
                   want_kinetic: bool):
    """Build single-p-sweep operator spec for ``dipole.h5`` (+ optional ``parallel_transport``).

    When both total velocity ``v = p + v_NL (+ v_U)`` and kinetic momentum ``p``
    are requested, schedules ``(op_p, op_nl)`` instead of ``(op_p+nl, op_p)`` so
    the kinetic ``p`` GEMM + reduce-scatter executes ONCE instead of twice.
    """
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


def _run_q0_dipole_sweep(psi_G, *, ops_spec, geom, sym, gtab_file, wfn):
    """Run ``sweep_matrix_elements`` once and return ``(H_v, [H_p])`` unfolded."""
    mode, ops = ops_spec
    raw = sweep_matrix_elements(
        psi_G, operator=ops, geom=geom,
        gvecs=gtab_file.gvecs, gmask=gtab_file.mask,
        box_index=wfn.box_index(k="ibz"),
        kvecs=np.asarray(gtab_file.kvecs))
    if mode == "single":
        return (unfold_file_wedge_polar_matrix(sym, raw[0]),)
    if mode == "p_only":
        h_p = unfold_file_wedge_polar_matrix(sym, raw[0])
        return (h_p, h_p)
    h_p_ibz, h_nl_ibz = raw[0], raw[1]
    h_v = unfold_file_wedge_polar_matrix(sym, h_p_ibz + h_nl_ibz)
    h_p = unfold_file_wedge_polar_matrix(sym, h_p_ibz)
    return (h_v, h_p)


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
) -> bool:
    """True when holding full-IBZ ``psi_G`` + full-BZ ``H_v`` exceeds ``0.25 * budget``."""
    nk_i = int(nk_ibz)
    if nk_i <= 1 or float(budget_bytes) <= 0.0:
        return False
    P_ = max(1, int(n_ranks))
    psi_bytes = float(nk_i) * float(nb) * float(ns) * float(ngkmax) * 16.0 / P_
    hv_mult = 2.0 if want_kinetic else 1.0
    hv_bytes = hv_mult * float(nk_full) * 3.0 * float(nb) * float(nb) * 16.0 / P_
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
) -> int:
    """IBZ k-points per streamed dipole tile, keeping per-GPU peak ``<= min(16 GiB, 0.25 * budget)``."""
    nk_i = max(1, int(nk_ibz))
    P_ = max(1, int(n_ranks))
    psi_per_k = float(nb) * float(ns) * float(ngkmax) * 16.0 / P_
    hv_per_k = 3.0 * float(nb) * float(nb) * 16.0 / P_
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
    rows = np.asarray(full_rows, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [rows.size]))
    return [(int(s), int(e), int(rows[s])) for s, e in zip(starts, stops)]


def stream_q0_dipole_to_h5(
    out_path,
    *,
    wfn,
    sym,
    meta,
    mesh,
    nb: int,
    bispinor: bool,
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
    """Stream q=0 velocity matrix IBZ k-tile by k-tile directly into ``dipole.h5``.

    Loads only ``k_tile`` IBZ wavefunctions at a time, runs ``sweep_matrix_elements``
    on that tile, unfolds its full-BZ star(s), writes contiguous full-BZ slabs to
    ``dipole.h5`` via :class:`DipoleSlabWriter`, and immediately frees each tile.
    """
    nk_ibz = int(sym.nk_red)
    nk_full = int(sym.nk_tot)
    irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
    _, counts = np.unique(irr, return_counts=True)
    max_star = int(counts.max()) if counts.size else 1
    if k_tile is None:
        if budget_bytes is None:
            from common.gpu_utils import device_budget_bytes
            budget_bytes = float(device_budget_bytes())
        k_tile = dipole_ibz_k_tile(
            nk_ibz, nb, int(meta.nspinor), int(wfn.ngkmax),
            int(mesh.size), float(budget_bytes), max_star_size=max_star)
    k_tile = max(1, min(int(k_tile), nk_ibz))
    log.info(
        f"  [dipole IBZ k-stream] streaming {nk_ibz} IBZ k-points ({nk_full} full BZ) "
        f"in tiles of {k_tile} (nb={nb}, max_star={max_star})")
    kvecs_all = np.asarray(gtab_file.kvecs)
    with DipoleSlabWriter(out_path, nk=nk_full, nb=nb, mesh=mesh,
                          nb_rows=nb_rows) as writer:
        for k0 in range(0, nk_ibz, k_tile):
            k1 = min(k0 + k_tile, nk_ibz)
            ibz_rows = tuple(range(k0, k1))
            k_spec = IBZRows(ibz_rows)
            with timing.section("load_psi_sphere"):
                psi_tile = wfn.load(
                    bands=(0, nb), k=k_spec,
                    sharding=band_sphere_spec(), bispinor=bispinor)
                psi_tile.block_until_ready()
            geom_tile = SweepGeometry(
                mesh=mesh, fft_grid=meta.fft_grid,
                ngkmax=int(psi_tile.shape[3]), nb=nb,
                ns=int(psi_tile.shape[2]), nk=len(ibz_rows),
                cell_volume=float(wfn.cell_volume))
            _, ops_tile = _q0_dipole_ops(
                geom_tile, wfn=wfn, vnl_setup=vnl_setup,
                hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                want_kinetic=False)
            with timing.section("dipole_sweep"):
                raw_tile = sweep_matrix_elements(
                    psi_tile, operator=ops_tile, geom=geom_tile,
                    gvecs=gtab_file.gvecs[k0:k1],
                    gmask=gtab_file.mask[k0:k1],
                    box_index=wfn.box_index(k=k_spec),
                    kvecs=kvecs_all[k0:k1])[0]
                del psi_tile
                full_rows, unfolded = unfold_ibz_k_slice_polar_matrix(
                    sym, raw_tile, ibz_rows)
                del raw_tile
            if unfolded is not None:
                with timing.section("write_h5"):
                    for s0, s1, dst_k0 in _contiguous_k_runs(full_rows):
                        writer.write_k_slab(
                            unfolded[s0:s1], k_offset=dst_k0, sync=True)
                del unfolded
        with timing.section("write_h5"):
            writer.finalize(band_energies, attrs=attrs, finite_q=finite_q)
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
    wfn, sym, meta, vnl_setup, gtab,
    *,
    nb: int,
    bispinor: bool,
    iq_list: list[int],
    nv_block: int,
    nc_block: int,
    hubbard=None,
    progress_fn=None,
    diagnostic_fn=None,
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

    Plumbing:
      • G-sphere throughout.  Each k's FFT box is loaded, gathered to
        that k's G-sphere and DROPPED before the next k
        (:func:`common.wfn_transforms.load_kpoint_fftbox_local`), so the
        box residency is one k's worth, not ``n_k``'s.  What survives the
        loop is the four G-sphere lists below, which are ~4 % of the box
        per k (``ngkmax`` vs ``nx·ny·nz``: 1964 vs 46080 on MoS₂ 4×4).
      • Kinetic apply via ``apply_kinetic_velocity_to_ket``.
      • VNL apply via ``vnl_ops.apply_vnl_velocity_to_ket`` with k-side
        Z(k) projectors for v_R and bra-side Z(k_can_kmq) projectors
        for v_L.  Both projector tables come from
        ``vnl_ops.build_vnl_kdata_from_kvec`` per k.
      • Umklapp via per-(k, q) integer G-lookup table that maps
        ket's μ_k → bra's μ_can such that
        ``Gk_int_can[μ_can] == Gk_int_k[μ_k] + G_wrap``.  The
        unmatched G's contribute 0 (their canonical coefficients are
        outside the cutoff sphere anyway).

    Stored c-v block:
      m ∈ [n_occ, n_occ + nc_block)  (conduction)
      n ∈ [n_occ - nv_block, n_occ)  (valence)
    """
    from common.kq_mapping import kminq_idx_for_iq, umklapp_G_wrap
    from psp.dft_operators import apply_kinetic_velocity_to_ket
    import psp.vnl_ops as vnl_ops
    from symmetry_maps import bgw_signed_q_representative

    nk_full = int(sym.nk_tot)
    bvec_blat_np = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    bvec_blat = jnp.asarray(bvec_blat_np, dtype=jnp.float64)
    n_occ = int(wfn.nelec)
    v_lo = max(0, n_occ - int(nv_block))
    c_lo = n_occ
    c_hi = min(n_occ + int(nc_block), int(nb))
    nv_eff = n_occ - v_lo
    nc_eff = c_hi - c_lo

    kpts_full = np.asarray(gtab.kvecs, dtype=np.float64)
    energies_full_ry = (np.asarray(wfn.energies[0, :, :int(nb)],
                                   dtype=np.float64)[np.asarray(
                                       sym.irr_idx_k, dtype=np.int32)]
                        if bispinor else None)

    # ── Sharded & byte-batched prep + (k, q) overlap sweep ──
    from common.collectives import all_gather_processes
    from runtime.tiles import tile_units

    nq = len(iq_list)
    rho_cvkq = np.zeros((nc_eff, nv_eff, nk_full, nq), dtype=np.complex128)
    v_cvkq   = np.zeros((3, nc_eff, nv_eff, nk_full, nq), dtype=np.complex128)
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
    if n_pairs > 0:
        nproc = int(jax.process_count())
        rank = int(jax.process_index())
        k_per_rank = (nk_full + nproc - 1) // nproc
        k_lo = min(rank * k_per_rank, nk_full)
        k_hi = min(k_lo + k_per_rank, nk_full)
        local_ks = list(range(k_lo, k_hi))
        n_k_local = len(local_ks)

        if diagnostic_fn is not None:
            diagnostic_fn(
                f"  finite-q: applying v_kin + V_NL to {nv_eff} valence + "
                f"{nc_eff} conduction × {nk_full} k-points across {nproc} rank(s) (G-sphere)")

        prep_progress = LoopProgress(
            max(1, n_k_local),
            title="finite-q velocity preparation", item_name="full-BZ k point",
            enabled=progress_fn is not None and rank == 0)
        prep_progress.start()

        ns_req = 4 if bispinor else int(meta.nspinor)
        ngkmax = int(np.asarray(gtab.at(0)[0]).shape[0])
        # Every rank enters finite_q_k_tile with the same k_per_rank so
        # lxkit.memory.admit agrees across processes.
        k_tile = finite_q_k_tile(gtab, nb=int(c_hi - v_lo), nk=max(1, k_per_rank),
                                 nspinor=ns_req)
        boxes = iter_kpoint_fftbox_local(
            wfn, meta, local_ks, int(c_hi), b_lo=int(v_lo), k_tile=k_tile,
            bispinor=bool(bispinor))

        psi_vc_loc_list = []
        vket_vc_loc_list = []
        ns_e = vnl_ops.coupling_nspinor(vnl_setup) if vnl_setup is not None else 0
        vnl_coupling = (vnl_ops.preferred_coupling(vnl_setup)
                        if vnl_setup is not None else None)
        for ik, psi_k in boxes:
            kvec = jnp.asarray(kpts_full[ik], dtype=jnp.float64)
            G_pad, g_mask = gtab.at(ik)
            Gk_int = jnp.asarray(G_pad, dtype=jnp.int32)               # (ngkmax, 3)
            # Gather FFT-box layout → G-sphere coeffs for [v_lo:c_hi) directly.
            psi_vc = gather_psi_G_from_crys(psi_k, Gk_int, g_mask)     # (nv+nc, ns, ngkmax)
            del psi_k
            psi_vc_loc_list.append(psi_vc)

            v_kin_vc = apply_kinetic_velocity_to_ket(psi_vc, Gk_int, kvec, bvec_blat)
            if vnl_setup is not None:
                # Pass device kvec & Gk_int directly — zero per-k D2H sync!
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
                gm = jnp.asarray(g_mask, dtype=jnp.float64)
                _vu = apply_hubbard_velocity_to_ket(
                    psi_vc[:, :2], kvec, Gk_int, gm, hubbard)
                if _vu.shape[2] < v_kin_vc.shape[2]:
                    _vu = jnp.concatenate([_vu, jnp.zeros(
                        _vu.shape[:2] + (v_kin_vc.shape[2] - _vu.shape[2],) + _vu.shape[3:],
                        dtype=_vu.dtype)], axis=2)
                v_NL_vc = v_NL_vc + _vu
            vket_vc_loc_list.append(v_kin_vc + v_NL_vc)
            prep_progress.step()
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

        # Keep wavefunctions O(1/P) sharded across ranks (ZERO full-BZ
        # all_gather_processes replication!). Valence kets stay resident on
        # their owning rank while conduction bras ring-shift across ranks.
        if n_k_local < k_per_rank:
            pad_k = k_per_rank - n_k_local
            psi_vc_loc = jnp.pad(psi_vc_loc, ((0, pad_k), (0, 0), (0, 0), (0, 0)))
            vket_vc_loc = jnp.pad(vket_vc_loc, ((0, pad_k), (0, 0), (0, 0), (0, 0), (0, 0)))
        psi_v_loc = psi_vc_loc[:, :nv_eff]
        vket_v_loc = vket_vc_loc[:, :, :nv_eff]
        psi_c_buf = psi_vc_loc[:, nv_eff:]
        vket_c_buf = vket_vc_loc[:, :, nv_eff:]
        del psi_vc_loc, vket_vc_loc

        ngkmax = int(psi_v_loc.shape[-1])
        ns_eff = int(psi_v_loc.shape[-2])
        n_local_pairs = n_k_local * nq

        # Byte-driven pair batch size: aligned bra/vbra buffers per pair are
        # 4 * (nc + nv) * ns * ngkmax * 16 B + outputs; identical across ranks.
        bytes_per_pair = max(
            1,
            (4 * nc_eff + 4 * nv_eff) * ns_eff * ngkmax * 16
            + (8 * nc_eff * nv_eff) * 16
            + 8 * ngkmax)
        pair_bs = int(tile_units(bytes_per_pair, max(1, k_per_rank * nq)))

        rho_loc = np.zeros((k_per_rank, nq, nc_eff, nv_eff), dtype=np.complex128)
        v_loc = np.zeros((k_per_rank, nq, 3, nc_eff, nv_eff), dtype=np.complex128)
        alpha_loc = (np.zeros((k_per_rank, nq, 3, nc_eff, nv_eff), dtype=np.complex128)
                     if bispinor else None)
        ward_loc = (np.zeros((k_per_rank, nq, nc_eff, nv_eff), dtype=np.complex128)
                    if bispinor else None)

        # Pre-index all nk_full G-tables ONCE for vectorized O(nG log nG) lookup.
        gvecs_np = [np.asarray(gtab.gvecs[ik], dtype=np.int32) for ik in range(nk_full)]
        ngk_np = [int(gtab.ngk[ik]) for ik in range(nk_full)]
        g_indices = [build_g_table_index(gvecs_np[ik], ngk_np[ik])
                     for ik in range(nk_full)]
        kminq_loc = kminq_idx_kq[k_lo:k_hi, :]

        pair_progress = LoopProgress(
            max(1, n_local_pairs),
            title="finite-q matrix elements", item_name="(k, q) pair",
            enabled=progress_fn is not None and rank == 0)
        pair_progress.start()

        for step in range(nproc):
            owner = (rank - step) % nproc
            bra_lo = min(owner * k_per_rank, nk_full)
            bra_hi = min(bra_lo + k_per_rank, nk_full)
            if n_k_local > 0 and bra_hi > bra_lo:
                hit_k_off, hit_jq = np.nonzero(
                    (kminq_loc >= bra_lo) & (kminq_loc < bra_hi))
            else:
                hit_k_off = hit_jq = np.empty((0,), dtype=np.int64)
            n_hits = int(hit_k_off.size)
            for h0 in range(0, n_hits, pair_bs):
                h1 = min(h0 + pair_bs, n_hits)
                cnt = h1 - h0
                k_off_b = hit_k_off[h0:h1]
                jq_b = hit_jq[h0:h1]
                ik_g = k_lo + k_off_b
                ikmq_g = kminq_loc[k_off_b, jq_b]
                ket_idx_b = np.zeros((pair_bs,), dtype=np.int32)
                bra_idx_b = np.zeros((pair_bs,), dtype=np.int32)
                ket_idx_b[:cnt] = k_off_b
                bra_idx_b[:cnt] = ikmq_g - bra_lo
                map_b = np.zeros((pair_bs, ngkmax), dtype=np.int32)
                mask_b = np.zeros((pair_bs, ngkmax), dtype=bool)
                for t in range(cnt):
                    ik_i = int(ik_g[t])
                    ikmq_i = int(ikmq_g[t])
                    jq_i = int(jq_b[t])
                    m_arr, m_msk = lookup_g_wrap_indexed(
                        g_indices[ikmq_i], gvecs_np[ik_i], G_wrap_all[jq_i, ik_i],
                        ngk_center=ngk_np[ik_i])
                    map_b[t] = m_arr
                    mask_b[t] = m_msk
                rho_dev, v_dev, alpha_dev = _batched_cell_overlap_indexed(
                    psi_c_buf, psi_v_loc, vket_v_loc, vket_c_buf,
                    jnp.asarray(ket_idx_b, dtype=jnp.int32),
                    jnp.asarray(bra_idx_b, dtype=jnp.int32),
                    jnp.asarray(map_b, dtype=jnp.int32),
                    jnp.asarray(mask_b),
                    selected_dirac_current=bool(bispinor),
                )
                if bispinor:
                    rho_h, v_h, alpha_h = jax.device_get((rho_dev, v_dev, alpha_dev))
                else:
                    rho_h, v_h = jax.device_get((rho_dev, v_dev))
                    alpha_h = None
                rho_slice = np.asarray(rho_h)[:cnt]
                v_slice = np.asarray(v_h)[:cnt]
                rho_loc[k_off_b, jq_b] = rho_slice
                v_loc[k_off_b, jq_b] = v_slice
                if bispinor:
                    alpha_slice = np.asarray(alpha_h)[:cnt]
                    alpha_loc[k_off_b, jq_b] = alpha_slice
                    e_c_b = energies_full_ry[ikmq_g, c_lo:c_hi]
                    e_v_b = energies_full_ry[ik_g, v_lo:n_occ]
                    delta_e = e_c_b[:, :, None] - e_v_b[:, None, :]
                    q_c_b = q_cart_all[jq_b]
                    ward_loc[k_off_b, jq_b] = (
                        delta_e * rho_slice
                        + (2.0 / ALPHA_FS) * np.einsum(
                            'ba,bamn->bmn', q_c_b, alpha_slice, optimize=True))
                for _ in range(cnt):
                    pair_progress.step()
            if step + 1 < nproc:
                from common.mtxel_sweep import ring_shift_process_local
                psi_c_buf, vket_c_buf = ring_shift_process_local(
                    psi_c_buf, vket_c_buf, mesh=RUNTIME.mesh)
        del psi_v_loc, vket_v_loc, psi_c_buf, vket_c_buf
        pair_progress.finish()

        if nproc > 1:
            rho_kn = np.asarray(all_gather_processes(rho_loc, tiled=True))[:nk_full]
            v_kn = np.asarray(all_gather_processes(v_loc, tiled=True))[:nk_full]
            if bispinor:
                alpha_kn = np.asarray(all_gather_processes(alpha_loc, tiled=True))[:nk_full]
                ward_kn = np.asarray(all_gather_processes(ward_loc, tiled=True))[:nk_full]
        else:
            rho_kn = rho_loc[:nk_full]
            v_kn = v_loc[:nk_full]
            if bispinor:
                alpha_kn = alpha_loc[:nk_full]
                ward_kn = ward_loc[:nk_full]

        # Reshape (nk_full, nq, ...) -> canonical (..., nk_full, nq) output layout.
        rho_cvkq = np.transpose(rho_kn, (2, 3, 0, 1))
        v_cvkq = np.transpose(v_kn, (2, 3, 4, 0, 1))
        if bispinor:
            alpha_cvkq = np.transpose(alpha_kn, (2, 3, 4, 0, 1))
            ward_residual_cvkq = np.transpose(ward_kn, (2, 3, 0, 1))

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
    text = " ".join(str(reason).split())
    gate = re.match(r"GATE (\w+):?\s*(.*)$", text)
    ident, body = ((gate.group(1), gate.group(2)) if gate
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
        if jax.process_index() == 0 and pt_path.exists():
            os.remove(pt_path)
        _note_parallel_transport_dropped(args, exc)
        log.info(f"  parallel-transport artifact: not written ({exc})")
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
    if not getattr(args, "parallel_transport_defaulted", False):
        complete_parallel_transport(pt_path, **kwargs)
        return pt_path
    final = Path(str(pt_path)[:-len(".partial")])
    try:
        complete_parallel_transport(pt_path, **kwargs)
    except ValueError as exc:
        if jax.process_index() == 0 and Path(pt_path).exists():
            os.remove(pt_path)
        _note_parallel_transport_dropped(args, exc)
        log.info(f"  parallel-transport artifact: not written ({exc})")
        return None
    if jax.process_index() == 0:
        os.replace(pt_path, final)
    return final


def _parallel_transport_outer_bands(args, wfn, head_nbands, parser):
    """``(sweep extent, head extent)``: the outer set when links are written.

    A defaulted artifact (``args.parallel_transport_defaulted``) is dropped
    here when the k grid has no link stencil on some axis
    (``common.parallel_transport.undersampled_link_axes``).  Its outer set
    defaults to ``min(WFN bands, ceil(1.25 x head))``: a buffer that holds the
    outer edge's link collapse (Fe 4^3: head 35, outer 44).

    The head is the deck's band set (``head_nbands``); the links run on an
    outer set above it (``--parallel-transport-bands``, default every WFN
    band) and the velocity gate judges only the head block
    (:func:`file_io.parallel_transport.complete_velocity_validation`).
    Passing an explicit ``--parallel-transport-bands N`` with
    ``1 <= N < head_nbands`` caps parallel transport to the leading ``N``
    protected bands while keeping ``dipole.h5`` on ``head_nbands``.
    Without links the extent is the head's.
    """
    from common.parallel_transport import undersampled_link_axes
    args.parallel_transport_gamma_only = all(
        int(n) == 1 for n in np.asarray(wfn.kgrid).reshape(-1)[:3])
    if getattr(args, "parallel_transport_defaulted", False) and \
            undersampled_link_axes(wfn.kgrid):
        log.info("  parallel-transport artifact: not written (the k grid "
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






def _prov_show(v) -> str:
    if isinstance(v, bytes):
        v = v.decode()
    return (v[:12] + "…") if isinstance(v, str) and len(v) > 13 else str(v)


# --------------------------
# Main driver
# --------------------------

#: The report's major-stage table: ``(label, timing sections...)``.
_STAGES = (
	("psi(G) sphere read", "load_psi_sphere"),
	("q=0 velocity", "dipole_sweep"),
	("parallel gauge", "parallel_transport_velocity",
	 "parallel_transport_links"),
	("gauge validation", "parallel_transport_validation"),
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
		     "production arm and the default -- every dipole.h5 in the "
		     "tree is built with it.  `numeric` is the FINITE-DIFFERENCE "
		     "VALIDATION ARM for the analytic path: it exists to check "
		     "that the analytic derivative is implemented right, it is "
		     "far slower, and it is NOT FOR PRODUCTION RUNS.  The two "
		     "are gated against each other by "
		     "tests/test_vnl_velocity_fd_agreement.py.",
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
		     "file's own directory, then ../qe/scf and ../qe/nscf.  THREE OF "
		     "THE FOUR tests/regression decks do not carry their UPFs (only "
		     "cohsex_debug does), so a fixture re-cut from a clean checkout "
		     "needs this flag — see gw.kin_ion_io, which has had it all along.",
	)
	# There is deliberately NO --soc flag: j-resolved vs j-averaged V_NL is
	# read from QE's <spinorbit> inside build_vnl_setup (resolve_soc_mode).
	parser.add_argument(
		"--out",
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
		if not np.isfinite(args.parallel_transport_rcond) \
				or float(args.parallel_transport_rcond) <= 0.0:
			parser.error("--parallel-transport-rcond must be finite and positive")
		for name, value in (
				("--parallel-transport-validation-atol",
				 args.parallel_transport_validation_atol),
				("--parallel-transport-validation-rtol",
				 args.parallel_transport_validation_rtol),
		):
			if not np.isfinite(value) or float(value) < 0.0:
				parser.error(f"{name} must be finite and non-negative")
	return parser, args


def _report_run_facts(report, *, wfn, sym, meta, pseudos, bispinor, nval,
                      ncond, nband, nband_eff, head_nbands) -> None:
    """The numerical environment (JSON), SYSTEM, SYMMETRY, K POINTS and BAND
    WINDOWS of the q = 0 route (print-only)."""
    from psp.pseudos import pseudo_summary_rows
    report.environment(wfn=wfn, lines=(
        "Matrix storage : distributed band blocks on the X x Y mesh",
        "Output writer  : SlabIO collective write from the band shards",
    ))
    report.system(
        natoms=int(np.asarray(wfn.atom_crys).shape[0]),
        species=sorted(str(name) for name in pseudos),
        fft_grid=meta.fft_grid,
        pseudopotentials=pseudo_summary_rows(pseudos),
        rows=(("spin", spin_text(nspin=int(getattr(wfn, "nspin", 1)),
                                 nspinor=int(wfn.nspinor),
                                 bispinor=bool(bispinor))),))
    report.sampling(wfn=wfn, sym=sym)
    nelec = int(wfn.nelec)
    report.bands((
        ("occupied", f"{band_range(0, nelec)} "
                     f"({float(getattr(wfn, 'num_electrons', nelec)):.5f} electrons)"),
        ("matrix written", band_range(0, head_nbands)),
        ("deck window", f"valence {band_range(max(0, nelec - nval), nelec)}, "
                        f"conduction {band_range(nelec, min(nband_eff, nelec + ncond))}"),
        ("polarizability", band_range(0, min(nband_eff, nband))),
    ) + ((("link bands", band_range(0, nband_eff)),)
         if int(nband_eff) != int(head_nbands) else ()))


def _parallel_transport_outcome(args, pt_path, capture):
    """The parallel-transport row of stage 1 and RESULTS; the validation
    block itself goes to the JSON sidecar."""
    if capture.lines:
        log.debug("parallel-transport validation", extra=record(
            "dipole.parallel_transport.validation", lines=capture.lines))
    dropped = getattr(args, "parallel_transport_dropped", None)
    text = parallel_transport_text(
        requested=args.parallel_transport_out is not None or dropped is not None,
        written=pt_path is not None, lines=capture.lines, dropped=dropped,
        velocity_only=bool(args.parallel_transport_velocity_only))
    if text is not None:
        stage_row("gauge", text)
    return text


def _report_results(report, stages, *, args, out_path, bands, nk, operator,
                    hubbard_setup, vnl_setup, finite_q, parallel_transport) -> None:
    """Close the write stage, then RESULTS: what dipole.h5 holds and why."""
    stages.result(f"{out_path.name} written")
    stages.end()
    report.results(dipole_result_rows(
        out_name=out_path.name, bands=bands, nk=nk,
        velocity=(operator + ("" if hubbard_setup is None else " + i[V_U, r]")
                  + ("" if args.skip_vnl else f"; {args.vnl_mode} V_NL derivative")),
        vnl=("omitted (--skip-vnl)" if args.skip_vnl
             else soc_text(vnl_setup.soc_provenance)),
        finite_q=finite_q, parallel_transport=parallel_transport))


def _run_capped_pt_velocity(
    args, *, wfn, sym, meta, mesh, pt_sweep_bands, bispinor, vnl_setup,
    hubbard_setup, hubbard_stamp, wfn_path, gtab_file,
):
    """Run the small protected-band sweep and publish parallel-transport DFT velocity."""
    nk_file = int(sym.nk_red)
    with timing.section("load_psi_sphere"):
        psi_pt = wfn.load(
            bands=(0, pt_sweep_bands), k="ibz",
            sharding=band_sphere_spec(), bispinor=bispinor)
        psi_pt.block_until_ready()
    geom_pt = SweepGeometry(
        mesh=mesh, fft_grid=meta.fft_grid,
        ngkmax=int(psi_pt.shape[3]), nb=pt_sweep_bands,
        ns=int(psi_pt.shape[2]), nk=nk_file,
        cell_volume=float(wfn.cell_volume))
    ops_pt = _q0_dipole_ops(
        geom_pt, wfn=wfn, vnl_setup=vnl_setup,
        hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
        want_kinetic=True)
    with timing.section("dipole_sweep"):
        H_v_pt, H_p_pt = _run_q0_dipole_sweep(
            psi_pt, ops_spec=ops_pt, geom=geom_pt, sym=sym,
            gtab_file=gtab_file, wfn=wfn)
        pt_path, pt_pos = _publish_dft_velocity(
            args, H_v_pt, psi_pt, wfn=wfn, sym=sym, geom=geom_pt,
            gtab_file=gtab_file, mesh=mesh, nbands=pt_sweep_bands,
            effective_nspinor=int(meta.nspinor), bispinor=bispinor,
            hubbard_provenance=hubbard_stamp, wfn_path=str(wfn_path),
            vnl_included=not args.skip_vnl,
            rcond=float(args.parallel_transport_rcond),
            emit=_sidecar_line("dipole.parallel_transport.collapsed_axis"),
            velocity_kinetic=H_p_pt,
            return_collapsed_position=True)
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
):
    """Execute the analytic q=0 velocity stage (streamed or monolithic) + optional PT."""
    from common.gpu_utils import device_budget_bytes

    nk_file, nk = int(sym.nk_red), int(sym.nk_tot)
    gtab_file = padded_gvectors(wfn, k="ibz")
    dip_budget = float(device_budget_bytes())
    pt_capped = (args.parallel_transport_out is not None
                 and pt_sweep_bands < head_nbands)
    can_stream = (not args.with_finite_q
                  and (args.parallel_transport_out is None or pt_capped)
                  and should_stream_dipole_k(
                      nk_file, nk, head_nbands, int(meta.nspinor),
                      int(wfn.ngkmax), int(mesh.size),
                      dip_budget, want_kinetic=False))
    pt_path = None
    pt_velocity = None
    pt_collapsed_pos = None
    velocity = None
    if can_stream:
        stream_q0_dipole_to_h5(
            out_path, wfn=wfn, sym=sym, meta=meta, mesh=mesh,
            nb=head_nbands, bispinor=bispinor, vnl_setup=vnl_setup,
            hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
            gtab_file=gtab_file, band_energies=band_energies,
            attrs=dipole_attrs, finite_q=None,
            nb_rows=dipole_nb_rows, budget_bytes=dip_budget)
        already_written = True
    else:
        with timing.section("load_psi_sphere"):
            psi_G = wfn.load(bands=(0, nb), k="ibz",
                             sharding=band_sphere_spec(), bispinor=bispinor)
            psi_G.block_until_ready()
        geom = SweepGeometry(mesh=mesh, fft_grid=meta.fft_grid,
                             ngkmax=int(psi_G.shape[3]), nb=nb,
                             ns=int(psi_G.shape[2]), nk=nk_file,
                             cell_volume=float(wfn.cell_volume))
        ops = _q0_dipole_ops(
            geom, wfn=wfn, vnl_setup=vnl_setup,
            hubbard_setup=hubbard_setup, skip_vnl=args.skip_vnl,
            want_kinetic=(args.parallel_transport_out is not None
                          and not pt_capped))
        with timing.section("dipole_sweep") as sweep:
            H_v, *H_p = _run_q0_dipole_sweep(
                psi_G, ops_spec=ops, geom=geom, sym=sym,
                gtab_file=gtab_file, wfn=wfn)
            if args.parallel_transport_out is not None and not pt_capped:
                pt_path, pt_collapsed_pos = _publish_dft_velocity(
                    args, H_v, psi_G, wfn=wfn, sym=sym, geom=geom,
                    gtab_file=gtab_file, mesh=mesh, nbands=nb,
                    effective_nspinor=int(meta.nspinor), bispinor=bispinor,
                    hubbard_provenance=hubbard_stamp, wfn_path=str(wfn_path),
                    vnl_included=not args.skip_vnl,
                    rcond=float(args.parallel_transport_rcond),
                    emit=_sidecar_line("dipole.parallel_transport.collapsed_axis"),
                    velocity_kinetic=H_p[0],
                    return_collapsed_position=True)
                del H_p
            velocity = H_v
            pt_velocity = velocity
            sweep.watch(velocity)
        del H_v, psi_G
        already_written = False
    if pt_capped:
        pt_path, pt_velocity, pt_collapsed_pos = _run_capped_pt_velocity(
            args, wfn=wfn, sym=sym, meta=meta, mesh=mesh,
            pt_sweep_bands=pt_sweep_bands, bispinor=bispinor,
            vnl_setup=vnl_setup, hubbard_setup=hubbard_setup,
            hubbard_stamp=hubbard_stamp, wfn_path=wfn_path,
            gtab_file=gtab_file)
    if pt_path is not None:
        pt_path = _complete_parallel_transport(
            args, pt_path, wfn=wfn, sym=sym, mesh=mesh,
            nbands=pt_sweep_bands, bispinor=bispinor,
            batched_route=resolve_distrib_la_batched_route(params),
            eigh_backend=resolve_eigh_backend(params),
            rcond=float(args.parallel_transport_rcond),
            velocity_only=bool(args.parallel_transport_velocity_only),
            atol=float(args.parallel_transport_validation_atol),
            rtol=float(args.parallel_transport_validation_rtol),
            report=pt_capture, head_nbands=pt_head_bands,
            preloaded_velocity_kmajor=pt_velocity,
            preloaded_collapsed_position=pt_collapsed_pos)
    del pt_velocity, pt_collapsed_pos
    return velocity, pt_path, already_written


def main(argv=None):
	parser, args = parse_args(argv)
	input_path = Path(args.input).resolve()
	report_path = (Path(args.report_file).resolve() if args.report_file else
				   Path(args.out).resolve().with_name("dipole.out"))
	with RunSession(RUNTIME, "dipole", PreprocessingProductionReport,
					str(report_path), stages=_STAGES,
					driver="dipole",
					purpose="dipole and velocity preprocessing") as run, \
				StageSequence(2 + bool(args.with_finite_q)) as stages:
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
			log.info(f"  velocity assembly: {_arm}")
		# Resolve WFN relative to input file directory as preferred
		wfn_path = Path(params.get("wfn_file", "WFN.h5"))
		if not wfn_path.is_absolute():
			wfn_path = (input_path.parent / wfn_path).resolve()

		# Open WFN and symmetry.  The mesh comes from the module-top
		# ``initialize_communicator_stack()``; pass it at construction so
		# ``backend=auto`` selects collective phdf5 immediately rather than first
		# opening an unused eager backend and switching it afterwards.
		wfn = WfnLoader(str(wfn_path), mesh=RUNTIME.mesh)
		# WfnLoader owns the one cached symmetry service used by its collective
		# unfold path.  Reuse it here instead of constructing an identical second
		# table that the first ``wfn.load(...)`` would immediately build again.
		sym = wfn.symmetry()

		# The same request resolver as GW and kin-ion, including the protected
		# form and its gates. Resolve before extent, finite-q blocks and stamps.
		bands = LorraxConfig.from_input_file(
			str(input_path), print_fn=lambda *_a, **_k: None,
			resolve_hardware=False).with_band_request(wfn)
		nval, ncond = int(bands.nval), int(bands.ncond)
		# Choose target band count: at least nelec+ncond, clipped to file bands; honor user nband if larger
		try:
			nband_param = params.get("nband", None)
			if nband_param is None:
				nband = max(int(wfn.nbands), int(wfn.nelec) + int(ncond))
			else:
				nband = int(nband_param)
		except Exception:
			nband = max(int(wfn.nbands), int(wfn.nelec) + int(ncond))
		four_current_bispinor = bool(params.get("bispinor", False))
		bispinor_gw_mode = coerce_bispinor_gw_mode(
			params.get("bispinor_gw", "bare_transverse"))
		if (bispinor_gw_mode is BispinorGWMode.FULL_STATIC_COHSEX
				and not four_current_bispinor):
			parser.error(
				f"bispinor_gw={bispinor_gw_mode.value} requires "
				"bispinor=true; the selector does not enable spatial-current "
				"channels implicitly")
		if args.static_gauge_hall_only and not four_current_bispinor:
			parser.error(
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
			parser)
		pt_sweep_bands = int(getattr(args, "parallel_transport_sweep_bands", nband_eff))
		pt_head_bands = int(getattr(args, "parallel_transport_head_bands", head_nbands))
		dipole_nb_rows = (int(head_nbands) if int(args.dipole_band_rows) == 0
		                  else int(args.dipole_band_rows))
		if not 1 <= dipole_nb_rows <= int(head_nbands):
			parser.error(
				f"--dipole-band-rows={dipole_nb_rows} must lie in "
				f"[1, {int(head_nbands)}] (the deck's written bands)")

		log.debug("\nCreating system metadata...")
		meta = Meta.from_system(wfn, sym, nval, ncond, nband, 0, bispinor)

		log.debug("\nScanning for pseudopotential files...")
		searched = [str(args.pseudo_dir)] if args.pseudo_dir else [str(input_path.parent)]
		pseudos = load_pseudopotentials(searched[0])
		if not pseudos and not args.pseudo_dir:
			# Also try the QE subdirectory (common sandbox layout)
			for fallback in [str(input_path.parent / '..' / 'qe' / 'scf'),
							 str(input_path.parent / '..' / 'qe' / 'nscf')]:
				searched.append(fallback)
				pseudos = load_pseudopotentials(fallback)
				if pseudos:
					log.info(f"Found pseudopotentials in {fallback}")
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

		# Structure summary (reuse DFT helper)
		print_atomic_structure(wfn, pseudos)

		# G scaffolding: the loader's own fixed-shape (nk, ngkmax, 3) table
		# plus its pad mask (owner decision D10).  Only build the full-BZ table
		# when a full-BZ consumer actually runs (static-gauge Hall, numeric V_NL,
		# finite-q SOS, or debug block print); the default analytic q=0 sweep
		# uses the file-wedge (ibz) table directly.
		gtab = (padded_gvectors(wfn, k="full_bz")
		        if (args.static_gauge_hall_only or args.vnl_mode == "numeric"
		            or args.with_finite_q or debug)
		        else None)

		# Build unified VNL setup once; radial tables and custom JAX JVPs stay centralized here.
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
					parser.error(
						f"GATE dftu_velocity_route: {_flag} has no i[r, V_U] term; "
						"a DFT+U deck runs the analytic q=0 / finite-q velocity only")
		_operator = ("p (nonlocal commutator intentionally omitted)"
					 if args.skip_vnl else _arm)
		report.settings((
			Setting("velocity", "p" if args.skip_vnl else _operator.split("  (")[0],
					report.flag_source("--skip-vnl"),
					"the nonlocal commutator is omitted (--skip-vnl)" if args.skip_vnl
					else "the q = 0 band-to-band Cartesian velocity stored in dipole.h5"
					+ ("; " + _operator.split("  (")[1].rstrip(")") if "  (" in _operator
					   else "")),
			Setting("--vnl-mode", str(args.vnl_mode), report.flag_source("--vnl-mode"),
					"analytic derivative of V_NL" if args.vnl_mode == "analytic"
					else f"finite-difference V_NL ({args.vnl_num_scheme})"),
			soc_setting(vnl_setup.soc_provenance),
			Setting("DFT+U velocity",
					"none" if hubbard_stamp == hubbard_ops.NO_HUBBARD
					else "omitted" if hubbard_setup is None else "i[r, V_U]",
					"QE" if hubbard_stamp != hubbard_ops.NO_HUBBARD else "default",
					"no Hubbard input; no QE schema declares DFT+U"
					if hubbard_stamp == hubbard_ops.NO_HUBBARD
					else "omitted with every nonlocal term (--skip-vnl)" if hubbard_setup is None
					else hubbard_in.card.formulation + ", " + hubbard_in.card.projector
					+ "; " + ", ".join(
						f"{sh.element}-{sh.label.lower()} U={sh.U_eV:g} J={sh.J_eV:g} "
						f"B={sh.B_eV:.4g} eV" for sh in hubbard_in.shells)),
			Setting("--with-finite-q", "on" if args.with_finite_q else "off",
					report.flag_source("--with-finite-q"),
					"finite-q sum over states as well" if args.with_finite_q
					else "q = 0 matrix only"),
			Setting("--parallel-transport-out",
					"on" if args.parallel_transport_out is not None else "off",
					report.flag_source("--parallel-transport-out"),
					"parallel-transport gauge; covariant velocity validated before commit"
					if args.parallel_transport_out is not None else "no parallel-transport gauge"),
		))
		_report_run_facts(report, wfn=wfn, sym=sym, meta=meta, pseudos=pseudos,
		                  bispinor=bispinor, nval=nval, ncond=ncond, nband=nband,
		                  nband_eff=nband_eff, head_nbands=head_nbands)

		nk = int(sym.nk_tot)
		nb = int(nband_eff)
		if args.static_gauge_hall_only:
			from gw.qsgw_head import static_gauge_hall_transaction

			psi_G = wfn.load(
				bands=(0, nb), k="full_bz", sharding=band_sphere_spec(),
				bispinor=True, bispinor_lift=resolve_four_current_representation(
					True, bispinor_gw_mode).current_lift)
			geom = SweepGeometry(
				mesh=RUNTIME.mesh, fft_grid=meta.fft_grid,
				ngkmax=int(psi_G.shape[3]), nb=nb, ns=int(psi_G.shape[2]),
				nk=nk, cell_volume=float(wfn.cell_volume))
			with timing.section("static_gauge_uniform_sweep"):
				uniform_gauge = sweep_uniform_current_matrix_elements(
					psi_G, wfn=wfn, band_start=0, band_stop=nb, geom=geom,
					bvec=wfn.bvec, blat=wfn.blat, vnl_setup=vnl_setup,
					gvecs=gtab.gvecs, gmask=gtab.mask,
					box_index=wfn.box_index(k="full_bz"),
					kvecs=np.asarray(gtab.kvecs),
					kinetic_balance_lift=resolve_four_current_representation(
						True, bispinor_gw_mode).current_lift)
			with timing.section("static_gauge_hall_reduce"):
				hall = static_gauge_hall_transaction(
					uniform_gauge, wfn=wfn, sym=sym, band_start=0,
					band_stop=nb, mesh=RUNTIME.mesh)
				sigma_H = np.asarray(jax.block_until_ready(hall.sigma_H))
			if args.static_gauge_hall_out is not None:
				from file_io.static_gauge_head import (
					hall_operator_stamps, write_static_gauge_hall_artifact)
				with timing.section("static_gauge_hall_write"):
					write_static_gauge_hall_artifact(
						args.static_gauge_hall_out, hall, mesh_xy=RUNTIME.mesh,
						operator_stamps=hall_operator_stamps(
							skip_vnl=False, vnl_mode="analytic",
							kinetic_balance_lift=resolve_four_current_representation(
								True, bispinor_gw_mode).current_lift))
			log.debug(
				"STATIC_GAUGE_HALL_TRANSACTION "
				f"producer_id={hall.producer_id} "
				f"operator_fingerprint="
				f"{hall.hamiltonian_config_operator_fingerprint} "
				f"bands=[{hall.band_start},{hall.band_stop}) "
				f"nk_tot={hall.nk_tot} "
				f"sigma_H_raw_bohr^-1="
				f"[{sigma_H[0]:.17e},{sigma_H[1]:.17e},"
				f"{sigma_H[2]:.17e}]",
				extra=record(
					"dipole.static_gauge_hall",
					producer_id=hall.producer_id,
					operator_fingerprint=hall.hamiltonian_config_operator_fingerprint,
					band_start=hall.band_start, band_stop=hall.band_stop,
					nk_tot=hall.nk_tot,
					sigma_H_raw_bohr_inv=[float(v) for v in sigma_H[:3]]))
			run.complete(stages=(
				("uniform-current sweep", "static_gauge_uniform_sweep"),
				("Hall reduction", "static_gauge_hall_reduce"),
				("artifact write", "static_gauge_hall_write"),
			), files=(
				("static-gauge Hall", "written", args.static_gauge_hall_out),
				("wavefunctions", "read", str(wfn_path)),
				("input deck", "read", str(input_path)),
			))
			return 0

		# The eigenvalue each full-BZ k carries (its star parent's row).
		# ΔE is derived from it on read (file_io.dipole).  dipole.h5 keeps
		# the deck's own bands when the sweep runs on the PT outer set.
		band_energies = band_energies_on_full_bz(wfn, sym, head_nbands)

		def _print_debug_blocks(i, p_cart, vNL_cart):
			"""Forensic 4x6 tables under the driver's one debug switch."""
			# Choose up to 6 valence (highest) and up to 4 conduction (lowest) bands
			nelec = int(wfn.nelec)
			v_count = min(6, max(0, nelec))
			c_count = min(4, max(0, nb - nelec))
			if v_count == 0 or c_count == 0:
				debug_print("[DEBUG] Skipping 4x6 debug blocks: insufficient v/c "
							"bands (v_count=", v_count, ", c_count=", c_count, ")")
				return
			v_idx = np.arange(nelec - 1, nelec - v_count - 1, -1, dtype=int)  # descending
			c_idx = np.arange(nelec, nelec + c_count, dtype=int)              # ascending
			p_x = np.asarray(p_cart[0])
			full_x = np.asarray(p_cart[0] + vNL_cart[0])
			mom_block = p_x[np.ix_(c_idx, v_idx)]
			full_block = full_x[np.ix_(c_idx, v_idx)]
			debug_print("\n[DEBUG] 4x6 x-direction momentum block (real):")
			for r in range(mom_block.shape[0]):
				debug_print(' '.join(f"{np.real(mom_block[r, c]):.5f}" for c in range(mom_block.shape[1])))
			debug_print("[DEBUG] 4x6 x-direction momentum block (imag):")
			for r in range(mom_block.shape[0]):
				debug_print(' '.join(f"{np.imag(mom_block[r, c]):.5f}" for c in range(mom_block.shape[1])))
			debug_print("[DEBUG] 4x6 x-direction (p + vNL) block (real):")
			for r in range(full_block.shape[0]):
				debug_print(' '.join(f"{np.real(full_block[r, c]):.5f}" for c in range(full_block.shape[1])))
			debug_print("[DEBUG] 4x6 x-direction (p + vNL) block (imag):")
			for r in range(full_block.shape[0]):
				debug_print(' '.join(f"{np.imag(full_block[r, c]):.5f}" for c in range(full_block.shape[1])))

			# 2x3 grid of 2x2 Frobenius norms from the 4x6 (p+vNL) block, matching parse_vmtxel.py
			if full_block.shape[0] >= 4 and full_block.shape[1] >= 6:
				B00 = full_block[0:2, 0:2]
				B01 = full_block[0:2, 2:4]
				B02 = full_block[0:2, 4:6]
				B10 = full_block[2:4, 0:2]
				B11 = full_block[2:4, 2:4]
				B12 = full_block[2:4, 4:6]
				fn00 = float(np.linalg.norm(B00, ord='fro'))
				fn01 = float(np.linalg.norm(B01, ord='fro'))
				fn02 = float(np.linalg.norm(B02, ord='fro'))
				fn10 = float(np.linalg.norm(B10, ord='fro'))
				fn11 = float(np.linalg.norm(B11, ord='fro'))
				fn12 = float(np.linalg.norm(B12, ord='fro'))
				debug_print("[DEBUG] 2x3 grid of 2x2 Frobenius norms "
							"(|p+vNL|, x-direction):")
				debug_print(f"  {fn00:.5f} {fn01:.5f} {fn02:.5f}")
				debug_print(f"  {fn10:.5f} {fn11:.5f} {fn12:.5f}")

		def _dipole_block(i):
			"""⟨mk|v|nk⟩ at this run's arm, for ONE k — ``(3, nb, nb)`` on device.

			THE LOCAL PLAN, kept for two callers only: ``--vnl-mode=numeric``
			(whose finite difference picks its step from THIS k's median |K|
			on the host, and costs 4–8 extra projector builds per component
			per k) and the ``LORRAX_DEBUG_PRINT`` table, which needs p and p+v_NL
			SEPARATELY — the sweep sums them on the ket and no longer has
			them apart.  The default analytic path is
			``common.mtxel_sweep``; see the sweep below.

			THE MEMORY CONTRACT, and why the default no longer pays it.  ψ
			enters through ``load_kpoint_fftbox_local``, which reads and
			boxes exactly this k: ``nb·nspinor·nx·ny·nz·16`` B, 189 MB on
			MoS₂ 4×4 at 128 bands.  It is dropped when the block returns.
			The sweep forms no box at all — 2(k+G)ψ and ∂V_NL/∂K ψ are
			diagonal in G and a projector sum respectively, so both act on
			the stored G-sphere.
			"""
			wfn_k = load_kpoint_fftbox_local(wfn, meta, i, nb,
			                                 bispinor=bispinor)
			kpoint = jnp.asarray(gtab.kvecs[i], dtype=jnp.float64)
			Gk_crys, g_mask = gtab.at(i)
			# Momentum per component
			p_cart = compute_p_operator_k(
				wfn_k,
				Gk_crys,
				kpoint,
				jnp.asarray(wfn.bdot, dtype=jnp.float64),
				jnp.asarray(wfn.bvec, dtype=jnp.float64),
				float(wfn.blat),
				g_mask=g_mask,
			)  # (3, nb, nb)
			# Nonlocal velocity components via commutator i[r_i, V_NL]
			if args.skip_vnl:
				vNL_cart = np.zeros((3, nb, nb), dtype=np.complex128)
			elif args.vnl_mode == "numeric":
				# The finite-difference validation arm (psp.vnl_ops); physical
				# G rows only set its step.
				vNL_cart = vnl_ops.vnl_velocity_finite_difference(
					lambda k: compute_vnl_matrix_from_setup(
						wfn_k, Gk_crys, k, vnl_setup, g_mask=g_mask),
					kpoint,
					np.asarray(Gk_crys, dtype=float)[np.asarray(g_mask) > 0.0],
					np.asarray(wfn.bvec, dtype=float) * float(wfn.blat),
					h=args.vnl_h, h_rel=args.vnl_h_rel,
					scheme=args.vnl_num_scheme)
			else:
				vNL_cart = compute_vnl_velocity_cart(wfn_k, Gk_crys, kpoint, vnl_setup, g_mask=g_mask)

			# Optional debug: print 4x6 x-direction blocks for selected k index
			if debug and int(i) == int(debug_kindex):
				_print_debug_blocks(i, p_cart, vNL_cart)

			return p_cart + vNL_cart

		# ⟨mk|v|nk⟩: ONE STORED-k scan with THIS k's bands sharded over every process
		# (``common.mtxel_sweep``), replacing the k-partitioned
		# ``gather_k_blocks`` route.  That route took a whole k per rank, so
		# its wall was one full-band k however large P was and it could not
		# use more than ``nk`` ranks at all; the scan makes ``nk`` a trip
		# count and parallel efficiency ``nb_logical/nb_padded``.  Measured
		# on the sibling V_H sweep, b600-class at P=64, worst rank: 4.975 s /
		# 10.83 GiB before, 2.162 s / 8.21 GiB after (jobs 7888877, 7888907);
		# at P = nk it is ~1.45x slower, which is the documented crossover.
		#
		# The analytic q=0 operator is covariant and has equal-k endpoints, so its
		# nonsymmorphic phases cancel.  Sweep only the WFN file wedge, then let the
		# symmetry service apply antiunitary conjugation and the forward polar
		# rotation.  Full-grid wavefunctions remain reserved for the finite-q,
		# uniform-Hall and transport-link paths whose neighbour connectivity truly
		# needs them.  The three Cartesian components ride ONE sweep; p acts on
		# each rank's G slab and V_NL is separable, so only ψ crosses the mesh.
		stages.begin(1, "q = 0 velocity matrix", name="dipole.velocity")
		pt_path = None
		pt_capture = CapturedBlock()
		debug_kindex = min(1, max(0, nk - 1))
		dipole_progress = LoopProgress(
			1, title="q=0 velocity matrix construction",
			item_name="distributed band-matrix sweep")
		dipole_progress.start()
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
		already_written = False
		velocity = None
		if args.vnl_mode == "numeric":
			with timing.section("dipole_sweep"):
				# The validation arm: replicated on the host of every rank,
				# which SlabIO writes from one canonical copy.
				velocity = gather_k_blocks(nk, _dipole_block,
				                           item_shape=(3, nb, nb),
				                           label="dipole", owner_only=False)
		else:
			# Every rank runs the debug block: its jit goes through compile
			# agreement, so a rank-0-only call hangs P > 1 (INVARIANTS 21).
			# debug_print already writes on rank 0 only.
			if debug:
				_dipole_block(debug_kindex)     # the table, nothing else
			velocity, pt_path, already_written = _run_analytic_q0_stage(
				args, out_path=out_path, wfn=wfn, sym=sym, meta=meta,
				mesh=RUNTIME.mesh, nb=nb, head_nbands=head_nbands,
				dipole_nb_rows=dipole_nb_rows, pt_sweep_bands=pt_sweep_bands,
				pt_head_bands=pt_head_bands, bispinor=bispinor,
				vnl_setup=vnl_setup, hubbard_setup=hubbard_setup,
				hubbard_stamp=hubbard_stamp, wfn_path=wfn_path,
				band_energies=band_energies, dipole_attrs=dipole_attrs,
				params=params, pt_capture=pt_capture)
		dipole_progress.step()
		dipole_progress.finish()
		pt_text = _parallel_transport_outcome(args, pt_path, pt_capture)
		stages.result(f"<mk|v|nk> on bands {band_range(0, nb)}, {nk} k")

		# Optional: finite-q matrix elements for the SOS chi head/wing/S/w pipeline.
		finite_q = finite_q_text = None
		if args.with_finite_q:
			stages.begin(2, "Finite-q matrix elements", name="dipole.finite_q")
			log.info("\nComputing finite-q matrix elements (SOS pipeline)...")
			# The stored (reduced-BZ) q: sym.kq_map has one column per stored k.
			iq_list = finite_q_iq_list(args.iq_list, int(sym.nk_red))
			with timing.section("finite_q"):
				(rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq,
				 kminq_idx_kq, n_occ_eff, v_lo, c_hi) = compute_finite_q_mtxels(
					wfn, sym, meta, vnl_setup, gtab,
					nb=nb,
					bispinor=bispinor,
					iq_list=iq_list,
					nv_block=int(nval),
					nc_block=int(ncond),
					hubbard=hubbard_setup,
					progress_fn=report.progress,
					diagnostic_fn=debug_print if debug else None,
				)
			finite_q = finite_q_payload(
				rho_cvkq=rho_cvkq, v_cvkq=v_cvkq, kminq_idx=kminq_idx_kq,
				iq_list=iq_list, n_occ=n_occ_eff, v_lo=v_lo, c_hi=c_hi,
				alpha_cvkq=alpha_cvkq, ward_residual_cvkq=ward_residual_cvkq)
			del rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq, kminq_idx_kq
			finite_q_text = (f"{len(iq_list)} q points (of {int(sym.nk_red)} stored), "
			                 f"valence {band_range(v_lo, n_occ_eff)}, "
			                 f"conduction {band_range(n_occ_eff, c_hi)}")
			stages.result("rho, v and alpha on " + finite_q_text)

		stages.begin(stages.total, "Dipole artifact write", name="dipole.write")

		if not already_written:
			with timing.section("write_h5"):
				write_dipole(
					out_path, velocity, band_energies, mesh=RUNTIME.mesh,
					attrs=dipole_attrs, finite_q=finite_q,
					nb_rows=dipole_nb_rows)
		del velocity, finite_q
		_report_results(report, stages, args=args, out_path=out_path,
		                bands=band_range(0, head_nbands), nk=nk, operator=_operator,
		                hubbard_setup=hubbard_setup, vnl_setup=vnl_setup,
		                finite_q=finite_q_text, parallel_transport=pt_text)
		file_rows = [("dipole matrices", "written", str(out_path))]
		if pt_path is not None:
			file_rows.append(("parallel-transport", "written", str(pt_path)))
		file_rows.append(("wavefunctions", "read", str(wfn_path)))
		file_rows.extend(pseudopotential_file_rows(
			pseudos, fallback=searched[-1] if searched else ""))
		file_rows.append(("input deck", "read", str(input_path)))
		run.complete(files=file_rows)
		return 0


if __name__ == '__main__':
    from runtime import run_main_and_finalize
    run_main_and_finalize(main)
