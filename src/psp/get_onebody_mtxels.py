#!/usr/bin/env python3
"""Unified single-pass one-body preprocessing: ``onebody.h5``.

Builds ``/kin_ion``, ``/dipole``, ``/parallel_transport``, and optional
``/hall`` into ONE ``onebody.h5`` container in a single pass over ``WFN.h5``
and pseudopotentials:

* Opens ``WfnLoader`` + ``sym`` ONCE (or reuses caller's ``wfn``/``sym`` when
  invoked in-process from ``gw.gw_jax``).
* Loads UPFs ONCE via rank-0 scan + broadcast
  (:func:`psp.pseudos.load_pseudopotentials_agreed`), runs
  ``validate_operator_inputs`` ONCE, resolves DFT+U Hubbard ONCE, builds
  ``vnl_setup`` ONCE, and builds ``V_loc_r`` ONCE.
* Reads star-wedge ``psi_G`` from ``WFN.h5`` ONCE (monolithic or k-tiled),
  slicing ``psi_kin = slice_band_sphere(psi_G, nb_kin, mesh)`` on device when
  ``nb_kin < nb_head`` so ``V_loc`` 3D FFTs run ONLY on ``[0, nb_kin)``.
* Writes ``/kin_ion``, ``/dipole``, optional ``/hall``, ``/parallel_transport``
  velocity stage, and root ``onebody_*`` provenance attrs through ONE
  ``SlabIO(out_path, mode="w", mesh=mesh)`` + ``.scoped(...)``.
* Completes ``/parallel_transport`` in ``mode="a"`` (``group="parallel_transport"``)
  with rollback safety: if a defaulted PT link/validation stage raises
  ``ValueError``, marks ``/parallel_transport`` incomplete (``complete = 0``),
  removes ``"parallel_transport"`` from root ``onebody_components``, and leaves
  ``/kin_ion`` and ``/dipole`` committed and readable.

Usage:
  python -m psp.get_onebody_mtxels -i lorrax.in -o onebody.h5
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Sequence, TYPE_CHECKING


def build_parser() -> argparse.ArgumentParser:
    """CLI argument parser kept above runtime import for fast ``--help``."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Unified single-pass one-body preprocessing (kin_ion + dipole + parallel_transport -> onebody.h5)",
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input deck (lorrax.in TOML or legacy [cohsex] INI)",
    )
    parser.add_argument(
        "-o", "--output", "--out",
        dest="output",
        default=None,
        help="Output HDF5 file (default: onebody.h5 beside input deck)",
    )
    parser.add_argument(
        "--components",
        default="kin_ion,dipole,parallel_transport",
        help="Comma-separated components to build from {kin_ion,dipole,parallel_transport,hall} "
             "(default: kin_ion,dipole,parallel_transport)",
    )
    parser.add_argument(
        "--with-hall",
        action="store_true",
        help="Also compute and store the static-gauge Hall pseudovector under /hall (requires bispinor=true)",
    )
    parser.add_argument(
        "--with-finite-q",
        action="store_true",
        help="Also compute finite-q SOS matrix elements under /dipole/finite_q",
    )
    parser.add_argument(
        "--iq-list",
        type=int,
        nargs="+",
        default=None,
        help="Reduced-BZ q-indices for --with-finite-q (default: every stored q)",
    )
    parser.add_argument(
        "--skip-vnl",
        action="store_true",
        help="Omit i[V_NL, r] from the dipole velocity (write p̂ only; drops defaulted parallel_transport)",
    )
    parser.add_argument(
        "--dipole-band-rows",
        type=int,
        default=0,
        help="Optional cap on leading band rows written to /dipole/dipole_cart (0 = full square)",
    )
    parser.add_argument(
        "--parallel-transport-bands", "--pt-bands",
        dest="pt_bands",
        type=int,
        default=0,
        help="Band count for /parallel_transport (0 = automatic outer/protected rule)",
    )
    parser.add_argument(
        "--parallel-transport-velocity-only",
        action="store_true",
        help="Write only the exact DFT velocity stage of /parallel_transport (skip links/connection)",
    )
    parser.add_argument(
        "--parallel-transport-rcond",
        type=float,
        default=1.0e-10,
        help="Relative singular-value cutoff for polar factor (default: 1e-10)",
    )
    parser.add_argument(
        "--parallel-transport-validation-atol",
        type=float,
        default=5.0e-4,
        help="Diagnostic absolute tolerance for covariant velocity check (default: 5e-4)",
    )
    parser.add_argument(
        "--parallel-transport-validation-rtol",
        type=float,
        default=5.0e-3,
        help="Diagnostic relative tolerance for covariant velocity check (default: 5e-3)",
    )
    parser.add_argument(
        "--sys-dim", "--sys_dim",
        dest="sys_dim",
        type=int,
        default=None,
        help="Confirm the DFT boundary dimensionality (0, 2, or 3)",
    )
    parser.add_argument(
        "--pseudo-dir", "--pseudo_dir",
        dest="pseudo_dir",
        default=None,
        help="Directory containing *.upf files (default: input deck directory, then ../qe/scf, ../qe/nscf)",
    )
    parser.add_argument(
        "--report-file",
        default=None,
        help="Human-readable report (default: onebody.out beside output)",
    )
    return parser


build_argparser = build_parser


if __name__ == "__main__":
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())


from runtime import debug_print, initialize_communicator_stack  # noqa: E402
from common import timing  # noqa: E402
from common.log import get_logger, message, record  # noqa: E402
from runtime.run_session import RunSession  # noqa: E402

log = get_logger(__name__)

RUNTIME = None
_DEPS_LOADED = False
_DIPOLE_Q0_OPERATOR_SCHEME = "lorrax.dipole_q0.exact_reduced_origin/v1"

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jax = jnp = Meta = IBZRows = WfnLoader = _LAZY
    KStarMap = apply_band_matrix_symmetry = star_broadcast = _LAZY
    star_tables_of = star_wedge_rows = star_wedge_tables = unfold_vector = _LAZY
    process_rank_world = CapturedBlock = PreprocessingProductionReport = _LAZY
    StageSequence = degeneracy_check_text = kv_block_lines = _LAZY
    parallel_transport_text = emit_file_written = emit_milestone = _LAZY
    GATE_RE = symmetry_inline_text = band_range = pseudopotential_file_rows = _LAZY
    Operator = SweepGeometry = axis_window_operator = collapsed_position_operator = _LAZY
    dipole_operator = kinetic_operator = _LAZY
    lift_band_sphere_to_4spinor = local_potential_operator = slice_band_matrix = slice_band_sphere = _LAZY
    sum_operators = sweep_matrix_elements = sweep_uniform_current_matrix_elements = _LAZY
    vnl_and_velocity_separable = vnl_operator = vnl_velocity_operator = _LAZY
    COLLAPSED_CUT_DENSITY_MAX = COLLAPSED_CUT_PROBE_GAP_FRACTION = _LAZY
    WFN_FINGERPRINT_SCHEME = collapsed_axes = collapsed_axis_vacuum_gap = _LAZY
    undersampled_link_axes = wfn_fingerprint = wfn_fingerprint_collective = _LAZY
    band_sphere_spec = resolve_four_current_representation = _LAZY
    ONEBODY_COMPONENTS = ONEBODY_FILENAME = ONEBODY_FORMAT_VERSION = ONEBODY_SCHEMA = _LAZY
    invalidate_onebody_cache = open_onebody_group = SlabIO = DIPOLE_BASIS_ATTR = DipoleSlabWriter = _LAZY
    band_energies_on_full_bz = band_energies_on_ibz = dipole_star_tables = _LAZY
    finite_q_payload = unfold_dipole_polar_sharded = wfn_psi_basis = write_dipole = _LAZY
    IRR_IDX_DATASET = K_STORAGE_ATTR = K_STORAGE_IBZ = K_STORAGE_VERSION = _LAZY
    K_STORAGE_VERSION_ATTR = N_SYM_SPATIAL_ATTR = SYM_IDX_DATASET = _LAZY
    queue_star_kpoints = star_wedge_kpoints = write_kin_ion = _LAZY
    COLLAPSED_POSITION_DATASET = CONNECTION_CART_DATASET = CONNECTION_REDUCED_DATASET = ENERGIES_DATASET = _LAZY
    HUBBARD_PROVENANCE_ATTR = OCCUPATIONS_DATASET = SCHEMA_VERSION = _LAZY
    VELOCITY_DFT_DATASET = VELOCITY_KINETIC_DATASET = _LAZY
    complete_parallel_transport = hermitianize_band_face = link_symmetry_reduction_applies = _LAZY
    pt_collapsed_position_rot_tables = publish_dft_velocity = wfn_link_stencil = dft_sys_dim = _LAZY
    BispinorGWMode = LorraxConfig = coerce_bispinor_gw_mode = read_cohsex_input = _LAZY
    load_pseudopotentials_agreed = symbol_to_Z = upf_input_note = _LAZY
    padded_gvectors = validate_operator_inputs = vnl_ops = hubbard_ops = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax
    import jax.numpy as jnp
    from common import Meta
    from wfn_loader import IBZRows, WfnLoader
    from symmetry_maps import (
        KStarMap,
        apply_band_matrix_symmetry,
        star_broadcast,
        star_tables_of,
        star_wedge_rows,
        star_wedge_tables,
        unfold_vector,
    )
    from common.collectives import process_rank_world
    from common.preprocessing_output import (
        CapturedBlock,
        PreprocessingProductionReport,
        StageSequence,
        degeneracy_check_text,
        kv_block_lines,
        parallel_transport_text,
    )
    from common.production_report import emit_file_written, emit_milestone
    from common.report_blocks import GATE_RE, symmetry_inline_text
    from common.scientific_output import band_range, pseudopotential_file_rows
    from common.mtxel_sweep import (
        Operator,
        SweepGeometry,
        axis_window_operator,
        collapsed_position_operator,
        dipole_operator,
        kinetic_operator,
        lift_band_sphere_to_4spinor,
        local_potential_operator,
        slice_band_matrix,
        slice_band_sphere,
        sum_operators,
        sweep_matrix_elements,
        sweep_uniform_current_matrix_elements,
        vnl_and_velocity_separable,
        vnl_operator,
        vnl_velocity_operator,
    )
    from common.parallel_transport import (
        COLLAPSED_CUT_DENSITY_MAX,
        COLLAPSED_CUT_PROBE_GAP_FRACTION,
        WFN_FINGERPRINT_SCHEME,
        collapsed_axes,
        collapsed_axis_vacuum_gap,
        undersampled_link_axes,
        wfn_fingerprint,
        wfn_fingerprint_collective,
    )
    from common.wfn_layout import band_sphere_spec
    from common.four_current_model import resolve_four_current_representation
    from file_io.onebody import (
        ONEBODY_COMPONENTS,
        ONEBODY_FILENAME,
        ONEBODY_FORMAT_VERSION,
        ONEBODY_SCHEMA,
        invalidate_onebody_cache,
        open_onebody_group,
    )
    from file_io.slab_io import SlabIO
    from file_io.dipole import (
        DIPOLE_BASIS_ATTR,
        DipoleSlabWriter,
        band_energies_on_full_bz,
        band_energies_on_ibz,
        dipole_star_tables,
        finite_q_payload,
        unfold_dipole_polar_sharded,
        wfn_psi_basis,
        write_dipole,
    )
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
        queue_star_kpoints,
        star_wedge_kpoints,
        write_kin_ion,
    )
    from file_io.parallel_transport import (
        COLLAPSED_POSITION_DATASET,
        CONNECTION_CART_DATASET,
        CONNECTION_REDUCED_DATASET,
        ENERGIES_DATASET,
        HUBBARD_PROVENANCE_ATTR,
        OCCUPATIONS_DATASET,
        SCHEMA_VERSION,
        VELOCITY_DFT_DATASET,
        VELOCITY_KINETIC_DATASET,
        complete_parallel_transport,
        hermitianize_band_face,
        link_symmetry_reduction_applies,
        pt_collapsed_position_rot_tables,
        publish_dft_velocity,
        wfn_link_stencil,
    )
    from file_io.qe_save_reader import dft_sys_dim
    from gw.gw_config import (
        BispinorGWMode,
        LorraxConfig,
        coerce_bispinor_gw_mode,
        read_lorrax_input as read_cohsex_input,
    )
    from psp.pseudos import load_pseudopotentials_agreed, symbol_to_Z, upf_input_note
    from psp.dft_operators import padded_gvectors
    from psp.operator_checks import validate_operator_inputs
    import psp.vnl_ops as vnl_ops
    import psp.hubbard_ops as hubbard_ops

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


@dataclass(frozen=True)
class OnebodyBuildReceipt:
    """Structured summary returned by :func:`run_onebody_in_process`."""

    out_path: str
    components_requested: tuple[str, ...]
    components_written: tuple[str, ...]
    wfn_path: str
    wfn_fingerprint: str
    nb_kin: int
    nb_head: int
    nb_pt: int
    nk_irr: int
    nk_full: int
    pt_dropped_reason: str | None = None
    degeneracy_check: dict | None = None
    sigma_H: tuple[float, float, float] | None = None
    size_bytes: int | None = None
    streamed: bool = False
    k_tile: int | None = None
    elapsed_s: float = 0.0


def _read_git_head_short(start_dir: str, *, short_len: int = 9) -> str:
    """Resolve short HEAD commit directly from ``.git`` files (zero fork)."""
    cur = os.path.abspath(start_dir)
    dot_git = None
    while True:
        cand = os.path.join(cur, ".git")
        if os.path.exists(cand):
            dot_git = cand
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return "unknown:not-a-git-checkout"
        cur = parent
    if os.path.isdir(dot_git):
        git_dir = common_dir = dot_git
    else:
        with open(dot_git, "r", encoding="utf-8") as fh:
            first = fh.readline().strip()
        if not first.startswith("gitdir:"):
            return "unknown:not-a-git-checkout"
        git_dir = os.path.normpath(os.path.join(os.path.dirname(dot_git), first[7:].strip()))
        cfile = os.path.join(git_dir, "commondir")
        if os.path.isfile(cfile):
            with open(cfile, "r", encoding="utf-8") as fh:
                common_dir = os.path.normpath(os.path.join(git_dir, fh.readline().strip()))
        else:
            common_dir = git_dir
    hpath = os.path.join(git_dir, "HEAD")
    if not os.path.isfile(hpath):
        return "unknown:missing-head"
    with open(hpath, "r", encoding="utf-8") as fh:
        head = fh.readline().strip()
    sha = None
    if head.startswith("ref:"):
        ref = head[4:].strip()
        for base in (git_dir, common_dir):
            rpath = os.path.join(base, *ref.split("/"))
            if os.path.isfile(rpath):
                with open(rpath, "r", encoding="utf-8") as fh:
                    sha = fh.readline().strip()
                break
        if sha is None:
            packed = os.path.join(common_dir, "packed-refs")
            if os.path.isfile(packed):
                with open(packed, "r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s or s.startswith("#") or s.startswith("^"):
                            continue
                        parts = s.split(None, 1)
                        if len(parts) == 2 and parts[1] == ref:
                            sha = parts[0]
                            break
    else:
        sha = head
    if not sha or len(sha) < 7:
        return "unknown:unresolved-head"
    try:
        int(sha, 16)
    except ValueError:
        return "unknown:invalid-head"
    return sha[:short_len]


def _generator_commit() -> str:
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return _read_git_head_short(src)
    except Exception as exc:  # noqa: BLE001
        return f"unknown:{type(exc).__name__}"


def _parse_components(
    components: str | Sequence[str] | None,
    *,
    with_hall: bool = False,
) -> tuple[str, ...]:
    _load_deps()
    if components is None:
        raw = ["kin_ion", "dipole", "parallel_transport"]
    elif isinstance(components, str):
        raw = [c.strip().lower() for c in components.split(",") if c.strip()]
    else:
        raw = [str(c).strip().lower() for c in components if str(c).strip()]
    if with_hall and "hall" not in raw:
        raw.append("hall")
    unknown = [c for c in raw if c not in ONEBODY_COMPONENTS]
    if unknown:
        raise ValueError(
            f"Unknown onebody component(s) {unknown}; valid components are {ONEBODY_COMPONENTS}"
        )
    if not raw:
        raise ValueError(
            f"At least one onebody component must be requested from {ONEBODY_COMPONENTS}"
        )
    req_set = set(raw)
    return tuple(c for c in ONEBODY_COMPONENTS if c in req_set)


def _wedge_spec(wfn, sym):
    """Return ``(k_spec, star, wedge_labels)`` for the shared star wedge."""
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        return "full_bz", None, None
    _, _, nss = star_tables_of(sym)
    star = KStarMap.from_sym(sym, nss)
    rows = np.asarray(star.labels, dtype=np.int32)
    n_red = int(wfn.nkpts)
    if int(rows.size) == n_red and np.array_equal(rows, np.arange(n_red)):
        return "ibz", star, rows
    return IBZRows(tuple(int(r) for r in rows)), star, rows


def _kinetic_and_momentum_operator(geom, *, bdot, bvec, blat):
    """Packed 4-component ``diag_g`` operator: slot 0 = ``T_G``, slots 1..3 = ``2(k+G)_cart``."""
    from psp.dft_scalars import kinetic_diagonal

    bdot_j = jnp.asarray(np.asarray(bdot, dtype=np.float64), dtype=jnp.float64)
    B_j = jnp.asarray(np.asarray(bvec, dtype=np.float64) * float(blat), dtype=jnp.float64)

    def diag_tp(gvec, gmask, kvec, bdot_c, B_c):
        T_G = kinetic_diagonal(gvec, kvec, bdot_c, g_mask=gmask)
        K_cart = (gvec.astype(jnp.float64) + kvec[None, :]) @ B_c
        p_G = (2.0 * K_cart) * gmask[:, None]
        return jnp.concatenate((T_G[:, None], p_G), axis=-1)

    return Operator(
        diag_g=diag_tp,
        post=1.0,
        ncomp=4,
        consts=(bdot_j, B_j),
        key=("kinetic_and_momentum", geom.ngkmax, geom.ns, float(blat)),
    )


def _q0_dipole_ops(geom, *, wfn, vnl_setup, hubbard_setup, skip_vnl: bool, want_kinetic: bool):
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


def _unfold_polar_vector(sym, x, *, star):
    if star is None:
        return x
    return unfold_vector(
        sym, x, wedge="ibz_star", axial=False, time_odd=True, component_axis=-3,
    )


def _unfold_polar_slice(sym, data_ibz_slice, ibz_indices):
    irr, sidx, nss = star_tables_of(sym)
    ibz_arr = np.asarray(ibz_indices, dtype=np.int32).reshape(-1)
    full_rows = np.flatnonzero(np.isin(irr, ibz_arr)).astype(np.int32)
    if full_rows.size == 0:
        return full_rows, None
    out = star_broadcast(
        data_ibz_slice, irr[full_rows], sidx[full_rows], nss,
        irr_labels=ibz_arr, trs_reference="ibz_slab",
    )
    rotations = np.asarray(
        sym.cartesian_action(sidx[full_rows], axial=False, time_odd=True),
        dtype=np.float64,
    )
    unfolded = apply_band_matrix_symmetry(
        out, component_mix=rotations, component_axis=-3,
    )
    return full_rows, unfolded


def _contiguous_k_runs(full_rows: np.ndarray) -> list[tuple[int, int, int]]:
    rows = np.asarray(full_rows, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [rows.size]))
    return [(int(s), int(e), int(rows[s])) for s, e in zip(starts, stops)]


def _should_stream_onebody(
    n_wedge: int,
    nk_full: int,
    nb_max: int,
    nb_head: int,
    ns: int,
    ngkmax: int,
    n_ranks: int,
    budget_bytes: float,
    *,
    nb_rows: int,
    want_kin_ion: bool,
    nb_kin: int,
    want_dipole: bool,
    pt_active: bool,
    nb_pt: int,
    has_collapsed_axis: bool,
    with_finite_q: bool,
) -> bool:
    del nk_full
    if with_finite_q or int(n_wedge) <= 1 or float(budget_bytes) <= 0.0:
        return False
    P_ = max(1, int(n_ranks))
    psi_bytes = float(n_wedge) * float(nb_max) * float(ns) * float(ngkmax) * 16.0 / P_
    dip_bytes = (
        float(n_wedge) * 3.0 * float(nb_rows) * float(nb_head) * 16.0 / P_
        if want_dipole else 0.0
    )
    kin_bytes = (
        float(n_wedge) * float(nb_kin) * float(nb_kin) * 16.0 / P_
        if want_kin_ion else 0.0
    )
    # PT tensors are stored on the IBZ star wedge (and velocity_dft_cart is
    # delegated to /dipole/dipole_cart when /dipole covers nb_pt).
    pt_blocks = (1.0 if want_dipole and nb_pt <= nb_head else 2.0) + (
        1.0 if has_collapsed_axis else 0.0
    )
    pt_bytes = (
        pt_blocks * float(n_wedge) * 3.0 * float(nb_pt) * float(nb_pt) * 16.0 / P_
        if pt_active else 0.0
    )
    return (psi_bytes + dip_bytes + kin_bytes + pt_bytes) > (0.25 * float(budget_bytes))


def _onebody_k_tile(
    n_wedge: int,
    nb_max: int,
    nb_head: int,
    ns: int,
    ngkmax: int,
    n_ranks: int,
    budget_bytes: float,
    *,
    max_star_size: int = 1,
    nb_rows: int,
) -> int:
    del max_star_size
    peak_cap = 16 * (1 << 30)
    P_ = max(1, int(n_ranks))
    psi_per_k = float(nb_max) * float(ns) * float(ngkmax) * 16.0 / P_
    # IBZ storage writes directly on the star wedge (zero full-BZ unfold per tile);
    # factor 3 covers double-buffered async write overlap + fused 4-component sweep.
    hv_per_k = 3.0 * float(nb_rows) * float(nb_head) * 16.0 / P_
    per_ibz_k = psi_per_k + 3.0 * hv_per_k
    cap = float(peak_cap)
    if float(budget_bytes) > 0.0:
        cap = min(cap, 0.25 * float(budget_bytes))
    return max(1, min(int(n_wedge), int(cap // max(per_ibz_k, 1.0))))


def _kin_ion_attrs(
    *, input_path: Path, wfn, wfn_path: Path, sym, meta, nb_kin: int,
    nk_irr: int, sys_dim: int, truncation_2d: bool, pseudos: dict,
    nval: int, ncond: int, nband: int, bispinor: bool, vnl_setup, rank: int,
    wfn_fp: str | None = None,
) -> dict:
    return {
        "description": "T + V_loc + V_NL matrix elements",
        "nk": int(sym.nk_tot),
        "nb": int(nb_kin),
        "sys_dim": int(sys_dim),
        "truncation_2d": bool(truncation_2d),
        "pseudopotentials": str(list(pseudos.keys())),
        "input_file": input_path.name,
        "wfn_file": wfn_path.name,
        "nval": int(nval),
        "ncond": int(ncond),
        "nband_input": int(nband),
        "nelec_bands": int(wfn.nelec),
        "bispinor": bool(bispinor),
        "nspinor": int(wfn.nspinor),
        "soc": bool(vnl_setup.soc) if vnl_setup is not None else False,
        "soc_provenance": (
            vnl_setup.soc_provenance if vnl_setup is not None else "no projector setup"
        ),
        "fft_grid": np.asarray(meta.fft_grid, dtype=np.int32),
        "ngkmax": int(wfn.ngkmax),
        "wfn_fingerprint": (str(wfn_fp) if wfn_fp is not None else wfn_fingerprint(wfn)),
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "generator_commit": _generator_commit() if rank == 0 else "",
        "nrk": int(nk_irr),
        "k_set_computed": "ibz",
    }


def _dipole_attrs(
    *, wfn, wfn_path: Path, sym, nval: int, ncond: int, nband: int,
    nb_head: int, bispinor: bool, skip_vnl: bool, vnl_setup,
    hubbard_setup, hubbard_stamp: str, wfn_fp: str | None = None,
) -> dict:
    arm = "p + i[V_NL, r] = i[H, r]"
    note = (
        "dipole_cart[3,x,y] = p_i (V_NL skipped, --skip-vnl); "
        if skip_vnl
        else f"dipole_cart[3,x,y] = {arm}"
             + ("" if hubbard_setup is None else " + i[V_U, r] (prov_hubbard)")
             + "; "
    )
    note += "band_energies[k,b] = E_b(k); deltaE = E_b - E_b' derived on read"
    return {
        "nbands": int(wfn.nbands),
        "nk": int(sym.nk_tot),
        "skip_vnl": bool(skip_vnl),
        "note": note,
        DIPOLE_BASIS_ATTR: wfn_psi_basis(wfn_path),
        "prov_wfn_sha256": (str(wfn_fp) if wfn_fp is not None else wfn_fingerprint(wfn)),
        "prov_wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "prov_wfn_file": str(wfn_path),
        "prov_nval": int(nval),
        "prov_ncond": int(ncond),
        "prov_nband": int(nband),
        "prov_nb_written": int(nb_head),
        "prov_bispinor": bool(bispinor),
        "prov_skip_vnl": bool(skip_vnl),
        "prov_vnl_mode": "analytic",
        "prov_hubbard": str(hubbard_stamp),
        "prov_q0_operator_scheme": _DIPOLE_Q0_OPERATOR_SCHEME,
        "prov_nspinor": int(wfn.nspinor),
        "prov_soc": bool(vnl_setup.soc) if vnl_setup is not None else False,
    }


def _build_onebody_root_attrs(
    *,
    root_components: tuple[str, ...],
    wfn_fp: str,
    wfn_name: str,
    input_name: str,
    nk_full: int,
    n_wedge: int,
    nb_kin: int,
    nb_head: int,
    nb_pt: int,
    active_wfn,
    mesh,
    rank: int,
) -> dict:
    """Single source of truth for ``onebody.h5`` root metadata (streamed + monolithic)."""
    from file_io.hybrid_metadata import (
        WFN_ATTR_DFT_FUNCTIONAL,
        WFN_ATTR_EXX_FRACTION,
        WFN_ATTR_SCREENING_PARAMETER,
        resolve_wfn_hybrid_metadata,
    )

    attrs = {
        "onebody_format_version": np.int32(ONEBODY_FORMAT_VERSION),
        "onebody_schema": ONEBODY_SCHEMA,
        "onebody_components": ",".join(root_components),
        "wfn_fingerprint": wfn_fp,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_file": wfn_name,
        "input_file": input_name,
        "nk": np.int32(nk_full),
        "nrk": np.int32(n_wedge),
        "nb_kin": np.int32(nb_kin),
        "nb_head": np.int32(nb_head),
        "nb_pt": np.int32(nb_pt),
        "generator_commit": _generator_commit() if rank == 0 else "",
    }
    hyb = resolve_wfn_hybrid_metadata(active_wfn, mesh=mesh, warn=False)
    if hyb.is_hybrid:
        attrs[WFN_ATTR_DFT_FUNCTIONAL] = hyb.dft_functional
        attrs[WFN_ATTR_EXX_FRACTION] = np.float64(hyb.exx_fraction)
        attrs[WFN_ATTR_SCREENING_PARAMETER] = np.float64(hyb.screening_parameter)
    return attrs


def _pt_stream_prepare(
    pt_io, *, wfn, sym, nb_pt: int, effective_nspinor: int, bispinor: bool,
    wfn_path: Path, wfn_fp: str, vnl_included: bool, rcond: float,
    hubbard_provenance: str | None,
    pt_star=None,
    velocity_dft_from_dipole: bool = False,
    write_berry_connection: bool = False,
    has_collapsed: bool = False,
    rot_pos_k=None,
) -> None:
    """Create compact IBZ PT datasets and queue metadata attrs on ``io.scoped('parallel_transport')``."""
    from common.parallel_transport import link_stencil_orders

    nk = int(sym.nk_tot)
    ibz_store = pt_star is not None
    nk_store = int(pt_star.nk_ibz) if ibz_store else nk
    k_storage_label = "ibz" if ibz_store else "full_bz"
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn, nbands=nb_pt)
    stencil = None if undersampled_link_axes(kgrid) else wfn_link_stencil(wfn)
    orders = None if undersampled_link_axes(kgrid) else link_stencil_orders(kgrid)
    irr = np.asarray(sym.irr_idx_k, dtype=np.int64)
    energies = np.asarray(wfn.energies, dtype=np.float64)
    occupations = np.asarray(wfn.occs, dtype=np.float64)
    if energies.ndim == 3:
        energies = energies[0]
    if occupations.ndim == 3:
        occupations = occupations[0]
    en_full = np.asarray(energies[irr, :nb_pt], dtype=np.float64)
    occ_full = np.asarray(occupations[irr, :nb_pt], dtype=np.float64)
    reciprocal = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)

    if not velocity_dft_from_dipole:
        pt_io.create_dataset(
            VELOCITY_DFT_DATASET, shape=(3, nk_store, nb_pt, nb_pt), dtype=np.complex128,
            attrs={
                "k_storage": k_storage_label, "components": "Cartesian",
                "band_layout": "P(None,None,x,y)", "units": "WFN velocity convention",
                "manifold": "bands [band_start, band_stop)",
            },
        )
    pt_io.create_dataset(
        VELOCITY_KINETIC_DATASET, shape=(3, nk_store, nb_pt, nb_pt), dtype=np.complex128,
        attrs={
            "k_storage": k_storage_label, "components": "Cartesian",
            "band_layout": "P(None,None,x,y)", "units": "WFN velocity convention",
            "operator": "p alone (no V_NL, no V_U)",
        },
    )
    if has_collapsed:
        pos_nk_store = nk_store if (ibz_store and rot_pos_k is not None) else nk
        pt_io.create_dataset(
            COLLAPSED_POSITION_DATASET, shape=(3, pos_nk_store, nb_pt, nb_pt), dtype=np.complex128,
            attrs={
                "k_storage": ("ibz" if (ibz_store and rot_pos_k is not None) else "full_bz"),
                "components": "reduced reciprocal coordinates: Z_a = <m| b_a . r |n> = 2 pi <m| f_a |n>",
                "band_layout": "P(None,None,x,y)",
                "hermitian": True,
                "nonzero_axes": "collapsed (one-point) axes only",
            },
        )
    if write_berry_connection:
        pt_io.create_dataset(
            CONNECTION_REDUCED_DATASET, shape=(3, nk, nb_pt, nb_pt), dtype=np.complex128,
            attrs={
                "k_storage": "full_bz", "components": "reduced reciprocal coordinates",
                "band_layout": "P(None,None,x,y)", "hermitian": True,
            },
        )
        pt_io.create_dataset(
            CONNECTION_CART_DATASET, shape=(3, nk, nb_pt, nb_pt), dtype=np.complex128,
            attrs={
                "k_storage": "full_bz", "components": "Cartesian",
                "band_layout": "P(None,None,x,y)", "hermitian": True,
                "conversion": "A_cart = B^{-T} A_reduced",
            },
        )
    pt_io.write_attr(
        "velocity_dft_from_dipole", np.int32(1 if velocity_dft_from_dipole else 0),
    )
    pt_io.write_attr("pt_k_storage_ibz", np.int32(1 if ibz_store else 0))
    pt_io.write_attr(
        "pt_pos_k_storage_ibz",
        np.int32(1 if (has_collapsed and ibz_store and rot_pos_k is not None) else 0),
    )
    if ibz_store:
        pt_io.write_attr("pt_nrk", np.int32(nk_store))
        pt_io.write_attr(
            "pt_star_irr_idx_k",
            np.ascontiguousarray(pt_star.irr_idx_k, dtype=np.int32),
        )
        pt_io.write_attr(
            "pt_star_is_anti_k",
            np.ascontiguousarray(pt_star.is_anti_k, dtype=np.int32),
        )
        pt_io.write_attr(
            "pt_star_rot_cart_k",
            np.ascontiguousarray(pt_star.rot_cart_k, dtype=np.float64),
        )
    if has_collapsed and ibz_store and rot_pos_k is not None:
        pt_io.write_attr(
            "pt_star_rot_pos_k",
            np.ascontiguousarray(rot_pos_k, dtype=np.float64),
        )
    if orders is not None:
        pt_io.write_attr("link_stencil_orders", np.asarray(orders, dtype=np.int32))
    if stencil is not None:
        pt_io.write_attr("link_stencil_step_orders", np.asarray(stencil.orders, dtype=np.int32))
        pt_io.write_attr("link_stencil_coefficients", stencil.coefficients)
    pt_io.write_attr(
        "collapsed_axis_flags",
        np.asarray([int(n == 1) for n in kgrid], dtype=np.int32),
    )
    pt_io.write_attr("collapsed_axis_center_frac", np.full(3, np.nan, dtype=np.float64))
    pt_io.write_attr(ENERGIES_DATASET, en_full)
    pt_io.write_attr(OCCUPATIONS_DATASET, occ_full)
    pt_io.write_attr("schema_version", np.int32(SCHEMA_VERSION))
    pt_io.write_attr("band_start", np.int32(0))
    pt_io.write_attr("band_stop", np.int32(nb_pt))
    pt_io.write_attr("spin_channel", np.int32(0))
    pt_io.write_attr("effective_nspinor", np.int32(effective_nspinor))
    pt_io.write_attr("bispinor", np.int32(bool(bispinor)))
    pt_io.write_attr("vnl_included", np.int32(bool(vnl_included)))
    pt_io.write_attr("kgrid", np.asarray(wfn.kgrid, dtype=np.int32))
    pt_io.write_attr("kgrid_shift", np.asarray(wfn.shift, dtype=np.float64))
    pt_io.write_attr("reduced_spacing", 1.0 / np.asarray(wfn.kgrid, dtype=np.float64))
    pt_io.write_attr("reciprocal_lattice_cart", reciprocal)
    pt_io.write_attr("irr_idx_k", np.asarray(sym.irr_idx_k, dtype=np.int32))
    pt_io.write_attr("sym_idx_k", np.asarray(sym.sym_idx_k, dtype=np.int32))
    pt_io.write_attr(
        "wfn_path_utf8",
        np.frombuffer(str(wfn_path).encode("utf-8"), dtype=np.uint8),
    )
    pt_io.write_attr(
        "wfn_fingerprint_utf8",
        np.frombuffer(str(wfn_fp).encode("utf-8"), dtype=np.uint8).astype(np.int32),
    )
    pt_io.write_attr("polar_rcond", np.float64(rcond))
    if hubbard_provenance is not None:
        pt_io.write_attr(
            HUBBARD_PROVENANCE_ATTR,
            np.frombuffer(str(hubbard_provenance).encode("utf-8"), dtype=np.uint8).astype(np.int32),
        )
    pt_io.write_attr("energy_units_ry", np.int32(1))
    pt_io.write_attr("velocity_units_ry_bohr", np.int32(1))
    pt_io.write_attr("velocity_frame_cartesian", np.int32(1))
    pt_io.write_attr("reciprocal_units_bohr_inverse", np.int32(1))
    pt_io.write_attr("links_symmetry_reduced", np.int32(bool(reduced)))
    pt_io.write_attr("links_minimal_orbits", np.int32(bool(reduced)))
    pt_io.write_attr("connection_complete", np.int32(0))
    pt_io.write_attr("velocity_validation_complete", np.int32(0))
    pt_io.write_attr("velocity_validation_passed", np.int32(0))


def _probe_existing_onebody_rank0(
    out_path: str,
    *,
    expected_wfn_fp: str,
    mesh,
) -> dict:
    """Rank-0-broadcast inspection of an existing ``onebody.h5`` before write/append.

    Prevents silent data loss when a partial component build (e.g. adding
    ``/parallel_transport`` onto an existing ``/kin_ion`` + ``/dipole`` bundle)
    targets an existing committed ``onebody.h5`` for the same WFN.
    """
    import h5py
    from file_io.commit_state import COMMIT_STATE, GUARD_SETTLE_S, open_h5_settled, rank0_read_payload

    target = str(out_path)

    def _read() -> dict:
        empty = {
            "committed": False,
            "wfn_match": False,
            "all_groups": [],
            "valid_groups": [],
            "nb": {},
        }
        if not os.path.isfile(target):
            return empty
        try:
            with open_h5_settled(target, "r", settle_s=GUARD_SETTLE_S) as h5:
                committed = (
                    True if COMMIT_STATE not in h5
                    else bool(int(h5[COMMIT_STATE][0]) == 1)
                )
                raw_fp = h5.attrs.get("wfn_fingerprint", h5.attrs.get("prov_wfn_sha256", ""))
                if isinstance(raw_fp, bytes):
                    raw_fp = raw_fp.decode("utf-8", "replace")
                got_fp = str(raw_fp or "").strip()
                wfn_match = (not got_fp) or (got_fp == expected_wfn_fp)
                all_groups: list[str] = []
                valid_groups: list[str] = []
                for comp in ONEBODY_COMPONENTS:
                    if comp not in h5 or not isinstance(h5[comp], h5py.Group):
                        continue
                    all_groups.append(comp)
                    grp = h5[comp]
                    if wfn_match and not got_fp:
                        g_fp = grp.attrs.get("prov_wfn_sha256", grp.attrs.get("wfn_fingerprint", ""))
                        if isinstance(g_fp, bytes):
                            g_fp = g_fp.decode("utf-8", "replace")
                        g_fp_s = str(g_fp or "").strip()
                        if g_fp_s and g_fp_s != expected_wfn_fp:
                            wfn_match = False
                    if comp == "kin_ion" and "kin_ion" in grp:
                        valid_groups.append(comp)
                    elif comp == "dipole" and "dipole_cart" in grp:
                        valid_groups.append(comp)
                    elif comp == "parallel_transport":
                        has_pt = any(
                            k in grp for k in (
                                "links_ibz", "velocity_dft_cart", "links",
                                "velocity_dft", "velocity_dft_from_dipole",
                            )
                        )
                        comp_val = grp["complete"][()] if "complete" in grp else grp.attrs.get("complete", 1)
                        conn_val = (
                            grp["connection_complete"][()]
                            if "connection_complete" in grp
                            else grp.attrs.get("connection_complete", 1)
                        )
                        if has_pt and bool(int(comp_val)) and bool(int(conn_val)):
                            valid_groups.append(comp)
                    elif comp == "hall" and "sigma_H_cart" in grp:
                        valid_groups.append(comp)
                nb = {
                    k: int(h5.attrs[k])
                    for k in ("nb_kin", "nb_head", "nb_pt")
                    if k in h5.attrs
                }
                return {
                    "committed": committed,
                    "wfn_match": wfn_match,
                    "all_groups": all_groups,
                    "valid_groups": valid_groups,
                    "nb": nb,
                }
        except (OSError, KeyError, ValueError, TypeError) as exc:
            log.debug("onebody.probe_existing: could not inspect %s (%s)", target, exc)
            return empty

    return rank0_read_payload(target, stage="onebody.probe_existing", read=_read, mesh=mesh)


def _rollback_onebody_parallel_transport(
    out_path: str,
    *,
    active_components: Sequence[str],
    reason: str,
    mesh,
) -> tuple[str, ...]:
    """Mark ``/parallel_transport`` incomplete while preserving committed ``/kin_ion`` and ``/dipole``."""
    from common.collectives import rank0_transaction
    from file_io.commit_state import open_h5_settled, set_commit_state
    from file_io.hdf5_owner import STACK_H5PY, open_scope

    del mesh
    kept = tuple(c for c in active_components if c != "parallel_transport")
    target = str(out_path)

    def _write():
        with open_scope(target, STACK_H5PY, "a", where="onebody.pt_rollback"), \
                open_h5_settled(target, "a") as h5:
            grp = h5.require_group("parallel_transport")
            grp.attrs["complete"] = np.int32(0)
            grp.attrs["rollback_reason"] = str(reason)
            if "connection_complete" in grp:
                del grp["connection_complete"]
            grp.create_dataset("connection_complete", data=np.int32(0))
            if "complete" in grp:
                del grp["complete"]
            grp.create_dataset("complete", data=np.int32(0))
            h5.attrs["onebody_components"] = ",".join(kept)
            h5.attrs["nb_pt"] = np.int32(0)
            h5.flush()
            set_commit_state(h5, True)

    rank0_transaction(target, stage="onebody.pt_rollback", write=_write)
    invalidate_onebody_cache(target)
    return kept


def _post_write_kin_ion_check_agreed(out_path: str, wfn, sym, nb_kin: int, *, mesh):
    """Rank-0 size + degeneracy check on ``onebody.h5:/kin_ion`` with agreed broadcast."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from psp.operator_checks import check_degeneracy_consistency

    def _check():
        sz = os.path.getsize(out_path) if os.path.exists(out_path) else None
        en = np.asarray(wfn.energies, dtype=np.float64)
        en = en[0] if en.ndim == 3 else en
        rows, _ = star_wedge_rows(sym)
        with open_h5_settled(out_path, "r") as h5:
            grp, _ = open_onebody_group(h5, "kin_ion")
            deg = check_degeneracy_consistency(
                grp["kin_ion"], en[rows, :nb_kin], label="kin_ion (T+V_loc+V_NL)",
            )
        return sz, deg

    return rank0_read_payload(
        out_path, stage="onebody.post_write_check", read=_check, mesh=mesh,
    )


def _sidecar_line(key: str):
    def emit(line: str = "") -> None:
        log.debug(str(line), extra=record(key, text=str(line)))
    return emit


def _should_cap_pt(
    *, params, wfn, sym, nb_head: int, bispinor: bool, mesh, dipole_band_rows: int,
) -> bool:
    from common.gpu_utils import device_budget_bytes

    budget_est = float(device_budget_bytes())
    _, star_est, wl_est = _wedge_spec(wfn, sym)
    nw_est = int(wl_est.size) if star_est is not None else int(sym.nk_tot)
    ns_est = 4 if bispinor else int(wfn.nspinor)
    P_est = max(1, int(mesh.size))
    outer_default = min(int(wfn.nbands), -(-5 * int(nb_head) // 4))
    psi_est = (
        float(nw_est) * float(outer_default) * float(ns_est)
        * float(wfn.ngkmax) * 16.0 / P_est
    )
    hv_est = (
        2.0 * float(sym.nk_tot) * 3.0 * float(outer_default)
        * float(outer_default) * 16.0 / P_est
    )
    return bool(
        (budget_est > 0.0 and (psi_est + hv_est) > 0.25 * budget_est)
        or (0 < int(dipole_band_rows) < int(nb_head))
    )


def _build_vloc_r(wfn, pseudos: dict, fft_grid: tuple[int, int, int], *, truncation_2d: bool):
    from psp.ionic_gspace import build_ionic_and_core

    nx, ny, nz = (int(v) for v in fft_grid)
    present_Z = {int(z) for z in np.asarray(wfn.atom_types).ravel()}
    live_pseudos = {el: p for el, p in pseudos.items() if symbol_to_Z(el) in present_Z}
    if not live_pseudos:
        return jnp.zeros((nx, ny, nz), dtype=jnp.float64)
    return jnp.asarray(
        build_ionic_and_core(
            wfn, live_pseudos, (nx, ny, nz),
            truncation_2d=truncation_2d, need_core=False,
        )[0],
        dtype=jnp.float64,
    )


def _reduce_hall_from_wedge_gamma(
    gamma_w, *, wfn, sym, nb: int, mesh, vnl_setup, geom_wedge,
    current_lift: str, star, wedge_labels, wfn_fp: str | None = None,
):
    """Reduce star-wedge ``Gamma_raw`` to the canonical sealed Hall transaction."""
    from common.mtxel_sweep import _uniform_gauge_sweep_fingerprint
    from gw.qsgw_head import (
        _static_gauge_hall_transaction_from_artifact,
        raw_hall_pseudovector_sharded,
        static_gauge_hall_transaction,
    )
    from common.mtxel_sweep import UniformGaugeCurrentMatrixElements

    if star is None:
        fp = _uniform_gauge_sweep_fingerprint(
            wfn=wfn, vnl_setup=vnl_setup, band_start=0, band_stop=nb,
            geom=geom_wedge, kinetic_balance_lift=current_lift,
        )
        ug = UniformGaugeCurrentMatrixElements(
            gamma_raw=gamma_w, hamiltonian_config_operator_fingerprint=fp,
        )
        return static_gauge_hall_transaction(
            ug, wfn=wfn, sym=sym, band_start=0, band_stop=nb, mesh=mesh,
        )
    if int(wfn.nspin) != 1:
        raise ValueError("static gauge Hall transaction currently requires nspin=1")
    energies_file = np.asarray(wfn.energies[0, :, :nb], dtype=np.float64)
    occupations_file = np.asarray(wfn.occs[0, :, :nb], dtype=np.float64)
    if np.any((occupations_file != 0.0) & (occupations_file != 1.0)):
        raise ValueError("static gauge Hall artifact requires exact 0/1 occupations")
    if np.any(np.asarray(wfn.occs[0, :, nb:], dtype=np.float64) != 0.0):
        raise ValueError("static gauge Hall band interval omits occupied WFN states")
    nk_tot = int(sym.nk_tot)
    geom_full = SweepGeometry(
        mesh=mesh, fft_grid=geom_wedge.fft_grid,
        ngkmax=int(geom_wedge.ngkmax), nb=nb, ns=4,
        nk=nk_tot, cell_volume=float(wfn.cell_volume),
    )
    fp_full = _uniform_gauge_sweep_fingerprint(
        wfn=wfn, vnl_setup=vnl_setup, band_start=0, band_stop=nb,
        geom=geom_full, kinetic_balance_lift=current_lift,
    )
    energies_w = energies_file[wedge_labels]
    occupations_w = occupations_file[wedge_labels]
    n_wedge = int(wedge_labels.size)
    hall_ibz = np.empty((n_wedge, 3), dtype=np.float64)
    for i in range(n_wedge):
        hall_i = raw_hall_pseudovector_sharded(
            gamma_w[i:i + 1], energies_w[i:i + 1], occupations_w[i:i + 1],
            mesh=mesh, nb_logical=nb,
            cell_volume=float(wfn.cell_volume), nk_tot=1,
            nspin=int(wfn.nspin), nspinor_wfn=int(wfn.nspinor),
        )
        hall_ibz[i] = np.asarray(jax.device_get(hall_i), dtype=np.float64)
    hall_by_k = unfold_vector(
        sym, hall_ibz, wedge="ibz_star", axial=True, time_odd=True, component_axis=-1,
    )
    hall_vec = np.mean(hall_by_k, axis=0)
    return _static_gauge_hall_transaction_from_artifact(
        sigma_H=hall_vec,
        hamiltonian_config_operator_fingerprint=fp_full,
        wfn_fingerprint=(str(wfn_fp) if wfn_fp is not None else wfn_fingerprint(wfn)),
        band_start=0, band_stop=nb, nk_tot=nk_tot,
        operator_stamps=(), mesh=mesh,
    )


def _agree_pt_value_error(err: ValueError | None) -> tuple[bool, int, str]:
    """Agree across all processes whether a ``parallel_transport`` ``ValueError`` occurred."""
    if int(jax.process_count()) <= 1:
        if err is None:
            return False, -1, ""
        return True, 0, str(err)
    from common.collectives import all_gather_processes
    flags = np.asarray(
        all_gather_processes(np.array([1 if err is not None else 0], dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1)
    if not np.any(flags != 0):
        return False, -1, ""
    bad_rank = int(np.flatnonzero(flags != 0)[0])
    reason = str(err) if err is not None else f"parallel_transport failed on rank {bad_rank}"
    return True, bad_rank, reason


def run_onebody_in_process(
    *,
    config=None,
    input_file,
    out_path,
    wfn=None,
    sym=None,
    mesh=None,
    components: str | Sequence[str] | None = None,
    with_hall: bool = False,
    with_finite_q: bool = False,
    skip_vnl: bool = False,
    dipole_band_rows: int = 0,
    pt_bands: int = 0,
    pseudo_dir=None,
    report=None,
    stages=None,
    log_fn=None,
    sys_dim: int | None = None,
    pt_rcond: float = 1.0e-10,
    pt_atol: float = 5.0e-4,
    pt_rtol: float = 5.0e-3,
    pt_velocity_only: bool = False,
    pt_explicit: bool | None = None,
    write_berry_connection: bool = False,
    iq_list=None,
) -> OnebodyBuildReceipt:
    """Build unified ``onebody.h5`` in-process without creating a new ``RunSession``.

    Reuses ``wfn``, ``sym``, and ``mesh`` when provided (e.g. from
    ``gw.gw_jax``'s ``do_preprocessing``).  Performs a single pass over
    ``WFN.h5`` and pseudopotentials and commits ``/kin_ion``, ``/dipole``,
    optional ``/hall``, and ``/parallel_transport`` into ``out_path``.
    """
    t0 = time.monotonic()
    if mesh is None:
        rt = _ensure_runtime()
        mesh = rt.mesh
    else:
        _load_deps()

    from common.gpu_utils import device_budget_bytes, resolve_device_budget_gb
    from file_io.static_gauge_head import (
        hall_operator_stamps,
        write_static_gauge_hall_artifact,
    )

    rank, _world = process_rank_world()
    requested = _parse_components(components, with_hall=bool(with_hall))
    want_kin_ion = "kin_ion" in requested
    want_dipole = "dipole" in requested
    want_pt = "parallel_transport" in requested
    want_hall = "hall" in requested
    if pt_explicit is None:
        pt_explicit = bool(components is not None and want_pt)
    else:
        pt_explicit = bool(pt_explicit)

    pt_dropped_reason: str | None = None
    if want_pt and skip_vnl:
        if pt_explicit:
            raise ValueError(
                "parallel_transport cannot be combined with skip_vnl=True: "
                "velocity_dft_cart must contain p + i[V_NL, r]"
            )
        want_pt = False
        pt_dropped_reason = "skip_vnl"
    if want_hall and skip_vnl:
        raise ValueError("with_hall requires analytic V_NL (incompatible with skip_vnl=True)")

    input_path = Path(input_file).resolve()
    input_dir = input_path.parent
    out_p = Path(out_path).resolve()
    params = read_cohsex_input(str(input_path), allow_0d=True)
    deck_mem_gb = float((params or {}).get("memory_per_device_gb") or 0.0)
    if deck_mem_gb > 0.0:
        from lxkit import memory as _lx_mem
        if config is None or "budget" not in _lx_mem.run():
            resolve_device_budget_gb(deck_mem_gb)

    if wfn is not None:
        raw_wfn = getattr(wfn, "_filename", None) or params.get("wfn_file", "WFN.h5")
        wfn_path = Path(raw_wfn)
        if not wfn_path.is_absolute():
            wfn_path = (input_dir / wfn_path).resolve()
        wfn_cm = nullcontext(wfn)
    else:
        raw_wfn = params.get("wfn_file", "WFN.h5")
        wfn_path = Path(raw_wfn)
        if not wfn_path.is_absolute():
            wfn_path = (input_dir / wfn_path).resolve()
        with timing.section("load_wfn"):
            wfn_cm = WfnLoader(str(wfn_path), mesh=mesh)

    with wfn_cm as active_wfn:
        active_sym = sym if sym is not None else active_wfn.symmetry()
        sys_dim_file = params.get("sys_dim")
        resolved_sys_dim = dft_sys_dim(
            active_wfn,
            fallback=int(
                sys_dim_file if sys_dim_file is not None
                else (sys_dim if sys_dim is not None else 3)
            ),
        )
        if sys_dim is not None and int(sys_dim) != resolved_sys_dim:
            raise ValueError(
                f"sys_dim={sys_dim} contradicts the DFT boundary sys_dim={resolved_sys_dim}"
            )

        if config is not None and getattr(config, "nval", None) is not None and getattr(config, "ncond", None) is not None:
            nval, ncond = int(config.nval), int(config.ncond)
        else:
            bands_cfg = LorraxConfig.from_input_file(
                str(input_path), print_fn=lambda *_a, **_k: None,
                resolve_hardware=False,
            ).with_band_request(active_wfn, print_fn=lambda *_a, **_k: None)
            nval, ncond = int(bands_cfg.nval), int(bands_cfg.ncond)

        nband_param = params.get("nband", None)
        if nband_param is None:
            nband = max(int(active_wfn.nbands), int(active_wfn.nelec) + int(ncond))
        else:
            nband = int(nband_param)

        four_current_bispinor = bool(params.get("bispinor", False))
        bispinor_gw_mode = coerce_bispinor_gw_mode(
            params.get("bispinor_gw", "bare_transverse"),
        )
        if bispinor_gw_mode is BispinorGWMode.FULL_STATIC_COHSEX and not four_current_bispinor:
            raise ValueError(
                f"bispinor_gw={bispinor_gw_mode.value} requires bispinor=true"
            )
        if want_hall and not four_current_bispinor:
            raise ValueError(
                "GATE onebody_hall_requires_bispinor: with_hall=True requires bispinor=true"
            )
        fc_rep = resolve_four_current_representation(four_current_bispinor, bispinor_gw_mode)
        bispinor_dipole = bool(fc_rep.scalar_head_bispinor)

        # Preserve already-committed same-WFN groups in out_p so partial
        # component updates (e.g. adding /parallel_transport to an existing
        # onebody.h5 holding /kin_ion and /dipole) never silently truncate them:
        #   * Strictly disjoint new groups -> collective SlabIO(mode="a") append
        #     (MPI-IO safe on both _FfiBackend and _SerialBackend; untouched
        #     groups stay bit-identical on disk and root attrs are merged).
        #   * Overlapping group rebuild (e.g. resizing a stale group or replacing
        #     a rolled-back group) -> atomic SlabIO(mode="w") inode replacement
        #     with untouched valid groups promoted into the same single-pass build.
        wfn_fp = wfn_fingerprint_collective(active_wfn, mesh=mesh)
        _existing_ob = _probe_existing_onebody_rank0(
            str(out_p), expected_wfn_fp=wfn_fp, mesh=mesh,
        )
        _existing_all = tuple(_existing_ob["all_groups"])
        _existing_valid = tuple(_existing_ob["valid_groups"])
        _req_now = tuple(
            c for c, flag in (
                ("kin_ion", want_kin_ion),
                ("dipole", want_dipole),
                ("parallel_transport", want_pt),
                ("hall", want_hall),
            )
            if flag
        )
        _existing_untouched = tuple(c for c in _existing_valid if c not in _req_now)
        slab_mode = "w"
        preserved_groups: tuple[str, ...] = ()
        existing_nb: dict[str, int] = {}
        if _existing_ob["committed"] and _existing_ob["wfn_match"] and _existing_untouched:
            if set(_existing_all).isdisjoint(_req_now):
                slab_mode = "a"
                preserved_groups = _existing_valid
                existing_nb = dict(_existing_ob["nb"])
            else:
                for _carry in _existing_untouched:
                    if _carry == "kin_ion":
                        want_kin_ion = True
                    elif _carry == "dipole":
                        want_dipole = True
                    elif _carry == "parallel_transport" and not skip_vnl:
                        want_pt = True
                    elif _carry == "hall" and four_current_bispinor and not skip_vnl:
                        want_hall = True

        nb_window = int(active_wfn.nelec) + int(ncond)
        nb_kin = max(1, min(int(active_wfn.nbands), nb_window))
        if want_kin_ion and nb_kin < nb_window:
            raise ValueError(
                f"{wfn_path.name} only has {int(active_wfn.nbands)} bands but "
                f"the deck's kin_ion window needs {nb_window}"
            )
        nb_head = min(int(active_wfn.nbands), max(nb_window, int(nband)))
        dipole_nb_rows_eff = (
            int(nb_head) if int(dipole_band_rows) == 0 else int(dipole_band_rows)
        )
        if want_dipole and not 1 <= dipole_nb_rows_eff <= int(nb_head):
            raise ValueError(
                f"GATE dipole_band_rows_range: dipole_band_rows={dipole_nb_rows_eff} "
                f"must lie in [1, {int(nb_head)}]"
            )

        pt_active = bool(want_pt)
        if pt_active and not pt_velocity_only and undersampled_link_axes(active_wfn.kgrid):
            if not pt_explicit:
                pt_dropped_reason = (
                    f"the k grid {tuple(int(n) for n in active_wfn.kgrid)} has no link "
                    f"stencil on {undersampled_link_axes(active_wfn.kgrid)}"
                )
                pt_active = False
        nb_pt = 0
        nb_pt_head = 0
        if pt_active:
            if pt_velocity_only:
                nb_pt = int(nb_head)
                nb_pt_head = int(nb_head)
            elif int(pt_bands) > 0:
                if not 1 <= int(pt_bands) <= int(active_wfn.nbands):
                    raise ValueError(
                        f"pt_bands={int(pt_bands)} must lie in [1, {int(active_wfn.nbands)}]"
                    )
                nb_pt = int(pt_bands)
                nb_pt_head = min(int(nb_head), nb_pt)
            else:
                cap_pt = _should_cap_pt(
                    params=params, wfn=active_wfn, sym=active_sym,
                    nb_head=nb_head, bispinor=bispinor_dipole,
                    mesh=mesh, dipole_band_rows=dipole_band_rows,
                )
                eff_prot = (
                    min(nb_kin, dipole_nb_rows_eff)
                    if 0 < int(dipole_band_rows) < nb_head else nb_kin
                )
                if not pt_explicit and cap_pt and nb_head > eff_prot >= 1:
                    nb_pt = min(int(active_wfn.nbands), max(eff_prot, 1))
                else:
                    nb_pt = min(int(active_wfn.nbands), -(-5 * int(nb_head) // 4))
                nb_pt_head = min(int(nb_head), nb_pt)

        nb_hall = int(nb_head) if want_hall else 0
        nb_max = max(
            nb_kin if want_kin_ion else 0,
            nb_head if want_dipole else 0,
            nb_pt if pt_active else 0,
            nb_hall if want_hall else 0,
        )

        meta = Meta.from_system(
            active_wfn, active_sym, nval, ncond, max(nb_kin, nb_head), 0, bispinor_dipole,
        )
        if getattr(active_wfn, "grid_rho", None) is not None and want_kin_ion and (
            tuple(int(x) for x in active_wfn.grid_rho) != tuple(int(x) for x in meta.fft_grid)
        ):
            raise ValueError(
                f"wfn.grid_rho={tuple(active_wfn.grid_rho)} != FFT box {tuple(meta.fft_grid)}"
            )

        # ---- ONE rank-0 UPF scan + broadcast ----
        pdir_eff = str(pseudo_dir or params.get("_pseudo_dir") or input_dir)
        pseudos, pseudo_source, searched = load_pseudopotentials_agreed(
            pdir_eff,
            str(input_dir),
            mesh=mesh,
            allow_fallback=not bool(pseudo_dir),
            return_searched=True,
            stage="onebody.load_pseudopotentials",
        )

        # ---- ONE operator validation + DFT+U resolution ----
        need_pseudos = want_kin_ion or ((want_dipole or pt_active or want_hall) and not skip_vnl)
        ctx = None
        if need_pseudos:
            ctx = validate_operator_inputs(
                pseudos=pseudos, wfn=active_wfn, sys_dim=resolved_sys_dim,
                caller="get_onebody_mtxels",
            )
        truncation_2d = bool(ctx.truncation_2d) if ctx is not None else (resolved_sys_dim == 2)

        if skip_vnl:
            hubbard_in, hubbard_setup, hubbard_stamp = None, None, "skip_vnl"
        else:
            hubbard_in = hubbard_ops.resolve_hubbard_input(
                params.get("hubbard_input", ""),
                params.get("hubbard_occupations", ""),
                wfn=active_wfn, base_dir=str(input_dir),
                caller="psp.get_onebody_mtxels",
            )
            hubbard_setup = (
                None if hubbard_in is None
                else hubbard_ops.build_hubbard_from_input(
                    active_wfn, hubbard_in, pseudos, nspinor=int(active_wfn.nspinor),
                )
            )
            hubbard_stamp = (
                hubbard_ops.NO_HUBBARD if hubbard_in is None else hubbard_in.provenance
            )
        if hubbard_setup is not None and want_hall:
            raise ValueError(
                "GATE dftu_velocity_route: with_hall has no i[r, V_U] term"
            )

        if report is not None:
            _emit_report_header_facts(
                report, wfn=active_wfn, wfn_path=wfn_path, sym=active_sym,
                meta=meta, pseudos=pseudos, hubbard_in=hubbard_in,
                params=params, input_file=str(input_path),
                sys_dim=resolved_sys_dim, bispinor=bispinor_dipole,
                requested=requested, nb_kin=nb_kin, nb_head=nb_head,
                nb_pt=nb_pt, pt_active=pt_active, skip_vnl=skip_vnl,
                vnl_setup=None, with_finite_q=with_finite_q,
                dipole_band_rows=dipole_band_rows,
            )

        if stages is not None:
            stages.begin(1, "Pseudopotential operators", name="onebody.potentials", emit_result=False)

        # ---- ONE V_loc build (if kin_ion) & ONE V_NL setup ----
        V_loc_r = None
        if want_kin_ion:
            with timing.section("build_V_loc"):
                V_loc_r = _build_vloc_r(
                    active_wfn, pseudos, meta.fft_grid, truncation_2d=truncation_2d,
                )

        vnl_setup = None
        if pseudos and need_pseudos:
            need_derivs = bool((want_dipole or pt_active or want_hall) and not skip_vnl)
            with timing.section("build_V_NL"):
                vnl_setup = vnl_ops.build_vnl_setup(
                    active_wfn,
                    active_sym,
                    meta,
                    pseudos,
                    nspinor=int(active_wfn.nspinor),
                    derivatives=need_derivs,
                    compute_contact=bool(want_hall),
                )

        # ---- Shared star-wedge k-spec ----
        k_spec_wedge, star, wedge_labels = _wedge_spec(active_wfn, active_sym)
        gtab_wedge = padded_gvectors(active_wfn, k=k_spec_wedge)
        n_wedge = int(len(gtab_wedge.kvecs))
        nk_full = int(active_sym.nk_tot)
        bvec_cart = np.asarray(active_wfn.bvec, dtype=np.float64) * float(active_wfn.blat)

        if stages is not None:
            stages.begin(2, "One-body matrix sweep", name="onebody.sweep", emit_result=False)

        dip_star = dipole_star_tables(active_sym) if want_dipole else None
        pt_star = (
            (dip_star if dip_star is not None else dipole_star_tables(active_sym))
            if pt_active else None
        )
        pt_vel_from_dipole = bool(
            pt_active and want_dipole and not skip_vnl
            and dipole_nb_rows_eff >= nb_pt and nb_head >= nb_pt
        )
        band_energies = (
            band_energies_on_ibz(active_wfn, active_sym, nb_head)
            if want_dipole else None
        )
        kin_attrs = (
            _kin_ion_attrs(
                input_path=input_path, wfn=active_wfn, wfn_path=wfn_path,
                sym=active_sym, meta=meta, nb_kin=nb_kin, nk_irr=n_wedge,
                sys_dim=resolved_sys_dim, truncation_2d=truncation_2d,
                pseudos=pseudos, nval=nval, ncond=ncond, nband=nband,
                bispinor=four_current_bispinor, vnl_setup=vnl_setup, rank=rank,
                wfn_fp=wfn_fp,
            ) if want_kin_ion else None
        )
        dip_attrs = (
            _dipole_attrs(
                wfn=active_wfn, wfn_path=wfn_path, sym=active_sym,
                nval=nval, ncond=ncond, nband=nband, nb_head=nb_head,
                bispinor=bispinor_dipole, skip_vnl=skip_vnl,
                vnl_setup=vnl_setup, hubbard_setup=hubbard_setup,
                hubbard_stamp=hubbard_stamp, wfn_fp=wfn_fp,
            ) if want_dipole else None
        )

        budget_bytes = float(device_budget_bytes())
        has_collapsed = bool(collapsed_axes(active_wfn.kgrid))
        rot_pos_k = (
            pt_collapsed_position_rot_tables(active_sym, active_wfn)
            if (pt_active and has_collapsed) else None
        )
        can_stream = _should_stream_onebody(
            n_wedge, nk_full, nb_max, nb_head,
            int(meta.nspinor), int(active_wfn.ngkmax), int(mesh.size),
            budget_bytes,
            nb_rows=dipole_nb_rows_eff,
            want_kin_ion=want_kin_ion, nb_kin=nb_kin,
            want_dipole=want_dipole,
            pt_active=pt_active, nb_pt=nb_pt,
            has_collapsed_axis=has_collapsed,
            with_finite_q=bool(with_finite_q),
        )

        pt_est_blocks = (
            (0 if pt_vel_from_dipole else 1)
            + 1
            + (1 if has_collapsed else 0)
        )
        expected_bytes = (
            (n_wedge * nb_kin * nb_kin * 16 if want_kin_ion else 0)
            + (3 * n_wedge * dipole_nb_rows_eff * nb_head * 16 if want_dipole else 0)
            + (pt_est_blocks * 3 * n_wedge * nb_pt * nb_pt * 16 if pt_active else 0)
            + (2 * 3 * nk_full * nb_pt * nb_pt * 16 if (pt_active and write_berry_connection) else 0)
        )

        active_components: list[str] = []
        if want_kin_ion:
            active_components.append("kin_ion")
        if want_dipole:
            active_components.append("dipole")
        if pt_active:
            active_components.append("parallel_transport")
        if want_hall:
            active_components.append("hall")

        pt_velocity_preloaded = None
        pt_velocity_ibz_preloaded = None
        pt_collapsed_pos = None
        pt_preloaded_psi = None
        hall_tx = None
        k_tile_used: int | None = None
        streamed_used = False

        can_fuse_kin_dip = (
            want_kin_ion and want_dipole
            and nb_kin <= nb_head
            and dipole_nb_rows_eff >= nb_kin
            and not skip_vnl and vnl_setup is not None
            and hubbard_setup is None
        )

        if can_stream:
            streamed_used = True
            counts = (
                np.bincount(star.take, minlength=max(1, n_wedge))
                if star is not None else np.ones(n_wedge, dtype=np.int32)
            )
            max_star = int(counts.max()) if counts.size else 1
            k_tile_used = _onebody_k_tile(
                n_wedge, nb_max, nb_head,
                int(meta.nspinor), int(active_wfn.ngkmax), int(mesh.size),
                budget_bytes, max_star_size=max_star, nb_rows=dipole_nb_rows_eff,
            )
            kvecs_all = np.asarray(gtab_wedge.kvecs)
            hall_gamma_tiles: list = []

            # Retain compact capped-PT tensors across k-tiles when they fit easily in HBM
            # so Phase 2 avoids re-reading WFN.h5, velocity_dft_cart, and collapsed_position.
            P_mesh = max(1, int(mesh.size))
            keep_pt_psi_stream = bool(
                pt_active and not pt_velocity_only and budget_bytes > 0.0
                and (float(n_wedge) * float(nb_pt) * float(meta.nspinor)
                     * float(active_wfn.ngkmax) * 16.0 / P_mesh) <= 0.20 * budget_bytes
            )
            keep_pt_vel_stream = bool(
                pt_active and not pt_velocity_only and budget_bytes > 0.0
                and (float(n_wedge) * 3.0 * float(nb_pt) * float(nb_pt) * 16.0 / P_mesh)
                <= 0.15 * budget_bytes
            )
            keep_pt_pos_stream = bool(
                pt_active and has_collapsed and not pt_velocity_only and budget_bytes > 0.0
                and (float(nk_full) * 3.0 * float(nb_pt) * float(nb_pt) * 16.0 / P_mesh)
                <= 0.20 * budget_bytes
            )
            pt_psi_tiles: list = []
            pt_vel_tiles: list = []
            pt_pos_tiles_by_axis: dict[int, list] = {}
            collapsed_cut_info: list[tuple[int, float, float, float, float]] = []
            collapsed_cut_diag: dict[int, np.ndarray] = {}
            collapsed_centers = np.full(3, np.nan, dtype=np.float64)
            if pt_active and has_collapsed:
                for _ax in collapsed_axes(active_wfn.kgrid):
                    _cut, _gap = collapsed_axis_vacuum_gap(active_wfn.atom_crys, _ax)
                    _ctr = float(np.mod(_cut + 0.5, 1.0))
                    _probe = COLLAPSED_CUT_PROBE_GAP_FRACTION * _gap
                    collapsed_centers[_ax] = _ctr
                    collapsed_cut_info.append((int(_ax), float(_cut), float(_gap), _ctr, float(_probe)))
                    collapsed_cut_diag[int(_ax)] = np.empty((n_wedge, nb_pt), dtype=np.float64)
                    if keep_pt_pos_stream:
                        pt_pos_tiles_by_axis[int(_ax)] = []

            _pt_stream_rollback_reason: str | None = None
            with SlabIO(
                str(out_p), mode=slab_mode, mesh=mesh,
                expected_bytes=(expected_bytes if slab_mode == "w" else None),
            ) as io:
                kin_io = io.scoped("kin_ion") if want_kin_ion else None
                if kin_io is not None:
                    irr_idx_k, sym_idx_k, n_sym_spatial = star_wedge_tables(active_sym)
                    kin_io.write_attr(IRR_IDX_DATASET, np.asarray(irr_idx_k, dtype=np.int32))
                    kin_io.write_attr(SYM_IDX_DATASET, np.asarray(sym_idx_k, dtype=np.int32))
                    queue_star_kpoints(
                        kin_io, star_wedge_kpoints(active_sym),
                        n_rows=n_wedge, nk_full=int(np.asarray(irr_idx_k).size),
                        where="run_onebody_in_process",
                    )
                    kin_io.create_dataset(
                        "kin_ion", shape=(n_wedge, nb_kin, nb_kin), dtype=np.complex128,
                        attrs={
                            K_STORAGE_ATTR: K_STORAGE_IBZ,
                            K_STORAGE_VERSION_ATTR: K_STORAGE_VERSION,
                            N_SYM_SPATIAL_ATTR: int(n_sym_spatial),
                            **dict(kin_attrs),
                        },
                    )
                dip_writer = (
                    DipoleSlabWriter(
                        out_p, nk=n_wedge, nb=nb_head, mesh=mesh,
                        nb_rows=dipole_nb_rows_eff, io=io, group="dipole",
                        star=dip_star,
                    ) if want_dipole else None
                )
                pt_io = io.scoped("parallel_transport") if pt_active else None
                if pt_io is not None:
                    _pt_stream_prepare(
                        pt_io, wfn=active_wfn, sym=active_sym, nb_pt=nb_pt,
                        effective_nspinor=int(meta.nspinor), bispinor=bispinor_dipole,
                        wfn_path=wfn_path, wfn_fp=wfn_fp,
                        vnl_included=(not skip_vnl), rcond=float(pt_rcond),
                        hubbard_provenance=hubbard_stamp,
                        pt_star=pt_star,
                        velocity_dft_from_dipole=pt_vel_from_dipole,
                        write_berry_connection=bool(write_berry_connection),
                        has_collapsed=has_collapsed,
                        rot_pos_k=rot_pos_k,
                    )

                from common.progress import LoopProgress
                n_k_tiles = (n_wedge + k_tile_used - 1) // k_tile_used
                with LoopProgress(
                    n_k_tiles,
                    title="one-body k-tile sweep",
                    item_name="k-tile",
                    max_updates=10,
                    quiet_single=True,
                ) as ob_prog:
                    for k0 in range(0, n_wedge, k_tile_used):
                        k1 = min(k0 + k_tile_used, n_wedge)
                        if star is not None:
                            ibz_rows = tuple(int(r) for r in wedge_labels[k0:k1])
                            k_spec_t = IBZRows(ibz_rows)
                        else:
                            ibz_rows = None
                            k_spec_t = list(range(k0, k1))
                        g_sel = slice(k0, k1)
                        bidx_t = active_wfn.box_index(k=k_spec_t)

                        with timing.section("load_psi_sphere") as load_sec:
                            psi_tile = active_wfn.load(
                                bands=(0, nb_max), k=k_spec_t,
                                sharding=band_sphere_spec(), bispinor=bispinor_dipole,
                            )
                            load_sec.watch(psi_tile)

                        if keep_pt_psi_stream:
                            pt_psi_tiles.append(
                                psi_tile if nb_pt == nb_max
                                else slice_band_sphere(psi_tile, nb_pt, mesh)
                            )

                        h_kin_t = None
                        h_v_dip_t = None
                        h_v_pt_t = None
                        h_p_pt_t = None

                        if can_fuse_kin_dip:
                            psi_h_t = (
                                psi_tile if nb_head == nb_max
                                else slice_band_sphere(psi_tile, nb_head, mesh)
                            )
                            geom_h_t = SweepGeometry(
                                mesh=mesh, fft_grid=meta.fft_grid,
                                ngkmax=int(psi_h_t.shape[3]), nb=nb_head,
                                ns=int(psi_h_t.shape[2]), nk=k1 - k0,
                                cell_volume=float(active_wfn.cell_volume),
                            )
                            op_tp = _kinetic_and_momentum_operator(
                                geom_h_t, bdot=active_wfn.bdot,
                                bvec=active_wfn.bvec, blat=active_wfn.blat,
                            )
                            op_nl = vnl_and_velocity_separable(geom_h_t, vnl_setup)
                            if nb_kin == nb_head and dipole_nb_rows_eff == nb_head:
                                op_vloc = local_potential_operator(geom_h_t, V_loc_r)
                                with timing.section("onebody_sweep"):
                                    if pt_active and nb_pt == nb_head:
                                        h_vloc_t, h_tp_t, h_nl_t = sweep_matrix_elements(
                                            psi_h_t, operator=(op_vloc, op_tp, op_nl), geom=geom_h_t,
                                            gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                            box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                        )
                                        h_kin_t = h_vloc_t + h_tp_t[:, 0] + h_nl_t[:, 0]
                                        h_p_pt_t = h_tp_t[:, 1:4]
                                        h_v_dip_t = h_p_pt_t + h_nl_t[:, 1:4]
                                        h_v_pt_t = h_v_dip_t
                                        del h_vloc_t, h_tp_t, h_nl_t
                                    else:
                                        h_vloc_t, h_4_t = sweep_matrix_elements(
                                            psi_h_t, operator=(op_vloc, sum_operators(op_tp, op_nl)),
                                            geom=geom_h_t, gvecs=gtab_wedge.gvecs[g_sel],
                                            gmask=gtab_wedge.mask[g_sel], box_index=bidx_t,
                                            kvecs=kvecs_all[g_sel],
                                        )
                                        h_kin_t = h_vloc_t + h_4_t[:, 0]
                                        h_v_dip_t = h_4_t[:, 1:4]
                                        del h_vloc_t, h_4_t
                                if psi_h_t is not psi_tile:
                                    del psi_h_t
                            else:
                                # Standard GW case nb_kin < nb_head (or rectangular rows >= nb_kin):
                                # ONE [Z, dZ] projector sweep on nb_head + ONE V_loc FFT sweep on nb_kin!
                                geom_k_t = SweepGeometry(
                                    mesh=mesh, fft_grid=meta.fft_grid,
                                    ngkmax=int(psi_tile.shape[3]), nb=nb_kin,
                                    ns=int(psi_tile.shape[2]), nk=k1 - k0,
                                    cell_volume=float(active_wfn.cell_volume),
                                )
                                with timing.section("onebody_sweep"):
                                    if pt_active and nb_pt == nb_head and dipole_nb_rows_eff == nb_head:
                                        h_tp_t, h_nl_t = sweep_matrix_elements(
                                            psi_h_t, operator=(op_tp, op_nl), geom=geom_h_t,
                                            gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                            box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                        )
                                        h_t_vnl_k = slice_band_matrix(
                                            h_tp_t[:, 0] + h_nl_t[:, 0], nb_kin, mesh,
                                            nb_target_pad=geom_k_t.nb,
                                        )
                                        h_p_pt_t = h_tp_t[:, 1:4]
                                        h_v_dip_t = h_p_pt_t + h_nl_t[:, 1:4]
                                        h_v_pt_t = h_v_dip_t
                                        del h_tp_t, h_nl_t
                                    else:
                                        h_4_t = sweep_matrix_elements(
                                            psi_h_t, operator=sum_operators(op_tp, op_nl),
                                            geom=geom_h_t, gvecs=gtab_wedge.gvecs[g_sel],
                                            gmask=gtab_wedge.mask[g_sel], box_index=bidx_t,
                                            kvecs=kvecs_all[g_sel],
                                            nb_rows=(
                                                None if dipole_nb_rows_eff == nb_head
                                                else dipole_nb_rows_eff
                                            ),
                                        )
                                        h_t_vnl_k = slice_band_matrix(
                                            h_4_t[:, 0], nb_kin, mesh,
                                            nb_target_pad=geom_k_t.nb,
                                        )
                                        h_v_dip_t = h_4_t[:, 1:4]
                                        del h_4_t
                                if psi_h_t is not psi_tile:
                                    del psi_h_t

                                psi_kin_t = (
                                    psi_tile if nb_kin == nb_max
                                    else slice_band_sphere(psi_tile, nb_kin, mesh)
                                )
                                op_vloc_k = local_potential_operator(geom_k_t, V_loc_r)
                                with timing.section("kin_ion"):
                                    if pt_active and nb_pt == nb_kin and h_p_pt_t is None:
                                        op_p_k = dipole_operator(
                                            geom_k_t, bvec=active_wfn.bvec, blat=active_wfn.blat,
                                            vnl_setup=None, hubbard=None,
                                        )
                                        h_vloc_t, h_p_pt_t = sweep_matrix_elements(
                                            psi_kin_t, operator=(op_vloc_k, op_p_k),
                                            geom=geom_k_t, gvecs=gtab_wedge.gvecs[g_sel],
                                            gmask=gtab_wedge.mask[g_sel], box_index=bidx_t,
                                            kvecs=kvecs_all[g_sel],
                                        )
                                    else:
                                        h_vloc_t = sweep_matrix_elements(
                                            psi_kin_t, operator=op_vloc_k, geom=geom_k_t,
                                            gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                            box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                        )
                                h_kin_t = h_vloc_t + h_t_vnl_k
                                del h_vloc_t, h_t_vnl_k
                                if psi_kin_t is not psi_tile:
                                    del psi_kin_t

                            if pt_active and h_v_pt_t is None and nb_pt <= dipole_nb_rows_eff and nb_pt <= nb_head:
                                geom_pt_t = SweepGeometry(
                                    mesh=mesh, fft_grid=meta.fft_grid,
                                    ngkmax=int(psi_tile.shape[3]), nb=nb_pt,
                                    ns=int(psi_tile.shape[2]), nk=k1 - k0,
                                    cell_volume=float(active_wfn.cell_volume),
                                )
                                h_v_pt_t = slice_band_matrix(
                                    h_v_dip_t, nb_pt, mesh, nb_target_pad=geom_pt_t.nb,
                                )
                                if h_p_pt_t is None:
                                    psi_pt_t = (
                                        psi_tile if nb_pt == nb_max
                                        else slice_band_sphere(psi_tile, nb_pt, mesh)
                                    )
                                    op_p_pt = dipole_operator(
                                        geom_pt_t, bvec=active_wfn.bvec, blat=active_wfn.blat,
                                        vnl_setup=None, hubbard=None,
                                    )
                                    with timing.section("dipole_sweep"):
                                        h_p_pt_t = sweep_matrix_elements(
                                            psi_pt_t, operator=op_p_pt, geom=geom_pt_t,
                                            gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                            box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                        )
                                    if psi_pt_t is not psi_tile:
                                        del psi_pt_t
                        else:
                            if want_kin_ion:
                                psi_kin_t = (
                                    psi_tile if nb_kin == nb_max
                                    else slice_band_sphere(psi_tile, nb_kin, mesh)
                                )
                                geom_k = SweepGeometry(
                                    mesh=mesh, fft_grid=meta.fft_grid,
                                    ngkmax=int(psi_kin_t.shape[3]), nb=nb_kin,
                                    ns=int(psi_kin_t.shape[2]), nk=k1 - k0,
                                    cell_volume=float(active_wfn.cell_volume),
                                )
                                k_terms = [
                                    kinetic_operator(geom_k, np.asarray(active_wfn.bdot, dtype=float)),
                                    local_potential_operator(geom_k, V_loc_r),
                                ]
                                if vnl_setup is not None:
                                    k_terms.append(vnl_operator(geom_k, vnl_setup))
                                with timing.section("kin_ion"):
                                    h_kin_t = sweep_matrix_elements(
                                        psi_kin_t, operator=sum_operators(*k_terms), geom=geom_k,
                                        gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                        box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                    )
                                if psi_kin_t is not psi_tile:
                                    del psi_kin_t

                            if want_dipole:
                                psi_d_t = (
                                    psi_tile if nb_head == nb_max
                                    else slice_band_sphere(psi_tile, nb_head, mesh)
                                )
                                geom_d = SweepGeometry(
                                    mesh=mesh, fft_grid=meta.fft_grid,
                                    ngkmax=int(psi_d_t.shape[3]), nb=nb_head,
                                    ns=int(psi_d_t.shape[2]), nk=k1 - k0,
                                    cell_volume=float(active_wfn.cell_volume),
                                )
                                want_kin_here = bool(pt_active and nb_pt == nb_head and dipole_nb_rows_eff == nb_head)
                                mode_d, ops_d = _q0_dipole_ops(
                                    geom_d, wfn=active_wfn, vnl_setup=vnl_setup,
                                    hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                                    want_kinetic=want_kin_here,
                                )
                                with timing.section("dipole_sweep"):
                                    raw_d = sweep_matrix_elements(
                                        psi_d_t, operator=ops_d, geom=geom_d,
                                        gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                        box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                        nb_rows=(None if want_kin_here else dipole_nb_rows_eff),
                                    )
                                if psi_d_t is not psi_tile:
                                    del psi_d_t
                                if mode_d == "single":
                                    h_v_dip_t = raw_d[0]
                                elif mode_d == "p_only":
                                    h_v_dip_t = raw_d[0]
                                    h_p_pt_t = raw_d[0]
                                    h_v_pt_t = h_v_dip_t
                                else:
                                    h_p_pt_t = raw_d[0]
                                    h_v_dip_t = raw_d[0] + raw_d[1]
                                    h_v_pt_t = h_v_dip_t

                        # Standalone PT velocity (only if nb_pt > nb_head, nb_pt > dipole_nb_rows_eff, or not want_dipole)
                        if pt_active and h_v_pt_t is None:
                            psi_pt_t = (
                                psi_tile if nb_pt == nb_max
                                else slice_band_sphere(psi_tile, nb_pt, mesh)
                            )
                            geom_pt_t = SweepGeometry(
                                mesh=mesh, fft_grid=meta.fft_grid,
                                ngkmax=int(psi_pt_t.shape[3]), nb=nb_pt,
                                ns=int(psi_pt_t.shape[2]), nk=k1 - k0,
                                cell_volume=float(active_wfn.cell_volume),
                            )
                            mode_p, ops_p = _q0_dipole_ops(
                                geom_pt_t, wfn=active_wfn, vnl_setup=vnl_setup,
                                hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                                want_kinetic=True,
                            )
                            with timing.section("dipole_sweep"):
                                raw_p = sweep_matrix_elements(
                                    psi_pt_t, operator=ops_p, geom=geom_pt_t,
                                    gvecs=gtab_wedge.gvecs[g_sel], gmask=gtab_wedge.mask[g_sel],
                                    box_index=bidx_t, kvecs=kvecs_all[g_sel],
                                )
                            if psi_pt_t is not psi_tile:
                                del psi_pt_t
                            if mode_p == "p_only":
                                h_v_pt_t = h_p_pt_t = raw_p[0]
                            else:
                                h_p_pt_t = raw_p[0]
                                h_v_pt_t = raw_p[0] + raw_p[1]

                        # Double-buffered async write barrier: drain the previous tile's
                        # queued writes right before submitting this tile so tile t's
                        # GPU compute overlaps tile t-1's HDF5 write with bounded HBM!
                        if k0 > 0:
                            with timing.section("write_h5"):
                                io.sync_writes()

                        with timing.section("write_h5"):
                            if kin_io is not None and h_kin_t is not None:
                                kin_io.write_slab("kin_ion", h_kin_t, offset=(k0, 0, 0))
                            if dip_writer is not None and h_v_dip_t is not None:
                                dip_writer.write_k_slab(h_v_dip_t, k_offset=k0, sync=False)
                            if pt_io is not None:
                                if not pt_vel_from_dipole and h_v_pt_t is not None:
                                    pt_io.write_slab(
                                        VELOCITY_DFT_DATASET,
                                        jnp.moveaxis(h_v_pt_t, 1, 0),
                                        offset=(0, k0, 0, 0),
                                    )
                                if h_p_pt_t is not None:
                                    pt_io.write_slab(
                                        VELOCITY_KINETIC_DATASET,
                                        jnp.moveaxis(h_p_pt_t, 1, 0),
                                        offset=(0, k0, 0, 0),
                                    )
                        if keep_pt_vel_stream and h_v_pt_t is not None:
                            pt_vel_tiles.append(h_v_pt_t)
                        del h_kin_t, h_v_dip_t, h_v_pt_t, h_p_pt_t

                        # Streamed collapsed-axis position operator (2D slabs / 1D wires)
                        if pt_active and has_collapsed and pt_io is not None:
                            psi_pos_t = (
                                psi_tile if nb_pt == nb_max
                                else slice_band_sphere(psi_tile, nb_pt, mesh)
                            )
                            geom_pos_t = SweepGeometry(
                                mesh=mesh, fft_grid=meta.fft_grid,
                                ngkmax=int(psi_pos_t.shape[3]), nb=nb_pt,
                                ns=int(psi_pos_t.shape[2]), nk=k1 - k0,
                                cell_volume=float(active_wfn.cell_volume),
                            )
                            pos_tile_slots: dict[int, object] = {}
                            z_ref_t = None
                            for _ax, _cut, _gap, _ctr, _probe in collapsed_cut_info:
                                with timing.section("parallel_transport_position"):
                                    z_t, win_t = sweep_matrix_elements(
                                        psi_pos_t,
                                        operator=(
                                            collapsed_position_operator(
                                                geom_pos_t, axis=_ax, center=_ctr),
                                            axis_window_operator(
                                                geom_pos_t, axis=_ax, center=_cut, width=_probe),
                                        ),
                                        geom=geom_pos_t,
                                        gvecs=gtab_wedge.gvecs[g_sel],
                                        gmask=gtab_wedge.mask[g_sel],
                                        box_index=bidx_t,
                                        kvecs=kvecs_all[g_sel],
                                    )
                                    collapsed_cut_diag[_ax][k0:k1] = np.real(
                                        np.asarray(jax.device_get(
                                            jnp.diagonal(win_t, axis1=-2, axis2=-1)
                                        ))
                                    )[:, :nb_pt]
                                del win_t
                                z_h = hermitianize_band_face(z_t, mesh)
                                del z_t
                                pos_tile_slots[_ax] = z_h
                                z_ref_t = z_h
                                if keep_pt_pos_stream:
                                    pt_pos_tiles_by_axis[_ax].append(z_h)
                            if z_ref_t is not None:
                                z_zero_t = jnp.zeros_like(z_ref_t)
                                pos_tile_3 = jnp.stack(
                                    [pos_tile_slots.get(_a, z_zero_t) for _a in range(3)],
                                    axis=0,
                                )
                                with timing.section("write_h5"):
                                    pt_io.write_slab(
                                        COLLAPSED_POSITION_DATASET,
                                        pos_tile_3,
                                        offset=(0, k0, 0, 0),
                                    )
                                del pos_tile_3, z_zero_t, z_ref_t
                            pos_tile_slots.clear()
                            if psi_pos_t is not psi_tile:
                                del psi_pos_t

                        if want_hall:
                            psi_h_2 = (
                                psi_tile if nb_hall == nb_max
                                else slice_band_sphere(psi_tile, nb_hall, mesh)
                            )
                            psi_h_4 = lift_band_sphere_to_4spinor(
                                psi_h_2, gtab_wedge.gvecs[g_sel], kvecs_all[g_sel],
                                bvec_cart, representation=fc_rep.current_lift, mesh=mesh,
                            )
                            if psi_h_2 is not psi_tile:
                                del psi_h_2
                            geom_h_t = SweepGeometry(
                                mesh=mesh, fft_grid=meta.fft_grid,
                                ngkmax=int(psi_h_4.shape[3]), nb=nb_hall,
                                ns=4, nk=k1 - k0, cell_volume=float(active_wfn.cell_volume),
                            )
                            with timing.section("static_gauge_uniform_sweep"):
                                ug_t = sweep_uniform_current_matrix_elements(
                                    psi_h_4, wfn=active_wfn, band_start=0, band_stop=nb_hall,
                                    geom=geom_h_t, bvec=active_wfn.bvec, blat=active_wfn.blat,
                                    vnl_setup=vnl_setup, gvecs=gtab_wedge.gvecs[g_sel],
                                    gmask=gtab_wedge.mask[g_sel], box_index=bidx_t,
                                    kvecs=kvecs_all[g_sel], kinetic_balance_lift=fc_rep.current_lift,
                                )
                            hall_gamma_tiles.append(ug_t.gamma_raw)
                            del psi_h_4

                        del psi_tile
                        ob_prog.step()

                # Final drain of the last k-tile's queued async writes before finalizing attrs.
                with timing.section("write_h5"):
                    io.sync_writes()

                # Finalize collapsed-axis cut-density gate & centers on streamed runs.
                if pt_active and has_collapsed and pt_io is not None:
                    occ_all = np.asarray(active_wfn.occs)
                    occ_all = (occ_all[0] if occ_all.ndim == 3 else occ_all)[:, :nb_pt]
                    if star is None:
                        occ_w = occ_all[np.asarray(active_sym.irr_idx_k, dtype=np.int64)]
                    else:
                        occ_w = occ_all[np.asarray(wedge_labels, dtype=np.int32)]
                    pt_cut_err: ValueError | None = None
                    try:
                        for _ax, _cut, _gap, _ctr, _probe in collapsed_cut_info:
                            at_cut = collapsed_cut_diag[_ax]
                            occupied = float(np.sum(occ_w * at_cut) / max(np.sum(occ_w), 1e-30))
                            if not occupied <= COLLAPSED_CUT_DENSITY_MAX:
                                raise ValueError(
                                    "GATE pt_collapsed_axis_cut_density: the branch cut of the "
                                    f"collapsed-axis position operator along {'xyz'[_ax]} sits "
                                    f"at f = {_cut:.6f} (centre of the largest vacuum gap, "
                                    f"{_gap:.4f} of the cell), and the occupied bands carry "
                                    f"{occupied:.3e} of their charge within {_probe / 2:.4f} of "
                                    f"it (limit {COLLAPSED_CUT_DENSITY_MAX:.1e}).  The position "
                                    "operator is wrong by 2 pi times that share.  Fix: more "
                                    "vacuum along this axis."
                                )
                        pt_io.write_attr("collapsed_axis_center_frac", collapsed_centers)
                    except ValueError as exc:
                        pt_cut_err = exc
                    pt_cut_failed, _, pt_cut_reason = _agree_pt_value_error(pt_cut_err)
                    if pt_cut_failed:
                        if pt_explicit:
                            if pt_cut_err is not None:
                                raise pt_cut_err
                            raise ValueError(pt_cut_reason)
                        pt_dropped_reason = pt_cut_reason
                        pt_active = False
                        pt_pos_tiles_by_axis.clear()
                        active_components = [
                            c for c in active_components if c != "parallel_transport"
                        ]
                        pt_io.stamp_dataset_attrs(
                            "/", {"complete": np.int32(0), "rollback_reason": pt_cut_reason},
                        )
                        _pt_stream_rollback_reason = pt_cut_reason
                        log.warning(
                            "onebody.h5:/parallel_transport not written; /kin_ion and /dipole unaffected",
                            extra=message("onebody_pt_dropped", kind="NOTE", lines=(pt_cut_reason,)),
                        )
                    elif keep_pt_pos_stream and pt_pos_tiles_by_axis:
                        _pos_ax: dict[int, object] = {}
                        _z_ref = None
                        for _ax, _tiles in pt_pos_tiles_by_axis.items():
                            _arr = _tiles[0] if len(_tiles) == 1 else jnp.concatenate(_tiles, axis=0)
                            _pos_ax[_ax] = _arr
                            _z_ref = _arr
                        if _z_ref is not None:
                            _zeros = jnp.zeros_like(_z_ref)
                            _pos_ibz_dir = jnp.stack(
                                [_pos_ax.get(_a, _zeros) for _a in range(3)], axis=0,
                            )
                            pt_collapsed_pos = unfold_dipole_polar_sharded(
                                _pos_ibz_dir,
                                irr_idx=pt_star.irr_idx_k,
                                is_anti=pt_star.is_anti_k,
                                rot_cart=rot_pos_k,
                                mesh=mesh,
                            )
                            del _pos_ibz_dir, _zeros, _pos_ax, _z_ref
                        pt_pos_tiles_by_axis.clear()

                if dip_writer is not None:
                    with timing.section("write_h5"):
                        dip_writer.finalize(band_energies, attrs=dip_attrs, finite_q=None)

                if want_hall:
                    gamma_all = (
                        hall_gamma_tiles[0] if len(hall_gamma_tiles) == 1
                        else jnp.concatenate(hall_gamma_tiles, axis=0)
                    )
                    del hall_gamma_tiles
                    geom_h_all = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(active_wfn.ngkmax), nb=nb_hall,
                        ns=4, nk=n_wedge, cell_volume=float(active_wfn.cell_volume),
                    )
                    with timing.section("static_gauge_hall_reduce"):
                        hall_tx = _reduce_hall_from_wedge_gamma(
                            gamma_all, wfn=active_wfn, sym=active_sym, nb=nb_hall,
                            mesh=mesh, vnl_setup=vnl_setup, geom_wedge=geom_h_all,
                            current_lift=fc_rep.current_lift, star=star,
                            wedge_labels=wedge_labels, wfn_fp=wfn_fp,
                        )
                    del gamma_all
                    with timing.section("write_h5"):
                        write_static_gauge_hall_artifact(
                            out_p, hall_tx, mesh_xy=mesh,
                            operator_stamps=hall_operator_stamps(
                                skip_vnl=False, vnl_mode="analytic",
                                kinetic_balance_lift=fc_rep.current_lift,
                            ),
                            io=io, group="hall",
                        )

                _root_components = tuple(
                    c for c in ONEBODY_COMPONENTS
                    if c in preserved_groups or c in active_components
                )
                io.stamp_dataset_attrs(
                    "/",
                    _build_onebody_root_attrs(
                        root_components=_root_components,
                        wfn_fp=wfn_fp,
                        wfn_name=wfn_path.name,
                        input_name=input_path.name,
                        nk_full=nk_full,
                        n_wedge=n_wedge,
                        nb_kin=nb_kin if want_kin_ion else int(existing_nb.get("nb_kin", 0)),
                        nb_head=nb_head if want_dipole else int(existing_nb.get("nb_head", 0)),
                        nb_pt=nb_pt if pt_active else int(existing_nb.get("nb_pt", 0)),
                        active_wfn=active_wfn,
                        mesh=mesh,
                        rank=rank,
                    ),
                )
            if _pt_stream_rollback_reason is not None:
                _rollback_onebody_parallel_transport(
                    str(out_p),
                    active_components=tuple(
                        c for c in ONEBODY_COMPONENTS
                        if c in preserved_groups or c in active_components
                    ),
                    reason=_pt_stream_rollback_reason,
                    mesh=mesh,
                )
            invalidate_onebody_cache(out_p)
            if pt_active and keep_pt_psi_stream and pt_psi_tiles:
                _psi_pt_all = (
                    pt_psi_tiles[0] if len(pt_psi_tiles) == 1
                    else jnp.concatenate(pt_psi_tiles, axis=0)
                )
                pt_preloaded_psi = (_psi_pt_all, wedge_labels)
            pt_psi_tiles.clear()
            if pt_active and keep_pt_vel_stream and pt_vel_tiles:
                pt_velocity_ibz_preloaded = (
                    pt_vel_tiles[0] if len(pt_vel_tiles) == 1
                    else jnp.concatenate(pt_vel_tiles, axis=0)
                )
            pt_vel_tiles.clear()
        else:
            # ---- Monolithic single pass: ONE WFN.h5 read! ----
            bidx_wedge = active_wfn.box_index(k=k_spec_wedge)
            kvecs_wedge = np.asarray(gtab_wedge.kvecs)

            with timing.section("load_psi_sphere") as load_sec:
                psi_G = active_wfn.load(
                    bands=(0, nb_max), k=k_spec_wedge,
                    sharding=band_sphere_spec(), bispinor=bispinor_dipole,
                )
                load_sec.watch(psi_G)

            H_kin_ion = None
            H_v_dip = None
            H_v_pt_ibz = None
            H_p_pt_ibz = None
            geom_pt = None

            if can_fuse_kin_dip:
                psi_h = (
                    psi_G if nb_head == nb_max
                    else slice_band_sphere(psi_G, nb_head, mesh)
                )
                geom_all = SweepGeometry(
                    mesh=mesh, fft_grid=meta.fft_grid,
                    ngkmax=int(psi_h.shape[3]), nb=nb_head,
                    ns=int(psi_h.shape[2]), nk=n_wedge,
                    cell_volume=float(active_wfn.cell_volume),
                )
                op_tp = _kinetic_and_momentum_operator(
                    geom_all, bdot=active_wfn.bdot,
                    bvec=active_wfn.bvec, blat=active_wfn.blat,
                )
                op_nl = vnl_and_velocity_separable(geom_all, vnl_setup)
                if nb_kin == nb_head and dipole_nb_rows_eff == nb_head:
                    op_vloc = local_potential_operator(geom_all, V_loc_r)
                    want_pt_same = bool(pt_active and nb_pt == nb_head)
                    with timing.section("onebody_sweep") as sw:
                        if want_pt_same:
                            h_vloc, h_tp, h_nl = sweep_matrix_elements(
                                psi_h, operator=(op_vloc, op_tp, op_nl), geom=geom_all,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            H_kin_ion = h_vloc + h_tp[:, 0] + h_nl[:, 0]
                            h_p_w = h_tp[:, 1:4]
                            h_v_w = h_p_w + h_nl[:, 1:4]
                            del h_vloc, h_tp, h_nl
                            H_v_dip = h_v_w
                            H_v_pt_ibz = h_v_w
                            H_p_pt_ibz = h_p_w
                            geom_pt = geom_all
                            del h_v_w, h_p_w
                        else:
                            h_vloc, h_4 = sweep_matrix_elements(
                                psi_h, operator=(op_vloc, sum_operators(op_tp, op_nl)),
                                geom=geom_all, gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            H_kin_ion = h_vloc + h_4[:, 0]
                            H_v_dip = h_4[:, 1:4]
                            del h_vloc, h_4
                        sw.watch(H_kin_ion)
                    if psi_h is not psi_G:
                        del psi_h
                else:
                    # Standard GW case nb_kin < nb_head (or rectangular rows >= nb_kin):
                    # ONE [Z, dZ] projector sweep on nb_head + ONE V_loc FFT sweep on nb_kin!
                    geom_kin = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(psi_G.shape[3]), nb=nb_kin,
                        ns=int(psi_G.shape[2]), nk=n_wedge,
                        cell_volume=float(active_wfn.cell_volume),
                    )
                    with timing.section("onebody_sweep") as sw:
                        if pt_active and nb_pt == nb_head and dipole_nb_rows_eff == nb_head:
                            h_tp, h_nl = sweep_matrix_elements(
                                psi_h, operator=(op_tp, op_nl), geom=geom_all,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            h_t_vnl_k = slice_band_matrix(
                                h_tp[:, 0] + h_nl[:, 0], nb_kin, mesh,
                                nb_target_pad=geom_kin.nb,
                            )
                            H_p_pt_ibz = h_tp[:, 1:4]
                            H_v_dip = H_p_pt_ibz + h_nl[:, 1:4]
                            H_v_pt_ibz = H_v_dip
                            geom_pt = geom_all
                            del h_tp, h_nl
                        else:
                            h_4 = sweep_matrix_elements(
                                psi_h, operator=sum_operators(op_tp, op_nl),
                                geom=geom_all, gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                                nb_rows=(
                                    None if dipole_nb_rows_eff == nb_head
                                    else dipole_nb_rows_eff
                                ),
                            )
                            h_t_vnl_k = slice_band_matrix(
                                h_4[:, 0], nb_kin, mesh,
                                nb_target_pad=geom_kin.nb,
                            )
                            H_v_dip = h_4[:, 1:4]
                            del h_4
                        sw.watch(H_v_dip)
                    if psi_h is not psi_G:
                        del psi_h

                    psi_kin = (
                        psi_G if nb_kin == nb_max
                        else slice_band_sphere(psi_G, nb_kin, mesh)
                    )
                    op_vloc_k = local_potential_operator(geom_kin, V_loc_r)
                    with timing.section("kin_ion") as sw:
                        if pt_active and nb_pt == nb_kin and H_p_pt_ibz is None:
                            op_p_k = dipole_operator(
                                geom_kin, bvec=active_wfn.bvec, blat=active_wfn.blat,
                                vnl_setup=None, hubbard=None,
                            )
                            h_vloc, H_p_pt_ibz = sweep_matrix_elements(
                                psi_kin, operator=(op_vloc_k, op_p_k),
                                geom=geom_kin, gvecs=gtab_wedge.gvecs,
                                gmask=gtab_wedge.mask, box_index=bidx_wedge,
                                kvecs=kvecs_wedge,
                            )
                        else:
                            h_vloc = sweep_matrix_elements(
                                psi_kin, operator=op_vloc_k, geom=geom_kin,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                        H_kin_ion = h_vloc + h_t_vnl_k
                        del h_vloc, h_t_vnl_k
                        sw.watch(H_kin_ion)
                    if psi_kin is not psi_G:
                        del psi_kin

                if pt_active and H_v_pt_ibz is None and nb_pt <= dipole_nb_rows_eff and nb_pt <= nb_head:
                    geom_pt = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(psi_G.shape[3]), nb=nb_pt,
                        ns=int(psi_G.shape[2]), nk=n_wedge,
                        cell_volume=float(active_wfn.cell_volume),
                    )
                    H_v_pt_ibz = slice_band_matrix(
                        H_v_dip, nb_pt, mesh, nb_target_pad=geom_pt.nb,
                    )
                    if H_p_pt_ibz is None:
                        psi_pt_s = (
                            psi_G if nb_pt == nb_max
                            else slice_band_sphere(psi_G, nb_pt, mesh)
                        )
                        op_p_pt = dipole_operator(
                            geom_pt, bvec=active_wfn.bvec, blat=active_wfn.blat,
                            vnl_setup=None, hubbard=None,
                        )
                        with timing.section("dipole_sweep"):
                            H_p_pt_ibz = sweep_matrix_elements(
                                psi_pt_s, operator=op_p_pt, geom=geom_pt,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                        if psi_pt_s is not psi_G:
                            del psi_pt_s

                if pt_active and H_v_pt_ibz is None:
                    psi_pt_s = (
                        psi_G if nb_pt == nb_max
                        else slice_band_sphere(psi_G, nb_pt, mesh)
                    )
                    geom_pt = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(psi_pt_s.shape[3]), nb=nb_pt,
                        ns=int(psi_pt_s.shape[2]), nk=n_wedge,
                        cell_volume=float(active_wfn.cell_volume),
                    )
                    mode_p, ops_p = _q0_dipole_ops(
                        geom_pt, wfn=active_wfn, vnl_setup=vnl_setup,
                        hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                        want_kinetic=True,
                    )
                    with timing.section("dipole_sweep"):
                        raw_p = sweep_matrix_elements(
                            psi_pt_s, operator=ops_p, geom=geom_pt,
                            gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                            box_index=bidx_wedge, kvecs=kvecs_wedge,
                        )
                    if psi_pt_s is not psi_G:
                        del psi_pt_s
                    if mode_p == "p_only":
                        H_p_pt_ibz = raw_p[0]
                        H_v_pt_ibz = H_p_pt_ibz
                    else:
                        H_p_pt_ibz = raw_p[0]
                        H_v_pt_ibz = raw_p[0] + raw_p[1]
            else:
                # 1. kin_ion (sliced to nb_kin so V_loc FFTs run ONLY on [0, nb_kin))
                if want_kin_ion:
                    psi_kin = (
                        psi_G if nb_kin == nb_max
                        else slice_band_sphere(psi_G, nb_kin, mesh)
                    )
                    geom_kin = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(psi_kin.shape[3]), nb=nb_kin,
                        ns=int(psi_kin.shape[2]), nk=n_wedge,
                        cell_volume=float(active_wfn.cell_volume),
                    )
                    # Fuse kin_ion + capped PT when nb_kin == nb_pt < nb_head!
                    fuse_kin_pt = (
                        pt_active and nb_pt == nb_kin and nb_pt < nb_head
                        and not skip_vnl and vnl_setup is not None
                        and hubbard_setup is None
                    )
                    if fuse_kin_pt:
                        op_vloc = local_potential_operator(geom_kin, V_loc_r)
                        op_tp = _kinetic_and_momentum_operator(
                            geom_kin, bdot=active_wfn.bdot,
                            bvec=active_wfn.bvec, blat=active_wfn.blat,
                        )
                        op_nl = vnl_and_velocity_separable(geom_kin, vnl_setup)
                        with timing.section("kin_ion") as sw:
                            h_vloc, h_tp, h_nl = sweep_matrix_elements(
                                psi_kin, operator=(op_vloc, op_tp, op_nl), geom=geom_kin,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            H_kin_ion = h_vloc + h_tp[:, 0] + h_nl[:, 0]
                            H_p_pt_ibz = h_tp[:, 1:4]
                            H_v_pt_ibz = H_p_pt_ibz + h_nl[:, 1:4]
                            geom_pt = geom_kin
                            del h_vloc, h_tp, h_nl
                            sw.watch(H_kin_ion)
                    else:
                        terms = [
                            kinetic_operator(geom_kin, np.asarray(active_wfn.bdot, dtype=float)),
                            local_potential_operator(geom_kin, V_loc_r),
                        ]
                        if vnl_setup is not None:
                            terms.append(vnl_operator(geom_kin, vnl_setup))
                        with timing.section("kin_ion") as sw:
                            H_kin_ion = sweep_matrix_elements(
                                psi_kin, operator=sum_operators(*terms), geom=geom_kin,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            sw.watch(H_kin_ion)
                    if psi_kin is not psi_G:
                        del psi_kin

                # 2. dipole (+ uncapped PT when nb_pt >= nb_head)
                if want_dipole and pt_active and nb_pt >= nb_head:
                    psi_dp = (
                        psi_G if nb_pt == nb_max
                        else slice_band_sphere(psi_G, nb_pt, mesh)
                    )
                    geom_pt = SweepGeometry(
                        mesh=mesh, fft_grid=meta.fft_grid,
                        ngkmax=int(psi_dp.shape[3]), nb=nb_pt,
                        ns=int(psi_dp.shape[2]), nk=n_wedge,
                        cell_volume=float(active_wfn.cell_volume),
                    )
                    mode_dp, ops_dp = _q0_dipole_ops(
                        geom_pt, wfn=active_wfn, vnl_setup=vnl_setup,
                        hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                        want_kinetic=True,
                    )
                    with timing.section("dipole_sweep") as sw:
                        raw_dp = sweep_matrix_elements(
                            psi_dp, operator=ops_dp, geom=geom_pt,
                            gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                            box_index=bidx_wedge, kvecs=kvecs_wedge,
                        )
                        if mode_dp == "p_only":
                            h_v_w = raw_dp[0]
                            H_v_dip = h_v_w
                            H_p_pt_ibz = h_v_w
                            H_v_pt_ibz = h_v_w
                        else:
                            h_p_w = raw_dp[0]
                            h_v_w = raw_dp[0] + raw_dp[1]
                            H_v_dip = h_v_w
                            H_p_pt_ibz = h_p_w
                            H_v_pt_ibz = h_v_w
                        sw.watch(H_v_dip)
                    if psi_dp is not psi_G:
                        del psi_dp
                else:
                    if want_dipole:
                        psi_d = (
                            psi_G if nb_head == nb_max
                            else slice_band_sphere(psi_G, nb_head, mesh)
                        )
                        geom_d = SweepGeometry(
                            mesh=mesh, fft_grid=meta.fft_grid,
                            ngkmax=int(psi_d.shape[3]), nb=nb_head,
                            ns=int(psi_d.shape[2]), nk=n_wedge,
                            cell_volume=float(active_wfn.cell_volume),
                        )
                        _, ops_d = _q0_dipole_ops(
                            geom_d, wfn=active_wfn, vnl_setup=vnl_setup,
                            hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                            want_kinetic=False,
                        )
                        with timing.section("dipole_sweep") as sw:
                            raw_d = sweep_matrix_elements(
                                psi_d, operator=ops_d, geom=geom_d,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                                nb_rows=dipole_nb_rows_eff,
                            )
                            H_v_dip = raw_d[0]
                            sw.watch(H_v_dip)
                        if psi_d is not psi_G:
                            del psi_d

                    if pt_active and H_v_pt_ibz is None:
                        psi_pt_s = (
                            psi_G if nb_pt == nb_max
                            else slice_band_sphere(psi_G, nb_pt, mesh)
                        )
                        geom_pt = SweepGeometry(
                            mesh=mesh, fft_grid=meta.fft_grid,
                            ngkmax=int(psi_pt_s.shape[3]), nb=nb_pt,
                            ns=int(psi_pt_s.shape[2]), nk=n_wedge,
                            cell_volume=float(active_wfn.cell_volume),
                        )
                        mode_p, ops_p = _q0_dipole_ops(
                            geom_pt, wfn=active_wfn, vnl_setup=vnl_setup,
                            hubbard_setup=hubbard_setup, skip_vnl=skip_vnl,
                            want_kinetic=True,
                        )
                        with timing.section("dipole_sweep") as sw:
                            raw_p = sweep_matrix_elements(
                                psi_pt_s, operator=ops_p, geom=geom_pt,
                                gvecs=gtab_wedge.gvecs, gmask=gtab_wedge.mask,
                                box_index=bidx_wedge, kvecs=kvecs_wedge,
                            )
                            if mode_p == "p_only":
                                H_p_pt_ibz = raw_p[0]
                                H_v_pt_ibz = H_p_pt_ibz
                            else:
                                H_p_pt_ibz = raw_p[0]
                                H_v_pt_ibz = raw_p[0] + raw_p[1]
                            sw.watch(H_v_pt_ibz)
                        if psi_pt_s is not psi_G:
                            del psi_pt_s

            # 3. Optional Hall (in-memory 2->4 spinor lift, ZERO extra WFN read!)
            if want_hall:
                psi_h_2 = (
                    psi_G if nb_hall == nb_max
                    else slice_band_sphere(psi_G, nb_hall, mesh)
                )
                psi_h_4 = lift_band_sphere_to_4spinor(
                    psi_h_2, gtab_wedge.gvecs, kvecs_wedge, bvec_cart,
                    representation=fc_rep.current_lift, mesh=mesh,
                )
                if psi_h_2 is not psi_G:
                    del psi_h_2
                geom_h = SweepGeometry(
                    mesh=mesh, fft_grid=meta.fft_grid,
                    ngkmax=int(psi_h_4.shape[3]), nb=nb_hall,
                    ns=4, nk=n_wedge, cell_volume=float(active_wfn.cell_volume),
                )
                with timing.section("static_gauge_uniform_sweep"):
                    ug = sweep_uniform_current_matrix_elements(
                        psi_h_4, wfn=active_wfn, band_start=0, band_stop=nb_hall,
                        geom=geom_h, bvec=active_wfn.bvec, blat=active_wfn.blat,
                        vnl_setup=vnl_setup, gvecs=gtab_wedge.gvecs,
                        gmask=gtab_wedge.mask, box_index=bidx_wedge,
                        kvecs=kvecs_wedge, kinetic_balance_lift=fc_rep.current_lift,
                    )
                del psi_h_4
                with timing.section("static_gauge_hall_reduce"):
                    hall_tx = _reduce_hall_from_wedge_gamma(
                        ug.gamma_raw, wfn=active_wfn, sym=active_sym, nb=nb_hall,
                        mesh=mesh, vnl_setup=vnl_setup, geom_wedge=geom_h,
                        current_lift=fc_rep.current_lift, star=star,
                        wedge_labels=wedge_labels, wfn_fp=wfn_fp,
                    )
                del ug

            # 4. Optional finite-q SOS block
            finite_q = None
            if with_finite_q and want_dipole:
                from psp.get_dipole_mtxels import compute_finite_q_mtxels, finite_q_iq_list
                iqs = finite_q_iq_list(iq_list, int(active_sym.nk_red))
                with timing.section("finite_q"):
                    (rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq,
                     kminq_idx_kq, n_occ_eff, v_lo, c_hi) = compute_finite_q_mtxels(
                        active_wfn, active_sym, meta, vnl_setup, None,
                        nb=nb_head, bispinor=bispinor_dipole, iq_list=iqs,
                        nv_block=int(nval), nc_block=int(ncond),
                        hubbard=hubbard_setup,
                        progress_fn=(report.progress if report is not None else None),
                        mesh=mesh,
                    )
                finite_q = finite_q_payload(
                    rho_cvkq=rho_cvkq, v_cvkq=v_cvkq, kminq_idx=kminq_idx_kq,
                    iq_list=iqs, n_occ=n_occ_eff, v_lo=v_lo, c_hi=c_hi,
                    alpha_cvkq=alpha_cvkq, ward_residual_cvkq=ward_residual_cvkq,
                )
                del rho_cvkq, v_cvkq, alpha_cvkq, ward_residual_cvkq, kminq_idx_kq

            # 5. Write /kin_ion, /dipole, /parallel_transport (velocity stage), /hall
            #    and root onebody_* attrs through ONE SlabIO(out_path, mode=slab_mode)!
            with timing.section("write_h5"):
                with SlabIO(
                    str(out_p), mode=slab_mode, mesh=mesh,
                    expected_bytes=(expected_bytes if slab_mode == "w" else None),
                ) as io:
                    if want_kin_ion:
                        write_kin_ion(
                            out_p, H_kin_ion, mesh=mesh, nb=nb_kin,
                            star=star_wedge_tables(active_sym),
                            kpoints=star_wedge_kpoints(active_sym),
                            attrs=kin_attrs, io=io, group="kin_ion",
                        )
                    if want_dipole:
                        write_dipole(
                            out_p, H_v_dip, band_energies, mesh=mesh,
                            attrs=dip_attrs, finite_q=finite_q,
                            nb_rows=dipole_nb_rows_eff, io=io, group="dipole",
                            star=dip_star,
                        )
                    if pt_active:
                        psi_pt_vel = (
                            psi_G if nb_pt == nb_max
                            else slice_band_sphere(psi_G, nb_pt, mesh)
                        )
                        pt_vel_err: ValueError | None = None
                        try:
                            pt_collapsed_pos = publish_dft_velocity(
                                out_p,
                                (None if pt_vel_from_dipole else H_v_pt_ibz),
                                psi_pt_vel,
                                wfn=active_wfn, sym=active_sym, geom=geom_pt,
                                gtab_file=gtab_wedge, mesh=mesh, nbands=nb_pt,
                                effective_nspinor=int(meta.nspinor),
                                bispinor=bispinor_dipole,
                                hubbard_provenance=hubbard_stamp,
                                wfn_path=str(wfn_path),
                                vnl_included=(not skip_vnl),
                                rcond=float(pt_rcond),
                                emit=_sidecar_line("onebody.parallel_transport.collapsed_axis"),
                                velocity_kinetic=H_p_pt_ibz,
                                return_collapsed_position=True,
                                k_spec=k_spec_wedge,
                                wedge_labels=wedge_labels,
                                io=io,
                                group="parallel_transport",
                                wfn_fingerprint_str=wfn_fp,
                                write_berry_connection=bool(write_berry_connection),
                                velocity_dft_from_dipole=pt_vel_from_dipole,
                                pt_star=pt_star,
                            )
                        except ValueError as exc:
                            pt_vel_err = exc
                        pt_vel_failed, _, pt_vel_reason = _agree_pt_value_error(pt_vel_err)
                        if pt_vel_failed:
                            if pt_explicit:
                                if pt_vel_err is not None:
                                    raise pt_vel_err
                                raise ValueError(pt_vel_reason)
                            pt_dropped_reason = pt_vel_reason
                            pt_active = False
                            active_components = [
                                c for c in active_components if c != "parallel_transport"
                            ]
                            io.scoped("parallel_transport").stamp_dataset_attrs(
                                "/", {"complete": np.int32(0), "rollback_reason": pt_vel_reason},
                            )
                            log.warning(
                                "onebody.h5:/parallel_transport not written; /kin_ion and /dipole unaffected",
                                extra=message("onebody_pt_dropped", kind="NOTE", lines=(pt_vel_reason,)),
                            )
                        if psi_pt_vel is not psi_G:
                            del psi_pt_vel
                    if want_hall and hall_tx is not None:
                        write_static_gauge_hall_artifact(
                            out_p, hall_tx, mesh_xy=mesh,
                            operator_stamps=hall_operator_stamps(
                                skip_vnl=False, vnl_mode="analytic",
                                kinetic_balance_lift=fc_rep.current_lift,
                            ),
                            io=io, group="hall",
                        )
                    _root_components = tuple(
                        c for c in ONEBODY_COMPONENTS
                        if c in preserved_groups or c in active_components
                    )
                    io.stamp_dataset_attrs(
                        "/",
                        _build_onebody_root_attrs(
                            root_components=_root_components,
                            wfn_fp=wfn_fp,
                            wfn_name=wfn_path.name,
                            input_name=input_path.name,
                            nk_full=nk_full,
                            n_wedge=n_wedge,
                            nb_kin=nb_kin if want_kin_ion else int(existing_nb.get("nb_kin", 0)),
                            nb_head=nb_head if want_dipole else int(existing_nb.get("nb_head", 0)),
                            nb_pt=nb_pt if pt_active else int(existing_nb.get("nb_pt", 0)),
                            active_wfn=active_wfn,
                            mesh=mesh,
                            rank=rank,
                        ),
                    )
            invalidate_onebody_cache(out_p)

            del H_kin_ion, H_p_pt_ibz, finite_q
            if H_v_dip is not H_v_pt_ibz:
                del H_v_dip
            if pt_active:
                if H_v_pt_ibz is not None:
                    per_rank_v_ibz = float(H_v_pt_ibz.nbytes) / max(1, int(mesh.size))
                    if per_rank_v_ibz <= 0.15 * budget_bytes:
                        pt_velocity_ibz_preloaded = H_v_pt_ibz
                # Slice psi_G down to nb_pt BEFORE testing HBM budget so capped PT
                # keeps its small psi_pt resident while freeing full nb_max psi_G!
                psi_pt_keep = (
                    psi_G if nb_pt == nb_max
                    else slice_band_sphere(psi_G, nb_pt, mesh)
                )
                if psi_pt_keep is not psi_G:
                    del psi_G
                per_rank_psi = float(psi_pt_keep.nbytes) / max(1, int(mesh.size))
                if per_rank_psi <= 0.25 * budget_bytes:
                    pt_preloaded_psi = (psi_pt_keep, wedge_labels)
                else:
                    del psi_pt_keep
            else:
                del psi_G
            del H_v_pt_ibz

        # ---- Phase 2: Complete /parallel_transport in mode='a' with rollback safety ----
        pt_capture = CapturedBlock()
        if pt_active:
            pt_comp_err: ValueError | None = None
            try:
                try:
                    complete_parallel_transport(
                        out_p,
                        wfn=active_wfn,
                        sym=active_sym,
                        mesh=mesh,
                        nbands=nb_pt,
                        bispinor=bispinor_dipole,
                        batched_route="auto",
                        eigh_backend="auto",
                        rcond=float(pt_rcond),
                        velocity_only=bool(pt_velocity_only),
                        atol=float(pt_atol),
                        rtol=float(pt_rtol),
                        report=pt_capture,
                        head_nbands=nb_pt_head,
                        preloaded_velocity_kmajor=pt_velocity_preloaded,
                        preloaded_velocity_ibz_kmajor=pt_velocity_ibz_preloaded,
                        pt_star=pt_star,
                        preloaded_collapsed_position=pt_collapsed_pos,
                        preloaded_parent_psi=pt_preloaded_psi,
                        group="parallel_transport",
                        write_berry_connection=bool(write_berry_connection),
                    )
                except ValueError as exc:
                    pt_comp_err = exc
                pt_comp_failed, _, pt_comp_reason = _agree_pt_value_error(pt_comp_err)
                if pt_comp_failed:
                    if pt_explicit:
                        if pt_comp_err is not None:
                            raise pt_comp_err
                        raise ValueError(pt_comp_reason)
                    pt_dropped_reason = pt_comp_reason
                    pt_active = False
                    _rollback_onebody_parallel_transport(
                        str(out_p),
                        active_components=tuple(
                            c for c in ONEBODY_COMPONENTS
                            if c in preserved_groups or c in active_components
                        ),
                        reason=pt_comp_reason,
                        mesh=mesh,
                    )
                    active_components = [c for c in active_components if c != "parallel_transport"]
                    log.warning(
                        "onebody.h5:/parallel_transport rolled back; /kin_ion and /dipole intact",
                        extra=message("onebody_pt_rollback", kind="NOTE", lines=(pt_comp_reason,)),
                    )
            finally:
                del pt_velocity_preloaded, pt_velocity_ibz_preloaded, pt_collapsed_pos, pt_preloaded_psi
                if "psi_G" in locals():
                    del psi_G
                if "psi_pt_keep" in locals():
                    del psi_pt_keep
        else:
            if "psi_G" in locals():
                del psi_G

        # ---- Post-write degeneracy check for /kin_ion ----
        if stages is not None:
            stages.begin(3, "Artifact verification", name="onebody.verify", emit_result=False)
        degeneracy = None
        size_bytes = None
        if want_kin_ion:
            with timing.section("degeneracy_check"):
                size_bytes, degeneracy = _post_write_kin_ion_check_agreed(
                    str(out_p), active_wfn, active_sym, nb_kin, mesh=mesh,
                )
        else:
            from file_io.commit_state import agreed_path_size
            sz = agreed_path_size(str(out_p), mesh=mesh)
            size_bytes = sz if sz >= 0 else None

        sigma_H_tuple = None
        if hall_tx is not None:
            sh_arr = np.asarray(jax.device_get(hall_tx.sigma_H), dtype=np.float64).reshape(3)
            sigma_H_tuple = (float(sh_arr[0]), float(sh_arr[1]), float(sh_arr[2]))

        receipt = OnebodyBuildReceipt(
            out_path=str(out_p),
            components_requested=requested,
            components_written=tuple(active_components),
            wfn_path=str(wfn_path),
            wfn_fingerprint=wfn_fp,
            nb_kin=int(nb_kin) if want_kin_ion else 0,
            nb_head=int(nb_head) if want_dipole else 0,
            nb_pt=int(nb_pt) if pt_active else 0,
            nk_irr=int(n_wedge),
            nk_full=int(nk_full),
            pt_dropped_reason=pt_dropped_reason,
            degeneracy_check=degeneracy,
            sigma_H=sigma_H_tuple,
            size_bytes=size_bytes,
            streamed=streamed_used,
            k_tile=k_tile_used,
            elapsed_s=float(time.monotonic() - t0),
        )

        if log_fn is not None:
            log_fn(
                f"Wrote {out_p.name}: components={','.join(receipt.components_written)} "
                f"(kin={receipt.nb_kin}, head={receipt.nb_head}, pt={receipt.nb_pt}, "
                f"nk={receipt.nk_full}, nrk={receipt.nk_irr}, {receipt.elapsed_s:.2f} s)"
            )

        if report is not None:
            _emit_report_results(
                report, receipt=receipt, out_path=out_p, wfn_path=wfn_path,
                input_path=input_path, pseudos=pseudos,
                pseudo_fallback=(searched[-1] if searched else pseudo_source),
                vnl_setup=vnl_setup, skip_vnl=skip_vnl,
                hubbard_setup=hubbard_setup, pt_capture=pt_capture,
                pt_velocity_only=pt_velocity_only,
            )

        return receipt


_STAGES = (
    ("wavefunction & potentials", "load_wfn", "build_V_loc", "build_V_NL"),
    ("psi(G) sphere read", "load_psi_sphere"),
    ("one-body matrix sweep", "onebody_sweep", "kin_ion", "dipole_sweep"),
    ("Berry curvature", "parallel_transport_velocity", "parallel_transport_links"),
    ("Berry check", "parallel_transport_validation"),
    ("Hall & finite-q", "static_gauge_uniform_sweep", "static_gauge_hall_reduce", "finite_q"),
    ("artifact write & check", "write_h5", "degeneracy_check"),
)


def _emit_report_header_facts(
    report, *, wfn, wfn_path: Path, sym, meta, pseudos: dict, hubbard_in,
    params: dict, input_file: str, sys_dim: int, bispinor: bool,
    requested: tuple[str, ...], nb_kin: int, nb_head: int, nb_pt: int,
    pt_active: bool, skip_vnl: bool, vnl_setup, with_finite_q: bool,
    dipole_band_rows: int,
) -> None:
    from common.input_preflight import InputFileSpec, validate_input_files

    report.environment(wfn=wfn, lines=(
        "Matrix storage : distributed band blocks on the X x Y mesh",
        "Output writer  : unified SlabIO single-pass onebody.h5",
    ))
    method_rows: list[tuple[str, str]] = [
        ("components", ", ".join(requested)),
    ]
    if "kin_ion" in requested:
        method_rows.append(("kin_ion bands", f"{band_range(0, nb_kin)} ({nb_kin} of {int(wfn.nbands)})"))
    if "dipole" in requested:
        op_s = "p (V_NL omitted)" if skip_vnl else "p + i[V_NL, r]"
        if hubbard_in is not None:
            op_s += f" + i[V_U, r] ({hubbard_in.card.formulation})"
        method_rows.append(("dipole", f"{op_s}, bands {band_range(0, nb_head)}"))
        if dipole_band_rows:
            method_rows.append(("dipole rows", band_range(0, dipole_band_rows)))
    if "parallel_transport" in requested:
        method_rows.append((
            "Berry curvature",
            f"enabled, bands {band_range(0, nb_pt)}" if pt_active else "skipped (k-grid/options)",
        ))
    if "hall" in requested:
        method_rows.append(("Hall", f"static-gauge pseudovector, bands {band_range(0, nb_head)}"))
    if with_finite_q:
        method_rows.append(("finite-q SOS", "enabled"))
    report.heading("Method")
    report.emit_lines(kv_block_lines(method_rows))

    kg = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    nb_w = int(np.asarray(wfn.energies).shape[-1])
    specs = [
        InputFileSpec("input deck", str(input_file), kind="deck", required=True),
        InputFileSpec(
            "wavefunctions", str(wfn_path), kind="wfn", required=True,
            note=f"{kg[0]}x{kg[1]}x{kg[2]} ({int(sym.nk_red)} IBZ), {nb_w} bands",
        ),
    ]
    if not skip_vnl or "kin_ion" in requested:
        for el in sorted(pseudos):
            pp_path = getattr(pseudos[el], "_source_path", None)
            if pp_path:
                specs.append(InputFileSpec(
                    f"UPF ({el})", str(pp_path), kind="upf", required=True,
                    note=upf_input_note(pseudos[el]),
                ))
    report.input_files_card(validate_input_files(
        specs, strict=True, stage="onebody.input_preflight",
    ))
    report.electronic_structure(
        wfn=wfn, sym=sym, source_name=wfn_path.name,
        sys_dim=sys_dim, bispinor=bool(bispinor),
        extra_rows=(("symmetries", symmetry_inline_text(sym)),),
        include_time_reversal=False,
    )


def _emit_report_results(
    report, *, receipt: OnebodyBuildReceipt, out_path: Path, wfn_path: Path,
    input_path: Path, pseudos: dict, pseudo_fallback: str,
    vnl_setup, skip_vnl: bool, hubbard_setup, pt_capture, pt_velocity_only: bool,
) -> None:
    emit_file_written(
        out_path.name,
        str(out_path),
        size_bytes=receipt.size_bytes,
        elapsed_s=receipt.elapsed_s,
        dims=f"components [{', '.join(receipt.components_written)}]",
    )
    rows: list[tuple[str, str]] = [
        (out_path.name, f"components: {', '.join(receipt.components_written)}"),
    ]
    if "kin_ion" in receipt.components_written:
        rows.append(("kin_ion", f"bands {band_range(0, receipt.nb_kin)}, {receipt.nk_irr} IBZ k"))
        rows.append(("degeneracy test", degeneracy_check_text(receipt.degeneracy_check)))
    if "dipole" in receipt.components_written:
        rows.append(("dipole", f"bands {band_range(0, receipt.nb_head)}, {receipt.nk_irr} IBZ k ({receipt.nk_full} full-BZ)"))
    if "parallel_transport" in receipt.components_requested:
        pt_txt = parallel_transport_text(
            requested=True,
            written=("parallel_transport" in receipt.components_written),
            lines=pt_capture.lines,
            dropped=receipt.pt_dropped_reason,
            velocity_only=pt_velocity_only,
        )
        if pt_txt:
            rows.append(("Berry curvature", pt_txt))
    if receipt.sigma_H is not None:
        sx, sy, sz = receipt.sigma_H
        rows.append(("Hall sigma_H", f"({sx:+.6e}, {sy:+.6e}, {sz:+.6e}) bohr^-1"))
    if vnl_setup is not None and not skip_vnl:
        soc_lbl = "SOC enabled" if bool(vnl_setup.soc) else "SOC disabled"
        rows.append(("V_NL", f"{int(vnl_setup.total_R)} projectors ({soc_lbl})"))
    report.results(rows)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rt = _ensure_runtime()
    input_path = Path(args.input).resolve()
    out_path = (
        Path(args.output).resolve() if args.output
        else (input_path.parent / ONEBODY_FILENAME).resolve()
    )
    report_path = (
        Path(args.report_file).resolve() if args.report_file
        else out_path.with_name("onebody.out")
    )
    requested = _parse_components(args.components, with_hall=bool(args.with_hall))
    pt_explicit = (
        int(args.pt_bands) > 0
        or bool(args.parallel_transport_velocity_only)
    )
    with RunSession(
        rt, "onebody", PreprocessingProductionReport, str(report_path),
        stages=_STAGES, driver="onebody",
        purpose="unified one-body preprocessing (kin_ion + dipole + Berry curvature)",
    ) as run:
        report = run.report
        report.begin(input_file=str(input_path))
        report.devices(mesh_role="band-matrix axes X x Y")
        with StageSequence(3) as stages:
            receipt = run_onebody_in_process(
                input_file=str(input_path),
                out_path=str(out_path),
                mesh=rt.mesh,
                components=requested,
                with_hall=bool(args.with_hall),
                with_finite_q=bool(args.with_finite_q),
                skip_vnl=bool(args.skip_vnl),
                dipole_band_rows=int(args.dipole_band_rows),
                pt_bands=int(args.pt_bands),
                pseudo_dir=args.pseudo_dir,
                report=report,
                stages=stages,
                sys_dim=args.sys_dim,
                pt_rcond=float(args.parallel_transport_rcond),
                pt_atol=float(args.parallel_transport_validation_atol),
                pt_rtol=float(args.parallel_transport_validation_rtol),
                pt_velocity_only=bool(args.parallel_transport_velocity_only),
                pt_explicit=pt_explicit,
                iq_list=args.iq_list,
            )
        run.complete(files=[
            ("one-body bundle", "written", receipt.out_path),
            ("wavefunctions", "read", receipt.wfn_path),
            ("input deck", "read", str(input_path)),
        ])
    return 0


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_parser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


__all__ = [
    "OnebodyBuildReceipt",
    "build_argparser",
    "build_parser",
    "cli_main",
    "main",
    "run_onebody_in_process",
]


if __name__ == "__main__":
    cli_main()
