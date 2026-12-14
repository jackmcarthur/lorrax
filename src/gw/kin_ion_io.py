#!/usr/bin/env python3
"""Kinetic and ionic Hamiltonian preprocessing: ``kin_ion.h5``.

    ⟨mk|T + V_loc + V_NL|nk⟩  on the star wedge, one band-sharded k-scan
                              (``common.mtxel_sweep``), written through SlabIO
                              (``file_io.kin_ion.write_kin_ion``)

The file holds the pristine mean-field operator only.  The Hartree field is
``gw.hartree.direct_field_matrices``, built live by the GW driver.

Usage:
  python -m gw.kin_ion_io -i lorrax.in -o kin_ion.h5

The file always covers the protected bands [0, n_occ + ncond), with
``nval``/``ncond`` or ``number_bands_protected`` resolved as GW resolves them.
"""

from __future__ import annotations

import argparse
import os


def build_argparser() -> argparse.ArgumentParser:
    """The CLI's argument parser.

    Split out of :func:`main` so the CLI contract is pinnable by a unit
    test without running the generator, and kept ABOVE the startup call
    so ``--help`` can reach it without one (:mod:`runtime.cli_seam`).
    """
    argp = argparse.ArgumentParser(description="Chunked kin+ion computation")
    argp.add_argument("-i", "--input", required=True, help="cohsex / GW input file")
    argp.add_argument("-o", "--output", "--out", dest="output", default=None,
                      help="output HDF5 (default: kin_ion.h5)")
    argp.add_argument("--report-file", default=None,
                      help="human-readable report (default: kin_ion.out beside output)")
    argp.add_argument("--sys_dim", "--sys-dim", dest="sys_dim", type=int, default=None,
                      help="confirm the DFT boundary: 0, 2, or 3; QE XML owns it "
                           "when bound, otherwise the input deck does.")
    argp.add_argument("--pseudo_dir", "--pseudo-dir", dest="pseudo_dir", default=None,
                      help="directory containing *.upf files (default: input file dir)")
    # SOC projector selection is automatic: QE metadata when available,
    # scalar for nspinor=1, otherwise a wavefunction measurement.
    return argp


build_parser = build_argparser


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_argparser())


# ---- join the distributed world BEFORE anything touches XLA ------------
# THE startup call (runtime module docstring): env defaults, fail-fast
# hook, jax.distributed, CPU fallback, the run's clique-warmed ('x','y')
# mesh, compile cache, rank-0 report.  ``jax.distributed.initialize()``
# refuses to run once the XLA backend is up, and the import graph below
# (``psp.*``) reaches jax; ``runtime`` itself imports no jax, and the call
# is idempotent — which is what makes this safe under
# ``gw.sigma_dispatch``'s LAZY import of this module from inside an
# already-started driver: there it returns the existing stack.
from runtime import debug_print, initialize_communicator_stack  # noqa: E402
from common.log import get_logger
import common.timing as timing
from runtime.run_session import RunSession                      # noqa: E402

log = get_logger(__name__)

from typing import TYPE_CHECKING  # noqa: E402

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "np", "jnp", "h5py", "Meta", "process_rank_world",
    "PreprocessingProductionReport", "StageSequence", "kin_ion_result_rows",
    "kv_block_lines", "emit_file_written", "emit_milestone",
    "symmetry_inline_text",
    "soc_text", "spin_text", "stage_row", "Setting", "LoopProgress",
    "band_range", "pseudopotential_file_rows", "WfnLoader",
    "star_wedge_kpoints", "write_kin_ion", "dft_sys_dim",
    "BispinorGWMode", "LorraxConfig", "coerce_bispinor_gw_mode",
    "read_cohsex_input", "load_pseudopotentials", "build_atom_pp_assignments",
    "padded_gvectors", "build_local_ionic_potential_on_G_total",
    "validate_operator_inputs", "vnl_ops",
    "star_wedge_rows", "star_tables", "broadcast_ibz_to_full_bz",
    "ExactHartreeMatrices", "compute_hartree_matrix",
    "_wedge_sweep_kspec", "_wedge_density_occupations",
    "_gather_indexed_blocks", "_psum_replicate",
    "replicate_to_mesh", "sweep_local_k",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jnp = h5py = Meta = process_rank_world = _LAZY
    PreprocessingProductionReport = StageSequence = kin_ion_result_rows = _LAZY
    kv_block_lines = emit_file_written = emit_milestone = _LAZY
    symmetry_inline_text = _LAZY
    soc_text = spin_text = stage_row = Setting = LoopProgress = _LAZY
    band_range = pseudopotential_file_rows = WfnLoader = _LAZY
    star_wedge_kpoints = write_kin_ion = dft_sys_dim = _LAZY
    BispinorGWMode = LorraxConfig = coerce_bispinor_gw_mode = _LAZY
    read_cohsex_input = load_pseudopotentials = build_atom_pp_assignments = _LAZY
    padded_gvectors = build_local_ionic_potential_on_G_total = _LAZY
    validate_operator_inputs = vnl_ops = _LAZY
    star_wedge_rows = star_tables = broadcast_ibz_to_full_bz = _LAZY
    ExactHartreeMatrices = compute_hartree_matrix = _LAZY
    _wedge_sweep_kspec = _wedge_density_occupations = _LAZY
    _gather_indexed_blocks = _psum_replicate = _LAZY
    replicate_to_mesh = sweep_local_k = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax.numpy as jnp
    import h5py
    from common import Meta
    from common.collectives import (
        gather_indexed_blocks as _gather_indexed_blocks,
        process_rank_world,
        psum_replicate as _psum_replicate,
        replicate_to_mesh,
        sweep_local_k,
    )
    from common.preprocessing_output import (
        PreprocessingProductionReport, StageSequence, kin_ion_result_rows,
        kv_block_lines, soc_text, spin_text, stage_row,
    )
    from common.production_report import emit_file_written, emit_milestone
    from common.report_blocks import Setting, symmetry_inline_text
    from common.progress import LoopProgress
    from common.scientific_output import (
        band_range, pseudopotential_file_rows,
    )
    from wfn_loader import WfnLoader
    from file_io.kin_ion import (
        broadcast_star_wedge as broadcast_ibz_to_full_bz,
        star_wedge_kpoints,
        write_kin_ion,
    )
    from file_io.qe_save_reader import dft_sys_dim
    from gw.gw_config import (
        BispinorGWMode,
        LorraxConfig,
        coerce_bispinor_gw_mode,
        read_lorrax_input as read_cohsex_input,
    )
    from gw.hartree import (
        ExactHartreeMatrices,
        direct_field_matrices as compute_hartree_matrix,
        star_wedge_kspec as _wedge_sweep_kspec,
        wedge_density_occupations as _wedge_density_occupations,
    )
    from psp.pseudos import load_pseudopotentials, build_atom_pp_assignments
    from psp.dft_operators import padded_gvectors
    from psp.radial.build_projectors_qe import build_local_ionic_potential_on_G_total
    from psp.operator_checks import validate_operator_inputs
    import psp.vnl_ops as vnl_ops
    from symmetry_maps import star_wedge_rows, star_wedge_tables as star_tables

    _ns = locals()
    for _k in _DEFERRED_EXPORTS:
        globals().setdefault(_k, _ns[_k])
    _DEPS_LOADED = True


def _ensure_runtime():
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = initialize_communicator_stack(print_fn=debug_print)
    _load_deps()
    return RUNTIME


def _init_rank_world():
    _ensure_runtime()
    return process_rank_world()


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _resolve_against(path: str, base_dir: str) -> str:
    return path if os.path.isabs(path) else os.path.join(base_dir, path)


# ---- artifact provenance ---------------------------------------------------
# A kin_ion.h5 with no stamp of WHAT it was made from is how a stale
# committed fixture survived a month of green tests.  WFN identity is owned
# by ``common.parallel_transport.wfn_fingerprint``; this module owns only its
# generator-commit stamp.

def _read_git_head_short(start_dir: str, *, short_len: int = 9) -> str:
    """Resolve the short HEAD commit hash directly from ``.git`` files (no fork).

    Handles standard clones, git worktrees (``.git`` file with ``gitdir:`` and
    optional ``commondir``), detached HEADs, loose refs, and ``packed-refs``.
    """
    cur = os.path.abspath(start_dir)
    dot_git = None
    while True:
        candidate = os.path.join(cur, ".git")
        if os.path.exists(candidate):
            dot_git = candidate
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return "unknown:not-a-git-checkout"
        cur = parent

    if os.path.isdir(dot_git):
        git_dir = dot_git
        common_dir = dot_git
    else:
        with open(dot_git, "r", encoding="utf-8") as fh:
            first = fh.readline().strip()
        if not first.startswith("gitdir:"):
            return "unknown:not-a-git-checkout"
        raw_gd = first[len("gitdir:"):].strip()
        git_dir = os.path.normpath(os.path.join(os.path.dirname(dot_git), raw_gd))
        common_file = os.path.join(git_dir, "commondir")
        if os.path.isfile(common_file):
            with open(common_file, "r", encoding="utf-8") as fh:
                raw_cd = fh.readline().strip()
            common_dir = os.path.normpath(os.path.join(git_dir, raw_cd))
        else:
            common_dir = git_dir

    head_path = os.path.join(git_dir, "HEAD")
    if not os.path.isfile(head_path):
        return "unknown:missing-head"
    with open(head_path, "r", encoding="utf-8") as fh:
        head = fh.readline().strip()

    sha = None
    if head.startswith("ref:"):
        ref_name = head[len("ref:"):].strip()
        for base in (git_dir, common_dir):
            ref_path = os.path.join(base, *ref_name.split("/"))
            if os.path.isfile(ref_path):
                with open(ref_path, "r", encoding="utf-8") as fh:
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
                        if len(parts) == 2 and parts[1] == ref_name:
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
    """Commit of the SOURCE TREE THIS MODULE RAN FROM — not the cwd's.

    Reads ``.git/HEAD`` (and loose/packed refs, including git worktree
    ``gitdir``/``commondir`` indirection) directly in-process with ZERO
    ``subprocess``/``fork`` under live GPU page tables.  Falls back to
    ``'unknown:<reason>'`` rather than an empty string or a fake hash.
    """
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return _read_git_head_short(src)
    except Exception as exc:                                  # noqa: BLE001
        return f"unknown:{type(exc).__name__}"


def _kin_ion_provenance(*, args, wfn, wfn_path, sym, meta, nb, nk_irr,
                        sys_dim, ctx, pseudos, nval, ncond, nband, bispinor,
                        vnl_setup, rank) -> dict:
    """The ``kin_ion`` dataset's attributes: what it is and what made it.

    ``nk`` is the LOGICAL full-BZ count every consumer means by nk; ``nrk``
    is the stored star-wedge row count.  ``soc`` and ``soc_provenance``
    record which V_NL projectors were built (``nspinor`` alone does not
    say).  ``wfn_fingerprint``, ``ngkmax`` and ``generator_commit`` say what
    the file was made from: ``wfn_file`` is a basename and identifies
    nothing.  ``generator_commit`` forks git (~1 s), so only rank 0, whose
    copy is the one SlabIO lands, computes it.
    """
    _load_deps()
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME, wfn_fingerprint)
    return {
        "description": "T + V_loc + V_NL matrix elements",
        "nk": sym.nk_tot,
        "nb": nb,
        "sys_dim": sys_dim,
        "truncation_2d": ctx.truncation_2d,
        "pseudopotentials": str(list(pseudos.keys())),
        "input_file": os.path.basename(args.input),
        "wfn_file": os.path.basename(wfn_path),
        "nval": nval,
        "ncond": ncond,
        "nband_input": nband,
        "nelec_bands": int(wfn.nelec),
        "bispinor": bool(bispinor),
        "nspinor": int(wfn.nspinor),
        "soc": bool(vnl_setup.soc) if vnl_setup is not None else False,
        "soc_provenance": (vnl_setup.soc_provenance if vnl_setup is not None
                           else "no projector setup"),
        "fft_grid": np.asarray(meta.fft_grid, dtype=np.int32),
        "ngkmax": int(wfn.ngkmax),
        "wfn_fingerprint": wfn_fingerprint(wfn),
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "generator_commit": _generator_commit() if rank == 0 else "",
        "nrk": int(nk_irr),
        "k_set_computed": "ibz",
    }


#: The report's major-stage table: hierarchical ``(label, children | sections...)``.
_STAGES = (
    ("wavefunction input", "load_wfn"),
    ("psi(G) sphere read", "load_psi_sphere"),
    ("ionic potentials", (
        ("local ionic potential", "build_V_loc"),
        ("nonlocal projectors", "build_V_NL"),
    )),
    ("T + ionic matrix", "kin_ion"),
    ("artifact write", "write_h5"),
    ("degeneracy check", "degeneracy_check"),
)


def _report_run_facts(report, *, wfn, wfn_path, sym, meta, ctx, params, bispinor,
                      sys_dim, sys_dim_source, nb_eff, nval, nb_window,
                      input_file: str | None = None) -> None:
    """Compact METHOD, INPUT FILES, WAVEFUNCTIONS, MEMORY PLAN (print-only)."""
    _load_deps()
    from common.input_preflight import InputFileSpec, validate_input_files
    from common.memory_plan import build_kin_ion_memory_plan, device_memory_limits
    from psp.pseudos import upf_input_note
    deck_mem_gb = float((params or {}).get("memory_per_device_gb") or 0.0)
    if deck_mem_gb > 0.0:
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb(deck_mem_gb)
    report.environment(wfn=wfn, lines=(
        "Matrix storage : distributed band blocks on the X x Y mesh",
        "Output writer  : SlabIO collective write from the band shards",
    ))
    report.heading("Method")
    report.emit_lines(kv_block_lines((
        ("operator", "T + V_loc + V_NL"),
        ("bands", f"[1:{nb_eff}] ({nb_eff} of {int(wfn.nbands)})"),
    )))
    _kg = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    _nb = int(np.asarray(wfn.energies).shape[-1])
    _specs: list[InputFileSpec] = []
    if input_file:
        _specs.append(InputFileSpec("input deck", str(input_file), kind="deck", required=True))
    _specs.append(InputFileSpec(
        "wavefunctions", str(wfn_path), kind="wfn", required=True,
        note=f"{_kg[0]}x{_kg[1]}x{_kg[2]} ({int(sym.nk_red)} IBZ), {_nb} bands",
    ))
    for _el in sorted(ctx.pseudos):
        _p_path = getattr(ctx.pseudos[_el], "_source_path", None)
        if _p_path:
            _specs.append(InputFileSpec(
                f"UPF ({_el})", str(_p_path), kind="upf", required=True,
                note=upf_input_note(ctx.pseudos[_el]),
            ))
    report.input_files_card(validate_input_files(
        _specs, strict=True, stage="kin_ion.input_preflight",
    ))
    report.electronic_structure(
        wfn=wfn, sym=sym, source_name=os.path.basename(str(wfn_path)),
        sys_dim=sys_dim, bispinor=bool(bispinor),
        extra_rows=(("symmetries", symmetry_inline_text(sym)),),
        include_time_reversal=False,
    )
    budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(report.runtime)
    fft_g = tuple(int(v) for v in meta.fft_grid)
    plan = build_kin_ion_memory_plan(
        nk_irr=int(sym.nk_red), nb=int(nb_eff),
        nspinor=int(getattr(wfn, "nspinor", 1) or 1),
        ngkmax=int(getattr(wfn, "ngkmax", 0) or 0),
        fft_points=fft_g[0] * fft_g[1] * fft_g[2],
        mesh_shape=mesh_shape, budget_bytes=budget_b, limit_bytes=limit_b,
        total_bytes=total_b, backend=backend,
        linalg=str((params or {}).get("linalg") or "auto"),
    )
    report.memory_plan(plan)


def _degeneracy_check(out_path, wfn, sym, nb_eff) -> dict:
    """Rank 0: does the written operator have the symmetry of these
    wavefunctions?  (``psp.operator_checks.check_degeneracy_consistency``)"""
    _load_deps()
    from file_io.commit_state import open_h5_settled
    from psp.operator_checks import check_degeneracy_consistency
    en = np.asarray(wfn.energies)
    en = en[0] if en.ndim == 3 else en          # (nk, nb), Ry
    with open_h5_settled(out_path, "r") as h5:
        return check_degeneracy_consistency(
            h5["kin_ion"], en[star_wedge_rows(sym)[0], :nb_eff],
            label="kin_ion (T+V_loc+V_NL)")


def main(argv=None):
    args = build_argparser().parse_args(argv)
    rank, world = _init_rank_world()
    input_dir = os.path.dirname(os.path.abspath(args.input))
    out_path = args.output or os.path.join(input_dir, "kin_ion.h5")
    report_path = (os.path.abspath(args.report_file) if args.report_file else
                   os.path.join(os.path.dirname(os.path.abspath(out_path)),
                                "kin_ion.out"))
    with RunSession(RUNTIME, "kin_ion", PreprocessingProductionReport,
                    report_path, stages=_STAGES,
                    driver="kin-ion",
                    purpose="kinetic & ionic Hamiltonian matrix elements") as run, \
            StageSequence(3) as stages:
        report = run.report
        report.begin(input_file=args.input)
        report.devices(mesh_role="band-matrix axes X x Y")

        # ---- parse input: the deck is the single source of truth ----
        # The deck owns the band/spinor request and screening convention.
        # The authenticated QE source owns the DFT operator boundary; a CLI
        # flag can only confirm that fact (or the legacy deck fallback).
        params = read_cohsex_input(args.input)
        from gw.gw_config import _DECK_NAMED_KEYS, require_deck_keys
        require_deck_keys(params[_DECK_NAMED_KEYS], "band_request")
        wfn_path = _resolve_against(params.get("wfn_file", "WFN.h5"), input_dir)

        sys_dim_file = params.get("sys_dim")

        log.debug(f"Loading WFN: {os.path.basename(wfn_path)}")
        # The module-top ``initialize_communicator_stack()`` already built and
        # clique-warmed the run's mesh; handing it to the loader is what lets
        # ``backend=auto`` pick the collective phdf5 read at P>1 instead of
        # the per-rank eager h5py read (scorecard BD.2 — htransform already
        # did this, dipole/kin-ion/kmeans did not).
        mesh_xy = RUNTIME.mesh
        with timing.section("load_wfn"):
            wfn = WfnLoader(wfn_path, mesh=mesh_xy)
            sym = wfn.symmetry()
        sys_dim = dft_sys_dim(
            wfn, fallback=int(sys_dim_file if sys_dim_file is not None else
                              (args.sys_dim if args.sys_dim is not None else 3)))
        if args.sys_dim is not None and int(args.sys_dim) != sys_dim:
            raise SystemExit(
                f"--sys_dim {args.sys_dim} contradicts the DFT boundary sys_dim={sys_dim}; "
                "the bound QE XML owns the DFT boundary, with the deck as legacy fallback.")

        # nval/ncond as gw_jax resolves them (``LorraxConfig.with_band_request``:
        # ``number_bands_protected`` sets nval = nelec, ncond = total - nelec).
        bands = LorraxConfig.from_input_file(
            args.input, print_fn=lambda *_a, **_k: None,
            resolve_hardware=False).with_band_request(
                wfn, print_fn=lambda *_a, **_k: None)
        nval, ncond = int(bands.nval), int(bands.ncond)
        nband = int(params.get("nband", 100))
        bispinor = bool(params.get("bispinor", False))
        bispinor_gw_mode = coerce_bispinor_gw_mode(
            params.get("bispinor_gw", "bare_transverse"))
        if (bispinor_gw_mode is BispinorGWMode.FULL_STATIC_COHSEX
                and not bispinor):
            raise SystemExit(
                f"bispinor_gw={bispinor_gw_mode.value} requires "
                "bispinor=true; the selector does not enable spatial-current "
                "channels implicitly.")
        # Band window the GW run will actually ask for: ``load_kin_ion_submatrix``
        # reads [b_id_0, b_id_3) = [0, nelec + ncond).  The file covers
        # exactly that window (the ``-n``/``--nb`` widening was removed
        # 2026-10-21): the sweep loads ψ(G) for every band it writes, and
        # ``nband`` (the polarizability window) is read by no consumer
        # (CrI3 24x24: 750 bands is 112 GB of ψ(G), 208 are read).
        nb_window = int(wfn.nelec) + ncond
        nb_eff = max(1, min(int(wfn.nbands), nb_window))
        if nb_eff < nb_window:
            raise SystemExit(
                f"{os.path.basename(wfn_path)} only has {int(wfn.nbands)} bands but "
                f"the deck's sigma window needs {nb_window}."
            )
        meta = Meta.from_system(wfn, sym, nval, ncond, nb_eff, 0, bispinor)
        nx, ny, nz = meta.fft_grid
        # ρ (and hence V_H) lives on the ψ FFT box, which for a BGW WFN is
        # already the ecutrho grid — do NOT let a stale ``grid_rho`` attribute
        # push the density onto a different mesh than ``compute_local_V_k``.
        if getattr(wfn, 'grid_rho', None) is not None and (
            tuple(int(x) for x in wfn.grid_rho) != tuple(int(x) for x in meta.fft_grid)
        ):
            raise SystemExit(
                f"wfn.grid_rho={tuple(wfn.grid_rho)} != FFT box {tuple(meta.fft_grid)}"
            )
        log.debug(f"Bands: {nb_eff} (deck nband={nband}, sigma window needs {nb_window}), "
                  f"FFT grid: {meta.fft_grid}, k-points: {sym.nk_tot}")
        log.debug(f"sys_dim: {sys_dim}   bispinor: {bispinor}   "
                  f"bispinor_gw: {bispinor_gw_mode.value}   "
                  f"nspin/nspinor: {int(getattr(wfn, 'nspin', 1))}/{int(wfn.nspinor)}")
        log.debug(f"nval={nval} ncond={ncond} nelec(bands)={int(wfn.nelec)}")

        # ---- load pseudopotentials ----
        pseudo_dir = args.pseudo_dir or input_dir
        pseudo_source = os.path.abspath(pseudo_dir)
        pseudos = load_pseudopotentials(pseudo_dir)
        if not pseudos:
            # Also try the QE subdirectory (common sandbox layout)
            for fallback in [os.path.join(input_dir, '..', 'qe', 'scf'),
                             os.path.join(input_dir, '..', 'qe', 'nscf')]:
                pseudos = load_pseudopotentials(fallback)
                if pseudos:
                    pseudo_source = os.path.abspath(fallback)
                    log.debug(f"Found pseudopotentials in {fallback}")
                    break

        # ---- validate (will raise if pseudos missing or sys_dim invalid) ----
        ctx = validate_operator_inputs(
            pseudos=pseudos, wfn=wfn, sys_dim=sys_dim,
            caller="kin_ion_io",
        )
        log.debug(f"Coulomb truncation: {'2D slab' if ctx.truncation_2d else '3D bulk'}")
        _report_run_facts(
            report, wfn=wfn, wfn_path=wfn_path, sym=sym, meta=meta, ctx=ctx,
            params=params, bispinor=bispinor, sys_dim=sys_dim, sys_dim_source=(
                "QE" if wfn.resolve_qe_symmetry() is not None else
                "deck" if sys_dim_file is not None else
                "cli" if args.sys_dim is not None else "default"),
            nb_eff=nb_eff, nval=nval, nb_window=nb_window,
            input_file=args.input)

        # ---- build V_loc on the FFT grid (k-independent) ----
        # Use GPU-accelerated ``psp.ionic_gspace.build_ionic_and_core`` on rank 0
        # and broadcast across ranks via ``psum_replicate`` when world > 1,
        # eliminating P× replicated CPU SciPy Hankel transforms.
        stages.begin(1, "Ionic potentials", name="kin_ion.potentials", emit_result=False)
        log.debug("Building V_loc...")
        with timing.section("build_V_loc") as _sec_vloc:
            from psp.ionic_gspace import build_ionic_and_core
            from psp.pseudos import symbol_to_Z
            present_Z = {int(z) for z in np.asarray(wfn.atom_types).ravel()}
            live_pseudos = {
                el: p for el, p in pseudos.items()
                if symbol_to_Z(el) in present_Z
            }
            if not live_pseudos:
                V_loc_r = jnp.zeros((nx, ny, nz), dtype=jnp.float64)
            else:
                # Run identically on all ranks so every process executes the exact same
                # JAX Hankel compile sequence (INVARIANTS 21 cross_rank_compile_agreement).
                # need_core=False: kin_ion discards rho_core_r, skipping its IFFT & host sync.
                V_loc_r = jnp.asarray(
                    build_ionic_and_core(
                        wfn, live_pseudos, (nx, ny, nz),
                        truncation_2d=ctx.truncation_2d,
                        need_core=False)[0],
                    dtype=jnp.float64)

        vnl_setup = None
        _sec_vnl_elapsed = 0.0
        if pseudos:
            log.debug("Building unified V_NL setup...")
            # Which PROJECTORS get built — j-resolved (spin-orbit) or j-averaged
            # (scalar-relativistic) — is read from QE's <spinorbit> inside
            # ``build_vnl_setup`` (psp.vnl_ops.resolve_soc_mode).  ``kin_ion``
            # never computes dZ, so ``derivatives=False`` skips H_{l+1}.
            with timing.section("build_V_NL") as _sec_vnl:
                vnl_setup = vnl_ops.build_vnl_setup(
                    wfn,
                    sym,
                    meta,
                    pseudos,
                    nspinor=int(wfn.nspinor),
                    derivatives=False,
                )
            _sec_vnl_elapsed = float(getattr(_sec_vnl, "elapsed", 0.0) or 0.0)

        soc_lbl = ("SOC enabled" if (vnl_setup is not None and bool(vnl_setup.soc))
                   else "SOC disabled" if vnl_setup is not None else "none")
        n_proj = int(getattr(vnl_setup, "total_R", 0) or 0) if vnl_setup is not None else 0
        vnl_desc = (f"{n_proj} projectors ({soc_lbl})" if n_proj else soc_lbl)
        emit_milestone(
            "Built V_loc and V_NL projectors",
            elapsed_s=float(getattr(_sec_vloc, "elapsed", 0.0) or 0.0) + _sec_vnl_elapsed,
            details=(
                ("grid", f"{nx} x {ny} x {nz}"),
                ("V_NL", vnl_desc),
            ),
        )

        stages.begin(2, "T + V_loc + V_NL matrix", name="kin_ion.matrix", emit_result=False)
        k_spec, _, nk_irr = _wedge_sweep_kspec(wfn, sym)

        # ---- compute kin+ion: ONE k-scan, bands sharded over every rank -----
        # ``kin_ion`` stays pristine T + V_loc + V_NL.  The k-partitioned
        # route boxed a whole k's bands on one rank and stopped scaling at
        # P = nk.  Here the three terms are summed ON THE KET
        # (``sum_operators``) so ⟨m|T+V_loc+V_NL|n⟩ is ONE sweep with one
        # all-to-all and one slab GEMM, not three of each.
        #
        #   T       |k+G|² ψ            diagonal in G: applied on the G slab
        #   V_loc   F[V(r) F⁻¹ψ]        the only real-space excursion (band layout)
        #   V_NL    Z E Z† ψ            separable: c† E c on slab projections
        #
        # ``get_kin_ion_k`` is left in place — it is the per-k local-plan
        # kernel the sweep is gated against.
        from common.mtxel_sweep import (SweepGeometry, kinetic_operator,
                                        local_potential_operator, sum_operators,
                                        sweep_matrix_elements, vnl_operator)
        from common.wfn_layout import band_sphere_spec
        #
        # THE k-SET IS THE STAR WEDGE, and so is the WRITTEN table
        # (docs/architecture/symmetry_register.md §8: the conjugation the
        # time-reversed rows need, and why the WFN's own k-set is NOT the
        # wedge on every deck).  T, V_loc and
        # V_NL are built from the lattice and the atomic positions, so they are
        # exactly symmetric by construction and this is the sweep the argument
        # fits most cleanly.  No CONSUMER of ``kin_ion.h5`` sees the k-set
        # either: ``file_io.kin_ion`` unfolds on read and still hands back
        # ``(nk_tot, nb, nb)`` in full-BZ order.
        gtab = padded_gvectors(wfn, k=k_spec)
        # The band-sharded sphere read is this driver's largest single cost at
        # production size (VI3 12x12, 360 bands: ~53 s of a 75 s run at P16,
        # runs/runtime/mtxel_sweep_20260923 b01), so it is its own timed stage;
        # the sync keeps the device transfer inside it rather than in kin_ion.
        with timing.section("load_psi_sphere"):
            psi_G = wfn.load(bands=(0, nb_eff), k=k_spec,
                             sharding=band_sphere_spec())
            psi_G.block_until_ready()
        geom = SweepGeometry(mesh=mesh_xy, fft_grid=meta.fft_grid,
                             ngkmax=int(psi_G.shape[3]), nb=nb_eff,
                             ns=int(psi_G.shape[2]), nk=nk_irr,
                             cell_volume=float(wfn.cell_volume))
        terms = [kinetic_operator(geom, np.asarray(wfn.bdot, dtype=float)),
                 local_potential_operator(geom, V_loc_r)]
        if vnl_setup is not None:
            terms.append(vnl_operator(geom, vnl_setup))
        log.debug(f"\n⟨mk|T+V_loc+V_NL|nk⟩: one k-scan over {nk_irr} STAR-WEDGE "
               f"k-points (broadcast to {sym.nk_tot} full-BZ k), "
               f"{geom.nb} bands sharded over P={world}...")
        # ONE ``kin_ion`` timing section around the WHOLE sweep, count 1 — not
        # one per k.  A per-k section would time the dispatch and attribute the
        # compute to whoever happened to block next.
        with timing.section("kin_ion") as sweep:
            H_kin_ion = sweep_matrix_elements(
                psi_G, operator=sum_operators(*terms), geom=geom,
                gvecs=gtab.gvecs, gmask=gtab.mask,
                box_index=wfn.box_index(k=k_spec),
                # The WFN loader's paired k representative for these exact G rows,
                # for the same reason as the V_H sweep above.
                kvecs=gtab.kvecs)
            sweep.watch(H_kin_ion)
        del psi_G
        emit_milestone(
            "Formed T + V_loc + V_NL matrix elements in G-space",
            elapsed_s=getattr(sweep, "elapsed", None),
            details=(
                ("shape", f"{int(nk_irr)} IBZ k x ({nb_eff} x {nb_eff}) bands"),
            ),
        )

        # ---- write: SlabIO from the sweep's shards --------------------------
        # The star-wedge slab, not its full-BZ broadcast: the reader unfolds
        # (file_io.kin_ion).  No rank gathers the (n_orbits, nb, nb) table.
        stages.begin(3, "Artifact write and operator check", name="kin_ion.write", emit_result=False)
        log.debug(f"\nWriting to {out_path}...")
        with timing.section("write_h5") as _sec_wh5:
            write_kin_ion(
                out_path, H_kin_ion, mesh=mesh_xy, nb=nb_eff,
                star=star_tables(sym), kpoints=star_wedge_kpoints(sym),
                attrs=_kin_ion_provenance(
                    args=args, wfn=wfn, wfn_path=wfn_path, sym=sym, meta=meta,
                    nb=nb_eff, nk_irr=nk_irr, sys_dim=sys_dim, ctx=ctx,
                    pseudos=pseudos, nval=nval, ncond=ncond, nband=nband,
                    bispinor=bispinor, vnl_setup=vnl_setup, rank=rank))
        del H_kin_ion
        emit_file_written(
            os.path.basename(out_path),
            os.path.abspath(out_path),
            size_bytes=os.path.getsize(out_path) if os.path.exists(out_path) else None,
            elapsed_s=getattr(_sec_wh5, "elapsed", None),
            dims=f"{int(nk_irr)} IBZ k x ({nb_eff} x {nb_eff})",
        )

        # ---- DOES THIS OPERATOR HAVE THE SYMMETRY OF THESE WAVEFUNCTIONS? ----
        # The detector that needs no metadata: on every degenerate manifold
        # of the WFN eigenvalues, T+V_loc+V_NL must be a multiple of the
        # identity (psp.operator_checks).  It reads the WRITTEN wedge rows'
        # manifold blocks, paired with the same WFN rows the sweep read.
        with timing.section("degeneracy_check"):
            degeneracy = (_degeneracy_check(out_path, wfn, sym, nb_eff)
                          if rank == 0 else None)
        stages.end()

        log.debug(f"Wrote {os.path.basename(out_path)}: kin_ion "
                  f"{(int(nk_irr), nb_eff, nb_eff)} on the star wedge "
                  f"({sym.nk_tot / max(int(nk_irr), 1):.2f}x compression), "
                  f"sys_dim={sys_dim}; V_H is not stored.")
        report.results(kin_ion_result_rows(
            out_name=os.path.basename(out_path), bands=f"[1:{nb_eff}]",
            nk_stored=int(nk_irr), nk_full=int(sym.nk_tot),
            soc=vnl_desc, degeneracy=degeneracy))
        run.complete(files=[
            ("mean-field matrices", "written", out_path),
            ("wavefunctions", "read", wfn_path),
            *pseudopotential_file_rows(pseudos, fallback=pseudo_source),
            ("input deck", "read", args.input),
        ])
    return 0


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_argparser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


if __name__ == "__main__":
    cli_main()
