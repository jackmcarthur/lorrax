"""Renamed names: the one table of old spellings and what replaced them.

A rename changes a deck key, a deck value, a command-line flag or a name
written to disk.  Every row maps the OLD spelling to the NEW one.

Decks and command lines are NOT aliased (owner, 2026-10-21): an old deck key,
deck value or flag refuses with one line, "`old` is now `new`" (or "`old` was
removed: ..."), and the user edits the input.  The tables below are the hint
table for those refusals.  Names on disk are different: an HDF5 dataset, a
schema string or a run-directory suffix inside an existing restart is data, not
input, so :data:`DISK_NAMES` keeps the old spelling readable, with one NOTE.

A row is either the new name (a string) or a :class:`Rename`, which adds a note
to the refusal.  ``Rename("")`` means the name was removed; its note says why
or what to use.  A :data:`CLI_FLAGS` row whose new name does not start with
``--`` names a deck key: the setting moved from the command line into the deck.

This module lives in ``runtime`` (the bottom layer, stdlib only) so that the
argv hook every driver runs at start-up (``runtime.read_verbose_switches``)
can refuse old flags before any parser sees them; every layer may import it.

The source tree is renamed with ``tools/rename_sweep.sh``; docs/dev/renaming.md has
the procedure.  A row may be dropped once nobody can still be carrying the old
spelling.  This file is never swept, so the old spellings below survive every
sweep.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("lorrax.runtime.renames")


@dataclass(frozen=True)
class Rename:
    """One renamed name.

    ``new``: the new name; empty when the name was removed.  ``note``: appended
    to the refusal (what else changed, or why a removed name has no successor).
    """

    new: str
    note: str = ""


#: Deck keys: {(deck, old key): new key or Rename}.  ``deck`` is ``"gw"`` (the
#: GW deck's ``[cohsex]`` section, also read by the drivers that share it) or
#: ``"td"`` (the TD-aGW TOML deck, dotted keys such as ``lorrax.collision``).
DECK_KEYS: dict[tuple[str, str], str | Rename] = {
    # 2026-10-21, BerkeleyGW names for the fine grid (absorption.x's WFN_fi,
    # kgrid.x's grid; kgrid_fine_shift is its dk) and the htransform utility's
    # fine window (counted from the occupied boundary, as absorption.x's).
    ("gw", "bse_k_grid"): "kgrid_fine",
    ("gw", "kgrid_fi"): "kgrid_fine",
    ("gw", "wfn_fi_min"): Rename("number_val_bands_fine", "valence bands below the "
                                 "occupied boundary, not a 0-based band index"),
    ("gw", "wfn_fi_max"): Rename("number_cond_bands_fine", "conduction bands above the "
                                 "occupied boundary, not a 0-based band index"),
    # 2026-10-22: the tangential W model is its own compute_mode.
    ("gw", "sigma_w_model"): Rename("compute_mode = tangential",
                                    "elementwise body MPA was removed; use `compute_mode = tangential` or `compute_mode = cd`"),
    # 2026-12-15: elementwise body MPA and bgw_q0shift removed; CD is its own compute_mode.
    ("gw", "sigma_frequency_integration"): Rename(
        "compute_mode = cd",
        "contour deformation is now `compute_mode = cd` (pole models use `compute_mode = tangential`)"),
    ("gw", "mpa_fit_reuse_file"): Rename(
        "", "elementwise body MPA was removed; use `compute_mode = tangential` or `compute_mode = cd`"),
    ("gw", "mpa_overwrite_completed_artifacts"): Rename(
        "", "elementwise body MPA was removed; use `compute_mode = tangential` or `compute_mode = cd`"),
    ("gw", "mpa_pole_batch_size"): Rename(
        "", "elementwise body MPA was removed; pole batching is planner-owned"),
    ("gw", "bgw_metal_q0_treatment"): Rename(
        "", "bgw_q0shift was removed with elementwise body MPA; LORRAX always uses the exact metallic q->0 head"),
    ("gw", "bgw_metal_q0_vector"): Rename(
        "", "bgw_q0shift was removed with elementwise body MPA"),
    # 2026-10-23: one energy reference, no deck key.
    ("gw", "fermi_reference"): Rename("", "LORRAX always references energies to midgap "
                                          "internally"),
    ("gw", "minimax_energy_reference"): Rename("", "LORRAX always references energies to "
                                                   "midgap internally"),
    # 2026-12-15: linear algebra routing is always automatic from memory and matrix size.
    ("gw", "linalg"): Rename(
        "", "linear algebra routing (local vs distributed) is now automatic from device memory and matrix size; remove the key"),
    # 2026-12-16: LORRAX 1.0 deck pruning — single-value / dead keys removed.
    ("gw", "screening_method"): Rename(
        "", "minimax quadrature is the only screening method; remove the key"),
    ("gw", "w_head_densify"): Rename(
        "", "srlr is the only coarse-to-fine W densification model; remove the key"),
    ("gw", "band_extrapolation_estimator"): Rename(
        "", "spectral_shell is the only band-extrapolation estimator; remove the key"),
    ("gw", "zeta_ridge"): Rename(
        "", "charge zeta fitting always uses rank-truncated pseudoinverse (`zeta_rcond`); remove the key"),
    ("gw", "gamma_contract_mode"): Rename(
        "", "the contraction kernel is fixed to `take`; remove the key"),
    ("gw", "sc_accelerator"): Rename(
        "", "one-evaluation Anderson acceleration is the only SC accelerator; remove the key"),
    ("gw", "sc_mixing"): Rename(
        "", "linear mixing was retired and Anderson has no mixing weight; remove the key"),
    # 2026-12-16: LORRAX 1.0 deck pruning — manual chunk/tile/storage keys moved to LORRAX_* env vars.
    ("gw", "vq_g_chunk_size"): Rename(
        "", "moved to env var LORRAX_VQ_G_CHUNK_SIZE; automatic by default"),
    ("gw", "ladder_probe_chunk"): Rename(
        "", "moved to env var LORRAX_LADDER_PROBE_CHUNK; automatic by default"),
    ("gw", "cd_knot_chunk"): Rename(
        "", "moved to env var LORRAX_CD_KNOT_CHUNK; automatic by default"),
    ("gw", "cd_band_tile"): Rename(
        "", "moved to env var LORRAX_CD_BAND_TILE; automatic by default"),
    ("gw", "wfn_fi_q_chunk"): Rename(
        "", "moved to env var LORRAX_WFN_FI_Q_CHUNK; automatic by default"),
    ("gw", "restart_q_storage"): Rename(
        "", "moved to env var LORRAX_RESTART_Q_STORAGE; automatic by default"),
    ("gw", "qp_rotations_k_storage"): Rename(
        "", "moved to env var LORRAX_QP_ROTATIONS_K_STORAGE; automatic by default"),
    # 2026-12-16: LORRAX 1.0 deck pruning — scalar q->0 head MPA keys removed.
    ("gw", "mpa_n_poles"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_sampling_alpha"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_sampling_schedule"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_pole_solver"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_varpi_near_ry"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_varpi_far_ry"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    ("gw", "mpa_metal_origin_shift_ry"): Rename(
        "", "MPA deck keys were removed; the scalar q->0 head fit uses its converged defaults"),
    # 2026-12-16: LORRAX 1.0 deck pruning — 8 legacy INI aliases retired.
    ("gw", "nband"): Rename("number_bands", "legacy alias removed"),
    ("gw", "do_screened"): Rename(
        "compute_mode", "use `compute_mode = x_only` for bare exchange, or `cohsex | gn_ppm | hl_ppm | tangential | cd`"),
    ("gw", "use_ppm_sigma"): Rename(
        "compute_mode = gn_ppm | hl_ppm", "legacy plasmon-pole toggle removed"),
    ("gw", "ppm_model"): Rename(
        "compute_mode = gn_ppm | hl_ppm", "legacy plasmon-pole model key removed"),
    ("gw", "self_consistent"): Rename(
        "qp_solver = self_consistent", "legacy QSGW boolean removed"),
    ("gw", "sigma_at_dft_energies"): Rename(
        "qp_solver = one_shot_dft", "legacy alias removed (`one_shot_dft` is the default)"),
    ("gw", "sigma_band_extrapolation"): Rename(
        "use_band_extrapolation", "legacy alias removed"),
    ("gw", "do_G0"): Rename(
        "head_correction = full | off", "legacy Gamma-head toggle removed"),
}

#: Deck values: {(deck, key, old value): new value or Rename}.  ``key`` is the NEW key.
DECK_VALUES: dict[tuple[str, str, str], str | Rename] = {
    # 2026-10-21: the shared-pole W model is the tangential W model.
    ("gw", "bispinor_gw", "full_shared_pole"): "full_tangential",
    ("td", "lorrax.collision_screening", "shared_pole"): "tangential",
    # 2026-10-22: srlr is the only coarse -> fine W interpolation.
    ("gw", "w_head_densify", "c1"): Rename("", "srlr is the only model"),
    ("gw", "w_head_densify", "legacy"): Rename("", "srlr is the only model"),
    # 2026-12-15: elementwise body MPA removed in favor of tangential / cd.
    ("gw", "compute_mode", "mpa"): Rename(
        "tangential",
        "elementwise body MPA was removed; use `compute_mode = tangential` (production) or `compute_mode = cd` (contour deformation)"),
}

#: Command-line flags: {(program, old flag): new flag, deck key or Rename}.
#: ``program`` is the driver's module (``gw.gw_jax``, ``bse.bse_jax``) or
#: ``"*"`` for every driver.  Long flags only; ``--old``, ``--old=v`` and
#: ``--old v`` are all refused before the driver's parser runs.
CLI_FLAGS: dict[tuple[str, str], str | Rename] = {}

#: Command-line flag values: {(program, flag, old value): Rename}.  A flag that
#: stays but lost one of its values; ``--flag value`` and ``--flag=value`` are
#: both refused before the driver's parser runs.
CLI_VALUES: dict[tuple[str, str, str], Rename] = {}

_BSE_SOLVERS = ("bse.bse_jax", "bse.exciton_bands")

#: The flags of the FEAST route (``--feast``, ``--feast-*``, ``--gmres-*``).
_FEAST_RETIRED = Rename("", "the FEAST route was retired 2026-11-27; full_bse = true with "
                            "full_bse_solver = davidson solves the full BSE")

#: The flags of the KPM density-of-states route (``--kpm-dos``, ``--kpm-*``).
_KPM_RETIRED = Rename("", "the KPM density-of-states route was retired 2026-12-01; the absorption "
                          "spectrum comes from haydock = true, the exciton energies from the eigensolve")


def _bse_flags(programs, rows: dict[str, str | Rename]) -> None:
    for prog in programs:
        for old, new in rows.items():
            CLI_FLAGS[(prog, old)] = new


# 2026-10-21: BSE physics settings are deck keys with BerkeleyGW absorption.x
# and kernel.x names; the command line keeps -i, --px/--py, --report-file and
# --out-prefix (owner decision D1 = A).
_bse_flags(_BSE_SOLVERS, {
    "--n-val": "number_val_bands_fine",
    "--n-cond": "number_cond_bands_fine",
    "--n-occ": "highest_occupied_band",
    "--band-degeneracy": "band_degeneracy",
    "--degeneracy-tol-ry": "degeneracy_tol_ry",
    "--eqp": Rename("eqp_co_corrections",
                    "or eqp_corrections without kgrid_fine; a bare key reads eqp_co.dat "
                    "(eqp.dat), a value names the file"),
    "--dipole": "dipole_file",
    "--n-eig": "number_eigenvalues",
    "--block-size": Rename("", "the block Lanczos was retired 2026-11-27; the Davidson is the Tamm-Dancoff eigensolver"),
})
_bse_flags(("bse.bse_jax",), {
    "--dipole-position-fix": "dipole_position_fix",
})
_bse_flags(("bse.bse_jax",), {
    "--tda": Rename("full_bse", "TDA is now the default; full_bse = true solves the full BSE"),
    "--bse": Rename("", "the screened kernel is the default: the spinor kernel on a "
                        "spinor WFN, spin_singlet (or spin_triplet) on a non-spinor one"),
    "--rpa": Rename("local_fields", "local_fields = true drops W"),
    "--lanczos": Rename("", "it changed nothing; the eigensolve is the default route"),
    "--feast": _FEAST_RETIRED,
    "--kpm-dos": _KPM_RETIRED,
    "--solver": Rename("solver", "the value davidson (the only one)"),
    "--write-eigs": Rename("write_eigenvectors", "BerkeleyGW's sign convention: < 0 writes "
                                                 "every computed state"),
    "--qp-rotations": "qp_rotations_file",
    "--helicity-table": "helicity_table",
    "--max-lanczos-iter": "solver_max_iter",
    "--lanczos-rtol": Rename("", "the block Lanczos was retired 2026-11-27; the Davidson is the Tamm-Dancoff eigensolver"),
    "--lanczos-check-every": Rename("", "the block Lanczos was retired 2026-11-27; the Davidson is the Tamm-Dancoff eigensolver"),
    "--n-reorth": Rename("", "the block Lanczos was retired 2026-11-27; the Davidson is the Tamm-Dancoff eigensolver"),
    "--davidson-precond": "davidson_precond",
    "--davidson-tol-mev": "davidson_tol_mev",
    "--davidson-margin": "davidson_margin",
    "--davidson-margin-tol-mev": "davidson_margin_tol_mev",
    "--davidson-olsen": "davidson_olsen",
    "--davidson-eps-shift": "davidson_eps_shift",
    "--davidson-m-max": "davidson_m_max",
    "--trlan-m-max": Rename("", "the thick-restart Lanczos was retired 2026-11-27; the Davidson "
                                "is the Tamm-Dancoff eigensolver"),
    "--trlan-n-keep": Rename("", "the thick-restart Lanczos was retired 2026-11-27; the Davidson "
                                 "is the Tamm-Dancoff eigensolver"),
    "--haydock-iter": Rename("number_iterations", "with haydock = true"),
    "--haydock-pol": Rename("polarization", "a vector along b1 b2 b3; unset computes x, y, z"),
    "--haydock-eta-ev": Rename("energy_resolution", "eV, Lorentzian"),
    "--haydock-omega-min-ev": "omega_min_ev",
    "--haydock-omega-max-ev": "omega_max_ev",
    "--haydock-n-omega": Rename("delta_frequency", "the step in eV replaces the count"),
    "--haydock-n-spin": Rename("", "LORRAX runs spinor or non-spinor WFNs; the spin factor "
                                   "comes from the WFN"),
    "--haydock-no-eps1": "no_eps1",
    "--haydock-out-prefix": "--out-prefix",
    "--kpm-window-count": _KPM_RETIRED,
    "--kpm-n-moments": _KPM_RETIRED,
    "--kpm-n-random": _KPM_RETIRED,
    "--kpm-n-lanczos": _KPM_RETIRED,
    "--kpm-emin-ev": _KPM_RETIRED,
    "--kpm-emax-ev": _KPM_RETIRED,
    "--kpm-plot-file": _KPM_RETIRED,
    "--feast-n-lanczos": _FEAST_RETIRED,
    "--feast-buffer": _FEAST_RETIRED,
    "--feast-n-quad1": _FEAST_RETIRED,
    "--feast-n-quad2": _FEAST_RETIRED,
    "--feast-quadrature": _FEAST_RETIRED,
    "--feast-ritz-count": _FEAST_RETIRED,
    "--feast-tol-mev": _FEAST_RETIRED,
    "--feast-iter": _FEAST_RETIRED,
    "--feast-window1": _FEAST_RETIRED,
    "--feast-window2": _FEAST_RETIRED,
    "--gmres-max-iter": _FEAST_RETIRED,
    "--gmres-tol": _FEAST_RETIRED,
    "--gmres-seed": _FEAST_RETIRED,
    "--gmres-fp32": _FEAST_RETIRED,
    "--ring-timing": Rename("", "time the matvec with common.timing"),
})
_bse_flags(("bse.exciton_bands",), {
    "--max-iter": "solver_max_iter",
    "--solver": Rename("solver", "the value davidson (the only one)"),
    "--davidson-tol-mev": "davidson_tol_mev",
    # 2026-10-22: it picked the Γ cell of the c1 head model, removed with c1.
    "--w-head-gamma-cell": Rename("", "it tuned the removed c1 head model; srlr is the "
                                      "only model"),
    # 2026-12-01: the diagnostic and duplicate flags.
    "--refit-points": Rename("", "retired 2026-12-01 with --vq-mode both; run --vq-mode refit"),
    "--rerun-check": Rename("", "retired 2026-12-01; the Q scan is solved once"),
    "--skip-rerun-check": Rename("", "retired 2026-12-01; the Q scan is always solved once, "
                                     "so drop the flag"),
    "--extra-q": Rename("", "retired 2026-12-01; add the Q to the K_POINTS crystal_b path"),
    "--head-minibz-average": Rename("head_minibz_average", "retired 2026-12-01; set "
                                    "`head_minibz_average = true` in the input file"),
    "--w-head-densify": Rename("w_head_densify", "retired 2026-12-01; srlr is the only "
                                                 "value, so drop it"),
})
CLI_VALUES.update({
    ("bse.exciton_bands", "--vq-mode", "both"): Rename(
        "", "retired 2026-12-01 (interpolation with refit spot checks); run `--vq-mode refit`"),
})
# kernel.x's names for the exported kernel (bsemat_cli writes absorption.x's
# bsemat.h5): deck keys, as kernel.inp's.
_bse_flags(("bse.bsemat_cli",), {
    "--n-val": "number_val_bands",
    "--n-cond": "number_cond_bands",
    "--kernel": Rename("extended_kernel", "true writes the extended kernel, false (the "
                                          "default) the TDA kernel; one form per run"),
    "--extended": "extended_kernel",
    "--exciton-Q": Rename("exciton_Q_shift", "kernel.x's Qflag Qx Qy Qz, with its sign: "
                                             "Q_shift = -Q"),
})

#: Names on disk: {old: new}.  HDF5 dataset names, header schema strings and
#: run-directory suffixes.  A reader probes the new name, then the old one.
DISK_NAMES: dict[str, str] = {
    # 2026-10-21, tangential W model.  Restart bundle member (restart.h5):
    "shared_pole_member": "tangential_member",
    # model.h5, bank.h5, sectors.json and receipt schemas:
    "lorrax.shared-real-pole.v1": "lorrax.tangential.v1",
    "lorrax.shared-real-pole-bank.v3": "lorrax.tangential-bank.v3",
    "lorrax.shared-real-pole-sectors.v1": "lorrax.tangential-sectors.v1",
    "lorrax.shared-real-pole.receipt.v1": "lorrax.tangential.receipt.v1",
    # the per-map store directory, <run_dir>/<label>_tangential/:
    "_shared_pole": "_tangential",
    # 2026-12-15: LORRAX 1.0 canonical file-family names (dual-read fallback).
    "isdf_tensors": "interactions.h5",
    "zeta_q.h5": "zeta.h5",
    "v_q_bispinor.h5": "v_bispinor.h5",
    "qp_wfn_rotations.h5": "sigma_mnk.h5",
    "galerkin_dft.h5": "interp_basis",
    "centroids_frac.txt": "interp_points.dat",
    "gwjax.out": "gw.out",
}

#: Spellings kept ON PURPOSE: {spelling: why}.  Not renamed, by the sweep or by
#: hand; the procedure's check skips them.
FROZEN: dict[str, str] = {
    "shared_real_pole_v1_r4": "RECIPE_VERSION: a restart compares the stored tag, so a new "
                              "spelling is a recipe bump that refuses every stored model",
    "shared_real_pole_gates_v1_r3b": "GATE_VERSION, same reason; the table variables keep the tag's name",
    "shared_real_pole_gates_ordered_v1": "ORDERED_GATE_VERSION, same reason",
    "shared_real_pole_charge4_v1": "CHARGE4_GATE_VERSION, same reason",
    "new shared-pole objects": "text inside the hashed gate table (GATE_HASH); editing it "
                               "changes the hash and refuses every stored model",
    "lorrax.shared-real-pole-bank.v1": "retired bank schema, refused by name",
    "lorrax.shared-real-pole-bank.v2": "retired bank schema, refused by name",
}

_noted: set[str] = set()


def _row(value) -> Rename:
    return value if isinstance(value, Rename) else Rename(str(value))


def refusal(old: str, value, *, flag: bool = False) -> str:
    """The one-line refusal for ``old`` (a deck key, ``key = value`` or a flag)."""
    row = _row(value)
    if not row.new:
        text = f"`{old}` was removed"
        return text + (f": {row.note}" if row.note else "")
    new = row.new
    if flag and not new.startswith("--"):
        new = f"deck key `{new}`"
    else:
        new = f"`{new}`"
    return f"`{old}` is now {new}" + (f" ({row.note})" if row.note else "")


def refuse_old_deck_keys(deck: str, section) -> None:
    """Refuse every old key of ``section`` (a dict or a configparser section)."""
    lowered = {str(k).lower() for k in section}
    lines = [refusal(old, value) for (family, old), value in DECK_KEYS.items()
             if family == deck and (old in section or old.lower() in lowered)]
    if lines:
        raise ValueError("\n".join(lines))


def check_deck_value(deck: str, key: str, value):
    """``value`` unchanged, or a refusal when it is an old spelling of ``key``'s value."""
    if not isinstance(value, str):
        return value
    hit = DECK_VALUES.get((deck, key, value.strip().lower()))
    if hit is None:
        return value
    row = _row(hit)
    raise ValueError(refusal(f"{key} = {value.strip()}",
                             Rename(f"{key} = {row.new}" if row.new else "", row.note)))


def refuse_old_deck_values(deck: str, params: dict) -> None:
    """Refuse every old value in ``params`` (keyed by current names)."""
    for (family, key, _old) in DECK_VALUES:
        if family == deck and key in params:
            check_deck_value(deck, key, params[key])


#: Installed console-script basenames (``[project.scripts]`` in root
#: ``pyproject.toml``) -> canonical driver module name, so CLI flag renames
#: refuse identically via console scripts and ``python -m <module>``.
CONSOLE_SCRIPT_PROGRAMS: dict[str, str] = {
    "lorrax": "cli",
    "lorrax-gw": "gw.gw_jax",
    "gw_jax": "gw.gw_jax",
    "lorrax-interp-points": "centroid.kmeans_cli",
    "lorrax-centroids": "centroid.kmeans_cli",
    "lorrax-onebody": "psp.get_onebody_mtxels",
    "lorrax-downfold": "gw.downfold_cli",
    "lorrax-bse": "bse.bse_jax",
    "lorrax-exciton-bands": "bse.exciton_bands",
    "lorrax-htransform": "bandstructure.htransform",
    "lorrax-qe2wfn": "file_io.qe2wfn",
    "lorrax-dipole": "psp.get_dipole_mtxels",
    "lorrax-kin-ion": "gw.kin_ion_io",
    "lorrax-rotate-wfn": "postprocess.rotate_wfn_to_qp",
    "lorrax-tdgw": "tdagw.tdgw_jax",
    "lorrax-epsmat": "gw.epsmat_cli",
    "lorrax-bsemat": "bse.bsemat_cli",
}

_ACTIVE_PROGRAM: str | None = None


def set_active_program(program: str | None) -> str | None:
    """Override :func:`main_program` during ``lorrax <subcommand>`` dispatch; return prior value."""
    global _ACTIVE_PROGRAM
    prev = _ACTIVE_PROGRAM
    _ACTIVE_PROGRAM = program
    return prev


def main_program() -> str:
    """The running driver's module (``gw.gw_jax``), or the script's base name."""
    if _ACTIVE_PROGRAM:
        return _ACTIVE_PROGRAM
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    if spec is not None and spec.name:
        return spec.name
    base = os.path.splitext(os.path.basename(sys.argv[0] if sys.argv else ""))[0]
    return CONSOLE_SCRIPT_PROGRAMS.get(base, base)


def old_cli_flags(argv: list[str], program: str | None = None) -> list[str]:
    """One refusal line per old flag of :data:`CLI_FLAGS` in ``argv`` (no program name)."""
    if not CLI_FLAGS and not CLI_VALUES:
        return []
    program = main_program() if program is None else program
    rows = {old: v for (prog, old), v in CLI_FLAGS.items() if prog in ("*", program)}
    values = {(flag, val): v for (prog, flag, val), v in CLI_VALUES.items()
              if prog in ("*", program)}
    lines = []
    for i, arg in enumerate(argv):
        flag, eq, value = arg.partition("=")
        if arg.startswith("--") and flag in rows:
            lines.append(refusal(flag, rows[flag], flag=True))
        elif arg.startswith("--") and values:
            if not eq and i + 1 < len(argv):
                value = argv[i + 1]
            if (flag, value) in values:
                lines.append(refusal(f"{flag} {value}", values[(flag, value)], flag=True))
    return lines


def refuse_old_cli_flags(argv: list[str], program: str | None = None) -> None:
    """Exit with the refusal lines when ``argv`` names an old flag."""
    lines = old_cli_flags(argv, program)
    if lines:
        raise SystemExit("\n".join(f"lorrax: {line}" for line in lines))


def _note(old: str, new: str, where: str) -> None:
    """One NOTE per old on-disk spelling and process (``common.log`` message extras)."""
    if old in _noted:
        return
    _noted.add(old)
    log.warning(f"renamed: {where} {old!r} is now {new!r}; the old spelling is read",
                extra={"lorrax": {"id": "renamed_name", "found": (where, old),
                                  "fix": f"new files carry {new}", "kind": "NOTE"}})


def disk_name(name: str) -> str:
    """The current spelling of a name read from disk (old or new); an old one is noted."""
    new = DISK_NAMES.get(name) if isinstance(name, str) else None
    if new is None:
        return name
    _note(name, new, "name on disk")
    return new


def disk_names(name: str) -> tuple[str, ...]:
    """``name`` (current) first, then each old spelling that maps to it."""
    return (name, *(old for old, new in DISK_NAMES.items() if new == name))


def run_dir_entry(run_dir, name: str) -> Path:
    """``run_dir / name``, or its old spelling when only that one exists.

    ``name`` ends in a renamed suffix of :data:`DISK_NAMES` (``oneshot_tangential``).
    An old run directory keeps its old store in place: restart members name it by
    relative path, so it is read where it is and never moved.
    """
    path = Path(run_dir) / name
    if path.exists():
        return path
    for old, new in DISK_NAMES.items():
        if new.startswith("_") and name.endswith(new):
            legacy = path.with_name(name[: -len(new)] + old)
            if legacy.exists():
                _note(legacy.name, name, "run directory")
                return legacy
    return path


def suffix_pattern(new_suffix: str) -> str:
    """A regex alternation of ``new_suffix`` and its old spellings (for scratch sweeps)."""
    return "(?:" + "|".join(re.escape(s) for s in disk_names(new_suffix)) + ")"
