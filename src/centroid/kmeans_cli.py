"""CLI driver for the weighted k-means ISDF point selector.

Run as ``python3 -m centroid.kmeans_cli n_centroids [opts]``.

The physics, in order: sum unit-weight importance over the requested fit
bands; run weighted k-means over the real-space FFT grid in decorated-atom
space-group orbits (the crystal's symmetries; ``--no-symmetries`` selects
literal points); snap and unfold; then prune the oversampled pool with the
charge Gram or the three-channel transverse Gram for the same band windows.

Device meshes, sharding and placement live in :mod:`centroid.distribution`.
"""
from __future__ import annotations

import argparse

# The parser is built before the runtime starts (see ``__main__`` below), so
# what it needs is imported here, from a module without the runtime's imports.
from .count_rule import AUTO_COUNT, CURRENT_COUNT_SCALE, count_argument, tolerance_argument


# ─────────────────────────────────────────────────────────────────────────
# Arg parser
# ─────────────────────────────────────────────────────────────────────────

def _probe_rms_argument(text: str) -> float:
    value = float(text)
    if not 0.0 < value < float("inf"):
        raise argparse.ArgumentTypeError("--require-probe-rms needs a finite, positive value in meV")
    return value


def _starts_argument(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("--starts must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(allow_abbrev=False,
        description="Weighted k-means for ISDF sampling points.",
    )
    p.add_argument("n_centroids", type=count_argument, nargs="?",
                   default=None,
                   help="Number of centroids N_c, or 'auto' (default): the "
                        "count rule's number for --tolerance (refined points "
                        "when the refinement runs, unrefined otherwise), from "
                        "the densities of the two band windows.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", action="store_true",
                   help="Emit a 3D matplotlib plot of centroids over ρ "
                        "(default off — most prod runs don't want a popup).")
    p.add_argument("--oversample", type=float, default=3.0,
                   help="k-means runs for ⌈n_centroids·oversample⌉ candidates, "
                        "then the sketched QRCP prune keeps n_centroids "
                        "(default 3). Set to 1.0 to disable pruning.")
    p.add_argument("-i", "--input", default=None,
                   help="GW deck. Its wfn_file is the WFN read (default "
                        "./WFN.h5) and its ncond sets the left window, every "
                        "occupied band plus the Sigma conduction bands; the "
                        "right window is every band in the WFN. Without a "
                        "deck the left window widens to every band.")
    p.add_argument("--fit-window", default=None, metavar="L0:L1,R0:R1",
                   help="Explicit 0-based half-open left/right band windows "
                        "shared by candidate construction and pruning "
                        "(for example 0:16,0:28), in place of the deck's. "
                        "Physical occupancy still comes from WFN.nelec.")
    p.add_argument("--no-symmetries", action="store_true",
                   help="Select literal points without imposing the crystal's "
                        "symmetries. By default the points are closed under "
                        "every spatial Seitz operation of the decorated atoms "
                        "whenever there is more than one (electronic and TR "
                        "symmetry are not consulted).")
    p.add_argument("--density-mode",
                   choices=("scalar", "current"),
                   default="scalar",
                   help="Feature family used by both k-means and pruning. "
                        "'scalar' (default) uses the norm of charge "
                        "pair-density rows; 'current' uses the norm of the "
                        "three stacked Dirac-current rows. Both use the "
                        "resolved band windows with unit band weights. "
                        "Output files are "
                        "written with distinguishing suffixes ('' / "
                        "'_current') and a header comment naming the "
                        "density, so a downstream gw_jax run can read both "
                        "files unambiguously.")
    p.add_argument("-o", "--output", default=None,
                   help="Output interpolation-point table path (default: "
                        "interp_points.dat or interp_points_current.dat).")
    p.add_argument("--out-suffix", type=str, default=None,
                   help="Suffix appended to the output filename.  Default "
                        "is '' for --density-mode scalar and '_current' "
                        "for --density-mode current; pass explicitly to "
                        "override (e.g. multiple current-mode runs at "
                        "different n_centroids).")
    p.add_argument("--weight-power", type=float, default=5.0 / 6.0, metavar="P",
                   help="k-means mass = (diag q=0 Gram)^P. Lloyd places "
                        "points with density ~ mass^(3/5), so 5/6 (default) "
                        "gives a point density ~ (diag Gram)^(1/2), the "
                        "feature norm; 0.5 weights the mass by the norm.")
    p.add_argument("--sketch-rows", type=int, default=0, metavar="R",
                   help="Rows r' of the pruning sketch, at least "
                        "n_centroids. 0 (default): N + max(64, ceil(0.1 N)).")
    p.add_argument("--sketch-block", type=int, default=0, metavar="B",
                   help="Orbits gathered per sketch-select block. 0 "
                        "(default): max(1, 1024 // largest orbit).")
    p.add_argument("--sketch-gamma", type=float, default=0.7, metavar="G",
                   help="In-block acceptance cut of the pruning select: an "
                        "orbit is admitted while its in-block mean residual "
                        "is at least G times the block's leading score "
                        "(0 < G <= 1; default 0.7).")
    p.add_argument("--refine", choices=("auto", "coulomb", "none"),
                   default="auto",
                   help="'auto' (default): 'coulomb' when the run qualifies "
                        "(charge or current channel; a scalar or spinor GW input file "
                        "-i whose Coulomb settings it reproduces; an "
                        "insulator; the full uniform k grid; an estimate "
                        "within 85%% of a card), else 'none'; interp_points.out "
                        "says which and why. 'coulomb': after the selection, "
                        "move the orbit-closed "
                        "set downhill in the Coulomb-weighted fit residual "
                        "J = (J_v + J_x)/2 of the pair densities of the same "
                        "windows, with the deck's Coulomb kernel (slab "
                        "truncation included; needs -i), and write it on "
                        "the fine invariant centroid lattice, still closed "
                        "under the crystal's symmetries; a failed condition "
                        "refuses. 'none': the selection is written as it is.")
    p.add_argument("--refine-iterations", type=int, default=200, metavar="N",
                   help="Cap on L-BFGS iterates of --refine coulomb "
                        "(default 200). Descent stops when J fell by less "
                        "than 3%% over 5 iterates; reaching the cap first "
                        "refuses (GATE refine_not_converged).")
    p.add_argument("--refine-stop-at", type=float, default=0.0, metavar="F",
                   help="EXPERIMENTAL. End the descent of a start at the first "
                        "checked iterate whose estimated exchange error near "
                        "the gap is at or below F x --tolerance (for example "
                        "0.8). 0 (default): descend until J stalls. Checked "
                        "every 5th accepted iterate (a check costs about one "
                        "evaluation).")
    p.add_argument("--refine-step", choices=("face",),
                   default="face",
                   help="How --refine coulomb evaluates J and its gradient. "
                        "'face' (default): sole supported step; on a band sketch "
                        "(random combinations of the left, occupied and empty "
                        "bands, sized by the point count), with the pair Gram "
                        "built tile by tile on the 2-D device mesh; every k "
                        "and q of the file's grid; the exchange-error "
                        "estimate is made on the exact bands near the gap "
                        "with probes of its own.")
    p.add_argument("--refine-sketch", default=None, metavar="L,O,V",
                   help="Expert override, on the face step: the numbers of "
                        "random combinations that "
                        "replace the left-window bands, the occupied "
                        "right-window bands and the empty right-window bands "
                        "(0 keeps a block exact). Default: the rule K,K,2K "
                        "with K the smallest multiple of 16, at least 32, "
                        "such that K x 3K x n_k >= 4 x the point count, "
                        "lowered in steps of 16 while the step would not fit "
                        "a card, never below 32 nor below 1.5 pairs per "
                        "point (K x 3K x n_k >= 1.5 x the point count).")
    p.add_argument("--refine-face-route", default="auto",
                   choices=("auto", "owners", "mesh"),
                   help="On the face step: where the "
                        "two solves with the pair Gram of each q run. "
                        "'owners': whole matrices on their q owners, one "
                        "Cholesky each. 'mesh': the matrices stay spread "
                        "over the device mesh and the distributed LU solve "
                        "of the linear-algebra service runs twice per q "
                        "(about four Cholesky factorizations' work; the q in "
                        "groups when all of them do not fit). 'auto' "
                        "(default): the owners whenever a matrix with its "
                        "working copies fits one, the mesh only when it does "
                        "not. A device mesh without a distributed LU solve "
                        "(a CPU build without ScaLAPACK) has the owners "
                        "only, and 'mesh' refuses there by name.")
    p.add_argument("--refine-probes", type=int, default=None, metavar="P",
                   help="Coulomb probes per q of --refine coulomb: P - 1 "
                        "random, 1 on the largest v_q(G). Default: 4 for the "
                        "descent, and 8 further probes of its own for the "
                        "exchange-error estimate. --seed seeds them.")
    p.add_argument("--require-probe-rms", type=_probe_rms_argument, default=None, metavar="MEV",
                   help="Only write centroids if the selected FACE validation estimate of "
                        "near-gap exchange RMS is strictly below MEV. Enables automatic "
                        "retries on unpruned pools as well as density starts. Use --starts 1 "
                        "for a single attempt. Leaves the count rule and descent unchanged.")
    p.add_argument("--tolerance", "--eqp-tolerance", dest="tolerance",
                   type=tolerance_argument, default=5.0,
                   metavar="MEV",
                   help="Approximate error target in Sigma_xc(m,n,k), in meV, "
                        "that the count rule aims "
                        "at: any value from 1 to 10 (default 5; calibrated at "
                        "1, 5 and 10). Sets the predicted N "
                        "in interp_points.out and the N of 'auto'; an explicit count "
                        "is used as given.")
    p.add_argument("--start", choices=("auto", "density", "pool"),
                   default="auto",
                   help="Start of the selection. 'density': weighted k-means "
                        "on the occupied charge density at n_centroids, no "
                        "pool and no prune; --refine coulomb then moves the "
                        "points with the full band windows. 'pool': k-means "
                        "on an oversampled pool, then the sketched QRCP prune. "
                        "'auto' (default): density with --refine coulomb for "
                        "3D bulk, or unpruned full-window "
                        "pool (oversample=1) on sys_dim < 3 vacuum cells when "
                        "the fit window includes unoccupied bands; pool otherwise.")
    p.add_argument("--starts", type=_starts_argument, default=0, metavar="K",
                   help="Density or automatic unpruned starts with Coulomb refinement: k-means seeds "
                        "(seed, seed + 1, ...). Each is refined and scored by "
                        "the refinement's estimate of the exchange error of "
                        "the bands within 10 eV of the gap. K: all K are "
                        "tried and the lowest estimate is selected. 0 "
                        "(default): density starts or unpruned pools with --require-probe-rms "
                        "retry until --tolerance and any required bound are met, "
                        "up to 10 starts below 12 orbits or 3 otherwise.")
    p.add_argument("--semicore-bands", type=int, default=None, metavar="N",
                   help="Semicore count N_sc (spinor bands of shells below "
                        "the atoms' outermost s shells) of the by-hand row of "
                        "the count block; the count itself does not use it. "
                        "Default: the file's electrons minus the atoms' "
                        "outer-shell electrons.")
    return p


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())


from runtime import (
    debug_print,
    debug_print_enabled,
    initialize_communicator_stack,
)

import gc
import os
import time
import warnings

from common import timing
from common.log import get_logger, message, record
from runtime.run_session import RunSession

# Historical progress messages are forensic detail: DEBUG, in the rank log
# under LORRAX_DEBUG_PRINT.  The few facts a run's reader wants are INFO.
log = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "jax", "np", "WfnLoader", "process_rank", "dist", "_kmeans_isdf",
    "BOHR_TO_ANG", "_decide_init_method", "_warn_dense_grid_regime",
    "weighted_kmeans_jax", "snap_centroids_to_grid", "ensure_unique_centroids",
    "_restore_orbit_pool", "KMEANS_STAGES", "below_count_rule",
    "centroid_budget", "compact_count_rule_rows", "count_rule_lines",
    "format_centroid_header", "kmeans_parameter_rows", "kmeans_results_lines",
    "kmeans_settings_rows", "pool_rank_warning",
    "prune_band_ranges", "resolve_sigma_ncond", "sketch_pruning_label",
    "validate_mode_policy", "symmetry_maps",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    jax = np = WfnLoader = process_rank = dist = _kmeans_isdf = _LAZY
    BOHR_TO_ANG = _decide_init_method = _warn_dense_grid_regime = _LAZY
    weighted_kmeans_jax = snap_centroids_to_grid = ensure_unique_centroids = _LAZY
    _restore_orbit_pool = KMEANS_STAGES = below_count_rule = _LAZY
    centroid_budget = compact_count_rule_rows = count_rule_lines = _LAZY
    format_centroid_header = kmeans_parameter_rows = kmeans_results_lines = _LAZY
    kmeans_settings_rows = pool_rank_warning = _LAZY
    prune_band_ranges = resolve_sigma_ncond = sketch_pruning_label = _LAZY
    validate_mode_policy = symmetry_maps = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import jax
    import numpy as np
    import symmetry_maps
    from wfn_loader import WfnLoader
    from common.collectives import process_rank
    from . import distribution as dist
    from . import kmeans_isdf as _kmeans_isdf
    from .kmeans_isdf import (
        BOHR_TO_ANG,
        _decide_init_method,
        _warn_dense_grid_regime,
        weighted_kmeans_jax,
        snap_centroids_to_grid,
        ensure_unique_centroids,
        _restore_orbit_pool,
    )
    from .production_output import (
        KMEANS_STAGES,
        below_count_rule,
        centroid_budget,
        compact_count_rule_rows,
        count_rule_lines,
        format_centroid_header,
        kmeans_parameter_rows,
        kmeans_results_lines,
        kmeans_settings_rows,
        pool_rank_warning,
        prune_band_ranges,
        resolve_sigma_ncond,
        sketch_pruning_label,
        validate_mode_policy,
    )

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


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _release_lloyd_before_prune(*arrays) -> None:
    """Synchronize and release the completed Lloyd device state.

    The prune immediately loads a new WFN working set, and it
    consumes none of the returned labels or preparation grids: snapping has
    already copied the centroid coordinates and candidate indices to the host.
    Make that lifecycle boundary explicit and report BFC's measured effect.
    """
    _load_deps()
    def _bytes_in_use():
        used_values = []
        for device in jax.local_devices():
            stats = device.memory_stats() or {}
            used = stats.get("bytes_in_use")
            if used is not None:
                used_values.append(int(used))
        return max(used_values) if used_values else None

    before = _bytes_in_use()
    unique_arrays = []
    seen = set()
    for array in arrays:
        if isinstance(array, jax.Array) and id(array) not in seen:
            jax.block_until_ready(array)
            unique_arrays.append(array)
            seen.add(id(array))
    for array in unique_arrays:
        if not array.is_deleted():
            array.delete()
    del unique_arrays
    # Release Python cycles after deleting the finished array buffers. Keep
    # compiled programs available to the shared WFN and pruning routines.
    gc.collect()
    after = _bytes_in_use()
    memory_note = ""
    if before is not None and after is not None:
        memory_note = (
            f"; device bytes-in-use {before / 2**30:.2f} -> "
            f"{after / 2**30:.2f} GiB"
        )
    log.debug("Released completed Lloyd/preparation device state before prune "
              f"WFN transfer{memory_note}")


# ─────────────────────────────────────────────────────────────────────────
# The σ window — one resolver, two consumers
# ─────────────────────────────────────────────────────────────────────────

def _resolve_sigma_window(args, wfn) -> tuple[int, int]:
    """``(n_val, n_cond)`` of the σ window — the bands the ISDF must span.

    Single source of truth for both consumers: the prune
    band ranges and the ``band_range`` k-means weight.

    KEEP THESE TWO EXPLICIT.  ``n_cond`` defaulting to ``n_val`` gave every
    centroid set built before 2026-07-29 a prune window of (0, n_val) ×
    (0, 2·n_val) while Σ_c consumed the full band square: at nb=1024 the
    selection came back rank-deficient by 30 % (897 orbits requested, 630
    achieved, Gram diagonals at 7.6e-17) and the QP gap went NEGATIVE.
    Dose-response is monotone in the window: (0,52) → eqp0 0.3645,
    (0,256) → 3.1350, (0,1024) → 3.7227.  ``wk_REL/centroid_rank_gate.sh``
    reads this run's log and FAILS on the shortfall — do not reword the
    "target N orbits", "prune window:" or "After pruning ... rank=N" lines
    below without updating it.

    BUG FIX 2026-07-29 (size campaign, ladder notes R12).  The default was

        n_cond = min(n_val, nb_total - n_val)

    which CLAMPS the conduction extent to ``n_val`` and therefore has nothing
    to do with the window Σ_c actually consumes.  On the MoS2 4×4 deck
    (``nelec = 26``) it produced a 26×52 prune window for EVERY centroid set
    the size campaign built — b256 c2500, b512 c7000, b1024 c10000, b1024
    c15000 — while the b1024 deck's σ window is ``nval 26 + ncond 998 = 1024``.
    The ISDF basis was thus selected to resolve a 26×52 pair-density block and
    then used for a 1024×1024 one.  Measured cost of the clamp at
    (nb=1024, N=10000, M=13872), same WFN and same candidate pool:

        prune window (0,52)   -> Gram diag min 7.632e-17, rank 630 / 897
        prune window (0,256)  -> Gram diag min 7.189e-13, rank 897 / 897
        prune window (0,1024) -> Gram diag min 4.996e-12, rank 897 / 897

    i.e. the old default was **rank-deficient by 30%**: pivoted Cholesky was
    asked for 897 independent directions and could only certify 630, because
    the narrow window leaves most candidate centroids at numerically-zero Gram
    diagonal.  This is treated as a BUG, not a default change — every
    pre-fix centroid set is affected and should be regarded as selected for a
    different, much smaller problem than the one it was used on.

    When a GW input deck (``args.sigma_deck``) explicitly names ``number_bands``
    (or ``number_bands_chi`` / ``number_bands_sigma``) and ``--fit-window`` is
    not set, cap the conduction top at ``min(wfn.nbands, deck_nb)`` (floored by
    ``n_val + sigma_ncond`` if set) so inline ``do_preprocessing`` and
    ``interp-points -i lorrax.in`` do not sweep/refine hundreds of unused bands
    above ``number_bands`` in ``WFN.h5``.  Without a deck (or without an
    explicit band count in the deck), the default remains the full WFN band
    count, which is a safe superset.
    """
    n_val = int(wfn.nelec)
    nb_top = int(wfn.nbands)
    deck = getattr(args, "sigma_deck", None)
    if deck is not None and getattr(args, "fit_window", None) is None:
        from gw.gw_config import _DECK_NAMED_KEYS
        named = deck.get(_DECK_NAMED_KEYS)
        band_keys = ("number_bands", "nband", "number_bands_chi", "number_bands_sigma")
        has_explicit_nb = (named is None) or any(k in named for k in band_keys)
        if has_explicit_nb:
            deck_nb = deck.get("nband") or deck.get("number_bands")
            if deck_nb is not None and int(deck_nb) > 0:
                sigma_nc = getattr(args, "sigma_ncond", None)
                floor_nb = (n_val + int(sigma_nc)) if sigma_nc is not None else n_val
                nb_top = min(nb_top, max(int(deck_nb), int(floor_nb)))
    return n_val, max(0, nb_top - n_val)


def _resolve_deck(args) -> tuple[dict | None, str]:
    """The input file's parameters and its ``wfn_file``.

    Without a deck: ``(None, "WFN.h5")``.  A relative ``wfn_file`` joins the
    deck's directory, as in ``gw.kin_ion_io``.  Resolved once in
    :func:`main`; :func:`_resolve_weight` resolves its Σ conduction count
    (``ncond``, or ``number_bands_protected`` as gw resolves it) against the
    WFN into ``args.sigma_ncond``, which ``prune_band_ranges`` reads for the
    left window.
    """
    if args.input is None:
        if args.fit_window is None:
            warnings.warn(
                "kmeans: no deck (-i), so the Sigma window is unknown; the "
                "left window widens to every band, a safe superset of "
                "occupied + Sigma conduction.", RuntimeWarning,
                stacklevel=2)
        return None, "WFN.h5"
    from file_io.paths import resolve_input_path
    from gw.gw_config import _DECK_NAMED_KEYS, read_lorrax_input, require_deck_keys
    deck = read_lorrax_input(args.input, discover_centroids=False, allow_0d=True)
    require_deck_keys(deck[_DECK_NAMED_KEYS], "ncond_request")
    tc = deck.get("_toml_centroids") or {}
    if tc:
        explicit = getattr(args, "_explicit_cli_dests", None)
        def _unset(dest: str, default_val) -> bool:
            if explicit is not None:
                return dest not in explicit
            return getattr(args, dest, default_val) == default_val

        nc_unset = (
            (args.n_centroids is None or bool(getattr(args, "n_centroids_default", False)))
            and _unset("n_centroids", None)
        )
        if nc_unset and "n_centroids" in tc:
            raw_nc = tc["n_centroids"]
            args.n_centroids = AUTO_COUNT if str(raw_nc).strip().lower() == "auto" else int(raw_nc)
            args.n_centroids_default = False
        if _unset("tolerance", 5.0) and ("eqp_tolerance" in tc or "tolerance" in tc):
            raw_tol = tc["eqp_tolerance"] if "eqp_tolerance" in tc else tc["tolerance"]
            args.tolerance = tolerance_argument(str(raw_tol))
        if "refine" in tc:
            val_refine = str(tc["refine"]).strip().lower()
            if val_refine not in ("auto", "coulomb", "none"):
                raise ValueError(
                    f"GATE interp_points_invalid_refine: invalid [interp_points] refine = {tc['refine']!r}; "
                    "want 'auto', 'coulomb', or 'none'."
                )
            if _unset("refine", "auto"):
                args.refine = val_refine
        if "density_mode" in tc:
            dm = str(tc["density_mode"]).strip().lower()
            if dm not in ("auto", "scalar", "current"):
                raise ValueError(
                    f"GATE interp_points_invalid_density_mode: invalid [interp_points] density_mode = {tc['density_mode']!r}; "
                    "want 'auto', 'scalar', or 'current'."
                )
            if _unset("density_mode", "scalar") and dm != "auto":
                args.density_mode = dm
        if _unset("seed", 0) and "seed" in tc:
            args.seed = int(tc["seed"])
        if _unset("fit_window", None) and "fit_window" in tc:
            args.fit_window = str(tc["fit_window"])
    # Every planner of this run prices against the deck's device budget, as
    # in gwjax; 0 (the default) keeps the card's collective auto-detection.
    deck_gb = float(deck.get("memory_per_device_gb", 0.0) or 0.0)
    if deck_gb > 0:
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb(deck_gb)
    return deck, resolve_input_path(
        os.path.dirname(os.path.abspath(args.input)), str(deck["wfn_file"]))


# ─────────────────────────────────────────────────────────────────────────
# Stages
# ─────────────────────────────────────────────────────────────────────────

def _resolve_symmetry(args, wfn):
    """The decorated atomic space group used only for centroid closure.

    Electronic density, magnetism, time reversal, occupations, and the WFN's
    symmetry authorization are intentionally absent.  Centroids are grid
    points, so their sampling set closes under every spatial Seitz operation
    preserving the lattice and mapping each atom to the same species.

    Returns ``(R, Rinv, tau, n_sym, orbit_aware)``.
    """
    if args.no_symmetries:
        return None, None, None, 1, False
    _load_deps()
    from symmetry_maps import filter_lattice_invariant_group, recover_atomic_space_group
    R, Rinv, tau = recover_atomic_space_group(
        np.asarray(wfn.avec), np.asarray(wfn.atom_crys),
        np.asarray(wfn.atom_types))
    n_atomic = int(R.shape[0])
    fft_grid = getattr(wfn, "fft_grid", None)
    if fft_grid is not None:
        R, Rinv, tau, _ = filter_lattice_invariant_group(fft_grid, R, Rinv, tau)
        if int(R.shape[0]) < n_atomic:
            log.info(
                f"Centroid symmetry: filtered atomic space group {n_atomic} -> "
                f"{int(R.shape[0])} FFT-grid-invariant ops for grid "
                f"{tuple(int(v) for v in fft_grid)}"
            )
    n_sym = int(R.shape[0])
    determinants = np.rint(np.linalg.det(Rinv)).astype(np.int32)
    n_improper = int(np.count_nonzero(determinants < 0))
    n_nonsymmorphic = int(np.count_nonzero(
        np.max(np.abs(tau - np.rint(tau)), axis=1) > 1.0e-8))
    log.debug(
        f"Centroid symmetry: decorated atoms give {n_sym} spatial Seitz "
        f"operations ({n_improper} improper, {n_nonsymmorphic} with "
        "fractional translation); electronic/TR data not consulted")
    if n_sym > 1:
        return R, Rinv, tau, n_sym, True
    return None, None, None, 1, False


#: The TIMING row of the refinement stage (label, timing section).
REFINE_STAGE = ("Coulomb refinement", "refine")

#: The TIMING rows that replace ``KMEANS_STAGES[0]`` ("WFN & feature weight") when the weight sweep fed the
#: face step's band sink: the feature weight with its two parts, the reading of the band chunks and the mixing
#: of the face step's bands on the devices (``sampling_metric``'s sections ``metric.load``, ``metric.band_sink``).
BAND_SINK_STAGES = (
    ("wavefunction setup", "setup.wfn_io"),
    ("feature weight", "setup.weight", (
        ("band chunks read", "metric.load"),
        ("band sink: the refinement's bands mixed", "metric.band_sink"),
    )),
)


def _stage_total(args, *, start_resolved: str | None = None, oversample: float | None = None) -> int:
    """``[i/N]`` stages of a run: weight, k-means, the prune of the pool start, the refinement."""
    st = _start_mode(args) if start_resolved is None else str(start_resolved)
    ov = float(args.oversample) if oversample is None else float(oversample)
    return ((3 if st == "pool" and ov > 1.0 else 2)
            + (getattr(args, "refine", "none") == "coulomb"))


def _points_hint(args, wfn) -> int:
    """The count the refinement's memory estimate is made for, before the densities are swept: the explicit
    count, else the band-count form of the rule for refined points (above the count from the densities in a
    cell with vacuum, so the estimate errs high)."""
    if args.n_centroids != AUTO_COUNT:
        return int(args.n_centroids)
    counted = _count_rule(args, wfn, None)
    return int(counted[0].refined) if counted else 0


def _resolve_start_and_oversample(args, *, deck=None, windows=None, n_occ: int | None = None,
                                  oversample_explicit: bool = False) -> tuple[str, float]:
    """Resolve ``(--start, oversample)`` for this run.

    Explicit ``--start density`` or ``--start pool`` overrides are preserved verbatim.
    Under ``--start auto`` with ``--refine coulomb``:
    * 3D bulk (``sys_dim == 3`` or unknown) uses ``('density', 1.0)``;
    * low-dimensional cells with vacuum (``sys_dim < 3``: 2D slab, 1D wire, 0D molecule) whose fit window
      extends into unoccupied bands above ``n_occ`` default to the full-window pair-density start
      ``('pool', 1.0)`` (unless ``--oversample`` was explicitly set on CLI) so unoccupied vacuum states are
      sampled without starving the vacuum or paying QRCP prune overhead.
    """
    start = getattr(args, "start", "auto")
    if start == "density":
        return "density", 1.0
    if start == "pool":
        return "pool", float(args.oversample)
    refined = getattr(args, "refine", "none") == "coulomb"
    if not refined:
        return "pool", float(args.oversample)
    deck_use = getattr(args, "sigma_deck", None) if deck is None else deck
    raw_dim = (deck_use or {}).get("sys_dim")
    sys_dim = None if raw_dim is None else int(raw_dim)
    has_unoccupied = (
        windows is not None and n_occ is not None
        and (int(windows[0][1]) > int(n_occ) or int(windows[1][1]) > int(n_occ))
    )
    if sys_dim is not None and sys_dim < 3 and has_unoccupied:
        return "pool", (float(args.oversample) if oversample_explicit else 1.0)
    return "density", 1.0


def _start_mode(args, *, deck=None, windows=None, n_occ: int | None = None) -> str:
    """``'density'`` or ``'pool'``: the resolved ``--start``."""
    return _resolve_start_and_oversample(args, deck=deck, windows=windows, n_occ=n_occ)[0]


def _count_rule(args, wfn, densities=None):
    """``(rule, species)`` of :mod:`centroid.count_rule` for this run's
    windows and ``--tolerance`` (scaled by :data:`CURRENT_COUNT_SCALE` in
    current mode).  ``densities`` (``{'left': rho_L, 'right': rho_R}`` on
    the FFT grid, from the weight sweep) makes the floor the count from the
    two window densities; without them it is the band-count form."""
    _load_deps()
    from .count_rule import count_rule_for_windows
    resolve_sigma_ncond(args, wfn, log.debug)
    left, right, _ = prune_band_ranges(args, *_resolve_sigma_window(args, wfn))
    pair = (None if not densities or "left" not in densities or "right" not in densities
            else (densities["left"], densities["right"]))
    rho_occ = densities.get("occupied") if densities else None
    support = densities.get("support") if densities else None
    scale = CURRENT_COUNT_SCALE if args.density_mode == "current" else 1.0
    return count_rule_for_windows(
        left=left, right=right, nspinor=int(wfn.nspinor),
        n_occ_bands=int(wfn.nelec),
        n_electrons=float(getattr(wfn, "num_electrons", np.nan)),
        atomic_numbers=[int(z) for z in np.asarray(wfn.atom_types)],
        tolerance_mev=float(args.tolerance),
        n_semicore=getattr(args, "semicore_bands", None),
        densities=pair, cell_volume=float(wfn.cell_volume),
        rho_occ=rho_occ, support=support,
        count_scale=scale)


def _sketched_unoccupied_spec(kept_bands) -> tuple[int, int, int, int] | None:
    """Return ``(unocc_lo, unocc_hi, row_lo, row_hi)`` if ``kept_bands`` sketches block 2."""
    if kept_bands is None or getattr(kept_bands, "mixer", None) is None:
        return None
    blocks = getattr(kept_bands, "blocks", None)
    if not blocks or len(blocks) < 3:
        return None
    u0, u1, mix_v = blocks[2]
    if mix_v is None or int(u1) <= int(u0) or int(mix_v.shape[0]) >= (int(u1) - int(u0)):
        return None
    h0 = int(kept_bands.hull[0])
    row_lo = sum(
        (int(hi) - int(lo)) if m is None else int(m.shape[0])
        for lo, hi, m in blocks[:2] if int(hi) > int(lo)
    )
    row_hi = row_lo + int(mix_v.shape[0])
    return (h0 + int(u0), h0 + int(u1), int(row_lo), int(row_hi))


def _resolve_weight(args, wfn, sym, R, tau, dist_mesh=None, windows=None,
                    densities=None, density_windows=None, psi_stash=None,
                    band_sink=None, vacuum_meta=None,
                    sketch_unoccupied=None, Rinv=None):
    """Build the feature-row norm used by both k-means and pruning.

    ``band_sink`` (the face step of the refinement, the default
    ``--refine-step``; ``None`` on the kernel step and without refinement,
    where the sweep is called as it always was): passed to the
    sweep, which shows it every band chunk it loads
    (``refine_stage.keep_face_bands``).  Never together with ``psi_stash``.

    The cheap stage uses ``sqrt(diag(G))`` for the exact left/right windows
    of the final q=0 Gram. Occupations never enter either channel, and the
    band contraction is performed through local subspace projectors rather
    than explicit transition densities.

    Returns ``(weight, label, (left_range, right_range))``; the windows are
    carried unchanged into the centroid file's provenance header.

    WHY THE WINDOWS INCLUDE CONDUCTION BANDS ON BOTH LEGS: the weight of a
    point is ``Σ_{m∈L,n∈R} |ψ_m†ψ_n|²``, so a pair adds weight only where
    both of its states have density.  An occupied-only left leg gives
    ~zero weight wherever occupied states vanish, e.g. a slab's vacuum,
    however many conduction bands sit on the right.  The left leg therefore
    carries the Σ conduction window (deck ``ncond``) as well as every
    occupied band, so the c×c' pairs Σ reads are weighted too.
    """
    _load_deps()
    resolve_sigma_ncond(args, wfn, log.info)
    n_val, n_cond = _resolve_sigma_window(args, wfn)
    left_range, right_range, range_label = prune_band_ranges(
        args, n_val, n_cond)
    if windows is not None:      # the density start: the occupied bands alone
        left_range, right_range = windows
        range_label = "occupied x occupied, the start of the refinement"
    mode = "transverse" if args.density_mode == "current" else "charge"
    channel = ("Σ_i |Ψ_m†α_iΨ_n/α_fs|²" if mode == "transverse" else
               "|ψ_m†ψ_n|²")
    log.debug(
        f"k-means weight: sqrt(Σ_k w_k Σ_{{m∈{left_range},n∈{right_range}}} "
        f"{channel}); [{range_label}], unit band weights")
    from .sampling_metric import build_feature_metric_diagonal
    keep = densities is not None
    deck = getattr(args, "sigma_deck", None) or {}
    raw_dim = deck.get("sys_dim")
    sys_dim = None if raw_dim is None else int(raw_dim)
    want_val = (
        int(n_val) > 0
        and ((sys_dim is not None and sys_dim < 3)
             or (sys_dim is None and left_range[1] > int(n_val)))
    )
    val_out: dict = {}
    metric_kw = {}
    if density_windows is not None and keep:
        metric_kw["density_windows"] = density_windows
    if psi_stash is not None:
        metric_kw["retain_psi_out"] = psi_stash
    if want_val:
        metric_kw["valence_window"] = (0, int(n_val))
        metric_kw["valence_density_out"] = val_out
    if band_sink is not None:
        metric_kw["band_sink"] = band_sink
        if sketch_unoccupied is not None:
            metric_kw["sketch_unoccupied"] = sketch_unoccupied
    metric_diagonal = build_feature_metric_diagonal(
        wfn, sym, left_range, right_range, gamma_mode=mode,
        dist_mesh=dist_mesh,
        verbose=(debug_print_enabled() and process_rank() == 0),
        return_densities=keep,
        **metric_kw,
    )
    if keep:
        metric_diagonal, pair = metric_diagonal
        densities["left"], densities["right"] = pair
    if R is not None:
        from .charge_density import symmetrize_on_grid
        metric_diagonal = symmetrize_on_grid(
            metric_diagonal, R, tau, Rinv=Rinv)
    unmasked_diag = metric_diagonal
    vacuum_masked = False
    if val_out.get("rho") is not None:
        rho_val = val_out["rho"]
        if R is not None:
            from .charge_density import symmetrize_on_grid
            rho_val = symmetrize_on_grid(
                rho_val, R, tau, Rinv=Rinv)
        from .count_rule import material_support_weight
        per = 1.0 if int(wfn.nspinor) >= 2 else 2.0
        n_val_electrons = per * float(n_val)
        if not getattr(wfn, "occupations_are_exact_integer", True):
            _ne = getattr(wfn, "num_electrons", None)
            if _ne is not None:
                n_val_electrons = float(_ne)
            log.info(
                f"Metallic WFN vacuum support mask: using num_electrons="
                f"{n_val_electrons:g} (integer-band nominal {per * float(n_val):g})"
            )
        support, vac_frac = material_support_weight(
            rho_val, float(wfn.cell_volume), n_val_electrons=n_val_electrons)
        apply_mask = (
            (sys_dim is not None and sys_dim < 3)
            or (sys_dim is None and left_range[1] > int(n_val) and vac_frac >= 0.25)
        )
        if apply_mask:
            metric_diagonal = metric_diagonal * support
            vacuum_masked = True
            log.info(
                f"Vacuum support mask active (sys_dim={sys_dim}, "
                f"{100.0 * (1.0 - vac_frac):.1f}% active slab+skin, "
                f"{100.0 * vac_frac:.1f}% zeroed vacuum)"
            )
            if densities is not None:
                densities["occupied"] = rho_val
                densities["support"] = support
    power = float(args.weight_power)
    if power == 0.5:
        weight = np.sqrt(metric_diagonal)
        mass = "sqrt"
    else:
        weight = np.maximum(metric_diagonal, 0.0) ** power
        mass = f"power {power:g} of"
    if vacuum_meta is not None:
        vacuum_meta["masked"] = vacuum_masked
        if vacuum_masked:
            vacuum_meta["unmasked_weight"] = (
                np.sqrt(unmasked_diag) if power == 0.5
                else np.maximum(unmasked_diag, 0.0) ** power
            )
    label = (
        f"{mass}(diag q=0 {mode} Gram), left={left_range}, "
        f"right={right_range}, unit band weights")
    return weight, label, (left_range, right_range)


def _snap_and_unfold(centroids_frac, lattice, weight, orbit_aware,
                     Rinv, tau, n_sym, M_cand, *, positive_only: bool = False):
    """Fractional centroids → distinct rows of the lattice ``lattice``.

    ``lattice`` ``(M1, M2, M3)`` is the lattice the weight is sampled on (the
    FFT box in :func:`select_points`); a row ``n`` is the point ``n / M``.
    With symmetry, the representatives are rounded to rows and unfolded by
    the service's exact integer action ``n' = (A_s n + t_s) mod M``
    (``r' = Rinv·r + τ``), so the set is closed with no tolerance; a lattice
    the group does not map onto itself refuses by name.

    Returns ``(indices (n, 3) int64, fractional (n, 3), n_unique, orbit_id)``.
    """
    _load_deps()
    if orbit_aware:
        indices, orbit_id = symmetry_maps.unfold_orbits_on_lattice(
            symmetry_maps.snap_representatives_to_lattice(
                centroids_frac, lattice, Rinv, tau), lattice, Rinv, tau)
        log.debug(f"\nUnfolded {centroids_frac.shape[0]} reps → "
                  f"{indices.shape[0]} distinct centroids (n_sym={n_sym})")
        before = len(indices)
        indices = _restore_orbit_pool(
            indices, lattice, weight, Rinv, tau, M_cand, positive_only=True)
        if len(indices) > before:
            # Orbit ids for every point, the restored ones included, before
            # grouped pruning.
            indices, orbit_id = symmetry_maps.unfold_orbits_on_lattice(
                indices, lattice, Rinv, tau)
            log.debug(f"Restored snapped candidate pool: {before} → "
                      f"{len(indices)} unique points in complete spatial orbits")
        return (indices, indices.astype(float) / np.asarray(lattice),
                indices.shape[0], orbit_id)

    log.debug(f"\nSnapping {M_cand} centroids to the lattice {lattice}...")
    indices, snapped, n_dups = snap_centroids_to_grid(
        centroids_frac, lattice, deduplicate=True)
    if n_dups == 0:
        log.debug(f"✓ All {indices.shape[0]} centroids on unique grid points.")
        return indices, snapped, indices.shape[0], None

    log.debug(f"⚠ {n_dups} duplicates; redistributing to nearby grid points...")
    snapped = ensure_unique_centroids(
        centroids_frac, lattice, rho=weight, positive_only=positive_only)
    indices = (np.round(snapped * np.asarray(lattice))
               .astype(np.int64) % np.asarray(lattice))
    return indices, snapped, snapped.shape[0], None


def _prune(args, wfn, sym, mesh, cand_idx, orbit_id, n_unique, N_c):
    """Sketched QRCP prune of the over-sampled candidate pool to
    ``n_centroids`` (``N_c``).

    Orbit-blocked near-greedy QRCP on a Khatri-Rao Gaussian sketch of the
    q = 0 pair matrix (:func:`centroid.sketch_select.prune_candidates_by_sketch`)
    keeps the candidates that add the most independent interpolation
    directions over the σ band window; the rank is the number it certified.
    ``--density-mode current`` prunes on the stacked-current Gram.  Returns
    ``(indices, rank, unpicked)``, the last the largest never-picked residual
    over the floor (at most 1: the pool is spent).
    """
    _load_deps()
    from .sampling_metric import full_k_quadrature_weights
    from .sketch_select import prune_candidates_by_sketch

    # ``N_c`` is a point budget.  The select admits only whole orbits that
    # fit, then deflates by every point in each admitted orbit.
    log.debug(f"\nSketched QRCP prune: {n_unique} → {N_c}"
              f"{' (whole-orbit blocks)' if orbit_id is not None else ''}")

    n_val, n_cond = _resolve_sigma_window(args, wfn)     # one resolver
    left_range, right_range, range_label = prune_band_ranges(
        args, n_val, n_cond)
    current = args.density_mode == "current"
    log.info(f"  prune window: left={left_range} right={right_range} "
             f"[{range_label}]; Gram="
             f"{'Σ_i Z_i Z_i† (i=1,2,3)' if current else 'charge'} at q = 0")
    with timing.section("prune"):
        keep_idx, rank, *_, unpicked = prune_candidates_by_sketch(
            wfn=wfn, sym=sym, cand_idx=cand_idx, n_keep=N_c, mesh=mesh,
            orbit_id=orbit_id, n_point_budget=int(N_c),
            bispinor=current, gamma_mode=("transverse" if current else "charge"),
            k_weights=full_k_quadrature_weights(wfn, sym),
            verbose=(debug_print_enabled() and process_rank() == 0),
            band_range_left=left_range, band_range_right=right_range,
            seed=int(args.seed), sketch_rows=int(args.sketch_rows),
            sketch_block=int(args.sketch_block),
            sketch_gamma=float(args.sketch_gamma))
    indices = np.asarray(keep_idx, dtype=np.int64)
    log.info(f"After pruning: {indices.shape[0]} centroids (rank={rank})")
    return indices, int(rank), float(unpicked)


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────

#: Under the density start the set is placed and refined from one k-means
#: seed after another until the refinement's estimate of the exchange error
#: of the bands within 10 eV of the gap (``refine_stage.exchange_score``)
#: meets ``--tolerance``: at most ``FEW_ORBIT_STARTS`` seeds below
#: ``FEW_ORBITS`` orbits, else at most ``MORE_STARTS``; the lowest estimate
#: is written.  ``--starts K`` tries exactly K.
#:
#: Why seeds: the descent never creates or merges orbits, so a set keeps its
#: draw, and at the predicted count the draw decides more than the count.
#: Two draws of one cell differ by 1.1 to 13 times in the near-gap error
#: (NaBr 0.66 and 8.54 meV); 15 % more points change it by 2.
#:
#: Why not J: it holds the size of the fit residual, and a band's exchange
#: error is led by a cross term between the fit and its residual that the
#: sum over all pairs cancels.  Over 6 to 10 seeds of eleven cells, against
#: the exact exchange (82 sets, 2026-12-07): the rank correlation of the
#: near-gap error with J is -0.54 to +0.89, with the estimate +0.77 to
#: +1.00; estimate over exact is 0.88 / 1.03 / 1.19 at the 10th / 50th /
#: 90th percentile; no set passed 5 meV by the estimate and failed it
#: exactly, three failed by the estimate at 5.1 to 5.2 with 4.8 to 4.9
#: exact.
#:
#: What it gives: at the predicted count, 5 meV asked, fifteen cells end at
#: 1.0 to 6.0 meV, fourteen at or under 5 (hBN 5.95: none of its seeds
#: passes), with 1.8 seeds tried on average.  Each additional seed is placed
#: lazily only if previous seeds did not meet the tolerance.
#:
#: The figures above are those of ``--refine-step kernel`` as it landed on
#: 2026-12-07; its estimate reads the probes the points were moved on.  The
#: face step (the default) estimates with 8 validation probes of another
#: seed stream on the exact bands near the gap, and descends with SciPy's
#: L-BFGS-B on J.  On the same fifteen cells, with that descent (ADAPT_ASM3,
#: before the merge with the Wave 20 kernel): estimate over the exact figure
#: 0.86 / 1.20 / 1.46 (smallest / median / largest), thirteen cells at or
#: under 5 meV and one above 6 (hBN 6.09).  With the log-J descent of the
#: Wave 20 kernel under the face step (ADAPT_INT): 0.81 / 1.07 / 1.69,
#: twelve and one (hBN 6.53); the kernel step of that code: 0.70 / 0.98 /
#: 1.57, twelve at or under 5, none above 6.
FEW_ORBITS, FEW_ORBIT_STARTS = 12, 10
MORE_STARTS = 3


class _NoStages:
    """Library calls of :func:`select_points` print no ``[i/N]`` banners."""

    total = 0

    def begin(self, *args, **kwargs) -> None:
        pass

    def result(self, text: str) -> None:
        pass

    @staticmethod
    def row(label, value) -> None:
        pass


def select_points(args, wfn_path, *, keep_weight=None, stages=None, report=None):
    """THE selection, as :func:`main` runs it.

    Two starts (``--start``, :func:`_start_mode`).  ``pool``: weight on the
    pair-density windows, weighted k-means in orbits on an oversampled pool,
    snap and unfold, then the sketched QRCP prune.  ``density`` (the default
    with ``--refine coulomb``): weight on the occupied bands alone, weighted
    k-means at ``n_centroids``, no pool and no prune; seeds are placed and
    refined until the estimated exchange error of the bands near the gap
    meets the tolerance (``FEW_ORBITS``), the lowest estimate is kept.  With
    ``--refine coulomb`` the set is then moved downhill in J with the full
    windows (:mod:`centroid.refine_stage`).

    ``args`` is this module's parsed namespace (with ``sigma_ncond``); every
    rank must enter.  Returns a namespace with the ``indices`` (``(n, 3)``
    rows on ``lattice``), their fractional ``snapped`` positions and the
    selection's receipts, among them ``counted``, the count rule for this
    run's windows from the window densities (``None`` in current mode).
    ``keep_weight`` (default ``args.plot``) keeps the weight array for the
    caller.  ``stages`` (the driver's
    ``common.preprocessing_output.StageSequence``) opens the main log's
    ``[i/N]`` stages; the last stays open for the caller's file write."""
    _load_deps()
    from common.preprocessing_output import stage_row
    keep_weight = bool(args.plot) if keep_weight is None else bool(keep_weight)
    row = stage_row if stages is not None else _NoStages.row
    stages = stages if stages is not None else _NoStages()

    mode = getattr(args, "refine", "none")
    # At P > 1, dist.build_mesh(n_rtot) never shrinks below the run's 2-D mesh,
    # so pass RUNTIME.mesh (owned by initialize_communicator_stack) directly into
    # WfnLoader: header metadata is then read ONCE on rank 0 and broadcast via
    # rank0_read_payload instead of triggering an all-rank serial h5py MDS storm.
    init_mesh = (
        RUNTIME.mesh if RUNTIME is not None
        else dist.resolve_mesh(axis_names=dist.MESH_AXES)
    ) if dist.process_count() > 1 else None
    with timing.section("setup.wfn_io"):
        wfn = WfnLoader(wfn_path, mesh=init_mesh)
    try:
        return _select_points_with_wfn(
            args, wfn, wfn_path, mode=mode, init_mesh=init_mesh,
            keep_weight=keep_weight, stages=stages, row=row, report=report,
        )
    except BaseException:
        if hasattr(wfn, "close"):
            wfn.close()
        raise


def _select_points_with_wfn(args, wfn, wfn_path, *, mode, init_mesh, keep_weight, stages, row, report):
    _load_deps()
    from types import SimpleNamespace
    if int(getattr(args, "starts", 0)) < 0:
        raise ValueError("--starts must be >= 0")
    with timing.section("setup.wfn_io"):
        sym = wfn.symmetry()

    fft_grid = tuple(int(x) for x in wfn.fft_grid)
    n_rtot = int(np.prod(fft_grid))

    avec_ang = np.asarray(wfn.avec) * float(wfn.alat) * BOHR_TO_ANG
    log.debug(f"WFN FFT-grid shape: {fft_grid}")
    log.debug(f"Lattice lengths: {np.linalg.norm(avec_ang, axis=1)} Å")

    mesh = init_mesh if init_mesh is not None else dist.build_mesh(n_rtot)
    mesh_axis = dist.MESH_AXES

    # At P == 1 (where build_mesh may pick a single-device mesh below the
    # latency floor), late-bind the chosen mesh onto the loader now.  At P > 1,
    # WfnLoader already received the run's 2-D mesh above (adopt_mesh is a no-op).
    wfn.adopt_mesh(mesh)

    R, Rinv, tau, n_sym, orbit_aware = _resolve_symmetry(args, wfn)
    resolve_sigma_ncond(args, wfn, log.debug)
    n_val, n_cond = _resolve_sigma_window(args, wfn)
    prune_left_init, prune_right_init, _ = prune_band_ranges(args, n_val, n_cond)
    # Compute full-BZ (cells, miller, live, g_bounds) ONCE and reuse across
    # refine_policy, build_kmeans_memory_plan, keep_face_bands, and prepare_refine_context.
    cells_full_shared = miller_shared = live_shared = g_bounds_shared = None
    if (mode != "none" or report is not None) and hasattr(wfn, "box_index"):
        try:
            from common.gvec_fft_box import box_cells_to_miller
            cells_full_shared = np.asarray(wfn.box_index(k="full_bz"))
            miller_shared, live_shared = box_cells_to_miller(cells_full_shared, fft_grid)
            if bool(np.any(live_shared)):
                g_bounds_shared = tuple(
                    int(np.max(np.abs(miller_shared[live_shared, _ax])))
                    for _ax in range(3)
                )
        except Exception as exc:
            log.debug(
                "Pre-sweep full-BZ Miller bounds skipped (%s: %s)",
                type(exc).__name__, exc,
            )
            cells_full_shared = miller_shared = live_shared = g_bounds_shared = None

    reason = None
    if mode != "none":      # whether the refinement runs, decided before the selection is spent
        from .refine_stage import refine_policy
        ok, reason = refine_policy(
            args, wfn, getattr(args, "sigma_deck", None), (prune_left_init, prune_right_init),
            fft_grid, (Rinv, tau), _points_hint(args, wfn), mesh, strict=(mode == "coulomb"), sym=sym,
            miller=miller_shared, live=live_shared, g_bounds=g_bounds_shared)
        args.refine = "coulomb" if ok else "none"
    args.refine_mode, args.refine_reason = mode, reason
    refine = args.refine == "coulomb"
    rms_limit = getattr(args, "require_probe_rms", None)
    if rms_limit is not None:
        rms_limit = float(rms_limit)
        if not 0.0 < rms_limit < float("inf"):
            raise ValueError("--require-probe-rms needs a finite, positive value in meV")
        from .refine_stage import _refuse, refine_step
        if not refine or refine_step(args) != "face":
            _refuse(
                "refine_probe_rms",
                f"--refine {args.refine}, --refine-step {refine_step(args)}"
                + (f" ({reason})" if reason else ""),
                "Coulomb refinement on the face step",
                "--require-probe-rms needs the independent FACE validation probes",
                "use --refine coulomb --refine-step face with an eligible deck or omit --require-probe-rms",
            )
    oversample_explicit = (
        report.flag_source("--oversample") == "cli"
        if report is not None
        else (float(args.oversample) != 3.0)
    )
    start_resolved, oversample = _resolve_start_and_oversample(
        args, deck=getattr(args, "sigma_deck", None),
        windows=(prune_left_init, prune_right_init), n_occ=int(n_val),
        oversample_explicit=oversample_explicit,
    )
    density_start = start_resolved == "density"
    if rms_limit is not None and int(getattr(args, "starts", 0)) > 1 and oversample > 1.0:
        from .refine_stage import _refuse
        _refuse(
            "refine_probe_rms",
            f"--starts {args.starts}, --oversample {oversample:g}",
            "an unpruned start for multiple attempts",
            "a new k-means seed would bypass the QRCP prune",
            "use --starts 1 or --start auto --oversample 1",
        )
    if stages.total:
        stages.total = _stage_total(args, start_resolved=start_resolved, oversample=oversample)
    if report is not None:
        from common.memory_plan import build_kmeans_memory_plan, device_memory_limits
        deck = getattr(args, "sigma_deck", None) or {}
        n_est = (_points_hint(args, wfn) or 128)
        report.parameters(kmeans_parameter_rows(
            args, source=report.flag_source,
            n_centroids_resolved=n_est if args.n_centroids == AUTO_COUNT else int(args.n_centroids),
            windows=(prune_left_init, prune_right_init),
            refine_resolved=args.refine,
            start_resolved=start_resolved,
            oversample_resolved=oversample,
        ))
        from common.input_preflight import InputFileSpec, validate_input_files
        _kg = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        _nb = int(np.asarray(wfn.energies).shape[-1])
        _specs: list[InputFileSpec] = []
        if getattr(args, "input", None):
            _specs.append(InputFileSpec("input deck", str(args.input), kind="deck", required=True))
        _specs.append(InputFileSpec(
            "wavefunctions", str(wfn_path), kind="wfn", required=True,
            note=f"{_kg[0]}x{_kg[1]}x{_kg[2]} ({int(sym.nk_red)} IBZ), {_nb} bands",
        ))
        report.input_files_card(validate_input_files(
            _specs, strict=True, stage="kmeans.input_preflight",
        ))
        report.electronic_structure(
            wfn=wfn, sym=sym, source_name=os.path.basename(str(wfn_path)),
            sys_dim=deck.get("sys_dim"), include_time_reversal=False,
        )
        budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(report.runtime)
        from .refine_stage import (
            occupied_count, probe_count, refine_step as _resolve_refine_step, trs_irreducible_k_count,
        )
        _g_bounds_plan = g_bounds_shared
        _nk_ibz_plan = (
            trs_irreducible_k_count(wfn.kvecs(k="full_bz"), sym)
            if hasattr(wfn, "kvecs") else int(sym.nk_tot)
        )
        plan = build_kmeans_memory_plan(
            nk_tot=int(sym.nk_tot),
            nb_window=int(prune_right_init[1]) - int(prune_right_init[0]),
            nspinor=(4 if args.density_mode == "current" else int(getattr(wfn, "nspinor", 1) or 1)),
            ngkmax=int(getattr(wfn, "ngkmax", 0) or 0),
            fft_points=n_rtot, n_centroids=int(n_est),
            oversample=oversample, refine=refine,
            refine_step=_resolve_refine_step(args) if refine else "face",
            nk_ibz=_nk_ibz_plan,
            n_occ=(int(occupied_count(wfn.occs)) if (refine and hasattr(wfn, "occs"))
                   else int(getattr(wfn, "nelec", 0) or 0)),
            n_judged=int(prune_left_init[1]) - int(prune_left_init[0]),
            n_probes=int(probe_count(args)) if refine else 4,
            g_bounds=_g_bounds_plan,
            n_windows=(1 if density_start else (1 if prune_left_init == prune_right_init else 2)),
            n_vertices=(3 if args.density_mode == "current" else 1),
            mesh_shape=mesh_shape, budget_bytes=budget_b,
            limit_bytes=limit_b, total_bytes=total_b,
            backend=backend,
        )
        report.memory_plan(plan)

    stages.begin(1, "Feature weight", name="centroid.feature_weight")
    if mode == "auto":
        row("refine", "coulomb (auto)" if refine else f"none (auto): {reason}")

    # The weight, and from the same sweep the densities of the two
    # pair-density windows, which the count rule reads (charge and current).
    densities = {}
    psi_stash = None
    # The face step: the sweep mixes the bands that step needs as it loads them
    # (the band sink), and no whole-window stash is made.
    kept_bands, weight_kw = None, {}
    if refine:
        from .refine_stage import keep_face_bands
        kept_bands = keep_face_bands(
            args, wfn, sym, mesh,
            windows=prune_band_ranges(args, n_val, n_cond)[:2],
            deck=getattr(args, "sigma_deck", None),
            n_points_hint=_points_hint(args, wfn),
            cells_full=cells_full_shared)
        if kept_bands is not None and kept_bands.mixer is not None:
            weight_kw["band_sink"] = kept_bands.mixer
            sk_unocc = _sketched_unoccupied_spec(kept_bands)
            if sk_unocc is not None:
                weight_kw["sketch_unoccupied"] = sk_unocc
    vacuum_meta: dict = {}
    with timing.section("setup.weight"):
        if density_start:
            occupied = ((0, int(n_val)), (0, int(n_val)))
            prune_left, prune_right, _ = prune_band_ranges(args, n_val, n_cond)
            weight, weight_label, weight_band_ranges = _resolve_weight(
                args, wfn, sym, R, tau, dist_mesh=mesh, windows=occupied,
                densities=densities, density_windows=(prune_left, prune_right),
                psi_stash=psi_stash, vacuum_meta=vacuum_meta, Rinv=Rinv,
                **weight_kw)
        else:
            weight, weight_label, weight_band_ranges = _resolve_weight(
                args, wfn, sym, R, tau, dist_mesh=mesh, densities=densities,
                psi_stash=psi_stash, vacuum_meta=vacuum_meta, Rinv=Rinv,
                **weight_kw)
    counted = _count_rule(args, wfn, densities)

    auto = args.n_centroids == AUTO_COUNT
    if auto:
        # The count rule's number for the windows this run resolves; from
        # here on the run is the same as one given that count.
        rule = counted[0]
        args.n_centroids = rule.predicted(refine)
        scale_note = (f" ({rule.scale:g}x charge rule)"
                      if abs(float(getattr(rule, "scale", 1.0)) - 1.0) > 1e-12 else "")
        row("count", f"auto: {args.n_centroids} = the count rule at "
                     f"{rule.tolerance_mev:g} meV for "
                     f"{'refined' if refine else 'unrefined'} points{scale_note}")
    N_c = int(args.n_centroids)
    M_cand = int(np.ceil(N_c * oversample)) if oversample > 1.0 else N_c
    vacuum_masked = bool(vacuum_meta.get("masked", False))
    if vacuum_masked:
        n_active_pts = int(np.count_nonzero(weight > 0.0))
        if n_active_pts < M_cand:
            log.warning(
                f"vacuum support mask leaves fewer active points ({n_active_pts}) "
                f"than M_cand={M_cand}; falling back to unmasked weight",
                extra=message(
                    id="centroid_vacuum_mask_fallback",
                    found=("active grid points", f"{n_active_pts} < M_cand={M_cand}"),
                    lines=("falling back to unmasked weight",),
                ),
            )
            weight = vacuum_meta["unmasked_weight"]
            vacuum_masked = False
    if M_cand != N_c:
        log.debug(f"Over-sampling: k-means M = {M_cand}, prune to "
                  f"n_centroids = {N_c} (ratio {oversample:g})")
    else:
        log.debug(f"Using n_centroids = {N_c} clusters (no pruning)")
    if N_c > n_rtot:
        raise ValueError(
            f"requested {N_c} centroids but the FFT grid contains only "
            f"{n_rtot} distinct points; request fewer centroids or a finer FFT grid")
    dense_warn = _warn_dense_grid_regime(M_cand, N_c, n_rtot)
    if dense_warn is not None:
        log.warning(
            dense_warn.removeprefix("WARNING: "),
            extra=message(
                id="centroid_dense_grid",
                found=("requested centroids",
                       f"n_centroids = {N_c} of {n_rtot} FFT-grid points"),
                needs="candidate coverage and Gram conditioning checked",
                fix="read the pool rank in the centroid header"))

    row("windows", f"left {weight_band_ranges[0][0] + 1}-{weight_band_ranges[0][1]} x "
                   f"right {weight_band_ranges[1][0] + 1}-{weight_band_ranges[1][1]} "
                   f"over {int(np.asarray(sym.nk_tot))} k, unit band weights"
                   + (" (the occupied density: the density start)"
                      if density_start else ""))
    stages.result(f"weight on {n_rtot} grid points ({fft_grid[0]} x {fft_grid[1]} "
                  f"x {fft_grid[2]})")

    if orbit_aware:
        # In orbit mode the SAMPLED count is M_cand; the OUTPUT after unfold
        # may inflate by up to n_sym. Adjust kmeans target so the final
        # unfolded centroid count is roughly N_c.
        # (Generic-position rep unfolds to n_sym distinct centroids.)
        M_cand_orbit = int(np.ceil(M_cand / n_sym))
        if M_cand_orbit < 1:
            raise ValueError(
                f"Symmetric selection: requested n_centroids={N_c} "
                f"(×oversample={oversample}, M_cand={M_cand}) gives < 1 "
                f"representative orbit at n_sym={n_sym}. Need n_centroids × "
                f"oversample >= n_sym (= {n_sym}) so kmeans can sample at "
                f"least one orbit; pass --no-symmetries or raise n_centroids."
            )
        log.debug(f"Orbit-aware mode: n_sym = {n_sym}, "
                  f"running kmeans for M_rep = {M_cand_orbit} representatives "
                  f"(unfolded ≈ {M_cand_orbit * n_sym} centroids)")
        kmeans_target = M_cand_orbit
    else:
        kmeans_target = M_cand

    # Seeding samples logical FFT points without replacement. Apply the cap
    # after converting the candidate point budget to orbit representatives;
    # an already-valid representative count must keep its existing seeds.
    if kmeans_target > n_rtot:
        log.debug(
            f"Capping k-means initialization from {kmeans_target} to "
            f"{n_rtot} logical FFT-grid points")
        kmeans_target = n_rtot
    explicit_init = getattr(args, "init_method", None)
    if explicit_init is not None:
        init_method, init_msg = str(explicit_init), None
    elif refine:
        init_method = "random"
        init_msg = (
            "Coulomb refinement active: using parallel weighted random init "
            "(1 Gumbel top-k, skipping sequential k-means++ collectives)."
        )
    else:
        init_method, init_msg = _decide_init_method(kmeans_target, n_rtot)
    if init_msg is not None:
        log.debug(init_msg)

    # A set keeps a memory of its k-means seed through the refinement
    # (orbits are never created or merged).  Seeds are placed lazily one by
    # one inside the refinement loop until the exchange estimate meets the
    # tolerance (or all K are tried for --starts K).
    is_current = args.density_mode == "current"
    n_starts, starts_fixed = 1, False
    retry_pool = (
        refine and oversample <= 1.0
        and (int(getattr(args, "starts", 0)) > 0 or rms_limit is not None)
    )
    if refine and (density_start or retry_pool):
        starts_fixed = int(getattr(args, "starts", 0)) > 0
        if starts_fixed:
            n_starts = int(getattr(args, "starts", 0))
        elif (not is_current) or (rms_limit is not None):
            n_starts = FEW_ORBIT_STARTS if kmeans_target < FEW_ORBITS else MORE_STARTS

    stages.begin(2, "Weighted k-means", name="centroid.kmeans")
    row("target", f"{M_cand} candidates = {kmeans_target} orbit representatives "
                  f"x {n_sym} operations" if orbit_aware else
                  f"{kmeans_target} candidates (literal points)")
    prepare_fn = getattr(_kmeans_isdf, "prepare_kmeans_grid", None)
    prepared_grid = (
        prepare_fn(
            avec_ang, weight, mesh=mesh, mesh_axis=mesh_axis,
            init_method=init_method, R=R, Rinv=Rinv, tau=tau,
            return_labels=False, min_active_points=kmeans_target,
        )
        if prepare_fn is not None and n_starts > 1
        else None
    )
    refine_ctx = None
    try:
        kmeans_kw = {"prepared": prepared_grid} if prepared_grid is not None else {}
        if refine:
            # When Coulomb refinement polishes the seed, parallel weighted random init plus
            # FP32 fused distance assignment with a relaxed seed cap (max_steps=20, tol=5e-2 A)
            # cuts Stage 1 wall time ~5x-10x with zero loss in final refined exchange accuracy.
            # --refine none keeps full FP64 defaults untouched.
            kmeans_kw.update(max_steps=20, tolerance=5e-2, fp32_dist=True)

        def _place_seed(seed_offset: int):
            with timing.section("kmeans") as kmeans_section:
                lbl_i, cent_i, _lloyd_steps, _lloyd_move_sq = weighted_kmeans_jax(
                    avec_ang, weight, N_c=kmeans_target, seed=int(args.seed) + seed_offset,
                    mesh=mesh, mesh_axis=mesh_axis,
                    init_method=init_method,
                    R=R, Rinv=Rinv, tau=tau,
                    return_labels=False,
                    **kmeans_kw,
                )
                # The host materialises ``centroids`` immediately below.  Watch every
                # returned device value here so this phase measures completion rather
                # than asynchronous dispatch; this is one semantic boundary, not an
                # inner-loop synchronization point.
                kmeans_section.watch(lbl_i, cent_i, _lloyd_steps, _lloyd_move_sq)
            centroids_frac = np.asarray(cent_i)
            with timing.section("snap_unfold"):
                idx_i, snap_i, nu_i, oid_i = _snap_and_unfold(
                    centroids_frac, fft_grid, weight, orbit_aware,
                    Rinv, tau, n_sym, M_cand, positive_only=vacuum_masked)
            return idx_i, snap_i, nu_i, oid_i, lbl_i, cent_i

        centroid_indices, centroids_snapped, n_unique, orbit_id_arr, labels, centroids = _place_seed(0)
        if n_starts > 1:
            row("start 1", f"seed {int(args.seed)}: {int(n_unique)} grid points")
        elif prepared_grid is not None:
            prepared_grid.release()
            prepared_grid = None

        stages.result((f"start 1 of {int(n_unique)} grid points (up to {n_starts} starts)"
                       if n_starts > 1 else
                       f"{'start' if density_start else 'pool'} of {int(n_unique)} "
                       "grid points") + " after "
                      + ("orbit unfold and " if orbit_aware else "") + "FFT snap")
        pruned = False
        prune_rank = unpicked = None
        n_pool = int(n_unique)
        if stages.total - refine == 3:
            stages.begin(3, "Sketched QRCP selection", name="centroid.select")
        if oversample > 1.0 and n_unique > N_c:
            release_arrays = [labels, centroids]
            # ``weight`` is also the plot payload.  Retain it when plotting, but
            # otherwise release it before the prune reloads the WFN windows.
            if not keep_weight:
                release_arrays.append(weight)
            with timing.section("release_before_prune"):
                _release_lloyd_before_prune(*release_arrays)
            del release_arrays, labels, centroids
            if not keep_weight:
                weight = None
            centroid_indices, rank, unpicked = _prune(
                args, wfn, sym, mesh, centroid_indices, orbit_id_arr,
                n_unique, N_c)
            n_unique = int(centroid_indices.shape[0])
            centroids_snapped = centroid_indices.astype(float) / np.asarray(fft_grid)
            pruned = True
            prune_rank = int(rank)

            log.debug(f"  [point rank] {rank}/{n_unique} delivered centroid "
                      "directions certified; rank deficiency is reported")
            row("pivots", f"{int(rank)} independent of {n_unique} kept, from the "
                          f"{n_pool}-point pool")
            stages.result(f"{n_unique} centroids pruned from {n_pool}-point pool (rank {int(rank)})")
        elif stages.total - refine == 3:
            row("pruning", f"not needed: the pool holds {n_pool} <= {N_c} points")
            stages.result(f"{n_unique} centroids kept without pruning")

        lattice, receipt = fft_grid, None
        tried = []
        if refine:
            if n_starts <= 1 and prepared_grid is not None:
                prepared_grid.release()
                prepared_grid = None
            from .refine_stage import _refuse, prepare_refine_context, refine_selection
            stages.begin(stages.total, "Coulomb refinement", name="centroid.refine")
            left, right, _ = prune_band_ranges(args, n_val, n_cond)
            with timing.section("refine"):
                ctx_kw = {
                    "n_points": int(n_unique),
                    "miller": miller_shared,
                    "live": live_shared,
                    "g_bounds": g_bounds_shared,
                    "cells": cells_full_shared,
                }
                if psi_stash is not None:
                    ctx_kw["preloaded_psi"] = psi_stash
                if kept_bands is not None:      # --refine-step face: the bands the weight sweep mixed
                    ctx_kw["kept"] = kept_bands
                refine_ctx = prepare_refine_context(
                    args, wfn, sym, fft_grid, group=(Rinv, tau),
                    windows=(left, right), deck=getattr(args, "sigma_deck", None),
                    mesh=mesh, log=log, **ctx_kw)
                refine_ctx.allow_sketch_eviction = True
                kept_bands = None               # the context owns them now
                if psi_stash is not None:
                    psi_stash.clear()
            from common.collectives import all_gather_processes
            best, best_x_near, best_seed, met = None, float("inf"), int(args.seed), False
            asked = float(getattr(args, "tolerance", 5.0))
            for i in range(n_starts):
                if i == 0:
                    rows_in = centroid_indices
                else:
                    rows_in, _, _, _, _, _ = _place_seed(i)
                with timing.section("refine"):
                    refined = refine_selection(
                        args, wfn, sym, rows_in, fft_grid, group=(Rinv, tau),
                        windows=(left, right), deck=getattr(args, "sigma_deck", None),
                        mesh=mesh, log=log, accept_cap=(mode == "auto"),
                        context=refine_ctx)
                # One small host-control record per rank. Keep rank zero's tie
                # break without letting a non-finite score on a peer disappear.
                scores = np.asarray(
                    all_gather_processes(np.asarray([refined.receipt["x_near"]], dtype=np.float64)),
                    dtype=np.float64,
                )[:, 0]
                x_near_cur = float(scores[0])
                invalid = np.flatnonzero(~np.isfinite(scores) | (scores < 0.0))
                if invalid.size:
                    bad = int(invalid[0])
                    _refuse(
                        "refine_probe_rms",
                        f"start {i + 1}, rank {bad} RMS {scores[bad]} meV",
                        "finite nonnegative RMS",
                        "invalid exchange estimate",
                        "check the Coulomb solve and validation probes",
                    )
                if rms_limit is not None:
                    if np.any((scores < rms_limit) != (x_near_cur < rms_limit)):
                        _refuse(
                            "refine_probe_rms",
                            f"start {i + 1} RMS {scores.min()} to {scores.max()} meV",
                            f"all ranks agree on RMS < {rms_limit!r} meV",
                            "the validation verdict depends on rank",
                            "check the Coulomb solve and validation probes",
                        )
                if is_current:
                    stop_now = (not starts_fixed) and (rms_limit is not None) and (x_near_cur < rms_limit)
                else:
                    stop_now = (not starts_fixed) and (x_near_cur <= asked)
                    if rms_limit is not None:
                        stop_now = stop_now and (x_near_cur < rms_limit)
                tried.append((int(args.seed) + i, int(np.asarray(rows_in).shape[0]),
                              float(refined.receipt["j_start"]),
                              float(refined.receipt["j_end"]),
                              x_near_cur))
                if n_starts > 1:
                    row(f"start {i + 1}", f"seed {tried[-1][0]}, {tried[-1][1]} "
                                          f"points: J {tried[-1][2]:.4e} -> "
                                          f"{tried[-1][3]:.4e}; exchange error "
                                          f"near the gap {_fmt_mev(tried[-1][4])} meV "
                                          f"({_estimate_source(refined.receipt)})")
                if best is None or x_near_cur < best_x_near:
                    best = refined
                    best_x_near = x_near_cur
                    best_seed = tried[-1][0]
                    if n_starts > 1:
                        n_pool = tried[-1][1]
                # the first start whose estimate meets the tolerance (and any required
                # probe-RMS bound) is written; --starts K tries all K
                if stop_now:
                    met = True
                    break
            if prepared_grid is not None:
                prepared_grid.release()
                prepared_grid = None
            if rms_limit is not None:
                if not (best_x_near < rms_limit):
                    _refuse(
                        "refine_probe_rms",
                        f"best of {len(tried)} starts {best_x_near!r} meV",
                        f"RMS strictly below {rms_limit!r} meV",
                        "--require-probe-rms failed, no new centroid table was written",
                        "increase the centroid count or try another seed",
                    )
                row("probe RMS gate", f"{best_x_near!r} < {rms_limit!r} meV")
            centroid_indices, lattice, receipt = (
                best.rows, best.lattice, dict(best.receipt, x_near=best_x_near, kmeans_seed=best_seed))
            n_unique = int(np.asarray(centroid_indices).shape[0])
            centroids_snapped = centroid_indices / np.asarray(lattice, dtype=float)
            row("J", f"{receipt['j_start']:.4e} -> {receipt['j_end']:.4e} in "
                     f"{receipt['evals']} evaluations, lattice {lattice}")
            row("exchange error", _exchange_text(
                receipt, asked, len(tried), n_starts, met, starts_fixed,
                rms_limit=rms_limit, is_current=is_current))
            stages.result(f"refined {n_unique} centroids (J {receipt['j_start']:.3e} -> {receipt['j_end']:.3e})")
    finally:
        if psi_stash is not None:
            psi_stash.clear()
            psi_stash = None
        if kept_bands is not None:              # a run that ended before the refinement took them
            kept_bands.drop()
            kept_bands = None
        if refine_ctx is not None:
            refine_ctx.release()
            refine_ctx = None
        if refine:
            from .refine_probes import release_refine_caches
            release_refine_caches()
        if prepared_grid is not None:
            prepared_grid.release()
            prepared_grid = None

    return SimpleNamespace(
        wfn=wfn, indices=np.asarray(centroid_indices, dtype=np.int64),
        snapped=centroids_snapped, n_unique=int(n_unique), pool=int(n_pool),
        pruned=pruned, prune_rank=prune_rank, unpicked=unpicked,
        weight=weight, weight_label=weight_label,
        weight_band_ranges=weight_band_ranges, M_cand=M_cand,
        orbit_aware=orbit_aware, n_sym=n_sym, fft_grid=fft_grid, N_c=N_c,
        lattice=lattice, refine=receipt, auto=auto, counted=counted,
        start="density" if density_start else "pool", starts=tried,
        band_sink="band_sink" in weight_kw)


def orbit_kmeans_points(wfn_path, n_points: int, *, fit_window, seed: int = 0):
    """FFT-grid indices ``(n, 3)`` of an orbit-closed, charge-density-weighted
    k-means selection of about ``n_points`` points over ``fit_window``
    (``((l0, l1), (r0, r1))`` bands), with the ISDF bundle's settings
    (the crystal's symmetries, the default over-sampling and prune).  Every
    rank must enter; the result is the same on every rank."""
    _load_deps()
    (l0, l1), (r0, r1) = fit_window
    args = build_parser().parse_args([
        str(int(n_points)), "--seed",
        str(int(seed)), "--fit-window", f"{l0}:{l1},{r0}:{r1}",
        "--refine", "none", "--start", "pool"])
    validate_mode_policy(args)
    args.sigma_ncond = None
    sel = select_points(args, str(wfn_path), keep_weight=False)
    try:
        return sel.indices
    finally:
        sel.wfn.close()


def _estimate_source(receipt) -> str:
    """What the exchange-error estimate of a start was made with: on the face step its own validation probes
    (never descended on), on the kernel step the probes of the descent."""
    if receipt.get("step") == "face":
        return f"{sum(receipt.get('validation_probes', (7, 1)))} validation probes"
    return "probe estimate"


def _fmt_mev(value: float) -> str:
    """Format an exchange error in meV via :func:`centroid.refine_stage._fmt_mev`."""
    from .refine_stage import _fmt_mev as _impl
    return _impl(value)


def _exchange_text(receipt, asked, n_tried, n_max, met, fixed, *, rms_limit=None, is_current: bool = False) -> str:
    """The ``exchange error`` row of the refinement stage: the estimate of the set written, against the
    tolerance (charge channel) or transverse-exchange validation probe RMS (current channel)."""
    del n_max
    source = ("estimated with " + _estimate_source(receipt) if receipt.get("step") == "face"
              else "estimated from the probes")
    rms = _fmt_mev(receipt["x_near"]) if rms_limit is None else repr(float(receipt["x_near"]))
    if is_current:
        text = (f"{rms} meV rms (max {_fmt_mev(receipt['x_near_max'])}) over k and the "
                f"{receipt['x_near_bands']} bands within 10 eV of the gap, {source} "
                "(transverse exchange)")
        if rms_limit is not None:
            if fixed:
                tail = f"; the lowest of {n_tried} starts" if n_tried > 1 else ""
                return text + f"; RMS < {rms_limit!r} meV required{tail}"
            if met:
                return text + f"; RMS < {rms_limit!r} meV required. Start {n_tried} met it."
            return text + f"; RMS < {rms_limit!r} meV required; none of {n_tried} starts met it"
        if n_tried > 1:
            return text + f"; the lowest of {n_tried} starts"
        return text
    text = (f"{rms} meV rms (max {_fmt_mev(receipt['x_near_max'])}) over k and the "
            f"{receipt['x_near_bands']} bands within 10 eV of the gap, {source}; "
            f"{asked:g} meV asked")
    if fixed:
        return text + (f"; the lowest of {n_tried} starts" if n_tried > 1 else "")
    if met:
        if rms_limit is not None:
            return text + f" and RMS < {rms_limit!r} meV required. Start {n_tried} met both."
        return text + (f"; start {n_tried} is the first to meet it" if n_tried > 1 else "")
    return text + (f"; the lowest of {n_tried} starts, none meets it" if n_tried > 1 else
                   "; not met") + ": a larger count lowers it (1.15 times the points about halve the error)"


def _refinement_text(args, receipt) -> str:
    """The RESULTS row of the refinement: what ran and, for ``--refine auto``, why."""
    how = "auto" if getattr(args, "refine_mode", "none") == "auto" else "--refine coulomb"
    if receipt is not None:
        return (f"coulomb ({how}): J {receipt['j_start']:.3e} -> {receipt['j_end']:.3e}, "
                f"J_v {receipt.get('j_v_end', float('nan')):.3e}, estimated exchange error near the gap "
                f"{_fmt_mev(receipt.get('x_near', float('nan')))} meV, stopped by: {receipt['stop']}")
    if getattr(args, "refine_mode", "none") == "auto":
        return f"none (auto): {getattr(args, 'refine_reason', None) or 'not run'}"
    return "none (--refine none)"


def _out_suffix(args) -> str:
    """The suffix of the centroid table and of its report (``''`` / ``_current``)."""
    return (args.out_suffix if args.out_suffix is not None
            else ("" if args.density_mode == "scalar" else "_current"))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    from common.deck_toml import explicit_cli_dests
    args._explicit_cli_dests = explicit_cli_dests(parser, argv)
    _ensure_runtime()
    args.sigma_ncond = None
    args.sigma_deck, wfn_path = _resolve_deck(args)
    validate_mode_policy(args)
    # The report carries the SAME suffix as the table it describes.  A charge
    # and a current selection are routinely run in one directory (the deck
    # names both files), and a bare "kmeans.out" meant the second run silently
    # destroyed the first one's record -- its band window, seed, candidate
    # pool and achieved rank.
    from common.preprocessing_output import ScientificProductionReport, StageSequence
    report_path = os.path.abspath(f"interp_points{_out_suffix(args)}.out")
    # the TIMING rows: a list read when the report closes, which _select_and_report extends by the refinement
    # stage once select_points has decided that it runs (--refine auto)
    args.stage_specs = list(KMEANS_STAGES) + ([REFINE_STAGE] if args.refine == "coulomb" else [])
    with RunSession(RUNTIME, "interp_points", ScientificProductionReport, report_path,
                    stages=args.stage_specs,
                    driver="interp-points",
                    purpose="ISDF interpolation-point selection") as run, \
            StageSequence(_stage_total(args)) as stages:
        return _select_and_report(
            args, run, stages, resolved_deck=(args.sigma_deck, wfn_path),
        )


def _publish_selection(path, sel, header):
    """Publish the replicated integer rows only after cross-rank consensus and reader round-trip."""
    import hashlib
    from common.collectives import all_gather_processes, rank0_atomic_file_transaction
    from file_io.centroids import read_centroid_table, write_centroid_file

    indices = np.ascontiguousarray(sel.indices)
    lattice_t = tuple(int(v) for v in sel.lattice)
    fft_grid_t = tuple(int(v) for v in sel.fft_grid)
    # Consensus digest covers path, lattice, fft_grid, shape, dtype, and raw row bytes
    # before path becomes part of the transaction's collective key.
    digest = hashlib.sha256()
    path_bytes = os.fsencode(os.fspath(path))
    digest.update(len(path_bytes).to_bytes(8, "little"))
    digest.update(path_bytes)
    digest.update(np.asarray([lattice_t, fft_grid_t], dtype=np.int64).tobytes())
    shape_arr = np.asarray(indices.shape, dtype=np.int64)
    digest.update(len(shape_arr).to_bytes(8, "little"))
    digest.update(shape_arr.tobytes())
    dtype_bytes = str(indices.dtype).encode("utf-8")
    digest.update(len(dtype_bytes).to_bytes(8, "little"))
    digest.update(dtype_bytes)
    digest.update(indices.tobytes())
    signatures = np.asarray(
        all_gather_processes(np.frombuffer(digest.digest(), dtype=np.uint8)),
        dtype=np.uint8,
    )
    if np.any(signatures != signatures[0]):
        raise ValueError(
            "GATE centroid_consensus: got: different selections across ranks; "
            "want: identical path, lattice, fft_grid, shape, dtype, and rows; "
            "why: the table must reproduce the same basis on every rank; "
            "fix: check rank inputs and refinement logs")

    def validate_file(staged):
        _, rows, lattice, count = read_centroid_table(staged, fft_grid_t)
        if count != sel.n_unique or lattice != lattice_t or not np.array_equal(rows, indices):
            raise ValueError(
                f"Centroid table did not reproduce the {sel.n_unique} selected rows on {lattice_t}")

    rank0_atomic_file_transaction(
        path, stage="centroid.write_selection",
        write=lambda staged: write_centroid_file(staged, indices, lattice_t, fft_grid_t, header=header),
        validate_file=validate_file)


def _select_and_report(args, run, stages, *, resolved_deck=None):
    """Select, write the centroid table, and close ``interp_points<suffix>.out``."""
    _load_deps()
    # (the compile cache was armed at import, by step 7 of
    # initialize_communicator_stack)
    report = run.report
    report.begin(input_file=args.input)
    report.devices(mesh_role="centroid selection")
    log.debug(f"JAX initialized: {dist.device_summary()}")

    selection_start = time.perf_counter()
    if resolved_deck is None:
        args.sigma_ncond = None
        args.sigma_deck, wfn_path = _resolve_deck(args)
    else:
        args.sigma_deck, wfn_path = resolved_deck
    sel = select_points(args, wfn_path, stages=stages, report=report)
    try:
        return _report_and_write_selection(args, run, stages, report, wfn_path, selection_start, sel)
    finally:
        if hasattr(sel.wfn, "close"):
            sel.wfn.close()


def _report_and_write_selection(args, run, stages, report, wfn_path, selection_start, sel):
    from common.production_report import emit_file_written
    specs = getattr(args, "stage_specs", None)
    if specs is not None and args.refine == "coulomb" and REFINE_STAGE not in specs:
        specs.append(REFINE_STAGE)
    if specs is not None and sel.band_sink and KMEANS_STAGES[0] in specs:
        at = specs.index(KMEANS_STAGES[0])          # the sweep mixed the face step's bands: show its two parts
        specs[at:at + 1] = list(BAND_SINK_STAGES)
    (wfn, centroids_snapped, n_unique, n_pool,
     prune_rank, unpicked, weight, M_cand,
     orbit_aware, n_sym, fft_grid, N_c) = (
        sel.wfn, sel.snapped, sel.n_unique, sel.pool,
        sel.prune_rank, sel.unpicked, sel.weight,
        sel.M_cand, sel.orbit_aware, sel.n_sym,
        sel.fft_grid, sel.N_c)

    out_file = (
        str(args.output)
        if getattr(args, "output", None)
        else f"interp_points{_out_suffix(args)}.dat"
    )
    header, budget, prune_left, prune_right, prune_label, rank_warning = _build_selection_header(
        args, wfn, wfn_path, sel,
    )
    if rank_warning is not None:
        # Graded: a WARNING only when the budget stop leaves the set below the
        # count rule (written below the predicted count without its buffer);
        # at or above it, or in current mode (no rule), a NOTE.
        log.warning(
            f"pair-space rank not established: {n_unique} interpolation points are not a "
            "complete ISDF basis",
            extra=message(
                id="centroid_rank_not_established",
                found=("sketched QRCP", f"stopped by the point budget at "
                       f"{n_unique} points of a {n_pool}-point pool"),
                lines=(rank_warning,),
                fix="raise n_centroids or --oversample until the rank reads "
                    "'pool spent'",
                kind=(None if sel.counted is not None and below_count_rule(
                    written=n_unique, rule=sel.counted[0], refined=sel.refine is not None)
                    else "NOTE")))
    _publish_selection(out_file, sel, header)
    if process_rank() == 0:
        log.debug(f"Saved interpolation points to {out_file}")
        emit_file_written(
            os.path.basename(out_file),
            os.path.abspath(out_file),
            size_bytes=os.path.getsize(out_file) if os.path.exists(out_file) else None,
            dims=f"{n_unique} interpolation points on {tuple(int(m) for m in sel.lattice)}",
            note="orbit-closed" if orbit_aware else "literal points",
        )
        # The table's own header is the selection's full record.
        log.debug("interpolation-point table header", extra=record(
            "centroids.header", file=out_file, lines=header.splitlines()))
    stages.end()

    counted = sel.counted
    refined = sel.refine is not None
    rule_extra: tuple[tuple[str, str], ...] = ()
    if counted is not None:
        if report._verbose():
            report.emit_lines(count_rule_lines(
                counted[0], species=counted[1], written=n_unique,
                refined=refined, budget=budget, auto=sel.auto))
        else:
            rule_extra = tuple(compact_count_rule_rows(
                counted[0], written=n_unique, refined=refined,
                budget=budget, auto=sel.auto,
                occupied_boundary=int(wfn.nelec)))
    report.emit_lines(kmeans_results_lines(
        requested=N_c, candidates=M_cand, pool=n_pool, written=n_unique,
        out_file=out_file, orbit_aware=orbit_aware, n_sym=n_sym,
        windows=(tuple(sel.weight_band_ranges) if sel.start == "density"
                 else (prune_left, prune_right)),
        window_label=("occupied x occupied, the density start"
                      if sel.start == "density" else prune_label),
        density_mode=args.density_mode, prune_rank=prune_rank,
        unpicked=unpicked, lattice=sel.lattice, fft_grid=fft_grid,
        refinement=_refinement_text(args, sel.refine),
        extra_rows=rule_extra))

    if args.plot:
        from common.collectives import rank0_transaction

        def _write_plot():
            from .kmeans_plot import interpolate_density, plot_density_and_centroids
            rho_plot = interpolate_density(weight, (1.0,) * 3)
            plot_density_and_centroids(wfn, rho_plot, centroids_snapped)

        rank0_transaction("kmeans_centroids.png", stage="centroid.plot", write=_write_plot)
    run.complete(files=[
        ("source wavefunctions", "read", wfn_path),
        *((("input deck", "read", args.input),) if args.input else ()),
        ("ISDF interpolation points", "written", os.path.abspath(out_file)),
    ])
    return 0


def _build_selection_header(args, wfn, wfn_path, sel):
    """Build the provenance header + rank-warning metadata for a completed :class:`Selection`."""
    n_unique, n_pool, pruned, prune_rank, unpicked = (
        sel.n_unique, sel.pool, sel.pruned, sel.prune_rank, sel.unpicked,
    )
    weight_label, weight_band_ranges, M_cand = (
        sel.weight_label, sel.weight_band_ranges, sel.M_cand,
    )
    orbit_aware, n_sym, fft_grid, N_c = sel.orbit_aware, sel.n_sym, sel.fft_grid, sel.N_c
    n_val_header, n_cond_header = _resolve_sigma_window(args, wfn)
    prune_left, prune_right, prune_label = prune_band_ranges(
        args, n_val_header, n_cond_header)
    if args.density_mode == "current":
        feature_fit = (
            f"left={weight_band_ranges[0]}, right={weight_band_ranges[1]}: "
            "sqrt(sum_k w_k sum_i,m,n "
            "|Psi_mk^dag alpha_i Psi_nk/alpha_fs|^2); unit band weights")
    else:
        feature_fit = (
            f"left={weight_band_ranges[0]}, right={weight_band_ranges[1]}: "
            "sqrt(sum_k w_k sum_m,n |psi_mk^dag psi_nk|^2); "
            "unit band weights")
    kgrid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift = tuple(float(v) for v in np.asarray(wfn.shift).reshape(-1)[:3])
    prune_state = sketch_pruning_label(args) if pruned else "not applied"
    budget = (None if args.density_mode == "current" else
              centroid_budget(left=prune_left, right=prune_right,
                              nspinor=wfn.nspinor))
    counted = sel.counted
    refined = sel.refine is not None
    rank_warning = pool_rank_warning(
        pool=n_pool, written=n_unique, unpicked=unpicked, budget=budget,
        rule=None if counted is None else counted[0], refined=refined)
    header = format_centroid_header(
        feature_fit=feature_fit, source_wfn=wfn_path,
        weight_label=weight_label,
        num_electrons=float(getattr(wfn, "num_electrons", np.nan)),
        occupied_boundary=int(wfn.nelec), fft_grid=fft_grid,
        kgrid=kgrid, shift=shift,
        seed=sel.refine["kmeans_seed"] if (refined and "kmeans_seed" in sel.refine) else args.seed,
        requested=N_c, candidates=M_cand, written=n_unique,
        pruning=prune_state, prune_rank=prune_rank,
        prune_left=prune_left, prune_right=prune_right,
        prune_label=prune_label, orbit_aware=orbit_aware, n_sym=n_sym,
        density_mode=args.density_mode, pool=n_pool, unpicked=unpicked,
        budget=budget, lattice=sel.lattice)
    if sel.refine is not None:
        from .refine_stage import receipt_line
        header += "\n" + receipt_line(sel.refine)
        if getattr(args, "require_probe_rms", None) is not None:
            header += (
                f"\nnear-gap exchange RMS: {sel.refine['x_near']!r} < {args.require_probe_rms!r} meV "
                f"({_estimate_source(sel.refine)}, {len(sel.starts)} starts tried)"
            )
    return header, budget, prune_left, prune_right, prune_label, rank_warning


def run_interp_points_in_process(
    *,
    input_file: str,
    output_dir: str,
    wfn=None,
    mesh=None,
    density_mode: str = "scalar",
    n_centroids: str | int | None = None,
    refine: str | None = None,
    seed: int | None = None,
    fit_window: str | None = None,
    eqp_tolerance: float | None = None,
    out_path: str | None = None,
) -> dict:
    """In-process interpolation-point selection for ``gw.gw_jax`` ``do_preprocessing``.

    Reuses the caller's initialized runtime, mesh, and ``WfnLoader`` without
    opening a second :class:`RunSession` or resetting global timers. Publishes
    ``<output_dir>/interp_points[_current].dat`` atomically and returns a
    compact receipt dict for the parent report.
    """
    _load_deps()
    t0 = time.perf_counter()
    cli_argv = [
        "-i", str(input_file),
        "--density-mode", str(density_mode),
    ]
    explicit = {"input", "density_mode"}
    if n_centroids is not None:
        cli_argv.insert(0, str(n_centroids))
        explicit.add("n_centroids")
    if refine is not None:
        cli_argv.extend(["--refine", str(refine)])
        explicit.add("refine")
    if seed is not None:
        cli_argv.extend(["--seed", str(int(seed))])
        explicit.add("seed")
    if fit_window:
        cli_argv.extend(["--fit-window", str(fit_window)])
        explicit.add("fit_window")
    if eqp_tolerance is not None:
        cli_argv.extend(["--eqp-tolerance", str(float(eqp_tolerance))])
        explicit.add("tolerance")
    parser = build_parser()
    args = parser.parse_args(cli_argv)
    args._explicit_cli_dests = frozenset(explicit)
    args.sigma_ncond = None
    args.sigma_deck, wfn_path = _resolve_deck(args)
    validate_mode_policy(args)

    from runtime import release_stage_caches
    own_wfn = wfn is None
    if own_wfn:
        sel = select_points(args, wfn_path, keep_weight=False)
    else:
        sel = _select_points_with_wfn(
            args, wfn, wfn_path,
            mode=str(getattr(args, "refine", "none")),
            init_mesh=mesh,
            keep_weight=False,
            stages=_NoStages(),
            row=_NoStages.row,
            report=None,
        )
    try:
        suffix = _out_suffix(args)
        target = (
            os.path.abspath(out_path)
            if out_path
            else os.path.abspath(os.path.join(output_dir, f"interp_points{suffix}.dat"))
        )
        header, _, _, _, _, _ = _build_selection_header(args, sel.wfn, wfn_path, sel)
        _publish_selection(target, sel, header)
        rec = {
            "path": target,
            "n_points": int(sel.n_unique),
            "lattice": tuple(int(v) for v in sel.lattice),
            "fft_grid": tuple(int(v) for v in sel.fft_grid),
            "orbit_aware": bool(sel.orbit_aware),
            "density_mode": str(args.density_mode),
            "refined": sel.refine is not None,
            "refine_reason": getattr(args, "refine_reason", None),
            "j_start": (None if sel.refine is None else float(sel.refine["j_start"])),
            "j_end": (None if sel.refine is None else float(sel.refine["j_end"])),
            "x_near": (None if sel.refine is None else float(sel.refine["x_near"])),
            "elapsed_s": time.perf_counter() - t0,
        }
    finally:
        if own_wfn and hasattr(sel.wfn, "close"):
            sel.wfn.close()
        release_stage_caches()
        gc.collect()
    return rec


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_parser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


if __name__ == "__main__":
    cli_main()
