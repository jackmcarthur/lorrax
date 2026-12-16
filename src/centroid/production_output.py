"""Pure formatting helpers for the production centroid coordinate file and
the ``kmeans.out`` main log (SETTINGS rows and the RESULTS block)."""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import re

from common.preprocessing_output import kv_block_lines, results_lines
from common.report_blocks import ParameterRow, Setting, heading

from .count_rule import AUTO_COUNT, CURRENT_COUNT_SCALE
from common.scientific_output import band_range

#: The kmeans TIMING table: hierarchical ``(label, children | sections...)``.
KMEANS_STAGES = (
    ("WFN & feature weight", (
        ("wavefunction setup", "setup.wfn_io"),
        ("feature weight", "setup.weight"),
    )),
    ("weighted k-means", (
        ("Lloyd iterations", "kmeans"),
        ("orbit snap and unfold", "snap_unfold"),
    )),
    ("Lloyd-state release", "release_before_prune"),
    ("sketch and QRCP prune", "prune"),
)


def validate_mode_policy(args) -> None:
    """Refuse selector switches outside their domain (unified across charge and current modes).
    A left-out ``n_centroids`` becomes ``auto`` here (``args.n_centroids_default`` records it)."""
    if getattr(args, "n_centroids", None) is None:
        args.n_centroids, args.n_centroids_default = AUTO_COUNT, True
    if float(getattr(args, "weight_power", 5.0 / 6.0)) <= 0.0:
        raise ValueError("--weight-power must be positive")
    semicore = getattr(args, "semicore_bands", None)
    if semicore is not None and int(semicore) < 0:
        raise ValueError("--semicore-bands must be >= 0")
    start = getattr(args, "start", "auto")
    starts = int(getattr(args, "starts", 0))
    refined = getattr(args, "refine", "none") in ("coulomb", "auto")
    if starts < 0:
        raise ValueError("--starts must be >= 0")
    if starts > 1 and not (refined and start != "pool"):
        raise ValueError(
            "--starts compares starts by their refinement's estimate of the exchange error; it needs "
            "--refine coulomb or auto with the density start")
    if args.n_centroids == AUTO_COUNT:
        if int(args.sketch_rows) > 0:
            raise ValueError(
                "n_centroids = auto resolves the count after the WFN is "
                "read; leave --sketch-rows at its default")
    if not 0.0 < float(args.sketch_gamma) <= 1.0:
        raise ValueError("--sketch-gamma must lie in (0, 1]")
    if int(args.sketch_rows) < 0 or int(args.sketch_block) < 0:
        raise ValueError("--sketch-rows and --sketch-block must be >= 0")
    if (args.n_centroids != AUTO_COUNT
            and 0 < int(args.sketch_rows) < int(args.n_centroids)):
        raise ValueError("--sketch-rows must be at least n_centroids")


def prune_band_ranges(args, n_val: int, n_cond: int):
    """Resolved pair-density windows, shared by pruning and provenance.

    The windows follow the owner's rule (PAIRS audit, 2026-09-26): left =
    every occupied band plus the deck's Σ conduction window
    ``[0, n_val + ncond)``, right = every band ``[0, n_val + n_cond)``.
    ``args.sigma_ncond`` carries the deck's ``ncond``; when it is ``None``
    (no deck given) the Σ window is unknown and the left leg widens to the
    right one, the full square, a safe superset.  ``--fit-window`` is the one
    override (the ``--prune-window`` choices were removed 2026-10-21; this
    was their default, ``v_x_vc``).  A window that drops an occupied band
    refuses by name.
    """
    top = int(n_val) + int(n_cond)
    fit_window = getattr(args, "fit_window", None)
    if fit_window is not None:
        try:
            fields = str(fit_window).split(",")
            if len(fields) != 2:
                raise ValueError
            left = tuple(int(v) for v in fields[0].split(":"))
            right = tuple(int(v) for v in fields[1].split(":"))
            if len(left) != 2 or len(right) != 2:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "--fit-window must be L0:L1,R0:R1 using integer, 0-based "
                "half-open bounds") from exc
        if any(lo < 0 or hi <= lo or hi > top
               for lo, hi in (left, right)):
            raise ValueError(
                f"--fit-window ranges must be nonempty and lie in [0,{top}); "
                f"got left={left}, right={right}")
        from file_io.centroids import assert_windows_keep_occupied
        assert_windows_keep_occupied(
            left, right, int(n_val), where="kmeans --fit-window")
        return left, right, "explicit feature pair"
    sigma_ncond = getattr(args, "sigma_ncond", None)
    if sigma_ncond is None:
        return ((0, top), (0, top),
                "full protected square: no deck, Sigma window unknown")
    left_top = min(top, int(n_val) + int(sigma_ncond))
    return ((0, left_top), (0, top),
            "(occupied + Sigma conduction) x all bands")


def resolve_sigma_ncond(args, wfn, print_fn=print) -> None:
    """Set ``args.sigma_ncond`` from the input file's parameters (``args.sigma_deck``).

    Its ``ncond``, or ``number_bands_protected`` resolved against the WFN as
    gw resolves it (``gw.gw_config.resolve_band_request``); left as is when
    no input file was given.
    """
    deck = getattr(args, "sigma_deck", None)
    if deck is not None:
        if str(deck.get("screening_diagrams", "w_rpa")).strip().lower() == "w_bse":
            # w_bse evaluates c x c' direct-kernel pair densities across the
            # entire screening manifold, so leave sigma_ncond unset to select
            # centroids on the full square [0, top) x [0, top).
            args.sigma_ncond = None
            return
        from gw.gw_config import resolve_band_request
        args.sigma_ncond = int(resolve_band_request(deck, wfn, print_fn)["ncond"])


#: Below this residual the exact count of crystals with hard shells (Mo
#: 4s4p4d, the 2p of B and N) leaves the rule: a second, steeper tail.
HARD_SHELL_RESIDUAL = 1.0e-5


def _sci(value: float, digits: int = 2) -> str:
    """``1.95e-5``: scientific notation without the padded exponent."""
    mantissa, exponent = f"{float(value):.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _species_text(species) -> str:
    """``2 Cr x 1 + 6 I x 7``: atoms of each species times their outer-shell
    electrons."""
    from file_io.qe_save_reader import _ELEMENTS
    return " + ".join(
        f"{n} {_ELEMENTS[z - 1] if 1 <= z <= len(_ELEMENTS) else f'Z={z}'} x {per}"
        for z, n, per in species)


def count_rule_lines(rule, *, species, written: int, refined: bool,
                     budget=None, auto: bool = False) -> list[str]:
    """The POINT COUNT RULE block of ``kmeans.out``: the rule's inputs, the
    floor with where it comes from, the predicted count at the chosen
    tolerance and at the other two, and this run's count against it.

    ``rule`` and ``species`` come from
    :func:`centroid.count_rule.count_rule_for_windows`.  With the window
    densities (``rule.edge`` set) the floor is the phase-space count and the
    band-count form is printed as the by-hand line, with B replaced by the
    right-window bands inside the material; without them the block spells
    out the band-count form (``species`` is ``None`` when
    ``--semicore-bands`` gave the semicore count).  ``budget`` is
    :func:`centroid_budget`'s safe bound, printed last for comparison.
    """
    from .count_rule import (A_ATOM, A_BAND, BUFFER, GAMMA, J_STAR,
                             TOLERANCES, UNREFINED, count_rule, hard_shell_atoms,
                             residual_coefficients, same_tolerance)
    tol = float(rule.tolerance_mev)
    j0, p = residual_coefficients(tol)
    n_sc = rule.n_semicore
    if species is None:
        semicore = f"N_sc = {n_sc:g} (--semicore-bands)"
    else:
        outer = sum(n * per for _, n, per in species)
        semicore = (f"N_sc = {n_sc:g} = {rule.n_occ:g} electrons - {outer} "
                    f"outer-shell ({_species_text(species)})")
    predicted = rule.predicted(refined)
    ratio = int(written) / float(predicted)
    kind = "refined" if refined else "unrefined"
    short = "" if ratio * BUFFER >= 1.0 else " (below the rule)"
    rows = [
        ("windows", f"L = {rule.L:g}, B = {rule.B:g} (window tops, spinor "
                    f"bands); N_occ = {rule.n_occ:g}; N_at = {rule.n_atoms}"),
    ]
    residual = ("residual", f"J_v = {_sci(j0)} (B/N_occ)^{p:.3g} = "
                            f"{_sci(rule.residual)} at {tol:g} meV RMS on Sigma_x")
    if rule.edge is None:           # the band-count form, step by step
        from dataclasses import replace as _dc_replace
        others = "; ".join(
            f"{t:g} meV: {r.refined} refined, {r.unrefined} unrefined"
            for t, r in ((t, _dc_replace(count_rule(L=rule.L, B=rule.B, n_occ=rule.n_occ,
                                                    n_atoms=rule.n_atoms, n_semicore=n_sc,
                                                    tolerance_mev=t),
                                         scale=float(getattr(rule, "scale", 1.0))))
                         for t in sorted(TOLERANCES, reverse=True)
                         if not same_tolerance(t, tol)))
        rows += [
            ("semicore", semicore),
            ("volume", f"s'^3 = [(L - N_sc)^1/3 + (B - N_sc)^1/3]^3 + 6 N_sc = "
                       f"{rule.volume:.0f}"),
            ("skin", f"b = {A_ATOM:g} N_at^1/3 + {A_BAND:g} (L^1/3 + B^1/3) = "
                     f"{rule.skin:.3f}"),
            residual,
            ("floor", f"N_floor = 1/2 [s' + b ln({_sci(J_STAR)}/J_v)]^3 = "
                      f"{rule.floor:.0f}"),
        ]
    else:                           # the count from the two window densities
        others = "; ".join(f"{t:g} meV: {r} refined, {u} unrefined"
                           for t, r, u in rule.others)
        b_mat = min(rule.B, max(rule.right_material, rule.L))
        hand = count_rule(L=rule.L, B=b_mat, n_occ=rule.n_occ,
                          n_atoms=rule.n_atoms, n_semicore=n_sc, tolerance_mev=tol)
        rows += [
            ("material", f"left window in {100.0 * rule.material_fraction:.1f} % "
                         f"of the cell; {rule.right_material:.0f} of {rule.B:g} "
                         "right-window bands inside it"),
            residual,
            ("floor", f"N_floor(J_v) = {rule.floor:.0f}, phase-space count of the "
                      f"window densities (edge {rule.edge:.0f})"),
            ("by hand", f"1/2 [s' + b ln({_sci(J_STAR)}/J_v)]^3 = {rule.by_hand:.0f} "
                        f"with B -> {b_mat:.0f}, N_sc = {n_sc:g}, b = {hand.skin:.3f}"),
        ]
    scale = float(getattr(rule, "scale", 1.0))
    scale_note = "" if abs(scale - 1.0) < 1e-12 else f", {scale:g}x charge rule"
    rows += [
        ("predicted N", f"{rule.refined} refined ({BUFFER:.2f} x {GAMMA:.2f} x "
                        f"floor{scale_note}); {rule.unrefined} unrefined (x {UNREFINED:.2f})"),
        ("other tolerances", others),
        ("this run", f"{int(written)} written, {kind}: {ratio:.2f} x predicted"
                     + (" (n_centroids = auto)" if auto else "") + short),
        ("scope", "Sigma_x RMS of the bands within 10 eV of the gap (1.0-6.0 meV at 5 asked on 15 cells, 14 at "
                  "or under 5; the refinement's exchange error row is this run's estimate); QP energies needed "
                  "up to 1.8 x (W pole model)"),
    ]
    heavy = hard_shell_atoms(n_sc, [z for z, n, _ in species] if species else [])
    if heavy:
        names = _species_text(tuple((z, 1, 0) for z in heavy)).replace(" x 0", "").replace("1 ", "")
        rows.append(("hard shells", f"own levels of the kept shells ({names}) converge later: 1-45 meV "
                                    "at this count, under 9 meV at 1.15 x (Hf 4f: 16 meV)"))
    elif rule.residual < HARD_SHELL_RESIDUAL:
        rows.append(("hard shells", f"J_v below {_sci(HARD_SHELL_RESIDUAL, 0)}: "
                                    "semicore and 2p shells can need up to twice "
                                    "the count"))
    outside = rule.outside_tested()
    if outside:
        rows.append(("extrapolated", "outside the tested range: "
                                     + ", ".join(outside)))
    if budget is not None:
        rows.append(("safe budget", f"4 S = {budget[0]:.0f}: bound for unrefined "
                                    "points on every material measured"))
    return heading("Point count rule") + kv_block_lines(rows)


class CentroidRankNotEstablished(RuntimeWarning):
    """The point budget stopped the select before the pool was spent."""


def centroid_budget(*, left, right, nspinor: int):
    """``(N_mu, L, B, S)`` of the safe charge centroid budget, or ``None``.

    N_mu ≈ 4·S with S = (L^{1/3} + B^{1/3})³, L and B the left and right
    window widths, per Kramers pair on a spinor WFN.  No accurate count rule
    holds across materials.  4·S reached 5 meV RMS Σ_x (states within 10 eV
    of μ) on every material measured (bcc Fe sets the constant, 3.97) and
    over-spends by up to ~2.8× (CrI3, NiPS3, Si); converge on the system
    when cost matters (manual: theory/isdf.md#isdf-budget).
    """
    per = 2.0 if int(nspinor) == 2 else 1.0
    L = (int(left[1]) - int(left[0])) / per
    B = (int(right[1]) - int(right[0])) / per
    if not (L > 0 and B > 0):
        return None
    S = (L ** (1.0 / 3.0) + B ** (1.0 / 3.0)) ** 3
    return 4.0 * S, L, B, S


def below_count_rule(*, written: int, rule, refined: bool) -> bool:
    """The written count is below the count rule without its buffer."""
    from .count_rule import BUFFER
    return int(written) * BUFFER < rule.predicted(refined)


def pool_rank_warning(*, pool: int, written: int, unpicked: float | None,
                      budget=None, rule=None, refined: bool = False
                      ) -> str | None:
    """The warning for a select the point budget stopped, else ``None``.

    ``unpicked`` is the largest never-picked residual over the floor
    (``prune_candidates_by_sketch``); above 1 the pool still held
    directions when the budget ran out, so the pair-space rank is unmeasured.
    With ``rule`` (:class:`centroid.count_rule.CountRule`) the message gives
    the rule's count for this run (``refined`` or not) beside the 4 S bound.
    """
    if unpicked is None or float(unpicked) <= 1.0:
        return None
    law = ("" if budget is None else
           f"  The safe budget for 5 meV RMS Sigma_x is N_mu ~ 4 S = "
           f"{budget[0]:.0f} (written/budget = "
           f"{int(written) / budget[0]:.2f}).")
    if rule is not None:
        predicted = rule.predicted(refined)
        law = (f"  The count rule gives {predicted} "
               f"{'refined' if refined else 'unrefined'} points for "
               f"{rule.tolerance_mev:g} meV RMS Sigma_x (written/predicted = "
               f"{int(written) / predicted:.2f})"
               + ("." if budget is None else
                  f"; the bound for unrefined points is 4 S = {budget[0]:.0f}."))
    return (f"pair-space rank not established: the point budget stopped the "
            f"sketched QRCP at {int(written)} points while unpicked "
            f"candidates of the {int(pool)}-point pool still carry "
            f"{float(unpicked):.3g}x its floor, so {int(written)} centroids "
            f"are not a complete ISDF basis.{law}  Raise the request or the "
            f"pool (--oversample) until the header reads 'stop: pool spent' "
            f"to measure the rank.")


def _git_commondir(git_dir: Path) -> Path | None:
    cd = git_dir / "commondir"
    if not cd.is_file():
        return None
    raw = cd.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    p = Path(raw)
    return (p if p.is_absolute() else (git_dir / p)).resolve()


@functools.lru_cache(maxsize=1)
def _lorrax_rev8() -> str | None:
    """Short 8-char git revision without spawning subprocesses, or ``None``."""
    try:
        from runtime.source_closure import checkout_version
        ver = checkout_version()
        if isinstance(ver, str):
            m = re.search(r"\b([0-9a-fA-F]{8,40})\b", ver)
            if m:
                return m.group(1)[:8].lower()
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        here = Path(__file__).resolve()
        git_entry = None
        for parent in tuple(here.parents)[:5]:
            cand = parent / ".git"
            if cand.exists():
                git_entry = cand
                break
        if git_entry is None:
            return None
        if git_entry.is_file():
            first = git_entry.read_text(encoding="utf-8", errors="replace").strip()
            if not first.startswith("gitdir:"):
                return None
            raw = first.split(":", 1)[1].strip()
            git_dir = Path(raw)
            if not git_dir.is_absolute():
                git_dir = (git_entry.parent / git_dir).resolve()
        else:
            git_dir = git_entry
        head = (git_dir / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            for base in (git_dir, _git_commondir(git_dir)):
                if base is None:
                    continue
                ref_file = base / ref
                if ref_file.is_file():
                    oid = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                    if re.fullmatch(r"[0-9a-fA-F]{8,40}", oid):
                        return oid[:8].lower()
                packed = base / "packed-refs"
                if packed.is_file():
                    for ln in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                        parts = ln.strip().split()
                        if len(parts) >= 2 and parts[1] == ref and re.fullmatch(r"[0-9a-fA-F]{8,40}", parts[0]):
                            return parts[0][:8].lower()
            return None
        if re.fullmatch(r"[0-9a-fA-F]{8,40}", head):
            return head[:8].lower()
    except (OSError, ValueError):
        return None
    return None


def format_centroid_header(*, feature_fit: str, source_wfn: str,
                           weight_label: str, num_electrons: float,
                           occupied_boundary: int, fft_grid, kgrid, shift,
                           seed: int, requested: int,
                           candidates: int, written: int, pruning: str,
                           prune_rank: int | None, prune_left, prune_right,
                           prune_label: str, orbit_aware: bool, n_sym: int,
                           density_mode: str, pool: int,
                           unpicked: float | None = None,
                           budget=None, lattice=None) -> str:
    """Centroid-table provenance, kept pure so the file contract is gated.

    ``rho_power=1`` stays in the ``selection:`` line although ``--rho-power``
    was removed (2026-10-21): the k-means mass is always the measured feature
    norm, and the line keeps its byte layout for existing tables and the
    hsuite reference.  ``lattice`` (the rows' lattice) other than ``fft_grid``
    (the Coulomb refinement) changes only the ``coordinates:`` line.
    """
    rank_note = ""
    if prune_rank is not None:
        stop = (f"stop: pool spent, largest unpicked residual "
                f"{float(unpicked):.3g}x the floor; the pair-space rank is at "
                f"least {int(prune_rank)} and a larger pool can raise it"
                if float(unpicked) <= 1.0 else
                f"stop: point budget, largest unpicked residual "
                f"{float(unpicked):.3g}x the floor; the pair-space rank "
                f"exceeds {int(prune_rank)} and is not measured")
        rank_note = (f"\npool rank={int(prune_rank)} of {int(written)} kept "
                     f"pivots on a {int(pool)}-point pool; {stop}")
    if budget is not None:
        n_mu, L, B, S = budget
        rank_note += (
            f"\nbudget: N_mu(5 meV RMS Sigma_x) ~ 4 S, S = (L^1/3 + B^1/3)^3 "
            f"= {S:.4g}, so {n_mu:.0f} at L={L:g}, B={B:g}; "
            f"written/budget={int(written) / n_mu:.2f} (safe on every "
            f"material measured; can over-spend ~2.8x)")
    channel = ("gamma^0 (charge) ISDF" if density_mode == "scalar" else
               "gamma^{1,2,3} (current) ISDF")
    rev = _lorrax_rev8()
    tag = f"LORRAX 1.0 ({rev})" if rev else "LORRAX 1.0"
    kind_tag = "charge" if density_mode == "scalar" else "current"
    return (
        f"{tag} | interp-points | {kind_tag} | {int(written)} points\n"
        "LORRAX ISDF centroid coordinates (fractional crystal units)\n"
        f"feature fit: {feature_fit}\n"
        f"source wavefunctions: {os.path.abspath(source_wfn)}\n"
        f"selection metric: {weight_label}\n"
        f"electrons: {float(num_electrons):.8g}; "
        f"occupied-band boundary: {int(occupied_boundary)}\n"
        f"FFT grid: {tuple(fft_grid)}; k grid: {tuple(kgrid)}; "
        f"shift: {tuple(shift)}\n"
        f"selection: weighted k-means; seed={int(seed)}; "
        f"rho_power=1; requested={int(requested)}; "
        f"candidates={int(candidates)}; written={int(written)}\n"
        f"pruning: {pruning}; pair-density windows "
        f"left={tuple(prune_left)}, right={tuple(prune_right)} "
        f"({prune_label}){rank_note}\n"
        f"symmetry closure: {'orbit-aware' if orbit_aware else 'literal points'}; "
        f"spatial operations={int(n_sym)}\n"
        + (f"coordinates: x y z snapped to FFT grid; {int(written)} unique points\n"
           if lattice is None or tuple(lattice) == tuple(fft_grid) else
           f"coordinates: x y z = n/M on the centroid lattice "
           f"{tuple(int(m) for m in lattice)}; {int(written)} unique points\n")
        + f"intended channels: {channel}"
    )


def _windows_text(left, right) -> str:
    """0-based half-open band windows as 1-based bands: ``left 1-3 x right 1-7``."""
    return (f"left {band_range(int(left[0]), int(left[1]))} x right "
            f"{band_range(int(right[0]), int(right[1]))}")


def kmeans_settings_rows(args, *, source) -> list:
    """The kmeans SETTINGS rows from the parsed command line; ``source(*flags)``
    says whether a flag was given (``ProductionReport.flag_source``)."""
    oversample = float(args.oversample)
    auto = args.n_centroids == AUTO_COUNT
    n_c = 0 if auto else int(args.n_centroids)
    m_cand = int(math.ceil(n_c * oversample)) if oversample > 1.0 else n_c
    current = args.density_mode == "current"
    tolerance = float(getattr(args, "tolerance", 5))
    start = getattr(args, "start", "auto")
    refine = getattr(args, "refine", "none")
    refined = refine == "coulomb"
    resolved = (start if start != "auto" else
                "auto" if refine == "auto" else
                "density" if refined else "pool")
    rule_desc = (f"{CURRENT_COUNT_SCALE:g}x the charge count rule at {tolerance:g} meV, set once the windows are read"
                 if (auto and current) else
                 f"the count rule's N at {tolerance:g} meV, set once the windows are read"
                 if auto else
                 "point budget: the centroids requested")
    rows = [
        Setting("n_centroids", AUTO_COUNT if auto else str(n_c),
                "default" if getattr(args, "n_centroids_default", False) else "cli",
                rule_desc),
        Setting("oversample", f"{oversample:g}", source("--oversample"),
                "not used: the density start places N points"
                if resolved == "density" else
                (f"{oversample:g} x N k-means candidates" if auto else
                 f"{m_cand} k-means candidates") + ", pruned by sketched QRCP"
                if oversample > 1.0 else "no pruning"),
        Setting("density_mode", str(args.density_mode), source("--density-mode"),
                "transverse current Gram (gamma^{1,2,3} ISDF)" if current
                else "charge Gram (gamma^0 ISDF)"),
        Setting("seed", str(int(args.seed)), source("--seed"),
                "k-means start; same seed and ranks, same points"),
    ]
    if args.fit_window is not None:
        rows.append(Setting("fit_window", str(args.fit_window), "cli",
                            "left,right band windows, 0-based, half-open"))
    else:
        rows.append(Setting("band windows",
                            "deck ncond" if args.input is not None else "all bands",
                            "deck" if args.input is not None else "default",
                            "left: occupied + deck ncond; right: every WFN band"
                            if args.input is not None else
                            "no deck: every WFN band on both legs"))
    rows.append(Setting("symmetries",
                        "off" if args.no_symmetries else "on",
                        source("--no-symmetries"),
                        "literal points" if args.no_symmetries else
                        "closed under the decorated-atom space group"))
    rows.append(Setting("weight_power", f"{float(args.weight_power):.4g}",
                        source("--weight-power"),
                        "k-means mass = (diag q=0 Gram)^P"))
    rows.append(Setting("sketch_rows", str(int(args.sketch_rows) or "auto"),
                        source("--sketch-rows"), "r' = N + max(64, ceil(0.1 N))"
                        if not int(args.sketch_rows) else "sketch rows r'"))
    rows.append(Setting("sketch_block", str(int(args.sketch_block) or "auto"),
                        source("--sketch-block"), "orbits per block; auto: "
                        "max(1, 1024 // largest orbit)"))
    rows.append(Setting("sketch_gamma", f"{float(args.sketch_gamma):g}",
                        source("--sketch-gamma"), "in-block acceptance cut"))
    rows.append(Setting("refine", refine, source("--refine"),
                        "coulomb when the run qualifies, else none; RESULTS says which"
                        if refine == "auto" else
                        "Coulomb-weighted descent of the orbit-closed set" if refined else
                        "the selection is written as it is"))
    rows.append(Setting("start", resolved, source("--start"),
                        "k-means on the occupied density at N; no pool, no prune"
                        if resolved == "density" else
                        "density if the refinement runs, else pool" if resolved == "auto" else
                        "k-means on a pool, pruned by sketched QRCP"))
    if int(getattr(args, "starts", 0)):
        rows.append(Setting("starts", str(int(args.starts)), "cli",
                            "k-means seeds refined; the lowest estimated exchange error is kept"))
    rows.append(Setting("tolerance", f"{tolerance:g} meV", source("--tolerance"),
                        "count rule: RMS Sigma_x error of the predicted N"))
    semicore = getattr(args, "semicore_bands", None)
    if semicore is not None:
        rows.append(Setting("semicore_bands", str(int(semicore)), "cli",
                            "count rule: N_sc given, not read from the atoms"))
    return rows


def sketch_pruning_label(args) -> str:
    """The centroid header's ``pruning:`` value."""
    from .sketch_select import sketch_rows_default
    rows = int(args.sketch_rows) or sketch_rows_default(int(args.n_centroids))
    block = int(args.sketch_block) or "auto"
    return (f"sketched QRCP (Khatri-Rao Gaussian sketch, r'={rows}, "
            f"seed={int(args.seed)}, block={block} orbits, "
            f"gamma={float(args.sketch_gamma):g}; pool rank estimated on the "
            f"sketch, r' >= budget)")


def rank_text(*, prune_rank, written: int, pool: int, unpicked) -> str:
    """What the sketched QRCP measured, in one row value."""
    if prune_rank is None:
        return "not measured (no pruning)"
    if unpicked is not None and float(unpicked) <= 1.0:
        return (f"at least {int(prune_rank)} (pool spent: largest unpicked residual "
                f"{float(unpicked):.3g} x the floor); {int(prune_rank)} of "
                f"{int(written)} points are independent directions")
    return (f"NOT established: the point budget stopped the select at "
            f"{int(written)} points of the {int(pool)}-point pool (largest "
            f"unpicked residual {float(unpicked):.3g} x the floor); "
            f"{int(prune_rank)} kept pivots")


def compact_count_rule_rows(rule, *, written: int, refined: bool,
                            budget=None, auto: bool = False,
                            occupied_boundary: int | None = None) -> list[tuple[str, str]]:
    """Compact count-rule receipt for default ``kmeans.out`` RESULTS."""
    from .count_rule import BUFFER
    tol = float(rule.tolerance_mev)
    predicted = int(rule.predicted(refined))
    ratio = int(written) / float(predicted)
    kind = "refined" if refined else "unrefined"
    short = " (below rule)" if ratio * BUFFER < 1.0 else ""
    auto_txt = ", auto" if auto else ""
    scale = float(getattr(rule, "scale", 1.0))
    scale_txt = "" if abs(scale - 1.0) < 1e-12 else f", {scale:g}x charge"
    rows = [
        ("count rule",
         f"{int(written)} written vs {predicted} predicted ({ratio:.2f}x at "
         f"{tol:g} meV RMS Sigma_x, {kind}{scale_txt}{auto_txt}){short}"),
    ]
    if occupied_boundary is not None:
        rows.append(("occupied edge", f"band {int(occupied_boundary)} (nelec boundary)"))
    if budget is not None:
        n_mu_b, L, B, S = budget
        rows.append((
            "safe budget",
            f"4 S = {n_mu_b:.0f} [S = (L^1/3 + B^1/3)^3 = {S:.4g} at L={L:g}, B={B:g}]",
        ))
    return rows


def kmeans_parameter_rows(
    args,
    *,
    source,
    n_centroids_resolved: int | None = None,
    windows=None,
    refine_resolved: str | None = None,
    start_resolved: str | None = None,
    oversample_resolved: float | None = None,
) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS table emitted after WFN & policy resolution."""
    auto = args.n_centroids == AUTO_COUNT or getattr(args, "n_centroids_default", False)
    nc_val = (f"{int(n_centroids_resolved)} (auto)" if (auto and n_centroids_resolved)
              else AUTO_COUNT if auto else str(int(args.n_centroids)))
    nc_src = "auto" if auto else "cli"
    current = args.density_mode == "current"
    refine_val = str(refine_resolved if refine_resolved is not None else getattr(args, "refine", "none"))
    start_val = str(start_resolved if start_resolved is not None else getattr(args, "start", "auto"))
    oversample = float(args.oversample if oversample_resolved is None else oversample_resolved)
    oversample_src = (
        "auto" if (oversample_resolved is not None and float(oversample_resolved) != float(args.oversample)
                   and source("--oversample") != "cli")
        else source("--oversample")
    )
    rows: list[ParameterRow] = [
        ParameterRow("n_points", nc_val, nc_src),
        ParameterRow("density_mode", "current (gamma^i)" if current else "charge (gamma^0)",
                     source("--density-mode")),
        ParameterRow("start", start_val, source("--start")),
        ParameterRow("refine", refine_val, source("--refine")),
    ]
    if start_val != "density":
        rows.append(ParameterRow(
            "oversample",
            f"{oversample:g} (sketched QRCP)" if oversample > 1.0 else "1 (no prune)",
            oversample_src,
        ))
    if windows is not None:
        win_src = "cli" if args.fit_window is not None else ("deck" if args.input else "default")
        rows.append(ParameterRow("band_windows", _windows_text(windows[0], windows[1]), win_src))
    rows.append(ParameterRow(
        "symmetries", "off" if args.no_symmetries else "orbit-closed",
        source("--no-symmetries"),
    ))
    rows.append(ParameterRow("seed", str(int(args.seed)), source("--seed")))
    rows.append(ParameterRow("tolerance", f"{float(getattr(args, 'tolerance', 5)):g} meV",
                             source("--tolerance")))
    # Internal sketch/weight knobs only when explicitly overridden on CLI.
    if source("--weight-power") == "cli":
        rows.append(ParameterRow("weight_power", f"{float(args.weight_power):.4g}", "cli"))
    if int(args.sketch_rows) > 0:
        rows.append(ParameterRow("sketch_rows", str(int(args.sketch_rows)), "cli"))
    if int(args.sketch_block) > 0:
        rows.append(ParameterRow("sketch_block", str(int(args.sketch_block)), "cli"))
    if source("--sketch-gamma") == "cli":
        rows.append(ParameterRow("sketch_gamma", f"{float(args.sketch_gamma):g}", "cli"))
    if int(getattr(args, "starts", 0)) > 0:
        rows.append(ParameterRow("starts", str(int(args.starts)), "cli"))
    return rows


def kmeans_results_lines(*, requested: int, candidates: int, pool: int,
                         written: int, out_file: str, orbit_aware: bool,
                         n_sym: int, windows, window_label: str,
                         density_mode: str, prune_rank, unpicked,
                         lattice=None, fft_grid=None, refinement=None,
                         extra_rows: tuple[tuple[str, str], ...] = ()) -> list[str]:
    """The kmeans RESULTS block: what was written, the selection funnel, the
    symmetries, the sampling metric and the measured pair-space rank (the
    count against the rule is the POINT COUNT RULE block above it).
    ``lattice`` other than ``fft_grid`` (a refined table) names the rows'
    lattice in the ``symmetries`` row instead of the FFT grid."""
    placed = ("snapped to the FFT grid"
              if lattice is None or tuple(lattice) == tuple(fft_grid) else
              f"rows on the interpolation lattice {tuple(int(m) for m in lattice)}")
    left, right = windows
    metric = ("transverse current" if density_mode == "current" else "charge")
    rows = [
        ("interp points", f"{int(written)} written to {os.path.basename(str(out_file))} "
                          f"({int(requested)} requested)"),
        ("selection", f"{int(requested)} requested -> {int(candidates)} k-means "
                      f"candidates -> {int(pool)}-point pool -> {int(written)} written"),
        ("symmetries", f"closed under {int(n_sym)} spatial operations "
                       f"(decorated atoms); {placed}"
                       if orbit_aware else
                       f"none imposed, literal points; {placed}"),
        ("sampling metric", f"sqrt(diag q=0 {metric} Gram) on "
                            f"{_windows_text(left, right)} ({window_label}), "
                            "unit band weights"),
        ("pair-space rank", rank_text(prune_rank=prune_rank, written=written,
                                      pool=pool, unpicked=unpicked)),
    ]
    if refinement is not None:
        rows.append(("refinement", str(refinement)))
    rows.extend((str(k), str(v)) for k, v in extra_rows)
    return results_lines(rows)


__all__ = [
    "below_count_rule",
    "centroid_budget",
    "compact_count_rule_rows",
    "count_rule_lines",
    "CentroidRankNotEstablished",
    "format_centroid_header",
    "KMEANS_STAGES",
    "kmeans_parameter_rows",
    "kmeans_results_lines",
    "kmeans_settings_rows",
    "rank_text",
    "pool_rank_warning",
    "prune_band_ranges",
    "sketch_pruning_label",
    "validate_mode_policy",
]
