"""Unified configuration for LORRAX GW calculations; see docs/dev/gw_config_contracts.md."""

from __future__ import annotations

import configparser
import enum
import logging
import os
import re
from dataclasses import dataclass, field, replace as _dc_replace
from pathlib import Path

import numpy as np

from common.units import RYD_TO_EV

#: ``common.log.get_logger(__name__)``, named directly: tests/test_env_grammar.py
#: loads this file alone under stub packages, and importing ``common.log`` there
#: would execute a second copy of it (a second fallback handler on ``lorrax``).
log = logging.getLogger(f"lorrax.{__name__}")

from common.four_current_model import resolve_four_current_representation

# The estimator vocabulary lives with the estimators, not here: a second copy
# of the value list is a second thing to keep in step.  ``band_extrapolation``
# imports only ``common``, so this cannot cycle.
from .band_extrapolation import (
    BAND_EXTRAPOLATION_ESTIMATOR_DEFAULT,
    BAND_EXTRAPOLATION_ESTIMATORS,
    BRACKET_SCHEME_DEFAULT,
    BRACKET_SCHEMES,
    parse_band_checkpoints,
)


# ---------------------------------------------------------------------------
#  Environment grammar — ONE boolean vocabulary for the GW init/config layer
# ---------------------------------------------------------------------------
#
# THIS IS THE CANONICAL COPY.  The tree still carries the same recognised
# token set in three other places, each with a reason:
#
#   * ``ffi/common/gate.py::MODE_SPELLINGS`` — three-valued (auto/off/on).
#     Its ``auto`` is load-bearing (a gate may DEMOTE and say so), so it is
#     deliberately NOT folded into a two-valued test; only its on/off halves
#     are the same vocabulary as ours.
#   * ``runtime.__init__._FALSY_TOKENS`` — the sanctioned two-valued
#     falsy-test resolver (the two-resolver doctrine,
#     docs/architecture/layers.md): ``runtime`` must resolve knobs BEFORE
#     jax/config imports are safe, so it keeps its own tiny parser.
# ``isdf/core.py``'s ``_env_bool`` — historically the fourth copy — was
# retired by the P1.3 unification (2026-07-31): ``isdf.core`` now imports
# :func:`env_bool` from here (L1→L1; ``gw/__init__`` pulls only this
# jax-free module, so the import adds nothing and cannot cycle).  The
# remaining copies are pinned set-equal by
# ``tools/lint/test_env_grammar.py::test_defect3_vocabulary_has_not_drifted``,
# which reads them straight out of the source text, without importing jax,
# and fails on any drift.
#
# SEMANTICS:
#   unset or blank      -> the caller's default
#   a truthy spelling   -> True        (case- and whitespace-insensitive)
#   a falsy spelling    -> False
#   anything else       -> False, AND announced once (see ``env_bool``)
#
# Resolving an unrecognised token to something other than False would
# split the grammar between converted and unconverted readers of the same
# knob; adding telemetry does not.

# ONE GRAMMAR, AND IT NO LONGER LIVES HERE (2026-08-22).  The table, the
# announcement and the memo moved DOWN to ``runtime.env_flags`` — L3, no
# jax, no config — because the parsers that still swallowed an
# unrecognised token silently were in ``file_io`` and ``runtime``, which
# are L3 and may not import this module.  A grammar only the top layer can
# reach is a grammar the layers below re-invent, which is exactly what
# ``_slab_io_ffi._env_flag`` and ``runtime._env_falsy`` had done.
#
# The names below are re-exports, kept because this module's four owned
# files, ``isdf.core`` and ``tools/lint/test_env_grammar.py`` all reach for
# ``gw_config.env_bool`` by name.  Behaviour is unchanged in every token.
from runtime.env_flags import (  # noqa: E402
    ANNOUNCED as _ENV_ANNOUNCED,
    ENV_FALSE as _ENV_FALSE,
    ENV_TRUE as _ENV_TRUE,
    env_bool,
    reset_env_announce_state,
)


def env_float(name: str, default: float, *, print_fn=print,
              refuse: bool = False) -> float:
    """Canonical numeric env parse: unset/blank → default, bad → ANNOUNCE (or, with ``refuse=True``, RAISE); see docs/dev/gw_config_contracts.md."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        if refuse:
            raise ValueError(
                f"{name}={raw!r} is not a number.  Accepted: a float "
                f"(e.g. '1e-6'), or unset/blank for the default "
                f"({default!r}).  Refusing rather than running with a "
                f"value the caller did not choose.") from None
        key = (name, raw)
        if key not in _ENV_ANNOUNCED:
            _ENV_ANNOUNCED.add(key)
            print_fn(f"  *** LORRAX SANITY: {name}={raw!r} is not a number; "
                     f"falling back to {default}.  The knob is NOT in "
                     f"force. ***")
        return default


# ---------------------------------------------------------------------------
#  XLA GPU memory environment — RE-EXPORTED, not defined here
# ---------------------------------------------------------------------------
#
# These four names used to be defined in this file, ~280 lines of them, and
# ``runtime.collect_startup_facts`` imported them from here — an L3 module
# reaching up into the GW driver package for something that knows nothing
# about GW.  They now live in :mod:`runtime.xla_memory`, next to
# ``runtime.set_default_env``, which is the code that decides which of these
# variables LORRAX ships.  See that module's docstring for the four traps it
# encodes and the measurements behind them (jobs 7882443 / 7882447).
#
# The re-export is not a compatibility shim to be swept away: ``gw_init``
# captions the ζ-fit peak and ``gw_output`` prints the startup banner from
# these, and reading them as ``gw_config.<name>`` is how those call sites and
# ``tools/lint/test_env_grammar.py`` are written.  Keeping the alias here costs one
# import and keeps the deck-level vocabulary in one place.
#
# ``runtime`` imports jax only inside function bodies, so this import does NOT
# cost gw_config its jax-free property (the login-node config tests and
# ``gw_output``'s banner both depend on that).
from runtime.xla_memory import (       # noqa: F401
    XlaGpuMemoryEnv,
    XlaPoolReading,
    classify_xla_pool,
    resolve_xla_gpu_memory_env,
)
from lxkit import memory as _lx_memory
DIAGNOSTICS_MODES = _lx_memory.DIAGNOSTICS_MODES
diagnostics_env = _lx_memory.diagnostics_env
resolve_diagnostics = _lx_memory.resolve_diagnostics


# ---------------------------------------------------------------------------
#  Enums
# ---------------------------------------------------------------------------

class ComputeMode(str, enum.Enum):
    """The single axis describing what self-energy is computed; see docs/dev/gw_config_contracts.md."""

    X_ONLY = "x_only"
    COHSEX = "cohsex"
    GN_PPM = "gn_ppm"
    HL_PPM = "hl_ppm"
    MPA = "mpa"
    TANGENTIAL = "tangential"

    @property
    def needs_screening(self) -> bool:
        """True for COHSEX / GN-PPM / HL-PPM / MPA; False for bare X."""
        return self is not ComputeMode.X_ONLY

    @property
    def is_dynamic(self) -> bool:
        """True when the mode builds a Σ_c(ω) grid: GN/HL-PPM and MPA; see docs/dev/gw_config_contracts.md."""
        return self in (ComputeMode.GN_PPM, ComputeMode.HL_PPM,
                        ComputeMode.MPA, ComputeMode.TANGENTIAL)

    @property
    def is_pole_route(self) -> bool:
        """The full-frequency pole route: ``mpa`` (elementwise MPA fit of W) and
        ``tangential`` (the tangential W model).  They share the screening,
        Σ_c pole executor and restart path; where they differ the code reads
        ``config.sigma.w_model``, which ``compute_mode`` sets."""
        return self in (ComputeMode.MPA, ComputeMode.TANGENTIAL)

    @property
    def ppm_model(self) -> str | None:
        """``'gn'`` for GN-PPM, ``'hl'`` for HL-PPM, else None; see docs/dev/gw_config_contracts.md."""
        return {
            ComputeMode.GN_PPM: "gn",
            ComputeMode.HL_PPM: "hl",
        }.get(self)


class BispinorGWMode(str, enum.Enum):
    """How the four-current photon channels enter the GW self-energy; see docs/dev/gw_config_contracts.md."""

    BARE_TRANSVERSE = "bare_transverse"
    FULL_TANGENTIAL = "full_tangential"
    FULL_STATIC_COHSEX = "full_static_cohsex"


#: Retired ``band_extrapolation_estimator`` values: {value: why}.
_RETIRED_BAND_EXTRAPOLATION_ESTIMATORS: dict[str, str] = {
    "band_index_only": (
        "the two-parameter S_inf + A/N least squares was deleted by owner "
        "ruling 2026-09-27 (\"get rid of band number only\").  Against the "
        "accurate BANDTRUTH truth it was the worst estimator, 43 / 79 meV "
        "median / max at N3 = 152 (sandbox claims 2860, 2866)."),
}


#: Retired ``bispinor_gw`` spellings: {value: (gate id, want, why)}.  ONE
#: table so a retired value cannot be refused in one message shape here and
#: another one three releases later.
_RETIRED_BISPINOR_GW_MODES: dict[str, tuple[str, str, str]] = {
    "charge_hall_cubature": (
        "bispinor_gw_charge_hall_cubature_retired",
        "bispinor_gw = full_static_cohsex",
        "the packed static COHSEX mode always runs the Gamma-cell "
        "completion this spelling used to select (bare <D> into V, the "
        "charge S00/wing head into W); the Hall CT/TC term is taken from "
        "static_gauge_hall_file when that artifact exists and is "
        "sigma_H = 0 otherwise (owner ruling 2026-09-01)"),
    "pauli_reference_bare_transverse": (
        "bispinor_gw_pauli_reference_retired",
        "bispinor_gw = bare_transverse",
        "the carrier it selected (the Pauli two-spinor for charge/CC, raw "
        "kinetic balance for the current vertices) is the carrier of every "
        "shipped mode since 2026-11-11, so the spelling selects nothing "
        "(docs/architecture/decisions.md#pauli-four-current)"),
    "isometric_kinetic_balance_bare_transverse": (
        "bispinor_gw_isometric_kinetic_balance_retired",
        "bispinor_gw = bare_transverse",
        "this was a carrier-comparison mode whose own scalar q->0 head was "
        "the two-spinor artifact -- a mode that admits its own head is not "
        "a calculation.  Its lift, then named 'isometric', became the "
        "normalized RKB carrier, which was removed on 2026-11-11: a "
        "four-component charge double counts the spin-orbit terms of the "
        "fully relativistic pseudopotential "
        "(docs/architecture/decisions.md#pauli-four-current)"),
}


def coerce_bispinor_gw_mode(value) -> BispinorGWMode:
    if isinstance(value, BispinorGWMode):
        return value
    raw = getattr(value, "value", value)
    from runtime.renames import check_deck_value
    spelling = check_deck_value("gw", "bispinor_gw", str(raw).strip().lower())
    retired = _RETIRED_BISPINOR_GW_MODES.get(spelling)
    if retired is not None:
        gate, want, why = retired
        raise ValueError(
            f"GATE {gate}: bispinor_gw = {spelling} no longer exists.\n"
            f"  got:  bispinor_gw = {spelling}\n"
            f"  want: {want}\n"
            f"  why:  {why}.\n"
            "  doc:  docs/input_reference.md, bispinor_gw.")
    try:
        return BispinorGWMode(spelling)
    except ValueError as exc:
        raise ValueError(
            f"bispinor_gw={raw!r} is not a known mode; expected one of: "
            f"{', '.join(v.value for v in BispinorGWMode)}."
        ) from exc


def uses_four_spinor_finite_q_charge(bispinor: bool, bispinor_gw) -> bool:
    """Whether finite-q scalar channels use a four-spinor carrier."""
    return resolve_four_current_representation(
        bool(bispinor), coerce_bispinor_gw_mode(bispinor_gw)
    ).charge_bispinor


#: The LEGACY spellings of the self-energy axis, and the canonical key that
#: replaces each.  ``compute_mode`` / ``qp_solver`` are the load-bearing axes
#: (see :meth:`LorraxConfig.compute_mode` / :meth:`LorraxConfig.qp_solver`);
#: these five booleans/strings are the vocabulary that predates them and that
#: every deck in the tree still writes.
#:
#: They are still parsed and still honored -- a deck that names one keeps
#: running -- but naming one now prints a deprecation note saying what to
#: write instead.  A key honored in silence beside a canonical twin is how a
#: tree ends up with two vocabularies for one axis and no way to tell which
#: one a given run resolved through.
#:
#: RETIREMENT IS A SEPARATE DECISION and has not been taken; this row is the
#: warning stage of it.  The migration shape is the tree's own
#: (``nband`` -> ``number_bands``, ``sigma_band_extrapolation`` ->
#: ``use_band_extrapolation``): note first, remove later.
LEGACY_SIGMA_AXIS_KEYS: dict[str, str] = {
    "do_screened": "compute_mode = x_only | cohsex | gn_ppm | hl_ppm | mpa",
    "use_ppm_sigma": "compute_mode = gn_ppm | hl_ppm",
    "ppm_model": "compute_mode = gn_ppm | hl_ppm",
    "self_consistent": "qp_solver = self_consistent",
    "sigma_at_dft_energies": "qp_solver = one_shot_dft (now the default)",
}


def announce_legacy_sigma_axis_keys(named_keys, resolved_mode, resolved_solver,
                                    *, print_fn=print) -> tuple[str, ...]:
    """Print one deprecation note per LEGACY self-energy-axis key the deck named; see docs/dev/gw_config_contracts.md."""
    named = frozenset(str(k).strip().lower() for k in (named_keys or ()))
    hit = tuple(k for k in LEGACY_SIGMA_AXIS_KEYS if k in named)
    if not hit:
        return ()
    mode = getattr(resolved_mode, "value", resolved_mode)
    solver = getattr(resolved_solver, "value", resolved_solver)
    print_fn(
        f"  [config provenance] this deck names {len(hit)} LEGACY "
        f"self-energy-axis key(s); they are honored, and the canonical axes "
        f"resolved to compute_mode = {mode}, qp_solver = {solver}.")
    for key in hit:
        print_fn(f"    {key} -> write {LEGACY_SIGMA_AXIS_KEYS[key]} instead")
    return hit


class SigmaChannel(str, enum.Enum):
    """One term of Σ that a compute mode either builds or does not; see docs/dev/gw_config_contracts.md."""

    X = "x"
    SX = "sx"
    COH = "coh"
    C_OMEGA = "c_omega"

    @property
    def label(self) -> str:
        """How the channel is spelled in prose and in operator messages; see docs/dev/gw_config_contracts.md."""
        return {
            SigmaChannel.X: "Σ_X",
            SigmaChannel.SX: "Σ_SX",
            SigmaChannel.COH: "Σ_COH",
            SigmaChannel.C_OMEGA: "Σ_c(ω)",
        }[self]


#: WHICH Σ CHANNELS EACH MODE ACTUALLY BUILDS — the table the writers ask
#: instead of hand-checking mode strings.
#:
#: This formalises a rule the tree was already obeying by hand.  The QSGW
#: plotting appendix (``gw_output.write_qsgw_qp_ladders``, landed
#: 2026-08-08) omits ``qp_static_cohsex_ev`` on a run that did not build
#: Σ_SX and Σ_COH and says so in one rank-0 line, because the alternative
#: — putting a different operator under that dataset's name — is worse
#: than the dataset's absence.  That judgement is right and it is not
#: specific to that writer or to those two channels, so the fact it turns
#: on lives here, once, and the writer reads it.
#:
#: THE RULE FOR ADDING A MODE: give it a row.  Every member of
#: :class:`ComputeMode` must appear (``tests/test_ff_compute_mode.py``
#: fails otherwise), and :func:`sigma_channels_for` refuses by name for a
#: mode with no row rather than returning an empty set — an empty set
#: would read as "this mode builds nothing", which is a legible answer,
#: and a legible wrong answer is the failure this table exists to stop.
#:
#: MPA's row is what the fit stage WILL build: Σ_x as usual, plus Σ_c(ω)
#: evaluated from the complex poles (Ω_p, B_p) instead of from a
#: two-point plasmon-pole fit.  Same channels as the PPM modes, different
#: producer — which is exactly why the table alone cannot be the safety
#: net, and why the mode also refuses to run (below).
MODE_SIGMA_CHANNELS: dict[ComputeMode, frozenset[SigmaChannel]] = {
    ComputeMode.X_ONLY: frozenset({SigmaChannel.X}),
    ComputeMode.COHSEX: frozenset({SigmaChannel.X, SigmaChannel.SX,
                                   SigmaChannel.COH}),
    ComputeMode.GN_PPM: frozenset({SigmaChannel.X, SigmaChannel.C_OMEGA}),
    ComputeMode.HL_PPM: frozenset({SigmaChannel.X, SigmaChannel.C_OMEGA}),
    ComputeMode.MPA: frozenset({SigmaChannel.X, SigmaChannel.C_OMEGA}),
    ComputeMode.TANGENTIAL: frozenset({SigmaChannel.X, SigmaChannel.C_OMEGA}),
}


def sigma_w_model_of(compute_mode) -> str:
    """The pole route's W model, set by ``compute_mode`` alone (the old
    ``sigma_w_model`` deck key refuses): ``"tangential"`` under
    ``compute_mode = tangential``, else ``"mpa"`` (the elementwise fit; read
    only on the pole route)."""
    raw = str(getattr(compute_mode, "value", compute_mode) or "").strip().lower()
    return "tangential" if raw == ComputeMode.TANGENTIAL.value else "mpa"


def coerce_compute_mode(mode) -> ComputeMode:
    """Accept a :class:`ComputeMode`, its ``.value``, or a bare string; see docs/dev/gw_config_contracts.md."""
    if isinstance(mode, ComputeMode):
        return mode
    raw = getattr(mode, "value", mode)
    try:
        return ComputeMode(str(raw).strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"compute_mode={raw!r} is not a known mode; expected one of: "
            f"{', '.join(m.value for m in ComputeMode)}."
        ) from exc


class HeadCorrection(str, enum.Enum):
    """Finite-grid treatment of the singular macroscopic ``q -> 0`` head; see docs/dev/gw_config_contracts.md."""

    FULL = "full"
    OFF = "off"


def coerce_head_correction(value) -> HeadCorrection:
    """Normalize the public head policy without a silent fallback."""
    if isinstance(value, HeadCorrection):
        return value
    raw = getattr(value, "value", value)
    try:
        return HeadCorrection(str(raw).strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"head_correction={raw!r} is not a known policy; expected one "
            f"of: {', '.join(v.value for v in HeadCorrection)}."
        ) from exc


class ScreeningDiagrams(str, enum.Enum):
    """WHICH DIAGRAMS build the W that Σ consumes — the screening axis; see docs/dev/gw_config_contracts.md."""

    W_RPA = "w_rpa"
    W_BSE = "w_bse"
    W_RPA_RESOLVENT = "w_rpa_resolvent"


def coerce_screening_diagrams(value) -> ScreeningDiagrams:
    """Accept a :class:`ScreeningDiagrams`, its ``.value``, or a string; see docs/dev/gw_config_contracts.md."""
    if isinstance(value, ScreeningDiagrams):
        return value
    raw = getattr(value, "value", value)
    try:
        return ScreeningDiagrams(str(raw).strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"screening_diagrams={raw!r} is not a known screening diagram "
            f"set; expected one of: "
            f"{', '.join(d.value for d in ScreeningDiagrams)}."
        ) from exc


#: WHICH COMBINATIONS OF ``screening_diagrams = w_bse`` v1 REFUSES, and why.
#:
#: Each entry is ``rule_id -> (predicate, got, want, fix, doc)``; the
#: refusal text is assembled from the five so every message has the same
#: five parts and no rule can be added without answering all of them.
#: Predicates take the resolved :class:`LorraxConfig`.
#:
#: SUPPORTED, deliberately absent from this table: ``cohsex``, ``gn_ppm``,
#: ``tangential`` (shared-pole model) and ``qp_solver = one_shot_dft``.
_W_BSE_REFUSALS: tuple[tuple[str, object, object, str, str, str], ...] = (
    (
        "w_bse_needs_a_screened_mode",
        lambda cfg: cfg.compute_mode is ComputeMode.X_ONLY,
        lambda cfg: f"compute_mode = {cfg.compute_mode.value}",
        "a mode that consumes W: cohsex, gn_ppm, or tangential",
        "drop screening_diagrams (or set it to w_rpa) for a bare-exchange "
        "run, or pick a screened compute_mode",
        "x_only builds no W at all, so a ladder-corrected W would be "
        "computed and discarded.  A key that parses and changes nothing is "
        "the ctsp defect (docs/architecture/decisions.md, 2026-08-06 "
        "ruling), and it is refused here rather than repeated",
    ),
    (
        "w_bse_hl_ppm_broadening_unimplemented",
        lambda cfg: cfg.compute_mode is ComputeMode.HL_PPM,
        lambda cfg: f"compute_mode = {cfg.compute_mode.value}",
        "cohsex (ladder W(0)), gn_ppm (ladder W(0) + W(i*omega_p)), or tangential",
        "use gn_ppm, whose probe sits on the imaginary axis where the "
        "resolvent needs no broadening policy, or keep w_rpa for hl_ppm",
        "the HL probe is a REAL-axis frequency, and (z - H)^-1 on the real "
        "axis needs a broadening (eta / xi) policy that the ladder does "
        "not define, and improvising one would give the ladder its own "
        "broadening convention, so v1 refuses instead.  Same shape as the "
        "wired-but-refused "
        "schur_avg placement (src/gw/head_channel.py:153)",
    ),
    (
        "w_bse_tangential_head_override_unimplemented",
        lambda cfg: cfg.compute_mode is ComputeMode.TANGENTIAL and any(
            getattr(cfg.head, key, None) is not None
            for key in ("vhead", "whead_0freq", "whead_imfreq")),
        lambda cfg: ", ".join(f"{key} = {getattr(cfg.head, key)}"
            for key in ("vhead", "whead_0freq", "whead_imfreq")
            if getattr(cfg.head, key, None) is not None),
        "the frequency-dependent head of the same physical ladder as the body",
        "drop vhead, whead_0freq and whead_imfreq for tangential W_BSE",
        "constant scalar overrides have no defined composition with the "
        "micro-reducible full-frequency ladder head and its shared-pole fit",
    ),
    (
        "w_bse_self_consistency_unimplemented",
        lambda cfg: cfg.qp_solver is QPSolver.SELF_CONSISTENT,
        lambda cfg: f"qp_solver = {cfg.qp_solver.value}",
        "qp_solver = one_shot_dft (the default)",
        "run w_bse single-shot; for a QSGW loop keep screening_diagrams = "
        "w_rpa until the per-iteration cycle lands",
        "the ladder reads its kernel W_R back out of the restart file the "
        "same run just wrote, so every SC iteration needs its own "
        "persist/reload cycle with its own provenance.  That cycle is not "
        "built; running without it would feed iteration N's ladder the "
        "iteration-1 W(0) and report the result as QSGW-hat.  Named "
        "deferral, DESIGN_2026-08-15.md section 1",
    ),
    (
        "w_bse_head_placement_unimplemented",
        lambda cfg: str(cfg.head.mc_average_placement) != "off",
        lambda cfg: f"mc_average_placement = {cfg.head.mc_average_placement}",
        "mc_average_placement = off (the default)",
        "leave mc_average_placement at off under w_bse, or keep "
        "screening_diagrams = w_rpa to use the BGW head placement",
        "head_correction=full obtains q=0 from the micro-reducible ladder "
        "resolvent itself. mc_average_placement moves a finite-q W head "
        "scalar AFTER the Dyson solve, which is a second post-solve policy "
        "for the same singular channel; composing the two has not been "
        "derived or certified, so it remains a named refusal",
    ),
    (
        # No w_rpa_resolvent twin: that check mode stays open on a bispinor
        # WFN because its W is the Dyson w_rpa one by construction, which is
        # how the four-spinor resolvent gets certified.
        "w_bse_bispinor_uncertified",
        lambda cfg: bool(getattr(cfg, "bispinor", False)),
        lambda cfg: "bispinor = true",
        "bispinor = false: a two-component or scalar reference",
        "run the ladder on the two-component reference, or keep "
        "screening_diagrams = w_rpa for the bispinor run",
        "the ladder's pair space, its time-reversal pair gauge, its head and "
        "its stored W(0) are tested and gated on scalar and two-component "
        "references only.  Under bispinor_gw = bare_transverse the packed "
        "four-current routes step aside and the charge ladder would run on "
        "four-spinor pair densities, a combination that no unit test, "
        "hsuite stage or reference run covers; it is refused by name until "
        "it is certified rather than reported under the ladder's label",
    ),
)


#: WHICH COMBINATIONS OF ``screening_diagrams = w_rpa_resolvent`` v1
#: REFUSES, and why.  AUDITED against ``_W_BSE_REFUSALS`` above rather than
#: copied: ``w_rpa_resolvent`` reaches the identical ladder facade
#: (``gw.screening_bse.compute_screening_ladder``) with
#: ``include_w=False`` -- ``H_RPA`` in place of ``H_BSE``, same ring
#: matvec builder, same restart handoff, same head resolvent -- so every
#: row below states, per rule, whether the ``w_bse`` row's MECHANISM
#: survives the missing rung or only its INFRASTRUCTURE risk does.
#:
#: SUPPORTED, deliberately absent from this table: ``cohsex``, ``gn_ppm``
#: and ``qp_solver = one_shot_dft``.  Unlike ``w_bse``,
#: ``mpa`` is NOT supported here (see its own row) -- ``w_bse``'s
#: ``wc_source`` seam (``make_ladder_wc_source``) was extended and gated
#: for the ladder; doing the same for the RPA-resolvent arm is a real port,
#: not merely flipping ``include_w``, because ``make_ladder_wc_source``
#: hard-codes ``include_w=True`` in its one call site and that call site's
#: own persist-timing (first call, cached across MPA's sample plan) has
#: not been audited for the RPA-resolvent arm.
_W_RPA_RESOLVENT_REFUSALS: tuple[
    tuple[str, object, object, str, str, str], ...] = (
    (
        "w_rpa_resolvent_needs_a_screened_mode",
        lambda cfg: cfg.compute_mode is ComputeMode.X_ONLY,
        lambda cfg: f"compute_mode = {cfg.compute_mode.value}",
        "a mode that consumes W: cohsex or gn_ppm",
        "drop screening_diagrams (or set it to w_rpa) for a bare-exchange "
        "run, or pick a screened compute_mode",
        "MECHANISM UNCHANGED from w_bse_needs_a_screened_mode: x_only "
        "builds no W at all regardless of which operator the resolvent "
        "would have solved, so a computed-and-discarded W is the same "
        "waste either way",
    ),
    (
        "w_rpa_resolvent_mpa_unimplemented",
        lambda cfg: cfg.compute_mode.is_pole_route,
        lambda cfg: f"compute_mode = {cfg.compute_mode.value}",
        "cohsex or gn_ppm, or screening_diagrams = w_bse / w_rpa under mpa",
        "use cohsex or gn_ppm with w_rpa_resolvent, or keep compute_mode = "
        "mpa with screening_diagrams = w_bse (the ladder, supported) or "
        "w_rpa (the incumbent Dyson route)",
        "NOT an audited w_bse row -- mpa is w_bse's own supported case. "
        "gw.screening_bse.make_ladder_wc_source hard-codes include_w=True "
        "at its one call site, and its persist-on-first-call timing "
        "against MPA's own sample plan has not been extended or gated for "
        "the RPA-resolvent arm this session. Refused by name rather than "
        "silently falling back to mpa's plain RPA Dyson solve under this "
        "diagram set's label",
    ),
    (
        "w_rpa_resolvent_hl_ppm_broadening_unimplemented",
        lambda cfg: cfg.compute_mode is ComputeMode.HL_PPM,
        lambda cfg: f"compute_mode = {cfg.compute_mode.value}",
        "cohsex (static resolvent) or gn_ppm (static + imaginary-axis "
        "resolvent)",
        "use gn_ppm, whose probe sits on the imaginary axis where the "
        "resolvent needs no broadening policy, or keep w_rpa for hl_ppm",
        "MECHANISM UNCHANGED from w_bse_hl_ppm_broadening_unimplemented: "
        "(z - H_RPA)^-1 on the real axis needs the same undecided "
        "broadening (eta / xi) policy the ladder's (z - H_BSE)^-1 does "
        "-- the gap is in the SHIFTED SOLVE, not in the rung",
    ),
    (
        "w_rpa_resolvent_self_consistency_unimplemented",
        lambda cfg: cfg.qp_solver is QPSolver.SELF_CONSISTENT,
        lambda cfg: f"qp_solver = {cfg.qp_solver.value}",
        "qp_solver = one_shot_dft (the default)",
        "run w_rpa_resolvent single-shot; for a QSGW loop keep "
        "screening_diagrams = w_rpa until the per-iteration cycle lands",
        "INFRASTRUCTURE RISK INHERITED, MECHANISM DOES NOT LITERALLY "
        "APPLY: H_RPA carries no rung, so ensure_W_R(include_W=False) "
        "never reads a previous iteration's W(0) back -- the SPECIFIC "
        "stale-rung failure w_bse's row names cannot occur here. But "
        "compute_screening_ladder's persist-then-read restart handoff "
        "(prepare_ladder_restart -> _ladder_wedge) is the SAME facade "
        "call for both diagram values, its SC-loop provenance was never "
        "built or audited for either arm (DESIGN_2026-08-15.md section "
        "1), and this session gated only qp_solver=one_shot_dft. Refusing "
        "conservatively rather than shipping an unaudited combination "
        "under a new name",
    ),
    # NO PARSE-TIME "w_rpa_resolvent_insulators_only" ROW: no deck key
    # declares a metal (gw_config.infer_material_class reads the WFN
    # occupations), so the gate is ``gw.screening_bse.
    # refuse_fractional_occupations``, which reads the mean field's own
    # occupations at the stage, before any compute, under
    # ``w_rpa_resolvent_insulators_only``.  The pair-basis /
    # integer-occupation argument transfers unchanged from ``w_bse``; the
    # physical R/A ladder carries both vertices explicitly, without a TRS
    # gauge construction. The default RPA body keeps its folded representation.
    (
        "w_rpa_resolvent_head_placement_unimplemented",
        lambda cfg: str(cfg.head.mc_average_placement) != "off",
        lambda cfg: f"mc_average_placement = {cfg.head.mc_average_placement}",
        "mc_average_placement = off (the default)",
        "leave mc_average_placement at off under w_rpa_resolvent, or keep "
        "screening_diagrams = w_rpa to use the BGW head placement",
        "MECHANISM UNCHANGED from w_bse_head_placement_unimplemented: "
        "head_correction=full obtains q=0 from the SAME micro-reducible "
        "resolvent mechanism regardless of include_w (bse.head_resolvent."
        "build_head_operator(..., include_w=include_w) is the one "
        "operator builder for both arms); composing a post-solve "
        "mc_average_placement with it has not been derived or certified "
        "for either arm",
    ),
)


#: One dispatch table for both resolvent screening diagrams, so a THIRD
#: resolvent-family value added later gets its own row here rather than a
#: new branch in the function below (the same reasoning
#: ``MODE_SIGMA_CHANNELS`` uses for ``ComputeMode``).
_RESOLVENT_REFUSAL_TABLES: dict[
    "ScreeningDiagrams", tuple[tuple[str, object, object, str, str, str], ...]
] = {
    ScreeningDiagrams.W_BSE: _W_BSE_REFUSALS,
    ScreeningDiagrams.W_RPA_RESOLVENT: _W_RPA_RESOLVENT_REFUSALS,
}


def refuse_unsupported_screening_diagrams(config) -> None:
    """Refuse the resolvent-diagram combinations v1 does not serve, at PARSE time; see docs/dev/gw_config_contracts.md."""
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    table = _RESOLVENT_REFUSAL_TABLES.get(diagrams)
    if table is None:
        return
    for rule_id, predicate, got, want, fix, doc in table:
        if not predicate(config):
            continue
        raise ValueError(
            f"GATE {rule_id}: screening_diagrams = {diagrams.value} is "
            f"refused with {got(config)}.\n"
            f"  got:  screening_diagrams = {diagrams.value}, {got(config)}\n"
            f"  want: {want}\n"
            f"  fix:  {fix}\n"
            f"  why:  {doc}.\n"
            f"  doc:  docs/input_reference.md '## Screening', "
            f"screening_diagrams.")


#: screening_source values: where the W that Sigma consumes comes from.
SCREENING_SOURCES = ("compute", "bgw_epsmat")


def refuse_unsupported_screening_source(config) -> None:
    """``GATE screening_source_*``: what ``screening_source = bgw_epsmat`` serves.

    BerkeleyGW's projected epsilon is W at omega = 0 (and, from a
    Godby-Needs epsilon, at i omega_p): the static and GN-PPM screening of a
    one-shot.  It lives in the restart's ISDF tensor file, so the run is a
    restart; the W rows are RPA by BerkeleyGW's construction.
    """
    source = getattr(config.screening, "source", "compute")
    if source == "compute":
        return
    bad = []
    if config.compute_mode not in (ComputeMode.COHSEX, ComputeMode.GN_PPM):
        bad.append(("screening_source_mode", f"compute_mode = {config.compute_mode.value}",
                    "compute_mode = cohsex or gn_ppm",
                    "the file holds W at omega = 0 and i omega_p only: the static and "
                    "Godby-Needs screening"))
    if not bool(config.restart):
        bad.append(("screening_source_restart", "restart = false", "restart = true",
                    "the projected W is read from the restart's ISDF tensor file "
                    "(tmp/isdf_tensors_<mu>.h5 of the projection's output_dir)"))
    if config.qp_solver is QPSolver.SELF_CONSISTENT:
        bad.append(("screening_source_sc", "qp_solver = self_consistent",
                    "a one-shot", "BerkeleyGW's W is fixed; a self-consistent map rebuilds W"))
    if config.screening.diagrams is not ScreeningDiagrams.W_RPA:
        bad.append(("screening_source_diagrams",
                    f"screening_diagrams = {config.screening.diagrams.value}",
                    "screening_diagrams = w_rpa", "BerkeleyGW's epsilon is the RPA series"))
    if bool(getattr(config, "bispinor", False)):
        bad.append(("screening_source_bispinor", "bispinor = true", "bispinor = false",
                    "BerkeleyGW's epsilon is the charge response only"))
    if bad:
        raise ValueError("; ".join(
            f"GATE {gid}: got {got}; want {want}; why: {why}; fix: set {want} or "
            f"screening_source = compute" for gid, got, want, why in bad))


#: screening_high_band values: off, or the inner backend of chi_H.
SCREENING_HIGH_BAND_BACKENDS = ("off", "chebyshev", "sternheimer", "compressed")
#: sigma_high_band values: off, or the basis of the Sigma_c tail.
#: Degree limit of gw.high_band_response.plan_chi_chebyshev as called by
#: apply_chi_high (its default); high_band_max_degree may not exceed it.
HIGH_BAND_PLANNER_DEGREE_LIMIT = 5000
SIGMA_HIGH_BAND_BASES = ("off", "zeta", "planewave")


def refuse_unsupported_high_band(config) -> None:
    """``GATE high_band_*``: what the empty-band-free GN-PPM completion serves.

    ``screening_high_band != off`` replaces the bare Coulomb operand of the
    GN-PPM (and COHSEX static) Dyson solve by B_H = Z^dag (1 - v chi_H)^-1 v Z, chi_H the
    response of every band above the chi window (``gw.screening_sternheimer``).
    The proof of concept covers one-shot RPA GN-PPM and COHSEX on a gapped,
    time-reversal-symmetric DFT start; every other combination is named here
    rather than run on the finite-band W.  The time-reversal verdict is
    measured from the WFN and is refused at screening entry
    (``GATE high_band_trs``); this parse-time gate sees only the deck.
    """
    scr = getattr(config, "screening", None)
    screening_hb = getattr(scr, "high_band", "off")
    sigma_hb = getattr(getattr(config, "sigma", None), "high_band", "off")
    bad = []
    if sigma_hb != "off" and screening_hb == "off":
        bad.append(("high_band_sigma_needs_screening",
                    f"sigma_high_band = {sigma_hb} with screening_high_band = off",
                    "screening_high_band = chebyshev or sternheimer",
                    "the Sigma_c tail is evaluated on the completed W; on the "
                    "finite-band W it pairs a complete band sum with an "
                    "incomplete screening"))
    if (sigma_hb != "off"
            and bool(getattr(config.sigma, "band_extrapolation", False))):
        bad.append(("high_band_sigma_band_extrapolation",
                    "use_band_extrapolation = true (the default on PPM decks)",
                    "use_band_extrapolation = false",
                    "the spectral-shell tail models the same excluded-band "
                    "Sigma_c the explicit tail computes: both would count it"))
    if (sigma_hb != "off"
            and config.compute_mode not in (ComputeMode.GN_PPM, ComputeMode.COHSEX)):
        bad.append(("high_band_sigma_mode", f"compute_mode = {config.compute_mode.value}",
                    "compute_mode = gn_ppm or cohsex (the COH complement)",
                    "the tail completes the GN-PPM band sum and the COHSEX "
                    "Coulomb hole (a band sum over number_bands_sigma, "
                    "cohsex_sigma.warmed_coh, completed by "
                    "sigma_high_band.add_coh_high_band) only"))
    if screening_hb != "off":
        if config.compute_mode not in (ComputeMode.GN_PPM, ComputeMode.COHSEX):
            bad.append(("high_band_mode", f"compute_mode = {config.compute_mode.value}",
                        "compute_mode = gn_ppm or cohsex",
                        "the completion returns W at 0 (COHSEX) and at 0 and "
                        "i omega_p (the two Godby-Needs samples) only"))
        if scr.diagrams is not ScreeningDiagrams.W_RPA:
            bad.append(("high_band_diagrams",
                        f"screening_diagrams = {scr.diagrams.value}",
                        "screening_diagrams = w_rpa",
                        "chi_H is the independent-particle (RPA) response"))
        if getattr(scr, "source", "compute") != "compute":
            bad.append(("high_band_source", f"screening_source = {scr.source}",
                        "screening_source = compute",
                        "an imported W has no chi to complete"))
        if config.qp_solver is QPSolver.SELF_CONSISTENT:
            bad.append(("high_band_sc", "qp_solver = self_consistent",
                        "a one-shot",
                        "chi_H applies the DFT Hamiltonian; QP-rotated "
                        "eigenpairs are not its eigenpairs"))
        if not str(getattr(scr, "high_band_qe_save", "") or ""):
            bad.append(("high_band_qe_save", "high_band_qe_save unset",
                        "high_band_qe_save = <the QE .save of the WFN's SCF>",
                        "chi_H applies the DFT Hamiltonian, whose V_scf is built "
                        "from that density (the same H the WFN diagonalises)"))
        if (getattr(config, "occ_smearing_width_ry", None) is not None
                or float(getattr(scr, "occ_broadening_ev", 0.0)) > 0.0):
            bad.append(("high_band_metal",
                        "fractional occupations (occ_smearing_width_ry or "
                        "occ_broadening set)",
                        "a gapped insulator with step occupations",
                        "the high resolvent needs every occupied level below "
                        "the excluded spectrum (no intraband or Fermi-surface "
                        "term is implemented)"))
        if bool(getattr(config, "bispinor", False)):
            bad.append(("high_band_bispinor", "bispinor = true", "bispinor = false",
                        "the completion is the charge response only"))
        if str(getattr(config.head, "mc_average_placement", "off")) != "off":
            bad.append(("high_band_mc_average_placement",
                        f"mc_average_placement = {config.head.mc_average_placement}",
                        "mc_average_placement = off",
                        "the two Coulomb arms would each need their own B_H "
                        "solve; not wired in the proof of concept"))
    if bad:
        raise ValueError("; ".join(
            f"GATE {gid}: got {got}; want {want}; why: {why}; fix: set {want} or "
            f"turn the completion off (screening_high_band = off, "
            f"sigma_high_band = off)" for gid, got, want, why in bad))


def refuse_unsupported_head_dense(config) -> None:
    """Refuse ``head_dense_file`` where the head is not the scalar DFT charge response, at PARSE time.

    The dense set holds the DFT velocity of the scalar charge head
    (``gw.qsgw_head.head_source``).  A head that is off, four-current, or
    rebuilt each SC map from QP velocities (``sc_head_update`` not ``off``),
    or supplied by a density resolvent would ignore it or mix two operators.
    A dense DFT tensor is not the dense ladder's micro-reducible tensor.
    Metals refuse at the head build
    (``GATE head_dense_metal``), where the occupation state is known.
    """
    if not getattr(config.head, "dense_file", ""):
        return
    why = None
    rule = "head_dense_operator"
    if config.head.correction is HeadCorrection.OFF:
        why = "head_correction = off builds no head"
    elif config.screening.diagrams in (ScreeningDiagrams.W_BSE,
                                       ScreeningDiagrams.W_RPA_RESOLVENT):
        rule = "head_dense_resolvent"
        why = (f"screening_diagrams = {config.screening.diagrams.value} "
               "builds its head from the same microscopic density resolvent "
               "as its body; replacing it with a dense DFT tensor has no "
               "defined matching ladder kernel and vertices")
    elif bool(config.bispinor):
        why = "bispinor = true: the four-current head has no dense source"
    elif (config.qp_solver is QPSolver.SELF_CONSISTENT
            and config.sc.head_update != "off"):
        why = (f"sc_head_update = {config.sc.head_update} rebuilds the head "
               "each map from the QP velocity of the GW mesh")
    if why is not None:
        raise ValueError(
            f"GATE {rule}: head_dense_file names a dense DFT "
            "charge head this deck cannot use.\n"
            f"  got:  head_dense_file = {config.head.dense_file!r}; {why}\n"
            "  want: a scalar head (head_correction = full) "
            "built from the DFT response: one-shot RPA, or RPA SC with "
            "sc_head_update = off\n"
            "  fix:  drop head_dense_file, or change the head settings\n"
            "  doc:  docs/input_reference.md, head_dense_file.")


def sigma_channels_for(mode) -> frozenset[SigmaChannel]:
    """The Σ channels ``mode`` builds, per :data:`MODE_SIGMA_CHANNELS`."""
    resolved = coerce_compute_mode(mode)
    try:
        return MODE_SIGMA_CHANNELS[resolved]
    except KeyError as exc:
        raise KeyError(
            f"compute_mode={resolved.value!r} has no row in "
            f"MODE_SIGMA_CHANNELS.  Every ComputeMode member needs one: "
            f"add the row beside the enum in gw_config.py saying which of "
            f"{', '.join(c.value for c in SigmaChannel)} this mode builds."
        ) from exc


def mode_builds_channels(mode, *channels: SigmaChannel) -> bool:
    """True when ``mode`` builds ALL of ``channels``."""
    built = sigma_channels_for(mode)
    return all(c in built for c in channels)


def explain_missing_channels(mode, *channels: SigmaChannel) -> str:
    """The named-omission clause for channels ``mode`` does not build; see docs/dev/gw_config_contracts.md."""
    resolved = coerce_compute_mode(mode)
    built = sigma_channels_for(resolved)
    absent = [c for c in channels if c not in built]
    if not absent:
        return f"nothing missing: compute_mode = {resolved.value} builds them"
    return (f"{'/'.join(c.label for c in absent)} "
            f"{'are' if len(absent) > 1 else 'is'} not built by "
            f"compute_mode = {resolved.value}")


# ---------------------------------------------------------------------------
#  Modes that are DECLARED but do not yet run
# ---------------------------------------------------------------------------
#
# A mode lands on this axis before its Σ stage lands, deliberately: the
# value, the parser, the channel row and every dispatch site are the part
# that has to be right BEFORE any kernel exists, because that is the part
# a half-finished mode silently falls through.  What this dict buys is the
# guarantee that "declared" never means "quietly ran as something else".
#
# The driver calls ``refuse_unimplemented_compute_mode`` at entry, before
# any heavy stage, so the operator learns in the first second of the run
# rather than after the ζ fit.  Every mode-dispatch site downstream ALSO
# refuses MPA by name rather than relying on that entry check — the entry
# check is the courtesy, the site-level refusals are the safety.
#
# REMOVING A ROW IS THE LANDING GESTURE.  When the MPA fit stage lands,
# its author deletes this entry and the suite that pins the refusal fails
# loudly until it is rewritten to pin the new behaviour.
UNIMPLEMENTED_MODES: dict[ComputeMode, str] = {}


def refuse_unimplemented_compute_mode(mode, *, context: str = "this run"):
    """Refuse a declared-but-not-yet-built compute mode, by name; see docs/dev/gw_config_contracts.md."""
    resolved = coerce_compute_mode(mode)
    reason = UNIMPLEMENTED_MODES.get(resolved)
    if reason is None:
        return resolved
    raise NotImplementedError(
        f"compute_mode = {resolved.value} is declared but not yet "
        f"implemented, so {context} refuses rather than running a "
        f"different self-energy ansatz under that name: {reason}")


class QPSolver(str, enum.Enum):
    """How QP energies are extracted from Σ — orthogonal to ``compute_mode``; see docs/dev/gw_config_contracts.md."""

    ONE_SHOT_DFT = "one_shot_dft"
    SELF_CONSISTENT = "self_consistent"


#: Retired ``qp_solver`` values: {value: why}.
_RETIRED_QP_SOLVERS: dict[str, str] = {
    "fixed_point": (
        "the diagonal on-shell root E = h0 + Re Sigma_c(E) was deleted by "
        "owner ruling 2026-09-29 (\"just use the present iteration's "
        "energies\"), with its eqp_root.dat writer.  one_shot_dft evaluates "
        "Sigma at E_DFT; self_consistent evaluates it at each map's own "
        "energies; eqp1 keeps the linearized BerkeleyGW column."),
}


@dataclass(frozen=True)
class QPSolverSemantics:
    """Stable human and artifact vocabulary for one resolved QP solver."""

    description: str
    energy_definition: str
    sigma_evaluation_provenance: str


#: One owner for the scientific meaning attached to the stable ``qp_solver``
#: wire values.  Runtime reports, progress messages and QP HDF5 artifacts all
#: consume this table; none should infer the meaning from a filename such as
#: ``eqp0.dat`` or from the historical ``one_shot_dft`` spelling.
QP_SOLVER_SEMANTICS = {
    QPSolver.ONE_SHOT_DFT: QPSolverSemantics(
        description=(
            "one-shot full-matrix effective Hamiltonian; Sigma evaluated "
            "at E_DFT with QSGW Hermitian symmetrization (distinct from "
            "fixed-DFT-state diagonal G0W0)"),
        energy_definition="full_matrix_effective_hamiltonian_sigma_at_e_dft",
        sigma_evaluation_provenance="at_e_dft",
    ),
    QPSolver.SELF_CONSISTENT: QPSolverSemantics(
        description="self-consistent QSGW effective Hamiltonian",
        energy_definition="self_consistent_qsgw_effective_hamiltonian",
        sigma_evaluation_provenance="self_consistent_qp",
    ),
}


def qp_solver_semantics(solver) -> QPSolverSemantics:
    """Return the single canonical description/provenance for ``solver``."""
    resolved = (solver if isinstance(solver, QPSolver)
                else QPSolver(getattr(solver, "value", solver)))
    return QP_SOLVER_SEMANTICS[resolved]



#: The two W Dyson plans (``gw/w_isdf.py``), resolved from ``linalg``.
_W_DYSON_PLANS = ("local", "distributed")


def normalize_w_dyson_solver(value) -> str:
    """Normalise a ``solve_w`` Dyson plan name to ``local`` or ``distributed``."""
    s = ("auto" if value is None else str(value)).strip().lower()
    if s == "auto":
        return "local"
    if s not in _W_DYSON_PLANS:
        raise ValueError(
            f"W Dyson plan {value!r} invalid; expected local "
            f"(default; auto is an alias) or distributed, as linalg resolves them.")
    return s


#: WHERE the last :func:`eigh_backend_choices` answer came from.
EIGH_CHOICES_SOURCE = "not called"


def _distrib_la_choices(attr: str):
    from ffi import _services
    _services.ensure_on_path()
    import distrib_la
    return getattr(distrib_la, attr)


def eigh_backend_choices() -> tuple:
    """The eigh backend names distrib_la accepts."""
    global EIGH_CHOICES_SOURCE
    try:
        choices = _distrib_la_choices("BACKEND_CHOICES")
    except ImportError as exc:
        EIGH_CHOICES_SOURCE = f"fallback ({type(exc).__name__}: {exc})"
        return ("auto", "off", "distributed", "cusolvermp", "scalapack")
    EIGH_CHOICES_SOURCE = "distrib_la.BACKEND_CHOICES"
    return tuple(choices["eigh"])


DISTRIB_LA_BATCHED_ROUTE_DEFAULT = "batch_reshard"
AUTOMATIC_BAND_CHUNK_SIZE = 16
LINALG_CHOICES = ("local", "distributed", "auto")
_LINALG_PROFILES = {
    # layout -> (w_dyson_solver, batched_route, eigh_backend, sc_eigh)
    "local":       ("local",       DISTRIB_LA_BATCHED_ROUTE_DEFAULT, "auto",        "auto"),
    "auto":        ("local",       "auto",                           "auto",        "auto"),
    "distributed": ("distributed", "auto",                           "distributed", "distributed"),
}


@dataclass(frozen=True)
class LinalgResolution:
    """Internal execution profile selected by the one ``linalg`` deck dial."""

    layout: str
    provenance: str
    w_dyson_solver: str
    batched_route: str
    eigh_backend: str
    sc_eigh: str
    charge_zeta_solve: str


_LINALG_RESOLUTION = "_linalg_resolution"


def resolve_linalg(params) -> LinalgResolution:
    """Interpret ``linalg = local | distributed | auto`` exactly once.

    Under ``auto``, ``distrib_la`` selects ``local-batch`` vs ``distributed-face``
    per stage via unified ``decide_route`` and only opens a distributed vendor
    context when a stage actually routes to distributed LA.
    """
    raw = params.get("linalg", "local") if hasattr(params, "get") else "local"
    layout = str("local" if raw is None else raw).strip().lower()
    profile = _LINALG_PROFILES.get(layout)
    if profile is None:
        raise ValueError(
            f"linalg={layout!r} invalid; expected local, distributed, or auto.")
    named = params.get(_DECK_NAMED_KEYS, ()) if hasattr(params, "get") else ()
    provenance = "deck" if "linalg" in named else "default"
    w_dyson, route, eigh, sc_eigh = profile
    return LinalgResolution(
        layout=layout, provenance=provenance, w_dyson_solver=w_dyson,
        batched_route=route, eigh_backend=eigh, sc_eigh=sc_eigh,
        charge_zeta_solve="rank_truncate",
    )


def linalg_resolution(params) -> LinalgResolution:
    """Return the parser-cached layout profile (resolve hand-built dicts)."""
    resolution = (params.get(_LINALG_RESOLUTION)
                  if hasattr(params, "get") else None)
    return resolution if isinstance(resolution, LinalgResolution) else resolve_linalg(params)


def distrib_la_batched_route_choices() -> tuple[str, ...]:
    """User-facing batch-route vocabulary from the ``distrib_la`` public API."""
    try:
        return tuple(_distrib_la_choices("BATCHED_ROUTE_CHOICES"))
    except ImportError:
        return ("auto", "batch_reshard")


def resolve_distrib_la_batched_route(
        params, *, override: str | None = None) -> str:
    """Return the batch schedule from the resolved layout or a CLI override."""
    raw = override if override is not None else linalg_resolution(params).batched_route
    route = str(DISTRIB_LA_BATCHED_ROUTE_DEFAULT if raw is None else raw).strip().lower()
    choices = distrib_la_batched_route_choices()
    if route not in choices:
        raise ValueError(
            f"batched route {route!r} invalid; expected {' / '.join(choices)}.")
    return route


def resolve_eigh_backend(params) -> str:
    """Return the eigensolver backend the resolved ``linalg`` layout names."""
    raw = linalg_resolution(params).eigh_backend
    backend = str("auto" if raw is None else raw).strip().lower()
    choices = eigh_backend_choices()
    if backend not in choices:
        raise ValueError(
            f"eigh backend {backend!r} invalid; expected {' / '.join(choices)}.")
    return backend


# ---------------------------------------------------------------------------
#  Defaults — single source of truth for every input key
# ---------------------------------------------------------------------------

#: The production ζ rank-truncation cutoff.  ONE copy, importable.  Until
#: 2026-08-07 this number lived six times — here in ``_DEFAULTS`` and as
#: the signature default of five producer-side functions (one in
#: ``gw/isdf_fitting.py``, four in ``isdf/core.py``) — "mirrored", i.e.
#: kept equal by a comment, after a history of moving three times in one
#: day (1e-10 → 1e-6 → 1e-8, all 2026-07-21, one move re-freezing a
#: gate).  The five signature sites now import THIS name.  The measured
#: rationale for the VALUE is at the ``"zeta_rcond"`` deck entry below;
#: the value itself is owner-scoped (R19: lowering it on a noise-floor
#: argument would have cost a 5000 eV error) and did not change here.
ZETA_RCOND_DEFAULT: float = 1e-8

_DEFAULTS = {
    # The QP request: nval and ncond, or number_bands_protected below.  No
    # default (None until the input file names them; missing_deck_keys).
    "nval": None,
    "ncond": None,
    # The QP request as one band count (owner 2026-09-29, the documented
    # form): every occupied band plus conduction bands up to this total.
    # Exclusive with nval/ncond (GATE band_request_forms); resolved against
    # the WFN by LorraxConfig.with_band_request.
    "number_bands_protected": None,
    # ── THE BAND-COUNT FAMILY ───────────────────────────────────────────
    # FOUR keys, ONE resolver (:func:`resolve_band_counts`), and this dict
    # is the only place a NUMBER lives.
    #
    #   number_bands         the umbrella.  Sizes BOTH consumers.  100.
    #   number_bands_chi     χ0/W screening band count.   None = follow it.
    #   number_bands_sigma   Σ band-sum count.            None = follow it.
    #   nband                TRANSITIONAL ALIAS of ``number_bands``.  None.
    #
    # WHY THE SPLIT (2026-08-16, owner request).  ``number_bands`` sized two
    # convergence behaviours that are not the same behaviour, measured on the
    # Si 4×4×4 SOC deck:
    #
    #   * The **Σ** band sum extrapolates.  ``sigma_band_extrapolation``
    #     fits S_∞ + A/N from three partial sums and takes the truncation
    #     error from 106.2 meV MAE raw to 18.3 meV at 248 bands — i.e. Σ can
    #     be run at FEWER bands and corrected.
    #   * The **χ** band count does not.  Holding Σ fixed and sweeping only
    #     the screening's band count 40 → 248 moves band-edge Σ_CH by
    #     50–222 meV, and the last rung 224 → 248 still moves the median
    #     state by 40.7 meV NON-MONOTONICALLY, so there is no 1/N to fit.
    #
    # With one key the two cannot be configured apart, and the study above
    # had to vary BerkeleyGW's ``epsilon`` count to isolate the W side at
    # all.  "χ at full bands, Σ at fewer plus extrapolation" is both the
    # physically right configuration and the cheap one, and this is the pair
    # of keys that expresses it.
    #
    # WHY ``number_bands`` OWNS THE 100 AND ``nband`` IS None.  A default is
    # a number, and a number must live in exactly one entry or the two spell
    # different runs the day one of them moves.  ``number_bands`` is the
    # canonical spelling going forward (owner ruling 2026-08-16: the rest of
    # the deck migrates to ``number_bands_*`` shortly), so it holds the
    # value; ``nband`` is ``None`` = "the deck did not say", which is the
    # only way to tell a deck that pinned the alias from one that never
    # mentioned it.  Both spellings run; naming BOTH with DIFFERENT values
    # is a refusal, not a precedence puzzle.
    #
    # WHAT THE ISDF ζ FIT GETS: ``max(chi, sigma)``.  The interpolation basis
    # has to span the pair densities of whichever consumer reaches higher, so
    # the ψ this run loads spans ``[b0, b4)`` with ``b4`` built from the max
    # and the SMALLER consumer takes a narrower window inside it.  The winner
    # is logged (``BandCounts.describe``); a silent ``max`` is a day of
    # mis-debugging.
    "number_bands": 100,
    "number_bands_chi": None,
    "number_bands_sigma": None,
    "nband": None,
    # ζ-FIT BAND-WINDOW TOP, decoupled from the χ0/Σ band-sum top
    # (2026-08-11).  ``None`` (the default) means "follow ``nband``", which
    # is what this axis did for its whole history and what keeps every
    # existing deck bit-identical — the ζ fit's right band range is then
    # ``(b0, b4)``, PADDED extent and all (``(b1, b4)`` before 2026-09-26).
    #
    # WHY IT EXISTS.  ``nband`` served two unrelated jobs: the top of the
    # χ0/Σ band sum (``b4``) and the top of the window ζ is fitted on.  The
    # ζ fit wants a NARROW window on an over-complete centroid set — the
    # htransform Galerkin leg the BSE's per-Q refit runs needs
    # ``n_μ·n_s ≥ nk·nb``, and on the Si 4×4×4 / 2628-centroid lineage the
    # measured capacity point is nb ≈ 52 — while the band sum wants a WIDE
    # one.  With one key for both, narrowing the fit window truncated the
    # band sum by the same eight bands and moved every quasiparticle level
    # by ~222 meV (median over the 4v8c window; 48 meV in the direct gap),
    # which is not a ζ-basis effect at all.  Set this instead and the band
    # sum keeps its bands.
    #
    # It only ever NARROWS: a ``zeta_nband`` above the ISDF fit's own top —
    # ``max(number_bands_chi, number_bands_sigma)`` since 2026-08-16 — is
    # refused, because the centroid ψ is loaded once over ``[b0, b4)`` and
    # there is nothing above b4 to fit.  (It narrows the fit INSIDE that
    # window; the χ/Σ split narrows the two band SUMS inside the same
    # window.  The three are independent and compose.)
    # Its edge takes a STRICT ``band_degeneracy`` check (an
    # explicit request is a new deck, so there is no census to grandfather):
    # a ζ-fit window that splits a multiplet fits half of an irrep, and ζ is
    # what the IBZ cascade unfolds.  See the ``nband`` entry in
    # docs/input_reference.md and gw.gw_init.fit_zeta.
    "zeta_nband": None,
    # REQUIRED, no default (``_require_sys_dim``): a bulk deck that omitted
    # the key used to get the slab truncation, silently (IC lane 2026-09-25).
    "sys_dim": None,
    # Rebuild V_H from the CURRENT orbitals each self-consistent iteration
    # instead of rotating the fixed DFT one into the QP basis.  The raw False
    # only lets the envelope tell an omitted key from a named one:
    # ``from_input_file`` promotes an OMITTED key to true for every
    # ``qp_solver = self_consistent`` deck (owner 2026-09-23).  An explicit
    # scalar false is kept as a WARNING-announced comparison mode; an explicit
    # bispinor false is refused by the four-current gate below.
    "density_self_consistent": False,
    # Run the SC loop's retained H / E / U / Sigma tables on the STAR wedge.
    # A map broadcasts H/E/U to the full BZ for the k-grid FFT, then selects
    # every retained table together at its output seam.  Off keeps the loop
    # entirely full-BZ.
    #
    # DEFAULT FLIPPED False -> True, 2026-08-15, on the owner's standing
    # directive that H^QP be built and eigh'd only on symmetry-reduced
    # k-points.  Two measurements paid for the flip, both on
    # ``gnppm_debug`` (file wedge 9, star wedge 5, so the two differ):
    #
    #   1. EQUIVALENCE, measured on the undamped plain fixed point
    #      (``x_{n+1} = F(x_n)``, then still selectable as
    #      ``sc_accelerator = linear`` with ``sc_mixing = 1``; that
    #      spelling is now refused by GATE sc_accelerator_anderson_only
    #      and the measurement stands as history): the on and off arms agree
    #      to **1e-6 meV** -- the ``%15.9f`` print floor -- on E_QP at
    #      EVERY iterate and in the final eqp0/eqp1, with identical k
    #      coordinates.  The map is exactly k-set invariant, so the two
    #      arms have the same fixed point.
    #
    #   2. THE TRAJECTORY WAS NOT, under the retired rCROP.  The same pair diverged to
    #      24.45 meV by map call 5 and 113.3 meV in the final eqp0.  That
    #      is not a defect: rCROP's least-squares mixing minimises a
    #      residual norm summed over the loop's OWN k-set, so on the star
    #      wedge each orbit is counted once and on the full BZ with its
    #      multiplicity.  Different weights, different coefficients, same
    #      fixed point.  It does mean an UNCONVERGED rCROP run's iterates
    #      move when this flag moves -- relevant given that the accepted
    #      Si QSGW run is on record as not converged.
    #
    # This had rotted invisibly (crash at the eqp writer, the two wedges
    # conflated) because no committed deck ran the SC path at all.  One now
    # does: tests/regression/gnppm_debug/gnppm_sc.in.
    "sc_on_ibz": True,
    # Update the q->0 head from the current QSGW Hamiltonian through saved
    # nearest-neighbour parallel-transport links.  Explicit opt-in preserves
    # every historical deck and makes a missing/stale artifact a refusal.
    # ``dft_velocity`` runs the same head chain on the artifact's exact DFT
    # p-matrix velocity stage only, without the links.
    # ``interband_commutator`` (insulators) adds [DeltaH, W] to that
    # velocity, W_ml = v_ml/(E_m - E_l): no links, any k grid.
    "sc_head_update": "off",       # off | parallel_transport | dft_velocity | interband_commutator; unnamed -> parallel_transport where links exist (_apply_input_envelope)
    "parallel_transport_file": "parallel_transport.h5",
    # Optional Hall (Chern-Simons) artifact for the packed static photon
    # Gamma-cell completion.  EMPTY BY DEFAULT (lane J section 2, item 9):
    # a default that names a file cannot tell "the deck asked for no Hall
    # term" from "the deck asked for one and mistyped the path", and the
    # consumer used to answer both with sigma_H = 0.  Unnamed -> sigma_H = 0,
    # announced (exact for a Chern-trivial insulator).  Named but absent ->
    # REFUSED at gw.w_isdf.compute_static_photon_response.
    "static_gauge_hall_file": "",
    # Density-grid cutoff (Ry) for the psp matrix-element tools (kin_ion /
    # dipole).  None → the consumer defaults it to the WFN's own ``ecutwfc``.
    "ecutrho": None,
    # File paths
    "wfn_file": "WFN.h5",
    "centroids_file": "centroids_frac.txt",
    # Optional second centroid file used by the bispinor pipeline:
    # μ_L=1,2,3 fits use the three-current feature metric rather than the
    # charge feature metric used by ``centroids_file``.
    # Empty string == "not set" (cfg.centroids_file_current is None then).
    "centroids_file_current": "",
    "kin_ion_file": "kin_ion.h5",
    # Three human-readable text outputs (always written):
    #   sigma_diag.dat — LORRAX-native per-(k,n) Σ-decomposition dump.
    #   eqp0.dat       — BGW-format zeroth-order QP energies.
    #   eqp1.dat       — BGW-format Z-linearized QP energies (Z=1 in
    #                    static COHSEX; in dynamic modes Z from the exact
    #                    on-shell dSigma/domega, or the +/-0.5 eV central
    #                    difference under sigma_omega_grid_debug).
    "sigma_diag_file": "sigma_diag.dat",
    "eqp0_file": "eqp0.dat",
    "eqp1_file": "eqp1.dat",
    # Rank-zero, human-readable calculation report.  This is the clean
    # application output; launcher placement and rank-binding diagnostics
    # remain in the launcher's own log.
    "report_file": "gwjax.out",
    "verbose": False,   # read by runtime.read_verbose_switches; declared so it is not refused
    "sigma_omega_h5_file": "sigma_mnk.h5",
    # Core flags.  Fresh physics is the safe default: a tensor bundle is
    # loaded only when the deck explicitly requests ``restart = true``, at
    # which point the restart path authenticates its WFN/band/centroid
    # provenance before use.  Never infer a restart from file presence: a
    # stale file beside a deck must not silently replace live physics.
    "restart": False,
    # ``write_restart_tensors``: does this run PERSIST tmp/isdf_tensors_*.h5
    # at all?  DEFAULT true — today's behaviour, unchanged, until the owner
    # rules otherwise (SPEC_qirr_restart_tensors.md §7 and
    # DESIGN_symmetry_restart_followup.md, "Owner decisions carried").
    #
    # A COMPLEMENT, NEVER AN ALTERNATIVE, TO q_irr STORAGE.  The two answer
    # different questions and the second does not retire the first:
    #   * this key is for a run that DISCARDS the artifact.  Nothing in
    #     ``gw_jax`` reads ``W0_qmunu``/``V_qmunu`` back, so a GW run with no
    #     BSE downstream spends its restart-write time (MEASURED on the Si
    #     production deck: 4.5 s of a 19.4-22.6 s warm wall, ~21%, and 2.01
    #     GB of disk) on bytes nobody opens.  Setting this false buys all of
    #     that back and buys nothing else.
    #   * q_irr storage is for a run that KEEPS the artifact and wants it 8x
    #     smaller and 8x faster to write, WITH the fold/unfold machinery
    #     exercised on every production restart load.  A run that feeds BSE
    #     needs the file; this key cannot help it, and the format work is
    #     what does.
    # Reading this as "we can skip the write instead of doing the format
    # work" would be the wrong trade: it optimises the runs that do not need
    # the tensor and leaves the runs that do exactly where they were.
    #
    # WHAT GUARDS THE DOWNSTREAM.  Nothing new.  A BSE run pointed at a
    # directory whose GW leg was told not to write refuses on the paths that
    # already existed: ``bse_io._find_restart_file`` raises FileNotFoundError
    # naming ``isdf_tensors_*.h5``, and every W0 consumer gates on the
    # ``W0_ready`` attr rather than on the dataset's presence (the April
    # all-zero-screening mechanism; see tests/test_bse_w0_ready_gate.py).
    # Suppressing the write makes the file ABSENT, which is the loudest of
    # the states those guards distinguish.
    "write_restart_tensors": True,
    # ``write_zeta_file``: under ``write_restart_tensors = true``, also write
    # ``tmp/zeta_q.h5``.  DEFAULT true (unchanged).  The file is
    # 16 N_q N_mu N_G bytes and is read back only by ``restart = true``, by
    # the BSE on a ``kgrid_fine``, by ``bse.exciton_bands`` and by the
    # ``bsemat`` / ``epsmat`` exports; a BSE on the GW grid reads
    # ``isdf_tensors_*.h5`` alone.  On a large cell the zeta file is the
    # largest thing the run writes (192-atom MoS2, 45,000 centroids, 5 q,
    # 30 Ry: 598 GB against 324 GB for the tensor file), so a run that
    # feeds only a same-grid BSE can decline it.  With false, the
    # consumers above refuse on the absent file, as they do after a
    # ``write_restart_tensors = false`` run.
    "write_zeta_file": True,
    # Standalone tangential outputs; internal construction stores remain required.
    #
    # ``write_poles`` is the PRODUCTION export and stays top-level beside
    # ``write_restart_tensors``: it is a supported artifact with a stable
    # format, and it is complete for a static-W consumer.  The model it
    # writes is evaluated as ``Wc(s) = b (s - Lambda)^-1 b^dagger`` with
    # ``s = z^2`` (gw.tangential_constructor, the ``weights = 1/(s-poles)``
    # evaluation), so ``Wc(omega=0) = -b Lambda^-1 b^dagger`` EXACTLY, from
    # the two datasets this key already exports.  Static screened
    # ``W(0) = v + Wc(0)``.
    #
    # ``write_w`` is a DEBUG dump and lives in ``debug`` for the same reason
    # ``write_qsgw_datasets`` does not (see its note below): it writes the
    # whole fixed frequency sample bank, every sample of it, plus the
    # derivative and moment companions.  Nothing downstream reads it.  It is
    # also NOT a route to W(0): the bank's line ladder starts at ``E = 0``,
    # i.e. ``z = 0 + i h`` with ``h = 4 eta``, so its first sample is
    # ``W(i h)`` and the model above is the only exact ``omega = 0``.
    # MEASURED on Na P16 (claim 2162, job 58166522.7): the bank export is
    # 19.44 GiB against the pole export's 1.22 GiB, 16x, for bytes no
    # consumer opens.  Owner ruling 2026-09-11.
    "write_poles": False,
    # Debug (tangential)
    "write_w": False,
    # ``write_qsgw_datasets``: does this run add the QSGW / QP-ladder
    # appendix to sigma_mnk.h5?  DEFAULT false, and false is exactly
    # today's file — these four datasets have had no producer since
    # 2026-04-11, when the QP/output rewrite deleted the block that wrote
    # them along with a pile of genuinely dead code beside it.  Turning it
    # on restores them (owner ruling 2026-08-08: "gated by input file but
    # exist; a lot of people will want to plot that").
    #
    # WHAT IT ADDS, and where each one comes from:
    #   sigma_xc_qsgw_kij_ev       (nk, nb, nb) complex — the static
    #       Hermitian Σ_xc the QSGW ansatz builds, written in the basis
    #       the rest of the file's cubes are in (the QP basis under
    #       self-consistency, the DFT basis one-shot).
    #   qp_omega0_ev               (nk, nb) real — the QP ladder of
    #       H₀ + Σ_x + Σ_c(ω≈0), one extra eigh of an (nk, nb, nb).
    #       Needs the Σ_c(ω) cube (sigma_omega_grid_debug = true); on
    #       shell it is omitted and named.
    #   qp_static_cohsex_ev        (nk, nb) real — the static COHSEX
    #       ladder, H₀ + Σ_SX + Σ_COH.  Written only by a run that BUILT
    #       those two channels, which today means compute_mode = cohsex;
    #       a PPM run says so in one line rather than putting a different
    #       operator under that name.  See ``gw.gw_output``.
    #
    # NOT A DEBUG FLAG, which is why it is here and not in ``debug``.  The
    # appendix is a supported output with a stable format: same k-set,
    # same k_storage stamp and the same four star-spread numbers as every
    # other cube in the file, so a plotting script reads it through the
    # same reader path (``file_io.read_star_map`` → the landed unfold) it
    # already uses for Σ_c.
    #
    # THE COST IS A WRITE AND TWO SMALL SOLVES, never a Σ kernel.  Nothing
    # behind this key recomputes screening or self-energy; if a quantity
    # was not built by the run's compute mode it is omitted and named,
    # rather than manufactured to fill a dataset slot.
    "write_qsgw_datasets": False,
    # ``restart_q_storage``: on WHICH q-set are V_qmunu / W0_qmunu stored?
    # DEFAULT auto — storage FOLLOWS THE WFN FILE.  This is the end state the
    # owner ruled for on 2026-08-08 ~13:20, quoted below, and it became
    # reachable on 2026-08-15 when the last reader learned to unfold.
    #   auto — the DEFAULT.  Store the pre-unfold IBZ wedge when the deck's
    #          centroid set is orbit-closed AND this run's q path actually
    #          reduced; the full BZ otherwise.  On a non-closed set (the Si
    #          production 960-centroid deck: 47 of 48 ops violating) this is
    #          byte-for-byte the old file.  On a CLOSED set it is ~8x smaller
    #          — MEASURED on ``si_bse_debug`` GW+BSE end to end at P=4:
    #          ``isdf_tensors_480.h5`` 541,335,584 -> 130,299,936 B (4.15x),
    #          BSE lowest-8 eigenvalues bit-identical, eqp0/eqp1/sigma_diag
    #          byte-identical.
    #   full — preserve the old bytes exactly, unconditionally.  The escape
    #          hatch for a frozen reference or a stale out-of-tree consumer,
    #          and the control arm of any A/B: it does not ask the closure
    #          question at all, so it cannot be changed by the answer.
    #   ibz  — REFUSE on a set that is not storable, naming which of the two
    #          conditions failed.  For a deck that believes it is closed and
    #          wants to be told the day it stops being.
    #
    # WHY THE DEFAULT MOVED, AND WHAT HAD TO BE TRUE FIRST.  It shipped
    # briefly defaulting to ``auto`` and the 2026-08-08 landing census
    # measured nine red cells across the GW and BSE restart paths — because
    # at that date THE READERS DID NOT UNFOLD.  That is the sentence this
    # comment used to carry as a standing warning, and it stopped being true:
    # the GW restart reader has unfolded since ``536cbac9``
    # (``file_io.tagged_arrays._unfold_wedge``, applied at ``:1098`` and
    # ``:1197``), and ``bse._MunuSlabPlan``'s refusal was lifted 2026-08-15
    # (``bse_loading.py:707-711`` unfolds through the SAME function).  The
    # cost argument behind that refusal was measured and did not survive:
    # 57.4 GiB/s unfold against 2.919 GiB/s disk, a 6-17x win at every size
    # tested, with mu^2 cancelling out of the comparison entirely.
    #
    # THE RULING THIS IMPLEMENTS, verbatim: "symmetries should not need an
    # auto mode — if symmetries are not to be used, the wavefunction file
    # should've been generated with no symmetries."  The WFN file already
    # answers the question this key asks.  ``auto`` IS "follow the file";
    # the key survives only as the escape hatch and the A/B control, and is
    # still slated for deletion by the GW+BSE restart consolidation
    # registered in tests/KNOWN_FAILURES.md.  Do not build on it.
    # See gw/restart_q_storage.py for the resolution and the seam, and
    # DESIGN_symmetry_restart_followup.md for the pre-unfold-persistence
    # decision this key selects.
    "restart_q_storage": "auto",
    # ``qp_rotations_k_storage``: on WHICH k-set is qp_wfn_rotations.h5
    # stored?  Same three words as ``restart_q_storage``, and DEFAULT auto
    # for the same reason — storage follows the WFN file.  The wedge here is
    # the FILE wedge (``wfn.kpoints``, ``sym.nk_red`` rows), which is the
    # k-set ``kirr_to_kfull`` already addressed, so a wedge-stored file needs
    # no change at all in ``postprocess.rotate_wfn_to_qp`` or ``gw.eqp_bgw``.
    #
    # ``auto`` IS NOT "reduce whenever symmetry allows".  ``U_mnk`` is a
    # stack of eigenvectors, defined up to a phase and up to a unitary
    # mixing inside a degenerate multiplet, so whether the off-wedge rows
    # are redundant depends on how THIS RUN made them: the SC loop under
    # ``sc_on_ibz`` broadcasts them from the wedge (redundant), while the
    # one-shot path runs an independent ``eigh`` at every full-BZ k (NOT
    # redundant).  ``file_io.qp_wfn.write_qp_rotations_h5`` therefore runs
    # the reader's own round trip on the arrays in hand and keeps the wedge
    # only when it reproduces them exactly; ``auto`` falls back to full-BZ
    # storage and says which array failed and by how much, and ``ibz``
    # refuses instead of falling back.
    "qp_rotations_k_storage": "auto",
    # ``compute_mode`` is the single axis describing the self-energy ansatz.
    # ``"auto"`` infers from the legacy ``do_screened`` / ``use_ppm_sigma`` /
    # ``ppm_model`` flags so existing input files keep working unchanged.
    # New input files should set ``compute_mode`` explicitly:
    #   "x_only" | "cohsex" | "gn_ppm" | "hl_ppm" | "mpa".
    #
    # ``auto`` is ``gn_ppm`` (``x_only`` under do_screened = false); on a
    # metal it refuses (metals need full-frequency GW, compute_mode =
    # tangential).
    # ``mpa`` — the multipole-W ansatz, the owner's "FF" — runs end to end;
    # ``auto`` never infers it, and no legacy flag combination reaches it.
    # See the ``ComputeMode`` docstring for why it is spelled ``mpa`` rather
    # than ``full_freq``.
    "compute_mode": "auto",
    # ``qp_solver`` is the orthogonal axis describing how QP energies are
    # extracted from Σ (see the ``QPSolver`` enum).  ``"auto"`` resolves
    # from the deprecated ``self_consistent`` key (true → self_consistent)
    # and otherwise defaults to "one_shot_dft" (the one-shot full-matrix
    # effective-Hamiltonian route).  New input
    # files should set it explicitly:
    #   "one_shot_dft" | "self_consistent" (``fixed_point`` is retired and
    #   refuses by name, see _RETIRED_QP_SOLVERS).
    "qp_solver": "auto",
    "do_screened": True,
    "bispinor": False,
    # Orthogonal four-current screening policy.  The historical
    # charge-screened + bare-transverse exchange path remains the default.
    "bispinor_gw": "bare_transverse",
    # The transverse (Breit/Gaunt) terms of a bispinor run, one key each
    # (refuse_unsupported_bispinor_transverse_terms): the transverse direct
    # field <m|alpha.A[J]|n> and the bare transverse exchange Sigma^B.  Both
    # off is the two-component run (the null test).
    "bispinor_transverse_hartree": True,
    "bispinor_transverse_exchange": True,
    # Bands [0, N) leave the occupied sum of Sigma^B only (closed same-n
    # semicore shells); the charge exchange, density and current keep them.
    "bispinor_transverse_exchange_skip_bands": 0,
    # Record only: the deck declares that its one-body (pseudopotential /
    # kin_ion) file carries a frozen semicore fold of the closed shells'
    # transverse exchange.  Nothing reads it but the stamp, so a run records
    # its semicore treatment (none / excluded bands / fold).
    "bispinor_semicore_fold": False,
    # DFT+U mean field (QE ortho-atomic): the pw.x input carrying the HUBBARD
    # card, and that run's prefix.save/occup.txt.  Read by psp.hubbard_ops'
    # one resolver, which the dipole/velocity producer and every velocity
    # consumer call; a WFN whose QE schema declares DFT+U refuses without them.
    "hubbard_input": "",
    "hubbard_occupations": "",
    "do_G0": True,
    # Deprecated (2026-07-08): ``self_consistent = true`` is honored as an
    # alias for ``qp_solver = self_consistent`` via auto-resolution.  SC is
    # wired for ALL modes (mode-agnostic sigma_dispatch), not just COHSEX.
    "self_consistent": False,
    # Self-consistency loop knobs (read only when qp_solver=self_consistent).
    # Input keys only (the LORRAX_SC_* env twins are gone).  sc_max_iter counts GW map calls; one-evaluation Anderson
    # spends one per iterate (13 on CrI3 8x8 and Fe 4x4x4, claims 2686-2687).
    "sc_max_iter": 30,
    "sc_tol_ev": 1.0e-4,
    # anderson is the ONLY supported value; `linear` and the retired
    # `rcrop` refuse by name at ``SCConfig.__post_init__`` (GATE
    # sc_accelerator_anderson_only).
    "sc_accelerator": "anderson",
    # Anderson history depth.  20, not BGW's 5: with fewer entries than the
    # map has independent stiff directions Anderson stalls (the history-20
    # measurements are claims 2686-2687); the conditioning filter drops dependent columns, so depth costs only
    # memory, 2(m+1) copies of the (nk, nb, nb) carry over the mesh.
    "sc_history_depth": 20,
    # Retired linear-mixing α: the linear path was deleted 2026-10-04; a deck
    # that carries the default still parses, any other value refuses
    # (GATE sc_mixing_retired).
    "sc_mixing": 1.0,
    "sc_dump_dir": "",           # E/U-history npy dump dir ("" = off)
    # Optional QP rotation seed.  The reader reconstructs U diag(E) U^H in the
    # selected mean-field WFN's original DFT basis; an authenticated
    # sc_checkpoint.h5 beside it continues that run instead
    # (docs/self_consistency.md section 8).
    "sc_initial_qp_rotations_file": "",
    # Owner 2026-09-23: the lowest N bands (1-based 1..N; semicore) are held
    # at their DFT Hamiltonian block in every QSGW map -- still in the Sigma_x
    # and chi0 sums, never updated.  0 updates every QP-window band.
    "sc_frozen_core_bands": 0,
    # Owner 2026-09-29 (SEMIDFT): where the coarse (semicore) class sits.
    # "dft" (default; owner: "sure we can keep DFT the default"): its block of
    # H stays the DFT block in the DFT basis and its end of every
    # protected-semicore element reads Sigma at E_DFT; mixing kept.
    # "qp": it reads Sigma at its own QP energy and moves.
    "sc_semicore": "dft",
    "use_ppm_sigma": False,
    # BGW-style averaging of diagonal Σ within degenerate sets (mirrors
    # ``Sigma/shiftenergy.f90`` band-averaging).  ``no_degen_averaging =
    # true`` disables it and emits the raw QE-basis-dependent diagonals.
    # ``degen_avg_tol_ry`` matches BGW's ``TOL_Degeneracy = 1e-6 Ry``.
    "no_degen_averaging": False,
    "degen_avg_tol_ry": 1.0e-6,
    # There is one sharded-slab transport; the deck does not choose it.
    # ``accumulate_rchunk_to_gflat`` flat-axis chunker.  Bounds the
    # V_q G-panel width: the columns gathered per step of the V_q kernel's
    # G scan.  Any positive value (a G tail it does not divide is masked).
    # 0 (default) = auto (``v_q_g_flat._plan_vq_tiles``: ≤ 4096, capped by
    # LORRAX_COLLECTIVE_CHUNK_MB and the V_q memory budget).
    "vq_g_chunk_size": 0,
    # The only deck selector for dense-LA placement: local | distributed | auto.
    "linalg": "local",
    # Charge ζ-fit opt-in Tikhonov ridge ε (rel. to tr/n); default 0.0.
    "zeta_ridge":           0.0,
    # Rank-truncation cutoff (relative to λ_max, per q); canonical constant above.
    "zeta_rcond":           ZETA_RCOND_DEFAULT,
    # γ̃-double-contract HLO variant ("take" | "einsum" | "scan"); math identical.
    "gamma_contract_mode": "take",
    # Memory / chunking
    "memory_per_device_gb": 0.0,  # 0 = auto-detect
    "mc_average_vcoul_body": True,
    # One explicit BerkeleyGW-emulation contract for the metallic q=0 cell.
    # ``exact`` is the shipped LORRAX limit.  ``bgw_q0shift`` bundles the
    # three BGW conventions that must move together: no finite-q body-slot
    # averaging, the analytic-sphere q=0 bare-head estimator, and screening
    # sampled at a finite shifted q0.  It deliberately does not select an
    # occupation/spectral broadening or an MPA quadrature.
    "bgw_metal_q0_treatment": "exact",
    # Reduced reciprocal coordinates of BGW's epsilon q0 sample.  The
    # shipping comparison grid is 8x8x8, so (0,0,1/8) is one grid step.
    "bgw_metal_q0_vector": "0 0 0.125",
    # WHERE the q != 0 mini-BZ Coulomb average is APPLIED.  Orthogonal to
    # ``mc_average_vcoul_body``, which decides WHETHER an average is computed.
    #   "off"  (default) -- today's placement: <v> is substituted into the
    #          argmin |q+G| slots of the one production V tile, which is then
    #          both the Dyson operator and the Dyson right-hand side.  Every
    #          existing deck reproduces bit-identically here.
    #   "bgw"  -- BerkeleyGW parity: the average is applied to W's HEAD
    #          CHANNEL as a scalar per q-cell AFTER the Dyson solve, i.e.
    #          W_head = eps_c^-1 <v> with eps_c built from the bare v.  This
    #          is the placement BGW's Sigma and BSE both use
    #          (mtxel_cor.f90:1659-1662, intkernel.f90:887) and it is the
    #          EXACT cell average of the screened head under the f-sum-rule
    #          scaling chi ~ q^2.  Gamma is untouched.
    #   "schur_avg" -- the derivable target <W>_C = <v eps^-1>_C.  Wired and
    #          REFUSED; it needs chi inside the cell, which is an open
    #          question (COULOMB_AVG_ARCHITECTURE.md section 2.4).
    # See gw/head_channel.py for the derivation and the seam analysis.
    "mc_average_placement": "off",
    # Optional BerkeleyGW ``write_vcoul`` dump to source the mini-BZ
    # enhancement <v>/v_c from, instead of LORRAX's own estimator, when
    # mc_average_placement = "bgw".  Same override pattern as ``vhead`` /
    # ``whead_0freq``: it pins a cross-code comparison to BGW's byte values
    # so the residual left over cannot be a difference of Monte-Carlo
    # estimators.  Empty = use LORRAX's own <v> (which already agrees with
    # BGW's to 7e-4 - 2e-3 relative on every shell).
    "mc_average_placement_vcoul": "",
    # Per-Q mini-BZ Coulomb head cell-averaging (BGW minibzaverage_3d/2d).
    # False (default) = current behavior, BIT-IDENTICAL: the q→0 head is the
    # pure-Sobol mini-BZ mean and every finite-Q exchange head is the analytic
    # POINT value v(Q+G*).  True routes the head through
    # ``gw.coulomb.base.minibz_average``: the q→0 3D head gains the analytic
    # Baldereschi-Tosatti sphere term (seed-independent), the Voronoi fold
    # widens (nmax 1→3), and the BSE arbitrary-Q ``eval_vq`` head becomes the
    # mini-BZ CELL AVERAGE ``<v_LR(Q+G*)>_mBZ`` (fixes the 4-13% near-Γ /
    # zone-boundary point-vs-cell-average error, arbitrary_q_bse.md §16.4).
    # The winding (2D e^{-i2θ}) is unaffected — only the head magnitude is
    # averaged; the phase-factored ζ̃ rank-1 structure carries the direction.
    "head_minibz_average": False,
    # Bispinor TT (transverse-transverse) q=Γ, G=0 mini-BZ head correction.
    # Singular Gamma-cell policy.  ``full`` is the shipping macroscopic W
    # head (microscopic local fields folded exactly once); the other two are
    # convergence/diagnostic arms, not alternative diagram sets.
    "head_correction": "full",
    # Dense-k direct head (insulators): a dipole.h5 on a denser k mesh of the
    # same crystal and Hamiltonian.  Empty = the GW mesh's own dipole.h5, bit
    # for bit.  Its S_d replaces the GW mesh's; the local-field fold is the GW
    # mesh's, scaled by S_d,dense S_d,mesh^-1 (gw.head_correction.scaled_head_fold).
    "head_dense_file": "",
    # Metals: Fermi-liquid damping of the head's dynamic Drude term,
    # eps_intra = -omega_p^2/(z (z + i M(z))), M(z) = gamma0 (-i z)/(Gamma - i z):
    # rate gamma0 omega^2/(omega^2 + Gamma^2) on the real axis, zero at the
    # Fermi surface.  gamma0 = 0 is the undamped Drude term
    # (gw.qsgw_head.drude_memory_damping); Gamma must be positive.
    "head_drude_gamma0_ev": 0.0,
    "head_drude_gamma_width_ev": 1.0,

    # BSE fine-grid densification.  When set to "NX NY NZ" (or "NX,NY,NZ") and
    # DIFFERENT from the coarse restart/WFN grid, the GENERAL BSE init
    # (``bse_io.load_bse_data_from_restart_sharded``) interpolates the ENTIRE
    # BSE problem — ψ, QP ε (htransform fH), V_Q exchange (vq_interp), and the
    # W direct term (per-pair WS embedding in R) — from the coarse grid onto this fine grid
    # BEFORE any solve, so EVERY BSE solver (exciton_bands / nontda /
    # resolvent) transparently runs on the fine grid.  Each fine length
    # must be at least the matching coarse length; integer nesting is not
    # required (8x8x1→12x12x1 evaluates the same coarse Fourier polynomial).
    # Empty (default) or == the coarse grid → the coarse ``data`` bundle is
    # returned byte-identically (fast path untouched).  This is the native-
    # coarse route for a nonnested target; exciton_bands ``--w-coarse-grid``
    # instead decimates a native fine W and therefore remains nested-only.
    # The same key sets the htransform utility's fine grid (get_centroids_fi).
    "kgrid_fine": "",
    # kgrid.x's k offset of the fine grid, "dx dy dz" in fractions of ONE
    # fine-grid step (k_i = (i + dk)/N per axis; 0.5 = half a step).  Empty or
    # zero = Γ-centred.  Only k - k' enters W, so W stays on the unshifted q grid.
    "kgrid_fine_shift": "",
    # Conduction bands of the coarse (GW) grid fed to the BSE's H-transform
    # (kgrid_fine, exciton bands); empty = every conduction band of the deck's
    # window (ncond).  The standalone htransform does not read it (it fits
    # ncond + --guard-bands).  The valence side
    # (number_val_bands_coarse) is accepted and ignored: the H-transform fits
    # every valence band of the window.
    "number_cond_bands_coarse": "",
    "number_val_bands_coarse": "",
    # Coarse-to-fine W interpolation.  ``srlr`` (the only model since
    # 2026-10-22) moves W's long-range part (head and, in a slab, its G_z
    # channels) into a fitted model the trigonometric interpolant never sees;
    # ``c1`` and ``legacy`` refuse (runtime.renames.DECK_VALUES).
    "w_head_densify": "srlr",
    # Which stored static W the BSE direct term reads: ``w_rpa`` (W0_qmunu,
    # the default) or ``w_bse`` (the ladder W(0) a screening_diagrams = w_bse
    # GW run stores beside its RPA rung; file_io.restart_bundle.LADDER_W0).
    "bse_screening_diagrams": "w_rpa",
    "bare_coulomb_cutoff": None,
    # ζ-sphere cutoff (Ry).  When the writer emits zeta_q_G with per-q
    # WFN.h5-style spheres, this is the cutoff used to define the per-q
    # G-list.  Defaults to ecutwfc (mirrors the bare-Coulomb default);
    # max value is ecutrho.  Must be ≥ bare_coulomb_cutoff (V_q can't
    # use ζ̃(q+G) at G's the writer didn't store).
    "zeta_cutoff": None,
    # χ_q(G, G') output-sphere cutoff (Ry) of the real-space (non-ISDF) path;
    # unset = ecutwfc.  Read by gw.mixed_basis_pair_convolution.screened_sphere_set,
    # which refuses at or above the WFN box's measured alias cap.  No driver reads it yet.
    "screened_coulomb_cutoff": None,
    # BGW vcoul override (for diagnostic BGW-vs-LORRAX comparison)
    "use_bgw_vcoul": False,
    "bgw_vcoul_file": "",
    # Aux WFN for pulling the 48-op crystal symmetry group when the main
    # WFN is nosym (its mf_header/symmetry/mtrx is truncated to identity).
    # Used only to fold LORRAX full-BZ q's onto BGW's IBZ q-list.
    "bgw_vcoul_sym_wfn": "",
    # Coulomb head
    "wcoul0_source": "s_tensor",
    "wcoul0_eta": 0.0,
    "vhead": None,
    "whead_0freq": None,
    "whead_imfreq": None,
    # Screening / minimax
    "screening_method": "minimax",
    # WHICH DIAGRAMS W sums.  Orthogonal to screening_method (how the chi0
    # frequency integral is taken) and to compute_mode (which Sigma ansatz
    # asks for W):
    #   "w_rpa" (DEFAULT) — W = (1 - V chi0)^-1 V, every deck written
    #        before 2026-08-15, bit-identical.
    #   "w_bse" — ladder-corrected W(omega) - v = v (omega - H)^-1 v with
    #        the statically screened direct rung -W(0) in H's kernel.  The
    #        RPA W(0) is still computed and persisted first; it IS the
    #        ladder kernel's W_R.  Refused against x_only / mpa (except
    #        supported) / hl_ppm / qp_solver = self_consistent /
    #        mc_average_placement != off.
    #   "w_rpa_resolvent" — the SAME resolvent identity with the rung
    #        parameterized out (H_RPA, not H_BSE): a cross-check route to
    #        w_rpa's own W, not a third physical model.  Same refusal
    #        family as w_bse, PLUS mpa (unlike w_bse, not yet supported).
    "screening_diagrams": "w_rpa",
    # WHERE THE W THAT SIGMA CONSUMES COMES FROM.
    #   "compute" (DEFAULT) — this run builds it (chi0, then Dyson).
    #   "bgw_epsmat" — read from the restart's ISDF tensor file, where
    #        `gw.epsmat_cli mode = project` wrote BerkeleyGW's epsilon
    #        projected on zeta: W0_qmunu (omega = 0) and, from a
    #        Godby-Needs epsilon, Wp_qmunu (i omega_p).  No chi0 and no
    #        Dyson solve run; the q->0 head is BerkeleyGW's eps^-1_00(q0)
    #        at each frequency.  compute_mode = cohsex or gn_ppm, one-shot,
    #        restart = true, screening_diagrams = w_rpa
    #        (GATE screening_source_*).
    "screening_source": "compute",
    # EMPTY-BAND-FREE COMPLETION OF GN-PPM (Sternheimer campaign 2026-12-11).
    # Orthogonal to screening_method (which keeps meaning the minimax chi0
    # quadrature the retained part C_L still uses).
    #   screening_high_band: "off" (DEFAULT, every existing deck bit for bit)
    #        | "chebyshev" | "sternheimer" -- complete chi with the response
    #        of every band above the chi window [b0, b4_chi), chi = chi_H +
    #        Z C_L Z^dag, solved without the empty bands; the value names the
    #        inner response backend (resolvent Chebyshev / preconditioned
    #        Sternheimer).  compute_mode = gn_ppm or cohsex, w_rpa, one-shot,
    #        insulator, measured time reversal (GATE high_band_*).
    #        "compressed": the same B_H in O(N^3) (gw.screening_compressed:
    #        product-ISDF sources, separable kernel, k-grid convolution,
    #        two-block Galerkin closure); approximate to the ISDF fit.
    #   high_band_xi_per_mu: interpolation points of the compressed backend
    #        per field (N_xi = ratio x min(N_mu, D_q), the rank bound of F).
    #   sigma_high_band: "off" (DEFAULT) | "zeta" | "planewave" -- add the
    #        Sigma_c intermediate-state tail over the same excluded bands
    #        (zeta: Coulomb-metric fit on the ISDF basis; planewave: the
    #        density-sphere reference arm).  Requires screening_high_band
    #        != off and use_band_extrapolation = false (no double count).
    #   high_band_tol: closure tolerance of the outer Galerkin solve (bound
    #        max||R||^2 / max||CQ|| on the projected correction) and the
    #        inner response action's relative residual.
    #   high_band_field_block: fields per batched chi_H pass (a memory
    #        knob: each field carries one source per (k, occupied band));
    #        0 = chosen by the backend from the compiled footprint vs free
    #        device memory (CPU: one block); an explicit block is shrunk
    #        to fit.  The outer Galerkin closure always treats every column.
    #   high_band_outer_max_iter / high_band_inner_max_iter /
    #   high_band_max_degree: explicit caps (outer Galerkin Krylov blocks,
    #        inner Krylov iterations of the sternheimer backend, Chebyshev
    #        degree of the chebyshev backend, <= 5000 = the backend
    #        planner's own limit); reaching one refuses rather than
    #        returning an unconverged W.
    "screening_high_band": "off",
    "sigma_high_band": "off",
    #   sigma_high_band_xi_ratio: N_xi / N_mu of the tail's product-ISDF points
    #        (THEORY_ADDENDUM §7, T3: cubic); 0 = the exact per-(state, mode)
    #        reference arm (quartic, small systems and validation only).
    #        Default 4 (owner, 2026-12-12; Si SOC 4x4x4 vs the pre-executor
    #        tail: ratio 3 0.055, 4 0.014, 5 0.005 meV, reports/X2_progress.md).
    "sigma_high_band_xi_ratio": 4.0,
    "high_band_tol": 1e-8,
    "high_band_field_block": 0,
    "high_band_outer_max_iter": 200,
    "high_band_inner_max_iter": 2000,
    "high_band_max_degree": 5000,
    "high_band_xi_per_mu": 4.0,
    #   high_band_galerkin_blocks: Krylov blocks of the compressed backend's
    #        Galerkin closure: 2 (DEFAULT) = span{F, KF} (back-projection and a
    #        second source pass); 1 = span{F} only (pass-1 moments, no
    #        back-projection: ~1/3 of the screening H applications; B_H error
    #        ~3e-4, oracle/SCREENING_SCALING.md section 1a).
    "high_band_galerkin_blocks": 2,
    #   high_band_cheb_route: "moments" (DEFAULT) | "vectors" -- how the
    #        one-block compressed closure forms U^dag A_s(H) U: Gram moments
    #        (ceil(p/2) H applications, two r x r x n inner products per step) or
    #        the vector recurrence (p applications, one r x r x n contraction per
    #        term at the end; streamed in column blocks, no eta kept).
    "high_band_cheb_route": "moments",
    #   high_band_spectral: "chebyshev" (DEFAULT) | "dense" | "auto" -- the
    #        spectral route of the Chebyshev / compressed / Sigma-tail kernels:
    #        chebyshev = the polynomial recurrence (the production route: H
    #        applications on N_mu x N_G-class blocks, no N_G^2 object);
    #        dense = one eigendecomposition of the dense lifted H per k'
    #        (exact; a TEST / VALIDATION ORACLE for tiny cells only, never
    #        chosen unless set); auto = dense when nspinor*ngkmax <=
    #        high_band_dense_max_dim (validation only, like dense).
    "high_band_spectral": "chebyshev",
    "high_band_dense_max_dim": 8000,
    #   high_band_h_precision: "fp64" (DEFAULT) | "fp32" -- precision of the H
    #        application inside the Chebyshev recurrence (accumulation FP64).
    #   high_band_kernel_rtol: 0 (DEFAULT: each consumer's validation
    #        tolerance, compressed 1e-9 / Sigma tail 1e-10) or the relative
    #        accuracy of the compressed separable kernel and the Sigma-tail
    #        Laplace rule + Chebyshev rows (a 5 meV budget: 1e-4).
    "high_band_h_precision": "fp64",
    "high_band_kernel_rtol": 0.0,
    #   high_band_cheb_adaptive: 0 (DEFAULT, the a-priori degree) or a window
    #        W > 0: the Chebyshev moments recurrences (compressed screening,
    #        Sigma tail) stop a-posteriori once the coefficient tail times the
    #        measured moment decay (max over the last W moments) is below the
    #        planner's own truncation level, for every accumulator and k'.
    "high_band_cheb_adaptive": 0,
    #   high_band_qe_save: the QE .save directory whose SCF density built the
    #        WFN's Hamiltonian (V_scf for the H applications); relative paths
    #        are deck-relative.  Required with screening_high_band != off.
    #   high_band_pseudo_dir: its pseudopotentials ("" = the .save itself).
    "high_band_qe_save": "",
    "high_band_pseudo_dir": "",
    # w_bse / w_rpa_resolvent only: probe columns of the mu^2 ladder tile
    # solved per block.
    # 0 (default) = a bounded automatic tile, checked against compiled
    # seed/solve/project memory and the run budget. A
    # positive value bounds the per-block solve memory; the facade rounds
    # it up to the mesh 'y'-axis multiple the reduce-scatter snapshot
    # tiles by.  This is DISPATCH GRANULARITY, not physics: chunking
    # preserves the operator and stopping tolerance. Measured
    # motivation: with the knob unreachable, the fully relativistic LiF
    # 666-centroid lift solve attempted one 77.83-GiB block allocation
    # (JID 57288835), while the same deck at probe_chunk=64 passed every
    # production-W gate (JID 57280453).
    "ladder_probe_chunk": 0,
    # BerkeleyGW-compatible first-order Methfessel-Paxton width, in eV.
    # Zero preserves the historical step-occupation path.  The first
    # consumer is the per-iteration QSGW parallel-transport head; the same
    # key is intentionally reserved for later Green-function/screening
    # consumers so there is one occupation convention for the whole code.
    "occ_broadening": 0.0,
    "minimax_target_error": 1.0e-6,
    "minimax_max_nodes": 64,
    # PPM
    # ppm_model picks the two-point pole-fit ansatz:
    #   "gn" — Godby-Needs: second probe at ω = i·ppm_omega_p (imaginary,
    #          default PPM_OMEGA_P_GN_RY = 2 Ry).
    #   "hl" — Hybertsen-Louie: second probe at ω = ppm_omega_p (real; it
    #          must exceed every chi0 transition energy: default
    #          PPM_OMEGA_P_HL_RY = 200 Ry, the f-sum limit).
    # None: the default of the model that runs (_ppm_omega_p).
    "ppm_model": "gn",
    "ppm_omega_p": None,
    "ppm_fallback_omega": 2.0,
    # Override the head pole frequency Ω_h directly (Ry).  Useful for
    # testing against BGW's analytic head — set to BGW's
    # √(ω_p²/(1−ε_head⁻¹)) value to remove the LORRAX-vs-BGW
    # ε_head averaging convention as a source of disagreement.
    # None = compute Ω_h normally (analytic for HL, 2-pt fit for GN).
    "ppm_head_omega_h_ry": None,
    # Multipole W sampling / bounded Sigma consumption.
    "mpa_n_poles": 8,
    "mpa_sampling_alpha": None,
    # The incumbent nested extension and the literal Leon/Yambo qPPS
    # continuation agree through eight poles and differ from nine onward.
    "mpa_sampling_schedule": "nested",
    # Pole identification only; residue fitting and guards remain common.
    "mpa_pole_solver": "loewner",
    "mpa_varpi_near_ry": 0.2,
    "mpa_varpi_far_ry": 2.0,
    # Height (Ry) of the metal near line's FIRST sample, z_1^1 = i*shift --
    # the published stability dodge around zero-energy intraband
    # transitions, NOT a broadening.  Unset (the default) = the published
    # 1e-5 Ha = 2e-5 Ry constant in ``gw.mpa.sampling._METAL_ORIGIN_SHIFT``,
    # which is bit-for-bit every grid built before this key existed.  A
    # METAL-ONLY key: an insulating deck's first sample is z = 0 exactly, so
    # setting it there is refused rather than ignored.  Ry like every deck
    # key, and therefore TWICE the Ha value the papers quote.
    "mpa_metal_origin_shift_ry": None,
    "mpa_pole_batch_size": 4,
    # Optional finalized MPA body/head fit consumed read-only by a one-shot
    # run.  Empty means build screening in this run.
    "mpa_fit_reuse_file": "",
    # Destructive recovery escape hatch.  A normal MPA rerun refuses before
    # replacing a fully-ready sample store or a finalized/certified pole fit.
    # This key authorizes replacement; it does NOT enable partial-store resume.
    "mpa_overwrite_completed_artifacts": False,
    # The MPA Sigma box rule owns one accuracy target.
    # 1e-4 (owner 2026-09-27): at the requested window every deck's eqp0 is
    # within 0.34 meV of an eps 1e-5 reference (QBUDGET, claim 2881).
    "sigma_quadrature_eps": 1.0e-4,
    # Sigma frequency grid
    # None (unset): the grid comes from the protected Sigma band range under
    # the SC window plan; a value is a minimum extent honoured every map.
    # On shell (the default) only the grid's extent is read, as the covered
    # range; Sigma is sampled on its steps and patches only under
    # sigma_omega_grid_debug (docs/theory/sigma-on-shell.md).
    "sigma_omega_min_ev": None,
    "sigma_omega_max_ev": None,
    "sigma_omega_step_ev": 0.25,
    # "" = the contiguous [min, max] grid.  "lo:hi, lo:hi" (eV) = a union
    # of uniform patches at sigma_omega_step_ev — the semicore dynamic-
    # range spelling (docs/input_reference.md, sigma_omega_patches_ev).
    "sigma_omega_patches_ev": "",
    "sigma_regularization_ev": 0.25,
    # Where a QSGW Sigma(E) evaluation outside the sampled grid reads
    # (owner 2026-09-24): cover (grow the grid over every protected
    # identity), clamp (the nearest grid edge), static (omega = 0).
    "sigma_out_of_grid": "cover",
    "sigma_w_accuracy": "production",
    "sigma_w_qp_window_ev": "",
    # ``sigma_frequency_integration``: how Sigma_c(omega) integrates over W's
    # frequency.  pole_model = the time-domain/pole executor of
    # sigma_w_model = mpa | tangential (every existing deck, bit-identical);
    # contour_deformation = imaginary-axis quadrature + real-axis residues on
    # the ISDF W(z) from the bank-quadrature chi0, streamed (gw.cd).  The cd_*
    # sub-keys are its own.
    "sigma_frequency_integration": "pole_model",
    "cd_imaginary_nodes": 96,
    "cd_knot_step_ev": 0.0625,
    "cd_residue_reach_ev": "auto",
    "cd_knot_chunk": 0,
    "cd_chi0_rule_tolerance": 1e-8,
    "cd_chi0_rule_capacity": 1088,
    "cd_chi0_rules_file": "",
    # ``cd_chi0_band_windows``: off | auto (gw.cd.chi0_rules.band_windows: crossing / remote band windows
    # of the knot windows' pair space); ``cd_chi0_remote_margin_ev``: remote windows' margin above max|Re z|.
    "cd_chi0_band_windows": "off",
    "cd_chi0_remote_margin_ev": 4.0,
    "cd_band_tile": 0,
    # ``cd_own_energy_band_min``: 1-based first band of the CD own-energy rows (the DFT-energy
    # diagonal and the reach rule); the omega-grid cube keeps the whole Sigma window.  1 = whole window.
    "cd_own_energy_band_min": 1,
    # ``cd_checkpoint``: off | write (accumulators after every chunk, tmp/cd_checkpoint.h5) | resume.
    "cd_checkpoint": "off",
    # "" = the tangential resolver's own line and imaginary ladders.
    # "<line eV list> | <imaginary eV list>" replaces both with explicit
    # sites (gw.tangential_recipe.parse_support_sites); the height, held
    # fractions, widths and gates are unchanged, and the sites enter
    # recipe_version/recipe_hash so no store crosses ladders on restart.
    "sigma_w_support_sites_ev": "",
    "sigma_window_edge_factor": 1.5,
    # PPM sigma options
    # PPM invalid-pole treatment (BGW invalid_gpp_mode). 'zero' drops Omega^2<0
    # poles (BGW mode 0); '2ry' keeps the fit's fallback pole (BGW mode 2);
    # 'static_limit' (default, matching BGW's default mode 3) drops the
    # dynamical pole and adds the analytic static-COHSEX term for those
    # modes — see ppm_sigma._compute_invalid_static_sigma.
    "ppm_invalid_mode": "static_limit",
    # GN-PPM fit (gw.ppm_modes).  'elementwise' (default) fits one pole per
    # ISDF element (q, mu, nu): basis dependent.  'modes' fits the same two
    # samples in the eigenbasis of their pencil (-W_c(i w_p)) x = lambda
    # (-W_c(0)) x, one shared real pole set per q (basis independent within
    # span(zeta)), and evaluates Sigma_c with the tangential executor.  GN,
    # time-reversal-symmetric decks only (compute_mode = gn_ppm).
    "ppm_fit": "elementwise",
    # ppm_fit = modes only: weakly screened directions, sigma = eig(1 - eps^-1) in the
    # Coulomb frame below ppm_mode_sigma_phys x sigma_max (or below 100x the samples'
    # measured error), are not fitted: their two-sample poles are noise-set.  They are
    # served by ppm_mode_weak: 'static' (static limit, as ppm_invalid_mode = static_limit)
    # or 'pole' (one pole per q at the weighted mean Omega of the fitted modes).
    "ppm_mode_sigma_phys": 1.0e-5,
    "ppm_mode_weak": "static",
    # Band-convergence extrapolation of Sigma_c (gw.band_extrapolation).
    # ON by default since 2026-08-16 (owner ruling).  ON evaluates the
    # Sigma_c band sum at THREE band counts in one pass.  The default
    # bracket scheme is 70 %, 85 % and 100 % of the TOTAL **SIGMA** band
    # count (``number_bands_sigma``, NOT ``number_bands_chi``); the explicit
    # ``band_extrapolation_bracket_scheme`` below can instead select the
    # conduction-half / k-mean-energy-midpoint geometry.  Both prefer
    # degeneracy-clean interior boundaries, build three DISJOINT
    # band-bracket Green's functions per tau against one W(tau), and USE the
    # extrapolated Sigma_c as the E_nk that self-consistent iterations see.
    # Costs ~3x the Sigma tau-loop wall: G(tau) lives in the centroid basis,
    # so the FFT chain and the psi projection are paid once per bracket
    # regardless of how the bands are split.
    #
    # HARD GATE: REFUSES BY NAME when the Sigma band sum has n_cond < n_occ,
    # i.e. number_bands_sigma < 2*n_occ.  The owner's form is
    # "nband >= 2*N_electrons"; n_occ is the spin-convention-independent way
    # to write it (SOC/noncolin n_occ = N_electrons, otherwise
    # N_electrons/2).  THE COUNT IS THE SIGMA COUNT (merge ruling
    # 2026-08-16): the gate is a statement about the sum being fitted, and
    # ``number_bands_chi`` is never read by the planner -- raising it does
    # not clear the refusal, and the message says so.  See
    # gw.band_extrapolation.plan_band_brackets.
    #
    # PER-STAGE AUTO-DISABLE: the 1/N -> 0 limit is MODE-DEPENDENT and is
    # WRONG for a static Coulomb hole (measured: static COHSEX MAE 94.9 ->
    # 288.2 meV as nband 60 -> 124, ANTI-converging, against GN-PPM 171.3 ->
    # 32.8).  So on a non-PPM compute_mode this key DISABLES ITSELF with a
    # recorded note rather than refusing the run -- but only when it is at
    # its default.  A deck that names it explicitly on a non-PPM mode still
    # REFUSES, because an explicitly requested knob that silently does
    # nothing is how a green A/B comes to measure nothing.
    # THE DEFAULT IS TRUE -- see USE_BAND_EXTRAPOLATION_DEFAULT.  The entry
    # here is None ("no deck named it") because the resolver has to tell
    # "the deck said false" from "the deck said nothing": only the former
    # turns the feature off, and only the former makes a non-PPM mode refuse
    # instead of auto-disabling.  Both keys are tri-state for that reason.
    "use_band_extrapolation": None,
    # DEPRECATED ALIAS (transitional, 2026-08-16) for use_band_extrapolation.
    # Kept so committed decks and fixtures do not break.  Naming BOTH keys
    # with DIFFERENT values REFUSES BY NAME rather than picking a winner --
    # same migration shape as nband -> number_bands.  Its default is None
    # ("not named"), not False: the resolver distinguishes "the deck said
    # false" from "the deck said nothing", and only the former can turn the
    # feature off.
    "sigma_band_extrapolation": None,
    # WHICH band-convergence estimator consumes the three bracket sums.  One
    # value is accepted; the key changes no compute.
    #
    #   spectral_shell   the pooled denominator shell (since 2026-09-28):
    #                    one (beta, Omega) over the requested states, tail to
    #                    N_PW = min(ngk)*nspinor; docs/theory/band-extrapolation.md.
    #   band_index_only  DELETED 2026-09-27 (owner ruling); refuses by name,
    #                    see _RETIRED_BAND_EXTRAPOLATION_ESTIMATORS.
    #
    # See gw.band_extrapolation's module docstring for the model and the
    # measured errors (the ladder comes from the DFT eigenvalues only).
    "band_extrapolation_estimator": BAND_EXTRAPOLATION_ESTIMATOR_DEFAULT,
    # WHICH three compile-time band brackets feed the estimator.  Preserve
    # the incumbent total-band 70/85/100 geometry unless a deck explicitly
    # selects a conduction-coordinate experiment.  This is a COMPUTE
    # choice, unlike band_extrapolation_estimator: changing it recompiles and
    # re-runs Sigma.
    #
    # THE COORDINATE THE FRACTIONS ARE IN IS PART OF THIS KEY.
    # ``total_fractions`` reads 0.80 as round(0.80*N_max);
    # ``conduction_fractions`` reads it as n_occ + round(0.80*(N_max-n_occ)),
    # which is the coordinate the owner named on 2026-08-18.  The two are one
    # band apart on Si (n_occ=8) and tens of bands apart on a CrI3-scale
    # occupied manifold, so the reading cannot be left implicit -- but it is
    # also not a numerical ruling: reinterpreting 80/90 as conduction
    # fractions WORSENED the dense-Si control's N=180..396 indirect-gap
    # spread/max from 29.79/17.29 to 38.12/25.63 meV (JID 57267197).  Hence a
    # named spelling with the incumbent as the default, never an inference.
    "band_extrapolation_bracket_scheme": BRACKET_SCHEME_DEFAULT,
    # Extra Σ band counts read off the SAME sweep (band-convergence studies):
    # "" (default) is off and leaves the run bit-identical.  "627, 882, 1251"
    # sums the union of every count's own bracket cuts in one pass and writes
    # each count's raw and spectral-shell band-diagonal Σ_c and Z on shell
    # (gw.band_extrapolation.plan_band_checkpoints,
    # gw.ppm_pipeline.evaluate_band_checkpoints).
    "band_extrapolation_checkpoints": "",
    # Fermi-Dirac kBT of a metal's occupations, in Ry.  REQUIRED when the
    # WFN occupations identify a metal; refused on an insulator.  A deck key
    # because WFN.h5 does NOT carry it: mf_header stores el/occ/w but no
    # smearing width (verified 2026-08-15 on the canonical Na deck's WFN.h5).
    # The family is not a key: metals are always Fermi-Dirac (owner ruling
    # 2026-09-17), and ``occ_smearing_family`` refuses by name.
    "occ_smearing_width_ry": None,
    # Far-tail clamp on the MP1 occupation table, applied AT EVALUATION
    # (inside the fixed-N root), so mu is solved for the clamped table and
    # the fixed-N invariant is asserted against what consumers receive.
    # |f| < tol -> 0, |1-f| < tol -> 1.  Nothing near the Fermi surface is
    # touched: gw.efermi.occupation_clamp_tol caps this 35x below MP1's
    # overshoot extremum 0.0354579, which is configured quadrature.  0.0
    # disables it bit-for-bit.  Insulating decks are unaffected by
    # construction (their table is already exactly 0/1).
    "occupation_clamp_tol": 1e-8,
    # Deprecated (2026-07-08): ``sigma_at_dft_energies = true`` is honored
    # as an alias for ``qp_solver = one_shot_dft`` — which is now the
    # default — via auto-resolution.  (The key was parsed-but-unread for
    # its whole life; its intended meaning, authoritative at-DFT QP
    # evaluation, is exactly QPSolver.ONE_SHOT_DFT.)
    "sigma_at_dft_energies": False,
    # Debug
    "sigma_freq_debug_output": False,
    "sigma_freq_debug_file": "sigma_freq_debug.dat",
    "sigma_lorentz_debug_output": False,
    # Sigma_c on the omega GRID, ``(n_omega, nk, nb, nb)``, instead of on
    # shell.  Default false: a dynamic Sigma folds only the QSGW pair
    # Sigma_mn(E_m), Sigma_mn(E_n) and the eqp readers' band diagonals
    # (value, exact dSigma/domega) at the map's energies (gw.ppm_accumulators,
    # docs/theory/sigma-on-shell.md).  True is a debug path: the sigma_mnk.h5
    # omega cube, the freq-debug tables read on the grid, qp_omega0_ev, the
    # +/-0.5 eV central-difference Z, the C(omega) eqp receipt, the grid
    # sweep checkpoint and the DFT-basis Sigma_c(E_DFT) of an SC run.
    "sigma_omega_grid_debug": False,
    # Screening route override (debug / parity testing): ``auto`` lets the
    # memory planner choose resident vs host-staged
    # (gw.screening.screening_host_staging_plan_for_run); ``force`` takes the
    # host-staged 1-q route on any device, ``resident`` the resident route.
    "screening_host_staging": "auto",
    # QP wavefunction file dump.  Default True: end-of-run write of
    # ``WFN_qp.h5`` (BGW format, ψ rotated by the final U, energies
    # replaced by E_QP).  Fires for both one-shot and SC; set False to
    # skip the ~10s of MB write when only eqp.dat is wanted.
    "write_wfn_h5": True,
    # BSE interpolation setup (htransform-driven fine-k wfn recovery; see
    # ``bandstructure.bse_setup.compute_wfns_fi``).
    # The htransform basis is nodal: Loewdin-orthonormalised interpolation on
    # an orbit-closed node set (the ISDF centroids up to 1.25 x 22 x fitted
    # bands, else 22 x fitted bands by k-means; zero-weight nodes dropped)
    # nodes, cached beside galerkin_dft.h5; rank = spin x nodes).  It has no
    # rank criterion.  htransform_qr_eps keeps its name for old decks but is
    # now only the relative pseudo-inverse cutoff of the refit's node Gram
    # (isdf.galerkin, refit_rcond).
    "htransform_qr_eps": 1.0e-3,
    # Gate; if True, the htransform utility also interpolates onto kgrid_fine
    # (+ kgrid_fine_shift) and writes the bands number_val_bands_fine below and
    # number_cond_bands_fine above the occupied boundary.
    "get_centroids_fi": False,
    # Fine-grid q CHUNK: how many q-points of the fine set have their
    # f(H(q)) built and decomposed at once.  0 (DEFAULT) = N_q_co, the
    # COARSE k-point count prod(kgrid_co) — not a bare constant.  fH_R is
    # (nk_co, rank, rank) face-sharded, so one chunk of N_q_co q-points is
    # byte-for-byte the same per-rank residency as fH_R itself: a deck that
    # could build fH_R at all can afford exactly one such chunk, and the
    # fine-grid pass then completes for ANY N_q_fi.  Raise it to trade
    # memory for fewer collectives, lower it on a memory-tight rank.  It is
    # a FLOOR: rounded up to a multiple of the device count so the q axis
    # stays shardable (bse_setup pads with runtime.padding.padded_axis).
    # Ignored by the distributed-eigh path, whose chunk is 1 by
    # construction.  See bandstructure.bse_setup.compute_wfns_fi.
    "wfn_fi_q_chunk": 0,

}

#: BSE deck keys (2026-10-21, owner decision D1 = A): the BSE drivers' physics,
#: under BerkeleyGW's absorption.x and kernel.x names where the meaning matches.
#: Read and typed by the drivers (``bse.bse_deck``); an empty value is unset and
#: the driver's own default applies.  gw_jax accepts and ignores them.
BSE_DECK_KEYS = (
    # absorption.x: the BSE window and occupations
    "number_val_bands_fine", "number_cond_bands_fine", "highest_occupied_band",
    "band_degeneracy", "degeneracy_check_override", "degeneracy_tol_ry",
    # QP energies, dipoles
    "eqp_corrections", "eqp_co_corrections", "qp_rotations_file",
    "dipole_file", "dipole_position_fix", "use_momentum", "use_velocity",
    # kernel and solver
    "full_bse", "full_bse_solver", "full_bse_instability",
    "spin_singlet", "spin_triplet", "local_fields", "spinor",
    "number_eigenvalues",
    "write_eigenvectors", "helicity_table", "solver", "solver_max_iter",
    "davidson_precond", "davidson_tol_mev", "davidson_margin",
    "davidson_margin_tol_mev", "davidson_olsen", "davidson_eps_shift",
    "davidson_m_max",
    # retired BSE keys, kept recognised so bse_deck.refuse_retired_keys names them
    "trlan_m_max", "trlan_n_keep",
    "block_size", "lanczos_rtol", "lanczos_check_every", "lanczos_n_reorth",
    # spectrum (Haydock)
    "haydock", "number_iterations", "energy_resolution", "omega_min_ev",
    "omega_max_ev", "delta_frequency", "no_eps1", "polarization", "lorentzian_broadening",
    "gaussian_broadening",
    # The KPM keys (kpm_*) and the FEAST keys (feast*, gmres_*) are retired and
    # stay readable only so the BSE drivers refuse them by name
    # (``bse.bse_deck.RETIRED_KEYS``)
    "kpm_dos", "kpm_window_count", "kpm_n_moments", "kpm_n_random",
    "kpm_n_lanczos", "kpm_emin_ev", "kpm_emax_ev", "kpm_plot_file",
    "feast", "feast_n_lanczos", "feast_buffer", "feast_n_quad1", "feast_n_quad2",
    "feast_quadrature", "feast_ritz_count", "feast_tol_mev", "feast_iter",
    "feast_window1", "feast_window2", "gmres_max_iter", "gmres_tol",
    "gmres_seed", "gmres_fp32",
    # kernel.x (bse.bsemat_cli)
    "number_val_bands", "number_cond_bands", "extended_kernel", "exciton_Q_shift",
)
_DEFAULTS.update({key: "" for key in BSE_DECK_KEYS})

#: Deck keys of the retired fixed-Sigma eqp2 ladder (UPGRADE_NOTES.md,
#: "Sigma_c on shell only"; the omega-grid debug path it read was restored
#: without it, "Sigma(omega) grid debug restored"): each refuses by name at
#: parse time, any value.
_EQP2_RETIRED_KEYS = (
    "write_eqp2", "eqp2_tol_ev", "eqp2_max_iter",
    "eqp2_accelerator", "eqp2_history_depth", "eqp2_file")

#: 2026-10-20: the randomized-QRCP htransform basis was replaced by the nodal
#: basis, which has no rank search; its two controls refuse by name.
_HTRANSFORM_QRCP_RETIRED_KEYS = (
    "htransform_rank_multiplier", "htransform_qrcp_seed")


# Deck keys REMOVED from _DEFAULTS but still handled by an explicit
# legacy/deprecation branch in ``read_lorrax_input`` (raise or dedicated
# DeprecationWarning).  The unknown-key check skips these so one deck key
# never draws two messages.  Keys that are deprecated but still in
# _DEFAULTS (self_consistent, sigma_at_dft_energies) need no entry here.
_LEGACY_DECK_KEYS = frozenset({
    # 2026-10: the fixed-Sigma eqp2 ladder is retired (refused by name).
    *_EQP2_RETIRED_KEYS,
    # 2026-10-20: QRCP htransform basis controls (refused by name).
    *_HTRANSFORM_QRCP_RETIRED_KEYS,
    "use_shipped_minimax_tables",   # refused with replacement named
    "chunk_size",                   # warn-and-ignore (planner-owned)
    "output_file",                  # warn-and-ignore (sigma_diag_file)
    "eqp_output_file",              # warn-and-ignore (auto eqp0/eqp1)
    # Removed transport selectors.  Keep only these parse-time tombstones so
    # an old deck cannot silently appear to select a deleted HDF5 path.
    "slab_io",                      # refused (one transport now)
    "use_ffi_io",                   # refused (one transport now)
    "gspace_mode",                  # refused (one ψ(G) lifecycle now)
    "hartree_source",               # refused (live G-space is the only path)
    # 2026-09-01: the transverse Gamma head is carried by the packed
    # Gamma-cell completion, and heads are always on -- refused by name.
    "bispinor_tt_head_correction",
    # Removed with the PPM-specific dynamic-Sigma executor.  GN/HL stores use
    # the same three box-rule controls and pair ceiling as MPA.
    "ppm_sigma_target_error",
    "mpa_sigma_sector_target_error",   # refused (one box rule, no sectors)
    "mpa_sigma_max_nodes",             # refused (no pair ceiling)
    "sigma_regularization_floor_ev",   # refused (sigma_regularization_ev)
    "transverse_zeta_rcond",           # refused (ridge LU family only)
    "ppm_sigma_max_nodes",
    # 2026-08-14: host-tile accumulation is the only Σ(ω) accumulation
    # mode, so the key steered nothing.  The removed ``kij_stream`` VALUE
    # keeps its dedicated parse refusal; other values warn-and-ignore.
    "sigma_omega_accumulation",
    # 2026-09-04: one layout dial replaces the stage/backend spellings.
    "distributed_zeta_solve",
    "distributed_cholesky",
    "distributed_lu",
    "w_dyson_solver",
    "distrib_la_batched_route",
    "charge_zeta_solve",
    "transverse_zeta_solve",
    "eigh_backend",
    "sc_eigh",
    "use_low_mem_eigh",
    # Boolean low-memory intent now owns automatic band chunking.
    "band_chunk_size",
    # Unknown keys always refuse; this opt-in spelling no longer exists.
    "strict_keys",
})

# Keys whose string values should be lowercased and stripped
_NORMALIZE_STR = {
    "compute_mode",
    "bispinor_gw",
    "qp_solver",
    "sc_accelerator",
    "sc_head_update",
    "wcoul0_source", "head_correction", "screening_method",
    "screening_diagrams",
    "screening_source",
    "screening_high_band",
    "sigma_high_band",
    "high_band_spectral",
    "high_band_cheb_route",
    "high_band_h_precision",
    "band_extrapolation_estimator",
    "band_extrapolation_bracket_scheme",
    "linalg",
    "ppm_invalid_mode",
    "ppm_fit",
    "ppm_mode_weak",
    "ppm_model",
    # ``restart_q_storage`` normalises here and is VALIDATED at parse time.
    "restart_q_storage",
    # ``qp_rotations_k_storage`` normalises and validates the same way, for
    # the same reason: its wrong value would otherwise surface as a refusal
    # in the post-SC artifact dump, after the whole self-consistency.
    "qp_rotations_k_storage",
}

# Tri-state booleans: _DEFAULTS value is None (= unset), an explicit
# input-file value parses as bool.  The parse loop needs the set because
# ``default is None`` otherwise means "nullable float".
_NULLABLE_BOOL = frozenset({
    # Both halves of the 2026-08-16 band-extrapolation migration.  Tri-state
    # so ``resolve_band_extrapolation`` can distinguish a deck that SAID
    # false from one that said nothing -- the difference between "turn it
    # off" and "let the default stand", and the difference between refusing
    # a non-PPM mode and auto-disabling on it.
    "use_band_extrapolation",
    "sigma_band_extrapolation",
})

#: Keys whose default is ``None`` ("unset") but whose explicit value is an
#: INTEGER.  Same role ``_NULLABLE_BOOL`` plays for tri-state booleans: the
#: parse loop's ``default is None`` branch otherwise means "nullable float",
#: and a band edge that parsed as ``52.0`` — or, worse, accepted ``52.5``
#: and silently truncated it — is a band edge nobody can reason about.  A
#: non-integral value raises out of ``configparser.getint`` by name.
_NULLABLE_INT = frozenset({
    "nval",
    "ncond",
    "zeta_nband",
    "number_bands_protected",
    "sys_dim",
    "mpa_sampling_alpha",
    # The band-count family's three "the deck did not say" slots.  They are
    # nullable for the same reason ``zeta_nband`` is — ``None`` has to be
    # distinguishable from any integer a deck could write — and integer for
    # the same reason too: a band edge that parsed as ``248.0``, or worse
    # accepted ``248.5`` and truncated it, is a band edge nobody can reason
    # about.  See ``resolve_band_counts``.
    "number_bands_chi",
    "number_bands_sigma",
    "nband",
})

#: Reserved slot in the params dict holding the set of deck keys the DECK
#: named.  Leading underscore because it is not a deck key and must never
#: match one: ``read_lorrax_input`` builds params from ``_DEFAULTS.items()``
#: and every real key comes from there, so a name that cannot appear in
#: ``_DEFAULTS`` cannot collide.  Read once, into ``GWConfig.raw_input_keys``.
_DECK_NAMED_KEYS = "_deck_named_keys"

#: Reserved slot holding the resolved :class:`BandCounts`.  Same convention
#: and the same reason as ``_DECK_NAMED_KEYS``: resolution happens ONCE, in
#: ``read_lorrax_input``, and the answer travels in the params dict rather
#: than being re-derived by every consumer.  Re-deriving it would not even be
#: possible after the fact — ``read_lorrax_input`` MIRRORS the resolved load
#: top back onto ``params["nband"]`` for the tools that read the dict
#: directly, which erases the distinction a second resolution would need.
_BAND_COUNTS = "_band_counts"


# ---------------------------------------------------------------------------
#  Band counts: one resolver, one precedence, four keys
# ---------------------------------------------------------------------------

class BandCountConflict(ValueError):
    """Two band-count keys were set and they disagree; see docs/dev/gw_config_contracts.md."""


@dataclass(frozen=True)
class BandCounts:
    """The resolved χ and Σ band counts, and what the ISDF fit is sized by; see docs/dev/gw_config_contracts.md."""

    chi: int
    sigma: int
    named: frozenset = frozenset()

    @property
    def isdf(self) -> int:
        """Band-window top the ISDF ζ fit is built for: ``max(chi, sigma)``."""
        return max(self.chi, self.sigma)

    @property
    def isdf_source(self) -> str:
        """Which count won the ``max``: ``"chi"``, ``"sigma"`` or ``"tied"``."""
        if self.chi > self.sigma:
            return "chi"
        if self.sigma > self.chi:
            return "sigma"
        return "tied"

    @property
    def split(self) -> bool:
        """True when the two consumers were given DIFFERENT counts."""
        return self.chi != self.sigma

    def describe(self, zeta_fit_edge: int | None = None) -> str:
        """The one line a run logs so the ``max`` is never silent; see docs/dev/gw_config_contracts.md."""
        if zeta_fit_edge is not None and int(zeta_fit_edge) != int(self.isdf):
            fit = (f"ISDF zeta fit sized for {int(zeta_fit_edge)} bands, "
                   f"NARROWED from {self.isdf} by deck key zeta_nband")
        else:
            fit = f"ISDF zeta fit sized for {self.isdf} bands"
        if not self.split:
            return (f"band counts: chi = sigma = {self.chi}; {fit} (the two "
                    f"counts are TIED, so the band sums are the same window)")
        return (f"band counts: chi = {self.chi}, sigma = {self.sigma}; {fit}"
                f" — the max is SET BY number_bands_{self.isdf_source} (the "
                f"larger); the smaller count ({min(self.chi, self.sigma)}) "
                f"does NOT size the fit")


#: The umbrella key and its transitional alias, canonical spelling first.
_UMBRELLA_KEYS = ("number_bands", "nband")

#: Consumer key -> the attribute it resolves into.
_SPECIFIC_KEYS = {"number_bands_chi": "chi", "number_bands_sigma": "sigma"}


def resolve_band_counts(params: dict, deck_named=None) -> BandCounts:
    """Resolve the four band-count keys into one :class:`BandCounts`; see docs/dev/gw_config_contracts.md."""
    if deck_named is None:
        deck_named = params.get(_DECK_NAMED_KEYS)
    if deck_named is None:
        # No provenance supplied (a hand-made params dict).  "Present with a
        # non-None value" is the best available proxy — and it is read WITHOUT
        # the ``_DEFAULTS`` fallback, so a dict that simply omits a key is not
        # credited with naming it.
        deck_named = {k for k in (_UMBRELLA_KEYS + tuple(_SPECIFIC_KEYS))
                      if params.get(k) is not None}
    named = frozenset(str(k).lower() for k in deck_named)

    def _val(key):
        v = params.get(key, _DEFAULTS.get(key))
        return None if v is None or v == "" else int(v)

    # --- 1. umbrella, from either spelling -----------------------------
    # A key's VALUE is only consulted when the deck NAMED it.  Reading
    # ``number_bands`` unconditionally would let its default (100) outrank an
    # explicit ``nband = 248``, which is the alias silently not working —
    # exactly the failure the alias exists to prevent.
    canonical, alias = _UMBRELLA_KEYS
    u_canonical = _val(canonical) if canonical in named else None
    u_alias = _val(alias) if alias in named else None
    if (u_canonical is not None and u_alias is not None
            and u_canonical != u_alias):
        raise BandCountConflict(
            f"the deck sets BOTH `{canonical} = {u_canonical}` and the "
            f"transitional alias `{alias} = {u_alias}`, and they disagree.  "
            f"`{alias}` is an accepted spelling of `{canonical}`, not a "
            f"second axis, so there is no rule that makes one of these win "
            f"without discarding the other.  Delete one of the two lines "
            f"(keep `{canonical}` — `{alias}` is transitional).")
    umbrella = u_canonical if u_canonical is not None else u_alias
    umbrella_named = umbrella is not None
    if umbrella is None:
        umbrella = int(_DEFAULTS[canonical])

    # --- 2/3/4. the two consumers --------------------------------------
    resolved = {}
    for key, attr in _SPECIFIC_KEYS.items():
        v = _val(key)
        if key not in named or v is None:
            resolved[attr] = umbrella          # rule 2
            continue
        if umbrella_named and v != umbrella:   # rule 4
            which = canonical if canonical in named else alias
            other = "sigma" if attr == "chi" else "chi"
            raise BandCountConflict(
                f"the deck sets the umbrella `{which} = {umbrella}` AND "
                f"`{key} = {v}`, and they disagree.  `{which}` sets BOTH "
                f"band counts, so this deck says the {attr} count is "
                f"{umbrella} and also that it is {v}.  Pick one of:\n"
                f"    - drop `{which}` and set `number_bands_chi` / "
                f"`number_bands_sigma` explicitly (both of them — whichever "
                f"you leave out falls back to the umbrella default "
                f"{int(_DEFAULTS[canonical])}, which is almost certainly not "
                f"what you meant);\n"
                f"    - drop `{key}` and run both consumers at {umbrella};\n"
                f"    - keep `{which} = {v}` if {v} is what you meant for "
                f"the {other} count too.\n"
                f"Nothing is coerced here: silently preferring either value "
                f"would run a calculation this deck did not describe.")
        resolved[attr] = v                     # rule 3

    for attr, v in resolved.items():
        if v < 1:
            raise ValueError(
                f"number_bands_{attr} = {v} is not a band count; it must be "
                f">= 1.")
    return BandCounts(chi=int(resolved["chi"]), sigma=int(resolved["sigma"]),
                      named=named & (set(_UMBRELLA_KEYS) | set(_SPECIFIC_KEYS)))


#: What ``use_band_extrapolation`` means when no deck names either spelling.
#: TRUE since 2026-08-16 (owner ruling): the band-convergence extrapolation of
#: Σ_c runs by default and its extrapolated result is the E_nk that
#: self-consistent iterations see.  Lives here as a named constant rather than
#: inline in ``_DEFAULTS`` because ``_DEFAULTS`` has to carry ``None`` for the
#: tri-state resolution below, and a reader looking up "what is the default"
#: must not find ``None`` and conclude "off".
USE_BAND_EXTRAPOLATION_DEFAULT = True

#: The current key and its deprecated alias, in message order.
_BAND_EXTRAP_KEYS = ("use_band_extrapolation", "sigma_band_extrapolation")


def resolve_band_extrapolation(use_val, alias_val, *, print_fn=None) -> tuple:
    """Resolve the two spellings into ``(enabled, explicit)``; see docs/dev/gw_config_contracts.md."""
    named = {k: v for k, v in zip(_BAND_EXTRAP_KEYS, (use_val, alias_val))
             if v is not None}
    if len(named) == 2 and bool(use_val) != bool(alias_val):
        raise ValueError(
            f"Deck names BOTH band-extrapolation keys and they DISAGREE: "
            f"use_band_extrapolation = {bool(use_val)!r} against the "
            f"deprecated alias sigma_band_extrapolation = "
            f"{bool(alias_val)!r}.\n"
            f"  These are the same switch under two names, so there is no "
            f"consistent run to produce and no winner will be picked for "
            f"you.  Remove ONE of them -- keep `use_band_extrapolation`, "
            f"which is the current spelling; `sigma_band_extrapolation` is "
            f"deprecated (2026-08-16) and is honored only for decks written "
            f"before the rename.")
    if not named:
        return bool(USE_BAND_EXTRAPOLATION_DEFAULT), False
    if alias_val is not None and print_fn is not None:
        print_fn(
            f"  *** DEPRECATED KEY: `sigma_band_extrapolation` is "
            f"transitional and will be removed; it is honored here as "
            f"`use_band_extrapolation = {bool(alias_val)}`.  Rename it in "
            f"this deck.")
    # Both named and AGREEING is fine, and lands here on either value.
    return bool(next(iter(named.values()))), True


def sigma_stage_modes(config, fallback=None) -> tuple:
    """Every :class:`ComputeMode` this RUN will dispatch a Σ under, in order; see docs/dev/gw_config_contracts.md."""
    stages = getattr(getattr(config, "sc", None), "stages", None) or ()
    modes = []
    for stage in stages:
        raw = getattr(stage, "mode", stage)
        try:
            modes.append(coerce_compute_mode(raw))
        except (ValueError, TypeError):
            continue
    if not modes:
        try:
            modes = [coerce_compute_mode(config.compute_mode)]
        except (AttributeError, ValueError, TypeError):
            modes = []
    if not modes and fallback is not None:
        try:
            modes = [coerce_compute_mode(fallback)]
        except (ValueError, TypeError):
            modes = []
    # Order-preserving dedupe: the ladder is short and a reader of the refusal
    # wants "which schemes does this run use", not a repetition count.
    seen, out = set(), []
    for m in modes:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return tuple(out)


def band_extrapolation_is_consumable(modes, *, scalar_mpa: bool = True) -> bool:
    """Does ANY stage of this run reach a kernel that reads the key?; see docs/dev/gw_config_contracts.md.

    The GN/HL-PPM stages and an MPA stage whose Σ_c runs the scalar pole-sum
    executor bracket the Green band sum in that one executor.  ``scalar_mpa``
    is :func:`mpa_sigma_runs_scalar_executor` of the run's config.
    """
    return any(getattr(m, "ppm_model", None) is not None
               or (getattr(m, "is_pole_route", False) and bool(scalar_mpa)) for m in modes)


def mpa_sigma_runs_scalar_executor(config) -> bool:
    """Does this run's MPA Σ_c run the scalar pole-sum executor?; see docs/dev/gw_config_contracts.md.

    Scalar decks do, and so does the bispinor charge route
    (``bispinor_gw = bare_transverse`` with the tangential model): its store is
    the four-component charge operator and ``sigma_dispatch._compute_mpa_sigma``
    hands it to ``compute_sigma_c_mpa_omega_grid`` like a scalar store.  The
    four-current sector bank (``full_tangential``) runs that executor once
    per endpoint class (``mpa.sector_sigma``), and its CC class brackets its
    Green band sum.  A bispinor MPA fit is unmeasured and keeps the full-band
    sum.
    """
    return (not bool(getattr(config, "bispinor", False))
            or uses_bare_transverse_tangential(config)
            or uses_full_bispinor_tangential(config))


# ---------------------------------------------------------------------------
#  Input file parser
# ---------------------------------------------------------------------------

def _deck_key_line(lines, start, end, key) -> str:
    """Locate ``key`` in the ``[cohsex]`` section; return ``"line N"``; see docs/dev/gw_config_contracts.md."""
    lineno = next(
        (i + 1 for i in range(start, end)
         if re.match(rf"\s*{re.escape(key)}\s*[=:]", lines[i], re.IGNORECASE)),
        None)
    return f"line {lineno}" if lineno is not None else "line ?"


def _print_deck_report(msg: str) -> None:
    """Log one deck-hygiene report (INFO); see docs/dev/gw_config_contracts.md."""
    import common.log  # noqa: F401  (its fallback prints the record outside a session)
    log.info(msg)


def _input_key_type(key, default):
    """Produce the existing INI conversion type for one declared key."""
    if key in _NULLABLE_BOOL:
        return bool
    if key in _NULLABLE_INT:
        return int
    if isinstance(default, bool):
        return bool
    if isinstance(default, int):
        return int
    if default is None or isinstance(default, float):
        return float
    return str


def _resolve_cd_inputs(params):
    """Validate the contour-deformation deck surface once (``gw.cd``).

    Every refusal names ``GATE cd_*``, the key, ``got:``/``want:``/``why:``
    (docs/dev/QUALITY_PATTERNS.md, refusal-gate rubric).  The default
    ``pole_model`` leaves every existing deck untouched; the CD sub-keys refuse
    by name outside the CD route, and the pole-model keys refuse inside it.
    IMPLEMENTATION LIMITS of the first landing (cd_production_design.md
    section 0): ``head_correction = off``, ``linalg = local``, one eta,
    ``use_band_extrapolation = false``.  CD is one-shot only: ``qp_solver``
    must not resolve to self_consistent (GATE cd_self_consistent_unimplemented).
    """
    named = params[_DECK_NAMED_KEYS]
    value = str(params["sigma_frequency_integration"]).strip().lower()
    if value not in ("pole_model", "contour_deformation"):
        raise ValueError(
            f"GATE cd_enum: sigma_frequency_integration got: {value!r}; "
            "want: pole_model | contour_deformation; why: unknown frequency integration")
    params["sigma_frequency_integration"] = value
    cd_keys = ("cd_imaginary_nodes", "cd_knot_step_ev", "cd_residue_reach_ev", "cd_knot_chunk", "cd_band_tile",
               "cd_chi0_rule_tolerance", "cd_chi0_rule_capacity", "cd_chi0_rules_file",
               "cd_chi0_band_windows", "cd_chi0_remote_margin_ev", "cd_own_energy_band_min", "cd_checkpoint")
    if value != "contour_deformation":
        for key in cd_keys:
            if key in named:
                raise ValueError(
                    f"GATE cd_applicability: {key} got: {params[key]!r} with "
                    f"sigma_frequency_integration={value!r}; want: contour_deformation; "
                    "why: only the CD route consumes it")
        return
    mode = str(params["compute_mode"]).strip().lower()
    if mode != "mpa":
        raise ValueError(
            "GATE cd_applicability: sigma_frequency_integration got: contour_deformation "
            f"with compute_mode={mode!r}; want: compute_mode=mpa; why: CD is a frequency "
            "integration of the dynamic full-frequency Sigma")
    for key in sorted(named):
        if key in ("sigma_w_accuracy", "sigma_w_support_sites_ev", "sigma_w_qp_window_ev",
                   "write_w", "write_poles", "mpa_fit_reuse_file") or key.startswith("mpa_"):
            raise ValueError(
                f"GATE cd_applicability: {key} got: {params[key]!r} with "
                "sigma_frequency_integration=contour_deformation; want: the key absent; "
                "why: CD has no pole model, no W sample bank and no fit to reuse")
    # The GWConfig.qp_solver rule: auto is self_consistent iff the deprecated self_consistent key is true.
    solver = str(params.get("qp_solver") or "auto").strip().lower()
    if solver == "self_consistent" or (solver == "auto" and bool(params.get("self_consistent", False))):
        raise NotImplementedError(
            f"GATE cd_self_consistent_unimplemented: qp_solver got: {solver!r}"
            + (" (resolved from self_consistent = true)" if solver == "auto" else "")
            + " with contour_deformation; want: qp_solver = one_shot_dft, or auto without self_consistent; "
            "why: CD is the one-shot reference route (comparisons with BerkeleyGW) and is not validated "
            "inside the QSGW map (IMPLEMENTATION LIMIT, owner 2026-10-20)")
    diagrams = str(params.get("screening_diagrams", "w_rpa")).strip().lower()
    if diagrams != "w_rpa":
        raise ValueError(
            f"GATE cd_applicability: screening_diagrams got: {diagrams!r} with contour_deformation; "
            "want: w_rpa; why: the CD W(z) stream is the RPA Dyson solve of the exact chi0")
    head = str(params.get("head_correction", "full")).strip().lower()
    if head != "off":
        raise NotImplementedError(
            f"GATE cd_head_unimplemented: head_correction got: {head!r} with contour_deformation; "
            "want: off; why: the q->0 head at the CD nodes is not evaluated yet (IMPLEMENTATION LIMIT; "
            "both CD references were built head-off)")
    linalg = str(params.get("linalg", "local")).strip().lower()
    if linalg != "local":
        raise NotImplementedError(
            f"GATE cd_linalg_local: linalg got: {linalg!r} with contour_deformation; want: local; "
            "why: the CD Dyson pair runs the bank equations as a local batched LU over (z, q); the "
            "distributed arm is not wired (IMPLEMENTATION LIMIT)")
    eta = float(params["sigma_regularization_ev"])
    h = float(params["cd_knot_step_ev"])
    if not (np.isfinite(h) and 0.0 < h <= eta / 4.0 + 1e-15):
        raise ValueError(
            f"GATE cd_knot_step: cd_knot_step_ev got: {h!r}; want: 0 < h <= eta/4 = {eta / 4.0:g} eV "
            "(sigma_regularization_ev/4); why: the Hermite residue law is certified at h <= eta/4")
    n_imag = int(params["cd_imaginary_nodes"])
    if n_imag < 5:
        raise ValueError(f"GATE cd_imaginary_nodes: cd_imaginary_nodes got: {n_imag}; want: >= 5; "
                         "why: the two-panel tan-mapped rule needs both panels")
    params["cd_imaginary_nodes"] = n_imag
    reach = str(params["cd_residue_reach_ev"]).strip().lower()
    if reach != "auto":
        try:
            if not float(reach) > 0.0:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"GATE cd_residue_reach: cd_residue_reach_ev got: {reach!r}; want: auto or a positive "
                "energy in eV; why: the real-axis knot grid must cover every live residue") from None
    params["cd_residue_reach_ev"] = reach
    if int(params["cd_knot_chunk"]) < 0:
        raise ValueError(f"GATE cd_knot_chunk: got: {params['cd_knot_chunk']!r}; want: >= 0 (0 = planner)")
    tol = float(params["cd_chi0_rule_tolerance"])
    if not (np.isfinite(tol) and 1e-13 <= tol < 1e-2):
        raise ValueError(f"GATE cd_chi0_rule_tolerance: got: {params['cd_chi0_rule_tolerance']!r}; want: "
                         "1e-13 <= tol < 1e-2; why: the relative error of the bank response rule serving chi0")
    params["cd_chi0_rule_tolerance"] = tol
    cap = int(params["cd_chi0_rule_capacity"])
    if not 192 <= cap <= 8192:
        raise ValueError(f"GATE cd_chi0_rule_capacity: got: {params['cd_chi0_rule_capacity']!r}; want: 192 <= "
                         "capacity <= 8192 (nodes of one shared rule set; the bank's own is 192); why: the host "
                         "pencil's rank and the stream's node slots")
    params["cd_chi0_rule_capacity"] = cap
    params["cd_chi0_rules_file"] = str(params.get("cd_chi0_rules_file") or "").strip()
    bands = str(params["cd_chi0_band_windows"]).strip().lower()
    if bands not in ("off", "auto"):
        raise ValueError(f"GATE cd_chi0_band_windows: got: {params['cd_chi0_band_windows']!r}; want: off | auto; "
                         "why: auto splits the knot windows' pair space into crossing / remote band windows")
    params["cd_chi0_band_windows"] = bands
    margin = float(params["cd_chi0_remote_margin_ev"])
    if not (np.isfinite(margin) and 0.0 < margin <= 100.0):
        raise ValueError(f"GATE cd_chi0_remote_margin_ev: got: {params['cd_chi0_remote_margin_ev']!r}; want: 0 < "
                         "margin <= 100 eV; why: a remote band window starts this far above the chunk's max |Re z|")
    params["cd_chi0_remote_margin_ev"] = margin
    if int(params["cd_band_tile"]) < 0:
        raise ValueError(f"GATE cd_band_tile: got: {params['cd_band_tile']!r}; want: >= 0 (0 = planner: the bands "
                         "of the l sum contracted at a time, gw.cd.sigma.band_bytes_per_unit)")
    if int(params["cd_own_energy_band_min"]) < 1:
        raise ValueError(f"GATE cd_own_energy_band_min: got: {params['cd_own_energy_band_min']!r}; want: a 1-based "
                         "band >= 1 (the upper bound, the Sigma window top, is checked by gw.cd.sigma)")
    params["cd_own_energy_band_min"] = int(params["cd_own_energy_band_min"])
    ckpt = str(params["cd_checkpoint"]).strip().lower()
    if ckpt not in ("off", "write", "resume"):
        raise ValueError(f"GATE cd_checkpoint: got: {params['cd_checkpoint']!r}; want: off | write | resume; "
                         "why: a resume is requested by name, never inferred from a file")
    params["cd_checkpoint"] = ckpt
    patches = str(params.get("sigma_omega_patches_ev", "") or "").strip()
    if patches:
        for item in patches.split(","):
            parts = [p.strip() for p in item.split(":") if p.strip()]
            if len(parts) >= 3 and abs(float(parts[2]) - eta) > 1e-12:
                raise ValueError(
                    f"GATE cd_single_eta: sigma_omega_patches_ev names eta {parts[2]} in {item.strip()!r}; "
                    f"want: one eta = sigma_regularization_ev = {eta:g}; why: a second eta is a second "
                    "W knot set (per-window eta is not implemented in CD v1)")
    enabled, _explicit = resolve_band_extrapolation(
        params["use_band_extrapolation"], params["sigma_band_extrapolation"],
        print_fn=lambda *a, **k: None)
    if enabled:
        raise NotImplementedError(
            "GATE cd_band_extrapolation_unimplemented: use_band_extrapolation got: true (the parser "
            "default) with contour_deformation; want: use_band_extrapolation = false; why: the CD "
            "accumulator does not yet partition its l-sum into the three bracket counts "
            "(IMPLEMENTATION LIMIT)")


def optical_accuracy_for(tier, *, trs_allowed):
    """Select the optical construction from the WFN's physical time reversal."""
    if tier == "ordered_optical" and trs_allowed:
        raise ValueError("ordered_optical requires ordered scalar charge screening")
    if tier == "optical" and not trs_allowed:
        return "ordered_optical"
    return tier


def _require_ordered_optical_inputs(head, diagrams, *, one_shot):
    if (coerce_head_correction(head) is not HeadCorrection.OFF
            or coerce_screening_diagrams(diagrams) is not ScreeningDiagrams.W_RPA
            or not one_shot):
        raise ValueError("ordered_optical requires one_shot_dft, w_rpa and head_correction = off")


def resolve_optical_config(config, *, trs_allowed):
    """Bind the deck to its physical W branch before selecting q or Sigma reads."""
    accuracy = optical_accuracy_for(config.sigma.w_accuracy, trs_allowed=trs_allowed)
    if accuracy == "ordered_optical":
        _require_ordered_optical_inputs(config.head.correction, config.screening.diagrams,
                                       one_shot=config.qp_solver is QPSolver.ONE_SHOT_DFT)
    if accuracy == config.sigma.w_accuracy:
        return config
    return _dc_replace(config, sigma=_dc_replace(config.sigma, w_accuracy=accuracy))


def _resolve_tangential_inputs(params):
    """Validate the tangential deck surface once, preserving explicitness."""
    from .tangential_recipe import shared_real_pole_v1_r3b as recipe

    named = params[_DECK_NAMED_KEYS]
    for key, choices in (("sigma_w_accuracy", ("production", "compact", "compact_narrow", "optical", "ordered_optical", "relaxed")),):
        value = str(params[key]).strip().lower()
        if value not in choices:
            raise ValueError(
                f"GATE tangential_enum: {key} got: {value!r}; "
                f"want: {' | '.join(choices)}; why: unknown W recipe")
        params[key] = value
    mode = str(params["compute_mode"]).strip().lower()
    model = sigma_w_model_of(mode)
    for key in ("write_w", "write_poles"):
        if params[key] and model != "tangential":
            raise ValueError(
                f"{key}=true requires compute_mode=tangential "
                "(fixed frequency-bank outputs)")
    if (params["write_w"] or params["write_poles"]) and not str(params["wfn_file"]).strip():
        raise ValueError("write_w/write_poles require a nonempty wfn_file source path")
    # DEBUG STATUS, ANNOUNCED AT PARSE TIME.  ``write_w`` is off by default
    # and is a debug dump (``config.debug.write_w``); it is the ONE deck key
    # here whose cost is measured in tens of GiB, and the run that turned it
    # on should learn that from the deck report next to the retired-key
    # report, not from a directory listing hours later.  Same reporter, same
    # ``WARNING -- DEBUG`` token the head-correction banner uses.
    if params["write_w"]:
        _print_deck_report(
            "\n  ==========================================================\n"
            "  WARNING -- DEBUG: write_w = true dumps the WHOLE tangential\n"
            "  Wc frequency sample bank (every fixed sample, plus dWc_ds,\n"
            "  M1 and M3) to <map>_w.h5.  This is a debugging output with\n"
            "  no consumer in this tree; it is NOT needed for BSE.\n"
            "  BSE's static W comes from write_poles: Wc(0) = -b Lambda^-1\n"
            "  b^dagger is exact from the exported (b, Lambda), and\n"
            "  W(0) = v + Wc(0).  The bank has no omega = 0 sample at all\n"
            "  (its line ladder starts at z = 0 + 4 i eta).\n"
            "  MEASURED cost, Na P16 (claim 2162): 19.44 GiB against the\n"
            "  pole export's 1.22 GiB.  Leave it false for production.\n"
            "  ==========================================================")
    if "sigma_w_accuracy" in named and model != "tangential":
        raise ValueError(
            "GATE tangential_applicability: sigma_w_accuracy got: "
            f"{params['sigma_w_accuracy']!r} with compute_mode={mode!r}; "
            "want: compute_mode=tangential; why: tier has no other consumer")
    if "sigma_w_qp_window_ev" in named and params["sigma_w_accuracy"] not in ("optical", "ordered_optical"):
        raise ValueError("sigma_w_qp_window_ev requires sigma_w_accuracy = optical")
    if params["sigma_w_accuracy"] in ("optical", "ordered_optical"):
        parse_w_qp_window_ev(params["sigma_w_qp_window_ev"])
    if params["sigma_w_accuracy"] == "ordered_optical":
        solver = str(params.get("qp_solver") or "auto").strip().lower()
        _require_ordered_optical_inputs(params["head_correction"], params["screening_diagrams"],
            one_shot=solver in ("auto", "one_shot_dft") and not params.get("self_consistent", False))
    if "sigma_w_support_sites_ev" in named and model != "tangential":
        raise ValueError(
            "GATE tangential_applicability: sigma_w_support_sites_ev got: "
            f"{params['sigma_w_support_sites_ev']!r} with compute_mode={mode!r}; "
            "want: compute_mode=tangential; why: only the tangential "
            "resolver has support ladders to replace")
    eta = float(params["sigma_regularization_ev"])
    if not (np.isfinite(eta) and eta > 0.0):
        raise ValueError(
            f"GATE sigma_regularization: sigma_regularization_ev got: {eta!r}; "
            "want: finite > 0 eV; why: the causal evaluation needs positive broadening")
    if model != "tangential":
        return
    head_enabled = coerce_head_correction(params['head_correction']) is not HeadCorrection.OFF
    unused_keys = {"mpa_pole_batch_size", "mpa_fit_reuse_file",
                   "mpa_overwrite_completed_artifacts"}
    if not head_enabled:
        unused_keys.update({"mpa_n_poles", "mpa_sampling_alpha", "mpa_sampling_schedule",
            "mpa_pole_solver", "mpa_varpi_near_ry", "mpa_varpi_far_ry",
            "mpa_metal_origin_shift_ry"})
    unused = sorted(named.intersection(unused_keys))
    if unused:
        raise ValueError(
            f"GATE tangential_unused_inputs: got: {', '.join(unused)}; "
            "want: remove elementwise MPA fit keys; why: tangential uses its versioned recipe")
    # Refuse a malformed ladder at parse time, not five minutes into the
    # stream, and announce the override the way write_w is announced: the
    # deck no longer gets the resolver's certified support rule.
    from .tangential_recipe import parse_support_sites
    override = parse_support_sites(params["sigma_w_support_sites_ev"])
    if override is not None:
        params["sigma_w_support_sites_ev"] = override["text"]
        _print_deck_report(
            "\n  ==========================================================\n"
            "  WARNING -- DEBUG: sigma_w_support_sites_ev replaces BOTH\n"
            "  tangential support ladders with explicit sites:\n"
            f"    line      {override['line_ev']} eV\n"
            f"    imaginary {override['imaginary_ev']} eV\n"
            "  The resolver's band-structure line rule (production),\n"
            "  endpoint line rule (relaxed), and Zolotarev imaginary\n"
            "  count are NOT used.  Height (4*eta), held\n"
            "  fractions, widths, zero policy and every gate are unchanged.\n"
            "  The sites enter recipe_version/recipe_hash, so a store built\n"
            "  on another ladder refuses on restart.  This is a support\n"
            "  study dial; leave it empty for production.\n"
            "  ==========================================================")
    # sigma_quadrature_eps means one thing on every Sigma route; a tier only
    # supplies a default when the deck omits the key (relaxed: 5e-4).
    from .tangential_recipe import SIGMA_EPS_DEFAULT
    default_eps = SIGMA_EPS_DEFAULT.get(params["sigma_w_accuracy"])
    if default_eps is not None and "sigma_quadrature_eps" not in named:
        params["sigma_quadrature_eps"] = default_eps
    # minimax_target_error retains its incumbent static-stage meaning; the
    # bank always consumes the tier's bank_rule_tolerance from the resolver
    # (production 1e-8, relaxed 1e-7; gw.tangential_recipe).


def _normalize_input_string(value):
    """Produce the existing lowercase spelling for a normalized string key."""
    return value.strip().lower() if isinstance(value, str) else value


_INPUT_KEY_SCHEMA = tuple(
    (key, _input_key_type(key, default), default,
     _normalize_input_string if key in _NORMALIZE_STR else None)
    for key, default in _DEFAULTS.items())


#: ``ppm_omega_p`` defaults (Ry).  GN probes W at i*omega_p; HL probes it at
#: the real omega_p, which must lie above every chi0 transition energy
#: (GATE hl_ppm_probe_in_spectrum), and as it grows the HL fit tends to the
#: f-sum (first-moment) limit (docs/theory/hl-gpp-derivation.md §3).
PPM_OMEGA_P_GN_RY = 2.0
PPM_OMEGA_P_HL_RY = 200.0


def _ppm_omega_p(params) -> float:
    """``ppm_omega_p``, or the default of the PPM that runs (HL: 200 Ry, else 2 Ry)."""
    if params.get("ppm_omega_p") is not None:
        return float(params["ppm_omega_p"])
    mode = str(params.get("compute_mode") or "auto").strip().lower()
    hl = mode == "hl_ppm" or (
        mode == "auto" and bool(params.get("use_ppm_sigma"))
        and str(params.get("ppm_model", "gn")).strip().lower() == "hl")
    return PPM_OMEGA_P_HL_RY if hl else PPM_OMEGA_P_GN_RY


def _parse_input_keys(section):
    """Produce all declared typed key values and the set explicitly named by the deck."""
    params, named = {}, set()
    for key, kind, default, validator in _INPUT_KEY_SCHEMA:
        raw = section.get(key, fallback=None)
        if raw is None:
            value = default
        else:
            named.add(key)
            if kind is bool:
                value = section.getboolean(key)
            elif kind is int:
                value = (None if key in _NULLABLE_INT and str(raw).strip().lower() == "none"
                         else section.getint(key))
            elif kind is float:
                value = section.getfloat(key)
            else:
                value = str(raw)
        params[key] = validator(value) if validator is not None else value
    params[_DECK_NAMED_KEYS] = frozenset(named)
    return params


def _resolve_input_memory(
        params, print_fn, resolve_hardware):
    """Produce the runtime memory budget: a positive ``memory_per_device_gb``
    as given (warned above the rule), else the memory rule on the card at the
    deck's resolved ``linalg`` (collective, the minimum over processes;
    ``common.gpu_utils.resolve_device_budget_gb``)."""
    deck_gb = float(params.get("memory_per_device_gb", 0.0))
    if not resolve_hardware:
        return deck_gb
    from common.gpu_utils import resolve_device_budget_gb
    budget_gb = resolve_device_budget_gb(deck_gb, linalg_resolution(params).layout)
    if deck_gb <= 0:
        print_fn(f"  Auto-detected memory budget: {budget_gb:.2f} GB/device")
    return budget_gb


def _resolve_input_metal_policy(
        params, print_fn):
    """Produce the metallic q0 policy and explicit-key provenance."""
    _bgw_q0_mode = _normalize_bgw_metal_q0_treatment(
        params["bgw_metal_q0_treatment"])
    _bgw_q0_vector = _parse_bgw_metal_q0_vector(
        params["bgw_metal_q0_vector"])
    if _bgw_q0_mode == "bgw_q0shift" and int(params["sys_dim"]) != 3:
        raise ValueError(
            "bgw_metal_q0_treatment = bgw_q0shift is defined only for "
            "3-D metals (sys_dim = 3); this deck sets "
            f"sys_dim = {int(params['sys_dim'])}.")
    _named_keys = frozenset(params.get(_DECK_NAMED_KEYS, ()))
    _effective_named_keys = set(_named_keys)
    if _bgw_q0_mode == "exact":
        _effective_named_keys.discard("bgw_metal_q0_treatment")
        if _bgw_q0_vector == _parse_bgw_metal_q0_vector(
                _DEFAULTS["bgw_metal_q0_vector"]):
            _effective_named_keys.discard("bgw_metal_q0_vector")
    _mc_average_vcoul_body = bool(params["mc_average_vcoul_body"])
    if _bgw_q0_mode == "bgw_q0shift":
        if ("mc_average_vcoul_body" in _named_keys
                and _mc_average_vcoul_body):
            raise ValueError(
                "contradictory deck settings: "
                "bgw_metal_q0_treatment = bgw_q0shift requires "
                "mc_average_vcoul_body = false, but the deck explicitly "
                "sets mc_average_vcoul_body = true. Remove that key or "
                "set it to false.")
        _mc_origin = (
            "explicit compatible mc_average_vcoul_body=false"
            if "mc_average_vcoul_body" in _named_keys
            else "inherited mc_average_vcoul_body=true")
        print_fn(
            "  [config provenance] bgw_metal_q0_treatment="
            "bgw_q0shift: overriding mc_average_vcoul_body -> false "
            f"({_mc_origin}); q0 reduced vector="
            f"{_bgw_q0_vector}. Analytic-sphere v-head and finite-q0 "
            "W head/wings are enabled; eta/broadening and MPA "
            "quadrature are unchanged.")
        _mc_average_vcoul_body = False
    return (_bgw_q0_mode, _bgw_q0_vector, _named_keys, _effective_named_keys, _mc_average_vcoul_body)


def _input_paths(
        params):
    """Produce the resolved file-path group."""
    cents_curr = params["centroids_file_current"]
    cents_curr_resolved = str(cents_curr) if cents_curr else None
    paths = FilePaths(
        wfn_file=str(params["wfn_file"]),
        centroids_file=str(params["centroids_file"]),
        centroids_file_current=cents_curr_resolved,
        kin_ion_file=str(params["kin_ion_file"]),
        parallel_transport_file=str(params["parallel_transport_file"]),
        static_gauge_hall_file=str(params["static_gauge_hall_file"]),
        sigma_diag_file=str(params["sigma_diag_file"]),
        eqp0_file=str(params["eqp0_file"]),
        eqp1_file=str(params["eqp1_file"]),
        report_file=str(params["report_file"]),
        sigma_omega_h5_file=str(params["sigma_omega_h5_file"]),
    )
    return (paths)


def _input_head(
        _bgw_q0_mode, _bgw_q0_vector, _mc_average_vcoul_body, _named_keys, params, print_fn):
    """Produce the Gamma-head policy and its legacy boolean mirror."""
    _head_correction = coerce_head_correction(params["head_correction"])
    _legacy_do_g0 = bool(params["do_G0"])
    if "do_G0" in _named_keys:
        legacy_policy = (
            HeadCorrection.FULL if _legacy_do_g0
            else HeadCorrection.OFF)
        if ("head_correction" in _named_keys
                and ((_head_correction is HeadCorrection.OFF)
                     != (legacy_policy is HeadCorrection.OFF))):
            raise ValueError(
                "contradictory deck settings: legacy do_G0 and "
                "head_correction request opposite Gamma-head policies. "
                "Remove do_G0 and use head_correction = full | off.")
        if "head_correction" not in _named_keys:
            _head_correction = legacy_policy
            print_fn(
                "  [config provenance] legacy do_G0 explicitly set: "
                f"mapping it to head_correction = "
                f"{_head_correction.value}. Prefer the named policy in "
                "new decks.")
    _resolved_do_g0 = _head_correction is not HeadCorrection.OFF
    if (not float(params["head_drude_gamma0_ev"]) >= 0.0
            or not float(params["head_drude_gamma_width_ev"]) > 0.0):
        raise ValueError(
            "head_drude_gamma0_ev must be >= 0 and head_drude_gamma_width_ev > 0 "
            f"(got {params['head_drude_gamma0_ev']!r}, "
            f"{params['head_drude_gamma_width_ev']!r}); see docs/theory/metal-q0-head.md")
    head = HeadConfig(
        correction=_head_correction,
        dense_file=str(params["head_dense_file"] or "").strip(),
        drude_gamma0_ev=float(params["head_drude_gamma0_ev"]),
        drude_gamma_width_ev=float(params["head_drude_gamma_width_ev"]),
        wcoul0_source=str(params["wcoul0_source"]).strip().lower(),
        wcoul0_eta=float(params["wcoul0_eta"] or 0.0),
        vhead=params["vhead"],
        whead_0freq=params["whead_0freq"],
        whead_imfreq=params["whead_imfreq"],
        mc_average_vcoul_body=_mc_average_vcoul_body,
        bgw_metal_q0_treatment=_bgw_q0_mode,
        bgw_metal_q0_vector=_bgw_q0_vector,
        mc_average_placement=_normalize_placement(
            params["mc_average_placement"]),
        mc_average_placement_vcoul=(
            str(params["mc_average_placement_vcoul"] or "") or None),
        head_minibz_average=bool(params["head_minibz_average"]),
        bare_coulomb_cutoff=params["bare_coulomb_cutoff"],
        zeta_cutoff=params["zeta_cutoff"],
        use_bgw_vcoul=bool(params["use_bgw_vcoul"]),
        bgw_vcoul_file=(str(params["bgw_vcoul_file"]) or None),
        bgw_vcoul_sym_wfn=(str(params["bgw_vcoul_sym_wfn"]) or None),
    )
    return (head, _resolved_do_g0)


def _input_response(
        _named_keys, params):
    """Produce the screening, pole, Sigma and occupation settings."""
    screening = ScreeningConfig(
        method=str(params["screening_method"]).strip().lower(),
        occ_broadening_ev=float(params["occ_broadening"]),
        minimax_target_error=float(params["minimax_target_error"]),
        minimax_max_nodes=int(params["minimax_max_nodes"]),
        diagrams=coerce_screening_diagrams(params["screening_diagrams"]),
        ladder_probe_chunk=int(params["ladder_probe_chunk"]),
        source=str(params["screening_source"]).strip().lower(),
        high_band=str(params["screening_high_band"]).strip().lower(),
        high_band_tol=float(params["high_band_tol"]),
        high_band_field_block=int(params["high_band_field_block"]),
        high_band_outer_max_iter=int(params["high_band_outer_max_iter"]),
        high_band_inner_max_iter=int(params["high_band_inner_max_iter"]),
        high_band_max_degree=int(params["high_band_max_degree"]),
        high_band_xi_per_mu=float(params["high_band_xi_per_mu"]),
        high_band_galerkin_blocks=int(params["high_band_galerkin_blocks"]),
        high_band_cheb_route=str(params["high_band_cheb_route"]).strip().lower(),
        high_band_spectral=str(params["high_band_spectral"]).strip().lower(),
        high_band_dense_max_dim=int(params["high_band_dense_max_dim"]),
        high_band_h_precision=str(params["high_band_h_precision"]).strip().lower(),
        high_band_kernel_rtol=float(params["high_band_kernel_rtol"]),
        high_band_cheb_adaptive=int(params["high_band_cheb_adaptive"]),
        high_band_qe_save=str(params["high_band_qe_save"] or "").strip(),
        high_band_pseudo_dir=str(params["high_band_pseudo_dir"] or "").strip(),
    )
    ppm = PPMConfig(
        model=str(params["ppm_model"]).strip().lower(),
        omega_p=_ppm_omega_p(params),
        fallback_omega=float(params["ppm_fallback_omega"]),
        head_omega_h_ry=(
            float(params["ppm_head_omega_h_ry"])
            if params["ppm_head_omega_h_ry"] is not None else None),
        invalid_mode=str(params["ppm_invalid_mode"] or "static_limit").strip().lower(),
        fit=str(params["ppm_fit"]).strip().lower(),
        mode_sigma_phys=float(params["ppm_mode_sigma_phys"]),
        mode_weak=str(params["ppm_mode_weak"]).strip().lower(),
    )
    named_ppm = set(_named_keys or ())
    if ppm.fit != "modes" and ({"ppm_mode_sigma_phys", "ppm_mode_weak"} & set(named_ppm)):
        raise ValueError(
            "GATE ppm_fit_applicability: ppm_mode_sigma_phys / ppm_mode_weak got ppm_fit = "
            f"{ppm.fit!r}; want ppm_fit = modes; why: they configure the mode fit only")
    if (ppm.fit == "modes"
            and str(params.get("compute_mode") or "auto").strip().lower() != "gn_ppm"):
        raise ValueError(
            "GATE ppm_fit_applicability: ppm_fit = modes got compute_mode = "
            f"{params.get('compute_mode')!r}; want compute_mode = gn_ppm; why: the mode "
            "fit is a Godby-Needs two-sample fit and has no other consumer")
    mpa = MPAConfig(
        n_poles=int(params["mpa_n_poles"]),
        sampling_alpha=(
            int(params["mpa_sampling_alpha"])
            if params["mpa_sampling_alpha"] is not None else None),
        sampling_alpha_provenance=(
            "deck" if "mpa_sampling_alpha" in _named_keys
            else "unresolved"),
        sampling_schedule=str(
            params["mpa_sampling_schedule"]).strip().lower(),
        pole_solver=str(params["mpa_pole_solver"]).strip().lower(),
        varpi_near_ry=float(params["mpa_varpi_near_ry"]),
        varpi_far_ry=float(params["mpa_varpi_far_ry"]),
        metal_origin_shift_ry=(
            float(params["mpa_metal_origin_shift_ry"])
            if params["mpa_metal_origin_shift_ry"] is not None else None),
        pole_batch_size=int(params["mpa_pole_batch_size"]),
        overwrite_completed_artifacts=bool(
            params["mpa_overwrite_completed_artifacts"]),
        fit_reuse_file=(str(params["mpa_fit_reuse_file"]) or None),
    )
    # A patch list sets both edges before the config (and its cover-only
    # refusal for unset edges) is built.
    _edges = [params["sigma_omega_min_ev"], params["sigma_omega_max_ev"]]
    _patches = DynamicSigmaConfig.parse_omega_patches_ev(
        params["sigma_omega_patches_ev"], float(params["sigma_omega_step_ev"]))
    if _patches:
        _edges = [_patches[0][0], _patches[-1][1]]
    sigma = DynamicSigmaConfig(
        omega_min_ev=None if _edges[0] is None else float(_edges[0]),
        omega_max_ev=None if _edges[1] is None else float(_edges[1]),
        omega_step_ev=float(params["sigma_omega_step_ev"]),
        regularization_ev=float(params["sigma_regularization_ev"]),
        out_of_grid=str(params["sigma_out_of_grid"]).strip().lower(),
        w_model=sigma_w_model_of(params["compute_mode"]),
        w_accuracy=str(params["sigma_w_accuracy"]),
        w_qp_window_ev=parse_w_qp_window_ev(params["sigma_w_qp_window_ev"]),
        frequency_integration=str(params["sigma_frequency_integration"]),
        cd_imaginary_nodes=int(params["cd_imaginary_nodes"]),
        cd_knot_step_ev=float(params["cd_knot_step_ev"]),
        cd_residue_reach_ev=str(params["cd_residue_reach_ev"]),
        cd_knot_chunk=int(params["cd_knot_chunk"]),
        cd_chi0_rule_tolerance=float(params["cd_chi0_rule_tolerance"]),
        cd_chi0_rule_capacity=int(params["cd_chi0_rule_capacity"]),
        cd_chi0_rules_file=str(params["cd_chi0_rules_file"]),
        cd_chi0_band_windows=str(params["cd_chi0_band_windows"]),
        cd_chi0_remote_margin_ev=float(params["cd_chi0_remote_margin_ev"]),
        cd_band_tile=int(params["cd_band_tile"]),
        cd_own_energy_band_min=int(params["cd_own_energy_band_min"]),
        cd_checkpoint=str(params["cd_checkpoint"]),
        w_support_sites_ev=str(params["sigma_w_support_sites_ev"]),
        window_edge_factor=float(params["sigma_window_edge_factor"]),
        quadrature_eps=float(params["sigma_quadrature_eps"]),
        sigma_at_dft_energies=bool(params["sigma_at_dft_energies"]),
        high_band=str(params["sigma_high_band"]).strip().lower(),
        high_band_xi_ratio=float(params["sigma_high_band_xi_ratio"]),
        omega_patches_ev=str(params["sigma_omega_patches_ev"]).strip(),
        band_extrapolation_estimator=str(
            params["band_extrapolation_estimator"]
            or BAND_EXTRAPOLATION_ESTIMATOR_DEFAULT).strip().lower(),
        band_extrapolation_bracket_scheme=str(
            params["band_extrapolation_bracket_scheme"]
            or BRACKET_SCHEME_DEFAULT).strip().lower(),
        band_extrapolation_bracket_scheme_explicit=(
            "band_extrapolation_bracket_scheme" in _named_keys),
        band_extrapolation_checkpoints=parse_band_checkpoints(
            params["band_extrapolation_checkpoints"]),
        **dict(zip(
            ("band_extrapolation", "band_extrapolation_explicit"),
            resolve_band_extrapolation(
                params["use_band_extrapolation"],
                params["sigma_band_extrapolation"],
                print_fn=_print_deck_report))),
    )
    _occ_width = params["occ_smearing_width_ry"]
    _occ_width = float(_occ_width) if _occ_width is not None else None
    _validate_occupation_smearing(screening, _occ_width)
    # The ONE site that names a metal's occupation family: Fermi-Dirac,
    # always (owner ruling 2026-09-17).  A width declares a metal; the
    # class itself is confirmed from the WFN at validate_material_inputs.
    _occ_family = "fd" if _occ_width is not None else None
    return (screening, ppm, mpa, sigma, _occ_family, _occ_width)


def _input_iteration(
        _linalg, params, print_fn):
    """Produce the self-consistency settings."""
    if float(params["sc_mixing"]) != 1.0:
        raise ValueError(
            "GATE sc_mixing_retired: nothing reads sc_mixing; Anderson "
            "has no damping weight.\n"
            f"  got:  sc_mixing = {params['sc_mixing']}\n"
            "  want: no sc_mixing key\n"
            "  fix:  delete the key\n"
            "  doc:  docs/self_consistency.md")
    sc = SCConfig(
        max_iter=int(params["sc_max_iter"]),
        tol_ev=float(params["sc_tol_ev"]),
        accelerator=str(params["sc_accelerator"]).strip().lower(),
        history_depth=int(params["sc_history_depth"]),
        dump_dir=str(params["sc_dump_dir"] or "") or None,
        frozen_core_bands=int(params["sc_frozen_core_bands"]),
        semicore=str(params["sc_semicore"]).strip().lower(),
        eigh=_linalg.sc_eigh,
        head_update=str(params["sc_head_update"]).strip().lower(),
        initial_qp_rotations_file=(
            str(params["sc_initial_qp_rotations_file"]).strip() or None),
    )
    return sc


def _input_memory_group(
        memory_per_device_gb, params, print_fn):
    """Resolve the memory settings."""
    memory = MemoryConfig(
        per_device_gb=memory_per_device_gb,
        band_chunk_size=AUTOMATIC_BAND_CHUNK_SIZE,
        vq_g_chunk_size=int(params["vq_g_chunk_size"]),
    )
    return (memory)


def _input_backend(
        _linalg, params, runtime_platform):
    """Produce the resolved factorization and contraction backends."""
    if runtime_platform is not None:
        platform = str(runtime_platform).strip().lower()
        if platform not in ("cpu", "gpu", "cuda"):
            raise ValueError(
                "runtime_platform must be cpu or gpu/cuda, got "
                f"{runtime_platform!r}")
    backend = BackendConfig(
        linalg=_linalg.layout,
        linalg_provenance=_linalg.provenance,
        w_dyson_solver=_linalg.w_dyson_solver,
        distrib_la_batched_route=_linalg.batched_route,
        eigh_backend=_linalg.eigh_backend,
        zeta_ridge=float(params["zeta_ridge"]),
        charge_zeta_solve=_linalg.charge_zeta_solve,
        zeta_rcond=float(params["zeta_rcond"]),
        gamma_contract_mode=str(params["gamma_contract_mode"]).strip().lower(),
    )
    return (backend)


def _input_storage(
        params):
    """Produce validated storage, debugging and BSE settings."""
    from gw.restart_q_storage import RESTART_Q_STORAGE
    _restart_q_storage = str(
        params["restart_q_storage"] or "auto").strip().lower()
    if _restart_q_storage not in RESTART_Q_STORAGE:
        raise ValueError(
            f"restart_q_storage={_restart_q_storage!r} is not one of "
            f"{RESTART_Q_STORAGE}.  This key selects the q-set the "
            "restart tensors are STORED on; a value nobody recognises "
            "is not silently read as the default.")
    from file_io.qp_wfn import QP_ROTATIONS_K_STORAGE
    _qp_rot_k_storage = str(
        params["qp_rotations_k_storage"] or "auto").strip().lower()
    if _qp_rot_k_storage not in QP_ROTATIONS_K_STORAGE:
        raise ValueError(
            f"qp_rotations_k_storage={_qp_rot_k_storage!r} is not one "
            f"of {QP_ROTATIONS_K_STORAGE}.  This key selects the k-set "
            "qp_wfn_rotations.h5 is STORED on; a value nobody "
            "recognises is not silently read as the default.")
    diag_env = resolve_diagnostics()
    diag = ("strict" if diag_env == "strict" else
            "trace" if (diag_env == "trace" or bool(params["verbose"])) else "off")
    debug = DebugConfig(
        sigma_freq_debug_output=bool(params["sigma_freq_debug_output"]),
        sigma_freq_debug_file=str(params["sigma_freq_debug_file"]),
        sigma_lorentz_debug_output=bool(params["sigma_lorentz_debug_output"]),
        sigma_omega_grid_debug=bool(params["sigma_omega_grid_debug"]),
        screening_host_staging=_screening_host_staging(params["screening_host_staging"]),
        write_wfn_h5=bool(params["write_wfn_h5"]),
        write_w=bool(params["write_w"]),
        diagnostics=diag,
    )
    bse = BSEConfig(
        get_centroids_fi=bool(params["get_centroids_fi"]),
        kgrid_fine=str(params["kgrid_fine"] or ""),
        wfn_fi_q_chunk=int(params["wfn_fi_q_chunk"]),
    )
    if bse.wfn_fi_q_chunk < 0:
        raise ValueError(
            f"wfn_fi_q_chunk={bse.wfn_fi_q_chunk} invalid; expected >= 1, "
            f"or 0 for the default (= N_q_co, the coarse k-point count).")
    return (_restart_q_storage, _qp_rot_k_storage, debug, bse)


def _input_band_windows(
        params):
    """Produce the resolved serving and fitting band extents."""
    _bands = params.get(_BAND_COUNTS)
    if not isinstance(_bands, BandCounts):
        _bands = resolve_band_counts(params)
    _zeta_nband_raw = params["zeta_nband"]
    if _zeta_nband_raw in (None, ""):
        _zeta_nband = None
    else:
        _zeta_nband = int(_zeta_nband_raw)
        if _zeta_nband < 1 or _zeta_nband > _bands.isdf:
            raise ValueError(
                f"zeta_nband={_zeta_nband} must be in [1, {_bands.isdf}] "
                f"— the ISDF fit's band-window top, which is "
                f"max(number_bands_chi={_bands.chi}, "
                f"number_bands_sigma={_bands.sigma}).  zeta_nband NARROWS "
                f"the band window ζ is fitted on; it cannot widen it, "
                f"because the centroid ψ this run loads spans [b0, b4) "
                f"and there are no bands above b4 to fit.  Raise "
                f"number_bands (or whichever of number_bands_chi / "
                f"number_bands_sigma is the larger) if you want more "
                f"bands in the fit AND in the band sum that owns them.")
    return (_bands, _zeta_nband)


def _band_request_form(params, named_keys):
    """``number_bands_protected`` or None; refuse it beside nval/ncond (GATE band_request_forms)."""
    value = params.get("number_bands_protected")
    if value in (None, ""):
        return None
    both = sorted({"nval", "ncond"} & set(named_keys))
    if both:
        raise ValueError(
            "GATE band_request_forms: number_bands_protected and "
            + " / ".join(both) + " both name the QP request.  Give one form: "
            "number_bands_protected (every occupied band plus conduction bands up to "
            "that total) or nval / ncond.")
    value = int(value)
    if value < 1:
        raise ValueError(f"number_bands_protected={value} must be >= 1")
    return value


def protected_band_window(total, nband, n_occ, print_fn=print):
    """``(nval, ncond)`` of ``number_bands_protected = total`` on a WFN with ``n_occ`` occupied bands.

    nval = every occupied band, ncond = the total minus it.  The one resolver
    of the protected form: :meth:`LorraxConfig.with_band_request` (gw,
    kin-ion, dipole) and :func:`resolve_band_request` (the tools that read
    the input file as a dict) both call it.
    """
    total, n_occ = int(total), int(n_occ)
    if not n_occ <= total <= int(nband):
        raise ValueError(
            f"GATE band_request_forms: number_bands_protected={total} must lie in "
            f"[{n_occ} (the occupied bands), {int(nband)} (number_bands)].")
    print_fn(f"  QP request: number_bands_protected={total} -> nval={n_occ} "
             f"(every occupied band), ncond={total - n_occ}")
    return n_occ, total - n_occ


def missing_deck_keys(named, *keys) -> list:
    """The refusal lines (``"<key> is required"``) for the ``keys`` the input file does not name.

    ``named`` is the set of keys the input file names (``params[_DECK_NAMED_KEYS]``
    or ``LorraxConfig.raw_input_keys``).  Besides plain key names, ``keys``
    takes the three band forms:

    * ``"band_request"``: ``nval`` and ``ncond``, or ``number_bands_protected``;
    * ``"ncond_request"``: ``ncond``, or ``number_bands_protected``;
    * ``"number_bands"``: ``number_bands`` (or its alias ``nband``), or both
      ``number_bands_chi`` and ``number_bands_sigma``.
    """
    named = {str(k).lower() for k in (named or ())}
    protected = "number_bands_protected" in named
    lines = []
    for key in keys:
        if key in ("band_request", "ncond_request"):
            want = ("nval", "ncond") if key == "band_request" else ("ncond",)
            if not protected:
                lines += [f"{k} is required (or number_bands_protected)"
                          for k in want if k not in named]
        elif key == "number_bands":
            if not (named & set(_UMBRELLA_KEYS)
                    or set(_SPECIFIC_KEYS) <= named):
                lines.append("number_bands is required")
        elif key not in named:
            lines.append(f"{key} is required")
    return lines


def require_deck_keys(named, *keys, error=ValueError) -> None:
    """Refuse an input file that does not name every key of ``keys`` (:func:`missing_deck_keys`)."""
    lines = missing_deck_keys(named, *keys)
    if lines:
        raise error("\n".join(lines))


#: Reserved params slot: True once :func:`resolve_band_request` has run.
_BAND_REQUEST_RESOLVED = "_band_request_resolved"


def resolve_band_request(params, wfn, print_fn=print) -> dict:
    """Resolve the deck's band request in ``params`` (in place) against the WFN, and return it.

    The dict twin of :meth:`LorraxConfig.with_band_request`, for the tools
    that read the input file with :func:`read_lorrax_input` (BSE,
    exciton-bands, centroids, htransform): under ``number_bands_protected``
    nval and ncond become the occupied count and the rest of the total.
    Idempotent; a deck in the nval/ncond form is returned unchanged.
    """
    if params.get(_BAND_REQUEST_RESOLVED):
        return params
    total = params.get("number_bands_protected")
    if total not in (None, ""):
        params["nval"], params["ncond"] = protected_band_window(
            total, params["nband"], wfn.nelec, print_fn)
    params[_BAND_REQUEST_RESOLVED] = True
    return params


def _assemble_input_config(
        _bands, _effective_named_keys, _occ_family, _occ_width, _qp_rot_k_storage,
        _resolved_do_g0, _restart_q_storage, _zeta_nband, backend, bse, cls, debug,
        filename, head, input_dir, memory, mpa, params, paths, ppm, sc, screening, sigma):
    """Produce the typed configuration from its resolved groups."""
    resolved = cls(
        nval=None if params["nval"] is None else int(params["nval"]),
        ncond=None if params["ncond"] is None else int(params["ncond"]),
        number_bands_protected=_band_request_form(params, _effective_named_keys),
        nband=int(_bands.isdf),
        bands=_bands,
        zeta_nband=_zeta_nband,
        sys_dim=int(params["sys_dim"]),
        density_self_consistent=bool(params["density_self_consistent"]),
        sc_on_ibz=bool(params["sc_on_ibz"]),
        occ_smearing_family=_occ_family,
        occ_smearing_width_ry=_occ_width,
        occupation_clamp_tol=float(params["occupation_clamp_tol"]),
        restart=bool(params["restart"]),
        write_restart_tensors=bool(params["write_restart_tensors"]),
        write_zeta_file=bool(params["write_zeta_file"]),
        write_poles=bool(params["write_poles"]),
        write_qsgw_datasets=bool(params["write_qsgw_datasets"]),
        restart_q_storage_raw=_restart_q_storage,
        qp_rotations_k_storage=_qp_rot_k_storage,
        raw_input_keys=frozenset(sorted(_effective_named_keys)),
        compute_mode_raw=str(params["compute_mode"] or "auto").strip().lower(),
        qp_solver_raw=str(params["qp_solver"] or "auto").strip().lower(),
        do_screened=bool(params["do_screened"]),
        bispinor=bool(params["bispinor"]),
        bispinor_gw=coerce_bispinor_gw_mode(params["bispinor_gw"]),
        bispinor_transverse_hartree=bool(params["bispinor_transverse_hartree"]),
        bispinor_transverse_exchange=bool(params["bispinor_transverse_exchange"]),
        bispinor_transverse_exchange_skip_bands=int(
            params["bispinor_transverse_exchange_skip_bands"]),
        bispinor_semicore_fold=bool(params["bispinor_semicore_fold"]),
        hubbard_input=str(params["hubbard_input"] or ""),
        hubbard_occupations=str(params["hubbard_occupations"] or ""),
        do_G0=_resolved_do_g0,
        self_consistent=bool(params["self_consistent"]),
        use_ppm_sigma=bool(params["use_ppm_sigma"]),
        no_degen_averaging=bool(params["no_degen_averaging"]),
        degen_avg_tol_ry=float(params["degen_avg_tol_ry"]),
        paths=paths,
        head=head,
        screening=screening,
        sigma=sigma,
        ppm=ppm,
        mpa=mpa,
        sc=sc,
        memory=memory,
        backend=backend,
        debug=debug,
        bse=bse,
        kpoints_crystal_b=params.get("kpoints_crystal_b"),
        input_dir=input_dir,
        input_file=os.path.abspath(filename),
    )
    return (resolved)


def _apply_input_envelope(
        _named_keys, print_fn, resolved):
    """Produce the final configuration after cross-key refusals and provenance."""
    # Every QSGW map rebuilds V_H from its own orbitals unless the deck says
    # otherwise (owner 2026-09-23).  A fixed DFT V_H is a comparison mode:
    # on VI3 it moved the gap 2.657 -> 1.916 eV once V_H went live (claim 2637).
    if (resolved.qp_solver is QPSolver.SELF_CONSISTENT
            and "density_self_consistent" not in _named_keys
            and not bool(resolved.density_self_consistent)):
        resolved = _dc_replace(resolved, density_self_consistent=True)
        print_fn(
            "  [config provenance] qp_solver=self_consistent: "
            "density_self_consistent was not named; enabling the live "
            + ("(rho, J)" if bool(resolved.bispinor) else "rho")
            + " Hartree rebuild")
    elif (resolved.qp_solver is QPSolver.SELF_CONSISTENT
            and not bool(resolved.density_self_consistent)):
        print_fn(
            "  [config provenance] WARNING density_self_consistent = false: "
            "V_H stays at the DFT density on every map (comparison mode, "
            "not production QSGW)")
    # The QSGW head follows the owner's velocity rule (2026-09-29): an unnamed
    # sc_head_update takes the best head this scalar or four-current deck
    # can build.  A bare_transverse bispinor deck resolves exactly as a
    # two-component one (2026-11-14): its charge head is the two-spinor
    # dipole and links of the Pauli carrier, the same object (it was `off`
    # before, which made SC two-component-versus-bispinor differences
    # include a head-update difference).
    # parallel_transport, v = U^dagger (p + i[r, V_NL] + i[r, DeltaSigma]) U
    # with the Sigma term from this map's DeltaH, where the link artifact
    # exists (zero on a map whose links cannot serve it, owner 2026-09-30);
    # else dft_velocity, U^dagger (p + i[r, V_NL]) U from dipole.h5; else off.
    if (resolved.qp_solver is QPSolver.SELF_CONSISTENT
            and "sc_head_update" not in _named_keys
            and resolved.sc.head_update == "off"
            and (not bool(resolved.bispinor)
                 or uses_bare_transverse_tangential(resolved)
                 or uses_full_bispinor_tangential(resolved))
            and bool(resolved.do_G0)
            and resolved.sigma.w_model == "tangential"
            and resolved.head.correction is HeadCorrection.FULL):
        links = resolved.paths.parallel_transport_file
        dipole = os.path.join(resolved.input_dir or ".", "dipole.h5")
        if links and os.path.isfile(links):
            mode, why = "parallel_transport", f"{links} exists"
        elif os.path.isfile(dipole):
            mode, why = "dft_velocity", (
                f"no link artifact {links}; {dipole} exists")
        else:
            mode, why = "off", "no link artifact and no dipole.h5"
        # A bare_transverse METAL (the deck's Fermi-Dirac width marks it; the
        # width is required on a metal and refused on an insulator) takes
        # dft_velocity unnamed: its parallel_transport head is admitted only
        # when named, until a metal null leg (Fe 4^3, both transverse keys
        # false against two-component) has run (coordinator, 2026-11-14).
        if (mode == "parallel_transport"
                and uses_bare_transverse_tangential(resolved)
                and resolved.occ_smearing_width_ry is not None):
            mode, why = "dft_velocity", (
                f"{links} exists, but a bare_transverse metal takes "
                "parallel_transport only when named")
        if mode != "off":
            resolved = _dc_replace(resolved, sc=_dc_replace(
                resolved.sc, head_update=mode))
        print_fn(
            f"  [config provenance] sc_head_update was not named: {mode} "
            f"({why})")
    # A four-current deck with neither file still follows every map on the
    # QP-rotated dipole velocity (the bank refuses a missing dipole.h5).
    if (resolved.qp_solver is QPSolver.SELF_CONSISTENT
            and "sc_head_update" not in _named_keys
            and resolved.sc.head_update == "off"
            and uses_full_bispinor_tangential(resolved)):
        resolved = _dc_replace(resolved, sc=_dc_replace(
            resolved.sc, head_update="dft_velocity"))
        print_fn(
            "  [config provenance] sc_head_update was not named on "
            "bispinor_gw = full_tangential; using dft_velocity (the direct "
            "Gamma head follows every map on the QP-rotated velocity)")
    if "restart" not in _named_keys:
        print_fn(
            "  [config provenance] restart was not named; using the "
            "fresh-physics default restart = false.  Tensor files are "
            "never selected from mere presence; set restart = true "
            "explicitly to enter the authenticated restart loader "
            "(docs/input_reference.md, restart)")
    refuse_unsupported_bgw_metal_q0_treatment(resolved)
    refuse_unsupported_screening_diagrams(resolved)
    refuse_unsupported_screening_source(resolved)
    refuse_unsupported_high_band(resolved)
    refuse_unsupported_head_dense(resolved)
    refuse_unsupported_bispinor_gw(resolved)
    refuse_unsupported_bispinor_transverse_terms(resolved)
    warn_headless_tangential_self_consistency(resolved, print_fn=print_fn)
    announce_legacy_sigma_axis_keys(
        _named_keys, resolved.compute_mode, resolved.qp_solver,
        print_fn=print_fn)
    return (resolved)


def _locate_input_blocks(
        lines):
    """Produce INI and optional K_POINTS block boundaries."""
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith('[cohsex]'):
            start = i
            break
    if start is None:
        for i, line in enumerate(lines):
            if re.match(r"\s*\[.*\]", line):
                start = i
                break
    end = len(lines)
    kp_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("k_points"):
            kp_idx = i
            break
    kp_end = None
    if kp_idx is not None and kp_idx + 1 < len(lines):
        try:
            seg_count = int(lines[kp_idx + 1].strip().split()[0])
        except Exception:
            seg_count = 0
        kp_end = min(len(lines), kp_idx + 2 + max(seg_count, 0))
    return (start, end, kp_idx, kp_end)


def _bgw_line(line: str) -> str:
    """A deck line in BerkeleyGW's syntax, rewritten as ``key = value``.

    BerkeleyGW's inputs write ``key value`` and bare flags (``full_bse``,
    ``use_momentum``); both are accepted, so absorption.inp lines can be pasted:
    a bare word reads ``= true``, ``key v1 v2`` reads ``key = v1 v2``.  A line
    with ``=`` or ``:``, a section header, a comment, a blank line and an
    indented continuation are left as they are.
    """
    body, sep, comment = line.partition('#')
    stripped = body.strip()
    if (not stripped or stripped.startswith((';', '[')) or '=' in body
            or ':' in body or line[:1] in (' ', '\t')):
        return line
    parts = stripped.split(None, 1)
    value = parts[1] if len(parts) > 1 else "true"
    tail = f"  #{comment}" if sep else "\n"
    return f"{parts[0]} = {value}{tail}"


def _read_input_section(
        end, kp_end, kp_idx, lines, start, filename):
    """Produce the INI section after removing its K_POINTS block."""
    for j in range(start + 1, len(lines)):
        if re.match(r"\s*\[.*\]", lines[j]):
            end = j
            break
    if kp_idx is not None and start <= kp_idx < end:
        kept = [*range(start, kp_idx), *range(kp_end or kp_idx + 1, end)]
    else:
        kept = list(range(start, end))
    for i in kept:
        # No deck value holds ';', so a ';' after the value is a comment
        # written in the wrong style; configparser would keep it in the value.
        body = lines[i].split('#', 1)[0]
        if not body.lstrip().startswith(';') and re.search(r"=.*\s;", body):
            raise ValueError(
                f"{filename}, line {i + 1}: ';' does not start a comment "
                f"after a value ({lines[i].strip()!r}).  A comment starts "
                f"with '#'.")
    section_lines = [_bgw_line(lines[i]) for i in kept]
    parser = configparser.ConfigParser(inline_comment_prefixes=('#',))
    parser.read_string(''.join(section_lines))
    section = parser["cohsex"] if "cohsex" in parser else parser[parser.sections()[0]]
    return (section, end)


_EARLY_RETIRED_GROUPS = (
    (_EQP2_RETIRED_KEYS,
     "GATE eqp2_retired: input key(s) {names} have been REMOVED with the fixed-Sigma eqp2 ladder.\n"
     "  why:  Sigma_c is evaluated on shell (the QSGW pair, the eqp readers' values and the exact dSigma/domega); eqp2.dat and its fixed-Sigma eigenvalue self-consistency are gone.  The omega-grid debug path (sigma_omega_grid_debug = true) is kept, without eqp2.\n"
     "  fix:  delete the line(s); nothing replaces them.\n"
     "  doc:  UPGRADE_NOTES.md, \"Sigma_c on shell only\" and \"Sigma(omega) grid debug restored\"; docs/theory/sigma-on-shell.md."),
    (_HTRANSFORM_QRCP_RETIRED_KEYS,
     "GATE htransform_qrcp_retired: input key(s) {names} have been REMOVED with the randomized-QRCP htransform basis.\n"
     "  why:  the htransform basis is nodal (orbit-closed nodes, Loewdin frame); its rank is spin x nodes and there is no rank search or random sketch to seed.\n"
     "  fix:  delete the line(s).  The node count is the ISDF centroids, or 22 x fitted bands by k-means above 1.25 x that.\n"
     "  doc:  UPGRADE_NOTES.md, \"htransform nodal basis\"; docs/how-to/htransform-and-exciton-bands.md."),
)

_EARLY_RETIRED_WARNINGS = (
    (("chunk_size",),
     "Input key 'chunk_size' is no longer supported and will be ignored (it was a no-op; chunk sizing is planner-owned — see 'memory_per_device_gb').",
     "IGNORED — it was a no-op; chunk sizing is planner-owned (see 'memory_per_device_gb')"),
    (("output_file", "eqp_output_file"),
     "Input key '{key}' is no longer supported and will be ignored.  ``output_file`` (LORRAX-native eqp0) is now ``sigma_diag_file`` (defaults to ``sigma_diag.dat``); BGW-format ``eqp0.dat`` and ``eqp1.dat`` (with Z-linearization) are written automatically.  Remove '{key}' from your input file.",
     "IGNORED — the LORRAX-native eqp0 filename is now 'sigma_diag_file'; eqp0.dat / eqp1.dat are written automatically"),
)

_EARLY_RETIRED_ERRORS = (
    (("slab_io", "use_ffi_io"), "Input key '{key}' is no longer supported and must be removed: there is one sharded-slab transport and the deck does not select an HDF5 implementation."),
    (("gspace_mode",), "Input key 'gspace_mode' is no longer supported and must be removed: the fit builds one all-rank-sharded ψ(r) cache, then releases the host ψ(G) tiles before the r-chunk loop.  The former file_reread mode no longer described a distinct execution path."),
    (("bispinor_tt_head_correction",),
     "Input key 'bispinor_tt_head_correction' has been REMOVED and must be deleted from the deck (any value, including the old default false).\n"
     "  want: nothing -- the transverse q=Gamma, G=0 head is carried by the packed static photon route's Gamma-cell completion (bispinor_gw = bare_transverse or full_static_cohsex, head_correction = full), which inserts the same <D_TT> = -<v P^T> the overlay wrote.\n"
     "  why:  heads are always on with bispinors (owner ruling 2026-09-01, docs/architecture/decisions.md; TASTE.md row 20), so a deck dial that turns one off is not a dial.  The overlay code (gw.v_q_bispinor._tt_head_tensor) survives only for the incumbent non-packed route, which is being retired; nothing reads a deck value for it.\n"
     "  doc:  docs/input_reference.md, bispinor_gw / head_correction."),
    (("occ_smearing_family",),
     "GATE metal_occupations_fermi_dirac: input key 'occ_smearing_family' has been REMOVED (got {val!r}).\n"
     "  want: no key -- a metal's occupations are always Fermi-Dirac (owner ruling 2026-09-17), so the key has no choice left to make; Methfessel-Paxton and every other family refuse by name.\n"
     "  fix:  delete the line; occ_smearing_width_ry (Fermi-Dirac kBT, Ry) is the metal's one occupation input.\n"
     "  doc:  docs/input_reference.md, occ_smearing_width_ry."),
    (("hartree_source",), "Input key 'hartree_source' has been removed: Hartree is always built live in G-space from the run's WFN.  Remove the key; stored, folded, and ISDF Hartree paths no longer exist."),
    (("regenerate_minimax_tables",), "Input key 'regenerate_minimax_tables' is retired: there are no shipped minimax tables on the production path any more.  Every screening rule is computed in process at run time and certified there, so there is nothing to regenerate and nothing to reuse.  Remove the key."),
    (("sigma_quadrature_reduction_seconds", "sigma_quadrature_reduction_steps"),
     "Input key '{key}' is retired: the Sigma box-rule builder no longer takes a budget of any kind.  A crossing window stops when its placement meets the certificate and a sign-definite window when its reduction runs out of accepted removals, so the delivered node count is a function of the deck alone and no longer of how loaded the machine was.  Remove the key; sigma_quadrature_eps still sets the accuracy."),
    (("mpa_sigma_sector_target_error",), "{key} is retired: MPA Sigma uses one uniform denominator-box rule per product window and has no measured-sector error apportionment. Remove the key and use sigma_quadrature_eps (default 1e-4)."),
    (("mpa_sigma_max_nodes",), "{key} is retired: the pair ceiling is gone and the box plan never refuses on count. Remove the key; sigma_quadrature_eps is the only accuracy dial."),
    (("sigma_regularization_floor_ev",), "{key} is retired: sigma_regularization_ev is the broadening every ansatz runs at and nothing raises it. Remove the key."),
    (("transverse_zeta_rcond",), "{key} is retired: the transverse ζ is solved by the ridge LU family, which has no rank cut. Remove the key."),
    (("ppm_sigma_target_error", "ppm_sigma_max_nodes"), "Input key '{key}' is retired: GN/HL-PPM now writes a one-pole MPA store and uses the shared dynamic Sigma route. Remove the key and use sigma_quadrature_eps."),
)

_REMAINING_RETIRED_ERRORS = (
    (("distributed_zeta_solve", "distributed_cholesky", "distributed_lu", "w_dyson_solver", "distrib_la_batched_route", "charge_zeta_solve", "transverse_zeta_solve", "eigh_backend", "sc_eigh", "use_low_mem_eigh"),
     "Input key '{key}' is retired; use 'linalg = local | distributed'."),
    (("band_chunk_size",), "Input key 'band_chunk_size' is retired; band chunks are sized from memory_per_device_gb.  Remove the key."),
    (("sc_exact_degeneracy_tol_ev",), "Input key 'sc_exact_degeneracy_tol_ev' is retired: the SC stop test reads each sorted pair on its own and the state identity matches single projector overlaps, so nothing groups levels into multiplets.  Remove the key."),
    (("sc_tail_fit",), "Input key 'sc_tail_fit' is retired: the sum-band tail is always one rigid shift, the Z-weighted mean QP correction of the conduction states that read their own Sigma(E) (sc_iteration._fit_sum_band_tail).  Remove the key."),
    (("sc_buffer_nbands", "sc_buffer_mode"), "Input key '{key}' is retired: every QP-window identity keeps its full Sigma and there is no diagonal buffer; widen nval/ncond instead.  Remove the key."),
    (("sigma_at_dft_extrapolate",), "Input key 'sigma_at_dft_extrapolate' is retired: there is no scissor extrapolation of Sigma(omega).  Remove the key."),
    (("occupation_window_threshold",), "Input key 'occupation_window_threshold' is retired: a band belongs to a Green's-function branch iff its weight (f, or 1 - f) has |w| >= 1e-5, 11.5 kBT for Fermi-Dirac (gw.efermi.band_in_occupation_window), the same support for the one-shot and every SC map.  Remove the key."),
    (("sigma_quadrature_cache_dir",), "Input key 'sigma_quadrature_cache_dir' is retired: no quadrature rule is stored across runs; every Sigma plan builds its rules cold (seconds) and reuses them only within the run.  Remove the key."),
    (("low_mem_bands",), "Input key 'low_mem_bands' is retired: ψ is always stored band-distributed (bands on one mesh axis, centroids on the other), and each band contraction gathers its band panels in as few chunks as memory_per_device_gb allows (docs/architecture/memory-model.md, ψ carriers).  Remove the key."),
    (("r_chunk_size", "gflat_chunk_size"), "Input key '{key}' is retired with the r-tile ζ fit; every ζ channel runs route G, whose planner sizes its own batches from memory_per_device_gb.  Remove the key."),
    (("strict_keys",), "Input key 'strict_keys' is retired; remove it (unknown deck keys are always refused)."),
)


def _raise_for_retired_table(section, table):
    for keys, template in table:
        for key in keys:
            val = section.get(key, fallback=None)
            if val is not None:
                raise ValueError(template.format(key=key, val=val))


def _report_early_retired_keys(section):
    """Produce the early retired-key findings after dedicated refusals."""
    import warnings
    for group_keys, template in _EARLY_RETIRED_GROUPS:
        named = [k for k in group_keys if section.get(k, fallback=None) is not None]
        if named:
            raise ValueError(template.format(names=", ".join(named)))
    if section.get("use_shipped_minimax_tables", fallback=None) is not None:
        raise ValueError(
            "Input key 'use_shipped_minimax_tables' is no longer supported, and neither is its replacement 'regenerate_minimax_tables': "
            "there are no shipped minimax tables on the production path any more.  Every screening rule is computed in process at run time and certified there.  Remove the key.")
    retired = []
    for keys, msg_tpl, note in _EARLY_RETIRED_WARNINGS:
        for key in keys:
            if section.get(key, fallback=None) is not None:
                warnings.warn(msg_tpl.format(key=key), DeprecationWarning, stacklevel=2)
                retired.append((key, note))
    _raise_for_retired_table(section, _EARLY_RETIRED_ERRORS)
    return retired


def _report_remaining_retired_keys(end, filename, lines, retired, section, start):
    """Report the remaining retired-key rules and their located provenance."""
    import warnings
    _raise_for_retired_table(section, _REMAINING_RETIRED_ERRORS)
    acc = section.get("sigma_omega_accumulation", fallback=None)
    if acc is not None:
        if acc.strip().strip('"\'').lower() == "kij_stream":
            raise ValueError("sigma_omega_accumulation = kij_stream was REMOVED; host-tile accumulation is the only mode and the end-of-stage dynamic Sigma cube is always sharded")
        warnings.warn("Input key 'sigma_omega_accumulation' is no longer supported and will be ignored (host-tile accumulation is the only mode).  Remove it from your input file.", DeprecationWarning, stacklevel=2)
        retired.append(("sigma_omega_accumulation", "IGNORED — host-tile accumulation is the only mode"))
    for key, repl in (("self_consistent", "qp_solver = self_consistent"), ("sigma_at_dft_energies", "qp_solver = one_shot_dft (the default)")):
        if section.get(key, fallback=None) is not None:
            warnings.warn(f"Input key '{key}' is deprecated; it is honored via ``qp_solver = auto`` resolution.  Set '{repl}' instead.", DeprecationWarning, stacklevel=2)
            retired.append((key, f"deprecated but still HONORED via 'qp_solver = auto' resolution; set '{repl}' instead"))
    if retired:
        _print_deck_report(
            f"read_lorrax_input: {len(retired)} retired deck key(s) in {filename}:\n"
            + "\n".join(f"    {k} ({_deck_key_line(lines, start, end, k)}): {note}" for k, note in retired))


def _refuse_unknown_input_keys(
        end, filename, lines, section, start):
    """Refuse unrecognized keys with their original line locations."""
    _known = ({k.lower() for k in _DEFAULTS}
              | {k.lower() for k in _LEGACY_DECK_KEYS})
    unknown = [k for k in section if k.lower() not in _known]
    if unknown:
        located = [f"{key} ({_deck_key_line(lines, start, end, key)})"
                   for key in unknown]
        raise ValueError(
            f"read_lorrax_input: {len(unknown)} unrecognized deck "
            f"key(s) in {filename}:\n"
            + "\n".join(
                f"    {loc}: not a recognized deck key"
                for loc in located))


def _parse_input_kpoints(
        kp_idx, lines, params):
    """Add the optional QE band-path segments to the parameter dictionary."""
    if kp_idx is not None:
        j = kp_idx + 1
        try:
            nseg = int(lines[j].strip().split()[0])
        except Exception:
            nseg = 0
        segments = []
        for k in range(nseg):
            row_idx = j + 1 + k
            if row_idx >= len(lines):
                break
            row_full = lines[row_idx].rstrip('\n')
            label = None
            for marker in ('#', '!', ';'):
                if marker in row_full:
                    label = row_full.split(marker, 1)[1].strip() or None
                    row_full = row_full.split(marker, 1)[0]
                    break
            row = row_full.strip()
            if not row:
                continue
            parts = row.split()
            if len(parts) < 3:
                continue
            segments.append({
                "k": [float(parts[0]), float(parts[1]), float(parts[2])],
                "n": int(parts[3]) if len(parts) >= 4 else 1,
                "label": label,
            })
        if segments:
            params["kpoints_crystal_b"] = {"segments": segments}


def _require_sys_dim(params, filename) -> None:
    """Refuse a deck that does not state ``sys_dim``; there is no default.

    The Coulomb truncation is a property of the cell (vacuum along c or not)
    that no deck key can be inferred from, and a slab default silently gave a
    bulk deck the wrong V_q, W and Hartree.
    """
    if params.get("sys_dim") is None:
        raise ValueError(
            f"GATE sys_dim_required: {filename} does not set sys_dim.\n"
            "  want: sys_dim = 3 for bulk, 2 for a slab with vacuum along c\n"
            "  why:  it selects the GW V_q/W and beyond-DFT transverse "
            "boundary; a wrong value gives wrong screening\n"
            "  DFT ionic/scalar Hartree terms follow authenticated QE XML, "
            "with this key as the legacy fallback when no XML binds\n"
            "  fix:  add sys_dim = 3 (bulk) or sys_dim = 2 (slab) to the "
            "[cohsex] section\n"
            "  doc:  docs/input_reference.md, sys_dim.")


def read_lorrax_input(filename: str) -> dict:
    """Produce typed deck values and resolved band counts; see docs/dev/gw_config_contracts.md."""
    with open(filename, 'r') as f:
        lines = f.readlines()
    (start, end, kp_idx, kp_end) = _locate_input_blocks(
        lines)
    if start is not None:
        (section, end) = _read_input_section(
            end, kp_end, kp_idx, lines, start, filename)
        # An old key or value spelling (runtime.renames) refuses first, naming
        # its new spelling, before any other check.
        from runtime.renames import refuse_old_deck_keys, refuse_old_deck_values
        refuse_old_deck_keys("gw", section)
        (retired) = _report_early_retired_keys(
            section)
        _report_remaining_retired_keys(
            end, filename, lines, retired, section, start)
        _refuse_unknown_input_keys(
            end, filename, lines, section, start)
        params = _parse_input_keys(section)
        refuse_old_deck_values("gw", params)
    else:
        params = dict(_DEFAULTS)
        params[_DECK_NAMED_KEYS] = frozenset()
    _require_sys_dim(params, filename)
    _resolve_tangential_inputs(params)
    _resolve_cd_inputs(params)
    params[_LINALG_RESOLUTION] = resolve_linalg(params)
    _counts = resolve_band_counts(params, deck_named=params[_DECK_NAMED_KEYS])
    params[_BAND_COUNTS] = _counts
    params["number_bands_chi"] = _counts.chi
    params["number_bands_sigma"] = _counts.sigma
    params["number_bands"] = _counts.isdf
    params["nband"] = _counts.isdf
    _parse_input_kpoints(
        kp_idx, lines, params)
    return params


# Backward-compatible alias
read_cohsex_input = read_lorrax_input


# ---------------------------------------------------------------------------
#  LorraxConfig
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
#  Sub-dataclasses (each frozen, attribute-accessed via ``config.<group>.X``)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FilePaths:
    """Output filenames + non-WFN inputs.  Resolved to absolute paths."""
    wfn_file: str
    centroids_file: str
    # Bispinor: optional three-current centroid file for μ_L=1,2,3.
    # ``None`` falls back to the scalar charge-only path (CC tile only).
    centroids_file_current: str | None
    kin_ion_file: str
    parallel_transport_file: str
    static_gauge_hall_file: str
    sigma_diag_file: str
    eqp0_file: str
    eqp1_file: str
    report_file: str
    sigma_omega_h5_file: str


def _normalize_placement(value):
    """Canonicalise ``mc_average_placement`` at deck-parse time; see docs/dev/gw_config_contracts.md."""
    from .head_channel import normalize_placement
    return normalize_placement(value)


BGW_METAL_Q0_TREATMENTS = ("exact", "bgw_q0shift")


def _normalize_bgw_metal_q0_treatment(value) -> str:
    mode = str(value or "exact").strip().lower()
    if mode not in BGW_METAL_Q0_TREATMENTS:
        raise ValueError(
            f"bgw_metal_q0_treatment = {value!r} is not recognised; expected "
            "'exact' or 'bgw_q0shift'.")
    return mode


def refuse_unsupported_bgw_metal_q0_treatment(config) -> None:
    """Refuse a BGW q0 bundle whose finite-q W channel is not consumed."""
    if not bool(config.head.uses_bgw_metal_q0shift):
        return
    mode = config.compute_mode
    if mode.is_pole_route:
        return
    raise ValueError(
        "GATE bgw_q0shift_requires_mpa: "
        "bgw_metal_q0_treatment = bgw_q0shift is refused with "
        f"compute_mode = {mode.value}.\n"
        f"  got:  bgw_metal_q0_treatment = bgw_q0shift, "
        f"compute_mode = {mode.value}\n"
        "  want: compute_mode = mpa\n"
        "  fix:  use compute_mode = mpa to consume the matching finite-q0 "
        "epsilon-inverse W head/wings, or set "
        "bgw_metal_q0_treatment = exact\n"
        "  why:  cohsex, gn_ppm, hl_ppm, and x_only do not consume the "
        "finite-q0 epsilon-inverse channel; allowing the key would pair "
        "BerkeleyGW's analytic-sphere v0 with a different W0\n"
        "  doc:  docs/input_reference.md '## Screening', "
        "bgw_metal_q0_treatment.")


# GW uses typed raw parents on band-distributed faces. Explicit dense Gij
# inputs refuse below.

#: How a reader should read an unmet envelope condition.  PHYSICS means the
#: quantity does not exist outside the condition; IMPLEMENTATION LIMIT means
#: it exists and nobody has written it.  Printed in every refusal, because
#: "the envelope refuses this" says nothing about whether the deck is wrong
#: or the tree is incomplete.
_ENV_PHYSICS = "PHYSICS"
_ENV_IMPL = "IMPLEMENTATION LIMIT"


#: Scalar q->0 head controls that the packed Gamma-cell completion does not
#: read.  ONE predicate instead of eight separately formatted conjuncts
#: (lane J section 3): the completion builds its own S/Y/Z from the
#: canonical qsgw response and performs its own bordered mini-BZ solve, so
#: accepting any of these would falsely claim they entered that algebra.
#: Rule 13 -- refuse rather than ignore.
_SCALAR_HEAD_OVERRIDES: tuple[tuple[str, object], ...] = (
    # BGW vcoul is a scalar parity diagnostic, not a certified four-current
    # kernel: applying it to CC only would make the finite-q packed photon
    # operator internally hybrid, and propagating it through TT needs a
    # canonical scalar sampler and its own photon certification.
    # Every probe returns None for "the deck left this alone" -- NOT False:
    # ``False`` is a value, and reading it as one is how a default deck came
    # to be refused for naming an override it never wrote.
    ("use_bgw_vcoul = true",
     lambda c: True if bool(c.head.use_bgw_vcoul) else None),
    ("wcoul0_source = {}", lambda c: (
        None if str(c.head.wcoul0_source).strip().lower() == "s_tensor"
        else c.head.wcoul0_source)),
    # eta does reach the analytic charge response, but no matching
    # broadening exists in the finite-q current response, so a nonzero eta
    # is an inconsistent charge-only prescription, not a knob.
    ("wcoul0_eta = {}", lambda c: (
        None if float(c.head.wcoul0_eta) == 0.0 else c.head.wcoul0_eta)),
    ("vhead = {}", lambda c: c.head.vhead),
    ("whead_0freq = {}", lambda c: c.head.whead_0freq),
    ("whead_imfreq = {}", lambda c: c.head.whead_imfreq),
    ("mc_average_placement = {}", lambda c: (
        None if str(c.head.mc_average_placement) == "off"
        else c.head.mc_average_placement)),
    ("mc_average_placement_vcoul = {}",
     lambda c: c.head.mc_average_placement_vcoul),
)


#: The compute modes the packed four-current operator serves.  ``cohsex`` is
#: the phase-1 static mode (the packed operator owns the WHOLE Sigma); the
#: two-point plasmon-pole pair is the phase-3 dynamic packed route, where the
#: CHARGE block is dynamic (the ordinary scalar Sigma_c on the same ISDF
#: W_00) and the fifteen current blocks are frozen at omega = 0.
#:
#: ``mpa`` is deliberately absent.  ``gw.screening.screening_requests_for``
#: returns NO independent static role for it (its shared double-parallel
#: frequency walk is not a set of role requests), so the bare-transverse
#: family's CC block of ``W_packed`` would have no owner, and no gate in the
#: phase-3 lane covers the fit-store plumbing.  It refuses by name rather
#: than being served the plasmon-pole branch's assembly.
PACKED_PHOTON_COMPUTE_MODES: tuple[ComputeMode, ...] = (
    ComputeMode.COHSEX,
    ComputeMode.GN_PPM,
    ComputeMode.HL_PPM,
)

def scalar_head_overrides_named(config) -> tuple[str, ...]:
    """Which scalar-head overrides this deck names, formatted for a message; see docs/dev/gw_config_contracts.md."""
    named = []
    for template, probe in _SCALAR_HEAD_OVERRIDES:
        value = probe(config)
        if value is None:
            continue
        named.append(template.format(value) if "{}" in template else template)
    return tuple(named)


def packed_static_envelope(config, *, screened: bool):
    """THE envelope of the packed static photon operator, as ONE table; see docs/dev/gw_config_contracts.md."""
    yield (config.compute_mode in PACKED_PHOTON_COMPUTE_MODES,
           f"compute_mode = {config.compute_mode.value}",
           "compute_mode in {"
           + ", ".join(m.value for m in PACKED_PHOTON_COMPUTE_MODES) + "}",
           _ENV_IMPL,
           "the photon response is built once at omega = 0: cohsex is the "
           "static packed mode; the two-point plasmon-pole pair is the DYNAMIC "
           "packed route (W_00(omega) on the charge block, the fifteen current "
           "blocks frozen at omega = 0); mpa has no independent static-role W, "
           "so its CC block would have no owner and it refuses by name", None)
    yield (config.qp_solver is QPSolver.ONE_SHOT_DFT,
           f"qp_solver = {config.qp_solver.value}",
           "qp_solver = one_shot_dft", _ENV_IMPL,
           "no self-consistent map exists for the packed 4x4 operator", None)
    yield (config.screening.diagrams is ScreeningDiagrams.W_RPA,
           f"screening_diagrams = {config.screening.diagrams.value}",
           "screening_diagrams = w_rpa", _ENV_IMPL,
           "the ladder/resolvent facade has no packed four-current operand",
           None)
    if not screened:
        # The bare route builds no packed Dyson solve (chi_TT = chi_CT = 0),
        # so no backend dial may choose it: under either `linalg` value an
        # in-envelope deck takes this one Sigma^B route (owner 2026-09-24).
        return
    _overrides = scalar_head_overrides_named(config)
    yield (not _overrides, ", ".join(_overrides),
           "no scalar q->0 head override named", _ENV_IMPL,
           "the coupled photon path builds its own direct S/Y/Z from the "
           "canonical qsgw response and performs its own bordered mini-BZ "
           "solve; scalar HeadResolver source/override controls never enter "
           "that algebra, so accepting one would claim it did", None)


def packed_bare_transverse_route(config) -> tuple[bool, str]:
    """Is the bare-transverse family served by the packed photon path?; see docs/dev/gw_config_contracts.md."""
    mode = coerce_bispinor_gw_mode(getattr(
        config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    if mode is not BispinorGWMode.BARE_TRANSVERSE:
        return False, f"bispinor_gw = {mode.value} is not bare_transverse"
    # SHORT-CIRCUIT before the table below: its rows format their own ``got``
    # strings eagerly, and a scalar deck must not have ``compute_mode`` (a
    # resolving property that can itself refuse) touched by this predicate.
    if not bool(config.bispinor):
        return False, "bispinor = false (no transverse channels to pack)"
    if int(config.sys_dim) != 2:
        # Not in the shared table: the screened mode refuses a bulk deck
        # only under head_correction = full, and one row cannot say both.
        return False, (f"sys_dim = {config.sys_dim} "
                       "(the packed bare route wants sys_dim = 2)")
    for accepted, got, want, _klass, _why, _derived in packed_static_envelope(
            config, screened=False):
        if not accepted:
            return False, f"{got} (the packed bare route wants {want})"
    if config.compute_mode is ComputeMode.COHSEX:
        return True, "bispinor slab one-shot static COHSEX"
    return True, (
        f"bispinor slab one-shot {config.compute_mode.value} -- the DYNAMIC "
        "packed route: W_00(omega) on the charge block, the fifteen current "
        "blocks frozen at omega = 0")


def packed_photon_screens_current(config) -> bool:
    """Whether the packed response builds and screens the current blocks; see docs/dev/gw_config_contracts.md."""
    mode = coerce_bispinor_gw_mode(getattr(
        config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    return mode is BispinorGWMode.FULL_STATIC_COHSEX


def uses_static_photon_response(config) -> bool:
    """Whether screening and Sigma use the packed 4x4 photon response; see docs/dev/gw_config_contracts.md."""
    mode = coerce_bispinor_gw_mode(getattr(
        config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    if mode is BispinorGWMode.FULL_STATIC_COHSEX:
        return True
    return packed_bare_transverse_route(config)[0]


def packed_photon_replaces_charge_sigma(config) -> bool:
    """Does the packed operator own the WHOLE Sigma, charge channel included?; see docs/dev/gw_config_contracts.md."""
    return (uses_static_photon_response(config)
            and config.compute_mode is ComputeMode.COHSEX)


def uses_dynamic_packed_photon_route(config) -> bool:
    """The packed four-current operator on a frequency-dependent Sigma; see docs/dev/gw_config_contracts.md."""
    return (uses_static_photon_response(config)
            and config.compute_mode.ppm_model is not None)


def uses_coupled_photon_head(config) -> bool:
    """Whether the packed photon response runs its Gamma-cell completion; see docs/dev/gw_config_contracts.md."""
    return (uses_static_photon_response(config)
            and config.head.correction is HeadCorrection.FULL)


def uses_full_bispinor_tangential(config) -> bool:
    """Select the CC/CT/TC/TT frequency-dependent photon sector bank."""
    return (bool(config.bispinor)
            and config.compute_mode.is_pole_route
            and config.sigma.w_model == "tangential"
            and config.screening.diagrams is ScreeningDiagrams.W_RPA
            and coerce_bispinor_gw_mode(config.bispinor_gw)
                is BispinorGWMode.FULL_TANGENTIAL)


def uses_bare_transverse_tangential(config) -> bool:
    """Select screened four-spinor CC and bare transverse exchange."""
    return (bool(config.bispinor)
            and config.compute_mode.is_pole_route
            and config.sigma.w_model == "tangential"
            and config.screening.diagrams is ScreeningDiagrams.W_RPA
            and coerce_bispinor_gw_mode(config.bispinor_gw)
                is BispinorGWMode.BARE_TRANSVERSE)


def uses_bare_tt_gamma_head(config) -> bool:
    """Insert the bare transverse Gamma average into bare-TT V tiles."""
    hybrid = (uses_bare_transverse_tangential(config)
              and config.head.correction is not HeadCorrection.OFF)
    incumbent_ppm = (bool(config.bispinor)
                     and config.compute_mode.ppm_model is not None
                     and coerce_bispinor_gw_mode(config.bispinor_gw)
                         is BispinorGWMode.BARE_TRANSVERSE
                     and config.head.correction is HeadCorrection.FULL
                     and int(config.sys_dim) in (2, 3)
                     and not uses_static_photon_response(config))
    bare_x = (bool(config.bispinor)
              and config.compute_mode is ComputeMode.X_ONLY
              and coerce_bispinor_gw_mode(config.bispinor_gw)
                  is BispinorGWMode.BARE_TRANSVERSE
              and config.head.correction is HeadCorrection.FULL
              and int(config.sys_dim) in (2, 3))
    return hybrid or incumbent_ppm or bare_x


def uses_direct_bispinor_tangential_head(config) -> bool:
    """First-order direct Γ completion of the ordered four-current bank.

    On ``bispinor_gw = full_tangential`` the head (``head_correction =
    full``) is this direct sector head: no local-field fold exists for the
    four-current bank, and the run record says so
    (:func:`incumbent_bispinor_head_record`).
    """
    return (uses_full_bispinor_tangential(config)
            and config.head.correction is HeadCorrection.FULL)


def folds_scalar_head(config) -> bool:
    """The head is the scalar charge head folded once through W(Γ).

    ``head_correction = full`` on every route but the four-current sector
    bank, whose head is its direct sector head
    (:func:`uses_direct_bispinor_tangential_head`).
    """
    return (config.head.correction is HeadCorrection.FULL
            and not uses_full_bispinor_tangential(config))


def incumbent_bispinor_head_record(config) -> tuple[str, str]:
    """``(banner, run_record_line)`` for a bispinor deck on the INCUMBENT route; see docs/dev/gw_config_contracts.md."""
    if config.head.correction is HeadCorrection.OFF:
        return (
            "\n  ==========================================================\n"
            "  WARNING -- DEBUG: Gamma-cell head disabled by\n"
            "  head_correction=off on the INCUMBENT bispinor route.\n"
            "  No scalar <v>/W_h band-diagonal head and no transverse\n"
            "  q=Gamma head.  This is a brute-force k-grid convergence /\n"
            "  debugging setting, NOT a production calculation\n"
            "  (owner ruling 2026-09-01, docs/architecture/decisions.md).\n"
            "  ==========================================================\n",
            "DEBUG: no Gamma-cell head at all (head_correction=off on the "
            "incumbent route); NOT a production calculation")
    if uses_direct_bispinor_tangential_head(config):
        return "", ("first-order direct CC/CT/TC/TT Gamma-cell head "
                    "in ordered tangential sectors (bulk: screened "
                    "sphere; slab: exact Wigner-Seitz polygon); FD metal "
                    "Drude; no local-field fold on the four-current bank; "
                    "spatial current uses the dipole-velocity approximation")
    if uses_bare_transverse_tangential(config):
        return "", ("frequency-dependent scalar CC Gamma head on the "
                    "four-spinor charge basis, local fields folded once "
                    "through W(Gamma); bare transverse Gamma exchange")
    if (config.compute_mode is ComputeMode.X_ONLY
            and uses_bare_tt_gamma_head(config)):
        return "", ("bare charge and TT Gamma-cell averages in V; "
                    "no screened W")
    if uses_bare_tt_gamma_head(config):
        return "", ("scalar band-diagonal charge head and bare TT "
                    "Gamma-cell average in V; screened dynamic TT head absent")
    # Other incumbent modes have only the scalar band-diagonal charge head.
    return (
        "",
        "scalar band-diagonal charge head only (gw.head_correction "
        "StaticHeadTerms); NO transverse q=Gamma head on the incumbent "
        "route -- the packed Gamma-cell completion is the only producer of "
        "<D_TT> and this deck is outside its envelope")


def warn_headless_tangential_self_consistency(config, print_fn=print) -> None:
    """Allow tangential SC with the head off, with the measured risk recorded.

    MEASURED, 2026-09-11 (AUNION, claim 2189).  ``sigma_w_model =
    tangential`` with ``qp_solver = self_consistent`` and
    ``head_correction = off`` completes map 0 and then dies inside map 1 on
    ``GATE tangential_gram_valid`` at q=0 -- the parent where the head
    correction acts.  Three independent sources were measured on the same
    Si deck and all three fail: the SC quadrature branch alone
    (Gram min/max -2.294e-07), the seven-lane union (-2.012e-07), and
    base+ARETAIN; the gate is -1e-07.  The SAME union tip runs the SAME
    material past map 1 and map 2 with ``head_correction = full``
    (job 58216796), so this is a property of the deck, not of the source.

    OWNER POLICY, 2026-09-18.  Head off is allowed for tangential
    self-consistency as a brute-grid/development mode.  The dense-k limit
    is the intended convergence limit, so the former parse-time refusal is
    retired and the measured failure is retained here as a warning instead.
    This does not loosen the Gram gate: a headless run may still refuse
    numerically at ``GATE tangential_gram_valid``, and the signed Gamma
    head remains the production path for ordered stores.

    SCOPED TO SELF-CONSISTENCY ON PURPOSE.  A headless tangential
    ONE-SHOT run is not covered by this evidence and is not refused here;
    it remains a legitimate debug run.
    """
    if (getattr(config.sigma, "w_model", "mpa") != "tangential"
            or config.qp_solver is not QPSolver.SELF_CONSISTENT
            or config.head.correction is not HeadCorrection.OFF):
        return
    print_fn(
        "  [config warning] tangential SC with head_correction = off is "
        "allowed as a brute-grid/development mode (owner policy 2026-09-18). "
        "The scalar route has measured a map-1 q = 0 Gram failure "
        "(GATE tangential_gram_valid, -2.29e-07/-2.01e-07 against -1e-07); "
        "the Gram gate is unchanged and the run may still refuse "
        "numerically.  The dense-k limit is the intended convergence limit; "
        "the signed Gamma head remains the production path for ordered "
        "stores.  See docs/input_reference.md and "
        "docs/architecture/decisions.md (2026-09-18).")


def refuse_unsupported_bispinor_gw(config) -> None:
    """Validate four-current modes and require live direct fields for QSGW; see docs/dev/gw_config_contracts.md."""
    mode = coerce_bispinor_gw_mode(
        getattr(config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    if (config.compute_mode is ComputeMode.X_ONLY
            and uses_bare_tt_gamma_head(config) and bool(config.restart)):
        raise ValueError(
            "GATE bare_tt_gamma_restart_unstamped: bare bispinor exchange "
            "needs a fresh V with its TT Gamma-cell average; restart V "
            "does not stamp that choice. Set restart=false.")
    if (config.compute_mode.ppm_model is not None
            and uses_bare_tt_gamma_head(config) and bool(config.restart)):
        raise ValueError(
            "GATE bare_tt_gamma_restart_unstamped: GN/HL-PPM bare "
            "transverse exchange needs a fresh V with its TT Gamma-cell "
            "average; restart V does not stamp that choice. Set restart=false.")
    if (bool(config.bispinor)
            and config.qp_solver is QPSolver.SELF_CONSISTENT
            and not bool(config.density_self_consistent)):
        raise ValueError(
            "GATE bispinor_self_consistency_requires_live_four_current: "
            "a frozen direct field is inconsistent with bispinor QSGW.\n"
            f"  got:  qp_solver = {config.qp_solver.value}, "
            f"density_self_consistent = {bool(config.density_self_consistent)}\n"
            "  want: density_self_consistent = true (or "
            "qp_solver = one_shot_dft)\n"
            "  why:  QSGW changes the occupied orbitals, so both scalar "
            "charge and signed Dirac current must be rebuilt on every map; "
            "freezing the DFT direct field mixes two orbital states\n"
            "  doc:  docs/input_reference.md, density_self_consistent.")
    if mode is BispinorGWMode.BARE_TRANSVERSE:
        return
    if mode is BispinorGWMode.FULL_TANGENTIAL:
        if not uses_full_bispinor_tangential(config):
            raise ValueError(
                "GATE full_tangential_envelope: bispinor_gw=full_tangential "
                "requires bispinor=true, compute_mode=tangential, "
                "and screening_diagrams=w_rpa")
        if (config.qp_solver is QPSolver.SELF_CONSISTENT
                and config.sc.head_update not in PHOTON_DIRECT_HEAD_UPDATES):
            raise ValueError(
                "GATE full_tangential_head_update: the four-current direct "
                "Gamma head has three SC modes.\n"
                f"  got:  sc_head_update = {config.sc.head_update}\n"
                "  want: parallel_transport (the map's QSGW velocity "
                "v_DFT + D_k DeltaH from the links), dft_velocity (the "
                "QP-rotated dipole velocity) or off (the DFT head, rebuilt "
                "at each map's frequencies)\n"
                "  why:  the interband-commutator velocity is defined only "
                "across a gap and has no four-current consumer\n"
                "  doc:  docs/architecture/four_current_wiring.md, "
                "'Self-consistency and restart'.")
        return
    if not bool(config.bispinor):
        raise ValueError(
            "GATE bispinor_gw_requires_bispinor: a four-current screening "
            "mode needs four-spinor wavefunctions.\n"
            f"  got:  bispinor_gw = {mode.value}, bispinor = false\n"
            "  want: bispinor = true, or bispinor_gw = bare_transverse "
            "left at its inert scalar default\n"
            "  why:  bispinor_gw selects the screening model; it cannot "
            "implicitly change the WFN representation named by bispinor\n"
            "  doc:  docs/input_reference.md, bispinor_gw.")
    # The one packed static mode.  The Gamma-cell completion is part of the
    # calculation (owner ruling 2026-09-01, docs/architecture/decisions.md):
    # ``full`` runs it and ``off`` is the announced DEBUG skip.
    if config.head.correction is HeadCorrection.FULL and int(config.sys_dim) != 2:
        raise ValueError(
            "GATE static_bispinor_photon_head_slab_only: the packed static "
            "photon Gamma-cell completion is derived for a slab.\n"
            f"  got:  bispinor_gw = {mode.value}, head_correction = full, "
            f"sys_dim = {config.sys_dim}\n"
            "  want: sys_dim = 2\n"
            "  why:  the completion solves the coupled 4x4 Lorentz Dyson "
            "equation at every point of an exact in-plane Wigner-Seitz "
            "cubature (vcoul.slab_minibz_photon_cubature) before averaging; "
            "a bulk analytic-sphere completion cannot be added after that "
            "nonlinear solve and has no derived integrator yet.\n"
            "  fix:  set sys_dim = 2, or head_correction = off for a "
            "DEBUG headless body (not a production calculation)\n"
            "  doc:  docs/input_reference.md, bispinor_gw.")
    for accepted, got, want, klass, why, _derived in packed_static_envelope(
            config, screened=True):
        if accepted:
            continue
        raise ValueError(
            "GATE static_bispinor_photon_envelope: "
            f"bispinor_gw = {mode.value} is refused with {got}.\n"
            f"  got:  {got}\n"
            f"  want: {want}\n"
            f"  why:  {klass}.  {why}.\n"
            "  note: the packed-photon mode is a deliberately narrow "
            "full-BZ, one-shot insulating static calculation whose "
            "Gamma-cell completion carries the charge CC q^2 head, the "
            "charge wings and the optional Hall CT/TC term; the current "
            "q^2/contact/complement terms are omitted by model.\n"
            "  doc:  docs/input_reference.md, bispinor_gw.")


#: The deck keys of the transverse terms (``bispinor_transverse_*``).
BISPINOR_TRANSVERSE_KEYS = (
    "bispinor_transverse_hartree",
    "bispinor_transverse_exchange",
    "bispinor_transverse_exchange_skip_bands",
    "bispinor_semicore_fold",
)


def bispinor_semicore_treatment(config) -> str:
    """How this run treats the closed semicore shells in the transverse exchange.

    ``none``, ``excluded_bands:N`` (global bands [0, N) out of Sigma^B's
    occupied sum), ``fold`` (the deck declares a semicore fold in its
    one-body file), or both joined by ``+``.  Later treatments (named shells,
    a nonlocal-velocity vertex) add their own token here, beside
    ``gw.sigma_x_bispinor.transverse_exchange_occupations``.
    """
    parts = []
    skip = int(config.bispinor_transverse_exchange_skip_bands)
    if skip:
        parts.append(f"excluded_bands:{skip}")
    if bool(config.bispinor_semicore_fold):
        parts.append("fold")
    return "+".join(parts) or "none"


def bispinor_transverse_terms_stamp(config) -> str | None:
    """The transverse terms this run computes, as one stamp line.

    ``None`` on a two-component run.  On a bispinor run the line is written
    whatever the deck named: run provenance ``bispinor_transverse_terms``
    (every text output header and a ``sigma_mnk.h5`` attribute), the SC
    checkpoint identity and the run report, so every output records which
    transverse terms and which semicore treatment produced it, e.g.
    ``hartree=on; exchange=on; semicore=excluded_bands:8``.
    """
    if not bool(getattr(config, "bispinor", False)):
        return None
    on = lambda flag: "on" if bool(flag) else "off"
    return (f"hartree={on(config.bispinor_transverse_hartree)}; "
            f"exchange={on(config.bispinor_transverse_exchange)}; "
            f"semicore={bispinor_semicore_treatment(config)}")


def refuse_unsupported_bispinor_transverse_terms(config) -> None:
    """Refuse a ``bispinor_transverse_*`` key where it cannot act.

    The direct-field key acts in
    ``psp.dft_operators.transverse_potential_from_current``, the one producer
    of <m|alpha.A[J]|n> for the one-shot and the SC rebuild, so it needs
    ``bispinor = true`` only.  The two exchange keys act in
    ``gw.sigma_x_bispinor`` only: on ``bispinor_gw = full_tangential`` and
    on the packed photon routes the transverse exchange is another object,
    and a run stamped ``exchange=off`` there would still carry it.  The
    upper bound of the band count (below the occupied count, on a gap) is
    checked where the bands exist (:func:`gw.gw_init.transverse_exchange_skip_bands`).
    """
    named = frozenset(getattr(config, "raw_input_keys", ()) or ())
    given = [k for k in BISPINOR_TRANSVERSE_KEYS if k in named]
    if given and not bool(config.bispinor):
        raise ValueError(
            "GATE bispinor_transverse_terms_route: a transverse-term key is "
            "set on a two-component run.\n"
            f"  got:  {', '.join(given)}, bispinor = false\n"
            "  want: bispinor = true, or the keys left out\n"
            "  why:  a two-component run has no transverse terms to switch\n"
            "  doc:  docs/input_reference.md, bispinor_transverse_hartree.")
    skip = int(config.bispinor_transverse_exchange_skip_bands)
    if skip < 0:
        raise ValueError(
            "GATE bispinor_transverse_exchange_skip_bands: a band count.\n"
            f"  got:  bispinor_transverse_exchange_skip_bands = {skip}\n"
            "  want: an integer >= 0 (0 keeps every occupied band)\n"
            "  why:  it counts bands from the bottom of the Sigma window")
    exchange_changed = (not bool(config.bispinor_transverse_exchange)) or skip > 0
    if not (exchange_changed and bool(config.bispinor)):
        return
    mode = coerce_bispinor_gw_mode(config.bispinor_gw)
    packed = uses_static_photon_response(config)
    if mode is not BispinorGWMode.BARE_TRANSVERSE or packed:
        raise ValueError(
            "GATE bispinor_transverse_exchange_route: a transverse-exchange "
            "key is set on a route whose transverse exchange it does not "
            "reach.\n"
            "  got:  bispinor_transverse_exchange = "
            f"{str(bool(config.bispinor_transverse_exchange)).lower()}, "
            f"bispinor_transverse_exchange_skip_bands = {skip}; "
            f"bispinor_gw = {mode.value}, packed photon route = {bool(packed)}\n"
            "  want: bispinor_gw = bare_transverse off the packed photon "
            "route (compute_mode = tangential, x_only, or a bulk "
            "plasmon-pole run)\n"
            "  why:  only gw.sigma_x_bispinor reads the keys; elsewhere the "
            "run would be labelled without the term and still carry it\n"
            "  doc:  docs/input_reference.md, bispinor_transverse_exchange.")


def refuse_explicit_gij(Gij) -> None:
    """Require diagonal occupation data for the parent Green contraction."""
    if Gij is None:
        return
    raise ValueError(
        "GATE explicit_gij_unported: an explicit Gij operand is refused.\n"
        "  got:  Gij is not None (explicit dense band-space occupation "
        "projector)\n"
        "  want: Gij = None\n"
        "  fix:  use occupation_state for diagonal band weights\n"
        "  why:  parent Green contractions consume diagonal occupation "
        "weights; a dense band-space occupation projector is not supported\n"
        "  doc:  docs/architecture/memory-model.md, ψ carriers.")


def _parse_bgw_metal_q0_vector(value) -> tuple[float, float, float]:
    """Parse one reduced-coordinate q0 vector without guessing its units."""
    raw = str(value or "").replace(",", " ").split()
    if len(raw) != 3:
        raise ValueError(
            "bgw_metal_q0_vector must contain exactly three reduced "
            f"reciprocal coordinates; got {value!r}.")
    try:
        q0 = tuple(float(component) for component in raw)
    except ValueError as exc:
        raise ValueError(
            "bgw_metal_q0_vector must contain three finite numbers; "
            f"got {value!r}.") from exc
    if not all(np.isfinite(component) for component in q0):
        raise ValueError(
            "bgw_metal_q0_vector must contain three finite numbers; "
            f"got {value!r}.")
    if max(abs(component) for component in q0) <= 1.0e-14:
        raise ValueError(
            "bgw_metal_q0_vector must be nonzero: BerkeleyGW's metallic "
            "epsilon q0 sample is a shifted grid point.")
    return q0


@dataclass(frozen=True)
class HeadConfig:
    """q→0 Coulomb-head sources, BGW vcoul override, bare-cutoff knobs; see docs/dev/gw_config_contracts.md."""
    correction: HeadCorrection    # full | off
    dense_file: str               # dense-k sum set dipole.h5; "" = the GW mesh
    drude_gamma0_ev: float        # metal Drude Fermi-liquid rate scale gamma0 (0 = undamped)
    drude_gamma_width_ev: float   # its crossover Gamma (> 0)
    wcoul0_source: str            # "s_tensor" | "epshead"
    wcoul0_eta: float
    vhead: float | None           # explicit override v_h[ω=0]
    whead_0freq: float | None     # explicit override W_h[ω=0]
    whead_imfreq: float | None    # explicit override W_h[iω_p]
    mc_average_vcoul_body: bool
    bgw_metal_q0_treatment: str   # "exact" | "bgw_q0shift"
    bgw_metal_q0_vector: tuple[float, float, float]
    mc_average_placement: str      # "off" (default) | "bgw" | "schur_avg"
    mc_average_placement_vcoul: str | None   # BGW vcoul dump for byte-sourced <v>
    head_minibz_average: bool      # per-Q mini-BZ head cell-average (default off)
    bare_coulomb_cutoff: float | None
    zeta_cutoff: float | None
    use_bgw_vcoul: bool
    bgw_vcoul_file: str | None
    bgw_vcoul_sym_wfn: str | None

    @property
    def uses_bgw_metal_q0shift(self) -> bool:
        return self.bgw_metal_q0_treatment == "bgw_q0shift"

    @property
    def analytic_q0_sphere(self) -> bool:
        """Whether the q=0 bare head uses the analytic-sphere split."""
        return self.head_minibz_average or self.uses_bgw_metal_q0shift


@dataclass(frozen=True)
class ScreeningConfig:
    """χ₀ / W screening: method choice + minimax-quadrature knobs; see docs/dev/gw_config_contracts.md."""
    method: str                   # "minimax" -- the only supported value
    occ_broadening_ev: float      # BGW MP1 width; 0 keeps step occupations
    minimax_target_error: float
    minimax_max_nodes: int
    diagrams: ScreeningDiagrams = ScreeningDiagrams.W_RPA
    # w_bse / w_rpa_resolvent only (both reach the ladder facade) —
    # ``bse.w_ladder.compute_wc_qwedge``'s public ``probe_chunk`` memory
    # knob, threaded through the facade (``gw.screening_bse._ladder_wedge``,
    # which does not branch on ``include_w``). 0 = bounded automatic tile.
    # Deck key: ``ladder_probe_chunk``.
    ladder_probe_chunk: int = 0
    # WHERE W COMES FROM: "compute" (chi0 + Dyson, every deck) or
    # "bgw_epsmat" (BerkeleyGW's epsilon projected into the restart file
    # by gw.epsmat_cli mode = project).  Deck key: screening_source.
    source: str = "compute"
    # EMPTY-BAND-FREE COMPLETION: "off" (every existing deck), "chebyshev"
    # or "sternheimer" (the inner chi_H backend).  Deck key:
    # screening_high_band; consumer gw.screening_sternheimer.  The cross-key
    # family is refused by :func:`refuse_unsupported_high_band`.
    high_band: str = "off"
    # Relative residual target (outer screened solve and inner action),
    # ISDF columns per outer block (0 = all), and the explicit caps.
    high_band_tol: float = 1e-8
    high_band_field_block: int = 0
    high_band_outer_max_iter: int = 200
    high_band_inner_max_iter: int = 2000
    high_band_max_degree: int = 5000
    # compressed backend: interpolation points per centroid (N_xi / N_mu).
    high_band_xi_per_mu: float = 4.0
    # compressed backend: Galerkin blocks (2 = span{F, KF}; 1 = span{F}).
    high_band_galerkin_blocks: int = 2
    # one-block pass-1 route: Gram moments | vector recurrence
    high_band_cheb_route: str = "moments"
    # Spectral route of the high-band kernels (chebyshev = production; dense /
    # auto = validation oracles on tiny cells) and the auto threshold on
    # nspinor*ngkmax (gw.high_band_response.spectral_backend).
    high_band_spectral: str = "chebyshev"
    high_band_dense_max_dim: int = 8000
    # Chebyshev-route H-apply precision (fp64 | fp32) and the kernel/Laplace
    # tolerance of the compressed and Sigma-tail kernels (0 = their defaults).
    high_band_h_precision: str = "fp64"
    high_band_kernel_rtol: float = 0.0
    # a-posteriori Chebyshev stop: window of measured moments (0 = a-priori degree)
    high_band_cheb_adaptive: int = 0
    # The QE .save of the WFN's Hamiltonian and its pseudopotentials ("" =
    # the .save); deck-relative paths resolve against config.input_dir.
    high_band_qe_save: str = ""
    high_band_pseudo_dir: str = ""

    def __post_init__(self):
        if self.occ_broadening_ev < 0.0:
            raise ValueError("occ_broadening must be >= 0 eV.")
        if self.high_band not in SCREENING_HIGH_BAND_BACKENDS:
            raise ValueError(
                f"GATE screening_high_band_value: got screening_high_band = "
                f"{self.high_band!r}; want one of {SCREENING_HIGH_BAND_BACKENDS}; "
                f"why: the value names the inner response backend of the "
                f"empty-band-free completion, and a misspelling must not "
                f"silently run the finite-band W; fix: set one of them")
        if self.high_band_spectral not in ("auto", "dense", "chebyshev"):
            raise ValueError(
                f"GATE high_band_spectral_value: got high_band_spectral = "
                f"{self.high_band_spectral!r}; want auto | dense | chebyshev; fix: "
                f"set one of them")
        if self.high_band_h_precision not in ("fp64", "fp32"):
            raise ValueError(
                f"GATE high_band_h_precision_value: got high_band_h_precision = "
                f"{self.high_band_h_precision!r}; want fp64 | fp32")
        if not 0.0 <= float(self.high_band_kernel_rtol) < 1.0:
            raise ValueError(
                f"GATE high_band_kernel_rtol_range: got high_band_kernel_rtol = "
                f"{self.high_band_kernel_rtol}; want 0 (consumer defaults) or 0 < rtol < 1")
        if int(self.high_band_dense_max_dim) < 1:
            raise ValueError(
                f"GATE high_band_dense_max_dim_range: got high_band_dense_max_dim = "
                f"{self.high_band_dense_max_dim}; want >= 1 (nspinor*ngkmax)")
        if not float(self.high_band_xi_per_mu) > 0.0:
            raise ValueError(
                f"GATE high_band_xi_per_mu_range: got high_band_xi_per_mu = "
                f"{self.high_band_xi_per_mu}; want > 0 (N_xi / N_mu)")
        if int(self.high_band_cheb_adaptive) < 0:
            raise ValueError(
                f"GATE high_band_cheb_adaptive_range: got high_band_cheb_adaptive = "
                f"{self.high_band_cheb_adaptive}; want 0 (off) or a window W >= 1")
        if self.high_band_cheb_route not in ("moments", "vectors"):
            raise ValueError(
                f"GATE high_band_cheb_route_value: got high_band_cheb_route = "
                f"{self.high_band_cheb_route!r}; want moments | vectors")
        if int(self.high_band_galerkin_blocks) not in (1, 2):
            raise ValueError(
                f"GATE high_band_galerkin_blocks_value: got high_band_galerkin_blocks = "
                f"{self.high_band_galerkin_blocks}; want 1 (span F) or 2 (span F, KF)")
        if not 0.0 < float(self.high_band_tol) < 1.0:
            raise ValueError(
                f"GATE high_band_tol_range: got high_band_tol = "
                f"{self.high_band_tol}; want 0 < tol < 1 (a relative residual)")
        for _name in ("high_band_field_block",):
            if int(getattr(self, _name)) < 0:
                raise ValueError(
                    f"GATE {_name}_range: got {_name} = "
                    f"{getattr(self, _name)}; want >= 0 (0 = all fields of a q "
                    f"in one chi_H pass)")
        for _name in ("high_band_outer_max_iter", "high_band_inner_max_iter",
                      "high_band_max_degree"):
            if int(getattr(self, _name)) < 1:
                raise ValueError(
                    f"GATE {_name}_range: got {_name} = "
                    f"{getattr(self, _name)}; want >= 1 (an explicit cap)")
        if int(self.high_band_max_degree) > HIGH_BAND_PLANNER_DEGREE_LIMIT:
            raise ValueError(
                f"GATE high_band_max_degree_range: got high_band_max_degree = "
                f"{self.high_band_max_degree}; want <= "
                f"{HIGH_BAND_PLANNER_DEGREE_LIMIT}; why: "
                f"gw.high_band_response.apply_chi_high plans with that limit, so "
                f"a larger cap would be refused there without this gate's name; "
                f"fix: high_band_max_degree <= {HIGH_BAND_PLANNER_DEGREE_LIMIT} or "
                f"screening_high_band = sternheimer")
        if int(self.ladder_probe_chunk) < 0:
            raise ValueError(
                f"ladder_probe_chunk = {self.ladder_probe_chunk} must be "
                f">= 0 (0 = a bounded automatic probe block; "
                f"a positive value bounds the per-block ladder "
                f"solve memory).")
        # REFUSE, naming what IS supported, instead of silently resolving
        # to it.  ``ctsp`` (contour-tail / separable-pole terminology from
        # the pre-minimax era) was accepted here for months and always ran
        # minimax, because no reader of this field has ever existed -- so
        # tests/regression/cohsex_debug/cohsex_test_ctsp_compare.in was a
        # "comparison" fixture comparing minimax against minimax.  A
        # silent downgrade of an EXPLICIT request is the failure mode
        # ffi/gate.py exists to prevent; the same rule applies to a
        # synonym that resolves to the supported method by accident
        # rather than by design.
        if self.source not in SCREENING_SOURCES:
            raise ValueError(
                f"GATE screening_source_value: got screening_source = "
                f"{self.source!r}; want one of {SCREENING_SOURCES}; why: W is "
                f"computed here or read from BerkeleyGW's projected epsilon; "
                f"fix: set screening_source = compute or bgw_epsmat")
        if self.method != "minimax":
            raise ValueError(
                f"screening_method = {self.method!r} is not supported.  "
                f"'minimax' (minimax quadrature for chi0 on the imaginary "
                f"axis) is the only screening method LORRAX implements.  "
                f"Note for decks carrying 'ctsp': that spelling was "
                f"accepted historically and SILENTLY RAN MINIMAX -- it "
                f"never selected a different method, so replacing it with "
                f"'screening_method = minimax' (or deleting the key, "
                f"which defaults to minimax) changes no result.")
        # REFUSE a spelling this axis does not have, naming the ones it
        # does.  The parser already normalises through
        # ``coerce_screening_diagrams``; this is the guard for every OTHER
        # constructor of this record (tools, test stubs, a future reader),
        # so the axis cannot acquire a fourth value by assignment.
        if not isinstance(self.diagrams, ScreeningDiagrams):
            raise ValueError(
                f"screening_diagrams = {self.diagrams!r} is not supported.  "
                f"The legal set is exactly "
                f"{{{', '.join(d.value for d in ScreeningDiagrams)}}}: "
                f"'w_rpa' (default) sums the random-phase series "
                f"W = (1 - V chi0)^-1 V, 'w_bse' sums the ladder series "
                f"W(w) - v = v (w - H)^-1 v with the statically screened "
                f"direct rung in H, and 'w_rpa_resolvent' evaluates the SAME "
                f"resolvent identity with the rung parameterized out "
                f"(H_RPA in place of H_BSE, one matvec builder, "
                f"include_W=False) -- a cross-check route to the same W "
                f"'w_rpa' sums by Dyson series, not a third physical model. "
                f"Pass a ScreeningDiagrams member or run "
                f"the value through gw_config.coerce_screening_diagrams, "
                f"which raises with this same set for a typo.  This axis is "
                f"ORTHOGONAL to screening_method and to compute_mode; see "
                f"docs/input_reference.md '## Screening'.")


def parse_w_qp_window_ev(value):
    """Return the on-shell accuracy window in eV relative to the Sigma Fermi energy."""
    text = str(value).strip()
    if not text:
        return (-2.5, 2.5)
    try:
        lo, hi = (float(item) for item in text.split(":"))
    except ValueError:
        raise ValueError("sigma_w_qp_window_ev expects two eV boundaries, e.g. -2.5:2.5") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError("sigma_w_qp_window_ev requires finite, increasing energy boundaries")
    return lo, hi


def sigma_requested_edges_ev(sigma):
    """Requested Sigma grid edges (eV); an unset edge is the sample next to E_F."""
    step = float(sigma.omega_step_ev)
    lo, hi = getattr(sigma, "omega_min_ev", None), getattr(sigma, "omega_max_ev", None)
    return (-step if lo is None else float(lo), step if hi is None else float(hi))


def sigma_classification_window_ev(sigma):
    """The requested window (eV) band classification reads; unset is unbounded."""
    lo, hi = getattr(sigma, "omega_min_ev", None), getattr(sigma, "omega_max_ev", None)
    return (-np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))


@dataclass(frozen=True)
class DynamicSigmaConfig:
    """Ansatz-neutral real-frequency Sigma grid and output policy."""
    #: Requested Sigma grid edges in eV about the Sigma frame's E_F, or None
    #: (unset): then the requested states alone set the grid
    #: (``gw.qp_support``), and a set edge is a fixed extent kept on every map.
    omega_min_ev: float | None
    omega_max_ev: float | None
    omega_step_ev: float
    regularization_ev: float
    window_edge_factor: float
    sigma_at_dft_energies: bool
    #: Uniform denominator-box policy for dynamic Sigma quadrature.  The
    #: cache spelling is "auto" (run tmp), "off", or a deck-relative path.
    #: ``sigma_out_of_grid``: cover | clamp | static, the QSGW Sigma(E)
    #: rule outside the sampled grid (``qsgw_utils.sigma_eval_omega``).
    out_of_grid: str = "cover"
    w_model: str = "mpa"
    w_accuracy: str = "production"
    w_qp_window_ev: tuple[float, float] = field(default=(-2.5, 2.5), kw_only=True)
    #: ``sigma_frequency_integration``: pole_model | contour_deformation
    #: (``gw.cd``; gates in :func:`_resolve_cd_inputs`), and the CD sub-keys.
    frequency_integration: str = "pole_model"
    cd_imaginary_nodes: int = 96
    cd_knot_step_ev: float = 0.0625
    cd_residue_reach_ev: str = "auto"
    cd_knot_chunk: int = 0
    cd_chi0_rule_tolerance: float = 1e-8
    cd_chi0_rule_capacity: int = 1088
    cd_chi0_rules_file: str = ""
    cd_chi0_band_windows: str = "off"
    cd_chi0_remote_margin_ev: float = 4.0
    cd_band_tile: int = 0
    cd_own_energy_band_min: int = 1
    cd_checkpoint: str = "off"
    #: ``sigma_high_band``: off | zeta | planewave -- the Sigma_c tail over
    #: the bands above the chi window (consumer ``gw.sigma_high_band``).
    #: Cross-key refusals: :func:`refuse_unsupported_high_band`.
    high_band: str = "off"
    #: ``sigma_high_band_xi_ratio``: N_ξ/N_μ of the tail's T3 points; 0 = the
    #: exact per-(state, mode) reference arm (``gw.sigma_high_band``).
    high_band_xi_ratio: float = 4.0
    #: ``sigma_w_support_sites_ev``: "" (default, the tangential
    #: resolver's own ladders) or "<line eV list> | <imaginary eV list>",
    #: an explicit support geometry for support-rule studies.  Parsed and
    #: gated by ``gw.tangential_recipe.parse_support_sites``.
    w_support_sites_ev: str = _DEFAULTS["sigma_w_support_sites_ev"]
    quadrature_eps: float = _DEFAULTS["sigma_quadrature_eps"]
    #: ``sigma_omega_patches_ev``: "" (default, the contiguous
    #: [min, max] grid) or "lo:hi, lo:hi, ..." — a union of uniform
    #: patches at ``omega_step_ev``, replacing the contiguous grid.  The
    #: Σ(ω)→E interpolation is searchsorted piecewise-linear and needs no
    #: uniformity; solved QP energies landing inside a hole are refused at
    #: the QSGW seam (gw.qsgw_utils.assert_omega_grid_covers).  MPA's box
    #: planner certifies each branch's min/max frequency corners, so a hole
    #: saves evaluation/output points but does not add a second partition.
    omega_patches_ev: str = ""
    #: Band-convergence extrapolation of Sigma_c, resolved from
    #: ``use_band_extrapolation`` (default TRUE) and its deprecated alias
    #: ``sigma_band_extrapolation`` by
    #: :func:`resolve_band_extrapolation`.  Applied by the GN/HL-PPM pipeline
    #: and the MPA Σ of scalar and bispinor tangential decks
    #: (``gw.ppm_pipeline``'s band-extrapolation seam); on a static stage or a
    #: bispinor MPA fit it is turned OFF with a recorded note (or refused --
    #: see ``band_extrapolation_explicit``) by ``gw.sigma_dispatch``: the
    #: static Coulomb hole anti-converges, and a bispinor MPA fit is unmeasured.
    band_extrapolation: bool = USE_BAND_EXTRAPOLATION_DEFAULT
    #: Did a deck NAME either spelling?  Selects between auto-disabling and
    #: refusing on a non-PPM mode; see :func:`resolve_band_extrapolation`.
    band_extrapolation_explicit: bool = False
    #: WHICH estimator consumes the three bracket sums -- ``spectral_shell``,
    #: the only accepted value.  Read once, by ``gw.ppm_pipeline``.
    band_extrapolation_estimator: str = BAND_EXTRAPOLATION_ESTIMATOR_DEFAULT
    #: WHICH compile-time cuts produce the three sums.  The legacy
    #: ``total_fractions`` geometry remains the default; the explicit
    #: ``conduction_fractions`` arm reads the SAME fractions in the
    #: conduction coordinate (``n_occ + f*(N_max - n_occ)``), and
    #: ``conduction_energy_midpoint`` places N1 at half the included
    #: conduction manifold and N2 at the k-mean DFT-energy midpoint.
    band_extrapolation_bracket_scheme: str = BRACKET_SCHEME_DEFAULT
    #: Did the deck name the scheme?  An explicitly named compute control may
    #: not be silently ignored when extrapolation or all PPM stages are off.
    band_extrapolation_bracket_scheme_explicit: bool = False
    #: ``band_extrapolation_checkpoints``: ascending Σ band counts whose raw and
    #: spectral-shell band-diagonal Σ_c and Z the one sweep also reports
    #: (:func:`gw.band_extrapolation.plan_band_checkpoints`); ``()`` is off.
    band_extrapolation_checkpoints: tuple = ()

    def __post_init__(self):
        if self.omega_step_ev <= 0.0:
            raise ValueError("sigma_omega_step_ev must be > 0.")
        if self.high_band not in SIGMA_HIGH_BAND_BASES:
            raise ValueError(
                f"GATE sigma_high_band_value: got sigma_high_band = "
                f"{self.high_band!r}; want one of {SIGMA_HIGH_BAND_BASES}; "
                f"why: the value names the basis of the Sigma_c tail over the "
                f"excluded bands; fix: set one of them")
        if not self.high_band_xi_ratio >= 0.0:
            raise ValueError(
                f"GATE sigma_high_band_xi_ratio: got {self.high_band_xi_ratio!r}; want >= 0 "
                f"(0 = the reference arm); fix: a non-negative ratio")
        lo, hi = self.requested_edges_ev()
        if hi < lo:
            raise ValueError("sigma_omega_max_ev must be >= sigma_omega_min_ev.")
        if ((self.omega_min_ev is None or self.omega_max_ev is None)
                and self.out_of_grid != "cover"):
            raise ValueError(
                "An unset sigma_omega_min_ev / sigma_omega_max_ev derives the "
                "Sigma grid from the protected band range, which needs "
                f"sigma_out_of_grid = cover (got {self.out_of_grid!r}); set both "
                "edges for clamp or static.")
        if self.out_of_grid not in ("cover", "clamp", "static"):
            raise ValueError(
                "sigma_out_of_grid must be 'cover', 'clamp' or 'static'; got "
                f"{self.out_of_grid!r}.")
        self.parsed_omega_patches_ev()
        self.coarse_windows_ev()
        if not 0.0 < self.quadrature_eps < 1.0:
            raise ValueError("sigma_quadrature_eps must lie in (0, 1).")
        # REFUSE a retired or unrecognised estimator by name rather than
        # falling back to the default.  A misspelling that silently ran the
        # default would be an A/B measuring nothing -- the same rule
        # ``screening_method`` states above, for the same reason.
        why = _RETIRED_BAND_EXTRAPOLATION_ESTIMATORS.get(
            self.band_extrapolation_estimator)
        if why is not None:
            raise ValueError(
                f"band_extrapolation_estimator = "
                f"{self.band_extrapolation_estimator} is retired: {why}  "
                f"Remove the key or set it to 'spectral_shell' (the "
                f"default).")
        if self.band_extrapolation_estimator not in (
                BAND_EXTRAPOLATION_ESTIMATORS):
            raise ValueError(
                f"band_extrapolation_estimator = "
                f"{self.band_extrapolation_estimator!r} is not a known "
                f"band-convergence estimator.  The one accepted value is "
                f"{BAND_EXTRAPOLATION_ESTIMATORS}: 'spectral_shell' (the "
                f"pooled denominator shell; "
                f"docs/theory/band-extrapolation.md).")
        if self.band_extrapolation_bracket_scheme not in BRACKET_SCHEMES:
            raise ValueError(
                f"band_extrapolation_bracket_scheme = "
                f"{self.band_extrapolation_bracket_scheme!r} is not known; "
                f"choose one of {BRACKET_SCHEMES}.  This key selects the "
                f"three band sums that are computed, so no fallback is "
                f"safe.")
        if (self.band_extrapolation_bracket_scheme_explicit
                and not self.band_extrapolation):
            raise ValueError(
                "band_extrapolation_bracket_scheme was explicitly named, "
                "but use_band_extrapolation = false, so no bracket planner "
                "would consume it.  Remove the scheme key or enable band "
                "extrapolation.")

    def requested_edges_ev(self):
        """The requested grid edges; an unset edge is the sample next to E_F."""
        return sigma_requested_edges_ev(self)

    def classification_window_ev(self):
        """The requested window for band classification; unset is unbounded."""
        return sigma_classification_window_ev(self)

    def parsed_omega_patches_ev(self):
        """The validated ``[(lo, hi), ...]`` patch list, or ``[]``; see docs/dev/gw_config_contracts.md."""
        return self.parse_omega_patches_ev(self.omega_patches_ev, self.omega_step_ev)

    def coarse_windows_ev(self):
        """The user's coarse windows: the ``lo:hi:eta`` triples of ``sigma_omega_patches_ev``."""
        return self.parse_coarse_windows_ev(self.omega_patches_ev, self.regularization_ev)

    @staticmethod
    def _patch_pieces(text):
        text = str(text or "").strip()
        return [p.strip() for p in text.split(",") if p.strip()] if text else []

    @staticmethod
    def parse_omega_patches_ev(text, step_ev):
        """Parse the ``lo:hi`` pieces of ``sigma_omega_patches_ev`` at ``step_ev``.

        ``lo:hi:eta`` triples are coarse windows (:meth:`parse_coarse_windows_ev`)
        and are skipped here.
        """
        patches = []
        for piece in DynamicSigmaConfig._patch_pieces(text):
            parts = piece.split(":")
            if len(parts) == 3:
                continue
            try:
                lo, hi = (float(parts[0]), float(parts[1])) \
                    if len(parts) == 2 else (np.nan, np.nan)
            except ValueError:
                lo = hi = np.nan
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError(
                    "sigma_omega_patches_ev must be 'lo:hi' or 'lo:hi:eta' pieces "
                    f"with hi > lo in eV; could not parse {piece!r}")
            patches.append((lo, hi))
        for (l0, h0), (l1, h1) in zip(patches, patches[1:]):
            if l1 < h0 + step_ev:
                raise ValueError(
                    "sigma_omega_patches_ev patches must be ascending and "
                    f"separated by at least one step; [{l0}:{h0}] then "
                    f"[{l1}:{h1}] at step {step_ev}. Merge "
                    "them into one patch instead.")
        return patches

    @staticmethod
    def parse_coarse_windows_ev(text, eta_ev):
        """Parse the ``lo:hi:eta`` triples of ``sigma_omega_patches_ev`` (eV about E_F).

        A user's coarse (semicore) window: the SC coarse states inside it at
        map 0 are read on it at its own eta instead of the automatic patches
        (``gw.qp_support.coarse_windows_ev``).  Refuses by name
        (``GATE sigma_coarse_window``) a malformed triple, eta below the deck
        eta, or overlapping windows.
        """
        windows = []
        for piece in DynamicSigmaConfig._patch_pieces(text):
            parts = piece.split(":")
            if len(parts) != 3:
                continue
            try:
                lo, hi, eta = (float(x) for x in parts)
            except ValueError:
                lo = hi = eta = np.nan
            if not (np.isfinite([lo, hi, eta]).all() and hi > lo and eta > 0.0):
                raise ValueError(
                    "GATE sigma_coarse_window: a sigma_omega_patches_ev triple must be "
                    f"'lo:hi:eta' in eV with hi > lo and eta > 0; got {piece!r}")
            if eta < float(eta_ev) * (1.0 - 1e-12):
                raise ValueError(
                    f"GATE sigma_coarse_window: {piece!r} has eta {eta:g} eV below the "
                    f"deck's sigma_regularization_ev {float(eta_ev):g} eV")
            windows.append((lo, hi, eta))
        windows.sort()
        for (l0, h0, _), (l1, h1, _) in zip(windows, windows[1:]):
            if l1 <= h0:
                raise ValueError(
                    f"GATE sigma_coarse_window: coarse windows [{l0}:{h0}] and [{l1}:{h1}] "
                    "overlap")
        return tuple(windows)


@dataclass(frozen=True)
class PPMConfig:
    """Parameters specific to the two-point plasmon-pole ansatz."""
    # --- Model selection ---
    model: str                    # "gn" | "hl" — picked by ComputeMode usually
    omega_p: float                # probe ω (Ry); imag for GN, real for HL
    fallback_omega: float
    head_omega_h_ry: float | None # override Ω_h directly (BGW comparisons)
    invalid_mode: str             # "zero" | "2ry" | "static_limit" | "infinity"(alias)
    fit: str = "elementwise"      # "elementwise" | "modes" (gw.ppm_modes)
    mode_sigma_phys: float = 1.0e-5   # modes: relative sigma floor of the fitted subspace
    mode_weak: str = "static"         # modes: "static" | "pole" for the unfitted subspace

    def __post_init__(self):
        if self.fit not in ("elementwise", "modes"):
            raise ValueError(f"ppm_fit: unknown value {self.fit!r}; want elementwise | modes")
        if self.mode_weak not in ("static", "pole"):
            raise ValueError(f"ppm_mode_weak: unknown value {self.mode_weak!r}; want static | pole")
        if not (0.0 <= float(self.mode_sigma_phys) < 1.0):
            raise ValueError(f"ppm_mode_sigma_phys: got {self.mode_sigma_phys!r}; want [0, 1)")
        # Validate scalar knobs once, at the parse site (values are already
        # normalized in ``from_input_file``).  Capability gating for
        # invalid_mode ('imaginary' → NotImplementedError, needs a
        # complex-Ω path) stays in the Σ^c kernel — this checks only
        # that the *value* is recognized.
        if self.invalid_mode not in (
            "zero", "skip", "2ry", "static_limit", "infinity", "imaginary"
        ):
            raise ValueError(
                f"ppm.invalid_mode: unknown value {self.invalid_mode!r}")


@dataclass(frozen=True)
class MPAConfig:
    """Multipole sample geometry and bounded pole-consumption policy."""

    n_poles: int
    sampling_alpha: int | None
    sampling_alpha_provenance: str
    sampling_schedule: str
    pole_solver: str
    varpi_near_ry: float
    varpi_far_ry: float
    #: Metal near-line origin shift in Ry; ``None`` = the published
    #: ``sampling._METAL_ORIGIN_SHIFT`` default (2e-5 Ry = 1e-5 Ha).
    metal_origin_shift_ry: float | None
    pole_batch_size: int
    #: Deliberately destructive opt-in for replacing an already complete MPA
    #: sample store or finalized/certified pole fit.  False is write-once.
    overwrite_completed_artifacts: bool = False
    #: Explicit finalized pole store for a read-only one-shot reuse.  This is
    #: not the ISDF ``restart`` flag: that flag does not own screening state.
    fit_reuse_file: str | None = None

    # pole_batch_size and the two Sigma target errors are validated at their
    # consumers (gw.mpa.sigma / gw.mpa.sigma_windows) — single owner.
    def __post_init__(self):
        if not 1 <= self.n_poles <= 16:
            raise ValueError("mpa_n_poles must be in [1, 16]")
        if self.sampling_alpha is not None and self.sampling_alpha not in (1, 2):
            raise ValueError("mpa_sampling_alpha must be 1 or 2")
        if self.sampling_schedule not in ("nested", "leon"):
            raise ValueError(
                "mpa_sampling_schedule must be 'nested' or 'leon'; "
                f"got {self.sampling_schedule!r}")
        if self.pole_solver not in ("loewner", "companion", "thiele"):
            raise ValueError(
                "mpa_pole_solver must be 'loewner', 'companion', or "
                "'thiele'; "
                f"got {self.pole_solver!r}")
        if not (0.0 < self.varpi_near_ry < self.varpi_far_ry):
            raise ValueError(
                "MPA line heights must satisfy 0 < near < far")
        if self.metal_origin_shift_ry is not None:
            if not (0.0 < self.metal_origin_shift_ry < self.varpi_near_ry):
                raise ValueError(
                    "mpa_metal_origin_shift_ry must satisfy 0 < shift < "
                    f"mpa_varpi_near_ry; got shift = "
                    f"{self.metal_origin_shift_ry!r} Ry against "
                    f"mpa_varpi_near_ry = {self.varpi_near_ry!r} Ry. The "
                    "shift dodges the zero-energy intraband pile-up without "
                    "climbing off the near line it sits on. NOTE the unit: "
                    "this key is Ry like every deck key, so it is TWICE the "
                    "Hartree value the multipole papers quote (published "
                    "default 1e-5 Ha = 2e-5 Ry).")

    def sample_plan(self, omega_m_ry, *, material_class):
        """Return the configured double-parallel frequency plan in Ry; see docs/dev/gw_config_contracts.md."""
        if self.sampling_alpha is None:
            raise RuntimeError(
                "mpa_sampling_alpha is unresolved; infer the material class "
                "from WFN occupations before constructing an MPA sample plan")

        from .mpa.sample_plan import mpa_plan

        return mpa_plan(
            self.n_poles, omega_m_ry,
            material_class=material_class,
            alpha=self.sampling_alpha,
            schedule=self.sampling_schedule,
            varpi_near=self.varpi_near_ry,
            varpi_far=self.varpi_far_ry,
            origin_shift=self.metal_origin_shift_ry,
            energy_unit="Ry",
        )


#: The ``sc_head_update`` values that rebuild the q->0 head every QSGW
#: iteration. The metal direct-only exception is narrowed below. One
#: tuple, so the vocabulary, the mandatory-metal rule and the driver's
#: dispatch cannot disagree about what "a metal head mode" is.
METAL_HEAD_UPDATES = ("parallel_transport", "dft_velocity")

#: Head rebuilds that are defined only across a gap.  ``interband_commutator``
#: forms the QSGW velocity from interband position elements alone and has no
#: intraband (Drude) term; ``validate_material_inputs`` refuses it on a metal.
INSULATOR_HEAD_UPDATES = ("interband_commutator",)

#: Every ``sc_head_update`` value that rebuilds the head each map.
HEAD_UPDATES = METAL_HEAD_UPDATES + INSULATOR_HEAD_UPDATES

#: The SC head modes of the four-current direct Γ head
#: (``bispinor_gw = full_tangential``): ``off`` builds it on the DFT state,
#: ``dft_velocity`` on each map's state with the QP-rotated velocity, and
#: ``parallel_transport`` with the map's QSGW velocity (``qsgw_head.qp_velocity``).
PHOTON_DIRECT_HEAD_UPDATES = ("off", "dft_velocity", "parallel_transport")


def uses_metal_direct_drude_head(config) -> bool:
    """Admit the per-map velocity head (Drude + Thomas-Fermi) on a tangential metal.

    ``dft_velocity`` is admitted under ``head_correction = full`` on scalar,
    bare-transverse and four-current (``full_tangential``) decks.  Scalar
    and bare-transverse decks fold the head (intraband wings and the static
    fold) on the charge carrier: the four-spinor carrier's charge operator
    is spin-traced like the scalar one (``gw.tangential_head`` docstring).
    Owner ruling 2026-09-25: full on time-reversal-even metals on the frozen
    and the per-map routes; since 2026-10-20 on ordered metals too,
    docs/theory/metal-q0-head.md section 5.  The four-current bank builds
    its own direct sector head from the same QP-rotated dipole velocity
    (``response_bank.compute_photon_bank``).

    ``parallel_transport`` is admitted on scalar, bare-transverse and
    four-current decks (bare-transverse since 2026-11-14: its charge head is
    the two-spinor dipole and links of the Pauli carrier, the scalar object):
    the same head on the QSGW velocity ``U^dagger (v_DFT + D_k DeltaH) U``,
    whose finite-link covariant derivative carries ``i[DeltaH, r]`` at this
    map, so the Drude term sees the QP Fermi velocity.  The four-current
    bank takes that velocity from the SC (``photon_head_state``).
    """
    if not (config.qp_solver is QPSolver.SELF_CONSISTENT
            and config.sc.head_update in METAL_HEAD_UPDATES
            and config.sigma.w_model == "tangential"):
        return False
    if config.head.correction is not HeadCorrection.FULL:
        return False
    return (not config.bispinor or uses_bare_transverse_tangential(config)
            or uses_full_bispinor_tangential(config))


@dataclass(frozen=True)
class SCConfig:
    """Self-consistency loop knobs (read only when qp_solver=self_consistent); see docs/dev/gw_config_contracts.md."""
    max_iter: int
    tol_ev: float
    accelerator: str      # "anderson" — the only supported value
    history_depth: int
    dump_dir: str | None
    frozen_core_bands: int = 0
    #: "qp" | "dft": the coarse (semicore) class moves with its own Sigma, or
    #: its DFT-basis block stays DFT and it reads Sigma at E_DFT (mixing kept).
    semicore: str = "dft"
    eigh: str = "auto"    # "auto" | "native" | "distributed"
    #: "off" | "parallel_transport" | "dft_velocity" | "interband_commutator".
    #: Every non-off mode rebuilds the head. Only ``dft_velocity`` with an
    #: ordered tangential direct head is admitted on a metal; see
    #: ``uses_metal_direct_drude_head``.  ``interband_commutator`` is
    #: insulator-only.
    head_update: str = "off"
    #: Explicit ``qp_wfn_rotations.h5`` seed.  Empty means the canonical
    #: diagonal DFT seed; an authenticated ``sc_checkpoint.h5`` beside it
    #: continues that run (docs/self_consistency.md §8).
    initial_qp_rotations_file: str | None = None

    def __post_init__(self):
        if self.max_iter < 1:
            raise ValueError("sc_max_iter must be >= 1.")
        if self.tol_ev <= 0.0:
            raise ValueError("sc_tol_ev must be > 0.")
        if self.accelerator == "rcrop":
            raise ValueError(
                "GATE sc_accelerator_anderson_only: rCROP was retired on "
                "2026-09-24.\n"
                "  got:  sc_accelerator = 'rcrop'\n"
                "  want: sc_accelerator = 'anderson' (the default)\n"
                "  fix:  delete the key\n"
                "  why:  rCROP evaluated the GW map twice per iteration; the "
                "second evaluation re-derives the residual its linear model "
                "already predicts.  One-evaluation Anderson keeps the same "
                "CROP/Anderson family at fewer maps (CrI3 8x8: 13 vs 21; sandbox claims 2677, 2678, 2686).\n"
                "  doc:  docs/self_consistency.md")
        if self.accelerator != "anderson":
            raise ValueError(
                "GATE sc_accelerator_anderson_only: anderson is the only "
                "supported self-consistency accelerator.\n"
                f"  got:  sc_accelerator = {self.accelerator!r}\n"
                "  want: sc_accelerator = 'anderson' (the default)\n"
                "  fix:  delete the key\n"
                "  why:  undamped linear self-consistency amplifies the "
                "input's ~4e-10 time-reversal-reality error 6-8x per map "
                "and refuses at map 3 on scalar Si, damping makes it worse "
                "(sc_mixing 0.5 refuses at map 2, 0.3 at map 1), and the "
                "accelerated loop "
                "holds that floor 450x lower over ten maps.\n"
                "  doc:  docs/self_consistency.md; claim 2391")
        if self.history_depth < 1:
            raise ValueError("sc_history_depth must be >= 1.")
        if self.frozen_core_bands < 0:
            raise ValueError("sc_frozen_core_bands must be >= 0.")
        if self.semicore not in ("qp", "dft"):
            raise ValueError(
                f"sc_semicore must be 'qp' or 'dft'; got {self.semicore!r}.")
        if self.eigh not in ("auto", "native", "distributed"):
            raise ValueError(
                f"the SC eigh route (from linalg) must be 'auto', 'native' "
                f"or 'distributed'; "
                f"got {self.eigh!r}.")
        if self.head_update not in ("off",) + HEAD_UPDATES:
            raise ValueError(
                "sc_head_update must be 'off', "
                + " or ".join(repr(v) for v in HEAD_UPDATES)
                + f"; got {self.head_update!r}.")


@dataclass(frozen=True)
class MemoryConfig:
    """Per-device memory budget + chunk sizing; see docs/dev/gw_config_contracts.md."""
    per_device_gb: float
    band_chunk_size: int
    vq_g_chunk_size: int          # 0 = auto v_q_g_flat._plan_vq_tiles


@dataclass(frozen=True)
class BackendConfig:
    """FFI/linalg backend selection resolved once at startup."""
    linalg: str              # one public layout dial: local | distributed | auto
    linalg_provenance: str   # deck | default
    w_dyson_solver: str  # "local" | "distributed" (normalized; W Dyson plan)
    distrib_la_batched_route: str  # "auto" | "batch_reshard"
    eigh_backend: str          # resolved internal distrib_la backend
    zeta_ridge: float          # charge-CCT Tikhonov ridge ε (rel. to tr/n)
    charge_zeta_solve: str     # "rank_truncate" | "cholesky"
    zeta_rcond: float          # rank-truncation cutoff (·λ_max)
    gamma_contract_mode: str  # "take" | "einsum" | "scan"

    def summary(self) -> str:
        """One-line "what's active" for the run banner."""
        return f"backend: linalg={self.linalg} ({self.linalg_provenance})"


def _screening_host_staging(value) -> str:
    v = str(value).strip().lower()
    if v not in ("auto", "force", "resident"):
        raise ValueError(f"screening_host_staging: unknown value {value!r}; want "
                         "auto | force | resident")
    return v


@dataclass(frozen=True)
class DebugConfig:
    """Debug-only flags + auxiliary output filenames."""
    sigma_freq_debug_output: bool
    sigma_freq_debug_file: str
    sigma_lorentz_debug_output: bool
    #: Sigma_c on the omega grid (``sigma_omega_grid_debug``); False is the
    #: on-shell evaluation (``gw.ppm_sigma.OnShellSigma``).
    sigma_omega_grid_debug: bool
    write_wfn_h5: bool
    #: Dump the WHOLE tangential Wc frequency sample bank to ``<map>_w.h5`` (debugging only).
    write_w: bool
    #: Unified diagnostics level (``off | trace | strict``), mapped from env / ``verbose``.
    diagnostics: str = "off"
    #: Screening route override (``auto | force | resident``; deck key
    #: ``screening_host_staging``): the planner's ``_force_host_staged``.
    screening_host_staging: str = "auto"

    @property
    def force_host_staged(self):
        """``_force_host_staged`` for :func:`gw.screening.screening_host_staging_plan_for_run`."""
        return {"auto": None, "force": True, "resident": False}[self.screening_host_staging]


@dataclass(frozen=True)
class BSEConfig:
    """BSE interpolation setup (htransform-driven fine-k wfn recovery); see docs/dev/gw_config_contracts.md."""
    get_centroids_fi: bool
    kgrid_fine: str
    wfn_fi_q_chunk: int   # 0 = N_q_co (prod(kgrid_co)); see compute_wfns_fi


def _validate_occupation_smearing(screening, width_ry):
    """Validate the metal occupation width without classifying the WFN; see docs/dev/gw_config_contracts.md."""
    if width_ry is not None and not (np.isfinite(width_ry) and width_ry > 0.0):
        raise ValueError(
            "occ_smearing_width_ry (Fermi-Dirac kBT, Ry) must be > 0 for a "
            f"metal; got {width_ry!r}")

    # A metal's width is its Fermi-Dirac kBT.  ``occ_broadening > 0`` is the
    # MP1 smeared-head dial, and its only metal consumer was the velocity
    # Metallic velocity-head routes are resolved below; only the direct
    # tangential Drude route is admitted.
    # ``occ_broadening = 0`` is the "step occupations" dial, not a width, so
    # it may stand beside a metal width (the b24/b40 step-occupation arms).
    broadening_ev = float(screening.occ_broadening_ev)
    if width_ry is not None and broadening_ev > 0.0:
        raise ValueError(
            "GATE metal_sc_head_update_disabled: occ_smearing_width_ry = "
            f"{width_ry!r} Ry declares a metal's Fermi-Dirac kBT, and "
            f"occ_broadening = {broadening_ev!r} eV > 0 requests the MP1 "
            "smeared QSGW head, which is DISABLED on metals pending the "
            "owner's replacement head model (owner ruling 2026-09-17). "
            "Remove occ_broadening; occ_smearing_width_ry is "
            "the metal's one width. doc: docs/self_consistency.md, "
            "'Metals: direct Drude head'.")


def infer_material_class(occupations) -> str:
    """Classify a mean field from its WFN occupation array."""
    occ = np.asarray(occupations, dtype=np.float64)
    if occ.size == 0 or not np.all(np.isfinite(occ)):
        raise ValueError("WFN occupations must be finite and nonempty")
    distance = np.abs(occ - np.rint(occ))
    return "metal" if float(np.max(distance)) > 1.0e-6 else "insulator"


def validate_material_inputs(config, material_class):
    """Validate deck inputs after occupations determine the material class."""
    if material_class not in ("insulator", "metal"):
        raise ValueError(f"unknown inferred material class {material_class!r}")
    family = config.occ_smearing_family
    width_ry = config.occ_smearing_width_ry
    if material_class == "metal":
        if ((config.compute_mode_raw or "auto").strip().lower() == "auto"
                and config.compute_mode is not ComputeMode.X_ONLY):
            raise ValueError(
                "metals must be treated with full-frequency GW: set compute_mode = tangential")
        if config.compute_mode is ComputeMode.GN_PPM:
            raise ValueError(
                "GATE gn_ppm_refuses_metals: WFN occupations identify a "
                "metal, and GN-PPM is not allowed for metals (owner ruling "
                "2026-09-17).\n"
                "  got:  compute_mode = gn_ppm on fractional WFN occupations\n"
                "  want: compute_mode = tangential "
                "(the production metal model; compute_mode = mpa stays as "
                "the comparison)\n"
                "  why:  GN-PPM stays for insulators only; its Sigma driver "
                "splits bands by a 0/1 step at a derived Fermi level "
                "(gw.ppm_sigma.assert_gapped_occupations_for_ppm)\n"
                "  doc:  docs/input_reference.md, compute_mode")
        if not (config.compute_mode.is_pole_route
                or config.compute_mode is ComputeMode.X_ONLY):
            raise ValueError(
                "GATE fractional_occupations_require_mpa: WFN occupations "
                f"identify a metal, but compute_mode={config.compute_mode.value}; "
                "use compute_mode=tangential for screened GW or "
                "compute_mode=x_only for bare exchange.")
        if config.sc.head_update in INSULATOR_HEAD_UPDATES:
            raise ValueError(
                "GATE sc_head_interband_commutator_insulator_only: WFN "
                "occupations identify a metal, and sc_head_update = "
                f"{config.sc.head_update} is defined only across a gap.\n"
                "  got:  fractional occupations with the interband-commutator "
                "head\n"
                "  want: an insulator, or sc_head_update = off / "
                "dft_velocity / parallel_transport (tangential direct "
                "Drude head) on a metal\n"
                "  why:  the route builds the QSGW velocity from interband "
                "position elements r_ml = -i v_ml/(E_m - E_l) only; the "
                "intraband change d_k DeltaH_nn that the Fermi-surface "
                "(Drude) term needs has no stencil-free form\n"
                "  doc:  docs/self_consistency.md, 'Interband-commutator "
                "head'")
        if (config.sc.head_update in METAL_HEAD_UPDATES
                and not uses_metal_direct_drude_head(config)):
            raise ValueError(
                "GATE metal_sc_head_update_disabled: WFN occupations identify "
                f"a metal, and sc_head_update = {config.sc.head_update} is "
                "unsupported for this metallic head policy.\n"
                "  got:  a per-map velocity head rebuild (QP velocity, "
                "tetrahedron Fermi-surface weights, Drude term, Thomas-Fermi "
                "static head)\n"
                "  want: sc_head_update = off, or dft_velocity / "
                "parallel_transport with tangential and head_correction = "
                "full on a scalar, bare_transverse or full_tangential deck\n"
                "  why:  the per-map metal head is built only on the "
                "tangential direct Drude route\n"
                "  doc:  docs/self_consistency.md, 'Metals: direct Drude head'")
        if width_ry is None:
            raise ValueError(
                "metallic WFN occupations require occ_smearing_width_ry="
                "<Fermi-Dirac kBT in Ry>; WFN.h5 does not store it.")
        if family != "fd":
            raise ValueError(
                "GATE metal_occupations_fermi_dirac: got occupation family "
                f"{family!r} on a metal; want 'fd'; why: metallic occupations "
                "are always Fermi-Dirac (owner ruling 2026-09-17), and "
                "Methfessel-Paxton or any other family refuses by name; "
                "doc: docs/input_reference.md, occ_smearing_width_ry.")
    else:
        if family is not None or width_ry is not None:
            raise ValueError(
                "integer WFN occupations identify an insulator, so "
                "occ_smearing_width_ry would be unused; remove it.")
        if config.mpa.metal_origin_shift_ry is not None:
            raise ValueError(
                "mpa_metal_origin_shift_ry is metal-only, but WFN "
                "occupations identify an insulator; remove the key.")


def resolve_mpa_sampling_alpha(config, material_class, *, print_fn=print):
    """Resolve and report the MPA sampling exponent from WFN material class; see docs/dev/gw_config_contracts.md."""
    if material_class not in ("insulator", "metal"):
        raise ValueError(f"unknown inferred material class {material_class!r}")
    named = "mpa_sampling_alpha" in config.raw_input_keys
    if named:
        alpha = config.mpa.sampling_alpha
        if alpha not in (1, 2):
            raise ValueError("mpa_sampling_alpha must be 1 or 2")
        provenance = "deck"
    else:
        alpha = 2 if material_class == "metal" else 1
        provenance = (
            "default for metal" if material_class == "metal"
            else "default for nonmetal")
    print_fn(
        f"  [config provenance] mpa_sampling_alpha = {alpha} "
        f"({provenance})")
    return _dc_replace(
        config,
        mpa=_dc_replace(
            config.mpa,
            sampling_alpha=alpha,
            sampling_alpha_provenance=provenance))


@dataclass(frozen=True)
class LorraxConfig:
    """Unified, immutable configuration for a LORRAX GW calculation; see docs/dev/gw_config_contracts.md."""

    # --- System geometry (top-level; hot path) ---
    #: None under number_bands_protected until :meth:`with_band_request`.
    nval: int | None
    ncond: int | None
    #: The LOADED band extent = ``bands.isdf`` = ``max(chi, sigma)``.  On
    #: every deck that names only the umbrella (or only the transitional
    #: ``nband`` alias) this is exactly the umbrella, which is why the whole
    #: tree reads unchanged.  On a SPLIT deck it is the larger of the two
    #: counts: the ψ is loaded once over ``[b0, b4)`` and the smaller
    #: consumer takes a narrower window inside it.  A consumer that wants
    #: "how many bands does χ0 sum" or "how many does Σ sum" must ask
    #: ``bands.chi`` / ``bands.sigma``, never this field.
    nband: int
    #: The resolved band-count family.  See :func:`resolve_band_counts` for
    #: the precedence and :meth:`BandCounts.describe` for the log line.
    bands: BandCounts
    #: ζ-fit band-window top.  ``None`` == follow ``nband`` (every deck
    #: written before 2026-08-11); an int NARROWS the ζ fit's band ranges
    #: without touching ``b4``, the χ0/Σ band-sum top.  See ``_DEFAULTS``.
    zeta_nband: int | None
    sys_dim: int
    density_self_consistent: bool
    sc_on_ibz: bool
    #: A metal's occupation family and width.  The family is ``"fd"`` whenever
    #: a width is set and ``None`` otherwise, resolved once at parse: metals
    #: are always Fermi-Dirac (owner ruling 2026-09-17) and the retired
    #: ``occ_smearing_family`` deck key refuses by name.  The width
    #: (Fermi-Dirac kBT in Ry, a deck key because WFN.h5 does not carry it) is
    #: REQUIRED when the loaded WFN occupations identify a metal and refused
    #: when they identify an insulator (:func:`validate_material_inputs`).
    #: It is the metal path's single width source; see
    #: :attr:`occ_broadening_ry`.
    occ_smearing_family: str | None
    occ_smearing_width_ry: float | None
    #: ``occupation_clamp_tol``: the distance from 0 or 1 within which an
    #: MP1 occupation is snapped to EXACTLY 0 or 1, applied at the point
    #: the occupations are evaluated and therefore inside the fixed-N root
    #: (``gw.efermi.clamp_occupation_tail``).  Distinct from the branch
    #: support (``gw.efermi.band_in_occupation_window``), which decides band
    #: membership of a Green's-function branch.  Validated at its consumer
    #: (``gw.efermi.occupation_clamp_tol``).
    occupation_clamp_tol: float

    # --- Core mode flags (top-level; hot path) ---
    restart: bool
    #: Persist ``tmp/isdf_tensors_*.h5`` at all.  True preserves today's
    #: behaviour; see ``_DEFAULTS["write_restart_tensors"]`` for why this is
    #: a COMPLEMENT to q_irr storage and not an alternative to it.
    write_restart_tensors: bool
    #: Under ``write_restart_tensors``, also write ``tmp/zeta_q.h5`` (default
    #: true).  False keeps the tensor file and skips the zeta file.
    write_zeta_file: bool
    #: Export the centroid/pole residue factor b and squared poles Lambda.
    #: The production tangential export; complete for a static-W consumer
    #: (``Wc(0) = -b Lambda^-1 b^dagger``).  The frequency-bank dump is the
    #: DEBUG sibling and lives at ``config.debug.write_w``.
    write_poles: bool
    #: Add the QSGW Σ_xc cube and the QP energy ladders to ``sigma_mnk.h5``.
    #: False (the default) is byte-for-byte today's file; see
    #: ``_DEFAULTS["write_qsgw_datasets"]`` for what each dataset is and
    #: which compute mode produces it.
    write_qsgw_datasets: bool
    #: RAW ``restart_q_storage`` request — "auto" (the default) | "ibz".
    #: Validated at parse time and resolved against the centroid set by
    #: ``gw.restart_q_storage``; both requests use canonical q-IBZ storage.
    restart_q_storage_raw: str
    #: ``qp_rotations_k_storage`` — "auto" (the default) | "full" | "ibz".
    #: NOT a ``_raw``: unlike ``restart_q_storage`` there is nothing to
    #: resolve late, because the question it asks ("do these rows unfold
    #: back to what I hold?") is answered by the arrays themselves at the
    #: writer, not by a centroid set that does not exist yet.
    qp_rotations_k_storage: str
    #: The deck keys THIS DECK NAMED, as opposed to inherited from
    #: ``_DEFAULTS``.  Empty for a config built from a hand-made params dict,
    #: which is why every consumer must treat "absent" as "did not ask" — see
    #: ``gw.restart_q_storage._deck_named_the_key``.  Exists so a key that is
    #: on its way out can speak to the decks that pin it without speaking to
    #: every other deck in the tree.
    raw_input_keys: frozenset
    compute_mode_raw: str         # "auto" | one of ComputeMode.value strings
    qp_solver_raw: str            # "auto" | one of QPSolver.value strings
    do_screened: bool
    bispinor: bool
    bispinor_gw: BispinorGWMode
    #: The transverse terms of a bispinor run (the deck keys of the same
    #: names; :func:`refuse_unsupported_bispinor_transverse_terms`,
    #: :func:`bispinor_transverse_terms_stamp`): the direct field
    #: <m|alpha.A[J]|n>, the bare transverse exchange Sigma^B, and the count
    #: of lowest bands left out of Sigma^B's occupied sum; and the record-only
    #: declaration that the one-body file carries a semicore fold.
    bispinor_transverse_hartree: bool
    bispinor_transverse_exchange: bool
    bispinor_transverse_exchange_skip_bands: int
    bispinor_semicore_fold: bool
    #: DFT+U velocity inputs (deck-relative spellings); resolved at the point
    #: of use by ``psp.hubbard_ops.resolve_hubbard_input``.
    hubbard_input: str
    hubbard_occupations: str
    do_G0: bool
    self_consistent: bool         # deprecated alias; ``qp_solver`` is canonical
    use_ppm_sigma: bool           # legacy mirror; ``compute_mode`` is canonical
    no_degen_averaging: bool
    degen_avg_tol_ry: float

    # --- Sub-dataclass groups (everything else) ---
    paths: FilePaths
    head: HeadConfig
    screening: ScreeningConfig
    sigma: DynamicSigmaConfig
    ppm: PPMConfig
    mpa: MPAConfig
    sc: SCConfig
    memory: MemoryConfig
    backend: BackendConfig
    debug: DebugConfig
    bse: BSEConfig

    # --- Optional parsed blocks ---
    kpoints_crystal_b: dict | None = None

    # --- Input directory (for resolving relative paths at runtime) ---
    input_dir: str = ""
    # --- The deck this config was parsed from -------------------------
    # ``input_dir``'s missing half.  A stage that has to hand the DECK to
    # another component -- not a path resolved out of it -- had no way to
    # name it: the driver's ``args.input`` died at ``from_input_file``.  The
    # first such consumer is the ``screening_diagrams = w_bse`` handoff:
    # ``bse.w_ladder.compute_wc_qwedge`` needs the deck because the
    # irreducible q wedge comes from ``SymMaps``, which is built from the
    # WFN the DECK names, and no restart file records it.  Empty for a
    # config built by hand, and the consumer refuses on empty rather than
    # guessing a deck beside the restart.
    input_file: str = ""
    #: Internal sampled SC support, retained by the quadrature session.
    #: This is not a deck knob; requested Sigma bounds stay unchanged.
    sc_omega_grid_ev: tuple[float, ...] | None = None
    #: Internal: this map's coarse (semicore) windows ((lo_ev, hi_ev, eta_ev,
    #: user), ...) about the Sigma frame's E_F (``gw.qp_support.
    #: coarse_windows_ev``).  Their samples lie inside ``sc_omega_grid_ev``
    #: below the near grid and are evaluated at eta_ev.  Not a deck knob.
    sc_coarse_windows_ev: tuple | None = None
    #: ``number_bands_protected`` (None: the nval/ncond form).  Once resolved
    #: against the WFN (:meth:`with_band_request`), nval = the occupied count
    #: and ncond = this total minus it.
    number_bands_protected: int | None = None

    def __post_init__(self):
        """Refuse head settings outside their landed scope."""
        if (self.sc.initial_qp_rotations_file is not None
                and self.qp_solver is not QPSolver.SELF_CONSISTENT):
            raise ValueError(
                "sc_initial_qp_rotations_file seeds a new self-consistent "
                "Hamiltonian run and requires qp_solver=self_consistent.")
        if self.mpa.fit_reuse_file is not None:
            if not self.compute_mode.is_pole_route:
                raise ValueError(
                    "mpa_fit_reuse_file is only meaningful with "
                    "compute_mode = tangential or mpa")
            if self.qp_solver is not QPSolver.ONE_SHOT_DFT:
                raise ValueError(
                    "mpa_fit_reuse_file currently supports only "
                    "qp_solver = one_shot_dft; self-consistent maps must "
                    "rebuild W from their current occupations")
        if (self.qp_solver is QPSolver.SELF_CONSISTENT
                and self.head.correction is HeadCorrection.OFF
                and self.sc.head_update != "off"):
            raise ValueError(
                "sc_head_update requests a QSGW velocity/head rebuild, but "
                "head_correction=off removes that channel. The update flag "
                "does not override the head policy; set sc_head_update=off "
                "or choose head_correction=full.")
        if self.screening.occ_broadening_ev == 0.0:
            return
        if self.qp_solver is not QPSolver.SELF_CONSISTENT:
            raise ValueError(
                "occ_broadening > 0 is currently implemented only for "
                "qp_solver=self_consistent.")
        if self.sc.head_update not in METAL_HEAD_UPDATES:
            raise ValueError(
                "occ_broadening > 0 currently updates only the QSGW head; "
                "set sc_head_update to one of "
                + ", ".join(METAL_HEAD_UPDATES)
                + ". A metal takes its width from "
                "occ_smearing_width_ry alone.")
        # Any accelerator is legal on metallic decks since the ENTRY-solve
        # rule (2026-08-15): gw_iteration_map solves its occupation state
        # from the spectrum of the H it is handed, every call, so F(H) is
        # a self-map of H alone and any accelerator trajectory (trial or
        # accepted iterates) gets occupations consistent with its own H
        # by construction.  The refusal this replaces guarded the old
        # END-of-iteration carry, which was exact only on the mixing=1
        # linear trajectory.

    # ------------------------------------------------------------------
    #  Derived config objects
    # ------------------------------------------------------------------

    def with_band_request(self, wfn, print_fn=print):
        """Resolve ``number_bands_protected`` against the WFN (identity otherwise).

        nval = every occupied band (``wfn.nelec``), ncond = the total minus it;
        b3 = nval + ncond counts bands as on main; the key stays set so the
        coarse (semicore) read class takes its gap rule (``band_partition.semicore_floor``).
        """
        total = self.number_bands_protected
        if total is None:
            return self
        from dataclasses import replace as _replace
        nval, ncond = protected_band_window(total, self.nband, wfn.nelec, print_fn)
        return _replace(self, nval=nval, ncond=ncond)

    @property
    def occ_broadening_ry(self) -> float:
        """THE occupation-smearing width consumed at runtime, in Ry; see docs/dev/gw_config_contracts.md."""
        if self.occ_smearing_width_ry is not None:
            return float(self.occ_smearing_width_ry)
        return float(self.screening.occ_broadening_ev) / RYD_TO_EV

    @property
    def compute_mode(self) -> ComputeMode:
        """Resolve ``compute_mode`` from explicit input or legacy flags; see docs/dev/gw_config_contracts.md."""
        raw = (self.compute_mode_raw or "auto").strip().lower()
        if raw == "auto":
            if self.use_ppm_sigma:
                if not self.do_screened:
                    raise ValueError(
                        "use_ppm_sigma=true requires do_screened=true."
                    )
                return (
                    ComputeMode.HL_PPM
                    if str(self.ppm.model).strip().lower() == "hl"
                    else ComputeMode.GN_PPM
                )
            # auto is GN-PPM (owner, 2026-10-20); a metal refuses it
            # (validate_material_inputs: metals need full-frequency GW).
            return ComputeMode.GN_PPM if self.do_screened else ComputeMode.X_ONLY
        try:
            explicit = ComputeMode(raw)
        except ValueError as exc:
            raise ValueError(
                f"compute_mode={raw!r} invalid; expected one of: "
                f"{', '.join(m.value for m in ComputeMode)}, or 'auto'."
            ) from exc
        # The enum is load-bearing: an explicit screened mode contradicts
        # the legacy ``do_screened = false``.  (Explicit ``x_only`` simply
        # wins over the do_screened default — the driver derives its
        # screening entirely from the mode.)
        if explicit is not ComputeMode.X_ONLY and not self.do_screened:
            raise ValueError(
                f"compute_mode={raw!r} requires screening, but the legacy "
                f"flag do_screened=false was also set. Remove one of the two."
            )
        return explicit

    @property
    def qp_solver(self) -> QPSolver:
        """Resolve ``qp_solver`` from explicit input or legacy flags; see docs/dev/gw_config_contracts.md."""
        raw = (self.qp_solver_raw or "auto").strip().lower()
        if raw == "auto":
            solver = (QPSolver.SELF_CONSISTENT if self.self_consistent
                      else QPSolver.ONE_SHOT_DFT)
        elif raw in _RETIRED_QP_SOLVERS:
            raise ValueError(
                f"qp_solver = {raw} is retired: {_RETIRED_QP_SOLVERS[raw]}  "
                f"Set qp_solver = one_shot_dft or self_consistent.")
        else:
            try:
                solver = QPSolver(raw)
            except ValueError as exc:
                raise ValueError(
                    f"qp_solver={raw!r} invalid; expected one of: "
                    f"{', '.join(s.value for s in QPSolver)}, or 'auto'."
                ) from exc
        return solver

    @property
    def minimax_config(self):
        """Math-internal :class:`gw.minimax_config.MinimaxConfig` for χ₀."""
        from .minimax_config import MinimaxConfig
        return MinimaxConfig(
            target_error=self.screening.minimax_target_error,
            max_nodes=self.screening.minimax_max_nodes,
        )

    @property
    def omega_grid_ev(self):
        """Σ_c(ω) frequency grid in eV (length-stable single formula); see docs/dev/gw_config_contracts.md."""
        if getattr(self, "sc_omega_grid_ev", None) is not None:
            # The sampled support of ``gw.qp_support``: by the one-shot, and
            # by every SC map, under one rule.
            return np.asarray(self.sc_omega_grid_ev, dtype=np.float64)
        p = self.sigma
        patches = p.parsed_omega_patches_ev()
        if not patches:
            lo, hi = sigma_requested_edges_ev(p)
            n = int(np.floor((hi - lo) / p.omega_step_ev + 0.5)) + 1
            grid = lo + p.omega_step_ev * np.arange(n, dtype=np.float64)
        else:
            pieces = []
            for lo, hi in patches:
                n = int(np.floor((hi - lo) / p.omega_step_ev + 0.5)) + 1
                pieces.append(lo + p.omega_step_ev * np.arange(
                    n, dtype=np.float64))
            grid = np.concatenate(pieces)
        if np.any(np.diff(grid) <= 0.0):
            raise ValueError(
                "sigma_omega_patches_ev produced a non-increasing grid; "
                "patches must be ascending and disjoint")
        # The requested grid.  The one-shot and every SC map grow it by one
        # rule (gw.qp_support) into ``sc_omega_grid_ev``, so SC map 0 is the
        # one-shot calculation.
        return grid

    @property
    def omega_grid_ry(self):
        """Σ_c(ω) frequency grid in Rydberg (derived from the eV grid)."""
        return self.omega_grid_ev / RYD_TO_EV

    # ------------------------------------------------------------------
    #  Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_input_file(
        cls,
        filename: str,
        *,
        print_fn=print,
        runtime_platform: str | None = None,
        resolve_hardware: bool = True,
    ) -> LorraxConfig:
        """Produce resolved input settings; see docs/dev/gw_config_contracts.md."""
        from file_io import resolve_input_paths
        params = read_lorrax_input(filename)
        _linalg = params[_LINALG_RESOLUTION]
        input_dir = os.path.dirname(os.path.abspath(filename))
        resolve_input_paths(params, input_dir)
        memory_per_device_gb = _resolve_input_memory(
            params, print_fn, resolve_hardware)
        (_bgw_q0_mode, _bgw_q0_vector, _named_keys, _effective_named_keys, _mc_average_vcoul_body) = _resolve_input_metal_policy(
            params, print_fn)
        (paths) = _input_paths(
            params)
        (head, _resolved_do_g0) = _input_head(
            _bgw_q0_mode, _bgw_q0_vector, _mc_average_vcoul_body, _named_keys, params, print_fn)
        (screening, ppm, mpa, sigma, _occ_family, _occ_width) = _input_response(
            _named_keys, params)
        (sc) = _input_iteration(
            _linalg, params, print_fn)
        (memory) = _input_memory_group(
            memory_per_device_gb, params, print_fn)
        (backend) = _input_backend(
            _linalg, params, runtime_platform)
        (_restart_q_storage, _qp_rot_k_storage, debug, bse) = _input_storage(
            params)
        (_bands, _zeta_nband) = _input_band_windows(
            params)
        (resolved) = _assemble_input_config(
            _bands, _effective_named_keys, _occ_family, _occ_width, _qp_rot_k_storage,
            _resolved_do_g0, _restart_q_storage, _zeta_nband, backend, bse, cls, debug,
            filename, head, input_dir, memory, mpa, params, paths, ppm, sc, screening, sigma)
        (resolved) = _apply_input_envelope(
            _named_keys, print_fn, resolved)
        return resolved
