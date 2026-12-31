"""Tangential-model input recipe and gate vocabulary (DESIGN §§5–6).

Host metadata only: no response matrices, device allocation, backend selection,
chemical-potential solve, or numerical gate implementation lives here. Physical
sample coordinates are Ry; reporting coordinates are eV. Consumers import these
tables instead of copying the thresholds into bank/constructor/store/Sigma code.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import operator

import numpy as np
from common.log import get_logger, record

log = get_logger(__name__)


RECIPE_VERSION = "shared_real_pole_v1_r5"
GATE_VERSION = "shared_real_pole_gates_v1_r3b"
RECEIPT_SCHEMA = "lorrax.tangential.receipt.v1"
ROLE_CODES = {"line": 0, "imaginary": 1, "infinity": 2, "held_line": 3, "held_imaginary": 4}

shared_real_pole_v1_r3b = {
    "version": RECIPE_VERSION,
    "height_eta_factor": 4.0,
    "height_floor_ev": 2.6,
    "active_depth_ev": 15.0,
    "borderline_depth_ev": 25.0,
    # L = omega_p + plasma_margin_ev tops the IMAGINARY ladder (u_max, kappa); the line
    # ladder stops at the reach of the requested reads, not at L.
    "plasma_margin_ev": 3.5,
    "imaginary_floor_max_ev": 16.0,
    "imaginary_count_epsilon": 1.0e-3,
    "imaginary_min_count": 2,
    "imaginary_count_rule": "max(2, round(log(16*(L/u_min)^2)*log(4000)/(2*pi^2)))",
    "held_line_fractions": (0.25, 0.65),
    # Production line sites (report section IV.B, the support rule): quantiles of the
    # consumer's crossing-pair density to the power alpha on [omega_lo, omega_reach].
    # The reads are the requested states' Sigma frequencies (gw.qp_support
    # .requested_reads_ev: E_in +/- the plan pad on the Sigma step), so the line reaches
    # every state the run asks for (WSUPPORT, claims 3282/3284; was a fixed +/-5 eV
    # window). Si Sigma optimum flat over alpha 0.25-0.75.
    "support_density_power": 0.5,
    # The line reads each requested state at +-5 eV (the Sigma plan pads only 2 eV):
    # the old rule's offsets, now for every requested state, so the line never reaches
    # less far than it did (the H2- hsuite one-shot moved 52 meV near E_F against a
    # dense ladder when its reach fell from 9.9 to 7.0 eV at +-2 eV).
    "support_read_pad_ev": 5.0,
    "multiplet_relative_tolerance": 1.0e-6,
    "moment_convention": "S_m = 2 M_(2m+1); physical M1 and M3 only",
    "operator_realization": "little-group-reynolds-v1",
    # bank_rule_tolerance is tier-owned (METAL 2026-09-16): the remote-cell certificate
    # floor on a deep-semicore metal (Fe: even rows 3.4e-9 against 1e-8/4/amp) is a
    # deck property; production keeps 1e-8 bit for bit, relaxed admits 1e-7.
    # Production sizing (owner rulings 2026-09-17, 2026-10-05): at least 18 fitted supports
    # (line + imaginary; held and the M1/M3 block are extra) and at most sample_cap bank
    # samples including the held ones; between the two, the line count is the strip law
    # of support_line_count; at most N_mu/16 right singular directions per line support;
    # at most 1.0 N_mu retained (owner ruling 2026-10-22; was 1.8) Gram directions, the pole count K per parent.
    "production": {"direction_cutoff": 1.0e-3, "imaginary_width_fraction": 0.25,
                   "infinity_width_fraction": 0.125,
                   "bank_rule_tolerance": 1.0e-8, "fitted_support_count": 18,
                   "sample_cap": 40,
                   "line_direction_cap_fraction": 0.0625, "pole_budget_fraction": 1.0},
    "relaxed": {"direction_cutoff": 1.0e-2, "imaginary_width_fraction": 0.125,
                "infinity_width_fraction": 0.0625,
                "line_count": 8, "imaginary_count": 2,
                "bank_rule_tolerance": 1.0e-7},
}

# Each entry is (predicate description, threshold); the public table adds name
# and version. Composite checks retain their individual dimensional thresholds.
_GATE_ROWS = {
    "normalized_gram_keep": ("retain gamma/gamma_max strictly above cut", 1.0e-8),
    "normalized_gram_validity": ("gamma_min/gamma_max >= threshold; every route (the even parent Gram takes the larger of this and gram_rounding_validity)", -1.0e-7),
    # Under the stable positive-spectral-measure premise, the exact Gram is PSD.
    # Negative computed eigenvalues can reflect rounding, response-solve error
    # or an unstable input model; this bound covers rounding only.
    # Weyl: gamma_min >= -||E||_2 >= -gamma_n ||D^-1/2 Sigma D^-1/2||_F with
    # Sigma the uncancelled magnitude of each divided-difference entry
    # (tangential_reduction.gram_rounding_floor), plus R u gamma_max for the solver.
    "gram_rounding_validity": ("even route: equilibrated gamma_min >= -max(-normalized_gram_validity * gamma_max, bound_factor * gamma_n ||D^-1/2 Sigma D^-1/2||_F + R u gamma_max); gamma_n = n u/(1-n u), Sigma the uncancelled divided-difference magnitudes; sample error not bounded",
                               {"bound_factor": 1.0, "unit_roundoff": 2.0 ** -53}),
    "zero_ritz_policy": ("drop lambda <= cutoff only within factor-weight budget",
                         {"lambda_cutoff_ry2": 1.0e-6, "max_dropped_weight_fraction": 1.0e-6}),
    # Legacy C denotes b: preserve this hashed predicate for stored identities.
    "finite_factors_poles": ("finite complex128 C; finite positive float64 active poles2; int64 K; exact-zero inactive C and positive sentinel", True),
    "passivity": ("V-whitened -Wc(i eta) spectrum in bounds and relative anti-Hermitian part within tolerance",
                  {"eigenvalue_min": -1.0e-10, "eigenvalue_max": 1.0 + 1.0e-8,
                   "antihermitian_relative_max": 1.0e-10}),
    "retained_subspace_moments": ("relative M1/M3 identity defect in retained Ritz infinity states P_R x_inf, with P_R Gram-metric orthogonal on span(OZ), after cut and zero policy <= threshold; original q_inf defect is diagnostic", 1.0e-10),
    "held_w": ("held W value/derivative relative defects with coordinates and receipt paths; diagnostic, no universal threshold", None),
    "model_reciprocity": ("at held W/dW samples that are transpose symmetric, the evaluated model preserves transpose symmetry; generic complex Hermitian residues are not required to be real",
                          # owner 2026-09-22: 1e-10 refused TaAs 8x8x8 roundoff (3.5e-10 at q=58, held data 6e-15)
                          {"reference_relative_max": 1.0e-12, "model_relative_max": 1.0e-8}),
    "full_m1_defect": ("maximum over q of relative full M1 defect after cut and zero policy; PASS within diagnostic band, WARN outside, never refuse", 2.0e-4),
    "full_m3_defect": ("maximum over q of relative full M3 defect after cut and zero policy; PASS within diagnostic band, WARN outside, never refuse", 2.0e-3),
    # The stored operator is the spin-traced mu x mu charge response on scalar and
    # two-component decks alike; only G carries the spinor axes.
    "representation": ("charge operator from N_spinor in (1, 2) and authenticated TRS allowed",
                       {"nspinor": (1, 2), "trs_allowed": True}),
    "capacity": ("aggregate live device bytes per rank of new shared-pole objects including workspace <= threshold * U", 3.0),
    "stream_peak": ("inherited response stream peak <= threshold * incumbent MPA stream peak on the same deck and processor geometry, using the same measurement method", 1.05),
    "sigma_peak": ("inherited Sigma peak including one incumbent-shaped W <= threshold * incumbent MPA Sigma peak on the same deck, processor geometry and window plan, using the same measurement method", 1.05),
    "rule_validity": ("bank and Sigma certificates cover current domains at resolved tolerances", True),
    "sc_rebuild": ("physical samples, directions, poles and ranks rebuilt at current bands and occupations; reused quadrature certified for current domains", True),
}
shared_real_pole_gates_v1_r3b = {
    name: {"name": name, "predicate": predicate, "threshold": threshold,
           "version": GATE_VERSION}
    for name, (predicate, threshold) in _GATE_ROWS.items()
}

# The SC quadrature contract changed independently of all numerical gates.
shared_real_pole_gates_v1_r3b["sc_rebuild"]["version"] = "sc_quadrature_recertification_20260910"


for _name, _range in (("full_m1_defect", (2.2e-6, 1.9e-5)),
                      ("full_m3_defect", (3.6e-5, 1.7e-4))):
    shared_real_pole_gates_v1_r3b[_name].update({
        "version": "cd8_58061895.50", "diagnostic": True,
        "calibration_range": _range,
        "source": "CD8 construction 58061895.50; coordinator ruling5, 2026-09-09",
    })


def table_hash(table):
    """SHA256 of a small JSON table with canonical ordering and finite numbers."""
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


# Earlier tiers keep their restart identities. Compact adds a distinct policy
# hash even when a deck supplies all the sites itself: its pole cap still differs.
RECIPE_HASH = table_hash(shared_real_pole_v1_r3b)
_COMPACT_VERSION = "shared_real_pole_v1_r7"
SHARED_LINE_TIME_RULE = 'shared-packet-projection-v5'
_compact_base_hash = table_hash(dict(shared_real_pole_v1_r3b, version=_COMPACT_VERSION,
    support_branch_policy="extend-equilibrium-row-on-required-transfer-escape-v1"))
shared_real_pole_v1_r3b["compact"] = dict(
    shared_real_pole_v1_r3b["production"], line_retained_fraction=0.75, pole_budget_fraction=0.75,
    wide_line_fraction=0.875, conservative_pole_fraction=15 / 16, wide_height_slope=1 / 48)
_COMPACT_HASH = table_hash(dict(base=_compact_base_hash, compact=shared_real_pole_v1_r3b["compact"],
                               line_rule="held-line-hermite-product-v2", charge_gram="reciprocal-replica-invariant-charge-scale-v1"))
# Explicit narrow support uses the same phase-charge Ritz map and pole cap.
shared_real_pole_v1_r3b["compact_narrow"] = dict(shared_real_pole_v1_r3b["compact"])
_NARROW_HASH = table_hash(dict(base=_COMPACT_HASH, support="rms-midpoint-height-endpoint-imag-v1"))
# Bound relaxed line directions to ceil(n/16) and pole budget to 1.0*n
# (matching production) so rSVD stays active, local reduce_round fits tight
# budgets (K <= N_mu), and relaxed never falls back to dense line eigh or
# unbounded line-panel disk/GPU usage; applied after
# RECIPE_HASH/_COMPACT_HASH/_NARROW_HASH so existing R5/compact restart
# identities stay intact.
shared_real_pole_v1_r3b["relaxed"]["line_direction_cap_fraction"] = 0.0625
shared_real_pole_v1_r3b["relaxed"]["pole_budget_fraction"] = 1.0
# The widths are fractions of the number of centroids.  With few of them (about 100 per atom and less) the response of
# many bands fills the whole space, and the production widths cost 1 to 5 meV: Si, 34 bands, 282 centroids: 4.2 meV mean
# error near the gap, 2.6 with three times the poles, 0.4 with twice the directions per imaginary frequency as well.
# Line sites and their height come from the relative error ``line_resolution`` that a resonance read at ``eta`` may
# have (:func:`resolved_line`); directions that respond weaker than the floor carry only the error of the samples.
# Gram entries of a site ``x + i h`` and its conjugate divide the error of the samples by ``4 x h``, ten times less than on the
# production line: with a time rule of 1e-8 the smallest eigenvalue was -2e-7 (Si, 20 bands, refused), with 1e-10 it is -3e-10.
shared_real_pole_v1_r3b["fine"] = dict(
    shared_real_pole_v1_r3b["production"], imaginary_width_fraction=0.5, pole_budget_fraction=3.0,
    line_resolution=0.04, line_site_cap=18, imaginary_direction_floor=1.0e-6, bank_rule_tolerance=1.0e-10)
_FINE_HASH = table_hash(dict(base=RECIPE_HASH, fine=shared_real_pole_v1_r3b["fine"]))
#: Pad (eV) of the W line reads around each requested state (``qp_support.requested_reads_ev``).
SUPPORT_READ_PAD_EV = shared_real_pole_v1_r3b["support_read_pad_ev"]
#: The Sigma quadrature is not W.  A tier's default for an omitted
#: sigma_quadrature_eps lives outside the hashed table above, whose every field
#: sets W's sampling or poles, so RECIPE_HASH (restart and bank identity) binds
#: only W and a Sigma-only edit never refuses a stored model.
SIGMA_EPS_DEFAULT = {"relaxed": 5.0e-4}
GATE_HASH = table_hash(shared_real_pole_gates_v1_r3b)

# Time-reversal-broken ordered route (particle-hole pencil in z). A separate
# table keeps the TRS table, its hash and every stored TRS identity unchanged.
ORDERED_GATE_VERSION = "shared_real_pole_gates_ordered_v1"
shared_real_pole_gates_ordered_v1 = {
    name: dict(row) for name, row in shared_real_pole_gates_v1_r3b.items()}
# CC/TT spans are normalized separately before the CT projection. Resolve
# their two Gram cuts more conservatively than the joint/inverse-pole cut.
# The ordered Fe 8^3 bank needs a 1e-7 joint cut: at 1e-8 the weak span
# produces a negative projected pencil despite a positive retained metric.
shared_real_pole_gates_ordered_v1["normalized_gram_keep"].update(
    threshold=1.0e-7, sector_threshold=1.0e-5)
for _name, (_predicate, _threshold) in {
    "representation": ("charge operator from N_spinor in (1, 2), authenticated TRS broken, ordered bank: positive poles per parent, hole side from the parent of -q transposed",
                       {"nspinor": (1, 2), "trs_allowed": False, "ordered": True}),
    "passivity": ("Hermitian part of the V-whitened -Wc(i eta) of the signed particle-hole model in bounds; the anti-Hermitian part is the odd channel, reported only",
                  {"eigenvalue_min": -1.0e-10, "eigenvalue_max": 1.0 + 1.0e-8}),
    "retained_subspace_moments": ("relative projected z-moment m0..m3 defect of the signed particle-hole model on the infinity directions <= threshold; NOT_MEASURED for a finite-state bank without odd moments", 1.0e-10),
    "model_reciprocity": ("not applicable: time-reversal-broken samples carry no transpose symmetry", None),
}.items():
    shared_real_pole_gates_ordered_v1[_name] = {
        "name": _name, "predicate": _predicate, "threshold": _threshold,
        "version": ORDERED_GATE_VERSION}
# The ordered row measures a PROJECTED z-moment identity on the original infinity
# directions: exact only for the full Galerkin span, projection accuracy after the keep
# and retention cuts. It is therefore diagnostic with a calibration band, as full_m1 and
# full_m3 are, and its verdict is computed from the measured defects -- never asserted.
# Band: measured CrI3 q=1 construction (m0 4.8e-9, m1 6.8e-11, m2 1.2e-5, m3 1.3e-7,
# claim 2357) against the hand-caught failure this row exists for (m3 own-norm 0.632 from
# spurious 100-1000 Ry poles, TRMOM 2026-09-15).
shared_real_pole_gates_ordered_v1["retained_subspace_moments"].update({
    "diagnostic": True, "calibration_range": (1.2e-5, 1.0e-3),
    "source": "CrI3 q=1 58385920 vs claim 2357; TRMOM spurious-pole case 0.632",
})

ORDERED_GATE_HASH = table_hash(shared_real_pole_gates_ordered_v1)

# A four-component charge carrier is a new representation of the same scalar
# CC operator. Keep the scalar and full photon gate hashes unchanged, so an
# existing artifact cannot silently acquire the charge4 interpretation.
CHARGE4_GATE_VERSION = "shared_real_pole_charge4_v1"
shared_real_pole_gates_charge4_trs_v1 = copy.deepcopy(shared_real_pole_gates_v1_r3b)
shared_real_pole_gates_charge4_ordered_v1 = copy.deepcopy(shared_real_pole_gates_ordered_v1)
for _ordered, _table in ((False, shared_real_pole_gates_charge4_trs_v1),
                         (True, shared_real_pole_gates_charge4_ordered_v1)):
    _table["representation"] = {
        "name": "representation",
        "predicate": ("four-component spin-traced charge operator; "
                      "ordered particle-hole bank" if _ordered else
                      "four-component spin-traced charge operator; TRS-even bank"),
        "threshold": {"nspinor": 4, "trs_allowed": not _ordered,
                      **({"ordered": True} if _ordered else {})},
        "version": CHARGE4_GATE_VERSION,
    }
CHARGE4_TRS_GATE_HASH = table_hash(shared_real_pole_gates_charge4_trs_v1)
CHARGE4_ORDERED_GATE_HASH = table_hash(shared_real_pole_gates_charge4_ordered_v1)


def charge4_gates(ordered):
    """The charge4 receipt table, separate from photon and older charge banks."""
    return (shared_real_pole_gates_charge4_ordered_v1 if ordered
            else shared_real_pole_gates_charge4_trs_v1)


def representation_row_passed(measured, threshold):
    """True when every measured representation field matches its threshold.

    ``nspinor`` may be a tuple of admitted values; every other field compares equal.
    The constructor used to write ``passed=True`` as a literal here, so a deck that
    violated the row recorded PASS.
    """
    for key, want in threshold.items():
        got = measured.get(key)
        if isinstance(want, tuple):
            matched = got in want
        elif isinstance(want, bool):
            # A JSON round trip brings a flag back as 0/1, so compare truth.
            matched = bool(got) == bool(want)
        else:
            matched = got == want
        if not matched:
            return False
    return True


def retained_moment_row_passed(measured, row):
    """Verdict for the retained-moment row from the measured per-order defects.

    ``measured`` maps order name to a value or list of values. A diagnostic row with a
    calibration band passes at the band ceiling; otherwise the row's own threshold applies.
    ``None`` (nothing measured) is not a pass.
    """
    if not measured:
        return None
    ceiling = (row.get("calibration_range") or (None, row.get("threshold")))[1]
    if ceiling is None:
        return None
    worst = max(float(np.max(np.abs(np.asarray(value, dtype=float))))
                for value in measured.values())
    return bool(worst <= float(ceiling))


def reciprocity_row_verdict(measured):
    """Verdict for the model-reciprocity row from its per-sample records.

    ``measured`` is the constructor's per-sample record with ``passed`` and
    ``applicable`` entries (scalars or nested lists over held samples and
    fields). The predicate is CONDITIONAL: it compares the model's transpose
    symmetry against the held reference's only where that reference has the
    symmetry, so on a sample whose reference does not, nothing is compared.

    Returns ``True`` only when at least one record was evaluated and every
    evaluated record passed, ``False`` when an evaluated record failed, and
    ``None`` when nothing was evaluated -- which :func:`gate_receipt` records
    as NOT_MEASURED rather than PASS.

    The constructor used to write ``passed=True`` as a literal here, so a run
    whose reference was never symmetric enough to compare recorded a PASS for a
    row that had compared nothing. Measured on the Si reference deck: at q=0 the
    held reference defect is ~5e-08 against a ``reference_relative_max`` of
    1e-12, so the row was NOT_MEASURED on every map and both accelerators while
    reading as PASS (SCGRAM-A, 2026-09-16). This is the same defect
    :func:`representation_row_passed` exists to fix, and INVARIANTS 23: an
    absent measurement is never PASS.
    """
    if not measured:
        return None
    applicable = np.asarray(measured.get("applicable", []), dtype=bool).ravel()
    passed = np.asarray(measured.get("passed", []), dtype=bool).ravel()
    if applicable.size == 0 or applicable.size != passed.size:
        return None
    if not applicable.any():
        return None
    return bool(passed[applicable].all())


def gate_receipt(name, value=None, *, passed=None, reason, table=None):
    """Record a consumer-measured gate; missing data can never produce PASS.

    Parameters
    ----------
    name : str
        Key in the canonical gate table.
    value : JSON-compatible scalar, list or dict, optional
        Small measured summaries only; no matrices. Nonfinite numbers refuse.
    passed : bool or None
        Consumer's evaluation of the named predicate, or unmeasured/diagnostic.
    reason : str
        Measurement scope/evidence, or the concrete missing dependency.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("tangential receipt requires a nonempty reason")
    if passed is not None and type(passed) is not bool:
        raise TypeError("tangential receipt passed must be bool or None")
    json.dumps(value, allow_nan=False)
    def missing(item):
        if isinstance(item, dict):
            return not item or any(missing(v) for v in item.values())
        if isinstance(item, (list, tuple)):
            return not item or any(missing(v) for v in item)
        return item is None
    row = (shared_real_pole_gates_v1_r3b if table is None else table)[name]
    status = "NOT_MEASURED" if missing(value) or passed is None else (
        "PASS" if passed else ("WARN" if row.get("diagnostic") else "FAIL"))
    return {"predicate": row["predicate"], "name": name, "version": row["version"],
            "value": value, "threshold": row["threshold"], "status": status,
            "reason": reason}


class CapacityLedger:
    """Plan-time aggregate capacity for one SC map (DESIGN §§0,4).

    Parameters
    ----------
    meta : Meta
        Logical ``nk_tot``, ``nspinor`` and ``n_rmu`` from the current deck.
    mesh_xy : Mesh
        Named processor axes x/y. U=16*Q*(spin*mu)^2/(Px*Py) bytes/rank.
    device_budget_bytes : int, optional
        Resolved per-device budget in bytes. Production supplies the deck
        budget; standalone synthetic callers default conservatively to 3U.
    baseline_bytes : int, optional
        Device bytes per rank live outside the ledger when it is bound (the
        driver's arrays: wavefunctions, V, the ISDF tensors). Every admission
        sees the budget less this and the inherited peak. Production measures it
        collectively at bind (:func:`resolve_tangential_recipe`); 0 by default.

    Each reservation owns disjoint device resident/workspace bytes computed by its
    caller for its ACTUAL batch sizes, including packing and native workspace.
    ``concurrent_with`` names earlier reservations simultaneously live with it;
    each named footprint is counted once. Historical concurrency is not carried
    forward: callers name all allocations live in the current phase.
    Sequential stages omit predecessors. Stage names must be unique (include
    batch/phase identifiers when necessary). A reservation over the budget is
    recorded as FAIL, warned once and admitted: the run never refuses on a
    price (owner 2026-10-01). The ledger owns no arrays or memory allocator.
    Host I/O staging is reported separately by the store, which refuses a host
    copy larger than its device panel (coordinator ruling 11).
    """

    def __init__(self, meta, *, mesh_xy, device_budget_bytes=None, baseline_bytes=0,
                 room_bytes=None, stage_plan=None):
        geometry = dict(nq=meta.nk_tot, nspinor=meta.nspinor, nmu=meta.n_rmu,
                        px=mesh_xy.shape['x'], py=mesh_xy.shape['y'])
        from lxkit import memory
        memory.set_nmu(int(meta.n_rmu))           # route completeness (memory.require_backup)
        self.geometry = {}
        for key, value in geometry.items():
            if isinstance(value, bool):
                raise ValueError(f"capacity geometry {key} must be a positive integer")
            value = operator.index(value)
            if value <= 0:
                raise ValueError(f"capacity geometry {key} must be a positive integer")
            self.geometry[key] = value
        g = self.geometry
        self._global_unit_bytes = 16 * g['nq'] * (g['nspinor'] * g['nmu'])**2
        self.U_bytes_per_rank = self._global_unit_bytes / (g['px'] * g['py'])
        self.limit_bytes_per_rank = (shared_real_pole_gates_v1_r3b['capacity']['threshold']
                                     * self.U_bytes_per_rank)
        # Production supplies the resolved deck budget. Standalone synthetic
        # callers retain their conservative 3U budget until they supply one.
        self.device_budget_bytes_per_rank = (
            int(self.limit_bytes_per_rank) if device_budget_bytes is None
            else self._bytes(device_budget_bytes))
        if self.device_budget_bytes_per_rank <= 0:
            raise ValueError("capacity device budget must be positive")
        self.baseline_bytes_per_rank = self._bytes(baseline_bytes)
        self._stage_plan = stage_plan
        from common.stage_plan import resolve_room
        self.room_bytes = (
            resolve_room("tangential_ledger", stage_plan=stage_plan, room_bytes=room_bytes)[1]
            if (stage_plan is not None or room_bytes is not None) else None
        )
        self.entries = []
        self._accepted = {}
        self._ephemeral_peaks = {}
        self._live_stages = None
        self._room_snapshot_stages: frozenset[str] = frozenset()
        self.measured_peak = gate_receipt('capacity', reason='measured peak not supplied')
        self.stream_peak = gate_receipt('stream_peak', reason='same-deck incumbent comparison not supplied')
        self.sigma_peak = gate_receipt('sigma_peak', reason='same-deck/window incumbent comparison not supplied')

    @property
    def live_stages(self):
        """Caller-bound ambient reservations for callees without lifetime args.

        The caller sets an explicit tuple before I/O; () means no upstream
        allocations are live. Unbound is unknown and refuses. Callees pass the
        tuple as ``concurrent_with`` to reserve their own disjoint footprint.
        """
        if self._live_stages is None:
            raise ValueError("GATE tangential_capacity_lifetimes: got: unbound caller lifetimes; want: explicitly set ledger.live_stages before callee admission; why: unknown upstream bytes are not zero")
        return self._live_stages

    @live_stages.setter
    def live_stages(self, stages):
        if isinstance(stages, str):
            raise ValueError("live_stages must contain accepted stage names, not a string")
        names = tuple(dict.fromkeys(stages))
        for name in names:
            if name not in self._accepted:
                raise ValueError(f"capacity live stage {name!r} has no accepted reservation")
        self._live_stages = names

    @staticmethod
    def _bytes(value):
        if isinstance(value, bool):
            raise ValueError("capacity bytes must be nonnegative integers")
        try:
            result = operator.index(value)
        except TypeError as exc:
            raise ValueError("capacity bytes must be nonnegative integers") from exc
        if result < 0:
            raise ValueError("capacity bytes must be nonnegative integers")
        return result

    def reserve(self, stage, *, resident_bytes_per_rank,
                workspace_bytes_per_rank, concurrent_with=(), runs_in=None, whole=False, book=True):
        """Admit actual-batch bytes before allocation (``lxkit.memory.admit``).

        The price is booked to ``runs_in``, the timing section that allocates it (default:
        the section open now), so its receipt measures the allocation, not the admission.

        Returns a detached JSON row. ``concurrent_with`` is an iterable of
        accepted stage names, not their byte totals. Caller-live allocations
        must be charged here OR in a named concurrent reservation, never both.
        No runtime peak is inferred from a successful analytical admission.
        A row over the available budget keeps ``device_budget_status`` FAIL
        and prints one line (``lxkit.memory.admit``).
        """
        if not isinstance(stage, str) or not stage.strip() or stage in self._accepted:
            raise ValueError(f"capacity stage must be a new nonempty name; got {stage!r}")
        row = self.preview(resident_bytes_per_rank=resident_bytes_per_rank,
                           workspace_bytes_per_rank=workspace_bytes_per_rank,
                           concurrent_with=concurrent_with)
        row['stage'], row['whole'] = stage, bool(whole)
        row['live_stages'] = sorted(set(row['concurrent_with']) | {stage})
        self.entries.append(row)
        from lxkit import memory
        if row['device_budget_status'] != 'PASS':
            memory.admit(f"tangential ledger {stage}", self.price(row),
                         row['available_device_bytes_per_rank'] + self.baseline_bytes_per_rank,
                         runs_in=runs_in)
        self._accepted[stage] = row
        if book:
            memory.book(self.price(row), stage=runs_in)
        return copy.deepcopy(row)

    def reserve_ephemeral(self, stage, *, resident_bytes_per_rank,
                          workspace_bytes_per_rank, concurrent_with=(), runs_in=None):
        """Reusable high-frequency ``book=False`` reservation that avoids O(Q) entry bloat.

        Updates ``self._accepted[stage]`` in place when ``stage`` is not currently
        live, appending to ``self.entries`` only on first occurrence, on any new
        high-water peak for ``stage``, or on a budget FAIL. Keeps ``len(self.entries)``
        monotonically non-decreasing while preventing ``Q = 4000`` runs from
        bloating JSON receipts with tens of thousands of identical rows.
        """
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError(f"capacity stage must be a nonempty name; got {stage!r}")
        row = self.preview(resident_bytes_per_rank=resident_bytes_per_rank,
                           workspace_bytes_per_rank=workspace_bytes_per_rank,
                           concurrent_with=concurrent_with)
        row['stage'], row['whole'] = stage, False
        row['live_stages'] = sorted(set(row['concurrent_with']) | {stage})
        prev_peak = self._ephemeral_peaks.get(stage)
        agg = int(row['aggregate_bytes_per_rank'])
        should_record = (
            prev_peak is None
            or row['device_budget_status'] != 'PASS'
            or agg > prev_peak
        )
        if should_record:
            self.entries.append(row)
            self._ephemeral_peaks[stage] = agg if prev_peak is None else max(prev_peak, agg)
        if row['device_budget_status'] != 'PASS':
            from lxkit import memory
            memory.admit(f"tangential ledger {stage}", self.price(row),
                         row['available_device_bytes_per_rank'] + self.baseline_bytes_per_rank,
                         runs_in=runs_in)
        self._accepted[stage] = row
        return copy.deepcopy(row)

    def at_phase(self, *, room_bytes: int | None = None, stage_plan=None, refresh: bool = False):
        """Bind or reuse the quantized device room at an agreed phase point without inner-loop probes."""
        from common.stage_plan import resolve_room
        from lxkit import memory
        snap_live = frozenset(self._live_stages or ())
        if stage_plan is not None:
            self._stage_plan = stage_plan
        if stage_plan is not None or room_bytes is not None:
            self.room_bytes = resolve_room("tangential_ledger", stage_plan=stage_plan, room_bytes=room_bytes)[1]
            self._room_snapshot_stages = snap_live
        elif not refresh and (self._stage_plan is not None or self.room_bytes is not None):
            if self._stage_plan is not None and self.room_bytes is None:
                self.room_bytes = int(self._stage_plan.bucketed_room_bytes)
                self._room_snapshot_stages = snap_live
        elif "budget" in memory.run():
            self.room_bytes = int(memory.bucket(memory.room(bucketed=True)))
            self._room_snapshot_stages = snap_live

    def price(self, row):
        """A ledger row as THE Price admission, receipt and sizing use: its own bytes and its
        live concurrent rows (face-tiled: spread over the mesh) beside the driver's arrays live
        at bind (the baseline, held at this P).  A row of whole matrices per rank (``whole``:
        the local constructor) holds its own bytes at any P (fixed)."""
        from lxkit import memory
        ranks = self.geometry['px'] * self.geometry['py']
        own = float(row['resident_bytes_per_rank'] + row['workspace_bytes_per_rank'])
        beside = float(row['aggregate_bytes_per_rank']) - own
        return memory.Price(
            operands=memory.Term(float(self.baseline_bytes_per_rank), beside * ranks,
                                 source="live outside the ledger at bind + live ledger rows"),
            xla=memory.Term(own if row.get('whole') else 0.0, 0.0 if row.get('whole') else own * ranks,
                            source=f"{row.get('stage', 'ledger')} (tangential ledger)"),
            ranks=ranks, label=self.price_label())

    def preview(self, *, resident_bytes_per_rank,
                workspace_bytes_per_rank, concurrent_with=()):
        """Price one reservation without recording it or making refusal fatal.

        Constructor execution uses this before any bank read to choose one
        complete-mesh route for an oversized parent. The subsequent actual
        phase still calls :meth:`reserve` and creates the evidence row.
        """
        if isinstance(concurrent_with, str):
            raise ValueError("concurrent_with must contain stage names, not a string")
        live = set()
        for name in concurrent_with:
            if name not in self._accepted:
                raise ValueError(f"capacity concurrent stage {name!r} has no accepted reservation")
            live.add(name)
        resident = self._bytes(resident_bytes_per_rank)
        workspace = self._bytes(workspace_bytes_per_rank)
        def _stage_bytes(name: str) -> int:
            return (
                self._accepted[name]['resident_bytes_per_rank']
                + self._accepted[name]['workspace_bytes_per_rank']
            )
        live_bytes = sum(_stage_bytes(name) for name in live)
        total = resident + workspace + live_bytes
        scaling_passed = total <= self.limit_bytes_per_rank
        # Credit back ONLY stages that were already live when self.room_bytes was snapshotted.
        # Stages reserved AFTER the snapshot (live - self._room_snapshot_stages) are NOT yet
        # reflected in self.room_bytes and therefore reduce headroom rather than cancelling out.
        # Never more than the budget beside the driver's arrays: a stage live at the snapshot may
        # have reserved bytes it had not allocated yet, and crediting those lifted the room over
        # the budget (68.7 GB of 60) and the limit over the card.
        available = max(0, self.device_budget_bytes_per_rank - self.baseline_bytes_per_rank)
        if self.room_bytes is not None:
            snap_credit = sum(_stage_bytes(name) for name in (live & self._room_snapshot_stages))
            available = min(available, int(self.room_bytes) + snap_credit)
        passed = total <= available
        g = self.geometry
        max_ranks = math.floor(self.limit_bytes_per_rank * g['px'] * g['py'] / total) if total else None
        reason = ('actual-batch analytical admission; peak not measured' if passed else
                  f"aggregate {total} B/rank exceeds available device budget {available} B/rank; "
                  f"geometry Q={g['nq']}, spin={g['nspinor']}, mu={g['nmu']}, "
                  f"Px={g['px']}, Py={g['py']}; the 3U scaling target corresponds to "
                  f"{max_ranks} ranks at this fixed byte envelope, which is not a "
                  "device-fit recommendation; reprice actual batches/workspaces "
                  "for any changed geometry, or reduce concurrent live bytes")
        row = gate_receipt('capacity', total / self.U_bytes_per_rank,
                           passed=scaling_passed, reason=reason)
        row['status'] = 'FAIL' if not passed else ('PASS' if scaling_passed else 'WARN')
        if passed and not scaling_passed:
            row['reason'] = 'above 3U scaling target; admitted within device budget (coordinator ruling24); peak not measured'
        row.update(resident_bytes_per_rank=resident,
                   workspace_bytes_per_rank=workspace,
                   aggregate_bytes_per_rank=total,
                   limit_bytes_per_rank=self.limit_bytes_per_rank,
                   device_budget_bytes_per_rank=self.device_budget_bytes_per_rank,
                   baseline_bytes_per_rank=self.baseline_bytes_per_rank,
                   available_device_bytes_per_rank=available,
                   device_budget_status='PASS' if passed else 'FAIL',
                   concurrent_with=sorted(live), live_stages=sorted(live),
                   geometry=dict(g), max_mesh_ranks_at_fixed_bytes=max_ranks)
        return copy.deepcopy(row)

    def price_label(self):
        """The stage name a reservation's price is recorded under (``lxkit.memory.book``)."""
        if not self.baseline_bytes_per_rank:
            return "tangential ledger"
        return f"tangential ledger + {self.baseline_bytes_per_rank / 1e9:.2f} GB baseline"

    def room_bytes_per_rank(self, concurrent_with=()):
        """What a new reservation beside ``concurrent_with`` may still take: the device
        budget less the inherited peak, the baseline and the named live stages (never negative).  A
        planner sizes its batch from this, then reserves the batch it chose."""
        row = self.preview(resident_bytes_per_rank=0, workspace_bytes_per_rank=0,
                           concurrent_with=concurrent_with)
        return max(0, int(row['available_device_bytes_per_rank'])
                   - int(row['aggregate_bytes_per_rank']))

    def planning_room_bytes_per_rank(self, concurrent_with=()):
        """Quantized static planning room beside ``concurrent_with`` (warm-cache invariant)."""
        from lxkit import memory
        return int(memory.bucket(self.room_bytes_per_rank(concurrent_with=concurrent_with)))

    _MAX_RECEIPT_ENTRIES = 512

    def receipt(self, *, entry_start=None):
        """Snapshot stage rows and peaks, optionally as an indexed ledger segment.

        A segment retains absolute entry indices so ordered constructor receipts
        reconstruct the prefix without duplicating every earlier reservation.
        Slices larger than ``_MAX_RECEIPT_ENTRIES`` are compacted (retaining every
        FAIL row, each stage-prefix peak row, and the leading/trailing windows) so
        large-Q runs never bloat JSON receipts.
        """
        if entry_start is not None:
            if isinstance(entry_start, bool):
                raise ValueError("capacity entry_start must be an integer index")
            entry_start = operator.index(entry_start)
            if not 0 <= entry_start <= len(self.entries):
                raise ValueError("capacity entry_start lies outside the ledger")
        rows = self.entries[entry_start or 0:]
        compacted_meta = None
        if len(rows) > self._MAX_RECEIPT_ENTRIES:
            cap = int(self._MAX_RECEIPT_ENTRIES)
            fail_idxs = [idx for idx, r in enumerate(rows) if r.get("device_budget_status") != "PASS"]
            peaks: dict[str, tuple[int, int]] = {}
            for idx, r in enumerate(rows):
                raw_stage = str(r.get("stage", ""))
                prefix = raw_stage.split(":", 1)[0].split(".", 1)[0].rstrip("0123456789_") or raw_stage
                agg = int(r.get("aggregate_bytes_per_rank", 0))
                prev = peaks.get(prefix)
                if prev is None or agg > prev[0]:
                    peaks[prefix] = (agg, idx)
            keep: set[int] = set(fail_idxs[:cap])
            for _, idx in sorted(peaks.values(), reverse=True):
                if len(keep) >= cap:
                    break
                keep.add(idx)
            # Fill remaining slots with trailing (most recent) and leading rows up to cap.
            for idx in range(len(rows) - 1, -1, -1):
                if len(keep) >= cap or len(keep) >= cap - min(64, cap // 4):
                    break
                keep.add(idx)
            for idx in range(len(rows)):
                if len(keep) >= cap:
                    break
                keep.add(idx)
            kept_rows = [rows[i] for i in sorted(keep)]
            compacted_meta = dict(total=len(rows), kept=len(kept_rows))
            rows = kept_rows
        snapshot = copy.deepcopy(dict(geometry=self.geometry,
                                  U_bytes_per_rank=self.U_bytes_per_rank,
                                  limit_bytes_per_rank=self.limit_bytes_per_rank,
                                  device_budget_bytes_per_rank=self.device_budget_bytes_per_rank,
                                  entries=rows, live_stages=self._live_stages,
                                  measured_peak=self.measured_peak,
                                  stream_peak=self.stream_peak,
                                  sigma_peak=self.sigma_peak))
        if compacted_meta is not None:
            snapshot["entries_compacted"] = compacted_meta
        if entry_start is not None:
            snapshot["entry_span"] = [entry_start, len(self.entries)]
        return snapshot


def construction_receipt(measurements=None, *, capacity=None, capacity_entry_start=None,
                         ordered=False, charge4=False):
    """Complete receipt skeleton, explicitly marking every absent gate unmeasured.

    ``measurements`` maps names to ``gate_receipt`` keyword dictionaries. Dense
    consumers supply measurements; creating this skeleton certifies no physics.
    """
    measurements = {} if measurements is None else measurements
    table = (charge4_gates(ordered) if charge4 else
             shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b)
    unknown = set(measurements) - set(table)
    if unknown:
        raise ValueError(f"unknown tangential receipt predicates: {sorted(unknown)}")
    result = {"schema": RECEIPT_SCHEMA, "recipe_version": RECIPE_VERSION,
            "recipe_hash": RECIPE_HASH,
            "gate_version": (CHARGE4_GATE_VERSION if charge4 else
                             ORDERED_GATE_VERSION if ordered else GATE_VERSION),
            "gate_hash": (table_hash(table) if charge4 else
                          ORDERED_GATE_HASH if ordered else GATE_HASH),
            "gates": [gate_receipt(name, table=table, **measurements.get(
                name, {"reason": "measurement not supplied"}))
                for name in table]}
    if capacity is not None:
        if not isinstance(capacity, CapacityLedger):
            raise TypeError("construction receipt capacity must be the map's CapacityLedger")
        # The segment is named by its ledger indices, not copied: every parent
        # of a round shares it, and the map's ledger receipt (the constructor's
        # ``capacity``) holds each row once.  A copy per parent was 35 MB of
        # the 484 MB constructor receipt at Ni 20^3 (1062 parents, 874 rows).
        result['capacity'] = capacity.receipt(entry_start=len(capacity.entries))
        result['capacity']['entry_span'] = [int(capacity_entry_start or 0), len(capacity.entries)]
        result['gates'] = [result['capacity'][r['name']] if r['name'] in ('stream_peak', 'sigma_peak')
                           else r for r in result['gates']]
        # The verdict always covers the full prefix, even for a compact segment.
        rows = capacity.entries
        measured = result['capacity']['measured_peak']
        values = [r['value'] for r in rows]
        if measured['value'] is not None:
            values.append(measured['value'])
        aggregate = max(values, default=None)
        result['gates'] = [r for r in result['gates'] if r['name'] != 'capacity']
        result['gates'].append(gate_receipt(
            'capacity', aggregate, table=table, passed=(all(r['status'] == 'PASS' for r in rows)
                                           and measured['status'] != 'FAIL'),
            reason='plan-time ledger rows; independent measured peak recorded separately'))
        if (result['gates'][-1]['status'] == 'FAIL'
                and all(r['status'] != 'FAIL' for r in rows)
                and measured['status'] != 'FAIL'):
            result['gates'][-1]['status'] = 'WARN'
            result['gates'][-1]['reason'] = '3U scaling target exceeded; device-budget admissions passed (coordinator ruling24)'
    return result


def native_query_rows(native_queries):
    """The receipt rows of a constructor's native size queries, each keyed ``(op, shapes)``
    (``ConstructorCapacity.native_queries``)."""
    return [dict(op=op, shapes=shapes, bytes_per_rank=value) for (op, shapes), value in native_queries.items()]


def build_construction_row(model, counts, diagnostics, *, span, roles, price,
                           coulomb, native_queries, identity, gates, nspinor,
                           logical_n, ordered, odd_moments, detail=False):
    """Host view of one constructed parent, and the gate rows it measures.

    The constructor has finished q: it holds the model, the device diagnostics
    the reduction and the checks produced, and the host lists from the held-W
    and moment stages. This turns those into the two JSON objects the receipt
    needs -- the per-q ``constructor`` block and the ``measurements`` mapping
    :func:`construction_receipt` consumes -- so that the driver above it is the
    physics and this is the bookkeeping.

    Parameters
    ----------
    model : tuple
        ``(b, poles2, active)`` as exported, after the zero policy and the sort.
    counts : array
        Active pole count per parent in this row, int64 [b].
    diagnostics : mapping
        ``reduction``, ``zero``, ``passive``, ``retained``, ``moment_defects``
        from the reduction and the gates, and the host ``held``,
        ``reciprocity`` and ``permutation`` records. ``reduction`` is at the
        parent's own extent (``gw.tangential_local.own_extent_receipts``).
    price, coulomb, native_queries, identity : mapping / iterable
        The capacity row for this parent, the Coulomb receipt, the constructor's
        native workspace queries, and the current state identity.
    gates : mapping
        The canonical TRS or ordered gate table, already selected by the caller.
    nspinor, logical_n : int
        Deck spin count and logical centroid count.
    ordered, odd_moments : bool
        The route and whether its bank carried the odd z-moments.
    detail : bool
        ``sigma_freq_debug_output``: keep the whole normalized Gram spectrum
        and the column sort permutation.  Otherwise the spectrum is its size,
        ends and exact-zero count, and the permutation is omitted; at Ni 20^3
        the two were 140 MB of the per-parent rows, encoded on every map.

    Returns
    -------
    (row, measurements)
    """
    _, poles, mask = model
    reduction = diagnostics["reduction"]
    zero, passive = diagnostics["zero"], diagnostics["passive"]
    retained, moment_defects = diagnostics["retained"], diagnostics["moment_defects"]
    held, reciprocity = diagnostics["held"], diagnostics["reciprocity"]
    spectrum = np.asarray(reduction["gram_spectrum_relative"])
    if not detail:
        spectrum = {"size": int(spectrum.shape[-1]), "zeros": int(np.sum(spectrum == 0)),
                    "min": float(spectrum.min(initial=np.inf)),
                    "max": float(spectrum.max(initial=-np.inf))}
    row = {"q_span": list(span), "roles": roles,
           "diagnostic_operator": "raw-latent-pole-model",
           "K": np.asarray(counts).tolist(), "J": int(np.unique(np.asarray(poles)[np.asarray(mask)]).size),
           "damping_fraction": 0.0, "capacity": price, "coulomb": coulomb,
           "condition": np.asarray(reduction["gram_condition"]).tolist(),
           "normalized_gram_spectrum": spectrum.tolist() if detail else spectrum,
           "native_workspace_queries": native_query_rows(native_queries),
           "retained_moment_relative": {k: np.asarray(v).tolist() for k, v in retained.items()},
           "moment_defects": {k: {a: np.asarray(value).tolist() for a, value in v.items()}
                              for k, v in moment_defects.items()},
           "held_W": held, "storage_bytes": int(counts[0]) * (16*logical_n + 8)}
    if detail:
        row["permutation"] = np.asarray(diagnostics["permutation"]).tolist()
    if ordered:
        row["ordered"] = {key: np.asarray(reduction[key]).tolist() for key in (
            "positive_count", "negative_count", "infinite_weight_fraction",
            "paired_rank", "paired_min_relative")}
        row["ordered"]["odd_moments"] = odd_moments
    row["metric_inverse_root"] = {
        name: np.asarray(reduction[name]).tolist() for name in (
            "metric_initial_infinity_norm", "metric_inverse_root_iterations",
            "metric_inverse_root_residual_fro", "metric_inverse_root_residual_relative")}
    representation_value = ({"nspinor": nspinor, "trs_allowed": False, "ordered": True}
                            if ordered else {"nspinor": nspinor, "trs_allowed": True})
    # The reciprocity row compares nothing on a sample whose held reference is
    # not itself transpose symmetric, so the receipt must say how many records
    # were actually evaluated instead of asserting a literal pass (INVARIANTS 23).
    recip_applicable = np.asarray(reciprocity.get("applicable", []), dtype=bool).ravel()
    measurements = {
        "normalized_gram_keep": dict(value=int(reduction["retained_rank"][0]), passed=True, reason="normalized Gram cut, current q"),
        "normalized_gram_validity": dict(value=float(reduction["gram_min_relative"][0]), passed=True, reason="normalized Gram spectrum"),
        "gram_rounding_validity": dict(value={"gram_min_relative": float(reduction["gram_min_relative"][0]),
                                              "floor_relative": float(reduction["gram_floor_relative"][0])},
                                       passed=True, reason="propagated float64 floor of the equilibrated Gram"),
        "zero_ritz_policy": dict(value=float(zero["dropped_factor_weight_fraction"][0]), passed=True, reason="physical factor weight, sentinels excluded"),
        "finite_factors_poles": dict(value=True, passed=True, reason="zero policy, active prefix and exact inert sentinels"),
        "passivity": dict(value={k: np.asarray(v).tolist() for k, v in passive.items() if k != "passivity"}, passed=True, reason=("signed particle-hole model, Hermitian part at i eta; anti-Hermitian part is the odd channel, reported" if ordered else "raw latent model; authenticated inverse Coulomb square root at current eta; projected operator not measured")),
        "retained_subspace_moments": dict(value=row["retained_moment_relative"], passed=retained_moment_row_passed(row["retained_moment_relative"], gates["retained_subspace_moments"]), reason=(("signed model z-moments m0..m3 on the original infinity directions, each order against its own norm; projection-accuracy diagnostic beside full_m1/full_m3, not a refusal" if odd_moments else "finite-state ordered bank without odd moments: infinity block uncertified") if ordered else "raw latent Ritz identity: A=Y†GE, B=YA; pencil B†(G,H)B/2 versus model A†(I,Lambda)A/2")),
        "held_w": (
            dict(value=held, passed=None,
                 reason="held W and dW/ds omitted in production (enable sigma_freq_debug_output to evaluate)")
            if held and all(isinstance(h, dict) and h.get("Wc") is None for h in held)
            else dict(value=held, passed=True,
                      reason="raw latent W and dW/ds diagnostics; projected operator not measured; no universal acceptance threshold")
        ),
        "model_reciprocity": (
            dict(value=None, passed=None, reason="not applicable: time-reversal-broken samples carry no transpose symmetry")
            if ordered else (
                dict(value=None, passed=None, reason="omitted in lean production passivity check; enable sigma_freq_debug_output to measure")
                if not reciprocity else
                dict(value=reciprocity, passed=reciprocity_row_verdict(reciprocity), reason=f"raw latent model sampled W/dW transpose symmetry, conditional on a symmetric reference: {int(recip_applicable.sum())} of {int(recip_applicable.size)} held records evaluated at reference_relative_max={gates['model_reciprocity']['threshold']['reference_relative_max']:g}; NOT_MEASURED when none was; projected operator not measured")
            )
        ),
        "full_m1_defect": (
            dict(value=float(moment_defects["M1"]["full_relative"][0]), passed=bool(moment_defects["M1"]["full_relative"][0] <= gates["full_m1_defect"]["threshold"]), reason="raw latent model versus physical full M1; projected moment not measured; CD8 diagnostic band, never a refusal")
            if "M1" in moment_defects else
            dict(value=None, passed=None, reason="omitted in lean production passivity check; enable sigma_freq_debug_output to measure")
        ),
        "full_m3_defect": (
            dict(value=float(moment_defects["M3"]["full_relative"][0]), passed=bool(moment_defects["M3"]["full_relative"][0] <= gates["full_m3_defect"]["threshold"]), reason="raw latent model versus physical full M3; projected moment not measured; CD8 diagnostic band, never a refusal")
            if "M3" in moment_defects else
            dict(value=None, passed=None, reason="omitted in lean production passivity check; enable sigma_freq_debug_output to measure")
        ),
        "representation": dict(value=representation_value, passed=representation_row_passed(representation_value, gates["representation"]["threshold"]), reason="current typed symmetry capability against the gate threshold"),
        "capacity": dict(value=price, passed=True, reason="conservative aggregate constructor live-set price"),
        "sc_rebuild": dict(value=identity, passed=True, reason="current recipe/census authenticated; directions and Ritz model rebuilt"),
    }
    return row, measurements


def bind_tangential_sc_identity(meta, state, *, occupation_state, print_fn):
    """Label current SC scratch, without claiming QP provenance (ruling 22).

    ``state`` supplies the current iteration and input Hamiltonian. Reuse
    the carried occupation digest or the bound insulating census digest.
    The actual input Hamiltonian digest distinguishes repeated evaluations
    of one iteration, including isospectral rotations. These labels still
    MUST NOT authenticate external restart membership or publication.
    """

    iteration = operator.index(state.iteration)
    if isinstance(state.iteration, bool) or iteration < 0:
        raise ValueError("GATE tangential_sc_identity: iteration must be a nonnegative integer")
    recipe = meta.tangential_recipe
    occ_hash = (getattr(occupation_state, 'occ_hash', None)
                if occupation_state is not None else
                meta.tangential_census.get('occupation_sha256'))
    if not isinstance(occ_hash, str) or not occ_hash:
        raise ValueError("GATE tangential_sc_identity: current occupation label is missing")
    from .response_bank import operator_digest
    hamiltonian = operator_digest(state.H_qp_dft, None, cache=False)
    identity = dict(hamiltonian=f'sc_map_{iteration}:{hamiltonian}',
                    wavefunctions='qp_rotation_unreceipted',
                    recipe_hash=recipe['recipe_hash'], gate_hash=recipe['gate_hash'],
                    authentication='NON-AUTHENTICATING')
    meta.tangential_state_identity = identity
    log.info(f"tangential SC identity NON-AUTHENTICATING: {identity}; "
             "scratch only; current-H input bound; no external restart reuse or publication")
    return dict(identity)


def tangential_restart_handle(restart_path, *, expected_identity, meta,
                               mesh_xy, print_fn):
    """Authenticate one current-map restart member through the store owner.

    Parameters
    ----------
    restart_path : path-like
        Existing committed ISDF bundle; all ranks call this on compute nodes.
    expected_identity : dict
        Current identity supplied by the screening owner, never rebuilt here.
    meta : Meta
        Current resolved recipe and capacity ledger with bound live_stages.
    mesh_xy : Mesh
        Current named processor mesh passed unchanged to the store validator.
    print_fn : callable
        Existing rank-safe startup/progress printer.

    Returns
    -------
    dict or None
        Small one-shot path/identity/digest/K handle, or None ONLY for a typed missing
        member in a committed bundle. Stale/corrupt/partial members refuse.
        The authenticated header comes from the same payload validation.
    """
    from pathlib import Path

    if (str(expected_identity.get('iteration_id', '')).startswith('sc_')
            or expected_identity.get('wavefunctions') == 'qp_rotation_unreceipted'
            or expected_identity.get('authentication') == 'NON-AUTHENTICATING'
            or str(expected_identity.get('hamiltonian', '')).startswith('sc_map_')):
        raise ValueError("GATE tangential_sc_restart: SC models are scratch-only and "
                         "NON-AUTHENTICATING; rebuild A/B/C on every map")
    from file_io.tagged_arrays import (
        read_tangential_restart_member, TangentialMemberMissing,
        TangentialMemberRefused,
    )

    recipe = getattr(meta, 'tangential_recipe', None)
    capacity = getattr(meta, 'tangential_capacity', None)
    keys = ('recipe_version', 'recipe_hash', 'gate_version', 'gate_hash',
            'accuracy', 'eta_ev', 'n')
    if not isinstance(recipe, dict) or any(recipe.get(key) is None for key in keys):
        raise ValueError("GATE tangential_restart: current resolved recipe is missing")
    if not isinstance(capacity, CapacityLedger):
        raise ValueError("GATE tangential_restart: current map capacity ledger is missing")
    capacity.live_stages  # Unknown upstream residency is not zero.
    try:
        member, header = read_tangential_restart_member(
            restart_path, expected_identity=expected_identity, mesh_xy=mesh_xy,
            capacity=capacity, return_header=True)
    except TangentialMemberMissing as exc:
        log.info(f"tangential restart: {exc}; build and register a new member")
        return None
    stored = header.get('recipe', {})
    # Compact authenticates the resolved ladders. The older tiers use the R5
    # table identity. All tiers also bind the state, accuracy, eta and n.
    for key in keys:
        if stored.get(key) != recipe[key]:
            raise TangentialMemberRefused(
                f"GATE tangential_restart: recipe {key} mismatch; "
                f"got {stored.get(key)!r}, want {recipe[key]!r}")
    path = (Path(restart_path).resolve().parent / member['path']).resolve()
    log.info(f"tangential restart: authenticated {path}; digest={member['digest']}; "
             "skip bank, moments and construction")
    return dict(path=str(path), identity=dict(header['identity']),
                digest=member['digest'], K=list(header['K']))


def active_band_mask(energies_kn_ry, mu_ry, recipe=None):
    """Bands the W model treats as dynamically active: ``max_k E_nk >= mu -
    active_depth_ev``.  Deeper bands (semicore) carry no plasma charge.

    The one owner of that rule: the tangential census counts the plasma
    charge with it, and the SC ``cover`` policy grows the Sigma grid only
    over identities it calls active (``sc_iteration._sc_sampled_support``).
    """
    from common.units import RYD_TO_EV
    recipe = shared_real_pole_v1_r3b if recipe is None else recipe
    depth = (float(mu_ry) - np.max(np.asarray(energies_kn_ry, dtype=np.float64),
                                   axis=0)) * RYD_TO_EV
    return depth <= recipe['active_depth_ev']


def bind_tangential_census(wfns, meta, *, occupation_state, trs_allowed, state_capacity, kweights):
    """Bind the current physical charge census to the existing metadata bundle.

    Parameters
    ----------
    wfns : Wavefunctions
        Replicated energies (nk_full, nb_carrier), Ry, and normalized occupations;
        only ``slices.b4_logical`` bands enter the census. No psi is read.
    meta : Meta
        Logical centroids, spin counts, full k count and cell volume in bohr^3.
    occupation_state : OccupationState or None
        The authoritative current metallic state; None uses the insulating step
        occupations and logical VBM/CBM midpoint. No chemical potential is solved.
    state_capacity : float
        WfnLoader.occupation_state_capacity, the canonical spin normalization.
    kweights : array_like
        Normalized physical full-BZ weights [nk_full] from the existing weight owner.
    trs_allowed : bool
        Authenticated result from the symmetry service, never a guessed default.

    Notes
    -----
    The plasma equation is omega_p = sqrt(4*pi*n_e) Ha, with n_e obtained
    from capacity-weighted occupations of bands with max_k E_nk >= mu-15 eV.
    All occupations of each active band are retained, including tails above mu. The bundle
    uses the supplied authenticated full-BZ quadrature weights. This census
    must be rebound at every SC map, after that map's occupation solve.
    """
    from common.units import RYD_TO_EV

    stop = wfns.slices.b4_logical - wfns.slices.b0
    energies = np.asarray(wfns.enk, dtype=np.float64)[:, :stop]
    occupations = np.asarray(wfns.occ if occupation_state is None else
                             occupation_state.f_kn, dtype=np.float64)[:, :stop]
    if (energies.shape != occupations.shape or energies.ndim != 2
            or energies.shape[0] != meta.nk_tot or not energies.size
            or not np.all(np.isfinite(energies))
            or not np.all(np.isfinite(occupations))):
        raise ValueError("GATE tangential_census: got: inconsistent/nonfinite energy or occupation table; want: current full-BZ logical tables; why: physical charge needs authenticated weights")
    from file_io.tangential_store import charge_representation
    # trs_allowed is recorded, not gated: a measured break selects the ordered
    # bank and model, and consumers that need the even form refuse by name.
    bispinor = int(meta.nspinor) == 4 and int(meta.nspinor_wfnfile) == 2
    if not charge_representation(meta) or int(meta.nspin) != 1:
        raise ValueError("GATE tangential_representation: want one scalar, spinor or authenticated bispinor state")
    capacity = float(state_capacity)
    physical_spinor = int(meta.nspinor_wfnfile) if bispinor else int(meta.nspinor)
    if capacity * physical_spinor != 2.0:
        raise ValueError("GATE tangential_census: got: state capacity times Nspinor other than 2; want: authenticated spin-restricted capacity; why: charge normalization")
    val = energies[:, wfns.slices.val]
    cond = energies[:, wfns.slices.cond_all_logical]
    response_cond = energies[:, wfns.slices.cond]
    if not val.size or not cond.size or not response_cond.size:
        raise ValueError("GATE tangential_gap: got: empty logical valence/conduction window; want: both nonempty; why: support geometry needs a physical gap")
    vbm, cbm = float(np.max(val)), float(np.min(cond))
    mu = (0.5 * (vbm + cbm) if occupation_state is None
          else float(occupation_state.mu_ry))
    gap_ev = max(0.0, (cbm - vbm) * RYD_TO_EV)
    partial = (occupations > 0.0) & (occupations < 1.0)
    weights = np.asarray(kweights, dtype=np.float64)
    if (weights.shape != (meta.nk_tot,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("GATE tangential_kweights: got: invalid physical weights; want: finite nonnegative full-BZ weights summing to one; why: plasma charge normalization")
    # A partially occupied BAND must cross mu across the k census; smearing
    # tails in a gapped band do not authorize metallic line spacing.
    crossing = (np.min(energies, axis=0) <= mu) & (np.max(energies, axis=0) >= mu)
    partial_at_mu = bool(np.any(np.any(partial, axis=0) & crossing))
    depth = (mu - np.max(energies, axis=0)) * RYD_TO_EV
    recipe = shared_real_pole_v1_r3b
    active = active_band_mask(energies, mu)
    borderline = ((depth > recipe['active_depth_ev'])
                  & (depth <= recipe['borderline_depth_ev']))
    electrons = float(capacity * np.sum(weights[:, None] * np.where(active, occupations, 0.0)))
    volume = float(meta.cell_volume)
    if not (math.isfinite(mu) and math.isfinite(volume) and volume > 0
            and math.isfinite(electrons) and electrons > 0):
        raise ValueError("GATE tangential_plasma: got: nonpositive/nonfinite active charge or cell volume; want: positive finite electrons and bohr^3; why: omega_p requires positive density")
    meta.tangential_census = {
        "mu_ry": mu, "gap_ev": gap_ev, "partial_at_mu": partial_at_mu,
        "energy_span_ry": float(energies.max()-energies.min()),
        "response_transition_span_ry": float(response_cond.max()-val.min()),
        "active_electrons": electrons, "cell_volume_bohr3": volume,
        "state_capacity": capacity, "k_weights": weights.tolist(),
        "k_weight_sum": float(weights.sum()), "k_weight_rule": "authenticated full-BZ quadrature weights",
        "occupation_source": ("logical insulating step" if occupation_state is None
                              else f"current {occupation_state.smearing_family} OccupationState"),
        "active_bands": (np.flatnonzero(active) + wfns.slices.b0).tolist(),
        "borderline_bands": (np.flatnonzero(borderline) + wfns.slices.b0).tolist(),
        "energy_sha256": hashlib.sha256(energies.tobytes()).hexdigest(),
        "occupation_sha256": hashlib.sha256(occupations.tobytes()).hexdigest(),
        "trs_allowed": bool(trs_allowed), "logical_band_count": stop,
    }


def _support_envelope(required, key, session):
    """Keep a run-local scalar enclosure; never retain samples or a census.

    The reference map uses its current interval without retaining it. The
    first interacting map seeds the enclosure: an initial DFT gap can be
    substantially smaller and select a different imaginary support count.
    Increasing L/u_min is conservative for the imaginary-count heuristic.
    This is a sampling-geometry enclosure, not an interpolation-error bound;
    the bank still certifies its current energies at every supplied frequency.
    """
    version = "sc_interacting_support_enclosure_20260910"
    scope = "sampling geometry only; interpolation accuracy not certified"
    if not session.get("reference_complete", False):
        session["reference_complete"] = True
        return dict(version=version, status="initial_reference", epoch=-1,
                    required=dict(required), retained=dict(required), scope=scope)
    from gw.sigma_box_plan import snap_outward
    previous = session.get("envelope")
    same_policy = previous is not None and session.get("key") == key
    # Compared and retained on the snap grid: 1 ulp of the census charge
    # (imaginary_top) otherwise flips hit/expanded, hence the SC sample sites.
    envelope = {k: snap_outward(v, 1.0, -1 if k == "u_min_ev" else +1)
                for k, v in required.items()}
    if same_policy:
        envelope = {
            "imaginary_top_ev": max(previous["imaginary_top_ev"], envelope["imaginary_top_ev"]),
            "u_min_ev": min(previous["u_min_ev"], envelope["u_min_ev"]),
            "u_max_ev": max(previous["u_max_ev"], envelope["u_max_ev"]),
        }
    changed = not same_policy or envelope != previous
    status = ("initial" if previous is None else
              "policy_changed" if not same_policy else
              "expanded" if changed else "hit")
    epoch = session.get("epoch", -1) + int(changed)
    session.update(key=key, envelope=envelope, epoch=epoch)
    return dict(version=version, status=status,
                epoch=epoch, required=dict(required), retained=dict(envelope),
                scope=scope)


def _sector_treatment_ceiling(response_span_ry, session):
    """Hold the bispinor pole treatment ceiling while the current span is inside it.

    Twice the current chi transition span is an explicit approximation
    policy. It is not a collective-mode bound. A fixed-SC session holds the
    ceiling of its plan while the current span stays within the held span
    (current candidate <= held ceiling); a map whose span exceeds it re-plans
    the ceiling at twice the current span and holds that (``replanned``).
    The constructor applies the held ceiling to every current model.
    """
    required = 2.0 * float(response_span_ry)
    if not math.isfinite(required) or required <= 0.0:
        raise ValueError(
            "GATE tangential_treatment_ceiling: current response span must be "
            f"finite and positive, got {response_span_ry!r}")
    if session is None:
        return dict(version="sector_twice_map_span_v1", status="current_map",
                    ceiling_ry=required,
                    source_response_span_ry=float(response_span_ry),
                    current_response_span_ry=float(response_span_ry),
                    current_candidate_ceiling_ry=required,
                    scope="numerical treatment; not a physical pole bound")
    previous = session.get("sector_treatment_ceiling_ry")
    if previous is None:
        session["sector_treatment_ceiling_ry"] = required
        status = "initialized_map0"
    elif required > float(previous):
        session["sector_treatment_ceiling_ry"] = required
        status = "replanned"
    else:
        status = "reused_map0"
    return dict(version="sector_twice_map_span_v1", status=status,
                ceiling_ry=float(session["sector_treatment_ceiling_ry"]),
                source_response_span_ry=(
                    0.5 * float(session["sector_treatment_ceiling_ry"])),
                current_response_span_ry=float(response_span_ry),
                current_candidate_ceiling_ry=required,
                scope="numerical treatment; not a physical pole bound")


def parse_support_sites(text):
    """Parse ``sigma_w_support_sites_ev`` into the two explicit site ladders.

    ``""`` is the production ladder: this returns ``None`` and the resolver's
    own rule stands untouched. Any other value spells both ladders in eV as
    ``"<line list> | <imaginary list>"``, replacing the 2*eta/4*eta line rule
    and the Zolotarev imaginary geometric ladder together. Sites are strictly
    increasing; line sites are >= 0 and imaginary sites > 0, with at least two
    imaginary sites so the held geometric midpoints stay defined. The height
    (max(2.6 eV, 4*eta)), the held fractions, the widths and every gate are
    unchanged, so an override run is the same construction on a different
    support set. An optional third field ``"| <height eV>"`` (> 0) sets the line
    ladder's height Im z instead (every line and held line site): a lower line
    resolves structure closer to the real axis (TD-aGW's low-energy support set,
    docs/theory/td_agw_dynamical.md §1.4); the two-field text is the
    incumbent, bit for bit.
    """
    text = str(text).strip()
    if not text:
        return None
    parts = text.split('|')
    if len(parts) not in (2, 3):
        raise ValueError(f"GATE tangential_support_sites: got: {text!r}; want: '<line eV list> | <imaginary eV list> [| <line height eV>]'; why: the override replaces both ladders or neither")

    def sites(raw, name, floor, minimum):
        try:
            values = [float(v) for v in raw.replace(',', ' ').split()]
        except ValueError:
            raise ValueError(f"GATE tangential_support_sites: got: {raw!r} for {name}; want: comma-separated eV numbers; why: the ladder is an explicit site list") from None
        if len(values) < minimum:
            raise ValueError(f"GATE tangential_support_sites: got: {len(values)} {name} sites; want: at least {minimum}; why: the held midpoints need adjacent pairs")
        if any(not math.isfinite(v) or v < floor for v in values):
            raise ValueError(f"GATE tangential_support_sites: got: {values} for {name}; want: finite sites >= {floor} eV; why: a support off the causal quadrant has no bank evaluation")
        if any(b <= a for a, b in zip(values, values[1:])):
            raise ValueError(f"GATE tangential_support_sites: got: {values} for {name}; want: strictly increasing; why: repeated sites collapse the pencil")
        return values

    line = sites(parts[0], 'line', 0.0, 2)
    imaginary = sites(parts[1], 'imaginary', 0.0, 2)
    if imaginary[0] <= 0.0:
        raise ValueError(f"GATE tangential_support_sites: got: imaginary site {imaginary[0]} eV; want: > 0; why: the imaginary ladder is geometric")
    height = None
    if len(parts) == 3:
        try:
            height = float(parts[2].strip())
        except ValueError:
            raise ValueError(f"GATE tangential_support_sites: got: {parts[2]!r} for the line height; want: one eV number; why: the line ladder has one height") from None
        if not math.isfinite(height) or height <= 0.0:
            raise ValueError(f"GATE tangential_support_sites: got: line height {height} eV; want: finite > 0; why: a support on the real axis has no bank evaluation")
    # repr round-trips a double exactly, so the canonical text that enters
    # recipe_hash is the geometry the stream samples, to the last bit.
    canonical = (','.join(repr(v) for v in line) + '|'
                 + ','.join(repr(v) for v in imaginary)
                 + ('' if height is None else '|' + repr(height)))
    return {'line_ev': line, 'imaginary_ev': imaginary, 'height_ev': height, 'text': canonical}


def imaginary_sample_count(kappa, tier, recipe=shared_real_pole_v1_r3b):
    """Tier-owned sample count on a log-spaced imaginary ladder of span ``kappa`` (max/min).

    Production: the rational-approximation count
    ``max(min_count, round(log(16 kappa^2) log(4/eps) / (2 pi^2)))``; relaxed:
    the tier's fixed count.  One owner for the tangential imaginary ladder and
    the Matsubara index set.
    """
    if tier != 'relaxed':
        return max(recipe['imaginary_min_count'], round(
            math.log(16 * kappa**2) * math.log(4 / recipe['imaginary_count_epsilon'])
            / (2 * math.pi**2)))
    return recipe[tier]['imaginary_count']


#: Held SC line sites are replaced when the support rule would move any site
#: by more than this (eV) for the current bands.  The Fe 4^3 bispinor SC end
#: point moves about 0.3 meV per meV of held-site offset (sites frozen at map 2
#: of a DFT start sat 0.32 eV off the rule's sites at the fixed point and left
#: E_F +- 10 eV states 99 meV from a fresh plan's end point; 0.003 eV gave
#: 0.9 meV; REPLAN, runs/Fe/67-71, 2026-09-29), so 3 meV keeps it near 1 meV.
#: The hold is max(this, a tenth of the SC's last max|dE|): site moves an
#: order below the iterate's own error only make each map a different
#: function, and Anderson then mixes residuals of different maps (Fe 4^3
#: scalar parallel_transport: 10 re-plans in 15 maps, STALLED; FESTALL,
#: runs/Fe/82, 2026-09-30).
LINE_SITE_HOLD_EV = 3.0e-3


def support_line_count(reads_ev, height_ev, imaginary_count, held_count,
                       recipe=shared_real_pole_v1_r3b, tier='production'):
    """Production line-site count for the requested reads: the strip law, clamped.

    W(x + i h) is analytic in a strip of half-width h about the sampling line, so sites
    spaced by Delta alias at most e^(-pi h / Delta): spacing pi h / ln(4/eps) keeps that
    below eps/4, eps the recipe's imaginary_count_epsilon (one sampling accuracy for both
    ladders).  Over the reach Omega_R = max |read - mu| that is
    n = ceil((Omega_R - h) ln(4/eps) / (pi h)) sites, held between today's floor
    (fitted_support_count - imaginary_count) and the sample cap (sample_cap - imaginary
    - held).  Closed form, no fit (owner 2026-09-26).  Returns (count, receipt).
    """
    policy = recipe[tier]
    reach = float(np.max(np.abs(reads_ev))) if np.size(reads_ev) else 0.0
    eps, h = recipe['imaginary_count_epsilon'], float(height_ev)
    strip = math.ceil(max(reach - h, 0.0) * math.log(4.0 / eps) / (math.pi * h))
    floor = int(policy['fitted_support_count']) - int(imaginary_count)
    cap = int(policy['sample_cap']) - int(imaginary_count) - int(held_count)
    count = max(floor, min(strip, cap))
    return count, dict(reach_ev=reach, strip=int(strip), floor=floor, cap=cap, count=count)


def _line_stretch(top_ev, last_step_ev):
    """``x_0`` of the sites ``x = x_0 sinh(s / x_0)`` whose last step reaches ``top_ev``; inf for even spacing."""
    if top_ev <= last_step_ev * (1.0 + 1.0e-12):
        return math.inf
    lo, hi = last_step_ev / 700.0, 1.0e6 * last_step_ev
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if mid * math.sinh(last_step_ev / mid) > top_ev else (lo, mid)
    return hi


def resolved_line(reach_ev, eta_ev, resolution, gram_keep, cap):
    """``(sites, height, receipt)`` of the damped line, eV, for a relative error ``resolution`` of resonances read at ``eta``.

    A state sampled at ``x + i h`` is the propagation ``int_0^inf dt exp(i (x - S) t - h t)``.  Sites at a spacing ``d`` tell times
    apart up to ``2 pi / d``; at the time ``t`` their Gram matrix has eigenvalues ``exp(-2 h t)``, and those below ``gram_keep`` are
    dropped.  What a read at ``x + i eta`` needs from times beyond ``T`` is ``exp(-2 eta T)`` of the resonance, so

        T = ln(1 / resolution) / (2 eta),   d = 2 pi / T,   h = ln(1 / gram_keep) / (2 T) .

    More sites at a larger height, or the same sites closer to the axis, add nothing.  Beyond ``cap`` sites the spacing grows
    with the energy, ``x = x_0 sinh(j d / x_0)``, and the height with the spacing, ``h sqrt(1 + (x / x_0)^2)``: ``height_slope`` is
    ``h / x_0``.  Lower sites would resolve nothing more there, and their time rules need a bounded ``x / h``.
    """
    window = math.log(1.0 / float(resolution)) / (2.0 * float(eta_ev))
    d, height = 2.0 * math.pi / window, math.log(1.0 / float(gram_keep)) / (2.0 * window)
    n = max(2, math.ceil(max(float(reach_ev), 0.0) / d))
    steps = d * (np.arange(min(n, int(cap))) + 0.5)
    stretch = _line_stretch(float(reach_ev), float(steps[-1])) if n > int(cap) else math.inf
    if math.isfinite(stretch):
        steps = stretch * np.sinh(steps / stretch)
    return steps, height, dict(reach_ev=float(reach_ev), window_per_ev=window, spacing_ev=d, height_ev=height,
                               strip=int(n), floor=2, cap=int(cap), count=int(steps.size))


def _compact_hermite_line(line, height, fraction, tolerance, *, budget=None):
    """Retain the endpoints and resolve the largest remaining Cauchy-kernel error.

    Parameters
    ----------
    line : array of float, shape (n,)
        Increasing trial frequencies in eV, all at imaginary height `height` (eV).
    fraction : float
        Lower bound on the retained fraction of native line sites.
    tolerance : float
        Maximum relative scalar-kernel error at an omitted trial site. With
        values and slopes, each measured point multiplies that error by
        |(z-z_j)/(z-conj(z_j))|². This controls frequency coverage on the
        sampling line. The Ritz and self-energy errors also depend on space.
    budget : int, optional
        Limit on the nominal number of sites. The residual test can require
        further sites even after this count has been reached.
    """
    size = line.size
    target = min(size, max(2, math.ceil(fraction * size)))
    if budget is not None:
        target = min(target, max(2, budget))
    separation = (line[:, None] - line[None, :]) ** 2
    factors = separation / (separation + 4.0 * height**2)
    chosen = np.zeros(size, dtype=bool)
    chosen[[0, -1]] = True
    error = factors[:, 0] * factors[:, -1]
    while np.count_nonzero(chosen) < target or np.max(error) > tolerance:
        j = int(np.argmax(np.where(chosen, -1., error)))
        chosen[j] = True
        error *= factors[:, j]
    return line[chosen], dict(original_count=size, indices=np.flatnonzero(chosen).tolist(),
                              count=int(chosen.sum()), omitted_kernel_error=float(error.max()))


def _midpoint_height(line_ev, eta_ev):
    """Minimizer of the single-site Cauchy error at an RMS half-gap, in eV."""
    half_gap = 0.5 * float(np.sqrt(np.mean(np.diff(line_ev) ** 2)))
    return math.hypot(eta_ev, half_gap)


def _held_line_sites(sites_for, line_count, line_count_rule, support_receipt, support_session,
                     *, minimum_top_ev=0.0):
    """This map's line sites, held across SC maps (pad-then-hold, owner 2026-09-25).

    ``sites_for(n)`` places n sites by the support rule over this map's reads.  Map 0
    (the unretained reference) and a one-shot use the rule's own count.  From the
    first retained map the session holds the count and the sites:

    * the count only grows: fewer reads keep the held count over the current reads,
      so the sites stay comparable with the held ones;
    * the held sites stay while the rule would place every site within
      max(LINE_SITE_HOLD_EV, a tenth of the last SC residual) of them;
    * if a live transfer passes the held endpoint within that tolerance,
      only the last site moves. Each site change advances the recorded epoch.

    The receipt is hashed with the recipe (JSON, no NaN or inf): the drift is a
    float, or null when the count changed, with ``line_site_count`` [held, now].
    Returns (sites, line_count_rule).
    """
    retained = support_receipt is not None and support_receipt['status'] != 'initial_reference'
    held_lines = support_session.get('line_count') if retained else None
    if held_lines is not None and line_count <= held_lines:
        line_count = int(held_lines)
        line_count_rule = dict(line_count_rule, count=line_count, held_count=int(held_lines))
    line = sites_for(line_count)
    if not retained:
        return line, line_count_rule
    previous_line = support_session.get('line_ev')
    if support_receipt['status'] == 'hit' and previous_line is not None:
        held = np.asarray(previous_line, dtype=np.float64)
        same = line.shape == held.shape
        drift = float(np.max(np.abs(line - held))) if same else None
        support_receipt['line_site_drift_ev'] = drift
        support_receipt['line_site_count'] = [int(held.size), int(line.size)]
        hold = max(LINE_SITE_HOLD_EV, 0.1 * float(support_session.get('sc_residual_ev', 0.0)))
        keep_interior = same and drift <= hold
        if keep_interior and held[-1] >= minimum_top_ev:
            line = held
        else:
            support_session['epoch'] += 1
            support_receipt.update(status='expanded', epoch=support_session['epoch'])
            if keep_interior:
                line = held.copy()
                line[-1] = minimum_top_ev
                support_receipt['line_site_replan'] = (
                    f"new resonant transfer at {minimum_top_ev:.6f} eV exceeds the "
                    f"held endpoint {held[-1]:.6f} eV; epoch {support_session['epoch']}")
            elif same:
                worst = int(np.argmax(np.abs(line - held)))
                support_receipt['line_site_replan'] = (
                    f"max site drift {drift:.4f} eV > {hold:.4f} eV "
                    f"(site {worst}: {held[worst]:.4f} -> {line[worst]:.4f} eV); "
                    f"epoch {support_session['epoch']}")
            else:
                support_receipt['line_site_replan'] = (
                    f"line count {held.size} -> {line.size} (reads reach "
                    f"{line_count_rule['reach_ev']:.3f} eV); epoch {support_session['epoch']}")
    support_session['line_count'] = int(line.size)
    # This is the existing SC sampling geometry, never W samples or a model.
    support_session['line_ev'] = tuple(float(v) for v in line)
    return line, line_count_rule


def _transfer_arms(energies_ev, mu_ev, reads_ev, branch_masks):
    """Signed (read, level) pairs with a positive resonant pole energy.

    Empty states give Omega = E - epsilon, occupied states Omega = epsilon - E.
    Select each branch before rounding energies for the site-density histogram.
    """
    levels = np.asarray(energies_ev, dtype=np.float64).ravel() - mu_ev
    reads = np.asarray(reads_ev, dtype=np.float64).ravel()
    if branch_masks is None:
        # The native equilibrium support uses levels strictly on either side of mu.
        branch_masks = (levels > 0, levels < 0)
    arms = []
    for sign, mask in zip((1.0, -1.0), branch_masks, strict=True):
        e = sign * reads
        eps = sign * levels[np.asarray(mask, dtype=bool).ravel()]
        if eps.size and e.size:
            e = e[e > eps.min()]
            eps = eps[eps < e.max()] if e.size else eps[:0]
        else:
            e, eps = e[:0], eps[:0]
        arms.append((e, eps))
    return arms


def _transfer_reach(arms):
    return [float(e.max() - eps.min()) if eps.size else 0.0 for e, eps in arms]


_SUPPORT_BIN_EV = 0.01


def _histogram_top(arms, height_ev, reads_ev):
    """Last occupied positive-lag bin above the line height, or the flat prior's edge."""
    widths = [np.rint(e.max() / _SUPPORT_BIN_EV) - np.rint(eps.min() / _SUPPORT_BIN_EV)
              for e, eps in arms if eps.size]
    largest = max(widths, default=0.)
    if largest > np.floor(height_ev / _SUPPORT_BIN_EV):
        return float(largest * _SUPPORT_BIN_EV)
    return max(float(np.max(np.abs(reads_ev))), 2. * height_ev)


def _support_sites(arms, eta_ev, height_ev, reads_ev, count, recipe, grid, *, exact_edge=True):
    delta = _SUPPORT_BIN_EV
    pairs = np.zeros(1)
    for e, eps in arms:
        if not eps.size:
            continue
        read_bins = np.rint(e / delta).astype(np.int64)
        level_bins = np.rint(eps / delta).astype(np.int64)
        origin = min(read_bins.min(), level_bins.min())
        n = int(read_bins.max() - origin + 1)
        he = np.bincount(read_bins - origin, minlength=n)
        hs = np.bincount(level_bins - origin, minlength=n)
        lagged = np.correlate(he, hs, 'full')[n - 1:]
        pairs = np.pad(pairs, (0, max(0, n - pairs.size))) + np.pad(lagged, (0, max(0, pairs.size - n)))
    pairs[:int(np.floor(height_ev / delta)) + 1] = 0
    lags = np.flatnonzero(pairs)
    flat = max(float(np.max(np.abs(reads_ev))) if np.size(reads_ev) else 0.0, 2.0 * float(height_ev))
    reach = float(lags[-1] * delta) if lags.size else flat
    x = np.linspace(0.0, reach, grid)
    if lags.size:
        shift = lags * delta
        mass = pairs[lags]
        # One density row at a time bounds host scratch for a wide transfer range.
        rho = np.array([(mass / ((u - shift) ** 2 + eta_ev ** 2)).sum() for u in x])
        rho = (eta_ev / math.pi * rho) ** recipe['support_density_power']
    else:
        rho = np.ones(grid)
    lo = float(height_ev)
    for _ in range(200):
        k = x >= lo - 1e-12
        c = np.concatenate([[0.0], np.cumsum(np.diff(x[k]) * 0.5 * (rho[k][1:] + rho[k][:-1]))])
        sites = np.interp(np.linspace(0.0, c[-1], int(count)), c, x[k])
        lo, previous = max(float(height_ev), float(sites[1] - sites[0])), lo
        if abs(lo - previous) < 1e-10:
            break
    # The histogram bins choose interior sites. Keep the exact outer read when
    # separately rounding E and epsilon would put their difference past the row.
    if exact_edge:
        sites[-1] = max(sites[-1], max(_transfer_reach(arms)))
    return sites


def support_rule_line_sites(energies_ev, mu_ev, eta_ev, height_ev, reads_ev, count,
                            recipe=shared_real_pole_v1_r3b, grid=4001, *, branch_masks=None):
    """Line-site quantiles of the broadened resonant transfer density.

    ``reads_ev`` are relative to ``mu_ev``, ``energies_ev`` are absolute. Supply
    the Sigma sum's (empty, occupied) masks to include its fractional and
    inverted populations. Without masks use the native equilibrium step with
    levels strictly above or below the chemical potential. Positive transfers up to the height
    influence the reach but do not enter the crossing-density quantiles.
    """
    arms = _transfer_arms(energies_ev, mu_ev, reads_ev, branch_masks)
    return _support_sites(arms, eta_ev, height_ev, reads_ev, count, recipe, grid,
                          exact_edge=branch_masks is not None)


def resolve_tangential_recipe(config, wfns, meta, *, mesh_xy, print_fn,
                              support_reads_ev, support_session=None, occupation_state=None,
                              required_reads_ev=None, room_bytes: int | None = None,
                              stage_plan=None):
    """Resolve DESIGN §5 from current metadata into scalars and small arrays.

    ``bind_tangential_census`` must have consumed this map's occupation state.
    Returns a plain dict with equal-length ``z_ry`` complex128, ``role`` int8,
    ``distinct_id`` int64 and ``held`` bool arrays [role]. Repeated physical
    points share a distinct_id; fitting and held IDs are disjoint. Infinity's
    role code is reserved (moments need no bank evaluation). Conjugates are
    constructor states, never bank calls. ``support_pair`` int64 [role,2]
    binds held endpoints; [-1,-1] means not a held midpoint.
    ``support_reads_ev`` are the absolute energies (eV) at which this map's requested
    states read Sigma (``qp_support.requested_reads_ev`` plus the caller's frame mu):
    the line sites are placed over them and their count follows ``support_line_count``.
    ``support_session`` optionally retains support bounds, the small line-site
    tuple and a policy/basis key across SC maps, after one unretained reference map.
    Enclosed current intervals retain the same points and roles, while
    the census and capacity ledger remain fresh.
    Expanding intervals enlarge the envelope; policy changes start a new one.
    For compact screening, ``occupation_state`` is the state passed to the census
    and Sigma, or None for the insulating step. ``required_reads_ev`` contains
    the physical read extrema including the Sigma plan's pad
    and any explicit frequency window. The broader ``support_reads_ev`` design margin
    places the equilibrium sites. Callers supplying one literal read set require all of it.
    All ranks execute the metadata work; only ``print_fn`` may filter by rank.
    """
    from common.units import RYD_TO_EV
    from .gw_config import (optical_accuracy_for, uses_bare_transverse_tangential,
                            uses_full_bispinor_tangential)

    if config.sigma.w_model != "tangential":
        return None
    charge4 = uses_bare_transverse_tangential(config)
    photon = uses_full_bispinor_tangential(config)
    if int(meta.nspinor) == 4 and not (charge4 or photon):
        raise ValueError("GATE tangential_representation: four-component tangential "
                         "response needs an explicit charge or full photon route")
    census = getattr(meta, "tangential_census", None)
    if census is None:
        raise ValueError("GATE tangential_census: got: absent current census; want: bind_tangential_census after current occupations; why: no guessed plasma charge or frozen recipe")
    stop = wfns.slices.b4_logical - wfns.slices.b0
    energies = np.asarray(wfns.enk, dtype=np.float64)[:, :stop]
    if hashlib.sha256(energies.tobytes()).hexdigest() != census['energy_sha256']:
        raise ValueError("GATE tangential_census: got: stale energies; want: census rebound at current bands; why: SC must rebuild geometry")
    # The run's budget in decimal GB (was per_device_gb * 2**30: GiB, 7.4% over the deck).
    from common.gpu_utils import device_budget_bytes
    from common.stage_plan import ensure_stage_plan
    from lxkit import memory
    device_budget = int(device_budget_bytes())
    _recipe_plan = ensure_stage_plan("tangential_recipe", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes)
    baseline = max(0, device_budget - int(_recipe_plan.entry_room_bytes))
    meta.tangential_capacity = CapacityLedger(
        meta, mesh_xy=mesh_xy, device_budget_bytes=device_budget, baseline_bytes=baseline, stage_plan=_recipe_plan,
    )
    meta.tangential_capacity.room_bytes = int(memory.bucket(max(0, device_budget - baseline)))
    log.debug(f"tangential ledger: budget {device_budget / 1e9:.2f} GB/rank, {baseline / 1e9:.2f} GB/rank "
             f"live outside the ledger at bind (the driver's arrays); admissions see "
             f"{(device_budget - baseline) / 1e9:.2f} GB/rank")
    recipe = shared_real_pole_v1_r3b
    requested_tier = optical_accuracy_for(config.sigma.w_accuracy, trs_allowed=census['trs_allowed'])
    optical = requested_tier == 'optical'
    tier = requested_tier
    if optical:
        if photon or charge4:
            raise ValueError("The optical far-pole projection requires reciprocal scalar charge screening.")
        # The slab benchmark resolves its near resonances with the full sample row.
        tier = 'production' if config.sys_dim == 2 else 'compact'
        if required_reads_ev is None:
            raise ValueError("The optical recipe needs its requested window in the Sigma energy frame.")
    ordered_optical = requested_tier == 'ordered_optical'
    if ordered_optical:
        if photon or charge4:
            raise ValueError("ordered_optical requires ordered scalar charge screening")
        tier = 'compact'
    policy = recipe[tier]
    narrow = tier == 'compact_narrow'
    compact = tier in ('compact', 'compact_narrow')
    policy_hash = _COMPACT_HASH if compact else _FINE_HASH if tier == 'fine' else RECIPE_HASH
    if narrow:
        if not census['trs_allowed'] or photon or charge4:
            raise ValueError('compact_narrow requires reciprocal scalar charge screening.')
        policy_hash = _NARROW_HASH
    eta = float(config.sigma.regularization_ev)
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("GATE tangential_eta: got: invalid eta; want: finite positive sigma_regularization_ev; why: causal sampling height")
    height = max(recipe['height_floor_ev'], recipe['height_eta_factor'] * eta)
    override = parse_support_sites(getattr(config.sigma, 'w_support_sites_ev', ''))
    plasma_ry = 2.0 * math.sqrt(4.0 * math.pi * census['active_electrons']
                               / census['cell_volume_bohr3'])
    # L tops the imaginary ladder only (u_max, kappa); the line stops at the reads' reach.
    top = plasma_ry * RYD_TO_EV + recipe['plasma_margin_ev']
    umin = max(recipe['height_eta_factor'] * eta, census['gap_ev'])
    umax = max(recipe['imaginary_floor_max_ev'], top)
    reads_abs = np.asarray(support_reads_ev, dtype=np.float64).ravel()
    if compact or optical:
        required_abs = reads_abs if required_reads_ev is None else np.asarray(
            required_reads_ev, dtype=np.float64).ravel()
        if not required_abs.size or not np.isfinite(required_abs).all():
            raise ValueError("Tangential sampling requires finite physical Sigma read energies.")
        if not reads_abs.size:
            reads_abs = required_abs
    if not reads_abs.size or not np.isfinite(reads_abs).all():
        raise ValueError("GATE tangential_support_reads: got: no finite requested reads; want: qp_support.requested_reads_ev of this map's requested states; why: the line sites are placed over the energies Sigma reads")
    mu_ev = census['mu_ry'] * RYD_TO_EV
    reads = reads_abs - mu_ev
    if umin >= umax:
        raise ValueError(f"GATE tangential_interval: got: u_min={umin} >= u_max={umax} eV; want: u_min < u_max; why: imaginary support interval is unresolved")
    support_receipt = None
    if support_session is not None:
        key = (policy_hash, requested_tier, eta, int(meta.nspinor), int(meta.n_rmu),
               census['logical_band_count'],
               '' if override is None else override['text'])
        support_receipt = _support_envelope(
            dict(imaginary_top_ev=top, u_min_ev=umin, u_max_ev=umax), key,
            support_session)
        retained = support_receipt['retained']
        top, umin, umax = (retained['imaginary_top_ev'], retained['u_min_ev'],
                           retained['u_max_ev'])
    kappa = top / umin
    count = imaginary_sample_count(kappa, tier, recipe)
    imaginary = np.geomspace(umin, umax, count)
    levels = energies * RYD_TO_EV
    equilibrium = _transfer_arms(levels, mu_ev, reads, None)
    prior_top = (max(float(np.max(np.abs(reads))), 2. * height) if tier == 'relaxed'
                 else _histogram_top(equilibrium, height, reads))
    physical_reach = 0.
    if compact or optical:
        occupations = np.asarray(wfns.occ if occupation_state is None else
                                 occupation_state.f_kn, dtype=np.float64)[:, :stop]
        if ((occupation_state is None) != (census['occupation_source'] == 'logical insulating step')
                or hashlib.sha256(occupations.tobytes()).hexdigest() != census['occupation_sha256']):
            raise ValueError("Tangential line sites require the occupation state used to bind the current census.")
        summed = wfns.slices.sigma_sum
        f = occupations[:, summed]
        if occupation_state is None:
            occupied = f > 0.5
            branch_masks = (~occupied, occupied)
        else:
            from .efermi import band_in_occupation_window
            branch_masks = (band_in_occupation_window(1.0 - f), band_in_occupation_window(f))
        def live_arms(read_set):
            return _transfer_arms(levels[:, summed], mu_ev, read_set, branch_masks)

        if optical:
            outer = levels[:, wfns.slices.sigma]
            exterior_ev = _transfer_reach(live_arms(np.array([outer.min(), outer.max()]) - mu_ev))
        required = np.array([required_abs.min(), required_abs.max()]) - mu_ev
        electron_reach, hole_reach = _transfer_reach(live_arms(required))
        physical_reach = max(electron_reach, hole_reach)
        design_reach = _transfer_reach(live_arms(reads))
    # Retain the native line whenever it already covers the required physical transfers.
    extend = physical_reach > prior_top
    line_count_rule = None
    wide, stretched_slope = False, 0.0
    if tier == 'relaxed':
        line = np.linspace(0.0, prior_top, policy['line_count'])
    elif override is None or not compact:
        held_count = len(recipe['held_line_fractions']) + np.unique(
            np.sqrt(imaginary[[0, -2]] * imaginary[[1, -1]])).size
        placement_reads = reads
        arms = equilibrium
        reach = float(np.max(np.abs(reads)))
        if extend:
            outside = required[(required < reads.min()) | (required > reads.max())]
            placement_reads = np.concatenate((reads, outside))
            arms = live_arms(placement_reads)
            reach = max(float(np.max(np.abs(placement_reads))), physical_reach, max(design_reach))
        line_count, line_count_rule = support_line_count(
            [reach], height, count, held_count, recipe, tier)
        if 'line_resolution' in policy:
            if getattr(config.sigma, 'w_qp_window_given', False):       # only these states are wanted accurately
                reach = max(abs(float(e)) for e in config.sigma.w_qp_window_ev)
            rule = (eta, policy['line_resolution'],
                    shared_real_pole_gates_v1_r3b['normalized_gram_keep']['threshold'], policy['line_site_cap'])
            _, height, line_count_rule = resolved_line(reach, *rule)
            line_count = line_count_rule['count']
            def sites_for(n, spacing=line_count_rule['spacing_ev']):    # a held count n >= the rule's keeps the spacing
                return resolved_line(max(reach, (n - 0.5) * spacing), *rule)[0]
        else:
            def sites_for(n):
                return _support_sites(arms, eta, height, placement_reads, n, recipe, 4001, exact_edge=extend)
        line, line_count_rule = _held_line_sites(
            sites_for, line_count, line_count_rule, support_receipt, support_session,
            minimum_top_ev=physical_reach)
        if 'line_resolution' in policy:         # of the sites taken, which a self-consistent map may have held
            stretched_slope = height / _line_stretch(float(line[-1]), line_count_rule['spacing_ev'] * (len(line) - 0.5))
        if 'line_retained_fraction' in policy:
            # A retained SC line stays wide when the instantaneous transfer range shrinks.
            wide = not narrow and len(line) >= line_count_rule['cap']
            fraction = policy['wide_line_fraction'] if wide else policy['line_retained_fraction']
            if narrow:
                imaginary = imaginary[[0, -1]]
                count = len(imaginary)
                line, subset = _compact_hermite_line(line, _midpoint_height(line, eta), fraction, 1.)
            else:
                # Price the wider frequency line against the original count. The
                # scalar residual can require more sites than this nominal budget.
                native_count, _ = support_line_count(reads, height, count, held_count, recipe, 'production')
                if support_session is not None and support_receipt['status'] != 'initial_reference':
                    if support_receipt['status'] not in ('initial', 'policy_changed'):
                        native_count = max(native_count, support_session.get('native_line_count', 0))
                    support_session['native_line_count'] = native_count
                line_site_budget = math.ceil(policy['wide_line_fraction'] * native_count)
                line, subset = _compact_hermite_line(line, height, fraction,
                                                     recipe['imaginary_count_epsilon'], budget=line_site_budget)
                subset.update(native_line_count=native_count, nominal_budget=line_site_budget)
            line_count_rule = dict(line_count_rule, **subset)
    if override is not None:
        stretched_slope = 0.0
        if override.get('height_ev') is not None:
            height = float(override['height_ev'])
        line = np.asarray(override['line_ev'], dtype=np.float64)
        imaginary = np.asarray(override['imaginary_ev'], dtype=np.float64)
        count = int(imaginary.size)
        umin, umax = float(imaginary[0]), float(imaginary[-1])
        kappa = top / umin
    narrow_height = narrow and (override is None or override['height_ev'] is None)
    if narrow_height:
        height = math.sqrt(height * _midpoint_height(line, eta))
    coverage = {}
    if compact or optical:
        transfer_coverage = dict(empty_max_ev=electron_reach, occupied_max_ev=hole_reach,
                                 max_ev=physical_reach, line_top_ev=float(line[-1]),
                                 beyond_line_ev=max(0.0, physical_reach - float(line[-1])))
        coverage = dict(
            transfer_coverage=transfer_coverage,
            transfer_design=dict(required_reads_ev=[float(required_abs.min()), float(required_abs.max())],
                                 padded_empty_max_ev=design_reach[0], padded_occupied_max_ev=design_reach[1],
                                 equilibrium_top_ev=prior_top,
                                 placement=('explicit' if override is not None else
                                            'extended' if extend else 'equilibrium')))
        if override is not None and transfer_coverage['beyond_line_ev'] > 0.0:
            from common.log import message as _log_msg
            log.warning(
                f"The supplied W line ends at {line[-1]:.6g} eV. Active Sigma denominators "
                f"have resonant transfers up to {physical_reach:.6g} eV.",
                extra=_log_msg(
                    "tangential_w_line_short",
                    found=("W line top", f"{line[-1]:.6g} eV"),
                    needs=f"resonant transfers up to {physical_reach:.6g} eV",
                ),
            )
    mids = 0.5 * (line[:-1] + line[1:])
    held_pairs = [int(np.argmin(abs(mids - (line[0] + fraction*(line[-1] - line[0])))))
                  for fraction in recipe['held_line_fractions']]
    held_line = mids[held_pairs]
    held_imag = np.sqrt(imaginary[[0, -2]] * imaginary[[1, -1]])
    sector_treatment = None
    if photon:
        sector_treatment = _sector_treatment_ceiling(
            census['response_transition_span_ry'], support_session)
    points, role_z, role_codes, distinct_ids, held_flags, support_pairs = [], [], [], [], [], []
    def add(real, imag, role, held, pair=None):
        z = complex(real, imag) / RYD_TO_EV
        if z not in points:
            points.append(z)
        role_z.append(z)
        role_codes.append(ROLE_CODES[role])
        distinct_ids.append(points.index(z))
        held_flags.append(held)
        support_pairs.append([-1, -1] if pair is None else pair)
    slope = policy['wide_height_slope'] if wide else stretched_slope
    def line_height(e):
        if narrow_height:
            return math.hypot(height, max(0., e - physical_reach))
        return math.hypot(height, slope * e) if slope else height
    for i, e in enumerate(line):
        add(e, line_height(e), 'line', False)
    for i, u in enumerate(imaginary):
        add(0.0, u, 'imaginary', False)
    for i, e in enumerate(held_line):
        j = held_pairs[i]
        add(e, line_height(e), 'held_line', True, [j, j+1])
    for i, u in enumerate(held_imag):
        add(0.0, u, 'held_imaginary', True,
            [0, 1] if i == 0 else [count-2, count-1])
    fit_ids = sorted({i for i, held in zip(distinct_ids, held_flags) if not held})
    held_ids = sorted({i for i, held in zip(distinct_ids, held_flags) if held})
    if set(fit_ids) & set(held_ids):
        raise ValueError("GATE tangential_held_exclusion: got: held/training collision; want: disjoint physical IDs; why: held diagnostics must be independent")
    # The operator is the spin-traced charge response [q, mu, mu] on scalar
    # and two-component decks alike (tangential_store.charge_representation).
    n = int(meta.n_rmu)
    # A compact restart authenticates the actual window and any retained SC row.
    # Existing tiers keep their R5 restart identities.
    version, table = RECIPE_VERSION, RECIPE_HASH
    if tier == 'fine':
        version, table = version + '+fine', table_hash(dict(
            policy=_FINE_HASH, line_ev=line.tolist(), imaginary_ev=imaginary.tolist(), height_ev=height, height_slope=slope))
    if compact:
        version = _COMPACT_VERSION + '+' + tier
        table = table_hash(dict(policy=policy_hash, line_ev=line.tolist(),
                                imaginary_ev=imaginary.tolist(), height_ev=height,
                                line_height_slope=slope))
    if narrow_height:
        table = table_hash(dict(base=table, line_height_ev=[line_height(e) for e in (*line, *held_line)]))
    if override is not None:
        version += '+support_sites'
        table = hashlib.sha256((table + '|' + override['text']).encode()).hexdigest()
    if sector_treatment is not None:
        version += '+sector_treatment'
        treatment_identity = {key: sector_treatment[key] for key in (
            'version','ceiling_ry','source_response_span_ry','scope')}
        table = hashlib.sha256((table + '|' + json.dumps(
            treatment_identity, sort_keys=True,
            separators=(',', ':'))).encode()).hexdigest()
    if charge4:
        version += '+charge4'
        table = hashlib.sha256((table + '|four-component-spin-traced-v1').encode()).hexdigest()
    gate_table = (charge4_gates(not census['trs_allowed']) if charge4 else
                  shared_real_pole_gates_v1_r3b if census['trs_allowed'] else
                  shared_real_pole_gates_ordered_v1)
    # Physics parameters (imaginary_width, infinity_width, line_direction_cap,
    # pole_budget) are strictly invariant to device memory budget and rank count P.
    nom_imag = math.ceil(n * policy['imaginary_width_fraction'])
    nom_inf = math.ceil(n * policy['infinity_width_fraction'])
    nom_line = (math.ceil(n * policy['line_direction_cap_fraction'])
                if 'line_direction_cap_fraction' in policy else None)
    nom_pole = (math.ceil(n * policy['pole_budget_fraction'])
                if 'pole_budget_fraction' in policy else None)
    result = {
        'role_codes': dict(ROLE_CODES),
        'recipe_version': version, 'recipe_hash': table,
        'support_sites_override': '' if override is None else override['text'],
        'gate_version': (CHARGE4_GATE_VERSION if charge4 else
                         GATE_VERSION if census['trs_allowed'] else ORDERED_GATE_VERSION),
        'gate_hash': table_hash(gate_table),
        'accuracy': tier, 'accuracy_status': 'NOT_MEASURED',
        'accuracy_reason': 'resolved geometry has no authenticated matching campaign receipt',
        'eta_ev': eta, 'height_ev': height, 'height_ry': height / RYD_TO_EV,
        'plasma_ev': plasma_ry * RYD_TO_EV, 'plasma_ry': plasma_ry,
        'imaginary_top_ev': top,
        'line_ev': line, 'imaginary_ev': imaginary,
        # The Sigma planner reads these from the model header (gw.sigma_box_plan).
        'support_top_ev': float(line[-1]),
        **coverage,
        'support_reads_ev': [float(reads_abs.min()), float(reads_abs.max())],
        'line_count_rule': line_count_rule,
        'held_line_ev': held_line, 'held_imaginary_ev': held_imag,
        'u_min_ev': umin, 'u_max_ev': umax, 'kappa': kappa,
        'z_ry': np.asarray(role_z, dtype=np.complex128),
        'role': np.asarray(role_codes, dtype=np.int8),
        'distinct_id': np.asarray(distinct_ids, dtype=np.int64),
        'held': np.asarray(held_flags, dtype=np.bool_),
        'support_pair': np.asarray(support_pairs, dtype=np.int64),
        'fit_ids': np.asarray(fit_ids, dtype=np.int64),
        'held_ids': np.asarray(held_ids, dtype=np.int64),
        'line_count': len(line), 'imaginary_count': count,
        'unique_evaluations': len(points), 'fit_count': len(fit_ids),
        'held_count': len(held_ids), 'role_count': len(role_codes),
        'n': n, 'direction_cutoff': policy['direction_cutoff'],
        'imaginary_width': nom_imag,
        'infinity_width': nom_inf,
        'line_direction_cap': nom_line,
        'pole_budget': nom_pole,
        'imaginary_direction_floor': policy.get('imaginary_direction_floor'),
        'multiplet_relative_tolerance': recipe['multiplet_relative_tolerance'],
        'bank_rule_tolerance': policy['bank_rule_tolerance'],
        'moment_convention': recipe['moment_convention'], 'census': dict(census),
        'operator_realization': recipe['operator_realization'],
        'U_bytes_per_rank': meta.tangential_capacity.U_bytes_per_rank,
    }
    if compact:
        if not (photon or charge4):
            capped_line = wide and line_count_rule['nominal_budget'] < math.ceil(
                policy['wide_line_fraction'] * line_count_rule['original_count'])
            result['response_time_rule'] = (SHARED_LINE_TIME_RULE if capped_line and not census['partial_at_mu']
                                            else 'shared-packet-projection-v4')
            rules = dict(base=table, time_rule=result['response_time_rule'])
            if census['trs_allowed']:
                result['reciprocal_gram'] = 'measured-phase-charge-v1'
                result['recipe_version'] += '+phase-ports'
                rules['reciprocal_gram'] = result['reciprocal_gram']
            result['recipe_hash'] = table_hash(rules)
            result['density_gram'] = True
        if wide or not census['trs_allowed']:
            # The tighter budget preserves more of a sampling-limited or signed response.
            result['pole_budget'] = min(n, 2 * math.ceil(n * policy['conservative_pole_fraction'] / 2))
        if wide:
            result['line_height_slope'] = slope
    elif tier == 'relaxed' and not (photon or charge4) and float(policy['bank_rule_tolerance']) >= 1.0e-8:
        result['response_time_rule'] = 'shared-packet-projection-v4'
    if optical:
        # Delta E = E-epsilon_m on the empty branch and epsilon_m-E on the
        # occupied branch. Fractional occupations can extend the reach beyond
        # the stated window even when that window is centered on the Fermi level.
        window = config.sigma.w_qp_window_ev
        transfer = max(physical_reach, abs(window[0]), abs(window[1]))
        spec = dict(policy="common_trace", trace_fraction=1.e-3, transfer_ev=transfer,
                    cutoff_ev=transfer + 2 * eta, projection="positive-joint-charge-v1", trim_closure="verified-real-charge-v1",
                    qp_window_ev=list(window), width_ceiling="centroids-with-checked-parent-v1", parent_accuracy=tier,
                    exterior_trace_endpoints_ev=list(exterior_ev), charge_criterion="equal-optical-exterior-v1",
                    parent_recipe_hash=result['recipe_hash'])
        result.update(accuracy=requested_tier, tail_compression=spec,
                      recipe_hash=table_hash(spec), recipe_version=result['recipe_version'] + '+optical-joint-charge-v1')
    if ordered_optical:
        from dataclasses import asdict
        from .tangential_ordered_tail import OrderedOpticalWindow
        from .tangential_ordered_support import POLICY
        window = OrderedOpticalWindow.from_bands(
            config.sigma.w_qp_window_ev, levels[:, wfns.slices.sigma] - mu_ev,
            levels[:, summed] - mu_ev, f, eta_ev=eta, n_centroids=n)
        spec = dict(policy='ordered_nested', physical_support=POLICY, window=asdict(window),
                    exterior_metric='retarded_advanced', parent_accuracy=tier,
                    qp_window_ev=list(config.sigma.w_qp_window_ev),
                    incident_energy_ev=2., parent_pole_budget=2*n,
                    parent_recipe_hash=result['recipe_hash'])
        result.update(accuracy=requested_tier, pole_budget=2*n, tail_compression=spec,
                      density_gram='incident-2eV', recipe_hash=table_hash(spec),
                      recipe_version=result['recipe_version'] + '+ordered-optical-v2')
    if charge4:
        result['charge_operator'] = 'four-component-spin-traced-v1'
    if support_receipt is not None:
        result['support_envelope'] = support_receipt
    if sector_treatment is not None:
        result['sector_pole_treatment'] = sector_treatment
    result['metadata_array_bytes'] = sum(v.nbytes for v in result.values()
                                         if isinstance(v, np.ndarray))
    rules = {
        'support_sites': 'sigma_w_support_sites_ev; "" = the resolver ladder, else explicit line|imaginary eV sites folded into recipe_version/recipe_hash',
        'height': 'h=4*eta', 'eta': 'literal sigma_regularization_ev',
        'plasma': '2*sqrt(4*pi*active_electrons/volume) Ry',
        'imaginary_top': 'L=omega_p+3.5 eV (imaginary ladder only)',
        'line': 'production: strip-law count ceil((max|read-mu|-h) ln(4/eps)/(pi h)) within [18 - imaginary count, 40 - imaginary - held], quantiles of the crossing density of the requested reads; compact retains a Hermite subset with the same endpoints; relaxed 8 sites on [0, max|read-mu|]',
        'support_top': 'largest line site, eV; read by the Sigma planner',
        'support_reads': 'absolute eV extent of the requested reads (E_in +/- the plan pad)',
        'line_direction_cap': 'production, compact, and relaxed ceil(n/16) right singular directions per line support (whole multiplets)',
        'pole_budget': 'production n; compact ceil(3n/4) or even-rounded 15n/16 on capped lines or ordered spectra; relaxed 1.0*n; fine 3n',
        'imaginary': 'log-spaced u_min..u_max; round(log(16*(L/u_min)^2)*log(4000)/(2*pi^2)), min2; tier width ceil(f*n)',
        'held_line': 'adjacent-support midpoint nearest 25%/65% of the line interval; lower-index tie',
        'held_imaginary': 'geometric midpoint of first/last adjacent imaginary pair',
        'u_min': 'max(h,logical gap)', 'u_max': 'max(16 eV,L)', 'kappa': 'L/u_min',
        'infinity': 'ceil(tier infinity fraction*n)', 'direction': 'tier relative singular cutoff',
        'multiplet': 'whole multiplets within relative 1e-6',
        'bank': 'tier-owned Hermite certificate tolerance (1e-8 production/compact, 1e-7 relaxed)',
        'census': 'current full-band occupations, authenticated k weights/capacity; active band top >= mu-15 eV',
        'transfer_coverage': 'maximum positive resonant transfer on each live Sigma branch; beyond_line_ev measures endpoint extrapolation',
        'sector_pole_treatment': 'bispinor-only numerical treatment at twice the chi transition span, held while the current span stays inside it; not a physical pole bound',
        'U_bytes': '16*nk_full*(nspinor*nmu)^2/(Px*Py), logical bytes/rank',
        'metadata': 'sum of replicated metadata array nbytes',
    }
    if narrow:
        rules.update(height=('geometric mean of native and RMS-gap midpoint height, rising beyond the live transfer reach'
                             if narrow_height else 'literal support-list height'),
                     imaginary=('endpoints of the native imaginary ladder' if override is None else 'explicit imaginary sites'),
                     line='fixed three-quarter Hermite subset evaluated at the RMS-gap midpoint height; explicit lists take precedence')
    if support_receipt is not None:
        rules.update(imaginary_top='SC high-water envelope of omega_p+3.5 eV',
                     u_min='SC low-water envelope of max(h,logical gap)',
                     u_max='SC high-water envelope of max(16 eV,L)',
                     support_envelope='current required bounds and retained sampling enclosure; not an interpolation-error certificate')
    receipt = {}
    for key, value in result.items():
        shown = value.tolist() if isinstance(value, np.ndarray) else value
        rule = next((v for prefix, v in rules.items() if key.startswith(prefix)),
                    'canonical role/ID census and versioned recipe; no accuracy inferred from missing evidence')
        log.debug(f'  [tangential recipe {version}] {key}={shown} (rule: {rule})')
        receipt[str(key)] = dict(value=shown, rule=rule)
    log.debug(f'tangential recipe {version}', extra=record(
        'tangential.recipe', version=version, entries=receipt))
    return result
