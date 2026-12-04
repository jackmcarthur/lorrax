"""chi0 rules of the contour-deformation route: the tangential bank's response quadrature on the CD
memory windows, built in the job or precomputed on a CPU node.

Where this sits (docs/dev/cd_frequency_integration.md): :func:`gw.cd.sigma.bank_chi0` evaluates chi0 at
every CD point (imaginary nodes ``i u``; real knots ``j h + i eta`` with their FD-9 ghosts) through
``response_bank.integrate_response_group``.  Its rules come from here, one rule request per CD memory
window (:func:`cd_windows`: the chunks the CD streams evaluate, in stream order), so a window's
Green-pair sweep is that of its own members:

* a window whose points all have ``|Re z| < lo`` (an insulator's imaginary nodes): the bank's
  noncrossing ``minimax.response_laplace_rule`` (ordered, reference ``lo``): positive real times,
  certified on the rounded arrays, independent of Im z.  :func:`_laplace_group` puts its rows on the
  direct stream's slots: forward = even + odd fits ``1/(d - z)``, reverse = even - odd fits
  ``1/(d + z)``.  A point the certificate refuses goes to the bank tree when its pencil is small
  (:data:`CD_FALLBACK_PENCIL_SIZE`; the large-u nodes), else, on a deck whose symmetry service
  authenticated time reversal (the two orientations equal, the odd channel exactly zero), to the
  even-only rule; otherwise the run refuses (GATE cd_chi0_rule_unfit);
* every other window (the real knots): ``response_bank.response_quadrature`` with that window as its
  request and the CD rule options -- ``minimax.ResponseGroupTree`` at :data:`CD_RULE_CAPACITY` nodes
  and the mass gate :func:`cd_max_kappa`, on the host pencils -- halved where a window does not fit.

Sampled errors are accepted against the tolerance exactly as in the bank; only the node capacity and
the coefficient-mass gate are the CD's own (the bank's defaults are untouched).

Band windows (deck ``cd_chi0_band_windows = auto``; :func:`band_windows`, :func:`band_plan`): a real-knot
window's pair space is split by band ranges into a crossing window (valence x low empty bands, the pairs
whose transitions can reach the window's points) and remote windows (valence x high empty bands; semicore
x every empty band), every remote transition above max|Re z| + ``cd_chi0_remote_margin_ev``.  The
crossing window takes the closed-form imaginary-time rule ``minimax.response_imaginary_rule`` on its own
interval, each remote window the Laplace rule on its own interval (:func:`_laplace_group`), and every
group runs on the same direct stream with its window's band weights, references and band ranges
(:func:`stream_rules`).  The windows' band weights partition f u exactly, so their sum is the whole
window's chi0.  ``off`` (the default) is the route above, bitwise.

Precompute: ``python -m gw.cd.chi0_rules`` builds the same rules from the energy table and the CD
geometry and writes them with their identity (:func:`rule_identity`); a CD run given
``cd_chi0_rules_file`` loads them and refuses any mismatch (GATE cd_chi0_rules_identity).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

from common.units import RYD_TO_EV

#: Layout version of the rule file and its identity.
RULES_VERSION = "cd_chi0_rules_v1"
#: Default largest node count of one CD shared set (the host pencil's rank; rows padded to twice it).
#: The bank's own is ``minimax.RESPONSE_RULE_CAPACITY`` = 192; the ZnO pricing note (v3) projects
#: 669 (408-1060) nodes for a 34 eV top knot at eta = 0.25 eV.  Deck key ``cd_chi0_rule_capacity``.
CD_RULE_CAPACITY = 1088
#: The CD coefficient-mass gate admits rounding up to this share of the tolerance: kappa * eps <=
#: share * tol (the bank's 5000 is kappa * eps = 1.1e-12, i.e. 1e-4 of its production 1e-8).
CD_KAPPA_ROUNDING_SHARE = 1e-2
#: A point the Laplace certificate refuses takes the bank tree when its pencil has at most this many
#: samples (the real-knot windows' pencils are 16,619 on the ZnO deck: ~44 GB of host memory).
CD_FALLBACK_PENCIL_SIZE = 20000
#: ``cd_chi0_remote_margin_ev`` default: a remote band window's lowest transition exceeds the chunk's
#: max |Re z| by more than this (eV), which bounds the Laplace rule's degree (ratio (hi + R)/(lo - R)).
CD_REMOTE_MARGIN_EV = 4.0
#: Band-window kinds, in group order (``band_window`` of a rule group indexes :func:`band_plan`'s defs).
BAND_WINDOW_KINDS = ("crossing", "remote_valence", "remote_semicore")
#: Largest exponent a masked band of a kind's union band range may reach on a band window's stream,
#: max Re t * (e - refs) (its weight is an exact zero; the exponential must stay finite).
CD_MASKED_EXPONENT_MAX = 300.0
_PLAN_KEYS = ("lo", "hi", "decay_rate", "amplitude", "metallic", "reference")
_SLICED = ("value", "derivative", "sampled_error", "coefficient_mass")


def cd_max_kappa(tolerance):
    """The CD mass gate: the bank's ``minimax.RESPONSE_MAX_KAPPA``, or larger where kappa * eps <= 1 % of tol."""
    import minimax
    return max(float(minimax.RESPONSE_MAX_KAPPA),
               CD_KAPPA_ROUNDING_SHARE * float(tolerance) / float(np.finfo(np.float64).eps))


def cd_rule_options(tolerance, capacity=None):
    """``minimax.ResponseGroupTree`` options of the CD real-knot windows."""
    return dict(capacity=int(CD_RULE_CAPACITY if capacity is None else capacity),
                max_kappa=cd_max_kappa(tolerance))


# ------------------------------------------------------------------------------- CD points and windows
def cd_windows(u_ry, h_ry, eta_ry, J_pad, chunk_i, chunk_r, ghosts):
    """The point arrays of every CD chunk, exactly as ``gw.cd.sigma`` evaluates them.

    ``u_ry`` is the padded imaginary-node table (``n_imag_pad`` entries).  Returns ``(imag, real)``:
    ``imag[c] = 1j * u_ry[c0:c0 + chunk_i]``; ``real[0]`` the knots ``-ghosts .. chunk_r + ghosts - 1``
    and ``real[c]`` (c > 0) the knots ``j0 + ghosts .. j0 + chunk_r + ghosts - 1`` (the rolling
    FD-9 ghosts), each ``h_ry * j + 1j * eta_ry``.
    """
    u_ry = np.asarray(u_ry, dtype=np.float64)
    imag = [1j * u_ry[c0:c0 + int(chunk_i)] for c0 in range(0, u_ry.size, int(chunk_i))]
    real = []
    for j0 in range(0, int(J_pad), int(chunk_r)):
        first = j0 - ghosts if j0 == 0 else j0 + ghosts
        real.append(float(h_ry) * np.arange(first, j0 + int(chunk_r) + ghosts) + 1j * float(eta_ry))
    return imag, real


def window_members(imag, real):
    """Distinct points (first-seen order) and each window's members (indices into the points).

    A point repeated inside or across windows (the padded imaginary nodes) belongs to the first
    window that evaluates it; a window left without members is dropped.
    """
    index, windows = {}, []
    for kind, chunks in (("imag", imag), ("real", real)):
        for c, chunk in enumerate(chunks):
            members = []
            for z in np.asarray(chunk, dtype=np.complex128).ravel().tolist():
                if complex(z) not in index:
                    index[complex(z)] = len(index)
                    members.append(index[complex(z)])
            if members:
                windows.append(dict(kind=kind, chunk=c, members=members))
    return np.asarray(list(index), dtype=np.complex128), windows


# ------------------------------------------------------------------------------- band windows
def band_windows(energy, f, u, z, margin_ry):
    """Band windows of one CD chunk: crossing, remote valence x high empty, remote semicore x every empty.

    ``energy``, ``f``, ``u`` [nk, nb] (Ry; the response support's band table and sample weights on the
    full or wedge k grid, an insulator: the occupied bands [o0, o1) lie below the empty bands [e0, e1));
    ``z`` the chunk's points (Ry); ``margin_ry`` > 0.  With R = max |Re z|:

    * empty cut c: the first empty band whose lowest energy exceeds E_VBM + R + margin (``E_c``);
    * semicore s: the leading occupied bands whose highest energy lies below E_CBM - (R + margin).

    Returns window dicts ``kind``, ``occ`` = [b0, b1), ``emp`` = [b0, b1) (half-open band ranges), ``lo``,
    ``hi`` (Ry: the window's transition interval over every k pair), ``refs`` = [max occupied energy, min
    empty energy] (so refs[1] - refs[0] = lo), ``reach`` = R.  Kinds present: crossing [s, o1) x [e0, c);
    remote_valence [s, o1) x [c, e1); remote_semicore [o0, s) x [e0, e1).  Every (occupied, empty) band
    pair lies in exactly one window (the partition), and every remote window has lo > R + margin.
    """
    energy, f, u = (np.asarray(a, dtype=np.float64) for a in (energy, f, u))
    occ = np.flatnonzero(np.any(f != 0, axis=0))
    emp = np.flatnonzero(np.any(u != 0, axis=0))
    if (not occ.size or not emp.size or not np.array_equal(occ, np.arange(occ[0], occ[-1] + 1))
            or not np.array_equal(emp, np.arange(emp[0], emp[-1] + 1)) or occ[-1] >= emp[0]):
        raise ValueError("GATE cd_chi0_band_windows: got: occupied/empty band supports that overlap or are not "
                         "contiguous; want: an insulator (the occupied bands below the empty bands, no band in "
                         "both); why: the windows are band ranges whose products partition f u")
    o0, o1, e0, e1 = int(occ[0]), int(occ[-1]) + 1, int(emp[0]), int(emp[-1]) + 1
    low, high = energy.min(axis=0), energy.max(axis=0)          # per band over k (star-invariant)
    vbm, cbm = float(high[o0:o1].max()), float(low[e0:e1].min())
    reach = float(np.abs(np.asarray(z, dtype=np.complex128).real).max())
    cut = reach + float(margin_ry)
    s = o0
    while s < o1 and high[s] < cbm - cut:
        s += 1
    c = e0
    while c < e1 and not low[c] - vbm > cut:
        c += 1

    def window(kind, oa, ob, ea, eb):
        top, bottom = float(high[oa:ob].max()), float(low[ea:eb].min())
        return dict(kind=kind, occ=[oa, ob], emp=[ea, eb], lo=bottom - top,
                    hi=float(high[ea:eb].max() - low[oa:ob].min()), refs=[top, bottom], reach=reach)
    out = []
    if s < o1 and e0 < c:
        out.append(window("crossing", s, o1, e0, c))
    if s < o1 and c < e1:
        out.append(window("remote_valence", s, o1, c, e1))
    if o0 < s:
        out.append(window("remote_semicore", o0, s, e0, e1))
    return out


def band_plan(wfns, meta, support, points, windows, pid, margin_ry, *, route="cd"):
    """The band windows of every real-knot CD window: ``dict(margin_ry, defs, per_window, ranges)``.

    A CD window whose points all have |Re z| < lo keeps the whole-interval Laplace route and has no band
    windows.  ``defs`` are the distinct :func:`band_windows` dicts (``reach`` dropped); ``per_window``
    ``[[window index, [def indices]], ...]``; ``ranges`` ``{kind: [[o0, o1], [e0, e1]]}`` the union band
    ranges of each kind (compiled into that kind's direct stream; a window's bands outside its own ranges
    carry exact-zero weight).  Deterministic in the energy table, so it is part of the rule identity.
    """
    from gw import response_bank as rb
    if route != "cd" or pid["decay_rate"] != 0.0 or pid["metallic"] or not pid["lo"] > 0.0:
        raise ValueError("GATE cd_chi0_band_windows: got: a metallic / decaying response support or the bank "
                         "route; want: an insulating support on the CD windows; why: the windows split an "
                         "insulator's occupied and empty bands")
    f, u = np.asarray(support["f"]), np.asarray(support["u"])
    energy = rb.response_weights(wfns, meta)[0][:, :f.shape[-1]]
    points = np.asarray(points, dtype=np.complex128)
    defs, per_window, key = [], [], {}
    for i, w in enumerate(windows):
        z = points[list(w["members"])]
        if np.all(np.abs(z.real) < pid["lo"]):
            continue
        ids = []
        for bw in band_windows(energy, f, u, z, margin_ry):
            k = (bw["kind"], tuple(bw["occ"]), tuple(bw["emp"]))
            if k not in key:
                key[k] = len(defs)
                defs.append({k2: v for k2, v in bw.items() if k2 != "reach"})
            ids.append(key[k])
        per_window.append([int(i), ids])
    ranges = {}
    for d in defs:
        r = ranges.setdefault(d["kind"], [list(d["occ"]), list(d["emp"])])
        r[0] = [min(r[0][0], d["occ"][0]), max(r[0][1], d["occ"][1])]
        r[1] = [min(r[1][0], d["emp"][0]), max(r[1][1], d["emp"][1])]
    return dict(margin_ry=float(margin_ry), defs=defs, per_window=per_window, ranges=ranges)


def _band_extent(wfns, meta, support):
    """Per-band (lowest, highest) energy over k (Ry), each [nb]: the support's band table."""
    from gw import response_bank as rb
    energy = np.asarray(rb.response_weights(wfns, meta)[0])[:, :np.asarray(support["f"]).shape[-1]]
    return energy.min(axis=0), energy.max(axis=0)


def _masked_exponent_check(groups, window, ranges, extent):
    """GATE: a band of the kind's union range outside ``window`` keeps a finite exponential on its stream.

    The stream runs every band of ``ranges`` with factors exp((e_v - refs[0]) t) (occupied) and
    exp(-(e_c - refs[1]) t) (empty); bands outside the window have exact-zero weight, so only their
    exponent max Re t * excess must stay below :data:`CD_MASKED_EXPONENT_MAX` (imaginary times: 0).
    """
    low, high = extent
    (oa, ob), (ea, eb) = ranges
    top, bottom = window["refs"]
    excess = max([0.0] + [float(high[b] - top) for b in range(oa, ob)] + [float(bottom - low[b]) for b in range(ea, eb)])
    for g in groups:
        reach = float(np.max(np.asarray(g["t"]).real, initial=0.0)) * excess
        if reach > CD_MASKED_EXPONENT_MAX:
            raise ValueError(f"GATE cd_chi0_band_windows: got: a masked band exponent {reach:.4g} on the "
                             f"{window['kind']} window (occ {window['occ']} x emp {window['emp']}); want: <= "
                             f"{CD_MASKED_EXPONENT_MAX:g}; why: the kind's union band range streams masked bands "
                             "whose exponentials must stay finite (0 x inf is NaN)")


def _imaginary_cover(points, members, window, rel_tol, node_capacity, max_kappa):
    """Crossing-window groups: ``minimax.response_imaginary_rule`` on ``members``, halved where a pole fails."""
    import minimax
    z = points[list(members)]
    rule = minimax.response_imaginary_rule(window["lo"], window["hi"], z, rel_tol=rel_tol,
                                           node_capacity=node_capacity, max_kappa=max_kappa)
    if rule is not None:
        return [dict(rule, members=[int(m) for m in members], provider="imaginary")], []
    if len(members) == 1:
        return [], list(members)
    half = len(members) // 2
    a, ra = _imaginary_cover(points, members[:half], window, rel_tol, node_capacity, max_kappa)
    b, rb_ = _imaginary_cover(points, members[half:], window, rel_tol, node_capacity, max_kappa)
    return a + b, ra + rb_


# ------------------------------------------------------------------------------- identity
def _star_sha(table):
    """sha256 of the distinct k rows: equal for a wedge table and its star-unfolded copy."""
    rows = np.unique(np.ascontiguousarray(np.asarray(table, dtype=np.float64)), axis=0)
    return hashlib.sha256(rows.tobytes()).hexdigest()


def sample_plan(wfns, meta, points, *, mu_ry, tolerance):
    """The bank sample plan of the CD points, and the census tables it is built from.

    ``partial_at_mu`` follows ``tangential_recipe.bind_tangential_census``: some partially occupied
    band crosses mu across the k census.
    """
    from common.collectives import gather_to_host
    stop = int(wfns.slices.b4_logical) - int(wfns.slices.b0)
    energy = np.asarray(gather_to_host(wfns.enk), dtype=np.float64)[:, :stop]
    occupied = np.asarray(gather_to_host(wfns.occ), dtype=np.float64)[:, :stop]
    crossing = (energy.min(axis=0) <= mu_ry) & (energy.max(axis=0) >= mu_ry)
    partial = np.any((occupied > 0.0) & (occupied < 1.0), axis=0)
    count = min(int(meta.b_id_4_chi_user), int(wfns.slices.b4_logical)) - int(wfns.slices.b0)
    plan = dict(z_ry=points, distinct_id=np.arange(points.size), held=np.zeros(points.size, dtype=bool),
                role=np.full(points.size, "cd_point"), bank_rule_tolerance=float(tolerance),
                census=dict(mu_ry=float(mu_ry), partial_at_mu=bool(np.any(partial & crossing))))
    return plan, energy[:, :count], occupied[:, :count]


def plan_identity(support, metallic):
    """The rule plan's scalars as ``response_bank.response_quadrature`` snaps them (no held session)."""
    from gw.sigma_box_plan import snap_outward
    lo, hi = snap_outward(support["lo"] - 0., 1., -1), snap_outward(support["hi"] + 0., 1., +1)
    decay = snap_outward(support["decay_rate"], 1., -1)
    return dict(lo=float(lo), hi=float(hi), decay_rate=float(decay),
                amplitude=float(snap_outward(support["amplitude"], 1., +1)), metallic=bool(metallic),
                reference=0. if decay else float(lo))


def rule_identity(energy, occupied, points, windows, plan, tolerance, options, route, band=None):
    """What the rules are a function of; a loaded file must match every entry.

    ``band`` (:func:`band_plan`, band-window rules only) adds the ``band_windows`` entry and the route
    ``cd-windowed``; without it the identity is the whole-interval route's, unchanged.
    """
    extra = {} if band is None else dict(band_windows=band)
    return dict(version=RULES_VERSION, route=route if band is None else "cd-windowed", tolerance=float(tolerance),
                **extra,
                options={k: float(v) for k, v in sorted((options or {}).items())},
                plan={k: plan[k] for k in _PLAN_KEYS}, points=int(points.size),
                points_sha256=hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest(),
                energies_sha256=_star_sha(energy), occupations_sha256=_star_sha(occupied),
                windows=[[w["kind"], int(w["chunk"]), [int(m) for m in w["members"]]] for w in windows])


def check_identity(got, want):
    """Refuse a rule file built for another deck, tolerance, z set or code layout."""
    bad = [k for k in want if got.get(k) != want[k]]
    if bad:
        detail = "; ".join(f"{k}: file {str(got.get(k))[:80]} vs run {str(want[k])[:80]}" for k in bad)
        raise ValueError(f"GATE cd_chi0_rules_identity: got: a rule file whose {', '.join(bad)} differ ({detail}); "
                         "want: the rules of this run's energies, tolerance, CD points and windows; why: the "
                         "nodes are a function of all of them (rebuild with python -m gw.cd.chi0_rules)")


# ------------------------------------------------------------------------------- Laplace windows
def _laplace_group(points, members, plan, rel_tol, node_capacity, ordered=True):
    """``minimax.response_laplace_rule`` on ``members``, as one direct-stream group (see module doc)."""
    import minimax
    z = points[list(members)]
    rule = minimax.response_laplace_rule(plan["lo"], plan["hi"], z, rel_tol=rel_tol, ordered=ordered,
                                         reference_ry=plan["reference"])
    t = np.asarray(rule["t"], dtype=np.float64)
    if t.size > node_capacity:
        raise ValueError(f"Laplace rule of {t.size} nodes exceeds the node capacity {node_capacity}")
    even, deven = np.asarray(rule["projection_value"]), np.asarray(rule["projection_derivative"])
    odd = np.asarray(rule["odd_projection_value"]) if ordered else np.zeros_like(even)
    dodd = np.asarray(rule["odd_projection_derivative"]) if ordered else np.zeros_like(deven)
    shape = (len(members), 2, int(node_capacity))
    value, derivative = np.zeros(shape, complex), np.zeros(shape, complex)
    value[:, 0, :t.size], value[:, 1, :t.size] = even + odd, even - odd
    derivative[:, 0, :t.size], derivative[:, 1, :t.size] = deven + dodd, deven - dodd
    times = np.zeros(int(node_capacity), complex)
    times[:t.size] = t
    bound = float(rule["certificate"]["maximum_bound"])
    mass = np.stack([z.imag[:, None] * np.abs(value).sum(-1), z.imag[:, None] ** 3 * np.abs(derivative).sum(-1)],
                    axis=-1)
    return dict(t=times, value=value, derivative=derivative, count=int(t.size),
                sampled_error=np.full((len(members), 2, 2), bound), coefficient_mass=mass,
                members=[int(m) for m in members], reference_ry=plan["reference"],
                provider="laplace" if ordered else "laplace_even", node_digest=rule.get("node_digest"))


def _laplace_cover(points, members, plan, rel_tol, node_capacity, ordered=True):
    """Laplace groups over ``members``, halved where the certificate refuses; also the refused points."""
    try:
        return [_laplace_group(points, members, plan, rel_tol, node_capacity, ordered)], []
    except (RuntimeError, ValueError, ArithmeticError):
        if len(members) == 1:
            return [], list(members)
        half = len(members) // 2
        a, ra = _laplace_cover(points, members[:half], plan, rel_tol, node_capacity, ordered)
        b, rb_ = _laplace_cover(points, members[half:], plan, rel_tol, node_capacity, ordered)
        return a + b, ra + rb_


# ------------------------------------------------------------------------------- build / stream
def _parallel_rule_map(jobs, solve_one, *, serial: bool = False):
    """Evaluate independent rule-build ``jobs`` round-robin across MPI ranks.

    Returns ``[solve_one(job) for job in jobs]`` in exact deterministic order.
    Runs locally without collectives when ``serial=True``, ``process_count() <= 1``,
    or ``len(jobs) <= 1``.  Otherwise each rank solves ``idx % world == rank``
    and exchanges pickled results via ``common.collectives.all_gather_processes``,
    re-raising the lowest-index exception identically on every rank.
    """
    from common.collectives import all_gather_processes, process_count, process_rank

    n = len(jobs)
    world = int(process_count())
    if serial or world <= 1 or n <= 1:
        return [solve_one(job) for job in jobs]

    rank = int(process_rank())
    local_results = []
    for idx in range(rank, n, world):
        try:
            local_results.append((idx, True, solve_one(jobs[idx])))
        except Exception as exc:  # noqa: BLE001 -- re-raised deterministically on every rank
            local_results.append((idx, False, (type(exc), str(exc))))

    blob = pickle.dumps(local_results, protocol=pickle.HIGHEST_PROTOCOL)
    lengths = np.asarray(
        all_gather_processes(np.asarray([len(blob)], dtype=np.int64)), dtype=np.int64
    ).reshape(-1)
    max_len = max(int(lengths.max()), 1)
    padded = np.zeros(max_len, dtype=np.uint8)
    if blob:
        padded[:len(blob)] = np.frombuffer(blob, dtype=np.uint8)
    gathered = np.asarray(all_gather_processes(padded), dtype=np.uint8)

    ordered = [None] * n
    first_err = None
    for r in range(world):
        raw = bytes(gathered[r, :int(lengths[r])].tobytes())
        for idx, ok, payload in pickle.loads(raw):
            if ok:
                ordered[idx] = payload
            elif first_err is None or idx < first_err[0]:
                first_err = (idx, payload)
    if first_err is not None:
        exc_type, msg = first_err[1]
        raise exc_type(msg)
    return ordered


def build_rules(wfns, meta, points, windows, *, mu_ry, tolerance, slots, capacity=None,
                time_reversal=False, route="cd", serial=False, build=None, band_windows=False,
                margin_ry=None, print_fn=print):
    """The rule payload of ``windows`` (see module doc) and the bank support it was built on.

    ``band_windows`` (deck ``cd_chi0_band_windows = auto``) builds every real-knot window as band-window
    groups (:func:`band_plan` with ``margin_ry``, default :data:`CD_REMOTE_MARGIN_EV`): the crossing
    window by ``minimax.response_imaginary_rule``, each remote window by the Laplace rule (even-only on
    a time-reversal deck where the ordered certificate refuses); every group carries ``band_window``
    (index into the payload's ``band_windows.defs``).  Off, the payload is the whole-interval route's.

    ``route="bank"`` is the bank's own single request over every point (no Laplace windows, the bank's
    capacity and gate).  ``serial`` builds the pencil windows one request at a time (per-window wall
    clock for the census) instead of in one ``_gather_group_rules`` round over every process.
    ``build`` (indices into ``windows``; default all) restricts the build to those windows, a partial
    (census) payload; the identity always lists every window.
    """
    import minimax
    from gw import response_bank as rb
    EV = float(RYD_TO_EV)
    points = np.asarray(points, dtype=np.complex128)
    if not points.size or not np.all(np.isfinite(points)) or not np.all(points.imag > 0):
        raise ValueError("GATE cd_chi0_points: got: an empty, nonfinite or non-causal CD point set; want: "
                         "finite points with Im z > 0; why: the bank rule fits upper-half-plane evaluations")
    if getattr(meta, "tangential_response_rules", None) is not None:
        raise ValueError("GATE cd_chi0_session: got: a held tangential rule session on meta; want: none; "
                         "why: the CD rule must neither reuse nor overwrite the bank's held-map rules")
    plan, energy, occupied = sample_plan(wfns, meta, points, mu_ry=mu_ry, tolerance=tolerance)
    receipt = {"correlation_count": 0}
    support = rb.response_support(wfns, meta, plan, receipt, print_fn=print_fn)
    pid = plan_identity(support, plan["census"]["partial_at_mu"])
    options = {} if route == "bank" else cd_rule_options(tolerance, capacity)
    node_capacity = 2 * int(options.get("capacity", minimax.RESPONSE_RULE_CAPACITY))
    rel_tol = float(tolerance) / pid["amplitude"]
    margin = CD_REMOTE_MARGIN_EV / EV if margin_ry is None else float(margin_ry)
    band = band_plan(wfns, meta, support, points, windows, pid, margin, route=route) if band_windows else None
    ident = rule_identity(energy, occupied, points, windows, pid, tolerance, options, route, band=band)
    laplace_ok = route == "cd" and pid["decay_rate"] == 0.0 and pid["lo"] > 0.0
    built = list(range(len(windows))) if build is None else sorted(int(i) for i in build)
    chosen = [windows[i] for i in built]
    lap = [w for w in chosen if laplace_ok and np.all(np.abs(points[w["members"]].real) < pid["lo"])]
    pen = [w for w in chosen if w not in lap]
    seconds = {}
    groups, fallback, even, refused = [], [], [], []
    expected = _expected_cover(ident, built)
    if band is not None:
        per = dict((i, ids) for i, ids in band["per_window"])
        extent = _band_extent(wfns, meta, support)
        started = time.monotonic()
        band_jobs = [(i, g) for i in built for g in per.get(i, [])]

        def _solve_band_job(job):
            i, g = job
            d, members = band["defs"][g], list(windows[i]["members"])
            if d["kind"] == "crossing":
                got, rest = _imaginary_cover(points, members, d, rel_tol, node_capacity, options["max_kappa"])
            else:
                plan_w = dict(lo=d["lo"], hi=d["hi"], reference=d["lo"])
                got, rest_even = _laplace_cover(points, members, plan_w, rel_tol, node_capacity, True)
                rest = []
                if rest_even and time_reversal:
                    more, rest = _laplace_cover(points, rest_even, plan_w, rel_tol, node_capacity, False)
                    got += more
                elif rest_even:
                    rest = rest_even
            if rest:
                zs = ", ".join(f"{complex(points[m]) * EV:.4g}" for m in rest[:8])
                raise ValueError(
                    f"GATE cd_chi0_rule_unfit: got: {len(rest)} CD point(s) (z/eV: {zs}) of window "
                    f"{windows[i]['kind']}:{windows[i]['chunk']} that the {d['kind']} band window's rule refuses "
                    f"(bands occ {d['occ']} x emp {d['emp']}, interval [{d['lo'] * EV:.4g}, {d['hi'] * EV:.4g}] eV, "
                    f"tolerance {tolerance:g}, node capacity {node_capacity}); want: a certified rule per band "
                    "window; why: chi0 has one provider, the bank quadrature (decide: a larger capacity or margin)")
            _masked_exponent_check(got, d, band["ranges"][d["kind"]], extent)
            return [dict(r, band_window=int(g)) for r in got]

        for chunk_groups in _parallel_rule_map(band_jobs, _solve_band_job, serial=serial):
            groups += chunk_groups
        seconds["band_windows"] = time.monotonic() - started
        pen = []
    started = time.monotonic()

    def _solve_lap_window(w):
        got, rest = _laplace_cover(points, list(w["members"]), pid, rel_tol, node_capacity, True)
        w_fallback, w_even = [], []
        for m in rest:
            size = minimax.ResponseGroupTree(pid["lo"], pid["hi"], points[[m]], rel_tol=rel_tol,
                                             decay_rate=pid["decay_rate"]).size((0,))
            (w_fallback if size <= CD_FALLBACK_PENCIL_SIZE else w_even).append(m)
        return got, w_fallback, w_even

    for got, w_fb, w_ev in _parallel_rule_map(lap, _solve_lap_window, serial=serial):
        groups += got
        fallback += w_fb
        even += w_ev
    if even:
        if not time_reversal:
            refused = even
        else:
            got, refused = _laplace_cover(points, even, pid, rel_tol, node_capacity, False)
            groups += got
    if refused:
        zs = ", ".join(f"{complex(points[m]) * EV:.4g}" for m in refused[:8])
        raise ValueError(
            f"GATE cd_chi0_rule_unfit: got: {len(refused)} CD point(s) (z/eV: {zs}{' ...' if len(refused) > 8 else ''}) "
            f"that the ordered Laplace rule refuses at tolerance {tolerance:g} and whose pencils exceed "
            f"{CD_FALLBACK_PENCIL_SIZE} samples; time reversal {'authenticated' if time_reversal else 'not authenticated'} "
            "(the even-only rule needs it); want: a certified bank rule at every point; why: chi0 has one provider, "
            "the bank quadrature (decide: even-only rule, a floored u, or a remapped imaginary rule)")
    seconds["laplace"] = time.monotonic() - started
    requests = [list(w["members"]) for w in pen] + ([fallback] if fallback else [])
    pencil_groups, rules = [], None
    started = time.monotonic()
    if route == "bank":
        batches = [None]                       # the bank's own request: response_groups over every point
    else:
        batches = [[r] for r in requests] if serial else ([requests] if requests else [])
    for i, batch in enumerate(batches):
        t0 = time.monotonic()
        try:
            rules = rb.response_quadrature(meta, plan, receipt, support, group_size=int(slots),
                                           print_fn=print_fn, requests=batch, rule_options=options)
        except ValueError as exc:
            raise ValueError(
                f"GATE cd_chi0_rule: got: the bank response rule refused a CD window ({exc}); interval "
                f"[{pid['lo'] * EV:.4g}, {pid['hi'] * EV:.4g}] eV, tolerance {tolerance:g}, options {options}; "
                "want: a rule meeting cd_chi0_rule_tolerance at every point; why: chi0 has one provider, the "
                "bank quadrature (its pencil grows like (hi - lo) / min Im z)") from exc
        if serial:
            seconds[f"request_{i}"] = time.monotonic() - t0
        pencil_groups += [dict(g, provider="pencil") for g in rules["plan"]["rule_groups"]]
        drift = [k for k in _PLAN_KEYS if rules["plan"][k] != pid[k]]
        if drift:
            raise ValueError(f"GATE cd_chi0_rules_plan: response_quadrature's plan {drift} differs from "
                             "chi0_rules.plan_identity; want: one snapping rule (update plan_identity)")
    seconds["pencil"] = time.monotonic() - started
    groups = pencil_groups + groups
    if _covered(groups) != expected:
        raise ValueError("GATE cd_chi0_rules_cover: the rule groups do not cover every built point (and band "
                         "window) exactly once")
    payload = dict(identity=ident, plan=pid, rule_groups=groups, seconds=seconds,
                   requests=[[int(m) for m in r] for r in requests], built=built,
                   partial=len(built) != len(windows))
    payload["census"] = census_rows(points, windows, groups, seconds if serial else None, requests,
                                    band_defs=None if band is None else band["defs"])
    return payload, support


def _covered(groups):
    """Sorted (point, band window) pairs of ``groups``; -1 marks a whole-band group."""
    return sorted((int(m), -1 if g.get("band_window") is None else int(g["band_window"]))
                  for g in groups for m in g["members"])


def _expected_cover(identity, built):
    """The (point, band window) pairs the rules of windows ``built`` must cover once each (see :func:`_covered`)."""
    per = dict((int(i), ids) for i, ids in identity.get("band_windows", {}).get("per_window", []))
    return sorted((int(m), int(g)) for i in built for m in identity["windows"][i][2] for g in (per.get(int(i)) or [-1]))


def stream_rules(payload, support, slots, band_window=None):
    """The ``rules`` dict ``integrate_response_group`` reads (``response_quadrature``'s return layout).

    ``band_window`` (an index into the identity's ``band_windows.defs``) gives that window's stream: f
    [nk, nb] kept on its occupied bands and u on its empty bands (exact zeros elsewhere, so the windows'
    f u products partition the whole one), refs = [max occupied, min empty] energy (Ry) of the window,
    plan lo/hi its interval and reference = lo (no gauge shift), band_ranges its kind's union ranges.
    """
    if band_window is not None:
        band = payload["identity"]["band_windows"]
        d = band["defs"][int(band_window)]
        f, u = np.asarray(support["f"]), np.asarray(support["u"])
        fw, uw = np.zeros_like(f), np.zeros_like(u)
        fw[..., d["occ"][0]:d["occ"][1]] = f[..., d["occ"][0]:d["occ"][1]]
        uw[..., d["emp"][0]:d["emp"][1]] = u[..., d["emp"][0]:d["emp"][1]]
        plan = dict(payload["plan"], lo=float(d["lo"]), hi=float(d["hi"]), reference=float(d["lo"]))
        ranges = tuple(tuple(int(b) for b in r) for r in band["ranges"][d["kind"]])
        return dict(plan=plan, slots=int(slots), f=fw, u=uw, refs=np.array(d["refs"], dtype=np.float64),
                    band_ranges=ranges)
    refs = np.array(support["refs"], dtype=np.float64, copy=True)
    if payload["plan"]["decay_rate"]:
        refs[:] = support["mu"]
    return dict(plan=dict(payload["plan"]), slots=int(slots), f=support["f"], u=support["u"], refs=refs,
                band_ranges=support["band_ranges"])


def census_rows(points, windows, groups, seconds=None, requests=None, band_defs=None):
    """One row per rule group: window, band window, provider, points, z ranges (eV), nodes, sampled error, kappa.

    ``band_window`` is the group's band-window kind and band ranges (``band_defs``), or ``all``.
    """
    EV = float(RYD_TO_EV)
    label = {}
    for w in windows:
        for m in w["members"]:
            label[int(m)] = f"{w['kind']}:{w['chunk']}"
    wall = {}
    if seconds and requests:
        for i, r in enumerate(requests):
            for m in r:
                wall[int(m)] = seconds.get(f"request_{i}")
    rows = []
    for g in groups:
        z = points[list(g["members"])]
        bw = g.get("band_window")
        bw = "all" if bw is None or band_defs is None else (
            f"{band_defs[bw]['kind']}:occ{band_defs[bw]['occ'][0]}-{band_defs[bw]['occ'][1]}"
            f":emp{band_defs[bw]['emp'][0]}-{band_defs[bw]['emp'][1]}")
        rows.append(dict(window=label.get(int(g["members"][0]), "?"), band_window=bw,
                         provider=g.get("provider", "pencil"),
                         points=len(g["members"]), re_ev_min=float(z.real.min() * EV),
                         re_ev_max=float(z.real.max() * EV), im_ev_min=float(z.imag.min() * EV),
                         im_ev_max=float(z.imag.max() * EV), nodes=int(g["count"]),
                         sampled_error=float(np.max(g["sampled_error"])),
                         kappa=float(np.max(g["coefficient_mass"])),
                         request_wall_s=wall.get(int(g["members"][0]))))
    return rows


# ------------------------------------------------------------------------------- files
def save_rules(path, payload):
    """Write the payload (pickle) and its census beside it (``.census.csv``); returns the file sha256."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    os.replace(tmp, path)
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    with open(path + ".sha256", "w") as fh:
        fh.write(sha + "\n")
    rows = payload.get("census") or []
    if rows:
        with open(path + ".census.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return sha


def load_rules(path, *, allow_partial=False):
    """Read a complete rule file (sha256 sidecar checked when present).

    ``allow_partial`` admits a partial (``--windows`` census) build; only an instrument run of
    ``LORRAX_CD_STOP_AFTER`` passes it, and ``gw.cd.sigma.bank_chi0`` then refuses any point of an
    unbuilt window (GATE cd_chi0_rule_unbuilt).
    """
    with open(path, "rb") as fh:
        data = fh.read()
    side = path + ".sha256"
    if os.path.exists(side):
        want = open(side).read().split()[0]
        if hashlib.sha256(data).hexdigest() != want:
            raise ValueError(f"GATE cd_chi0_rules_file: {path} does not match its sha256 sidecar")
    payload = pickle.loads(data)
    if payload.get("identity", {}).get("version") != RULES_VERSION:
        raise ValueError(f"GATE cd_chi0_rules_file: {path} is not a {RULES_VERSION} rule file")
    if payload.get("partial") and not allow_partial:
        raise ValueError(f"GATE cd_chi0_rules_file: {path} is a partial (census) build; merge every window first")
    return payload


def merge_payloads(parts):
    """One complete payload from partial builds of the same identity (``--windows`` subsets)."""
    base = parts[0]["identity"]
    for p in parts[1:]:
        check_identity(p["identity"], base)
    groups, built, census, seconds = [], set(), [], {}
    for p in parts:
        groups += p["rule_groups"]
        built |= set(p["built"])
        census += p["census"]
        seconds.update({f"{k}@{len(seconds)}": v for k, v in p["seconds"].items()})
    every = range(len(base["windows"]))
    if (built != set(every) or _covered(groups) != _expected_cover(base, every)
            or sorted(int(m) for w in base["windows"] for m in w[2]) != list(range(base["points"]))):
        raise ValueError("GATE cd_chi0_rules_cover: the merged parts do not cover every CD window (and band "
                         "window) exactly once")
    return dict(identity=base, plan=parts[0]["plan"], rule_groups=groups, seconds=seconds,
                built=sorted(built), census=census, requests=[], partial=False)


# ------------------------------------------------------------------------------- precompute CLI
def _energies(args):
    from file_io.commit_state import open_h5_settled
    if args.energies:
        energy = np.load(args.energies)
    else:
        import h5py
        with open_h5_settled(args.wfn, "r") as fh:
            energy = np.asarray(fh["mf_header/kpoints/el"])[0]
    energy = np.asarray(energy, dtype=np.float64)
    if args.occupations:
        occ = np.asarray(np.load(args.occupations), dtype=np.float64)
    elif args.nocc:
        occ = np.zeros_like(energy)
        occ[:, :int(args.nocc)] = 1.0
    else:
        import h5py
        with open_h5_settled(args.wfn, "r") as fh:
            occ = np.asarray(fh["mf_header/kpoints/occ"], dtype=np.float64)[0]
    return energy, occ


def precompute(argv=None):
    """CLI: build (or merge) the CD chi0 rules of one deck geometry; see ``--help``."""
    ap = argparse.ArgumentParser(prog="python -m gw.cd.chi0_rules", description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--energies", help="energy table [nk, nb] (Ry), .npy: the WFN wedge or the full BZ")
    src.add_argument("--wfn", help="WFN .h5 (mf_header/kpoints/el and occ, spin 0)")
    ap.add_argument("--occupations", help="occupation table [nk, nb], .npy (default: the WFN's, or --nocc)")
    ap.add_argument("--nocc", type=int, default=0, help="step occupations: the lowest NOCC bands full")
    ap.add_argument("--nb-chi", type=int, required=False, help="screening bands (b_id_4_chi_user)")
    ap.add_argument("--b0", type=int, default=0)
    ap.add_argument("--b4-logical", type=int, default=0, help="logical band count (default: the table's)")
    ap.add_argument("--mu-ev", type=float, default=None, help="chemical potential (default: midgap)")
    ap.add_argument("--eta-ev", type=float, default=0.25, help="sigma_regularization_ev")
    ap.add_argument("--knot-step-ev", type=float, default=0.0625, help="cd_knot_step_ev")
    ap.add_argument("--imaginary-nodes", type=int, default=96, help="cd_imaginary_nodes")
    ap.add_argument("--knots", type=int, default=0, help="J, the live knot count of the run's geometry line")
    ap.add_argument("--reach-ev", type=float, default=0.0, help="cd_residue_reach_ev (J = ceil(reach/h) + 2)")
    ap.add_argument("--ndev", type=int, default=0, help="P, the run's device count")
    ap.add_argument("--nq-irr", type=int, default=0)
    ap.add_argument("--nk", type=int, default=0, help="full k count")
    ap.add_argument("--n-packed", type=int, default=0, help="packed centroid count")
    ap.add_argument("--knot-chunk", type=int, default=0, help="cd_knot_chunk (0 = the tile planner)")
    ap.add_argument("--tolerance", type=float, default=1e-8, help="cd_chi0_rule_tolerance")
    ap.add_argument("--capacity", type=int, default=CD_RULE_CAPACITY, help="cd_chi0_rule_capacity")
    ap.add_argument("--time-reversal", action="store_true", help="the deck's SymMaps.trs_allowed")
    ap.add_argument("--band-windows", choices=("off", "auto"), default="off",
                    help="cd_chi0_band_windows: auto splits each real-knot window into crossing/remote band windows")
    ap.add_argument("--remote-margin-ev", type=float, default=CD_REMOTE_MARGIN_EV,
                    help="cd_chi0_remote_margin_ev: remote band windows start this far above max |Re z| (eV)")
    ap.add_argument("--windows", default="all", help="all, or a comma list of imag:C / real:C / real:-1 (census)")
    ap.add_argument("--merge", nargs="+", help="merge partial rule files into --out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.merge:
        parts = [pickle.load(open(p, "rb")) for p in args.merge]
        payload = merge_payloads(parts)
        print(json.dumps(dict(out=args.out, sha256=save_rules(args.out, payload), groups=len(payload["rule_groups"]))))
        return 0
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    from types import SimpleNamespace
    from gw.cd.rule import tan_mapped_gauss_rule
    from gw.cd.sigma import GH, cd_chunk_plan
    EV = float(RYD_TO_EV)
    energy, occ = _energies(args)
    nb = energy.shape[1]
    b4 = int(args.b4_logical or nb)
    nb_chi = int(args.nb_chi or b4)
    occ_band = occ[:, :b4]
    if args.mu_ev is None:
        vbm = float(energy[:, :b4][occ_band > 0.5].max())
        cbm = float(energy[:, :b4][occ_band <= 0.5].min())
        mu = 0.5 * (vbm + cbm)
    else:
        mu = float(args.mu_ev) / EV
    h, eta = float(args.knot_step_ev) / EV, float(args.eta_ev) / EV
    if args.knots:
        J = int(args.knots)
    elif args.reach_ev > 0:
        J = int(np.ceil(float(args.reach_ev) / EV / h)) + 2
    else:
        ap.error("give --knots (the run's J) or --reach-ev")
    if not (args.ndev and args.nq_irr):
        ap.error("give --ndev and --nq-irr (the chunk is rounded to the (q, z) divisibility of P)")
    nq_pad = -(-int(args.nk or args.nq_irr) // int(args.ndev)) * int(args.ndev)
    chunk_i, chunk_r, n_imag_pad, J_pad = cd_chunk_plan(int(args.n_packed or 0), int(args.nq_irr), nq_pad,
                                                        int(args.ndev), int(args.imaginary_nodes), J,
                                                        int(args.knot_chunk))
    u_all = np.asarray(tan_mapped_gauss_rule(int(args.imaginary_nodes), eta * EV)[0]) / EV
    u = np.concatenate([u_all, np.full(n_imag_pad - u_all.size, u_all[-1])])
    imag, real = cd_windows(u, h, eta, J_pad, chunk_i, chunk_r, GH)
    points, windows = window_members(imag, real)
    pick = list(range(len(windows)))
    if args.windows != "all":
        keys = {f"{w['kind']}:{w['chunk']}": i for i, w in enumerate(windows)}
        last = max(w["chunk"] for w in windows if w["kind"] == "real")
        keys["real:-1"] = keys[f"real:{last}"]
        pick = sorted({keys[k.strip()] for k in args.windows.split(",")})
    wfns = SimpleNamespace(enk=jax.numpy.asarray(energy), occ=jax.numpy.asarray(occ),
                           slices=SimpleNamespace(b0=int(args.b0), b4_logical=b4))
    meta = SimpleNamespace(b_id_4_chi_user=nb_chi)
    slots = max(chunk_i, chunk_r + 2 * GH)
    sub = [windows[i] for i in pick]
    print(json.dumps(dict(J=J, J_pad=J_pad, chunk_imag=chunk_i, chunk_real=chunk_r, n_imag_pad=n_imag_pad,
                          points=int(points.size), windows=len(windows), building=[f"{w['kind']}:{w['chunk']}" for w in sub],
                          mu_ev=mu * EV, tolerance=args.tolerance, capacity=args.capacity,
                          band_windows=args.band_windows, remote_margin_ev=args.remote_margin_ev)), flush=True)
    payload, _ = build_rules(wfns, meta, points, windows, mu_ry=mu, tolerance=float(args.tolerance), slots=slots,
                             capacity=int(args.capacity), time_reversal=bool(args.time_reversal), serial=True,
                             build=pick, band_windows=args.band_windows == "auto",
                             margin_ry=float(args.remote_margin_ev) / EV)
    sha = save_rules(args.out, payload)
    for row in payload["census"]:
        print(json.dumps(row), flush=True)
    print(json.dumps(dict(out=args.out, sha256=sha, partial=payload["partial"], groups=len(payload["rule_groups"]),
                          seconds=payload["seconds"])), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(precompute())
