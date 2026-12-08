"""Rank-zero, human-readable GW calculation report.

This is the scientific output of ``gwjax``.  It intentionally does not echo
library inventories, per-rank messages, HDF5 implementation details or the
driver's historical diagnostic prose.  Those remain available behind the one
driver-wide ``LORRAX_DEBUG_PRINT`` switch and in the launcher's own log.
"""

from __future__ import annotations

import os
import re

import numpy as np

from common.production_report import ProductionReport
from common.report_blocks import (
    LABEL, Message, TimingRow, fixed, kv_lines, table_lines, timing_lines, underline,
    wrap_value)
from common.scientific_output import band_range as _code_band_range
from common.units import RYD_TO_EV
from . import quadrature_log
from .gw_config import qp_solver_semantics, sigma_requested_edges_ev


# Stable role labels for the driver's closing file table, at most about 40
# columns so the table stays aligned.  They name the energy definition (the
# diagonal on the fixed DFT states) rather than a method inferred from ``eqpN``.
EQP0_FILE_ROLE = "QP energies, zeroth order (eqp0)"
EQP1_FILE_ROLE = "QP energies, linearized (eqp1)"
QP_ROTATIONS_FILE_ROLE = "QP rotations, full matrix"
QP_WFN_FILE_ROLE = "QP wavefunctions, full matrix"


def band_range(lo: int, hi: int) -> str:
    """A zero-based half-open band interval as band numbers: ``1-3``, or ``3``
    for one band (``common.scientific_output.band_range`` otherwise)."""
    if int(hi) - int(lo) == 1:
        return str(int(hi))
    return _code_band_range(lo, hi)


#: What each self-energy ansatz is: its short name and its METHOD sentence.
_MODE_METHOD = {
    "x_only": ("bare exchange", "bare exchange only (Sigma_x): no screening"),
    "cohsex": ("COHSEX", "static COHSEX: screened exchange plus Coulomb hole at omega = 0"),
    "gn_ppm": ("GN-PPM", "Godby-Needs plasmon-pole GW, one pole per element"),
    "hl_ppm": ("HL-PPM", "Hybertsen-Louie plasmon-pole GW"),
    "mpa": ("MPA", "full-frequency GW, elementwise multipole model of W"),
    "tangential": ("tangential", "full-frequency GW, tangential model of W"),
}
_DIM_EFFECT = {
    3: "3D bulk: no Coulomb truncation",
    2: "2D slab: Coulomb truncated along z",
    1: "1D wire: Coulomb truncated in the plane",
    0: "0D: Coulomb truncated in every direction",
}
#: Where the q->0 head's response comes from, by ``wcoul0_source``.
_HEAD_SOURCE = {
    "s_tensor": "from dipole.h5",
    "epshead": "from the epsilon head",
}
_SC_HEAD_EFFECT = {
    "parallel_transport": "head velocity with Sigma from the links",
    "dft_velocity": "head on the QP-rotated DFT velocity (dipole.h5)",
    "off": "the q->0 head is not updated between maps",
}
#: The deck section the GW driver reads (``gw_config._read_input_section``).
_DECK_SECTION = "cohsex"
_DECK_KEY = re.compile(r"^\s*([A-Za-z_][\w.\-]*)\s*=\s*(.*?)\s*$")
_DECK_HEAD = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")


def deck_flags(path) -> list[tuple[str, str]]:
    """Every ``key = value`` the deck at ``path`` sets in its GW section, as
    written and in its order (``#`` starts a comment); empty when the file
    cannot be read.  The INPUT FLAGS echo: no default is listed."""
    rows, seen, section = [], set(), None
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return []
    sections = [m.group(1).lower() for m in map(_DECK_HEAD.match, lines) if m]
    wanted = _DECK_SECTION if _DECK_SECTION in sections else (sections[0] if sections else None)
    for line in lines:
        body = line.split("#", 1)[0]
        head = _DECK_HEAD.match(body)
        if head:
            section = head.group(1).lower()
            continue
        if wanted is not None and section != wanted:
            continue
        match = _DECK_KEY.match(body)
        if match and match.group(1) not in seen:
            seen.add(match.group(1))
            rows.append((match.group(1), match.group(2)))
    return rows


def stored_w0_row(config) -> str | None:
    """What the ISDF tensor file's ``W0_qmunu`` holds when it is not Sigma's W.

    ``None`` on ``w_rpa`` (the stored W(0) is Sigma's static W).  Under the
    resolvent diagrams the stage persists the Dyson RPA W(0) before the
    resolvent runs and never stores the resolvent's W
    (``gw.screening.driver_persists_w0``), so every later consumer of the
    file (BSE direct term, TD-aGW, fine-grid long-range model, epsmat and
    bsemat exports, downfold) reads the RPA W(0).
    """
    if not config.compute_mode.needs_screening or not bool(
            getattr(config, "write_restart_tensors", True)):
        return None
    diagrams = config.screening.diagrams.value
    if diagrams == "w_bse":
        rung = ("W0_qmunu is the RPA W(0) the ladder used as its direct rung "
                "(screening_diagrams = w_rpa), the default of every reader")
        if config.compute_mode.is_pole_route:
            return rung + ("; the ladder W of this Sigma is not stored on this "
                           "route, so a BSE, TD-aGW or export from this ISDF "
                           "tensor file reads the RPA W(0)")
        return rung + ("; the ladder W(0) of this Sigma is stored beside it "
                       "(W0_ladder_qmunu), read by a BSE or TD-aGW run under "
                       "bse_screening_diagrams = w_bse")
    if diagrams == "w_rpa_resolvent":
        return ("the Dyson RPA W(0) (W0_qmunu screening_diagrams = w_rpa); the "
                "resolvent's W is not stored")
    return None


def method_rows(config) -> list[tuple[str, str]]:
    """The METHOD block: what this run computes, in plain sentences, from the
    resolved configuration (no key names, no sources)."""
    mode, solver = config.compute_mode.value, config.qp_solver.value
    short, what = _MODE_METHOD.get(mode, (mode, mode))
    sc = solver == "self_consistent"
    rows = [("calculation", f"self-consistent QSGW with {short}: G, W and Sigma rebuilt "
                            "from each map's states" if sc else
                            f"one-shot {short} (Sigma at E_DFT), not self-consistent"),
            ("self-energy", what),
            ("QP Hamiltonian", qp_solver_semantics(solver).description)]
    if not sc and config.compute_mode.is_dynamic:
        rows.append(("QP solver", "one-shot DFT with band extrapolation: the Sigma_c band "
                     "sum is extrapolated past its last band"
                     if bool(config.sigma.band_extrapolation) else
                     "one-shot DFT; the Sigma_c band sum stops at its last band"))
    if config.compute_mode.needs_screening:
        diagrams = config.screening.diagrams.value
        screening = {"w_rpa": "RPA screened Coulomb interaction (Dyson series in chi0)",
                     "w_bse": "BSE-screened Coulomb interaction (electron-hole ladder in W)",
                     "w_rpa_resolvent": "RPA screened Coulomb interaction from the "
                                        "resolvent route (check of the ladder machinery)",
                     }.get(diagrams, diagrams)
        if getattr(config.screening, "source", "compute") == "bgw_epsmat":
            screening = ("BerkeleyGW's epsilon projected on zeta, read from the ISDF tensor "
                         "file (screening_source = bgw_epsmat; no chi0, no Dyson solve)")
        omega_p = float(getattr(getattr(config, "ppm", None), "omega_p", 0.0) or 0.0) * RYD_TO_EV
        screening += {
            "gn_ppm": f"; W at z = 0 and z = i {omega_p:.2f} eV for GN-PPM",
            "hl_ppm": f"; W at z = 0 and z = {omega_p:.2f} eV for HL-PPM",
            "cohsex": "; W at z = 0",
            "mpa": "; W on the tangential frequency samples",
            "tangential": "; W on the tangential frequency samples",
        }.get(mode, "")
        rows.append(("screening", screening))
        stored = stored_w0_row(config)
        if stored is not None:
            rows.append(("stored W(0)", stored))
    head = config.head.correction.value
    source = str(config.head.wcoul0_source)
    if getattr(config.screening, "source", "compute") == "bgw_epsmat":
        source = "bgw_eps0mat"
    rows.append(("q->0 head", "off: no q->0 cell term" if head == "off" else
                 f"{head} ({'local fields' if head == 'full' else 'no local fields'}), "
                 + {"s_tensor": "S tensor from dipole.h5",
                    "epshead": "from the epsilon head",
                    "bgw_eps0mat": "BerkeleyGW's eps^-1_00(q0) at each W frequency",
                    }.get(source, f"source {source}")))
    dim = int(config.sys_dim)
    rows.append(("Coulomb", _DIM_EFFECT.get(dim, f"{dim}D")))
    if config.bispinor:
        from common.four_current_model import (
            PAULI_FOUR_CURRENT_REPRESENTATION, PAULI_FOUR_CURRENT_SUMMARY)
        rows.append(("bispinor", "charge + transverse current; bispinor_gw = "
                     + config.bispinor_gw.value))
        rows.append(("bispinor carrier",
                     f"{PAULI_FOUR_CURRENT_REPRESENTATION}: "
                     f"{PAULI_FOUR_CURRENT_SUMMARY}"))
        from .gw_config import bispinor_transverse_terms_stamp
        rows.append(("bispinor transverse terms",
                     bispinor_transverse_terms_stamp(config)))
        from common.bispinor_diag import active_switches
        _diag = active_switches()
        if _diag is not None:
            rows.append(("bispinor DIAG", _diag + " (not a production run)"))
    if sc:
        dsc = bool(config.density_self_consistent)
        rows.append(("Hartree", "V_H rebuilt from each map's density" if dsc else
                     "V_H fixed at the DFT density: a comparison mode, not production QSGW"))
        head_update = str(config.sc.head_update)
        rows.append(("q->0 head update", _SC_HEAD_EFFECT.get(head_update, head_update)))
    elif (not bool(config.no_degen_averaging)
          and "degen_avg_tol_ry" in frozenset(getattr(config, "raw_input_keys", ()) or ())):
        tol = float(config.degen_avg_tol_ry)
        rows.append(("degenerate sets", f"reported diagonals averaged within "
                                        f"{tol * RYD_TO_EV:.2g} eV"))
    if mode in ("mpa", "tangential"):
        rows.append(("MPA sampling", f"frequency sampling exponent "
                                     f"{float(config.mpa.sampling_alpha):g}"))
    return rows


def restart_line(config, tensors_file) -> str:
    """One-line restart summary for the METHOD block."""
    name = os.path.join("tmp", os.path.basename(str(tensors_file))) if tensors_file else "-"
    if config.restart:
        return f"from {name} (reuse zeta and V(q))"
    text = "fresh fit of zeta and V(q)"
    if bool(getattr(config, "write_restart_tensors", False)):
        text += f"; writes {name}"
    return text


def _fmt_mem_gib(n_bytes: float) -> str:
    """Right-aligned GiB or MiB compact string for fixed-width QC tables."""
    gib = float(n_bytes) / float(1 << 30)
    if abs(gib) >= 1.0:
        return f"{gib:.2f} GiB"
    return f"{float(n_bytes) / float(1 << 20):.1f} MiB"


def _fmt_headroom_gib(headroom_bytes: float) -> str:
    """Signed GiB headroom string (+28.16 GiB / -2.40 GiB)."""
    gib = float(headroom_bytes) / float(1 << 30)
    sign = "+" if gib >= 0.0 else "-"
    return f"{sign}{abs(gib):.2f} GiB"


def _clip_col(text: str, width: int) -> str:
    """Clip ``text`` to ``width`` characters with an ASCII ellipsis when needed."""
    s = str(text)
    return s if len(s) <= width else s[: max(1, width - 3)] + "..."


def memory_budget_table_lines(
    *,
    nk: int,
    nq_irr: int,
    nb_sigma: int,
    nb_chi: int,
    n_mu: int,
    nspinor: int,
    mesh_shape: tuple[int, int],
    budget_bytes: float,
    linalg: str,
    platform: str = "CUDA",
    ngkmax: int = 0,
    tile_bytes: int = 2 << 30,
    force_distributed_qp: bool = False,
    n_parent: int | None = None,
    sys_dim: int = 3,
    compute_mode: str = "gn_ppm",
    fft_grid: tuple[int, int, int] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    trs_allowed: bool = True,
    n_pole: int = 0,
    persist_w0: bool = True,
    include_hartree: bool = False,
) -> tuple[list[str], list[dict]]:
    """Build quantum-chemistry-style MEMORY & ROUTING PLAN ASCII tables (<= 92 cols).

    Pure analytic estimator reusing :mod:`gw.stage_inventory`'s calibrated per-stage
    units and routing formulas (``n_parent`` centroid faces, Stage 1 ``zeta C``/``eigh``/
    ``mu-batch``/``V(q)``, Coulomb all-q validation, Stage 2 ``chi0`` axis/face banks +
    ``acc0`` + ``W`` Dyson + ``persist_w0``, Stage 3 ``fit_ppm`` + ``axis``/``face`` banks
    + ``Sigma`` sweep, and QP Hamiltonian).  Generalizes cleanly across CUDA, ROCm, and
    CPU without clamping stage peaks to ``budget_bytes``.  Returns ``(lines, planned_routes)``.
    """
    from . import stage_inventory as inv

    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    nk = max(1, int(nk))
    n_par = max(1, int(n_parent)) if n_parent is not None else nk
    nq = max(1, int(nq_irr))
    nb_s = max(1, int(nb_sigma))
    nb_c = max(1, int(nb_chi))
    mu_raw = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    budget = max(1.0, float(budget_bytes))
    tile = float(tile_bytes)
    layout = str(linalg).strip().lower()
    mode = str(compute_mode or "gn_ppm").strip().lower()
    is_tangential = mode in ("mpa", "tangential")
    is_ppm = mode in ("gn_ppm", "hl_ppm")
    dim = int(sys_dim)
    nV = 2 if dim == 2 else 1
    single_dist_thresh = 1.5 * tile  # 3.0 GiB (matches distrib_la.plan)
    c128 = 16.0
    q_per_rank = (nq + ranks - 1) // ranks
    ng = int(ngkmax) if int(ngkmax) > 0 else max(mu_raw * 4, 1)
    fft_ok = bool(fft_grid and len(fft_grid) == 3 and all(int(x) > 0 for x in fft_grid))
    kgrid_ok = bool(kgrid and len(kgrid) == 3 and all(int(x) > 0 for x in kgrid))
    fft_t = tuple(int(x) for x in fft_grid) if fft_ok else (1, 1, 1)
    kgrid_t = tuple(int(x) for x in kgrid) if kgrid_ok else (nk, 1, 1)

    deck = inv.Deck(
        nk=nk, n_parent=n_par, nq=nq, ns=ns, nb=nb_c, nb_qp=nb_s, ng=ng,
        fft=fft_t, nmu=mu_raw, kgrid=kgrid_t, trs=bool(trs_allowed), sys_dim=dim,
        n_pole=int(n_pole), compute_mode=mode, persist_w0=bool(persist_w0),
    )
    u = inv._units(deck, ranks)
    mu, nb_pad = int(u["mu"]), int(u["nb"])
    M, QM, F, PsiG, n2 = u["M"], u["QM"], u["F"], u["PsiG"], u["n2"]
    ctx1, ctx2 = inv._platform_contexts(platform)
    tiles_mesh = (mu_raw % px == 0 and mu_raw % py == 0)

    # 1. Resident WFN & ISDF carriers (two face-sharded centroid faces on n_parent + nV * V(q))
    s1_bytes = nV * QM + F
    s1_scale = "O(1)"
    s1_tensor = f"2*psi(npar={n_par},b,mu)/P + {nV}*V(q)"

    # 2. Stage 1: ISDF load, zeta C, zeta factor B (eigh), zeta mu-batch, V(q)
    # When linalg="distributed", budget already withholds distributed_context (ctx1),
    # while second_context (ctx2) is charged inside memory.room() at runtime.
    ctx1_pending = 0.0 if layout == "distributed" else ctx1
    load_b = 4.0 * PsiG + F
    cct_b = PsiG + F + QM + (nk + n_par) * (ns ** 2) * M + F
    factor_loc_b = PsiG + F + 2.0 * QM + 5.5 * q_per_rank * n2
    factor_dist_b = PsiG + F + 2.0 * QM + (3 * nq + 2) * M + ctx1_pending
    if layout == "distributed":
        factor_b, factor_scale, factor_lbl = factor_dist_b, "O(1)", "zeta B eigh (dist + ctx)"
    elif layout == "local":
        factor_b = factor_loc_b
        factor_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
        factor_lbl = "zeta B eigh (local 5.5*n2)"
    else:
        if factor_loc_b <= budget:
            factor_b = factor_loc_b
            factor_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
            factor_lbl = "zeta B eigh (local 5.5*n2)"
        else:
            factor_b, factor_scale, factor_lbl = factor_dist_b, "O(1)", "zeta B eigh (dist + ctx)"

    q_pad = inv._pad(nq, ranks)
    if fft_ok:
        z_plan = inv.zeta_plan(deck, ranks, budget=budget)
        mubatch_b = float(z_plan.min_config_bytes)
        vq_b = 2.0 * QM + F + 6.0 * c128 * q_pad * mu * z_plan.g_tile / ranks
    else:
        mubatch_b = PsiG + F + 2.0 * tile
        g_tile_est = max(1, min(ng, int(tile // max(1.0, 6.0 * c128 * q_pad * mu / ranks))))
        vq_b = 2.0 * QM + F + 6.0 * c128 * q_pad * mu * g_tile_est / ranks

    s2_bytes, s2_scale, s2_tensor = max(
        (
            (load_b, "O(1)", "ISDF psi(G) load (4*PsiG+F)"),
            (cct_b, "O(1)", "zeta C_q pair products"),
            (factor_b, factor_scale, factor_lbl),
            (mubatch_b, "O(1)", "zeta mu-batch (route G)"),
            (vq_b, "O(1)", "V(q) panel GEMM (B+V+g_tile)"),
        ),
        key=lambda row: row[0],
    )

    # 3. Stage 1b: Canonical Coulomb all-q validation
    val_w = inv.validation_width(deck, ranks, budget=budget)
    s3_val_bytes = QM + F + inv.VALIDATION_PER_Q * val_w * M
    s3_val_scale = "O(1)"
    s3_val_tensor = f"all-q check ({val_w}q x 4M) + V,psi"

    # Room beside ambient carriers for dense LA route planning
    room = max(0.0, budget - s1_bytes)

    # 4. Stage 2a: chi0 (axis/face banks + acc0) & W.slice_to_ibz
    chi = inv.chi0_route(deck, ranks, budget=budget, tile_bytes=int(tile), mesh_shape=(px, py))
    chi_b = float(chi["residents"] + chi["xla"])
    w_slice_b = nV * QM + F + nk * M + QM
    if chi_b >= w_slice_b:
        s4_chi_bytes = chi_b
        s4_chi_scale = "O(sqrt(P))" if (chi["layout"] == "axis" and ranks > 1) else "O(1)"
        s4_chi_tensor = f"chi0 {chi['layout']} banks + acc0({nk}M)"
    else:
        s4_chi_bytes = w_slice_b
        s4_chi_scale = "O(1)"
        s4_chi_tensor = f"acc0 [{nk},mu,mu]/P + IBZ slice"

    # 5. Stage 2b: W Dyson (1-round local vs q-chunked distributed + LU ws + ctx) & persist_w0
    from .w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room, dyson_route_prices
    from lxkit import memory as _lx_mem

    dyson_contexts = ctx1_pending + ctx2
    alloc_room_est = max(0.0, budget - 3.0 * QM - F)
    qc = dyson_q_chunk(mu, nq, ranks, budget, contexts=dyson_contexts,
                       allocator_room=alloc_room_est)
    import warnings as _warnings
    try:
        d_room = dyson_room(mu, nq, ranks, budget, dyson_contexts, alloc_room_est, q_chunk=qc)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            lu_ws = (dyson_lu_workspace(mu, px, py, platform=platform, room=d_room) if ranks > 1
                     else _lx_mem.Term(source="one rank"))
    except ValueError:
        lu_ws = None
    except RuntimeError:
        # Under LORRAX_MEMORY_STRICT=1, vendor rows outside their calibrated range raise
        # GATE memory_unpriced; preflight estimation degrades cleanly to 0 vendor ws.
        lu_ws = _lx_mem.Term(source="preflight: outside calibrated vendor range")
    loc_p, dist_p = dyson_route_prices(
        mu, nq, ranks, _lx_mem.Term(dyson_contexts, source="contexts"), lu_ws, q_chunk=qc)
    beside_b = F + (nV - 1) * QM
    dyson_local_total = float(loc_p.bytes()) + beside_b
    dyson_dist_total = float(dist_p.bytes()) + beside_b if lu_ws is not None else dyson_local_total
    dyson_local_ws = max(0.0, dyson_local_total - s1_bytes)
    single_eigh_ws = float(8 * c128 * mu * mu)
    coul_local_ws = float(max(1, q_per_rank) * 8 * c128 * mu * mu)

    dyson_local_ok = (
        (layout == "local" or tiles_mesh)
        and dyson_local_ws <= room
        and not (nq < ranks and single_eigh_ws > single_dist_thresh and layout != "local")
    )
    coul_local_ok = (
        (layout == "local" or tiles_mesh)
        and coul_local_ws <= room
        and not (nq < ranks and single_eigh_ws > single_dist_thresh and layout != "local")
    )
    if dyson_local_ok or lu_ws is None:
        w_dyson_b = dyson_local_total
        w_dyson_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
        w_dyson_lbl = f"local Dyson 1-round (5*n2+3QM)"
        dyson_route = "local-batch"
        dyson_reason = (f"fits <= {_fmt_mem_gib(room)}" if dyson_local_ok
                        else f"no dist LU; local ws {_fmt_mem_gib(dyson_local_ws)} > room")
    else:
        w_dyson_b = dyson_dist_total
        w_dyson_scale = "O(1)"
        w_dyson_lbl = f"dist Dyson qc={qc}/{nq} + LU+ctx"
        dyson_route = "distributed-face"
        dyson_reason = (f"ws {_fmt_mem_gib(dyson_local_ws)} > room"
                        if dyson_local_ws > room else "nq < P, ws > 3 GiB")
    coul_route = "local-batch" if coul_local_ok else "distributed-face"
    coul_reason = (f"fits <= {_fmt_mem_gib(room)}" if coul_local_ok
                   else f"ws {_fmt_mem_gib(coul_local_ws)} > room")

    persist_b = (nV * QM + (2 if is_ppm else 1) * QM + F + QM) if persist_w0 else 0.0
    if persist_b > w_dyson_b:
        s5_w_bytes, s5_w_scale, s5_w_tensor = persist_b, "O(1)", "persist_w0 (V+W+F+1QM slab)"
    else:
        s5_w_bytes, s5_w_scale, s5_w_tensor = w_dyson_b, w_dyson_scale, w_dyson_lbl

    # 6. Tangential Gram/Ritz reduction (route plan always computed; stage row shown for mpa/tangential)
    r_est = mu if mu <= 256 else min(mu, max(64, (mu // 4 // max(px, py)) * max(px, py)))
    r_est = max(1, r_est)
    ritz_local_ws = float(q_per_rank * (10 * r_est * r_est + 4 * mu * r_est) * c128 + (32 << 20))
    ritz_face_ws = float(nq * (4 * r_est * r_est + 2 * mu * r_est) * c128) / ranks + (32 << 20)
    ritz_local_ok = (
        (layout == "local" or tiles_mesh)
        and ritz_local_ws <= room
        and not (nq < ranks and (8 * c128 * r_est * r_est) > single_dist_thresh and layout != "local")
    )
    if ritz_local_ok:
        s_ritz_bytes = s1_bytes + ritz_local_ws
        s_ritz_scale = "O(1)"
        s_ritz_tensor = f"local Gram/Ritz [{q_per_rank},R,R]"
        ritz_route = "local-batch"
        ritz_reason = "fits room (1 a2a in/out)"
    else:
        s_ritz_bytes = s1_bytes + ritz_face_ws
        s_ritz_scale = "O(1)"
        s_ritz_tensor = "face Gram/Ritz [q,R/Px,R/Py]"
        ritz_route = "distributed-face"
        ritz_reason = f"ws {_fmt_mem_gib(ritz_local_ws)} > room"

    # 7. Stage 3: Sigma (GN-PPM fit, axis/face psi banks, tau sweep, Hartree)
    sig_sum = inv.sigma_sum_layout(deck, ranks, budget=budget, mesh_shape=(px, py))
    sig_res = float(sig_sum["residents"])
    fit_ppm_b = (sig_res + 3.0 * QM) if is_ppm else 0.0
    sig_bank_b = sig_res + (3.5 * QM if is_ppm else 0.0) + float(sig_sum["psi_bytes"])
    sig_bank_scale = sig_sum["scale"]
    sig_bank_lbl = (f"fit_ppm + {sig_sum['layout']} psi banks" if is_ppm
                    else f"Sigma {sig_sum['layout']} psi banks")

    if kgrid_ok and fft_ok:
        sig_new = inv._sigma_new(deck, ranks, static=(mode in ("x_only", "cohsex")))
        sig_tau_b = sig_res + sig_new + (0.04 * nk * nq * M if is_ppm else 0.0)
    else:
        sig_tile_ws = min(tile, c128 * n_par * nb_s * mu * ns / ranks)
        sig_out_b = c128 * nk * nb_s * nb_s / ranks
        sig_tau_b = sig_res + sig_tile_ws + sig_out_b + (0.04 * nk * nq * M if is_ppm else 0.0)

    sig_candidates = [
        (sig_tau_b, "O(1)", "Sigma tau sweep (TILE pass)"),
        (sig_bank_b, sig_bank_scale, sig_bank_lbl),
    ]
    if is_ppm:
        sig_candidates.append((fit_ppm_b, "O(1)", "fit_ppm (W pair + 3*QM)"))
    if include_hartree and fft_ok:
        from .qsgw_density import DENSITY_BOX_COPIES, density_band_chunk
        from runtime.tiles import tile_units
        n_r = int(fft_t[0] * fft_t[1] * fft_t[2])
        nb_h = inv._pad(nb_s, ranks)
        nb_loc = nb_h // ranks
        sphere = c128 * n_par * nb_h * ns * ng / ranks
        d_chunk = density_band_chunk(n_loc=nb_loc, k_tile=1, ns=ns, n_grid=n_r)
        density_b = DENSITY_BOX_COPIES * c128 * d_chunk * ns * n_r
        per_band = 4.0 * c128 * ns * n_r
        sw_chunk = -(-nb_loc // -(-nb_loc // tile_units(per_band, nb_loc)))
        sweep_b = 4.0 * c128 * nb_loc * ns * inv._pad(ng, ranks) + 2.0 * c128 * nb_h * nb_h + per_band * sw_chunk
        sig_candidates.append((sig_res + sphere + max(density_b, sweep_b), "O(1)", "Sigma Hartree (sphere+box)"))

    s_sig_bytes, s_sig_scale, s_sig_tensor = max(sig_candidates, key=lambda row: row[0])

    # 8. QP Hamiltonian diagonalization
    qp_rep_ws = 3.0 * c128 * nk * nb_s * nb_s
    qp_small_host = (nb_s <= 128 and qp_rep_ws <= float(32 << 20) and not force_distributed_qp)
    if qp_small_host:
        s_qp_bytes = qp_rep_ws
        s_qp_scale = "O(P)" if nb_s > 128 else "O(1)"
        s_qp_tensor = f"replicated H_QP [{nk},{nb_s},{nb_s}]"
        qp_route = "replicated"
        qp_reason = "nb <= 128 host LAPACK"
    else:
        s_qp_bytes = qp_rep_ws / ranks
        s_qp_scale = "O(1)"
        s_qp_tensor = f"face H_QP [{nk},{nb_s}/Px,{nb_s}/Py]"
        qp_route = "distributed-face"
        qp_reason = ("forced distributed eigh" if force_distributed_qp
                     else f"nb={nb_s} > 128 distributed")

    raw_stages = [
        ("WFN & ISDF carriers", s1_bytes, s1_scale, s1_tensor),
        ("ISDF zeta & eigh", s2_bytes, s2_scale, s2_tensor),
        ("Coulomb validation", s3_val_bytes, s3_val_scale, s3_val_tensor),
    ]
    if mode != "x_only":
        raw_stages.append(("Chi0 & acc0", s4_chi_bytes, s4_chi_scale, s4_chi_tensor))
        raw_stages.append(("W Dyson & persist", s5_w_bytes, s5_w_scale, s5_w_tensor))
    if is_tangential:
        raw_stages.append(("Tangential Ritz", s_ritz_bytes, s_ritz_scale, s_ritz_tensor))
    raw_stages.append(("Sigma (fit & tau)", s_sig_bytes, s_sig_scale, s_sig_tensor))
    raw_stages.append(("QP Hamiltonian", s_qp_bytes, s_qp_scale, s_qp_tensor))

    stage_rows = [
        (f"{idx}. {name}", est, scale, tensor)
        for idx, (name, est, scale, tensor) in enumerate(raw_stages, 1)
    ]
    peak_stage, peak_bytes, _, _ = max(stage_rows, key=lambda r: r[1])
    peak_pct = 100.0 * peak_bytes / budget
    peak_headroom = budget - peak_bytes

    planned_routes = [
        dict(stage="coulomb_sqrt (eigh)", shape=f"({nq},{mu},{mu})",
             workspace_bytes=int(coul_local_ws), route=coul_route, reason=coul_reason),
        dict(stage="sample_dyson (LU)", shape=f"({nq},{mu},{mu})",
             workspace_bytes=int(dyson_local_ws), route=dyson_route, reason=dyson_reason),
        dict(stage="gram_reduction (Ritz)", shape=f"({nq},{r_est},{r_est})",
             workspace_bytes=int(ritz_local_ws), route=ritz_route, reason=ritz_reason),
        dict(stage="qp_bands (eigh)", shape=f"({nk},{nb_s},{nb_s})",
             workspace_bytes=int(qp_rep_ws if qp_small_host else s_qp_bytes),
             route=qp_route, reason=qp_reason),
    ]

    lines: list[str] = []
    lines.extend(kv_lines([
        ("device budget",
         f"{_fmt_mem_gib(budget)}/rank ({px}x{py} {platform}, P={ranks}, "
         f"linalg={layout}, tile={_fmt_mem_gib(tile)})"),
        ("peak bottleneck",
         f"{peak_stage.split('. ', 1)[-1]} ({_fmt_mem_gib(peak_bytes)}/rank, "
         f"{peak_pct:.0f}%, {_fmt_headroom_gib(peak_headroom)} free)"),
    ]))
    lines.append("")
    stage_table = [
        (_clip_col(name, 22), _fmt_mem_gib(est), _fmt_headroom_gib(budget - est),
         _clip_col(scale, 10), _clip_col(tensor, 33))
        for name, est, scale, tensor in stage_rows
    ]
    lines.extend(table_lines(
        ("Stage", "Est Peak", "Headroom", "Scaling", "Bottleneck Tensor"),
        stage_table,
        widths=(22, 10, 11, 10, 33),
        align="lrrll",
    ))
    lines.append("")
    route_table = [
        (_clip_col(r["stage"], 21), _clip_col(r["shape"], 16),
         _fmt_mem_gib(r["workspace_bytes"]), _clip_col(r["route"], 16),
         _clip_col(r["reason"], 23))
        for r in planned_routes
    ]
    lines.extend(table_lines(
        ("Stage / Op", "Shape", "Worksp", "Route", "Reason"),
        route_table,
        widths=(21, 16, 10, 16, 23),
        align="llrll",
    ))
    return lines, planned_routes


def routing_decisions_table_lines(decisions) -> list[str]:
    """Format realized ``distrib_la.Plan.routing_decisions()`` as a QC-style ASCII table (<= 92 cols)."""
    if not decisions:
        return []
    rows = []
    for d in decisions:
        stage_op = f"{d.stage}"
        if len(stage_op) > 22:
            stage_op = stage_op[:19] + "..."
        shape = str(d.shape).replace(" complex128", "").replace(" float64", "")
        if len(shape) > 16:
            shape = shape[:13] + "..."
        ws = _fmt_mem_gib(d.workspace_bytes)
        reason = str(d.reason)
        if len(reason) > 23:
            reason = reason[:20] + "..."
        rows.append((stage_op, shape, ws, str(d.route), reason))
    return table_lines(
        ("Stage", "Shape", "Worksp", "Route", "Reason"),
        rows,
        widths=(22, 16, 9, 16, 23),
        align="llrll",
    )


def linalg_memory_line(config, *, n_mu: int, n_q_irr: int, processes: int) -> str:
    """The dense-linalg MEMORY MODEL row: the whole N_mu x N_mu matrices a
    rank holds under ``local``, or the 2D distribution."""
    layout = str(config.backend.linalg).strip().lower()
    q_per_rank = (int(n_q_irr) + int(processes) - 1) // int(processes)
    if layout == "local":
        return (f"local: {q_per_rank} whole N_mu x N_mu matrices per rank "
                f"({_fmt_mem_gib(q_per_rank * int(n_mu) ** 2 * 16)})")
    return f"{layout}: N_mu x N_mu matrices 2D-distributed (N_mu = {int(n_mu)})"



def _ev(value_ry: float) -> str:
    """An energy in eV: three significant figures below 1 eV, two decimals above."""
    ev = float(value_ry) * RYD_TO_EV
    return f"{ev:.3g}" if abs(ev) < 1.0 else f"{ev:.2f}"


#: Width of the ``rule`` column of the chi0 rules table.
_RULE_WIDTH = 12


def chi_rule_name(kind: str, *, single: bool = True) -> str:
    """A chi0 time rule named by the W it builds: ``W(0)`` for the static
    rule, ``W(i omega_p)`` / ``W(omega_p)`` for the plasmon-pole probe (the
    one imaginary / real rule of the run), ``W(i omega)`` / ``W(omega)`` when
    there are several; a direct scan or a line rule keeps its kind."""
    if kind == "static":
        return "W(0)"
    if kind == "imag":
        return "W(i omega_p)" if single else "W(i omega)"
    if kind == "real":
        return "W(omega_p)" if single else "W(omega)"
    return str(kind)


def chi_rules_header() -> str:
    """The header of the chi0 rules table (after its 15-wide label column)."""
    return (f"{'rule':<{_RULE_WIDTH}} {'where':<28} {'nodes':>5} "
            f"{'max err':>7} source")


def chi_rule_detail_row(row: dict, *, single: bool = True) -> str:
    """One screening rule as a stage-2 ``chi0 rules`` row (energies in eV);
    ``single`` says whether it is the run's one rule of its kind."""
    kind = row["kind"]
    name = chi_rule_name(kind, single=single)
    if kind == "direct":
        where = f"z {_ev(row['omega_ry'])} + {_ev(row['varpi_ry'])}i eV"
        return f"{name:<{_RULE_WIDTH}} {where:<28} {'-':>5} {'exact':>7} ordered-pair scan"
    if kind == "line":
        count = row["points"]
        where = f"varpi {_ev(row['varpi_ry'])}, F {_ev(row['freq_max_ry'])} eV ({count}pt)"
        nodes = (f"{row['nodes']}x{row['sweeps']}" if row["sweeps"] > 1
                 else str(row["nodes"]))
        return (f"{name:<{_RULE_WIDTH}} {where:<28} {nodes:>5} "
                f"{'<=' + format(row['target'], '.0e'):>7} Gauss-Legendre")
    where = (f"x {_ev(row['x_min'])}-{_ev(row['x_max'])} eV, "
             f"R {row['x_max'] / row['x_min']:.3g}")
    if kind != "static":
        omega = float(row["omega_ry"]) * RYD_TO_EV
        where = (f"omega {omega:.1f}{'i' if kind == 'imag' else ''}, "
                 f"x {_ev(row['x_min'])}-{_ev(row['x_max'])} eV")
    return (f"{name:<{_RULE_WIDTH}} {where:<28} {row['nodes']:>5} {row['error']:>7.1e} "
            f"{row['source']}")


def chi_rule_rows(rules) -> list[str]:
    """Every chi0 rule's row, each named by the W it builds."""
    kinds = [row["kind"] for row in rules]
    return [chi_rule_detail_row(row, single=kinds.count(row["kind"]) == 1) for row in rules]


def log_chi_rules() -> None:
    """The screening rules under stage 2 of the main log (``chi0 rules``)."""
    from common.log import block, get_logger, record
    rules = quadrature_log.chi_rules()
    if not rules or quadrature_log.shown("chi"):
        return
    log = get_logger(__name__)
    log.debug("chi0 rules", extra=record("screening.chi0_rules", rules=rules))
    # Unlabelled detail rows keep their spacing (a labelled value is
    # re-wrapped); the label column is written here, 15 wide.
    header = f"{'chi0 rules':<14} " + chi_rules_header()
    log.info(header, extra=block("screening"))
    log.info(" " * 15 + underline(chi_rules_header()), extra=block("screening"))
    for line in chi_rule_rows(rules):
        log.info(" " * 15 + line, extra=block("screening"))
    quadrature_log.mark_shown("chi")


#: A Sigma window's kind as the table names it.
_SIGMA_KIND_NAME = {"crossing": "crossing", "sign_definite_positive": "sign-definite",
                    "sign_definite_negative": "sign-definite"}
#: The sign condition of a sign-definite window: ``(variable, operator, bound)``.
_SIGMA_KIND_SIGN = {"sign_definite_positive": ("d", ">", "0"),
                    "sign_definite_negative": ("d", "<", "0")}
#: A window name's branch: ``ω≥E_F cond:resonant`` is the branch ``omega >= E_F``
#: and the window ``cond:resonant``.
_BRANCH = re.compile(r"^(?:ω|omega)\s*(≥|>=|≤|<=|<|>)\s*(\S+)\s+(.+)$")
_OPERATOR = {"≥": ">=", "≤": "<="}


def _window_branch(name: str) -> tuple[str, str, str, str]:
    """``(variable, operator, bound, window)`` of a Sigma window's name; the
    first three are blank when the name has no branch."""
    match = _BRANCH.match(str(name))
    if not match:
        return "", "", "", str(name)
    return "omega", _OPERATOR.get(match.group(1), match.group(1)), match.group(2), match.group(3)


def sigma_rule_detail_lines(geometry: dict, *, energies_ev=None) -> tuple[str, list[str]]:
    """The ``Sigma rules`` head and the window table.

    The head gives eta, eps, the energy range the rules serve
    (``energies_ev``, ``(lo, hi)`` eV about E_F, when given) and the window
    and (window, tau) counts.  The table keeps the branch structure: a
    branch row (``omega >= E_F``, its operator in a column of its own), then
    its windows, each with its kind (``crossing`` / ``sign-definite`` and the
    ``d < 0`` condition, operator aligned), the range of Re d / eta as
    ``lo .. hi``, every number in one fixed format (``report_blocks.fixed``),
    the nodes, sup/eps, kappa and the rule's origin.
    """
    eta = float(geometry["eta_ry"])
    count = int(geometry.get("n_windows", 0))
    head = f"eta {eta * RYD_TO_EV:.2f} eV"
    if "eps" in geometry:
        head += ", eps " + re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{float(geometry['eps']):.0e}")
    if energies_ev is not None:
        lo, hi = (float(v) for v in energies_ev)
        head += f", energies {lo:+.2f} .. {hi:+.2f} eV about E_F"
    head += f"; {count} window{'' if count == 1 else 's'}"
    if "window_tau_pairs" in geometry:
        head += f", {geometry['window_tau_pairs']} (window, tau) pairs"
    if "distinct_tau_count" in geometry:
        head += f", {geometry['distinct_tau_count']} distinct tau"
    windows = [window for branch in geometry.get("branches", ())
               for window in branch["windows"]]
    if not windows:
        return head, []
    parts = [_window_branch(w["name"]) for w in windows]
    w_name = max([6] + [len(p[3]) for p in parts]) + 2
    w_kind = max(len(name) for name in _SIGMA_KIND_NAME.values())
    header = (f"{'window':<{w_name}} {'kind':<{w_kind}} {'sign':<5} {'Re d / eta':^16} "
              f"{'nodes':>5} {'sup/eps':>7} {'kappa':>7} rule")
    rows = [header, underline(header)]
    branch = None
    for (var, op, bound, name), w in zip(parts, windows):
        if var and (var, op, bound) != branch:
            branch = (var, op, bound)
            rows.append(f"{var} {op:<2} {bound}")      # the branch, its operator aligned
        lo, hi = (float(v) / eta for v in w["box_ry"][:2])
        sign = _SIGMA_KIND_SIGN.get(w["kind"])
        sign = f"{sign[0]} {sign[1]} {sign[2]}" if sign else ""
        kind = _SIGMA_KIND_NAME.get(w["kind"], str(w["kind"]))
        ratio = float(w["sup_error"]) / float(w["eps"])
        rows.append(
            f"{'  ' + name if var else name:<{w_name}} {kind:<{w_kind}} {sign:<5} "
            f"{fixed(lo)} .. {fixed(hi)} {int(w['node_count']):>5} "
            f"{fixed(ratio):>7} {float(w['kappa_max']):>7.1e} "
            f"{_rule_source(w['rule_source'])}")
    return head, rows


def _rule_source(source) -> str:
    """A Sigma window rule's origin in plain words, no digests or rule tags:
    ``built`` (fitted for this window), ``rebuilt`` (an SC map refitted it:
    ``rebuild:sc-fixed:...``) or ``reused`` (another window's or an earlier
    map's rule: ``plan:<digest>``, ``scope:<digest>``, ``hit:sc-fixed``,
    ``resume:sc-fixed``); ``init:<source>`` reads as its source."""
    source = str(source)
    while source.startswith("init:"):
        source = source[len("init:"):]
    if source.startswith("rebuild"):
        return "rebuilt"
    if source.startswith(("plan:", "scope:", "hit:", "resume:")):
        return "reused"
    if source == "analytic-line":
        return "analytic"
    return source.split(":", 1)[0]


def log_sigma_rules(geometry: dict, *, omega_grid_ry=None) -> None:
    """The Sigma rule plan under stage 3 of the main log: the ``Sigma rules``
    row (with the energy range of ``omega_grid_ry``, the Sigma grid about
    E_F, when given) and the window table.  Only the run's first plan is
    shown there; a later plan (an SC map) is the end-of-run quadrature
    block's."""
    from common.log import block, get_logger
    if quadrature_log.sigma_plan()[1] != 1:
        return
    log = get_logger(__name__)
    energies = None
    if omega_grid_ry is not None and np.size(omega_grid_ry):
        grid = np.asarray(omega_grid_ry, dtype=np.float64) * RYD_TO_EV
        energies = (float(np.min(grid)), float(np.max(grid)))
    head, rows = sigma_rule_detail_lines(geometry, energies_ev=energies)
    log.info(head, extra=block("sigma", label="Sigma rules"))
    for row in rows:
        log.info(row, extra=block("sigma"))
    quadrature_log.mark_shown("sigma")


# ── stage rows ───────────────────────────────────────────────────────────────
def v_q_detail(*, n_q: int, n_mu: int, seconds: float | None = None,
               restart_file=None) -> str:
    """The stage-1 ``V(q)`` row: how many q and the matrix size (or the
    restart file it was read from).  No wall: the ``=>`` line carries the
    stage's; ``seconds`` is accepted and unused."""
    text = f"{int(n_q)} q, {int(n_mu)} x {int(n_mu)} per q"
    if restart_file:
        return text + f", read from {os.path.basename(str(restart_file))}"
    return text


def w_roles_detail(roles, *, n_q: int, trs_allowed: bool = True) -> str:
    """The stage-2 ``W roles`` row: each screened W the self-energy reads,
    with its frequency, and the q set the Dyson series ran on.

    ``roles`` are ``(role, omega_ry complex or None)``.
    """
    parts = []
    for role, omega in roles:
        notes = []
        name = {"static": "W(0)"}.get(str(role), str(role))
        if omega is not None:
            omega = complex(omega)
            if str(role) == "probe":
                name = "W(i omega_p)" if omega.real == 0.0 else "W(omega_p)"
            notes.append("omega 0" if omega == 0 else
                         f"omega {omega.imag * RYD_TO_EV:.1f}i eV" if omega.real == 0.0 else
                         f"omega {omega.real * RYD_TO_EV:.1f} eV")
        if role == "probe" and not trs_allowed:
            notes.append("ordered orientations")
        parts.append(name + (f" ({', '.join(notes)})" if notes else ""))
    return ", ".join(parts) + f"; Dyson on {int(n_q)} q"


def head_detail(config) -> str:
    """The stage-2 ``q->0 head`` row: the head correction and its source."""
    head = config.head.correction.value
    if head == "off":
        return "off: no q->0 cell term"
    source = str(config.head.wcoul0_source)
    return f"{head}, " + ("local fields, " if head == "full" else "no local fields, ") + (
        _HEAD_SOURCE.get(source, f"source {source}"))


def log_stage_row(label: str, value: str, *, stage: str = "detail") -> None:
    """One ``label value`` row under the current stage of the main log."""
    from common.log import block, get_logger
    get_logger(__name__).info(value, extra=block(stage, label=label))


# ── setup blocks: INPUT FILES, BAND WINDOWS ──────────────────────────────────
def input_file_lines(rows) -> list[str]:
    """The INPUT FILES table: ``file / bands / k grid / spinor / check``
    (the header underlined).

    ``rows`` are ``(file, bands, k grid, spinor, check)``; a cell no cheap
    header read gives is ``-``.  The check column is last and unpadded.
    """
    header = ("file", "bands", "k grid", "spinor", "check")
    widths = [max([len(header[i])] + [len(str(row[i])) for row in rows])
              for i in range(4)]
    widths = [max(w, minimum) for w, minimum in zip(widths, (14, 5, 6, 6))]
    column = 2 + sum(w + 1 for w in widths)
    lines = table_lines(header, [], widths=(*widths, 0), align="lllll")
    for row in rows:
        cells = [str(cell) for cell in row]
        check = wrap_value(cells[4], first_col=column)
        lines += table_lines(header, [(*cells[:4], check[0])], widths=(*widths, 0),
                             align="lllll")[2:] + check[1:]
    return lines


_FEATURE_FIT = re.compile(r"left=\((\d+),\s*(\d+)\),\s*right=\((\d+),\s*(\d+)\)")


def centroid_file_window(path):
    """``((lo, hi), (lo, hi))``: the zero-based left and right band windows a
    centroid file was selected on, from its ``# feature fit: left=(0, 3),
    right=(0, 7)`` header line; ``None`` when the header does not say."""
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.startswith("#"):
                    break
                match = _FEATURE_FIT.search(line)
                if match and "feature fit" in line:
                    lo_l, hi_l, lo_r, hi_r = (int(v) for v in match.groups())
                    return (lo_l, hi_l), (lo_r, hi_r)
    except OSError:
        pass
    return None


def centroid_file_bands(path) -> str:
    """The bands a centroid file was selected on (``left x right``), or ``-``."""
    window = centroid_file_window(path)
    return "-" if window is None else f"{band_range(*window[0])} x {band_range(*window[1])}"


def _same_path(a, b) -> bool:
    """Whether two paths name the same file (both unset counts as different)."""
    if not a or not b:
        return False
    return os.path.realpath(str(a)) == os.path.realpath(str(b))


def _k_cell(nk: int, n_stored: int, grid) -> str:
    """``5x5x1, 9 IBZ`` / ``5x5x1, 25 k (full zone)``: the k set a file
    stores, on the run's grid when its full-zone count matches it."""
    text = f"{n_stored} IBZ" if int(n_stored) != int(nk) else f"{int(nk)} k (full zone)"
    if grid is not None and int(np.prod(grid)) == int(nk):
        return f"{grid[0]}x{grid[1]}x{grid[2]}, " + text
    return text


def _spinor_cell(nspinor: int) -> str:
    """The INPUT FILES ``spinor`` cell: ``yes`` for spinor wave functions."""
    return "yes" if int(nspinor) == 2 else "no"


def h5_input_cells(path, kind: str, *, grid=None) -> tuple[str, str, str]:
    """``(bands, k grid, spinor)`` of ``kin_ion.h5`` (``kind`` ``"kin_ion"``) or
    ``dipole.h5`` (``"dipole"``) from attributes and dataset shapes only (no
    dataset is read); a cell the header does not give is ``-``."""
    from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
    cells = ["-", "-", "-"]
    try:
        with open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S) as h5:
            if kind == "kin_ion":
                attrs = h5["kin_ion"].attrs
                if "nb" in attrs:
                    cells[0] = band_range(0, int(attrs["nb"]))
                if "nk" in attrs:
                    cells[1] = _k_cell(int(attrs["nk"]), int(attrs.get("nrk", attrs["nk"])),
                                       grid)
                if "nspinor" in attrs:
                    cells[2] = _spinor_cell(int(attrs["nspinor"]))
            else:
                attrs = h5.attrs
                if "band_energies" in h5:
                    shape = h5["band_energies"].shape
                    cells[0] = band_range(0, int(shape[-1]))
                    cells[1] = _k_cell(int(shape[0]), int(shape[0]), grid)
                if "prov_nspinor" in attrs:
                    cells[2] = _spinor_cell(int(attrs["prov_nspinor"]))
    except Exception:                       # noqa: BLE001 - a header the report cannot read
        pass
    return tuple(cells)


def wavefunction_lines(*, wfn, sym, n_bands: int, band_slices=None,
                       material_class: str | None = None,
                       verbose: bool = False) -> list[str]:
    """The WAVEFUNCTIONS block: k grid, bands, spinor, FFT grid, and electrons."""
    grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift = np.asarray(getattr(wfn, "shift", (0, 0, 0)), dtype=np.float64).reshape(-1)[:3]
    shift_text = ("unshifted" if not np.any(np.abs(shift) > 1e-12) else
                  "shift (" + ", ".join(f"{v:.3f}" for v in shift) + ")")
    n_full, n_red = int(sym.nk_tot), int(sym.nk_red)
    stored = (f"{n_full} k in the BZ, {n_red} in the IBZ" if n_red != n_full
              else f"{n_full} k, all stored")
    bands = f"{int(n_bands)} in the file"
    if band_slices is not None:
        b = band_slices
        top = int(getattr(b, "b4_logical", b.b4))
        bands += f"; {band_range(b.b0, top)} loaded"
        if verbose and int(b.b4) != top:
            bands += f", padded to {int(b.b4) - int(b.b0)} rows for the mesh"
    nspinor = int(wfn.nspinor)
    spinor = "spinor wave functions" if nspinor == 2 else "scalar wave functions"
    if not bool(getattr(sym, "trs_allowed", True)):
        spinor += ", time reversal broken"
    rows = ([("reader", str(getattr(wfn, "backend", "unknown")))] if verbose else []) + [
        ("k grid", f"{grid[0]} x {grid[1]} x {grid[2]}, {shift_text}: {stored}"),
        ("bands", bands),
        ("spinor", spinor),
    ]
    fft = getattr(wfn, "fft_grid", None)
    if fft is not None:
        fft = [int(v) for v in np.asarray(fft).reshape(-1)[:3]]
        rows.append(("FFT grid", " x ".join(str(v) for v in fft)))
    electrons = float(getattr(wfn, "num_electrons", np.nan))
    text = f"{electrons:.3f}"
    if material_class:
        text += f": {material_class}"
    if band_slices is not None:
        text += (", occupied bands " if material_class != "metal"
                 else ", fractional occupations up to band ")
        text += (band_range(band_slices.b0, band_slices.b2) if material_class != "metal"
                 else str(int(band_slices.b2)))
    rows.append(("electrons", text))
    return kv_lines(rows)


def band_window_lines(band_slices, zeta_ranges, *, n_electrons: float | None = None,
                      verbose: bool = False) -> list[str]:
    """The BAND WINDOWS rows: which bands each part of the calculation uses."""
    b = band_slices
    b4_logical = int(getattr(b, "b4_logical", b.b4))
    rows = [
        ("occupied", band_range(b.b0, b.b2)),
        ("QP matrix", f"{band_range(b.b0, b.b3)} (valence {band_range(b.b1, b.b2)}, "
                      f"conduction {band_range(b.b2, b.b3)})"),
        ("chi0 / W sum", band_range(b.b0, min(int(b.b4_chi), b4_logical))),
        ("Sigma sum", band_range(b.b0, min(int(b.b4_sigma), b4_logical))),
        ("zeta fit", f"left {band_range(*zeta_ranges[0])} x "
                     f"right {band_range(*zeta_ranges[1])}"),
    ]
    if verbose:
        rows.append(("loaded at r_mu", band_range(b.b0, b4_logical)))
        if int(b.b4) != b4_logical:
            rows.append(("band carrier", f"{band_range(b.b0, b.b4)} "
                                         f"({int(b.b4) - b4_logical} zero-pad rows)"))
    return kv_lines(rows)


# ── RESULTS ──────────────────────────────────────────────────────────────────
def read_eqp_table(path, *, kpoints=None):
    """A BerkeleyGW ``eqp0.dat`` / ``eqp1.dat`` file read back.

    ``(k_labels, bands, e_dft_ev, e_qp_ev)``: the 1-based index of each k in
    ``kpoints`` (the run's stored list, matched by coordinates; file order when
    a k matches none), the band numbers, and the (nk, nb) DFT and QP columns
    in eV.  ``None`` when the file is missing or not a complete table.
    """
    if not path or not os.path.exists(path):
        return None
    ks, blocks = [], []
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                parts = line.split()
                if not parts or parts[0].startswith("#"):
                    continue
                try:
                    int(parts[0])
                except ValueError:                  # a k header: kx ky kz nb
                    ks.append([float(v) for v in parts[:3]])
                    blocks.append([])
                    continue
                if blocks and len(parts) >= 4:      # spin band E_DFT E_QP
                    blocks[-1].append((int(parts[1]), float(parts[2]), float(parts[3])))
    except (OSError, ValueError):
        return None
    if not blocks or not blocks[0] or any(len(b) != len(blocks[0]) for b in blocks):
        return None
    bands = np.asarray([row[0] for row in blocks[0]], dtype=np.int64)
    e_dft = np.asarray([[row[1] for row in block] for block in blocks], dtype=np.float64)
    e_qp = np.asarray([[row[2] for row in block] for block in blocks], dtype=np.float64)
    labels = np.arange(1, len(ks) + 1)
    if kpoints is not None and len(kpoints):
        ref = np.asarray(kpoints, dtype=np.float64).reshape(-1, 3)
        for i, k in enumerate(np.asarray(ks)):
            delta = ref - k[None, :]
            delta -= np.rint(delta)
            hits = np.flatnonzero(np.max(np.abs(delta), axis=1) < 1e-5)
            if hits.size:
                labels[i] = int(hits[0]) + 1
    return labels, bands, e_dft, e_qp


def _k_labels(nk: int, sym):
    """1-based IBZ labels of an energy array's k rows: the stored list as is,
    or each full-zone k's star (``sym.irr_idx_k``); ``None`` when neither fits."""
    if sym is not None and int(nk) == int(getattr(sym, "nk_red", -1)):
        return np.arange(1, int(nk) + 1)
    irr = getattr(sym, "irr_idx_k", None)
    if irr is not None and len(np.asarray(irr)) == int(nk):
        return np.asarray(irr, dtype=np.int64) + 1
    return None


def _band_edge(energies, column, labels, *, top: bool):
    values = np.asarray(energies, dtype=np.float64)[:, column]
    if not np.all(np.isfinite(values)):
        return None
    i = int(np.argmax(values) if top else np.argmin(values))
    return float(values[i]), int(labels[i]) if labels is not None else i + 1


def results_lines(rows, *, valence_band: int,
                  correction_label: str | None = None) -> list[str]:
    """The RESULTS table: each row's VBM and CBM (k, band) and gap, in eV
    relative to the reference row's VBM (the BerkeleyGW comparison zero),
    then the gap correction and the legend.

    ``rows`` are ``(label, energies (nk, nb) eV, first band number, k labels)``;
    the first row is the reference (DFT) and the last the one the gap
    correction is quoted for.  ``valence_band`` is the 1-based top valence
    band; the CBM is the band above it.  A row whose band window misses an edge, or
    whose edge energies are not finite, is left out.  ``correction_label``
    names the last row in the gap-correction line (its row label otherwise).
    """
    edges = []
    for label, energies, first, labels in rows:
        energies = np.asarray(energies, dtype=np.float64)
        iv, ic = int(valence_band) - int(first), int(valence_band) + 1 - int(first)
        if energies.ndim != 2 or iv < 0 or ic >= energies.shape[1]:
            continue
        vbm = _band_edge(energies, iv, labels, top=True)
        cbm = _band_edge(energies, ic, labels, top=False)
        if vbm is None or cbm is None:
            continue
        edges.append((label, vbm, cbm))
    if not edges:
        return ["  no complete valence / conduction pair in the QP result"]
    zero = edges[0][1][0]
    title = f"band edges, eV relative to the {edges[0][0]} VBM"
    width = max(44, len(title) + 2, *(len(label) + 2 for label, _, _ in edges))
    header = f"  {title:<{width}}{'VBM (ik, band)':<19}{'CBM (ik, band)':<18}{'gap':>7}"
    lines = [header, underline(header)]
    ref_v, ref_c = edges[0][1][1], edges[0][2][1]
    vb, cb = int(valence_band), int(valence_band) + 1
    for label, (ev, kv), (ec, kc) in edges:
        cell_v = f"{ev - zero:+.3f} ({kv}, {vb})" + ("*" if kv != ref_v else "")
        cell_c = f"{ec - zero:+.3f} ({kc}, {cb})" + ("*" if kc != ref_c else "")
        lines.append(f"  {label:<{width}}{cell_v:<19}{cell_c:<18}{ec - ev:>7.3f}")
    if len(edges) > 1:
        delta = (edges[-1][2][0] - edges[-1][1][0]) - (edges[0][2][0] - edges[0][1][0])
        if abs(delta) < 5e-4:
            delta = 0.0
        lines += kv_lines([("gap correction", f"{delta:+.3f} eV "
                            f"({correction_label or edges[-1][0]} against {edges[0][0]})")])
    lines.append("  each row gives its own VBM/CBM; an edge at a different k from "
                 f"{edges[0][0]} is marked *")
    return lines


def sc_loop_line(run) -> str:
    """The RESULTS ``SC loop`` value: the final map's max|dE| and the map count."""
    maps = [m for m in run.maps if m.max_abs_ev is not None]
    final = maps[-1]
    n = len(maps)
    text = f"final max|dE| {float(final.max_abs_ev):.6f} eV after {n} map{'s' if n != 1 else ''}"
    if final.cutoff_ev is not None:
        text += f" (cutoff {float(final.cutoff_ev):.6f} eV)"
    return text


def sc_results_lines(dft_row, qsgw_row, run, *, valence_band: int, ef_ev: float | None,
                     reference: str | None) -> list[str]:
    """RESULTS of a self-consistent run: the DFT row and the accepted map's
    ``QSGW (map N, converged|not converged)`` row, then the ``SC loop`` line.

    ``dft_row`` / ``qsgw_row`` are :func:`results_lines` rows; ``run`` is the
    :class:`gw.sc_report.SCRun` (its final map names the row and says whether
    the system is a metal).  A metal has no VBM / CBM: its rows carry
    ``metal`` in the gap column and one line says why no edges are given.
    """
    final = run.final
    verdict = ("one map" if final.role == "one_shot" else
               "converged" if run.converged else "not converged")
    label = f"QSGW (map {int(final.call)}, {verdict})"
    loop = kv_lines([("SC loop", sc_loop_line(run))])
    if not final.metal:
        lines = results_lines([dft_row, (label, *qsgw_row[1:])], valence_band=valence_band,
                              correction_label="QSGW")
        return lines[:-1] + loop + lines[-1:] if len(lines) > 1 else lines + loop
    width = 44
    header = f"  {'band gap':<{width}}{'gap':>7}"
    lines = [header, underline(header)]
    lines += [f"  {name:<{width}}{'metal':>7}" for name in ("DFT", label)]
    where = ("" if ef_ev is None else
             f" (E_F = {float(ef_ev):.5f} eV" + (f", {reference}" if reference else "") + ")")
    lines += kv_lines([("band edges", "none: a metal has no VBM or CBM" + where)])
    return lines + loop


class _Band:
    """One stage row: its seconds and the timing nodes whose time it owns, the
    subtrees under ``plus`` less those under ``minus`` (paths).  Subtracting a band
    removes its subtrees, so a residual row owns exactly the time it reports."""

    __slots__ = ("seconds", "plus", "minus")

    def __init__(self, seconds=0.0, plus=(), minus=()):
        self.seconds, self.plus, self.minus = float(seconds), tuple(plus), tuple(minus)

    def __add__(self, other):
        return _Band(self.seconds + float(other), self.plus + getattr(other, "plus", ()),
                     self.minus + getattr(other, "minus", ()))

    __radd__ = __add__

    def __sub__(self, other):
        return _Band(self.seconds - float(other), self.plus,
                     self.minus + getattr(other, "plus", ()))

    def __float__(self):
        return self.seconds

    def floor(self):
        return _Band(max(self.seconds, 0.0), self.plus, self.minus)

    def owns(self, path):
        under = lambda roots: any(tuple(path[:len(r)]) == tuple(r) for r in roots)
        return under(self.plus) and not under(self.minus)


#: Sections whose own device peak the memory table prints beside the stage rows.
_SUBSTAGE_PEAKS = ("spole.gram_reduction", "spole.passivity_held", "head.sample_terms")


def _substage_peak_lines(paths, rows):
    """Lines of the memory table for :data:`_SUBSTAGE_PEAKS`: each section's own pool
    high-water (max over its calls, max / min over ranks) and where it ran."""
    sub = {}
    for path, row in zip(paths, rows):
        if path and path[-1] in _SUBSTAGE_PEAKS:
            peak = _rank_peaks(row, "peak")
            if np.any(np.isfinite(peak)):
                old = sub.get(path[-1])
                sub[path[-1]] = (peak if old is None else np.fmax(old[0], peak), path)
    if not sub:
        return []
    lines = ["  constructor sub-stages, each section's own pool high-water (max over its calls):"]
    for name in _SUBSTAGE_PEAKS:
        if name in sub:
            peak, path = sub[name]
            lines.append(f"    {name}: peak {_gb_pair(peak, 0)} GB; {' > '.join(path[-3:])}")
    return lines


def _rank_peaks(row, key):
    """Every rank's value of a record's peak (bytes; NaN = unmeasured)."""
    ranks = row.get(key + "_ranks")
    if ranks is not None:
        return np.asarray(ranks, dtype=np.float64)
    local = row.get(key)
    return np.asarray([np.nan if local is None else float(local)])


def _peak_reader(rows):
    """``(peak_of, n_ranks, host_run)`` for the timing records ``rows``.

    ``peak_of(band)`` is every rank's pool high-water over the timing nodes the
    stage row owns (bytes, NaN where unmeasured; ``None`` when no node was) and
    the path of the node that set it.  ``host_run`` is every rank's resident
    high-water over the run (bytes), or ``None`` when no host mark was read.
    """
    paths = [tuple(r.get("path", (r["name"],))) for r in rows]
    selfs = [_rank_peaks(r, "peak_self") for r in rows]
    hosts = [_rank_peaks(r, "host") for r in rows]
    n_ranks = max([1] + [len(v) for v in selfs + hosts])
    pad = lambda v: v if len(v) == n_ranks else np.full(n_ranks, np.nan)

    def peak_of(band):
        owned = [(p, pad(v)) for p, v in zip(paths, selfs) if band.owns(p)]
        owned = [(p, v) for p, v in owned if np.any(np.isfinite(v))]
        if not owned:
            return None, ()
        stack = np.asarray([v for _, v in owned])
        peak = np.asarray([np.nanmax(col) if np.any(np.isfinite(col)) else np.nan
                           for col in stack.T])
        return peak, owned[int(np.nanargmax(np.nanmax(stack, axis=1)))][0]

    marks = [pad(v) for v in hosts if np.any(np.isfinite(v))]
    host_run = np.nanmax(np.asarray(marks), axis=0) if marks else None
    return peak_of, n_ranks, host_run


#: The stage each timing row belongs to, by its label (first match wins); a row
#: that matches none is a stage of its own.
_STAGE_OF = (
    ("setup", ("runtime bring-up", "pre-main + imports", "input + run setup")),
    ("ISDF basis and Coulomb metric", ("zeta", "zeta transverse", "V(q)", "restart load",
                                       "wavefunctions", "ISDF setup + I/O")),
    ("Screening", ("minimax quadrature", "chi0", "W", "Dyson / W", "tangential model",
                   "head / wing", "screening setup", "spole ", "bank", "bank ",
                   "screening support", "W persist + q0 head", "SC W response")),
    ("Self-energy", ("Sigma ", "SC Sigma ")),
    ("QP eigensolve", ("mean-field load", "QP solve + diagonalize", "result writes")),
)


def _group_stages(stages):
    """``[(stage, [(label, band), ...]), ...]`` in first-seen order; a row of no
    stage (``other driver work``) is ``(None, [row])``."""
    groups: list = []
    index: dict = {}
    for name, band in stages:
        stage = next((title for title, labels in _STAGE_OF
                      if any(name == label or (label.endswith(" ") and name.startswith(label))
                             for label in labels)), None)
        if stage is None:
            groups.append((None, [(name, band)]))
            continue
        if stage not in index:
            index[stage] = len(groups)
            groups.append((stage, []))
        groups[index[stage]][1].append((name, band))
    return groups


def _gb_pair(values, width=6):
    """"max / min" over ranks in GB, or "–" when no rank measured it."""
    if values is None or not np.any(np.isfinite(values)):
        return "–"
    return f"{np.nanmax(values) / 1e9:{width}.2f} / {np.nanmin(values) / 1e9:{width}.2f}"


_UNCOVERED_RE = re.compile(r"band\s+(\d+):\s*\[([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\]")


def _summarize_uncovered_bands(uncovered) -> str:
    """Compact summary of out-of-grid bands (``bands 1-96 ([-61.32, -23.10] eV)``)."""
    bands, lows, highs = [], [], []
    for entry in uncovered:
        m = _UNCOVERED_RE.search(str(entry))
        if m:
            bands.append(int(m.group(1)))
            lows.append(float(m.group(2)))
            highs.append(float(m.group(3)))
    if not bands:
        return f"{len(uncovered)} bands"
    bands = sorted(set(bands))
    ranges, start, prev = [], bands[0], bands[0]
    for b in bands[1:]:
        if b == prev + 1:
            prev = b
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = b
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    span = f" ([{min(lows):+.2f}, {max(highs):+.2f}] eV)" if lows else ""
    return f"bands {', '.join(ranges)}{span}"


class GWProductionReport(ProductionReport):
    """One clean GW report, owned and written only by process zero."""

    driver = "gw"
    purpose = "GW quasiparticles"
    _WARNING_WORDS = (
        "WARNING", "FATAL", "FAILURE", "FAILED", "UNPHYSICAL",
        "NOT TRUSTWORTHY", "DEPRECATED",
    )
    def __init__(self, path: str, *, runtime, debug: bool, stdout) -> None:
        super().__init__(path, runtime=runtime, debug=debug, stdout=stdout)
        from distrib_la import Plan
        Plan.reset_routing_decisions()
        self._timings_emitted = False
        self._coverage_shown = False
        self._quadrature_heading = False

    def settings_block(self, *, config, n_mu: int, n_q_irr: int, processes: int,
                       resolved=(), tensors_file=None) -> None:
        """INPUT FLAGS (deck echo) and METHOD (physics + restart)."""
        from common.log import block, get_logger
        log = get_logger(__name__)
        self.flags(deck_flags(getattr(config, "input_file", "") or ""))
        self.heading("Method")
        for label, value in list(method_rows(config)) + [("restart", restart_line(config, tensors_file))]:
            wrapped = wrap_value(value, first_col=LABEL + 2)
            self.emit_lines(kv_lines([(label, wrapped[0])]) + wrapped[1:])
        log.info(linalg_memory_line(config, n_mu=n_mu, n_q_irr=n_q_irr, processes=processes),
                 extra=block("memory", label="dense linalg"))
        for line in resolved:
            text = " ".join(str(line).replace("[config provenance]", "").split())
            if text:
                log.debug(f"resolved: {text}")
        if (config.qp_solver.value == "self_consistent"
                and not bool(config.density_self_consistent)):
            self.warn(Message(
                "WARNING", "density_not_self_consistent",
                "V_H stays at the DFT density on every map",
                lines=("a comparison mode, not production QSGW",),
                fix="remove density_self_consistent = false from the deck"))

    def devices(self, *, config) -> None:
        """DEVICES; MATH KERNELS only in verbose mode."""
        kernels = []
        if self._verbose():
            f = self.runtime.facts
            platform = f.get("ffi_platform", str(f.get("backend", "unknown")).lower())
            kconv = {"CUDA": "nvidia-mathdx fused cuFFTDx kernels",
                     "cpu": "FFTW3-ABI host plan route"}.get(
                         platform, "XLA, jnp.fft k-axis transforms")
            kernels = [
                ("dense linalg", f"{config.backend.linalg} layout"),
                ("k-convolutions", f"{platform}, {kconv} (zeta fit and Sigma)"),
            ]
            for dial in f.get("ffi_dials", ()):
                name = str(dial.get("env", ""))
                if name != "LORRAX_BANDS_GEMM_FFI":
                    continue
                if platform not in tuple(dial.get("platforms", ())):
                    state, impl = "NATIVE", str(dial.get("off_label") or "JAX/XLA lowering")
                elif dial.get("enabled"):
                    state, impl = "ON", str(dial.get("target") or "platform FFI kernel")
                else:
                    state, impl = "OFF", str(dial.get("off_label") or "default lowering")
                kernels.append(("G(tau) GEMM", f"{impl} ({name} = {state})"))
        super().devices(mesh_role="centroid axes X x Y", kernels=kernels)

    def input_files(self, *, config, wfn, sym, centroids=None, zeta_ranges=None,
                    band_slices=None, material_class=None) -> None:
        """INPUT FILES (centroids, kin_ion, dipole, transport) and WAVEFUNCTIONS."""
        grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        n_bands = int(np.asarray(wfn.energies).shape[-1])
        rows = []
        header_reads = self.rank == 0          # only rank zero prints the table
        centroid_file = config.paths.centroids_file
        if centroids is not None:
            closed = bool(getattr(centroids, "orbit_closed", True))
            window = centroid_file_window(centroid_file) if header_reads else None
            check = (f"OK  {int(centroids.n_rmu)} sites, orbit closed" if closed else
                     f"WARNING  {int(centroids.n_rmu)} sites, orbit not closed")
            if (closed and window is not None and zeta_ranges is not None
                    and int(window[0][1]) < int(zeta_ranges[0][1])):
                check = "fitted to these bands: not optimized for this run [centroid_window_short]"
            rows.append((os.path.basename(centroid_file), "-" if window is None else
                         f"L {band_range(*window[0])} x R {band_range(*window[1])}",
                         "-", "-", check))
        current = getattr(config.paths, "centroids_file_current", None)
        if current and not _same_path(current, centroid_file):
            rows.append((os.path.basename(current),
                         centroid_file_bands(current) if header_reads else "-", "-", "-",
                         "found" if os.path.exists(current) else "MISSING"))
        kin_ion = config.paths.kin_ion_file
        found = os.path.exists(kin_ion)
        rows.append((os.path.basename(kin_ion),
                     *(h5_input_cells(kin_ion, "kin_ion", grid=grid)
                       if found and header_reads else ("-", "-", "-")),
                     "found" if found else "MISSING"))
        dipole = os.path.join(config.input_dir, "dipole.h5")
        if os.path.exists(dipole):
            rows.append(("dipole.h5", *(h5_input_cells(dipole, "dipole", grid=grid)
                                        if header_reads else ("-", "-", "-")), "found"))
        transport = config.paths.parallel_transport_file
        if transport and os.path.exists(transport):
            rows.append((os.path.basename(transport), "-", "-", "-", "found"))
        if rows:
            self.heading("Input files")
            self.emit_lines(input_file_lines(rows))
        self.heading("Wavefunctions", f"({os.path.basename(config.paths.wfn_file)})")
        self.emit_lines(wavefunction_lines(
            wfn=wfn, sym=sym, n_bands=n_bands, band_slices=band_slices,
            material_class=material_class, verbose=self._verbose()))

    @staticmethod
    def trs_consequence(*, config, sym, material_class="insulator") -> str | None:
        """The automatic time-reversal-dependent branch this run takes (no deck
        key overrides it), for the symmetry block's time-reversal row."""
        allowed = bool(sym.trs_allowed)
        mode = config.compute_mode.value
        if mode in ("mpa", "tangential"):
            from .mpa.model import chi0_orientation_route
            return "MPA chi0: " + chi0_orientation_route(material_class, trs_allowed=allowed)
        if mode == "gn_ppm":
            return ("GN probe: " + ("ordered orientations with the time-odd channel"
                                    if not allowed else "symmetric completion")
                    + ", in its own pass")
        if mode == "hl_ppm":
            return ("HL probe: real-axis completion"
                    + ("; the broken-time-reversal limitation is kept" if not allowed else ""))
        return None

    def bands(self, *, config, wfn, band_slices, zeta_ranges) -> None:
        """BAND WINDOWS: which bands each part of the calculation uses."""
        self.heading("Band windows")
        self.emit_lines(band_window_lines(band_slices, zeta_ranges, verbose=self._verbose()))

    def memory_and_routing_plan(self, *, config, meta, band_slices, mesh_xy, sym, wfn) -> None:
        """MEMORY summary by default; full MEMORY & ROUTING PLAN tables in verbose mode."""
        from common.gpu_utils import device_budget_bytes
        from common.log import get_logger, record
        from distrib_la import mesh_platform
        from runtime.tiles import TILE_BYTES

        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        nk = int(getattr(meta, "nk_tot", 1) or 1)
        n_parent = int(getattr(sym, "nk_red", None) or getattr(meta, "nk_red", None) or nk)
        nq_irr = int(len(getattr(sym, "q_irr_full_idx", (1,))) or 1)
        nb_sigma = max(1, int(band_slices.b3) - int(band_slices.b0))
        nb_chi = max(1, int(getattr(meta, "b_id_4_chi_user", band_slices.b4_logical)) - int(band_slices.b0))
        n_mu = int(getattr(meta, "n_rmu_padded", None) or getattr(meta, "n_rmu", 1) or 1)
        nspinor = int(getattr(meta, "nspinor", 1) or 1)
        ngkmax = int(getattr(wfn, "ngkmax", 0) or 0)
        budget = float(device_budget_bytes())
        platform = mesh_platform(mesh_xy)
        sc_eigh = str(getattr(getattr(config, "sc", None), "eigh", "auto")).strip().lower()
        force_dist_qp = bool(
            sc_eigh in ("cusolvermp", "scalapack", "elpa")
            or getattr(getattr(config, "sc", None), "force_distributed_eigh", False)
        )
        cm = getattr(config, "compute_mode", "gn_ppm")
        compute_mode = str(getattr(cm, "value", cm) or "gn_ppm").strip().lower()
        sys_dim = int(getattr(config, "sys_dim", 3) or 3)
        fft_raw = getattr(wfn, "fft_grid", None)
        if fft_raw is None:
            fft_raw = getattr(meta, "fft_grid", None)
        fft_grid = (tuple(int(v) for v in fft_raw)
                    if fft_raw is not None and len(fft_raw) == 3 else None)
        kg_raw = getattr(wfn, "kgrid", None)
        if kg_raw is None:
            kg_raw = getattr(meta, "kgrid", None)
        kgrid = (tuple(int(v) for v in kg_raw)
                 if kg_raw is not None and len(kg_raw) == 3 else None)
        trs_allowed = bool(getattr(sym, "trs_allowed", True))
        persist_w0 = bool(getattr(config, "write_restart_tensors", True))
        qp_solver = getattr(config, "qp_solver", None)
        qp_solver_val = str(getattr(qp_solver, "value", qp_solver) or "").strip().lower()
        include_hartree = qp_solver_val == "self_consistent"
        lines, planned = memory_budget_table_lines(
            nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi,
            n_mu=n_mu, nspinor=nspinor, mesh_shape=(px, py),
            budget_bytes=budget, linalg=str(config.backend.linalg),
            platform=platform, ngkmax=ngkmax, tile_bytes=int(TILE_BYTES),
            force_distributed_qp=force_dist_qp,
            n_parent=n_parent, sys_dim=sys_dim, compute_mode=compute_mode,
            fft_grid=fft_grid, kgrid=kgrid, trs_allowed=trs_allowed,
            persist_w0=persist_w0, include_hartree=include_hartree,
        )
        if self._verbose():
            self.heading("Memory & routing plan")
            self.emit_lines(lines)
        else:
            peak_summary = lines[1][LABEL + 2:].replace(" (route G)", "")
            self.heading("Memory")
            self.emit_lines(kv_lines([
                ("budget", f"{_fmt_mem_gib(budget)}/rank ({px}x{py} {platform} mesh, "
                           f"linalg: {config.backend.linalg})"),
                ("est. peak", peak_summary),
            ]))
        get_logger(__name__).debug(
            "memory and routing plan",
            extra=record("memory.routing_plan", budget_bytes=int(budget),
                         platform=platform, planned_routes=planned),
        )

    def routing_summary(self) -> None:
        """ROUTING SUMMARY (verbose only): realized LA & synthesis routing decisions."""
        if not self._verbose():
            return
        from distrib_la import Plan
        decisions = Plan.routing_decisions()
        if not decisions:
            return
        lines = routing_decisions_table_lines(decisions)
        if not lines:
            return
        self.heading("Routing summary")
        self.emit_lines(lines)

    def sigma_coverage(self, *, config, band_slices, enk_dft_ry,
                       sigma_result, final: bool = False) -> None:
        """The dynamic Sigma grid against Sigma's resolved energy origin, as
        stage-3 rows (``coverage`` and the ``band tail`` fit; the grid is the
        ``Sigma rules`` row's)
        and the ``sigma.coverage`` record.  Shown once: the one-shot shows it
        under its stage (the same result), so the end-of-run call is then a
        no-op.  ``final`` (the end-of-run call) prints the rows in the
        QUADRATURE WINDOWS section (a self-consistent run's final map).

        The result owns this origin: for a metal it is the fixed-N chemical
        potential of the accepted map, while for an insulator it is the
        midgap.  Reconstructing it from ``wfn.efermi`` would silently
        misreport a metal.
        """
        if not config.compute_mode.is_dynamic or self._coverage_shown:
            return
        self._coverage_shown = True
        from common.log import block, get_logger, record
        log = get_logger(__name__)
        b = band_slices
        # The sampled grid the result was built on (grown past the requested
        # edges, or derived from the bands when they are unset).
        _grid = sigma_result.omega_grid_ev
        grid_lo, grid_hi = ((float(_grid[0]), float(_grid[-1])) if _grid is not None
                            else sigma_requested_edges_ev(config.sigma))
        ef_ev = float(sigma_result.efermi_dft_ev)
        provenance = getattr(sigma_result, "omega_reference_provenance", None)
        energies = np.asarray(enk_dft_ry, dtype=np.float64) * RYD_TO_EV
        rel = energies - ef_ev
        lv0, lv1 = b.b1 - b.b0, b.b2 - b.b0
        lc0, lc1 = b.b2 - b.b0, b.b3 - b.b0

        def span(i0, i1):
            if i1 <= i0:
                return None
            values = rel[:, i0:i1]
            return float(np.min(values)), float(np.max(values))

        val_span, cond_span = span(lv0, lv1), span(lc0, lc1)
        target = [v for pair in (val_span, cond_span) if pair is not None
                  for v in pair]
        omega_grid = np.asarray(() if _grid is None else _grid, dtype=np.float64)
        on_shell = sigma_result.sigma_c_on_shell is not None
        step = float(config.sigma.omega_step_ev)
        # The grid itself is the Sigma rules row's (stage 3); after the sweep
        # the log keeps the coverage verdict and the band-tail fit (owner
        # notes 2026-10-20).  The grid's figures stay in the record.
        rows = []
        fields = dict(efermi_ev=ef_ev, reference=str(provenance),
                      grid_ev=[grid_lo, grid_hi], step_ev=step,
                      points=int(omega_grid.size), on_shell=bool(on_shell),
                      dft_valence_ev=val_span, dft_conduction_ev=cond_span)
        if target:
            target_lo, target_hi = min(target), max(target)
            lower_margin = target_lo - grid_lo
            upper_margin = grid_hi - target_hi
            fields.update(margin_below_ev=lower_margin, margin_above_ev=upper_margin)
            if lower_margin >= 0.0 and upper_margin >= 0.0:
                fields["status"] = "COMPLETE"
                rows.append(("coverage", f"COMPLETE: margins {lower_margin:.2f} eV below "
                             f"and {upper_margin:.2f} eV above the requested bands"))
            else:
                fields["status"] = "INCOMPLETE"
                shortfalls = []
                if lower_margin < 0.0:
                    shortfalls.append(f"{-lower_margin:.2f} eV below")
                if upper_margin < 0.0:
                    shortfalls.append(f"{-upper_margin:.2f} eV above")
                rows.append(("coverage", "INCOMPLETE: short by " + " and ".join(shortfalls)
                             + " the requested bands"))
                coverage = getattr(sigma_result, "omega_coverage", None)
                policy_name = str(getattr(coverage, "policy", "unknown"))
                affected = ""
                if coverage is not None:
                    mask = np.asarray(getattr(coverage, "mask_kn", ()))
                    default_uncovered = (int(np.count_nonzero(~mask.astype(
                        bool))) if mask.size else 0)
                    n_uncovered = int(getattr(
                        coverage, "n_uncovered", default_uncovered))
                    if mask.size:
                        affected = f", {n_uncovered}/{mask.size} out-of-grid states"
                uncovered = tuple(getattr(coverage, "uncovered_bands", ()) or ())
                if uncovered:
                    log.debug("sigma_grid_incomplete bands: " + "; ".join(uncovered))
                if not uncovered:
                    detail = f"policy {policy_name}: out-of-grid states use Sigma(omega=0)"
                elif self._verbose() or len(uncovered) <= 3:
                    detail = (f"policy {policy_name}: out-of-grid states use Sigma(omega=0) "
                              f"({'; '.join(uncovered)})")
                else:
                    detail = (f"{_summarize_uncovered_bands(uncovered)}; policy {policy_name} "
                              "(Sigma(omega=0)); set LORRAX_DEBUG_PRINT=1 for per-band list")
                self.warn(Message(
                    "WARNING", "sigma_grid_incomplete",
                    "the dynamic Sigma grid does not cover every requested band",
                    found=("grid", "short by " + "; ".join(shortfalls) + affected),
                    lines=(detail,),
                    fix="widen sigma_omega_min_ev / sigma_omega_max_ev, or add a "
                        "sigma_omega_patches_ev window over them"))

        estimator = (getattr(
            sigma_result, "band_extrapolation_estimator", None)
            or config.sigma.band_extrapolation_estimator)
        scheme = (getattr(sigma_result, "band_extrapolation_scheme", None)
                  or config.sigma.band_extrapolation_bracket_scheme)
        counts = getattr(sigma_result, "band_extrapolation_counts", None)
        raw = getattr(sigma_result, "sigma_c_at_dft_diag_unextrap_ev", None) is not None
        fields.update(band_tail=bool(config.sigma.band_extrapolation),
                      tail_estimator=str(estimator), tail_brackets=str(scheme),
                      tail_counts=[int(v) for v in counts] if counts else None,
                      raw_columns=bool(raw))
        if config.sigma.band_extrapolation:
            tail = f"{estimator} fit"
            if counts:
                tail += " on bands " + " / ".join(str(int(v)) for v in counts)
        else:
            tail = "off: Sigma_c is the band sum truncated at the Sigma window"
        rows.append(("band tail", tail))
        log.debug("Sigma coverage", extra=record("sigma.coverage", **fields))
        if not final:
            for label, value in rows:
                log.info(value, extra=block("sigma", label=label))
            return
        if not self._quadrature_heading:
            self._quadrature_heading = True
            self.heading("Quadrature windows")
        for label, value in rows:
            wrapped = wrap_value(value, first_col=LABEL + 2)
            self.emit_lines(kv_lines([(label, wrapped[0])]) + list(wrapped[1:]))

    def quadrature(self, *, self_consistent: bool = False) -> None:
        """The quadrature rules no stage showed (a self-consistent run's final
        Sigma plan, or rules recorded outside the one-shot stages), in eV.

        A self-consistent run shows its chi0 rules at the start of its SC
        stage, so they are not repeated here (the ``screening.chi0_rules``
        record keeps every rule); its Sigma table is the final map's plan."""
        from common.log import get_logger, record
        rules = quadrature_log.chi_rules()
        geometry, plans = quadrature_log.sigma_plan()
        # A table its stage printed (one-shot: chi0 under Screening, the one
        # Sigma plan under Self-energy) is not repeated here.
        if quadrature_log.shown("chi") or self_consistent:
            if rules and self_consistent:
                get_logger(__name__).debug("chi0 rules (all maps)", extra=record(
                    "screening.chi0_rules_all_maps", rules=rules))
            rules = []
        if quadrature_log.shown("sigma") and plans <= 1:
            geometry = None
        if not rules and geometry is None:
            return
        self._quadrature_heading = True
        self.heading("Quadrature windows")
        if rules:
            self.emit(f"  {'chi0 rules':<15}" + chi_rules_header())
            self.emit("  " + " " * 15 + underline(chi_rules_header()))
            for line in chi_rule_rows(rules):
                self.emit("  " + " " * 15 + line)
        if geometry is not None:
            head, rows = sigma_rule_detail_lines(geometry)
            if self_consistent:
                head = "final map: " + head
            elif plans > 1:
                head += f" (last of {plans} plans)"
            wrapped = wrap_value(head, first_col=LABEL + 2)
            self.emit_lines(kv_lines([("Sigma rules", wrapped[0])]) + list(wrapped[1:]))
            self.emit_lines("  " + row for row in rows)

    def results(self, *, band_slices, e_dft_ry, e_qp_ry, config, sym, wfn,
                sigma_result=None, sc_run=None) -> None:
        """RESULTS: the band edges of DFT, eqp0, eqp1 and the full-matrix H(QP),
        each relative to the DFT VBM, and the gap correction.

        The eqp0 / eqp1 rows are read back from the files this run wrote (rank
        zero, which wrote them); the DFT row is those files' DFT column, and
        the full-matrix row is ``e_qp_ry`` (the eigenvalues already in hand).
        ``sc_run`` (``gw.sc_report.last_run()``, a self-consistent run only)
        replaces the three QP rows with the accepted map's QSGW row
        (:func:`sc_results_lines`).
        """
        # Every rank reads its arrays to the host, as the gap block did; only
        # rank zero (which wrote the eqp files) reads them back and prints.
        dft = np.asarray(e_dft_ry, dtype=np.float64) * RYD_TO_EV
        qp = np.asarray(e_qp_ry, dtype=np.float64) * RYD_TO_EV
        if self.rank != 0:
            return
        b = band_slices
        valence = int(b.b2)                      # 1-based top valence band
        first = int(b.b0) + 1
        kpoints = np.asarray(wfn.kpoints, dtype=np.float64)
        rows: list = []
        dft_row = None
        for label, path in (("eqp0 (Sigma at E_DFT)", config.paths.eqp0_file),
                            ("eqp1 (Z-linearized)", config.paths.eqp1_file)):
            table = read_eqp_table(path, kpoints=kpoints)
            if table is None:
                continue
            labels, bands, e_dft, e_qp = table
            if dft_row is None:
                dft_row = ("DFT", e_dft, int(bands[0]), labels)
            rows.append((label, e_qp, int(bands[0]), labels))
        if dft_row is None:
            dft_row = ("DFT", dft, first, _k_labels(dft.shape[0], sym))
        rows.append(("full-matrix H(QP)", qp, first, _k_labels(qp.shape[0], sym)))
        rows.insert(0, dft_row)
        ef = getattr(sigma_result, "efermi_dft_ev", None)
        reference = getattr(sigma_result, "omega_reference_provenance", None)
        self.heading("Results")
        if sc_run is not None and sc_run.final is not None:
            # SC: eqp0 = eqp1 = the accepted map's spectrum (and e_qp_ry is the
            # same numbers), so one QSGW row against DFT.
            self.emit_lines(sc_results_lines(
                rows[0], rows[1], sc_run, valence_band=valence,
                ef_ev=None if ef is None else float(ef),
                reference=str(reference) if reference else None))
            return
        self.emit_lines(results_lines(rows, valence_band=valence))

    def timings(self, records, *, wall: float) -> None:
        """Print accumulated, non-overlapping major scientific stages.

        ``gw_jax.isdf`` and ``gw_jax.screening`` are inclusive parent timers.
        Their named child rows are therefore subtracted from a residual setup
        row instead of being added beside the parent.  This keeps the report's
        invariant explicit: every displayed stage contributes to the wall
        exactly once, while retaining the zeta/V and chi0/W distinctions that
        operators use to diagnose scaling. Printed once: a refusal raised after
        the completed run's table (the artifact gate) does not repeat it.
        """
        if self._timings_emitted:
            return
        self._timings_emitted = True
        rows = list(records)

        def total(predicate):
            chosen = [row for row in rows if predicate(row)]
            return _Band(sum(float(row["inclusive"]) for row in chosen),
                         plus=[tuple(row.get("path", (row["name"],))) for row in chosen])

        def top_level(*names):
            wanted = set(names)
            return total(lambda r: r["name"] in wanted
                         and tuple(r.get("path", (r["name"],)))
                         == (r["name"],))

        def outer(*names):
            """The named sections at any depth, less those nested in one of them
            (a stage section a manual stage now holds is no longer top-level)."""
            wanted = set(names)
            return total(lambda r: r["name"] in wanted and not any(
                str(parent) in wanted for parent in tuple(r.get("path", ()))[:-1]))

        def outer_prefixed(prefix, *, within=None, excluding=()):
            def selected(row):
                path = tuple(row.get("path", (row["name"],)))
                if not row["name"].startswith(prefix):
                    return False
                if within is not None and (not path or path[0] != within):
                    return False
                if any(str(parent).startswith(excluding) for parent in path[:-1]):
                    return False
                return not any(str(parent).startswith(prefix)
                               for parent in path[:-1])
            return total(selected)

        def partition(parent, prefixes, label):
            """Replace an inclusive band by disjoint descendants and residuals."""
            parents = [r for r in rows if r["name"] == parent]
            result = []
            for owner in parents:
                path = tuple(owner.get("path", (parent,)))
                selected = {tuple(r["path"]): r for r in rows
                            if tuple(r.get("path", ()))[:len(path)] == path
                            and len(r.get("path", ())) > len(path)
                            and r["name"].startswith(prefixes)}

                def visit(key, row, title):
                    children = [p for p in selected if p[:len(key)] == key
                                and len(p) > len(key)
                                and not any(q != p and len(q) > len(key)
                                            and p[:len(q)] == q for q in selected)]
                    for child in children:
                        name = selected[child]["name"].split(".", 1)[1]
                        visit(child, selected[child], label + " " + name)
                    residual = float(row["inclusive"]) - sum(
                        float(selected[p]["inclusive"]) for p in children)
                    result.append((title + (" other" if children else ""),
                                   _Band(residual, plus=(key,), minus=children).floor()))

                visit(path, owner, label)
            # A name may occur under the first-call probe and ordinary sweep.
            totals = {}
            for name, band in result:
                totals[name] = totals.get(name, 0.0) + band
            return list(totals.items())

        isdf_total = top_level("gw_jax.isdf")
        zeta = total(lambda r: r["name"] == "gw_jax.zeta_fit_chunked"
                     and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        zeta_transverse = outer_prefixed(
            "gw_jax.zeta_fit_transverse", within="gw_jax.isdf")
        # The bispinor's CC and TT tiles (V_q_compute_cc / _tt) are V(q) too.
        v_q = outer_prefixed("gw_jax.V_q_compute", within="gw_jax.isdf")
        restart_load = total(
            lambda r: r["name"] == "gw_jax.restart_load"
            and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        isdf_support = (
            isdf_total - zeta - zeta_transverse - v_q - restart_load).floor()

        screening_total = top_level("gw_jax.screening")
        # A tangential bank may call chi/W owners internally. Its inclusive
        # band already owns those seconds; do not print them a second time.
        chi0 = outer_prefixed("chi.", within="gw_jax.screening", excluding=("spole.",))
        w_screen = outer_prefixed("W.", within="gw_jax.screening", excluding=("spole.",))
        spole_rows = [r for r in rows if r["name"].startswith("spole.")
                      and tuple(r.get("path", ()))[:1] == ("gw_jax.screening",)
                      and not any(str(p).startswith("spole.")
                                  for p in r.get("path", ())[:-1])]
        minimax = outer("gw_jax.minimax_quadrature")
        w_persist = outer("gw_jax.persist_w0", "gw_jax.static_head")
        inside = lambda band: _Band(sum(
            float(r["inclusive"]) for r in rows
            if tuple(r.get("path", ()))[:1] == ("gw_jax.screening",)
            and tuple(r.get("path", ())) in band.plus), plus=[
                p for p in band.plus if p[:1] == ("gw_jax.screening",)])

        sigma_total = top_level("gw_jax.sigma", "gw_jax.sc_driver")
        sc_w_response = outer_prefixed("sc.w_response")
        setup_rt = total(lambda r: r["name"].startswith("gw_jax.runtime_stack."))
        setup_imp = top_level("gw_jax.imports")
        setup_in = top_level("gw_jax.startup")
        mean_field = outer("gw_jax.kin_ion_load")
        qp_solve = outer("gw_jax.solve_qp", "gw_jax.qp_eigh")
        result_writes = outer("gw_jax.output")
        verbose = self._verbose()

        if verbose:
            screening_details = []
            for name in dict.fromkeys(r["name"] for r in spole_rows):
                label = name.removeprefix("spole.")
                if label.startswith("device_wait."):
                    label = "wait before " + label.removeprefix("device_wait.")
                elif label.startswith("rank_wait."):
                    continue
                elif label == "passivity_held":
                    label = "passivity + held (fused)"
                if name == "spole.bank" and any(r["name"].startswith("bank.") for r in rows):
                    screening_details.extend(partition("spole.bank", ("bank.",), "bank"))
                    continue
                screening_details.append(("spole " + label,
                    total(lambda r: r in spole_rows and r["name"] == name)))
            screening_details.append(("spole rank synchronization",
                total(lambda r: r in spole_rows and r["name"].startswith("spole.rank_wait."))))
            screening_support = (screening_total - chi0 - w_screen
                                 - inside(minimax) - inside(w_persist)
                                 - sum(value for _, value in screening_details)).floor()
            sigma_refit = outer_prefixed("sigma.rule_refit")
            sigma_plan = outer_prefixed("sigma.rule_plan") - sigma_refit
            sigma_sweep = outer_prefixed("sigma.tau_sweep")
            sigma_details = [
                ("Sigma pending inputs", outer_prefixed("sigma.input_wait")
                 + outer_prefixed("sigma.finalize_input_wait")),
                ("Sigma exchange", outer_prefixed("sigma.exchange")),
                ("Sigma Hartree", outer_prefixed("sigma.hartree")),
                ("Sigma model validation", outer_prefixed("sigma.model_validate")),
                ("Sigma capacity", outer_prefixed("sigma.capacity")),
                ("Sigma branches", outer_prefixed("sigma.branches")),
                ("Sigma census", outer_prefixed("sigma.census")),
                ("Sigma finalize + writes", outer_prefixed("gw_jax.dynamic_sigma_finalize")),
            ]
            sigma_other = (sigma_total - sc_w_response - sigma_refit
                           - sigma_plan - sigma_sweep
                           - sum(value for _, value in sigma_details)).floor()
            stages = [
                ("runtime bring-up", setup_rt),
                ("pre-main + imports", setup_imp),
                ("input + run setup", setup_in),
                ("zeta", zeta),
                ("zeta transverse", zeta_transverse),
                ("V(q)", v_q),
                ("restart load", restart_load),
                ("ISDF setup + I/O", isdf_support),
                ("minimax quadrature", minimax),
                ("chi0", chi0),
                ("W", w_screen),
                *screening_details,
                ("spole other" if spole_rows else "screening support", screening_support),
                ("W persist + q0 head", w_persist),
                ("SC W response", sc_w_response),
                ("Sigma rule plan", sigma_plan),
                ("SC Sigma rule refit", sigma_refit),
                ("Sigma tau sweep", sigma_sweep),
                *sigma_details,
                ("Sigma other", sigma_other),
                ("mean-field load", mean_field),
                ("QP solve + diagonalize", qp_solve),
                ("result writes", result_writes),
            ]
        else:
            # Default user TIMING table: crisp physics stages only (no internal
            # spole/bank/Sigma plumbing sub-timers).  Disjoint subtraction from
            # screening_total keeps peak ownership exact with zero double-counting.
            spole_chi0 = outer("spole.chi0")
            head_dft = total(
                lambda r: r["name"] == "gw.head_dft"
                and "spole.screening_finalize" not in tuple(r.get("path", ()))[:-1]
                and "gw.head_dft" not in tuple(r.get("path", ()))[:-1])
            bank_names = ("spole.bank", "spole.bank_setup", "spole.screening_setup")
            spole_bank = total(lambda r: r in spole_rows and r["name"] in bank_names)
            spole_head = total(lambda r: r in spole_rows and r["name"] == "spole.screening_finalize")
            spole_model = total(lambda r: r in spole_rows
                                and r["name"] not in (*bank_names, "spole.screening_finalize"))
            chi0_band = chi0 + minimax + spole_chi0
            head_band = w_persist + spole_head + head_dft
            dyson_band = (screening_total - chi0 - inside(minimax) - inside(spole_chi0)
                          - inside(w_persist) - inside(head_dft)
                          - spole_head - spole_model).floor()
            has_dyson = float(w_screen) >= 0.005 or float(spole_bank) >= 0.005
            has_other_scr = any(float(b) >= 0.005
                                for b in (chi0_band, spole_model, head_band, sc_w_response))
            dyson_label = ("Dyson / W" if has_dyson else
                           "screening setup" if has_other_scr else "Screening")
            stages = [
                ("setup", setup_rt + setup_imp + setup_in),
                ("zeta", zeta),
                ("zeta transverse", zeta_transverse),
                ("V(q)", v_q),
                ("restart load", restart_load),
                ("wavefunctions", isdf_support),
                ("chi0", chi0_band),
                (dyson_label, dyson_band),
                ("tangential model", spole_model),
                ("head / wing", head_band),
                ("SC W response", sc_w_response),
                ("Self-energy", (sigma_total - sc_w_response).floor()),
                ("QP eigensolve", mean_field + qp_solve + result_writes),
            ]
        # A stage absent in a mode should not occupy a zero-valued report row.
        # Use the table's two-decimal display threshold so a floating-point
        # subtraction residual cannot survive the filter as ``0.00 s``.
        stages = [(name, band) for name, band in stages
                  if float(band) >= 0.005]
        accounted = sum(float(band) for _name, band in stages)
        other_s = max(float(wall) - accounted, 0.0)
        if verbose or other_s >= 0.005 or not stages:
            stages.append(("other driver work" if verbose else "other", _Band(
                other_s,
                plus=[tuple(r.get("path", (r["name"],))) for r in rows
                      if len(r.get("path", (r["name"],))) == 1],
                minus=[p for _name, band in stages for p in band.plus])))
        # Optional hierarchical children for default mode (emitted only when at
        # least two nonzero children exist, suppressing single-child tautology).
        extra_children: dict[str, list[tuple[str, _Band]]] = {}
        if not verbose:
            tang_sub = [
                ("Gram / Ritz eigensolve", outer("spole.gram_reduction")),
                ("passivity + held checks", outer("spole.passivity_held")),
                ("ordered optical projection", outer("spole.ordered_optical_projection")),
            ]
            tang_sub = [(lbl, b) for lbl, b in tang_sub if float(b) >= 0.005]
            if len(tang_sub) >= 2:
                extra_children["tangential model"] = tang_sub
            sigma_sub = [
                ("Hartree + exchange",
                 outer_prefixed("sigma.hartree") + outer_prefixed("sigma.exchange")),
                ("quadrature rules", outer_prefixed("sigma.rule_plan")),
                ("correlation (tau sweep)", outer_prefixed("sigma.tau_sweep")),
            ]
            sigma_sub = [(lbl, b) for lbl, b in sigma_sub if float(b) >= 0.005]
            if len(sigma_sub) >= 2:
                extra_children["Self-energy"] = sigma_sub
        # The table: each stage row is the sum of its parts, its device column
        # the largest pool high-water over the timing nodes the rows own.
        peak_of, n_ranks, host_run = _peak_reader(rows)
        table, leaves = [], []
        for parent, children in _group_stages(stages):
            parts = []
            for name, band in children:
                peak, _setter = peak_of(band)
                row_depth = 1 if parent else 0
                row = TimingRow(name, float(band), row_depth,
                                float(np.nanmax(peak)) / 1e9
                                if peak is not None else None)
                parts.append(row)
                if row.device_gb is not None:
                    leaves.append(row)
                for sub_name, sub_band in extra_children.get(name, ()):
                    sub_peak, _ = peak_of(sub_band)
                    parts.append(TimingRow(
                        sub_name, float(sub_band), row_depth + 1,
                        float(np.nanmax(sub_peak)) / 1e9
                        if sub_peak is not None else None))
            if parent:
                gbs = [row.device_gb for row in parts
                       if row.depth == 1 and row.device_gb is not None]
                table.append(TimingRow(
                    parent, sum(row.seconds for row in parts if row.depth == 1), 0,
                    max(gbs) if gbs else None))
            table += parts
        top_candidates = (leaves if verbose else
                          [r for r in table if r.depth == 0 and r.device_gb is not None] or leaves)
        top = max(top_candidates, key=lambda row: row.device_gb, default=None)
        from common.log import get_logger, record
        from lxkit import memory
        if self._verbose():
            log = get_logger(__name__)
            from common.timing import stage_sync
            phases = [(str(r["name"])[len("gw_jax.runtime_stack."):], float(r["inclusive"]))
                      for r in rows if str(r["name"]).startswith("gw_jax.runtime_stack.")]
            notes = []
            if phases:
                notes.append("runtime bring-up (rank 0) = " + " + ".join(
                    f"{p} {s:.2f}" for p, s in phases) + " s")
            notes.append("stage walls: " + ("device-attributed (LORRAX_STAGE_SYNC=1)"
                                            if stage_sync() else "host-attributed"))
            log.debug("timing notes: " + " | ".join(notes), extra=record("timing.notes", notes=notes))
            if any(r["name"].startswith("tau.") for r in rows):
                split = partition("sigma.tau_sweep", ("tau.",), "Sigma tau")
                log.debug("Sigma tau split", extra=record("timing.sigma_tau", rows=[
                    {"label": name, "seconds": float(band)} for name, band in split]))
            log.debug("timing table", extra=record("timing.stages", wall_s=float(wall), rows=[
                {"label": row.label, "depth": row.depth, "seconds": row.seconds,
                 "device_gb": row.device_gb} for row in table]))
        budget = memory.run().get("budget", 0.0) / 1e9
        self.heading("Timing")
        self.emit_lines(timing_lines(
            table, wall=float(wall), compile_summary=self._compile_summary(),
            hide_zero=not verbose, append_other=False,
            budget_gb=budget or None,
            device_peak=(top.device_gb, top.label) if top is not None else None,
            host_peak=((float(np.nanmax(host_run)) / 1e9, float(np.nanmin(host_run)) / 1e9)
                       if host_run is not None else None),
            n_ranks=n_ranks))
        if self._verbose():
            self._stage_memory(rows, stages, wall=wall)
            taken = memory.routes()
            if taken:
                get_logger(__name__).debug("routes taken", extra=record("memory.routes", routes=taken))
            self.routing_summary()
        if top is not None and budget:
            from common.report_blocks import memory_budget_message
            warning = memory_budget_message(top.device_gb, budget, where=top.label)
            if warning is not None:
                self.warn(warning, indent=2)
        self.memory_model()

    def _stage_memory(self, rows, stages, *, wall) -> None:
        """Per-stage device/host memory DEBUG receipts (verbose only)."""
        from common import gpu_utils, timing
        from common.log import get_logger, record
        from lxkit import memory
        log = get_logger(__name__)
        paths = [tuple(r.get("path", (r["name"],))) for r in rows]
        selfs = [_rank_peaks(r, "peak_self") for r in rows]
        hosts = [_rank_peaks(r, "host") for r in rows]
        rises = [_rank_peaks(r, "host_rise") for r in rows]
        if not any(np.any(np.isfinite(v)) for v in selfs + hosts):
            return
        row_peak, n_ranks, _host_run = _peak_reader(rows)
        pad = lambda v: v if len(v) == n_ranks else np.full(n_ranks, np.nan)
        gb = lambda value: (None if value is None or not np.isfinite(value)
                            else round(float(value) / 1e9, 4))

        def row_host(band):
            """Max over ranks of the row's host mark and of the rise it caused (bytes)."""
            mine = [i for i, p in enumerate(paths)
                    if band.owns(p) and np.any(np.isfinite(hosts[i]))]
            if not mine:
                return None, None
            mark = np.nanmax([np.nanmax(hosts[i]) for i in mine])
            rise = np.nanmax(np.nansum([pad(rises[i]) for i in mine], axis=0))
            return mark, rise

        table = []
        for name, band in stages:
            peak, setter = row_peak(band)
            mark, rise = row_host(band)
            if peak is None and mark is None:
                continue
            finite = peak is not None and np.any(np.isfinite(peak))
            table.append({
                "stage": name,
                "peak_max_gb": gb(np.nanmax(peak)) if finite else None,
                "peak_min_gb": gb(np.nanmin(peak)) if finite else None,
                "host_gb": gb(mark), "host_rise_gb": gb(rise),
                "set_by": " > ".join(setter[-2:])})
        log.debug("per-stage memory", extra=record(
            "memory.stages", ranks=n_ranks, rows=table,
            held_on_host_gb={name: gb(nbytes)
                             for name, nbytes in gpu_utils.host_holds().items()},
            # Constructor sub-stages with their own pool high-water
            # (TimingNode.peak): what the reduction, passivity and head prices
            # are calibrated against.
            substages=[line.strip() for line in _substage_peak_lines(paths, rows)]))
        priced = []
        for row in memory.receipts():
            peak = _rank_peaks(row, "measured")
            peak = np.where(peak >= 0, peak, np.nan)
            worst = float(np.nanmax(peak)) if np.any(np.isfinite(peak)) else -1.0
            priced.append({"line": memory.receipt_line(row["stage"], row["price"], worst,
                                                       row["exact"], row["source"]),
                           "count": int(row["count"])})
        if priced:
            log.debug("priced stages", extra=record("memory.priced", stages=priced))
        reads, seconds = timing.instrument_cost()
        log.debug("memory sizing", extra=record(
            "memory.sizing", minimum_to_complete=memory.sizing()["line"],
            findings=list(memory.findings()) if memory.STRICT else []))
        log.debug("memory instrument", extra=record(
            "memory.instrument", source=memory.instrument()["source"] or "none",
            mode="calibrate" if memory.CALIBRATE else "production",
            boundary_reads=int(reads), boundary_seconds=float(seconds),
            wall_fraction=float(seconds / wall) if wall else 0.0))


__all__ = ["GWProductionReport"]
