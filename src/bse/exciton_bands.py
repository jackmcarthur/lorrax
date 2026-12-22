"""Exciton bandstructure E_S(Q) along a high-symmetry Q path (TDA, or the full BSE).

Finite-momentum TDA BSE ``H_Q = D_Q + V_Q − W`` in the pair basis
``|v k, c k+Q⟩`` (LORRAX convention: electron leg shifted by +Q), solved at
every Q of a user-supplied high-symmetry path with ONE compiled engine.

``full_bse = true`` solves the full problem at every Q instead,
``K z = omega Sigma z`` with ``K = [[A(Q), B(Q)], [B(Q)^H, conj A(-Q)]]``:
the antiresonant pair is ``(v at k+Q, c at k)``, so the htransform also
returns the BSE valence bands at k + Q (``build_pair_stacks``) and each Q's
payload carries them to ``bse_nontda`` as ``data['partner']``
(``bse_nontda.operand_sets`` has the derivation).  There is no ``B = B^T``
and no ``+-`` pairing of roots at a general Q, so the solver is the
structure-preserving Davidson's unpaired form (``full_bse_solver =
davidson``) or the dense reference (``dense``, at most 4096 transitions).
The rest of this docstring describes both:

  * **Q path** — read from the SAME ``K_POINTS crystal_b`` block (QE-style,
    labels via ``#``) that the htransform bandstructure driver consumes;
    parsing / node labels / path-distance accumulation reuse
    ``bandstructure.htransform`` (``generate_kpath_from_qe_segments`` /
    ``initialize_kpath``).  One path format in the package.
  * **ψ_c(k+Q, r_μ), ε_c(k+Q)** — htransform (``bse_setup.compute_wfns_fi``
    with an explicit q-list = {k + Q}): mutually consistent eigenpairs of
    one interpolated fH_{k+Q}; no shifted NSCF, no Sternheimer
    (arbitrary_q_bse.md §1/§2a-b).  htransform returns cell-periodic u at
    wrapped labels — the same torus convention as the stored grid ψ.  The fH
    is built over the FULL loaded band window (all valence + all conduction of
    the input, e.g. nband=40 = 26v+14c), EXACTLY as the standard SP
    bandstructure driver builds it; the BSE conduction bands are a sub-window
    returned interior to it, guarded above by the extra conduction bands so no
    selection boundary cuts a near-degenerate pair.  Running on a sliver
    conduction window instead makes the off-grid caches ring 100-1000 meV
    (spurious exciton dips); use a full-band input.
  * **Direct kernel W(k−k')** — UNCHANGED coarse tiles + coarse-k FFT
    convolution (all k-differences stay on-grid when every conduction leg
    shifts by the same Q; §2c per-element verification).  The matvec is the
    ONE production trial-stack matvec (``bse_stack_matvec``) with the
    conduction slots holding the Q-shifted caches — no parallel kernel.
  * **Exchange V_Q** — from ``bse.vq_interp``:
      ``--vq-mode=interp``  F-scheme + b26p interpolation (fast; ONE jitted
                            evaluator, per-Q dispatch-only).  SLAB ONLY —
                            the model's per-|G_z| channels exist only on a
                            q_z=0 slab, and a bulk deck is refused by name.
      ``--vq-mode=refit``   per-Q ζ refit (compute-don't-interpolate — the
                            off-grid GROUND TRUTH; expensive).  Nothing in
                            it is 2-D: on a ``sys_dim=3`` deck it contracts
                            with the PRODUCER's own Coulomb entry point, so it is
                            the arbitrary-Q exchange a bulk crystal runs,
                            not merely a checking mode.
      ``--vq-mode=ongrid``  no model at all: the stored ``V_qmunu[wrap(+Q)]``
                            tile, exact, but only at Q on the coarse
                            exchange-tile grid — which ``--q-per-segment``
                            (a FLOOR of 16 by default, because E_S(Q) on a
                            path is a bandstructure) puts most Q off.
    Momentum labeling: the pair density conj(ψ_c[k+Q]) ψ_v[k] pairs with
    the tile at TILE momentum q = wrap(+Q) (rho = conj(ψ_v) ψ_c has momentum +Q,
    ``vq_interp`` docstrings); on-grid this is exactly the stored
    ``V_qmunu[wrap(+Q)]`` slot.

    WHICH WINDOW THE REFIT FITS ζ' ON — ``--refit-window``, and it decides
    which gate certifies the run.  ``zeta`` (default) fits on the producer's
    own ζ-fit window, reproduces the stored ``V_qmunu`` tiles, and is
    certified BY that tile identity (``vq_interp.refit_ongrid_null``).  That
    needs the parent ISDF basis to span the ζ-fit window's Galerkin rank
    bound, ``n_μ,parent · n_s ≥ nk · nb_ζ``, and a wide GW window can exceed
    it — on the Si 4×4×4 / 960-centroid / 60-band lineage the bound is 3840
    against a basis of 1920 and ``build_fH_R`` correctly refuses.  ``bse``
    fits ζ' on the DECK's window instead, i.e. the BSE window plus its
    conduction guards: the exchange contracts BSE-window pairs and nothing
    else, so that window carries every pair density the kernel will ask for,
    and the bound drops with it.  The price is that ζ' ≠ ζ, so the stored
    tiles do NOT come back and the tile null is unavailable — the gate moves
    up to the CONTRACTED object (:func:`_certify_refit_against_stored`): at
    every path Q that lands on the coarse exchange-tile grid the BSE is solved
    twice in the same scan, once through the refit exchange and once through
    the producer's stored tile, and the eigenvalues must agree to
    the tolerance ``--cert-grade`` names.  The two modes are not a tolerance
    apart; they certify different objects, and the windowed one certifies the
    object that is published.  ``--cert-grade`` selects between exactly two
    NAMED module constants and never a number — :data:`CERT_TOL_BY_GRADE`,
    whose two entries carry the whole argument; on a pass the grade and the
    certified worst travel into the provenance line, the ``.dat`` and the plot.
  * **Γ endpoint** — at exactly Γ the production q=0 tile is used (stored
    head-body convention: compute_vcoul zeroes G=0, the mini-BZ-averaged
    head is the loader's rank-1 injection).  At every finite Q the G=0 term
    of v(Q+G) is KEPT (BGW ``energy_loss`` convention; finite_q_bse.md) —
    the physical nonanalytic exchange branch, so E(Q→0) need not equal
    E(Γ) on the longitudinal states.  Both facts are written into the .dat
    header.
  * **THE Q-PATH LOOP** — ``solve_path`` iterates over ``solve_indices`` in a
    Python host loop, slicing each Q's operands through one compiled
    ``row_kernel`` and invoking one cached, compiled Davidson (or full-BSE)
    solver over the stack matvec (keyed by ``davidson_plan_key``): ONE compiled
    solver serves every Q without per-Q recompilation.
    Interpolated V_Q are Hermitized (0.5(V+V^H)) — commutes with the pair
    contraction; the anti-Hermitian residue is stencil noise.

Outputs: ``<prefix>.dat`` (path distance, Q, the route that produced each
row, lowest n_eig in eV, labeled header) and ``<prefix>.png`` (bands along
the path, high-symmetry ticks).

Band-pad guard: mesh padding adds ψ=0 conduction/valence slots; with ε=0
they would alias into the LOW spectrum (ε_c,pad − ε_v ≈ −ε_v).  Pad
energies are pushed out of the window (ε_c,pad=+1e3 Ry, ε_v,pad=−1e3 Ry) —
pad transitions then sit at +2e3 Ry, harmless to the lowest n_eig.  (No-op
at 1×1 mesh: there are no pads.)

Run (never on a login node; module-free srun+shifter runner):
    python -m bse.exciton_bands -i cohsex.in --vq-mode refit
The input file must carry a K_POINTS crystal_b block (the Q path) and the BSE
deck keys it shares with bse.bse_jax (number_val_bands_fine,
number_cond_bands_fine, number_eigenvalues, solver, eqp_corrections ...).
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from functools import partial, wraps

from runtime import debug_print, initialize_communicator_stack

from common.log import get_logger, message, record
from common.provenance import lorrax_version, provenance_header
from runtime.run_session import RunSession
from .bse_deck import (DeckError, Key, as_bool, check_fine_grid_keys, deck_params,
                       deck_source, eqp_file, read_settings, refuse_retired_keys,
                       refuse_retired_solver, spin_kernel)
from .bse_deck import _FALSE as _DECK_FALSE

log = get_logger(__name__)
_LOGGER = log     # the module logger, where a ``log`` parameter or local shadows it

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "np", "jax", "jnp", "lax", "Mesh", "NamedSharding", "P",
    "DEFAULT_MODE", "DEGENERACY_TOL_RY", "MODES",
    "ScientificProductionReport", "StageSequence", "kv_block_lines", "stage_row",
    "emit_file_written", "emit_milestone",
    "Setting", "abs_path", "band_range", "policy",
    "payload_w_r", "maybe_real_w_r", "head_shifted_eps_c",
    "load_bse_data_from_restart_sharded", "decimate_W_q_to_subgrid",
    "w_pair_embedding", "resolve_w_head_densify", "PAD_EPS_GUARD_RY",
    "_find_restart_file", "create_mesh_xy_from_flags", "make_bse_shardings",
    "exchange_tiles", "exchange_tile_momentum",
    "path_routes", "apply_eqp_to_bse_window", "require_valence_pad_guard",
    "vq_interp", "deck_flag_rows", "exb_method_rows", "exb_parameter_rows",
    "exciton_band_results_lines", "galerkin_rows", "locality_rows",
    "lorrax_dat_header", "path_node_lines", "qpath_label_string",
    "device_put_process_local", "eigh_local", "svd_local", "_mesh_key",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jax = jnp = lax = Mesh = NamedSharding = P = _LAZY
    DEFAULT_MODE = DEGENERACY_TOL_RY = MODES = _LAZY
    ScientificProductionReport = StageSequence = kv_block_lines = stage_row = _LAZY
    emit_file_written = emit_milestone = _LAZY
    Setting = abs_path = band_range = policy = _LAZY
    payload_w_r = maybe_real_w_r = head_shifted_eps_c = _LAZY
    load_bse_data_from_restart_sharded = decimate_W_q_to_subgrid = _LAZY
    w_pair_embedding = resolve_w_head_densify = PAD_EPS_GUARD_RY = _LAZY
    _find_restart_file = create_mesh_xy_from_flags = make_bse_shardings = _LAZY
    exchange_tiles = exchange_tile_momentum = _LAZY
    path_routes = apply_eqp_to_bse_window = require_valence_pad_guard = _LAZY
    vq_interp = deck_flag_rows = exb_method_rows = exb_parameter_rows = _LAZY
    exciton_band_results_lines = galerkin_rows = locality_rows = _LAZY
    lorrax_dat_header = path_node_lines = qpath_label_string = _LAZY
    device_put_process_local = eigh_local = svd_local = _mesh_key = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.band_degeneracy import DEFAULT_MODE, DEGENERACY_TOL_RY, MODES
    from common.collectives import device_put_process_local
    from common.preprocessing_output import (ScientificProductionReport,
                                             StageSequence, kv_block_lines,
                                             stage_row)
    from common.production_report import emit_file_written, emit_milestone
    from common.report_blocks import Setting
    from common.scientific_output import abs_path, band_range, policy
    from distrib_la import eigh_local, mesh_key as _mesh_key, svd_local
    from .bse_deck import find_restart_file as _find_restart_file
    from .bse_davidson_helpers import payload_w_r
    from .bse_stack_matvec import maybe_real_w_r
    from .bse_head import head_shifted_eps_c
    from .bse_io import (load_bse_data_from_restart_sharded, decimate_W_q_to_subgrid,
                         w_pair_embedding, resolve_w_head_densify, PAD_EPS_GUARD_RY)
    from .bse_ring_comm import create_mesh_xy_from_flags, make_bse_shardings
    from .exchange_path import (exchange_tiles, exchange_tile_momentum, path_routes)
    from .bse_window import (apply_eqp_to_bse_window, require_valence_pad_guard)
    from . import vq_interp
    from .report_lines import (deck_flag_rows, exb_method_rows,
                               exb_parameter_rows, exciton_band_results_lines,
                               galerkin_rows, locality_rows, lorrax_dat_header,
                               path_node_lines, qpath_label_string)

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


def _lazy_jit(*jit_args, **jit_kwargs):
    """Defer ``jax.jit`` decoration until first call so import stays JAX-free."""
    def _decorate(fn):
        def _compile():
            _load_deps()
            compiled = _wrapped._compiled
            if compiled is None:
                compiled = jax.jit(fn, *jit_args, **jit_kwargs)
                _wrapped._compiled = compiled
            return compiled

        @wraps(fn)
        def _wrapped(*args, **kwargs):
            return _compile()(*args, **kwargs)

        _wrapped._compiled = None
        _wrapped.lower = lambda *a, **kw: _compile().lower(*a, **kw)
        _wrapped.trace = lambda *a, **kw: _compile().trace(*a, **kw)
        _wrapped.clear_cache = lambda: (
            _wrapped._compiled.clear_cache() if _wrapped._compiled is not None else None
        )
        return _wrapped
    return _decorate


def _open_session(report_path, timers=None):
    _ensure_runtime()
    return RunSession(
        RUNTIME, "exciton_bands", ScientificProductionReport, report_path,
        stages=_EXB_STAGES,
        driver="exciton-bands", purpose="exciton bandstructure")


def __getattr__(name: str):
    if name == "EXB_KEYS":
        return _exb_keys()
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

RY2EV = 13.6056980659
# PAD_EPS_GUARD_RY is imported, not defined: it belongs at the loader seam
# (``bse_io``) so every BSE driver inherits the same guard, instead of this
# one repairing a wrong ε pad locally as it used to.

#: ``--refit-window=bse`` certification tolerance, in meV, on the CONTRACTED
#: object: BSE eigenvalues at an on-grid Q through the refit exchange against
#: the same eigenvalues through the producer's stored ``V_qmunu`` tile.
#:
#: NOT A FLAG, DELIBERATELY.  A windowed ζ' does not reproduce the stored
#: TILES (see ``vq_interp.refit_window_view``), so the tile-level bracket is
#: unavailable and this is the only thing standing between a re-fitted ζ' and
#: a published curve.  A CLI knob on it is a knob for making a failed
#: certification pass, and the failure mode it guards — an off-grid exchange
#: built on a ζ' that is subtly not the same operator — is silent by
#: construction.  0.01 meV is two orders below the ~1 meV scale on which
#: exciton multiplets are resolved on this lineage and four below the 14.1 meV
#: the un-orthonormal Galerkin route would have printed.  If it fails, the
#: window is wrong or the basis cannot span it; report, do not widen.
REFIT_CERT_TOL_MEV = 0.01

#: The SECOND certification grade, and it is a grade rather than a dial.
#:
#: 1.0 meV, for a deliverable whose features live at TENS of meV: an exciton
#: band structure read as a picture — where the dispersion is, which valley is
#: lowest, how the multiplets order along the path.  A curve certified here is
#: NOT a reference number and must never be quoted as one.
#:
#: WHY IT EXISTS.  The windowed-ζ' route carries a representability error with
#: no downfold in it at all, and on the Si 4×4×4 / μ=960 lineage it was 0.858
#: meV — 86x over :data:`REFIT_CERT_TOL_MEV`, so at reference grade that route
#: produces no picture, and the only path to 0.01 meV off-grid is a
#: 2x-centroid GW re-run.  Refusing to draw a 10 meV feature because a 0.9 meV
#: floor is not a 0.01 meV floor is the wrong trade for a picture and the right
#: one for a number, so both are named and the default stays the number.
#:
#: **1.0 meV IS NOT A CLAIM THAT ANY PARTICULAR DECK CLEARS IT, and on that
#: deck it does not.**  The 0.858 meV was measured at the four on-grid Q a
#: ``--q-per-segment 1`` path reaches, all of them segment CORNERS.  Run the
#: same parent on a real bandstructure path (``--q-per-segment 16``, which is
#: the default) and the interior on-grid Q are a different population: 22.952
#: meV at (0, ¼, ¼) and 6.110 meV at (¼, ¼, ¼), against 0.841 / 0.034 / 0.020
#: at the corners the old control shared.  See
#: ``tests/known_failures/2026-08-11-refit-vq-sharded-fetch-and-cert-grades.md``
#: §4.  So this grade is a statement about what a PICTURE needs, never a
#: prediction about a route, and a deck that misses it is telling you its
#: exchange error is the size of the features — which is the one thing a
#: figure must not be drawn through.
#:
#: WHAT IT IS NOT.  Not a free dial: there are exactly TWO grades, both module
#: constants, and ``--cert-grade`` selects between them by name.  Nothing on
#: the command line, in the environment or in a deck can produce a third
#: tolerance.  The dual-solve certification RUNS unchanged at this grade and
#: REFUSES above it — a visualization-grade run that fails is still a run that
#: wrote no ``.dat`` and no ``.png``.  And on a pass the grade and the
#: certified NUMBER are stamped into the run's provenance block, the ``.dat``
#: header and the rendered plot, so a figure cannot be separated from the
#: tolerance it was drawn under.
CERT_TOL_VISUALIZATION_MEV = 1.0

#: The whole tolerance surface, by name.  A grade is chosen from this table
#: and nowhere else; ``--cert-grade``'s ``choices`` are its keys, so an
#: unknown grade is an argparse refusal rather than a silent default.
CERT_TOL_BY_GRADE = {
    "reference": REFIT_CERT_TOL_MEV,
    "visualization": CERT_TOL_VISUALIZATION_MEV,
}

#: What a stamped artefact says about itself.  One spelling, used by the
#: provenance line, the ``.dat`` header and the plot, so the three cannot
#: drift apart and a grep for the words finds all three.
CERT_GRADE_LABEL = {
    "reference": "reference grade",
    "visualization": "visualization grade",
}


def cert_grade_stamp(grade: str, worst_mev: float) -> str:
    """The one-line certification stamp: the GRADE and the NUMBER, together.

    A grade without its number invites "certified" to be read as "exact", and
    a number without its grade invites a 0.9 meV curve to be quoted as a
    reference. They travel as one string or the claim is not made.
    """
    return (f"CERTIFIED {CERT_GRADE_LABEL[grade]}: worst max|dE_S| "
            f"{worst_mev:.5f} meV against the "
            f"{CERT_TOL_BY_GRADE[grade]:g} meV {grade} gate")


def _gather_host(x):
    """Gather a ``jax.Array`` to a full host numpy array, identical on every
    process, whether it is REPLICATED or PROCESS-SPANNING.

    ONE line of delegation to :func:`common.collectives.gather_to_host`, whose
    docstring owns the three-arm branch and the incidents behind it.  The
    wrapper is not free-standing: ``tests/test_bse_gather_and_mesh.py``
    ratchets it, and its four siblings, to REACH that service — the gate
    exists because five hand-rolled copies of this branch had drifted, three
    of them onto ``tiled=False``, which raises on exactly the arrays their
    callers feed them.

    WHAT THIS DRIVER FEEDS IT, NOW.  Only ``evs_dev`` — the per-Q Davidson
    roots, replicated.  The driver's own log line records that such
    an array reports ``fully_addressable=False`` at P=64 (job 7882507), so it
    takes the service's ``is_fully_replicated`` arm: a LOCAL buffer read, no
    collective.  The one caller that used to hand this function a μ-sharded,
    genuinely process-spanning array — the on-grid diagnostic gate — no longer
    does; it contracts μ on device instead (see
    :func:`_gate_stats_on_device` for the three warm-up attempts that failed
    to make that gather work under impl=mpi).  So this driver now issues no
    cross-process host gather at all.
    """
    from common.collectives import gather_to_host
    return gather_to_host(x)


_EXB_KERNELS: dict = {}

#: Maximum periodic fractional Q step ``||wrap(Q_i - Q_{prev})||_2`` allowed
#: for adiabatic warm-start continuation.  Larger jumps (segment corners,
#: coarse ``--q-per-segment 1`` paths, or discontinuities) cold-start cleanly.
WARM_START_MAX_DQ = 0.15

#: Minimum normalized conduction Bloch overlap quality required for adiabatic
#: warm-start continuation (tightened from 0.6 to prevent cross-sector trapping).
WARM_START_MIN_OVERLAP = 0.85

_MPL_LOCK = threading.Lock()
_MPL_STATE: dict = {"thread": None, "plt": None, "err": None}


def _start_mpl_preimport() -> None:
    """Start a rank-0 daemon thread to pre-import ``matplotlib.pyplot`` (Agg)
    and warm font/mathtext caches behind GPU Davidson compute so
    ``exb.outputs`` does not stall all ranks."""
    with _MPL_LOCK:
        if _MPL_STATE["plt"] is not None or _MPL_STATE["thread"] is not None:
            return

        def _worker():
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.font_manager as _fm
                import matplotlib.mathtext as _mt
                import matplotlib.pyplot as plt
                # Warm font discovery, mathtext parsing, and an Agg draw
                # behind Davidson compute so exb.outputs renders immediately.
                _ = _fm.fontManager
                _ = _mt.MathTextParser("agg")
                _fig = plt.figure(figsize=(1.0, 1.0))
                _ax = _fig.add_subplot(111)
                _ax.set_ylabel("$E_S(Q)$ (eV)")
                _fig.canvas.draw()
                plt.close(_fig)
                _MPL_STATE["plt"] = plt
            except Exception as exc:                                  # noqa: BLE001
                _MPL_STATE["err"] = exc

        th = threading.Thread(target=_worker, name="lorrax-mpl-preimport", daemon=True)
        _MPL_STATE["thread"] = th
        th.start()


def _get_pyplot():
    """Return ``matplotlib.pyplot`` (Agg), joining the pre-import thread if started."""
    th = _MPL_STATE["thread"]
    if th is not None:
        th.join()
    if _MPL_STATE["plt"] is not None:
        return _MPL_STATE["plt"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MPL_STATE["plt"] = plt
    return plt


def _periodic_dq_norm(q_curr, q_prev) -> float:
    """Periodic Euclidean distance ``||wrap(q_curr - q_prev)||_2`` in crystal coords."""
    _load_deps()
    dq = np.asarray(q_curr, dtype=np.float64) - np.asarray(q_prev, dtype=np.float64)
    dq -= np.rint(dq)
    return float(np.linalg.norm(dq))


def _q_row_payload_kernel(mesh_xy: Mesh, has_head: bool, has_partner: bool):
    """Fused, cached per-Q slice + factorized conduction slice kernel."""
    _load_deps()
    key = ("q_row_payload", _mesh_key(mesh_xy), bool(has_head), bool(has_partner))
    if key in _EXB_KERNELS:
        return _EXB_KERNELS[key]
    sh = make_bse_shardings(mesh_xy)
    sh_c_yx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    out_sh = ((sh.psi_x, sh.psi_y, sh_c_yx, sh.eps, sh.V)
              + ((NamedSharding(mesh_xy, P()),) if has_head else ())
              + ((sh.psi_x, sh.psi_y, sh.eps) if has_partner else ()))

    @partial(jax.jit, out_shardings=out_sh)
    def _slice_row(psi_cQ_X, psi_cQ_Y, eps_cQ, V_Q, i, *extra):
        c_X = lax.dynamic_index_in_dim(psi_cQ_X, i, 0, keepdims=False)
        c_Y = lax.dynamic_index_in_dim(psi_cQ_Y, i, 0, keepdims=False)
        return (
            c_X,
            c_Y,
            lax.with_sharding_constraint(c_Y, sh_c_yx),
            lax.dynamic_index_in_dim(eps_cQ, i, 0, keepdims=False),
            lax.dynamic_index_in_dim(V_Q, i, 0, keepdims=False),
            *(lax.dynamic_index_in_dim(a, i, 0, keepdims=False) for a in extra),
        )

    _EXB_KERNELS[key] = _slice_row
    return _slice_row


def _ongrid_q_torus_map(Qpath: np.ndarray, nkx: int, nky: int, nkz: int,
                        *, tol: float = 1e-8):
    """Exact torus index map ``(nQ, nk)`` int32 when every ``Q`` in ``Qpath``
    lands on the BSE k-grid ``(nkx, nky, nkz)`` within ``tol`` fractional
    lattice units, else ``None``.

    Entry ``torus_idx[iQ, ik]`` is the flat C-order index of ``(k_ik + Q_iQ) mod 1``
    on ``(nkx, nky, nkz)``, matching LORRAX's periodic Bloch convention.
    """
    _load_deps()
    q_arr = np.asarray(Qpath, dtype=np.float64)
    grid = np.array([int(nkx), int(nky), int(nkz)], dtype=np.int64)
    nk = int(grid[0] * grid[1] * grid[2])
    if q_arr.ndim != 2 or q_arr.shape[1] != 3:
        return None
    if q_arr.shape[0] == 0:
        return np.empty((0, nk), dtype=np.int32)
    frac = q_arr * grid[None, :]
    shift_int = np.rint(frac).astype(np.int64)
    if float(np.max(np.abs(frac - shift_int))) > float(tol):
        return None
    ix, iy, iz = np.meshgrid(
        np.arange(int(nkx), dtype=np.int64),
        np.arange(int(nky), dtype=np.int64),
        np.arange(int(nkz), dtype=np.int64),
        indexing="ij",
    )
    ix = ix.reshape(1, nk)
    iy = iy.reshape(1, nk)
    iz = iz.reshape(1, nk)
    jx = (ix + shift_int[:, 0:1]) % int(nkx)
    jy = (iy + shift_int[:, 1:2]) % int(nky)
    jz = (iz + shift_int[:, 2:3]) % int(nkz)
    return ((jx * int(nky) + jy) * int(nkz) + jz).astype(np.int32)


def _ongrid_q_stack_program(mesh_xy: Mesh, full_bse: bool):
    """Cached sharded torus-permutation program for exact on-grid ``Q+k`` stacks."""
    _load_deps()
    key = ("ongrid_q_stacks", _mesh_key(mesh_xy), bool(full_bse))
    fn = _EXB_KERNELS.get(key)
    if fn is not None:
        return fn
    x5 = NamedSharding(mesh_xy, P(None, None, None, None, "x"))
    y5 = NamedSharding(mesh_xy, P(None, None, None, None, "y"))
    rep = NamedSharding(mesh_xy, P())
    if not full_bse:
        @partial(jax.jit, out_shardings=(x5, y5, rep))
        def _perm_tda(psi_c_X, psi_c_Y, eps_c, idx):
            return (jnp.take(psi_c_X, idx, axis=0),
                    jnp.take(psi_c_Y, idx, axis=0),
                    jnp.take(eps_c, idx, axis=0))
        fn = _EXB_KERNELS[key] = _perm_tda
    else:
        @partial(jax.jit, out_shardings=(x5, y5, rep, x5, y5, rep))
        def _perm_full(psi_c_X, psi_c_Y, eps_c, psi_v_X, psi_v_Y, eps_v, idx):
            return (jnp.take(psi_c_X, idx, axis=0),
                    jnp.take(psi_c_Y, idx, axis=0),
                    jnp.take(eps_c, idx, axis=0),
                    jnp.take(psi_v_X, idx, axis=0),
                    jnp.take(psi_v_Y, idx, axis=0),
                    jnp.take(eps_v, idx, axis=0))
        fn = _EXB_KERNELS[key] = _perm_full
    return fn


def _build_ongrid_q_stacks(data: dict, torus_idx: np.ndarray, mesh_xy: Mesh,
                           *, full_bse: bool = False):
    """Exact on-grid ``(psi_cQ_X, psi_cQ_Y, eps_cQ, partner)`` by permuting
    resident restart wavefunctions and energies along ``torus_idx`` (zero
    htransform Galerkin solve, zero host round-trip)."""
    _load_deps()
    idx_dev = device_put_process_local(
        np.asarray(torus_idx, dtype=np.int32), NamedSharding(mesh_xy, P()))
    fn = _ongrid_q_stack_program(mesh_xy, full_bse)
    if not full_bse:
        cX, cY, ec = fn(data["psi_c_X"], data["psi_c_Y"], data["eps_c"], idx_dev)
        return cX, cY, ec, None
    cX, cY, ec, vX, vY, ev = fn(
        data["psi_c_X"], data["psi_c_Y"], data["eps_c"],
        data["psi_v_X"], data["psi_v_Y"], data["eps_v"], idx_dev)
    partner = dict(psi_vQ_X=vX, psi_vQ_Y=vY, eps_vQ=ev,
                   psi_c_X=data["psi_c_X"], psi_c_Y=data["psi_c_Y"],
                   eps_c=head_shifted_eps_c(data["eps_c"], data))
    return cX, cY, ec, partner


def _resolve_isdf_and_dedup_centroids(restart_file, params, input_file, *,
                                      n_rmu_bundle, wfn, log):
    """Resolve the active ISDF centroid file and return fractional coordinates for star-dedup."""
    centroids_path, keep_idx = resolve_isdf_basis(
        restart_file, params, input_file, n_rmu_bundle=n_rmu_bundle, log=log,
        fft_grid=tuple(int(x) for x in wfn.fft_grid))
    from file_io.centroids import read_centroid_table, rows_to_frac
    _, rows, lattice, _ = read_centroid_table(
        centroids_path, tuple(int(x) for x in wfn.fft_grid))
    if keep_idx is not None:
        rows = rows[np.asarray(keep_idx, dtype=np.int64)]
    return centroids_path, keep_idx, rows_to_frac(rows, lattice), tuple(int(x) for x in lattice)


def _prepare_qpath_star_dedup(Qpath, data, sym, *, kgrid_bse, w_coarse_grid, log,
                              centroids_frac=None, fft_grid=None):
    """Resolve exchange-tile grid and run early Q-star dedup before Stage 2."""
    _load_deps()
    V_ongrid = data.get("V_q_full")
    kgrid_vq = kgrid_bse
    vq_src = "the bundle grid"
    if V_ongrid is None and data.get("V_q_irr") is not None:
        V_ongrid = data["V_q_irr"]
    if V_ongrid is None and data.get("V_q_coarse") is not None:
        V_ongrid = data["V_q_coarse"]
        kgrid_vq = np.asarray(data["V_q_coarse_grid"], dtype=np.int64)
        vq_src = "the COARSE restart grid (kgrid_fine densification)"
    dedup_kgrids = [kgrid_bse, kgrid_vq]
    if w_coarse_grid is not None:
        wcg = tuple(int(s) for s in w_coarse_grid.split(","))
        if len(wcg) == 3:
            dedup_kgrids.append(np.asarray(wcg, dtype=np.int64))
    q_star_u, q_star_inv = dedup_star_qpath(
        Qpath, sym=sym, kgrids=tuple(dedup_kgrids),
        centroids_frac=centroids_frac, fft_grid=fft_grid)
    Qpath_u = Qpath[q_star_u]
    nQ_path, nQ_u = int(Qpath.shape[0]), int(Qpath_u.shape[0])
    if nQ_u < nQ_path:
        log(f"  [star-dedup] Q-path reduced {nQ_path} -> {nQ_u} "
            "inequivalent Q before Stage 2 (htransform), Stage 3 (V_Q), and Stage 5 (Davidson)")
    return (Qpath_u, nQ_u, q_star_u, q_star_inv, V_ongrid, kgrid_vq, vq_src,
            tuple(dedup_kgrids))


def _expand_solver_stability(solver, q_star_inv, nQ_u: int, nQ_path: int) -> None:
    """Expand per-unique-Q full-BSE stability records back to the full Q path."""
    if nQ_u < nQ_path and getattr(solver, "stability", None):
        st = list(solver.stability)
        solver.stability[:] = [st[int(q_star_inv[j])] for j in range(nQ_path)] + st[nQ_u:]


def _ongrid_bypass_stacks(
    args, wfn, data, Qpath, x_path, node_idx, node_labels, *,
    mesh_xy, nkx, nky, nkz, n_val, n_cond, nv_pad, nc_pad, n_rmu,
    centroids_path, keep_idx, t_setup0, tick, stage_row, stages, log,
    Qpath_full=None,
):
    """Exact on-grid ``Q+k`` bypass when every ``k + Q mod 1`` lands on
    ``(nkx, nky, nkz)`` within ``1e-8`` fractional units, else ``None``.
    """
    _load_deps()
    need_w_coarse_meta = (
        args.w_coarse_grid is not None
        and tuple(int(x) for x in args.w_coarse_grid.split(",")) != (nkx, nky, nkz)
    )
    if need_w_coarse_meta:
        return None
    torus_idx = _ongrid_q_torus_map(Qpath, nkx, nky, nkz, tol=1e-8)
    if torus_idx is None:
        return None
    q_report = Qpath if Qpath_full is None else Qpath_full
    nQ = int(Qpath.shape[0])
    nQ_report = int(q_report.shape[0])
    nk = int(nkx) * int(nky) * int(nkz)
    tick("htransform_setup", t_setup0)
    stage_row("Q path", "\n".join(
        [f"{nQ_report} points"] + path_node_lines(q_report, node_idx, node_labels)))
    t0 = time.time()
    nelec = int(wfn.nelec)
    stage_row("BSE bands", f"valence {band_range(nelec - n_val, nelec)}, "
                           f"conduction {band_range(nelec, nelec + n_cond)} "
                           f"({float(getattr(wfn, 'num_electrons', nelec)):.5f} "
                           "electrons)")
    stage_row("transitions", f"{int(n_cond * n_val * nk)} per Q "
                             f"({int(nc_pad * nv_pad * nk)} padded)")
    stage_row("centroids", f"{int(n_rmu)} from " + (
        f"the parent htransform sites {os.path.basename(str(centroids_path))} "
        "(the downfold selection is stored in the restart)"
        if keep_idx is not None else os.path.basename(str(centroids_path))))
    stage_row("Q+k conduction",
              f"exact on-grid torus permutation on {nkx} x {nky} x {nkz} "
              "(htransform bypassed)")
    psi_cQ_X, psi_cQ_Y, eps_cQ, partner = _build_ongrid_q_stacks(
        data, torus_idx, mesh_xy, full_bse=getattr(args, "full_bse", False))
    continuum_ry = _continuum_threshold_ry(
        eps_cQ, data["eps_v"], n_val=n_val, n_cond=n_cond)
    tick("htransform_psi_cQ", t0)
    log(f"  [on-grid-bypass] all {nQ} Q on {nkx}x{nky}x{nkz} BSE grid "
        "(<=1e-8 frac tol); permuted resident psi/eps directly "
        "(htransform_setup, htransform_psi_cQ & gamma_gate bypassed)")
    stages.result(f"psi_c(k+Q), eps_c(k+Q) of {n_cond} conduction bands "
                  f"at {nQ} Q x {nk} k (exact on-grid permutation)")
    return psi_cQ_X, psi_cQ_Y, eps_cQ, partner, continuum_ry


def _dedup_path_q_list(Qpath: np.ndarray, k_frac: np.ndarray,
                       *, tol: float = 1e-11):
    """Build ``(Qpath[:, None] + k_frac[None, :]).reshape(-1, 3)`` deduplicated mod Z^3.

    Returns ``(q_uniq, inv_idx)`` where ``inv_idx`` has shape ``(nQ * nk,)``
    int32 such that ``(q_full[i] - q_uniq[inv_idx[i]])`` is integer within ``tol``.
    Preserves first-appearance order deterministically.
    """
    _load_deps()
    q_full = (np.asarray(Qpath, dtype=np.float64)[:, None, :]
              + np.asarray(k_frac, dtype=np.float64)[None, :, :]).reshape(-1, 3)
    if q_full.shape[0] == 0:
        return q_full, np.empty((0,), dtype=np.int32)
    q_mod = np.mod(q_full, 1.0)
    q_mod = np.where(np.abs(q_mod - 1.0) <= tol, 0.0, q_mod)
    q_mod = np.where(np.abs(q_mod) <= tol, 0.0, q_mod)
    keys = np.rint(q_mod / tol).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    rank_of = np.empty_like(order)
    rank_of[order] = np.arange(order.size)
    return q_full[first_idx[order]], rank_of[inv].astype(np.int32)


def _grid_invariant_sym_mats(sym, kgrids=()):
    """Return active reciprocal-space symmetry matrices preserving every grid in ``kgrids``."""
    _load_deps()
    if sym is None:
        return np.eye(3, dtype=np.int64)[None, :, :]
    sym_mats_k = getattr(sym, "sym_mats_k", None)
    active_rows = getattr(sym, "active_symmetry_rows", None)
    if sym_mats_k is None:
        return np.eye(3, dtype=np.int64)[None, :, :]
    mats = np.asarray(sym_mats_k, dtype=np.int64)
    if active_rows is not None:
        mats = mats[np.asarray(active_rows, dtype=np.int64)]
    grids = [np.asarray(g, dtype=np.int64).reshape(3) for g in kgrids if g is not None]
    if not grids:
        return mats
    keep = []
    for S in mats:
        ok = True
        for kg in grids:
            if np.any((kg[:, None] * S) % kg[None, :] != 0):
                ok = False
                break
        if ok:
            keep.append(S)
    if not keep:
        return np.eye(3, dtype=np.int64)[None, :, :]
    return np.stack(keep, axis=0)


def _centroid_closure_allows_stars(sym, centroids_frac, fft_grid=None) -> bool:
    """True when ``centroids_frac`` is orbit-closed under ``sym``'s space group.

    ISDF breaks space-group equivalence across a Q-star whenever the centroid
    set is not closed under the crystal operations (e.g. ``--no-symmetries`` or
    unclosed k-means centroids).  Checking closure via
    :func:`symmetry_maps.verify_centroid_orbit_closure` prevents silently
    aliasing inequivalent Q points.
    """
    if sym is None or centroids_frac is None:
        return True
    sym_matrices = getattr(sym, "sym_matrices", None)
    if sym_matrices is None:
        log.info("  [star-dedup] sym lacks real-space sym_matrices; "
                 "disabling Q-star collapsing (periodic duplicates only)")
        return False
    sym_matrices = np.asarray(sym_matrices)
    n_sym = int(sym_matrices.shape[0])
    if n_sym <= 1:
        return True
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    translations = getattr(sym, "translations", None)
    if translations is not None and np.asarray(translations).shape[0] >= n_sym:
        trans_kw = {"tnp": np.asarray(translations, dtype=np.float64)[:n_sym]}
    else:
        trans_kw = {"tau": np.zeros((n_sym, 3), dtype=np.float64)}
    closure_tol = (min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(fft_grid)))
                   if fft_grid is not None else CLOSURE_TOL_DEFAULT)
    try:
        verdict = verify_centroid_orbit_closure(
            np.asarray(centroids_frac, dtype=np.float64),
            sym_matrices,
            **trans_kw,
            tol=closure_tol,
        )
    except ValueError as exc:
        log.info(f"  [star-dedup] centroid orbit closure check failed ({exc}); "
                 "disabling Q-star collapsing (periodic duplicates only)")
        return False
    if not verdict.closed:
        log.info(f"  [star-dedup] ISDF centroids are not orbit-closed "
                 f"(worst_residual={verdict.worst_residual:.3e} > tol={closure_tol:.3e}); "
                 "disabling Q-star collapsing (periodic duplicates only)")
        return False
    return True


def dedup_star_qpath(Qpath, *, sym=None, kgrids=(), keep_indices=(),
                     centroids_frac=None, fft_grid=None,
                     tol: float = 1e-9):
    """Deduplicate periodic-identical and star-equivalent Q rows along ``Qpath``.

    Two path rows ``Q_a, Q_b`` are equivalent when ``S @ Q_a == Q_b (mod 1)``
    for an active symmetry ``S`` of ``sym`` that preserves every grid in
    ``kgrids`` (when ``sym is None``, only exact periodic duplicates
    ``Q_a == Q_b (mod 1)`` are collapsed).  When ``centroids_frac`` is
    supplied, ISDF centroid orbit closure is verified via
    :func:`symmetry_maps.verify_centroid_orbit_closure`; symmetry-broken
    centroid sets fall back to periodic-duplicate-only deduplication so
    inequivalent Q points are never silently aliased.  Rows in ``keep_indices``
    are always retained as distinct representatives if needed.

    Returns ``(unique_idx, inv_idx)`` as int32 1-D arrays with
    ``len(inv_idx) == len(Qpath)`` and ``unique_idx[inv_idx[i]]`` naming the
    solved representative of path row ``i``.
    """
    _load_deps()
    q_arr = np.asarray(Qpath, dtype=np.float64).reshape(-1, 3)
    nQ = int(q_arr.shape[0])
    if nQ == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    sym_eff = (sym if _centroid_closure_allows_stars(sym, centroids_frac, fft_grid)
               else None)
    mats = _grid_invariant_sym_mats(sym_eff, kgrids)
    keep_set = {int(i) for i in keep_indices}
    unique_idx: list[int] = []
    unique_stars: list[np.ndarray] = []
    inv_idx = np.empty(nQ, dtype=np.int32)
    for i in range(nQ):
        qi = q_arr[i]
        matched = -1
        if i not in keep_set:
            for u_pos, star in enumerate(unique_stars):
                diff = star - qi[None, :]
                diff = diff - np.rint(diff)
                if float(np.min(np.max(np.abs(diff), axis=1))) <= tol:
                    matched = u_pos
                    break
        if matched >= 0:
            inv_idx[i] = matched
        else:
            u_pos = len(unique_idx)
            unique_idx.append(i)
            star_i = np.einsum("sab,b->sa", mats.astype(np.float64), qi)
            unique_stars.append(star_i)
            inv_idx[i] = u_pos
    return np.asarray(unique_idx, dtype=np.int32), inv_idx


def _polar_unitary_and_mean_sv(s_mat):
    """Batched polar factor ``U = W V^H`` and ``mean(sv) = mean(Re Tr(U^H S))``.

    Uses monotone 3rd-order Newton-Schulz (pure batched GEMMs, avoiding ~10k
    tiny cuSOLVER SVD launches) with exact ``lax.cond`` SVD fallback whenever
    unitarity residual exceeds ``1e-12`` (ill-conditioned or singular blocks).
    """
    _load_deps()
    nb = int(s_mat.shape[-1])
    idx = jnp.arange(nb)
    abs_s = jnp.abs(s_mat)
    alpha = jnp.minimum(
        jnp.linalg.norm(s_mat, axis=(-2, -1)),
        jnp.sqrt(jnp.max(jnp.sum(abs_s, axis=-2), axis=-1)
                 * jnp.max(jnp.sum(abs_s, axis=-1), axis=-1)),
    )
    ok_scale = alpha > 1e-30
    X0 = s_mat / jnp.where(ok_scale, alpha, 1.0)[:, None, None]

    def _cond(st):
        _, err, it = st
        return (err > 1e-13) & (it < 12)

    def _body(st):
        X, _, it = st
        Y = jnp.matmul(jnp.conj(jnp.swapaxes(X, -2, -1)), X)
        err = jnp.max(jnp.abs(Y.at[:, idx, idx].add(-1.0)))
        poly = (-(10.0 / 8.0) * Y + (3.0 / 8.0) * jnp.matmul(Y, Y)).at[:, idx, idx].add(15.0 / 8.0)
        return jnp.matmul(X, poly), err, it + 1

    X_ns, _, _ = lax.while_loop(
        _cond, _body,
        (X0, jnp.asarray(1.0, dtype=s_mat.real.dtype), jnp.asarray(0, jnp.int32)))
    final_y = jnp.matmul(jnp.conj(jnp.swapaxes(X_ns, -2, -1)), X_ns)
    final_err = jnp.max(jnp.abs(final_y.at[:, idx, idx].add(-1.0)))
    use_ns = jnp.all(ok_scale) & jnp.isfinite(final_err) & (final_err <= 1e-12)

    def _from_ns(_):
        return X_ns, jnp.mean(jnp.real(jnp.sum(jnp.conj(X_ns) * s_mat, axis=-1)))

    def _from_svd(_):
        W, sv, Vh = svd_local(s_mat, full_matrices=False)
        return jnp.matmul(W, Vh), jnp.mean(sv)

    return lax.cond(use_ns, _from_ns, _from_svd, operand=None)


def _transport_warm_subspace_kernel(mesh_xy: Mesh, n_cond: int, nc_pad: int,
                                    *, n_eig: int = 1, n_solve: int | None = None,
                                    n_random: int = 5, out_sharding=None):
    """Cached JIT: gauge-covariant Bloch overlap transport producing a full-rank
    orthonormal HYBRID Davidson seed ``[W_warm[:n_warm], orth(X0_cold)]``.

    Keeps the top ``n_warm = min(n_eig + 2, n_solve - n_fresh)`` polar-transported
    eigenvectors from ``Q_{prev}`` (where ``n_fresh = max(4, n_solve // 2)``) and
    fills the remaining ``n_fresh`` slots by 2-pass CGS + Gram-whitened extraction
    from ALL ``n_solve`` columns of ``X0_cold`` (preferring fresh lowest-energy
    and random vectors, with backup columns filling any overlap).  This guarantees
    full rank and machine-precision orthonormality (zero ``BAD_INITIAL``) while
    mathematically preventing symmetry-sector trapping.  Falls back cleanly to
    ``X0_cold`` if ``overlap_quality < WARM_START_MIN_OVERLAP`` (0.85) or if the
    transported/projected block is ill-conditioned.
    """
    _load_deps()
    bse_sh = (out_sharding if isinstance(out_sharding, NamedSharding)
              else NamedSharding(mesh_xy, P(None, "x", "y", None)))
    key = ("warm_transport_hybrid", _mesh_key(mesh_xy), int(n_cond), int(nc_pad),
           int(n_eig), None if n_solve is None else int(n_solve),
           int(n_random), tuple(bse_sh.spec))
    fn = _EXB_KERNELS.get(key)
    if fn is not None:
        return fn

    @partial(jax.jit, out_shardings=bse_sh)
    def _transport(A_prev, c_curr, c_prev, X0_cold):
        from lxkit import ordered_psum

        ns = int(X0_cold.shape[0]) if n_solve is None else int(n_solve)
        n_fresh_min = min(ns, max(4, ns // 2))
        n_warm = max(0, min(int(n_eig) + 2, ns - n_fresh_min))
        n_fresh = ns - n_warm
        if n_warm <= 0:
            return jax.lax.with_sharding_constraint(X0_cold, bse_sh)

        bse_spec = bse_sh.spec
        sharded_axes = tuple(
            a
            for spec_el in bse_spec
            for a in (spec_el if isinstance(spec_el, tuple) else (spec_el,))
            if a is not None
        )
        mesh_axes = tuple(mesh_xy.axis_names)

        if sharded_axes:
            _gram_reduce = jax.shard_map(
                lambda a, b: ordered_psum(
                    jnp.einsum("acvk,bcvk->ab", jnp.conj(a), b, optimize=True),
                    sharded_axes,
                ),
                mesh=mesh_xy,
                in_specs=(bse_spec, bse_spec),
                out_specs=P(),
                check_vma=False,
            )
        else:
            def _gram_reduce(a, b):
                return jnp.einsum("acvk,bcvk->ab", jnp.conj(a), b, optimize=True)

        def _broadcast_r0_eigh(G):
            G_h = 0.5 * (G + jnp.conj(G.T))
            if int(mesh_xy.size) <= 1:
                return eigh_local(G_h)

            def _body(g_l):
                ev_l, U_l = eigh_local(g_l)
                is_r0 = jnp.bool_(True)
                for ax in mesh_axes:
                    is_r0 = is_r0 & (lax.axis_index(ax) == 0)
                ev_b = ordered_psum(
                    jnp.where(is_r0, ev_l, jnp.zeros_like(ev_l)), mesh_axes
                )
                U_b = ordered_psum(
                    jnp.where(is_r0, U_l, jnp.zeros_like(U_l)), mesh_axes
                )
                return ev_b, U_b

            return jax.shard_map(
                _body, mesh=mesh_xy, in_specs=P(), out_specs=(P(), P()),
                check_vma=False,
            )(G_h)

        s_mat = jnp.einsum(
            "kasx,kbsx->kab",
            jnp.conj(c_curr[:, :n_cond]),
            c_prev[:, :n_cond],
            optimize=True,
        )
        # Batched monotone 3rd-order Newton-Schulz polar projection (+ SVD fallback).
        U, mean_sv = _polar_unitary_and_mean_sv(s_mat)
        n_cur = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(c_curr[:, :n_cond]) ** 2, axis=(2, 3)), 1e-30))
        n_prv = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(c_prev[:, :n_cond]) ** 2, axis=(2, 3)), 1e-30))
        scale = jnp.mean(n_cur * n_prv)
        overlap_quality = mean_sv / jnp.maximum(scale, 1e-30)
        if int(mesh_xy.size) > 1:
            def _bcast_polar(u_l, oq_l):
                is_r0 = jnp.bool_(True)
                for ax in mesh_axes:
                    is_r0 = is_r0 & (lax.axis_index(ax) == 0)
                return (
                    ordered_psum(jnp.where(is_r0, u_l, jnp.zeros_like(u_l)), mesh_axes),
                    ordered_psum(jnp.where(is_r0, oq_l, jnp.zeros_like(oq_l)), mesh_axes),
                )

            U, overlap_quality = jax.shard_map(
                _bcast_polar, mesh=mesh_xy, in_specs=(P(), P()), out_specs=(P(), P()),
                check_vma=False,
            )(U, overlap_quality)
        if nc_pad > n_cond:
            pad_c = nc_pad - n_cond
            U_pad = jnp.pad(U, ((0, 0), (0, pad_c), (0, pad_c)))
        else:
            U_pad = U

        # Transport top n_warm converged columns and symmetrically re-orthonormalize.
        W_raw = jax.lax.with_sharding_constraint(
            jnp.einsum("kac,mcvk->mavk", U_pad, A_prev[:n_warm], optimize=True),
            bse_sh,
        )
        G_w = _gram_reduce(W_raw, W_raw)
        ev_w, U_w = _broadcast_r0_eigh(G_w)
        warm_ok = jnp.all(ev_w > 0.25)
        inv_sqrt_w = jnp.where(ev_w > 1e-12, lax.rsqrt(jnp.maximum(ev_w, 1e-12)), 0.0)
        T_w = (U_w * inv_sqrt_w[None, :]) @ jnp.conj(U_w.T)
        W_blk = jax.lax.with_sharding_constraint(
            jnp.einsum("pi,pcvk->icvk", T_w, W_raw, optimize=True),
            bse_sh,
        )

        # 2-pass CGS of ALL ns columns of X0_cold against W_blk (Grassmann's
        # theorem guarantees rank(X_p) >= ns - n_warm == n_fresh).
        X0_s = jax.lax.with_sharding_constraint(X0_cold, bse_sh)
        C1 = _gram_reduce(W_blk, X0_s)
        X_p = jax.lax.with_sharding_constraint(
            X0_s - jnp.einsum("ab,acvk->bcvk", C1, W_blk, optimize=True),
            bse_sh,
        )
        C2 = _gram_reduce(W_blk, X_p)
        X_p = jax.lax.with_sharding_constraint(
            X_p - jnp.einsum("ab,acvk->bcvk", C2, W_blk, optimize=True),
            bse_sh,
        )

        # Prefer fresh lowest-energy unit transitions + fresh random vectors,
        # while retaining backup columns (weight 0.25) to preserve full rank if
        # any preferred vector lies inside span(W_blk).
        n_rand_eff = min(max(0, int(n_random)), ns)
        n_unit_avail = ns - n_rand_eff
        n_rand_keep = min(n_rand_eff, max(2, n_fresh // 2))
        n_unit_keep = min(n_unit_avail, n_fresh - n_rand_keep)
        n_rand_keep = min(n_rand_eff, n_fresh - n_unit_keep)
        pref_np = np.full((ns,), 0.25, dtype=np.float64)
        if n_unit_keep > 0:
            pref_np[:n_unit_keep] = 1.0
        if n_rand_keep > 0:
            pref_np[ns - n_rand_keep:] = 1.0
        w_pref = jnp.asarray(pref_np, dtype=X0_cold.real.dtype)
        X_pw = jax.lax.with_sharding_constraint(
            X_p * w_pref[:, None, None, None], bse_sh
        )

        G_f = _gram_reduce(X_pw, X_pw)
        ev_f, U_f = _broadcast_r0_eigh(G_f)
        ev_top = ev_f[ns - n_fresh:]
        U_top = U_f[:, ns - n_fresh:]
        fresh_ok = ev_top[0] > 1e-10
        inv_sqrt_f = jnp.where(
            ev_top > 1e-12, lax.rsqrt(jnp.maximum(ev_top, 1e-12)), 0.0)
        T_f = U_top * inv_sqrt_f[None, :]
        X_fresh = jnp.einsum("pj,pcvk->jcvk", T_f, X_pw, optimize=True)

        X_hybrid = jnp.concatenate((W_blk, X_fresh), axis=0)
        X_hybrid = jax.lax.with_sharding_constraint(X_hybrid, bse_sh)
        use_warm = (overlap_quality >= WARM_START_MIN_OVERLAP) & warm_ok & fresh_ok
        return jax.lax.with_sharding_constraint(
            jnp.where(use_warm, X_hybrid, X0_s), bse_sh)

    _EXB_KERNELS[key] = _transport
    return _transport


def _build_exchange_tiles(Qpath, *, route, mesh_xy, V_q0, V_ongrid, kgrid_vq,
                          n_rmu, n_rmu_pad, refit=None, interp=None,
                          head_mbz=False, alpha=None, cert_idx=(),
                          log_fn=log.info):
    """Build exchange tiles along ``Qpath`` using loop-inverted ``refit_vq_batch`` on ``refit``."""
    _load_deps()
    if route != "refit":
        return exchange_tiles(
            Qpath, route=route, mesh_xy=mesh_xy, V_q0=V_q0, V_ongrid=V_ongrid,
            kgrid_vq=kgrid_vq, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
            refit=refit, interp=interp, head_mbz=head_mbz, alpha=alpha,
            cert_idx=cert_idx, log_fn=log_fn)
    from .exchange_path import _hermitize, _place_xy, _slice_ongrid_herm, _stack_xy_fn, _tile_index
    nQ = int(np.shape(Qpath)[0])
    from .exchange_path import is_gamma_q
    kgrid_vq = np.asarray(kgrid_vq, dtype=np.int64)
    v_gamma = jnp.asarray(V_q0) if mesh_xy is None else _place_xy(V_q0, mesh_xy)
    v_gamma_h = _hermitize(v_gamma, mesh_xy)
    finite_pos = []
    finite_q_tiles = []
    for iQ in range(nQ):
        if not is_gamma_q(Qpath[iQ]):
            finite_pos.append(iQ)
            finite_q_tiles.append(exchange_tile_momentum(Qpath[iQ]))
    zx_fit, rst = refit
    refit_list = (vq_interp.refit_vq_batch(
        zx_fit, rst, finite_q_tiles, mesh_xy,
        log_fn=log_fn, n_mu_out=n_rmu_pad) if finite_q_tiles else [])
    V_rows = [None] * nQ
    for iQ in range(nQ):
        if is_gamma_q(Qpath[iQ]):
            V_rows[iQ] = v_gamma_h
    for iQ, V_refit in zip(finite_pos, refit_list):
        V_rows[iQ] = _hermitize(V_refit, mesh_xy)
    for iQ in cert_idx:
        ix, iy, iz = _tile_index(exchange_tile_momentum(Qpath[iQ]), kgrid_vq)
        V_rows.append(_slice_ongrid_herm(
            V_ongrid, ix, iy, iz, mesh_xy, kgrid_vq=kgrid_vq))
    if mesh_xy is None:
        V_stack = jnp.stack(V_rows, axis=0)
    else:
        V_stack = _stack_xy_fn(mesh_xy)(tuple(V_rows))
    return V_stack, None, [], len(finite_pos)


def _release_dead_exchange_arrays(data: dict, V_ongrid, *, keep=()) -> int:
    """Pop and delete dead full/wedge exchange arrays after Stage 3 builds ``V_stack``.

    Guards against Python object aliasing against ``keep`` and all remaining entries
    in ``data`` (Rule #12.5) so no live operand (such as ``V_q0``, ``W_q``, or
    ``V_stack``) is ever deleted.
    """
    import jax as _jax

    dead_raw = [V_ongrid]
    for key in ("V_q_full", "V_q_irr", "V_q_coarse"):
        if key in data:
            dead_raw.append(data.pop(key))
    keep_objs: list[object] = list(keep)
    for val in data.values():
        keep_objs.append(val)
        inner = getattr(val, "values", None)
        if inner is not None:
            keep_objs.append(inner)
    to_delete: list = []
    for obj in dead_raw:
        if obj is None:
            continue
        arr = obj if isinstance(obj, _jax.Array) else getattr(obj, "values", None)
        if not isinstance(arr, _jax.Array):
            continue
        if any(arr is k for k in keep_objs) or any(arr is prev for prev in to_delete):
            continue
        to_delete.append(arr)
    deleted = 0
    for arr in to_delete:
        try:
            if not arr.is_deleted():
                arr.delete()
                deleted += 1
        except (RuntimeError, ValueError) as exc:
            _LOGGER.debug("ignoring failed dead-exchange buffer delete: %s", exc)
    return deleted


def build_path_solver_davidson(mesh_xy: Mesh, nkx: int, nky: int, nkz: int,
                               nc_pad: int, nv_pad: int, n_cond: int, n_val: int,
                               *, n_eig: int, max_iter: int, tol_mev: float, W_q0,
                               cert_rows=(), cert_tol_mev=None, exchange_channel="singlet",
                               full=None, davidson=None, warm_start: bool = True,
                               q_star_map=None, Qpath=None):
    """The per-Q solver of the band scan, ``solve_path(psi_cQ_X, psi_cQ_Y, eps_cQ, V_Q,
    psi_v_X, psi_v_Y, eps_v, W_R[, D_head, M_Q])`` -> ``(evs (nQ, n_eig), ())``: the
    per-Q lowest ``n_eig`` from
    ``bse_solve.solve_bse_sharded``'s Davidson (exact diagonal
    E_c(k+Q) - E_v(k) + (V_x(Q) - W_d)/nk, soft locking, margin roots, the
    ``tol_mev`` residual stop).  One planned solver serves every Q
    (``davidson_plan_key``); each Q's operands are arguments.  A Q that does not
    converge refuses (``GATE davidson_converged``) before the driver writes.
    ``W_q0`` is the q = 0 slice of W_q, taken before W_q was donated.
    Certification rows use the tighter ``cert_tol_mev`` residual, so a loose
    plotting tolerance cannot dominate the exchange comparison. Both members
    of each comparison must be included in ``cert_rows``.

    When ``warm_start=True`` (default) on the TDA Davidson path, converged
    eigenvectors from ``Q_{i-1}`` are transported onto ``Q_i`` via the unitary
    polar projection of the conduction Bloch overlap ``<psi_{c',k+Q_i}|psi_{c,k+Q_{i-1}}>``,
    cutting Davidson iterations along smooth Q-segments while converging to the
    exact same tolerance.  When ``q_star_map=(unique_idx, inv_idx)`` is given,
    star-equivalent path rows reuse their solved representative's eigenvalues.
    """
    _load_deps()
    from common.collectives import replicate_to_mesh
    from .bse_solve import RY_TO_MEV, davidson_stop_line, solve_bse_sharded
    from solvers.davidson import LAST_RUN
    stability = []
    iterations = []
    tuning = {"davidson_precond": "exact", **(davidson or {})}
    static = dict(nkx=nkx, nky=nky, nkz=nkz, n_cond=n_cond, n_val=n_val,
                  n_cond_pad=nc_pad, n_val_pad=nv_pad, exchange_channel=exchange_channel)
    rep = NamedSharding(mesh_xy, P())

    def _solve_full(payload, row_tol, iQ, *, x0_transform=None, keep_raw_x: bool = False):
        """One Q of the full BSE; returns ``(roots, residuals_mev, raw_X_or_None)``
        (residuals are None on the dense route, which has no iteration)."""
        from . import bse_nontda
        if full["solver"] == "dense":
            ev, _, _ = solve_bse_sharded(payload, mesh_xy, n_eig=n_eig, tda=False,
                                         full_solver="dense")
            stability.append((float("nan"), 0))
            return ev, None, None
        from ffi.fft import wait_prewarm_ready
        wait_prewarm_ready()
        full_opts = dict(tuning)
        if "davidson_margin_tol_Ry" in full_opts:
            m_tol_ry = full_opts.pop("davidson_margin_tol_Ry")
            full_opts["davidson_margin_tol_mev"] = (
                None if m_tol_ry is None else float(m_tol_ry) * RY_TO_MEV
            )
        try:
            ev, _, _ = bse_nontda.solve_bse_nontda_sharded(
                payload, mesh_xy, n_eig=n_eig,
                include_W=payload.get("W_R") is not None,
                solver="davidson",
                davidson_tol_mev=float(row_tol),
                davidson_max_iter=int(max_iter),
                on_indefinite=full["on_indefinite"],
                davidson_plan_key="exciton_bands_full",
                X0_transform=x0_transform,
                davidson_margin_lock_default=10.0,
                return_raw_eigenvectors=bool(keep_raw_x),
                **full_opts,
            )
        except (RuntimeError, ValueError) as exc:
            raise type(exc)(f"{exc}  (exciton_bands: full BSE at Q row {iQ}; no exciton band "
                            "file was written.)") from exc
        last = bse_nontda.LAST_DAVIDSON
        n_sp = int(last["n_special"])
        stability.append((float(last["lam_min_ry"]), n_sp))
        info = last["info"]
        raw_x = last.get("raw_X") if (keep_raw_x and n_sp == 0) else None
        bse_nontda.release_last_davidson_vectors()
        return ev, np.asarray(info["residuals"])[n_sp:n_sp + n_eig] * RY_TO_MEV, raw_x

    def solve_path(psi_cQ_X, psi_cQ_Y, eps_cQ, V_Q,
                   psi_v_X, psi_v_Y, eps_v, W_R, D_head=None, M_Q=None, partner=None):
        del stability[:], iterations[:]
        if (full is None) != (partner is None):
            raise ValueError("build_path_solver_davidson: the antiresonant operands "
                             "(partner) go with full = dict(...), and only with it")
        has_head = D_head is not None
        has_partner = partner is not None
        row_kernel = _q_row_payload_kernel(mesh_xy, has_head, has_partner)
        sh_v_xy = NamedSharding(mesh_xy, P(None, "y", None, "x"))
        v_slice_key = ("v_x_vy_slice", _mesh_key(mesh_xy))
        if v_slice_key not in _EXB_KERNELS:
            def _reshard_v_xy(pv):
                return lax.with_sharding_constraint(pv, sh_v_xy)

            _EXB_KERNELS[v_slice_key] = jax.jit(_reshard_v_xy, out_shardings=sh_v_xy)
        psi_v_X_vY = None if has_partner else _EXB_KERNELS[v_slice_key](psi_v_X)
        extra_args = ((M_Q,) if has_head else ()) + (
            (partner["psi_vQ_X"], partner["psi_vQ_Y"], partner["eps_vQ"])
            if has_partner else ())
        n_total = int(psi_cQ_X.shape[0])
        if q_star_map is not None:
            uniq_path, inv_path = q_star_map
            n_path = int(len(inv_path))
            solve_indices = list(int(u) for u in uniq_path) + list(range(n_path, n_total))
        else:
            n_path = n_total
            uniq_path, inv_path = None, None
            solve_indices = list(range(n_total))

        solved_rows: dict[int, np.ndarray] = {}
        solved_stab: dict[int, tuple] = {}
        q_coords = (None if Qpath is None
                    else np.asarray(Qpath, dtype=np.float64).reshape(-1, 3))
        warm_prev = None
        q_prev = None
        from common.progress import LoopProgress
        from lxkit import memory as _exb_mem
        _exb_run = _exb_mem.run() if hasattr(_exb_mem, "run") else None
        _exb_room_bytes = (
            int(_exb_mem.room(bucketed=False))
            if (hasattr(_exb_mem, "room") and (_exb_run is None or "budget" in _exb_run))
            else None
        )
        with LoopProgress(len(solve_indices), title="Q-path BSE eigensolve",
                          item_name="Q-point", quiet_single=True) as q_prog:
            for iQ in solve_indices:
                row_tol = (min(tol_mev, cert_tol_mev)
                           if cert_tol_mev is not None and iQ in cert_rows else tol_mev)
                if iQ >= n_path:
                    # Certification twin rows always cold-start cleanly.
                    warm_prev = None
                    q_prev = None
                    row_warm = None
                elif warm_start and warm_prev is not None:
                    if q_coords is not None and iQ < len(q_coords) and q_prev is not None:
                        row_warm = (
                            warm_prev
                            if _periodic_dq_norm(q_coords[iQ], q_prev) <= WARM_START_MAX_DQ
                            else None)
                    else:
                        row_warm = warm_prev
                else:
                    row_warm = None
                i = device_put_process_local(np.int32(iQ), rep)
                sliced = row_kernel(psi_cQ_X, psi_cQ_Y, eps_cQ, V_Q, i, *extra_args)
                c_X, c_Y, c_Y_cX, eps_c, v_q = sliced[:5]
                payload = dict(static, psi_c_X=c_X, psi_c_Y=c_Y,
                               psi_c_Y_cX=c_Y_cX, psi_v_X_vY=psi_v_X_vY,
                               eps_c=eps_c, V_q0=v_q,
                               psi_v_X=psi_v_X, psi_v_Y=psi_v_Y, eps_v=eps_v, W_R=W_R,
                               W_q=None, _W_q0_for_precond=W_q0)
                pos = 5
                if has_head:
                    payload["head_tensor"] = (D_head, sliced[pos])
                    pos += 1
                if has_partner:
                    # The antiresonant pair (v at k+Q, c at k), bse_nontda.operand_sets.
                    payload["partner"] = dict(
                        psi_c_X=partner["psi_c_X"], psi_c_Y=partner["psi_c_Y"],
                        eps_c=partner["eps_c"],
                        psi_v_X=sliced[pos], psi_v_Y=sliced[pos + 1],
                        eps_v=sliced[pos + 2])
                for attempt in range(2):
                    if row_warm is not None and attempt == 0:
                        _a_prev, _c_prev = row_warm
                        _n_rand = int(tuning.get("davidson_n_random_init", 5))

                        def x0_transform(x0_cold, n_solve_eff, _ap=_a_prev, _cp=_c_prev, _nr=_n_rand):
                            if tuple(_ap.shape) != tuple(x0_cold.shape):
                                return x0_cold
                            return _transport_warm_subspace_kernel(
                                mesh_xy, int(payload["n_cond"]), int(payload["n_cond_pad"]),
                                n_eig=n_eig, n_solve=n_solve_eff,
                                n_random=_nr, out_sharding=x0_cold.sharding,
                            )(_ap, c_X, _cp, x0_cold)
                    else:
                        x0_transform = None
                    if full is not None:
                        ev, residual, raw_x = _solve_full(
                            payload, row_tol, iQ,
                            x0_transform=x0_transform,
                            keep_raw_x=bool(warm_start and iQ < n_path),
                        )
                        if warm_start and iQ < n_path:
                            if raw_x is not None:
                                warm_prev = (raw_x, c_X)
                                q_prev = (q_coords[iQ]
                                          if (q_coords is not None and iQ < len(q_coords))
                                          else None)
                            else:
                                warm_prev = None
                                q_prev = None
                        if cert_tol_mev is None or iQ not in cert_rows or residual is None:
                            break
                        if np.all(np.isfinite(residual)) and np.max(residual) <= cert_tol_mev:
                            break
                        scale = max(1.0, float(np.max(np.abs(_gather_host(ev)))))
                        row_tol = min(row_tol, cert_tol_mev / (2 * scale))
                        del stability[-1]
                        continue

                    ev, evecs, n_it = solve_bse_sharded(
                        payload, mesh_xy, n_eig=n_eig, max_iter=max_iter,
                        include_W=payload.get("W_R") is not None,
                        davidson_tol_Ry=row_tol / RY_TO_MEV,
                        davidson_plan_key="exciton_bands",
                        X0_transform=x0_transform,
                        return_raw_eigenvectors=True,
                        davidson_margin_lock_default=10.0,
                        davidson_m_max_use_n_solve=True,
                        room_bytes=_exb_room_bytes,
                        **tuning)
                    davidson_stop_line(n_eig=n_eig, tol_mev=row_tol, budget=max_iter,
                                       cap="the cap is solver_max_iter", where=f" at Q row {iQ}",
                                       refused="No exciton band file was written.",
                                       fix="raise solver_max_iter, or loosen davidson_tol_mev")
                    if warm_start and iQ < n_path:
                        warm_prev = (evecs, c_X)
                        q_prev = (q_coords[iQ]
                                  if (q_coords is not None and iQ < len(q_coords))
                                  else None)
                    if cert_tol_mev is None or iQ not in cert_rows:
                        iterations.append(int(n_it))
                        break
                    residual = np.asarray(LAST_RUN["res"][0])[:n_eig] * RY_TO_MEV
                    if np.all(np.isfinite(residual)) and np.max(residual) <= cert_tol_mev:
                        iterations.append(int(n_it))
                        break
                    # The shared solver stops relative to max(1, |E_Ry|). Core
                    # excitations can therefore need a stricter scalar tolerance
                    # to meet this comparison's absolute meV error budget.
                    scale = max(1.0, float(np.max(np.abs(_gather_host(ev)))))
                    row_tol = min(row_tol, cert_tol_mev / (2 * scale))
                else:
                    raise RuntimeError(
                        f"GATE refit_cert_solver_accuracy: Q row {iQ} has absolute "
                        f"residual {np.max(residual):g} meV; want <= {cert_tol_mev:g} "
                        "meV before comparing exchange eigenvalues.")
                solved_rows[iQ] = np.asarray(_gather_host(ev)).real
                if full is not None and stability:
                    solved_stab[iQ] = stability[-1]
                q_prog.step()

        if uniq_path is not None:
            rows = [solved_rows[int(uniq_path[int(inv_path[j])])] for j in range(n_path)]
            rows.extend(solved_rows[j] for j in range(n_path, n_total))
            if full is not None and solved_stab:
                full_stab = [solved_stab[int(uniq_path[int(inv_path[j])])] for j in range(n_path)]
                full_stab.extend(solved_stab[j] for j in range(n_path, n_total))
                stability[:] = full_stab
        else:
            rows = [solved_rows[j] for j in range(n_total)]
        return replicate_to_mesh(np.stack(rows), mesh_xy), ()

    solve_path.stability = stability
    solve_path.iterations = iterations
    return solve_path


def check_solver_flags(ap, args) -> None:
    """A Davidson tuning key the dense full-BSE solve does not read refuses."""
    if getattr(args, "full_bse", False) and args.full_solver == "dense":
        named = [key for key in ("davidson_precond", "davidson_olsen", "davidson_eps_shift",
                                 "davidson_margin", "davidson_margin_tol_mev", "davidson_m_max")
                 if getattr(args, key) != ap.get_default(key)]
        if named:
            ap.error(f"{', '.join(named)} {'is' if len(named) == 1 else 'are'} not read by the "
                     "dense full-BSE solve; set full_bse_solver = davidson or drop "
                     f"{'it' if len(named) == 1 else 'them'}")


def _precond_w_q0(args, data, log=None):
    """The q = 0 slice of W_q for the Davidson exact diagonal, taken before W_q is donated.

    Under ``full_bse`` it first measures W's q <-> -q reciprocity, here because
    W_q is about to be donated and the per-Q payloads carry only W_R:
    ``K = [[A, B], [B^H, A']]`` is Hermitian only for ``W(q) = conj(W(-q))``
    (``bse_nontda.check_restart_reciprocity``, which refuses a stale restart).

    On a ``kgrid_fine``-densified bundle ``W_q`` has already been replaced by
    ``W_R`` and ``_W_q0_for_precond`` carries the fine q=0 slice directly."""
    if getattr(args, "full_bse", False) and data.get("W_q") is not None:
        from .bse_nontda import check_restart_reciprocity
        check_restart_reciprocity(data["W_q"], log=log, input_file=args.input)
    if data.get("_W_q0_for_precond") is not None:
        return data["_W_q0_for_precond"]
    if data.get("W_q") is None:
        return None
    return data["W_q"][:, :, 0, 0, 0]


def _htransform_window(args, nval_in, n_val, b_min, b_max):
    """The band window the path htransform returns: the BSE conduction bands
    ``[b_min, b_max)``, or under ``full_bse`` the joint window ``[nval_in -
    n_val, b_max)``, the BSE valence bands followed by the conduction bands.
    The antiresonant pair (v at k+Q, c at k) needs the valence states at k + Q,
    and one htransform returns both."""
    if not getattr(args, "full_bse", False):
        return b_min, b_max
    if nval_in < n_val:
        raise ValueError(
            f"GATE exb_full_bse_valence_window: the htransform fits {nval_in} valence "
            f"band(s) and the full BSE needs the {n_val} BSE valence bands at k + Q "
            f"(got: nval = {nval_in} < number_val_bands_fine = {n_val}; want: nval >= "
            f"{n_val}).  Why: the antiresonant pair's hole state is interpolated like "
            f"the conduction states.  Fix: raise nval in {args.input}.")
    return nval_in - n_val, b_max


def _path_stacks(args, bundle, data, nQ, nk, n_rmu, mesh_xy, *, q_inv=None):
    """``(psi_cQ_X, psi_cQ_Y, eps_cQ, partner)`` from the path htransform's
    bundle.  ``partner`` is None for the Tamm-Dancoff scan; under ``full_bse``
    it is the antiresonant pair's operands for ``build_path_solver_davidson``:
    the valence stacks at k + Q (:func:`build_pair_stacks`) and the grid's
    conduction states with the head-shifted diagonal.  When ``q_inv`` is given
    from :func:`_dedup_path_q_list`, expands deduplicated ``(Q+k) mod 1`` rows
    back onto ``(nQ * nk)`` preserving sharding."""
    _load_deps()
    from types import SimpleNamespace
    if q_inv is not None and int(bundle.enk_full.shape[0]) != int(nQ) * int(nk):
        inv_np = np.asarray(q_inv, dtype=np.int32)
        bundle = SimpleNamespace(
            psi_rmu_Y=_take_axis0_sharded(bundle.psi_rmu_Y, inv_np),
            psi_rmuT_X=(None if getattr(bundle, "psi_rmuT_X", None) is None
                        else _take_axis0_sharded(bundle.psi_rmuT_X, inv_np)),
            enk_full=_take_axis0_sharded(bundle.enk_full, inv_np),
            n_mu_logical=bundle.n_mu_logical,
        )
    n_val, n_cond = int(data["n_val"]), int(data["n_cond"])
    nv_pad, nc_pad, n_rmu_pad = (int(data[k]) for k in ("n_val_pad", "n_cond_pad", "n_rmu_pad"))
    if not getattr(args, "full_bse", False):
        return build_conduction_stacks(bundle, nQ, nk, n_cond, nc_pad, n_rmu, n_rmu_pad,
                                       mesh_xy) + (None,)
    cX, cY, ec, vX, vY, ev = build_pair_stacks(
        bundle, nQ, nk, n_val, n_cond, nv_pad, nc_pad, n_rmu, n_rmu_pad, mesh_xy)
    return cX, cY, ec, dict(psi_vQ_X=vX, psi_vQ_Y=vY, eps_vQ=ev,
                            psi_c_X=data["psi_c_X"], psi_c_Y=data["psi_c_Y"],
                            eps_c=head_shifted_eps_c(data["eps_c"], data))


def _take_axis0_sharded(arr, rows_np: np.ndarray):
    """Gather axis-0 rows preserving ``arr``'s NamedSharding (zero all-gather)."""
    _load_deps()
    sh = getattr(arr, "sharding", None)
    if not isinstance(sh, NamedSharding):
        return jnp.take(arr, jnp.asarray(rows_np, dtype=jnp.int32), axis=0)
    key = ("take_axis0", _mesh_key(sh.mesh), tuple(sh.spec))
    fn = _EXB_KERNELS.get(key)
    if fn is None:
        @partial(jax.jit, out_shardings=sh)
        def _take(x, sel):
            return jnp.take(x, sel, axis=0)

        fn = _EXB_KERNELS[key] = _take
    sel = device_put_process_local(rows_np, NamedSharding(sh.mesh, P()))
    return fn(arr, sel)


def _take_rows(rows, psi_cQ_X, psi_cQ_Y, eps_cQ, partner):
    """The scan's rows ``rows`` of the conduction stacks (certification twins
    and refit rows reuse their Q's caches), and of the partner's valence
    stacks in place."""
    _load_deps()
    rows_np = np.asarray(rows, dtype=np.int32)
    if partner is not None:
        partner.update({key: _take_axis0_sharded(partner[key], rows_np)
                        for key in ("psi_vQ_X", "psi_vQ_Y", "eps_vQ")})
    return (_take_axis0_sharded(psi_cQ_X, rows_np),
            _take_axis0_sharded(psi_cQ_Y, rows_np),
            _take_axis0_sharded(eps_cQ, rows_np))


def _stability_summary(solver, nQ):
    """``(iq, lam_min_mev, n_unstable)`` for full-BSE Davidson, or ``None``."""
    _load_deps()
    stab = np.asarray(getattr(solver, "stability", ()), dtype=float).reshape(-1, 2)[:nQ]
    if not (stab.size and np.all(np.isfinite(stab[:, 0]))):
        return None
    iq = int(np.argmin(stab[:, 0]))
    return iq, float(stab[iq, 0] * RY2EV * 1e3), int(np.sum(stab[:, 1] > 0))


def _dat_title(args, solver, nQ) -> str:
    """The first header line(s) of the ``.dat``: which problem was solved, and
    for the full BSE the path's stability margins (:func:`_log_stability`'s
    numbers; the dense solve refuses an indefinite ``K`` and reports none)."""
    if not getattr(args, "full_bse", False):
        return "# Exciton bandstructure E_S(Q), TDA, LORRAX\n"
    title = ("# Exciton bandstructure E_S(Q), full BSE (K z = omega Sigma z, "
             f"K = [[A(Q), B(Q)], [B(Q)^H, conj A(-Q)]]; {args.full_solver} solve), LORRAX\n")
    summary = _stability_summary(solver, nQ)
    if summary is not None:
        iq, lam_min_mev, n_bad = summary
        title += (f"# stability: smallest lam_min = {lam_min_mev:.4f} meV at Q row "
                  f"{iq} (lam_min(K) is at or below it); {n_bad} Q with "
                  f"unstable or non-positive roots (full_bse_instability = "
                  f"{args.full_instability}); the rows hold the positive roots above them\n")
    return title


def _dat_rows(evs, x_path, Qpath, routes) -> list:
    """The ``.dat`` table rows: iQ, path distance, Q, the route that produced the
    row's exchange tile (``exchange_path.path_routes``), the levels in eV."""
    return [f"{iQ:4d} {x_path[iQ]:.6f} "
            f"{Qpath[iQ][0]: .6f} {Qpath[iQ][1]: .6f} {Qpath[iQ][2]: .6f} "
            f"{routes[iQ]:<6} " + " ".join(f"{e * RY2EV:.6f}" for e in evs[iQ])
            for iQ in range(len(routes))]


def _log_stability(solver, nQ, log):
    """One line on the full solve's stability margins over the path."""
    summary = _stability_summary(solver, nQ)
    if summary is not None:
        iq, lam_min_mev, n_bad = summary
        log(f"full BSE: smallest stability margin lam_min = {lam_min_mev:.4f} "
            f"meV at Q row {iq} ({n_bad} Q with unstable or non-positive roots)")


def _prewarm_exb_kgrid(
    mesh_xy,
    kgrid,
    *,
    kgrid_fine=None,
    ns: int = 1,
    n_val: int | None = None,
    n_cond: int | None = None,
    tda: bool = True,
    v_real: bool | None = None,
    include_grid: bool = True,
    include_outer_decode: bool = True,
) -> None:
    """Best-effort leader-partitioned BSE k-grid / outer-decode prewarm."""
    if mesh_xy is None:
        return
    try:
        from ffi import fft as _ffi_fft
        coarse_pw = tuple(int(x) for x in kgrid)
        pw_grids = [coarse_pw]
        if kgrid_fine:
            kf_toks = [int(t) for t in str(kgrid_fine).replace(",", " ").split()]
            if len(kf_toks) == 3 and min(kf_toks) >= 1:
                fine_pw = tuple(kf_toks)
                if fine_pw != coarse_pw:
                    pw_grids.append(fine_pw)
        for pw_kgrid in pw_grids:
            _ffi_fft.prewarm_bse_kgrid(
                mesh_xy,
                pw_kgrid,
                ns=int(ns),
                leader_partition=True,
                n_val=None if n_val is None else int(n_val),
                n_cond=None if n_cond is None else int(n_cond),
                tda=bool(tda),
                v_real=v_real,
                include_grid=bool(include_grid),
                include_outer_decode=bool(include_outer_decode),
            )
    except Exception as _pw_exc:  # noqa: BLE001
        _LOGGER.debug("[exciton_bands] BSE k-grid prewarm skipped: %s", _pw_exc)


def _band_solver(args, mesh_xy, nkx, nky, nkz, nc_pad, nv_pad, n_cond, n_val, W_q0,
                 *, cert_rows=(), Qpath=None, sym=None, kgrids=(), head_mbz=False,
                 centroids_frac=None, fft_grid=None, w_r=None, ns: int = 1):
    """The per-Q lowest-``n_eig`` solver of the band scan: the Davidson (cap
    ``max(30, min(200, n_phys // 2))`` iterations)."""
    _load_deps()
    _v_real = (
        None if w_r is None
        else (getattr(getattr(w_r, "dtype", None), "kind", None) != "c")
    )
    _prewarm_exb_kgrid(
        mesh_xy,
        (nkx, nky, nkz),
        ns=int(ns),
        n_val=int(n_val),
        n_cond=int(n_cond),
        tda=not bool(getattr(args, "full_bse", False)),
        v_real=_v_real,
        include_grid=False,
        include_outer_decode=True,
    )
    n_phys = int(n_cond) * int(n_val) * nkx * nky * nkz
    if cert_rows:
        log.info(f"  [refit-cert] Davidson residual for both comparison rows: "
            f"{min(args.davidson_tol_mev, 0.1 * CERT_TOL_BY_GRADE[args.cert_grade]):g} "
            "meV; the exchange certification gate is unchanged.")
    q_star_map = None
    if Qpath is not None:
        nQ_path = int(np.shape(Qpath)[0])
        path_certs = [int(i) for i in cert_rows if int(i) < nQ_path]
        u_idx, inv_idx = dedup_star_qpath(
            Qpath, sym=sym, kgrids=kgrids,
            keep_indices=path_certs,
            centroids_frac=centroids_frac, fft_grid=fft_grid)
        if u_idx.size < nQ_path:
            q_star_map = (u_idx, inv_idx)
            log.info(f"  [star-dedup] Q-path reduced {nQ_path} -> {u_idx.size} "
                     "inequivalent Q solves")
    from common.collectives import process_rank
    if process_rank() == 0 and not getattr(args, "no_plot", False):
        _start_mpl_preimport()
    tuning = _davidson_tuning(args)
    if "davidson_margin" not in getattr(args, "deck_named", frozenset()):
        tuning["davidson_margin"] = min(8, max(4, int(args.n_eig)))
    return build_path_solver_davidson(
        mesh_xy, nkx, nky, nkz, nc_pad, nv_pad, n_cond, n_val, n_eig=args.n_eig,
        max_iter=(max(30, min(200, n_phys // 2)) if args.max_iter is None
                  else args.max_iter),
        tol_mev=args.davidson_tol_mev, W_q0=W_q0, cert_rows=cert_rows,
        exchange_channel=getattr(args, "exchange_channel", "singlet"),
        cert_tol_mev=0.1 * CERT_TOL_BY_GRADE[args.cert_grade] if cert_rows else None,
        full=(dict(solver=args.full_solver, on_indefinite=args.full_instability)
              if getattr(args, "full_bse", False) else None),
        davidson=tuning,
        q_star_map=q_star_map,
        Qpath=Qpath)


def _davidson_tuning(args) -> dict:
    """The Davidson tuning keys of the input file as ``solve_bse_sharded`` arguments
    (``davidson_precond``, ``davidson_olsen``, ``davidson_eps_shift``,
    ``davidson_margin``, ``davidson_margin_tol_mev``, ``davidson_m_max``; the
    defaults are that function's)."""
    from .bse_solve import DAVIDSON_MARGIN_ROOTS, RY_TO_MEV
    shift = getattr(args, "davidson_eps_shift", None)
    margin_tol = getattr(args, "davidson_margin_tol_mev", None)
    return dict(
        davidson_precond=getattr(args, "davidson_precond", "exact"),
        davidson_olsen=bool(getattr(args, "davidson_olsen", False)),
        davidson_eps_shift_Ry=1e-3 if shift is None else float(shift),
        davidson_margin=int(getattr(args, "davidson_margin", DAVIDSON_MARGIN_ROOTS)),
        davidson_margin_tol_Ry=None if margin_tol is None else float(margin_tol) / RY_TO_MEV,
        davidson_m_max=getattr(args, "davidson_m_max", None))


# ===========================================================================
# stacks: htransform conduction caches + V_Q tiles for the whole path
# ===========================================================================
def build_head_dipole_operand(args, nk, nc_pad, nv_pad, n_val, n_cond,
                              *, mesh_xy, log=log.debug):
    """``conj(d)`` on the BSE window, ``(nk, nc_pad, nv_pad, 3)`` complex.

    The cell-averaged exchange head is
    ``K^head_{t,t'} = (1/N_k) conj(d_a(t)) M_ab d_b(t')``, and ``d`` is the
    dipole LORRAX already computes and ships in ``dipole.h5``: the head's
    q-linear coefficient is exactly ``∂_q M_cv(k,q,0)|_0 = -i d``, so the
    ``∂_q ζ̃`` the μ-basis route would have needed never appears
    (``LT_HEAD_PROBLEM.md`` §6).

    Returned pre-conjugated and in ``M``'s ``(k, c, v, ·)`` layout, with a
    Cartesian axis of length 3 where μ was, so the matvec's head term reads
    exactly as its exchange term (``bse_stack_matvec``, ``head_tensor``).
    The ``(c, v)`` window and its padding match the loader's:
    ``val_indices = arange(n_occ-n_val, n_occ)`` lowest-first, which is the
    same slice ``slice_dipole_to_bse_window`` takes.

    REPRESENTATION CONSISTENCY, STATED RATHER THAN GLOSSED.  The exchange
    BODY lives in the ISDF centroid basis and this head does not — the
    dipoles are exact Cartesian matrix elements on the G-sphere.  That is a
    deliberate, controlled inconsistency (``LT_HEAD_PROBLEM.md`` §6.4): the
    μ-basis reconstruction of ``lim_{q→0} M_cv`` is precisely the quantity
    whose failure to vanish leaves the spurious Γ residual, and the exact
    dipole has no such residual, so the trade favours the dipole.  Two
    consequences follow and are real: head and body no longer cancel each
    other's ISDF error, and no run with the head on is bit-comparable to one
    without it.  That is why the feature is opt-in and why the off arm is
    gated bit-identical.

    The dipoles are the one velocity ``i[H, r]`` (``dipole.h5`` format 2,
    ``GATE dipole_format_version`` refuses older files); the head is
    quadratic in ``d``, so an older operator would enter at full strength.
    """
    _load_deps()
    from .absorption_common import build_dipole_vector_bse, load_dipole_h5_compat
    from .bse_deck import resolve_dipole_path
    from common.collectives import gather_to_host
    from .bse_io import resolve_n_occ
    from .bse_window import _parse_wfn_path

    path, _ = resolve_dipole_path(
        os.path.dirname(os.path.abspath(args.input)),
        getattr(args, "dipole", None),
        mesh=mesh_xy,
    )
    n_occ = resolve_n_occ(None, input_file=args.input)
    wfn_path = _parse_wfn_path(args.input)
    # P0-10b: Authenticate onebody.h5 (/dipole) or dipole.h5 WFN fingerprint,
    # k-grid, band window, and velocity operator (skip_vnl=False) unconditionally.
    from file_io.dipole import authenticate_dipole_h5
    from wfn_loader import WfnLoader as _DipWfnLoader
    with _DipWfnLoader(wfn_path, mesh=mesh_xy) as _dip_wfn:
        authenticate_dipole_h5(
            path,
            wfn=_dip_wfn,
            wfn_path=wfn_path,
            nk=nk,
            band_window=(n_occ - n_val, n_occ + n_cond),
            expected_skip_vnl=False,
            expected_vnl_mode="analytic",
            require_vnl=True,
            mesh=mesh_xy,
            where="bse.exciton_bands head dipoles",
        )
    velocity, deltaE, attrs = load_dipole_h5_compat(
        path, wfn_path=wfn_path, mesh_xy=mesh_xy,
        band_rows=(n_occ, n_occ + n_cond), band_cols=(n_occ - n_val, n_occ),
        band_shape=(nc_pad, nv_pad))
    skip_vnl = attrs.get("skip_vnl")
    from file_io.dipole import require_dipole_k_grid
    require_dipole_k_grid(attrs, nk, dipole_path=path)
    _de = deltaE[None]
    _de_ok = jnp.abs(_de) > 1e-12
    d_alpha = jnp.where(_de_ok, velocity / jnp.where(_de_ok, _de, 1.0), 0.0)
    d_vec = build_dipole_vector_bse(d_alpha, n_cond_pad=nc_pad,
                                    n_val_pad=nv_pad)      # (3, c, v, k)
    log(f"  [head-tensor] dipoles from {os.path.basename(path)} "
        f"(nk={attrs['nk']}, nbands={attrs['nbands']}, n_occ={n_occ}, "
        f"skip_vnl={skip_vnl!r}); "
        f"max|d|^2 = {float(gather_to_host(jnp.max(jnp.abs(d_vec)**2))):.4g} bohr^2")
    return jnp.conj(d_vec.transpose(3, 1, 2, 0))      # (k, c, v, 3)


def resolve_isdf_basis(restart_file, params, input_file, *, n_rmu_bundle,
                       log=log.debug, fft_grid=None):
    """``(centroid_table, keep_idx | None)`` — WHICH ISDF basis to fit ψ in.

    On a natively-fitted bundle this is the deck's ``centroids_file`` and
    nothing else happens: the restart's μ basis IS the deck's centroid set,
    and ``keep_idx`` is ``None``.  That arm is byte-for-byte the program this
    driver has always run.

    On a downfolded bundle, self-contained ``N_mu_S``-row child centroid tables
    are accepted directly (returning ``(child_path, None)``), which covers both
    subset-CUR bundles carrying ``centroids_frac_<N_S>_downfold.txt`` and
    fresh-centroid overlap downfolds (``mode == "overlap"`` where ``keep_idx``
    is absent or empty):

      1. Check the deck's ``centroids_file``: if readable with
         ``count == n_rmu_bundle`` (and matching ``centroids_charge_md5`` when
         stamped), return ``(deck_path, None)``.
      2. Check ``downfold_provenance["centroids_file"]`` if readable with
         ``count == n_rmu_bundle`` (and matching ``centroids_charge_md5`` when
         stamped), return ``(child_path, None)``.
      3. Fall back to the legacy ``(parent_path, keep_idx)`` resolution only
         when no ``N_mu_S``-row child table is available.
    """
    _load_deps()
    from file_io import read_downfold_provenance

    input_dir = os.path.dirname(os.path.abspath(input_file))

    def _resolve(p):
        return p if os.path.isabs(p) else os.path.join(input_dir, p)

    deck_path = _resolve(str(params.get("centroids_file",
                                        "centroids_frac.txt")))
    prov = read_downfold_provenance(restart_file)

    from file_io.centroids import (count_centroid_rows, read_centroid_header,
                                   read_centroid_table)
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.wfn_basis import centroid_table_md5

    def _probe_restart_receipt():
        try:
            with open_h5_settled(restart_file, "r") as fh:
                raw_r = fh.attrs.get("centroids_charge_md5")
            if raw_r is not None:
                return raw_r.decode("utf-8") if isinstance(raw_r, bytes) else str(raw_r)
        except (OSError, KeyError):
            return None
        return None

    receipt = rank0_read_payload(
        restart_file, stage="exciton_bands.resolve_isdf_basis.receipt",
        read=_probe_restart_receipt,
    )

    grid = tuple(int(x) for x in fft_grid) if fft_grid is not None else None
    if grid is None and receipt is not None:
        wfn_raw = params.get("wfn_file")
        if wfn_raw:
            wfn_p = _resolve(str(wfn_raw))

            def _probe_wfn_fft_grid():
                if not os.path.isfile(wfn_p):
                    return None
                try:
                    from file_io.mf_header import read_mf_header
                    return tuple(int(x) for x in read_mf_header(wfn_p).fft_grid)
                except Exception:  # noqa: BLE001
                    return None

            grid = rank0_read_payload(
                wfn_p, stage="exciton_bands.resolve_isdf_basis.wfn_fft_grid",
                read=_probe_wfn_fft_grid,
            )

    if prov is None:
        if not os.path.isfile(deck_path):
            raise SystemExit(
                f"exciton_bands: the deck's centroids_file resolves to "
                f"{deck_path}, which does not exist.  This driver refits "
                f"psi(k+Q) at the centroid points rather than reading the "
                f"stored coefficients, so it needs the coordinate table the "
                f"restart's ISDF basis was built on.  Point centroids_file "
                f"at it, or copy it beside {os.path.basename(input_file)}.  "
                f"(bse.bse_jax reads this bundle without a centroid table at "
                f"all, which is why the two drivers disagree about whether "
                f"this file is needed.)")
        # P0-13b: Verify centroids_charge_md5 on non-downfolded native bundles too!
        if receipt is not None:
            if grid is not None:
                _, idx_n, lat_n, _ = read_centroid_table(deck_path, grid)
                dig_n = centroid_table_md5(idx_n, lat_n, grid)
                if dig_n != receipt:
                    raise ValueError(
                        f"GATE exciton_bands_centroids_md5: centroids_file {deck_path} "
                        f"md5={dig_n!r} disagrees with {restart_file} "
                        f"centroids_charge_md5={receipt!r}; point centroids_file at the "
                        f"centroid table that generated {os.path.basename(restart_file)}."
                    )
            else:
                hdr_lat = read_centroid_header(deck_path)[1]
                if hdr_lat is not None:
                    _, idx_n, lat_n, _ = read_centroid_table(deck_path, hdr_lat)
                    d_box = centroid_table_md5(idx_n, lat_n, lat_n)
                    d_off = centroid_table_md5(idx_n, lat_n, (0, 0, 0))
                    if receipt not in (d_box, d_off):
                        raise ValueError(
                            f"GATE exciton_bands_centroids_md5: centroids_file {deck_path} "
                            f"lattice rows disagree with {restart_file} "
                            f"centroids_charge_md5={receipt!r}."
                        )
        return deck_path, None

    def _child_matches(path: str, whence: str) -> bool:
        if not os.path.isfile(path):
            return False
        n_rows = count_centroid_rows(path)
        if n_rows != int(n_rmu_bundle):
            log(f"  [downfold] {path} ({whence}) has {n_rows} rows, not the "
                f"child bundle's {n_rmu_bundle}; skipped.")
            return False
        if receipt is not None:
            if grid is not None:
                _, idx, lattice, _ = read_centroid_table(path, grid)
                digest = centroid_table_md5(idx, lattice, grid)
                if digest != receipt:
                    log(f"  [downfold] {path} ({whence}) has {n_rows} rows but "
                        f"centroids_charge_md5 {digest[:12]}... != bundle receipt "
                        f"{receipt[:12]}...; skipped.")
                    return False
            else:
                hdr_lat = read_centroid_header(path)[1]
                if hdr_lat is not None:
                    _, idx, lattice, _ = read_centroid_table(path, hdr_lat)
                    d_box = centroid_table_md5(idx, lattice, lattice)
                    d_off = centroid_table_md5(idx, lattice, (0, 0, 0))
                    if receipt not in (d_box, d_off):
                        log(f"  [downfold] {path} ({whence}) lattice rows do not "
                            f"match bundle centroids_charge_md5 {receipt[:12]}...; "
                            "skipped.")
                        return False
        return True

    # 1. Self-contained N_mu_S child table named in the deck.
    if _child_matches(deck_path, "the deck's centroids_file"):
        log(f"  [downfold] this bundle is a DOWNFOLD of "
            f"{prov.get('parent_file', '?')} (mu -> {n_rmu_bundle}).  "
            f"Resolved self-contained {n_rmu_bundle}-row child table "
            f"{deck_path} (the deck's centroids_file).")
        return deck_path, None

    # 2. Self-contained N_mu_S child table stamped in downfold_provenance.
    child_stamped = prov.get("centroids_file")
    if child_stamped:
        child_s = str(child_stamped)
        child_path = (child_s if os.path.isabs(child_s)
                      else os.path.join(os.path.dirname(os.path.abspath(restart_file)), child_s))
        if _child_matches(child_path, "downfold_provenance.centroids_file"):
            log(f"  [downfold] this bundle is a DOWNFOLD of "
                f"{prov.get('parent_file', '?')} (mu -> {n_rmu_bundle}).  "
                f"Resolved self-contained {n_rmu_bundle}-row child table "
                f"{child_path} (downfold_provenance.centroids_file).")
            return child_path, None

    # 3. Legacy subset-CUR fallback: parent centroid table + keep_idx.
    keep_idx = prov.get("keep_idx")
    mu_parent = int(prov.get("parent_mu", 0))
    mode = str(prov.get("mode", "")).strip().lower()
    if keep_idx is None or np.asarray(keep_idx).size == 0:
        raise SystemExit(
            f"exciton_bands: {restart_file} is a downfolded bundle "
            f"(mode={mode or 'unknown'}, mu={n_rmu_bundle}) with no readable "
            f"{n_rmu_bundle}-row child centroid table (checked deck {deck_path}"
            + (f" and provenance {child_stamped}" if child_stamped else "")
            + ") and no keep_idx dataset to map back to the parent's centroid "
            f"points.  Point centroids_file at the {n_rmu_bundle}-row child "
            f"centroid table (or re-run gw.downfold_cli).")
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    if keep_idx.shape[0] != int(n_rmu_bundle):
        raise SystemExit(
            f"exciton_bands: {restart_file} stores mu={n_rmu_bundle} but its "
            f"downfold_provenance keeps {keep_idx.shape[0]} parent centroid "
            f"rows.  The bundle and its provenance describe different bases; "
            f"re-run the downfold rather than trusting either.")

    # The parent table: the bundle's own record first, the deck second.
    cands = []
    stamped = prov.get("parent_centroids_file")
    if stamped:
        cands.append((str(stamped), "downfold_provenance"))
    cands.append((deck_path, "the deck's centroids_file"))
    for path, whence in cands:
        if not os.path.isfile(path):
            continue
        n_rows = count_centroid_rows(path)
        if mu_parent and n_rows != mu_parent:
            log(f"  [downfold] {path} ({whence}) has {n_rows} rows, not the "
                f"parent's {mu_parent} — not the table this bundle was "
                f"downfolded from; skipped.")
            continue
        log(f"  [downfold] this bundle is a DOWNFOLD of "
            f"{prov.get('parent_file', '?')} (mu {mu_parent} -> "
            f"{n_rmu_bundle}).  Resolved parent table {path} ({whence}) and "
            f"its ordered {keep_idx.shape[0]}-row child subset.  The published "
            f"nodal htransform basis is evaluated directly on these "
            f"child rows.")
        return path, keep_idx

    raise SystemExit(
        f"exciton_bands: {restart_file} is a downfolded bundle (mu "
        f"{mu_parent} -> {n_rmu_bundle}) and this driver needs either a "
        f"readable {n_rmu_bundle}-row child centroid table or the PARENT "
        f"run's {mu_parent}-row centroid table; none of "
        f"{[c[0] for c in cands]} is a readable {mu_parent}-row table.\n"
        f"  Fix: point this deck's centroids_file at the {n_rmu_bundle}-row "
        f"child centroid table (centroids_frac_{n_rmu_bundle}_downfold.txt) "
        f"or at the parent's {mu_parent}-row table.")


def _certify_refit_against_stored(cert_idx, Qpath, evs_refit_route,
                                  evs_stored_route, kgrid_vq, log=log.debug,
                                  grade: str = "reference",
                                  window_mode: str = "bse"):
    """The CONTRACTED gate: eigenvalues, not tiles.

    ``window_mode`` says what this gate IS on this run, and it changes the
    wording and nothing else — the comparison, the grade and the tolerance are
    the same object either way.  Under ``bse`` it REPLACES the tile null (ζ'
    ≠ ζ, so the tile identity does not exist).  Under ``zeta`` it rides
    ALONGSIDE it and adds what a relative tile bracket cannot say: how many
    meV the published eigenvalues move.

    CERTIFY WHERE CONSUMED, one level up.  With ζ' fitted on the BSE window
    the refit no longer computes the producer's ``V_qmunu``, so the tile
    identity that guards ``--refit-window=zeta`` is unavailable — and widening
    its bracket would be widening a comparison that has no reason to hold.
    What is still exactly comparable is the thing the driver actually
    delivers: at a Q that lies ON the coarse exchange-tile grid, the producer
    wrote an exact tile, so the BSE at that Q can be solved twice — once with
    the refit's tile and once with the producer's — with every other operand
    (ψ_c(k+Q), ε_c(k+Q), W_R, the solver) literally the
    same array. The eigenvalue difference is then attributable to the exchange
    and to nothing else, and it is measured in the units the curve is
    published in.

    THE TOLERANCE IS A NAMED GRADE, NOT A NUMBER THIS FUNCTION ACCEPTS.  It
    takes ``grade``, a key of :data:`CERT_TOL_BY_GRADE`, and reads the
    tolerance out of the module constant behind it — ``reference`` (default,
    :data:`REFIT_CERT_TOL_MEV`, the published-number gate) or
    ``visualization`` (:data:`CERT_TOL_VISUALIZATION_MEV`, the picture gate).
    There are two and there is no third: a float parameter here would be a
    route to making a failed certification pass, which is what the original
    constant's docstring refused and what this signature keeps refusing.  A
    failure at EITHER grade means the windowed ζ' is not the same exchange
    operator on the BSE pair space — the window is wrong, or the basis cannot
    span it — and the honest response is to report the number.

    Returns ``(rows, worst)`` — the per-Q ``(iQ, tile_index, max|Δ| meV)`` and
    the worst of them — so the caller can stamp both the numbers and the
    certified worst into the ``.dat`` header, the provenance line and the
    plot: a certification whose numbers do not travel with the data is a
    claim, not a record.
    """
    _load_deps()
    if grade not in CERT_TOL_BY_GRADE:
        raise SystemExit(
            f"exciton_bands: cert grade {grade!r} is not one of "
            f"{sorted(CERT_TOL_BY_GRADE)}.  Grades are module constants; "
            f"there is no third tolerance to reach.")
    tol_mev = CERT_TOL_BY_GRADE[grade]
    kg = np.asarray(kgrid_vq, dtype=int)
    rows, worst, worst_iQ = [], 0.0, -1
    for j, iQ in enumerate(cert_idx):
        q_tile = exchange_tile_momentum(Qpath[iQ])
        tile = tuple(int(v) for v in
                     (np.round(q_tile * kg).astype(int) % kg))
        d_mev = np.abs(np.asarray(evs_refit_route[iQ])
                       - np.asarray(evs_stored_route[j])) * RY2EV * 1e3
        dmax = float(np.max(d_mev))
        rows.append((int(iQ), tile, dmax))
        if dmax > worst:
            worst, worst_iQ = dmax, int(iQ)
        log(f"  [refit-cert] Q#{iQ} = "
            f"{np.array2string(Qpath[iQ], precision=4)} (tile {tile}): "
            f"max|ΔE_S| refit-route vs stored-route = {dmax:.5f} meV "
            f"over {len(d_mev)} levels")
    log(f"  [refit-cert] WORST {worst:.5f} meV at Q#{worst_iQ} over "
        f"{len(rows)} on-grid Q, gate {tol_mev:g} meV ({grade} grade) — "
        + ("this is the BSE-window ζ' certification, and it replaces (does "
           "not relax) the tile-level on-grid null, which a windowed ζ' "
           "cannot satisfy." if window_mode == "bse" else
           "this run's ζ' is the producer's ζ, so the tile null certified "
           "the TILES and this certifies the EIGENVALUES; both are gates and "
           "neither relaxes the other."))
    if not np.isfinite(worst) or worst > float(tol_mev):
        raise SystemExit(
            f"exciton_bands --refit-window={window_mode}: the refit does "
            f"NOT reproduce the stored-tile BSE eigenvalues on the coarse "
            f"grid — worst max|ΔE_S| = {worst:.5f} meV at Q#{worst_iQ} "
            f"against the {tol_mev:g} meV {grade} gate.  Every OFF-grid "
            f"exchange tile in this run comes from the same ζ', so nothing "
            f"on this path is worth plotting.\n"
            + ("  THE TILE NULL PASSED AND THIS DID NOT, which is exactly "
               "what this gate exists to catch: a 5.0e-02 RELATIVE bracket "
               "on a tile is not a meV statement about an eigenvalue.  Report "
               "both numbers.\n" if window_mode == "zeta" else "")
            + ("  --cert-grade=visualization is the ONE other gate that "
               f"exists ({CERT_TOL_VISUALIZATION_MEV:g} meV, for a picture "
               f"and never for a quoted number); this run is already at it, "
               f"so there is nothing further to select.\n"
               if grade == "visualization" else
               f"  --cert-grade=visualization is the ONE other gate that "
               f"exists ({CERT_TOL_VISUALIZATION_MEV:g} meV).  It is for a "
               f"FIGURE whose features live at tens of meV and never for a "
               f"quoted number, and this run missed the reference gate by "
               f"{worst / max(float(tol_mev), 1e-300):.0f}x — decide whether "
               f"the deliverable is a picture before reaching for it.\n")
            + "  This is not a tolerance to widen.  What it says is that the "
            "re-fitted ζ' is not the same exchange operator on the BSE pair "
            "space as the producer's ζ, which is a statement about the "
            "WINDOW and the BASIS:\n"
            "    * the refit window may be too narrow to carry the BSE "
            "window's pair densities — widen the deck's nval/ncond and "
            "re-run;\n"
            "    * or the fitted Galerkin basis may not represent this "
            "window — check the quadrature fit metric eps, the "
            "build_fH_R receipts and the full-r residual from "
            "refit_prepare;\n"
            "    * or the BSE window itself cuts a multiplet — check the "
            "band-window lines above.\n"
            "  Report the number.  Do not raise REFIT_CERT_TOL_MEV, and do "
            "not read --cert-grade as a way to: it selects between two "
            "NAMED grades that mean different things about the artefact, "
            "and neither of them is a number to edit.")
    log(f"  [refit-cert] {cert_grade_stamp(grade, worst)} — stamped into the "
        "certificate line, the .dat header and the plot below, so no figure "
        "from this run can be separated from the tolerance it was drawn "
        "under.")
    return rows, worst


def apply_q_per_segment(params, q_per_segment, log=log.debug) -> int:
    """Raise every ``K_POINTS crystal_b`` segment to at least N points.

    IT IS A BANDSTRUCTURE, SO SAMPLE IT LIKE ONE.  The deck format carries a
    per-segment point count, and the decks in this campaign carried counts of
    one and two — which draws Γ–X–W–L–Γ–Σ with eight diagonalisations in
    total and produces a plot of straight lines between corners.  The owner's
    reading of that plot ("it looks like shit ... i thought that was
    obvious") is the reason this floor exists and is on by default.

    A FLOOR, not an override, and the distinction is the whole gate:

      * a segment the deck leaves sparser than ``q_per_segment`` is raised to
        it, so the DEFAULT (16) draws at least 16 diagonalisations per
        segment on every deck that ever ran, without editing any deck;
      * a segment the deck already asks for MORE points on keeps its own
        count, so a hand-tuned dense deck is not silently coarsened;
      * ``--q-per-segment 1`` is the identity — every deck count is already
        >= 1 — so the sparse behaviour is still reachable, by asking for it
        explicitly and only that way.

    Only ``bse.exciton_bands`` calls this.  The mutation is on the parsed
    ``params`` dict this driver owns for the length of one run, so the
    single-particle bandstructure driver reading the same deck is untouched.

    Returns the number of path points the raised path will carry.
    """
    if params.get("_toml_bse_qpath") is not None:
        params["kpoints_crystal_b"] = params["_toml_bse_qpath"]
        segs = params["kpoints_crystal_b"].get("segments", [])
        if len(segs) < 2:
            return 0
        # TOML [bse] qpath explicitly states per-segment counts; honor verbatim.
        return sum(int(s["n"]) for s in segs[:-1]) + 1
    seginfo = params.get("kpoints_crystal_b") or {}
    segs = seginfo.get("segments", [])
    if len(segs) < 2:
        return 0
    floor = int(q_per_segment)
    if floor < 1:
        raise SystemExit(
            f"exciton_bands: --q-per-segment={floor} is not a point count.  "
            f"1 is the identity (every deck count is already >= 1) and 16 is "
            f"the default.")
    # QE's crystal_b: segs[i] carries the count of the segment that STARTS
    # at it; the last corner's count is unused (generate_kpath_from_qe_segments).
    deck_counts = [max(1, int(s.get("n", 1))) for s in segs[:-1]]
    for seg, n_deck in zip(segs[:-1], deck_counts):
        seg["n"] = max(n_deck, floor)
    raised = [(i, a, max(a, floor))
              for i, a in enumerate(deck_counts, start=1) if a < floor]
    n_pts = 1 + sum(max(a, floor) for a in deck_counts)
    if raised:
        log(f"  [q-per-segment] floor {floor}: raised {len(raised)} of "
            f"{len(deck_counts)} segment(s) "
            f"({', '.join(f'#{i}: {a}->{b}' for i, a, b in raised)}); "
            f"the path now carries {n_pts} Q "
            f"(deck alone: {1 + sum(deck_counts)}).  It is a bandstructure — "
            f"pass --q-per-segment 1 for the deck's own counts.")
    else:
        log(f"  [q-per-segment] floor {floor}: every deck segment already "
            f"asks for at least that many; path unchanged at {n_pts} Q.")
    return n_pts


def require_zeta_for_interp(restart_file, vq_mode, kgrid) -> str:
    """Check exchange storage before constructing the path wavefunctions.

    LORRAX 1.0 embeds ``zeta_vq_lr`` (for 2D-slab ``interp``) and lightweight
    zeta-fit metadata ``r_mu_fft_idx`` / ``zeta_fit_provenance`` (for ``refit``)
    directly in ``tmp/interactions.h5``, requiring ZERO ``zeta.h5`` on disk
    (returning ``""``).  Pre-1.0 legacy bundles lacking embedded metadata fall
    back to ``resolve_zeta_path(tmp_dir)`` (``zeta.h5`` or legacy ``zeta_q.h5``).
    """
    if "_load_deps" in globals():
        _load_deps()
    if vq_mode == "ongrid":
        return ""
    from file_io.commit_state import rank0_read_payload
    from file_io.paths import resolve_zeta_path
    from file_io.restart_bundle import (
        read_zeta_fit_metadata_from_bundle,
        read_zeta_vq_lr_meta,
    )

    restart_str = os.fspath(restart_file)
    if vq_mode == "interp":
        if read_zeta_vq_lr_meta(restart_str) is not None:
            return ""
    elif vq_mode == "refit":
        meta_fit = read_zeta_fit_metadata_from_bundle(restart_str)
        if meta_fit.get("r_mu_fft_idx") is not None:
            return ""

    path = resolve_zeta_path(os.path.dirname(os.path.abspath(restart_str)))
    if rank0_read_payload(
        path, stage="exciton_bands.zeta.isfile",
        read=lambda: os.path.isfile(path),
    ):
        from file_io.isdf_header import read_zeta_storage_metadata
        storage = read_zeta_storage_metadata(path)
        grid = tuple(int(v) for v in kgrid)
        if storage['kgrid'] != grid:
            raise SystemExit(
                f"exciton_bands: ζ grid {storage['kgrid']} differs from the "
                f"coarse WFN grid {grid}: {path}")
        if not storage['complete']:
            raise SystemExit(f"exciton_bands: incomplete ζ file: {path}")
        if storage['layout'] != 'G_flat':
            raise SystemExit(
                f"exciton_bands: exchange requires G_flat ζ storage: {path}")
        full = int(np.prod(grid))
        if storage['n_q'] > full:
            raise SystemExit(
                f"exciton_bands: ζ has {storage['n_q']} rows for a {full}-q grid: {path}")
        if vq_mode == 'interp' and storage['n_q'] != full:
            def _probe_restart_ibz_v():
                if not os.path.isfile(restart_str):
                    return False
                try:
                    from file_io.commit_state import open_h5_settled
                    from symmetry_maps import dataset_q_storage
                    with open_h5_settled(restart_str, "r") as fh:
                        if "V_qmunu" in fh:
                            st = dataset_q_storage(fh["V_qmunu"])
                            return bool(
                                st == "ibz"
                                and int(fh["V_qmunu"].shape[0]) == int(storage['n_q'])
                            )
                except Exception:                                  # noqa: BLE001
                    return False
                return False

            ibz_v_ok = bool(rank0_read_payload(
                restart_str, stage="exciton_bands.restart.ibz_v_ok",
                read=_probe_restart_ibz_v,
            ))
            if not ibz_v_ok:
                raise SystemExit(
                    f"exciton_bands: --vq-mode={vq_mode} requires full-BZ ζ "
                    f"storage, but {path} contains {storage['n_q']} of {full} q "
                    "rows. Use --vq-mode=refit for an IBZ-stored producer "
                    "(choose --refit-window=bse for the deck's fitted window), "
                    "or --vq-mode=ongrid for stored coarse-grid exchange tiles. "
                    "No path wavefunctions have been constructed.")
        return path
    prov = None
    try:
        from file_io import read_downfold_provenance
        prov = read_downfold_provenance(restart_str)
    except Exception as exc:                                   # noqa: BLE001
        if "_LOGGER" in globals():
            _LOGGER.debug("downfold provenance probe skipped: %s", exc)
    nx, ny, nz = (int(v) for v in kgrid)
    raise SystemExit(
        f"exciton_bands: --vq-mode={vq_mode} builds the exchange tile at "
        f"arbitrary Q, but {os.path.basename(restart_str)} lacks embedded "
        f"{'zeta_vq_lr' if vq_mode == 'interp' else 'r_mu_fft_idx / zeta_fit_provenance'} "
        f"metadata and there is no {path}.\n"
        + ("  This bundle is a DOWNFOLD.  gw.downfold_cli transports zeta "
           "into the small basis (zeta_S = conj(T[q]) zeta_L) and writes it "
           "beside the bundle, so a bundle without one was either written "
           "before that existed or lacks its parent's zeta fit. Use "
           "--vq-mode=ongrid for the retained grid.\n"
           if prov is not None else
           "  The GW run that wrote this legacy bundle left no zeta.h5 / zeta_q.h5 beside it "
           "(re-run GW to embed zeta_vq_lr + fit metadata in tmp/interactions.h5, or backfill "
           "zeta via restart=true + x_only).\n")
        + f"  --vq-mode=ongrid needs no zeta at all and is EXACT at every Q "
          f"that lands on the {nx}x{ny}x{nz} BSE grid.")


@_lazy_jit(static_argnames=("n_val", "n_cond"))
def _continuum_threshold_ry(eps_cQ, eps_v, *, n_val, n_cond):
    """min_kcv(E_c(k+Q)-E_v(k)), excluding padded bands, one value per Q.

    ``eps_cQ`` is ``(nQ, nk, nc_pad)`` and ``eps_v`` is ``(nk, nv_pad)``.
    Reduce the bands first, retaining only ``(nQ, nk)`` work rather than a
    full transition array. These are QP energies before any W-head shift.
    """
    return jnp.min(jnp.min(eps_cQ[:, :, :n_cond], axis=2)
                   - jnp.max(eps_v[:, :n_val], axis=1)[None, :], axis=1)


def build_conduction_stacks(bundle, nQ, nk, n_cond, n_cond_pad, n_rmu,
                            n_rmu_pad, mesh_xy):
    """Reshape the htransform bundle over the concatenated {k+Q} list into
    per-Q conduction caches, padded to the loader's mesh extents — one
    jitted reshape+pad+reshard, no host round-trip (the bundle stays on
    device; at 40 path points the old device_get→np.pad→2×device_put moved
    ~1.7 GB through the host).

    Downfold selections are applied when the nodal basis is evaluated;
    the incoming bundle is already child-width.  There is no legacy
    parent-width slice in this consumer.

    THE RESTART'S μ IS THE AUTHORITY, and the assertion below says so: the
    htransform's basis is an input to this function, ``n_rmu`` is what every
    other operand in the solve was sized by, and a mismatch is a wrong-basis
    contraction that every shape check downstream would pass once the pad
    absorbed it.  (Same shape of reasoning as the post-snap window authority
    at 7449ece0: one place resolves the extent, everything else asserts
    against it rather than re-deriving it.)

    This consumes the bundle's ψ/energy buffers. Drop its unused transposed
    X copy before allocating the stacks; donate Y and energies whenever the
    output extents permit aliasing. Only one ψ input is donated, including
    when the two incoming layouts alias on a one-device mesh.

    Returns (psi_cQ_X, psi_cQ_Y, eps_cQ):
        psi_cQ_[XY]: (nQ, nk, nc_pad, ns, n_rmu_pad), μ on x / y
        eps_cQ:      (nQ, nk, nc_pad) — pad bands at +PAD_EPS_GUARD_RY
    """
    n_rmu_src = int(bundle.psi_rmu_Y.shape[-1])
    n_rmu_logical = int(getattr(bundle, "n_mu_logical", n_rmu_src))
    if n_rmu_logical != int(n_rmu):
        raise ValueError(
            f"exciton_bands: the htransform fitted psi at {n_rmu_logical} "
            f"centroid point(s), but the restart bundle stores mu={n_rmu}.  "
              f"The conduction "
              f"caches would be contracted against a W and V in a different "
              f"basis.  The restart's mu is the authority here: point the "
              f"deck's centroids_file at the table this bundle's basis came "
              f"from (a downfolded bundle records the parent's path in its "
              f"downfold_provenance group).")

    shape = (nQ, nk, n_cond, int(bundle.psi_rmu_Y.shape[2]), n_rmu_src)
    if n_cond_pad < n_cond or n_rmu_pad < n_rmu_src:
        raise ValueError("conduction stack padding cannot shrink bands or centroids")
    program = _conduction_stack_program(mesh_xy, shape, (n_cond_pad, n_rmu_pad))
    psi, eps = bundle.psi_rmu_Y, bundle.enk_full
    bundle.psi_rmuT_X = bundle.psi_rmu_Y = bundle.enk_full = None
    return program(psi, eps)


def build_pair_stacks(bundle, nQ, nk, n_val, n_cond, n_val_pad, n_cond_pad, n_rmu,
                      n_rmu_pad, mesh_xy):
    """The full BSE's stacks from ONE htransform over the joint window: the
    bundle's bands are the BSE valence bands followed by the conduction bands,
    both at every k + Q of the path.

    Returns ``(psi_cQ_X, psi_cQ_Y, eps_cQ, psi_vQ_X, psi_vQ_Y, eps_vQ)``: the
    conduction stacks of :func:`build_conduction_stacks` and the valence ones
    in the same layout, ``(nQ, nk, nv_pad, ns, n_rmu_pad)`` with mu on x / y
    and ``eps_vQ`` ``(nQ, nk, nv_pad)``, pad bands at ``-PAD_EPS_GUARD_RY``.
    The valence states at k + Q are the antiresonant pair's hole leg
    (``bse_nontda.operand_sets``).  Consumes the bundle's buffers (no
    donation: both slices read the same arrays).
    """
    n_rmu_src = int(bundle.psi_rmu_Y.shape[-1])
    n_rmu_logical = int(getattr(bundle, "n_mu_logical", n_rmu_src))
    if n_rmu_logical != int(n_rmu):
        raise ValueError(
            f"exciton_bands: the htransform fitted psi at {n_rmu_logical} centroid point(s), "
            f"but the restart bundle stores mu={n_rmu} (see build_conduction_stacks).")
    n_bands = int(bundle.psi_rmu_Y.shape[1])
    if n_bands != n_val + n_cond:
        raise ValueError(f"exciton_bands: the joint htransform window holds {n_bands} bands, "
                         f"want {n_val} valence + {n_cond} conduction")
    if n_cond_pad < n_cond or n_val_pad < n_val or n_rmu_pad < n_rmu_src:
        raise ValueError("pair stack padding cannot shrink bands or centroids")
    shape = (nQ, nk, n_bands, int(bundle.psi_rmu_Y.shape[2]), n_rmu_src)
    psi, eps = bundle.psi_rmu_Y, bundle.enk_full
    bundle.psi_rmuT_X = bundle.psi_rmu_Y = bundle.enk_full = None
    return _pair_stack_program(
        mesh_xy, shape, n_val, n_cond, n_val_pad, n_cond_pad, n_rmu_pad)(psi, eps)


def _pair_stack_program(mesh_xy, shape, n_val, n_cond, n_val_pad, n_cond_pad, n_rmu_pad):
    """Fused, cached conduction + valence slice/pad program for a joint bundle."""
    _load_deps()
    nQ, nk, n_bands, ns, n_rmu = shape
    key = ("pair_stack", _mesh_key(mesh_xy), shape,
           int(n_val), int(n_cond), int(n_val_pad), int(n_cond_pad), int(n_rmu_pad))
    if key in _EXB_KERNELS:
        return _EXB_KERNELS[key]
    x5 = NamedSharding(mesh_xy, P(None, None, None, None, "x"))
    y5 = NamedSharding(mesh_xy, P(None, None, None, None, "y"))
    rep = NamedSharding(mesh_xy, P())

    @partial(jax.jit, out_shardings=(x5, y5, rep, x5, y5, rep))
    def _stacks(psi, eps):
        psi = psi.reshape(shape)
        eps = eps.reshape(nQ, nk, n_bands)

        def _slice(b0, b1, nb_pad, pad_eps):
            p = jnp.pad(psi[:, :, b0:b1],
                        ((0, 0), (0, 0), (0, nb_pad - (b1 - b0)),
                         (0, 0), (0, n_rmu_pad - n_rmu)))
            e = jnp.pad(eps[:, :, b0:b1],
                        ((0, 0), (0, 0), (0, nb_pad - (b1 - b0))),
                        constant_values=pad_eps)
            return p, p, e

        return (*_slice(n_val, n_bands, n_cond_pad, PAD_EPS_GUARD_RY),
                *_slice(0, n_val, n_val_pad, -PAD_EPS_GUARD_RY))

    _EXB_KERNELS[key] = _stacks
    return _stacks


def _conduction_stack_program(mesh_xy, shape, padded):
    """Geometry-only reshape/pad program; captures no bundle or arrays (cached)."""
    if "_load_deps" in globals():
        _load_deps()
    shape_t = tuple(int(v) for v in shape)
    padded_t = tuple(int(v) for v in padded)
    cache = globals().get("_EXB_KERNELS")
    mk = globals().get("_mesh_key")
    key = (("conduction_stack", mk(mesh_xy), shape_t, padded_t)
           if (cache is not None and mk is not None) else None)
    if key is not None and key in cache:
        return cache[key]
    nQ, nk, n_cond, ns, n_rmu = shape_t
    n_cond_pad, n_rmu_pad = padded_t
    x5 = NamedSharding(mesh_xy, P(None, None, None, None, "x"))
    y5 = NamedSharding(mesh_xy, P(None, None, None, None, "y"))
    rep = NamedSharding(mesh_xy, P())
    donate = ((0,) if padded_t == (n_cond, n_rmu) else ())
    if n_cond_pad == n_cond:
        donate += (1,)

    @partial(jax.jit, out_shardings=(x5, y5, rep), donate_argnums=donate)
    def _stacks(psi, eps):
        psi = psi.reshape(shape_t)
        eps = eps.reshape(nQ, nk, n_cond)
        psi = jnp.pad(psi, ((0, 0), (0, 0), (0, n_cond_pad - n_cond),
                            (0, 0), (0, n_rmu_pad - n_rmu)))
        eps = jnp.pad(eps, ((0, 0), (0, 0), (0, n_cond_pad - n_cond)),
                      constant_values=PAD_EPS_GUARD_RY)
        return psi, psi, eps

    if key is not None:
        cache[key] = _stacks
    return _stacks


def _gate_stats_kernel(mesh_xy: Mesh, nc: int, has_indices: bool):
    """Cached on-device gate kernel (normalizes the tiny Gram matrix, not psi)."""
    _load_deps()
    key = ("gate_stats", _mesh_key(mesh_xy), int(nc), bool(has_indices))
    fn = _EXB_KERNELS.get(key)
    if fn is not None:
        return fn
    rep = NamedSharding(mesh_xy, P())

    @partial(jax.jit, out_shardings=(rep, rep, rep))
    def _f(e_ht, e_st, A, B, *idx):
        if has_indices:
            ht_idx, st_idx = idx
            e_ht = jnp.take(e_ht, ht_idx, axis=0)
            A = jnp.take(A, ht_idx, axis=0)
            e_st = jnp.take(e_st, st_idx, axis=0)
            B = jnp.take(B, st_idx, axis=0)
        d = jnp.max(jnp.abs(jnp.sort(e_ht[:, :nc], axis=-1)
                            - jnp.sort(e_st[:, :nc], axis=-1)))
        d_idx = jnp.max(jnp.abs(e_ht[:, :nc] - e_st[:, :nc]))
        A = A[:, :nc]
        B = B[:, :nc]
        # Scale the tiny (nk, nc, nc) Gram instead of allocating two full
        # (nk, nc, ns, n_rmu_pad) normalized wavefunction copies.
        nA = jnp.sqrt(jnp.sum(jnp.abs(A) ** 2, axis=(2, 3)))
        nB = jnp.sqrt(jnp.sum(jnp.abs(B) ** 2, axis=(2, 3)))
        _denom = nA[:, :, None] * nB[:, None, :]
        _raw_G = jnp.einsum("kasm,kbsm->kab", jnp.conj(A), B)
        G = jnp.where(_denom > 0.0, _raw_G / jnp.where(_denom > 0.0, _denom, 1.0), 0.0)
        return d, d_idx, G

    _EXB_KERNELS[key] = _f
    return _f


def _gate_stats_on_device(
    eps_ht, eps_st, psi_ht, psi_st, nc, mesh_xy,
    *, htransform_k_indices=None, stored_k_indices=None,
):
    """Both gate numbers computed ON DEVICE; only replicated results read back.

    Returns ``(max|Δε_c|, max|Δε_c|_idx, Gram(nk, nc, nc))`` as REPLICATED arrays,
    read with ``addressable_data(0)`` — a purely local buffer read that issues no
    collective at all.  Pad slots are exact zeros on both ψ legs, so the padded μ
    extent is carried through rather than sliced.
    """
    _load_deps()
    has_idx = htransform_k_indices is not None
    kernel = _gate_stats_kernel(mesh_xy, int(nc), has_idx)
    if has_idx:
        rep = NamedSharding(mesh_xy, P())
        ht_idx = device_put_process_local(
            np.asarray(htransform_k_indices, dtype=np.int32), rep)
        st_idx = device_put_process_local(
            np.asarray(stored_k_indices, dtype=np.int32), rep)
        return kernel(eps_ht, eps_st, psi_ht, psi_st, ht_idx, st_idx)
    return kernel(eps_ht, eps_st, psi_ht, psi_st)


def _local(x):
    """This process's own buffer of a REPLICATED device array — no collective.

    ``addressable_data(0)`` is a local read.  For a ``P()``-sharded array
    every process holds the whole thing, so this IS the full array; unlike
    ``gather_to_host`` it cannot issue (or refuse) a communicator request.
    """
    _load_deps()
    return np.asarray(jax.device_get(x.addressable_data(0))
                      if hasattr(x, "addressable_data") else x)


def gate_htransform_vs_stored(
    psi_cQ_gamma, eps_cQ_gamma, data, mesh_xy, *,
    htransform_k_indices=None, stored_k_indices=None, log=log.debug,
):
    """On-grid consistency gate at a Γ path point: htransform conduction
    ε vs the stored restart ε (max |Δ|), and the gauge-free per-k subspace
    overlap min singular value of ⟨ψ_ht|ψ_stored⟩ (bands × bands, spin+μ
    contracted).  Values printed; hard-fails only on gross breakage (>0.5
    overlap loss / >0.1 Ry ε drift) — htransform accuracy is
    centroid-count-governed and reported, not silently trusted.

    ψ IS NOT GATHERED, and ε is not either: both are contracted inside
    :func:`_gate_stats_on_device`, which returns replicated results, so the
    host side of this gate issues NO collective at all.  That function's
    docstring carries the measurement — a μ-sharded host gather here is an
    ``O(N_μ)`` all-gather per process inside a DIAGNOSTIC, and at P=16 under
    ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` it does not work at any of
    three warm-ups.

    A lower-level diagnostic with two internally coherent native k lattices
    may pass ``htransform_k_indices`` and ``stored_k_indices`` as the aligned
    exact intersection returned by
    :func:`symmetry_maps.common_uniform_grid_indices`.  This cannot repair a
    bundle whose energy and wavefunction tables have different k axes; that
    is refused before either index table is used.  The production
    ``kgrid_fine`` path compares every fine-grid row because its general
    loader has already densified the complete BSE bundle.
    """
    _load_deps()
    paired = (htransform_k_indices is not None, stored_k_indices is not None)
    if paired[0] != paired[1]:
        raise ValueError(
            "htransform@Gamma gate requires htransform_k_indices and "
            "stored_k_indices together.")
    n_ht_eps = int(eps_cQ_gamma.shape[0])
    n_ht_psi = int(psi_cQ_gamma.shape[0])
    n_st_eps = int(data["eps_c"].shape[0])
    n_st_psi = int(data["psi_c_X"].shape[0])
    if n_ht_eps != n_ht_psi or n_st_eps != n_st_psi:
        raise ValueError(
            "htransform@Gamma gate found an internally inconsistent BSE "
            "bundle: each energy table and its wavefunction table must share "
            "one k axis, but htransform has "
            f"eps={n_ht_eps}, psi={n_ht_psi} and stored/data has "
            f"eps={n_st_eps}, psi={n_st_psi}.  A kgrid_fine run with eqp_corrections "
            "can cause exactly this if coarse restart energies are applied "
            "after psi was densified; apply the QP ladder before "
            "densification, or use WFN_qp.h5 without the redundant eqp_corrections.")
    if paired[0]:
        ht_idx = np.asarray(htransform_k_indices, dtype=np.int32)
        st_idx = np.asarray(stored_k_indices, dtype=np.int32)
        if (ht_idx.ndim != 1 or st_idx.ndim != 1
                or ht_idx.shape != st_idx.shape or ht_idx.size == 0):
            raise ValueError(
                "htransform@Gamma gate matched-k indices must be nonempty "
                f"aligned vectors; got {ht_idx.shape} and {st_idx.shape}.")
        n_ht = n_ht_eps
        n_st = n_st_eps
        if (np.any(ht_idx < 0) or np.any(ht_idx >= n_ht)
                or np.any(st_idx < 0) or np.any(st_idx >= n_st)):
            raise ValueError(
                "htransform@Gamma gate matched-k index outside its native "
                f"table: htransform rows={n_ht}, stored rows={n_st}, "
                f"htransform range=[{int(ht_idx.min())},{int(ht_idx.max())}], "
                f"stored range=[{int(st_idx.min())},{int(st_idx.max())}].")
        log(f"  [gate] htransform@Gamma native-grid intersection: "
            f"{ht_idx.size} matched k point(s) from htransform "
            f"{n_ht} and stored {n_st}")
    else:
        ht_idx = st_idx = None
        if int(eps_cQ_gamma.shape[0]) != int(data["eps_c"].shape[0]):
            raise ValueError(
                "htransform@Gamma gate received different native k-grid "
                f"sizes ({int(eps_cQ_gamma.shape[0])} transformed vs "
                f"{int(data['eps_c'].shape[0])} stored) without the canonical "
                "common-grid index map.")
    nc = int(data["n_cond"])
    d_dev, d_idx_dev, G_dev = _gate_stats_on_device(
        eps_cQ_gamma, data["eps_c"], psi_cQ_gamma, data["psi_c_X"],
        nc, mesh_xy, htransform_k_indices=ht_idx,
        stored_k_indices=st_idx)
    d_eps = float(_local(d_dev))
    d_eps_idx = float(_local(d_idx_dev))
    G = _local(G_dev)
    smin = 1.0
    k_worst = -1
    sv_worst = None
    if G.shape[0]:
        sv_all = np.linalg.svd(G, compute_uv=False)
        mins = sv_all.min(axis=-1)
        idx_min = int(np.argmin(mins))
        if float(mins[idx_min]) < smin:
            smin, k_worst, sv_worst = float(mins[idx_min]), idx_min, sv_all[idx_min]
    d_meV = d_eps * RY2EV * 1e3
    d_meV_idx = d_eps_idx * RY2EV * 1e3
    log(f"  [gate] htransform@Γ vs stored: max|Δε_c| = {d_meV:.6f} meV "
        f"(order-matched; this is the accuracy number), "
        f"conduction-subspace overlap min-sval = {smin:.4f}")
    if sv_worst is not None:
        # The WHOLE spectrum at the worst k, because the min alone is not
        # diagnostic: svals all ≈ s < 1 is a normalisation/weight error, while
        # svals ≈ (1, …, 1, s) is one genuinely missing subspace direction —
        # the window boundary cutting a degenerate multiplet.  Different bugs,
        # different fixes, and the gate used to print a number that could be
        # either.
        where = (f"matched row {k_worst}, htransform k={int(ht_idx[k_worst])}, "
                 f"stored k={int(st_idx[k_worst])}"
                 if ht_idx is not None else f"k={k_worst}")
        log(f"  [gate] overlap svals at the worst k ({where}): "
            f"{np.array2string(np.asarray(sv_worst), precision=4)}")
    log(f"  [gate] band-index-wise |Δε_c| = {d_meV_idx:.3f} meV — this is "
        f"NOT an accuracy figure.  htransform returns energies ascending and "
        f"the restart stores them in DFT-band order, so QP band reordering "
        f"alone produces a large value here.  Compare the order-matched "
        f"number above.")
    # The min-sval (subspace overlap) does NOT see energy corruption: an
    # over-packed interp window keeps the ψ_c SPAN (min-sval healthy) while the
    # recovered conduction ENERGIES drift by ~eV (640c/nband=80: min-sval 0.86
    # but on-grid |Δε_c| ~955 meV — 10_lorrax_exciton_bands_80interp_8v8c).  So
    # the ENERGY gate is the authoritative interp-basis check, tightened here.
    if d_meV > 20.0:
        _LOGGER.warning(
            f"on-grid conduction ENERGY error {d_meV:.1f} meV ≫ the "
            f"~1-2 meV htransform floor.  Inspect the all-coarse transformed-"
            f"energy receipt and the [nodes] metric eps line; then reduce "
            f"nband toward the BSE window, or raise the node count (N_node "
            f">= 22 x fitted bands) if the metric eps is large.",
            extra=message(
                id="htransform_on_grid_energy_error",
                found=("on-grid conduction energy error", f"{d_meV:.1f} meV"),
                needs="about 1-2 meV, the htransform floor",
                fix="reduce nband toward the BSE window, or raise the node "
                    "count (N_node >= 22 x fitted bands)"))
    if not (d_eps < 0.05 and smin > 0.5):
        raise RuntimeError(
            f"GATE exb_htransform_on_grid: the htransform conduction cache is grossly "
            f"inconsistent with the stored grid (got: max|Δε_c| = {d_meV:.1f} meV, "
            f"min-sval = {smin:.3f}; want: max|Δε_c| < {0.05 * RY2EV * 1e3:.1f} meV "
            f"(0.05 Ry) and min-sval > 0.5).  Why: the interpolation basis is broken.  "
            f"Fix: check the all-coarse transformed-energy receipt and the [nodes] "
            f"metric eps line (historical window finding: "
            f"runs/MoS2/04_mos2_12x12_bands_2026-07-18/"
            f"10_lorrax_exciton_bands_80interp_8v8c).")
    return d_eps, smin


# ===========================================================================
# driver
# ===========================================================================
_PROBE_TICK = None      # instrument: set by an out-of-tree profiling probe


def settings_rows(args, *, source) -> tuple:
    """The exciton-band SETTINGS rows from the command line and the deck;
    ``source(*names)`` says where each came from."""
    from common.report_blocks import Setting
    from common.scientific_output import policy
    full_bse = bool(getattr(args, "full_bse", False))
    full_solver = str(getattr(args, "full_solver", "davidson"))
    is_dense = full_bse and full_solver == "dense"
    precond = str(getattr(args, "davidson_precond", "exact"))
    rows = [
        Setting("--vq-mode", str(args.vq_mode), source("--vq-mode"),
                "exchange V_Q of the finite-Q BSE (D_Q + V_Q - W); other "
                "choices interp, refit, ongrid"),
        Setting("full_bse", "true" if full_bse else "false",
                source("full_bse"),
                (f"full BSE at every Q, K = [[A(Q), B(Q)], [B(Q)^H, conj A(-Q)]]; "
                 f"{full_solver} solve"
                 + (f", instability: {args.full_instability}"
                    if full_solver == "davidson" else ""))
                if full_bse else "Tamm-Dancoff, the resonant block A(Q)"),
        Setting("--w-coarse-grid", str(args.w_coarse_grid) if args.w_coarse_grid
                else "none", source("--w-coarse-grid"),
                "W on a coarse grid, trigonometric densification" if args.w_coarse_grid
                else "W on the native BSE k grid"),
        (Setting("full_bse_solver", "dense", source("full_bse_solver"),
                 "dense structure-preserving eigh per Q; no Davidson iteration")
         if is_dense else
         Setting("solver", "sp_davidson" if full_bse else str(args.solver),
                 source("full_bse_solver") if full_bse else source("solver"),
                 f"{'structure-preserving ' if full_bse else ''}Davidson per Q, "
                 f"{precond} diagonal, residual below {float(args.davidson_tol_mev):g} meV")),
    ]
    if not is_dense:
        rows.append(Setting("solver_max_iter",
                            "auto" if args.max_iter is None else str(int(args.max_iter)),
                            source("solver_max_iter"), "iteration cap"))
    rows.append(Setting("eqp_corrections",
                        os.path.basename(str(args.eqp)) if args.eqp else "none",
                        source("eqp_corrections", "eqp_co_corrections"),
                        "quasiparticle corrections from this file" if args.eqp
                        else "DFT eigenvalues from the WFN"))
    if str(args.vq_mode) == "refit":
        rows.append(Setting(
            "--cert-grade", str(args.cert_grade), source("--cert-grade"),
            f"refit certificate gate {CERT_TOL_BY_GRADE[args.cert_grade]:g} meV"
            if args.cert_grade in CERT_TOL_BY_GRADE else
            "refit certificate: " + policy(args.cert_grade, tuple(CERT_TOL_BY_GRADE)),
        ))
    return tuple(rows)


def _settings_source(args):
    """``source(*names)``: ``deck`` for a deck key the deck names, ``cli`` for a given flag."""
    from common.production_report import ProductionReport
    deck = deck_source(getattr(args, "deck_named", frozenset()))

    def source(*names):
        if any(not n.startswith("--") for n in names):
            return deck(*names)
        return ProductionReport.flag_source(*names)
    return source


#: Deck key -> setting: the BSE keys this driver shares with bse.bse_jax
_EXB_KEYS_CACHE = None


def _exb_keys() -> dict:
    """Deck keys shared with ``bse.bse_jax`` (built lazily to keep import heavy-free)."""
    if "EXB_KEYS" in globals():
        return globals()["EXB_KEYS"]
    global _EXB_KEYS_CACHE
    if _EXB_KEYS_CACHE is None:
        from common.band_degeneracy import MODES
        _EXB_KEYS_CACHE = {
            "number_val_bands_fine": Key("n_val", "int"),
            "number_cond_bands_fine": Key("n_cond", "int"),
            "band_degeneracy": Key("band_degeneracy", choices=tuple(MODES)),
            "degeneracy_check_override": Key("degeneracy_check_override", "bool"),
            "degeneracy_tol_ry": Key("degeneracy_tol_ry", "float"),
            "number_eigenvalues": Key("n_eig", "int"),
            "solver": Key("solver", choices=("davidson",)),
            "davidson_tol_mev": Key("davidson_tol_mev", "float"),
            "solver_max_iter": Key("max_iter", "int"),
            "dipole_file": Key("dipole", "path"),
            # The Davidson's tuning keys, as bse.bse_jax reads them (both Davidsons).
            "davidson_precond": Key("davidson_precond", choices=("exact", "bare", "auto")),
            "davidson_olsen": Key("davidson_olsen", "bool"),
            "davidson_eps_shift": Key("davidson_eps_shift", "float"),
            "davidson_margin": Key("davidson_margin", "int"),
            "davidson_margin_tol_mev": Key("davidson_margin_tol_mev", "float"),
            "davidson_m_max": Key("davidson_m_max", "int"),
            # The full (non-Tamm-Dancoff) BSE at every Q, bse.bse_jax's three keys.
            "full_bse": Key("full_bse", "bool"),
            "full_bse_solver": Key("full_solver", choices=("dense", "davidson")),
            "full_bse_instability": Key("full_instability", choices=("refuse", "continue")),
        }
    return _EXB_KEYS_CACHE

#: Deck keys of ``bse.bse_jax`` that change the Hamiltonian and that this
#: driver cannot honour: named in a deck, they refuse (every other key the
#: driver does not read is left alone, ``bse_deck``).
EXB_UNSERVED_KEYS = {
    "qp_rotations_file": "the htransform's conduction states at k + Q are not rotated into the "
                         "QP basis",
    "highest_occupied_band": "the band split is the WFN's electron count",
}


def _settings_defaults():
    """The defaults of the settings :data:`EXB_KEYS` fills."""
    import argparse
    from common.band_degeneracy import DEFAULT_MODE, DEGENERACY_TOL_RY, MODES
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-cond", type=int, default=4)
    ap.add_argument("--band-degeneracy", choices=MODES, default=DEFAULT_MODE,
                    help="what to do when --n-val/--n-cond cut a degenerate "
                         "multiplet (Kramers pair under SOC+TRS, any irrep "
                         "of dimension > 1): 'strict' (the default since "
                         "2026-08-10) refuses, naming the counts that would "
                         "work; 'snap' widens the window OUTWARD to the "
                         "multiplet boundary and says so loudly; 'off' "
                         "proceeds on the cut multiplet.  Half a multiplet "
                         "breaks the exciton multiplets by an amount with no "
                         "convergence parameter (Si 12x12 SOC: eV-scale "
                         "off-grid), and a widened window is a different "
                         "calculation, so widening is something you ask for.")
    ap.add_argument("--degeneracy-tol-ry", type=float,
                    default=DEGENERACY_TOL_RY, dest="degeneracy_tol_ry",
                    help=f"'same multiplet' tolerance in Ry (default "
                         f"{DEGENERACY_TOL_RY:.4e} = 1 meV; the smallest "
                         f"between-pair boundary gap measured on the Si "
                         f"12x12 SOC deck was 5.9 meV)")
    ap.add_argument("--n-eig", type=int, default=6)
    ap.add_argument("--solver", choices=("davidson",), default="davidson",
                    help="per-Q lowest --n-eig solver: davidson, bse_solve's "
                         "exact-diagonal Davidson, stopped on the --davidson-tol-mev "
                         "residual (the only one since 2026-11-27)")
    ap.add_argument("--davidson-tol-mev", type=float, default=0.01,
                    help="every root's residual below this (meV)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="iteration cap: Davidson iterations (default "
                         "max(30, min(200, n_phys // 2)))")
    ap.add_argument("--eqp", type=str, default=None,
                    help="BGW-format eqp1.dat (the one LORRAX's GW writes): "
                         "run the whole BSE on QUASIPARTICLE energies instead "
                         "of DFT.  Both legs are corrected — the stored "
                         "valence/conduction eps from the restart AND the "
                         "htransform's enk_sigma, so the interpolated "
                         "eps_c(k+Q) is a QP band and the on-grid gate "
                         "compares QP against QP.")
    ap.add_argument("--dipole", default=None,
                    help="dipole.h5 for the mini-BZ head TENSOR (only read "
                         "when head_minibz_average is ON).  Default: "
                         "dipole.h5 beside the input file.  The head's "
                         "q-linear coefficient IS this dipole, which is why "
                         "the cell-averaged head needs no d(zeta)/dq.")
    ap.add_argument("--degeneracy-check-override", action="store_true")
    ap.add_argument("--davidson-precond", choices=("exact", "bare", "auto"), default="exact",
                    help="Davidson preconditioner diagonal (as bse.bse_jax)")
    ap.add_argument("--davidson-olsen", action="store_true",
                    help="Olsen correction in the Davidson preconditioner")
    ap.add_argument("--davidson-eps-shift", type=float, default=None,
                    help="Ry added to the preconditioner's denominators (default 1e-3)")
    ap.add_argument("--davidson-margin", type=int, default=8,
                    help="margin roots solved above number_eigenvalues")
    ap.add_argument("--davidson-margin-tol-mev", type=float, default=None,
                    help="residual at which a margin root locks (default: the tolerance)")
    ap.add_argument("--davidson-m-max", type=int, default=None,
                    help="Davidson basis capacity (default: the solver's)")
    ap.add_argument("--full-bse", action="store_true", dest="full_bse",
                    help="the full (non-Tamm-Dancoff) BSE at every Q: K z = omega Sigma z "
                         "with K = [[A(Q), B(Q)], [B(Q)^H, conj A(-Q)]]")
    ap.add_argument("--full-solver", choices=("dense", "davidson"), default="davidson",
                    dest="full_solver",
                    help="full_bse only: davidson (the default; structure-preserving Davidson, "
                         "unpaired form) or dense (the reference: assembled, at most 4096 "
                         "transitions per Q)")
    ap.add_argument("--full-instability", choices=("refuse", "continue"), default="refuse",
                    dest="full_instability",
                    help="full_bse_solver = davidson only: what a K that is not positive "
                         "definite does at a Q")
    return ap


def _check_full_bse_keys(settings, named) -> None:
    """The full-BSE keys against each other and the solver keys (as ``bse.bse_jax``)."""
    for key in ("full_bse_solver", "full_bse_instability"):
        if key in named and not settings.full_bse:
            raise DeckError(f"GATE exb_full_bse_key: `{key}` is read with `full_bse = true` only "
                            f"(got: `{key}` without it; want: `full_bse = true`, or drop "
                            f"`{key}`).  Why: the Tamm-Dancoff solve has no such option and "
                            "would run without it.")
    if not settings.full_bse:
        return
    if settings.full_solver == "dense":
        for key in ("full_bse_instability", "davidson_tol_mev", "solver_max_iter"):
            if key in named:
                raise DeckError(f"GATE exb_full_bse_key: `{key}` is not read by the dense "
                                f"full-BSE solve (got: `{key}` with full_bse_solver = dense; "
                                f"want: full_bse_solver = davidson, or drop `{key}`).  Why: "
                                "the dense solve has no iteration and refuses an indefinite "
                                "stability matrix.")


def _wfn_path_from_deck(input_file: str, params=None) -> str:
    """Resolve ``wfn_file`` beside ``input_file`` without importing ``bse_window`` (JAX)."""
    input_dir = os.path.dirname(os.path.abspath(input_file))
    raw = params if params is not None else deck_params(input_file)[0]
    wfn_file = str(raw.get("wfn_file", "WFN.h5") or "WFN.h5").strip()
    return wfn_file if os.path.isabs(wfn_file) else os.path.join(input_dir, wfn_file)


def _deck_settings_with_runtime(ap, args):
    """Start runtime after CLI parsing and before ``deck_settings`` opens HDF5."""
    _ensure_runtime()
    return deck_settings(ap, args)


def _detect_eqp_auto(input_file: str, params: dict, named: set) -> bool:
    """True when the deck uses automatic QP discovery (explicit ``auto``/``true`` or omitted in TOML ``[bse]``)."""
    if params.get("_toml_source"):
        try:
            from common.deck_toml import load_toml_deck
            raw = load_toml_deck(input_file)
            bse_tbl = raw.get("bse", {})
            exp_lower = {str(k).lower() for k in raw.get("expert", {})}
            if "eqp_corrections" in bse_tbl:
                val = bse_tbl["eqp_corrections"]
                return val is True or str(val).strip().lower() == "auto"
            if "bse" in raw and not (exp_lower & {"eqp_corrections", "eqp_co_corrections", "qp_rotations_file"}):
                return True
        except Exception:  # noqa: BLE001
            return False
        return False
    for key in ("eqp_corrections", "eqp_co_corrections"):
        if key in named:
            raw = str(params.get(key, "") or "").strip().lower()
            if raw in ("", "true", "yes", "on", "1", ".true.", "t"):
                return True
    return False


def deck_settings(ap, args):
    """``args`` with the deck's shared BSE keys filled in; a key it cannot use refuses."""
    settings_ap = _settings_defaults()
    try:
        params, named = deck_params(args.input)
        refuse_retired_keys(params, named)
        refuse_retired_solver(params, named)
        settings, named = read_settings(
            args.input, settings_ap.parse_args([]), _exb_keys(),
            required=("number_val_bands_fine", "number_cond_bands_fine"),
            params=params, named=named)
        from gw.gw_config import require_deck_keys
        require_deck_keys(named, "band_request", "centroids_file", error=DeckError)
        settings.eqp = eqp_file(params, named, args.input)
        settings.eqp_auto = _detect_eqp_auto(args.input, params, named)
        if settings.degeneracy_check_override:
            if "band_degeneracy" in named and settings.band_degeneracy != "off":
                raise DeckError("`degeneracy_check_override` is band_degeneracy = off; "
                                "the deck also sets band_degeneracy = "
                                f"{settings.band_degeneracy}")
            settings.band_degeneracy = "off"
        check_fine_grid_keys(params, named)
        kernel = spin_kernel(params, named, _wfn_path_from_deck(args.input, params))
        if not kernel["include_w"]:
            raise DeckError("bse.exciton_bands solves the screened BSE (D_Q + w V_Q - W): "
                            "drop local_fields")
        settings.exchange_channel = kernel["channel"]
        _check_full_bse_keys(settings, named)
        for key, why in EXB_UNSERVED_KEYS.items():
            if key in named and str(params.get(key, "") or "").strip().lower() not in _DECK_FALSE:
                raise DeckError(f"GATE exb_unserved_key: bse.exciton_bands cannot honour "
                                f"`{key}` (got: `{key} = {params[key]}`; want: the key absent).  "
                                f"Why: {why}, so the exciton bands would be those of another "
                                f"Hamiltonian than the deck states.  Fix: remove `{key}` for "
                                f"this driver.")
        if params.get("_toml_bse_qgrid") is not None and getattr(args, "w_coarse_grid", None) is None:
            args.w_coarse_grid = ",".join(str(x) for x in params["_toml_bse_qgrid"])
        if "kgrid_fine_shift" in named and any(
                float(x) for x in str(params["kgrid_fine_shift"]).replace(",", " ").split()):
            raise DeckError("bse.exciton_bands does not take a shifted fine grid yet: its "
                            "k + Q list is Γ-centred; remove kgrid_fine_shift")
        _has_kgrid_fine = bool(str(params.get("kgrid_fine", "") or "").strip())
        if _has_kgrid_fine and getattr(args, "w_coarse_grid", None):
            raise DeckError(
                "GATE exb_kgrid_fine_w_coarse_grid: bse.exciton_bands cannot combine "
                "`kgrid_fine` with `--w-coarse-grid` (got: both set; want: one or the "
                "other).  Why: `kgrid_fine` already densifies the coarse W tile directly "
                "into R-space in Stage 1 and drops `W_q`, leaving no fine `W_q` to "
                "sub-sample in Stage 4.  Fix: drop `--w-coarse-grid` or remove "
                "`kgrid_fine` from the deck.")
        if (_has_kgrid_fine and "head_minibz_average" in named
                and as_bool("head_minibz_average", params["head_minibz_average"])):
            raise DeckError(
                "GATE exb_kgrid_fine_head_minibz: bse.exciton_bands cannot combine "
                "`kgrid_fine` with `head_minibz_average = true` (got: both set; want: "
                "`head_minibz_average = false` under `kgrid_fine`).  Why: the tensor head "
                "reads `dipole.h5` on the coarse WFN k-grid and cannot supply fine-grid "
                "dipoles for `kgrid_fine`.  Fix: disable `head_minibz_average` or drop "
                "`kgrid_fine` from the deck.")
    except DeckError as exc:
        ap.error(str(exc))
    for key, value in vars(settings).items():
        setattr(args, key, value)
    args.deck_named = frozenset(named)
    return settings_ap


def build_parser():
    """The driver's argparse parser, built where a test can reach it — so a
    flag's default is observable without running a full solve."""
    import argparse
    ap = argparse.ArgumentParser(allow_abbrev=False,
        description="Exciton bandstructure E_S(Q) along a K_POINTS crystal_b path")
    ap.add_argument("-i", "--input", required=True,
                    help="Input deck (lorrax.in TOML with [bse] qpath or legacy [cohsex] K_POINTS)")
    ap.add_argument("--q-per-segment", type=int, default=16,
                    dest="q_per_segment",
                    help="MINIMUM number of Q the driver puts on each "
                         "K_POINTS crystal_b segment (default 16).  It is a "
                         "FLOOR on the deck's own per-segment counts, not an "
                         "override: a segment the deck asks for MORE points "
                         "on keeps its own count, and '--q-per-segment 1' is "
                         "the identity, which is the only way to get the "
                         "deck's counts verbatim.  The default exists "
                         "because E_S(Q) along a high-symmetry path is a "
                         "BANDSTRUCTURE: the decks in tree carried counts of "
                         "1 and 2, which drew Γ-X-W-L-Γ-Σ with eight "
                         "diagonalisations and straight lines between them.  "
                         "Each extra Q is one more row of the SAME compiled "
                         "solve scan (no extra compile), so density is "
                         "cheap; it is the htransform ψ_c(k+Q) cache that "
                         "grows linearly, and that is what to watch on a "
                         "densified (kgrid_fine) bundle.")
    ap.add_argument("--vq-mode", choices=("interp", "refit", "ongrid"),
                    default="interp",
                    help="arbitrary-Q exchange tile route: 'interp' (default; "
                         "F-scheme + b26p interpolation, 2D slab only), 'refit' "
                         "(per-Q ISDF zeta refit against the producer Coulomb "
                         "service; works in 3D bulk and 2D), or 'ongrid' (exact "
                         "stored V_qmunu tiles at on-grid Q only)")
    ap.add_argument("--refit-window", choices=("zeta", "bse"), default="zeta",
                    help="which band window the per-Q exchange REFIT fits "
                         "zeta' on.  'zeta' (default, unchanged): the "
                         "producer's own zeta-fit window, so the refit "
                         "reproduces the stored V_qmunu tiles and is "
                         "certified BY that tile null. A wide producer window "
                         "also enlarges the nodal fit (N_node scales with the "
                         "fitted bands); inspect its [nodes] metric line.  "
                         "'bse': fit zeta' on the DECK's window (the BSE "
                         "window plus its conduction guards).  The exchange "
                         "only ever contracts BSE-window pairs, so that "
                         "window carries every pair density the kernel asks "
                         "for -- but zeta' is NOT the producer's zeta, the "
                         "stored tiles will NOT come back, and the "
                         "certification moves up to the CONTRACTED object: "
                         "on-grid BSE eigenvalues through the refit route "
                         "against the same eigenvalues through the stored "
                         "tiles, at "
                         f"{REFIT_CERT_TOL_MEV:g} meV.")
    ap.add_argument("--refit-guard-bands", type=int, default=None,
                    metavar="N",
                    help="guard bands the refit's htransform (fH) window "
                         "carries ABOVE the window zeta' is fitted on "
                         "(default 4; vq_interp.REFIT_N_GUARD_DEFAULT).  THE "
                         "TWO-WINDOW CONTRACT: f(eps) is identically zero for "
                         "eps >= max_k eps of fH's OWN top band, so pinning "
                         "the two windows together asks compute_wfns_fi for "
                         "exactly the bands fH cannot represent -- the top "
                         "band vanishes at the k that defines the shift and a "
                         "whole shoulder below it carries ~1%% of fH's "
                         "weight, so eigh returns arbitrary null-space "
                         "directions there (measured: on-grid tile null 1.267 "
                         "with zero guards, against a 5.0e-02 bracket).  The "
                         "guards move that shoulder onto bands nobody reads; "
                         "zeta' is still fitted on the producer's window "
                         "exactly.  Costs Galerkin capacity "
                         "(n_mu*n_s >= nk*(nb_zeta+N)) and needs the WFN to "
                         "carry the bands.  0 is the CONTROL VARIANT and must fail "
                         "the tile null.")
    ap.add_argument("--cert-grade", choices=tuple(CERT_TOL_BY_GRADE),
                    default="reference",
                    help="which NAMED tolerance the --refit-window=bse "
                         "contracted certification is held to.  'reference' "
                         f"(default, unchanged): {REFIT_CERT_TOL_MEV:g} meV, "
                         "the gate a published NUMBER has to clear.  "
                         "'visualization': "
                         f"{CERT_TOL_VISUALIZATION_MEV:g} meV, for a "
                         "deliverable that is a PICTURE — an exciton band "
                         "structure whose features live at tens of meV — on "
                         "a route whose own floor is ~0.9 meV.  The "
                         "certification still RUNS and still REFUSES above "
                         "the grade it was given; on a pass the grade and "
                         "the certified number are stamped into the "
                         "provenance line, the .dat header and the .png.  "
                         "These two are the whole surface: both are module "
                         "constants (CERT_TOL_BY_GRADE) and there is no flag, "
                         "env var or deck key that produces a third number.")
    ap.add_argument("--refit-r-chunk", type=int, default=2048,
                    help="r-grid chunk of the refit Z build (vq_interp."
                         "refit_prepare); the per-chunk pair-density temp "
                         "is (nk, nb, nb, r_chunk) c128 — shrink on dense "
                         "k-grids (e.g. 512 at 12x12) to fit device memory")
    ap.add_argument("--a-band", type=int, default=None,
                    help="htransform window-RELATIVE band index whose "
                         "bandwidth sets the f-transform width a = 4*BW "
                         "(bandstructure.htransform._f_params_from_energies). "
                         "Default (None) matches the standard SP driver: a "
                         "from the top band of the full window.  Set this to a "
                         "low-bandwidth conduction band only if the selected "
                         "conduction caches land in the f'->0 compression zone "
                         "(a large default a from a dispersive top guard band "
                         "can collapse off-grid eps_c(k+Q) by eV).")
    ap.add_argument("--alpha", type=float, default=0.30,  # matches vq_interp.ALPHA
                    help="Ewald range-separation parameter alpha (bohr^-1, "
                         "default 0.30) used by --vq-mode=interp to split "
                         "short-range and long-range exchange")
    ap.add_argument("--eps-tik", type=float, default=1e-4,  # matches vq_interp.EPS_TIK
                    help="Tikhonov regularization parameter (default 1e-4) for "
                         "the --vq-mode=interp F-scheme least-squares fit")
    ap.add_argument("--px", type=int, default=None,
                    help="mesh rows; default = the run's square startup mesh")
    ap.add_argument("--py", type=int, default=None,
                    help="mesh columns; must equal --px, and px*py must be "
                         "the job's device count")
    ap.add_argument("--out-prefix", type=str, default="exciton_bands",
                    help="output filename prefix for <prefix>.dat, "
                         "<prefix>_continuum.dat, <prefix>.png, and default "
                         "report <prefix>.out (default: exciton_bands)")
    ap.add_argument("--no-plot", action="store_true", default=False,
                    help="skip matplotlib .png plot generation (still writes .dat)")
    ap.add_argument(
        "--report-file", type=str, default=None,
        help="human-readable report (default: <out-prefix>.out)")
    ap.add_argument("--w-coarse-grid", type=str, default=None,
                    help="NX,NY,NZ — sample the screened W on this COARSE BZ "
                         "sub-grid (a divisor of the WFN/BSE grid), then "
                         "embed W_R per centroid pair (Wigner-Seitz) on the "
                         "fine grid (trig interpolation) for the direct term.  Enables cheap "
                         "coarse-W + fine exciton sampling.  Default (unset) "
                         "keeps the native fine W byte-identical.")
    return ap


def _w_tile_gauge(wfn, centroids_path, keep_idx, n_rmu, restart_file, log):
    """``(r_mu, geometry)`` of the W tile, built once per ``--w-coarse-grid`` run.

    ``r_mu`` is ``bse_densify.w_tile_centroid_frac`` (the centroid file read and its receipt
    checked once); the body embedding and both head attachments take it, so the head's phase
    ``e^{−2πi q·r_μ}`` and the body's per-pair images sit on one μ axis.  ``geometry`` is the one
    ``CoulombGeometry`` that ``S_fine`` is built on and whose ``bvec`` the attachments get.
    """
    from vcoul import CoulombGeometry
    from .bse_densify import w_tile_centroid_frac
    return (w_tile_centroid_frac(wfn, centroids_path, keep_idx, int(n_rmu),
                                 restart_file=restart_file, log_fn=log),
            CoulombGeometry.from_wfn(wfn))


def _record_htransform_receipts(key: str, rank_records=(), quality_records=(), *,
                                coarse_grid=None, coarse_shift=(0.0, 0.0, 0.0),
                                target: tuple[str, str] | None = None,
                                elapsed_s: float | None = None) -> None:
    """Record H-transform receipts to DEBUG sidecar and emit the shared BSE H-transform card."""
    _load_deps()
    from common.scientific_output import (htransform_quality_lines,
                                          spectral_compression_lines)
    from .report_lines import emit_bse_htransform_card
    for receipt in rank_records:
        _LOGGER.debug("htransform spectral compression", extra=record(
            f"{key}.spectral_compression", lines=spectral_compression_lines(receipt)))
    for receipt in quality_records:
        _LOGGER.debug("htransform interpolation quality", extra=record(
            f"{key}.quality", lines=htransform_quality_lines(receipt)))
    emit_bse_htransform_card(
        coarse_grid=coarse_grid,
        coarse_shift=coarse_shift,
        target=target,
        rank_records=rank_records,
        quality_records=quality_records,
        elapsed_s=elapsed_s,
    )


#: Declarative TIMING table for ``RunSession`` (times & cross-rank peaks via ``common.timing``).
_EXB_STAGES = (
    ("read inputs & restart", "exb.load_bse"),
    ("H-transform psi_c(k+Q)", "exb.htransform"),
    ("exchange V(Q)", "exb.exchange"),
    ("direct W_R & solver setup", "exb.direct_kernel"),
    ("Q-path eigensolve", "exb.solve"),
    ("outputs", "exb.outputs"),
)


_EXB_TIMER_SECTIONS = {
    "load_bse": ("exb.load_bse",),
    "htransform_setup": ("exb.htransform",),
    "htransform_psi_cQ": ("exb.htransform",),
    "gamma_gate": ("exb.htransform",),
    "vq_prepare": ("exb.exchange",),
    "refit_prepare_and_null": ("exb.exchange",),
    "vq_eval": ("exb.exchange",),
    "w_r_and_build": ("exb.direct_kernel",),
    "solve_scan_cold": ("exb.solve",),
    "outputs": ("exb.outputs",),
}


_EXB_TIMER_LABELS = {
    "imports_and_runtime": "runtime + imports",
    "load_bse": "read inputs & restart",
    "htransform_setup": "H-transform Galerkin setup",
    "htransform_psi_cQ": "H-transform psi_c(k+Q)",
    "vq_prepare": "exchange V(Q) setup",
    "refit_prepare_and_null": "exchange V(Q) refit setup",
    "vq_eval": "exchange V(Q) eval",
    "w_r_and_build": "direct W_R & solver setup",
    "solve_scan_cold": "Q-path Davidson solve",
    "outputs": "outputs",
}


def _exb_timing_rows(timers: dict[str, float]) -> tuple:
    """Map driver-local timer entries onto 3-tuples ``(label, sec, peak_bytes)`` via ``common.timing``."""
    from common import timing
    from runtime.run_session import _record_peak
    peak_by_sec: dict[str, float] = {}
    for rec in timing.records():
        val = _record_peak(rec)
        if val is not None:
            name = str(rec["name"])
            prev = peak_by_sec.get(name)
            peak_by_sec[name] = val if prev is None else max(prev, val)
    rows = []
    for label, sec in timers.items():
        sec_names = _EXB_TIMER_SECTIONS.get(label, (label,))
        peaks = [peak_by_sec[s] for s in sec_names if s in peak_by_sec]
        disp = _EXB_TIMER_LABELS.get(label, label)
        rows.append((disp, float(sec), max(peaks) if peaks else None))
    return tuple(rows)


def _emit_exb_intro(report, args, params, wfn, sym, wfn_name: str, restart_file: str,
                    fine_plan, qpath_summary: str, n_q_path: int,
                    *, zeta_path: str | None = None) -> None:
    """Emit INPUT FLAGS, METHOD, PARAMETERS, ELECTRONIC STRUCTURE, MEMORY PLAN, SYMMETRY."""
    from bandstructure import fh_interp as ht
    from common.memory_plan import build_exciton_bands_memory_plan, device_memory_limits

    deck_mem_gb = float(params.get("memory_per_device_gb") or 0.0)
    from common.gpu_utils import resolve_device_budget_gb
    resolve_device_budget_gb(deck_mem_gb)
    _mesh_pw = getattr(getattr(report, "runtime", None), "mesh", None)
    if _mesh_pw is not None:
        _prewarm_exb_kgrid(
            _mesh_pw,
            wfn.kgrid,
            kgrid_fine=params.get("kgrid_fine"),
            ns=int(getattr(wfn, "nspinor", 1) or 1),
            n_val=int(args.n_val) if getattr(args, "n_val", None) is not None else None,
            n_cond=int(args.n_cond) if getattr(args, "n_cond", None) is not None else None,
            tda=not bool(getattr(args, "full_bse", False)),
            include_grid=True,
            include_outer_decode=True,
        )
    from common.input_preflight import InputFileSpec, validate_input_files
    from common.report_blocks import symmetry_inline_text

    verbose = bool(report._verbose()) if callable(getattr(report, "_verbose", None)) else False
    if verbose:
        report.flags(deck_flag_rows(args.input))
    report.heading("Method")
    report.emit_lines(kv_block_lines(exb_method_rows(args, qpath_summary=qpath_summary)))
    report.parameters(exb_parameter_rows(
        args, source=_settings_source(args), compact=not verbose,
        qpath_summary=qpath_summary, kgrid_fine=params.get("kgrid_fine"),
    ))
    _in_dir = os.path.dirname(os.path.abspath(args.input))
    _grid = tuple(int(v) for v in wfn.kgrid)
    _nb_wfn = int(np.asarray(wfn.energies).shape[-1])
    _min_b = int(getattr(wfn, "nelec", 0) or 0) + int(args.n_cond)
    _specs: list[InputFileSpec] = [
        InputFileSpec("input deck", args.input, kind="deck", required=True),
        InputFileSpec("wavefunctions", str(wfn_name), kind="wfn", required=True,
                      note=f"{_grid[0]}x{_grid[1]}x{_grid[2]} ({int(sym.nk_red)} IBZ), {_nb_wfn} bands"),
        InputFileSpec("GW/BSE restart", str(restart_file), kind="restart", required=True),
    ]
    _cent_raw = params.get("centroids_file")
    if _cent_raw:
        _cent_p = _cent_raw if os.path.isabs(str(_cent_raw)) else os.path.join(_in_dir, str(_cent_raw))
        _specs.append(InputFileSpec("ISDF centroids", _cent_p, kind="centroids", required=True))
    _zeta_p = str(zeta_path) if zeta_path else ""
    if _zeta_p:
        _specs.append(InputFileSpec("ISDF zeta", _zeta_p, kind="zeta", required=False))
    if getattr(args, "eqp", None):
        _specs.append(InputFileSpec("QP corrections", str(args.eqp), kind="eqp", required=True,
                                    min_bands=_min_b, expected_nk=int(sym.nk_tot)))
    if getattr(args, "dipole", None):
        from .bse_deck import resolve_dipole_path
        _dip_p, _ = resolve_dipole_path(_in_dir, getattr(args, "dipole", None))
        _specs.append(InputFileSpec("dipole matrix elements", str(_dip_p), kind="dipole",
                                    required=True, min_bands=_min_b,
                                    expected_nk=int(sym.nk_tot),
                                    expected_nspinor=int(getattr(wfn, "nspinor", 1) or 1)))
    report.input_files_card(validate_input_files(_specs, strict=True, stage="exb.input_preflight"))
    report.electronic_structure(
        wfn=wfn, sym=sym, source_name=os.path.basename(str(wfn_name)),
        sys_dim=params.get("sys_dim"), include_time_reversal=False,
        extra_rows=(("symmetries", symmetry_inline_text(sym)),),
    )
    budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(report.runtime)
    nk_co = int(sym.nk_tot)
    nk_bse = nk_co
    kgrid_fine = params.get("kgrid_fine")
    if kgrid_fine:
        try:
            parts = [int(x) for x in str(kgrid_fine).replace(",", " ").split()[:3]]
            if len(parts) == 3:
                nk_bse = parts[0] * parts[1] * parts[2]
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("kgrid_fine estimate parse skipped: %s", exc)
    from .bse_io import estimate_restart_n_mu
    n_mu_est = estimate_restart_n_mu(
        params, args, restart_file=restart_file,
        mesh=getattr(report.runtime, "mesh", None),
    )
    m_max_est = int(getattr(args, "davidson_m_max", None) or max(10 * int(args.n_eig), 60))
    plan = build_exciton_bands_memory_plan(
        nk_bse=nk_bse, nk_coarse=nk_co, n_val=int(args.n_val), n_cond=int(args.n_cond),
        n_mu=n_mu_est, nspinor=int(getattr(wfn, "nspinor", 1) or 1),
        n_q_path=int(n_q_path), vq_mode=str(args.vq_mode),
        tda=not bool(getattr(args, "full_bse", False)),
        n_roots=int(args.n_eig), max_subspace=m_max_est,
        mesh_shape=mesh_shape, budget_bytes=budget_b, limit_bytes=limit_b,
        total_bytes=total_b, backend=backend,
    )
    report.memory_plan(plan)
    report.environment(wfn=wfn, lines=(
        f"Restart tensors: {abs_path(restart_file)}",
        "Transition data: distributed band and centroid blocks on X x Y",
        "Galerkin basis: orbit-closed points (up to 1.25 x 22 x fitted bands); "
        "quadrature metric + Loewdin; no rank search",
        f"Fine-k eigensolve: top block (fitted bands + "
        f"{ht.TOP_BLOCK_PAD}) by subspace iteration; operand layout "
        f"{fine_plan.requested} -> {fine_plan.backend}",
        f"Batched LA schedule: {fine_plan.requested_batched_route} -> "
        f"{fine_plan.batched_route}",
        "LA alternatives : native JAX; cuSOLVERMp on GPU; "
        "ScaLAPACK on CPU. Batched LA is a schedule, not a backend",
    ))


def _exb_hermiticity_text(args) -> str:
    """Accurate solver-verification text for exciton-band RESULTS."""
    full_bse = bool(getattr(args, "full_bse", False))
    if full_bse and str(getattr(args, "full_solver", "davidson")) == "dense":
        return "dense structure-preserving eigh per Q (no iterative residual)"
    precond = str(getattr(args, "davidson_precond", "exact"))
    kind = "structure-preserving Davidson" if full_bse else f"Davidson ({precond} diagonal)"
    return f"{kind} per Q (every Q residual < {float(args.davidson_tol_mev):g} meV)"


def _build_exb_file_rows(args, *, restart_file: str, wfn_name: str,
                         centroids_path: str, head_mbz: bool,
                         zeta_path: str | None) -> list[tuple[str, str, str]]:
    """Build OUTPUT FILES rows, omitting .png on --no-plot and including zeta when read."""
    rows: list[tuple[str, str, str]] = [
        ("exciton bands", "written", os.path.abspath(args.out_prefix + ".dat")),
        ("QP continuum", "written", os.path.abspath(args.out_prefix + "_continuum.dat")),
    ]
    if not args.no_plot:
        rows.append(("exciton plot", "written", os.path.abspath(args.out_prefix + ".png")))
    rows.extend([
        ("GW/BSE restart", "read", restart_file),
        ("wavefunctions", "read", wfn_name),
        ("centroid coordinates", "read", centroids_path),
    ])
    if zeta_path:
        rows.append(("ISDF zeta", "read", zeta_path))
    if args.eqp:
        rows.append(("QP corrections", "read", args.eqp))
    if head_mbz:
        from .bse_deck import resolve_dipole_path
        dipole_path, _ = resolve_dipole_path(
            os.path.dirname(os.path.abspath(args.input)), args.dipole,
        )
        rows.append(("dipole head tensor", "read", dipole_path))
    rows.append(("input deck", "read", args.input))
    return rows


_exciton_stage_rows = _exb_timing_rows


def _enter_exb_wfn(stack, ht_mod, wfn_name: str, *, mesh_xy):
    """Open ``WfnLoader`` + symmetry context and register collective close on ``stack``."""
    from .bse_window import refuse_metallic_bse_wfn
    wfn, sym = ht_mod.setup_wfn_and_sym(wfn_name, mesh_xy=mesh_xy)
    stack.enter_context(wfn)
    refuse_metallic_bse_wfn(wfn, where="exciton_bands")
    return wfn, sym


def _log_cert_stamp(args, cert_rows, cert_worst, *, log):
    """Emit the refit certification stamp on rank 0 only (avoids per-rank version/git probes)."""
    _load_deps()
    if int(jax.process_index()) == 0:
        log(f"  [certificate] LORRAX {lorrax_version()}: "
            f"{cert_grade_stamp(args.cert_grade, cert_worst)}; "
            f"refit window={args.refit_window}, {len(cert_rows)} on-grid "
            f"certification Q, out-prefix {args.out_prefix}")


def _write_exb_outputs_tx(*, args, solver, nQ, nQ_path, n_val, n_cond, nkx, nky, nkz,
                          pure_refit, rst, zx_fit, cert_rows, cert_worst, node_idx,
                          node_labels, evs_path, x_path, Qpath, route, _continuum_ev):
    """Write ``<out_prefix>.dat``, ``_continuum.dat``, and optional ``.png`` under ``rank0_transaction``."""
    from common.collectives import rank0_transaction

    def _write():
        labels = [(lbl or "") for lbl in node_labels]
        dat = args.out_prefix + ".dat"
        with open(dat, "w", encoding="utf8") as fh:
            mode_tag = (
                f"full BSE ({args.full_solver})"
                if getattr(args, "full_bse", False) else "TDA"
            )
            fh.write(
                lorrax_dat_header(
                    "exciton-bands",
                    f"{mode_tag} | {n_val}v x {n_cond}c | {nkx}x{nky}x{nkz} | vq={args.vq_mode}",
                )
                + "\n"
            )
            fh.write(_dat_title(args, solver, nQ))
            fh.write(provenance_header())
            fh.write(f"# input: {os.path.abspath(args.input)}\n")
            fh.write(f"# window: n_val={n_val} n_cond={n_cond}; n_eig={args.n_eig}; "
                     f"kgrid {nkx}x{nky}x{nkz}; vq_mode={args.vq_mode}\n")
            if pure_refit:
                fh.write(f"# refit: window={args.refit_window}"
                         + (f" (zeta' re-fitted on absolute bands "
                            f"[{rst['window_abs'][0]}, {rst['window_abs'][1]})"
                            f", Galerkin bound nk*nb="
                            f"{zx_fit['nk'] * zx_fit['nb']})"
                            if args.refit_window == "bse" else
                            " (producer's zeta-fit window)") + "\n")
                fh.write(f"# refit-fh-window: absolute bands "
                         f"[{rst['window_abs_fh'][0]}, "
                         f"{rst['window_abs_fh'][1]}) = zeta window + "
                         f"{rst['n_guard']} guard band(s); Galerkin residual "
                         f"{rst['galerkin_rel']:.3e} (fH) / "
                         f"{rst['galerkin_rel_zeta']:.3e} (zeta window)\n")
            if cert_rows:
                fh.write(f"# refit-cert: {cert_grade_stamp(args.cert_grade, cert_worst)}"
                         f", contracted on-grid gate (refit route vs stored "
                         f"V_qmunu route) over {len(cert_rows)} Q\n")
                if args.cert_grade != "reference":
                    fh.write(f"# refit-cert-grade: VISUALIZATION GRADE — "
                             f"certified only to "
                             f"{CERT_TOL_VISUALIZATION_MEV:g} meV, which is "
                             f"the tolerance for READING THIS AS A PICTURE "
                             f"(features at tens of meV).  These levels are "
                             f"NOT reference numbers; the "
                             f"{REFIT_CERT_TOL_MEV:g} meV reference grade is "
                             f"the default and is what a quoted eigenvalue "
                             f"needs.\n")
                for iQ, tile, dmax in cert_rows:
                    fh.write(f"#   Q#{iQ} tile {tile}: "
                             f"max|dE_S| = {dmax:.5f} meV\n")
            fh.write("# conventions: |v k, c k+Q>; exchange tile at wrap(+Q) "
                     "keeps G=0 at finite Q (energy_loss); Gamma uses the "
                     "production q=0 head-body tile; energies in eV\n")
            fh.write(f"# nodes: {' '.join(f'{int(i)}:{l}' for i, l in zip(node_idx, labels))}\n")
            fh.write("# mode: the route that produced the row's exchange tile (interp, "
                     "refit or ongrid); gamma = Q at a reciprocal-lattice point, "
                     "the production q=0 tile\n")
            fh.write("# iQ  s_path  Qx  Qy  Qz  mode  E_1..E_neig (eV)\n")
            for line in _dat_rows(evs_path, x_path, Qpath, path_routes(Qpath, route)):
                fh.write(line + "\n")
        np.savetxt(
            args.out_prefix + "_continuum.dat",
            np.column_stack((np.arange(nQ), x_path, Qpath, _continuum_ev)),
            fmt=("%4d", "%.9f", "%.9f", "%.9f", "%.9f", "%.9f"),
            header=(lorrax_dat_header(
                        "exciton-bands",
                        f"continuum | {n_val}v x {n_cond}c | {nkx}x{nky}x{nkz}",
                        comment="",
                    )
                    + "\nIndependent-particle QP continuum before the W-head kernel shift\n"
                    + provenance_header().strip("# \n")
                    + "\niQ s_path Qx Qy Qz Econt_eV"))
        _LOGGER.debug(f"Wrote {dat} and {args.out_prefix}_continuum.dat")
        emit_file_written(
            os.path.basename(dat),
            os.path.abspath(dat),
            size_bytes=os.path.getsize(dat) if os.path.exists(dat) else None,
            dims=f"{int(nQ_path)} Q x {int(args.n_eig)} levels (+ continuum)",
        )
        if not args.no_plot:
            plt = _get_pyplot()
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            for b in range(args.n_eig):
                ax.plot(x_path, evs_path[:nQ_path, b] * RY2EV, lw=1.2, color="C0",
                        alpha=0.9, label=args.vq_mode if b == 0 else None)
            ticks = x_path[np.asarray(node_idx, dtype=int)]
            for xpos in ticks:
                ax.axvline(xpos, color="k", lw=0.6, alpha=0.3)
            ax.set_xticks(ticks, labels)
            ax.set_xlim(x_path[0], x_path[-1])
            ax.set_ylabel("$E_S(Q)$ (eV)")
            ax.set_title("Exciton bandstructure (full BSE)" if getattr(args, "full_bse", False)
                         else "Exciton bandstructure (TDA)")
            ax.legend(loc="best", fontsize="small")
            fig.subplots_adjust(
                left=0.13, right=0.97, top=0.91,
                bottom=0.18 if cert_worst is not None else 0.12,
            )
            if cert_worst is not None:
                fig.text(0.01, 0.012,
                         cert_grade_stamp(args.cert_grade, cert_worst),
                         fontsize=6.5, color="#5A5A5A", ha="left", va="bottom")
            png = args.out_prefix + ".png"
            fig.savefig(png, dpi=180)
            plt.close(fig)
            _LOGGER.debug(f"Wrote {png}")
            emit_file_written(
                os.path.basename(png),
                os.path.abspath(png),
                size_bytes=os.path.getsize(png) if os.path.exists(png) else None,
                dims="180 dpi figure",
            )
        else:
            _LOGGER.debug("Skipped plot (--no-plot)")

    rank0_transaction(
        args.out_prefix + ".dat",
        stage="exciton_bands.outputs",
        write=_write,
    )


def _is_downfolded_restart(restart_file: str) -> bool:
    """Return True when ``restart_file`` carries downfold provenance."""
    from file_io import read_downfold_provenance
    return read_downfold_provenance(restart_file) is not None


def _pop_coarse_w_q(data: dict):
    """Pop ``data['W_q']`` for ``--w-coarse-grid``, refusing densified bundles with no ``W_q``."""
    W_q, data["W_q"] = data["W_q"], None
    if W_q is None:
        raise ValueError(
            "GATE exb_kgrid_fine_w_coarse_grid: `--w-coarse-grid` requires "
            "a native-grid `W_q` tile, which is absent after `kgrid_fine` "
            "densification; drop `--w-coarse-grid` or `kgrid_fine`.")
    return W_q


def _build_checked_head_dipole_operand(args, data, nk, nc_pad, nv_pad, n_val, n_cond,
                                       *, mesh_xy, log=log.debug):
    """Build tensor-head dipoles for ``head_minibz_average``, refusing densified bundles."""
    if bool(data.get("densified", False)):
        raise ValueError(
            "GATE exb_kgrid_fine_head_minibz: `head_minibz_average = true` "
            "cannot be combined with a `kgrid_fine`-densified bundle because "
            "`dipole.h5` is on the coarse WFN k-grid.")
    return build_head_dipole_operand(
        args, nk, nc_pad, nv_pad, n_val, n_cond, mesh_xy=mesh_xy, log=log)


def _maybe_real_w_r_guarded(W_R, data: dict, mesh_xy):
    """Promote ``W_R`` to float64 when real-verified and room permits, freeing the old complex buffer."""
    if not (isinstance(W_R, jax.Array) and not isinstance(W_R, jax.core.Tracer)
            and jnp.dtype(W_R.dtype) == jnp.dtype(jnp.complex128)):
        return W_R
    from .bse_stack_matvec import _agreed_w_room_limit
    from common.gpu_utils import device_budget_bytes
    _w_local_b = int(W_R.nbytes) // max(int(mesh_xy.size), 1)
    if (_w_local_b // 2) > _agreed_w_room_limit(device_budget_bytes()):
        return W_R
    _w_eff = maybe_real_w_r(W_R, mesh_xy)
    if _w_eff is W_R:
        return W_R
    _w_old = W_R
    if data.get("W_R") is _w_old:
        data["W_R"] = _w_eff
    if _w_old is not data.get("W_q"):
        try:
            if not _w_old.is_deleted():
                _w_old.delete()
        except Exception as exc:
            from common.log import get_logger as _get_logger
            _get_logger(__name__).debug("exciton_bands: ignored W_R delete error: %s", exc)
    return _w_eff


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    report_path = os.path.abspath(
        args.report_file if args.report_file else args.out_prefix + ".out")
    timers: dict[str, float] = {}
    with _open_session(report_path, timers) as run, \
            StageSequence(6) as stages, \
            contextlib.ExitStack() as _res_stack:
        # A function-local import: gw_config parses decks, and this module is
        # imported by things that do not.
        from gw.gw_config import (
            read_lorrax_input,
            resolve_band_request,
        )
        report = run.report
        log = _LOGGER.debug          # helper chatter: forensic detail
        report.begin(input_file=args.input)
        report.devices(mesh_role="BSE transition axes c x v")
        # ---- Stage timing -----------------------------------------------------
        # DELIBERATELY a driver-local two-column table (``name  seconds``) and NOT
        # ``common.timing.report``: eight live campaign harnesses parse this table
        # with ``grep htransform_psi_cQ | awk '{print $2}'``, and the collector's
        # table puts COUNT in column 2.  Switching formats would leave every one of
        # them reading a small integer as a wall time and reporting it as green —
        # the void-instrument failure mode this campaign has already paid for nine
        # times.  What IS fixed here is completeness: every phase between
        # ``t_wall`` and the report now has a row, and the table closes with an
        # explicit ``(untimed)`` residual so it always sums to TOTAL.  A reader can
        # therefore tell "this accounting is complete" from "43% of the wall is
        # somewhere else" without doing arithmetic — which is exactly what went
        # wrong when job 7882533's 4633 s read as two phases and ~2000 s of
        # mystery (the mystery was ``solve_scan_cold``, a fully-executed pass that
        # WAS in the table; the reader summed the wrong two rows).
        t_wall = time.time()

        def tick(name, t0):
            timers[name] = timers.get(name, 0.0) + (time.time() - t0)
            if _PROBE_TICK is not None:                       # instrument:
                _PROBE_TICK(name, timers[name])               # instrument:

        # Work done BEFORE main(): this module's ``initialize_communicator_stack()`` and every import
        # under it.  75.0 s to first output on a cold Frontera node vs 2.1 s warm
        # (job 7881949), and previously outside the table's clock entirely, so the
        # printed TOTAL could be a minute short of the job's own wall.
        from common.timing import process_elapsed_s as _proc_elapsed
        _pre_main = _proc_elapsed()
        if _pre_main is not None:
            timers["imports_and_runtime"] = _pre_main
            t_wall -= _pre_main
        t_prologue = time.time()
        # Parse deck settings & WFN spin header INSIDE RunSession/prologue so
        # HDF5 open latency is billed to input-read/prologue rather than
        # imports_and_runtime.
        check_solver_flags(deck_settings(ap, args), args)

        # Rank-0 I/O guard.  In a multi-node run (one process per GPU) the file
        # writes (.dat / .png) and progress prints must run on process 0 ONLY —
        # otherwise 16 processes race on the same paths.  Non-I/O host numpy (Q
        # path / k-roll construction, the per-Q mini-BZ head QMC) runs redundantly
        # on every process; it is deterministic, so all processes agree and the
        # sharded solve consumes identical operands.  ``log`` is the DEBUG line of
        # the module logger; it is also threaded into the heavy helpers as
        # ``log_fn`` (every rank's own log carries its lines).
        _rank0 = jax.process_index() == 0

        # Omitted --px/--py = the run's canonical square mesh (RUNTIME.mesh by
        # identity, not a twin), not 1x1; a given shape must BE that mesh.  The
        # log line below then states the mesh in use, because args.px/args.py
        # carry the resolved shape rather than the request.
        mesh_xy = create_mesh_xy_from_flags(args.px, args.py)
        args.px, args.py = tuple(int(n) for n in mesh_xy.devices.shape)
        log(f"[dist] jax.device_count()={jax.device_count()} "
            f"process_count()={jax.process_count()} "
            f"local_device_count()={jax.local_device_count()}; "
            f"mesh_xy.shape={dict(mesh_xy.shape)} (px={args.px}, py={args.py})")

        # ── Q path from the ONE K_POINTS crystal_b machinery ─────────────────
        from bandstructure import fh_interp as ht
        from bandstructure.bse_setup import (compute_wfns_fi,
                                             resolve_conduction_window)

        params = read_lorrax_input(args.input)
        if not params.get("kpoints_crystal_b"):
            raise ValueError(f"{args.input} has no K_POINTS crystal_b block — "
                             "the exciton Q path comes from it (same format as "
                             "the htransform bandstructure driver)")
        # Sampling density BEFORE the path is generated: a floor on the deck's
        # per-segment counts, default 16, so the default output is a
        # bandstructure rather than a line drawing between corners.  See
        # apply_q_per_segment for why this is a floor and not an override.
        apply_q_per_segment(params, args.q_per_segment, log=log)

        # Resolve and print the numerical environment before either htransform
        # Galerkin setup can emit progress.  The Galerkin basis has no rank search;
        # the only eigensolver plan here is the fine-k plan executed downstream.
        _wfn_name = str(params["wfn_file"])
        if not os.path.isabs(_wfn_name):
            _wfn_name = os.path.join(
                os.path.dirname(os.path.abspath(args.input)), _wfn_name)
        wfn, sym = _enter_exb_wfn(_res_stack, ht, _wfn_name, mesh_xy=mesh_xy)
        # The deck's Sigma window: number_bands_protected resolves as in gw.
        resolve_band_request(params, wfn, log)
        from distrib_la import plan as _linalg_plan
        _fine_plan = _linalg_plan("eigh", mesh_xy, backend="auto", n=None, batched_route="auto")
        restart_file = _find_restart_file(args.input)
        zeta_path = require_zeta_for_interp(restart_file, args.vq_mode, wfn.kgrid)
        kpath_frac, x_path, node_idx, node_labels, _gp = ht.initialize_kpath(wfn, params)
        Qpath = np.asarray(kpath_frac, dtype=np.float64)
        nQ_path = Qpath.shape[0]
        _emit_exb_intro(
            report, args, params, wfn, sym, _wfn_name, restart_file, _fine_plan,
            qpath_label_string(node_labels, nQ_path), nQ_path,
            zeta_path=zeta_path,
        )

        # Everything above — the startup call, jax.distributed, mesh creation and its
        # MPI clique warm-up, the input parse — is the driver prologue.  Named
        # rather than left in the residual: at P=16 ``jax.distributed`` init alone
        # measured 43.8 s, and on a cold node the software stack boots off Lustre
        # for 75 s (job 7881949).  Neither is physics and neither had a row.
        tick("prologue", t_prologue)

        # ── load the Q-independent BSE data (production loader) ──────────────
        stages.begin(1, "BSE window from the restart", name="exb.load_bse")
        t0 = time.time()
        _bse_grid_rank_records = []
        _bse_grid_quality_records = []
        data = load_bse_data_from_restart_sharded(
            restart_file, n_val=args.n_val, n_cond=args.n_cond,
            mesh_xy=mesh_xy, input_file=args.input, eqp_file=args.eqp, inject_head=True,
            q0_head="diagonal",       # operands via bse_head.head_shifted_eps_c
            # ``refit`` NEEDS the stored exchange tensor as much as ``ongrid``
            # does, and for a stricter reason: ongrid CONSUMES it, refit is
            # CERTIFIED AGAINST it — the tile null under --refit-window=zeta, the
            # contracted on-grid eigenvalue gate under =bse.  Both read
            # ``V_q_full`` (or, after a kgrid_fine densification, the coarse tiles
            # the densifier parks in ``V_q_coarse``, which is that same array), so
            # a refit run that did not ask for it reached its own gate and refused
            # itself for the bundle "carrying none" — measured, job 56612363 step
            # .60, the first time the refit ever got that far.
            load_v_qirr=(args.vq_mode in ("ongrid", "refit")),
            sym=sym,
            degeneracy_mode=args.band_degeneracy,
            degeneracy_tol_ry=args.degeneracy_tol_ry,
            htransform_a_band=args.a_band,
            htransform_rank_record_fn=_bse_grid_rank_records.append,
            htransform_quality_record_fn=_bse_grid_quality_records.append)
        nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
        nk = nkx * nky * nkz
        n_val, n_cond = int(data["n_val"]), int(data["n_cond"])
        nv_pad, nc_pad = int(data["n_val_pad"]), int(data["n_cond_pad"])
        n_rmu, n_rmu_pad = int(data["n_rmu"]), int(data["n_rmu_pad"])
        # ── QP energies (eqp_corrections): both legs of the pair basis move together.
        # The stored leg is re-sliced here; the interpolated leg takes the
        # same ``enk_qp_full`` right after ``initialize_wfns`` below.
        enk_qp_full = None
        if args.eqp:
            enk_qp_full = apply_eqp_to_bse_window(
                data, restart_file, args.eqp, args.input,
                mesh_shape=mesh_xy.devices.shape, mesh_xy=mesh_xy,
                degeneracy_mode=args.band_degeneracy,
                degeneracy_tol_ry=args.degeneracy_tol_ry, log=log)
        require_valence_pad_guard(data)
        tick("load_bse", t0)
        _record_htransform_receipts("exciton_bands.bse_grid_htransform",
                                    _bse_grid_rank_records,
                                    _bse_grid_quality_records)
        stage_row("band window", f"{n_val} valence x {n_cond} conduction bands "
                                 + (f"[widened from {int(args.n_val)}v x {int(args.n_cond)}c for multiplet closure] "
                                    if (args.n_val is not None and args.n_cond is not None
                                        and (n_val != int(args.n_val) or n_cond != int(args.n_cond))) else "")
                                 + f"on {nkx} x {nky} x {nkz} k; degeneracy "
                                 f"{args.band_degeneracy}, tolerance "
                                 f"{float(args.degeneracy_tol_ry) * RY2EV * 1.0e3:.3f} meV"
                                 + ("; QP energies from " + os.path.basename(str(args.eqp))
                                    if args.eqp else ""))
        stages.result(f"psi, W and V on {n_rmu} centroids, {nkx} x {nky} x {nkz} k")

        # Densify/eqp already check this join on their dominating paths.
        if "V_q_coarse" not in data and not args.eqp:
            from file_io.qp_wfn import refuse_conflicting_qp_state_sources
            from .bse_window import _parse_wfn_path
            refuse_conflicting_qp_state_sources(
                wfn_path=_parse_wfn_path(args.input),
                state_artifact_path=restart_file,
                where="exciton_bands restart/htransform state")

        # ── which ISDF basis the htransform fits in ──────────────────────────
        stages.begin(2, "Exciton-path htransform", name="exb.htransform")
        # BEFORE initialize_wfns, because that call is the one that reads the
        # centroid table.  On a plain bundle this returns the deck's own path
        # and ``None``, and the program below is unchanged; on a downfolded one
        # it returns the PARENT's table and the column slice back to this
        # bundle's basis.  See resolve_isdf_basis for why those are different
        # questions and why the deck alone cannot answer the second.
        centroids_path, keep_idx, centroids_frac_dedup, fft_grid_dedup = (
            _resolve_isdf_and_dedup_centroids(
                restart_file, params, args.input, n_rmu_bundle=n_rmu, wfn=wfn, log=log))
        params["centroids_file"] = centroids_path

        # ── htransform setup + Q path (with early Q-star dedup + on-grid bypass) ─
        t0 = time.time()
        nQ = nQ_path
        kgrid_bse = np.array([nkx, nky, nkz], dtype=np.int64)
        (Qpath_u, nQ_u, q_star_u, q_star_inv, V_ongrid, kgrid_vq, vq_src,
         dedup_kgrids) = _prepare_qpath_star_dedup(
            Qpath, data, sym, kgrid_bse=kgrid_bse,
            w_coarse_grid=args.w_coarse_grid, log=log,
            centroids_frac=centroids_frac_dedup, fft_grid=fft_grid_dedup)
        _star_reduced = nQ_u < nQ_path
        log(f"Q path: {nQ_path} path points ({nQ_u} star-inequivalent), "
            f"ticks at {list(map(int, node_idx))} labels {node_labels}")
        meta = None
        _bypass = _ongrid_bypass_stacks(
            args, wfn, data, Qpath_u, x_path, node_idx, node_labels,
            mesh_xy=mesh_xy, nkx=nkx, nky=nky, nkz=nkz, n_val=n_val, n_cond=n_cond,
            nv_pad=nv_pad, nc_pad=nc_pad, n_rmu=n_rmu, centroids_path=centroids_path,
            keep_idx=keep_idx, t_setup0=t0, tick=tick, stage_row=stage_row, stages=stages, log=log,
            Qpath_full=Qpath)
        if _bypass is not None:
            psi_cQ_X, psi_cQ_Y, eps_cQ, partner, continuum_ry_u = _bypass
        else:
            _path_rank_records = []
            wfn, sym, meta, _mesh, basis, enk_sigma = ht.initialize_wfns(
                args.input, params, log, mesh_xy=mesh_xy, centroid_subset_idx=keep_idx,
                wfn_sym=(wfn, sym), rank_record_fn=_path_rank_records.append, basis_path="auto",
                k_storage="ibz",
                decouple_galerkin_nodes=_is_downfolded_restart(restart_file))
            ctilde, B_at_mu = basis.ctilde, basis.basis_at_nodes
            if enk_qp_full is not None:
                _b0, _b1 = int(wfn.nelec) - int(params["nval"]), int(wfn.nelec) + int(params["ncond"])
                enk_sigma = jnp.asarray(enk_qp_full[:, _b0:_b1].T)
                log(f"  [eqp] htransform enk_sigma <- QP bands [{_b0},{_b1})")
            tick("htransform_setup", t0)
            if len(_path_rank_records) != 1:
                raise RuntimeError(
                    f"exciton_bands htransform returned {len(_path_rank_records)} spectral receipts; expected one")
            stage_row(
                "Q path",
                f"{qpath_label_string(node_labels, nQ_path)}"
                + (f" ({nQ_u} star-unique)" if _star_reduced else ""),
            )
            t0 = time.time()
            nb_window, nval_in = int(ctilde.shape[1]), int(params["nval"])
            b_min, b_max, n_guard = resolve_conduction_window(
                enk_sigma, nb_window=nb_window, nval_in=nval_in, n_cond=n_cond,
                tol_ry=args.degeneracy_tol_ry, mode=args.band_degeneracy, input_file=args.input, log_fn=log)
            _nelec = int(wfn.nelec)
            stage_row(
                "window",
                f"BSE {band_range(_nelec - n_val, _nelec)}v x {band_range(_nelec, _nelec + n_cond)}c "
                f"({int(n_cond * n_val * nk)} trans/Q), fit {band_range(_nelec - nval_in, _nelec - nval_in + nb_window)} "
                f"({int(n_guard)} guard), {int(n_rmu)} interp pts",
            )
            k_frac = np.stack(np.meshgrid(np.arange(nkx) / nkx, np.arange(nky) / nky,
                                          np.arange(nkz) / nkz, indexing="ij"), axis=-1).reshape(-1, 3)
            q_list, _q_inv = _dedup_path_q_list(Qpath_u, k_frac)
            _path_quality_records = []
            bundle = compute_wfns_fi(
                ctilde=ctilde, B_at_mu=B_at_mu, enk_sigma=enk_sigma,
                kgrid_co=(int(meta.nkx), int(meta.nky), int(meta.nkz)),
                band_window_fi=_htransform_window(args, nval_in, n_val, b_min, b_max),
                mesh_xy=mesh_xy, q_list=q_list, a_band_index=args.a_band,
                batch_size=int(params.get("wfn_fi_q_chunk", 0)),
                log_fn=log,
                htransform_quality_record_fn=_path_quality_records.append, n_mu_out=n_rmu_pad)
            if len(_path_quality_records) != 1:
                raise RuntimeError(
                    f"exciton_bands htransform returned {len(_path_quality_records)} interpolation-quality receipts; expected one")
            _record_htransform_receipts(
                "exciton_bands.path_htransform",
                rank_records=_path_rank_records,
                quality_records=_path_quality_records,
                coarse_grid=(int(meta.nkx), int(meta.nky), int(meta.nkz)),
                coarse_shift=tuple(float(x) for x in getattr(wfn, "shift", (0.0, 0.0, 0.0))),
                target=("Q-path", qpath_label_string(node_labels, nQ_path)),
                elapsed_s=time.time() - t0,
            )
            psi_cQ_X, psi_cQ_Y, eps_cQ, partner = _path_stacks(
                args, bundle, data, nQ_u, nk, n_rmu, mesh_xy, q_inv=_q_inv)
            continuum_ry_u = _continuum_threshold_ry(eps_cQ, data["eps_v"], n_val=n_val, n_cond=n_cond)
            del bundle, ctilde, B_at_mu, enk_sigma
            tick("htransform_psi_cQ", t0)
            iGamma = [i for i in range(nQ_u) if np.linalg.norm(Qpath_u[i] - np.round(Qpath_u[i])) < 1e-9]
            if iGamma:
                t0 = time.time()
                gate_htransform_vs_stored(psi_cQ_X[iGamma[0]], eps_cQ[iGamma[0]], data, mesh_xy, log=log)
                tick("gamma_gate", t0)
            stages.result(f"psi_c(k+Q), eps_c(k+Q) of {n_cond} conduction bands at {nQ_u} unique Q ({nQ_path} path) x {nk} k")
        continuum_ry = (_take_axis0_sharded(continuum_ry_u, q_star_inv)
                        if _star_reduced else continuum_ry_u)
        stages.begin(3, "Exchange kernel V_Q", name="exb.exchange")

        # ── V_Q tiles ─ ONE shared arbitrary-Q model build.  The kgrid_fine
        #    coarse→fine general init (bse_io) calls the SAME
        #    ``vq_interp.build_vq_evaluator`` — there is a single exchange-interp
        #    orchestration, not one here and one there. ─────────────────────────
        t0 = time.time()
        # Q ON the coarse BZ grid needs NO exchange model at all: the production
        # tile V_qmunu[wrap(+Q)] IS the answer, and the driver already uses exactly
        # that at the one on-grid point it always has (Γ, below).  ``--vq-mode
        # ongrid`` extends that existing special case to every on-grid Q — no
        # interpolation error, no b26p stencil, no ζ.  It also makes the exciton
        # bandstructure runnable without reading ζ.  Pure refit is also
        # compatible with IBZ-only ζ: it reads metadata/provenance, then rebuilds
        # ζ(Q) from the canonical full-BZ WFN source.  Cost of ongrid: the full
        # (μ, ν, nkx, nky, nkz) exchange tensor alongside W_q.
        ongrid = (args.vq_mode == "ongrid")
        # ``refit`` used to refuse ("not wired") and to be unusable anyway: its
        # kernel was the slab one.  Since 2026-08-10 it is the exact arbitrary-Q
        # exchange on a bulk deck — the ONLY one, because the interpolation model
        # is slab-only — and it is what a dense Q path on a 3-D crystal runs.
        pure_refit = (args.vq_mode == "refit")
        if args.refit_window == "bse" and not pure_refit:
            raise SystemExit(
                f"exciton_bands: --refit-window=bse only means anything under "
                f"--vq-mode=refit, and this run is --vq-mode={args.vq_mode}: in "
                f"ongrid/interp no refit runs at all.")
        if ongrid:
            if V_ongrid is None:
                raise SystemExit(
                    "--vq-mode=ongrid needs the stored exchange tensor V_qmunu and "
                    "this bundle carries none.")
            frac = Qpath * kgrid_vq[None, :]
            off = np.max(np.abs(frac - np.round(frac)))
            if off > 1e-6:
                raise SystemExit(
                    f"--vq-mode=ongrid needs every Q on the "
                    f"{kgrid_vq[0]}x{kgrid_vq[1]}x{kgrid_vq[2]} EXCHANGE-TILE grid "
                    f"({vq_src}); the path is off by {off:.3e} grid units.  On a "
                    f"kgrid_fine-densified bundle that grid is the COARSE restart "
                    f"grid, not the fine BSE grid "
                    f"({nkx}x{nky}x{nkz}): densifying moves the k-SUM, it does not "
                    f"create exchange tiles at new q.  Use a K_POINTS block whose "
                    f"segments land on the coarse grid, or --vq-mode=interp (which "
                    f"needs FULL-BZ ζ storage and an exchange model valid for this "
                    f"cell).\n"
                    f"  CHECK --q-per-segment FIRST if this deck used to run: it "
                    f"floors every segment at {args.q_per_segment} points by "
                    f"default (2026-08-10 — E_S(Q) on a path is a bandstructure), "
                    f"and a floor above ~2 puts most Q off any coarse grid.  "
                    f"--q-per-segment 1 restores the deck's own counts exactly; "
                    f"the dense path is what needs the full-BZ ζ.")
            log(f"  exchange: EXACT on-grid tiles V_qmunu[wrap(+Q)] "
                f"({nQ_u} unique Q of {nQ_path} path, all on the "
                f"{kgrid_vq[0]}x{kgrid_vq[1]}x{kgrid_vq[2]} grid = {vq_src}) "
                f"— no interpolation")
            head_mbz = False
            zx = prep = eval_vq = pinvF = coeffs_packed = None
        else:
            # Per-Q mini-BZ head cell-averaging: the deck's ``head_minibz_average``
            # key (default off = point value).
            head_mbz = bool(params.get("head_minibz_average", False))
            log(f"  arbitrary-Q head: {'mini-BZ cell average' if head_mbz else 'point value'} "
                f"(head_minibz_average={head_mbz})")
            if pure_refit:
                # NO interpolation model is built at all.  The b26p long-range fit
                # is the slab-only half of vq_interp; the refit path fits ζ at the
                # target Q from the htransform ψ and contracts it with the
                # producer's own Coulomb entry point.  So this branch loads ζ and stops.
                zx = vq_interp.read_vq_payload(restart_file, zeta_path or None,
                                                mesh=mesh_xy, log_fn=log, input_file=args.input,
                                                require_slab=False,
                                                require_full_bz_zeta=False,
                                                include_interactions=False)
                prep = eval_vq = pinvF = coeffs_packed = None
                if head_mbz:
                    raise SystemExit(
                        "exciton_bands: head_minibz_average needs the "
                        "interpolation model's long-range pieces (minibz_head_vlr "
                        "reads prep), which --vq-mode=refit does not build.  The "
                        "refit keeps the full v(Q+G) including G=0 at every Q, "
                        "which is the pointwise head this key would replace.")
            else:
                vqm = vq_interp.build_vq_evaluator(
                    restart_file, mesh_xy, n_rmu_pad, zeta_file=(zeta_path or None),
                    input_file=args.input, alpha=args.alpha,
                    eps_tik=args.eps_tik,
                    head_minibz_average=head_mbz, log_fn=log)
                zx, prep = vqm.zx, vqm.prep
                eval_vq, pinvF, coeffs_packed = (vqm.eval_vq, vqm.pinvF,
                                                 vqm.coeffs_packed)
        tick("vq_prepare", t0)
        stage_row("exchange", (
            f"exact stored tiles at {nQ_u} unique ({nQ_path} path) on-grid Q points" if ongrid else
            "per-Q ISDF refit with the producer Coulomb service" if pure_refit else
            "arbitrary-Q interpolation with exact stored Γ tile"))
        stage_row("exchange head", (
            "mini-BZ cell-averaged tensor" if head_mbz else
            "point value (stored Γ head-body tile at Γ)"))

        # ── the per-Q refit state + ITS GATE, before any tile is used ─────────
        rst, zx_fit = None, zx
        cert_idx_u: list[int] = []
        cert_idx: list[int] = []
        if pure_refit:
            t0 = time.time()
            rst = vq_interp.refit_prepare(args.input, mesh_xy, zx,
                                          r_chunk=args.refit_r_chunk, log_fn=log,
                                          policy=zx.get("policy"),
                                          keep_idx=keep_idx,
                                          window_mode=args.refit_window,
                                          degeneracy_mode=args.band_degeneracy,
                                          degeneracy_tol_ry=args.degeneracy_tol_ry,
                                          n_guard=args.refit_guard_bands)
            zx_fit = rst["zx_fit"]
            if V_ongrid is None:
                raise SystemExit(
                    "exciton_bands: --vq-mode=refit certifies itself against the "
                    "stored V_qmunu at on-grid q and this bundle carries none, so "
                    "there is nothing to check the off-grid tiles against.  Load a "
                    "bundle with the exchange tensor, or use --vq-mode=ongrid.")
            if args.refit_window == "zeta":
                _frac = Qpath_u * kgrid_vq[None, :]
                _on = (np.max(np.abs(_frac - np.round(_frac)), axis=1) < 1e-6)
                _seen, _qlist = set(), []
                for _i in np.nonzero(_on)[0]:
                    _key = tuple(int(v) for v in
                                 (np.round(exchange_tile_momentum(Qpath_u[_i]) * kgrid_vq).astype(int)
                                  % kgrid_vq))
                    if _key not in _seen:
                        _seen.add(_key)
                        _qlist.append(_key)
                _kg = np.asarray(kgrid_vq, dtype=int)
                _idx = np.stack(np.meshgrid(*[np.arange(k) for k in _kg],
                                            indexing="ij"), axis=-1).reshape(-1, 3)
                _far = np.argsort(-np.sum(np.minimum(_idx, _kg[None, :] - _idx)**2,
                                          axis=1))
                for _j in [0] + [int(v) for v in _far[:3]]:
                    _key = tuple(int(v) for v in _idx[_j])
                    if _key not in _seen:
                        _seen.add(_key)
                        _qlist.append(_key)
                log(f"  [refit-null] tile null over {len(_qlist)} coarse q: every "
                    f"distinct on-grid tile of the {nQ_u}-unique-Q path, plus the "
                    f"function's own default sample (Γ and the three q furthest "
                    f"from it).  The path's small-|Q| tiles are the ones the "
                    f"default sample cannot reach and the ones 1/|Q|² amplifies.")
                vq_interp.refit_ongrid_null(zx_fit, rst, V_ongrid, kgrid_vq,
                                            mesh_xy, log_fn=log, q_list=_qlist)
            frac = Qpath_u * kgrid_vq[None, :]
            on_grid = (np.max(np.abs(frac - np.round(frac)), axis=1) < 1e-6)
            finite = (np.linalg.norm(Qpath_u - np.round(Qpath_u), axis=1)
                      >= 1e-9)
            cert_idx_u = [int(i) for i in np.nonzero(on_grid & finite)[0]]
            seen, uniq = set(), []
            for i in cert_idx_u:
                key = tuple(np.round(exchange_tile_momentum(Qpath_u[i]) * kgrid_vq).astype(int)
                            % kgrid_vq)
                if key not in seen:
                    seen.add(key)
                    uniq.append(i)
            cert_idx_u = uniq
            cert_idx = [int(q_star_u[i]) for i in cert_idx_u]
            if not cert_idx_u and args.refit_window == "bse":
                raise SystemExit(
                    f"exciton_bands --refit-window=bse: not one of the "
                    f"{nQ_path} path Q is a FINITE point of the "
                    f"{kgrid_vq[0]}x{kgrid_vq[1]}x{kgrid_vq[2]} exchange-tile "
                    f"grid, so there is nowhere the refit route and the "
                    f"producer's stored tiles can be compared and nothing "
                    f"certifies this run.  A windowed ζ' cannot be checked "
                    f"tile-by-tile (it is a different ζ), so the contracted "
                    f"gate is the only one, and it needs at least one shared "
                    f"Q.  Use a K_POINTS path whose corners are on the coarse "
                    f"grid — the standard Γ–X–W–L–Γ–Σ corners all are — or "
                    f"run --refit-window=zeta on a bundle whose parent basis "
                    f"spans nk·nb_ζ.")
            if not cert_idx_u:
                log(f"  [refit-cert] none of the {nQ_path} path Q is a finite "
                    f"point of the "
                    f"{kgrid_vq[0]}x{kgrid_vq[1]}x{kgrid_vq[2]} exchange-tile "
                    f"grid, so the CONTRACTED certification has nowhere to stand "
                    f"on this path.  The tile null above is this run's "
                    f"certification; the .dat will carry no ``# refit-cert:`` "
                    f"line and the figure no meV stamp.")
            else:
                log("  [refit-cert] "
                    + ("BSE-window ζ': the tile null does NOT apply (ζ' ≠ ζ).  "
                       "Certifying the CONTRACTED object instead"
                       if args.refit_window == "bse" else
                       "ζ-fit-window ζ': the tile null above certifies the TILES; "
                       "this ADDITIONALLY certifies the CONTRACTED object, in the "
                       "meV the curve is published in")
                    + f" at {len(cert_idx)} on-grid path Q "
                    f"{[int(i) for i in cert_idx]} — each solved twice, once "
                    f"through the refit exchange and once through the stored "
                    f"V_qmunu tile, in the same scan.  Gate: "
                    f"{CERT_TOL_BY_GRADE[args.cert_grade]:g} meV on every "
                    f"eigenvalue ({CERT_GRADE_LABEL[args.cert_grade]}"
                    + ("" if args.cert_grade == "reference" else
                       f", selected with --cert-grade={args.cert_grade}; the "
                       f"curve this run writes is a PICTURE and its levels are "
                       f"not reference numbers") + ").")
            tick("refit_prepare_and_null", t0)

        t0 = time.time()
        # V_Q at every unique solve row.  Row order, fixed by exchange_tiles:
        #   [0, nQ_u)                                 unique star representatives
        #   [nQ_u, nQ_u + n_cert)                     certification twins, stored
        #                                             tile at cert_idx_u[j]
        route = "ongrid" if ongrid else "refit" if pure_refit else "interp"
        V_stack, M_stack, head_scalars, n_eval_calls = _build_exchange_tiles(
            Qpath_u, route=route,
            mesh_xy=mesh_xy, V_q0=data["V_q0"], V_ongrid=V_ongrid,
            kgrid_vq=kgrid_vq, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
            refit=(zx_fit, rst) if pure_refit else None,
            interp=(None if ongrid or pure_refit else
                    (zx, prep, eval_vq, pinvF, coeffs_packed)),
            head_mbz=head_mbz, alpha=args.alpha, cert_idx=cert_idx_u,
            log_fn=log)
        # Stage 3 has built V_stack; V_ongrid and stored full/wedge V_q_* are dead
        # for Stages 4-6. Pop & explicitly release unaliased buffers before Stage 4
        # allocates W_R and the Davidson subspace (frees 16-64 GB/rank at scale).
        _release_dead_exchange_arrays(data, V_ongrid, keep=(V_stack,))
        V_ongrid = None
        if pure_refit:
            log(f"  exchange: per-Q ζ REFIT at all {n_eval_calls} finite unique Q "
                f"(compute-don't-interpolate; Γ keeps the production q=0 tile), "
                + ("certified against the stored V_qmunu by the on-grid tile null "
                   "above" if args.refit_window == "zeta" else
                   f"ζ' on bands {rst['window_abs']}; certification is the "
                   f"contracted eigenvalue gate after the scan"))
        n_cert, n_solve = len(cert_idx_u), nQ_u + len(cert_idx_u)
        for iQ, hv, trM in head_scalars[:4]:
            log(f"  [head-tensor] Q#{iQ}: <v_LR>_mBZ = {hv:.6f}, "
                f"tr M_ab = {trM * RY2EV:.6e} eV/bohr^2")
        if len(head_scalars) > 4:
            log(f"  [head-tensor] ... {len(head_scalars)} Q in total")
        tick("vq_eval", t0)
        stages.result(f"V_Q tiles at {nQ_u} unique Q ({nQ_path} path)" + (
            f" (+{n_cert} certification twins)" if n_cert else ""))

        if cert_idx_u:
            psi_cQ_X, psi_cQ_Y, eps_cQ = _take_rows(
                list(range(nQ_u)) + list(cert_idx_u), psi_cQ_X, psi_cQ_Y, eps_cQ, partner)
        # All htransform & vq_interp stages have finished; drop cached WS node
        # tables before Stage 4 allocates W_R and the Q-scan Davidson subspace.
        ht.clear_node_tables()

        # ── W_R once (the k-convolution router's k-minor factory), then the single-compile scan ──
        stages.begin(4, "Direct kernel W_R and the Q-scan solver",
                     name="exb.direct_kernel")
        stage_row("direct W", (
            f"sampled on {args.w_coarse_grid}; densified to "
            f"{nkx} x {nky} x {nkz}" if args.w_coarse_grid else
            f"native {nkx} x {nky} x {nkz} grid"))
        t0 = time.time()
        sh = make_bse_shardings(mesh_xy)
        # On the two SAME-SHAPE paths this is ``bse_davidson_helpers.payload_w_r``,
        # the one transform of every BSE eigensolve: W_q is DONATED and the
        # caller-side reference dropped, so W_R takes W_q's buffer and no second
        # tile lives through the band scan (56.25 MiB/rank on the Si 4x4x4 deck,
        # 404 MB/rank at mu=10015 / P=64, 4.1 GB/rank at mu=32k;
        # FFT_DONATION_AUDIT.md 2.3).
        # The ``--w-coarse-grid`` path below is DELIBERATELY not donated: it
        # sub-samples W_q to a coarse sub-grid first, so the densifier's operand
        # is a different array of a different shape and donation is declined
        # anyway.  It also still needs ``data["W_q"]`` to build that sub-grid,
        # which is why the reference is dropped per-branch and not once up here.
        W_q0 = _precond_w_q0(args, data, log=log)
        if args.w_coarse_grid is None:
            W_R = payload_w_r(data, mesh_xy, sh)      # native fine W
        else:
            cg = tuple(int(s) for s in args.w_coarse_grid.split(","))
            if len(cg) != 3:
                raise ValueError("--w-coarse-grid expects NX,NY,NZ")
            if cg == (nkx, nky, nkz):
                W_R = payload_w_r(data, mesh_xy, sh)  # equal grids: the native transform
            else:
                # Coarse-W → fine direct term.  Sub-sample the fine W_q onto the
                # coarse BZ sub-grid (same ISDF μ-basis; q=0 head-tile preserved),
                # then the ONE sharded densifier (bse_io.make_w_densifier: shard_map
                # ifft to the coarse R-lattice + jitted per-pair WS embedding = trig
                # interpolation, (μ,ν) sharding preserved throughout — no eager pad
                # + device_put re-shard).  The convolution then runs on the fine
                # grid with the fine (nkx,nky,nkz) solver — cheap coarse W, fine
                # excitons.
                #
                # srlr, the only model (as on the kgrid_fine path): the long-range
                # part of W (head and, in a slab, its G_z channels) is a model
                # fitted on the coarse sub-grid, subtracted there before the trig
                # interpolant and added back at every fine q (``_srlr_terms``,
                # fed the restart's native-grid W0_lr decimated to the sub-grid).
                # Γ is on both grids and stays exact; its screened head is the
                # loader's exact diagonal ``data["q0_head_ry"]``, not on W_q.
                from .bse_densify import _srlr_terms, densify_w_srlr
                w_head_mode = resolve_w_head_densify(None, params)
                W_q = _pop_coarse_w_q(data)
                r_mu, _geom = _w_tile_gauge(
                    wfn, centroids_path, keep_idx, n_rmu, restart_file, log)
                A_c, D_c, A_f, D_f = _srlr_terms(
                    restart_file, wfn, sym, meta, params, coarse_grid=cg,
                    fine_grid=(nkx, nky, nkz), n_rmu=n_rmu,
                    n_rmu_pad=int(W_q.shape[0]), mesh_xy=mesh_xy,
                    input_file=args.input, centroid_frac=r_mu,
                    lr_grid=(nkx, nky, nkz), log_fn=log,
                    downfolded=(keep_idx is not None))
                W_q, n_mu_w = decimate_W_q_to_subgrid(W_q, cg), int(W_q.shape[0])
                W_R = densify_w_srlr(
                    W_q, A_c, D_c, A_f, D_f,
                    mesh_xy=mesh_xy, w_spec=sh.W.spec,
                    fine_grid=(nkx, nky, nkz),
                    embedding=w_pair_embedding(cg, wfn, r_mu, n_mu_w, meta.sys_dim),
                    output="R",
                    real_output=bool(data.get("w_r_static_real", False)))
                # Queued reads own their inputs; the Q sweep needs only W_R.
                del W_q, A_c, D_c, A_f, D_f
                log(f"[coarse-W] W sampled on {cg[0]}x{cg[1]}x{cg[2]} sub-grid of "
                    f"{nkx}x{nky}x{nkz}, embedded per centroid pair directly in R "
                    f"(output='R', zero fine FFT round-trip) [w_head_densify={w_head_mode}]")
        W_R = _maybe_real_w_r_guarded(W_R, data, mesh_xy)
        # ── the tensor head's transition-side operand: conj(d) on the BSE window ──
        # Q-INDEPENDENT.  d is the q→0 coefficient of the pair amplitude
        # (LT_HEAD_PROBLEM.md §6.1), so it belongs to the k-point transition, and
        # only the cell moment M_ab carries Q.  Transition-sharded on sh.M
        # (P(None, 'x', 'y', None)) to match X and M with zero replication.
        head_args = ()
        if head_mbz:
            D_head = _build_checked_head_dipole_operand(
                args, data, nk, nc_pad, nv_pad, n_val, n_cond, mesh_xy=mesh_xy, log=log)
            head_args = (
                D_head if isinstance(D_head, jax.Array)
                else device_put_process_local(np.asarray(D_head), sh.M),
                device_put_process_local(np.asarray(M_stack, dtype=np.float64),
                                         NamedSharding(mesh_xy, P())))
        solver = _band_solver(args, mesh_xy, nkx, nky, nkz, nc_pad, nv_pad,
                              n_cond, n_val, W_q0,
                              cert_rows=tuple(cert_idx_u) + tuple(range(nQ_u, nQ_u + n_cert)),
                              Qpath=Qpath_u, sym=sym,
                              kgrids=tuple(dedup_kgrids), head_mbz=head_mbz,
                              centroids_frac=centroids_frac_dedup, fft_grid=fft_grid_dedup,
                              w_r=W_R, ns=int(data["psi_c_X"].shape[2]))
        tick("w_r_and_build", t0)
        stages.result(f"W_R on {nkx} x {nky} x {nkz}; "
                      + (f"full BSE, {args.full_solver} solver, " if partner is not None else
                         "Davidson solver, ")
                      + f"{int(args.n_eig)} levels per Q")
        stages.begin(5, "Q-path eigensolve", name="exb.solve")
        t_c0 = time.time()
        # Exact q=0 direct head: <c k+Q|c' k+Q><v k|v' k> = δδ, so it is the
        # transition-diagonal constant on every Q (bse_head.head_shifted_eps_c).
        eps_cQ = head_shifted_eps_c(eps_cQ, data)
        evs_dev, _ = solver(psi_cQ_X, psi_cQ_Y, eps_cQ, V_stack,
                                    data["psi_v_X"], data["psi_v_Y"],
                                    data["eps_v"], W_R, *head_args,
                                    **({} if partner is None else {"partner": partner}))
        _expand_solver_stability(solver, q_star_inv, nQ_u, nQ_path)
        _log_stability(solver, nQ_path, log)
        # THE ONLY HOST FETCH LEFT IN THIS DRIVER, and it issues no collective:
        # ``evs_dev`` is the per-Q Davidson roots table, replicated across the
        # mesh, so it takes the service's replicated arm (a local buffer read).
        # See ``_gather_host``.  Logged so the run proves it.
        log(f"[dist] evs sharding={evs_dev.sharding}, "
            f"fully_addressable={evs_dev.is_fully_addressable}")
        evs_all = _gather_host(evs_dev)                   # (n_solve, n_eig) Ry
        t_first = time.time() - t_c0
        tick("solve_scan_cold", t_c0)
        log(f"solve_path: cold {t_first:.2f}s (incl. ONE compile) over {n_solve} unique Q ({nQ_path} path)")
        # (The Davidson route is priced in bse_solve.)
        t_out0 = time.time()

        evs_u = evs_all[:nQ_u]
        evs_path = evs_u[q_star_inv] if _star_reduced else evs_u

        # ── THE CONTRACTED CERTIFICATION, before a single number is written.
        #    Refit route (already in ``evs_path``) against stored route (the twin
        #    rows) at the same Q, same caches, same solver.  Under ``bse`` it is
        #    the only gate; under ``zeta`` it rides alongside the tile null. ────
        cert_rows, cert_worst = [], None
        if cert_idx:
            cert_rows, cert_worst = _certify_refit_against_stored(
                cert_idx, Qpath, evs_path, evs_all[nQ_u:nQ_u + n_cert],
                kgrid_vq, log=log, grade=args.cert_grade,
                window_mode=args.refit_window)
            # CERTIFICATE.  The run's own rank-0 block states the grade and the
            # certified number before the first byte of output is written,
            # matching the .dat and the .png headers.
            _log_cert_stamp(args, cert_rows, cert_worst, log=log)
            emit_milestone(
                "Certified refit exchange",
                details=(
                    ("grade", cert_grade_stamp(args.cert_grade, cert_worst)),
                    ("coverage", f"{len(cert_rows)} on-grid Q, refit window={args.refit_window}"),
                ),
            )

        _path_ev = np.asarray(evs_path[:nQ_path], dtype=np.float64) * RY2EV
        _continuum_ev = np.asarray(_gather_host(continuum_ry), dtype=np.float64) * RY2EV
        if cert_worst is not None:
            _cert_text = (f"{args.cert_grade} grade: worst {float(cert_worst):.5f} meV "
                          f"over {len(cert_rows)} on-grid Q points")
        elif args.vq_mode == "refit":
            _cert_text = ("tile-level certification completed for the producer "
                          "zeta window")
        else:
            _cert_text = "not applicable to this exchange route"
        stages.result(f"{int(args.n_eig)} level{'' if int(args.n_eig) == 1 else 's'} "
                      f"at {int(nQ_path)} path points; lowest "
                      f"{float(np.min(_path_ev)):.5f} eV")
        stages.begin(6, "Outputs", name="exb.outputs")

        _write_exb_outputs_tx(
            args=args, solver=solver, nQ=nQ, nQ_path=nQ_path,
            n_val=n_val, n_cond=n_cond, nkx=nkx, nky=nky, nkz=nkz,
            pure_refit=pure_refit, rst=rst, zx_fit=zx_fit,
            cert_rows=cert_rows, cert_worst=cert_worst,
            node_idx=node_idx, node_labels=node_labels,
            evs_path=evs_path, x_path=x_path, Qpath=Qpath,
            route=route, _continuum_ev=_continuum_ev,
        )
        if _rank0:
            timers["outputs"] = time.time() - t_out0

        stages.result(f"{os.path.basename(args.out_prefix)}.dat"
                      + (" written" if args.no_plot else
                         f" and {os.path.basename(args.out_prefix)}.png written"))
        stages.end()
        report.emit_lines(exciton_band_results_lines(
            _path_ev, Qpath[:nQ_path], node_idx, node_labels,
            hermiticity=_exb_hermiticity_text(args),
            certificate=_cert_text,
            band_window=(f"{n_val}v x {n_cond}c (widened from {int(args.n_val)}v x {int(args.n_cond)}c "
                         "for multiplet closure)"
                         if (args.n_val is not None and args.n_cond is not None
                             and (n_val != int(args.n_val) or n_cond != int(args.n_cond))) else None),
            files=(f"{os.path.basename(args.out_prefix)}.dat (all levels)"
                   + ("" if args.no_plot else
                      f", {os.path.basename(args.out_prefix)}.png"))))

        # LEAVE TOGETHER.  Everything above this line inside ``if _rank0`` — the
        # .dat write, matplotlib — is rank-0 only and
        # takes seconds.  Without this barrier ranks 1..P-1 return from main(),
        # exit, and tear their MPI process down while rank 0 is still in
        # matplotlib; MPI aborts the surviving rank and the job exits 134 (SIGABRT)
        # AFTER having written a completely correct .dat and .png.  Measured: job
        # 7882507 cell exb64s, rc=134 with exb_smoke_p64.dat/.png both present and
        # correct.  That is worse than a plain failure, because a harness cannot
        # tell it from one — every multi-rank exciton_bands run scored FAIL on a
        # successful calculation.  ``barrier`` is a no-op at process_count()<=1 and
        # is not on any solver path: one sync, once, after all the physics.
        from common.collectives import barrier
        barrier("exciton_bands.outputs_written")

        # The streamed refit owns a second mesh-aware WFN loader plus its bounded
        # PsiGStore.  Release the store first, then enter the loader's collective
        # close while every rank is still aligned at the output barrier.
        if rst is not None:
            try:
                vq_interp.close_refit_state(rst)
            except Exception as exc:                                  # noqa: BLE001
                _LOGGER.warning(
                    f"  [exciton_bands] refit resource close failed "
                    f"({type(exc).__name__}: {exc}); continuing to exit",
                    extra=message(
                        id="refit_resource_close_failed",
                        found=("refit resource close", f"{type(exc).__name__}: {exc}"),
                        lines=("the run continues to exit; the outputs are written",)))

        # CLOSE THE LOADER HERE, EXPLICITLY, WHILE THE RANKS ARE STILL IN STEP.
        # ``initialize_wfns`` hands back a MESH-AWARE ``WfnLoader``
        # (``htransform.setup_wfn_and_sym`` -> ``WfnLoader(wfn_file, mesh=mesh_xy)``),
        # so at P>1 it picks the phdf5 backend and owns a ``SlabIO`` whose
        # ``close()`` runs an UNCONDITIONAL COLLECTIVE barrier
        # (``file_io/_slab_io_ffi.py``, ``_barrier("slab_io_ffi_close_attrs")``).
        # Left to ``WfnLoader.__del__``, that collective fires whenever the
        # garbage collector happens to drop the object during interpreter
        # shutdown — a moment no two ranks agree on.  Measured on this tree
        # (jobs 56550230 steps .9/.10, 2026-08-09): three ranks parked in
        # ``__del__`` -> ``SlabIO.close`` -> ``sync_global_devices`` (NCCL,
        # spinning in ``cuStreamSynchronize``) while the fourth had already
        # reached ``ffi.io._atexit_close_all`` -> ``phdf5_close`` -> ``H5Fclose``
        # -> ``MPI_File_close`` -> ``MPI_Barrier`` (spinning in ``sched_yield``).
        # Two disjoint collective domains, neither ever satisfied: the payload
        # was complete and every output written, and the step then held its four
        # GPUs at 4x100% CPU until the allocation died.
        #
        # AFTER the barrier above, not before: that barrier is what guarantees
        # rank 0's matplotlib/.dat block has finished, so every rank enters this
        # close at the same point.  ``close()`` is idempotent and nulls the
        # handles, so the later ``__del__`` becomes a no-op on every rank and
        # nothing collective is left to interpreter shutdown.  A no-op at P=1,
        # where the SlabIO barrier is already a no-op.
        wfn.close()

        file_rows = _build_exb_file_rows(
            args, restart_file=restart_file, wfn_name=_wfn_name,
            centroids_path=centroids_path, head_mbz=head_mbz, zeta_path=zeta_path,
        )
        run.complete(files=file_rows)
    return 0


def cli_main(argv=None) -> int:
    """CLI entry point: validate argv before runtime startup, then run and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser(), argv)
    # ``runtime.finalize_process``, not a bare ``SystemExit``: the explicit
    # ``wfn.close()`` above removes the collective from ``__del__``, and this
    # removes the SECOND unordered collective — ``ffi.io._atexit_close_all``,
    # whose ``H5Fclose`` on the restart/zeta contexts is collective too and
    # otherwise runs at whatever point each rank's interpreter teardown
    # reaches it.  ``finalize_process`` runs the effects barrier, the
    # distributed shutdown and the atexit hooks in ONE stated order on every
    # rank and then ends with ``os._exit``.  Same adopter pattern as
    # ``gw.gw_jax``, which is the sibling driver that has never hung.
    from runtime import run_main_and_finalize
    rc = run_main_and_finalize(main, argv)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    cli_main()
