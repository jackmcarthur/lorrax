"""Screening-frequency planner + executor.

Each Σ scheme declares the (ω, role) pairs at which W must be available;
a generic :func:`compute_screening` turns that declaration into a
``{role → W_q}`` dict that the Σ build consumes.  Decouples *which* W's
are needed from *how* Σ is built so adding a new self-energy scheme is
a two-line change:

    1. Extend :func:`screening_requests_for` with the (ω, role) tuples
       the new scheme needs.
    2. Add a dispatch case in :func:`gw.sigma_dispatch.compute_sigma_xc`
       that reads ``W_by_role[role]`` and produces a
       :class:`~gw.sigma_dispatch.SigmaResult`.

No retrofitting of the SC iteration map or main driver is required.

Conventional roles
------------------
``"static"``  W(ω = 0).  Universal — every screened scheme needs it.
``"probe"``   Probe-frequency W for two-point fits:

              * GN-PPM:  ω = i · ω_p   (imag axis)
              * HL-PPM:  Ω = ω_p       (real axis, above all transitions)

Future schemes will introduce their own role labels (e.g.
``"imag_<i>"`` for full-imaginary-axis CD, or ``"real_grid"`` for direct
real-axis Σ on a frequency mesh).  Roles are symbolic — the Σ builder
looks them up by string, so no enum/registry retrofit is needed.
"""

from __future__ import annotations

import dataclasses

from dataclasses import dataclass
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, jax_profile
from common.log import get_logger

log = get_logger(__name__)

import common.timing as timing
from . import quadrature_log
from .gw_config import (
    ComputeMode, ScreeningDiagrams, coerce_screening_diagrams,
    uses_bare_transverse_tangential,
    uses_full_bispinor_tangential,
)


# ---------------------------------------------------------------------------
# Stage cadence — the screening stage is not allowed to be silent
# ---------------------------------------------------------------------------
# Everything between the end of the ζ-fit and the first ``Started
# sigma[...]`` line used to print NOTHING: the χ₀ build, the Dyson solve
# and — for the dynamic modes — the *entire* probe-ω W ran with no output
# at all, so a healthy run was indistinguishable from a hang (paid for
# three times: AC.2, AF.4c, the 2.5 h silent c2406 screening stage).
#
# The cadence uses the unified timing infrastructure. Potentially long
# compile/build/solve phases announce entry and exit; cheap slices, unfolds
# and gates are measured in the final tree without printing two lines on every
# self-consistency iteration. ``LoopProgress`` supplies cadence over the W
# roles themselves. Print-only: no array is touched.


# ---------------------------------------------------------------------------
# Request type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScreeningRequest:
    """One W evaluation a Σ scheme needs.

    Attributes
    ----------
    omega_ry : complex
        Frequency at which W must be available, in Rydberg.  Pure real
        (``omega_ry.imag == 0``) lands on the real axis;
        pure imaginary on the Matsubara/Wick-rotated axis.  Both branches
        are supported by :func:`compute_screening` via the existing
        ``build_real_quadrature`` / ``build_imag_quadrature`` helpers in
        :mod:`gw.minimax_screening`.
    role : str
        Symbolic label the Σ builder uses to look up this W in the
        screening output dict.  See module docstring for conventions.
    """

    omega_ry: complex
    role: str


# ---------------------------------------------------------------------------
# Per-scheme declarations
# ---------------------------------------------------------------------------

def screening_requests_for(
    mode: ComputeMode,
    config,
) -> list[ScreeningRequest]:
    """Single source of truth for which W's each Σ scheme needs.

    Returns an empty list for unscreened schemes (``X_ONLY``); a single
    static request for COHSEX; static + probe for the PPM schemes.

    EVERY MODE IS NAMED HERE.  This
    function is the first place a compute mode turns into work, so a mode
    reaching it without a branch of its own would get its screening plan
    from whichever ``if`` happened to sit last — which is how a new ansatz
    silently becomes a run of an old one.  MPA returns no independent
    requests here because its named model stage owns the shared
    double-parallel frequency walk.  Returning the PPM pair would be wrong
    in a way no downstream stage could detect.

    To add a new scheme, extend the dispatch here AND add a
    corresponding case to ``compute_sigma_xc`` that reads the W's by
    role label.
    """
    if mode is ComputeMode.X_ONLY:
        return []  # bare exchange — no screening
    static = ScreeningRequest(omega_ry=0.0 + 0.0j, role="static")
    if mode is ComputeMode.COHSEX:
        return [static]
    if mode is ComputeMode.GN_PPM:
        return [static, ScreeningRequest(
            omega_ry=1j * float(config.ppm.omega_p), role="probe")]
    if mode is ComputeMode.HL_PPM:
        return [static, ScreeningRequest(
            omega_ry=complex(float(config.ppm.omega_p), 0.0), role="probe")]
    if mode.is_pole_route:
        # MPA owns a shared multi-frequency disk walk, not independent W
        # requests.  ``gw.mpa.model.build_mpa_fit`` is called by the driver
        # directly; the gw_config.UNIMPLEMENTED_MODES row that used to gate
        # that path has been deleted.
        return []
    raise ValueError(
        f"screening_requests_for: unknown compute mode {mode!r}")


# ---------------------------------------------------------------------------
# Static W with the IBZ fast path
# ---------------------------------------------------------------------------

def compute_static_w(
    wfns,
    V_q: jax.Array,
    quad,
    *,
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    role: str = "static",
    force_full_bz: bool = False,
    section: str = "chi0_W",
    fermi_surface_swap: jax.Array | None = None,
    head_channel=None,
    ordered_orientations: bool = False,
    occupation_state=None,
):
    """W = (1 − Vχ₀)⁻¹V, solved and KEPT on the IBZ wedge when legal.

    ``ordered_orientations`` (probe roles on a measured-broken-TR deck):
    build χ₀ through :func:`gw.w_isdf.compute_chi0_imag_ordered`, which
    keeps the time-reversal-odd channel the even Laplace completion deletes.
    Needs ``quad`` built with ``with_odd_kernel=True`` and the full BZ
    (``force_full_bz``); ``False`` is the incumbent path, bit-for-bit.

    One cadence for EVERY W role: AOT compile split (chi.compile /
    chi.exec / W.compile / W.exec), ``block_until_ready`` discipline, and
    the χ₀ donation contract are defined here exactly once.  The static
    role runs the IBZ cascade, the GN probe role too, the HL probe with
    ``force_full_bz=True`` (see :func:`compute_screening`), so the stage
    rows stay directly comparable and a
    cadence/donation change cannot fork between the two paths.

    IBZ cascade for the Dyson solve: V_q and χ₀_q are sliced to IBZ rows
    before :func:`gw.w_isdf.solve_w` so the per-q Cholesky/LU factor runs
    only on ``n_q_ibz`` blocks; W_q comes out at IBZ shape and STAYS there,
    returned as a ``symmetry_maps.QirrOperator`` carrying the unfold tables
    the SAME helper V_q uses (W is bilinear in centroids and rotates by
    centroid double-permute + L-phase + TRS conj under sym).  The Σ
    convolutions unfold it on their transform's load
    (``ffi.fft.make_kfft_klead_unfold``); a consumer that needs the full
    zone calls ``.unfold(mesh_xy)``.  IBZ activation depends on
    orbit-closure of the centroid set, resolved and ANNOUNCED once per run
    in ``gw.qgrid_symmetry`` (reached through ``_resolve_ibz_q_list``).
    Until 2026-08-08 this site passed ``verbose=False`` into that helper
    and a non-closed centroid set dropped the Dyson solve from
    ``n_q_ibz`` blocks to ``n_q_full`` in total silence.

    Parameters
    ----------
    wfns
        ``Wavefunctions`` bundle (DFT or current-QP basis).
    V_q : (nq, μ, μ) jax.Array
        Bare Coulomb in flat-q ISDF basis, ``P(None, 'x', 'y')``.
    quad, e_ref
        Minimax quadrature (static, or a single-frequency probe quad from
        ``build_imag_quadrature`` / ``build_real_quadrature``) + energy
        reference from ``minimax_screening.build_static_quadrature``.
    sym, centroid_indices
        Symmetry tables + ISDF centroid set for the IBZ resolve (unused
        when the full-BZ route is taken).
    config, meta, mesh_xy
        Standard driver scaffolding.
    role
        Label used in the announced cadence lines (``W[<role>] ...``).
    force_full_bz
        Skip the IBZ cascade unconditionally (the real-axis HL probe, whose
        W has no unfold rule).
    section
        Timing/trace node name — ``chi0_W`` (static) or ``chi0_W_probe``,
        so the two roles keep separate rows in the end-of-run stage table.

    Returns
    -------
    W_q : symmetry_maps.QirrOperator
        Screened Coulomb on the IBZ wedge (``values`` ``(n_q_ibz, μ, μ)`` at
        ``P(None, 'x', 'y')``), or on the whole zone with trivial tables
        when the q grid does not reduce (``force_full_bz``, an open
        centroid set).
    """
    from .w_isdf import (
        compute_chi0,
        precompile_chi0,
        precompile_solve_w,
        solve_w,
    )

    # The run's q wedge (the one bare V is held on), and the measured-TRS
    # policy that chose its unfold rows.  TIME REVERSAL IS MEASURED, NEVER
    # ASSUMED — one policy object, shared with bare V and ladder W, and no
    # TRS branch at this site (``gw.qgrid_symmetry.qgrid_trs_policy_for``).
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrOperator
    from .v_q_g_flat import q_wedge
    wedge = (None if force_full_bz else q_wedge(
        sym=sym, centroid_indices=centroid_indices, meta=meta,
        context=f"W[{role}] Dyson solve q-grid reduction"))
    use_ibz_w = wedge is not None

    nq_solve = (int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_w
                else int(meta.nk_tot))
    q_sel = sym.q_irr_full_idx if use_ibz_w else None
    chi0_on_ibz = False
    _mu = int(meta.n_rmu)
    _w = f"W[{role}]"

    with timing.section(f"gw_jax.{section}"):
        with jax_profile.trace_section(section):
            # Split compile vs exec for χ₀ and W.  Each section's
            # wall time is read off the end-of-run timing report
            # under ``gw_jax.<section>.{chi,W}.{compile,exec}``
            # (section = chi0_W for the static role, chi0_W_probe for
            # the probe roles).  Timing-only waits go through
            # ``timing.stage_wait`` (no-op unless ``LORRAX_STAGE_SYNC=1``)
            # so production GPU execution stays pipelined; only the
            # ``del chi0_q`` release boundary before ``precompile_solve_w``
            # reads allocator room keeps an unconditional sync.
            if occupation_state is not None:
                from .w_isdf import compute_chi0_matsubara
                if role != "static":
                    raise ValueError("Static finite-temperature screening requires role=static")
                with timing.section("chi.exec", announce=True,
                                    label=f"{_w} finite-temperature static response"):
                    chi0_q = compute_chi0_matsubara(
                        wfns, meta, mesh_xy, occupation_state=occupation_state,
                        nu_indices=(0,), rel_tol=config.minimax_config.target_error,
                        ordered=not sym.trs_allowed)
                    timing.stage_wait(chi0_q)
                if fermi_surface_swap is not None:
                    # The q = 0 row's Fermi-surface block takes the head's measure
                    # (qsgw_head.static_fermi_surface_swap, physical units; chi0
                    # carries the Dyson prefactor), so the role's Gamma W is the
                    # static Gamma body of every metal route.
                    from .w_isdf import _w_solve_pref_scalar
                    swap = jnp.asarray(fermi_surface_swap)
                    expected = (1,) + tuple(int(n) for n in chi0_q.shape[-2:])
                    if tuple(swap.shape) != expected:
                        raise ValueError(
                            "GATE static_fermi_surface_swap: got shape "
                            f"{tuple(swap.shape)}; want {expected}, the chi0 carrier")
                    with timing.section(
                            "chi.gamma_static", announce=True,
                            label=f"{_w} Gamma Fermi-surface block: head measure"):
                        chi0_q = chi0_q.at[0].add(swap[0] / _w_solve_pref_scalar(meta))
                        timing.stage_wait(chi0_q)
            elif ordered_orientations:
                # ORDERED ORIENTATIONS (measured-broken-TR deck, imaginary
                # probe): the kernel's own orientation and its q-negated
                # conjugate partner each get their own resolvent weight, so
                # χ₀(iω_p) keeps its anti-Hermitian, magnetisation-odd
                # channel.  When ``use_ibz_w`` holds, ``F_q[q] + conj(F_q[-q])``
                # is accumulated directly onto the IBZ rows inside each row
                # window so no full-BZ ``(nk, μ, μ)`` array is materialized.
                from .w_isdf import (
                    compute_chi0_imag_ordered, precompile_chi0_imag_ordered)
                from ffi import _services
                _services.ensure_on_path()
                from symmetry_maps import q_negation_index
                _q_neg = q_negation_index(tuple(int(v) for v in meta.kgrid))
                with timing.section(
                        "chi.compile", announce=True,
                        label=f"{_w} chi0 compile (ordered orientations)"):
                    precompile_chi0_imag_ordered(
                        wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                        energy_reference=e_ref, selected_q=q_sel)
                with timing.section(
                        "chi.exec", announce=True,
                        label=f"{_w} chi0 build ORDERED ORIENTATIONS "
                              f"(TR-odd channel kept; "
                              f"{len(np.asarray(quad.tau))} tau nodes = "
                              f"{len(np.asarray(quad.tau)) - int(quad.n_odd_extra)}"
                              f" even + {int(quad.n_odd_extra)} odd, "
                              f"{nq_solve if use_ibz_w else int(meta.nk_tot)} q, mu={_mu})"):
                    chi0_q = compute_chi0_imag_ordered(
                        wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                        energy_reference=e_ref, selected_q=q_sel)
                    timing.stage_wait(chi0_q)
                chi0_on_ibz = use_ibz_w
            else:
                with timing.section("chi.compile", announce=True,
                                    label=f"{_w} chi0 compile"):
                    precompile_chi0(wfns, quad, meta, mesh_xy,
                                    energy_reference=e_ref, selected_q=q_sel)
                with timing.section(
                        "chi.exec", announce=True,
                        label=f"{_w} chi0 build "
                              f"({len(np.asarray(quad.tau))} tau nodes, "
                              f"{nq_solve if use_ibz_w else int(meta.nk_tot)} q, mu={_mu})"):
                    chi0_q = compute_chi0(wfns, quad, meta, mesh_xy,
                                          energy_reference=e_ref, selected_q=q_sel)
                    timing.stage_wait(chi0_q)
                chi0_on_ibz = use_ibz_w
            # IBZ slice on V_q and χ₀_q.  Both retain the canonical
            # ``P(None, 'x', 'y')`` sharding.  V is held on the wedge already;
            # gapped minimax χ₀ already accumulated onto the IBZ rows directly
            # (``chi0_on_ibz=True``), so only finite-temperature Matsubara χ₀
            # still slices full-BZ -> IBZ here.
            if use_ibz_w:
                with timing.section("W.slice_to_ibz"):
                    V_q_solve = QirrOperator.of(V_q).restrict(
                        QirrOperator(values=None, **wedge[0])).values
                    if chi0_on_ibz:
                        chi0_q_solve = chi0_q
                    else:
                        from symmetry_maps import slice_q_full_to_ibz
                        _nat = NamedSharding(mesh_xy, P(None, 'x', 'y'))
                        chi0_q_solve = slice_q_full_to_ibz(
                            chi0_q, sym.q_irr_full_idx, out_sharding=_nat)
                    del chi0_q
                    chi0_q_solve.block_until_ready()
            else:
                # The full-zone solve (probe roles, an unreduced q grid)
                # reads V at every q, transient.
                V_q_solve = QirrOperator.of(V_q).unfold(mesh_xy)
                chi0_q_solve = chi0_q
            with timing.section("W.compile", announce=True,
                                label=f"{_w} Dyson compile"):
                precompile_solve_w(V_q_solve, chi0_q_solve, meta, mesh_xy,
                                   dyson_solver=config.backend.w_dyson_solver,
                                   distrib_la_batched_route=(
                                       getattr(config.backend,
                                               "distrib_la_batched_route",
                                               "batch_reshard")))
            if (head_channel is None
                    or str(getattr(head_channel, "mode", "off")) == "off"):
                # W0's dressed long-range channels for the SR/LR densifier
                # (gw.lr_channels): χ₀'s two skinny products are taken here,
                # before the solve donates it.
                lr = None
                if role == "static":
                    from . import lr_channels
                    with timing.section("W.lr_channels"):
                        lr = lr_channels.begin(
                            chi0_q_solve, config=config, meta=meta, sym=sym,
                            centroid_indices=centroid_indices, wedge=wedge,
                            mesh_xy=mesh_xy)
                with timing.section(
                        "W.exec", announce=True,
                        label=f"{_w} Dyson solve ({nq_solve} q, mu={_mu}, "
                              f"{'IBZ wedge' if use_ibz_w else 'full BZ'})"):
                    W_q_solve = solve_w(
                        V_q_solve, chi0_q_solve, meta, mesh_xy,
                        dyson_solver=config.backend.w_dyson_solver,
                        distrib_la_batched_route=(
                            getattr(config.backend,
                                    "distrib_la_batched_route", "batch_reshard")))
                    # χ₀ is donated inside solve_w — the reference is
                    # now invalid.  Do NOT touch ``chi0_q_solve`` after this.
                    del chi0_q_solve
                    timing.stage_wait(W_q_solve)
                if lr is not None:
                    with timing.section("W.lr_channels"):
                        lr_channels.finish(lr, W_q_solve)
            else:
                # ── Head-channel Coulomb placement (mc_average_placement) ──
                # TWO single-V Dyson solves, then ONE real scalar per q-cell.
                # ``V_body`` has the q != 0 head channel removed; ``V_bare``
                # has it at the UNAVERAGED v_c.  Their difference IS the head
                # channel with wings (gw/head_channel.py derives the identity
                # against head_wing_schur's Schur reduction), so
                #     W = W_body0 + r (W_bare − W_body0),  r = <v>/v_c
                # places the mini-BZ average on W's head scalar AFTER the
                # solve — BerkeleyGW's placement — while every solve here is
                # still single-V and therefore Hermitian by congruence.
                # Γ is untouched: its head mask is identically zero, so both
                # arms and the scalar are the production objects there.
                from . import head_channel as _hc
                q_idx = (np.asarray(jax.device_get(sym.q_irr_full_idx),
                                    dtype=np.int64)
                         if use_ibz_w else None)
                V_body_solve, V_bare_solve = _hc.build_v_arms(
                    V_q_solve, head_channel, mesh_xy, q_index=q_idx)
                with timing.section(
                        "W.exec", announce=True,
                        label=f"{_w} Dyson solve x2 (head-channel placement "
                              f"'{head_channel.mode}', {nq_solve} q, "
                              f"mu={_mu}, "
                              f"{'IBZ wedge' if use_ibz_w else 'full BZ'})"):
                    # χ₀ is DONATED by solve_w, and we need it twice — so the
                    # body arm gets a copy and the bare arm gets the original.
                    # The copy is the price of the second solve; it is one
                    # (nq, μ, μ) transient, live only across the first LU.
                    W_body0 = solve_w(
                        V_body_solve, chi0_q_solve.copy(), meta, mesh_xy,
                        dyson_solver=config.backend.w_dyson_solver,
                        distrib_la_batched_route=(
                            getattr(config.backend,
                                    "distrib_la_batched_route", "batch_reshard")))
                    del V_body_solve
                    W_bare = solve_w(
                        V_bare_solve, chi0_q_solve, meta, mesh_xy,
                        dyson_solver=config.backend.w_dyson_solver,
                        distrib_la_batched_route=(
                            getattr(config.backend,
                                    "distrib_la_batched_route", "batch_reshard")))
                    del chi0_q_solve, V_bare_solve
                    W_q_solve = _hc.combine_head_channel(
                        W_body0, W_bare, head_channel, q_index=q_idx)
                    del W_body0, W_bare
                    timing.stage_wait(W_q_solve)
            # The wedge W and the tables of its IBZ → full-BZ unfold
            # (centroid double-permute + L-phase + TRS conj), the same
            # wedge V is held on; nothing is unfolded here.
            if use_ibz_w:
                tables, policy = wedge
                q_irr_frac, full_to_irr_idx = tables["q_irr_frac"], tables["irr_idx"]
                sym_perm, L_table = tables["sym_perm"], tables["L_table"]
                unfold_sym, n_sym_spatial = tables["sym_idx"], tables["n_sym_spatial"]
                with timing.section("W.wedge_tables"):
                    # The covariance measure applies the Hermitian rule; an
                    # ordered (TR-odd) W(iω_p) is legitimately non-Hermitian.
                    cov = None if ordered_orientations else policy.measure_covariance(
                        W_q_solve, q_irr_frac=q_irr_frac,
                        q_irr_full_idx=sym.q_irr_full_idx,
                        sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm,
                        L_table=L_table)
                    W_q_solve, removed = policy.project_fixed_q(
                        W_q_solve, sym.q_irr_full_idx, donate=True)
                    if jax.process_index() == 0 and cov is not None:
                        from common import sanity
                        sanity.report_parent_covariance(
                            f"W[{_w}] IBZ parents", cov, removed=removed)
                    # W's PRE-UNFOLD BLOCK, offered to whoever is writing
                    # the restart — same contract, same reason, same
                    # no-op-outside-a-scope as the V site in v_q_g_flat.
                    # This is the array ``persist_w0_and_head`` stores when
                    # the resolution says wedge; slicing the unfolded W
                    # instead would be a different array whose equality to
                    # this one depends on the op-selection policy.
                    # Only the static role is W0: a probe role on the wedge
                    # must not overwrite the capture by name.
                    if role == "static":
                        from .restart_q_storage import deposit_pre_unfold
                        deposit_pre_unfold(
                            "W0_qmunu", W_q_solve,
                            n_rmu_logical=int(meta.n_rmu),
                            q_irr_frac=q_irr_frac, irr_idx_q=full_to_irr_idx,
                            sym_idx_q=unfold_sym, sym_perm=sym_perm,
                            L_table=L_table, n_sym_spatial=n_sym_spatial,
                            mu_basis=getattr(meta, 'mu_basis', None))
                    # An ordered (TR-odd) W(iω_p) is not Hermitian: its
                    # antiunitary rows follow Onsager, W_{-q}(μ,ν) = W_q(ν,μ),
                    # the pair-transpose rule, not the conjugate.
                    W_q = QirrOperator(
                        values=W_q_solve,
                        trs_rule="pair_transpose" if ordered_orientations else "conj",
                        **tables)
                    del W_q_solve
            else:
                W_q = QirrOperator.whole_zone(W_q_solve)
    return W_q


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

def compute_screening(
    wfns,
    V_q: jax.Array,
    requests: list[ScreeningRequest],
    *,
    quad,                     # static minimax quad from build_static_quadrature
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    print_fn: Callable = print,
    head_channel=None,
    iteration_head_response=None,
    occupation_state=None,
) -> dict[str, jax.Array]:
    """Evaluate W at each requested frequency.

    Returns ``{role: W_q}``.  The static role uses the prebuilt minimax
    quadrature ``quad`` and runs through :func:`compute_static_w` — the
    IBZ fast path (slice → per-q Dyson solve on the wedge → unfold).
    Non-static roles build a single-frequency quadrature on the fly
    using the existing :func:`gw.minimax_screening.build_imag_probe_response_rule` (GN probe) /
    :func:`gw.minimax_screening.build_real_quadrature` helpers (chosen by whether
    ``omega_ry`` is on the imag or real axis).  The imaginary-axis (GN) probe
    is solved on the q wedge like the static role and the PPM fit runs there
    (owner, 2026-09-25: W is solved only at q_irr; the goldens re-froze at
    the fit's q-set dependence, measured at a few µeV).  The real-axis (HL)
    probe is solved on the full BZ: a real-axis W is not
    ``W_q = conj(W_{-q})``-reciprocal, so no unfold rule holds for it.

    The static minimax interval ``[x_min, x_max]`` is reused for both
    branches — both probe-quad builders take the same ``quad`` argument
    as the interval source.

    Caller is responsible for matching roles to its Σ build's
    expectations; an unrequested role lookup is a KeyError.

    LIVE-SET BOUND ACROSS ROLES.  Each role's χ₀ build (the
    ``minimax_tau_integrate_chi`` τ-scan in ``gw.w_isdf``) needs an
    ``O(nq·μ²/P)`` scratch arena that is legitimately unchunked over q —
    the flat-k FFT it runs needs the whole q/k axis local on every rank —
    and is therefore the same size for every role regardless of τ-node
    count (a `lax.scan`'s compiled buffer graph is trip-count-independent).
    An EARLIER role's completed W must not still be a live on-device array
    while a LATER role pays that cost: measured on the production 9x9x1
    deck, the static role's chi0 build/Dyson solve completed and the
    probe role's IDENTICAL build then OOM'd with the static role's W still
    resident (repeated request 27,262,284,032 B on two independent
    jobs).  So every role's W but the
    LAST is spilled to host RAM (:func:`common.collectives.spill_to_host`)
    the moment its own gate passes, and restored
    (:func:`~common.collectives.restore_from_host`) only after every
    requested role has been built — a role-serialized schedule, not a
    q-chunked χ₀ kernel (which the FFT constraint above rules out short of
    redesigning the flat-k FFT service).  Bit-exact: a host round trip
    moves bits, it does not touch them.  A single-role scheme (e.g.
    COHSEX) never spills — the loop only ever holds ONE role at a time
    regardless.
    """
    from .minimax_screening import (
        build_imag_probe_response_rule,
        build_real_quadrature,
    )

    from common.progress import LoopProgress

    W_by_role: dict[str, jax.Array] = {}
    # X_ONLY declares no screening requests — return before any cadence
    # print.  A Started/Finished "screening (chi0 -> W)" pair around zero
    # work is an observable that does not discriminate (QUALITY_PATTERNS
    # addendum); the old ``max(1, len(requests))`` clamp printed exactly
    # that.  (audit fix/zq 2026-07-28)
    if not requests:
        return W_by_role
    # ORDERED ORIENTATIONS on the imaginary-axis probe: exactly when the
    # deck's MEASURED time-reversal verdict is false. Missing symmetry tables
    # refuse in ``_trs_verdict`` rather than selecting a branch. See
    # ``docs/theory/gn-ppm-nonhermitian.md``.
    _tr_odd = _trs_verdict(sym) is False
    # Bar/ETA cadence over the W roles; long phases inside also announce via
    # ``timing.section(..., announce=True)`` (see the note at module top).
    bar = LoopProgress(
        len(requests),
        title="screening (chi0 -> W)", item_name="W role").start()
    n_requests = len(requests)

    def _store_role(role: str, idx: int, W: jax.Array) -> None:
        """Bound the cross-role live set (see the docstring's LIVE-SET
        BOUND note): every role's gated W but the LAST is immediately
        spilled to host RAM, freeing its device buffer before the NEXT
        role's chi0/W build can compete with it for HBM.  Restored
        uniformly, after the whole loop, right before this function
        returns."""
        if idx == n_requests - 1:
            W_by_role[role] = W
        else:
            W_by_role[role] = dataclasses.replace(
                W, values=collectives.spill_to_host(W.values))
            # Free cuSOLVERMp persistent device workspace (up to ~2.15 GB on
            # CUDA; quiet no-op on CPU/ROCm) before the next role's chi0 runs.
            from .ppm_pipeline import release_cusolvermp_workspace
            release_cusolvermp_workspace(mesh_xy)

    for idx, req in enumerate(requests):
        _w = f"W[{req.role}]"
        if req.role == "static":
            from .qsgw_head import static_fermi_surface_swap
            W_static = compute_static_w(
                wfns, V_q, quad, e_ref=e_ref,
                sym=sym, centroid_indices=centroid_indices,
                config=config, meta=meta, mesh_xy=mesh_xy,
                role=req.role, head_channel=head_channel,
                occupation_state=occupation_state,
                fermi_surface_swap=static_fermi_surface_swap(
                    iteration_head_response, wfns, occupation_state,
                    meta=meta, mesh=mesh_xy))
            with timing.section("W.gate"):
                # On the wedge: the reciprocity half reads each wedge row's
                # -q partner from the unfold tables, not the full zone.
                _gate_w(W_static, req, mesh_xy=mesh_xy, print_fn=print_fn,
                        kgrid=tuple(meta.kgrid),
                        trs_allowed=_trs_verdict(sym))
            _store_role(req.role, idx, W_static)
            bar.step()
            continue
        # Pick imag or real axis by which component of ω is non-zero.
        on_imag = abs(req.omega_ry.imag) > 0.0
        on_real = abs(req.omega_ry.real) > 0.0
        if on_imag and on_real:
            raise ValueError(
                f"compute_screening: complex-axis ω={req.omega_ry!r} "
                f"not supported — ω must be pure real or pure imag.")
        if on_imag:
            # GN-PPM probe: times placed by the analytic response rule the
            # tangential bank uses (owner 2026-09-22), not a runtime minimax.
            quad_used = build_imag_probe_response_rule(
                quad, abs(req.omega_ry.imag),
                config.minimax_config, print_fn=print_fn,
                with_odd_kernel=_tr_odd)
            if _tr_odd:
                log.debug(
                    f"  {_w}: measured time-reversal verdict is BROKEN — "
                    "χ₀(iω_p) is built with ORDERED particle-hole "
                    "orientations (TR-odd anti-Hermitian channel kept; "
                    "w_isdf.compute_chi0_imag_ordered).  W(iω_p) is then "
                    "legitimately non-Hermitian; its residual is reported "
                    "by the gate, not refused.")
        else:
            quad_used = build_real_quadrature(
                quad, abs(req.omega_ry.real),
                config.minimax_config, print_fn=print_fn)
            if _tr_odd:
                log.debug(
                    f"  {_w}: measured time-reversal verdict is BROKEN, "
                    "but a REAL-axis probe cannot carry the TR-odd "
                    "residue (W^c(z)^H = W^c(conj z) is Hermitian at real "
                    "z), so this HL probe keeps the incumbent even "
                    "orientation completion; the odd channel of χ₀(Ω) is "
                    "NOT represented here.")
        quadrature_log.record_minimax(
            "imag" if on_imag else "real", quad_used,
            omega_ry=abs(req.omega_ry.imag if on_imag else req.omega_ry.real),
            target=config.minimax_config.target_error)

        # The probe-ω W runs through the SAME cadence function as the
        # static role (compute_static_w: chi.compile → chi.exec →
        # W.compile → W.exec, with the AOT split, block_until_ready
        # discipline and χ₀ donation defined once) under its own
        # ``chi0_W_probe`` timing node.  The imaginary-axis (GN) probe is
        # solved on the q wedge like the static role, and its fit runs
        # there (owner, 2026-09-25: W is solved only at q_irr; the fit's
        # ~0.1 meV q-set dependence is re-frozen).  The real-axis (HL)
        # probe stays on the full zone: a real-axis W is not
        # W_q = conj(W_{-q})-reciprocal, so neither unfold rule applies.
        W = compute_static_w(
            wfns, V_q, quad_used, e_ref=e_ref,
            sym=sym, centroid_indices=centroid_indices,
            config=config, meta=meta, mesh_xy=mesh_xy,
            role=req.role, force_full_bz=bool(on_real), section="chi0_W_probe",
            head_channel=head_channel,
            ordered_orientations=bool(_tr_odd and on_imag))
        with timing.section("W.gate"):
            _gate_w(W, req, mesh_xy=mesh_xy, print_fn=print_fn,
                    trs_allowed=_trs_verdict(sym))
        _store_role(req.role, idx, W)
        bar.step()

    bar.finish()
    # Restore anything spilled during the loop.  Every entry is spilled at
    # most once (the last role's W never was), so this is at most
    # ``n_requests - 1`` host round trips — negligible beside the χ₀/W
    # compute they guard, and zero for a single-role scheme.
    with timing.section("W.restore_spilled_roles"):
        for role, val in W_by_role.items():
            if isinstance(val.values, collectives.HostSpill):
                W_by_role[role] = dataclasses.replace(
                    val, values=collectives.restore_from_host(val.values))
    return W_by_role


def compute_screening_model(
    mode,
    wfns,
    V_q,
    *,
    quad,
    e_ref,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    run_dir,
    label,
    wfn=None,
    wfn_fingerprint_binding=None,
    charge_zeta_identity=None,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    photon_g0_vectors=None,
    photon_head_cache=None,
    photon_head_state=None,
    head_resolver=None,
    head_channel=None,
    mpa_plan=None,
    iteration_head_response=None,
    occupation_state=None,
    material_class,
    static_only=False,
    tensors_filename=None,
    print_fn=print,
):
    """Build the screening representation consumed by one Sigma ansatz.

    Ordinary modes return their in-memory ``{role: W_q}`` mapping.  MPA
    returns one disk-backed fit path under ``"mpa_fit"``; its shared
    frequency walk cannot be represented as independent screening requests.
    ``static_only`` is an explicit request for just the ordinary static role;
    MPA has no independent static-role representation and returns nothing.

    THE ``screening_diagrams`` FORK LIVES HERE AND NOWHERE ELSE.  The role
    plan (:func:`screening_requests_for`) and the Σ dispatch are identical
    for every value — the same Σ ansatz wants W at the same frequencies
    either way; only WHICH W satisfies the request changes.  ``w_rpa``
    therefore reaches exactly the statements it reached before the fork
    existed, which is what keeps the frozen Si pins and the 0.644 meV BGW
    cell bit-identical.

    ``w_bse`` and ``w_rpa_resolvent`` reach the SAME stage helper
    (:func:`gw.screening_bse.compute_screening_ladder`) with ``include_w``
    set to whether the ladder's direct rung is in the operator — one
    matvec builder with a kernel switch (``bse.bse_ring_comm.
    build_bse_ring_matvec_full``'s own ``include_W``), not a second
    facade.

    ``tensors_filename`` is the ISDF restart file.  It is unused by the
    ``w_rpa`` path and REQUIRED by ``w_bse``, which persists the RPA W(0)
    into it and then hands the path to the BSE ladder facade; a caller
    that cannot supply it gets a named refusal rather than a fallback.
    """
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if getattr(config.screening, "source", "compute") == "bgw_epsmat":
        # THE OTHER FORK OF THIS SEAM: which W satisfies the request is
        # BerkeleyGW's, projected into the restart by gw.epsmat_cli.
        requests = screening_requests_for(mode, config)
        if static_only:
            requests = [r for r in requests if r.role == "static"]
        return read_imported_screening(
            requests, V_q, config=config, sym=sym, meta=meta, mesh_xy=mesh_xy,
            tensors_filename=tensors_filename, head_resolver=head_resolver,
            print_fn=print_fn)
    if mode.is_pole_route:
        if static_only:
            return {}
        if getattr(config.sigma, "frequency_integration", "pole_model") == "contour_deformation":
            # Contour deformation (gw.cd): the ISDF W(z) is streamed by the
            # Sigma consumer from this handle; nothing is fitted or persisted.
            log.debug("  screening: contour_deformation -- W(z) streamed at the CD nodes by "
                     "gw.cd.sigma (bank response-quadrature chi0, bank Dyson pair); no W bank written")
            return {"cd_stream": dict(
                V_q=V_q, imaginary_nodes=int(config.sigma.cd_imaginary_nodes),
                knot_step_ev=float(config.sigma.cd_knot_step_ev),
                residue_reach_ev=config.sigma.cd_residue_reach_ev,
                knot_chunk=int(config.sigma.cd_knot_chunk), band_tile=int(config.sigma.cd_band_tile),
                chi0_rule_tolerance=float(config.sigma.cd_chi0_rule_tolerance),
                chi0_rule_capacity=int(config.sigma.cd_chi0_rule_capacity),
                chi0_rules_file=str(config.sigma.cd_chi0_rules_file),
                chi0_band_windows=str(config.sigma.cd_chi0_band_windows),
                chi0_remote_margin_ev=float(config.sigma.cd_chi0_remote_margin_ev),
                own_energy_band_min=int(config.sigma.cd_own_energy_band_min),
                checkpoint=str(config.sigma.cd_checkpoint), run_dir=run_dir)}
        if config.sigma.w_model == "tangential":
            from .tangential_screening import screen_tangential_poles
            bank_source = None
            if diagrams is ScreeningDiagrams.W_BSE:
                from .ladder_tangential import make_ladder_tangential_source
                bank_source = make_ladder_tangential_source(
                    wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                    centroid_indices=centroid_indices, config=config, meta=meta,
                    mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                    head_resolver=head_resolver, head_channel=head_channel,
                    print_fn=print_fn)
            return screen_tangential_poles(
                wfns, V_q, meta, config, mesh_xy=mesh_xy, sym=sym,
                centroid_indices=centroid_indices, run_dir=run_dir, label=label,
                wfn=wfn, wfn_fingerprint_binding=wfn_fingerprint_binding,
                tensors_filename=tensors_filename, occupation_state=occupation_state,
                print_fn=print_fn, head_resolver=head_resolver, mpa_plan=mpa_plan,
                iteration_head_response=iteration_head_response,
                material_class=material_class, wfns_transverse=wfns_transverse,
                bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
                photon_g0_vectors=photon_g0_vectors,
                photon_head_cache=photon_head_cache,
                photon_head_state=photon_head_state, bank_source=bank_source)
        reuse_path = getattr(config.mpa, "fit_reuse_file", None)
        if reuse_path is not None:
            if mpa_plan is None:
                if quad is None:
                    raise ValueError(
                        "mpa_fit_reuse_file needs either the live MPA plan "
                        "or the current screening quadrature")
                from .mpa.model import make_mpa_plan
                mpa_plan = make_mpa_plan(
                    config, quad, material_class=material_class)
            from .mpa.model import validate_reused_mpa_fit
            fit_path = validate_reused_mpa_fit(
                reuse_path, config=config, live_plan=mpa_plan, sym=sym,
                centroid_indices=centroid_indices, meta=meta,
                mesh_xy=mesh_xy, wfn=wfn,
                wfn_fingerprint_binding=wfn_fingerprint_binding,
                charge_zeta_identity=charge_zeta_identity,
                charge_zeta_source_path=tensors_filename,
                occupation_state=occupation_state,
                material_class=material_class, print_fn=print_fn)
            return {"mpa_fit": fit_path, "mpa_fit_reused": True}
        if quad is None:
            raise ValueError(
                "MPA screening has no quadrature and no certified-fit reuse "
                "provider served an existing fit. A normal screening build "
                "requires quad; a reuse harness must return its already-"
                "resolved path as {'mpa_fit': path}.")
        if head_resolver is None:
            raise ValueError("MPA screening requires a head resolver")
        from .mpa.model import build_mpa_fit
        # ``wc_source = None`` is the RPA seam default (``mpa.model._solve_wc``,
        # the Dyson solve of the sampled chi).  Under w_bse the same per-z,
        # per-wedge-q Wc(z) slabs come off the ladder resolvent instead; the
        # sample plan, the Pade fit and the SlabIO store lifecycle are the
        # same objects either way.
        wc_source = None
        if diagrams is ScreeningDiagrams.W_BSE:
            from .screening_bse import make_ladder_wc_source
            wc_source = make_ladder_wc_source(
                wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=centroid_indices, config=config, meta=meta,
                mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                head_resolver=head_resolver, head_channel=head_channel,
                print_fn=print_fn)
        fit_path, iteration_head = build_mpa_fit(
            run_dir, label, wfns=wfns, wfn=wfn, V_q=V_q, quad=quad, sym=sym,
            wfn_fingerprint_binding=wfn_fingerprint_binding,
            charge_zeta_identity=charge_zeta_identity,
            charge_zeta_source_path=tensors_filename,
            centroid_indices=centroid_indices, head_resolver=head_resolver,
            config=config, meta=meta, mesh_xy=mesh_xy,
            energy_reference=e_ref, plan=mpa_plan,
            iteration_head_response=iteration_head_response,
            occupation_state=occupation_state,
            material_class=material_class,
            head_channel=head_channel,
            wc_source=wc_source, print_fn=print_fn)
        result = {"mpa_fit": fit_path}
        if iteration_head is not None:
            result["iteration_head"] = iteration_head
        return result

    if diagrams in (ScreeningDiagrams.W_BSE, ScreeningDiagrams.W_RPA_RESOLVENT):
        from .screening_bse import compute_screening_ladder
        return compute_screening_ladder(
            mode, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=centroid_indices, config=config, meta=meta,
            mesh_xy=mesh_xy, tensors_filename=tensors_filename,
            head_resolver=head_resolver, head_channel=head_channel,
            static_only=static_only, print_fn=print_fn,
            include_w=(diagrams is ScreeningDiagrams.W_BSE))
    if diagrams is not ScreeningDiagrams.W_RPA:
        # EXHAUSTIVENESS, not defensive programming.  A member added to
        # ScreeningDiagrams without a branch here would otherwise fall into
        # the RPA path below and produce a complete, plausible W under
        # another diagram set's name — the failure ``compute_mode``'s
        # dispatch audit (16e0c9c0) closed on its own axis.
        raise ValueError(
            f"compute_screening_model: screening_diagrams = "
            f"{diagrams.value!r} has no branch here.  Every member of "
            f"gw_config.ScreeningDiagrams needs one "
            f"({', '.join(d.value for d in ScreeningDiagrams)}); it is "
            f"refused rather than served the RPA path under its name.")

    requests = screening_requests_for(mode, config)
    if static_only:
        requests = [request for request in requests
                    if request.role == "static"]
    return compute_screening(
        wfns, V_q, requests, quad=quad, e_ref=e_ref, sym=sym,
        centroid_indices=centroid_indices, config=config, meta=meta,
        mesh_xy=mesh_xy, print_fn=print_fn, head_channel=head_channel,
        iteration_head_response=iteration_head_response)


def read_imported_screening(requests, V_q, *, config, sym, meta, mesh_xy, tensors_filename,
                            head_resolver, print_fn=print):
    """``screening_source = bgw_epsmat``: the requested W roles from BerkeleyGW's epsilon.

    ``gw.epsmat_cli mode = project`` wrote W_omega = V + Z_eps^H [(eps^-1_omega
    - 1) diag(v)] Z_eps into the restart's ISDF tensor file (``W0_qmunu``
    at omega = 0, ``Wp_qmunu`` at the Godby-Needs i omega_p;
    docs/theory/bgw_epsmat_export.md section 4).  This reads those rows on
    V's q layout (``file_io.restart_bundle.read_projected_screening``) in
    place of chi0 and the Dyson solve, packs them into the run's centroid
    order (``meta.mu_basis``, the step V takes in ``gw_init._coulomb_on_wedge``)
    on V's q rows and tables, gates each like a computed W
    (:func:`_gate_w`), and installs BerkeleyGW's eps^-1_00(q0, omega) as the
    q->0 head at every role's frequency (``HeadResolver.install_epsinv_heads``):
    the projected rows carry no G = 0 row or column at Gamma.  Returns
    ``{role: QirrOperator}`` as :func:`compute_screening` does.
    """
    from file_io.restart_bundle import read_projected_screening
    if tensors_filename is None:
        raise ValueError("GATE screening_source_restart: got no ISDF tensor file; want "
                         "restart = true on the projection's output_dir; why: the projected "
                         "W is read from it; fix: set restart = true")
    roles = {r.role: complex(r.omega_ry) for r in requests}
    if "probe" in roles and _trs_verdict(sym) is False:
        raise ValueError(
            "GATE screening_source_trs: got a measured time-reversal-broken deck; want "
            "time-reversal symmetry; why: BerkeleyGW's W(i omega_p) carries no odd "
            "channel, which the ordered GN fit of this deck needs; fix: "
            "screening_source = compute")
    from symmetry_maps import QirrOperator
    V_op = QirrOperator.of(V_q)
    wedge = not V_op.is_whole_zone()
    basis = getattr(meta, "mu_basis", None)
    with timing.section("W.read_bgw_epsmat"):
        rows, heads, prov = read_projected_screening(
            tensors_filename, roles, mesh_xy, wedge=wedge, with_bare=True)
        packed = {role: (values if basis is None else
                         basis.pack_operator(values, spec=values.sharding.spec))
                  for role, values in rows.items()}
        # Certify the layout step where it is consumed: the file's own V rows,
        # read and packed exactly as the W rows are, must be the run's V.
        bare = packed.pop("bare")
        err = (float(jnp.linalg.norm(bare - V_op.values))
               / max(float(jnp.linalg.norm(V_op.values)), 1e-300)
               if bare.shape == V_op.values.shape else float("inf"))
        if not err <= 1e-10:
            raise ValueError(
                f"GATE screening_source_basis: got |V_file - V_run|/|V_run| = {err:.3e} after "
                f"packing the file rows; want <= 1e-10; why: the projected W rows would be "
                f"paired with V in another centroid or q order; fix: project onto this run's "
                f"own ISDF tensor file and restart from it")
        W_by_role = {}
        for role, values in packed.items():
            if tuple(values.shape) != tuple(V_op.values.shape):
                raise ValueError(
                    f"GATE screening_source_q_rows: got {role} W rows {tuple(values.shape)}, "
                    f"V {tuple(V_op.values.shape)}; want V's q rows and centroid carrier; "
                    f"why: W and V are read row by row together; fix: project onto this "
                    f"run's own ISDF tensor file")
            W_by_role[role] = (dataclasses.replace(V_op, values=values, load=None) if wedge
                               else QirrOperator.whole_zone(values))
    for req in requests:
        with timing.section("W.gate"):
            _gate_w(W_by_role[req.role], req, mesh_xy=mesh_xy, print_fn=print_fn,
                    trs_allowed=_trs_verdict(sym))
    samples = (head_resolver.install_epsinv_heads(
        {roles[role]: heads[role] for role in roles}, source="bgw_eps0mat")
        if head_resolver is not None else [])
    for role in roles:
        log.info(f"  screening_source = bgw_epsmat: {role} W from "
                 f"{prov[role]['dataset']} at omega = {prov[role]['omega_ry']} Ry "
                 f"(BerkeleyGW {prov[role]['bgw_reference']}); "
                 f"eps^-1_00(q0) = {heads[role]:.6f}")
    # Like every reader of a stored W(0): say which series the file holds.
    from file_io.restart_bundle import describe_w0_provenance, read_w0_provenance
    log.info("  W0 provenance: " + describe_w0_provenance(
        read_w0_provenance(tensors_filename),
        consumer="Sigma's W (screening_source = bgw_epsmat, BerkeleyGW's projected epsilon)"))
    for smp in samples:
        log.info(f"  head from BerkeleyGW eps0mat at omega = {smp.omega} Ry: "
                 f"v(q->0) = {smp.vc0.real:.4f}, W(q->0) = {smp.wcoul0.real:.4f} a.u.")
    from common.production_report import emit_milestone
    _bgw_details = [
        (f"{role} W", f"{prov[role]['dataset']} at {prov[role]['omega_ry']} Ry "
                      f"(eps^-1_00 = {heads[role]:.5f}; BGW {prov[role]['bgw_reference']})")
        for role in roles
    ]
    emit_milestone(
        "Imported BerkeleyGW screening (bgw_epsmat)",
        details=_bgw_details + [("checks", "finite, Herm, q/-q recip PASS")],
    )
    return W_by_role


def driver_persists_w0(mode, config) -> bool:
    """Does the DRIVER own the W0 restart flush for this run?

    Four runs answer no:

    * ``compute_mode = x_only`` — it builds no W, so there is nothing to
      persist; BSE reconstructs the scalar static response.
    * ``screening_diagrams = w_bse`` or ``w_rpa_resolvent`` — the stage
      helper has ALREADY persisted, because the RPA W(0) it wrote is the
      restart-handoff input the ladder facade reads back (both arms run
      the identical ``prepare_ladder_restart``).  ``W_by_role["static"]``
      at this point is the RESOLVENT'S W — the ladder W under ``w_bse``,
      the resolvent-RPA W under ``w_rpa_resolvent`` — and re-persisting
      either would stamp it into ``W0_qmunu``, where every downstream
      consumer (BSE, downfold, a later restart) reads that dataset as the
      DYSON-route RPA static screened Coulomb.  Silently writing a
      different operator (or even a value-close but distinctly-computed
      one) under an established dataset's name is the provenance failure
      class (QUALITY_PATTERNS #10), so the answer is "already done", not
      "do it again".
    * ``compute_mode = mpa`` with ``sigma_w_model = mpa`` — its W is a
      per-element Pade fit on disk with no ω = 0 evaluator, so nothing is
      persisted; BSE reconstructs the scalar static response.

    ``compute_mode = mpa`` with ``sigma_w_model = tangential`` (the
    production W) answers yes, one-shot and self-consistent alike: the
    scalar one-shot persists one static Dyson solve at ω = 0, the others
    the model at ω = 0 through the Σ synthesis owner
    (:func:`restart_static_w`).  A self-consistent run evaluates the accepted final
    map's model, once, after the loop (``sc_iteration.run_sc_driver``).
    The bispinor charge route (``bispinor_gw = bare_transverse`` with the
    tangential) is included: its store is the four-component charge
    operator in the scalar representations, so the same evaluator gives
    the charge-sector ``V + Wc(0)`` on the run's charge V.  BSE reads that
    charge W0 only; the bare TT exchange of that route never enters the
    restart, and CT/TT are unscreened there by construction.
    The four-current sector bank (``bispinor_gw = full_tangential``) is
    included too: its W0 is ``V + Wc_CC(0)`` of the CC sector
    (``mpa.sector_sigma.sector_static_wc``, the sector Σ synthesis at the
    ω = 0 coefficient); CT/TC/TT are not stored, so BSE screens with the
    charge sector only there as well.

    Lives here rather than in ``gw_jax`` so the driver keeps one call and
    no mode/diagram arithmetic, and so the reasons sit next to the fork
    that creates them.
    """
    if not mode.needs_screening:
        return False
    if getattr(config.screening, "source", "compute") != "compute":
        # screening_source = bgw_epsmat: the projection wrote W0_qmunu;
        # the driver read it and must not stamp it as its own.
        return False
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if diagrams is not ScreeningDiagrams.W_RPA:
        return False
    if mode.is_pole_route:
        sigma = getattr(config, "sigma", None)
        return (getattr(sigma, "w_model", "mpa") == "tangential"
                and (not bool(getattr(config, "bispinor", False))
                     or uses_bare_transverse_tangential(config)
                     or uses_full_bispinor_tangential(config)))
    return True


def restart_static_w(mode, W_by_role, V_q, *, config, meta, mesh_xy,
                     material_class=None, head_source=None, print_fn=print,
                     static_solve_inputs=None):
    """The static W the driver persists as ``W0_qmunu``, or ``None``.

    Non-MPA modes: the ``static`` role, the Dyson W(ω = 0) (``V_q`` when
    the mode screened nothing).  Pole routes return a zero-argument
    callable, so the evaluation runs only after ``persist_w0_and_head`` has
    passed its write-policy preflight: a run that writes no restart pays
    nothing.

    One-shot scalar tangential (``static_solve_inputs`` given: the
    screening ``wfns``, the static minimax ``quad`` and ``e_ref``, ``sym``,
    ``centroid_indices``, ``occupation_state``): ONE static χ₀ build and
    Dyson solve, the static route's own
    (:func:`gw.static_screening.build_static_screened_w`: role ``static``
    through :func:`compute_static_w`, then its q → 0 head fold), so W0, the
    srlr long-range channels (``W0_lr``, :mod:`gw.lr_channels`) and the
    stored Γ head come from the same χ₀(0) and the split W = J + F̃ᴴDF̃ the
    fine-grid BSE uses is exact.  The callable returns ``(W0, head)``.  The tangential support set holds no z = 0 sample (its
    imaginary ladder is geometric, > 0), so the channels cannot be taken
    from the bank.  No head channel is placed: the tangential Σ's W has
    none either.  Σ never reads this W.

    Otherwise (the SC final map, the bispinor charge routes): ``V + Wc(0)``
    on ``V_q``'s own q wedge, with ``Wc(0)`` from
    :func:`gw.mpa.sigma.tangential_static_wc` (the Σ synthesis at the
    ω = 0 coefficient) and its pre-unfold wedge deposited for the restart
    writer exactly as the Dyson route deposits its own; no ``W0_lr``.

    ``None`` is returned, with the reason printed, when the head at ω = 0
    that must be stored beside it does not exist: a metal (this writer
    does not retain its static metallic head) and
    ``head_correction = full`` without a finalized ω = 0 sample.  A BSE on
    that restart rebuilds the scalar static response through its owner.
    """
    if not mode.is_pole_route:
        return W_by_role.get("static", V_q)
    from .gw_config import folds_scalar_head
    why = None
    if material_class == "metal":
        why = ("material_class = metal; this writer does not retain the "
               "static metallic head")
    elif folds_scalar_head(config) and not any(
            abs(complex(z)) <= 1.0e-12
            for z in getattr(W_by_role.get("iteration_head"), "omegas", ())):
        why = ("head_correction = full produced no finalized head sample at "
               "omega = 0 on this MPA plan")
    if why is not None:
        from common.production_report import emit_milestone
        log.info(f"  W0_qmunu NOT persisted: {why}.  A BSE on this restart "
                 "rebuilds the scalar static response.")
        emit_milestone(
            "Skipped W0_qmunu persistence",
            details=(("reason", why),),
        )
        return None
    if static_solve_inputs is not None and not bool(getattr(config, "bispinor", False)):
        def solve():
            log.info("  W0 for BSE: static Dyson solve at omega = 0 "
                     "(+1 chi0 build and Dyson solve); srlr channels and "
                     "Gamma head from the same chi0")
            from .static_screening import build_static_screened_w
            s = dict(static_solve_inputs)
            return build_static_screened_w(
                s.pop("wfns"), V_q, config=config, meta=meta, mesh_xy=mesh_xy,
                head_resolver=head_source,
                quadrature=(s.pop("quad"), s.pop("e_ref")), print_fn=print_fn, **s)

        return solve
    handle = W_by_role["tangential"]

    def evaluate():
        from .static_screening import build_static_screened_w
        W0, _ = build_static_screened_w(
            None, V_q, config=config, meta=meta, mesh_xy=mesh_xy,
            tangential=handle, head_resolver=head_source, print_fn=print_fn)
        return W0

    return evaluate


#: Why a non-Hermitian ``W(iω_p)`` is the answer rather than the bug, on a
#: deck whose measured time-reversal verdict is false.  Passed to
#: ``sanity.report_hermitian_residual``'s ``cause``, which is the one seam
#: for "this residual is a quantity, not a violation" — see ``_gate_w``.
_TR_ODD_W_HERMITICITY_CAUSE = (
    "TR-odd anti-Hermitian part of W(iω_p).  Hermiticity of W on the "
    "imaginary axis away from ω = 0 is a time-reversal consequence, not a "
    "construction invariant: χ₀(r,r';iω) is real for any system once both "
    "particle-hole orientations are summed, but its real antisymmetric "
    "part 2ω Σ Im[conj(ρ_vc(r)) ρ_vc(r')]/(ω²+Δ²) cancels only when the "
    "reverse transition set is the conjugate of the forward one.  This "
    "deck's measured verdict is trs_allowed = False, so the residual above "
    "is that component — odd in the magnetisation, zero at ω = 0 — and NOT "
    "an index/shard mixing fault.  Judge it against the same run's ω = 0 "
    "role, which is gated unconditionally."
)


def refuse_w_bse_without_trs(config, sym) -> None:
    """``GATE w_bse_requires_measured_trs``, before any basis, ζ or V.

    The verdict is measured from the WFN, so this runs once the symmetry
    tables exist (``gw_jax._load_system_inputs``), not at deck parse.
    """
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if diagrams is ScreeningDiagrams.W_BSE and not _trs_verdict(sym):
        got, fix = _trs_off_cause(sym)
        raise RuntimeError(
            "GATE w_bse_requires_measured_trs: screening_diagrams = w_bse "
            "needs a DFT reference with time reversal, and SymMaps.trs_allowed "
            "is false.\n"
            f"  got:  {got}\n"
            "  want: a reference whose time reversal QE's own data establishes\n"
            f"  fix:  {fix}\n"
            "  why:  the ladder uses a time-reversal pair gauge for its "
            "anti-resonant channel, which a reference without time reversal "
            "does not license.\n"
            "  doc:  docs/architecture/bse.md, 'What the time-reversal gate "
            "excludes'.")


def _trs_off_cause(sym) -> tuple[str, str]:
    """``(got, fix)`` of ``GATE w_bse_requires_measured_trs``.

    The verdict is off for two kinds of reason with different fixes
    (``symmetry_maps.density_symmetry_check.qe_trs_off_reason``): QE's data
    says the reference breaks time reversal, or there is no QE data to say
    that it holds.  The second is a two-component WFN staged without its
    ``data-file-schema.xml`` (or without the SCF that fixes the moment):
    ``WFN.h5`` alone does not say whether a spinor reference is magnetic.
    """
    stage = ("stage the data-file-schema.xml of the QE run that wrote the WFN "
             "(its <prefix>.save) and the SCF's <prefix>.save beside the WFN "
             "(its directory or the two above it) and rerun; a nonmagnetic "
             "reference then passes (docs/preprocessing.md#magnetic)")
    binding = getattr(sym, "qe_symmetry_binding", None)
    if binding is None:
        diagnostic = str(getattr(sym, "qe_symmetry_diagnostic",
                                 "no QE schema receipt")).rstrip(".")
        return ("no evidence either way: this two-component WFN has no "
                f"matching QE data-file-schema.xml beside it ({diagnostic}), "
                "and WFN.h5 alone does not say whether the reference is "
                "magnetic, so time reversal is taken as off", stage)
    if (not getattr(binding, "n_antiunitary", 0)
            and getattr(binding, "scf_absolute_magnetization", 0.0) is None):
        return ("no evidence either way: the WFN's data-file-schema.xml was "
                "found, but no SCF schema whose charge density matches it, so "
                "the absolute magnetization is unknown and time reversal is "
                "taken as off", stage)
    return ("the DFT reference breaks time reversal (the [2c-TRS] line of this "
            "log gives QE's reason: an operation composed with time reversal, "
            "an SCF moment of 1e-4 muB/cell or more, or a failed Kramers "
            "check)",
            "use screening_diagrams = w_rpa (or w_rpa_resolvent) until the "
            "ladder owns a general ordered-response construction")


def refuse_full_tangential_with_trs(config, sym) -> None:
    """``GATE full_tangential_trs``, before any basis, zeta or V, as above.

    With time reversal Pi_T0(q, 0) = 0: the CT/TC block is odd in omega and CC,
    TT are even. The sector store writes CC and TT only in the ordered
    representation, which needs broken time reversal
    (``file_io.tangential_store._metadata``), so the run would refuse after
    the screening stage.
    """
    from .gw_config import uses_full_bispinor_tangential
    if uses_full_bispinor_tangential(config) and _trs_verdict(sym):
        raise ValueError(
            "GATE full_tangential_trs: bispinor_gw = full_tangential on a WFN "
            "with time reversal (SymMaps.trs_allowed); the sector store holds CC "
            "and TT only in the ordered representation, which needs broken time "
            "reversal.  With time reversal the static charge-current coupling "
            "vanishes and the mixed terms are purely dynamical; use bispinor_gw "
            "= bare_transverse (docs/theory/bispinor-gw.md section 10).")


def _trs_verdict(sym) -> bool:
    """Return the deck's required MEASURED time-reversal verdict.

    ``SymMaps.trs_allowed`` comes from ``WfnLoader.trs_holds``, which
    ``density_symmetry_check`` obtained from the occupied DFT subspaces —
    the same single measurement ``gw/qgrid_symmetry.qgrid_trs_policy_for``
    consumes, and read the same way. Missing symmetry tables are not a
    physical answer and no longer select an incumbent TRS branch.
    """
    if sym is None or not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE screening_needs_measured_trs: screening requires "
            "SymMaps.trs_allowed; no measured verdict was supplied.")
    return bool(sym.trs_allowed)


def _gate_w(W_op, req: ScreeningRequest, *, mesh_xy=None,
            print_fn: Callable = print, kgrid=None, trs_allowed: bool) -> None:
    """Stage gate on one solved W — the Dyson solve is the fragile seam.

    ``W_op`` is the solved ``QirrOperator``, or a full-zone ``(nq, μ, μ)``
    array (the BSE ladder's W), which is its own trivial wedge; every
    statistic is read on the wedge rows.  ``mesh_xy`` is required only for
    a reduced wedge, whose -q rows are built by the unfold.  Finiteness of
    the wedge is finiteness of the full zone
    (the unfold is a centroid permutation with unit phases), ``W[q=0]`` is
    a wedge representative, and the reciprocity pairs each wedge row with
    the unfold's row at -q (``QirrOperator.at_minus_q``).

    ``W = (1 − Vχ₀)⁻¹V`` is the only place in the GW flow where a matrix
    *inverse* of a near-singular object is taken at production scale, and
    it is where the distributed back-solve work lives.  A flat-mesh column
    sharding bug in exactly this solve produced NaN with ``rc=0`` and was
    caught only downstream by counting floats in ``eqp0.dat``.  One
    finiteness reduction plus one hermiticity residual here names the
    stage instead.

    ``W`` is Hermitian at ω = 0 for any system; the real-axis HL probe is
    *not* Hermitian in general, so hermiticity is never asserted on that
    branch.  At ω = iω_p it is a TIME-REVERSAL consequence rather than a
    construction invariant — see the SCOPE note at the check itself, and
    ``trs_allowed``, which carries this deck's measured verdict.

    THE HERMITICITY CHECK IS NOT THE ONE THE BSE NEEDS, and on its own it
    is how this seam stayed green while broken.  ``W[q=0]`` passes
    :func:`check_hermitian` at 1e-15 on every fixture measured while
    ``W_q = conj(W_{−q})`` — the condition the BSE kernel's own hermiticity
    reduces to, equivalently "``W_R`` is real" — fails at 9.1e-4
    (armA_base480, 2026-08-07).  The two are independent: per-q hermiticity
    is neither necessary nor sufficient for the reciprocity.  Worse, the
    old gate's ``q=0`` restriction makes the *right* property untestable
    too, since ``−0 == 0`` collapses it to "``W[0]`` is real", which holds
    at 1.9e-11 regardless.  Both are now checked, and the reciprocity one
    is checked over the whole flat-q axis.
    """
    from common import sanity

    if not isinstance(trs_allowed, (bool, np.bool_)):
        raise ValueError(
            "GATE W_gate_needs_measured_trs: _gate_w requires the boolean "
            "SymMaps.trs_allowed verdict; got "
            f"{trs_allowed!r}.")
    from symmetry_maps import QirrOperator

    W_op = QirrOperator.of(W_op)
    if mesh_xy is None and not W_op.is_whole_zone():
        raise ValueError(
            "GATE W_gate_needs_mesh: _gate_w reads a reduced q wedge's -q "
            "rows through the unfold, which needs the run's mesh_xy.")
    label = f"W[{req.role}]"
    W = W_op.values
    sanity.check_finite(label, W, print_fn=print_fn)
    W_q0 = W_op.representative_row(0)
    if abs(complex(req.omega_ry).real) == 0.0:
        # HERMITICITY, and the one frequency at which it is unconditional.
        #
        # rtol is generous — this catches structural mixing, not roundoff.
        #
        # SCOPE.  With BOTH particle-hole orientations summed, χ₀(r,r';iω)
        # is REAL for any system, but it is Hermitian in (r,r') only when
        # time reversal holds.  Writing the ordered pair sum out, a v→c
        # transition of gap Δ contributes
        #
        #     [2ω Im(P) − 2Δ Re(P)] / (ω² + Δ²),    P = |ρ_vc⟩⟨ρ_vc|
        #
        # whose second term is real symmetric and whose FIRST term is real
        # ANTIsymmetric.  Im(P) cancels pairwise between k and −k exactly
        # when the reverse transition set is the conjugate of the forward
        # one, i.e. under Θ; on a magnet it survives, is odd in the
        # magnetisation, and carries the TR-odd dynamic screening.  It also
        # carries the factor ω, so it vanishes IDENTICALLY at ω = 0 whatever
        # the deck.  Derivation and a random-state model:
        # reports/four_current_head_frequency_audit_2026-09-01 §F2 (relative
        # anti-Hermitian part 2.9e-1 at z=2i without Θ, 2e-16 with it, 1e-17
        # at z=0 either way).
        #
        # So ω = 0 is gated for every deck, and ω = iω_p is gated only where
        # the deck's MEASURED verdict says Hermiticity is owed.  Elsewhere
        # the same residual is REPORTED, with its number, through the same
        # reducer — the framing ``check_q_conjugate_reciprocity`` below
        # already uses for its own TRS-independent statistic.
        #
        # WHAT THIS DOES NOT COST.  The probe role's W comes off the SAME
        # ``compute_static_w`` → ``solve_w`` path, on the same tiles and the
        # same mesh, as the static role in the same run — and the static
        # role's gate is unconditional.  A column-sharding fault in the
        # Dyson back-solve (the failure this gate was built for: NaN with
        # rc=0, caught downstream by counting floats in eqp0.dat) therefore
        # still refuses, through the ω = 0 role, on a magnet.  What changes
        # is only which of the two roles is allowed to call a residual a
        # defect.  Measured on today's builder the reported number is
        # ~machine-zero anyway: ``w_isdf._complete_static_vertex_orientations``
        # forms ``forward_R + conj(forward_R)``, i.e. χ_q + conj(χ_{−q}),
        # which is Hermitian for every q with no Θ assumption — so the
        # TR-odd channel is absent from χ₀(iω_p) BEFORE W is solved (four
        # bispinor SOC CrI3 GN-PPM runs, all `Time reversal: BROKEN`, all
        # silent at rtol=1e-6: runs 129/142/150/157).  That is a defect in
        # the χ₀ completion, registered separately; this gate must not
        # assert a property only that defect is supplying.
        if abs(complex(req.omega_ry).imag) == 0.0 or trs_allowed:
            sanity.check_hermitian(f"{label}[q=0]", W_q0, rtol=1e-6,
                                   print_fn=print_fn)
        else:
            sanity.check_hermitian(f"{label}[q=0]", W_q0, rtol=1e-6,
                                   print_fn=print_fn, measurement=True,
                                   cause=_TR_ODD_W_HERMITICITY_CAUSE)
        # The load-bearing property, over ALL q.
        #
        # SCOPE.  This sits inside the ω-real == 0 branch deliberately.  On
        # the imaginary axis (ω = 0 and ω = iω_p) χ₀ — and hence W — is real
        # in R-space for a time-reversal-symmetric system, so reciprocity is
        # a true property there.  It is NOT true of the real-axis HL probe:
        # a dynamical W obeys Kramers-Kronig, carries a genuine W'' , and
        # legitimately violates W_q = conj(W_{−q}).  Gating that branch
        # would be checking something false by construction.
        #
        # TOLERANCE, derived from the MEASURED floor rather than from eps.
        # These tiles span |A| ∈ [1.4, 3.8e6] (dyn. range ~50x on the median,
        # max/min ~2.7e6), so an ‖·‖-relative floor is NOT eps: the residual
        # is set by cancellation among large intermediates.  The empirical
        # floor is the orbit-closed IBZ arm, MEASURED there (armB_orbit504,
        # 2026-08-07): 1.13e-7 on this exact statistic.  Its magnitude
        # signature confirms round-off — the per-element relative residual
        # FALLS with |A| (4.9e-7 at <p10 to 3.1e-8 at >p99) while the
        # absolute residual rises.  1e-5 is ~90x above that floor and ~400x
        # below the smallest real break measured (7.8e-4), so it can neither
        # cry wolf nor miss one.
        #
        # THE FLOOR IS A MEASUREMENT, NOT AN IDENTITY.  This comment used to
        # justify itself with "the unfold builds W_{−q} from W_q by symmetry
        # and reciprocity therefore holds BY CONSTRUCTION".  It does not.
        # The unfold applies a SPATIAL operation and reciprocity is a
        # conjugation statement; the two coincide only if the finite ISDF ζ
        # basis is point-group covariant, which is measured FALSE by 1.2e-02
        # on the Na 8×8×8 SOC c464 deck.  1.13e-7 is that deck's covariance,
        # not an arithmetic floor.
        #
        # AND THIS GATE IS BLIND AT q == −q, where the condition collapses to
        # "W_q is real" and reads ~1e-17 regardless.  The discriminating
        # statistic is the little-group covariance of the IBZ parents,
        # measured at the unfold site above via
        # ``QgridTrsPolicy.measure_covariance`` and reported by
        # ``sanity.report_parent_covariance``.  Do not tighten this rtol to
        # compensate: it is measuring a projection.
        #
        # TRS SCOPE.  This statistic is NOT gated on the measured
        # time-reversal verdict and must not be: W_{−q} = conj(W_q) follows
        # from the conjugation-equivariance of the ISDF fit (the pair
        # densities at −q are the conjugates of those at +q with bra and ket
        # relabelled) and from v(|q+G|) being real, neither of which needs Θ.
        # On a magnet the relation simply stops being imposed by the unfold —
        # q and −q are independently solved — so this gate becomes an
        # independent measurement rather than an identity, which is strictly
        # more informative.
        if kgrid is not None and sanity.sanity_enabled():
            dev, scale = W_op.q_conjugate_pair_stats(kgrid, mesh_xy)
            sanity.report_q_conjugate_residual(
                f"{label}[all q]", dev, scale,
                rtol=1e-5, print_fn=print_fn)


__all__ = [
    "ScreeningRequest",
    "screening_requests_for",
    "compute_static_w",
    "compute_screening",
    "compute_screening_model",
    "driver_persists_w0",
    "restart_static_w",
]
